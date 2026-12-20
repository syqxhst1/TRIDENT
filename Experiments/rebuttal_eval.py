# coding = utf-8
"""
Rebuttal evaluations that need NO retraining (they load saved checkpoints).

  uq     : uncertainty quality of a checkpoint -- coverage at several nominal
           levels (calibration curve), Gaussian NLL, CRPS, PIT histogram,
           sigma-binned RMSE vs RMS-sigma (ENCE), Spearman(err, sigma), and the
           same after a one-scalar variance rescaling fitted on the VALIDATION
           split. For PDEs with a valid residual it also scores sigma AFTER
           refinement (re-decoded from the refined latent Z*) vs. the stale sigma.
  refine : stress tests of guarded test-time refinement -- per-field harm rate,
           sensor noise, clustered layouts, mis-specified PDE coefficient
           (coefficient x (1+delta)), acceptance tolerance eps, K steps, and a
           label-free hold-out-sensor guard.
  rho    : residual-validity ratio per training field (distribution, not one
           number), under several grid subsamplings and 2nd/4th-order stencils;
           reports the band of thresholds that leaves every decision unchanged.
  bench  : wall-clock and peak-GPU-memory of one training step and of inference
           for each architecture on one dataset.

Every sub-command uses EXACTLY the data split of run_reconstruction.py
(85/15 train/test, then 90/10 train/val), so pass the same --pde/--n/--sub*.

  python Experiments/rebuttal_eval.py uq     --pde adv1d --n 1000 --sub 4 --ckpt .../model_nophys.pt
  python Experiments/rebuttal_eval.py refine --pde adv1d --n 1000 --sub 4 --ckpt .../model_nophys.pt
  python Experiments/rebuttal_eval.py rho    --pde adv1d --n 1000 --subs 2 4 8
  python Experiments/rebuttal_eval.py bench  --pde darcy2d --n 400 --archs ip senseiver anp base fno vcnn
"""
import sys, os, json, argparse, time, math, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from tridentlib import data as D
from tridentlib.data import find_data_dir
from tridentlib import engine as E

LEVELS = [0.5, 0.68, 0.8, 0.9, 0.95, 0.99]


def _norm_ppf(p):          # inverse standard normal CDF (Acklam), no scipy needed
    from scipy.stats import norm
    return float(norm.ppf(p))


def load_split(a, sub=None):
    full = D.load_recon(a.pde, path=a.data_dir, n=a.n, sub=(sub or a.sub), demo=a.demo,
                        sub_x=a.sub_x, sub_y=a.sub_y, sub_t=a.sub_t)
    train_ds, test_ds = full.split(int(0.85 * full.N))
    train2, val = train_ds.split(int(0.9 * train_ds.N))
    print(f"  grid Q={full.Q} grid={full.grid_shape} train={train2.N} val={val.N} test={test_ds.N}")
    if getattr(a, "expect_train", None) and sub is None and train2.N != a.expect_train:
        raise SystemExit(f"[abort] train split has {train2.N} fields but --expect_train {a.expect_train}: "
                         f"--n does not match the run that produced the checkpoint")
    if getattr(a, "expect_Q", None) and sub is None and full.Q != a.expect_Q:
        raise SystemExit(f"[abort] grid Q={full.Q} but --expect_Q {a.expect_Q}: the --n/--sub flags do not "
                         f"match the run that produced the checkpoint")
    return full, train2, val, test_ds


def _perturb_aux(aux, delta):
    """Multiply the PDE coefficient(s) by (1+delta): simulates a slightly wrong operator."""
    if delta == 0:
        return aux
    out = dict(aux)
    for k in ("beta", "nu", "rho", "D"):
        if k in out and out[k] is not None:
            out[k] = out[k] * (1.0 + delta) if not isinstance(out[k], np.ndarray) else out[k] * (1.0 + delta)
    return out


def _layout(rng, coords, S, kind):
    Q = coords.shape[0]
    if kind == "uniform":
        return rng.choice(Q, size=min(S, Q), replace=False)
    # clustered: sample with weight exp(-d^2 / 2 l^2) around a random centre
    lo, hi = coords.min(0), coords.max(0)
    c = coords[rng.integers(Q)]
    ell = 0.15 * (hi - lo)
    w = np.exp(-0.5 * (((coords - c) / (ell + 1e-12)) ** 2).sum(1)) + 1e-12
    return rng.choice(Q, size=min(S, Q), replace=False, p=w / w.sum())


# --------------------------------------------------------------------------- #
# UQ
# --------------------------------------------------------------------------- #
class UQAcc:
    """Accumulates point-wise (err, sigma) in units of the data std."""
    def __init__(self, max_pts=3000, seed=0):
        self.e, self.s, self.sp = [], [], []
        self.max_pts = max_pts; self.rng = np.random.default_rng(seed)

    def add(self, u_hat, u_true, sig):
        e = (u_true - u_hat); s = np.maximum(sig, 1e-12)
        if len(e) > self.max_pts:
            i = self.rng.choice(len(e), self.max_pts, replace=False); e, s = e[i], s[i]
        self.e.append(e); self.s.append(s)
        if s.std() > 1e-12:
            from scipy.stats import spearmanr
            self.sp.append(float(spearmanr(np.abs(e), s).correlation))

    def metrics(self, scale=1.0, data_std=1.0):
        from scipy.stats import norm
        e = np.concatenate(self.e) / data_std; s = np.concatenate(self.s) * scale / data_std
        z = e / s
        out = {"coverage": {f"{p:.2f}": float((np.abs(z) <= norm.ppf(0.5 + p / 2)).mean()) for p in LEVELS}}
        out["nll"] = float((0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2).mean())
        out["crps"] = float((s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean())
        pit = norm.cdf(-z)          # P(Y <= y) under N(mu, s) evaluated at y = mu + e
        out["pit_hist"] = np.histogram(pit, bins=10, range=(0, 1))[0].astype(float).tolist()
        out["pit_hist"] = [h / len(pit) for h in out["pit_hist"]]
        q = np.quantile(s, np.linspace(0, 1, 11)); b = np.clip(np.digitize(s, q[1:-1]), 0, 9)
        rmse = [float(np.sqrt((e[b == i] ** 2).mean())) if (b == i).any() else float("nan") for i in range(10)]
        rmv = [float(np.sqrt((s[b == i] ** 2).mean())) if (b == i).any() else float("nan") for i in range(10)]
        out["binned_rmse"] = rmse; out["binned_rms_sigma"] = rmv
        out["ence"] = float(np.nanmean([abs(a - c) / c for a, c in zip(rmse, rmv)]))
        out["spearman_err_sigma"] = float(np.mean(self.sp)) if self.sp else float("nan")
        out["miscal_area"] = float(np.mean([abs(out["coverage"][f"{p:.2f}"] - p) for p in LEVELS]))
        return out

    def fit_scale(self):
        e = np.concatenate(self.e); s = np.concatenate(self.s)
        return float(np.sqrt(np.mean((e / s) ** 2)))

    def fit_qscale(self, p=0.9):
        """Split-conformal style: one scalar s.t. the p-quantile of |e|/sigma on the
        VALIDATION split equals the Gaussian p-interval half-width. Robust to the
        heavy tails that make the RMS-based scale overshoot."""
        from scipy.stats import norm
        e = np.concatenate(self.e); s = np.concatenate(self.s)
        return float(np.quantile(np.abs(e / s), p) / norm.ppf(0.5 + p / 2))


def _collect(model, ds, n_sensors, seeds, fields, dev, refine_kw=None):
    mean, std = model._norm
    coords = E._t(ds.coords, dev)
    acc, acc_ref_new, acc_ref_old = UQAcc(), UQAcc(), UQAcc()
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(fields, ds.N)):
            u_true = ds.U[k]
            sidx = rng.choice(ds.Q, size=min(n_sensors, ds.Q), replace=False)
            u_hat, lv, _ = E.reconstruct(model, coords, sidx, u_true[sidx], mean, std)
            u_hat = u_hat.cpu().numpy(); sig = np.sqrt(np.exp(lv.cpu().numpy())) * std
            acc.add(u_hat, u_true, sig)
            if refine_kw is not None:
                ur, info = E.refine(model, coords, sidx, u_true[sidx], mean, std, ds.pde, ds.aux, k,
                                    grid_shape=ds.grid_shape, return_info=True, **refine_kw)
                sig_new = np.sqrt(np.exp(info["lv"])) * std
                acc_ref_new.add(ur, u_true, sig_new)      # sigma re-decoded at Z*
                acc_ref_old.add(ur, u_true, sig)          # stale sigma of the one-pass model
    return acc, acc_ref_new, acc_ref_old


def cmd_uq(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    full, train2, val, test = load_split(a)
    model = E.load_model(a.ckpt, dev); model.eval()
    data_std = float(train2.U.std())
    valid, ratio = E.residual_validity(train2)
    do_ref = a.refine_steps > 0 and valid and E.fd_supported(a.pde)
    res = {"pde": a.pde, "ckpt": os.path.basename(a.ckpt), "data_std": data_std, "rho_code": ratio,
           "refine_scored": bool(do_ref), "by_sensors": {}}
    for S in a.sensors:
        acc_val, _, _ = _collect(model, val, S, a.seeds, a.fields, dev)
        s_star = acc_val.fit_scale(); s_q = acc_val.fit_qscale(0.9)
        rk = dict(steps=a.refine_steps, lr=a.refine_lr, tol=a.refine_tol, res_valid=True,
                  holdout=a.holdout) if do_ref else None
        acc, acc_rn, acc_ro = _collect(model, test, S, a.seeds, a.fields, dev, refine_kw=rk)
        r = {"raw": acc.metrics(1.0, data_std), "val_scale": s_star,
             "rescaled": acc.metrics(s_star, data_std),
             "val_qscale90": s_q, "conformal90": acc.metrics(s_q, data_std)}
        if do_ref:
            r["refined_sigma_redecoded"] = acc_rn.metrics(1.0, data_std)
            r["refined_sigma_stale"] = acc_ro.metrics(1.0, data_std)
        res["by_sensors"][f"s{S}"] = r
        c = r["raw"]["coverage"]; c2 = r["rescaled"]["coverage"]
        print(f"[uq] S={S:4d} cov50/90/95 raw={c['0.50']:.2f}/{c['0.90']:.2f}/{c['0.95']:.2f} "
              f"| rescaled(x{s_star:.2f})={c2['0.50']:.2f}/{c2['0.90']:.2f}/{c2['0.95']:.2f} "
              f"| NLL={r['raw']['nll']:.3f} CRPS={r['raw']['crps']:.4f} ENCE={r['raw']['ence']:.3f} "
              f"rho_s={r['raw']['spearman_err_sigma']:.2f} | conformal(x{s_q:.2f}) cov90="
              f"{r['conformal90']['coverage']['0.90']:.2f}")
        if do_ref:
            cn = r["refined_sigma_redecoded"]["coverage"]; co = r["refined_sigma_stale"]["coverage"]
            print(f"      after refinement: cov90 sigma(Z*)={cn['0.90']:.2f}  stale sigma={co['0.90']:.2f}")
    _dump(a, res, "uq")


# --------------------------------------------------------------------------- #
# refinement stress tests
# --------------------------------------------------------------------------- #
def _refine_block(model, test, S, a, dev, noise=0.0, layout="uniform", delta=0.0, tol=1.0,
                  steps=None, holdout=0.0, force_valid=True):
    """Forced-on stress tests; these ablations deliberately bypass the gate."""
    if steps is None:
        steps = a.refine_steps
    mean, std = model._norm
    coords = E._t(test.coords, dev)
    aux = _perturb_aux(test.aux, delta)
    e0s, e1s, acc = [], [], []
    for sd in a.seeds:
        rng = np.random.default_rng(1000 + sd)
        for k in range(min(a.fields, test.N)):
            u_true = test.U[k]
            sidx = _layout(rng, test.coords, S, layout)
            obs = u_true[sidx] + noise * float(test.U.std()) * rng.standard_normal(len(sidx))
            ho = None
            if holdout > 0 and len(sidx) >= 2:
                ho = rng.choice(len(sidx), size=max(1, int(holdout * len(sidx))), replace=False)
            elif holdout > 0:
                ho = holdout
            u0, _, _ = E.reconstruct(model, coords, sidx, obs.astype(np.float32), mean, std)
            u0 = u0.cpu().numpy()
            u1, info = E.refine(model, coords, sidx, obs.astype(np.float32), mean, std, test.pde, aux, k,
                                grid_shape=test.grid_shape, steps=steps, lr=a.refine_lr, tol=tol,
                                res_valid=force_valid, return_info=True, holdout=ho)
            n = np.linalg.norm(u_true) + 1e-12
            e0s.append(np.linalg.norm(u0 - u_true) / n); e1s.append(np.linalg.norm(u1 - u_true) / n)
            acc.append(bool(info["accepted"]))
    e0, e1, acc = np.array(e0s), np.array(e1s), np.array(acc)
    harm = (e1 > e0 * 1.001)
    return {"relL2_before": float(e0.mean()), "relL2_after": float(e1.mean()),
            "change_pct": float(100 * (e1.mean() / e0.mean() - 1)),
            "accept_rate": float(acc.mean()),
            "harm_rate_all": float(harm.mean()),
            "harm_rate_given_accept": float(harm[acc].mean()) if acc.any() else 0.0,
            "worst_field_change_pct": float(100 * np.max(e1 / e0 - 1)),
            "n_fields": int(len(e0))}


def cmd_refine(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    full, train2, val, test = load_split(a)
    model = E.load_model(a.ckpt, dev); model.eval()
    out = {"pde": a.pde, "ckpt": os.path.basename(a.ckpt), "blocks": []}

    def run(tag, **kw):
        for S in a.sensors:
            r = _refine_block(model, test, S, a, dev, **kw)
            r.update({"test": tag, "S": S, **{k: v for k, v in kw.items()}})
            out["blocks"].append(r)
            print(f"[refine] {tag:10s} S={S:4d} {kw}  relL2 {r['relL2_before']:.4f}->{r['relL2_after']:.4f} "
                  f"({r['change_pct']:+.1f}%)  accept={r['accept_rate']:.2f} "
                  f"harm|acc={r['harm_rate_given_accept']:.2f} worst={r['worst_field_change_pct']:+.1f}%")
        json.dump(out, open(_out_path(a, "refine"), "w"), indent=1)

    run("baseline", tol=a.tol_default)
    for t in a.tols:
        run("tol", tol=t)
    for K in a.steps_list:
        run("steps", steps=K, tol=a.tol_default)
    for nz in a.noise:
        run("noise", noise=nz, tol=a.tol_default)
        run("noise+ho", noise=nz, tol=a.tol_default, holdout=a.holdout)
    run("clustered", layout="clustered", tol=a.tol_default)
    for dl in a.perturb:
        # rho the gate WOULD compute with this (wrong) operator, on training fields
        tr = copy.copy(train2); tr.aux = _perturb_aux(train2.aux, dl)
        _, rho_d = E.residual_validity(tr)
        for S in a.sensors:
            r = _refine_block(model, test, S, a, dev, delta=dl, tol=a.tol_default)
            r2 = _refine_block(model, test, S, a, dev, delta=dl, tol=a.tol_default, holdout=a.holdout)
            r.update({"test": "perturb", "S": S, "delta": dl, "rho_code": rho_d,
                      "holdout_guard": r2})
            out["blocks"].append(r)
            print(f"[refine] perturb d={dl:+.2f} rho={rho_d:.2e} S={S:4d} "
                  f"{r['change_pct']:+.1f}% (harm|acc {r['harm_rate_given_accept']:.2f}) | "
                  f"with hold-out guard {r2['change_pct']:+.1f}% (harm|acc {r2['harm_rate_given_accept']:.2f})")
        json.dump(out, open(_out_path(a, "refine"), "w"), indent=1)
    _dump(a, out, "refine")


# --------------------------------------------------------------------------- #
# rho sensitivity
# --------------------------------------------------------------------------- #
def cmd_rho(a):
    out = {"pde": a.pde, "thresholds_checked": a.thresholds, "configs": []}
    for sub in a.subs:
        full, train2, _, _ = load_split(a, sub=sub)
        H, W = train2.grid_shape
        for order in a.orders:
            if a.pde == "darcy2d" and order != 2:
                continue
            for dl in a.perturb:
                aux = _perturb_aux(train2.aux, dl)
                tr = copy.copy(train2); tr.aux = aux
                v = E.residual_ratios(tr, n_check=a.fields, order=order)
                if not v.size:
                    raise ValueError(f"no residual or no training fields for {a.pde}")
                code_ratio = float(np.median(v))
                rec = {"sub": sub, "grid": [H, W], "order": order, "delta": dl,
                       "eq4_median": float(np.median(v)), "eq4_p05": float(np.quantile(v, 0.05)),
                       "eq4_p95": float(np.quantile(v, 0.95)), "eq4_max": float(v.max()),
                       "eq4_min": float(v.min()),
                       "decision_eq4": {f"{t:g}": bool(np.median(v) <= t) for t in a.thresholds},
                       "n_fields": int(len(v))}
                out["configs"].append(rec)
                print(f"[rho] {a.pde} sub={sub} grid={H}x{W} order={order} delta={dl:+.2f}: "
                      f"median={rec['eq4_median']:.2e} [p05 {rec['eq4_p05']:.2e}, p95 {rec['eq4_p95']:.2e}, "
                      f"max {rec['eq4_max']:.2e}]  valid={code_ratio <= 1e-2}")
    _dump(a, out, "rho")


# --------------------------------------------------------------------------- #
# resource benchmark
# --------------------------------------------------------------------------- #
def cmd_bench(a):
    from tridentlib.model import build_model, count_params
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    full, train2, val, test = load_split(a)
    coords = E._t(train2.coords, dev)
    U = E._t(train2.U, dev); mean, std = E._stats(train2.U)
    Q = train2.Q; S = a.n_sensors; B = a.batch
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    res = {"pde": a.pde, "Q": Q, "S": S, "batch": B, "device": gpu, "archs": {}}
    for arch in a.archs:
        torch.manual_seed(0)
        grid = arch in ("fno", "vcnn")
        if grid and len(train2.grid_shape) != 2:
            print(f"[bench] {arch}: needs a 2D grid, skipped"); continue
        if arch == "fno":
            from tridentlib.model import FNO2d; m = FNO2d().to(dev)
        elif arch == "vcnn":
            from tridentlib.model import VCNN; m = VCNN().to(dev)
        else:
            m = build_model(arch, train2.d).to(dev)
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        rng = np.random.default_rng(0)
        q_sub = min(2048, Q) if arch == "anp" else None

        def step():
            bidx = rng.choice(train2.N, size=min(B, train2.N), replace=False)
            sidx = rng.choice(Q, size=S, replace=False)
            tgt = (U[bidx] - mean) / std
            opt.zero_grad()
            if grid:
                H, W = train2.grid_shape
                img = E._voronoi_input(((train2.U[bidx] - mean) / std).astype(np.float32),
                                       train2.coords, sidx, (H, W), dev)
                loss = ((m(img) - tgt.view(-1, 1, H, W)) ** 2).mean()
            else:
                sc = coords[sidx].unsqueeze(0).expand(len(bidx), -1, -1)
                sv = tgt[:, sidx].unsqueeze(-1)
                z = m.encode(sc, sv)
                qi = torch.tensor(rng.choice(Q, q_sub, replace=False), device=dev) if q_sub else None
                u, lv = m.decode(z, coords[qi] if qi is not None else coords)
                t = tgt[:, qi] if qi is not None else tgt
                u = u.squeeze(-1); lv = lv.squeeze(-1)
                loss = ((u - t) ** 2).mean() + 0.1 * (0.5 * (torch.exp(-lv) * (u - t) ** 2 + lv)).mean()
            loss.backward(); opt.step()

        try:
            for _ in range(a.warmup):
                step()
            if dev == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(a.iters):
                step()
            if dev == "cuda":
                torch.cuda.synchronize()
            t_step = (time.time() - t0) / a.iters
            mem_train = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")
            # inference: one field, full grid
            m.eval()
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ts = []
            with torch.no_grad():
                for i in range(a.iters):
                    sidx = rng.choice(Q, size=S, replace=False)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    if grid:
                        H, W = train2.grid_shape
                        img = E._voronoi_input(((train2.U[i:i + 1] - mean) / std).astype(np.float32),
                                               train2.coords, sidx, (H, W), dev)
                        m(img)
                    else:
                        E.reconstruct(m, coords, sidx, train2.U[i % train2.N][sidx], mean, std)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    ts.append(time.time() - t0)
            mem_inf = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")
            r = {"params": count_params(m), "train_s_per_step": t_step,
                 "train_hours_80k": t_step * 80000 / 3600, "train_peak_MB": mem_train,
                 "infer_ms": 1000 * float(np.median(ts)), "infer_peak_MB": mem_inf,
                 "query_subsample": q_sub}
        except RuntimeError as ex:
            r = {"error": str(ex)[:200]}
            if dev == "cuda":
                torch.cuda.empty_cache()
        res["archs"][arch] = r
        print(f"[bench] {a.pde} {arch:10s} {r}")
        del m, opt
        if dev == "cuda":
            torch.cuda.empty_cache()
    _dump(a, res, "bench")


# --------------------------------------------------------------------------- #
def _out_path(a, what):
    d = a.out_dir or os.path.join(E.runs_dir(), "rebuttal", what)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{what}_{a.pde}{('_' + a.tag) if a.tag else ''}.json")


def _dump(a, obj, what):
    p = _out_path(a, what)
    json.dump(obj, open(p, "w"), indent=1)
    print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["uq", "refine", "rho", "bench"])
    ap.add_argument("--pde", required=True)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--sub_x", type=int, default=None)
    ap.add_argument("--sub_y", type=int, default=None)
    ap.add_argument("--sub_t", type=int, default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--sensors", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fields", type=int, help="training fields for rho (200); evaluation fields otherwise (30)")
    ap.add_argument("--refine_steps", type=int, default=5)
    ap.add_argument("--refine_lr", type=float, default=1e-2)
    ap.add_argument("--refine_tol", type=float, default=1.0)
    # refine stress
    ap.add_argument("--tol_default", type=float, default=1.0)
    ap.add_argument("--tols", type=float, nargs="*", default=[0.0, 0.05, 0.2])
    ap.add_argument("--steps_list", type=int, nargs="*", default=[2, 10, 20])
    ap.add_argument("--noise", type=float, nargs="*", default=[0.01, 0.05])
    ap.add_argument("--perturb", type=float, nargs="*", default=None,
                    help="coefficient multipliers delta; default: rho -> [0], refine -> [0 .01 .05 .2 .5]")
    ap.add_argument("--holdout", type=float, default=0.2,
                    help="fraction withheld from the refinement loss (0 for main-text sensor-fit guard)")
    # rho
    ap.add_argument("--subs", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--orders", type=int, nargs="*", default=[2, 4])
    ap.add_argument("--thresholds", type=float, nargs="*", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    # bench
    ap.add_argument("--archs", nargs="*", default=["ip", "senseiver", "anp", "base", "fno", "vcnn"])
    ap.add_argument("--n_sensors", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--expect_train", type=int, default=None, help="abort if the training split size differs")
    ap.add_argument("--expect_Q", type=int, default=None, help="abort if the grid size differs (split sanity check)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if not 0 <= a.holdout < 1:
        ap.error("--holdout must be in [0, 1)")
    if a.fields is None:
        a.fields = 200 if a.cmd == "rho" else 30
    if a.data_dir is None and not a.demo:
        a.data_dir = find_data_dir()
    if a.cmd in ("uq", "refine", "bench") and not a.demo and not a.allow_cpu and not torch.cuda.is_available():
        raise SystemExit("[abort] CUDA not available -- refusing to run on CPU (pass --allow_cpu to override)")
    if a.perturb is None:
        a.perturb = [0.0] if a.cmd == "rho" else [0.0, 0.01, 0.05, 0.2, 0.5]
    {"uq": cmd_uq, "refine": cmd_refine, "rho": cmd_rho, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
