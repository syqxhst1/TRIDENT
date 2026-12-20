"""Does physics help if we stop coarsening -- or if we follow PINO?

Motivation. Published successes of data+physics training differ from our setup
in ways that are testable:
  (a) PINO (Li et al. 2024) deliberately trains on COARSE data while imposing
      the PDE residual at a HIGHER resolution, so physics supplies information
      the labels do not contain, and the payoff shows up under high-resolution
      (super-resolution) evaluation.
  (b) PI-DeepONet (Wang et al. 2021) reports its gains in the data-scarce /
      zero-paired-data regime, on a branch-trunk architecture whose trunk
      derivatives are clean.
Our main experiments instead put data AND residual on the same coarse grid and
evaluate on that same coarse grid -- a cell in which physics can only be
redundant (or mismatched).

This script runs the missing factorial, on one shared full-resolution dataset:

    data grid   in {coarse, fine}        (fine = no downsampling at all)
  x residual    in {none, coarse, fine}  (fine = the PINO mechanism)
  x n_fields    in {...}                 (supervision-coverage axis)
  x arch        in {ip, deeponet}        (ours, and a PI-DeepONet reproduction)

Every cell is evaluated twice: on the FINE grid (super-resolution, where PINO's
benefit is claimed to appear) and on the coarse grid (our usual protocol).

Nothing here touches the training/eval code paths used by the other
experiments; only stateless helpers are imported.

Example:
  python Experiments/run_resolution_study.py --pde darcy2d --n 400 \
      --n_fields 60 400 --steps 20000 --coarse 4 --arch ip deeponet
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tridentlib import data as D, engine as E                      # noqa: E402
from tridentlib.model import build_model, FourierFeatures, count_params  # noqa: E402
from tridentlib.physics import RESIDUALS                            # noqa: E402


# --------------------------------------------------------------------------- #
# PI-DeepONet reproduction (Wang et al., 2021): branch net encodes the sensor
# readings at a FIXED sensor layout, trunk net encodes the query coordinate,
# and the prediction is their inner product. The physics residual is taken by
# automatic differentiation through the trunk, exactly as in PI-DeepONet.
# --------------------------------------------------------------------------- #
class DeepONetLite(torch.nn.Module):
    ARCH = "deeponet"

    def __init__(self, d, n_sensors, p=128, H=256, n_freq=32):
        super().__init__()
        self.IN_DIM = d
        self.branch = torch.nn.Sequential(
            torch.nn.Linear(n_sensors, H), torch.nn.Tanh(),
            torch.nn.Linear(H, H), torch.nn.Tanh(),
            torch.nn.Linear(H, p))
        self.ff = FourierFeatures(d, n_freq, 5.0, seed=7)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(self.ff.out_dim, H), torch.nn.Tanh(),
            torch.nn.Linear(H, H), torch.nn.Tanh(),
            torch.nn.Linear(H, p), torch.nn.Tanh())
        self.b0 = torch.nn.Parameter(torch.zeros(1))
        self.log_var = torch.nn.Parameter(torch.zeros(1))

    def encode(self, sc, sv):
        return self.branch(sv.squeeze(-1))                 # (B, p)

    def decode(self, z, x):
        t = self.trunk(self.ff(x))                         # (Q, p)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        u = z @ t.T + self.b0                              # (B, Q)
        lv = self.log_var.expand_as(u)
        return u.unsqueeze(-1), lv.unsqueeze(-1)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z


# --------------------------------------------------------------------------- #
def coarse_indices(grid_shape, k):
    """Indices of the every-k-th sub-grid inside the flattened fine grid."""
    idx = np.arange(int(np.prod(grid_shape))).reshape(grid_shape)
    sl = tuple(slice(None, None, k) for _ in grid_shape)
    return np.ascontiguousarray(idx[sl].reshape(-1)), idx[sl].shape


def true_field_residual_ratio(ds, idx, grid_shape, pde, n_check=200):
    """RMS(discrete residual on TRUE fields) / RMS(field) restricted to a grid.
    Large ratio => the residual operator disagrees with how the data was made."""
    res = RESIDUALS.get(pde)
    if res is None:
        return float("nan")
    try:
        sub = D.ReconDataset(pde, ds.coords[idx], ds.U[:n_check][:, idx],
                             _slice_aux_points(ds.aux, idx), grid_shape)
        ok, ratio = E.residual_validity(sub, n_check=n_check)
        return float(ratio)
    except Exception as exc:                                # diagnostic only
        return float("nan")


def _slice_aux_points(aux, idx):
    out = {}
    for k, v in aux.items():
        if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] > max(idx):
            out[k] = v[:, idx]
        else:
            out[k] = v
    return out


def train_cell(ds_tr, ds_va, cfg, arch, sup_idx, col_idx, sensor_idx, w_phys,
               fixed_sensors=None, log=None):
    """One factorial cell. sup_idx: where labels are given (data resolution).
    col_idx: where the residual is imposed (None = no physics)."""
    dev = cfg["device"]
    coords = E._t(ds_tr.coords, dev)
    mean, std = float(ds_tr.U.mean()), float(ds_tr.U.std() + 1e-8)
    U = ((ds_tr.U - mean) / std).astype(np.float32)
    Un = torch.tensor(U, device=dev)
    torch.manual_seed(1234)
    if arch == "deeponet":
        # DeepONet's branch net requires a FIXED sensor layout (its input is the
        # vector of readings at those sensors), unlike our variable-layout encoder.
        model = DeepONetLite(ds_tr.d, len(fixed_sensors)).to(dev)
    else:
        model = build_model(arch, ds_tr.d).to(dev)
    model._norm = (mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=1e-5)
    res = RESIDUALS.get(ds_tr.pde) if col_idx is not None else None
    rng = np.random.default_rng(cfg["seed"])
    sup_t = torch.tensor(sup_idx, dtype=torch.long, device=dev)
    n_col = cfg["n_col"]
    curve = []
    for it in range(cfg["steps"]):
        opt.zero_grad()
        b = rng.choice(ds_tr.N, size=min(cfg["batch"], ds_tr.N), replace=False)
        if arch == "deeponet":
            sidx = fixed_sensors                    # fixed layout (DeepONet)
        else:
            S = int(rng.integers(cfg["s_min"], cfg["s_max"] + 1))
            sidx = rng.choice(sensor_idx, size=min(S, len(sensor_idx)), replace=False)
        sc = coords[torch.tensor(sidx, dtype=torch.long, device=dev)].unsqueeze(0).expand(len(b), -1, -1)
        sv = Un[torch.tensor(b, device=dev)][:, torch.tensor(sidx, dtype=torch.long, device=dev)].unsqueeze(-1)
        z = model.encode(sc, sv)
        u, lv = model.decode(z, coords[sup_t])
        u = u.squeeze(-1); lv = lv.squeeze(-1)
        tgt = Un[torch.tensor(b, device=dev)][:, sup_t]
        loss_d = ((u - tgt) ** 2).mean()
        loss = loss_d + cfg["w_uq"] * (0.5 * (torch.exp(-lv) * (u - tgt) ** 2 + lv)).mean()
        phys_val = 0.0
        if res is not None:
            ci = rng.choice(col_idx, size=min(n_col, len(col_idx)), replace=False)
            rr = []
            for bi, bb in enumerate(b[: cfg["phys_batch"]]):
                xa = E.aux_for(ds_tr.aux, int(bb), ci, dev)
                zb = z[bi]

                def u_fn(x, zb=zb):
                    uu, _ = model.decode(zb.unsqueeze(0), x)
                    return uu[0] * std + mean
                rr.append(res(u_fn, coords[torch.tensor(ci, dtype=torch.long, device=dev)], xa))
            r = torch.cat(rr, 0).reshape(-1)
            r = torch.nan_to_num(r.clamp(-1e6, 1e6), nan=0.0)
            scale = r.detach().pow(2).mean().sqrt() + 1e-8
            l_p = (r / scale).pow(2).mean()
            phys_val = float(l_p.detach())
            loss = loss + w_phys * l_p
        loss.backward()
        allp = [p for p in model.parameters() if p.requires_grad]
        if all(torch.isfinite(p.grad).all() for p in allp if p.grad is not None):
            torch.nn.utils.clip_grad_norm_(allp, 1.0)
            opt.step()
        else:
            opt.zero_grad()
        sched.step()
        if log and (it % max(1, cfg["steps"] // 6) == 0 or it == cfg["steps"] - 1):
            print(f"      it={it:6d} data={loss_d.item():.3e} phys={phys_val:.3e}")
    return model


@torch.no_grad()
def eval_cell(model, ds_te, cfg, eval_idx, sensor_idx, n_sensors, seeds=(0, 1, 2),
              force_sidx=None):
    dev = cfg["device"]; mean, std = model._norm
    coords = E._t(ds_te.coords, dev)
    eval_t = torch.tensor(eval_idx, dtype=torch.long, device=dev)
    rels = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(cfg.get("eval_fields", 20), ds_te.N)):
            sidx = (force_sidx if force_sidx is not None else
                    rng.choice(sensor_idx, size=min(n_sensors, len(sensor_idx)), replace=False))
            sv = torch.tensor((ds_te.U[k, sidx] - mean) / std, dtype=torch.float32,
                              device=dev).unsqueeze(0).unsqueeze(-1)
            sc = coords[torch.tensor(sidx, dtype=torch.long, device=dev)].unsqueeze(0)
            z = model.encode(sc, sv)
            u, _ = model.decode(z, coords[eval_t])
            u_hat = u[0, :, 0].float().cpu().numpy() * std + mean
            u_true = ds_te.U[k, eval_idx]
            rels.append(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
    return float(np.mean(rels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="darcy2d")
    ap.add_argument("--data_dir", default=D.find_data_dir())
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=400, help="fields to load (fine res)")
    ap.add_argument("--n_fields", type=int, nargs="+", default=[400],
                    help="training-set sizes to sweep (coverage axis)")
    ap.add_argument("--coarse", type=int, default=4, help="downsampling factor k")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n_col", type=int, default=1000)
    ap.add_argument("--phys_batch", type=int, default=2)
    ap.add_argument("--w_phys", type=float, default=1.0)
    ap.add_argument("--n_sensors", type=int, default=100)
    ap.add_argument("--eval_fields", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arch", nargs="+", default=["ip"], choices=["ip", "base", "deeponet"])
    ap.add_argument("--cells", nargs="+",
                    default=["coarse/none", "coarse/coarse", "coarse/fine",
                             "fine/none", "fine/fine"],
                    help="data/residual resolution combinations")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--tag", default="resstudy")
    args = ap.parse_args()

    print(f"[code] TRIDENT {E.__version__}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== RESOLUTION STUDY | pde={args.pde} device={dev} ===")
    full = D.load_recon(args.pde, path=None if args.demo else args.data_dir,
                        n=args.n, sub=1, demo=args.demo)
    fine_idx = np.arange(full.Q)
    c_idx, c_shape = coarse_indices(full.grid_shape, args.coarse)
    print(f"  fine grid {full.grid_shape} Q={full.Q} | coarse grid {c_shape} "
          f"Q={len(c_idx)} (k={args.coarse})")

    diagnostic_train, _ = full.split(int(0.9 * int(0.85 * min(min(args.n_fields), full.N))))
    r_fine = true_field_residual_ratio(diagnostic_train, fine_idx, full.grid_shape, args.pde)
    r_coarse = true_field_residual_ratio(diagnostic_train, c_idx, c_shape, args.pde)
    print(f"  [check] true-field residual ratio: fine={r_fine:.3f}  coarse={r_coarse:.3f}"
          f"   (small = operator agrees with the data)")

    out_dir = args.out_dir or E.run_output_dir(f"resstudy_{args.pde}_{args.tag}")
    rows = {}
    for n_tr in args.n_fields:
        sub = D.ReconDataset(full.pde, full.coords, full.U[:n_tr],
                             _slice_aux_fields(full.aux, n_tr), full.grid_shape)
        tr, te = sub.split(max(1, int(0.85 * sub.N)))
        tr2, va = tr.split(max(1, int(0.9 * tr.N)))
        # sensors always live on the coarse (physical) grid, for every cell
        rng0 = np.random.default_rng(0)
        sensor_pool = c_idx
        fixed_sensors = rng0.choice(sensor_pool, size=min(args.n_sensors, len(sensor_pool)),
                                    replace=False)
        cfg = dict(device=dev, lr=1e-3, steps=args.steps, batch=args.batch,
                   s_min=max(10, args.n_sensors // 2), s_max=args.n_sensors,
                   n_col=args.n_col, phys_batch=args.phys_batch, w_uq=0.1, seed=0,
                   eval_fields=args.eval_fields)
        for arch in args.arch:
            for cell in args.cells:
                dat, phy = cell.split("/")
                sup = c_idx if dat == "coarse" else fine_idx
                col = None if phy == "none" else (c_idx if phy == "coarse" else fine_idx)
                if col is not None and RESIDUALS.get(args.pde) is None:
                    print(f"  [skip] {cell}: no residual for {args.pde}")
                    continue
                key = f"N{n_tr}|{arch}|{cell}"
                print(f"\n  [{key}] labels@{dat} ({len(sup)} pts)  "
                      f"residual@{phy}  training...")
                model = train_cell(tr2, va, cfg, arch, sup, col, sensor_pool,
                                   args.w_phys, fixed_sensors=fixed_sensors, log=True)
                fs = fixed_sensors if arch == "deeponet" else None
                rf = eval_cell(model, te, cfg, fine_idx, sensor_pool,
                               args.n_sensors, args.seeds, force_sidx=fs)
                rc = eval_cell(model, te, cfg, c_idx, sensor_pool,
                               args.n_sensors, args.seeds, force_sidx=fs)
                rows[key] = {"relL2_fine_eval": rf, "relL2_coarse_eval": rc,
                             "n_train": int(tr2.N), "params": count_params(model)}
                print(f"    -> relL2 fine-grid eval = {rf:.4e} | "
                      f"coarse-grid eval = {rc:.4e}")

    print("\n================  RESOLUTION STUDY SUMMARY  ================")
    print(f"{'setting':38s} {'fine-eval':>12s} {'coarse-eval':>12s}")
    print("-" * 66)
    for k, v in rows.items():
        print(f"{k:38s} {v['relL2_fine_eval']:12.4e} {v['relL2_coarse_eval']:12.4e}")
    print("\nRead: compare '*/none' with '*/coarse' and '*/fine' within each")
    print("(N, arch) block. Physics helps iff a residual cell beats its 'none'")
    print("row -- especially 'coarse/fine' under fine-grid evaluation, which is")
    print("the PINO mechanism (coarse labels + higher-resolution residual).")
    os.makedirs(out_dir, exist_ok=True)
    meta = {"rows": rows, "residual_ratio_fine": r_fine,
            "residual_ratio_coarse": r_coarse, "args": vars(args)}
    with open(os.path.join(out_dir, "resstudy.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print("wrote", os.path.join(out_dir, "resstudy.json"))


def _slice_aux_fields(aux, n):
    out = {}
    for k, v in aux.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] >= n:
            out[k] = v[:n]
        else:
            out[k] = v
    out["_N"] = n
    return out


if __name__ == "__main__":
    main()
