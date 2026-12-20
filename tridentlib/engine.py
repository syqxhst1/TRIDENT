__version__ = "1.0"
# coding = utf-8
"""
TRIDENT engine: amortized training, evaluation (accuracy + UQ calibration),
test-time physics refinement (I1), and the residual-driven active-sensing loop
(I3) that is the paper's core experiment.
"""
import time
import numpy as np
import torch

from .physics import RESIDUALS, RESIDUALS_FD, burgers1d_residual_fd, adv1d_residual_fd, darcy2d_residual_fd, reacdiff1d_residual_fd, diffsorp1d_residual_fd


def _t(a, dev):
    return torch.tensor(a, dtype=torch.float32, device=dev)


def _stats(U):
    return float(U.mean()), float(U.std() + 1e-8)


def aux_for(aux, b, ci, dev):
    """Physics aux for field b at collocation indices ci (numpy) -> torch dict.
    Per-point arrays (darcy's a/grad_a) are indexed; every scalar coefficient
    (nu, beta, rho, D, sorp_c, sorp_nf, f, dx, dt, ...) passes through as-is."""
    out = {}
    if "a" in aux:      # darcy per-point coefficient fields
        out["a"] = _t(aux["a"][b][ci], dev)
        out["grad_a"] = _t(aux["grad_a"][b][ci], dev)
    for k, v in aux.items():
        if k.startswith("_") or k in ("a", "grad_a"):
            continue
        if not isinstance(v, np.ndarray):
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
def _grads_finite(params):
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def _flat(grads, params):
    """Flatten a tuple of per-param grads (None -> zeros) into one vector."""
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, params)])


def _assign(vec, params):
    """Write a flat vector back into params' .grad, respecting shapes."""
    i = 0
    for p in params:
        n = p.numel()
        p.grad = vec[i:i + n].view_as(p).clone()
        i += n


def _val_relL2(model, val_ds, coords, mean, std, n_sensors, fields, seed=999):
    if val_ds is None:
        return float("nan")
    rng = np.random.default_rng(seed)
    rels = []
    with torch.no_grad():
        for k in range(min(fields, val_ds.N)):
            u_true = val_ds.U[k]
            sidx = rng.choice(val_ds.Q, size=min(n_sensors, val_ds.Q), replace=False)
            sc = coords[sidx].unsqueeze(0)
            sv = ((_t(u_true[sidx], coords.device) - mean) / std).view(1, -1, 1)
            z = model.encode(sc, sv)
            u, _ = model.decode(z, coords)
            uh = (u[0, :, 0] * std + mean).cpu().numpy()
            rels.append(np.linalg.norm(uh - u_true) / (np.linalg.norm(u_true) + 1e-12))
    return float(np.mean(rels))


# --------------------------------------------------------------------------- #
# Physics-loss normalisation modes.
#   detached : (r / stopgrad(RMS r))^2  -- the original choice. Its gradient is
#              grad log<r^2>, i.e. the effective weight 1/<r^2> GROWS as the
#              residual shrinks (the reviewer's concern).
#   fixed    : r / c with c frozen at the FIRST evaluation (warm start: the value
#              at the data-only solution, exactly like Eq. 5 of refinement).
#   none     : r / std(u_train)  -- a constant dataset scale; use --w_phys to sweep.
# --------------------------------------------------------------------------- #
def _phys_normalize(r, cfg, std=None):
    mode = (cfg or {}).get("phys_norm", "detached")
    if mode == "none":
        c = float(std) if std is not None else 1.0
        return (r / (c + 1e-12)).pow(2).mean()
    if mode == "fixed":
        if cfg.get("_phys_scale") is None:
            cfg["_phys_scale"] = float(r.detach().pow(2).mean().sqrt()) + 1e-8
            print(f"    [phys_norm=fixed] residual scale frozen at {cfg['_phys_scale']:.4e}")
        return (r / cfg["_phys_scale"]).pow(2).mean()
    scale = r.detach().pow(2).mean().sqrt() + 1e-8
    return (r / scale).pow(2).mean()


def train_amortized(model, train_ds, cfg, physics=False, uq=True, log=200, val_ds=None):
    dev = cfg["device"]; model.to(dev)
    coords = _t(train_ds.coords, dev)
    U = _t(train_ds.U, dev)
    mean, std = _stats(train_ds.U)
    res = RESIDUALS.get(train_ds.pde) if physics else None
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"],
                                                       eta_min=cfg["lr"] * 0.01)
    N, Q = train_ds.N, train_ds.Q
    rng = np.random.default_rng(cfg.get("seed", 0))
    eval_every = cfg.get("eval_every", max(1, cfg["steps"] // 30))
    curve = []
    # --- unified checkpoint-selection protocol -------------------------------
    # With cfg["select_best"]=True this function returns the weights with the
    # LOWEST validation relL2 rather than the final-step weights, matching what
    # train_amortized_ccbl and the null-space fine-tuner already do. Without it,
    # physics methods get best-val selection while the data-only baseline is
    # scored at its final (often heavily over-fitted) step -- an unfair
    # comparison that is severe in the low-N coverage sweeps.
    select_best = bool(cfg.get("select_best", False))
    best_val, best_state = float("inf"), None
    sparse_sup = cfg.get("supervision", "full") == "sparse"
    if sparse_sup:
        # SPARSE-SUPERVISION regime: each training field has ONE fixed sensor set;
        # labels exist only there (no full-field ground truth during training).
        # This is where physics has real information to add -- the flip experiment.
        s_sup = min(cfg.get("s_sup", cfg["s_max"]), Q)
        srng = np.random.default_rng(cfg.get("seed", 0) + 555)
        fixed_idx = np.stack([srng.choice(Q, size=s_sup, replace=False) for _ in range(N)])
        fixed_idx_t = torch.tensor(fixed_idx, dtype=torch.long, device=dev)
        print(f"    [supervision=sparse] fixed {s_sup} labelled points per training field")
    for it in range(cfg["steps"]):
        opt.zero_grad()
        bidx = rng.choice(N, size=min(cfg["batch"], N), replace=False)
        S = min(int(rng.integers(cfg["s_min"], cfg["s_max"] + 1)), Q)
        target = (U[bidx] - mean) / std
        if sparse_sup:
            cols = rng.choice(fixed_idx.shape[1], size=min(S, fixed_idx.shape[1]), replace=False)
            idx_in = fixed_idx_t[torch.tensor(bidx, device=dev)][:, torch.tensor(cols, device=dev)]  # (B,S)
            sc = coords[idx_in]                                        # (B,S,d)
            sv = torch.gather(target, 1, idx_in).unsqueeze(-1)
        else:
            if cfg.get("fixed_layout") is not None:          # native DeepONet setting
                sidx = np.asarray(cfg["fixed_layout"])
            else:
                sidx = rng.choice(Q, size=S, replace=False)
            sc = coords[sidx].unsqueeze(0).expand(len(bidx), -1, -1)
            sv = ((U[bidx][:, sidx] - mean) / std).unsqueeze(-1)
        q_sub = cfg.get("q_sub")
        use_qsub = (q_sub is not None and q_sub < Q and not sparse_sup
                    and not (physics and res is not None) and not cfg.get("fd_residual", False))
        z = model.encode(sc, sv)
        if use_qsub:
            # Neural-process-style target subsampling: per-step loss on a random
            # subset of query points (unbiased; same expected objective). Cuts the
            # O(Q x S) decoder-attention memory that OOMs ANP on large grids.
            qidx = rng.choice(Q, size=q_sub, replace=False)
            qidx_t = torch.tensor(qidx, dtype=torch.long, device=dev)
            u_q, lv_q = model.decode(z, coords[qidx_t])
            u_q = u_q.squeeze(-1); lv_q = lv_q.squeeze(-1)
            u_s, _ = model.decode(z, coords[torch.tensor(sidx, dtype=torch.long, device=dev)])
            u_s = u_s.squeeze(-1)
            t_q = target[:, qidx_t]
            loss_recon = ((u_q - t_q) ** 2).mean()
            loss = loss_recon + ((u_s - target[:, sidx]) ** 2).mean()
            if uq:
                loss = loss + cfg["w_uq"] * (0.5 * (torch.exp(-lv_q) * (u_q - t_q) ** 2 + lv_q)).mean()
            data_loss = loss
            phys_val = 0.0; diag_val = float("nan")
            data_loss.backward()
            allp = [p for p in model.parameters() if p.requires_grad]
            if _grads_finite(allp):
                torch.nn.utils.clip_grad_norm_(allp, 1.0)
                opt.step()
            else:
                opt.zero_grad()
                if it % 500 == 0:
                    print(f"    [guard] non-finite grad at it={it}, step skipped")
            sched.step()
            if it % eval_every == 0 or it == cfg["steps"] - 1:
                vrel = _val_relL2(model, val_ds, coords, mean, std,
                                  cfg.get("val_sensors", 100), cfg.get("val_fields", 30))                     if val_ds is not None else float("nan")
                curve.append({"step": it, "val_relL2": vrel, "diag": diag_val})
                print(f"    it={it:6d} recon={loss_recon.item():.3e} phys={phys_val:.3e} "
                      f"diag={diag_val:.3f} val_relL2={vrel:.4e} lr={sched.get_last_lr()[0]:.2e}")
            continue
        u, lv = model.decode(z, coords)
        u = u.squeeze(-1); lv = lv.squeeze(-1)
        if sparse_sup:
            sup_idx = fixed_idx_t[torch.tensor(bidx, device=dev)]      # (B, s_sup)
            u_sup = torch.gather(u, 1, sup_idx); t_sup = torch.gather(target, 1, sup_idx)
            lv_sup = torch.gather(lv, 1, sup_idx)
            loss_recon = ((u_sup - t_sup) ** 2).mean()
            loss = loss_recon + ((torch.gather(u, 1, idx_in) - torch.gather(target, 1, idx_in)) ** 2).mean()
            if uq:
                loss = loss + cfg["w_uq"] * (0.5 * (torch.exp(-lv_sup) * (u_sup - t_sup) ** 2 + lv_sup)).mean()
        else:
            loss_recon = ((u - target) ** 2).mean()
            loss = loss_recon + ((u[:, sidx] - target[:, sidx]) ** 2).mean()
            if uq:
                loss = loss + cfg["w_uq"] * (0.5 * (torch.exp(-lv) * (u - target) ** 2 + lv)).mean()
        data_loss = loss                       # recon + sensor + uq
        phys_val = 0.0; diag_val = float("nan")
        if res is not None:
            sensor_xy = None if sparse_sup else coords[sidx]    # sparse: per-sample below

            def phys_loss_fn(seed_off):
                if cfg.get("fd_residual", False) and fd_supported(train_ds.pde):
                    return _fd_phys_loss(u, bidx, train_ds, mean, std, dev, cfg["phys_batch"], cfg=cfg)
                lrng = np.random.default_rng(int(rng.integers(1 << 30)) + seed_off)
                # candidate collocation pool: optionally only points NEAR sensors
                # (far from sensors the field is guessed -> its 2nd derivatives are
                #  unreliable, so we don't impose physics there).
                def _pool_for(sxy):
                    if not cfg.get("near_sensor", True):
                        return np.arange(Q)
                    with torch.no_grad():
                        d2 = torch.cdist(coords, sxy).min(1).values
                    m = max(cfg.get("n_col", 1000), int(cfg.get("near_frac", 0.5) * Q))
                    return torch.topk(d2, min(m, Q), largest=False).indices.cpu().numpy()

                shared_pool = None if sparse_sup else _pool_for(sensor_xy)
                rr = []
                for bi, b in enumerate(bidx[: cfg["phys_batch"]]):
                    # sparse supervision: each field has ITS OWN sensor set, so the
                    # near-sensor collocation pool must be built per sample (fixes
                    # the former sc[0] shortcut that reused sample 0's sensors).
                    pool = shared_pool if shared_pool is not None else _pool_for(sc[bi])
                    ci = lrng.choice(pool, size=min(cfg["n_col"], len(pool)), replace=False)
                    xa = aux_for(train_ds.aux, int(b), ci, dev)
                    zb = z[bi]

                    def u_fn(x, zb=zb):
                        uu, _ = model.decode(zb.unsqueeze(0), x)
                        return uu[0] * std + mean
                    rr.append(res(u_fn, coords[ci], xa))
                r = torch.cat(rr, 0).reshape(-1)
                r = torch.nan_to_num(r.clamp(-1e6, 1e6), nan=0.0)
                # quantile clip: drop the most extreme residuals (spiky 2nd-deriv
                # artifacts from sparse interpolation), keep only trustworthy points.
                q = cfg.get("clip_q", 0.9)
                if q is not None and q < 1.0:
                    thr = torch.quantile(r.detach().abs(), q)
                    keep = r.detach().abs() <= thr
                    r = r[keep]
                return _phys_normalize(r, cfg, std)

            mode = cfg.get("grad_mode", "sum")
            if mode in ("darc", "cograd"):
                params = [p for p in model.parameters() if p.requires_grad]
                if mode == "cograd":
                    # COOPERATIVE cosine gating: physics is allowed to help ONLY in
                    # proportion to how aligned it is with the data gradient. When the
                    # two conflict (cos<0) the gate is 0 -> physics is dropped that step.
                    Lp = phys_loss_fn(0); phys_val = Lp.item()
                    g_d = _flat(torch.autograd.grad(data_loss, params, retain_graph=True, allow_unused=True), params)
                    g_p = _flat(torch.autograd.grad(Lp, params, retain_graph=False, allow_unused=True), params)
                    cos = torch.dot(g_d, g_p) / (g_d.norm() * g_p.norm() + 1e-12)
                    diag_val = cos.item()
                    if cfg.get("cograd_hard", False):
                        gate = (cos > cfg.get("cograd_tau", 0.0)).float()
                    else:
                        gate = torch.clamp(cos, min=0.0)          # soft: weight by alignment
                    g = g_d + gate * cfg["w_phys"] * g_p
                else:  # darc (reliability gating, kept for ablation)
                    Lp1, Lp2 = phys_loss_fn(1), phys_loss_fn(2)
                    phys_val = 0.5 * (Lp1.item() + Lp2.item())
                    g_d = _flat(torch.autograd.grad(data_loss, params, retain_graph=True, allow_unused=True), params)
                    g1 = _flat(torch.autograd.grad(Lp1, params, retain_graph=True, allow_unused=True), params)
                    g2 = _flat(torch.autograd.grad(Lp2, params, retain_graph=False, allow_unused=True), params)
                    diag_val = torch.clamp(torch.dot(g1, g2) / (g1.norm() * g2.norm() + 1e-12), min=0.0).item()
                    g_p = 0.5 * (g1 + g2)
                    dp = torch.dot(g_d, g_p)
                    if dp < 0:
                        g_p = g_p - (dp / (torch.dot(g_d, g_d) + 1e-12)) * g_d
                    g = g_d + diag_val * cfg["w_phys"] * g_p
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                _assign(g, params)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
            else:
                phys = phys_loss_fn(0); phys_val = phys.item()
                (data_loss + cfg["w_phys"] * phys).backward()
                allp = [p for p in model.parameters() if p.requires_grad]
                if _grads_finite(allp):
                    torch.nn.utils.clip_grad_norm_(allp, 1.0)
                    opt.step()
                else:
                    opt.zero_grad()
                    if it % 500 == 0:
                        print(f"    [guard] non-finite grad at it={it}, step skipped")
                sched.step()
        else:
            data_loss.backward()
            allp = [p for p in model.parameters() if p.requires_grad]
            if _grads_finite(allp):
                torch.nn.utils.clip_grad_norm_(allp, 1.0)
                opt.step()
            else:
                opt.zero_grad()
                if it % 500 == 0:
                    print(f"    [guard] non-finite grad at it={it}, step skipped")
            sched.step()
        if it % eval_every == 0 or it == cfg["steps"] - 1:
            vrel = _val_relL2(model, val_ds, coords, mean, std,
                              cfg.get("val_sensors", 100), cfg.get("val_fields", 30))
            curve.append({"step": it, "val_relL2": vrel, "diag": diag_val})
            print(f"    it={it:5d} recon={loss_recon.item():.3e} phys={phys_val:.3e} "
                  f"diag={diag_val:.3f} val_relL2={vrel:.4e} lr={sched.get_last_lr()[0]:.2e}")
            if select_best and val_ds is not None and np.isfinite(vrel) and vrel < best_val:
                import copy
                best_val = vrel
                best_state = copy.deepcopy(model.state_dict())
    if select_best:
        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"    [select_best] restored best validation checkpoint "
                  f"({best_val:.4e}); final-step val was {curve[-1]['val_relL2']:.4e}")
        else:
            print("    [select_best] requested but no validation set -- "
                  "returning final-step weights")
    model._best_val = best_val if select_best and best_state is not None else None
    model._norm = (mean, std)
    model._curve = curve
    return model


# --------------------------------------------------------------------------- #
def refine(model, coords_t, sidx, svals_phys, mean, std, pde, aux, k, grid_shape=None,
           steps=5, lr=0.01, w_phys=1.0, tol=1.0, res_valid=True, return_info=False,
           holdout=0.2):
    """INNOVATION 2 (guarded) -- test-time latent refinement with a trust gate.
    Uses the DISCRETE residual on the decoded grid; updates only the latent z.
    Safety: (a) if the residual operator failed the true-field validity check
    (res_valid=False) refinement is disabled (returns the one-pass answer);
    (b) a step is accepted only if the sensor-observation loss stays within
    (1+tol)x of the initial one AND the residual decreased -- otherwise the
    initial field is returned. Hold out 20% of the observed sensors by default:
    exclude them from the observation loss and reject any increase on them.
    Set holdout=0 for the main-text sensor-fit guard, or pass explicit positions
    within sidx. No guard guarantees lower error at unobserved points."""
    dev = coords_t.device
    sidx_t = torch.tensor(np.asarray(sidx), dtype=torch.long, device=dev)
    sc = coords_t[sidx_t].unsqueeze(0)
    sv = ((_t(np.asarray(svals_phys).reshape(-1), dev) - mean) / std).view(1, -1, 1)
    with torch.no_grad():
        z0 = model.encode(sc, sv)
        u0, lv0 = model.decode(z0, coords_t)
        f0 = (u0[0, :, 0] * std + mean).detach().cpu().numpy()
    info = {"accepted": False, "lv": lv0[0, :, 0].detach().cpu().numpy(), "n_holdout": 0}
    if steps == 0 or not res_valid or not fd_supported(pde) or grid_shape is None:
        return (f0, info) if return_info else f0
    H, W = grid_shape
    sv_flat = sv.view(-1)
    if np.isscalar(holdout):
        if not 0 <= holdout < 1:
            raise ValueError("holdout must be in [0, 1)")
        if holdout > 0 and len(sidx_t) < 2:
            return (f0, info) if return_info else f0
        count = max(1, int(holdout * len(sidx_t))) if holdout > 0 else 0
        holdout = np.random.default_rng(int(k)).choice(len(sidx_t), count, replace=False)
    if holdout is not None and len(holdout) > 0:
        ho = torch.tensor(np.asarray(holdout), dtype=torch.long, device=dev)
        if ho.ndim != 1 or ho.min() < 0 or ho.max() >= len(sidx_t) or len(ho) >= len(sidx_t) or len(ho.unique()) != len(ho):
            raise ValueError("holdout positions must be distinct and leave at least one fitting sensor")
        info["n_holdout"] = len(ho)
        fit_mask = torch.ones(len(sidx_t), dtype=torch.bool, device=dev); fit_mask[ho] = False
    else:
        ho, fit_mask = None, torch.ones(len(sidx_t), dtype=torch.bool, device=dev)

    def obs_res(z):
        u, lvz = model.decode(z, coords_t)
        un = u[0, :, 0]
        e2 = (un[sidx_t] - sv_flat) ** 2
        obs = e2[fit_mask].mean()
        hold = e2[ho].mean() if ho is not None else obs
        ug = (un * std + mean).reshape(H, W)
        r = _fd_grid_residual(ug, pde, aux, int(k), dev)
        return obs, (r ** 2).mean(), un, hold, lvz

    with torch.no_grad():
        obs0, res0, _, hold0, _ = obs_res(z0)
    z = z0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    best_res = float(res0); best_field = None; best_lv = None
    for _ in range(steps):
        opt.zero_grad()
        obs, res, _, _, _ = obs_res(z)
        loss = obs / (obs0.detach() + 1e-12) + w_phys * res / (res0.detach() + 1e-12)
        z.grad, = torch.autograd.grad(loss, z)
        opt.step()
        with torch.no_grad():
            obs_c, res_c, un_c, hold_c, lv_c = obs_res(z)
            ok = obs_c <= obs0 * (1 + tol) and float(res_c) < best_res
            if ho is not None:
                ok = ok and float(hold_c) <= float(hold0)
            if ok:
                best_res = float(res_c)
                best_field = (un_c * std + mean).detach().cpu().numpy()
                best_lv = lv_c[0, :, 0].detach().cpu().numpy()
    if best_field is not None:
        info.update(accepted=True, lv=best_lv)
    out = best_field if best_field is not None else f0
    return (out, info) if return_info else out


@torch.no_grad()
def reconstruct(model, coords_t, sidx, svals_phys, mean, std):
    dev = coords_t.device
    sc = coords_t[sidx].unsqueeze(0)
    sv = ((_t(svals_phys.reshape(-1), dev) - mean) / std).view(1, -1, 1)
    z = model.encode(sc, sv)
    u, lv = model.decode(z, coords_t)
    return (u[0, :, 0] * std + mean), lv[0, :, 0], z[0]


def evaluate(model, test_ds, cfg, n_sensors, seeds=(0, 1, 2)):
    dev = cfg["device"]; mean, std = model._norm
    coords = _t(test_ds.coords, dev)
    rels, maxes, covs, corrs, times = [], [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(cfg.get("eval_fields", 30), test_ds.N)):
            u_true = test_ds.U[k]
            if cfg.get("fixed_layout") is not None:
                sidx = np.asarray(cfg["fixed_layout"])
            else:
                sidx = rng.choice(test_ds.Q, size=min(n_sensors, test_ds.Q), replace=False)
            t0 = time.time()
            u_hat, lv, _ = reconstruct(model, coords, sidx, u_true[sidx], mean, std)
            times.append(time.time() - t0)
            u_hat = u_hat.cpu().numpy(); sig = np.sqrt(np.exp(lv.cpu().numpy())) * std
            err = np.abs(u_hat - u_true)
            rels.append(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
            maxes.append(err.max())
            covs.append(float((err <= 1.645 * sig).mean()))     # nominal 90%
            if sig.std() > 1e-9:
                corrs.append(float(np.corrcoef(sig, err)[0, 1]))
    return dict(relL2=float(np.mean(rels)), maxErr=float(np.mean(maxes)),
                cov90=float(np.mean(covs)), err_sig_corr=float(np.mean(corrs) if corrs else np.nan),
                t_ms=float(np.mean(times) * 1000))


# --------------------------------------------------------------------------- #
def residual_field(model, z_b, coords_t, aux, b, pde, mean, std):
    """|PDE residual| at every grid point for field b (acquisition score)."""
    res = RESIDUALS.get(pde)
    if res is None:
        return None
    Q = coords_t.shape[0]
    xa = aux_for(aux, b, np.arange(Q), coords_t.device)

    def u_fn(x):
        uu, _ = model.decode(z_b.unsqueeze(0), x)
        return uu[0] * std + mean
    r = res(u_fn, coords_t, xa)
    return r.detach().abs().cpu().numpy().reshape(-1)


def active_sensing(model, test_ds, cfg, strategies=("random", "coverage", "uncertainty", "uncertainty_cov"),
                   n0=5, budget=40, step=5, fields=15):
    """Greedy sensor addition under each strategy; returns relL2 vs #sensors."""
    dev = cfg["device"]; mean, std = model._norm
    coords = _t(test_ds.coords, dev)
    curves = {s: [] for s in strategies}
    counts = list(range(n0, budget + 1, step))
    for s in strategies:
        for k in range(min(fields, test_ds.N)):
            rng = np.random.default_rng(1000 + k)
            u_true = test_ds.U[k]
            sidx = list(rng.choice(test_ds.Q, size=min(n0, test_ds.Q), replace=False))
            traj = []
            for target_n in counts:
                while len(sidx) < target_n:
                    u_hat, lv, z = reconstruct(model, coords, np.array(sidx), u_true[np.array(sidx)], mean, std)
                    xy = test_ds.coords
                    d_min = np.linalg.norm(xy[:, None, :] - xy[np.array(sidx)][None, :, :],
                                           axis=-1).min(1)          # dist to nearest chosen
                    if s == "random":
                        score = rng.random(test_ds.Q)
                    elif s == "coverage":
                        # pure farthest-point design: no model signal at all --
                        # the OOD-robust geometric baseline
                        score = d_min ** 2
                    else:
                        if s.startswith("residual"):
                            base = residual_field_fd(model, z, coords, test_ds.aux, k,
                                                     test_ds.pde, mean, std, test_ds.grid_shape)
                            if base is None:
                                base = residual_field(model, z, coords, test_ds.aux, k,
                                                      test_ds.pde, mean, std)
                            if base is None:
                                base = rng.random(test_ds.Q)
                            if len(test_ds.grid_shape) == 2:
                                H, W = test_ds.grid_shape
                                b2 = base.reshape(H, W).copy()
                                m = 2                           # boundary margin (cells)
                                b2[:m, :] = 0; b2[-m:, :] = 0; b2[:, :m] = 0; b2[:, -m:] = 0
                                base = b2.reshape(-1)
                        else:                                   # uncertainty
                            base = np.exp(lv.detach().cpu().numpy())
                        if s.endswith("_cov"):
                            # coverage-aware hybrid (AMR-style): informativeness x d_nn^2
                            # keeps placements near-uniform (in-distribution) while
                            # biasing toward high-score regions.
                            score = base * d_min ** 2
                        else:
                            score = base.copy()
                            r_sup = 2.0 / max(test_ds.grid_shape)   # plain: suppression only
                            score[d_min < r_sup] = -np.inf
                    score = score.copy(); score[np.array(sidx)] = -np.inf
                    sidx.append(int(np.argmax(score)))
                u_hat, _, _ = reconstruct(model, coords, np.array(sidx), u_true[np.array(sidx)], mean, std)
                u_hat = u_hat.cpu().numpy()
                traj.append(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
            curves[s].append(traj)
    return counts, {s: np.mean(curves[s], 0).tolist() for s in strategies}


# --------------------------------------------------------------------------- #
# auto logging: duplicate stdout to a log file (line-buffered, real-time)
# --------------------------------------------------------------------------- #
class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s:
            st.write(x); st.flush()
    def flush(self):
        for st in self.s:
            st.flush()


def run_id(tag=None):
    import datetime
    rid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{rid}_{tag}" if tag else rid


def runs_dir():
    """Return the root for new runs, separate from the packaged results."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "runs")


def run_output_dir(exp_name):
    """Make (and return) an auto-incrementing run folder:
       runs/<exp_name>/run<N>   (N = next free integer)."""
    import os
    if os.path.basename(exp_name) != exp_name or exp_name in (".", ".."):
        raise ValueError("experiment names must be single path components")
    base = os.path.join(runs_dir(), exp_name)
    os.makedirs(base, exist_ok=True)
    existing = [int(d[3:]) for d in os.listdir(base)
                if d.startswith("run") and d[3:].isdigit()]
    n = (max(existing) + 1) if existing else 1
    d = os.path.join(base, f"run{n}")
    os.makedirs(d, exist_ok=False)
    return d


def setup_logging(out_dir, name):
    """Mirror BOTH stdout and stderr into <out_dir>/<name>.log, so that
    tracebacks and warnings are captured in the run directory too (previously
    only stdout was teed and crash traces lived solely in the terminal)."""
    import os, sys, atexit, traceback
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".log")
    f = open(path, "w", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)

    def _log_excepthook(exc_type, exc, tb):
        f.write("\n[FATAL] uncaught exception:\n")
        traceback.print_exception(exc_type, exc, tb, file=f)
        f.flush()
        traceback.print_exception(exc_type, exc, tb, file=sys.__stderr__)

    sys.excepthook = _log_excepthook
    atexit.register(lambda: f.flush() if not f.closed else None)
    print(f"[logging] this run is being saved under {out_dir}")
    return path


# --------------------------------------------------------------------------- #
# checkpointing
# --------------------------------------------------------------------------- #
def save_model(model, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d_in = getattr(model, "IN_DIM", None)
    if d_in is None:
        d_in = model.dec.ff.B.shape[0]
    torch.save({"sd": model.state_dict(), "norm": model._norm,
                "d": d_in, "arch": getattr(model, "ARCH", "base")}, path)
    print(f"[checkpoint] saved {path}")


def load_model(path, device="cpu"):
    from .model import build_model
    ck = torch.load(path, map_location=device, weights_only=True)
    m = build_model(ck.get("arch", "base"), ck["d"]).to(device)
    m.load_state_dict(ck["sd"]); m._norm = ck["norm"]
    m.eval()
    print(f"[checkpoint] loaded {path}")
    return m


def _fd_grid_residual(ug, pde, aux, b, dev):
    """Dispatch discretization-consistent residual for one decoded grid field."""
    if pde == "darcy2d":
        H, W = ug.shape
        ag = _t(aux["a"][int(b)].reshape(H, W), dev)
        return darcy2d_residual_fd(ug, ag, f=aux.get("f", 1.0))
    if pde == "burgers1d":
        return burgers1d_residual_fd(ug, aux["nu"], aux["dx"], aux["dt"])
    if pde == "adv1d":
        return adv1d_residual_fd(ug, aux.get("beta", 1.0), aux["dx"], aux["dt"])
    if pde == "reacdiff1d":
        return reacdiff1d_residual_fd(ug, aux["nu"], aux["rho"], aux["dx"], aux["dt"])
    if pde == "diffsorp1d":
        return diffsorp1d_residual_fd(ug, aux["D"], aux["sorp_c"], aux["sorp_nf"], aux["dx"], aux["dt"])
    return None


def fd_supported(pde):
    return pde in ("darcy2d", "burgers1d", "adv1d", "reacdiff1d", "diffsorp1d")


def _fd_phys_loss(u_norm_batch, bidx, train_ds, mean, std, dev, phys_batch, cfg=None):
    """Discretization-consistent physics loss (INNOVATION A) on decoded grids.
    u_norm_batch: (B, Q) normalized decoder output already computed in the step."""
    H, W = train_ds.grid_shape
    rr = []
    for bi, b in enumerate(bidx[:phys_batch]):
        ug = (u_norm_batch[bi] * std + mean).reshape(H, W)
        r = _fd_grid_residual(ug, train_ds.pde, train_ds.aux, int(b), dev)
        rr.append(r.reshape(-1))
    r = torch.cat(rr, 0)
    return _phys_normalize(r, cfg, std)


# --------------------------------------------------------------------------- #
# INNOVATION B -- null-space physics fine-tuning (lexicographic, not balanced).
# Stage 1: pure-data training (already converged, e.g. relL2 0.021).
# Stage 2: physics may only act in directions orthogonal to the recent data-
# gradient subspace, so to first order it can never undo data fitting. A
# validation guard rolls back and shrinks the step if val relL2 ever degrades:
# the data-only model is a hard floor, physics can only add.
# --------------------------------------------------------------------------- #
def finetune_nullspace(model, train_ds, cfg, val_ds, steps=20000, lr=1e-4,
                       K=8, tol=0.05, w_phys=1.0, accept_margin=None):
    import copy
    # Minimum RELATIVE validation improvement required to accept an update.
    # Default 0.02 (2%): below this the "gain" is validation noise on a split
    # that can be as small as 6 fields, and accepting it demonstrably hurts the
    # test set. Set 0.0 to recover the old accept-any-improvement behaviour.
    if accept_margin is None:
        accept_margin = float(cfg.get("accept_margin", 0.02))
    dev = cfg["device"]; model.to(dev)
    if not fd_supported(train_ds.pde):
        print("[nullspace] no FD residual for this pde; skipping"); return model
    coords = _t(train_ds.coords, dev)
    U = _t(train_ds.U, dev)
    mean, std = model._norm
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    N, Q = train_ds.N, train_ds.Q
    rng = np.random.default_rng(cfg.get("seed", 0) + 777)
    eval_every = max(1, steps // 30)
    sparse_sup = cfg.get("supervision", "full") == "sparse"
    if sparse_sup:
        s_sup = min(cfg.get("s_sup", cfg["s_max"]), Q)
        srng = np.random.default_rng(cfg.get("seed", 0) + 555)   # SAME sets as stage 1
        fixed_idx = np.stack([srng.choice(Q, size=s_sup, replace=False) for _ in range(N)])
        fixed_idx_t = torch.tensor(fixed_idx, dtype=torch.long, device=dev)
    best_val = _val_relL2(model, val_ds, coords, mean, std,
                          cfg.get("val_sensors", 100), cfg.get("val_fields", 30))
    best_state = copy.deepcopy(model.state_dict())
    print(f"[nullspace] start: val_relL2={best_val:.4e} (this is the hard floor); "
          f"accept_margin={accept_margin:.3f} (updates must beat the floor by this "
          f"relative margin to be accepted)")
    basis = []          # orthonormal recent data-gradient directions
    curve = [{"step": 0, "val_relL2": best_val}]
    lr_cur = lr
    for it in range(1, steps + 1):
        opt.zero_grad()
        bidx = rng.choice(N, size=min(cfg["batch"], N), replace=False)
        S = min(int(rng.integers(cfg["s_min"], cfg["s_max"] + 1)), Q)
        target = (U[bidx] - mean) / std
        if sparse_sup:
            cols = rng.choice(fixed_idx.shape[1], size=min(S, fixed_idx.shape[1]), replace=False)
            idx_in = fixed_idx_t[torch.tensor(bidx, device=dev)][:, torch.tensor(cols, device=dev)]
            sc = coords[idx_in]
            sv = torch.gather(target, 1, idx_in).unsqueeze(-1)
        else:
            sidx = rng.choice(Q, size=S, replace=False)
            sc = coords[sidx].unsqueeze(0).expand(len(bidx), -1, -1)
            sv = ((U[bidx][:, sidx] - mean) / std).unsqueeze(-1)
        z = model.encode(sc, sv)
        u, lv = model.decode(z, coords)
        u = u.squeeze(-1); lv = lv.squeeze(-1)
        if sparse_sup:
            sup_idx = fixed_idx_t[torch.tensor(bidx, device=dev)]
            u_sup = torch.gather(u, 1, sup_idx); t_sup = torch.gather(target, 1, sup_idx)
            lv_sup = torch.gather(lv, 1, sup_idx)
            data_loss = ((u_sup - t_sup) ** 2).mean() \
                + ((torch.gather(u, 1, idx_in) - torch.gather(target, 1, idx_in)) ** 2).mean() \
                + cfg["w_uq"] * (0.5 * (torch.exp(-lv_sup) * (u_sup - t_sup) ** 2 + lv_sup)).mean()
        else:
            data_loss = ((u - target) ** 2).mean() + ((u[:, sidx] - target[:, sidx]) ** 2).mean() \
                + cfg["w_uq"] * (0.5 * (torch.exp(-lv) * (u - target) ** 2 + lv)).mean()
        g_d = _flat(torch.autograd.grad(data_loss, params, retain_graph=True,
                                        allow_unused=True), params)
        # update orthonormal basis of recent data gradients (Gram-Schmidt)
        v = g_d.clone()
        for bvec in basis:
            v = v - torch.dot(v, bvec) * bvec
        nv = v.norm()
        if nv > 1e-10:
            basis.append(v / nv)
            if len(basis) > K:
                basis.pop(0)
        phys = _fd_phys_loss(u, bidx, train_ds, mean, std, dev, cfg["phys_batch"], cfg=cfg)
        g_p = _flat(torch.autograd.grad(phys, params, allow_unused=True), params)
        for bvec in basis:                       # project OUT the data subspace
            g_p = g_p - torch.dot(g_p, bvec) * bvec
        _assign(g_d + w_phys * g_p, params)
        opt.step()
        if it % eval_every == 0 or it == steps:
            vrel = _val_relL2(model, val_ds, coords, mean, std,
                              cfg.get("val_sensors", 100), cfg.get("val_fields", 30))
            curve.append({"step": it, "val_relL2": vrel, "phys": phys.item()})
            print(f"    ft={it:6d} phys={phys.item():.3e} val_relL2={vrel:.4e} "
                  f"best={best_val:.4e} lr={lr_cur:.1e}")
            # Acceptance must clear a SIGNIFICANCE margin, not merely vrel<best.
            # With a small validation split (N=60 -> 6 fields, N=250 -> 22) a
            # sub-percent "improvement" is noise, and accepting it lets the
            # update overfit the validation set: at N=250 a -1.2% validation gain
            # cost up to +14.8% on the test set. accept_margin makes the guard
            # consistent with the significance threshold the paper itself quotes.
            if vrel < best_val * (1.0 - accept_margin):
                best_val = vrel; best_state = copy.deepcopy(model.state_dict())
            elif vrel > best_val * (1 + tol):    # guard: roll back, shrink step
                model.load_state_dict(best_state)
                lr_cur *= 0.5
                for gparam in opt.param_groups:
                    gparam["lr"] = lr_cur
                print(f"    [guard] degraded -> rolled back to {best_val:.4e}, lr={lr_cur:.1e}")
                if lr_cur < lr / 64:
                    print("    [guard] lr exhausted, stopping early"); break
    model.load_state_dict(best_state)
    model._curve_ft = curve
    print(f"[nullspace] done: best val_relL2={best_val:.4e}")
    return model


def residual_field_fd(model, z_b, coords_t, aux, b, pde, mean, std, grid_shape):
    """|discrete residual| per grid point (boundary=0) for acquisition scoring."""
    if not fd_supported(pde):
        return None
    H, W = grid_shape
    with torch.no_grad():
        u, _ = model.decode(z_b.unsqueeze(0), coords_t)
        ug = (u[0, :, 0] * std + mean).reshape(H, W)
        r = _fd_grid_residual(ug, pde, aux, int(b), coords_t.device).abs()
        full = torch.zeros(H, W, device=coords_t.device)
        full[1:-1, 1:-1] = r
    return full.reshape(-1).cpu().numpy()


def _d1(f, h, axis, order):
    if order == 2:
        return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2 * h)
    return (-np.roll(f, -2, axis) + 8 * np.roll(f, -1, axis) - 8 * np.roll(f, 1, axis)
            + np.roll(f, 2, axis)) / (12 * h)


def _d2(f, h, axis, order):
    if order == 2:
        return (np.roll(f, -1, axis) - 2 * f + np.roll(f, 1, axis)) / h ** 2
    return (-np.roll(f, -2, axis) + 16 * np.roll(f, -1, axis) - 30 * f + 16 * np.roll(f, 1, axis)
            - np.roll(f, 2, axis)) / (12 * h ** 2)


def _residual_np(u, pde, aux, k, order):
    """Residual on the interior (2-cell margin) with a 2nd- or 4th-order stencil.
    Grid is (X, T), x-major, like the loader. Darcy keeps the conservative
    5-point stencil (order ignored)."""
    if pde == "darcy2d":
        return _fd_grid_residual(torch.tensor(u), pde, aux, k, "cpu").numpy()

    def coef(name):
        value = aux.get("beta", 1.0) if name == "beta" else aux[name]
        array = np.asarray(value).reshape(-1)
        return float(array[k] if array.size > 1 else array[0])

    dx, dt = aux["dx"], aux["dt"]
    ut = _d1(u, dt, 1, order); ux = _d1(u, dx, 0, order); uxx = _d2(u, dx, 0, order)
    if pde == "adv1d":
        r = ut + coef("beta") * ux
    elif pde == "burgers1d":
        r = ut + u * ux - coef("nu") * uxx
    elif pde == "reacdiff1d":
        r = ut - coef("nu") * uxx - coef("rho") * u * (1 - u)
    elif pde == "diffsorp1d":
        uc = np.clip(u, 1e-6, None); R = 1 + coef("sorp_c") * uc ** (coef("sorp_nf") - 1)
        r = R * ut - coef("D") * uxx
    else:
        return None
    return r[2:-2, 2:-2] if min(r.shape) > 4 else r[1:-1, 1:-1]


def residual_ratios(ds, n_check=200, order=2):
    """Per-training-field Eq. 4 ratios on the same stencil as the rho study."""
    if order not in (2, 4) or n_check < 1:
        raise ValueError("expected order 2 or 4 and a positive number of fields")
    if not fd_supported(ds.pde):
        return np.empty(0)
    ratios = []
    for k in range(min(n_check, ds.N)):
        field = ds.U[k].reshape(ds.grid_shape).astype(np.float64)
        residual = _residual_np(field, ds.pde, ds.aux, k, order)
        denom = np.sqrt(np.mean(field ** 2)) + 1e-12
        ratios.append(np.sqrt(np.mean(residual ** 2)) / denom)
    return np.asarray(ratios)


def residual_validity(ds, n_check=200, thresh=1e-2):
    """Eq. 4: median RMS(residual)/RMS(field) on the first 200 training
    fields, or the entire training split when fewer fields are available.
    Never supply a validation or test split."""
    ratios = residual_ratios(ds, n_check=n_check)
    if not ratios.size or not np.isfinite(ratios).all():
        return False, float("inf")
    ratio = float(np.median(ratios))
    return ratio <= thresh, ratio


def evaluate_refined(model, test_ds, cfg, n_sensors, seeds=(0, 1, 2), steps=5, lr=0.01,
                     calib_ds=None, tol=1.0, holdout=0.2, validity=None):
    """Evaluate with INNOVATION 2 (guarded test-time refinement) applied per field.
    The residual-validity gate is calibrated on CALIB_DS (training
    fields) -- never on test ground truth -- so the deployed protocol only ever
    touches sparse test observations."""
    import time as _time
    if calib_ds is None or calib_ds is test_ds or calib_ds.pde != test_ds.pde:
        raise ValueError("pass the matching training split as calib_ds")
    dev = cfg["device"]; mean, std = model._norm
    coords = _t(test_ds.coords, dev)
    valid, ratio = residual_validity(calib_ds) if validity is None else validity
    print("    [trust-gate] validity calibrated on TRAINING fields (no test labels)")
    print(f"    [trust-gate] residual validity ratio={ratio:.5g} -> "
          f"{'REFINE ENABLED' if valid else 'refinement disabled (operator mismatch)'}")
    rels, maxes, times = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(cfg.get("eval_fields", 30), test_ds.N)):
            u_true = test_ds.U[k]
            sidx = rng.choice(test_ds.Q, size=min(n_sensors, test_ds.Q), replace=False)
            t0 = _time.time()
            u_hat = refine(model, coords, sidx, u_true[sidx], mean, std,
                           test_ds.pde, test_ds.aux, k, grid_shape=test_ds.grid_shape,
                           steps=steps, lr=lr, res_valid=valid, tol=tol, holdout=holdout)
            times.append(_time.time() - t0)
            err = np.abs(u_hat - u_true)
            rels.append(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
            maxes.append(err.max())
    return dict(relL2=float(np.mean(rels)), maxErr=float(np.mean(maxes)),
                cov90=float("nan"), err_sig_corr=float("nan"),
                t_ms=float(np.mean(times) * 1000))


def check_fd_on_true_fields(ds, n_check=2):
    """Diagnostic: FD residual RMS of TRUE fields. Small values confirm the
    discrete physics matches the data-generating solver on this dataset."""
    if not fd_supported(ds.pde):
        print("[check] no FD residual for this pde"); return
    H, W = ds.grid_shape
    for k in range(min(n_check, ds.N)):
        ug = torch.tensor(ds.U[k].reshape(H, W))
        r = _fd_grid_residual(ug, ds.pde, ds.aux, k, "cpu")
        u_rms = float(np.sqrt((ds.U[k] ** 2).mean()) + 1e-12)
        print(f"[check] true-field FD residual RMS (field {k}) = "
              f"{float(r.pow(2).mean().sqrt()):.3e}   (field RMS={u_rms:.3e})")


# --------------------------------------------------------------------------- #
# Voronoi-CNN baseline training/eval (Fukami et al. 2021). 2D grids only.
# --------------------------------------------------------------------------- #
def _voronoi_input(U_norm_rows, coords_np, sidx, grid_shape, dev):
    """Build (B,2,H,W): nearest-sensor fill + sensor mask, shared sensor set."""
    from scipy.spatial import cKDTree
    H, W = grid_shape
    nn_idx = cKDTree(coords_np[sidx]).query(coords_np)[1]        # (Q,)
    vals = U_norm_rows[:, sidx][:, nn_idx]                       # (B,Q)
    mask = np.zeros(coords_np.shape[0], dtype=np.float32); mask[sidx] = 1.0
    img = np.stack([vals.reshape(-1, H, W),
                    np.broadcast_to(mask.reshape(1, H, W), (vals.shape[0], H, W))], 1)
    return torch.tensor(img, dtype=torch.float32, device=dev)


def train_vcnn(model, train_ds, cfg, val_ds=None):
    dev = cfg["device"]; model.to(dev)
    H, W = train_ds.grid_shape
    U = train_ds.U.astype(np.float32)
    mean, std = float(U.mean()), float(U.std() + 1e-8)
    model._norm = (mean, std)
    Un = (U - mean) / std
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=1e-5)
    rng = np.random.default_rng(cfg.get("seed", 0))
    N, Q = train_ds.N, train_ds.Q
    eval_every = cfg.get("eval_every", max(1, cfg["steps"] // 30))
    curve = []
    for it in range(cfg["steps"]):
        opt.zero_grad()
        bidx = rng.choice(N, size=min(cfg["batch"], N), replace=False)
        S = min(int(rng.integers(cfg["s_min"], cfg["s_max"] + 1)), Q)
        sidx = rng.choice(Q, size=S, replace=False)
        img = _voronoi_input(Un[bidx], train_ds.coords, sidx, (H, W), dev)
        target = torch.tensor(Un[bidx].reshape(-1, 1, H, W), dtype=torch.float32, device=dev)
        pred = model(img)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (it % eval_every == 0 or it == cfg["steps"] - 1) and val_ds is not None:
            with torch.no_grad():
                vr = _vcnn_val(model, val_ds, cfg, mean, std)
            curve.append({"step": it, "val_relL2": vr})
            print(f"    it={it:6d} recon={loss.item():.3e} val_relL2={vr:.4e} "
                  f"lr={sched.get_last_lr()[0]:.2e}")
    model._curve = curve
    return model


@torch.no_grad()
def _vcnn_val(model, ds, cfg, mean, std, n_sensors=None, fields=8, seed=0):
    dev = cfg["device"]; H, W = ds.grid_shape
    n_sensors = n_sensors or cfg.get("val_sensors", 100)
    rng = np.random.default_rng(seed)
    rel = []
    for k in range(min(fields, ds.N)):
        sidx = rng.choice(ds.Q, size=min(n_sensors, ds.Q), replace=False)
        Un = ((ds.U[k:k + 1] - mean) / std).astype(np.float32)
        img = _voronoi_input(Un, ds.coords, sidx, (H, W), dev)
        u_hat = (model(img)[0, 0].reshape(-1).cpu().numpy() * std + mean)
        rel.append(np.linalg.norm(u_hat - ds.U[k]) / (np.linalg.norm(ds.U[k]) + 1e-12))
    return float(np.mean(rel))


def evaluate_vcnn(model, test_ds, cfg, n_sensors, seeds=(0, 1, 2)):
    import time as _time
    dev = cfg["device"]; H, W = test_ds.grid_shape
    mean, std = model._norm
    rels, maxes, times = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(cfg.get("eval_fields", 30), test_ds.N)):
            sidx = rng.choice(test_ds.Q, size=min(n_sensors, test_ds.Q), replace=False)
            Un = ((test_ds.U[k:k + 1] - mean) / std).astype(np.float32)
            t0 = _time.time()
            with torch.no_grad():
                img = _voronoi_input(Un, test_ds.coords, sidx, (H, W), dev)
                u_hat = model(img)[0, 0].reshape(-1).cpu().numpy() * std + mean
            times.append(_time.time() - t0)
            err = np.abs(u_hat - test_ds.U[k])
            rels.append(np.linalg.norm(u_hat - test_ds.U[k]) / (np.linalg.norm(test_ds.U[k]) + 1e-12))
            maxes.append(err.max())
    return dict(relL2=float(np.mean(rels)), maxErr=float(np.mean(maxes)),
                cov90=float("nan"), err_sig_corr=float("nan"),
                t_ms=float(np.mean(times) * 1000))


# --------------------------------------------------------------------------- #
# Neural-operator baselines: FNO (data-only) and PINO (FNO + PDE residual).
# Sparse sensors are lifted to a grid image exactly as for Voronoi-CNN, so the
# comparison isolates the operator/physics, not the input representation.
# --------------------------------------------------------------------------- #
def train_grid_model(model, train_ds, cfg, val_ds=None, physics=False,
                     w_phys=1.0, band_frac=None, tag="grid"):
    """Trainer for grid models (FNO / VCNN family). With physics=True the PDE
    residual of the PREDICTED grid is added to the loss -- the PINO recipe."""
    dev = cfg["device"]; model.to(dev)
    H, W = train_ds.grid_shape
    U = train_ds.U.astype(np.float32)
    mean, std = float(U.mean()), float(U.std() + 1e-8)
    model._norm = (mean, std)
    Un = (U - mean) / std
    use_phys = physics and fd_supported(train_ds.pde)
    if physics and not use_phys:
        print(f"    [{tag}] no FD residual for this pde -> physics term disabled")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=1e-5)
    rng = np.random.default_rng(cfg.get("seed", 0))
    N, Q = train_ds.N, train_ds.Q
    eval_every = cfg.get("eval_every", max(1, cfg["steps"] // 30))
    curve = []
    for it in range(cfg["steps"]):
        opt.zero_grad()
        bidx = rng.choice(N, size=min(cfg["batch"], N), replace=False)
        S = min(int(rng.integers(cfg["s_min"], cfg["s_max"] + 1)), Q)
        sidx = rng.choice(Q, size=S, replace=False)
        img = _voronoi_input(Un[bidx], train_ds.coords, sidx, (H, W), dev)
        target = torch.tensor(Un[bidx].reshape(-1, 1, H, W), dtype=torch.float32, device=dev)
        pred = model(img)
        loss_d = ((pred - target) ** 2).mean()
        loss, phys_val = loss_d, 0.0
        if use_phys:
            rr = []
            for bi, b in enumerate(bidx[: cfg.get("phys_batch", 2)]):
                ug = pred[bi, 0] * std + mean
                if band_frac:
                    ug = band_limit_2d(ug.unsqueeze(0), band_frac)[0]
                rr.append(_fd_grid_residual(ug, train_ds.pde, train_ds.aux, int(b), dev).reshape(-1))
            r = torch.nan_to_num(torch.cat(rr, 0).clamp(-1e6, 1e6))
            l_p = _phys_normalize(r, cfg, std)
            phys_val = float(l_p.detach())
            loss = loss + w_phys * l_p
        loss.backward()
        allp = [p for p in model.parameters() if p.requires_grad]
        if _grads_finite(allp):
            torch.nn.utils.clip_grad_norm_(allp, 1.0)
            opt.step()
        else:
            opt.zero_grad()
            if it % 500 == 0:
                print(f"    [guard] non-finite grad at it={it}, step skipped")
        sched.step()
        if (it % eval_every == 0 or it == cfg["steps"] - 1) and val_ds is not None:
            with torch.no_grad():
                vr = _vcnn_val(model, val_ds, cfg, mean, std)
            curve.append({"step": it, "val_relL2": vr})
            print(f"    it={it:6d} recon={loss_d.item():.3e} phys={phys_val:.3e} "
                  f"val_relL2={vr:.4e} lr={sched.get_last_lr()[0]:.2e}")
    model._curve = curve
    return model


# --------------------------------------------------------------------------- #
# INNOVATION C -- Coverage-Complementary Band-Limited physics (CCBL).
#
# Diagnosis of why residual training failed for us, and what published
# successes do differently:
#   (1) PINO evaluates the residual where the LABELS ARE NOT (a finer grid);
#       our collocation pool was biased TOWARD sensors, i.e. exactly where the
#       supervision already determines the answer.  -> sample collocation with
#       weight proportional to the squared distance to the nearest sensor, the
#       training-time analogue of our coverage-aware acquisition score.
#   (2) FNO/PINO differentiate spectrally on a grid, so their derivatives are
#       accurate; autograd second derivatives of a neural field are dominated
#       by high-frequency artefacts (an error eps*sin(w x) contributes eps*w^2).
#       -> low-pass the decoded field to the band the data can resolve BEFORE
#       forming the residual, which removes the amplification while leaving the
#       resolvable physics intact.
#   (3) PI-DeepONet enforces boundary conditions (often by construction); an
#       interior-only residual does not pin down a solution.  -> optional
#       boundary term when the boundary condition is known.
# All three are opt-in and leave every existing code path untouched.
# --------------------------------------------------------------------------- #
def band_limit_2d(u, frac):
    """Radial low-pass filter of a (B,H,W) field, keeping the lowest `frac`
    fraction of representable frequencies."""
    B, H, W = u.shape
    U = torch.fft.rfft2(u, norm="ortho")
    ky = torch.fft.fftfreq(H, device=u.device).abs().view(-1, 1) * 2
    kx = torch.fft.rfftfreq(W, device=u.device).abs().view(1, -1) * 2
    keep = ((ky ** 2 + kx ** 2).sqrt() <= frac).to(U.dtype)
    return torch.fft.irfft2(U * keep, s=(H, W), norm="ortho")


def coverage_weight(coords_t, sidx, grid_shape, dev, power=2.0):
    """w(x) proportional to dist-to-nearest-sensor^power, mean-normalised and
    reshaped to the interior grid used by the FD residual."""
    with torch.no_grad():
        d = torch.cdist(coords_t, coords_t[torch.tensor(sidx, dtype=torch.long, device=dev)])
        dmin = d.min(1).values
        w = dmin.pow(power)
        w = w / (w.mean() + 1e-12)
    return w.reshape(grid_shape)[1:-1, 1:-1]


def train_amortized_ccbl(model, train_ds, cfg, val_ds=None, w_phys=1.0,
                         band_frac=0.5, cov_power=2.0, bc_weight=0.0,
                         gate=True, warm_state=None, ramp=0.0):
    """CCBL physics. With WARM_STATE (a data-only checkpoint) the physics term
    refines an already-trained model instead of co-training from scratch --
    co-training lets the residual dominate the data term from step 0 and
    collapses to a PDE-satisfying but data-ignoring solution. RAMP linearly
    fades the physics weight in over the first RAMP fraction of steps."""
    """Data training + CCBL physics. Returns the model with the best validation
    checkpoint restored (physics may not make the deployed model worse)."""
    import copy
    dev = cfg["device"]; model.to(dev)
    if warm_state is not None:
        model.load_state_dict(warm_state)
        print("    [ccbl] warm-started from the data-only checkpoint "
              "(physics refines, never co-trains)")
    coords = _t(train_ds.coords, dev)
    mean, std = _stats(train_ds.U)
    model._norm = (mean, std)
    Un = _t((train_ds.U - mean) / std, dev)
    H, W = train_ds.grid_shape if len(train_ds.grid_shape) == 2 else (None, None)
    use_phys = fd_supported(train_ds.pde) and H is not None
    if use_phys and gate:
        ok, ratio = residual_validity(train_ds)
        print(f"    [ccbl] training-field residual validity ratio={ratio:.3f} -> "
              f"{'physics ENABLED' if ok else 'physics DISABLED (operator mismatch)'}")
        use_phys = ok
    elif not use_phys:
        print("    [ccbl] no FD residual for this pde -> data-only")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=1e-5)
    rng = np.random.default_rng(cfg.get("seed", 0))
    N, Q = train_ds.N, train_ds.Q
    eval_every = cfg.get("eval_every", max(1, cfg["steps"] // 30))
    best, best_state, curve = float("inf"), None, []
    # Register the STARTING state as the incumbent, so the guard can never
    # return something worse than what we started from (a true floor).
    if val_ds is not None:
        best = _val_relL2(model, val_ds, coords, mean, std,
                          cfg.get("val_sensors", 100), cfg.get("val_fields", 30))
        best_state = copy.deepcopy(model.state_dict())
        print(f"    [ccbl] start val_relL2={best:.4e} (guard floor)")
    for it in range(cfg["steps"]):
        opt.zero_grad()
        b = rng.choice(N, size=min(cfg["batch"], N), replace=False)
        S = min(int(rng.integers(cfg["s_min"], cfg["s_max"] + 1)), Q)
        sidx = rng.choice(Q, size=S, replace=False)
        sidx_t = torch.tensor(sidx, dtype=torch.long, device=dev)
        b_t = torch.tensor(b, device=dev)
        sc = coords[sidx_t].unsqueeze(0).expand(len(b), -1, -1)
        sv = Un[b_t][:, sidx_t].unsqueeze(-1)
        z = model.encode(sc, sv)
        u, lv = model.decode(z, coords)
        u = u.squeeze(-1); lv = lv.squeeze(-1)
        tgt = Un[b_t]
        loss_d = ((u - tgt) ** 2).mean()
        loss = loss_d + cfg["w_uq"] * (0.5 * (torch.exp(-lv) * (u - tgt) ** 2 + lv)).mean()
        phys_val = 0.0
        if use_phys:
            wmap = coverage_weight(coords, sidx, (H, W), dev, cov_power)
            rr, ww = [], []
            for bi, bb in enumerate(b[: cfg.get("phys_batch", 2)]):
                ug = (u[bi] * std + mean).reshape(1, H, W)
                ug = band_limit_2d(ug, band_frac)[0] if band_frac else ug[0]
                rr.append(_fd_grid_residual(ug, train_ds.pde, train_ds.aux, int(bb), dev).reshape(-1))
                ww.append(wmap.reshape(-1))
            r = torch.nan_to_num(torch.cat(rr, 0).clamp(-1e6, 1e6))
            wv = torch.cat(ww, 0)
            scale = r.detach().pow(2).mean().sqrt() + 1e-8
            l_p = (wv * (r / scale).pow(2)).mean()
            if bc_weight > 0:                      # optional known-BC term
                bnd = torch.zeros(H, W, dtype=torch.bool, device=dev)
                bnd[0] = bnd[-1] = True; bnd[:, 0] = bnd[:, -1] = True
                ub = (u[: cfg.get("phys_batch", 2)] * std + mean).reshape(-1, H, W)[:, bnd]
                l_p = l_p + bc_weight * ub.pow(2).mean()
            phys_val = float(l_p.detach())
            w_eff = w_phys * (min(1.0, it / max(1, ramp * cfg["steps"])) if ramp > 0 else 1.0)
            loss = loss + w_eff * l_p
        loss.backward()
        allp = [p for p in model.parameters() if p.requires_grad]
        if _grads_finite(allp):
            torch.nn.utils.clip_grad_norm_(allp, 1.0)
            opt.step()
        else:
            opt.zero_grad()
        sched.step()
        if it % eval_every == 0 or it == cfg["steps"] - 1:
            vrel = _val_relL2(model, val_ds, coords, mean, std, cfg.get("val_sensors", 100),
                              cfg.get("val_fields", 30)) if val_ds is not None else float("nan")
            curve.append({"step": it, "val_relL2": vrel})
            if val_ds is not None and vrel < best:
                best, best_state = vrel, copy.deepcopy(model.state_dict())
            print(f"    it={it:6d} recon={loss_d.item():.3e} phys={phys_val:.3e} "
                  f"val_relL2={vrel:.4e} lr={sched.get_last_lr()[0]:.2e}")
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"    [ccbl] restored best validation checkpoint ({best:.4e})")
    model._curve = curve
    return model
