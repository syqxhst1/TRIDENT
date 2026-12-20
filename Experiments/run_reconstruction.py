# coding = utf-8
"""
Sparse-reconstruction comparison: TRIDENT vs its no-physics ablation vs the
classic baseline ladder (interpolation, gappy-POD, per-instance PINN).

Reports, at a fixed sensor budget and averaged over seeds:
  relL2, maxErr, cov90 (UQ coverage), err-sigma corr, inference time, #params.

    python Experiments/run_reconstruction.py --pde burgers1d --demo --steps 4000 --n_sensors 60
    python Experiments/run_reconstruction.py --pde darcy2d --data_dir DATA --steps 20000 --n_sensors 100
"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tridentlib import data as D
from tridentlib.data import find_data_dir
from tridentlib import engine as E
from tridentlib.model import Trident, build_model, count_params
from tridentlib.baselines import Interp, GappyPOD, PINNInstance, Kriging


def default_cfg(args):
    return dict(device="cuda" if torch.cuda.is_available() else "cpu",
                lr=1e-3, steps=(args.steps or 4000), batch=args.batch,
                s_min=max(5, args.n_sensors // 2), s_max=args.n_sensors * 2,
                n_col=1500, phys_batch=4, w_phys=args.w_phys, w_uq=0.1,
                eval_fields=args.eval_fields, seed=args.train_seed,
                eval_every=(args.eval_every or max(1, (args.steps or 4000) // 40)),
                select_best=args.select_best,
                val_sensors=args.n_sensors, val_fields=20,
                near_sensor=(not args.no_near), near_frac=args.near_frac, clip_q=args.clip_q,
                supervision=args.supervision, accept_margin=args.accept_margin,
                phys_norm=args.phys_norm,
                s_sup=(args.s_sup or 2 * args.n_sensors))


def eval_multi(model, test_ds, cfg, sensor_list, seeds):
    return {f"s{n}": E.evaluate(model, test_ds, cfg, n, seeds) for n in sensor_list}


def eval_classic(bl, test_ds, n_sensors, seeds, fields):
    rels, maxes, times = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for k in range(min(fields, test_ds.N)):
            u_true = test_ds.U[k]
            sidx = rng.choice(test_ds.Q, size=n_sensors, replace=False)
            aux_k = {kk: (vv[k] if isinstance(vv, np.ndarray) and vv.ndim >= 2 and vv.shape[0] == test_ds.N else vv)
                     for kk, vv in test_ds.aux.items()}
            t0 = time.time()
            u_hat = bl.reconstruct(test_ds.coords, sidx, u_true[sidx], aux_k)
            times.append(time.time() - t0)
            rels.append(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
            maxes.append(np.abs(u_hat - u_true).max())
    return dict(relL2=float(np.mean(rels)), maxErr=float(np.mean(maxes)),
                cov90=float("nan"), err_sig_corr=float("nan"), t_ms=float(np.mean(times) * 1000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="burgers1d", choices=["burgers1d", "darcy2d", "adv1d", "reacdiff1d", "diffsorp1d", "swe2d", "diffreact2d", "cfdtemp2d", "cfdtemp3d", "temp2d", "firetemp2d"])
    ap.add_argument("--data_dir", default=find_data_dir())
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=1000, help="total fields")
    ap.add_argument("--n_sensors", type=int, default=60)
    ap.add_argument("--steps", type=int, default=80000, help="use 40000 for coverage sweeps")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval_fields", type=int, default=30)
    ap.add_argument("--w_phys", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pinn_steps", type=int, default=1500)
    ap.add_argument("--no_pinn", action="store_true", help="skip slow per-instance PINN")
    ap.add_argument("--no_near", action="store_true", help="disable near-sensor collocation filtering")
    ap.add_argument("--near_frac", type=float, default=0.5)
    ap.add_argument("--clip_q", type=float, default=0.9, help="residual quantile clip (1.0 disables)")
    ap.add_argument("--methods", nargs="+", default=["nophys"],
                    choices=["nophys", "naive", "naive_fd", "cograd", "darc", "nullspace", "senseiver", "anp", "vcnn", "deeponet", "fno", "pino", "ccbl", "wsft"])
    ap.add_argument("--grad_mode", choices=["sum", "cograd", "darc"],
                    help="append a training ablation (sum=naive; darc=reliability-gated gradient surgery)")
    ap.add_argument("--ft_steps", type=int, default=20000, help="null-space fine-tune steps")
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--eval_sensors", type=int, nargs="+", default=None,
                    help="sensor counts to evaluate at (default: just --n_sensors)")
    ap.add_argument("--load_nophys", default=None, help="path to a saved model_nophys.pt to skip stage-1 training")
    ap.add_argument("--sub_x", type=int, default=None)
    ap.add_argument("--sub_y", type=int, default=None)
    ap.add_argument("--sub_t", type=int, default=None)
    ap.add_argument("--sub", type=int, default=2, help="grid subsample factor (use 4 for 1D pdes)")
    ap.add_argument("--supervision", choices=["full", "sparse"], default="full",
                    help="sparse = labels only at fixed per-field sensors (the flip experiment)")
    ap.add_argument("--s_sup", type=int, default=None, help="labelled points per field when --supervision sparse")
    ap.add_argument("--pi_deeponet", action="store_true",
                    help="train the deeponet baseline WITH the PDE residual (PI-DeepONet)")
    ap.add_argument("--band_frac", type=float, default=0.5,
                    help="CCBL/PINO: keep this fraction of representable frequencies")
    ap.add_argument("--cov_power", type=float, default=2.0,
                    help="CCBL: collocation weight ~ dist-to-nearest-sensor^power")
    ap.add_argument("--ccbl_warm", action="store_true",
                    help="warm-start CCBL from the data-only checkpoint (recommended)")
    ap.add_argument("--ccbl_ramp", type=float, default=0.0,
                    help="fade the physics weight in over this fraction of steps")
    ap.add_argument("--bc_weight", type=float, default=0.0,
                    help="CCBL: weight of the known-boundary-condition term")
    ap.add_argument("--q_sub", type=int, default=None,
                    help="per-step query subsample for training (memory saver; auto=2048 for anp)")
    ap.add_argument("--refine_steps", type=int, default=5,
                    help="test-time latent refinement steps; set to 0 for a one-pass baseline")
    ap.add_argument("--refine_lr", type=float, default=1e-2)
    ap.add_argument("--holdout", type=float, default=0.2,
                    help="fraction of sensors excluded from refinement loss for acceptance only; "
                         "set to 0 to reproduce the main-text sensor-fit guard")
    ap.add_argument("--no_baselines", action="store_true", help="skip classic baselines")
    ap.add_argument("--accept_margin", type=float, default=0.02,
                    help="null-space guard: minimum RELATIVE validation improvement an "
                         "update must show to be accepted (0.02 = 2%%). Guards against "
                         "accepting validation noise on small val splits; 0.0 restores "
                         "the old accept-any-improvement behaviour")
    ap.add_argument("--select_best", action="store_true",
                    help="unified checkpoint protocol: every amortized method returns its "
                         "BEST-validation weights (CCBL and null-space already did this; "
                         "without the flag the data-only baseline is scored at its final, "
                         "possibly over-fitted, step)")
    ap.add_argument("--train_seed", type=int, default=1234,
                    help="training seed (weight init + batch order); vary it for error bars")
    ap.add_argument("--eval_every", type=int, default=None,
                    help="validation interval in steps; lower it when --select_best is on "
                         "so the best checkpoint is not missed between evaluations")
    # ---- rebuttal additions ----
    ap.add_argument("--phys_norm", choices=["detached", "fixed", "none"], default="detached",
                    help="physics-loss normalisation: detached (original, = grad log<r^2>), "
                         "fixed (scale frozen at first evaluation, like Eq.5), none (r/std(u); sweep --w_phys)")
    ap.add_argument("--refine_tol", type=float, default=1.0,
                    help="refinement acceptance tolerance eps: L_obs(Z) <= (1+eps) L_obs(Z0)")
    ap.add_argument("--allow_cpu", action="store_true", help="allow running without CUDA (debug only)")
    ap.add_argument("--save_all", action="store_true",
                    help="also save Senseiver/ANP/physics checkpoints (for post-hoc UQ evaluation)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--tag", default=None, help="optional experiment label")
    ap.add_argument("--arch", choices=["base", "ip", "ip_nobias", "ip_1scale", "ip_pga", "ip_se", "ip_learnff", "ip_se_fixff"], default="ip", help="backbone: base=mean-pool+FiLM, ip=anchored inducing-point cross-attention")
    args = ap.parse_args()
    if args.grad_mode:
        method = "naive" if args.grad_mode == "sum" else args.grad_mode
        if method not in args.methods:
            args.methods.append(method)
    if "darc" in args.methods and not E.fd_supported(args.pde):
        ap.error("DARC requires a supported physical residual")
    if not 0 <= args.holdout < 1 or args.refine_steps < 0 or args.refine_lr <= 0 or args.refine_tol < 0:
        ap.error("invalid refinement parameters (0 <= holdout < 1, K >= 0, lr > 0, tol >= 0)")
    if args.out_dir is None:
        args.out_dir = E.run_output_dir(f"recon_{args.pde}" + (f"_{args.tag}" if args.tag else ""))

    E.setup_logging(args.out_dir, "train")
    print(f"[code] TRIDENT {E.__version__}")

    if args.eval_sensors is None:
        args.eval_sensors = [args.n_sensors]
    cfg = default_cfg(args)
    print(f"[config] batch={args.batch} arch={args.arch} steps={args.steps} train_seed={args.train_seed} "
          f"methods={args.methods} w_phys={args.w_phys} phys_norm={args.phys_norm} "
          f"refine_steps={args.refine_steps} refine_lr={args.refine_lr} refine_tol={args.refine_tol} "
          f"holdout={args.holdout}")
    dev = cfg["device"]
    if dev != "cuda" and not args.demo and not args.allow_cpu:
        raise SystemExit("[abort] torch.cuda.is_available() is False -- refusing to train on CPU "
                         "(pass --allow_cpu to override)")
    print(f"=== RECONSTRUCTION | pde={args.pde} demo={args.demo} sensors={args.n_sensors} "
          f"device={dev} ===")
    full = D.load_recon(args.pde, path=args.data_dir, n=args.n, sub=args.sub, demo=args.demo, sub_x=args.sub_x, sub_y=args.sub_y, sub_t=args.sub_t)
    n_train = int(0.85 * full.N)
    train_ds, test_ds = full.split(n_train)
    n_tr2 = int(0.9 * train_ds.N)
    train2_ds, val_ds = train_ds.split(n_tr2)
    E.check_fd_on_true_fields(train2_ds)
    print(f"  grid Q={full.Q} dim={full.d} train={train2_ds.N} val={val_ds.N} test={test_ds.N}")

    rows = {}; curves = {}

    trn = None
    if args.load_nophys:
        trn = E.load_model(args.load_nophys, dev)
    elif "nophys" in args.methods:
        torch.manual_seed(args.train_seed)
        trn = build_model(args.arch, full.d).to(dev)
        print(f"\n[TRIDENT-no-physics] params={count_params(trn)}  training...")
        E.train_amortized(trn, train2_ds, cfg, physics=False, uq=True, val_ds=val_ds)
        curves["TRIDENT-no-physics"] = trn._curve
        E.save_model(trn, os.path.join(args.out_dir, "model_nophys.pt"))
    if trn is not None and "nophys" in args.methods:
        rows["TRIDENT-no-physics"] = {**eval_multi(trn, test_ds, cfg, args.eval_sensors, args.seeds),
                                      "params": count_params(trn)}

    # ---- TRIDENT physics, NAIVE sum (shows adding physics naively hurts) ----
    if "naive" in args.methods:
        torch.manual_seed(args.train_seed)
        trg = build_model(args.arch, full.d).to(dev)
        cfg_sum = dict(cfg); cfg_sum["grad_mode"] = "sum"
        print(f"\n[TRIDENT-physics(naive)] training...  phys_norm={args.phys_norm} w_phys={args.w_phys:g}")
        E.train_amortized(trg, train2_ds, cfg_sum, physics=True, uq=True, val_ds=val_ds)
        curves["TRIDENT-physics(naive)"] = trg._curve
        rows["TRIDENT-physics(naive)"] = {**eval_multi(trg, test_ds, cfg, args.eval_sensors, args.seeds),
                                          "params": count_params(trg)}
        if args.save_all:
            E.save_model(trg, os.path.join(args.out_dir, "model_naive.pt"))

    # ---- Weight-space fine-tuning with the SAME normalisation
    # as test-time refinement. Warm start from the data-only model; the residual
    # scale is frozen at its value there (phys_norm=fixed), so the only difference
    # from refinement is WHAT the residual may modify (all weights vs one latent).
    if "wsft" in args.methods:
        import copy as _copy
        if trn is None:
            raise SystemExit("wsft needs the data-only model: include nophys or pass --load_nophys")
        tws = _copy.deepcopy(trn)
        cfg_ws = dict(cfg); cfg_ws["grad_mode"] = "sum"; cfg_ws["fd_residual"] = True
        cfg_ws["steps"] = args.ft_steps; cfg_ws["lr"] = args.ft_lr
        cfg_ws["eval_every"] = max(1, args.ft_steps // 40)
        cfg_ws["phys_norm"] = args.phys_norm; cfg_ws["_phys_scale"] = None
        nm = f"TRIDENT-WSFT({args.phys_norm},w={args.w_phys:g})"
        print(f"\n[{nm}] weight-space fine-tune from the data-only model...")
        E.train_amortized(tws, train2_ds, cfg_ws, physics=True, uq=True, val_ds=val_ds)
        curves[nm] = tws._curve
        rows[nm] = {**eval_multi(tws, test_ds, cfg, args.eval_sensors, args.seeds),
                    "params": count_params(tws)}

    # ---- TRIDENT naive + FD residual (ablation: innovation A alone) ----
    if "naive_fd" in args.methods:
        torch.manual_seed(args.train_seed)
        trf = build_model(args.arch, full.d).to(dev)
        cfg_fd = dict(cfg); cfg_fd["grad_mode"] = "sum"; cfg_fd["fd_residual"] = True
        print(f"\n[TRIDENT-physics(naive,FD)] training...")
        E.train_amortized(trf, train2_ds, cfg_fd, physics=True, uq=True, val_ds=val_ds)
        curves["TRIDENT-physics(naive,FD)"] = trf._curve
        rows["TRIDENT-physics(naive,FD)"] = {**eval_multi(trf, test_ds, cfg, args.eval_sensors, args.seeds),
                                             "params": count_params(trf)}

    # ---- TRIDENT-NullSpace (OURS, A+B): FD residual + null-space fine-tune ----
    if "nullspace" in args.methods:
        import copy as _copy
        if trn is None:
            raise SystemExit("nullspace needs the stage-1 model: include nophys in --methods or pass --load_nophys")
        tns = _copy.deepcopy(trn)
        print(f"\n[TRIDENT-NullSpace (ours)] fine-tuning from stage-1 model...")
        E.finetune_nullspace(tns, train2_ds, dict(cfg), val_ds, steps=args.ft_steps, lr=args.ft_lr)
        curves["TRIDENT-NullSpace (ours)"] = getattr(tns, "_curve_ft", [])
        E.save_model(tns, os.path.join(args.out_dir, "model_nullspace.pt"))
        rows["TRIDENT-NullSpace (ours)"] = {**eval_multi(tns, test_ds, cfg, args.eval_sensors, args.seeds),
                                            "params": count_params(tns)}

    # ---- TRIDENT + test-time refinement (innovation 2; inference-side physics) ----
    if args.refine_steps > 0 and trn is not None:
        validity = E.residual_validity(train2_ds)
        print(f"\n[TRIDENT+refine(K={args.refine_steps})] evaluating with test-time refinement...")
        rows[f"TRIDENT+refine(K={args.refine_steps})"] = {
            **{f"s{n}": E.evaluate_refined(trn, test_ds, cfg, n, args.seeds, steps=args.refine_steps, calib_ds=train2_ds,
                                           lr=args.refine_lr, tol=args.refine_tol, holdout=args.holdout,
                                           validity=validity)
               for n in args.eval_sensors}, "params": count_params(trn)}

    # ---- TRIDENT-CoGrad (ours): cosine-gated cooperative physics gradient ----
    for mode, label in (("cograd", "TRIDENT-CoGrad (ours)"), ("darc", "TRIDENT-DARC")):
        if mode not in args.methods:
            continue
        torch.manual_seed(args.train_seed)
        trd = build_model(args.arch, full.d).to(dev)
        cfg_co = dict(cfg, grad_mode=mode)
        print(f"\n[{label}] training... grad_mode={mode}")
        E.train_amortized(trd, train2_ds, cfg_co, physics=True, uq=True, val_ds=val_ds)
        curves[label] = trd._curve
        rows[label] = {**eval_multi(trd, test_ds, cfg, args.eval_sensors, args.seeds),
                       "params": count_params(trd)}

    # ---- published DL baselines at matched training protocol ----
    for bl_arch, bl_name in [("senseiver", "Senseiver (reimpl.)"), ("anp", "ANP (reimpl.)")]:
        if bl_arch in args.methods:
            torch.manual_seed(args.train_seed)
            mb = build_model(bl_arch, full.d).to(dev)
            cfg_b = dict(cfg)
            if bl_arch == "anp":
                cfg_b["q_sub"] = args.q_sub or min(2048, train2_ds.Q)
                print(f"\n[{bl_name}] params={count_params(mb)}  training... "
                      f"(query-subsample {cfg_b['q_sub']}/{train2_ds.Q} per step, NP-style)")
            else:
                if args.q_sub:
                    cfg_b["q_sub"] = args.q_sub
                print(f"\n[{bl_name}] params={count_params(mb)}  training...")
            E.train_amortized(mb, train2_ds, cfg_b, physics=False, uq=True, val_ds=val_ds)
            curves[bl_name] = mb._curve
            rows[bl_name] = {**eval_multi(mb, test_ds, cfg, args.eval_sensors, args.seeds),
                             "params": count_params(mb)}
            if args.save_all:
                mb.ARCH = bl_arch
                E.save_model(mb, os.path.join(args.out_dir, f"model_{bl_arch}.pt"))

    if "deeponet" in args.methods:
        torch.manual_seed(args.train_seed)
        md = build_model("deeponet", full.d, n_sensors=args.n_sensors).to(dev)
        nm = "PI-DeepONet (reimpl.)" if args.pi_deeponet else "DeepONet (reimpl.)"
        print(f"\n[{nm}] params={count_params(md)}  training...")
        cfg_d = dict(cfg)
        cfg_d["s_min"] = cfg_d["s_max"] = args.n_sensors      # fixed sensor layout
        # DeepONet's branch net has no notion of sensor POSITION, so it is only
        # well-posed for ONE fixed layout, shared by training and testing (its
        # native setting). We use such a layout and also score TRIDENT on it.
        cfg_d["fixed_layout"] = np.random.default_rng(2024).choice(train2_ds.Q, size=args.n_sensors, replace=False)
        if args.pi_deeponet:
            E.train_amortized(md, train2_ds, cfg_d, physics=True, uq=True, val_ds=val_ds)
        else:
            E.train_amortized(md, train2_ds, cfg_d, physics=False, uq=True, val_ds=val_ds)
        curves[nm] = md._curve
        rows[nm + " [fixed layout]"] = {**eval_multi(md, test_ds, cfg_d, [args.n_sensors], args.seeds),
                                        "params": count_params(md)}
        if trn is not None:
            rows["TRIDENT-no-physics [same fixed layout]"] = {
                **eval_multi(trn, test_ds, cfg_d, [args.n_sensors], args.seeds), "params": count_params(trn)}

    for gname, gphys in [("fno", False), ("pino", True)]:
        if gname in args.methods:
            if len(full.grid_shape) != 2:
                print(f"\n[{gname.upper()}] skipped: needs a 2D grid")
                continue
            from tridentlib.model import FNO2d
            torch.manual_seed(args.train_seed)
            mg = FNO2d().to(dev)
            label = "PINO (reimpl.)" if gphys else "FNO (reimpl.)"
            print(f"\n[{label}] params={count_params(mg)}  training...")
            E.train_grid_model(mg, train2_ds, cfg, val_ds=val_ds, physics=gphys,
                               band_frac=args.band_frac if gphys else None, tag=gname)
            curves[label] = mg._curve
            rows[label] = {**{f"s{n}": E.evaluate_vcnn(mg, test_ds, cfg, n, args.seeds)
                              for n in args.eval_sensors}, "params": count_params(mg)}

    if "ccbl" in args.methods:
        torch.manual_seed(args.train_seed)
        mc = build_model(args.arch, full.d).to(dev)
        print(f"\n[TRIDENT+CCBL (ours)] params={count_params(mc)}  training...")
        warm = None
        if args.ccbl_warm:
            if trn is not None:
                warm = {k: v.clone() for k, v in trn.state_dict().items()}
            else:
                print("    [ccbl] --ccbl_warm requested but no data-only model in this run; "
                      "include 'nophys' in --methods")
        E.train_amortized_ccbl(mc, train2_ds, cfg, val_ds=val_ds, w_phys=args.w_phys,
                               band_frac=args.band_frac, cov_power=args.cov_power,
                               bc_weight=args.bc_weight, warm_state=warm, ramp=args.ccbl_ramp)
        curves["TRIDENT+CCBL (ours)"] = mc._curve
        rows["TRIDENT+CCBL (ours)"] = {**eval_multi(mc, test_ds, cfg, args.eval_sensors, args.seeds),
                                       "params": count_params(mc)}

    if "vcnn" in args.methods:
        if len(full.grid_shape) != 2:
            print("\n[Voronoi-CNN] skipped: needs a 2D grid")
        else:
            from tridentlib.model import VCNN
            torch.manual_seed(args.train_seed)
            mv = VCNN().to(dev)
            print(f"\n[Voronoi-CNN (Fukami et al.)] params={count_params(mv)}  training...")
            E.train_vcnn(mv, train2_ds, cfg, val_ds=val_ds)
            curves["Voronoi-CNN"] = mv._curve
            rows["Voronoi-CNN"] = {**{f"s{n}": E.evaluate_vcnn(mv, test_ds, cfg, n, args.seeds)
                                      for n in args.eval_sensors}, "params": count_params(mv)}

    # ---- classic baselines ----
    classics = [] if args.no_baselines else [Interp("linear"), Interp("nearest"), Interp("rbf"),
                GappyPOD(r=min(32, train2_ds.N - 1)), Kriging()]
    if classics and not args.no_pinn:
        classics.append(PINNInstance(args.pde, steps=args.pinn_steps, device=dev))
    for bl in classics:
        bl.fit(train2_ds)
        print(f"\n[{bl.NAME}] evaluating...")
        fl = min(args.eval_fields, 10 if "PINN" in bl.NAME else args.eval_fields)
        rows[bl.NAME] = {**{f"s{n}": eval_classic(bl, test_ds, n, args.seeds, fl)
                            for n in args.eval_sensors}, "params": 0}

    _report(args, rows, curves)


def _report(args, rows, curves):
    print("\n\n================  RECONSTRUCTION SUMMARY  ================")
    print(f"pde={args.pde}  seeds={args.seeds}")
    for n in args.eval_sensors:
        key = f"s{n}"
        print(f"\n--- {n} sensors ---")
        hdr = f"{'method':28s}{'relL2':>11s}{'maxErr':>11s}{'cov90':>8s}{'err~sig':>9s}{'t_ms':>9s}{'params':>10s}"
        print(hdr); print("-" * len(hdr))
        for name, m in rows.items():
            mm = m.get(key)
            if mm is None:
                continue
            print(f"{name:28s}{mm['relL2']:11.3e}{mm['maxErr']:11.3e}"
                  f"{mm['cov90']:8.2f}{mm['err_sig_corr']:9.2f}{mm['t_ms']:9.1f}{int(m['params']):10d}")
    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "metrics.json")
    config = {name: value for name, value in vars(args).items()
              if name not in ("data_dir", "out_dir", "load_nophys")}
    json.dump({"pde": args.pde, "n_sensors": args.n_sensors, "seeds": args.seeds,
               "config": config, "rows": rows},
              open(p, "w"), indent=2)
    cp = os.path.join(args.out_dir, "curve.json")
    json.dump({"pde": args.pde, "curves": curves}, open(cp, "w"), indent=2)
    print(f"\nwrote {p}\nwrote {cp}  (val_relL2 vs step, for the convergence figure)")


if __name__ == "__main__":
    main()
