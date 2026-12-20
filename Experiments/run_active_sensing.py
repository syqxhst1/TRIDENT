# coding = utf-8
"""
CORE EXPERIMENT: residual-driven active sensing.

Train TRIDENT once, then greedily add sensors under three acquisition strategies
and compare reconstruction error vs number of sensors:
    residual     -- add where |PDE residual| is largest   (OURS, the wedge)
    uncertainty  -- add where predicted sigma is largest   (standard active DL)
    random       -- add a random unobserved point           (naive)

Residual strategies are gated by Eq. 4 by default; pass explicit strategies
to run an ungated acquisition ablation. Output is the curve (relL2 vs #sensors)
per strategy, written to json for plotting.

    python Experiments/run_active_sensing.py --pde burgers1d --demo --steps 4000
    python Experiments/run_active_sensing.py --pde darcy2d --data_dir DATA --steps 20000
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tridentlib import data as D
from tridentlib.data import find_data_dir
from tridentlib import engine as E
from tridentlib.model import Trident, build_model, count_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="burgers1d", choices=["burgers1d", "darcy2d", "adv1d", "reacdiff1d", "diffsorp1d", "swe2d", "diffreact2d", "cfdtemp2d", "temp2d", "firetemp2d"])
    ap.add_argument("--data_dir", default=find_data_dir())
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n0", type=int, default=5)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--fields", type=int, default=15)
    ap.add_argument("--w_phys", type=float, default=1.0)
    ap.add_argument("--load_model", default=None, help="path to saved model (.pt); skips training")
    ap.add_argument("--sub_x", type=int, default=None)
    ap.add_argument("--sub_y", type=int, default=None)
    ap.add_argument("--sub_t", type=int, default=None)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--strategies", nargs="+", default=None,
                    choices=["random", "coverage", "residual", "uncertainty", "residual_cov", "uncertainty_cov"],
                    help="override Eq. 4 for an explicit ablation; requires an available residual for residual strategies")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--tag", default=None, help="optional experiment label")
    ap.add_argument("--arch", choices=["base", "ip", "ip_nobias", "ip_1scale", "ip_pga", "ip_se", "ip_learnff", "ip_se_fixff"], default="ip", help="backbone: base=mean-pool+FiLM, ip=anchored inducing-point cross-attention")
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = E.run_output_dir(f"active_{args.pde}" + (f"_{args.tag}" if args.tag else ""))

    E.setup_logging(args.out_dir, "train")
    print(f"[code] TRIDENT {E.__version__}")

    cfg = dict(device="cuda" if torch.cuda.is_available() else "cpu",
               eval_every=max(1,(args.steps or 4000)//40), val_sensors=50, val_fields=15, grad_mode='cograd',
               lr=1e-3, steps=(args.steps or 4000), batch=args.batch,
               s_min=5, s_max=60, n_col=1500, phys_batch=4,
               w_phys=args.w_phys, w_uq=0.1, eval_fields=20, seed=1234)
    dev = cfg["device"]
    print(f"=== ACTIVE SENSING | pde={args.pde} demo={args.demo} device={dev} ===")
    full = D.load_recon(args.pde, path=args.data_dir, n=args.n, sub=args.sub, demo=args.demo, sub_x=args.sub_x, sub_y=args.sub_y, sub_t=args.sub_t)
    n_train = int(0.85 * full.N)
    train_ds, test_ds = full.split(n_train)
    n_tr2 = int(0.9 * train_ds.N); train2_ds, val_ds = train_ds.split(n_tr2)

    if args.load_model:
        model = E.load_model(args.load_model, dev)
    else:
        torch.manual_seed(1234)
        model = build_model(args.arch, full.d).to(dev)
        print(f"[TRIDENT] params={count_params(model)}  training...")
        E.train_amortized(model, train2_ds, cfg, physics=False, uq=True, val_ds=val_ds)

    valid, ratio = E.residual_validity(train2_ds)
    print(f"\n[active sensing] Eq. 4 ratio={ratio:.3g} valid={valid}")
    if args.strategies is None:
        args.strategies = ("random", "coverage", "residual", "uncertainty", "residual_cov", "uncertainty_cov") \
            if valid else ("random", "coverage", "uncertainty", "uncertainty_cov")
    elif not valid and any(name.startswith("residual") for name in args.strategies):
        if not E.fd_supported(args.pde):
            ap.error("no residual operator for this PDE")
        print("[ablation] forcing residual strategies despite failed gate")
    counts, curves = E.active_sensing(model, test_ds, cfg, strategies=tuple(args.strategies), n0=args.n0,
                                      budget=args.budget, step=args.step, fields=args.fields)

    print("\n================  ACTIVE SENSING (relL2 vs #sensors)  ================")
    print(f"{'#sensors':>9s}" + "".join(f"{s:>14s}" for s in curves))
    for i, c in enumerate(counts):
        print(f"{c:9d}" + "".join(f"{curves[s][i]:14.4e}" for s in curves))
    # sensors to reach a target accuracy
    tgt = 0.05
    print(f"\nsensors to reach relL2<{tgt}:")
    for s in curves:
        hit = next((counts[i] for i, v in enumerate(curves[s]) if v < tgt), None)
        print(f"  {s:14s}: {hit if hit else '>budget'}")

    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "active.json")
    json.dump({"pde": args.pde, "counts": counts, "curves": curves}, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
