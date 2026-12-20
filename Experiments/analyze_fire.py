"""Fire-specific application metrics on the held-out (unseen-condition) test
cases, reusing a trained checkpoint. No retraining.

Metrics per sensor count (mean over test fields x seeds):
  relL2      : standard relative L2
  rmse_C     : RMSE in degrees C
  hot_iou    : IoU of the high-temperature region {T > thresh} (default 60 C)
  ceil_mae_C : MAE on the hottest layer (smoke layer under ceiling)
  peak_dx_m  : |x-location of predicted vs true temperature peak| in meters
"""
import argparse, os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tridentlib import data as D, engine as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load_model", required=True)
    ap.add_argument("--data_dir", default=D.find_data_dir())
    ap.add_argument("--n", type=int, default=6500)
    ap.add_argument("--sub_x", type=int, default=4)
    ap.add_argument("--sub_y", type=int, default=1)
    ap.add_argument("--sub_t", type=int, default=3)
    ap.add_argument("--eval_sensors", type=int, nargs="+", default=[20, 50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fields", type=int, default=100, help="test fields per seed")
    ap.add_argument("--hot_thresh", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"[code] TRIDENT {E.__version__}")
    full = D.load_recon("firetemp2d", path=args.data_dir, n=args.n,
                        sub_x=args.sub_x, sub_y=args.sub_y, sub_t=args.sub_t)
    trainval, test = full.split(int(0.85 * full.N))
    cases = sorted(set(test.groups))
    per_case_idx = {c: np.where(test.groups == c)[0] for c in cases}
    fpc = max(1, args.fields // len(cases))
    print(f"  test: {test.N} frames from {len(cases)} unseen cases "
          f"(stratified: {fpc} frames/case)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = E.load_model(args.load_model, device=dev)
    model.eval()

    H, W = test.grid_shape                    # (Y, X); row 0 = y=8.5 (ceiling)
    coords_t = torch.tensor(test.coords, dtype=torch.float32, device=dev)
    xs_m = np.linspace(0, 760, W)
    mean, std = model._norm
    rows = {}
    for S in args.eval_sensors:
        keys = ["relL2", "rmse_C", "hot_iou", "ceil_mae_C", "peak_dx_m"]
        case_means = {c: {k: [] for k in keys} for c in cases}
        for sd in args.seeds:
            rng = np.random.default_rng(sd)
            frame_list = [(c, int(i)) for c in cases
                          for i in rng.choice(per_case_idx[c], size=min(fpc, len(per_case_idx[c])), replace=False)]
            for c, k in frame_list:
                sidx = rng.choice(test.Q, size=S, replace=False)
                acc = case_means[c]
                sv = (test.U[k, sidx] - mean) / std
                with torch.no_grad():
                    z = model.encode(coords_t[sidx].unsqueeze(0),
                                     torch.tensor(sv, dtype=torch.float32, device=dev).unsqueeze(0).unsqueeze(-1))
                    u, _ = model.decode(z, coords_t)
                u_hat = (u[0, :, 0].float().cpu().numpy() * std + mean)
                u_true = test.U[k]
                err = u_hat - u_true
                unorm = np.linalg.norm(u_true)
                # skip degenerate all-zero frames (solver init/boundary frames):
                # their zero norm makes relL2 meaningless. Absolute metrics below
                # (RMSE, hot-zone, peak) are unaffected and still recorded.
                if unorm > 1e-3 * np.sqrt(u_true.size):
                    acc["relL2"].append(np.linalg.norm(err) / unorm)
                acc["rmse_C"].append(float(np.sqrt((err ** 2).mean())))
                ht, hp = u_true > args.hot_thresh, u_hat > args.hot_thresh
                inter, union = (ht & hp).sum(), (ht | hp).sum()
                acc["hot_iou"].append(float(inter / union) if union else float("nan"))
                g2, p2 = u_true.reshape(H, W), u_hat.reshape(H, W)
                r_hot = int(g2.mean(1).argmax())      # hottest layer (smoke layer);
                acc["ceil_mae_C"].append(float(np.abs(p2[r_hot] - g2[r_hot]).mean()))
                acc["peak_dx_m"].append(float(abs(xs_m[p2.max(0).argmax()] - xs_m[g2.max(0).argmax()])))
        pc = {k: [float(np.nanmean(case_means[c][k])) for c in cases] for k in keys}
        rows[f"s{S}"] = {k: float(np.nanmean(pc[k])) for k in keys}
        rows[f"s{S}"].update({k + "_std": float(np.nanstd(pc[k])) for k in keys})
        rows[f"s{S}"]["per_case_relL2"] = pc["relL2"]
        # Full per-condition breakdown, worst/best condition
        rows[f"s{S}"]["per_case"] = {str(c): {k: pc[k][i] for k in keys} for i, c in enumerate(cases)}
        rows[f"s{S}"].update({k + "_worst": float(np.nanmax(pc[k]) if k != "hot_iou" else np.nanmin(pc[k]))
                              for k in keys})
        rows[f"s{S}"].update({k + "_best": float(np.nanmin(pc[k]) if k != "hot_iou" else np.nanmax(pc[k]))
                              for k in keys})
        rows[f"s{S}"]["n_frames_per_case"] = {str(c): len(case_means[c]["rmse_C"]) for c in cases}
        r = rows[f"s{S}"]
        print(f"  s{S:>4d}: relL2={r['relL2']:.4f}±{r['relL2_std']:.4f}  "
              f"RMSE={r['rmse_C']:.1f}±{r['rmse_C_std']:.1f}C  hotIoU={r['hot_iou']:.3f}  "
              f"hotLayerMAE={r['ceil_mae_C']:.1f}C  peakDx={r['peak_dx_m']:.1f}±{r['peak_dx_m_std']:.1f}m  ({len(cases)} cases: mean±std)")
        for c in cases:
            pcs = r["per_case"][str(c)]
            print(f"      case {c}: relL2={pcs['relL2']:.3f} RMSE={pcs['rmse_C']:.1f}C "
                  f"layerMAE={pcs['ceil_mae_C']:.1f}C peakDx={pcs['peak_dx_m']:.1f}m IoU={pcs['hot_iou']:.2f}")
    out = args.out or os.path.join(os.path.dirname(args.load_model), "fire_metrics.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
