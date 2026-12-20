# coding = utf-8
"""
Aggregate metrics.json of repeated runs (different --train_seed) into
mean ± std tables (markdown), one block per group.

  python Experiments/aggregate_rebuttal.py \
      --group "Adv N=190=runs/recon_adv1d_sxphys_adv_n250*" \
      --group "Adv N=765=runs/recon_adv1d_sxphys_adv_n1000*" \
      --metric relL2 --pct_vs "TRIDENT-no-physics"

The last run*/ directory of each matched experiment is used (a half-finished
run should be deleted first). With --pct_vs, non-reference rows are reported as
the per-seed percentage change w.r.t. that row, then averaged (paired).
"""
import argparse, glob, json, os
import numpy as np


def last_metrics(d):
    runs = sorted(glob.glob(os.path.join(d, "run*", "metrics.json")),
                  key=lambda p: int(p.split("run")[-1].split(os.sep)[0]))
    return json.load(open(runs[-1]))["rows"] if runs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help='"Name=glob[,glob...]"')
    ap.add_argument("--metric", default="relL2", help="relL2 | cov90 | err_sig_corr | t_ms")
    ap.add_argument("--pct_vs", default=None)
    ap.add_argument("--skip_classic", action="store_true")
    a = ap.parse_args()
    for g in a.group:
        name, pat = g.rsplit("=", 1)
        dirs = sorted({d for p in pat.split(",") for d in glob.glob(p.strip()) if os.path.isdir(d)})
        runs = [r for r in (last_metrics(d) for d in dirs) if r]
        print(f"\n### {name}  ({len(runs)} runs: {', '.join(os.path.basename(d) for d in dirs)})\n")
        if not runs:
            continue
        meths = [m for m in runs[0] if sum(m in r for r in runs) >= 1]
        keys = sorted({k for r in runs for m in r for k in r[m] if k.startswith("s")},
                      key=lambda k: int(k[1:]))
        print("| method | n | " + " | ".join(k.replace("s", "S=") for k in keys) + " |")
        print("|---|---|" + "---|" * len(keys))
        for m in meths:
            if a.skip_classic and m.startswith(("Interp", "Gappy", "Krig", "PINN")):
                continue
            cells, nmax = [], 0
            for k in keys:
                vals, ref = [], []
                for r in runs:
                    if m in r and k in r[m] and np.isfinite(r[m][k].get(a.metric, np.nan)):
                        v = r[m][k][a.metric]
                        if a.pct_vs and m != a.pct_vs and a.pct_vs in r and k in r[a.pct_vs]:
                            v = 100 * (v / r[a.pct_vs][k][a.metric] - 1)
                        vals.append(v)
                nmax = max(nmax, len(vals))
                if not vals:
                    cells.append("–")
                elif len(vals) == 1:
                    cells.append(f"{vals[0]:+.1f}%" if (a.pct_vs and m != a.pct_vs) else f"{vals[0]:.4f}")
                else:
                    mu, sd = np.mean(vals), np.std(vals, ddof=1)
                    cells.append(f"{mu:+.1f}±{sd:.1f}%" if (a.pct_vs and m != a.pct_vs) else f"{mu:.4f}±{sd:.4f}")
            print(f"| {m} | {nmax} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
