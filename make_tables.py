"""Recompute Tables 1-10 from the archived, unrounded JSON. Python 3.10+."""
import argparse
import csv
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = (1234, 2234, 3234)
BUDGETS = (25, 50, 100, 200)
DATA = "TRIDENT-no-physics"
NAIVE = "TRIDENT-physics(naive)"
NULL = "TRIDENT-NullSpace (ours)"
REFINE = "TRIDENT+refine(K=5)"
SENSE = "Senseiver (reimpl.)"
ANP = "ANP (reimpl.)"
CLASSIC = ["Interp-linear", "Interp-nearest(Voronoi)", "Interp-RBF", "GappyPOD", "Kriging(GP)"]
NAMES = dict(darcy2d="Darcy", burgers1d="Burgers", adv1d="Advection",
             reacdiff1d="Reaction-diffusion", swe2d="Shallow water", cfdtemp2d="CFD temperature",
             temp2d="ERA5", firetemp2d="Tunnel fire")
SPARSE = dict(zip(NAMES, (25, 50, 50, 50, 100, 100, 25, 20)))
IP = dict(zip(NAMES, ("darcy2d_ip_full/run2", "burgers1d_ip_full/run2", "adv1d_ip_full/run2",
                      "reacdiff1d_ip_full/run1", "swe2d_ip_full/run1", "cfdtemp2d_ip_full_all/run1",
                      "temp2d_ip_full/run1", "firetemp2d_ip_full_v2/run1")))
BL = dict(zip(NAMES, ("darcy2d_dl_baselines/run1", "burgers1d_dl_baselines/run5",
                      "adv1d_dl_baselines/run3", "reacdiff1d_dl_baselines/run3",
                      "swe2d_dl_baselines/run3", IP["cfdtemp2d"],
                      "temp2d_dl_baselines/run3", IP["firetemp2d"])))
SENSE_FIX = "swe2d_dl_sens_fix/run3"
TITLES = ["Reconstruction: relative L2", "Training loss at full coverage",
          "Advection: data-only relative L2; other rows in percent",
          "First matched acquisition budgets", "Tunnel fire: seven unseen conditions",
          "Training-seed variability: mean +/- sample SD (* single seed)",
          "Empirical coverage at 90%", "Residual validity: median of Eq. 4",
          "Gate decisions at 1e-2", "Normalizer sweep: relative L2 or percent change"]

def read(results, relative):
    return json.loads((results / "Experiments" / relative).read_text(encoding="utf-8"))

def metrics(results, run):
    return read(results, f"recon_{run}/metrics.json")["rows"]

def finite(value):
    if value is None or not math.isfinite(value):
        raise ValueError(f"Missing or non-finite measurement: {value}")
    return value

def score(results, run, method, sensors):
    return finite(metrics(results, run)[method][f"s{sensors}"]["relL2"])

def pct(value, base):
    return 100 * (value / base - 1)

def change(value):
    return "0" if round(value) == 0 else f"{value:+.0f}"

def display(value, digits):
    """Round once, half-up in decimal, to the printed precision; never used in calculations."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))

def seeded(pde, method):
    if pde == "darcy2d":
        if method == DATA:
            return [f"darcy2d_seed_darcy_s{s}/run{n}" for s, n in zip(SEEDS, (1, 2, 1))]
        return [f"darcy2d_rb_seed_darcy_bl100_s{s}_{tag}/run1"
                for s, tag in zip(SEEDS, ("g5090", "g4090a", "g4090b"))]
    if pde == "burgers1d":
        return [f"burgers1d_rb_seed_burgers_s{s}_g4090a/run1" for s in SEEDS]
    if (pde, method) in (("reacdiff1d", SENSE), ("swe2d", ANP)):
        return [BL[pde]]
    if pde == "firetemp2d" and method == SENSE:
        return []
    runs = (3, 3, 1) if pde == "swe2d" else (1, 1, 1)
    return [f"{pde}_reseed_{pde}_s{s}/run{n}" for s, n in zip(SEEDS, runs)]

def paper_runs(table, pde, method):
    if table == 6 or (method == DATA and pde == "darcy2d"):
        return seeded(pde, method)
    if method == DATA:
        if pde == "firetemp2d":
            return [f"firetemp2d_seed_fire_s{s}/run1" for s in SEEDS]
        return [IP[pde]]
    if method == SENSE and pde == "swe2d":
        return [SENSE_FIX]
    return [BL[pde]]

def reconstruction(results, table, detail):
    rows = [["Dataset (S)", "TRIDENT-IP", "Senseiver", "ANP"] + (["Classical"] if table == 1 else [])]
    for pde, name in NAMES.items():
        sensors = 25 if table == 6 and pde == "firetemp2d" else SPARSE[pde]
        row = [f"{name} ({sensors})"]
        for method in (DATA, SENSE, ANP):
            runs = paper_runs(table, pde, method)
            if not runs:
                row.append("--")
                continue
            values = [score(results, run, method, sensors) for run in runs]
            detail.append(dict(dataset=pde, sensors=sensors, method=method, runs=runs, values=values,
                               mean=mean(values), sd=stdev(values) if len(values) > 1 else None))
            digits = 4 if pde == "temp2d" or (table == 6 and pde == "darcy2d" and method == ANP) else 3
            if table == 1 and pde == "firetemp2d" and method == SENSE:
                digits = 2
            cell = display(mean(values), digits)
            if len(values) > 1:
                cell += " +/- " + display(stdev(values), digits)
            elif table == 6:
                cell += "*"
            row.append(cell)
        if table == 1:
            candidates = {method: score(results, BL[pde], method, sensors) for method in CLASSIC}
            detail.append(dict(dataset=pde, sensors=sensors, classical=candidates, run=BL[pde]))
            row.append(format(min(candidates.values()), ".3f" if pde in ("adv1d","swe2d","cfdtemp2d","temp2d") else ".2f"))
        rows.append(row)
    return rows

def physics(results, detail):
    rows = [["Method"], ["Data-only"], ["+ naive"], ["+ CoGrad"], ["+ null-space"]]
    for pde in list(NAMES)[:4]:
        run = IP[pde]
        fix = run if pde == "reacdiff1d" else f"{pde}_ip_naive_fix2/run1"
        sensors = max(int(k[1:]) for k in metrics(results,run)[DATA] if k.startswith("s"))
        base = score(results, run, DATA, sensors)
        naive = score(results, fix, NAIVE, sensors)
        cograd = score(results, fix, "TRIDENT-CoGrad (ours)", sensors) if pde == "darcy2d" else None
        nullspace = score(results, run, NULL, sensors)
        detail.append(dict(dataset=pde, sensors=sensors, run=run, fix=fix, base=base,
                           naive=naive, cograd=cograd, nullspace=nullspace))
        for row, cell in zip(rows, (NAMES[pde], f"{base:.3f}", f"{naive:.3f}",
                                    "N/A" if cograd is None else f"{cograd:.3f}",
                                    "=" if nullspace == base else f"{nullspace:.3f}")):
            row.append(cell)
    return rows

def sx(n):
    return f"adv1d_sxphys_adv_n{ {45:60, 190:250, 765:1000}[n] }/run1"

def coverage_runs(n, method):
    if n == 45:
        if method == NAIVE:
            return [sx(n)]
        return [f"adv1d_fair_adv_n60_b16_s{s}/run1" for s in SEEDS]
    return [sx(n)] + [f"adv1d_rb_cov_N{n}_s{s}_g5090/run1" for s in SEEDS[1:]]

def coverage(results):
    out = {}
    for n in (45, 190, 765):
        out[n] = {}
        for label, method in zip(("data-only", "co-trained", "null-space", "refinement"),
                                 (DATA, NAIVE, NULL, REFINE)):
            runs = coverage_runs(n, method)
            values = []
            for sensors in BUDGETS:
                value = mean(score(results, run, method, sensors) for run in runs)
                base = mean(score(results, run, DATA, sensors) for run in runs)
                values.append(value if method == DATA else pct(value, base))
            out[n][label] = values
    return out

def darcy_changes(results):
    out = {}
    for key, prefix in (("full",""), ("sparse","sp_")):
        runs = [f"darcy2d_lawcurve_{prefix}n{n}/run1" for n in (60,250,1000)]
        out[key] = [pct(score(results, run, NAIVE, 50), score(results, run, DATA, 50)) for run in runs]
    return out

def acquisition(results, detail):
    rows = [["Dataset (target)", "Random", "Adaptive", "Reduction"]]
    for pde in ("darcy2d", "adv1d", "burgers1d", "reacdiff1d", "swe2d", "temp2d"):
        run = 2 if pde in ("reacdiff1d", "temp2d") else 1
        path = f"active_{pde}_ip_active/run{run}/active.json"
        obj = read(results, path)
        counts, curves = obj["counts"], obj["curves"]
        strict = pde in ("darcy2d", "adv1d", "reacdiff1d")
        target = 0.05 if strict else finite(curves["random"][-1])
        def first(method):
            for count, error in zip(counts, curves[method], strict=True):
                if finite(error) < target or (not strict and error == target):
                    return count
            return None
        random = first("random")
        options = {k:first(k) for k in curves if k.endswith("_cov")}
        adaptive = min(value for value in options.values() if value is not None)
        ratio = (random or counts[-1]) / adaptive
        detail.append(dict(file=path, target=target, strict=strict, random=random, adaptive=options,
                           ratio_or_lower_bound=ratio))
        label = "<0.05" if strict else f"{target:.2g}" if pde == "temp2d" else f"{target:.3f}"
        saving = display_ratio(ratio) if random else f">{math.floor(ratio)}"
        rows.append([f"{NAMES[pde]} ({label})", str(random or f">{counts[-1]}"), str(adaptive), saving+"x"])
    return rows

def display_ratio(value):
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

def fire(results, detail):
    rows = [["Sensors","relL2","RMSE (C)","Layer MAE (C)","Peak error (m)"]]
    reports = [read(results, f"rebuttal/fire_percase_s{s}.json") for s in SEEDS]
    for sensors in (20, 50, 100, 200):
        cells = [str(sensors)]
        for metric, digits in zip(("relL2","rmse_C","ceil_mae_C","peak_dx_m"), (3,1,1,2)):
            means = []
            for obj in reports:
                item = obj[f"s{sensors}"]
                cases = item["per_case"]
                value = mean(finite(v[metric]) for v in cases.values())
                if len(cases) != 7 or not math.isclose(value, item[metric], abs_tol=1e-6):
                    raise ValueError(f"Inconsistent fire cases for {metric} at {sensors}")
                means.append(value)
            cells.append(f"{mean(means):.{digits}f}")
            detail.append(dict(sensors=sensors, metric=metric, seed_means=means, mean=mean(means)))
        rows.append(cells)
    return rows

def calibration(results, detail):
    rows = [["Dataset (S)", "Raw", "Calibrated"]]
    single = {"darcy2d":"s2234", "adv1d":"N765", "cfdtemp2d":"big"}
    for pde in ("darcy2d","adv1d","reacdiff1d","swe2d","cfdtemp2d","firetemp2d","temp2d"):
        sensors = SPARSE[pde]
        suffixes = [single[pde]] if pde in single else [f"s{s}" for s in SEEDS]
        files = [f"rebuttal/uq/uq_{pde}_{suffix}.json" for suffix in suffixes]
        entries = [read(results, path)["by_sensors"][f"s{sensors}"] for path in files]
        vals = [mean(finite(v[method]["coverage"]["0.90"]) for v in entries)
                for method in ("raw","conformal90")]
        rows.append([f"{NAMES[pde]} ({sensors})", *(f"{v:.2f}" for v in vals)])
        detail.append(dict(dataset=pde, files=files, sensors=sensors, coverage=vals))
    return rows

def rho_text(value):
    if value is None:
        return "--"
    if value < 0.01:
        return f"{value:.1e}"
    return f"{value:.2f}" if value < 1 else f"{value:.1f}"

def validity(results, detail, sweep, diagnostic):
    grid = [["Dataset","Coarser","Paper grid","Finer","4th order"]]
    decisions = [["Dataset","rho","Valid?","Inference-time outcome"]]
    medians = {}
    for pde in ("adv1d","reacdiff1d","burgers1d","darcy2d"):
        sub = 2 if pde == "darcy2d" else 4
        records = read(results, f"rebuttal/rho/rho_{pde}.json")["configs"]
        values = {(a["sub"], a["order"]): finite(a["eq4_median"]) for a in records
                  if a["delta"] == 0 and a["n_fields"] == 200}
        stats = [values[(2*sub,2)], values[(sub,2)], values[(sub//2,2)],
                 None if pde == "darcy2d" else values[(sub,4)]]
        medians[pde] = stats[1]
        detail[pde] = stats
        grid.append([NAMES[pde], *map(rho_text, stats)])
    for pde in ("adv1d","darcy2d","burgers1d","reacdiff1d"):
        valid = medians[pde] <= 1e-2
        run = 2 if pde == "reacdiff1d" else 1
        path = f"active_{pde}_ip_active/run{run}/active.json"
        active = read(results, path)
        last = {k: finite(active["curves"][k][-1]) for k in ("random", "residual_cov", "uncertainty_cov")}
        useful = last["residual_cov"] < last["random"]
        diagnostic[pde] = dict(file=path, budget=active["counts"][-1], errors=last,
                               residual_beats_random=useful, valid=valid)
        if valid:
            outcome = f"refinement {min(min(v['refinement']) for v in sweep.values()):.0f}%" if pde == "adv1d" else "refinement enabled"
            if useful:
                outcome += "; residual acquisition usable"
        else:
            if useful:
                note = "residual useful at shocks" if pde == "burgers1d" else "residual acquisition usable"
            else:
                note = "residual acquisition fails" if pde == "reacdiff1d" else "use uncertainty"
            outcome = "refinement off; " + note
        decisions.append([NAMES[pde], rho_text(medians[pde]), "yes" if valid else "no", outcome])
    return grid, decisions

def normalization(results, detail):
    rows = [["N", "Variant", "w", "Val", *map(str, BUDGETS)]]
    for n in (190, 765):
        weights = ["0.01","0.1"] if n == 190 else ["0.001","0.01","0.1","1"]
        frozen = f"adv1d_rb_norm_fixed_N{n}_g4090a/run1"
        variants = [("Data-only", "--", sx(n), DATA), ("Co-train (detached)", "--", sx(n), NAIVE)]
        for weight in weights:
            variants.append(("Co-train (fixed)", weight, f"adv1d_rb_norm_none_w{weight}_N{n}_g4090a/run1", NAIVE))
        variants.extend([("Fine-tune (frozen)", "1", frozen, "TRIDENT-WSFT(fixed,w=1)"),
                         ("Null-space (frozen)", "--", frozen, NULL), ("Refinement K=5", "--", frozen, REFINE)])
        for label, weight, run, method in variants:
            val = None
            if method != REFINE:
                history = read(results, f"recon_{run}/curve.json")["curves"][method]
                val = min(item["val_relL2"] for item in history if item["val_relL2"] is not None)
            values = [val] + [score(results, run, method, s) for s in BUDGETS]
            if method == DATA:
                base = values
                cells = [f"{val:.4f}"] + [f"{v:.3f}" for v in values[1:]]
            else:
                cells = ["--" if v is None else change(pct(v, b)) for v,b in zip(values, base)]
            detail.append(dict(run=run, method=method, val_and_test=values, denominator=base))
            rows.append([str(n),label,weight,*cells])
    return rows

def build(results):
    details = {str(i): [] for i in range(1, 11)}
    sweep = details["3"] = coverage(results)
    table3 = [["N", "Method", *map(str, BUDGETS)]]
    for n, group in sweep.items():
        for key, values in group.items():
            cells = [f"{v:.3f}" if key == "data-only" else change(v) for v in values]
            table3.append([str(n),key,*cells])
    details["8"] = {}
    diagnostic = {}
    grid, decisions = validity(results, details["8"], sweep, diagnostic)
    details["9"] = dict(threshold=0.01, paper_grid={k:v[1] for k,v in details["8"].items()},
                        final_budget=diagnostic)
    tables = [reconstruction(results, 1, details["1"]), physics(results, details["2"]),
              table3, acquisition(results, details["4"]), fire(results, details["5"]),
              reconstruction(results, 6, details["6"]), calibration(results, details["7"]),
              grid, decisions, normalization(results, details["10"])]
    return tables, details

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    tables, details = build(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for number, (title, rows) in enumerate(zip(TITLES, tables, strict=True), 1):
        with (args.out / f"table_{number:02}.csv").open("w", encoding="utf-8", newline="") as target:
            csv.writer(target).writerows(rows)
        report.append(f"## Table {number}. {title}\n")
        for index, row in enumerate(rows):
            report.append("| " + " | ".join(row) + " |")
            if not index:
                report.append("| " + " | ".join(["---"] * len(row)) + " |")
        report.append("")
    text = "\n".join(report)
    print(text, end="")
    (args.out / "tables.md").write_text(text, encoding="utf-8")
    (args.out / "statistics.json").write_text(json.dumps(details, indent=2, allow_nan=False), encoding="utf-8")

if __name__ == "__main__":
    main()
