"""Preview or execute a table's training/evaluation recipes (not needed for replay)."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text(encoding="utf-8"))

def plan(targets, jobs, keys):
    ordered = {}
    def visit(key, stack):
        if key in stack:
            raise ValueError(f"Cyclic dependency: {key}")
        if key in ordered:
            return
        job = jobs[key]
        if job["depends_on"]:
            visit(job["depends_on"], stack + [key])
        ordered[key] = job
    for target in keys:
        for key in targets[target]:
            visit(key, [])
    return ordered

def main():
    targets = config("targets")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=list(targets))
    parser.add_argument("--execute", action="store_true", help="Actually train/evaluate; default prints commands only")
    parser.add_argument("--pde", help="Filter by dataset (e.g. adv1d)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "DATA")
    args = parser.parse_args()
    selected = plan(targets, config("runs"), args.targets)
    matched = 0
    for key, job in selected.items():
        argv = job["argv"]
        pde = "firetemp2d" if argv[0].endswith("analyze_fire.py") else argv[argv.index("--pde")+1]
        if args.pde and pde != args.pde:
            continue
        matched += 1
        target = ROOT / "runs" / job["source"]
        data_dir = args.data_dir.resolve()
        command = [*argv, "--data_dir", str(data_dir)]
        print(f"# {key}", flush=True)
        print(shlex.join(["python", "-u", *command]), flush=True)
        if not args.execute:
            continue
        if not data_dir.is_dir():
            raise SystemExit(f"Missing input directory: {data_dir}")
        marker = target.with_suffix(".complete")
        if target.exists():
            if not marker.is_file():
                raise SystemExit(f"Unconfirmed output; inspect before retrying: {target}")
            print(f"Existing output, skipping {key}", flush=True)
            continue
        if marker.exists():
            raise SystemExit(f"Missing output for completion marker: {marker}")
        if job["depends_on"]:
            ckpt = ROOT / "runs" / job["depends_on"] / "model_nophys.pt"
            if not ckpt.is_file():
                raise SystemExit(f"Missing dependency: {ckpt}")
        if argv[0].endswith("run_reconstruction.py") and target.parent.exists():
            raise SystemExit(f"Refusing to overwrite a partial run: {target.parent}")
        subprocess.run([sys.executable, "-u", *command], cwd=ROOT, check=True)
        if not target.is_file():
            raise SystemExit(f"No completed result at {target}")
        json.loads(target.read_text(encoding="utf-8"))
        marker.touch(exist_ok=False)
    if not matched:
        parser.error("No matching recipes for this dataset and target")

if __name__ == "__main__":
    main()
