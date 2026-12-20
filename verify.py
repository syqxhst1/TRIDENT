"""Verify published bytes, result indexes, recipes and dependency links. No dependencies."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def check(condition, label):
    if not condition:
        raise ValueError(label)

def invalid(s):
    raise ValueError("Invalid JSON number: " + s)

@lru_cache(None)
def read(path):
    return json.loads((ROOT / path).read_bytes(), parse_constant=invalid)

def main():
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        sha, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and name not in hashes, name)
        check(sha256(path.read_bytes()).hexdigest() == sha, f"Digest mismatch: {name}")
        hashes[name] = sha
        if name.endswith(".json"):
            read(name)
    rows = (ROOT / "results/reconstruction_index.jsonl").read_text(encoding="utf8").splitlines()
    unique = set()
    for line in rows:
        row = json.loads(line, parse_constant=invalid)
        for prefix in ("", "curve_"):
            path = row[prefix+"file"]
            check(hashes[path] == row[prefix+"sha256"], path)
        path = row["file"]
        key = path, row["method"], "s"+str(row["eval_sensors"])
        check(key not in unique, key)
        unique.add(key)
        check(read(path)["rows"][key[1]][key[2]] == row["scores"], key)
    evaluations = read("results/evaluation_index.json")
    for row in evaluations:
        check(hashes[row["file"]] == row["sha256"], row["file"])
    jobs = read("configs/runs.json")
    seen = set()
    for key, item in jobs.items():
        check("results/Experiments/"+item["source"] in hashes, key)
        check(item["argv"][0] in hashes, key)
    for keys in read("configs/targets.json").values():
        for key in keys:
            chain = set()
            while key:
                check(key not in chain, "Cycle: "+key)
                chain.add(key)
                key = jobs[key]["depends_on"]
            seen.update(chain)
    check(seen == set(jobs), "Unreferenced recipe(s)")
    print(f"OK: {len(hashes)} checksums, {len(rows)} reconstruction rows, "
          f"{len(evaluations)} evaluations, {len(seen)} recipes.")

if __name__ == "__main__":
    main()
