# Saved experimental outputs

Paths in both indexes are relative to the **release root**, not this directory.
Each file under `Experiments/` is a saved output. The archive contains
more experiments than the paper uses. Do not pool all runs, or infer table
membership from the last run number.

## Indexes

- `reconstruction_index.jsonl`: 2,430 rows from 147 multi-budget reconstruction
  runs. A row addresses one (experiment, run, method, evaluation budget) cell.
  `file` identifies the metrics and `curve_file` the matching training curves.
  `train_sensors` is the training budget. `eval_sensors` is the budget used
  for that row. `eval_layout_seeds` are test sensor layouts, **not** independent
  training seeds. The `scores` dictionary matches
  `metrics["rows"][method]["s" + str(eval_sensors)]`. Timings were recorded
  under different hardware and load conditions.
- `evaluation_index.json`: 50 entries: 19 active-sensing files, 16 uncertainty
  evaluations (the rerun including quantile calibration), 6 residual sweeps,
  4 gate-disabled controls, 2 refinement evaluations, and 3 fire case reports.
  The earlier uncertainty run is superseded, not a second set of replicates.
  Fire outputs contain evaluation statistics only. No third-party simulation
  fields, training examples, or checkpoint binaries are distributed.

The 351 experiment JSON files include seven historical files outside the
two source indexes: the single-budget metrics and curves in
`recon_darcy2d_cograd_long/run1`, `recon_darcy2d_cograd_v1/run1`, and
`recon_darcy2d/run1` (the early DARC run, using timestamped names), plus
`recon_firetemp2d_ip_full_v2/run1/fire_metrics.json`. The last file is an
older fire evaluation, not one of the per-case reports. The old single-budget
format stores scores directly under the method key.

## Integrity and portability

Identical copies of each experiment-relative file have been collapsed.
Absolute checkpoint locations were replaced with project-relative references;
these identify the source run, not a bundled model. Hardware label suffixes
in experiment tags are retained to match the recorded runs.
File hashes (`sha256`, `curve_sha256`) cover the published bytes. The
`source_sha256` and `curve_source_sha256` fields record the original,
pre-conversion file digests.

All finite numeric results are retained. To support strict JSON, nonfinite
values were converted to `null`. Ten `rho_code` entries in the uncertainty
files were positive infinity; the other converted values were NaN.
Missing or nonfinite scores must not be treated as zero. The historical
`rho_code` diagnostic is not a substitute for `eq4_median` in the residual
sweeps under `Experiments/rebuttal/rho/`.
