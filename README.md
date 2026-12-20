# TRIDENT v1.0

**Geometry-Aware Field Reconstruction from Sparse Sensors with Inference-Time Physics and Adaptive Sensing**  
Yongqiang Sun, Tao Chen, Daobin Luo, Weishan Zhang, Wenbin Liu, Xiaoli Li, Wei Zhang · KDD 2027 · [paper DOI](https://doi.org/10.1145/3862868.3871696)

TRIDENT-IP maps a set of sparse measurements to a field and uncertainty estimates. A training-only test decides whether to refine the latent state using the physical residual. The weights stay frozen at inference.

## Reproduce Tables 1–10 and Figure 3

Run inside the extracted release directory. **No training, GPU, dataset, checkpoint, network service or LaTeX installation is needed for replay.** Tables need only the Python 3.10+ standard library. Figure 3 also needs Matplotlib. Installation of packages requires an index or local wheels.

```sh
python verify.py
python make_tables.py
python -m pip install -r requirements-figures.txt
python make_figures.py
```

- `verify.py` checks the SHA-256 manifest, both indexes and recipe dependencies; it is optional for replay. `generated/tables.md` is the text printed by `make_tables.py`. Each table also has its own `table_01.csv` through `table_10.csv`. `statistics.json` preserves values before display formatting.
- `generated/coverage_law.png` is Figure 3. `coverage_law.csv` contains all 33 distinct plotted points, including the two Darcy controls. This is a redrawing from measurements, not a copy of a stored bitmap. Rendering can vary slightly by font and backend.
- To change locations pass `--results results --out generated` to either script. Both read the saved experiment files directly. The indexes are for navigation, not a second table of answers. Keep the supplied directory structure.
- Figures 1 and 2 are conceptual illustrations, not numerical plots. The scope of these scripts is **all ten tables and Figure 3**, not those illustrations or reconstruction of individual field images.
- See [protocol and run selection](PROTOCOL.md) for exact estimators, missing values, display precision and historical limitations. The archived results include additional experiments not used by these tables. Do not average every run with a similar name.

## Installation for new experiments

Use Python 3.11, a CUDA-capable PyTorch build appropriate to the machine, and sufficient memory for the chosen grid. A reference environment, not a hardware-independent lockfile, is provided.

```sh
conda env create -f environment.yml
conda activate trident-release
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests
```

Alternatively create a fresh virtual environment and install `python -m pip install -r requirements.txt`. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) if you need a platform-specific torch wheel. An inexpensive synthetic check is:

```sh
python Experiments/run_reconstruction.py --demo --pde adv1d --steps 2 --n 32 --batch 2 --n_sensors 20 --eval_fields 1 --methods nophys --no_baselines --no_pinn
```

## Launch configurations

[configs/targets.json](configs/targets.json) maps each table number, `figure_3` and `controls` to the records in [configs/runs.json](configs/runs.json). Each recipe contains an argument vector, saved output path relative to `results/Experiments/`, dependency and provenance notes. Keys are identifiers; GPU suffixes do not select devices. These are **rerun recipes**, not proof of original command lines.

```sh
python launch.py 1
python launch.py 3 figure_3
python launch.py 7 --pde adv1d
python launch.py 8 --pde darcy2d --data-dir DATA --execute
```

Only `--execute` runs jobs. The launcher prints each resolved command, schedules prerequisite training before checkpoint evaluations, and writes to `runs/`, never to `results/`. Only outputs with a launcher-created `.complete` marker are skipped. Inspect interrupted jobs or use a fresh extraction before retrying. Configure GPU visibility in your shell. Use `--pde` to run one dataset, e.g. to omit restricted inputs. Training all targets can take considerable GPU time. The supplied JSON is sufficient to check every reported table without that expense.

`Experiments/run_reconstruction.py` runs the learned models, classical baselines and training-time physics controls. `run_active_sensing.py` evaluates acquisition. `analyze_fire.py` reports case-stratified metrics. `rebuttal_eval.py` covers UQ, residual sweeps, forced-on refinement stress tests and timing. `tridentlib/` implements the models, operators, data loading and training. The optional Bash queues in `rebuttal/` preserve additional controls; they use their own checkpoint defaults, not the exact paper-run selections. For the tables use `launch.py`.

## Data access for training only

Set up `DATA/` in the package root or use `launch.py ... --data-dir PATH`. Keep one matching file per task in this directory. Keep other viscosities, versions and 3D data in separate subdirectories so automatic file selection cannot silently change the task.

**PDEBench.** Use the [official DaRUS data collection](https://doi.org/10.18419/darus-2986) or the [PDEBench download tools](https://github.com/pdebench/PDEBench/tree/main/pdebench/data_download). Search for and retain the filenames below. Follow the upstream dataset terms and cite Takamoto et al. (2022).

| Task | File |
|---|---|
| Darcy | `2D_DarcyFlow_beta1.0_Train.hdf5` |
| Burgers | `1D_Burgers_Sols_Nu0.001.hdf5` |
| Advection | `1D_Advection_Sols_beta0.1.hdf5` |
| Reaction–diffusion | `ReacDiff_Nu0.5_Rho1.0.hdf5` |
| Shallow water | `2D_rdb_NA_NA.h5` |
| Compressible CFD | `2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5` |

`reacdiff1d` is the one-dimensional space-time problem, not the two-dimensional diffusion–reaction file. `cfdtemp2d` uses a pressure/density temperature proxy, not the tunnel-fire corpus.

**ERA5.** In the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download) sign in, accept the provider's terms, select reanalysis, 2 m temperature, hourly, January–November 2025 inclusive, North/West/South/East = 55/70/20/140 degrees. Use the 0.25° grid. Export as NetCDF-4 or convert to it, merging chunks chronologically with no missing or duplicate hours. Put `data_stream-oper_stepType-instant.nc` in `DATA/` with `t2m` in kelvin ordered time × latitude × longitude, 141 × 281 points north to south, beginning 2025-01-01 00:00 UTC. The code uses the first 6,000 or 8,000 frames. The later part of the original download is not needed. Credit [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47).

**Tunnel fire.** These third-party simulation fields are **not distributed**. Request access through the paper's corresponding author for referral to the original provider, describing the intended research use. Access requires the provider's approval and compliance with its access, use and redistribution conditions; access is not guaranteed. Neither license below grants rights to the corpus. Authorized users place the original case files under `DATA/fireData/`. The temperature loader reads channel 0, excludes coordinate slots and deduplicates before the case-wise split. The included JSON contains evaluation statistics, not raw fields.

## License and citation

Code, configuration and documentation: [MIT](LICENSE). Saved measurements, indexes and derived tables and plots: [CC BY 4.0](results/LICENSE). Upstream data and dependencies remain subject to their own terms. Cite the paper using [CITATION.cff](CITATION.cff). The DOI there identifies the paper; the archived copy of this release on Zenodo has its own DOI, shown on its record page.
