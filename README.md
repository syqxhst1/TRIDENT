# TRIDENT

Code and archived results for our KDD 2027 paper:

**TRIDENT: Geometry-Aware Field Reconstruction from Sparse Sensors with Inference-Time Physics and Adaptive Sensing**  
Yongqiang Sun, Tao Chen, Daobin Luo, Weishan Zhang, Wenbin Liu, Xiaoli Li, Wei Zhang  
KDD 2027 · Paper: https://doi.org/10.1145/3862868.3871696 · Archived release (v1.0): https://doi.org/10.5281/zenodo.25454685

TRIDENT reconstructs a physical field, with uncertainty estimates, from a few point sensors. Physics is used only at inference time: if a quick residual-validity check on the training data passes, the latent state of each test instance is refined with the PDE residual while the trained weights stay fixed. The same backbone also chooses where to place additional sensors.

## Reproducing Tables 1–10 and Figure 3

The saved results in `results/` are enough to regenerate Tables 1–10 and Figure 3 of the paper; no GPU, dataset or training is needed. `make_tables.py` needs only the Python standard library (Python 3.10 or newer), and `make_figures.py` also needs Matplotlib.

```sh
python verify.py          # optional: checks the file checksums and indexes
python make_tables.py     # writes generated/tables.md and table_01.csv ... table_10.csv
python -m pip install -r requirements-figures.txt
python make_figures.py    # writes generated/coverage_law.png (Figure 3)
```

`generated/statistics.json` and `generated/coverage_law.csv` keep the values before rounding. Both scripts accept `--results` and `--out` if you move the folders. Figures 1 and 2 of the paper are schematic illustrations and are not generated here.

`results/` also contains runs that the paper does not use, so please do not average all runs with similar names. [PROTOCOL.md](PROTOCOL.md) lists the runs behind each table, how each number is computed, and which settings could not be fully recovered from our records.

## Installation

For training and new experiments we used Python 3.11 and PyTorch with CUDA:

```sh
conda env create -f environment.yml
conda activate trident-release
python -m unittest discover -s tests
```

Alternatively, run `python -m pip install -r requirements.txt` in a fresh virtual environment, choosing the PyTorch build for your machine at https://pytorch.org/get-started/locally/. A quick check on synthetic data:

```sh
python Experiments/run_reconstruction.py --demo --pde adv1d --steps 2 --n 32 --batch 2 --n_sensors 20 --eval_fields 1 --methods nophys --no_baselines --no_pinn
```

## Re-running the experiments

`configs/runs.json` holds the settings of every run behind the tables, and `configs/targets.json` groups them by table (plus `figure_3` and `controls`). The settings were reconstructed from our logs; they are not verbatim copies of the original commands (see PROTOCOL.md). Suffixes such as `_g5090` in run names only record which machine ran the job. `launch.py` prints the commands and runs them only with `--execute`:

```sh
python launch.py 1                                   # print the commands for Table 1
python launch.py 3 figure_3
python launch.py 8 --pde darcy2d --data-dir DATA --execute
```

New outputs go to `runs/`; `results/` is never overwritten. Finished jobs (marked `.complete`) are skipped on a second call, and `--pde` restricts a call to one dataset. Training everything takes a lot of GPU time.

Main scripts: `Experiments/run_reconstruction.py` (models, baselines and training-time physics), `Experiments/run_active_sensing.py` (sensor placement), `Experiments/analyze_fire.py` (tunnel-fire metrics) and `Experiments/rebuttal_eval.py` (uncertainty, residual checks, refinement and timing). The models and training code are in `tridentlib/`. The shell scripts in `rebuttal/` are the job queues we used for additional controls; their checkpoint defaults differ from the paper runs, so use `launch.py` to reproduce the tables.

## Data

The datasets are needed only for training. Put them in `DATA/` in this folder, or pass `--data-dir`. The loader finds files by name, so keep only the files below directly in `DATA/` and put other versions (other viscosities, 3D data) in subfolders.

**PDEBench.** Download from [DaRUS](https://doi.org/10.18419/darus-2986) or with the [PDEBench download scripts](https://github.com/pdebench/PDEBench/tree/main/pdebench/data_download); please follow the PDEBench terms and cite Takamoto et al. (2022).

| Task | File |
|---|---|
| Darcy | `2D_DarcyFlow_beta1.0_Train.hdf5` |
| Burgers | `1D_Burgers_Sols_Nu0.001.hdf5` |
| Advection | `1D_Advection_Sols_beta0.1.hdf5` |
| Reaction–diffusion | `ReacDiff_Nu0.5_Rho1.0.hdf5` |
| Shallow water | `2D_rdb_NA_NA.h5` |
| Compressible CFD | `2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5` |

`reacdiff1d` is the one-dimensional reaction–diffusion problem, not the two-dimensional diffusion–reaction file. `cfdtemp2d` reconstructs the temperature proxy pressure/density from the CFD file; it is unrelated to the tunnel-fire data.

**ERA5.** From the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download): reanalysis, 2 m temperature, hourly, 1 January to 30 November 2025, area 55°N–20°N and 70°E–140°E on the 0.25° grid. Merge the downloads in time order, without gaps or duplicate hours, into one NetCDF-4 file named `data_stream-oper_stepType-instant.nc`, with `t2m` in kelvin ordered time × latitude × longitude (141 × 281, north to south, starting 2025-01-01 00:00 UTC). The code uses the first 6,000 or 8,000 hours. Please credit [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47).

**Tunnel fire.** These simulation data are not included in this release; please contact the authors if you need them. Put the case files (`*mw*.npy`) under `DATA/fireData/`. The loader uses the temperature channel only, removes duplicate cases and splits the data by case. For this dataset, `results/` contains evaluation statistics only.

## License and citation

The code is released under the [MIT License](LICENSE) and the saved results in `results/` under [CC BY 4.0](results/LICENSE). The datasets keep their own terms.

If you use this code or the results, please cite our paper (also in [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{sun2027trident,
  title     = {{TRIDENT}: Geometry-Aware Field Reconstruction from Sparse Sensors with Inference-Time Physics and Adaptive Sensing},
  author    = {Sun, Yongqiang and Chen, Tao and Luo, Daobin and Zhang, Weishan and Liu, Wenbin and Li, Xiaoli and Zhang, Wei},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871696}
}
```
