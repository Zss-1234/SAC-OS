# SAC-OS

Code for **SAC-OS: A deep reinforcement learning based multi-objective microgrid energy optimization framework enhanced with operational safety**.

## Repository layout

```text
sac/       SAC-OS, SAC-RS and SAC-without-OS implementations
ddpg/      DDPG and TD3 baselines
dqn/       Sequential DQN baseline
env/       Microgrid environments
utils/     Action projection and replay utilities
data/      Dataset construction scripts and processed CSV files
runners/   Training, test, ablation, Pareto and evaluation entry points
```

## Requirements

```bash
pip install -r requirements.txt
```

The original experiments used Python with `torch`, `gym`, `numpy`, `pandas`, `tqdm` and `matplotlib`; dataset preparation additionally uses `xarray` and `cdsapi`.

Run commands from the repository root.

## Data

The processed data are:

```text
data/your_data_train.csv    2019-2020 training pool (728 days)
data/your_data_test.csv     2021 held-out test year (359 days)
```

The full combined series is in `data/your_data.csv`. The split is chronological; no test year is used for training.

## Current experiments

All experiments use five independent seeds `0,1,2,3,4`.

### Four algorithms: training and held-out test

```bash
python runners/run_four_algo_train_multiseed.py \
  --episodes 500 --seeds 0,1,2,3,4 \
  --prefix four_algo_five_seeds \
  --out results_four_algo_five_seeds_train

python runners/run_four_algo_test_multiseed.py \
  --seeds 0,1,2,3,4 \
  --tag-prefix four_algo_five_seeds \
  --out results_four_algo_five_seeds_test
```

### Safety ablations

```bash
python runners/run_safety_ablation_train.py --episodes 500 --seeds 0,1,2,3,4
python runners/run_safety_ablation_test.py --seeds 0,1,2,3,4
```

### Pareto weight sweep

```bash
python runners/run_pareto_weights.py --seeds 0,1,2,3,4 --episodes 500
python runners/plot_pareto.py
```

### Additional evaluation and plotting

```bash
python runners/evaluate_test.py
python runners/plot_multiseed_dir.py
python runners/plot_safety_training_pairs.py
python runners/measure_inference_latency.py
python runners/plot_day_dispatch.py
python runners/dg_output_stats.py
python runners/evaluate_cost_breakdown.py
```

`plot_day_dispatch.py` uses the SAC-OS seed-0 checkpoint and defaults to test-set day 58 (2021-02-28). It writes `results_day_dispatch/fig7_day_dispatch.png` and `results_day_dispatch/day_dispatch_hourly.csv`.

`evaluate_cost_breakdown.py` requires an algorithm and a model tag; check its `--help` output for the current argument names.

## Outputs

Training stores models under `model/`, raw curves under `list/`, and experiment summaries/figures under `results_*`. These directories are intentionally excluded from Git by `.gitignore`.
## Raw-data preparation

The large raw inputs are not included in Git. The preprocessing scripts use environment variables or local raw-data folders:

- UCI household load: set UCI_LOAD_RAW to the raw text file.
- CAISO price CSVs: set CAISO_PRICE_DIR (default data/raw/caiso).
- ERA5: set CDSAPI_KEY for data/download_era5.py; set ERA5_NC_DIR when converting the downloaded files.

Processed CSV files used by the experiments are already under data/.