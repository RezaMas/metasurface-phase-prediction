# Predicting metasurface transmission amplitude and phase

This study compares a physics-constrained neural network with direct phase regression (A), sine-only prediction (B) and complex regression (C). The proposed network predicts amplitude and a normalized sine/cosine pair for phase.

## Data

Keep the workbooks in the project root and preserve row order.

| Workbook | Samples | Main evaluation |
| --- | ---: | --- |
| DatasetA.xlsx | 1,073 | Baselines, stratified splits and normalization ablation |
| DatasetB.xlsx | 576 | Baselines, stratified splits and normalization ablation |
| DatasetC.xlsx | 290 | Stratified five-fold cross-validation |

Inputs are `diameter`, `height`, `period` (nm) and `incident_angle`. Targets are `amplitude` and `phase` (radians). Each row represents one simulation. Different rows can share geometry at different angles.

## Setup

The reference environment uses Python 3.12.4 on Windows with CPU TensorFlow. From the project root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
```

For a short installation check, run `python scripts/run_task4_kfold.py --dry-run`. This uses separate output paths and runs two seeds on one fold for 20 epochs.

## Reproduce the tables

Run these commands in order from the project root. Keep the locally generated checkpoints until all dependent analyses and plots are complete.

```shell
# Table I. Train the proposed model and baselines, then summarize.
python scripts/run_proposed_model.py
python scripts/run_baseline_a.py
python scripts/run_baseline_b.py
python scripts/run_baseline_c.py
python result_comparison.py

# Table II. Sine-only phase ambiguity
python scripts/make_baseline_b_table.py

# Table III. Stratified versus random splits
python scripts/run_task3_stratified_split.py
python results_task3_comparison.py

# Table IV. Dataset C
python scripts/run_task4_kfold.py
python scripts/run_task4_kfold.py --summarize

# Supplementary Tables S1 and S2, respectively
python scripts/audit_leakage_checkpoints.py
python scripts/run_ablation_no_norm.py
```

The proposed model also runs a random split on C. Use the five-fold summary for Table IV. In the S1 output, `leaked` means the same geometry occurs in training. The ablation script compares raw and normalized phase components.

Training writes metrics to `results/` and weights and split records to `checkpoints*/`. Scripts can skip completed runs based on CSV entries. Start in a clean directory when retraining from scratch.

## Figures

Run the following commands after training. The first trains a separate Dataset A model with seed 0 for Figure III. The remaining commands use saved weights for Figures IV–VI. Seed 0 is an example for the error histograms.

```shell
python main.py
python scripts/plot_baseline_b_vs_proposed.py --dataset A_1073 --seed 0
python scripts/plot_baseline_a_vs_proposed.py --dataset A_1073 --seed 0
python scripts/plot_baseline_a_vs_proposed.py --dataset B_576 --seed 0
```

See `figures/` for generated plots. For Figure VII, run `main.py` once as supplied. Save the phase-component plots separately. In a working copy of `main.py`, replace the import of `BaseMetalensModel` with `from scripts.run_ablation_no_norm import ProposedNoNorm as BaseMetalensModel` and rerun in a clean directory with the same inputs. Compare corresponding plots for Dataset A, seed 0. The scripts do not assemble final manuscript layouts, schematics or annotations.

## Split records

The loaders regenerate the splits. The accompanying `splits.npz` provides the reference row indices without weights or local paths. Indices start at zero for the first data row after the header. Each prefix has three suffixes, `_train`, `_val` and `_test`.

| Example prefix | Coverage |
| --- | --- |
| `A_random_seed_0` | A, B and C, seeds 0–9, approximately 70/20/10 train/validation/test |
| `B_stratified_seed_0` | A and B, seeds 0–9, stratified by whether period minus diameter is below 50 nm |
| `C_fold_0` | Folds 0–4, fixed split seed 42, each shared across initialization seeds 0–9 |

```python
import numpy as np
import pandas as pd

data = pd.read_excel("DatasetA.xlsx")
with np.load("splits.npz", allow_pickle=False) as splits:
    test = data.iloc[splits["A_random_seed_0_test"]]
print(len(test))  # 107
```

## Licensing

The MIT license in `LICENSE` covers the software and documentation. No separate reuse license is granted here for the workbooks or split records.
