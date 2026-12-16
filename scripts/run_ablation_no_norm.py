"""
Normalisation ablation (Go 2): proposed model WITHOUT the Euclidean
unit-circle normalisation layer, Datasets A and B, seeds 0-9.

Everything else is identical to scripts/run_proposed_model.py (same shared
seeded loader and splits, same backbone/heads, loss, optimiser, epochs, early
stopping, metrics). It reuses that script's run_one()/main() directly and
only swaps in a model class whose phase head outputs the raw tanh (sin, cos)
pair (the "commented-out norm" version used for Fig VII, now for all seeds).

With-norm numbers are NOT re-trained: they are read from the existing
results/task2_baseline_results.csv (proposed_model rows) and printed next to
the no-norm results at the end.

Resumable: finished (dataset, seed) runs are skipped, so you can stop and
restart any time.
Output: results/ablation_norm_results.csv
        checkpoints_proposed_no_norm/<dataset>/seed_<seed>/
Does not touch src/main.py or any existing checkpoint.

Run from the repo root:  python scripts/run_ablation_no_norm.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

import run_proposed_model as rpm  # sets up determinism, imports TF

import pandas as pd
from tensorflow.keras import layers, Model
from src.models.base_model import BaseMetalensModel


class ProposedNoNorm(BaseMetalensModel):
    """Proposed model minus the Euclidean normalisation layer. Backbone and
    heads are byte-for-byte the same as BaseMetalensModel._build_model()."""

    def _build_model(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(256)(inputs)
        x = layers.ReLU()(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(128)(x)
        x = layers.ReLU()(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(64)(x)
        x = layers.ReLU()(x)

        amplitude = layers.Dense(32)(x)
        amplitude = layers.ReLU()(amplitude)
        amplitude = layers.Dense(1, activation='sigmoid', name='amplitude')(amplitude)

        phase_features = layers.Dense(32)(x)
        phase_features = layers.ReLU()(phase_features)
        phase_sin = layers.Dense(1, activation='tanh', name='phase_sin')(phase_features)
        phase_cos = layers.Dense(1, activation='tanh', name='phase_cos')(phase_features)

        # ABLATION: no Euclidean normalisation -- raw (sin, cos) straight out.
        phase_components = layers.Concatenate(name='phase_components')([phase_sin, phase_cos])
        return Model(inputs=inputs, outputs=[amplitude, phase_components])


MODEL_NAME = 'proposed_no_norm'
DATASETS = [('DatasetA.xlsx', 'A_1073'), ('DatasetB.xlsx', 'B_576')]
RESULTS_CSV = REPO_ROOT / 'results' / 'ablation_norm_results.csv'
CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_proposed_no_norm'
WITH_NORM_CSV = REPO_ROOT / 'results' / 'task2_baseline_results.csv'


def summary():
    cols = ['phase_r2_circular', 'mean_angular_error_rad', 'median_angular_error_rad',
            'amplitude_mse', 'frac_unit_circle_invalid']
    frames = []
    if WITH_NORM_CSV.exists():
        w = pd.read_csv(WITH_NORM_CSV)
        frames.append(w[(w['model'] == 'proposed_model') & (w['dataset'].isin(['A_1073', 'B_576']))])
    if RESULTS_CSV.exists():
        frames.append(pd.read_csv(RESULTS_CSV))
    if not frames:
        return
    d = pd.concat(frames)
    g = d.groupby(['dataset', 'model'])[cols]
    out = g.mean().round(3).astype(str) + ' ± ' + g.std().round(3).astype(str)
    out['n_seeds'] = d.groupby(['dataset', 'model']).size()
    pd.set_option('display.width', 250)
    print('\n=== Normalisation ablation (mean ± SD over seeds) ===')
    print(out.to_string())


if __name__ == '__main__':
    # Swap the model class / name used inside run_proposed_model's run_one().
    rpm.BaseMetalensModel = ProposedNoNorm
    rpm.MODEL_NAME = MODEL_NAME
    rpm.main(results_csv=RESULTS_CSV, checkpoint_root=CHECKPOINT_ROOT, datasets=DATASETS)
    summary()
