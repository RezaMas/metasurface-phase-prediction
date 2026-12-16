"""
Leakage audit on EXISTING checkpoints -- no training.

The random 70/20/10 split (src/data/data_loader.py) is per row, so the same
geometry (diameter, height, period) can sit in train at one incident angle and
in test at another. This script reloads the saved best weights for the
proposed model and Baseline C (Datasets A and B, seeds 0-9), rebuilds each
seed's split with the shared loader (verified against split_indices.npz), and
reports test metrics separately for:
  - leaked : test rows whose geometry also appears in TRAIN
  - unseen : test rows whose geometry is not in train
  - all    : full test set (should match results/task2_baseline_results.csv)

Output: results/leakage_audit_checkpoints.csv (per model/dataset/seed/subset)
        + a mean summary printed to the console.
Read-only on checkpoints. Does not touch src/main.py. ~a few minutes on CPU.

Run from the repo root:  python scripts/audit_leakage_checkpoints.py
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.determinism import force_cpu_and_hash_determinism, seed_everything
force_cpu_and_hash_determinism()
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.data_loader import MetalensDataLoader
from src.models.base_model import BaseMetalensModel
from src.models.baseline_c_complex import BaselineCComplex
from src.evaluation.metrics import circular_phase_metrics, amplitude_metrics

INPUT_DIM = 4
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
VAL_SPLIT, TEST_SPLIT = 0.2, 0.1
SEEDS = range(10)
DATASETS = [('DatasetA.xlsx', 'A_1073'), ('DatasetB.xlsx', 'B_576')]
MODELS = {
    'proposed_model': (BaseMetalensModel, 'checkpoints_proposed_model'),
    'baseline_c_complex': (BaselineCComplex, 'checkpoints_baseline_c'),
}
GEOM = ['diameter', 'height', 'period']
OUT_CSV = REPO_ROOT / 'results' / 'leakage_audit_checkpoints.csv'


def predict(model_name, model, X):
    out = model.call(tf.convert_to_tensor(X, dtype=tf.float32))
    if model_name == 'proposed_model':
        amp, comps = out
        phase = model.convert_phase_components_to_angle(comps).numpy()
        return np.asarray(amp).flatten(), np.asarray(phase).flatten()
    real, imag = out
    amp, phase = BaselineCComplex.derive_amplitude_phase(np.asarray(real).flatten(), np.asarray(imag).flatten())
    return np.asarray(amp).flatten(), np.asarray(phase).flatten()


def metrics(tag, pt, pp, at, ap):
    if len(pt) < 3:
        return {'subset': tag, 'n': len(pt)}
    pm = circular_phase_metrics(pt, pp)
    am = amplitude_metrics(at, ap)
    return {'subset': tag, 'n': len(pt),
            'mean_angular_error_rad': pm['mean_angular_error_rad'],
            'median_angular_error_rad': pm['median_angular_error_rad'],
            'phase_r2_circular': pm['phase_r2_circular'],
            'amplitude_mse': am['amplitude_mse']}


def main():
    rows = []
    for excel, dname in DATASETS:
        df = pd.read_excel(REPO_ROOT / excel)
        X = df[GEOM + ['incident_angle']].values.astype(np.float32)
        amp_true_all = df['amplitude'].values.astype(np.float32)
        phase_true_all = df['phase'].values.astype(np.float32)
        key = df[GEOM].astype(str).agg('|'.join, axis=1).values
        for mname, (cls, ckroot) in MODELS.items():
            for seed in SEEDS:
                ckpt = REPO_ROOT / ckroot / dname / f'seed_{seed}'
                if not (ckpt / 'best_model.weights.h5').exists():
                    print(f'skip {mname} {dname} seed {seed}: no checkpoint'); continue
                seed_everything(seed)
                loader = MetalensDataLoader(excel_path=REPO_ROOT / excel, batch_size=BATCH_SIZE,
                                            val_split=VAL_SPLIT, test_split=TEST_SPLIT, seed=seed)
                loader.verify_against_saved(ckpt / 'split_indices.npz')  # raises on mismatch
                idx = loader.get_split_indices()
                train_keys = set(key[idx['train']])
                te = idx['test']
                leaked = np.array([key[i] in train_keys for i in te])

                model = cls(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
                model.model.load_weights(ckpt / 'best_model.weights.h5')
                ap, pp = predict(mname, model, X[te])
                at, pt = amp_true_all[te], phase_true_all[te]

                for tag, m in [('all', np.ones_like(leaked)), ('leaked', leaked), ('unseen', ~leaked)]:
                    r = metrics(tag, pt[m], pp[m], at[m], ap[m])
                    r.update(model=mname, dataset=dname, seed=seed)
                    rows.append(r)
                print(f'{mname} {dname} seed {seed}: {leaked.sum()}/{len(te)} leaked')

    out = pd.DataFrame(rows)
    cols = ['model', 'dataset', 'seed', 'subset', 'n', 'mean_angular_error_rad',
            'median_angular_error_rad', 'phase_r2_circular', 'amplitude_mse']
    out = out[[c for c in cols if c in out.columns]]
    OUT_CSV.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f'\nWrote {OUT_CSV}\n')
    summ = out.groupby(['model', 'dataset', 'subset']).mean(numeric_only=True).drop(columns='seed')
    pd.set_option('display.width', 200)
    print(summ.round(3))


if __name__ == '__main__':
    main()
