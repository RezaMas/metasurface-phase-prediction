"""
Task 2 gate: re-confirm the proposed model over seeds 0-9 on Datasets A, B,
and C, using the current src/ pipeline with equal loss weighting
(w_amp = w_phase = 1.0 -- see task2.md, "Loss weighting -- DECISION").

This satisfies task2.md's "Gate before building": all four Task 2 models
share the same backbone, so the backbone/pipeline must be reconfirmed
correct before any baseline code is built on top of it.

Only src/ and main.py are treated as the source of truth here -- this
script does not import from or rely on anything under `old scripts/`
(BatchNorm-era / pre-split-fix / pre-4-input code and checkpoints).

Usage:
    python scripts/run_proposed_model.py

Runs all 3 datasets x seeds 0-9 (30 runs) end to end, no arguments and no
manual editing needed. Resumable: any (model, dataset, seed) triple already
present in the results CSV is skipped, so an interrupted run can just be
restarted.

All metrics (including phase_loss) are computed via src/evaluation/metrics.py
-- the same shared module Baseline A uses -- rather than an inline per-batch
aggregation, so every column is directly comparable across models per
task2.md's "Metrics" section ("Computed identically for all four"). Results
are written into the same shared CSV/schema as the baselines so all models
land in one comparable table (task2.md, "Output Wanted" #1).

Writes:
    results/task2_baseline_results.csv -- one row per model x dataset x seed,
        shared with Baselines A/B/C
    checkpoints_proposed_model/<dataset>/seed_<seed>/ -- weights + split indices
"""
import csv
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # so `import src...` works regardless of cwd

# Must run before numpy/tensorflow are imported -- see src/utils/determinism.py
from src.utils.determinism import (
    force_cpu_and_hash_determinism,
    enable_full_op_determinism,
    seed_everything,
)
force_cpu_and_hash_determinism()

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import tensorflow as tf

enable_full_op_determinism()

from src.data.data_loader import MetalensDataLoader
from src.models.base_model import BaseMetalensModel
from src.losses.basic_losses import MetalensLosses
from src.training.trainer import MetalensTrainer
from src.evaluation.metrics import (
    circular_phase_metrics,
    amplitude_metrics,
    amplitude_violation_fraction,
    unit_circle_violation_fraction,
)


MODEL_NAME = 'proposed_model'

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 400
INPUT_DIM = 4  # diameter, height, period, incident_angle
PATIENCE = 100
MIN_DELTA = 1e-5
W_AMP, W_PHASE = 1.0, 1.0  # Task 2 decision (task2.md): equal weighting, no special case
VAL_SPLIT, TEST_SPLIT = 0.2, 0.1
SEEDS = list(range(10))  # 0-9, per task2.md

DATASETS = [
    ('DatasetA.xlsx', 'A_1073'),
    ('DatasetB.xlsx', 'B_576'),
    ('DatasetC.xlsx', 'C_290'),
]

RESULTS_CSV = REPO_ROOT / 'results' / 'task2_baseline_results.csv'
CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_proposed_model'

FIELDNAMES = [
    'model', 'dataset', 'seed', 'n_test', 'epochs_run',
    'phase_loss', 'amplitude_mse',
    'mean_angular_error_rad', 'median_angular_error_rad',
    'phase_r2_circular', 'amplitude_r2',
    'frac_amplitude_invalid', 'frac_unit_circle_invalid',
    'train_wall_clock_seconds',
]


def load_completed_runs(results_csv):
    """(model, dataset, seed) triples already present in the results CSV."""
    if not results_csv.exists():
        return set()
    with open(results_csv, newline='') as f:
        reader = csv.DictReader(f)
        return {(row['model'], row['dataset'], int(row['seed'])) for row in reader}


def append_result(results_csv, result):
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not results_csv.exists()
    with open(results_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def run_one(excel_path, dataset_name, seed, checkpoint_root, epochs=EPOCHS, patience=PATIENCE):
    """Train and evaluate the proposed model once, on one dataset, one seed.

    Uses MetalensDataLoader (the shared seeded loader) directly -- the split
    is a deterministic function of (seed, excel_path, n_samples), computed
    once and cached; this function never builds its own split.
    """
    seed_everything(seed)

    data_loader = MetalensDataLoader(
        excel_path=REPO_ROOT / excel_path,
        batch_size=BATCH_SIZE,
        val_split=VAL_SPLIT,
        test_split=TEST_SPLIT,
        seed=seed,
    )
    data_loader.load_data()  # computes and caches the split

    model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    loss_fn = MetalensLosses(w_amp=W_AMP, w_phase=W_PHASE)

    ckpt_dir = checkpoint_root / dataset_name / f'seed_{seed}'
    trainer = MetalensTrainer(
        model=model,
        loss_fn=loss_fn,
        data_loader=data_loader,
        epochs=epochs,
        patience=patience,
        min_delta=MIN_DELTA,
        checkpoint_dir=ckpt_dir,
    )
    history = trainer.train()

    # Confirm the split we're about to evaluate on is exactly the one
    # training used (raises loudly on any mismatch).
    data_loader.verify_against_saved(ckpt_dir / 'split_indices.npz')

    _, _, test_data = data_loader.load_data()

    best_model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    best_model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    all_phase_true, all_phase_pred_angles = [], []
    all_amp_true, all_amp_pred = [], []
    all_sin_pred, all_cos_pred = [], []
    for inputs, targets, metadata in test_data:
        predictions = best_model.call(inputs)
        amp_pred, phase_components_pred = predictions
        phase_pred_angles = best_model.convert_phase_components_to_angle(phase_components_pred).numpy()
        all_phase_pred_angles.append(phase_pred_angles)
        all_phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        all_amp_pred.append(amp_pred.numpy().flatten())
        all_amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())
        # Raw (already unit-circle-normalized by the model's Euclidean
        # normalization layer) sin/cos components -- needed for the
        # unit-circle violation check, which only applies to this model.
        all_sin_pred.append(phase_components_pred[:, 0].numpy())
        all_cos_pred.append(phase_components_pred[:, 1].numpy())

    phase_true = np.concatenate(all_phase_true)
    phase_pred = np.concatenate(all_phase_pred_angles)
    amp_true = np.concatenate(all_amp_true)
    amp_pred = np.concatenate(all_amp_pred)
    sin_pred = np.concatenate(all_sin_pred)
    cos_pred = np.concatenate(all_cos_pred)

    # Shared metrics -- identical formulas across proposed model / A / B / C
    # (src/evaluation/metrics.py), so the comparison table is apples-to-apples
    # regardless of what each model was trained to minimize. This replaces
    # the previous inline per-batch phase_loss aggregation, which averaged
    # per-batch means rather than computing one global mean over the test
    # set -- diverging from Baseline A's metrics.py-based computation
    # whenever the final test batch was a different size from the rest.
    phase_metrics = circular_phase_metrics(phase_true, phase_pred)
    amp_metrics = amplitude_metrics(amp_true, amp_pred)
    frac_amp_invalid = amplitude_violation_fraction(amp_pred)
    frac_unit_circle_invalid = unit_circle_violation_fraction(sin_pred, cos_pred)

    return {
        'model': MODEL_NAME,
        'dataset': dataset_name,
        'seed': seed,
        'n_test': len(phase_true),
        'epochs_run': len(history['train_loss']),
        'phase_loss': phase_metrics['phase_loss'],
        'amplitude_mse': amp_metrics['amplitude_mse'],
        'mean_angular_error_rad': phase_metrics['mean_angular_error_rad'],
        'median_angular_error_rad': phase_metrics['median_angular_error_rad'],
        'phase_r2_circular': phase_metrics['phase_r2_circular'],
        'amplitude_r2': amp_metrics['amplitude_r2'],
        # Amplitude branch is sigmoid-bounded -- 0.0 by construction, not a
        # measured result (task2.md, "Metrics").
        'frac_amplitude_invalid': frac_amp_invalid,
        'frac_unit_circle_invalid': frac_unit_circle_invalid,
    }


def main(results_csv=RESULTS_CSV, checkpoint_root=CHECKPOINT_ROOT,
         datasets=DATASETS, seeds=SEEDS, epochs=EPOCHS, patience=PATIENCE):
    completed = load_completed_runs(results_csv)
    all_combos = [(excel_path, dataset_name, seed)
                  for excel_path, dataset_name in datasets
                  for seed in seeds]
    pending = [c for c in all_combos if (MODEL_NAME, c[1], c[2]) not in completed]

    print(f'{len(all_combos) - len(pending)}/{len(all_combos)} (model, dataset, seed) runs '
          f'already in {results_csv} -- resuming, {len(pending)} remaining.', flush=True)

    if not pending:
        print('Nothing to do -- all runs already present.')
        return

    first_estimate_printed = False
    for i, (excel_path, dataset_name, seed) in enumerate(pending):
        print(f'--- [{i + 1}/{len(pending)}] {dataset_name} seed={seed} ---', flush=True)
        start = time.monotonic()
        result = run_one(excel_path, dataset_name, seed, checkpoint_root, epochs=epochs, patience=patience)
        elapsed = time.monotonic() - start
        result['train_wall_clock_seconds'] = round(elapsed, 1)
        append_result(results_csv, result)
        print(f'--- done in {elapsed:.1f}s: {result} ---', flush=True)

        if not first_estimate_printed:
            remaining = len(pending) - (i + 1)
            est_seconds = elapsed * remaining
            print(
                f'\nFirst run took {elapsed / 60:.1f} min. {remaining} runs remaining '
                f'-> estimated {est_seconds / 3600:.2f} h ({est_seconds / 60:.0f} min) '
                f'left for the rest of this sweep (early stopping means later runs '
                f'may take more or less time than this one).\n',
                flush=True,
            )
            first_estimate_printed = True

    print('All pending runs complete.')


if __name__ == '__main__':
    main()
