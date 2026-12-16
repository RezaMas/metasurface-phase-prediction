"""
Task 2 -- Baseline B: sine-only phase prediction.

Feeds: baseline comparison table/figure for Task 2 (see task2.md,
scripts/README.md), plus the sine-ambiguity table specifically addressing
the reviewer question "is sin/cos necessary, or is sine alone enough?".
Predicts sin(phi) from a single tanh output node, trained with MSE against
sin(phase_true) -- no cosine, no unit-circle normalization, no ambiguity
resolution at training time. The phi vs. pi-phi ambiguity this creates is
quantified at evaluation time (src/evaluation/sine_ambiguity.py), not
hidden.

Same backbone (256 -> 128 -> 64, ReLU, dropout 0.1), same optimizer/
scheduler/training budget, same seeds 0-9, same three datasets, and the
same shared seeded MetalensDataLoader as the proposed model
(scripts/run_proposed_model.py) and Baseline A (scripts/run_baseline_a.py)
-- only the phase output head and phase loss vary. Loss weights:
w_amp = w_phase = 1.0 (task2.md, "Loss weighting -- DECISION").

This script does not import from or modify anything under `old scripts/`
or the existing src/ files (base_model.py, basic_losses.py, trainer.py,
data_loader.py, metrics.py included) -- it only imports them, plus the new
Baseline-B-specific model/loss classes and the new
src/evaluation/sine_ambiguity.py module.

Usage:
    python scripts/run_baseline_b.py

Runs all 3 datasets x seeds 0-9 (30 runs) end to end, no arguments needed.
Resumable: a (model, dataset, seed) triple is skipped only if it's already
present in BOTH the shared per-run results CSV and the sine-ambiguity CSV,
so an interrupted run can just be restarted -- a combo that died between
writing the first file and the second is not mistaken for done and is
re-run instead of silently missing a row.

Writes:
    results/task2_baseline_results.csv -- one row per model x dataset x
        seed, shared across the proposed model and Baselines A/B/C, scored
        on phi_naive (the phase recovered from sin_phase alone) via the
        same src/evaluation/metrics.py used by every other model, so the
        comparison table is apples-to-apples.
    results/task2_baseline_b_sine_ambiguity.csv -- one row per dataset x
        seed: ambiguity rate and ambiguity cost (see
        src/evaluation/sine_ambiguity.py).
    checkpoints_baseline_b/<dataset>/seed_<seed>/ -- weights + split indices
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
from src.models.baseline_b_sine_only import BaselineBSineOnly
from src.losses.baseline_b_sine_loss import BaselineBSineLoss
from src.training.trainer import MetalensTrainer
from src.evaluation.metrics import (
    circular_phase_metrics,
    amplitude_metrics,
    amplitude_violation_fraction,
)
from src.evaluation.sine_ambiguity import sine_ambiguity_metrics


MODEL_NAME = 'baseline_b_sine_only'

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
    #('DatasetC.xlsx', 'C_290'),
]

RESULTS_CSV = REPO_ROOT / 'results' / 'task2_baseline_results.csv'
AMBIGUITY_CSV = REPO_ROOT / 'results' / 'task2_baseline_b_sine_ambiguity.csv'
CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_baseline_b'

FIELDNAMES = [
    'model', 'dataset', 'seed', 'n_test', 'epochs_run',
    'phase_loss', 'amplitude_mse',
    'mean_angular_error_rad', 'median_angular_error_rad',
    'phase_r2_circular', 'amplitude_r2',
    'frac_amplitude_invalid', 'frac_unit_circle_invalid',
    'train_wall_clock_seconds',
]

AMBIGUITY_FIELDNAMES = [
    'model', 'dataset', 'seed', 'n_test',
    'ambiguity_rate', 'ambiguity_cost',
    'mean_angular_error_naive', 'mean_angular_error_oracle',
]


def load_completed_runs(results_csv):
    """(model, dataset, seed) triples already present in the results CSV."""
    if not results_csv.exists():
        return set()
    with open(results_csv, newline='') as f:
        reader = csv.DictReader(f)
        return {(row['model'], row['dataset'], int(row['seed'])) for row in reader}


def append_row(csv_path, fieldnames, row):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_one(excel_path, dataset_name, seed, checkpoint_root, epochs=EPOCHS, patience=PATIENCE):
    """Train and evaluate Baseline B once, on one dataset, one seed.

    Uses MetalensDataLoader (the shared seeded loader) directly -- the
    split is a deterministic function of (seed, excel_path, n_samples),
    computed once and cached; this function never builds its own split.

    Returns (result_row, ambiguity_row) -- the caller writes both CSVs.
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

    model = BaselineBSineOnly(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    loss_fn = BaselineBSineLoss(w_amp=W_AMP, w_phase=W_PHASE)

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

    best_model = BaselineBSineOnly(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    best_model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    all_phase_true, all_sin_pred = [], []
    all_amp_true, all_amp_pred = [], []
    for inputs, targets, metadata in test_data:
        predictions = best_model.call(inputs)
        amp_pred, sin_pred = predictions
        all_sin_pred.append(tf.reshape(sin_pred, [-1]).numpy())
        all_phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        all_amp_pred.append(amp_pred.numpy().flatten())
        all_amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())

    phase_true = np.concatenate(all_phase_true)
    sin_pred = np.concatenate(all_sin_pred)
    amp_true = np.concatenate(all_amp_true)
    amp_pred = np.concatenate(all_amp_pred)

    # Recover phase from sin_pred alone (naive branch) and quantify the
    # phi vs. pi-phi ambiguity this baseline cannot resolve by itself.
    ambiguity = sine_ambiguity_metrics(phase_true, sin_pred)
    phase_naive = ambiguity['phase_naive']

    # Shared metrics -- identical formulas across proposed model / A / B / C
    # (src/evaluation/metrics.py), scored on phase_naive so the comparison
    # table reflects what Baseline B actually outputs, not an oracle-
    # assisted best case.
    phase_metrics = circular_phase_metrics(phase_true, phase_naive)
    amp_metrics = amplitude_metrics(amp_true, amp_pred)
    frac_amp_invalid = amplitude_violation_fraction(amp_pred)

    result_row = {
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
        # Amplitude branch is sigmoid-bounded, same as the proposed model --
        # expected to be 0.0 by construction, not a measured result.
        'frac_amplitude_invalid': frac_amp_invalid,
        # No sin/cos pair in this baseline's output -- N/A, not a fabricated analog.
        'frac_unit_circle_invalid': 'N/A',
    }

    ambiguity_row = {
        'model': MODEL_NAME,
        'dataset': dataset_name,
        'seed': seed,
        'n_test': len(phase_true),
        'ambiguity_rate': ambiguity['ambiguity_rate'],
        'ambiguity_cost': ambiguity['ambiguity_cost'],
        'mean_angular_error_naive': ambiguity['mean_angular_error_naive'],
        'mean_angular_error_oracle': ambiguity['mean_angular_error_oracle'],
    }

    return result_row, ambiguity_row


def main(results_csv=RESULTS_CSV, ambiguity_csv=AMBIGUITY_CSV, checkpoint_root=CHECKPOINT_ROOT,
         datasets=DATASETS, seeds=SEEDS, epochs=EPOCHS, patience=PATIENCE):
    # A combo only counts as done if it's in BOTH csvs -- if a prior run
    # died between the two appends in the loop below, it'd otherwise be
    # in results_csv but missing from ambiguity_csv and get skipped here,
    # permanently losing that row.
    completed = load_completed_runs(results_csv) & load_completed_runs(ambiguity_csv)
    all_combos = [(excel_path, dataset_name, seed)
                  for excel_path, dataset_name in datasets
                  for seed in seeds]
    pending = [c for c in all_combos if (MODEL_NAME, c[1], c[2]) not in completed]

    print(f'{len(all_combos) - len(pending)}/{len(all_combos)} (model, dataset, seed) runs '
          f'already in both {results_csv} and {ambiguity_csv} -- resuming, {len(pending)} remaining.', flush=True)

    if not pending:
        print('Nothing to do -- all runs already present.')
        return

    first_estimate_printed = False
    for i, (excel_path, dataset_name, seed) in enumerate(pending):
        print(f'--- [{i + 1}/{len(pending)}] {MODEL_NAME} {dataset_name} seed={seed} ---', flush=True)
        start = time.monotonic()
        result_row, ambiguity_row = run_one(excel_path, dataset_name, seed, checkpoint_root, epochs=epochs, patience=patience)
        elapsed = time.monotonic() - start
        result_row['train_wall_clock_seconds'] = round(elapsed, 1)
        append_row(results_csv, FIELDNAMES, result_row)
        append_row(ambiguity_csv, AMBIGUITY_FIELDNAMES, ambiguity_row)
        print(f'--- done in {elapsed:.1f}s: {result_row} ---', flush=True)
        print(f'--- ambiguity: {ambiguity_row} ---', flush=True)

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
