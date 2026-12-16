"""
Task 2 -- Baseline C: complex-valued (real/imag) regression.

Feeds: baseline comparison table/figure for Task 2 (see task2.md,
scripts/README.md once created). Adapts An et al.'s real/imaginary-part
prediction approach -- the established approach in the nanophotonics
literature -- onto the shared 256 -> 128 -> 64 backbone: a single 2-unit
linear output head predicts (real, imag) directly, with amplitude and phase
*derived* afterward (amplitude = sqrt(real^2 + imag^2), unconstrained;
phase = atan2(imag, real)). No unit-circle normalization, no NTN layer, no
two-separate-networks design -- see task2.md "Baseline C / An et al." for
why those are deliberately not reproduced here.

Same backbone (256 -> 128 -> 64, ReLU, dropout 0.1), same optimizer/
scheduler/training budget, same seeds 0-9, same three datasets, and the
same shared seeded MetalensDataLoader as the proposed model
(scripts/run_proposed_model.py) and Baselines A/B (scripts/run_baseline_a.py,
scripts/run_baseline_b.py) -- only the output head and loss vary. Loss
weights: w_real = w_imag = 1.0, equal-weighted 1:1 (task2.md, "Baseline C /
An et al." -- "Loss: equal-weighted (1:1) MSE on real and imag").

This script does not import from or modify anything under `old scripts/`
or the existing src/ files (base_model.py, basic_losses.py, trainer.py,
data_loader.py, metrics.py included) -- it only imports them, plus the new
Baseline-C-specific model/loss classes.

Usage:
    python scripts/run_baseline_c.py

Runs all 3 datasets x seeds 0-9 (30 runs) end to end, no arguments needed.
Resumable: any (model, dataset, seed) triple already present in the shared
per-run results CSV is skipped, so an interrupted run can just be
restarted.

Writes:
    results/task2_baseline_results.csv -- one row per model x dataset x
        seed, shared across the proposed model and Baselines A/B/C, so the
        final comparison table can be built from one file.
    checkpoints_baseline_c/<dataset>/seed_<seed>/ -- weights + split indices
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
from src.models.baseline_c_complex import BaselineCComplex
from src.losses.baseline_c_complex_loss import BaselineCComplexLoss
from src.training.trainer import MetalensTrainer
from src.evaluation.metrics import (
    circular_phase_metrics,
    amplitude_metrics,
    amplitude_violation_fraction,
)


MODEL_NAME = 'baseline_c_complex'

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 400
INPUT_DIM = 4  # diameter, height, period, incident_angle
PATIENCE = 100
MIN_DELTA = 1e-5
W_REAL, W_IMAG = 1.0, 1.0  # Task 2 decision (task2.md): equal 1:1 weighting on real/imag
VAL_SPLIT, TEST_SPLIT = 0.2, 0.1
SEEDS = list(range(10))  # 0-9, per task2.md

DATASETS = [
    ('DatasetA.xlsx', 'A_1073'),
    ('DatasetB.xlsx', 'B_576'),
    #('DatasetC.xlsx', 'C_290'),
]

RESULTS_CSV = REPO_ROOT / 'results' / 'task2_baseline_results.csv'
CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_baseline_c'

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
    """Train and evaluate Baseline C once, on one dataset, one seed.

    Uses MetalensDataLoader (the shared seeded loader) directly -- the
    split is a deterministic function of (seed, excel_path, n_samples),
    computed once and cached; this function never builds its own split.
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

    model = BaselineCComplex(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    loss_fn = BaselineCComplexLoss(w_real=W_REAL, w_imag=W_IMAG)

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

    best_model = BaselineCComplex(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    best_model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    all_phase_true, all_real_pred, all_imag_pred = [], [], []
    all_amp_true = []
    for inputs, targets, metadata in test_data:
        predictions = best_model.call(inputs)
        real_pred, imag_pred = predictions
        all_real_pred.append(tf.reshape(real_pred, [-1]).numpy())
        all_imag_pred.append(tf.reshape(imag_pred, [-1]).numpy())
        all_phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        all_amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())

    phase_true = np.concatenate(all_phase_true)
    amp_true = np.concatenate(all_amp_true)
    real_pred = np.concatenate(all_real_pred)
    imag_pred = np.concatenate(all_imag_pred)

    # Amplitude and phase are derived here, not predicted directly --
    # amplitude is deliberately unconstrained (can exceed 1) and phase uses
    # atan2 for the correct quadrant (task2.md, "How Baseline C will be
    # implemented").
    amp_pred, phase_pred = BaselineCComplex.derive_amplitude_phase(real_pred, imag_pred)

    # Shared metrics -- identical formulas across proposed model / A / B / C
    # (src/evaluation/metrics.py), so the comparison table is apples-to-apples
    # regardless of what each model was trained to minimize.
    phase_metrics = circular_phase_metrics(phase_true, phase_pred)
    amp_metrics = amplitude_metrics(amp_true, amp_pred)
    # Baseline C is the only model whose amplitude output is unconstrained --
    # this is where a nonzero fraction is an actual measured result, not a
    # 0.0-by-construction artifact of a sigmoid branch (task2.md).
    frac_amp_invalid = amplitude_violation_fraction(amp_pred)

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
        'frac_amplitude_invalid': frac_amp_invalid,
        # No sin/cos pair in this baseline's output -- N/A, not a fabricated analog.
        'frac_unit_circle_invalid': 'N/A',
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
        print(f'--- [{i + 1}/{len(pending)}] {MODEL_NAME} {dataset_name} seed={seed} ---', flush=True)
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
