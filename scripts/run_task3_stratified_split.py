"""
Task 3 -- stratified vs. random split, proposed model, Datasets A and B.

Two things happen per (dataset, seed), both written as rows into the same
comparison CSV:

1. 'random_original' rows: regenerated from the existing Task 2 checkpoints
   (checkpoints_proposed_model/<dataset>/seed_<seed>/) -- NOT retrained. Per
   claude.md / scripts/README.md, those checkpoints + their split_indices.npz
   are the only remaining source for the original random-split proposed-model
   per-sample results; no CSV snapshot of that data exists. This script
   reconstructs the identical MetalensDataLoader (same seed, val_split,
   test_split as scripts/run_proposed_model.py), verifies it reproduces the
   exact split saved at training time, loads best_model.weights.h5, and
   evaluates -- no training happens for these rows.

2. 'stratified' rows: the proposed model retrained from scratch with
   StratifiedMetalensDataLoader (src/data/stratified_data_loader.py, stratified
   by gap regime, boundary in src/evaluation/gap_regime.py), same backbone,
   same training budget, seeds 0-9. New checkpoints under
   checkpoints_proposed_model_stratified/<dataset>/seed_<seed>/ -- the
   original Task 2 checkpoints are read-only here, never overwritten.

Only Datasets A_1073 and B_576 -- Dataset C is handled by Task 4's k-fold
instead (see claude.md).

Does not modify anything under src/ or main.py -- reuses MetalensTrainer,
BaseMetalensModel, MetalensLosses, MetalensDataLoader (for the random-split
regeneration) and StratifiedMetalensDataLoader (new file) by importing them.

Usage:
    python scripts/run_task3_stratified_split.py            # full sweep
    python scripts/run_task3_stratified_split.py --dry-run  # 1 seed, 1 dataset

Writes:
    results/task3_stratified_vs_random.csv -- one row per
        (split_type, dataset, seed); resumable, skips combos already present.
    checkpoints_proposed_model_stratified/<dataset>/seed_<seed>/ -- weights +
        split indices for the new stratified-split training runs.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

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
from src.data.stratified_data_loader import StratifiedMetalensDataLoader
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
INPUT_DIM = 4
PATIENCE = 100
MIN_DELTA = 1e-5
W_AMP, W_PHASE = 1.0, 1.0
VAL_SPLIT, TEST_SPLIT = 0.2, 0.1
SEEDS = list(range(10))

# Task 3 covers Datasets A and B only -- see module docstring.
DATASETS = [
    ('DatasetA.xlsx', 'A_1073'),
    ('DatasetB.xlsx', 'B_576'),
]

RESULTS_CSV = REPO_ROOT / 'results' / 'task3_stratified_vs_random.csv'
RANDOM_CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_proposed_model'          # Task 2, read-only here
STRATIFIED_CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_proposed_model_stratified'  # new, this script writes here

FIELDNAMES = [
    'split_type', 'model', 'dataset', 'seed', 'n_test', 'epochs_run',
    'phase_loss', 'amplitude_mse',
    'mean_angular_error_rad', 'median_angular_error_rad',
    'phase_r2_circular', 'amplitude_r2',
    'frac_amplitude_invalid', 'frac_unit_circle_invalid',
    'train_wall_clock_seconds',
]


def load_completed_runs(results_csv):
    """(split_type, dataset, seed) triples already present in the results CSV."""
    if not results_csv.exists():
        return set()
    with open(results_csv, newline='') as f:
        reader = csv.DictReader(f)
        return {(row['split_type'], row['dataset'], int(row['seed'])) for row in reader}


def append_result(results_csv, result):
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not results_csv.exists()
    with open(results_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def _evaluate_test_set(model, test_data):
    """Shared eval loop for the proposed model's architecture (amplitude +
    sin/cos phase components) -- identical to run_proposed_model.py's
    run_one(), lifted out here since both split types need it."""
    all_phase_true, all_phase_pred_angles = [], []
    all_amp_true, all_amp_pred = [], []
    all_sin_pred, all_cos_pred = [], []
    for inputs, targets, metadata in test_data:
        predictions = model.call(inputs)
        amp_pred, phase_components_pred = predictions
        phase_pred_angles = model.convert_phase_components_to_angle(phase_components_pred).numpy()
        all_phase_pred_angles.append(phase_pred_angles)
        all_phase_true.append(tf.cast(targets[:, 1], tf.float32).numpy())
        all_amp_pred.append(amp_pred.numpy().flatten())
        all_amp_true.append(tf.cast(targets[:, 0], tf.float32).numpy())
        all_sin_pred.append(phase_components_pred[:, 0].numpy())
        all_cos_pred.append(phase_components_pred[:, 1].numpy())

    phase_true = np.concatenate(all_phase_true)
    phase_pred = np.concatenate(all_phase_pred_angles)
    amp_true = np.concatenate(all_amp_true)
    amp_pred = np.concatenate(all_amp_pred)
    sin_pred = np.concatenate(all_sin_pred)
    cos_pred = np.concatenate(all_cos_pred)

    phase_metrics = circular_phase_metrics(phase_true, phase_pred)
    amp_metrics = amplitude_metrics(amp_true, amp_pred)
    frac_amp_invalid = amplitude_violation_fraction(amp_pred)
    frac_unit_circle_invalid = unit_circle_violation_fraction(sin_pred, cos_pred)

    return {
        'n_test': len(phase_true),
        'phase_loss': phase_metrics['phase_loss'],
        'amplitude_mse': amp_metrics['amplitude_mse'],
        'mean_angular_error_rad': phase_metrics['mean_angular_error_rad'],
        'median_angular_error_rad': phase_metrics['median_angular_error_rad'],
        'phase_r2_circular': phase_metrics['phase_r2_circular'],
        'amplitude_r2': amp_metrics['amplitude_r2'],
        'frac_amplitude_invalid': frac_amp_invalid,
        'frac_unit_circle_invalid': frac_unit_circle_invalid,
    }


def regenerate_random_split_result(excel_path, dataset_name, seed, checkpoint_root):
    """Regenerate the original Task 2 random-split proposed-model result
    from its checkpoint -- no training. Raises if the checkpoint's saved
    split no longer matches what MetalensDataLoader recomputes for this
    (excel_path, seed), which would mean the checkpoint predates the data
    or split logic in its current form.
    """
    ckpt_dir = checkpoint_root / dataset_name / f'seed_{seed}'
    if not (ckpt_dir / 'best_model.weights.h5').exists():
        raise FileNotFoundError(
            f"No Task 2 checkpoint at {ckpt_dir} -- run_proposed_model.py must "
            "have been run for this (dataset, seed) before Task 3 can regenerate "
            "its random-split reference result."
        )

    data_loader = MetalensDataLoader(
        excel_path=REPO_ROOT / excel_path,
        batch_size=BATCH_SIZE,
        val_split=VAL_SPLIT,
        test_split=TEST_SPLIT,
        seed=seed,
    )
    data_loader.load_data()
    data_loader.verify_against_saved(ckpt_dir / 'split_indices.npz')
    _, _, test_data = data_loader.load_data()

    model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    metrics = _evaluate_test_set(model, test_data)
    return {
        'split_type': 'random_original',
        'model': MODEL_NAME,
        'dataset': dataset_name,
        'seed': seed,
        'epochs_run': '',            # not retrained -- no history for this row
        'train_wall_clock_seconds': '',
        **metrics,
    }


def run_stratified(excel_path, dataset_name, seed, checkpoint_root, epochs=EPOCHS, patience=PATIENCE):
    """Train and evaluate the proposed model once with a stratified split."""
    seed_everything(seed)

    data_loader = StratifiedMetalensDataLoader(
        excel_path=REPO_ROOT / excel_path,
        batch_size=BATCH_SIZE,
        val_split=VAL_SPLIT,
        test_split=TEST_SPLIT,
        seed=seed,
    )
    data_loader.load_data()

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

    data_loader.verify_against_saved(ckpt_dir / 'split_indices.npz')
    _, _, test_data = data_loader.load_data()

    best_model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    best_model.model.load_weights(ckpt_dir / 'best_model.weights.h5')

    metrics = _evaluate_test_set(best_model, test_data)
    return {
        'split_type': 'stratified',
        'model': MODEL_NAME,
        'dataset': dataset_name,
        'seed': seed,
        'epochs_run': len(history['train_loss']),
        **metrics,
    }


def main(results_csv=RESULTS_CSV, random_checkpoint_root=RANDOM_CHECKPOINT_ROOT,
         stratified_checkpoint_root=STRATIFIED_CHECKPOINT_ROOT,
         datasets=DATASETS, seeds=SEEDS, epochs=EPOCHS, patience=PATIENCE):
    completed = load_completed_runs(results_csv)

    all_combos = []
    for excel_path, dataset_name in datasets:
        for seed in seeds:
            all_combos.append(('random_original', excel_path, dataset_name, seed))
            all_combos.append(('stratified', excel_path, dataset_name, seed))

    pending = [c for c in all_combos if (c[0], c[2], c[3]) not in completed]

    print(f'{len(all_combos) - len(pending)}/{len(all_combos)} (split_type, dataset, seed) runs '
          f'already in {results_csv} -- resuming, {len(pending)} remaining.', flush=True)

    if not pending:
        print('Nothing to do -- all runs already present.')
        return

    first_estimate_printed = False
    for i, (split_type, excel_path, dataset_name, seed) in enumerate(pending):
        print(f'--- [{i + 1}/{len(pending)}] {split_type} {dataset_name} seed={seed} ---', flush=True)
        start = time.monotonic()

        if split_type == 'random_original':
            result = regenerate_random_split_result(excel_path, dataset_name, seed, random_checkpoint_root)
        else:
            result = run_stratified(excel_path, dataset_name, seed, stratified_checkpoint_root,
                                     epochs=epochs, patience=patience)

        elapsed = time.monotonic() - start
        if split_type == 'stratified':
            result['train_wall_clock_seconds'] = round(elapsed, 1)
        append_result(results_csv, result)
        print(f'--- done in {elapsed:.1f}s: {result} ---', flush=True)

        if not first_estimate_printed and split_type == 'stratified':
            # Only 'stratified' rows involve training -- use one of those to
            # estimate the training-dominated remainder of the sweep.
            remaining_stratified = sum(1 for c in pending[i + 1:] if c[0] == 'stratified')
            remaining_random = len(pending) - (i + 1) - remaining_stratified
            est_seconds = elapsed * remaining_stratified + 2.0 * remaining_random
            print(
                f'\nFirst stratified run took {elapsed / 60:.1f} min. '
                f'{remaining_stratified} stratified + {remaining_random} random-regeneration '
                f'runs remaining -> estimated {est_seconds / 3600:.2f} h ({est_seconds / 60:.0f} min) '
                f'left for the rest of this sweep (early stopping means later runs '
                f'may take more or less time than this one).\n',
                flush=True,
            )
            first_estimate_printed = True

    print('All pending runs complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true',
                         help='Sanity-check on 1 dataset x 1 seed only, not the full sweep.')
    args = parser.parse_args()

    if args.dry_run:
        main(
            results_csv=REPO_ROOT / 'results' / 'task3_dry_run.csv',
            datasets=[DATASETS[0]],
            seeds=[0],
            epochs=20,
            patience=10,
        )
    else:
        main()
