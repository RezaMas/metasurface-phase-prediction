"""
Task 4 -- stratified k-fold (k=5), proposed model, Dataset C (290 samples).

Replaces the single 29-sample test split for Dataset C. Locked design
(claude.md, Task 4):

  "Fix the fold assignment with one seed -- the 5 folds stay identical
  across all runs. Then train each fold 10 times using init seeds 0-9.
  That's 5 folds x 10 seeds = 50 runs. Report per-fold mean +/- std, and
  overall mean +/- std across all 50. Keeps 'seed = init' consistent with
  every other task, and separates fold variance from init variance."

So there are two independent seeds here, deliberately not conflated:
  - FOLD_SPLIT_SEED: used exactly once, up front, to build the 5 stratified
    folds (test fold + a stratified train/val split of each fold's
    remainder). The same 5 fold index dicts are then reused for every one
    of the 50 runs below -- never recomputed per seed.
  - INIT_SEEDS (0-9): passed to seed_everything() per run, exactly like
    every other task/script in this project -- controls model weight
    initialization and training stochasticity only, not the split.

Does not modify anything under src/ or main.py -- reuses MetalensTrainer,
BaseMetalensModel, MetalensLosses (unchanged) and
KFoldMetalensDataLoader / stratified_split.stratified_kfold_indices (new
files) by importing them.

Usage:
    python scripts/run_task4_kfold.py             # full sweep: 50 runs
    python scripts/run_task4_kfold.py --dry-run    # fold 0 only, seeds 0-1, 20 epochs
    python scripts/run_task4_kfold.py --summarize  # print per-fold + overall
                                                    # mean +/- std from the
                                                    # existing CSV, no training

Writes:
    results/task4_kfold_results.csv -- one row per (fold, seed); resumable,
        skips (fold, seed) combos already present.
    checkpoints_proposed_model_kfold/C_290/fold_<k>/seed_<seed>/ -- weights +
        split indices for each of the 50 runs.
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
import pandas as pd
import tensorflow as tf

enable_full_op_determinism()

from src.data.stratified_split import stratified_kfold_indices
from src.data.stratified_kfold_data_loader import KFoldMetalensDataLoader
from src.evaluation.gap_regime import gap_regime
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
DATASET_NAME = 'C_290'
EXCEL_PATH = 'DatasetC.xlsx'

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 400
INPUT_DIM = 4
PATIENCE = 100
MIN_DELTA = 1e-5
W_AMP, W_PHASE = 1.0, 1.0

N_SPLITS = 5
INIT_SEEDS = list(range(10))  # 0-9 -- model init/training stochasticity only, see module docstring

# Fixed once, up front, to build the 5 folds -- deliberately independent of
# INIT_SEEDS (see module docstring). Any fixed constant works here since the
# only requirement is that it never changes across runs; 42 is chosen only
# to avoid visually overlapping with INIT_SEEDS[0] == 0, so it's clear seed
# 0 isn't doing double duty as both an init seed and the fold-split seed.
FOLD_SPLIT_SEED = 42

# Fraction of each fold's remainder (the other 4/5 of the data) held out as
# validation. Test is fixed at 1/5 = 20% by construction (k=5). Choosing
# 0.25 of the remainder keeps validation at ~20% of the whole dataset
# (0.25 * 80% = 20%), matching the ~20% val share used everywhere else in
# this project (VAL_SPLIT=0.2 in run_proposed_model.py / Task 3) as closely
# as k=5 allows -- only the test fraction differs from the original 70/20/10
# split, because that's inherent to doing 5-fold CV at all.
VAL_SPLIT_OF_REMAINDER = 0.25

RESULTS_CSV = REPO_ROOT / 'results' / 'task4_kfold_results.csv'
CHECKPOINT_ROOT = REPO_ROOT / 'checkpoints_proposed_model_kfold'

FIELDNAMES = [
    'model', 'dataset', 'fold', 'seed', 'n_test', 'epochs_run',
    'phase_loss', 'amplitude_mse',
    'mean_angular_error_rad', 'median_angular_error_rad',
    'phase_r2_circular', 'amplitude_r2',
    'frac_amplitude_invalid', 'frac_unit_circle_invalid',
    'train_wall_clock_seconds',
]

METRIC_COLS = [
    'phase_loss', 'amplitude_mse',
    'mean_angular_error_rad', 'median_angular_error_rad',
    'phase_r2_circular', 'amplitude_r2',
    'frac_amplitude_invalid', 'frac_unit_circle_invalid',
]


def build_folds(n_splits=N_SPLITS, fold_split_seed=FOLD_SPLIT_SEED,
                 val_split_of_remainder=VAL_SPLIT_OF_REMAINDER):
    """The 5 fixed folds, computed once. Every caller (the full sweep, the
    dry run, and anyone re-deriving this later) gets byte-identical fold
    index arrays for a given (n_splits, fold_split_seed,
    val_split_of_remainder) -- deterministic, no hidden state.
    """
    df = pd.read_excel(REPO_ROOT / EXCEL_PATH)
    regime_labels = gap_regime(period=df['period'].values, diameter=df['diameter'].values)

    # Fold indices below are positional (row-order) indices into
    # DatasetC.xlsx. KFoldMetalensDataLoader.load_data() independently
    # re-reads the same file to build X/y for training -- that only lines
    # up if both reads see identical rows in identical order. Re-read here
    # and compare so a future filtering/sorting change to either read path
    # fails loud instead of silently pointing fold indices at the wrong
    # samples.
    df_reread = pd.read_excel(REPO_ROOT / EXCEL_PATH)
    assert len(df_reread) == len(df) and \
        np.array_equal(df_reread['diameter'].values, df['diameter'].values) and \
        np.array_equal(df_reread['period'].values, df['period'].values), (
        f"DatasetC.xlsx read twice for Task 4 disagrees ({len(df)} vs "
        f"{len(df_reread)} rows, or matching counts but differing "
        "diameter/period values). Fold indices are positional, so this "
        "means fold assignment would silently misalign with the rows "
        "KFoldMetalensDataLoader loads for training. Fix before trusting "
        "Task 4 results."
    )

    return stratified_kfold_indices(
        regime_labels, n_splits=n_splits, seed=fold_split_seed,
        val_split_of_remainder=val_split_of_remainder,
    )


def load_completed_runs(results_csv):
    """(fold, seed) pairs already present in the results CSV."""
    if not results_csv.exists():
        return set()
    with open(results_csv, newline='') as f:
        reader = csv.DictReader(f)
        return {(int(row['fold']), int(row['seed'])) for row in reader}


def append_result(results_csv, result):
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not results_csv.exists()
    with open(results_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def _evaluate_test_set(model, test_data):
    """Same eval loop as Task 2/3 (run_proposed_model.py,
    run_task3_stratified_split.py) -- duplicated rather than imported, to
    keep each task's script self-contained per claude.md's "one script per
    task" convention.
    """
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


def run_one_fold_seed(fold_idx, fold_indices, seed, checkpoint_root,
                       epochs=EPOCHS, patience=PATIENCE):
    """Train and evaluate the proposed model once, on one fixed fold, one
    init seed. `fold_indices` is always the precomputed dict for this fold
    from build_folds() -- never recomputed here.
    """
    seed_everything(seed)

    data_loader = KFoldMetalensDataLoader(
        excel_path=REPO_ROOT / EXCEL_PATH,
        batch_size=BATCH_SIZE,
        seed=seed,
        fold_indices=fold_indices,
    )
    data_loader.load_data()

    model = BaseMetalensModel(input_dim=INPUT_DIM, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    loss_fn = MetalensLosses(w_amp=W_AMP, w_phase=W_PHASE)

    ckpt_dir = checkpoint_root / DATASET_NAME / f'fold_{fold_idx}' / f'seed_{seed}'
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
        'model': MODEL_NAME,
        'dataset': DATASET_NAME,
        'fold': fold_idx,
        'seed': seed,
        'epochs_run': len(history['train_loss']),
        **metrics,
    }


def main(results_csv=RESULTS_CSV, checkpoint_root=CHECKPOINT_ROOT,
         folds=None, fold_ids=None, seeds=INIT_SEEDS, epochs=EPOCHS, patience=PATIENCE):
    if folds is None:
        folds = build_folds()
    if fold_ids is None:
        fold_ids = list(range(len(folds)))

    completed = load_completed_runs(results_csv)
    all_combos = [(k, s) for k in fold_ids for s in seeds]
    pending = [c for c in all_combos if c not in completed]

    print(f'{len(all_combos) - len(pending)}/{len(all_combos)} (fold, seed) runs '
          f'already in {results_csv} -- resuming, {len(pending)} remaining.', flush=True)

    if not pending:
        print('Nothing to do -- all runs already present.')
        return

    first_estimate_printed = False
    for i, (fold_idx, seed) in enumerate(pending):
        print(f'--- [{i + 1}/{len(pending)}] fold={fold_idx} seed={seed} ---', flush=True)
        start = time.monotonic()
        result = run_one_fold_seed(fold_idx, folds[fold_idx], seed, checkpoint_root,
                                    epochs=epochs, patience=patience)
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


def summarize(results_csv=RESULTS_CSV):
    """Print per-fold (mean +/- std across the 10 init seeds within that
    fold) and overall (mean +/- std across all 50 (fold, seed) runs) --
    on demand from the CSV, nothing persisted separately, matching the
    Task 2 convention (task2.md, "Results storage & scripts").
    """
    results_csv = Path(results_csv)
    if not results_csv.exists():
        print(f'No results yet at {results_csv}.')
        return

    df = pd.read_csv(results_csv)
    n_expected = N_SPLITS * len(INIT_SEEDS)
    print(f'=== Task 4: stratified {N_SPLITS}-fold, Dataset {DATASET_NAME} ===')
    print(f'{len(df)}/{n_expected} (fold, seed) runs present.\n')

    print(f'--- Per-fold (mean +/- std across seeds {INIT_SEEDS[0]}-{INIT_SEEDS[-1]}) ---')
    for fold_idx in sorted(df['fold'].unique()):
        fold_df = df[df['fold'] == fold_idx]
        n_test_vals = fold_df['n_test'].unique()
        n_test_str = str(n_test_vals[0]) if len(n_test_vals) == 1 else f'varies {sorted(n_test_vals)}'
        print(f'fold {fold_idx} (n={len(fold_df)} seeds, n_test={n_test_str}):')
        for col in METRIC_COLS:
            print(f'    {col}: {fold_df[col].mean():.4f} +/- {fold_df[col].std():.4f}')

    print(f'\n--- Overall (mean +/- std across all {len(df)} (fold, seed) runs) ---')
    for col in METRIC_COLS:
        print(f'    {col}: {df[col].mean():.4f} +/- {df[col].std():.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true',
                         help='Sanity-check on fold 0 only, seeds 0-1, 20 epochs -- not the full 50-run sweep.')
    parser.add_argument('--summarize', action='store_true',
                         help='Print per-fold and overall mean +/- std from the existing results CSV. No training.')
    args = parser.parse_args()

    if args.summarize:
        summarize()
    elif args.dry_run:
        main(
            results_csv=REPO_ROOT / 'results' / 'task4_dry_run.csv',
            checkpoint_root=REPO_ROOT / 'checkpoints_proposed_model_kfold_dry_run',
            fold_ids=[0],
            seeds=[0, 1],
            epochs=20,
            patience=10,
        )
    else:
        main()
