"""
Shared stratified-splitting index logic for Tasks 3 and 4.
------------------------------------------------------------

New module (does not modify anything under src/data/data_loader.py or any
other existing src/ file). Pure index-computation functions only -- no
TensorFlow, no Excel I/O -- so both Task 3's stratified train/val/test
loader and Task 4's stratified k-fold loader import the exact same
splitting logic instead of each re-deriving it (see claude.md, "Tasks 3 & 4
-- Shared piece -- build once").

Stratification is always by gap regime (src/evaluation/gap_regime.py's
small_gap / large_gap, boundary at SMALL_GAP_MAX_NM) -- no other boundary
value is introduced here.

All functions take `regime_labels` (an array of 'small_gap'/'large_gap'
strings, e.g. from gap_regime.gap_regime()) rather than raw gap values, so
callers compute the regime once via the shared boundary and pass labels in.
"""
import numpy as np


def stratified_train_val_test_indices(regime_labels, val_split, test_split, seed):
    """Stratified train/val/test split: each stratum (small_gap, large_gap)
    is independently permuted and sliced into test/val/train in the same
    proportions as MetalensDataLoader._prepare_datasets uses for the whole
    dataset (floor(n_stratum * split)), then the per-stratum pieces are
    concatenated and re-shuffled within each split so batches mix strata
    rather than being grouped by stratum block.

    Args:
        regime_labels: array of length n_samples, values 'small_gap'/'large_gap'
        val_split, test_split: fractions, applied per-stratum
        seed: int, drives every permutation here via a dedicated RandomState
            (independent of global numpy state, matching MetalensDataLoader's
            own seeding convention)

    Returns:
        dict with 'train', 'val', 'test' -> np.ndarray of original-position
        indices into regime_labels (and therefore into X/y).
    """
    regime_labels = np.asarray(regime_labels)
    rng = np.random.RandomState(seed)

    train_parts, val_parts, test_parts = [], [], []
    for label in sorted(np.unique(regime_labels)):
        stratum_idx = np.where(regime_labels == label)[0]
        stratum_idx = rng.permutation(stratum_idx)

        n = len(stratum_idx)
        n_test = int(n * test_split)
        n_val = int(n * val_split)

        test_parts.append(stratum_idx[:n_test])
        val_parts.append(stratum_idx[n_test:n_test + n_val])
        train_parts.append(stratum_idx[n_test + n_val:])

    return {
        'train': rng.permutation(np.concatenate(train_parts)),
        'val': rng.permutation(np.concatenate(val_parts)),
        'test': rng.permutation(np.concatenate(test_parts)),
    }


def assign_stratified_folds(regime_labels, n_splits, seed):
    """Assign every sample to one of n_splits folds (0..n_splits-1) such
    that each stratum is spread as evenly as possible across folds
    (stratified k-fold assignment).

    Returns:
        np.ndarray of length n_samples, fold id per sample.
    """
    regime_labels = np.asarray(regime_labels)
    rng = np.random.RandomState(seed)
    fold_id = np.empty(len(regime_labels), dtype=int)

    for label in sorted(np.unique(regime_labels)):
        stratum_idx = np.where(regime_labels == label)[0]
        stratum_idx = rng.permutation(stratum_idx)
        # Cyclic assignment (0, 1, ..., n_splits-1, 0, 1, ...) spreads any
        # remainder across folds as evenly as possible rather than dumping
        # it all into the last fold.
        fold_id[stratum_idx] = np.arange(len(stratum_idx)) % n_splits

    return fold_id


def stratified_kfold_indices(regime_labels, n_splits, seed, val_split_of_remainder):
    """Stratified k-fold split, each fold also carrying a stratified
    train/val split of the remainder.

    For each fold k: test = samples assigned to fold k (assign_stratified_folds);
    the remaining samples (all other folds) are stratified-split into
    train/val by val_split_of_remainder, using the same regime labels.

    Args:
        regime_labels: array of length n_samples, values 'small_gap'/'large_gap'
        n_splits: number of folds (k)
        seed: int, drives fold assignment AND the train/val split of each
            fold's remainder (a fresh RandomState per fold, seeded from
            `seed` and the fold index, so folds don't share permutation state)
        val_split_of_remainder: fraction of each fold's remainder (not of
            the whole dataset) held out as validation

    Returns:
        list of length n_splits, each a dict with 'train', 'val', 'test' ->
        np.ndarray of original-position indices.
    """
    regime_labels = np.asarray(regime_labels)
    fold_id = assign_stratified_folds(regime_labels, n_splits, seed)

    folds = []
    for k in range(n_splits):
        test_idx = np.where(fold_id == k)[0]
        remainder_idx = np.where(fold_id != k)[0]

        # Stratified train/val split of the remainder only, with its own
        # RandomState per fold (seed offset by fold index so each fold's
        # train/val shuffle is independent and reproducible).
        remainder_labels = regime_labels[remainder_idx]
        remainder_split = stratified_train_val_test_indices(
            remainder_labels,
            val_split=val_split_of_remainder,
            test_split=0.0,
            seed=seed * 1000 + k,
        )
        train_idx = remainder_idx[remainder_split['train']]
        val_idx = remainder_idx[remainder_split['val']]

        folds.append({'train': train_idx, 'val': val_idx, 'test': test_idx})

    return folds
