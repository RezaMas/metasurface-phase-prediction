"""
Stratified k-fold data loader for Task 4.
--------------------------------------------

New file. Subclasses MetalensDataLoader (src/data/data_loader.py) rather
than modifying it. Unlike StratifiedMetalensDataLoader (Task 3), which
recomputes its own stratified split from (seed, excel_path), this loader is
handed a precomputed fold's index dict directly -- the fold assignment and
each fold's train/val split of its remainder must be IDENTICAL across all
10 init seeds trained on that fold. This is a locked decision (claude.md,
Task 4): "Fix the fold assignment with one seed -- the 5 folds stay
identical across all runs. Then train each fold 10 times using init seeds
0-9 ... Keeps 'seed = init' consistent with every other task, and separates
fold variance from init variance." Computing the fold indices once (via
src/data/stratified_split.stratified_kfold_indices) and passing the same
dict into 10 separate loader instances -- one per init seed -- guarantees
that; nothing in this class re-derives or reshuffles the split.

The `seed` constructor argument here is NOT used to compute the split
(unlike the parent class) -- it exists only because
MetalensDataLoader.__init__ requires an explicit seed, and inherited
methods (save_split_indices, verify_against_saved) record/check it. Pass
the init seed for that bookkeeping; it has no effect on which samples land
in train/val/test.
"""
import tensorflow as tf

from src.data.data_loader import MetalensDataLoader


class KFoldMetalensDataLoader(MetalensDataLoader):
    """MetalensDataLoader variant that uses a precomputed, externally-fixed
    train/val/test index split instead of computing its own."""

    def __init__(self, excel_path, batch_size, seed, fold_indices):
        train_idx, val_idx, test_idx = (
            fold_indices['train'], fold_indices['val'], fold_indices['test']
        )
        n_total = len(train_idx) + len(val_idx) + len(test_idx)
        # Informational only (see class docstring) -- these are not used to
        # compute the split, they just let the inherited
        # verify_against_saved() do its float() comparisons without error
        # and give save_split_indices() an accurate record of what was used.
        val_split = len(val_idx) / n_total
        test_split = len(test_idx) / n_total
        super().__init__(
            excel_path=excel_path, batch_size=batch_size,
            val_split=val_split, test_split=test_split, seed=seed,
        )
        self.fold_indices = fold_indices

    def _prepare_datasets(self, X, y):
        train_idx = self.fold_indices['train']
        val_idx = self.fold_indices['val']
        test_idx = self.fold_indices['test']

        self._split_indices = {'train': train_idx, 'val': val_idx, 'test': test_idx}

        train_dataset = tf.data.Dataset.from_tensor_slices((
            X[train_idx], y[train_idx],
            {'period': X[train_idx, 2], 'diameter': X[train_idx, 0]}
        )).batch(self.batch_size)

        val_dataset = tf.data.Dataset.from_tensor_slices((
            X[val_idx], y[val_idx],
            {'period': X[val_idx, 2], 'diameter': X[val_idx, 0]}
        )).batch(self.batch_size)

        test_dataset = tf.data.Dataset.from_tensor_slices((
            X[test_idx], y[test_idx],
            {'period': X[test_idx, 2], 'diameter': X[test_idx, 0]}
        )).batch(self.batch_size)

        return train_dataset, val_dataset, test_dataset
