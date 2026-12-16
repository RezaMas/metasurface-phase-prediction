"""
Stratified-split data loader for Task 3.
------------------------------------------

New file. Subclasses MetalensDataLoader (src/data/data_loader.py) rather
than modifying it, per claude.md's ground rule: "Do NOT modify existing
files under src/ or main.py." Every method is inherited unchanged --
load_data() caching, get_split_indices(), save_split_indices(),
verify_against_saved() -- except _prepare_datasets(), which is overridden
to replace the parent's plain rng.permutation() split with a stratified
split by gap regime (src/evaluation/gap_regime.py, src/data/stratified_split.py).

This is exactly the interface MetalensTrainer expects (load_data() ->
(train_dataset, val_dataset, test_dataset)), so it drops into
MetalensTrainer/run scripts unchanged -- only the loader class differs
from the Task 2 proposed-model sweep.
"""
import numpy as np
import tensorflow as tf

from src.data.data_loader import MetalensDataLoader
from src.evaluation.gap_regime import gap_regime
from src.data.stratified_split import stratified_train_val_test_indices


class StratifiedMetalensDataLoader(MetalensDataLoader):
    """Same as MetalensDataLoader, but train/val/test split is stratified
    by gap regime (small_gap < 50nm / large_gap >= 50nm) instead of a
    plain random permutation, so every split carries a representative
    share of the small-gap regime (claude.md, Task 3)."""

    def _prepare_datasets(self, X, y):
        n_samples = len(X)

        # gap = period - diameter; X columns are [diameter, height, period,
        # incident_angle] (see MetalensDataLoader.load_data()).
        diameter = X[:, 0]
        period = X[:, 2]
        regime_labels = gap_regime(period=period, diameter=diameter)

        split_idx = stratified_train_val_test_indices(
            regime_labels,
            val_split=self.val_split,
            test_split=self.test_split,
            seed=self.seed,
        )
        train_idx, val_idx, test_idx = split_idx['train'], split_idx['val'], split_idx['test']

        self._split_indices = {'train': train_idx, 'val': val_idx, 'test': test_idx}

        train_metadata = {'period': X[train_idx, 2], 'diameter': X[train_idx, 0]}
        val_metadata = {'period': X[val_idx, 2], 'diameter': X[val_idx, 0]}
        test_metadata = {'period': X[test_idx, 2], 'diameter': X[test_idx, 0]}

        train_dataset = tf.data.Dataset.from_tensor_slices((
            X[train_idx], y[train_idx],
            {'period': train_metadata['period'], 'diameter': train_metadata['diameter']}
        )).batch(self.batch_size)

        val_dataset = tf.data.Dataset.from_tensor_slices((
            X[val_idx], y[val_idx],
            {'period': val_metadata['period'], 'diameter': val_metadata['diameter']}
        )).batch(self.batch_size)

        test_dataset = tf.data.Dataset.from_tensor_slices((
            X[test_idx], y[test_idx],
            {'period': test_metadata['period'], 'diameter': test_metadata['diameter']}
        )).batch(self.batch_size)

        assert n_samples == len(train_idx) + len(val_idx) + len(test_idx), (
            "Stratified split lost or duplicated samples: "
            f"{n_samples} total vs {len(train_idx)}+{len(val_idx)}+{len(test_idx)}"
        )

        return train_dataset, val_dataset, test_dataset
