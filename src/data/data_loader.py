# Reza Masoudian
# 26/01/2025




import numpy as np
import tensorflow as tf
import pandas as pd
from pathlib import Path

class MetalensDataLoader:
    """Data loader for metalens simulation data from Excel files."""

    def __init__(self, excel_path, batch_size=None, val_split=None, test_split=None, seed=None):
        """
        Initialize the data loader.

        Args:
            excel_path (str): Path to Excel file containing simulation data
            batch_size (int): Batch size for training (default: 64)
            val_split (float): Fraction of data for validation (default: 0.2)
            test_split (float): Fraction of data for testing (default: 0.1)
            seed (int): Seed for the train/val/test split, for reproducibility.
                Uses a dedicated RandomState so it doesn't depend on / disturb
                global numpy random state. Required — the split is a
                deterministic function of (seed, excel_path, n_samples) only,
                so any loader built with the same seed and dataset reproduces
                the exact same partition, regardless of which script builds
                it or how many times. Passing None would break that guarantee,
                so it's rejected rather than silently falling back to a
                non-reproducible split.
        """
        if seed is None:
            raise ValueError(
                "MetalensDataLoader requires an explicit integer seed so the "
                "train/val/test split is reproducible across scripts and "
                "runs. Pass seed=<int>."
            )
        self.excel_path = Path(excel_path)
        self.batch_size = batch_size
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        self._cached_datasets = None
        self._split_indices = None

    def load_data(self):
        """
        Load simulation data from Excel file and prepare for training.

        The split is computed once and cached — see module docstring.

        Returns:
            tuple: (train_dataset, val_dataset, test_dataset)
        """
        if self._cached_datasets is not None:
            print("Reusing cached train/val/test split (load_data() already "
                  "called once on this MetalensDataLoader instance).")
            return self._cached_datasets

        # Read Excel file
        df = pd.read_excel(self.excel_path)
        
        # Prepare input features.
        # wavelength, polarization, metalens_index, substrate_index are constant
        # across every sample in all three datasets (confirmed by inspection) and
        # are excluded here so they never enter the model.
        input_data = np.array([
            df['diameter'].values,
            df['height'].values,
            df['period'].values,
            df['incident_angle'].values
        ]).T # .T is transpose operator in numpy. The array above results in a (4, N) shape (i.e. 4 rows, N columns).
        
        # Prepare output data
        output_data = np.array([
            df['amplitude'].values,
            df['phase'].values
        ]).T
        
        print("Data shapes in data_loader:")
        print(f"Input data shape: {input_data.shape}")
        print(f"Output data shape: {output_data.shape}")

        self._cached_datasets = self._prepare_datasets(input_data, output_data)
        return self._cached_datasets

    def get_split_indices(self):
        """Return the {'train', 'val', 'test'} index arrays used by the cached split.

        Raises if load_data() hasn't been called yet — there is no split to report.
        """
        if self._split_indices is None:
            raise RuntimeError("No split computed yet — call load_data() first.")
        return self._split_indices

    def save_split_indices(self, path):
        """Persist this loader's split indices (plus the config that produced
        them) to `path`, so a separate script/process can later confirm it's
        evaluating on the exact same partition training used.

        Calls load_data() if the split hasn't been computed yet.
        """
        self.load_data()
        idx = self.get_split_indices()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            train=idx['train'],
            val=idx['val'],
            test=idx['test'],
            seed=self.seed,
            excel_path=str(self.excel_path.resolve()),
            val_split=self.val_split,
            test_split=self.test_split,
        )

    def verify_against_saved(self, path):
        """Confirm this loader's split is identical to one previously saved
        with save_split_indices(). Calls load_data() if needed.

        Raises RuntimeError — loudly, not a warning — if the dataset, seed,
        split fractions, or any actual index differs, since that means this
        loader would evaluate on a different partition than training used.
        """
        path = Path(path)
        if not path.exists():
            raise RuntimeError(
                f"Split verification failed: no saved split found at {path}. "
                "Training must call save_split_indices() before evaluation "
                "can be verified against it."
            )
        saved = np.load(path, allow_pickle=False)

        this_excel_path = str(self.excel_path.resolve())
        saved_excel_path = str(saved['excel_path'])
        if this_excel_path != saved_excel_path:
            raise RuntimeError(
                "Split verification failed: dataset mismatch.\n"
                f"  this loader:  {this_excel_path}\n"
                f"  saved split:  {saved_excel_path}"
            )
        if int(saved['seed']) != int(self.seed):
            raise RuntimeError(
                "Split verification failed: seed mismatch.\n"
                f"  this loader:  {self.seed}\n"
                f"  saved split:  {int(saved['seed'])}"
            )
        if float(saved['val_split']) != float(self.val_split) or \
                float(saved['test_split']) != float(self.test_split):
            raise RuntimeError(
                "Split verification failed: val_split/test_split mismatch.\n"
                f"  this loader:  val_split={self.val_split}, test_split={self.test_split}\n"
                f"  saved split:  val_split={float(saved['val_split'])}, "
                f"test_split={float(saved['test_split'])}"
            )

        self.load_data()
        current = self.get_split_indices()
        for name in ('train', 'val', 'test'):
            if not np.array_equal(current[name], saved[name]):
                raise RuntimeError(
                    f"Split verification failed: '{name}' indices differ from "
                    f"the saved training split at {path}. This loader would "
                    "evaluate on a different partition than the model was "
                    "trained on."
                )

    def _prepare_datasets(self, X, y):
        """
        Split data into training, validation and test sets and create TF datasets.

        Args:
            X (np.ndarray): Input features array of shape (n_samples, 4)
            y (np.ndarray): Output labels array of shape (n_samples, 2)

        Returns:
            tuple: (train_dataset, val_dataset, test_dataset)
        """
        # Calculate split indices
        n_samples = len(X)
        n_test = int(n_samples * self.test_split)
        n_val = int(n_samples * self.val_split)

        # Create train/val/test splits using a dedicated RandomState (seeded,
        # independent of global numpy random state)
        rng = np.random.RandomState(self.seed)
        indices = rng.permutation(n_samples)

        test_idx = indices[:n_test]
        val_idx = indices[n_test:n_test + n_val]
        train_idx = indices[n_test + n_val:]

        self._split_indices = {'train': train_idx, 'val': val_idx, 'test': test_idx}

        # Create metadata dictionary to calculate Gap
        train_metadata = {
            'period': X[train_idx, 2],  # Assuming period is 3rd column
            'diameter': X[train_idx, 0]  # Assuming diameter is 1st column
        }
    
        val_metadata = {
            'period': X[val_idx, 2],
            'diameter': X[val_idx, 0]
        }
    
        test_metadata = {
            'period': X[test_idx, 2],
            'diameter': X[test_idx, 0]
        }

        # Create TF datasets
        train_dataset = tf.data.Dataset.from_tensor_slices(( # from_tensor_slices() gets the slices of an array
            X[train_idx], 
            y[train_idx], 
            {
                'period': train_metadata['period'],
                'diameter': train_metadata['diameter']
            }
        )).batch(self.batch_size) # Unlike PyTorch, where batching is automatically handled when we use a DataLoader, in TensorFlow we explicitly call the 
                                # .batch() method on the dataset to divide it into batches.
        
        val_dataset = tf.data.Dataset.from_tensor_slices((
            X[val_idx], 
            y[val_idx],
            {
                'period': val_metadata['period'],
                'diameter': val_metadata['diameter']
            }
        )).batch(self.batch_size)
    
        test_dataset = tf.data.Dataset.from_tensor_slices((
            X[test_idx], 
            y[test_idx],
            {
                'period': test_metadata['period'],
                'diameter': test_metadata['diameter']
            }
        )).batch(self.batch_size)
        
        return train_dataset, val_dataset, test_dataset