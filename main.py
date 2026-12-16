# Reza Masoudian
# 24/01/2025



"""
Main script for Metalens ML Project
---------------------------------

This script integrates all components of the metalens ML pipeline:
1. Data loading and preprocessing
2. Model creation and configuration
3. Training process
4. Result visualization

"""
import os
from pathlib import Path
import gc

# Must run before numpy/tensorflow are imported -- see src/utils/determinism.py
from src.utils.determinism import (
    force_cpu_and_hash_determinism,
    enable_full_op_determinism,
    seed_everything,
)
force_cpu_and_hash_determinism()

import numpy as np
import tensorflow as tf

enable_full_op_determinism()

# Import our modules
from src.data.data_loader import MetalensDataLoader
from src.models.base_model import BaseMetalensModel
from src.losses.basic_losses import MetalensLosses
from src.training.trainer import MetalensTrainer
from src.utils.visualization import TrainingVisualizer
from src.evaluation.metrics import circular_phase_metrics, amplitude_metrics


gc.collect()
tf.keras.backend.clear_session()

# ----------------------------- Parameters ---------------------------------
print("Note: Before run, make sure all parameters in all modules are set correctly!")
"""

BATCH_SIZE = 64
LEARNING_RATE = 1e-4
EPOCHS = 100
INPUT_DIM = 4
# Data loader:
excel_path='data_cylinder_posts.xlsx'
val_split=0.2
test_split=0.1
# Losses:
w_amp=1.0    # Equal weighting (Task 2 decision, task2.md)
w_phase=1.0  # Equal weighting (Task 2 decision, task2.md)
# TRainer:
patience=15
min_delta=1e-4

"""
# --------------------------------------------------------------------------



# CPU-only, deterministic: GPUs are hidden and op determinism is enabled by
# force_cpu_and_hash_determinism()/enable_full_op_determinism() above, before
# this module ever touched a GPU device list.
print("TensorFlow version:", tf.__version__)
print("Running CPU-only with full op determinism enabled.")


def main():
    # Configuration
    SEED = 0
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    EPOCHS = 400
    INPUT_DIM = 4  # diameter, height, period, incident_angle

    # Seed for reproducibility (model init, dropout, etc. — the data
    # split itself is seeded separately via MetalensDataLoader(seed=...))
    seed_everything(SEED)

    # Directory setup
    base_dir = Path('.') # The current working directory as the base directory
    checkpoint_dir = base_dir / 'checkpoints'
    figures_dir = base_dir / 'figures'

    # Create directories if they don't exist
    checkpoint_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Initialize data loader
    data_loader = MetalensDataLoader(
        excel_path='DatasetA.xlsx',
        batch_size=BATCH_SIZE,
        val_split=0.2,
        test_split=0.1,
        seed=SEED
    )

    # Load the train/val/test split exactly once for this run. load_data()
    # caches its result (see src/data/data_loader.py), so every later call
    # on this same data_loader instance — inside trainer.train() and in the
    # evaluation section below — returns this identical split rather than
    # re-shuffling into a different one.
    train_data, val_data, test_data = data_loader.load_data()

    # Initialize model
    model = BaseMetalensModel(
        input_dim=INPUT_DIM,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE
    )

    # Print model summary
    model.summary()
    
    # Initialize loss function with weights
    loss_fn = MetalensLosses(
        w_amp=1.0,    # Equal weighting (Task 2 decision, task2.md)
        w_phase=1.0,  # Equal weighting (Task 2 decision, task2.md)
    )
    
    # Initialize trainer
    trainer = MetalensTrainer(
        model=model,
        loss_fn=loss_fn,
        data_loader=data_loader,
        epochs=EPOCHS,
        patience=100,#30,
        min_delta=1e-5,
        checkpoint_dir=checkpoint_dir
    )
    
    # Train model
    print("Starting training...")
    history = trainer.train()
    print("Training completed!")

    # Guard: confirm the split we're about to evaluate on is exactly the one
    # training used, by checking against the indices the trainer persisted
    # to checkpoint_dir. Raises loudly (RuntimeError) on any mismatch.
    data_loader.verify_against_saved(checkpoint_dir / 'split_indices.npz')

    # Visualize results
    visualizer = TrainingVisualizer()

    # Plot and save training metrics
    visualizer.plot_component_losses(history, save_dir=figures_dir)
    visualizer.plot_learning_rate(history, save_dir=figures_dir)


    # Get predictions for visualization
    # Note: We're using validation data for visualization
    for batch in val_data.take(1):  # Take first batch from validation set
        inputs, targets, metadata = batch
        predictions = model.call(inputs)
        amp_pred, phase_components_pred = predictions
        # Extract components from targets tensor - same approach as in basic_losses.py
        amp_true = tf.cast(targets[:, 0], dtype=tf.float32)
        phase_true = tf.cast(targets[:, 1], dtype=tf.float32)
        
        # Convert phase components to angles for visualization
        phase_pred_angles = model.convert_phase_components_to_angle(phase_components_pred)
        
        # Plot and save prediction visualizations
        visualizer.plot_phase_coverage(
            phase_pred_angles.numpy(), 
            phase_true.numpy(), 
            save_dir=figures_dir
        )
        
        # Also visualize the phase components directly
        visualizer.plot_phase_components(
            phase_components_pred.numpy(),
            phase_true.numpy(),
            save_dir=figures_dir
        )
        
        visualizer.plot_transmission_efficiency(
            amp_pred.numpy(), 
            amp_true.numpy(), 
            save_dir=figures_dir
        )
    



    # *********************** Evaluation ************************
    # We should evaluate the best saved model with test dataset:
    """
    In Early stopping block in trainer.py: During training, our trainer already saves the best model weights when validation loss improves (in checkpoint_dir)
    For proper evaluation, we should:

    Load the best model weights from checkpoint_dir
    Create a new model instance with those weights
    Then run the evaluation on test data
    """

    # Load best model for evaluation
    print("\nLoading best model for evaluation...")
    best_model = BaseMetalensModel(
        input_dim=INPUT_DIM,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE
    )
    best_model.model.load_weights(checkpoint_dir / 'best_model.weights.h5')

    # Evaluate loaded model on test set (reusing the same held-out split
    # loaded at the top of main() — see the guard assertion above)
    print("Evaluating model on test set...")

    # Initialize lists to store test results
    test_predictions = []
    test_targets = []
    test_gaps = []


    # Evaluate batch by batch
    for batch in test_data:
        inputs, targets, metadata = batch
        gaps = metadata['period'] - metadata['diameter']
        test_gaps.append(gaps.numpy())
        predictions = best_model.call(inputs)

        # Store predictions and targets for analysis
        test_predictions.append(predictions)
        test_targets.append(targets)

    # Amplitude Loss / Phase Loss below are reported as a global mean over
    # the full test set, via src/evaluation/metrics.py -- the same
    # functions and aggregation results/task2_baseline_results.csv uses.
    _amp_true_for_print = np.concatenate([tf.cast(t[:, 0], tf.float32).numpy() for t in test_targets])
    _amp_pred_for_print = np.concatenate([p[0].numpy().flatten() for p in test_predictions])
    _phase_true_for_print = np.concatenate([tf.cast(t[:, 1], tf.float32).numpy() for t in test_targets])
    _phase_pred_angles_for_print = np.concatenate([
        best_model.convert_phase_components_to_angle(p[1]).numpy() for p in test_predictions
    ])
    amp_loss_global = amplitude_metrics(_amp_true_for_print, _amp_pred_for_print)['amplitude_mse']
    phase_loss_global = circular_phase_metrics(_phase_true_for_print, _phase_pred_angles_for_print)['phase_loss']

    # Print test results
    print("\nTest Set Results:")
    # Total = Amplitude + Phase (w_amp = w_phase = 1.0), summing the same
    # two global-mean values printed below -- no separate aggregation path.
    print(f"Total Loss: {amp_loss_global + phase_loss_global:.4f}")
    print(f"Amplitude Loss: {amp_loss_global:.4f}")
    print(f"Phase Loss: {phase_loss_global:.4f}")

    # Visualize test set predictions with best model
    """
    Break down this code:
    1. Recall that our predictions and targets are stored in lists where each element is a batch of data:
        test_predictions = [batch1_pred, batch2_pred, batch3_pred, ...]

    Each batch prediction contains two components: [amplitude, phase_components]
        - p[0] refers to amplitude predictions
        - p[1] refers to phase component predictions [sin, cos]

    2. The list comprehension:
    The line [p[1].numpy() for p in test_predictions] :
        - Takes each batch prediction `p` from test_predictions
        - Gets the phase components with `p[1]`
        - Converts from tensor to numpy array with `.numpy()`
        - Creates a list of numpy arrays

    3. `np.concatenate()` then:
        - Takes this list of arrays
        - Joins them all into one big array
        - So instead of separate batches, we now have all predictions in one array

    Example:
    # Before concatenate:
        [array([0.1, 0.2, 0.3]),  # batch 1
        array([0.4, 0.5, 0.6]),  # batch 2
        array([0.7, 0.8, 0.9])]  # batch 3

    # After concatenate:
        array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    This gives us a single array containing all predictions/targets that we can pass to our visualization functions for plotting the overall model performance on the test set.
    """
    # Get all phase components from test predictions
    all_phase_components_pred = np.concatenate([p[1].numpy() for p in test_predictions])
    
    # Convert components to angles for visualization
    sin_pred = all_phase_components_pred[:, 0]
    cos_pred = all_phase_components_pred[:, 1]
    all_phase_pred_angles = np.arctan2(sin_pred, cos_pred)
    # Ensure phase is in [0, 2π] range
    all_phase_pred_angles = np.where(all_phase_pred_angles < 0, 
                                     all_phase_pred_angles + 2 * np.pi, 
                                     all_phase_pred_angles)
    all_phase_pred = all_phase_pred_angles
    
    # Get all true phase values
    all_phase_true = np.concatenate([tf.cast(t[:, 1], dtype=tf.float32).numpy() for t in test_targets])
    
    # Get all amplitude predictions and true values
    all_amp_pred = np.concatenate([p[0].numpy() for p in test_predictions])
    all_amp_true = np.concatenate([tf.cast(t[:, 0], dtype=tf.float32).numpy() for t in test_targets])

    # Concatenate gap sizes
    all_gaps = np.concatenate(test_gaps)  # Add this line here

    # Extract heights from the test data
    all_heights = np.concatenate([inputs[:, 1].numpy() for inputs, _, _ in test_data])

    
    # Plot phase coverage with angles
    visualizer.plot_phase_coverage(
        all_phase_pred_angles,
        all_phase_true,
        save_dir=figures_dir
    )
    
    # Also plot phase components for deeper analysis
    visualizer.plot_phase_components(
        all_phase_components_pred,
        all_phase_true,
        save_dir=figures_dir
    )
    
    # Plot transmission efficiency
    visualizer.plot_transmission_efficiency(
        all_amp_pred,
        all_amp_true,
        save_dir=figures_dir
    )
    
    # Plot gap-phase relationship
    visualizer.plot_gap_phase_relationship(
        all_gaps,
        all_phase_pred_angles,
        all_phase_true,
        save_dir=figures_dir
    )

    """
    # Add direct phase prediction comparison
    visualizer.plot_phase_prediction_comparison(
    all_phase_true,
    all_phase_pred,
    save_dir=figures_dir
    )
    """

    # Plot height-phase relationship
    visualizer.plot_height_phase_relationship(
        all_heights,
        all_phase_pred_angles,
        all_phase_true,
        save_dir=figures_dir
    )


    # Plot phase prediction comparison with circular metrics
    mae, rmse, r2 = visualizer.plot_phase_prediction_comparison(
        all_phase_true,
        all_phase_pred,  # This is your all_phase_pred_angles variable
        save_dir=figures_dir,
        save_csv=True
    )

    # You can also print the circular metrics in your console output
    print("\nPhase Prediction with Circular Metrics:")
    # The average absolute angular distance between predicted and true phases, accounting for phase wrapping at 2π.
    print(f"MAE: {mae:.4f}")
    # The square root of the average squared angular distance between predicted and true phases, accounting for phase wrapping at 2π.
    print(f"RMSE: {rmse:.4f}")
    # The proportion of variance in true phase values that is explained by the model, calculated using circular distances to account for phase wrapping at 2π.
    print(f"R²: {r2:.4f}")


if __name__ == "__main__":
    main()