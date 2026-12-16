# Reza Masoudian
# 27/01/2025



import tensorflow as tf
import numpy as np
from pathlib import Path




class MetalensTrainer:
    def __init__(
        self,
        model,
        loss_fn,
        data_loader,
        epochs=None,
        patience=None,
        min_delta=None,
        checkpoint_dir=None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: BaseMetalensModel instance
            loss_fn: MetalensLosses instance
            data_loader: MetalensDataLoader instance
            epochs: Number of training epochs (default: 100)
            patience: Early stopping patience (default: 15)
            min_delta: Minimum change for early stopping (default: 1e-4)
            checkpoint_dir: Directory to save checkpoints (default: './checkpoints'). 
            
            *** The checkpoint ensures that the best version of the trained model (with the lowest validation loss) is saved during the training process.
            If the training process gets interrupted or if early stopping is triggered, we can reload the saved model weights from this checkpoint and avoid 
            retraining from scratch. ***
        """
        self.model = model
        self.loss_fn = loss_fn
        self.data_loader = data_loader
        self.epochs = epochs or 100
        self.patience = patience or 15
        self.min_delta = min_delta or 1e-4
        self.checkpoint_dir = Path(checkpoint_dir or './checkpoints')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True) 
        # Get initial learning rate from model:
        self.initial_lr = self.model.learning_rate
        self.min_lr = 1e-4 #1e-5
        self.warmup_epochs = 5
        self.warmup_start_lr = self.initial_lr * 0.1 
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_amp_loss': [],
            'train_phase_loss': [],
            'val_amp_loss': [],
            'val_phase_loss': [],
            'learning_rate': []
        }

    def train_step(self, batch):
        """Single training step."""
        inputs, targets, metadata = batch
        
        with tf.GradientTape() as tape:
            predictions = self.model.call(inputs, training=True) 
            total_loss, component_losses = self.loss_fn.combined_loss(targets, predictions, metadata)
            
        # Compute gradients and update weights
        gradients = tape.gradient(total_loss, self.model.model.trainable_variables) 
        self.model.optimizer.apply_gradients(
            zip(gradients, self.model.model.trainable_variables)
        )
        
        """ In Keras, training is simpler because everything is hidden in model.compile() and model.fit().
        Keras handles the forward pass, gradient computation, and optimizer step for us automatically. """

        return total_loss, component_losses # Returns the losses of a batch
        
    def validation_step(self, val_data):
        """Run validation and compute loss."""
        val_losses = []
        val_component_losses = {
            'amp_loss': [],
            'phase_loss': []
        }
        for batch in val_data:
            inputs, targets, metadata = batch
            predictions = self.model.call(inputs)
            total_loss, component_losses = self.loss_fn.combined_loss(targets, predictions, metadata) # The loss of each batch
            val_losses.append(total_loss) 
            for key, value in component_losses.items():
                val_component_losses[key].append(value)
            
        # Average the losses of all batches
        avg_total_loss = tf.reduce_mean(val_losses)
        avg_component_losses = {
            key: tf.reduce_mean(values) 
            for key, values in val_component_losses.items()
        }
    
        return avg_total_loss, avg_component_losses # Returns the average of loss of all batches
    
    

    def _update_learning_rate(self, epoch):
        #Update learning rate using cosine annealing with warm restarts
        # Warmup period
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.warmup_start_lr + (self.initial_lr - self.warmup_start_lr) * (epoch / self.warmup_epochs)
        else:
            # Cosine annealing with warm restarts
            cycle_length = 50  # Length of each cycle in epochs
            cycle_count = (epoch - self.warmup_epochs) // cycle_length
            cycle_epoch = (epoch - self.warmup_epochs) % cycle_length
        
            # Calculate cosine annealing factor (ranges from 0 to 1)
            cosine_factor = 0.5 * (1 + np.cos(np.pi * cycle_epoch / cycle_length))
        
            # Calculate current learning rate with restart
            min_lr = self.min_lr  # Minimum learning rate
            max_lr = self.initial_lr * (0.9 ** cycle_count)  # Slightly reduce max lr each cycle
        
            lr = min_lr + (max_lr - min_lr) * cosine_factor
    
        # Update the optimizer's learning rate
        self.model.optimizer.learning_rate.assign(lr)



    def train(self):
        """
         Train the model using data from data_loader.
        
        Returns:
            Training history
        """

        # Get data from data_loader
        train_dataset, val_dataset, _ = self.data_loader.load_data()

        
        self.data_loader.save_split_indices(self.checkpoint_dir / 'split_indices.npz')


        for epoch in range(self.epochs):
            self._update_learning_rate(epoch)

            # Record current learning rate
            self.history['learning_rate'].append(
                float(self.model.optimizer.learning_rate.numpy())
            )

            # Training
            train_losses = []
            train_component_losses = {
                'amp_loss': [],
                'phase_loss': []
            }

            for batch in train_dataset:
                total_loss, component_losses = self.train_step(batch) 
                train_losses.append(total_loss) # The loss of all batches
                for key, value in component_losses.items():
                    train_component_losses[key].append(value)
            
            
            avg_train_loss = tf.reduce_mean(train_losses) # The average of the loss of all batches in the current epoch
            avg_train_components = {
                key: tf.reduce_mean(values) 
                for key, values in train_component_losses.items()
            }
            val_loss, val_components = self.validation_step(val_dataset) # The average of the loss of all batches in the current epoch
            
            # Update history: loss of each epoch
            self.history['train_loss'].append(float(avg_train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['train_amp_loss'].append(float(avg_train_components['amp_loss']))
            self.history['train_phase_loss'].append(float(avg_train_components['phase_loss']))
            self.history['val_amp_loss'].append(float(val_components['amp_loss']))
            self.history['val_phase_loss'].append(float(val_components['phase_loss']))
        
            # Print progress
            print(f'Epoch {epoch+1}/{self.epochs}')
            print(f'Train Loss: {avg_train_loss:.4f}')
            print(f'Val Loss: {val_loss:.4f}')
            
            # Early stopping
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                # Save best model
                self.model.model.save_weights(
                    self.checkpoint_dir / 'best_model.weights.h5'
                )
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print('Early stopping triggered')
                    break
        
        return self.history