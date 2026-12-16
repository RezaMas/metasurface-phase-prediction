# Reza Masoudian
# 24/01/2025


import tensorflow as tf
import numpy as np


class MetalensLosses:
    def __init__(self, w_amp=None, w_phase=None):
        self.w_amp = w_amp
        self.w_phase = w_phase


    def amplitude_loss(self, amp_true, amp_pred):
        """Calculate amplitude loss"""
        return tf.reduce_mean(tf.square(amp_true - amp_pred))

    def phase_loss(self, phase_true, phase_components_pred):
        """
        Calculate phase loss using sin/cos components.
        Uses the natural periodic representation to handle phase wrapping.

        Args:
            phase_true: True phase values (in radians)
            phase_components_pred: Predicted phase as [sin, cos] components

        Returns:
            Phase loss value
        """
        # Extract sin and cos components from prediction (i.e, y_pred argument in combined_loss method)
        sin_pred = phase_components_pred[:, 0]
        cos_pred = phase_components_pred[:, 1]

        # Convert true phase to sin/cos components
        sin_true = tf.sin(phase_true)
        cos_true = tf.cos(phase_true)


        # Calculate metrics in sine/cosine space
        # Euclidean distance on unit circle for each point
        point_errors = tf.sqrt((cos_pred - cos_true)**2 + (sin_pred - sin_true)**2)

        # Mean Absolute Error
        combined_loss = tf.reduce_mean(point_errors) 

        return combined_loss 


    def combined_loss(self, y_true, y_pred, metadata): # This is called in trainer.py
        """
        Calculate combined loss from model outputs.

        Args:
            y_true: Tensor with shape (..., 2) - amplitude and phase
            y_pred: List/tuple of [amp_pred, phase_components_pred] from model output

        Returns:
            Combined weighted loss value
        """

        amp_true = tf.cast(y_true[:, 0], dtype=tf.float32)  
        phase_true = tf.cast(y_true[:, 1], dtype=tf.float32)
        # Extract components from prediction
        amp_pred, phase_components_pred = y_pred

        # Calculate component losses
        amp_loss = self.amplitude_loss(amp_true, amp_pred)
        phase_loss = self.phase_loss(phase_true, phase_components_pred)

        # Combine losses with weights
        total_loss = (self.w_amp * amp_loss +
                      self.w_phase * phase_loss)

        # Return both total and components
        return total_loss, {
            'amp_loss': amp_loss,
            'phase_loss': phase_loss
        }