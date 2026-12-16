"""
Loss for Baseline B -- Sine-only phase prediction.
------------------------------------------------------

New file -- does not modify src/losses/basic_losses.py. Amplitude loss is
reused unchanged from MetalensLosses (imported, not duplicated) so the
amplitude term is computed identically to the proposed model. Phase loss
is standard MSE between sin(phase_true) and the predicted sin_phase --
per task2.md / claude.md's Baseline B spec ("single output node, tanh
activation, predicting sin(phi)").

Note: this is the *training* loss. The phase_loss reported in results
CSVs for comparison across all four models uses the shared chord-distance
metric from src/evaluation/metrics.py, evaluated on the *recovered* phase
angle (phi_naive, from src/evaluation/sine_ambiguity.py) -- not on
sin_phase directly -- so baselines are compared on a common yardstick
regardless of what each was trained to minimize.
"""

import tensorflow as tf

from src.losses.basic_losses import MetalensLosses


class BaselineBSineLoss:
    def __init__(self, w_amp=None, w_phase=None):
        self.w_amp = w_amp
        self.w_phase = w_phase
        self._shared = MetalensLosses()

    def amplitude_loss(self, amp_true, amp_pred):
        return self._shared.amplitude_loss(amp_true, amp_pred)

    def phase_loss(self, phase_true, sin_phase_pred):
        """MSE between sin(phase_true) and the predicted sin(phi).

        No cosine term, no ambiguity resolution: a true phase of phi and
        one of pi - phi are trained identically, since they share the
        same sine. That ambiguity is the point of this baseline, not a
        bug -- it's measured separately at evaluation time.
        """
        sin_true = tf.sin(phase_true)
        return tf.reduce_mean(tf.square(sin_true - sin_phase_pred))

    def combined_loss(self, y_true, y_pred, metadata):
        amp_true = tf.cast(y_true[:, 0], dtype=tf.float32)
        phase_true = tf.cast(y_true[:, 1], dtype=tf.float32)

        amp_pred, sin_phase_pred = y_pred
        sin_phase_pred = tf.reshape(sin_phase_pred, [-1])

        amp_loss = self.amplitude_loss(amp_true, amp_pred)
        phase_loss = self.phase_loss(phase_true, sin_phase_pred)

        total_loss = self.w_amp * amp_loss + self.w_phase * phase_loss

        return total_loss, {
            'amp_loss': amp_loss,
            'phase_loss': phase_loss,
        }
