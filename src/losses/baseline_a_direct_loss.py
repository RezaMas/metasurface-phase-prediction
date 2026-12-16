"""
Loss for Baseline A -- Direct phase regression.
-------------------------------------------------

New file -- does not modify src/losses/basic_losses.py. Amplitude loss is
reused unchanged from MetalensLosses (imported, not duplicated) so the
amplitude term is computed identically to the proposed model. Phase loss
is standard MSE directly on the raw radian difference, per task2.md /
claude.md's Baseline A spec ("Standard MSE loss on phase") -- deliberately
naive, with no phase-wrap awareness, since that's what this baseline is
testing.

Note: this is the *training* loss. The phase_loss reported in results
CSVs for comparison across all four models uses the shared chord-distance
metric from src/evaluation/metrics.py instead, so baselines are compared
on a common yardstick regardless of what each was trained to minimize.
"""

import tensorflow as tf

from src.losses.basic_losses import MetalensLosses


class BaselineADirectLoss:
    def __init__(self, w_amp=None, w_phase=None):
        self.w_amp = w_amp
        self.w_phase = w_phase
        self._shared = MetalensLosses()

    def amplitude_loss(self, amp_true, amp_pred):
        return self._shared.amplitude_loss(amp_true, amp_pred)

    def phase_loss(self, phase_true, phase_pred):
        """Standard MSE between true and predicted phase, in radians.

        No wrap-around handling: a true phase near 0 and a prediction near
        2*pi are treated as maximally wrong, even though they're physically
        the same angle. That's the naive behavior this baseline exists to
        expose.
        """
        return tf.reduce_mean(tf.square(phase_true - phase_pred))

    def combined_loss(self, y_true, y_pred, metadata):
        amp_true = tf.cast(y_true[:, 0], dtype=tf.float32)
        phase_true = tf.cast(y_true[:, 1], dtype=tf.float32)

        amp_pred, phase_pred = y_pred
        phase_pred = tf.reshape(phase_pred, [-1])

        amp_loss = self.amplitude_loss(amp_true, amp_pred)
        phase_loss = self.phase_loss(phase_true, phase_pred)

        total_loss = self.w_amp * amp_loss + self.w_phase * phase_loss

        return total_loss, {
            'amp_loss': amp_loss,
            'phase_loss': phase_loss,
        }
