"""
Loss for Baseline C -- Complex-valued (real/imag) regression.
------------------------------------------------------------------

New file -- does not modify src/losses/basic_losses.py. Unlike Baselines A
and B, this baseline has no separate amplitude-loss term to reuse from
MetalensLosses: it trains on a single equal-weighted (1:1) MSE over the
real and imaginary parts of the transmission coefficient (task2.md,
"Baseline C / An et al." -- "Loss: equal-weighted (1:1) MSE on real and
imag"). Targets are derived from (amp_true, phase_true) as
real_true = amp_true * cos(phase_true), imag_true = amp_true * sin(phase_true).

Note: this is the *training* loss. The phase_loss / amplitude metrics
reported in results CSVs for comparison across all four models use the
shared formulas from src/evaluation/metrics.py, computed on amplitude and
phase *derived* from (real_pred, imag_pred) via
BaselineCComplex.derive_amplitude_phase() -- not on real/imag directly --
so baselines are compared on a common yardstick regardless of what each was
trained to minimize.
"""

import tensorflow as tf

from src.losses.basic_losses import MetalensLosses


class BaselineCComplexLoss:
    def __init__(self, w_real=None, w_imag=None):
        self.w_real = w_real
        self.w_imag = w_imag
        # Unused directly (Baseline C has no separate amplitude/phase loss
        # terms), kept only so `_shared` is available if a future caller
        # needs the exact same amplitude-loss formula for comparison.
        self._shared = MetalensLosses()

    def real_loss(self, real_true, real_pred):
        return tf.reduce_mean(tf.square(real_true - real_pred))

    def imag_loss(self, imag_true, imag_pred):
        return tf.reduce_mean(tf.square(imag_true - imag_pred))

    def combined_loss(self, y_true, y_pred, metadata):
        amp_true = tf.cast(y_true[:, 0], dtype=tf.float32)
        phase_true = tf.cast(y_true[:, 1], dtype=tf.float32)
        real_true = amp_true * tf.cos(phase_true)
        imag_true = amp_true * tf.sin(phase_true)

        real_pred, imag_pred = y_pred
        real_pred = tf.reshape(real_pred, [-1])
        imag_pred = tf.reshape(imag_pred, [-1])

        r_loss = self.real_loss(real_true, real_pred)
        i_loss = self.imag_loss(imag_true, imag_pred)

        total_loss = self.w_real * r_loss + self.w_imag * i_loss

        # src/training/trainer.py (not modified -- shared across all four
        # models) hardcodes 'amp_loss'/'phase_loss' as the two
        # component-loss dict keys for its own internal history bookkeeping
        # (unused by the final results CSV, which is computed independently
        # in scripts/run_baseline_c.py via src/evaluation/metrics.py).
        # Baseline C has no amplitude/phase decomposition at training time
        # -- it trains only on real/imag -- so real_loss and imag_loss are
        # threaded through those two keys instead of inventing an amp/phase
        # split that doesn't exist for this model.
        return total_loss, {
            'amp_loss': r_loss,
            'phase_loss': i_loss,
        }
