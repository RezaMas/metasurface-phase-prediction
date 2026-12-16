"""
Baseline C -- Complex-valued (real/imag) regression
------------------------------------------------------

Task 2 baseline (see task2.md "Baseline C / An et al." and "How Baseline C
will be implemented", and claude.md "Task 2 -- Baseline Comparisons").
Adapts An et al.'s real/imaginary-part prediction approach onto this
project's fixed 256 -> 128 -> 64 shared backbone -- the established approach
in the nanophotonics literature, so getting it right matters most among the
three baselines.

Does not modify src/models/base_model.py. Subclasses BaseMetalensModel and
overrides only _build_model(), so the shared backbone (256 -> 128 -> 64
dense, ReLU, dropout 0.1), input normalization, and the optimizer are
inherited byte-for-byte. Unlike Baselines A and B, this baseline has no
separate sigmoid-bounded amplitude branch: amplitude and phase are both
*derived* from the raw (real, imag) output, not predicted directly, so
amplitude is deliberately unconstrained here and can exceed 1 -- the [0,1]
violation this makes possible is exactly what
src/evaluation/metrics.amplitude_violation_fraction exists to quantify per
task2.md ("Baseline C is the only model that can actually violate the [0,1]
bound").

Per task2.md, this is a conscious adaptation of An et al., not a literal
reproduction: no NTN bilinear first layer, no two-separate-networks design,
no spectrum output, no dropout 0.3 -- all of those would break the
equal-footing comparison the other three baselines are held to. What is
carried over faithfully is the loss (equal-weighted MSE on real/imag) and
the no-normalization derivation of amplitude/phase.
"""

from tensorflow.keras import layers, Model
import numpy as np

from src.models.base_model import BaseMetalensModel


class BaselineCComplex(BaseMetalensModel):
    """Complex-valued (real/imag) regression baseline.

    Model outputs [real, imag]:
      - real, imag: each shape (batch, 1), split from one shared 2-unit
        linear layer (no activation). No sigmoid, no unit-circle
        normalization -- unlike the proposed model and Baselines A/B,
        there is no separate amplitude branch at all here.

    Amplitude and phase are not part of the network's output -- they are
    derived after the fact via derive_amplitude_phase() (amplitude =
    sqrt(real^2 + imag^2), unconstrained; phase = atan2(imag, real)).

    Note: convert_phase_components_to_angle() is inherited from
    BaseMetalensModel but does not apply here (it expects a normalized
    [sin, cos] pair). Callers must use derive_amplitude_phase() instead.
    """

    def _build_model(self):
        inputs = layers.Input(shape=(self.input_dim,))

        # Shared backbone -- identical to BaseMetalensModel._build_model().
        x = layers.Dense(256)(inputs)
        x = layers.ReLU()(x)
        x = layers.Dropout(0.1)(x)

        x = layers.Dense(128)(x)
        x = layers.ReLU()(x)
        x = layers.Dropout(0.1)(x)

        x = layers.Dense(64)(x)
        x = layers.ReLU()(x)

        # Output head -- a single 2-unit linear layer = (real, imag), split
        # into two named tensors. No activation, no sigmoid, no unit-circle
        # normalization (task2.md, "How Baseline C will be implemented").
        complex_output = layers.Dense(2, activation=None, name='complex_output')(x)
        real = layers.Lambda(lambda t: t[:, 0:1], name='real')(complex_output)
        imag = layers.Lambda(lambda t: t[:, 1:2], name='imag')(complex_output)

        return Model(inputs=inputs, outputs=[real, imag])

    @staticmethod
    def derive_amplitude_phase(real, imag):
        """Derive amplitude and phase from raw (real, imag) predictions.

        amplitude = sqrt(real^2 + imag^2) -- deliberately unconstrained,
        can exceed 1 (task2.md).
        phase = atan2(imag, real) -- full-range, correct-quadrant phase, a
        deliberate improvement over An et al.'s single-quadrant arctan
        (Eq. 1B). Wrapped to [0, 2*pi) for the same convention used by
        convert_phase_components_to_angle() in base_model.py, though the
        wrapping doesn't affect any of the circular metrics downstream
        (they operate on sin/cos, which are periodic).

        Args:
            real, imag: array-like, same shape.

        Returns:
            (amplitude, phase) as np.float64 arrays.
        """
        real = np.asarray(real, dtype=np.float64)
        imag = np.asarray(imag, dtype=np.float64)

        amplitude = np.sqrt(real ** 2 + imag ** 2)
        phase = np.arctan2(imag, real)
        phase = np.where(phase < 0, phase + 2 * np.pi, phase)

        return amplitude, phase
