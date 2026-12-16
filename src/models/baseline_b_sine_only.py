"""
Baseline B -- Sine-only phase prediction
------------------------------------------

Task 2 baseline (see task2.md and claude.md "Task 2 -- Baseline
Comparisons"). Tests a specific reviewer suggestion: is a single sine
component enough to represent phase, or does the proposed model's sin/cos
pair earn its keep? Predicts sin(phi) from a single tanh output node --
no cosine, no unit-circle normalization.

Like Baseline A, this module does not modify src/models/base_model.py. It
subclasses BaseMetalensModel and overrides only _build_model(), so the
shared backbone (256 -> 128 -> 64 dense, ReLU, dropout 0.1), the amplitude
branch (sigmoid, bounded to [0,1]), input normalization, and the optimizer
are all inherited byte-for-byte from the proposed model's implementation.
Only the phase output head changes: a single tanh node predicting sin(phi)
instead of a normalized (sin, cos) pair.
"""

from tensorflow.keras import layers, Model

from src.models.base_model import BaseMetalensModel


class BaselineBSineOnly(BaseMetalensModel):
    """Sine-only phase prediction baseline.

    Model outputs [amplitude, sin_phase]:
      - amplitude: same sigmoid-bounded branch as the proposed model.
      - sin_phase: shape (batch, 1), a single tanh-activated node
        predicting sin(phi) directly. No cosine output, no unit-circle
        normalization -- sin(phi) and sin(pi - phi) are indistinguishable
        from this output alone, which is exactly the ambiguity this
        baseline exists to quantify (see src/evaluation/sine_ambiguity.py).

    Note: convert_phase_components_to_angle() is inherited from
    BaseMetalensModel but does not apply here (it expects a [sin, cos]
    pair). Callers must recover phase from sin_phase alone via
    src/evaluation/sine_ambiguity.py.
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

        # Amplitude branch -- identical to the proposed model.
        amplitude = layers.Dense(32)(x)
        amplitude = layers.ReLU()(amplitude)
        amplitude = layers.Dense(1, activation='sigmoid', name='amplitude')(amplitude)

        # Phase branch -- single tanh node predicting sin(phi) only.
        phase_features = layers.Dense(32)(x)
        phase_features = layers.ReLU()(phase_features)
        sin_phase = layers.Dense(1, activation='tanh', name='sin_phase')(phase_features)

        return Model(inputs=inputs, outputs=[amplitude, sin_phase])
