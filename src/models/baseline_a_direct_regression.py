"""
Baseline A -- Direct phase regression (unconstrained MLP)
----------------------------------------------------------

Task 2 baseline (see task2.md and claude.md "Task 2 -- Baseline
Comparisons"). Deliberately naive: predicts phase directly in radians from
a single linear output node, with no phase-wrapping handling at all. This
is the "what happens without any wrap-around-aware representation" control
against which the proposed model's sin/cos representation is compared.

This module does not modify src/models/base_model.py. It subclasses
BaseMetalensModel and overrides only _build_model(), so the shared backbone
(256 -> 128 -> 64 dense, ReLU, dropout 0.1), the amplitude branch (sigmoid,
bounded to [0,1]), input normalization, and the optimizer are all inherited
byte-for-byte from the proposed model's implementation -- per the ground
rule that all baselines share the same backbone so the comparison isolates
the phase representation, not general network capacity. Only the phase
output head changes: a single linear node predicting the angle directly,
instead of a normalized (sin, cos) pair.
"""

from tensorflow.keras import layers, Model

from src.models.base_model import BaseMetalensModel


class BaselineADirectRegression(BaseMetalensModel):
    """Direct phase regression baseline.

    Model outputs [amplitude, phase_direct]:
      - amplitude: same sigmoid-bounded branch as the proposed model.
      - phase_direct: shape (batch, 1), a single linear node predicting
        the phase angle directly in radians. No sin/cos, no unit-circle
        normalization, no wrap-around handling -- that omission is the
        point of this baseline.

    Note: convert_phase_components_to_angle() is inherited from
    BaseMetalensModel but does not apply here (it expects a [sin, cos]
    pair). Callers should use the phase_direct output directly -- it is
    already the predicted angle.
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

        # Phase branch -- direct regression, no activation (unbounded,
        # raw radians), no sin/cos decomposition.
        phase_features = layers.Dense(32)(x)
        phase_features = layers.ReLU()(phase_features)
        phase_direct = layers.Dense(1, activation=None, name='phase_direct')(phase_features)

        return Model(inputs=inputs, outputs=[amplitude, phase_direct])
