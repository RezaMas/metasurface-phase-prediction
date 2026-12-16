"""
Sine-only phase recovery and phi vs. pi-phi ambiguity measurement.
----------------------------------------------------------------------

New module (does not modify src/evaluation/metrics.py or anything under
src/losses, src/models, src/training, src/data). Specific to Baseline B
(see task2.md, "Sine-only ambiguity measurement (Baseline B)").

sin(phi) == sin(pi - phi) for any phi, so a sine-only output cannot by
itself distinguish the two. This module quantifies that ambiguity rather
than papering over it:

- naive_phase_from_sin(): the phase a caller would recover using nothing
  but the sine-only output (principal arcsin branch, wrapped to [0, 2pi)).
  This is what feeds Baseline B's primary metrics (via
  src/evaluation/metrics.py), so Baseline B is scored on what it actually
  outputs, not on an oracle-assisted best case.
- sine_ambiguity_metrics(): compares the naive recovery against an
  oracle that picks whichever of phi_naive or pi - phi_naive is closer to
  phi_true, per point, and reports how often the ambiguity actually flips
  which branch is correct and how much angular error it costs.
"""

import numpy as np


def naive_phase_from_sin(sin_pred):
    """Recover a phase angle from sin(phi) alone, no other information.

    arcsin's principal branch returns theta in [-pi/2, pi/2]; wrapped to
    [0, 2*pi) by adding 2*pi when negative, by convention (same
    negative-wrap convention as
    BaseMetalensModel.convert_phase_components_to_angle).
    """
    sin_pred = np.clip(np.asarray(sin_pred, dtype=np.float64), -1.0, 1.0)
    theta = np.arcsin(sin_pred)
    return np.where(theta < 0, theta + 2 * np.pi, theta)


def circular_angular_error(angle_a, angle_b):
    """Per-sample angular distance between two angles, robust to 2*pi wrap.

    Uses cos(a - b) rather than raw subtraction so e.g. angles near 0 and
    near 2*pi are correctly treated as close, not maximally different.
    """
    angle_a = np.asarray(angle_a, dtype=np.float64)
    angle_b = np.asarray(angle_b, dtype=np.float64)
    return np.arccos(np.clip(np.cos(angle_a - angle_b), -1.0, 1.0))


def sine_ambiguity_metrics(phase_true, sin_pred):
    """Quantify the phi vs. pi-phi ambiguity of a sine-only prediction.

    Args:
        phase_true: true phase angles (radians).
        sin_pred: predicted sin(phi) values (the model's raw tanh output).

    Returns:
        dict with:
            'phase_naive': per-sample recovered phase (naive branch) --
                this is what should be passed to
                src/evaluation/metrics.py.circular_phase_metrics for
                Baseline B's primary reported metrics.
            'ambiguity_rate': fraction of test samples where the oracle's
                choice (whichever of phi_naive / pi - phi_naive is closer
                to phi_true) differs from the naive choice.
            'ambiguity_cost': mean angular error (naive) - mean angular
                error (oracle) -- error attributable specifically to the
                two-branch ambiguity, isolated from ordinary prediction
                error.
            'mean_angular_error_naive', 'mean_angular_error_oracle': the
                two means the cost above is derived from.
    """
    phase_true = np.asarray(phase_true, dtype=np.float64)
    phase_naive = naive_phase_from_sin(sin_pred)
    phase_other = np.pi - phase_naive  # sin(pi - phase_naive) == sin(phase_naive) always

    err_naive = circular_angular_error(phase_true, phase_naive)
    err_other = circular_angular_error(phase_true, phase_other)

    oracle_picks_other = err_other < err_naive
    err_oracle = np.where(oracle_picks_other, err_other, err_naive)

    return {
        'phase_naive': phase_naive,
        'ambiguity_rate': float(np.mean(oracle_picks_other)),
        'ambiguity_cost': float(np.mean(err_naive) - np.mean(err_oracle)),
        'mean_angular_error_naive': float(np.mean(err_naive)),
        'mean_angular_error_oracle': float(np.mean(err_oracle)),
    }
