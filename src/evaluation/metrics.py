"""
Shared evaluation metrics for Task 2 baseline comparisons.
------------------------------------------------------------

New module (does not modify anything under src/losses, src/models,
src/training, src/data). Exists so the proposed model and Baselines A/B/C
all compute phase loss, angular error, R^2, and physical-validity fractions
with identical code -- per task2.md's "Metrics" section: "Computed
identically for all four from a common reduced form
(amp_true, amp_pred, phase_true, phase_pred_final)".

The circular-metrics formulas here are the same ones already used for the
proposed model in scripts/run_proposed_model.py (chord distance on the unit
circle for phase loss, arccos of the dot product for angular error, and the
matching circular R^2) -- lifted out into one place rather than re-derived
per baseline script.
"""
import numpy as np


def circular_phase_metrics(phase_true, phase_pred):
    """Phase loss, mean/median angular error, and circular R^2.

    Args:
        phase_true: array of true phase angles (radians)
        phase_pred: array of predicted phase angles (radians) -- any real
            range is fine, sin/cos are periodic so no wrapping is required
            before calling this.

    Returns:
        dict with 'phase_loss', 'mean_angular_error_rad',
        'median_angular_error_rad', 'phase_r2_circular'.
    """
    phase_true = np.asarray(phase_true, dtype=np.float64)
    phase_pred = np.asarray(phase_pred, dtype=np.float64)

    sin_true, cos_true = np.sin(phase_true), np.cos(phase_true)
    sin_pred, cos_pred = np.sin(phase_pred), np.cos(phase_pred)

    # Chord (Euclidean) distance on the unit circle -- same formula as
    # MetalensLosses.phase_loss in src/losses/basic_losses.py.
    point_errors = np.sqrt((cos_pred - cos_true) ** 2 + (sin_pred - sin_true) ** 2)
    phase_loss = float(np.mean(point_errors))

    # Angular error via the dot product of the two unit vectors.
    angular_diff = np.arccos(np.clip(cos_true * cos_pred + sin_true * sin_pred, -1.0, 1.0))

    ss_res = np.sum(point_errors ** 2)
    ss_tot = np.sum((cos_true - cos_true.mean()) ** 2 + (sin_true - sin_true.mean()) ** 2)
    phase_r2 = float(1 - ss_res / ss_tot)

    return {
        'phase_loss': phase_loss,
        'mean_angular_error_rad': float(np.mean(angular_diff)),
        'median_angular_error_rad': float(np.median(angular_diff)),
        'phase_r2_circular': phase_r2,
    }


def amplitude_metrics(amp_true, amp_pred):
    """Amplitude MSE and R^2."""
    amp_true = np.asarray(amp_true, dtype=np.float64)
    amp_pred = np.asarray(amp_pred, dtype=np.float64)

    amp_ss_res = np.sum((amp_true - amp_pred) ** 2)
    amp_ss_tot = np.sum((amp_true - amp_true.mean()) ** 2)
    return {
        'amplitude_mse': float(np.mean((amp_true - amp_pred) ** 2)),
        'amplitude_r2': float(1 - amp_ss_res / amp_ss_tot),
    }


def amplitude_violation_fraction(amp_pred, tol=0.0):
    """Fraction of predictions with amplitude outside [0, 1].

    For any model whose amplitude branch is sigmoid-activated (proposed
    model, Baseline A, Baseline B) this is 0.0 by construction, not a
    measured result -- only Baseline C's unconstrained linear amplitude
    output can actually violate the bound.
    """
    amp_pred = np.asarray(amp_pred, dtype=np.float64)
    invalid = (amp_pred < 0.0 - tol) | (amp_pred > 1.0 + tol)
    return float(np.mean(invalid))


def unit_circle_violation_fraction(sin_pred, cos_pred, tol=1e-3):
    """Fraction of predictions where sin^2 + cos^2 deviates from 1 beyond tol.

    Only meaningful for the proposed model, which is the only one with an
    explicit normalized (sin, cos) output pair. Baselines A/B/C should
    report this as None/"N/A" rather than computing a fabricated analog.
    """
    sin_pred = np.asarray(sin_pred, dtype=np.float64)
    cos_pred = np.asarray(cos_pred, dtype=np.float64)
    deviation = np.abs(sin_pred ** 2 + cos_pred ** 2 - 1.0)
    return float(np.mean(deviation > tol))
