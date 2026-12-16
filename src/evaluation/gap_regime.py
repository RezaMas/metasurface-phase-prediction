"""
Shared gap-regime boundary for Tasks 3, 4, and 5.
---------------------------------------------------

New module (does not modify anything under src/losses, src/models,
src/training, src/data). This is the single source of truth for the
50 nm small-gap/large-gap cutoff -- Tasks 3 (stratified sampling), 4
(k-fold on Dataset C), and 5 (regime-split reporting) all import
SMALL_GAP_MAX_NM / gap_regime() from here rather than each re-deriving
the boundary, so the cutoff can never drift between them.

gap is not a raw column in the Excel files -- it's derived as
period - diameter (the physical gap between adjacent metasurface unit
cells), per project_context.md / claude.md ("Task 3 -- Stratified
Sampling").
"""
import numpy as np

# The one place the 50 nm cutoff is defined. Small-gap regime is the
# sparse, physically volatile region (< 50 nm); large-gap is everything
# else (>= 50 nm) -- see claude.md, Task 3 and Task 5.
SMALL_GAP_MAX_NM = 50.0

SMALL_GAP = 'small_gap'
LARGE_GAP = 'large_gap'


def compute_gap(period, diameter):
    """gap = period - diameter, elementwise."""
    period = np.asarray(period, dtype=np.float64)
    diameter = np.asarray(diameter, dtype=np.float64)
    return period - diameter


def gap_regime(gap=None, *, period=None, diameter=None):
    """Return the regime label ('small_gap' / 'large_gap') per sample.

    Either pass `gap` directly, or pass `period` and `diameter` and let
    this function derive it via compute_gap().

    Boundary: gap < SMALL_GAP_MAX_NM -> 'small_gap', else 'large_gap'
    (the >= 50 nm side, including exactly 50 nm, is large-gap).
    """
    if gap is None:
        if period is None or diameter is None:
            raise ValueError(
                "gap_regime() needs either `gap`, or both `period` and "
                "`diameter` to derive it."
            )
        gap = compute_gap(period, diameter)

    gap = np.asarray(gap, dtype=np.float64)
    return np.where(gap < SMALL_GAP_MAX_NM, SMALL_GAP, LARGE_GAP)
