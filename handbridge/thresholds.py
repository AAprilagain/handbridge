"""Turn observed pinch ratios into a per-user hysteresis pair.

A fixed threshold works for the hand that tuned it and flickers for everyone
else. Calibration is therefore reduced to a dependency-free split of one
sample set: the user's closed pinch and their relaxed hand are two clusters, and
the thresholds belong inside the gap between them.
"""

from __future__ import annotations

from math import isfinite

MIN_SAMPLES = 12
MIN_CLUSTER = 3
MIN_GAP = 0.05
MAX_RATIO = 2.0


def suggest_thresholds(samples, *, min_samples: int = MIN_SAMPLES
                       ) -> tuple[float, float] | None:
    """Return ``(close, open)`` from mixed pinch ratios, or ``None`` if unclear.

    ``samples`` is any iterable of normalized thumb-to-index ratios. Both
    thresholds are placed strictly inside the widest cluster gap, so a hand that
    sits between the clusters never lands on a threshold itself.
    """
    values = sorted(
        float(value) for value in samples
        # Accept any real number, including numeric subtypes such as numpy floats,
        # but never bools: True would otherwise become a very confident 1.0.
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and isfinite(value) and 0 < value <= MAX_RATIO
    )
    if len(values) < max(min_samples, 2 * MIN_CLUSTER):
        return None
    best = None
    for index in range(MIN_CLUSTER - 1, len(values) - MIN_CLUSTER):
        low, high = values[index], values[index + 1]
        gap = high - low
        if gap >= MIN_GAP and (best is None or gap > best[0]):
            best = (gap, low, high)
    if best is None:
        return None
    gap, low, high = best
    close = round(low + gap * 0.25, 3)
    open_ = round(high - gap * 0.20, 3)
    if close >= open_:
        return None
    # Keep both thresholds in a range the settings validator accepts.
    close = max(0.02, close)
    open_ = min(MAX_RATIO, max(close + 0.02, open_))
    return close, open_
