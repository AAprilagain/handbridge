"""Time-parameterized One Euro filtering for hand-driven pointers.

A fixed exponential moving average forces one compromise between jitter and lag:
enough smoothing to hide tremor also delays every intentional movement. The One
Euro filter (Casiez, Roussel & Vogel, CHI 2012) removes that compromise by
lowering the cutoff when the signal is slow and raising it when the signal moves
fast. Everything here is pure arithmetic with no camera, GUI or desktop imports.

``dt`` is the elapsed time in seconds since the previous sample. Callers pass the
timestamp delta, so the same settings behave alike at 15, 30 and 60 Hz.
"""

from __future__ import annotations

from math import isfinite, pi

# A stalled or absurd timestamp must not produce an infinite alpha. Clamping the
# sample interval keeps long gaps behaving like a snap instead of a slow crawl.
MAX_INTERVAL = 0.5


def _alpha(cutoff: float, interval: float) -> float:
    """Discrete first-order low-pass coefficient for ``cutoff`` at ``interval``."""
    if cutoff <= 0 or interval <= 0:
        return 1.0
    tau = 1.0 / (2.0 * pi * cutoff)
    return 1.0 / (1.0 + tau / interval)


class OneEuro:
    """Filter one scalar signal; adaptive cutoff follows the filtered derivative."""

    def __init__(self, mincutoff: float = 0.5, beta: float = 0.0, dcutoff: float = 1.0):
        if not isfinite(mincutoff) or mincutoff <= 0:
            raise ValueError("最小截止频率必须为有限正数")
        if not isfinite(beta) or beta < 0:
            raise ValueError("速度系数必须为有限非负数")
        if not isfinite(dcutoff) or dcutoff <= 0:
            raise ValueError("导数截止频率必须为有限正数")
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.reset()

    def reset(self) -> None:
        self._value: float | None = None
        self._derivative = 0.0

    def __call__(self, value: float, interval: float) -> float:
        if not isfinite(value):
            return self._value if self._value is not None else 0.0
        if self._value is None:
            self._value = value
            return value
        if not isfinite(interval) or interval <= 0:
            # Repeated or backwards timestamps must not add motion.
            return self._value
        interval = min(interval, MAX_INTERVAL)
        derivative = (value - self._value) / interval
        self._derivative += _alpha(self.dcutoff, interval) * (derivative - self._derivative)
        cutoff = self.mincutoff + self.beta * abs(self._derivative)
        self._value += _alpha(cutoff, interval) * (value - self._value)
        return self._value


class OneEuro2D:
    """Apply one shared tuning to an (x, y) pair; both axes see the same ``dt``."""

    def __init__(self, mincutoff: float = 0.5, beta: float = 0.0, dcutoff: float = 1.0):
        self._x = OneEuro(mincutoff, beta, dcutoff)
        self._y = OneEuro(mincutoff, beta, dcutoff)

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()

    def __call__(self, x: float, y: float, interval: float) -> tuple[float, float]:
        return self._x(x, interval), self._y(y, interval)
