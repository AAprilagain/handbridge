"""Time-parameterized adaptive filtering for hand-driven pointers.

A fixed exponential moving average forces one compromise between jitter and lag:
enough smoothing to hide tremor also delays every intentional movement. The One
Euro filter (Casiez, Roussel & Vogel, CHI 2012) removes that compromise by
lowering the cutoff when the signal is slow and raising it when the signal moves
fast. Everything here is pure arithmetic with no camera, GUI or desktop imports.

``dt`` is the elapsed time in seconds since the previous sample. Callers pass the
timestamp delta, so the same settings behave alike at 15, 30 and 60 Hz.
"""

from __future__ import annotations

from math import copysign, isfinite, pi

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

    def _update(self, value: float, interval: float, raw: float) -> float:
        gap = value - self._value
        derivative = gap / interval
        self._derivative += _alpha(self.dcutoff, interval) * (derivative - self._derivative)
        cutoff = self.mincutoff + self.beta * abs(self._derivative)
        return self._value + _alpha(cutoff, interval) * gap

    def __call__(self, value: float, interval: float, *, raw: float | None = None) -> float:
        if not isfinite(value):
            return self._value if self._value is not None else 0.0
        if self._value is None:
            self._value = value
            return value
        if not isfinite(interval) or interval <= 0:
            # Repeated or backwards timestamps must not add motion.
            return self._value
        interval = min(interval, MAX_INTERVAL)
        self._value = self._update(value, interval, value if raw is None or not isfinite(raw) else raw)
        return self._value


class OneEuro2D:
    """Apply one shared tuning to an (x, y) pair; both axes see the same ``dt``."""

    def __init__(self, mincutoff: float = 0.5, beta: float = 0.0, dcutoff: float = 1.0):
        self._x = OneEuro(mincutoff, beta, dcutoff)
        self._y = OneEuro(mincutoff, beta, dcutoff)

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()

    def __call__(self, x: float, y: float, interval: float, *,
                 raw: tuple[float, float] | None = None) -> tuple[float, float]:
        rx, ry = raw if raw is not None else (x, y)
        return self._x(x, interval, raw=rx), self._y(y, interval, raw=ry)


class _AdaptiveAxis(OneEuro):
    """Raise bandwidth on sustained displacement or a large immediate move.

    A signed low-pass residual cancels alternating tremor. A separate fast
    path responds to large offsets even when the previous trend points in
    the opposite direction. Both control gain only, never extrapolation.
    """

    def __init__(self, response: float):
        super().__init__(mincutoff=.45 + 2 * response, dcutoff=1.25)
        self._gain = .3 + 2 * response

    def reset(self) -> None:
        super().reset()
        self._trend = 0.
        self._last_raw = None
        self._step = 0.
        self._noise = .002
        self._center = None

    def _update(self, value: float, interval: float, raw: float) -> float:
        gap = value - self._value
        # Estimate jitter before joint smoothing. Otherwise the cleaner tip
        # can make the speed controller amplify the remaining noise.
        step = raw - (self._value if self._last_raw is None else self._last_raw)
        self._last_raw = raw
        # Only count the portion of a step immediately retraced. One
        # reversal after a sustained sweep is a turn, not evidence of tremor.
        reversal = min(abs(step), abs(self._step), .018) if step * self._step < 0 else 0.
        self._step = step
        # Don't let a single delayed frame dominate the motion estimate.
        # The output itself always uses the full elapsed sample interval.
        observation = min(interval, 1 / 24)
        if abs(self._trend) < max(.010, 6 * self._noise) or not reversal:
            self._noise += _alpha(.65, observation) * (reversal - self._noise)
        self._trend += _alpha(self.dcutoff, observation) * (gap - self._trend)
        # Units are fractions of the active screen per axis. The thresholds
        # affect acceleration only: even a sub-pixel correction can settle.
        noise = max(.0005, 2.5 * self._noise)
        motion = max(0., abs(self._trend) - .2 * noise, abs(gap) - 3 * noise)
        # Above 30 Hz the same hand speed produces smaller steps. Normalize
        # them to the 30 Hz reference, capped for near-duplicate timestamps.
        rate = min(2., max(1., (1 / 30) / interval))
        strength = rate * motion / (1.8 * noise + .002)
        cutoff = self.mincutoff + self._gain * min(55., 18. * strength ** 2)
        # When fine motion is smaller than the jitter, use displacement
        # from a slower reference to distinguish travel from tremor. Fade
        # out this correction for large moves and never pass the sample.
        center = self._value if self._center is None else self._center
        self._center = center + _alpha(.35, interval) * (value - center)
        if abs(gap) < 1e-5:
            return value
        travel = min(1., abs(self._value - center) / (noise + .0005))
        fine = max(0., 1 - abs(gap) / (3 * noise))
        # Near the center, damp oscillation. As the hand leaves it, let
        # the signed trend carry fine motion through high-frequency noise.
        bias = travel * self._trend + .6 * (1 - travel) ** 2 * (center - self._value)
        correction = _alpha(4 * self._gain, min(interval, 1 / 30)) * fine * bias
        gain = _alpha(cutoff, interval)
        # Retain at least part of the ordinary update even on a reversal.
        boost = max(-.7 * gain, correction / gap)
        return self._value + min(1., gain + (1 - gain) * boost) * gap


class AdaptivePointer(OneEuro2D):
    """Independent gains keep the other axis steady on a horizontal/vertical sweep."""

    def __init__(self, response: float):
        if not 0 < response <= 1:
            raise ValueError("移动响应必须大于 0 且不超过 1")
        self._x = _AdaptiveAxis(response)
        self._y = _AdaptiveAxis(response)


class LivePointer:
    """Stabilize tiny output steps and compensate only measured live processing time.

    The displayed cursor is separate from the position filter. A lead never
    becomes a new observation and cannot accumulate across frames.
    """

    def __init__(self, response: float):
        self._quiet = (.0026 * (1 - response), .004 * (1 - response))
        self.reset()

    def reset(self):
        self._previous = None
        self._velocity = (0., 0.)
        self._shown = None
        self._center = None

    def update(self, target, filtered, dt, age):
        if not (0 < dt <= .100 and 0 <= age <= .080):
            self.reset()
            return filtered
        if self._previous is None:
            self._previous = target
            self._shown = filtered
            self._center = list(filtered)
            return filtered

        horizon = min(age, dt * .5, .016)
        velocity = tuple((v - p) / dt for v, p in zip(target, self._previous))
        shown = []
        for i, position in enumerate(filtered):
            v, old = velocity[i], self._velocity[i]
            speed = min(abs(v), abs(old))
            drift = position - self._center[i]
            self._center[i] += dt / (.1 + dt) * drift
            # On a clear start, close the filter gap immediately without
            # projecting beyond the observed finger. Ignore isolated tiny steps.
            gap = target[i] - position
            if gap * v > 0 and abs(v) * dt > .018 and v * old <= 0:
                position += gap * min(.8, (abs(v) * dt - .018) * 50)
            # Require two consistent steps. Cut the lead immediately on
            # reversal or deceleration, and limit it to 1.2% of an axis.
            if (v * old > 0 and speed > .08 and abs(v) >= .55 * abs(old)
                    and drift * v > 0 and abs(drift) > 2 * self._quiet[i]):
                confidence = min(1., (speed - .08) / .12)
                # Tracking frames can be several ms faster than search frames.
                # Account for residual filter lag, then extrapolate with the
                # current velocity, limiting the effect of a sudden speed spike.
                catch_up = min(abs(gap), .006 * speed) if gap * v > 0 else 0.
                rate = min(abs(v), 1.2 * speed)
                lead = min(.012, (catch_up + horizon * rate) * confidence)
                position += copysign(lead, v)
            elif max(abs(v), abs(old)) < .12 or v * old < 0 or abs(drift) < 2 * self._quiet[i]:
                # Suppress tremor near rest. Fade the band out over two
                # radii and allow sub-pixel adjustments to settle over time.
                delta = position - self._shown[i]
                radius = self._quiet[i]
                if radius > 0 and abs(delta) < 2 * radius:
                    # Even slow micro-adjustments leave a sustained displacement
                    # relative to the 100 ms reference. Release the quiet band.
                    travel = abs(drift) / radius - .8 if delta * drift > 0 else 0.
                    follow = min(1., max(dt / (.26 + dt), abs(delta) / radius - 1, travel))
                    position = self._shown[i] + delta * follow
            shown.append(max(0., min(1., position)))
        self._previous = target
        self._velocity = velocity
        self._shown = tuple(shown)
        return self._shown
