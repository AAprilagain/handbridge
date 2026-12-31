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

from collections import deque
from dataclasses import dataclass
from math import cos, isfinite, pi, sqrt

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


@dataclass(frozen=True)
class PointingTuning:
    """Webcam parameters, in normalized axis units and seconds."""

    rest_cutoff_ratio: float = .21
    rest_beta_ratio: float = .60
    rest_recovery: float = .025
    hold_ratio: float = .7


class _PointingAxis:
    """Adaptive Pointing (König et al., INTERACT 2009), adapted to a webcam.

    The paper uses a laser pointer. Here a fast 1€ stage removes landmark
    noise. All positions are fractions of one screen axis and times in seconds.
    """

    def __init__(self, response: float, tuning: PointingTuning, edge_assist: bool):
        self.edge_assist = edge_assist
        self.tuning = tuning
        self.cutoff = 1.8 + 6. * response
        self.beta = 5. + 80. * response
        self.motion = OneEuro(self.cutoff, self.beta)
        self.scale = 1.35 - response
        self.history = deque(maxlen=24)
        self.reset()

    def reset(self):
        self.motion.reset()
        self.history.clear()
        self.elapsed = 0.
        self.output = None
        self.noise = 0.

    @staticmethod
    def _unit(value: float, low: float, high: float) -> float:
        return min(1., max(0., (value - low) / (high - low)))

    def __call__(self, raw: float, dt: float) -> float:
        if not isfinite(raw):
            return self.output if self.output is not None else 0.
        if self.output is not None and (not isfinite(dt) or dt <= 0):
            return self.output
        raw = min(1., max(0., raw))
        if raw <= 1e-9 or raw >= 1 - 1e-9:
            raw = float(raw > .5)
            self.reset()
        elif dt > .25:
            self.reset()
        if self.output is None:
            self.output = self.motion(raw, dt)
            self.history.append((0., raw, raw))
            return raw

        self.elapsed += dt
        while len(self.history) > 4 and self.elapsed - self.history[0][0] > .18:
            self.history.popleft()
        # The extra distance beyond the net displacement comes from reversals.
        # A steady adjustment, however small, does not add to this estimate.
        travel = 0.
        last = raw
        for _, _, point in reversed(self.history):
            travel += abs(last - point)
            last = point
        excess = max(0., travel - abs(raw - last)) / len(self.history)
        self.noise += dt / (.085 + dt) * (excess - self.noise)
        noise = self._unit(self.noise, 0., .0016)
        # Open the bandwidth for sustained motion, even after a noisy hold.
        progress = abs(self.history[-1][1] - self.history[0][1])
        noise *= 1. - self._unit(progress, .004, .012)
        # Let a decisive stroke break out of a noisy hold on its first
        # sample. Velocity alone would also amplify tiny high-FPS jitter.
        lag = abs(raw - self.output) / self.scale
        rush = self._unit(lag / dt, .32, .95) * self._unit(lag, .010, .024)
        noise *= 1. - rush
        self.motion.mincutoff = self.cutoff * (1 - (1 - self.tuning.rest_cutoff_ratio) * noise)
        self.motion.beta = self.beta * (1 - (1 - self.tuning.rest_beta_ratio) * noise)
        self.motion.mincutoff += 4. * rush
        self.motion.beta *= 1. + .65 * rush
        motion = self.motion(raw, dt)
        step = motion - self.history[-1][1]
        offset = motion - self.output
        # König et al., §2.1. Use 180 ms, retaining at least four prior
        # samples at low frame rates. Limit gain to 1 on a desktop.
        spread = sum(abs(motion - x) for _, x, _ in self.history) / len(self.history)
        speed = self._unit(abs(step) / (dt * self.scale), .025, .25)
        distance = self._unit(abs(offset) / self.scale, .002, .012)
        dwell = self._unit(spread / self.scale, .002, .013)
        mix = max(rush, dwell * max(speed, distance))
        gain = .08 + .92 * (1. - cos(pi * mix)) / 2.
        candidate = self.output + gain * step

        # A purely relative gain can leave a permanent offset on an absolute
        # desktop. Recover it quickly during deliberate motion, slowly when
        # the raw fingertip keeps changing direction around the same point.
        # ScreenEdge maps much of the outer strip at 1/3 gain. Convert
        # the local speed back before deciding whether the hand is resting.
        edge = 0.
        if self.edge_assist:
            edge = 1. - self._unit(min(raw, 1. - raw), .035, .10)
        duration = max(dt, self.elapsed - self.history[0][0])
        window_speed = (1. + 2 * edge) * travel / duration
        steady = max(0., 1. - window_speed / .075) * min(1., self.noise / .00035)
        tau = self.scale * (.005 + self.tuning.rest_recovery * noise + .155 * steady + .03 * edge)
        recovery = mix + (1. - mix) * dt / (dt + tau)
        delta = candidate + recovery * (motion - candidate) - self.output
        band = min(.003, self.noise * self.tuning.hold_ratio)
        radius = self.scale * band * (1. - mix) * recovery
        self.output += delta - max(-radius, min(radius, delta))
        if abs(raw - self.output) < 1e-7:
            self.output = raw
        self.output = max(0., min(1., self.output))
        self.history.append((self.elapsed, motion, raw))
        return self.output


class AdaptivePointer:
    """Filter axes separately so a horizontal sweep cannot amplify vertical shake."""

    def __init__(self, response: float, *, edge_assist: bool = False,
                 tuning: PointingTuning = PointingTuning()):
        if not 0 < response <= 1:
            raise ValueError("移动响应必须大于 0 且不超过 1")
        self.x = _PointingAxis(response, tuning, edge_assist)
        self.y = _PointingAxis(response, tuning, edge_assist)

    def reset(self):
        self.x.reset()
        self.y.reset()

    def __call__(self, x: float, y: float, dt: float) -> tuple[float, float]:
        return self.x(x, dt), self.y(y, dt)


class MotionLead:
    """Compensate part of the camera delay only on sustained, fast strokes.

    Positions are filtered, unpredicted samples. Never feed the projected
    position back to the filter. A turn, slow-down or interrupted track must
    be able to stop the projection immediately.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = None
        self._velocity = (0., 0.)
        self._time = 0.

    def __call__(self, point, timestamp):
        previous, self._previous = self._previous, point
        dt = timestamp - self._time
        self._time = timestamp
        if previous is None or not 0 < dt <= .10:
            self._velocity = (0., 0.)
            return point
        velocity = tuple((x - old) / dt for x, old in zip(point, previous))
        out = []
        for x, v, last in zip(point, velocity, self._velocity):
            speed = min(abs(v), abs(last)) if v * last > 0 else 0.
            strength = min(1., max(0., (speed - .15) / .50))
            # With less lag in the main filter a long prediction overshoots
            # small targets. Withdraw it as soon as the axis decelerates.
            reference = max(1e-9, min(1., abs(last)))
            braking = min(1., max(0., (abs(v) / reference - .35) / .40))
            strength *= braking
            advance = min(.009, speed * min(.012, .38 * dt), .5 * min(x, 1. - x))
            out.append(x + (advance if v > 0 else -advance) * strength)
        self._velocity = velocity
        return tuple(out)


class ScreenEdge:
    """More precise motion at the sides, with a short return after overshooting."""

    def __init__(self, axis_aspect: float = 1.):
        # A normalized step covers more pixels on the longer monitor axis.
        # Move its gain towards that of the short axis with a geometric mean.
        # Keep at least 1/5 gain on ultrawide displays.
        self._extra_precision = (1. - max(.6, 1. / sqrt(max(1., axis_aspect)))) / 3.
        self.reset()

    def reset(self):
        self.far_side = None
        self.peak = 0.
        self.inward = -1.

    @staticmethod
    def precision(distance, extra=0.):
        # Keep the last strip and centre linear. Use one third gain near
        # the edge, tapering the extra long-axis precision away earlier.
        s = min(1., max(0., (.25 - distance) / (.25 - .08)))
        u = min(1., max(0., (.18 - distance) / (.18 - .10)))
        reduction = (2 / 3) * s * s * (3 - 2 * s) + extra * u * u * (3 - 2 * u)
        return max(0., distance - max(0., distance - .012) * reduction)

    def __call__(self, position):
        far = position > .5
        distance = 1. - position if far else position
        if self.far_side != far or distance >= .25:
            self.reset()
            self.far_side = far
        result = self.precision(distance, self._extra_precision)
        # Normal motion up to the dashed guide always lands on the edge.
        # After *deep* overshoot, absorb tremor, then let the user steer
        # inward before the fingertip travels all the way back to the box.
        if distance < -self.peak:
            self.peak, self.inward = -distance, distance
        if self.peak > .10:
            self.inward = max(self.inward, distance)
            travel = max(0., min(1., (distance + self.peak - .02) / (self.peak - .02)))
            retreat = max(0., self.inward - distance - .01)
            # Clear the extra travel on an intentional turn back toward the
            # edge. Fade it out in the interior, without shifting the centre.
            if retreat >= .035 or result >= .12:
                self.reset()
            else:
                result += (.035 - retreat) * travel * (1. - result / .12)
        return 1. - result if far else result


class PointerFilter:
    """One Euro plus a per-axis hold band learned from direction reversals.

    Only alternating steps contribute to the noise estimate. A slow straight
    move therefore shrinks the band, and horizontal travel cannot amplify
    vertical tremor. All distances are fractions of the mapped screen.
    """

    def __init__(self, mincutoff: float, beta: float, smoothing: float):
        self.axes = (OneEuro(mincutoff, beta), OneEuro(mincutoff, beta))
        self.mincutoff = mincutoff
        self.strength = 1.0 - smoothing
        self.reset()

    def reset(self):
        for axis in self.axes:
            axis.reset()
        self.previous = self.output = None
        self.step = [0., 0.]
        self.noise = [0., 0.]

    def __call__(self, x: float, y: float, dt: float) -> tuple[float, float]:
        raw = x, y
        if self.previous is None:
            for axis, value in zip(self.axes, raw):
                axis(value, dt)
            self.previous = self.output = raw
            return raw
        out = []
        for i, axis in enumerate(self.axes):
            if raw[i] <= 1e-9 or raw[i] >= 1 - 1e-9:
                # Reaching a boundary must reach the actual edge now. Reset
                # this axis only, so sliding along it keeps normal filtering.
                axis.reset()
                self.noise[i] = self.step[i] = 0.
                out.append(axis(float(raw[i] > .5), dt))
                continue
            step = raw[i] - self.previous[i]
            reversal = min(abs(step), abs(self.step[i]), .015) if step * self.step[i] < 0 else 0.
            self.step[i] = step
            # Rise quickly on a reversal; decay when movement is consistent.
            tau = .045 if reversal > self.noise[i] else .115
            self.noise[i] += dt / (tau + dt) * (reversal - self.noise[i])
            radius = min(.009, self.noise[i] * 1.6) * self.strength
            # Use the full low-speed response for steady micro-adjustments.
            axis.mincutoff = self.mincutoff * (1 - .6 * min(1., radius / .0015))
            filtered = axis(raw[i], dt)
            delta = filtered - self.output[i]
            # Slide continuously out of the hold band. Large steps pass freely.
            radius *= max(0., 1. - abs(delta) / .018)
            value = filtered - max(-radius, min(radius, delta))
            # Finish a settled step at its exact target even at low frame rates.
            out.append(raw[i] if abs(raw[i] - value) < 1e-7 else value)
        self.previous = raw
        self.output = out[0], out[1]
        return self.output
