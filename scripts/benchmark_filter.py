"""Alternative output filter for the camera benchmarks only.

Keep this predictor out of production. It replaces the motion lead for an
offline comparison rather than applying two predictions to one movement.
"""

from math import copysign

from handbridge.recognition import GestureRecognizer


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


class BenchmarkRecognizer(GestureRecognizer):
    """Compare a sensor-age prediction with the filtered point on the same input."""

    def reset(self):
        super().reset()
        self._live_pointer = LivePointer(self.config.smoothing)
        self._frame_age = None

    def _predict_cursor(self, raw, filtered, timestamp, dt):
        if self._frame_age is None:
            return filtered
        return self._live_pointer.update(raw, filtered, dt, self._frame_age)

    def process(self, sample, *, frame_age=None):
        self._frame_age = frame_age
        result = super().process(sample)
        if result.gesture != "move":
            self._live_pointer.reset()
        return result
