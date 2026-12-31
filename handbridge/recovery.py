"""Continuous cursor control when a closed hand opens again.

The screen point that was selected stays fixed while the index unfolds.
Once the fingertip is usable, its new position is the origin for small
movements. Only hand travel, never a timeout, removes that offset.
"""

from math import dist, hypot

from .pinch import palm_center

# Seconds. These bound how long to watch the hand shape, never how long
# to keep an offset when the user is motionless.
SETTLE_TIME = .14
MAX_SETTLE_TIME = .32
MAX_INCOMING_TIME = .24
# Screen units of excursion before recentering. Smaller motions still
# move the cursor one-to-one, including fine target corrections.
RECENTER_SLACK = .018


def _smooth(value):
    x = max(0., min(1., value))
    return x * x * (3. - 2. * x)


class PointerRebase:
    """Separate finger extension from steering after a tap, drag or fist."""

    def __init__(self, anchor, movement_rect, previous_palm=None, *, click_open=None):
        self.anchor = anchor
        self.previous_palm = previous_palm
        self.incoming = None
        left, top, right, bottom = movement_rect
        self.corner = left, top
        self.size = right - left, bottom - top
        self.start = None
        self.offset = None
        self.done = False
        self.click_open = click_open
        self._precision = 0.
        # Fine control must blend out before any edge can be reached.
        self._radius = min(.16, *anchor, 1. - anchor[0], 1. - anchor[1])

    @property
    def settling(self):
        return self.offset is None

    def _follow(self, raw, unbounded):
        # The camera may still see the tip beyond the mapped rectangle.
        # Count additional outward motion to keep all four edges reachable.
        outside = tuple(min(0., u - min(0., old)) + max(0., u - max(1., old))
                        for u, old in zip(unbounded, self.origin))
        point = tuple(r + o for r, o in zip(raw, outside))
        travel = dist(point, self.reference)
        # Track a point a little behind the tip. Bounded alternating noise
        # cannot consume the offset. A real stroke retires both coordinates,
        # even if a vertical offset is followed by a horizontal stroke.
        if travel > RECENTER_SLACK:
            direction = tuple((p - r) / travel for p, r in zip(point, self.reference))
            self.reference = tuple(p - d * RECENTER_SLACK for p, d in zip(point, direction))
            length = hypot(*self.offset)
            alignment = sum(o * v for o, v in zip(self.offset, direction)) / length
            # Keep positive gain while moving toward the anchor.
            pay = (travel - RECENTER_SLACK) * (.7 - .25 * alignment)
            weight = max(0., 1. - pay / length)
            self.offset = tuple(o * weight for o in self.offset)
            self.done = weight == 0.
        position = tuple(p + o for p, o in zip(point, self.offset))
        if not self._precision:
            return position
        # While the hand is barely open after a click, the last few degrees
        # of finger extension can look like a second small pointing stroke.
        # Attenuate small excursions from the selected point, continuously
        # returning to normal gain as the hand travels or the offset retires.
        excursion = dist(position, self.anchor)
        if excursion >= self._radius or self.done:
            self._precision = 0.
            return position
        gain = self._precision * _smooth((1. - excursion / self._radius) / .75)
        gain *= _smooth(hypot(*self.offset) / .025)
        return tuple(p + gain * (a - p) for p, a in zip(position, self.anchor))

    def _observe(self, time, palm, tip, local, gap):
        self.first_time = time
        self.stable_since = time
        self.palm, self.tip = palm, tip
        self.local, self.gap = local, gap

    def _set_origin(self, raw, unbounded, gap):
        self.origin = unbounded
        self.reference = raw
        self.offset = tuple(a - v for a, v in zip(self.anchor, raw))
        self.done = hypot(*self.offset) < 1e-7
        if self.click_open is not None:
            # Decide once, after extension. Gap noise must never modulate
            # gain on a stationary hand or pull the cursor back on a timer.
            self._precision = (2. / 3.) * _smooth((1.25 - gap / self.click_open) / .125)

    def update(self, points, raw, time, dt, scale, gap, *, tip=None):
        if tip is None:
            tip = points[8].x, points[8].y
        unbounded = tuple((v - a) / w for v, a, w in zip(tip, self.corner, self.size))
        if self.offset is not None:
            return self._follow(raw, unbounded)

        palm = palm_center(points)
        local = tuple(v - p for v, p in zip(tip, palm))
        if self.start is None:
            self.start = time
            self._observe(time, palm, tip, local, gap)
            self.first = raw, unbounded
            self.previous = self.first
            # A large, matching displacement of the palm and mapped tip
            # between release and the first pointer is genuine translation.
            if self.previous_palm is not None and 0 < dt <= .1:
                pan = tuple(p - q for p, q in zip(palm, self.previous_palm))
                move = tuple((v - a) * w for v, a, w in zip(raw, self.anchor, self.size))
                travel = hypot(*pan)
                self.done = travel > .1 * scale and dist(move, pan) < .25 * travel
                if travel > max(.035, dt) * scale:
                    self.incoming = tuple(v / travel for v in pan)
            return self.anchor

        # A moving palm and index travelling together can steer immediately.
        # A straightening finger alone must not pull the pointer with it.
        previous = self.previous
        self.previous = raw, unbounded
        pan = tuple(v - p for v, p in zip(palm, self.palm))
        reach = tuple(v - t for v, t in zip(tip, self.tip))
        travel = hypot(*pan)
        length = hypot(*reach)
        aligned = sum(a * b for a, b in zip(pan, reach)) > .75 * travel * length
        # A quick sweep can rotate the hand as well as translate it.
        # Do not sit out a large, aligned stroke while the gap is changing.
        sweep = aligned and travel > .10 * scale and length > max(.17 * scale, 1.6 * travel)
        if not sweep and self.incoming is not None:
            # The hand was already in motion while the fingers were closed.
            # Ignore only that continuing stroke, until it slows or turns.
            along = sum(a * b for a, b in zip(pan, self.incoming))
            if time - self.start < MAX_INCOMING_TIME and along > .65 * scale * dt:
                self._observe(time, palm, tip, local, gap)
                self.first = raw, unbounded
                return self.anchor
            self.incoming = None
        if dist(local, self.local) > .045 * scale or abs(gap - self.gap) > .055:
            self.stable_since = time
            self.local, self.gap = local, gap
        settled = time - self.stable_since >= SETTLE_TIME
        # Count small, coherent translations too once extension has stopped.
        rigid = dist(reach, pan) < .55 * travel
        if sweep or (rigid and travel > (.02 if settled else .06) * scale):
            # A late rotating sweep can include many frames of unfolding.
            # Replay only its latest step. A rigid translation still keeps
            # the full distance, including deliberate slow adjustments.
            # An incoming movement may have replaced the first sample.
            # Measure its age from that replacement, not the initial release.
            late_turn = sweep and not rigid and time - self.first_time > .10
            origin = previous if late_turn else self.first
            self._set_origin(*origin, gap)
            return raw if self.done else self._follow(raw, unbounded)
        if settled or time - self.start >= MAX_SETTLE_TIME:
            self._set_origin(raw, unbounded, gap)
        return self.anchor
