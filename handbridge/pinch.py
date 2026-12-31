"""Estimate pre-pinch aim and distinguish a held click from an intentional drag."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import dist, hypot
from statistics import median

from .models import Landmark

HISTORY_SECONDS = .20
MAX_SAMPLE_GAP = .10
MAX_PALM_TRAVEL = .09


@dataclass(frozen=True)
class _Aim:
    time: float
    cursor: tuple[float, float]
    palm: tuple[float, float]
    tip: Landmark
    thumb: Landmark
    gap: float
    scale: float
    axis: tuple[float, float, float]
    fingers: float


def _axis(points):
    wrist, knuckle = points[0], points[9]
    vector = knuckle.x - wrist.x, knuckle.y - wrist.y, knuckle.z - wrist.z
    length = max(1e-8, hypot(*vector))
    return tuple(v / length for v in vector)


def _other_fingers(points, scale):
    wrist = points[0]
    return sum(hypot(p.x - wrist.x, p.y - wrist.y, p.z - wrist.z)
               for p in (points[12], points[16], points[20])) / (3 * scale)


def _local_tip(tip, palm, scale):
    return (tip.x - palm[0]) / scale, (tip.y - palm[1]) / scale


def _convergence(mark, points, palm, scale):
    """Travel of each fingertip along the old tip-to-tip line in palm units."""
    tip = _local_tip(mark.tip, mark.palm, mark.scale)
    thumb = _local_tip(mark.thumb, mark.palm, mark.scale)
    length = dist(thumb, tip)
    if length < .08:
        return 0., 0.
    direction = tuple((a - b) / length for a, b in zip(thumb, tip))

    def along(start, end):
        return sum(d * (b - a) for d, a, b in zip(direction, start, end))

    return (along(tip, _local_tip(points[8], palm, scale)),
            along(_local_tip(points[4], palm, scale), thumb))


@dataclass
class TapCandidate:
    """A possible short tap. Never owns a mouse button or starts a drag."""

    start: float
    cursor: tuple[float, float]
    palm: tuple[float, float]
    scale: float
    axis: tuple[float, float, float]
    minimum: float
    near_frames: int = 1
    released: int = 0

    def continuous(self, points, scale):
        return (dist(palm_center(points), self.palm) < .24 * self.scale
                and abs(scale - self.scale) < .22 * self.scale
                and dist(_axis(points), self.axis) < .55)


def palm_center(points):
    # The wrist and finger bases follow the hand without following the pinch.
    roots = (points[0], points[5], points[9], points[13], points[17])
    return sum(p.x for p in roots) / 5, sum(p.y for p in roots) / 5


@dataclass
class PinchRelease:
    """Keep the first opening time separate from evidence confirming it."""

    MAX_PAIR_GAP = .08

    start: float
    first_gap: float
    frames: int = 0
    sparse: bool = False

    def allows_partial(self, time):
        # Two borderline observations can support the original opening.
        # Do not accumulate sub-threshold evidence across repeated bounces.
        return not self.sparse and self.frames < 3 and time - self.start <= .20

    def observe(self, time, gap, config, *, near, side):
        self.frames += 1
        tolerance = .05 * (config.pinch_open - config.pinch_close)
        if self.frames == 2 and config.adaptive_pointer and not side:
            # Two marginal readings more than one normal 15 Hz interval
            # apart can hide a reclosure. Require a third actual opening.
            self.sparse = (time - self.start > self.MAX_PAIR_GAP
                           and max(self.first_gap, gap) <= config.pinch_open + tolerance)
        if self.frames < config.pinch_confirm:
            return False
        if self.sparse:
            return self.frames >= 3 and gap > config.pinch_open
        if near:
            return self.frames >= 3 and gap >= config.pinch_open - tolerance
        return not side or self.frames >= 2


class RelaxedPointing:
    """Recover steering when a discarded hold ends in a half-open pointer."""

    def __init__(self, points, cursor):
        self._marks = self._positions(points)
        self._anchor = self._position = cursor
        self.pointing_since = None
        self.started = None

    @staticmethod
    def _positions(points):
        tips = (points[4].x + points[8].x) / 2, (points[4].y + points[8].y) / 2
        return palm_center(points), (points[0].x, points[0].y), tips

    def position(self, points, rect, dt):
        # Only restore movement supported by all three references on each
        # axis. A tip bending on its own contributes no movement.
        changes = [(x - x0, y - y0) for (x, y), (x0, y0)
                   in zip(self._positions(points), self._marks)]
        shared = [max(0., min(axis)) + min(0., max(axis)) for axis in zip(*changes)]
        left, top, right, bottom = rect
        delta = shared[0] / (right - left), shared[1] / (bottom - top)
        # Bound both total displacement and catch-up speed. Never teleport
        # to the extended fingertip or run a timed fade back to it.
        weight = .06 / max(.06, hypot(*delta))
        goal = tuple(a + weight * d for a, d in zip(self._anchor, delta))
        # Keep recovery moving on slower cameras, but never catch up by more
        # than 2.5% of the mapped range in a single frame after a gap.
        step = min(1., .5 * min(dt, .05) / max(1e-9, dist(goal, self._position)))
        self._position = tuple(p + step * (g - p) for p, g in zip(self._position, goal))
        return self._position


@dataclass(frozen=True)
class _Grip:
    time: float
    palm: tuple[float, float]
    wrist: tuple[float, float]
    support: tuple[float, float]
    scale: float
    gap: float


class DragIntent:
    """Check coherent whole-hand travel after a deliberate grip."""

    WINDOW = .30
    MIN_TRAVEL = .10  # In palm lengths, independent of screen size / cursor gain.
    RELEASE_WINDOW = .13

    def __init__(self, close: float, opened: float):
        self._history: deque[_Grip] = deque(maxlen=48)
        self._close = close
        self._release_rise = min(.06, max(.025, .25 * (opened - close)))
        self.folded = False

    def reset(self):
        self._history.clear()
        self.folded = False

    def try_fold(self, time):
        """A fist can continue an armed pinch but can never arm one by itself."""
        # Before the configured hold elapses, origin() keeps at most one
        # sample. A near miss, opening or interruption also clears history.
        if (self.folded or len(self._history) < 2
                or time - self._history[-1].time > MAX_SAMPLE_GAP + 1e-9
                or not any(g.gap <= self._close and time - g.time <= self.WINDOW
                           for g in self._history)):
            return
        self.folded = True
        # Folding moves the tips. Require fresh translation of the wrist
        # and knuckles before issuing mouse-down, with no click fallback.
        self._history.clear()

    def opening_onset(self, timestamp, gap):
        """Trace a clear, gradual opening back to its last tight grip."""
        time, previous = timestamp, gap
        steps = 0
        for mark in reversed(self._history):
            if (timestamp - mark.time > .25 or time - mark.time > MAX_SAMPLE_GAP + 1e-9
                    or previous <= mark.gap):
                break
            time, previous = mark.time, mark.gap
            steps += 1
        if (steps >= 2 and timestamp - time >= .045 and previous <= self._close
                and gap - previous >= 2 * self._release_rise):
            return time
        return timestamp

    def origin(self, timestamp, points, scale, midpoint, gap, ready) -> tuple[float, float] | None:
        """Return the palm position at the motion threshold, or None while waiting."""
        history = self._history
        # Keep just one sample before arming. Motion during the initial
        # closure cannot count, nor can a step across a tracking gap.
        if not ready or (history and timestamp - history[-1].time > MAX_SAMPLE_GAP + 1e-9):
            history.clear()
        while history and timestamp - history[0].time > self.WINDOW + 1e-9:
            history.popleft()
        wrist = points[0].x, points[0].y
        palm = palm_center(points)
        support = midpoint
        if self.folded:
            # The four MCPs move together even when the tips are occluded.
            support = tuple((5 * p - w) / 4 for p, w in zip(palm, wrist))
        now = _Grip(timestamp, palm, wrist, support, scale, gap)
        history.append(now)
        if len(history) < 4:
            return None

        first = history[0]
        dx, dy = now.palm[0] - first.palm[0], now.palm[1] - first.palm[1]
        travel = hypot(dx, dy)
        threshold = self.MIN_TRAVEL * max(scale, first.scale)
        if travel <= threshold:
            return None

        # A hand withdrawing during release can pass every translation
        # check while the fingers are still below the open threshold.
        if not self.folded:
            recent_min = min(g.gap for g in history if timestamp - g.time <= self.RELEASE_WINDOW)
            if gap - recent_min >= self._release_rise - 1e-9:
                return None

        def along(a, b):
            return ((b[0] - a[0]) * dx + (b[1] - a[1]) * dy) / travel

        # A second, independent pair must support the displacement. This
        # rejects a bad landmark frame at *either* end of the window.
        inner = along(history[1].palm, history[-2].palm)
        shared = min(along(first.wrist, now.wrist), along(first.support, now.support))
        if inner < .25 * travel or shared < .5 * travel:
            return None

        # At low frame rates a whole short stroke can finish by the frame
        # that confirms intent. Preserve travel beyond the dead zone, capped
        # by the displacement shared by all three measurements.
        fraction = min(travel - threshold, shared) / travel
        return now.palm[0] - dx * fraction, now.palm[1] - dy * fraction


@dataclass
class PalmDrag:
    """A confirmed drag belongs to the palm until the index extends again."""

    palm: tuple[float, float]
    position: tuple[float, float]
    opening: bool = False

    def released(self, extended, gap, config):
        # A straight-looking index is common in side-on pinches. Conversely,
        # an occluded thumb can appear far from a *folded* index in a fist.
        if not extended or gap <= config.pinch_open:
            self.opening = False
            return False
        # Drop promptly on a clear release. A single sample barely crossing
        # the open threshold is often a tracking fluctuation during travel.
        margin = min(.08, .4 * (config.pinch_open - config.pinch_close))
        # Consecutive observations also work on low-frame-rate cameras.
        if gap >= config.pinch_open + margin or self.opening:
            return True
        self.opening = True
        return False

    def move(self, points, rect):
        # No fingertip participates in translation. Integrate the *unfiltered*
        # palm displacement so that flexing a finger cannot move the window.
        # Discard overshoot at the edges to follow reversals immediately.
        left, top, right, bottom = rect
        current = palm_center(points)
        self.position = tuple(
            max(0., min(1., pos + (new - old) / span))
            for pos, new, old, span in zip(self.position, current, self.palm,
                                           (right - left, bottom - top))
        )
        self.palm = current
        return self.position


class PinchAnchor:
    """Detect finger flexion before the contact threshold is reached.

    Estimate the part of the index motion that is not shared by the palm.
    It must point toward the thumb as the thumb/index distance contracts.
    Store the actual displayed position from before that motion, so restoring
    it also works at non-linear screen edges. This never generates a click.
    """

    def __init__(self):
        self._aims: deque[_Aim] = deque(maxlen=24)
        self.reset()

    def reset(self):
        self._aims.clear()
        self._last_seen = None
        self._clear_bend(float("-inf"))

    def _clear_bend(self, time):
        # Only the inferred onset has expired. Two recent pointer samples
        # may still supply evidence of tip convergence for a brief tap.
        self._valid_since = time
        self._holding: _Aim | None = None
        self._since = None
        self._confirmed = False
        self._minimum = float("inf")

    def _advance(self, time):
        if self._last_seen is not None and not 0 <= time - self._last_seen <= MAX_SAMPLE_GAP + 1e-9:
            self.reset()
        self._last_seen = time

    def remember(self, time, cursor, points, scale, gap):
        self._advance(time)
        self._aims.append(_Aim(time, cursor, palm_center(points), points[8], points[4], gap,
                               scale, _axis(points), _other_fingers(points, scale)))

    def translating(self, time, points, scale):
        """Is the index still travelling with the palm during a pointing stroke?"""
        palm = palm_center(points)
        tip = points[8]
        for mark in reversed(self._aims):
            elapsed = time - mark.time
            if elapsed > MAX_SAMPLE_GAP + 1e-9:
                break
            dx, dy = palm[0] - mark.palm[0], palm[1] - mark.palm[1]
            travel = hypot(dx, dy)
            if travel < max(.03, .55 * elapsed) * max(mark.scale, scale):
                continue
            tx, ty = tip.x - mark.tip.x, tip.y - mark.tip.y
            # Ignore tracking noise and finger flexion across a moving palm.
            along = (tx * dx + ty * dy) / travel
            return along >= max(.5 * travel, .75 * hypot(tx, ty))
        return False

    def steering_tip(self, time, points, scale):
        """Bridge one unsupported index jump without filtering contact geometry."""
        tip, thumb = points[8], points[4]
        measured = tip.x, tip.y
        if len(self._aims) < 2:
            return measured
        previous, last = self._aims[-2], self._aims[-1]
        dt, prior = time - last.time, last.time - previous.time
        if not (0 < dt <= .065 and 0 < prior <= .08):
            return measured
        x, y = palm_center(points)
        dx, dy = x - last.palm[0], y - last.palm[1]
        # A fast hand stroke has support from the palm or thumb. Don't
        # clip it merely because the raw screen displacement is large.
        if max(hypot(dx, dy), hypot(thumb.x - last.thumb.x, thumb.y - last.thumb.y)) > .06 * scale:
            return measured
        residual = hypot(tip.x - last.tip.x - dx, tip.y - last.tip.y - dy)
        if residual < max(.09, 2 * dt) * scale:
            return measured
        vx = last.tip.x - previous.tip.x - (last.palm[0] - previous.palm[0])
        vy = last.tip.y - previous.tip.y - (last.palm[1] - previous.palm[1])
        # History contains *observations*, not predictions. The next frame
        # follows a sustained finger stroke or a return without a second veto.
        if hypot(vx, vy) > .045 * scale:
            return measured
        step = min(1., dt / prior)
        return last.tip.x + dx + vx * step, last.tip.y + dy + vy * step

    def _stable_position(self, mark):
        # Vote only within the last stationary cluster *before* flexion.
        # Never average a sweep, a corner approach or a previous target.
        cluster = []
        for item in reversed(self._aims):
            if item.time > mark.time:
                continue
            if (mark.time - item.time > .11 or dist(mark.cursor, item.cursor) > .009
                    or dist(mark.palm, item.palm) > .06 * mark.scale
                    or dist(mark.axis, item.axis) > .18):
                break
            cluster.append(item)
        if len(cluster) < 3 or mark.time - cluster[-1].time < .045:
            return mark.cursor
        steps = [dist(a.cursor, b.cursor) for a, b in zip(cluster, cluster[1:])]
        net = dist(mark.cursor, cluster[-1].cursor)
        if net > .003 and net > .8 * sum(steps) and sum(s > .001 for s in steps) >= 2:
            return mark.cursor
        return tuple(median(axis) for axis in zip(*(s.cursor for s in cluster)))

    def candidate(self, time, points, scale, gap):
        """Check a two-tip approach in palm units for ambiguous short taps.

        Require a preceding open pointer, opposite motion of *both* tips,
        and a quiet hand. A global contraction or rotation is a veto. The
        recognizer must still verify contact duration and a clear rebound.
        """
        if len(self._aims) < 2 or time - self._aims[-1].time > .25:
            return None
        mark, previous = self._aims[-1], self._aims[-2]
        if (mark.time - previous.time > MAX_SAMPLE_GAP or mark.gap < .85
                or mark.gap - gap < .50 or dist(mark.cursor, previous.cursor) > .022):
            return None
        palm = palm_center(points)
        axis = _axis(points)
        if (dist(mark.palm, palm) > .16 * scale or abs(scale - mark.scale) > .2 * mark.scale
                or dist(mark.axis, axis) > .48
                or mark.fingers - _other_fingers(points, scale) > .22):
            return None
        if hypot(mark.thumb.x - mark.tip.x, mark.thumb.y - mark.tip.y) < .45 * mark.scale:
            return None
        index_in, thumb_in = _convergence(mark, points, palm, scale)
        if index_in < .10 or thumb_in < .13:
            return None
        return TapCandidate(time, self._stable_position(mark), palm, scale, axis, gap)

    def _follow(self, gap, points, palm, scale):
        # Remember the early bend but keep tracking while the fingers are
        # still well apart. Small changes during a sweep must not grab aim.
        self._minimum = min(self._minimum, gap)
        # Above the relaxed pointing threshold, only simultaneous motion
        # of both tips can justify overriding the current pointer.
        if gap <= .45:
            self._confirmed = True
        elif not self._confirmed and dist(palm, self._holding.palm) < .045 * scale:
            index_in, thumb_in = _convergence(self._holding, points, palm, scale)
            self._confirmed = index_in > .04 and thumb_in > .045
        return self._stable_position(self._holding) if self._confirmed else None

    def position(self, time, points, scale, gap):
        self._advance(time)
        if not self._aims:
            return None
        palm = palm_center(points)
        axis = _axis(points)
        if self._holding is not None:
            mark = self._holding
            # A tentative mark cannot be promoted after its history expires.
            # Otherwise a long downward stroke can snap back several hundred pixels.
            if (time - self._since > .25 or gap > self._minimum + .07
                    or (not self._confirmed and time - mark.time > HISTORY_SECONDS)
                    or dist(axis, mark.axis) > .35
                    or abs(scale - mark.scale) > .22 * mark.scale
                    or hypot(palm[0] - mark.palm[0], palm[1] - mark.palm[1]) > MAX_PALM_TRAVEL * scale):
                self._clear_bend(time)
                return None
            return self._follow(gap, points, palm, scale)
        if time - self._aims[-1].time > MAX_SAMPLE_GAP + 1e-9 or gap > 1.10:
            return None

        # Trace the most recent closing movement back to its start. A pause,
        # reversal or a large hand translation separates two pointing actions.
        tip = points[8]
        previous = gap
        for mark in reversed(self._aims):
            if (mark.time < self._valid_since or time - mark.time > HISTORY_SECONDS
                    or mark.gap < previous - .035):
                break
            previous = mark.gap
            dx, dy = palm[0] - mark.palm[0], palm[1] - mark.palm[1]
            unit = (scale + mark.scale) * .5
            if (hypot(dx, dy) > MAX_PALM_TRAVEL * unit or abs(scale - mark.scale) > .22 * unit
                    or dist(axis, mark.axis) > .35):
                break
            if mark.gap - gap < max(.1, .10 * mark.gap):
                continue
            ix, iy = tip.x - mark.tip.x - dx, tip.y - mark.tip.y - dy
            tx, ty = mark.thumb.x - mark.tip.x, mark.thumb.y - mark.tip.y
            direction = hypot(tx, ty)
            if direction < .08 * unit:
                continue
            inward = (ix * tx + iy * ty) / direction
            if (inward < .035 * unit or inward < .45 * hypot(ix, iy)
                    or hypot(dx, dy) > 1.25 * hypot(ix, iy)):
                continue
            if self._holding is None or mark.gap > self._holding.gap + .025:
                self._holding = mark
        if self._holding is not None:
            self._since = time
            return self._follow(gap, points, palm, scale)
        return None
