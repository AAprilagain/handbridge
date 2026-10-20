"""Timestamp-driven gesture recognition; no camera, GUI or desktop dependencies.

Coordinates remain normalized throughout this module. An empty landmark tuple
denotes tracking loss. Callers must release their input backend when resetting
the recognizer, as ``reset`` deliberately has no side effects.
"""

from collections import deque
from dataclasses import dataclass
from math import acos, degrees, expm1, hypot, isfinite, log1p

from .models import GestureEvent, HandSample, Landmark, RecognitionResult


@dataclass
class GestureConfig:
    movement_rect: tuple[float, float, float, float] = (0.2, 0.08, 0.8, 0.8)
    smoothing: float = 0.35
    pinch_close: float = 0.22
    pinch_open: float = 0.38
    drag_hold: float = 0.65
    double_click_interval: float = 0.3
    scroll_hold: float = 0.6
    scroll_sensitivity: float = 12.0
    swipe_window: float = 0.28
    swipe_distance: float = 0.14
    swipe_speed: float = 0.55
    swipe_cooldown: float = 0.65
    swipe_stable: float = 0.1
    transition_hold: float = 0.12
    transition_grace: float = 0.6
    transition_cooldown: float = 0.4
    release_debounce: float = 0.12
    max_tracking_gap: float = 0.75

    def __post_init__(self) -> None:
        left, top, right, bottom = self.movement_rect
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("活动区域必须位于 0..1 内，且宽度和高度大于零")
        if not 0 < self.smoothing <= 1:
            raise ValueError("平滑系数必须大于 0 且不超过 1")
        if not 0 < self.pinch_close < self.pinch_open:
            raise ValueError("捏合阈值必须满足 0 < close < open")
        for name in (
            "drag_hold", "double_click_interval", "scroll_hold", "scroll_sensitivity",
            "swipe_window", "swipe_distance", "swipe_speed", "swipe_cooldown",
            "swipe_stable", "transition_hold", "transition_grace", "transition_cooldown",
            "release_debounce", "max_tracking_gap",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")


def _vector(a: Landmark, b: Landmark) -> tuple[float, float, float]:
    return b.x - a.x, b.y - a.y, b.z - a.z


def _dot(a: tuple, b: tuple) -> float:
    return sum(x * y for x, y in zip(a, b))


def _distance(a: Landmark, b: Landmark) -> float:
    return hypot(*_vector(a, b))


def _angle(a: Landmark, joint: Landmark, b: Landmark) -> float:
    first, second = _vector(joint, a), _vector(joint, b)
    denominator = hypot(*first) * hypot(*second)
    if denominator < 1e-12:
        return 0.0
    return degrees(acos(max(-1.0, min(1.0, _dot(first, second) / denominator))))


def _geometry(points: tuple[Landmark, ...]) -> tuple[str, float, bool]:
    """Use joint angles and the wrist-to-MCP palm axis, never image-up tests."""
    wrist = points[0]
    scale = max(_distance(wrist, points[9]), _distance(points[5], points[17]) * 0.85)
    if scale < 1e-5:
        return "none", 1e-5, False
    axis = _vector(wrist, points[9])
    axis_length = hypot(*axis)
    if axis_length < 1e-8:
        return "none", scale, False
    axis = tuple(value / axis_length for value in axis)
    extended, curled = [], []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        pip_angle = _angle(points[mcp], points[pip], points[dip])
        dip_angle = _angle(points[pip], points[dip], points[tip])
        reach = _dot(_vector(points[mcp], points[tip]), axis) / scale
        extended.append(pip_angle >= 150 and dip_angle >= 140 and reach > 0.45)
        curled.append(
            pip_angle < 125
            or _distance(wrist, points[tip]) <= _distance(wrist, points[pip]) + 0.05 * scale
        )
    thumb_extended = (
        _angle(points[2], points[3], points[4]) > 150
        and _distance(wrist, points[4]) > _distance(wrist, points[3]) + 0.1 * scale
    )
    thumb_points_distally = _dot(_vector(points[5], points[4]), axis) > -0.1 * scale
    if all(extended):
        posture = "open"
    elif all(curled):
        posture = "thumbs_up" if thumb_extended and thumb_points_distally else "fist"
    elif extended[0] and all(curled[1:]):
        posture = "pointer"
    elif extended[1] and curled[0] and all(curled[2:]):
        posture = "middle_scroll"
    else:
        posture = "neutral"
    # A fist commonly brings thumb and index together: do not turn it into a
    # click. A purposeful pinch keeps its index tip outside the palm interior.
    pinch_allowed = posture not in {"fist", "thumbs_up", "middle_scroll", "none"}
    pinch_allowed = pinch_allowed and _distance(wrist, points[8]) > scale * 0.8
    return posture, scale, pinch_allowed


class GestureRecognizer:
    def __init__(self, config: GestureConfig | None = None):
        self.config = config or GestureConfig()
        self.reset()

    def reset(self) -> None:
        self._last_timestamp: float | None = None
        self._pinch_since: float | None = None
        self._dragging = False
        self._second_click = False
        self._pending_click: tuple[float, tuple[float, float]] | None = None
        self._debounce_until = float("-inf")
        self._smoothed: tuple[float, float] | None = None
        self._scroll_kind = ""
        self._scroll_since = 0.0
        self._scroll_y: float | None = None
        self._scroll_remainder = 0.0
        self._open_since: float | None = None
        self._trajectory: deque[tuple[float, float, float]] = deque()
        self._last_swipe = float("-inf")
        self._posture_candidate = ""
        self._candidate_since = 0.0
        self._anchor_posture = ""
        self._anchor_seen = 0.0
        self._last_transition = float("-inf")

    def _lost(self, timestamp: float) -> RecognitionResult:
        events = [GestureEvent("drag_end", timestamp)] if self._dragging else []
        self.reset()
        self._last_timestamp = timestamp if isfinite(timestamp) else None
        return RecognitionResult(events, "drag_end" if events else "none")

    def _cursor(self, x: float, y: float, dt: float) -> tuple[float, float]:
        left, top, right, bottom = self.config.movement_rect
        raw = (max(0.0, min(1.0, (x - left) / (right - left))),
               max(0.0, min(1.0, (y - top) / (bottom - top))))
        if self._smoothed is None or self.config.smoothing == 1:
            self._smoothed = raw
        else:
            # Config expresses the response at 30 Hz; elapsed time makes the
            # same motion comparable at 15, 30 and 60 Hz.
            alpha = -expm1(log1p(-self.config.smoothing) * dt * 30)
            self._smoothed = tuple(old + alpha * (new - old) for old, new in zip(self._smoothed, raw))
        return self._smoothed

    def _transition(self, posture: str, timestamp: float) -> list[GestureEvent]:
        config = self.config
        if posture not in {"open", "fist"}:
            self._posture_candidate = ""
            if timestamp - self._anchor_seen > config.transition_grace:
                self._anchor_posture = ""
            return []
        if self._posture_candidate != posture:
            self._posture_candidate = posture
            self._candidate_since = timestamp
        if posture == self._anchor_posture:
            self._anchor_seen = timestamp
        if timestamp - self._candidate_since + 1e-9 < config.transition_hold:
            return []
        events = []
        if (self._anchor_posture and posture != self._anchor_posture
                and timestamp - self._anchor_seen <= config.transition_grace + config.transition_hold
                and timestamp - self._last_transition >= config.transition_cooldown):
            name = "fist_open" if self._anchor_posture == "fist" else "open_fist"
            events.append(GestureEvent(name, timestamp))
            self._last_transition = timestamp
        self._anchor_posture = posture
        self._anchor_seen = timestamp
        return events

    def _swipe(self, wrist: Landmark, timestamp: float) -> list[GestureEvent]:
        config = self.config
        if self._open_since is None:
            self._open_since = timestamp
        self._trajectory.append((timestamp, wrist.x, wrist.y))
        boundary = timestamp - config.swipe_window
        # Preserve one sample before the boundary for interpolation. A fixed
        # duration, rather than a fixed frame count, defines the trajectory.
        while len(self._trajectory) > 2 and self._trajectory[1][0] <= boundary:
            self._trajectory.popleft()
        start_time, start_x, start_y = self._trajectory[0]
        if start_time < boundary and len(self._trajectory) > 1:
            next_time, next_x, next_y = self._trajectory[1]
            fraction = (boundary - start_time) / (next_time - start_time)
            start_x += fraction * (next_x - start_x)
            start_y += fraction * (next_y - start_y)
            start_time = boundary
        duration = timestamp - start_time
        if (duration <= 0 or timestamp - self._open_since < config.swipe_stable
                or timestamp - self._last_swipe < config.swipe_cooldown):
            return []
        dx, dy = wrist.x - start_x, wrist.y - start_y
        major, minor = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        if major < config.swipe_distance or major / duration < config.swipe_speed or major < minor * 1.4:
            return []
        if abs(dx) > abs(dy):
            name = "swipe_right" if dx > 0 else "swipe_left"
        else:
            name = "swipe_down" if dy > 0 else "swipe_up"
        self._last_swipe = timestamp
        self._trajectory.clear()
        self._trajectory.append((timestamp, wrist.x, wrist.y))
        return [GestureEvent(name, timestamp, {"dx": dx, "dy": dy})]

    def process(self, sample: HandSample) -> RecognitionResult:
        timestamp = sample.timestamp
        points = sample.landmarks
        valid = (isfinite(timestamp) and len(points) == 21
                 and all(isfinite(value) for point in points for value in (point.x, point.y, point.z)))
        if not valid:
            return self._lost(timestamp)
        if self._last_timestamp is not None and timestamp == self._last_timestamp:
            return RecognitionResult([], posture="none")
        events: list[GestureEvent] = []
        if self._last_timestamp is not None:
            gap = timestamp - self._last_timestamp
            if gap < 0 or gap > self.config.max_tracking_gap:
                events.extend(self._lost(timestamp).events)
                # Treat this sample as the start of a new tracking sequence.
                self._last_timestamp = None
        dt = timestamp - self._last_timestamp if self._last_timestamp is not None else 1 / 30
        self._last_timestamp = timestamp
        posture, scale, pinch_allowed = _geometry(points)
        if posture == "none":
            events.extend(self._lost(timestamp).events)
            return RecognitionResult(events, "drag_end" if events else "none")
        pinch_ratio = _distance(points[4], points[8]) / scale
        pinch_closed = pinch_ratio < self.config.pinch_close
        pinch_open = pinch_ratio > self.config.pinch_open
        midpoint = ((points[4].x + points[8].x) / 2, (points[4].y + points[8].y) / 2)

        if self._pinch_since is not None:
            self._anchor_posture = ""
            self._posture_candidate = ""
            cursor = self._cursor(*midpoint, dt)
            elapsed = timestamp - self._pinch_since
            # Release must precede the hold test: a release on the threshold
            # frame is a click, never a stuck drag_start.
            if pinch_open:
                if self._dragging:
                    events.append(GestureEvent("drag_end", timestamp, dict(zip(("x", "y"), cursor))))
                    self._debounce_until = timestamp + self.config.release_debounce
                elif self._second_click:
                    events.append(GestureEvent("double_click", timestamp, dict(zip(("x", "y"), cursor))))
                    self._pending_click = None
                    self._debounce_until = timestamp + self.config.release_debounce
                else:
                    self._pending_click = (timestamp, cursor)
                self._dragging = False
                self._second_click = False
                self._pinch_since = None
                self._smoothed = None
                return RecognitionResult(events, events[-1].name if events else "click_pending", posture=posture, cursor=cursor)
            if elapsed + 1e-9 >= self.config.drag_hold:
                name = "drag" if self._dragging else "drag_start"
                self._dragging = True
                self._pending_click = None
                events.append(GestureEvent(name, timestamp, dict(zip(("x", "y"), cursor))))
            return RecognitionResult(events, "drag" if self._dragging else "pinch",
                                     min(1.0, elapsed / self.config.drag_hold), posture, cursor)

        if self._pending_click is not None:
            released, position = self._pending_click
            if timestamp - released > self.config.double_click_interval + 1e-9:
                events.append(GestureEvent("click", timestamp, dict(zip(("x", "y"), position))))
                self._pending_click = None

        if pinch_closed and pinch_allowed and timestamp >= self._debounce_until:
            self._pinch_since = timestamp
            self._second_click = self._pending_click is not None
            self._scroll_kind = ""
            self._scroll_y = None
            self._smoothed = None
            self._trajectory.clear()
            self._open_since = None
            cursor = self._cursor(*midpoint, dt)
            return RecognitionResult(events, "pinch", posture=posture, cursor=cursor)

        events.extend(self._transition(posture, timestamp))
        if posture == "open":
            events.extend(self._swipe(points[0], timestamp))
        else:
            self._trajectory.clear()
            self._open_since = None

        if posture in {"middle_scroll", "thumbs_up"}:
            y = points[12].y if posture == "middle_scroll" else points[0].y
            if self._scroll_kind != posture:
                self._scroll_kind = posture
                self._scroll_since = timestamp
                self._scroll_y = None
                self._scroll_remainder = 0.0
            elapsed = timestamp - self._scroll_since
            if elapsed + 1e-9 >= self.config.scroll_hold:
                if self._scroll_y is not None:
                    self._scroll_remainder -= (y - self._scroll_y) * self.config.scroll_sensitivity
                    amount = int(self._scroll_remainder)
                    if amount:
                        events.append(GestureEvent("scroll", timestamp, {"amount": amount}))
                        self._scroll_remainder -= amount
                self._scroll_y = y
            self._smoothed = None
            return RecognitionResult(events, events[-1].name if events else "scroll_ready",
                                     min(1.0, elapsed / self.config.scroll_hold), posture)

        self._scroll_kind = ""
        self._scroll_y = None
        if posture == "pointer":
            cursor = self._cursor(points[8].x, points[8].y, dt)
            events.append(GestureEvent("move", timestamp, dict(zip(("x", "y"), cursor))))
            return RecognitionResult(events, "move", posture=posture, cursor=cursor)
        self._smoothed = None
        return RecognitionResult(events, events[-1].name if events else posture, posture=posture)
