"""Timestamp-driven gesture recognition; no camera, GUI or desktop dependencies.

Coordinates remain normalized throughout this module. An empty landmark tuple
denotes tracking loss. Callers must release their input backend when resetting
the recognizer, as ``reset`` deliberately has no side effects.

Timing rules that make a pinch feel like a mouse button:

* approaching fingers lock the last pointer position; taps stay there, and a
  held pinch starts a relative drag without switching absolute coordinates;
* a click is emitted on release, never after a "wait to see if it is a double
  click" delay; a second tap inside the window becomes ``double_click`` and the
  first click is already on its way, which is exactly what Windows needs to
  coalesce the pair into ``WM_LBUTTONDBLCLK``;
* a clean short pinch can click on its first clear release. Other taps
  need confirmation and very short single-frame closures are discarded.
* ending a drag is eager on purpose: a stuck mouse button is worse than a
  dropped drag.
"""

from collections import deque
from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite

from .filtering import AdaptivePointer, LivePointer, OneEuro2D
from .models import GestureEvent, HandSample, Landmark, RecognitionResult

# Internal tuning, in seconds and palm-normalized distance (not frame counts).
PINCH_HISTORY = 0.100
PINCH_PREPARE_FACTOR = 1.5
PINCH_PREPARE_DROP = 0.08
PINCH_PREPARE_TIMEOUT = 0.250
PINCH_PREPARE_REOPEN = 0.1
POINTER_RESUME = 0.150
POINTER_PREDECESSOR = 0.250
AMBIGUITY_GRACE = 0.120
INTERACTION_RECOVERY = 0.150
SWIPE_POSE_GRACE = 0.080
SWIPE_FEEDBACK_HOLD = 0.350
TRANSITION_POSE_GRACE = 0.080
TRANSITION_MODE_HOLD = 0.200


def filter_tuning(smoothing: float) -> tuple[float, float]:
    """Map the single ``smoothing`` slider onto One Euro parameters.

    ``smoothing`` keeps its old meaning: 1.0 tracks the hand with no filtering,
    small values are calmer. The rest cutoff and the speed response both rise
    with it, so a responsive slider setting is also a fast one.
    """
    # Speed is measured in normalized screen widths/heights per second. Keep
    # the rest cutoff low, but let a deliberate sweep raise it within a frame.
    return 0.55 + 3.8 * smoothing, 0.3 + 20.0 * smoothing


@dataclass
class GestureConfig:
    movement_rect: tuple[float, float, float, float] = (0.2, 0.08, 0.8, 0.8)
    smoothing: float = 0.35
    pinch_close: float = 0.22
    pinch_open: float = 0.38
    drag_hold: float = 0.50
    double_click_interval: float = 0.3
    scroll_hold: float = 0.15
    advanced_gestures: bool = False
    scroll_sensitivity: float = 12.0
    swipe_window: float = 0.28
    swipe_distance: float = 0.10
    swipe_speed: float = 0.35
    swipe_cooldown: float = 0.65
    swipe_stable: float = 0.1
    transition_hold: float = 0.12
    transition_grace: float = 1.2
    transition_cooldown: float = 0.4
    release_debounce: float = 0.12
    max_tracking_gap: float = 0.75
    # Standard release confirmation for uncertain taps.
    pinch_confirm: int = 2
    # A pinch shorter than this is tremor, not intent.
    min_tap: float = 0.06
    # Radius (of the movement rectangle) in which a second tap is the second
    # half of a double click rather than an independent click.
    click_snap: float = 0.02
    fast_tap: bool = True
    combo_enabled: bool = True
    combo_hold: float = .20
    combo_distance: float = .12
    adaptive_pointer: bool = True
    show_seal_effects: bool = True

    def __post_init__(self) -> None:
        if type(self.advanced_gestures) is not bool:
            raise ValueError("advanced_gestures 必须为布尔值")
        if type(self.fast_tap) is not bool:
            raise ValueError("fast_tap 必须为布尔值")
        if type(self.adaptive_pointer) is not bool:
            raise ValueError("adaptive_pointer 必须为布尔值")
        if type(self.combo_enabled) is not bool:
            raise ValueError("combo_enabled 必须为布尔值")
        if type(self.show_seal_effects) is not bool:
            raise ValueError("show_seal_effects 必须为布尔值")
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
            "release_debounce", "max_tracking_gap", "min_tap", "click_snap",
            "combo_hold", "combo_distance",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")
        if type(self.pinch_confirm) is not int or self.pinch_confirm < 1:
            raise ValueError("pinch_confirm 必须是大于 0 的整数")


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
    # A slightly bent fourth finger should not turn a visibly open palm into
    # neutral on every other frame. A curled finger still rejects the pose.
    if sum(extended) >= 3 and not any(curled):
        posture = "open"
    elif all(curled):
        # Thumb placement is irrelevant: four folded fingers form one fist
        # category, including the former thumbs-up pose.
        posture = "fist"
    elif extended[0] and all(curled[1:]):
        posture = "pointer"
    elif all(extended[:2]) and all(curled[2:]):
        posture = "two_finger_scroll"
    elif extended[1] and curled[0] and all(curled[2:]):
        posture = "middle_scroll"
    else:
        posture = "neutral"
    # A fist commonly brings thumb and index together: do not turn it into a
    # click. A purposeful pinch keeps its index tip outside the palm interior.
    pinch_allowed = posture in {"pointer", "neutral"}
    pinch_allowed = pinch_allowed and _distance(wrist, points[8]) > scale * 0.8
    return posture, scale, pinch_allowed


class GestureRecognizer:
    def __init__(self, config: GestureConfig | None = None):
        self.config = config or GestureConfig()
        self.reset()

    @property
    def interacting(self) -> bool:
        """A closed pinch or confirmed scroll has already claimed this hand."""
        return self._pinch_since is not None or self._scroll_y is not None

    def reset(self) -> None:
        self._last_timestamp: float | None = None
        self._pinch_since: float | None = None
        self._pinch_frames = 0
        self._clean_pinch = False
        self._release_at: float | None = None
        self._open_frames = 0
        self._dragging = False
        # (release timestamp, click position) of the last tap, for double clicks.
        self._last_click: tuple[float, tuple[float, float]] | None = None
        self._second_tap = False
        self._debounce_until = float("-inf")
        self._smoothed: tuple[float, float] | None = None
        self._pinch_cursor: tuple[float, float] | None = None
        self._ratios: deque[tuple[float, float]] = deque()
        self._last_move: tuple[float, tuple[float, float]] | None = None
        self._prepare_since: float | None = None
        self._prepare_cursor: tuple[float, float] | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._drag_anchor: tuple[float, float] | None = None
        self._resume_anchor: tuple[float, float] | None = None
        self._resume_since: float | None = None
        self._resume_offset = (0.0, 0.0)
        self._pointer_at: float | None = None
        self._ambiguous_since: float | None = None
        self._recovery_until = float("-inf")
        self._adaptive = self.config.adaptive_pointer and self.config.smoothing < 1
        self._filter = (AdaptivePointer(self.config.smoothing) if self._adaptive
                        else OneEuro2D(*filter_tuning(self.config.smoothing)))
        self._tip_offset: tuple[float, float] | None = None
        self._finger_shape: tuple[float, float] | None = None
        self._live_pointer = LivePointer(self.config.smoothing)
        self._scroll_kind = ""
        self._scroll_since = 0.0
        self._scroll_y: float | None = None
        self._scroll_remainder = 0.0
        self._open_since: float | None = None
        self._trajectory: deque[tuple[float, float, float]] = deque()
        self._last_swipe = float("-inf")
        self._last_swipe_name = ""
        self._swipe_seen_at = float("-inf")
        self._posture_candidate = ""
        self._candidate_since = 0.0
        self._anchor_posture = ""
        self._anchor_seen = 0.0
        self._last_transition = float("-inf")
        self._last_transition_name = ""
        self._candidate_seen = float("-inf")
        self._candidate_gap = False
        self._transition_pointer_since: float | None = None

    def _lost(self, timestamp: float) -> RecognitionResult:
        events = [GestureEvent("drag_end", timestamp, {"cancelled": True})] if self._dragging else []
        self.reset()
        self._last_timestamp = timestamp if isfinite(timestamp) else None
        return RecognitionResult(events, "drag_end" if events else "none")

    def _map(self, x: float, y: float) -> tuple[float, float]:
        """Map image coordinates onto the active rectangle, without filtering."""
        left, top, right, bottom = self.config.movement_rect
        return (max(0.0, min(1.0, (x - left) / (right - left))),
                max(0.0, min(1.0, (y - top) / (bottom - top))))

    def _cursor(self, x: float, y: float, dt: float) -> tuple[float, float]:
        return self._filter_cursor(self._map(x, y), dt)

    def _filter_cursor(self, target: tuple[float, float], dt: float,
                       raw: tuple[float, float] | None = None) -> tuple[float, float]:
        target = tuple(max(0.0, min(1.0, value)) for value in target)
        if self.config.smoothing >= 1 or (self._smoothed is None and not self._adaptive):
            self._smoothed = target
            self._filter.reset()
        else:
            self._smoothed = self._filter(*target, dt, raw=raw)
        return (max(0.0, min(1.0, self._smoothed[0])),
                max(0.0, min(1.0, self._smoothed[1])))

    def _seed_cursor(self, position: tuple[float, float]) -> None:
        self._filter.reset()
        self._filter(*position, 1 / 30)
        self._smoothed = position

    def _resume_pointer(self, position: tuple[float, float]) -> None:
        self._live_pointer.reset()
        self._tip_offset = None
        self._finger_shape = None
        self._resume_anchor = position
        self._resume_since = None
        self._seed_cursor(position)

    def _stable_tip(self, points: tuple[Landmark, ...], scale: float,
                    dt: float) -> tuple[float, float]:
        """Keep coherent translation immediate, smooth small joint disagreements."""
        pip, dip, tip = points[6:9]
        offset = (tip.x - dip.x, tip.y - dip.y)
        previous = self._tip_offset
        self._tip_offset = offset
        if previous is not None and dt <= AMBIGUITY_GRACE:
            if hypot(offset[0] - previous[0], offset[1] - previous[1]) > .10 * scale:
                # Isolated tip jump. Use the distal joint for just one frame.
                self._tip_offset = self._finger_shape = None
                return dip.x + previous[0], dip.y + previous[1]

        # Use the two neighboring joints as a local reference, so the
        # smoothing applies only to changes in finger shape, not translation.
        ref = (.65 * dip.x + .35 * pip.x, .65 * dip.y + .35 * pip.y)
        shape = (tip.x - ref[0], tip.y - ref[1])
        old = self._finger_shape
        self._finger_shape = shape
        if old is None or dt > AMBIGUITY_GRACE:
            return tip.x, tip.y
        dx, dy = shape[0] - old[0], shape[1] - old[1]
        change = hypot(dx, dy) / (.12 * scale)
        # Let genuine flexion/rotation through, including fast direction changes.
        keep = (1 - self.config.smoothing) * max(0., 1 - change) * .08 / (.08 + dt)
        self._finger_shape = (shape[0] - keep * dx, shape[1] - keep * dy)
        return tip.x - keep * dx, tip.y - keep * dy

    def _pointer_cursor(self, points: tuple[Landmark, ...], scale: float,
                        timestamp: float, dt: float, frame_age: float | None) -> tuple[float, float]:
        x, y = points[8].x, points[8].y
        raw = self._map(x, y)
        target = raw
        if self._adaptive:
            if self._tip_offset is not None and self._last_move is not None:
                dt = timestamp - self._last_move[0]
            target = self._map(*self._stable_tip(points, scale, dt))
        if self._resume_anchor is not None:
            if self._resume_since is None:
                self._resume_since = timestamp
                self._resume_offset = tuple(a - b for a, b in zip(self._resume_anchor, target))
            remaining = max(0.0, 1 - (timestamp - self._resume_since) / POINTER_RESUME)
            target = tuple(v + offset * remaining for v, offset in zip(target, self._resume_offset))
            if remaining == 0:
                self._resume_anchor = None
            return self._filter_cursor(target, dt)
        filtered = self._filter_cursor(target, dt, raw)
        if self._adaptive and frame_age is not None:
            return self._live_pointer.update(target, filtered, dt, frame_age)
        return filtered

    def _recent_cursor(self, timestamp: float,
                       points: tuple[Landmark, ...]) -> tuple[float, float]:
        if self._last_move is not None and timestamp - self._last_move[0] <= PINCH_HISTORY + 1e-9:
            return self._last_move[1]
        return self._map(points[8].x, points[8].y)

    def _clear_prepare(self) -> None:
        self._prepare_since = None
        self._prepare_cursor = None
        self._ratios.clear()

    def _end_pinch(self, timestamp: float, cursor: tuple[float, float]) -> None:
        self._pinch_since = None
        self._pinch_frames = 0
        self._clean_pinch = False
        self._release_at = None
        self._open_frames = 0
        self._dragging = False
        self._second_tap = False
        self._pinch_cursor = None
        self._drag_origin = self._drag_anchor = None
        self._clear_prepare()
        self._last_move = (timestamp, cursor)
        self._ambiguous_since = None
        self._recovery_until = timestamp + INTERACTION_RECOVERY
        # A valid release may be followed immediately by the second tap.
        self._pointer_at = timestamp
        self._resume_pointer(cursor)

    def _clear_competitors(self) -> None:
        self._scroll_kind = ""
        self._scroll_y = None
        self._scroll_remainder = 0.0
        self._anchor_posture = self._posture_candidate = ""
        self._transition_pointer_since = None
        self._candidate_gap = False
        self._trajectory.clear()
        self._open_since = None
        self._swipe_seen_at = float("-inf")

    def _cancel_interaction(self, timestamp: float) -> list[GestureEvent]:
        cursor = self._pinch_cursor or self._prepare_cursor
        events = ([GestureEvent("drag_end", timestamp, {"x": cursor[0], "y": cursor[1], "cancelled": True})]
                  if self._dragging else [])
        self._end_pinch(timestamp, cursor)
        self._pointer_at = None
        self._last_click = None
        self._clear_competitors()
        return events

    def _is_second_tap(self, timestamp: float, position: tuple[float, float]) -> bool:
        """Whether this closure is the second half of a double tap.

        The window runs from the previous click to this closure, not to the next
        release: the user's intent is decided when they close again, and the
        release confirmation must not eat the window.
        """
        previous = self._last_click
        if previous is None:
            return False
        released, first = previous
        if timestamp - released > self.config.double_click_interval + 1e-9:
            return False
        return hypot(position[0] - first[0], position[1] - first[1]) <= self.config.click_snap

    def _finish_tap(self, timestamp: float, position: tuple[float, float]) -> list[GestureEvent]:
        """Decide between a click, the second half of a double click, and a discard."""
        held = (self._release_at if self._release_at is not None else timestamp) - self._pinch_since
        # One frame at 30/60 Hz is shorter than any deliberate tap; at very low
        # frame rates a single frame already spans the threshold, so the count
        # and the duration must both be given a chance to qualify.
        if self._pinch_frames < 2 and held + 1e-9 < self.config.min_tap:
            return []
        previous = self._last_click
        self._debounce_until = timestamp + self.config.release_debounce
        if self._second_tap and previous is not None:
            first = previous[1]
            self._last_click = None
            self._second_tap = False
            # The first click was already delivered, so the second half of the
            # double click snaps back to the same pixel and sends one click.
            return [GestureEvent("double_click", timestamp,
                                 {"x": first[0], "y": first[1], "prior": 1})]
        self._last_click = (timestamp, position)
        return [GestureEvent("click", timestamp, {"x": position[0], "y": position[1]})]

    def _can_confirm_tap_early(self, posture: str, ratio: float, elapsed: float) -> bool:
        # Accept an early release only for a short, uninterrupted closure
        # followed by an unambiguous return to pointing. Keep the normal
        # confirmation near the drag threshold or after any uncertain frame.
        return (
            self.config.fast_tap and self.config.pinch_confirm == 2
            and self._clean_pinch and self._pinch_frames >= 3
            and self.config.min_tap <= elapsed <= min(.30, self.config.drag_hold * .75)
            and posture == "pointer" and ratio >= self.config.pinch_open * PINCH_PREPARE_FACTOR
        )

    def _transition(self, posture: str, timestamp: float) -> list[GestureEvent]:
        config = self.config
        if self._anchor_posture and timestamp - self._anchor_seen > config.transition_grace:
            self._anchor_posture = ""
        if posture == "pointer" and self._anchor_posture:
            if self._transition_pointer_since is None:
                self._transition_pointer_since = timestamp
            elif timestamp - self._transition_pointer_since >= TRANSITION_MODE_HOLD - 1e-9:
                self._anchor_posture = ""
        else:
            self._transition_pointer_since = None
        if posture not in {"open", "fist"}:
            # Only neutral flicker may bridge endpoint confirmation. Pointer
            # and two-finger frames preserve the source, but restart its target.
            if (posture != "neutral"
                    or timestamp - self._candidate_seen > TRANSITION_POSE_GRACE + 1e-9):
                self._posture_candidate = ""
                self._candidate_gap = False
            else:
                self._candidate_gap = True
            return []
        if (self._posture_candidate != posture
                or (self._candidate_gap and timestamp - self._candidate_seen
                    > TRANSITION_POSE_GRACE + 1e-9)):
            self._posture_candidate = posture
            self._candidate_since = timestamp
        self._candidate_seen = timestamp
        self._candidate_gap = False
        if posture == self._anchor_posture:
            self._anchor_seen = timestamp
        if timestamp - self._candidate_since + 1e-9 < config.transition_hold:
            return []
        events = []
        if self._anchor_posture and posture != self._anchor_posture:
            # Do not consume a valid reversal during cooldown: if the user
            # keeps holding its target it will fire once cooldown completes.
            if timestamp - self._last_transition < config.transition_cooldown - 1e-9:
                return []
            name = "fist_open" if self._anchor_posture == "fist" else "open_fist"
            events.append(GestureEvent(name, timestamp))
            self._last_transition = timestamp
            self._last_transition_name = name
        self._anchor_posture = posture
        self._anchor_seen = timestamp
        return events

    def _swipe(self, palm: Landmark, timestamp: float) -> list[GestureEvent]:
        config = self.config
        if self._open_since is None:
            self._open_since = timestamp
        self._trajectory.append((timestamp, palm.x, palm.y))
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
        dx, dy = palm.x - start_x, palm.y - start_y
        major, minor = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        if major < config.swipe_distance or major / duration < config.swipe_speed or major < minor * 1.4:
            return []
        if abs(dx) > abs(dy):
            name = "swipe_right" if dx > 0 else "swipe_left"
        else:
            name = "swipe_down" if dy > 0 else "swipe_up"
        self._last_swipe = timestamp
        self._last_swipe_name = name
        self._trajectory.clear()
        self._trajectory.append((timestamp, palm.x, palm.y))
        return [GestureEvent(name, timestamp, {"dx": dx, "dy": dy})]

    def process(self, sample: HandSample, *, frame_age: float | None = None) -> RecognitionResult:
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
        if frame_age is None or self._last_move is None or self._last_move[0] != self._last_timestamp:
            self._live_pointer.reset()
        self._last_timestamp = timestamp
        posture, scale, pinch_allowed = _geometry(points)
        if posture == "none":
            events.extend(self._lost(timestamp).events)
            return RecognitionResult(events, "drag_end" if events else "none")
        pinch_ratio = _distance(points[4], points[8]) / scale
        pinch_closed = pinch_ratio < self.config.pinch_close
        pinch_open = pinch_ratio > self.config.pinch_open
        midpoint = ((points[4].x + points[8].x) / 2, (points[4].y + points[8].y) / 2)
        prepared = self._prepare_since is not None
        interacting = prepared or self._pinch_since is not None
        extensions_enabled = self.config.advanced_gestures and timestamp >= self._recovery_until
        if not interacting:
            if extensions_enabled:
                events.extend(self._transition(posture, timestamp))
            else:
                self._anchor_posture = self._posture_candidate = ""
                self._transition_pointer_since = None
            if self._anchor_posture:
                # Intermediate finger extension belongs to the open/close
                # sequence until pointer or scroll is deliberately held.
                self._pointer_at = None
            if events and events[-1].name in {"fist_open", "open_fist"}:
                self._trajectory.clear()
                self._open_since = None
                self._swipe_seen_at = float("-inf")
                self._scroll_kind = ""
                self._scroll_y = None
                self._scroll_remainder = 0.0
                self._last_click = None
                cursor = self._last_move[1] if self._last_move is not None else None
                if cursor is not None:
                    self._resume_pointer(cursor)
                return RecognitionResult(events, events[-1].name, 1.0, posture, cursor, pinch_ratio)
            if self._anchor_posture and posture == "pointer":
                self._trajectory.clear()
                self._open_since = None
                self._swipe_seen_at = float("-inf")
                self._ratios.clear()
                cursor = self._last_move[1] if self._last_move is not None else None
                return RecognitionResult(events, "transition_wait", posture=posture,
                                         cursor=cursor, pinch_ratio=pinch_ratio)
        armed = (self._pointer_at is not None
                 and timestamp - self._pointer_at <= POINTER_PREDECESSOR + 1e-9)
        # A bent index may be labelled a fist. Only an existing pointer/pinch
        # context can accept it, and the fingertip must remain outside the palm.
        contextual_pinch = (
            (armed or interacting) and posture == "fist"
            and _distance(points[0], points[8]) > scale * .9
            and pinch_ratio <= self.config.pinch_open * PINCH_PREPARE_FACTOR
        )
        pinch_pose = pinch_allowed or contextual_pinch

        if interacting:
            self._clear_competitors()
            if not pinch_pose or dt > PINCH_HISTORY + 1e-9:
                self._clean_pinch = False
            expired = (self._ambiguous_since is not None
                       and timestamp - self._ambiguous_since >= AMBIGUITY_GRACE - 1e-9)
            if expired or not pinch_pose:
                if self._ambiguous_since is None:
                    self._ambiguous_since = timestamp
                if expired or (self._dragging and pinch_open):
                    cursor = self._pinch_cursor or self._prepare_cursor
                    events.extend(self._cancel_interaction(timestamp))
                    return RecognitionResult(events, "rest", posture=posture,
                                             cursor=cursor, pinch_ratio=pinch_ratio)
                return RecognitionResult(events, "pinch", posture=posture,
                                         cursor=self._pinch_cursor or self._prepare_cursor,
                                         pinch_ratio=pinch_ratio)
            self._ambiguous_since = None

        if self._pinch_since is not None:
            self._anchor_posture = ""
            self._posture_candidate = ""
            elapsed = timestamp - self._pinch_since
            if pinch_open:
                # Opening fingers must not change the locked tap position or
                # the final drag position; release never follows the midpoint.
                cursor = (self._pinch_cursor if self._pinch_cursor is not None
                          else self._cursor(*midpoint, dt))
                if self._release_at is None:
                    self._release_at = timestamp
                self._open_frames += 1
                if self._dragging:
                    # A held mouse button is the dangerous state: release eagerly.
                    events.append(GestureEvent("drag_end", timestamp,
                                               dict(zip(("x", "y"), cursor))))
                    self._debounce_until = timestamp + self.config.release_debounce
                    self._end_pinch(timestamp, cursor)
                elif (self._open_frames >= self.config.pinch_confirm
                      or self._can_confirm_tap_early(posture, pinch_ratio, elapsed)):
                    events.extend(self._finish_tap(timestamp, cursor))
                    self._end_pinch(timestamp, cursor)
                else:
                    self._clean_pinch = False
                return RecognitionResult(events, events[-1].name if events else "pinch",
                                         posture=posture, cursor=cursor,
                                         pinch_ratio=pinch_ratio)
            self._release_at = None
            self._open_frames = 0
            self._pinch_frames += 1
            self._clean_pinch = self._clean_pinch and pinch_closed
            cursor = self._pinch_cursor
            if elapsed + 1e-9 >= self.config.drag_hold:
                name = "drag" if self._dragging else "drag_start"
                self._dragging = True
                if name == "drag_start":
                    self._drag_origin = midpoint
                    self._drag_anchor = cursor
                    self._seed_cursor(cursor)
                    # A held pinch owns the gesture: it is not half a double tap.
                    self._last_click = None
                    self._second_tap = False
                else:
                    left, top, right, bottom = self.config.movement_rect
                    cursor = self._filter_cursor((
                        self._drag_anchor[0] + (midpoint[0] - self._drag_origin[0]) / (right - left),
                        self._drag_anchor[1] + (midpoint[1] - self._drag_origin[1]) / (bottom - top),
                    ), dt)
                self._pinch_cursor = cursor
                events.append(GestureEvent(name, timestamp, dict(zip(("x", "y"), cursor))))
            return RecognitionResult(events, "drag" if self._dragging else "pinch",
                                     min(1.0, elapsed / self.config.drag_hold), posture,
                                     cursor, pinch_ratio)

        prepare_threshold = self.config.pinch_open * PINCH_PREPARE_FACTOR
        cancelled = False
        if self._prepare_since is not None and (
            timestamp - self._prepare_since >= PINCH_PREPARE_TIMEOUT - 1e-9
            or pinch_ratio > prepare_threshold + PINCH_PREPARE_REOPEN
        ):
            self._resume_pointer(self._prepare_cursor)
            self._clear_prepare()
            self._ambiguous_since = None
            self._recovery_until = timestamp + INTERACTION_RECOVERY
            cancelled = True

        if pinch_closed and pinch_pose and (armed or self._prepare_since is not None):
            cursor = (self._prepare_cursor if self._prepare_cursor is not None
                      else self._recent_cursor(timestamp, points))
            second = self._is_second_tap(timestamp, cursor)
            if second or timestamp >= self._debounce_until:
                self._pinch_since = timestamp
                self._pinch_frames = 1
                self._clean_pinch = True
                self._release_at = None
                self._open_frames = 0
                self._scroll_kind = ""
                self._scroll_y = None
                self._clear_prepare()
                self._resume_anchor = None
                self._trajectory.clear()
                self._open_since = None
                if second:
                    cursor = self._last_click[1]
                self._pinch_cursor = cursor
                # A second tap inside the window is intent, not tremor: it must not
                # be swallowed by the post-click debounce at low frame rates.
                self._second_tap = second
                return RecognitionResult(events, "pinch", posture=posture, cursor=cursor,
                                         pinch_ratio=pinch_ratio)

        while self._ratios and timestamp - self._ratios[0][0] > PINCH_HISTORY + 1e-9:
            self._ratios.popleft()
        if (not cancelled and self._prepare_since is None and not pinch_closed
                and pinch_pose and armed
                and timestamp >= self._debounce_until and self._last_move is not None
                and timestamp - self._last_move[0] <= PINCH_HISTORY + 1e-9
                and pinch_ratio <= prepare_threshold and self._ratios
                and pinch_ratio < self._ratios[-1][1]
                and max(ratio for _, ratio in self._ratios) - pinch_ratio
                >= PINCH_PREPARE_DROP - 1e-9):
            self._prepare_since = timestamp
            self._prepare_cursor = self._last_move[1]
        if posture in {"pointer", "neutral"}:
            self._ratios.append((timestamp, pinch_ratio))
        else:
            self._ratios.clear()
        if self._prepare_since is not None:
            self._anchor_posture = self._posture_candidate = ""
            self._trajectory.clear()
            self._open_since = None
            return RecognitionResult(events, "pinch", posture=posture,
                                     cursor=self._prepare_cursor, pinch_ratio=pinch_ratio)

        # Scroll is an exclusive hold-to-operate mode. Every break, including
        # one uncertain frame, clears both its timer and accumulated movement.
        scroll_pose = (posture == "two_finger_scroll" and pinch_open
                       and _distance(points[4], points[12]) / scale > self.config.pinch_open)
        if scroll_pose and timestamp >= self._recovery_until:
            self._pointer_at = None
            self._last_click = None
            self._ratios.clear()
            self._trajectory.clear()
            self._open_since = None
            y = sum(points[i].y for i in (0, 5, 9, 13, 17)) / 5
            if self._scroll_kind != "two_finger_scroll":
                self._scroll_kind = "two_finger_scroll"
                self._scroll_since = timestamp
                self._scroll_y = None
                self._scroll_remainder = 0.0
            elapsed = timestamp - self._scroll_since
            if elapsed + 1e-9 >= self.config.scroll_hold:
                self._anchor_posture = self._posture_candidate = ""
                self._transition_pointer_since = None
                if self._scroll_y is not None:
                    self._scroll_remainder -= (y - self._scroll_y) * self.config.scroll_sensitivity
                    amount = int(self._scroll_remainder)
                    if amount:
                        events.append(GestureEvent("scroll", timestamp, {"amount": amount}))
                        self._scroll_remainder -= amount
                self._scroll_y = y
            cursor = self._last_move[1] if self._last_move is not None else None
            return RecognitionResult(events, "scroll" if self._scroll_y is not None
                                     else "scroll_ready",
                                     min(1.0, elapsed / self.config.scroll_hold), posture,
                                     cursor, pinch_ratio)
        if self._scroll_kind and self._last_move is not None:
            self._resume_pointer(self._last_move[1])
        self._scroll_kind = ""
        self._scroll_y = None
        self._scroll_remainder = 0.0

        swipe_enabled = extensions_enabled
        if swipe_enabled and posture == "open":
            # Palm motion is less sensitive to wrist flexion/landmark jitter
            # than using only landmark 0, while ignoring fingertip movement.
            palm = Landmark(*(sum(getattr(points[i], axis) for i in (0, 5, 9, 13, 17)) / 5
                              for axis in ("x", "y", "z")))
            self._swipe_seen_at = timestamp
            events.extend(self._swipe(palm, timestamp))
        elif (swipe_enabled and posture == "neutral" and self._open_since is not None
              and timestamp - self._swipe_seen_at <= SWIPE_POSE_GRACE + 1e-9):
            # Keep arming through a short uncertain frame, but do not measure
            # movement or emit a swipe until the open palm is observed again.
            pass
        else:
            self._trajectory.clear()
            self._open_since = None
            self._swipe_seen_at = float("-inf")

        if swipe_enabled and self._open_since is not None:
            progress = min(1.0, (timestamp - self._open_since) / self.config.swipe_stable)
            if events:
                gesture = events[-1].name
            elif timestamp - self._last_transition < SWIPE_FEEDBACK_HOLD:
                gesture = self._last_transition_name
            elif posture == "neutral":
                gesture = "swipe_uncertain"
            elif timestamp - self._last_swipe < SWIPE_FEEDBACK_HOLD:
                gesture = self._last_swipe_name
            else:
                gesture = "swipe_ready" if progress >= 1 else "swipe_prepare"
            self._pointer_at = None
            cursor = self._last_move[1] if self._last_move is not None else None
            if cursor is not None:
                self._resume_pointer(cursor)
            return RecognitionResult(events, gesture, progress, posture, cursor, pinch_ratio)

        if extensions_enabled and posture == "fist":
            progress = min(1.0, (timestamp - self._candidate_since) / self.config.transition_hold)
            gesture = (self._last_transition_name
                       if timestamp - self._last_transition < SWIPE_FEEDBACK_HOLD
                       else ("fist_ready" if self._anchor_posture == "fist" else "fist_prepare"))
            cursor = self._last_move[1] if self._last_move is not None else None
            return RecognitionResult(events, gesture, progress, posture, cursor, pinch_ratio)

        if posture == "pointer" and pinch_open:
            cursor = self._pointer_cursor(points, scale, timestamp, dt, frame_age)
            self._last_move = (timestamp, cursor)
            self._pointer_at = timestamp
            events.append(GestureEvent("move", timestamp, dict(zip(("x", "y"), cursor))))
            return RecognitionResult(events, "move", posture=posture, cursor=cursor,
                                     pinch_ratio=pinch_ratio)
        if posture not in {"pointer", "neutral"}:
            self._pointer_at = None
        cursor = self._last_move[1] if self._last_move is not None else None
        # Briefly uncertain poses emit no input. Retain filter history so
        # returning to a pointer doesn't restart the click/scroll blend.
        brief_noise = (self._adaptive and posture == "neutral" and pinch_open
                       and self._pointer_at is not None
                       and timestamp - self._pointer_at <= TRANSITION_POSE_GRACE)
        if cursor is not None and not brief_noise:
            self._resume_pointer(cursor)
        gesture = "transition_wait" if self._anchor_posture and posture == "neutral" else posture
        return RecognitionResult(events, events[-1].name if events else gesture,
                                 posture=posture, cursor=cursor, pinch_ratio=pinch_ratio)
