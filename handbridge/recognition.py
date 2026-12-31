"""Timestamp-driven gesture recognition; no camera, GUI or desktop dependencies.

Coordinates remain normalized throughout this module. An empty landmark tuple
denotes tracking loss. Callers must release their input backend when resetting
the recognizer, as ``reset`` deliberately has no side effects.

Timing rules that make a pinch feel like a mouse button:

* approaching fingers lock the last pointer position. Holding only arms
  dragging; the hand must then move as a unit before pressing a button;
* a click is emitted on release, never after a "wait to see if it is a double
  click" delay; a second tap inside the window becomes ``double_click`` and the
  first click is already on its way, which is exactly what Windows needs to
  coalesce the pair into ``WM_LBUTTONDBLCLK``;
* a clean short pinch can click on its first clear release. Other taps
  need confirmation and very short single-frame closures are discarded.
* once a drag owns the button, palm motion steers it even in a fist. A
  re-extended index releases it. Tracking loss always releases immediately.
"""

from collections import deque
from dataclasses import dataclass
from math import acos, degrees, dist, hypot, isfinite

from .filtering import AdaptivePointer, MotionLead, PointerFilter, ScreenEdge
from .models import GestureEvent, HandSample, Landmark, RecognitionResult
from .pinch import (
    DragIntent,
    PalmDrag,
    PinchAnchor,
    PinchRelease,
    RelaxedPointing,
    TapCandidate,
    palm_center,
)
from .recovery import PointerRebase

# Internal tuning, in seconds and palm-normalized distance (not frame counts).
PINCH_HISTORY = 0.100
PINCH_PREPARE_FACTOR = 1.5
PINCH_PREPARE_DROP = 0.08
PINCH_PREPARE_TIMEOUT = 0.250
PINCH_PREPARE_REOPEN = 0.1
SLOW_TAP_GRACE = .35
MAX_WEAK_RELEASE = .25
HALF_OPEN_POINTING = .20
POINTER_RESUME = 0.150
POINTER_PREDECESSOR = 0.250
AMBIGUITY_GRACE = 0.120
INTERACTION_RECOVERY = 0.150
FIST_REST = 0.120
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
    return 0.55 + 3.8 * smoothing, 0.3 + 32.0 * smoothing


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
    show_seal_effects: bool = True
    edge_assist: bool = False
    adaptive_pointer: bool = True
    screen_aspect: float = 1.  # Physical monitor width / height, independent of camera aspect.

    def __post_init__(self) -> None:
        if type(self.adaptive_pointer) is not bool:
            raise ValueError("adaptive_pointer 必须为布尔值")
        if type(self.show_seal_effects) is not bool:
            raise ValueError("show_seal_effects 必须为布尔值")
        if type(self.edge_assist) is not bool:
            raise ValueError("edge_assist 必须为布尔值")
        if type(self.advanced_gestures) is not bool:
            raise ValueError("advanced_gestures 必须为布尔值")
        if type(self.fast_tap) is not bool:
            raise ValueError("fast_tap 必须为布尔值")
        if type(self.combo_enabled) is not bool:
            raise ValueError("combo_enabled 必须为布尔值")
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
            "combo_hold", "combo_distance", "screen_aspect",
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


def _curled(points, pip, angle, scale):
    return (angle < 125 or _distance(points[0], points[pip + 2])
            <= _distance(points[0], points[pip]) + .05 * scale)


def _oblique_index(points, scale):
    """A straight index can point across the palm axis when reaching down."""
    # Require the finger to extend away from the wrist even when its
    # projection on the wrist-to-middle-knuckle axis becomes short.
    return (_distance(points[0], points[8]) > _distance(points[0], points[6]) + .18 * scale
            and _distance(points[0], points[8]) > 1.3 * scale
            and _angle(points[5], points[6], points[7]) >= 150
            and _angle(points[6], points[7], points[8]) >= 145
            and all(_curled(points, i, _angle(points[i-1], points[i], points[i+1]), scale)
                    for i in (10, 14, 18)))


def _index_extended(points, posture, scale):
    """Allow a release with the other fingers relaxed or the index tilted."""
    return (posture == "pointer" or (
        posture != "fist" and _angle(points[5], points[6], points[7]) >= 145
        and _angle(points[6], points[7], points[8]) >= 135
        and _distance(points[0], points[8]) > _distance(points[0], points[6]) + .16 * scale
    ))


def _pointing_index(points, scale, continuing, *, move_only=False):
    """Accept a relaxed little finger without turning a scroll or palm into a move."""
    wrist = points[0]
    axis = _vector(wrist, points[9])
    length = hypot(*axis)
    if length < 1e-8:
        return False

    def reach(mcp):
        return _dot(_vector(points[mcp], points[mcp+3]), axis) / (length * scale)

    def extension(pip):
        return (_distance(wrist, points[pip+2]) - _distance(wrist, points[pip])) / scale

    # A foreshortened index can look short when the other fingers fold
    # towards the camera. Require a clear difference from both neighbours.
    index_angle = _angle(points[5], points[6], points[7])
    projected = reach(5)
    if move_only:
        # A moving hand can relax the neighbouring fingers or turn towards
        # the camera. Only continue an existing trajectory in this case.
        # A second straight finger, an open palm and a folded index must
        # still interrupt it. This evidence cannot qualify a button press.
        if (index_angle < 150 or _angle(points[6], points[7], points[8]) < 142
                or projected < .16 or extension(6) < .23
                or _distance(points[5], points[8]) < .45 * scale):
            return False
        if max(reach(9), reach(13)) < 0:
            return True
        return (index_angle >= 155 and projected > .30
                and all(_angle(points[i-1], points[i], points[i+1]) < min(150, index_angle - 14)
                        and extension(i) < extension(6) - .09 for i in (10, 14)))
    foreshortened = (index_angle >= 150 and projected > .16 and extension(6) > .21
                     and max(reach(9), reach(13)) < 0 and max(extension(10), extension(14)) < .05
                     and _distance(points[5], points[8]) < .7 * scale)
    if (projected < (.16 if continuing or foreshortened else .45) or extension(6) < .17
            or _distance(points[5], points[8]) < (.42 if foreshortened else .62) * scale
            or index_angle < 140
            or _angle(points[6], points[7], points[8]) < 132):
        return False
    for pip in (10, 14):
        angle = _angle(points[pip-1], points[pip], points[pip+1])
        dominant = index_angle - angle > 16 and projected - reach(pip-1) > .30
        if (not _curled(points, pip, angle, scale)
                and (angle >= 148 or (extension(pip) > .20 and not dominant))):
            return False
    return True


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
        curled.append(_curled(points, pip, pip_angle, scale))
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
    # A fist can put the two tips together far from the wrist (especially
    # in a side view). Test how far the index projects past its own knuckle,
    # along the palm, and whether it has folded back behind its PIP joint.
    tip = points[8]
    reach = _dot(_vector(points[5], tip), axis) / scale
    folded_back = _dot(_vector(tip, points[6]), axis) / scale
    compact = reach < .18 and folded_back > .08
    if compact and sum(curled[1:]) >= 2 and posture == "neutral":
        posture = "fist"
    pinch_allowed = posture in {"pointer", "neutral", "fist"} and not compact
    pinch_allowed = pinch_allowed and _distance(wrist, tip) > scale * .8
    if posture == "fist":
        # A tightly folded PIP can leave both tips beyond the knuckles in
        # a side view. A projecting, gently bent index is still usable.
        pinch_allowed = (pinch_allowed and reach >= .22 and folded_back < .18
                         and _angle(points[5], points[6], points[7]) >= 90)
    return posture, scale, pinch_allowed


class GestureRecognizer:
    def __init__(self, config: GestureConfig | None = None):
        self.config = config or GestureConfig()
        self.reset()

    @property
    def interacting(self) -> bool:
        """Do not let a second hand steal an active press or scroll."""
        return self._drag is not None or self._pinch_since is not None or self._scroll_y is not None

    def reset(self) -> None:
        self._last_timestamp: float | None = None
        self._pinch_since: float | None = None
        self._pinch_frames = 0
        self._clean_pinch = False
        self._uncertain_fist = False
        self._tap_candidate: TapCandidate | None = None
        self._light_contact = False
        self._release: PinchRelease | None = None
        self._drag: PalmDrag | None = None
        self._drag_intent = DragIntent(self.config.pinch_close, self.config.pinch_open)
        self._weak_since: float | None = None
        self._opening_at: float | None = None
        self._relaxed: RelaxedPointing | None = None
        self._recheck_pointer = False
        self._require_regrip = False
        # (release timestamp, click position) of the last tap, for double clicks.
        self._last_click: tuple[float, tuple[float, float]] | None = None
        self._second_tap = False
        self._debounce_until = float("-inf")
        self._pinch_cursor: tuple[float, float] | None = None
        self._ratios: deque[tuple[float, float]] = deque()
        self._aim = PinchAnchor()
        self._lead = MotionLead()
        self._last_move: tuple[float, tuple[float, float]] | None = None
        self._last_tip: Landmark | None = None
        self._pointing_palm: tuple[float, float] | None = None
        self._oblique_move = False
        aspect = self.config.screen_aspect
        self._edges = (ScreenEdge(aspect), ScreenEdge(1. / aspect)) if self.config.edge_assist else None
        self._prepare_since: float | None = None
        self._prepare_cursor: tuple[float, float] | None = None
        self._resume_anchor: tuple[float, float] | None = None
        self._resume_since: float | None = None
        self._resume_palm: tuple[float, float] | None = None
        self._rebase: PointerRebase | None = None
        self._fist_since: float | None = None
        self._brief_gap = False
        self._resume_offset = (0.0, 0.0)
        self._pointer_at: float | None = None
        self._move_only = False
        self._ambiguous_since: float | None = None
        self._recovery_until = float("-inf")
        response = self.config.smoothing
        if self.config.adaptive_pointer:
            self._filter = AdaptivePointer(response, edge_assist=self.config.edge_assist)
        else:
            self._filter = PointerFilter(*filter_tuning(response), response)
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
        events = [GestureEvent("drag_end", timestamp, {"cancelled": True})] if self._drag is not None else []
        self.reset()
        self._last_timestamp = timestamp if isfinite(timestamp) else None
        return RecognitionResult(events, "drag_end" if events else "none")

    def _map(self, x: float, y: float) -> tuple[float, float]:
        """Map image coordinates onto the active rectangle, without filtering."""
        left, top, right, bottom = self.config.movement_rect
        u, v = (x - left) / (right - left), (y - top) / (bottom - top)
        if self._edges:
            return self._edges[0](u), self._edges[1](v)
        return max(0., min(1., u)), max(0., min(1., v))

    def _cursor(self, x: float, y: float, dt: float) -> tuple[float, float]:
        return self._filter_cursor(self._map(x, y), dt)

    def _filter_cursor(self, raw: tuple[float, float], dt: float) -> tuple[float, float]:
        raw = tuple(max(0.0, min(1.0, value)) for value in raw)
        if self.config.smoothing >= 1:
            return raw
        return self._filter(*raw, dt)

    def _seed_cursor(self, position: tuple[float, float]) -> None:
        self._lead.reset()
        self._filter.reset()
        self._filter(*position, 1 / 30)

    def _restore_aim(self, timestamp, cursor, events):
        # A tentative bend may already have moved the OS cursor by a frame.
        # Return both the pointer and the overlay to the same pre-bend pixel.
        if self._last_move is not None and cursor != self._last_move[1]:
            events.append(GestureEvent("move", timestamp, dict(zip(("x", "y"), cursor))))
            self._last_move = (self._last_move[0], cursor)
            self._seed_cursor(cursor)

    def _resume_pointer(self, position: tuple[float, float], *, brief_gap=False,
                        rebase=False, previous_palm=None, after_click=False) -> None:
        if self._edges:
            for axis in self._edges:
                axis.reset()
        click_open = self.config.pinch_open if after_click and self.config.adaptive_pointer else None
        self._rebase = (PointerRebase(position, self.config.movement_rect, previous_palm,
                                      click_open=click_open)
                        if rebase else None)
        self._resume_anchor = None if rebase else position
        self._resume_since = None
        self._resume_palm = None
        self._brief_gap = brief_gap
        self._seed_cursor(position)

    def _pointer_cursor(self, points, timestamp: float, dt: float,
                        scale: float, gap: float) -> tuple[float, float]:
        tip = points[8].x, points[8].y
        if self.config.adaptive_pointer and self.config.smoothing < 1 and gap > self.config.pinch_open:
            tip = self._aim.steering_tip(timestamp, points, scale)
        raw = self._map(*tip)
        settling = self._rebase is not None and self._rebase.settling
        if self._rebase is not None:
            raw = self._rebase.update(points, raw, timestamp, dt, scale, gap, tip=tip)
            if self._rebase.done:
                self._rebase = None
        if (self._brief_gap and self._last_move is not None
                and timestamp - self._last_move[0] <= POINTER_PREDECESSOR):
            # A few uncertain frames should not restart the fade on every
            # reacquisition. Returning from a closed hand is handled above.
            self._resume_anchor = None
        self._brief_gap = False
        if self._resume_anchor is not None:
            if self._resume_since is None:
                self._resume_since = timestamp
                self._resume_offset = tuple(a - b for a, b in zip(self._resume_anchor, raw))
                if self.config.adaptive_pointer and timestamp < self._recovery_until:
                    self._resume_palm = palm_center(points)
            remaining = max(0.0, 1 - (timestamp - self._resume_since) / POINTER_RESUME)
            if self._resume_palm is not None:
                # While the index unfolds, follow hand translation rather
                # than subtracting a stale fingertip offset a second time.
                left, top, right, bottom = self.config.movement_rect
                sizes = right - left, bottom - top
                weight = min(1., remaining * 1.5)
                raw = tuple(
                    v + weight * (anchor + (now - start) / size - v)
                    for v, anchor, now, start, size in zip(
                        raw, self._resume_anchor, palm_center(points), self._resume_palm, sizes)
                )
            else:
                raw = tuple(v + offset * remaining for v, offset in zip(raw, self._resume_offset))
            if remaining == 0:
                self._resume_anchor = None
                self._resume_palm = None
        filtered = self._filter_cursor(raw, dt)
        if (not settling and self.config.adaptive_pointer and self.config.smoothing < 1
                and self._resume_anchor is None):
            return self._predict_cursor(raw, filtered, timestamp, dt)
        return filtered

    def _predict_cursor(self, raw, filtered, timestamp, dt):
        """Use the same motion lead for live, practice and replay."""
        return self._lead(filtered, timestamp)

    def _recent_cursor(self, timestamp: float,
                       points: tuple[Landmark, ...], scale: float) -> tuple[float, float]:
        # During re-entry the tip and actual pointer may be far apart.
        # A repeat tap must use the displayed point, even between moves.
        same_place = (self._rebase is not None and self._rebase.previous_palm is not None
                      and dist(self._rebase.previous_palm, palm_center(points)) < .16 * scale)
        # At 15 Hz even one intervening frame can put the visible cursor
        # outside the normal 100 ms window. Require an actual intervening
        # approach and a stationary palm, never bridge a blank tracking gap.
        closing = (self.config.adaptive_pointer and self._last_move is not None
                   and self._pointing_palm is not None and self._last_tip is not None
                   and bool(self._ratios) and self._ratios[-1][0] > self._last_move[0]
                   and timestamp - self._ratios[-1][0] <= PINCH_HISTORY + 1e-9
                   and self._ratios[-1][1] <= self.config.pinch_open
                   and dist(self._pointing_palm, palm_center(points)) < .09 * scale)
        age_limit = POINTER_PREDECESSOR if same_place or closing else PINCH_HISTORY
        if self._last_move is not None and timestamp - self._last_move[0] <= age_limit + 1e-9:
            return self._last_move[1]
        return self._map(points[8].x, points[8].y)

    def _clear_prepare(self) -> None:
        self._aim.reset()
        self._tap_candidate = None
        self._prepare_since = None
        self._prepare_cursor = None
        self._ratios.clear()

    def _relaxed_move(self, time, dt, points, ratio):
        """Resume from a discarded half-open hold without firing a button."""
        rect = self.config.movement_rect
        cursor = self._filter_cursor(self._relaxed.position(points, rect, dt), dt)
        self._pointer_at = time
        self._move_only = False
        self._last_move = time, cursor
        self._last_tip = points[8]
        self._pointing_palm = palm_center(points)
        self._resume_anchor = None
        self._rebase = PointerRebase(cursor, rect, palm_center(points))
        event = GestureEvent("move", time, {"x": cursor[0], "y": cursor[1]})
        return RecognitionResult([event], "move", posture="pointer", cursor=cursor, pinch_ratio=ratio)

    def _end_pinch(self, timestamp: float, cursor: tuple[float, float], points=None, *,
                   after_click=False) -> None:
        self._pinch_since = None
        self._pinch_frames = 0
        self._clean_pinch = False
        self._uncertain_fist = False
        self._light_contact = False
        self._release = None
        self._drag = None
        self._drag_intent.reset()
        self._weak_since = None
        self._opening_at = None
        self._relaxed = None
        self._recheck_pointer = False
        self._require_regrip = False
        self._second_tap = False
        self._pinch_cursor = None
        self._clear_prepare()
        self._last_move = (timestamp, cursor)
        self._last_tip = None
        self._pointing_palm = None
        self._oblique_move = False
        self._ambiguous_since = None
        self._recovery_until = timestamp + INTERACTION_RECOVERY
        # A valid release may be followed immediately by the second tap.
        self._pointer_at = timestamp
        self._resume_pointer(cursor, rebase=points is not None, after_click=after_click,
                             previous_palm=palm_center(points) if points is not None else None)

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

    def _cancel_interaction(self, timestamp: float) -> None:
        """Discard an uncommitted contact. Active drags have their own release path."""
        self._end_pinch(timestamp, self._pinch_cursor or self._prepare_cursor)
        self._pointer_at = None
        self._last_click = None
        self._clear_competitors()

    def _move_drag(self, timestamp, dt, points, posture, gap, events):
        raw = self._drag.move(points, self.config.movement_rect)
        cursor = self._pinch_cursor = self._filter_cursor(raw, dt)
        events.append(GestureEvent("drag", timestamp, {"x": cursor[0], "y": cursor[1]}))
        return RecognitionResult(events, "drag", 1., posture, cursor, gap, pinch_phase="closed")

    def _start_drag(self, origin, timestamp, dt, points, posture, gap, events):
        cursor = self._pinch_cursor
        self._drag = PalmDrag(origin, cursor)
        self._drag_intent.reset()
        self._relaxed = None
        self._seed_cursor(cursor)
        self._last_click = None
        self._second_tap = False
        # Press at the locked aim before consuming any palm travel.
        events.append(GestureEvent("drag_start", timestamp, {"x": cursor[0], "y": cursor[1]}))
        return self._move_drag(timestamp, dt, points, posture, gap, events)

    def _continue_drag(self, timestamp, dt, points, posture, scale, gap, events):
        extended = _index_extended(points, posture, scale)
        if not self._drag.released(extended, gap, self.config):
            return self._move_drag(timestamp, dt, points, posture, gap, events)

        # Neither unfolding the index nor changing the palm pose to release
        # should alter the final drop position or deliver a second click.
        cursor = self._pinch_cursor
        data = {"x": cursor[0], "y": cursor[1]}
        if posture == "open":
            # Opening the entire palm releases the button, but must not run
            # a drop shortcut when preparing a two-hand gesture.
            data["cancelled"] = True
        events.append(GestureEvent("drag_end", timestamp, data))
        self._debounce_until = timestamp + self.config.release_debounce
        self._end_pinch(timestamp, cursor, points)
        return RecognitionResult(events, "drag_end", posture=posture, cursor=cursor, pinch_ratio=gap)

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

    def _tap_expired(self, released: float) -> bool:
        """Whether the held contact is already ineligible for a click."""
        if released - self._pinch_since < self.config.drag_hold:
            return False
        # A slow tap may cross the hold threshold. Judge when release began,
        # so the time spent opening (particularly at 15 fps) doesn't count
        # as holding. A lingering half-open hand still cannot finish a tap.
        weak = self._weak_since if self._weak_since is not None else released
        opening = self._opening_at if self._opening_at is not None else weak
        return (opening - self._pinch_since > self.config.drag_hold + SLOW_TAP_GRACE + 1e-9
                or released - weak > MAX_WEAK_RELEASE + 1e-9)

    def _finish_tap(self, timestamp: float, position: tuple[float, float]) -> list[GestureEvent]:
        """Decide between a click, the second half of a double click, and a discard."""
        released = self._release.start if self._release is not None else timestamp
        held = released - self._pinch_since
        if self._tap_expired(released):
            return []
        # One frame at 30/60 Hz is shorter than any deliberate tap; at very low
        # frame rates a single frame already spans the threshold, so the count
        # and the duration must both be given a chance to qualify.
        if self._uncertain_fist or (self._pinch_frames < 2 and held + 1e-9 < self.config.min_tap):
            return []
        return self._commit_tap(timestamp, position)

    def _commit_tap(self, timestamp, position):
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

    def _check_candidate(self, timestamp, dt, points, scale, posture, gap, closed, events):
        """A shallow or compact pinch needs a whole close-and-reopen sequence.

        Keep the uncertainty separate from the ordinary button state. In
        particular a long, ambiguous hold can never turn into a drag.
        """
        tap = self._tap_candidate
        close, opened = self.config.pinch_close, self.config.pinch_open
        near = close + min(.10, .625 * (opened - close))
        angle = _angle(points[5], points[6], points[7])
        reach = _distance(points[0], points[8]) / scale
        plausible = (posture in {"pointer", "neutral", "fist"} and reach >= 1.
                     and angle >= 110 and dt <= PINCH_HISTORY + 1e-9)
        if tap is None:
            # A single near frame only counts in a measured approach. For
            # a compact pose require multiple near samples instead.
            approach = (self._prepare_since is not None and bool(self._ratios)
                        and timestamp - self._ratios[-1][0] <= PINCH_HISTORY
                        and self._ratios[-1][1] > gap + PINCH_PREPARE_DROP
                        and posture in {"pointer", "neutral"} and close <= gap <= near)
            compact = posture == "fist" and gap <= opened
            if not plausible or not (approach or compact):
                return None
            tap = self._aim.candidate(timestamp, points, scale, gap)
            if tap is None:
                return None
            self._tap_candidate = tap
            self._prepare_since = timestamp
            self._prepare_cursor = tap.cursor
            self._clear_competitors()
            self._restore_aim(timestamp, tap.cursor, events)
        else:
            elapsed = timestamp - tap.start
            invalid = (not plausible or not tap.continuous(points, scale)
                       or elapsed >= min(.35, self.config.drag_hold))
            if not invalid and closed:
                # Only an unambiguous physical closure may take over the
                # ordinary pinch/hold path, starting its own hold timer.
                self._tap_candidate = None
                self._prepare_since = timestamp
                return None
            if not invalid and gap >= max(opened, .50) and posture != "fist":
                if not tap.released:
                    invalid = (tap.minimum > near or elapsed < self.config.min_tap
                               or tap.near_frames < 2)
                if not invalid and reach > 1.26 and angle >= 136:
                    tap.released += 1
                    if tap.released >= max(2, self.config.pinch_confirm):
                        self._second_tap = self._is_second_tap(tap.start, tap.cursor)
                        events.extend(self._commit_tap(timestamp, tap.cursor))
                        self._end_pinch(timestamp, tap.cursor, points, after_click=True)
                        return RecognitionResult(events, events[-1].name, posture=posture,
                                                 cursor=tap.cursor, pinch_ratio=gap)
                elif tap.released:
                    invalid = True
            elif tap.released:
                invalid = True
            elif gap <= max(opened, .50):
                tap.minimum = min(tap.minimum, gap)
                tap.near_frames += 1
            if invalid:
                self._cancel_interaction(timestamp)
                return RecognitionResult(events, "rest", posture=posture, cursor=tap.cursor,
                                         pinch_ratio=gap)
        return RecognitionResult(events, "pinch", posture=posture, cursor=tap.cursor,
                                 pinch_ratio=gap, pinch_phase="candidate")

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
        # A few ambiguous frames during a sweep do not constitute a rest.
        if posture != "fist":
            self._fist_since = None
        elif self._fist_since is None:
            self._fist_since = timestamp
        rested = self._fist_since is not None and timestamp - self._fist_since >= FIST_REST - 1e-9
        if posture == "none":
            events.extend(self._lost(timestamp).events)
            return RecognitionResult(events, "drag_end" if events else "none")
        pinch_ratio = _distance(points[4], points[8]) / scale
        if self._drag is not None:
            # Do not let the pre-click ambiguity timer, fist shortcuts or a
            # noisy thumb steal an already held button.
            return self._continue_drag(timestamp, dt, points, posture, scale, pinch_ratio, events)
        pinch_closed = pinch_ratio < self.config.pinch_close
        pinch_open = pinch_ratio > self.config.pinch_open
        middle = (self.config.pinch_close + self.config.pinch_open) / 2
        margin = .2 * (self.config.pinch_open - self.config.pinch_close)
        near_open = self.config.pinch_open - margin
        pointed = posture == "pointer" and pinch_allowed and dt <= PINCH_HISTORY + 1e-9
        # A pointer seen on the frame cancelling a fist interruption must
        # persist for another frame. It may arm a NEW tap, never save the old one.
        rearmed = self._recheck_pointer and pointed and pinch_ratio >= near_open
        self._recheck_pointer = False
        if self._relaxed is not None and self._relaxed.started is not None:
            if (pointed and middle <= pinch_ratio <= self.config.pinch_open + margin
                    and timestamp - self._relaxed.started <= HALF_OPEN_POINTING
                    and dist(self._pointing_palm, palm_center(points)) < .10 * scale):
                return self._relaxed_move(timestamp, dt, points, pinch_ratio)
            self._relaxed = None
        if rearmed and not pinch_open:
            self._require_regrip = True
        if self._require_regrip:
            # A partial reopening can re-establish steering. It takes two
            # fresh contacts to press again, even at a low sampling rate.
            if self._pinch_since is not None:
                if not (pinch_closed and pinch_allowed and dt <= PINCH_HISTORY + 1e-9):
                    cursor = self._pinch_cursor
                    self._cancel_interaction(timestamp)
                    return RecognitionResult(events, "rest", posture=posture,
                                             cursor=cursor, pinch_ratio=pinch_ratio)
                self._require_regrip = False
            elif pointed and pinch_open:
                self._require_regrip = False
        midpoint = ((points[4].x + points[8].x) / 2, (points[4].y + points[8].y) / 2)
        prepared = self._prepare_since is not None
        interacting = prepared or self._pinch_since is not None
        armed = (self._pointer_at is not None and not self._move_only
                 and timestamp - self._pointer_at <= POINTER_PREDECESSOR + 1e-9)
        # A hand entering already pinched can be labelled and used in a
        # two-hand rule, but cannot click or arm a fist shortcut.
        if pinch_allowed and pinch_closed and not (armed or interacting):
            posture = "pinch"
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
        # A bent but protruding index can still complete an armed pinch.
        pinch_pose = pinch_allowed and (posture != "fist" or (
            (armed or interacting) and pinch_ratio <= self.config.pinch_open * PINCH_PREPARE_FACTOR
        ))

        if self._tap_candidate is not None or (
                self.config.adaptive_pointer and not self._require_regrip and self._pinch_since is None
                and self._ambiguous_since is None and (armed or prepared)
                and timestamp >= max(self._debounce_until, self._recovery_until)
                and not (pinch_pose and pinch_closed)
                and (prepared or (posture == "fist" and not pinch_allowed and not extensions_enabled))):
            candidate = self._check_candidate(timestamp, dt, points, scale, posture, pinch_ratio,
                                              pinch_pose and pinch_closed, events)
            if candidate is not None:
                return candidate

        if interacting:
            self._clear_competitors()
            # Once a real grip has reached "ready", the user may fold the
            # index before starting to travel. Do not infer a new pinch or
            # a click from a fist alone, or reuse any pre-fold movement.
            if (posture == "fist" and self._pinch_since is not None
                    and not self._uncertain_fist and not self._light_contact):
                self._drag_intent.try_fold(timestamp)
            if self._drag_intent.folded:
                cursor = self._pinch_cursor
                if pinch_open and _index_extended(points, posture, scale):
                    self._end_pinch(timestamp, cursor, points)
                    return RecognitionResult(events, "rest", posture=posture, cursor=cursor,
                                             pinch_ratio=pinch_ratio)
                origin = self._drag_intent.origin(timestamp, points, scale, midpoint, pinch_ratio, True)
                if origin is not None:
                    return self._start_drag(origin, timestamp, dt, points, posture, pinch_ratio, events)
                return RecognitionResult(events, "pinch", 1., posture, cursor, pinch_ratio,
                                         pinch_phase="ready")
            if self._relaxed is not None:
                if not pointed or pinch_ratio <= middle:
                    self._relaxed.pointing_since = None
                elif self._relaxed.pointing_since is None:
                    self._relaxed.pointing_since = timestamp
            if not pinch_pose or dt > PINCH_HISTORY + 1e-9:
                self._clean_pinch = False
                self._drag_intent.reset()
                self._opening_at = None
            expired = (self._ambiguous_since is not None
                       and timestamp - self._ambiguous_since >= AMBIGUITY_GRACE - 1e-9)
            # A brief tracking flicker may return to a closed pinch. Going
            # directly from a compact fist to a pointing hand is not a tap.
            aborted = (self._pinch_since is not None and self._ambiguous_since is not None
                       and pinch_open)
            if expired or not pinch_pose or aborted:
                if self._ambiguous_since is None:
                    self._ambiguous_since = timestamp
                if expired or aborted:
                    cursor = self._pinch_cursor or self._prepare_cursor
                    check = (self.config.adaptive_pointer and aborted and not expired
                             and pointed and not self._light_contact)
                    self._cancel_interaction(timestamp)
                    self._recheck_pointer = check
                    return RecognitionResult(events, "rest", posture=posture,
                                             cursor=cursor, pinch_ratio=pinch_ratio)
                # Keep other gestures out during a brief ambiguous contact.
                return RecognitionResult(events, "rest" if posture == "fist" else "pinch",
                                         posture=posture,
                                         cursor=self._pinch_cursor or self._prepare_cursor,
                                         pinch_ratio=pinch_ratio)
            self._ambiguous_since = None

        if self._pinch_since is not None:
            self._anchor_posture = ""
            self._posture_candidate = ""
            elapsed = timestamp - self._pinch_since
            if self._light_contact:
                # A shallow side-on closure is eligible for a short tap
                # only. A real hold must reach the normal close threshold.
                if (posture not in {"neutral", "pointer"} or dt > PINCH_HISTORY + 1e-9
                        or (not pinch_closed and elapsed >= min(.35, self.config.drag_hold))):
                    cursor = self._pinch_cursor
                    self._cancel_interaction(timestamp)
                    return RecognitionResult(events, "rest", posture=posture,
                                             cursor=cursor, pinch_ratio=pinch_ratio)
                if pinch_closed:
                    self._light_contact = False
                    self._pinch_since = timestamp
                    self._pinch_frames = 0
                    elapsed = 0.
                else:
                    pinch_open = pinch_open and posture == "pointer"
            if (self.config.adaptive_pointer
                    and self._weak_since is None and self._release is None
                    and pinch_ratio > middle):
                self._opening_at = self._drag_intent.opening_onset(timestamp, pinch_ratio)
            # During a side-on tap the tips can visibly separate without
            # returning to the frontal open distance. Only accept a rebound
            # for an already confirmed, angled tap with a re-extended index.
            # Keep normal release thresholds for dragging and frontal taps.
            side_release = (
                self._oblique_move and not self._light_contact
                and not pinch_open
                and posture == "neutral" and self._pinch_frames >= 2
                and pinch_ratio > (self.config.pinch_close + self.config.pinch_open) / 2
                and _oblique_index(points, scale)
            )
            # One clearly open frame can be followed by samples only a
            # fraction below the threshold. Require a third confirming frame
            # for that case. A single rebound never completes a weak tap.
            near_release = (self.config.adaptive_pointer and not pinch_open
                            and not self._light_contact and not self._oblique_move
                            and self._release is not None and pointed
                            and self._release.allows_partial(timestamp)
                            and self._pinch_frames >= 3 and not self._uncertain_fist
                            and pinch_ratio >= self.config.pinch_open - .1 * (
                                self.config.pinch_open - self.config.pinch_close))
            if pinch_open or side_release or near_release:
                self._drag_intent.reset()
                # Opening fingers must not change the locked tap position.
                cursor = (self._pinch_cursor if self._pinch_cursor is not None
                          else self._cursor(*midpoint, dt))
                if self._release is None:
                    self._release = PinchRelease(timestamp, pinch_ratio)
                confirmed = self._release.observe(
                    timestamp, pinch_ratio, self.config,
                    near=near_release, side=side_release or self._light_contact,
                )
                if confirmed or self._can_confirm_tap_early(posture, pinch_ratio, elapsed):
                    completed = self._finish_tap(timestamp, cursor)
                    events.extend(completed)
                    rebase = completed or elapsed >= self.config.drag_hold
                    self._end_pinch(timestamp, cursor, points if rebase else None,
                                    after_click=bool(completed))
                    if side_release or not completed:
                        # Partial or discarded closures cannot arm another
                        # press. Require an explicit pointer before rearming.
                        self._pointer_at = None
                    if not completed:
                        self._last_click = None
                        return RecognitionResult(events, "rest", posture=posture,
                                                 cursor=cursor, pinch_ratio=pinch_ratio)
                else:
                    self._clean_pinch = False
                return RecognitionResult(events, events[-1].name if events else "pinch",
                                         posture=posture, cursor=cursor,
                                         pinch_ratio=pinch_ratio,
                                         pinch_phase="" if events else "release")
            self._release = None
            self._pinch_frames += 1
            if pinch_closed:
                self._uncertain_fist = False
            self._clean_pinch = self._clean_pinch and pinch_closed
            cursor = self._pinch_cursor
            ready = elapsed + 1e-9 >= self.config.drag_hold
            if ready and self._uncertain_fist:
                self._cancel_interaction(timestamp)
                return RecognitionResult(events, "rest", posture=posture, cursor=cursor,
                                         pinch_ratio=pinch_ratio)

            # The upper half of the hysteresis band keeps an existing drag
            # alive, but is too close to release to *start* a drag.
            origin = None
            if pinch_ratio > middle:
                self._drag_intent.reset()
                if self._weak_since is None:
                    self._weak_since = timestamp
                relaxed = self._relaxed
                if (relaxed is not None and relaxed.pointing_since is not None
                        and timestamp - relaxed.pointing_since > HALF_OPEN_POINTING
                        and self._tap_expired(timestamp)):
                    # This hold can no longer click. After sustained
                    # index extension, let the user aim and squeeze again
                    # even if the thumb never crossed the open threshold.
                    self._cancel_interaction(timestamp)
                    self._relaxed = relaxed
                    self._require_regrip = True
                    relaxed.started = timestamp
                    return self._relaxed_move(timestamp, dt, points, pinch_ratio)
            else:
                self._weak_since = None
                self._opening_at = None
                origin = self._drag_intent.origin(timestamp, points, scale, midpoint,
                                                 pinch_ratio, ready)
            if origin is not None:
                return self._start_drag(origin, timestamp, dt, points, posture, pinch_ratio, events)
            return RecognitionResult(events, "pinch", min(1., elapsed / self.config.drag_hold),
                                     posture, cursor, pinch_ratio, pinch_phase=(
                                         "candidate" if self._light_contact or self._uncertain_fist
                                         else "ready" if ready else "closed"))

        close, opened = self.config.pinch_close, self.config.pinch_open
        near = close + min(.3 * close, .45 * (opened - close))
        prepare_threshold = opened * PINCH_PREPARE_FACTOR
        timeout = PINCH_PREPARE_TIMEOUT
        # Allow one more sampling interval near contact only while the
        # hand is still near the intended aim. Never extend a sweeping lock.
        if (self.config.adaptive_pointer and self._prepare_since is not None
                and pinch_ratio <= near and dt <= PINCH_HISTORY and self._last_tip is not None
                and self._pointing_palm is not None
                and dist(self._pointing_palm, palm_center(points)) <= .10 * scale
                and _distance(points[8], self._last_tip) < .35 * scale):
            timeout += PINCH_HISTORY
        cancelled = False
        if self._prepare_since is not None and (
            timestamp - self._prepare_since >= timeout - 1e-9
            or pinch_ratio > prepare_threshold + PINCH_PREPARE_REOPEN
        ):
            self._resume_pointer(self._prepare_cursor, rebase=self._rebase is not None)
            self._clear_prepare()
            self._ambiguous_since = None
            self._recovery_until = timestamp + INTERACTION_RECOVERY
            cancelled = True

        # In a side view the tracker sometimes leaves a gap between touching
        # tips. Require a detected approach, two consecutive near-contact
        # samples, and an extended index with three folded fingers. Neither a
        # resting hand nor a fist can start this alternative tap path.
        correction = None
        sweeping = False
        if (self.config.adaptive_pointer and armed and pinch_pose and not cancelled
                and self._prepare_since is None and timestamp >= self._debounce_until):
            correction = self._aim.position(timestamp, points, scale, pinch_ratio)
            # A sideways sweep can shorten the observed gap by foreshortening.
            # Keep steering through a shallow dip, but respect actual flexion
            # and never bypass contact or a pinch that already owns the cursor.
            sweeping = (posture == "pointer" and correction is None
                        and pinch_ratio >= near_open
                        and pinch_ratio <= prepare_threshold
                        and self._aim.translating(timestamp, points, scale))
        elif not armed or not pinch_pose:
            self._aim.reset()
        light = (self._prepare_since is not None and posture == "neutral"
                 and self._last_tip is not None and _distance(points[8], self._last_tip) < .2 * scale
                 and close <= pinch_ratio <= near and dt <= PINCH_HISTORY
                 and bool(self._ratios) and timestamp - self._ratios[-1][0] <= PINCH_HISTORY
                 and close <= self._ratios[-1][1] <= near
                 and _oblique_index(points, scale))
        if (pinch_closed or light) and pinch_pose and (armed or self._prepare_since is not None):
            cursor = (self._prepare_cursor or correction or self._recent_cursor(timestamp, points, scale))
            second = self._is_second_tap(timestamp, cursor)
            if second or timestamp >= self._debounce_until:
                self._light_contact = light
                self._pinch_since = self._ratios[-1][0] if light else timestamp
                self._pinch_frames = 2 if light else 1
                self._clean_pinch = not light
                # One folded frame just below the threshold followed by
                # hovering in the hysteresis band is not reliable contact.
                self._uncertain_fist = posture == "fist"
                self._release = None
                self._scroll_kind = ""
                self._scroll_y = None
                self._clear_prepare()
                self._resume_anchor = None
                self._rebase = None
                self._trajectory.clear()
                self._open_since = None
                if second:
                    cursor = self._last_click[1]
                elif correction is not None:
                    self._restore_aim(timestamp, correction, events)
                self._pinch_cursor = cursor
                if self.config.adaptive_pointer and not (light or self._uncertain_fist):
                    self._relaxed = RelaxedPointing(points, cursor)
                # A second tap inside the window is intent, not tremor: it must not
                # be swallowed by the post-click debounce at low frame rates.
                self._second_tap = second
                return RecognitionResult(events, "pinch", posture=posture, cursor=cursor,
                                         pinch_ratio=pinch_ratio, pinch_phase=(
                                             "candidate" if light or self._uncertain_fist or self._require_regrip
                                             else "closed"))

        while self._ratios and timestamp - self._ratios[0][0] > PINCH_HISTORY + 1e-9:
            self._ratios.popleft()
        if (not cancelled and not sweeping and not self._require_regrip
                and self._prepare_since is None and not pinch_closed
                and pinch_pose and armed
                and timestamp >= self._debounce_until and self._last_move is not None
                and timestamp - self._last_move[0] <= PINCH_HISTORY + 1e-9
                and pinch_ratio <= prepare_threshold and self._ratios
                and pinch_ratio < self._ratios[-1][1]
                and max(ratio for _, ratio in self._ratios) - pinch_ratio
                >= PINCH_PREPARE_DROP - 1e-9):
            self._prepare_since = timestamp
            self._prepare_cursor = correction or self._last_move[1]
            if correction is not None:
                self._restore_aim(timestamp, correction, events)
        if posture in {"pointer", "neutral"}:
            self._ratios.append((timestamp, pinch_ratio))
        else:
            self._ratios.clear()
        if self._prepare_since is not None:
            self._anchor_posture = self._posture_candidate = ""
            self._trajectory.clear()
            self._open_since = None
            return RecognitionResult(events, "pinch", posture=posture,
                                     cursor=self._prepare_cursor, pinch_ratio=pinch_ratio,
                                     pinch_phase="approach")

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
            if cursor is not None and rested:
                self._resume_pointer(cursor, rebase=True, previous_palm=palm_center(points))
            return RecognitionResult(events, gesture, progress, posture, cursor, pinch_ratio)

        # Continue an established move through foreshortening. A side-on
        # frame alone cannot start a move or override another gesture.
        oblique = (posture == "neutral" and not self._anchor_posture
                   and self._last_move is not None and timestamp - self._last_move[0] <= .16
                   and self._pointer_at is not None and timestamp >= self._recovery_until
                   and pinch_ratio > max(.45, self.config.pinch_open)
                   and _oblique_index(points, scale))
        relaxed = (self.config.adaptive_pointer and posture == "neutral"
                   and not self._anchor_posture and pinch_open and pinch_ratio > .45
                   and timestamp >= self._recovery_until
                   and _pointing_index(points, scale, armed))
        pointing = (posture == "pointer" and pinch_open) or rearmed or sweeping or oblique or relaxed
        follow = (not pointing and self.config.adaptive_pointer and posture == "neutral"
                  and not self._anchor_posture and self._pointer_at is not None
                  and self._last_move is not None and timestamp - self._last_move[0] <= .16
                  and timestamp >= self._recovery_until and correction is None
                  and pinch_ratio > max(.45, self.config.pinch_open)
                  and _pointing_index(points, scale, True, move_only=True))
        if pointing or follow:
            if correction is None:
                cursor = self._pointer_cursor(points, timestamp, dt, scale, pinch_ratio)
                if follow:
                    self._clear_prepare()
                elif self.config.adaptive_pointer:
                    self._aim.remember(timestamp, cursor, points, scale, pinch_ratio)
            else:
                cursor = correction
                self._seed_cursor(cursor)
            self._last_move = (timestamp, cursor)
            self._last_tip = points[8] if pointing else None
            self._pointing_palm = palm_center(points) if pointing else None
            self._move_only = follow
            if pointing:
                self._pointer_at = timestamp
            self._oblique_move = oblique
            events.append(GestureEvent("move", timestamp, dict(zip(("x", "y"), cursor))))
            return RecognitionResult(events, "move", posture=posture, cursor=cursor,
                                     pinch_ratio=pinch_ratio)
        if correction is not None:
            self._restore_aim(timestamp, correction, events)
        if posture not in {"pointer", "neutral"}:
            self._pointer_at = None
        cursor = self._last_move[1] if self._last_move is not None else None
        if cursor is not None:
            brief = (self.config.adaptive_pointer and posture == "neutral"
                     and armed and timestamp >= self._recovery_until)
            # A half-open hand can alternate between neutral, pointer and
            # fist before the first reliable move. Keep the held position.
            # Active scroll and swipe modes have already returned above.
            rebase = rested or self._rebase is not None
            self._resume_pointer(cursor, brief_gap=brief and not rebase, rebase=rebase,
                                 previous_palm=palm_center(points) if rebase else None)
        gesture = "transition_wait" if self._anchor_posture and posture == "neutral" else posture
        if posture == "pinch":
            gesture = "pinch_idle"
        return RecognitionResult(events, events[-1].name if events else gesture,
                                 posture=posture, cursor=cursor, pinch_ratio=pinch_ratio)
