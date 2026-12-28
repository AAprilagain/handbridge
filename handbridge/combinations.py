"""Timestamp-based two-hand gestures. Input is keyed by physical hand, not screen x."""

from collections import deque
from math import hypot

from .models import GestureEvent, HandFrame, RecognitionResult

OPEN = ("open", "open")
FISTS = ("fist", "fist")
STATIC = {
    ("open", "fist"): "combo_left_open",
    ("fist", "open"): "combo_right_open",
}
MAX_GAP = .22
SEQUENCE_WINDOW = 1.2
MOTION_WINDOW = .85
COOLDOWN = .30
CORE_ACTIONS = {"click", "double_click", "drag_start", "drag", "drag_end", "scroll"}


def _palm(hand):
    points = [hand.landmarks[i] for i in (0, 5, 9, 13, 17)]
    return sum(p.x for p in points) / 5, sum(p.y for p in points) / 5


class CombinationRecognizer:
    def __init__(self, hold=.20, distance=.12):
        self.hold = hold
        self.distance = distance
        self.history = deque()
        self.last_fire = float("-inf")
        self.reset()

    def reset(self):
        self.last_time = None
        self.candidate = self.confirmed = None
        self.since = self.confirmed_at = 0.
        self.direction = ""
        self.last_event = ""
        self.history.clear()

    def _motion(self):
        """Require opposing travel along the axis between the original palms."""
        now, left, right = self.history[-1]
        while now - self.history[0][0] > MOTION_WINDOW:
            self.history.popleft()
        start, a, b = self.history[0]
        dx, dy = b[0] - a[0], b[1] - a[1]
        initial = hypot(dx, dy)
        if initial < .06 or now - start < .08:
            return ""
        x, y = right[0] - left[0], right[1] - left[1]
        if x * dx + y * dy <= 0:  # crossed hands
            self.history.clear()
            return ""
        delta = hypot(x, y) - initial
        if abs(delta) < self.distance:
            return ""
        sign = 1 if delta > 0 else -1
        # A shared translation or a single waving hand is not a zoom.
        travel_a = (a[0] - left[0]) * dx + (a[1] - left[1]) * dy
        travel_b = (right[0] - b[0]) * dx + (right[1] - b[1]) * dy
        if min(sign * travel_a, sign * travel_b) < .25 * self.distance * initial:
            return ""
        direction = "combo_spread" if delta > 0 else "combo_together"
        if direction == self.direction:
            return ""
        self.direction = direction
        self.history.clear()
        self.history.append((now, left, right))
        return direction

    def process(self, hands: HandFrame, results: dict[str, RecognitionResult]):
        """Return None when the primary hand should keep its normal behavior."""
        now = hands.primary.timestamp
        if results.keys() != {"Left", "Right"}:
            if self.last_time is not None:
                self.reset()
            return None
        if any(r.gesture in {"pinch", "drag", "rest"} or any(e.name in CORE_ACTIONS for e in r.events)
               for r in results.values()):
            self.reset()
            return None
        if self.last_time is not None:
            if now < self.last_time:
                self.last_fire = float("-inf")
                self.reset()
            elif now - self.last_time > MAX_GAP:
                self.reset()
        self.last_time = now
        pose = (results["Left"].posture, results["Right"].posture)
        if pose != self.candidate:
            self.candidate, self.since = pose, now
            self.history.clear()
            self.direction = ""
            self.last_event = ""
        if pose not in STATIC and pose not in (OPEN, FISTS):
            # Brief intermediate finger positions may bridge an open/close
            # transition. A deliberate pointer or scroll returns to single mode.
            neutral = all(p in {"open", "fist", "neutral"} for p in pose)
            grace = SEQUENCE_WINDOW if neutral and self.confirmed in (OPEN, FISTS) else .15
            if self.confirmed and now - self.confirmed_at <= grace:
                return RecognitionResult([], "combo_changing")
            self.reset()
            return None

        if pose == OPEN and (not self.history or self.history[-1][0] != now):
            palms = {h.handedness: _palm(h) for h in hands.visible}
            self.history.append((now, palms["Left"], palms["Right"]))
        if self.confirmed and now - self.confirmed_at > SEQUENCE_WINDOW:
            self.confirmed = None
        # If one hand opens a little sooner, give the second time to catch up.
        hold = self.hold
        if pose in STATIC and self.confirmed in (OPEN, FISTS):
            hold = max(hold, .35)
        if now - self.since + 1e-9 < hold:
            return RecognitionResult([], "combo_prepare", (now - self.since) / hold)

        event = ""
        if pose != self.confirmed:
            if pose in STATIC:
                event = STATIC[pose]
            elif self.confirmed in (OPEN, FISTS):
                event = "combo_open" if pose == OPEN else "combo_close"
            if event and now - self.last_fire < COOLDOWN:
                # A distinct deliberate pose may arrive before cooldown ends.
                # Keep it pending rather than marking an unfired pose confirmed.
                return RecognitionResult([], "combo_prepare", 1.)
            if event:
                self.history.clear()
            self.confirmed = pose
        self.confirmed_at = now
        if pose == OPEN and not event and now - self.last_fire >= COOLDOWN:
            event = self._motion()
        if event:
            self.last_event, self.last_fire = event, now
            return RecognitionResult([GestureEvent(event, now)], event, 1.)
        if pose in STATIC:
            return RecognitionResult([], STATIC[pose], 1.)
        if self.last_event and now - self.last_fire < .45:
            return RecognitionResult([], self.last_event, 1.)
        return RecognitionResult([], "combo_palms" if pose == OPEN else "combo_fists", 1.)
