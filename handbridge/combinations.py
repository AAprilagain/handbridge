"""Timestamp-based two-hand gestures. Input is keyed by physical hand, not screen x."""

from collections import deque
from math import hypot

from .models import GestureEvent, HandFrame, RecognitionResult
from .profiles import EFFECT_LABELS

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

# Visual-only surprises stay outside the profile / keyboard action vocabulary.
EGG_LABELS = {
    "egg_victory": "双生烟花", "egg_rock": "霓虹节拍", "egg_pinky": "落樱",
    "egg_touch": "指尖星球", "egg_rainbow": "彩虹桥", "egg_meteor": "流星雨",
    "egg_portal": "时空门",
}
EGG_PAIRS = {
    ("combo_heart", "egg_victory"): "egg_rainbow",
    ("egg_victory", "egg_rock"): "egg_meteor",
    ("egg_rock", "egg_touch"): "egg_portal",
}


def _palm(hand):
    points = [hand.landmarks[i] for i in (0, 5, 9, 13, 17)]
    return sum(p.x for p in points) / 5, sum(p.y for p in points) / 5


def _distance(p, q):
    return hypot(p.x - q.x, p.y - q.y)


def _pair_geometry(hands):
    if len(hands.visible) != 2 or {h.handedness for h in hands.visible} != {"Left", "Right"}:
        return None
    a, b = (h.landmarks for h in hands.visible)
    if len(a) != 21 or len(b) != 21:
        return None

    sizes = [max(_distance(p[0], p[9]), _distance(p[5], p[17])) for p in (a, b)]
    size = sum(sizes) * .5
    if size < .025 or min(sizes) < .5 * max(sizes) or _distance(a[0], b[0]) < .35*size:
        return None
    return a, b, size


def heart_center(hands):
    pair = _pair_geometry(hands)
    return _heart(*pair) if pair else None


def _heart(a, b, size):
    """Two inward index tips above two meeting thumbs, in units of palm size."""
    if _distance(a[8], b[8]) > .48 * size or _distance(a[4], b[4]) > .52 * size:
        return None
    ix, iy = (a[8].x + b[8].x) / 2, (a[8].y + b[8].y) / 2
    tx, ty = (a[4].x + b[4].x) / 2, (a[4].y + b[4].y) / 2
    if not .48 * size < ty - iy < 2.25 * size or abs(ix - tx) > .68 * size:
        return None
    # Both palms must be outside the heart. Use image positions only to
    # test the shape, never to assign the user's anatomical left and right.
    cx = (ix + tx) / 2
    if (a[5].x - cx) * (b[5].x - cx) >= 0:
        return None
    for p in (a, b):
        sign = 1 if p[5].x > cx else -1
        if (sign * (p[5].x - p[8].x) < .28 * size
                or sign * (p[2].x - p[4].x) < .18 * size
                or sign * (p[6].x - p[8].x) < .12 * size
                or p[6].y > iy + .32 * size):
            return None
    return cx, (iy + ty) / 2


def _cross_center(a, b, size):
    """Intersect the two index segments. Reject an X, a distant T or crossed wrists."""
    v, h = sorted((a, b), key=lambda p: abs(p[8].x - p[5].x))
    vx, vy = v[8].x - v[5].x, v[8].y - v[5].y
    hx, hy = h[8].x - h[5].x, h[8].y - h[5].y
    if (-vy < .50*size or abs(vx) > -.63*vy
            or abs(hx) < .48*size or abs(hy) > .62*abs(hx)):
        return None
    det = vx*hy - vy*hx
    if abs(det) < .78*hypot(vx, vy)*hypot(hx, hy):
        return None
    dx, dy = h[5].x - v[5].x, h[5].y - v[5].y
    t, u = (dx*hy - dy*hx)/det, (dx*vy - dy*vx)/det
    if .12 <= t <= 1.07 and .12 <= u <= 1.07 and min(t, u) < .88:
        return v[5].x + t*vx, v[5].y + t*vy
    return None


def _finger_mask(p, scale):
    """Index to pinky, low to high bits. Folded fingertips sit near the palm."""
    return sum(1 << i for i, base in enumerate((5, 9, 13, 17))
               if _distance(p[base], p[base+3]) > .62*scale
               and _distance(p[0], p[base+3]) > _distance(p[0], p[base+1]) + .05*scale)


def _paired_seal(left, right, s, la, lb):
    """Match the remaining seals by finger pattern, palm axes and contact.

    'left' and 'right' are the user's physical hands, including in unmirrored video.
    The rules allow a gap between palms where the original pose occludes fingers.
    """
    a, b = left, right
    if _distance(a[9], b[9]) > 2.25*s:
        return ""
    dx, dy = (b[9].x-a[9].x)/s, (b[9].y-a[9].y)/s
    ax, bx = (a[9].x-a[0].x)/s, (b[9].x-b[0].x)/s
    ay, by = (a[0].y-a[9].y)/s, (b[0].y-b[9].y)/s
    if la == lb == 0 and min(ay, by) < -.40 and max(ay, by) < -.26 and abs(dy) < .65 and abs(dx) < 1.55:
        return "combo_boar"
    if la == lb == 8 and abs(dx) < 1.55 and all(
            p[20].y-p[17].y > .32*s and p[9].y-p[4].y > .16*s for p in (a, b)):
        return "combo_dragon"
    if la == lb == 10 and min(ay, by) > .35 and abs(dx) < 1.6 and abs(dy) < .6:
        return "combo_bird"
    if la in (1, 3) and lb == 8 and _distance(a[8], b[20]) < .85*s:
        return "combo_hare"
    if la == 9 and lb in (7, 15) and ay > .45 and abs(bx) > .55 and abs(dy) < 1.1:
        return "combo_ox"
    if la in (7, 15) and lb == 0 and abs(ax) > .48 and -.1 < dy < 1.1 and abs(dx) < 1.3:
        return "combo_dog"
    if la == lb == 15:
        if (ax*bx < -.30 and abs(ay) < .55 and abs(by) < .55 and -1.25 < dy < .12
                and abs(dx) < 1.35 and _distance(a[12], b[0]) < 1.65*s
                and _distance(b[12], a[0]) < 1.65*s):
            return "combo_monkey"
        # Hands reaching inward, with interleaved fingertips. Ordinary
        # parallel open palms must stay available for two-hand zoom.
        if (min(ay, by) > .29 and abs(dy) < .58 and abs(dx) < 1.75
                and (a[12].x-a[9].x)*dx > .16*s and (b[9].x-b[12].x)*dx > .16*s
                and _distance(a[12], b[12]) < .95*s):
            return "combo_snake"
    if la == 3 and lb == 0 and ay > .35 and abs(dx) < 1.3 and -1.05 < dy < .26:
        if min(_distance(a[i], b[9]) for i in (6, 8, 10, 12)) < 1.05*s:
            return "combo_rat"
    if (la == lb == 3 and min(ay, by) > .35 and .48 < dy < 1.4
            and abs(dx) < 1.25 and _distance(a[8], b[8]) < 1.5*s):
        return "combo_ram"
    return ""


def _surprise(a, b, size, la, lb):
    """Match symmetric poses. All distances are relative to the two palms."""
    if la in (0, 1) and lb in (0, 1):
        # Index tips point horizontally towards one another, not up like the
        # normal pointer, diagonally like the horse seal, or across in a T.
        # In wide video a horizontal index looks short relative to the vertical
        # palm width. Compare it with the wrist-to-knuckle axis instead.
        left, right = sorted((a, b), key=lambda p: p[5].x)
        if (left[8].x-left[5].x > .43*size and right[5].x-right[8].x > .43*size
                and -.22*size < right[8].x-left[8].x < .38*size
                and abs(left[8].y-right[8].y) < .30*size
                and all(abs(p[5].y-p[8].y) < .36*size and _distance(p[4], p[8]) > .48*size
                        and _finger_mask(p, _distance(p[0], p[9])) == 1
                        for p in (a, b))):
            return "egg_touch", ((a[8].x+b[8].x)/2, (a[8].y+b[8].y)/2)
        return "", None

    if (la != lb or la not in (3, 8, 9) or abs(a[9].x-b[9].x) < 1.35*size
            or abs(a[9].y-b[9].y) > .85*size
            or any(p[0].y-p[9].y < .45*size for p in (a, b))):
        return "", None
    if la == 3:
        # Require a splayed V on both sides. Parallel fingers remain available
        # for scrolling even when a second hand happens to be visible.
        if not all(p[5].y-p[8].y > .45*size and p[9].y-p[12].y > .45*size
                   and abs(p[8].x-p[12].x) > max(.34*size, 1.55*abs(p[5].x-p[9].x))
                   for p in (a, b)):
            return "", None
        name = "egg_victory"
    else:
        if any(p[17].y-p[20].y < .36*size for p in (a, b)):
            return "", None
        if la == 9 and any(p[5].y-p[8].y < .45*size for p in (a, b)):
            return "", None
        name = "egg_rock" if la == 9 else "egg_pinky"
    return name, ((a[9].x+b[9].x)/2, (a[9].y+b[9].y)/2 - .3*size)


def detect_effect(hands, *, surprises=True):
    """Match projected finger geometry without using screen order for handedness."""
    pair = _pair_geometry(hands)
    if not pair:
        return "", None
    a, b, size = pair
    center = _heart(a, b, size)
    if center:
        return "combo_heart", center

    left, right = (a, b) if hands.visible[0].handedness == "Left" else (b, a)
    la, lb = (_finger_mask(p, max(_distance(p[0], p[9]), _distance(p[5], p[17])))
              for p in (left, right))
    seal = _paired_seal(left, right, size, la, lb)
    if seal:
        return seal, ((a[9].x+b[9].x)/2, (a[9].y+b[9].y)/2)
    if surprises:
        egg, center = _surprise(left, right, size, la, lb)
        if egg:
            return egg, center

    # The three index-based seals need folded outer fingers.
    # Scale each finger by its own palm to tolerate a small depth offset.
    for p in (a, b):
        s = max(_distance(p[0], p[9]), _distance(p[5], p[17]))
        if (_distance(p[5], p[8]) < .56*s or _distance(p[0], p[8]) < 1.04*s
                or _distance(p[4], p[8]) < .45*s
                or any(_distance(p[i], p[i+3]) > .70*s for i in (13, 17))):
            return "", None
    center = _cross_center(a, b, size)
    if center:
        return "combo_cross", center

    if min(p[5].y - p[8].y for p in (a, b)) < .36*size:
        return "", None
    x, y = (a[8].x + b[8].x)/2, (a[8].y + b[8].y)/2
    gap = _distance(a[8], b[8])
    if (gap < .52*size and (a[5].x-x)*(b[5].x-x) < 0
            and all(abs(p[5].x-x) > .34*size and abs(p[5].x-p[8].x) > .22*size
                    and _distance(p[9], p[12]) < .69*size for p in (a, b))):
        return "combo_horse", (x, y + .27*size)
    if (gap < .84*size and .52*size < _distance(a[0], b[0]) < 2.5*size
            and all(p[5].y - p[8].y > .5*size for p in (a, b))
            and (all(p[9].y-p[12].y > .47*size and _distance(p[8], p[12]) < .62*size for p in (a, b))
                 or all(_distance(p[9], p[12]) < .64*size and abs(p[8].x-p[5].x) < .32*size
                        for p in (a, b)))):
        return "combo_tiger", (x, y + .32*size)
    return "", None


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

    def process(self, hands: HandFrame, results: dict[str, RecognitionResult], effect="", center=None):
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
        pose = (effect, effect) if effect else (results["Left"].posture, results["Right"].posture)
        if pose != self.candidate:
            self.candidate, self.since = pose, now
            self.history.clear()
            self.direction = ""
            self.last_event = ""
        if not effect and pose not in STATIC and pose not in (OPEN, FISTS):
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
            return RecognitionResult([], "combo_prepare", (now - self.since) / hold,
                                     combo_hint=f"{EFFECT_LABELS[effect]} · 请保持" if effect in EFFECT_LABELS else "",
                                     effect=effect)

        event = ""
        if pose != self.confirmed:
            if effect:
                event = effect
            elif pose in STATIC:
                event = STATIC[pose]
            elif self.confirmed in (OPEN, FISTS):
                event = "combo_open" if pose == OPEN else "combo_close"
            if event and now - self.last_fire < COOLDOWN:
                # A distinct deliberate pose may arrive before cooldown ends.
                # Keep it pending rather than marking an unfired pose confirmed.
                return RecognitionResult([], "combo_prepare", 1., effect=effect)
            if event:
                self.history.clear()
            self.confirmed = pose
        self.confirmed_at = now
        if pose == OPEN and not event and now - self.last_fire >= COOLDOWN:
            event = self._motion()
        if event:
            self.last_event, self.last_fire = event, now
            data = {"center": center} if effect else {}
            return RecognitionResult([GestureEvent(event, now, data)], event, 1., effect=effect)
        if effect:
            return RecognitionResult([], effect, 1., effect=effect)
        if pose in STATIC:
            return RecognitionResult([], STATIC[pose], 1.)
        if self.last_event and now - self.last_fire < .45:
            return RecognitionResult([], self.last_event, 1.)
        return RecognitionResult([], "combo_palms" if pose == OPEN else "combo_fists", 1.)
