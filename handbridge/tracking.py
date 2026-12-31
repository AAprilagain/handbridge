"""MediaPipe adapters. Native vision libraries are imported only when preview starts."""

from dataclasses import replace
from pathlib import Path

from .dpi import motion_guide
from .models import HandFrame, HandSample, Landmark

MODEL_PATH = Path(__file__).parent / "assets" / "hand_landmarker.task"
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class HandTracker:
    def __init__(self, backend="tasks", dominant_hand="Any", model_path=None, *, mirrored=False):
        import mediapipe as mp

        self.mp = mp
        self.backend = backend
        self._model_path = Path(model_path) if model_path else MODEL_PATH
        self.dominant_hand = dominant_hand
        self.mirrored = mirrored
        self._active_side = None
        self._last_ms = -1
        self.hand_limit = 2
        self.detector = self._create_detector(self.hand_limit)

    def set_hand_limit(self, limit: int) -> bool:
        """Change the video graph on its worker thread, keeping the camera open."""
        if limit not in (1, 2):
            raise ValueError("手部检测数量必须为 1 或 2")
        if self.hand_limit == limit:
            return False
        replacement = self._create_detector(limit)
        old, self.detector = self.detector, replacement
        self.hand_limit = limit
        old.close()
        return True

    def _create_detector(self, limit):
        mp = self.mp
        if self.backend == "legacy":
            if not hasattr(mp, "solutions"):
                raise RuntimeError("此 MediaPipe 版本不提供旧接口，请选择 Tasks 检测器。")
            return mp.solutions.hands.Hands(
                max_num_hands=limit, min_detection_confidence=.65, min_tracking_confidence=.5
            )
        if not self._model_path.is_file():
            raise RuntimeError("缺少手部模型，请先运行 python scripts/fetch_model.py。")
        vision = mp.tasks.vision
        return vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                # MediaPipe's native Windows loader can fail on non-ASCII paths.
                base_options=mp.tasks.BaseOptions(model_asset_buffer=self._model_path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=limit,
                min_hand_detection_confidence=.65,
                min_hand_presence_confidence=.5,
                min_tracking_confidence=.5,
            )
        )

    def _select(self, timestamp, hands):
        # Detector order changes from frame to frame. Keep the current hand
        # while visible, and never share a drag between ambiguous detections.
        sides = [hand.handedness for hand in hands]
        if len(sides) == 2 and sides[0] == sides[1]:
            # Do not guess by screen position when the hands cross. Retain
            # both skeletons and the last preference until labels recover.
            uncertain = tuple(replace(hand, handedness="Unknown") for hand in hands)
            return HandFrame(HandSample(timestamp, ()), uncertain)
        if self.dominant_hand == "Any":
            preferred = (self._active_side, "Right", "Left")
        else:
            preferred = (self.dominant_hand,)
        for side in preferred:
            if side in sides:
                selected = hands[sides.index(side)]
                self._active_side = side
                return HandFrame(selected, tuple(h for h in hands if h is not selected))
        self._active_side = None
        return HandFrame(HandSample(timestamp, ()), tuple(hands))

    def process(self, frame, timestamp) -> HandFrame:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.backend == "legacy":
            result = self.detector.process(rgb)
            hands = result.multi_hand_landmarks or []
            landmarks = [hand.landmark for hand in hands]
            handedness = [h.classification[0].label if h.classification else "Unknown"
                          for h in result.multi_handedness or []]
        else:
            milliseconds = max(self._last_ms + 1, int(timestamp * 1000))
            self._last_ms = milliseconds
            result = self.detector.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), milliseconds
            )
            landmarks = result.hand_landmarks
            handedness = [h[0].category_name if h else "Unknown" for h in result.handedness]
        # The bundled Tasks model labels unmirrored camera images. Legacy
        # Hands expects selfie images. Report the user's physical side in both.
        swap = self.mirrored != (self.backend == "legacy")
        samples = []
        for index, points in enumerate(landmarks):
            side = handedness[index] if index < len(handedness) else "Unknown"
            if side not in ("Left", "Right"):
                side = "Unknown"
            elif swap:
                side = "Right" if side == "Left" else "Left"
            samples.append(HandSample(
                timestamp, tuple(Landmark(p.x, p.y, p.z) for p in points), side
            ))
        return self._select(timestamp, samples)

    def close(self):
        self.detector.close()


HAND_COLORS = {"Left": (223, 209, 53), "Right": (82, 174, 255)}


def draw_sample(frame, sample, movement_rect=None):
    """Draw BGR overlays without importing the detector or displaying windows."""
    import cv2

    height, width = frame.shape[:2]
    if movement_rect:
        x0, y0, x1, y1 = movement_rect
        a, b = round(x0 * width), round(y0 * height)
        c, d = round(x1 * width), round(y1 * height)
        cv2.rectangle(frame, (a, b), (c, d), (33, 46, 40), 3)
        cv2.rectangle(frame, (a, b), (c, d), (184, 239, 101), 1)
        for corner in ((a, b), (a, d), (c, b), (c, d)):
            cv2.circle(frame, corner, 3, (184, 239, 101), -1, cv2.LINE_AA)
    color = HAND_COLORS.get(sample.handedness, (190, 190, 190))
    points = [(int(p.x * width), int(p.y * height)) for p in sample.landmarks]
    for a, b in HAND_CONNECTIONS:
        if a < len(points) and b < len(points):
            cv2.line(frame, points[a], points[b], color, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (238, 237, 225), -1, cv2.LINE_AA)
    if points:
        marker = {"Left": "L", "Right": "R"}.get(sample.handedness, "?")
        x = max(13, min(width - 14, points[0][0]))
        y = max(13, min(height - 14, points[0][1] + 18))
        cv2.circle(frame, (x, y), 12, color, -1, cv2.LINE_AA)
        cv2.putText(frame, marker, (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (25, 22, 15), 2, cv2.LINE_AA)
    return frame


def _draw_motion_guide(frame, movement_rect):
    """Show the overshoot area separately from the solid screen boundary."""
    import cv2

    h, w = frame.shape[:2]
    left, top, right, bottom = motion_guide(movement_rect)
    x0, x1 = round(left * (w - 1)), round(right * (w - 1))
    y0, y1 = round(top * (h - 1)), round(bottom * (h - 1))
    for color, thickness in (((45, 32, 20), 3), ((255, 221, 139), 1)):
        for y in (y0, y1):
            for x in range(x0, x1, 13):
                cv2.line(frame, (x, y), (min(x + 6, x1), y), color, thickness)
        for x in (x0, x1):
            for y in range(y0, y1, 13):
                cv2.line(frame, (x, y), (x, min(y + 6, y1)), color, thickness)


def draw_hands(frame, hands, movement_rect, *, cursor=None, skeleton=True, show_margin=False):
    if show_margin:
        _draw_motion_guide(frame, movement_rect)
    draw_sample(frame, hands.primary if skeleton else HandSample(0., ()), movement_rect)
    if skeleton:
        for hand in hands.others:
            draw_sample(frame, hand)
    if cursor is not None and hands.primary.landmarks:
        import cv2

        left, top, right, bottom = movement_rect
        h, w = frame.shape[:2]
        point = (round((left + (right - left) * cursor[0]) * w),
                 round((top + (bottom - top) * cursor[1]) * h))
        cv2.circle(frame, point, 8, (23, 28, 35), 4, cv2.LINE_AA)
        cv2.circle(frame, point, 8, (55, 223, 255), 2, cv2.LINE_AA)
