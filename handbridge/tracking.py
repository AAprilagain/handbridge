"""MediaPipe adapters. Native vision libraries are imported only when preview starts."""

from dataclasses import replace
from pathlib import Path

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
        self.detector = self._create_detector()

    def _create_detector(self):
        mp = self.mp
        if self.backend == "legacy":
            if not hasattr(mp, "solutions"):
                raise RuntimeError("此 MediaPipe 版本不提供旧接口，请选择 Tasks 检测器。")
            return mp.solutions.hands.Hands(
                max_num_hands=2, min_detection_confidence=.65, min_tracking_confidence=.5
            )
        if not self._model_path.is_file():
            raise RuntimeError("缺少手部模型，请先运行 python scripts/fetch_model.py。")
        vision = mp.tasks.vision
        return vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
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
        cv2.rectangle(frame, (int(x0 * width), int(y0 * height)),
                      (int(x1 * width), int(y1 * height)), (110, 100, 58), 1)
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


def draw_hands(frame, hands, movement_rect):
    draw_sample(frame, hands.primary, movement_rect)
    for hand in hands.others:
        draw_sample(frame, hand)
