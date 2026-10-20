"""MediaPipe adapters. Native vision libraries are imported only when preview starts."""

from pathlib import Path

from .models import HandSample, Landmark

MODEL_PATH = Path(__file__).parent / "assets" / "hand_landmarker.task"
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class HandTracker:
    def __init__(self, backend="tasks", dominant_hand="Any", model_path=None):
        import mediapipe as mp

        self.mp = mp
        self.backend = backend
        self.dominant_hand = dominant_hand
        self._last_ms = -1
        if backend == "legacy":
            if not hasattr(mp, "solutions"):
                raise RuntimeError("此 MediaPipe 版本不提供旧接口，请选择 Tasks 检测器。")
            self.detector = mp.solutions.hands.Hands(
                max_num_hands=2, min_detection_confidence=.65, min_tracking_confidence=.5
            )
        else:
            path = Path(model_path) if model_path else MODEL_PATH
            if not path.is_file():
                raise RuntimeError("缺少手部模型，请先运行 python scripts/fetch_model.py。")
            vision = mp.tasks.vision
            self.detector = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=.65,
                    min_hand_presence_confidence=.5,
                    min_tracking_confidence=.5,
                )
            )

    def process(self, frame, timestamp):
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.backend == "legacy":
            result = self.detector.process(rgb)
            hands = result.multi_hand_landmarks or []
            landmarks = [hand.landmark for hand in hands]
            handedness = [hand.classification[0].label for hand in result.multi_handedness or []]
        else:
            milliseconds = max(self._last_ms + 1, int(timestamp * 1000))
            self._last_ms = milliseconds
            result = self.detector.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), milliseconds
            )
            landmarks = result.hand_landmarks
            handedness = [hand[0].category_name for hand in result.handedness]
        for points, side in zip(landmarks, handedness):
            if self.dominant_hand in ("Any", side):
                return HandSample(
                    timestamp, tuple(Landmark(p.x, p.y, p.z) for p in points), side
                )
        return HandSample(timestamp, ())

    def close(self):
        self.detector.close()


def draw_sample(frame, sample, movement_rect=None):
    """Draw BGR overlays without importing the detector or displaying windows."""
    import cv2

    height, width = frame.shape[:2]
    if movement_rect:
        x0, y0, x1, y1 = movement_rect
        cv2.rectangle(frame, (int(x0 * width), int(y0 * height)),
                      (int(x1 * width), int(y1 * height)), (110, 100, 58), 1)
    points = [(int(p.x * width), int(p.y * height)) for p in sample.landmarks]
    for a, b in HAND_CONNECTIONS:
        if a < len(points) and b < len(points):
            cv2.line(frame, points[a], points[b], (212, 205, 34), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (238, 237, 225), -1, cv2.LINE_AA)
    return frame
