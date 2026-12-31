"""MediaPipe adapters. Native vision libraries are imported only when preview starts."""

import logging
import os
from dataclasses import replace
from pathlib import Path

from .dpi import motion_guide
from .models import HandFrame, HandSample, Landmark

MODEL_PATH = Path(__file__).parent / "assets" / "hand_landmarker.task"
HANDOVER_GRACE = .08
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def _inference_threads() -> int:
    """Leave capacity for capture and foreground apps, even on long sessions."""
    # Larger XNNPACK pools can lower the best latency but increase slow
    # frames under sustained desktop load, especially with two hands.
    return min(4, max(1, (os.cpu_count() or 1) // 2))


def _task_options(mp, model: bytes, threads: int):
    # The Python BaseOptions constructor has no XNNPACK thread setting.
    # Supply it on the per-instance protobuf before the task graph is built.
    class CpuOptions(mp.tasks.BaseOptions):
        def to_pb2(self):
            options = super().to_pb2()
            options.acceleration.xnnpack.num_threads = threads
            return options

    return CpuOptions(model_asset_buffer=model)


def _pointer_landmarker(mp, options):
    """Gate only the palm search in the bundled Tasks graph, retaining full landmarks."""
    from mediapipe.framework import calculator_pb2
    from mediapipe.tasks.python.core.task_info import TaskInfo

    task = TaskInfo(
        task_graph="mediapipe.tasks.vision.hand_landmarker.HandLandmarkerGraph",
        input_streams=["IMAGE:image_in", "NORM_RECT:norm_rect_in"],
        output_streams=["HANDEDNESS:handedness", "LANDMARKS:landmarks",
                        "WORLD_LANDMARKS:world_landmarks", "IMAGE:image_out"],
        task_options=options,
    )
    expanded = mp.ValidatedGraphConfig()
    expanded.initialize(graph_config=task.generate_graph_config())
    graph = calculator_pb2.CalculatorGraphConfig.FromString(expanded.binary_config)
    graph.input_stream.append("track_only")
    # Keep the existing two-hand gates. They consume the frame and its crop
    # together, so a tracking-only frame must suppress both search inputs.
    for stream in ("image_in", "norm_rect_in"):
        gate, = (n for n in graph.node if n.calculator == "GateCalculator"
                 and stream in n.input_stream)
        gate.input_stream[list(gate.input_stream).index(stream)] = "search_" + stream
        graph.node.add(calculator="GateCalculator", input_stream=[stream, "DISALLOW:track_only"],
                       output_stream=["search_" + stream])

    class PointerLandmarker(mp.tasks.vision.HandLandmarker):
        track_only = False

        def _process_video_data(self, inputs):
            packet = mp.packet_creator.create_bool(self.track_only)
            inputs["track_only"] = packet.at(inputs["image_in"].timestamp)
            return super()._process_video_data(inputs)

    return PointerLandmarker(graph, options.running_mode)


def _hands_graph(mp, *, fast: bool, threads: int):
    """Configure both neural networks in a private copy of the bundled Hands graph."""
    from mediapipe.calculators.tensor.inference_calculator_pb2 import InferenceCalculatorOptions
    from mediapipe.framework import calculator_pb2
    from mediapipe.python.solution_base import PacketDataType, SolutionBase

    path = Path(mp.__file__).parent / "modules/hand_landmark/hand_landmark_tracking_cpu.binarypb"
    graph = calculator_pb2.CalculatorGraphConfig.FromString(path.read_bytes())
    hints = {"image": PacketDataType.IMAGE_FRAME}
    if fast:
        gate = next((node for node in graph.node if node.calculator == "GateCalculator"
                     and "palm_detection_image" in node.output_stream), None)
        if gate is None or "image" not in gate.input_stream:
            raise RuntimeError("当前 MediaPipe 不支持跟手优先模式，请切换到轻量双手。")
        # Only the search for a new hand sees a reduced frame rate.
        gate.input_stream[list(gate.input_stream).index("image")] = "search_image"
        graph.input_stream.append("track_only")
        graph.node.add(calculator="GateCalculator", input_stream=["image", "DISALLOW:track_only"],
                       output_stream=["search_image"])
        hints["track_only"] = PacketDataType.BOOL

    # The palm and landmark inference nodes live inside subgraphs. Expand
    # once at startup, keeping both stages and the original model weights.
    expanded = mp.ValidatedGraphConfig()
    expanded.initialize(graph_config=graph)
    graph = calculator_pb2.CalculatorGraphConfig.FromString(expanded.binary_config)
    for node in graph.node:
        if node.calculator == "InferenceCalculatorCpu":
            options = node.options.Extensions[InferenceCalculatorOptions.ext]
            options.delegate.xnnpack.num_threads = threads
    return SolutionBase(
        graph_config=graph,
        side_inputs={"num_hands": 2, "model_complexity": 0, "use_prev_landmarks": True},
        stream_type_hints=hints,
        calculator_params={
            "palmdetectioncpu__TensorsToDetectionsCalculator.min_score_thresh": .60,
            "handlandmarkcpu__ThresholdingCalculator.threshold": .5,
        },
        outputs=["multi_hand_landmarks", "multi_handedness"],
    )


class HandTracker:
    def __init__(self, backend="tasks", dominant_hand="Any", model_path=None, *,
                 mirrored=False, inference_threads: int | None = None):
        import mediapipe as mp

        self.mp = mp
        self.backend = backend
        if inference_threads is None:
            inference_threads = _inference_threads()
        if type(inference_threads) is not int or not 1 <= inference_threads <= 8:
            raise ValueError("推理线程数须为 1 至 8 的整数")
        self.inference_threads = inference_threads
        self._model_path = Path(model_path) if model_path else MODEL_PATH
        self.dominant_hand = dominant_hand
        self.mirrored = mirrored
        self._active_side = None
        self._active_seen_at = float("-inf")
        self._last_ms = -1
        self._last_search = float("-inf")
        self._skipped = 0
        self._solo_side = None
        self._had_pair = False
        self.pointer_active = False
        self.paced_search = False
        self.hand_limit = 2
        self.detector = self._create_detector(self.hand_limit)

    def set_hand_limit(self, limit: int) -> bool:
        """Change the video graph on its worker thread, keeping the camera open."""
        if limit not in (1, 2):
            raise ValueError("手部检测数量必须为 1 或 2")
        # The lightweight graphs have fixed two-hand streams.
        if self.backend in ("fast", "lite") or self.hand_limit == limit:
            return False
        replacement = self._create_detector(limit)
        old, self.detector = self.detector, replacement
        self.hand_limit = limit
        self._last_search = float("-inf")
        self._solo_side = None
        self._had_pair = False
        self._skipped = 0
        self.pointer_active = False
        old.close()
        return True

    def _create_detector(self, limit):
        mp = self.mp
        if self.backend in ("legacy", "lite", "fast"):
            if not hasattr(mp, "solutions"):
                raise RuntimeError("此 MediaPipe 版本缺少 Hands 接口，请选择标准双手追踪。")
            if self.backend != "legacy":
                return _hands_graph(mp, fast=self.backend == "fast", threads=self.inference_threads)
            # Keep the compatibility mode on MediaPipe's original factory.
            return mp.solutions.hands.Hands(
                max_num_hands=limit, model_complexity=1, min_detection_confidence=.65,
                min_tracking_confidence=.5
            )
        if not self._model_path.is_file():
            raise RuntimeError("缺少手部模型，请先运行 python scripts/fetch_model.py。")
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            # Hands sets a process-wide resource root. On Windows this
            # can prefix even absolute Tasks paths after a backend change.
            base_options=_task_options(mp, self._model_path.read_bytes(), self.inference_threads),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=limit,
            min_hand_detection_confidence=.65,
            min_hand_presence_confidence=.5,
            min_tracking_confidence=.5,
        )
        # The graph layout and video packet hook belong to the pinned build.
        if limit == 2 and getattr(mp, "__version__", None) == "0.10.21":
            try:
                detector = _pointer_landmarker(mp, options)
            except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
                logging.getLogger(__name__).warning("Using standard hand search", exc_info=True)
            else:
                self.paced_search = True
                return detector
        self.paced_search = False
        return vision.HandLandmarker.create_from_options(options)

    def _select(self, timestamp, hands):
        # Detector order changes from frame to frame. Keep the current hand
        # while visible, and never share a drag between ambiguous detections.
        sides = [hand.handedness for hand in hands]
        if len(sides) > 2 or (len(sides) == 2 and set(sides) != {"Left", "Right"}):
            # Do not guess by screen position when the hands cross. Retain
            # both skeletons and the last preference until labels recover.
            uncertain = tuple(replace(hand, handedness="Unknown") for hand in hands[:2])
            return HandFrame(HandSample(timestamp, ()), uncertain)
        if self.dominant_hand == "Any":
            # A single missed detection should not transfer pointer ownership
            # to the other hand. Return an empty primary to release a drag now.
            if (self._active_side and self._active_side not in sides
                    and 0 <= timestamp - self._active_seen_at < HANDOVER_GRACE - 1e-9):
                return HandFrame(HandSample(timestamp, ()), tuple(hands))
            preferred = (self._active_side, "Right", "Left")
        else:
            preferred = (self.dominant_hand,)
        for side in preferred:
            if side in sides:
                selected = hands[sides.index(side)]
                self._active_side = side
                self._active_seen_at = timestamp
                return HandFrame(selected, tuple(h for h in hands if h is not selected))
        self._active_side = None
        return HandFrame(HandSample(timestamp, ()), tuple(hands))

    def _track_only(self, timestamp):
        # Search again after at most two skipped scans, or on the first
        # frame at least 75 ms after the previous scan. Never reuse positions.
        only = ((self.backend == "fast" or self.pointer_active)
                and self._solo_side is not None and self.dominant_hand in ("Any", self._solo_side)
                and self._skipped < 2 and 0 < timestamp - self._last_search < .075)
        if only:
            self._skipped += 1
        else:
            self._skipped = 0
            self._last_search = timestamp
        return only

    def process(self, frame, timestamp) -> HandFrame:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands_api = self.backend in ("legacy", "lite", "fast")
        if hands_api:
            # cvtColor returned a new contiguous array. Hands can reference
            # it directly while processing, without copying all RGB pixels.
            rgb.flags.writeable = False
            packet = ({"image": rgb, "track_only": self._track_only(timestamp)}
                      if self.backend == "fast" else rgb)
            result = self.detector.process(packet)
            hands = result.multi_hand_landmarks or []
            landmarks = [hand.landmark for hand in hands]
            handedness = [h.classification[0].label if h.classification else "Unknown"
                          for h in result.multi_handedness or []]
        else:
            if self.paced_search:
                self.detector.track_only = self._track_only(timestamp)
            milliseconds = max(self._last_ms + 1, int(timestamp * 1000))
            self._last_ms = milliseconds
            result = self.detector.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), milliseconds
            )
            landmarks = result.hand_landmarks
            handedness = [h[0].category_name if h else "Unknown" for h in result.handedness]
        # The bundled Tasks model labels unmirrored camera images. Legacy
        # Hands expects selfie images. Report the user's physical side in both.
        swap = self.mirrored != hands_api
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
        selected = self._select(timestamp, samples)
        if self.backend == "fast" or self.paced_search:
            # A missing/ambiguous hand or a transition from two to one
            # reopens the search immediately on the next sample.
            if self._had_pair:
                self._last_search = float("-inf")
            self._had_pair = len(samples) >= 2
            if not selected.others and selected.primary.landmarks:
                self._solo_side = selected.primary.handedness
            else:
                self._solo_side = None
                self._last_search = float("-inf")
        return selected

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
