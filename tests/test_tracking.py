"""Exercise both MediaPipe output formats without a native graph or camera."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from handbridge.models import Landmark
from handbridge.tracking import HandTracker, _inference_threads


@pytest.mark.parametrize("backend", ["tasks", "legacy"])
def test_hand_limit_switch_only_rebuilds_on_change_and_closes_graphs(monkeypatch, backend):
    mp = Mock()
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    if backend == "tasks":
        factory = mp.tasks.vision.HandLandmarker.create_from_options
        options, field = mp.tasks.vision.HandLandmarkerOptions, "num_hands"
    else:
        factory = options = mp.solutions.hands.Hands
        field = "max_num_hands"
    first, single, last = Mock(), Mock(), Mock()
    factory.side_effect = [first, single, last, RuntimeError("cannot load graph")]
    tracker = HandTracker(backend)
    assert not tracker.set_hand_limit(2)
    assert tracker.set_hand_limit(1)
    assert tracker.detector is single and options.call_args.kwargs[field] == 1
    first.close.assert_called_once()
    assert not tracker.set_hand_limit(1)
    assert tracker.set_hand_limit(2)
    assert tracker.detector is last and options.call_args.kwargs[field] == 2
    single.close.assert_called_once()
    with pytest.raises(ValueError):
        tracker.set_hand_limit(3)
    with pytest.raises(RuntimeError):
        tracker.set_hand_limit(1)
    assert tracker.detector is last and tracker.hand_limit == 2
    last.close.assert_not_called()
    tracker.close()
    last.close.assert_called_once()


@pytest.mark.parametrize(("logical", "expected"), [
    (None, 1), (1, 1), (2, 1), (4, 2), (8, 4), (16, 4), (64, 4),
])
def test_inference_threads_leave_room_for_other_apps(monkeypatch, logical, expected):
    monkeypatch.setattr("handbridge.tracking.os.cpu_count", lambda: logical)
    assert _inference_threads() == expected


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, 9])
def test_bad_inference_budget_rejected_before_graph_creation(monkeypatch, invalid):
    mp = Mock()
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    with pytest.raises(ValueError, match="推理线程数"):
        HandTracker(inference_threads=invalid)
    mp.tasks.vision.HandLandmarker.create_from_options.assert_not_called()


class _FakeBaseOptions(SimpleNamespace):
    def to_pb2(self):
        return SimpleNamespace(acceleration=SimpleNamespace(xnnpack=SimpleNamespace()))


@pytest.mark.parametrize("backend", ["tasks", "legacy", "lite", "fast"])
@pytest.mark.parametrize("mirrored", [True, False])
def test_both_hands_are_labeled_independently_of_mirror_and_control(monkeypatch, backend, mirrored):
    mp = Mock()
    mp.tasks.BaseOptions = _FakeBaseOptions
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    vision = mp.tasks.vision
    detector = Mock()
    frame = np.zeros((48, 64, 3), np.uint8)
    # The left hand is on the right of the picture. Use the classifier, not x.
    points = [[Landmark(x, .5)] * 21 for x in (.8, .2)]
    raw = ["Left", "Right"]
    if (backend == "tasks") == mirrored:
        raw.reverse()
    if backend == "tasks":
        factory = vision.HandLandmarker.create_from_options
        labels = [[SimpleNamespace(category_name=side)] for side in raw]
        detector.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=points, handedness=labels)
    else:
        factory = mp.solutions.hands.Hands if backend == "legacy" else Mock()
        monkeypatch.setattr("handbridge.tracking._hands_graph", factory)
        points = [SimpleNamespace(landmark=p) for p in points]
        labels = [SimpleNamespace(classification=[SimpleNamespace(label=s)]) for s in raw]
        detector.process.return_value = SimpleNamespace(
            multi_hand_landmarks=points, multi_handedness=labels)
    factory.return_value = detector
    tracker = HandTracker(backend, mirrored=mirrored, inference_threads=4)
    if backend == "tasks":
        options = vision.HandLandmarkerOptions.call_args.kwargs
        assert options["num_hands"] == 2
        base = options["base_options"]
        assert base.model_asset_buffer
        assert base.to_pb2().acceleration.xnnpack.num_threads == 4
    elif backend == "legacy":
        assert factory.call_args.kwargs["max_num_hands"] == 2
        assert factory.call_args.kwargs["model_complexity"] == 1
    else:
        factory.assert_called_once_with(mp, fast=backend == "fast", threads=4)
    pair = tracker.process(frame, 1)
    if backend != "tasks":
        packet = detector.process.call_args.args[0]
        rgb = packet["image"] if backend == "fast" else packet
        assert not rgb.flags.writeable
        assert frame.flags.writeable and not np.shares_memory(frame, rgb)
    assert pair.primary.handedness == "Right"
    assert {h.handedness: h.landmarks[0].x for h in pair.visible} == {"Left": .8, "Right": .2}
    points.reverse()
    labels.reverse()
    assert tracker.process(frame, 2).primary.handedness == "Right"
    tracker.dominant_hand = "Left"
    pair = tracker.process(frame, 3)
    assert pair.primary.handedness == "Left" and pair.others[0].handedness == "Right"
    points.pop(0)
    labels.pop(0)
    tracker.dominant_hand = "Right"
    pair = tracker.process(frame, 4)
    assert not pair.primary.landmarks and pair.others[0].handedness == "Left"
    tracker.dominant_hand = "Any"
    assert tracker.process(frame, 5).primary.handedness == "Left"
    # A second hand with the same classification cannot silently steal control.
    points.append(points[0])
    labels.append(labels[0])
    uncertain = tracker.process(frame, 6)
    assert not uncertain.primary.landmarks and len(uncertain.visible) == 2
    assert all(h.handedness == "Unknown" for h in uncertain.visible)
    if backend == "tasks":
        labels[1] = [SimpleNamespace(category_name=raw[1])]
    else:
        labels[1] = SimpleNamespace(classification=[SimpleNamespace(label=raw[1])])
    assert tracker.process(frame, 7).primary.handedness == "Left"
    assert factory.call_count == 1
    tracker.close()
    detector.close.assert_called_once()


def _simulated_fast_tracker(monkeypatch):
    detector = Mock()
    monkeypatch.setitem(sys.modules, "mediapipe", Mock())
    monkeypatch.setattr("handbridge.tracking._hands_graph", lambda mp, **kwargs: detector)
    tracker = HandTracker("fast", mirrored=True)
    image = np.zeros((32, 32, 3), np.uint8)

    def process(timestamp, *sides):
        detector.process.return_value = SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=[Landmark(timestamp, .5)] * 21)
                                  for _ in sides],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label=s)])
                              for s in sides],
        )
        result = tracker.process(image, timestamp)
        if result.primary.landmarks:
            # Tracking-only frames still use fresh landmarks.
            assert result.primary.landmarks[8].x == timestamp
        return result, detector.process.call_args.args[0]["track_only"]

    return tracker, process


@pytest.mark.parametrize("fps, expected", [
    (60, [False, True, True, False]),
    (30, [False, True, True, False]),
    (15, [False, True, False, True]),
    (10, [False, False, False, False]),
])
def test_fast_search_cadence_is_bounded_by_time_and_frames(monkeypatch, fps, expected):
    tracker, process = _simulated_fast_tracker(monkeypatch)
    assert [process(i / fps, "Right")[1] for i in range(4)] == expected
    assert tracker.detector.process.call_count == 4
    assert not process(.6, "Right")[1]
    assert not process(.5, "Right")[1]


def test_fast_search_resumes_on_loss_handover_or_ambiguity(monkeypatch):
    tracker, process = _simulated_fast_tracker(monkeypatch)
    assert not process(0, "Left")[1]
    lost, skipped = process(.01)
    assert skipped and not lost.visible
    assert not process(.02, "Left")[1]
    tracker.dominant_hand = "Right"
    other, skipped = process(.03, "Left")
    assert not skipped and not other.primary.landmarks
    pair, skipped = process(.04, "Left", "Right")
    assert not skipped and pair.primary.handedness == "Right"
    assert not process(.05, "Right")[1]
    assert not process(.06, "Right")[1]
    assert process(.07, "Right")[1]
    ambiguous, _ = process(.08, "Right", "Left", "Right")
    assert not ambiguous.primary.landmarks
    assert all(h.handedness == "Unknown" for h in ambiguous.visible)
    assert not process(.09, "Right")[1]


def test_short_dropout_does_not_hand_pointer_to_observer(monkeypatch):
    _, process = _simulated_fast_tracker(monkeypatch)
    assert process(0., "Right", "Left")[0].primary.handedness == "Right"
    missing, _ = process(.033, "Left")
    assert not missing.primary.landmarks and missing.others[0].handedness == "Left"
    assert process(.066, "Left", "Right")[0].primary.handedness == "Right"
    assert not process(.1, "Left")[0].primary.landmarks
    assert process(.16, "Left")[0].primary.handedness == "Left"


def test_partially_unlabelled_pair_cannot_move_pointer(monkeypatch):
    _, process = _simulated_fast_tracker(monkeypatch)
    frame, _ = process(0., "Right", "Unknown")
    assert not frame.primary.landmarks
    assert len(frame.visible) == 2 and all(h.handedness == "Unknown" for h in frame.visible)


def test_standard_model_only_skips_search_during_solo_pointer_motion(monkeypatch):
    mp = Mock(__version__="0.10.21")
    mp.tasks.BaseOptions = _FakeBaseOptions
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    detector = Mock()
    monkeypatch.setattr("handbridge.tracking._pointer_landmarker", lambda *_: detector)
    tracker = HandTracker()
    frame = np.zeros((32, 32, 3), np.uint8)

    def process(i, *sides):
        detector.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[[Landmark(i/100, .5)] * 21 for _ in sides],
            handedness=[[SimpleNamespace(category_name=side)] for side in sides],
        )
        result = tracker.process(frame, i/30)
        assert all(h.landmarks[8].x == i/100 for h in result.visible)
        return detector.track_only

    assert not process(0, "Right")
    assert not process(1, "Right")
    tracker.pointer_active = True
    assert [process(i, "Right") for i in (2, 3, 4)] == [True, True, False]
    assert process(5)
    assert not process(6, "Right", "Left")
    assert not process(7, "Right")
    assert not process(8, "Right")
    assert process(9, "Right")
    tracker.pointer_active = False
    assert not process(10, "Right")
    tracker.pointer_active = True
    assert not process(14, "Right")
    assert detector.detect_for_video.call_count == 12


def test_standard_search_fallback_for_incompatible_graph(monkeypatch):
    mp = Mock(__version__="0.10.21")
    mp.tasks.BaseOptions = _FakeBaseOptions
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setattr("handbridge.tracking._pointer_landmarker", Mock(side_effect=ValueError))
    tracker = HandTracker()
    assert not tracker.paced_search
    mp.tasks.vision.HandLandmarker.create_from_options.assert_called_once()
