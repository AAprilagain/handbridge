"""Exercise both MediaPipe output formats without a native graph or camera."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from handbridge.models import Landmark
from handbridge.tracking import HandTracker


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


@pytest.mark.parametrize("backend", ["tasks", "legacy"])
@pytest.mark.parametrize("mirrored", [True, False])
def test_both_hands_are_labeled_independently_of_mirror_and_control(monkeypatch, backend, mirrored):
    mp = Mock()
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    vision = mp.tasks.vision
    detector = Mock()
    frame = np.zeros((48, 64, 3), np.uint8)
    # The left hand is on the right of the picture. Use the classifier, not x.
    points = [[Landmark(x, .5)] * 21 for x in (.8, .2)]
    raw = ["Left", "Right"]
    if (backend, mirrored) in [("tasks", True), ("legacy", False)]:
        raw.reverse()
    if backend == "tasks":
        factory = vision.HandLandmarker.create_from_options
        options, field = vision.HandLandmarkerOptions, "num_hands"
        labels = [[SimpleNamespace(category_name=side)] for side in raw]
        detector.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=points, handedness=labels)
    else:
        factory = options = mp.solutions.hands.Hands
        field = "max_num_hands"
        points = [SimpleNamespace(landmark=p) for p in points]
        labels = [SimpleNamespace(classification=[SimpleNamespace(label=s)]) for s in raw]
        detector.process.return_value = SimpleNamespace(
            multi_hand_landmarks=points, multi_handedness=labels)
    factory.return_value = detector
    tracker = HandTracker(backend, mirrored=mirrored)
    assert options.call_args.kwargs[field] == 2
    pair = tracker.process(frame, 1)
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
