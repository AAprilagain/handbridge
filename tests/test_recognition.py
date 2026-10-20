"""Synthetic landmark trajectories test behavior without a camera or desktop."""

from dataclasses import replace
from math import cos, pi, sin

import pytest

from handbridge.models import HandSample, Landmark
from handbridge.recognition import GestureConfig, GestureRecognizer


def hand(
    timestamp,
    posture="pointer",
    *,
    pinch=None,
    x=0.5,
    y=0.7,
    scale=0.16,
    rotation=0.0,
    tilt=0.0,
):
    """Anatomical toy hand with explicit joints, not recognizer mocks."""
    points = [(0.0, 0.0, 0.0)] * 21
    points[1:5] = [(-0.45, -0.4, 0), (-0.65, -0.55, 0),
                   (-0.85, -0.5, 0), (-0.68, -0.4, 0)]
    extension = {
        "open": (True, True, True, True),
        "fist": (False, False, False, False),
        "pointer": (True, False, False, False),
        "middle_scroll": (False, True, False, False),
        "thumbs_up": (False, False, False, False),
        "neutral": (True, True, False, False),
    }[posture]
    for finger, (mx, my) in enumerate(((-0.4, -0.9), (0, -1), (0.35, -0.9), (0.65, -0.75))):
        mcp = 5 + finger * 4
        points[mcp] = (mx, my, 0)
        if extension[finger]:
            points[mcp + 1:mcp + 4] = [(mx, my - 0.45, 0), (mx, my - 0.75, 0), (mx, my - 1.05, 0)]
        else:
            points[mcp + 1:mcp + 4] = [(mx, my - 0.25, 0), (mx + 0.04, my - 0.05, 0), (mx + 0.02, my + 0.15, 0)]
    if posture == "thumbs_up":
        points[2:5] = [(-0.65, -0.6, 0), (-0.65, -1.1, 0), (-0.65, -1.6, 0)]
    if pinch is not None:
        tip = points[8]
        points[4] = (tip[0] + pinch, tip[1], 0)
    result = []
    for px, py, pz in points:
        rx, ry = px * cos(rotation) - py * sin(rotation), px * sin(rotation) + py * cos(rotation)
        rx, rz = rx * cos(tilt) + pz * sin(tilt), -rx * sin(tilt) + pz * cos(tilt)
        result.append(Landmark(x + rx * scale, y + ry * scale, rz * scale))
    return HandSample(timestamp, tuple(result), "Right")


def names(result):
    return [event.name for event in result.events]


def test_core_has_no_desktop_or_camera_dependencies():
    import subprocess
    import sys

    # Other application tests may already have imported Qt in this interpreter.
    # A fresh interpreter checks the actual transitive import boundary.
    subprocess.run(
        [sys.executable, "-c", "import handbridge.recognition; import sys; "
         "assert not {'mediapipe', 'pyautogui', 'PySide6'}.intersection(sys.modules)"],
        check=True, capture_output=True, text=True,
    )


@pytest.mark.parametrize("posture", ["open", "fist", "pointer", "middle_scroll", "thumbs_up", "neutral"])
@pytest.mark.parametrize("rotation", [0, pi / 2, pi, -pi / 3])
@pytest.mark.parametrize("scale", [0.06, 0.16, 0.3])
def test_posture_is_invariant_to_rotation_and_distance(posture, rotation, scale):
    result = GestureRecognizer().process(hand(0, posture, rotation=rotation, scale=scale, tilt=0.45))
    assert result.posture == posture


def test_short_pinch_emits_one_delayed_click_with_release_position():
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    assert "click" not in names(recognizer.process(hand(0, pinch=0.1)))
    released = recognizer.process(hand(0.1, pinch=0.6))
    assert not released.events
    recognizer.process(hand(0.3, pinch=0.6))
    result = recognizer.process(hand(0.41, pinch=0.6))
    clicks = [event for event in result.events if event.name == "click"]
    assert len(clicks) == 1
    assert (clicks[0].data["x"], clicks[0].data["y"]) == released.cursor
    assert "click" not in names(recognizer.process(hand(0.5, pinch=0.6)))


def test_double_click_completes_on_second_release_without_single_click():
    recognizer = GestureRecognizer()
    timeline = [(0, 0.1), (0.08, 0.6), (0.18, 0.1), (0.26, 0.6), (0.6, 0.6)]
    events = [event.name for timestamp, pinch in timeline for event in recognizer.process(hand(timestamp, pinch=pinch)).events]
    assert events.count("double_click") == 1
    assert "click" not in events
    assert "drag_start" not in events


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("action", ["click", "double_click", "drag_start"])
def test_pinch_actions_have_consistent_counts_across_frame_rates(fps, action):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(round(fps * 1.4) + 1):
        timestamp = frame / fps
        if action == "drag_start":
            closed = 0.1 <= timestamp < 1.0
        else:
            closed = 0.1 <= timestamp < 0.25
            if action == "double_click":
                closed = closed or 0.36 <= timestamp < 0.46
        result = recognizer.process(hand(timestamp, pinch=0.1 if closed else 0.6))
        events.extend(item.name for item in result.events)
    discrete = [name for name in events if name in {"click", "double_click", "drag_start", "drag_end"}]
    assert discrete == (["drag_start", "drag_end"] if action == "drag_start" else [action])


def test_release_on_drag_threshold_frame_never_starts_a_drag():
    recognizer = GestureRecognizer()
    recognizer.process(hand(0, pinch=0.1))
    result = recognizer.process(hand(0.65, pinch=0.6))
    assert "drag_start" not in names(result)
    result = recognizer.process(hand(0.96, pinch=0.6))
    assert names(result).count("click") == 1


def test_pinch_hysteresis_and_drag_release_are_reliable():
    recognizer = GestureRecognizer()
    recognizer.process(hand(0, pinch=0.1))
    assert not recognizer.process(hand(0.3, pinch=0.29)).events
    assert names(recognizer.process(hand(0.65, pinch=0.29))) == ["drag_start"]
    assert names(recognizer.process(hand(0.7, pinch=0.29))) == ["drag"]
    assert names(recognizer.process(hand(0.72, pinch=0.6))) == ["drag_end"]
    assert "drag_end" not in names(recognizer.process(hand(0.75, pinch=0.6)))


@pytest.mark.parametrize("failure", ["lost", "invalid", "gap", "backwards"])
def test_tracking_failures_release_drag_exactly_once(failure):
    recognizer = GestureRecognizer()
    recognizer.process(hand(0, pinch=0.1))
    recognizer.process(hand(0.65, pinch=0.1))
    sample = {
        "lost": HandSample(0.7, ()),
        "invalid": HandSample(0.7, (Landmark(float("nan"), 0),) * 21),
        "gap": hand(2, pinch=0.6),
        "backwards": hand(0.1, pinch=0.6),
    }[failure]
    assert names(recognizer.process(sample)).count("drag_end") == 1
    assert "drag_end" not in names(recognizer.process(HandSample(sample.timestamp + 0.01, ())))


def test_reset_drops_pending_click_and_old_drag_session():
    recognizer = GestureRecognizer()
    recognizer.process(hand(0, pinch=0.1))
    recognizer.process(hand(0.1, pinch=0.6))
    recognizer.reset()
    assert "click" not in names(recognizer.process(hand(1, pinch=0.6)))


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("direction", ["left", "right", "up", "down"])
def test_swipe_direction_and_count_are_frame_rate_independent(fps, direction):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(round(fps * 1.2) + 1):
        timestamp = frame / fps
        travel = max(0.0, min(0.3, (timestamp - 0.2) * 0.85))
        dx = travel * (-1 if direction == "left" else 1) if direction in {"left", "right"} else 0
        dy = travel * (-1 if direction == "up" else 1) if direction in {"up", "down"} else 0
        events.extend(recognizer.process(hand(timestamp, "open", x=0.5 + dx, y=0.7 + dy)).events)
    assert [event.name for event in events if event.name.startswith("swipe_")] == [f"swipe_{direction}"]


def test_final_frame_small_reversal_does_not_invert_downward_swipe():
    recognizer = GestureRecognizer(GestureConfig(swipe_distance=0.14, swipe_stable=0.18))
    events = []
    for timestamp, y in [(0, 0.4), (0.04, 0.46), (0.08, 0.51), (0.12, 0.56), (0.16, 0.6), (0.2, 0.59)]:
        events.extend(recognizer.process(hand(timestamp, "open", y=y)).events)
    assert [event.name for event in events if event.name.startswith("swipe_")] == ["swipe_down"]


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_scroll_accumulates_small_deltas_instead_of_losing_high_fps_motion(fps):
    recognizer = GestureRecognizer(GestureConfig(scroll_hold=0.2, scroll_sensitivity=20))
    amounts = []
    for frame in range(fps + 1):
        timestamp = frame / fps
        y = 0.7 - max(0, timestamp - 0.3) * 0.3
        result = recognizer.process(hand(timestamp, "middle_scroll", y=y))
        amounts.extend(event.data["amount"] for event in result.events if event.name == "scroll")
    assert sum(amounts) == 4


@pytest.mark.parametrize("source,target,event", [("fist", "open", "fist_open"), ("open", "fist", "open_fist")])
def test_posture_transition_survives_intermediate_pose(source, target, event):
    recognizer = GestureRecognizer()
    events = []
    for timestamp, posture in [(0, source), (0.15, source), (0.22, "neutral"), (0.3, "neutral"),
                               (0.4, target), (0.55, target), (0.65, target)]:
        events.extend(recognizer.process(hand(timestamp, posture)).events)
    assert [item.name for item in events if item.name in {"fist_open", "open_fist"}] == [event]


def test_slow_unrelated_postures_do_not_form_transition():
    recognizer = GestureRecognizer()
    events = []
    for timestamp, posture in [(0, "fist"), (0.2, "fist"), (0.6, "neutral"), (1.0, "neutral"),
                               (1.2, "open"), (1.4, "open")]:
        events.extend(recognizer.process(hand(timestamp, posture)).events)
    assert "fist_open" not in [event.name for event in events]


def test_cursor_stays_normalized_and_smoothing_uses_elapsed_time():
    end_positions = []
    for fps in (15, 30, 60):
        recognizer = GestureRecognizer()
        recognizer.process(hand(0, x=0.35))
        for frame in range(1, fps + 1):
            result = recognizer.process(hand(frame / fps, x=0.7))
        end_positions.append(result.cursor)
        assert all(0 <= value <= 1 for value in result.cursor)
    assert end_positions[0] == pytest.approx(end_positions[1], abs=1e-10)
    assert end_positions[1] == pytest.approx(end_positions[2], abs=1e-10)


@pytest.mark.parametrize("config", [
    {"smoothing": 0}, {"smoothing": 1.5}, {"pinch_close": 0.5},
    {"movement_rect": (0.8, 0.1, 0.2, 0.9)}, {"drag_hold": -1},
    {"swipe_window": float("nan")},
])
def test_invalid_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        GestureConfig(**config)


def test_frozen_samples_do_not_share_mutable_event_data():
    from handbridge.models import GestureEvent

    first = GestureEvent("click", 0)
    second = GestureEvent("click", 0)
    first.data["x"] = 0.5
    assert not second.data
    original = hand(0)
    assert replace(original, timestamp=1).landmarks == original.landmarks
