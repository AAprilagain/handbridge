"""Synthetic landmark trajectories test behavior without a camera or desktop."""

from dataclasses import replace
from math import cos, pi, sin
from random import Random
from statistics import mean, pstdev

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
        "two_finger_scroll": (True, True, False, False),
        "neutral": (True, False, True, False),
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


def drag_motion(start=0., gap=.1):
    """Two stationary frames around the hold threshold, then move the entire hand."""
    return [hand(start + t, pinch=gap, x=x)
            for t, x in ((.46, .5), (.50, .5), (.55, .51), (.60, .525))]


def side_point(t, ratio=.65, x=.5):
    """Point sideways from the index knuckle while the palm still faces up."""
    sample = hand(t, x=x)
    pts = list(sample.landmarks)
    for i, length in enumerate((.45, .75, 1.05), 6):
        pts[i] = replace(pts[5], x=pts[5].x - .95 * length * .16,
                         y=pts[5].y - .31 * length * .16)
    pts[4] = replace(pts[8], x=pts[8].x + ratio * .16)
    return replace(sample, landmarks=tuple(pts))


def test_oblique_finger_continues_existing_move_without_arming_on_its_own():
    rec = GestureRecognizer()
    assert not rec.process(side_point(0)).events
    rec.process(hand(.1, pinch=.8))
    first = rec.process(side_point(.15))
    assert first.posture == "neutral" and names(first) == ["move"]
    for i in range(1, 12):
        out = rec.process(side_point(.15 + i * .05, x=.5 + .02 * i))
        assert names(out) == ["move"]
    assert out.cursor[0] > first.cursor[0]
    assert not rec.process(side_point(1.)).events
    rec.process(hand(1.1, pinch=.8))
    rec.process(hand(1.15, "fist"))
    assert not rec.process(side_point(1.2)).events


def test_side_pinch_reopens_once_without_drag_or_bounce_click():
    rec = GestureRecognizer()
    rec.process(hand(0, pinch=.7))
    anchor = rec.process(side_point(.05)).cursor
    # Held contact, partial reopening, then repeated small fluctuations.
    results = [rec.process(side_point(.1 + .05 * i, ratio))
               for i, ratio in enumerate([.18, .18, .31, .32, .18, .19, .33, .33] * 3)]
    events = [e for r in results for e in r.events]
    assert [e.name for e in events] == ["click"]
    assert (events[0].data["x"], events[0].data["y"]) == anchor
    assert names(rec.process(hand(1.4, pinch=.8))) == ["move"]


def test_side_pinch_still_supports_drag_and_rejects_one_frame_rebound():
    rec = GestureRecognizer()
    rec.process(hand(0, pinch=.7))
    rec.process(side_point(.05))
    results = [rec.process(side_point(.1 + .05 * i, ratio))
               for i, ratio in enumerate([.18, .18, .31, .18] + [.19] * 7)]
    assert not any(r.events for r in results)
    assert results[-1].pinch_phase == "ready"
    assert not rec.process(side_point(.65, .18, x=.51)).events
    assert names(rec.process(side_point(.70, .18, x=.525))) == ["drag_start", "drag"]
    assert names(rec.process(side_point(.75, .31, x=.53))) == ["drag"]
    assert names(rec.process(side_point(.80, .32, x=.54))) == ["drag"]
    assert names(rec.process(side_point(.85, .65, x=.54))) == ["drag_end"]


def test_shallow_angled_tap_requires_clear_release_and_keeps_the_anchor():
    rec = GestureRecognizer()
    rec.process(hand(0, pinch=.8))
    anchor = rec.process(side_point(.05)).cursor
    for t, ratio in ((.1, .40), (.15, .28), (.2, .27), (.25, .31), (.3, .36)):
        assert not rec.process(side_point(t, ratio)).events
    assert not rec.process(hand(.35, pinch=.42)).events
    tap = rec.process(hand(.40, pinch=.48))
    assert names(tap) == ["click"] and tap.cursor == anchor


@pytest.mark.parametrize("case", ["no_pointer", "flicker", "moved", "fist", "hold", "lost"])
def test_shallow_contact_does_not_click_or_drag_from_uncertain_evidence(case):
    rec = GestureRecognizer()
    if case != "no_pointer":
        rec.process(hand(0, pinch=.8))
        rec.process(side_point(.05))
    x = .65 if case == "moved" else .5
    samples = [side_point(.1, .4), side_point(.15, .28, x)]
    if case != "flicker":
        samples.append(side_point(.20, .27, x))
    if case == "hold":
        samples.extend(side_point(.25 + i * .05, .27) for i in range(14))
    if case == "lost":
        samples.append(HandSample(.25, ()))
    if case == "fist":
        samples.append(hand(.25, "fist", pinch=.08))
    t = samples[-1].timestamp
    samples.extend(hand(t + i*.05, pinch=.7) for i in range(1, 4))
    for sample in samples:
        assert set(names(rec.process(sample))) <= {"move"}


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


@pytest.mark.parametrize("posture", ["open", "fist", "pointer", "middle_scroll", "thumbs_up",
                                     "two_finger_scroll", "neutral"])
@pytest.mark.parametrize("rotation", [0, pi / 2, pi, -pi / 3])
@pytest.mark.parametrize("scale", [0.06, 0.16, 0.3])
def test_posture_is_invariant_to_rotation_and_distance(posture, rotation, scale):
    result = GestureRecognizer().process(hand(0, posture, rotation=rotation, scale=scale, tilt=0.45))
    assert result.posture == ("fist" if posture == "thumbs_up" else posture)


def test_click_is_emitted_on_release_without_waiting_for_a_double_click():
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    recognizer.process(hand(-.03, pinch=.8))
    assert "click" not in names(recognizer.process(hand(0, pinch=0.1)))
    # The first open frame only starts the release confirmation.
    assert not recognizer.process(hand(0.1, pinch=0.6)).events
    result = recognizer.process(hand(0.15, pinch=0.6))
    clicks = [event for event in result.events if event.name == "click"]
    assert len(clicks) == 1
    # One confirmation frame after the release, not the old 300 ms deferral.
    assert clicks[0].timestamp == pytest.approx(0.15, abs=1e-9)
    assert clicks[0].data["x"] == pytest.approx(result.cursor[0], abs=1e-9)
    assert clicks[0].data["y"] == pytest.approx(result.cursor[1], abs=1e-9)
    assert "click" not in names(recognizer.process(hand(0.3, pinch=0.6)))


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_clean_short_taps_click_on_first_clear_release_and_keep_the_anchor(fps):
    recognizer = GestureRecognizer()
    anchor = recognizer.process(hand(-1 / fps, pinch=.8)).cursor
    for tap, expected in enumerate(("click", "double_click")):
        start = tap * .30
        frames = max(3, round(.15 * fps))
        for i in range(frames):
            assert not recognizer.process(hand(start + i / fps, pinch=.1)).events
        released = recognizer.process(hand(start + frames / fps, pinch=.7))
        assert names(released) == [expected]
        assert released.cursor == anchor
        following = recognizer.process(hand(start + (frames + 1) / fps, pinch=.7))
        assert names(following) == ["move"]


@pytest.mark.parametrize("case", ["disabled", "buffer", "weak", "uncertain", "gap", "long"])
def test_borderline_releases_still_need_two_open_frames(case):
    recognizer = GestureRecognizer(GestureConfig(fast_tap=case != "disabled"))
    recognizer.process(hand(-.03, pinch=.8))
    for i in range(9 if case == "long" else 3):
        ratio = .3 if i == 1 and case == "buffer" else .1
        assert not recognizer.process(hand(i * .04, pinch=ratio)).events
    t = {"gap": .22, "long": .36}.get(case, .12)
    posture = "neutral" if case == "uncertain" else "pointer"
    assert not recognizer.process(hand(t, posture, pinch=.41 if case == "weak" else .8)).events
    assert names(recognizer.process(hand(t + .04, pinch=.8))) == ["click"]


def test_default_drag_arms_at_half_a_second_then_needs_motion_and_releases_immediately():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    for i in range(10):
        assert not recognizer.process(hand(i / 20, pinch=.1)).events
    ready = recognizer.process(hand(.50, pinch=.1))
    assert ready.pinch_phase == "ready" and ready.progress == 1 and not ready.events
    assert not recognizer.process(hand(.55, pinch=.1, x=.51)).events
    assert names(recognizer.process(hand(.60, pinch=.1, x=.525))) == ["drag_start", "drag"]
    assert names(recognizer.process(hand(.65, pinch=.8, x=.525))) == ["drag_end"]


def test_second_tap_within_window_becomes_double_click_after_a_first_click():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    timeline = [(0, 0.1), (0.1, 0.6), (0.15, 0.6), (0.28, 0.1), (0.38, 0.6), (0.45, 0.6)]
    events = [event for timestamp, pinch in timeline
              for event in recognizer.process(hand(timestamp, pinch=pinch)).events]
    assert [event.name for event in events] == ["click", "double_click"]
    first, second = events
    # The double click reuses the first click's pixel so the system can coalesce
    # the pair; the action layer sends only the missing click.
    assert (second.data["x"], second.data["y"]) == (first.data["x"], first.data["y"])
    assert second.data["prior"] == 1


def test_two_taps_far_apart_stay_two_independent_clicks():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    events = []
    for timestamp, x in [(0, 0.5), (0.1, 0.5), (0.15, 0.5), (0.28, 0.9), (0.38, 0.9), (0.45, 0.9)]:
        events.extend(recognizer.process(hand(timestamp, pinch=0.1 if timestamp in (0, 0.28) else 0.6,
                                              x=x)).events)
    assert [event.name for event in events] == ["click", "click"]


def test_single_frame_flicker_is_not_a_click():
    recognizer = GestureRecognizer(GestureConfig(min_tap=0.06))
    recognizer.process(hand(-.03, pinch=.8))
    events = []
    for timestamp, pinch in [(0, 0.1), (1 / 30, 0.6), (2 / 30, 0.6), (0.5, 0.6)]:
        events.extend(recognizer.process(hand(timestamp, pinch=pinch)).events)
    assert "click" not in [event.name for event in events]


def test_pinch_ratio_is_reported_for_diagnostics():
    recognizer = GestureRecognizer()
    assert recognizer.process(hand(0, pinch=0.1)).pinch_ratio == pytest.approx(0.1, abs=1e-6)
    assert recognizer.process(hand(0.1, pinch=0.31)).pinch_ratio == pytest.approx(0.31, abs=1e-6)
    assert recognizer.process(hand(0.2, pinch=0.6)).pinch_ratio == pytest.approx(0.6, abs=1e-6)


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
                # The second tap must clear the release debounce and stay inside
                # the double-click window measured from the first click.
                closed = closed or 0.45 <= timestamp < 0.6
        dx = min(.1, max(0., timestamp - .67) * .35) if action == "drag_start" else 0.
        result = recognizer.process(hand(timestamp, pinch=0.1 if closed else 0.6, x=.5 + dx))
        events.extend(item.name for item in result.events)
    discrete = [name for name in events if name in {"click", "double_click", "drag_start", "drag_end"}]
    expected = {"click": ["click"], "double_click": ["click", "double_click"],
                "drag_start": ["drag_start", "drag_end"]}[action]
    assert discrete == expected


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("kind", ["still", "tip_bend", "jitter", "outlier", "early", "opening"])
def test_slow_single_click_never_presses_a_button_while_held(fps, kind):
    from handbridge.actions import ActionExecutor, RecordingBackend
    from handbridge.profiles import DEFAULT_PROFILES

    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    rec = GestureRecognizer()
    anchor = rec.process(hand(-1/fps, pinch=.8)).cursor
    events = []
    end = round(.73 * fps)
    for i in range(end + 2):  # Include both frames confirming release.
        t = i / fps
        closed = i < end
        gap = .14 if closed else .65
        offset = 0.
        bend = 0.
        if kind == "tip_bend":
            bend = .04 * min(1., max(0., (t - .5) / .15))
        elif kind == "jitter":
            offset = .004 * sin(40 * t)
        elif kind == "outlier":
            offset = .04 if i == round(.60 * fps) else 0.
        elif kind == "early":
            offset = min(.06, max(0., (t - .12) * .25))
        elif kind == "opening" and closed and t >= .50:
            gap = .35
            offset = (t - .50) * .35
        result = rec.process(bending_hand(t, gap, bend, x=.5 + offset))
        if closed:
            assert not result.events and result.cursor == anchor
        for event in result.events:
            executor.execute(event, DEFAULT_PROFILES["default"])
            events.append(event.name)
    assert events == ["click"]
    assert result.cursor == anchor
    assert not executor.held_buttons
    assert all(e[0] not in {"mouse_down", "mouse_up"} for e in backend.events)


@pytest.mark.parametrize("kind", ["abandoned", "weak", "drift", "spike", "lost", "abort"])
def test_drag_ready_does_not_send_a_delayed_click_or_leave_a_button_down(kind):
    rec = GestureRecognizer()
    rec.process(hand(-.04, pinch=.8))
    samples = []
    for i in range(36 if kind in {"abandoned", "drift", "spike"} else 18):
        x = .5
        if kind == "drift":
            x += .002 * i  # Appreciable accumulated travel, little recent motion.
        if kind == "spike" and i == 16:
            x += .05  # Will later become the oldest frame in the window.
        # Enter the ready state before holding the pointing pose long
        # enough to abandon the weak grip.
        gap = .34 if kind == "weak" and i > 8 else .12
        samples.append(hand(i * .04, pinch=gap, x=x))
    t = samples[-1].timestamp
    if kind == "lost":
        samples.append(HandSample(t + .04, ()))
    elif kind == "abort":
        samples += [hand(t + i * .04, "fist") for i in range(1, 6)]
    t = samples[-1].timestamp
    samples.extend(hand(t + i * .04, pinch=.7) for i in range(1, 6))
    results = [rec.process(s) for s in samples]
    assert any(r.pinch_phase == "ready" for r in results)
    assert {e.name for r in results for e in r.events} <= {"move"}


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("hold,scale,angle", [(.2, .09, 0.), (.5, .16, pi), (.9, .22, pi/2)])
def test_drag_only_after_configured_hold_and_whole_hand_motion(fps, hold, scale, angle):
    rec = GestureRecognizer(GestureConfig(drag_hold=hold))
    anchor = rec.process(hand(-1/fps, pinch=.7, scale=scale)).cursor
    events = []
    begin = hold + .55  # Even a prolonged stationary hold may still start a drag.
    for i in range(round((begin + .7) * fps)):
        t = i / fps
        distance = scale * min(.5, max(0., t - begin) * 1.4)
        sample = hand(t, pinch=.11 if t < begin + .5 else .65, scale=scale,
                      x=.5 + distance * cos(angle), y=.7 + distance * sin(angle))
        result = rec.process(sample)
        if t <= begin:
            assert not result.events
        events += result.events
    discrete = [e for e in events if e.name not in {"drag", "move"}]
    assert [e.name for e in discrete] == ["drag_start", "drag_end"]
    start, end = discrete
    assert begin < start.timestamp <= begin + .21
    assert (start.data["x"], start.data["y"]) == anchor
    assert any(e.name == "drag" for e in events)
    assert ((end.data["x"] - anchor[0]) * cos(angle)
            + (end.data["y"] - anchor[1]) * sin(angle)) > .01


@pytest.mark.parametrize("break_kind", ["brief_open", "gap", "ambiguous"])
def test_partial_drag_motion_is_discarded_on_interruption(break_kind):
    rec = GestureRecognizer()
    rec.process(hand(-.03, pinch=.8))
    for i in range(16):
        rec.process(hand(i * .04, pinch=.1))
    assert not rec.process(hand(.64, pinch=.12, x=.51)).events
    t = .68
    if break_kind == "brief_open":
        assert not rec.process(hand(t, pinch=.45, x=.52)).events
    elif break_kind == "ambiguous":
        assert not rec.process(hand(t, "fist")).events
    else:
        t += .12
    for i in range(1, 10):
        assert not rec.process(hand(t + i * .04, pinch=.12, x=.54)).events
    assert not rec.process(HandSample(t + .45, ())).events


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("dx", [.035, -.05, .08])
@pytest.mark.parametrize("start,duration", [(.52, .2), (.62, .25)])
def test_whole_hand_withdrawal_during_finger_opening_is_a_slow_click(fps, dx, start, duration):
    # The wrist, palm and both tips all travel together. Even the last
    # below-threshold grip samples already contain substantial motion.
    rec = GestureRecognizer()
    anchor = rec.process(hand(-1/fps, pinch=.7)).cursor
    events = []
    for i in range(fps + 1):
        t = i / fps
        progress = max(0., min(1., (t - start) / duration))
        result = rec.process(hand(t, pinch=.1 + .30 * progress, x=.5 + dx * progress))
        events.extend(e for e in result.events if e.name != "move")
    assert [e.name for e in events] == ["click"]
    assert (events[0].data["x"], events[0].data["y"]) == anchor
    assert events[0].timestamp >= start + .9 * duration


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("direction", [-1, 1])
def test_short_stroke_keeps_motion_beyond_threshold_even_if_already_stopped(fps, direction):
    rec = GestureRecognizer(GestureConfig(smoothing=1.))
    anchor = rec.process(hand(-1 / fps, pinch=.75)).cursor
    events = []
    for i in range(fps):
        t = i / fps
        progress = min(1., max(0., (t - .51) / .15))
        sample = hand(t, pinch=.12 if t < .72 else .65, x=.50 + .035 * progress * direction)
        events += rec.process(sample).events
    assert [e.name for e in events if e.name not in {"move", "drag"}] == ["drag_start", "drag_end"]
    assert [e.name for e in events[:2]] == ["drag_start", "drag"]
    assert events[0].timestamp == events[1].timestamp
    assert events[0].data == {"x": anchor[0], "y": anchor[1]}
    end = next(e for e in events if e.name == "drag_end")
    assert end.data["x"] == pytest.approx(anchor[0] + direction * (.035 - .016) / .60)
    assert end.data["y"] == pytest.approx(anchor[1])


def test_release_on_drag_threshold_frame_never_starts_a_drag():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    recognizer.process(hand(0, pinch=0.1))
    result = recognizer.process(hand(0.65, pinch=0.6))
    assert "drag_start" not in names(result)
    result = recognizer.process(hand(0.96, pinch=0.6))
    assert names(result).count("click") == 1


def test_pinch_hysteresis_and_drag_release_are_reliable():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    recognizer.process(hand(0, pinch=0.1))
    assert not recognizer.process(hand(0.3, pinch=0.29)).events
    results = [recognizer.process(sample) for sample in drag_motion(gap=.29)]
    assert [e.name for r in results for e in r.events] == ["drag_start", "drag"]
    assert names(recognizer.process(hand(0.7, pinch=0.29))) == ["drag"]
    assert names(recognizer.process(hand(0.72, pinch=0.6))) == ["drag_end"]
    assert "drag_end" not in names(recognizer.process(hand(0.75, pinch=0.6)))


def active_drag(**config):
    rec = GestureRecognizer(GestureConfig(**config))
    rec.process(hand(-.04, pinch=.8))
    rec.process(hand(0., pinch=.1))
    for sample in drag_motion():
        start = rec.process(sample)
    assert names(start) == ["drag_start", "drag"]
    return rec, start.cursor


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("adaptive", [True, False])
def test_palm_drags_through_a_closed_fist_and_opens_at_the_last_position(fps, adaptive):
    rec, start = active_drag(smoothing=1., adaptive_pointer=adaptive, advanced_gestures=True)
    # Imitate an occluded thumb, a compact fist and an extended thumb in
    # turn. Neither the 120 ms pre-click ambiguity rule nor a thumb gap
    # alone can end a drag. The MCPs and wrist travel together.
    for i in range(1, 2 * fps + 1):
        u = i / (2 * fps)
        pose = ("fist", "thumbs_up", "fist")[i % 3]
        sample = hand(.6 + i / fps, pose, pinch=(.10, .85, .379)[i % 3],
                      x=.525 + .12 * u, y=.7 - .144 * u)
        result = rec.process(sample)
        assert names(result) == ["drag"] and result.gesture == "drag"
        assert result.cursor == pytest.approx((start[0] + .2 * u, start[1] - .2 * u))
        assert tuple(result.events[0].data.values()) == pytest.approx(result.cursor)
    end = rec.process(hand(2.6 + 1 / fps, pinch=.74, x=.645, y=.556))
    assert names(end) == ["drag_end"] and end.cursor == result.cursor
    resume = rec.process(hand(2.6 + 2 / fps, pinch=.74, x=.645, y=.556))
    assert names(resume) == ["move"] and resume.cursor == result.cursor


@pytest.mark.parametrize("dt", [1/60, 1/15, .16])
def test_drag_ignores_single_weak_opening_and_requires_a_fresh_confirmation(dt):
    rec, _ = active_drag(smoothing=1.)
    for time, gap, pose in [(.64, .394, "pointer"), (.70, .31, "pointer"),
                            (.74, .70, "fist"), (.77, .39, "pointer"),
                            (.81, .11, "fist"), (.88, .40, "pointer")]:
        result = rec.process(hand(time, pose, pinch=gap, x=.58))
        assert names(result) == ["drag"]
    assert names(rec.process(hand(.88 + dt, pinch=.40, x=.58))) == ["drag_end"]
    assert names(rec.process(hand(.94 + dt, pinch=.72, x=.58))) == ["move"]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("grip", ["confirmed", "short", "none", "unmoved"])
def test_fist_motion_only_starts_after_an_armed_pinch(fps, grip):
    rec = GestureRecognizer(GestureConfig(smoothing=1.))
    aim = rec.process(hand(-1/fps, pinch=.8)).cursor
    hold = {"confirmed": .75, "unmoved": .75, "short": .2, "none": 0.}[grip]
    for i in range(round(hold * fps)):
        assert not rec.process(hand(i/fps, pinch=.13)).events
    events = []
    for i in range(fps):
        shift = 0. if grip == "unmoved" else min(.14, max(0., (i/fps-.20) * .4))
        r = rec.process(hand(hold + i/fps, "fist", pinch=.61, x=.50 + shift))
        events.extend(r.events)
    for i in range(3):
        events.extend(rec.process(hand(hold + 1. + i/fps, pinch=.8)).events)
    actions = [e for e in events if e.name not in {"move", "drag"}]
    if grip == "confirmed":
        assert [e.name for e in actions] == ["drag_start", "drag_end"]
        assert actions[0].data == dict(zip(("x", "y"), aim))
        assert actions[-1].data["x"] > aim[0] + .15
    else:
        assert not actions and not any(e.name == "drag" for e in events)


@pytest.mark.parametrize("x,y,edge", [(.97, .99, (1., 1.)), (.06, .28, (0., 0.))])
def test_palm_drag_can_reverse_immediately_after_overshooting_edges(x, y, edge):
    rec, _ = active_drag(smoothing=1., edge_assist=True, movement_rect=(.2, .17, .8, .53))
    corner = rec.process(hand(.68, "fist", x=x, y=y))
    assert names(corner) == ["drag"] and corner.cursor == edge
    direction = -1 if edge[0] else 1
    back = rec.process(hand(.74, "fist", x=x + direction * .03, y=y + direction * .018))
    assert back.cursor == pytest.approx(tuple(v + direction * .05 for v in edge))
    assert names(rec.process(HandSample(.80, ()))) == ["drag_end"]
    assert not rec.process(HandSample(.86, ())).events


@pytest.mark.parametrize("failure", ["lost", "invalid", "gap", "backwards"])
def test_tracking_failures_release_drag_exactly_once(failure):
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    recognizer.process(hand(0, pinch=0.1))
    events = [e.name for s in drag_motion() for e in recognizer.process(s).events]
    assert events == ["drag_start", "drag"]
    sample = {
        "lost": HandSample(0.7, ()),
        "invalid": HandSample(0.7, (Landmark(float("nan"), 0),) * 21),
        "gap": hand(2, pinch=0.6),
        "backwards": hand(0.1, pinch=0.6),
    }[failure]
    assert names(recognizer.process(sample)).count("drag_end") == 1
    assert "drag_end" not in names(recognizer.process(HandSample(sample.timestamp + 0.01, ())))


def test_reset_drops_the_tap_that_was_being_confirmed():
    recognizer = GestureRecognizer()
    recognizer.process(hand(-.03, pinch=.8))
    recognizer.process(hand(0, pinch=0.1))
    recognizer.process(hand(0.1, pinch=0.6))
    recognizer.reset()
    assert "click" not in names(recognizer.process(hand(1, pinch=0.6)))


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("direction", ["left", "right", "up", "down"])
def test_swipe_direction_and_count_are_frame_rate_independent(fps, direction):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for frame in range(round(fps * 1.2) + 1):
        timestamp = frame / fps
        travel = max(0.0, min(0.3, (timestamp - 0.2) * 0.85))
        dx = travel * (-1 if direction == "left" else 1) if direction in {"left", "right"} else 0
        dy = travel * (-1 if direction == "up" else 1) if direction in {"up", "down"} else 0
        events.extend(recognizer.process(hand(timestamp, "open", x=0.5 + dx, y=0.7 + dy)).events)
    assert [event.name for event in events if event.name.startswith("swipe_")] == [f"swipe_{direction}"]


def test_final_frame_small_reversal_does_not_invert_downward_swipe():
    recognizer = GestureRecognizer(GestureConfig(swipe_distance=0.14, swipe_stable=0.18,
                                                advanced_gestures=True))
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
        result = recognizer.process(hand(timestamp, "two_finger_scroll", y=y))
        amounts.extend(event.data["amount"] for event in result.events if event.name == "scroll")
    assert sum(amounts) == 4


@pytest.mark.parametrize("source,target,event", [("fist", "open", "fist_open"), ("open", "fist", "open_fist")])
def test_posture_transition_survives_intermediate_pose(source, target, event):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for timestamp, posture in [(0, source), (0.15, source), (0.22, "neutral"), (0.3, "neutral"),
                               (0.4, target), (0.55, target), (0.65, target)]:
        events.extend(recognizer.process(hand(timestamp, posture)).events)
    assert [item.name for item in events if item.name in {"fist_open", "open_fist"}] == [event]


def test_slow_unrelated_postures_do_not_form_transition():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for timestamp, posture in [(0, "fist"), (0.2, "fist"), (0.6, "neutral"), (1.0, "neutral"),
                               (1.4, "neutral"), (1.8, "open"), (2.0, "open")]:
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


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_default_cursor_tracks_a_sweep_quickly_and_filters_stationary_noise(fps):
    recognizer = GestureRecognizer()
    lag = []
    # A one-screen-width-per-second sweep makes normalized lag equal to seconds.
    for i in range(-10, fps // 2 + 1):
        t = i / fps
        sample = hand(t, x=.4 + .6 * max(0, t))
        target = (sample.landmarks[8].x - .2) / .6
        cursor = recognizer.process(sample).cursor[0]
        if t >= .15:
            lag.append(abs(target - cursor))
    assert mean(lag) < .025

    recognizer.reset()
    rng = Random(123)
    noise = [rng.gauss(0, .004) for _ in range(500)]
    output = [recognizer.process(hand(i / fps, x=.5 + .6 * delta)).cursor[0]
              for i, delta in enumerate(noise)]
    assert pstdev(output[10:]) < .65 * pstdev(noise[10:])


def test_isolated_tip_jump_is_rejected_but_sustained_change_and_raw_mode_pass():
    original = hand(0)
    points = list(original.landmarks)
    points[8] = replace(points[8], x=points[8].x + .024)
    jumped = replace(original, timestamp=.033, landmarks=tuple(points))
    recognizer = GestureRecognizer()
    # The local predictor requires two observations to estimate palm-relative motion.
    recognizer.process(replace(original, timestamp=-.033))
    start = recognizer.process(original).cursor
    assert recognizer.process(jumped).cursor == pytest.approx(start)
    assert recognizer.process(replace(jumped, timestamp=.066)).cursor[0] > start[0] + .02
    raw = GestureRecognizer(GestureConfig(smoothing=1))
    raw.process(original)
    assert raw.process(jumped).cursor[0] == pytest.approx(start[0] + .04)


def test_one_uncertain_frame_does_not_freeze_the_returning_pointer():
    recognizer = GestureRecognizer()
    start = recognizer.process(hand(0)).cursor
    uncertain = recognizer.process(hand(.035, "neutral", x=.55))
    assert not uncertain.events and uncertain.cursor == start
    resumed = recognizer.process(hand(.07, x=.56))
    assert names(resumed) == ["move"]
    assert resumed.cursor[0] > start[0] + .08


@pytest.mark.parametrize("config", [
    {"adaptive_pointer": 1}, {"smoothing": 0}, {"smoothing": 1.5}, {"pinch_close": 0.5},
    {"movement_rect": (0.8, 0.1, 0.2, 0.9)}, {"drag_hold": -1},
    {"swipe_window": float("nan")}, {"fast_tap": "true"},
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


def bending_hand(timestamp, ratio, bend=0.0, **kwargs):
    """Keep the palm fixed while both fingertips travel during closure."""
    sample = hand(timestamp, pinch=ratio, **kwargs)
    points = list(sample.landmarks)
    for index in (4, 8):
        points[index] = replace(points[index], x=points[index].x + bend,
                                y=points[index].y + bend)
    return replace(sample, landmarks=tuple(points))


def relaxed_pointer(t, x=.5):
    """Neighbouring fingers have straightened partway through a sweep."""
    sample = hand(t, pinch=.98, x=x)
    p = list(sample.landmarks)
    for mcp in (9, 13):
        for j, (dx, dy) in enumerate(((0., -.45), (.18, -.68), (.24, -.79)), 1):
            p[mcp + j] = replace(p[mcp], x=p[mcp].x + dx * .16, y=p[mcp].y + dy * .16)
    return replace(sample, landmarks=tuple(p))


def compact_contact(t, ratio=.29, x=.5):
    """The index bends behind the PIP with the other fingertips stationary."""
    sample = hand(t, x=x)
    p = list(sample.landmarks)
    p[7] = replace(p[0], x=x - .18 * .16, y=.7 - 1.46 * .16)
    p[8] = replace(p[0], x=x - .10 * .16, y=.7 - 1.05 * .16)
    p[4] = replace(p[8], x=p[8].x + ratio * .16)
    return replace(sample, landmarks=tuple(p))


def open_aim(rec):
    return [rec.process(hand(t, pinch=1.12)) for t in (0., .04, .08)][-1].cursor


def test_relaxed_move_continues_without_arming_a_click_or_starting_on_its_own():
    rec = GestureRecognizer()
    assert not rec.process(relaxed_pointer(-.04)).events
    anchor = open_aim(rec)
    for i in range(1, 12):
        out = rec.process(relaxed_pointer(.08 + i * .03, .5 + .005 * i))
        assert out.posture == "neutral" and names(out) == ["move"]
        assert out.cursor[0] > anchor[0]
    for i, ratio in enumerate((.1, .1, .8, .9), 1):
        out = rec.process(hand(.41 + .04 * i, pinch=ratio))
        assert set(names(out)) <= {"move"}


@pytest.mark.parametrize("pose", ["fist", "open", "two_finger_scroll", "middle_scroll"])
def test_relaxed_motion_yields_to_other_poses(pose):
    rec = GestureRecognizer()
    open_aim(rec)
    rec.process(relaxed_pointer(.12))
    assert not rec.process(hand(.16, pose)).events
    assert not rec.process(relaxed_pointer(.20)).events


def test_contact_uses_stable_pre_bend_position_after_a_last_frame_twitch():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    motion = [(1.12, 0), (1.12, 0), (1.12, .003), (.93, .009), (.55, .018),
              (.1, .026), (.1, .03), (.82, 0), (1.1, 0)]
    results = [rec.process(bending_hand(i * .03, ratio, z))
               for i, (ratio, z) in enumerate(motion)]
    anchor = results[0].cursor
    assert results[3].cursor != anchor
    assert results[4].pinch_phase == "approach"
    assert names(results[4]) == ["move"]
    assert results[5].pinch_phase == "closed"
    assert all(r.cursor == anchor for r in results[4:])
    assert names(results[-1]) == ["click"]
    assert results[-1].events[0].data == dict(zip(("x", "y"), anchor))


def test_turn_of_palm_invalidates_an_early_bend():
    from handbridge.pinch import PinchAnchor

    anchor = PinchAnchor()
    anchor.remember(0, (.2, .2), hand(0, pinch=1.15).landmarks, .16, 1.15)
    assert anchor.position(.04, bending_hand(.04, .98, .009).landmarks, .16, .98)
    # Tilt just the palm axis in depth, preserving the image-space palm centre.
    points = list(bending_hand(.08, .36, .02).landmarks)
    points[9] = replace(points[9], z=.08)
    assert anchor.position(.08, points, .179, .36) is None


@pytest.mark.parametrize("kind", ["compact", "shallow"])
def test_brief_two_tip_approach_requires_rebound_and_uses_pre_contact_aim(kind):
    rec = GestureRecognizer()
    anchor = open_aim(rec)
    seq = ([compact_contact(t) for t in (.12, .16, .20)] if kind == "compact" else
           [bending_hand(.12, .53, .012), bending_hand(.16, .30, .025),
            bending_hand(.20, .44, .015)])
    results = [rec.process(s) for s in seq + [hand(.24, pinch=.8)]]
    assert all(not r.events and r.cursor == anchor for r in results)
    assert results[1].pinch_phase == "candidate"
    if kind == "compact":
        assert results[1].posture == "fist"
    result = rec.process(hand(.28, pinch=1.))
    assert names(result) == ["click"]
    assert result.cursor == anchor
    assert names(rec.process(hand(.32, pinch=1.))) == ["move"]


@pytest.mark.parametrize("failure", ["flicker", "fist", "lost", "jump", "hold", "gap",
                                     "no_aim", "no_thumb", "open", "moved", "scroll"])
def test_uncertain_contact_cancels_without_any_button_events(failure):
    rec = GestureRecognizer()
    if failure != "no_aim":
        open_aim(rec)
    seq = [compact_contact(.12), compact_contact(.16), compact_contact(.20)]
    if failure == "flicker":
        seq = seq[:1]
    elif failure == "fist":
        seq[1] = hand(.16, "fist", pinch=.07)
    elif failure == "lost":
        seq[1] = HandSample(.16, ())
    elif failure == "jump":
        seq[1] = compact_contact(.16, x=.61)
    elif failure == "hold":
        seq += [compact_contact(.20 + .04*i) for i in range(1, 18)]
    elif failure == "gap":
        seq = [seq[0], compact_contact(.26)]
    elif failure == "no_thumb":
        seq = [hand(.12, pinch=.54), hand(.16, pinch=.30), hand(.20, pinch=.30)]
    elif failure == "open":
        seq[1] = hand(.16, "open")
    elif failure == "moved":
        seq = [compact_contact(s.timestamp, x=.6) for s in seq]
    elif failure == "scroll":
        seq[1] = hand(.16, "two_finger_scroll")
    t = seq[-1].timestamp
    seq.extend(hand(t + i * .04, pinch=1.) for i in range(1, 5))
    for sample in seq:
        assert set(names(rec.process(sample))) <= {"move"}


def test_ambiguous_approach_can_become_a_real_hold_with_a_fresh_drag_timer():
    rec = GestureRecognizer()
    aim = open_aim(rec)
    assert rec.process(compact_contact(.12)).pinch_phase == "candidate"
    assert rec.process(hand(.16, pinch=.1)).pinch_phase == "closed"
    assert not rec.process(hand(.63, pinch=.1)).events
    assert rec.process(hand(.67, pinch=.1)).pinch_phase == "ready"
    assert not rec.process(hand(.71, pinch=.1, x=.51)).events
    start = rec.process(hand(.75, pinch=.1, x=.525))
    assert names(start) == ["drag_start", "drag"]
    assert start.events[0].data == {"x": aim[0], "y": aim[1]}
    assert names(rec.process(hand(.79, pinch=.8, x=.525))) == ["drag_end"]


def test_rejected_fist_cannot_arm_a_following_closure_until_the_pointer_moves():
    rec = GestureRecognizer()
    open_aim(rec)
    # One folded sample followed by a non-contact plateau and a release.
    for t, gap, bend in [(.12, .19, .09), (.16, .29, .09), (.2, .65, 0), (.24, .8, 0),
                         (.28, .15, .09), (.32, .14, .09), (.36, .7, 0), (.40, .8, 0)]:
        assert set(names(rec.process(bending_hand(t, gap, bend)))) <= {"move"}
    for t, gap in [(.44, .12), (.48, .12), (.52, .8)]:
        assert not rec.process(hand(t, pinch=gap)).events
    assert names(rec.process(hand(.56, pinch=.9))) == ["click"]


def test_single_fist_contact_then_hover_cannot_click_or_drag():
    rec = GestureRecognizer()
    open_aim(rec)
    seq = [bending_hand(.12, .19, .09)]
    seq += [bending_hand(.12 + i * .04, .29, .09) for i in range(1, 15)]
    seq += [hand(.72, pinch=.84), hand(.76, pinch=.9)]
    for sample in seq:
        assert set(names(rec.process(sample))) <= {"move"}


@pytest.mark.parametrize("smoothing", [.15, .35, 1.])
def test_early_index_bend_is_removed_through_contact_and_unfolding(smoothing):
    # The index starts moving well before the old 0.57 preparation threshold.
    rec = GestureRecognizer(GestureConfig(smoothing=smoothing))
    motion = [(1.15, 0), (1.14, 0), (1.01, .008), (.90, .012), (.75, .016),
              (.46, .028), (.18, .035), (.12, .04), (.11, .04), (.72, .018),
              (.95, .009), (1.09, .003), (1.12, 0)] + [(1.1, 0)] * 8
    results = [rec.process(bending_hand(i / 30, ratio, bend))
               for i, (ratio, bend) in enumerate(motion)]
    target = results[0].cursor
    assert all(r.cursor == pytest.approx(target) for r in results)
    actions = [e for r in results for e in r.events if e.name != "move"]
    assert [e.name for e in actions] == ["click"]
    assert (actions[0].data["x"], actions[0].data["y"]) == target


def test_a_late_closure_restores_the_desktop_before_the_click():
    from handbridge.actions import ActionExecutor, RecordingBackend
    from handbridge.profiles import DEFAULT_PROFILES

    rec = GestureRecognizer(GestureConfig(smoothing=1))
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    seq = [(1.12, 0.), (1.03, .006), (.52, .018), (.18, .03), (.1, .04),
           (.8, .02), (.9, .01)]
    results = []
    for i, (ratio, bend) in enumerate(seq):
        out = rec.process(bending_hand(i / 30, ratio, bend))
        results.append(out)
        for e in out.events:
            executor.execute(e, DEFAULT_PROFILES["default"])
    aim = results[0].cursor
    assert results[1].cursor != aim
    assert results[2].cursor == aim
    assert backend.events[2] == ("move", *aim)
    assert backend.events[-2:] == [("move", *aim), ("click", "left", 1)]


def test_index_sweep_with_open_thumb_does_not_jump_back_to_old_position():
    from handbridge.pinch import PinchAnchor

    anchor = PinchAnchor()
    start = hand(0, pinch=1).landmarks
    anchor.remember(0, (.35, .5), start, .16, 1.)
    # Move just the index towards the stationary thumb. It is still far
    # from contact when the hand sweeps across the screen.
    for i, gap in enumerate((.88, .74, .68, .56, .52, .4), 1):
        p = list(start)
        p[8] = replace(p[8], x=p[4].x - .16 * gap)
        t = i * .04
        assert anchor.position(t, p, .16, gap) is None
        anchor.remember(t, (.35 + .04*i, .5), p, .16, gap)


@pytest.mark.parametrize("interruption", ["gap", "palm", "scale"])
def test_pinch_anchor_drops_old_position_on_interruption(interruption):
    from handbridge.pinch import PinchAnchor

    anchor = PinchAnchor()
    aim = (.25, .25)
    anchor.remember(0, aim, hand(0, pinch=1.15).landmarks, .16, 1.15)
    assert anchor.position(.04, bending_hand(.04, .98, .009).landmarks, .16, .98) == aim
    t = .16 if interruption == "gap" else .08
    scale = .21 if interruption == "scale" else .16
    x = .52 if interruption == "palm" else .50
    current = bending_hand(t, .45, .02, x=x)
    assert anchor.position(t, current.landmarks, scale, .45) is None


def test_whole_hand_travel_is_not_mistaken_for_index_flexion():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    for i, ratio in enumerate([1.15, 1.01, .91, .76, .66, .64]):
        sample = hand(i / 30, pinch=ratio, x=.42 + .022 * i)
        out = rec.process(sample)
        assert names(out) == ["move"]
        assert out.cursor == pytest.approx(rec._map(sample.landmarks[8].x, sample.landmarks[8].y))


def test_loose_little_finger_tracks_without_turning_an_open_palm_into_motion():
    rec = GestureRecognizer()
    classic = GestureRecognizer(GestureConfig(adaptive_pointer=False))
    for i in range(8):
        sample = hand(i / 30, x=.4 + .02 * i)
        extended = hand(i / 30, "open", x=.4 + .02 * i)
        relaxed = replace(sample, landmarks=sample.landmarks[:17] + extended.landmarks[17:])
        assert names(rec.process(relaxed)) == ["move"]
        assert not classic.process(relaxed).events
    for i, pose in enumerate(("open", "two_finger_scroll", "neutral", "fist")):
        assert not rec.process(hand(.4 + i / 30, pose)).events


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("smoothing", [0.15, 0.35, 1.0])
def test_bending_finger_locks_display_and_desktop_click(fps, smoothing):
    from handbridge.actions import ActionExecutor, RecordingBackend
    from handbridge.profiles import DEFAULT_PROFILES

    recognizer = GestureRecognizer(GestureConfig(smoothing=smoothing))
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    samples = [bending_hand(0, 0.7), bending_hand(1 / fps, 0.5, .015),
               bending_hand(2 / fps, 0.1, .03), bending_hand(3 / fps, 0.1, .04),
               bending_hand(4 / fps, 0.8, .05), bending_hand(5 / fps, 0.8, .06)]
    results = []
    for sample in samples:
        result = recognizer.process(sample)
        results.append(result)
        for event in result.events:
            executor.execute(event, DEFAULT_PROFILES["default"])
    anchor = results[0].cursor
    assert all(result.cursor == anchor for result in results)
    assert all(not result.events for result in results[1:-1])
    assert names(results[-1]) == ["click"]
    assert backend.events == [("move", *anchor), ("move", *anchor), ("click", "left", 1)]


@pytest.mark.parametrize("recent", [True, False])
def test_fast_closure_uses_recent_pointer_or_current_index(recent):
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    first = recognizer.process(bending_hand(0, .8))
    sample = bending_hand(.05 if recent else .2, .1, .04)
    result = recognizer.process(sample)
    expected = first.cursor if recent else recognizer._map(
        sample.landmarks[8].x, sample.landmarks[8].y)
    assert result.cursor == expected


@pytest.mark.parametrize("reason", ["reopen", "timeout", "posture"])
def test_preparation_cancels_without_click_and_resumes_without_jump(reason):
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    anchor = recognizer.process(bending_hand(0, .8)).cursor
    assert recognizer.process(bending_hand(.04, .5, .02)).cursor == anchor
    if reason == "posture":
        cancelled = recognizer.process(hand(.08, "middle_scroll"))
        assert cancelled.posture == "middle_scroll"
        timestamp = .09
    else:
        timestamp = .08 if reason == "reopen" else .30
        cancelled = recognizer.process(bending_hand(timestamp, .8 if reason == "reopen" else .5))
        assert names(cancelled) == ["move"]
        assert cancelled.cursor == anchor
        timestamp += .01
    first = recognizer.process(hand(timestamp, pinch=.8, x=.54))
    if reason == "posture":
        assert first.cursor == anchor
    assert recognizer._prepare_since is None
    assert not any(event.name in {"click", "double_click"} for event in cancelled.events)
    later_sample = hand(timestamp + .2, pinch=.8, x=.54)
    later = recognizer.process(later_sample)
    assert later.cursor == pytest.approx(recognizer._map(
        later_sample.landmarks[8].x, later_sample.landmarks[8].y))


@pytest.mark.parametrize("ratios,times", [
    ([.5, .5, .5], [0, .03, .06]),  # Already close, but not closing.
    ([.8, .7, .65], [0, .03, .06]),  # Closing outside the preparation zone.
    ([.8, .5, .5], [0, .2, .23]),  # Old movement must not trigger a lock.
])
def test_ordinary_motion_does_not_freeze(ratios, times):
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    for timestamp, ratio in zip(times, ratios):
        assert names(recognizer.process(bending_hand(timestamp, ratio))) == ["move"]


def test_drag_starts_at_anchor_then_moves_relatively_and_releases():
    from handbridge.actions import ActionExecutor, RecordingBackend
    from handbridge.profiles import DEFAULT_PROFILES

    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    samples = [bending_hand(0, .8), bending_hand(.03, .5, .01),
               bending_hand(.06, .1, .02), bending_hand(.4, .1, .04),
               bending_hand(.53, .1, .06), bending_hand(.57, .1, .06),
               bending_hand(.61, .1, .06, x=.51), bending_hand(.65, .1, .06, x=.525),
               bending_hand(.69, .1, .07, x=.525), hand(.72, pinch=.8, x=.525),
               hand(.76, pinch=.8, x=.6)]
    results = []
    for sample in samples:
        result = recognizer.process(sample)
        results.append(result)
        for event in result.events:
            executor.execute(event, DEFAULT_PROFILES["default"])
    anchor = results[0].cursor
    start, move, end, resume = results[-4:]
    assert names(start) == ["drag_start", "drag"]
    assert start.events[0].data == {"x": anchor[0], "y": anchor[1]}
    # The palm moved .025, of which .10 palm lengths confirm intent.
    first_drag = (anchor[0] + (.025 - .10 * .16) / .6, anchor[1])
    assert start.cursor == pytest.approx(first_drag)
    # The next .01 displacement is fingertip flexion only.
    assert names(move) == ["drag"] and move.cursor == pytest.approx(first_drag)
    assert names(end) == ["drag_end"] and end.cursor == move.cursor
    assert resume.cursor == end.cursor  # First resumed move is continuous.
    assert backend.events[:3] == [("move", *anchor), ("move", *anchor),
                                  ("mouse_down", "left")]
    assert backend.events[3][1:] == pytest.approx(first_drag)
    assert backend.events[4][1:] == pytest.approx(first_drag)
    assert backend.events[5] == ("mouse_up", "left")
    assert not executor.held_buttons


@pytest.mark.parametrize("smoothing", [.35, 1.0])
def test_release_rebases_pointer_and_blends_back_to_absolute_mapping(smoothing):
    recognizer = GestureRecognizer(GestureConfig(smoothing=smoothing))
    anchor = recognizer.process(bending_hand(0, .8)).cursor
    for timestamp, ratio in [(.03, .5), (.06, .1), (.10, .1), (.13, .8), (.16, .8)]:
        result = recognizer.process(bending_hand(timestamp, ratio, .04))
    assert names(result) == ["click"]
    first = recognizer.process(hand(.20, pinch=.8, x=.55))
    assert first.cursor == pytest.approx(anchor)
    positions = [recognizer.process(hand(.20 + frame / 60, pinch=.8, x=.55)).cursor
                 for frame in range(1, 61)]
    assert all(a[0] <= b[0] + 1e-9 and a[1] <= b[1] + 1e-9
               for a, b in zip([first.cursor] + positions, positions))
    target_sample = hand(2, pinch=.8, x=.55)
    target = recognizer._map(target_sample.landmarks[8].x, target_sample.landmarks[8].y)
    assert positions[-1] == pytest.approx(target, abs=.001)


def extended_again(t, dx, dy=0., gap=.78, **kwargs):
    """Change the index bearing without moving the wrist or MCPs."""
    sample = hand(t, pinch=gap, **kwargs)
    pts = list(sample.landmarks)
    for i, portion in ((6, 3/7), (7, 5/7), (8, 1.), (4, 1.)):
        pts[i] = replace(pts[i], x=pts[i].x + dx * portion, y=pts[i].y + dy * portion)
    return replace(sample, landmarks=tuple(pts))


def close_then_return(rec, action, **kwargs):
    origin = rec.process(hand(0, pinch=.8, **kwargs)).cursor
    if action == "fist":
        for i in range(1, 11):
            out = rec.process(hand(i * .04, "fist", pinch=.08, **kwargs))
            assert not out.events and out.cursor == origin
        return .4, origin
    for i in range(1, 5 if action == "tap" else 18):
        options = kwargs.copy()
        if action == "drag":
            options["x"] = .5 - .012 * min(2, max(0, 16 - i))
        out = rec.process(hand(i * .04, pinch=.12, **options))
    if action == "drag":
        assert out.gesture == "drag"
        origin = out.cursor
    t = (i + 1) * .04
    out = rec.process(extended_again(t, -.025, gap=.47, **kwargs))
    if action == "tap":
        out = rec.process(extended_again(t + .04, -.03, gap=.51, **kwargs))
        t += .04
        assert names(out) == ["click"]
    else:
        assert names(out) == ["drag_end"]
    assert out.cursor == origin
    return t, origin


@pytest.mark.parametrize("action", ["tap", "fist", "drag"])
@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("smoothing", [.35, 1.])
def test_unfolding_finger_cannot_pull_cursor_off_its_anchor(action, fps, smoothing):
    rec = GestureRecognizer(GestureConfig(smoothing=smoothing))
    t, anchor = close_then_return(rec, action)
    # The user's new neutral finger direction is different even after
    # they stop moving. A time-based fade would jump by over 150 pixels.
    for i in range(1, fps * 2):
        amount = min(1., i / (fps * .18))
        result = rec.process(extended_again(t + i/fps, -.035 - .045 * amount,
                                            .015 * amount, .45 + .32 * amount))
        assert names(result) == ["move"]
        assert result.cursor == pytest.approx(anchor)
        assert (result.events[0].data["x"], result.events[0].data["y"]) == pytest.approx(anchor)


@pytest.mark.parametrize("action", ["tap", "fist"])
def test_release_survives_intermediate_poses_and_a_flickering_open_threshold(action):
    rec = GestureRecognizer()
    t, anchor = close_then_return(rec, action)
    for i, gap in enumerate([.39, .36, .34, .39, .37, .39, .57, .62, .70] + [.7] * 18, 1):
        out = rec.process(extended_again(t + .04 * i, -.055, gap=gap))
        assert out.cursor == pytest.approx(anchor)
        assert set(names(out)) <= {"move"}


@pytest.mark.parametrize("action", ["tap", "fist"])
def test_reentry_allows_a_new_hand_stroke_without_a_fixed_wait(action):
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, action)
    rec.process(extended_again(t + .04, -.045))
    moved = rec.process(extended_again(t + .07, -.045, x=.53))
    assert moved.cursor[0] > anchor[0] + .02
    assert moved.cursor[1] == pytest.approx(anchor[1])
    # A cross-screen sweep restores the physical coordinate mapping.
    last = extended_again(t + .11, -.045, x=.80)
    assert rec.process(last).cursor == pytest.approx(rec._map(last.landmarks[8].x, last.landmarks[8].y))


def test_return_to_pointing_then_small_adjustment_is_not_stuck():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, "tap")
    for i in range(1, 14):
        rec.process(extended_again(t + i * .03, -.06))
    moved = rec.process(extended_again(t + .42, -.056))
    assert moved.cursor == pytest.approx((anchor[0] + .004 / .6, anchor[1]))


@pytest.mark.parametrize("action", ["tap", "fist"])
def test_recovery_does_not_leak_a_vertical_offset_into_the_next_horizontal_target(action):
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, action)
    for i in range(1, 12):
        out = rec.process(extended_again(t + i*.04, 0, .045))
        assert out.cursor == pytest.approx(anchor)
    for i in range(1, 17):
        sample = extended_again(t + .44 + i*.03, 0, .045, x=.5 + .014*i)
        out = rec.process(sample)
    assert out.cursor == pytest.approx(rec._map(sample.landmarks[8].x, sample.landmarks[8].y))


@pytest.mark.parametrize("action", ["tap", "fist"])
def test_return_to_pointer_forgets_previous_origin_after_tracking_loss(action):
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, action)
    assert rec.process(extended_again(t + .04, -.06)).cursor == anchor
    assert rec.process(HandSample(t + .08, ())).cursor is None
    sample = hand(t + .12, x=.73)
    assert rec.process(sample).cursor == pytest.approx(rec._map(sample.landmarks[8].x, sample.landmarks[8].y))


@pytest.mark.parametrize("direction", [-1, 1])
def test_reopening_outside_mapping_does_not_make_an_edge_unreachable(direction):
    rec = GestureRecognizer(GestureConfig(smoothing=1, edge_assist=True))
    x = .3 if direction < 0 else .815
    t, anchor = close_then_return(rec, "fist", x=x)
    for i in range(1, 12):
        out = rec.process(extended_again(t + .04*i, .06 * direction, x=x))
        assert out.cursor == pytest.approx(anchor)
    out = rec.process(extended_again(t + .48, .06 * direction, x=x + direction * .055))
    assert out.cursor[0] == (0. if direction < 0 else 1.)


def test_relaxing_other_fingers_when_opening_does_not_release_the_offset():
    rec = GestureRecognizer()
    t, anchor = close_then_return(rec, "fist")
    assert not rec.process(hand(t + .04, "open")).events
    for i in range(2, 23):
        returned = rec.process(extended_again(t + .04*i, .066))
        assert returned.cursor == pytest.approx(anchor)


def test_recovery_tremor_cannot_gradually_drain_the_offset():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, "tap")
    for i in range(1, 121):
        noise = .002 if i % 2 else -.002
        out = rec.process(extended_again(t + i/30, -.06 + noise))
        assert out.cursor == pytest.approx(anchor, abs=.007)


def test_slow_coherent_translation_during_return_is_not_lost():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, "fist")
    for i in range(10):
        sample = extended_again(t + .04 + i/30, -.06, x=.5 + min(.006, i * .001))
        out = rec.process(sample)
    assert out.cursor == pytest.approx((anchor[0] + .006 / .6, anchor[1]))


def test_a_rotating_sweep_can_start_before_the_hand_has_fully_reopened():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    t, anchor = close_then_return(rec, "fist")
    rec.process(extended_again(t + .04, -.015, gap=.56))
    moving = rec.process(extended_again(t + .08, .028, gap=.74, x=.53))
    assert moving.cursor[0] > anchor[0] + .06
    sample = extended_again(t + .12, .085, gap=1.05, x=.66)
    assert rec.process(sample).cursor == pytest.approx(rec._map(sample.landmarks[8].x,
                                                               sample.landmarks[8].y))


def test_repeated_tap_in_the_opening_threshold_band_uses_visible_cursor():
    rec = GestureRecognizer()
    t, anchor = close_then_return(rec, "tap")
    for i, gap in enumerate([.41, .37, .36, .35, .12, .12, .8, .8], 1):
        result = rec.process(extended_again(t + i * .04, -.06, gap=gap))
        assert result.cursor == pytest.approx(anchor)
    assert names(result) == ["double_click"]
    assert result.events[0].data["x"] == pytest.approx(anchor[0])


def test_single_fist_frame_in_a_sweep_does_not_leave_a_permanent_offset():
    rec = GestureRecognizer(GestureConfig(smoothing=1))
    rec.process(hand(0., pinch=.9))
    rec.process(hand(.03, "fist"))
    sample = hand(.06, x=.63, pinch=.9)
    rec.process(sample)
    result = rec.process(replace(sample, timestamp=.3))
    assert result.cursor == pytest.approx(rec._map(sample.landmarks[8].x, sample.landmarks[8].y))


def test_second_bent_tap_reuses_first_anchor_and_emits_only_missing_click():
    recognizer = GestureRecognizer(GestureConfig(smoothing=1))
    anchor = recognizer.process(bending_hand(0, .8)).cursor
    results = [recognizer.process(bending_hand(t, ratio, bend)) for t, ratio, bend in [
        (.03, .5, .01), (.06, .1, .03), (.10, .1, .04), (.13, .8, .05),
        (.16, .8, .05), (.20, .8, .05), (.23, .1, .06), (.27, .1, .07),
        (.30, .8, .04), (.33, .8, .04),
    ]]
    clicks = [event for result in results for event in result.events
              if event.name in {"click", "double_click"}]
    assert [event.name for event in clicks] == ["click", "double_click"]
    assert all((event.data["x"], event.data["y"]) == anchor for event in clicks)
    assert clicks[-1].data["prior"] == 1


@pytest.mark.parametrize("stage", ["prepare", "pinch", "drag"])
@pytest.mark.parametrize("failure", ["reset", "lost", "gap", "backwards"])
def test_lock_state_does_not_survive_reset_or_tracking_failure(stage, failure):
    recognizer = GestureRecognizer()
    recognizer.process(bending_hand(0, .8))
    recognizer.process(bending_hand(.03, .5, .02))
    if stage != "prepare":
        recognizer.process(bending_hand(.06, .1, .04))
    if stage == "drag":
        for sample in drag_motion(.06):
            recognizer.process(sample)
    if failure == "reset":
        recognizer.reset()
        result = recognizer.process(hand(2))
    elif failure == "lost":
        result = recognizer.process(HandSample(.74, ()))
    else:
        result = recognizer.process(hand(2 if failure == "gap" else .01))
    assert names(result).count("drag_end") == int(stage == "drag" and failure != "reset")
    assert recognizer._prepare_cursor is recognizer._pinch_cursor is None
    assert recognizer._resume_anchor is None
    assert not any(event.name in {"click", "double_click"} for event in result.events)


@pytest.mark.parametrize("posture", ["pointer", "fist", "thumbs_up", "neutral"])
def test_unarmed_closed_hand_cannot_click_or_drag(posture):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(50):
        events.extend(recognizer.process(hand(frame / 30, posture, pinch=.1)).events)
    events.extend(recognizer.process(hand(2, pinch=.8)).events)
    assert not any(e.name in {"click", "double_click", "drag_start", "drag"} for e in events)


def test_bent_index_classified_as_fist_can_complete_an_armed_pinch():
    recognizer = GestureRecognizer()
    anchor = recognizer.process(hand(0, pinch=.8)).cursor
    for t in (.03, .06):
        result = recognizer.process(bending_hand(t, .1, .09))
        assert result.posture == "fist"
        assert result.cursor == anchor
    recognizer.process(hand(.09, pinch=.8))
    result = recognizer.process(hand(.12, pinch=.8))
    assert names(result) == ["click"]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("rotation", [0, pi / 2, -pi / 3])
@pytest.mark.parametrize("duration", [.15, .75])
def test_close_tips_in_a_fist_after_pointing_do_not_tap_or_drag(fps, rotation, duration):
    rec = GestureRecognizer()
    rec.process(hand(0, pinch=.8, rotation=rotation))
    # Tips touching at the knuckles. Wrist distance alone exceeds .9 palms.
    sample = hand(0, "fist", pinch=.08, rotation=rotation)
    points = list(sample.landmarks)
    for i in (4, 8):
        p = points[i]
        points[i] = replace(p, x=p.x + .0368 * sin(rotation), y=p.y - .0368 * cos(rotation))
    frames = round(duration * fps)
    for i in range(1, frames + 1):
        result = rec.process(replace(sample, timestamp=i / fps, landmarks=tuple(points)))
        assert result.gesture == "fist"
        assert not result.events
    for i in range(1, 4):
        assert names(rec.process(hand((frames + i) / fps, pinch=.8, rotation=rotation))) == ["move"]


def test_fist_interrupting_a_pinch_cannot_click_on_return_to_pointer():
    rec = GestureRecognizer()
    for t, pose, ratio in [(0, "pointer", .8), (.03, "pointer", .1), (.07, "pointer", .1),
                           (.1, "fist", .1), (.14, "pointer", .8), (.17, "pointer", .8)]:
        assert set(names(rec.process(hand(t, pose, pinch=ratio)))) <= {"move"}


def test_entering_pinched_is_identified_but_does_not_arm_fist_shortcut():
    rec = GestureRecognizer(GestureConfig(advanced_gestures=True))
    for t in (0, .15, .3, .6):
        result = rec.process(bending_hand(t, .1, .09))
        assert result.gesture == "pinch_idle" and not result.events
    for t in (.65, .9):
        assert not rec.process(hand(t, "open")).events


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_pointer_holds_through_tremor_but_tracks_small_deliberate_motion(fps):
    rec = GestureRecognizer()
    rng = Random(843)
    xs = []
    for i in range(12 * fps):
        noise = rng.gauss(0, .004) + .003 * sin(2 * pi * 6 * i / fps)
        xs.append(rec.process(hand(i / fps, x=.5 + .6 * noise)).cursor[0])
    xs = xs[fps:]
    assert mean(abs(a - b) for a, b in zip(xs, xs[1:])) < .0006
    assert pstdev(xs) < .0020
    # Move just 1% of a screen width over half a second, then hold.
    xs = [rec.process(hand(12 + i / fps, x=.5 + .006 * min(1., 2*i/fps))).cursor[0]
          for i in range(fps + 1)]
    target = (.506 - .4 * .16 - .2) / .6
    assert xs[fps // 2] > target - .004
    assert xs[-1] == pytest.approx(target, abs=.0006)


@pytest.mark.parametrize("stage", ["prepare", "pinch", "drag"])
@pytest.mark.parametrize("rest", ["fist", "thumbs_up", "middle_scroll", "open"])
def test_pinch_to_rest_never_scrolls_or_sends_shortcuts(stage, rest):
    from handbridge.actions import ActionExecutor, RecordingBackend
    from handbridge.profiles import DEFAULT_PROFILES

    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    samples = [hand(0, pinch=.8), hand(.03, pinch=.5)]
    if stage != "prepare":
        samples += [hand(.06, pinch=.1)]
    if stage == "drag":
        samples += drag_motion(.06)
    start = samples[-1].timestamp
    # A folded index cancels an uncommitted tap but keeps a real drag alive.
    samples += [hand(start + frame / 30, rest, y=.7 + frame * .003)
                for frame in range(1, 25)]
    all_events = []
    for sample in samples:
        result = recognizer.process(sample)
        all_events.extend(result.events)
        for event in result.events:
            executor.execute(event, DEFAULT_PROFILES["default"])
    if stage == "drag" and rest != "open":
        assert executor.held_buttons == {"left"} and result.gesture == "drag"
        end = recognizer.process(hand(start + .86, pinch=.8))
        assert names(end) == ["drag_end"] and end.cursor == result.cursor
        all_events.extend(end.events)
        executor.execute(end.events[0], DEFAULT_PROFILES["default"])
    assert not any(e.name in {"click", "double_click", "scroll", "fist_open", "open_fist"}
                   or e.name.startswith("swipe_") for e in all_events)
    assert not executor.held_buttons
    assert sum(e.name == "drag_end" for e in all_events) == int(stage == "drag")
    assert not any(e[0] in {"click", "scroll", "key_down"} for e in backend.events)


def test_short_fist_flicker_freezes_then_returns_to_same_pinch():
    recognizer = GestureRecognizer()
    anchor = recognizer.process(hand(0, pinch=.8)).cursor
    recognizer.process(hand(.03, pinch=.1))
    flicker = recognizer.process(hand(.06, "fist"))
    assert not flicker.events and flicker.cursor == anchor
    recovered = recognizer.process(hand(.10, pinch=.1))
    assert recovered.cursor == anchor and not recovered.events
    recognizer.process(hand(.13, pinch=.8))
    assert names(recognizer.process(hand(.16, pinch=.8))) == ["click"]


@pytest.mark.parametrize("hold", [.15, .20])
def test_scroll_requires_new_confirmation_after_every_pose_break(hold):
    recognizer = GestureRecognizer(GestureConfig(scroll_hold=hold))
    recognizer.process(hand(0, pinch=.8))
    for t, y in [(.03, .7), (.23, .7), (.26, .6)]:
        result = recognizer.process(hand(t, "two_finger_scroll", y=y))
    assert names(result) == ["scroll"]
    anchor = result.cursor
    assert not recognizer.process(hand(.28, "neutral")).events
    # Large relocation on re-entry must not become a scroll jump.
    for t, y in [(.30, .9), (.30 + hold - .01, .8), (.30 + hold, .7)]:
        result = recognizer.process(hand(t, "two_finger_scroll", y=y))
        assert not result.events and result.cursor == anchor
    assert names(recognizer.process(hand(.35 + hold, "two_finger_scroll", y=.6))) == ["scroll"]


def test_click_recovery_cannot_accumulate_scroll_entry_time():
    recognizer = GestureRecognizer()
    for t, ratio in [(0, .8), (.03, .1), (.06, .1), (.09, .8), (.12, .8)]:
        recognizer.process(hand(t, pinch=ratio))
    for t in (.15, .25, .28, .40):
        result = recognizer.process(hand(t, "two_finger_scroll", y=.9 - t))
        assert not result.events
    # Confirmation is measured from .28, after the recovery period ends.
    assert not recognizer.process(hand(.48, "two_finger_scroll", y=.42)).events
    assert names(recognizer.process(hand(.55, "two_finger_scroll", y=.30))) == ["scroll"]


@pytest.mark.parametrize("posture", ["fist", "open", "thumbs_up", "middle_scroll"])
def test_rest_poses_never_emit_default_actions(posture):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(60):
        events.extend(recognizer.process(hand(frame / 30, posture,
                                              x=.3 + frame * .005, y=.8 - frame * .004)).events)
    assert not events


@pytest.mark.parametrize("finger", [4, 8, 12])
def test_scroll_uses_palm_motion_instead_of_fingertip_jitter(finger):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(60):
        sample = hand(frame / 30, "two_finger_scroll")
        points = list(sample.landmarks)
        points[finger] = replace(points[finger], y=points[finger].y + .002 * sin(frame))
        events.extend(recognizer.process(replace(sample, landmarks=tuple(points))).events)
    assert not events


def test_cancelled_pinch_must_rearm_before_another_click():
    recognizer = GestureRecognizer()
    for t, posture, ratio in [(0, "pointer", .8), (.03, "pointer", .1),
                               (.06, "fist", None), (.20, "fist", None),
                               (.23, "pointer", .1), (.26, "pointer", .1),
                               (.29, "pointer", .8)]:
        result = recognizer.process(hand(t, posture, pinch=ratio))
        assert "click" not in names(result) and "drag_start" not in names(result)
    for t, ratio in [(.32, .1), (.35, .1), (.38, .8)]:
        recognizer.process(hand(t, pinch=ratio))
    assert names(recognizer.process(hand(.41, pinch=.8))) == ["click"]


@pytest.mark.parametrize("ratio", [.1, .3])
def test_two_fingers_with_thumb_touching_index_cannot_scroll(ratio):
    recognizer = GestureRecognizer()
    events = []
    for frame in range(60):
        events.extend(recognizer.process(hand(frame / 30, "two_finger_scroll", pinch=ratio,
                                              y=.9 - frame * .004)).events)
    assert not events


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_open_palm_reports_readiness_and_shorter_deliberate_swipe(fps):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    assert recognizer.process(hand(0, "open")).gesture == "swipe_prepare"
    ready = recognizer.process(hand(.15, "open"))
    assert ready.gesture == "swipe_ready" and ready.progress == 1
    events = []
    for frame in range(1, round(.65 * fps) + 1):
        t = .15 + frame / fps
        travel = min(.115, max(0, t - .25) * .46)
        result = recognizer.process(hand(t, "open", x=.5 + travel))
        events.extend(result.events)
    assert [e.name for e in events] == ["swipe_right"]


def test_open_palm_can_have_one_slightly_bent_finger():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for frame in range(22):
        t = frame / 30
        sample = hand(t, "open", x=.5 + min(.115, max(0, t - .2) * .46))
        points = list(sample.landmarks)
        # PIP angle ~149 degrees: not fully extended, but clearly not curled.
        points[15] = replace(points[15], x=points[15].x + .18 * .16)
        points[16] = replace(points[16], x=points[16].x + .36 * .16)
        result = recognizer.process(replace(sample, landmarks=tuple(points)))
        assert result.posture == "open"
        events.extend(result.events)
    assert [e.name for e in events] == ["swipe_right"]


def test_swipe_survives_short_neutral_gap_without_emitting_during_uncertainty():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    recognizer.process(hand(0, "open"))
    recognizer.process(hand(.1, "open", x=.53))
    for t in (.13, .17):
        result = recognizer.process(hand(t, "neutral", x=.9))
        assert result.gesture == "swipe_uncertain" and not result.events
    result = recognizer.process(hand(.22, "open", x=.61))
    assert names(result) == ["swipe_right"]
    # Holding the label is feedback only; it must not send another key press.
    result = recognizer.process(hand(.25, "open", x=.61))
    assert result.gesture == "swipe_right" and not result.events


@pytest.mark.parametrize("posture", ["neutral", "fist", "pointer", "two_finger_scroll"])
def test_swipe_cannot_bridge_long_or_explicit_pose_change(posture):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    recognizer.process(hand(0, "open"))
    recognizer.process(hand(.10, "open", x=.53))
    recognizer.process(hand(.20, posture, x=.9))
    result = recognizer.process(hand(.25, "open", x=.65))
    assert result.gesture == "swipe_prepare"
    assert not any(e.name.startswith("swipe_") for e in result.events)


def test_swipe_tracks_palm_when_wrist_does_not_translate():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for frame in range(25):
        t = frame / 30
        sample = hand(t, "open")
        offset = min(.145, max(0, t - .2) * .6)
        points = (sample.landmarks[0],) + tuple(
            replace(p, x=p.x + offset) for p in sample.landmarks[1:])
        events.extend(recognizer.process(replace(sample, landmarks=points)).events)
    assert [e.name for e in events] == ["swipe_right"]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("source,target,event", [("fist", "open", "fist_open"),
                                                 ("open", "fist", "open_fist")])
@pytest.mark.parametrize("bridge", ["neutral", "pointer", "two_finger_scroll"])
def test_open_close_flows_survive_progressive_fingers_and_thumb_changes(fps, source, target,
                                                                      event, bridge):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for frame in range(round(fps * .95) + 1):
        t = frame / fps
        posture = source if t < .3 else (bridge if t < .45 else target)
        if posture == "fist" and frame % 2:
            posture = "thumbs_up"  # Physical thumb extension, not a separate gesture.
        result = recognizer.process(hand(t, posture))
        if posture == "thumbs_up":
            assert result.posture == "fist"
        events.extend(result.events)
    assert [e.name for e in events] == [event]


def test_cooldown_does_not_consume_a_held_reverse_transition():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    timeline = [(0, "fist"), (.13, "fist"), (.16, "open"), (.29, "open"),
                (.32, "fist"), (.45, "fist"), (.60, "fist"), (.70, "fist"),
                (.80, "fist")]
    for t, posture in timeline:
        events.extend(recognizer.process(hand(t, posture)).events)
    assert [e.name for e in events] == ["fist_open", "open_fist"]
    assert events[-1].timestamp == .70


@pytest.mark.parametrize("target", ["fist", "open"])
def test_transition_requires_a_confirmed_source_and_target(target):
    source = "open" if target == "fist" else "fist"
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for t, posture in [(0, source), (.04, target), (.20, target), (.35, target)]:
        events.extend(recognizer.process(hand(t, posture)).events)
    assert not any(e.name in {"fist_open", "open_fist"} for e in events)


@pytest.mark.parametrize("mode", ["pointer", "two_finger_scroll"])
def test_deliberate_core_mode_clears_open_close_source(mode):
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    events = []
    for t, posture in [(0, "fist"), (.13, "fist"), (.2, mode), (.3, mode),
                        (.41, mode), (.5, "open"), (.65, "open")]:
        events.extend(recognizer.process(hand(t, posture)).events)
    assert not any(e.name in {"fist_open", "open_fist"} for e in events)


def test_endpoint_confirmation_tolerates_only_short_neutral_flicker():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    for t, pose in [(0, "fist"), (.13, "fist"), (.2, "open"),
                     (.26, "open"), (.28, "neutral")]:
        recognizer.process(hand(t, pose))
    assert names(recognizer.process(hand(.33, "open"))) == ["fist_open"]


def test_long_neutral_gap_restarts_target_confirmation():
    recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
    for t, pose in [(0, "fist"), (.13, "fist"), (.2, "open"), (.25, "neutral")]:
        recognizer.process(hand(t, pose))
    assert not recognizer.process(hand(.35, "open")).events
    assert names(recognizer.process(hand(.48, "open"))) == ["fist_open"]
