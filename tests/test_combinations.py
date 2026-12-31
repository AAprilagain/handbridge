"""Two physical hands, synthetic trajectories and an in-memory input backend."""

from dataclasses import replace

import pytest
from test_recognition import hand

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.models import HandFrame, HandSample
from handbridge.profiles import COMBO_LABELS, DEFAULT_PROFILES, export_profiles, import_profiles
from handbridge.recognition import GestureConfig
from handbridge.recording import LandmarkRecorder, read_frames
from handbridge.runtime import _HandGestures
from handbridge.settings import AppSettings


def pair(t, left="open", right="open", *, x=.32, y=.68, primary="Right"):
    a = replace(hand(t, left, x=x), handedness="Left")
    b = hand(t, right, x=y)
    return HandFrame(a, (b,)) if primary == "Left" else HandFrame(b, (a,))


def trajectory(name, fps=30, primary="Right"):
    for i in range(fps * 2):
        t = i / fps
        if name in ("combo_left_open", "combo_right_open"):
            poses = ("open", "fist") if name == "combo_left_open" else ("fist", "open")
            yield pair(t, *poses, primary=primary)
        elif name in ("combo_open", "combo_close"):
            source, target = ("fist", "open") if name == "combo_open" else ("open", "fist")
            # One hand always reaches the target a little before the other.
            yield pair(t, source if t < .4 else target, source if t < .53 else target,
                       primary=primary)
        else:
            offset = min(.12, max(0, t - .3) * .4)
            if name == "combo_together":
                offset = -offset
            yield pair(t, x=.32 - offset, y=.68 + offset, primary=primary)


def events(frames, **options):
    recognizer = _HandGestures(GestureConfig(**options))
    return [event for frame in frames for event in recognizer.process(frame)[0].events]


@pytest.mark.parametrize("name", COMBO_LABELS)
@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("primary", ["Left", "Right"])
def test_all_combinations_fire_once_without_single_hand_shortcuts(name, fps, primary):
    result = events(trajectory(name, fps, primary), advanced_gestures=True)
    assert [e.name for e in result] == [name]
    assert result[0].timestamp < .85


def test_incomplete_or_lost_initial_pose_cannot_arm_sequence():
    frames = [pair(0, "fist", "fist"), pair(.1, "fist", "fist"), pair(.15), pair(.35)]
    assert not events(frames)
    for interruption in (HandFrame(HandSample(.3, ())), HandFrame(hand(.3, "open"))):
        assert not events([pair(0), pair(.2), interruption,
                           pair(.36, "fist", "fist"), pair(.56, "fist", "fist")])
    assert not events([pair(0), pair(.2), pair(.6, "fist", "fist"), pair(.8, "fist", "fist")])


@pytest.mark.parametrize("frames, expected", [(6, ["combo_close"]), (14, [])])
def test_sequence_handles_neutral_intermediate_shape_but_expires(frames, expected):
    samples = [pair(0), pair(.2)]
    samples.extend(pair(.2 + i * .1, "neutral", "neutral") for i in range(1, frames + 1))
    samples.extend(pair(.2 + i * .1, "fist", "fist") for i in range(frames + 1, frames + 6))
    assert [event.name for event in events(samples)] == expected


def test_drag_release_and_ordinary_pointer_never_disappear_into_a_combo():
    frames = [HandFrame(hand(i / 30, pinch=.8 if i == 0 else .1, x=.5 + max(0, i - 16) * .01),
                        (replace(hand(i / 30, "open"), handedness="Left"),))
              for i in range(21)]
    frames += [pair(.7, "open", "open"), pair(.73), HandFrame(HandSample(.76, ()))]
    actions = [event.name for event in events(frames)]
    assert actions[0] == "move" and actions[-1] == "drag_end"
    assert actions.count("drag_start") == actions.count("drag_end") == 1
    assert not set(actions).intersection(COMBO_LABELS)


def test_static_pose_requires_fresh_hold_after_switching_app_or_removing_hand():
    rec = _HandGestures(GestureConfig())
    for t, profile in [(0., "default"), (.15, "default"), (.21, "browser"), (.35, "browser")]:
        result, _ = rec.process(pair(t, "open", "fist"), profile)
        assert not result.events
    result, _ = rec.process(pair(.42, "open", "fist"), "browser")
    assert [e.name for e in result.events] == ["combo_left_open"]
    rec.process(HandFrame(HandSample(.50, ())), "browser")
    assert not rec.process(pair(.6, "open", "fist"), "browser")[0].events
    assert rec.process(pair(.8, "open", "fist"), "browser")[0].events


def test_zoom_rejects_jitter_translation_and_one_stationary_hand():
    for dx, dy in [(.02, -.02), (.20, .20), (-.2, 0.), (0., .18), (.05, .22)]:
        frames = [pair(i / 30, x=.32 + dx * i / 30, y=.68 + dy * i / 30)
                  for i in range(31)]
        assert not events(frames, advanced_gestures=True)


def test_zoom_can_reverse_while_both_palms_are_held_and_screen_sides_invert():
    frames = []
    for i in range(46):
        offset = .1 * min(1, i / 10, max(0, (35 - i) / 10))
        frames.append(pair(i / 30, x=.68 + offset, y=.32 - offset))
    assert [e.name for e in events(frames)] == ["combo_spread", "combo_together"]


def test_disabled_combos_restore_normal_single_hand_extensions():
    result = events(trajectory("combo_open"), combo_enabled=False, advanced_gestures=True)
    assert [e.name for e in result] == ["fist_open"]
    assert not events(trajectory("combo_left_open"), combo_enabled=False)
    assert not events(trajectory("combo_spread"), combo_distance=.32)


def test_zoom_mapping_and_recordings_round_trip_without_replaying_stored_actions(tmp_path):
    mapping = AppSettings().profiles
    assert all(profile[name] == "do_nothing" for profile in DEFAULT_PROFILES.values()
               for name in COMBO_LABELS)
    mapping["browser"].update(combo_spread="zoom_in", combo_together="zoom_out",
                              combo_left_open="hotkey:ctrl+shift+s")
    export_profiles(mapping, tmp_path / "mapping.json")
    profile = import_profiles(tmp_path / "mapping.json")["browser"]
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    for name, key in (("combo_spread", "="), ("combo_together", "-")):
        path = tmp_path / f"{name}.jsonl"
        recorder = LandmarkRecorder(path)
        rec = _HandGestures(GestureConfig())
        for frame in trajectory(name):
            recorder.write(frame.primary, rec.process(frame)[0], frame.others)
        recorder.close()
        recognized = events(read_frames(path))
        assert [e.name for e in recognized] == [name]
        executor.execute(recognized[0], profile, "browser")
        assert backend.events[-4:] == [("key_down", "ctrl"), ("key_down", key),
                                       ("key_up", key), ("key_up", "ctrl")]
        assert not executor.held_keys


@pytest.mark.parametrize("change", [{"combo_enabled": 1}, {"combo_hold": .02},
                                    {"combo_distance": .95}])
def test_invalid_combination_settings_rejected(change):
    with pytest.raises(ValueError):
        AppSettings(**change).validate()
