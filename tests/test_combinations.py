"""Two physical hands, synthetic trajectories and an in-memory input backend."""

from dataclasses import replace
from math import cos, pi, sin

import pytest
from test_recognition import hand

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.combinations import detect_effect, heart_center
from handbridge.models import HandFrame, HandSample
from handbridge.profiles import (
    COMBO_LABELS,
    DEFAULT_PROFILES,
    SEAL_LABELS,
    export_profiles,
    import_profiles,
)
from handbridge.recognition import GestureConfig
from handbridge.recording import LandmarkRecorder, read_frames
from handbridge.runtime import _HandGestures
from handbridge.seals import QUICK, TECHNIQUES
from handbridge.settings import AppSettings


def pair(t, left="open", right="open", *, x=.32, y=.68, primary="Right"):
    a = replace(hand(t, left, x=x), handedness="Left")
    b = hand(t, right, x=y)
    return HandFrame(a, (b,)) if primary == "Left" else HandFrame(b, (a,))


def heart(t, primary="Right", mirror=True, scale=.16):
    def make(side):
        sign = -1 if (side == "Left") == mirror else 1
        sample = hand(t, "fist", x=.5, y=.5 + .9*scale, scale=scale)
        points = [replace(p, x=.5 + sign*(1.3*scale + p.x - .5)) for p in sample.landmarks]
        for i, x, y in [(1, 1.1, .44), (2, .82, .39), (3, .43, .5), (4, .06, .55),
                        (5, .93, -.33), (6, .62, -.86), (7, .24, -.84), (8, .045, -.56)]:
            points[i] = replace(points[i], x=.5 + sign*x*scale, y=.5 + y*scale)
        return replace(sample, landmarks=tuple(points), handedness=side)

    return HandFrame(make(primary), (make("Right" if primary == "Left" else "Left"),))


def seal(t, name, primary="Right", mirror=True, scale=.13, gap=0.):
    """Pose whole toy hands around the index knuckle, independent of production code."""
    # Extended fingers (index=1), middle knuckle, rotation in the hand's own frame.
    poses = {
        "combo_rat": (((1, 2), .46, .2, 0.), ((), .4, -.22, 0.)),
        "combo_ox": (((1, 4), .4, .1, 0.), ((1, 2, 3, 4), .3, -.36, -pi/2)),
        "combo_hare": (((1,), .50, .3, 0.), ((4,), .54, -.26, -pi/2)),
        "combo_dragon": (((4,), .45, 0., pi), ((4,), .45, 0., pi)),
        "combo_snake": (((1, 2, 3, 4), .60, .24, -.54), ((1, 2, 3, 4), .60, .24, -.54)),
        "combo_ram": (((1, 2), .45, -.2, 0.), ((1, 2), .45, .52, 0.)),
        "combo_monkey": (((1, 2, 3, 4), .17, .38, -pi/2), ((1, 2, 3, 4), .17, -.38, -pi/2)),
        "combo_bird": (((2, 4), .52, .1, 0.), ((2, 4), .52, .1, 0.)),
        "combo_dog": (((1, 2, 3, 4), .42, -.35, -pi/2), ((), .28, .28, 0.)),
        "combo_boar": (((), .48, .18, pi), ((), .48, .18, pi)),
    }

    def make(side):
        sign = -1 if side == "Left" else 1
        if name in poses:
            fingers, x, y, angle = poses[name][int(side == "Right")]
            kind = "fist"
        elif name == "combo_horse":
            kind, x, y, angle = "pointer", .75, .34, -pi/4
        elif name == "combo_tiger":
            kind, x, y, angle = "two_finger_scroll", .2, .43, 0
        elif side == "Left":
            kind, x, y, angle = "two_finger_scroll", 0, .60, 0
        else:
            kind, x, y, angle = "two_finger_scroll", .68, 0, -pi/2
        sample = hand(t, kind, x=0., y=0., scale=1.)
        knuckle = sample.landmarks[9 if name in poses else 5]
        skeleton = list(sample.landmarks)
        if name in poses:
            extended = hand(t, "open", x=0., y=0., scale=1.)
            for digit in fingers:
                skeleton[4*digit+1:4*digit+5] = extended.landmarks[4*digit+1:4*digit+5]
            if name == "combo_hare" and side == "Right":
                for j in range(17, 21):
                    skeleton[j] = replace(skeleton[j], x=.45)
        points = []
        for p in skeleton:
            dx, dy = p.x-knuckle.x, p.y-knuckle.y
            u = sign * (x+gap+dx*cos(angle)-dy*sin(angle))
            v = y+dx*sin(angle)+dy*cos(angle)
            points.append(replace(p, x=.5+scale*(u if mirror else -u), y=.5+scale*v))
        return replace(sample, landmarks=tuple(points), handedness=side)
    return HandFrame(make(primary), (make("Left" if primary == "Right" else "Right"),))


def trajectory(name, fps=30, primary="Right"):
    for i in range(fps * 2):
        t = i / fps
        if name in SEAL_LABELS:
            yield seal(t, name, primary)
        elif name == "combo_heart":
            yield heart(t, primary)
        elif name in ("combo_left_open", "combo_right_open"):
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


@pytest.mark.parametrize("scale", [.07, .16, .23])
@pytest.mark.parametrize("mirror", [True, False])
def test_heart_uses_palm_scale_and_image_center_without_swapping_labels(scale, mirror):
    rec = _HandGestures(GestureConfig())
    for t in [0., .1, .2, .3]:
        result, metrics = rec.process(heart(t, mirror=mirror, scale=scale))
        assert metrics["hand_gestures"] == {"Left": "heart", "Right": "heart"}
        if t == .2:
            assert result.events[0].data["center"] == pytest.approx((.5, .5-.005*scale))
        else:
            assert not result.events


def test_heart_needs_two_distinct_hands_and_both_pairs_of_fingertips():
    hands = heart(0)
    assert heart_center(HandFrame(hands.primary)) is None
    assert heart_center(HandFrame(hands.primary, (hands.primary,))) is None
    assert heart_center(pair(0)) is None
    for idx in (4, 8):
        points = list(hands.primary.landmarks)
        points[idx] = replace(points[idx], x=.77)
        assert heart_center(replace(hands, primary=replace(hands.primary, landmarks=points))) is None
    assert not events([heart(0), heart(.12), pair(.19)])
    assert not any(e.name == "combo_heart" for e in events(trajectory("combo_heart"), combo_enabled=False))


@pytest.mark.parametrize("name", SEAL_LABELS)
@pytest.mark.parametrize("scale", [.065, .135, .18])
@pytest.mark.parametrize("mirror", [False, True])
def test_seal_effect_is_anchored_and_requires_a_valid_pair(name, scale, mirror):
    hands = seal(0., name, scale=scale, mirror=mirror)
    effect, center = detect_effect(hands)
    assert effect == name
    assert all(.35 < n < .65 for n in center)
    assert detect_effect(HandFrame(hands.primary)) == ("", None)
    assert detect_effect(HandFrame(hands.primary, (hands.primary,))) == ("", None)
    assert detect_effect(seal(0., name, scale=scale, mirror=mirror, gap=1.2)) == ("", None)


@pytest.mark.parametrize("name", SEAL_LABELS)
def test_seal_requires_a_hold_and_release_even_across_tracking_loss(name):
    rec = _HandGestures(GestureConfig())
    emitted = []
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    for i in range(60):
        hands = seal(i/30, name)
        if i == 14:
            hands = HandFrame(hands.primary)
        if 25 <= i < 36:
            hands = HandFrame(HandSample(i/30, ()))
        result, metrics = rec.process(hands)
        if i == 3:
            assert result.effect == name and result.gesture == "combo_prepare"
            assert result.progress == pytest.approx(.5) and not result.events
            assert set(metrics["hand_gestures"].values()) == {name.removeprefix("combo_")}
        for event in result.events:
            emitted.append(event.name)
            assert "center" in event.data
            executor.execute(event, DEFAULT_PROFILES["default"])
    assert emitted == [name, name] and not backend.events
    assert not any(e.name == name for e in events(trajectory(name), combo_enabled=False))


@pytest.mark.parametrize("name", ["combo_tiger", "combo_cross"])
def test_approach_from_scroll_yields_to_complete_seal_after_a_fresh_hold(name):
    rec = _HandGestures(GestureConfig())
    for i in range(10):
        result, _ = rec.process(HandFrame(hand(i/30, "two_finger_scroll")))
    assert result.gesture == "scroll"
    fired = [e for i in range(10, 30) for e in rec.process(seal(i/30, name))[0].events]
    assert [event.name for event in fired] == [name]
    assert fired[0].timestamp >= 10/30 + .2


def test_seal_respects_matching_custom_rule():
    from test_custom_combos import engine, rule

    rec = engine(rule(("pointer", "pointer")))
    captured = [e for frame in trajectory("combo_horse") for e in rec.process(frame)[0].events]
    assert [e.name for e in captured] == ["custom_combo"]


@pytest.mark.parametrize("title, sequence", TECHNIQUES.items())
def test_techniques_emit_only_the_final_cast_and_do_not_inject_extra_keys(title, sequence):
    stream = [seal((i*20+j)/30, name) for i, name in enumerate(sequence) for j in range(20)]
    captured = events(stream)
    assert tuple(e.name for e in captured) == sequence
    assert [e.data["technique"] for e in captured] == ["charge"]*(len(sequence)-1) + [title]


def test_chain_drops_wrong_order_and_stale_or_cross_profile_prefixes():
    from handbridge.seals import SealChain

    chain = SealChain()
    assert len(SEAL_LABELS) == 13
    for pose in ("combo_horse", "combo_cross", "combo_rat"):
        assert chain.advance(pose, 0.) == QUICK[pose]
    for i, name in enumerate(TECHNIQUES["火遁 · 龙火之术"][:-1]):
        assert chain.advance(name, i) == "charge"
    assert chain.advance("combo_tiger", 6.) == QUICK["combo_tiger"]
    for i, name in enumerate(("combo_snake", "combo_hare", "combo_dragon", "combo_tiger")):
        assert chain.advance(name, i) != "火遁 · 龙火之术"
    rec = _HandGestures(GestureConfig())
    captured = []
    for i, name in enumerate(TECHNIQUES["火遁 · 龙火之术"]):
        for j in range(18):
            frame = seal((18*i+j)/30, name)
            captured.extend(rec.process(frame, "default" if i < 3 else "browser")[0].events)
    assert captured[-1].data["technique"] == QUICK["combo_tiger"]


def test_heart_requires_release_and_default_mapping_sends_no_input():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    samples = [heart(i/30) for i in range(60)]
    samples[11] = HandFrame(samples[11].primary)
    samples[25:35] = [HandFrame(HandSample(i/30, ())) for i in range(25, 35)]
    captured = events(samples)
    assert [e.name for e in captured] == ["combo_heart", "combo_heart"]
    for e in captured:
        executor.execute(e, DEFAULT_PROFILES["default"])
    assert not backend.events


def test_custom_paired_pose_keeps_priority_over_builtin_heart():
    from test_custom_combos import engine, rule

    rec = engine(rule(("fist", "fist")))
    captured = [e for sample in trajectory("combo_heart") for e in rec.process(sample)[0].events]
    assert [e.name for e in captured] == ["custom_combo"]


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


def test_static_pose_survives_one_missed_hand_and_profile_switch_without_repeating():
    rec = _HandGestures(GestureConfig())
    captured = []
    for i in range(48):
        t = i/30
        hands = pair(t, "open", "fist")
        if i == 14:
            hands = HandFrame(hands.primary)
        result, _ = rec.process(hands, "default" if i < 26 else "browser")
        captured.extend(result.events)
    assert [e.name for e in captured] == ["combo_left_open"]


def test_ambiguous_replay_frame_only_releases_held_drag():
    rec = _HandGestures(GestureConfig())
    for i in range(20):
        # Arm with the index, hold, then translate the palm to begin a drag.
        sample = hand(i/30, pinch=.1 if i else .8, x=.5 + max(0, i - 16) * .01)
        result, _ = rec.process(HandFrame(sample))
    assert result.gesture == "drag"
    for i in (20, 21):
        sample = hand(i/30)
        result, metrics = rec.process(HandFrame(sample, (sample,)))
        assert [e.name for e in result.events] == (["drag_end"] if i == 20 else [])
        assert metrics["handedness"] == "Unknown"
        assert metrics["hand_gestures"] == {}


@pytest.mark.parametrize("ending", ["lost", "handover", "ambiguous", "invalid_pose", "release"])
def test_only_deliberate_release_runs_drop_shortcut(ending):
    rec = _HandGestures(GestureConfig())
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = dict(DEFAULT_PROFILES["default"], drag_end="hotkey:ctrl+s")
    for i in range(20):
        # Arm with the index, hold, then translate the palm to begin a drag.
        sample = hand(i/30, pinch=.1 if i else .8, x=.5 + max(0, i - 16) * .01)
        result, _ = rec.process(HandFrame(sample))
        for event in result.events:
            executor.execute(event, profile)
    assert executor.held_buttons == {"left"}
    t = .7
    right = hand(t, pinch=.8)
    end = {
        "lost": HandFrame(HandSample(t, ())),
        "handover": HandFrame(replace(right, handedness="Left")),
        "ambiguous": HandFrame(right, (right,)),
        "invalid_pose": HandFrame(hand(t, "open")),
        "release": HandFrame(right),
    }[ending]
    for event in rec.process(end)[0].events:
        executor.execute(event, profile)
    assert not executor.held_buttons and not executor.held_keys
    assert backend.events.count(("mouse_up", "left")) == 1
    assert backend.events.count(("key_down", "s")) == int(ending == "release")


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
