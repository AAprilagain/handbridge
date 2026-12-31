"""Synthetic two-hand poses through the live coordinator, without a camera."""

from dataclasses import replace
from math import pi

import pytest
from test_combinations import heart, pair, seal
from test_custom_combos import engine, rule
from test_recognition import hand

from handbridge.combinations import EGG_LABELS, EGG_PAIRS, detect_effect
from handbridge.models import HandFrame
from handbridge.profiles import GESTURE_LABELS
from handbridge.recognition import GestureConfig
from handbridge.runtime import _HandGestures

POSES = ("egg_victory", "egg_rock", "egg_touch", "egg_pinky")


def pose(t, name, mirror=False, primary="Right", scale=.13):
    if name == "combo_heart":
        return heart(t, primary, mirror, scale)

    def sample(side):
        sign = -1 if (side == "Left") != mirror else 1
        if name == "egg_touch":
            base = hand(t, "pointer", x=.5+2.02*sign*scale, y=.5, scale=scale,
                        rotation=-sign*pi/2)
            # Aim the index tips at the same height.
            return replace(base, handedness=side,
                           landmarks=tuple(replace(p, y=p.y-sign*.4*scale) for p in base.landmarks))
        base = hand(t, "fist", x=.5+1.44*sign*scale, y=.5+scale, scale=scale)
        spread = hand(t, "open", x=.5+1.44*sign*scale, y=.5+scale, scale=scale)
        fingers = {"egg_victory": (5, 9), "egg_rock": (5, 17), "egg_pinky": (17,)}
        points = list(base.landmarks)
        for joint in fingers[name]:
            for offset in range(1, 4):
                i = joint + offset
                shift = 0
                if name == "egg_victory":
                    shift = (-1 if joint == 5 else 1)*offset*.09*scale
                points[i] = replace(spread.landmarks[i], x=spread.landmarks[i].x+shift)
        if sign < 0:
            points = [replace(p, x=2*points[0].x-p.x) for p in points]
        return replace(base, handedness=side, landmarks=tuple(points))

    return HandFrame(sample(primary), (sample("Left" if primary == "Right" else "Right"),))


def run(rec, name, start=0, count=24, fps=30, profile="default", **options):
    return [event.name for i in range(count)
            for event in rec.process(pose(start+i/fps, name, **options), profile)[0].events]


@pytest.mark.parametrize("name", POSES)
@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("fps,primary,scale", [(15, "Left", .075), (30, "Right", .13),
                                               (60, "Left", .19)])
def test_held_poses_fire_once_and_are_not_bindable(name, mirror, fps, primary, scale):
    rec = _HandGestures(GestureConfig(advanced_gestures=True))
    assert run(rec, name, count=fps*2, fps=fps, mirror=mirror, primary=primary, scale=scale) == [name]
    assert name not in GESTURE_LABELS
    frame = pose(0., name, mirror, primary, scale)
    effect, (x, y) = detect_effect(frame)
    assert effect == name and x == pytest.approx(.5) and .35 < y < .65
    assert detect_effect(HandFrame(frame.primary)) == ("", None)
    assert detect_effect(HandFrame(frame.primary, (frame.primary,))) == ("", None)


@pytest.mark.parametrize("name", POSES)
@pytest.mark.parametrize("aspect", [4/3, 16/9])
def test_normalized_camera_coordinates_keep_poses_distinct(name, aspect):
    def project(sample):
        return replace(sample, landmarks=tuple(replace(p, x=.5+(p.x-.5)/aspect)
                                               for p in sample.landmarks))

    rec = _HandGestures(GestureConfig())
    fired = []
    for i in range(18):
        frame = pose(i/30, name)
        hands = HandFrame(project(frame.primary), (project(frame.others[0]),))
        fired.extend(event.name for event in rec.process(hands)[0].events)
    assert fired == [name]


@pytest.mark.parametrize("steps,variant", EGG_PAIRS.items())
def test_sequences_only_replace_second_effect(steps, variant):
    rec = _HandGestures(GestureConfig())
    assert run(rec, steps[0]) == [steps[0]]
    assert run(rec, steps[1], .8, count=80) == [variant]
    assert rec.process(pose(3.5, steps[1]))[0].gesture == variant


@pytest.mark.parametrize("reason", ["timeout", "tracking", "profile", "gap", "other", "rewind"])
def test_sequences_cancel_on_interruption(reason):
    rec = _HandGestures(GestureConfig())
    assert run(rec, "egg_victory") == ["egg_victory"]
    start = .8
    if reason == "timeout":
        run(rec, "egg_victory", .8, count=90)
        start = 3.8
    if reason == "tracking":
        rec.process(HandFrame(hand(.8, "fist")))
        start = .84
    if reason == "other":
        assert run(rec, "egg_pinky", .8) == ["egg_pinky"]
        start = 1.6
    if reason == "gap":
        start = 1.17
    if reason == "rewind":
        start = .0
    profile = "browser" if reason == "profile" else "default"
    assert run(rec, "egg_rock", start, profile=profile) == ["egg_rock"]


@pytest.mark.parametrize("name", POSES)
def test_short_poses_and_disabled_surprises_are_silent(name):
    assert not run(_HandGestures(GestureConfig()), name, count=5)
    for options in ({"combo_enabled": False}, {"show_seal_effects": False}):
        captured = run(_HandGestures(GestureConfig(**options)), name)
        assert not set(captured).intersection(EGG_LABELS)


def test_scroll_pointer_and_custom_rules_take_their_expected_paths():
    for kind in ("pointer", "two_finger_scroll", "open", "fist"):
        assert detect_effect(pair(0, kind, kind)) == ("", None)
    for name, posture in (("egg_victory", "two_finger_scroll"), ("egg_touch", "pointer")):
        assert run(engine(rule((posture, posture))), name) == ["custom_combo"]
    rec = _HandGestures(GestureConfig(show_seal_effects=False))
    assert [e.name for i in range(20) for e in rec.process(
        seal(i/30, "combo_tiger"))[0].events] == ["combo_tiger"]
