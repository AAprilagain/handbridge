"""Run custom rules through the same hand geometry and dispatch as a live session."""

from copy import deepcopy
from dataclasses import replace
from itertools import product

import pytest
from test_recognition import hand

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.models import GestureEvent, HandFrame, HandSample
from handbridge.profiles import (
    POSE_LABELS,
    copy_profile,
    export_profiles,
    import_profiles,
    validate_custom_combos,
)
from handbridge.recognition import GestureConfig
from handbridge.runtime import _HandGestures
from handbridge.settings import AppSettings, SettingsStore

A = ("fist", "pointer")
B = ("open", "open")
C = ("two_finger_scroll", "pinch")


def rule(*poses, name="保存", hold=.2, **changes):
    return dict({"name": name, "enabled": True, "hotkey": "ctrl+s",
                 "steps": [{"left": a, "right": b, "hold": hold} for a, b in poses],
                 "timeout": .75, "cooldown": .4}, **changes)


def frame(t, pair, primary="Right"):
    def sample(pose, x):
        return hand(t, "pointer", pinch=.10, x=x) if pose == "pinch" else hand(t, pose, x=x)

    left = replace(sample(pair[0], .7), handedness="Left")
    right = sample(pair[1], .3)
    return HandFrame(left, (right,)) if primary == "Left" else HandFrame(right, (left,))


def engine(*rules, enabled=True):
    return _HandGestures(GestureConfig(combo_enabled=enabled, advanced_gestures=True),
                         {"default": {"custom_combos": validate_custom_combos(list(rules))}})


def run(rec, timeline):
    return [e for t, pair in timeline for e in rec.process(frame(t, pair))[0].events]


@pytest.mark.parametrize("pose", list(product(POSE_LABELS, repeat=2)))
def test_every_left_and_right_pose_has_one_event_and_no_pointer_leaks(pose):
    rec = engine(rule(pose))
    events = []
    for i in range(31):
        result, metrics = rec.process(frame(i / 30, pose, "Right" if i % 2 else "Left"))
        assert metrics["hand_gestures"] == dict(zip(("Left", "Right"), pose))
        events.extend(result.events)
    assert events == [GestureEvent("custom_combo", .2, {"name": "保存"})]


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_three_steps_independent_holds_and_start_deadline(fps):
    item = rule(A, B, C, timeout=.4)
    item["steps"][1]["hold"] = .6
    item["steps"][2]["hold"] = .1
    rec = engine(item)
    timeline = [(t, A if t < .4 else B if t < 1.2 else C) for t in (i / fps for i in range(2 * fps))]
    events = run(rec, timeline)
    assert [e.name for e in events] == ["custom_combo"]
    assert 1.3 - 1e-9 <= events[0].timestamp < 1.3 + 1 / fps


def test_cannot_skip_step_or_reuse_a_timed_out_start():
    result = run(engine(rule(A, B, C)), [(0, A), (.2, A), (.3, C), (.5, C)])
    assert not any(e.name == "custom_combo" for e in result)
    rec = engine(rule(A, B, timeout=.3))
    assert not run(rec, [(i / 10, A) for i in range(14)] + [(1.4, B), (1.6, B)])
    assert run(rec, [(1.7, A), (1.9, A), (2., B), (2.2, B)])[0].name == "custom_combo"


def test_short_flicker_never_counts_towards_continuous_hold():
    rec = engine(rule(A))
    events = run(rec, [(0, A), (.15, A), (.18, ("neutral", "neutral")), (.20, A), (.33, A)])
    assert not any(e.name == "custom_combo" for e in events)
    assert run(rec, [(.40, A)])[0].timestamp == .4


@pytest.mark.parametrize("interruption", ["lost", "gap", "profile", "duplicate", "single"])
def test_interruption_disarms_partial_sequence(interruption):
    rec = engine(rule(A, B))
    run(rec, [(0, A), (.2, A)])
    if interruption == "lost":
        rec.process(HandFrame(HandSample(.25, ())))
    if interruption == "duplicate":
        rec.process(HandFrame(hand(.25), (hand(.25),)))
    if interruption == "single":
        rec.process(HandFrame(hand(.25)))
    if interruption == "profile":
        rec.process(frame(.25, A), "browser")
    start = .55 if interruption == "gap" else .30
    assert not run(rec, [(start, B), (start + .2, B)])


def test_shared_prefix_can_branch_and_only_one_rule_finishes():
    rec = engine(rule(A, B, name="第一条"), rule(A, C, name="第二条", hold=.3))
    events = run(rec, [(0, A), (.2, A), (.3, A), (.4, C), (.5, C), (.7, C)])
    assert [e.data["name"] for e in events] == ["第二条"]


def test_cooldown_blocks_retry_and_does_not_fire_late_on_hold():
    rec = engine(rule(B, hold=.1, cooldown=.8))
    timeline = [(i / 10, ("neutral", "neutral") if i in (2, 3, 12, 13) else B) for i in range(17)]
    assert [e.timestamp for e in run(rec, timeline)] == [.1, 1.5]


def test_priority_and_rule_and_global_switches():
    pair = ("fist", "open")
    timeline = [(i / 10, pair) for i in range(10)]
    assert [e.name for e in run(engine(rule(pair, hold=.5)), timeline)] == ["custom_combo"]
    assert [e.name for e in run(engine(rule(pair, enabled=False)), timeline)] == ["combo_right_open"]
    assert not run(engine(rule(pair), enabled=False), timeline)


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("interruption", ["missing", "ambiguous", "neutral", "other"])
def test_held_shortcut_survives_flicker_without_mouse_or_key_leaks(fps, interruption):
    other = ("open", "pointer")
    rec = engine(rule(A, hold=.05, cooldown=0), rule(other, name="另一条", hold=.05))
    events = []
    for i in range(fps * 2):
        t = i / fps
        hands = frame(t, A)
        if fps <= i < fps + (2 if interruption == "other" else 1):
            hands = {
                "missing": HandFrame(hands.primary),
                "ambiguous": HandFrame(hands.primary, (hands.primary,)),
                "neutral": frame(t, ("neutral", "pointer")),
                "other": frame(t, other),
            }[interruption]
        events.extend(rec.process(hands)[0].events)
    assert [(e.name, e.data.get("name")) for e in events] == [("custom_combo", "保存")]


def test_profile_switch_does_not_send_another_shortcut_or_erase_cooldown():
    profiles = {
        "default": {"custom_combos": [rule(A, hold=.1, hotkey="alt+tab", cooldown=1.5)]},
        "browser": {"custom_combos": [rule(A, hold=.1, hotkey="ctrl+w", cooldown=0)]},
    }
    rec = _HandGestures(GestureConfig(), profiles)
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    for i in range(26):
        profile = "browser" if 3 <= i < 7 else "default"
        pose = ("neutral", "neutral") if i in (8, 9, 20, 21) else A
        result = rec.process(frame(i / 10, pose), profile)[0]
        for event in result.events:
            executor.execute(event, profiles[profile], profile)
    chord = [("key_down", "alt"), ("key_down", "tab"), ("key_up", "tab"), ("key_up", "alt")]
    assert backend.events == chord * 2
    assert not executor.held_keys and not executor.held_buttons


@pytest.mark.parametrize("middle", [("open", "fist"), ("fist", "open")])
def test_hands_can_finish_a_step_at_different_times_without_firing_builtin(middle):
    rec = engine(rule(B, ("fist", "fist"), timeout=1.2))
    events = run(rec, [(i / 30, B if i < 10 else middle if i < 25 else ("fist", "fist"))
                       for i in range(42)])
    assert [event.name for event in events] == ["custom_combo"]


def test_pinch_hysteresis_does_not_switch_shortcuts_inside_buffer_band():
    rec = engine(rule(("fist", "pinch"), name="捏合", hold=.1, cooldown=0),
                 rule(A, hold=.1, cooldown=0))
    events = []
    for i in range(48):
        t = i / 30
        ratio = .17 if i < 10 else .27 if i < 30 else .6
        hands = replace(frame(t, A), primary=hand(t, "pointer", pinch=ratio))
        events.extend(rec.process(hands)[0].events)
    assert [e.data["name"] for e in events] == ["捏合", "保存"]
    assert events[-1].timestamp >= 1.1


def test_new_hand_cannot_turn_an_existing_single_tap_into_a_shortcut():
    rec = engine(rule(("fist", "pinch"), hold=.05))
    rec.process(HandFrame(hand(0.)))
    rec.process(HandFrame(hand(.04, pinch=.1)))
    events = run(rec, [(.08, ("fist", "pinch")), (.14, ("fist", "pinch")),
                       (.18, A), (.22, A)])
    assert [e.name for e in events if e.name != "move"] == ["click"]


def test_existing_scroll_keeps_control_when_the_other_hand_enters():
    rec = engine(rule(("open", "two_finger_scroll"), hold=.1))
    events = []
    for i in range(26):
        t = i/30
        right = hand(t, "two_finger_scroll", y=.7 - .012*i)
        others = () if i < 8 else (replace(hand(t, "open"), handedness="Left"),)
        events.extend(rec.process(HandFrame(right, others))[0].events)
    assert events and {e.name for e in events} == {"scroll"}


def test_pending_rule_cancels_immediately_but_single_pointer_waits_for_stable_exit():
    rec = engine(rule(A, B))
    assert not run(rec, [(0., A), (.2, A)])
    assert not rec.process(HandFrame(hand(.23)))[0].events
    assert rec.process(HandFrame(hand(.34)))[0].gesture == "move"
    assert not run(rec, [(.4, B), (.6, B)])


def test_custom_rule_does_not_swallow_existing_drag_or_release():
    rec = engine(rule(("open", "pinch")))
    events = []
    for i in range(20):
        sample = hand(i / 30, pinch=.8 if not i else .1, x=.5 + max(0, i - 16) * .01)
        events.extend(rec.process(HandFrame(sample))[0].events)
    events += run(rec, [(.7, ("open", "pinch")), (.8, ("open", "pinch"))])
    events += rec.process(HandFrame(HandSample(.9, ())))[0].events
    names = [event.name for event in events]
    assert names.count("drag_start") == names.count("drag_end") == 1
    assert "custom_combo" not in names


def test_profile_roundtrip_and_shortcut_only_from_active_profile(tmp_path):
    settings = AppSettings()
    settings.profiles["default"]["custom_combos"] = [rule(A, B, hotkey=" Ctrl + Shift + S ")]
    settings.profiles = copy_profile(settings.profiles, "default", "工作")
    settings.profiles["工作"]["custom_combos"][0]["hotkey"] = "ctrl+z"
    store = SettingsStore(tmp_path / "settings.json")
    store.save(settings)
    saved = store.load()
    path = tmp_path / "profiles.json"
    export_profiles(saved.profiles, path)
    profiles = import_profiles(path)
    assert profiles == saved.profiles
    backend = RecordingBackend()
    actions = ActionExecutor(backend)
    event = GestureEvent("custom_combo", 1, {"name": "保存", "hotkey": "alt+f4"})
    actions.execute(event, profiles["browser"])
    assert not backend.events
    actions.execute(event, profiles["default"])
    assert backend.events == [(f"key_{direction}", key) for direction, keys in
                              [("down", ["ctrl", "shift", "s"]), ("up", ["s", "shift", "ctrl"])]
                              for key in keys]
    actions.execute(event, profiles["工作"], "工作")
    assert backend.events[-3] == ("key_down", "z")
    assert not actions.held_keys


@pytest.mark.parametrize("change", [
    {"timeout": 0}, {"cooldown": float("inf")}, {"hotkey": "ctrl+alt+space"},
    {"hotkey": "bad+key"}, {"name": " "}, {"enabled": 1}, {"steps": []},
    {"steps": [{"left": "unknown", "right": "open", "hold": .5}]},
    {"steps": [{"left": "open", "right": "fist", "hold": False}]},
])
def test_invalid_rules_cannot_be_imported(change):
    with pytest.raises(ValueError):
        AppSettings.from_dict({"profiles": {"default": {"custom_combos": [rule(A, **change)]}}})


def test_ambiguous_rules_are_reported_but_disabled_variants_are_allowed():
    first = rule(A)
    for other in (rule(A, B, name="另一个"), rule(A, name="另一个"), rule(B), rule(B, B)):
        with pytest.raises(ValueError):
            validate_custom_combos([first, other])
    second = deepcopy(first)
    second.update(name="停用", enabled=False)
    assert validate_custom_combos([first, second]) == [first, second]
