import json
from copy import deepcopy

import pytest

from handbridge.profiles import (
    DEFAULT_PROFILES,
    ProfileResolver,
    copy_profile,
    export_profiles,
    import_profiles,
    parse_hotkey,
    rename_profile,
    reset_profile,
    validate_profiles,
)
from handbridge.settings import AppSettings


@pytest.mark.parametrize(("title", "expected"), [
    ("哔哩哔哩 - Google Chrome", "bilibili"),
    ("抖音 - Microsoft Edge", "douyin"),
    ("Project.pptx - WPS 演示", "WPS"),
    ("PowerPoint - Microsoft Edge", "WPS"),
    ("Example - Mozilla Firefox", "browser"),
    ("HandBridge", "default"),
])
def test_specific_application_wins_over_browser(title, expected):
    assert ProfileResolver().resolve(AppSettings(), title) == expected


def test_locked_profile_ignores_foreground_window(monkeypatch):
    resolver = ProfileResolver()
    monkeypatch.setattr(resolver, "active_window_title", lambda: pytest.fail("locked mode read desktop"))
    settings = AppSettings(profile_mode="locked", locked_profile="browser")
    assert resolver.resolve(settings, "哔哩哔哩 - Chrome") == "browser"
    assert resolver.resolve(settings) == "browser"


def test_profile_copy_rename_reset_are_detached():
    profiles = copy_profile(DEFAULT_PROFILES, "browser", "答辩")
    profiles["答辩"]["click"] = "right_click"
    assert DEFAULT_PROFILES["browser"]["click"] == "left_click"
    renamed = rename_profile(profiles, "答辩", "展示")
    assert "答辩" not in renamed
    assert "答辩" in profiles
    reset = reset_profile(renamed, "展示")
    assert reset["展示"] == DEFAULT_PROFILES["default"]
    with pytest.raises(ValueError):
        rename_profile(profiles, "default", "通用")
    with pytest.raises(ValueError):
        copy_profile(profiles, "browser", "browser")


def test_profiles_export_import(tmp_path):
    path = tmp_path / "profiles.json"
    profiles = deepcopy(DEFAULT_PROFILES)
    profiles["browser"]["swipe_left"] = "hotkey:ctrl+alt+x"
    export_profiles(profiles, path)
    assert import_profiles(path) == profiles


def test_old_profile_import(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"browser": {"Swipe Left": "hotkey_alt_left"}}), encoding="utf-8")
    profiles = import_profiles(path)
    assert profiles["browser"]["swipe_left"] == "hotkey_alt_left"
    assert "default" in profiles


@pytest.mark.parametrize("action", ["hotkey:", "hotkey:ctrl++x", "hotkey:ctrl+ctrl+x", "hotkey:exec(foo)"])
def test_custom_hotkeys_reject_bad_keys(action):
    with pytest.raises(ValueError):
        parse_hotkey(action)


def test_profiles_reject_parameter_mismatch():
    with pytest.raises(ValueError):
        validate_profiles({"default": {"swipe_left": "mouse_move"}})
    with pytest.raises(ValueError):
        validate_profiles({"default": {"drag": "hotkey:ctrl+x"}})


def test_builtin_profiles_share_core_controls_and_disable_shortcuts():
    for mapping in DEFAULT_PROFILES.values():
        assert mapping["click"] == "left_click"
        assert mapping["double_click"] == "double_click"
        assert mapping["drag_start"] == "mouse_down_left"
        assert mapping["drag"] == "mouse_drag"
        assert mapping["drag_end"] == "mouse_up_left"
        assert mapping["scroll"] == "scroll"
        assert all(mapping[name] == "do_nothing" for name in (
            "swipe_left", "swipe_right", "swipe_up", "swipe_down", "fist_open", "open_fist",
        ))
