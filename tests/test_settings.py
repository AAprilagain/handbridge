import json
from dataclasses import asdict

import pytest

from handbridge.settings import AppSettings, SettingsStore


def test_settings_roundtrip_and_independent_defaults(tmp_path):
    store = SettingsStore(tmp_path / "user" / "settings.json")
    settings = store.load()
    settings.camera_index = 2
    settings.profiles["browser"]["click"] = "right_click"
    store.save(settings)
    loaded = store.load()
    assert asdict(loaded) == asdict(settings)
    assert AppSettings().profiles["browser"]["click"] == "left_click"
    assert not list(store.path.parent.glob("*.tmp"))


@pytest.mark.parametrize("change", [
    {"mirror": "true"}, {"fast_tap": 1}, {"camera_index": True}, {"camera_index": -1},
    {"smoothing": float("nan")}, {"pinch_close": .5, "pinch_open": .4},
    {"adaptive_pointer": 1}, {"tracker_backend": "unknown"}, {"prefer_directshow": "yes"},
    {"movement_rect": [0., .2, .01, .5]}, {"profile_mode": "manual"},
    {"dominant_hand": ["Left"]}, {"locked_profile": "missing"},
    {"profiles": {"default": {"swipe_left": "mouse_move"}}},
])
def test_invalid_settings_cannot_replace_good_file(tmp_path, change):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(AppSettings())
    original = store.path.read_bytes()
    settings = AppSettings(**change)
    with pytest.raises(ValueError):
        store.save(settings)
    assert store.path.read_bytes() == original


@pytest.mark.parametrize("content", ["{broken", "[]", '{"schema_version": 99}', '{"mirror": 1}'])
def test_corrupt_file_is_preserved_on_load_and_backed_up_on_save(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content, encoding="utf-8")
    store = SettingsStore(path)
    assert store.load() == AppSettings()
    assert store.last_error
    assert path.read_text(encoding="utf-8") == content
    store.save(AppSettings())
    assert store.backup_path.read_text(encoding="utf-8") == content
    assert store.load() == AppSettings()


def test_save_without_load_still_backs_up_invalid_file(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("broken", encoding="utf-8")
    store = SettingsStore(path)
    store.save(AppSettings())
    assert store.backup_path.read_text(encoding="utf-8") == "broken"


def test_legacy_json_migrated_without_mutating_original(tmp_path):
    path = tmp_path / "gesture_mappings.json"
    content = json.dumps({"default": {"Drag Start": "left_click"},
                          "browser": {"Swipe Left": "hotkey_alt_left", "Left Click": "right_click"}})
    path.write_text(content, encoding="utf-8")
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    assert store.migrated_from == path
    assert settings.profiles["browser"]["click"] == "right_click"
    assert settings.profiles["default"]["drag_start"] == "mouse_down_left"
    assert settings.profiles["default"]["drag_end"] == "mouse_up_left"
    assert path.read_text(encoding="utf-8") == content
    assert not store.path.exists()


def test_failed_atomic_replace_keeps_original_and_cleans_temp(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(AppSettings())
    original = store.path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr("handbridge.settings.os.replace", fail_replace)
    with pytest.raises(OSError):
        store.save(AppSettings(camera_index=2))
    assert store.path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_unknown_setting_rejected():
    with pytest.raises(ValueError, match="未知设置字段"):
        AppSettings.from_dict({"typo": True})


def test_old_builtin_profiles_migrate_in_memory_without_touching_file(tmp_path):
    from copy import deepcopy

    from handbridge.profiles import DEFAULT_PROFILES, LEGACY_DEFAULT_PROFILES

    payload = {"schema_version": 1, "scroll_hold": .6, "smoothing": .55,
               "profiles": deepcopy(LEGACY_DEFAULT_PROFILES)}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    original = path.read_bytes()
    store = SettingsStore(path)
    settings = store.load()
    assert not store.last_error
    assert settings.profiles == DEFAULT_PROFILES
    assert settings.scroll_hold == .2 and settings.smoothing == .55
    assert settings.gesture_rules_version == 2 and not settings.advanced_gestures
    assert path.read_bytes() == original
    store.save(settings)
    assert store.load() == settings


def test_migration_keeps_custom_profiles_and_user_scroll_duration():
    from copy import deepcopy

    from handbridge.profiles import LEGACY_DEFAULT_PROFILES

    profiles = deepcopy(LEGACY_DEFAULT_PROFILES)
    profiles["browser"]["click"] = "right_click"
    profiles["custom"] = dict(profiles["browser"])
    settings = AppSettings.from_dict({"profiles": profiles, "scroll_hold": .45})
    assert settings.profiles["browser"] == profiles["browser"]
    assert settings.profiles["custom"] == profiles["custom"]
    assert settings.scroll_hold == .45
    assert not settings.advanced_gestures


@pytest.mark.parametrize("payload", [{"advanced_gestures": 1, "gesture_rules_version": 2},
                                      {"adaptive_pointer": "off"},
                                      {"single_hand_speedup": 0},
                                      {"gesture_rules_version": 3},
                                      {"gesture_rules_version": True}])
def test_invalid_interaction_settings_are_rejected(payload):
    with pytest.raises(ValueError):
        AppSettings.from_dict(payload)
