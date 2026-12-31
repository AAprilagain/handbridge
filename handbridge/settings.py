"""Validated, atomic per-user settings and non-destructive legacy migration."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from .profiles import (
    DEFAULT_PROFILES,
    LEGACY_DEFAULT_PROFILES,
    migrate_legacy_profiles,
    validate_profiles,
)


@dataclass
class AppSettings:
    camera_index: int = 0
    mirror: bool = True
    show_skeleton: bool = True
    movement_rect: tuple[float, float, float, float] = (.2, .08, .8, .8)
    smoothing: float = .35
    pinch_close: float = .22
    pinch_open: float = .38
    drag_hold: float = .50
    double_click_interval: float = .3
    click_snap: float = .02
    scroll_hold: float = .15
    advanced_gestures: bool = False
    combo_enabled: bool = True
    combo_hold: float = .20
    combo_distance: float = .12
    gesture_rules_version: int = 2
    scroll_sensitivity: float = 12.
    dominant_hand: str = "Any"
    profile_mode: str = "auto"
    locked_profile: str = "default"
    tracker_backend: str = "tasks"
    calibrated: bool = False
    audio_feedback: bool = True
    fast_tap: bool = True
    profiles: dict = field(default_factory=lambda: deepcopy(DEFAULT_PROFILES))
    adaptive_pointer: bool = True
    single_hand_speedup: bool = True
    prefer_directshow: bool = False
    show_seal_effects: bool = True

    def validate(self) -> AppSettings:
        if type(self.camera_index) is not int or not 0 <= self.camera_index <= 32:
            raise ValueError("摄像头编号必须是 0 至 32 的整数")
        for name in ("mirror", "show_skeleton", "calibrated", "audio_feedback",
                     "advanced_gestures", "fast_tap", "combo_enabled", "adaptive_pointer",
                     "single_hand_speedup", "prefer_directshow", "show_seal_effects"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} 必须为布尔值")
        if type(self.gesture_rules_version) is not int or self.gesture_rules_version != 2:
            raise ValueError("不支持此手势规则版本")
        bounds = {
            "smoothing": (.01, 1.), "pinch_close": (.01, 1.), "pinch_open": (.02, 2.),
            "drag_hold": (.1, 5.), "double_click_interval": (.1, 1.),
            "click_snap": (.002, .25),
            "scroll_hold": (.1, 5.), "scroll_sensitivity": (.1, 100.),
            "combo_hold": (.10, .60), "combo_distance": (.06, .40),
        }
        for name, (minimum, maximum) in bounds.items():
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{name} 必须在 {minimum} 至 {maximum} 之间")
        if self.pinch_close >= self.pinch_open:
            raise ValueError("松开阈值必须大于捏合阈值")
        rect = self.movement_rect
        if not isinstance(rect, (tuple, list)) or len(rect) != 4:
            raise ValueError("活动区域需要四个归一化坐标")
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in rect):
            raise ValueError("活动区域坐标必须在 0 至 1 之间")
        if rect[2] - rect[0] < .05 or rect[3] - rect[1] < .05:
            raise ValueError("活动区域宽高至少为画面的 5%")
        self.movement_rect = tuple(rect)
        if not isinstance(self.dominant_hand, str) or self.dominant_hand not in {"Any", "Left", "Right"}:
            raise ValueError("惯用手必须是 Any、Left 或 Right")
        if not isinstance(self.profile_mode, str) or self.profile_mode not in {"auto", "locked"}:
            raise ValueError("方案模式必须是 auto 或 locked")
        if (not isinstance(self.tracker_backend, str)
                or self.tracker_backend not in {"tasks", "lite", "fast", "legacy"}):
            raise ValueError("追踪后端必须是 tasks、lite、fast 或 legacy")
        self.profiles = validate_profiles(self.profiles)
        if not isinstance(self.locked_profile, str) or self.locked_profile not in self.profiles:
            raise ValueError("锁定的方案不存在")
        return self

    @classmethod
    def from_dict(cls, payload: dict) -> AppSettings:
        if not isinstance(payload, dict):
            raise ValueError("设置文件必须是 JSON 对象")
        version = payload.get("schema_version", 1)
        if type(version) is not int or version != 1:
            raise ValueError("不支持此设置版本")
        known = {item.name for item in fields(cls)}
        unknown = set(payload) - known - {"schema_version"}
        if unknown:
            raise ValueError("未知设置字段: " + ", ".join(sorted(unknown)))
        values = {key: deepcopy(value) for key, value in payload.items() if key in known}
        rules = payload.get("gesture_rules_version", 1)
        if type(rules) is not int or rules not in (1, 2):
            raise ValueError("不支持此手势规则版本")
        if rules == 1:
            values["gesture_rules_version"] = 2
            values["advanced_gestures"] = False
            if values.get("scroll_hold") == .6:
                values["scroll_hold"] = .2
            profiles = values.get("profiles")
            if isinstance(profiles, dict):
                for name, old in LEGACY_DEFAULT_PROFILES.items():
                    if profiles.get(name) == old:
                        profiles[name] = deepcopy(DEFAULT_PROFILES[name])
        return cls(**values).validate()


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        appdata = os.environ.get("APPDATA")
        directory = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        self.path = Path(path) if path is not None else directory / "HandBridge" / "settings.json"
        self.last_error: str | None = None
        self.migrated_from: Path | None = None
        self.backup_path: Path | None = None
        self._invalid_file = False

    def load(self) -> AppSettings:
        self.last_error = None
        self.migrated_from = None
        self._invalid_file = False
        if self.path.exists():
            try:
                return AppSettings.from_dict(json.loads(self.path.read_text(encoding="utf-8-sig")))
            except (OSError, ValueError, TypeError) as exc:
                self.last_error = f"设置文件无法读取，已使用默认值；原文件保留：{exc}"
                self._invalid_file = True
                return AppSettings()
        candidates = (
            self.path.parent / "gesture_mappings.json",
            Path.cwd() / "gesture_mappings.json",
            Path(__file__).resolve().parent.parent / "gesture_mappings.json",
        )
        for candidate in dict.fromkeys(candidates):
            if not candidate.is_file():
                continue
            try:
                profiles = migrate_legacy_profiles(json.loads(candidate.read_text(encoding="utf-8-sig")))
                self.migrated_from = candidate
                return AppSettings(profiles=profiles).validate()
            except (OSError, ValueError, TypeError) as exc:
                self.last_error = f"旧方案导入失败，原文件保留：{exc}"
                return AppSettings()
        return AppSettings()

    def save(self, settings: AppSettings) -> None:
        # Validate a detached copy: failed saves must not mutate active settings.
        clean = AppSettings.from_dict(asdict(settings))
        payload = {"schema_version": 1, **asdict(clean)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not self._invalid_file:
            try:
                AppSettings.from_dict(json.loads(self.path.read_text(encoding="utf-8-sig")))
            except (OSError, ValueError, TypeError):
                self._invalid_file = True
        if self._invalid_file and self.path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            self.backup_path = self.path.with_name(f"{self.path.stem}.invalid-{stamp}.json")
            shutil.copy2(self.path, self.backup_path)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix=".settings-", suffix=".tmp", delete=False) as stream:
                temp_name = stream.name
                json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
            self._invalid_file = False
            self.last_error = None
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
