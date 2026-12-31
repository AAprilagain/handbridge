"""Gesture/action vocabulary, built-in profiles and foreground-window resolution.

Importing this module never accesses the desktop. Window inspection happens only
when :meth:`ProfileResolver.resolve` is called without an explicit title.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

from .seals import SEAL_LABELS

if TYPE_CHECKING:
    from .settings import AppSettings


PROFILE_LABELS = {
    "default": "通用桌面",
    "browser": "网页浏览器",
    "douyin": "抖音 / 短视频",
    "bilibili": "哔哩哔哩 / 视频",
    "WPS": "WPS / 演示文稿",
}

EFFECT_LABELS = {"combo_heart": "双手比心", **SEAL_LABELS}

COMBO_GROUPS = {
    "同时": {
        "combo_left_open": "左手张掌 ＋ 右手握拳",
        "combo_right_open": "左手握拳 ＋ 右手张掌",
    },
    "移动": {
        "combo_spread": "双掌向外分开",
        "combo_together": "双掌向内靠近",
    },
    "顺序": {
        "combo_open": "双手握拳 → 双手张掌",
        "combo_close": "双手张掌 → 双手握拳",
    },
    "特效": EFFECT_LABELS,
}
COMBO_LABELS = {key: label for group in COMBO_GROUPS.values() for key, label in group.items()}

POSE_LABELS = {
    "open": "张掌", "fist": "握拳", "pointer": "伸食指",
    "two_finger_scroll": "伸食指和中指", "pinch": "捏合", "middle_scroll": "只伸中指",
}
MAX_STEPS = 8
MAX_RULES = 32

GESTURE_LABELS = {
    "move": "食指移动",
    "click": "捏合单击",
    "double_click": "连续捏合",
    "drag_start": "捏合保持后移手 · 开始拖拽",
    "drag": "移动手掌 · 拖拽中",
    "drag_end": "伸直食指 · 结束拖拽",
    "scroll": "食指与中指伸出 · 滚动",
    "swipe_left": "向左挥手",
    "swipe_right": "向右挥手",
    "swipe_up": "向上挥手",
    "swipe_down": "向下挥手",
    "fist_open": "握拳 → 张掌",
    "open_fist": "张掌 → 握拳",
    **COMBO_LABELS,
}

ACTION_LABELS = {
    "do_nothing": "不执行动作",
    "mouse_move": "移动指针",
    "mouse_drag": "拖动指针",
    "left_click": "左键单击",
    "right_click": "右键单击",
    "double_click": "左键双击",
    "mouse_down_left": "按住左键",
    "mouse_up_left": "释放左键",
    "scroll": "滚动页面",
    "zoom_in": "放大  (Ctrl + =)",
    "zoom_out": "缩小  (Ctrl + -)",
    "hotkey_left": "方向键 ←",
    "hotkey_right": "方向键 →",
    "hotkey_up": "方向键 ↑",
    "hotkey_down": "方向键 ↓",
    "hotkey_alt_left": "浏览器后退",
    "hotkey_alt_right": "浏览器前进",
    "hotkey_ctrl_z": "撤销",
    "hotkey_ctrl_shift_z": "重做",
    "press_f5": "从当前页放映 (Shift+F5)",
    "press_space": "空格 / 播放暂停",
    "press_esc": "退出 / Esc",
    "volume_up": "提高音量",
    "volume_down": "降低音量",
    "volume_mute": "静音 / 取消静音",
}
ACTION_LABELS.update({f"press_{key}": f"按键 {key.upper()}" for key in "abcdefghijklmnopqrstuvwxyz"})

_BASE = {
    "move": "mouse_move", "click": "left_click", "double_click": "double_click",
    "drag_start": "mouse_down_left", "drag": "mouse_drag", "drag_end": "mouse_up_left",
    "scroll": "scroll", "swipe_left": "hotkey_left", "swipe_right": "hotkey_right",
    "swipe_up": "hotkey_up", "swipe_down": "hotkey_down",
    "fist_open": "press_f", "open_fist": "press_esc",
}
LEGACY_DEFAULT_PROFILES = {
    "default": dict(_BASE),
    "browser": dict(_BASE, swipe_left="hotkey_alt_left", swipe_right="hotkey_alt_right",
                    fist_open="do_nothing", open_fist="do_nothing"),
    "douyin": dict(_BASE, drag_start="do_nothing", drag="do_nothing", drag_end="hotkey_up",
                   swipe_left="hotkey_down", swipe_right="hotkey_down", swipe_up="hotkey_down",
                   swipe_down="hotkey_down", fist_open="press_h"),
    "bilibili": dict(_BASE, double_click="do_nothing", drag_start="do_nothing",
                     drag="do_nothing", drag_end="do_nothing"),
    "WPS": dict(_BASE, double_click="hotkey_up", drag_start="do_nothing", drag="do_nothing",
                drag_end="do_nothing", scroll="do_nothing", swipe_left="hotkey_down",
                swipe_right="hotkey_down", swipe_up="hotkey_down", swipe_down="hotkey_down",
                fist_open="press_f5"),
}

# Core mouse operations have the same meaning in every built-in application.
# Optional shortcuts require both explicit opt-in and an action mapping.
DEFAULT_PROFILES = {
    name: dict(_BASE, **{gesture: "do_nothing" for gesture in (
        "swipe_left", "swipe_right", "swipe_up", "swipe_down", "fist_open", "open_fist",
        *COMBO_LABELS,
    )}) for name in PROFILE_LABELS
}

LEGACY_GESTURES = {
    "Mouse Moving": "move", "Left Click": "click", "Double Click": "double_click",
    "Drag Start": "drag_start", "Dragging": "drag", "Drag Drop": "drag_end",
    "Scroll Up": "scroll", "Scroll Down": "scroll", "Swipe Left": "swipe_left",
    "Swipe Right": "swipe_right", "Swipe Up": "swipe_up", "Swipe Down": "swipe_down",
    "Fist to Open": "fist_open", "Open to Fist": "open_fist",
}

_SPECIAL_KEYS = {
    "ctrl", "alt", "shift", "win", "command", "option", "enter", "return", "tab",
    "space", "esc", "escape", "backspace", "delete", "insert", "home", "end",
    "pageup", "pagedown", "up", "down", "left", "right", "capslock", "printscreen",
    "volumeup", "volumedown", "volumemute", "playpause", "nexttrack", "prevtrack",
}


def parse_hotkey(action: str) -> tuple[str, ...]:
    """Parse an explicit custom shortcut; reject empty or unsupported key names."""
    if not isinstance(action, str) or not action.startswith("hotkey:"):
        raise ValueError("自定义快捷键必须以 hotkey: 开头")
    keys = tuple(part.strip().lower() for part in action[7:].split("+"))
    if not 1 <= len(keys) <= 6:
        raise ValueError("快捷键必须包含 1 至 6 个按键")
    for key in keys:
        if key not in _SPECIAL_KEYS and not re.fullmatch(r"[a-z0-9=-]|f(?:[1-9]|1[0-9]|2[0-4])", key):
            raise ValueError(f"不支持的按键: {key or '(空)'}")
    if len(set(keys)) != len(keys):
        raise ValueError("快捷键不能包含重复按键")
    return keys


def validate_custom_combos(rules):
    """Keep definitions and shortcuts together when a profile is copied or exported."""
    if not isinstance(rules, list) or len(rules) > MAX_RULES:
        raise ValueError(f"每个方案最多可添加 {MAX_RULES} 条自定义组合")

    def seconds(value, low, high, label):
        if (type(value) not in (int, float) or not low <= value <= high
                or not math.isfinite(value)):
            raise ValueError(f"{label}应在 {low} 至 {high} 秒之间")

    names, sequences = set(), {}
    clean = deepcopy(rules)
    for rule in clean:
        if not isinstance(rule, dict) or set(rule) != {
            "name", "steps", "timeout", "cooldown", "hotkey", "enabled",
        }:
            raise ValueError("自定义组合字段不完整或包含未知字段")
        name = rule["name"]
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 32
                or not name.isprintable() or "<" in name or ">" in name):
            raise ValueError("请输入 1 至 32 个字符的组合名称，不含尖括号")
        name = rule["name"] = name.strip()
        if name in names:
            raise ValueError(f"组合名称「{name}」重复")
        names.add(name)
        if type(rule["enabled"]) is not bool or not isinstance(rule["hotkey"], str):
            raise ValueError("请检查组合开关和快捷键")
        keys = parse_hotkey("hotkey:" + rule["hotkey"])
        if set(keys) == {"ctrl", "alt", "space"}:
            raise ValueError("Ctrl + Alt + Space 已用于全局暂停，请换一个快捷键")
        rule["hotkey"] = "+".join(keys)
        seconds(rule["timeout"], .1, 10, "步骤切换时限")
        seconds(rule["cooldown"], 0, 10, "重复触发间隔")
        steps = rule["steps"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
            raise ValueError(f"请设置 1 至 {MAX_STEPS} 个步骤")
        sequence = []
        for step in steps:
            if not isinstance(step, dict) or set(step) != {"left", "right", "hold"}:
                raise ValueError("每步都需要左右手手型和保持时长")
            pair = step["left"], step["right"]
            if any(not isinstance(p, str) or p not in POSE_LABELS for p in pair):
                raise ValueError("不支持此手型")
            if sequence and pair == sequence[-1]:
                raise ValueError("相邻步骤手型相同，请合并并调整保持时长")
            seconds(step["hold"], .05, 5, "手型保持时长")
            sequence.append(pair)
        if rule["enabled"]:
            for other, poses in sequences.items():
                length = min(len(sequence), len(poses))
                if sequence[:length] == poses[:length]:
                    raise ValueError(f"「{name}」与「{other}」的动作相同或包含对方的完整开头，请调整手型或停用其中一个")
            sequences[name] = sequence
    return clean


def action_for_event(event, profile):
    # The executor always releases held input on drag_end. Only a deliberate
    # release may also invoke the user's drop binding.
    if event.name == "drag_end" and event.data.get("cancelled"):
        return "do_nothing"
    if event.name == "custom_combo":
        # The event identifies the rule. Only the active profile supplies keys.
        for rule in profile.get("custom_combos", ()):
            if rule["enabled"] and rule["name"] == event.data.get("name"):
                return "hotkey:" + rule["hotkey"]
        return "do_nothing"
    return profile.get(event.name, "do_nothing")


def compatible_actions(gesture_id: str) -> list[str]:
    """Only offer actions whose required parameters the gesture can provide."""
    if gesture_id == "move":
        return ["do_nothing", "mouse_move"]
    if gesture_id == "drag":
        return ["do_nothing", "mouse_drag"]
    if gesture_id not in GESTURE_LABELS:
        return ["do_nothing"]
    excluded = {"mouse_move", "mouse_drag", "mouse_down_left", "mouse_up_left", "scroll"}
    result = [action for action in ACTION_LABELS if action not in excluded]
    if gesture_id == "drag_start":
        result.insert(1, "mouse_down_left")
    elif gesture_id == "drag_end":
        result.insert(1, "mouse_up_left")
    elif gesture_id == "scroll":
        result.insert(1, "scroll")
    return result


def validate_profiles(profiles: dict) -> dict[str, dict]:
    if not isinstance(profiles, dict) or not profiles or "default" not in profiles:
        raise ValueError("方案必须是包含 default 的非空字典")
    result = {}
    for name, mapping in profiles.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("方案名称不能为空且不得超过 80 字符")
        if not isinstance(mapping, dict):
            raise ValueError(f"方案 {name} 的映射必须是字典")
        clean = {}
        for gesture, action in mapping.items():
            if gesture == "custom_combos":
                clean[gesture] = validate_custom_combos(action)
                continue
            if gesture not in GESTURE_LABELS or not isinstance(action, str):
                raise ValueError(f"无效的手势映射: {gesture}")
            if action.startswith("hotkey:"):
                parse_hotkey(action)
                if gesture in {"move", "drag"}:
                    raise ValueError("连续移动手势不能映射为快捷键")
            elif action not in compatible_actions(gesture):
                raise ValueError(f"动作 {action} 不适用于手势 {gesture}")
            clean[gesture] = action
        result[name] = clean
    return result


def migrate_legacy_profiles(payload: dict) -> dict[str, dict[str, str]]:
    """Import old gesture_mappings.json without importing the old config module."""
    if not isinstance(payload, dict):
        raise ValueError("旧方案文件必须是 JSON 对象")
    profiles = deepcopy(DEFAULT_PROFILES)
    for name, mapping in payload.items():
        if not isinstance(name, str) or not isinstance(mapping, dict):
            raise ValueError("旧方案格式不正确")
        migrated = dict(profiles.get(name, DEFAULT_PROFILES["default"]))
        for old_gesture, action in mapping.items():
            gesture = LEGACY_GESTURES.get(old_gesture, old_gesture)
            if old_gesture in {"No Gesture", "Scroll Mode Engaged"}:
                continue
            if gesture not in GESTURE_LABELS:
                raise ValueError(f"未知的旧手势: {old_gesture}")
            migrated[gesture] = action
        # The old default used a click on drag start, preventing actual dragging.
        if name == "default" and migrated.get("drag_start") == "left_click":
            migrated.update(drag_start="mouse_down_left", drag="mouse_drag", drag_end="mouse_up_left")
        profiles[name] = migrated
    return validate_profiles(profiles)


def copy_profile(profiles: dict, source: str, name: str) -> dict:
    result = deepcopy(profiles)
    if source not in result:
        raise ValueError("找不到源方案")
    if name in result:
        raise ValueError("方案名称已存在")
    result[name] = deepcopy(result[source])
    return validate_profiles(result)


def rename_profile(profiles: dict, source: str, name: str) -> dict:
    if source == "default":
        raise ValueError("通用桌面 default 方案不能重命名")
    result = copy_profile(profiles, source, name)
    del result[source]
    return result


def reset_profile(profiles: dict, name: str) -> dict:
    if name not in profiles:
        raise ValueError("找不到方案")
    result = deepcopy(profiles)
    result[name] = deepcopy(DEFAULT_PROFILES.get(name, DEFAULT_PROFILES["default"]))
    return result


def export_profiles(profiles: dict, path: str | Path) -> None:
    data = {"schema_version": 1, "profiles": validate_profiles(profiles)}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def import_profiles(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("方案文件必须是 JSON 对象")
    if "profiles" in data:
        if data.get("schema_version", 1) != 1:
            raise ValueError("不支持此方案文件版本")
        return validate_profiles(data["profiles"])
    if any(key in LEGACY_GESTURES for value in data.values() if isinstance(value, dict) for key in value):
        return migrate_legacy_profiles(data)
    return validate_profiles(data)


class ProfileResolver:
    def __init__(self) -> None:
        self.window_title = ""

    def resolve(self, settings: AppSettings, window_title: str | None = None) -> str:
        if settings.profile_mode == "locked":
            return settings.locked_profile if settings.locked_profile in settings.profiles else "default"
        if window_title is None:
            window_title = self.active_window_title()
        self.window_title = window_title
        title = window_title.casefold()
        # Sites inside a browser must win over the browser process/title suffix.
        candidates = (
            ("douyin", ("抖音", "douyin", "tiktok")),
            ("bilibili", ("哔哩哔哩", "bilibili", "b站")),
            ("WPS", ("wps", "powerpoint", ".ppt", "幻灯片", "演示文稿")),
            ("browser", ("chrome", "firefox", "edge", "浏览器", "brave", "opera")),
        )
        for name, keywords in candidates:
            if name in settings.profiles and any(keyword in title for keyword in keywords):
                return name
        return "default"

    @staticmethod
    def active_window_title() -> str:
        try:
            import ctypes
            import sys
            from ctypes import wintypes

            if sys.platform == "win32":
                user32 = ctypes.windll.user32
                user32.GetForegroundWindow.restype = wintypes.HWND
                user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
                user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
                handle = user32.GetForegroundWindow()
                length = user32.GetWindowTextLengthW(handle)
                buffer = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(handle, buffer, length + 1)
                return buffer.value
        except (OSError, AttributeError):
            pass
        return ""
