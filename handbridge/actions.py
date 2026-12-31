"""Input adapters and an event executor with explicit held-key accounting."""

from __future__ import annotations

import sys
import time
from math import isfinite
from threading import RLock

from .dpi import to_pixels, virtual_screen
from .models import GestureEvent
from .profiles import (
    ACTION_LABELS,
    GESTURE_LABELS,
    action_for_event,
    compatible_actions,
    parse_hotkey,
)


class RecordingBackend:
    """Pure in-process backend for practice, replay and tests; never imports input APIs.

    Entries are tuples, e.g. ("move", .5, .2), ("mouse_down", "left"),
    ("key_down", "ctrl"). Coordinates are always normalized.
    """

    def __init__(self) -> None:
        self.events: list[tuple] = []

    def move(self, x: float, y: float) -> None:
        self.events.append(("move", x, y))

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self.events.append(("click", button, clicks))

    def mouse_down(self, button: str = "left") -> None:
        self.events.append(("mouse_down", button))

    def mouse_up(self, button: str = "left") -> None:
        self.events.append(("mouse_up", button))

    def scroll(self, amount: int) -> None:
        self.events.append(("scroll", amount))

    def key_down(self, key: str) -> None:
        self.events.append(("key_down", key))

    def key_up(self, key: str) -> None:
        self.events.append(("key_up", key))


class PyAutoGUIBackend:
    """Lazy desktop input. Construction/import alone has no desktop side effects."""

    def __init__(self) -> None:
        self._api = None

    def _get_api(self):
        if self._api is None:
            import pyautogui

            pyautogui.PAUSE = 0
            # Retain PyAutoGUI's corner fail-safe for ordinary input.
            self._api = pyautogui
        return self._api

    def move(self, x: float, y: float) -> None:
        api = self._get_api()
        width, height = api.size()
        # Keep the pointer off the corner fail-safe pixel during gesture mapping.
        api.moveTo(max(1, min(width - 2, round(x * (width - 1)))),
                   max(1, min(height - 2, round(y * (height - 1)))),
                   _pause=False)

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self._get_api().click(button=button, clicks=clicks, interval=.08 if clicks > 1 else 0,
                              _pause=False)

    def mouse_down(self, button: str = "left") -> None:
        self._get_api().mouseDown(button=button, _pause=False)

    def mouse_up(self, button: str = "left") -> None:
        api = self._get_api()
        # Release must still work when the fail-safe corner has been reached.
        previous = api.FAILSAFE
        try:
            api.FAILSAFE = False
            api.mouseUp(button=button, _pause=False)
        finally:
            api.FAILSAFE = previous

    def scroll(self, amount: int) -> None:
        self._get_api().scroll(amount, _pause=False)

    def key_down(self, key: str) -> None:
        self._get_api().keyDown(key, _pause=False)

    def key_up(self, key: str) -> None:
        api = self._get_api()
        previous = api.FAILSAFE
        try:
            api.FAILSAFE = False
            api.keyUp(key, _pause=False)
        finally:
            api.FAILSAFE = previous


_BUTTON_FLAGS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}
_WHEEL_FLAG = 0x0800
_MOUSE_DRAG = {
    "drag_start": "mouse_down_left", "drag": "mouse_drag", "drag_end": "mouse_up_left",
}


class WindowsBackend:
    """Native pointer input for Windows.

    PyAutoGUI sleeps between calls and runs a tween on every ``moveTo``; at 30 Hz
    that consumed most of the frame budget and made event timing jitter. This
    backend calls ``SetCursorPos``/``mouse_event`` directly, ignores repeat moves
    to the same pixel, and still delegates key names to PyAutoGUI so the profile
    vocabulary behaves exactly as before. Nothing is imported or touched at
    construction time.
    """

    def __init__(self) -> None:
        self._user32 = None
        self._api = None
        self._last: tuple[int, int] | None = None
        self.screen_rect: tuple[int, int, int, int] | None = None

    def _win(self):
        if self._user32 is None:
            import ctypes

            user32 = ctypes.windll.user32
            user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
            user32.mouse_event.argtypes = [
                ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
            ]
            self._user32 = user32
        return self._user32

    def _keys(self):
        if self._api is None:
            import pyautogui

            pyautogui.PAUSE = 0
            self._api = pyautogui
        return self._api

    def _event(self, flag: int, data: int = 0) -> None:
        self._win().mouse_event(flag, 0, 0, data, None)

    def move(self, x: float, y: float) -> None:
        # Explicit monitor mapping includes the outermost row and column.
        point = to_pixels(x, y, self.screen_rect, margin=int(self.screen_rect is None))
        if point == self._last and self._cursor_point() == point:
            return
        self._last = point
        self._win().SetCursorPos(*point)

    def _cursor_point(self) -> tuple[int, int] | None:
        import ctypes
        from ctypes import wintypes

        point = wintypes.POINT()
        return (point.x, point.y) if self._win().GetCursorPos(ctypes.byref(point)) else None

    def click(self, button: str = "left", clicks: int = 1) -> None:
        down, up = _BUTTON_FLAGS.get(button, _BUTTON_FLAGS["left"])
        count = max(1, int(clicks))
        for index in range(count):
            self._event(down)
            self._event(up)
            if index + 1 < count:
                time.sleep(.05)
        self._last = None

    def mouse_down(self, button: str = "left") -> None:
        self._event(_BUTTON_FLAGS.get(button, _BUTTON_FLAGS["left"])[0])

    def mouse_up(self, button: str = "left") -> None:
        self._event(_BUTTON_FLAGS.get(button, _BUTTON_FLAGS["left"])[1])

    def scroll(self, amount: int) -> None:
        if amount:
            self._event(_WHEEL_FLAG, int(amount) * 120)

    def key_down(self, key: str) -> None:
        self._keys().keyDown(key, _pause=False)

    def key_up(self, key: str) -> None:
        self._keys().keyUp(key, _pause=False)


def default_backend():
    """Pick the lowest-latency backend available on this platform."""
    if sys.platform == "win32":
        return WindowsBackend()
    return PyAutoGUIBackend()


class ActionExecutor:
    def __init__(self, backend=None) -> None:
        self.backend = backend if backend is not None else default_backend()
        self.held_buttons: set[str] = set()
        self.held_keys: set[str] = set()
        self.profile_name: str | None = None
        self._profile_snapshot: dict | None = None
        self._scroll_remainder = 0.
        self._lock = RLock()

    def _release_all(self) -> None:
        errors = []
        for button in tuple(self.held_buttons):
            try:
                self.backend.mouse_up(button)
                self.held_buttons.discard(button)
            except Exception as exc:
                errors.append(exc)
        for key in tuple(self.held_keys):
            try:
                self.backend.key_up(key)
                self.held_keys.discard(key)
            except Exception as exc:
                errors.append(exc)
        self._scroll_remainder = 0.
        if errors:
            raise RuntimeError("部分输入未能释放") from errors[0]

    def release_all(self) -> None:
        with self._lock:
            self._release_all()

    def _shortcut(self, keys: tuple[str, ...]) -> None:
        try:
            for key in keys:
                # Record before dispatch so a partially failed native call gets a release attempt.
                self.held_keys.add(key)
                self.backend.key_down(key)
        finally:
            for key in reversed(keys):
                if key in self.held_keys:
                    self.backend.key_up(key)
                    self.held_keys.discard(key)

    @staticmethod
    def _coordinates(data: dict, *, required: bool = False) -> tuple[float, float] | None:
        if not required and "x" not in data and "y" not in data:
            return None
        x, y = data.get("x"), data.get("y")
        if any(type(value) not in (int, float) or not isfinite(value) for value in (x, y)):
            raise ValueError("指针动作需要有效的归一化 x/y 坐标")
        return max(0., min(1., x)), max(0., min(1., y))

    def execute(self, event: GestureEvent, profile: dict, profile_name: str = "default") -> str:
        with self._lock:
            if self.profile_name != profile_name or self._profile_snapshot != profile:
                # A mouse-down on an inactive window brings it to the front.
                # Let that same drag continue only across identical mouse bindings.
                continuing_drag = (
                    event.name == "drag" and self.profile_name != profile_name
                    and self.held_buttons == {"left"} and not self.held_keys
                    and self._profile_snapshot is not None
                    and all(self._profile_snapshot.get(k) == profile.get(k) == v
                            for k, v in _MOUSE_DRAG.items())
                )
                if continuing_drag:
                    self._scroll_remainder = 0.
                else:
                    self._release_all()
                self.profile_name = profile_name
                self._profile_snapshot = dict(profile)
            # Never consult a new profile to determine whether an old drag is released.
            if event.name == "drag_end":
                self._release_all()
            action = action_for_event(event, profile)
            if not isinstance(action, str):
                raise ValueError("动作 ID 必须是字符串")
            custom = action.startswith("hotkey:")
            if event.name not in GESTURE_LABELS and event.name != "custom_combo" and action != "do_nothing":
                raise ValueError(f"未知手势: {event.name}")
            if (custom and event.name in {"move", "drag"}) or (
                not custom and action not in compatible_actions(event.name)
            ):
                raise ValueError(f"动作 {action} 不适用于 {event.name}")
            if action == "do_nothing":
                return ACTION_LABELS[action]
            try:
                if action in {"mouse_move", "mouse_drag"}:
                    position = self._coordinates(event.data, required=True)
                    # A mapping change can release an old drag; wait for a fresh start.
                    if action != "mouse_drag" or "left" in self.held_buttons:
                        self.backend.move(*position)
                elif action == "mouse_down_left":
                    if "left" not in self.held_buttons:
                        position = self._coordinates(event.data)
                        if position is not None:
                            self.backend.move(*position)
                        self.held_buttons.add("left")
                        self.backend.mouse_down("left")
                elif action == "mouse_up_left":
                    if "left" in self.held_buttons:
                        self.backend.mouse_up("left")
                        self.held_buttons.discard("left")
                elif action in {"left_click", "right_click", "double_click"}:
                    # Restore the captured position before clicking so the click is
                    # not displaced by frames that arrived in between.
                    position = self._coordinates(event.data)
                    if position is not None:
                        self.backend.move(*position)
                    if action == "double_click":
                        # A recognizer double tap already delivered the first click,
                        # so only the remaining click is sent, at the same pixel.
                        prior = event.data.get("prior", 0)
                        prior = prior if type(prior) is int and prior >= 0 else 0
                        self.backend.click("left", max(1, 2 - prior))
                    else:
                        self.backend.click("right" if action == "right_click" else "left", 1)
                elif action == "scroll":
                    amount = event.data.get("amount", 0.)
                    if type(amount) not in (int, float) or not isfinite(amount):
                        raise ValueError("滚动量必须为有效数字")
                    self._scroll_remainder += max(-100., min(100., amount))
                    whole = int(self._scroll_remainder)
                    if whole:
                        self.backend.scroll(whole)
                        self._scroll_remainder -= whole
                elif custom:
                    self._shortcut(parse_hotkey(action))
                elif action in {"zoom_in", "zoom_out"}:
                    self._shortcut(("ctrl", "=" if action == "zoom_in" else "-"))
                elif action == "press_f5":
                    self._shortcut(("shift", "f5"))
                elif action.startswith("press_"):
                    self._shortcut((action[6:],))
                elif action.startswith("hotkey_"):
                    self._shortcut(tuple(action[7:].split("_")))
                elif action.startswith("volume_"):
                    self._shortcut(({"volume_up": "volumeup", "volume_down": "volumedown",
                                     "volume_mute": "volumemute"}[action],))
            except Exception:
                self._release_all()
                raise
            return ACTION_LABELS.get(action, action.removeprefix("hotkey:").upper())


__all__ = [
    "ActionExecutor", "PyAutoGUIBackend", "RecordingBackend", "WindowsBackend",
    "default_backend", "virtual_screen",
]
