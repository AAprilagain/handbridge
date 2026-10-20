"""Input adapters and an event executor with explicit held-key accounting."""

from __future__ import annotations

from math import isfinite
from threading import RLock

from .models import GestureEvent
from .profiles import ACTION_LABELS, GESTURE_LABELS, compatible_actions, parse_hotkey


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

            pyautogui.PAUSE = .005
            # Retain PyAutoGUI's corner fail-safe for ordinary input.
            self._api = pyautogui
        return self._api

    def move(self, x: float, y: float) -> None:
        api = self._get_api()
        width, height = api.size()
        # Keep the pointer off the corner fail-safe pixel during gesture mapping.
        api.moveTo(max(1, min(width - 2, round(x * (width - 1)))),
                   max(1, min(height - 2, round(y * (height - 1)))))

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self._get_api().click(button=button, clicks=clicks, interval=.08 if clicks > 1 else 0)

    def mouse_down(self, button: str = "left") -> None:
        self._get_api().mouseDown(button=button)

    def mouse_up(self, button: str = "left") -> None:
        api = self._get_api()
        # Release must still work when the fail-safe corner has been reached.
        previous = api.FAILSAFE
        try:
            api.FAILSAFE = False
            api.mouseUp(button=button)
        finally:
            api.FAILSAFE = previous

    def scroll(self, amount: int) -> None:
        self._get_api().scroll(amount)

    def key_down(self, key: str) -> None:
        self._get_api().keyDown(key)

    def key_up(self, key: str) -> None:
        api = self._get_api()
        previous = api.FAILSAFE
        try:
            api.FAILSAFE = False
            api.keyUp(key)
        finally:
            api.FAILSAFE = previous


class ActionExecutor:
    def __init__(self, backend=None) -> None:
        self.backend = backend if backend is not None else PyAutoGUIBackend()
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
                self._release_all()
                self.profile_name = profile_name
                self._profile_snapshot = dict(profile)
            # Never consult a new profile to determine whether an old drag is released.
            if event.name == "drag_end":
                self._release_all()
            action = profile.get(event.name, "do_nothing")
            if not isinstance(action, str):
                raise ValueError("动作 ID 必须是字符串")
            custom = action.startswith("hotkey:")
            if event.name not in GESTURE_LABELS and action != "do_nothing":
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
                    # Single clicks are emitted after the double-click window.
                    # Restore the captured release position before clicking.
                    position = self._coordinates(event.data)
                    if position is not None:
                        self.backend.move(*position)
                    self.backend.click("right" if action == "right_click" else "left",
                                       2 if action == "double_click" else 1)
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
