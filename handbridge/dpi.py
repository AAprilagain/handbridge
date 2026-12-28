"""Virtual-desktop geometry in physical pixels under Qt's Windows DPI context."""

from __future__ import annotations

import sys

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79


def virtual_screen() -> tuple[int, int, int, int]:
    """Return ``(left, top, width, height)`` of the virtual desktop in pixels."""
    if sys.platform == "win32":
        import ctypes

        user32 = ctypes.windll.user32
        try:
            left = user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
            top = user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
            width = user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)
            height = user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)
        except (AttributeError, OSError):
            width = height = 0
        if width > 0 and height > 0:
            return left, top, width, height
    try:
        import pyautogui

        width, height = pyautogui.size()
        if width > 0 and height > 0:
            return 0, 0, int(width), int(height)
    except Exception:
        pass
    return 0, 0, 1, 1


def to_pixels(x: float, y: float, rect: tuple[int, int, int, int] | None = None,
              margin: int = 0) -> tuple[int, int]:
    """Map normalized coordinates onto actual pixels, clamped inside ``rect``."""
    left, top, width, height = rect if rect is not None else virtual_screen()
    margin = max(0, min(int(margin), max(0, width // 2 - 1), max(0, height // 2 - 1)))
    px = left + round(max(0.0, min(1.0, x)) * (width - 1))
    py = top + round(max(0.0, min(1.0, y)) * (height - 1))
    return (max(left + margin, min(left + width - 1 - margin, int(px))),
            max(top + margin, min(top + height - 1 - margin, int(py))))
