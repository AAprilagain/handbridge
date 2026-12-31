"""Virtual-desktop geometry in physical pixels under Qt's Windows DPI context."""

from __future__ import annotations

import sys

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("bounds", wintypes.RECT),
                    ("work", wintypes.RECT), ("flags", wintypes.DWORD)]


def screen_pixels(screen) -> tuple[int, int, int, int]:
    """Use one monitor's full native bounds (including taskbar), not a DPI-scaled union."""
    g = screen.geometry()
    if sys.platform == "win32":
        # Qt on Windows preserves the monitor origin in native coordinates,
        # but its width and height can be rounded in device-independent units.
        user = ctypes.windll.user32
        lookup = user.MonitorFromPoint
        lookup.argtypes = [wintypes.POINT, wintypes.DWORD]
        lookup.restype = wintypes.HANDLE
        get_info = user.GetMonitorInfoW
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
        handle = lookup(wintypes.POINT(g.x() + 1, g.y() + 1), 0)
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        if handle and get_info(handle, ctypes.byref(info)):
            b = info.bounds
            return b.left, b.top, b.right - b.left, b.bottom - b.top
    ratio = screen.devicePixelRatio()
    return g.x(), g.y(), round(g.width() * ratio), round(g.height() * ratio)


# The green screen guide occupies 84% of the larger motion guide on each
# axis. In particular, a user can cross the bottom edge without moving
# their wrist out of view. These are camera fractions, never screen pixels.
_SCREEN_SHARE = .84
_FINGERTIP_BOTTOM = .50


def fit_movement_rect(bounds, frame_size, screen_size):
    """Fit a fixed screen guide while leaving room below it for the palm."""
    left, top, right, bottom = bounds
    fw, fh = frame_size
    sw, sh = screen_size
    ratio = sw * fh / (sh * fw)
    outer_height = min(bottom - top, (right - left) / ratio, .45)
    height = outer_height * _SCREEN_SHARE
    width = height * ratio
    cx, cy = (left + right) / 2, (top + bottom) / 2
    # A straight hand can span almost half a camera frame vertically. Prefer
    # to move the box up, never past the user's calibrated top. Do not move
    # the guide in response to live hand motion, which would cause drift.
    cy = max(top + outer_height / 2, min(cy, _FINGERTIP_BOTTOM - height / 2))
    return cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2


def motion_guide(rect):
    """Outer visual margin. Tracking stays active beyond both guide lines."""
    left, top, right, bottom = rect
    extra = (1 / _SCREEN_SHARE - 1) / 2
    dx, dy = (right - left) * extra, (bottom - top) * extra
    return (max(0., left - dx), max(0., top - dy),
            min(1., right + dx), min(1., bottom + dy))


def virtual_screen() -> tuple[int, int, int, int]:
    """Return ``(left, top, width, height)`` of the virtual desktop in pixels."""
    if sys.platform == "win32":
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
    # Remove subpixel roundoff from camera-centre subtraction before rounding
    # an exact half pixel on even-width displays.
    px = left + round(round(max(0.0, min(1.0, x)) * (width - 1), 9))
    py = top + round(round(max(0.0, min(1.0, y)) * (height - 1), 9))
    return (max(left + margin, min(left + width - 1 - margin, int(px))),
            max(top + margin, min(top + height - 1 - margin, int(py))))
