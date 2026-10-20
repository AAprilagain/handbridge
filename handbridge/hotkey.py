"""A native Windows pause hotkey that works while another application has focus."""

import sys

from PySide6.QtCore import QAbstractNativeEventFilter


class PauseHotkey(QAbstractNativeEventFilter):
    identifier = 0x4842

    def __init__(self, app, callback):
        super().__init__()
        self.app = app
        self.callback = callback
        self.registered = False
        if sys.platform == "win32":
            import ctypes

            # MOD_NOREPEAT | MOD_CONTROL | MOD_ALT, VK_SPACE.
            self.registered = bool(ctypes.windll.user32.RegisterHotKey(
                None, self.identifier, 0x4000 | 0x0002 | 0x0001, 0x20
            ))
            if self.registered:
                app.installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        if sys.platform == "win32":
            from ctypes.wintypes import MSG

            msg = MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam == self.identifier:
                self.callback()
                return True, 0
        return False, 0

    def close(self):
        if self.registered:
            import ctypes

            ctypes.windll.user32.UnregisterHotKey(None, self.identifier)
            self.app.removeNativeEventFilter(self)
            self.registered = False
