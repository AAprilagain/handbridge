"""Tie a Windows console launch to the lifetime of its own Qt session."""

import ctypes
import threading

from PySide6.QtCore import QCoreApplication, QObject, Qt, QTimer, Signal, Slot


class ConsoleSession(QObject):
    closing = Signal()

    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime
        self.finished = threading.Event()
        self.stopping = False
        self.closing.connect(self._stop, Qt.ConnectionType.QueuedConnection)
        self.runtime.status_changed.connect(self._state)
        # Windows runs this on a separate thread. Returning immediately on a
        # window close would terminate the process before Qt releases inputs.
        callback = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
        self.handler = callback(self._handle)
        self.register = ctypes.windll.kernel32.SetConsoleCtrlHandler
        self.register.argtypes = [callback, ctypes.c_int]
        self.register.restype = ctypes.c_int
        if not self.register(self.handler, True):
            raise ctypes.WinError()

    def _handle(self, event):
        if event not in (0, 1, 2, 5, 6):  # Ctrl+C, Break, Close, Logoff, Shutdown
            return False
        self.closing.emit()
        self.finished.wait(4)
        return True

    @Slot()
    def minimize(self):
        # Only the attached native console, never another foreground terminal.
        from ctypes import wintypes

        kernel, user = ctypes.windll.kernel32, ctypes.windll.user32
        kernel.GetConsoleWindow.restype = wintypes.HWND
        hwnd = kernel.GetConsoleWindow()
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        user.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
        if hwnd and user.IsWindowVisible(hwnd):
            user.ShowWindowAsync(hwnd, 7)  # SW_SHOWMINNOACTIVE

    @Slot()
    def _stop(self):
        if self.stopping:
            return
        self.stopping = True
        # The console is closing, so a modal save prompt cannot be answered.
        # Never commit a partial draft. Normal GUI closes retain the prompt.
        self.runtime.stop()
        self._state(self.runtime.state)
        QTimer.singleShot(3000, self._exit)

    @Slot(str)
    def _state(self, state):
        if self.stopping and state in {"stopped", "error"}:
            self._exit()

    @Slot()
    def _exit(self):
        QCoreApplication.exit(0)

    def close(self):
        self.register(self.handler, False)
        self.finished.set()
