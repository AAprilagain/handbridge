"""Run the unmodified HandBridge UI and actions with opt-in, local drag telemetry."""
from __future__ import annotations

import csv
import ctypes as ct
import json
import sys
import time
from ctypes import wintypes as wt
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from handbridge.dpi import fit_movement_rect, to_pixels
from handbridge.hotkey import PauseHotkey
from handbridge.runtime import GestureRuntime
from handbridge.settings import SettingsStore
from handbridge.ui import MainWindow

BASE = Path(__file__).resolve().parents[1] / "recordings" / "desktop_drag"


class QQTarget:
    """Use only the top-level window's process identity and bounds. Never read text."""

    def __init__(self):
        self.user = u = ct.WinDLL("user32")
        self.kernel = k = ct.WinDLL("kernel32")
        u.WindowFromPoint.argtypes = [wt.POINT]
        u.WindowFromPoint.restype = wt.HWND
        u.GetAncestor.argtypes = [wt.HWND, wt.UINT]
        u.GetAncestor.restype = wt.HWND
        u.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
        u.GetWindowRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        u.GetAsyncKeyState.argtypes = [ct.c_int]
        u.GetAsyncKeyState.restype = ct.c_short
        k.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k.OpenProcess.restype = wt.HANDLE
        k.CloseHandle.argtypes = [wt.HANDLE]
        k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
        self.handle = None

    def down(self, key):
        return bool(self.user.GetAsyncKeyState(key) & 0x8000)

    def bounds(self):
        r = wt.RECT()
        if self.handle and self.user.GetWindowRect(self.handle, ct.byref(r)):
            return r.left, r.top, r.right, r.bottom
        return None

    def select(self, point):
        self.handle = None
        if point is None:
            return False
        child = self.user.WindowFromPoint(wt.POINT(*point))
        root = self.user.GetAncestor(child, 2) if child else None
        pid = wt.DWORD()
        if not root or not self.user.GetWindowThreadProcessId(root, ct.byref(pid)):
            return False
        proc = self.kernel.OpenProcess(0x1000, False, pid)
        if not proc:
            return False
        try:
            buf = ct.create_unicode_buffer(32768)
            size = wt.DWORD(len(buf))
            if not self.kernel.QueryFullProcessImageNameW(proc, 0, buf, ct.byref(size)):
                return False
            if Path(buf.value).name.lower() not in {"qq.exe", "qqnt.exe"}:
                return False
        finally:
            self.kernel.CloseHandle(proc)
        self.handle = root
        return True


class DiagnosticRuntime(GestureRuntime):
    """Observe the standard executor after dispatch. Never send or filter an action."""

    def __init__(self, settings):
        super().__init__(settings)
        self.target = QQTarget()
        self.stream = None
        self.status_changed.connect(self.trace_state)
        self.frame_size = None
        self.frame_ready.connect(self.remember_size)

    def remember_size(self, frame):
        self.frame_size = frame.shape[1], frame.shape[0]

    def trace_state(self, state):
        with self._gate:
            if state != "controlling":
                if self.stream:
                    self.stream.close()
                    self.stream = None
                    self.target.handle = None
                    self.stop_recording()
                    print("END", state, flush=True)
                return
            if self.stream or not self._desktop_rect or self._recorder:
                return
            try:
                folder = BASE / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                folder.mkdir(parents=True)
                self.zero = time.perf_counter()
                s = self.settings
                shape = self.frame_size or (640, 480)
                box = fit_movement_rect(s.movement_rect, shape, self._desktop_rect[2:])
                meta = dict(screen=self._desktop_rect, preview=shape, boxes=[box], start=self.zero,
                            pinch_open=s.pinch_open, pinch_close=s.pinch_close,
                            smoothing=s.smoothing, drag_hold=s.drag_hold, mode="standard")
                (folder/"session.json").write_text(json.dumps(meta), encoding="utf-8")
                self.stream = (folder/"trace.csv").open("x", newline="", encoding="utf-8", buffering=1)
                self.rows = csv.writer(self.stream)
                self.rows.writerow(("t", "ms", "gesture", "phase", "posture", "gap", "events", "x",
                                    "y", "os_x", "os_y", "requested", "left", "blocked", "l", "top",
                                    "r", "bottom", "down_x", "down_y"))
                self.start_recording(folder/"hands.jsonl")
                print("RUNNING", folder, flush=True)
            except OSError as exc:
                self.stop()
                self.error_occurred.emit(str(exc))

    def _dispatch(self, session, revision, result, profile_name, timestamp):
        with self._gate:
            super()._dispatch(session, revision, result, profile_name, timestamp)
            if not self.stream or not self._control or session.stop.is_set():
                return
            exe = self._executor
            target = self.target
            point = exe.backend._cursor_point()
            pos = to_pixels(*result.cursor, self._desktop_rect) if result.cursor else None
            down = None
            for event in result.events:
                if event.name == "drag_start":
                    down = to_pixels(event.data["x"], event.data["y"], self._desktop_rect)
                    target.select(down)
            box = target.bounds()
            self.rows.writerow((round(timestamp-self.zero, 4),
                                round((time.perf_counter()-timestamp)*1000, 1),
                                result.gesture, result.pinch_phase, result.posture, result.pinch_ratio,
                                " ".join(e.name for e in result.events), *(pos or ("", "")),
                                *(point or ("", "")), int("left" in exe.held_buttons),
                                int(target.down(1)), 0, *(box or ("",)*4), *(down or ("", ""))))
            if not exe.held_buttons:
                target.handle = None


def main():
    app = QApplication(sys.argv[:1])
    app.setApplicationName("HandBridge")
    app.setOrganizationName("HandBridge")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    store = SettingsStore()
    settings = store.load()
    rt = DiagnosticRuntime(settings)
    window = MainWindow(settings=settings, store=store, runtime=rt)
    window.setWindowTitle("HandBridge · 桌面诊断")
    window.notice.setText("本次桌面控制会在本机记录手部关键点、指针、左键和 QQ 窗口位置。正常操作，F8 停止。")
    hotkey = PauseHotkey(app, window.pause_control)
    if not hotkey.registered:
        window.shortcut_label.setText("F8 停止 · 也可使用浮条暂停")
    stop = QTimer(window)
    stop.timeout.connect(lambda: rt.stop() if rt.state in ("starting", "controlling", "paused")
                         and rt.target.down(0x77) else None)
    stop.start(25)
    window.show()
    window.raise_()
    window.activateWindow()
    print("READY", flush=True)
    try:
        return app.exec()
    finally:
        hotkey.close()
        rt.stop()
        rt._poll_timer.stop()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    raise SystemExit(main())
