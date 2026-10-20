"""A full disk must not prevent recording cleanup or stop completion."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.runtime import GestureRuntime
from handbridge.settings import AppSettings


def test_recording_flush_failure_does_not_trap_runtime_stop():
    application = QApplication.instance() or QApplication([])
    runtime = GestureRuntime(AppSettings(), executor=ActionExecutor(RecordingBackend()))
    failures = []
    runtime.error_occurred.connect(failures.append)

    class FullDiskRecorder:
        def close(self):
            raise OSError("disk full")

    runtime._recorder = FullDiskRecorder()
    runtime.stop()
    assert runtime.state == "stopped"
    assert runtime._recorder is None
    assert failures and "录制文件写入失败" in failures[0]
    runtime._poll_timer.stop()
    runtime.deleteLater()
    application.processEvents()
