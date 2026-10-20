"""Exercise a stalled reader without a camera or native input calls."""

import os
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.models import GestureEvent, HandSample
from handbridge.runtime import GestureRuntime
from handbridge.settings import AppSettings


class OneFrameThenBlocked:
    """The finally block in every test explicitly unblocks this fake driver."""

    def __init__(self):
        self.unblock = threading.Event()
        self.blocked = threading.Event()
        self.sent_at = None
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.sent_at is None:
            self.sent_at = time.perf_counter()
            return True, np.zeros((32, 48, 3), dtype=np.uint8)
        self.blocked.set()
        self.unblock.wait()
        return False, None

    def release(self):
        self.released = True


class EmptyTracker:
    def __init__(self, **kwargs):
        self.dominant_hand = kwargs["dominant_hand"]
        self.closed = False

    def process(self, frame, timestamp):
        return HandSample(timestamp, ())

    def close(self):
        self.closed = True


def spin_until(predicate, timeout=3):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(.003)
    assert predicate(), "Synthetic stalled-reader operation did not finish"


@pytest.fixture
def stalled_runtime():
    application = QCoreApplication.instance() or QApplication([])
    camera = OneFrameThenBlocked()
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    runtime = GestureRuntime(
        AppSettings(mirror=False, show_skeleton=False),
        capture_factory=lambda index: camera, tracker_factory=EmptyTracker,
        executor=executor, window_provider=lambda: "synthetic test editor",
    )
    try:
        runtime.start()
        spin_until(lambda: runtime.state == "preview")
        assert camera.blocked.wait(.5)
        runtime.set_control_enabled(True)
        # Seed the held-input state from a preceding drag without requiring a
        # second camera frame; the watchdog must release any outstanding input.
        with runtime._gate:
            executor.execute(GestureEvent("drag_start", time.perf_counter(), {"x": .5, "y": .5}),
                             runtime.settings.profiles["default"])
        assert executor.held_buttons == {"left"}
        yield runtime, camera, backend, executor
    finally:
        # Unblock before joining even if an assertion fails, so this fake cannot
        # leave daemon readers behind or obscure a lock-order regression.
        camera.unblock.set()
        runtime.stop()
        spin_until(lambda: runtime._session is None)
        runtime._poll_timer.stop()
        assert camera.released
        assert application is QCoreApplication.instance()


def test_frame_stall_pauses_control_and_releases_drag(stalled_runtime):
    runtime, camera, backend, executor = stalled_runtime
    messages = []
    runtime.action_performed.connect(messages.append)
    spin_until(lambda: runtime.state == "paused")
    assert time.perf_counter() - camera.sent_at >= .75
    assert not runtime._control
    assert not executor.held_buttons
    button_events = [event for event in backend.events if event[0].startswith("mouse_")]
    assert button_events == [("mouse_down", "left"), ("mouse_up", "left")]
    assert not camera.released  # Pausing retains the live preview session.
    spin_until(lambda: "画面停滞，已自动暂停控制" in messages)


def test_watchdog_does_not_hold_frame_condition_while_waiting_for_input_gate(stalled_runtime):
    runtime, camera, _, _ = stalled_runtime
    session = runtime._session
    # Hold the input gate until the no-frame watchdog reaches its release path.
    # A condition->gate inversion would retain session.condition at this point.
    with runtime._gate:
        deadline = camera.sent_at + 1.1
        while time.perf_counter() < deadline:
            time.sleep(.005)
        assert session.thread.is_alive()
        acquired = session.condition.acquire(blocking=False)
        try:
            assert acquired, "Watchdog retained the frame condition while awaiting the input gate"
        finally:
            if acquired:
                session.condition.release()
    stopped = threading.Event()

    def request_stop():
        runtime.stop()
        stopped.set()

    stopper = threading.Thread(target=request_stop, daemon=True)
    stopper.start()
    try:
        spin_until(stopped.is_set)
        assert not runtime._control
    finally:
        camera.unblock.set()
        stopper.join(1)
    assert not stopper.is_alive()
