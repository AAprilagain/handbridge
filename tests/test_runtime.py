"""Lifecycle and safety tests with synthetic capture and an in-memory backend."""

import copy
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtWidgets import QApplication

from handbridge import runtime as runtime_module
from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.combinations import EGG_LABELS
from handbridge.models import GestureEvent, HandFrame, HandSample, RecognitionResult
from handbridge.recognition import GestureConfig
from handbridge.recording import LandmarkRecorder, read_recording
from handbridge.settings import AppSettings


@pytest.fixture(scope="session")
def qt_app():
    application = QCoreApplication.instance() or QApplication([])
    yield application


def spin_until(predicate, timeout=3):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(.003)
    QCoreApplication.processEvents()
    assert predicate(), "Timed out waiting for the synthetic runtime"


class FakeCapture:
    def __init__(self, opened=True, *, fail_after=None, delay=.003):
        self.opened = opened
        self.fail_after = fail_after
        self.delay = delay
        self.reads = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(self.delay)
        self.reads += 1
        if self.released or self.fail_after is not None and self.reads > self.fail_after:
            return False, None
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeTracker:
    def __init__(self, *, backend, dominant_hand):
        self.dominant_hand = dominant_hand
        self.closed = False
        self.calls = 0

    def process(self, frame, timestamp):
        self.calls += 1
        return HandSample(timestamp, ())

    def close(self):
        self.closed = True


class Script:
    def __init__(self):
        self.pending = deque()
        self.lock = threading.Lock()
        self.consumed = 0
        self.frame_age = None

    def queue(self, *names):
        with self.lock:
            self.pending.extend(names)

    def process(self, sample, *, frame_age=None):
        with self.lock:
            self.frame_age = frame_age
            if not self.pending:
                return RecognitionResult([])
            name = self.pending.popleft()
            self.consumed += 1
        event = GestureEvent(name, sample.timestamp, {"x": .5, "y": .5, "amount": 1})
        return RecognitionResult([event], name)


class SlowBackend(RecordingBackend):
    def click(self, button="left", clicks=1):
        time.sleep(.004)
        super().click(button, clicks)


@dataclass
class Harness:
    runtime: runtime_module.GestureRuntime
    backend: RecordingBackend
    executor: ActionExecutor
    captures: list
    trackers: list
    script: Script

    def start(self):
        self.runtime.start()
        spin_until(lambda: self.runtime.state == "preview")


@pytest.fixture
def make_runtime(qt_app, monkeypatch):
    harnesses = []

    def create(*, backend=None, capture_factory=None, tracker_factory=None):
        captures, trackers = [], []
        script = Script()

        def capture(index):
            result = capture_factory(index) if capture_factory else FakeCapture()
            captures.append(result)
            return result

        def tracker(**kwargs):
            result = tracker_factory(**kwargs) if tracker_factory else FakeTracker(**kwargs)
            trackers.append(result)
            return result

        monkeypatch.setattr(runtime_module, "GestureRecognizer", lambda config: script)
        backend = backend if backend is not None else RecordingBackend()
        executor = ActionExecutor(backend)
        runtime = runtime_module.GestureRuntime(
            AppSettings(show_skeleton=False, mirror=False), capture_factory=capture,
            tracker_factory=tracker, executor=executor, window_provider=lambda: "test editor",
        )
        harness = Harness(runtime, backend, executor, captures, trackers, script)
        harnesses.append(harness)
        return harness

    yield create
    for harness in harnesses:
        harness.runtime.stop()
        spin_until(lambda: harness.runtime._session is None)
        harness.runtime._poll_timer.stop()


def test_desktop_speedup_preserves_active_combos_and_handedness():
    screen = (0, 0, 1920, 1080)
    settings = AppSettings()
    decide = runtime_module._hand_limit
    assert decide(settings, None) == 2
    assert decide(settings, screen) == 1
    assert decide(replace(settings, single_hand_speedup=False), screen) == 2
    for side in ("Left", "Right"):
        assert decide(replace(settings, dominant_hand=side), screen) == 2
    settings.profiles["browser"]["combo_spread"] = "zoom_in"
    assert decide(settings, screen) == 2
    assert decide(replace(settings, combo_enabled=False), screen) == 1
    settings.profiles["browser"]["combo_spread"] = "do_nothing"
    rule = {"enabled": True}
    settings.profiles["default"]["custom_combos"] = [rule]
    assert decide(settings, screen) == 2
    rule["enabled"] = False
    assert decide(settings, screen) == 1


def test_desktop_and_preview_switch_hand_limits_without_reopening_camera(make_runtime):
    class SwitchingTracker(FakeTracker):
        limit = 2

        def set_hand_limit(self, limit):
            changed = limit != self.limit
            self.limit = limit
            return changed

    harness = make_runtime(tracker_factory=SwitchingTracker)
    harness.start()
    tracker = harness.trackers[0]
    assert tracker.limit == 2
    harness.runtime.set_desktop_rect((0, 0, 3840, 2160))
    spin_until(lambda: tracker.limit == 1)
    harness.runtime.set_desktop_rect(None)
    spin_until(lambda: tracker.limit == 2)
    assert len(harness.captures) == len(harness.trackers) == 1


def test_camera_open_failure_reports_error_and_can_retry(make_runtime):
    attempts = 0

    def capture(index):
        nonlocal attempts
        attempts += 1
        return FakeCapture(opened=attempts > 1)

    harness = make_runtime(capture_factory=capture)
    errors, states = [], []
    harness.runtime.error_occurred.connect(errors.append)
    harness.runtime.status_changed.connect(states.append)
    harness.runtime.start()
    spin_until(lambda: harness.runtime.state == "error")
    assert errors and "无法打开摄像头" in errors[-1]
    assert "preview" not in states
    assert harness.captures[0].released
    harness.start()
    assert attempts == 2
    assert not harness.backend.events


def test_stop_during_camera_start_cancels_without_preview_or_error(make_runtime, monkeypatch):
    started = threading.Event()
    camera = FakeCapture(opened=False)

    def open_camera(index, *, cancel, prefer_directshow):
        assert not prefer_directshow
        started.set()
        assert cancel.wait(2)
        return camera

    monkeypatch.setattr(runtime_module, "ProcessCamera", open_camera)
    harness = make_runtime()
    harness.runtime._capture_factory = None
    errors, states = [], []
    harness.runtime.error_occurred.connect(errors.append)
    harness.runtime.status_changed.connect(states.append)
    harness.runtime.start()
    spin_until(started.is_set)
    harness.runtime.stop()
    spin_until(lambda: harness.runtime.state == "stopped")
    assert camera.released and not harness.trackers
    assert not errors and "preview" not in states and not harness.backend.events


def test_camera_open_error_includes_selected_device_and_reasons(make_runtime):
    camera = FakeCapture(opened=False)
    camera.open_error = "MSMF 启动超时（15 秒），DSHOW 设备未打开"
    harness = make_runtime(capture_factory=lambda index: camera)
    errors = []
    harness.runtime.error_occurred.connect(errors.append)
    harness.runtime.start()
    spin_until(lambda: harness.runtime.state == "error")
    assert "摄像头 1" in errors[-1] and camera.open_error in errors[-1]
    assert camera.released and not harness.trackers


def test_tracker_initialization_failure_releases_camera_and_allows_retry(make_runtime):
    attempts = 0

    def tracker(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("synthetic tracker failure")
        return FakeTracker(**kwargs)

    harness = make_runtime(tracker_factory=tracker)
    errors = []
    harness.runtime.error_occurred.connect(errors.append)
    harness.runtime.start()
    spin_until(lambda: harness.runtime.state == "error")
    assert errors == ["synthetic tracker failure"]
    assert harness.captures[0].released
    harness.start()


def test_twenty_start_stop_cycles_have_independent_sessions(make_runtime):
    harness = make_runtime()
    session_numbers = []
    for _ in range(20):
        harness.start()
        session = harness.runtime._session
        session_numbers.append(session.number)
        assert not session.stop.is_set()
        harness.runtime.stop()
        spin_until(lambda: harness.runtime.state == "stopped")
        assert harness.runtime._session is None
        assert not session.thread.is_alive()
        assert not session.capture_thread.is_alive()
    assert session_numbers == list(range(1, 21))
    assert len(harness.captures) == len(harness.trackers) == 20
    assert all(camera.released for camera in harness.captures)
    assert all(tracker.closed for tracker in harness.trackers)
    assert not harness.backend.events


def test_preview_publishes_recognition_without_sending_input(make_runtime):
    harness = make_runtime()
    results = []
    harness.runtime.result_ready.connect(results.append)
    harness.start()
    harness.script.queue("drag_start", "click", "swipe_left", "drag_end")
    spin_until(lambda: sum(len(result.events) for result in results) >= 4)
    assert harness.script.frame_age is None  # Use the same pointer model as replay.
    assert not harness.backend.events
    assert not harness.executor.held_buttons


def test_desktop_bar_routes_input_with_only_thumbnail_video(make_runtime, monkeypatch, tmp_path):
    from handbridge import dpi
    from handbridge.actions import WindowsBackend
    from handbridge.settings import SettingsStore
    from handbridge.ui import MainWindow

    # Use the production Windows backend, replacing only the final native calls.
    calls = []

    class Desktop:
        def SetCursorPos(self, x, y):
            calls.append(("move", x, y))

        def mouse_event(self, flag, x, y, data, extra):
            calls.append(("mouse", flag, data))

        def keyDown(self, key, **kwargs):
            calls.append(("down", key))

        def keyUp(self, key, **kwargs):
            calls.append(("up", key))

    backend = WindowsBackend()
    backend._user32 = backend._api = Desktop()
    monkeypatch.setattr(backend, "_cursor_point", lambda: backend._last)
    monkeypatch.setattr(dpi, "virtual_screen", lambda: (-1600, 0, 3200, 900))
    monkeypatch.setattr(dpi, "screen_pixels", lambda screen: (0, 0, 1600, 900))
    harness = make_runtime(backend=backend)
    runtime = harness.runtime
    settings = copy.deepcopy(runtime.settings)
    settings.audio_feedback = False
    settings.profiles["browser"]["swipe_left"] = "hotkey:alt+left"
    settings.profiles["WPS"]["swipe_left"] = "hotkey:ctrl+s"
    runtime.apply_settings(settings)
    title = ["Example - Edge"]
    runtime._window_provider = lambda: title[0]
    window = MainWindow(settings, SettingsStore(tmp_path / "settings.json"), runtime)
    frames = []
    runtime.frame_ready.connect(frames.append)
    try:
        window.show()
        window.control_button.click()
        spin_until(lambda: runtime.state == "controlling")
        assert window.isMinimized() and frames and not runtime.preview_visible
        spin_until(lambda: not window.camera_overlay.image.isNull())
        assert window.camera_overlay.image.width() == 64
        window.desktop_bar.camera.click()
        assert not runtime.thumbnail_visible and window.camera_overlay.image.isNull()
        window.desktop_bar.camera.click()
        spin_until(lambda: not window.camera_overlay.image.isNull())
        harness.script.queue("move", "click", "scroll", "swipe_left")
        spin_until(lambda: ("up", "alt") in calls)
        assert calls == [("move", 800, 450), ("mouse", 2, 0), ("mouse", 4, 0),
                         ("mouse", 0x0800, 120), ("down", "alt"), ("down", "left"),
                         ("up", "left"), ("up", "alt")]
        frames.clear()
        title[0] = "Document - WPS"
        harness.script.queue("swipe_left", "drag_start")
        spin_until(lambda: calls[-1:] == [("mouse", 2, 0)])
        assert calls[-6:] == [("down", "ctrl"), ("down", "s"), ("up", "s"), ("up", "ctrl"),
                              ("move", 800, 450), ("mouse", 2, 0)]
        assert not frames
        window.desktop_bar.pause.click()
        assert calls[-1] == ("mouse", 4, 0) and not harness.executor.held_buttons
        count = len(calls)
        harness.script.queue("move", "click", "swipe_left")
        spin_until(lambda: harness.script.consumed == 9)
        assert len(calls) == count
        window.desktop_bar.back.click()
        spin_until(lambda: bool(frames))
        assert runtime.state == "preview" and len(calls) == count
    finally:
        runtime.stop()
        spin_until(lambda: runtime._session is None)
        window.close()
        window.deleteLater()


def test_secondary_hand_can_tap_without_interrupting_primary_or_sending_clicks():
    from test_recognition import hand

    recognizer = runtime_module._HandGestures(GestureConfig())
    for i, ratio in enumerate((.8, .1, .1, .1, .8)):
        t = i / 30
        left = replace(hand(t, pinch=ratio, x=.3), handedness="Left")
        right = hand(t, pinch=.8, x=.7)
        result, metrics = recognizer.process(HandFrame(right, (left,)))
        assert [e.name for e in result.events] == ["move"]
        assert result.cursor[0] > .5
    assert metrics["hand_count"] == 2
    assert metrics["handedness"] == "Right"
    assert metrics["hand_gestures"] == {"Left": "click", "Right": "move"}


@pytest.mark.parametrize("move", [False, True])
def test_direct_handover_releases_drag_and_drops_observers_pending_tap(move):
    from test_recognition import hand

    recognizer = runtime_module._HandGestures(GestureConfig())
    for i in range(14):
        t = i * .05
        dx = max(0, i - 11) * .012 if move else 0.
        right = hand(t, pinch=.8 if i == 0 else .1, x=.5 + dx)
        left = replace(hand(t, pinch=.8 if i < 10 else .1), handedness="Left")
        result, _ = recognizer.process(HandFrame(right, (left,)))
    if move:
        assert result.gesture == "drag"
    else:
        assert result.pinch_phase == "ready" and not result.events
    for t in (.70, .75):
        left = replace(hand(t, pinch=.8), handedness="Left")
        result, metrics = recognizer.process(HandFrame(left))
        expected = ["drag_end", "move"] if move and t == .70 else ["move"]
        assert [e.name for e in result.events] == expected
        assert metrics["handedness"] == "Left"


def test_missing_selected_hand_still_reports_visible_hand_without_actions():
    from test_recognition import hand

    recognizer = runtime_module._HandGestures(GestureConfig())
    result, metrics = recognizer.process(HandFrame(HandSample(0, ()), (hand(0),)))
    assert metrics["hand_count"] == 1 and metrics["hand_detected"]
    assert metrics["handedness"] == "Unknown"
    assert metrics["hand_gestures"] == {"Right": "move"}
    assert result.cursor is None and not result.events


def test_preview_wakes_ui_without_waiting_for_timer(make_runtime):
    harness = make_runtime()
    runtime = harness.runtime
    runtime._poll_timer.stop()
    threads = []
    runtime.frame_ready.connect(lambda frame: threads.append(threading.get_ident()))
    try:
        harness.start()
        spin_until(lambda: len(threads) >= 3)
        assert set(threads) == {threading.get_ident()}
        assert not harness.backend.events
    finally:
        runtime._poll_timer.start()


def test_live_capture_maps_camera_box_to_one_screen_at_a_time(make_runtime, monkeypatch):
    from test_recognition import hand

    from handbridge.actions import WindowsBackend
    from handbridge.recognition import GestureRecognizer

    class Pointer(FakeTracker):
        tip = (.5, .311)

        def process(self, frame, timestamp):
            x, y = self.tip
            return hand(timestamp, x=x+.064, y=y+.312, pinch=.8)

    class Desktop:
        point = None

        def SetCursorPos(self, x, y):
            self.point = x, y

    backend = WindowsBackend()
    desktop = Desktop()
    backend._user32 = desktop
    monkeypatch.setattr(backend, "_cursor_point", lambda: desktop.point)
    harness = make_runtime(backend=backend, tracker_factory=Pointer)
    monkeypatch.setattr(runtime_module, "GestureRecognizer", GestureRecognizer)
    harness.start()
    runtime = harness.runtime
    runtime.set_desktop_rect((0, 0, 3840, 2160))
    runtime.set_control_enabled(True)
    spin_until(lambda: desktop.point == (1920, 1080))
    # A 4:3 camera leaves half the frame below the 16:9 guide for the palm.
    # At 6% of the camera box the 16:9 long-axis gain is 1/4. The
    # unmodified 1.2% border keeps absolute edge pixels addressable.
    harness.trackers[0].tip = (.248 + .06 * .504, .311)
    spin_until(lambda: abs(desktop.point[0] - 92) <= 2)
    harness.trackers[0].tip = (.752, .50)
    spin_until(lambda: desktop.point == (3839, 2159))
    runtime.set_desktop_rect((-1920, 0, 1920, 1080))
    spin_until(lambda: desktop.point == (-1, 1079))
    harness.trackers[0].tip = (.248, .122)
    spin_until(lambda: desktop.point == (-1920, 0))


def test_switch_monitor_ends_drag_without_reopening_camera(make_runtime):
    harness = make_runtime()
    runtime = harness.runtime
    harness.start()
    runtime.set_desktop_rect((0, 0, 3840, 2160))
    runtime.set_control_enabled(True)
    harness.script.queue("drag_start")
    spin_until(lambda: "left" in harness.executor.held_buttons)
    revision = runtime._revision
    runtime.set_desktop_rect((0, 0, 3840, 2160))
    assert runtime._revision == revision and harness.executor.held_buttons
    runtime.set_desktop_rect((-1920, 0, 1920, 1080))
    assert not harness.executor.held_buttons and runtime._revision != revision
    assert len(harness.captures) == 1 and runtime.state == "controlling"
    assert runtime.settings.movement_rect == AppSettings().movement_rect


def test_configuration_reused_until_control_or_settings_change(make_runtime):
    runtime = make_runtime().runtime
    _, revision, config = runtime._configuration()
    assert config.fast_tap
    assert runtime._configuration(revision) is None
    settings = copy.deepcopy(runtime.settings)
    settings.fast_tap = False
    runtime.apply_settings(settings)
    _, next_revision, changed = runtime._configuration(revision)
    assert not changed.fast_tap and config.fast_tap
    assert runtime._configuration(next_revision) is None
    runtime.pause()
    assert runtime._configuration(next_revision) is not None


@pytest.mark.parametrize("operation", ["pause", "stop", "apply_settings", "disable_control"])
def test_pausing_stopping_or_changing_profile_releases_drag(make_runtime, operation):
    harness = make_runtime()
    harness.start()
    harness.runtime.set_control_enabled(True)
    harness.script.queue("drag_start")
    spin_until(lambda: "left" in harness.executor.held_buttons)
    if operation == "apply_settings":
        settings = copy.deepcopy(harness.runtime.settings)
        settings.profile_mode, settings.locked_profile = "locked", "browser"
        harness.runtime.apply_settings(settings)
    elif operation == "disable_control":
        harness.runtime.set_control_enabled(False)
    else:
        getattr(harness.runtime, operation)()
    assert not harness.executor.held_buttons
    assert harness.backend.events[-1] == ("mouse_up", "left")
    count = len(harness.backend.events)
    if operation != "stop":
        harness.script.queue("click", "drag_start")
        spin_until(lambda: harness.script.consumed >= 3)
        assert len(harness.backend.events) == count
        assert not harness.captures[-1].released


@pytest.mark.parametrize("stage", ["prepare", "pinch", "ready", "drag"])
def test_pause_replaces_real_recognizer_and_drops_locked_position(make_runtime, monkeypatch, stage):
    from test_recognition import bending_hand, drag_motion

    from handbridge.recognition import GestureRecognizer

    current = [bending_hand(0, .8)]
    instances = []

    class LandmarkTracker(FakeTracker):
        def process(self, frame, timestamp):
            return current[0]

    harness = make_runtime(tracker_factory=LandmarkTracker)

    def create(config):
        recognizer = GestureRecognizer(config)
        instances.append(recognizer)
        return recognizer

    monkeypatch.setattr(runtime_module, "GestureRecognizer", create)
    harness.start()
    before = len(instances)
    harness.runtime.set_control_enabled(True)
    spin_until(lambda: len(instances) > before)
    spin_until(lambda: instances[-1]._last_move is not None)
    current[0] = bending_hand(.03, .5, .01)
    spin_until(lambda: instances[-1]._prepare_cursor is not None)
    if stage != "prepare":
        current[0] = bending_hand(.06, .1, .02)
        spin_until(lambda: instances[-1]._pinch_cursor is not None)
    if stage in {"ready", "drag"}:
        for sample in drag_motion(.06)[:3 if stage == "ready" else 4]:
            current[0] = sample
            spin_until(lambda: instances[-1]._last_timestamp == current[0].timestamp)
    if stage == "drag":
        spin_until(lambda: "left" in harness.executor.held_buttons)
    else:
        assert not harness.executor.held_buttons
    before = len(instances)
    harness.runtime.pause()
    spin_until(lambda: len(instances) > before)
    assert instances[-1]._prepare_cursor is None
    assert not harness.executor.held_buttons
    assert not any(event[0] == "click" for event in harness.backend.events)
    if stage == "drag":
        assert harness.backend.events[-1] == ("mouse_up", "left")
    else:
        assert not any(e[0] in {"mouse_down", "mouse_up"} for e in harness.backend.events)


def test_two_hand_shortcut_only_runs_once_while_control_is_enabled(make_runtime, monkeypatch):
    from test_recognition import hand

    from handbridge.recognition import GestureRecognizer

    class DualTracker(FakeTracker):
        def process(self, frame, timestamp):
            self.calls += 1
            t = self.calls / 30
            left = replace(hand(t, "open", x=.3), handedness="Left")
            return HandFrame(hand(t, "fist", x=.7), (left,))

    harness = make_runtime(tracker_factory=DualTracker)
    monkeypatch.setattr(runtime_module, "GestureRecognizer", GestureRecognizer)
    runtime = harness.runtime
    settings = copy.deepcopy(runtime.settings)
    settings.profile_mode = "locked"
    settings.profiles["default"]["combo_left_open"] = "hotkey:ctrl+shift+s"
    runtime.apply_settings(settings)
    detected, actions = [], []
    runtime.result_ready.connect(lambda result: detected.extend(e.name for e in result.events))
    runtime.action_performed.connect(actions.append)
    harness.start()
    spin_until(lambda: detected)
    assert detected == ["combo_left_open"] and not harness.backend.events
    runtime.set_control_enabled(True)
    spin_until(lambda: actions)
    target = harness.trackers[0].calls + 30
    spin_until(lambda: harness.trackers[0].calls >= target)
    runtime.pause()
    spin_until(lambda: len(detected) >= 3)
    assert detected == ["combo_left_open"] * 3
    assert actions == ["左手张掌 ＋ 右手握拳 → CTRL+SHIFT+S"]
    assert harness.backend.events == [
        ("key_down", "ctrl"), ("key_down", "shift"), ("key_down", "s"),
        ("key_up", "s"), ("key_up", "shift"), ("key_up", "ctrl"),
    ]
    assert not harness.executor.held_keys


def test_custom_profile_live_and_replay_use_same_rules_but_only_live_sends_keys(
        make_runtime, monkeypatch, tmp_path):
    from test_custom_combos import A, B, frame, rule

    from handbridge.recognition import GestureRecognizer

    class DualTracker(FakeTracker):
        def process(self, image, timestamp):
            self.calls += 1
            return frame(self.calls / 30, A if self.calls % 30 < 15 else B)

    harness = make_runtime(tracker_factory=DualTracker)
    monkeypatch.setattr(runtime_module, "GestureRecognizer", GestureRecognizer)
    runtime = harness.runtime
    settings = copy.deepcopy(runtime.settings)
    settings.profile_mode, settings.locked_profile = "locked", "browser"
    settings.profiles["browser"]["custom_combos"] = [rule(A, B, cooldown=10)]
    runtime.apply_settings(settings)
    labels = []
    runtime.action_performed.connect(labels.append)
    harness.start()
    runtime.set_control_enabled(True)
    spin_until(lambda: labels)
    runtime.stop()
    spin_until(lambda: runtime.state == "stopped")
    assert labels == ["保存 → CTRL+S"]
    expected = [("key_down", "ctrl"), ("key_down", "s"), ("key_up", "s"), ("key_up", "ctrl")]
    assert harness.backend.events == expected
    path = tmp_path / "poses.jsonl"
    recorder = LandmarkRecorder(path)
    for t, pose in [(0, A), (.2, A), (.3, B), (.5, B)]:
        pair = frame(t, pose)
        recorder.write(pair.primary, RecognitionResult([]), pair.others)
    recorder.close()
    replayed = []
    runtime.result_ready.connect(lambda result: replayed.extend(result.events))
    runtime.start_replay(path)
    spin_until(lambda: runtime.state == "preview")
    runtime.set_control_enabled(True)
    spin_until(lambda: runtime.state == "stopped")
    assert replayed == [GestureEvent("custom_combo", .5, {"name": "保存"})]
    assert harness.backend.events == expected


def test_saved_advanced_setting_reaches_real_swipe_and_action_backend(make_runtime, monkeypatch):
    from test_recognition import hand

    from handbridge.recognition import GestureRecognizer

    current = [hand(0, "open")]
    instances = []

    class LandmarkTracker(FakeTracker):
        def process(self, frame, timestamp):
            return current[0]

    harness = make_runtime(tracker_factory=LandmarkTracker)

    def create(config):
        recognizer = GestureRecognizer(config)
        instances.append(recognizer)
        return recognizer

    monkeypatch.setattr(runtime_module, "GestureRecognizer", create)
    settings = copy.deepcopy(harness.runtime.settings)
    settings.advanced_gestures = True
    settings.profile_mode = "locked"
    settings.profiles["default"]["swipe_right"] = "hotkey_right"
    harness.runtime.apply_settings(settings)
    harness.start()
    before = len(instances)
    harness.runtime.set_control_enabled(True)
    spin_until(lambda: len(instances) > before and instances[-1]._last_timestamp == 0)
    for frame in range(1, 22):
        t = frame / 30
        current[0] = hand(t, "open", x=.5 + min(.115, max(0, t - .2) * .46))
        spin_until(lambda: instances[-1]._last_timestamp == t)
    assert harness.backend.events == [("key_down", "right"), ("key_up", "right")]
    assert instances[-1].config.advanced_gestures


@pytest.mark.parametrize("source,target,event,action,key,bridge", [
    ("thumbs_up", "open", "fist_open", "press_f", "f", "two_finger_scroll"),
    ("open", "thumbs_up", "open_fist", "press_esc", "esc", "pointer"),
])
def test_open_close_flows_reach_configured_action_backend(make_runtime, monkeypatch, source,
                                                        target, event, action, key, bridge):
    from test_recognition import hand

    from handbridge.recognition import GestureRecognizer

    current = [hand(0, source)]
    instances = []

    class LandmarkTracker(FakeTracker):
        def process(self, frame, timestamp):
            return current[0]

    harness = make_runtime(tracker_factory=LandmarkTracker)

    def create(config):
        recognizer = GestureRecognizer(config)
        instances.append(recognizer)
        return recognizer

    monkeypatch.setattr(runtime_module, "GestureRecognizer", create)
    settings = copy.deepcopy(harness.runtime.settings)
    settings.advanced_gestures = True
    settings.profile_mode = "locked"
    settings.profiles["default"][event] = action
    harness.runtime.apply_settings(settings)
    harness.start()
    before = len(instances)
    harness.runtime.set_control_enabled(True)
    spin_until(lambda: len(instances) > before and instances[-1]._last_timestamp == 0)
    for t, pose in [(.13, source), (.20, bridge), (.27, bridge), (.35, target),
                    (.50, target), (.60, target)]:
        current[0] = hand(t, pose)
        spin_until(lambda: instances[-1]._last_timestamp == t)
    assert harness.backend.events == [("key_down", key), ("key_up", key)]


def test_stop_returns_before_worker_finishes_and_event_loop_stays_responsive(make_runtime):
    harness = make_runtime(capture_factory=lambda index: FakeCapture(delay=.05))
    harness.start()
    started = time.perf_counter()
    harness.runtime.stop()
    assert time.perf_counter() - started < .04
    responsive = []
    QTimer.singleShot(0, lambda: responsive.append(True))
    spin_until(lambda: bool(responsive))
    spin_until(lambda: harness.runtime.state == "stopped")


def test_camera_disconnect_reports_error_and_releases_pressed_input(make_runtime):
    harness = make_runtime(capture_factory=lambda index: FakeCapture(fail_after=100))
    errors = []
    harness.runtime.error_occurred.connect(errors.append)
    harness.start()
    harness.runtime.set_control_enabled(True)
    harness.script.queue("drag_start")
    spin_until(lambda: "left" in harness.executor.held_buttons)
    spin_until(lambda: harness.runtime.state == "error")
    assert not harness.executor.held_buttons
    assert ("mouse_up", "left") in harness.backend.events
    assert errors and "连续读取失败" in errors[-1]


def test_easter_eggs_reach_preview_without_dispatching_desktop_input(make_runtime, monkeypatch):
    harness = make_runtime()
    observed, dispatched = [], []
    execute = harness.executor.execute

    def record(event, *args):
        dispatched.append(event.name)
        return execute(event, *args)

    monkeypatch.setattr(harness.executor, "execute", record)
    harness.runtime.result_ready.connect(lambda r: observed.extend(e.name for e in r.events))
    harness.start()
    harness.runtime.set_control_enabled(True)
    harness.script.queue(*EGG_LABELS)
    spin_until(lambda: len(observed) == len(EGG_LABELS))
    assert observed == list(EGG_LABELS)
    assert not dispatched and not harness.backend.events
    harness.script.queue("click")
    spin_until(lambda: "click" in observed)
    assert dispatched == ["click"]
    assert harness.backend.events[-1] == ("click", "left", 1)


def test_slow_backend_and_delayed_ui_poll_preserve_all_discrete_events(make_runtime):
    harness = make_runtime(backend=SlowBackend())
    harness.start()
    harness.runtime.set_control_enabled(True)
    results = []
    harness.runtime.result_ready.connect(results.append)
    harness.runtime._poll_timer.stop()
    harness.script.queue(*(["click"] * 40), "drag_start", "drag_end")
    deadline = time.perf_counter() + 3
    while time.perf_counter() < deadline:
        # Deliberately withhold UI polling: only preview frames may coalesce.
        if len(harness.backend.events) == 42:
            break
        time.sleep(.005)
    assert harness.backend.events.count(("click", "left", 1)) == 40
    assert harness.backend.events[-2:] == [("mouse_down", "left"), ("mouse_up", "left")]
    harness.runtime._poll()
    assert len(results) == 1
    assert [event.name for event in results[0].events].count("click") == 40
    assert [event.name for event in results[0].events][-2:] == ["drag_start", "drag_end"]
    assert not harness.executor.held_buttons
    harness.runtime._poll_timer.start()


def test_replay_never_enables_desktop_control(make_runtime, tmp_path):
    path = tmp_path / "replay.jsonl"
    recorder = LandmarkRecorder(path)
    for timestamp in (0, .15, .3):
        recorder.write(HandSample(timestamp, ()), RecognitionResult([]))
    recorder.close()
    harness = make_runtime()
    finished = []
    harness.runtime.replay_finished.connect(lambda: finished.append(True))
    harness.script.queue("drag_start", "click", "drag_end")
    harness.runtime.start_replay(path)
    spin_until(lambda: harness.runtime.state == "preview")
    assert harness.runtime.replay_active
    harness.runtime.set_control_enabled(True)
    assert not harness.runtime._control
    assert harness.runtime.state == "preview"
    spin_until(lambda: bool(finished))
    assert harness.script.frame_age is None
    assert harness.runtime.state == "stopped"
    assert not harness.backend.events
    assert not harness.captures


def test_corrupt_replay_is_rejected_without_starting_session(make_runtime, tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("not JSON", encoding="utf-8")
    harness = make_runtime()
    errors = []
    harness.runtime.error_occurred.connect(errors.append)
    harness.runtime.start_replay(path)
    assert errors and "无法打开回放" in errors[-1]
    assert harness.runtime.state == "stopped"
    assert harness.runtime._session is None
    assert not harness.backend.events


def test_recording_lifecycle_saves_only_keypoints_and_closes_on_stop(make_runtime, tmp_path):
    harness = make_runtime()
    harness.start()
    path = tmp_path / "session.jsonl"
    changes = []
    harness.runtime.recording_changed.connect(changes.append)
    harness.runtime.start_recording(path)
    harness.script.queue("click")
    spin_until(lambda: harness.script.consumed == 1)
    harness.runtime.stop()
    spin_until(lambda: harness.runtime.state == "stopped")
    samples = list(read_recording(path))
    assert samples and all(not sample.landmarks for sample in samples)
    assert changes == [True, False]
    assert harness.runtime._recorder is None
    assert not harness.backend.events
