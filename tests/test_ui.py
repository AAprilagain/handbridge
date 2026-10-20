"""Headless UI safety checks; no camera or desktop input is initialized."""

import os
from copy import deepcopy

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from handbridge.calibration import CalibrationWizard
from handbridge.models import GestureEvent, RecognitionResult
from handbridge.settings import AppSettings, SettingsStore
from handbridge.ui import MainWindow


class FakeRuntime(QObject):
    frame_ready = Signal(object)
    status_changed = Signal(str)
    result_ready = Signal(object)
    metrics_changed = Signal(dict)
    profile_changed = Signal(str, str)
    action_performed = Signal(str)
    error_occurred = Signal(str)
    replay_finished = Signal()
    recording_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self.state = "stopped"
        self.replay_active = False
        self.calls = []
        self.applied = None

    def set_state(self, state):
        self.state = state
        self.status_changed.emit(state)

    def start(self):
        self.calls.append("start")
        self.set_state("starting")

    def stop(self):
        self.calls.append("stop")
        self.set_state("stopping")

    def set_control_enabled(self, value):
        self.calls.append(("control", value))
        if self.state in {"preview", "paused", "controlling"}:
            self.set_state("controlling" if value else "preview")

    def pause(self):
        self.set_state("paused")

    def apply_settings(self, settings):
        self.applied = deepcopy(settings)

    def start_recording(self, path):
        self.recording_changed.emit(True)

    def stop_recording(self):
        self.recording_changed.emit(False)

    def start_replay(self, path):
        self.replay_active = True

    def cancel_replay(self):
        self.replay_active = False


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(application, tmp_path):
    runtime = FakeRuntime()
    widget = MainWindow(AppSettings(), SettingsStore(tmp_path / "settings.json"), runtime)
    yield widget
    widget._dirty = False
    runtime.state = "stopped"
    runtime.replay_active = False
    widget.close()
    widget.deleteLater()
    application.processEvents()


def test_camera_failure_never_shows_control_enabled(window):
    window._start()
    assert window.runtime.state == "starting"
    assert not window.control_button.isEnabled()
    window.runtime.set_state("error")
    assert window.start_button.isEnabled()
    assert not window.control_button.isEnabled()
    assert "故障" in window.status_badge.text()


def test_preview_action_feedback_never_arms_or_calls_input(window):
    window.runtime.set_state("preview")
    previous = list(window.runtime.calls)
    window._on_result(RecognitionResult([GestureEvent("click", 1., {"x": .5, "y": .5})],
                                        gesture="click", cursor=(.5, .5)))
    assert "预览" in window.action_label.text()
    assert "左键单击" in window.action_label.text()
    assert window.runtime.calls == previous


def test_practice_and_settings_always_disarm_desktop_control(window):
    window.runtime.set_state("preview")
    window._control()
    assert window.runtime.state == "controlling"
    window._navigate(2)
    assert window.runtime.calls[-1] == ("control", False)
    assert window.runtime.state == "preview"
    window._control()
    assert window.runtime.state == "preview"
    window._navigate(0)
    assert window.runtime.state == "preview"
    window._navigate(3)
    assert window.runtime.calls[-1] == ("control", False)


def test_live_mirror_toggle_preserves_unapplied_mapping_draft(window):
    window.draft.profiles["default"]["click"] = "right_click"
    window._mark_dirty()
    assert window._dirty
    window.mirror_check.setChecked(False)
    assert window.settings.mirror is False
    assert window.runtime.applied.profiles["default"]["click"] == "left_click"
    assert window.draft.profiles["default"]["click"] == "right_click"
    assert window._dirty
    window._save()
    assert window.runtime.applied.profiles["default"]["click"] == "right_click"
    assert not window._dirty


def test_close_waits_for_async_cleanup_without_blocking(window):
    window.runtime.set_state("controlling")
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert window.runtime.calls[-1] == "stop"
    assert window.runtime.state == "stopping"
    window.runtime.state = "stopped"
    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()


def test_practice_consumes_event_coordinates_and_fractional_scroll(window):
    window._navigate(2)
    canvas = window.practice
    window.runtime.result_ready.emit(RecognitionResult(
        [GestureEvent("click", 1, {"x": 0.23, "y": 0.29})], cursor=(0.9, 0.9),
    ))
    assert canvas.clicks == 1
    for index in range(5):
        window.runtime.result_ready.emit(RecognitionResult(
            [GestureEvent("scroll", index + 2, {"amount": 0.3})], cursor=(0.5, 0.5),
        ))
    assert canvas.scroll_total == pytest.approx(1.5)
    assert window.runtime.applied is None


def test_replay_keeps_control_button_disabled(window):
    window.runtime.replay_active = True
    window.runtime.set_state("preview")
    assert not window.control_button.isEnabled()
    window._control()
    assert ("control", True) not in window.runtime.calls


def test_calibration_requires_a_valid_region_and_cancel_preserves_settings(application):
    settings = AppSettings()
    wizard = CalibrationWizard(settings)
    wizard.rect_fields[2].setValue(0.21)
    assert not wizard.rect_page.isComplete()
    wizard.rect_fields[2].setValue(0.8)
    assert wizard.rect_page.isComplete()
    wizard.camera.setCurrentIndex(2)
    wizard.reject()
    assert settings.camera_index == 0
    assert settings.calibrated is False
    wizard.deleteLater()
    application.processEvents()


def test_practice_drag_uses_each_event_position_in_a_coalesced_batch(window):
    window._navigate(2)
    window.runtime.result_ready.emit(RecognitionResult([
        GestureEvent("drag_start", 1, {"x": .23, "y": .55}),
        GestureEvent("drag", 2, {"x": .73, "y": .5}),
        GestureEvent("drag_end", 3, {"x": .73, "y": .5}),
    ], cursor=(.1, .1)))
    assert window.practice.drops == 1
    assert not window.practice.dragging
