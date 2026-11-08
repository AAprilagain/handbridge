"""Regression checks for modal-dialog input gates and isolated calibration edits."""

from copy import deepcopy

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox
from test_ui import FakeRuntime

from handbridge import ui
from handbridge.settings import AppSettings, SettingsStore


@pytest.fixture
def edge_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    runtime = FakeRuntime()
    window = ui.MainWindow(AppSettings(audio_feedback=False),
                           SettingsStore(tmp_path / "settings.json"), runtime)
    yield window
    window._dirty = False
    runtime.state = "stopped"
    runtime.replay_active = False
    window.close()
    window.deleteLater()
    app.processEvents()


def test_recording_file_dialog_disarms_control_before_opening(edge_window, monkeypatch):
    edge_window.runtime.set_state("controlling")

    def choose_file(*args):
        assert edge_window.runtime.state != "controlling"
        assert edge_window.runtime.calls[-1] == ("control", False)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_file)
    edge_window._toggle_recording()
    assert edge_window.runtime.state == "preview"


def test_cancel_close_confirmation_leaves_control_disarmed(edge_window, monkeypatch):
    edge_window.draft.profiles["default"]["click"] = "right_click"
    edge_window._mark_dirty()
    edge_window.runtime.set_state("controlling")

    def cancel_close(*args):
        assert edge_window.runtime.state != "controlling"
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", cancel_close)
    event = QCloseEvent()
    edge_window.closeEvent(event)
    assert not event.isAccepted()
    assert edge_window.runtime.state == "preview"
    assert edge_window._dirty


def test_calibration_save_does_not_commit_an_unrelated_mapping_draft(edge_window, monkeypatch):
    edge_window.draft.profiles["default"]["click"] = "right_click"
    edge_window._mark_dirty()

    class AcceptedWizard:
        def __init__(self, settings, parent):
            self.settings = deepcopy(settings)
            self.settings.camera_index = 2
            self.settings.calibrated = True

        def exec(self):
            return QDialog.DialogCode.Accepted

        def deleteLater(self):
            pass

    monkeypatch.setattr(ui, "CalibrationWizard", AcceptedWizard)
    edge_window._calibrate()
    assert edge_window.settings.camera_index == 2
    assert edge_window.settings.calibrated
    assert edge_window.settings.profiles["default"]["click"] == "left_click"
    assert edge_window.runtime.applied.profiles["default"]["click"] == "left_click"
    assert edge_window.draft.profiles["default"]["click"] == "right_click"
    assert edge_window._dirty


def test_replay_failure_message_survives_finished_notification(edge_window):
    edge_window.runtime.set_state("error")
    edge_window.runtime.error_occurred.emit("关键点文件中的时间戳无效")
    edge_window.runtime.replay_finished.emit()
    assert "时间戳无效" in edge_window.notice.text()


def test_invalid_replay_header_keeps_the_open_error_visible(edge_window, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("invalid.jsonl", ""))

    def reject_recording(path):
        edge_window.runtime.error_occurred.emit("无法打开回放：文件头无效")

    monkeypatch.setattr(edge_window.runtime, "start_replay", reject_recording)
    edge_window._replay()
    assert "文件头无效" in edge_window.notice.text()
    assert not edge_window.runtime.replay_active


def test_renaming_a_locked_profile_preserves_active_and_draft_selection(edge_window, monkeypatch):
    edge_window.settings.profile_mode = "locked"
    edge_window.settings.locked_profile = "browser"
    edge_window.draft = deepcopy(edge_window.settings)
    edge_window._load_controls()
    edge_window._refresh_profiles("browser")
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("阅读方案", True))
    edge_window._rename_profile()
    assert edge_window.settings.locked_profile == "browser"
    assert edge_window.locked_profile.currentData() == "browser"
    assert edge_window.draft.locked_profile == "阅读方案"
    assert edge_window._dirty
    edge_window.profile_mode.setCurrentIndex(edge_window.profile_mode.findData("auto"))
    edge_window.profile_mode.setCurrentIndex(edge_window.profile_mode.findData("locked"))
    assert edge_window.draft.locked_profile == "阅读方案"
    assert edge_window.settings.locked_profile == "browser"
    edge_window._save()
    assert edge_window.settings.locked_profile == "阅读方案"
    assert edge_window.locked_profile.currentData() == "阅读方案"
