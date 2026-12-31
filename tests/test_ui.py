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
    thumbnail_ready = Signal(object)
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

    def set_desktop_rect(self, rect):
        self.desktop_rect = rect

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


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_practice_click_stays_on_target_while_fingers_bend(application, fps):
    from test_recognition import bending_hand

    from handbridge.practice import PracticeCanvas
    from handbridge.recognition import GestureConfig, GestureRecognizer

    canvas = PracticeCanvas()
    canvas.resize(800, 500)
    try:
        # Place the extended index at the practice target (0.23, 0.29).
        recognizer = GestureRecognizer(GestureConfig(smoothing=1))
        for frame, ratio, bend in [(0, .8, 0), (1, .5, .01), (2, .1, .04),
                                    (3, .1, .065), (4, .8, .065), (5, .8, .065)]:
            sample = bending_hand(frame / fps, ratio, bend, x=.402, y=.6008)
            result = recognizer.process(sample)
            canvas.apply_result(result)
            if frame == 3:
                # Reference only: the previous unfiltered last-closed-midpoint
                # rule would miss this target. This is not a real-user benchmark.
                thumb, index = sample.landmarks[4], sample.landmarks[8]
                old_x, old_y = recognizer._map((thumb.x + index.x) / 2,
                                              (thumb.y + index.y) / 2)
                assert abs(old_x - .23) * 800 + abs(old_y - .29) * 500 > 72
        assert canvas.clicks == 1
        assert canvas.cursor == pytest.approx((.23, .29))
    finally:
        canvas.close()


def test_advanced_gestures_are_explicitly_enabled_and_saved(window):
    assert not window.setting_advanced.isChecked()
    window.setting_advanced.setChecked(True)
    assert window.draft.advanced_gestures
    assert window._save()
    assert window.runtime.applied.advanced_gestures
    assert window.store.load().advanced_gestures


def test_response_defaults_and_custom_confirmation_settings_are_saved(window):
    assert window.setting_fast_tap.isChecked()
    assert window.spin_fields["scroll_hold"].value() == .15
    assert window.spin_fields["drag_hold"].value() == .50
    window.setting_fast_tap.setChecked(False)
    window.spin_fields["scroll_hold"].setValue(.20)
    window.spin_fields["drag_hold"].setValue(.65)
    assert window._save()
    saved = window.store.load()
    assert not saved.fast_tap and not window.runtime.applied.fast_tap
    assert (saved.scroll_hold, saved.drag_hold) == (.20, .65)


def test_pointer_algorithm_and_single_hand_speedup_can_be_disabled_separately(window):
    assert window.setting_adaptive.isChecked() and window.setting_single.isChecked()
    window.setting_adaptive.setChecked(False)
    assert window._save()
    assert not window.store.load().adaptive_pointer
    assert window.runtime.applied.single_hand_speedup
    window.setting_adaptive.setChecked(True)
    window.setting_single.setChecked(False)
    assert window._save()
    assert window.runtime.applied.adaptive_pointer
    assert not window.store.load().single_hand_speedup


def test_dashboard_distinguishes_control_hand_and_resets_missing_side(window):
    window._on_metrics({"hand_count": 2, "handedness": "Right",
                        "hand_gestures": {"Left": "open", "Right": "fist"}})
    left, right = window.hand_labels["Left"], window.hand_labels["Right"]
    assert "左手" in left.text() and "张掌" in left.text() and "操作手" not in left.text()
    assert "右手" in right.text() and "握拳" in right.text() and "操作手" in right.text()
    window._on_metrics({"hand_count": 1, "handedness": "Left", "hand_gestures": {"Left": "move"}})
    assert "未检测" in right.text() and "操作手" in left.text()
    window._on_status("stopped")
    assert "操作手" not in left.text() and "等待" in window.hand_metric.text()


def test_dual_mapping_edits_are_drafts_and_zoom_preserves_custom_action(window):
    window.mapping_tabs.button(1).click()
    assert window.mapping_table.rowCount() == 6
    assert window.setting_combo.isChecked()
    spread = window.mapping_table.cellWidget(2, 1)
    spread.setCurrentIndex(spread.findData("press_space"))
    window.zoom_button.click()
    draft = window.draft.profiles["default"]
    assert draft["combo_spread"] == "press_space" and draft["combo_together"] == "zoom_out"
    assert window.settings.profiles["default"]["combo_together"] == "do_nothing"
    window.setting_combo.setChecked(False)
    window._revert()
    assert window.setting_combo.isChecked()
    window.zoom_button.click()
    window.spin_fields["combo_hold"].setValue(.25)
    assert window._save()
    saved = window.store.load()
    assert saved.combo_hold == .25 and saved.profiles["default"]["combo_spread"] == "zoom_in"
    assert saved.profiles["browser"]["combo_spread"] == "do_nothing"
    window.mapping_tabs.button(0).click()
    assert window.setting_combo.isHidden()


def test_coalesced_combination_feedback_and_practice_zoom_are_local(window):
    window._navigate(2)
    window._on_result(RecognitionResult([GestureEvent("combo_spread", 1.)], "combo_palms"))
    assert window.gesture_source.text() == "双手组合"
    assert "分开" in window.gesture_label.text() and "未配置" in window.gesture_label.text()
    assert window.practice.zoom == 110
    window._on_result(RecognitionResult([], "combo_palms"))
    assert window.practice.zoom == 110
    window._on_result(RecognitionResult([GestureEvent("combo_together", 2.)], "combo_together"))
    assert window.practice.zoom == 100
    assert ("control", True) not in window.runtime.calls


def test_custom_combination_editor_record_reorder_save_and_remove(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    from handbridge.combo_editor import ComboEditor

    window._navigate(1)
    window.mapping_tabs.button(2).click()
    assert not window.add_combo_button.isHidden() and window.mapping_table.isHidden()
    window.show()

    def create(editor):
        editor.show()
        QApplication.processEvents()
        editor.name.setText("放映")
        editor.record.click()
        QTest.keyClick(editor.hotkey, Qt.Key.Key_F5, Qt.KeyboardModifier.ShiftModifier)
        assert editor.hotkey.text() == "shift+f5"
        editor.add_step.click()
        editor.table.cellWidget(1, 3).setValue(.45)
        editor._change(1, -1)
        editor.add_step.click()
        editor._change(2, 0)
        editor.timeout.setValue(1.25)
        editor.cooldown.setValue(.80)
        editor.done_button.click()
        return editor.result()

    monkeypatch.setattr(ComboEditor, "exec", create)
    window.add_combo_button.click()
    page = window.custom_page
    assert window._dirty and page.table.rowCount() == 1
    assert "custom_combos" not in window.settings.profiles["default"]
    assert window._save()
    saved = window.store.load()
    assert saved == window.runtime.applied
    rule = saved.profiles["default"]["custom_combos"][0]
    assert rule["steps"] == [{"left": "open", "right": "pointer", "hold": .45},
                             {"left": "fist", "right": "pointer", "hold": .25}]
    assert (rule["timeout"], rule["cooldown"]) == (1.25, .8)
    assert "custom_combos" not in saved.profiles["browser"]

    def edit(editor):
        editor.enabled.setChecked(False)
        editor.hotkey.setText("ctrl+shift+p")
        editor.accept()
        return editor.result()

    monkeypatch.setattr(ComboEditor, "exec", edit)
    page.edit(0)
    assert not page.rules[0]["enabled"] and page.rules[0]["hotkey"] == "ctrl+shift+p"
    window._revert()
    assert page.rules == [rule]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    page._remove(0)
    assert window._dirty and page.table.isHidden()
    assert window._save()
    assert "custom_combos" not in window.store.load().profiles["default"]


def test_custom_editor_validation_and_coalesced_feedback(window):
    from handbridge.combo_editor import ComboEditor

    editor = ComboEditor([], parent=window)
    editor.name.setText("保存")
    editor.hotkey.setText("ctrl++x")
    editor.accept()
    assert editor.error.text() and not editor.result()
    editor.hotkey.setText("ctrl+s")
    editor.accept()
    window._custom_changed(editor.rules)
    assert window._save()
    window._navigate(2)
    window._on_result(RecognitionResult([], "custom_pending", .5, combo_hint="保存 · 第 1/1 步"))
    assert window.progress.value() == 50
    assert "第 1/1 步" in window.practice_gesture.text()
    window._on_result(RecognitionResult([GestureEvent("custom_combo", 1., {"name": "保存"})]))
    assert window.gesture_source.text() == "自定义组合"
    assert window.gesture_label.text() == "保存"
    assert "保存 → CTRL+S" in window.action_label.text()
    assert "保存" in window.practice.feedback
    assert ("control", True) not in window.runtime.calls


@pytest.mark.parametrize("phase,label,hint", [
    ("approach", "两指靠近", "继续捏合"),
    ("candidate", "捏合待确认", "松开两指"),
    ("closed", "已捏合", "松开单击"),
    ("ready", "拖拽就绪", "移动整只手"),
    ("release", "正在松开", "保持两指分开"),
])
def test_pinch_phase_feedback_matches_desktop_preview(window, phase, label, hint):
    result = RecognitionResult([], "pinch", posture="neutral", pinch_ratio=.18, pinch_phase=phase)
    window._on_result(result)
    assert label in window.gesture_label.text()
    mini = window.camera_overlay
    mini.feedback(result, window.gesture_label.text(), .22, .38)
    assert hint in mini.hint
    if phase == "ready":
        assert mini.progress == 1.


def test_fist_during_drag_keeps_the_hold_and_release_instructions_visible(window):
    result = RecognitionResult([], "drag", 1., "fist", (.5, .5), .71, pinch_phase="closed")
    window._on_result(result)
    assert "拖拽" in window.gesture_label.text()
    assert "伸直食指" in window.pinch_label.text()
    mini = window.camera_overlay
    mini.feedback(result, window.gesture_label.text(), .22, .38)
    assert "握拳" in mini.hint and "伸直食指" in mini.hint and mini.progress == 1.


def test_close_fingertips_in_a_fist_do_not_show_a_pinch_confirmation(window):
    window._on_result(RecognitionResult([], "fist", posture="fist", pinch_ratio=.09))
    assert "握拳" in window.gesture_label.text()
    assert "不触发捏合" in window.pinch_label.text()
    window._on_result(RecognitionResult([], "pinch_idle", posture="pinch", pinch_ratio=.09))
    assert "先伸食指定位" in window.gesture_label.text()


def test_swipe_readiness_feedback_is_distinct_from_disabled_rest(window):
    window._on_result(RecognitionResult([], "open", posture="open"))
    assert "扩展手势已关闭" in window.gesture_label.text()
    window._on_result(RecognitionResult([], "swipe_prepare", .5, "open"))
    assert "确认中" in window.gesture_label.text()
    window._on_result(RecognitionResult([], "swipe_ready", 1, "open"))
    assert "已就绪" in window.gesture_label.text()
    assert window.progress.value() == 100


def test_coalesced_swipe_event_is_visible_with_missing_mapping_hint(window):
    result = RecognitionResult([GestureEvent("swipe_right", 1)], "swipe_ready", posture="open")
    window._on_result(result)
    assert "向右挥手" in window.gesture_label.text()
    assert "未配置动作" in window.gesture_label.text()
    window.settings.profiles["default"]["swipe_right"] = "hotkey_right"
    window._on_result(result)
    assert window.gesture_label.text() == "向右挥手"


@pytest.mark.parametrize("event,pose,label", [("fist_open", "swipe_ready", "握拳 → 张掌"),
                                             ("open_fist", "fist_ready", "张掌 → 握拳")])
def test_open_close_feedback_and_missing_mapping_are_visible(window, event, pose, label):
    result = RecognitionResult([GestureEvent(event, 1)], pose)
    window._on_result(result)
    assert label in window.gesture_label.text()
    assert "未配置动作" in window.gesture_label.text()
    window.settings.profiles["default"][event] = "press_space"
    window._on_result(result)
    assert window.gesture_label.text() == label


@pytest.fixture
def window(application, tmp_path):
    runtime = FakeRuntime()
    # Audio feedback is a real beep on Windows; a headless test run stays silent.
    widget = MainWindow(AppSettings(audio_feedback=False),
                        SettingsStore(tmp_path / "settings.json"), runtime)
    yield widget
    widget._dirty = False
    runtime.state = "stopped"
    runtime.replay_active = False
    widget.close()
    widget.deleteLater()
    application.processEvents()


def test_camera_failure_cancels_direct_control_and_retry_needs_a_fresh_request(window):
    window.control_button.click()
    assert window.runtime.state == "starting"
    assert not window.control_button.isEnabled()
    window.runtime.set_state("error")
    assert window.start_button.isEnabled()
    assert window.control_button.text() == "重试手势控制"
    assert "故障" in window.status_badge.text()
    assert not window.desktop_bar.isVisible() and not window.isMinimized()
    window.start_button.click()
    window.runtime.set_state("preview")
    QApplication.processEvents()
    assert ("control", True) not in window.runtime.calls
    assert window.runtime.state == "preview"


def test_one_click_waits_for_live_frame_and_bar_does_not_take_focus(window):
    from PySide6.QtCore import Qt

    window.show()
    window.control_button.click()
    assert window.runtime.calls == ["start"]
    assert not window.isMinimized() and not window.desktop_bar.isVisible()
    window.runtime.set_state("preview")
    QApplication.processEvents()
    assert window.runtime.calls == ["start", ("control", True)]
    bar = window.desktop_bar
    assert window.isMinimized() and bar.isVisible()
    assert bar.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert bar.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert not window.runtime.preview_visible
    mini = window.camera_overlay
    assert mini.isVisible() and window.runtime.thumbnail_visible
    assert mini.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert mini.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    start = mini.pos()
    bar.swap.click()
    assert mini.pos() != start
    bar.camera.click()
    assert not mini.isVisible() and not window.runtime.thumbnail_visible
    assert window.runtime.state == "controlling"
    bar.camera.click()
    assert mini.isVisible() and window.runtime.thumbnail_visible
    window.runtime.profile_changed.emit("browser", "阅读 - Edge")
    window.runtime.result_ready.emit(RecognitionResult([], "move"))
    assert "网页浏览器" in bar.detail.text() and "食指移动" in bar.detail.text()
    window.pause_control()
    assert window.runtime.state == "paused"
    assert bar.pause.text() == "继续" and "已暂停" in bar.title.text()
    assert mini.isVisible() and mini.paused
    bar.pause.click()
    assert window.runtime.state == "controlling"
    bar.pause.click()
    assert window.runtime.state == "paused"
    bar.back.click()
    assert window.runtime.state == "preview" and not bar.isVisible()
    assert not mini.isVisible() and not window.runtime.thumbnail_visible
    assert not window.isMinimized() and window.runtime.preview_visible
    assert window.runtime.calls.count("start") == 1


@pytest.mark.parametrize("method", ["hotkey", "page", "stop", "cancel", "queued"])
def test_pending_desktop_control_can_be_cancelled_before_first_frame(window, method):
    window.control_button.click()
    if method == "hotkey":
        window.pause_control()
    elif method == "page":
        window._navigate(2)
        window._navigate(0)
    elif method == "stop":
        window.stop_button.click()
        window.runtime.set_state("stopped")
        window._start()
    elif method == "cancel":
        window.pause_button.click()
    else:
        window.runtime.set_state("preview")
        window.pause_control()
    window.runtime.set_state("preview")
    QApplication.processEvents()
    assert ("control", True) not in window.runtime.calls
    assert not window.isMinimized() and not window.desktop_bar.isVisible()


@pytest.mark.parametrize("method", ["taskbar", "bar_close", "error", "stop"])
def test_dashboard_recovery_is_disarmed(window, method):
    window.show()
    window.runtime.set_state("preview")
    window.control_button.click()
    assert window.runtime.state == "controlling" and window.desktop_bar.isVisible()
    if method == "taskbar":
        window.showNormal()
    elif method == "bar_close":
        window.desktop_bar.close()
    elif method == "stop":
        window.desktop_bar.stop.click()
        assert window.runtime.calls[-1] == "stop"
    else:
        window.runtime.set_state("error")
    QApplication.processEvents()
    assert not window.desktop_bar.isVisible() and not window.isMinimized()
    assert window.runtime.preview_visible and window.runtime.state != "controlling"
    assert not window.camera_overlay.isVisible()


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
