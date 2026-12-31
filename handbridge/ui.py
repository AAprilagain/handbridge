"""Qt workbench: rendering and user decisions live exclusively on the GUI thread."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from sys import platform

from PySide6.QtCore import QDir, QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import dpi
from .actions import compatible_actions
from .calibration import CalibrationWizard
from .camera_view import CameraPanel, GestureEffect
from .combinations import EGG_LABELS
from .combo_editor import CustomComboPage
from .desktop import CameraOverlay, DesktopBar
from .feedback import AudioFeedback
from .lessons import DualPractice
from .practice import PracticeCanvas
from .profiles import (
    ACTION_LABELS,
    COMBO_GROUPS,
    COMBO_LABELS,
    DEFAULT_PROFILES,
    EFFECT_LABELS,
    GESTURE_LABELS,
    PROFILE_LABELS,
    SEAL_LABELS,
    action_for_event,
    export_profiles,
    import_profiles,
    parse_hotkey,
)
from .settings import AppSettings, SettingsStore
from .thresholds import suggest_thresholds

STATE_LABELS = {
    "stopped": "● 已停止", "starting": "● 正在连接", "preview": "● 仅预览",
    "controlling": "● 控制中", "paused": "● 已暂停", "stopping": "● 正在停止",
    "error": "● 发生故障",
}

HAND_NAMES = {"Left": "左手", "Right": "右手"}
HAND_GESTURES = {
    "pinch_idle": "捏合（未定位）",
    **GESTURE_LABELS, "pinch": "捏合", "scroll_ready": "准备滚动", "scroll": "双指滚动",
    "drag_start": "开始拖拽", "drag_end": "结束拖拽", "open": "张掌", "fist": "握拳",
    "neutral": "手型待确认", "rest": "休息", "middle_scroll": "单中指",
    "pointer": "食指定位", "two_finger_scroll": "双指", "swipe_prepare": "张掌确认中",
    "swipe_ready": "张掌就绪", "swipe_uncertain": "张掌待确认", "fist_ready": "握拳就绪",
    "fist_prepare": "握拳确认中", "transition_wait": "手型过渡", "heart": "比心",
    **{key.removeprefix("combo_"): label.split(" · ")[0] for key, label in SEAL_LABELS.items()},
    "egg_victory": "V 手势", "egg_rock": "摇滚", "egg_pinky": "小指", "egg_touch": "指尖相碰",
}


NAV_ITEMS = (
    ("控制台", "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"),
    ("手势映射", "M3 7h17l-4-4 M21 17H4l4 4 M20 7l-4 4 M4 17l4-4"),
    ("练习场", "M21 12a9 9 0 1 1-9-9 M16 12a4 4 0 1 1-4-4 M12 12l9-9 M17 3v4h4"),
    ("常规与校准", "M3 6h3m5 0h10M3 17h10m5 0h3 M11 6a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0"
     "M18 17a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0"),
    ("指针与手势", "M4 3l16 8-7 2-3 8z M14 14l6 6"),
)


def nav_icon(path):
    icon = QIcon()
    for state, color in ((QIcon.State.Off, "#9db1c9"), (QIcon.State.On, "#63dce3")):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="60" height="44" viewBox="0 0 33 24">'
               f'<path d="{path}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
               'stroke-linejoin="round" fill="none"/></svg>')
        image = QPixmap()
        image.loadFromData(svg.encode(), "SVG")
        icon.addPixmap(image, QIcon.Mode.Normal, state)
    return icon


def label(text, name=None, wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def button(text, callback, name=None):
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    widget.clicked.connect(callback)
    return widget


def card(title=None):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
    layout.setContentsMargins(20, 18, 20, 18)
    layout.setSpacing(12)
    if title:
        layout.addWidget(label(title, "sectionTitle"))
    return frame, layout


class VideoPreview(QLabel):
    """Keep the original frame to avoid cumulative resizing artifacts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("video")
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reset()

    def reset(self):
        self.source = None
        self.setText("摄像头未启动\n选择「仅预览」查看识别效果")

    def set_frame(self, pixmap):
        self.source = pixmap
        self._fit()

    def _fit(self):
        if self.source is not None:
            self.setPixmap(self.source.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class MainWindow(QMainWindow):
    entering_desktop = Signal()

    def __init__(self, settings: AppSettings | None = None,
                 store: SettingsStore | None = None, runtime=None):
        super().__init__()
        self.store = store or SettingsStore()
        self.settings = deepcopy(settings if settings is not None else self.store.load())
        self.draft = deepcopy(self.settings)
        if runtime is None:
            from .runtime import GestureRuntime
            runtime = GestureRuntime(self.settings, self)
        self.runtime = runtime
        self._dirty = False
        self._loading = False
        self._closing = False
        self._desktop_pending = False
        self._desktop_active = False
        self._calibration = None
        self._recording = False
        self._frame_pixmap = None
        self._active_profile_id = "default"
        self.feedback = AudioFeedback(self.settings.audio_feedback)
        self.setWindowTitle("HandBridge · 让手势连接你的桌面")
        available = self.screen().availableGeometry()
        self.setMinimumSize(1080, 680)
        self.resize(min(1370, available.width()-32), min(870, available.height()-56))
        QDir.setSearchPaths("hbicons", [str(Path(__file__).with_name("assets") / "icons")])
        self.setStyleSheet(Path(__file__).with_name("style.qss").read_text(encoding="utf-8"))
        self.desktop_bar = DesktopBar(self.styleSheet())
        self._target_screen = None
        self._screen_key = None
        self._screen_timer = QTimer(self)
        self._screen_timer.setInterval(500)
        self._screen_timer.timeout.connect(self._refresh_screen)
        self.desktop_bar.switch.clicked.connect(self._switch_screen)
        self.desktop_bar.moved_to_screen.connect(self._select_screen)
        self.camera_overlay = CameraOverlay()
        self.desktop_effect = GestureEffect(self.camera_overlay)
        self.destroyed.connect(self.camera_overlay.deleteLater)
        self.desktop_bar.camera.toggled.connect(self._toggle_camera_overlay)
        self.desktop_bar.swap.clicked.connect(self.camera_overlay.switch_side)
        self.desktop_bar.pause.clicked.connect(self._toggle_desktop_pause)
        self.desktop_bar.return_requested.connect(self._return_to_console)
        self.desktop_bar.stop.clicked.connect(self.runtime.stop)
        self.destroyed.connect(self.desktop_bar.deleteLater)
        self.camera_window = CameraPanel(floating=True)
        self.camera_window.setStyleSheet(self.styleSheet())
        self.destroyed.connect(self.camera_window.deleteLater)
        self._build_ui()
        self._connect_runtime()
        self._load_controls()
        self._refresh_profiles()
        self._mark_dirty()
        self._on_status(getattr(self.runtime, "state", "stopped"))
        if getattr(self.store, "last_error", None):
            self.notice.setText(self.store.last_error)

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        main = QVBoxLayout(central)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        header = QFrame()
        header.setObjectName("topbar")
        row = QHBoxLayout(header)
        row.setContentsMargins(24, 10, 24, 10)
        header.setFixedHeight(64)
        row.addWidget(label("HandBridge", "brand"))
        row.addStretch()
        self.status_badge = label("● 已停止", "status")
        row.addWidget(self.status_badge)
        row.addSpacing(8)
        self.monitor_button = button("摄像小窗", self._update_camera_window, "mappingTab")
        self.monitor_button.setCheckable(True)
        self.monitor_button.setToolTip("在屏幕右上角显示实时识别画面，再次点击隐藏")
        row.addWidget(self.monitor_button)
        self.start_button = button("仅预览", self._start)
        self.start_button.setToolTip("只显示识别结果，不发送鼠标或键盘输入")
        self.control_button = button("启动手势控制", self._control, "primary")
        self.control_button.setToolTip("摄像头就绪后收起操作台，用手势控制 Windows 桌面和其他软件")
        self.pause_button = button("暂停", self.pause_control)
        self.stop_button = button("停止", self.runtime.stop, "danger")
        for widget in (self.start_button, self.control_button, self.pause_button, self.stop_button):
            row.addWidget(widget)
        main.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(166)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(12, 24, 12, 20)
        nav.setSpacing(5)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = []
        for index, (text, path) in enumerate(NAV_ITEMS):
            if index in (0, 3):
                if index:
                    nav.addSpacing(22)
                nav.addWidget(label("工作空间" if index == 0 else "设置", "navGroup"))
            item = button(text, lambda checked=False, i=index: self._navigate(i), "nav")
            item.setIcon(nav_icon(path))
            item.setIconSize(QSize(26, 19))
            item.setCheckable(True)
            self.nav_group.addButton(item, index)
            self.nav_buttons.append(item)
            nav.addWidget(item)
        self.nav_buttons[0].setChecked(True)
        nav.addStretch()
        body.addWidget(sidebar)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._dashboard())
        self.pages.addWidget(self._mapping_page())
        self.pages.addWidget(self._practice_page())
        self.pages.addWidget(self._settings_page())
        body.addWidget(self.pages, 1)
        main.addLayout(body, 1)

        bottom = QFrame()
        bottom.setObjectName("bottomBar")
        row = QHBoxLayout(bottom)
        row.setContentsMargins(22, 10, 22, 10)
        self.hand_metric = label("手部：等待画面", "muted")
        self.local_hint = label("摄像画面仅在本机处理", "muted")
        row.addWidget(self.local_hint)
        self.fps_metric = label("处理帧率  —", "muted")
        self.latency_metric = label("处理延迟  —", "muted")
        self.latency_metric.setToolTip(
            "实时模式从摄像头交帧计到识别和已启用的输入操作完成，不含曝光、驱动内部等待及屏幕刷新。")
        row.addWidget(self.hand_metric)
        row.addSpacing(24)
        row.addWidget(self.fps_metric)
        row.addSpacing(24)
        row.addWidget(self.latency_metric)
        row.addStretch()
        self.shortcut_label = label("全局暂停  Ctrl + Alt + Space", "muted")
        row.addWidget(self.shortcut_label)
        main.addWidget(bottom)

    def _page(self, title, subtitle=""):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(14)
        heading = QHBoxLayout()
        heading.setSpacing(18)
        heading.addWidget(label(title, "pageTitle"))
        if subtitle:
            heading.addWidget(label(subtitle, "muted", True), 1)
        layout.addLayout(heading)
        return page, layout

    def _dashboard(self):
        page, layout = self._page("控制台", "食指移动指针，捏合点击，双指滚动。")
        content = QHBoxLayout()
        content.setSpacing(18)
        left = QVBoxLayout()
        frame, video_layout = card()
        self.video = VideoPreview()
        self.video_effect = GestureEffect(self.video)
        video_layout.addWidget(self.video, 1)
        hands_row = QHBoxLayout()
        self.hand_labels = {}
        for side, name in HAND_NAMES.items():
            item = label(f"{side[0]}  {name}    —", f"hand{side}")
            item.setMinimumWidth(0)
            item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.hand_labels[side] = item
            hands_row.addWidget(item, 1)
        video_layout.addLayout(hands_row)
        tools = QHBoxLayout()
        self.camera_combo = QComboBox()
        for index in range(6):
            self.camera_combo.addItem(f"摄像头 {index + 1}", index)
        self.camera_combo.setMaximumWidth(150)
        self.camera_combo.currentIndexChanged.connect(self._quick_camera)
        self.mirror_check = QCheckBox("镜像")
        self.skeleton_check = QCheckBox("手部骨架")
        self.mirror_check.toggled.connect(self._quick_view)
        self.skeleton_check.toggled.connect(self._quick_view)
        tools.addWidget(self.camera_combo)
        tools.addStretch()
        tools.addWidget(self.mirror_check)
        tools.addWidget(self.skeleton_check)
        video_layout.insertLayout(0, tools)
        left.addWidget(frame, 1)
        row = QHBoxLayout()
        self.record_button = button("● 录制关键点", self._toggle_recording)
        self.replay_button = button("回放关键点", self._replay)
        self.cancel_replay_button = button("结束回放", self.runtime.cancel_replay)
        self.cancel_replay_button.setVisible(False)
        row.addWidget(self.record_button)
        row.addWidget(self.replay_button)
        row.addWidget(self.cancel_replay_button)
        row.addStretch()
        row.addWidget(label("仅保存关键点，不录制视频", "muted"))
        left.addLayout(row)
        content.addLayout(left, 1)

        right_container = QWidget()
        right = QVBoxLayout(right_container)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)
        frame, info = card()
        info.setSpacing(8)
        self.application_label = label("等待检测前台应用", "muted", True)
        self.application_label.setTextFormat(Qt.TextFormat.PlainText)
        self.application_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        summary = QHBoxLayout()
        summary.addWidget(label("当前方案", "sectionTitle"))
        summary.addStretch()
        self.active_profile_label = label("通用", "metric", True)
        self.active_profile_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.active_profile_label.setTextFormat(Qt.TextFormat.PlainText)
        self.active_profile_label.setMaximumWidth(150)
        summary.addWidget(self.active_profile_label)
        info.addLayout(summary)
        info.addWidget(self.application_label)
        self.profile_mode = QComboBox()
        self.profile_mode.addItem("自动识别应用", "auto")
        self.profile_mode.addItem("手动锁定方案", "locked")
        self.profile_mode.currentIndexChanged.connect(self._profile_mode_changed)
        info.addWidget(self.profile_mode)
        self.locked_profile = QComboBox()
        self.locked_profile.currentIndexChanged.connect(self._locked_profile_changed)
        info.addWidget(self.locked_profile)
        right.addWidget(frame)
        frame, info = card()
        info.setSpacing(8)
        self.gesture_source = label("操作手的当前手势", "eyebrow")
        info.addWidget(self.gesture_source)
        self.gesture_label = label("等待手部", "gesture", True)
        info.addWidget(self.gesture_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        info.addWidget(self.progress)
        # The pinch ratio next to its own thresholds answers "why did it not
        # click?" without guessing: the numbers show whether the hand reached the
        # threshold or flickered across it.
        self.pinch_label = label("捏合比例 —", "eyebrow", True)
        info.addWidget(self.pinch_label)
        self.action_label = label("开启预览，尝试伸出食指", "muted", True)
        info.addWidget(self.action_label)
        right.addWidget(frame)
        frame, info = card("最近动作")
        info.setContentsMargins(16, 12, 16, 12)
        info.setSpacing(7)
        self.action_log = QListWidget()
        self.action_log.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.action_log.setMinimumHeight(60)
        self.action_log.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        info.addWidget(self.action_log, 1)
        right.addWidget(frame, 1)
        right_scroll = QScrollArea()
        right_scroll.setObjectName("feedbackScroll")
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setFixedWidth(278)
        right_scroll.setWidget(right_container)
        content.addWidget(right_scroll)
        layout.addLayout(content, 1)
        self.notice = label("首次使用？先完成校准，再到练习场体验手势。", "notice", True)
        layout.addWidget(self.notice)
        return page

    def _mapping_page(self):
        page, layout = self._page("手势映射", "按应用配置动作，保存后生效。")
        frame, inner = card()
        row = QHBoxLayout()
        row.addWidget(label("正在编辑", "muted"))
        self.edit_profile = QComboBox()
        self.edit_profile.setMinimumWidth(170)
        self.edit_profile.currentIndexChanged.connect(self._render_mappings)
        row.addWidget(self.edit_profile)
        self.dirty_label = label("已保存", "muted")
        row.addWidget(self.dirty_label)
        row.addStretch()
        row.addWidget(button("复制", self._copy_profile))
        row.addWidget(button("重命名", self._rename_profile))
        row.addWidget(button("重置", self._reset_profile))
        inner.addLayout(row)
        tabs = QHBoxLayout()
        self.mapping_tabs = QButtonGroup(self)
        for i, title in enumerate(("单手手势", "双手组合", "自定义组合")):
            tab = QPushButton(title)
            tab.setObjectName("mappingTab")
            tab.setCheckable(True)
            self.mapping_tabs.addButton(tab, i)
            tabs.addWidget(tab)
        self.mapping_tabs.button(0).setChecked(True)
        self.mapping_tabs.idClicked.connect(self._render_mappings)
        tabs.addStretch()
        self.setting_combo = QCheckBox("启用双手组合识别")
        self.setting_combo.setToolTip("全局开关，所有应用方案共用。单手操作仍然可用。")
        self.setting_combo.toggled.connect(self._settings_changed)
        self.zoom_button = button("填入双掌缩放", self._fill_zoom)
        self.zoom_button.setToolTip("仅在当前方案中为尚未绑定的分开和靠近动作填入放大、缩小。保存后生效。")
        tabs.addWidget(self.setting_combo)
        tabs.addWidget(self.zoom_button)
        self.add_combo_button = button("＋ 新建组合", lambda: self.custom_page.edit(), "primary")
        tabs.addWidget(self.add_combo_button)
        inner.addLayout(tabs)
        self.combo_help = label(
            "同时摆好左右手并保持，或双掌张开后相向或向外移动。做顺序动作时，先稳住起始手型，再在 1.2 秒内完成切换。",
            "muted", True)
        inner.addWidget(self.combo_help)
        self.mapping_table = QTableWidget(0, 2)
        self.mapping_table.setHorizontalHeaderLabels(("识别手势", "执行动作"))
        self.mapping_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.mapping_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.mapping_table.verticalHeader().setVisible(False)
        self.mapping_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mapping_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.mapping_table.setAlternatingRowColors(True)
        inner.addWidget(self.mapping_table, 1)
        self.custom_page = CustomComboPage()
        self.custom_page.changed.connect(self._custom_changed)
        inner.addWidget(self.custom_page, 1)
        self.mapping_help = label("", "muted", True)
        help_row = QHBoxLayout()
        help_row.addWidget(self.mapping_help, 1)
        self.more_gestures = QCheckBox("更多手势")
        self.more_gestures.setToolTip("展开额外的双手手势。已绑定的手势始终可见。")
        self.more_gestures.toggled.connect(self._render_mappings)
        help_row.addWidget(self.more_gestures)
        inner.addLayout(help_row)
        row = QHBoxLayout()
        row.addWidget(button("导入方案", self._import_profiles))
        row.addWidget(button("导出方案", self._export_profiles))
        row.addStretch()
        self.revert_button = button("还原未保存编辑", self._revert)
        self.save_button = button("保存并应用", self._save, "primary")
        row.addWidget(self.revert_button)
        row.addWidget(self.save_button)
        inner.addLayout(row)
        layout.addWidget(frame, 1)
        return page

    def _practice_page(self):
        page, layout = self._page("练习场", "练习时不会控制桌面或发送快捷键。")
        layout.setSpacing(11)
        content = QHBoxLayout()
        content.setSpacing(16)
        frame, inner = card()
        row = QHBoxLayout()
        self.practice_tabs = QButtonGroup(self)
        for i, title in enumerate(("双手练习", "单手操作")):
            tab = QPushButton(title)
            tab.setObjectName("mappingTab")
            tab.setCheckable(True)
            self.practice_tabs.addButton(tab, i)
            row.addWidget(tab)
        self.practice_tabs.button(0).setChecked(True)
        row.addStretch()
        row.addWidget(button("重新练习", self._reset_practice))
        inner.addLayout(row)
        self.practice_stack = QStackedWidget()
        self.dual_practice = DualPractice()
        self.practice = PracticeCanvas()
        self.practice_stack.addWidget(self.dual_practice)
        self.practice_stack.addWidget(self.practice)
        self.practice_tabs.idClicked.connect(self._switch_practice)
        inner.addWidget(self.practice_stack, 1)
        content.addWidget(frame, 1)
        monitor = QVBoxLayout()
        self.practice_camera = CameraPanel()
        self.practice_camera.setFixedWidth(272)
        self.practice_camera.setMaximumHeight(334)
        monitor.addWidget(self.practice_camera, 1)
        self.practice_start = button("启动预览", self._start, "primary")
        monitor.addWidget(self.practice_start)
        monitor.addWidget(button("校准手势", self._calibrate))
        monitor.addStretch()
        content.addLayout(monitor)
        layout.addLayout(content, 1)
        self.practice_gesture = self.practice_camera.gesture
        self.practice_gesture.setWordWrap(True)
        self._configure_lessons()
        return page

    def open_practice(self):
        """Start with single-hand practice, keeping the dual lessons one tab away."""
        self._navigate(2)
        self.practice_tabs.button(1).click()

    def start_practice_preview(self):
        if self.pages.currentIndex() == 2 and not self._closing and self.runtime.state == "stopped":
            self._start()

    def _switch_practice(self, index):
        self.practice.cancel_drag()
        self.practice_stack.setCurrentIndex(index)

    def _reset_practice(self):
        self.practice_stack.currentWidget().reset()

    def _configure_lessons(self):
        key = self.settings.locked_profile if self.settings.profile_mode == "locked" else self._active_profile_id
        profile = self.settings.profiles.get(key, self.settings.profiles["default"])
        self.dual_practice.configure(profile.get("custom_combos", ()), self.settings.combo_enabled,
                                     self.settings.mirror)

    def _settings_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(14)
        self.settings_title = label(NAV_ITEMS[3][0], "pageTitle")
        layout.addWidget(self.settings_title)
        self.settings_stack = QStackedWidget()
        self.settings_stack.addWidget(self._general_settings())
        self.settings_stack.addWidget(self._pointer_settings())
        layout.addWidget(self.settings_stack, 1)
        row = QHBoxLayout()
        self.setting_dirty_label = label("已保存", "muted")
        row.addWidget(self.setting_dirty_label)
        row.addStretch()
        self.settings_revert = button("还原", self._revert)
        self.settings_save = button("保存并应用", self._save, "primary")
        row.addWidget(self.settings_revert)
        row.addWidget(self.settings_save)
        layout.addLayout(row)
        return page

    @staticmethod
    def _settings_columns(left, right):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container.setObjectName("settingsColumns")
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        row.addWidget(left, 1)
        row.addWidget(right, 1)
        scroll.setWidget(container)
        return scroll

    def _general_settings(self):
        camera, inner = card("摄像头")
        form = QFormLayout()
        form.setSpacing(14)
        self.setting_camera = QComboBox()
        for index in range(6):
            self.setting_camera.addItem(f"摄像头 {index + 1}", index)
        self.setting_camera.currentIndexChanged.connect(self._settings_changed)
        self.setting_directshow = QCheckBox("优先使用 DirectShow 取帧")
        self.setting_directshow.setToolTip("若画面异常或摄像头顺序改变，可关闭此项并重新启动预览。")
        self.setting_directshow.toggled.connect(self._settings_changed)
        self.setting_tracker = QComboBox()
        self.setting_tracker.addItem("标准双手（Tasks）", "tasks")
        self.setting_tracker.addItem("跟手优先（双手）", "fast")
        self.setting_tracker.addItem("轻量双手（更快）", "lite")
        self.setting_tracker.addItem("兼容双手（Hands）", "legacy")
        self.setting_tracker.setToolTip(
            "标准双手在单手移动指针时减少全图搜索，跟手优先使用轻量模型。\n"
            "这两种模式逐帧追踪操作手，新入镜的第二只手可能晚一两帧检出。\n"
            "常用双手组合时可选轻量双手。若发生漏检，请切回标准双手。切换后需重新启动预览。")
        self.setting_tracker.currentIndexChanged.connect(self._settings_changed)
        self.setting_mirror = QCheckBox("启用镜像预览")
        self.setting_skeleton = QCheckBox("显示手部骨架")
        self.setting_audio = QCheckBox("单击时播放提示音")
        self.setting_fast_tap = QCheckBox("短捏合明确松开时立即点击")
        self.setting_single = QCheckBox("桌面单手加速")
        self.setting_single.setToolTip("桌面控制时，标准或兼容模型可仅跟踪一只手。要在桌面小窗玩双手彩蛋，请关闭加速。练习场始终跟踪双手。")
        self.setting_fast_tap.setToolTip("连续捏合至少三帧并清晰伸回食指时，省去一帧等待。容易误点时可关闭。")
        self.setting_advanced = QCheckBox("启用挥手与握拳开合")
        self.setting_advanced.setToolTip("需在手势映射中配置动作。")
        self.setting_mirror.toggled.connect(self._settings_changed)
        self.setting_skeleton.toggled.connect(self._settings_changed)
        self.setting_audio.toggled.connect(self._settings_changed)
        self.setting_fast_tap.toggled.connect(self._settings_changed)
        self.setting_single.toggled.connect(self._settings_changed)
        self.setting_advanced.toggled.connect(self._settings_changed)
        self.hand_combo = QComboBox()
        for text, value in (("自动（先入镜的手）", "Any"), ("左手", "Left"), ("右手", "Right")):
            self.hand_combo.addItem(text, value)
        self.hand_combo.currentIndexChanged.connect(self._settings_changed)
        form.addRow("视频来源", self.setting_camera)
        form.addRow("手部追踪", self.setting_tracker)
        inner.addLayout(form)
        if platform == "win32":
            inner.addWidget(self.setting_directshow)
        inner.addWidget(label("更换摄像头、采集方式或模型后，请重新启动预览。", "muted", True))
        inner.addSpacing(12)
        inner.addWidget(label("预览画面", "sectionTitle"))
        inner.addWidget(self.setting_mirror)
        inner.addWidget(self.setting_skeleton)
        self.setting_seal_effects = QCheckBox("显示手势彩蛋")
        self.setting_seal_effects.setToolTip("在摄像画面中播放隐藏特效。关闭后保留比心和已绑定的快捷键。")
        self.setting_seal_effects.toggled.connect(self._settings_changed)
        inner.addWidget(self.setting_seal_effects)
        inner.addStretch()

        preferences, inner = card("操作偏好")
        form = QFormLayout()
        form.addRow("操作手", self.hand_combo)
        form.addRow("检测加速", self.setting_single)
        inner.addLayout(form)
        inner.addWidget(label("操作手负责移动和点击。两手同时入镜时，自动模式优先右手。", "muted", True))
        inner.addWidget(self.setting_fast_tap)
        inner.addWidget(self.setting_audio)
        inner.addWidget(self.setting_advanced)
        inner.addSpacing(12)
        inner.addWidget(label("手势校准", "sectionTitle"))
        inner.addWidget(label("按引导确定手部活动区域与指针灵敏度。", "muted", True))
        inner.addWidget(button("启动校准向导", self._calibrate))
        inner.addStretch()
        return self._settings_columns(camera, preferences)

    def _pointer_settings(self):
        pointer, inner = card("指针与点击")
        form = QFormLayout()
        form.setSpacing(8)
        self.setting_adaptive_pointer = QCheckBox("自适应指针")
        self.setting_adaptive_pointer.setToolTip("关闭后使用原版 One Euro 滤波。移动响应设为 1.00 时关闭指针滤波。")
        self.setting_adaptive_pointer.toggled.connect(self._settings_changed)
        inner.addWidget(self.setting_adaptive_pointer)
        movement, right = card("滚动与双手组合")
        gestures = QFormLayout()
        gestures.setSpacing(10)
        self.spin_fields = {}
        field_specs = (
            ("smoothing", "移动响应", 0.05, 1.0, 0.05, ""),
            ("pinch_close", "捏合闭合阈值", 0.05, 0.8, 0.01, ""),
            ("pinch_open", "捏合松开阈值", 0.10, 1.0, 0.01, ""),
            ("drag_hold", "拖拽准备时间", 0.2, 2.0, 0.05, " 秒"),
            ("double_click_interval", "双击间隔", 0.15, 0.8, 0.05, " 秒"),
            ("click_snap", "双击落点吸附半径", 0.005, 0.2, 0.005, ""),
            ("scroll_hold", "双指滚动确认", 0.1, 1.5, 0.05, " 秒"),
            ("scroll_sensitivity", "滚动灵敏度", 1.0, 80.0, 1.0, ""),
            ("combo_hold", "组合手型确认", .10, .60, .05, " 秒"),
            ("combo_distance", "双掌间距变化", .06, .40, .01, ""),
        )
        for key, text, minimum, maximum, step, suffix in field_specs:
            spin = QDoubleSpinBox()
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            if step < .01:
                spin.setDecimals(3)
            spin.setSuffix(suffix)
            if key == "smoothing":
                spin.setToolTip("数值越低越稳，越高越跟手。设为 1.00 时关闭指针滤波。")
            if key == "combo_distance":
                spin.setToolTip("按画面比例计算，0.12 表示水平移动时两掌间距改变画面宽度的 12%。数值越小越灵敏。")
            spin.valueChanged.connect(self._settings_changed)
            self.spin_fields[key] = spin
            target = gestures if key.startswith(("scroll_", "combo_")) else form
            target.addRow(text, spin)
        inner.addLayout(form)
        self.threshold_hint = label("松开阈值应大于闭合阈值。", "muted", True)
        inner.addWidget(self.threshold_hint)
        inner.addWidget(button("根据最近手型建议阈值", self._suggest_thresholds))
        inner.addStretch()
        right.addLayout(gestures)
        right.addSpacing(12)
        right.addWidget(label("手部活动区域", "sectionTitle"))
        right.addWidget(label("控制时绿框对应整个屏幕，外侧虚线为手指预留移动空间。边界值为画面比例。", "muted", True))
        grid = QGridLayout()
        grid.setSpacing(10)
        self.rect_fields = []
        for i, text in enumerate(("左边界", "上边界", "右边界", "下边界")):
            spin = QDoubleSpinBox()
            spin.setRange(0, 1)
            spin.setSingleStep(0.02)
            spin.valueChanged.connect(self._settings_changed)
            self.rect_fields.append(spin)
            spin.setAccessibleName(text)
            grid.addWidget(label(text), i//2, 2*(i%2))
            grid.addWidget(spin, i//2, 2*(i%2)+1)
        right.addLayout(grid)
        right.addStretch()
        return self._settings_columns(pointer, movement)

    def _connect_runtime(self):
        self.runtime.frame_ready.connect(self._on_frame)
        self.runtime.thumbnail_ready.connect(self.camera_overlay.set_frame)
        self.runtime.status_changed.connect(self._on_status)
        self.runtime.result_ready.connect(self._on_result)
        self.runtime.metrics_changed.connect(self._on_metrics)
        self.runtime.profile_changed.connect(self._on_profile)
        self.runtime.action_performed.connect(self._on_action)
        self.runtime.error_occurred.connect(self._on_error)
        self.runtime.recording_changed.connect(self._recording_changed)
        self.runtime.replay_finished.connect(self._replay_finished)

    def _navigate(self, index):
        if index != 0:
            self._desktop_pending = False
            self.runtime.set_control_enabled(False)
        self.practice.cancel_drag()
        if index >= 3:
            self.settings_title.setText(self.nav_buttons[index].text())
            self.settings_stack.setCurrentIndex(index-3)
        self.pages.setCurrentIndex(min(index, 3))
        self.nav_buttons[index].setChecked(True)
        if index == 2:
            self._configure_lessons()
        else:
            self.practice_camera.clear()
        self._on_status(self.runtime.state)

    def _start(self):
        self._desktop_pending = False
        self.runtime.set_control_enabled(False)
        self.runtime.start()

    def _control(self):
        if (self.pages.currentIndex() != 0 or self._calibration is not None or self._closing
                or self.runtime.replay_active or self._desktop_active):
            return
        if self.runtime.state in ("stopped", "error"):
            self._desktop_pending = True
            self.runtime.start()
        elif self.runtime.state in ("preview", "paused"):
            self._enter_desktop()

    def _finish_desktop_start(self):
        # Defer until the runtime has finished publishing the first live frame.
        if self._desktop_pending and self.runtime.state == "preview":
            self._enter_desktop()

    def _enter_desktop(self):
        self._desktop_pending = False
        if (self.runtime.replay_active or self._closing or self.pages.currentIndex() != 0
                or self._calibration is not None or self._desktop_active):
            return
        screen = self.screen()
        self._desktop_active = True
        self.runtime.preview_visible = False
        self.entering_desktop.emit()
        self.showMinimized()
        self.desktop_bar.update_feedback(self.active_profile_label.text(), "等待手部")
        self._select_screen(screen)
        self._screen_timer.start()
        self.runtime.set_control_enabled(True)
        if self.runtime.state != "controlling":
            self._return_to_console()

    def _select_screen(self, screen):
        if not self._desktop_active:
            return
        self._target_screen = screen
        self._refresh_screen()

    def _switch_screen(self):
        screens = QGuiApplication.screens()
        if screens:
            current = screens.index(self._target_screen) if self._target_screen in screens else -1
            self._select_screen(screens[(current + 1) % len(screens)])

    def _refresh_screen(self):
        if not self._desktop_active:
            return
        screens = QGuiApplication.screens()
        if not screens:
            self.pause_control()
            return
        if self._target_screen not in screens:
            self._target_screen = QGuiApplication.primaryScreen()
        screen = self._target_screen
        rect = dpi.screen_pixels(screen)
        key = screen, rect, screen.availableGeometry(), screen.devicePixelRatio(), len(screens)
        if key == self._screen_key:
            return
        self._screen_key = key
        self.runtime.set_desktop_rect(rect)
        self.desktop_bar.set_resolution(*rect[2:])
        self.desktop_bar.switch.setEnabled(len(screens) > 1)
        self.desktop_bar.switch.setToolTip(
            f"当前屏幕 {rect[2]} × {rect[3]}　点击切换到下一块屏幕")
        self.desktop_bar.present(screen)
        self._toggle_camera_overlay(self.desktop_bar.camera.isChecked())

    def _toggle_camera_overlay(self, checked):
        self.desktop_bar.camera.setText("隐藏画面" if checked else "显示画面")
        self.runtime.thumbnail_visible = self._desktop_active and checked
        if self.runtime.thumbnail_visible:
            self.camera_overlay.present(self._target_screen)
        else:
            self.desktop_effect.stop()
            self.camera_overlay.hide()

    def pause_control(self):
        # The global pause must also cancel an outstanding camera-start request.
        self._desktop_pending = False
        self.runtime.pause()
        if self.runtime.state == "starting":
            self._on_status("starting")

    def _toggle_desktop_pause(self):
        if not self._desktop_active:
            return
        if self.runtime.state == "controlling":
            self.pause_control()
        elif self.runtime.state == "paused" and not self.runtime.replay_active:
            self.runtime.set_control_enabled(True)

    def _return_to_console(self):
        if not self._desktop_active:
            return
        self._desktop_active = False
        self._screen_timer.stop()
        self._target_screen = self._screen_key = None
        self._toggle_camera_overlay(self.desktop_bar.camera.isChecked())
        self.runtime.preview_visible = True
        self.camera_window.hide()
        self.camera_window.clear()
        if self.runtime.state in ("controlling", "paused"):
            self.runtime.set_control_enabled(False)
        self.runtime.set_desktop_rect(None)
        self.desktop_bar.hide()
        if self.isMinimized() and not self._closing:
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.raise_()
            self.activateWindow()

    def changeEvent(self, event):
        if (event.type() == QEvent.Type.WindowStateChange and self._desktop_active
                and not self.isMinimized()):
            # Restoring the workbench from the taskbar also disarms input.
            self._return_to_console()
        super().changeEvent(event)

    def _on_status(self, state):
        if state in {"paused", "stopped", "error", "stopping"}:
            self._desktop_pending = False
        if state == "preview" and self._desktop_pending:
            QTimer.singleShot(0, self._finish_desktop_start)
        if self._desktop_active:
            if state in {"controlling", "paused"}:
                self.desktop_bar.set_paused(state == "paused")
                self.camera_overlay.paused = state == "paused"
                self.camera_overlay.update()
            else:
                self._return_to_console()
        self.status_badge.setText(STATE_LABELS.get(state, state))
        self.status_badge.setProperty("active", state == "controlling")
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)
        stopped = state in {"stopped", "error"}
        active = state in {"preview", "controlling", "paused"}
        replay = getattr(self.runtime, "replay_active", False)
        self.local_hint.setVisible(stopped and not replay)
        for metric in (self.hand_metric, self.fps_metric, self.latency_metric):
            metric.setVisible(not stopped or replay)
        self.practice_camera.title.setText("关键点回放" if replay else "实时画面")
        self.start_button.setEnabled(stopped and not replay)
        self.practice_start.setEnabled(stopped and not replay)
        self.practice_start.setText("启动预览" if stopped else "摄像头连接中…" if state == "starting"
                                    else "正在回放" if replay else "预览中")
        self.monitor_button.setEnabled(active and not replay and self.pages.currentIndex() != 2)
        if not self.monitor_button.isEnabled():
            self.monitor_button.setChecked(False)
        self._update_camera_window()
        self.control_button.setEnabled((stopped or state in {"preview", "paused"})
                                       and self.pages.currentIndex() == 0 and not replay
                                       and not self._desktop_pending)
        self.control_button.setText("正在连接…" if self._desktop_pending else
                                    "重试手势控制" if state == "error" else "启动手势控制")
        self.pause_button.setText("取消控制" if self._desktop_pending else "暂停")
        self.pause_button.setEnabled(self._desktop_pending or state in {"preview", "controlling"})
        self.stop_button.setEnabled(state not in {"stopped", "stopping", "error"})
        self.start_button.setVisible(stopped and not replay and self.pages.currentIndex() != 2)
        self.start_button.setText("仅预览" if self.pages.currentIndex() == 0 else "启动摄像头")
        self.monitor_button.setVisible(self.monitor_button.isEnabled())
        self.control_button.setVisible(self.pages.currentIndex() == 0 and not replay)
        self.pause_button.setVisible(self.pause_button.isEnabled())
        self.stop_button.setVisible(not stopped)
        self.camera_combo.setEnabled(stopped)
        self.record_button.setEnabled(active and not replay)
        self.replay_button.setEnabled(stopped and not self._recording and not replay)
        self.cancel_replay_button.setVisible(replay)
        if state in {"paused", "stopped", "error", "stopping"}:
            self.practice.cancel_drag()
        if stopped:
            self._frame_pixmap = None
            self.video_effect.stop()
            self.practice_camera.clear()
            self.practice_gesture.setText("等待识别手部…")
            self.video.reset()
            self.gesture_source.setText("操作手的当前手势")
            self.gesture_label.setText("等待手部")
            self.progress.setValue(0)
            for side, item in self.hand_labels.items():
                item.setText(f"{side[0]}  {HAND_NAMES[side]}    —")
            self.hand_metric.setText("手部：等待画面")
            self.fps_metric.setText("处理帧率  —")
            self.latency_metric.setText("处理延迟  —")
            close, open_ = self.settings.pinch_close, self.settings.pinch_open
            self.pinch_label.setText(f"捏合比例 —　阈值 {close:.2f} / {open_:.2f}")
            if self._closing:
                QTimer.singleShot(0, self.close)

    def _update_camera_window(self):
        live = (self.runtime.state in {"preview", "controlling", "paused"}
                and not self.runtime.replay_active and not self._closing)
        visible = live and not self._desktop_active and self.monitor_button.isChecked()
        panel = self.camera_window
        if not visible:
            panel.hide()
            panel.clear()
            return
        screen = self.screen()
        area = screen.availableGeometry()
        panel.move(area.right() - panel.width() - 15, area.top() + 16)
        panel.show()

    @staticmethod
    def _image(frame):
        # Own the pixels even if the worker or camera recycles its array.
        height, width = frame.shape[:2]
        return QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888).copy()

    def _on_frame(self, frame):
        if self._desktop_active or self.runtime.state in {"stopped", "stopping", "error"}:
            return
        image = self._image(frame)
        if self.pages.currentIndex() == 2:
            self.practice_camera.set_frame(image)
        if self.camera_window.isVisible():
            self.camera_window.set_frame(image)
        if self.pages.currentIndex() != 0 and self._calibration is None:
            return
        self._frame_pixmap = QPixmap.fromImage(image)
        self.video.set_frame(self._frame_pixmap)
        if self._calibration is not None:
            self._calibration.update_frame(self._frame_pixmap)

    def _on_result(self, result):
        name = GESTURE_LABELS.get(result.gesture, {
            "pinch_idle": "捏合 · 请先伸食指定位再捏合",
            "none": "等待手势", "pinch": "捏合保持", "scroll_ready": "准备滚动",
            "rest": "已取消 · 休息", "fist": "休息 · 握拳", "open": "休息 · 张掌",
            "middle_scroll": "休息 · 单中指",
            "neutral": "等待明确手势", "pointer": "先伸食指定位",
            "two_finger_scroll": "双指姿态 · 等待确认",
            "swipe_prepare": "张掌确认中 · 请保持",
            "swipe_ready": "张掌已就绪 · 可挥手或握拳",
            "swipe_uncertain": "张掌不稳定 · 请伸展手指",
            "fist_prepare": "握拳确认中 · 请保持",
            "fist_ready": "握拳已确认 · 张掌可触发开合动作",
            "transition_wait": "手型过渡中 · 请完成握拳或张掌",
            "combo_prepare": "双手确认中 · 请保持",
            "combo_changing": "双手切换中",
            "combo_release": "已切换方案 · 请先换手型",
            "combo_palms": "双掌就绪",
            "combo_fists": "双拳就绪",
        }.get(result.gesture, "识别中"))
        if result.gesture == "rest" and result.posture == "fist":
            name = "握拳 · 暂停捏合"
        if result.gesture == "pinch":
            name = {"approach": "两指靠近 · 已锁定光标",
                    "candidate": "捏合待确认 · 请松开",
                    "ready": "拖拽就绪 · 移动整只手",
                    "release": "正在松开 · 确认中",
                    "closed": "已捏合 · 松开单击"}.get(result.pinch_phase, name)
        if result.gesture == "open" and not self.settings.advanced_gestures:
            name = "休息 · 张掌（扩展手势已关闭）"
        # Discrete events survive UI frame coalescing even when the latest
        # displayed frame has already returned to the ready pose.
        shortcut_ids = {"swipe_left", "swipe_right", "swipe_up", "swipe_down",
                        "fist_open", "open_fist", *COMBO_LABELS, *EGG_LABELS}
        shortcut = next((event for event in reversed(result.events)
                         if event.name in shortcut_ids or event.name == "custom_combo"), None)
        if result.combo_hint:
            name = result.combo_hint
        if shortcut is not None:
            name = GESTURE_LABELS.get(shortcut.name, shortcut.data.get("name", name))
            technique = shortcut.data.get("technique")
            if technique and technique != "charge":
                name += "  " + technique
        shortcut_name = shortcut.name if shortcut is not None else result.gesture
        custom = shortcut_name.startswith("custom_")
        combined = custom or shortcut_name.startswith("combo_") or shortcut_name in EGG_LABELS
        self.gesture_source.setText("自定义组合" if custom else "双手组合" if combined else "操作手的当前手势")
        if shortcut_name in EGG_LABELS:
            name = "彩蛋 · " + EGG_LABELS[shortcut_name]
        elif shortcut_name in shortcut_ids and shortcut_name not in EFFECT_LABELS:
            mapping = self.settings.profiles.get(self._active_profile_id,
                                                 self.settings.profiles["default"])
            if mapping.get(shortcut_name, "do_nothing") == "do_nothing":
                name += " · 当前方案未配置动作"
        self.gesture_label.setText(name)
        if self.camera_window.isVisible():
            self.camera_window.set_gesture(name)
        for event in result.events:
            if event.name in EFFECT_LABELS or event.name in EGG_LABELS:
                if event.name != "combo_heart" and not self.settings.show_seal_effects:
                    continue
                center = event.data.get("center", (.5, .5))
                technique = event.data.get("technique")
                if self._desktop_active and self.camera_overlay.isVisible():
                    self.desktop_effect.play(event.name, center, technique=technique)
                if self.camera_window.isVisible():
                    self.camera_window.celebrate(event.name, center, technique)
                if self.pages.currentIndex() == 2:
                    self.practice_camera.celebrate(event.name, center, technique)
                elif not self._desktop_active and self.pages.currentIndex() == 0:
                    pixmap = self._frame_pixmap
                    aspect = pixmap.width()/pixmap.height() if pixmap and pixmap.height() else None
                    self.video_effect.play(event.name, center, aspect, technique)
        if self._desktop_active:
            self.desktop_bar.update_feedback(self.active_profile_label.text(), name)
        self.progress.setValue(int(max(0, min(1, result.progress)) * 100))
        ratio = getattr(result, "pinch_ratio", None)
        close, open_ = self.settings.pinch_close, self.settings.pinch_open
        if self._desktop_active and self.camera_overlay.isVisible():
            self.camera_overlay.feedback(result, name, close, open_)
        if combined:
            self.pinch_label.setText({
                "combo_palms": "双掌分开、靠近，或同时握拳",
                "combo_fists": "同时张开双手完成组合",
                "combo_prepare": "保持手型直到进度条填满",
                "combo_changing": "请完成手型切换",
                "combo_release": "换手型后可使用当前方案的快捷键",
                "custom_pending": "按顺序完成动作，保持至进度条填满",
                "custom_timeout": "请从第一步重新开始",
                "custom_cooldown": "等待触发间隔结束后再做一次",
            }.get(shortcut_name, "已识别 · 保持同一姿势不会重复触发"))
        elif result.gesture == "drag":
            self.pinch_label.setText("手掌控制拖动 · 伸直食指放下")
        elif ratio is None:
            self.pinch_label.setText(f"捏合比例 —　阈值 {close:.2f} / {open_:.2f}")
        elif result.posture == "fist" and result.gesture not in {"pinch", "drag"}:
            self.pinch_label.setText(f"握拳 · 指尖间距 {ratio:.2f}　不触发捏合")
        else:
            zone = "闭合" if ratio < close else ("张开" if ratio > open_ else "缓冲带")
            self.pinch_label.setText(f"捏合 {ratio:.2f} · {zone}　阈值 {close:.2f} / {open_:.2f}")
        # Only live control is acknowledged audibly: replay and synthetic results
        # must stay silent, and a stopped session must not beep.
        if self.runtime.state in ("preview", "controlling") and not self.runtime.replay_active:
            for event in result.events:
                if event.name in ("click", "double_click"):
                    self.feedback.play(event.name)
                elif event.name == "drag_start":
                    self.feedback.play("click")
        if self.pages.currentIndex() == 2:
            self.practice_gesture.setText(name)
            self.practice_stack.currentWidget().apply_result(result)
        if self._calibration is not None:
            self._calibration.update_result(result, name)
        if self.runtime.state != "controlling":
            # Preview feedback is descriptive only: never call the input executor.
            mapping = self.settings.profiles.get(self._active_profile_id,
                                                 self.settings.profiles["default"])
            for event in result.events:
                if event.name not in {"move", "drag"}:
                    action = action_for_event(event, mapping)
                    description = ACTION_LABELS.get(action, action.removeprefix("hotkey:").upper())
                    if event.name in EGG_LABELS:
                        if not self.settings.show_seal_effects:
                            continue
                        description = "彩蛋 · " + EGG_LABELS[event.name]
                    elif (event.name in SEAL_LABELS and not self.settings.show_seal_effects
                            and action == "do_nothing"):
                        description = f"识别结印 · {SEAL_LABELS[event.name]}"
                    elif event.name in EFFECT_LABELS and action == "do_nothing":
                        description = f"播放特效 · {EFFECT_LABELS[event.name]}"
                    elif event.name in COMBO_LABELS:
                        description = f"{COMBO_LABELS[event.name]} → {description}"
                    elif event.name == "custom_combo":
                        description = f"{event.data['name']} → {description}"
                    self._on_action("预览 · " + description)

    def _on_metrics(self, metrics):
        self.camera_overlay.wrist_low = metrics.get("wrist_low", False)
        gestures = metrics.get("hand_gestures", {})
        active = metrics.get("handedness")
        count = metrics.get("hand_count", len(gestures))
        missing = "左右待确认" if count > len(gestures) else "未检测"
        for side, item in self.hand_labels.items():
            gesture = HAND_GESTURES.get(gestures[side], "待确认") if side in gestures else missing
            role = "  ·  操作手" if side == active else ""
            item.setText(f"{side[0]}  {HAND_NAMES[side]}    {gesture}{role}")
        if not count:
            status = "未检测到手"
        elif active in HAND_NAMES:
            status = f"检测到 {count} 只手  ·  {HAND_NAMES[active]}操作"
        elif count > len(gestures):
            status = f"检测到 {count} 只手  ·  左右待确认"
        else:
            status = f"检测到 {count} 只手  ·  等待操作手"
        self.hand_metric.setText(status)
        fps = metrics.get("fps", metrics.get("processing_fps", 0))
        for panel in (self.camera_window, self.practice_camera):
            if panel.isVisible():
                names = [HAND_GESTURES.get(gestures.get(side), missing) for side in HAND_NAMES]
                panel.update_labels(*names, fps)
        latency = metrics.get("latency_ms", metrics.get("processing_ms", 0))
        p95 = metrics.get("p95_ms")
        self.fps_metric.setText(f"处理帧率  {fps:.1f} FPS")
        self.latency_metric.setText(
            f"处理延迟  {latency:.0f} ms" if p95 is None else
            f"处理延迟  {latency:.0f} ms · p95 {p95:.0f} ms"
        )

    def _on_profile(self, profile, title):
        if profile != self._active_profile_id:
            self._active_profile_id = profile
            self._configure_lessons()
        self.active_profile_label.setText(PROFILE_LABELS.get(profile, profile))
        self.application_label.setText(title or "未知应用")
        self.application_label.setToolTip(title)

    def _on_action(self, action):
        text = ACTION_LABELS.get(action, action[7:].upper() if action.startswith("hotkey:") else action)
        self.action_label.setText(text)
        self.action_log.insertItem(0, f"{datetime.now():%H:%M:%S}   {text}")
        while self.action_log.count() > 60:
            self.action_log.takeItem(self.action_log.count() - 1)

    def _on_error(self, message):
        self.notice.setText(message)
        self.notice.setToolTip(message)
        if "快捷键" in message:
            self.shortcut_label.setText("全局暂停注册失败 · 可使用上方暂停按钮")

    def _load_controls(self):
        self._loading = True
        self.threshold_hint.setText("松开阈值应大于闭合阈值。")
        values = self.draft
        self.camera_combo.setCurrentIndex(max(0, self.camera_combo.findData(values.camera_index)))
        self.setting_camera.setCurrentIndex(max(0, self.setting_camera.findData(values.camera_index)))
        self.setting_directshow.setChecked(values.prefer_directshow)
        self.setting_tracker.setCurrentIndex(self.setting_tracker.findData(values.tracker_backend))
        self.setting_adaptive_pointer.setChecked(values.adaptive_pointer)
        self.mirror_check.setChecked(values.mirror)
        self.skeleton_check.setChecked(values.show_skeleton)
        self.setting_mirror.setChecked(values.mirror)
        self.setting_skeleton.setChecked(values.show_skeleton)
        self.setting_audio.setChecked(values.audio_feedback)
        self.setting_fast_tap.setChecked(values.fast_tap)
        self.setting_single.setChecked(values.single_hand_speedup)
        self.setting_advanced.setChecked(values.advanced_gestures)
        self.setting_combo.setChecked(values.combo_enabled)
        self.setting_seal_effects.setChecked(values.show_seal_effects)
        self.hand_combo.setCurrentIndex(max(0, self.hand_combo.findData(values.dominant_hand)))
        self.profile_mode.setCurrentIndex(max(0, self.profile_mode.findData(values.profile_mode)))
        for key, spin in self.spin_fields.items():
            spin.setValue(getattr(values, key))
        for spin, value in zip(self.rect_fields, values.movement_rect):
            spin.setValue(value)
        self.locked_profile.setVisible(values.profile_mode == "locked")
        self._loading = False
        if values.calibrated:
            self.notice.setText("校准已完成。建议先在练习场确认手势，再开启桌面控制。")

    def _refresh_profiles(self, selected=None):
        self._loading = True
        current = selected or self.edit_profile.currentData() or "default"
        self.edit_profile.clear()
        for key in self.draft.profiles:
            self.edit_profile.addItem(PROFILE_LABELS.get(key, key), key)
        self.locked_profile.clear()
        for key in self.settings.profiles:
            self.locked_profile.addItem(PROFILE_LABELS.get(key, key), key)
        self.edit_profile.setCurrentIndex(max(0, self.edit_profile.findData(current)))
        # This selector describes the active runtime, even while a renamed copy
        # of that profile is still part of an unapplied editor draft.
        self.locked_profile.setCurrentIndex(max(0, self.locked_profile.findData(self.settings.locked_profile)))
        self._loading = False
        self._render_mappings()

    def _render_mappings(self):
        if self._loading:
            return
        profile = self.edit_profile.currentData()
        mapping = self.draft.profiles.get(profile, {})
        tab = self.mapping_tabs.checkedId()
        combined, custom = tab == 1, tab == 2
        self.setting_combo.setVisible(combined or custom)
        self.zoom_button.setVisible(combined)
        self.combo_help.setVisible(combined)
        self.more_gestures.setVisible(combined)
        self.add_combo_button.setVisible(custom)
        self.custom_page.setVisible(custom)
        self.mapping_table.setVisible(not custom)
        if custom:
            self.mapping_help.setText("自定义组合优先于内置手势。双手需同时入镜，动作顺序和快捷键随当前方案保存。")
            self.custom_page.load(mapping.get("custom_combos", []))
            return
        self.mapping_help.setText("自定义快捷键请在动作中选择「自定义组合键…」，例如 ctrl+shift+s。")
        if combined:
            gestures = {key: f"{group}    {text}" for group, entries in COMBO_GROUPS.items()
                        for key, text in entries.items()
                        if key not in SEAL_LABELS or self.more_gestures.isChecked()
                        or mapping.get(key, "do_nothing") != "do_nothing"}
        else:
            gestures = {k: v for k, v in GESTURE_LABELS.items() if k not in COMBO_LABELS}
        self.mapping_table.setRowCount(0)
        self.mapping_table.setRowCount(len(gestures))
        for row, (gesture, text) in enumerate(gestures.items()):
            self.mapping_table.setItem(row, 0, QTableWidgetItem(text))
            choices = list(compatible_actions(gesture))
            current = mapping.get(gesture, DEFAULT_PROFILES.get("default", {}).get(gesture, "none"))
            combo = QComboBox()
            for action in choices:
                combo.addItem(ACTION_LABELS.get(action, action), action)
            if current not in choices:
                combo.addItem("组合键 " + current[7:].upper() if current.startswith("hotkey:") else ACTION_LABELS.get(current, current), current)
            # Continuous events require their motion payload, so only discrete events offer hotkeys.
            if gesture not in {"move", "drag", "drag_start", "drag_end", "scroll"}:
                combo.addItem("自定义组合键…", "__custom__")
            combo.setCurrentIndex(max(0, combo.findData(current)))
            combo.currentIndexChanged.connect(
                lambda index, g=gesture, c=combo, p=profile: self._mapping_changed(p, g, c)
            )
            self.mapping_table.setCellWidget(row, 1, combo)
            self.mapping_table.setRowHeight(row, 44)
        self.mapping_table.scrollToTop()

    def _custom_changed(self, rules):
        mapping = self.draft.profiles[self.edit_profile.currentData()]
        if rules:
            mapping["custom_combos"] = rules
        else:
            mapping.pop("custom_combos", None)
        self._render_mappings()
        self._mark_dirty()

    def _fill_zoom(self):
        mapping = self.draft.profiles[self.edit_profile.currentData()]
        for key, action in (("combo_spread", "zoom_in"), ("combo_together", "zoom_out")):
            if mapping.get(key, "do_nothing") == "do_nothing":
                mapping[key] = action
        self._render_mappings()
        self._mark_dirty()

    def _mapping_changed(self, profile, gesture, combo):
        action = combo.currentData()
        if action == "__custom__":
            value, ok = QInputDialog.getText(self, "自定义组合键", "输入按键，用 + 连接，例如 ctrl+shift+s：")
            if not ok:
                self._render_mappings()
                return
            try:
                action = "hotkey:" + "+".join(parse_hotkey("hotkey:" + value))
            except ValueError as error:
                QMessageBox.warning(self, "组合键格式无效", str(error))
                self._render_mappings()
                return
        self.draft.profiles.setdefault(profile, {})[gesture] = action
        self._mark_dirty()
        if combo.currentData() == "__custom__":
            self._render_mappings()

    def _mark_dirty(self):
        self._dirty = self.draft != self.settings
        text = "● 有未保存的编辑" if self._dirty else "已保存"
        self.dirty_label.setText(text)
        self.setting_dirty_label.setText(text)
        self.dirty_label.setObjectName("dirty" if self._dirty else "muted")
        self.setting_dirty_label.setObjectName("dirty" if self._dirty else "muted")
        for widget in (self.dirty_label, self.setting_dirty_label):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        self.save_button.setEnabled(self._dirty)
        self.revert_button.setEnabled(self._dirty)
        self.settings_save.setEnabled(self._dirty)
        self.settings_revert.setEnabled(self._dirty)

    def _settings_changed(self):
        if self._loading:
            return
        self.draft.camera_index = self.setting_camera.currentData()
        self.draft.prefer_directshow = self.setting_directshow.isChecked()
        self.draft.tracker_backend = self.setting_tracker.currentData()
        self.draft.adaptive_pointer = self.setting_adaptive_pointer.isChecked()
        self.draft.mirror = self.setting_mirror.isChecked()
        self.draft.show_skeleton = self.setting_skeleton.isChecked()
        self.draft.audio_feedback = self.setting_audio.isChecked()
        self.draft.fast_tap = self.setting_fast_tap.isChecked()
        self.draft.single_hand_speedup = self.setting_single.isChecked()
        self.draft.advanced_gestures = self.setting_advanced.isChecked()
        self.draft.combo_enabled = self.setting_combo.isChecked()
        self.draft.show_seal_effects = self.setting_seal_effects.isChecked()
        self.draft.dominant_hand = self.hand_combo.currentData()
        self.draft.movement_rect = tuple(spin.value() for spin in self.rect_fields)
        for key, spin in self.spin_fields.items():
            setattr(self.draft, key, spin.value())
        self._mark_dirty()

    def _quick_camera(self):
        if self._loading:
            return
        self.draft.camera_index = self.camera_combo.currentData()
        self._load_controls()
        self._apply_quick(camera_index=self.draft.camera_index)

    def _quick_view(self):
        if self._loading:
            return
        self.draft.mirror = self.mirror_check.isChecked()
        self.draft.show_skeleton = self.skeleton_check.isChecked()
        self._load_controls()
        self._apply_quick(mirror=self.draft.mirror, show_skeleton=self.draft.show_skeleton)

    def _profile_mode_changed(self):
        if self._loading:
            return
        self.draft.profile_mode = self.profile_mode.currentData()
        self.locked_profile.setVisible(self.draft.profile_mode == "locked")
        self._apply_quick(profile_mode=self.draft.profile_mode)

    def _locked_profile_changed(self):
        if self._loading:
            return
        self.draft.locked_profile = self.locked_profile.currentData() or "default"
        self._apply_quick(locked_profile=self.draft.locked_profile)

    def _apply_quick(self, **changes):
        """Apply live dashboard choices without committing unrelated draft edits."""
        candidate = deepcopy(self.settings)
        for key, value in changes.items():
            setattr(candidate, key, value)
        success = False
        try:
            self.store.save(candidate)
            self.runtime.apply_settings(candidate)
            self.settings = deepcopy(candidate)
            self._configure_lessons()
            self.feedback.enabled = self.settings.audio_feedback
            success = True
        except (OSError, ValueError) as error:
            for key in changes:
                setattr(self.draft, key, getattr(self.settings, key))
            self._load_controls()
            QMessageBox.warning(self, "无法应用设置", str(error))
        self._mark_dirty()
        return success

    def _suggest_thresholds(self):
        """Derive the hysteresis pair from the hand seen during this preview."""
        samples = list(getattr(self.runtime, "recent_ratios", ()))[-400:]
        suggestion = suggest_thresholds(samples)
        if suggestion is None:
            self.threshold_hint.setText("样本不足，请在预览中张掌、捏合几次再试。")
            return
        close, open_ = suggestion
        self.spin_fields["pinch_close"].setValue(close)
        self.spin_fields["pinch_open"].setValue(open_)
        self.threshold_hint.setText(f"已填入 {close:.2f} / {open_:.2f}，保存后生效。")

    def _save(self):
        if self.draft.pinch_open <= self.draft.pinch_close:
            QMessageBox.warning(self, "请调整捏合阈值", "松开阈值必须大于闭合阈值。")
            return False
        left, top, right, bottom = self.draft.movement_rect
        if right - left < 0.1 or bottom - top < 0.1:
            QMessageBox.warning(self, "请调整活动区域", "活动区域的宽和高至少为画面的 10%。")
            return False
        try:
            candidate = deepcopy(self.draft)
            self.store.save(candidate)
            self.runtime.apply_settings(candidate)
            self.settings = deepcopy(candidate)
            self.feedback.enabled = self.settings.audio_feedback
            self._configure_lessons()
            self.threshold_hint.setText("松开阈值应大于闭合阈值。")
            if not self.settings.show_seal_effects:
                for overlay in (self.video_effect, self.desktop_effect, self.camera_window.video.effect,
                                self.practice_camera.video.effect):
                    if getattr(overlay, "name", None) != "combo_heart":
                        overlay.stop()
            self._refresh_profiles()
            self._mark_dirty()
            self.notice.setText("设置已保存并应用。控制桌面前，请在练习场确认手势。")
            return True
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法保存设置", str(error))
            return False

    def _revert(self):
        self.draft = deepcopy(self.settings)
        self._load_controls()
        self._refresh_profiles()
        self._mark_dirty()

    def _profile_name(self, title):
        name, ok = QInputDialog.getText(self, title, "方案名称：")
        name = name.strip()
        if not ok or not name:
            return None
        if name in self.draft.profiles:
            QMessageBox.warning(self, "方案名称重复", "请使用另一个名称。")
            return None
        return name

    def _copy_profile(self):
        name = self._profile_name("复制手势方案")
        if name:
            self.draft.profiles[name] = deepcopy(self.draft.profiles[self.edit_profile.currentData()])
            self._refresh_profiles(name)
            self._mark_dirty()

    def _rename_profile(self):
        current = self.edit_profile.currentData()
        if current == "default":
            QMessageBox.information(self, "通用方案", "通用方案保留其名称。可以复制后重命名副本。")
            return
        name = self._profile_name("重命名手势方案")
        if name:
            self.draft.profiles[name] = self.draft.profiles.pop(current)
            if self.draft.locked_profile == current:
                self.draft.locked_profile = name
            self._refresh_profiles(name)
            self._mark_dirty()

    def _reset_profile(self):
        profile = self.edit_profile.currentData()
        answer = QMessageBox.question(self, "重置方案", "将当前方案恢复为默认动作？修改将在保存后生效。")
        if answer == QMessageBox.StandardButton.Yes:
            self.draft.profiles[profile] = deepcopy(DEFAULT_PROFILES.get(profile, DEFAULT_PROFILES["default"]))
            self._render_mappings()
            self._mark_dirty()

    def _import_profiles(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入手势方案", "", "手势方案 (*.json)")
        if not path:
            return
        try:
            profiles = import_profiles(path)
            self.draft.profiles.update(deepcopy(profiles))
            self._refresh_profiles()
            self._mark_dirty()
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "无法导入方案", str(error))

    def _export_profiles(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出手势方案", "handbridge-profiles.json", "手势方案 (*.json)")
        if path:
            try:
                export_profiles(self.draft.profiles, path)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "无法导出方案", str(error))

    def _calibrate(self):
        self._desktop_pending = False
        self.runtime.set_control_enabled(False)
        if self.runtime.state in {"stopped", "error"}:
            self.runtime.start()
        wizard = CalibrationWizard(self.settings, self)
        self._calibration = wizard
        if self._frame_pixmap is not None:
            wizard.update_frame(self._frame_pixmap)
        if wizard.exec() == QDialog.DialogCode.Accepted:
            fields = ("camera_index", "mirror", "movement_rect", "smoothing", "calibrated")
            changes = {key: deepcopy(getattr(wizard.settings, key)) for key in fields}
            for key, value in changes.items():
                setattr(self.draft, key, value)
            saved = self._apply_quick(**changes)
            self._load_controls()
            if saved:
                self.notice.setText("校准已保存。请进入练习场确认移动、点击和拖拽效果。")
        self._calibration = None
        wizard.deleteLater()
        self._on_status(self.runtime.state)

    def _toggle_recording(self):
        if self._recording:
            self.runtime.stop_recording()
            return
        self.runtime.set_control_enabled(False)
        path, _ = QFileDialog.getSaveFileName(self, "保存关键点录制", "handbridge-session.jsonl", "关键点记录 (*.jsonl)")
        if path:
            self.runtime.start_recording(path)

    def _recording_changed(self, recording):
        self._recording = recording
        self.record_button.setText("■ 停止录制" if recording else "● 录制关键点")
        self._on_status(self.runtime.state)

    def _replay(self):
        self.runtime.set_control_enabled(False)
        path, _ = QFileDialog.getOpenFileName(self, "回放关键点", "", "关键点记录 (*.jsonl)")
        if path:
            self.runtime.start_replay(path)
            if getattr(self.runtime, "replay_active", False):
                self.notice.setText("正在回放关键点 · 全程模拟，不执行桌面动作。可在练习场查看效果。")
            self._on_status(self.runtime.state)

    def _replay_finished(self):
        if self.runtime.state != "error":
            self.notice.setText("关键点回放已结束。")
        self._on_status(self.runtime.state)

    def closeEvent(self, event: QCloseEvent):
        # The confirmation itself must never be clickable by a live gesture.
        # Cancel intentionally leaves preview running and requires explicit rearming.
        self._desktop_pending = False
        self.runtime.set_control_enabled(False)
        self._return_to_console()
        if self._dirty and not self._closing:
            answer = QMessageBox.question(
                self, "尚有未保存的编辑", "关闭前保存当前编辑？",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Save and not self._save():
                event.ignore()
                return
        self._closing = True
        if self.runtime.state not in {"stopped", "error"} or getattr(self.runtime, "replay_active", False):
            event.ignore()
            self.runtime.cancel_replay()
            self.runtime.stop()
            return
        event.accept()
