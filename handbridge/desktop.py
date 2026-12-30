"""A small desktop control strip that leaves keyboard focus with the target app."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class DragHandle(QWidget):
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#809ab7"))
        for x in (1, 7):
            for y in (1, 7, 13):
                painter.drawEllipse(x, y, 3, 3)
        painter.end()


class DesktopBar(QWidget):
    return_requested = Signal()

    def __init__(self, stylesheet):
        # An owned tool window would disappear when its owner is minimized.
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("HandBridge · 桌面控制")
        self.setStyleSheet(stylesheet)
        self._offset = None
        self._positioned = False
        self._paused = None
        self._profile = "通用桌面"
        self._gesture = "等待手部"
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        panel = QFrame()
        panel.setObjectName("desktopBar")
        outer.addWidget(panel)
        row = QHBoxLayout(panel)
        row.setContentsMargins(12, 9, 10, 9)
        row.setSpacing(8)
        handle = DragHandle()
        handle.setFixedSize(11, 17)
        handle.setToolTip("拖动这里移动浮条")
        handle.setCursor(Qt.CursorShape.SizeAllCursor)
        row.addWidget(handle)
        labels = QVBoxLayout()
        labels.setSpacing(2)
        self.title = QLabel()
        self.title.setObjectName("desktopState")
        self.detail = QLabel()
        self.detail.setObjectName("muted")
        for item in (self.title, self.detail):
            item.setTextFormat(Qt.TextFormat.PlainText)
            item.setFixedWidth(242)
            item.setCursor(Qt.CursorShape.SizeAllCursor)
            labels.addWidget(item)
        row.addLayout(labels)
        self.pause = QPushButton("暂停")
        self.pause.setObjectName("primary")
        self.pause.setToolTip("暂停桌面输入，保留识别")
        self.camera = QPushButton("摄像小窗")
        self.camera.setCheckable(True)
        self.camera.setChecked(True)
        self.camera.setObjectName("mappingTab")
        self.camera.setToolTip("显示或隐藏右上角实时画面，不影响控制")
        self.back = QPushButton("操作台")
        self.back.setAccessibleName("返回操作台")
        self.back.setToolTip("关闭桌面输入并返回操作台")
        self.back.clicked.connect(self.return_requested)
        self.stop = QPushButton("停止")
        self.stop.setObjectName("danger")
        self.stop.setToolTip("结束识别并释放摄像头")
        for btn in (self.camera, self.pause, self.back, self.stop):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(btn)
        self.set_paused(False)
        self.setFixedSize(self.sizeHint())

    def present(self, screen):
        if not self._positioned or not QGuiApplication.screenAt(self.geometry().center()):
            area = screen.availableGeometry()
            self.move(area.center().x() - self.width() // 2, area.bottom() - self.height() - 16)
            self._positioned = True
        self.show()

    def set_paused(self, paused):
        if self._paused == paused:
            return
        self._paused = paused
        self.title.setText("●  HandBridge   已暂停" if paused else "●  HandBridge   控制中")
        self.title.setObjectName("dirty" if paused else "desktopState")
        self.title.style().unpolish(self.title)
        self.title.style().polish(self.title)
        self.pause.setText("继续" if paused else "暂停")
        self.pause.setToolTip("继续控制前台软件" if paused else "暂停桌面输入，保留识别")
        self._update_detail()

    def update_feedback(self, profile, gesture):
        if (profile, gesture) != (self._profile, self._gesture):
            self._profile, self._gesture = profile, gesture
            self._update_detail()

    def _update_detail(self):
        text = "桌面输入已关闭" if self._paused else f"{self._profile}  ·  {self._gesture}"
        self.detail.setText(self.detail.fontMetrics().elidedText(
            text.replace("\n", " "), Qt.TextElideMode.ElideRight, self.detail.width()))
        self.detail.setToolTip(text)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._offset = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event):
        if self._offset is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        point = event.globalPosition().toPoint()
        screen = QGuiApplication.screenAt(point)
        if screen:
            area = screen.availableGeometry()
            pos = point - self._offset
            self.move(max(area.left(), min(pos.x(), area.right() - self.width() + 1)),
                      max(area.top(), min(pos.y(), area.bottom() - self.height() + 1)))

    def mouseReleaseEvent(self, event):
        self._offset = None

    def closeEvent(self, event):
        self.return_requested.emit()
        event.accept()
