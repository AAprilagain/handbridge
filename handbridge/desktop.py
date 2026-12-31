"""A small desktop control strip that leaves keyboard focus with the target app."""

from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter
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


class CameraOverlay(QWidget):
    """A click-through view of the frames already processed by the tracker."""

    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus
                         | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setWindowTitle("HandBridge · 手势小窗")
        self.right = True
        self.paused = False
        self.image = QImage()
        self.caption = "等待手部"
        self.hint = ""
        self.wrist_low = False
        self.progress = 0.
        self.stale = QTimer(self)
        self.stale.setSingleShot(True)
        self.stale.timeout.connect(self.clear_image)

    def present(self, screen):
        area = screen.availableGeometry()
        width = min(352, max(228, area.width() // 4), max(160, (area.height() - 190) * 4 // 3))
        aspect = self.image.height() / self.image.width() if not self.image.isNull() else .75
        self.setFixedSize(width, min(round(width * aspect), area.height() - 176) + 64)
        self.move(area.right() - width - 15 if self.right else area.left() + 16, area.top() + 16)
        self.show()

    def switch_side(self):
        self.right = not self.right
        if self.isVisible():
            self.present(self.screen())

    def clear_image(self):
        self.image = QImage()
        self.wrist_low = False
        self.stale.stop()
        self.update()

    def hideEvent(self, event):
        self.clear_image()
        super().hideEvent(event)

    def set_frame(self, frame):
        if not self.isVisible():
            return
        height, width = frame.shape[:2]
        changed = (width, height) != (self.image.width(), self.image.height())
        self.image = QImage(frame.data, width, height, frame.strides[0],
                            QImage.Format.Format_BGR888).copy()
        if changed:
            self.present(self.screen())
        self.stale.start(1000)
        self.update()

    def feedback(self, result, name, close, opened):
        self.caption = name.replace("\n", " ")
        ratio = result.pinch_ratio
        self.progress = 0.
        if result.gesture == "drag":
            self.hint = "握拳也能拖动 · 伸直食指放下"
            self.progress = 1.
        elif result.gesture == "pinch" and result.pinch_phase == "approach":
            self.hint = "继续捏合 · 合拢后松开单击"
        elif result.gesture == "pinch" and result.pinch_phase == "candidate":
            self.hint = "松开两指，重新伸直食指"
        elif result.gesture == "pinch" and result.pinch_phase == "release":
            self.hint = "保持两指分开"
        elif result.gesture == "pinch" and result.pinch_phase == "ready":
            self.hint = "移动整只手开始拖动，也可以握拳"
            self.progress = 1.
        elif result.gesture == "pinch" and (result.progress > 0 or
                                            (ratio is not None and ratio < close)):
            self.hint = "松开单击 · 条满后捏住移手拖动"
            self.progress = result.progress
        elif result.gesture in {"pinch_idle", "pointer"}:
            self.hint = "分开拇指和食指，先伸食指定位"
        elif self.wrist_low and result.gesture in {"move", "neutral"}:
            self.hint = "手腕快出画面了，稍抬高手或离镜头远一点"
        elif result.gesture == "move" and result.cursor and result.cursor[1] >= .999:
            self.hint = "已到屏幕底边，沿绿框底边左右移动即可"
        elif result.gesture in {"move", "pinch", "neutral"} and ratio is not None:
            self.progress = (opened - ratio) / (opened - close)
            if ratio < close:
                self.hint = "请先松开，再伸食指定位"
            else:
                self.hint = f"指距 {ratio:.2f}  ·  捏至 {close:.2f} 以下再松开"
        elif result.gesture in {"scroll", "scroll_ready"}:
            self.hint = "双指上下移动 · 收起中指停止"
        elif result.gesture == "none":
            self.hint = "请把手移入画面"
        else:
            self.hint = "伸食指移动 · 拇指和食指轻捏单击"
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#101d30"))
        p.drawRoundedRect(self.rect(), 10, 10)
        w, h = self.width(), self.height()
        area = QRect(3, 3, w - 6, h - 64)
        if not self.image.isNull():
            fit = self.image.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, fit.width(), fit.height())
            target.moveCenter(area.center())
            p.drawImage(target, self.image)
        else:
            p.setPen(QColor("#a8bdd2"))
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, "等待摄像头画面…")
        accent = QColor("#ffca85" if self.paused else "#6ae2c0")
        font = self.font()
        font.setPixelSize(14)
        font.setBold(True)
        p.setFont(font)
        p.setPen(accent)
        name = ("已暂停  ·  " if self.paused else "") + (
            self.caption if not self.image.isNull() else "等待画面")
        p.drawText(12, h - 39, p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, w - 24))
        font.setPixelSize(12)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor("#dce7f5"))
        hint = self.hint if not self.image.isNull() else "正在等待新画面"
        p.drawText(12, h - 18, p.fontMetrics().elidedText(hint, Qt.TextElideMode.ElideRight, w - 24))
        p.fillRect(12, h - 9, w - 24, 3, QColor("#29405b"))
        if not self.image.isNull():
            p.fillRect(12, h - 9, round((w - 24) * max(0., min(1., self.progress))), 3, accent)
        p.end()


class DesktopBar(QWidget):
    return_requested = Signal()
    moved_to_screen = Signal(object)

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
        self._resolution = ""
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
        self.back = QPushButton("操作台")
        self.back.setAccessibleName("返回操作台")
        self.back.setToolTip("关闭桌面输入并返回操作台")
        self.back.clicked.connect(self.return_requested)
        self.stop = QPushButton("停止")
        self.stop.setObjectName("danger")
        self.stop.setToolTip("结束识别并释放摄像头")
        self.camera = QPushButton("隐藏画面")
        self.camera.setCheckable(True)
        self.camera.setChecked(True)
        self.camera.setToolTip("显示或隐藏摄像头小窗，不影响手势控制")
        self.swap = QPushButton("换边")
        self.swap.setToolTip("在屏幕左上角和右上角之间切换小窗")
        self.camera.toggled.connect(self.swap.setEnabled)
        self.switch = QPushButton("切屏")
        self.switch.setToolTip("把整个手势活动框映射到下一块显示器")
        for btn in (self.camera, self.swap, self.switch, self.pause, self.back, self.stop):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(btn)
        self.set_paused(False)
        self.setFixedSize(self.sizeHint())

    def present(self, screen):
        area = screen.availableGeometry()
        if not self._positioned or not area.contains(self.geometry()):
            self.move(area.center().x() - self.width() // 2, area.bottom() - self.height() - 16)
            self._positioned = True
        self.show()

    def set_resolution(self, width, height):
        self._resolution = f"   {width}×{height}"
        self._update_title()

    def _update_title(self):
        state = "已暂停" if self._paused else "控制中"
        self.title.setText(f"●  HandBridge   {state}{self._resolution}")

    def set_paused(self, paused):
        if self._paused == paused:
            return
        self._paused = paused
        self._update_title()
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
        if self._offset is not None:
            screen = QGuiApplication.screenAt(self.geometry().center())
            if screen:
                self.moved_to_screen.emit(screen)
        self._offset = None

    def closeEvent(self, event):
        self.return_requested.emit()
        event.accept()
