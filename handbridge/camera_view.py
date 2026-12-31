"""Small camera monitor and local, event-driven animations."""

from math import cos, pi, sin

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .effect_assets import preload_effects
from .seal_effects import paint_seal
from .seals import QUICK
from .surprise_effects import EFFECTS, paint_surprise


def paint_heart(painter, center, radius):
    painter.save()
    painter.translate(center)
    painter.scale(radius, radius)
    path = QPainterPath(QPointF(0, -.48))
    path.cubicTo(-.38, -1.12, -1.12, -.72, -.91, -.06)
    path.cubicTo(-.81, .27, -.35, .6, 0, .9)
    path.cubicTo(.35, .6, .81, .27, .91, -.06)
    path.cubicTo(1.12, -.72, .38, -1.12, 0, -.48)
    path.closeSubpath()
    fill = QLinearGradient(0., -.8, 0., .9)
    fill.setColorAt(0, QColor("#ffa5bf"))
    fill.setColorAt(.45, QColor("#ff568a"))
    fill.setColorAt(1, QColor("#e22764"))
    painter.fillPath(path, fill)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 170))
    painter.drawEllipse(QPointF(-.54, -.48), .14, .085)
    painter.restore()


class GestureEffect(QWidget):
    """Transparent overlay. Keep the video and effect on independent clocks."""

    def __init__(self, parent):
        super().__init__(parent)
        preload_effects()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.hide()

    def play(self, name, center=(.5, .5), aspect=None, technique=None):
        self.name = name
        self.technique = technique or QUICK.get(name, "charge")
        self.duration = (1450 if name == "combo_heart" or name in EFFECTS
                         else 280 if self.technique == "charge" else 920)
        self.center = center
        self.aspect = aspect
        self.clock.start()
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.timer.start()
        self.update()

    def stop(self):
        self.timer.stop()
        self.hide()

    def _tick(self):
        if self.clock.elapsed() >= self.duration or not self.parentWidget().isVisible():
            self.stop()
            return
        self.setGeometry(self.parentWidget().rect())
        self.update()

    def _clones(self, p, bounds, age):
        """Repeat the live central strip as the smoke clears. Never retain a frame."""
        parent = self.parentWidget()
        source = getattr(parent, "image", None)
        if source is None:
            source = getattr(parent, "source", None)
        if source is None:
            return
        p.save()
        p.setOpacity(p.opacity()*min(1., age*4)*.87)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        sw, sh = source.width(), source.height()
        region = QRectF(sw/3, 0, sw/3, sh)
        for side in (-1, 1):
            x = bounds.center().x() + (side*min(1., age*5)-.5)*bounds.width()/3
            dest = QRectF(x, bounds.top(), bounds.width()/3, bounds.height())
            if isinstance(source, QImage):
                p.drawImage(dest, source, region)
            else:
                p.drawPixmap(dest, source, region)
        p.restore()

    def paintEvent(self, event):
        age = min(1., self.clock.elapsed() / self.duration)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        if self.aspect:
            w, h = min(w, h*self.aspect), min(h, w/self.aspect)
        c = QPointF(self.width()/2 + (self.center[0]-.5)*w,
                    self.height()/2 + (self.center[1]-.5)*h)
        r = min(w, h) * .165
        alpha = min(1., max(0., (1-age)*4))
        p.setOpacity(alpha)
        if self.name != "combo_heart":
            bounds = QRectF((self.width()-w)/2, (self.height()-h)/2, w, h)
            p.setClipRect(bounds)
            if self.name in EFFECTS:
                paint_surprise(p, self.name, c, min(w, h)*.30, age)
            else:
                if self.technique == QUICK["combo_cross"]:
                    self._clones(p, bounds, age)
                paint_seal(p, self.technique, c, min(w, h)*.31, age)
            p.end()
            return
        glow = QRadialGradient(c, r*2.4)
        glow.setColorAt(0, QColor(255, 73, 138, 168))
        glow.setColorAt(1, QColor(255, 73, 138, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glow)
        p.drawEllipse(c, r*2.4, r*2.4)
        paint_heart(p, c, r * (.4 + .6 * min(1., age*7) + .09*sin(age*16)))
        for i in range(14):
            angle = 2*pi*i/14
            speed = 1.8 + .45*(i%4)
            t = min(1., age*1.25)
            offset = QPointF(cos(angle)*speed*t, (sin(angle)*speed - 1.4)*t + t*t)
            point = c + offset*r*1.55
            p.setOpacity(max(0., 1-t*t))
            if i % 2:
                paint_heart(p, point, r*(.13 + .04*(i%3)))
            else:
                p.setPen(QPen(QColor("#ffefd5"), max(1., r*.04)))
                for d in (QPointF(0, r*.1), QPointF(r*.1, 0)):
                    p.drawLine(point-d, point+d)
        p.end()


class CameraImage(QWidget):
    def __init__(self):
        super().__init__()
        self.image = None
        self.setMinimumSize(140, 106)
        self.effect = GestureEffect(self)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#09121f"))
        if self.image is not None:
            scaled = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            dest = QRectF(0, 0, scaled.width(), scaled.height())
            dest.moveCenter(QRectF(self.rect()).center())
            p.drawImage(dest, self.image)
        else:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            center = QPointF(self.width()/2, self.height()/2 - 14)
            p.setPen(QPen(QColor("#45627b"), 2))
            p.drawRoundedRect(QRectF(center.x()-18, center.y()-12, 36, 24), 6, 6)
            p.drawEllipse(center, 6, 6)
            p.setPen(QColor("#92abc2"))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(self.rect().translated(0, 21), Qt.AlignmentFlag.AlignCenter, "等待摄像头画面")
        p.end()


class CameraPanel(QFrame):
    def __init__(self, *, floating=False):
        flags = Qt.WindowType.Widget
        if floating:
            flags = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                     | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus
                     | Qt.WindowType.WindowTransparentForInput)
        super().__init__(None, flags)
        if floating:
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
            self.setWindowTitle("HandBridge · 摄像小窗")
            self.setFixedSize(308, 306)
        self.setObjectName("cameraPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        self.title = QLabel("实时画面")
        self.title.setObjectName("sectionTitle")
        header.addWidget(self.title)
        header.addStretch()
        self.rate = QLabel()
        self.rate.setObjectName("muted")
        header.addWidget(self.rate)
        layout.addLayout(header)
        self.video = CameraImage()
        layout.addWidget(self.video, 1)
        row = QHBoxLayout()
        self.sides = []
        for side in ("Left", "Right"):
            tag = QLabel()
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setObjectName("hand" + side)
            tag.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            row.addWidget(tag, 1)
            self.sides.append(tag)
        layout.addLayout(row)
        self.gesture = QLabel()
        self.gesture.setTextFormat(Qt.TextFormat.PlainText)
        self.gesture.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.gesture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.gesture)
        self.clear()

    def clear(self):
        self.video.image = None
        self.video.effect.stop()
        self.video.update()
        self.update_labels("—", "—", 0)
        self.set_gesture("等待手势")

    def update_labels(self, left, right, fps):
        for side, text, tag in zip(("左", "右"), (left, right), self.sides):
            tag.setText(tag.fontMetrics().elidedText(
                f"{side}  {text}", Qt.TextElideMode.ElideRight, max(82, tag.width() - 18)))
        self.rate.setText(f"{fps:.0f} FPS" if fps else "连接中" if self.video.image else "未连接")

    def set_gesture(self, text):
        self.gesture.setText(self.gesture.fontMetrics().elidedText(
            text.replace("\n", "  "), Qt.TextElideMode.ElideRight, max(180, self.width()-32)))

    def set_frame(self, image):
        self.video.image = image
        self.video.update()

    def celebrate(self, name, center, technique=None):
        image = self.video.image
        self.video.effect.play(name, center, image.width() / image.height() if image else None, technique)
