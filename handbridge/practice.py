"""A self-contained gesture playground that never sends desktop input."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .profiles import COMBO_LABELS


class PracticeCanvas(QWidget):
    """Render the recognized cursor and consume semantic events locally."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 300)
        self.setObjectName("practiceCanvas")
        self.cursor = None
        self.clicks = 0
        self.drops = 0
        self.scroll_total = 0.0
        self.zoom = 100
        self.dragging = False
        self.box = QPointF(0.23, 0.55)
        self.feedback = "伸食指瞄准圆靶，短捏后松开。捏住蓝块再移手可拖动。"

    def reset(self):
        self.cursor = None
        self.clicks = self.drops = 0
        self.scroll_total = 0.0
        self.zoom = 100
        self.dragging = False
        self.box = QPointF(0.23, 0.55)
        self.feedback = "练习已重置，先试试点击圆形目标"
        self.update()

    def cancel_drag(self):
        self.dragging = False
        self.update()

    def _position(self, cursor):
        return QPointF(cursor[0] * self.width(), cursor[1] * self.height())

    def apply_result(self, result):
        self.cursor = result.cursor
        click_target = QPointF(self.width() * 0.23, self.height() * 0.29)
        for event in result.events:
            event_cursor = (event.data["x"], event.data["y"]) if "x" in event.data and "y" in event.data else self.cursor
            point = self._position(event_cursor) if event_cursor is not None else None
            if event.name in {"click", "double_click"} and point is not None:
                if (point - click_target).manhattanLength() < 72:
                    self.clicks += 1
                    self.feedback = "点击成功！接下来把方块拖入虚线框"
                else:
                    self.feedback = "让光标停在圆形目标上，再短暂捏合"
            elif event.name == "drag_start" and point is not None:
                box = self._position((self.box.x(), self.box.y()))
                self.dragging = QRectF(box.x() - 36, box.y() - 28, 72, 56).contains(point)
                if self.dragging:
                    self.feedback = "可握拳移动到右侧虚线框，伸直食指放下"
            elif event.name == "drag" and self.dragging and event_cursor is not None:
                self.box = QPointF(*event_cursor)
            elif event.name == "drag_end":
                if self.dragging:
                    if event_cursor is not None:
                        self.box = QPointF(*event_cursor)
                    if event.data.get("cancelled"):
                        self.feedback = "拖拽已取消，请重新定位"
                    elif 0.62 <= self.box.x() <= 0.86 and 0.38 <= self.box.y() <= 0.68:
                        self.drops += 1
                        self.feedback = "拖放成功！试试伸出食指与中指，再上下移动手掌"
                    else:
                        self.feedback = "已松开，可再次拖动方块"
                self.dragging = False
            elif event.name == "scroll":
                delta = event.data.get("amount", event.data.get("delta", 0))
                self.scroll_total += float(delta)
                self.feedback = "滚动已响应，页面内容只在练习区内移动"
            elif event.name == "custom_combo":
                self.feedback = f"组合成功 · {event.data['name']}"
            elif event.name in COMBO_LABELS:
                if event.name in {"combo_spread", "combo_together"}:
                    step = 10 if event.name == "combo_spread" else -10
                    self.zoom = max(50, min(200, self.zoom + step))
                    self.feedback = f"{COMBO_LABELS[event.name]} · 练习缩放 {self.zoom}%"
                else:
                    self.feedback = f"组合成功 · {COMBO_LABELS[event.name]}"
        if self.dragging and self.cursor is not None:
            self.box = QPointF(*self.cursor)
        if self.cursor is None:
            self.dragging = False
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        painter.fillRect(self.rect(), QColor("#0c1524"))
        painter.setPen(QPen(QColor("#17263b"), 1))
        for x in range(24, width, 32):
            for y in range(24, height, 32):
                painter.drawPoint(x, y)
        painter.setFont(QFont("Microsoft YaHei UI", 10))
        painter.setPen(QColor("#92a5bd"))
        painter.drawText(QRectF(20, 16, width - 40, 32), Qt.AlignmentFlag.AlignLeft,
                         f"点击 {self.clicks} 次    ·    拖放 {self.drops} 次    ·    滚动 {self.scroll_total:.1f}")
        zoom_center = QPointF(width * .74, height * .25)
        painter.setBrush(QColor("#342b26"))
        painter.setPen(QPen(QColor("#ffb965"), 2))
        radius = min(36., height * .08) * self.zoom / 100
        painter.drawEllipse(zoom_center, radius, radius)
        painter.drawText(QRectF(zoom_center.x() - 54, zoom_center.y() - 14, 108, 28),
                         Qt.AlignmentFlag.AlignCenter, f"{self.zoom}%")
        center = QPointF(width * 0.23, height * 0.29)
        painter.setBrush(QColor("#123946"))
        painter.setPen(QPen(QColor("#48d7df"), 2))
        painter.drawEllipse(center, 42, 42)
        painter.setPen(QColor("#d9f9fa"))
        painter.drawText(QRectF(center.x() - 55, center.y() - 18, 110, 36),
                         Qt.AlignmentFlag.AlignCenter, "捏合点击")
        drop = QRectF(width * 0.62, height * 0.38, width * 0.24, height * 0.30)
        painter.setBrush(QColor("#111e31"))
        painter.setPen(QPen(QColor("#516b8f"), 2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(drop, 14, 14)
        painter.setPen(QColor("#92a5bd"))
        painter.drawText(drop, Qt.AlignmentFlag.AlignCenter, "拖到这里\n伸直食指放下")
        box = self._position((self.box.x(), self.box.y()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#63e2c8") if self.dragging else QColor("#4c82e8"))
        painter.drawRoundedRect(QRectF(box.x() - 36, box.y() - 28, 72, 56), 10, 10)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(QRectF(box.x() - 36, box.y() - 28, 72, 56),
                         Qt.AlignmentFlag.AlignCenter, "拖动我")
        # A moving ruler makes scroll direction and magnitude visible.
        painter.setClipRect(QRectF(width * 0.43, 65, width * 0.10, height - 130))
        offset = int(self.scroll_total * 8) % 30
        for y in range(75 - offset, height, 30):
            painter.setPen(QColor("#375475"))
            painter.drawLine(int(width * 0.45), y, int(width * 0.50), y)
        painter.setClipping(False)
        painter.setPen(QColor("#a9bbd0"))
        painter.drawText(QRectF(20, height - 48, width - 40, 32),
                         Qt.AlignmentFlag.AlignCenter, self.feedback)
        if self.cursor is not None:
            cursor = self._position(self.cursor)
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(QColor(72, 215, 223, 70))
            painter.drawEllipse(cursor, 10, 10)
            painter.drawLine(cursor + QPointF(-15, 0), cursor + QPointF(15, 0))
            painter.drawLine(cursor + QPointF(0, -15), cursor + QPointF(0, 15))
