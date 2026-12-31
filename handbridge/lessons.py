"""Illustrated two-hand lessons. Demos change only the illustration, never the recognizer."""

from dataclasses import dataclass
from math import pi, sin

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .camera_view import GestureEffect, paint_heart
from .custom_combos import step_text
from .profiles import POSE_LABELS


@dataclass(frozen=True)
class Step:
    gesture: str
    title: str
    guide: str
    left: str
    right: str


HEART = Step("combo_heart", "双手比心", "食指弯曲相接，拇指在下方相碰，留出心形空隙。", "heart", "heart")
SPREAD = Step("combo_spread", "双掌分开", "张开双掌，靠近画面中央，再同时向两侧平移。", "open", "open")
TOGETHER = Step("combo_together", "双掌靠近", "保持张掌，两手从两侧向中间靠拢，避免重叠。", "open", "open")
FISTS = Step("combo_fists", "双手握拳", "两手同时握拳，保持至识别确认。", "fist", "fist")
OPEN = Step("combo_open", "同时张掌", "从双拳开始，同时张开两只手并保持。", "open", "open")
CLOSE = Step("combo_close", "同时握拳", "从双掌开始，两只手同时握拳并保持。", "fist", "fist")
LEFT = Step("combo_left_open", "左掌右拳", "左手张掌，右手握拳。双手分开，掌心朝向镜头。", "open", "fist")
RIGHT = Step("combo_right_open", "左拳右掌", "换边，左手握拳，右手张掌。", "fist", "open")


LESSONS = (
    ("比心特效", (HEART,)),
    ("双掌缩放", (SPREAD, TOGETHER)),
    ("握拳与张掌", (FISTS, OPEN, CLOSE)),
    ("左右配合", (LEFT, RIGHT)),
    ("组合挑战", (LEFT, RIGHT, HEART)),
)


def _heart_hand(p, color, fill):
    """One half of the heart, with curved index above three tucked fingers."""
    outline = QPainterPath(QPointF(-155, 64))
    for curve in (
        (-144, 48, -143, 41, -142, 24), (-158, 13, -155, -6, -141, -14),
        (-146, -29, -139, -40, -123, -44), (-123, -58, -114, -65, -98, -67),
        (-72, -91, -29, -88, -5, -45), (5, -26, -12, -17, -25, -32),
        (-57, -68, -97, -39, -75, -6), (-62, 15, -30, 37, -7, 54),
        (7, 65, -3, 80, -21, 72), (-53, 59, -65, 43, -86, 51),
        (-99, 56, -101, 64, -109, 79),
    ):
        outline.cubicTo(*curve)
    outline.closeSubpath()
    p.setPen(QPen(color, 2.4))
    p.setBrush(fill)
    p.drawPath(outline)
    for a, b, c, d in ((-98, -67, -111, -42), (-123, -44, -125, -16), (-141, -14, -133, 9),
                       (-86, 51, -103, 34), (-145, 51, -105, 65)):
        p.drawLine(QPointF(a, b), QPointF(c, d))


def _palm(p, pose, color, fill):
    """Front-facing left palm with the thumb inward, reflected for the right."""
    p.setBrush(fill)
    p.setPen(QPen(color, 2.4))
    p.drawRoundedRect(QRectF(-24, 28, 48, 50), 10, 10)
    p.drawRoundedRect(QRectF(-45, -23, 90, 86), 27, 27)
    count = {"open": 4, "two_finger_scroll": 2, "pointer": 1, "pinch": 1}.get(pose, 0)
    for i, height in enumerate((72, 84, 73, 52)):
        x = 32 - 22*i
        extended = i < count or (pose == "middle_scroll" and i == 1)
        tip = -height if extended else -31 + 2*i
        if pose == "pinch" and i == 0:
            tip = -54
        p.drawRoundedRect(QRectF(x-10, tip, 20, -10-tip if extended else 36), 10, 10)
        if not extended:
            p.drawLine(QPointF(x-4, tip+19), QPointF(x+4, tip+19))
    if pose in ("fist", "heart"):
        p.drawRoundedRect(QRectF(-10, 1, 56, 22), 11, 11)
    else:
        thumb = QPainterPath(QPointF(28, 41))
        if pose == "pinch":
            thumb.cubicTo(65, 20, 81, -32, 46, -44)
            thumb.cubicTo(23, -40, 57, -24, 25, 7)
        else:
            thumb.cubicTo(54, 32, 49, 7, 71, -10)
            thumb.cubicTo(83, -27, 56, -35, 38, 1)
        p.drawPath(thumb)
    p.drawLine(QPointF(-13, 32), QPointF(10, 36))


class Illustration(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(168)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.step = HEART
        self.phase = 1.
        self.mirror = True
        self.effect = GestureEffect(self)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect())
        bg = QRadialGradient(bounds.center(), self.width()*.65)
        bg.setColorAt(0., QColor("#1a3049"))
        bg.setColorAt(1., QColor("#091425"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(bounds, 12, 12)
        p.setPen(QPen(QColor(92, 136, 171, 65), 1.5))
        for x in range(16, self.width(), 22):
            for y in range(16, self.height(), 22):
                p.drawPoint(x, y)
        p.translate(bounds.center())
        scale = min(self.width()/470, self.height()/238)
        p.scale(scale, scale)
        p.translate(0, -10)
        p.setFont(QFont("Microsoft YaHei UI", 11, QFont.Weight.DemiBold))
        step = self.step
        phase = self.phase
        if step == HEART:
            paint_heart(p, QPointF(0, 10), 22 + 6*phase)
        moving = step in (SPREAD, TOGETHER)
        spread = phase if step == SPREAD else 1 - phase
        for side in (-1, 1):
            left = (side == -1) == self.mirror
            pose = step.left if left else step.right
            color = QColor("#55dce8" if left else "#ffbc71")
            fill = QColor("#134655" if left else "#553922")
            x = 119 if not moving else 93 + spread*54
            p.save()
            p.scale(-side, 1)
            if step == HEART:
                p.translate(-42*(1-phase), 0)
                _heart_hand(p, color, fill)
            else:
                p.translate(-x, 0)
                if step in (OPEN, CLOSE) and phase < .45:
                    pose = "open" if pose == "fist" else "fist"
                _palm(p, pose, color, fill)
            p.restore()
            if moving:
                p.save()
                p.scale(side if step == SPREAD else -side, 1)
                p.setPen(QPen(color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(9, 0, 36, 0)
                p.drawLine(36, 0, 28, -8)
                p.drawLine(36, 0, 28, 8)
                p.restore()
            p.setPen(color)
            name = "弯曲相接" if pose == "heart" else POSE_LABELS.get(pose, pose)
            p.drawText(QRectF(side*119-111, 88, 222, 31), Qt.AlignmentFlag.AlignCenter,
                       ("左手  " if left else "右手  ") + name)
        p.end()


class DualPractice(QWidget):
    """A local checklist. Only events from recognition can complete a lesson."""

    def __init__(self):
        super().__init__()
        self.custom = {}
        self.enabled = True
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._animate)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.selection = QComboBox()
        self.selection.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.selection.addItems([f"{i:02}    {name}" for i, (name, _) in enumerate(LESSONS, 1)])
        self.selection.currentIndexChanged.connect(self.reset)
        row.addWidget(self.selection, 1)
        self.demo = QPushButton("播放示范")
        self.demo.clicked.connect(self.toggle_demo)
        row.addWidget(self.demo)
        self.next_button = QPushButton("下一项  →")
        self.next_button.clicked.connect(self._next)
        row.addWidget(self.next_button)
        layout.addLayout(row)
        line = QHBoxLayout()
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setObjectName("sectionTitle")
        line.addWidget(self.title)
        line.addStretch()
        self.counter = QLabel()
        self.counter.setObjectName("metric")
        line.addWidget(self.counter)
        layout.addLayout(line)
        self.image = Illustration()
        layout.addWidget(self.image, 1)
        self.guide = QLabel()
        self.guide.setWordWrap(True)
        self.guide.setObjectName("instruction")
        layout.addWidget(self.guide)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback.setObjectName("metric")
        layout.addWidget(self.feedback)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        self.progress.setFixedHeight(7)
        layout.addWidget(self.progress)
        self.reset()

    def configure(self, rules, enabled, mirror):
        self.image.mirror = mirror
        self.image.update()
        active = {r["name"]: r for r in rules if r["enabled"]}
        if self.custom == active and self.enabled == enabled:
            return
        previous = self.selection.currentText()
        self.custom, self.enabled = active, enabled
        self.selection.blockSignals(True)
        while self.selection.count() > len(LESSONS):
            self.selection.removeItem(len(LESSONS))
        for name in active:
            self.selection.addItem("自定义    " + name, name)
        self.selection.setCurrentIndex(max(0, self.selection.findText(previous)))
        self.selection.blockSignals(False)
        self.reset()

    def _next(self):
        self.selection.setCurrentIndex((self.selection.currentIndex()+1) % self.selection.count())

    def reset(self):
        self.timer.stop()
        self.demo.setText("播放示范")
        self.image.effect.stop()
        self.target = self.selection.currentData()
        if self.target:
            self.steps = tuple(Step("custom_combo", f"自定义组合 · 第 {i} 步",
                                    f"{step_text(s)}，保持 {s['hold']:g} 秒。", s["left"], s["right"])
                               for i, s in enumerate(self.custom[self.target]["steps"], 1))
        else:
            _, self.steps = LESSONS[self.selection.currentIndex()]
        self.index = 0
        self.done = False
        self._display(0)

    def _display(self, index, demo=False):
        step = self.steps[index]
        self.title.setText(step.title)
        self.counter.setText(f"{'示范' if demo else '步骤'}   {index+1} / {len(self.steps)}")
        self.image.step, self.image.phase = step, 1.
        self.image.update()
        self.guide.setText(step.guide)
        self.progress.setValue(1000 if self.done else round(1000*self.index / len(self.steps)))
        if demo:
            self.feedback.setText("正在示范 · 不计入练习进度")
        elif self.done:
            self.feedback.setText("✓  练习完成！可以重新练习或进入下一项。")
        elif not self.enabled:
            self.feedback.setText("请在「手势映射」中启用双手组合识别并保存。")
        elif index:
            self.feedback.setText("✓  上一步完成，继续下一步")
        else:
            self.feedback.setText("跟随图示做动作，保持至识别确认。")

    def toggle_demo(self):
        if self.timer.isActive():
            self.stop_demo()
        else:
            self.demo.setText("停止示范")
            self._demo_index = -1
            self._played_index = -1
            self.clock.start()
            self.timer.start()
            self._animate()

    def _animate(self):
        elapsed = self.clock.elapsed()
        index, local = divmod(elapsed, 2100)
        if index >= len(self.steps):
            self.stop_demo()
            return
        if index != self._demo_index:
            self._demo_index = index
            self._display(index, True)
        self.image.phase = .5-.5*sin(pi*(min(1., local/1050)+.5))
        self.image.update()
        gesture = self.steps[index].gesture
        if gesture == HEART.gesture and local >= 950 and self._played_index != index:
            self._played_index = index
            self.image.effect.play(gesture)

    def stop_demo(self):
        self.timer.stop()
        self.demo.setText("播放示范")
        self.image.effect.stop()
        self._display(self.index)

    def hideEvent(self, event):
        self.stop_demo()
        super().hideEvent(event)

    def apply_result(self, result):
        if not self.enabled or self.timer.isActive():
            return
        for event in result.events:
            if event.name == HEART.gesture:
                self.image.effect.play(event.name)
        if self.done:
            return
        if self.target:
            progress = (result.custom_progress or {}).get(self.target, 0.)
            index = min(len(self.steps)-1, int(progress*len(self.steps)))
            if index != self.index:
                self.index = index
                self._display(index)
            self.progress.setValue(round(1000*progress))
        elif self.steps[self.index] == HEART:
            fraction = result.progress if result.effect == self.steps[self.index].gesture else 0.
            self.progress.setValue(round(1000*(self.index + fraction)/len(self.steps)))
        for event in result.events:
            if self.target and event.data.get("name") != self.target:
                continue
            if event.name == self.steps[self.index].gesture:
                if self.target or self.index+1 == len(self.steps):
                    self.done = True
                    self.index = len(self.steps)-1
                else:
                    self.index += 1
                self._display(self.index)
                if self.done:
                    return
        if self.steps[self.index] == FISTS and result.gesture == "combo_fists":
            self.index += 1
            self._display(self.index)
