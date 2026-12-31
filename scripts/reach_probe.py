"""HandBridge local reach test. Only the test canvas and its camera preview are recorded."""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from math import hypot
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.dpi import fit_movement_rect, screen_pixels
from handbridge.runtime import GestureRuntime
from handbridge.settings import SettingsStore

STEPS = (("中心", .5, .5), ("左上", .02, .03), ("右上", .98, .03),
         ("右下", .98, .97), ("左下", .02, .97), ("底边中间", .5, .97))
FPS = 15
SECONDS = 4.5
RADIUS = 26
BASE = Path(__file__).resolve().parents[1] / "recordings" / "reach"


class Probe(QWidget):
    def __init__(self, clicks_only=False):
        super().__init__()
        self.title = "底边点击测试" if clicks_only else "边缘与点击复测"
        self.setWindowTitle("HandBridge · " + self.title)
        self.steps = STEPS[3:] if clicks_only else STEPS
        self.duration = 6. if clicks_only else SECONDS
        self.clicks_only = clicks_only
        self.resize(940, 570)
        self.settings = SettingsStore().load()
        self.settings.show_skeleton = True
        self.backend = RecordingBackend()
        self.rt = GestureRuntime(self.settings, self, executor=ActionExecutor(self.backend),
                                 window_provider=lambda: "")
        self.rt.preview_visible = False
        self.rt.thumbnail_visible = True
        self.rt.thumbnail_ready.connect(self.preview)
        self.rt.result_ready.connect(self.feedback)
        self.rt.error_occurred.connect(self.fail)
        self.rt.metrics_changed.connect(self.metrics)
        self.phase = "ready"
        self.message = "只录测试窗口、手势小窗和关键点，不录声音，不操作其他应用"
        self.button = QPushButton("开始测试   ·   空格键", self)
        self.button.setStyleSheet("QPushButton{background:#69e5c3;color:#092035;font: bold 18px "
                                  "'Microsoft YaHei UI';border-radius:12px;}"
                                  "QPushButton:hover{background:#9af3dc;}")
        self.button.clicked.connect(self.start)
        self.video = self.log = None
        self.cam = QImage()
        self.canvas = QImage()
        self.position = None
        self.gesture = "none"
        self.fps = 0.
        self.latency = 0.
        self.click_time = float("-inf")
        self.click_hits = {}
        self.wrist_low = False
        self.written = 0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(32)

    def resizeEvent(self, event):
        self.button.setGeometry((self.width() - 264) // 2, self.height() // 2 + 91, 264, 55)

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key.Key_Escape:
            if self.phase in ("running", "starting"):
                self.finish("已提前结束")
            else:
                self.close()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return) and self.button.isVisible():
            self.start()

    def start(self):
        if self.phase != "ready":
            self.close()
            return
        self.button.hide()
        self.phase = "starting"
        self.deadline = time.perf_counter() + 25
        self.rect_px = screen_pixels(self.screen())
        w, h = self.rect_px[2:]
        scale = min(1600 / w, 1000 / h)
        self.size_px = (int(w * scale / 2) * 2, int(h * scale / 2) * 2)
        self.showFullScreen()
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.rt.set_desktop_rect(self.rect_px)
        self.rt.start()
        self.update()

    def preview(self, data):
        h, w = data.shape[:2]
        self.cam = QImage(data.data, w, h, data.strides[0], QImage.Format.Format_BGR888).copy()

    def feedback(self, result):
        self.gesture = result.gesture
        for event in result.events:
            if self.phase != "running" or event.name not in {"click", "double_click"}:
                continue
            # Use the capture timestamp so a click just before a target
            # change isn't credited to the next one when processing lags.
            index = int((event.timestamp - self.t0) // self.duration)
            if not 0 <= index < len(self.steps):
                continue
            self.click_time = event.timestamp
            _, x, y = self.steps[index]
            w, h = self.size_px
            distance = hypot((event.data["x"] - x) * (w-1), (event.data["y"] - y) * (h-1))
            self.click_hits[index] = self.click_hits.get(index, False) or distance <= RADIUS
        if result.cursor is not None:
            self.position = result.cursor

    def metrics(self, m):
        self.fps, self.latency = m["fps"], m["latency_ms"]
        self.wrist_low = m.get("wrist_low", False)

    def begin_recording(self):
        self.folder = BASE / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.folder.mkdir(parents=True)
        self.video = cv2.VideoWriter(str(self.folder / "reach.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.size_px)
        if not self.video.isOpened():
            raise OSError("无法写入本地视频")
        self.log = (self.folder / "screen.csv").open("w", newline="", encoding="utf-8")
        self.rows = csv.writer(self.log)
        self.rows.writerow(("sec", "mono", "round", "step", "x", "y", "gesture", "fps", "ms"))
        shape = (self.cam.width(), self.cam.height())
        box = fit_movement_rect(self.settings.movement_rect, shape, self.rect_px[2:])
        self.meta = dict(screen=self.rect_px, preview=shape, boxes=[box], steps=self.steps,
                         seconds=self.duration, fps=FPS)
        self.rt.start_recording(self.folder / "hands.jsonl")
        if self.phase != "starting":
            return
        self.rt.set_control_enabled(True)
        self.t0 = time.perf_counter()
        self.meta["start"] = self.t0
        self.phase = "running"
        self.save_meta()
        print("recording", self.folder, flush=True)

    def save_meta(self):
        self.meta["state"] = self.phase
        self.meta["frames"] = self.written
        (self.folder / "session.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def tick(self):
        try:
            if self.phase == "starting":
                if time.perf_counter() > self.deadline:
                    self.fail("摄像头启动超时，请检查其他应用是否占用摄像头")
                elif not self.cam.isNull() and self.rt.state == "preview":
                    self.begin_recording()
            if self.phase != "running":
                return
            now = time.perf_counter()
            t = now - self.t0
            step = int(t / self.duration)
            if step >= len(self.steps):
                self.finish("测试完成")
                return
            if int(FPS * t) < self.written:
                return
            self.canvas = QImage(*self.size_px, QImage.Format.Format_RGB32)
            painter = QPainter(self.canvas)
            try:
                self.scene(painter, t, step)
            finally:
                painter.end()
            image = np.frombuffer(self.canvas.constBits(), np.uint8).reshape(
                self.size_px[1], self.size_px[0], 4)
            frame = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            while self.written <= int(FPS * t):
                self.video.write(frame)
                self.written += 1
            self.rows.writerow((round(t, 4), now, 0, step,
                                *(self.position or ("", "")), self.gesture,
                                round(self.fps, 1), round(self.latency, 1)))
            if self.written % FPS == 0:
                self.log.flush()
            self.update()
        except Exception as exc:
            self.fail(str(exc))

    @staticmethod
    def text(p, x, y, label, px, color="#e5effd", bold=False):
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(px)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        p.drawText(QRectF(x - 650, y - px, 1300, 2 * px), Qt.AlignmentFlag.AlignCenter, label)

    def scene(self, p, t, step):
        w, h = self.size_px
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(0, 0, w, h, QColor("#0e1b2f"))
        p.setPen(QPen(QColor("#1c344a"), 1))
        for x in range(0, w, 80):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, 80):
            p.drawLine(0, y, w, y)
        name, tx, ty = self.steps[step]
        mid = w / 2
        ph = .34 * h
        pw = ph * self.cam.width() / self.cam.height()
        dest = QRectF(mid - pw / 2, h * .027, pw, ph)
        p.drawImage(dest, self.cam)
        self.text(p, mid, h * .405, f"{self.title}     {step+1} / {len(self.steps)}", 21, "#6ae2c0", True)
        click = self.clicks_only or step in (3, 5)
        instruction = "捏合一次再松开" if click else "保持到切换"
        clicked = step in self.click_hits
        msg = f"伸食指指向{name}圆环，{instruction}"
        color = "#e5effd"
        if clicked:
            hit = self.click_hits[step]
            msg = "已命中圆环" if hit else "已识别点击，落点在圆环外"
            color = "#6ae2c0" if hit else "#ffce86"
        self.text(p, mid, h * .625, msg, 29, color, True)
        hint = {"move": "食指移动", "pinch": "捏合", "drag": "拖动", "none": "未检测到手",
                "scroll": "滚动", "pinch_idle": "捏合未定位"}.get(self.gesture, "请单独伸出食指")
        if self.gesture == "pinch":
            hint = "捏合中，请松开"
        elif not clicked and time.perf_counter() - self.click_time < .7:
            hint = "上一处已记录点击"
        self.text(p, mid, h * .695, f"{hint}     ·     {self.fps:.0f} FPS", 21, "#94bbdb")
        msg = ("手腕快出画面了，请抬高一点" if self.wrist_low
               else "到绿框底边就够了，不必继续下压")
        self.text(p, mid, h * .76, msg, 18, "#b9d4ed")
        self.text(p, mid, h * .90, f"●  录制中      {int(len(self.steps)*self.duration-t)+1} 秒    "
                  "·    Esc 结束录制", 19, "#ffbeae")
        p.fillRect(0, h - 6, round(w * ((t % self.duration) / self.duration)), 6, QColor("#69e5c3"))
        target = QPointF(tx * (w - 1), ty * (h - 1))
        p.setPen(QPen(QColor("#6af4ca"), 5))
        p.setBrush(QColor("#234854"))
        p.drawEllipse(target, RADIUS, RADIUS)
        if self.position:
            x, y = self.position
            p.setPen(QPen(QColor("#152139"), 3))
            p.setBrush(QColor("#ffda59"))
            p.drawEllipse(QPointF(x * (w - 1), y * (h - 1)), 13, 13)

    def paintEvent(self, event):
        p = QPainter(self)
        if self.phase == "running" and not self.canvas.isNull():
            p.drawImage(self.rect(), self.canvas)
        else:
            p.fillRect(self.rect(), QColor("#0e1b2f"))
            x, y = self.width() // 2, self.height() // 2
            self.text(p, x, y - 138, "HandBridge     /     " + self.title, 19, "#69e5c3", True)
            if self.phase == "ready":
                task = "对准圆环，拇指和食指轻捏一次再松开" if self.clicks_only else "伸出食指，跟着圆环移动"
                desc = ("共 18 秒。右下、左下、底边中间各单击一次。看到点击提示后等待切换。"
                        if self.clicks_only else "共 27 秒。按提示在右下角和底边中间各捏合一次，然后松开。")
                self.text(p, x, y - 65, task, 32, bold=True)
                self.text(p, x, y - 4, desc, 18)
                self.text(p, x, y + 42, self.message, 16, "#a9c3dd")
                self.text(p, x, y + 184, "按下开始后打开摄像头，Esc 可随时结束", 15, "#a9c3dd")
            elif self.phase == "starting":
                self.text(p, x, y, "正在启动摄像头…    请抬起手，伸出食指", 24)
            else:
                self.text(p, x, y - 50, self.message[:68], 20)
                self.text(p, x, y + 14, "摄像头与录屏已停止，可以返回对话。", 16, "#adc8e2")
        p.end()

    def fail(self, reason):
        if self.phase in {"running", "starting"}:
            self.finish("测试中断  " + str(reason))

    def finish(self, message):
        if self.phase == "done":
            return
        self.phase = "done"
        self.timer.stop()
        self.rt.stop()
        if self.video:
            self.video.release()
        if self.log:
            self.log.close()
        if hasattr(self, "meta"):
            self.meta["end"] = message
            self.meta["click_hits"] = self.click_hits
            self.save_meta()
        if self.clicks_only and self.written:
            message += f"  ·  {len(self.click_hits)} 处有点击，{sum(self.click_hits.values())} 处命中"
        self.cam = self.canvas = QImage()
        self.message = message + ("  ·  已保存在本机" if self.written else "")
        print(self.message, self.written, flush=True)
        self.unsetCursor()
        self.showNormal()
        self.button.setText("关闭")
        self.button.show()
        self.update()

    def closeEvent(self, event):
        if self.phase in ("starting", "running"):
            self.finish("已提前结束")
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Microsoft YaHei UI", 10))
    probe = Probe(clicks_only="--clicks" in sys.argv)
    probe.show()
    probe.raise_()
    probe.activateWindow()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
