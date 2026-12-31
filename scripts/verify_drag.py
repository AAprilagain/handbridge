"""Live drag diagnostic. The only persisted data are keypoints and gesture telemetry."""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication

from handbridge.dpi import fit_movement_rect
from scripts.reach_probe import Probe

BASE = Path(__file__).resolve().parents[1] / "recordings" / "drag_checks"
SECONDS = 50


class DragProbe(Probe):
    """Reuse the isolated recording backend, camera thumbnail and key controls."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("HandBridge · 捏合拖动测试")
        self.message = "只在本机保存手部关键点和手势数据，不保存画面，不操作桌面"
        self.progress = 0.
        self.mode = ""
        self.drag_count = 0
        self.origin = None
        self.trail = []
        self.last_event = ""
        self.resize(920, 540)

    def begin_recording(self):
        self.folder = BASE / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.folder.mkdir(parents=True)
        self.log = (self.folder / "cursor.csv").open("x", newline="", encoding="utf-8")
        self.rows = csv.writer(self.log)
        self.rows.writerow(("t", "gesture", "phase", "progress", "gap", "x", "y", "events"))
        self.rt.start_recording(self.folder / "hands.jsonl")
        if self.phase != "starting":
            return
        self.rt.set_control_enabled(True)  # Probe uses RecordingBackend, never the OS.
        self.t0 = time.perf_counter()
        self.phase = "running"
        shape = (self.cam.width(), self.cam.height())
        box = fit_movement_rect(self.settings.movement_rect, shape, self.rect_px[2:])
        meta = dict(screen=self.rect_px, preview=shape, boxes=[box], start=self.t0)
        (self.folder / "session.json").write_text(json.dumps(meta), encoding="utf-8")
        print("RUNNING", self.folder, flush=True)

    def feedback(self, result):
        if self.phase != "running":
            return
        self.position = result.cursor
        self.gesture, self.mode = result.gesture, result.pinch_phase
        self.progress = result.progress if self.gesture == "pinch" else 0.
        for event in result.events:
            if event.name == "drag_start":
                self.origin = event.data["x"], event.data["y"]
                self.trail = [self.origin]
                self.drag_count += 1
            elif event.name == "drag_end":
                self.origin = None
                self.last_event = "已松开"
            elif event.name in ("click", "double_click"):
                self.last_event = "识别为单击" if event.name == "click" else "识别为双击"
        if self.origin and self.position:
            self.trail.append(self.position)
        self.rows.writerow((round(time.perf_counter() - self.t0, 4), self.gesture,
                            self.mode, self.progress, result.pinch_ratio,
                            *(result.cursor or ("", "")), " ".join(e.name for e in result.events)))
        self.written += 1
        if self.written % 20 == 0:
            self.log.flush()

    def tick(self):
        try:
            now = time.perf_counter()
            if self.phase == "starting":
                if now > self.deadline:
                    self.fail("摄像头启动超时，请检查是否被占用")
                elif not self.cam.isNull() and self.rt.state == "preview":
                    self.begin_recording()
            if self.phase == "running" and now - self.t0 >= SECONDS:
                self.finish("测试完成")
            self.update()
        except Exception as exc:
            self.fail(str(exc))

    def finish(self, message):
        if self.phase == "done":
            return
        self.phase = "done"
        self.timer.stop()
        self.rt.stop()
        if self.log:
            self.log.close()
        self.cam = QImage()
        self.message = message
        print("END", message, "drags", self.drag_count, "frames", self.written, flush=True)
        self.unsetCursor()
        self.showNormal()
        self.button.setText("关闭")
        self.button.show()
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor("#0c1729"))
            x, y = self.width() / 2, self.height() / 2
            if self.phase == "ready":
                self.text(p, x, y-115, "捏合拖动测试", 30, bold=True)
                self.text(p, x, y-46, "用食指定位，捏住后向右拖，伸直食指放下。再反向拖几次。", 20)
                self.text(p, x, y, "先按习惯试，再试等进度条满后移动整只手。起点不限。", 17, "#75e4d1")
                self.text(p, x, y+49, self.message, 15, "#a8bfd7")
                self.text(p, x, y+184, f"按空格打开摄像头  ·  共 {SECONDS} 秒  ·  Esc 随时结束", 15)
            elif self.phase == "starting":
                self.text(p, x, y, "正在启动摄像头…    请伸出食指", 22)
            elif self.phase == "done":
                self.text(p, x, y-60, self.message[:58], 19)
                self.text(p, x, y+4, f"识别到 {self.drag_count} 次拖动", 25, "#75e4d1", True)
                self.text(p, x, y+53, "测试已停止，可以返回对话。", 16)
            else:
                self.draw_test(p)

    def draw_test(self, p):
        w, h = self.width(), self.height()
        remaining = max(0, SECONDS - int(time.perf_counter() - self.t0))
        self.text(p, w/2, 38, f"已触发 {self.drag_count} 次拖动     ·     剩余 {remaining} 秒     ·     Esc 结束", 16, "#a8bfd7")
        hint = "伸食指定位，捏住后左右拖动，伸直食指放下"
        if self.gesture == "drag":
            hint = "正在拖动   ·   可以握拳移动，伸直食指放下"
        elif self.gesture == "pinch":
            hint = {"ready": "已捏住   ·   移动整只手开始拖动", "approach": "正在靠近   ·   继续捏合",
                    "release": "正在松开", "candidate": "请先分开两指，再重新捏合"}.get(
                        self.mode, "正在捏合   ·   保持到进度条满")
        elif self.gesture == "none":
            hint = "请将手移入画面，伸出食指"
        self.text(p, w/2, 88, hint, 23, "#75e4d1" if self.origin else "#e5effd", True)
        p.fillRect(QRectF(.35*w, 120, .3*w, 6), QColor("#263850"))
        p.fillRect(QRectF(.35*w, 120, .3*w*(1. if self.origin else self.progress), 6), QColor("#75e4d1"))
        p.setPen(QPen(QColor("#486888"), 2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(.28*w, h*.52), QPointF(.72*w, h*.52))
        for x in (.28*w, .72*w):
            p.setPen(QPen(QColor("#648ec1"), 2, Qt.PenStyle.DashLine))
            p.setBrush(QColor("#132744"))
            p.drawEllipse(QPointF(x, h*.52), 50, 50)
            self.text(p, x, .52*h, "左" if x < w/2 else "右", 21, "#bfdaff")
        self.text(p, w/2, h*.65, "左右往返，起点不限   ·   橘圈是实际识别位置，绿线是拖动轨迹", 16, "#a8bfd7")
        self.text(p, w/2, h*.76, self.last_event, 16, "#75e4d1")
        if not self.cam.isNull():
            ch = min(240., .27*h)
            cw = ch*self.cam.width()/self.cam.height()
            p.drawImage(QRectF(w-cw-16, h-ch-16, cw, ch), self.cam)
        p.setPen(QPen(QColor("#69d7bd"), 3))
        for a, b in zip(self.trail, self.trail[1:]):
            p.drawLine(QPointF(a[0]*w, a[1]*h), QPointF(b[0]*w, b[1]*h))
        if self.position:
            pos = QPointF(self.position[0]*(w-1), self.position[1]*(h-1))
            p.setPen(QPen(QColor("#ffa944"), 4))
            p.setBrush(QColor(255, 159, 56, 60))
            p.drawEllipse(pos, 16, 16)


def main():
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = DragProbe()
    window.show()
    window.raise_()
    window.activateWindow()
    print("READY", flush=True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
