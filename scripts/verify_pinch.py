"""Self-paced single-hand check, using the application pipeline and memory-only actions."""

import csv
import sys
import time
from datetime import datetime
from math import hypot
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication

from scripts import reach_probe as rp

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "recordings" / "pinch_checks"
LIMIT = 16.0
RADIUS = 26


class Quick(rp.Probe):
    def __init__(self):
        super().__init__(clicks_only=True)
        self.title = "点击复位验证"
        self.setWindowTitle("HandBridge · 点击复位验证")
        self.settings.adaptive_pointer = True
        self.settings.single_hand_speedup = True
        self.rt.apply_settings(self.settings)
        self.steps = (("中央", 0.5, 0.5), ("右下", 0.91, 0.84), ("底边", 0.5, 0.97))
        self.duration = LIMIT
        self.k = 0
        self.wait = 0.0
        self.frames = []
        self.click_data = []
        self.starts = [0.0]
        self.hit_time = None
        self.aim = False
        self.pinch = 0.0
        self.return_at = 0.0

    def start(self):
        super().start()
        self.deadline = time.perf_counter() + 35.0

    def preview(self, data):
        if self.cam.isNull():
            self.wait = time.perf_counter() + 2
        super().preview(data)

    def begin_recording(self):
        if time.perf_counter() < self.wait:
            self.update()
            return
        super().begin_recording()
        if self.phase != "running":
            return
        self.meta.update(
            source="live_verification",
            radius=RADIUS,
            canvas=self.size_px,
            smoothing=self.settings.smoothing,
            pinch_close=self.settings.pinch_close,
            pinch_open=self.settings.pinch_open,
            step_base=1,
            starts=self.starts,
            clicks=self.click_data,
            adaptive_pointer=True,
            single_hand_speedup=True,
            local_start=datetime.now().astimezone().isoformat(),
        )
        self.save_meta()

    def distance(self, xy, k):
        _, x, y = self.steps[k]
        return hypot((xy[0] - x) * (self.size_px[0] - 1), (xy[1] - y) * (self.size_px[1] - 1))

    def feedback(self, r):
        self.gesture = r.gesture
        self.position = r.cursor
        if self.phase != "running":
            return
        now = time.perf_counter()
        self.pinch = r.pinch_ratio
        self.frames.append(
            (
                round(now - self.t0, 5),
                self.k + 1,
                r.gesture,
                *(r.cursor or ("", "")),
                r.pinch_ratio,
                "|".join(e.name for e in r.events),
            )
        )
        self.aim = bool(
            r.cursor and r.gesture == "move" and self.distance(r.cursor, self.k) <= RADIUS
        )
        for e in r.events:
            if e.name not in ("click", "double_click", "drag_start", "drag_end"):
                continue
            t = e.timestamp - self.t0
            if t < 0:
                continue
            k = sum(s <= t for s in self.starts) - 1
            pt = e.data.get("x"), e.data.get("y")
            if None in pt:
                continue
            err = self.distance(pt, k)
            clicked = e.name in ("click", "double_click")
            self.click_data.append(
                dict(
                    sec=t,
                    target=k + 1,
                    event=e.name,
                    error_px=round(err, 3),
                    x=pt[0],
                    y=pt[1],
                    hit=clicked and err <= RADIUS,
                )
            )
            if clicked and k == self.k:
                self.click_hits[k] = self.click_hits.get(k, False) or err <= RADIUS
                if err <= RADIUS and self.hit_time is None:
                    self.hit_time = now
                self.return_at = now + 1

    def tick(self):
        if self.phase != "running":
            return super().tick()
        try:
            now = time.perf_counter()
            t = now - self.t0
            if (self.hit_time and now - self.hit_time > 0.95) or t - self.starts[-1] >= LIMIT:
                if self.k + 1 == len(self.steps):
                    self.finish("已完成")
                    return
                self.k += 1
                self.hit_time = None
                self.return_at = 0
                self.aim = False
                self.starts.append(t)
                self.save_meta()
            if int(t * rp.FPS) < self.written:
                return
            w, h = self.size_px
            self.canvas = QImage(w, h, QImage.Format.Format_RGB32)
            p = QPainter(self.canvas)
            try:
                self.draw_test(p, now, t)
            finally:
                p.end()
            image = np.frombuffer(self.canvas.constBits(), np.uint8).reshape(h, w, 4)
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            while self.written <= int(t * rp.FPS):
                self.video.write(bgr)
                self.written += 1
            self.rows.writerow(
                (
                    round(t, 4),
                    now,
                    0,
                    self.k + 1,
                    *(self.position or ("", "")),
                    self.gesture,
                    round(self.fps, 1),
                    round(self.latency, 1),
                )
            )
            if self.written % 15 == 0:
                self.log.flush()
            self.update()
        except Exception as e:
            self.fail(str(e))

    def draw_test(self, p, now, t):
        w, h = self.size_px
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(0, 0, w, h, QColor("#0e1b2f"))
        height = 0.34 * h
        width = height * self.cam.width() / self.cam.height()
        p.drawImage(QRectF((w - width) / 2, h * 0.035, width, height), self.cam)
        name, x, y = self.steps[self.k]
        self.text(p, w / 2, h * 0.41, f"第 {self.k + 1} / 3 个目标   ·   {name}", 24, "#a9ccd8")
        msg = "伸食指，把黄点移入圆环"
        if self.hit_time:
            msg = "已命中，稍后自动换位"
        elif now < self.return_at:
            msg = "点击在圈外，请再试一次"
        elif self.gesture == "pinch":
            msg = "正在捏合，请松开"
        elif self.gesture == "none":
            msg = "请把一只手放进画面"
        elif self.aim:
            msg = "对准了！拇指和食指轻捏一次，马上松开"
        elif self.gesture != "move":
            msg = "伸直食指，收起中指和无名指"
        self.text(
            p, w / 2, h * 0.65, msg, 31, "#69e5c3" if self.aim or self.hit_time else "#f0f3ff", True
        )
        gap = "—" if self.pinch is None else f"{self.pinch:.2f}"
        self.text(
            p,
            w / 2,
            h * 0.735,
            f"指距 {gap}     ·     {self.fps:.0f} FPS     ·     剩余 {max(0, int(LIMIT - t + self.starts[-1]) + 1)} 秒",
            21,
            "#b9cfe6",
        )
        self.text(p, w / 2, h * 0.825, "录制中     ·     Esc 可提前结束", 18, "#ffccba")
        p.setPen(QPen(QColor("#66edc7"), 5))
        p.setBrush(QColor("#297765" if self.aim else "#203a50"))
        p.drawEllipse(QPointF(x * (w - 1), y * (h - 1)), RADIUS, RADIUS)
        if self.position:
            p.setPen(QPen(QColor("#0d1c2a"), 3))
            p.setBrush(QColor("#ffda59"))
            p.drawEllipse(QPointF(self.position[0] * (w - 1), self.position[1] * (h - 1)), 10, 10)

    def paintEvent(self, event):
        if self.phase != "ready":
            return super().paintEvent(event)
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0e1b2f"))
        x, y = self.width() // 2, self.height() // 2
        self.text(p, x, y - 150, "HAND BRIDGE   /   点击复位验证", 21, "#69e5c3", True)
        self.text(p, x, y - 86, "将黄点移入绿圈，再轻捏一次", 32, bold=True)
        self.text(p, x, y - 18, "中央、右下、底边共三处。松开后看落点，圈外可以重试。", 19)
        self.text(p, x, y + 22, "每处最多 16 秒，命中后自动换位。全程只伸一只手。", 17, "#a9c3dd")
        self.text(p, x, y + 60, "仅录测试界面、手势小窗和关键点到本机，不录声音。", 16, "#a9c3dd")
        self.text(p, x, y + 187, "按空格开摄像头，Esc 结束", 16, "#adc8e2")
        p.end()

    def finish(self, message):
        if self.phase == "running":
            self.meta["elapsed"] = time.perf_counter() - self.t0
            try:
                with (self.folder / "recognition.csv").open(
                    "w", encoding="utf-8-sig", newline=""
                ) as f:
                    w = csv.writer(f)
                    w.writerow(("sec", "step", "gesture", "x", "y", "pinch_ratio", "events"))
                    w.writerows(self.frames)
            except OSError as exc:
                message = f"轨迹保存失败  {exc}"
        super().finish(message)


def main(output=DEFAULT_OUTPUT):
    rp.BASE = output
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Microsoft YaHei UI", 10))
    probe = Quick()
    probe.show()
    probe.raise_()
    probe.activateWindow()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
