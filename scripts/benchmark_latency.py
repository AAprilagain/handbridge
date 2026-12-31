"""Measure camera delivery to verified Windows pointer movement inside a test window."""

import argparse
import json
import sys
from dataclasses import dataclass, fields, replace
from math import copysign
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handbridge.actions import ActionExecutor, WindowsBackend
from handbridge.dpi import to_pixels, virtual_screen
from handbridge.recognition import GestureConfig
from handbridge.settings import SettingsStore
from handbridge.tracking import HandTracker
from scripts.benchmark_filter import BenchmarkRecognizer

HOLD = 5.
INTERVAL = 1.65
TRIALS = 8
END = HOLD + INTERVAL * TRIALS + 1.8


@dataclass(frozen=True)
class Sample:
    frame: int
    captured: float
    ready: float
    confirmed: float
    tracking: bool
    changed: bool
    raw: tuple
    previous: tuple
    current: tuple
    observed: tuple


def percentiles(seconds):
    return np.percentile(np.asarray(seconds) * 1000, [50, 95]).round(3).tolist()


def onset_delays(rows, start):
    """Match a horizontal departure after rest to readback in the same direction."""
    delays = []
    for trial in range(TRIALS):
        cue = start + HOLD + INTERVAL * trial
        segment = [r for r in rows if -.25 <= r.captured - cue < INTERVAL]
        rest = [r for r in segment if r.captured < cue]
        if len(rest) < 4 or len(segment) < len(rest) + 3:
            continue
        x = np.array([r.raw[0] for r in rest])
        if np.ptp(x) > .014 or not .04 < np.median(x) < .96:
            continue
        direction = -1 if trial % 2 == 0 else 1
        finger = direction * (np.array([r.raw[0] for r in segment]) - np.median(x))
        pointer = direction * (np.array([r.observed[0] for r in segment])
                               - np.median([r.observed[0] for r in rest]))
        # A 1% crossing must continue to 2% in one of the next two samples.
        for i in range(len(rest), len(segment) - 2):
            if finger[i] < .01 or max(finger[i+1:i+3]) < .02:
                continue
            if max(pointer[:i]) >= .01:
                break
            for j in range(i, len(segment)):
                if segment[j].captured - segment[i].captured > .3:
                    break
                if not consecutive(segment[j-1], segment[j]):
                    break
                if pointer[j] >= .01 and segment[j].changed:
                    delays.append(segment[j].confirmed - segment[i].captured)
                    break
            break
    return delays


def consecutive(a, b):
    return a.frame + 1 == b.frame and 0 < b.captured - a.captured < .1


def steady_pairs(rows):
    """Qualify by raw input only, independent of the two filters being scored."""
    for i in range(5, len(rows)):
        group = rows[i-5:i+1]
        if (group[0].frame + 5 == group[-1].frame
                and all(consecutive(a, b) for a, b in zip(group, group[1:]))
                and np.max(np.ptp([r.raw for r in group], axis=0)) <= .012
                and all(.02 < value < .98 for r in group for value in r.raw)):
            yield group[-2], group[-1]


def summarize(rows, start):
    moves = [r for r in rows if r.changed]
    report = {"confirmed_frames": len(rows), "changed_frames": len(moves)}
    if start is None or not rows:
        return report
    report["duration_s"] = round(rows[-1].confirmed - start, 2)
    for name, group in (("all", moves), ("track_only", [r for r in moves if r.tracking]),
                        ("regular", [r for r in moves if not r.tracking])):
        if group:
            report[name] = {
                "n": len(group),
                "frame_to_ready_ms_p50_p95": percentiles([r.ready - r.captured for r in group]),
                "ready_to_readback_ms_p50_p95": percentiles([r.confirmed - r.ready for r in group]),
                "frame_to_readback_ms_p50_p95": percentiles([r.confirmed - r.captured for r in group]),
            }
    delays = onset_delays(rows, start)
    report["onsets"] = len(delays)
    if delays:
        report["onset_ms"] = np.round(np.array(delays) * 1000, 2).tolist()
        report["onset_median_ms"] = round(float(np.median(delays)) * 1000, 2)

    pairs = [(a, b) for a, b in zip(rows, rows[1:]) if consecutive(a, b)]
    if pairs:
        report["frame_interval_ms_p50_p95"] = percentiles([b.captured-a.captured for a, b in pairs])
    hold = [(a, b) for a, b in pairs if start + 1 <= a.captured and b.captured < start + HOLD]
    for name, group in (("hold", hold), ("steady", list(steady_pairs(rows)))):
        stats = report[name] = {"pairs": len(group)}
        if len(group) < 10:
            continue
        for key in ("raw", "previous", "current"):
            steps = np.array([np.subtract(getattr(b, key), getattr(a, key)) for a, b in group])
            steps *= [1920, 1080]
            stats[key + "_median_step_px"] = np.median(abs(steps), axis=0).round(3).tolist()
            stats[key + "_rms_step_px"] = np.sqrt((steps**2).mean(axis=0)).round(3).tolist()
    return report


class PreviousPointer:
    """Frozen previous output stage for comparing jitter on identical observations."""

    def __init__(self, response):
        self.quiet = (.0018 * (1 - response), .0028 * (1 - response))
        self.reset()

    def reset(self):
        self.previous = None
        self.velocity = (0., 0.)

    def update(self, target, filtered, dt, age):
        if not (0 < dt <= .100 and 0 <= age <= .080):
            self.reset()
            return filtered
        if self.previous is None:
            self.previous, self.shown = target, filtered
            return filtered
        velocity = tuple((v - p) / dt for v, p in zip(target, self.previous))
        shown = []
        for i, position in enumerate(filtered):
            v, old = velocity[i], self.velocity[i]
            speed = min(abs(v), abs(old))
            if v * old > 0 and speed > .08 and abs(v) >= .55 * abs(old):
                confidence = min(1., (speed - .08) / .12)
                position += copysign(min(.012, min(age, dt * .5, .016) * speed * confidence), v)
            elif max(abs(v), abs(old)) < .12:
                delta, radius = position - self.shown[i], self.quiet[i]
                if radius > 0 and abs(delta) < 2 * radius:
                    position = self.shown[i] + delta * max(dt / (.20 + dt), abs(delta) / radius - 1)
            shown.append(max(0., min(1., position)))
        self.previous, self.velocity, self.shown = target, velocity, tuple(shown)
        return self.shown


class Probe(ActionExecutor):
    """Whitelist pointer moves, remap to the client area and verify actual OS positions."""

    def __init__(self, settings, region, backend):
        super().__init__(backend)
        self.region = region
        self.reference = BenchmarkRecognizer(GestureConfig(**{
            f.name: getattr(settings, f.name) for f in fields(GestureConfig) if hasattr(settings, f.name)
        }))
        self.frame = self.invalid = self.streak = 0
        self.start = self.last = self.origin = None
        self.rows = []
        self.previous_frame = self.side = None

    def observe(self, hands, tracking):
        self.frame += 1
        self.sample = hands.primary
        self.tracking = tracking

    def execute(self, event, profile, profile_name="default"):
        if event.name != "move" or event.timestamp != self.sample.timestamp:
            return
        ready = perf_counter()
        t = event.timestamp
        if self.start is not None and ready - self.start >= END:
            return
        box = self.region()
        if box is None:
            return
        current = (event.data["x"], event.data["y"])
        expected = to_pixels(*current, rect=box)
        left, top, w, h = virtual_screen()
        x, y = (expected[0] - left) / (w - 1), (expected[1] - top) / (h - 1)
        if not (0 < x < 1 and 0 < y < 1):
            return
        before = self.backend._cursor_point()
        if before is None:
            return
        if self.origin is None:
            self.origin = before
        super().execute(replace(event, data={"x": x, "y": y}), {"move": "mouse_move"})
        actual = self.backend._cursor_point()
        confirmed = perf_counter()
        if actual != expected:
            self.invalid += 1
            self.streak = 0
            return
        self.last = actual
        if self.previous_frame != self.frame - 1 or self.side != self.sample.handedness:
            self.reference.reset()
            self.reference._live_pointer = PreviousPointer(self.reference.config.smoothing)
            self.streak = 0
        self.previous_frame, self.side = self.frame, self.sample.handedness
        old = self.reference.process(self.sample, frame_age=ready - t)
        if old.gesture != "move":
            self.streak = 0
            return
        self.streak += 1
        if self.start is None:
            if self.streak < 5:
                return
            self.start = t
        tip = self.sample.landmarks[8]
        observed = ((actual[0] - box[0]) / (box[2] - 1), (actual[1] - box[1]) / (box[3] - 1))
        self.rows.append(Sample(self.frame, t, ready, confirmed, self.tracking, before != actual,
                                self.reference._map(tip.x, tip.y), old.cursor, current, observed))

def run():
    import ctypes
    from ctypes import wintypes

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap, QShortcut
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

    from handbridge.runtime import GestureRuntime

    app = QApplication([])
    window = QWidget()
    window.setWindowTitle("HandBridge  ·  Windows 指针响应实测")
    window.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    layout = QVBoxLayout(window)
    guide = QLabel("准备摄像头，请只伸直食指")
    view = QLabel()
    view.setFixedSize(640, 360)
    status = QLabel("仅移动指针，不点击，不录制    ·    按 Esc 退出")
    for label in (guide, view, status):
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label, alignment=Qt.AlignmentFlag.AlignCenter)
    window.setStyleSheet("QWidget {background:#122238;color:#ecf6ff;font:16px 'Microsoft YaHei'}")
    guide.setStyleSheet("font-size:23px;color:#67edf1;font-weight:bold")
    view.setStyleSheet("background:#e4eff6;color:#152743;font-size:26px")
    window.setFixedSize(720, 480)
    shortcut = QShortcut(Qt.Key.Key_Escape, window)
    shortcut.activated.connect(window.close)
    window.show()
    window.raise_()
    window.activateWindow()
    app.processEvents()
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    hwnd = int(window.winId())

    def region():
        if user.GetForegroundWindow() != hwnd or any(user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4)):
            return None
        rect = wintypes.RECT()
        point = wintypes.POINT()
        handle = wintypes.HWND(hwnd)
        if not user.GetClientRect(handle, ctypes.byref(rect)) or not user.ClientToScreen(
                handle, ctypes.byref(point)):
            return None
        w, h = rect.right, rect.bottom
        if w > 100 and h > 100:
            return point.x + w//10, point.y + h//5, w*8//10, h*3//5

    settings = SettingsStore().load()
    probe = Probe(settings, region, WindowsBackend())

    class TimedTracker(HandTracker):
        def process(self, frame, timestamp):
            hands = super().process(frame, timestamp)
            tracking = (self.detector.track_only if self.paced_search
                        else self.backend == "fast" and self._skipped > 0)
            probe.observe(hands, tracking)
            return hands

    runtime = GestureRuntime(settings, executor=probe, tracker_factory=TimedTracker)
    errors = []
    runtime.error_occurred.connect(errors.append)

    def preview(frame):
        image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                       QImage.Format.Format_BGR888)
        view.setPixmap(QPixmap.fromImage(image).scaled(
            view.size(), Qt.AspectRatioMode.KeepAspectRatio))

    runtime.frame_ready.connect(preview)
    started = perf_counter()

    def tick():
        if runtime.state in ("error", "paused") or perf_counter() - started > 58:
            window.close()
            return
        if runtime.state == "preview":
            runtime.set_control_enabled(True)
        if probe.start is None:
            if user.GetForegroundWindow() != hwnd:
                guide.setText("请点击测试窗口，让它成为前台窗口")
            elif runtime.state == "controlling":
                guide.setText("伸直食指，其余手指收起，手放在画面中央")
            return
        phase = perf_counter() - probe.start
        if phase >= END or user.GetForegroundWindow() != hwnd:
            window.close()
            return
        runtime.preview_visible = False
        trial = int((phase - HOLD) // INTERVAL)
        if trial < 0:
            guide.setText(f"已识别，保持不动   {int(HOLD - phase) + 1} 秒")
            view.setText("现在不要移动，保持指尖静止\n\n等箭头出现再移动")
        elif trial < TRIALS:
            guide.setText(f"保持食指伸直，移动后停稳    {trial+1} / {TRIALS}")
            view.setText("←    向左移动，然后停住" if trial % 2 == 0 else "向右移动，然后停住    →")
        else:
            guide.setText("最后保持不动，即将结束")
            view.setText("停稳")
        state = "指针有效" if probe.rows and perf_counter() - probe.rows[-1].confirmed < .35 else "请伸直食指"
        status.setText(f"{state}    ·    仅移动窗口内的指针    ·    按 Esc 退出")

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(33)
    runtime.start()
    try:
        app.exec()
    finally:
        timer.stop()
        runtime.stop()
        if probe.last is not None and probe.backend._cursor_point() == probe.last:
            user.SetCursorPos(*probe.origin)
        if runtime._session is not None:
            runtime._session.thread.join(8)
        runtime._poll()
    if errors:
        raise RuntimeError(errors[0])
    return {
        "backend": settings.tracker_backend, "smoothing": settings.smoothing,
        "adaptive": settings.adaptive_pointer, "readback_mismatches": probe.invalid,
        "target": "Windows GetCursorPos, no display refresh or camera exposure timing",
        "onset": "first delivered frame crossing 1% after rest to matching OS pointer threshold",
        "jitter": "same-frame coordinates scaled to 1920x1080 before pixel rounding",
        "steady_rule": "six valid frames with <=1.2% raw range per axis away from edges",
        **summarize(probe.rows, probe.start),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move-cursor", required=True, action="store_true",
                        help="Move the system pointer inside the test window, without clicks.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("此实测需要 Windows 桌面。")
    result = run()
    summary = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
