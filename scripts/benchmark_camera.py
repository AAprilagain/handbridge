"""Local pointer comparison. No recordings, global hotkeys or desktop input."""

import json
import sys
from dataclasses import fields
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handbridge.capture import ProcessCamera
from handbridge.recognition import GestureConfig
from handbridge.settings import SettingsStore
from handbridge.tracking import HandTracker, draw_hands
from scripts.benchmark_filter import BenchmarkRecognizer


def summarize(rows):
    """Each row holds time, phase, age, visible hands and three x,y positions."""
    data = np.asarray(rows, dtype=float)
    if len(data) < 2:
        return {"frames": len(data)}
    times, phase, ages, hands = data[:, :4].T
    xy = data[:, 4:].reshape(-1, 3, 2)
    valid = np.isfinite(xy).all(axis=(1, 2))
    gaps = np.diff(times)
    report = {
        "frames": len(data), "with_hand": int((hands > 0).sum()),
        "pointer_frames": int(valid.sum()),
        "fps": round(1 / gaps.mean(), 2),
        "frame_gap_ms_p50_p95": np.percentile(gaps * 1000, [50, 95]).round(2).tolist(),
        "processing_ms_p50_p95": np.percentile(ages * 1000, [50, 95]).round(2).tolist(),
    }
    # Skip the settling interval and exclude missing or interrupted samples.
    hold = (phase >= 1) & (phase < 6)
    pairs = valid[:-1] & valid[1:] & (gaps > 0) & (gaps < .1)
    still = pairs & hold[:-1] & hold[1:]
    steps = abs(np.diff(xy, axis=0)[still]) * [1920, 1080]
    report["hold_pairs"] = len(steps)
    if len(steps) >= 10:
        report["median_step_px_1920x1080"] = dict(zip(
            ("raw", "filtered", "live"), np.median(steps, axis=0).round(3).tolist()))

    # Approximate tip position at processing completion by interpolation
    # between adjacent camera samples. Future frames are used for scoring only.
    errors = []
    for i in range(1, len(data) - 1):
        if not (6.5 <= phase[i] < 12 and pairs[i - 1] and pairs[i] and 0 <= ages[i] < gaps[i]):
            continue
        a, b, c = xy[i - 1:i + 2, 0, 0]
        speed = (c - b) / gaps[i]
        if abs(speed) < .12 or (b - a) * speed <= 0 or not .02 < b < .98:
            continue
        future = b + ages[i] * speed
        errors.append(abs(xy[i, 1:, 0] - future) * 1920)
    report["moving_samples"] = len(errors)
    if len(errors) >= 10:
        report["estimated_median_horizontal_error_px_1920"] = dict(zip(
            ("filtered", "live"), np.median(errors, axis=0).round(2).tolist()))
    return report


def main():
    import cv2
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

    app = QApplication([])
    window = QWidget()
    window.setWindowTitle("HandBridge  ·  摄像头实测  ·  不录制、不控制鼠标")
    window.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    layout = QVBoxLayout(window)
    guide = QLabel("正在准备摄像头，请伸直食指，收起其余手指")
    view = QLabel()
    status = QLabel("关闭窗口即可结束测试")
    for widget in (guide, view, status):
        layout.addWidget(widget)
    window.setStyleSheet("QWidget {background:#0e1c31;color:#f3f8ff;font:16px 'Microsoft YaHei'}")
    guide.setStyleSheet("font-size:20px;color:#67edf1;font-weight:bold")
    window.resize(675, 590)
    window.show()
    app.processEvents()
    settings = SettingsStore().load()
    config = GestureConfig(**{f.name: getattr(settings, f.name) for f in fields(GestureConfig)
                              if hasattr(settings, f.name)})
    live, reference = BenchmarkRecognizer(config), BenchmarkRecognizer(config)
    tracker = HandTracker(settings.tracker_backend, settings.dominant_hand, mirrored=settings.mirror)
    camera = None
    rows = []
    try:
        camera = ProcessCamera(settings.camera_index, prefer_directshow=settings.prefer_directshow)
        if not camera.isOpened():
            raise RuntimeError("无法打开摄像头，请检查设备是否被占用。")
        start = perf_counter()
        ready = None
        side = None
        streak = 0
        while window.isVisible() and perf_counter() - start < 48:
            app.processEvents()
            ok, frame = camera.read()
            if not ok:
                continue
            t = camera.timestamp
            if settings.mirror:
                frame = cv2.flip(frame, 1)
            hands = tracker.process(frame, t)
            sample = hands.primary
            if side != sample.handedness:
                live.reset()
                reference.reset()
                side = sample.handedness
                streak = 0
            current = live.process(sample, frame_age=perf_counter() - t)
            tracker.pointer_active = current.gesture == "move"
            age = perf_counter() - t
            old = reference.process(sample)
            moving = current.gesture == old.gesture == "move"
            streak = streak + 1 if moving else 0
            if ready is None and streak >= 4:
                ready = t
            phase = -1 if ready is None else t - ready
            coords = [np.nan] * 6
            if moving and streak > 1:
                tip = sample.landmarks[8]
                coords = [*live._map(tip.x, tip.y), *old.cursor, *current.cursor]
            rows.append([t, phase, age, len(hands.visible), *coords])
            if phase < 0:
                message, left = "请把整只手放入框内，只伸直食指", 30 - (t - start)
            elif phase < 6:
                message, left = "已识别，请保持食指不动", 6 - phase
            elif phase < 12:
                message, left = "请保持食指伸直，左右平移手掌", 12 - phase
            else:
                message, left = "请停住，保持食指不动", 16 - phase
            if left <= 0:
                break
            guide.setText(f"{message}    {int(left) + 1} 秒")
            state = "指针有效" if moving else ("请收起其他手指" if sample.landmarks else "未检测到操作手")
            status.setText(f"{state}   ·   处理 {age * 1000:.0f} ms   ·   关闭窗口即可停止")
            draw_hands(frame, hands, settings.movement_rect)
            image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                           QImage.Format.Format_BGR888)
            view.setPixmap(QPixmap.fromImage(image).scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio))
            app.processEvents()
    finally:
        if camera is not None:
            camera.release()
        tracker.close()
        window.close()
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
