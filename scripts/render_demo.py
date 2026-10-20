"""Render all pages and a synthetic-keypoint UI video without camera/desktop input."""

import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont, QFontDatabase, QImage
from PySide6.QtWidgets import QApplication

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.runtime import GestureRuntime
from handbridge.settings import AppSettings, SettingsStore
from handbridge.ui import MainWindow


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts"
    screenshots = output / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    if not QFontDatabase.families():
        QFontDatabase.addApplicationFont(str(fonts / "msyh.ttc"))
    app.setFont(QFont("Microsoft YaHei UI", 10))
    settings = AppSettings()
    backend = RecordingBackend()
    runtime = GestureRuntime(settings, executor=ActionExecutor(backend))
    window = MainWindow(settings, SettingsStore(output / "demo-settings.json"), runtime)
    window.notice.setText("模拟关键点演示 · 无摄像头、无桌面输入；用于展示界面和识别流程。")
    window.show()
    app.processEvents()
    size = window.size()
    writer = cv2.VideoWriter(str(output / "handbridge-demo.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (size.width(), size.height()))
    if not writer.isOpened():
        raise RuntimeError("Cannot open MP4 video writer")
    runtime.start_replay(str(root / "handbridge" / "assets" / "demo.jsonl"))
    start = time.perf_counter()
    captured = set()
    current_page = 0
    timer = QTimer()

    def frame():
        nonlocal current_page
        elapsed = time.perf_counter() - start
        page = 0 if elapsed < 1.8 else 2 if elapsed < 8.5 else 1 if elapsed < 10 else 3
        if page != current_page:
            window._navigate(page)
            current_page = page
        pixmap = window.grab()
        for threshold, name in ((1., "dashboard"), (6.7, "practice"),
                                (9.2, "mappings"), (10.8, "settings")):
            if elapsed >= threshold and name not in captured:
                pixmap.save(str(screenshots / f"{name}.png"))
                captured.add(name)
        image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
            image.height(), image.bytesPerLine() // 4, 4
        )[:, :image.width()]
        bgr = cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
        if (bgr.shape[1], bgr.shape[0]) != (size.width(), size.height()):
            bgr = cv2.resize(bgr, (size.width(), size.height()))
        writer.write(bgr)
        if elapsed >= 12.2:
            timer.stop()
            writer.release()
            window.close()

    timer.timeout.connect(frame)
    timer.start(67)
    app.exec()
    writer.release()
    assert not backend.events, "A demonstration must never execute desktop actions"
    image_dir = root / "docs" / "images"
    media_dir = root / "docs" / "media"
    image_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)
    for screenshot in screenshots.glob("*.png"):
        shutil.copy2(screenshot, image_dir / screenshot.name)
    shutil.copy2(output / "handbridge-demo.mp4", media_dir / "handbridge-demo.mp4")
    print(output / "handbridge-demo.mp4")


if __name__ == "__main__":
    main()
