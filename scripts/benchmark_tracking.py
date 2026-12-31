"""Compare live processing using a local, single-hand image as a 30 Hz source.

Usage: python -m scripts.benchmark_tracking path/to/pointing_up.jpg
No camera, desktop input or network access. Measures up to command dispatch.
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication

from handbridge.actions import ActionExecutor, RecordingBackend
from handbridge.runtime import GestureRuntime
from handbridge.settings import AppSettings


class StaticSource:
    def __init__(self, image):
        frame = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Cannot decode the supplied image")
        h, w = frame.shape[:2]
        scale = min(1., 640 / w, 480 / h)
        if scale < 1.:
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
            h, w = frame.shape[:2]
        x, y = (640 - w) // 2, (480 - h) // 2
        self.image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.image[y:y+h, x:x+w] = frame
        self.next_frame = None

    def isOpened(self):
        return True

    def read(self):
        now = time.perf_counter()
        if self.next_frame is None or self.next_frame < now - .2:
            self.next_frame = now
        self.next_frame += 1 / 30
        time.sleep(max(0., self.next_frame - now))
        self.timestamp = time.perf_counter()
        return True, self.image.copy()

    def release(self):
        pass


class MeasuredRuntime(GestureRuntime):
    def __init__(self, settings, image):
        self.results = []
        super().__init__(settings, capture_factory=lambda _: StaticSource(image),
                         executor=ActionExecutor(RecordingBackend()), window_provider=lambda: "")

    def _publish(self, session, frame, result, metrics, profile, *, thumbnail=None):
        self.results.append((time.perf_counter(), metrics["latency_ms"], result.gesture))
        super()._publish(session, frame, result, metrics, profile, thumbnail=thumbnail)


def wait_for(test, timeout=20.):
    deadline = time.perf_counter() + timeout
    while not test():
        QCoreApplication.processEvents()
        if time.perf_counter() > deadline:
            raise TimeoutError("The runtime failed to produce the expected frames")
        time.sleep(.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    app = QCoreApplication([])
    settings = AppSettings()
    rt = MeasuredRuntime(settings, args.image)
    rt.preview_visible = False
    rt.thumbnail_visible = True
    rt.error_occurred.connect(print)
    rt.start()
    try:
        wait_for(lambda: rt.state == "preview" and len(rt.results) >= 8)
        rt.set_desktop_rect((0, 0, 3840, 2160))
        for active in (False, True, True, False):
            rt.apply_settings(replace(settings, adaptive_pointer=active, single_hand_speedup=active))
            rt.set_control_enabled(True)
            rt.results.clear()
            wait_for(lambda: len(rt.results) >= 72)
            times, lag, gestures = zip(*rt.results[12:72])
            print("adaptive" if active else "classic", "fps", round(59 / (times[-1]-times[0]), 2),
                  "p50/p95 ms", np.round(np.percentile(lag, [50, 95]), 1),
                  "gestures", dict(Counter(gestures)), flush=True)
        rt.set_control_enabled(False)
        rt.set_desktop_rect(None)
        rt.results.clear()
        wait_for(lambda: len(rt.results) >= 5)
    finally:
        rt.stop()
        wait_for(lambda: rt._session is None)
        app.quit()


if __name__ == "__main__":
    main()
