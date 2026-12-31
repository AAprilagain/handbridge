"""Isolate native camera calls so a blocked driver cannot trap application shutdown."""

import logging
import multiprocessing
import os
import queue
import sys
import time
from functools import partial

log = logging.getLogger(__name__)
OPEN_TIMEOUT = 15.0
FALLBACK_TIMEOUT = 5.0


class _FrameMailbox:
    """Single writer, single reader. Send a wakeup instead of pickling BGR pixels."""

    def __init__(self, context, capacity=1920 * 1080 * 3):
        self.messages = context.Queue(maxsize=1)
        self._pixels = context.RawArray("B", capacity)
        self._size = context.RawArray("i", 2)
        self._timestamp = context.RawValue("d", 0)
        self._lock = context.Lock()

    def put(self, item):
        timestamp, frame = item
        # Keep the ordinary queue path for larger frames and synthetic probes.
        if (getattr(frame, "dtype", None) != "uint8" or frame.ndim != 3
                or frame.shape[2] != 3 or frame.nbytes > len(self._pixels)):
            try:
                self.messages.put_nowait(item)
            except queue.Full:
                pass
            return
        import numpy as np

        with self._lock:
            # A pending wakeup also covers every subsequent overwrite. The
            # reader clears the width only after taking its private snapshot.
            np.copyto(np.ndarray(frame.shape, np.uint8, buffer=self._pixels), frame)
            if not self._size[1]:
                try:
                    self.messages.put_nowait(None)
                except queue.Full:
                    return
            self._size[:] = frame.shape[:2]
            self._timestamp.value = timestamp

    def get(self, timeout):
        value = self.messages.get(timeout=timeout)
        if value is not None:
            return value
        import numpy as np

        # Bound the wait even if the native camera process died mid-copy.
        if not self._lock.acquire(timeout=timeout):
            raise RuntimeError("摄像头传输超时。")
        try:
            height, width = self._size
            frame = np.ndarray((height, width, 3), np.uint8, buffer=self._pixels).copy()
            self._size[1] = 0
            return self._timestamp.value, frame
        finally:
            self._lock.release()


def _probe_camera(index, frames, ready, stopped):
    """Camera-free transport check, also used to verify frozen spawn bootstrapping."""
    ready.send(True)
    ready.close()
    frames.put((time.perf_counter(), [[index]]))
    stopped.wait(5)


def _camera_process(index, frames, ready, stopped, *, backend=None):
    """Run one native driver in a dedicated child, including its first read."""
    cap = None
    streaming = False
    try:
        if backend == "MSMF":
            # Limit this setting to the camera child. Some Windows drivers
            # take several extra seconds to initialize hardware transforms.
            os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        import cv2

        if stopped.is_set():
            return
        if backend is None:
            cap = cv2.VideoCapture(index)
        else:
            cap = cv2.VideoCapture(index, getattr(cv2, "CAP_" + backend))
        if not cap.isOpened():
            ready.send(False)
            return
        failures = 0
        while not stopped.is_set():
            success, frame = cap.read()
            timestamp = time.perf_counter()
            if not success or frame is None or frame.size == 0:
                failures += 1
                if failures >= 15:
                    if not streaming:
                        raise RuntimeError("未收到有效首帧")
                    raise RuntimeError("摄像头连续读取失败，请检查连接。")
                stopped.wait(.04)
                continue
            failures = 0
            frames.put((timestamp, frame))
            if not streaming:
                # Some devices open successfully but stall on read(). Only
                # commit to this backend after it has delivered an image.
                ready.send(True)
                ready.close()
                streaming = True
    except Exception as exc:
        if not streaming:
            try:
                ready.send(str(exc) or type(exc).__name__)
            except OSError:
                pass
        else:
            try:
                frames.messages.put_nowait(str(exc))
            except queue.Full:
                pass
    finally:
        ready.close()
        if cap is not None:
            cap.release()
        frames.messages.cancel_join_thread()


def _camera_targets():
    if sys.platform == "win32":
        return tuple((name, partial(_camera_process, backend=name)) for name in ("MSMF", "DSHOW"))
    return (("AUTO", _camera_process),)


def _wait_for_camera(receiving, timeout, cancel):
    """Return an empty string on success, or the reason startup failed."""
    deadline = time.monotonic() + timeout
    while cancel is None or not cancel.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            return f"启动超时（{timeout:g} 秒）"
        try:
            if receiving.poll(min(.05, left) if cancel is not None else left):
                status = receiving.recv()
                if status is True:
                    return ""
                return status if isinstance(status, str) and status else "设备未打开"
        except (EOFError, OSError):
            return "采集进程提前退出"
    return "已取消"


class ProcessCamera:
    """The small VideoCapture-compatible surface used by the session's reader."""

    def __init__(self, index, *, _target=None, open_timeout=OPEN_TIMEOUT, cancel=None,
                 prefer_directshow=False):
        context = multiprocessing.get_context("spawn")
        self._opened = False
        self._closed = True
        self.timestamp = None
        self.backend = None
        self.open_error = ""
        attempts = _camera_targets() if _target is None else (("probe", _target),)
        if prefer_directshow and _target is None:
            attempts = sorted(attempts, key=lambda item: item[0] != "DSHOW")
        for number, (name, target) in enumerate(attempts):
            if cancel is not None and cancel.is_set():
                return
            timeout = min(open_timeout, FALLBACK_TIMEOUT) if number else open_timeout
            started = time.monotonic()
            error = self._try_open(context, index, target, timeout, cancel)
            elapsed = time.monotonic() - started
            if cancel is not None and cancel.is_set():
                self.release()
                return
            if self._opened:
                self.backend = name
                self.open_error = ""
                log.info("camera_ready index=%s backend=%s elapsed=%.3fs", index, name, elapsed)
                return
            log.warning("camera_open_failed index=%s backend=%s elapsed=%.3fs reason=%s",
                        index, name, elapsed, error)
            if self.open_error:
                self.open_error += "，"
            self.open_error += f"{name} {error}"
            if self._process.is_alive():
                # Never let two drivers compete for the device.
                break

    def _try_open(self, context, index, target, timeout, cancel):
        # A killed writer may have died with the mailbox lock held. Each
        # retry needs its own mailbox, event and process.
        self._frames = _FrameMailbox(context)
        self._stop = context.Event()
        receiving, sending = context.Pipe(duplex=False)
        self._process = context.Process(
            target=target,
            args=(index, self._frames, sending, self._stop), daemon=True,
        )
        self._closed = False
        try:
            try:
                self._process.start()
            finally:
                sending.close()
            error = _wait_for_camera(receiving, timeout, cancel)
            self._opened = not error
            return error
        finally:
            receiving.close()
            if not self._opened:
                self.release()

    def isOpened(self):
        return self._opened

    def read(self):
        try:
            value = self._frames.get(timeout=.2)
        except queue.Empty:
            if not self._process.is_alive() and not self._stop.is_set():
                raise RuntimeError("摄像头采集进程已退出。")
            return False, None
        if isinstance(value, str):
            raise RuntimeError(value)
        self.timestamp, frame = value
        return True, frame

    def release(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._process.pid is not None:
            self._process.join(.35)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(1.)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(1.)
        self._opened = False
        self._frames.messages.close()
        self._frames.messages.cancel_join_thread()
