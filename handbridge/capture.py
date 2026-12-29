"""Isolate native camera calls so a blocked driver cannot trap application shutdown."""

import multiprocessing
import queue
import sys
import time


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


def _open_camera(cv2, index, prefer_directshow):
    """Verify a frame before committing to a Windows capture backend."""
    if sys.platform == "win32" and prefer_directshow:
        candidate = None
        try:
            candidate = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if candidate.isOpened():
                ok, frame = candidate.read()
                if ok and frame is not None:
                    return candidate, (time.perf_counter(), frame)
        except cv2.error:
            pass
        if candidate is not None:
            candidate.release()
    return cv2.VideoCapture(index), None


def _camera_process(index, frames, ready, stopped, *, prefer_directshow=True):
    cap = None
    try:
        import cv2

        cap, initial = _open_camera(cv2, index, prefer_directshow)
        opened = cap.isOpened()
        ready.send(opened)
        ready.close()
        if not opened:
            return
        if initial is not None:
            frames.put(initial)
            initial = None
        failures = 0
        while not stopped.is_set():
            success, frame = cap.read()
            timestamp = time.perf_counter()
            if not success:
                failures += 1
                if failures >= 15:
                    raise RuntimeError("摄像头连续读取失败，请检查连接。")
                stopped.wait(.04)
                continue
            failures = 0
            frames.put((timestamp, frame))
    except Exception as exc:
        try:
            ready.send(False)
        except (OSError, BrokenPipeError):
            pass
        try:
            frames.messages.put_nowait(str(exc))
        except queue.Full:
            pass
    finally:
        if cap is not None:
            cap.release()
        frames.messages.cancel_join_thread()


class ProcessCamera:
    """The small VideoCapture-compatible surface used by the session's reader."""

    def __init__(self, index, *, prefer_directshow=True, _target=None, open_timeout=5.0):
        context = multiprocessing.get_context("spawn")
        self._frames = _FrameMailbox(context)
        self._stop = context.Event()
        receiving, sending = context.Pipe(duplex=False)
        self._process = context.Process(
            target=_target or _camera_process,
            args=(index, self._frames, sending, self._stop), daemon=True,
            kwargs={} if _target else {"prefer_directshow": prefer_directshow},
        )
        self._opened = False
        self.timestamp = None
        self._process.start()
        sending.close()
        try:
            if receiving.poll(open_timeout):
                self._opened = bool(receiving.recv())
        except (EOFError, OSError):
            self._opened = False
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
        self._stop.set()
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
