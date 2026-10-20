"""Isolate native camera calls so a blocked driver cannot trap application shutdown."""

import multiprocessing
import queue
import time


def _probe_camera(index, frames, ready, stopped):
    """Camera-free transport check, also used to verify frozen spawn bootstrapping."""
    ready.send(True)
    ready.close()
    frames.put((time.perf_counter(), [[index]]))
    stopped.wait(5)


def _camera_process(index, frames, ready, stopped):
    cap = None
    try:
        import cv2

        cap = cv2.VideoCapture(index)
        opened = cap.isOpened()
        ready.send(opened)
        ready.close()
        if not opened:
            return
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
            try:
                frames.put_nowait((timestamp, frame))
            except queue.Full:
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frames.put_nowait((timestamp, frame))
                except queue.Full:
                    pass
    except Exception as exc:
        try:
            ready.send(False)
        except (OSError, BrokenPipeError):
            pass
        try:
            frames.put_nowait(str(exc))
        except queue.Full:
            pass
    finally:
        if cap is not None:
            cap.release()
        frames.cancel_join_thread()


class ProcessCamera:
    """The small VideoCapture-compatible surface used by the session's reader."""

    def __init__(self, index, *, _target=None, open_timeout=5.0):
        context = multiprocessing.get_context("spawn")
        self._frames = context.Queue(maxsize=1)
        self._stop = context.Event()
        receiving, sending = context.Pipe(duplex=False)
        self._process = context.Process(
            target=_target or _camera_process,
            args=(index, self._frames, sending, self._stop), daemon=True,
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
        self._frames.close()
        self._frames.cancel_join_thread()
