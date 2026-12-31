"""Use child processes without cameras to verify driver isolation and termination."""

import multiprocessing
import queue
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from handbridge import capture
from handbridge.capture import ProcessCamera, _FrameMailbox


def cooperative_camera(index, frames, ready, stopped):
    ready.send(True)
    ready.close()
    frames.put((1.25, [[index]]))
    stopped.wait(5)


def blocked_camera(index, frames, ready, stopped):
    ready.send(True)
    ready.close()
    time.sleep(30)


def never_opens(index, frames, ready, stopped):
    time.sleep(30)


def rejects_camera(index, frames, ready, stopped):
    frames.put((.5, [[-1]]))
    ready.send(False)
    ready.close()


def exits_early(index, frames, ready, stopped):
    ready.close()


def stream_frames(index, frames, ready, stopped):
    for i in range(1, 8):
        frames.put((i / 10, np.full((48, 64, 3), i, dtype=np.uint8)))
    ready.send(True)
    ready.close()
    stopped.wait(5)


def test_shared_frame_skips_backlog_and_pairs_pixels_with_capture_time():
    camera = ProcessCamera(0, _target=stream_frames)
    try:
        assert camera.isOpened()
        ok, frame = camera.read()
        assert ok and camera.timestamp == .7
        assert frame.shape == (48, 64, 3) and np.all(frame == 7)
        assert camera.read() == (False, None)
    finally:
        camera.release()


def test_frame_snapshots_survive_overwrites_and_large_frame_fallback():
    slot = _FrameMailbox(multiprocessing.get_context("spawn"), capacity=60)
    try:
        source = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        slot.put((.1, source[:, ::-1]))
        t, first = slot.get(timeout=1)
        assert t == .1 and np.array_equal(first, source[:, ::-1])
        for t, shape in [(.2, (3, 4, 3)), (.3, (5, 6, 3)), (.4, (4, 5, 3))]:
            next_frame = np.full(shape, 128, dtype=np.uint8)
            slot.put((t, next_frame))
            stamp, received = slot.get(timeout=1)
            assert stamp == t and np.array_equal(received, next_frame)
        assert np.array_equal(first, source[:, ::-1])
        with pytest.raises(queue.Empty):
            slot.get(timeout=.02)
    finally:
        slot.messages.close()
        slot.messages.join_thread()


def test_camera_transports_timestamp_and_releases_cooperatively():
    camera = ProcessCamera(4, _target=cooperative_camera)
    try:
        assert camera.isOpened()
        success, frame = camera.read()
        assert success and frame == [[4]]
        assert camera.timestamp == 1.25
    finally:
        camera.release()
    assert not camera._process.is_alive()


def test_a_permanently_blocked_driver_cannot_trap_shutdown():
    camera = ProcessCamera(0, _target=blocked_camera)
    assert camera.isOpened()
    started = time.perf_counter()
    camera.release()
    assert time.perf_counter() - started < 2
    assert not camera._process.is_alive()


def test_blocked_camera_open_is_bounded_and_child_is_reaped():
    camera = ProcessCamera(0, _target=never_opens, open_timeout=.1)
    assert not camera.isOpened()
    assert not camera._process.is_alive()
    assert "超时" in camera.open_error


@pytest.mark.parametrize("platform,override,expected", [
    ("win32", None, "0"), ("win32", "1", "1"), ("linux", None, None),
])
def test_camera_backend_selection_and_first_frame_handshake(monkeypatch, platform, override, expected):
    key = "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"
    env = {} if override is None else {key: override}
    monkeypatch.setattr(capture, "os", SimpleNamespace(environ=env))
    monkeypatch.setattr(capture, "sys", SimpleNamespace(platform=platform))
    driver = Mock()
    driver.isOpened.return_value = True
    cv = SimpleNamespace(VideoCapture=Mock(return_value=driver), CAP_MSMF=1, CAP_DSHOW=2)
    monkeypatch.setitem(sys.modules, "cv2", cv)
    targets = capture._camera_targets()
    assert [name for name, _ in targets] == (["MSMF", "DSHOW"] if platform == "win32" else ["AUTO"])
    for name, target in targets:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        frames, ready, stop = Mock(), Mock(), Mock()
        stop.is_set.return_value = False

        def put(item):
            assert item[1] is image
            ready.send.assert_not_called()
            stop.is_set.return_value = True

        frames.put.side_effect = put
        driver.reset_mock()
        driver.read.side_effect = [(False, None), (True, None), (True, np.empty(0)), (True, image)]
        target(3, frames, ready, stop)
        args = (3,) if name == "AUTO" else (3, getattr(cv, "CAP_" + name))
        cv.VideoCapture.assert_called_with(*args)
        assert env.get(key) == expected
        ready.send.assert_called_once_with(True)
        driver.release.assert_called_once_with()
        assert driver.read.call_count == 4


@pytest.mark.parametrize("prefer,expected", [(False, "MSMF"), (True, "DSHOW")])
def test_preferred_backend_is_attempted_first(monkeypatch, prefer, expected):
    targets = (("MSMF", cooperative_camera), ("DSHOW", cooperative_camera))
    monkeypatch.setattr(capture, "_camera_targets", lambda: targets)
    camera = ProcessCamera(2, prefer_directshow=prefer)
    try:
        assert camera.isOpened() and camera.backend == expected
    finally:
        camera.release()


def test_open_without_image_is_a_startup_failure(monkeypatch):
    driver = Mock()
    driver.isOpened.return_value = True
    driver.read.return_value = (False, None)
    cv = SimpleNamespace(VideoCapture=Mock(return_value=driver))
    monkeypatch.setitem(sys.modules, "cv2", cv)
    frames, ready, stop = Mock(), Mock(), Mock()
    stop.is_set.return_value = False
    capture._camera_process(0, frames, ready, stop)
    ready.send.assert_called_once_with("未收到有效首帧")
    frames.put.assert_not_called()
    driver.release.assert_called_once_with()


@pytest.mark.parametrize("primary", [rejects_camera, exits_early, never_opens])
def test_fallback_uses_a_fresh_process_and_mailbox(monkeypatch, primary):
    targets = (("MSMF", primary), ("DSHOW", cooperative_camera))
    monkeypatch.setattr(capture, "_camera_targets", lambda: targets)
    original_wait = capture._wait_for_camera
    timeouts = []

    def wait(receiving, timeout, cancel):
        timeouts.append(timeout)
        if primary is never_opens and len(timeouts) == 1:
            timeout = .1
        return original_wait(receiving, timeout, cancel)

    monkeypatch.setattr(capture, "_wait_for_camera", wait)
    camera = ProcessCamera(4)
    try:
        assert timeouts == [15., 5.]
        assert camera.isOpened() and camera.backend == "DSHOW" and not camera.open_error
        assert camera.read() == (True, [[4]])
        assert camera.timestamp == 1.25
    finally:
        camera.release()
    assert not camera._process.is_alive()


def test_both_failures_are_reported_and_releasing_twice_is_safe(monkeypatch):
    targets = (("MSMF", rejects_camera), ("DSHOW", exits_early))
    monkeypatch.setattr(capture, "_camera_targets", lambda: targets)
    camera = ProcessCamera(2)
    assert not camera.isOpened()
    assert "MSMF 设备未打开" in camera.open_error
    assert "DSHOW 采集进程提前退出" in camera.open_error
    camera.release()
    assert not camera._process.is_alive()


def test_cancel_interrupts_blocked_open_without_starting_fallback(monkeypatch):
    cancel = threading.Event()
    original_wait = capture._wait_for_camera
    waits = []

    def wait(receiving, timeout, stop):
        waits.append(timeout)
        timer = threading.Timer(.1, cancel.set)
        timer.start()
        try:
            return original_wait(receiving, timeout, stop)
        finally:
            timer.cancel()

    targets = (("MSMF", never_opens), ("DSHOW", cooperative_camera))
    monkeypatch.setattr(capture, "_camera_targets", lambda: targets)
    monkeypatch.setattr(capture, "_wait_for_camera", wait)
    before = time.monotonic()
    camera = ProcessCamera(0, cancel=cancel)
    assert time.monotonic() - before < 3
    assert not camera.isOpened() and not camera.open_error
    assert not camera._process.is_alive()
    assert waits == [15.]
