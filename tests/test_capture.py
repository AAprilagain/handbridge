"""Use child processes without cameras to verify driver isolation and termination."""

import multiprocessing
import queue
import time
from unittest.mock import Mock

import numpy as np
import pytest

from handbridge.capture import ProcessCamera, _FrameMailbox, _open_camera


@pytest.mark.parametrize("status", ["ok", "closed", "no_frame", "exception"])
def test_windows_camera_requires_a_valid_first_frame_or_falls_back(monkeypatch, status):
    monkeypatch.setattr("handbridge.capture.sys.platform", "win32")
    driver, default, cv2 = Mock(), Mock(), Mock()
    cv2.VideoCapture.side_effect = [driver, default]
    cv2.error = RuntimeError
    driver.isOpened.return_value = status != "closed"
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    driver.read.return_value = (status == "ok", frame)
    if status == "exception":
        driver.read.side_effect = RuntimeError("driver error")
    selected, first = _open_camera(cv2, 2, True)
    assert cv2.VideoCapture.call_args_list[0].args == (2, cv2.CAP_DSHOW)
    if status == "ok":
        assert selected is driver and first[1] is frame
        driver.release.assert_not_called()
    else:
        assert selected is default and first is None
        driver.release.assert_called_once()
        cv2.VideoCapture.assert_called_with(2)


@pytest.mark.parametrize("platform, preferred", [("linux", True), ("win32", False)])
def test_default_camera_on_other_platforms_or_opt_out(monkeypatch, platform, preferred):
    monkeypatch.setattr("handbridge.capture.sys.platform", platform)
    cv2 = Mock()
    cap, first = _open_camera(cv2, 1, preferred)
    cv2.VideoCapture.assert_called_once_with(1)
    assert first is None and cap is cv2.VideoCapture.return_value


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
