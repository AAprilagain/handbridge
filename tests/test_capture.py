"""Use child processes without cameras to verify driver isolation and termination."""

import time

from handbridge.capture import ProcessCamera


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
