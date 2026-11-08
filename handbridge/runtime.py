"""Session-owned capture, recognition and input orchestration.

Camera frames and preview images use latest-value mailboxes. Discrete actions execute
serially in the recognition worker, never through a lossy UI/frame queue. All desktop
input and changes to the control gate share a lock so pause cannot race a late action.
"""

import copy
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields

from PySide6.QtCore import QObject, QTimer, Signal

from .actions import ActionExecutor
from .capture import ProcessCamera
from .models import RecognitionResult
from .profiles import ProfileResolver
from .recognition import GestureConfig, GestureRecognizer
from .recording import LandmarkRecorder, read_recording
from .tracking import HandTracker, draw_sample

log = logging.getLogger(__name__)


@dataclass
class _Session:
    number: int
    replay_path: str | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    condition: threading.Condition = field(default_factory=threading.Condition)
    thread: threading.Thread | None = None
    capture_thread: threading.Thread | None = None
    captured: tuple | None = None
    ready: bool = False
    error: str = ""
    frame: object = None
    result: object = None
    discrete: deque = field(default_factory=deque)
    metrics: dict = field(default_factory=dict)
    profile: tuple | None = None
    actions: deque = field(default_factory=deque)


def active_window_title():
    import sys

    if sys.platform != "win32":
        return ""
    import ctypes

    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    window = user32.GetForegroundWindow()
    text = ctypes.create_unicode_buffer(user32.GetWindowTextLengthW(window) + 1)
    user32.GetWindowTextW(window, text, len(text))
    return text.value


class GestureRuntime(QObject):
    frame_ready = Signal(object)
    status_changed = Signal(str)
    result_ready = Signal(object)
    metrics_changed = Signal(dict)
    profile_changed = Signal(str, str)
    action_performed = Signal(str)
    error_occurred = Signal(str)
    replay_finished = Signal()
    recording_changed = Signal(bool)

    def __init__(self, settings, parent=None, *, capture_factory=None,
                 tracker_factory=None, executor=None, window_provider=None):
        super().__init__(parent)
        self.settings = copy.deepcopy(settings)
        self.state = "stopped"
        self.replay_active = False
        self._gate = threading.RLock()
        self._session = None
        self._counter = 0
        self._revision = 0
        self._control = False
        self._executor = executor if executor is not None else ActionExecutor()
        self._capture_factory = capture_factory
        self._tracker_factory = tracker_factory
        self._window_provider = window_provider or active_window_title
        self._resolver = ProfileResolver()
        self._recorder = None
        # Recent normalized pinch ratios: the dashboard plots them against the
        # thresholds and the settings page can suggest a pair from them.
        self.recent_ratios: deque = deque(maxlen=900)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(33)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start()

    def _set_state(self, state):
        if self.state != state:
            self.state = state
            log.info("runtime_state=%s", state)
            self.status_changed.emit(state)

    def start(self):
        with self._gate:
            if self._session is not None:
                return
            self._counter += 1
            session = _Session(self._counter)
            self._session = session
            self.replay_active = False
            self._control = False
            self.recent_ratios.clear()
            self._set_state("starting")
            session.thread = threading.Thread(
                target=self._live_worker, args=(session,), name=f"gesture-{session.number}",
                daemon=True,
            )
            session.thread.start()

    def stop(self):
        with self._gate:
            self._control = False
            self._revision += 1
            self._release()
            self.stop_recording()
            if self._session is None:
                self._set_state("stopped")
                return
            self._session.stop.set()
            with self._session.condition:
                self._session.condition.notify_all()
            self._set_state("stopping")

    def pause(self):
        with self._gate:
            self._control = False
            self._revision += 1
            self._release()
            if self._session and self.state in ("preview", "controlling", "paused"):
                self._set_state("paused")

    def set_control_enabled(self, enabled):
        with self._gate:
            if enabled and (self.replay_active or self.state not in
                            ("preview", "controlling", "paused")):
                return
            self._control = bool(enabled)
            self._revision += 1
            self._release()
            if self._session and self.state in ("preview", "controlling", "paused"):
                self._set_state("controlling" if enabled else "preview")

    def apply_settings(self, settings):
        candidate = copy.deepcopy(settings)
        candidate.validate()
        with self._gate:
            device_change = (candidate.camera_index, candidate.tracker_backend) != (
                self.settings.camera_index, self.settings.tracker_backend
            )
            self._control = False
            self._revision += 1
            self._release()
            self.settings = candidate
            if device_change and self._session and not self.replay_active:
                self.stop()
                self.action_performed.emit("设备设置已更新，请重新启动预览")
            elif self.state in ("controlling", "paused"):
                self._set_state("preview")

    def _release(self):
        try:
            self._executor.release_all()
        except Exception as exc:
            log.exception("input_release_failed")
            self.error_occurred.emit(f"释放输入失败：{exc}")

    def start_recording(self, path):
        with self._gate:
            if self._session is None or self.replay_active:
                self.error_occurred.emit("请先启动实时预览，再录制关键点。")
                return
            try:
                self.stop_recording()
                self._recorder = LandmarkRecorder(path)
                self.recording_changed.emit(True)
            except Exception as exc:
                self.error_occurred.emit(f"无法开始录制：{exc}")

    def stop_recording(self):
        with self._gate:
            if self._recorder:
                recorder, self._recorder = self._recorder, None
                try:
                    recorder.close()
                except OSError as exc:
                    log.exception("recording_close_failed")
                    self.error_occurred.emit(f"录制文件写入失败：{exc}")
                finally:
                    self.recording_changed.emit(False)

    def start_replay(self, path):
        with self._gate:
            if self._session is not None:
                self.error_occurred.emit("请先停止当前会话，再打开关键点回放。")
                return
            try:
                # Validate the header/first sample before changing runtime state.
                probe = read_recording(path)
                next(probe)
                probe.close()
            except Exception as exc:
                self.error_occurred.emit(f"无法打开回放：{exc}")
                return
            self._counter += 1
            session = _Session(self._counter, replay_path=str(path))
            self._session = session
            self.replay_active = True
            self._control = False
            self._release()
            self._set_state("starting")
            session.thread = threading.Thread(
                target=self._replay_worker, args=(session,), name="landmark-replay", daemon=True
            )
            session.thread.start()

    def cancel_replay(self):
        if self.replay_active:
            self.stop()

    def _configuration(self):
        with self._gate:
            snapshot = copy.deepcopy(self.settings)
            return snapshot, self._revision, GestureConfig(**{
                item.name: getattr(snapshot, item.name)
                for item in fields(GestureConfig) if hasattr(snapshot, item.name)
            })

    def _capture_worker(self, session, cap):
        failures = 0
        counter = 0
        try:
            while not session.stop.is_set():
                success, frame = cap.read()
                captured_at = getattr(cap, "timestamp", None) or time.perf_counter()
                if not success:
                    failures += 1
                    if failures >= 15:
                        raise RuntimeError("摄像头连续读取失败，请检查连接或权限。")
                    session.stop.wait(.04)
                    continue
                failures = 0
                counter += 1
                with session.condition:
                    session.captured = (counter, captured_at, frame)
                    session.condition.notify()
        except Exception as exc:
            log.exception("camera_read_failed")
            session.error = str(exc)
            session.stop.set()
        finally:
            cap.release()
            with session.condition:
                session.condition.notify_all()

    def _live_worker(self, session):
        cap = tracker = None
        try:
            import cv2

            settings, revision, config = self._configuration()
            recognizer = GestureRecognizer(config)
            cap = (self._capture_factory or ProcessCamera)(settings.camera_index)
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查设备索引、占用情况和系统权限。")
            tracker = (self._tracker_factory or HandTracker)(
                backend=settings.tracker_backend, dominant_hand=settings.dominant_hand
            )
            if session.stop.is_set():
                return
            session.capture_thread = threading.Thread(
                target=self._capture_worker, args=(session, cap),
                name=f"camera-{session.number}", daemon=True,
            )
            session.capture_thread.start()
            last_frame = 0
            last_profile_check = 0.0
            title = ""
            processed = deque(maxlen=90)
            latencies = deque(maxlen=90)
            last_received = time.perf_counter()
            while not session.stop.is_set():
                waiting = False
                with session.condition:
                    session.condition.wait_for(
                        lambda: session.stop.is_set() or
                        (session.captured is not None and session.captured[0] > last_frame),
                        timeout=.25,
                    )
                    if session.stop.is_set():
                        break
                    if session.captured is None or session.captured[0] == last_frame:
                        waiting = True
                    else:
                        last_frame, timestamp, frame = session.captured
                        last_received = time.perf_counter()
                # Never acquire the input gate while holding the frame condition:
                # stop() acquires them in the opposite order to wake the reader.
                if waiting:
                    if time.perf_counter() - last_received > .75:
                        with self._gate:
                            if self._control:
                                self._control = False
                                self._revision += 1
                                self._release()
                                self._set_state("paused")
                                session.actions.append("画面停滞，已自动暂停控制")
                    continue
                new_settings, new_revision, new_config = self._configuration()
                if new_revision != revision:
                    recognizer = GestureRecognizer(new_config)
                    settings, revision = new_settings, new_revision
                    tracker.dominant_hand = settings.dominant_hand
                if settings.mirror:
                    frame = cv2.flip(frame, 1)
                else:
                    frame = frame.copy()
                sample = tracker.process(frame, timestamp)
                result = recognizer.process(sample)
                if result.pinch_ratio is not None:
                    self.recent_ratios.append(result.pinch_ratio)
                now = time.perf_counter()
                if now - last_profile_check >= .2:
                    title = self._window_provider()
                    last_profile_check = now
                profile = self._resolver.resolve(settings, title)
                self._dispatch(session, revision, result, profile, timestamp)
                if settings.show_skeleton:
                    draw_sample(frame, sample, settings.movement_rect)
                processed.append(now)
                latencies.append((now - timestamp) * 1000)
                span = processed[-1] - processed[0]
                metrics = {
                    "fps": (len(processed) - 1) / span if span > 0 else 0.0,
                    "latency_ms": latencies[-1],
                    "p95_ms": sorted(latencies)[int((len(latencies) - 1) * .95)],
                    "hand_detected": bool(sample.landmarks),
                    "handedness": sample.handedness,
                    "replay": False,
                }
                with self._gate:
                    if self._recorder:
                        self._recorder.write(sample, result)
                self._publish(session, frame, result, metrics, (profile, title))
        except Exception as exc:
            log.exception("gesture_session_failed")
            session.error = str(exc)
        finally:
            session.stop.set()
            # Release before waiting for a slow native camera driver to close.
            with self._gate:
                self._control = False
                self._release()
            try:
                if session.capture_thread is not None:
                    session.capture_thread.join()
                elif cap is not None:
                    cap.release()
            except Exception as exc:
                session.error = session.error or f"摄像头释放失败：{exc}"
                log.exception("camera_cleanup_failed")
            finally:
                if tracker is not None:
                    try:
                        tracker.close()
                    except Exception as exc:
                        session.error = session.error or f"识别器释放失败：{exc}"
                        log.exception("tracker_cleanup_failed")

    def _dispatch(self, session, revision, result, profile_name, timestamp):
        with self._gate:
            if (session is not self._session or session.stop.is_set() or not self._control
                    or self.replay_active or revision != self._revision):
                return
            if time.perf_counter() - timestamp > .3:
                # Outdated positions must not leave an old drag held down.
                self._release()
                self._revision += 1
                return
            profile = self.settings.profiles.get(profile_name, self.settings.profiles["default"])
            for event in result.events:
                label = self._executor.execute(event, profile, profile_name)
                if event.name not in ("move", "drag") and label:
                    session.actions.append(label)

    def _publish(self, session, frame, result, metrics, profile):
        with self._gate:
            session.ready = True
            session.frame = frame
            session.result = result
            session.discrete.extend(event for event in result.events
                                    if event.name not in ("move", "drag"))
            session.metrics = metrics
            session.profile = profile

    def _replay_worker(self, session):
        try:
            import numpy as np

            _, revision, config = self._configuration()
            recognizer = GestureRecognizer(config)
            wall_start = time.perf_counter()
            origin = None
            processed = deque(maxlen=60)
            for sample in read_recording(session.replay_path):
                if origin is None:
                    origin = sample.timestamp
                remaining = sample.timestamp - origin - (time.perf_counter() - wall_start)
                if session.stop.wait(max(0, remaining)):
                    break
                _, new_revision, new_config = self._configuration()
                if new_revision != revision:
                    recognizer, revision = GestureRecognizer(new_config), new_revision
                    config = new_config
                started = time.perf_counter()
                result = recognizer.process(sample)
                frame = np.full((480, 640, 3), (27, 20, 14), dtype=np.uint8)
                draw_sample(frame, sample, config.movement_rect)
                processed.append(time.perf_counter())
                span = processed[-1] - processed[0]
                self._publish(session, frame, result, {
                    "fps": (len(processed) - 1) / span if span > 0 else 0.,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "hand_detected": bool(sample.landmarks), "replay": True,
                }, ("default", "关键点回放 · 桌面输入已关闭"))
        except Exception as exc:
            log.exception("replay_failed")
            session.error = str(exc)
        finally:
            session.stop.set()

    def _poll(self):
        with self._gate:
            session = self._session
            if session is None:
                return
            frame, result, metrics, profile = (
                session.frame, session.result, session.metrics, session.profile
            )
            session.frame = session.result = None
            actions = list(session.actions)
            session.actions.clear()
            discrete = list(session.discrete)
            session.discrete.clear()
            if result is not None:
                continuous = [event for event in result.events if event.name in ("move", "drag")]
                result = RecognitionResult(
                    discrete + continuous, result.gesture, result.progress,
                    result.posture, result.cursor, result.pinch_ratio,
                )
            if session.ready and self.state == "starting":
                self._set_state("preview")
            finished = session.thread is not None and not session.thread.is_alive()
            if finished:
                self._control = False
                self._release()
                self.stop_recording()
                self._session = None
                self.replay_active = False
                self._set_state("error" if session.error else "stopped")
        if frame is not None:
            self.frame_ready.emit(frame)
        if result is not None:
            self.result_ready.emit(result)
            self.metrics_changed.emit(metrics)
        if profile:
            self.profile_changed.emit(*profile)
        for action in actions:
            self.action_performed.emit(action)
        if finished and session.error:
            self.error_occurred.emit(session.error)
        if finished and session.replay_path:
            self.replay_finished.emit()
