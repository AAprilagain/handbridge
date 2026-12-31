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
from dataclasses import dataclass, field, fields, replace

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot

from .actions import ActionExecutor, WindowsBackend
from .capture import ProcessCamera
from .combinations import EGG_LABELS
from .custom_combos import ComboCoordinator
from .dpi import fit_movement_rect
from .models import HandFrame, HandSample
from .profiles import COMBO_LABELS, ProfileResolver
from .recognition import GestureConfig, GestureRecognizer
from .recording import LandmarkRecorder, read_frames
from .tracking import HandTracker, draw_hands

log = logging.getLogger(__name__)


def _hand_limit(settings, target):
    """MediaPipe can skip palm detection once all requested hands are tracked."""
    if target is None or not settings.single_hand_speedup or settings.dominant_hand != "Any":
        return 2
    # Preserve every active binding, including quick foreground profile changes.
    if settings.combo_enabled:
        for mapping in settings.profiles.values():
            if any(mapping.get(k, "do_nothing") != "do_nothing" for k in COMBO_LABELS):
                return 2
            if any(rule["enabled"] for rule in mapping.get("custom_combos", ())):
                return 2
    return 1


class _HandGestures:
    """Keep preview gestures isolated from the hand that owns desktop input."""

    def __init__(self, config, profiles=None):
        self.config = config
        self.primary = GestureRecognizer(config)
        self.side = None
        self.observers = {}
        self.combos = ComboCoordinator(config, profiles or {}) if config.combo_enabled else None

    def process(self, hands: HandFrame, profile="default"):
        sample = hands.primary
        # Replay files and external trackers can bypass HandTracker._select.
        # Treat conflicting labels as loss, including release of a held drag.
        visible = hands.visible
        if len(visible) > 1 and (len(visible) != 2 or
                                 {h.handedness for h in visible} != {"Left", "Right"}):
            sample = HandSample(sample.timestamp, ())
            hands = HandFrame(sample, tuple(replace(h, handedness="Unknown") for h in visible))
        side = sample.handedness if sample.landmarks else None
        releases = []
        if self.side and side and side != self.side:
            # Direct handover without an empty frame: release the old drag
            # before moving, and never inherit a pending tap from either hand.
            releases = self.primary.process(HandSample(sample.timestamp, ())).events
            self.primary = GestureRecognizer(self.config)
        self.side = side
        interacting = self.primary.interacting if side and self.combos and hands.others else False
        result = self.primary.process(sample)
        if releases:
            result = replace(result, events=releases + result.events)

        results = {side: result} if side else {}
        observers = {}
        for other in hands.others:
            key = other.handedness
            if key == "Unknown" or key in results:
                continue
            observer = self.observers.get(key) or GestureRecognizer(self.config)
            observers[key] = observer
            results[key] = observer.process(other)
        self.observers = observers
        combo = (self.combos.process(hands, results, profile, result, interacting)
                 if self.combos else None)
        if combo is not None:
            # A combined gesture owns this frame. Discard single-hand swipe
            # and tap history so it cannot fire as the other hand leaves.
            self.primary.reset()
            for observer in observers.values():
                observer.reset()
            result = combo
        gestures = {key: r.posture if combo is not None else r.gesture for key, r in results.items()}
        if combo is not None and self.combos.pose:
            if combo.effect:
                gestures = dict.fromkeys(("Left", "Right"), combo.effect.removeprefix("combo_"))
            else:
                gestures = dict(zip(("Left", "Right"), self.combos.pose))
        count = len(hands.visible)
        return result, {
            "hand_detected": count > 0, "hand_count": count,
            "handedness": side or "Unknown", "hand_gestures": gestures,
        }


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
    thumbnail: object = None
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
    _preview_available = Signal()
    frame_ready = Signal(object)
    thumbnail_ready = Signal(object)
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
        self.preview_visible = True
        self.thumbnail_visible = False
        self._desktop_rect = None
        self._executor = executor if executor is not None else ActionExecutor()
        self._capture_factory = capture_factory
        self._tracker_factory = tracker_factory
        self._window_provider = window_provider or active_window_title
        self._resolver = ProfileResolver()
        self._recorder = None
        # Recent normalized pinch ratios: the dashboard plots them against the
        # thresholds and the settings page can suggest a pair from them.
        self.recent_ratios: deque = deque(maxlen=900)
        # Wake the UI once per pending batch. Keep the timer for worker exit,
        # startup errors and stalled-camera notifications without new frames.
        self._preview_available.connect(self._poll, Qt.ConnectionType.QueuedConnection)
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

    def set_desktop_rect(self, rect):
        """Switch monitors atomically and discard pending gestures in the old coordinates."""
        with self._gate:
            if rect == self._desktop_rect:
                return
            self._release()
            self._desktop_rect = rect
            self._revision += 1
            backend = getattr(self._executor, "backend", None)
            if isinstance(backend, WindowsBackend):
                backend.screen_rect = rect

    def set_control_enabled(self, enabled):
        with self._gate:
            if enabled and (not self._session or self._session.stop.is_set()
                            or self.replay_active or self.state not in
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
            device_change = any(getattr(candidate, key) != getattr(self.settings, key)
                                for key in ("camera_index", "tracker_backend", "prefer_directshow"))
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
                probe = read_frames(path)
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

    def _configuration(self, previous_revision=None):
        with self._gate:
            if self._revision == previous_revision:
                return None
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
            # Closing the launcher also closes the camera's console. A pending
            # read can report that child exiting after stop was already requested.
            if not session.stop.is_set():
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

            settings, revision, _ = self._configuration()
            if self._capture_factory is None:
                cap = ProcessCamera(settings.camera_index, cancel=session.stop,
                                    prefer_directshow=settings.prefer_directshow)
            else:
                cap = self._capture_factory(settings.camera_index)
            if session.stop.is_set():
                return
            if not cap.isOpened():
                detail = getattr(cap, "open_error", "")
                reason = f"（{detail}）" if detail else ""
                raise RuntimeError(f"无法打开摄像头 {settings.camera_index + 1}{reason}，"
                                   "请检查设备编号、占用情况和系统权限。")
            tracker = (self._tracker_factory or HandTracker)(
                backend=settings.tracker_backend, dominant_hand=settings.dominant_hand
            )
            tracker.mirrored = settings.mirror
            if session.stop.is_set():
                return
            session.capture_thread = threading.Thread(
                target=self._capture_worker, args=(session, cap),
                name=f"camera-{session.number}", daemon=True,
            )
            session.capture_thread.start()
            last_frame = 0
            last_profile_check = 0.0
            next_thumbnail = 0.0
            frame_size = None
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
                size = frame.shape[1], frame.shape[0]
                with self._gate:
                    changed = self._configuration(revision if size == frame_size else None)
                    target = self._desktop_rect
                if changed is not None:
                    if frame_size is not None and size != frame_size:
                        self._release()
                    frame_size = size
                    settings, revision, config = changed
                    if target is not None:
                        config.edge_assist = True
                        config.screen_aspect = max(1, target[2]) / max(1, target[3])
                        config.movement_rect = fit_movement_rect(
                            settings.movement_rect, frame_size, target[2:])
                    recognizer = _HandGestures(config, settings.profiles)
                    tracker.dominant_hand = settings.dominant_hand
                    tracker.mirrored = settings.mirror
                    if hasattr(tracker, "set_hand_limit") and tracker.set_hand_limit(
                            _hand_limit(settings, target)):
                        # The graph rebuild can outlast a camera frame. Process
                        # the latest image instead of sending a stale action.
                        continue
                # The minimized dashboard never needs a full-resolution image.
                render = self.preview_visible
                if settings.mirror:
                    frame = cv2.flip(frame, 1)
                elif render and self._capture_factory is not None and settings.show_skeleton:
                    # ProcessCamera already returns an owned snapshot. Custom
                    # sources may reuse their buffer, so protect it from drawing.
                    frame = frame.copy()
                hands = tracker.process(frame, timestamp)
                if isinstance(hands, HandSample):  # Single-hand tracker adapters.
                    hands = HandFrame(hands)
                now = time.perf_counter()
                # An Alt+Tab can land between two camera frames. Do not deliver
                # a shortcut with the previous app's cached profile.
                if self._control or now - last_profile_check >= .2:
                    title = self._window_provider()
                    last_profile_check = now
                profile = self._resolver.resolve(settings, title)
                result, hand_metrics = recognizer.process(hands, profile)
                if getattr(tracker, "paced_search", False):
                    tracker.pointer_active = result.gesture == "move"
                if result.pinch_ratio is not None:
                    self.recent_ratios.append(result.pinch_ratio)
                self._dispatch(session, revision, result, profile, timestamp)
                now = time.perf_counter()
                thumbnail = None
                if render and settings.show_skeleton:
                    draw_hands(frame, hands, config.movement_rect)
                elif not render and self.thumbnail_visible and now >= next_thumbnail:
                    # Downsample only after dispatch. Avoid a second camera or
                    # inference pass, and never queue video behind slow paints.
                    next_thumbnail = now + 1 / 24
                    height, width = frame.shape[:2]
                    scale = min(1., 480 / width, 360 / height)
                    size = max(1, round(width * scale)), max(1, round(height * scale))
                    thumbnail = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
                    draw_hands(thumbnail, hands, config.movement_rect, cursor=result.cursor,
                               skeleton=settings.show_skeleton, show_margin=target is not None)
                processed.append(now)
                latencies.append((now - timestamp) * 1000)
                span = processed[-1] - processed[0]
                metrics = {
                    "fps": (len(processed) - 1) / span if span > 0 else 0.0,
                    "latency_ms": latencies[-1],
                    "p95_ms": sorted(latencies)[int((len(latencies) - 1) * .95)],
                    "wrist_low": bool(hands.primary.landmarks and hands.primary.landmarks[0].y > .91),
                    **hand_metrics,
                    "replay": False,
                }
                with self._gate:
                    if self._recorder:
                        self._recorder.write(hands.primary, result, hands.others)
                self._publish(session, frame if render else None, result, metrics, (profile, title),
                              thumbnail=thumbnail)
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
                if event.name in EGG_LABELS:
                    continue
                label = self._executor.execute(event, profile, profile_name)
                if event.name not in ("move", "drag") and label:
                    if event.name in COMBO_LABELS:
                        label = f"{COMBO_LABELS[event.name]} → {label}"
                    elif event.name == "custom_combo":
                        label = f"{event.data['name']} → {label}"
                    session.actions.append(label)

    def _publish(self, session, frame, result, metrics, profile, *, thumbnail=None):
        with self._gate:
            notify = session.result is None
            session.ready = True
            session.frame = frame
            if thumbnail is not None:
                session.thumbnail = thumbnail
            session.result = result
            session.discrete.extend(event for event in result.events
                                    if event.name not in ("move", "drag"))
            session.metrics = metrics
            session.profile = profile
        if notify:
            self._preview_available.emit()

    def _replay_worker(self, session):
        try:
            import numpy as np

            settings, revision, config = self._configuration()
            recognizer = _HandGestures(config, settings.profiles)
            profile = self._resolver.resolve(settings, "")
            wall_start = time.perf_counter()
            origin = None
            processed = deque(maxlen=60)
            for hands in read_frames(session.replay_path):
                sample = hands.primary
                if origin is None:
                    origin = sample.timestamp
                remaining = sample.timestamp - origin - (time.perf_counter() - wall_start)
                if session.stop.wait(max(0, remaining)):
                    break
                changed = self._configuration(revision)
                if changed is not None:
                    settings, revision, config = changed
                    recognizer = _HandGestures(config, settings.profiles)
                    profile = self._resolver.resolve(settings, "")
                started = time.perf_counter()
                result, hand_metrics = recognizer.process(hands, profile)
                frame = np.full((480, 640, 3), (27, 20, 14), dtype=np.uint8)
                draw_hands(frame, hands, config.movement_rect)
                processed.append(time.perf_counter())
                span = processed[-1] - processed[0]
                self._publish(session, frame, result, {
                    "fps": (len(processed) - 1) / span if span > 0 else 0.,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    **hand_metrics, "replay": True,
                }, (profile, "关键点回放 · 桌面输入已关闭"))
        except Exception as exc:
            log.exception("replay_failed")
            session.error = str(exc)
        finally:
            session.stop.set()

    @Slot()
    def _poll(self):
        with self._gate:
            session = self._session
            if session is None:
                return
            frame, result, metrics, profile = (
                session.frame, session.result, session.metrics, session.profile
            )
            session.frame = session.result = session.profile = None
            thumbnail, session.thumbnail = session.thumbnail, None
            actions = list(session.actions)
            session.actions.clear()
            discrete = list(session.discrete)
            session.discrete.clear()
            if result is not None:
                continuous = [event for event in result.events if event.name in ("move", "drag")]
                result = replace(result, events=discrete + continuous)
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
        if thumbnail is not None and self.thumbnail_visible:
            self.thumbnail_ready.emit(thumbnail)
        if profile:
            self.profile_changed.emit(*profile)
        if result is not None:
            self.result_ready.emit(result)
            self.metrics_changed.emit(metrics)
        for action in actions:
            self.action_performed.emit(action)
        if finished and session.error:
            self.error_occurred.emit(session.error)
        if finished and session.replay_path:
            self.replay_finished.emit()
