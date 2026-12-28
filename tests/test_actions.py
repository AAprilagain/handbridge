import pytest

from handbridge.actions import ActionExecutor, PyAutoGUIBackend, RecordingBackend
from handbridge.models import GestureEvent
from handbridge.profiles import DEFAULT_PROFILES, compatible_actions


def event(name, **data):
    return GestureEvent(name, 1., data)


def test_drag_release_uses_held_state_after_profile_switch():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    executor.execute(event("drag_start"), DEFAULT_PROFILES["default"])
    executor.execute(event("drag", x=.7, y=.4), DEFAULT_PROFILES["default"])
    executor.execute(event("drag_end"), DEFAULT_PROFILES["bilibili"], "bilibili")
    assert backend.events == [("mouse_down", "left"), ("move", .7, .4), ("mouse_up", "left")]
    assert not executor.held_buttons


def test_editing_same_profile_releases_drag_and_does_not_repress():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = dict(DEFAULT_PROFILES["default"])
    executor.execute(event("drag_start"), profile)
    profile["click"] = "right_click"
    executor.execute(event("drag", x=.7, y=.4), profile)
    assert backend.events == [("mouse_down", "left"), ("mouse_up", "left")]


@pytest.mark.parametrize("same_bindings", [True, False])
def test_drag_activating_a_new_window_requires_compatible_mouse_bindings(same_bindings):
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    target = dict(DEFAULT_PROFILES["browser"])
    if not same_bindings:
        target["drag_start"] = "do_nothing"
    executor.execute(event("drag_start"), DEFAULT_PROFILES["default"])
    executor.execute(event("drag", x=.7, y=.4), target, "browser")
    assert bool(executor.held_buttons) == same_bindings
    executor.execute(event("drag_end"), target, "browser")
    middle = [("move", .7, .4)] if same_bindings else []
    assert backend.events == [("mouse_down", "left"), *middle, ("mouse_up", "left")]
    assert not executor.held_buttons


def test_pause_release_all_is_idempotent():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    executor.execute(event("drag_start"), DEFAULT_PROFILES["default"])
    executor.release_all()
    executor.release_all()
    assert backend.events == [("mouse_down", "left"), ("mouse_up", "left")]


def test_shortcut_order_and_right_click_volume():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = {"swipe_left": "hotkey:ctrl+alt+x", "click": "right_click", "swipe_up": "volume_up"}
    executor.execute(event("swipe_left"), profile)
    assert backend.events == [("key_down", "ctrl"), ("key_down", "alt"), ("key_down", "x"),
                              ("key_up", "x"), ("key_up", "alt"), ("key_up", "ctrl")]
    executor.execute(event("click"), profile)
    executor.execute(event("swipe_up"), profile)
    assert ("click", "right", 1) in backend.events
    assert backend.events[-2:] == [("key_down", "volumeup"), ("key_up", "volumeup")]
    assert not executor.held_keys


def test_backend_failure_releases_partially_pressed_shortcut():
    class FailingBackend(RecordingBackend):
        def key_down(self, key):
            super().key_down(key)
            if key == "x":
                raise OSError("native input failed")

    backend = FailingBackend()
    executor = ActionExecutor(backend)
    with pytest.raises(OSError):
        executor.execute(event("swipe_left"), {"swipe_left": "hotkey:ctrl+x"})
    assert backend.events[-2:] == [("key_up", "x"), ("key_up", "ctrl")]
    assert not executor.held_keys


def test_backend_failure_releases_partially_pressed_mouse():
    class FailingBackend(RecordingBackend):
        def mouse_down(self, button="left"):
            super().mouse_down(button)
            raise OSError("native input failed")

    backend = FailingBackend()
    executor = ActionExecutor(backend)
    with pytest.raises(OSError):
        executor.execute(event("drag_start"), DEFAULT_PROFILES["default"])
    assert backend.events[-1] == ("mouse_up", "left")
    assert not executor.held_buttons


def test_scroll_preserves_fraction_and_sign():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    for amount in (.4, .4, .4, -1.5, -.9):
        executor.execute(event("scroll", amount=amount), {"scroll": "scroll"})
    assert backend.events == [("scroll", 1), ("scroll", -1), ("scroll", -1)]


def test_parameter_filter_and_coordinate_validation():
    assert "mouse_move" not in compatible_actions("swipe_left")
    assert "scroll" not in compatible_actions("click")
    assert "mouse_down_left" not in compatible_actions("click")
    executor = ActionExecutor(RecordingBackend())
    with pytest.raises(ValueError):
        executor.execute(event("click"), {"click": "mouse_move"})
    with pytest.raises(ValueError):
        executor.execute(event("move", x=float("nan"), y=.2), {"move": "mouse_move"})


def test_real_backend_is_lazy():
    backend = PyAutoGUIBackend()
    assert backend._api is None


@pytest.mark.parametrize(("gesture", "action", "input_event"), [
    ("click", "left_click", ("click", "left", 1)),
    ("click", "right_click", ("click", "right", 1)),
    ("double_click", "double_click", ("click", "left", 2)),
    ("drag_start", "mouse_down_left", ("mouse_down", "left")),
])
def test_pointing_actions_restore_captured_position(gesture, action, input_event):
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = {"move": "mouse_move", gesture: action}
    executor.execute(event("move", x=.8, y=.9), profile)
    executor.execute(event(gesture, x=.2, y=.3), profile)
    assert backend.events[-2:] == [("move", .2, .3), input_event]


def test_click_uses_release_position_before_next_move():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = DEFAULT_PROFILES["default"]
    executor.execute(event("move", x=.7, y=.8), profile)
    executor.execute(event("click", x=.2, y=.3), profile)
    executor.execute(event("move", x=.9, y=.9), profile)
    assert backend.events == [("move", .7, .8), ("move", .2, .3),
                              ("click", "left", 1), ("move", .9, .9)]


def test_double_click_after_a_delivered_click_sends_only_the_missing_click():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    # The recognizer already clicked once for the first tap; the second tap snaps
    # to that pixel, so the system can coalesce the pair into a double click.
    executor.execute(event("double_click", x=.2, y=.3, prior=1), {"double_click": "double_click"})
    assert backend.events == [("move", .2, .3), ("click", "left", 1)]


def test_default_backend_choice_has_no_import_side_effects():
    import sys

    from handbridge.actions import WindowsBackend, default_backend

    native = WindowsBackend()
    assert native._user32 is None and native._api is None
    chosen = default_backend()
    assert isinstance(chosen, WindowsBackend if sys.platform == "win32" else PyAutoGUIBackend)
    assert getattr(chosen, "_user32", None) is None


def test_pointing_actions_without_coordinates_keep_legacy_compatibility():
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    profile = DEFAULT_PROFILES["default"]
    executor.execute(event("click"), profile)
    executor.execute(event("double_click"), profile)
    executor.execute(event("drag_start"), profile)
    executor.release_all()
    assert backend.events == [("click", "left", 1), ("click", "left", 2),
                              ("mouse_down", "left"), ("mouse_up", "left")]


@pytest.mark.parametrize("data", [{"x": .2}, {"x": None, "y": .2},
                                 {"x": float("nan"), "y": .2}])
def test_malformed_optional_position_does_not_click(data):
    backend = RecordingBackend()
    executor = ActionExecutor(backend)
    with pytest.raises(ValueError):
        executor.execute(event("click", **data), DEFAULT_PROFILES["default"])
    assert not backend.events
