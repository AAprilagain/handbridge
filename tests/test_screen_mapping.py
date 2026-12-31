"""End-to-end camera bounds, filtering and Windows output, without moving the mouse."""

from types import SimpleNamespace

import pytest
from test_recognition import hand

from handbridge.actions import WindowsBackend
from handbridge.dpi import fit_movement_rect, motion_guide
from handbridge.filtering import ScreenEdge
from handbridge.recognition import GestureConfig, GestureRecognizer


@pytest.mark.parametrize("camera", [(640, 480), (1280, 720), (1080, 1920)])
@pytest.mark.parametrize("screen", [(0, 0, 3840, 2160), (-1920, 0, 1920, 1080),
                                    (100, -1920, 1080, 1920), (0, 0, 3440, 1440)])
def test_fitted_camera_reaches_each_physical_corner(camera, screen):
    x, y, w, h = screen
    bounds = (.2, .08, .8, .8)
    box = fit_movement_rect(bounds, camera, (w, h))
    lft, top, right, bottom = box
    assert .2 < lft < right < .8 and .08 < top < bottom < .8
    assert (right-lft)*camera[0] / ((bottom-top)*camera[1]) == pytest.approx(w / h)
    recognizer = GestureRecognizer(GestureConfig(movement_rect=box, edge_assist=True, screen_aspect=w / h))
    backend = WindowsBackend()
    backend.screen_rect = screen
    sent = []
    backend._user32 = SimpleNamespace(SetCursorPos=lambda a, b: sent.append((a, b)))
    for i, (u, v) in enumerate([(.5, .5), (0, 0), (1, 0), (1, 1), (0, 1)]):
        # Offset the wrist so landmark 8 lands exactly at each boundary.
        sample = hand(i/30, x=lft+u*(right-lft)+.064, y=top+v*(bottom-top)+.312, pinch=.8)
        result = recognizer.process(sample)
        assert result.gesture == "move"
        backend.move(*result.cursor)
    assert sent == [(x+w//2, y+h//2), (x, y), (x+w-1, y),
                    (x+w-1, y+h-1), (x, y+h-1)]


def test_fit_respects_custom_calibration():
    lft, top, right, bottom = fit_movement_rect((.1, .2, .4, .4), (640, 480), (1920, 1080))
    assert (lft+right)/2 == pytest.approx(.25)
    assert (top+bottom)/2 == pytest.approx(.3)
    assert .1 < lft < right < .4 and .2 < top < bottom < .4


@pytest.mark.parametrize("camera", [(640, 480), (1280, 720), (720, 1280)])
@pytest.mark.parametrize("screen", [(3840, 2160), (1080, 1920), (3440, 1440)])
def test_screen_has_outer_travel_and_space_for_wrist(camera, screen):
    box = fit_movement_rect((.2, .08, .8, .8), camera, screen)
    left, top, right, bottom = box
    x0, y0, x1, y1 = motion_guide(box)
    assert .2 - 1e-9 <= x0 < left < right < x1 <= .8 + 1e-9
    assert .08 - 1e-9 <= y0 < top < bottom < y1 <= .8
    assert bottom <= .50 + 1e-9
    rec = GestureRecognizer(GestureConfig(movement_rect=box, edge_assist=True))
    for i, (x, y) in enumerate([(x0, y1), (x1, y1), (x1, y0), (x0, y0)]):
        result = rec.process(hand(i / 30, x=x+.064, y=y+.312, pinch=.8))
        assert result.cursor == (float(x == x1), float(y == y1))


def test_precision_is_monotone_symmetric_and_leaves_centre_linear():
    left, right = ScreenEdge(), ScreenEdge()
    previous = -1.
    for i in range(1001):
        x = i / 1000
        y = left(x)
        assert 0 <= y <= 1 and y > previous
        assert y == pytest.approx(1 - right(1-x))
        if .25 <= x <= .75 or x <= .01 or x >= .99:
            assert y == pytest.approx(x)
        previous = y
    assert left(.065) - left(.035) == pytest.approx(.01)


@pytest.mark.parametrize("aspect", [1., 9/16, 4/3, 16/9, 21/9, 32/9])
def test_precision_only_slows_long_axis_and_never_loses_pixels(aspect):
    rec = GestureRecognizer(GestureConfig(edge_assist=True, screen_aspect=aspect))
    for edge, ratio in zip(rec._edges, (aspect, 1/aspect)):
        values = [edge(i / 4000) for i in range(4001)]
        assert values[0] == 0 and values[-1] == 1
        assert all(a < b for a, b in zip(values, values[1:]))
        assert values == pytest.approx([1 - v for v in reversed(values)])
        assert values[40] == pytest.approx(.01)
        assert values[1000] == pytest.approx(.25)
        assert values[2000] == pytest.approx(.5)
        gain = (values[260] - values[140]) / .03
        assert gain == pytest.approx(max(.2, min(1., ratio ** -.5) / 3))
        if ratio <= 1:
            assert edge(.08) == pytest.approx(ScreenEdge()(.08))
        else:
            assert edge(.08) < ScreenEdge()(.08)


@pytest.mark.parametrize("ratio", [0, -1, float("nan"), float("inf")])
def test_invalid_screen_aspect_is_rejected(ratio):
    with pytest.raises(ValueError):
        GestureConfig(screen_aspect=ratio)


@pytest.mark.parametrize("far", [False, True])
def test_reverse_after_deep_overshoot_clears_edge_without_motion_from_tremor(far):
    edge = ScreenEdge()

    def distance(x):
        return 1 - edge(1 - x) if far else edge(x)

    assert distance(.5) == .5
    for point in [0., -.08, -.2, -.4, -.39, -.395]:
        assert distance(point) == 0
    # A purposeful inward turn moves the cursor before crossing the guide.
    positions = [distance(x) for x in (-.3, -.1, -.05, 0., .02, .04, .15, .25)]
    assert 0 < positions[0] < positions[-1] == .25
    assert positions == sorted(positions)
    assert distance(0.) == 0
    for point in (-.05, -.08, -.04, 0):
        assert distance(point) == 0


def test_tracking_loss_forgets_overshoot():
    rec = GestureRecognizer(GestureConfig(edge_assist=True, smoothing=1.))
    rec.process(hand(0, x=.04))
    assert rec.process(hand(.05, x=.12)).cursor[0] > 0
    rec.reset()
    assert rec.process(hand(.1, x=.12)).cursor[0] == 0
