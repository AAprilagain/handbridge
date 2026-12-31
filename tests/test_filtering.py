"""Behavioural tests for the pointer filter: quiet at rest, quick when moving."""

import random

import pytest

from handbridge.filtering import (
    AdaptivePointer,
    MotionLead,
    OneEuro,
    OneEuro2D,
    PointerFilter,
    ScreenEdge,
)
from handbridge.recognition import GestureConfig, GestureRecognizer, filter_tuning


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_motion_lead_requires_sustained_fast_motion_and_stops_on_reversal(fps):
    lead = MotionLead()
    for i in range(5):
        x, y = .3 + .8 * i / fps, .3 - .02 * i / fps
        u, v = lead((x, y), i / fps)
        assert v == y
        if i < 2:
            assert x == u
        else:
            assert x < u <= x + .018
    assert lead((x, y), 5 / fps) == (x, y)
    assert lead((.2, y), 6 / fps) == (.2, y)
    assert lead((.1, y), 7 / fps)[0] < .1
    assert lead((.03, y), 7 / fps + .2) == (.03, y)
    lead.reset()
    assert lead((.8, .1), 2.) == (.8, .1)


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_decisive_start_breaks_out_of_a_noisy_hold_in_one_frame(fps):
    pointer = AdaptivePointer(.35)
    for i in range(fps):
        pointer(.4 + (-1)**i * .002, .5, 1 / fps)
    x, y = pointer(.445, .5, 1 / fps)
    assert .4 + .65 * .045 < x <= .445
    assert y == .5


def test_lead_withdraws_while_braking_before_a_reversal():
    lead = MotionLead()
    for i in range(4):
        x, y = .3 + .03 * i, .35
        u, v = lead((x, y), i / 30)
    assert 0 < u - x <= .009 + 1e-9
    assert lead((x + .009, y), 4 / 30) == (x + .009, y)


def test_motion_lead_does_not_cross_or_predict_past_a_boundary():
    lead = MotionLead()
    for i, value in enumerate((.2, .5, .9, .997, 1.)):
        u, v = lead((value, 1. - value), i / 30)
        if value < 1.:
            assert 0 < u < 1 and 0 < v < 1
        else:
            assert (u, v) == (1., 0.)


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_adaptive_sweep_has_lower_lag_than_classic_and_stops_at_target(fps):
    def lag(pointer):
        errors = []
        for i in range(-10, fps // 2 + 1):
            target = .25 + max(0., i / fps)
            x, _ = pointer(target, .5, 1 / fps)
            if i / fps >= .15:
                errors.append(abs(target - x))
        return sum(errors) / len(errors)

    adaptive = AdaptivePointer(.35)
    classic = PointerFilter(*filter_tuning(.35), .35)
    assert lag(adaptive) < lag(classic) * .6
    target = .25 + (fps // 2) / fps
    assert adaptive(target, .5, 1 / fps)[0] == pytest.approx(target, abs=.0015)


def test_adaptive_pointer_reaches_exact_edges_without_resetting_the_other_axis():
    reference = AdaptivePointer(.35, edge_assist=True)
    edge = AdaptivePointer(.35, edge_assist=True)
    for i in range(60):
        x = 0. if i < 30 else 1.
        y = .2 + i / 100
        u, v = edge(x, y, 1 / 30)
        assert u == x
        assert v == reference(.5, y, 1 / 30)[1]
    assert edge(0., 1., .05) == (0., 1.)
    assert edge(1., 0., .05) == (1., 0.)


@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_slow_adjustment_along_taskbar_stays_responsive(fps):
    # Simulate a small correction near the left end of a 1600 px taskbar.
    # ScreenEdge compresses this strip, so a second strong hold feels sticky.
    offsets = []
    for speed in (.02, .05, .1):
        pointer = AdaptivePointer(.35, edge_assist=True)
        edge = ScreenEdge()
        for i in range(-fps, fps + 1):
            t = i / fps
            target = edge(.068 - speed * min(.5, max(0., t)))
            x, y = pointer(target, 1., 1 / fps)
            assert y == 1.
            if .15 < t <= .5:
                offsets.append(abs(x - target) * 1599)
        assert abs(x - target) * 1599 < .1
    assert sum(offsets) / len(offsets) < 2.5


def test_adaptive_pointer_rejects_invalid_time_and_forgets_stale_motion():
    f = AdaptivePointer(.35)
    f(.1, .2, .04)
    expected = f(.8, .65, .04)
    for dt in (0., -1., float("nan"), float("inf")):
        assert f(1., .2, dt) == expected
    assert f(float("nan"), float("inf"), .03) == expected
    assert f(.33, .31, .4) == (.33, .31)
    f.reset()
    assert f(.9, .85, .01) == (.9, .85)


def test_adaptive_and_classic_modes_honor_bypass_and_do_not_share_state():
    with pytest.raises(ValueError):
        GestureConfig(adaptive_pointer=1)
    for active, expected in ((True, AdaptivePointer), (False, PointerFilter)):
        rec = GestureRecognizer(GestureConfig(adaptive_pointer=active))
        assert isinstance(rec._filter, expected)
        raw = GestureRecognizer(GestureConfig(adaptive_pointer=active, smoothing=1))
        assert raw._filter_cursor((.1, .2), .01) == (.1, .2)
        assert raw._filter_cursor((.105, .204), .01) == (.105, .204)


def test_initial_sample_passes_through_and_reset_forgets_history():
    filt = OneEuro(mincutoff=1.0, beta=1.0)
    assert filt(0.42, 1 / 30) == pytest.approx(0.42)
    assert filt(0.43, 1 / 30) > 0.42
    filt.reset()
    assert filt(0.9, 1 / 30) == pytest.approx(0.9)


def test_static_tremor_is_attenuated():
    random.seed(7)
    filt = OneEuro2D(mincutoff=2.1, beta=0.8)
    samples = [0.5 + random.gauss(0, 0.004) for _ in range(120)]
    outputs = [filt(value, 0.5, 1 / 30)[0] for value in samples]
    feed_in = samples[10:]
    feed_out = outputs[10:]
    spread_in = max(feed_in) - min(feed_in)
    spread_out = max(feed_out) - min(feed_out)
    assert spread_out < spread_in * 0.55
    assert sum(feed_out) / len(feed_out) == pytest.approx(0.5, abs=0.01)


def test_fast_motion_is_tracked_with_small_lag():
    filt = OneEuro(mincutoff=2.1, beta=0.8)
    frames = 40
    interval = 1 / 60
    positions = [0.3 + (0.4 * min(1.0, step / 12)) for step in range(frames)]
    worst = 0.0
    for position in positions:
        tracked = filt(position, interval)
        worst = max(worst, abs(tracked - position))
    assert worst < 0.09
    assert filt(positions[-1], interval) == pytest.approx(0.7, abs=0.01)


def test_speed_adaptive_cutoff_lags_less_than_a_fixed_low_pass():
    interval = 1 / 60
    adaptive = OneEuro(mincutoff=0.6, beta=3.0)
    # A fixed 0.6 Hz low-pass stands in for the previous EMA behaviour.
    fixed = OneEuro(mincutoff=0.6, beta=0.0)
    adaptive_lag = fixed_lag = 0.0
    for step in range(30):
        target = 0.2 + 0.5 * min(1.0, step / 10)
        adaptive_lag = max(adaptive_lag, abs(adaptive(target, interval) - target))
        fixed_lag = max(fixed_lag, abs(fixed(target, interval) - target))
    assert adaptive_lag < fixed_lag * 0.6


def test_repeated_or_backwards_timestamps_do_not_move_the_output():
    filt = OneEuro()
    filt(0.4, 1 / 30)
    settled = filt(0.6, 1 / 30)
    assert filt(0.9, 0) == pytest.approx(settled)
    assert filt(0.9, -1 / 30) == pytest.approx(settled)


def test_non_finite_input_is_ignored():
    filt = OneEuro()
    filt(0.5, 1 / 30)
    assert filt(float("nan"), 1 / 30) == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [
    {"mincutoff": 0}, {"mincutoff": float("nan")}, {"beta": -1}, {"dcutoff": 0},
])
def test_invalid_tuning_is_rejected(kwargs):
    with pytest.raises(ValueError):
        OneEuro(**kwargs)
