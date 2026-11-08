"""Behavioural tests for the pointer filter: quiet at rest, quick when moving."""

import random

import pytest

from handbridge.filtering import OneEuro, OneEuro2D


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
