"""Behavioural tests for the pointer filter: quiet at rest, quick when moving."""

import random

import pytest

from handbridge.filtering import AdaptivePointer, OneEuro, OneEuro2D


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


def test_adaptive_axes_are_independent_and_never_predict_past_the_sample():
    moving = AdaptivePointer(.35)
    still = AdaptivePointer(.35)
    last = .3
    for i in range(120):
        x = .3 + .02 * min(i, max(0, 40 - i))
        y = .5 + (-1)**i * .004
        dt = (1/60, 1/30, 1/20)[i % 3]
        cx, cy = moving(x, y, dt)
        assert min(last, x) <= cx <= max(last, x)
        assert cy == still(.3, y, dt)[1]
        last = cx
    assert last == pytest.approx(.3)
    assert moving(.8, .5, 0) == (cx, cy)
    assert moving(float("nan"), float("inf"), .1) == (cx, cy)
    moving.reset()
    assert moving(.8, .2, .02) == (.8, .2)


@pytest.mark.parametrize("fps", [8, 15, 20, 30, 60])
def test_adaptive_filter_improves_pointer_trajectory_and_stationary_noise(fps):
    from scripts.benchmark_pointer import measure

    classic, adaptive = measure(fps, False), measure(fps, True)
    assert adaptive["stationary_std_px_1920"] < classic["stationary_std_px_1920"]
    assert adaptive["tip_only_std_px_1920"] < classic["tip_only_std_px_1920"]
    assert adaptive["noisy_medium_rmse_px_1920"] < classic["noisy_medium_rmse_px_1920"]
    # On very slow noisy motion, limit the precision cost of stabilizing rest.
    assert adaptive["noisy_fine_rmse_px_1920"] < classic["noisy_fine_rmse_px_1920"] + .5
    for key in ("fine_lag_ms", "medium_lag_ms", "fast_lag_ms", "reversal_error_px_1920"):
        assert adaptive[key] < classic[key]
    assert adaptive["stop_error_after_one_frame_px_1920"] < 1
    assert adaptive["unexpected_frames"] == adaptive["overshoot_px_1920"] == 0
