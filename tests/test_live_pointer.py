"""Deterministic live pointer checks without opening a camera or sending input."""

from statistics import mean, pstdev

import pytest

from handbridge.models import HandSample
from handbridge.recognition import GestureConfig
from scripts.benchmark_camera import summarize
from scripts.benchmark_filter import BenchmarkRecognizer, LivePointer
from scripts.generate_demo import synthetic_hand


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_live_pointer_improves_time_aligned_sweep_and_does_not_coast(fps):
    live, reference = BenchmarkRecognizer(), BenchmarkRecognizer()
    age = .018
    errors, baseline = [], []
    for i in range(fps + 1):
        t = i / fps
        target = .2 + t * .4
        sample = synthetic_hand(t, x=.264 + .6 * target)
        result = live.process(sample, frame_age=age)
        old = reference.process(sample)
        assert result.events[0].data["x"] == result.cursor[0]
        if t >= .3:
            future = target + age * .4
            errors.append(abs(future - result.cursor[0]))
            baseline.append(abs(future - old.cursor[0]))
            assert 0 < result.cursor[0] - old.cursor[0] <= .012
    assert mean(errors) < .75 * mean(baseline)
    stopped = synthetic_hand(1 + 1 / fps, x=.264 + .6 * .6)
    assert live.process(stopped, frame_age=age).cursor == reference.process(stopped).cursor


def test_subpixel_noise_is_damped_but_small_adjustments_still_settle():
    pointer = LivePointer(.35)
    values = []
    for i in range(60):
        pos = (.5 + (-1)**i * .00035, .5)
        values.append(pointer.update(pos, pos, 1/30, .018)[0])
    assert pstdev(values[20:]) < .0001
    for _ in range(60):
        out = pointer.update((.501, .5), (.501, .5), 1/30, .018)
    assert out == pytest.approx((.501, .5), abs=1e-6)


def test_fast_start_closes_gap_without_extrapolating_on_first_step():
    pointer = LivePointer(.35)
    for _ in range(6):
        pointer.update((.4, .4), (.4, .4), .033, .012)
    x, y = pointer.update((.44, .4), (.434, .4), .033, .012)
    assert .434 < x <= .44 and y == .4
    assert pointer.update((.44, .4), (.44, .4), .033, .012) == (.44, .4)


def test_quiet_band_releases_for_continuous_fine_motion():
    pointer = LivePointer(.35)
    for i in range(60):
        target = (.4 + .0008*i, .5)
        x, y = pointer.update(target, target, 1/30, .01)
    assert abs(x - target[0]) < .0001 and y == .5


def test_live_pointer_reversal_stall_and_edges():
    pointer = LivePointer(.35)
    for x in (.91, .95, .999):
        out = pointer.update((x, .5), (x, .5), .033, .02)
    assert out == (1, .5)
    assert pointer.update((.97, .5), (.97, .5), .033, .02) == (.97, .5)
    for gap, age in [(.2, .02), (.033, .12), (.033, -.1)]:
        assert pointer.update((.94, .5), (.94, .5), gap, age) == (.94, .5)
        assert pointer.update((.92, .5), (.92, .5), .033, .02) == (.92, .5)


@pytest.mark.parametrize("config", [GestureConfig(smoothing=1), GestureConfig(adaptive_pointer=False)])
def test_disabled_live_correction_keeps_original_coordinates(config):
    live, reference = BenchmarkRecognizer(config), BenchmarkRecognizer(config)
    for i in range(20):
        sample = synthetic_hand(i/30, x=.4 + i*.012)
        assert live.process(sample, frame_age=.02) == reference.process(sample)


def test_pinch_locks_the_displayed_position_and_tracking_loss_discards_velocity():
    rec = BenchmarkRecognizer()
    for i in range(5):
        last = rec.process(synthetic_hand(i/30, x=.4 + i*.02), frame_age=.018)
    for i in (5, 6, 7):
        result = rec.process(synthetic_hand(i/30, x=.52, pinch=.1), frame_age=.018)
        assert result.cursor == last.cursor
    rec.process(HandSample(.3, ()), frame_age=.018)
    next_hand = synthetic_hand(.34, x=.65)
    assert rec.process(next_hand, frame_age=.018) == BenchmarkRecognizer().process(next_hand)


def test_camera_report_requires_valid_samples_and_interpolates_at_output_time():
    assert summarize([]) == {"frames": 0}
    rows = []
    for i in range(24):
        t = i / 30
        x = .2 + .3*t
        rows.append([t, 7+t, .015, 1, x, .5, x, .5, x+.3*.015, .5])
    report = summarize(rows)
    assert report["fps"] == 30 and report["hold_pairs"] == 0
    assert "median_step_px_1920x1080" not in report
    assert report["estimated_median_horizontal_error_px_1920"] == {"filtered": 8.64, "live": 0.}
