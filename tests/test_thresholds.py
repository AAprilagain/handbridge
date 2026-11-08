"""Threshold suggestion and DPI helpers: pure functions, no desktop side effects."""

from handbridge.dpi import to_pixels, virtual_screen
from handbridge.thresholds import suggest_thresholds


def bimodal(closed=(0.10, 0.11, 0.09, 0.12, 0.10, 0.11, 0.10),
            opened=(0.46, 0.5, 0.44, 0.48, 0.52, 0.47, 0.45)):
    return list(closed) + list(opened)


def test_suggested_thresholds_sit_between_the_two_clusters():
    close, open_ = suggest_thresholds(bimodal())
    assert 0.12 < close < open_ < 0.44


def test_suggestion_ignores_unusable_samples():
    samples = bimodal() + [float("nan"), float("inf"), 0, -1, 9.9, "x"]
    close, open_ = suggest_thresholds(samples)
    assert close < open_


def test_single_cluster_offers_no_suggestion():
    assert suggest_thresholds([0.1 + step * 0.002 for step in range(30)]) is None


def test_too_few_samples_offer_no_suggestion():
    assert suggest_thresholds(bimodal(closed=(0.1, 0.11), opened=(0.5, 0.51))) is None


def test_thresholds_stay_ordered_for_a_narrow_gap():
    result = suggest_thresholds(bimodal(closed=(0.10, 0.10, 0.10),
                                        opened=(0.16, 0.16, 0.16)))
    assert result is None or result[0] < result[1]


def test_virtual_screen_reports_a_usable_desktop():
    left, top, width, height = virtual_screen()
    assert width > 0 and height > 0
    assert all(type(value) is int for value in (left, top, width, height))
    assert to_pixels(0, 0, (left, top, width, height)) == (left, top)
    assert to_pixels(1, 1, (left, top, width, height)) == (left + width - 1, top + height - 1)


def test_normalized_points_clamp_to_the_requested_rect():
    rect = (-1920, 0, 3840, 1080)
    assert to_pixels(-3, 2, rect) == (-1920, 1079)
    assert to_pixels(0.5, 0.5, rect) == (-1920 + 1920, 540)
    assert to_pixels(0, 0, rect, margin=1) == (-1919, 1)
