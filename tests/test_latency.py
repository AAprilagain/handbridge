"""Reproducible Windows timings without a camera, GUI, or desktop input."""

from dataclasses import replace

import pytest

from handbridge.dpi import to_pixels
from handbridge.models import GestureEvent, HandFrame
from handbridge.settings import AppSettings
from scripts.benchmark_latency import HOLD, Probe, Sample, onset_delays, steady_pairs, summarize
from scripts.generate_demo import synthetic_hand


def departure(lag=0):
    rows = []
    for i in range(-6, 10):
        t = HOLD + i/30
        x = .5 if i <= 0 else .5 - .025*i
        y = .5 if i <= lag else .5 - .025*(i-lag)
        rows.append(Sample(i, t, t+.012, t+.013, i%3 != 0, i > lag, (x,.5), (x,.5),
                           (y,.5), (y,.5)))
    return rows


@pytest.mark.parametrize("lag", [0, 1, 3])
def test_onset_includes_wait_for_cursor_to_move(lag):
    rows = departure(lag)
    assert onset_delays(rows, 0.) == pytest.approx([lag/30 + .013])
    report = summarize(rows, 0.)
    assert report["all"]["frame_to_readback_ms_p50_p95"] == [13., 13.]
    assert report["all"]["n"] == 9-lag
    assert report["track_only"]["n"] + report["regular"]["n"] == 9-lag


def test_no_fake_motion_across_missing_frames_or_stationary_readbacks():
    rows = departure(2)
    assert not onset_delays(rows[:8]+rows[9:], 0.)
    assert not onset_delays([replace(r, changed=False) for r in rows], 0.)
    assert not onset_delays([replace(r, raw=(.5,.5)) for r in rows], 0.)
    assert "all" not in summarize([], None)


def test_stillness_is_selected_by_input_and_excludes_clipped_or_missing_frames():
    rows = departure()[:6]
    assert list(steady_pairs(rows)) == [(rows[-2], rows[-1])]
    assert not list(steady_pairs([replace(r, raw=(0., .5)) for r in rows]))
    assert not list(steady_pairs([*rows[:-1], replace(rows[-1], raw=(.52, .5))]))
    assert not list(steady_pairs([*rows[:-1], replace(rows[-1], frame=10)]))


class TestPointer:
    point = (35, 42)
    blocked = False

    def move(self, x, y):
        if not self.blocked:
            self.point = to_pixels(x, y, rect=(0, 0, 1920, 1080))

    def _cursor_point(self):
        return self.point


def test_only_verified_in_window_moves_count(monkeypatch):
    monkeypatch.setattr("scripts.benchmark_latency.virtual_screen", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr("scripts.benchmark_latency.perf_counter", lambda: t + .012)
    backend = TestPointer()
    probe = Probe(AppSettings(), lambda: (50, 50, 501, 301), backend)
    for i in range(10):
        t = i / 30
        probe.observe(HandFrame(synthetic_hand(t, x=.5)), True)
        for name in ("drag_start", "pinch", "click", "scroll", "custom_combo"):
            probe.execute(GestureEvent(name, t), {})
        probe.execute(GestureEvent("move", t, {"x": .5, "y": .5}), {})
    assert probe.origin == (35, 42) and backend.point == (300, 200)
    assert len(probe.rows) == 6 and not any(r.changed for r in probe.rows)
    backend.blocked = True
    probe.execute(GestureEvent("move", t, {"x": 0., "y": .8}), {})
    assert probe.invalid == 1 and len(probe.rows) == 6
    probe.region = lambda: None
    probe.execute(GestureEvent("move", t, {"x": 0., "y": .8}), {})
    assert probe.invalid == 1
