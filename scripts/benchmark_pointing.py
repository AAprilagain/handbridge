"""Compare pointer algorithms offline. No camera, mouse input or target snapping.

From the repository root: python -m scripts.benchmark_pointing [--tune]
"""
from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from itertools import product
from statistics import fmean, pstdev

from handbridge.filtering import AdaptivePointer, PointerFilter, PointingTuning, ScreenEdge
from handbridge.recognition import filter_tuning

WIDTH, HEIGHT = 1599, 899
RESPONSE = .35


@dataclass(frozen=True)
class Trial:
    hz: int
    speed: float
    samples: list[tuple[float, float, float, float]]


def trials(seed, rates, repeats):
    """Horizontal approach to a fixed point plus independent noise on both axes.

    A half-second movement is preceded and followed by a one-second hold.
    The test signal includes small, random camera interval fluctuations, 6 Hz
    tremor, white noise and a weak correlated component. Seeded for A/B parity.
    """
    rng = random.Random(seed)
    for hz, speed, amplitude, _ in product(rates, (1., .2, .05, .02), (.002, .004), range(repeats)):
        phase = rng.random() * math.tau
        t, dx, dy = -1., 0., 0.
        sequence = []
        while t < 1.5:
            ideal = .25 + speed * min(.5, max(0., t))
            dx = .75 * dx + .3 * rng.gauss(0., 1.)
            dy = .75 * dy + .3 * rng.gauss(0., 1.)
            a = t * math.tau * 6 + phase
            x = ideal + amplitude * (rng.gauss(0., 1.) + dx + .6 * math.sin(a))
            y = .5 + amplitude * (rng.gauss(0., 1.) + dy + .6 * math.cos(a))
            sequence.append((t, x, y, ideal))
            t += rng.uniform(.90, 1.10) / hz
        yield Trial(hz, speed, sequence)


def pointer(tuning):
    if tuning is None:
        return PointerFilter(*filter_tuning(RESPONSE), RESPONSE)
    return AdaptivePointer(RESPONSE, tuning=tuning)


def sweep_lag(tuning, hz):
    """Horizontal offset divided by 1 width/s, without simulated input noise."""
    f = pointer(tuning)
    offsets = []
    for i in range(-10, hz // 2 + 1):
        t = i / hz
        ideal = .25 + max(0., t)
        x, _ = f(ideal, .5, 1 / hz)
        if t >= .15:
            offsets.append(abs(ideal - x))
    return fmean(offsets) * 1000


def edge_approach(adaptive, amplitude, hz=20):
    """Mean absolute horizontal error while adjusting near the taskbar edge."""
    rng = random.Random(1048)
    errors = []
    for speed, trial in product((.02, .05, .10), range(16)):
        f = AdaptivePointer(RESPONSE, edge_assist=True) if adaptive else pointer(None)
        edge = ScreenEdge()
        for i in range(-hz, hz + 1):
            t = i / hz
            raw = .068 - speed * min(.5, max(0., t))
            tremor = .5 * math.sin(math.tau * (6 * t + trial * .17))
            x = edge(raw + amplitude * (rng.gauss(0., 1.) + tremor))
            u, _ = f(x, 1., 1 / hz)
            if .15 < t <= .5:
                errors.append(abs(u - ScreenEdge.precision(raw)) * WIDTH)
    return fmean(errors)


def measure(tuning, data):
    metrics = []
    for trial in data:
        f = pointer(tuning)
        last = trial.samples[0][0] - 1 / trial.hz
        moving, stopping, rest, errors = [], [], [], []
        for t, x, y, ideal in trial.samples:
            u, v = f(x, y, t - last)
            last = t
            error = math.hypot((u - ideal) * WIDTH, (v - .5) * HEIGHT)
            if .15 <= t <= .5:
                moving.append(abs(u - ideal) * WIDTH)
            if .5 < t <= .7:
                stopping.append(error)
            if t >= .8:
                rest.append((u * WIDTH, v * HEIGHT))
                errors.append(error)
        # Equal weight per trial avoids favouring the highest frame rate.
        jitter = math.hypot(*(pstdev(a) for a in zip(*rest)))
        step = fmean(math.dist(a, b) for a, b in zip(rest, rest[1:]))
        metrics.append((jitter, step, fmean(moving) if trial.speed <= .05 else None,
                        fmean(moving) if trial.speed >= .2 else None, fmean(stopping),
                        fmean(errors), fmean(e <= 8 for e in errors) * 100))
    return tuple(fmean(x for x in a if x is not None) for a in zip(*metrics))


def grid_search():
    """Select on synthetic training trajectories only. Lower ratios are better."""
    data = list(trials(1523, (15, 20, 30, 60), 2))
    baseline = measure(None, data)
    options = []
    for args in product((.15, .21, .27), (.2, .4, .6), (.025, .05, .085), (.3, .5, .7)):
        tuning = PointingTuning(*args)
        result = measure(tuning, data)
        ratios = [a / b for a, b in zip(result[:6], baseline[:6])]
        # Require stabilization without trading away fine approach accuracy.
        if ratios[0] < 1 and ratios[2] <= 1 and result[-1] >= baseline[-1]:
            options.append((fmean(ratios), args, tuple(round(v, 3) for v in ratios)))
    print("Candidates meeting constraints:", len(options))
    for row in sorted(options)[:5]:
        print("Mean, parameters, ratios:", *row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Run the separate 81-point tuning grid")
    args = parser.parse_args()
    if args.tune:
        grid_search()
    print("Hz mode jitter_px step_px fine_px fast_px stop_px rest_error_px within_8px_pct lag_ms")
    for hz in (15, 20, 30, 60):
        data = list(trials(91875 + hz, (hz,), 24))
        for name, tuning in (("classic", None), ("adaptive", PointingTuning())):
            metrics = (*measure(tuning, data), sweep_lag(tuning, hz))
            print(hz, name, *(f"{v:.3f}" for v in metrics))
    print("20 Hz taskbar approach: noise, classic_px, adaptive_px")
    for noise in (0., .002, .004):
        print(noise, *(f"{edge_approach(a, noise):.3f}" for a in (False, True)))


if __name__ == "__main__":
    main()
