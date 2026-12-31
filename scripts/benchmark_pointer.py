"""Compare cursor response on identical synthetic trajectories, without desktop input."""

import argparse
import json
import sys
from contextlib import ExitStack, closing
from dataclasses import replace
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, pstdev
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handbridge.recognition import GestureConfig, GestureRecognizer
from scripts.generate_demo import synthetic_hand


def measure(fps: int, adaptive: bool) -> dict:
    recognizer = GestureRecognizer(GestureConfig(adaptive_pointer=adaptive))
    unexpected = 0

    def track(frame, target, tip_noise=0.):
        nonlocal unexpected
        # Place the index tip, taking account of its offset from the wrist.
        sample = synthetic_hand(frame / fps, x=.2 + .6 * target + .064)
        if tip_noise:
            points = list(sample.landmarks)
            points[8] = replace(points[8], x=points[8].x + .6 * tip_noise)
            sample = replace(sample, landmarks=tuple(points))
        result = recognizer.process(sample)
        unexpected += [event.name for event in result.events] != ["move"]
        return result.cursor[0]

    rng = Random(123)
    stationary = [track(i, .5 + rng.gauss(0, .004)) for i in range(600)]
    metrics = {"stationary_std_px_1920": pstdev(stationary[fps:]) * 1920}
    recognizer.reset()
    rng = Random(123)
    fingertips = [track(i, .5, tip_noise=rng.gauss(0, .004)) for i in range(600)]
    metrics["tip_only_std_px_1920"] = pstdev(fingertips[fps:]) * 1920
    for speed, label in ((.025, "fine"), (.25, "medium"), (1., "fast")):
        recognizer.reset()
        lag = []
        for i in range(-fps, fps // 2 + 1):
            target = .25 + speed * max(0, i / fps)
            measured = track(i, target)
            if i / fps >= .15:
                lag.append(abs(target - measured) / speed * 1000)
        metrics[f"{label}_lag_ms"] = mean(lag)

    # Mix tremor and deliberate motion. Measure against the intended path,
    # not the noisy observation. Include the initial acceleration from rest.
    for speed, label in ((.025, "fine"), (.25, "medium")):
        rng = Random(47)
        squared_errors = []
        for _ in range(40):
            recognizer.reset()
            for i in range(-fps, fps // 2 + 1):
                target = .25 + speed * max(0, i / fps)
                measured = track(i, target + rng.gauss(0, .004))
                if i > 0:
                    squared_errors.append((target - measured) ** 2)
        metrics[f"noisy_{label}_rmse_px_1920"] = sqrt(mean(squared_errors)) * 1920

    # Sudden reversal, then a hard stop. Check for drift in either direction.
    recognizer.reset()
    turn = fps // 3
    positions = [track(i, .3 + min(i, 2 * turn - i) / fps) for i in range(2 * turn + 1)]
    metrics["reversal_error_px_1920"] = abs(positions[turn + 1] - (.3 + (turn - 1) / fps)) * 1920
    stopped = [track(2 * turn + i, .3) for i in range(1, fps + 1)]
    metrics["stop_error_after_one_frame_px_1920"] = abs(stopped[0] - .3) * 1920
    metrics["overshoot_px_1920"] = max(0, .3 - min(stopped)) * 1920
    return {**{k: round(v, 3) for k, v in metrics.items()}, "unexpected_frames": unexpected}


def measure_model(path: Path, backend: str, compare_threads: bool = False) -> dict:
    """Time repeated in-memory frames separately from cursor filtering."""
    import cv2

    from handbridge.tracking import HandTracker

    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"无法读取样图 {path}")
    groups = {"static_images": None}
    if compare_threads:
        groups["single_thread"] = 1
    timings = {name: [] for name in groups}
    detections = {name: [] for name in groups}
    with ExitStack() as stack:
        trackers = {
            name: stack.enter_context(closing(HandTracker(backend, inference_threads=threads)))
            for name, threads in groups.items()
        }
        # Alternate the order to distribute changes in machine load across
        # both configurations. Each detector retains its own tracking state.
        for i in range(36):
            for name in (reversed(trackers) if i % 2 else trackers):
                start = perf_counter()
                hands = trackers[name].process(frame, i / 30)
                elapsed = (perf_counter() - start) * 1000
                if i >= 6:
                    timings[name].append(elapsed)
                    detections[name].append(len(hands.visible))
    return {
        name: {
            "threads": trackers[name].inference_threads,
            "median_ms": round(median(values), 2),
            "mean_ms": round(mean(values), 2),
            "p95_ms": round(sorted(values)[int(.95 * len(values))], 2),
            "mean_hands": round(mean(detections[name]), 2),
        }
        for name, values in timings.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image", action="append", type=Path, default=[])
    parser.add_argument("--compare-threads", action="store_true",
                        help="Compare automatic and single-thread CPU inference on each --image.")
    args = parser.parse_args()
    if args.compare_threads and not args.image:
        parser.error("--compare-threads requires --image")
    report = {
        "synthetic": {
            fps: {"classic": measure(fps, False), "adaptive": measure(fps, True)}
            for fps in (8, 15, 20, 30, 60)
        },
        "static_images": {},
    }
    for path in args.image:
        for backend in ("tasks", "lite", "fast"):
            results = measure_model(path, backend, args.compare_threads)
            for group, values in results.items():
                report.setdefault(group, {}).setdefault(str(path), {})[backend] = values
    summary = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
