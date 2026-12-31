"""Measure synthetic recognition behavior and CPU cost without camera/input APIs.

Run from the repository with ``python scripts/benchmark_recognition.py``. The
benchmark measures the current recognizer only. Results describe artificial
landmarks, not real-user accuracy, camera latency or detector performance.
"""

import argparse
import json
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil, cos, pi, sin
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handbridge.models import HandSample, Landmark
from handbridge.recognition import GestureConfig, GestureRecognizer
from scripts.generate_demo import synthetic_hand

ROOT = Path(__file__).resolve().parents[1]


class CurrentAdapter:
    def __init__(self):
        # Include optional shortcut recognition in this algorithm benchmark.
        self.recognizer = GestureRecognizer(GestureConfig(advanced_gestures=True))
        self.recognizer.process(synthetic_hand(-.03, pinch=.8))

    @staticmethod
    def prepare(sample):
        return sample

    def process(self, sample):
        return self.recognizer.process(sample)

    @staticmethod
    def events(result):
        return [(event.name, event.data) for event in result.events]


def transformed(sample, rotation=0., scale=.16):
    wrist = sample.landmarks[0]
    factor = scale / .16
    points = []
    for point in sample.landmarks:
        x, y = (point.x - wrist.x) * factor, (point.y - wrist.y) * factor
        points.append(Landmark(wrist.x + x * cos(rotation) - y * sin(rotation),
                               wrist.y + x * sin(rotation) + y * cos(rotation),
                               point.z * factor))
    return HandSample(sample.timestamp, tuple(points), sample.handedness)


@dataclass(frozen=True)
class Scenario:
    name: str
    duration: float

    def samples(self, fps):
        result = []
        for number in range(round(self.duration * fps) + 1):
            timestamp = number / fps
            if self.name.startswith("swipe_"):
                direction = self.name.removeprefix("swipe_")
                travel = max(0., min(.3, (timestamp - .2) * .85))
                dx = travel * (-1 if direction == "left" else 1) if direction in {"left", "right"} else 0
                dy = travel * (-1 if direction == "up" else 1) if direction in {"up", "down"} else 0
                sample = synthetic_hand(timestamp, "open", x=.5 + dx, y=.7 + dy)
            elif self.name in {"click", "double_click", "drag"}:
                closed = timestamp < (1.2 if self.name == "drag" else .15)
                if self.name == "double_click":
                    # The open gap must be long enough for a 15 fps camera to see a
                    # release; the release debounce and confirmation live inside it.
                    closed = closed or .32 <= timestamp < .5
                dx = min(.16, max(0., timestamp - .55) * .3) if self.name == "drag" else 0.
                sample = synthetic_hand(timestamp, pinch=.1 if closed else .6, x=.5 + dx)
            elif self.name in {"fist_open", "open_fist"}:
                source, target, bridge = (("fist", "open", "two_finger_scroll")
                                          if self.name == "fist_open"
                                          else ("open", "fist", "pointer"))
                pose = source if timestamp < .3 else (bridge if timestamp < .43 else target)
                if pose == "fist" and number % 2:
                    pose = "thumbs_up"  # Thumb changes must not split the fist category.
                sample = synthetic_hand(timestamp, pose)
            else:
                raise ValueError(self.name)
            result.append(sample)
        return result


SCENARIOS = [Scenario(name, 1.2) for name in (
    "swipe_left", "swipe_right", "swipe_up", "swipe_down",
)] + [Scenario("click", 1.), Scenario("double_click", 1.), Scenario("drag", 1.8),
      Scenario("fist_open", 1.2), Scenario("open_fist", 1.2)]


def run_case(factory, samples, repeats):
    # An untimed pass warms Python code paths and allocations.
    adapter = factory()
    for sample in samples:
        adapter.process(adapter.prepare(sample))
    durations, reference, repeat_consistent = [], None, True
    for _ in range(repeats):
        adapter = factory()
        prepared = [adapter.prepare(sample) for sample in samples]
        events = []
        for sample in prepared:
            started = perf_counter_ns()
            result = adapter.process(sample)
            durations.append(perf_counter_ns() - started)
            events.extend(adapter.events(result))
        if reference is None:
            reference = events
        elif events != reference:
            repeat_consistent = False
    counts = Counter(name for name, _ in reference)
    ordered = sorted(durations)
    return {
        "frames_per_pass": len(samples), "measured_passes": repeats,
        "event_counts": dict(sorted(counts.items())),
        "discrete_events": [name for name, _ in reference if name not in {"move", "drag"}],
        "repeat_consistent": repeat_consistent,
        "recognition_ms": {
            "p50": round(median(durations) / 1_000_000, 6),
            "p95": round(ordered[ceil(len(ordered) * .95) - 1] / 1_000_000, 6),
            "samples": len(durations),
        },
    }


def evaluate(factory, repeats):
    cases = []
    for fps in (15, 30, 60):
        for scenario in SCENARIOS:
            measured = run_case(factory, scenario.samples(fps), repeats)
            cases.append({"fps": fps, "scenario": scenario.name, **measured})
    invariant_cases = []
    for scale in (.06, .16, .3):
        for angle in (0, 90, 180, 270):
            adapter = factory()
            seen = []
            for frame in range(16):
                sample = transformed(synthetic_hand(frame / 30), angle * pi / 180, scale)
                seen.extend(adapter.events(adapter.process(adapter.prepare(sample))))
            invariant_cases.append({
                "rotation_degrees": angle, "palm_scale": scale,
                "pointer_move_detected": any(name == "move" for name, _ in seen),
            })
    consistent = all(
        len({tuple(case["discrete_events"]) for case in cases if case["scenario"] == scenario.name}) == 1
        for scenario in SCENARIOS
    )
    return {
        "fps_cases": cases,
        "all_scenarios_fps_consistent": consistent,
        "rotation_scale_cases": invariant_cases,
        "pointer_cases_passed": sum(case["pointer_move_detected"] for case in invariant_cases),
        "pointer_cases_total": len(invariant_cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "benchmark.json")
    parser.add_argument("--repeats", type=int, default=10)
    arguments = parser.parse_args()
    if not 1 <= arguments.repeats <= 100:
        parser.error("--repeats must be between 1 and 100")
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "methodology": {
            "configuration": "Optional advanced gestures enabled; pointer seeded before pinch scenarios.",
            "input": "Deterministic anatomical toy landmarks, with the same timed paths at 15/30/60 FPS.",
            "timing": "perf_counter_ns around recognition only; input preparation/event aggregation excluded; one warm-up pass.",
            "discrete_events": "All events except per-frame move/drag updates; list order and counts compared across FPS.",
            "rotation_scale": "Pointer posture rotated in the image plane by 0/90/180/270 degrees at 3 palm scales.",
            "limits": [
                "Synthetic sequences do not measure real-user gesture accuracy or robustness to detector noise.",
                "Camera acquisition, MediaPipe detection, Qt drawing and actual desktop input are excluded.",
                "Absolute CPU timings vary with machine load, Python version and power settings; no end-to-end latency claim is implied.",
            ],
        },
        "current": evaluate(CurrentAdapter, arguments.repeats),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(arguments.output)
    print("Current: FPS-consistent =", report["current"]["all_scenarios_fps_consistent"],
          "pointer rotation/scale cases =", report["current"]["pointer_cases_passed"], "/",
          report["current"]["pointer_cases_total"])


if __name__ == "__main__":
    main()
