"""Replay reach_probe landmark logs against both filters, entirely offline.

Use: python -m scripts.replay_pointing recordings/reach
Only session.json and hands.jsonl are read. No video, camera or desktop input.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median, pstdev

from handbridge.profiles import DEFAULT_PROFILES
from handbridge.recognition import GestureConfig
from handbridge.recording import read_frames
from handbridge.runtime import _HandGestures


def motion_stats(path):
    # Spatial spread includes intended motion. Second differences measure
    # frame-to-frame changes in direction and speed, not tracking accuracy.
    spread = math.hypot(*(pstdev(c) for c in zip(*path)))
    steps = [(x - u, y - v) for (u, v), (x, y) in zip(path, path[1:])]
    change = fmean(math.dist(a, b) for a, b in zip(steps, steps[1:]))
    return spread, fmean(math.hypot(*s) for s in steps), change


def slow_windows(rows):
    # Choose intervals from unfiltered index tip data only, independently of
    # the cursor under test and of any target. Windows intentionally overlap.
    for i in range(0, len(rows) - 6, 3):
        ts, tip, classic, adaptive = zip(*rows[i:i + 7])
        if any(not 0 < b - a <= .086 for a, b in zip(ts, ts[1:])):
            continue
        duration = ts[-1] - ts[0]
        travel = sum(math.dist(a, b) for a, b in zip(tip, tip[1:]))
        if travel / duration < .20 and math.dist(tip[0], tip[-1]) / duration < .08:
            yield (*motion_stats(classic), *motion_stats(adaptive))


def replay(folder):
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8-sig"))
    w, h = meta["screen"][2:]
    scale = min(1600 / w, 1000 / h)
    width, height = int(w * scale / 2) * 2 - 1, int(h * scale / 2) * 2 - 1
    rows, events, clicks = [], [Counter(), Counter()], [[], []]
    last, count = -1, 0
    for frame in read_frames(folder / "hands.jsonl"):
        count += 1
        sample = frame.primary
        t = sample.timestamp
        k = int(t >= meta.get("change", math.inf))
        if k != last:
            box = meta["boxes"][k]
            models = [_HandGestures(GestureConfig(movement_rect=box, edge_assist=True,
                                                  screen_aspect=w / h,
                                                  adaptive_pointer=active), DEFAULT_PROFILES)
                      for active in (False, True)]
            last = k
        results = [model.process(frame)[0] for model in models]
        for j, result in enumerate(results):
            for event in result.events:
                if event.name not in ("move", "drag"):
                    events[j][event.name] += 1
                if event.name not in ("click", "double_click") or t < meta["start"]:
                    continue
                index = int((event.timestamp - meta["start"]) // meta["seconds"])
                name, x, y = meta["steps"][index % len(meta["steps"])]
                if x is not None:
                    error = math.hypot((event.data["x"] - x) * width,
                                       (event.data["y"] - y) * height)
                    clicks[j].append(f"{name} {error:.2f}px")
        if sample.landmarks and all(r.gesture == "move" and r.cursor for r in results):
            x0, y0, x1, y1 = box
            tip = sample.landmarks[8]
            raw = ((tip.x - x0) / (x1 - x0), (tip.y - y0) / (y1 - y0))
            rows.append((t, raw, *((r.cursor[0] * width, r.cursor[1] * height) for r in results)))
    print(folder.name, count, "frames", width + 1, "x", height + 1)
    for j, name in enumerate(("classic", "adaptive")):
        print(name, dict(events[j]), *clicks[j])
    return list(slow_windows(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sessions = sorted(args.folder.rglob("session.json"))
    if not sessions:
        parser.error("No reach_probe sessions found")
    data = []
    for path in sessions:
        data.extend(replay(path.parent))
    print(len(data), "slow windows. Classic then adaptive: spread, step, change (px)")
    if data:
        for stat in (fmean, median):
            print(stat.__name__, *(round(stat(a), 4) for a in zip(*data)))


if __name__ == "__main__":
    main()
