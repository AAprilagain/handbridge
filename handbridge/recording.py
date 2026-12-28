"""Versioned, local JSONL keypoint recordings. No image or desktop input is stored."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from .models import HandFrame, HandSample, Landmark


class LandmarkRecorder:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8")
        self._file.write(json.dumps({"type": "handbridge-recording", "version": 1}) + "\n")

    def write(self, sample, result, others=()):
        row = {"sample": asdict(sample), "events": [asdict(event) for event in result.events]}
        if others:
            row["other_hands"] = [asdict(hand) for hand in others]
        self._file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self):
        self._file.close()


def read_recording(path):
    """Compatibility iterator for consumers that only use the control hand."""
    for frame in read_frames(path):
        yield frame.primary


def _parse_sample(row):
    timestamp = float(row["timestamp"])
    if not math.isfinite(timestamp):
        raise ValueError("时间戳无效")
    raw = row["landmarks"]
    if not isinstance(raw, list) or len(raw) not in (0, 21):
        raise ValueError("需要 0 或 21 个关键点")
    points = tuple(Landmark(float(p["x"]), float(p["y"]), float(p.get("z", 0))) for p in raw)
    if any(not math.isfinite(v) or abs(v) > 10
           for point in points for v in (point.x, point.y, point.z)):
        raise ValueError("关键点坐标无效")
    side = row.get("handedness", "Unknown")
    if side not in ("Unknown", "Left", "Right"):
        raise ValueError("左右手标签无效")
    return HandSample(timestamp, points, side)


def read_frames(path):
    path = Path(path)
    if path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("回放文件超过 128 MB，请拆分录制。")
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline(65537))
        if header != {"type": "handbridge-recording", "version": 1}:
            raise ValueError("不是受支持的 HandBridge 关键点录制文件。")
        previous = -math.inf
        for number, line in enumerate(stream, 2):
            if len(line) > 65536:
                raise ValueError(f"第 {number} 行过长。")
            try:
                row = json.loads(line)
                primary = _parse_sample(row["sample"])
                if primary.timestamp <= previous:
                    raise ValueError("时间戳必须严格递增")
                raw = row.get("other_hands", [])
                if not isinstance(raw, list) or len(raw) + bool(primary.landmarks) > 2:
                    raise ValueError("每帧最多两只手")
                others = tuple(_parse_sample(item) for item in raw)
                if any(not h.landmarks or h.timestamp != primary.timestamp for h in others):
                    raise ValueError("同帧手部需要完整关键点及相同时间戳")
                previous = primary.timestamp
                yield HandFrame(primary, others)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"录制第 {number} 行无效：{exc}") from exc
