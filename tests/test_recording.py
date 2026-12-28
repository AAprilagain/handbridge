import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from handbridge.models import GestureEvent, HandFrame, HandSample, Landmark, RecognitionResult
from handbridge.recording import LandmarkRecorder, read_frames, read_recording

HEADER = {"type": "handbridge-recording", "version": 1}


def write_rows(path, rows, header=HEADER):
    path.write_text("\n".join(json.dumps(row) for row in [header, *rows]) + "\n", encoding="utf-8")


def row(timestamp=0, landmarks=None, **overrides):
    return {"sample": {"timestamp": timestamp, "landmarks": [] if landmarks is None else landmarks,
                       "handedness": "Unknown", **overrides}, "events": []}


def test_round_trip_preserves_keypoints_timestamps_and_tracking_loss(tmp_path):
    path = tmp_path / "recordings" / "gesture.jsonl"
    samples = [HandSample(10, tuple(Landmark(i / 100, i / 90, -i / 200) for i in range(21)), "Left"),
               HandSample(10.04, ()), HandSample(10.1, (Landmark(.2, .3),) * 21, "Right")]
    recorder = LandmarkRecorder(path)
    for sample in samples:
        recorder.write(sample, RecognitionResult([GestureEvent("click", sample.timestamp, {"x": .5})]))
    recorder.close()
    assert list(read_recording(path)) == samples
    document = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert document[0] == HEADER
    assert set(document[1]) == {"sample", "events"}
    assert document[1]["events"][0]["name"] == "click"
    assert "image" not in document[1] and "frame" not in document[1]


def test_recordings_never_overwrite_an_existing_file(tmp_path):
    path = tmp_path / "existing.jsonl"
    path.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        LandmarkRecorder(path)
    assert path.read_text(encoding="utf-8") == "keep me"


def test_round_trip_preserves_both_hands_and_control_selection(tmp_path):
    path = tmp_path / "two.jsonl"
    left = HandSample(.5, (Landmark(.8, .5),) * 21, "Left")
    right = HandSample(.5, (Landmark(.2, .3),) * 21, "Right")
    recorder = LandmarkRecorder(path)
    recorder.write(right, RecognitionResult([]), (left,))
    recorder.close()
    assert list(read_frames(path)) == [HandFrame(right, (left,))]
    assert list(read_recording(path)) == [right]


@pytest.mark.parametrize("count, timestamp", [(1, 1), (2, 0)])
def test_secondary_samples_cannot_mix_times_or_exceed_two_hands(tmp_path, count, timestamp):
    path = tmp_path / "bad-pair.jsonl"
    points = [{"x": .5, "y": .6}] * 21
    document = row(0, points)
    document["other_hands"] = [row(timestamp, points)["sample"]] * count
    write_rows(path, [document])
    with pytest.raises(ValueError, match="第 2 行"):
        list(read_frames(path))


def test_nan_cannot_be_written_as_nonstandard_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    recorder = LandmarkRecorder(path)
    try:
        with pytest.raises(ValueError):
            recorder.write(HandSample(float("nan"), ()), RecognitionResult([]))
    finally:
        recorder.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("header", [{}, [], {"type": "other", "version": 1},
                                   {"type": "handbridge-recording", "version": 2}])
def test_unsupported_headers_are_rejected(tmp_path, header):
    path = tmp_path / "bad.jsonl"
    write_rows(path, [row()], header)
    with pytest.raises(ValueError):
        list(read_recording(path))


@pytest.mark.parametrize("rows", [
    [row(float("nan"))], [row(float("inf"))], [row(1), row(1)], [row(2), row(1)],
    [row(landmarks=[{"x": 0, "y": 0}])], [row(landmarks="bad")],
    [row(landmarks=[{"x": float("nan"), "y": 0}] * 21)],
    [row(landmarks=[{"x": 11, "y": 0}] * 21)],
    [row(landmarks=[{"x": 0}] * 21)], [row(landmarks=[None] * 21)],
    [row(handedness="Both")], [{"not_sample": {}}], [row(timestamp=None)],
])
def test_corrupt_samples_report_the_line_number(tmp_path, rows):
    path = tmp_path / "bad.jsonl"
    write_rows(path, rows)
    with pytest.raises(ValueError, match="录制第 [23] 行无效"):
        list(read_recording(path))


def test_truncated_json_is_reported_as_invalid_sample(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(HEADER) + '\n{"sample":', encoding="utf-8")
    with pytest.raises(ValueError, match="第 2 行"):
        list(read_recording(path))


def test_extremely_long_rows_are_rejected_before_parsing(tmp_path):
    path = tmp_path / "long.jsonl"
    path.write_text(json.dumps(HEADER) + "\n" + " " * 65537 + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="行过长"):
        list(read_recording(path))


def test_oversized_recording_is_rejected_without_allocating_128_mb(tmp_path, monkeypatch):
    path = tmp_path / "large.jsonl"
    write_rows(path, [row()])
    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", lambda self: SimpleNamespace(st_size=128 * 1024 * 1024 + 1))
        with pytest.raises(ValueError, match="128 MB"):
            list(read_recording(path))


def test_saved_actions_are_not_trusted_or_replayed(tmp_path):
    path = tmp_path / "untrusted-events.jsonl"
    document = row()
    document["events"] = [{"name": "execute_arbitrary_code", "data": "untrusted"}]
    write_rows(path, [document])
    assert list(read_recording(path)) == [HandSample(0, ())]
