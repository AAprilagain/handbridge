"""Generate repeatable synthetic landmarks for screenshots, replay and benchmarks."""

from math import cos, sin
from pathlib import Path

from handbridge.models import HandSample, Landmark
from handbridge.recognition import GestureRecognizer
from handbridge.recording import LandmarkRecorder


def synthetic_hand(timestamp, posture="pointer", *, x=.5, y=.7, pinch=None):
    points = [(0., 0., 0.)] * 21
    points[1:5] = [(-.45, -.4, 0), (-.65, -.55, 0), (-.85, -.5, 0), (-.68, -.4, 0)]
    extensions = {
        "pointer": (1, 0, 0, 0), "open": (1, 1, 1, 1),
        "fist": (0, 0, 0, 0), "thumbs_up": (0, 0, 0, 0),
        "two_finger_scroll": (1, 1, 0, 0),
    }[posture]
    for finger, (mx, my) in enumerate(((-.4, -.9), (0, -1), (.35, -.9), (.65, -.75))):
        start = 5 + finger * 4
        points[start] = (mx, my, 0)
        points[start + 1:start + 4] = (
            [(mx, my - .45, 0), (mx, my - .75, 0), (mx, my - 1.05, 0)]
            if extensions[finger] else
            [(mx, my - .25, 0), (mx + .04, my - .05, 0), (mx + .02, my + .15, 0)]
        )
    if posture == "thumbs_up":
        points[2:5] = [(-.65, -.6, 0), (-.65, -1.1, 0), (-.65, -1.6, 0)]
    if pinch is not None:
        tip = points[8]
        points[4] = (tip[0] + pinch, tip[1], 0)
    return HandSample(timestamp, tuple(Landmark(x + px * .16, y + py * .16, pz * .16)
                                       for px, py, pz in points), "Right")


def demo_sample(t):
    if t < 2:
        return synthetic_hand(t, x=.42 + .12 * sin(t * 2), y=.72 + .05 * cos(t * 2))
    if t < 3:
        return synthetic_hand(t, x=.394, y=.6008, pinch=.1 if t < 2.2 else .6)
    if t < 5.2:
        return synthetic_hand(t, pinch=.1 if t < 4.9 else .6,
                              x=.394 + min(.30, max(0, t - 3.8) * .30), y=.788)
    if t < 7.2:
        return synthetic_hand(t, "two_finger_scroll", y=.76 - .13 * sin((t - 5.2) * 3))
    if t < 8.6:
        return synthetic_hand(t, "open", x=.35 + min(.32, max(0, t - 7.5) * .85))
    if t < 9.3:
        return synthetic_hand(t, "fist")
    if t < 10.2:
        return synthetic_hand(t, "open")
    return synthetic_hand(t, x=.42 + .12 * sin(t * 2), y=.7)


def main():
    path = Path(__file__).resolve().parents[1] / "handbridge" / "assets" / "demo.jsonl"
    # This is a generated example, not a user recording.
    path.unlink(missing_ok=True)
    recorder = LandmarkRecorder(path)
    recognizer = GestureRecognizer()
    for number in range(360):
        sample = demo_sample(number / 30)
        recorder.write(sample, recognizer.process(sample))
    recorder.close()
    print(path)


if __name__ == "__main__":
    main()
