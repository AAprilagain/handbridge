"""Dependency-free messages shared by capture, recognition and application layers."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class HandSample:
    timestamp: float
    landmarks: tuple[Landmark, ...]
    handedness: str = "Unknown"


@dataclass(frozen=True)
class HandFrame:
    """The control hand (empty if unavailable) and any preview-only hands."""

    primary: HandSample
    others: tuple[HandSample, ...] = ()

    @property
    def visible(self) -> tuple[HandSample, ...]:
        return (self.primary, *self.others) if self.primary.landmarks else self.others


@dataclass(frozen=True)
class GestureEvent:
    name: str
    timestamp: float
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RecognitionResult:
    events: list[GestureEvent]
    gesture: str = "none"
    progress: float = 0.0
    posture: str = "none"
    cursor: tuple[float, float] | None = None
    # Normalized thumb-to-index distance for this frame, reported only while a
    # hand posture was measurable. The UI plots it against the thresholds so
    # users can see "why it did not click" instead of guessing.
    pinch_ratio: float | None = None
    combo_hint: str = ""
    pinch_phase: str = ""
    # Several configured sequences may share their first steps.
    custom_progress: dict[str, float] | None = None
    # Includes preparation frames. Only a discrete event starts an animation.
    effect: str = ""
