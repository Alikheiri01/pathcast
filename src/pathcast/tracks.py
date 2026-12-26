"""Track data. Pure Python and NumPy, so it is fast to test."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One tracked person in one frame. The box is in pixels."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom centre of the box: where the person touches the ground."""
        return ((self.x1 + self.x2) / 2, self.y2)


class TrackHistory:
    """Foot points of every track, indexed by frame number."""

    def __init__(self) -> None:
        self._points: dict[int, dict[int, tuple[float, float]]] = {}

    def add(self, frame: int, detection: Detection) -> None:
        self._points.setdefault(detection.track_id, {})[frame] = detection.foot_point

    def points(self, track_id: int) -> dict[int, tuple[float, float]]:
        """Return {frame: (x, y)} for one track, or an empty dict."""
        return dict(self._points.get(track_id, {}))


def observed_window(
    points: dict[int, tuple[float, float]],
    current_frame: int,
    step: int,
    length: int = 8,
) -> np.ndarray | None:
    """Build the forecaster's input from one track's history.

    Take `length` positions, `step` frames apart, ending at `current_frame`.
    Return an array of shape (length, 2), oldest first. Return None if any of
    those frames is missing.

    Example: current_frame=20, step=10, length=3 uses frames 0, 10 and 20.
    """
    frames = [current_frame - step * i for i in reversed(range(length))]
    if any(frame not in points for frame in frames):
        return None
    return np.array([points[frame] for frame in frames], dtype=np.float32)
