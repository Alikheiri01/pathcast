"""Turn ETH/UCY text files into training windows."""

from pathlib import Path

import numpy as np

from pathcast.tracks import observed_window

OBSERVED = 8  # 3.2 s at 0.4 s per step
PREDICTED = 12  # 4.8 s
FRAME_STEP = 10  # frame numbers between two annotations in these files


def load_tracks(path: Path) -> dict[int, dict[int, tuple[float, float]]]:
    """Read `frame  person  x  y` rows (metres) into {person: {frame: (x, y)}}."""
    tracks: dict[int, dict[int, tuple[float, float]]] = {}
    for frame, person, x, y in np.loadtxt(path, ndmin=2):
        tracks.setdefault(int(person), {})[int(frame)] = (float(x), float(y))
    return tracks


def load_windows(folder: Path) -> np.ndarray:
    """Every gap-free 20-step window in a folder, shape (N, 20, 2)."""
    windows = []
    for path in sorted(folder.glob("*.txt")):
        for points in load_tracks(path).values():
            for end in sorted(points):
                # The same function builds the input when serving, so the two cannot drift apart.
                window = observed_window(points, end, FRAME_STEP, OBSERVED + PREDICTED)
                if window is not None:
                    windows.append(window)
    if not windows:
        raise FileNotFoundError(f"No trajectory windows found in {folder}")
    return np.stack(windows)
