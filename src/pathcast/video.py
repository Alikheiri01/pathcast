"""Read a video, track people in it and write an annotated copy."""

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from pathcast.tracks import Detection, TrackHistory

# Any function from a frame to detections. Tests pass a fake one.
Tracker = Callable[[np.ndarray], list[Detection]]

TRAIL_FRAMES = 50


def draw(frame: np.ndarray, number: int, people: list[Detection], history: TrackHistory) -> None:
    for person in people:
        top_left = (int(person.x1), int(person.y1))
        cv2.rectangle(frame, top_left, (int(person.x2), int(person.y2)), (0, 255, 0), 2)
        cv2.putText(
            frame, str(person.track_id), top_left, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
        trail = [
            (int(x), int(y))
            for f, (x, y) in history.points(person.track_id).items()
            if f > number - TRAIL_FRAMES
        ]
        if len(trail) > 1:
            cv2.polylines(frame, [np.array(trail)], False, (0, 200, 255), 2)


def process_video(source: Path, output: Path, tracker: Tracker) -> dict[str, float]:
    """Return the number of frames and the average frames per second."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    size = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Cannot write video: {output}")

    history = TrackHistory()
    frames = 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            people = tracker(frame)
            for person in people:
                history.add(frames, person)
            draw(frame, frames, people, history)
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - start
    return {"frames": frames, "fps": frames / elapsed if elapsed > 0 else 0.0}
