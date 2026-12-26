import cv2
import numpy as np
import pytest

from pathcast.tracks import Detection
from pathcast.video import process_video


def fake_tracker(frame):
    return [Detection(1, 10, 10, 20, 40)]


def test_every_frame_is_processed_and_written(tmp_path):
    source = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    output = tmp_path / "out.mp4"
    stats = process_video(source, output, fake_tracker)

    assert stats["frames"] == 5
    assert output.stat().st_size > 0


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_video(tmp_path / "nope.mp4", tmp_path / "out.mp4", fake_tracker)
