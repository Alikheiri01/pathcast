"""YOLO person detector with ByteTrack."""

import numpy as np

from pathcast.tracks import Detection

PERSON_CLASS = 0  # class index in the COCO dataset


class YoloTracker:
    def __init__(self, weights: str = "yolo11n.pt", confidence: float = 0.1) -> None:
        # Imported here so that tests do not need PyTorch.
        from ultralytics import YOLO

        self._model = YOLO(weights)  # load once, reuse for every frame
        # Keep this low: ByteTrack uses weak detections to keep tracks alive.
        self._confidence = confidence

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.track(
            frame,
            persist=True,  # keep track IDs between calls
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS],
            conf=self._confidence,
            verbose=False,
        )[0]
        if result.boxes.id is None:
            return []
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.tolist()
        return [Detection(i, *box) for i, box in zip(ids, boxes, strict=True)]
