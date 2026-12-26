"""Command line entry point."""

import argparse
from pathlib import Path

from pathcast.detector import YoloTracker
from pathcast.video import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and track people in a video.")
    parser.add_argument("source", type=Path, help="input video")
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/tracked.mp4"))
    parser.add_argument("--weights", default="yolo11n.pt", help="YOLO weights file")
    args = parser.parse_args()

    stats = process_video(args.source, args.output, YoloTracker(args.weights))
    print(f"{stats['frames']} frames at {stats['fps']:.1f} FPS -> {args.output}")


if __name__ == "__main__":
    main()
