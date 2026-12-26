# PathCast

Real-time pedestrian motion forecasting as a monitored service. Work in progress.
See [PROJECT.md](PROJECT.md) for the plan.

## Setup

```bash
uv sync
```

## Detect and track

```bash
uv run pathcast data/input.mp4 -o outputs/tracked.mp4
```

## Tests

```bash
uv run pytest
```
