# PathCast: real-time pedestrian motion forecasting as a monitored service

Working name. A video stream goes in; the service detects people, tracks them, predicts where each will walk in the next few seconds, and reports how accurate those predictions turned out to be.

```
video / RTSP -> detector (YOLO) -> tracker (ByteTrack) -> forecaster (Transformer)
                      |                                        |
                      +-------- FastAPI service (ONNX Runtime, Docker) 
                                          |
                      Prometheus -> Grafana  <- latency, FPS, drift, live ADE/FDE
```

## Why this project
- Most portfolio deployments serve one detector. This one serves a pipeline and builds on trajectory prediction research.
- Forecasting allows real online evaluation: a few seconds after a prediction, the actual path is known, so the service can score itself. (It scores against the tracker's output, so tracking errors such as ID switches affect the number. Say so in the README.)
- It needs no GPU, robot or paid cloud. Inference runs on CPU; any training runs on Kaggle.

## What "done" means
1. `docker compose up` starts the service, Prometheus and Grafana, and processes a sample video.
2. REST API: `GET /health`, `POST /forecast` (tracks in, futures out), `POST /videos` (video in, job id out), `GET /videos/{id}`, `GET /metrics`.
3. Detector and forecaster run in ONNX Runtime, with a test showing the outputs match PyTorch.
4. A benchmark table: PyTorch vs ONNX vs ONNX INT8, with latency (p50, p95), FPS and accuracy (mAP, ADE/FDE).
5. A Grafana dashboard with latency, throughput, errors, input drift and live ADE/FDE, plus one demonstrated failure (for example a darkened video) that the dashboard catches.
6. Tests and a GitHub Actions workflow that runs them and builds the image.
7. A free public demo (GitHub Pages): draw a walking path, and the forecaster predicts it in the browser.
8. A README with a GIF, the architecture, the benchmark table and known limits.

## Plan: 8 weeks, about 6 hours each

| Week | Build | Learn | Resource |
|---|---|---|---|
| 1 | Repo, package layout, locked environment, pytest, offline script: video -> detect -> track | Writing Python outside notebooks | [Made With ML](https://madewithml.com/), software engineering lessons; [pytest docs](https://docs.pytest.org/) |
| 2 | Train the forecaster on ETH/UCY, plug it in; first CPU timing | Pipeline design, ground plane vs pixel coordinates | OpenCV homography tutorial |
| 3 | Export both models to ONNX, parity tests, INT8 quantization, benchmark | ONNX graphs, profiling | [ONNX Runtime docs](https://onnxruntime.ai/docs/), [Ultralytics export](https://docs.ultralytics.com/modes/export/) |
| 4 | FastAPI service | REST, request validation, loading models once, concurrency | [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) |
| 5 | Dockerfile, Compose, CI | Images, layers, caching | [Docker get started](https://docs.docker.com/get-started/), [GitHub Actions docs](https://docs.github.com/actions) |
| 6 | Prometheus metrics and Grafana dashboard | Counters, gauges, histograms | [Prometheus docs](https://prometheus.io/docs/introduction/overview/) |
| 7 | Drift detection and live ADE/FDE, failure demo | Data drift, monitoring without labels | [Evidently](https://github.com/evidentlyai/evidently); *Designing Machine Learning Systems* (Chip Huyen), ch. 8 and 9 |
| 8 | Browser demo, README, GIF, cleanup | Presenting work | [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) |

About 48 hours in total. One month is not enough for all of it. If time runs short, cut in this order: browser demo, INT8, drift detection.

## Stretch goals (only after "done")
- RTSP input through GStreamer.
- Fine-tune the detector on Kaggle and track the runs in MLflow.
- TensorRT benchmark on a Kaggle GPU.

## Not covered
Jetson, Raspberry Pi and NPU deployment (no hardware), vector search, LLMs.

## Decide in week 1
- **Forecaster (decided):** train a new small Transformer on ETH/UCY.
- **Setup:** observe 8 steps (3.2 s), predict 12 (4.8 s). Train on the other scenes and hold out ETH, so the demo runs on a scene the model has not seen.
- **Coordinates:** ETH/UCY positions are in metres. Use the ETH homography to map detected feet from pixels to the ground.
- **Video and data licences:** do not commit the videos or data; add a download script and check the terms.
- **Repo licence:** Ultralytics YOLO is AGPL-3.0, so the simplest choice is to license the repo AGPL-3.0.
