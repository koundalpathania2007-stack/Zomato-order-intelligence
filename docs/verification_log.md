# System Verification Log

## 1. FastAPI Endpoint & Offline Parity Checks (`python -m tests.api_checks`)
- **Exit Status:** `0`
```text
GET /, /health, /info -> 200 OK
Invalid payload (items=0) -> 422 Unprocessable Entity OK
5/5 test rows matched offline pipelines within 1e-9 (max_eta_diff=7.11e-15, max_cancel_diff=0.00e+00)
POST /support/ask -> valid answer OK & prompt-injection refused OK
ALL API CHECKS PASSED!


Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|##########| 103/103 [00:00<00:00, 2217.34it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|##########| 105/105 [00:00<00:00, 1498.88it/s]
```

## 2. Container Packaging & Local Runtime Verification
- **Dockerfile:** Present at repository root (`Dockerfile`), built on `python:3.12-slim` with cached `requirements.txt` layer (CPU PyTorch index) and `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **Docker Execution Statement:** Docker Engine / Docker Desktop is not installed on this local Windows machine, so the `docker build` and `docker run` commands (`docker build -t zomato-order-intelligence .` and `docker run -p 8000:8000 zomato-order-intelligence`) could not be executed locally; as specified in the project dependency guidelines, the `Dockerfile` is committed for inspection and the identical FastAPI application was verified locally via Uvicorn / `TestClient` (`GET /health` -> `{'status': 'ok'}`).

## 3. MLOps Release Gates (`mlops/pipeline_gates.py`)

### 3a. Passing Run (`python -m mlops.pipeline_gates`)
- **Exit Status:** `0`
```text
[PASSED] data_quality_gate
  - PASS: Binary target valid; minority class share = 0.0654 (>= 0.0500).
  - PASS: 0 missing values after pipeline imputation.
  - PASS: Exact expected transformed feature count verified (37 columns).
  - PASS: No constant features in raw inputs or transformed matrix.
[PASSED] model_gate
  - PASS: ETA test RMSE = 5.3279 min (63.88% below baseline 14.7496 min, >= 30% target).
  - PASS: Cancel-risk predicted probabilities contain 0 NaN values.
  - PASS: Cancel-risk PR-AUC = 0.3390 (>= 2x positive rate 0.1313).
[PASSED] output_gate
  - PASS: Cancel-risk predicted labels strictly in {0, 1}.
  - PASS: All 2392 ETA predictions are strictly positive (min=24.22 min).
OVERALL RELEASE GATE STATUS: PASSED
```

### 3b. Deliberate Failing Run (`python -m mlops.pipeline_gates --simulate-constant-feature`)
- **Exit Status:** `1` (non-zero exit status confirmed)
```text
[FAILED] data_quality_gate
  - PASS: Binary target valid; minority class share = 0.0654 (>= 0.0500).
  - PASS: 0 missing values after pipeline imputation.
  - PASS: Exact expected transformed feature count verified (37 columns).
  - FAIL: Constant feature detected (raw=['distance_km'], transformed_zero_var=5).
[PASSED] model_gate
  - PASS: ETA test RMSE = 5.3279 min (63.88% below baseline 14.7496 min, >= 30% target).
  - PASS: Cancel-risk predicted probabilities contain 0 NaN values.
  - PASS: Cancel-risk PR-AUC = 0.3390 (>= 2x positive rate 0.1313).
[PASSED] output_gate
  - PASS: Cancel-risk predicted labels strictly in {0, 1}.
  - PASS: All 2392 ETA predictions are strictly positive (min=24.22 min).
OVERALL RELEASE GATE STATUS: FAILED
```

## 4. API Latency Benchmark (200 Requests) & Structured Logs (`logs/predictions.jsonl`)
- **Simulated Workload:** `200` requests (`100` `POST /predict/eta` + `100` `POST /predict/cancel-risk`) via `TestClient(app)`
- **Latency Percentiles:** **P50 = `68.55` ms** | **P95 = `140.80` ms** | **P99 = `156.68` ms** (Mean = `78.23` ms)
- **Why P99 Matters More Than Average:** Average latency masks rare worst-case stalls (such as garbage collection or cold cache spikes) that cause checkout timeouts during peak traffic, whereas P99 measures the tail experience of the slowest 1 percent of requests.

### 20 Verbatim Sample Lines from `logs/predictions.jsonl`
```jsonl
{"timestamp": "2026-12-11T15:16:37.630456+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 54.2419, "confidence": 1.0, "latency_ms": 78.268}
{"timestamp": "2026-12-11T15:16:37.649959+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.972429, "latency_ms": 15.623}
{"timestamp": "2026-12-11T15:16:37.725091+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 48.3349, "confidence": 1.0, "latency_ms": 64.398}
{"timestamp": "2026-12-11T15:16:37.753834+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.765829, "latency_ms": 23.999}
{"timestamp": "2026-12-11T15:16:37.842152+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 42.8847, "confidence": 1.0, "latency_ms": 77.711}
{"timestamp": "2026-12-11T15:16:37.875078+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.967423, "latency_ms": 28.385}
{"timestamp": "2026-12-11T15:16:37.940850+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 60.8991, "confidence": 1.0, "latency_ms": 56.963}
{"timestamp": "2026-12-11T15:16:37.967113+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.828303, "latency_ms": 20.177}
{"timestamp": "2026-12-11T15:16:38.083850+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 74.1086, "confidence": 1.0, "latency_ms": 112.356}
{"timestamp": "2026-12-11T15:16:38.131547+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.919737, "latency_ms": 37.454}
{"timestamp": "2026-12-11T15:16:38.217941+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 43.7084, "confidence": 1.0, "latency_ms": 74.289}
{"timestamp": "2026-12-11T15:16:38.246043+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.984958, "latency_ms": 24.502}
{"timestamp": "2026-12-11T15:16:38.339395+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 41.5041, "confidence": 1.0, "latency_ms": 87.994}
{"timestamp": "2026-12-11T15:16:38.391575+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.965378, "latency_ms": 39.896}
{"timestamp": "2026-12-11T15:16:38.477672+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 39.7489, "confidence": 1.0, "latency_ms": 75.85}
{"timestamp": "2026-12-11T15:16:38.526285+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.989249, "latency_ms": 41.657}
{"timestamp": "2026-12-11T15:16:38.624712+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 54.5564, "confidence": 1.0, "latency_ms": 92.485}
{"timestamp": "2026-12-11T15:16:38.672643+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.986441, "latency_ms": 34.149}
{"timestamp": "2026-12-11T15:16:38.776518+00:00", "model_version": "eta-v1.0.0", "endpoint": "/predict/eta", "prediction": 43.0962, "confidence": 1.0, "latency_ms": 96.418}
{"timestamp": "2026-12-11T15:16:38.804643+00:00", "model_version": "cancel-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.957359, "latency_ms": 21.843}
```

## 5. Drift Detection Run (`python -m mlops.drift`)
- **Exit Status:** `0`
```text
=== Drift Report: Unshifted Test Set ===
  items            [model feature      ] | bins=6 | KS=0.0080 (p=0.9996)      | PSI=0.0007 | no drift
  order_value_inr  [model feature      ] | bins=10 | KS=0.0133 (p=0.8861)      | PSI=0.0017 | no drift
  distance_km      [model feature      ] | bins=10 | KS=0.0142 (p=0.8471)      | PSI=0.0031 | no drift
  prep_time_min    [not a model feature] | bins=10 | KS=0.0144 (p=0.8324)      | PSI=0.0030 | no drift
  rider_load       [not a model feature] | bins=5 | KS=0.0048 (p=1)           | PSI=0.0009 | no drift
  promo_used       [model feature      ] | bins=1 | KS=0.0080 (p=0.9996)      | PSI=0.0000 | no drift
  weather          [model feature      ] | bins=4 | KS=N/A (categorical)      | PSI=0.0007 | no drift
=== Drift Report: Shifted Test Set ===
  items            [model feature      ] | bins=6 | KS=0.0080 (p=0.9996)      | PSI=0.0007 | no drift
  order_value_inr  [model feature      ] | bins=10 | KS=0.0133 (p=0.8861)      | PSI=0.0017 | no drift
  distance_km      [model feature      ] | bins=10 | KS=0.6178 (p=3.409e-321)  | PSI=4.8945 | significant drift
  prep_time_min    [not a model feature] | bins=10 | KS=0.0144 (p=0.8324)      | PSI=0.0030 | no drift
  rider_load       [not a model feature] | bins=5 | KS=0.0048 (p=1)           | PSI=0.0009 | no drift
  promo_used       [model feature      ] | bins=1 | KS=0.0080 (p=0.9996)      | PSI=0.0000 | no drift
  weather          [model feature      ] | bins=4 | KS=N/A (categorical)      | PSI=0.2326 | significant drift
```
