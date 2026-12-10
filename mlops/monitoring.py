from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class ServiceMonitor:
    """Tracks prediction counters, rolling cancel-risk flag gauge, latency percentiles, and JSONL logs."""

    def __init__(self, log_path: Path = LOG_PATH) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record_error(self) -> None:
        self.total_errors += 1

    def record_prediction(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> dict[str, Any]:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if cancel_flag is not None:
            self.recent_cancel_flags.append(int(cancel_flag))

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def cancel_flag_gauge(self) -> float:
        if not self.recent_cancel_flags:
            return 0.0
        return float(sum(self.recent_cancel_flags) / len(self.recent_cancel_flags))

    def latency_percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        arr = np.asarray(self.latencies_ms, dtype=float)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_rate_last_100": round(self.cancel_flag_gauge(), 4),
            **self.latency_percentiles(),
        }