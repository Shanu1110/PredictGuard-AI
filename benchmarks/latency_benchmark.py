
import csv
import json
import os
import statistics
import time
from pathlib import Path

import httpx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "performance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = os.getenv(
    "BENCHMARK_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

PAYLOAD = {
    "machine_id": "BENCH-001",
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1350,
    "torque": 52,
    "tool_wear": 210,
}

WARMUP = 10
MEASURED_REQUESTS = 100

latencies_ms = []
failures = 0

with httpx.Client(
    base_url=API_URL,
    timeout=20.0,
) as client:

    health = client.get("/ready")
    health.raise_for_status()

    print("Running warmup requests...")

    for _ in range(WARMUP):
        response = client.post(
            "/predict",
            json=PAYLOAD,
        )
        response.raise_for_status()

    print("Measuring sequential requests...")

    total_start = time.perf_counter()

    for i in range(MEASURED_REQUESTS):
        start = time.perf_counter()

        try:
            response = client.post(
                "/predict",
                json=PAYLOAD,
            )
            response.raise_for_status()

        except httpx.HTTPError:
            failures += 1

        finally:
            duration_ms = (
                time.perf_counter() - start
            ) * 1000

            latencies_ms.append(duration_ms)

    total_seconds = (
        time.perf_counter() - total_start
    )


metrics = {
    "target_url": API_URL,
    "warmup_requests": WARMUP,
    "measured_requests": MEASURED_REQUESTS,
    "successful_requests": (
        MEASURED_REQUESTS - failures
    ),
    "failed_requests": failures,
    "error_rate": failures / MEASURED_REQUESTS,
    "p50_ms": float(np.percentile(
        latencies_ms, 50
    )),
    "p95_ms": float(np.percentile(
        latencies_ms, 95
    )),
    "p99_ms": float(np.percentile(
        latencies_ms, 99
    )),
    "mean_ms": statistics.mean(latencies_ms),
    "max_ms": max(latencies_ms),
    "requests_per_second": (
        MEASURED_REQUESTS / total_seconds
    ),
}

print("\nSEQUENTIAL LATENCY BENCHMARK")
print(json.dumps(metrics, indent=2))

with (
    OUTPUT_DIR / "sequential_latency.json"
).open("w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

with (
    OUTPUT_DIR / "sequential_latency.csv"
).open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.writer(f)
    writer.writerow(["request", "latency_ms"])

    for index, latency in enumerate(
        latencies_ms, start=1
    ):
        writer.writerow([index, latency])
