"""Reproducible synthetic telemetry for a teaching/research prototype.

These traces are NOT real infrastructure data. Evaluation on the same generator
cannot establish real-world performance or production readiness.
"""
from __future__ import annotations

import numpy as np

FEATURES = (
    "cpu_pct", "memory_pct", "requests_per_sec", "latency_ms",
    "db_connections", "error_rate_pct",
)
SCENARIOS = (
    "normal", "database_exhaustion", "traffic_spike",
    "api_latency", "resource_saturation",
)
WINDOW_SIZE = 32


def generate_window(scenario: str, seed: int | None = None, *, profile: str = "standard") -> np.ndarray:
    """Return (32, 6) telemetry; each call represents an independent run."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario!r}")
    if profile not in {"standard", "shifted"}:
        raise ValueError(f"Unknown simulation profile: {profile!r}")
    rng = np.random.default_rng(seed)
    n = WINDOW_SIZE
    t = np.arange(n)
    onset = int(rng.integers(7, 16) if profile == "standard" else rng.integers(10, 21))
    severity = float(rng.uniform(0.65, 1.35) if profile == "standard" else rng.uniform(0.35, 1.10))
    progress = np.clip((t - onset) / float(rng.integers(8, 16)), 0, 1)
    # A mix of per-run baseline variation and slow drift makes classification
    # less dependent on one fixed threshold.
    drift = rng.normal(0, .08) * np.linspace(-1, 1, n)
    scale = 1 + rng.normal(0, 0.1)
    cpu = rng.normal(28, 5, n) + 7 * drift
    memory = rng.normal(38, 3, n) + 5 * drift
    rps = rng.normal(95 * scale, 12, n)
    latency = rng.normal(110, 18, n)
    db = rng.normal(36, 5, n)
    errors = rng.normal(0.5, .35, n)
    if profile == "shifted":
        # A different, busier operating environment with weaker failure signals.
        # This *does not* replace independent public/real-world evaluation.
        cpu += rng.uniform(5, 20)
        memory += rng.uniform(5, 22)
        rps += rng.uniform(20, 110)
        latency += rng.uniform(20, 95)
        db += rng.uniform(8, 40)
        # Workload bursts can occur even without an incident.
        spike_center = int(rng.integers(6, 29))
        burst = np.exp(-0.5 * ((t - spike_center) / rng.uniform(2, 5)) ** 2)
        cpu += burst * rng.uniform(0, 23)
        rps += burst * rng.uniform(0, 85)
        latency += burst * rng.uniform(0, 65)

    if scenario == "database_exhaustion":
        db += progress * 125 * severity
        latency += progress * 260 * severity
        errors += progress * 8.5 * severity
        cpu += progress * 12 * severity
    elif scenario == "traffic_spike":
        spike = np.sin(np.clip(progress * np.pi / 2, 0, np.pi / 2))
        rps += spike * 250 * severity
        cpu += spike * 42 * severity
        latency += spike * 140 * severity
        errors += spike * 2.8 * severity
    elif scenario == "api_latency":
        latency += progress * 470 * severity
        errors += progress * 1.7 * severity
    elif scenario == "resource_saturation":
        cpu += progress * 68 * severity
        memory += progress * 61 * severity
        latency += progress * 190 * severity
        errors += progress * 5.0 * severity

    arr = np.stack([cpu, memory, rps, latency, db, errors], axis=1)
    arr[:, 0] = np.clip(arr[:, 0], 0, 100)
    arr[:, 1] = np.clip(arr[:, 1], 0, 100)
    arr[:, 2:5] = np.clip(arr[:, 2:5], 0, None)
    arr[:, 5] = np.clip(arr[:, 5], 0, 100)
    return arr.astype(np.float32)


def as_records(arr: np.ndarray) -> list[dict[str, float]]:
    return [dict(zip(FEATURES, map(lambda x: round(float(x), 3), row))) for row in arr]
