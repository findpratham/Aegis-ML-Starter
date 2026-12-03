"""Interpretable rules baseline. Not a learned model."""
from __future__ import annotations
import os
from importlib.util import find_spec
from functools import lru_cache
from pathlib import Path

import numpy as np
from .simulator import FEATURES, WINDOW_SIZE

ACTIONS = {
    "normal": ["Continue monitoring; no intervention suggested."],
    "database_exhaustion": ["Check connection pool usage and long-running queries.", "Review recent DB configuration changes."],
    "traffic_spike": ["Inspect incoming request rate and top endpoints.", "Review autoscaling limits and rate-limiting policies."],
    "api_latency": ["Inspect slow traces and upstream dependencies.", "Review downstream timeout and retry settings."],
    "resource_saturation": ["Check CPU and memory pressure by service.", "Review workloads and capacity limits."],
}


def predict_rules(window: np.ndarray) -> dict:
    """Heuristics based on the final 8 points; order matters for overlap."""
    recent = window[-8:].mean(axis=0)
    cpu, memory, rps, latency, db, errors = map(float, recent)
    if db > 85 and latency > 190:
        label, explanation = "database_exhaustion", ["db_connections", "latency_ms"]
    elif rps > 185 and cpu > 42:
        label, explanation = "traffic_spike", ["requests_per_sec", "cpu_pct"]
    elif cpu > 73 and memory > 66:
        label, explanation = "resource_saturation", ["cpu_pct", "memory_pct"]
    elif latency > 290:
        label, explanation = "api_latency", ["latency_ms", "error_rate_pct"]
    else:
        label, explanation = "normal", ["latency_ms", "error_rate_pct"]
    return {
        "label": label, "confidence": None, "detector": "rules-v1",
        "top_signals": explanation, "suggested_checks": ACTIONS[label],
    }


@lru_cache(maxsize=4)
def _load_model(path: str):
    import torch
    from ml.models import build_model
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_name"], len(ckpt["features"]), len(ckpt["classes"]), ckpt["window_size"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def predict(window: np.ndarray) -> dict:
    """Use a trained checkpoint if configured; otherwise use explicit baseline."""
    path = os.getenv("AEGIS_MODEL_PATH", "artifacts/1d_cnn.pt")
    if not Path(path).is_file():
        return predict_rules(window)
    try:
        import torch
        model, ckpt = _load_model(str(Path(path).resolve()))
        if list(ckpt["features"]) != list(FEATURES) or window.shape != (WINDOW_SIZE, len(FEATURES)):
            raise ValueError("Checkpoint feature schema does not match incoming telemetry")
        mean = np.array(ckpt["mean"], dtype=np.float32)
        std = np.array(ckpt["std"], dtype=np.float32)
        normalized = (window - mean) / std
        with torch.no_grad():
            logits = model(torch.tensor(normalized[None, ...], dtype=torch.float32))
            probabilities = torch.softmax(logits, dim=1)[0].numpy()
            index = int(np.argmax(probabilities))
            # Feature ablation: replace each normalized feature with training mean (0).
            # This is an indicative score sensitivity, NOT a causal explanation.
            impacts = {}
            for i, name in enumerate(FEATURES):
                altered = normalized.copy()
                altered[:, i] = 0
                p = torch.softmax(model(torch.tensor(altered[None, ...], dtype=torch.float32)), dim=1)[0, index].item()
                impacts[name] = round(float(probabilities[index] - p), 5)
        label = str(ckpt["classes"][index])
        return {
            "label": label, "confidence": round(float(probabilities[index]), 4),
            "detector": ckpt["model_name"],
            "top_signals": sorted(impacts, key=impacts.get, reverse=True)[:3],
            "suggested_checks": ACTIONS[label],
        }
    except (ImportError, ModuleNotFoundError):
        # The API can run as a small starter without the ML optional dependencies.
        return predict_rules(window)
    # Other errors are intentionally not swallowed: a corrupt/mismatched model
    # must be fixed, not silently replaced by the baseline.


def model_status() -> dict:
    path = Path(os.getenv("AEGIS_MODEL_PATH", "artifacts/1d_cnn.pt"))
    ready = path.is_file() and find_spec("torch") is not None
    return {"checkpoint_present": path.is_file(), "checkpoint_path": str(path), "default_detector": "ml" if ready else "rules-v1"}
