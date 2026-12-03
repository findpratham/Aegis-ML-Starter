import numpy as np
from backend.app.detection import predict_rules
from backend.app.simulator import WINDOW_SIZE, FEATURES


def test_rule_detection_on_unambiguous_windows():
    # Controlled obvious cases test the rules, not overall research accuracy.
    base = np.tile(np.array([30, 40, 100, 110, 35, 0.5], dtype=np.float32), (WINDOW_SIZE, 1))
    cases = [
        ("normal", {}),
        ("database_exhaustion", {"db_connections": 145, "latency_ms": 400}),
        ("traffic_spike", {"requests_per_sec": 400, "cpu_pct": 65}),
        ("api_latency", {"latency_ms": 530}),
        ("resource_saturation", {"cpu_pct": 95, "memory_pct": 90}),
    ]
    for expected, changes in cases:
        x = base.copy()
        for feature, value in changes.items():
            x[:, FEATURES.index(feature)] = value
        result = predict_rules(x)
        assert result["label"] == expected
        assert result["confidence"] is None  # Do not invent rule probabilities.
