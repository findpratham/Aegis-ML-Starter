
"""Test an existing checkpoint on an altered synthetic workload profile.

This checks sensitivity to simulated distribution shift, NOT real-world safety.

Usage:
    python -m ml.stress_test --model artifacts/1d_cnn.pt
    python -m ml.stress_test --model artifacts/mlp.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backend.app.simulator import FEATURES, SCENARIOS, generate_window
from backend.app.detection import predict_rules

from .metrics import score
from .models import build_model


def stress_test(model_path: Path, per_class: int, seed: int, out: Path):
    # Load the trained model checkpoint
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    # Verify that the checkpoint matches the simulator
    if (
        checkpoint["features"] != list(FEATURES)
        or checkpoint["classes"] != list(SCENARIOS)
    ):
        raise ValueError(
            "Model features/classes differ from simulator"
        )

    # Reconstruct the neural network
    net = build_model(
        checkpoint["model_name"],
        len(FEATURES),
        len(SCENARIOS),
        checkpoint["window_size"]
    )

    net.load_state_dict(checkpoint["model_state"])
    net.eval()

    # Generate shifted synthetic test data
    rng = np.random.default_rng(seed)

    rows = []
    truth = []

    for i, scenario in enumerate(SCENARIOS):
        for _ in range(per_class):
            rows.append(
                generate_window(
                    scenario,
                    seed=int(rng.integers(0, 2**32 - 1)),
                    profile="shifted"
                )
            )

            truth.append(i)

    x = np.stack(rows)

    # Load training normalization parameters
    mean = np.array(checkpoint["mean"], dtype=np.float32)
    std = np.array(checkpoint["std"], dtype=np.float32)

    # Normalize and run neural network inference
    normalized_x = ((x - mean) / std).astype(np.float32)

    with torch.no_grad():
        predictions = net(
            torch.from_numpy(normalized_x)
        )

        pred = predictions.argmax(dim=1).numpy()

    # Run traditional rule-based detection
    baseline = np.array([
        SCENARIOS.index(predict_rules(window)["label"])
        for window in x
    ])

    # Calculate evaluation metrics
    metrics = {
        "profile": "shifted_synthetic",
        "runs_per_class": per_class,
        "seed": seed,
        "model": checkpoint["model_name"],
        "model_metrics": score(
            truth,
            pred,
            SCENARIOS
        ),
        "rule_baseline_metrics": score(
            truth,
            baseline,
            SCENARIOS
        ),
        "warning": (
            "Both training and stress-test samples are synthetic. "
            "Do not treat as real operational incident accuracy."
        )
    }

    # Create the output directory if needed
    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save results as JSON
    out.write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    # Print results
    print(
        f'Shifted workload macro-F1: '
        f'model={metrics["model_metrics"]["macro_f1"]} | '
        f'rules={metrics["rule_baseline_metrics"]["macro_f1"]}'
    )

    print(f"Saved: {out}")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/1d_cnn.pt")
    )

    parser.add_argument(
        "--per-class",
        type=int,
        default=50
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=999
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    # Generate a unique results filename for each model
    output = (
        args.out
        or Path("artifacts")
        / f"{args.model.stem}_shifted_results.json"
    )

    # Execute stress test
    stress_test(
        args.model,
        args.per_class,
        args.seed,
        output
    )


if __name__ == "__main__":
    main()
