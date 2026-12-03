
"""Diagnose SMD autoencoder reconstruction-error distributions.

Run from the Aegis project root:
    python -m ml.inspect_smd_autoencoder

Reads the saved checkpoint and dataset without retraining or overwriting results.
"""

from pathlib import Path

import numpy as np
import torch

from ml.train_smd_autoencoder import Autoencoder, reconstruction_errors


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "smd_machine-1-1.npz"
CHECKPOINT_PATH = ROOT / "artifacts" / "smd_autoencoder.pt"


def summarize(name: str, errors: np.ndarray) -> None:
    if len(errors) == 0:
        print(f"{name}: no windows")
        return

    p50, p90, p95, p99 = np.percentile(errors, [50, 90, 95, 99])
    print(
        f"{name:<20} {len(errors):>5} "
        f"{p50:>10.4f} {p90:>10.4f} "
        f"{p95:>10.4f} {p99:>10.4f}"
    )


def main() -> None:
    with np.load(DATA_PATH, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).reshape(-1)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = Autoencoder(int(checkpoint["input_size"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    mean = checkpoint["mean"].numpy().reshape(1, 1, -1)
    std = checkpoint["std"].numpy().reshape(1, 1, -1)
    threshold = float(checkpoint["threshold"])

    validation_count = max(1, int(len(x_train) * 0.20))
    train_raw = x_train[:-validation_count]
    val_raw = x_train[-validation_count:]

    def score(raw: np.ndarray) -> np.ndarray:
        normalized = ((raw - mean) / std).astype(np.float32)
        flattened = normalized.reshape(len(raw), -1)
        tensor = torch.from_numpy(flattened)
        return reconstruction_errors(model, tensor)

    train_errors = score(train_raw)
    val_errors = score(val_raw)
    test_errors = score(x_test)
    normal_errors = test_errors[y_test == 0]
    anomaly_errors = test_errors[y_test == 1]

    print("\nAEGIS — AUTOENCODER ERROR DIAGNOSTICS")
    print("=" * 67)
    print(f"Saved anomaly threshold: {threshold:.6f}")
    print("\nReconstruction error distribution (lower is more normal)")
    print(
        f"{'GROUP':<20} {'COUNT':>5} "
        f"{'MEDIAN':>10} {'P90':>10} {'P95':>10} {'P99':>10}"
    )
    print("-" * 67)

    summarize("Training normal", train_errors)
    summarize("Validation normal", val_errors)
    summarize("Test normal", normal_errors)
    summarize("Test anomalies", anomaly_errors)

    print("\nWindows exceeding the saved threshold")

    for name, errors in [
        ("Validation normal", val_errors),
        ("Test normal", normal_errors),
        ("Test anomalies", anomaly_errors),
    ]:
        flagged = int(np.count_nonzero(errors > threshold))
        print(
            f"{name:<20} {flagged:>4}/{len(errors):<4} "
            f"({flagged / len(errors):.1%})"
        )

    print("\nInterpretation:")
    print("If test-normal errors are much higher than validation-normal")
    print("errors, the saved threshold is poorly calibrated for the test period.")
    print("These numbers are diagnostic; do not select a threshold using test labels.")
    print("\nNo model checkpoints or experiment results were changed.")


if __name__ == "__main__":
    main()
