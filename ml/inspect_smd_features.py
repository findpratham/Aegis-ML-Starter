
"""
AEGIS — Targeted SMD Feature Investigation

Inspect feature scaling and extreme values for
Metrics 28 and 29, without changing the model.

Run:
    python -m ml.inspect_smd_features
"""

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "smd_machine-1-1.npz"

CHECKPOINT_PATH = (
    ROOT / "artifacts" / "smd_autoencoder.pt"
)

FEATURES = [28, 29]


def describe(name, windows, index, mean, std):
    """Summarize raw and normalized metric values."""

    raw = windows[:, :, index]
    z = (raw - mean) / std
    absolute_z = np.abs(z)

    print(f"\n{name}")
    print("-" * 48)
    print(f"Windows:             {len(windows)}")
    print(f"Raw minimum:         {raw.min():.6f}")
    print(f"Raw maximum:         {raw.max():.6f}")
    print(f"Raw standard dev.:   {raw.std():.8f}")
    print(f"Unique raw values:   {len(np.unique(raw))}")
    print(f"Median |z|:          {np.median(absolute_z):.4f}")
    print(f"99th percentile |z|: {np.percentile(absolute_z, 99):.4f}")
    print(f"Maximum |z|:         {absolute_z.max():.4f}")
    print(f"Values with |z| > 5: {(absolute_z > 5).mean():.2%}")

    affected_windows = np.any(
        absolute_z > 5,
        axis=1,
    ).sum()

    print(
        "Windows with |z| > 5: "
        f"{affected_windows}/{len(windows)}"
    )


def main():
    with np.load(DATA_PATH, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).ravel()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    means = checkpoint["mean"].numpy().ravel()
    stds = checkpoint["std"].numpy().ravel()

    validation_count = max(
        1,
        int(len(x_train) * 0.20),
    )

    train = x_train[:-validation_count]
    validation = x_train[-validation_count:]

    normal_test = x_test[y_test == 0]
    anomaly_test = x_test[y_test == 1]

    print("\nAEGIS — FEATURE SCALING DIAGNOSTICS")
    print("=" * 60)

    for index in FEATURES:
        print(f"\n{'=' * 60}")
        print(f"FEATURE {index:02d}")
        print(f"{'=' * 60}")

        mean = float(means[index])
        std = float(stds[index])

        print(f"Training mean:       {mean:.8f}")
        print(f"Saved training std:  {std:.8f}")

        describe(
            "TRAINING NORMAL",
            train, index, mean, std,
        )

        describe(
            "VALIDATION NORMAL",
            validation, index, mean, std,
        )

        describe(
            "TEST NORMAL",
            normal_test, index, mean, std,
        )

        describe(
            "TEST ANOMALIES",
            anomaly_test, index, mean, std,
        )

    print("\n" + "=" * 60)
    print("INVESTIGATION COMPLETE")
    print("=" * 60)
    print("No checkpoints or results were changed.")
    print("Test labels are used for diagnosis only.")


if __name__ == "__main__":
    main()
