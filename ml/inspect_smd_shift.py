
"""
AEGIS — SMD Feature Drift Investigation

Investigates:
1. Changes in normalized telemetry distributions.
2. Which metrics contribute most to false alarms.
3. Whether extreme feature values may explain
   high reconstruction errors.

Run:
    python -m ml.inspect_smd_shift

Does not retrain models or change saved results.
"""

from pathlib import Path

import numpy as np
import torch

from ml.train_smd_autoencoder import Autoencoder


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "smd_machine-1-1.npz"
MODEL_PATH = ROOT / "artifacts" / "smd_autoencoder.pt"


def describe_group(name, values):
    """Summarize the magnitude of normalized values."""

    absolute = np.abs(values)

    median = float(np.median(absolute))
    p99 = float(np.percentile(absolute, 99))
    above_five = float(np.mean(absolute > 5) * 100)

    print(
        f"{name:<20}"
        f"{median:>12.3f}"
        f"{p99:>12.3f}"
        f"{above_five:>13.2f}%"
    )


def main():
    print("\nAEGIS — FEATURE DRIFT INVESTIGATION")
    print("=" * 72)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).ravel()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    mean = checkpoint["mean"].numpy().reshape(1, 1, -1)
    std = checkpoint["std"].numpy().reshape(1, 1, -1)
    threshold = float(checkpoint["threshold"])

    validation_count = max(
        1,
        int(len(x_train) * 0.20),
    )

    train_raw = x_train[:-validation_count]
    val_raw = x_train[-validation_count:]

    def normalize(values):
        return ((values - mean) / std).astype(np.float32)

    train_z = normalize(train_raw)
    val_z = normalize(val_raw)
    test_z = normalize(x_test)

    normal_mask = y_test == 0
    anomaly_mask = y_test == 1

    # ------------------------------------------
    # 1. Compare normalized feature distributions
    # ------------------------------------------

    print("\nNORMALIZED INPUT MAGNITUDES")
    print("-" * 72)

    print(
        f"{'Group':<20}"
        f"{'Median |z|':>12}"
        f"{'P99 |z|':>12}"
        f"{'Values > 5':>14}"
    )

    describe_group("Train normal", train_z)
    describe_group("Validation normal", val_z)
    describe_group("Test normal", test_z[normal_mask])
    describe_group("Test anomalies", test_z[anomaly_mask])

    # ------------------------------------------
    # 2. Load trained autoencoder
    # ------------------------------------------

    model = Autoencoder(
        int(checkpoint["input_size"])
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    # ------------------------------------------
    # 3. Compute reconstruction error per metric
    # ------------------------------------------

    feature_count = x_test.shape[2]
    window_size = x_test.shape[1]

    flattened = test_z.reshape(len(test_z), -1)

    inputs = torch.from_numpy(flattened)

    with torch.inference_mode():
        reconstructed = model(inputs)

    reconstructed = reconstructed.numpy().reshape(
        len(test_z),
        window_size,
        feature_count,
    )

    squared_errors = (
        reconstructed - test_z
    ) ** 2

    # Shape: test windows x server metrics
    feature_errors = squared_errors.mean(axis=1)

    # One reconstruction error per window
    window_errors = feature_errors.mean(axis=1)

    # ------------------------------------------
    # 4. Identify false positives
    # ------------------------------------------

    false_positive_mask = (
        normal_mask & (window_errors > threshold)
    )

    true_negative_mask = (
        normal_mask & (window_errors <= threshold)
    )

    fp_count = int(false_positive_mask.sum())
    tn_count = int(true_negative_mask.sum())

    print("\nAUTOENCODER CLASSIFICATION")
    print("-" * 72)

    print(f"Saved threshold: {threshold:.6f}")
    print(f"False-positive normal windows: {fp_count}")
    print(f"Correctly cleared normal windows: {tn_count}")

    if fp_count == 0:
        print("\nNo false positives to investigate.")
        return

    # Average per-feature error in false positives
    contributions = feature_errors[
        false_positive_mask
    ].mean(axis=0)

    total_contribution = contributions.sum()

    percentages = (
        contributions / total_contribution * 100
        if total_contribution > 0
        else np.zeros_like(contributions)
    )

    # Rank metrics by reconstruction error
    ranking = np.argsort(contributions)[::-1]

    # ------------------------------------------
    # 5. Print metrics driving false alarms
    # ------------------------------------------

    print("\nTOP 10 METRICS CONTRIBUTING TO FALSE ALARMS")
    print("-" * 72)

    print(
        f"{'Metric':<12}"
        f"{'Error share':>13}"
        f"{'Train |z|':>13}"
        f"{'Val |z|':>12}"
        f"{'Test |z|':>12}"
    )

    for index in ranking[:10]:
        train_magnitude = np.median(
            np.abs(train_z[:, :, index])
        )

        val_magnitude = np.median(
            np.abs(val_z[:, :, index])
        )

        test_magnitude = np.median(
            np.abs(
                test_z[false_positive_mask, :, index]
            )
        )

        print(
            f"Metric {index:02d}   "
            f"{percentages[index]:>11.2f}%"
            f"{train_magnitude:>13.3f}"
            f"{val_magnitude:>12.3f}"
            f"{test_magnitude:>12.3f}"
        )

    top_five_share = float(
        percentages[ranking[:5]].sum()
    )

    print("\nSUMMARY")
    print("-" * 72)

    print(
        "Combined reconstruction-error share "
        f"of top five metrics: {top_five_share:.2f}%"
    )

    print(
        "\nMetric numbers are zero-based feature indices."
    )

    print(
        "Large differences in normalized values may "
        "indicate distribution shift or outliers."
    )

    print(
        "This analysis uses test labels for diagnosis, "
        "not for selecting a new threshold."
    )

    print(
        "\nNo existing checkpoints or results were changed."
    )


if __name__ == "__main__":
    main()
