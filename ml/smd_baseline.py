
"""
AEGIS — Isolation Forest Baseline
CMPE 401: Cloud Infrastructure Anomaly Detection

Run from the project root:
    python -m ml.smd_baseline
"""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "smd_machine-1-1.npz"
OUTPUT_PATH = ROOT / "artifacts" / "smd_baseline_results.json"
AUTOENCODER_PATH = ROOT / "artifacts" / "smd_autoencoder_results.json"

SEED = 401
THRESHOLD_PERCENTILE = 99


def extract_features(windows):
    """Extract mean and standard deviation per server metric."""
    means = windows.mean(axis=1)
    stds = windows.std(axis=1)
    return np.concatenate([means, stds], axis=1).astype(np.float32)


def main():
    print("\n" + "=" * 52)
    print("AEGIS — ISOLATION FOREST BASELINE")
    print("=" * 52)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).ravel()

    # Chronological 80/20 training-validation split.
    # This matches our autoencoder's experiment.
    val_size = int(len(x_train) * 0.20)

    train_windows = x_train[:-val_size]
    val_windows = x_train[-val_size:]

    train_features = extract_features(train_windows)
    val_features = extract_features(val_windows)
    test_features = extract_features(x_test)

    print(f"\nTraining windows:   {len(train_windows)}")
    print(f"Validation windows: {len(val_windows)}")
    print(f"Test windows:       {len(x_test)}")
    print(f"Anomaly windows:    {int(y_test.sum())}")
    print(f"Original metrics:   {x_train.shape[2]}")
    print(f"Derived features:   {train_features.shape[1]}")

    # Train on normal training data only.
    model = IsolationForest(
        n_estimators=200,
        max_samples=min(256, len(train_features)),
        random_state=SEED,
        n_jobs=-1,
    )

    print("\nTraining Isolation Forest...")
    model.fit(train_features)

    # Higher anomaly scores indicate more unusual windows.
    val_scores = -model.score_samples(val_features)

    # Set threshold from validation data only.
    # The held-out test labels are not used here.
    threshold = float(
        np.percentile(val_scores, THRESHOLD_PERCENTILE)
    )

    test_scores = -model.score_samples(test_features)

    predictions = (test_scores > threshold).astype(np.int64)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "normal_false_alarm_rate": float(
            fp / (tn + fp)
        ) if tn + fp else 0.0,
        "confusion_matrix": matrix.tolist(),
        "class_order": ["normal", "anomaly"],
    }

    results = {
        "dataset": "Server Machine Dataset (SMD)",
        "machine": "machine-1-1",
        "task": "binary_window_anomaly_detection",
        "architecture": "isolation_forest",
        "window_size": int(x_train.shape[1]),
        "feature_count": int(x_train.shape[2]),
        "derived_feature_count": int(train_features.shape[1]),
        "training_windows": len(train_windows),
        "validation_windows": len(val_windows),
        "test_windows": len(x_test),
        "anomalous_test_windows": int(y_test.sum()),
        "threshold_method": "normal_validation_score_percentile",
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": threshold,
        "metrics": metrics,
        "limitations": (
            "Offline window-level evaluation on one SMD machine. "
            "Isolation Forest uses window mean and standard deviation, "
            "whereas the autoencoder uses full telemetry windows."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nISOLATION FOREST RESULTS")
    print("-" * 52)

    for name in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "normal_false_alarm_rate",
    ]:
        print(f"{name:<25} {metrics[name] * 100:>7.2f}%")

    print("\nCONFUSION MATRIX")
    print(f"True negatives:  {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"True positives:  {tp}")

    if AUTOENCODER_PATH.exists():
        autoencoder = json.loads(
            AUTOENCODER_PATH.read_text(encoding="utf-8")
        )
        previous = autoencoder["metrics"]

        print("\nMODEL COMPARISON")
        print("-" * 64)
        print(
            f"{'Metric':<25}"
            f"{'Autoencoder':>16}"
            f"{'Isolation Forest':>20}"
        )

        for name in [
            "precision",
            "recall",
            "f1",
            "normal_false_alarm_rate",
        ]:
            print(
                f"{name:<25}"
                f"{previous[name] * 100:>15.2f}%"
                f"{metrics[name] * 100:>19.2f}%"
            )

    print(f"\nSaved results to: {OUTPUT_PATH}")
    print("Experiment complete.")


if __name__ == "__main__":
    main()

