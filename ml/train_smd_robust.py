
"""Aegis SMD robust-preprocessing autoencoder experiment.

Run from project root:
    python -m ml.train_smd_robust

This exploratory experiment does not overwrite the original autoencoder.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.train_smd_autoencoder import (
    Autoencoder,
    reconstruction_errors,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "smd_machine-1-1.npz"
OUT = ROOT / "artifacts"

SEED = 401
EPOCHS = 40
BATCH_SIZE = 64
PATIENCE = 8

STD_FLOOR = 0.01
Z_CLIP = 5.0
THRESHOLD_PERCENTILE = 99.0


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Load the same dataset used in previous experiments.
    with np.load(DATA, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).ravel()
        machine = str(data["machine"].item())

    if (
        x_train.ndim != 3
        or x_test.ndim != 3
        or x_train.shape[1:] != x_test.shape[1:]
        or len(y_test) != len(x_test)
        or not np.isin(y_test, [0, 1]).all()
        or not np.isfinite(x_train).all()
        or not np.isfinite(x_test).all()
    ):
        raise ValueError(
            "Unexpected SMD shapes, labels, or non-finite values"
        )

    # Match the original chronological split.
    val_count = max(1, int(len(x_train) * 0.20))

    train_raw = x_train[:-val_count]
    val_raw = x_train[-val_count:]

    # Calculate statistics from training data only.
    mean = train_raw.mean(
        axis=(0, 1),
        keepdims=True,
    )

    raw_std = train_raw.std(
        axis=(0, 1),
        keepdims=True,
    )

    # Prevent division by very small standard deviations.
    std = np.maximum(raw_std, STD_FLOOR)

    def transform(raw: np.ndarray) -> torch.Tensor:
        z = (raw - mean) / std

        # Reduce the influence of extreme normalized values.
        z = np.clip(
            z,
            -Z_CLIP,
            Z_CLIP,
        ).astype(np.float32)

        return torch.from_numpy(
            z.reshape(len(raw), -1)
        )

    train_tensor = transform(train_raw)
    val_tensor = transform(val_raw)
    test_tensor = transform(x_test)

    # Same architecture as the original autoencoder.
    model = Autoencoder(train_tensor.shape[1])

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0

    print("\nAEGIS — ROBUST SMD AUTOENCODER")
    print("=" * 52)

    print(
        "Train / validation / test: "
        f"{len(train_tensor)} / "
        f"{len(val_tensor)} / "
        f"{len(test_tensor)}"
    )

    print(f"Standard-deviation floor: {STD_FLOOR}")

    print(
        "Normalized input clipping: "
        f"[-{Z_CLIP}, +{Z_CLIP}]"
    )

    print(
        "Features affected by std floor: "
        f"{int((raw_std < STD_FLOOR).sum())}"
    )

    # --------------------------------------------
    # Training
    # --------------------------------------------

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for (batch,) in loader:
            optimizer.zero_grad()

            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch)

        train_loss = total_loss / len(train_tensor)

        val_loss = float(
            reconstruction_errors(
                model,
                val_tensor,
            ).mean()
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"train={train_loss:.4f} "
            f"val={val_loss:.4f}"
        )

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )
            stale = 0
        else:
            stale += 1

            if stale >= PATIENCE:
                print(
                    "Early stopping: no validation improvement"
                )
                break

    model.load_state_dict(best_state)

    # --------------------------------------------
    # Threshold calibration
    # --------------------------------------------

    val_errors = reconstruction_errors(
        model,
        val_tensor,
    )

    threshold = float(
        np.percentile(
            val_errors,
            THRESHOLD_PERCENTILE,
        )
    )

    test_errors = reconstruction_errors(
        model,
        test_tensor,
    )

    predictions = (
        test_errors > threshold
    ).astype(np.int64)

    # --------------------------------------------
    # Evaluation
    # --------------------------------------------

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "normal_false_alarm_rate": (
            float(fp / (tn + fp))
            if tn + fp
            else None
        ),
        "confusion_matrix": matrix.tolist(),
        "class_order": ["normal", "anomaly"],
    }

    results = {
        "dataset": "Server Machine Dataset (SMD)",
        "machine": machine,
        "task": "binary_window_anomaly_detection",
        "architecture": "mlp_autoencoder_robust_preprocessing",
        "window_size": int(x_train.shape[1]),
        "feature_count": int(x_train.shape[2]),
        "training_windows": int(len(train_tensor)),
        "validation_windows": int(len(val_tensor)),
        "test_windows": int(len(test_tensor)),
        "anomalous_test_windows": int(y_test.sum()),
        "best_epoch": best_epoch,
        "preprocessing": {
            "std_floor": STD_FLOOR,
            "normalized_clip": [-Z_CLIP, Z_CLIP],
            "fitted_on": "training windows only",
        },
        "threshold_method": (
            "99th_percentile_of_normal_validation_errors"
        ),
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": threshold,
        "metrics": metrics,
        "limitations": (
            "Exploratory follow-up: preprocessing was proposed "
            "after examining machine-1-1 test-set diagnostics. "
            "Independent validation is needed."
        ),
    }

    # --------------------------------------------
    # Save separately from the original model
    # --------------------------------------------

    OUT.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        OUT / "smd_autoencoder_robust.pt"
    )

    report_path = (
        OUT / "smd_autoencoder_robust_results.json"
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "input_size": int(train_tensor.shape[1]),
            "mean": torch.from_numpy(
                mean.reshape(-1).copy()
            ),
            "std": torch.from_numpy(
                std.reshape(-1).copy()
            ),
            "std_floor": STD_FLOOR,
            "z_clip": Z_CLIP,
            "threshold": threshold,
            "machine": machine,
        },
        checkpoint_path,
    )

    report_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nROBUST AUTOENCODER RESULTS")
    print("-" * 52)

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "normal_false_alarm_rate",
    ):
        value = metrics[key]

        if value is None:
            print(f"{key:<25} N/A")
        else:
            print(
                f"{key:<25} {value * 100:>7.2f}%"
            )

    print(
        f"TN={tn} FP={fp} FN={fn} TP={tp}"
    )

    print(
        f"Best epoch: {best_epoch}; "
        f"validation threshold: {threshold:.6f}"
    )

    # Compare against saved research experiments.
    for name, filename in (
        (
            "Original autoencoder",
            "smd_autoencoder_results.json",
        ),
        (
            "Isolation Forest",
            "smd_baseline_results.json",
        ),
    ):
        path = OUT / filename

        if path.is_file():
            old = json.loads(
                path.read_text(encoding="utf-8")
            )["metrics"]

            print(
                f"{name}: "
                f"F1={old['f1'] * 100:.2f}%, "
                f"false alarms="
                f"{old['normal_false_alarm_rate'] * 100:.2f}%"
            )

    print(f"\nNew checkpoint: {checkpoint_path}")
    print(f"New results:    {report_path}")
    print("Original artifacts were not changed.")


if __name__ == "__main__":
    main()
