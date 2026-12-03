
"""Train an autoencoder on SMD normal telemetry and test anomaly detection.

Run from the Aegis project root:
    python -m ml.train_smd_autoencoder

This is a separate binary-anomaly experiment, not the five-class simulator.
"""

from __future__ import annotations

import argparse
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


# --------------------------------------------------
# Autoencoder architecture
# --------------------------------------------------

class Autoencoder(nn.Module):
    """Compress a 32-step metrics window, then reconstruct it."""

    def __init__(self, input_size: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, input_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# --------------------------------------------------
# Anomaly scoring
# --------------------------------------------------

def reconstruction_errors(
    model: nn.Module,
    inputs: torch.Tensor,
) -> np.ndarray:

    model.eval()

    with torch.inference_mode():
        reconstructed = model(inputs)

        errors = (
            (reconstructed - inputs) ** 2
        ).mean(dim=1)

    return errors.cpu().numpy()


# --------------------------------------------------
# Dataset, training, and evaluation
# --------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/smd_machine-1-1.npz"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=401,
    )

    parser.add_argument(
        "--percentile",
        type=float,
        default=99.0,
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error(
            "--epochs and --batch-size must be positive"
        )

    if not 0 < args.percentile < 100:
        parser.error(
            "--percentile must be between 0 and 100"
        )

    # Reproducible experiment
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load prepared SMD dataset
    with np.load(args.data, allow_pickle=False) as data:
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)
        machine = str(data["machine"].item())

    # Validate the data
    if (
        x_train.ndim != 3
        or x_test.ndim != 3
        or x_train.shape[1:] != x_test.shape[1:]
        or len(x_test) != len(y_test)
        or len(x_train) < 10
        or not np.isin(y_test, (0, 1)).all()
        or not np.isfinite(x_train).all()
        or not np.isfinite(x_test).all()
    ):
        raise ValueError(
            "Invalid SMD data shapes, labels, or metric values"
        )

    # Split normal training data chronologically
    # The official test labels are never used for training.
    validation_count = max(
        1,
        int(len(x_train) * 0.20)
    )

    train_raw = x_train[:-validation_count]
    val_raw = x_train[-validation_count:]

    # Calculate normalization from training data only
    mean = train_raw.mean(
        axis=(0, 1),
        keepdims=True
    )

    std = train_raw.std(
        axis=(0, 1),
        keepdims=True
    )

    std = np.maximum(std, 1e-6)

    def prepare(raw: np.ndarray) -> torch.Tensor:
        normalized = (
            (raw - mean) / std
        ).astype(np.float32)

        flattened = normalized.reshape(
            len(raw),
            -1
        )

        return torch.from_numpy(flattened)

    train_tensor = prepare(train_raw)
    val_tensor = prepare(val_raw)
    test_tensor = prepare(x_test)

    # Initialize neural network
    input_size = train_tensor.shape[1]

    model = Autoencoder(input_size)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    # Early stopping settings
    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    patience = 8
    epochs_without_improvement = 0

    # --------------------------------------------------
    # Model training
    # --------------------------------------------------

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for (batch,) in loader:
            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = loss_fn(
                reconstructed,
                batch
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch)

        train_loss = (
            total_loss / len(train_tensor)
        )

        val_loss = float(
            reconstruction_errors(
                model,
                val_tensor
            ).mean()
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(
                    "Early stopping: validation loss "
                    "stopped improving"
                )
                break

    # Restore best model
    model.load_state_dict(best_state)

    # --------------------------------------------------
    # Set anomaly threshold from normal validation data
    # --------------------------------------------------

    val_errors = reconstruction_errors(
        model,
        val_tensor
    )

    threshold = float(
        np.percentile(
            val_errors,
            args.percentile
        )
    )

    # Evaluate on held-out SMD test data
    test_errors = reconstruction_errors(
        model,
        test_tensor
    )

    predictions = (
        test_errors > threshold
    ).astype(np.int64)

    normal_mask = y_test == 0

    # --------------------------------------------------
    # Research results
    # --------------------------------------------------

    results = {
        "dataset": "Server Machine Dataset (SMD)",
        "machine": machine,
        "task": "binary_window_anomaly_detection",
        "architecture": "mlp_autoencoder",
        "window_size": int(x_train.shape[1]),
        "feature_count": int(x_train.shape[2]),
        "training_windows": int(len(train_tensor)),
        "validation_windows": int(len(val_tensor)),
        "test_windows": int(len(test_tensor)),
        "anomalous_test_windows": int(y_test.sum()),
        "best_epoch": best_epoch,
        "threshold_method": (
            "percentile_of_normal_validation_errors"
        ),
        "threshold_percentile": args.percentile,
        "threshold": threshold,
        "metrics": {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),
            "normal_false_alarm_rate": (
                float(predictions[normal_mask].mean())
                if normal_mask.any()
                else None
            ),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            ).tolist(),
            "class_order": ["normal", "anomaly"],
        },
        "limitations": (
            "Window-level results on one SMD machine; "
            "not a real-time production evaluation."
        ),
    }

    # --------------------------------------------------
    # Save trained model and research results
    # --------------------------------------------------

    output = Path("artifacts")
    output.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = output / "smd_autoencoder.pt"

    report = (
        output / "smd_autoencoder_results.json"
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "architecture": "mlp_autoencoder",
            "input_size": input_size,
            "window_size": int(x_train.shape[1]),
            "feature_count": int(x_train.shape[2]),
            "mean": torch.tensor(
                mean.reshape(-1),
                dtype=torch.float32
            ),
            "std": torch.tensor(
                std.reshape(-1),
                dtype=torch.float32
            ),
            "threshold": threshold,
            "machine": machine,
        },
        checkpoint
    )

    report.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8"
    )

    # Final experiment summary
    print(f"\nBest epoch: {best_epoch}")

    print(
        f"Threshold ({args.percentile}th percentile "
        f"of validation error): {threshold:.6f}"
    )

    print(
        f"Test F1: "
        f"{results['metrics']['f1']:.4f}"
    )

    print(
        f"Test precision: "
        f"{results['metrics']['precision']:.4f}"
    )

    print(
        f"Test recall: "
        f"{results['metrics']['recall']:.4f}"
    )

    print(
        f"Normal false alarm rate: "
        f"{results['metrics']['normal_false_alarm_rate']:.4f}"
    )

    print(f"Saved checkpoint: {checkpoint}")
    print(f"Saved results: {report}")


if __name__ == "__main__":
    main()
