
"""AEGIS: independent per-server method comparison on SMD machine-1-2.

Run from the Aegis project root:
    python -m ml.evaluate_smd_machine2

Trains each method on machine-1-2 normal training windows and calibrates
thresholds on its validation windows. Never overwrites machine-1-1 artifacts.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.train_smd_autoencoder import Autoencoder, reconstruction_errors

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "smd_machine-1-2.npz"
OUTPUT_DIR = ROOT / "artifacts"

SEED = 401
EPOCHS = 40
BATCH_SIZE = 64
PATIENCE = 8
PERCENTILE = 99.0


# ==================================================
# SHARED EVALUATION METRICS
# ==================================================

def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:

    predicted = (scores > threshold).astype(np.int64)

    cm = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predicted)
        ),
        "precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "normal_false_alarm_rate": (
            float(fp / (tn + fp))
            if (tn + fp)
            else None
        ),
        "confusion_matrix": cm.tolist(),
        "class_order": ["normal", "anomaly"],
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


# ==================================================
# AUTOENCODER TRAINING AND EVALUATION
# ==================================================

def train_autoencoder(
    name: str,
    train_raw: np.ndarray,
    val_raw: np.ndarray,
    test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    std_floor: float,
    clip: float | None,
) -> dict:

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Calculate normalization from training data only.
    mean = train_raw.mean(
        axis=(0, 1),
        keepdims=True,
    )

    std = np.maximum(
        train_raw.std(
            axis=(0, 1),
            keepdims=True,
        ),
        std_floor,
    )

    def transform(raw: np.ndarray) -> torch.Tensor:

        z = (raw - mean) / std

        if clip is not None:
            z = np.clip(z, -clip, clip)

        return torch.from_numpy(
            z.astype(np.float32).reshape(len(raw), -1)
        )

    train = transform(train_raw)
    val = transform(val_raw)
    test = transform(test_raw)

    # Same architecture used in the original experiment.
    model = Autoencoder(int(train.shape[1]))

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0

    print(f"\nTraining {name}...")

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()
        total_loss = 0.0

        for (batch,) in loader:

            optimizer.zero_grad()

            loss = loss_fn(
                model(batch),
                batch,
            )

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(batch)

        val_loss = float(
            reconstruction_errors(
                model,
                val,
            ).mean()
        )

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"  epoch {epoch:02d}/{EPOCHS}: "
                f"train={total_loss / len(train):.4f}, "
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
                    f"  Early stopping at epoch {epoch}"
                )
                break

    if best_state is None:
        raise RuntimeError(
            f"No valid checkpoint for {name}"
        )

    # Restore the best validation checkpoint.
    model.load_state_dict(best_state)

    # ----------------------------------------------
    # THRESHOLD CALIBRATION
    # ----------------------------------------------

    val_errors = reconstruction_errors(
        model,
        val,
    )

    threshold = float(
        np.percentile(
            val_errors,
            PERCENTILE,
        )
    )

    test_errors = reconstruction_errors(
        model,
        test,
    )

    # ----------------------------------------------
    # SAVE MODEL CHECKPOINT
    # ----------------------------------------------

    checkpoint_file = (
        OUTPUT_DIR / f"smd_machine-1-2_{name}.pt"
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "input_size": int(train.shape[1]),
            "mean": torch.tensor(
                mean.reshape(-1).copy(),
                dtype=torch.float32,
            ),
            "std": torch.tensor(
                std.reshape(-1).copy(),
                dtype=torch.float32,
            ),
            "clip": clip,
            "threshold": threshold,
            "machine": "machine-1-2",
        },
        checkpoint_file,
    )

    # ----------------------------------------------
    # RETURN RESEARCH RESULTS
    # ----------------------------------------------

    return {
        "architecture": name,
        "best_epoch": best_epoch,
        "threshold": threshold,
        "threshold_percentile": PERCENTILE,
        "preprocessing": {
            "std_floor": std_floor,
            "z_clip": clip,
        },
        "checkpoint": checkpoint_file.name,
        "metrics": evaluate(
            y_test,
            test_errors,
            threshold,
        ),
    }


# ==================================================
# ISOLATION FOREST BASELINE
# ==================================================

def train_isolation_forest(
    train_raw: np.ndarray,
    val_raw: np.ndarray,
    test_raw: np.ndarray,
    y_test: np.ndarray,
) -> dict:

    def features(
        windows: np.ndarray,
    ) -> np.ndarray:

        means = windows.mean(axis=1)
        stds = windows.std(axis=1)

        return np.concatenate(
            [means, stds],
            axis=1,
        ).astype(np.float32)

    x_train = features(train_raw)
    x_val = features(val_raw)
    x_test = features(test_raw)

    print("\nTraining isolation_forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples=min(256, len(x_train)),
        random_state=SEED,
        n_jobs=-1,
    )

    model.fit(x_train)

    # Larger negative score_samples values
    # indicate stronger anomalies.
    val_scores = -model.score_samples(x_val)

    threshold = float(
        np.percentile(
            val_scores,
            PERCENTILE,
        )
    )

    test_scores = -model.score_samples(x_test)

    return {
        "architecture": "isolation_forest",
        "threshold": threshold,
        "threshold_percentile": PERCENTILE,
        "derived_feature_count": int(
            x_train.shape[1]
        ),
        "metrics": evaluate(
            y_test,
            test_scores,
            threshold,
        ),
    }


# ==================================================
# MAIN EXPERIMENT
# ==================================================

def main() -> None:

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Missing dataset: {DATA_PATH}"
        )

    # ----------------------------------------------
    # LOAD SECOND SERVER DATASET
    # ----------------------------------------------

    with np.load(
        DATA_PATH,
        allow_pickle=False,
    ) as data:

        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64).ravel()

    # ----------------------------------------------
    # VERIFY DATASET
    # ----------------------------------------------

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
            "Unexpected SMD dataset shapes or values"
        )

    # ----------------------------------------------
    # CHRONOLOGICAL TRAIN/VALIDATION SPLIT
    # ----------------------------------------------

    validation_count = max(
        1,
        int(len(x_train) * 0.20),
    )

    train_raw = x_train[:-validation_count]
    val_raw = x_train[-validation_count:]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nAEGIS — MACHINE 1-2 METHOD REPLICATION"
    )
    print("=" * 60)

    print(
        f"Train={len(train_raw)}  "
        f"Validation={len(val_raw)}  "
        f"Test={len(x_test)}  "
        f"Anomalies={int(y_test.sum())}"
    )

    print(
        f"Shape: {x_test.shape[1]} time steps "
        f"× {x_test.shape[2]} features"
    )

    # ----------------------------------------------
    # TRAIN BOTH AUTOENCODER CONFIGURATIONS
    # ----------------------------------------------

    results = {}

    for name, floor, clip in (
        ("original_autoencoder", 1e-6, None),
        ("robust_autoencoder", 0.01, 5.0),
    ):

        results[name] = train_autoencoder(
            name,
            train_raw,
            val_raw,
            x_test,
            y_test,
            std_floor=floor,
            clip=clip,
        )

    # ----------------------------------------------
    # TRAIN ISOLATION FOREST
    # ----------------------------------------------

    results["isolation_forest"] = train_isolation_forest(
        train_raw,
        val_raw,
        x_test,
        y_test,
    )

    # ----------------------------------------------
    # PRINT COMPARISON
    # ----------------------------------------------

    print("\nCOMPARISON ON MACHINE 1-2")
    print("-" * 77)

    print(
        f"{'Model':<23}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'F1':>11}"
        f"{'False alarms':>15}"
    )

    for name, item in results.items():

        m = item["metrics"]

        print(
            f"{name:<23}"
            f"{m['precision']:>10.2%}"
            f"{m['recall']:>11.2%}"
            f"{m['f1']:>11.2%}"
            f"{m['normal_false_alarm_rate']:>15.2%}"
        )

        print(
            f"   TN={m['true_negatives']} "
            f"FP={m['false_positives']} "
            f"FN={m['false_negatives']} "
            f"TP={m['true_positives']}"
        )

    # ----------------------------------------------
    # SAVE FINAL COMPARISON
    # ----------------------------------------------

    output = {
        "dataset": "Server Machine Dataset (SMD)",
        "machine": "machine-1-2",
        "task": "binary_window_anomaly_detection",
        "experiment_type": (
            "per_machine_retraining_and_evaluation"
        ),
        "training_windows": int(len(train_raw)),
        "validation_windows": int(len(val_raw)),
        "test_windows": int(len(x_test)),
        "anomalous_test_windows": int(y_test.sum()),
        "window_size": int(x_train.shape[1]),
        "feature_count": int(x_train.shape[2]),
        "threshold_method": (
            "99th_percentile_of_normal_validation_scores"
        ),
        "random_seed": SEED,
        "models": results,
        "limitations": (
            "All three approaches were retrained on "
            "machine-1-2 data, so this tests method "
            "replication, not direct model transfer. "
            "Machine-1-2 test labels are used only "
            "for final scoring, not threshold selection. "
            "Windows may overlap, so the observations "
            "are not independent."
        ),
    }

    path = (
        OUTPUT_DIR / "smd_machine-1-2_comparison.json"
    )

    path.write_text(
        json.dumps(output, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved: {path}")

    print(
        "Machine 1-1 artifacts were not modified."
    )


if __name__ == "__main__":
    main()
