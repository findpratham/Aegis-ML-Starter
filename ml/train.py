"""Train MLP or 1D-CNN; compare against threshold rules on identical test runs.

Usage: python -m ml.train --model 1d_cnn --epochs 15
"""
from __future__ import annotations
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.app.detection import predict_rules
from backend.app.simulator import WINDOW_SIZE
from .metrics import score
from .models import build_model


def train(*, dataset: Path, model_name: str, epochs: int, seed: int, out_dir: Path, batch_size: int = 64):
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # CPU works on Macs without requiring a CUDA setup and improves reproducibility.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(dataset, allow_pickle=False) as data:
        x = data["x"].astype(np.float32)
        y = data["y"].astype(np.int64)
        classes = data["classes"].tolist()
        features = data["features"].tolist()
        run_ids = data["run_ids"].tolist()
        generator_seed = int(data["generator_seed"])
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run_ids must be unique; split by independent runs")
    if x.shape[1] != WINDOW_SIZE:
        raise ValueError(f"Expected windows of {WINDOW_SIZE} samples")
    ids = np.arange(len(y))
    trainval_idx, test_idx = train_test_split(ids, test_size=.15, random_state=seed, stratify=y)
    train_idx, val_idx = train_test_split(trainval_idx, test_size=.15/.85, random_state=seed, stratify=y[trainval_idx])
    # Fit scaler on train only. No validation/test data leakage.
    mean = x[train_idx].mean(axis=(0, 1), keepdims=True)
    std = x[train_idx].std(axis=(0, 1), keepdims=True).clip(min=1e-6)
    x_scaled = (x - mean) / std
    train_ds = TensorDataset(torch.from_numpy(x_scaled[train_idx]), torch.from_numpy(y[train_idx]))
    val_x = torch.from_numpy(x_scaled[val_idx])
    test_x = torch.from_numpy(x_scaled[test_idx])
    model = build_model(model_name, x.shape[2], len(classes), x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_func = nn.CrossEntropyLoss()
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = loss_func(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(by)
        model.eval()
        with torch.no_grad():
            val_loss = loss_func(model(val_x), torch.from_numpy(y[val_idx])).item()
        print(f"Epoch {epoch:02d}/{epochs:02d} train_loss={train_loss/len(train_idx):.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predictions = model(test_x).argmax(dim=1).numpy()
    rule_labels = [predict_rules(x[i])["label"] for i in test_idx]
    rules_pred = np.array([classes.index(name) for name in rule_labels])
    # Timing is device/batch-size dependent; measured for single-window CPU inference.
    with torch.no_grad():
        for _ in range(10): model(test_x[:1])
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(test_x[:1])
            times.append((time.perf_counter() - t0) * 1000)
    metrics = {
        "model": model_name, "seed": seed, "generator_seed": generator_seed,
        "best_epoch": best_epoch, "epochs_attempted": epochs,
        "train_runs": len(train_idx), "validation_runs": len(val_idx), "test_runs": len(test_idx),
        "test_run_ids": [run_ids[i] for i in test_idx],
        "model_metrics": score(y[test_idx], predictions, classes),
        "rule_baseline_metrics": score(y[test_idx], rules_pred, classes),
        "single_window_cpu_latency_ms_median": round(float(np.median(times)), 3),
        "limitations": "Synthetic traces from one generator; metrics do not represent real AWS production performance.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"{model_name}.pt"
    torch.save({
        "model_name": model_name, "model_state": model.state_dict(),
        "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist(),
        "features": features, "classes": classes, "window_size": x.shape[1],
        "dataset": str(dataset), "seed": seed,
    }, checkpoint_path)
    results_path = out_dir / f"{model_name}_results.json"
    results_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nSaved checkpoint: {checkpoint_path}")
    print(f"Saved test metrics: {results_path}")
    print(f"Test macro-F1: {metrics['model_metrics']['macro_f1']} | rules: {metrics['rule_baseline_metrics']['macro_f1']}")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("data/synthetic_incidents.npz"))
    p.add_argument("--model", choices=["mlp", "1d_cnn"], default="1d_cnn")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=401)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    train(dataset=args.dataset, model_name=args.model, epochs=args.epochs, seed=args.seed, out_dir=args.out_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
