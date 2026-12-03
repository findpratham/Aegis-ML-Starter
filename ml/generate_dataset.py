"""Generate independent synthetic incident runs with known labels."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from backend.app.simulator import FEATURES, SCENARIOS, generate_window


def generate(path: Path, per_class: int, seed: int):
    if per_class < 10:
        raise ValueError("Use at least 10 independent runs per class")
    rng = np.random.default_rng(seed)
    rows, labels, run_ids = [], [], []
    for idx, scenario in enumerate(SCENARIOS):
        for j in range(per_class):
            rows.append(generate_window(scenario, seed=int(rng.integers(0, 2**32 - 1))))
            labels.append(idx)
            run_ids.append(f"{scenario}-{j:05d}")
    x = np.stack(rows).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, y=y, classes=np.array(SCENARIOS), features=np.array(FEATURES), run_ids=np.array(run_ids), generator_seed=seed)
    print(f"Saved {len(y)} independent synthetic runs ({per_class} per class) to {path}")
    print(f"Shape: {x.shape} | Labels: {list(SCENARIOS)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_incidents.npz"))
    parser.add_argument("--per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=401)
    args = parser.parse_args()
    generate(args.out, args.per_class, args.seed)


if __name__ == "__main__":
    main()
