
"""Prepare real SMD telemetry for anomaly detection.

Downloads data from the official OmniAnomaly repository.
Keeps the original training and test sets separate.

Usage:
    python -m ml.prepare_smd
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


SOURCE = (
    "https://raw.githubusercontent.com/NetManAIOps/"
    "OmniAnomaly/master/ServerMachineDataset"
)

WINDOW = 32
STRIDE = 32


def download_files(machine: str, folder: Path):
    """Download the selected machine's original SMD files."""

    for split in ("train", "test", "test_label"):
        destination = folder / split / f"{machine}.txt"

        if destination.is_file() and destination.stat().st_size:
            print(f"Found: {destination}")
            continue

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        url = f"{SOURCE}/{split}/{machine}.txt"
        temporary = destination.with_suffix(".part")

        print(f"Downloading {split}...")

        try:
            request = Request(
                url,
                headers={
                    "User-Agent": "Aegis-ML-Research/0.1"
                }
            )

            with urlopen(request, timeout=120) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)

            temporary.replace(destination)

        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def window_data(
    series: np.ndarray,
    labels: np.ndarray | None = None,
):
    """Convert consecutive metric readings into windows."""

    starts = np.arange(
        0,
        len(series) - WINDOW + 1,
        STRIDE,
        dtype=np.int64
    )

    windows = np.stack([
        series[start:start + WINDOW]
        for start in starts
    ])

    if labels is None:
        return windows, starts, None

    # A window is anomalous if at least one reading
    # in that window has an anomaly label.
    window_labels = np.array([
        int(labels[start:start + WINDOW].any())
        for start in starts
    ], dtype=np.int64)

    return windows, starts, window_labels


def prepare(
    machine: str,
    folder: Path,
    out: Path,
    download: bool = True,
):
    """Load, validate, and prepare the dataset."""

    if not re.fullmatch(r"machine-[1-3]-\d+", machine):
        raise ValueError(
            "Expected a machine ID such as machine-1-1"
        )

    if download:
        download_files(machine, folder)

    train = np.loadtxt(
        folder / "train" / f"{machine}.txt",
        delimiter=",",
        dtype=np.float32
    )

    test = np.loadtxt(
        folder / "test" / f"{machine}.txt",
        delimiter=",",
        dtype=np.float32
    )

    test_labels = np.loadtxt(
        folder / "test_label" / f"{machine}.txt",
        delimiter=",",
        dtype=np.int64
    ).reshape(-1)

    # Validate dataset dimensions and values
    if (
        train.ndim != 2
        or test.ndim != 2
        or train.shape[1] != test.shape[1]
    ):
        raise ValueError(
            "Train and test feature dimensions do not match"
        )

    if train.shape[1] != 38:
        raise ValueError(
            f"Expected 38 metrics, found {train.shape[1]}"
        )

    if len(test) != len(test_labels):
        raise ValueError(
            "Test data and labels have different lengths"
        )

    if not (
        np.isfinite(train).all()
        and np.isfinite(test).all()
    ):
        raise ValueError(
            "Dataset contains non-finite values"
        )

    if not np.isin(test_labels, [0, 1]).all():
        raise ValueError(
            "Test labels must be binary"
        )

    if min(len(train), len(test)) < WINDOW:
        raise ValueError(
            "Not enough samples to form 32-step windows"
        )

    # Prepare normal training windows
    x_train, train_starts, _ = window_data(train)

    # Prepare test windows with anomaly labels
    x_test, test_starts, y_test = window_data(
        test,
        test_labels
    )

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save without mixing training and test samples
    np.savez_compressed(
        out,
        x_train=x_train,
        x_test=x_test,
        y_test=y_test,
        train_starts=train_starts,
        test_starts=test_starts,
        machine=np.array(machine),
        feature_names=np.array([
            f"metric_{i:02d}"
            for i in range(train.shape[1])
        ]),
        window_size=np.array(WINDOW)
    )

    print(f"\nPrepared: {out}")
    print(f"Training windows: {len(x_train)}")
    print(f"Test windows: {len(x_test)}")
    print(f"Training shape: {x_train.shape}")
    print(f"Test shape: {x_test.shape}")

    print(
        "Anomalous test windows: "
        f"{int(y_test.sum())} / {len(y_test)}"
    )

    print(
        "\nDataset ready for the next stage: "
        "training an anomaly detector."
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--machine",
        default="machine-1-1"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/smd")
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/smd_machine-1-1.npz")
    )

    parser.add_argument(
        "--no-download",
        action="store_true"
    )

    args = parser.parse_args()

    prepare(
        machine=args.machine,
        folder=args.source,
        out=args.out,
        download=not args.no_download
    )


if __name__ == "__main__":
    main()
