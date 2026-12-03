
"""Build report tables and figures from existing Aegis SMD results.

Run from project root:
    python -m ml.finalize_smd_results

Requires matplotlib and numpy.
Does not retrain or overwrite experiments.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT / "reports" / "smd_results"

MACHINES = (
    "machine-1-1",
    "machine-1-2",
)

MODELS = (
    (
        "original_autoencoder",
        "Original autoencoder",
        "smd_autoencoder_results.json",
    ),
    (
        "robust_autoencoder",
        "Robust autoencoder",
        "smd_autoencoder_robust_results.json",
    ),
    (
        "isolation_forest",
        "Isolation Forest",
        "smd_baseline_results.json",
    ),
)


# ==================================================
# LOAD AND VALIDATE RESULTS
# ==================================================

def load(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing result file: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def row(machine, key, name, payload, metadata):
    m = payload["metrics"]

    if m.get("class_order") != ["normal", "anomaly"]:
        raise ValueError(
            f"Wrong class order: {machine} / {name}"
        )

    (tn, fp), (fn, tp) = m["confusion_matrix"]

    n = int(metadata["test_windows"])
    a = int(metadata["anomalous_test_windows"])

    if tn + fp + fn + tp != n or fn + tp != a:
        raise ValueError(
            f"Counts disagree: {machine} / {name}"
        )

    return {
        "machine": machine,
        "key": key,
        "model": name,
        "test_windows": n,
        "anomalous_windows": a,
        "accuracy": float(m["accuracy"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "f1": float(m["f1"]),
        "false_alarm_rate": float(
            m["normal_false_alarm_rate"]
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def collect():
    records = []

    # Machine 1-1 uses individual result files.
    for key, name, filename in MODELS:
        d = load(ARTIFACTS / filename)

        records.append(
            row("machine-1-1", key, name, d, d)
        )

    # Machine 1-2 stores all three models
    # in a combined comparison file.
    d = load(
        ARTIFACTS / "smd_machine-1-2_comparison.json"
    )

    for key, name, _ in MODELS:
        records.append(
            row(
                "machine-1-2",
                key,
                name,
                d["models"][key],
                d,
            )
        )

    return records


def pct(x):
    return f"{100 * x:.2f}%"


# ==================================================
# EXPORT CSV AND MARKDOWN TABLES
# ==================================================

def write_tables(records):
    fields = [
        "machine",
        "model",
        "test_windows",
        "anomalous_windows",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_alarm_rate",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    csv_path = OUTPUT / "smd_model_comparison.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(
            [
                {k: r[k] for k in fields}
                for r in records
            ]
        )

    lines = [
        "# Aegis — SMD model evaluation",
        "",
        "Binary anomaly detection using real SMD "
        "server telemetry, evaluated on 32-step windows.",
        "Each model was trained and calibrated on "
        "the matching machine's normal training/"
        "validation windows.",
        "",
    ]

    by_key = {
        (r["machine"], r["key"]): r
        for r in records
    }

    for machine in MACHINES:
        first = by_key[
            (machine, "original_autoencoder")
        ]

        lines += [
            f"## {machine}",
            "",
            f"Test windows: {first['test_windows']}; "
            f"anomalies: {first['anomalous_windows']} "
            f"({pct(first['anomalous_windows'] / first['test_windows'])}).",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | "
            "False alarms | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]

        for key, _, _ in MODELS:
            r = by_key[(machine, key)]

            lines.append(
                f"| {r['model']} "
                f"| {pct(r['accuracy'])} "
                f"| {pct(r['precision'])} "
                f"| {pct(r['recall'])} "
                f"| {pct(r['f1'])} "
                f"| {pct(r['false_alarm_rate'])} "
                f"| {r['fp']} "
                f"| {r['fn']} |"
            )

        original = by_key[
            (machine, "original_autoencoder")
        ]

        robust = by_key[
            (machine, "robust_autoencoder")
        ]

        f1_change = 100 * (
            robust["f1"] - original["f1"]
        )

        lines += [
            "",
            f"Robust versus original: F1 change "
            f"{f1_change:+.2f} percentage points; "
            f"false positives {original['fp']} → "
            f"{robust['fp']}; detected anomalies "
            f"{original['tp']} → {robust['tp']}.",
            "",
        ]

    lines += [
        "## Limitations",
        "",
        "- Results are window-level and from only "
        "two machines, not real-time production estimates.",
        "- Machine 1-2 models were retrained, not "
        "directly transferred from machine 1-1.",
        "- Robust preprocessing was designed after "
        "inspecting machine 1-1 test data. Its machine "
        "1-1 result is exploratory, not an untouched "
        "independent test.",
        "- Overlapping windows may make observations dependent.",
        "- Different anomaly rates affect precision "
        "and accuracy across servers.",
        "- Binary SMD F1 must not be compared directly "
        "with the synthetic five-class macro-F1.",
        "",
    ]

    markdown_path = OUTPUT / "smd_results_summary.md"

    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ==================================================
# FIGURE EXPORT
# ==================================================

def save(fig, filename):
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT / f"{filename}.svg",
        bbox_inches="tight",
    )

    plt.close(fig)


# ==================================================
# GENERATE EXPERIMENT FIGURES
# ==================================================

def figures(records):
    lookup = {
        (r["machine"], r["key"]): r
        for r in records
    }

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # ----------------------------------------------
    # FIGURE 1: F1 SCORES ACROSS BOTH SERVERS
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    pos = np.arange(len(MACHINES))
    width = 0.24

    for i, (key, name, _) in enumerate(MODELS):
        values = [
            100 * lookup[(machine, key)]["f1"]
            for machine in MACHINES
        ]

        bars = ax.bar(
            pos + (i - 1) * width,
            values,
            width,
            label=name,
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(
        pos,
        MACHINES,
    )

    ax.set_ylim(0, 60)

    ax.set_ylabel(
        "Binary anomaly F1 score (%)"
    )

    ax.set_title(
        "SMD model comparison: F1 score"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    ax.legend(
        frameon=False
    )

    save(
        fig,
        "figure_1_f1",
    )

    # ----------------------------------------------
    # FIGURE 2: RECALL VS FALSE-ALARM RATE
    # ----------------------------------------------

    palette = {
        "original_autoencoder": "#31688e",
        "robust_autoencoder": "#d27d26",
        "isolation_forest": "#39814a",
    }

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    for machine, marker in (
        ("machine-1-1", "o"),
        ("machine-1-2", "s"),
    ):
        for key, name, _ in MODELS:
            r = lookup[(machine, key)]

            x = 100 * r["false_alarm_rate"]
            y = 100 * r["recall"]

            ax.scatter(
                x,
                y,
                s=95,
                marker=marker,
                color=palette[key],
                label=f"{name} / {machine}",
            )

    ax.set_xlim(-3, 62)
    ax.set_ylim(-5, 108)

    ax.set_xlabel(
        "False-alarm rate (%) — lower is better"
    )

    ax.set_ylabel(
        "Anomaly recall (%) — higher is better"
    )

    ax.set_title(
        "Detection trade-off: false alarms vs recall"
    )

    ax.grid(
        alpha=0.2
    )

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=8,
    )

    save(
        fig,
        "figure_2_tradeoff",
    )

    # ----------------------------------------------
    # FIGURES 3 AND 4: CLASSIFICATION ERRORS
    # ----------------------------------------------

    for machine in MACHINES:
        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        xs = np.arange(
            len(MODELS)
        )

        fp = [
            lookup[(machine, key)]["fp"]
            for key, _, _ in MODELS
        ]

        fn = [
            lookup[(machine, key)]["fn"]
            for key, _, _ in MODELS
        ]

        b1 = ax.bar(
            xs - 0.18,
            fp,
            0.36,
            label="False positives",
        )

        b2 = ax.bar(
            xs + 0.18,
            fn,
            0.36,
            label="False negatives",
        )

        ax.bar_label(
            b1,
            padding=3,
        )

        ax.bar_label(
            b2,
            padding=3,
        )

        ax.set_xticks(
            xs,
            [
                name
                for _, name, _ in MODELS
            ],
        )

        ax.set_ylim(
            0,
            max(fp + fn + [1]) * 1.2,
        )

        ax.set_ylabel(
            "Test-window count"
        )

        ax.set_title(
            f"Error counts — {machine}"
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

        ax.legend(
            frameon=False
        )

        save(
            fig,
            f"figure_3_errors_{machine}",
        )


# ==================================================
# MAIN
# ==================================================

def main():
    # Verify that all saved result files can be read.
    records = collect()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_tables(records)
    figures(records)

    print("\nAEGIS — FINAL SMD RESULTS")
    print("=" * 75)

    for r in records:
        print(
            f"{r['machine']:<13} "
            f"{r['model']:<21} "
            f"F1={pct(r['f1']):>7}  "
            f"Recall={pct(r['recall']):>7}  "
            f"False alarms={pct(r['false_alarm_rate']):>7}"
        )

    print(
        f"\nSaved to: {OUTPUT}"
    )

    print(
        "Outputs: comparison CSV, Markdown report table, "
        "and 4 charts (PNG + SVG)."
    )

    print(
        "No model checkpoints or experiment results "
        "were changed."
    )


if __name__ == "__main__":
    main()
