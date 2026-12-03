# CMPE 401 / ENGR 501 — Research Plan (Draft)

**Proposed title:** Aegis: Deep Learning for Cloud Incident Detection and
Failure Classification

**Research question:** Do models that learn patterns across metric time windows
(1D-CNN) classify simulated infrastructure failures more accurately than a
flattened MLP and rule-based monitoring, at acceptable CPU inference latency?

## Variables

- **Inputs:** 32 time steps x 6 signals (CPU, memory, request rate, latency,
  DB connections, error rate).
- **Labels:** normal, database exhaustion, traffic spike, API latency,
  resource saturation.
- **Models:** hand-written rules, MLP, 1D-CNN.
- **Measures:** macro-F1 (primary), accuracy, macro precision/recall, normal
  false alarm rate, confusion matrix, single-window CPU inference latency.
- **Controls:** fixed dataset, fixed seed, same train/validation/test split,
  same input window and class definitions.

## Guard against misleading performance

Each example is one independently generated simulation run. Split by run,
not by rows within a run. Fit normalization using training data only.
Keep a held-out test set untouched during model selection. A high F1 score
on synthetic data is not proof that it generalizes to real AWS telemetry.

## Deliverables

- Reproducible dataset generation and training commands.
- Two saved model checkpoints and JSON metrics created by actual experiments.
- Confusion matrices and one comparison chart based on measured values.
- FastAPI demo, report, GitHub repository, short recorded demonstration.
- Document limitations and avoid claiming automatic real-world remediation.

**Before locking scope:** Confirm the topic, required deliverables, and
rules on reuse of existing work with the instructor using the official rubric.
