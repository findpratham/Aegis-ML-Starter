# Aegis — SMD model evaluation

Binary anomaly detection using real SMD server telemetry, evaluated on 32-step windows.
Each model was trained and calibrated on the matching machine's normal training/validation windows.

## machine-1-1

Test windows: 889; anomalies: 91 (10.24%).

| Model | Accuracy | Precision | Recall | F1 | False alarms | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original autoencoder | 54.56% | 18.38% | 100.00% | 31.06% | 50.63% | 404 | 0 |
| Robust autoencoder | 69.63% | 24.79% | 96.70% | 39.46% | 33.46% | 267 | 3 |
| Isolation Forest | 85.49% | 34.68% | 47.25% | 40.00% | 10.15% | 81 | 48 |

Robust versus original: F1 change +8.40 percentage points; false positives 404 → 267; detected anomalies 91 → 88.

## machine-1-2

Test windows: 740; anomalies: 27 (3.65%).

| Model | Accuracy | Precision | Recall | F1 | False alarms | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original autoencoder | 96.62% | 62.50% | 18.52% | 28.57% | 0.42% | 3 | 22 |
| Robust autoencoder | 97.03% | 72.73% | 29.63% | 42.11% | 0.42% | 3 | 19 |
| Isolation Forest | 97.16% | 100.00% | 22.22% | 36.36% | 0.00% | 0 | 21 |

Robust versus original: F1 change +13.53 percentage points; false positives 3 → 3; detected anomalies 5 → 8.

## Limitations

- Results are window-level and from only two machines, not real-time production estimates.
- Machine 1-2 models were retrained, not directly transferred from machine 1-1.
- Robust preprocessing was designed after inspecting machine 1-1 test data. Its machine 1-1 result is exploratory, not an untouched independent test.
- Overlapping windows may make observations dependent.
- Different anomaly rates affect precision and accuracy across servers.
- Binary SMD F1 must not be compared directly with the synthetic five-class macro-F1.
