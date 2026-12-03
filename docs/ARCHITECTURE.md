# Aegis Architecture and Honest Scope

## Implemented in the starter

```text
Synthetic failure simulator (NumPy) ---> 32x6 telemetry window
                                            |
                            +---------------+----------------+
                            |                                |
                       Rule baseline                PyTorch model (optional)
                            |                          MLP / 1D-CNN
                            +---------------+----------------+
                                            |
                            FastAPI incident endpoints
                                            |
                                  SQLite / PostgreSQL
                                            |
                                       React/Vite UI
```

- API endpoints: `/api/health`, `/api/model-status`, `/api/incidents`,
  `/api/incidents/{id}`, `/api/analyze`, `/api/demo/incidents`,
  `/api/incidents/{id}/review`.
- Models are trained *offline* using independently generated synthetic runs.
- Database stores predictions, telemetry, and human review status.
- Suggested checks are **text only**; the system cannot change real infrastructure.
- Feature ablation is an approximate model sensitivity measure, **not causal attribution**.

## Future architecture (not implemented)

```text
CloudWatch ---> EventBridge ---> SQS ---> Lambda ---> FastAPI ingress
                                        |              |
                                      DLQ         Postgres / alerts
```

EventBridge, SQS, Lambda, live CloudWatch ingestion, AWS deployment,
authentication, production monitoring, automated recovery, and hardened
incident workflows are **design goals**, not included or claimed in v0.1.

## Security and evaluation boundaries

- This is a local research prototype. API is unauthenticated; do not expose it
  to the public Internet as-is.
- No actual system failures are triggered: the simulator produces numeric data.
- No claim of production accuracy can be drawn from testing against the same
  synthetic generator used for training.
- For final research, add independent workload variants and, if feasible,
  real-world/public telemetry with reliable labels. Discuss transfer limitations.
- Labels represent generated failure categories, **not verified causal root
  causes in a running distributed system**.
