# Aegis — Infrastructure Incident Detection and Anomaly Research

**CMPE 401 / ENGR 501 · Research prototype · Python, PyTorch, FastAPI, React**

Aegis is a local research application for studying how machine-learning models detect unusual infrastructure behavior. It has two related parts:

1. **Operations** generates simulated server failures, classifies each 32-step telemetry window, saves the prediction, and lets a person review the incident.
2. **Model Lab** shows offline experiments: a five-class classification study on synthetic telemetry and a binary anomaly-detection study on the public Server Machine Dataset (SMD).

The two studies answer different questions. The Operations classifier **does not use the SMD autoencoders for live predictions**. The SMD results shown in Model Lab are **saved experimental results**, not a live connection to a server. Keeping those distinctions clear is essential to interpreting the system correctly.

> **Scope:** This is a working, local research prototype—not a deployed cloud monitoring or incident-response service. It does not ingest live AWS metrics, make infrastructure changes, authenticate users, or guarantee correct diagnoses.

## 1. What I wanted to investigate

The original question was whether a neural model that sees a time window of server metrics performs better than a simple rule-based detector. The project grew into two controlled experiments:

| Study                             | Input                               | Output                       | Models                                                     | Main question                                                                                        |
| --------------------------------- | ----------------------------------- | ---------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Synthetic incident classification | 32 time steps × 6 generated metrics | One of five scenario classes | MLP, 1D-CNN, hand-written rules                            | What happens when the operating conditions change from those used for training?                      |
| Real-server anomaly detection     | 32 time steps × 38 SMD metrics      | Normal or anomalous window   | Original autoencoder, robust autoencoder, Isolation Forest | How do recall, missed anomalies, and false alarms change between machines and preprocessing choices? |

I used **macro-F1** for the five-class study because each class should contribute equally to the average. For the binary SMD study, I report **anomaly-class precision, recall, F1, and false-alarm rate**. These are not the same metric and should not be compared as if they measure one identical task.

## 2. How the application works

```text
                         LOCAL APPLICATION

   React / Vite dashboard (http://localhost:5173)
                      |
            /api requests via Vite proxy
                      |
     FastAPI (http://127.0.0.1:8000)
         |                  |                  |
   Synthetic simulator   Detector           Experiment JSON
         |             |         |                 |
     32 × 6 data       Rules    1D-CNN      Offline ML results
         |                \      /          (synthetic + SMD)
         +----------------- prediction              |
                              |                     |
                        Incident record       Model Lab view
                              |
                         SQLAlchemy
                              |
                       SQLite database
                              |
                        Human review
```

### The Operations request path

1. A user chooses a scenario and clicks **Run Simulation** in `frontend/src/App.jsx`.
2. React sends `POST /api/demo/incidents` to FastAPI.
3. `backend/app/simulator.py` generates one `(32, 6)` telemetry window with known simulated scenario metadata.
4. `backend/app/detection.py` runs the configured neural checkpoint if it is present and usable; otherwise it uses the explicit rules baseline.
5. `backend/app/main.py` saves the result and telemetry as an `Incident` through `backend/app/database.py`.
6. React fetches incident history and renders the prediction, graphs, suggested checks, and review status.
7. **Mark reviewed** or **Dismiss** sends a `PATCH` request. The database stores that human decision; neither action changes any real server.

The detector returns a _predicted type_. The simulator also records a _known scenario_. Keeping both fields matters because a model can be wrong even when it reports high confidence.

### The Model Lab request path

Model Lab reads JSON created by offline training and evaluation scripts:

```text
ml/ scripts  →  artifacts/*.json  →  FastAPI GET endpoints  →  React Model Lab
```

This is deliberate. Opening the dashboard should not retrain a model or depend on a large dataset being loaded into the API. The UI is a way to inspect recorded research evidence, while training remains a separate, repeatable step.

## 3. Repository layout, with reasons

The folders are separated by responsibility rather than by a single large application file.

```text
Aegis-ML-Starter/
├── backend/
│   ├── app/
│   │   ├── main.py                 # API routes, input checks, incident workflows
│   │   ├── database.py             # SQLAlchemy Incident model and DB connection
│   │   ├── simulator.py            # 32 × 6 labeled synthetic telemetry generator
│   │   └── detection.py            # Rule baseline and trained classifier inference
│   ├── requirements.txt           # Runtime backend dependencies
│   ├── requirements-dev.txt       # Runtime requirements plus testing tools
│   └── Dockerfile                 # Optional containerized baseline API
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Operations, navigation, synthetic Model Lab
│   │   ├── SmdComparison.jsx      # Two-machine / three-model SMD comparison
│   │   ├── main.jsx               # React entry point
│   │   └── styles.css             # Shared dashboard styles
│   ├── package.json               # React and Vite scripts/dependencies
│   └── vite.config.js             # Development proxy from /api to port 8000
├── ml/
│   ├── generate_dataset.py        # Create synthetic labeled runs
│   ├── models.py                  # Synthetic MLP and 1D-CNN definitions
│   ├── train.py                   # Train/test synthetic classifiers
│   ├── stress_test.py             # Test on shifted synthetic conditions
│   ├── metrics.py                 # Shared synthetic classification metrics
│   ├── prepare_smd.py             # Prepare a selected real SMD machine
│   ├── train_smd_autoencoder.py   # Original SMD reconstruction model
│   ├── train_smd_robust.py        # SMD autoencoder with robust preprocessing
│   ├── smd_baseline.py            # Isolation Forest comparison on SMD
│   ├── evaluate_smd_machine2.py  # Repeat the three methods on machine-1-2
│   ├── finalize_smd_results.py   # Convert saved results to tables and figures
│   ├── inspect_smd_*.py          # Diagnostic scripts used during investigation
│   └── requirements.txt          # PyTorch and scikit-learn requirements
├── tests/                          # API, simulator, detector, and model checks
├── data/                           # Generated datasets and local SQLite DB
├── artifacts/                      # Model checkpoints and evaluation JSON
├── reports/smd_results/            # Generated CSV, Markdown, PNG, and SVG
├── docs/                           # Architecture and project-planning notes
├── .github/workflows/ci.yml        # GitHub Actions test/build checks
├── .env.example                    # Documented local configuration
├── compose.yaml                    # Optional development PostgreSQL service
├── Makefile                        # Shortcuts for common local commands
└── README.md
```

**Why these boundaries?**

- **`backend/` is the application layer.** API validation, persistence, and inference requests belong here. The API should not contain the whole training loop.
- **`ml/` is the experimental layer.** It can train models, diagnose failures, and write reproducible result files without changing the web application.
- **`frontend/` is presentation.** It displays the API's output and submits user actions; it does not calculate research results from scratch.
- **`data/` is input and local state; `artifacts/` is output.** An `.npz` holds dataset arrays, a `.pt` holds a trained model, and a `.json` holds measured evaluation results. These are not interchangeable.
- **`reports/` contains derived figures and tables.** A chart is generated from JSON metrics, not manually edited to match a claim.
- **`tests/` checks behavior separately from the browser.** A passing frontend build checks compilation; it does not test whether the review button can update a database record.

The exact files under `data/`, `artifacts/`, and `reports/` depend on which experiments have been run locally.

## 4. Models and why each exists

### 4.1 Rule-based detector: a simple reference point

`backend/app/detection.py` provides fixed conditions based on averages of the last eight readings. For example, high database connections together with high latency can trigger `database_exhaustion`.

The rules are useful because they are easy to inspect and require **no training data or checkpoint**. They are not guaranteed to be accurate. Their value is providing a baseline: a more complex neural network should show a meaningful benefit before that extra complexity is justified.

### 4.2 MLP: a flattened-window classifier

`ml/models.py` defines an MLP that flattens the `(32, 6)` input into a single vector and predicts one of five classes. This gives a direct learned baseline: it can use all readings, but does not explicitly apply temporal convolution across neighboring time steps.

### 4.3 1D-CNN: patterns across time

The same file defines a 1D-CNN that treats metrics as channels and applies convolution along the 32-step time axis. Its purpose is to learn short patterns such as changes in latency, traffic, or resource use. The model outputs five class scores; the inference code applies softmax to display a predicted class probability.

That displayed probability is **not a calibrated confidence guarantee**. A `99.9%` or `100.0%` display does not mean the incident's true cause is known with that certainty.

The **top signals** shown in Operations come from feature ablation: the inference code replaces one normalized metric at a time with its training mean and measures the change in the chosen class score. That shows model sensitivity, **not proof of causation**.

### 4.4 Original SMD autoencoder: detecting reconstruction error

The real-data study is a different task. Instead of predicting one of five named failures, a dense autoencoder learns to reconstruct windows from normal SMD training data.

- Input: `32 × 38 = 1,216` values per window.
- Training: normal training windows only.
- Score: mean squared error between the input and reconstruction.
- Decision: flag a window when its error exceeds the **99th percentile of normal validation-window errors**.

The threshold comes from validation data, not from selecting a value that gives the best test F1. Still, the selected threshold does not guarantee a 1% false-alarm rate on a future machine or a shifted workload.

### 4.5 Robust SMD autoencoder: control extreme input scaling

The first autoencoder had a serious false-alarm problem on `machine-1-1`. Diagnostic scripts showed that some features had almost no variation in training yet changed in the test period. Dividing by a tiny training standard deviation could create huge normalized values and reconstruction errors.

`ml/train_smd_robust.py` changes **two** preprocessing choices together:

- Minimum standard deviation of **0.01**, to avoid extreme scaling from near-constant metrics.
- Normalized input clipping to **[-5, 5]**, to limit extreme values.

The mean and standard deviation are still fitted **only on training data**. Both changes were evaluated together, so this experiment does not isolate how much improvement came from each one.

**Research integrity note:** This change was proposed after looking at `machine-1-1` test diagnostics. Its improvement on that machine is exploratory, not a fresh untouched test result.

### 4.6 Isolation Forest: a non-neural comparison

`ml/smd_baseline.py` uses an Isolation Forest with summary statistics from each window: **38 means and 38 standard deviations**, giving 76 features. It does not receive the full ordered sequence in the same form as the autoencoder.

This baseline asks whether a simpler method can detect unusual windows without learning a neural reconstruction. It is a useful comparison, but the input representations are different, which limits a strict architecture-only conclusion.

## 5. Datasets and evaluation protocol

### Synthetic data

`backend/app/simulator.py` produces five scenarios: normal operation, database exhaustion, traffic spike, API latency, and resource saturation. Each run has 32 readings of CPU, memory, request rate, latency, database connections, and error rate.

`ml/generate_dataset.py` creates independent labeled runs. `ml/train.py` makes a **70% training / 15% validation / 15% test** stratified split, fits normalization on the training portion, selects the checkpoint by validation loss, and evaluates the final choice on held-out runs. The baseline and neural network are evaluated on the same test runs.

`ml/stress_test.py` changes the generator's workload profile, including background load and failure strength. That provides a test of **synthetic distribution shift**, not evidence of performance on production systems.

### Real Server Machine Dataset (SMD)

The public **Server Machine Dataset** comes from the [OmniAnomaly project](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset). Aegis uses `machine-1-1` and `machine-1-2`, each with 38 telemetry features. <https://github.com/NetManAIOps/OmniAnomaly>

`ml/prepare_smd.py` prepares arrays of 32-step windows. For each machine, the study keeps the supplied test windows separate and splits its available normal training windows chronologically into **80% training / 20% validation**.

| Machine       | Train windows | Validation windows | Test windows | Labeled anomalous test windows |
| ------------- | ------------: | -----------------: | -----------: | -----------------------------: |
| `machine-1-1` |           712 |                177 |          889 |                             91 |
| `machine-1-2` |           592 |                148 |          740 |                             27 |

The methods were **trained again for machine-1-2** using that machine's normal training data. This evaluates whether the same _method_ behaves similarly on another server. It **does not** test transferring a model trained on machine-1-1 directly to machine-1-2.

Windows can overlap, so window counts should not be described as independent anomaly events.

## 6. Measured results

These are the actual saved results from the local experiments, not placeholder values.

### Synthetic classification — shifted workload

| Detector       | Macro-F1 | Normal false-alarm rate |
| -------------- | -------: | ----------------------: |
| MLP            |   59.92% |                  90.00% |
| 1D-CNN         |   52.63% |                 100.00% |
| Rules baseline |   85.36% |                   6.00% |

The neural models scored very highly on the original synthetic test distribution, but much worse when the generator changed. The rules baseline was stronger on this particular shifted profile. That is a finding about the **chosen synthetic workloads**, not a general claim that rules always beat neural networks.

### Real SMD — binary anomaly detection

| Server | Model                | Precision |  Recall |         F1 | False-alarm rate |
| ------ | -------------------- | --------: | ------: | ---------: | ---------------: |
| 1-1    | Original autoencoder |    18.38% | 100.00% |     31.06% |           50.63% |
| 1-1    | Robust autoencoder   |    24.79% |  96.70% |     39.46% |           33.46% |
| 1-1    | Isolation Forest     |    34.68% |  47.25% | **40.00%** |           10.15% |
| 1-2    | Original autoencoder |    62.50% |  18.52% |     28.57% |            0.42% |
| 1-2    | Robust autoencoder   |    72.73% |  29.63% | **42.11%** |            0.42% |
| 1-2    | Isolation Forest     |   100.00% |  22.22% |     36.36% |            0.00% |

**Interpretation:** Robust preprocessing improved autoencoder F1 on both machines, but there is no clear model that gives high recall and low false-alarm rates on both. On machine-1-1, the original autoencoder caught all 91 anomalous windows but incorrectly flagged 404 of 798 normal windows. On machine-1-2, the robust autoencoder produced only three false positives, but detected just eight of 27 anomalous windows.

**Why not use accuracy alone?** A detector that predicts _normal_ for every test window would still be correct about **89.76%** of the time on machine-1-1 and **96.35%** on machine-1-2. It would catch no anomalies. Precision, recall, F1, and false-alarm rates show more of the real trade-off.

Generated result files include:

- `artifacts/smd_autoencoder_results.json`
- `artifacts/smd_autoencoder_robust_results.json`
- `artifacts/smd_baseline_results.json`
- `artifacts/smd_machine-1-2_comparison.json`
- `reports/smd_results/smd_model_comparison.csv`
- `reports/smd_results/smd_results_summary.md`
- `reports/smd_results/figure_*.png` and `figure_*.svg`

## 7. Run Aegis locally

Tested during development on a Mac with **Python 3.12** and a React/Vite frontend. No AWS account or API key is required.

**Requirements:** Python 3.12, Node.js 20+ (or another version supported by your installed Vite), and a terminal. Run commands from the **project root** unless a step says otherwise.

### First-time setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
python -m pip install -r ml/requirements.txt
python -m pip install matplotlib
cd frontend
npm install
cd ..
```

### Start the backend — terminal 1

```bash
source .venv/bin/activate
python -m uvicorn backend.app.main:app --reload --port 8000
```

- Health: <http://127.0.0.1:8000/api/health>
- Interactive API: <http://127.0.0.1:8000/docs>
- Saved SMD comparison: <http://127.0.0.1:8000/api/experiments/smd/comparison>

The default database is `data/aegis.db`, using SQLite. It is created by the backend if needed. The default neural inference checkpoint for Operations is `artifacts/1d_cnn.pt`; if it is missing, the API falls back to the rule-based detector.

### Start the frontend — terminal 2

```bash
cd frontend
npm run dev
```

Open <http://127.0.0.1:5173>. Vite forwards `/api` requests to FastAPI on port 8000 through `frontend/vite.config.js`. Keep the backend running in the other terminal.

**To check the demo:** In Operations, run a simulation, inspect its predicted type and telemetry, and change the review status. In Model Lab, switch between the two SMD machines and inspect the model comparison and confusion counts.

### Optional environment variables

`.env.example` documents the local settings. If custom settings are needed, copy it to `.env` and edit that file:

```bash
cp .env.example .env
```

| Variable             | Purpose                                               |
| -------------------- | ----------------------------------------------------- |
| `AEGIS_DATABASE_URL` | Database connection; SQLite by default                |
| `AEGIS_MODEL_PATH`   | Classifier checkpoint used by the Operations detector |
| `AEGIS_CORS_ORIGINS` | Browser origins allowed to call the API               |

The sample `compose.yaml` can start a local PostgreSQL server. PostgreSQL is **optional**; it does not improve the research scores. The included API container is a lightweight baseline configuration and does not install PyTorch by default.

## 8. Reproduce the experiments

The dashboard can run from existing saved results. The following commands are for reproducing or changing the experiments, **not** for starting the UI. Running training scripts again can overwrite corresponding result files, so keep a copy if you need to preserve a particular run.

### Synthetic study

```bash
python -m ml.generate_dataset --per-class 120 --seed 401
python -m ml.train --model mlp --epochs 15 --seed 401
python -m ml.train --model 1d_cnn --epochs 15 --seed 401
python -m ml.stress_test --model artifacts/mlp.pt --out artifacts/mlp_shifted_results.json
python -m ml.stress_test --model artifacts/1d_cnn.pt --out artifacts/1d_cnn_shifted_results.json
```

### SMD study

Download the raw SMD dataset from the [original source](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset), then make sure `ml/prepare_smd.py` can find it. Its `--help` output or source code documents the accepted input location. The prepared `.npz` files are generated datasets, not a replacement for citing the source.

```bash
python -m ml.prepare_smd --machine machine-1-1 --out data/smd_machine-1-1.npz
python -m ml.prepare_smd --machine machine-1-2 --out data/smd_machine-1-2.npz

# Machine 1-1 experiments
python -m ml.train_smd_autoencoder
python -m ml.smd_baseline
python -m ml.train_smd_robust

# Retrain and compare all three methods on machine 1-2
python -m ml.evaluate_smd_machine2

# Tables and figures from already saved JSON files
python -m ml.finalize_smd_results
```

For the second machine, `evaluate_smd_machine2.py` saves its own comparison JSON and checkpoints without overwriting machine-1-1 artifacts. The figure script reads existing JSON; it does not train anything. For experiment details, the saved files include the split sizes, thresholds, and confusion matrices.

## 9. Tests and what they do _not_ establish

From the **repository root**:

```bash
python -m pytest -q
cd frontend
npm run build
```

In the final local check on **December 3, 2026**, the Python suite reported **10 passed** with one non-failing Starlette/httpx deprecation warning, and the frontend production build passed. The comparison endpoint was also checked through FastAPI, and the incident simulation, review, and dismissal flow were checked in the browser.

These checks support that the **planned prototype features work locally**. They do not prove the service is secure, production-ready, or accurate on new customer data. The present test suite is not a full browser end-to-end or load-testing suite.

## 10. API reference

| Method  | Endpoint                          | Use                                                      |
| ------- | --------------------------------- | -------------------------------------------------------- |
| `GET`   | `/api/health`                     | API, database, and detector status                       |
| `GET`   | `/api/model-status`               | Active classifier/checkpoint status                      |
| `GET`   | `/api/incidents`                  | Recent saved incidents                                   |
| `GET`   | `/api/incidents/{id}`             | One incident                                             |
| `POST`  | `/api/analyze`                    | Classify one supplied 32-reading synthetic-schema window |
| `POST`  | `/api/demo/incidents`             | Generate, classify, and save a simulated scenario        |
| `PATCH` | `/api/incidents/{id}/review`      | Set `pending`, `reviewed`, or `dismissed`                |
| `GET`   | `/api/experiments`                | Synthetic test and shifted-workload results              |
| `GET`   | `/api/experiments/smd`            | Original SMD autoencoder result                          |
| `GET`   | `/api/experiments/smd/comparison` | All three SMD methods on both machines                   |

The saved SMD comparison endpoint **reads files** from `artifacts/`; it does not accept arbitrary telemetry, train models, or alter infrastructure. The `SmdComparison.jsx` panel uses this endpoint and displays the same saved values.

## 11. Known limits and design decisions

| Decision                                           | Why it was made / what it costs                                                                                         |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Keep simulation separate from real SMD experiments | Prevents synthetic demonstration predictions from being mistaken for validated real-server detection                    |
| Use SQLite by default                              | Makes setup easy and keeps the focus on experiments; not a multi-user deployment design                                 |
| Keep training outside API routes                   | Avoids long training jobs during dashboard requests and makes evaluation steps easier to audit                          |
| Save JSON, checkpoints, and charts separately      | Allows results to be inspected without requiring the model weights or rerunning training                                |
| Use a validation percentile threshold for SMD      | Avoids directly optimizing thresholds with labeled test anomalies, though distribution shift still affects false alarms |
| Keep a hand-written rules baseline                 | Tests whether neural complexity provides value over a simpler approach                                                  |
| Preserve both predicted type and known scenario    | Makes mistakes visible instead of silently treating model outputs as ground truth                                       |
| Keep review actions manual                         | A classification is evidence for human investigation, not permission to restart services or modify infrastructure       |

**Not implemented:** live CloudWatch ingestion, EventBridge/SQS/Lambda workflows, automatic remediation, user accounts, authentication, permission controls, production alerting, cross-machine model transfer, or production deployment. These are not required to reproduce the local experiments and should not be claimed as completed features.

### Other research limits

- Only **two** SMD machines were tested, with different anomaly rates and error patterns.
- Results are **window-level**, not counts of independent incidents or alerts per day.
- The robust changes were informed by an earlier test-set diagnosis; machine-1-1 robust scores are **exploratory**.
- The SMD models were retrained for each machine; this is **method replication**, not zero-shot generalization.
- Clipping and the standard-deviation floor changed together, so their separate effects are unknown.
- Isolation Forest and the autoencoders use different input representations.
- The synthetic five-class task and real binary anomaly task cannot be compared by F1 alone.
- The Operations UI's suggested checks are static advice for the predicted category, not automated root-cause analysis.

## 12. Data, version control, and responsible use

The project `.gitignore` excludes local virtual environments, databases, generated `.npz` data, PyTorch `.pt` checkpoints, and frontend build files. Saved experiment JSON files and report figures may need to be included deliberately if the reviewer is expected to see results without retraining. Inspect `git status` before committing, and do not commit secrets in `.env`.

The raw SMD dataset belongs to its original authors and should be cited in the final report. The simulator's generated labels are defined by our scenario code; they are not verified real incident root causes.

**Use of AI tools:** ChatGPT was used as an aid in planning, drafting, debugging, and explaining parts of the implementation. The reported experiments were executed locally and checked through saved metrics, tests, and browser interactions. AI assistance does not replace understanding the model choices, code paths, or the study's limitations.

## 13. Quick troubleshooting

| Symptom                                                         | First check                                                                                                      |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Frontend says `API OFFLINE`                                     | Is the FastAPI terminal running on port 8000? Open `/api/health` directly.                                       |
| A Model Lab section shows missing results                       | Check whether the expected JSON files exist in `artifacts/`, then open the matching `/api/experiments` endpoint. |
| Operations says `RULES` instead of `NEURAL`                     | Check `artifacts/1d_cnn.pt`, `AEGIS_MODEL_PATH`, and whether PyTorch is installed in the backend environment.    |
| Windsurf reports `SMDComparison.jsx` versus `SmdComparison.jsx` | File names and imports must match **exactly** in case; restart the TypeScript server if the warning lingers.     |
| `pytest` says `no tests ran`                                    | Run it from the repository root, not from `frontend/`.                                                           |
| `cd frontend` says the directory does not exist                 | You may already be inside `frontend/`; use `pwd` to confirm.                                                     |
| Build succeeds but an old panel still appears                   | Check the `App.jsx` import and rendered component, then reload the browser.                                      |
| FastAPI logs `GET /favicon.ico 404`                             | This is only a missing browser tab icon; it does not affect the API.                                             |

For debugging, check the **browser console**, **FastAPI terminal**, and **response JSON** before changing model code. A model-score mismatch can come from reading the wrong result file rather than from an inference error.

---

**Project status:** The planned prototype implementation and local functional checks are complete. The formal CMPE 401 report and final submission materials are separate deliverables.
