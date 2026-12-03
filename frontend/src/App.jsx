
import { useCallback, useEffect, useId, useState } from "react";
import SmdComparison from "./SmdComparison.jsx";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  BarChart3,
  Check,
  ChevronRight,
  Cpu,
  Gauge,
  Database,
  Radar,
  Network,
  FlaskConical,
  Play,
  RefreshCw,
  Shield,
  ShieldCheck,
  X,
} from "lucide-react";

const SCENARIOS = [
  { id: "database_exhaustion", name: "Database exhaustion" },
  { id: "traffic_spike", name: "Traffic spike" },
  { id: "api_latency", name: "API latency" },
  { id: "resource_saturation", name: "Resource saturation" },
  { id: "normal", name: "Normal operation" },
];

const displayName = (value) =>
  SCENARIOS.find((item) => item.id === value)?.name ||
  value?.replaceAll("_", " ") ||
  "—";

const modelName = (name) =>
  name === "1d_cnn" ? "1D-CNN"
  : name === "mlp" ? "MLP"
  : name || "—";

const asPercent = (value) =>
  typeof value === "number"
    ? `${(value * 100).toFixed(1)}%`
    : "—";

const asTime = (date) =>
  date
    ? new Date(date).toLocaleString([], {
        dateStyle: "short",
        timeStyle: "short",
      })
    : "—";

// API COMMUNICATION

async function api(path, options = {}) {
  let response;

  try {
    response = await fetch(path, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options.headers,
      },
    });
  } catch {
    throw new Error(
      "Cannot reach FastAPI on port 8000. Check your backend terminal."
    );
  }

  const result = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      typeof result.detail === "string"
        ? result.detail
        : `HTTP ${response.status}`
    );
  }

  return result;
}

// BRAND

function Wordmark() {
  return (
    <div className="wordmark">
      <div className="wordmark-symbol">
        <Shield size={22} strokeWidth={2.1} />
      </div>
      <div>
        <div className="wordmark-name">
          AEGIS<span>®</span>
        </div>
        <div className="wordmark-caption">
          SYSTEM INTELLIGENCE
        </div>
      </div>
    </div>
  );
}

// SHARED STATISTICS

function Stat({ number, label, foot, icon: Icon }) {
  return (
    <div className="stat">
      <div className="stat-top">
        <span>{label}</span>
        <Icon size={17} strokeWidth={1.7} />
      </div>
      <strong>{number}</strong>
      <span className="stat-foot">{foot}</span>
    </div>
  );
}

// CIRCULAR TELEMETRY GAUGES
// Values are derived from the API, not generated in the UI.

function RingGauge({
  label,
  value,
  unit = "%",
  max = 100,
  tone = "cyan",
  note = "",
  decimals = 0,
}) {
  const numeric =
    value === null || value === undefined
      ? NaN
      : Number(value);

  const valid = Number.isFinite(numeric);

  const fraction =
    valid && max > 0
      ? Math.max(0, Math.min(1, numeric / max))
      : 0;

  const radius = 48;
  const circumference = 2 * Math.PI * radius;
  const reading = valid ? numeric.toFixed(decimals) : "—";

  return (
    <div
      className={`ring-gauge ring-${tone}`}
      aria-label={`${label}: ${
        valid ? reading + unit : "no data"
      }`}
    >
      <div className="ring-gauge-display">
        <svg
          viewBox="0 0 140 140"
          aria-hidden="true"
          focusable="false"
        >
          <circle
            className="ring-hairline"
            cx="70"
            cy="70"
            r="60"
          />
          <circle
            className="ring-track"
            cx="70"
            cy="70"
            r={radius}
          />
          <circle
            className="ring-progress"
            cx="70"
            cy="70"
            r={radius}
            strokeDasharray={circumference}
            strokeDashoffset={
              circumference * (1 - fraction)
            }
          />
          <circle
            className="ring-center-point"
            cx="70"
            cy="13"
            r="2.8"
          />
        </svg>

        <div className="ring-gauge-value">
          <strong>{reading}</strong>
          <span>{valid ? unit : ""}</span>
        </div>
      </div>

      <div className="ring-gauge-label">{label}</div>
      {note && (
        <div className="ring-gauge-note">{note}</div>
      )}
    </div>
  );
}

// ORBITAL SYSTEM VISUALIZATION

function OrbitDisplay({
  mode,
  incidents = [],
  apiReady = false,
}) {
  const reviewed = incidents.filter(
    (item) => item.review_status === "reviewed"
  ).length;

  const dismissed = incidents.filter(
    (item) => item.review_status === "dismissed"
  ).length;

  const inspected = reviewed + dismissed;
  const isLab = mode === "experiments";

  return (
    <div
      className="hero-orbit"
      aria-label={
        isLab
          ? "Research visualization with two SMD servers"
          : `${inspected} of ${incidents.length} saved incidents reviewed or dismissed`
      }
    >
      <div className="orbit-layer orbit-layer-a" />
      <div className="orbit-layer orbit-layer-b" />
      <div className="orbit-layer orbit-layer-c" />

      <span className="orbit-node node-a" />
      <span className="orbit-node node-b" />
      <span className="orbit-node node-c" />

      <div className="orbit-center">
        {isLab ? (
          <FlaskConical size={27} />
        ) : (
          <Radar size={28} />
        )}

        <strong>
          {isLab ? "RESEARCH" : "SIGNAL"}
        </strong>

        <span>
          {isLab
            ? "MODEL LAB"
            : apiReady
              ? "API ACTIVE"
              : "API OFFLINE"}
        </span>
      </div>

      <div className="orbit-corner orbit-corner-top">
        <span>AEGIS / 401</span>
        <b>
          {isLab
            ? "02 SERVERS"
            : `${String(incidents.length).padStart(
                2,
                "0"
              )} RECORDS`}
        </b>
      </div>

      <div className="orbit-corner orbit-corner-bottom">
        <span>
          {isLab
            ? "3 METHODS"
            : "REVIEWED OR DISMISSED"}
        </span>
        <b>
          {isLab
            ? "SMD · 32 STEPS"
            : `${inspected} / ${incidents.length}`}
        </b>
      </div>
    </div>
  );
}

// INCIDENT TELEMETRY INSTRUMENTS

function TelemetryInstrumentPanel({ incident }) {
  const points = Array.isArray(incident?.telemetry)
    ? incident.telemetry
    : [];

  const last = points.length
    ? points[points.length - 1]
    : {};

  const confidence =
    typeof incident?.confidence === "number"
      ? incident.confidence * 100
      : null;

  return (
    <section
      className="instrument-panel"
      aria-label="Final telemetry measurements"
    >
      <div className="instrument-title">
        <div>
          <span className="micro-kicker">
            TELEMETRY INSTRUMENTS
          </span>
          <h3>
            System readout<span>.</span>
          </h3>
        </div>

        <span className="instrument-badge">
          <span />
          SAMPLE {String(points.length).padStart(2, "0")} / 32
        </span>
      </div>

      <div className="ring-grid">
        <RingGauge
          label="CPU UTILIZATION"
          value={last.cpu_pct}
          note="Last reading"
          tone="cyan"
        />

        <RingGauge
          label="MEMORY LOAD"
          value={last.memory_pct}
          note="Last reading"
          tone="violet"
        />

        <RingGauge
          label="ERROR RATE"
          value={last.error_rate_pct}
          note="Last reading"
          tone="coral"
        />

        <RingGauge
          label="MODEL SCORE"
          value={confidence}
          note="Not calibrated"
          tone="lime"
          decimals={1}
        />
      </div>

      <p className="instrument-caveat">
        Last reading from the simulated telemetry window.
        Arcs show percentages, not incident thresholds.
        The model score is not a calibrated probability
        of correctness.
      </p>
    </section>
  );
}

// TELEMETRY LINE GRAPH

function LineGraph({
  data,
  field,
  name,
  unit = "",
}) {
  const chartUid = useId().replace(/:/g, "");

  const values = (data || [])
    .map((point) => Number(point[field]))
    .filter(Number.isFinite);

  const last = values.at(-1);
  const min = values.length ? Math.min(...values) : 0;
  const spread = values.length
    ? Math.max(...values) - min || 1
    : 1;

  const positions = values.map((value, index) => {
    const x =
      3 + (index * 294) / Math.max(values.length - 1, 1);
    const y =
      65 - ((value - min) / spread) * 55;

    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return (
    <div className="signal">
      <div className="signal-head">
        <span>{name}</span>
        <b>
          {last == null
            ? "—"
            : `${Math.round(last)}${unit}`}
        </b>
      </div>

      {positions.length > 1 ? (
        <svg
          viewBox="0 0 300 75"
          role="img"
          aria-label={`${name} over 32 time steps`}
        >
          <defs>
            <linearGradient
              id={`trace-${chartUid}`}
              x1="0"
              y1="0"
              x2="1"
              y2="0"
            >
              <stop
                offset="0%"
                stopColor="var(--chart-start)"
              />
              <stop
                offset="100%"
                stopColor="var(--chart-end)"
              />
            </linearGradient>

            <linearGradient
              id={`trace-area-${chartUid}`}
              x1="0"
              y1="0"
              x2="0"
              y2="1"
            >
              <stop
                offset="0%"
                stopColor="var(--chart-start)"
                stopOpacity=".25"
              />
              <stop
                offset="100%"
                stopColor="var(--chart-end)"
                stopOpacity="0"
              />
            </linearGradient>
          </defs>

          <path
            d="M 3 68 H 297"
            fill="none"
            stroke="var(--chart-grid)"
            strokeDasharray="3 5"
          />

          <polygon
            points={`3,75 ${positions.join(" ")} 297,75`}
            fill={`url(#trace-area-${chartUid})`}
          />

          <polyline
            points={positions.join(" ")}
            fill="none"
            stroke={`url(#trace-${chartUid})`}
            strokeWidth="2.6"
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          <circle
            cx={
              positions.length > 0
                ? positions[
                    positions.length - 1
                  ].split(",")[0]
                : 297
            }
            cy={
              positions.length > 0
                ? positions[
                    positions.length - 1
                  ].split(",")[1]
                : 65
            }
            r="3.6"
            fill="var(--chart-end)"
          />
        </svg>
      ) : (
        <p className="small-muted">No data</p>
      )}
    </div>
  );
}

// INCIDENT INVESTIGATION

function IncidentDetail({
  incident,
  onReview,
  reviewing,
}) {
  if (!incident) {
    return (
      <article className="detail-panel surface-panel">
        <div className="section-top">
          <span>03 / INVESTIGATION</span>
          <span>NO SELECTION</span>
        </div>

        <div className="empty-state">
          <Activity size={30} />
          <h3>No incident selected.</h3>
          <p>
            Run a simulation to inspect a telemetry
            window and the detector's response.
          </p>
        </div>
      </article>
    );
  }

  const isNormal =
    incident.predicted_type === "normal";

  return (
    <article className="detail-panel surface-panel">
      <div className="section-top">
        <span>03 / INVESTIGATION</span>
        <span>
          INCIDENT {String(incident.id).padStart(4, "0")}
        </span>
      </div>

      <div className="detail-main">
        <span
          className={`classification ${
            isNormal ? "is-normal" : ""
          }`}
        >
          {isNormal ? "● NORMAL" : "● FLAGGED"}
        </span>

        <h2>
          {displayName(incident.predicted_type)}
          <span className="heading-period">.</span>
        </h2>

        <div className="detail-facts">
          <span>
            DETECTOR
            <b>{modelName(incident.detector)}</b>
          </span>

          <span>
            CONFIDENCE
            <b>{asPercent(incident.confidence)}</b>
          </span>

          <span>
            ACTUAL SCENARIO
            <b>{displayName(incident.known_scenario)}</b>
          </span>
        </div>

        <div className="detail-divider" />

        <TelemetryInstrumentPanel incident={incident} />

        <div className="minor-heading">
          TELEMETRY / 32 READINGS
        </div>

        <div className="signal-grid">
          <LineGraph
            data={incident.telemetry}
            field="cpu_pct"
            name="CPU"
            unit="%"
          />

          <LineGraph
            data={incident.telemetry}
            field="latency_ms"
            name="Latency"
            unit="ms"
          />

          <LineGraph
            data={incident.telemetry}
            field="db_connections"
            name="DB connections"
          />

          <LineGraph
            data={incident.telemetry}
            field="error_rate_pct"
            name="Error rate"
            unit="%"
          />
        </div>

        <div className="minor-heading">
          SIGNALS CONSIDERED
        </div>

        <div className="chip-list">
          {(incident.top_signals || []).map((signal) => (
            <span className="signal-chip" key={signal}>
              {displayName(signal)}
            </span>
          ))}
        </div>

        <div className="minor-heading">
          SUGGESTED CHECKS / HUMAN REVIEW
        </div>

        <ul className="check-list">
          {(incident.suggested_checks || []).map(
            (suggestion) => (
              <li key={suggestion}>
                <Check size={15} />
                {suggestion}
              </li>
            )
          )}
        </ul>
      </div>

      <div className="detail-actions">
        <span>
          STATUS
          <b>{incident.review_status}</b>
        </span>

        <div className="action-pair">
          <button
            type="button"
            className="quiet-button"
            disabled={reviewing}
            onClick={() =>
              onReview(incident.id, "dismissed")
            }
          >
            Dismiss
          </button>

          <button
            type="button"
            className="filled-button"
            disabled={reviewing}
            onClick={() =>
              onReview(incident.id, "reviewed")
            }
          >
            Mark reviewed
            <ArrowUpRight size={16} />
          </button>
        </div>
      </div>
    </article>
  );
}

// OPERATIONS DASHBOARD

function Overview({
  incidents,
  selected,
  selectIncident,
  scenario,
  setScenario,
  health,
  busy,
  simulate,
  review,
  reviewing,
}) {
  const flagged = incidents.filter(
    (incident) => incident.predicted_type !== "normal"
  ).length;

  const reviewed = incidents.filter(
    (incident) => incident.review_status === "reviewed"
  ).length;

  return (
    <>
      <section className="stats-row">
        <Stat
          icon={Activity}
          label="INCIDENTS"
          number={incidents.length}
          foot="Latest 30 records"
        />

        <Stat
          icon={AlertTriangle}
          label="FLAGGED"
          number={flagged}
          foot="Non-normal predictions"
        />

        <Stat
          icon={ShieldCheck}
          label="REVIEWED"
          number={reviewed}
          foot="Human confirmed"
        />

        <Stat
          icon={Cpu}
          label="DETECTION MODE"
          number={
            health?.model?.default_detector === "ml"
              ? "NEURAL"
              : "RULES"
          }
          foot={
            health?.model?.checkpoint_present
              ? "Checkpoint available"
              : "Rule-based fallback"
          }
        />
      </section>

      <div
        className="operations-legend"
        aria-label="Research system status"
      >
        <div className="legend-item">
          <span className="legend-led led-cyan" />
          <b>LOCAL INFERENCE</b>
          <small>Neural model or rules fallback</small>
        </div>

        <div className="legend-item">
          <span className="legend-led led-violet" />
          <b>32 STEP WINDOWS</b>
          <small>Six simulated telemetry features</small>
        </div>

        <div className="legend-item">
          <span className="legend-led led-lime" />
          <b>HUMAN IN CONTROL</b>
          <small>Review never changes infrastructure</small>
        </div>
      </div>

      <section className="work-grid">
        <div className="work-left">
          <div className="control-panel">
            <div className="section-top">
              <span>01 / TEST THE SYSTEM</span>
              <span>LOCAL SIMULATOR ↗</span>
            </div>

            <div className="control-content">
              <h2>
                Start with
                <br />
                a signal<span>.</span>
              </h2>

              <p>
                Generate a labeled telemetry window
                and send it through the incident
                detection pipeline.
              </p>

              <label htmlFor="scenario">
                SIMULATION TYPE
              </label>

              <select
                id="scenario"
                value={scenario}
                onChange={(event) =>
                  setScenario(event.target.value)
                }
              >
                {SCENARIOS.map((item) => (
                  <option
                    key={item.id}
                    value={item.id}
                  >
                    {item.name}
                  </option>
                ))}
              </select>

              <button
                type="button"
                className="run-button"
                onClick={simulate}
                disabled={!health || busy}
              >
                <span>
                  {busy
                    ? "RUNNING..."
                    : "RUN SIMULATION"}
                </span>

                <Play
                  size={17}
                  fill="currentColor"
                />
              </button>
            </div>

            <div className="control-footer">
              SIMULATED DATA ONLY
              <span>NO LIVE SYSTEM CHANGES</span>
            </div>
          </div>

          <div className="feed-panel surface-panel">
            <div className="section-top">
              <span>02 / RECENT INCIDENTS</span>
              <span>{incidents.length} ENTRIES</span>
            </div>

            <div className="feed-list">
              {!incidents.length && (
                <div className="feed-empty">
                  No incidents recorded. Run a
                  simulation above.
                </div>
              )}

              {incidents.map((incident) => (
                <button
                  type="button"
                  className={`feed-row ${
                    selected?.id === incident.id
                      ? "feed-active"
                      : ""
                  }`}
                  key={incident.id}
                  onClick={() =>
                    selectIncident(incident.id)
                  }
                >
                  <span
                    className={`feed-dot ${
                      incident.predicted_type === "normal"
                        ? "normal"
                        : "alert"
                    }`}
                  />

                  <span className="feed-copy">
                    <b>
                      {displayName(
                        incident.predicted_type
                      )}
                    </b>

                    <small>
                      #
                      {String(incident.id).padStart(
                        4,
                        "0"
                      )}
                      {" · "}
                      {asTime(incident.created_at)}
                    </small>
                  </span>

                  <span className="feed-status">
                    {incident.review_status}
                  </span>

                  <ChevronRight size={16} />
                </button>
              ))}
            </div>
          </div>
        </div>

        <IncidentDetail
          incident={selected}
          onReview={review}
          reviewing={reviewing}
        />
      </section>
    </>
  );
}

// MODEL COMPARISON

function ScoreBar({
  label,
  score,
  baseline = false,
}) {
  const width = Math.max(
    0,
    Math.min(100, (score || 0) * 100)
  );

  return (
    <div className="score-row">
      <div className="score-label">
        <span>{label}</span>
        <b>{asPercent(score)}</b>
      </div>

      <div className="score-track">
        <div
          className={`score-fill ${
            baseline ? "score-baseline" : ""
          }`}
          style={{ width: `${width}%` }}
        />
      </div>
    </div>
  );
}

function Matrix({ metrics }) {
  const labels = metrics?.class_order || [];
  const matrix = metrics?.confusion_matrix || [];

  if (!labels.length || !matrix.length) {
    return (
      <p className="small-muted">
        No confusion matrix recorded.
      </p>
    );
  }

  return (
    <div className="table-scroll">
      <table className="matrix-table">
        <thead>
          <tr>
            <th>ACTUAL / PREDICTED</th>
            {labels.map((label) => (
              <th key={label}>
                {displayName(label)}
              </th>
            ))}
          </tr>
        </thead>

        <tbody>
          {labels.map((label, i) => (
            <tr key={label}>
              <th>{displayName(label)}</th>
              {(matrix[i] || []).map((value, j) => (
                <td
                  key={j}
                  className={
                    i === j ? "matrix-hit" : ""
                  }
                >
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// SYNTHETIC MODEL LAB

function Experiments({
  data,
  loading,
  error,
  refresh,
  setName,
  setSet,
  name,
  testSet,
}) {
  const records = data?.models || [];

  const usable = records.filter(
    (record) => record[testSet]?.model_metrics
  );

  const baseline =
    usable[0]?.[testSet]?.rule_baseline_metrics;

  const current =
    usable.find((record) => record.name === name) ||
    usable[0];

  const currentMetrics =
    current?.[testSet]?.model_metrics;

  const best = [...usable].sort(
    (a, b) =>
      b[testSet].model_metrics.macro_f1 -
      a[testSet].model_metrics.macro_f1
  )[0];

  return (
    <>
      <SmdComparison />

      <div className="lab-toolbar">
        <div
          className="switcher"
          role="group"
          aria-label="Evaluation dataset"
        >
          <button
            type="button"
            className={
              testSet === "test" ? "selected" : ""
            }
            onClick={() => setSet("test")}
          >
            Original test
          </button>

          <button
            type="button"
            className={
              testSet === "shifted" ? "selected" : ""
            }
            onClick={() => setSet("shifted")}
          >
            Shifted workload
          </button>
        </div>

        <button
          type="button"
          className="text-button"
          onClick={refresh}
          disabled={loading}
        >
          <RefreshCw size={15} />
          Refresh results
        </button>
      </div>

      {error && (
        <div className="feedback feedback-error">
          <AlertTriangle size={17} />
          {error}
        </div>
      )}

      {loading && (
        <div className="loading-panel">
          Loading experiment results...
        </div>
      )}

      {!loading && !error && !usable.length && (
        <div className="loading-panel">
          No saved experiments for this dataset.
          Run the training and stress-test scripts.
        </div>
      )}

      {!loading && !error && !!usable.length && (
        <>
          <section
            className="research-rings-panel surface-panel"
            aria-label="Synthetic model F1 comparison"
          >
            <div className="section-top">
              <span>
                EXPERIMENTAL SCORE INSTRUMENTS
              </span>
              <span>
                {testSet === "shifted"
                  ? "SHIFTED CONDITIONS"
                  : "ORIGINAL TEST"}
              </span>
            </div>

            <div className="research-ring-body">
              <div className="research-ring-copy">
                <span className="micro-kicker">
                  CONTROLLED COMPARISON
                </span>

                <h3>
                  Performance
                  <br />
                  <em>under pressure.</em>
                </h3>

                <p>
                  The same evaluation split is used
                  for each detector. Each ring shows
                  measured macro F1, not a probability
                  or confidence score.
                </p>
              </div>

              <div className="research-ring-metrics">
                <RingGauge
                  label="MLP"
                  value={
                    (
                      usable.find(
                        (r) => r.name === "mlp"
                      )?.[testSet]?.model_metrics
                        ?.macro_f1 ?? NaN
                    ) * 100
                  }
                  note="Macro F1"
                  decimals={1}
                  tone="cyan"
                />

                <RingGauge
                  label="1D CNN"
                  value={
                    (
                      usable.find(
                        (r) => r.name === "1d_cnn"
                      )?.[testSet]?.model_metrics
                        ?.macro_f1 ?? NaN
                    ) * 100
                  }
                  note="Macro F1"
                  decimals={1}
                  tone="violet"
                />

                <RingGauge
                  label="RULES"
                  value={
                    (baseline?.macro_f1 ?? NaN) * 100
                  }
                  note="Macro F1"
                  decimals={1}
                  tone="lime"
                />
              </div>
            </div>
          </section>

          <section className="stats-row lab-stats">
            <Stat
              icon={FlaskConical}
              label="MODEL RUNS"
              number={usable.length}
              foot="Trained neural networks"
            />

            <Stat
              icon={BarChart3}
              label="BEST MODEL F1"
              number={asPercent(
                best?.[testSet]?.model_metrics?.macro_f1
              )}
              foot={modelName(best?.name)}
            />

            <Stat
              icon={ShieldCheck}
              label="RULE BASELINE"
              number={asPercent(
                baseline?.macro_f1
              )}
              foot="Identical evaluation set"
            />

            <Stat
              icon={AlertTriangle}
              label="MODEL FALSE ALARMS"
              number={asPercent(
                currentMetrics?.normal_false_alarm_rate
              )}
              foot={`${modelName(
                current?.name
              )} · normal runs`}
            />
          </section>

          <section className="lab-grid">
            <article className="surface-panel score-panel">
              <div className="section-top">
                <span>
                  01 / MODEL PERFORMANCE
                </span>
                <span>MACRO-F1 ↑</span>
              </div>

              <div className="panel-inner">
                <h2>
                  What holds
                  <br />
                  under pressure
                  <span className="heading-period">
                    .
                  </span>
                </h2>

                <p className="panel-description">
                  Higher F1 is better. Compare
                  the learned models with fixed
                  monitoring rules.
                </p>

                <div className="scores">
                  {usable.map((record) => (
                    <ScoreBar
                      key={record.name}
                      label={modelName(record.name)}
                      score={
                        record[testSet]
                          .model_metrics.macro_f1
                      }
                    />
                  ))}

                  <div className="score-separator" />

                  <ScoreBar
                    label="RULE-BASED"
                    score={baseline?.macro_f1}
                    baseline
                  />
                </div>
              </div>
            </article>

            <article className="research-card">
              <div className="section-top">
                <span>02 / RESEARCH NOTE</span>
                <span>IMPORTANT</span>
              </div>

              <div className="research-content">
                <div className="research-icon">
                  <FlaskConical size={28} />
                </div>

                <h2>
                  Perfect scores
                  <br />
                  can mislead<span>.</span>
                </h2>

                <p>
                  {testSet === "shifted"
                    ? "The shifted workload changes the simulator's conditions. Here, the rule-based baseline outperforms both trained neural networks."
                    : "The original holdout contains synthetic patterns similar to training. Strong scores here do not prove the model works on real servers."}
                </p>

                <div className="research-bottom">
                  SYNTHETIC EXPERIMENT
                  <ArrowUpRight size={17} />
                </div>
              </div>
            </article>
          </section>

          <article className="surface-panel results-panel">
            <div className="section-top">
              <span>03 / DETAILED COMPARISON</span>
              <span>
                {testSet === "shifted"
                  ? "SHIFTED PROFILE"
                  : "ORIGINAL PROFILE"}
              </span>
            </div>

            <div className="table-scroll">
              <table className="results-table">
                <thead>
                  <tr>
                    <th>DETECTOR</th>
                    <th>ACCURACY</th>
                    <th>PRECISION</th>
                    <th>RECALL</th>
                    <th>MACRO-F1</th>
                    <th>FALSE ALARMS</th>
                  </tr>
                </thead>

                <tbody>
                  {usable.map((record) => {
                    const m =
                      record[testSet].model_metrics;

                    return (
                      <tr key={record.name}>
                        <th>
                          {modelName(record.name)}
                        </th>

                        <td>{asPercent(m.accuracy)}</td>

                        <td>
                          {asPercent(m.macro_precision)}
                        </td>

                        <td>
                          {asPercent(m.macro_recall)}
                        </td>

                        <td>
                          <b>{asPercent(m.macro_f1)}</b>
                        </td>

                        <td>
                          {asPercent(
                            m.normal_false_alarm_rate
                          )}
                        </td>
                      </tr>
                    );
                  })}

                  {baseline && (
                    <tr className="baseline-row">
                      <th>Rules baseline</th>
                      <td>
                        {asPercent(baseline.accuracy)}
                      </td>
                      <td>
                        {asPercent(
                          baseline.macro_precision
                        )}
                      </td>
                      <td>
                        {asPercent(
                          baseline.macro_recall
                        )}
                      </td>
                      <td>
                        <b>
                          {asPercent(baseline.macro_f1)}
                        </b>
                      </td>
                      <td>
                        {asPercent(
                          baseline.normal_false_alarm_rate
                        )}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </article>

          <article className="surface-panel matrix-panel">
            <div className="section-top">
              <span>04 / CONFUSION MATRIX</span>

              <label className="model-select">
                MODEL
                <select
                  value={current?.name || ""}
                  onChange={(event) =>
                    setName(event.target.value)
                  }
                >
                  {usable.map((record) => (
                    <option
                      value={record.name}
                      key={record.name}
                    >
                      {modelName(record.name)}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="panel-inner">
              <p className="panel-description">
                Rows are actual failure classes;
                columns are predictions. Diagonal
                cells show correct classifications.
              </p>

              <Matrix metrics={currentMetrics} />
            </div>
          </article>

          <p className="footnote">
            All model scores shown in this comparison
            come from synthetic data. They are not
            evidence of production monitoring accuracy.
          </p>
        </>
      )}
    </>
  );
}

// MAIN APPLICATION

export default function App() {
  const [page, setPage] = useState("overview");
  const [incidents, setIncidents] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [scenario, setScenario] =
    useState("database_exhaustion");
  const [health, setHealth] = useState(null);
  const [busy, setBusy] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [experimentLoading, setExperimentLoading] =
    useState(false);
  const [experimentError, setExperimentError] =
    useState("");
  const [testSet, setTestSet] = useState("shifted");
  const [matrixModel, setMatrixModel] = useState("mlp");

  // Load incident history and backend status.

  const refresh = useCallback(async (preferredId) => {
    const [records, status] = await Promise.all([
      api("/api/incidents"),
      api("/api/health"),
    ]);

    setIncidents(records);
    setHealth(status);

    setSelectedId((previous) => {
      if (
        preferredId != null &&
        records.some(
          (record) => record.id === preferredId
        )
      ) {
        return preferredId;
      }

      if (
        records.some(
          (record) => record.id === previous
        )
      ) {
        return previous;
      }

      return records[0]?.id ?? null;
    });
  }, []);

  // Read saved synthetic experiment results.

  const refreshExperiments = useCallback(async () => {
    setExperimentLoading(true);
    setExperimentError("");

    try {
      const data = await api("/api/experiments");
      setExperiments(data);
    } catch (error) {
      setExperimentError(error.message);
    } finally {
      setExperimentLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh().catch((error) =>
      setFeedback({
        type: "error",
        text: error.message,
      })
    );
  }, [refresh]);

  useEffect(() => {
    if (page === "experiments" && !experiments) {
      refreshExperiments();
    }
  }, [page, experiments, refreshExperiments]);

  const selected =
    incidents.find(
      (incident) => incident.id === selectedId
    ) ||
    incidents[0] ||
    null;

  // Generate and save a simulated incident.

  async function simulate() {
    setBusy(true);
    setFeedback(null);

    try {
      const result = await api(
        "/api/demo/incidents",
        {
          method: "POST",
          body: JSON.stringify({ scenario }),
        }
      );

      await refresh(result.incident?.id);

      setFeedback({
        type: "success",
        text: `Synthetic ${displayName(
          scenario
        ).toLowerCase()} run created. Predicted: ${displayName(
          result.label
        )}.`,
      });
    } catch (error) {
      setFeedback({
        type: "error",
        text: error.message,
      });
    } finally {
      setBusy(false);
    }
  }

  // Update and persist an incident review decision.

  async function review(id, status) {
    setReviewing(true);
    setFeedback(null);

    try {
      await api(
        `/api/incidents/${id}/review`,
        {
          method: "PATCH",
          body: JSON.stringify({
            review_status: status,
          }),
        }
      );

      await refresh(id);

      setFeedback({
        type: "success",
        text: `Incident #${id} marked ${status}.`,
      });
    } catch (error) {
      setFeedback({
        type: "error",
        text: error.message,
      });
    } finally {
      setReviewing(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <Wordmark />

        <div className="sidebar-section">
          WORKSPACE / 01
        </div>

        <nav
          className="main-nav"
          aria-label="Main navigation"
        >
          <button
            type="button"
            className={
              page === "overview"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={() => setPage("overview")}
          >
            <Activity size={18} />
            Operations
            <ArrowUpRight
              className="nav-arrow"
              size={16}
            />
          </button>

          <button
            type="button"
            className={
              page === "experiments"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={() => setPage("experiments")}
          >
            <FlaskConical size={18} />
            Model lab
            <ArrowUpRight
              className="nav-arrow"
              size={16}
            />
          </button>
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-card">
          <span className="side-label">
            RESEARCH BUILD / 0.1
          </span>

          <p>
            Made to question the prediction,
            not just display it.
          </p>

          <span className="prototype-chip">
            <span />
            SYNTHETIC DATA
          </span>
        </div>

        <div className="sidebar-bottom">
          <span>AEGIS / CMPE 401</span>
          <span>© 2026</span>
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            AEGIS <span>/</span>
            {page === "overview"
              ? "OPERATIONS"
              : "MODEL LAB"}
          </div>

          <div className="top-actions">
            <span
              className={`connection ${
                health ? "online" : "offline"
              }`}
            >
              <span />
              API {health ? "CONNECTED" : "OFFLINE"}
            </span>

            <button
              type="button"
              title="Refresh page data"
              aria-label="Refresh page data"
              className="refresh-icon"
              onClick={() => {
                if (page === "overview") {
                  refresh().catch((error) =>
                    setFeedback({
                      type: "error",
                      text: error.message,
                    })
                  );
                } else {
                  refreshExperiments();
                }
              }}
            >
              <RefreshCw size={17} />
            </button>
          </div>
        </header>

        <div className="page-body">
          <div className="hero">
            <div className="hero-top">
              <span>
                {page === "overview"
                  ? "01 / OPERATIONS"
                  : "02 / MODEL RESEARCH"}
              </span>

              <span>
                INTELLIGENCE, WITH EVIDENCE.
              </span>
            </div>

            <div className="hero-content">
              <div>
                <h1>
                  {page === "overview" ? (
                    <>
                      Make incidents
                      <br />
                      <em>make sense.</em>
                    </>
                  ) : (
                    <>
                      Test the model.
                      <br />
                      <em>Trust the evidence.</em>
                    </>
                  )}
                </h1>

                <p>
                  {page === "overview"
                    ? "An engineering command centre for simulated infrastructure incidents, telemetry evidence, and human review."
                    : "A research workbench for the evidence behind anomaly detection and the limits of generalization."}
                </p>

                <div className="hero-tags">
                  <span>
                    <Network size={13} />
                    REACT + FASTAPI
                  </span>
                  <span>
                    <Database size={13} />
                    SQLITE
                  </span>
                  <span>
                    <Gauge size={13} />
                    PYTORCH
                  </span>
                </div>
              </div>

              <OrbitDisplay
                mode={page}
                incidents={incidents}
                apiReady={!!health}
              />
            </div>
          </div>

          {feedback && page === "overview" && (
            <div
              role="status"
              className={`feedback ${
                feedback.type === "error"
                  ? "feedback-error"
                  : "feedback-success"
              }`}
            >
              <span>
                {feedback.type === "error" ? (
                  <AlertTriangle size={17} />
                ) : (
                  <Check size={17} />
                )}
              </span>

              {feedback.text}

              <button
                type="button"
                aria-label="Dismiss message"
                onClick={() => setFeedback(null)}
              >
                <X size={16} />
              </button>
            </div>
          )}

          {page === "overview" ? (
            <Overview
              incidents={incidents}
              selected={selected}
              selectIncident={setSelectedId}
              scenario={scenario}
              setScenario={setScenario}
              health={health}
              busy={busy}
              simulate={simulate}
              review={review}
              reviewing={reviewing}
            />
          ) : (
            <Experiments
              data={experiments}
              loading={experimentLoading}
              error={experimentError}
              refresh={refreshExperiments}
              name={matrixModel}
              setName={setMatrixModel}
              testSet={testSet}
              setSet={setTestSet}
            />
          )}

          <footer className="page-footer">
            <span>
              AEGIS — INCIDENT INTELLIGENCE
            </span>

            <span>
              RESEARCH PROTOTYPE · NO AUTOMATED REMEDIATION
            </span>

            <span>
              BUILT WITH FASTAPI / PYTORCH / REACT
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}
