
import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  FlaskConical,
  RefreshCw,
} from "lucide-react";

const MACHINES = ["machine-1-1", "machine-1-2"];

const MODELS = [
  { key: "original_autoencoder", label: "Original autoencoder" },
  { key: "robust_autoencoder", label: "Robust autoencoder" },
  { key: "isolation_forest", label: "Isolation Forest" },
];

const pct = (value) =>
  Number.isFinite(value)
    ? `${(value * 100).toFixed(2)}%`
    : "—";

// Self-contained styles. No changes to styles.css needed.
const styles = `
.smdc {
  margin: 24px 0 28px;
  border: 1px solid #353b32;
  background: #151715;
  color: #f2f2ef;
}
.smdc-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 20px 24px;
  border-bottom: 1px solid #353b32;
  color: #aebba5;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .1em;
}
.smdc-head button {
  display: flex;
  align-items: center;
  gap: 8px;
  border: 1px solid #4f6048;
  background: transparent;
  color: #d7edb5;
  padding: 9px 12px;
  font-size: 11px;
}
.smdc-main {
  padding: 28px;
}
.smdc-intro {
  margin-bottom: 24px;
}
.smdc-intro h2 {
  font: 800 clamp(30px,3.5vw,49px)/1.08 Manrope,sans-serif;
  letter-spacing: -.065em;
  margin: 12px 0;
}
.smdc-intro h2 em {
  font-style: normal;
  color: #d7edb5;
}
.smdc-intro p,
.smdc-note {
  font-size: 12px;
  line-height: 1.7;
  color: #a8b2a3;
  max-width: 690px;
  margin: 0;
}
.smdc-eyebrow {
  display: flex;
  align-items: center;
  gap: 8px;
  color: #d7edb5;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .12em;
}
.smdc-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 23px 0;
}
.smdc-tab {
  border: 1px solid #495445;
  color: #abb6a5;
  background: #1c201b;
  padding: 13px 17px;
  text-align: left;
  font-size: 12px;
}
.smdc-tab[aria-pressed="true"] {
  color: #152014;
  background: #d7edb5;
  border-color: #d7edb5;
  font-weight: 800;
}
.smdc-stats {
  display: grid;
  grid-template-columns: repeat(3,minmax(0,1fr));
  gap: 12px;
  margin-bottom: 25px;
}
.smdc-stat {
  border: 1px solid #3d473a;
  background: #1c211b;
  padding: 18px;
  min-width: 0;
}
.smdc-stat span {
  color: #adbaa5;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .08em;
}
.smdc-stat strong {
  display: block;
  font: 800 clamp(25px,3vw,36px)/1.1 Manrope,sans-serif;
  letter-spacing: -.06em;
  margin: 12px 0 8px;
  font-variant-numeric: tabular-nums;
}
.smdc-stat small {
  font-size: 11px;
  line-height: 1.5;
  color: #939f8e;
}
.smdc-section-title {
  font-size: 10px;
  color: #b6c6ac;
  letter-spacing: .12em;
  font-weight: 800;
  margin: 28px 0 15px;
}
.smdc-compare {
  display: grid;
  gap: 16px;
}
.smdc-compare-row {
  display: grid;
  grid-template-columns: 165px minmax(0,1fr) minmax(0,1fr);
  gap: 12px;
  align-items: center;
}
.smdc-model-label {
  font-size: 12px;
  color: #e4e9df;
}
.smdc-bar-wrap {
  min-width: 0;
}
.smdc-bar-label {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin: 0 0 6px;
  color: #aebbac;
  font-size: 10px;
}
.smdc-track {
  height: 12px;
  background: #303a2d;
}
.smdc-fill {
  height: 100%;
  background: #d7edb5;
  max-width: 100%;
}
.smdc-fill.secondary {
  background: #899a86;
}
.smdc-scroll {
  overflow-x: auto;
}
.smdc-table {
  border-collapse: collapse;
  width: 100%;
  min-width: 660px;
  font-size: 12px;
}
.smdc-table th,
.smdc-table td {
  padding: 14px 12px;
  border-bottom: 1px solid #344032;
  text-align: left;
  white-space: nowrap;
}
.smdc-table thead th {
  color: #a5b39e;
  font-size: 10px;
  letter-spacing: .07em;
}
.smdc-table td {
  color: #c6d1be;
  font-variant-numeric: tabular-nums;
}
.smdc-table tbody th {
  font-weight: 650;
}
.smdc-table .smdc-highlight {
  color: #d7edb5;
  font-weight: 800;
}
.smdc-select {
  background: #222a20;
  color: #f2f2ef;
  border: 1px solid #65745e;
  padding: 9px 12px;
  font-size: 12px;
  max-width: 100%;
}
.smdc-matrix-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.smdc-counts {
  display: grid;
  grid-template-columns: repeat(4,minmax(0,1fr));
  gap: 10px;
  margin-top: 14px;
}
.smdc-counts div {
  background: #202720;
  border: 1px solid #394536;
  padding: 16px;
  min-width: 0;
}
.smdc-counts span {
  display: block;
  color: #9faf97;
  font-size: 10px;
  letter-spacing: .06em;
}
.smdc-counts strong {
  display: block;
  margin: 12px 0 4px;
  font: 800 29px Manrope,sans-serif;
  letter-spacing: -.05em;
}
.smdc-counts .smdc-warning {
  color: #f1a497;
}
.smdc-note {
  border-left: 2px solid #d7edb5;
  background: #222b20;
  padding: 15px 18px;
  margin-top: 24px;
  max-width: none;
}
.smdc-status {
  padding: 20px 0;
  color: #d5dfcf;
  font-size: 13px;
}
@media(max-width:850px) {
  .smdc-stats {grid-template-columns:1fr 1fr}
  .smdc-compare-row {grid-template-columns:1fr 1fr}
  .smdc-model-label {grid-column:1/-1}
  .smdc-counts {grid-template-columns:1fr 1fr}
}
@media(max-width:560px) {
  .smdc-main {padding:20px 16px}
  .smdc-stats {grid-template-columns:1fr}
  .smdc-head {padding:16px}
  .smdc-counts strong {font-size:24px}
}
`;

export default function SmdComparison() {
  const [data, setData] = useState(null);
  const [machine, setMachine] = useState(MACHINES[0]);
  const [matrixModel, setMatrixModel] =
    useState("robust_autoencoder");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        "/api/experiments/smd/comparison",
        { cache: "no-store" }
      );

      if (!response.ok) {
        throw new Error(
          `Research API returned HTTP ${response.status}`
        );
      }

      const json = await response.json();

      if (!MACHINES.every((name) => json?.[name]?.models)) {
        throw new Error(
          "The comparison API returned incomplete machine data."
        );
      }

      setData(json);
    } catch (err) {
      setError(err.message || "Could not load SMD results.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const metricsFor = (server, model) =>
    data?.[server]?.models?.[model]?.metrics;

  const metadata = data?.[machine];
  const primary = metadata?.models?.original_autoencoder;

  const testWindows =
    metadata?.test_windows ?? primary?.test_windows;

  const anomalies =
    metadata?.anomalous_test_windows ??
    primary?.anomalous_test_windows;

  const selectedMetrics = metricsFor(machine, matrixModel);
  const matrix = selectedMetrics?.confusion_matrix;

  const validMatrix =
    Array.isArray(matrix) &&
    matrix.length === 2 &&
    matrix.every(
      (row) => Array.isArray(row) && row.length === 2
    );

  return (
    <section
      className="smdc"
      aria-label="SMD real-server model comparison"
    >
      <style>{styles}</style>

      <div className="smdc-head">
        <span>00 / REAL SERVER EVALUATION</span>

        <button
          type="button"
          onClick={refresh}
          disabled={loading}
        >
          <RefreshCw size={15} />
          Refresh results
        </button>
      </div>

      <div className="smdc-main">
        <div className="smdc-intro">
          <div>
            <div className="smdc-eyebrow">
              <FlaskConical size={16} />
              PYTORCH / SMD RESEARCH
            </div>

            <h2>
              Compare the models.
              <br />
              <em>Question the results.</em>
            </h2>

            <p>
              Three anomaly-detection methods evaluated on
              two real servers. Models were trained separately
              for each server, not transferred between machines.
            </p>
          </div>
        </div>

        {loading && (
          <p className="smdc-status">
            Loading saved experiment results...
          </p>
        )}

        {error && (
          <p className="smdc-status" role="alert">
            <AlertTriangle size={16} />
            {error}
          </p>
        )}

        {!loading && !error && data && (
          <>
            <div
              className="smdc-tabs"
              role="group"
              aria-label="Select server"
            >
              {MACHINES.map((name) => (
                <button
                  type="button"
                  key={name}
                  className="smdc-tab"
                  aria-pressed={machine === name}
                  onClick={() => setMachine(name)}
                >
                  {name === "machine-1-1"
                    ? "SERVER 01 / MACHINE 1-1"
                    : "SERVER 02 / MACHINE 1-2"}
                </button>
              ))}
            </div>

            <div className="smdc-stats">
              <div className="smdc-stat">
                <span>TEST WINDOWS</span>
                <strong>{testWindows ?? "—"}</strong>
                <small>
                  Held-out 32-step telemetry windows
                </small>
              </div>

              <div className="smdc-stat">
                <span>LABELED ANOMALIES</span>
                <strong>{anomalies ?? "—"}</strong>
                <small>Binary anomaly labels</small>
              </div>

              <div className="smdc-stat">
                <span>ROBUST AUTOENCODER F1</span>
                <strong>
                  {pct(
                    metricsFor(machine, "robust_autoencoder")
                      ?.f1
                  )}
                </strong>
                <small>
                  Exploratory result, not production performance
                </small>
              </div>
            </div>

            <div className="smdc-section-title">
              01 / F1 SCORES ACROSS BOTH SERVERS
            </div>

            <div className="smdc-compare">
              {MODELS.map(({ key, label }) => (
                <div className="smdc-compare-row" key={key}>
                  <div className="smdc-model-label">
                    {label}
                  </div>

                  {MACHINES.map((server, i) => {
                    const score = metricsFor(server, key)?.f1;

                    return (
                      <div
                        className="smdc-bar-wrap"
                        key={server}
                      >
                        <div className="smdc-bar-label">
                          <span>{server}</span>
                          <b>{pct(score)}</b>
                        </div>

                        <div className="smdc-track">
                          <div
                            className={`smdc-fill ${
                              i ? "secondary" : ""
                            }`}
                            style={{
                              width: `${
                                Math.max(
                                  0,
                                  Math.min(
                                    100,
                                    (score ?? 0) * 100
                                  )
                                )
                              }%`,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>

            <div className="smdc-section-title">
              02 / DETAILED PERFORMANCE — {machine.toUpperCase()}
            </div>

            <div className="smdc-scroll">
              <table className="smdc-table">
                <thead>
                  <tr>
                    <th>MODEL</th>
                    <th>ACCURACY</th>
                    <th>PRECISION</th>
                    <th>RECALL</th>
                    <th>F1</th>
                    <th>FALSE ALARMS</th>
                  </tr>
                </thead>

                <tbody>
                  {MODELS.map(({ key, label }) => {
                    const m = metricsFor(machine, key);

                    return (
                      <tr key={key}>
                        <th>{label}</th>
                        <td>{pct(m?.accuracy)}</td>
                        <td>{pct(m?.precision)}</td>
                        <td>{pct(m?.recall)}</td>
                        <td className="smdc-highlight">
                          {pct(m?.f1)}
                        </td>
                        <td>
                          {pct(m?.normal_false_alarm_rate)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="smdc-matrix-head">
              <div className="smdc-section-title">
                03 / CLASSIFICATION OUTCOMES
              </div>

              <label>
                <span className="smdc-eyebrow">
                  MODEL
                </span>

                <select
                  className="smdc-select"
                  value={matrixModel}
                  onChange={(event) =>
                    setMatrixModel(event.target.value)
                  }
                >
                  {MODELS.map(({ key, label }) => (
                    <option key={key} value={key}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {validMatrix ? (
              <div className="smdc-counts">
                <div>
                  <span>TRUE POSITIVES</span>
                  <strong>{matrix[1][1]}</strong>
                </div>

                <div>
                  <span>FALSE POSITIVES</span>
                  <strong className="smdc-warning">
                    {matrix[0][1]}
                  </strong>
                </div>

                <div>
                  <span>TRUE NEGATIVES</span>
                  <strong>{matrix[0][0]}</strong>
                </div>

                <div>
                  <span>FALSE NEGATIVES</span>
                  <strong className="smdc-warning">
                    {matrix[1][0]}
                  </strong>
                </div>
              </div>
            ) : (
              <p className="smdc-status">
                No confusion matrix available.
              </p>
            )}

            <p className="smdc-note">
              <b>Research limitation:</b> These are offline,
              window-level evaluations on two SMD machines.
              Robust preprocessing was developed after
              examining machine-1-1 test data, so its
              improvement is exploratory. The models were
              retrained per server, not evaluated as
              cross-server transfers. High accuracy alone
              is misleading when anomalies are rare.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
