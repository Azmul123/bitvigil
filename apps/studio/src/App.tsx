import { useEffect, useState } from "react";
import {
  ExperimentDetail,
  ExperimentSummaryRow,
  FP32Inspection,
  ModelSpec,
  fetchExperimentDetail,
  fetchExperiments,
  fetchModels,
  inspectFp32,
} from "./api";

type Tab = "overview" | "models" | "inspector";

export function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummaryRow[]>([]);
  const [selected, setSelected] = useState<ExperimentDetail | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const [fpVal, setFpVal] = useState("1.0");
  const [fpBit, setFpBit] = useState("30");
  const [fpResult, setFpResult] = useState<FP32Inspection | null>(null);
  const [fpError, setFpError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchModels(), fetchExperiments()])
      .then(([m, e]) => {
        setModels(m);
        setExperiments(e);
        setApiError(null);
      })
      .catch((err: unknown) => {
        setApiError(err instanceof Error ? err.message : "Could not reach BitVigil API.");
      });
  }, []);

  async function handleSelectExperiment(id: string) {
    try {
      const detail = await fetchExperimentDetail(id);
      setSelected(detail);
      setApiError(null);
    } catch (err: unknown) {
      setApiError(err instanceof Error ? err.message : "Failed to load experiment.");
    }
  }

  async function handleInspect(e: React.FormEvent) {
    e.preventDefault();
    setFpError(null);
    const trimmed = fpVal.trim();
    const parsedVal = Number(trimmed);
    const parsedBit = Number(fpBit);
    if (!trimmed || !Number.isFinite(parsedVal)) {
      setFpError("Please enter a valid finite FP32 number (e.g., 1.0, -3.5, 0.0).");
      setFpResult(null);
      return;
    }
    if (!Number.isInteger(parsedBit) || parsedBit < 0 || parsedBit > 31) {
      setFpError("Bit index must be an integer between 0 and 31.");
      setFpResult(null);
      return;
    }
    try {
      const res = await inspectFp32(parsedVal, parsedBit);
      setFpResult(res);
    } catch (err: unknown) {
      setFpError(err instanceof Error ? err.message : "Inspection error");
      setFpResult(null);
    }
  }

  return (
    <div className="shell">
      <header className="header">
        <div>
          <h1>BitVigil Studio</h1>
          <p className="subtitle">
            Software-simulated AI reliability workbench — not safety certification
          </p>
        </div>
        <nav className="nav" aria-label="Primary navigation">
          <button
            className={tab === "overview" ? "active" : ""}
            onClick={() => setTab("overview")}
          >
            Overview &amp; Campaigns
          </button>
          <button className={tab === "models" ? "active" : ""} onClick={() => setTab("models")}>
            Models
          </button>
          <button
            className={tab === "inspector" ? "active" : ""}
            onClick={() => setTab("inspector")}
          >
            FP32 Bit Inspector
          </button>
        </nav>
      </header>

      <main className="main">
        {apiError && (
          <div className="banner error" role="alert">
            API unavailable: {apiError}. Start it with <code>bitvigil api serve</code>.
          </div>
        )}

        {tab === "overview" && (
          <section>
            <h2>Campaign Runs</h2>
            {experiments.length === 0 ? (
              <p className="empty">
                No completed campaigns indexed yet. Run <code>bitvigil campaign run</code> to
                generate real experiment data.
              </p>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Campaign ID</th>
                    <th>Status</th>
                    <th>Model</th>
                    <th>Strategy</th>
                    <th>Trials</th>
                    <th>Baseline Acc</th>
                    <th>Mean Δ Acc</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.map((row) => (
                    <tr key={row.experiment_id}>
                      <td>
                        <button
                          className="link-btn"
                          onClick={() => handleSelectExperiment(row.experiment_id)}
                        >
                          {row.experiment_id}
                        </button>
                      </td>
                      <td>{row.status}</td>
                      <td>{row.model_id}</td>
                      <td>{row.strategy}</td>
                      <td>
                        {row.completed_trials}/{row.total_trials_planned}
                      </td>
                      <td>{row.baseline_accuracy?.toFixed(4) ?? "—"}</td>
                      <td>{row.mean_degradation?.toFixed(4) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            {selected && (
              <div className="card">
                <div className="card-header">
                  <h3>{selected.summary.campaign_id}</h3>
                  <a
                    className="download-link"
                    href={`/api/v1/experiments/${encodeURIComponent(selected.summary.campaign_id)}/passport`}
                    download={`${selected.summary.campaign_id}-passport.json`}
                  >
                    Download Passport JSON
                  </a>
                </div>
                <p>
                  <strong>Model SHA-256:</strong> <code>{selected.model_manifest.model_sha256}</code>{" "}
                  (original unchanged: {String(selected.summary.original_model_unchanged)})
                </p>
                <p>
                  <strong>Failure rate:</strong> {selected.summary.summary.failure_rate.note}
                </p>
                <p>
                  <strong>Sampling scope:</strong> {selected.summary.summary.sampling_label} |{" "}
                  <strong>Baseline acc:</strong> {selected.baseline.accuracy.toFixed(4)}
                </p>
                {selected.summary.summary.layer_summaries.length > 0 && (
                  <table className="table compact">
                    <thead>
                      <tr>
                        <th>Layer Tensor</th>
                        <th>Trials</th>
                        <th>Mean Δ Acc</th>
                        <th>Failures</th>
                        <th>Non-Finite</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selected.summary.summary.layer_summaries.map((layer) => (
                        <tr key={layer.tensor_name}>
                          <td>
                            <code>{layer.tensor_name}</code>
                          </td>
                          <td>{layer.trial_count}</td>
                          <td>{layer.degradation_stats.mean?.toFixed(4) ?? "—"}</td>
                          <td>{layer.failure_count}</td>
                          <td>{layer.non_finite_trial_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {selected.summary.summary.warnings.length > 0 && (
                  <ul className="warnings">
                    {selected.summary.summary.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </section>
        )}

        {tab === "models" && (
          <section>
            <h2>Registered Pretrained Models</h2>
            <div className="card-grid">
              {models.map((m) => (
                <div className="card" key={m.name}>
                  <h3>{m.name}</h3>
                  <p>
                    <strong>Weights:</strong> {m.weights_id}
                  </p>
                  <p>
                    <strong>Classes:</strong> {m.num_classes} | <strong>Size:</strong> ~
                    {m.approx_weights_mb} MB
                  </p>
                  <p>
                    <strong>Preprocessing:</strong> Resize {m.resize_size} → Crop {m.crop_size}
                  </p>
                  <p className="muted">{m.license_notes}</p>
                </div>
              ))}
            </div>
          </section>
        )}

        {tab === "inspector" && (
          <section>
            <h2>IEEE 754 binary32 Bit Inspector</h2>
            <form className="form" onSubmit={handleInspect}>
              <label>
                FP32 Value
                <input
                  type="text"
                  value={fpVal}
                  onChange={(e) => setFpVal(e.target.value)}
                  required
                />
              </label>
              <label>
                Bit Index (0–31)
                <input
                  type="number"
                  min={0}
                  max={31}
                  value={fpBit}
                  onChange={(e) => setFpBit(e.target.value)}
                  required
                />
              </label>
              <button type="submit">Inspect Flip</button>
            </form>
            {fpError && <div className="banner error">{fpError}</div>}
            {fpResult && (
              <div className="card">
                <p>
                  <strong>Field:</strong> {fpResult.bit_field} (bit {fpResult.bit_index}:{" "}
                  {fpResult.bit_before} → {fpResult.bit_after})
                </p>
                <p>
                  <strong>Hex:</strong> <code>{fpResult.before_hex}</code> →{" "}
                  <code>{fpResult.after_hex}</code>
                </p>
                <p>
                  <strong>Class:</strong> {fpResult.before_class} → {fpResult.after_class}
                </p>
                <p>
                  <strong>Value:</strong> {String(fpResult.before_value)} →{" "}
                  {fpResult.after_value === null ? "non-finite" : String(fpResult.after_value)}
                </p>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
