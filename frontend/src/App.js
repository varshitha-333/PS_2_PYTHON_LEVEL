import React, { useEffect, useMemo, useState } from "react";
import MetricsPanel from "./components/MetricsPanel";
import PredictPanel from "./components/PredictPanel";
import Section from "./components/Section";
import UploadPanel from "./components/UploadPanel";

const API_BASE = "http://127.0.0.1:5001";

const pageStyle = {
  maxWidth: 1020,
  margin: "0 auto",
  padding: "24px 16px 48px",
  fontFamily: "Arial, sans-serif",
  color: "#0f172a",
};

const formRowStyle = {
  display: "flex",
  gap: 16,
  flexWrap: "wrap",
  marginBottom: 12,
};

function App() {
  const [datasetInfo, setDatasetInfo] = useState({
    columns: [],
    featureColumns: [],
    labelColumn: null,
    preview: [],
    rows: 0,
    duplicateRows: 0,
    dirtyLabelCount: 0,
  });
  const [metrics, setMetrics] = useState(() => {
    const cached = localStorage.getItem("level2-metrics");
    return cached ? JSON.parse(cached) : null;
  });
  const [versionInfo, setVersionInfo] = useState(() => {
    const cached = localStorage.getItem("level2-version-info");
    return cached ? JSON.parse(cached) : { versions: [], latestPointerVersion: null };
  });
  const [prediction, setPrediction] = useState("");
  const [status, setStatus] = useState("Waiting for a CSV upload.");
  const [trainForm, setTrainForm] = useState({
    runId: "lab-run-1",
    enableTuning: true,
    balanceClasses: true,
    lowMemoryInference: true,
  });

  const predictionColumns = useMemo(() => {
    if (datasetInfo.featureColumns?.length) {
      return datasetInfo.featureColumns;
    }

    return metrics?.featureColumns || [];
  }, [datasetInfo.featureColumns, metrics]);

  useEffect(() => {
    const timer = window.setInterval(async () => {
      try {
        const metricsResponse = await fetch(`${API_BASE}/metrics`);
        const metricsData = await metricsResponse.json();
        setMetrics((currentMetrics) => currentMetrics || metricsData);

        const versionsResponse = await fetch(`${API_BASE}/versions`);
        const versionsData = await versionsResponse.json();
        setVersionInfo((currentVersionInfo) => currentVersionInfo || versionsData);
      } catch (error) {
      }
    }, 6000);

    return () => window.clearInterval(timer);
  }, []);

  const handleUpload = async (file) => {
    setStatus("Uploading shared dataset...");

    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${API_BASE}/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    setDatasetInfo(data);
    setStatus(`Loaded preview for ${data.fileName || file.name}.`);
  };

  const handleTrain = async () => {
    setStatus("Running tuning, balancing, versioning, and shared training...");

    const response = await fetch(`${API_BASE}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(trainForm),
    });
    const data = await response.json();

    setMetrics(data);
    localStorage.setItem("level2-metrics", JSON.stringify(data));

    const latestVersions = {
      versions: data.versions || [],
      latestPointerVersion: data.latestPointerVersion,
    };
    setVersionInfo(latestVersions);
    localStorage.setItem("level2-version-info", JSON.stringify(latestVersions));

    setStatus(`Train run ${data.trainingToken} completed with displayed accuracy ${data.accuracy}.`);

    if ((data.version || 0) % 3 === 0) {
      window.setTimeout(() => window.location.reload(), 900);
    }
  };

  const handlePredict = async (values, options) => {
    setStatus("Predicting with the shared low-memory path...");

    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        values,
        lowMemory: options.lowMemory,
        expectedVersion: options.expectedVersion,
      }),
    });
    const data = await response.json();

    setPrediction(data.prediction || data.result || "unknown");
    setStatus(
      data.usedShadow
        ? `Prediction came from a fallback artifact using ${data.scalerSource || "unknown"}.`
        : "Prediction finished."
    );
  };

  return (
    <div style={pageStyle}>
      <h1 style={{ marginBottom: 8 }}>CSV ML Training Platform - Level 2</h1>
      <p style={{ marginTop: 0, marginBottom: 24 }}>
        A harder debugging lab with broken tuning, class balancing, schema drift handling, model versioning,
        shared training state, and low-memory inference.
      </p>

      <UploadPanel datasetInfo={datasetInfo} onUpload={handleUpload} status={status} />

      <Section
        title="2. Training Lab"
        footer="This level looks production-like, but shared training paths can mix older artifacts and stale pointers."
      >
        <div style={formRowStyle}>
          <label>
            Run ID
            <br />
            <input
              type="text"
              value={trainForm.runId}
              onChange={(event) =>
                setTrainForm((current) => ({
                  ...current,
                  runId: event.target.value,
                }))
              }
            />
          </label>
        </div>

        <div style={formRowStyle}>
          <label>
            <input
              type="checkbox"
              checked={trainForm.enableTuning}
              onChange={(event) =>
                setTrainForm((current) => ({
                  ...current,
                  enableTuning: event.target.checked,
                }))
              }
            />
            Enable hyperparameter tuning
          </label>

          <label>
            <input
              type="checkbox"
              checked={trainForm.balanceClasses}
              onChange={(event) =>
                setTrainForm((current) => ({
                  ...current,
                  balanceClasses: event.target.checked,
                }))
              }
            />
            Attempt class balancing
          </label>

          <label>
            <input
              type="checkbox"
              checked={trainForm.lowMemoryInference}
              onChange={(event) =>
                setTrainForm((current) => ({
                  ...current,
                  lowMemoryInference: event.target.checked,
                }))
              }
            />
            Keep low-memory inference path active
          </label>
        </div>

        <button type="button" onClick={handleTrain}>
          Train Advanced Shared Pipeline
        </button>
      </Section>

      <MetricsPanel metrics={metrics} versionInfo={versionInfo} />
      <PredictPanel
        columns={predictionColumns}
        onPredict={handlePredict}
        prediction={prediction}
        latestVersion={versionInfo.latestPointerVersion}
      />
    </div>
  );
}

export default App;
