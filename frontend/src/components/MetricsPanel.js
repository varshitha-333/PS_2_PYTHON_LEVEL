import React from "react";
import Section from "./Section";

function MetricsPanel({ metrics, versionInfo }) {
  const recentVersions = versionInfo?.versions || [];

  return (
    <Section
      title="3. Metrics And Versions"
      footer="This panel mixes live API values with cached values and may not match the model used for prediction."
    >
      <p>
        Accuracy: <strong>{metrics?.accuracy ?? "not trained"}</strong>
      </p>
      <p>
        Training version: <strong>{metrics?.version ?? "none"}</strong>
      </p>
      <p>
        Active pointer version: <strong>{metrics?.latestPointerVersion ?? versionInfo?.latestPointerVersion ?? "none"}</strong>
      </p>
      <p>
        Persisted from version: <strong>{metrics?.persistedFromVersion ?? "unknown"}</strong>
      </p>
      <p>
        Duplicate rows: <strong>{metrics?.duplicateRows ?? 0}</strong>
      </p>
      <p>
        Wrong labels: <strong>{metrics?.wrongLabelCount ?? 0}</strong>
      </p>
      <p>
        Imbalance ratio: <strong>{metrics?.imbalanceRatio ?? "unknown"}</strong>
      </p>
      <p>
        Schema drift detected: <strong>{String(metrics?.detectedSchemaDrift ?? false)}</strong>
      </p>
      <p>
        Best params: <strong>{metrics?.bestParams ? JSON.stringify(metrics.bestParams) : "none"}</strong>
      </p>
      <p>
        Class distribution:{" "}
        <strong>{metrics?.classDistribution ? JSON.stringify(metrics.classDistribution) : "none"}</strong>
      </p>
      <p>
        Registry size: <strong>{metrics?.registrySize ?? recentVersions.length}</strong>
      </p>
      <p>{metrics?.note || "No metrics available yet."}</p>

      {recentVersions.length ? (
        <div style={{ marginTop: 12 }}>
          <strong>Recent versions</strong>
          {recentVersions.slice().reverse().map((version) => (
            <div key={version.version} style={{ marginTop: 6 }}>
              v{version.version} | run `{version.runId}` | persisted from v{version.persistedFromVersion}
            </div>
          ))}
        </div>
      ) : null}
    </Section>
  );
}

export default MetricsPanel;
