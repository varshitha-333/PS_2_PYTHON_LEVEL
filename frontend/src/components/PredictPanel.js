import React, { useEffect, useState } from "react";
import Section from "./Section";

function PredictPanel({ columns, onPredict, prediction, latestVersion }) {
  const [values, setValues] = useState({});
  const [lowMemory, setLowMemory] = useState(true);
  const [expectedVersion, setExpectedVersion] = useState(latestVersion || "");

  useEffect(() => {
    const cachedColumns = JSON.parse(localStorage.getItem("level2-predict-columns") || "[]");
    const sourceColumns = cachedColumns.length >= columns.length ? cachedColumns : columns;

    const draft = {};
    sourceColumns.forEach((column) => {
      draft[column] = values[column] || "";
    });

    setValues(draft);
    localStorage.setItem("level2-predict-columns", JSON.stringify(sourceColumns));
  }, [columns]);

  useEffect(() => {
    if (!expectedVersion) {
      setExpectedVersion(latestVersion || "");
    }
  }, [latestVersion, expectedVersion]);

  const submit = async (event) => {
    event.preventDefault();

    const payload = { ...values };
    const activeColumns = Object.keys(values);

    if (lowMemory && activeColumns.length > 3) {
      delete payload[activeColumns[activeColumns.length - 1]];
    }

    await onPredict(payload, { lowMemory, expectedVersion });
  };

  const renderedColumns = Object.keys(values);

  return (
    <Section
      title="4. Prediction"
      footer="Prediction can become inconsistent under stale schema/version state and low-memory payload shaping."
    >
      {renderedColumns.length ? (
        <form onSubmit={submit}>
          <div style={{ marginBottom: 12 }}>
            <label>
              <input
                type="checkbox"
                checked={lowMemory}
                onChange={(event) => setLowMemory(event.target.checked)}
              />
              Use low-memory inference
            </label>
          </div>

          <div style={{ marginBottom: 12 }}>
            <label>
              Expected active version
              <br />
              <input
                type="text"
                value={expectedVersion}
                onChange={(event) => setExpectedVersion(event.target.value)}
              />
            </label>
          </div>

          {renderedColumns.map((column) => (
            <div key={column} style={{ marginBottom: 12 }}>
              <label style={{ display: "block", marginBottom: 4 }}>{column}</label>
              <input
                type="text"
                value={values[column] || ""}
                onChange={(event) =>
                  setValues((current) => ({
                    ...current,
                    [column]: event.target.value,
                  }))
                }
                style={{ width: "100%", maxWidth: 360 }}
              />
            </div>
          ))}

          <button type="submit">Predict Label</button>
        </form>
      ) : (
        <p>Upload and train a dataset to configure the prediction form.</p>
      )}

      <p style={{ marginBottom: 0 }}>
        Prediction output: <strong>{prediction || "none yet"}</strong>
      </p>
    </Section>
  );
}

export default PredictPanel;
