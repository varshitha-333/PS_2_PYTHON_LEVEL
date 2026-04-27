import React, { useState } from "react";
import Section from "./Section";

function UploadPanel({ datasetInfo, onUpload, status }) {
  const [file, setFile] = useState(null);

  const submit = async (event) => {
    event.preventDefault();
    if (!file) {
      return;
    }

    await onUpload(file);
  };

  return (
    <Section
      title="1. Upload CSV"
      footer={`Status: ${status}`}
    >
      <form onSubmit={submit} style={{ marginBottom: 16 }}>
        <input
          type="file"
          accept=".csv"
          onChange={(event) => setFile(event.target.files?.[0] || null)}
        />
        <button type="submit" style={{ marginLeft: 12 }}>
          Upload Shared CSV
        </button>
      </form>

      <p style={{ marginTop: 0 }}>
        Rows discovered: <strong>{datasetInfo.rows || 0}</strong>
      </p>
      <p>
        Duplicate rows: <strong>{datasetInfo.duplicateRows || 0}</strong>
      </p>
      <p>
        Dirty labels found: <strong>{datasetInfo.dirtyLabelCount || 0}</strong>
      </p>

      {datasetInfo.preview?.length ? (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {datasetInfo.columns?.map((column) => (
                  <th
                    key={column}
                    style={{ textAlign: "left", borderBottom: "1px solid #cbd5e1", paddingBottom: 6 }}
                  >
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {datasetInfo.preview.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {datasetInfo.columns?.map((column) => (
                    <td key={`${rowIndex}-${column}`} style={{ padding: "6px 0" }}>
                      {String(row[column] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </Section>
  );
}

export default UploadPanel;
