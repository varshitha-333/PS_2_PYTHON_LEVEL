import React from "react";

const sectionStyle = {
  border: "1px solid #cbd5e1",
  borderRadius: 10,
  padding: 18,
  marginBottom: 16,
  backgroundColor: "#f8fafc",
};

function Section({ title, children, footer }) {
  return (
    <section style={sectionStyle}>
      <h2 style={{ marginTop: 0 }}>{title}</h2>
      <div>{children}</div>
      {footer ? <p style={{ marginBottom: 0, color: "#475569" }}>{footer}</p> : null}
    </section>
  );
}

export default Section;
