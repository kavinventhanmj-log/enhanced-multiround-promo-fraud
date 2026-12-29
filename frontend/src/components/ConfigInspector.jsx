function Row({ k, v }) {
  let val;
  if (typeof v === 'boolean') val = v ? 'true' : 'false';
  else if (typeof v === 'object' && v !== null) val = JSON.stringify(v);
  else val = String(v ?? '—');
  return (
    <div className="cfg-row">
      <code className="cfg-key">{k}</code>
      <span className="cfg-val">{val}</span>
    </div>
  );
}

function Section({ title, obj }) {
  if (!obj || typeof obj !== 'object') return null;
  const entries = Object.entries(obj);
  return (
    <div className="cfg-section">
      <div className="cfg-title">{title}</div>
      {entries.map(([k, v]) => (
        <Row key={k} k={k} v={v} />
      ))}
    </div>
  );
}

export default function ConfigInspector({ schema }) {
  const cfg = schema?.config;
  if (!cfg) {
    return (
      <section className="panel">
        <div className="panel-head">
          <div>
            <h2 className="panel-title">Configuration</h2>
            <span className="hint">Active runtime settings · read-only</span>
          </div>
        </div>
        <div className="empty-state">Loading configuration…</div>
      </section>
    );
  }

  const { host, port, ...top } = cfg;

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">Configuration</h2>
          <span className="hint">Active runtime settings · read-only</span>
        </div>
      </div>
      <div className="cfg-scroll">
        <Section title="Server" obj={{ host, port }} />
        <Section title="Session" obj={top} />
        <Section title="ieee (replay)" obj={cfg.ieee} />
        <Section title="chain (ethereum)" obj={cfg.chain} />
        <Section title="event schema" obj={schema?.event_schema} />
        <Section title="data availability" obj={schema?.data} />
      </div>
    </section>
  );
}