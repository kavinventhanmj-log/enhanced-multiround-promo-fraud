import { useMemo, useState } from 'react';

const TYPE_CLASS = {
  event: 'neutral',
  refit: 'amber',
  source_status: 'gray',
  refit_error: 'red',
  process_error: 'red',
  source_error: 'red',
};

const TYPE_LABEL = {
  event: 'event',
  refit: 'refit',
  source_status: 'status',
  refit_error: 'refit err',
  process_error: 'process err',
  source_error: 'source err',
};

function summarize(msg) {
  switch (msg.type) {
    case 'event': {
      return `${msg.account_id || 'unknown account'} · ${msg.decision}` +
        (msg.prob != null ? ` (${(msg.prob * 100).toFixed(1)}%)` : '') +
        (msg.known_fraud ? ' · known fraud' : '');
    }
    case 'refit': {
      const models = Object.entries(msg.models || {});
      return models.length
        ? models.map(([name, m]) => `${name} F1 ${(m?.f1 ?? 0).toFixed(2)}`).join(' · ')
        : 'refit complete';
    }
    case 'source_status':
    case 'source_error':
    case 'process_error':
    case 'refit_error':
      return String(msg.status ?? msg.error ?? '').trim() || 'no details';
    default:
      return JSON.stringify(msg);
  }
}

export default function EventLog({ log }) {
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [open, setOpen] = useState(null);

  const counts = useMemo(() => {
    const c = {};
    for (const m of log || []) if (m.type) c[m.type] = (c[m.type] || 0) + 1;
    return c;
  }, [log]);

  const filtered = useMemo(() => {
    let rows = log || [];
    if (filter !== 'all') rows = rows.filter((m) => m.type === filter);
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      rows = rows.filter((m) => JSON.stringify(m).toLowerCase().includes(q));
    }
    return rows.slice(0, 250);
  }, [log, filter, search]);

  const time = (t) =>
    t ? new Date(t).toLocaleTimeString('en-US', { hour12: false }) : '';

  const hasEntries = (log || []).length > 0;

  return (
    <div className="event-log">
      <div className="feed-toolbar">
        <select
          className="field-sel"
          aria-label="Filter log by type"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        >
          <option value="all">All types ({log.length})</option>
          {Object.entries(counts).map(([t, n]) => (
            <option key={t} value={t}>{TYPE_LABEL[t] || t} ({n})</option>
          ))}
        </select>
        <input
          className="search"
          aria-label="Search log"
          placeholder="Search log…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <span className="feed-ind">
          {filtered.length} shown / {log.length} total
        </span>
      </div>

      <div className="log-wrap">
        {filtered.length === 0 ? (
          <div className="empty-state">
            {hasEntries ? (
              <>
                <b>No log entries match this filter</b>
                <span>Try another type or clear the search box.</span>
              </>
            ) : (
              <>
                <b>No log entries yet</b>
                <span>Start a stream in Step 01 · Session setup. Stream starts, model refits and errors appear here.</span>
              </>
            )}
          </div>
        ) : (
          filtered.map((m, i) => {
            const key = `${m._at}-${i}`;
            const cls = TYPE_CLASS[m.type] || 'gray';
            const detail = { ...m };
            delete detail._at;
            const src = m.source || m.origin;
            return (
              <div key={key} className={`log-row log-${m.type || 'other'}`}>
                <div className="log-main">
                  <div className="log-line">
                    <code className="log-time">{time(m._at)}</code>
                    <span className={`chip log-type ${cls}`}>{TYPE_LABEL[m.type] || m.type}</span>
                    {src && <span className="log-src">{src}</span>}
                    <span className="log-summary">{summarize(m)}</span>
                  </div>
                  <button className="ghost tiny log-toggle" onClick={() => setOpen(open === key ? null : key)}>
                    {open === key ? 'hide' : 'detail'}
                  </button>
                </div>
                {open === key && (
                  <pre className="log-detail">{JSON.stringify(detail, null, 2)}</pre>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
