import Sparkline from '../../charts/Sparkline.jsx';

const SRC_ACCENT = { replay: '#e0a15f', chain: '#55b5a9', webhook: '#c98fba' };

function fmtTS(ts) {
  if (ts == null) return '—';
  return new Date(ts * 1000).toLocaleTimeString();
}

function SourceCard({ id, icon, name, state, note, history, running }) {
  const events = state?.events ?? 0;
  const labeled = state?.labeled ?? 0;
  const finished = Boolean(state?.finished);
  const error = Boolean(state?.error);
  const accent = SRC_ACCENT[id] || '#e4a853';
  const stopped = !running;
  const statusLabel = error ? 'error' : finished ? 'finished' : stopped ? 'idle' : 'active';
  const statusTone = error ? 'red' : stopped || finished ? 'gray' : 'green';
  const live = running && events > 0;

  return (
    <div className={`source-card${error ? ' error' : ''}${finished ? ' finished' : ''}`}>
      <div className="src-bar" style={{ background: accent, '--src': accent }} />
      <div className="source-head">
        <div className="src-left">
          <span className="src-ico" style={{ background: accent, color: '#12151a' }}>{icon}</span>
          <div>
            <span className="src-name">{name}</span>
            <div className="badge-row">
              <span className={`pill tiny ${statusTone}`}>{statusLabel}</span>
              {state?.sample && <span className="pill tiny amber">sample (no real CSV)</span>}
            </div>
          </div>
        </div>
        {live ? (
          <span className="src-state live">● live</span>
        ) : events > 0 ? (
          <span className="src-state">last session</span>
        ) : (
          <span className="src-state">{stopped ? '○ idle' : 'listening…'}</span>
        )}
      </div>
      <div className="source-stats">
        <div className="mini-stat"><span className="v">{events.toLocaleString()}</span><span className="k">events</span></div>
        <div className="mini-stat"><span className="v">{labeled.toLocaleString()}</span><span className="k">labeled</span></div>
        {state?.last_ts != null && (
          <div className="mini-stat"><span className="v" style={{ fontSize: '12px' }}>{fmtTS(state.last_ts)}</span><span className="k">last event</span></div>
        )}
      </div>
      <Sparkline values={(history || []).slice(-80)} color={accent} />
      <div className="source-note">{note}</div>
      {error && <div className="src-err">{state.error}</div>}
    </div>
  );
}

export default function SourceCards({ status, config, history, running = false }) {
  const st = status?.source_states || {};
  const chain = status?.chain || {};
  const scammers = status?.scam_labels || {};
  const chainF = config?.chain || {};
  const errCount = Object.values(status?.errors || {}).reduce((a, b) => a + b, 0);
  const activeStreams = Object.values(st).filter((s) => s && !s.error && !s.finished && (s.events || 0) > 0).length;

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">Data sources</h2>
          <span className="hint">stream health per source</span>
        </div>
        <span className="pill tiny gray">{activeStreams > 0 ? `${activeStreams} live` : running ? 'starting…' : 'idle'}</span>
      </div>
      <div className="sources">
        <SourceCard
          id="replay"
          icon="RS"
          name="IEEE-CIS replay"
          state={st.replay}
          running={running}
          note={st.replay?.sample
            ? `sample fallback · slice ${config?.stream_slice ?? '—'} · real labels`
            : `IEEE-CIS dataset · slice ${config?.stream_slice ?? '—'} · real labels`}
          history={history?.replay}
        />
        <SourceCard
          id="chain"
          icon="ETH"
          name="Ethereum live"
          state={st.chain}
          running={running}
          note={`latest block ${chain.last_block ?? '—'} · poll every ${chainF.poll_interval_seconds ?? '—'}s`}
          history={history?.chain}
        />
      </div>
      <div className="bridge">
        <span>Known scam-address list:</span>
        <b className={scammers.available ? 'ok' : 'warn'}>
          {scammers.available ? `${scammers.count} addresses loaded` : 'none loaded — review queue supplies labels'}
        </b>
        {errCount > 0 && (
          <span className="pill tiny red">errors: {errCount}</span>
        )}
      </div>
    </section>
  );
}
