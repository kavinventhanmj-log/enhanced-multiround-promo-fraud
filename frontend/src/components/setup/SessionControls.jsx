const MODES = [
  ['replay-only', 'IEEE replay', 'Timed replay of real labeled IEEE-CIS transactions'],
  ['chain-only', 'Ethereum live', 'Live Ethereum transactions (keyless public gateway)'],
  ['handoff', 'Handoff', 'Start on replay, then switch to the live chain stream'],
  ['concurrent', 'Concurrent', 'Replay + chain together, each event tagged by source'],
];

function ReadyBadge({ label, ready }) {
  return (
    <span className={`ready ${ready ? 'ok' : 'warn'}`}>
      {ready ? '● ready' : '○ missing'}
      <span className="ready-label">{label}</span>
    </span>
  );
}

export default function SessionControls({ controls, setControls, running, onStart, onStop, dataReady, schema }) {
  const num = (k) => (e) => setControls((c) => ({ ...c, [k]: e.target.value }));

  const ieeeReady = !!dataReady?.ieee_files?.train_transaction || !!dataReady?.ieee_files?.final_fraud;
  const scamReady = !!dataReady?.scam_list;

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">Stream configuration</h2>
          <span className="hint">Set up in three steps: choose a mode, tune the rules, then start.</span>
        </div>
        <span className="pill tiny gray">mode · {controls.mode}</span>
      </div>

      <div className="session-layout">
        <div className="session-block">
          <div className="group-head">
            <span className="group-num">1</span>
            <div>
              <h3>Choose a stream mode</h3>
              <span className="hint">Where should events come from?</span>
            </div>
          </div>

          <div className="mode-grid">
            {MODES.map(([value, label, desc]) => {
              const active = controls.mode === value;
              return (
                <button
                  key={value}
                  type="button"
                  className={`mode-btn ${active ? 'active' : ''}`}
                  aria-pressed={active}
                  disabled={running}
                  onClick={() => setControls((c) => ({ ...c, mode: value }))}
                >
                  <b>
                    {label}
                    {active && <span className="mode-tag">selected</span>}
                  </b>
                  <small>{desc}</small>
                </button>
              );
            })}
          </div>
        </div>

        <div className="session-block">
          <div className="group-head">
            <span className="group-num">2</span>
            <div>
              <h3>Rules, budget &amp; replay</h3>
              <span className="hint">Decide what happens to each scored event.</span>
            </div>
          </div>

          <div className="control-stack">
            <div className="control-group">
              <div className="control-title">
                <b>Decision thresholds</b>
                <span>Review at ≥ first value · block at ≥ second</span>
              </div>
              <div className="ctrl-grid">
                <label className="field">
                  <span>Review threshold (≥)</span>
                  <input type="number" min="0" max="1" step="0.01" value={controls.review_threshold}
                         disabled={running} onChange={num('review_threshold')} />
                </label>
                <label className="field">
                  <span>Block threshold (≥)</span>
                  <input type="number" min="0" max="1" step="0.01" value={controls.block_threshold}
                         disabled={running} onChange={num('block_threshold')} />
                </label>
              </div>
            </div>

            <div className="control-group">
              <div className="control-title">
                <b>Review budget</b>
                <span>Cap how many uncertain events are queued for labeling</span>
              </div>
              <div className="ctrl-grid">
                <label className="field">
                  <span>Positive budget (high-value)</span>
                  <input type="number" min="0" value={controls.budget_pos}
                         disabled={running} onChange={num('budget_pos')} />
                </label>
                <label className="field">
                  <span>Negative budget (other)</span>
                  <input type="number" min="0" value={controls.budget_neg}
                         disabled={running} onChange={num('budget_neg')} />
                </label>
              </div>
            </div>

            <div className="control-group">
              <div className="control-title">
                <b>Replay timing</b>
                <span>Speed and number of rows read from IEEE-CIS</span>
              </div>
              <div className="ctrl-grid">
                <label className="field">
                  <span>Replay rate (events/sec)</span>
                  <input type="number" min="1" max="5000" value={controls.events_per_sec}
                         disabled={running} onChange={num('events_per_sec')} />
                </label>
                <label className="field">
                  <span>Replay slice (rows)</span>
                  <input type="number" min="1000" step="1000" value={controls.stream_slice}
                         disabled={running} onChange={num('stream_slice')} />
                </label>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="data-ready">
        <span className="data-ready-label">Data readiness</span>
        <ReadyBadge label="IEEE-CIS dataset (data/)" ready={ieeeReady} />
        <ReadyBadge label="Sample replay fallback" ready={!!dataReady?.sample_fallback} />
        <ReadyBadge label="Scam-address list (chain)" ready={scamReady} />
        {!ieeeReady && schema && (
          <span className="hint">
            {dataReady?.sample_fallback
              ? <>No real CSVs — using a deterministic labeled sample; real files in <code>data/</code> override it.</>
              : <>Run <code>scripts/data/fetch_ieee.py</code> or drop CSVs into <code>data/</code></>}
          </span>
        )}
      </div>

      <div className="actions session-actions">
        {!running ? (
          <button className="primary big" onClick={onStart}>▶ Start live stream</button>
        ) : (
          <button className="danger big" onClick={onStop}>■ Stop stream</button>
        )}
        <div className="action-copy">
          <b>{running ? 'Stream is running' : 'Ready to start'}</b>
          <span className="hint">
            {running
              ? 'Settings are locked until you stop the stream.'
              : 'Starts a fresh session and streams events as they are scored.'}
          </span>
        </div>
      </div>
    </section>
  );
}
