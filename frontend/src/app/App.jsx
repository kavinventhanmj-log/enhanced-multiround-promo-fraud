import { useState, useEffect, useCallback, useRef } from 'react';
import { getSchema, getStatus, getGraph, startLive, stopLive } from '../lib/api.js';
import { useCountUp } from '../lib/hooks.js';
import StatusBar from '../components/layout/StatusBar.jsx';
import SessionControls from '../components/setup/SessionControls.jsx';
import SourceCards from '../components/overview/SourceCards.jsx';
import ModelPanel from '../components/models/ModelPanel.jsx';
import BenchmarkComparison from '../components/models/BenchmarkComparison.jsx';
import ReviewQueuePanel from '../components/review/ReviewQueuePanel.jsx';
import DecisionMix from '../components/tools/DecisionMix.jsx';
import LiveFeed from '../components/streams/LiveFeed.jsx';
import NodeGraph from '../components/network/NodeGraph.jsx';
import EventLog from '../components/streams/EventLog.jsx';
import EventIntake from '../components/tools/EventIntake.jsx';
import ConfigInspector from '../components/tools/ConfigInspector.jsx';
import TrendChart from '../charts/TrendChart.jsx';

const LOG_TYPES = new Set([
  'event', 'refit', 'refit_error', 'source_status', 'source_error', 'process_error',
]);

const SRC_KEYS = { ieee: 'replay', chain: 'chain', webhook: 'webhook' };

const NAV_SECTIONS = [
  { id: 'section-setup', step: '01', label: 'Setup', title: 'Session setup' },
  { id: 'section-overview', step: '02', label: 'Overview', title: 'Live overview' },
  { id: 'section-streams', step: '03', label: 'Streams', title: 'Event streams' },
  { id: 'section-models', step: '04', label: 'Models', title: 'Model ensemble' },
  { id: 'section-review', step: '05', label: 'Review', title: 'Review & labeling' },
  { id: 'section-network', step: '06', label: 'Network', title: 'Network view' },
  { id: 'section-tools', step: '07', label: 'Tools', title: 'Tools & configuration' },
];

function HeroTile({ label, value, sub, tone }) {
  const v = useCountUp(value || 0, { duration: 600 });
  return (
    <div className={`hero-tile${tone ? ` ${tone}` : ''}`}>
      <div className="hero-label">{label}</div>
      <div className="hero-val">{v.toLocaleString()}</div>
      <div className="hero-sub">{sub}</div>
    </div>
  );
}

function SectionHead({ step, title, description, aside, titleId }) {
  return (
    <div className="section-head">
      <div className="section-head-main">
        <span className="section-step">{step}</span>
        <div className="section-head-text">
          <h2 className="section-title" id={titleId}>{title}</h2>
          {description && <p className="section-desc">{description}</p>}
        </div>
      </div>
      {aside && <div className="section-aside">{aside}</div>}
    </div>
  );
}

function SectionNav({ active, onJump, running, onStart, onStop, pending }) {
  const scrollRef = useRef(null);

  useEffect(() => {
    const container = scrollRef.current;
    if (!container) return;
    const el = container.querySelector('.nav-item.active');
    if (!el) return;
    const left = el.offsetLeft;
    const right = left + el.offsetWidth;
    if (left < container.scrollLeft) {
      container.scrollTo({ left: Math.max(0, left - 8), behavior: 'smooth' });
    } else if (right > container.scrollLeft + container.clientWidth) {
      container.scrollTo({ left: right - container.clientWidth + 8, behavior: 'smooth' });
    }
  }, [active]);

  return (
    <nav className="topbar-nav" aria-label="Page sections">
      <div className="nav-scroll" ref={scrollRef}>
        {NAV_SECTIONS.map((s) => (
          <a
            key={s.id}
            href={`#${s.id}`}
            title={s.title}
            className={`nav-item${active === s.id ? ' active' : ''}`}
            aria-current={active === s.id ? 'location' : undefined}
            onClick={(e) => onJump(e, s.id)}
          >
            <span className="nav-step">{s.step}</span>
            <span>{s.label}</span>
            {s.id === 'section-review' && pending > 0 && (
              <span className="nav-badge" title={`${pending} events waiting for review`}>{pending}</span>
            )}
          </a>
        ))}
      </div>
      <button
        type="button"
        className={`nav-action ${running ? 'danger' : 'primary'}`}
        onClick={running ? onStop : onStart}
      >
        {running ? 'Stop' : 'Start'}
      </button>
    </nav>
  );
}

export default function App() {
  const [schema, setSchema] = useState(null);
  const [status, setStatus] = useState(null);
  const [events, setEvents] = useState([]);
  const [log, setLog] = useState([]);
  const [graph, setGraph] = useState(null);
  const [feedKey, setFeedKey] = useState(0);
  const [error, setError] = useState('');
  const [trend, setTrend] = useState([]);
  const [history, setHistory] = useState({ replay: [], chain: [], webhook: [] });
  const [activeSection, setActiveSection] = useState(NAV_SECTIONS[0].id);

  const [controls, setControls] = useState({
    mode: 'concurrent',
    events_per_sec: 20,
    stream_slice: 100000,
    review_threshold: 0.30,
    block_threshold: 0.70,
    budget_pos: 10,
    budget_neg: 200,
  });

  const running = Boolean(status?.running);
  const esRef = useRef(null);
  const seenRef = useRef(new Set());
  const trendRef = useRef([]);
  const srcCountRef = useRef({ replay: 0, chain: 0, webhook: 0 });
  const histRef = useRef({ replay: [], chain: [], webhook: [] });

  const pushUnique = useCallback((setter, payload, cap) => {
    const key = typeof payload === 'object' ? JSON.stringify(payload) : String(payload);
    if (seenRef.current.has(key)) return;
    if (seenRef.current.size > 800) {
      const arr = [...seenRef.current];
      seenRef.current = new Set(arr.slice(-400));
    }
    seenRef.current.add(key);
    setter((prev) => [{ ...payload, _at: Date.now() }, ...prev].slice(0, cap));
  }, []);

  useEffect(() => {
    getSchema()
      .then((s) => {
        setSchema(s);
        const c = s?.config;
        if (c) {
          const dth = c.decision_thresholds || {};
          const bd = c.budget_pos != null ? { budget_pos: c.budget_pos, budget_neg: c.budget_neg } : {};
          setControls((prev) => ({
            ...prev,
            mode: c.live_mode ?? prev.mode,
            events_per_sec: c.events_per_sec ?? prev.events_per_sec,
            review_threshold: dth.review ?? prev.review_threshold,
            block_threshold: dth.block ?? prev.block_threshold,
            ...bd,
          }));
        }
      })
      .catch((e) => setError(String(e)));
    getStatus().then(setStatus).catch((e) => setError(String(e)));
    getGraph().then(setGraph).catch(() => {});
  }, []);

  // Highlight the section currently in view in the top navbar
  useEffect(() => {
    let raf = 0;
    const compute = () => {
      raf = 0;
      const topbar = document.querySelector('.topbar');
      const marker = (topbar?.offsetHeight || 64) + 54;
      const atBottom =
        window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 6;
      if (atBottom) {
        setActiveSection(NAV_SECTIONS[NAV_SECTIONS.length - 1].id);
        return;
      }
      let current = NAV_SECTIONS[0].id;
      for (const s of NAV_SECTIONS) {
        const el = document.getElementById(s.id);
        if (el && el.getBoundingClientRect().top <= marker) current = s.id;
      }
      setActiveSection(current);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(compute);
    };
    compute();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  const jumpToSection = useCallback((e, id) => {
    e.preventDefault();
    const el = document.getElementById(id);
    if (!el) return;
    setActiveSection(id);
    const topbar = document.querySelector('.topbar');
    const offset = (topbar?.offsetHeight || 64) + 24;
    const top = el.getBoundingClientRect().top + window.scrollY - offset;
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    window.scrollTo({ top: Math.max(0, top), behavior: reduce ? 'auto' : 'smooth' });
    window.history?.replaceState?.(null, '', `#${id}`);
  }, []);

  // (Re)connect SSE whenever streaming starts
  useEffect(() => {
    if (!running) {
      if (esRef.current) { esRef.current.close(); esRef.current = null; }
      return;
    }
    const es = new EventSource('/api/stream');
    esRef.current = es;
    es.addEventListener('status', (e) => {
      try { setStatus(JSON.parse(e.data)); } catch { /* ignore */ }
    });
    es.addEventListener('message', (e) => {
      try {
        const msg = JSON.parse(e.data);
        if (!msg || !msg.type) return;
        if (msg.type === 'event' && msg.event_id) {
          trendRef.current.push({ prob: msg.prob, decision: msg.decision, source: msg.source, ts: msg.ts });
          if (trendRef.current.length > 420) trendRef.current = trendRef.current.slice(-350);
          pushUnique(setEvents, msg, 120);
          const k = SRC_KEYS[msg.source];
          if (k) srcCountRef.current[k] += 1;
        }
        if (LOG_TYPES.has(msg.type)) {
          pushUnique(setLog, msg, 300);
        }
      } catch { /* ignore */ }
    });
    return () => { es.close(); esRef.current = null; };
  }, [running]);

  // Throttled chart snapshots (trend + per-source history)
  useEffect(() => {
    if (!running) {
      setTrend(trendRef.current.slice(-180));
      return;
    }
    const id = setInterval(() => {
      setTrend(trendRef.current.slice(-180));
      const snap = { replay: [], chain: [], webhook: [] };
      for (const k of ['replay', 'chain', 'webhook']) {
        histRef.current[k].push(srcCountRef.current[k]);
        if (histRef.current[k].length > 120) histRef.current[k] = histRef.current[k].slice(-120);
        snap[k] = histRef.current[k];
      }
      setHistory(snap);
    }, 400);
    return () => clearInterval(id);
  }, [running]);

  // Poll the node graph while streaming
  useEffect(() => {
    if (!running) return;
    let dead = false;
    const tick = async () => {
      try {
        const g = await getGraph();
        if (!dead) setGraph(g);
      } catch { /* ignore */ }
    };
    tick();
    const id = setInterval(tick, 2500);
    return () => { dead = true; clearInterval(id); };
  }, [running]);

  const handleStart = useCallback(async () => {
    setError('');
    const body = {
      live_mode: controls.mode,
      events_per_sec: Number(controls.events_per_sec),
      stream_slice: Number(controls.stream_slice),
      decision_thresholds: {
        review: Number(controls.review_threshold),
        block: Number(controls.block_threshold),
      },
      budget_pos: Number(controls.budget_pos),
      budget_neg: Number(controls.budget_neg),
    };
    try {
      const res = await startLive(body);
      setStatus(res);
      setEvents([]);
      seenRef.current = new Set();
      trendRef.current = [];
      histRef.current = { replay: [], chain: [], webhook: [] };
      srcCountRef.current = { replay: 0, chain: 0, webhook: 0 };
      setTrend([]);
      setHistory({ replay: [], chain: [], webhook: [] });
      setLog((prev) => [{ _at: Date.now(), type: 'source_status', source: 'sim', status: `started (${controls.mode})` }, ...prev]);
    } catch (e) {
      setError(String(e));
    }
  }, [controls]);

  const handleStop = useCallback(async () => {
    setError('');
    try {
      const res = await stopLive();
      setStatus(res);
      setLog((prev) => [{ _at: Date.now(), type: 'source_status', source: 'sim', status: 'stopped' }, ...prev]);
    } catch (e) {
      setError(String(e));
    }
  }, []);

  const pushIngestLog = useCallback((rec) => {
    setLog((prev) => [{ _at: Date.now(), type: 'event', ...rec }, ...prev].slice(0, 300));
  }, []);

  const clearFeed = () => { setEvents([]); setLog([]); setFeedKey((k) => k + 1); };

  const counters = status?.counters || {};
  const decisions = status?.decisions || {};
  const totalEvents = Object.values(counters).reduce((a, b) => a + (b || 0), 0);
  const labeled = Object.values(status?.source_states || {}).reduce((a, s) => a + (s?.labeled || 0), 0);
  const blocked = decisions.block || 0;
  const inReview = decisions.review || 0;
  const th = schema?.config?.decision_thresholds || {};
  const pendingReview = status?.review?.pending || 0;

  return (
    <div className="app-root">
      <div className="app-shell">
        <StatusBar>
          <SectionNav
            active={activeSection}
            onJump={jumpToSection}
            running={running}
            onStart={handleStart}
            onStop={handleStop}
            pending={pendingReview}
          />
        </StatusBar>

        {error && <div className="banner error">⚠ {error}</div>}

        <section id="section-setup" className="app-section" aria-labelledby="section-setup-title">
          <SectionHead
            step="01"
            title="Session setup"
            titleId="section-setup-title"
            description="Choose how events arrive, set risk thresholds and review budget, then start or stop the stream."
          />
          <SessionControls
            controls={controls}
            setControls={setControls}
            running={running}
            onStart={handleStart}
            onStop={handleStop}
            dataReady={schema?.data}
            schema={schema}
          />
        </section>

        <section id="section-overview" className="app-section" aria-labelledby="section-overview-title">
          <SectionHead
            step="02"
            title="Live overview"
            titleId="section-overview-title"
            description="Session totals, the recent fraud-probability trend, and the health of each data source."
            aside={(
              <div className="key-legend" aria-label="Decision colour key">
                <span><i className="key-dot allow" />Allow</span>
                <span><i className="key-dot review" />Review</span>
                <span><i className="key-dot block" />Block</span>
              </div>
            )}
          />
          <div className="hero-grid">
            <HeroTile label="Events processed" value={totalEvents} sub="across all sources · this session" />
            <HeroTile label="Blocked" value={blocked} tone="bad" sub="high risk · stopped automatically" />
            <HeroTile label="In review" value={inReview} tone="warn" sub="uncertain · queued for a label" />
            <HeroTile label="Labeled" value={labeled} tone="ok" sub="ground truth · trains the models" />
          </div>
          <div className="row overview-row">
            <div className="col-3">
              <section className="panel">
                <div className="panel-head">
                  <div>
                    <h2 className="panel-title">Fraud-probability trend</h2>
                    <span className="hint">recent scored events · shaded bands mark decision thresholds</span>
                  </div>
                </div>
                <TrendChart data={trend} review={th.review} block={th.block} />
              </section>
            </div>
            <div className="col-2">
              <SourceCards status={status} config={schema?.config} history={history} running={running} />
            </div>
          </div>
        </section>

        <section id="section-streams" className="app-section" aria-labelledby="section-streams-title">
          <SectionHead
            step="03"
            title="Event streams"
            titleId="section-streams-title"
            description="Scored events on the left, system activity on the right. Filter or search either list to find what you need."
          />
          <div className="grid-cols-2 stream-grid">
            <section className="panel stream-panel">
              <div className="panel-head">
                <div>
                  <h2 className="panel-title">Live feed</h2>
                  <span className="hint">newest first · “?” truth = unlabeled · {events.length} buffered</span>
                </div>
                <button className="ghost tiny" onClick={clearFeed}>Clear feed + log</button>
              </div>
              <LiveFeed events={events} feedKey={feedKey} running={running} />
            </section>
            <section className="panel stream-panel">
              <div className="panel-head">
                <div>
                  <h2 className="panel-title">Event log</h2>
                  <span className="hint">starts, refits and errors · {log.length} entries</span>
                </div>
                <button className="ghost tiny" onClick={() => setLog([])}>Clear log</button>
              </div>
              <EventLog log={log} key={feedKey} />
            </section>
          </div>
        </section>

        <section id="section-models" className="app-section" aria-labelledby="section-models-title">
          <SectionHead
            step="04"
            title="Model ensemble"
            titleId="section-models-title"
            description="Three models are blended for every data source. Weights follow each model's recent F1 score and update as labels arrive."
          />
          <ModelPanel status={status} config={schema?.config} />
          <BenchmarkComparison />
        </section>

        <section id="section-review" className="app-section" aria-labelledby="section-review-title">
          <SectionHead
            step="05"
            title="Review & labeling"
            titleId="section-review-title"
            description="Unlabeled or uncertain events waiting for a human or LLM decision. Every label you submit trains that source's ensemble."
            aside={(
              <span className={`pill tiny ${pendingReview ? 'amber' : 'gray'}`}>
                {pendingReview ? `${pendingReview} waiting` : 'queue clear'}
              </span>
            )}
          />
          <ReviewQueuePanel status={status} revision={feedKey} />
        </section>

        <section id="section-network" className="app-section" aria-labelledby="section-network-title">
          <SectionHead
            step="06"
            title="Network view"
            titleId="section-network-title"
            description="Accounts and counterparties seen this session. Dot colour shows the latest decision and node size shows activity."
          />
          <NodeGraph graph={graph} running={running} pollMs={2500} />
        </section>

        <section id="section-tools" className="app-section" aria-labelledby="section-tools-title">
          <SectionHead
            step="07"
            title="Tools & configuration"
            titleId="section-tools-title"
            description="Send a test event, read the decision split, and inspect the active runtime settings."
          />
          <div className="grid-cols-3">
            <EventIntake running={running} onResult={pushIngestLog} />
            <DecisionMix decisions={status?.decisions} config={schema?.config} />
            <ConfigInspector schema={schema} />
          </div>
        </section>
      </div>
    </div>
  );
}
