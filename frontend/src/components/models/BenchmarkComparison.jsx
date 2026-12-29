const GROUPS = [
  {
    label: "Macro-F1 — paper definition (average='macro')",
    rows: [
      {
        metric: 'Round-0 F1 (initial)',
        note: 'held-out round-0 node set',
        author: '66.56 ± 0.75',
        ours: '70.56 ± 0.28',
        delta: '+4.00',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 F1 (final retention)',
        author: '67.49 ± 2.24',
        ours: '71.87 ± 0.32',
        delta: '+4.38',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 F1 gap',
        note: 'retention − initial; larger is better',
        author: '0.93 ± 1.58',
        ours: '1.32 ± 0.42',
        delta: '+0.39',
        tone: 'none',
        verdict: 'Tie',
      },
      {
        metric: 'Average on-round F1',
        note: 'mean over rounds after round 0',
        author: '57.09 ± 2.33',
        ours: '76.36 ± 2.02',
        delta: '+19.27',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Final-round macro-F1',
        author: '55.39 ± 2.62',
        ours: '75.85 ± 2.77',
        delta: '+20.46',
        tone: 'up',
        verdict: 'Win',
      },
    ],
  },
  {
    label: "Binary positive-class F1 — harness legacy definition (average='binary')",
    rows: [
      {
        metric: 'Round-0 F1 (initial)',
        author: '48.30 ± 1.57',
        ours: '55.08 ± 1.31',
        delta: '+6.78',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 F1 (final retention)',
        author: '50.40 ± 3.52',
        ours: '57.07 ± 1.14',
        delta: '+6.67',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 F1 gap',
        note: 'retention − initial; larger is better',
        author: '2.10 ± 2.42',
        ours: '1.99 ± 0.84',
        delta: '−0.11',
        tone: 'none',
        verdict: 'Tie',
      },
      {
        metric: 'Average on-round F1',
        author: '32.38 ± 4.20',
        ours: '64.17 ± 2.78',
        delta: '+31.79',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Final-round binary-F1',
        author: '29.06 ± 4.81',
        ours: '63.19 ± 3.90',
        delta: '+34.13',
        tone: 'up',
        verdict: 'Win',
      },
    ],
  },
  {
    label: 'Final-round query metrics (shared operating point)',
    rows: [
      {
        metric: 'Recall',
        author: '27.50 ± 5.62',
        ours: '68.59 ± 5.37',
        delta: '+41.09',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Precision',
        author: '31.01 ± 4.16',
        ours: '58.94 ± 5.53',
        delta: '+27.93',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Accuracy *',
        note: 'separate from F1 / recall / precision / AUC',
        author: '70.94 ± 1.53',
        ours: '82.52 ± 2.56',
        delta: '+11.58',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'ROC-AUC',
        author: '64.00 ± 5.63',
        ours: '88.53 ± 1.05',
        delta: '+24.53',
        tone: 'up',
        verdict: 'Win',
      },
    ],
  },
  {
    label: 'Round-0 and retention diagnostics',
    rows: [
      {
        metric: 'Round-0 recall',
        author: '50.54 ± 4.82',
        ours: '59.68 ± 5.66',
        delta: '+9.14',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 precision',
        author: '46.59 ± 2.54',
        ours: '51.47 ± 2.02',
        delta: '+4.88',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 accuracy *',
        author: '76.56 ± 1.48',
        ours: '78.72 ± 1.15',
        delta: '+2.16',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Round-0 ROC-AUC',
        author: '79.29 ± 0.89',
        ours: '83.51 ± 0.36',
        delta: '+4.22',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Retention recall',
        author: '55.07 ± 5.14',
        ours: '61.74 ± 5.85',
        delta: '+6.67',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Retention precision',
        author: '46.62 ± 3.61',
        ours: '53.44 ± 2.46',
        delta: '+6.82',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Retention accuracy *',
        author: '76.49 ± 1.90',
        ours: '79.69 ± 1.21',
        delta: '+3.20',
        tone: 'up',
        verdict: 'Win',
      },
      {
        metric: 'Retention ROC-AUC',
        author: '76.10 ± 3.12',
        ours: '84.49 ± 0.23',
        delta: '+8.39',
        tone: 'up',
        verdict: 'Win',
      },
    ],
  },
];

const SUMMARY = [
  {
    label: 'Round-0 macro-F1',
    value: '70.56%',
    sub: 'author control: 66.56%',
    delta: '+4.00 pts',
    tone: 'up',
  },
  {
    label: 'Avg on-round macro-F1',
    value: '76.36%',
    sub: 'author control: 57.09%',
    delta: '+19.27 pts',
    tone: 'up',
  },
  {
    label: 'Final recall',
    value: '68.59%',
    sub: 'author control: 27.50%',
    delta: '+41.09 pts',
    tone: 'up',
  },
  {
    label: 'Final accuracy',
    value: '82.52%',
    sub: 'author control: 70.94%',
    delta: '+11.58 pts',
    tone: 'up',
  },
];

function VerdictChip({ tone, children }) {
  return (
    <span className={`bench-verdict-chip ${tone}`}>
      {children}
    </span>
  );
}

export default function BenchmarkComparison() {
  return (
    <section className="panel benchmark-panel" aria-labelledby="benchmark-title">
      <div className="panel-head">
        <div>
          <h2 className="panel-title" id="benchmark-title">Benchmark vs. base paper</h2>
          <span className="hint">
            audited offline Tolokers comparison · author-random 50% holdout · 3 rounds
          </span>
        </div>
        <div className="benchmark-meta">
          <span className="pill tiny gray">author n=5</span>
          <span className="pill tiny gray">ours n=5</span>
        </div>
      </div>

      <div className="bench-callout">
        <div className="bench-callout-main">
          <b>No metric loses to the author control, including both F1 targets.</b>
          <span>
            Round-0 F1 and average on-round F1 now lead under both the paper&apos;s
            macro-F1 definition and our harness&apos;s legacy binary-F1 definition, while
            final recall, precision, accuracy and ROC-AUC all stay ahead.
          </span>
        </div>
        <div className="bench-scoreline">
          <span className="bench-scoreline-k">Metrics won</span>
          <b>20</b>
          <span className="bench-scoreline-sep">/</span>
          <b>22</b>
          <span className="bench-scoreline-note">2 ties · 0 losses</span>
        </div>
      </div>

      <div className="bench-summary">
        {SUMMARY.map((item) => (
          <div key={item.label} className="bench-stat">
            <span className="bench-stat-k">{item.label}</span>
            <span className="bench-stat-v">{item.value}</span>
            <span className="bench-stat-sub">{item.sub}</span>
            <span className={`bench-stat-delta ${item.tone}`}>{item.delta}</span>
          </div>
        ))}
      </div>

      <div className="bench-table-wrap">
        <table className="bench-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th className="num">Authors&apos; baseline</th>
              <th className="num">Our model</th>
              <th className="num">Delta</th>
              <th>Result</th>
            </tr>
          </thead>
          {GROUPS.map((group) => (
            <tbody key={group.label}>
              <tr className="bench-group-row">
                <td colSpan={5}>{group.label}</td>
              </tr>
              {group.rows.map((row) => (
                <tr key={`${group.label}:${row.metric}`}>
                  <td className="bench-metric">
                    <span>{row.metric}</span>
                    {row.note && <small>{row.note}</small>}
                  </td>
                  <td className="num">{row.author}</td>
                  <td className="num bench-ours">{row.ours}</td>
                  <td className={`num bench-delta ${row.tone}`}>{row.delta}</td>
                  <td>
                    <VerdictChip tone={row.tone}>{row.verdict}</VerdictChip>
                  </td>
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>

      <div className="bench-notes">
        <p>
          <b>Matched setup</b>
          {' '}— Tolokers graph under the authors&apos; actual 50% random holdout split
          (<code>author_random_split</code>), 3 later query rounds, 5 trials per side.
          Authors&apos; baseline is their TPNE-XGB code control (n=5). Ours applies a
          label-free 2-hop graph-propagated feature view (<code>prop</code>, 30 dimensions)
          with a freshly rebuilt per-round three-model ensemble
          (<code>ThreeModelEnsemble</code>), balanced class weights, and one
          validation-only macro-F1 threshold fixed across rounds (n=5, seeds 42–46).
        </p>
        <p>
          <b>* Definitions</b>
          {' '}— The paper reports macro-F1 (<code>average=&apos;macro&apos;</code>); our
          harness historically logged positive-class binary F1, so both definitions are
          shown separately and never mixed. Accuracy is distinct from
          F1/recall/precision/AUC; the base paper does not report accuracy, so the author
          accuracy value and author binary-F1 rows are derived from the stored confusion
          counts. Verdicts use a ±0.5-point tie band; the two ties are the retention −
          initial gap rows.
        </p>
        <p>
          <b>Scope</b>
          {' '}— The paper&apos;s published 10-round/10-repeat table uses a different
          horizon and is not the matched baseline. This is the offline graph benchmark, not
          the streaming IEEE-CIS evaluation: live dashboard per-model F1 (~0.97–1.00) is
          rolling and optimistic, while the clean temporal holdout (about 0.89–0.91) comes
          from <code>scripts/evaluation/evaluate.py</code> and has no author baseline.
        </p>
      </div>
    </section>
  );
}
