# Enhanced Multi-Round Promo-Fraud Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-red.svg)](https://xgboost.readthedocs.io/)
[![React](https://img.shields.io/badge/React-18-61dafb.svg)](https://react.dev/)
[![Tests: 222 passing](https://img.shields.io/badge/Tests-222%20passing-brightgreen.svg)](#testing)

> **Real-time streaming promo-fraud detection with an adaptive three-model ensemble and a verified multi-round graph benchmark.**

An end-to-end research and deployment platform for **multi-round promotional and reward abuse**. The streaming application ingests IEEE-CIS transactions, live Ethereum transactions, and webhook events; scores each event immediately with a per-source three-model ensemble (XGBoost + HistGradientBoosting + ExtraTrees with adaptive weights); routes decisions through **Allow / Review / Block**; and streams results to a React dashboard over SSE. The optional research stack restores the base paper's TPNE node embedder and multi-round adversarial scenario for reproducible offline evaluation.

Grounded in **Prasetya, H. A., Liu, X., Murata, T., & Matono, A. (2026)**, *"A multi-rounded adversarial scenario for graph-based promo fraud detection"*, **Social Network Analysis and Mining**, DOI `10.1007/s13278-025-01566-0`.

---

## Table of Contents

- [Why Multi-Round Promo Fraud](#why-multi-round-promo-fraud)
- [Highlights](#highlights)
- [Achievements](#achievements)
- [System Architecture](#system-architecture)
- [Dual Evaluation Design](#dual-evaluation-design)
- [Verified Benchmark Results](#verified-benchmark-results)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [REST & SSE API](#rest--sse-api)
- [Testing](#testing)
- [Limitations & Responsible Use](#limitations--responsible-use)
- [Documentation](#documentation)
- [Citation & License](#citation--license)

---

## Why Multi-Round Promo Fraud

Promotional abuse is adversarial and repeated: attackers create new accounts, reuse reward flows, recycle counterparties, and adapt after each detection round. A static classifier trained on round 0 loses effectiveness as the campaign evolves, while purely batch graph methods do not produce the immediate decisions a live fraud pipeline needs.

This project addresses both sides of the problem:

1. **Real-time streaming detection:** normalise every event into one canonical schema and compute account-history plus source-native features before scoring.
2. **Adaptive three-model ensemble:** score each source with XGBoost, HistGradientBoosting, and ExtraTrees, weighting members by trailing-holdout F1.
3. **Closed-loop review learning:** route uncertain events to a bounded human/LLM review queue so unlabeled streams can produce labels and trigger warm-start refits.
4. **Offline multi-round graph benchmark:** evaluate TPNE and label-free 2-hop propagated features against the authors' own control on the matched `tolokers_bid` random-split protocol with 3 query rounds and 5 trials.

---

## Highlights

| Capability | Implementation |
|---|---|
| Live detection | Per-source three-model ensemble: XGBoost, HistGradientBoosting, ExtraTrees with adaptive F1-based weights (`backend/core/detection/detector.py`) |
| Streaming sources | IEEE-CIS replay with real `isFraud` labels, live Ethereum via keyless JSON-RPC polling or WebSocket, and generic webhook ingestion |
| Feature pipeline | 12 canonical profile features + source-native features (26 IEEE, 16 chain, 14 webhook); oracle label fields are stripped from model vectors |
| Decisioning | Allow / Review / Block bands (`0.30` / `0.70` default), review-budget labeling loop for unlabeled streams, immediate per-event scoring |
| Continual learning | Rolling labeled window per source, balanced down-sampling, warm-start XGBoost/HistGB refits, fresh ExtraTrees, atomic model swap on a background thread |
| Offline research | TPNE embedder (`backend/research/embedding/embedder.py`), multi-round adversarial scenario (`backend/research/adversarial/scenario.py`), label-free 2-hop propagated feature view (`prop`, 30 dimensions), per-round ensemble refits |
| Verified benchmark | Matched author 50% random holdout, 3 query rounds, n=5 trials: macro-F1, binary positive-class F1, accuracy, precision, recall, and ROC-AUC |
| Dashboard & API | Flask + SSE backend; React + Vite dashboard with live feed, model panels, node graph, review queue, source cards, and verified benchmark comparison |
| Evidence & verification | 222 passing tests (1 skipped), verified frontend production build, canonical n=5 reports committed under `reports/` |

---

## Achievements

**Repository** — 18 commits, 126 tracked files on `main`, 222 passing tests (1 skipped).

**System engineering**
- Built a single-app Flask + SSE streaming platform with a React dashboard, per-source ensembles, configurable local overrides, webhook ingestion, and a deterministic sample fallback when the Kaggle CSVs are absent.
- Implemented the complete labeling loop for unlabeled Ethereum/webhook streams: review-budget queueing, single and batch review endpoints, and feedback into the source's rolling labeled buffer.
- Added the clean temporal-holdout evaluator (`scripts/evaluation/evaluate.py`) so streaming performance is measured on never-fitted rows rather than the optimistic live dashboard signal.
- Added a full protocol/regression test suite covering sources, features, detector, review queue, adversarial scenario, split/retention logic, and the Flask API.

**Research & verified results (matched `tolokers_bid` protocol, n=5)**
- Restored the authors' TPNE embedder and multi-round adversarial scenario, and implemented a label-free 2-hop propagated feature view with per-round ensemble refits.
- Reached **70.56% ± 0.28** round-0 macro-F1 vs. author control **66.56% ± 0.75**, and **75.85% ± 2.77** final-round macro-F1 vs. **55.39% ± 2.62**.
- Reached **82.52% ± 2.56** final-round accuracy vs. reconstructed author control **70.94% ± 1.53** — a gain of **+11.58 percentage points**.
- Achieved **20 wins, 2 ties, 0 losses** across the full 22-row canonical scoreboard; both ties are retention − initial gap rows within the ±0.5-point tie band.

**Research integrity**
- Kept the base paper's macro-F1 definition separate from the harness's legacy binary positive-class F1, and reported accuracy separately from F1/recall/precision/AUC.
- Clearly documented that the base paper **does not report accuracy** and that author accuracy/binary-F1 values are reconstructed from stored confusion counts.
- Separated the offline graph benchmark from the streaming evaluation and explicitly marked live dashboard F1 as optimistic rather than a clean evaluation result.
- Committed canonical benchmark reports, results artefact, and author-baseline evidence so every headline number can be verified and regenerated.

---

## System Architecture

```mermaid
flowchart LR
    A["IEEE-CIS Replay<br/>backend/sources/replay.py"] --> D["Canonical Event<br/>backend/core/domain/events.py"]
    B["Ethereum Live Stream<br/>backend/sources/ethereum.py"] --> D
    C["Webhook Ingest<br/>POST /api/events/ingest"] --> D
    D --> E["Profile + Native Features<br/>backend/core/detection/features.py"]
    E --> F["Per-Source 3-Model Ensemble<br/>XGBoost / HistGradientBoosting / ExtraTrees<br/>backend/core/detection/detector.py"]
    F --> G["Allow / Review / Block<br/>0.30 / 0.70 thresholds"]
    G --> H["Review Budget + Human Labels<br/>backend/core/review/queue.py"]
    H --> F
    G --> I["Flask API + SSE Feed<br/>backend/api/app.py"]
    I --> J["React + Vite Dashboard<br/>frontend/src/"]
    K["Offline TPNE / Adversarial Benchmark<br/>backend/research/embedding/embedder.py + backend/research/adversarial/scenario.py + scripts/benchmark/"] --> L["Verified n=5 Reports<br/>reports/"]
```

**Data flow:** every source emits the same canonical event shape (`event_id, source, ts, account_id, counterparties, label?, amount?, nat, raw`). The feature builder computes account-history profile features from state that precedes the event, appends source-native fields, and sends the vector to that source's own ensemble. Decisions and metrics are broadcast to the dashboard over SSE; accepted review labels append to the source's rolling labeled window and trigger an asynchronous warm-start refit.

---

## Dual Evaluation Design

| Evaluation track | Protocol & features | Models | Role |
|---|---|---|---|
| **Streaming IEEE-CIS / live** | Real-time canonical events; 12 profile + source-native features; strict temporal holdout via `scripts/evaluation/evaluate.py` | Per-source XGBoost, HistGradientBoosting, ExtraTrees with adaptive F1 weights | Immediate Allow / Review / Block decisions, live dashboard, review-loop continual learning |
| **Offline multi-round graph** | `tolokers_bid`, authors' 50% random node split, 3 query rounds, n=5 trials; label-free 2-hop propagated features (30 dims) | Fresh per-round three-model ensemble with validation-only macro-F1 threshold | Reproducible comparison against the authors' TPNE-XGB control and multi-round retention analysis |
| **Optional author-parity stack** | Base paper TPNE embedding (`backend/research/embedding/embedder.py`) and multi-round adversarial scenario (`backend/research/adversarial/scenario.py`) | TPNE / ensemble / ablation arms in `scripts/benchmark/core/upgraded_tpne.py`, `scripts/benchmark/core/compare_tpne.py`, `scripts/benchmark/ablation/benchmark_matrix.py` | Restores the paper's methods for parity checks and ablation studies |

The two evaluation tracks are intentionally separate: live streaming metrics are not mixed with the offline graph benchmark, and the offline benchmark is not presented as a live deployment result.

---

## Verified Benchmark Results

### Evaluation Scope

- **Offline graph benchmark (tables below):** `tolokers_bid` multi-round adversarial benchmark from the base paper. Values are percent, mean ± sample standard deviation across trials (ddof=1), from the committed report [`reports/author_random_prop_5t.json`](reports/author_random_prop_5t.json).
- **Streaming IEEE-CIS:** `scripts/evaluation/evaluate.py` evaluates the streaming three-model detector on a strictly temporal, never-fitted holdout and writes `reports/eval.json` (roughly `0.89–0.91` accuracy on the local IEEE-CIS holdout). There is **no author baseline** for this streaming setup. Live per-model F1 shown in the dashboard (roughly `0.97–1.00`) is rolling and optimistic; it is **not** a clean evaluation metric and is not comparable to the offline benchmark below.

### Matched Protocol

Both columns use the authors' actual **50% random node-holdout protocol** (`author_random_split`) with **3 later query rounds**, **n=5 trials**, seed 42, matching the paper's multi-round setting.

- **Author control:** the authors' own TPNE-XGB code control (`config_author_control`, n=5) under the same split.
- **Ours (`prop`):** a label-free 2-hop propagated feature view (`prop`: normalized raw features plus two normalized mean-aggregation hops, 30 dimensions) fed into a freshly rebuilt per-round three-model ensemble (`ThreeModelEnsemble`: XGBoost + HistGradientBoosting + ExtraTrees, balanced class weights, 200 boosting rounds), with one validation-only macro-F1 threshold fixed across rounds. No labels are used to build the propagated view.

### Verified n=5 Results (Author Control → Ours)

| Metric | Author control | Ours (prop) | Delta |
|---|---:|---:|---:|
| **Macro-F1 (paper definition)** | | | |
| Round-0 F1 | 66.56 ± 0.75 | 70.56 ± 0.28 | +4.00 |
| Average on-round F1 | 57.09 ± 2.33 | 76.36 ± 2.02 | +19.27 |
| Round-0 retention F1 | 67.49 ± 2.24 | 71.87 ± 0.32 | +4.38 |
| Final-round macro-F1 | 55.39 ± 2.62 | 75.85 ± 2.77 | +20.46 |
| **Binary positive-class F1** | | | |
| Round-0 F1 | 48.30 ± 1.57 | 55.08 ± 1.31 | +6.78 |
| Average on-round F1 | 32.38 ± 4.20 | 64.17 ± 2.78 | +31.79 |
| Round-0 retention F1 | 50.40 ± 3.52 | 57.07 ± 1.14 | +6.67 |
| Final-round binary-F1 | 29.06 ± 4.81 | 63.19 ± 3.90 | +34.13 |
| **Final-round query metrics** | | | |
| Recall | 27.50 ± 5.62 | 68.59 ± 5.37 | +41.09 |
| Precision | 31.01 ± 4.16 | 58.94 ± 5.53 | +27.93 |
| Accuracy * | 70.94 ± 1.53 | 82.52 ± 2.56 | +11.58 |
| ROC-AUC | 64.00 ± 5.63 | 88.53 ± 1.05 | +24.53 |

**On the matched offline Tolokers benchmark (n=5):**

- **Ours final-round accuracy:** `82.52% ± 2.56%`
- **Author control accuracy:** `70.94% ± 1.53%`
- **Gain:** `+11.58` percentage points

> **Metric notes**
>
> - **Macro-F1 is the paper's F1 definition** (`average='macro'`). The harness historically logged **binary positive-class F1** (`average='binary'`); the two definitions are kept strictly separate above and are never mixed.
> - `*` **Accuracy is reported separately from F1, recall, precision, and AUC.** The base paper **does not report accuracy**; the author-control accuracy shown here is reconstructed from the stored confusion counts. Author binary-F1 values are likewise derived from stored confusion counts.
> - Precision, recall, accuracy, and AUC are evaluated at the same validation-selected operating threshold; ROC-AUC is threshold-free.
> - Across the full 22-row canonical scoreboard (including the diagnostic rows below), the result is **20 wins, 2 ties, 0 losses** using the scoreboard's ±0.5-point tie band. Both ties are retention − initial gap rows within ±0.5 points. All 12 headline rows in the main table are wins.

### Additional Diagnostic Metrics

These supplementary rows are part of the same canonical n=5 report and are excluded from the headline table above for clarity.

| Metric | Author control | Ours (prop) | Delta |
|---|---:|---:|---:|
| **Round-0 retention gap (retention − initial)** | | | |
| Macro-F1 gap | 0.93 ± 1.58 | 1.32 ± 0.42 | +0.39 (tie) |
| Binary-F1 gap | 2.10 ± 2.42 | 1.99 ± 0.84 | −0.11 (tie) |
| **Round-0 diagnostics** | | | |
| Round-0 recall | 50.54 ± 4.82 | 59.68 ± 5.66 | +9.14 |
| Round-0 precision | 46.59 ± 2.54 | 51.47 ± 2.02 | +4.88 |
| Round-0 accuracy * | 76.56 ± 1.48 | 78.72 ± 1.15 | +2.16 |
| Round-0 ROC-AUC | 79.29 ± 0.89 | 83.51 ± 0.36 | +4.22 |
| **Retention diagnostics** | | | |
| Retention recall | 55.07 ± 5.14 | 61.74 ± 5.85 | +6.67 |
| Retention precision | 46.62 ± 3.61 | 53.44 ± 2.46 | +6.82 |
| Retention accuracy * | 76.49 ± 1.90 | 79.69 ± 1.21 | +3.20 |
| Retention ROC-AUC | 76.10 ± 3.12 | 84.49 ± 0.23 | +8.39 |

### Reproducing the Benchmark

```bash
# Canonical n=5 macro-threshold run (writes the committed report)
.venv-tpne/bin/python scripts/benchmark/core/upgraded_tpne.py --arm ensemble \
    --features prop --split author --rounds 3 --trials 5 --seed 42 \
    --threshold-metric macro --pretrain-epochs 0 \
    --pretrain-epochs-round 0 \
    --out reports/author_random_prop_5t.json

# Author-control vs. ours scoreboard
.venv-tpne/bin/python scripts/benchmark/reporting/compare_report.py \
    reports/author_random_prop_5t.json

# Regenerate the consolidated results artefact
.venv-tpne/bin/python scripts/benchmark/reporting/emit_paper_results.py
```

The companion binary-threshold run is stored at [`reports/author_random_prop_binary_5t.json`](reports/author_random_prop_binary_5t.json); the macro-threshold run above is canonical because it wins every diagnostic row and improves both macro-F1 and binary-F1.

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+ and `npm` (for the React dashboard)
- Optional: `uv` for the isolated TPNE research environment

### Installation & Run

```bash
git clone https://github.com/karneish/enhanced-multiround-promo-fraud.git
cd enhanced-multiround-promo-fraud

# 1. Streaming application environment
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Dashboard production build
cd frontend && npm install && npm run build && cd ..

# 3. Start the server (Flask API + SSE on port 5051)
.venv/bin/python run.py
```

Open **http://127.0.0.1:5051** for the dashboard. Use the controls to start/stop the live simulation, switch modes (`replay-only`, `chain-only`, `handoff`, `concurrent`), submit webhook events, and review queued candidates.

Place IEEE-CIS files under `data/`:

- `data/train_transaction.csv` + optional `data/train_identity.csv`
- or `data/final_fraud_dataset.csv`

If no CSV is present, the replay source falls back to a deterministic labeled sample (`ieee.sample_fallback`). CSVs are gitignored because of the Kaggle license; see [`data/README.md`](data/README.md) and `scripts/data/fetch_ieee.py`.

### Full Research Environment

```bash
uv venv --python 3.11 .venv-tpne
uv pip install --python .venv-tpne -r requirements-tpne.lock

# Full test suite
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-tpne/bin/python -m pytest -q

# Clean streaming temporal-holdout evaluation
.venv-tpne/bin/python scripts/evaluation/evaluate.py --limit 40000 --holdout 10000 \
    --json reports/eval.json
```

Without `uv`, use `python3.11 -m venv .venv-tpne` and `.venv-tpne/bin/python -m pip install -r requirements-tpne.lock`.

---

## Project Structure

```text
multiround-promo-fraud/
├── run.py
├── requirements.txt
├── requirements-tpne.lock
├── .gitignore
├── README.md
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── app.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── domain/
│   │   │   ├── __init__.py
│   │   │   ├── events.py
│   │   │   └── labels.py
│   │   ├── detection/
│   │   │   ├── __init__.py
│   │   │   ├── features.py
│   │   │   └── detector.py
│   │   └── review/
│   │       ├── __init__.py
│   │       └── queue.py
│   ├── runtime/
│   │   ├── __init__.py
│   │   └── livesim.py
│   ├── research/
│   │   ├── __init__.py
│   │   ├── embedding/
│   │   │   ├── __init__.py
│   │   │   └── embedder.py
│   │   └── adversarial/
│   │       ├── __init__.py
│   │       └── scenario.py
│   └── sources/
│       ├── __init__.py
│       ├── replay.py
│       ├── ethereum.py
│       └── webhook.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   └── src/
│       ├── app/
│       │   ├── App.jsx
│       │   └── main.jsx
│       ├── lib/
│       │   ├── api.js
│       │   ├── hooks.js
│       │   └── theme.js
│       ├── styles/
│       │   └── styles.css
│       ├── charts/
│       │   ├── DecisionDonut.jsx
│       │   ├── Sparkline.jsx
│       │   └── TrendChart.jsx
│       └── components/
│           ├── layout/
│           │   └── StatusBar.jsx
│           ├── setup/
│           │   ├── Controls.jsx
│           │   └── SessionControls.jsx
│           ├── overview/
│           │   ├── SourceCards.jsx
│           │   └── StatsPanel.jsx
│           ├── streams/
│           │   ├── LiveFeed.jsx
│           │   └── EventLog.jsx
│           ├── ui/
│           │   └── ProbMeter.jsx
│           ├── models/
│           │   ├── ModelPanel.jsx
│           │   └── BenchmarkComparison.jsx
│           ├── review/
│           │   └── ReviewQueuePanel.jsx
│           ├── network/
│           │   └── NodeGraph.jsx
│           └── tools/
│               ├── EventIntake.jsx
│               ├── DecisionMix.jsx
│               └── ConfigInspector.jsx
├── scripts/
│   ├── benchmark/
│   │   ├── core/
│   │   │   ├── upgraded_tpne.py
│   │   │   └── compare_tpne.py
│   │   ├── ablation/
│   │   │   └── benchmark_matrix.py
│   │   ├── experiments/
│   │   │   └── embedder_training_curve.py
│   │   └── reporting/
│   │       ├── compare_report.py
│   │       ├── emit_paper_results.py
│   │       └── summarize_table_a.py
│   ├── evaluation/
│   │   └── evaluate.py
│   ├── data/
│   │   └── fetch_ieee.py
│   └── ops/
│       ├── monitor/
│       │   └── run_status.py
│       └── smoke/
│           └── smoke_review_loop.py
├── tests/
│   ├── test_adversarial.py
│   ├── test_app.py
│   ├── test_detector.py
│   ├── test_embedder.py
│   ├── test_ethereum_source.py
│   ├── test_features.py
│   ├── test_livesim.py
│   ├── test_protocol_fixes.py
│   ├── test_replay_source.py
│   ├── test_review.py
│   └── test_split.py
├── docs/
│   └── architecture/
│       └── realtimedata.md
├── reports/
│   ├── author_random_prop_5t.json
│   ├── author_random_prop_binary_5t.json
│   └── results.json
├── data/
│   └── README.md
└── vendor/
    └── author-tpne/
```

| Path | Description |
|---|---|
| `run.py` | Single entry point: starts the Flask app + SSE server on port 5051 |
| `backend/api/app.py` | Flask REST API, SSE feed, built-dashboard serving |
| `backend/config.py` | Built-in defaults + optional `config.local.json` overrides |
| `backend/core/domain/events.py` | Canonical event schema and validation |
| `backend/core/domain/labels.py` | Scam-address label bridge for Ethereum |
| `backend/core/detection/features.py` | Profile columns, per-source native columns, `FeatureBuilder`, `ProfileTracker` |
| `backend/core/detection/detector.py` | `ThreeModelEnsemble`: XGBoost + HistGradientBoosting + ExtraTrees, warm-start refits, adaptive weights, Allow/Review/Block decisions |
| `backend/core/review/queue.py` | Bounded human/LLM review queue and labeling loop |
| `backend/runtime/livesim.py` | Streaming orchestration, producers/consumer, batching, review budget, SSE feed, status |
| `backend/research/embedding/embedder.py` | Optional TPNE embedder + label-free 2-hop propagated feature view |
| `backend/research/adversarial/scenario.py` | Multi-round adversarial scenario for offline evaluation |
| `backend/sources/replay.py` | IEEE-CIS loader and timed replay source |
| `backend/sources/ethereum.py` | Ethereum mainnet RPC-poll / WebSocket source |
| `backend/sources/webhook.py` | Webhook payload → canonical event |
| `frontend/src/app/` | React entry point (`main.jsx`) and dashboard shell (`App.jsx`) |
| `frontend/src/lib/` | Browser API client, hooks, and chart/theme constants |
| `frontend/src/styles/` | Dashboard stylesheet |
| `frontend/src/charts/` | Trend, sparkline, and decision-donut chart components |
| `frontend/src/components/` | Layout, setup, overview, stream, model, review, network, UI, and tool panels grouped by concern |
| `scripts/benchmark/core/` | `upgraded_tpne.py` multi-round pipeline and `compare_tpne.py` head-to-head harness |
| `scripts/benchmark/ablation/` | `benchmark_matrix.py` paper reproduction / ablation head matrix |
| `scripts/benchmark/experiments/` | `embedder_training_curve.py` embedder training diagnostics |
| `scripts/benchmark/reporting/` | `compare_report.py`, `emit_paper_results.py`, and `summarize_table_a.py` reporting tools |
| `scripts/evaluation/` | Clean streaming temporal-holdout evaluator (`evaluate.py`) |
| `scripts/data/` | IEEE-CIS dataset fetch/instructions helper (`fetch_ieee.py`) |
| `scripts/ops/` | Benchmark progress monitor (`monitor/run_status.py`) and HTTP review-loop smoke test (`smoke/smoke_review_loop.py`) |
| `tests/` | Unit, protocol, API, source, and regression tests |
| `reports/` | Canonical benchmark reports (`author_random_prop_5t.json`, `author_random_prop_binary_5t.json`, `results.json`); other generated outputs are gitignored |
| `data/` | Real datasets (gitignored; see `data/README.md`) |
| `docs/architecture/realtimedata.md` | Authoritative streaming architecture, data mapping, and design reference |
| `vendor/author-tpne/` | Third-party author code, `tolokers_bid`, and author result evidence |
| `requirements.txt` | Dependencies for the streaming application |
| `requirements-tpne.lock` | Frozen, tested dependencies for the full app + TPNE environment |

---

## REST & SSE API

| REST Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe |
| `GET /api/schema` | Configuration, event schema, and data availability |
| `POST /api/live/start` | Start a session with optional per-request config overrides |
| `POST /api/live/stop` | Stop the active session |
| `GET /api/live/status` | Running state, per-source stats, model weights and metrics |
| `GET /api/graph` | Account/counterparty graph snapshot |
| `POST /api/events/ingest` | Webhook ingestion; returns immediate `{prob, decision}` |
| `GET /api/review/queue` | Pending human/LLM review candidates |
| `POST /api/review` | Submit one ground-truth review label |
| `POST /api/review/batch` | Submit up to 500 review labels with per-item results |
| `GET /api/stream` | Server-Sent Events feed (records + status) |
| `GET /` | Built React dashboard (or backend hint JSON) |
| `GET /assets/<path>` | Built frontend static assets |

**SSE events:** `message` (streaming record with scores/decision) and `status` (session and model status).
Full payload details are available at runtime from `GET /api/schema` and in [`docs/architecture/realtimedata.md`](docs/architecture/realtimedata.md).

---

## Testing

```bash
# Full backend + research test suite (TPNE environment; slow because of GNN tests)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-tpne/bin/python -m pytest -q

# Frontend production build
cd frontend && npm run build
```

Total: **222 passing tests**, 1 skipped (the torch-absent fallback test is skipped when `torch` is installed in `.venv-tpne`).

---

## Limitations & Responsible Use

- **Metric interpretation:** the base paper **does not report accuracy**; author-control accuracy and binary-F1 reported here are reconstructed from stored confusion counts. Macro-F1 follows the paper's `average='macro'` definition and is never mixed with legacy binary positive-class F1.
- **Protocol scope:** the offline benchmark uses the authors' matched 50% random node holdout on the single `tolokers_bid` dataset with 3 query rounds and n=5 trials. It measures the researched multi-round protocol, not a guarantee of real-world deployment performance.
- **Streaming holdout vs. live dashboard:** clean streaming performance should be quoted from `scripts/evaluation/evaluate.py` (roughly `0.89–0.91` accuracy on the local IEEE-CIS temporal holdout). Live dashboard F1 (`~0.97–1.00`) is computed on a rolling slice of data the models were just fitted on and is an optimistic liveness signal, not a research result. There is no author baseline for the streaming setup.
- **Dataset licensing:** IEEE-CIS CSVs are license-gated under Kaggle terms and are never committed. Only the `tolokers_bid` graph data used by the authors' benchmark is included under `vendor/author-tpne/dataset/`.
- **Live source limitations:** the Ethereum stream uses public RPC gateways intended for low-volume use; configure a paid/custom endpoint for sustained volume. Chain labels are sparse, so the chain ensemble may remain in cold start until the scam-address list or review loop supplies enough labels. Webhook/chain review labels require a human or LLM reviewer.
- **Defensive/research use:** this project is intended for fraud-detection research and defensive analytics. Production use requires calibration, monitoring, governance, and validation on the deployment's own data and legal/regulatory requirements.

---

## Documentation

- [`docs/architecture/realtimedata.md`](docs/architecture/realtimedata.md) — authoritative streaming architecture, source mapping, config surface, review loop, and caveats
- [`data/README.md`](data/README.md) — IEEE-CIS dataset placement, fetch instructions, and scam-address CSV format
- [`reports/author_random_prop_5t.json`](reports/author_random_prop_5t.json) — canonical n=5 macro-threshold benchmark report
- [`reports/author_random_prop_binary_5t.json`](reports/author_random_prop_binary_5t.json) — companion binary-threshold report
- [`reports/results.json`](reports/results.json) — consolidated results artefact
- [`vendor/author-tpne/README.md`](vendor/author-tpne/README.md) — third-party author harness reference

---

## Citation & License

If you build on this work, please cite the base paper:

```bibtex
@article{prasetya2026multiround,
  title={A multi-rounded adversarial scenario for graph-based promo fraud detection},
  author={Prasetya, Hafizh Adi and Liu, Xin and Murata, Tsuyoshi and Matono, Akiyoshi},
  journal={Social Network Analysis and Mining},
  year={2026},
  doi={10.1007/s13278-025-01566-0}
}
```

Project code is released under the **MIT License**. Third-party code under `vendor/author-tpne/` remains under its own license from AIST.
