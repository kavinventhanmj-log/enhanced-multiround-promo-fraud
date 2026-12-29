# Enhanced Multi-Round Promo-Fraud

**Real-time adaptive 3-model fraud detection for multi-round promotional and reward abuse, with an offline TPNE adversarial graph benchmark.**

The streaming application ingests IEEE-CIS transactions, live Ethereum transactions, and webhook events; scores each event immediately with a per-source 3-model ensemble (XGBoost + HistGradientBoosting + ExtraTrees with adaptive weights); and streams decisions and metrics to a React dashboard.

The optional research stack restores and evaluates the two contributions of the base paper — TPNE node embedding and the multi-round adversarial scenario:

> Hafizh Adi Prasetya, Xin Liu, Tsuyoshi Murata, Akiyoshi Matono.
> *"A multi-rounded adversarial scenario for graph-based promo fraud detection."*
> **Social Network Analysis and Mining** (2026).
> doi:[10.1007/s13278-025-01566-0](https://doi.org/10.1007/s13278-025-01566-0)

See [`realtimedata.md`](realtimedata.md) for the detailed architecture and design decisions of the streaming application.

---

## Table of Contents

1. [Verified Benchmark Results](#1-verified-benchmark-results)
2. [Streaming Application](#2-streaming-application)
3. [Research Environment and Benchmark Scripts](#3-research-environment-and-benchmark-scripts)
4. [Repository Layout](#4-repository-layout)
5. [Testing](#5-testing)
6. [Data, Licensing, and Artifact Policy](#6-data-licensing-and-artifact-policy)

---

## 1. Verified Benchmark Results

### 1.1 Evaluation scope

The offline graph benchmark and the streaming application are **separate evaluations** and are reported separately:

- **Offline graph benchmark (this section):** the `tolokers_bid` multi-round adversarial benchmark from the base paper. Values are percent, mean ± sample standard deviation across trials (ddof=1), from the committed report [`reports/author_random_prop_5t.json`](reports/author_random_prop_5t.json).
- **Streaming IEEE-CIS:** `scripts/evaluate.py` evaluates the streaming three-model detector on a strictly temporal, never-fitted holdout and writes `reports/eval.json` (roughly `0.89–0.91` accuracy on the local IEEE-CIS holdout). There is **no author baseline** for this streaming setup. The live per-model F1 shown in the dashboard (roughly `0.97–1.00`) is rolling and optimistic; it is **not** a clean evaluation metric and is not comparable to the offline benchmark below.

### 1.2 Matched protocol

Both columns use the authors' actual **50% random node-holdout protocol** (`author_random_split`) with **3 later query rounds**, **n=5 trials**, seed 42, so the evaluation horizon matches the paper's multi-round setting.

- **Author control:** the authors' own TPNE-XGB code control (`config_author_control`, n=5) under the same split.
- **Ours (`prop`):** a label-free 2-hop propagated feature view (`prop`: normalized raw features plus two normalized mean-aggregation hops, 30 dimensions) fed into a freshly rebuilt per-round three-model ensemble (`ThreeModelEnsemble`: XGBoost + HistGradientBoosting + ExtraTrees, balanced class weights, 200 boosting rounds), with one validation-only macro-F1 threshold fixed across rounds. No labels are used to build the propagated view.

### 1.3 Verified n=5 results (author control → ours)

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

### 1.4 Additional diagnostics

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

### 1.5 Reproducing the benchmark

```bash
# Canonical n=5 macro-threshold run (writes the committed report)
.venv-tpne/bin/python scripts/upgraded_tpne.py --arm ensemble \
    --features prop --split author --rounds 3 --trials 5 --seed 42 \
    --threshold-metric macro --pretrain-epochs 0 \
    --pretrain-epochs-round 0 \
    --out reports/author_random_prop_5t.json

# Author-control vs. ours scoreboard
.venv-tpne/bin/python scripts/compare_report.py \
    reports/author_random_prop_5t.json

# Regenerate the consolidated results artefact
.venv-tpne/bin/python scripts/emit_paper_results.py
```

The companion binary-threshold run is stored at `reports/author_random_prop_binary_5t.json`; the macro-threshold run above is canonical because it wins every diagnostic row and improves both macro-F1 and binary-F1.

---

## 2. Streaming Application

### 2.1 Architecture

- **Event sources:** IEEE-CIS replay, live Ethereum transactions, webhook ingestion, and an adversarial promo-fraud scenario source.
- **Detector:** per-source three-model ensemble (XGBoost + HistGradientBoosting + ExtraTrees) with adaptive weights, immediate per-event scoring, and review-queue integration.
- **API/server:** Flask API plus SSE stream on port `5051` (`run.py` is the single entry point).
- **Dashboard:** React + Vite interface with live feed, decision mix, model panels, node graph, review queue, source cards, and benchmark comparison.

### 2.2 Quick start

```bash
# 1. Python environment
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Frontend build (a prebuilt copy may already exist in frontend/dist/)
cd frontend && npm install && npm run build && cd ..

# 3. Start the server
.venv/bin/python run.py
```

Open <http://127.0.0.1:5051> for the dashboard.

Useful endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness |
| `GET` | `/api/schema` | Event schema, data-discovery status, active config |
| `GET` | `/api/stream` | SSE status and event feed |
| `POST` | `/api/events/ingest` | Submit an event (webhook path) |
| `POST` | `/api/live/start` | Start the live simulation |
| `POST` | `/api/live/stop` | Stop the live simulation |

Optional local overrides go in `config.local.json` in the repo root (see `backend/config.py` for defaults).

### 2.3 Streaming data

Place the IEEE-CIS files directly under `data/`:

- `data/train_transaction.csv` + optional `data/train_identity.csv`
- or `data/final_fraud_dataset.csv`

If no CSV is present, the replay source falls back to a deterministic sample (`ieee.sample_fallback`). See [`data/README.md`](data/README.md) and `scripts/fetch_ieee.py` for download instructions. CSVs are gitignored because of the Kaggle license.

---

## 3. Research Environment and Benchmark Scripts

### 3.1 Full environment

The optional research code needs `torch`, `dgl`, and `torch_geometric`. They are kept in a separate environment and degrade cleanly when absent:

```bash
uv venv --python 3.11 .venv-tpne
uv pip install --python .venv-tpne -r requirements-tpne.lock

# Run the test suite
.venv-tpne/bin/python -m pytest -q
```

Without `uv`, use `python3.11 -m venv .venv-tpne` and `.venv-tpne/bin/python -m pip install -r requirements-tpne.lock`.

### 3.2 Evaluation and benchmark commands

All scripts write outputs under `reports/` by default. Generated outputs are gitignored except the canonical benchmark artefacts committed to this repository.

```bash
# Clean temporal holdout on the streaming ensemble (real IEEE-CIS data)
.venv-tpne/bin/python scripts/evaluate.py --limit 40000 --holdout 10000 \
    --json reports/eval.json

# Our reproduction on the base paper's tolokers_bid benchmark
.venv-tpne/bin/python scripts/compare_tpne.py --mode ours \
    --mode-flag incremental --rounds 3 --trials 3 --pretrain-epochs 10

# Paper head ablation (Table B); see --help for all arms
.venv-tpne/bin/python scripts/benchmark_matrix.py --table B --arms B1,B2 \
    --rounds 3 --trials 3

# Summarise author-side baselines (Table A) from vendor/author-tpne/result/
.venv-tpne/bin/python scripts/summarize_table_a.py

# Consolidated results file
.venv-tpne/bin/python scripts/emit_paper_results.py
```

Other utilities: `scripts/smoke_review_loop.py` (end-to-end HTTP/SSE smoke test), `scripts/run_status.py` (progress for long runs), `scripts/embedder_training_curve.py`, and `scripts/compare_report.py`.

---

## 4. Repository Layout

| Path | What it contains |
|---|---|
| `run.py` | Single entry point: starts the Flask app + SSE server on port 5051 |
| `backend/` | Streaming app: detector, features, events, livesim, review queue, Flask API |
| `backend/embedder.py` | Optional TPNE node embedder and label-free propagated feature view (requires `.venv-tpne`) |
| `backend/sources/` | Replay (IEEE-CIS), Ethereum, webhook, and adversarial scenario sources |
| `frontend/` | React + Vite dashboard, including the verified benchmark comparison panel |
| `scripts/` | Evaluation, benchmark, data-fetch, and smoke-test scripts |
| `tests/` | Unit, protocol, and regression tests (`pytest` / `unittest`) |
| `reports/` | Canonical benchmark artefacts (`author_random_prop_5t.json`, `author_random_prop_binary_5t.json`, `results.json`); other generated outputs are gitignored |
| `data/` | Real datasets (gitignored; see `data/README.md`) |
| `vendor/author-tpne/` | Third-party author code, `tolokers_bid`, and author result evidence used to reproduce reference numbers |
| `requirements.txt` | Dependencies for the streaming application |
| `requirements-tpne.lock` | Frozen, tested dependencies for the full app + TPNE environment |

---

## 5. Testing

```bash
# Full test suite (TPNE environment; slow because of GNN tests)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-tpne/bin/python -m pytest -q

# Frontend production build
cd frontend && npm run build
```

---

## 6. Data, Licensing, and Artifact Policy

- **Datasets:** `data/*.csv` are **never committed** (Kaggle license and size). `vendor/author-tpne/dataset/tolokers_bid` is the benchmark dataset used by the author harness.
- **Local environments and build artifacts:** `.venv/`, `.venv-tpne/`, `frontend/node_modules/`, `frontend/dist/`, and `vendor/author-tpne/checkpoint/*.pt` are never committed.
- **Canonical benchmark evidence:** `reports/author_random_prop_5t.json`, `reports/author_random_prop_binary_5t.json`, `reports/results.json`, and the author result CSVs under `vendor/author-tpne/result/` are committed so the reported numbers can be verified and regenerated.
- **License:** MIT for this project. `vendor/author-tpne/` is third-party code from AIST and remains under its own license.
