#!/usr/bin/env python
"""Summarise an author-side result directory into Table A.

Reads the CSVs written by ``vendor/author-tpne/scripts/main.py`` and applies
the paper's own metric definitions (``extract_metrics.py::round_metrics``,
which mirrors ``src/utils/nb_utils.py::get_metric_df``) to every model in the
run.  Output is a Table-A-shaped JSON plus a printed table.

This exists so the baseline breadth comparison runs through the **authors' own
harness**.  Re-implementing nine models in our harness would measure our
re-implementations, not their baselines, and the resulting comparison would say
nothing about their paper.

    python scripts/benchmark/reporting/summarize_table_a.py \
        vendor/author-tpne/result/config_author_baselines \
        --out reports/table_A.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "vendor" / "author-tpne" / "scripts"))

# model_name in the CSV -> the label the paper uses in Tables 4/5
PAPER_NAMES = {
    "GCN": "GCN", "GCNII": "GCNII", "GraphSAGE": "GraphSAGE", "GIN": "GIN",
    "GAT": "GAT", "BWGNN": "BWGNN", "GHRN": "GHRN",
    "XGB": "XGB", "XGB-SP": "TPNE-XGB",
}

METRICS = ["RT-f1_0_start", "RT-f1_0_end", "RT-f1_0_gap", "RT-avg_f1_t>0",
           "RT-recall_0", "final_precision", "final_auc"]


def summarize(path):
    import pandas as pd
    from extract_metrics import load_result, round_metrics

    df = load_result(str(path))
    # key_width=None: the grouping key must stay the FULL joined config string.
    # It is ~700 chars and model_name sits at ~position 25, so truncating it to
    # 60 collapses all nine models into one blended row.
    per_trial = round_metrics(df, key_width=None)
    if per_trial.empty:
        raise SystemExit(f"no multi-round rows matched under {path!r}")

    model_of = _model_key(df)
    per_trial = per_trial.assign(model=per_trial["_cfg_full"].map(model_of))

    rows = {}
    for name, grp in per_trial.groupby("model"):
        n = int(grp["trial"].nunique())
        entry = {"paper_name": PAPER_NAMES.get(name, name),
                 "model_name": name, "n_trials": n,
                 "rounds": int(grp["n_rounds"].max())}
        for m in METRICS:
            entry[m] = {"mean": round(float(grp[m].mean()), 2),
                        "std": round(float(grp[m].std(ddof=0)), 2)}
        rows[name] = entry
    return rows, per_trial


def _model_key(df):
    """Map the collapsed ``config`` string back to a model name.

    Must use the SAME config-column selection and the same
    (model_name, trial) variation filter as ``extract_metrics.round_metrics``,
    otherwise the two keys disagree and the map comes back empty.
    """
    drop = {"round", "eval_type", "time", "trial", "timestamp", "Unnamed: 0",
            "tp", "fp", "tn", "fn", "rec", "prec", "f1", "auc", "mf1",
            "recon_loss", "weighted_recon_loss", "disen_loss",
            "weighted_disent_loss", "temp_loss", "weighted_temp_loss",
            "final_loss", "predicted_pos", "predicted_pos_og",
            "prediction_speed", "num_nodes", "num_edges", "ce_weight"}
    cfg_cols = [c for c in df.columns if c not in drop
                and not c.startswith("Unnamed")]
    s = df[cfg_cols].astype(str)
    grid = ["model_name"] if "model_name" in df.columns else []
    part = [df["trial"]] + [df[g] for g in grid]
    varying = [c for c in cfg_cols if s.groupby(part)[c].nunique().max() > 1]
    cfg_cols = [c for c in cfg_cols if c not in varying]
    key = df[cfg_cols].astype(str).agg("|".join, axis=1)
    model = df["model_name"].astype(str) if "model_name" in df.columns else None
    out = {}
    for k, m in zip(key, model if model is not None else [""] * len(df)):
        out.setdefault(k, m)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?",
                    default=str(ROOT / "vendor" / "author-tpne" / "result"
                                / "config_author_baselines"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "table_A.json"))
    args = ap.parse_args()

    rows, per_trial = summarize(args.path)
    out = {
        "_comment": ("Table A - baseline breadth, produced by the authors' own "
                     "harness (vendor/author-tpne/scripts/main.py) and scored "
                     "with the authors' own metric code. tolokers_bid is the "
                     "only publicly released dataset; the paper uses six."),
        "source": str(args.path),
        "dataset": "tolokers_bid",
        "n_trials": int(per_trial["trial"].nunique()),
        "metrics": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    order = [m for m in ("GCN", "GCNII", "GraphSAGE", "GIN", "GAT", "BWGNN",
                         "GHRN", "XGB", "XGB-SP") if m in rows]
    hdr = (f"{'model':<11}{'label':<10}{'n':>3}{'RT-f1_0':>16}"
           f"{'RT-avg_f1':>17}{'RT-recall':>16}")
    print("\n" + "=" * len(hdr))
    print("Table A - all nine author-implemented models, authors' own harness")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for m in order:
        e = rows[m]
        def f(k):
            v = e[k]
            return f"{v['mean']:.1f}+-{v['std']:.1f}"
        print(f"{m:<11}{e['paper_name']:<10}{e['n_trials']:>3}"
              f"{f('RT-f1_0_start'):>16}{f('RT-avg_f1_t>0'):>17}"
              f"{f('RT-recall_0'):>16}")
    print("=" * len(hdr))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())