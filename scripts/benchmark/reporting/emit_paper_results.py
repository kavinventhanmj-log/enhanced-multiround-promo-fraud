#!/usr/bin/env python
"""Emit the consolidated results file from every measured artefact.

The conference paper quotes numbers. Hand-copying them is how a previous draft
came to contain figures that traced to no artefact at all (one of them turned
out to be a single trial of a run later retracted as train-on-test). This
script makes every published number regenerate from a file with one command.

Sources
-------
``author``
    The authors' own code, `vendor/author-tpne/result/config_author_control`,
    scored with their own `extract_metrics.py`.
``table_a``
    Baseline breadth: the nine models in the authors' `MODEL_DICT`, run
    through their harness. See `scripts/benchmark/reporting/summarize_table_a.py`.
``table_b``
    The head ablation: TPNE embedding fixed, detection layer varied.
    See `scripts/benchmark/ablation/benchmark_matrix.py`.
``author_random`` / ``ours_legacy``
    Our pipeline reports under the authors' 50% random holdout protocol.
    F1 is stored separately as positive-class (``RT-f1_*``) and the paper's
    macro definition (``RT-macro_f1_*``).

    python scripts/benchmark/reporting/emit_paper_results.py
"""

import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "reports", "results.json")

AUTHOR = {  # reproduced by the authors' extract_metrics.py, percent
    "RT-macro_f1_0_start": (66.56, 0.75),
    "RT-macro_f1_0_end": (67.49, 2.24),
    "RT-macro_f1_0_gap": (0.93, 1.58),
    "RT-macro_avg_f1_t>0": (57.09, 2.33),
    "final_macro_f1": (55.39, 2.62),
    "RT-f1_0_start": (48.30, 1.57),
    "RT-f1_0_end": (50.40, 3.52),
    "RT-f1_0_gap": (2.10, 2.42),
    "RT-avg_f1_t>0": (32.38, 4.20),
    "final_binary_f1": (29.06, 4.81),
    "RT-recall_0": (27.50, 5.62),
    "final_precision": (31.01, 4.16),
    "final_accuracy": (70.94, 1.53),
    "final_auc": (64.00, 5.63),
    "round0_recall": (50.54, 4.82),
    "round0_precision": (46.59, 2.54),
    "round0_accuracy": (76.56, 1.48),
    "round0_auc": (79.29, 0.89),
    "retention_recall": (55.07, 5.14),
    "retention_precision": (46.62, 3.61),
    "retention_accuracy": (76.49, 1.90),
    "retention_auc": (76.10, 3.12),
}
AUTHOR_N = 5

#: F1 definitions are kept apart: ``RT-f1_*`` / ``final_binary_f1`` are
#: positive-class (average='binary'), the ``macro`` keys are the paper's
#: average='macro'.  Precision/recall/accuracy/AUC are shared.
SERIES = {
    "RT-f1_0_start": lambda t: t["round0"]["f1_initial"],
    "RT-f1_0_end": lambda t: t["rounds"][-1]["f1_round0_nodes"],
    "RT-avg_f1_t>0": lambda t: (sum(r["f1_query"] for r in t["rounds"])
                                / len(t["rounds"])),
    "RT-avg_f1_strict_parity": lambda t: (
        sum(r["f1_query"] for r in t["rounds"][:2]) / max(1, len(t["rounds"][:2]))),
    "final_binary_f1": lambda t: t["rounds"][-1]["f1_query"],
    "RT-macro_f1_0_start": lambda t: t["round0"].get("macro_f1_initial"),
    "RT-macro_f1_0_end": lambda t: t["rounds"][-1].get("macro_f1_round0_nodes"),
    "RT-macro_avg_f1_t>0": lambda t: (
        sum(r["macro_f1_query"] for r in t["rounds"])
        / len(t["rounds"])),
    "RT-macro_avg_f1_strict_parity": lambda t: (
        sum(r["macro_f1_query"] for r in t["rounds"][:2])
        / max(1, len(t["rounds"][:2]))),
    "final_macro_f1": lambda t: t["rounds"][-1].get("macro_f1_query"),
    "RT-recall_0": lambda t: t["rounds"][-1]["recall_query"],
    "final_precision": lambda t: t["rounds"][-1].get("precision_query"),
    "final_accuracy": lambda t: t["rounds"][-1].get("accuracy_query"),
    "final_auc": lambda t: t["rounds"][-1].get("auc_query"),
    "round0_recall": lambda t: t["round0"].get("recall"),
    "round0_precision": lambda t: t["round0"].get("precision"),
    "round0_accuracy": lambda t: t["round0"].get("accuracy"),
    "round0_auc": lambda t: t["round0"].get("auc"),
    "retention_recall": lambda t: t["rounds"][-1].get("recall_round0_nodes"),
    "retention_precision": lambda t: t["rounds"][-1].get("precision_round0_nodes"),
    "retention_accuracy": lambda t: t["rounds"][-1].get("accuracy_round0_nodes"),
    "retention_auc": lambda t: t["rounds"][-1].get("auc_round0_nodes"),
    "recall_at_p30": lambda t: t["rounds"][-1].get("recall_at_p30"),
    "recall_at_p50": lambda t: t["rounds"][-1].get("recall_at_p50"),
}


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": round(100 * sum(xs) / len(xs), 2),
            "std": round(100 * st.stdev(xs), 2) if len(xs) > 1 else 0.0,
            "n": len(xs)}


def metrics(per_trial, source, extra=None):
    out = {"n": len(per_trial), "source": source}
    if extra:
        out.update(extra)
    for k, fn in SERIES.items():
        vals = []
        for t in per_trial:
            try:
                vals.append(fn(t))
            except (KeyError, IndexError, TypeError, ZeroDivisionError):
                pass
        out[k] = ms(vals)
    for name, key, end_key in (
            ("RT-f1_0_gap", "f1_initial", "f1_round0_nodes"),
            ("RT-macro_f1_0_gap", "macro_f1_initial",
             "macro_f1_round0_nodes")):
        gaps = []
        for t in per_trial:
            try:
                gaps.append(t["rounds"][-1][end_key]
                            - t["round0"][key])
            except (KeyError, IndexError, TypeError):
                pass
        out[name] = ms(gaps)
    worst = []
    for t in per_trial:
        f = [r["f1_query"] for r in t.get("rounds", [])]
        if f:
            worst.append(min(f))
    out["worst_round_f1"] = ms(worst)
    return out


def load_matrix_b():
    """Table B - the head ablation."""
    p = os.path.join(ROOT, "reports", "matrix_B.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    out = {"_partial": bool(d.get("partial")),
           "design": d.get("design"),
           "protocol": d.get("protocol"),
           "config": d.get("config"),
           "arms": {}}
    for arm, r in d.get("results", {}).items():
        out["arms"][arm] = dict(
            metrics(r.get("per_trial", []),
                    f"reports/matrix_B.json#{arm}",
                    extra={"label": r.get("label")}),
        )
    return out


def load_table_a():
    """Table A - baseline breadth, from the authors' own harness."""
    p = os.path.join(ROOT, "reports", "table_A.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {"source": d.get("source"), "dataset": d.get("dataset"),
            "n_trials": d.get("n_trials"), "metrics": d.get("metrics")}


def main():
    payload = {
        "_comment": ("Generated by scripts/benchmark/reporting/emit_paper_results.py. Do not "
                     "hand-edit; regenerate instead. Every value traces to a "
                     "file in reports/ or vendor/."),
        "author": {"source": "vendor/author-tpne/result/config_author_control",
                   "n": AUTHOR_N,
                   "metrics": {k: {"mean": v[0], "std": v[1]}
                               for k, v in AUTHOR.items()}},
    }

    names = sys.argv[1:] or ["author_random_prop_5t",
                             "fixed_masks_embed_3t", "fixed_masks_raw_3t",
                             "best_raw_3t"]
    legacy = {}
    for n in names:
        p = os.path.join(ROOT, "reports", f"{n}.json")
        if not os.path.exists(p):
            print(f"  skip {n}: not found", file=sys.stderr)
            continue
        rec = json.load(open(p))
        extra = {"rounds": rec.get("n_rounds") or rec.get("rounds")}
        for k in ("features", "split", "threshold_metric", "arm",
                  "trials", "pretrain_epochs"):
            if rec.get(k) is not None:
                extra[k] = rec[k]
        legacy[n] = metrics(rec.get("per_trial", []), f"reports/{n}.json",
                            extra=extra)
        print(f"  {n}: binary_f1_0={legacy[n]['RT-f1_0_start']} "
              f"macro_f1_0={legacy[n]['RT-macro_f1_0_start']} "
              f"avg_binary={legacy[n]['RT-avg_f1_t>0']} "
              f"avg_macro={legacy[n]['RT-macro_avg_f1_t>0']}",
              file=sys.stderr)
    if legacy:
        payload["ours_legacy"] = legacy

    ta = load_table_a()
    if ta:
        payload["table_a"] = ta
        print(f"  table_a: {len(ta['metrics'])} models", file=sys.stderr)
    tb = load_matrix_b()
    if tb:
        payload["table_b"] = tb
        print(f"  table_b: {len(tb['arms'])} arms"
              f"{' (partial)' if tb['_partial'] else ''}", file=sys.stderr)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, "w"), indent=1)
    print(f"wrote {os.path.relpath(OUT, ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()