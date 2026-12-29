#!/usr/bin/env python
"""Author-vs-ours scoreboard for the multi-round adversarial fraud benchmark.

The author's numbers are their own five-trial control, reproduced from
``vendor/author-tpne/result/config_author_control`` with the authors' own
metric definitions (``extract_metrics.py::round_metrics``):

    macro-F1 (the paper's ``eval_and_print`` uses ``average='macro'``):
        RT-f1_0 start   66.56 +/- 0.75
        RT-f1_0 end     67.49 +/- 2.24
        RT-f1_0 gap      0.93 +/- 1.58
        RT-avg_f1       57.09 +/- 2.33
        final macro-F1  55.39 +/- 2.62
        final accuracy  70.94 +/- 1.53
        final precision 31.01 +/- 4.16
        final recall    27.50 +/- 5.62
        final ROC-AUC   64.00 +/- 5.63 (percent)

    binary positive-class F1 (derived from the stored confusion counts, since
    our harness historically computed ``average='binary'``):
        RT-f1_0 start   48.30 +/- 1.57
        RT-f1_0 end     50.40 +/- 3.52
        RT-f1_0 gap      2.10 +/- 2.42
        RT-avg_f1       32.38 +/- 4.20
        final binary-F1 29.06 +/- 4.81

Both F1 definitions are reported separately so a macro number is never put
against a binary one.  Accuracy is distinct from F1/recall/precision/AUC; the
base paper does not report accuracy, so the author accuracy above is derived
from the stored confusion matrices and marked as derived in the output.
Precision/recall/accuracy/AUC are threshold-based or ranking metrics and are
shared by both F1 definitions.

    python scripts/benchmark/reporting/compare_report.py
    python scripts/benchmark/reporting/compare_report.py reports/author_random_prop_5t.json
"""

import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmark", "core"))

#: Author control (n=5), percent.  Values are reproduced from the stored
#: per-trial CSV; ``final_accuracy`` and the binary-F1 rows are derived from
#: its confusion counts (tp/fp/tn/fn) because the paper reports macro-F1 only.
AUTHOR = {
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
    "RT-recall_0": (27.50, 5.62),       # final-query recall
    "final_precision": (31.01, 4.16),
    "final_accuracy": (70.94, 1.53),    # derived from author confusion counts
    "final_auc": (64.00, 5.63),
    "round0_recall": (50.54, 4.82),
    "round0_precision": (46.59, 2.54),
    "round0_accuracy": (76.56, 1.48),   # derived from author confusion counts
    "round0_auc": (79.29, 0.89),
    "retention_recall": (55.07, 5.14),
    "retention_precision": (46.62, 3.61),
    "retention_accuracy": (76.49, 1.90),
    "retention_auc": (76.10, 3.12),
}

GROUPS = [
    ("Macro-F1 (paper definition: sklearn average='macro')", [
        ("RT-macro_f1_0_start", "round-0 F1 (initial)"),
        ("RT-macro_f1_0_end", "round-0 F1 (final retention)"),
        ("RT-macro_f1_0_gap", "round-0 F1 gap (forgetting)"),
        ("RT-macro_avg_f1_t>0", "average on-round F1"),
        ("final_macro_f1", "final-round macro-F1"),
    ]),
    ("Binary positive-class F1 (our harness legacy definition)", [
        ("RT-f1_0_start", "round-0 F1 (initial)"),
        ("RT-f1_0_end", "round-0 F1 (final retention)"),
        ("RT-f1_0_gap", "round-0 F1 gap (forgetting)"),
        ("RT-avg_f1_t>0", "average on-round F1"),
        ("final_binary_f1", "final-round binary-F1"),
    ]),
    ("Shared final-round query metrics (precision/recall/accuracy/AUC)", [
        ("RT-recall_0", "final recall"),
        ("final_precision", "final precision"),
        ("final_accuracy", "final accuracy *"),
        ("final_auc", "final ROC-AUC"),
    ]),
    ("Round-0 and retention diagnostics", [
        ("round0_recall", "round-0 recall"),
        ("round0_precision", "round-0 precision"),
        ("round0_accuracy", "round-0 accuracy *"),
        ("round0_auc", "round-0 ROC-AUC"),
        ("retention_recall", "retention recall"),
        ("retention_precision", "retention precision"),
        ("retention_accuracy", "retention accuracy *"),
        ("retention_auc", "retention ROC-AUC"),
    ]),
]

# Every row is "higher is better" -- including the gap, which is defined as
# retention_end - round0_start, so a larger gap means the round-0 nodes were
# retained (or improved) better after the later rounds.
HIGHER_IS_BETTER = {k: True for k in AUTHOR}


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = 100 * sum(xs) / len(xs)
    s = 100 * st.stdev(xs) if len(xs) > 1 else 0.0
    return m, s


def load(path):
    if os.path.isabs(path):
        return json.load(open(path))
    return json.load(open(os.path.join(ROOT, path)))


def _summary(rec):
    """Top-level summary for new reports; recompute for legacy reports."""
    if "per_trial" not in rec:
        return rec
    try:
        from compare_tpne import rt_metrics
        computed = rt_metrics(rec["per_trial"])
    except Exception:                                    # noqa: BLE001
        return rec
    merged = dict(computed)
    merged.update({k: v for k, v in rec.items() if v is not None})
    return merged


def block(name, path, rec):
    summary = _summary(rec)
    n = len(rec.get("per_trial", []))
    print(f"\n{'='*88}\n{name}   ({os.path.basename(path)}, n={n}, "
          f"rounds={rec.get('n_rounds')})\n{'='*88}")
    wins = ties = losses = 0
    for title, rows in GROUPS:
        print(f"\n-- {title}")
        print(f"{'Metric':<30}{'Author':>17}{'Ours':>19}{'Delta':>10}  verdict")
        print("-" * 88)
        for key, label in rows:
            am, asd = AUTHOR[key]
            ov, osd = summary.get(key), summary.get(key + "_std")
            if ov is None:
                print(f"{label:<30}{am:>10.2f} ±{asd:<5.2f}{'n/a':>19}")
                continue
            om, osd = 100.0 * float(ov), 100.0 * float(osd or 0.0)
            d = om - am
            better = (d > 0) if HIGHER_IS_BETTER[key] else (d < 0)
            if abs(d) < 0.5:
                mark, ties = "~", ties + 1
            elif better:
                mark, wins = "WIN", wins + 1
            else:
                mark, losses = "LOSS", losses + 1
            print(f"{label:<30}{am:>10.2f} ±{asd:<5.2f}"
                  f"{om:>11.2f} ±{osd:<5.2f}{d:>+10.2f}  {mark}")
        print("-" * 88)
    print(f"\n  scoreline: {wins} win, {ties} tie, {losses} loss")
    print("  * accuracy is reported separately from F1/recall/precision/AUC;")
    print("    the base paper does not report it, so the author value is")
    print("    derived from the stored confusion matrices.")
    print("  Binary-F1 author values are likewise derived from confusion counts;")
    print("  macro-F1 is the authors' own reported F1 definition.")
    return wins, ties, losses


def main():
    args = sys.argv[1:]
    if args:
        paths = args
    else:
        paths = sorted(glob.glob(os.path.join(ROOT, "reports", "*.json")))
        paths = [p for p in paths
                 if os.path.getmtime(p) > os.path.getmtime(__file__) - 86400 * 7]
    if not paths:
        print("no report files given and none recently modified")
        return 0
    for p in paths:
        try:
            rec = load(p)
        except Exception as e:                        # noqa: BLE001
            print(f"skip {p}: {e}")
            continue
        if "per_trial" not in rec:
            continue
        block(os.path.basename(p), p, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
