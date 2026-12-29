#!/usr/bin/env python
"""Progress monitor for the long benchmark runs.

Table A runs the authors' own harness over nine models; Table B runs the
paired head ablation. Both are multi-hour on a 4-core / 7 GB / no-GPU box, so
this reports what has finished without needing either job to be foreground.

    python scripts/ops/monitor/run_status.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"


def _alive(pattern):
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True,
                             text=True, timeout=10).stdout
        return len([x for x in out.split() if x])
    except Exception:                                   # noqa: BLE001
        return 0


def table_a():
    print("=" * 74)
    print("Table A - 9 author models via the authors' own harness")
    print("=" * 74)
    log = REPORTS / "tableA.log"
    if not log.exists():
        print("  no log yet")
        return
    txt = log.read_text(errors="replace")
    # the harness stamps the model onto every "Saving model" block
    models = re.findall(r"model_name[:=]\s*'?([A-Za-z\-]+)'?", txt)
    runs = txt.count("STARTING MODEL TRAINING")
    trials = re.findall(r"Trial\s+(\d+)", txt)
    print(f"  training blocks started : {runs}")
    print(f"  distinct model names seen: {sorted(set(models)) or 'n/a'}")
    print(f"  log lines               : {len(txt.splitlines())}")
    print(f"  process alive           : {_alive('config_author_baselines')} pid(s)")
    res = ROOT / "vendor" / "author-tpne" / "result" / "config_author_baselines"
    csvs = list(res.rglob("combined_result.csv")) if res.exists() else []
    print(f"  result CSVs             : {len(csvs)}")
    for c in csvs:
        print(f"    {c.relative_to(ROOT)}  ({c.stat().st_size} bytes)")
    if txt.count("Elapsed experiment time"):
        tail = [l for l in txt.splitlines() if "Elapsed" in l][-1]
        print(f"  last completion         : {tail.strip()}")


def table_b():
    print()
    print("=" * 74)
    print("Table B - paired head ablation (one shared adversary, B1-driven)")
    print("=" * 74)
    log = REPORTS / "tableB.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith(("table=", "design=", "===", "  [", "  ->")):
                print("  " + line)
    out = REPORTS / "matrix_B.json"
    if out.exists():
        try:
            d = json.loads(out.read_text())
        except json.JSONDecodeError:
            print("  matrix_B.json mid-write")
            return
        if d.get("partial"):
            print("  (partial checkpoint - run still in progress)")
        print(f"\n  {'arm':<5}{'label':<38}{'RT-f1_0':>9}"
              f"{'RT-avg_f1':>10}{'strict':>8}{'RT-recall':>10}{'n':>4}")
        for arm, r in d.get("results", {}).items():
            m = r["metrics"]
            n = len(r.get("per_trial", []))
            print(f"  {arm:<5}{r['label'][:37]:<38}"
                  f"{100 * (m['RT-f1_0_start'] or 0):>9.2f}"
                  f"{100 * (m['RT-avg_f1_t>0'] or 0):>10.2f}"
                  f"{100 * (m.get('strict_parity') or 0):>8.2f}"
                  f"{100 * (m['RT-recall_0'] or 0):>10.2f}{n:>4}")
    else:
        print("  no checkpoint yet")
    print(f"  process alive: {_alive('benchmark_matrix')} pid(s)")


def mem():
    try:
        out = subprocess.run(["free", "-m"], capture_output=True, text=True,
                             timeout=10).stdout.splitlines()[1].split()
        print(f"\n  memory: {out[2]} MB free of {out[1]} MB")
    except Exception:                                   # noqa: BLE001
        pass


if __name__ == "__main__":
    table_a()
    table_b()
    mem()
    sys.exit(0)