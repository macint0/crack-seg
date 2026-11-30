"""Build MORNING.md from the status / metrics files (safe to rerun any time; phone-friendly).

    .venv\\Scripts\\python.exe scripts\\morning_report.py [--todo "text"] ...
"""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def colab_units():
    try:
        out = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-lc", "colab usage 2>/dev/null"],
                             capture_output=True, text=True, timeout=120).stdout
        return " | ".join(l.strip() for l in out.splitlines() if "balance" in l.lower() or "rate" in l.lower())
    except Exception as e:
        return f"(could not query: {e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--todo", action="append", default=[], help="item for 'what I need from you'")
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args()
    tf = R / "status" / "todo.txt"
    if tf.exists():
        a.todo += [l.strip() for l in tf.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    nf = R / "status" / "notes.txt"
    if nf.exists():
        a.note += [l.strip() for l in nf.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    L = [f"# Morning report - {datetime.now():%a %d %b %H:%M}", ""]

    # ---------------- queues
    finished, failed, running = [], [], []
    for qf in sorted((R / "status").glob("queue_*.json")) + sorted((R / "status").glob("local_*.json")):
        st = jload(qf) or {}
        jobs = st.get("jobs", st)
        for name, j in jobs.items():
            if not isinstance(j, dict) or "state" not in j:
                continue
            (finished if j["state"] == "done" else failed if j["state"] == "failed" else running).append((qf.stem, name, j))
    L += ["## Jobs", f"- **done:** {', '.join(n for _, n, _ in finished) or '-'}",
          f"- **failed:** {', '.join(n for _, n, _ in failed) or 'none'}",
          f"- **still queued / running:** {', '.join(n for _, n, _ in running) or 'none'}", ""]
    for q, n, j in failed:
        L += [f"<details><summary>{n} error</summary>", "", "```", (j.get("last_error") or "")[-600:], "```", "</details>", ""]

    # ---------------- U-Net / SAM numbers (val + test from metrics.json written by the job)
    rows = []
    for mj in sorted((R / "runs").glob("*/metrics.json")):
        m = jload(mj) or {}
        t = m.get("test", {})
        v = m.get("val", {})
        rows.append((mj.parent.name, v.get("ODS"), *(t.get(d, {}).get("f1") for d in ("crack500", "deepcrack", "cfd"))))
    if rows:
        L += ["## Deep / zero-shot runs (F1 @ val threshold, 2 px tol.)", "",
              "| run | val ODS | Crack500 | DeepCrack | CFD |", "|---|---|---|---|---|"]
        f = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else "-"
        L += [f"| {r[0]} | {f(r[1])} | {f(r[2])} | {f(r[3])} | {f(r[4])} |" for r in rows]
        L.append("")

    # ---------------- in-progress U-Net status
    for sj in sorted((R / "runs").glob("*/status.json")):
        s = jload(sj) or {}
        if s.get("state") in ("training", "predicting", "running") and "gen" not in s:
            L.append(f"- {sj.parent.name}: {s.get('state')} {s.get('epoch', 0) + 1}/{s.get('epochs')} (best val ODS {s.get('best', 0):.3f})")

    # ---------------- DEAP
    gp = [(p.parent.name, jload(p)) for p in sorted((R / "runs").glob("gp_*/status.json"))]
    if gp:
        L += ["", "## DEAP genetic programming", "", "| run | state | gen | train fit | val F1 | best tree |", "|---|---|---|---|---|---|"]
        for n, s in gp:
            s = s or {}
            L.append(f"| {n} | {s.get('state')} | {s.get('gen', 0) + 1}/{s.get('gens')} | {s.get('best_train_fit', 0):.3f} | "
                     f"{(s.get('best_val_f1') or 0):.3f} | `{(s.get('best') or '')[:90]}` |")
        L.append("")

    # ---------------- unified table
    tab = R / "tables" / "results_table.csv"
    if tab.exists():
        import csv

        rows = list(csv.DictReader(open(tab)))
        L += ["## Unified eval table (src/evaluate.py; F1 / ODS)", "", "| method | dataset | F1 | ODS | mIoU |", "|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['method']} | {r['dataset']} | {float(r['f1']):.3f} | {float(r['ODS']):.3f} | {float(r['miou']):.3f} |")
        L.append("")

    L += ["## Compute", f"- Colab: {colab_units()}", ""]
    if a.note:
        L += ["## Notes"] + [f"- {n}" for n in a.note] + [""]
    L += ["## What I need from you tonight"] + ([f"- [ ] {t}" for t in a.todo] or ["- nothing blocking - just read this"]) + [""]
    (REPO / "MORNING.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
