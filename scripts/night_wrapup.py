"""End-of-night wrap-up: wait for the Colab queue (or a deadline), then evaluate everything with the
single eval script, draw case grids, and write MORNING.md.

    python scripts/night_wrapup.py --queue night1 --deadline 07:00 --todo "..." --todo "..."
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def colab_queue_done(q):
    f = REPO / "results" / "status" / f"queue_{q}.json"
    if not f.exists():
        return True
    st = json.loads(f.read_text())
    return all(j["state"] in ("done", "failed") for j in st["jobs"].values())


def run(*args):
    print(">>>", " ".join(args), flush=True)
    return subprocess.call([PY, *args], cwd=REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="night1")
    ap.add_argument("--deadline", default="07:00")
    ap.add_argument("--todo", action="append", default=[])
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args()
    hh, mm = map(int, a.deadline.split(":"))
    while not colab_queue_done(a.queue):
        now = datetime.now()
        if (now.hour, now.minute) >= (hh, mm) and now.hour < 12:
            print("deadline reached; reporting with the queue still running", flush=True)
            break
        time.sleep(300)
    run("-m", "src.evaluate", "--all", "--workers", "4")
    run("-m", "src.cases", "--compare")
    extra = sum((["--todo", t] for t in a.todo), []) + sum((["--note", n] for n in a.note), [])
    run("scripts/morning_report.py", *extra)
    subprocess.call(["git", "add", "-A"], cwd=REPO)
    subprocess.call(["git", "commit", "-q", "-m", "Night wrap-up: results, case grids, MORNING.md\n\n"
                     "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=REPO)
    subprocess.call(["git", "push", "-q"], cwd=REPO)


if __name__ == "__main__":
    main()
