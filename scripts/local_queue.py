"""Sequential local job queue (Windows venv). Same contract as the Colab runner:
state in results/status/local_<queue>.json/.md, each job retried up to 3x (jobs resume from their
own checkpoints), queue file re-read between jobs so new lines are picked up.

    .venv\\Scripts\\python.exe scripts\\local_queue.py queue\\local_night1.txt

Queue line:  <name>  <args for `python -m ...`>     e.g.  gp_s0  src.deap_evolve --name gp_s0 --seed 0
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load(qfile):
    jobs = []
    for raw in qfile.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            name, cmd = line.split(None, 1)
            jobs.append((name, cmd))
    return jobs


def main():
    qfile = Path(sys.argv[1]).resolve()
    status_dir = REPO / "results" / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    state_f = status_dir / f"local_{qfile.stem}.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else {}

    def save(order):
        state_f.write_text(json.dumps(st, indent=2))
        lines = [f"# Local queue `{qfile.stem}` (updated {now()})", "", "| job | state | attempts | started | finished |",
                 "|---|---|---|---|---|"]
        for n in order:
            j = st[n]
            lines.append(f"| {n} | {j['state']} | {j['attempts']} | {j.get('started', '-')} | {j.get('finished', '-')} |")
        (status_dir / f"local_{qfile.stem}.md").write_text("\n".join(lines) + "\n")

    while True:
        jobs = load(qfile)
        order = [n for n, _ in jobs]
        for n, _ in jobs:
            st.setdefault(n, {"state": "pending", "attempts": 0})
        todo = [(n, c) for n, c in jobs if st[n]["state"] in ("pending", "running")]
        save(order)
        if not todo:
            break
        name, cmd = todo[0]
        j = st[name]
        j.update(state="running", started=j.get("started", now()))
        save(order)
        log = REPO / "results" / "runs" / name
        log.mkdir(parents=True, exist_ok=True)
        print(f"[{now()}] {name}: python -m {cmd}", flush=True)
        with open(log / "stdout.log", "a", encoding="utf-8") as out:
            rc = subprocess.call([PY, "-u", "-m", *cmd.split()], cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        if rc == 0:
            j.update(state="done", finished=now())
        else:
            j["attempts"] += 1
            j["state"] = "pending" if j["attempts"] < 3 else "failed"
            tail = (log / "stdout.log").read_text(errors="replace")[-800:]
            j["last_error"] = tail
            print(f"[{now()}] {name}: exit {rc}\n{tail}", flush=True)
            time.sleep(10)
        save(order)
    print(f"[{now()}] local queue finished", flush=True)


if __name__ == "__main__":
    main()
