#!/usr/bin/env python3
"""Unattended Colab job queue, driven from WSL through the Colab CLI (stdlib only).

    python3 scripts/colab/queue_runner.py queue/night1.txt            # run / resume a queue
    python3 scripts/colab/queue_runner.py queue/night1.txt --dry-run  # show the plan

Queue file: one job per line, `<run_name>  <python module + args>`, '#' comments allowed, e.g.
    baseline   src.train_unet --arch unet --loss bce

How it survives a night alone
-----------------------------
* GPU assignment retries with back-off, cheapest GPU first (T4 -> L4 -> G4 by default).
* Each job runs inside one blocking `colab exec` (kernel busy = session kept alive; no background
  execution needed). Output is streamed and teed to results/runs/<run>/stdout.log locally.
* Every POLL_S the runner downloads the job's status.json, and every CKPT_S its last.pt, into
  checkpoints/<run>/. If the VM dies, a new VM is provisioned, the code + data are bootstrapped,
  last.pt is uploaded and the job resumes where the mirror left it (<= CKPT_S of work lost).
* A finished job's outputs.tgz (config, history, metrics, binary masks, prob maps) is unpacked to
  results/runs/<run>/, results/<run>/<dataset>/ and results/probs/<run>/<dataset>/.
* State lives in results/status/queue_<queue>.json + .md, so rerunning the command continues the queue.
  The VM is stopped when the queue is empty, so no compute units are burned idle.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REMOTE_REPO = "/content/crack-seg"
REMOTE_RUNS = "/content/runs"
REMOTE_DATA = "/content/data"
POLL_S = 300          # status poll interval
CKPT_S = 600          # last.pt mirror interval (first mirror after POLL_S)
MAX_ATTEMPTS = 3      # per job (a VM loss does not count as a failed attempt)
STALE_S = 1500        # no status.json change for this long while 'running' => job is stuck
PROVISION_GIVEUP_S = 3 * 3600


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(STATUS_DIR / f"queue_{QUEUE_NAME}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def colab(*args, timeout=600, input=None, check=False):
    """Run a colab CLI command; returns CompletedProcess (stdout+stderr merged, keyring noise removed)."""
    try:
        p = subprocess.run(["colab", *args], input=input, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "timeout", "")
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "keyring" not in l.lower())
    p = subprocess.CompletedProcess(args, p.returncode, out, "")
    if check and p.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args)} failed:\n{out[-2000:]}")
    return p


def exec_py(session, code, timeout=900):
    return colab("exec", "-s", session, "--timeout", "0", input=code, timeout=timeout)


# ------------------------------------------------------------------ state
def load_queue(qfile: Path):
    jobs = []
    for raw in qfile.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, cmd = line.split(None, 1)
        jobs.append({"name": name, "cmd": cmd})
    return jobs


def load_state(jobs):
    st = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": {}}
    for j in jobs:
        st["jobs"].setdefault(j["name"], {"state": "pending", "attempts": 0})
        st["jobs"][j["name"]]["cmd"] = j["cmd"]
    st["order"] = [j["name"] for j in jobs]
    return st


def save_state(st):
    st["updated"] = now()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(STATE)
    lines = [f"# Colab queue `{QUEUE_NAME}`  (updated {st['updated']})", "",
             f"VM: {st.get('vm', '-')}", "",
             "| job | state | attempts | progress | best val ODS | started | finished |", "|---|---|---|---|---|---|---|"]
    for name in st["order"]:
        j = st["jobs"][name]
        s = j.get("status", {})
        prog = f"{s.get('epoch', -1) + 1}/{s.get('epochs', '?')}" if "epoch" in s else "-"
        best = f"{s['best']:.4f}" if isinstance(s.get("best"), (int, float)) and s.get("best", -1) >= 0 else "-"
        lines.append(f"| {name} | {j['state']} | {j['attempts']} | {prog} | {best} | {j.get('started', '-')} | {j.get('finished', '-')} |")
    nxt = [n for n in st["order"] if st["jobs"][n]["state"] in ("pending", "running")]
    lines += ["", f"Next up: {', '.join(nxt) if nxt else 'nothing - queue finished'}"]
    (STATUS_DIR / f"queue_{QUEUE_NAME}.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ VM lifecycle
CLI_PY = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python"


def _listing(session):
    """(ok, alive, endpoint) from `colab sessions`; ok=False if the CLI call itself failed."""
    p = colab("sessions", timeout=120)
    if p.returncode != 0:
        return False, False, None
    for l in p.stdout.splitlines():
        l = l.strip()
        if l.startswith(f"[{session}]"):
            parts = l.split()
            return True, True, parts[1] if len(parts) > 1 else None
    return True, False, None


def session_alive(session):
    """Dead only if two successful listings, 20 s apart, both lack the session (1 Dec: a single
    listing gave a false 'dead' while the VM was alive, and the runner started provisioning)."""
    misses = 0
    for _ in range(4):
        ok, alive, _ = _listing(session)
        if ok and alive:
            return True
        if ok:
            misses += 1
            if misses >= 2:
                return False
        time.sleep(20)
    return False


def assignments_cmd(*args):
    try:
        p = subprocess.run([str(CLI_PY), str(REPO / "scripts" / "colab" / "assignments.py"), *args],
                           capture_output=True, text=True, timeout=180)
        return json.loads([l for l in p.stdout.splitlines() if l.strip().startswith(("[", "{"))][-1])
    except Exception as e:
        log(f"  assignments helper failed: {e!r}")
        return None


def cleanup_orphans(st, session):
    """Before provisioning: drop the stale local record and unassign any VM THIS runner created that is
    still assigned (it would keep billing). VMs the user started elsewhere are never touched."""
    colab("stop", "-s", session, timeout=180)
    ours = set(st.get("our_endpoints", []))
    listed = assignments_cmd("list") or []
    for a in listed:
        if a.get("endpoint") in ours:
            assignments_cmd("unassign", a["endpoint"])
            log(f"  unassigned orphaned VM {a['endpoint']} ({a.get('accelerator')})")


def provision(session, gpus, st=None):
    if st is not None:
        cleanup_orphans(st, session)
    t0, wait = time.time(), 60
    while time.time() - t0 < PROVISION_GIVEUP_S:
        for g in gpus:
            p = colab("new", "-s", session, "--gpu", g, timeout=400)
            if "Aborted" in p.stdout:        # name conflict prompt (no TTY): clear the record and retry once
                colab("stop", "-s", session, timeout=180)
                p = colab("new", "-s", session, "--gpu", g, timeout=400)
            if "READY" in p.stdout or session_alive(session):
                _, _, ep = _listing(session)
                if st is not None and ep:
                    st.setdefault("our_endpoints", []).append(ep)
                log(f"provisioned {g} VM as '{session}' ({ep})")
                return g
            log(f"  {g} unavailable ({p.stdout.strip().splitlines()[-1][:120] if p.stdout.strip() else p.returncode})")
        log(f"  no GPU free, retrying in {wait}s")
        time.sleep(wait)
        wait = min(wait * 2, 900)
    raise RuntimeError("could not get a GPU for 3 hours")


def code_tarball() -> Path:
    out = REPO / "checkpoints" / "_code.tgz"
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w:gz") as t:
        for item in ("src", "scripts", "splits", "requirements.txt"):
            t.add(REPO / item, arcname=item, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return out


BOOTSTRAP = r'''
import subprocess, sys, os
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if r.returncode: raise SystemExit(f"FAILED: {c}")
sh("mkdir -p %(repo)s %(runs)s && tar xzf /content/_code.tgz -C %(repo)s")
sh("pip install -q -r %(repo)s/requirements.txt")
if not os.path.exists("%(data)s/crack500/test/images"):
    sh("cd %(repo)s && CRACKSEG_DATA=%(data)s python -m src.download_data")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
print("BOOTSTRAP_OK", flush=True)
''' % {"repo": REMOTE_REPO, "runs": REMOTE_RUNS, "data": REMOTE_DATA}


def bootstrap(session):
    tgz = code_tarball()
    colab("upload", "-s", session, str(tgz), "/content/_code.tgz", timeout=600, check=True)
    p = exec_py(session, BOOTSTRAP, timeout=3600)
    if "BOOTSTRAP_OK" not in p.stdout:
        raise RuntimeError("bootstrap failed:\n" + p.stdout[-3000:])
    log("bootstrap ok: " + p.stdout.strip().splitlines()[-2][:100])


def ensure_vm(st, session, gpus):
    if st.get("vm_ready") and session_alive(session):
        return
    if session_alive(session):
        # runner restarted while a VM is up: reuse it if it was bootstrapped (never kill running work)
        if "src" in colab("ls", "-s", session, REMOTE_REPO, timeout=120).stdout:
            log("reusing existing bootstrapped VM")
            st["vm_ready"] = True
            save_state(st)
            return
        colab("stop", "-s", session, timeout=120)
    st["vm"] = provision(session, gpus, st)
    bootstrap(session)
    st["vm_ready"] = True
    save_state(st)


def push_code(session):
    """Re-upload the code before each job so fixes made during the night reach later jobs."""
    tgz = code_tarball()
    if colab("upload", "-s", session, str(tgz), "/content/_code.tgz", timeout=600).returncode == 0:
        exec_py(session, "import subprocess; subprocess.run('tar xzf /content/_code.tgz -C %s', shell=True)" % REMOTE_REPO, timeout=300)


CHUNK = 25_000_000   # colab upload rejects single files somewhere between 30 and 90 MB


def upload_large(session, local: Path, remote: str) -> bool:
    """Upload any size: split into CHUNK parts, upload each, reassemble + verify size on the VM."""
    size = local.stat().st_size
    if size <= CHUNK:
        return colab("upload", "-s", session, str(local), remote, timeout=1800).returncode == 0
    tmpdir = Path("/tmp/_chunks")
    shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir()
    parts = []
    with open(local, "rb") as f:
        i = 0
        while chunk := f.read(CHUNK):
            pp = tmpdir / f"part{i:04d}"
            pp.write_bytes(chunk)
            parts.append(pp)
            i += 1
    rdir = "/content/_chunks"
    exec_py(session, f"import os, shutil; shutil.rmtree('{rdir}', ignore_errors=True); os.makedirs('{rdir}')", timeout=120)
    for pp in parts:
        for attempt in range(4):
            r = colab("upload", "-s", session, str(pp), f"{rdir}/{pp.name}", timeout=900)
            if r.returncode == 0:
                break
            log(f"  upload {pp.name} failed (attempt {attempt + 1}): {(r.stderr or r.stdout or '').strip()[-200:]}")
            time.sleep(10 * (attempt + 1))
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return False
    shutil.rmtree(tmpdir, ignore_errors=True)
    code = (f"import os, glob, shutil\nos.makedirs(os.path.dirname({remote!r}), exist_ok=True)\n"
            f"with open({remote!r} + '.tmp', 'wb') as out:\n"
            f"    for f in sorted(glob.glob('{rdir}/part*')):\n        out.write(open(f, 'rb').read())\n"
            f"os.replace({remote!r} + '.tmp', {remote!r}); shutil.rmtree('{rdir}')\nprint('SIZE', os.path.getsize({remote!r}))")
    out = exec_py(session, code, timeout=900).stdout
    if f"SIZE {size}" not in out:
        log(f"  reassembly of {remote} failed: {out.strip()[-200:]}")
        return False
    return True


def ensure_weights(session, cmd: str):
    """Jobs that take --weights /content/weights/<sub> get ~/weights/<sub> uploaded once per VM."""
    toks = shlex.split(cmd)
    if "--weights" not in toks:
        return
    remote = toks[toks.index("--weights") + 1]
    if not remote.startswith("/content/weights/"):
        return
    local = Path.home() / "weights" / remote.rsplit("/", 1)[-1]
    exec_py(session, f"import os; os.makedirs({remote!r}, exist_ok=True)", timeout=120)   # upload won't create dirs
    time.sleep(5)
    listing = colab("ls", "-s", session, remote, timeout=120).stdout
    for f in sorted(local.iterdir()):
        if f.is_dir() or f.name.startswith(".") or f.suffix == ".pt":
            continue
        if f.name in listing:
            continue
        log(f"uploading weights {f.name} ({f.stat().st_size / 1e6:.0f} MB)")
        if not upload_large(session, f, f"{remote}/{f.name}"):
            raise RuntimeError(f"weight upload failed: {f}")


# ------------------------------------------------------------------ jobs
JOB_CODE = r'''
import subprocess, sys, os
run = "%(runs)s/%(name)s"
os.makedirs(run, exist_ok=True)
for f in ("EXIT",):
    p = os.path.join(run, f)
    if os.path.exists(p): os.remove(p)
env = dict(os.environ, CRACKSEG_DATA="%(data)s", PYTHONUNBUFFERED="1")
cmd = %(cmd)r
print("RUN:", cmd, flush=True)
with open(os.path.join(run, "stdout.log"), "a") as log:
    proc = subprocess.Popen(cmd, shell=True, cwd="%(repo)s", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log.write(line); log.flush(); print(line, end="", flush=True)
    rc = proc.wait()
open(os.path.join(run, "EXIT"), "w").write(str(rc))
print("JOB_EXIT", rc, flush=True)
'''


def remote_cmd(job):
    mod, *rest = shlex.split(job["cmd"])
    return " ".join(["python", "-m", mod, "--name", job["name"], "--out", REMOTE_RUNS, *map(shlex.quote, rest)])


def download(session, remote, local: Path, timeout=1800):
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    p = colab("download", "-s", session, remote, str(tmp), timeout=timeout)
    if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(local)
        return True
    if tmp.exists():
        tmp.unlink()
    return False


def mirror(session, name, with_ckpt):
    run_local = REPO / "results" / "runs" / name
    ok = download(session, f"{REMOTE_RUNS}/{name}/status.json", run_local / "status.json", timeout=120)
    if with_ckpt:
        download(session, f"{REMOTE_RUNS}/{name}/last.pt", REPO / "checkpoints" / name / "last.pt")
    if ok:
        try:
            return json.loads((run_local / "status.json").read_text())
        except Exception:
            return None
    return None


def unpack_outputs(name):
    tgz = REPO / "checkpoints" / name / "outputs.tgz"
    run_local = REPO / "results" / "runs" / name
    tmp = REPO / "checkpoints" / name / "_unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tgz) as t:
        t.extractall(tmp)
    for f in ("config.json", "history.csv", "metrics.json"):
        if (tmp / f).exists():
            shutil.copy2(tmp / f, run_local / f)
    for kind, dest in (("preds", REPO / "results" / name), ("probs", REPO / "results" / "probs" / name)):
        if (tmp / kind).exists():
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(tmp / kind, dest)
    shutil.rmtree(tmp, ignore_errors=True)


def run_job(st, job, session, gpus):
    name = job["name"]
    js = st["jobs"][name]
    run_local = REPO / "results" / "runs" / name
    run_local.mkdir(parents=True, exist_ok=True)
    ensure_vm(st, session, gpus)

    ck = REPO / "checkpoints" / name / "last.pt"
    probe = colab("ls", "-s", session, f"{REMOTE_RUNS}/{name}", timeout=120)
    if js["state"] == "running" and "stdout.log" in probe.stdout and "EXIT" not in probe.stdout:
        log(f"{name}: still running on the VM - attaching")
        attach_wait(st, js, session, name)
        return finish_job(st, js, session, name)
    push_code(session)
    ensure_weights(session, job["cmd"])
    # resume: push the mirrored checkpoint if the VM doesn't have this run yet
    if ck.exists() and "last.pt" not in probe.stdout:
        exec_py(session, f"import os; os.makedirs('{REMOTE_RUNS}/{name}', exist_ok=True)", timeout=120)
        log(f"{name}: uploading mirrored last.pt to resume")
        if not upload_large(session, ck, f"{REMOTE_RUNS}/{name}/last.pt"):
            log(f"{name}: checkpoint upload failed - starting from scratch")

    js.update(state="running", started=js.get("started", now()))
    save_state(st)
    code = JOB_CODE % {"runs": REMOTE_RUNS, "name": name, "data": REMOTE_DATA, "repo": REMOTE_REPO, "cmd": remote_cmd(job)}
    log(f"{name}: launching `{remote_cmd(job)}` on {st.get('vm')}")
    time.sleep(8)  # back-to-back exec connections race: the CLI can lose the request and hang (seen 1 Dec)
    with open(run_local / "stdout.local.log", "a", encoding="utf-8") as out:
        proc = subprocess.Popen(["colab", "exec", "-s", session, "--timeout", "0"], stdin=subprocess.PIPE,
                                stdout=out, stderr=subprocess.STDOUT, text=True)
        proc.stdin.write(code)
        proc.stdin.close()
        last_poll, last_ck = 0.0, time.time() - CKPT_S + POLL_S
        launched, status_at_launch = time.time(), js.get("status", {}).get("updated")
        started_ok = False
        while True:
            alive = proc.poll() is None
            if time.time() - last_poll > POLL_S or not alive:
                with_ck = time.time() - last_ck > CKPT_S
                s = mirror(session, name, with_ck)
                if with_ck:
                    last_ck = time.time()
                if s:
                    js["status"] = s
                    save_state(st)
                last_poll = time.time()
            if not alive:
                break
            if not started_ok and time.time() - launched > 90:
                started_ok = "stdout.log" in colab("ls", "-s", session, f"{REMOTE_RUNS}/{name}", timeout=120).stdout
                if not started_ok and time.time() - launched > 180:
                    log(f"{name}: job did not start within 3 min (exec request lost) - killing client and relaunching")
                    proc.kill()
                    js["launch_failures"] = js.get("launch_failures", 0) + 1
                    js["state"] = "pending" if js["launch_failures"] < 8 else "failed"
                    if js["launch_failures"] % 2 == 0:
                        colab("restart-kernel", "-s", session, timeout=300)
                    save_state(st)
                    time.sleep(20)
                    return
            if time.time() - launched > STALE_S and js.get("status", {}).get("updated") == status_at_launch:
                log(f"{name}: no status update {STALE_S // 60} min after launch - killing the exec client")
                proc.kill()
                break
            time.sleep(15)

    return finish_job(st, js, session, name)


def attach_wait(st, js, session, name):
    """Poll a job that runs on the VM until its EXIT file appears.

    Colab reclaims a VM ~15 min after the last exec client disconnects, even while the kernel is busy
    (observed 30 Nov). So keep a client connected: a trivial exec queued behind the running cell
    holds a websocket open until the job's cell finishes."""
    last_ck = time.time() - CKPT_S + POLL_S
    waiter = None
    last_seen, last_change = None, time.time()
    while session_alive(session):
        if time.time() - last_change > STALE_S:
            log(f"{name}: no progress for {STALE_S // 60} min while attached - treating as stuck")
            if waiter and waiter.poll() is None:
                waiter.kill()
            return
        if waiter is None or waiter.poll() is not None:
            waiter = subprocess.Popen(["colab", "exec", "-s", session, "--timeout", "0"], stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            waiter.stdin.write("print('keepalive')\n")
            waiter.stdin.close()
        with_ck = time.time() - last_ck > CKPT_S
        s = mirror(session, name, with_ck)
        if with_ck:
            last_ck = time.time()
        if s:
            js["status"] = s
            save_state(st)
            if s.get("updated") != last_seen:
                last_seen, last_change = s.get("updated"), time.time()
        if "EXIT" in colab("ls", "-s", session, f"{REMOTE_RUNS}/{name}", timeout=120).stdout:
            return
        time.sleep(POLL_S)


def finish_job(st, js, session, name):
    run_local = REPO / "results" / "runs" / name
    exit_file = run_local / "EXIT"
    got_exit = download(session, f"{REMOTE_RUNS}/{name}/EXIT", exit_file, timeout=120)
    if not got_exit:
        if session_alive(session):
            listing = colab("ls", "-s", session, f"{REMOTE_RUNS}/{name}", timeout=120).stdout
            if "stdout.log" not in listing:
                # the exec request never reached the kernel (CLI 'Connection was lost' and hung)
                log(f"{name}: job never started on the VM - restarting kernel and relaunching")
                colab("restart-kernel", "-s", session, timeout=300)
                js["state"] = "pending"
                save_state(st)
                return
            # exec connection dropped but the job may still be running on the VM: wait for EXIT
            log(f"{name}: exec stream ended without EXIT; VM alive - waiting for the job to finish")
            attach_wait(st, js, session, name)
            got_exit = download(session, f"{REMOTE_RUNS}/{name}/EXIT", exit_file, timeout=120)
            if not got_exit and session_alive(session):
                log(f"{name}: restarting kernel; job will resume from the VM's last.pt")
                colab("restart-kernel", "-s", session, timeout=300)
                js["state"] = "pending"
                js["stuck_restarts"] = js.get("stuck_restarts", 0) + 1
                if js["stuck_restarts"] >= 4:
                    js["state"] = "failed"
                save_state(st)
                return
        if not got_exit:
            log(f"{name}: VM lost mid-run - will reprovision and resume from mirrored checkpoint")
            st["vm_ready"] = False
            js["vm_losses"] = js.get("vm_losses", 0) + 1
            js["state"] = "pending" if js["vm_losses"] < 6 else "failed"
            save_state(st)
            return
    rc = exit_file.read_text().strip()
    download(session, f"{REMOTE_RUNS}/{name}/stdout.log", run_local / "stdout.log", timeout=300)
    if rc == "0":
        for f in ("outputs.tgz", "best.pt", "last.pt"):
            download(session, f"{REMOTE_RUNS}/{name}/{f}", REPO / "checkpoints" / name / f)
        try:
            unpack_outputs(name)
            js.update(state="done", finished=now())
            js["status"] = mirror(session, name, False) or js.get("status", {})
            log(f"{name}: done  best val ODS {js['status'].get('best', float('nan')):.4f}")
        except Exception as e:  # outputs missing/corrupt -> rerun prediction stage only
            js["attempts"] += 1
            js["state"] = "pending" if js["attempts"] < MAX_ATTEMPTS else "failed"
            log(f"{name}: could not unpack outputs ({e})")
    else:
        js["attempts"] += 1
        js["state"] = "pending" if js["attempts"] < MAX_ATTEMPTS else "failed"
        tail = (run_local / "stdout.log").read_text(errors="replace")[-1500:] if (run_local / "stdout.log").exists() else ""
        js["last_error"] = tail[-600:]
        log(f"{name}: exit {rc} (attempt {js['attempts']}/{MAX_ATTEMPTS})\n{tail}")
    save_state(st)


def _merge(st, jobs):
    for j in jobs:
        st["jobs"].setdefault(j["name"], {"state": "pending", "attempts": 0})
        st["jobs"][j["name"]]["cmd"] = j["cmd"]
    st["order"] = [j["name"] for j in jobs]
    return st


def main():
    global STATUS_DIR, STATE, QUEUE_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--session", default="crackq")
    ap.add_argument("--gpus", default="T4,L4,G4")
    ap.add_argument("--keep", action="store_true", help="don't stop the VM at the end")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    qfile = Path(args.queue).resolve()
    QUEUE_NAME = qfile.stem
    STATUS_DIR = REPO / "results" / "status"
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    STATE = STATUS_DIR / f"queue_{QUEUE_NAME}.json"

    jobs = load_queue(qfile)
    st = load_state(jobs)
    st["vm_ready"] = False  # always re-check the VM on (re)start
    save_state(st)
    if args.dry_run:
        for j in jobs:
            print(f"{st['jobs'][j['name']]['state']:8s} {j['name']:22s} {remote_cmd(j)}")
        return
    gpus = args.gpus.split(",")
    log(f"queue {QUEUE_NAME}: {len(jobs)} jobs, gpus={gpus}")
    try:
        while True:
            jobs = load_queue(qfile)          # re-read: jobs appended during the night are picked up
            st = _merge(st, jobs)
            todo = [j for j in jobs if st["jobs"][j["name"]]["state"] in ("pending", "running")]
            if not todo:
                break
            try:
                run_job(st, todo[0], args.session, gpus)
            except Exception as e:
                js = st["jobs"][todo[0]["name"]]
                js["attempts"] += 1
                js["last_error"] = repr(e)[-600:]
                if js["attempts"] >= MAX_ATTEMPTS:
                    js["state"] = "failed"
                log(f"runner error on {todo[0]['name']} (attempt {js['attempts']}): {e!r}; retrying in 60s")
                st["vm_ready"] = False
                save_state(st)
                time.sleep(60)
    finally:
        if not args.keep:
            if session_alive(args.session):
                colab("stop", "-s", args.session, timeout=120)
                log("VM stopped")
            cleanup_orphans(st, args.session)
        save_state(st)
    done = [n for n in st["order"] if st["jobs"][n]["state"] == "done"]
    failed = [n for n in st["order"] if st["jobs"][n]["state"] == "failed"]
    log(f"queue finished: {len(done)} done, {len(failed)} failed {failed}")


if __name__ == "__main__":
    main()
