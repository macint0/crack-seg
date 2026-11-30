#!/usr/bin/env python3
"""Hold an exec client on the VM while a long chunked upload runs (Colab reclaims VMs ~15 min after the
last exec client disconnects). Exits when `n_parts` chunk files exist in /content/_chunks, or after `max_min`.

    python3 scripts/colab/upload_keepalive.py 138 [--max-min 45] [--session crackq]
"""
import argparse
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("n_parts", type=int)
ap.add_argument("--max-min", type=int, default=45)
ap.add_argument("--session", default="crackq")
a = ap.parse_args()
code = f"""
import glob, time
t0 = time.time()
while time.time() - t0 < {a.max_min} * 60:
    n = len(glob.glob('/content/_chunks/part*'))
    print('chunks', n, flush=True)
    if n >= {a.n_parts}:
        break
    time.sleep(30)
print('keepalive done', flush=True)
"""
subprocess.run(["colab", "exec", "-s", a.session, "--timeout", "0"], input=code, text=True)
