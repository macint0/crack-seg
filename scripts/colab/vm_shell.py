#!/usr/bin/env python3
"""Run a shell command on the queue VM via `colab exec` (no SSH key needed) and print its output.

    python3 scripts/colab/vm_shell.py "nvidia-smi; ls /content/runs"
    python3 scripts/colab/vm_shell.py --session crackq "pkill -f src.train_unet"
"""
import argparse
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("cmd")
ap.add_argument("--session", default="crackq")
a = ap.parse_args()
code = ("import subprocess\n"
        f"r = subprocess.run({a.cmd!r}, shell=True, capture_output=True, text=True)\n"
        "print(r.stdout[-6000:]); print(r.stderr[-3000:])\n")
p = subprocess.run(["colab", "exec", "-s", a.session, "--timeout", "120"], input=code, capture_output=True, text=True)
print("\n".join(l for l in (p.stdout + p.stderr).splitlines() if "keyring" not in l.lower()))
