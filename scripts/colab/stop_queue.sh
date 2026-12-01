#!/usr/bin/env bash
# Stop the Colab queue runner and every colab CLI client, stop the VM if one is up, show balance.
# usage: bash scripts/colab/stop_queue.sh [session]
s=${1:-crackq}
pkill -9 -f "queue_runner[.]py" || true
for pid in $(pgrep -f "bin/colab "); do kill -9 "$pid" 2>/dev/null; done
sleep 2
if colab sessions 2>/dev/null | grep -q "\[$s\]"; then colab stop -s "$s" 2>&1 | grep -vi keyring | tail -1; fi
colab sessions 2>&1 | grep -vi keyring | tail -1
colab usage 2>&1 | grep -iE "balance|rate"
