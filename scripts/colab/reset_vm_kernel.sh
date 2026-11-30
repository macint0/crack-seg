#!/usr/bin/env bash
# Stop the queue runner and any hung exec clients, restart the VM kernel, prove exec works again.
# usage: bash scripts/colab/reset_vm_kernel.sh [session]
s=${1:-crackq}
pkill -9 -f "queue_runner[.]py" || true
for pid in $(pgrep -f "bin/colab exec"); do kill -9 "$pid" 2>/dev/null; done
sleep 2
colab restart-kernel -s "$s" 2>&1 | grep -vi keyring | tail -1
echo 'print("kernel ok")' | colab exec -s "$s" --timeout 120 2>&1 | grep -vi keyring | tail -1
colab status -s "$s" 2>&1 | grep -vi keyring | head -2
