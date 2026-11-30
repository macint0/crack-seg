#!/usr/bin/env bash
# Try to get a Colab GPU, cheapest first; print which one worked and stop it again.
# usage: bash scripts/colab/probe_gpu.sh [T4 L4 G4 A100]
gpus=("$@"); [ ${#gpus[@]} -eq 0 ] && gpus=(T4 L4 G4)
for g in "${gpus[@]}"; do
  echo "== $g"
  timeout 200 colab new -s probe --gpu "$g" 2>&1 | grep -E "READY|Error|Unavailable|quota" | tail -2
  if colab sessions 2>/dev/null | grep -q probe; then
    colab sessions 2>/dev/null | grep probe
    colab usage 2>/dev/null | grep -i rate
    colab stop -s probe >/dev/null 2>&1 && echo "stopped"
    exit 0
  fi
done
exit 1
