#!/usr/bin/env bash
# Probe the largest file `colab upload` accepts. usage: upload_probe.sh <session> <MB> [<MB>...]
s=$1; shift
for mb in "$@"; do
  head -c $((mb * 1000000)) /dev/urandom > /tmp/up.bin
  t0=$(date +%s)
  out=$(colab upload -s "$s" /tmp/up.bin /content/up_probe.bin 2>&1 | grep -v -i keyring | tail -1 | cut -c1-90)
  echo "${mb} MB: $(( $(date +%s) - t0 ))s  $out"
done
rm -f /tmp/up.bin
