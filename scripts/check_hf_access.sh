#!/usr/bin/env bash
# Check that the logged-in Hugging Face account can read the gated SAM 3 / 3.1 repos.
for r in facebook/sam3 facebook/sam3.1; do
  echo "== $r"
  timeout 90 hf download "$r" config.json --local-dir /tmp/sam_probe/"$r" 2>&1 | tail -2
done
