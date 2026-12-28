#!/bin/sh
set -eu
[ -c /dev/null ]
printf discarded > /dev/null
curl -fsS --max-time 10 http://workspace:5678/ > /app/sidecar.html
curl -fsS --max-time 10 http://workspace:5679/ >/dev/null
mkdir -p /app/results
printf keep > /app/results/keep.txt
printf drop > /app/results/drop.tmp
printf original > /app/binary
curl -fsS --max-time 10 http://main:8080/ > /app/main.html
entrypoint_visible=false
for pid in $(pgrep -x python3); do
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null \
    | grep -F "python3 -m http.server 8080 --directory /app" >/dev/null; then
    entrypoint_visible=true
    break
  fi
done
if [ "$entrypoint_visible" = false ]; then
  echo "the environment entrypoint process is absent from the agent process namespace" >&2
  exit 1
fi
