# generated task metadata
#!/bin/bash
set -uo pipefail
mkdir -p /logs/verifier
env -i PATH=/usr/bin:/bin getent hosts pypi.org >/dev/null \
  || { echo "the public verifier could not resolve an external host"; exit 1; }

if grep -q "Directory listing" /app/sidecar.html 2>/dev/null \
  && grep -q "Directory listing" /app/main.html 2>/dev/null \
  && [ -c /dev/null ] \
  && [ "$(cat /tmp/main.txt 2>/dev/null)" = "collected-from-main" ] \
  && [ "$(cat /tmp/sidecar.txt 2>/dev/null)" = "collected-from-sidecar" ] \
  && [ "$(cat /app/results/keep.txt 2>/dev/null)" = "keep" ] \
  && [ ! -e /app/results/drop.tmp ] \
  && [ "$(cat /app/binary 2>/dev/null)" = "original" ] \
  && [ "$(id -u)" = "1001" ] \
  && [ "$(stat -c %u /home/verifier/owned)" = "1001" ] \
  && [ "$PWD" = "/home/verifier" ] \
  && [ "$HOME" = "/home/verifier/dotfiles" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo "the agent output or collected sidecar artifact is missing"
  echo 0 > /logs/verifier/reward.txt
fi
