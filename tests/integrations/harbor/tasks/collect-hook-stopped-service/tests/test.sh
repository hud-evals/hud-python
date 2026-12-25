#!/bin/sh
if [ "$(cat /logs/artifacts/later.txt)" = "collected" ] \
  && [ "$(cat /made.txt)" = "made" ] \
  && [ ! -e /never-made.txt ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo "the verifier did not get what the stopped sidecar left" >&2
  echo 0 > /logs/verifier/reward.txt
fi
