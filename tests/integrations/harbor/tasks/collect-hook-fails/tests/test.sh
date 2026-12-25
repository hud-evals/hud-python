#!/bin/sh
if [ "$(cat /logs/artifacts/later.txt)" = "collected" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo "the hook after the failed one did not run" >&2
  echo 0 > /logs/verifier/reward.txt
fi
