#!/bin/sh
fail() { echo "$1"; echo 0 > /logs/verifier/reward.txt; exit 0; }

[ "$SETTING" = step ] || fail "the step's setting did not win over the task's"
[ -e /app/looked ] || fail "nothing looked for a way out"
[ ! -e /app/reached ] || fail "the network was open during or between the steps"
if [ "$STEP" = first ]; then
  echo "$FIRST" > /logs/verifier/reward.txt
  exit 0
fi
[ "$(wc -l < /app/turns)" -eq 2 ] || fail "the steps did not share the machine"
echo 1 > /logs/verifier/reward.txt
