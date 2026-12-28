#!/bin/sh
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
case "$SHAPE" in
  json-preferred) echo '{"reward": 0.75}' > reward.json; echo 0.1 > reward.txt ;;
  json-score) echo '{"score": 0.5}' > reward.json ;;
  json-number) echo '0.25' > reward.json ;;
  json-bool) echo 'true' > reward.json; echo 1 > reward.txt ;;
  text) echo ' 0.5 ' > reward.txt ;;
  json-bad-details) echo '{"reward": 1}' > reward.json; echo oops > reward-details.json ;;
  text-nan) echo nan > reward.txt ;;
  text-words) echo 'one point zero' > reward.txt ;;
  json-named) echo '{"correctness": 1, "quality": 0.5}' > reward.json ;;
  none) ;;
esac
