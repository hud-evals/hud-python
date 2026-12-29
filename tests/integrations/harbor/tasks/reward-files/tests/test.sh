#!/bin/sh
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
case "$SHAPE" in
  json-preferred) echo '{"reward": 0.75}' > reward.json; echo 0.1 > reward.txt ;;
  json-score) echo '{"score": 0.5}' > reward.json ;;
  json-number) echo '0.25' > reward.json ;;
  json-bool) echo 'true' > reward.json; echo 1 > reward.txt ;;
  json-broken) echo '{' > reward.json ;;
  json-among) echo '{"reward": 0.75, "style": 1.0, "loss": NaN}' > reward.json ;;
  json-one) echo '{"correctness": 0.5}' > reward.json ;;
  json-named) echo '{"style": 1.0, "correctness": 0.5}' > reward.json ;;
  text) echo ' 0.5 ' > reward.txt ;;
  text-nan) echo nan > reward.txt ;;
  text-words) echo 'one point zero' > reward.txt ;;
  none) ;;
esac
