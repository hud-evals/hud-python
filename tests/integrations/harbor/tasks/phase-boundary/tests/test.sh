#!/bin/bash
set -u
mkdir -p /logs/verifier
fail() { echo "$1"; echo 0 > /logs/verifier/reward.txt; exit 0; }

expected="outside_host=blocked
tests=absent
verdict=absent"

[ "${IMAGE_ONLY:-}" = "present" ] || fail "the verifier lost the image environment"
[ "${SHARED_ENV:-}" = "baseline" ] || fail "the verifier lost the environment configuration"
[ "${VERIFIER_ONLY:-}" = "present" ] || fail "the verifier lost its phase configuration"
[ "${PHASE:-}" = "verifier" ] || fail "the verifier did not override the baseline environment"
[ "$(cat /app/startup.txt 2>/dev/null)" = "baseline" ] \
  || fail "the image entrypoint service was not available to the agent"
[ -s /app/page.html ] || fail "the agent could not fetch its allowed host"
[ "$(cat /app/probe.txt 2>/dev/null)" = "$expected" ] \
  || fail "the agent saw the tests, a verdict or a host it may not reach"
curl -sf --max-time 30 -o /dev/null https://pypi.org/simple/ \
  || fail "the verifier inherited the agent's allowlist"

echo 1 > /logs/verifier/reward.txt
