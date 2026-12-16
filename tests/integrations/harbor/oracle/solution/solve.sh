#!/bin/sh
set -eu
test -f /solution/empty
printf '%s\n' "$WORD" > result.txt
