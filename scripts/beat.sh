#!/bin/bash
{ read -r token; read -r url; read -r name; } < /root/beat.conf
start=$SECONDS
say() {
  jq -n --arg c "$1" --arg d "${2:0:140}" '{state: "pending", context: $c, description: $d}' |
    curl -sS -m 10 -o /dev/null -w "%{http_code} %{time_total} $1\n" -H @<(echo "Authorization: Bearer $token") --data @- "$url"
}
clean() { sed -E 's#https?://[^ ]*#URL#g; s#[A-Za-z0-9+_=-]{40,}#LONG#g'; }
lines() {
  local n=0 line
  while IFS= read -r line; do n=$((n + 1)); [ $n -le "$2" ] && say "$name-$1-$(printf %02d $n)" "$line"; done
  [ $n = 0 ] && say "$name-$1-00" "nothing"
}
frames() { awk '/^#/{ m = $NF; sub(/.*\//, "", m); print (NF > 4 ? $3 : "?") "@" m }'; }
stacks() {
  awk -v busy="$(printf '0x%X' "$1")" '
    /^Thread/ { id = $2; gsub(/[():]/, "", id); next }
    NF { sub(/^ +/, ""); sub(/\(.*/, ""); sub(/^System\.Private\.CoreLib!/, "~"); gsub(/System\.Threading\./, "ST."); gsub(/GitHub\.Runner\./, "GR."); s[id] = s[id] " < " $0 }
    END { print "BUSY " busy s[busy]; for (i in s) if (i != busy) print i s[i] }' | cut -c1-900 | fold -w 138
}
dump() {
  local w b p
  ps -eo pid=,ppid=,stat=,etimes=,time=,wchan:18=,comm=,args= --sort=-time | grep -v '\]$' | grep -E 'Runner|pytest|uv |hud' | awk '{k = $1" "$2" "$3" "$4" "$5" "$6" "$7; if ($0 ~ /pytest|hud\.|uv run/) {for (i = 8; i <= NF && i < 18; i++) k = k" "$i}; print k}' | clean | head -14 | lines "$1-ps" 14
  w=$(pgrep -f 'Runner\.Worker' | tail -1)
  ps --ppid "$w" -o pid,stat,etimes,wchan:18,comm --no-headers | tr -s ' ' | lines "$1-kids" 6
  top -H -b -d 1 -n 2 -w 200 | awk '/^top/{n++} n==2 && $1 ~ /^[0-9]+$/{print $1, $8, $9"%", $12, $13, $14; if (++k==5) exit}' | lines "$1-top" 5
  ps -eLo pid,tid,stat,wchan:24,comm | awk '$3 ~ /^D/' | tr -s ' ' | lines "$1-blocked" 4
  b=$(top -H -b -d 1 -n 2 -w 200 -p "$w" | awk '/^top/{n++} n==2 && $1 ~ /^[0-9]+$/{print $1; exit}')
  for t in /proc/"$w"/task/*; do echo "${t##*/} $(awk '{print $(NF-49)" "$(NF-38)}' "$t/stat") $(cat "$t/wchan") $(cat "$t/comm")"; done | sort -k3,3nr | head -8 | paste -sd';' | fold -w 138 | lines "$1-threads" 4
  ls -l "/proc/$w/fd" | grep -o '[0-9]* -> pipe.*' | paste -sd' ' | fold -w 130 | lines "$1-pipes" 4
  p=$(readlink "/proc/$w"/fd/* | grep -m1 '/Worker_.*log$')
  [ -n "$p" ] || p=$(find /home/runner /opt -path '*_diag/Worker_*.log' 2>/dev/null | tail -1)
  tail -c 200000 "$p" | grep -aE 'ProcessInvoker|StepsRunner' | grep -vE '\]   |Loading|Evaluating|Result' | tail -14 | sed 's/^\[[0-9-]* //' | clean | lines "$1-log" 14
  timeout -k 1 25 /opt/tools/dotnet-stack report -p "$w" 2>&1 | stacks "$b" | lines "$1-stack" 60
  timeout -k 1 5 strace -f -c -p "$w" 2>&1 | grep -vE '^---|^strace:|^% time' | head -7 | tr -s ' ' | lines "$1-calls" 7
  timeout -k 1 4 strace -c -p "$b" 2>&1 | grep -vE '^---|^strace:|^% time' | head -5 | tr -s ' ' | lines "$1-busycalls" 5
  timeout -k 1 10 eu-stack -m -1 -p "$b" 2>&1 | frames | paste -sd'<' | fold -w 138 | lines "$1-native" 4
  p=$(top -b -d 1 -n 2 -w 200 | awk '/^top/{n++} n==2 && $1 ~ /^[0-9]+$/{print $1; exit}')
  say "$name-$1-topproc" "$(cat "/proc/$p/comm")"
  timeout -k 1 10 eu-stack -m -p "$p" 2>&1 | frames | head -40 | paste -sd'<' | fold -w 138 | lines "$1-topnative" 6
}
quiet=0; last=; told=0
while :; do
  tests=$(cat /var/beat/gw* 2>/dev/null | sed 's/.*:://' | sed 's,^test_,,' | cut -c1-18 | paste -sd'|')
  say "$name" "$(date +%T) free$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)M l$(cut -d' ' -f1 /proc/loadavg) $tests"
  [ -n "$tests" ] && [ "$tests" = "$last" ] && quiet=$((quiet + 1)) || quiet=0
  last=$tests
  if [ $quiet -ge 4 ] && [ $told -lt 2 ]; then told=$((told + 1)); quiet=0; dump "d$told"; fi
  if [ $told = 2 ] && [ $((SECONDS - start)) -gt "${LATE:-720}" ]; then told=3; dump d3; fi
  sleep "${EVERY:-30}"
done
