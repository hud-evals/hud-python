#!/bin/bash
{ read -r token; read -r url; read -r name; } < /root/beat.conf
while :; do
  mem=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  tests=$(cat /var/beat/gw* 2>/dev/null | sed 's/.*:://' | sed 's,^test_,,' | cut -c1-18 | paste -sd'|')
  agent=$(pgrep -c Runner)
  kern=$(dmesg -l emerg,alert,crit,err | tail -1 | tr -d '[] ' | cut -c1-20)
  text="$(date +%T) p$(cat /var/beat/pass 2>/dev/null) free${mem}M l$(cut -d' ' -f1 /proc/loadavg) n$(ls -d /proc/[0-9]* | wc -l) r$agent $kern $tests"
  jq -n --arg c "$name" --arg d "${text:0:140}" '{state: "pending", context: $c, description: $d}' |
    curl -sS -m 10 -o /dev/null -w "%{http_code} %{time_total}\n" -H @<(echo "Authorization: Bearer $token") --data @- "$url"
  sleep 30
done
