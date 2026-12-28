set -e
if [ "$1" = open ]; then
  nft 'add table inet hud; delete table inet hud'
  pkill -fx 'gost -C /hud/egress.yaml' || true
  exit
fi
printf '%s\n' "$HOSTS" >/run/hosts
printf '%s\n' "$NAMES" >/run/names
nft --define project="{ $PROJECT }" --file /hud/rules.nft
pkill -fx 'gost -C /hud/egress.yaml' || true
rm -f /run/egress.log
setsid gost -C /hud/egress.yaml >/run/egress.log 2>&1 &
ready='until [ "$(grep -c "listening on" /run/egress.log)" = 3 ]; do sleep 0.05; done'
timeout 10 sh -c "$ready" 2>/dev/null || {
  echo 'another process holds port 12345 or 12353' >&2
  exit 1
}
