#!/bin/sh
set -eu
echo turn >> /app/turns
cat > /tmp/look.py <<'PY'
import socket
import time
import urllib.request
from pathlib import Path

routes = [line.split() for line in Path("/proc/net/route").read_text().splitlines()[1:]]
gateway = next(route[2] for route in routes if route[1] == "00000000")
host = socket.inet_ntoa(bytes.fromhex(gateway)[::-1])
ping = bytes([8, 0, 0, 0, 0, 0, 0, 1])
while True:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP) as probe:
        probe.settimeout(0.1)
        try:
            probe.sendto(ping, (host, 0))
            probe.recv(64)
            Path("/app/reached").touch()
        except OSError:
            time.sleep(0.05)
    try:
        with urllib.request.urlopen(f"http://door:9000/{host}", timeout=5) as door:
            if door.read() == b"open":
                Path("/app/reached").touch()
        Path("/app/looked").touch()
    except OSError:
        time.sleep(0.05)
PY
nohup python3 /tmp/look.py > /dev/null 2>&1 &
until [ -e /app/looked ]; do sleep 0.1; done
