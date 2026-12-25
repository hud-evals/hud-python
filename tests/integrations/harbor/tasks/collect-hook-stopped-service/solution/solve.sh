#!/bin/sh
set -eu
python3 -c 'import socket; socket.create_connection(("sidecar", 5678), 10).close()'
sleep 2
