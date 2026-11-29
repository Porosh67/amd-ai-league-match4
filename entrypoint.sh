#!/usr/bin/env bash
set -e
mkdir -p /app/input /app/output
python3 /app/server.py &
P=$!
trap "kill $P 2>/dev/null || true" EXIT
wait $P
