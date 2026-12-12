#!/usr/bin/env bash
# Configure only the active left-arm CAN interface.
set -euo pipefail

if [[ "$#" -ne 0 ]]; then
  echo "This helper accepts no arguments." >&2
  exit 2
fi

IP="/usr/sbin/ip"
if [[ ! -x "$IP" ]]; then
  IP="$(command -v ip || true)"
fi
if [[ -z "$IP" || ! -x "$IP" ]]; then
  echo "Cannot find the ip command." >&2
  exit 127
fi

echo "=== CONFIGURE CAN1 (LEFT ARM) ==="
"$IP" link set can1 down
"$IP" link set can1 type can bitrate 1000000
"$IP" link set can1 up

echo "CAN1 CONFIGURATION COMPLETED"
