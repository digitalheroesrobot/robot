#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" -ne 0 ]]; then
  echo "This helper accepts no arguments." >&2
  exit 2
fi
IP="/usr/sbin/ip"
[[ -x "$IP" ]] || IP="$(command -v ip || true)"
[[ -n "$IP" && -x "$IP" ]] || { echo "Cannot find ip command." >&2; exit 127; }
for iface in can1 can0 can2; do
  echo "Configuring $iface at 1000000 bit/s"
  "$IP" link set "$iface" down
  "$IP" link set "$iface" type can bitrate 1000000
  "$IP" link set "$iface" up
done
