#!/usr/bin/env bash
set -euo pipefail
if [[ "$EUID" -ne 0 ]]; then
  echo "Run: sudo bash ~/openarmx_ws/controlstation/operator_station/scripts/install_can_helper.sh" >&2
  exit 1
fi
TARGET_USER="${SUDO_USER:-}"
if [[ -z "$TARGET_USER" || "$TARGET_USER" == root ]] || ! id "$TARGET_USER" >/dev/null 2>&1; then
  echo "Run through sudo from the normal desktop user account." >&2
  exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
install -o root -g root -m 0755 "$SCRIPT_DIR/can_setup_root.sh" /usr/local/sbin/openarmx-configure-all-can
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
printf '%s ALL=(root) NOPASSWD: /usr/local/sbin/openarmx-configure-all-can\n' "$TARGET_USER" > "$TMP"
chmod 0440 "$TMP"
visudo -cf "$TMP"
install -o root -g root -m 0440 "$TMP" /etc/sudoers.d/openarmx-configure-all-can
echo "Installed restricted CAN0/CAN1/CAN2 setup helper for $TARGET_USER."
