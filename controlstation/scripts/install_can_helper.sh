#!/usr/bin/env bash
# Install one fixed, root-owned CAN setup helper and a single-command sudoers rule.
set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo "Run once with: sudo bash ~/openarmx_ws/controlstation/scripts/install_can_helper.sh" >&2
  exit 1
fi

TARGET_USER="${SUDO_USER:-}"
if [[ -z "$TARGET_USER" || "$TARGET_USER" == "root" ]] || ! id "$TARGET_USER" >/dev/null 2>&1; then
  echo "Run this installer through sudo from the normal desktop user account." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_HELPER="$SCRIPT_DIR/openarmx_configure_can_root.sh"
if [[ ! -f "$SOURCE_HELPER" ]]; then
  echo "Missing helper source: $SOURCE_HELPER" >&2
  exit 1
fi

install -o root -g root -m 0755 "$SOURCE_HELPER" /usr/local/sbin/openarmx-configure-can

SUDOERS_TMP="$(mktemp)"
trap 'rm -f "$SUDOERS_TMP"' EXIT
printf '%s ALL=(root) NOPASSWD: /usr/local/sbin/openarmx-configure-can\n' "$TARGET_USER" > "$SUDOERS_TMP"
chmod 0440 "$SUDOERS_TMP"
visudo -cf "$SUDOERS_TMP"
install -o root -g root -m 0440 "$SUDOERS_TMP" /etc/sudoers.d/openarmx-configure-can

echo "Installed password-free, single-command CAN configuration for user: $TARGET_USER"
echo "Only /usr/local/sbin/openarmx-configure-can is allowed; no shell or arbitrary command is granted."
