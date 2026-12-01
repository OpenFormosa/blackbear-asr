#!/usr/bin/env bash
# set-secret.sh NAME  Ask for one secret without showing it, store it in /etc/blackbear-demo.env, then restart the demo.
#   ssh -t user@host sudo bash /opt/blackbear-demo/src/deploy/demo/set-secret.sh BB_FEEDBACK_TOKEN
# The value is read with "read -s": it is not echoed, not passed on a command line and not kept in shell history.
set -euo pipefail
NAME="${1:-}"
case "$NAME" in
  BB_FEEDBACK_TOKEN|BB_TURNSTILE_SECRET|HF_TOKEN|CF_TUNNEL_TOKEN) ;;
  *) echo "usage: set-secret.sh BB_FEEDBACK_TOKEN|BB_TURNSTILE_SECRET|HF_TOKEN|CF_TUNNEL_TOKEN" >&2; exit 2 ;;
esac
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
ENV_FILE=/etc/blackbear-demo.env
[ -t 0 ] || { echo "needs a terminal: use ssh -t" >&2; exit 1; }
IFS= read -rsp "Paste $NAME, then press Enter (nothing is shown): " VAL; echo
[ -n "$VAL" ] || { echo "empty, nothing changed" >&2; exit 1; }
case "$VAL" in *[[:space:]\'\"\\\$\`]*) echo "unexpected characters, nothing changed" >&2; exit 1 ;; esac

umask 077
touch "$ENV_FILE"
TMP="$(mktemp "$ENV_FILE.XXXXXX")"
grep -v "^$NAME=" "$ENV_FILE" >"$TMP" || true
printf '%s=%s\n' "$NAME" "$VAL" >>"$TMP"
unset VAL
chmod 600 "$TMP"; mv -f "$TMP" "$ENV_FILE"
echo "$NAME saved in $ENV_FILE"

if [ -d /run/systemd/system ]; then
  systemctl restart blackbear-demo
else
  bash "$(dirname "$0")/start.sh" demo
fi
echo "demo restarting; the model takes about a minute to load"
