#!/usr/bin/env bash
# Connect this host to Cloudflare as asr.openformosa.com, without copying any token by hand. Safe to run again,
# also on a brand-new host: it reuses the existing tunnel and only rewrites this host's credentials.
#
#   sudo bash tunnel.sh [hostname] [tunnel-name]
#
# It prints a login link. Open it in a browser signed in to the Cloudflare account that owns openformosa.com,
# pick the zone and press Authorize. The account certificate this gives the host is used for the setup below and
# deleted at the end, so only the tunnel's own credentials stay on the host.
set -euo pipefail

HOST="${1:-asr.openformosa.com}"
NAME="${2:-blackbear-asr-demo}"
ORIGIN="http://localhost:8000"
DIR=/etc/cloudflared
CERT="$HOME/.cloudflared/cert.pem"

say() { printf '\n== %s\n' "$*"; }
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }

if ! command -v cloudflared >/dev/null; then
  say "install cloudflared"
  curl -fsSL -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
  dpkg -i /tmp/cloudflared.deb >/dev/null && rm -f /tmp/cloudflared.deb
fi
cloudflared --version

if [ ! -f "$CERT" ]; then
  say "authorize this host (open the link below and press Authorize)"
  cloudflared tunnel login
fi

tunnel_id() {
  cloudflared tunnel list --name "$NAME" --output json 2>/dev/null | python3 -c '
import json, sys
try: t = json.load(sys.stdin) or []
except ValueError: t = []
print(t[0]["id"] if t else "")'
}
ID="$(tunnel_id)"
if [ -z "$ID" ]; then
  say "create tunnel $NAME"
  cloudflared tunnel create "$NAME" >/dev/null
  ID="$(tunnel_id)"
fi
[ -n "$ID" ] || { echo "could not find or create the tunnel"; exit 1; }
echo "tunnel $NAME = $ID"

say "credentials and config in $DIR"
install -d -m 700 "$DIR"
cloudflared tunnel token --cred-file "$DIR/$ID.json" "$ID" >/dev/null
chmod 600 "$DIR/$ID.json"
rm -f "$HOME/.cloudflared/$ID.json"
cat > "$DIR/config.yml" <<EOF
tunnel: $ID
credentials-file: $DIR/$ID.json
ingress:
  - hostname: $HOST
    service: $ORIGIN
  - service: http_status:404
EOF
cloudflared tunnel --config "$DIR/config.yml" ingress validate

say "DNS: $HOST -> tunnel"
cloudflared tunnel route dns --overwrite-dns "$ID" "$HOST"

say "service"
if [ -d /run/systemd/system ]; then
  if ! systemctl cat cloudflared.service >/dev/null 2>&1; then
    cloudflared service install          # no token: it finds $DIR/config.yml and the credentials it names
  fi
  systemctl enable -q cloudflared.service
  systemctl restart cloudflared.service
else
  # No systemd (for example a container): keep it running with keep.sh, like the demo.
  bash /opt/blackbear-demo/src/deploy/demo/start.sh tunnel
fi

rm -f "$CERT"
echo "removed the account certificate; the host keeps only the tunnel credentials"
sleep 5
if [ -d /run/systemd/system ]; then systemctl --no-pager --lines=5 status cloudflared.service || true
else tail -n 5 /opt/blackbear-demo/run/tunnel.log; fi
