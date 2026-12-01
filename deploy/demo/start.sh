#!/usr/bin/env bash
# Start or restart the demo and its Cloudflare Tunnel on a host without systemd. install.sh and tunnel.sh call it.
# Nothing starts these again after the host restarts, so run it once more then:
#   sudo bash /opt/blackbear-demo/src/deploy/demo/start.sh          # both
#   sudo bash /opt/blackbear-demo/src/deploy/demo/start.sh demo     # only the demo server
#   sudo bash /opt/blackbear-demo/src/deploy/demo/start.sh tunnel   # only the tunnel
# A second argument "ensure" starts only what is not running yet and leaves running copies alone. The uptime check
# (.github/workflows/demo-uptime.yml) calls "start.sh all ensure" over SSH, so after a container restart both come back.
set -eu
WHAT="${1:-all}"
APP=/opt/blackbear-demo
KEEP=(bash "$APP/src/deploy/demo/keep.sh")
[ "${2:-}" = ensure ] && KEEP+=(ensure)
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
set -a; . /etc/blackbear-demo.env; set +a

if [ "$WHAT" = all ] || [ "$WHAT" = demo ]; then
  if [ -f "$APP/model/config.json" ]; then
    cd "$APP/src"
    # Same settings as the systemd unit in install.sh. setpriv drops to the service user and keeps the environment.
    HOME="$APP" BB_MODEL="$APP/model" BB_TRUST_CF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${KEEP[@]}" demo setpriv --reuid=blackbear --regid=blackbear --init-groups \
      "$APP/venv/bin/uvicorn" server:app --app-dir "$APP/src/deploy/demo" --host 127.0.0.1 --port 8000 \
      --ws-ping-interval 20 --no-server-header --no-access-log --no-proxy-headers --log-level warning
  else
    echo "not starting the demo: no weights in $APP/model"
  fi
fi

if [ "$WHAT" = all ] || [ "$WHAT" = tunnel ]; then
  if [ -f /etc/cloudflared/config.yml ]; then
    "${KEEP[@]}" tunnel cloudflared --no-autoupdate --config /etc/cloudflared/config.yml tunnel run
  elif [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
    TUNNEL_TOKEN="$CF_TUNNEL_TOKEN" "${KEEP[@]}" tunnel cloudflared --no-autoupdate tunnel run   # token via env, not argv
  else
    echo "no tunnel configured yet (run tunnel.sh)"
  fi
fi
