#!/usr/bin/env bash
# Install or update the BlackBear-ASR demo on a fresh Ubuntu GPU host. Safe to run again: it only adds what is missing
# and restarts the services. Nothing on the host is needed except this script and /etc/blackbear-demo.env.
#
#   sudo cp demo.env.example /etc/blackbear-demo.env && sudo chmod 600 /etc/blackbear-demo.env   # then fill it in
#   curl -fsSL https://raw.githubusercontent.com/OpenFormosa/blackbear-asr/main/deploy/demo/install.sh | sudo bash
#   sudo bash install.sh <git-ref>          # pin a branch, tag or commit (default: main)
set -euo pipefail

REF="${1:-main}"
REPO="https://github.com/OpenFormosa/blackbear-asr.git"
APP=/opt/blackbear-demo
ENV_FILE=/etc/blackbear-demo.env
USER_NAME=blackbear

say() { printf '\n== %s\n' "$*"; }
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy demo.env.example and fill it in)"; exit 1; }
chmod 600 "$ENV_FILE"
set -a; . "$ENV_FILE"; set +a
MISSING=()

say "system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git curl ca-certificates libsndfile1 strace >/dev/null
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

say "service user"
id "$USER_NAME" >/dev/null 2>&1 || useradd --system --create-home --home-dir "$APP" --shell /usr/sbin/nologin "$USER_NAME"
install -d -o "$USER_NAME" -g "$USER_NAME" "$APP"

say "uv and Python 3.12"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
export UV_CACHE_DIR="$APP/.cache/uv" UV_PYTHON_INSTALL_DIR="$APP/.python"
as_app() { sudo -u "$USER_NAME" -H env UV_CACHE_DIR="$UV_CACHE_DIR" UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" "$@"; }

say "code ($REF)"
if [ -d "$APP/src/.git" ]; then
  as_app git -C "$APP/src" fetch -q origin "$REF"
  as_app git -C "$APP/src" checkout -q --force FETCH_HEAD
else
  as_app git clone -q "$REPO" "$APP/src"
  as_app git -C "$APP/src" fetch -q origin "$REF"
  as_app git -C "$APP/src" checkout -q --force FETCH_HEAD
fi
as_app git -C "$APP/src" log -1 --oneline

say "Python environment"
[ -x "$APP/venv/bin/python" ] || as_app uv venv -q --python 3.12 "$APP/venv"
as_app uv pip install -q --python "$APP/venv/bin/python" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
as_app uv pip install -q --python "$APP/venv/bin/python" -e "$APP/src" fastapi "uvicorn[standard]" httpx
as_app "$APP/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible to torch'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

say "model weights"
if [ -n "${HF_TOKEN:-}" ]; then
  as_app env HF_TOKEN="$HF_TOKEN" "$APP/venv/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download('OpenFormosa/blackbear-asr', local_dir='/opt/blackbear-demo/model', token=os.environ['HF_TOKEN'])
print('weights in', p)
PY
elif [ -f "$APP/model/config.json" ]; then
  echo "HF_TOKEN is empty; keeping the weights already in $APP/model"
else
  MISSING+=("model weights: set HF_TOKEN, or copy them into $APP/model from a computer that can download them (see README)")
fi
[ -d "$APP/model" ] && chown -R "$USER_NAME:$USER_NAME" "$APP/model"
[ -n "${BB_TURNSTILE_SITEKEY:-}" ] || MISSING+=("BB_TURNSTILE_SITEKEY (no bot check; see README for pre-clearance)")

say "services"
if [ -d /run/systemd/system ]; then
  MPS_LINES=""
  if [ "${BB_MPS:-0}" = "1" ]; then
    cat > /etc/systemd/system/blackbear-mps.service <<EOF
[Unit]
Description=NVIDIA MPS for the BlackBear-ASR demo
After=multi-user.target
[Service]
Type=forking
User=$USER_NAME
Environment=CUDA_MPS_PIPE_DIRECTORY=$APP/mps/pipe
Environment=CUDA_MPS_LOG_DIRECTORY=$APP/mps/log
ExecStartPre=/usr/bin/mkdir -p $APP/mps/pipe $APP/mps/log
ExecStart=/usr/bin/nvidia-cuda-mps-control -d
ExecStop=/bin/sh -c 'echo quit | /usr/bin/nvidia-cuda-mps-control'
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
    MPS_LINES="Requires=blackbear-mps.service
After=blackbear-mps.service"
    systemctl daemon-reload; systemctl enable -q --now blackbear-mps.service
  else
    systemctl disable -q --now blackbear-mps.service 2>/dev/null || true
  fi

  cat > /etc/systemd/system/blackbear-demo.service <<EOF
[Unit]
Description=BlackBear-ASR public demo
After=network-online.target
Wants=network-online.target
$MPS_LINES

[Service]
User=$USER_NAME
WorkingDirectory=$APP/src
EnvironmentFile=$ENV_FILE
Environment=BB_MODEL=$APP/model
Environment=BB_TRUST_CF=1
Environment=CUDA_MPS_PIPE_DIRECTORY=$APP/mps/pipe
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=$APP/venv/bin/uvicorn server:app --app-dir $APP/src/deploy/demo --host 127.0.0.1 --port 8000 --ws-ping-interval 20 --no-server-header --no-access-log --no-proxy-headers --log-level warning
Restart=always
RestartSec=5
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=$APP
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable -q blackbear-demo.service
  if [ -f "$APP/model/config.json" ]; then systemctl restart blackbear-demo.service; else echo "not starting the demo: no weights yet"; fi

else
  # No systemd (for example a container): start.sh runs the demo under keep.sh, which restarts it if it exits.
  echo "no systemd on this host: using $APP/src/deploy/demo/start.sh"
  bash "$APP/src/deploy/demo/start.sh" demo
fi

say "Cloudflare Tunnel"
if [ ! -d /run/systemd/system ]; then
  if [ -f /etc/cloudflared/config.yml ] || [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
    command -v cloudflared >/dev/null || { curl -fsSL -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb && dpkg -i /tmp/cloudflared.deb >/dev/null && rm -f /tmp/cloudflared.deb; }
    bash "$APP/src/deploy/demo/start.sh" tunnel
  else
    MISSING+=("Cloudflare Tunnel: run 'sudo bash $APP/src/deploy/demo/tunnel.sh' (browser login, no token), or set CF_TUNNEL_TOKEN")
  fi
elif [ -f /etc/cloudflared/config.yml ] && systemctl cat cloudflared.service >/dev/null 2>&1; then
  systemctl restart cloudflared.service          # set up by tunnel.sh (browser login, no token)
  echo "tunnel from /etc/cloudflared/config.yml"
elif [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  if ! command -v cloudflared >/dev/null; then
    curl -fsSL -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
    dpkg -i /tmp/cloudflared.deb >/dev/null && rm -f /tmp/cloudflared.deb
  fi
  if ! systemctl cat cloudflared.service >/dev/null 2>&1; then
    cloudflared service install "$CF_TUNNEL_TOKEN"
  fi
  systemctl restart cloudflared.service
else
  MISSING+=("Cloudflare Tunnel: run 'sudo bash $APP/src/deploy/demo/tunnel.sh' (browser login, no token), or set CF_TUNNEL_TOKEN")
fi

# Optional: let the uptime check (.github/workflows/demo-uptime.yml) bring the demo back after a container restart.
# The key in restart-key.pub may only run "start.sh all ensure": no shell, no forwarding. See README.
PUB="$APP/src/deploy/demo/restart-key.pub"
if [ ! -d /run/systemd/system ] && [ -s "$PUB" ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  say "restart key for the uptime check"
  AK="$(getent passwd "$SUDO_USER" | cut -d: -f6)/.ssh/authorized_keys"
  install -d -m 700 -o "$SUDO_USER" "$(dirname "$AK")"; touch "$AK"; chown "$SUDO_USER" "$AK"; chmod 600 "$AK"
  if ! grep -qF "$(awk '{print $2}' "$PUB")" "$AK"; then
    echo "command=\"sudo -n /bin/bash $APP/src/deploy/demo/start.sh all ensure\",restrict $(cat "$PUB")" >>"$AK"
  fi
  echo "added to $AK (forced command: start.sh all ensure)"
fi

if [ ${#MISSING[@]} -gt 0 ]; then
  say "still missing in $ENV_FILE"; printf ' - %s\n' "${MISSING[@]}"
  echo "fill them in, then run this script again"
fi
[ -f "$APP/model/config.json" ] || exit 0

say "waiting for the model copies"
for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/healthz >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS http://127.0.0.1:8000/api/status && echo
if [ -d /run/systemd/system ]; then echo "logs: journalctl -u blackbear-demo -f"; else echo "logs: $APP/run/demo.log (after a host restart: sudo bash $APP/src/deploy/demo/start.sh)"; fi
