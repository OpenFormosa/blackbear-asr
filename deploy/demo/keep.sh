#!/usr/bin/env bash
# keep.sh NAME COMMAND...  Run COMMAND in the background and restart it 5 s after it exits.
# For hosts without systemd (for example a container whose PID 1 is not an init system).
# Running it again with the same NAME stops the old copy first. Pid and log: /opt/blackbear-demo/run/NAME.{pid,log}
#   keep.sh stop NAME     stops it
set -u
RUN=/opt/blackbear-demo/run
mkdir -p "$RUN"

stop() {
  local pidf="$RUN/$1.pid"
  # Signal the whole process group (the loop, the program and its children), even if the loop itself already died.
  if [ -f "$pidf" ] && kill -0 -- "-$(cat "$pidf")" 2>/dev/null; then
    kill -TERM -- "-$(cat "$pidf")" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 -- "-$(cat "$pidf")" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$(cat "$pidf")" 2>/dev/null || true
  fi
  rm -f "$pidf"
}

if [ "${1:-}" = stop ]; then stop "$2"; exit 0; fi
NAME="$1"; shift
stop "$NAME"
LOG="$RUN/$NAME.log"
[ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 52428800 ] && mv -f "$LOG" "$LOG.1"     # keep logs under ~100 MB
# After the program exits, anything it left behind in the group (for example model processes holding GPU memory)
# is killed before the next start.
setsid bash -c 'echo $$ > "$0"
  while true; do
    "$@"; rc=$?
    for p in $(pgrep -g $$); do [ "$p" != $$ ] && kill -KILL "$p" 2>/dev/null; done
    echo "== $(date -Is) exited ($rc), restarting in 5 s"; sleep 5
  done' \
  "$RUN/$NAME.pid" "$@" >>"$LOG" 2>&1 </dev/null &
for _ in $(seq 1 10); do [ -s "$RUN/$NAME.pid" ] && break; sleep 0.2; done
echo "$NAME running (pid $(cat "$RUN/$NAME.pid" 2>/dev/null), log $LOG)"
