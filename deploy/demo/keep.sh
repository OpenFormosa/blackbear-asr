#!/usr/bin/env bash
# keep.sh NAME COMMAND...  Run COMMAND in the background and restart it 5 s after it exits.
# For hosts without systemd (for example a container whose PID 1 is not an init system).
# Running it again with the same NAME stops the old copy first. Pid and log: /opt/blackbear-demo/run/NAME.{pid,log}
#   keep.sh ensure NAME COMMAND...   starts it only if it is not running yet (for boot hooks; safe to repeat)
#   keep.sh stop NAME                stops it
set -u
RUN=/opt/blackbear-demo/run
mkdir -p "$RUN"

# Every process of a copy carries BB_KEEP=NAME in its environment. After a container restart the pid file is
# stale and its number may belong to an unrelated process, so a group counts as ours only if a member has the mark.
ours() {
  local pidf="$RUN/$1.pid" p
  [ -s "$pidf" ] || return 1
  # The loop itself has the pid file in its command line (also true for copies started by older versions).
  tr '\0' '\n' 2>/dev/null <"/proc/$(cat "$pidf")/cmdline" | grep -qxF "$pidf" && return 0
  for p in $(pgrep -g "$(cat "$pidf")" 2>/dev/null); do
    tr '\0' '\n' 2>/dev/null <"/proc/$p/environ" | grep -qx "BB_KEEP=$1" && return 0
  done
  return 1
}

stop() {
  local pidf="$RUN/$1.pid"
  # Signal the whole process group (the loop, the program and its children), even if the loop itself already died.
  if ours "$1"; then
    kill -TERM -- "-$(cat "$pidf")" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 -- "-$(cat "$pidf")" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$(cat "$pidf")" 2>/dev/null || true
  fi
  rm -f "$pidf"
}

case "${1:-}" in
  stop) stop "$2"; exit 0 ;;
  ensure) shift; if ours "$1"; then echo "$1 already running (pid $(cat "$RUN/$1.pid"))"; exit 0; fi ;;
esac
NAME="$1"; shift
stop "$NAME"
LOG="$RUN/$NAME.log"
[ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 52428800 ] && mv -f "$LOG" "$LOG.1"     # keep logs under ~100 MB
# After the program exits, anything it left behind in the group (for example model processes holding GPU memory)
# is killed before the next start.
BB_KEEP="$NAME" setsid bash -c 'echo $$ > "$0"
  while true; do
    "$@"; rc=$?
    for p in $(pgrep -g $$); do [ "$p" != $$ ] && kill -KILL "$p" 2>/dev/null; done
    echo "== $(date -Is) exited ($rc), restarting in 5 s"; sleep 5
  done' \
  "$RUN/$NAME.pid" "$@" >>"$LOG" 2>&1 </dev/null &
for _ in $(seq 1 10); do [ -s "$RUN/$NAME.pid" ] && break; sleep 0.2; done
echo "$NAME running (pid $(cat "$RUN/$NAME.pid" 2>/dev/null), log $LOG)"
