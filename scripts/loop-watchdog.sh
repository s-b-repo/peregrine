#!/usr/bin/env bash
# loop-watchdog.sh — keep the auto-improve loop alive for its 1-week window.
#
# Invoked every 2 minutes by whichever scheduler is active (systemd user
# timer `loop-watchdog.timer`, crontab entry in scripts/peregrine-crontab,
# or the fallback loops in cron-watchdog-loop.sh / crontab-backup.sh). This
# file was previously gitignored and missing from fresh clones, which broke
# every one of those callers; it is committed now and root-relative
# (PEREGRINE_ROOT overrides the checkout-location default).
#
# Contract (shared with cron-watchdog-loop.sh / check-watchdog-status.sh):
#   - $ROOT/.watchdog-start.time stamps the window start on first run;
#     after ONE_WEEK_SECONDS the window is over: stop scheduling, remove
#     the marker, and do not restart the loop.
#   - $ROOT/auto-improve-loop.pid is written by the loop itself; if that
#     process is dead (or the file is missing), restart the loop detached.
set -uo pipefail

ROOT="${PEREGRINE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
LOG="$ROOT/auto-improve-loop.log"
PID_FILE="$ROOT/auto-improve-loop.pid"
START_MARKER="$ROOT/.watchdog-start.time"
LOOP_SCRIPT="$ROOT/scripts/auto-improve-loop.sh"
ONE_WEEK_SECONDS=604800

ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "[$(ts)] [loop-watchdog] $*" | tee -a "$LOG"; }

now=$(date +%s)
if [ -f "$START_MARKER" ]; then
    start=$(cat "$START_MARKER" 2>/dev/null || echo "$now")
else
    echo "$now" > "$START_MARKER"
    start="$now"
    log "1-week window started (marker stamped)."
fi
# A corrupt marker (non-numeric) restarts the window rather than wedging.
case "$start" in
    ''|*[!0-9]*) start="$now"; echo "$now" > "$START_MARKER" ;;
esac

elapsed=$((now - start))
if [ "$elapsed" -ge "$ONE_WEEK_SECONDS" ]; then
    log "1-week window complete (elapsed=${elapsed}s). Stopping scheduling; loop will not be restarted."
    systemctl --user stop loop-watchdog.timer 2>/dev/null || true
    systemctl --user disable loop-watchdog.timer 2>/dev/null || true
    if command -v crontab >/dev/null 2>&1; then
        crontab -l 2>/dev/null | grep -v 'loop-watchdog\.sh' | crontab - 2>/dev/null || true
    fi
    rm -f "$START_MARKER" 2>/dev/null || true
    exit 0
fi

# Loop liveness: PID file written by the loop itself.
alive=0
if [ -f "$PID_FILE" ]; then
    pid=$(tr -d '[:space:]' < "$PID_FILE")
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        alive=1
    fi
fi

if [ "$alive" -eq 1 ]; then
    exit 0
fi

if [ ! -x "$LOOP_SCRIPT" ]; then
    log "ERROR: loop script missing or not executable: $LOOP_SCRIPT"
    exit 1
fi

log "Auto-improve loop not running — restarting."
nohup bash "$LOOP_SCRIPT" >> "$LOG" 2>&1 &
log "Restarted (launcher PID $!)."
