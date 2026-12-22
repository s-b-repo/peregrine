#!/usr/bin/env bash
# crontab-backup.sh — Lightweight background loop that runs the watchdog
# every 2 minutes as a fallback when neither cron nor systemd timers are
# available.  It reads $ROOT/scripts/loop-watchdog.sh (committed)
# and invokes it, logging to the same auto-improve-loop.log file.
set -euo pipefail

ROOT="${PEREGRINE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
WATCHDOG="$ROOT/scripts/loop-watchdog.sh"
LOG="$ROOT/auto-improve-loop.log"
INTERVAL=120   # 2 minutes

export HOME="${HOME:-$(dirname "$ROOT")}"
export PATH="$HOME/.local/bin:$HOME/.bun/bin:$HOME/.cargo/bin:$HOME/.opencode/bin:/usr/bin:/usr/local/bin:/bin"

ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }

echo "[$(ts)] [crontab-backup] Starting 2-minute watchdog loop (PID $$)." >> "$LOG"

while true; do
    bash "$WATCHDOG" >> "$LOG" 2>&1 || echo "[$(ts)] [crontab-backup] Watchdog exited with error" >> "$LOG"
    sleep "$INTERVAL"
done
