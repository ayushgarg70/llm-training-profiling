#!/usr/bin/env bash
# Runs blocks of a run list unattended:  SESSION=s1 B=4 TP_ATTN=flex runs/chain.sh attn t1 ladder
# Progress: logs/<session>_progress.log (one line per block start/end). Safe to re-run after a preemption: finished runs skip.
cd "$(dirname "$0")/.."
export LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
S=${SESSION:?set SESSION, e.g. s1}
P="$LOG_DIR/${S}_progress.log"
[ $# -eq 0 ] && { echo "usage: SESSION=s1 runs/chain.sh block..."; exit 1; }
# Two training jobs on the same GPUs corrupt each other's timings.
processes=$(ps -eo args) || { echo "Cannot check for concurrent training" >&2; exit 1; }
if grep -qE "[l]aunch\.train" <<< "$processes"; then echo "$(date +%H:%M:%S) REFUSED: a training job is already running" >> "$P"; exit 1; fi
for b in "$@"; do
  limit=()
  if [ -n "${STOP_AT:-}" ]; then
    # Absolute UTC epoch supplied by the local watcher. Leave 15s to kill
    # children that ignore TERM, even after losing the SSH connection.
    if ! [[ "$STOP_AT" =~ ^[1-9][0-9]{0,10}$ ]] || ! command -v timeout >/dev/null; then
      echo "Invalid STOP_AT or missing timeout" >&2
      exit 2
    fi
    remaining=$((STOP_AT - $(date +%s) - 15))
    if [ "$remaining" -le 0 ]; then
      echo "$(date +%H:%M:%S) REFUSED: cleanup deadline reached" >> "$P"
      exit 124
    fi
    limit=(timeout -k 15s "${remaining}s")
  fi
  echo "$(date +%H:%M:%S) START $b" >> "$P"
  "${limit[@]}" "runs/$S.sh" "$b" > "$LOG_DIR/${S}_$b.log" 2>&1
  rc=$?   # capture before $(date) resets it
  echo "$(date +%H:%M:%S) END $b exit=$rc" >> "$P"
  if [ "$rc" -ne 0 ]; then
    tail -n 15 "$LOG_DIR/${S}_$b.log" >&2
    echo "$(date +%H:%M:%S) FAILED $b exit=$rc" >> "$P"
    exit "$rc"
  fi
done
echo "$(date +%H:%M:%S) ALL_DONE" >> "$P"
