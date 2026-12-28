# Shared by the run lists (source it). One "timed run" = a throwaway warm-up process with identical arguments,
# then the measured process, then one row appended to data/runs.csv. Nothing here profiles.
#   timed  <run_id> <experiment> <recipe> [TorchTitan overrides...]
#   parity <run_id> <experiment> <baseline_run_id|-> <recipe> [overrides...]   (records every step's loss)
#   trace  <name> <recipe> [overrides...]                                       (profiler on; never recorded as a timing)
# Environment: NGPU (default 1), STEPS (default 80 = 20 discarded + 60 timed), RECORD_ARGS (extra bench.record flags,
# e.g. "--provider nebius --preemptible"), OUT (dump folder, default outputs), CSV (default data/runs.csv).
PY=.venv/bin/python
# launch/run.sh for one node. A cluster run list sets LAUNCH=launch/multinode.sh and NODES.
LAUNCH=${LAUNCH:-launch/run.sh}
LOG_DIR=${LOG_DIR:-logs}
OUT=${OUT:-outputs}
CSV=${CSV:-data/runs.csv}
STEPS=${STEPS:-80}
PARITY_STEPS=${PARITY_STEPS:-400}

already_recorded() { [ -f "$CSV" ] && cut -d, -f1 "$CSV" | grep -qx "$1"; }

timed() {
  local id=$1 exp=$2 recipe=$3; shift 3
  # The memory sweep handles an expected OOM. Bash disables errexit inside
  # a function tested by "if", so propagate both launch failures explicitly.
  TIMED_FAILED_LOG=
  if already_recorded "$id"; then echo "SKIP $id (already in $CSV)"; return 0; fi   # makes a block resumable
  echo "== $id: warm-up"
  $LAUNCH "$recipe" --dump_folder "$OUT/warmup" --training.steps 25 --metrics.log_freq 50 "$@" > "$LOG_DIR/$id.warmup.log" 2>&1 \
    || { TIMED_FAILED_LOG="$LOG_DIR/$id.warmup.log"; return 1; }
  echo "== $id: timed ($STEPS steps)"
  $LAUNCH "$recipe" --dump_folder "$OUT" --run_id "$id" --training.steps "$STEPS" --metrics.log_freq 50 "$@" > "$LOG_DIR/$id.log" 2>&1 \
    || { TIMED_FAILED_LOG="$LOG_DIR/$id.log"; return 1; }
  $PY -m bench.record --run-id "$id" --experiment "$exp" --dump-folder "$OUT" --csv "$CSV" ${RECORD_ARGS:-}
}

parity() {
  local id=$1 exp=$2 base=$3 recipe=$4; shift 4
  if already_recorded "$id"; then echo "SKIP $id (already in $CSV)"; return 0; fi
  echo "== $id: loss run ($PARITY_STEPS steps)"
  $LAUNCH "$recipe" --dump_folder "$OUT" --run_id "$id" --record_loss --training.steps "$PARITY_STEPS" --metrics.log_freq 50 "$@" > "$LOG_DIR/$id.log" 2>&1
  local extra=""; [ "$base" != "-" ] && extra="--parity-baseline $base"
  $PY -m bench.record --run-id "$id" --experiment "$exp" --dump-folder "$OUT" --csv "$CSV" --notes "loss run" $extra ${RECORD_ARGS:-}
}

trace() {
  local name=$1 recipe=$2; shift 2
  if ls "traces/$name"/iteration_*/rank0_trace.json.gz >/dev/null 2>&1; then echo "SKIP trace $name (exists)"; return 0; fi
  echo "== trace $name"
  # 30 steps to reach steady state, then 3 profiled steps (after 2 profiler warm-up steps). TRACE_ACTIVE=<n>
  # profiles the last n steps instead of the last 3 (at most 13: the first 20 steps are never profiled).
  local active=${TRACE_ACTIVE:-3}
  [[ "$active" =~ ^[0-9]+$ ]] && [ "$active" -ge 1 ] && [ "$active" -le 13 ] || { echo "Invalid TRACE_ACTIVE" >&2; return 2; }
  $LAUNCH "$recipe" --dump_folder "$OUT/trace_$name" --training.steps 35 --metrics.log_freq 50 \
    --profiler.enable_profiling --profiler.profile_freq 35 --profiler.profiler_active "$active" --profiler.profiler_warmup 2 "$@" > "$LOG_DIR/trace_$name.log" 2>&1
  mkdir -p "traces/$name" && cp -r "$OUT/trace_$name/profiling/traces/"* "traces/$name/"
}
