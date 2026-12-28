#!/usr/bin/env bash
# One H100: why did rowwise FP8 lose (experiment T9)? The 1B at four sequences of 4,096 tokens, as in the ladder.
#   runs/s7.sh setup | t0a | anchors | filter | casts | trace | loss | where
#   anchors   compiled BF16 and rowwise FP8 on every layer, again, on this machine (the two rungs being explained)
#   filter    rowwise FP8 only on the layers torchao's size filter keeps (33 of 81; configs.recipes.fp8_small_layers)
#   casts     compiled BF16 with the compiler setting that the rowwise recipe turns on for the whole model
#   trace     three profiled steps of each recipe, then the breakdowns
#   loss      400 steps each, same seed and data order: the baseline again, then every recipe above against it
#   where     added during the session: FP8 on the head alone, on everything but the head, and on the 48 small layers
# Every run ID starts with s7-. A row is recorded only if the run's own count of FP8 layers and its compiler
# setting are the ones named here (bench/record.py, experiment T9). Timing blocks never profile.
# Predictions: notes/PREDICTIONS.md, "FP8 controls", written before any of these ran.
set -euo pipefail
cd "$(dirname "$0")/.."
export LOG_DIR=${LOG_DIR:-logs/s7}
mkdir -p "$LOG_DIR"
source runs/lib.sh
# Provider differences (PATH additions), written during preparation.
if [ -f outputs/site.env ]; then source outputs/site.env; fi
export TP_ATTN=flex
B=4
BS="--training.local_batch_size $B"
RECORD_BASE=${RECORD_ARGS:---provider nebius --preemptible}
export NGPU=${NGPU:-1}
[ "$NGPU" = 1 ] || { echo "Stage 7 requires NGPU=1" >&2; exit 1; }
block=${1:?stage 7 block}
if [ -n "${STOP_AT:-}" ]; then
  [[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124
fi

# NCCL opens a socket even for a process group of one, and on a Kubernetes pod its own choice of interface can
# be one the node cannot reach (Dec 25: "No route to host"). Name the interface that holds this node's address.
# Only off Nebius: its one-GPU VM ran the ladder without this, and the repeat should start the same way.
case "$RECORD_BASE" in
  *"--provider nebius"*) ;;
  *)
    if command -v getent >/dev/null && command -v ip >/dev/null; then
      node_ip=$(getent hosts "$(hostname)" | awk '{print $1; exit}')
      iface=$(ip -o -4 addr show | awk -v ip="$node_ip" '{split($4, a, "/"); if (a[1] == ip) print $2}' | head -n 1)
      [ -n "$iface" ] || { echo "Cannot find the interface of this node's address" >&2; exit 1; }
      export NCCL_SOCKET_IFNAME="=$iface"
    fi ;;
esac

# name -> recipe, how many of the 1B's 81 linear layers are FP8, the compiler setting
describe() {
  case "$1" in
    compile)       RECIPE=llama1b_compile;       F8=0;  CASTS=off ;;
    fp8)           RECIPE=llama1b_fp8;           F8=81; CASTS=on ;;
    fp8-filter)    RECIPE=llama1b_fp8_filter;    F8=33; CASTS=on ;;
    compile-casts) RECIPE=llama1b_compile_casts; F8=0;  CASTS=on ;;
    base)          RECIPE=llama1b_baseline;      F8=0;  CASTS=off ;;
    fp8-small)     RECIPE=llama1b_fp8_small;     F8=48; CASTS=on ;;
    fp8-head)      RECIPE=llama1b_fp8_head;      F8=1;  CASTS=on ;;
    fp8-nohead)    RECIPE=llama1b_fp8_nohead;    F8=80; CASTS=on ;;
    *) echo "Unknown recipe name $1" >&2; return 2 ;;
  esac
  RECORD_ARGS="$RECORD_BASE --float8-layers $F8 --precision-casts $CASTS"
}

three() {      # three timed runs of one recipe
  local name=$1 r
  describe "$name"
  for r in 1 2 3; do timed "s7-$name-$TP_ATTN-b$B-r$r" T9 "$RECIPE" $BS; done
}

case "$block" in
setup)
  scripts/bootstrap_gpu.sh env
  scripts/check_gpu.sh
  "$PY" -m data_prep.pilot check
  "$PY" - <<'PYE'
from pathlib import Path
import torch
if not Path("data/shards/pilot.bin").is_file() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected the pilot corpus and exactly one GPU")
if "H100" not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (9, 0):
    raise SystemExit("Unexpected GPU")
PYE
  # What the GPU is allowed to draw and how it is clocked, before anything runs.
  nvidia-smi --query-gpu=index,name,power.limit,power.default_limit,temperature.gpu,clocks.max.sm --format=csv > "$LOG_DIR/gpu-limits.txt" || true
  cat "$LOG_DIR/gpu-limits.txt" ;;
t0a)         # the bare multiplies and the copy rate on this card, beside the Dec 22 card's
  [ -f data/ceilings/s7-t0a.json ] || "$PY" -m bench.ceilings --output data/ceilings/s7-t0a.json ;;
anchors)
  three compile
  three fp8 ;;
filter)
  three fp8-filter ;;
casts)
  three compile-casts ;;
where)       # added during the session: which layers carry the cost (predictions 9 to 12)
  three fp8-head
  three fp8-nohead
  three fp8-small ;;
trace)
  for name in ${TRACE_NAMES:-fp8-filter compile-casts compile fp8 fp8-head fp8-nohead}; do   # the last two added during the session
    describe "$name"
    t="s7-$name-$TP_ATTN-b$B"
    if ! ls "traces/$t"/iteration_*/rank0_trace.json.gz >/dev/null 2>&1; then
      # A profiled run is never recorded. It names itself only to leave its own account of what it was.
      trace "$t" "$RECIPE" $BS --run_id "$t-trace"
    fi
    "$PY" -m bench.record --what-ran "$OUT/trace_$t/timing/$t-trace_rank0.json" --float8-layers "$F8" --precision-casts "$CASTS"
    f=("traces/$t"/iteration_*/rank0_trace.json.gz)
    [[ ${#f[@]} == 1 && -s "${f[0]}" ]] || { echo "Expected one rank-0 trace" >&2; exit 1; }
    [ -f "data/breakdowns/$t.rank0_trace.json" ] || "$PY" -m analysis.breakdown "${f[0]}" --expected-steps 3 --run-id "$t"
  done ;;
loss)
  describe base
  parity "s7-base-$TP_ATTN-b$B-loss" T9 - "$RECIPE" $BS
  for name in ${LOSS_NAMES:-fp8-filter compile-casts fp8 compile}; do
    describe "$name"
    parity "s7-$name-$TP_ATTN-b$B-loss" T9 "s7-base-$TP_ATTN-b$B-loss" "$RECIPE" $BS
  done ;;
*) echo "unknown block: $block"; exit 1 ;;
esac
