#!/usr/bin/env bash
# One H100: is the output head's FP8 cost about its size or about not being compiled (experiment T10)?
# The 1B at four sequences of 4,096 tokens, as in the ladder and in runs/s7.sh.
#   runs/s8.sh setup | anchors | head | eager | trace | loss
#   anchors   compiled BF16 and FP8 on the head alone, again, on this machine (Dec 28: 305.6 and 366.3 ms)
#   head      the head compiled as well as the blocks: BF16, FP8 on the head alone, FP8 on all 81 layers
#   eager     nothing compiled (the fused-optimizer rung): BF16, and FP8 on the 80 layers inside the blocks
#   trace     three profiled steps of each new recipe, then the breakdowns
#   loss      400 steps each, same seed and data order: the baseline, then the three head-compiled recipes against it
#             (FP8 on the head alone was added during the session, once it turned out faster than compiled BF16)
# Every run ID starts with s8-. A row is recorded only if the run's own count of FP8 layers, its compiler setting
# and whether its head was compiled are the ones named here (bench/record.py, experiment T10).
# Predictions: notes/PREDICTIONS.md, "The head, compiled", written before any of these ran.
set -euo pipefail
cd "$(dirname "$0")/.."
export LOG_DIR=${LOG_DIR:-logs/s8}
mkdir -p "$LOG_DIR"
source runs/lib.sh
if [ -f outputs/site.env ]; then source outputs/site.env; fi
export TP_ATTN=flex
B=4
BS="--training.local_batch_size $B"
RECORD_BASE=${RECORD_ARGS:---provider nebius --preemptible}
export NGPU=${NGPU:-1}
[ "$NGPU" = 1 ] || { echo "Stage 8 requires NGPU=1" >&2; exit 1; }
block=${1:?stage 8 block}
if [ -n "${STOP_AT:-}" ]; then
  [[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124
fi

# name -> recipe, FP8 layers of the 1B's 81, the compiler setting, whether the head is compiled
describe() {
  case "$1" in
    compile)          RECIPE=llama1b_compile;          F8=0;  CASTS=off; HEAD=no ;;
    fp8-head)         RECIPE=llama1b_fp8_head;         F8=1;  CASTS=on;  HEAD=no ;;
    compile-chead)    RECIPE=llama1b_compile_chead;    F8=0;  CASTS=off; HEAD=yes ;;
    fp8-head-chead)   RECIPE=llama1b_fp8_head_chead;   F8=1;  CASTS=on;  HEAD=yes ;;
    fp8-chead)        RECIPE=llama1b_fp8_chead;        F8=81; CASTS=on;  HEAD=yes ;;
    fused)            RECIPE=llama1b_fused;            F8=0;  CASTS=off; HEAD=no ;;
    # TorchTitan switches the compiler setting on for every rowwise FP8 model, compiled or not; with nothing compiled it
    # does nothing. The first version of this line said off, and the recorder refused the first run.
    fp8-blocks-eager) RECIPE=llama1b_fp8_blocks_eager; F8=80; CASTS=on;  HEAD=no ;;
    base)             RECIPE=llama1b_baseline;         F8=0;  CASTS=off; HEAD=no ;;
    *) echo "Unknown recipe name $1" >&2; return 2 ;;
  esac
  RECORD_ARGS="$RECORD_BASE --float8-layers $F8 --precision-casts $CASTS --head-compiled $HEAD"
}

three() {      # three timed runs of one recipe
  local name=$1 r
  describe "$name"
  for r in 1 2 3; do timed "s8-$name-$TP_ATTN-b$B-r$r" T10 "$RECIPE" $BS; done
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
  nvidia-smi --query-gpu=index,name,power.limit,power.default_limit,temperature.gpu,clocks.max.sm --format=csv > "$LOG_DIR/gpu-limits.txt" || true
  cat "$LOG_DIR/gpu-limits.txt" ;;
anchors)
  three compile
  three fp8-head ;;
head)
  three fp8-head-chead
  three compile-chead
  three fp8-chead ;;
eager)
  three fused
  three fp8-blocks-eager ;;
trace)
  for name in ${TRACE_NAMES:-fp8-head-chead compile-chead fp8-chead fp8-blocks-eager fused}; do
    describe "$name"
    t="s8-$name-$TP_ATTN-b$B"
    if ! ls "traces/$t"/iteration_*/rank0_trace.json.gz >/dev/null 2>&1; then
      trace "$t" "$RECIPE" $BS --run_id "$t-trace"
    fi
    "$PY" -m bench.record --what-ran "$OUT/trace_$t/timing/$t-trace_rank0.json" --float8-layers "$F8" --precision-casts "$CASTS" --head-compiled "$HEAD"
    f=("traces/$t"/iteration_*/rank0_trace.json.gz)
    [[ ${#f[@]} == 1 && -s "${f[0]}" ]] || { echo "Expected one rank-0 trace" >&2; exit 1; }
    [ -f "data/breakdowns/$t.rank0_trace.json" ] || "$PY" -m analysis.breakdown "${f[0]}" --expected-steps 3 --run-id "$t"
  done ;;
loss)
  describe base
  parity "s8-base-$TP_ATTN-b$B-loss" T10 - "$RECIPE" $BS
  for name in ${LOSS_NAMES:-fp8-head-chead fp8-chead compile-chead}; do
    describe "$name"
    parity "s8-$name-$TP_ATTN-b$B-loss" T10 "s8-base-$TP_ATTN-b$B-loss" "$RECIPE" $BS
  done ;;
*) echo "unknown block: $block"; exit 1 ;;
esac
