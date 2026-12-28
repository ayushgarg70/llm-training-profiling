#!/usr/bin/env bash
# Stage 1 run list: the 1B model on ONE H100 (experiments T1, T2). Run on the GPU box from the repo root, block by block:
#   runs/s1.sh setup | check | t0a | smoke | mem | diagnostic | attn | backend | t1 | controls | ladder | batch | loss | trace
# Order matters: `mem` fixes the micro-batch (B), `attn` fixes the attention backend (TP_ATTN); pass both to later blocks:
#   B=4 TP_ATTN=flex runs/s1.sh t1
# Timing blocks never profile. Finished CSV rows skip. T0a requires a fresh CALIBRATION_ID to repeat.
# Predictions for all of this are in notes/PREDICTIONS.md (written 2026-12-20).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
source runs/lib.sh
export TP_ATTN=${TP_ATTN:-flex}
B=${B:-4}                      # micro-batch at sequence length 4,096; predicted largest that fits
RECORD_ARGS=${RECORD_ARGS:---provider nebius}
BS="--training.local_batch_size $B"
[ "${NGPU:-1}" = 1 ] || { echo "Stage 1 requires NGPU=1" >&2; exit 1; }

case "${1:?block}" in
setup)
  scripts/bootstrap_gpu.sh env ;;
flash|fa3)
  scripts/bootstrap_gpu.sh "$1" ;;
check)       # GPU, driver, clocks, nothing else running; the pinned versions import; data is in place and matches
  scripts/check_gpu.sh
  $PY -m data_prep.pilot check ;;
t0a)
  $PY -m bench.ceilings --output "data/ceilings/${CALIBRATION_ID:-s1-t0a}.json" ;;
smoke)       # does the pipeline run on a GPU at all? tiny model, then 30 steps of the 1B at batch 1
  STEPS=30 RECORD_ARGS="$RECORD_ARGS --discard 5 --min-steps 20" timed s1-smoke-tiny smoke tiny
  STEPS=30 RECORD_ARGS="$RECORD_ARGS --discard 5 --min-steps 20" timed s1-smoke-1b smoke llama1b_baseline --training.local_batch_size 1 ;;
diagnostic)
  PYTORCH_ALLOC_CONF=expandable_segments:True .venv/bin/torchrun --standalone --nproc_per_node=1 \
    -m bench.memory_probe --batch "$B" ;;
mem)         # peak memory vs micro-batch (prediction: 32.5 / 45.6 / 71.8 GiB at 1 / 2 / 4; 5 does not fit)
  for b in 1 2 4 5 6; do
    if ! STEPS=40 RECORD_ARGS="$RECORD_ARGS --min-steps 20" timed "t1-mem-b$b" T1-mem llama1b_baseline --training.local_batch_size "$b"; then
      if [ "$b" -gt 1 ] && [ -n "$TIMED_FAILED_LOG" ] && grep -qi 'CUDA out of memory' "$TIMED_FAILED_LOG"; then
        echo "CUDA out of memory at batch $b, skipping larger batches. See $TIMED_FAILED_LOG"
        break
      fi
      echo "t1-mem-b$b failed. Check ${TIMED_FAILED_LOG:-the recorder output}." >&2
      exit 1
    fi
  done ;;
attn|backend)  # Individual backends can run independently of missing optional packages.
  backends=(flex sdpa varlen flex_flash)
  if [ "$1" = backend ]; then backends=("$TP_ATTN"); fi
  for backend in "${backends[@]}"; do
    export TP_ATTN="$backend" RUN_VENV=.venv
    case "$backend" in
      flex|sdpa) ;;
      varlen)
        export RUN_VENV=.venv-fa3
        [ -x "$RUN_VENV/bin/torchrun" ] || { echo "Run scripts/bootstrap_gpu.sh fa3 first"; exit 1; } ;;
      flex_flash)
        export RUN_VENV=.venv-flash
        [ -x "$RUN_VENV/bin/torchrun" ] || { echo "Run scripts/bootstrap_gpu.sh flash first"; exit 1; } ;;
      *) exit 2 ;;
    esac
    for r in 1 2; do
      timed "t2-attn-$backend-b$B-r$r" T2-attn llama1b_baseline $BS
    done
  done ;;
t1)          # the baseline, 3 repeats
  for r in 1 2 3; do timed "t1-base-$TP_ATTN-b$B-r$r" T1 llama1b_baseline $BS; done ;;
controls)    # Match T3/T4 at equal local tokens, sequence length and recipe.
  step=${CONTROL_STEP:-baseline}
  case "$step" in baseline|fused|cuda_graphs|compile|fp8) ;; *) echo "Invalid control recipe" >&2; exit 1 ;; esac
  for tokens in ${CONTROL_TOKENS:-512 1024 2048 4096 8192 16384}; do
    case "$tokens" in
      512) seq=512 ;;
      1024|2048|4096|8192|16384|32768) seq=1024 ;;
      *) echo "Invalid control token count: $tokens" >&2; exit 1 ;;
    esac
    for r in 1 2 3; do
      timed "s1-control-$step-$TP_ATTN-s$seq-t$tokens-r$r" T1-control "llama1b_$step" \
        --training.seq_len "$seq" --training.local_batch_size "$((tokens / seq))"
    done
  done ;;
ladder)      # one change at a time on top of the baseline, 3 repeats each
  for step in fused cuda_graphs compile fp8; do
    for r in 1 2 3; do timed "t2-$step-$TP_ATTN-b$B-r$r" T2 "llama1b_$step" $BS; done
  done ;;
batch)       # micro-batch sweep on the last BF16 ladder step (does MFU depend on tokens per step?)
  for b in 1 2 3; do timed "t2-compile-$TP_ATTN-b$b-r1" T2-batch llama1b_compile --training.local_batch_size "$b"; done ;;
loss)        # 400 steps each, same seed / data order / batch: final loss must be within 1% of the baseline's
  parity "t1-base-$TP_ATTN-b$B-loss" T1 - llama1b_baseline $BS
  for step in fused cuda_graphs compile fp8; do
    parity "t2-$step-$TP_ATTN-b$B-loss" T2 "t1-base-$TP_ATTN-b$B-loss" "llama1b_$step" $BS
  done ;;
trace)       # profiler traces (3 steady steps each), then the step breakdowns
  for step in ${TRACE_STEPS:-baseline fused cuda_graphs compile fp8}; do
    case "$step" in baseline|fused|cuda_graphs|compile|fp8) ;; *) echo "Invalid trace recipe" >&2; exit 1 ;; esac
    trace "s1-$step-$TP_ATTN-b$B" "llama1b_$step" $BS
    f=("traces/s1-$step-$TP_ATTN-b$B"/iteration_*/rank0_trace.json.gz)
    [[ ${#f[@]} == 1 && -s "${f[0]}" ]] || { echo "Expected one rank-0 trace" >&2; exit 1; }
    [ -f "data/breakdowns/s1-$step-$TP_ATTN-b$B.rank0_trace.json" ] || $PY -m analysis.breakdown "${f[0]}" --expected-steps 3 --run-id "s1-$step-$TP_ATTN-b$B"
  done ;;
*) echo "unknown block: $1"; exit 1 ;;
esac
