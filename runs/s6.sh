#!/usr/bin/env bash
# One H100 SXM node (8 GPUs): does communication that hides behind compute slow the compute down (T8)?
# Execute one block at a time with STOP_AT set to the cutoff epoch. Three kinds of evidence:
#   contend   a timed benchmark of the layer multiplies with and without a collective beside them (bench/contend.py)
#   solo      k independent one-GPU training runs at once (launch/solo.sh): eight GPUs busy, no communication
#   prof      profiles of twelve steps of one GPU alone, eight independent GPUs and eight FSDP shards (prof16: the
#             independent ones at 16,384 tokens)
# Every run is pinned (TP_PIN=16, see launch/train.py) and its ID starts with s6-.
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/lib.sh
# Provider differences (PATH additions), written during preparation.
if [ -f outputs/site.env ]; then source outputs/site.env; fi
export TP_ATTN=flex TP_PIN=16
export LOG_DIR=${LOG_DIR:-logs/s6}
mkdir -p "$LOG_DIR"
RECORD_BASE=${RECORD_ARGS:?set --provider in RECORD_ARGS}
STEPS=80
ACTIVE=12     # profiled steps per trace: four times the earlier sessions', so most call positions are seen both ways
block=${1:?stage 6 block}
: "${STOP_AT:?set the cutoff epoch}"
[[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124

# NCCL opens a socket even for a process group of one, and on a Kubernetes node its own choice of interface can
# be one the node cannot reach (Dec 25: "No route to host" on the pod network). Name the interface that holds
# this node's address, as the cluster run lists do through outputs/cluster.env.
if command -v getent >/dev/null && command -v ip >/dev/null; then
  node_ip=$(getent hosts "$(hostname)" | awk '{print $1; exit}')
  iface=$(ip -o -4 addr show | awk -v ip="$node_ip" '{split($4, a, "/"); if (a[1] == ip) print $2}' | head -n 1)
  [ -n "$iface" ] || { echo "Cannot find the interface of this node's address" >&2; exit 1; }
  export NCCL_SOCKET_IFNAME="=$iface"
fi

# One GPU's worth of the 1B at sequence length 1,024: <tokens per GPU> -> the arguments every run here shares.
common() {
  local tokens=$1
  case "$tokens" in 4096|16384) ;; *) return 2 ;; esac
  ARGS=(llama1b_baseline --training.seq_len 1024 --training.local_batch_size "$((tokens / 1024))")
}

# solo <k> <tokens per GPU> <kind> [repeat]     k independent one-GPU runs at once, on GPUs 0 to k-1.
# Each process is the one-GPU configuration of Stage 2's control (no sharding, no replicas). A timed run
# records one row per process: <id>-r<repeat>-g<gpu>, experiment T8-solo, one GPU, notes solo=<k>.
solo() {
  local k=$1 tokens=$2 kind=$3 r=${4:-1} g ARGS
  case "$k" in 1|2|4|8) ;; *) return 2 ;; esac
  common "$tokens"
  ARGS+=(--parallelism.data_parallel_shard_degree 1 --parallelism.data_parallel_replicate_degree 1
    --parallelism.fsdp_reshard_after_forward default)
  export SOLO; SOLO=$(seq -s ' ' 0 $((k - 1))); SOLO=${SOLO% }
  local id="s6-solo-g$k-baseline-s1024-t$tokens"
  case "$kind" in
    timed)
      local run="$id-r$r"
      if already_recorded "$run-g$((k - 1))"; then echo "SKIP $run (already in $CSV)"; return 0; fi
      # A process that finished before a failure leaves its timing file behind; the row is what counts.
      for g in $SOLO; do rm -f "$OUT/timing/$run-g${g}_rank0.json"; done
      echo "== $run: warm-up"
      SOLO_LOG="$LOG_DIR/$run-g%s.warmup.log" launch/solo.sh "${ARGS[0]}" --dump_folder "$OUT/warmup" --training.steps 25 --metrics.log_freq 50 "${ARGS[@]:1}"
      echo "== $run: timed ($STEPS steps)"
      SOLO_LOG="$LOG_DIR/$run-g%s.log" launch/solo.sh "${ARGS[0]}" --dump_folder "$OUT" --run_id "$run" --training.steps "$STEPS" --metrics.log_freq 50 "${ARGS[@]:1}"
      for g in $SOLO; do
        $PY -m bench.record --run-id "$run-g$g" --experiment T8-solo --dump-folder "$OUT" --csv "$CSV" $RECORD_BASE --nodes 1 --notes "solo=$k"
      done ;;
    trace)
      LAUNCH=launch/solo.sh SOLO_LOG="$LOG_DIR/trace_$id-g%s.log" TRACE_ACTIVE=$ACTIVE trace "$id" "${ARGS[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks "$k" --steps "$ACTIVE" --solo ;;
    *) return 2 ;;
  esac
}

# fsdp <tokens per GPU> <kind> [repeat]     eight shards on the same eight GPUs: the configuration of Stage 2.
fsdp() {
  local tokens=$1 kind=$2 r=${3:-1} ARGS
  common "$tokens"
  ARGS+=(--parallelism.data_parallel_shard_degree 8 --parallelism.data_parallel_replicate_degree 1
    --parallelism.fsdp_reshard_after_forward always)
  export NGPU=8
  unset SOLO
  local id="s6-always-g8-baseline-s1024-t$tokens"
  case "$kind" in
    timed) RECORD_ARGS="$RECORD_BASE --nodes 1 --notes pinned" LAUNCH=launch/run.sh timed "$id-r$r" T8 "${ARGS[@]}" ;;
    trace)
      LAUNCH=launch/run.sh TRACE_ACTIVE=$ACTIVE trace "$id" "${ARGS[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks 8 --steps "$ACTIVE" ;;
    *) return 2 ;;
  esac
}

# contend <model> <tokens per GPU> [repeat] [train]     the multiply benchmark on all eight GPUs
# With <train>, every train is that many operations instead of enough to outlast the burst. With <pause>, every
# GPU idles that many milliseconds before each repetition.
contend() {
  local model=$1 tokens=$2 r=${3:-1} train=${4:-} pause=${5:-}
  local stem="s6-contend-$model-t$tokens" extra=()
  if [ -n "$train" ]; then stem="$stem-short$train"; extra+=(--train "$train"); fi
  if [ -n "$pause" ]; then stem="$stem-pause$pause"; extra+=(--pause-ms "$pause"); fi
  local name="$stem-r$r"
  if [ -s "data/contend/$name.json" ]; then echo "SKIP $name (exists)"; return 0; fi
  echo "== $name"
  "${RUN_VENV:-.venv}/bin/torchrun" --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
    --local-ranks-filter 0 --role rank --tee 3 \
    -m bench.contend --model "$model" --tokens "$tokens" --name "$name" ${extra[@]+"${extra[@]}"} > "$LOG_DIR/$name.log" 2>&1 \
    || { tail -n 20 "$LOG_DIR/$name.log" >&2; return 1; }
  # The table, into the block's log.
  "$PY" -m bench.contend --summarize "data/contend/$name.json"
}

case "$block" in
  setup)
    scripts/bootstrap_gpu.sh env
    scripts/check_gpu.sh
    "$PY" -m data_prep.pilot check
    "$PY" - <<'PY'
from pathlib import Path
import torch
if not Path("data/shards/node.bin").is_file() or torch.cuda.device_count() != 8:
    raise SystemExit("Expected the node corpus and exactly 8 GPUs")
for i in range(8):
    if "H100" not in torch.cuda.get_device_name(i) or torch.cuda.get_device_capability(i) != (9, 0):
        raise SystemExit(f"Unexpected GPU {i}")
PY
    nvidia-smi topo -m > "$LOG_DIR/topology.txt"
    grep -q 'NV[0-9]' "$LOG_DIR/topology.txt" || { echo "No NVLink topology"; exit 1; }
    # What the GPUs are allowed to draw and how they are clocked, before anything runs.
    nvidia-smi --query-gpu=index,power.limit,power.default_limit,temperature.gpu,clocks.max.sm --format=csv > "$LOG_DIR/gpu-limits.txt" || true
    cat "$LOG_DIR/gpu-limits.txt" ;;
  # Everything new, once, before anything is measured: independent processes, the FSDP reference, the benchmark.
  smoke6)
    SOLO="0 1 2 3 4 5 6 7" SOLO_LOG="$LOG_DIR/smoke-tiny-g%s.log" launch/solo.sh tiny --dump_folder outputs/s6-smoke/tiny --training.steps 8
    SOLO="0 7" SOLO_LOG="$LOG_DIR/smoke-1b-g%s.log" launch/solo.sh llama1b_baseline --dump_folder outputs/s6-smoke/1b --run_id s6-smoke \
      --training.steps 6 --metrics.log_freq 1 --training.seq_len 1024 --training.local_batch_size 4 \
      --parallelism.data_parallel_shard_degree 1 --parallelism.fsdp_reshard_after_forward default
    # Each process wrote its own timing file, and the launcher gathered them.
    test -s outputs/s6-smoke/1b/timing/s6-smoke-g0_rank0.json && test -s outputs/s6-smoke/1b/timing/s6-smoke-g7_rank0.json
    NGPU=8 launch/run.sh llama1b_baseline --dump_folder outputs/s6-smoke/fsdp --training.steps 6 --metrics.log_freq 1 \
      --training.seq_len 1024 --training.local_batch_size 4 --parallelism.data_parallel_shard_degree 8 \
      --parallelism.fsdp_reshard_after_forward always
    "${RUN_VENV:-.venv}/bin/torchrun" --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
      --local-ranks-filter 0 --role rank --tee 3 \
      -m bench.contend --model 1b --tokens 1024 --reps 5 --name "smoke-$(date +%s)" --folder outputs/s6-smoke/contend ;;
  # The direct test. Two sizes of the 1B's step and the 8B's multiplies, where the traces saw 1.25 to 1.36 times.
  contend)
    contend 1b 4096; contend 1b 16384; contend 8b 4096 ;;
  # Timing, no profiler. One GPU alone, eight independent GPUs, then the eight-shard step on the same GPUs.
  solo)
    for n in 4096 16384; do solo 1 "$n" timed; solo 8 "$n" timed; fsdp "$n" timed; done ;;
  # Added during the session for prediction 6, which the default trains cannot test: they outlast the burst, so
  # no multiply runs after one. Short trains end about halfway through the burst.
  rest)
    contend 1b 4096 1 12; contend 1b 16384 1 40; contend 8b 4096 1 12 ;;
  # Added during the session: a GPU is slower for a moment after a burst, so every repetition starts after a pause.
  paused)
    contend 1b 16384 1 "" 200; contend 1b 16384 1 40 200; contend 1b 4096 1 "" 200; contend 1b 4096 1 12 200
    contend 8b 4096 1 "" 200; contend 8b 4096 1 12 200 ;;
  # Only if eight independent GPUs are slower than one alone: does it grow with their number?
  dose)
    solo 2 4096 timed; solo 4 4096 timed ;;
  # Profiles of twelve steps. One GPU alone, eight independent, eight shards: the same multiplies in all three.
  prof)
    solo 1 4096 trace; solo 8 4096 trace; fsdp 4096 trace; fsdp 16384 trace ;;
  # A block of its own: 16 sequences on one GPU without sharding fill 73 of its 80 GB before the profiler is on
  # (three earlier timing runs), and no profile of it exists. If it does not fit, only this block is lost.
  prof16)
    solo 1 16384 trace ;;
  # Second runs of everything the report will quote.
  again)
    contend 1b 4096 2; contend 1b 16384 2; contend 8b 4096 2
    solo 1 4096 timed 2; solo 8 4096 timed 2; fsdp 4096 timed 2 ;;
  *) echo "Unknown Stage 6 block $block" >&2; exit 2 ;;
esac
