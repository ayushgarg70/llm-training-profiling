#!/usr/bin/env bash
# One H100 SXM node. Execute one block at a time with STOP_AT set to the cutoff epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/lib.sh
export TP_ATTN=flex
export LOG_DIR=${LOG_DIR:-logs/s2}
mkdir -p "$LOG_DIR"
# The watcher overrides this on an on-demand node so the rows are not labelled preemptible.
RECORD_ARGS=${RECORD_ARGS:-"--provider nebius --preemptible"}
STEPS=80
PARITY_STEPS=400
block=${1:?stage 2 block}
: "${STOP_AT:?set the cutoff epoch}"
[[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124

point() {
  local mode=$1 g=$2 tokens=$3 recipe=$4 kind=$5 r=${6:-1}
  local shard=$g replica=1 policy=always seq=1024
  case "$mode" in
    replicate) shard=1; replica=$g; policy=default ;;
    always|never) policy=$mode ;;
    *) return 2 ;;
  esac
  case "$g" in 1|2|4|8) ;; *) return 2 ;; esac
  case "$tokens" in 512) seq=512 ;; 1024|2048|4096|8192|12288|16384) ;; *) return 2 ;; esac
  case "$recipe" in baseline|compile) ;; *) return 2 ;; esac
  export NGPU=$g
  local id="s2-$mode-g$g-$recipe-s$seq-t$tokens"
  local args=("llama1b_$recipe" --training.seq_len "$seq" --training.local_batch_size "$((tokens / seq))"
    --parallelism.data_parallel_shard_degree "$shard" --parallelism.data_parallel_replicate_degree "$replica"
    --parallelism.fsdp_reshard_after_forward "$policy")
  case "$kind" in
    timed) timed "$id-r$r" T3 "${args[@]}" ;;
    trace)
      trace "$id" "${args[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks "$g" ;;
    loss)
      local base=s2-replicate-g8-baseline-s1024-t4096-loss
      if [ "$id-loss" = "$base" ]; then base=-; fi
      parity "$id-loss" T3 "$base" "${args[@]}" ;;
    *) return 2 ;;
  esac
}

sweep() {
  for n in "$@"; do
    point always 8 "$n" baseline timed
    point always 8 "$n" baseline trace
  done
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
    raise SystemExit("Expected the Stage 2 corpus and exactly 8 GPUs")
for i in range(8):
    if "H100" not in torch.cuda.get_device_name(i) or torch.cuda.get_device_capability(i) != (9, 0):
        raise SystemExit(f"Unexpected GPU {i}")
PY
    nvidia-smi topo -m > "$LOG_DIR/topology.txt"
    grep -q 'NV[0-9]' "$LOG_DIR/topology.txt" || { echo "No NVLink topology"; exit 1; }
    scripts/setup_nccl.sh ;;
  nvlink) "$PY" -m bench.nvlink ;;
  smoke) NGPU=8 launch/run.sh tiny --dump_folder outputs/s2-smoke --training.steps 8 --parallelism.data_parallel_shard_degree 8 ;;
  anchor) point always 8 4096 baseline timed; point always 8 4096 baseline trace ;;
  control) # Same-node diagnostic for apparent above-linear scaling. Keep the original denominator.
    point replicate 1 4096 baseline timed
    point replicate 1 4096 baseline trace ;;
  coarse) sweep 512 2048 8192 16384 ;;
  refine) sweep 1024 ;;
  midpoint) # Adaptive point inside the first 8,192 to 16,384 bracket.
    sweep 12288
    point replicate 1 12288 baseline timed ;;
  scaling)
    for g in 2 4; do point always "$g" 4096 baseline timed; done
    for mode in replicate never; do point "$mode" 8 4096 baseline timed; done ;;
  compare)
    for mode in replicate never; do point "$mode" 8 4096 baseline trace; done
    point replicate 1 4096 compile timed
    point always 8 4096 compile timed
    point always 8 4096 compile trace ;;
  repeats)
    for r in 2 3; do
      for mode in always never replicate; do point "$mode" 8 4096 baseline timed "$r"; done
      for g in 2 4; do point always "$g" 4096 baseline timed "$r"; done
      point replicate 1 4096 compile timed "$r"
      point always 8 4096 compile timed "$r"
    done ;;
  loss)
    for mode in replicate always never; do point "$mode" 8 4096 baseline loss; done
    point always 8 4096 compile loss ;;
  *) echo "Unknown Stage 2 block $block" >&2; exit 2 ;;
esac
