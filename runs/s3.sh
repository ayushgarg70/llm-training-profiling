#!/usr/bin/env bash
# Two H100 SXM nodes in one InfiniBand GPU cluster, driven from the head node. Execute one block at a
# time with STOP_AT set to the cutoff epoch. HEAD_IP and WORKER_IP are needed by `setup` only; it writes
# outputs/cluster.env, which every later block reads.
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/lib.sh
# Provider differences (PATH additions, MPI_HOME), written during preparation. See scripts/setup_cluster.sh.
if [ -f outputs/site.env ]; then source outputs/site.env; fi
export TP_ATTN=flex
export LOG_DIR=${LOG_DIR:-logs/s3}
mkdir -p "$LOG_DIR"
RECORD_BASE=${RECORD_ARGS:-"--provider nebius --preemptible"}
STEPS=80
PARITY_STEPS=400
block=${1:?stage 3 block}
: "${STOP_AT:?set the cutoff epoch}"
[[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124

if [ "$block" != setup ]; then
  [ -s outputs/cluster.env ] || { echo "Run the setup block first" >&2; exit 1; }
  source outputs/cluster.env
  export NODES NCCL_SOCKET_IFNAME="=$IFACE"
  read -r -a IB <<< "$IB_DEVICES"
  [ "${#IB[@]}" -eq 8 ] || { echo "Expected eight InfiniBand cards in outputs/cluster.env" >&2; exit 1; }
fi

cards_env() {  # limit NCCL to evenly spaced cards on every node; must match bench/ib.py chosen()
  local cards=$1 step list=() i
  case "$cards" in 1|2|4|8) ;; *) return 2 ;; esac
  step=$((8 / cards))
  for ((i = 0; i < 8; i += step)); do list+=("${IB[$i]}"); done
  local IFS=,
  export NCCL_IB_HCA="=${list[*]}"
}

# point <mode> <cards> <tokens> <recipe> <kind> [repeat]
#   fsdp: one group of 16 shards, so every gather and scatter crosses InfiniBand.
#   hsdp: two replicas of 8 shards. Each node is one replica: gathers and scatters stay on NVLink and
#         one gradient all-reduce per parameter group crosses InfiniBand.
#   node: 8 shards on the head node alone, the Stage 2 configuration, as a link to Stage 2.
point() {
  local mode=$1 cards=$2 tokens=$3 recipe=$4 kind=$5 r=${6:-1}
  local shard replica nodes=2 g=16 seq=1024 exp=T4
  case "$mode" in
    fsdp) shard=16; replica=1 ;;
    hsdp) shard=8; replica=2 ;;
    node) shard=8; replica=1; nodes=1; g=8; exp=T4-control; [ "$cards" = 8 ] || return 2 ;;
    *) return 2 ;;
  esac
  case "$tokens" in 512) seq=512 ;; 1024|2048|4096|8192|16384) ;; *) return 2 ;; esac
  case "$recipe" in baseline|compile) ;; *) return 2 ;; esac
  export NGPU=8
  # PIN=1: every rank pinned to 16 cores of its GPU's socket (TP_PIN, launch/train.py). Such runs are named s3p-.
  local stage=s3
  if [ -n "${PIN:-}" ]; then stage=s3p; exp=T4-pin; export TP_PIN=16; else unset TP_PIN; fi
  local id="$stage-$mode-n${nodes}g$g-c$cards-$recipe-s$seq-t$tokens"
  local args=("llama1b_$recipe" --training.seq_len "$seq" --training.local_batch_size "$((tokens / seq))"
    --parallelism.data_parallel_shard_degree "$shard" --parallelism.data_parallel_replicate_degree "$replica"
    --parallelism.fsdp_reshard_after_forward always)
  if [ "$mode" = node ]; then
    LAUNCH=launch/run.sh; unset NCCL_IB_HCA
  else
    LAUNCH=launch/multinode.sh; cards_env "$cards"
  fi
  RECORD_ARGS="$RECORD_BASE --nodes $nodes"
  case "$kind" in
    timed)
      # A timing run has no trace to prove which cards carried it, so name them in the row.
      RECORD_ARGS="$RECORD_ARGS --notes ib_cards=$cards"
      timed "$id-r$r" "$exp" "${args[@]}" ;;
    trace)
      trace "$id" "${args[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks "$g" ;;
    loss)
      local base=s3-hsdp-n2g16-c8-baseline-s1024-t4096-loss
      if [ "$id-loss" = "$base" ]; then base=-; fi
      parity "$id-loss" "$exp" "$base" "${args[@]}" ;;
    *) return 2 ;;
  esac
}

both() {  # timing, then profile, for each token count
  local mode=$1 cards=$2; shift 2
  for n in "$@"; do
    point "$mode" "$cards" "$n" baseline timed
    point "$mode" "$cards" "$n" baseline trace
  done
}

# --- Stage 5 (prepared Dec 25): the 8B model in five layouts (T5), pipeline parallelism (T7) and sequence
# length (T6), on the same kind of cluster. Every run is pinned (TP_PIN=16) and its ID starts with s5-.

# big <layout> <cards> <kind> [repeat] [sequences per GPU]
#   The 8B model at sequence length 4,096. Every layout reads the same number of sequences per step for the
#   same sequences per GPU (16 in all with one per GPU), so step times compare directly:
#     fsdp   16 shards, each GPU reads its own sequence
#     hsdp   two replicas of 8 shards, one replica per node
#     tpK    16/K shards of K tensor-parallel GPUs. A group of K reads K sequences. Ranks are laid out group
#            by group, so with K = 8 each node is one group and the two shards talk across InfiniBand.
#     ppPmM  P pipeline stages of 16/P shards. A pipeline reads M micro-batches of one sequence (schedule 1F1B).
#            Ranks are laid out stage by stage, so with P = 2 each node is one stage.
big() {
  local layout=$1 cards=$2 kind=$3 r=${4:-1} per=${5:-1}
  local shard=16 replica=1 tp=1 batch=$per exp=T5 pp extra=()
  case "$layout" in
    fsdp) ;;
    hsdp) shard=8; replica=2 ;;
    tp8|tp4|tp2) tp=${layout#tp}; shard=$((16 / tp)); batch=$((per * tp)) ;;
    pp2m2|pp2m4|pp2m8|pp4m4|pp4m8)
      [ "$per" = 1 ] || return 2
      pp=${layout:2:1}; batch=${layout#*m}; shard=$((16 / pp)); exp=T7
      extra=(--parallelism.pipeline_parallel_degree "$pp" --parallelism.pipeline_parallel_microbatch_size 1
             --parallelism.pipeline_parallel_schedule 1F1B) ;;
    *) return 2 ;;
  esac
  local tokens=$((4096 * batch * shard * replica / 16))   # per GPU per step
  export NGPU=8 TP_PIN=16
  LAUNCH=launch/multinode.sh; cards_env "$cards"
  local id="s5-$layout-n2g16-c$cards-8b-s4096-t$tokens${BIG_TAG:-}"   # BIG_TAG, BIG_SEED: the t5d controls
  local args=(llama8b_baseline --training.seq_len 4096 --training.local_batch_size "$batch"
    --parallelism.data_parallel_shard_degree "$shard" --parallelism.data_parallel_replicate_degree "$replica"
    --parallelism.tensor_parallel_degree "$tp" --parallelism.fsdp_reshard_after_forward always
    ${extra[@]+"${extra[@]}"})
  if [ -n "${BIG_SEED:-}" ]; then args+=(--debug.seed "$BIG_SEED"); fi   # initial weights only: the data order keeps its seed
  RECORD_ARGS="$RECORD_BASE --nodes 2"
  case "$kind" in
    timed)
      RECORD_ARGS="$RECORD_ARGS --notes ib_cards=$cards"
      timed "$id-r$r" "$exp" "${args[@]}" ;;
    trace)
      trace "$id" "${args[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks 16 ;;
    loss)
      local base=s5-fsdp-n2g16-c8-8b-s4096-t4096-loss
      if [ "$id-loss" = "$base" ]; then base=-; fi
      parity "$id-loss" "$exp" "$base" "${args[@]}" ;;
    *) return 2 ;;
  esac
}

# seqlen <sequence length> <kind> [ac]
#   T6. The 1B on the head node alone (8 shards, pinned) at 16,384 tokens per GPU per step, cut into sequences
#   of the given length, so that only the sequence length changes. One sequence of 32,768 tokens is predicted
#   not to fit; "ac" is full activation checkpointing, with which it should (notes/PREDICTIONS.md).
seqlen() {
  local seq=$1 kind=$2 ac=${3:-} recipe=llama1b_baseline label=baseline tokens=16384
  case "$seq" in 1024|2048|4096|8192|16384) ;; 32768) tokens=32768 ;; *) return 2 ;; esac
  if [ -n "$ac" ]; then recipe=llama1b_full_ac; label=fullac; fi
  export NGPU=8 TP_PIN=16
  LAUNCH=launch/run.sh; unset NCCL_IB_HCA
  local id="s5-node-n1g8-c8-$label-s$seq-t$tokens"
  local args=("$recipe" --training.seq_len "$seq" --training.local_batch_size "$((tokens / seq))"
    --parallelism.data_parallel_shard_degree 8 --parallelism.data_parallel_replicate_degree 1
    --parallelism.fsdp_reshard_after_forward always)
  RECORD_ARGS="$RECORD_BASE --nodes 1 --notes ib_cards=8"
  case "$kind" in
    timed) timed "$id-r1" T6 "${args[@]}" ;;
    trace)
      trace "$id" "${args[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks 8 ;;
    *) return 2 ;;
  esac
}

case "$block" in
  setup) scripts/setup_cluster.sh head "${HEAD_IP:?}" "${WORKER_IP:?}" ;;
  # T0c. Each card count is verified in NCCL's own log before it is measured.
  ib) "$PY" -m bench.ib ;;
  # After this block the Mac syncs data/ib and freezes the calibrated forecast
  # (python -m analysis.cluster_forecast --calibrate data/ib --nvlink data/nvlink) before any training run here.
  smoke)
    export NGPU=8; cards_env 8
    launch/multinode.sh tiny --dump_folder outputs/s3-smoke --training.steps 8 --parallelism.data_parallel_shard_degree 16 ;;
  control) point node 8 4096 baseline timed; point node 8 4096 baseline trace ;;
  anchor) both fsdp 8 4096; both hsdp 8 4096 ;;
  # T4b at 16 GPUs with all eight cards. 512 uses the shorter sequence, as in Stage 2.
  fsdp) both fsdp 8 512 1024 2048 8192 16384 ;;
  hsdp) both hsdp 8 512 1024 2048 8192 16384 ;;
  # T4c. Fewer cards per node, same 16 GPUs: the crossing should move with the measured bandwidth.
  cards4) both fsdp 4 2048 4096 8192 16384 ;;
  cards2) both fsdp 2 2048 4096 8192 16384 ;;
  cards1) both fsdp 1 2048 4096 8192 16384 ;;
  hsdp1) both hsdp 1 4096 16384 ;;
  repeats)
    for r in 2 3; do
      for mode in fsdp hsdp; do
        for n in 4096 8192; do point "$mode" 8 "$n" baseline timed "$r"; done
      done
      point fsdp 1 4096 baseline timed "$r"
    done ;;
  loss) point hsdp 8 4096 baseline loss; point fsdp 8 4096 baseline loss; point fsdp 1 4096 baseline loss ;;
  # Added on Dec 24 during the session, after the one-node control came out about 25% slower than Stage 2's node
  # at another provider: the same node at the other token counts, and one GPU alone, so that the two-node rows
  # have baselines measured on the same hardware.
  node)
    for n in 512 1024 2048 8192 16384; do point node 8 "$n" baseline timed; done
    point node 8 1024 baseline trace ;;
  # The one-node steps came out uneven (512 and 4,096 tokens near 137 ms, 1,024 and 2,048 near 94), so repeat them.
  nodevar)
    for r in 2 3; do point node 8 4096 baseline timed "$r"; point node 8 512 baseline timed "$r"; done
    point node 8 1024 baseline timed 2 ;;
  # Diagnostic: the same one-node runs with every rank pinned to 16 cores on its GPU's socket (TP_PIN, see
  # launch/train.py). GPUs 0-3 sit on NUMA node 0 (CPUs 0-63), GPUs 4-7 on node 1 (CPUs 64-127).
  pin)
    export NGPU=8 TP_PIN=16; LAUNCH=launch/run.sh; unset NCCL_IB_HCA
    RECORD_ARGS="$RECORD_BASE --nodes 1 --notes pinned_16_cores_per_rank"
    for n in 4096 512 1024; do
      seq=1024; [ "$n" = 512 ] && seq=512
      timed "s3-nodepin-n1g8-c8-baseline-s$seq-t$n-r1" T4-pin llama1b_baseline --training.seq_len "$seq" \
        --training.local_batch_size "$((n / seq))" --parallelism.data_parallel_shard_degree 8 \
        --parallelism.data_parallel_replicate_degree 1 --parallelism.fsdp_reshard_after_forward always
    done ;;
  # Pinned repeats of the main points, after pinning took the one-node step from about 138 to 115 ms at 4,096
  # tokens. Most important first: a block that the cut-off stops loses the least.
  pina)
    PIN=1
    for n in 4096 1024 8192 2048 16384 512; do point fsdp 8 "$n" baseline timed; done
    for n in 4096 2048 8192 16384; do point node 8 "$n" baseline timed; done ;;
  pinb)
    PIN=1
    for n in 4096 8192 16384; do point fsdp 8 "$n" baseline trace; done
    point node 8 4096 baseline trace ;;
  pinc)
    PIN=1
    for n in 4096 8192; do point hsdp 8 "$n" baseline timed; done
    for n in 4096 8192 16384; do point fsdp 1 "$n" baseline timed; done
    point fsdp 1 8192 baseline trace
    point fsdp 4 4096 baseline timed; point fsdp 2 4096 baseline timed ;;
  gpu1)
    export NGPU=1; LAUNCH=launch/run.sh; unset NCCL_IB_HCA
    RECORD_ARGS="$RECORD_BASE --nodes 1"
    for n in 1024 4096 16384; do
      timed "s3-gpu-n1g1-c8-baseline-s1024-t$n-r1" T4-gpu llama1b_baseline \
        --training.seq_len 1024 --training.local_batch_size "$((n / 1024))"
    done ;;
  # --- Stage 5 blocks. A second cluster is other hardware until measured: its bandwidths go in their own folders.
  nvlink5) "$PY" -m bench.nvlink --folder data/nvlink_s5 ;;
  ib5) "$PY" -m bench.ib --folder data/ib_s5 --cards 8 1 ;;
  ib5b) "$PY" -m bench.ib --folder data/ib_s5 --cards 4 2 ;;
  # Six steps of each new kind of layout before anything is measured: a layout that cannot start, or does not
  # fit in memory, shows here for a minute's cost. TorchTitan logs step time and peak memory for every step.
  smoke5)
    export NGPU=8 TP_PIN=16; cards_env 8
    common=(llama8b_baseline --dump_folder outputs/s5-smoke --training.steps 6 --metrics.log_freq 1
      --training.seq_len 4096 --parallelism.fsdp_reshard_after_forward always)
    launch/multinode.sh "${common[@]}" --parallelism.data_parallel_shard_degree 16
    launch/multinode.sh "${common[@]}" --parallelism.data_parallel_shard_degree 2 \
      --parallelism.tensor_parallel_degree 8 --training.local_batch_size 8
    launch/multinode.sh "${common[@]}" --parallelism.data_parallel_shard_degree 8 \
      --parallelism.pipeline_parallel_degree 2 --parallelism.pipeline_parallel_microbatch_size 1 \
      --parallelism.pipeline_parallel_schedule 1F1B --training.local_batch_size 2 ;;
  # T5: timing, then profile, of every layout at one sequence per GPU.
  t5a) for l in fsdp hsdp tp8 tp4 tp2; do big "$l" 8 timed; big "$l" 8 trace; done ;;
  # T7: the same for the pipelines. Its control is T5's fsdp run: one micro-batch per GPU, no pipeline.
  t7a) for l in pp2m2 pp2m4 pp4m4 pp2m8 pp4m8; do big "$l" 8 timed; big "$l" 8 trace; done ;;
  # Loss of each kind of layout against 16 shards, same data order and global batch. Then the bandwidth dial on
  # the 8B (one card per node), and two sequences per GPU, which the memory model says is the most that fits.
  t5b)
    for l in fsdp hsdp tp8 pp2m2; do big "$l" 8 loss; done
    big fsdp 1 timed
    if ! big fsdp 8 timed 1 2; then
      grep -q "OutOfMemoryError" "$TIMED_FAILED_LOG" || exit 1
      cp "$TIMED_FAILED_LOG" "$LOG_DIR/s5-fsdp-two-sequences.oom.log"
      echo "OOM: two sequences per GPU did not fit with 16 shards"
    fi ;;
  t6)
    for s in 1024 4096 16384 2048 8192; do seqlen "$s" timed; seqlen "$s" trace; done
    for s in 16384 32768; do seqlen "$s" timed ac; seqlen "$s" trace ac; done ;;
  # What the pinned 1B set of Dec 24 lacked: second runs of the main points, two replicas at the other token
  # counts, and two replicas on one card, where the Dec 23 prediction at 8,192 tokens was never scored.
  pind)
    PIN=1
    for n in 4096 8192 16384 1024 2048 512; do point fsdp 8 "$n" baseline timed 2; done
    for n in 4096 8192 16384; do point node 8 "$n" baseline timed 2; done
    point hsdp 8 16384 baseline timed; point hsdp 8 1024 baseline timed
    for n in 4096 8192; do point hsdp 8 "$n" baseline timed 2; done
    for n in 4096 8192 16384; do point hsdp 1 "$n" baseline timed; done ;;
  # Pinned profiles of two replicas and of fewer cards. Cards 4 and 2 need ib5b first.
  pine)
    PIN=1
    for n in 4096 8192 16384; do point hsdp 8 "$n" baseline trace; done
    point hsdp 1 8192 baseline trace
    point fsdp 1 16384 baseline trace
    for c in 4 2; do point fsdp "$c" 16384 baseline timed; point fsdp "$c" 16384 baseline trace; done ;;
  t7b)
    big pp4m4 8 loss
    for l in pp2m2 pp2m4 pp4m4; do big "$l" 8 timed 2; done ;;
  t5c) for l in fsdp hsdp tp8 tp4 tp2; do big "$l" 8 timed 2; done ;;
  t5d)
    # Added during the session: the loss of 2 replicas and of tensor parallelism ended 1.2% from the 16-shard
    # baseline's, and their first-step losses differ from it, so each layout starts from different weights.
    # How far apart do two 16-shard runs end? Once more unchanged, then twice with other initial weights.
    BIG_TAG=-again big fsdp 8 loss
    BIG_TAG=-init1 BIG_SEED=1001 big fsdp 8 loss
    BIG_TAG=-init2 BIG_SEED=1002 big fsdp 8 loss ;;
  *) echo "Unknown Stage 3 block $block" >&2; exit 2 ;;
esac
