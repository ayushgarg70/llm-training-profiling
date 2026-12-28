#!/usr/bin/env bash
# Four H100 SXM nodes (32 GPUs) in one InfiniBand GPU cluster, driven from the head node: T4 at 32 GPUs.
# Execute one block at a time with STOP_AT set to the cutoff epoch. NODE_IPS (this node first) is needed by `setup`
# only; it writes outputs/cluster.env, which every later block reads.
# Every run is pinned (TP_PIN=16, see launch/train.py) and its ID starts with s4-.
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/lib.sh
# Provider differences (PATH additions, MPI_HOME), written during preparation. See scripts/setup_cluster.sh.
if [ -f outputs/site.env ]; then source outputs/site.env; fi
export TP_ATTN=flex
export LOG_DIR=${LOG_DIR:-logs/s4}
mkdir -p "$LOG_DIR"
RECORD_BASE=${RECORD_ARGS:?set --provider in RECORD_ARGS}
STEPS=80
PARITY_STEPS=400
block=${1:?stage 4 block}
: "${STOP_AT:?set the cutoff epoch}"
[[ "$STOP_AT" =~ ^[0-9]+$ ]] && (( STOP_AT > $(date +%s) )) || exit 124

if [ "$block" != setup ]; then
  [ -s outputs/cluster.env ] || { echo "Run the setup block first" >&2; exit 1; }
  source outputs/cluster.env
  read -r -a ALL <<< "$NODES"
  [ "${#ALL[@]}" -eq 4 ] || { echo "Expected four nodes in outputs/cluster.env" >&2; exit 1; }
  export NCCL_SOCKET_IFNAME="=$IFACE"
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

# layout <mode>: sets nodes, g (GPUs), shard, replica and exports NODES for the launcher.
# Ranks are laid out node by node and replicas are consecutive blocks of ranks, so:
#   fsdp   one group of 32 shards: every gather and scatter crosses InfiniBand between four nodes
#   hsdp   four replicas of 8 shards, one per node: gathers and scatters stay on NVLink, one gradient
#          all-reduce per parameter group joins the four nodes
#   hsdp2  two replicas of 16 shards: each replica is two nodes
#   pair   16 shards on the first two nodes: the two-node configuration of Stage 3, on this cluster
#   node   8 shards on the head node alone
layout() {
  nodes=4; g=32; replica=1
  case "$1" in
    fsdp) shard=32 ;;
    hsdp) shard=8; replica=4 ;;
    hsdp2) shard=16; replica=2 ;;
    pair) shard=16; nodes=2; g=16 ;;
    node) shard=8; nodes=1; g=8 ;;
    *) return 2 ;;
  esac
  local IFS=' '
  export NODES="${ALL[*]:0:$nodes}"
}

# wide <mode> <cards> <tokens per GPU> <kind> [repeat]     the 1B at sequence length 1,024 (512 for 512 tokens)
wide() {
  local mode=$1 cards=$2 tokens=$3 kind=$4 r=${5:-1}
  local nodes g shard replica seq=1024 exp=T4
  layout "$mode"
  # The recorder takes T4-control for one node only; the two-node reference is a T4 run like Dec 24's.
  case "$mode" in node) exp=T4-control ;; esac
  case "$tokens" in 512) seq=512 ;; 1024|2048|4096|8192|16384) ;; *) return 2 ;; esac
  export NGPU=8 TP_PIN=16
  local id="s4-$mode-n${nodes}g$g-c$cards-baseline-s$seq-t$tokens"
  local args=(llama1b_baseline --training.seq_len "$seq" --training.local_batch_size "$((tokens / seq))"
    --parallelism.data_parallel_shard_degree "$shard" --parallelism.data_parallel_replicate_degree "$replica"
    --parallelism.fsdp_reshard_after_forward always)
  if [ "$mode" = node ]; then
    [ "$cards" = 8 ] || return 2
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
      # Every loss run reads 128 sequences per step in the same order: 32 GPUs at 4,096 tokens, 16 at 8,192.
      [ $((tokens * g)) = 131072 ] || return 2
      local base=s4-fsdp-n4g32-c8-baseline-s1024-t4096-loss
      if [ "$id-loss" = "$base" ]; then base=-; fi
      parity "$id-loss" "$exp" "$base" "${args[@]}" ;;
    *) return 2 ;;
  esac
}

# big <layout> <kind>     the 8B at one 4,096-token sequence per GPU, 8 cards
#   fsdp    32 shards
#   hsdp    four replicas of 8 shards, one per node
#   tp8     4 shards of 8 tensor-parallel GPUs: each node is one group, the four shards talk across InfiniBand
#   pp4m4   4 pipeline stages of 8 shards, one stage per node, 4 micro-batches of one sequence (1F1B)
big() {
  local layout=$1 kind=$2
  local shard=32 replica=1 tp=1 batch=1 exp=T5 extra=()
  case "$layout" in
    fsdp) ;;
    hsdp) shard=8; replica=4 ;;
    tp8) tp=8; shard=4; batch=8 ;;
    pp4m4)
      shard=8; batch=4; exp=T7
      extra=(--parallelism.pipeline_parallel_degree 4 --parallelism.pipeline_parallel_microbatch_size 1
             --parallelism.pipeline_parallel_schedule 1F1B) ;;
    *) return 2 ;;
  esac
  local IFS=' '
  export NODES="${ALL[*]}" NGPU=8 TP_PIN=16
  LAUNCH=launch/multinode.sh; cards_env 8
  local id="s4-$layout-n4g32-c8-8b-s4096-t4096"
  local args=(llama8b_baseline --training.seq_len 4096 --training.local_batch_size "$batch"
    --parallelism.data_parallel_shard_degree "$shard" --parallelism.data_parallel_replicate_degree "$replica"
    --parallelism.tensor_parallel_degree "$tp" --parallelism.fsdp_reshard_after_forward always
    ${extra[@]+"${extra[@]}"})
  RECORD_ARGS="$RECORD_BASE --nodes 4"
  case "$kind" in
    timed)
      RECORD_ARGS="$RECORD_ARGS --notes ib_cards=8"
      timed "$id-r1" "$exp" "${args[@]}" ;;
    trace)
      trace "$id" "${args[@]}"
      "$PY" -m analysis.node_trace "traces/$id" --ranks 32 ;;
    *) return 2 ;;
  esac
}

case "$block" in
  setup)
    read -r -a ips <<< "${NODE_IPS:?private addresses, this node first}"
    [ "${#ips[@]}" -eq 4 ] || { echo "Stage 4 needs four nodes" >&2; exit 2; }
    scripts/setup_cluster.sh head "${ips[@]}" ;;
  # T0c on this cluster. Four nodes with 8 cards and with 1, then the first two nodes alone with 8 cards:
  # the two-node ring of Stage 3 on the same machines, so a difference between 16 and 32 GPUs is not a
  # difference between clusters. Each card count is verified in NCCL's own log before it is measured.
  ib4)
    "$PY" -m bench.ib --folder data/ib_s4 --cards 8 1
    "$PY" -m bench.ib --folder data/ib_s4 --cards 8 --nodes 2 ;;
  # After this block the Mac syncs data/ib_s4 and appends the calibrated forecast to notes/PREDICTIONS.md
  # (python -m analysis.wide_forecast --calibrate data/ib_s4) before any training run here.
  smoke4)
    layout fsdp; export NGPU=8 TP_PIN=16; cards_env 8
    launch/multinode.sh tiny --dump_folder outputs/s4-smoke --training.steps 8 --parallelism.data_parallel_shard_degree 32
    launch/multinode.sh llama1b_baseline --dump_folder outputs/s4-smoke --training.steps 6 --metrics.log_freq 1 \
      --training.seq_len 1024 --training.local_batch_size 4 --parallelism.data_parallel_shard_degree 32 \
      --parallelism.fsdp_reshard_after_forward always ;;
  # The headline: 32 shards, timing then profile, where the two-node crossing was, then the small end.
  w32a)
    for n in 8192 16384 4096; do wide fsdp 8 "$n" timed; wide fsdp 8 "$n" trace; done
    for n in 2048 1024 512; do wide fsdp 8 "$n" timed; done ;;
  # Replicas: one per node, then one per pair of nodes.
  w32h)
    for n in 8192 4096 16384; do wide hsdp 8 "$n" timed; wide hsdp 8 "$n" trace; done
    for n in 8192 4096; do wide hsdp2 8 "$n" timed; done ;;
  # The same machines as two nodes and as one, so that 8, 16 and 32 GPUs compare on one cluster.
  ref)
    for n in 8192 16384 4096; do wide pair 8 "$n" timed; wide node 8 "$n" timed; done ;;
  # Added during the session (prediction written first): profiles of the 16-shard reference, so that exposed
  # communication on 32 GPUs is compared with 16 on the same machines.
  refp)
    for n in 4096 8192 16384; do wide pair 8 "$n" trace; done ;;
  # The bandwidth dial: one card per node.
  w32c)
    for n in 16384 8192; do wide fsdp 1 "$n" timed; wide fsdp 1 "$n" trace; done
    wide fsdp 1 4096 timed
    wide hsdp 1 8192 timed ;;
  loss4)
    wide fsdp 8 4096 loss; wide hsdp 8 4096 loss; wide pair 8 8192 loss ;;
  # Second runs of the points the report will quote.
  w32r)
    for n in 8192 16384 4096 2048 1024 512; do wide fsdp 8 "$n" timed 2; done
    for n in 8192 4096 16384; do wide hsdp 8 "$n" timed 2; done ;;
  # The 8B on 32 GPUs: the Dec 25 layouts with twice the GPUs.
  big4)
    for l in fsdp hsdp; do big "$l" timed; big "$l" trace; done
    big tp8 timed; big pp4m4 timed ;;
  nvlink4) "$PY" -m bench.nvlink --folder data/nvlink_s4 ;;
  *) echo "Unknown Stage 4 block $block" >&2; exit 2 ;;
esac
