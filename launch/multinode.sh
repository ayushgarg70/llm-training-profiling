#!/usr/bin/env bash
# One training run across the nodes of a GPU cluster, started on the head node.
#   NODES="$HEAD_IP $WORKER_IP" NGPU=8 launch/multinode.sh <recipe> --dump_folder DIR [TorchTitan overrides]
# NODES lists private addresses, this node first. NGPU is the number of ranks on each node. Every node
# needs the same repo path, the same environment and the same data, and this node needs key-based SSH
# to the others (scripts/setup_cluster.sh checks all of that).
#
# Ranks are fixed: node i runs ranks i*NGPU .. (i+1)*NGPU-1. With two replicas of eight shards each
# node is therefore one replica, and its gathers and scatters stay on NVLink.
#
# When the run ends, the other nodes' timing files and traces are copied into this node's dump folder,
# so bench/record.py and the trace check see every rank in one place.
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=${1:?usage: launch/multinode.sh <recipe> --dump_folder DIR [overrides]}; shift
read -r -a nodes <<< "${NODES:?set NODES to the private addresses, this node first}"
NGPU=${NGPU:-8}
repo=$(pwd)
dump=
for ((i = 1; i <= $#; i++)); do
  if [ "${!i}" = --dump_folder ]; then j=$((i + 1)); dump=${!j:-}; fi
done
[[ "$dump" =~ ^[a-zA-Z0-9_./-]+$ && "$dump" != /* && "$dump" != *..* ]] || { echo "Pass a relative --dump_folder" >&2; exit 2; }
for n in "${nodes[@]}"; do [[ "$n" =~ ^[0-9.]+$ ]] || { echo "NODES must be IPv4 addresses" >&2; exit 2; }; done
# A fresh port per run: the previous run's store may still hold the old one for a few seconds.
port=${MASTER_PORT:-$((29500 + $(date +%s) % 400))}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
# The settings a rank reads from its environment. SSH does not forward them, so pass them by name.
envs=()
for v in PYTORCH_ALLOC_CONF TP_ATTN TP_PIN NCCL_IB_HCA NCCL_SOCKET_IFNAME NCCL_DEBUG NCCL_DEBUG_SUBSYS; do
  [ -z "${!v:-}" ] || envs+=("$v=${!v}")
done
logs=${LOG_DIR:-logs}
mkdir -p "$logs"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)

launcher() {  # the torchrun command for node $1, as words
  local i=$1
  printf '%s\0' "${RUN_VENV:-.venv}/bin/torchrun" --nnodes="${#nodes[@]}" --nproc_per_node="$NGPU" \
    --rdzv_backend static --node_rank="$i" --master_addr="${nodes[0]}" --master_port="$port" \
    --local_addr="${nodes[$i]}" --max_restarts 0 --local-ranks-filter "${LOG_RANK:-0}" --role rank --tee 3 \
    -m launch.train --module configs.recipes --config "$RECIPE" "${@:2}"
}

pids=()
stop_all() {
  # Close only this run's SSH sessions. Check workers before retrying.
  for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2>/dev/null || true; done
}

for i in "${!nodes[@]}"; do
  [ "$i" != 0 ] || continue
  words=()
  while IFS= read -r -d '' w; do words+=("$w"); done < <(launcher "$i" "$@")
  remote="cd $(printf '%q' "$repo") && exec env $(printf '%q ' "${envs[@]}" "${words[@]}")"
  "${SSH[@]}" "${nodes[$i]}" "$remote" > "$logs/node$i.last.log" 2>&1 &
  pids+=($!)
done
words=()
while IFS= read -r -d '' w; do words+=("$w"); done < <(launcher 0 "$@")
rc=0
env "${envs[@]}" "${words[@]}" || rc=$?
for p in ${pids[@]+"${pids[@]}"}; do
  # A node that outlives a failed head would hold its GPUs for the next run.
  if [ "$rc" -ne 0 ]; then stop_all; fi
  wait "$p" || rc=$?
done
if [ "$rc" -ne 0 ]; then
  stop_all
  for i in "${!nodes[@]}"; do [ "$i" = 0 ] || { echo "--- node $i"; tail -n 20 "$logs/node$i.last.log"; } >&2; done
  exit "$rc"
fi
for i in "${!nodes[@]}"; do
  [ "$i" != 0 ] || continue
  for part in timing profiling; do
    if "${SSH[@]}" "${nodes[$i]}" "test -d $(printf '%q' "$repo/$dump/$part")"; then
      mkdir -p "$dump/$part"
      rsync -rt -e "${SSH[*]}" "${nodes[$i]}:$repo/$dump/$part/" "$dump/$part/"
    fi
  done
done
