#!/usr/bin/env bash
# Prepare the nodes of a GPU cluster for runs that span them. Run on the head node, from the repo root:
#   scripts/setup_cluster.sh head <head private IP> <other private IP>...
# It runs `scripts/setup_cluster.sh node` on every node (the same checks as a single node: environment,
# eight H100s, NVLink, data), then checks that the nodes match, builds the NCCL tests with MPI and
# writes outputs/cluster.env, which the run list and bench/ib.py read.
# Every node must already hold this repo at the same path, and the head must reach the others by SSH.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"   # uv installs here; non-interactive ssh shells skip .bashrc
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR" outputs
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
# outputs/site.env (optional, the same file on every node) holds what differs between providers: PATH
# additions and MPI_HOME, where Open MPI's headers and libraries are. The default is Ubuntu's package.
if [ -f outputs/site.env ]; then source outputs/site.env; fi
MPI_HOME=${MPI_HOME:-/usr/lib/x86_64-linux-gnu/openmpi}
export MPI_HOME

ib_devices() {  # active InfiniBand cards on this node, one name per line
  for d in /sys/class/infiniband/*; do
    [ -e "$d/ports/1/link_layer" ] || continue
    if [ "$(cat "$d/ports/1/link_layer")" = InfiniBand ] && grep -q ACTIVE "$d/ports/1/state"; then
      echo "$(basename "$d") $(cat "$d/ports/1/rate")"
    fi
  done | sort -V
}

case "${1:?usage: scripts/setup_cluster.sh head <ip> <ip>... | node}" in
node)
  scripts/bootstrap_gpu.sh env
  scripts/check_gpu.sh
  .venv/bin/python -m data_prep.pilot check
  .venv/bin/python - <<'PY'
from pathlib import Path
import torch
if not Path("data/shards/node.bin").is_file() or torch.cuda.device_count() != 8:
    raise SystemExit("Expected the node corpus and exactly 8 GPUs")
for i in range(8):
    if "H100" not in torch.cuda.get_device_name(i) or torch.cuda.get_device_capability(i) != (9, 0):
        raise SystemExit(f"Unexpected GPU {i}")
PY
  nvidia-smi topo -m > "$LOG_DIR/topology-$(hostname).txt"
  grep -q 'NV[0-9]' "$LOG_DIR/topology-$(hostname).txt" || { echo "No NVLink topology"; exit 1; }
  ib_devices > outputs/ib_devices.txt
  [ "$(wc -l < outputs/ib_devices.txt)" -eq 8 ] || { echo "Expected 8 active InfiniBand cards:"; cat outputs/ib_devices.txt; exit 1; }
  # mpirun only starts the benchmark's processes. NCCL itself comes from the pinned environment.
  if ! command -v mpirun >/dev/null || [ ! -e "$MPI_HOME/include/mpi.h" ]; then
    echo "Install Open MPI and the development headers before setup"; exit 1
  fi
  mpirun --version > "$LOG_DIR/mpi-version-$(hostname).txt"
  sed -n 1p "$LOG_DIR/mpi-version-$(hostname).txt"
  uv pip freeze --python .venv/bin/python > outputs/freeze.txt
  ;;
head)
  shift
  [ $# -ge 2 ] || { echo "Give this node's private address, then the others" >&2; exit 2; }
  for n in "$@"; do [[ "$n" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Not an IPv4 address: $n" >&2; exit 2; }; done
  head=$1; shift
  iface=$(ip -o -4 addr show | awk -v ip="$head" '{split($4, a, "/"); if (a[1] == ip) print $2}')
  [ -n "$iface" ] || { echo "$head is not an address of this node" >&2; exit 1; }
  repo=$(pwd)
  pids=()
  for n in "$@"; do
    "${SSH[@]}" "$n" "cd $(printf '%q' "$repo") && LOG_DIR=$(printf '%q' "$LOG_DIR") scripts/setup_cluster.sh node" > "$LOG_DIR/setup-$n.log" 2>&1 &
    pids+=($!)
  done
  scripts/setup_cluster.sh node
  for p in "${pids[@]}"; do wait "$p" || { echo "Setup failed on another node:"; tail -n 20 "$LOG_DIR"/setup-*.log; exit 1; }; done
  for n in "$@"; do
    # Same packages, same cards, same interface name: the launcher sends one set of settings to all.
    "${SSH[@]}" "$n" "cat $(printf '%q' "$repo")/outputs/freeze.txt" | diff - outputs/freeze.txt
    "${SSH[@]}" "$n" "cut -d' ' -f1 $(printf '%q' "$repo")/outputs/ib_devices.txt" | diff - <(cut -d' ' -f1 outputs/ib_devices.txt)
    "${SSH[@]}" "$n" "ip -o -4 addr show dev $(printf '%q' "$iface")" | grep -q "inet $n/" || { echo "$n is not on $iface"; exit 1; }
    "${SSH[@]}" "$n" "sha256sum $(printf '%q' "$repo")/data/shards/node.bin" | cut -d' ' -f1 | diff - <(sha256sum data/shards/node.bin | cut -d' ' -f1)
  done
  scripts/setup_nccl.sh
  root="$PWD/outputs/nccl-tests"
  make -C "$root/src" -j8 MPI=1 MPI_HOME="$MPI_HOME" NCCL_HOME="$PWD/outputs/nccl" BUILDDIR="$root/build-mpi" \
    NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" \
    "$root/build-mpi/all_reduce_perf" "$root/build-mpi/all_gather_perf" "$root/build-mpi/reduce_scatter_perf"
  for n in "$@"; do
    # The same binaries and the same NCCL library path on every node.
    "${SSH[@]}" "$n" "mkdir -p $(printf '%q' "$root/build-mpi") $(printf '%q' "$repo/outputs/nccl")"
    rsync -rt -e "${SSH[*]}" "$root/build-mpi/" "$n:$root/build-mpi/"
    rsync -rlt -e "${SSH[*]}" outputs/nccl/ "$n:$repo/outputs/nccl/"
    "${SSH[@]}" "$n" "LD_LIBRARY_PATH=$(printf '%q' "$repo/outputs/nccl/lib") ldd $(printf '%q' "$root/build-mpi/all_reduce_perf")" | grep 'libnccl.so.2'
  done
  {
    echo "NODES=\"$head $*\""
    echo "IFACE=\"$iface\""
    echo "IB_DEVICES=\"$(cut -d' ' -f1 outputs/ib_devices.txt | tr '\n' ' ' | sed 's/ $//')\""
  } > outputs/cluster.env
  cat outputs/cluster.env
  echo "InfiniBand cards and rates on this node:"; cat outputs/ib_devices.txt
  ;;
*) echo "unknown step: $1" >&2; exit 2 ;;
esac
