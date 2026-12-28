#!/usr/bin/env bash
# Is this box in a state where a timing means something? Run before every session; paste the output into notes/LOG.md.
set -euo pipefail
echo "== GPUs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,persistence_mode --format=csv
echo "== driver / CUDA"
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
nvidia-smi | sed -n 3p
echo "== other processes on the GPUs (must be empty)"
apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [ -n "$apps" ]; then
  printf '%s\n' "$apps" >&2
  echo "GPU already in use, stopping" >&2
  exit 1
fi
echo "== CPU / RAM / disk"
echo "$(nproc) vCPUs, $(free -g | awk '/Mem:/{print $2}') GiB RAM"
df -h . | tail -1
echo "== InfiniBand (multi-node sessions; empty on a 1-GPU VM)"
command -v ibstat >/dev/null && ibstat 2>/dev/null | grep -E "^CA|State|Rate" | paste - - - | head -8 || echo "no ibstat"
echo "== topology"
nvidia-smi topo -m 2>/dev/null | head -12 || true
