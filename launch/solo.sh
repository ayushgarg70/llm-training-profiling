#!/usr/bin/env bash
# Several independent one-GPU training runs at the same time on this machine. Nothing is shared between them:
# each is its own process group of one rank, so there is no collective anywhere. This is the control for
# "eight GPUs busy at once, no communication".
#   SOLO="0 1 2 3 4 5 6 7" launch/solo.sh <recipe> --dump_folder D [--run_id ID] [TorchTitan overrides]
# The process for GPU g sees only that GPU, has LOCAL_RANK=g (so TP_PIN pins it to that GPU's own CPU cores,
# as in an eight-rank run), dump folder D/g<g> and, if a run ID is given, run ID <ID>-g<g>. When all have
# finished, their timing files are moved to D/timing/, where bench/record.py and the sync expect them, and their
# profiler traces (if any) to D/profiling/traces/iteration_N/rank<i>_trace.json.gz, i counting the listed GPUs
# from 0: the layout of one run with that many ranks, which the trace tools read.
# SOLO_LOG, if set, is a printf pattern for each process's log, e.g. logs/s6/myrun-g%s.log.
# Exits non-zero if any process fails.
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=${1:?usage: SOLO="0 1 ..." launch/solo.sh <recipe> --dump_folder D [--run_id ID] [overrides]}; shift
read -r -a GPUS <<< "${SOLO:?list the GPUs, e.g. SOLO=\"0 1 2 3\"}"
[ "${#GPUS[@]}" -ge 1 ] || { echo "SOLO names no GPU" >&2; exit 2; }
seen=" "
for g in "${GPUS[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] && [[ "$seen" != *" $g "* ]] || { echo "SOLO must list distinct GPU numbers" >&2; exit 2; }
  seen+="$g "
done
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
dump=
for ((i = 1; i <= $#; i++)); do
  if [ "${!i}" = --dump_folder ]; then j=$((i + 1)); dump=${!j}; fi
done
[ -n "$dump" ] || { echo "launch/solo.sh needs --dump_folder" >&2; exit 2; }

pids=()
for g in "${GPUS[@]}"; do
  args=()
  for ((i = 1; i <= $#; i++)); do
    a=${!i}
    args+=("$a")
    if [ "$a" = --dump_folder ] || [ "$a" = --run_id ]; then
      i=$((i + 1)); v=${!i}
      if [ "$a" = --dump_folder ]; then args+=("$v/g$g"); else args+=("$v-g$g"); fi
    fi
  done
  log=/dev/stdout
  if [ -n "${SOLO_LOG:-}" ]; then log=$(printf "$SOLO_LOG" "$g"); fi
  env RANK=0 LOCAL_RANK="$g" WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29600 + g)) \
    CUDA_VISIBLE_DEVICES="$g" \
    "${RUN_VENV:-.venv}/bin/python" -m launch.train --module configs.recipes --config "$RECIPE" "${args[@]}" > "$log" 2>&1 &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
[ "$failed" = 0 ] || { echo "A solo process failed" >&2; exit 1; }
i=0
for g in "${GPUS[@]}"; do
  for f in "$dump/g$g"/profiling/traces/iteration_*/rank0_trace.json.gz; do
    [ -e "$f" ] || continue
    to="$dump/profiling/traces/$(basename "$(dirname "$f")")"
    mkdir -p "$to"
    [ ! -e "$to/rank${i}_trace.json.gz" ] || { echo "Trace rank$i already exists in $to" >&2; exit 1; }
    mv "$f" "$to/rank${i}_trace.json.gz"
  done
  i=$((i + 1))
  if [ -d "$dump/g$g/timing" ]; then
    mkdir -p "$dump/timing"
    for f in "$dump/g$g/timing"/*.json; do
      [ ! -e "$dump/timing/$(basename "$f")" ] || { echo "Timing file $(basename "$f") already exists" >&2; exit 1; }
      mv "$f" "$dump/timing/"
    done
  fi
done
