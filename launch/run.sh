#!/usr/bin/env bash
# One training run on this machine (single node).
#   NGPU=8 launch/run.sh <recipe> [--run_id ID] [TorchTitan overrides, e.g. --training.steps 100]
# <recipe> is a function in configs/recipes.py. Multi-node runs use launch/multinode.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=${1:?usage: launch/run.sh <recipe> [overrides]}; shift
NGPU=${NGPU:-1}
# Same allocator setting as TorchTitan's own run_train.sh, so memory numbers are comparable with theirs.
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
if [ "$(uname)" = Darwin ]; then
  # Local smoke runs only (tiny model on CPU). torchrun's rendezvous hangs on this Mac's hostname lookup.
  exec env RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29517 \
    .venv/bin/python -m launch.train --module configs.recipes --config "$RECIPE" "$@"
fi
exec "${RUN_VENV:-.venv}/bin/torchrun" --nproc_per_node="$NGPU" --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
  --local-ranks-filter "${LOG_RANK:-0}" --role rank --tee 3 \
  -m launch.train --module configs.recipes --config "$RECIPE" "$@"
