#!/usr/bin/env bash
# Build only the three T0b collectives, against the NCCL package used by torch.
set -euo pipefail
cd "$(dirname "$0")/.."
echo '98a5e51a3b02f570afc5ac9e391befa641766d96dde55182faef63a7acbe2164  outputs/nccl-tests-2.22.0.tar.gz' | sha256sum -c -
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
"$CUDA_HOME/bin/nvcc" --version
nccl=$(.venv/bin/python - <<'PY'
from importlib.metadata import distribution
dist = distribution("nvidia-nccl-cu13")
lib = next(p for p in dist.files if p.name == "libnccl.so.2")
print(dist.locate_file(lib).parent.parent)
PY
)
test -f "$nccl/include/nccl.h"
test -f "$nccl/lib/libnccl.so.2"
root="$PWD/outputs/nccl-tests"
mkdir -p "$root" "$PWD/outputs/nccl/lib"
ln -sfn "$nccl/include" "$PWD/outputs/nccl/include"
ln -sfn "$nccl/lib/libnccl.so.2" "$PWD/outputs/nccl/lib/libnccl.so"
ln -sfn "$nccl/lib/libnccl.so.2" "$PWD/outputs/nccl/lib/libnccl.so.2"
tar -xzf outputs/nccl-tests-2.22.0.tar.gz -C "$root" --strip-components=1
make -C "$root/src" -j8 NCCL_HOME="$PWD/outputs/nccl" BUILDDIR="$root/build" \
  NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" \
  "$root/build/all_reduce_perf" "$root/build/all_gather_perf" "$root/build/reduce_scatter_perf"
LD_LIBRARY_PATH="$PWD/outputs/nccl/lib:${LD_LIBRARY_PATH:-}" ldd "$root/build/all_reduce_perf" | grep 'libnccl.so.2'
