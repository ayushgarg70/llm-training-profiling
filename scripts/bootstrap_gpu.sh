#!/usr/bin/env bash
# Run on the GPU box, from the repo root.
#   scripts/bootstrap_gpu.sh env     # uv + the pinned Python environment with CUDA PyTorch; checks FP8 can build
#   scripts/bootstrap_gpu.sh data    # download 2 FineWeb-Edu files and tokenize them (~4 GB down, ~6 GB out); run `hf auth login` first
# The data step reproduces the shards made on the Mac; runs/s1.sh check compares them with data_prep/manifest_2files.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"   # uv installs here; non-interactive ssh shells skip .bashrc
STEP=${1:?usage: scripts/bootstrap_gpu.sh env|data|flash|fa3}

case "$STEP" in
env)
  command -v uv >/dev/null || { echo "Install uv before setup"; exit 1; }
  uv sync --frozen --python 3.11 --no-dev
  if [ -f data/environment/s1-base.txt ]; then
    uv pip freeze --python .venv/bin/python | diff -u data/environment/s1-base.txt -
  fi
  .venv/bin/python - <<'EOF'
import torch
from importlib import metadata
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda, "| torchtitan", metadata.version("torchtitan"), "| torchao", metadata.version("torchao"))
assert torch.cuda.is_available(), "PyTorch can't see the GPU: check driver vs torch CUDA version"
print("GPUs:", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| NCCL", torch.cuda.nccl.version())
assert torch.cuda.get_device_capability(0) >= (8, 9), "Float8 training needs capability 8.9 or higher"
from launch import compat
assert not compat.install(), "the local-only shims must be inactive on a GPU node"
from configs import recipes
recipes.llama1b_fp8()            # builds the Float8 model config: fails here rather than mid-run
recipes.llama1b_attn_flex_flash()
print("recipes build, including FP8 and flex_flash")
# The FP8 controls (runs/s7.sh): the size filter converts 33 of the 1B's 81 linear layers, every layer without it.
from torchtitan.components.quantization.float8 import Float8Linear
count = lambda config: len(list(config.model_spec.model.traverse(Float8Linear.Config)))
assert (count(recipes.llama1b_fp8()), count(recipes.llama1b_fp8_filter())) == (81, 33), "the FP8 recipes convert the wrong layers"
assert [count(getattr(recipes, "llama1b_fp8_" + n)()) for n in ("head", "nohead", "small")] == [1, 80, 48], "the layer splits convert the wrong layers"
recipes.llama1b_compile_casts()
# The head runs (runs/s8.sh): the head compiled or not, and FP8 with nothing compiled.
built = {n: getattr(recipes, "llama1b_" + n)() for n in ("compile_chead", "fp8_head_chead", "fp8_chead", "fp8_blocks_eager")}
assert [count(built[n]) for n in ("fp8_head_chead", "fp8_chead", "fp8_blocks_eager")] == [1, 81, 80], "the head recipes convert the wrong layers"
assert [c.compile_head for c in built.values()] == [True, True, True, False] and not built["fp8_blocks_eager"].compile.enable
print("FP8 control recipes build: 81 and 33 FP8 layers")
EOF
  ;;
fa3) # TorchTitan selects FA3 for VarlenAttention on Hopper.
  uv pip freeze --python .venv/bin/python | diff -u data/environment/s1-base.txt -
  [ -x .venv-fa3/bin/python ] || uv venv --python 3.11 .venv-fa3
  uv pip install --python .venv-fa3/bin/python -r data/environment/s1-base.txt 'ninja==1.13.0'
  uv pip install --python .venv-fa3/bin/python --only-binary :all: --no-deps \
    --index-url https://download.pytorch.org/whl/cu130 'flash-attn-3==3.0.1'
  uv pip check --python .venv-fa3/bin/python
  .venv-fa3/bin/python -c 'import torch, flash_attn_interface'
  uv pip freeze --python .venv-fa3/bin/python > data/environment/s1-fa3.txt
  ;;
flash) # Optional CuTe implementation. Preserve the baseline environment for all other backends.
  [ -s data/environment/s1-flash.txt ] || { echo "Missing pinned pilot Flash environment"; exit 1; }
  uv pip freeze --python .venv/bin/python | diff -u data/environment/s1-base.txt -
  uv venv --python 3.11 .venv-flash
  uv pip install --python .venv-flash/bin/python -r data/environment/s1-flash.txt
  uv pip check --python .venv-flash/bin/python
  uv pip freeze --python .venv-flash/bin/python | diff -u data/environment/s1-flash.txt -
  .venv-flash/bin/python -c 'import flash_attn.cute'
  ;;
data)
  df -h . | tail -1
  uv run python -m data_prep.tokenize --tokenizer meta-llama/Llama-3.1-8B --files 2 --out data/shards
  ;;
*) echo "unknown step: $STEP"; exit 1 ;;
esac
