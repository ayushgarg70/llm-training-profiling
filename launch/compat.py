"""Local-machine compatibility for TorchTitan v0.3.0. Nothing here is active on a GPU node.

Two things stop TorchTitan from running on a laptop:

1. triton (below).
2. Its Trainer assumes an accelerator: without CUDA it picks Apple's MPS backend, or `cuda` on a
   CPU-only Linux box, and fails. `_use_cpu_device()` points it at the CPU instead, with a stand-in for
   the few `torch.cuda` calls it makes (device name, memory statistics). Used only for local tests of
   the pipeline with a tiny model: timings and memory figures from it mean nothing.

TorchTitan imports `triton` at module level in one file on its default import path
(`distributed/minimal_async_ep/kernels.py`: kernels for expert parallelism, which a dense Llama never
calls). triton has no macOS build, so on a Mac nothing in `torchtitan.models` can be imported.

`install()` replaces only that one module with a placeholder, and only when the real triton is missing.
On the Linux GPU nodes triton is installed, so this does nothing there. A fake `triton` package would be
simpler but breaks PyTorch, which probes triton's internals when it finds one.
"""

import importlib.util
import sys
import types

_KERNELS = "torchtitan.distributed.minimal_async_ep.kernels"


class _CpuDeviceModule:
    """The subset of the `torch.cuda` module API that TorchTitan's Trainer calls."""

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def get_device_name(device=None) -> str:
        return "cpu"

    @staticmethod
    def get_device_properties(device=None):
        return types.SimpleNamespace(name="cpu", total_memory=1 << 40)

    @staticmethod
    def memory_stats(device=None) -> dict:
        return {"active_bytes.all.peak": 0, "reserved_bytes.all.peak": 0, "num_alloc_retries": 0, "num_ooms": 0}

    @staticmethod
    def _noop(*args, **kwargs) -> None:
        return None

    set_device = synchronize = reset_peak_memory_stats = empty_cache = _noop


def _use_cpu_device() -> bool:
    """TorchTitan decides its device once, when `torchtitan.tools.utils` is first imported, and other
    modules copy the result. So answer "cpu" to that one import, then put torch's functions back."""
    import torch
    import torch._utils as tu

    if torch.cuda.is_available() or "torchtitan.tools.utils" in sys.modules:
        return False
    real_type, real_module = tu._get_available_device_type, tu._get_device_module
    tu._get_available_device_type = lambda: "cpu"
    tu._get_device_module = lambda device_type: _CpuDeviceModule
    try:
        importlib.import_module("torchtitan.tools.utils")
    finally:
        tu._get_available_device_type, tu._get_device_module = real_type, real_module
    # After step 1 TorchTitan shortens the process-group timeouts behind a device barrier, which the
    # CPU (gloo) backend does not implement. Irrelevant for a local test: skip it.
    dist_utils = importlib.import_module("torchtitan.distributed.utils")
    dist_utils.set_pg_timeouts = lambda *args, **kwargs: None
    _plain_sum_for_fsdp()
    return True


def _plain_sum_for_fsdp() -> None:
    """With several CPU ranks, FSDP asks its reduce-scatter to scale and sum in one operation, which only
    NCCL offers. FSDP has its own switch for backends that can only sum (it scales in a separate step):
    turn it on, so the sharded layouts can be rehearsed on a laptop. Same gradients."""
    collectives = importlib.import_module("torch.distributed.fsdp._fully_shard._fsdp_collectives")
    groups = importlib.import_module("torch.distributed.fsdp._fully_shard._fsdp_param_group")
    real = collectives._get_gradient_divide_factors

    def sum_only(*args, **kwargs):
        if len(args) >= 6:
            args = (*args[:5], True, *args[6:])
        else:
            kwargs["force_sum_reduction_for_comms"] = True
        return real(*args, **kwargs)

    collectives._get_gradient_divide_factors = sum_only
    if getattr(groups, "_get_gradient_divide_factors", None) is real:
        groups._get_gradient_divide_factors = sum_only


def install() -> bool:
    """Returns True if anything was patched."""
    stubbed = _stub_triton_kernels()
    return _use_cpu_device() or stubbed


def _stub_triton_kernels() -> bool:
    if importlib.util.find_spec("triton") is not None or _KERNELS in sys.modules:
        return False
    if sys.platform.startswith("linux"):
        raise ImportError("triton is missing on Linux: install it; the placeholder is for local use only")

    def _missing(name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        def kernel(*args, **kwargs):
            raise RuntimeError(f"{name} needs triton, which is not available on this machine")

        return kernel

    module = types.ModuleType(_KERNELS)
    module.__getattr__ = _missing  # PEP 562: called for any name imported from the module
    sys.modules[_KERNELS] = module
    return True
