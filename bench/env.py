"""What a run ran on: library versions, GPU, driver, git commit. Stored with every run's timing file.

No hostnames, IPs or instance IDs: this ends up in the public data.
"""

from __future__ import annotations

import subprocess
from importlib import metadata


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def capture() -> dict:
    import torch

    env = {
        "torch": torch.__version__,
        "torchtitan": _version("torchtitan"),
        "torchao": _version("torchao"),
        "cuda": torch.version.cuda or "",
        "nccl": "",
        "gpu": "",
        "gpu_count": 0,
        "driver": "",
        "git_sha": _run("git", "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_run("git", "status", "--porcelain")),
    }
    if torch.cuda.is_available():
        env["nccl"] = ".".join(str(v) for v in torch.cuda.nccl.version())
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_count"] = torch.cuda.device_count()
        smi = _run("nvidia-smi", "--query-gpu=driver_version,power.limit,clocks.max.sm", "--format=csv,noheader", "-i", "0")
        if smi:
            driver, power_limit, max_clock = (part.strip() for part in smi.split(","))
            env.update(driver=driver, power_limit=power_limit, max_clock=max_clock)
    return env
