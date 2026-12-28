"""Entry point for every training run: `python -m launch.train --module configs.recipes --config <name> [overrides]`.

Same command line as `python -m torchtitan.train`; it only makes TorchTitan importable on machines
without triton first (see launch/compat.py; a no-op on the GPU nodes).
"""

import os

from launch import compat

compat.install()

# Diagnostic switch, off by default: TP_PIN=<cores per rank> gives each rank its own block of CPU cores, in GPU
# order, so that a rank's threads stay on the cores next to its GPU and never share one with another rank.
if os.environ.get("TP_PIN"):
    _n, _rank = int(os.environ["TP_PIN"]), int(os.environ.get("LOCAL_RANK", "0"))
    os.sched_setaffinity(0, range(_rank * _n, (_rank + 1) * _n))

from torchtitan.train import main  # noqa: E402

if __name__ == "__main__":
    main()
