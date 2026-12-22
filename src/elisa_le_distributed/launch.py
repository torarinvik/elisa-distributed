"""Start several processes of one training script on this machine, as one group.

    python -m elisa_le_distributed.launch --processes 4 train.py --epochs 10
    python -m elisa_le_distributed.launch --processes 4 -m examples.distributed_ensemble

Each process runs the script with RANK, WORLD_SIZE, LOCAL_RANK,
LOCAL_WORLD_SIZE, MASTER_ADDR and MASTER_PORT set, which
`ProcessGroup.from_environment()` reads. With `--devices`, each process
also finds the device it trains on in ELISA_DEVICE, which
`device_from_environment()` reads:

    python -m elisa_le_distributed.launch --processes 2 --devices cpu,metal train.py

Once a process fails, the others are stopped and the launcher exits with the
failed process's status. A launcher that is interrupted or terminated stops
every process first. On a cluster, Slurm or Kubernetes starts the processes
instead; the README says how.

The launcher itself is the Elisa program in `src/native/launch.elisa`. This
module becomes that program, so no Python process waits beside the group.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import NoReturn

_PROGRAM = Path(__file__).with_name("_launch")


def main(arguments: list[str] | None = None) -> NoReturn:
    """Replace this process with the launcher, given `arguments`, those of the command line by default."""
    given = sys.argv[1:] if arguments is None else list(arguments)
    if sys.platform == "win32":
        from ._windows_launch import main as windows_main
        sys.exit(windows_main(given))
    if not _PROGRAM.is_file():
        sys.exit(f"the launcher {_PROGRAM} is not built; run make in the repository of elisa_le_distributed")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(_PROGRAM, [str(_PROGRAM), "--with", sys.executable, *given])


if __name__ == "__main__":
    main()
