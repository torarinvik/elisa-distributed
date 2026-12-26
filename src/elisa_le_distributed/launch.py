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
every process first. With `--retries R` it starts all processes again, up to R
times, after a signal from outside ended one of them. On a cluster, Slurm or Kubernetes starts the processes
instead; the README says how.

The launcher itself is the Elisa program in `src/native/launch.elisa`. Run
with `-m`, this module becomes that program, so no Python process waits beside
the group. On Windows, where a process cannot become another program, it waits
for it, as `main` does for a program that calls it.
"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import FrameType

_PROGRAM = Path(__file__).with_name("_launch.exe" if sys.platform == "win32" else "_launch")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the launcher with `arguments`, those of the command line by default, and return its exit status.

    Called on the main thread, it passes on to the launcher a request to stop that this process gets meanwhile.
    """
    command = _command(arguments)
    if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
        return subprocess.call(command)
    asked: list[int] = []
    started: list[subprocess.Popen[bytes]] = []

    def asked_to_stop(number: int, _frame: FrameType | None) -> None:
        asked.append(number)
        if started:
            started[0].send_signal(number)

    interrupted, terminated = signal.signal(signal.SIGINT, asked_to_stop), signal.signal(signal.SIGTERM, asked_to_stop)
    try:
        launcher = subprocess.Popen(command)
        started.append(launcher)
        if asked:
            launcher.send_signal(asked[0])
        return launcher.wait()
    finally:
        # None stands for a handler that no Python program set.
        signal.signal(signal.SIGINT, interrupted or signal.SIG_DFL)
        signal.signal(signal.SIGTERM, terminated or signal.SIG_DFL)


def _command(arguments: Sequence[str] | None) -> list[str]:
    """The launcher's program and all that it gets."""
    if not _PROGRAM.is_file():
        sys.exit(f"the launcher {_PROGRAM} is not built; run make in the repository of elisa_le_distributed")
    return [str(_PROGRAM), "--with", sys.executable, *(sys.argv[1:] if arguments is None else arguments)]


def _become_launcher() -> NoReturn:
    """Replace this process with the launcher, given the arguments of the command line."""
    if sys.platform == "win32":
        # Ctrl-C reaches the launcher too, whose status tells how it went.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        sys.exit(main())
    command = _command(None)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(_PROGRAM, command)


if __name__ == "__main__":
    _become_launcher()
