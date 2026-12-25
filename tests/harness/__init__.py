"""What the tests share: free ports, groups of threads, and groups of processes started by the launcher."""
from __future__ import annotations

import os
from ctypes import c_uint8, c_uint64, create_string_buffer
from pathlib import Path
import random
import socket
import subprocess
import sys
from threading import Thread
from typing import TYPE_CHECKING, Any

from elisa_le_distributed import GroupError
from elisa_le_distributed._transport_library import transport

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_le_distributed import ProcessGroup

TESTS = Path(__file__).resolve().parents[1]
REPOSITORY = TESTS.parent
# The seconds a test's group waits for any one message, short so that a failure shows quickly.
TIMEOUT = 20


def free_port() -> int:
    """A port no process on this machine listens on now, below those the system hands out to outgoing connections."""
    while True:
        port = random.randrange(20000, 32768)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("", port))
            except OSError:
                continue
        return port


def call_with_connections(group: ProcessGroup, name: str, *arguments: object) -> None:
    """Call a function of the transport that takes the group's own connections."""
    message = create_string_buffer(1024)
    if not group._lent(lambda rank, sockets, size, _: getattr(transport(), name)(rank, sockets, size, *arguments, message,
                                                                                  len(message))):
        raise GroupError(group._described(message))


def gathered_by_lengths(group: ProcessGroup, data: bytes, counts: Sequence[int]) -> bytes:
    """What a gather leaves where this process believes that rank `r` sends `counts[r]` bytes."""
    room = (c_uint8 * (sum(counts) if group.is_root else 0))()
    call_with_connections(group, "elisa_group_gather", group._timeout, data, len(data), room, len(room),
                          (c_uint64 * group.size)(*counts), group.size)
    return bytes(room)


def in_threads(size: int, work: Callable[[int], object]) -> list[Any]:
    """Run `work(rank)` for every rank of a group of `size` on threads of its own, and return what each returned
    or raised, rank by rank."""
    outcomes: list[object] = [None] * size

    def run(rank: int) -> None:
        try:
            outcomes[rank] = work(rank)
        except Exception as error:  # noqa: BLE001  (the test inspects whatever was raised)
            outcomes[rank] = error

    threads = [Thread(target=run, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT * 3)
    return outcomes


def environment() -> dict[str, str]:
    """This process's environment, with this repository, the core library this process imports, or else the one
    beside this repository, and the tests importable."""
    try:
        import elisa_learn
        core = Path(elisa_learn.__file__).resolve().parents[1]
    except ImportError:
        core = REPOSITORY.parent / "elisa-learn" / "src"
    paths = [str(REPOSITORY / "src"), str(core), str(TESTS)]
    inherited = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths + ([inherited] if inherited else [])))


def block_device() -> str | None:
    """The GPU this machine learns in blocks on, "metal", "cuda" or "rocm", or None where the core library has
    built none of them."""
    from elisa_learn import available_devices
    return next((device for device in available_devices() if device != "cpu"), None)


def started(processes: int, *command: object, options: Sequence[str] = ()) -> subprocess.Popen[str]:
    """The launcher, started on `command` for a group of `processes` with the launcher's `options`, its output and
    errors read as text through pipes."""
    return subprocess.Popen([sys.executable, "-m", "elisa_le_distributed.launch", "--processes", str(processes),
                             *options, *map(str, command)], env=environment(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def launched(processes: int, *command: object, options: Sequence[str] = ()) -> subprocess.CompletedProcess[str]:
    """Run `command` as a group of `processes` through the launcher, with the launcher's `options`, and return the
    finished process. A group that outlasts the test's patience is terminated, and the launcher stops its
    processes before it exits."""
    with started(processes, *command, options=options) as launcher:
        try:
            output, errors = launcher.communicate(timeout=TIMEOUT * 6)
        except subprocess.TimeoutExpired:
            launcher.terminate()
            launcher.communicate()
            raise
    return subprocess.CompletedProcess(launcher.args, launcher.returncode, output, errors)
