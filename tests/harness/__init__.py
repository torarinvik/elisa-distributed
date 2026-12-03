"""What the tests share: free ports, groups of threads, and groups of processes started by the launcher."""
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread

TESTS = Path(__file__).resolve().parents[1]
REPOSITORY = TESTS.parent
# The seconds a test's group waits for any one message, short so that a failure shows quickly.
TIMEOUT = 20


def free_port():
    """A port no process on this machine listens on now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def in_threads(size, work):
    """Run `work(rank)` for every rank of a group of `size` on threads of its own, and return what each returned
    or raised, rank by rank."""
    outcomes = [None] * size

    def run(rank):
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


def environment():
    """This process's environment, with this repository, the core library beside it and the tests importable."""
    paths = [str(REPOSITORY / "src"), str(REPOSITORY.parent / "elisa-latent-equilibrium" / "src"), str(TESTS)]
    inherited = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths + ([inherited] if inherited else [])))


def launched(processes, *command):
    """Run `command` as a group of `processes` through the launcher, and return the finished process."""
    return subprocess.run([sys.executable, "-m", "elisa_le_distributed.launch", "--processes", str(processes),
                           *map(str, command)], env=environment(), capture_output=True, text=True,
                          timeout=TIMEOUT * 6)
