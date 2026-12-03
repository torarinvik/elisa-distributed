"""What the tests share: free ports, groups of threads, and groups of processes started by the launcher."""
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
from threading import Thread

TESTS = Path(__file__).resolve().parents[1]
REPOSITORY = TESTS.parent
# The seconds a test's group waits for any one message, short so that a failure shows quickly.
TIMEOUT = 20


# Ports the tests' groups listen on: below the ports the system hands out to outgoing connections, from 32768 on
# Linux and 49152 on macOS and Windows, so that no connection takes a group's port before it listens there.
_GROUP_PORTS = range(20000, 32768)


def free_port():
    """A port no process on this machine listens on now."""
    while True:
        port = random.choice(_GROUP_PORTS)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("", port))
            except OSError:
                continue
        return port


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
    """This process's environment, with this repository, the core library this process imports, or else the one
    beside this repository, and the tests importable."""
    try:
        import elisa_latent_equilibrium
        core = Path(elisa_latent_equilibrium.__file__).resolve().parents[1]
    except ImportError:
        core = REPOSITORY.parent / "elisa-latent-equilibrium" / "src"
    paths = [str(REPOSITORY / "src"), str(core), str(TESTS)]
    inherited = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths + ([inherited] if inherited else [])))


def block_device():
    """The GPU this machine learns in blocks on, "metal", "cuda" or "rocm", or None where the core library has
    built none of them."""
    from elisa_latent_equilibrium import available_devices
    return next((device for device in available_devices() if device != "cpu"), None)


def started(processes, *command, options=()):
    """The launcher, started on `command` for a group of `processes` with the launcher's `options`, its output and
    errors read as text through pipes."""
    return subprocess.Popen([sys.executable, "-m", "elisa_le_distributed.launch", "--processes", str(processes),
                             *options, *map(str, command)], env=environment(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def launched(processes, *command, options=()):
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
