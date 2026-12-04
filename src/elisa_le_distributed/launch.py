"""Start several processes of one training script on this machine, as one group.

    python -m elisa_le_distributed.launch --processes 4 train.py --epochs 10
    python -m elisa_le_distributed.launch --processes 4 -m examples.distributed_ensemble

Each process runs the script with RANK, WORLD_SIZE, LOCAL_RANK,
LOCAL_WORLD_SIZE, MASTER_ADDR and MASTER_PORT set, which
`ProcessGroup.from_environment()` reads. With `--devices`, each process
also finds the device it trains on in ELISA_DEVICE, which
`device_from_environment()` reads:

    python -m elisa_le_distributed.launch --processes 2 --devices cpu,metal train.py

Once a process fails, the others
are stopped and the launcher exits with the failed process's status. A
launcher that is interrupted or terminated stops every process first. On a
cluster, Slurm or Kubernetes starts the processes instead; the README says
how.
"""
import argparse
from contextlib import contextmanager
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time

# How long the processes that are still running get to stop once another has failed.
_STOP_SECONDS = 5.0
_POLL_SECONDS = 0.05


def main(arguments=None):
    """Run the launcher with `arguments`, those of the command line by default, and return its exit status."""
    own, target = _split(sys.argv[1:] if arguments is None else list(arguments))
    options = _parser().parse_args(own)
    if not target:
        _parser().error("name a script, or -m and a module, to run")
    command = [sys.executable, *target]
    port = options.port or _free_port()
    processes = []
    try:
        # SIGTERM is caught from before the first process starts, and each process is kept as soon as it starts,
        # so that a launcher told to stop while it starts them still stops every one already running.
        with _terminated_raises():
            for rank in range(options.processes):
                processes.append(subprocess.Popen(command, env=_environment(rank, options.processes, port,
                                                                            options.gpu_per_process, options.devices)))
            return _waited(processes)
    except KeyboardInterrupt:
        _stopped(processes)
        return 128 + signal.SIGINT
    except _Terminated:
        _stopped(processes)
        return 128 + signal.SIGTERM


class _Terminated(Exception):
    """The launcher was asked to stop with SIGTERM, as a job scheduler or `kill` asks."""


@contextmanager
def _terminated_raises():
    """Within it, SIGTERM raises `_Terminated` rather than ending the launcher at once, so the launcher can stop
    its processes first. A signal handler can only be set on the main thread; elsewhere it changes nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _raise_terminated(number, frame):
    raise _Terminated()


def _parser():
    parser = argparse.ArgumentParser(prog="python -m elisa_le_distributed.launch",
                                     description="Run a training script as a group of processes on this machine.")
    parser.add_argument("--processes", type=_positive, required=True, help="how many processes to start")
    parser.add_argument("--port", type=int, default=None,
                        help="the port rank 0 listens on; a free one from 20000 to 32767 by default")
    parser.add_argument("--devices", type=_devices, default=None,
                        help="the devices the processes train on, handed to them in turn through ELISA_DEVICE, such as "
                             "cpu,metal or cuda:0,cuda:1")
    parser.add_argument("--gpu-per-process", action="store_true",
                        help="show each process only the GPU numbered by its rank, through CUDA_VISIBLE_DEVICES "
                             "and HIP_VISIBLE_DEVICES")
    parser.epilog = "Everything after these options is the command each process runs with Python: a script and its " \
                    "arguments, or -m, a module and its arguments."
    return parser


# The launcher's options that take a value, and those that take none.
_VALUED = ("--processes", "--port", "--devices")
_FLAGS = ("--gpu-per-process", "-h", "--help")


def _split(arguments):
    """The launcher's own options, and the command that follows them: everything from the first argument that is
    not one of the launcher's."""
    position = 0
    while position < len(arguments):
        token = arguments[position]
        if token in _VALUED:
            position += 2
        elif token in _FLAGS or token.startswith(tuple(option + "=" for option in _VALUED)):
            position += 1
        else:
            break
    return arguments[:position], arguments[position:]


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _devices(text):
    devices = [device.strip() for device in text.split(",")]
    if not all(devices):
        raise argparse.ArgumentTypeError("name the devices joined by commas, such as cpu,metal")
    return devices


# The ports rank 0 may listen on: below those the system hands out to outgoing connections, from 32768 on Linux and
# 49152 on macOS and Windows, so that no connection takes the port between choosing it and listening on it. FreeBSD
# hands them out from 10000, so there the chance is only smaller.
_GROUP_PORTS = range(20000, 32768)
# How many ports of that range to try before giving up.
_PORT_TRIES = 100


def _free_port():
    """A port of the group ports that no process on this machine listens on now."""
    port = next((port for port in random.sample(_GROUP_PORTS, _PORT_TRIES) if _listenable(port)), None)
    if port is None:
        raise RuntimeError(f"none of {_PORT_TRIES} ports tried from {_GROUP_PORTS.start} to {_GROUP_PORTS.stop - 1} "
                           "is free; name one with --port")
    return port


def _listenable(port):
    """Whether a socket may listen on `port` of every IPv4 address of this machine now, as rank 0 will."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("", port))
        except OSError:
            return False
    return True


def _environment(rank, size, port, gpu_per_process, devices):
    """The environment of the process of rank `rank`: this one's, with its place in the group, and its device where
    `devices` lists them, added."""
    placed = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(size),
                  MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if gpu_per_process:
        placed.update(CUDA_VISIBLE_DEVICES=str(rank), HIP_VISIBLE_DEVICES=str(rank))
    if devices:
        placed["ELISA_DEVICE"] = devices[rank % len(devices)]
    return placed


def _waited(processes):
    """Wait for every process; once one fails, stop the rest and return its status."""
    while True:
        statuses = [process.poll() for process in processes]
        failed = next((rank for rank, status in enumerate(statuses) if status not in (None, 0)), None)
        if failed is not None:
            print(f"launch: rank {failed} exited with status {statuses[failed]}; stopping the other processes",
                  file=sys.stderr)
            _stopped(processes)
            return statuses[failed]
        if all(status == 0 for status in statuses):
            return 0
        time.sleep(_POLL_SECONDS)


def _stopped(processes):
    """Ask every running process to stop, and end those that have not after a few seconds."""
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + _STOP_SECONDS
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    sys.exit(main())
