"""The launcher starts one process per rank, tells each its place, and stops them all once one fails."""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

from elisa_le_distributed import launch
from harness import TIMEOUT, launched, started

# Each process writes its place in the group to a file named after its rank.
REPORT = ("import json, os, sys; "
          "names = ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'); "
          "open(os.path.join(sys.argv[1], os.environ['RANK']), 'w').write(json.dumps({n: os.environ[n] for n in names}))")



class _RunningProcess:
    """A stand-in for a started process, which runs until it is told to stop."""

    def __init__(self):
        self.stopped = False

    def poll(self):
        return -signal.SIGTERM if self.stopped else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return self.poll()


class LaunchTest(unittest.TestCase):
    def test_every_process_learns_its_place(self):
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(3, "-c", REPORT, folder)
            self.assertEqual(finished.returncode, 0, finished.stderr)
            places = [json.loads((Path(folder) / str(rank)).read_text()) for rank in range(3)]
        self.assertEqual([place["RANK"] for place in places], ["0", "1", "2"])
        self.assertEqual({(place["WORLD_SIZE"], place["MASTER_ADDR"], place["MASTER_PORT"]) for place in places},
                         {("3", "127.0.0.1", places[0]["MASTER_PORT"])})

    def test_each_process_is_handed_its_device_in_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            report = ("import os, sys; "
                      "open(os.path.join(sys.argv[1], os.environ['RANK']), 'w').write(os.environ['ELISA_DEVICE'])")
            finished = launched(3, "-c", report, folder, options=("--devices", "cpu,metal"))
            self.assertEqual(finished.returncode, 0, finished.stderr)
            self.assertEqual([(Path(folder) / str(rank)).read_text() for rank in range(3)], ["cpu", "metal", "cpu"])

    def test_a_failure_stops_the_others_and_gives_its_status(self):
        beginning = time.monotonic()
        finished = launched(2, "-c", "import os, sys, time; time.sleep(60) if os.environ['RANK'] == '1' else sys.exit(3)")
        self.assertEqual(finished.returncode, 3)
        self.assertIn("rank 0 exited with status 3", finished.stderr)
        self.assertLess(time.monotonic() - beginning, 30)

    @unittest.skipIf(sys.platform == "win32", "Windows ends a process at once, with no signal it could catch")
    def test_a_terminated_launcher_stops_its_processes_first(self):
        with started(2, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(60)") as launcher:
            processes = [int(launcher.stdout.readline()) for _ in range(2)]
            launcher.terminate()
            self.assertEqual(launcher.wait(TIMEOUT), 128 + signal.SIGTERM)
        for process in processes:
            with self.assertRaises(ProcessLookupError, msg=f"process {process} still runs"):
                os.kill(process, 0)

    def test_a_module_runs_with_its_own_options(self):
        finished = launched(2, "-m", "json.tool", "--help")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertEqual(finished.stdout.count(f"usage: {Path(sys.executable).name} -m json.tool"), 2)

    def test_the_port_is_one_nothing_listens_on_below_the_outgoing_ports(self):
        """Rank 0's port comes from below the ports outgoing connections take, and one in use is passed over."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("", launch._free_port()))
            listener.listen()
            held = listener.getsockname()[1]
            others = [port for port in launch._GROUP_PORTS if port != held]
            with mock.patch.object(launch.random, "sample", lambda ports, count: [held, *others[:count - 1]]):
                port = launch._free_port()
        self.assertNotEqual(port, held)
        self.assertTrue(20000 <= port < 32768, port)

    def test_no_free_port_asks_for_one(self):
        with mock.patch.object(launch, "_listenable", lambda port: False):
            with self.assertRaisesRegex(RuntimeError, "--port"):
                launch._free_port()

    def test_a_stop_while_the_processes_start_stops_those_already_started(self):
        """SIGTERM is caught from before the first process starts, so one that comes as the second starts stops the
        first rather than ending the launcher and leaving the first running."""
        started = []

        def start(command, env):
            self.assertIs(signal.getsignal(signal.SIGTERM), launch._raise_terminated)
            if started:
                launch._raise_terminated(signal.SIGTERM, None)
            started.append(_RunningProcess())
            return started[-1]

        with mock.patch.object(launch.subprocess, "Popen", start):
            status = launch.main(["--processes", "3", "-c", "pass"])
        self.assertEqual(status, 128 + signal.SIGTERM)
        self.assertEqual([process.stopped for process in started], [True])


if __name__ == "__main__":
    unittest.main()
