"""The launcher starts one process per rank, tells each its place, and stops them all once one fails."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from harness import TIMEOUT, environment, launched, started

# Each process writes its place in the group to a file named after its rank.
REPORT = ("import json, os, sys; "
          "names = ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'); "
          "open(os.path.join(sys.argv[1], os.environ['RANK']), 'w').write(json.dumps({n: os.environ[n] for n in names}))")


# Rank 0 waits for a group that rank 1 never joins, by itself or, as a wrapper's process, one step further down.
WAITING = ("import os, subprocess, sys, time\n"
           "from elisa_le_distributed import ProcessGroup\n"
           "if sys.argv[1] == 'wrapped' and os.environ['RANK'] == '0':\n"
           "    sys.exit(subprocess.call([sys.executable, '-c', sys.argv[2], 'plain', '']))\n"
           "print(os.environ['RANK'], os.getpid(), flush=True)\n"
           "time.sleep(60) if os.environ['RANK'] == '1' else ProcessGroup.from_environment(timeout=60)\n")

# Rank 0 fails once rank 1 ignores the request to stop, which the file named by the argument tells.
IGNORING = ("import os, signal, sys, time\n"
            "if os.environ['RANK'] == '1':\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "    open(sys.argv[1], 'w').close()\n"
            "    time.sleep(600)\n"
            "while not os.path.exists(sys.argv[1]):\n"
            "    time.sleep(.01)\n"
            "sys.exit(4)\n")


def ends_within(process: int, seconds: float) -> bool:
    """Whether `process` has gone before so many seconds have passed."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            os.kill(process, 0)
        except ProcessLookupError:
            return True
        time.sleep(.02)
    return False


class LaunchTest(unittest.TestCase):
    def test_every_process_learns_its_place(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(3, "-c", REPORT, folder)
            self.assertEqual(finished.returncode, 0, finished.stderr)
            places = [json.loads((Path(folder) / str(rank)).read_text()) for rank in range(3)]
        self.assertEqual([place["RANK"] for place in places], ["0", "1", "2"])
        self.assertEqual({(place["WORLD_SIZE"], place["MASTER_ADDR"], place["MASTER_PORT"]) for place in places},
                         {("3", "127.0.0.1", places[0]["MASTER_PORT"])})

    def test_each_process_is_handed_its_device_in_turn(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = ("import os, sys; "
                      "open(os.path.join(sys.argv[1], os.environ['RANK']), 'w').write(os.environ['ELISA_DEVICE'])")
            finished = launched(3, "-c", report, folder, options=("--devices", "cpu,metal"))
            self.assertEqual(finished.returncode, 0, finished.stderr)
            self.assertEqual([(Path(folder) / str(rank)).read_text() for rank in range(3)], ["cpu", "metal", "cpu"])

    def test_a_failure_stops_the_others_and_gives_its_status(self) -> None:
        # The other would sleep for far longer than `launched` waits.
        finished = launched(2, "-c", "import os, sys, time; time.sleep(600) if os.environ['RANK'] == '1' else sys.exit(3)")
        self.assertEqual(finished.returncode, 3)
        self.assertIn("rank 0 exited with status 3", finished.stderr)

    @unittest.skipIf(sys.platform == "win32", "Windows ends a process at once, with no signal it could catch")
    def test_a_terminated_launcher_stops_its_processes_first(self) -> None:
        with started(2, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(60)") as launcher:
            assert launcher.stdout is not None
            processes = [int(launcher.stdout.readline()) for _ in range(2)]
            launcher.terminate()
            self.assertEqual(launcher.wait(TIMEOUT), 128 + signal.SIGTERM)
        for process in processes:
            with self.assertRaises(ProcessLookupError, msg=f"process {process} still runs"):
                os.kill(process, 0)

    @unittest.skipIf(sys.platform == "win32", "Windows ends the processes with their launcher")
    def test_who_waits_for_the_group_ends_with_a_killed_launcher(self) -> None:
        for way in ("plain", "wrapped"):
            with self.subTest(way), started(2, "-c", WAITING, way, WAITING) as launcher:
                assert launcher.stdout is not None
                processes = dict(map(int, launcher.stdout.readline().split()) for _ in range(2))
                # Long enough to be waiting for rank 1. A process that is not yet notices as well.
                time.sleep(.5)
                launcher.kill()
                launcher.wait(TIMEOUT)
                ended = ends_within(processes[0], TIMEOUT)
                for process in processes.values():
                    try:
                        os.kill(process, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.assertTrue(ended, "rank 0 still waits for the group")

    def test_a_module_runs_with_its_own_options(self) -> None:
        finished = launched(2, "-m", "json.tool", "--help")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertEqual(finished.stdout.count(f"usage: {Path(sys.executable).name} -m json.tool"), 2)

    def test_wrong_options_say_how_to_use_it(self) -> None:
        for options in (("--processes", "0"), ("--processes", "2", "--devices", "cpu,,metal"), ("--port", "20000")):
            with subprocess.Popen([sys.executable, "-m", "elisa_le_distributed.launch", *options, "script.py"],
                                  env=environment(), stderr=subprocess.PIPE, text=True) as launcher:
                _, errors = launcher.communicate(timeout=TIMEOUT)
            self.assertEqual(launcher.returncode, 2, options)
            self.assertIn("usage: launch --processes N", errors)

    def test_a_program_that_calls_the_launcher_goes_on(self) -> None:
        program = ("import sys; from elisa_le_distributed import launch; "
                   "print(launch.main(['--processes', '2', '-c', 'import sys; sys.exit(3)']), launch.main(['--processes', '2', '-c', '']))")
        finished = subprocess.run([sys.executable, "-c", program], env=environment(), capture_output=True, text=True,
                                  timeout=TIMEOUT * 6)
        self.assertEqual((finished.returncode, finished.stdout.split()), (0, ["3", "0"]), finished.stderr)

    @unittest.skipIf(sys.platform == "win32", "Windows has no signals to pass on")
    def test_a_program_that_calls_the_launcher_passes_a_request_to_stop_on(self) -> None:
        # One write for the whole line, so that those of two processes cannot mix.
        waiting = "import os, time; os.write(1, b'1\\n'); time.sleep(600)"
        program = f"from elisa_le_distributed import launch; print(launch.main(['--processes', '2', '-c', {waiting!r}]))"
        with subprocess.Popen([sys.executable, "-c", program], env=environment(), stdout=subprocess.PIPE, text=True) as caller:
            assert caller.stdout is not None
            self.assertEqual([caller.stdout.readline().strip() for _ in range(2)], ["1", "1"])
            caller.terminate()
            rest, _ = caller.communicate(timeout=TIMEOUT)
        self.assertEqual((caller.returncode, rest.strip()), (0, str(128 + signal.SIGTERM)))

    @unittest.skipIf(sys.platform == "win32", "Windows has no signals to die from")
    def test_a_killed_process_counts_as_failed(self) -> None:
        finished = launched(2, "-c", "import os, time; time.sleep(600) if os.environ['RANK'] == '0' else os.kill(os.getpid(), 9)")
        self.assertEqual(finished.returncode, 128 + signal.SIGKILL)
        self.assertIn("rank 1 exited with status 137", finished.stderr)

    @unittest.skipIf(sys.platform == "win32", "Windows ends a process at once, with no signal it could ignore")
    def test_a_process_that_will_not_stop_is_ended(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(2, "-c", IGNORING, Path(folder) / "ignores")
        self.assertEqual(finished.returncode, 4)


if __name__ == "__main__":
    unittest.main()
