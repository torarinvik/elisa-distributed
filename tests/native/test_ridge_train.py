"""The native trainer: agreement with Python's fit, lost workers, interruption and refusal. Run `make test-native`."""

from __future__ import annotations

import contextlib
import os
import signal
import struct
import subprocess
import tempfile
import time
import unittest
from array import array
from pathlib import Path
from typing import TYPE_CHECKING

from elisa_learn.estimation import RidgeLearner, Rounding
from elisa_learn._library_binding import Cancellation, library
from harness import REPOSITORY, TIMEOUT, free_port, in_threads, launched

from elisa_le_distributed import GroupError, ProcessGroup
from elisa_le_distributed.ridge import ReductionCancelled, ReductionError, RidgePlan, _ridge, fit, train, train_across

if TYPE_CHECKING:
    from collections.abc import Callable

PROGRAM = REPOSITORY / "build" / "ridge_train"


def built() -> bool:
    try:
        library()
    except ImportError:
        return False
    return PROGRAM.is_file()


def write_rows(path: Path, width: int, outputs: int, rows: int) -> None:
    columns = width + outputs
    cycle = [array("d", (((i * i * 7 + 3 * i + r * 31) % 1009) / 512.0 - 1.0 for i in range(columns))).tobytes()
             for r in range(503)]
    with path.open("wb") as file:
        file.write(b"ELROWS01" + struct.pack("<3Q", width, outputs, rows))
        for row in range(rows):
            file.write(cycle[row % len(cycle)])


def read_rows(path: Path) -> tuple[int, int, int, array[float], array[float]]:
    data = path.read_bytes()
    width, outputs, rows = struct.unpack_from("<3Q", data, 8)
    values = array("d", data[32:])
    features, responses = array("d"), array("d")
    for start in range(0, len(values), width + outputs):
        features.extend(values[start:start + width])
        responses.extend(values[start + width:start + width + outputs])
    return width, outputs, rows, features, responses


def python_worker(path: str, output: str) -> None:
    """The same fit through the Python interface."""
    width, outputs, rows, features, responses = read_rows(Path(path))
    with ProcessGroup.from_environment(timeout=TIMEOUT) as group:
        share, extra = divmod(rows, group.size)
        first = group.rank * share + min(group.rank, extra)
        last = first + share + (group.rank < extra)

        def teach(upper: array[float], targets: array[float]) -> None:
            if last > first:
                _ridge.update(upper, targets, width, features[first * width:last * width],
                              responses[first * outputs:last * outputs])

        upper = array("d", (0.5 ** 0.5 if i == j else 0.0 for i in range(width) for j in range(i, width)))
        result = fit(group, RidgePlan(width, outputs, "e", "a", "v", "b"), group.rank, upper,
                     array("d", bytes(8 * width * outputs)), teach, tree=True)
        if result is not None:
            Path(output).write_bytes(result.weights.tobytes())


@unittest.skipUnless(built(), "run make test-native")
class RidgeTrainTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.rows = self.folder / "rows"

    def train(self, name: str, *options: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run([PROGRAM, self.rows, self.folder / name, "--penalty", "0.5", *map(str, options)],
                              capture_output=True, text=True, timeout=TIMEOUT * 6)

    def left(self) -> list[str]:
        return sorted(path.name for path in self.folder.iterdir() if ".part-" in path.name)

    def wait_until(self, state: Callable[[], bool], awaited: str) -> None:
        deadline = time.monotonic() + TIMEOUT * 6
        while not state():
            if time.monotonic() > deadline:
                self.fail(f"waited in vain for {awaited}")
            time.sleep(0.005)

    def part_kept(self, name: str) -> bool:
        """Whether a worker has kept its part whole. Drafts of a part have a further suffix."""
        return any(not path.suffixes[1:] for path in self.folder.glob(f"{name}.part-*"))

    def wait_for_a_part(self, name: str, command: subprocess.Popen[str]) -> None:
        self.wait_until(lambda: self.part_kept(name) or command.poll() is not None, "the trainer to keep a part of its work")
        if command.poll() is not None:
            self.fail(f"the trainer ended with status {command.returncode} before it kept a part")

    def losses_in_a_fit(self, name: str) -> int:
        """How often the trainer says that it lost a process. One worker is killed once a part of the work is kept, and
        another once all have started again, unless the fit ends sooner than that."""
        said = self.folder / "said"

        def ended() -> bool:
            return command.poll() is not None

        def losses() -> int:
            return said.read_text().count("a process was lost")

        def workers() -> list[int]:
            return [int(line) for line in subprocess.run(["pgrep", "-P", str(command.pid)], capture_output=True, text=True).stdout.split()]

        def kill_one(place: int) -> None:
            with contextlib.suppress(IndexError, ProcessLookupError):
                os.kill(workers()[place], signal.SIGKILL)

        with said.open("w") as errors:
            command = subprocess.Popen([PROGRAM, self.rows, self.folder / name, "--penalty", "0.5", "--processes", "3",
                                        "--save-every", "1024", "--retries", "9"], stderr=errors)
        try:
            self.wait_until(lambda: self.part_kept(name) or ended(), "the trainer to keep a part of its work")
            kill_one(0)
            self.wait_until(lambda: losses() > 0 or ended(), "the trainer to say that it lost a process")
            self.wait_until(lambda: bool(workers()) or ended(), "the trainer to start its workers again")
            kill_one(-1)
            self.assertEqual(command.wait(TIMEOUT * 6), 0, said.read_text())
        finally:
            command.kill()
            command.wait()
        return losses()

    def test_agrees_with_one_learner_and_with_python(self) -> None:
        # More processes than rows leaves some without any.
        for count in (3, 2501):
            write_rows(self.rows, 24, 3, count)
            _, _, _, features, responses = read_rows(self.rows)
            whole = RidgeLearner(24, 3, 0.5)
            whole.observe(features, responses)
            whole.solve()
            for processes in (1, 2, 3, 5):
                with self.subTest(rows=count, processes=processes):
                    done = self.train("native", "--processes", processes)
                    self.assertEqual((done.returncode, done.stderr), (0, ""))
                    learner = RidgeLearner.load(self.folder / "native")
                    self.assertEqual(learner.observations, count)
                    for left, right in zip(learner.coefficients(), whole.coefficients()):
                        self.assertAlmostEqual(left, right, delta=1e-9)
                    python = self.folder / "python"
                    result = launched(processes, "-c", "import sys; from native.test_ridge_train import python_worker; "
                                      "python_worker(*sys.argv[1:])", self.rows, python)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(python.read_bytes(), learner.coefficients().tobytes())
                    self.assertEqual(self.left(), [])

    def test_drafts_of_killed_workers_go(self) -> None:
        write_rows(self.rows, 24, 3, 50)
        penalty = struct.unpack("<Q", struct.pack("<d", 0.5))[0]
        drafts = [self.folder / f"tidy.part-{rank}-2-24-3-50-{penalty}.a1B2c3" for rank in range(2)]
        others = [self.folder / name for name in ("tidy.a1B2c3", f"tidy.part-0-2-24-3-50-{penalty}.a1B2c34", "tidy.part-0.a1B2c3")]
        for path in (*drafts, *others):
            path.write_bytes(b"half")
        done = self.train("tidy", "--processes", 2)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual([path.exists() for path in (*drafts, *others)], [False, False, True, True, True])

    def test_killed_workers_do_not_change_a_byte(self) -> None:
        write_rows(self.rows, 512, 4, 20_000)
        self.assertEqual(self.train("whole", "--processes", 3).returncode, 0)

        self.assertTrue(any(self.losses_in_a_fit("lossy") == 2 for _ in range(20)), "no fit of twenty lost two workers")
        self.assertEqual((self.folder / "lossy").read_bytes(), (self.folder / "whole").read_bytes())
        self.assertEqual(self.left(), [])

    def test_interrupted_command_resumes_and_leaves_no_process(self) -> None:
        write_rows(self.rows, 512, 4, 20_000)
        self.assertEqual(self.train("whole", "--processes", 2).returncode, 0)
        command = subprocess.Popen([PROGRAM, self.rows, self.folder / "again", "--penalty", "0.5", "--processes", "2",
                                    "--save-every", "1024"], stderr=subprocess.PIPE, text=True)
        try:
            self.wait_for_a_part("again", command)
        finally:
            command.kill()
            # The pipe closes once the workers, which hold its other end, have gone too.
            command.communicate(timeout=TIMEOUT * 6)
        self.assertEqual(command.returncode, -signal.SIGKILL)
        self.assertFalse((self.folder / "again").exists())
        self.assertNotEqual(self.left(), [])
        self.assertEqual(self.train("again", "--processes", 2, "--resume").returncode, 0)
        self.assertEqual((self.folder / "again").read_bytes(), (self.folder / "whole").read_bytes())

    def test_the_library_trains_as_the_command_does(self) -> None:
        write_rows(self.rows, 24, 3, 2501)
        self.assertEqual(self.train("command", "--processes", 3).returncode, 0)
        self.assertEqual(train(self.rows, self.folder / "library", penalty=0.5, processes=3), 0)
        self.assertEqual((self.folder / "library").read_bytes(), (self.folder / "command").read_bytes())
        request = Cancellation()
        request.set()
        with self.assertRaises(ReductionCancelled):
            train(self.rows, self.folder / "cancelled", penalty=0.5, processes=3, cancelled=request)
        self.assertEqual(list(self.folder.glob("cancelled*")), [])
        with self.assertRaisesRegex(ReductionError, "penalty"):
            train(self.rows, self.folder / "refused", penalty=-1.0)
        with self.assertRaisesRegex(ReductionError, "file of rows"):
            train(self.folder / "absent", self.folder / "refused", penalty=0.5)
        with self.assertRaisesRegex(ValueError, "processes"):
            train(self.rows, self.folder / "refused", penalty=0.5, processes=0)

    def test_a_fit_can_keep_what_rounding_takes(self) -> None:
        write_rows(self.rows, 24, 3, 2501)
        self.assertEqual(self.train("command", "--processes", 3, "--keep-rounding").returncode, 0)
        self.assertEqual(train(self.rows, self.folder / "library", penalty=0.5, processes=3, rounding=Rounding.KEPT), 0)
        self.assertEqual((self.folder / "library").read_bytes(), (self.folder / "command").read_bytes())
        kept = RidgeLearner.load(self.folder / "library")
        self.assertEqual((kept.rounding, kept.observations), (Rounding.KEPT, 2501))
        train(self.rows, self.folder / "dropping", penalty=0.5, processes=3)
        dropping = RidgeLearner.load(self.folder / "dropping")
        self.assertEqual(dropping.rounding, Rounding.DROPPED)
        for one, other in zip(kept.coefficients(), dropping.coefficients()):
            self.assertAlmostEqual(one, other, delta=1e-9)

    def test_machines_must_choose_the_same_rounding(self) -> None:
        write_rows(self.rows, 4, 1, 100)
        port = free_port()

        def machine(rank: int) -> int:
            with self.assertRaisesRegex(ReductionError, "different work"):
                train_across(self.rows, self.folder / f"model{rank}", penalty=0.5, rank=rank, machines=2, address="127.0.0.1",
                             port=port, timeout=TIMEOUT, rounding=list(Rounding)[rank])
            return rank

        self.assertEqual(in_threads(2, machine), [0, 1])

    def test_machines_train_together_and_wait_for_one_that_comes_back(self) -> None:
        """Each thread stands for a machine. The last is started again after it withdrew, and then learns nothing anew."""
        for rounding in Rounding:
            with self.subTest(rounding=rounding):
                self.machines_with(rounding)

    def machines_with(self, rounding: Rounding) -> None:
        secret = "a secret for these tests"
        with tempfile.TemporaryDirectory() as folder:
            rows, single, across = (Path(folder) / name for name in ("rows", "single", "across"))
            write_rows(rows, 12, 2, 3001)
            train(rows, single, penalty=0.5, processes=3, rounding=rounding)
            port = free_port()

            def machine(rank: int) -> int:
                def call(resume: bool, timeout: int = TIMEOUT, cancelled: Cancellation | None = None) -> int:
                    return train_across(rows, across, penalty=0.5, rank=rank, machines=3, address="127.0.0.1", port=port,
                                        secret=secret, timeout=timeout, resume=resume, rounding=rounding, cancelled=cancelled)

                if rank == 2:
                    withdrawn = Cancellation()
                    withdrawn.set()
                    with self.assertRaises(ReductionCancelled):
                        call(False, cancelled=withdrawn)
                return call(True)

            self.assertEqual(in_threads(3, machine), [0, 0, 0])
            self.assertEqual(across.read_bytes(), single.read_bytes())
            self.assertEqual(sorted(path.name for path in Path(folder).iterdir()), ["across", "rows", "single"])

    def test_a_machine_whose_others_never_come_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            rows = Path(folder) / "rows"
            write_rows(rows, 4, 1, 100)
            with self.assertRaisesRegex(GroupError, "only 0 of the 1 other processes connected"):
                train_across(rows, Path(folder) / "model", penalty=0.5, rank=0, machines=2, address="127.0.0.1",
                             port=free_port(), timeout=1, retries=0)
            self.assertEqual(len([path for path in Path(folder).iterdir() if "part" in path.name]), 1)

    def test_a_row_that_is_not_finite_leaves_no_parts(self) -> None:
        """The other processes have kept theirs by then, and the one with the row what came before it."""
        write_rows(self.rows, 24, 3, 4_000)
        whole = self.rows.read_bytes()
        self.rows.write_bytes(whole[:-8] + struct.pack("<d", float("nan")))
        model = self.folder / "model"
        model.write_bytes(b"what was there before")
        for options in ((), ("--resume",)):
            done = self.train("model", "--processes", 3, "--save-every", 100, *options)
            self.assertEqual(done.returncode, 1)
            self.assertIn("a row is not finite", done.stderr)
            self.assertEqual((model.read_bytes(), self.left()), (b"what was there before", []))
        with self.assertRaisesRegex(ReductionError, "finite"):
            train_across(self.rows, model, penalty=0.5, rank=1, machines=2, address="127.0.0.1", port=free_port(), timeout=1,
                         retries=0, save_every=100)
        self.assertEqual((model.read_bytes(), self.left()), (b"what was there before", []))

    def test_unusable_input_is_refused_once(self) -> None:
        write_rows(self.rows, 4, 1, 50)
        whole = self.rows.read_bytes()
        infinite = whole[:-8] + struct.pack("<d", float("inf"))
        for contents in (b"", whole[:-1], whole + bytes(8), b"ELROWS02" + whole[8:], infinite):
            self.rows.write_bytes(contents)
            done = self.train("refused", "--processes", 2)
            self.assertEqual(done.returncode, 1)
            self.assertNotIn("a process was lost", done.stderr)
            self.assertFalse((self.folder / "refused").exists())
            self.assertEqual(self.left(), [])
        for options in (("--processes", 0), ("--retries",), ("--unknown", 1), ("--processes", "2x")):
            self.assertIn("usage:", self.train("refused", *options).stderr)


if __name__ == "__main__":
    unittest.main()
