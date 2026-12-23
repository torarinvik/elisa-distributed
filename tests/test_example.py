"""The distributed ensemble example prints what the core library's single-process ensemble example prints."""
from pathlib import Path
import subprocess
import sys
import unittest

import elisa_learn
from harness import REPOSITORY, TIMEOUT, block_device, environment, launched

EXAMPLE = REPOSITORY / "examples" / "distributed_ensemble.py"
DATA_PARALLEL_EXAMPLE = REPOSITORY / "examples" / "data_parallel.py"
# The core library's own example, in the checkout this test imports the library from.
SINGLE_PROCESS_EXAMPLE = Path(elisa_learn.__file__).resolve().parents[2] / "examples" / "ensemble.py"


@unittest.skipUnless(SINGLE_PROCESS_EXAMPLE.exists(), "the core library's examples are not beside its sources")
class ExampleTest(unittest.TestCase):
    def test_every_process_count_prints_what_one_process_prints(self) -> None:
        self.assert_prints_as_one_process("cpu", (2, 3))

    @unittest.skipUnless(block_device(), "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
    def test_two_processes_on_a_gpu_print_what_one_process_prints_on_it(self) -> None:
        self.assert_prints_as_one_process(str(block_device()), (2,))

    def assert_prints_as_one_process(self, device: str, process_counts: tuple[int, ...]) -> None:
        alone = subprocess.run([sys.executable, str(SINGLE_PROCESS_EXAMPLE), "--device", device], env=environment(),
                               capture_output=True, text=True, timeout=TIMEOUT * 6)
        self.assertEqual(alone.returncode, 0, alone.stderr)
        for processes in process_counts:
            with self.subTest(processes=processes):
                finished = launched(processes, EXAMPLE, "--device", device)
                self.assertEqual(finished.returncode, 0, finished.stderr)
                self.assertEqual(finished.stdout, alone.stdout)


class DataParallelExampleTest(unittest.TestCase):
    def test_two_processes_print_what_one_prints(self) -> None:
        for device in filter(None, ("cpu", block_device())):
            with self.subTest(device=device):
                printed = []
                for processes in (1, 2):
                    finished = launched(processes, DATA_PARALLEL_EXAMPLE, "--device", device)
                    self.assertEqual(finished.returncode, 0, finished.stderr)
                    printed.append(finished.stdout)
                self.assertEqual(printed[1], printed[0])
                losses = [float(line.split()[-1]) for line in printed[0].splitlines() if "loss" in line]
                self.assertEqual(len(losses), 5)
                self.assertLess(losses[3], losses[0], "the training loss falls")


if __name__ == "__main__":
    unittest.main()
