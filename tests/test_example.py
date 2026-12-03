"""The distributed ensemble example prints what the core library's single-process ensemble example prints."""
from pathlib import Path
import subprocess
import sys
import unittest

import elisa_latent_equilibrium
from harness import REPOSITORY, TIMEOUT, environment, launched

EXAMPLE = REPOSITORY / "examples" / "distributed_ensemble.py"
# The core library's own example, in the checkout this test imports the library from.
SINGLE_PROCESS_EXAMPLE = Path(elisa_latent_equilibrium.__file__).resolve().parents[2] / "examples" / "ensemble.py"


@unittest.skipUnless(SINGLE_PROCESS_EXAMPLE.exists(), "the core library's examples are not beside its sources")
class ExampleTest(unittest.TestCase):
    def test_every_process_count_prints_what_one_process_prints(self):
        alone = subprocess.run([sys.executable, str(SINGLE_PROCESS_EXAMPLE), "--device", "cpu"], env=environment(),
                               capture_output=True, text=True, timeout=TIMEOUT * 6)
        self.assertEqual(alone.returncode, 0, alone.stderr)
        for processes in (2, 3):
            with self.subTest(processes=processes):
                finished = launched(processes, EXAMPLE, "--device", "cpu")
                self.assertEqual(finished.returncode, 0, finished.stderr)
                self.assertEqual(finished.stdout, alone.stdout)


if __name__ == "__main__":
    unittest.main()
