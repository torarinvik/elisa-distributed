"""One group whose processes train on different devices: each network learns as it would on its own process's
device alone."""
import json
from pathlib import Path
import tempfile
import unittest

from elisa_learn import GLEPopulation
from harness import TESTS, block_device, launched
from population import scenario

WORKER = TESTS / "population" / "worker.py"
GPU = block_device()


@unittest.skipUnless(GPU, "a mixed group needs a GPU beside the CPU: build the core library's Metal, CUDA or ROCm "
                          "backend")
class MixedDevicesTest(unittest.TestCase):
    def test_a_cpu_process_and_a_gpu_process_train_one_population(self) -> None:
        devices = ["cpu", GPU or "cpu"]
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(2, WORKER, "mixed", folder, options=("--devices", ",".join(devices)))
            self.assertEqual(finished.returncode, 0, finished.stderr)
            reports = [json.loads((Path(folder) / f"{rank}.json").read_text()) for rank in range(2)]
        self.assertEqual([report["device"] for report in reports], devices)
        self.assertEqual(reports[0]["losses"], reports[1]["losses"], "every process reports every network's losses")
        for report, device in zip(reports, devices):
            alone = scenario.trained_twice(GLEPopulation.from_widths(scenario.COUNT, scenario.BATCH, scenario.WIDTHS,
                                                                     device=device, seed=scenario.SEED,
                                                                     **scenario.OPTIONS))
            for network in report["networks"]:
                with self.subTest(device=device, network=network):
                    found = [losses[network] for losses in report["losses"]]
                    expected = [losses[network] for losses in alone]
                    if device == "cpu":
                        self.assertEqual(found, expected)
                    else:
                        for value, wanted in zip(found, expected):
                            self.assertAlmostEqual(value, wanted, delta=1e-6 * abs(wanted))


if __name__ == "__main__":
    unittest.main()
