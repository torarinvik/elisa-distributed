"""A population shared out among processes trains to the same bits as one trained in a single process."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_le_distributed import DistributedPopulation, ProcessGroup
from harness import TESTS, free_port, launched
from population import scenario

WORKER = TESTS / "population" / "worker.py"


def reference(folder: Path) -> dict[str, Any]:
    """What the scenario reports on one GLEPopulation in this process, saving its files to `folder`."""
    population = GLEPopulation.from_widths(scenario.COUNT, scenario.BATCH, scenario.WIDTHS, seed=scenario.SEED,
                                           **scenario.OPTIONS)
    reported = scenario.exercised(population, folder / "best.json")
    population.save(folder / "final.json")
    return reported


class DistributedPopulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._folders = tempfile.TemporaryDirectory()
        cls.folders = Path(cls._folders.name)
        (cls.folders / "alone").mkdir()
        cls.expected = reference(cls.folders / "alone")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._folders.cleanup()

    def run_workers(self, processes: int, step: str, folder: Path) -> list[dict[str, Any]]:
        finished = launched(processes, WORKER, step, folder)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        return [json.loads((folder / f"{rank}.json").read_text()) for rank in range(processes)]

    def test_every_process_count_reports_what_one_process_reports(self) -> None:
        for processes in (1, 2, 3):
            with self.subTest(processes=processes):
                folder = self.folders / str(processes)
                folder.mkdir()
                reports = self.run_workers(processes, "train", folder)
                for rank, report in enumerate(reports):
                    owned = report.pop("networks")
                    self.assertEqual(report.pop("predict"), [self.expected["predict"][network] for network in owned])
                    shared = {name: value for name, value in self.expected.items() if name != "predict"}
                    self.assertEqual(report, shared, f"rank {rank} of {processes}")
                for name in ("best.json", "final.json"):
                    self.assertEqual((folder / name).read_bytes(), (self.folders / "alone" / name).read_bytes(), name)

    def test_a_saved_population_resumes_on_another_number_of_processes(self) -> None:
        folder = self.folders / "resumed"
        folder.mkdir()
        (folder / "final.json").write_bytes((self.folders / "alone" / "final.json").read_bytes())
        reports = self.run_workers(2, "resume", folder)
        expected = scenario.evaluated(GLEPopulation.load(folder / "final.json"))
        self.assertEqual([report["evaluate"] for report in reports], [expected, expected])
        self.assertEqual([report["networks"] for report in reports], [[0, 1, 2], [3, 4]])


class OneProcessTest(unittest.TestCase):
    """What a group of one process checks before training: the shapes of what it is given."""

    def setUp(self) -> None:
        self.group = ProcessGroup(0, 1, port=free_port())
        self.population = DistributedPopulation.from_widths(3, 2, (2, 3, 1), group=self.group, seed=1)

    def tearDown(self) -> None:
        self.group.close()

    def test_inputs_hold_one_entry_per_network(self) -> None:
        frames = [[[[0.0, 1.0]] * 2]] * 2
        with self.assertRaisesRegex(ValueError, r"inputs expects one entry per network: 3 for the whole population"):
            self.population.train(frames, frames, dt=1.0, tau_m=1.0, tau_r=1.0, eta=0.1)

    def test_a_process_needs_as_many_networks_as_its_share(self) -> None:
        networks = [MultilayerGLE.from_widths(2, (2, 3, 1), seed=0)] * 2
        with self.assertRaisesRegex(ValueError, "needs 3 networks, not 2"):
            DistributedPopulation(networks, group=self.group, count=3)

    def test_a_score_names_one_number_for_each_network_of_the_process(self) -> None:
        frames = [[[[0.0, 1.0]] * 2]] * 3
        targets = [[[[0.5]] * 2]] * 3
        with self.assertRaisesRegex(ValueError, "score must return one number for each"):
            self.population.fit(frames, targets, epochs=1, eta=0.1, validation=(frames, targets),
                                score=lambda population: [1.0], dt=1.0, tau_m=1.0, tau_r=1.0)


if __name__ == "__main__":
    unittest.main()
