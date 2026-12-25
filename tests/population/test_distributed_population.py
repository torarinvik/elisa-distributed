"""A population shared out among processes trains to the same bits as one trained in a single process."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE
from elisa_le_distributed import DistributedPopulation, GroupError, ProcessGroup, _population, _population_library
from elisa_le_distributed._population_library import population_library
from harness import TESTS, TIMEOUT, free_port, in_threads, launched
from population import scenario

if TYPE_CHECKING:
    from collections.abc import Callable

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


class FailingProcessTest(unittest.TestCase):
    """One process that cannot do its part tells the others, which would wait for it until their timeout."""

    def outcomes(self, work: Callable[[int, ProcessGroup], object]) -> list[Any]:
        port = free_port()

        def run(rank: int) -> object:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                return work(rank, group)

        return in_threads(2, run)

    def test_the_others_hear_of_it_and_the_group_goes_on(self) -> None:
        inputs, targets, timing = [[[[0.0, 1.0]] * 2]] * 3, [[[[0.5]] * 2]] * 3, {"dt": 1.0, "tau_m": 1.0, "tau_r": 1.0}

        def work(rank: int, group: ProcessGroup) -> tuple[list[str], tuple[float, ...]]:
            population = DistributedPopulation.from_widths(3, 2, (2, 3, 1), group=group, seed=1)
            refused = []
            for call in (partial(population.train, eta=0.1), population.evaluate):
                try:
                    call(inputs, targets if rank == 0 else targets[:1] * 2, **timing)
                except (GroupError, ValueError) as error:
                    refused.append(f"{type(error).__name__}: {error}")
            return refused, population.evaluate(inputs, targets, **timing)

        heard, told = self.outcomes(work)
        for text in heard[0]:
            self.assertRegex(text, "^GroupError: .*another process could not take its part")
        self.assertRegex(" ".join(told[0]), "^ValueError.* ValueError")
        self.assertEqual(heard[1], told[1])

    def test_networks_that_one_process_cannot_give_are_refused_by_all(self) -> None:
        def of_sizes(widths: tuple[int, int]) -> list[Any]:
            """Two processes with a network each, whose hidden layers are this wide, or none for a width of nought."""
            def work(rank: int, group: ProcessGroup) -> object:
                networks = [MultilayerGLE.from_widths(2, (2, widths[rank], 1), seed=0)] if widths[rank] else []
                return DistributedPopulation(networks, group=group, count=2)

            return self.outcomes(work)

        lacking, other = of_sizes((0, 3))
        self.assertIsInstance(lacking, ValueError)
        self.assertRegex(f"{type(other).__name__}: {other}", "^GroupError: .*rank 0 could not .* needs 1 networks, not 0")
        for outcome in of_sizes((3, 4)):
            self.assertRegex(f"{type(outcome).__name__}: {outcome}", "^ValueError: every process must build its share")

    def test_a_population_takes_the_networks_over_once_all_agree(self) -> None:
        def work(rank: int, group: ProcessGroup) -> tuple[bool, str, bool]:
            def made(hidden: int) -> MultilayerGLE:
                return MultilayerGLE.from_widths(2, (2, hidden, 1), seed=rank)

            kept, given = made(3 + rank), made(3)
            before = kept.state_dict(), given.state_dict()
            with self.assertRaisesRegex(ValueError, "every process must build its share"):
                DistributedPopulation([kept], group=group, count=2)
            population = DistributedPopulation([given], group=group, count=2)
            copies = [population.network(place).state_dict() for place in range(2)]
            try:
                given.state_dict()
            except RuntimeError as error:
                return kept.state_dict() == before[0], str(error), copies[rank] == before[1]
            return False, "the network can still be used", False

        for kept, refusal, copied in self.outcomes(work):
            self.assertTrue(kept)
            self.assertRegex(refusal, "this is network 0 of GLEPopulation.* now, which took it over")
            self.assertTrue(copied)

    def test_shares_of_different_kinds_are_refused_by_all(self) -> None:
        """Each process has networks of one kind, which one process with all of them would refuse too."""
        for name, other in {"logistic": {"activation": "logistic"}, "tau_m": {"tau_m": [2.0, 2.0]}}.items():
            def work(rank: int, group: ProcessGroup, options: dict[str, Any] = other) -> object:
                layer = DenseGLE(2, 1, 2, [[0.1], [0.2]], **{"activation": "tanh", **(options if rank else {})})
                return DistributedPopulation([MultilayerGLE([layer])], group=group, count=2)

            with self.subTest(other=name):
                for outcome in self.outcomes(work):
                    self.assertRegex(f"{type(outcome).__name__}: {outcome}", f"^ValueError: .* kinds of layers; .*'tanh'.*'{name}'")

    def test_a_missing_library_is_named_and_refused_by_all(self) -> None:
        self.addCleanup(population_library.cache_clear)
        population_library.cache_clear()
        with patch.object(_population_library, "library_path", lambda stem: Path(self.id(), stem)):
            with self.assertRaisesRegex(ImportError, "make population") as missing:
                population_library()
        with patch.object(_population, "population_library", side_effect=[None, missing.exception]):
            outcomes = self.outcomes(lambda _, group: DistributedPopulation.from_widths(3, 2, (2, 3, 1), group=group))
        self.assertEqual({type(outcome) for outcome in outcomes}, {GroupError, ImportError})
        for outcome in outcomes:
            self.assertRegex(str(outcome), "make population")


if __name__ == "__main__":
    unittest.main()
