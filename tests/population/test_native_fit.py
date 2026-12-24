"""A fit that every process takes in one native call against the same fit in Python and in a single process."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from elisa_learn import GLEPopulation
from harness import TESTS, block_device, launched

from population import native_worker

WORKER = TESTS / "population" / "native_worker.py"
GPU = block_device()


class NativeFitTest(unittest.TestCase):
    def reports(self, case: str, processes: int, devices: str = "cpu") -> list[dict[str, Any]]:
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(processes, WORKER, case, folder, options=("--devices", devices))
            self.assertEqual(finished.returncode, 0, finished.stderr)
            return [json.loads((Path(folder) / f"{rank}.json").read_text()) for rank in range(processes)]

    def test_native_python_and_one_process_agree(self) -> None:
        alone = []
        for case in native_worker.CASES:
            population = GLEPopulation.from_widths(native_worker.COUNT, native_worker.BATCH, native_worker.WIDTHS, seed=5)
            settings = {**native_worker.TIMING, "epochs": 12, "eta": 0.05, **case}
            if settings.pop("held", False):
                settings["validation"] = native_worker.frames(3, 3), native_worker.frames(4, 2)
            history = population.fit(native_worker.frames(1, 3), native_worker.frames(2, 2), **settings)
            alone.append(json.loads(json.dumps([history, history.validation, history.scores, history.best_epoch,
                                                population.state_dicts()])))
        for processes in (1, 2, 3):
            reports = self.reports("alike", processes)
            for number, expected in enumerate(alone):
                with self.subTest(processes=processes, case=number):
                    cases = [report["cases"][number] for report in reports]
                    for case in cases:
                        self.assertEqual(case["calls"], [1, 0])
                        self.assertEqual(case["native"], case["python"])
                        self.assertEqual(case["native"][:4], expected[:4])
                    self.assertEqual([state for case in cases for state in case["native"][4]], expected[4])

    def test_what_comes_between_the_passes_leaves_them_in_one_call(self) -> None:
        alone = {}
        for name, how in native_worker.WATCHED.items():
            population = GLEPopulation.from_widths(native_worker.COUNT, native_worker.BATCH, native_worker.WIDTHS, seed=5)
            history = population.fit(native_worker.frames(1, 3), native_worker.frames(2, 2),
                                     **{**native_worker.TIMING, "epochs": 12, **native_worker.CASES[1],
                                        **how()})  # type: ignore[arg-type]  # a score sees either kind of population
            alone[name] = json.loads(json.dumps([history, history.validation, history.scores, history.best_epoch,
                                                 population.state_dicts()]))
        for processes in (1, 2, 3):
            reports = self.reports("watched", processes)
            for name, expected in alone.items():
                with self.subTest(processes=processes, between=name):
                    natives, pythons = ([report[name][place] for report in reports] for place in (0, 1))
                    self.assertEqual({fit["calls"] for fit in natives}, {1})
                    self.assertEqual({fit["calls"] for fit in pythons}, {0})
                    self.assertEqual({fit["file"] for fit in natives}, {fit["file"] for fit in pythons})
                    for native, python in zip(natives, pythons):
                        self.assertEqual(native["report"], python["report"])
                        self.assertEqual(native["report"][:4], expected[:4])
                    self.assertEqual([state for fit in natives for state in fit["report"][4]], expected[4])

    @unittest.skipUnless(GPU, "needs a GPU that the core library was built for")
    def test_networks_on_a_gpu_take_their_passes_in_one_call(self) -> None:
        for devices in (f"cpu,{GPU}", f"{GPU},{GPU}"):
            for name, *fits in zip(native_worker.WATCHED, *(report.values() for report in self.reports("watched", 2, devices))):
                with self.subTest(devices=devices, between=name):
                    for native, python in fits:
                        self.assertEqual((native["calls"], python["calls"]), (1, 0))
                        self.assertEqual(native["report"], python["report"])
                        self.assertEqual(native["file"], python["file"])

    def test_a_callback_of_one_process_ends_the_fit_of_all(self) -> None:
        for devices in ("cpu", *([f"cpu,{GPU}"] if GPU else [])):
            with self.subTest(devices=devices):
                first, second = self.reports("ended", 2, devices)
                for report in (first, second):
                    self.assertEqual(report["passes"], 4)
                    self.assertEqual(report["seen"], [native_worker.COUNT] * 4)
                    self.assertEqual(report["after"], native_worker.COUNT)
                self.assertEqual((first["error"], second["error"]), ("GroupError", "LookupError"))
                self.assertIn("another process withdrew", first["message"])

    def test_networks_of_different_ages_learn_as_in_one_process(self) -> None:
        population = GLEPopulation.from_state_dicts(native_worker.trained_apart())
        history = population.fit(native_worker.frames(1, 3), native_worker.frames(2, 2), **native_worker.TIMING, epochs=12,
                                 eta=0.01, optimizer="adam")
        expected = json.loads(json.dumps([history, history.validation, history.scores, history.best_epoch, population.state_dicts()]))
        for processes in (1, 2, 3):
            with self.subTest(processes=processes):
                reports = self.reports("aged", processes)
                for report in reports:
                    self.assertEqual(report["calls"], 1)
                    self.assertEqual(report["report"][:4], expected[:4])
                self.assertEqual([state for report in reports for state in report["report"][4]], expected[4])

    def test_networks_that_keep_different_moments_learn_as_in_one_process(self) -> None:
        population = GLEPopulation.from_state_dicts(native_worker.one_with_moments())
        history = population.fit(native_worker.frames(1, 3), native_worker.frames(2, 2), **native_worker.TIMING, epochs=12, eta=0.05)
        weights = [state["layers"][0]["weights"][0] for state in population.state_dicts()]
        for processes in (2, 3):
            with self.subTest(processes=processes):
                reports = self.reports("keeping", processes)
                for report in reports:
                    self.assertEqual((report["calls"], report["losses"]), (1, json.loads(json.dumps(history))))
                self.assertEqual([weight for report in reports for weight in report["weights"]], weights)

    def test_networks_of_two_kinds_are_refused_on_every_process(self) -> None:
        first, second = self.reports("mixed", 2)
        self.assertEqual([first["error"], second["error"]], ["ValueError", "GroupError"])
        for report in (first, second):
            self.assertIn("network 1, layer 0 is logistic, and that of network 0 tanh", report["message"])
            self.assertEqual(report["together"], [0, 1])

    def test_an_interrupted_process_ends_the_fit_of_all(self) -> None:
        first, second, third = self.reports("withdrawn", 3)
        self.assertEqual(second["error"], "KeyboardInterrupt")
        for other in (first, third):
            self.assertEqual(other["error"], "GroupError")
            self.assertIn("another process withdrew", other["message"])

    def test_different_plans_are_refused(self) -> None:
        for report in self.reports("different", 2):
            self.assertEqual(report["error"], "GroupError")
            self.assertIn("different plans", report["message"])

    def test_a_process_that_cannot_take_part_ends_the_fit_of_all(self) -> None:
        first, second = self.reports("refused", 2)
        for report in (first, second):
            self.assertEqual(report["together"], [0, 1])
            self.assertNotIn("a class without methods", report["said"])
            for own, name in (("a class of the caller's", "evaluate"), ("a group of the caller's", "all_gather_bytes")):
                kind, text = report["said"][own]
                self.assertEqual(kind, "TypeError")
                self.assertIn(f"own {name}", text)
        for name in ("train", "evaluate", "reset_state", "save", "state_dicts", "load_state_dicts"):
            with self.subTest(name=name):
                self.assertEqual(second["said"][name][0], "TypeError")
                self.assertIn(f"own {name}", second["said"][name][1])
                self.assertEqual(first["said"][name][0], "GroupError")
                self.assertIn("another process could not take its part", first["said"][name][1])

    def test_divergence_is_reported_alike(self) -> None:
        for report in self.reports("diverging", 2):
            self.assertEqual(len(report["messages"]), 3)
            self.assertEqual(len(set(report["messages"])), 1)


if __name__ == "__main__":
    unittest.main()
