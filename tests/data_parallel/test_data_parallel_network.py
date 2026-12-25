"""A network that several processes train, each on its share of every batch, learns as one trained on the whole
batch in one process."""
from __future__ import annotations

from array import array
import json
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING, Any, ClassVar
import unittest
from unittest.mock import patch

from elisa_learn import DenseGLE, MultilayerGLE
from elisa_learn._library_binding import Cancellation
from elisa_learn.networks import BlockLearner, DenseNetwork
from elisa_le_distributed import DataParallelNetwork, GroupError, ProcessGroup, TrainingCancelled, _shared_blocks
from elisa_le_distributed._data_parallel import samples_of
from data_parallel import scenario
from harness import TESTS, TIMEOUT, block_device, free_port, in_threads, launched

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from elisa_learn import BlockPause

WORKER = TESTS / "data_parallel" / "worker.py"
DEVICE = block_device()
# How far, relative to the loss, a block's loss may lie from the one process's: the sums are rounded otherwise.
TOLERANCE = 1e-4


def reference(settings: str, calls: Sequence[int] = scenario.CALLS, first: int = 0, start: Path | None = None
              ) -> dict[str, list[float]]:
    """Each block's loss and each call's when one process trains on the whole batch, from scratch or from the
    checkpoint file `start`: a MultilayerGLE on this machine's GPU, or a group of one where it has none."""
    if DEVICE is not None:
        model = (MultilayerGLE.from_widths(scenario.BATCH, scenario.WIDTHS, device=DEVICE, seed=scenario.SEED,
                                           **scenario.OPTIONS)
                 if start is None else MultilayerGLE.load(start, device=DEVICE))
        return scenario.trained(model, settings, calls=calls, first=first)
    with ProcessGroup(0, 1, port=free_port()) as group:
        model = (DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED,
                                                 **scenario.OPTIONS)
                 if start is None else DataParallelNetwork.load(start, group=group))
        return scenario.trained(model, settings, calls=calls, first=first)


class ProcessorNetworkTest(unittest.TestCase):
    """Networks on the processor, which every machine has. The next class trains them on a GPU."""

    device = "cpu"

    @classmethod
    def setUpClass(cls) -> None:
        cls._folders = tempfile.TemporaryDirectory()
        cls.folders = Path(cls._folders.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._folders.cleanup()

    def folder(self, name: str) -> Path:
        folder = self.folders / name
        folder.mkdir()
        return folder

    def run_workers(self, processes: int, step: str, settings: str, folder: Path) -> list[dict[str, Any]]:
        finished = launched(processes, WORKER, step, settings, self.device, folder)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        return [json.loads((folder / f"{rank}.json").read_text()) for rank in range(processes)]

    def assert_close(self, found: Sequence[float], expected: Sequence[float], what: str) -> None:
        self.assertEqual(len(found), len(expected), what)
        for position, (value, wanted) in enumerate(zip(found, expected)):
            self.assertLessEqual(abs(value - wanted), TOLERANCE * abs(wanted),
                                 f"{what}, block {position}: {value} where one process found {wanted}")

    def test_every_process_count_learns_as_one_process_does(self) -> None:
        for settings in scenario.SETTINGS:
            expected = reference(settings)
            self.assertEqual(len(expected["blocks"]), 20)
            for processes in (1, 2, 4):
                with self.subTest(settings=settings, processes=processes):
                    reports = self.run_workers(processes, "train", settings, self.folder(f"{settings}-{processes}"))
                    self.assertEqual(len({report["parameters"] for report in reports}), 1,
                                     "every process holds the same parameters")
                    self.assertEqual([report["samples"] for report in reports],
                                     [[shares.start, shares.stop] for shares in
                                      (samples_of(scenario.BATCH, processes, rank) for rank in range(processes))])
                    for rank, report in enumerate(reports):
                        self.assert_close(report["blocks"], expected["blocks"], f"rank {rank} of {processes}")
                        self.assert_close(report["returned"], expected["returned"], f"rank {rank}'s calls")

    def test_repeated_runs_give_the_same_bits(self) -> None:
        runs = [self.folder(f"repeated-{run}") for run in range(2)]
        reports = [self.run_workers(2, "train", "momentum", folder) for folder in runs]
        self.assertEqual(reports[0], reports[1])
        self.assertEqual((runs[0] / "final.json").read_bytes(), (runs[1] / "final.json").read_bytes())

    def test_a_checkpoint_goes_on_as_if_training_had_not_stopped(self) -> None:
        for settings in scenario.SETTINGS:
            with self.subTest(settings=settings):
                folder = self.folder(f"checkpoint-{settings}")
                expected = self.run_workers(2, "native", settings, folder)
                resumed = self.run_workers(2, "checkpoint", settings, folder)
                for one, other in zip(expected, resumed):
                    self.assertEqual((one["returned"][1:], one["parameters"]), (other["returned"], other["parameters"]))
                other = self.run_workers(4, "checkpoint", settings, folder)[0]
                self.assert_close(other["returned"], expected[0]["returned"][1:], "four processes")

    def test_a_checkpoint_of_an_earlier_version_goes_on(self) -> None:
        """Two processes wrote it on the processor after the first call along the curvature. Then they reached this loss."""
        for processes in (1, 2, 3):
            with self.subTest(processes=processes):
                folder = self.folder(f"earlier-{processes}")
                shutil.copy(TESTS / "data_parallel" / "earlier_checkpoint.blocks", folder / "first.blocks")
                for report in self.run_workers(processes, "checkpoint", "gauss_newton", folder):
                    self.assert_close(report["returned"], [0.2566789109259844], f"{processes} processes")

    def test_a_saved_network_resumes_on_another_number_of_processes(self) -> None:
        trained = self.folder("saved")
        self.run_workers(4, "train", "momentum", trained)
        expected = reference("momentum", calls=scenario.CALLS[1:], first=scenario.CALLS[0],
                             start=trained / "first.json")
        for processes in (2, 3):
            with self.subTest(processes=processes):
                folder = self.folder(f"resumed-{processes}")
                shutil.copy(trained / "first.json", folder / "first.json")
                for rank, report in enumerate(self.run_workers(processes, "resume", "momentum", folder)):
                    self.assert_close(report["blocks"], expected["blocks"], f"rank {rank} of {processes}")


@unittest.skipUnless(DEVICE, "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DeviceNetworkTest(ProcessorNetworkTest):
    device = DEVICE or "cpu"

    def test_the_library_gives_the_bits_that_python_gives_also_with_a_hook(self) -> None:
        for settings in scenario.SETTINGS:
            with self.subTest(settings=settings):
                python, hooked, native = (self.run_workers(2, step, settings, self.folder(f"{step}-{settings}"))
                                          for step in ("python", "hooked", "native"))
                for one, *others in zip(python, hooked, native):
                    for other in others:
                        self.assertEqual((one["returned"], one["parameters"]), (other["returned"], other["parameters"]))


class ProcessorDescentTest(unittest.TestCase):
    """Networks that go on by another kind of descent, whose averages begin empty then."""

    device = "cpu"
    momentum: ClassVar[dict[str, Any]] = {"momentum": 0.9}
    adam: ClassVar[dict[str, Any]] = {"optimizer": "adam", "epsilon": 1e-4}
    timing: ClassVar[dict[str, Any]] = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}

    def whole(self, descents: Sequence[dict[str, Any]]) -> list[float]:
        """The loss of each call when one process learns from the whole batch on the processor."""
        network = DenseNetwork(scenario.BATCH, scenario.WIDTHS, ("tanh", "linear"), seed=scenario.SEED, optimizer="adam")
        learner, losses = BlockLearner(network, block=5), []
        for number, descent in enumerate(descents):
            frames = (array("f", (value for step in part for row in step for value in row))
                      for part in scenario.frames(20 * number, 20))
            rule = {"adam": False, **descent} if descent is self.momentum else {"adam": True, "momentum": 0.9, "second_decay": 0.999, "epsilon": 1e-4}
            losses.append(learner.train(*frames, rates=[0.01], **self.timing, **rule).losses[0])
        return losses

    def test_every_change_of_descent_goes_as_in_one_process(self) -> None:
        for processes in (1, 2):
            for names in (("momentum", "adam", "adam"), ("adam", "momentum", "momentum"), ("adam", "momentum", "adam")):
                with self.subTest(processes=processes, descents=names):
                    descents, port = [getattr(self, name) for name in names], free_port()

                    def run(rank: int, descents: Sequence[dict[str, Any]] = descents, port: int = port, size: int = processes
                            ) -> tuple[list[float], Any]:
                        with ProcessGroup(rank, size, port=port, timeout=TIMEOUT) as group:
                            network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED,
                                                                      device=self.device, **scenario.OPTIONS)
                            losses = [network.train_blocks(*scenario.frames(20 * number, 20), block=5, eta=0.01, **self.timing, **descent)
                                      for number, descent in enumerate(descents)]
                            return losses, network.state_dict()

                    found = in_threads(processes, run)
                    expected = self.whole(descents)
                    for losses, state in found:
                        for loss, wanted in zip(losses, expected, strict=True):
                            self.assertAlmostEqual(loss, wanted, delta=TOLERANCE * wanted)
                        self.assertEqual(state, found[0][1])
                        self.assertEqual(state.get("adam_steps", 0), {"momentum": 0, "adam": 8 if names[1] == "adam" else 4}[names[2]])

    def test_a_curvature_steps_as_it_does_in_a_network_made_from_the_state(self) -> None:
        curved: dict[str, Any] = {"optimizer": "gauss_newton", "eta": 0.4, "probe_every": 1, "trust": False}
        for processes in (1, 2):
            for first in (self.momentum, self.adam):
                with self.subTest(processes=processes, first=first):
                    port = free_port()

                    def run(rank: int, first: dict[str, Any] = first, port: int = port, size: int = processes) -> list[Any]:
                        with ProcessGroup(rank, size, port=port, timeout=TIMEOUT) as group:
                            used = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED,
                                                                   device=self.device, **scenario.OPTIONS)
                            used.train_blocks(*scenario.frames(0, 20), block=5, eta=0.01, **self.timing, **first)
                            made = DataParallelNetwork.from_state_dict(used.state_dict(), group=group, device=self.device)
                            return [(network.train_blocks(*scenario.frames(20, 20), block=5, boundary="zero", **self.timing, **curved),
                                     network.state_dict()) for network in (used, made)]

                    for used, made in in_threads(processes, run):
                        self.assertEqual(used, made)

    def test_every_process_hears_the_loss_of_the_whole_batch(self) -> None:
        (inputs, targets), timing = scenario.frames(0, 10), {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
        expected = MultilayerGLE.from_widths(scenario.BATCH, scenario.WIDTHS, seed=scenario.SEED, device=self.device,
                                             **scenario.OPTIONS).evaluate(inputs, targets, **timing)
        port = free_port()

        def run(rank: int) -> tuple[float, str, float]:
            with ProcessGroup(rank, 3, port=port, timeout=TIMEOUT) as group:
                network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED,
                                                          device=self.device, **scenario.OPTIONS)
                first = network.evaluate(inputs, targets, **timing)
                try:
                    network.evaluate(inputs, targets if rank != 1 else targets[:9], **timing)
                except (GroupError, ValueError) as error:
                    refused = f"{type(error).__name__}: {error}"
                return first, refused, network.evaluate(inputs, targets, **timing)

        heard = in_threads(3, run)
        for rank, (first, refused, again) in enumerate(heard):
            self.assertAlmostEqual(first, expected, delta=TOLERANCE * expected)
            self.assertEqual((first, again), (heard[0][0], heard[0][0]))
            self.assertRegex(refused, "^ValueError" if rank == 1 else "^GroupError.*another process found no value")


@unittest.skipUnless(DEVICE, "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DeviceDescentTest(ProcessorDescentTest):
    device = DEVICE or "cpu"


class ProcessorEndingTest(unittest.TestCase):
    """How a call of the library ends early, on every process of a group."""

    device = "cpu"

    def ended(self, options: Callable[[int], Mapping[str, object]],
              before: Callable[[DataParallelNetwork], object] | None = None, steps: int = 20) -> list[Any]:
        (inputs, targets), port = scenario.frames(0, steps), free_port()

        def run(rank: int) -> float:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group,
                                                          device=self.device, seed=scenario.SEED, **scenario.OPTIONS)
                if before is not None:
                    before(network)
                settings: dict[str, Any] = {**scenario.SETTINGS["momentum"], **options(rank)}
                try:
                    return network.train_blocks(inputs, targets, **settings)
                finally:
                    # The processes can still talk to each other.
                    if before is None:
                        group.barrier()

        return in_threads(2, run)

    def test_processes_with_different_settings_refuse_to_train(self) -> None:
        for outcome in self.ended(lambda rank: {"eta": 0.05 + 0.01 * rank}):
            self.assertIsInstance(outcome, GroupError)
            self.assertRegex(str(outcome), "different networks, settings or frames")

    def test_any_process_cancels_the_training_of_all(self) -> None:
        request = Cancellation()
        request.set()
        for outcome in self.ended(lambda rank: {"cancelled": request} if rank == 1 else {}):
            self.assertIsInstance(outcome, TrainingCancelled)
            self.assertEqual(outcome.steps, 0)

    def test_a_loss_that_explodes_ends_the_training_of_all(self) -> None:
        for outcome in self.ended(lambda _: {"eta": 1e30}):
            self.assertIsInstance(outcome, FloatingPointError)

    def test_a_loss_that_explodes_ends_the_training_of_one_process(self) -> None:
        (inputs, targets), settings = scenario.frames(0, 20), {**scenario.SETTINGS["momentum"], "eta": 1e30}
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=self.device, seed=scenario.SEED,
                                                      **scenario.OPTIONS)
            with self.assertRaisesRegex(FloatingPointError, "no longer finite"):
                network.train_blocks(inputs, targets, **settings)

    def test_a_lost_process_ends_the_training_of_the_others(self) -> None:
        lost, survivor = self.ended(lambda _: {}, before=lambda network: network.group.is_root and network.group.close())
        self.assertIsInstance(lost, GroupError)
        self.assertIsInstance(survivor, GroupError)

    def test_a_file_that_is_no_checkpoint_is_refused_by_all(self) -> None:
        with tempfile.NamedTemporaryFile() as file:
            file.write(b"ELBLOCK1 and nothing more")
            file.flush()
            with ProcessGroup(0, 1, port=free_port()) as group:
                network = DataParallelNetwork.from_widths(4, (2, 1), group=group, device=self.device)
                with self.assertRaisesRegex(ValueError, "not a whole checkpoint"):
                    network.resume(file.name)


@unittest.skipUnless(DEVICE, "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DeviceEndingTest(ProcessorEndingTest):
    device = DEVICE or "cpu"


class ProcessorTest(unittest.TestCase):
    """What only the processor's networks do, and what they refuse."""

    def network(self, group: ProcessGroup, device: str = "cpu", threads: int = 1) -> DataParallelNetwork:
        return DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED, device=device,
                                               threads=threads, **scenario.OPTIONS)

    def test_one_process_ends_in_the_bits_of_a_whole_training(self) -> None:
        inputs, targets = scenario.frames(0, 60)
        frames, wanted = (array("f", (value for step in part for row in step for value in row)) for part in (inputs, targets))
        whole = DenseNetwork(scenario.BATCH, scenario.WIDTHS, ("tanh", "linear"), seed=3, optimizer="momentum")
        BlockLearner(whole, block=5).train(frames, wanted, rates=[0.05], dt=0.1, tau_m=0.4, tau_r=0.3, momentum=0.5)
        for threads in (1, 2):
            with ProcessGroup(0, 1, port=free_port()) as group:
                network = self.network(group, threads=threads)
                network.train_blocks(inputs, targets, **scenario.SETTINGS["momentum"])
                for place, layer in enumerate(network.local.layers):
                    self.assertEqual(list(layer.weights), list(whole.part(place, "weights")))

    def test_the_layers_may_change_between_calls(self) -> None:
        inputs, targets = scenario.frames(0, 10)
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = self.network(group)
            network.train_blocks(inputs, targets, **scenario.SETTINGS["momentum"])
            network.set_eta_scale(0, 0.0)
            network.local.layers[1].bias[0] = 3.0
            frozen = list(network.local.layers[0].weights)
            network.train_blocks(inputs, targets, **scenario.SETTINGS["momentum"])
            self.assertEqual(list(network.local.layers[0].weights), frozen)
            self.assertAlmostEqual(network.local.layers[1].bias[0], 3.0, delta=2.0)

    def test_what_it_lacks_is_refused_with_the_reason(self) -> None:
        inputs, targets = scenario.frames(0, 10)
        plain = scenario.SETTINGS["momentum"]
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = self.network(group)
            before = network.state_dict()
            refused: tuple[tuple[dict[str, Any], type[Exception], str], ...] = (
                ({"matrix_precision": "half"}, ValueError, "single precision"),
                ({"tape_precision": "half"}, ValueError, "CUDA or ROCm"),
                ({"eta": float("nan")}, ValueError, "eta"),
                ({"unknown": 1}, TypeError, "does not know"))
            for options, error, reason in refused:
                settings: dict[str, Any] = {**plain, **options}
                with self.subTest(options=options), self.assertRaisesRegex(error, reason):
                    network.train_blocks(inputs, targets, **settings)
            with self.assertRaisesRegex(ValueError, "the same number of frames"):
                network.train_blocks(inputs, targets[:5], **plain)
            with patch.object(_shared_blocks, "_shared", side_effect=ImportError("build it with `make blocks`")), \
                    self.assertRaisesRegex(ImportError, "make blocks"):
                network.train_blocks(inputs, targets, before_step=scenario.unmoved, **plain)
            with self.assertRaisesRegex(ValueError, "threads"):
                self.network(group, threads=0)
            after = network.state_dict()
            self.assertEqual([layer["weights"] for layer in after["layers"]], [layer["weights"] for layer in before["layers"]])

    def test_one_process_that_cannot_train_ends_the_call_of_all(self) -> None:
        (inputs, targets), port = scenario.frames(0, 10), free_port()

        def run(rank: int) -> float:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                settings = dict(scenario.SETTINGS["momentum"], matrix_precision=("single", "half")[rank])
                try:
                    return self.network(group).train_blocks(inputs, targets, **settings)
                finally:
                    group.barrier()

        other, asked = in_threads(2, run)
        self.assertIsInstance(asked, ValueError)
        self.assertIsInstance(other, GroupError)
        self.assertRegex(str(other), "another process could not take its part")

    def test_frames_may_come_whole_or_as_a_process_s_own_in_any_form(self) -> None:
        """The inputs and the targets each in their own way, and nothing but this process's samples is read of a list."""
        given, port = scenario.frames(0, 10), free_port()

        def one_buffer(frames: list[list[list[float]]]) -> memoryview[float]:
            packed = array("f", [value for frame in frames for row in frame for value in row])
            return memoryview(packed).cast("B").cast("f", (len(frames), len(frames[0]), len(frames[0][0])))

        def run(rank: int) -> list[tuple[float, list[float]]]:
            own = samples_of(scenario.BATCH, 2, rank)

            def shared(frames: list[list[list[float]]]) -> list[list[list[float]]]:
                return [frame[own.start:own.stop] for frame in frames]

            def others_missing(frames: list[list[list[float]]]) -> list[list[Any]]:
                return [[row if place in own else None for place, row in enumerate(frame)] for frame in frames]

            def matrices(frames: list[list[list[float]]]) -> list[memoryview[float]]:
                return [memoryview(one_buffer([frame]).tobytes()).cast("f", (len(frame), len(frame[0]))) for frame in frames]

            forms: tuple[Callable[[list[list[list[float]]]], Any], ...] = (
                list, shared, others_missing, matrices, one_buffer, lambda frames: one_buffer(shared(frames)))
            found = []
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                for place, form in enumerate(forms):
                    for other in (form, forms[place - 1]):
                        network = self.network(group)
                        loss = network.train_blocks(form(given[0]), other(given[1]), **scenario.SETTINGS["momentum"])
                        found.append((loss, [value for layer in network.state_dict()["layers"] for value in layer["weights"]]))
            return found

        for outcome in in_threads(2, run):
            self.assertIsInstance(outcome, list)
            self.assertEqual(len(outcome), 12)
            for found in outcome:
                self.assertEqual(found, outcome[0])

    def test_a_hook_sees_and_replaces_the_whole_batch_s_gradient_on_the_processor(self) -> None:
        """Half of every gradient at one rate moves the network as the whole at half the rate."""
        (inputs, targets), port = scenario.frames(0, 10), free_port()
        plain = {**scenario.SETTINGS["momentum"], "momentum": 0.0, "eta": 0.05}

        def run(rank: int) -> tuple[list[float], list[float]]:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                hooked, slower = self.network(group), self.network(group)
                hooked.train_blocks(inputs, targets, before_step=scenario.halving, **plain)
                slower.train_blocks(inputs, targets, **{**plain, "eta": 0.025})
                one, other = ([value for layer in each.state_dict()["layers"] for value in layer["weights"]]
                              for each in (hooked, slower))
                return one, other

        for outcome in in_threads(2, run):
            self.assertIsInstance(outcome, tuple)
            for one, other in zip(*outcome):
                self.assertAlmostEqual(one, other, places=6)

    def test_a_hook_cannot_put_what_is_no_number_in_place(self) -> None:
        (inputs, targets), port = scenario.frames(0, 10), free_port()

        def spoils(pause: BlockPause) -> None:
            values = pause.gradient()
            values[-1] = float("nan")
            pause.set_gradient(values)

        def run(rank: int) -> float:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                try:
                    return self.network(group).train_blocks(inputs, targets, before_step=spoils if rank == 1 else None,
                                                            **scenario.SETTINGS["momentum"])
                finally:
                    group.barrier()

        other, own = in_threads(2, run)
        self.assertIsInstance(own, ValueError)
        self.assertIn("finite", str(own))
        self.assertIsInstance(other, GroupError)

    def test_an_exception_of_a_hook_ends_the_call_of_all(self) -> None:
        (inputs, targets), port = scenario.frames(0, 10), free_port()

        def leaves(pause: BlockPause) -> None:
            raise LookupError(pause.kind)

        def run(rank: int) -> float:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                try:
                    return self.network(group).train_blocks(inputs, targets, before_step=leaves if rank == 1 else None,
                                                            **scenario.SETTINGS["momentum"])
                finally:
                    group.barrier()

        other, own = in_threads(2, run)
        self.assertIsInstance(own, LookupError)
        self.assertIsInstance(other, GroupError)

    def test_a_group_does_not_mix_the_processor_with_a_gpu(self) -> None:
        port = free_port()

        def run(rank: int) -> DataParallelNetwork:
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                return self.network(group, device=("cpu", "metal")[rank])

        for outcome in in_threads(2, run):
            self.assertIsInstance(outcome, ValueError)
            self.assertRegex(str(outcome), r"on the processor or every one on a GPU.*rank 1 differs from rank 0")

    def test_the_device_is_the_one_asked_for_and_told(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group:
            self.assertEqual(self.network(group).device, "cpu")
            self.assertEqual(self.network(group, device="auto").device, DEVICE or "cpu")
            with patch("elisa_le_distributed._data_parallel.available_devices", return_value=("cpu",)):
                self.assertIn("device='cpu'", repr(self.network(group, device="auto")))
            with self.assertRaises(RuntimeError):
                self.network(group, device="rocm")


class OwnMethodsTest(unittest.TestCase):
    """What a caller puts in place of a method is called, or refused with what to do instead."""

    def test_a_group_with_sums_of_its_own_is_refused(self) -> None:
        class Summing(ProcessGroup):
            def all_reduce_sum_into(self, buffer: object, *, method: str = "auto") -> object:
                return super().all_reduce_sum_into(buffer, method=method)

        with Summing(0, 1, port=free_port()) as group, self.assertRaisesRegex(TypeError, "before_step"):
            DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED)

    def test_a_way_of_training_put_on_local_is_refused_or_called(self) -> None:
        """One process on a GPU leaves its calls to `local`. Otherwise the library trains, and would pass the method by."""
        inputs, targets = scenario.frames(0, 8)
        calls: list[int] = []
        with ProcessGroup(0, 1, port=free_port()) as group:
            for device in filter(None, ("cpu", DEVICE)):
                network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, seed=scenario.SEED,
                                                          device=device)
                method = network.local.train_blocks

                def counted(*lessons: object, _method: Callable[..., float] = method, **settings: object) -> float:
                    calls.append(1)
                    return _method(*lessons, **settings)

                network.local.train_blocks = counted  # type: ignore[method-assign]
                with self.subTest(device=device):
                    if device == "cpu":
                        with self.assertRaisesRegex(TypeError, "put it on the DataParallelNetwork"):
                            network.train_blocks(inputs, targets, block=4, eta=.05, dt=.1, tau_m=.4, tau_r=.3)
                    else:
                        network.train_blocks(inputs, targets, block=4, eta=.05, dt=.1, tau_m=.4, tau_r=.3)
                        self.assertTrue(calls)


class SharingTest(unittest.TestCase):
    """How a network and its batch are shared, which needs no GPU."""

    def shared(self, size: int, build: Callable[[ProcessGroup], object]) -> list[Any]:
        port = free_port()

        def run(rank: int) -> object:
            with ProcessGroup(rank, size, port=port, timeout=TIMEOUT) as group:
                return build(group)

        return in_threads(size, run)

    def test_the_samples_are_shared_in_runs_and_the_state_put_back_whole(self) -> None:
        whole = MultilayerGLE.from_widths(8, (2, 3, 1), seed=5, activation="tanh")
        outcomes = self.shared(3, lambda group: (lambda network: (list(network.samples), network.state_dict()))(
            DataParallelNetwork(whole, group=group)))
        self.assertEqual([samples for samples, _ in outcomes], [[0, 1, 2], [3, 4, 5], [6, 7]])
        self.assertTrue(all(checkpoint == whole.state_dict() for _, checkpoint in outcomes))

    def test_everything_that_a_network_learns_is_shared_out_and_put_back(self) -> None:
        """Time constants that learn keep traces of every sample, and feedback weights a slope."""
        layers = [DenseGLE(4, 2, 3, [[0.1, 0.2]] * 3, tau_m=[1.0] * 3, tau_r=[0.5] * 3, learns_time_constants=True),
                  DenseGLE(4, 3, 1, [[0.2] * 3], backward_weights=[[0.3]] * 3)]
        whole = MultilayerGLE(layers)
        for number, layer in enumerate(layers):
            for buffer in (layer.soma, layer.time_state, layer.error_slope):
                if buffer is not None:
                    buffer[:] = array("f", (number + place for place in range(len(buffer))))
        for checkpoint in self.shared(3, lambda group: DataParallelNetwork(whole, group=group).state_dict()):
            self.assertEqual(checkpoint, whole.state_dict())

    def test_every_process_starts_from_the_same_network(self) -> None:
        outcomes = self.shared(2, lambda group: DataParallelNetwork.from_widths(4, (2, 3, 1), group=group,
                                                                               seed=group.rank))
        for outcome in outcomes:
            self.assertIsInstance(outcome, ValueError)
            self.assertRegex(str(outcome), r"different networks.*rank 1 differs from rank 0")

    def test_a_batch_needs_a_sample_for_every_process(self) -> None:
        with self.assertRaisesRegex(ValueError, "a batch of 2 samples cannot be shared by 3 processes"):
            samples_of(2, 3, 0)

    @unittest.skipUnless(DEVICE, "the processor's blocks do not pause")
    def test_one_process_only_pauses_for_a_user_hook(self) -> None:
        settings = scenario.SETTINGS["momentum"]
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = DataParallelNetwork.from_widths(2, (2, 1), group=group, device=DEVICE or "cpu")
            with patch.object(MultilayerGLE, "train_blocks") as train:
                network.train_blocks([], [], **settings)
                self.assertIsNone(train.call_args.kwargs["before_step"])
                hook = scenario.unmoved
                network.train_blocks([], [], before_step=hook, **settings)
                self.assertIs(train.call_args.kwargs["before_step"], hook)

    def test_the_whole_batch_is_numbered_by_the_network_itself(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = DataParallelNetwork.from_widths(2, (2, 1), group=group)
            with self.assertRaisesRegex(TypeError, "first_sample is set by the DataParallelNetwork"):
                network.train_blocks([], [], first_sample=1,  # type: ignore[call-arg]  # which the call refuses
                                     **scenario.SETTINGS["momentum"])


if __name__ == "__main__":
    unittest.main()
