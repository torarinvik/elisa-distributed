"""A network that several processes train, each on its share of every batch, learns as one trained on the whole
batch in one process."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from elisa_learn import MultilayerGLE
from elisa_learn._library_binding import Cancellation
from elisa_le_distributed import DataParallelNetwork, GroupError, ProcessGroup, TrainingCancelled
from elisa_le_distributed._data_parallel import samples_of
from data_parallel import scenario
from harness import TESTS, TIMEOUT, block_device, free_port, in_threads, launched

WORKER = TESTS / "data_parallel" / "worker.py"
DEVICE = block_device()
# How far, relative to the loss, a block's loss may lie from the one process's: the sums are rounded otherwise.
TOLERANCE = 1e-4


def reference(settings, calls=scenario.CALLS, first=0, start=None):
    """Each block's loss and each call's when one process trains on the whole batch, from scratch or from the
    checkpoint file `start`."""
    model = (MultilayerGLE.from_widths(scenario.BATCH, scenario.WIDTHS, device=DEVICE, **scenario.OPTIONS)
             if start is None else MultilayerGLE.load(start, device=DEVICE))
    return scenario.trained(model, settings, calls=calls, first=first)


@unittest.skipUnless(DEVICE, "block learning needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DataParallelNetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._folders = tempfile.TemporaryDirectory()
        cls.folders = Path(cls._folders.name)

    @classmethod
    def tearDownClass(cls):
        cls._folders.cleanup()

    def folder(self, name):
        folder = self.folders / name
        folder.mkdir()
        return folder

    def run_workers(self, processes, step, settings, folder):
        finished = launched(processes, WORKER, step, settings, DEVICE, folder)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        return [json.loads((folder / f"{rank}.json").read_text()) for rank in range(processes)]

    def assert_close(self, found, expected, what):
        self.assertEqual(len(found), len(expected), what)
        for position, (value, wanted) in enumerate(zip(found, expected)):
            self.assertLessEqual(abs(value - wanted), TOLERANCE * abs(wanted),
                                 f"{what}, block {position}: {value} where one process found {wanted}")

    def test_every_process_count_learns_as_one_process_does(self):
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

    def test_repeated_runs_give_the_same_bits(self):
        runs = [self.folder(f"repeated-{run}") for run in range(2)]
        reports = [self.run_workers(2, "train", "momentum", folder) for folder in runs]
        self.assertEqual(reports[0], reports[1])
        self.assertEqual((runs[0] / "final.json").read_bytes(), (runs[1] / "final.json").read_bytes())

    def test_the_library_gives_the_bits_that_python_gives(self):
        for settings in scenario.SETTINGS:
            with self.subTest(settings=settings):
                python, native = (self.run_workers(2, step, settings, self.folder(f"{step}-{settings}"))
                                  for step in ("hooked", "native"))
                for one, other in zip(python, native):
                    self.assertEqual((one["returned"], one["parameters"]), (other["returned"], other["parameters"]))

    def test_a_checkpoint_goes_on_as_if_training_had_not_stopped(self):
        for settings in scenario.SETTINGS:
            with self.subTest(settings=settings):
                folder = self.folder(f"checkpoint-{settings}")
                expected = self.run_workers(2, "native", settings, folder)
                resumed = self.run_workers(2, "checkpoint", settings, folder)
                for one, other in zip(expected, resumed):
                    self.assertEqual((one["returned"][1:], one["parameters"]), (other["returned"], other["parameters"]))
                other = self.run_workers(4, "checkpoint", settings, folder)[0]
                self.assert_close(other["returned"], expected[0]["returned"][1:], "four processes")

    def test_a_saved_network_resumes_on_another_number_of_processes(self):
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


@unittest.skipUnless(DEVICE, "block learning needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class EndingTest(unittest.TestCase):
    """How a call of the library ends early, on every process of a group."""

    def ended(self, options, before=None, steps=20):
        (inputs, targets), port = scenario.frames(0, steps), free_port()

        def run(rank):
            with ProcessGroup(rank, 2, port=port, timeout=TIMEOUT) as group:
                network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=DEVICE,
                                                          **scenario.OPTIONS)
                if before is not None:
                    before(network)
                settings = {**scenario.SETTINGS["momentum"], **options(rank)}
                try:
                    return network.train_blocks(inputs, targets, **settings)
                finally:
                    # The processes can still talk to each other.
                    if before is None:
                        group.barrier()

        return in_threads(2, run)

    def test_processes_with_different_settings_refuse_to_train(self):
        for outcome in self.ended(lambda rank: {"eta": 0.05 + 0.01 * rank}):
            self.assertIsInstance(outcome, GroupError)
            self.assertRegex(str(outcome), "different networks, settings or frames")

    def test_any_process_cancels_the_training_of_all(self):
        request = Cancellation()
        request.set()
        for outcome in self.ended(lambda rank: {"cancelled": request} if rank == 1 else {}):
            self.assertIsInstance(outcome, TrainingCancelled)
            self.assertEqual(outcome.steps, 0)

    def test_a_loss_that_explodes_ends_the_training_of_all(self):
        for outcome in self.ended(lambda _: {"eta": 1e30}):
            self.assertIsInstance(outcome, FloatingPointError)

    def test_a_lost_process_ends_the_training_of_the_others(self):
        lost, survivor = self.ended(lambda _: {}, before=lambda network: network.group.is_root and network.group.close())
        self.assertIsInstance(lost, GroupError)
        self.assertIsInstance(survivor, GroupError)

    def test_a_file_that_is_no_checkpoint_is_refused_by_all(self):
        with tempfile.NamedTemporaryFile() as file:
            file.write(b"ELBLOCK1 and nothing more")
            file.flush()
            with ProcessGroup(0, 1, port=free_port()) as group:
                network = DataParallelNetwork.from_widths(4, (2, 1), group=group, device=DEVICE)
                with self.assertRaisesRegex(ValueError, "not a whole checkpoint"):
                    network.resume(file.name)


class SharingTest(unittest.TestCase):
    """How a network and its batch are shared, which needs no GPU."""

    def shared(self, size, build):
        port = free_port()

        def run(rank):
            with ProcessGroup(rank, size, port=port, timeout=TIMEOUT) as group:
                return build(group)

        return in_threads(size, run)

    def test_the_samples_are_shared_in_runs_and_the_state_put_back_whole(self):
        whole = MultilayerGLE.from_widths(8, (2, 3, 1), seed=5, activation="tanh")
        outcomes = self.shared(3, lambda group: (lambda network: (list(network.samples), network.state_dict()))(
            DataParallelNetwork(whole, group=group)))
        self.assertEqual([samples for samples, _ in outcomes], [[0, 1, 2], [3, 4, 5], [6, 7]])
        self.assertTrue(all(checkpoint == whole.state_dict() for _, checkpoint in outcomes))

    def test_every_process_starts_from_the_same_network(self):
        outcomes = self.shared(2, lambda group: DataParallelNetwork.from_widths(4, (2, 3, 1), group=group,
                                                                               seed=group.rank))
        for outcome in outcomes:
            self.assertIsInstance(outcome, ValueError)
            self.assertRegex(str(outcome), r"every process must start from the same network, but ranks \[1\]")

    def test_a_batch_needs_a_sample_for_every_process(self):
        with self.assertRaisesRegex(ValueError, "a batch of 2 samples cannot be shared by 3 processes"):
            samples_of(2, 3, 0)

    def test_one_process_only_pauses_for_a_user_hook(self):
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = DataParallelNetwork.from_widths(2, (2, 1), group=group)
            with patch.object(MultilayerGLE, "train_blocks") as train:
                network.train_blocks([], [])
                self.assertIsNone(train.call_args.kwargs["before_step"])
                hook = list().append
                network.train_blocks([], [], before_step=hook)
                self.assertIs(train.call_args.kwargs["before_step"], hook)

    def test_the_whole_batch_is_numbered_by_the_network_itself(self):
        with ProcessGroup(0, 1, port=free_port()) as group:
            network = DataParallelNetwork.from_widths(2, (2, 1), group=group)
            with self.assertRaisesRegex(TypeError, "first_sample is set by the DataParallelNetwork"):
                network.train_blocks([], [], first_sample=1)


if __name__ == "__main__":
    unittest.main()
