"""A population of independent networks shared out among the processes of a group."""
from __future__ import annotations

from array import array
from contextlib import contextmanager, suppress
from ctypes import create_string_buffer
from itertools import chain
import json
from operator import index
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, overload

from elisa_learn import DeviceChunk, GLEPopulation, MultilayerGLE, PopulationFitting
from elisa_learn._workflow import _fit_history
from elisa_learn.networks._native_fit import _extras

from ._group import _MESSAGE_BYTES, GroupError
from ._population_library import population_library
from ._shards import owner_of, shard_bounds
from ._shared_fit import check_together, taken_together

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from typing import SupportsIndex

    from elisa_learn import FitHistory, HeldOutScore
    from elisa_learn.networks._dense_network import Fitted
    from typing_extensions import Buffer, Self, Unpack

    from ._group import ProcessGroup
    from ._types import (BetweenPasses, Checkpoint, EvaluationSettings, FilePath, FitPlan, FitSettings, LayerShape,
                         NetworkOptions, Packed, PopulationBlockSettings, PopulationFrames, PopulationMetrics,
                         PopulationSequences, PopulationStep, SequenceSettings, TrainingSettings)

    # Every network's inputs and targets.
    Lessons = tuple[PopulationFrames, PopulationFrames]

_Entry = TypeVar("_Entry")


@contextmanager
def _telling_all(group: ProcessGroup) -> Iterator[None]:
    """Tell the other processes, which wait in `_heard`, why this one fails."""
    try:
        yield
    except BaseException as error:
        with suppress(GroupError):
            group.all_gather_objects({"failed": f"{type(error).__name__}: {error}"})
        raise


def _heard(group: ProcessGroup, own: dict[str, Any]) -> list[dict[str, Any]]:
    """What every process says of itself, once none has failed."""
    told = group.all_gather_objects(own)
    for rank, other in enumerate(told):
        if "failed" in other:
            raise GroupError(f"rank {group.rank} of {group.size}: rank {rank} could not make its networks: "
                             f"{other['failed']}")
    return told


class DistributedPopulation(PopulationFitting):
    """A `GLEPopulation` whose networks are shared out among the processes of a group.

    Each process trains a run of neighbouring networks, those `networks`
    names, as a GLEPopulation of its own on its own device. The networks
    are independent, so the processes exchange nothing while they train;
    they exchange only what reports on every network.

    Calls that report on every network, such as `train`, `evaluate` and
    `fit`, return every network's values in the order of the whole
    population, on every process. `fit` therefore stops, keeps its best
    epoch and saves at the same epoch on every process, and a population
    trained by any number of processes on the CPU ends with the same bits as
    one trained by a single GLEPopulation.

    Inputs and targets hold one entry per network, as GLEPopulation takes
    them: either one for every network of the population, of which each
    process takes its own, or one for each network of this process alone.

    Every process must make the same calls in the same order, since most of
    them exchange something.
    """

    def __init__(self, networks: Iterable[MultilayerGLE], *, group: ProcessGroup, count: SupportsIndex,
                 device: str = "cpu") -> None:
        """`networks` are the CPU MultilayerGLEs of this process: those `shard_bounds(count, group.size,
        group.rank)` names of a population of `count`. Every process of `group` constructs its share
        together, and all agree on the population before it takes the networks over, as GLEPopulation does:
        using one of them afterwards says so. Give the population `network.copy()` to keep a network too."""
        owned = shard_bounds(count, group.size, group.rank)
        with _telling_all(group):
            population_library()
            members = tuple(networks)
            if len(members) != len(owned):
                raise ValueError(f"rank {group.rank} of {group.size} trains networks {owned.start} to {owned.stop - 1} "
                                 f"of {count}, so it needs {len(owned)} networks, not {len(members)}")
            own = {"count": index(count),
                   "layers": [(layer.batch, layer.inputs, layer.outputs, layer.activation, *_extras(layer))
                              for layer in members[0].layers]}
        described = _heard(group, own)
        if any(other != described[0] for other in described):
            raise ValueError("every process must build its share of one population, with the same number of networks, "
                             f"batch size, layer widths and kinds of layers; the processes described {described}")
        with _telling_all(group):
            self._adopt(GLEPopulation(members, device=device), group, owned, index(count))
        _heard(group, {})

    def _adopt(self, local: GLEPopulation, group: ProcessGroup, owned: range, count: int) -> None:
        """Take `local`, this process's networks `owned` of a population of `count`, as this population's share."""
        self._local, self._group, self._networks, self._count = local, group, owned, count
        self._shape: Sequence[LayerShape] = local._shape

    @classmethod
    def _of(cls, local: GLEPopulation, group: ProcessGroup, count: int) -> Self:
        """A population whose share on this process is `local`, whose shape the processes have agreed on already."""
        population = cls.__new__(cls)
        population._adopt(local, group, shard_bounds(count, group.size, group.rank), count)
        return population

    @classmethod
    def from_widths(cls, count: SupportsIndex, batch: SupportsIndex, widths: Iterable[SupportsIndex], *,
                    group: ProcessGroup, seed: int = 0, device: str = "cpu", **options: Unpack[NetworkOptions]) -> Self:
        """`count` networks built as `GLEPopulation.from_widths` builds them, network `n` from seed
        `seed + n * layers` on, each process building only its own."""
        count, widths = index(count), list(widths)
        layers = len(widths) - 1
        owned = shard_bounds(count, group.size, group.rank)
        return cls((MultilayerGLE.from_widths(batch, widths, seed=seed + network * layers, **options)
                    for network in owned), group=group, count=count, device=device)

    @classmethod
    def from_state_dicts(cls, checkpoints: Iterable[Checkpoint], *, group: ProcessGroup, device: str = "cpu") -> Self:
        """A population from every network's checkpoint, as `GLEPopulation.state_dicts` gives them; each process
        takes its own."""
        checkpoints = list(checkpoints)
        owned = shard_bounds(len(checkpoints), group.size, group.rank)
        return cls((MultilayerGLE.from_state_dict(checkpoints[network]) for network in owned), group=group,
                   count=len(checkpoints), device=device)

    @classmethod
    def load(cls, path: FilePath, *, group: ProcessGroup, device: str = "cpu") -> Self:
        """A population from a file that `save` or `GLEPopulation.save` wrote. Rank 0 reads it and sends it to the
        others, so only rank 0 needs to see the file."""
        text = Path(path).read_bytes() if group.is_root else None
        saved = json.loads(group.broadcast_bytes(text))
        if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("networks"), list):
            raise ValueError(f"{path} does not hold a population that GLEPopulation.save wrote")
        return cls.from_state_dicts(saved["networks"], group=group, device=device)

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        widths = (self._shape[0][1], *(outputs for _, _, outputs in self._shape))
        return (f"DistributedPopulation(networks={self._count}, batch={self._shape[0][0]}, widths={widths}, "
                f"rank={self._group.rank}, owned={self._networks.start}..{self._networks.stop - 1}, "
                f"device={self.device!r})")

    @property
    def group(self) -> ProcessGroup:
        return self._group

    @property
    def local(self) -> GLEPopulation:
        """This process's networks, as the GLEPopulation that trains them."""
        return self._local

    @property
    def networks(self) -> range:
        """The positions, in the whole population, of the networks this process trains."""
        return self._networks

    @property
    def device(self) -> str:
        return self._local.device

    @property
    def device_metrics(self) -> PopulationMetrics | None:
        """This process's GPU time for its last chunk or fit, each phase's where the call was `timed`, and its device memory, or None
        on the CPU."""
        return self._local.device_metrics

    def train(self, inputs: PopulationFrames | DeviceChunk, targets: PopulationFrames | DeviceChunk,
              **settings: Unpack[TrainingSettings]) -> tuple[float, ...]:
        """Train every network on its own chunk and return every network's loss, as `GLEPopulation.train` does."""
        with self._telling():
            own = self._local.train(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings)
        return tuple(self._gathered(own))

    def train_blocks(self, inputs: PopulationFrames, targets: PopulationFrames,
                     **settings: Unpack[PopulationBlockSettings]) -> tuple[float, ...]:
        """Train every network with exact credit over blocks and return every network's loss, as
        `GLEPopulation.train_blocks` does, on a GPU."""
        with self._telling():
            own = self._local.train_blocks(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings)
        return tuple(self._gathered(own))

    def train_sequences(self, inputs: PopulationSequences, targets: PopulationSequences,
                        **settings: Unpack[SequenceSettings]) -> tuple[tuple[float, ...], ...]:
        """Train every network on its own sequences and return, for each sequence, every network's loss, as
        `GLEPopulation.train_sequences` does, on a GPU."""
        with self._telling():
            own = self._local.train_sequences(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings)
        losses = self._gathered(chain.from_iterable(own), len(own))
        return tuple(tuple(losses[first:first + self._count]) for first in range(0, len(losses), self._count))

    def to_device(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[DeviceChunk, DeviceChunk]:
        """This process's networks' inputs and targets kept on its device, as `GLEPopulation.to_device` keeps them,
        for `train`."""
        return self._local.to_device(self._own(inputs, "inputs"), self._own(targets, "targets"))

    def evaluate(self, inputs: PopulationFrames, targets: PopulationFrames,
                 **settings: Unpack[EvaluationSettings]) -> tuple[float, ...]:
        """Every network's loss with learning off, as `GLEPopulation.evaluate` gives it."""
        with self._telling():
            own = self._local.evaluate(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings)
        return tuple(self._gathered(own))

    def predict(self, inputs: PopulationFrames, **settings: Unpack[EvaluationSettings]) -> list[memoryview[float]]:
        """The output rates of this process's networks, one view per network, as `GLEPopulation.predict` gives
        them. They stay on this process: rates are large, and a score needs only its own networks'."""
        return self._local.predict(self._own(inputs, "inputs"), **settings)

    def fit(self, inputs: PopulationFrames, targets: PopulationFrames, *, verbose: bool = False,
            **options: Unpack[FitSettings]) -> FitHistory[tuple[float, ...]]:
        """Train every network for several passes, as `GLEPopulation.fit` does, and return every network's losses.

        Every process takes the same decisions, since they all see every
        network's losses. `verbose` prints on rank 0 alone. A `score`
        function is called on every process with this population and
        returns one number for each of this process's networks, those
        `networks` names, for example from `predict`; the processes then
        share them. A `callback` sees every network's losses, and when it ends
        the fit on one process, the fit ends on all. If it raises on one, the
        others raise a GroupError.

        The library that `make population` builds takes the passes. It
        would not call a `train`, `evaluate` or other method of your own,
        so a population that has one is refused.
        """
        check_together(self, DistributedPopulation)
        return super().fit(inputs, targets, verbose=verbose,
                           **options)  # type: ignore[arg-type]  # `score` is called with this population alone

    def reset_state(self) -> None:
        """Start a new trajectory on every network, keeping the weights and biases."""
        self._local.reset_state()

    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None:
        """Scale layer `layer`'s learning rate in every network from now on, as `GLEPopulation.set_eta_scale`
        does."""
        self._local.set_eta_scale(layer, scale)

    def copy(self, *, device: str | None = None) -> Self:
        """An independent population with the same parameters and state, shared out alike, on `device` or this
        one's."""
        return type(self)._of(self._local.copy(device=device), self._group, self._count)

    def network(self, position: SupportsIndex, *, device: str = "cpu") -> MultilayerGLE:
        """Network `position` of the whole population, as a MultilayerGLE on every process. The process that trains
        it sends it to the others."""
        position = range(self._count)[position]
        owner = owner_of(position, self._count, self._group.size)
        checkpoint = (self._local.state_dicts()[position - self._networks.start]
                      if self._group.rank == owner else None)
        return MultilayerGLE.from_state_dict(self._group.broadcast_object(checkpoint, root=owner), device=device)

    def state_dicts(self) -> list[Checkpoint]:
        """The checkpoints of this process's networks, those `networks` names, as `GLEPopulation.state_dicts` gives
        them. `save` gathers every network's."""
        return self._local.state_dicts()

    def load_state_dicts(self, checkpoints: Iterable[Checkpoint]) -> None:
        """Take checkpoints of networks shaped like these: one for every network of the population, or one for
        each of this process's networks."""
        self._local.load_state_dicts(self._own(list(checkpoints), "checkpoints"))

    def save(self, path: FilePath) -> None:
        """Write every network's checkpoint to `path` as `GLEPopulation.save` writes them, so either class loads
        the file. Rank 0 writes it, replacing the file only once it is complete; every process returns once it
        is written."""
        gathered = self._group.gather_objects(self._local.state_dicts())
        if gathered is not None:
            target = Path(path)
            partial = target.with_name(target.name + ".partial")
            networks = [checkpoint for part in gathered for checkpoint in part]
            partial.write_text(json.dumps({"version": 1, "networks": networks}, allow_nan=False))
            os.replace(partial, target)
        self._group.barrier()

    def _sequences(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[list[Packed], list[Packed], int]:
        """This process's networks' packed inputs and targets and how many frames they hold, for `fit`."""
        return self._local._sequences(self._own(inputs, "inputs"), self._own(targets, "targets"))

    _library_observes = True

    def _native_fit(self, lessons: Lessons, sequences: tuple[Sequence[Packed], Sequence[Packed]], steps: int,
                    epochs: int, schedule: Callable[[int], float] | None, timing: tuple[float, float, float, float],
                    validation: Lessons | None, settings: PopulationStep, *, between: BetweenPasses,
                    **plan: Unpack[FitPlan]) -> FitHistory[tuple[float, ...]] | None:
        """The history of every pass, taken in one native call on each process, or None where Python has to take
        them on all."""
        def prepared() -> Callable[..., Fitted[tuple[float, ...]]] | None:
            if between.resume is not None:
                return None
            own = self._own(lessons[0], "inputs"), self._own(lessons[1], "targets")
            held = (None if validation is None
                    else (self._own(validation[0], "inputs"), self._own(validation[1], "targets")))
            return self._local._prepared_fit(own, sequences, steps, epochs, schedule, timing, held, settings,
                                             between=between, **plan)

        # The library brings the scores of all processes together.
        everyone, between.scores = between.scores, self._own_scores
        try:
            fitted = taken_together(self._group, self._count, prepared)
        finally:
            between.scores = everyone
        return None if fitted is None else _fit_history(fitted)

    def _prepared_score(self, score: HeldOutScore) -> HeldOutScore:
        """The score of this process's networks, checked for all networks."""
        super()._prepared_score(score)
        batch, width = self._shape[0][:2]
        return score.share(self._networks, batch, width, self._shape[-1][2])

    def _report(self, line: str) -> None:
        """Print on rank 0 alone."""
        if self._group.is_root:
            print(line)

    def _scores(self, score: Callable[[DistributedPopulation], Iterable[float]]) -> tuple[float, ...]:
        """Every network's score, from what `score` gives this process's networks."""
        with self._telling():
            local = self._own_scores(score)
        return tuple(self._gathered(local))

    def _own_scores(self, score: Callable[[DistributedPopulation], Iterable[float]]) -> tuple[float, ...]:
        local = tuple(map(float, score(self)))
        if len(local) != len(self._networks):
            raise ValueError(f"score must return one number for each of this process's {len(self._networks)} "
                             f"networks, not {len(local)}")
        return local

    def _gathered(self, values: Iterable[float], rows: int = 1) -> array[float]:
        """Every process's `values`, which hold `rows` times one per network of its own, in the order of the whole
        population."""
        everyone = array("d", bytes(8 * rows * self._count))
        self._told(rows, array("d", values), True, everyone)
        return everyone

    @contextmanager
    def _telling(self) -> Iterator[None]:
        """Tell the other processes where this one fails before it has any values, so that they do not wait for them."""
        try:
            yield
        except BaseException:
            with suppress(GroupError):
                self._told(0, array("d"), False, array("d"))
            raise

    def _told(self, rows: int, own: array[float], given: bool, everyone: array[float]) -> None:
        """One call of the library's `elisa_population_values`."""
        message = create_string_buffer(_MESSAGE_BYTES)
        status = self._group._lent(lambda rank, sockets, size, timeout: population_library().elisa_population_values(
            self._count, rows, *own.buffer_info(), given, *everyone.buffer_info(), rank, sockets, size, timeout, message, _MESSAGE_BYTES))
        if status:
            raise GroupError(self._group._described(message))

    @overload
    def _own(self, values: list[_Entry], name: str) -> Sequence[_Entry]: ...
    @overload
    def _own(self, values: Iterable[_Entry] | Buffer, name: str) -> Sequence[_Entry] | memoryview[Any]: ...
    @overload
    def _own(self, values: Iterable[_Entry] | Buffer | DeviceChunk, name: str
             ) -> Sequence[_Entry] | memoryview[Any] | DeviceChunk: ...
    def _own(self, values: Iterable[_Entry] | Buffer | DeviceChunk, name: str
             ) -> Sequence[_Entry] | memoryview[Any] | DeviceChunk:
        """This process's share of `values`, which hold one entry per network of the population or one per network
        of this process."""
        if isinstance(values, DeviceChunk):
            return values
        try:
            entries = memoryview(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            entries = (values if isinstance(values, (list, tuple))
                       else list(values))  # type: ignore[arg-type]  # what is no buffer is iterable
        count = len(entries)
        if count == self._count:
            return entries[self._networks.start:self._networks.stop]
        if count == len(self._networks):
            return entries
        raise ValueError(f"{name} expects one entry per network: {self._count} for the whole population, or "
                         f"{len(self._networks)} for networks {self._networks.start} to {self._networks.stop - 1}, "
                         f"which this process trains; received {count}")
