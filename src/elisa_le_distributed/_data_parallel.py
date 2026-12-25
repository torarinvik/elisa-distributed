"""One network trained by every process of a group, each on its share of every batch."""
from __future__ import annotations

from array import array
import hashlib
import json
from operator import index
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final

from elisa_learn import MultilayerGLE, available_devices
from elisa_learn._callers import refuse_own
from elisa_learn._layers import _sequence_buffer
from elisa_learn._library_binding import Cancellation

from . import _shared_blocks
from ._group import GroupError, ProcessGroup
from ._shards import shard_bounds

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Literal, SupportsIndex

    from elisa_learn import BlockPause
    from typing_extensions import Self, TypeGuard, Unpack

    from ._types import (BatchArray, BlockSettings, Checkpoint, EvaluationSettings, FilePath, Frame, Frames, LayerState,
                         NetworkOptions, Packed)

    # What the library takes for a call: how it trains, the packed inputs and targets, and the number of steps.
    Prepared = tuple[tuple[_shared_blocks._Rule, _shared_blocks._Curvature, int], Packed, Packed, int]

# The parts of a layer's checkpoint that hold one row per sample of the batch, and what each row is as wide as.
_PER_SAMPLE: Final[dict[Literal["soma", "error_state", "rates", "errors", "error_slope", "feedback"],
                        Literal["inputs", "outputs"]]] = {
    "soma": "outputs", "error_state": "outputs", "rates": "outputs", "errors": "outputs", "error_slope": "outputs",
    "feedback": "inputs"}


def samples_of(batch: SupportsIndex, size: SupportsIndex, rank: SupportsIndex) -> range:
    """The samples of every batch that process `rank` of `size` trains on, as a range of their positions: a run of
    neighbouring samples, the first `batch % size` processes taking one more."""
    batch, size = index(batch), index(size)
    if size >= 1 and batch < size:
        raise ValueError(f"a batch of {batch} samples cannot be shared by {size} processes; each process needs at "
                         f"least one sample")
    return shard_bounds(batch, size, rank)


def _rows_of(checkpoint: Checkpoint, samples: range) -> Checkpoint:
    """`checkpoint`, of a network for a whole batch, cut down to the samples `samples` of that batch."""
    layers: list[LayerState] = []
    for layer in checkpoint["layers"]:
        part: LayerState = {**layer, "batch": len(samples)}
        for name, width in _PER_SAMPLE.items():
            if rows := layer.get(name):
                part[name] = list(rows[samples.start * layer[width]:samples.stop * layer[width]])
        layers.append(part)
    return {**checkpoint, "layers": layers}


def _joined(checkpoints: Sequence[Checkpoint]) -> Checkpoint:
    """One checkpoint of the whole batch from the checkpoints of its shares, given in the order of their samples."""
    layers: list[LayerState] = []
    for position, layer in enumerate(checkpoints[0]["layers"]):
        parts = [checkpoint["layers"][position] for checkpoint in checkpoints]
        whole: LayerState = {**layer, "batch": sum(part["batch"] for part in parts)}
        for name in _PER_SAMPLE:
            if layer.get(name):
                whole[name] = [value for part in parts
                               for value in part[name]]  # type: ignore[typeddict-item]  # each share has what the first has
        layers.append(whole)
    return {**checkpoints[0], "layers": layers}


def _chosen(device: str) -> str:
    """The device a name picks: for "auto" the first GPU that can train here, or else the processor."""
    return next((name for name in available_devices() if name != "cpu"), "cpu") if device == "auto" else device


def _fingerprint(checkpoint: Checkpoint) -> str:
    return hashlib.sha256(json.dumps(checkpoint, sort_keys=True).encode()).hexdigest()


def _is_batch_array(values: Frames) -> TypeGuard[BatchArray]:
    """Whether `values` is one array of frames that can be cut along its samples, which a memoryview cannot."""
    shape = getattr(values, "shape", None)
    return shape is not None and len(shape) == 3 and not isinstance(values, memoryview)


def _asked_for_sums(group: ProcessGroup) -> ProcessGroup:
    """`group`, unless it adds in a way of its own, which the library would not follow."""
    refuse_own(group, ProcessGroup, ("all_reduce_sum_into",),
               "a DataParallelNetwork adds gradients in the library, over the connections of a ProcessGroup, and "
               "before_step sees and may replace each sum")
    return group


class DataParallelNetwork:
    """One `MultilayerGLE` that every process of a group trains together, each on its share of every batch.

    Every process keeps the whole network's parameters, and its own
    samples' state: those `samples` names, a run of neighbouring samples of
    every batch. Block learning sums each block's gradient on every
    process's device; the processes then add their gradients, each weighted
    by its share of the batch, and what the calibrated boundary learned
    from its samples, and every process takes the same step. The
    parameters therefore stay the same bits on every process, and the
    network learns as one network that trains on the whole batch, up to
    the rounding of the sums.

    Inputs and targets hold frames of the whole batch, of which each
    process takes its own samples, or frames of this process's samples
    alone. Every process must make the same calls in the same order, since
    each exchanges something.

    `device` is "cpu", a GPU such as "metal", or "auto" for a GPU where this
    process has one and else the processor. The `device` property says which it
    became. A GPU that is asked for by name and missing is an error, never
    another device, and so is a group that mixes processors and GPUs, whose
    copies would drift apart by rounding. On the processor, each process trains with up to `threads`
    threads.
    """

    def __init__(self, network: MultilayerGLE, *, group: ProcessGroup, device: str | None = None,
                 threads: int = 1) -> None:
        """Train `network`, a MultilayerGLE whose batch is the whole batch, on every process of `group`. Every
        process passes the same network, for example one built from the same seed, and trains its share of it on
        `device`, the network's own by default."""
        _shared_blocks.check_threads(threads)
        checkpoint = network.state_dict()
        self._group, self._batch = _asked_for_sums(group), checkpoint["layers"][0]["batch"]
        self._samples = samples_of(self._batch, group.size, group.rank)
        fingerprints = group.all_gather_objects(_fingerprint(checkpoint))
        differing = [rank for rank, fingerprint in enumerate(fingerprints) if fingerprint != fingerprints[0]]
        if differing:
            raise ValueError(f"every process must start from the same network, but ranks {differing} passed another "
                             f"than rank 0's")
        device = network.device if device is None else _chosen(device)
        on_processor = [chosen == "cpu" for chosen in group.all_gather_objects(device)]
        if any(on_processor) and not all(on_processor):
            raise ValueError(f"every process must train on the processor or every one on a GPU, since the two round "
                             f"differently, but only ranks {[rank for rank, chosen in enumerate(on_processor) if chosen]} "
                             f"chose the processor")
        self._local = MultilayerGLE.from_state_dict(_rows_of(checkpoint, self._samples),
                                                    device=device)
        self._shared = _shared_blocks.SharedBlocks(
            group, self._local, self._batch, self._samples, threads)

    @classmethod
    def from_widths(cls, batch: SupportsIndex, widths: Iterable[SupportsIndex], *, group: ProcessGroup, seed: int = 0,
                    device: str = "cpu", threads: int = 1, **options: Unpack[NetworkOptions]) -> Self:
        """A network built as `MultilayerGLE.from_widths(batch, widths, seed=seed, **options)` builds it, for a
        whole batch of `batch` samples, trained on `device` with up to `threads` threads."""
        return cls(MultilayerGLE.from_widths(batch, widths, seed=seed, **options), group=group, device=device,
                   threads=threads)

    @classmethod
    def from_state_dict(cls, checkpoint: Checkpoint, *, group: ProcessGroup, device: str = "cpu",
                        threads: int = 1) -> Self:
        """The network a whole-batch checkpoint holds, as `MultilayerGLE.state_dict` or `state_dict` gives it.
        The batch it was saved with is the whole batch, however many processes share it now."""
        return cls(MultilayerGLE.from_state_dict(checkpoint), group=group, device=device, threads=threads)

    @classmethod
    def load(cls, path: FilePath, *, group: ProcessGroup, device: str = "cpu", threads: int = 1) -> Self:
        """The network a file that `save` or `MultilayerGLE.save` wrote holds. Rank 0 reads it and sends it to the
        others, so only rank 0 needs to see the file."""
        text = Path(path).read_bytes() if group.is_root else None
        return cls.from_state_dict(json.loads(group.broadcast_bytes(text)), group=group, device=device, threads=threads)

    def __repr__(self) -> str:
        return (f"DataParallelNetwork(batch={self._batch}, samples={self._samples.start}..{self._samples.stop - 1}, "
                f"rank={self._group.rank}, device={self.device!r})")

    @property
    def group(self) -> ProcessGroup:
        return self._group

    @property
    def local(self) -> MultilayerGLE:
        """This process's share of the network: a MultilayerGLE for its samples alone."""
        return self._local

    @property
    def samples(self) -> range:
        """The positions, in every batch, of the samples this process trains on."""
        return self._samples

    @property
    def batch(self) -> int:
        """How many samples a whole batch holds."""
        return self._batch

    @property
    def device(self) -> str:
        return self._local.device

    def train_blocks(self, inputs: Frames, targets: Frames, *, before_step: Callable[[BlockPause], None] | None = None,
                     cancelled: Cancellation | None = None, **settings: Unpack[BlockSettings]) -> float:
        """Train with exact credit over blocks, as `MultilayerGLE.train_blocks` does, and return the whole batch's
        loss.

        Each block's gradient, Gauss-Newton probe and trust-region replay is
        added across the processes before anything uses it. Each sample's
        probes draw the noise they would draw in the whole batch, so the call
        settles `first_sample` and `whole_batch` itself.

        `make blocks` builds the library that takes all blocks in one call.
        `cancelled`, an `elisa_learn._library_binding.Cancellation` that any
        thread may set, ends that call before its next block on every
        process, with a `TrainingCancelled`.

        `before_step`, on every process that passes one, is called with each
        block's `BlockPause`, which holds the whole batch's gradient and
        losses. What it replaces there must be the same on every process.
        An exception that it raises ends the call on all of them. Python
        runs the blocks where the GPU does not keep the curvature.
        """
        for name in ("first_sample", "whole_batch"):
            if name in settings:
                raise TypeError(f"{name} is set by the DataParallelNetwork from this process's share of the batch")
        if before_step is not None and not callable(before_step):
            raise TypeError("before_step must be a function that takes a BlockPause")
        # One process alone on a GPU pauses in Elisa Learn, where a hook also reaches the device's memory. A way of
        # training that a caller has given `local` is asked for each block.
        by_itself = self.device != "cpu" and (before_step is not None and self._group.size == 1
                                              or "train_blocks" in vars(self._local))
        # The library alone knows how to go on along a checkpoint's curvature, so it settles that before anyone trains.
        prepared, mistake = ((None, None) if by_itself and not self._shared.awaits_curvature
                             else self._prepared(inputs, targets, settings))
        way = self._way(prepared is not None, by_itself, mistake)
        ways = _shared_blocks.ways(self._group, way)
        if _shared_blocks.UNABLE in ways:
            raise self._unable(way, ways, mistake)
        if prepared is not None and set(ways) == {_shared_blocks.LIBRARY}:
            return self._shared.train(*prepared, cancelled=Cancellation() if cancelled is None else cancelled,
                                      before_step=before_step)
        if cancelled is not None:
            raise ValueError("cancelled needs the library to take the blocks on every process")

        def paused(pause: BlockPause) -> None:
            self._exchanged(pause)
            if before_step is not None:
                before_step(pause)

        # A single process can use Learn's fused block when no user hook needs a pause.
        hook = before_step if self._group.size == 1 else paused
        return self._local.train_blocks(self._share(inputs, "inputs"), self._share(targets, "targets"),
                                        first_sample=self._samples.start, whole_batch=self._batch,
                                        before_step=hook, **settings)

    def _way(self, prepared: bool, by_itself: bool, mistake: Exception | None) -> bytes:
        """How this process can take a call."""
        if prepared:
            return _shared_blocks.PYTHON if by_itself else _shared_blocks.LIBRARY
        unable = self.device == "cpu" or isinstance(mistake, _shared_blocks.CurvatureLost)
        return _shared_blocks.UNABLE if unable else _shared_blocks.PYTHON

    def _prepared(self, inputs: Frames, targets: Frames, settings: Mapping[str, object]
                  ) -> tuple[Prepared | None, Exception | None]:
        """What the library takes for a call, or None, and the mistake that kept this process from it, or None. What
        the library takes is how, both kinds of frames and the number of steps."""
        if self.device == "cpu" and "train_blocks" in vars(self._local):
            return None, TypeError("on the processor the library trains the network and would not call the train_blocks "
                                   "that was put on `local`: put it on the DataParallelNetwork instead")
        if not _shared_blocks.available():
            return None, ImportError("training on the processor needs the library of shared blocks: build it with "
                                     "`make blocks`")
        try:
            frames, wanted = self._frames(inputs, "inputs"), self._frames(targets, "targets")
            if frames[1] == 0 or wanted[1] != frames[1]:
                raise ValueError("inputs and targets must hold the same number of frames, and at least one")
            how = self._shared.prepared(settings)
        except (TypeError, ValueError, OverflowError, RuntimeError, ImportError) as mistake:
            return None, mistake
        return (None if how is None else (how, frames[0], wanted[0], frames[1])), None

    def _unable(self, way: bytes, ways: list[bytes], mistake: Exception | None) -> Exception:
        """Why a process on the processor cannot take a call, for this process to raise."""
        if way != _shared_blocks.UNABLE:
            ranks = [rank for rank, found in enumerate(ways) if found == _shared_blocks.UNABLE]
            return GroupError(f"ranks {ranks} train on the processor and could not take this call")
        return mistake or TypeError("train_blocks was given settings that it does not know, or lacks some that it needs")

    def _frames(self, values: Frames, name: Literal["inputs", "targets"]
                ) -> tuple[Packed, int]:
        """`values` packed and how many frames they are. Of single frames only this process's samples are packed. One
        buffer with the whole batch's is lent as it is, and the library takes this process's from it."""
        layers = self._local._layers
        width = layers[0].inputs if name == "inputs" else layers[-1].outputs
        shape = getattr(values, "shape", None)
        if shape is None or len(shape) != 3:
            steps: list[Frame] = list(values)  # type: ignore[arg-type]  # numbers of a flat memoryview have no len()
            values, samples = steps, len(steps[0]) if steps else 0
            if samples == self._batch:
                values, samples = self._share(steps, name), len(self._samples)
        else:
            samples = shape[1]
        if samples not in (self._batch, len(self._samples)):
            raise ValueError(f"{name} holds frames of {samples} samples")
        packed = _sequence_buffer(values, samples, width, name, borrow=True)
        return packed, len(packed) // (samples * width)

    def evaluate(self, inputs: Frames, targets: Frames, **settings: Unpack[EvaluationSettings]) -> float:
        """The whole batch's loss with learning off, as `MultilayerGLE.evaluate` gives it."""
        try:
            loss = self._local.evaluate(self._share(inputs, "inputs"), self._share(targets, "targets"), **settings)
        except Exception:
            self._group._without_value()
            raise
        return self._group._mean(loss, len(self._samples))

    def reset_state(self) -> None:
        """Start a new trajectory on every sample, keeping the parameters."""
        self._local.reset_state()

    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None:
        """Scale layer `layer`'s learning rate from now on, as `MultilayerGLE.set_eta_scale` does; every process
        must scale alike."""
        self._local.set_eta_scale(layer, scale)

    def state_dict(self) -> Checkpoint:
        """The whole network's checkpoint, as `MultilayerGLE.state_dict` gives it for the whole batch, with every
        sample's state in batch order, on every process."""
        return _joined(self._group.all_gather_objects(self._local.state_dict()))

    def network(self, *, device: str = "cpu") -> MultilayerGLE:
        """The whole network as one MultilayerGLE for the whole batch, on every process."""
        return MultilayerGLE.from_state_dict(self.state_dict(), device=device)

    def save(self, path: FilePath) -> None:
        """Write the whole network's checkpoint to `path` as `MultilayerGLE.save` writes it, so that either class
        loads the file, on any number of processes. Rank 0 writes it, replacing the file only once it is complete;
        every process returns once it is written."""
        gathered = self._group.gather_objects(self._local.state_dict())
        if gathered is not None:
            target = Path(path)
            partial = target.with_name(target.name + ".partial")
            partial.write_text(json.dumps(_joined(gathered), allow_nan=False))
            os.replace(partial, target)
        self._group.barrier()

    def checkpoint(self, path: FilePath) -> None:
        """Write everything the training carries from call to call to `path`: with the network its moments, its
        curvature and what the calibrated boundary has learned. Rank 0 writes the file, and every process returns
        once it is there. A C program can go on from it with `elisa_blocks_resume`."""
        self._shared.save(path)

    def resume(self, path: FilePath) -> None:
        """Go on from a file that `checkpoint` wrote for a network of these layers and this batch, on any number of
        processes. Only rank 0 needs to see the file. With as many processes as before, training gives the same bits
        as if it had not stopped, unless the curvature needed more than the device's precision."""
        self._shared.resume(path)

    def _exchanged(self, pause: BlockPause) -> None:
        """Make the block paused as `pause` hold the whole batch's sums in place of this process's.

        Each process's gradient and loss are means over its own samples, so
        each is weighted by its number of samples before the processes add
        them, and the sums are divided by the whole batch. The calibrated
        boundary's running sums are sums over samples already: they are
        added as they are, kept whole on rank 0 and zero elsewhere, so that
        the next block's sums count the earlier blocks once, and every
        process fits the gains from the whole sums.
        """
        gradient = pause.gradient() if pause.kind != "replay" else array("f")
        calibration = pause.calibration() if pause.kind == "gradient" else array("f")
        loss = self._group._exchange_block(len(self._samples), self._batch, gradient, calibration, pause.losses[0])
        if gradient:
            pause.set_gradient(gradient)
        if calibration:
            pause.set_calibration(calibration)
        pause.losses = [loss]

    def _share(self, values: Frames, name: Literal["inputs", "targets"]) -> Frames:
        """This process's samples of every frame of `values`, which holds frames of the whole batch or of this
        process's samples alone."""
        if self._group.size == 1:
            return values
        start, stop = self._samples.start, self._samples.stop
        if _is_batch_array(values):
            if values.shape[1] == self._batch:
                return values[:, start:stop].copy()
            if values.shape[1] == len(self._samples):
                return values
        else:
            frames: list[Frame] = (values.tolist()  # type: ignore[assignment]  # nested, as the view has three dimensions
                                   if isinstance(values, memoryview) else list(values))
            if all(len(frame) == self._batch for frame in frames):
                return [frame[start:stop] for frame in frames]
            if all(len(frame) == len(self._samples) for frame in frames):
                return frames
        raise ValueError(f"{name} expects frames of the whole batch's {self._batch} samples, or of the "
                         f"{len(self._samples)} samples from {start} on that this process trains")
