"""One network trained by every process of a group, each on its share of every batch."""
from array import array
import hashlib
import json
from operator import index
import os
from pathlib import Path

from elisa_learn import MultilayerGLE
from elisa_learn._layers import _sequence_buffer
from elisa_learn._library_binding import Cancellation

from . import _shared_blocks
from ._shards import shard_bounds

# The parts of a layer's checkpoint that hold one row per sample of the batch, and what each row is as wide as.
_PER_SAMPLE = {"soma": "outputs", "error_state": "outputs", "rates": "outputs", "errors": "outputs",
               "error_slope": "outputs", "feedback": "inputs"}


def samples_of(batch, size, rank):
    """The samples of every batch that process `rank` of `size` trains on, as a range of their positions: a run of
    neighbouring samples, the first `batch % size` processes taking one more."""
    batch, size = index(batch), index(size)
    if size >= 1 and batch < size:
        raise ValueError(f"a batch of {batch} samples cannot be shared by {size} processes; each process needs at "
                         f"least one sample")
    return shard_bounds(batch, size, rank)


def _rows_of(checkpoint, samples):
    """`checkpoint`, of a network for a whole batch, cut down to the samples `samples` of that batch."""
    layers = []
    for layer in checkpoint["layers"]:
        part = dict(layer, batch=len(samples))
        for name, width in _PER_SAMPLE.items():
            if layer.get(name):
                part[name] = list(layer[name][samples.start * layer[width]:samples.stop * layer[width]])
        layers.append(part)
    return dict(checkpoint, layers=layers)


def _joined(checkpoints):
    """One checkpoint of the whole batch from the checkpoints of its shares, given in the order of their samples."""
    layers = []
    for position, layer in enumerate(checkpoints[0]["layers"]):
        parts = [checkpoint["layers"][position] for checkpoint in checkpoints]
        whole = dict(layer, batch=sum(part["batch"] for part in parts))
        for name in _PER_SAMPLE:
            if layer.get(name):
                whole[name] = [value for part in parts for value in part[name]]
        layers.append(whole)
    return dict(checkpoints[0], layers=layers)


def _fingerprint(checkpoint):
    return hashlib.sha256(json.dumps(checkpoint, sort_keys=True).encode()).hexdigest()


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
    """

    def __init__(self, network, *, group, device=None):
        """Train `network`, a MultilayerGLE whose batch is the whole batch, on every process of `group`. Every
        process passes the same network, for example one built from the same seed, and trains its share of it on
        `device`, the network's own by default."""
        checkpoint = network.state_dict()
        self._group, self._batch = group, checkpoint["layers"][0]["batch"]
        self._samples = samples_of(self._batch, group.size, group.rank)
        fingerprints = group.all_gather_objects(_fingerprint(checkpoint))
        differing = [rank for rank, fingerprint in enumerate(fingerprints) if fingerprint != fingerprints[0]]
        if differing:
            raise ValueError(f"every process must start from the same network, but ranks {differing} passed another "
                             f"than rank 0's")
        self._local = MultilayerGLE.from_state_dict(_rows_of(checkpoint, self._samples),
                                                    device=network.device if device is None else device)
        self._shared = _shared_blocks.SharedBlocks(group, self._local, self._batch, self._samples)

    @classmethod
    def from_widths(cls, batch, widths, *, group, seed=0, device="cpu", **options):
        """A network built as `MultilayerGLE.from_widths(batch, widths, seed=seed, **options)` builds it, for a
        whole batch of `batch` samples, trained on `device`."""
        return cls(MultilayerGLE.from_widths(batch, widths, seed=seed, **options), group=group, device=device)

    @classmethod
    def from_state_dict(cls, checkpoint, *, group, device="cpu"):
        """The network a whole-batch checkpoint holds, as `MultilayerGLE.state_dict` or `state_dict` gives it.
        The batch it was saved with is the whole batch, however many processes share it now."""
        return cls(MultilayerGLE.from_state_dict(checkpoint), group=group, device=device)

    @classmethod
    def load(cls, path, *, group, device="cpu"):
        """The network a file that `save` or `MultilayerGLE.save` wrote holds. Rank 0 reads it and sends it to the
        others, so only rank 0 needs to see the file."""
        text = Path(path).read_bytes() if group.is_root else None
        return cls.from_state_dict(json.loads(group.broadcast_bytes(text)), group=group, device=device)

    def __repr__(self):
        return (f"DataParallelNetwork(batch={self._batch}, samples={self._samples.start}..{self._samples.stop - 1}, "
                f"rank={self._group.rank}, device={self.device!r})")

    @property
    def group(self):
        return self._group

    @property
    def local(self):
        """This process's share of the network: a MultilayerGLE for its samples alone."""
        return self._local

    @property
    def samples(self):
        """The positions, in every batch, of the samples this process trains on."""
        return self._samples

    @property
    def batch(self):
        """How many samples a whole batch holds."""
        return self._batch

    @property
    def device(self):
        return self._local.device

    def train_blocks(self, inputs, targets, *, before_step=None, cancelled=None, **settings):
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

        `before_step`, where given on any process, is called with each
        block's `BlockPause`, which holds the whole batch's gradient and
        losses. Python then runs the blocks, as it does where the device
        does not keep the curvature.
        """
        for name in ("first_sample", "whole_batch"):
            if name in settings:
                raise TypeError(f"{name} is set by the DataParallelNetwork from this process's share of the batch")
        if before_step is not None and not callable(before_step):
            raise TypeError("before_step must be a function that takes a BlockPause")
        prepared = self._prepared(inputs, targets, settings) if before_step is None else None
        if _shared_blocks.taken_together(self._group, prepared is not None):
            return self._shared.train(*prepared, cancelled=Cancellation() if cancelled is None else cancelled)
        if cancelled is not None:
            raise ValueError("cancelled needs the library to take the blocks on every process")

        def paused(pause):
            self._exchanged(pause)
            if before_step is not None:
                before_step(pause)

        # A single process can use Learn's fused block when no user hook needs a pause.
        hook = before_step if self._group.size == 1 else paused
        return self._local.train_blocks(self._share(inputs, "inputs"), self._share(targets, "targets"),
                                        first_sample=self._samples.start, whole_batch=self._batch,
                                        before_step=hook, **settings)

    def _prepared(self, inputs, targets, settings):
        """What the library takes for a call: how, both kinds of frames and the number of steps. None where Python
        has to run the blocks, and where a mistake keeps this process from training, which Python then reports."""
        if not _shared_blocks.available():
            return None
        try:
            frames, wanted = self._frames(inputs, "inputs"), self._frames(targets, "targets")
            how = self._shared.prepared(settings)
        except (TypeError, ValueError, OverflowError, RuntimeError):
            return None
        steps = frames[1]
        return None if how is None or steps == 0 or wanted[1:] != frames[1:] else (how, frames[0], wanted[0], steps)

    def _frames(self, values, name):
        """`values` packed, how many frames they are and how many samples each has: the whole batch's or this
        process's."""
        layers = self._local._layers
        width = layers[0].inputs if name == "inputs" else layers[-1].outputs
        shape = getattr(values, "shape", None)
        if shape is None or len(shape) != 3:
            values = list(values)
            samples = len(values[0]) if values else 0
        else:
            samples = shape[1]
        if samples not in (self._batch, len(self._samples)):
            raise ValueError(f"{name} holds frames of {samples} samples")
        packed = _sequence_buffer(values, samples, width, name, borrow=True)
        return packed, len(packed) // (samples * width), samples

    def evaluate(self, inputs, targets, **settings):
        """The whole batch's loss with learning off, as `MultilayerGLE.evaluate` gives it."""
        loss = self._local.evaluate(self._share(inputs, "inputs"), self._share(targets, "targets"), **settings)
        return self._group.all_reduce_sum([loss * len(self._samples)])[0] / self._batch

    def reset_state(self):
        """Start a new trajectory on every sample, keeping the parameters."""
        self._local.reset_state()

    def set_eta_scale(self, layer, scale):
        """Scale layer `layer`'s learning rate from now on, as `MultilayerGLE.set_eta_scale` does; every process
        must scale alike."""
        self._local.set_eta_scale(layer, scale)

    def state_dict(self):
        """The whole network's checkpoint, as `MultilayerGLE.state_dict` gives it for the whole batch, with every
        sample's state in batch order, on every process."""
        return _joined(self._group.all_gather_objects(self._local.state_dict()))

    def network(self, *, device="cpu"):
        """The whole network as one MultilayerGLE for the whole batch, on every process."""
        return MultilayerGLE.from_state_dict(self.state_dict(), device=device)

    def save(self, path):
        """Write the whole network's checkpoint to `path` as `MultilayerGLE.save` writes it, so that either class
        loads the file, on any number of processes. Rank 0 writes it, replacing the file only once it is complete;
        every process returns once it is written."""
        gathered = self._group.gather_objects(self._local.state_dict())
        if self._group.is_root:
            target = Path(path)
            partial = target.with_name(target.name + ".partial")
            partial.write_text(json.dumps(_joined(gathered), allow_nan=False))
            os.replace(partial, target)
        self._group.barrier()

    def checkpoint(self, path):
        """Write everything the training carries from call to call to `path`: with the network its moments, its
        curvature and what the calibrated boundary has learned. Rank 0 writes the file, and every process returns
        once it is there. A C program can go on from it with `elisa_blocks_resume`."""
        self._shared.save(path)

    def resume(self, path):
        """Go on from a file that `checkpoint` wrote for a network of these layers and this batch, on any number of
        processes. Only rank 0 needs to see the file. With as many processes as before, training gives the same bits
        as if it had not stopped, unless the curvature needed more than the device's precision."""
        self._shared.resume(path)

    def _exchanged(self, pause):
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

    def _share(self, values, name):
        """This process's samples of every frame of `values`, which holds frames of the whole batch or of this
        process's samples alone."""
        if self._group.size == 1:
            return values
        start, stop = self._samples.start, self._samples.stop
        shape = getattr(values, "shape", None)
        if shape is not None and len(shape) == 3 and not isinstance(values, memoryview):
            if shape[1] == self._batch:
                return values[:, start:stop].copy()
            if shape[1] == len(self._samples):
                return values
        else:
            frames = values.tolist() if isinstance(values, memoryview) else list(values)
            if all(len(frame) == self._batch for frame in frames):
                return [frame[start:stop] for frame in frames]
            if all(len(frame) == len(self._samples) for frame in frames):
                return frames
        raise ValueError(f"{name} expects frames of the whole batch's {self._batch} samples, or of the "
                         f"{len(self._samples)} samples from {start} on that this process trains")
