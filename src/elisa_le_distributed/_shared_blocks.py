"""The calls in which the processes of a group train one network over blocks together.

Elisa Learn's library does the training, and this package's own, as its partner, what happens between the processes.
"""

from __future__ import annotations

import ctypes
import os
import threading
from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, addressof, byref, c_double, c_float, c_int32, c_uint32, c_uint64, c_void_p
from functools import lru_cache
from inspect import Parameter, signature
from math import isfinite
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from elisa_learn._arguments import _step_parameters, _weight_keep
from elisa_learn._gpu_training._block_calls import _Watcher
from elisa_learn._gpu_training._blocks import (
    _block_plan,
    _details,
    _half_rates,
    _rule,
    _settings,
)
from elisa_learn._library_binding import Cancellation, explained, flag, library
from elisa_learn._library_calls import _NOTHING, choice, lend, whole
from elisa_learn._network import MultilayerGLE
from elisa_learn._owned import MOMENTS, _layout, at_home
from elisa_learn.networks._block_learner import BlockDetails, BlockPlan, SampleRange
from elisa_learn.networks._dense_network import NetworkError, Rule

from ._group import _MESSAGE_BYTES, GroupError
from ._shared_pause import Watcher, watcher
from ._transport_library import checked, library_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from ctypes import CDLL, c_int

    from elisa_learn import BlockPause

    from ._group import ProcessGroup
    from ._types import FilePath, Packed

_SHAPE, _CANCELLED, _STORAGE, _FORMAT, _SETTING, _DIVERGED, _PARTED, _RUNNING, _DEVICE = 1, 5, 6, 7, 11, 12, 13, 56, 64
# Where a network learns, which all processes must have alike.
_PROCESSOR, _GPU = 1, 2
_LARGEST_COUNT: Final = 2**32
_NOT_FINITE: Final = "the loss or the gradient is no longer finite; lower eta"
# How many numbers a block learner of Elisa Learn's counts by, and which of them these are.
_PROGRESS, _BLOCKS, _CONTINUES = 8, 0, 4
# What `train_blocks` takes besides its frames, and what each setting is where a call leaves it out.
_PARAMETERS: Final = {name: parameter.default for name, parameter in signature(MultilayerGLE.train_blocks).parameters.items()
                      if parameter.kind is Parameter.KEYWORD_ONLY}
# What the functions of Elisa Learn's binding take of them, in their order.
_ANY_BLOCK: Final = itemgetter("block", "boundary", "forgetting", "whiten", "whiten_cut", "whiten_band")
_CURVATURE: Final = itemgetter("optimizer", "damping", "curvature_decay", "trust", "probe_seed", "probe_every", "damping_floor",
                               "step_bound", "curvature_block", "invert_every")
_DESCENT: Final = itemgetter("optimizer", "momentum", "nesterov", "betas", "epsilon")
_ENDS: Final = CFUNCTYPE(c_int32, c_void_p, c_uint32)
_PAUSED: Final = CFUNCTYPE(c_int32, c_void_p, c_uint32, c_uint64, c_uint64, POINTER(c_float), c_uint64, POINTER(c_double), c_uint64)


class TrainingCancelled(RuntimeError):
    """A process cancelled the training between two blocks. The network has learned the first `steps` steps."""

    def __init__(self, steps: int) -> None:
        super().__init__(f"the training was cancelled after {steps} steps")
        self.steps = steps


class _Seat(Structure):
    """`ElisaBlockSeat`."""

    _fields_ = [("sockets", c_void_p), ("size", c_uint64), ("ring", c_void_p), ("rank", c_uint32), ("timeout", c_uint32)]


class _Partner(Structure):
    """`ElisaLearnBlockPartner`."""

    _fields_ = [("context", c_void_p), ("ends", _ENDS), ("paused", _PAUSED)]


class Lessons(NamedTuple):
    """How a call trains, and this process's frames."""

    rule: Rule
    plan: BlockPlan
    details: BlockDetails
    inputs: Packed
    targets: Packed
    steps: int


@lru_cache(maxsize=1)
def _library() -> CDLL | None:
    """The library, or None where `make blocks` has not built it."""
    path = library_path("_blocks")
    return checked(path, "make blocks") if path.is_file() else None


@lru_cache(maxsize=None)
def _shared(name: str) -> Callable[..., int]:
    """A function of this package's library, for arguments that `elisa_learn._library_calls` made."""
    native = _library()
    if native is None:
        raise ImportError("this needs the library of shared blocks: build it with `make blocks`")
    return native[name]


@lru_cache(maxsize=None)
def _learn(name: str) -> Callable[..., int]:
    """The same of Elisa Learn's."""
    return library()[name]


def _done(status: int) -> None:
    """Raise what a status of Elisa Learn's library other than zero means."""
    if status:
        raise NetworkError(status, explained(status))


def _entry(name: str, kind: Any) -> Any:  # noqa: ANN401 - types of ctypes, which have no names of their own
    """This package's library's own function, to put in a structure."""
    return ctypes.cast(_shared(name), kind)  # type: ignore[arg-type]  # a function of ctypes


@lru_cache(maxsize=None)
def _counting(name: str) -> Callable[..., int]:
    """One of Elisa Learn's that answers how many there are."""
    function = library()[name]
    function.restype = c_uint64
    return function


def finished(work: Callable[[], int], cancelled: Cancellation) -> int:
    """What `work` returns. A signal such as Ctrl-C that raises in the main thread meanwhile sets `cancelled`."""
    if threading.current_thread() is not threading.main_thread():
        return work()
    results: list[int] = []
    thread = threading.Thread(target=lambda: results.append(work()), name="elisa-native-call")
    thread.start()
    try:
        thread.join()
    except BaseException:
        cancelled.set()
        thread.join()
        raise
    return results[0]


def finite(loss: float) -> float:
    """The loss of a training that did not diverge."""
    if not isfinite(loss):
        raise FloatingPointError(_NOT_FINITE)
    return loss


def check_threads(threads: int) -> int:
    """`threads`, where the processor can train with that many."""
    if type(threads) is not int or not 1 <= threads < _LARGEST_COUNT:
        raise ValueError("threads expects a positive number")
    return threads


class _Learning:
    """What a network on the processor goes on from in blocks, which Elisa Learn's library keeps under a number."""

    number = 0

    def __init__(self, shape: tuple[object, ...], counts: memoryview[int]) -> None:
        self.shape, found = shape, array("Q", (0,))
        _done(_learn("elisa_learn_block_learning_open")(*lend(counts), whole(1), *lend(found)))
        self.number = found[0]

    def __del__(self, _close: Callable[..., int] = _learn("elisa_learn_block_learning_close")) -> None:
        if self.number:
            _close(whole(self.number))

    def progress(self) -> array[int]:
        found = array("Q", bytes(8 * _PROGRESS))
        _done(_learn("elisa_learn_block_learning_read")(whole(self.number), *lend(found), *_NOTHING))
        return found


class SharedBlocks:
    """One process's share of a network that a group trains."""

    def __init__(self, group: ProcessGroup, network: MultilayerGLE, samples: range, device: str, threads: int) -> None:
        """Take these samples of a network for the whole batch, which lies here and is the caller's no longer."""
        self._group, self._batch, self._own, self._threads = group, network._layers[0].batch, samples, threads
        self._lock, self._kept = threading.Lock(), None
        self._message = array("B", bytes(_MESSAGE_BYTES))
        share = network if group.size == 1 else self._divided(network, choice(_PROCESSOR if device == "cpu" else _GPU))
        self._model = share if device == "cpu" else share.copy(device=device)
        # How often the curvature was last inverted, which a checkpoint counts by.
        self._invert_every = 1

    _kept: _Learning | None

    @property
    def model(self) -> MultilayerGLE:
        return self._model

    def _divided(self, network: MultilayerGLE, held_on: object) -> MultilayerGLE:
        """This process's samples of a network that every process passes alike."""
        share = network.with_batch(len(self._own))
        given = at_home(network)
        own = at_home(share, given.counts[MOMENTS])
        self._explain(self._called(lambda seat: _shared("elisa_blocks_divide")(
            byref(seat), held_on, *given.lent(), *own.lent(), *lend(self._message))))
        own.show_scales()
        return share

    def whole(self) -> MultilayerGLE:
        """The network for the whole batch, on the processor of every process."""
        if self._group.size == 1:
            return self._model.copy(device="cpu")
        network = self._model.with_batch(self._batch, device="cpu")
        counts, cells = self._network()
        found = at_home(network, counts[MOMENTS])
        self._explain(self._called(lambda seat: _shared("elisa_blocks_whole")(
            byref(seat), byref(self._range()), *lend(counts), *lend(cells), *found.lent(), *lend(self._message))))
        return network

    @property
    def _learning(self) -> _Learning:
        """What the processor goes on from, which begins anew for other layers."""
        home = at_home(self._model)
        if self._kept is None or self._kept.shape != home._shape:
            self._kept = _Learning(home._shape, home.counts)
        return self._kept

    def prepared(self, options: Mapping[str, object], inputs: Packed, targets: Packed, steps: int) -> Lessons:
        """A call with these options, checked, on frames of the whole batch or of this process's samples."""
        chosen: dict[str, Any] = {**_PARAMETERS, **options}
        if chosen.keys() != _PARAMETERS.keys() or Parameter.empty in chosen.values():
            raise TypeError("train_blocks was given settings that it does not know, or lacks some that it needs")
        model = self._model
        integration = _step_parameters(1, chosen["dt"], chosen["tau_m"], chosen["tau_r"], chosen["eta"])[1:]
        _weight_keep(integration[-1], chosen["weight_decay"])
        settings = _settings(*_ANY_BLOCK(chosen), integration[0], chosen["matrix_precision"],
                             (self._own.start, self._batch), _half_rates(chosen["tape_precision"]))
        if model._gpu is None and (settings["products"] or settings["rates"]):
            raise ValueError("the processor computes in single precision; half precision needs a GPU, and tape_precision "
                             "one of CUDA or ROCm")
        plan = _block_plan(settings, *_CURVATURE(chosen))
        details = _details(settings)
        self._explain(_learn("elisa_learn_blocks_check")(byref(plan), byref(details), c_double(integration[0]), whole(len(self._own)),
                                                         *lend(self._message)))
        rule = _rule(integration, chosen["weight_decay"], model, *_DESCENT(chosen))
        rule.threads = self._threads
        layers = model._layers
        return Lessons(rule, plan, details, self._cut(inputs, steps, layers[0].inputs),
                       self._cut(targets, steps, layers[-1].outputs), steps)

    def _cut(self, frames: Packed, steps: int, width: int) -> Packed:
        """This process's samples of the frames, which may be those already."""
        count = steps * len(self._own) * width
        if len(frames) == count:
            return frames
        own = array("f", bytes(4 * count))
        self._explain(_shared("elisa_blocks_frames")(*lend(frames), whole(width), byref(self._range()), *lend(own)))
        return own

    def train(self, lessons: Lessons | None, cancelled: Cancellation,
              before_step: Callable[[BlockPause], None] | None = None) -> float:
        """Train, and return the whole batch's loss. Without lessons this process only lets the others know that it cannot.

        `before_step` sees every block once the processes have added up what they found.
        """
        model, before = self._model, self._model._steps
        errors: list[BaseException] = []
        losses = array("d", bytes(8))
        device = self._lock if model._gpu is None else model._gpu._lock
        seen = None if before_step is None else watcher(before_step, self._group, device, len(self._own), errors)
        # One process has nobody to add anything up with.
        alone = self._group.size == 1 and seen is None

        def seated(seat: _Seat) -> int:
            if lessons is None:
                return self._joined(seat, None, None, array("Q", (0,)))
            with device:
                if alone:
                    return self._taught(lessons, None, losses, cancelled)
                context = array("Q", (0,))
                status = self._joined(seat, lessons, seen, context)
                if status:
                    return status
                partner = _Partner(context[0], _entry("elisa_blocks_ends", _ENDS), _entry("elisa_blocks_paused", _PAUSED))
                return _shared("elisa_blocks_leave")(whole(context[0]), c_int32(self._taught(lessons, partner, losses, cancelled)))

        # A hook runs on the caller's thread, where a signal such as Ctrl-C reaches it.
        status = self._called(seated, None if before_step is not None else cancelled)
        if model._gpu is None:
            model._block_learner.continues = bool(self._learning.progress()[_CONTINUES])
        if errors:
            raise errors[0]
        if status == _CANCELLED:
            raise TrainingCancelled(model._steps - before)
        self._explain(status)
        return losses[0]

    def _joined(self, seat: _Seat, lessons: Lessons | None, seen: Watcher | None, context: array[int]) -> int:
        """Meet the other processes, or tell them that this one has no lessons."""
        counts, divided, asked = array("Q"), 0, lessons or Lessons(Rule(), BlockPlan(), BlockDetails(), array("f"), array("f"), 0)
        gpu = self._model._gpu
        if lessons is not None:
            counts = self._counts()
            divided = self._learning.progress()[_BLOCKS] if gpu is None else gpu._report().blocks
        return _shared("elisa_blocks_join")(
            byref(seat), choice(_PROCESSOR if gpu is None else _GPU), *lend(counts), byref(asked.rule), byref(asked.plan),
            byref(asked.details), whole(asked.steps), *lend(array("d", (asked.rule.eta,))), whole(divided), None if seen is None else byref(seen), *lend(context),
            *lend(self._message))

    def _counts(self) -> memoryview[int]:
        gpu = self._model._gpu
        return at_home(self._model).counts if gpu is None else gpu.counts

    def _taught(self, lessons: Lessons, partner: _Partner | None, losses: array[float], cancelled: Cancellation) -> int:
        """Have Elisa Learn's library train this process's samples on their device."""
        gpu = self._model._gpu
        given = (byref(lessons.rule), byref(lessons.plan), byref(lessons.details), *lend(array("d", (lessons.rule.eta,))),
                 *lend(lessons.inputs), *lend(lessons.targets), *lend(losses))
        self._invert_every = max(1, lessons.plan.invert_every)
        if gpu is not None:
            name, seen = ("train", byref(_Watcher())) if partner is None else ("train_with", byref(partner))
            return _learn(f"elisa_learn_device_network_{name}")(whole(gpu._copy_number), *given, seen, *lend(self._message),
                                                                flag(cancelled))
        learning = self._learning
        _done(_learn("elisa_learn_block_learning_follow_on")(whole(learning.number), choice(self._model._block_learner.continues)))
        return _learn("elisa_learn_block_learning_train")(whole(learning.number), *at_home(self._model).lent(), *given,
                                                          None if partner is None else byref(partner), flag(cancelled))

    def save(self, path: FilePath) -> None:
        """Write a checkpoint of the whole training to `path`, from rank 0."""
        counts, cells = self._network()
        progress, values = self._learned()
        self._explain(self._called(lambda seat: _shared("elisa_blocks_keep")(
            byref(seat), byref(self._range()), *lend(counts), *lend(cells), *lend(progress), *lend(values),
            choice(self._invert_every), os.fsencode(path), *lend(self._message))))

    def resume(self, path: FilePath) -> None:
        """Go on from the checkpoint at `path`, which only rank 0 reads."""
        model, name, found = self._model, os.fsencode(path), array("Q", bytes(32))
        self._explain(self._called(lambda seat: _shared("elisa_blocks_saved")(name, *lend(found), byref(seat), *lend(self._message))))
        model._start_moments(("velocity", "second_moment")[:found[2]])
        # Of a file for other layers no process keeps anything. The numbers go into the network once all of them have theirs.
        counts, cells = (array(part.format, part) for part in self._network())
        plan = BlockPlan(1, 0, 1.0, 0.0, 1.0, curvature=found[3] > 0, probe_every=1, invert_every=1)
        count = _counting("elisa_learn_blocks_values")(*lend(counts), whole(1), byref(plan))
        progress, values = array("Q", bytes(8 * _PROGRESS)), array("d", bytes(8 * count))
        self._explain(self._called(lambda seat: _shared("elisa_blocks_go_on")(
            byref(seat), byref(self._range()), *lend(counts), *lend(cells), *lend(progress), *lend(values), name,
            *lend(self._message))))
        self._go_on(memoryview(counts), memoryview(cells), progress, values)

    def _go_on(self, counts: memoryview[int], cells: memoryview[float], progress: array[int], values: array[float]) -> None:
        """Take over a network's numbers and what its blocks go on from."""
        model, gpu = self._model, self._model._gpu
        if gpu is not None:
            gpu.take_over(counts, cells)
            with gpu._lock:
                gpu.refused(_learn("elisa_learn_device_network_learning_write")(whole(gpu._copy_number), *lend(progress), *lend(values),
                                                                       *lend(gpu._message)))
            for position, place in enumerate(_layout(*gpu.shape, counts[MOMENTS]).scales):
                model.set_eta_scale(position, cells[place])
            return
        home = at_home(model)
        home.counts[:], home._cells[:] = counts, cells
        home.show_scales()
        _done(_learn("elisa_learn_block_learning_write")(whole(self._learning.number), *home.lent(), *lend(progress), *lend(values)))
        model._block_learner.continues = bool(progress[_CONTINUES])

    def _network(self) -> tuple[memoryview[int], memoryview[float]]:
        """The library's counts and cells of the network, with all that it has learned."""
        gpu = self._model._gpu
        if gpu is not None:
            return gpu.brought_back()
        home = at_home(self._model)
        home.scaled()
        return home.counts, home._cells

    def _learned(self) -> tuple[array[int], array[float]]:
        """What the network's blocks go on from, as a block learner of Elisa Learn's has it."""
        gpu, progress = self._model._gpu, array("Q", bytes(8 * _PROGRESS))
        if gpu is not None:
            values = array("d", bytes(8 * _counting("elisa_learn_device_network_learning_values")(whole(gpu._copy_number))))
            with gpu._lock:
                gpu.refused(_learn("elisa_learn_device_network_learning_read")(whole(gpu._copy_number), *lend(progress), *lend(values),
                                                                         *lend(gpu._message)))
        else:
            number = whole(self._learning.number)
            values = array("d", bytes(8 * _counting("elisa_learn_block_learning_values")(number)))
            _done(_learn("elisa_learn_block_learning_read")(number, *lend(progress), *lend(values)))
        return progress, values

    def _range(self) -> SampleRange:
        return SampleRange(self._own.start, self._batch)

    def _called(self, work: Callable[[_Seat], int], cancelled: Cancellation | None = None) -> int:
        """What `work` returns for this process's seat in the group, on a thread of its own where a signal may cancel it."""

        def seated(rank: int, sockets: ctypes.Array[c_int], size: int, timeout: int) -> int:
            return work(_Seat(addressof(sockets), size, addressof(self._group._ring), rank, timeout))

        self._message[0] = 0
        return self._group._lent(seated) if cancelled is None else finished(lambda: self._group._lent(seated), cancelled)

    def _explain(self, status: int) -> None:
        """Raise what a status other than zero means to the caller of a network."""
        if not status:
            return
        text = self._message.tobytes().split(b"\0")[0].decode(errors="replace")
        raise {
            _SHAPE: ValueError("the frames, or the layers of the network, do not fit the call"),
            _SETTING: ValueError(text or explained(_SETTING)),
            _DIVERGED: FloatingPointError(_NOT_FINITE),
            _STORAGE: OSError("the checkpoint could not be read or written"),
            _FORMAT: ValueError("the file is not a whole checkpoint of this network and batch"),
            _RUNNING: RuntimeError("another call is still running on this network"),
            _PARTED: GroupError(f"rank {self._group.rank} of {self._group.size}: {text}"),
        }.get(status) or RuntimeError(text or explained(status))
