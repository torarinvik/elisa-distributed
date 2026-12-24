"""The library in which the processes of a group train one network over blocks together."""

from __future__ import annotations

import ctypes
import os
import threading
import warnings
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
)
from functools import lru_cache
from inspect import Parameter, signature
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Final

from elisa_learn._arguments import _step_parameters, _weight_keep
from elisa_learn._descent import _descent, _wanted_moments
from elisa_learn._gpu_training._blocks import (
    _CURVATURES,
    _block_plan,
    _check_learns_blocks,
    _samples,
    _settings,
    _tape_precision,
)
from elisa_learn._gpu_training._processor import ProcessorTraining
from elisa_learn._gpu_training._trainer import _ETA_SCALE_FIELD
from elisa_learn._library_binding import Cancellation, flag, lent
from elisa_learn._network import MultilayerGLE

from ._group import _MESSAGE_BYTES, GroupError
from ._shared_pause import Watcher, watcher
from ._transport_library import VIEW, checked, library_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from ctypes import CDLL, Array, c_char, c_int

    from elisa_learn import BlockPause
    from elisa_learn._gpu_training._gpu import GPUTraining
    from elisa_learn.networks._block_learner import BlockPlan
    from typing_extensions import Buffer

    from ._group import ProcessGroup
    from ._types import FilePath

    # A call of the library, given the network's device, the progress so far, the group's seat and room for a message.
    Work = Callable[[tuple[object, ...], "_Progress", "_Seat", Array[c_char]], int]

_SHAPE, _CANCELLED, _STORAGE, _FORMAT, _SETTING, _DIVERGED, _PARTED, _RUNNING, _DEVICE = 1, 5, 6, 7, 11, 12, 13, 56, 64
_LARGEST_COUNT: Final = 2**32
# Elisa Learn's counts of a network's blocks on a GPU: blocks and folds, steps kept and refused, whether the next block follows
# the last and whether the inverses are those of the factors; and the place of a curvature whose matrices the device has.
_BLOCKS, _FOLDS, _KEPT, _REFUSED, _CONTINUES, _INVERTED = range(6)
_ON_DEVICE = 1
# With a lower damping floor Elisa Learn leaves the curvature of a network on a GPU to the processor.
_GPU_FLOOR = 0.001
_ANEW = "begin the curvature anew in a network made from state_dict()"
# The names of a device's functions, in the order the library takes their addresses.
_ENTRIES: Final = ("run_blocks", "read_blocks", "write_blocks", "read", "write", "newton", "read_curvature",
                   "write_curvature", "invert_curvature")
# What `train_blocks` takes besides its frames, and what each setting is where a call leaves it out.
_PARAMETERS: Final = {name: parameter.default for name, parameter in signature(MultilayerGLE.train_blocks).parameters.items()
                      if parameter.kind is Parameter.KEYWORD_ONLY}

# What `_block_plan` takes besides the settings of any block, in its order.
_CURVATURE_SETTINGS: Final = itemgetter("optimizer", "damping", "curvature_decay", "trust", "probe_seed", "probe_every",
                                        "damping_floor", "step_bound", "curvature_block", "invert_every")

# How a process can take a call: in the library, block by block in Python, or not at all.
LIBRARY: Final = b"\1"
PYTHON: Final = b"\0"
UNABLE: Final = b"\2"


class TrainingCancelled(RuntimeError):
    """A process cancelled the training between two blocks. The network has learned the first `steps` steps."""

    def __init__(self, steps: int) -> None:
        super().__init__(f"the training was cancelled after {steps} steps")
        self.steps = steps


class _Device(Structure):
    _fields_ = [("trainer", c_void_p), *((name, c_void_p) for name in _ENTRIES)]


class _Rule(Structure):
    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum",
                                                "second_decay", "epsilon", "forgetting", "whiten", "whiten_cut",
                                                "whiten_band")),
                *((name, c_uint32) for name in ("nesterov", "adam", "calibrated", "products", "half_rates"))]
    momentum: float
    second_decay: float
    epsilon: float
    nesterov: int
    adam: int


class _Curvature(Structure):
    _fields_ = [*((name, c_double) for name in ("decay", "damping_floor", "step_bound")),
                *((name, c_uint32) for name in ("kind", "trust", "probe_every", "invert_every", "rows", "seed"))]
    kind: int
    invert_every: int


class _Plan(Structure):
    _fields_ = [(name, c_uint32) for name in ("steps", "length", "batch", "first_sample", "samples", "state")]


class _Progress(Structure):
    _fields_ = [("damping", c_double),
                *((name, c_uint64) for name in ("steps", "adam_steps", "curvature_blocks", "folds", "accepted",
                                                "rejected", "damping_changes", "inverted", "continues"))]
    damping: float
    steps: int
    adam_steps: int
    curvature_blocks: int
    folds: int
    accepted: int
    rejected: int
    damping_changes: int
    inverted: int
    continues: int


class _Seat(Structure):
    _fields_ = [("sockets", c_void_p), ("size", c_uint64), ("ring", c_void_p), ("rank", c_uint32),
                ("timeout", c_uint32)]


@lru_cache(maxsize=1)
def _library() -> CDLL | None:
    """The library, or None where `make blocks` has not built it."""
    path = library_path("_blocks")
    if not path.is_file():
        warnings.warn(f"{path.name} is missing, so Python runs the blocks of a shared network's training: build it "
                      "with `make blocks`", RuntimeWarning, stacklevel=2)
        return None
    native = checked(path, "make blocks")
    network = [POINTER(_Device), *VIEW, POINTER(_Plan)]
    signatures = {"train": [*network, POINTER(_Rule), POINTER(_Curvature), POINTER(_Progress), *VIEW, *VIEW, *VIEW,
                            POINTER(c_double), POINTER(c_uint32), POINTER(_Seat), *VIEW],
                  "train_watched": [*network, POINTER(_Rule), POINTER(_Curvature), POINTER(_Progress), *VIEW, *VIEW, *VIEW,
                                    POINTER(c_double), POINTER(Watcher), POINTER(c_uint32), POINTER(_Seat), *VIEW],
                  "save": [*network, POINTER(_Progress), c_char_p, POINTER(_Seat), *VIEW],
                  "resume": [*network, POINTER(_Progress), c_char_p, POINTER(_Seat), *VIEW],
                  "saved": [c_char_p, *VIEW, POINTER(_Seat), *VIEW]}
    for name, arguments in signatures.items():
        function = getattr(native, f"elisa_blocks_{name}")
        function.argtypes, function.restype = arguments, c_int32
    return native


def _built() -> CDLL:
    """The library, or an error that says how to build it."""
    library = _library()
    if library is None:
        raise ImportError("this needs the library of shared blocks: build it with `make blocks`")
    return library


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


def check_threads(threads: int) -> int:
    """`threads`, where the processor can train with that many."""
    if type(threads) is not int or not 1 <= threads < _LARGEST_COUNT:
        raise ValueError("threads expects a positive number")
    return threads


class CurvatureLost(ValueError):
    """A call would go on without the curvature that the network has, or leave it out of a checkpoint."""


class SharedBlocks:
    """One process's share of a network that a group trains, as the library sees it."""

    def __init__(self, group: ProcessGroup, model: MultilayerGLE, batch: int, samples: range, threads: int) -> None:
        self._group, self._model, self._batch, self._own, self._threads = group, model, batch, samples, threads
        # What trains a network whose device is the processor, from its first call on.
        self._processor: ProcessorTraining | None = None
        # What a checkpoint said of the curvature, until a step along it makes a place for that.
        self._resumed: _Progress | None = None
        # Whether that curvature is gone.
        self._lost = False
        # How far the processor's blocks have come, and what the first step along the curvature settled.
        self._reached = _Progress()
        self._settled: _Curvature | None = None

    @property
    def awaits_curvature(self) -> bool:
        """Whether a checkpoint brought a curvature to a GPU that no step has gone along yet, even if it is lost by now."""
        return self._resumed is not None or self._lost

    @property
    def _trainer(self) -> GPUTraining | ProcessorTraining:
        """What holds the network on its device: its GPU state, or the processor's trainer for its present layers."""
        if self._model._gpu is not None:
            return self._model._gpu
        if self._processor is None or not self._processor.fits(self._model):
            self._processor = ProcessorTraining(self._model, self._threads)
        return self._processor

    def prepared(self, options: Mapping[str, object]) -> tuple[_Rule, _Curvature, int] | None:
        """How the library takes a call with these options, or None where Python has to."""
        chosen: dict[str, Any] = {**_PARAMETERS, **options}
        if chosen.keys() != _PARAMETERS.keys() or Parameter.empty in chosen.values():
            return None
        model = self._model
        trainer = self._trainer
        _check_learns_blocks(trainer)
        _, dt, tau_m, tau_r, eta = _step_parameters(1, chosen["dt"], chosen["tau_m"], chosen["tau_r"], chosen["eta"])
        _weight_keep(eta, chosen["weight_decay"])
        shared = _settings(chosen["block"], chosen["boundary"], chosen["forgetting"], chosen["whiten"],
                           chosen["whiten_cut"], chosen["whiten_band"], dt, chosen["matrix_precision"],
                           _samples(self._own.start, self._batch, len(self._own)),
                           _tape_precision(chosen["tape_precision"], chosen["matrix_precision"], chosen["block"],
                                           trainer))
        if model._gpu is None and shared["products"]:
            raise ValueError('the processor takes its matrix products in single precision; matrix_precision="half" '
                             "needs a GPU")
        rule = _Rule(dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, weight_decay=chosen["weight_decay"],
                     forgetting=shared["forgetting"], whiten=shared["strength"], whiten_cut=shared["cut"],
                     whiten_band=shared["band"], calibrated=shared["boundary"], products=shared["products"],
                     half_rates=shared["rates"])
        plan = _block_plan(shared, *_CURVATURE_SETTINGS(chosen))
        if chosen["optimizer"] in _CURVATURES:
            curvature = self._curvature(plan)
            return None if curvature is None else (rule, curvature, shared["length"])
        momentum, nesterov, adam = _descent(chosen["optimizer"], chosen["momentum"], chosen["nesterov"], chosen["betas"],
                                            chosen["epsilon"], model._adam_steps)
        rule.momentum, rule.nesterov, rule.adam = momentum, nesterov, adam["stepping"]
        rule.second_decay, rule.epsilon = adam["second_decay"], adam["epsilon"]
        moments = _wanted_moments(momentum, adam)
        if self._resumed is not None and model._gpu is not None and not all(map(model._gpu.keeps, moments)):
            # The averages need a new trainer on the GPU, which does not have what the checkpoint brought.
            self._resumed, self._lost = None, True
        model._start_moments(moments)
        return rule, _Curvature(), shared["length"]

    def _curvature(self, plan: BlockPlan) -> _Curvature | None:
        """The settings of a step along the curvature, or None where its matrices are not kept on the device.

        The network keeps the settings of the first call that stepped along its curvature.
        """
        gpu, first = self._model._gpu, self._settled
        if self._lost:
            raise CurvatureLost("the checkpoint's curvature is lost, since the GPU made room for the averages of momentum or Adam "
                                f"before a step along it: train along it first after resume(), or {_ANEW}")
        if gpu is not None:
            # The first plan settles for good where the curvature is.
            if self._resumed is not None and plan.damping_floor < _GPU_FLOOR:
                raise CurvatureLost("the checkpoint's curvature is on the GPU, which divides by it only with a damping_floor of "
                                    f"{_GPU_FLOOR} or more: train with such a floor, or {_ANEW}")
            gpu.settle(plan)
            if gpu._report().curvature != _ON_DEVICE:
                if self._resumed is not None:
                    raise CurvatureLost(f"this GPU leaves the curvature to the processor, which has none of the checkpoint's: {_ANEW}")
                return None
        elif first is not None:
            plan.curvature_decay, plan.damping_floor, plan.step_bound = first.decay, first.damping_floor, first.step_bound
            plan.invert_every, plan.curvature_block = first.invert_every, first.rows
        elif not self._reached.folds:
            self._reached.damping = max(plan.damping, plan.damping_floor)
        self._settled = _Curvature(decay=plan.curvature_decay, damping_floor=plan.damping_floor, step_bound=plan.step_bound,
                                   kind=plan.curvature, trust=plan.trust, probe_every=plan.probe_every,
                                   invert_every=plan.invert_every, rows=plan.curvature_block, seed=plan.probe_seed)
        if gpu is not None and self._resumed is not None:
            resumed, self._resumed = self._resumed, None
            self._follow(gpu, resumed)
        return self._settled

    def train(self, how: tuple[_Rule, _Curvature, int], inputs: Buffer, targets: Buffer, steps: int,
              cancelled: Cancellation, before_step: Callable[[BlockPause], None] | None = None) -> float:
        """Train on `steps` steps of frames, of the whole batch or of this process's samples, and return their loss.

        `before_step` sees every block once the processes have added up what they found.
        """
        rule, curvature, length = how
        plan, before = self._plan(steps, length), self._model._steps
        # One process hands plain steps to its device all at once.
        at_once = self._group.size == 1 and not curvature.kind and before_step is None
        blocks = 0 if at_once else -(-steps // length)
        errors: list[BaseException] = []
        losses, mean = (c_double * blocks)(), c_double()

        def call(network: tuple[object, ...], progress: _Progress, seat: _Seat, message: Array[c_char]) -> int:
            given = (*network, byref(plan), byref(rule), byref(curvature), byref(progress), *_lent(inputs), *_lent(targets),
                     losses, blocks, byref(mean))
            rest = flag(cancelled), byref(seat), message, _MESSAGE_BYTES
            if before_step is None:
                return _built().elisa_blocks_train(*given, *rest)
            seen = watcher(before_step, self._group, self._trainer._lock, len(self._own), errors)
            return _built().elisa_blocks_train_watched(*given, byref(seen), *rest)

        try:
            # A hook runs on the caller's thread, where a signal such as Ctrl-C reaches it.
            self._called(call, cancelled, aside=before_step is None)
        except _Stopped as stopped:
            if errors:
                raise errors[0] from None
            if stopped.status == _CANCELLED:
                raise TrainingCancelled(self._model._steps - before) from None
            raise stopped.explained(self._group) from None
        return mean.value

    def save(self, path: FilePath) -> None:
        """Write a checkpoint of the whole training to `path`, from rank 0."""
        gpu = self._model._gpu
        if gpu is not None and gpu._report().curvature not in (0, _ON_DEVICE):
            raise CurvatureLost("a checkpoint takes the curvature from the GPU, and with a damping_floor below "
                                f"{_GPU_FLOOR} the processor has it: train with a larger floor, or keep state_dict(), which leaves the curvature out")
        self._kept("save", path)

    def resume(self, path: FilePath) -> None:
        """Go on from the checkpoint at `path`, which only rank 0 reads."""
        found = (c_uint64 * 4)()

        def described(_: object, _progress: _Progress, seat: _Seat, message: Array[c_char]) -> int:
            return _built().elisa_blocks_saved(os.fsencode(path), found, 4, byref(seat), message, _MESSAGE_BYTES)

        self._explained(described)
        self._model._start_moments(("velocity", "second_moment")[:found[2]])
        self._kept("resume", path)
        self._lost = False
        self._follow_scales()

    def _follow_scales(self) -> None:
        """Give the layers the scales of their learning rates that the library left where the device's functions read them."""
        layout, layers = memoryview(self._trainer._layout).cast("B").cast("f"), len(self._model._layers)
        for position, scale in enumerate(layout[len(layout) // layers - _ETA_SCALE_FIELD::len(layout) // layers]):
            self._model.set_eta_scale(position, scale)

    def _kept(self, name: str, path: FilePath) -> None:
        plan = self._plan(1, 1)
        self._explained(lambda network, progress, seat, message: getattr(_built(), f"elisa_blocks_{name}")(
            *network, byref(plan), byref(progress), os.fsencode(path), byref(seat), message, _MESSAGE_BYTES))

    def _explained(self, work: Work) -> None:
        _built()
        try:
            self._called(work, Cancellation())
        except _Stopped as stopped:
            raise stopped.explained(self._group) from None

    @property
    def _state(self) -> int:
        """How many numbers a GPU has of the network, whose parts lie there as Elisa Learn's library has them. The processor
        has them one after another."""
        return 0 if self._model._gpu is None else self._model._gpu._count

    def _plan(self, steps: int, length: int) -> _Plan:
        return _Plan(steps=steps, length=min(length, _LARGEST_COUNT - 1), batch=self._batch,
                     first_sample=self._own.start, samples=len(self._own), state=self._state)

    def _called(self, work: Work, cancelled: Cancellation, *, aside: bool = True) -> None:
        """Do `work` with the network's device, the progress so far, the group's seat and room for a message.

        Work taken `aside` has a thread of its own.
        """
        trainer, message, progress = self._trainer, ctypes.create_string_buffer(_MESSAGE_BYTES), self._progress()
        device = _Device(trainer._handle, *(_address(trainer._library, f"elisa_gpu_{name}") for name in _ENTRIES))
        on_processor = isinstance(trainer, ProcessorTraining)
        if on_processor:
            trainer.load(self._model)

        def seated(rank: int, sockets: Array[c_int], size: int, timeout: int) -> int:
            seat = _Seat(ctypes.addressof(sockets), size, ctypes.addressof(self._group._ring), rank, timeout)
            with trainer._lock:
                trainer._check_state()
                trainer._hold_blocks()
                return work((byref(device), trainer._layout, len(trainer._layout)), progress, seat, message)

        status = 0
        try:
            status = finished(lambda: self._group._lent(seated), cancelled) if aside else self._group._lent(seated)
        finally:
            self._note(progress)
            if on_processor:
                trainer.store(self._model)
        if status:
            trainer._failed = trainer._failed or status in (_DEVICE, _DIVERGED)
            raise _Stopped(status, message)

    def _progress(self) -> _Progress:
        """How far the training has come, as the library takes it."""
        model, gpu, progress = self._model, self._model._gpu, _Progress()
        if gpu is None:
            ctypes.pointer(progress)[0] = self._reached
        elif gpu._report().curvature:
            counts, dampings = gpu.progress()
            progress.curvature_blocks, progress.folds = counts[_BLOCKS], counts[_FOLDS]
            progress.accepted, progress.rejected, progress.damping = counts[_KEPT], counts[_REFUSED], dampings[0]
            progress.inverted = self._inversions(progress) + 1 if counts[_INVERTED] else 0
        elif self._resumed is not None:
            ctypes.pointer(progress)[0] = self._resumed
        progress.steps, progress.adam_steps = model._steps, model._adam_steps
        progress.continues = model._block_learner.continues
        return progress

    def _note(self, progress: _Progress) -> None:
        """Take over how far a call of the library came."""
        model, gpu = self._model, self._model._gpu
        model._steps, model._adam_steps = progress.steps, progress.adam_steps
        if gpu is None:
            self._reached = progress
        elif gpu._report().curvature:
            self._follow(gpu, progress)
        else:
            self._resumed = progress if progress.folds else None
        model._block_learner.continues = bool(progress.continues)

    def _follow(self, gpu: GPUTraining, progress: _Progress) -> None:
        """Have the network's blocks on a GPU go on from where a call of the library left its curvature."""
        counts, dampings = gpu.progress()
        counts[_BLOCKS], counts[_FOLDS] = progress.curvature_blocks, progress.folds
        counts[_KEPT], counts[_REFUSED], dampings[0] = progress.accepted, progress.rejected, progress.damping
        counts[_INVERTED] = progress.folds > 0 and progress.inverted == self._inversions(progress) + 1
        gpu.go_on(counts, dampings)

    def _inversions(self, progress: _Progress) -> int:
        """How often the factors should have been inverted by now, as the library counts it."""
        every = 1 if self._settled is None else self._settled.invert_every
        return -(-progress.folds // every) + progress.damping_changes


class _Stopped(Exception):
    """The library ended a call with a status other than zero."""

    def __init__(self, status: int, message: Array[c_char]) -> None:
        super().__init__(status)
        self.status, self._message = status, message

    def explained(self, group: ProcessGroup) -> Exception:
        """The exception a caller sees."""
        text = self._message.value.decode(errors="replace")
        return {
            _SHAPE: ValueError("the frames, or the layers of the network, do not fit the call"),
            _SETTING: ValueError("a setting of the training is outside its range"),
            _DIVERGED: FloatingPointError("the loss or the gradient is no longer finite; lower eta"),
            _STORAGE: OSError("the checkpoint could not be read or written"),
            _FORMAT: ValueError("the file is not a whole checkpoint of this network and batch"),
            _DEVICE: RuntimeError(text),
            _RUNNING: RuntimeError("another call is still running on this network"),
        }.get(self.status) or GroupError(group._described(self._message))


def _lent(values: Buffer) -> tuple[object, int]:
    """Where a packed FP32 buffer starts and how many values it holds. The caller keeps the buffer."""
    return lent(memoryview(values).cast("B").cast("f"), ctypes.c_float, "f")


def _address(library: object, name: str) -> int:
    """The address of a function of a device's library, or zero where the library lacks it."""
    return ctypes.cast(getattr(library, name), c_void_p).value or 0 if hasattr(library, name) else 0


def ways(group: ProcessGroup, way: bytes) -> list[bytes]:
    """How each process can train, by rank: `LIBRARY`, `PYTHON` where Python runs the blocks, or `UNABLE`."""
    return [way] if group.size == 1 else list(group.all_gather_bytes(way))


def available() -> bool:
    """Whether the library is built."""
    return _library() is not None
