"""What the calls of this package take, for type checkers.

Nothing here is imported while a program runs. The settings that a call hands on to Elisa Learn carry the names that its
methods give them, which `tests/test_types.py` compares.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    import os
    from array import array
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from ctypes import Array, c_double, c_float, c_uint8
    from typing import SupportsIndex, Union

    from elisa_learn import BlockPause, HeldOutScore
    # What Elisa Learn names, for the modules of this package.
    from elisa_learn._types import (  # noqa: F401
        Checkpoint, FitPlan, LayerShape, LayerState, PopulationMetrics, PopulationStep)
    from elisa_learn.networks._between_passes import BetweenPasses  # noqa: F401
    from typing_extensions import Buffer

    from ._population import DistributedPopulation

    FilePath = Union[str, os.PathLike[str]]
    # The memory that the transport moves.
    Numbers = Union[Array[c_uint8], Array[c_float], Array[c_double]]
    # Frames in one run of FP32 numbers.
    Packed = Union[array[float], memoryview[float]]
    # One step of a batch, sample by sample, and the steps of a call.
    Frame = Union[Sequence[Sequence[float]], "FrameBuffer"]
    Frames = Union[Iterable[Frame], memoryview[Any]]
    # What Elisa Learn takes for one step, for the steps of one network, for every network and for its sequences.
    Matrix = Union[Iterable[float], Sequence[Sequence[float]], Buffer]
    NetworkFrames = Union[Iterable[Matrix], Buffer]
    PopulationFrames = Union[Iterable[NetworkFrames], Buffer]
    PopulationSequences = Union[Iterable[PopulationFrames], Buffer]

    class FrameBuffer(Buffer, Protocol):
        """A buffer such as a memoryview or a NumPy array, which can be cut into samples."""

        def __len__(self) -> int: ...
        def __getitem__(self, samples: slice, /) -> FrameBuffer: ...

    class BatchArray(Buffer, Protocol):
        """An array of steps by samples by width, such as NumPy's, which can be cut along its samples."""

        def __iter__(self) -> Iterator[FrameBuffer]: ...
        @property
        def shape(self) -> tuple[int, ...]: ...
        def __getitem__(self, steps_and_samples: tuple[slice, slice], /) -> BatchArray: ...
        def copy(self) -> BatchArray: ...

Activation = Literal["linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus"]
Initialization = Literal["glorot", "he", "uniform"]


class NetworkOptions(TypedDict, total=False):
    """How `MultilayerGLE.from_widths` builds the layers of a network."""
    activation: Activation
    output_activation: Activation
    initialization: Initialization
    scale: float | None
    backward_initialization: Initialization | None
    bias: Iterable[float] | None
    tau_m: Iterable[float] | None
    tau_r: Iterable[float] | None
    backward_weights: Matrix | None
    aligned_weights: Matrix | None
    eta_scale: float
    learns_time_constants: bool
    plasticity: float | Iterable[float] | None


class Dynamics(TypedDict):
    """The time step and the time constants, which every call needs."""
    dt: float
    tau_m: float
    tau_r: float


class EvaluationSettings(Dynamics, total=False):
    from_rest: bool
    threads: SupportsIndex | None
    repeat: SupportsIndex


class _Descent(Dynamics, total=False):
    weight_decay: float
    momentum: float
    nesterov: bool
    betas: tuple[float, float] | None
    epsilon: float | None


class _Alignment(_Descent, total=False):
    eta_backward: float
    optimizer: Literal["sgd", "adam"]
    pal_noise: float
    pal_rate: float
    pal_decay: float | None
    pal_seed: SupportsIndex
    threads: SupportsIndex | None
    timed: bool


class TrainingSettings(_Alignment):
    eta: float


class _Curvature(_Descent, total=False):
    optimizer: Literal["sgd", "adam", "gauss_newton", "empirical_fisher"]
    whiten: float
    whiten_cut: float | None
    whiten_band: float
    damping: float
    curvature_decay: float
    probe_seed: SupportsIndex
    probe_every: int
    damping_floor: float
    step_bound: float | None
    matrix_precision: Literal["single", "half", "plain_half"]
    tape_precision: Literal["single", "half"]
    curvature_block: int
    invert_every: int


class SequenceSettings(_Curvature):
    eta: float | Iterable[float]


class _Blocks(_Curvature, total=False):
    boundary: Literal["zero", "calibrated"]
    forgetting: float
    trust: bool


class BlockSettings(_Blocks):
    block: int
    eta: float


class PopulationBlockSettings(BlockSettings, total=False):
    first_sample: int
    whole_batch: int | None
    before_step: Callable[[BlockPause], None] | None


class _Passes(TrainingSettings, total=False):
    chunk_steps: SupportsIndex | None
    schedule: Callable[[int], float] | None
    reset_each_epoch: bool
    callback: Callable[[int, tuple[float, ...]], bool | None] | None
    validation: tuple[PopulationFrames, PopulationFrames] | None
    score: Callable[[DistributedPopulation], Iterable[float]] | HeldOutScore | None
    patience: SupportsIndex | None
    restore_best: bool
    min_delta: float
    shuffle: bool
    hold: SupportsIndex
    seed: SupportsIndex
    checkpoint: FilePath | None
    resume: FilePath | None
    repeat: SupportsIndex


class FitSettings(_Passes):
    epochs: SupportsIndex
