"""What a `before_step` hook sees of a block while the library trains a shared network."""

from __future__ import annotations

from array import array
from contextlib import contextmanager
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    addressof,
    c_double,
    c_float,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
)
from typing import TYPE_CHECKING, Final, cast

from elisa_learn._gpu_training._pause import _KINDS, paused
from elisa_learn._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from ctypes import _Pointer
    from threading import Lock

    from elisa_learn import BlockPause
    from elisa_learn._gpu_training._gpu import GPUTraining

    from ._group import ProcessGroup

_PAUSED: Final = CFUNCTYPE(c_int32, c_void_p, c_uint32, c_uint64, c_uint64, POINTER(c_float), c_uint64, c_uint64,
                           POINTER(c_double))


class Watcher(Structure):
    """`ElisaBlockWatcher`."""

    _fields_ = [("context", c_void_p), ("paused", _PAUSED)]


def _finite(values: array[float], name: str) -> memoryview[float]:
    """The numbers, none of which may be infinite or not a number, since every process would learn from them."""
    if not _cpu_backend().finite_fp32_bits(memoryview(values).cast("B").cast("I")):
        raise ValueError(f"{name} must hold finite numbers")
    return memoryview(values)


class _Numbers:
    """The whole batch's numbers in the library's memory, read and replaced as a `BlockPause` does those of a device."""

    networks = 1

    def __init__(self, values: memoryview[float], gradient: int) -> None:
        self._gradient, self._calibration = values[:gradient], values[gradient:]
        # Elisa Learn asks for the sizes in one or the other way.
        self.block_sizes = gradient, len(self._calibration), 0
        self.parameter_count, self.neuron_count = gradient, len(self._calibration) // 3

    def gradient(self, _network: int = 0) -> array[float]:
        return array("f", self._gradient)

    def set_gradient(self, values: array[float], _network: int = 0) -> None:
        self._gradient[:] = _finite(values, "gradient")

    def calibration(self, _network: int = 0) -> array[float]:
        return array("f", self._calibration)

    def set_calibration(self, values: array[float], _network: int = 0) -> None:
        self._calibration[:] = _finite(values, "calibration")

    def block_memory(self) -> tuple[int, ...]:
        raise RuntimeError("the processes added up their gradients on the host; use gradient() and set_gradient()")


@contextmanager
def _released(group: ProcessGroup, device: Lock) -> Iterator[None]:
    """Let a hook use the group and the network, which the call has to itself between its pauses."""
    device.release()
    group._lock.release()
    try:
        yield
    finally:
        group._lock.acquire()
        device.acquire()


def watcher(before_step: Callable[[BlockPause], None], group: ProcessGroup, device: Lock, batch: int,
            errors: list[BaseException]) -> Watcher:
    """What has the library call `before_step`, whose exception ends the call and is added to `errors`."""

    def looked(_context: int | None, kind: int, block: int, steps: int, numbers: _Pointer[c_float], count: int,
               gradient: int, loss: _Pointer[c_double]) -> int:
        try:
            values = (c_float * count).from_address(addressof(numbers.contents))
            seen = cast("GPUTraining", _Numbers(memoryview(values).cast("B").cast("f"), gradient))
            with _released(group, device):
                loss[0] = paused(before_step, seen, _KINDS[kind], block, steps, batch, loss[:1])[0]
        except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
            errors.append(error)
            return 1
        return 0

    return Watcher(None, _PAUSED(looked))
