"""The library that merges and solves the ridge states of a group's processes, and that trains with processes of its own."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    CFUNCTYPE,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
    create_string_buffer,
)
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from ._group import _MESSAGE_BYTES, GroupError
from ._transport_library import VIEW, checked, library_path

if TYPE_CHECKING:
    from ctypes import CDLL, Array, c_char

    from ._group import ProcessGroup
    from ._types import FilePath

PROBE: Final = CFUNCTYPE(c_int32)
# What a probe answers where it cannot tell whether to withdraw.
UNKNOWN: Final = 2
CANCELLED: Final = 5
PARTED: Final = 13
# The time of a process that merged nothing at a level of the tree.
IDLE: Final = 2**64 - 1
# The library's number for merging on rank 0, with neighbours first, and along a tree.
ROUTES: Final = {(False, False): 0, (True, False): 1, (False, True): 2}


class Job(Structure):
    """`ElisaRidgeJob` of `src/native/fitting/ridge_interface.elisa`."""

    _fields_ = [("rows", c_char_p), ("checkpoint", c_char_p), ("penalty", c_double), ("save_every", c_uint64),
                ("processes", c_uint32), ("retries", c_uint32), ("timeout", c_uint32), ("resume", c_uint32)]


class Place(Structure):
    """`ElisaRidgePlace` of the same file."""

    _fields_ = [("address", c_char_p), ("secret", c_char_p), ("port", c_uint32), ("rank", c_uint32),
                ("everywhere", c_uint32), ("own_rows", c_uint32)]


@lru_cache(maxsize=1)
def _library() -> CDLL:
    try:
        library = checked(library_path("_ridge_fit"), "make ridge")
    except OSError as error:
        raise RuntimeError(f"unable to load the ridge library; build it with make ridge: {error}") from error
    library.elisa_ridge_times.argtypes = [c_uint64]
    library.elisa_ridge_times.restype = c_uint64
    library.elisa_ridge_status_text.argtypes = [c_int32]
    library.elisa_ridge_status_text.restype = c_char_p
    library.elisa_ridge_begin.argtypes = [*VIEW, *VIEW, c_uint64, *VIEW, c_void_p, c_void_p, c_uint32, *VIEW, c_uint32,
                                          *VIEW]
    library.elisa_ridge_finish.argtypes = [*VIEW, *VIEW, *VIEW, c_uint64, c_uint32, c_uint32, c_void_p, c_uint32, c_int32,
                                           *VIEW, c_uint32, *VIEW, *VIEW, c_uint32, *VIEW]
    library.elisa_ridge_train_rounded.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p]
    library.elisa_ridge_train_across_rounded.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p, c_void_p, *VIEW]
    for name in ("elisa_ridge_begin", "elisa_ridge_finish", "elisa_ridge_train_rounded",
                 "elisa_ridge_train_across_rounded"):
        getattr(library, name).restype = c_int32
    return library


def begin(group: ProcessGroup, upper: array[float], targets: array[float], width: int, identity: bytes, probe: int | None
          ) -> tuple[int, int]:
    """The status, and whether any process may withdraw. The arrays end as this process's share of the prior."""
    watched, message = c_uint32(), create_string_buffer(_MESSAGE_BYTES)
    status = group._lent(lambda rank, sockets, size, timeout: _library().elisa_ridge_begin(
        *upper.buffer_info(), *targets.buffer_info(), width, identity, len(identity), probe, byref(watched), rank, sockets,
        size, timeout, message, _MESSAGE_BYTES))
    return _joined(group, status, message), watched.value


def finish(group: ProcessGroup, upper: array[float], targets: array[float], weights: array[float], width: int, done: bool,
           route: int, probe: int | None, watched: int, clock: int) -> tuple[int, list[int]]:
    """The status and the merges' times. Rank 0's arrays end as the whole, solved."""
    message = create_string_buffer(_MESSAGE_BYTES)
    times = (c_uint64 * _library().elisa_ridge_times(group.size))()
    status = group._lent(lambda rank, sockets, size, timeout: _library().elisa_ridge_finish(
        *upper.buffer_info(), *targets.buffer_info(), *weights.buffer_info(), width, done, route, probe, watched, clock,
        times, len(times), rank, sockets, size, group._ring, 2, timeout, message, _MESSAGE_BYTES))
    return _joined(group, status, message), list(times)


def _joined(group: ProcessGroup, status: int, message: Array[c_char]) -> int:
    if status == PARTED:
        raise GroupError(group._described(message))
    return status


def train(rows: FilePath, checkpoint: FilePath, penalty: float, processes: int, save_every: int, retries: int, timeout: int,
          resume: bool, rounding: int, cancelled: object) -> tuple[int, int]:
    """The status, and how often a process was lost."""
    lost = c_uint32()
    job = Job(os.fsencode(rows), os.fsencode(checkpoint), penalty, save_every, processes, retries, timeout, resume)
    return _library().elisa_ridge_train_rounded(byref(job), rounding, byref(lost), cancelled), lost.value


def train_across(job: Job, place: Place, rounding: int, cancelled: object) -> tuple[int, int, str]:
    """The status, how often the machines lost each other or could not meet, and why they last did."""
    lost, message = c_uint32(), create_string_buffer(_MESSAGE_BYTES)
    status = _library().elisa_ridge_train_across_rounded(byref(job), byref(place), rounding, byref(lost), cancelled,
                                                         message, _MESSAGE_BYTES)
    return status, lost.value, message.value.decode(errors="replace")


def described(status: int) -> str:
    return _library().elisa_ridge_status_text(status).decode()
