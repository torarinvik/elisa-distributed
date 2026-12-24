"""One collective fit from compatible, independent square-root ridge shards."""
from __future__ import annotations

import json
import os
import time
from array import array
from collections.abc import Callable
from ctypes import c_void_p, cast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from elisa_learn._library_binding import Cancellation, flag
from elisa_learn.estimation import Rounding

from . import _ridge  # noqa: F401 - `_ridge.update` adds rows in a callback
from . import _ridge_library as _native
from ._environment import DEFAULT_PORT
from ._group import GroupError, ProcessGroup

if TYPE_CHECKING:
    from ._types import FilePath


@dataclass(frozen=True)
class RidgePlan:
    """Canonical identities include encoder settings and output order."""

    width: int
    outputs: int
    encoder: str
    alphabet: str
    version: str
    batch: str


@dataclass(frozen=True)
class RidgeFit:
    upper: array[float]
    targets: array[float]
    weights: array[float]
    reduction_cpu_ns: int | None = None
    pair_cpu_ns: tuple[int, ...] = ()
    tree_cpu_ns: tuple[tuple[int, ...], ...] = ()


class ReductionError(ValueError):
    """No candidate was produced. The caller may retry from the original prior."""


class ReductionCancelled(ReductionError):
    """At least one participant withdrew before the final vote."""


def train(rows: FilePath, checkpoint: FilePath, *, penalty: float, processes: int = 1,
          save_every: int = 65536, retries: int = 2, timeout: int = 3600, resume: bool = False,
          rounding: Rounding = Rounding.DROPPED, cancelled: Cancellation | None = None) -> int:
    """Teach a ridge learner the rows of a file with processes of its own on this machine, as `build/ridge_train` does.

    The answer is how often a process was lost and all went on from what they had kept. `cancelled` or Ctrl-C ends the
    training, whose parts then stay beside `checkpoint` for a call with `resume`. `rounding` is the learner's, as for
    Elisa Learn's `RidgeLearner`.
    """
    from ._shared_blocks import finished

    for name, count, least in (("processes", processes, 1), ("save_every", save_every, 1), ("retries", retries, 0),
                               ("timeout", timeout, 1)):
        if type(count) is not int or not least <= count < 2**31:
            raise ValueError(f"{name} must be a whole number of at least {least}")
    request = Cancellation() if cancelled is None else cancelled
    lost = [0]

    def call() -> int:
        status, lost[0] = _native.train(rows, checkpoint, penalty, processes, save_every, retries, timeout, resume,
                                        rounding.value, flag(request))
        return status

    status = finished(call, request)
    if status == _native.CANCELLED:
        raise ReductionCancelled("ridge training cancelled")
    if status:
        raise ReductionError(_native.described(status))
    return lost[0]


def train_across(rows: FilePath, checkpoint: FilePath, *, penalty: float, rank: int, machines: int,
                 address: str, port: int = DEFAULT_PORT, secret: str | None = None, listen_everywhere: bool = False,
                 own_rows: bool = False, save_every: int = 65536, retries: int = 2, timeout: int = 3600, resume: bool = False,
                 rounding: Rounding = Rounding.DROPPED, cancelled: Cancellation | None = None) -> int:
    """Teach one ridge learner on several machines, each of which makes this call with its own `rank`.

    All of them read `rows`, or with `own_rows` each has a file of its own. Rank 0, at `address`, writes `checkpoint`. A
    machine that is lost comes back by making the call again with `resume`, and the others wait for it up to `timeout`
    seconds, `retries` times. The answer is how often they had to. The other arguments are those of `train` and
    `ProcessGroup`.
    """
    from ._shared_blocks import finished

    if type(machines) is not int or type(rank) is not int or not 0 <= rank < machines <= 1024:
        raise ValueError("rank must lie from 0 below machines, of which there are at most 1024")
    if min(save_every, timeout) < 1 or max(save_every, timeout, retries) >= 2**31 or retries < 0 or not 0 < port < 65536:
        raise ValueError("save_every and timeout must be at least 1, retries at least 0, and port a TCP port")
    request = Cancellation() if cancelled is None else cancelled
    job = _native.Job(os.fsencode(rows), os.fsencode(checkpoint), penalty, save_every, machines, retries, timeout, resume)
    place = _native.Place(address.encode(), None if secret is None else secret.encode(), port, rank, listen_everywhere,
                          own_rows)
    outcome, reason = [0], [""]

    def call() -> int:
        status, outcome[0], reason[0] = _native.train_across(job, place, rounding.value, flag(request))
        return status

    status = finished(call, request)
    if status == _native.CANCELLED:
        raise ReductionCancelled("ridge training cancelled")
    if status == _native.PARTED:
        raise GroupError(f"rank {rank} of {machines}: {reason[0]}")
    if status:
        raise ReductionError(_native.described(status))
    return outcome[0]


def _stays() -> bool:
    """The probe of a process that never withdraws."""
    return False


class _Probe:
    """The caller's probe as a function of C, which keeps the error that it raised."""

    def __init__(self, cancelled: Callable[[], bool] | None) -> None:
        self.error: Exception | None = None
        self._cancelled = _stays if cancelled is None else cancelled
        self._function = _native.PROBE(self._answer)
        self.address = None if cancelled is None else cast(self._function, c_void_p).value

    def _answer(self) -> int:
        try:
            stop = self._cancelled()
            if type(stop) is not bool:
                raise TypeError("cancellation probe must return a bool")
        except Exception as error:  # noqa: BLE001 - every rank hears that the probe failed
            self.error = error
            return _native.UNKNOWN
        return int(stop)


def _identity(group: ProcessGroup, plan: RidgePlan, shard: int, upper: array[float], targets: array[float],
              route: tuple[bool, bool]) -> bytes:
    """What must be the same on every rank apart from the prior, or nothing where this rank cannot take part."""
    try:
        if any(type(n) is not int or n <= 0 for n in (plan.width, plan.outputs)):
            return b""
        names = (plan.encoder, plan.alphabet, plan.version, plan.batch)
        if any(not isinstance(name, str) or not name for name in names):
            return b""
        if type(shard) is not int or shard != group.rank or all(route):
            return b""
        if upper.typecode != "d" or targets.typecode != "d":
            return b""
        if len(upper) != plan.width * (plan.width + 1) // 2 or len(targets) != plan.width * plan.outputs:
            return b""
        return json.dumps([plan.width, plan.outputs, *names, *route]).encode()
    except (ValueError, TypeError, AttributeError):
        return b""


def fit(group: ProcessGroup, plan: RidgePlan, shard: int, upper: array[float], targets: array[float],
        accumulate: Callable[[array[float], array[float]], None], *, measure_cpu: bool = False, paired: bool = False,
        tree: bool = False, cancelled: Callable[[], bool] | None = None) -> RidgeFit | None:
    """Fit one shard per rank, returning a private candidate only on rank zero.

    Each callback adds independent rows to its private share of the prior.
    With paired=True adjacent ranks merge before the root gathers survivors.
    With tree=True reduce at every level before solving on rank zero.
    Set measure_cpu on all ranks for local merge and root reduction thread times.
    Supply a nonblocking cancelled probe on any rank to enable collective
    withdrawal between stages. No candidate escapes a cancelled fit.
    Empty shards leave it untouched. All ranks must participate in order.
    """
    route = bool(paired), bool(tree)
    identity = _identity(group, plan, shard, upper, targets, route)
    state = (upper[:], targets[:]) if identity else (array("d"), array("d"))
    probe = _Probe(cancelled)
    status, watched = _native.begin(group, *state, plan.width if identity else 0, identity, probe.address)
    _checked(status, probe.error)
    error = None
    try:
        accumulate(*state)
        if len(state[0]) != len(upper) or len(state[1]) != len(targets):
            raise ValueError("accumulator resized its state")
    except Exception as failure:  # noqa: BLE001 - every rank must receive the failure before returning
        error = failure
        state = upper[:], targets[:]
    weights = array("d", bytes(8 * len(targets)))
    clock = time.CLOCK_THREAD_CPUTIME_ID if measure_cpu else -1
    status, times = _native.finish(group, *state, weights, plan.width, error is None, _native.ROUTES[route], probe.address,
                                   watched, clock)
    _checked(status, error or probe.error)
    if not group.is_root:
        return None
    levels = (group.size - 1).bit_length()
    pairs = tuple(times[:group.size]) if paired and group.size > 1 else ()
    along = tuple(tuple(spent for spent in times[levels * rank:levels * (rank + 1)] if spent != _native.IDLE)
                  for rank in range(group.size)) if tree else ()
    return RidgeFit(*state, weights, times[-1] if measure_cpu else None, pairs, along)


def _checked(status: int, cause: Exception | None) -> None:
    """Raise what `status` says, on this rank as on all of them."""
    if status == _native.CANCELLED:
        raise ReductionCancelled("ridge fit cancelled")
    if status:
        raise ReductionError(_REFUSALS.get(status, "invalid arrays or settings")) from cause


# What each status of the library says.
_REFUSALS: Final = {
    70: "invalid shard assignment or incompatible ridge plans or priors",
    71: "shard accumulation failed",
    72: "pair reduction failed",
    73: "tree reduction failed",
    74: "factor reduction failed",
    75: "cancellation probe failed",
}
