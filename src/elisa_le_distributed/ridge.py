"""One collective fit from compatible, independent square-root ridge shards."""
from __future__ import annotations

import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from . import _ridge
from ._group import ProcessGroup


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
    upper: array
    targets: array
    weights: array
    reduction_cpu_ns: int | None = None
    pair_cpu_ns: tuple[int, ...] = ()
    tree_cpu_ns: tuple[tuple[int, ...], ...] = ()


class ReductionError(ValueError):
    """No candidate was produced. The caller may retry from the original prior."""


class ReductionCancelled(ReductionError):
    """At least one participant withdrew before the final vote."""


def _check_cancellation(group, cancelled):
    # Even a broken local probe must participate in the same collective.
    error = None
    try:
        stop = cancelled() if cancelled is not None else False
        if type(stop) is not bool:
            raise TypeError("cancellation probe must return a bool")
    except Exception as exc:  # noqa: BLE001 - report probe failure to every rank
        error = exc
        stop = False
    failures, withdrawals = group.all_reduce_sum((error is not None, stop))
    if failures:
        raise ReductionError("cancellation probe failed") from error
    if withdrawals:
        raise ReductionCancelled("ridge fit cancelled")


def _manifest(plan, shard, upper, targets):
    if any(type(n) is not int or n <= 0 for n in (plan.width, plan.outputs)):
        raise ValueError("invalid dimensions")
    names = (plan.encoder, plan.alphabet, plan.version, plan.batch)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("missing identity")
    if type(shard) is not int:
        raise ValueError("invalid shard")
    if upper.typecode != "d" or targets.typecode != "d":
        raise ValueError("expected FP64 arrays")
    if len(upper) != plan.width * (plan.width + 1) // 2 or len(targets) != plan.width * plan.outputs:
        raise ValueError("invalid prior shape")
    digest = sha256(upper)
    digest.update(targets)
    return [shard, plan.width, plan.outputs, *names, digest.hexdigest()]


def _merge(triangle, responses, width, right, other, measure_cpu):
    if measure_cpu:
        return _ridge.measured_merge(triangle, responses, width, right, other, time.CLOCK_THREAD_CPUTIME_ID)
    _ridge.merge(triangle, responses, width, right, other)
    return 0


def fit(group: ProcessGroup, plan: RidgePlan, shard: int, upper: array, targets: array,
        accumulate: Callable[[array, array], None], *, measure_cpu: bool = False, paired: bool = False,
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
    try:
        manifest = _manifest(plan, shard, upper, targets) + [bool(paired), bool(tree), cancelled is not None]
        if paired and tree:
            manifest = None
    except (ValueError, TypeError, AttributeError, BufferError):
        manifest = None
    manifests = group.all_gather_objects(manifest)
    if any(not item or item[0] != rank or item[1:-1] != manifests[0][1:-1]
           for rank, item in enumerate(manifests)):
        raise ReductionError("invalid shard assignment or incompatible ridge plans or priors")

    watch = any(item[-1] for item in manifests)
    if watch:
        _check_cancellation(group, cancelled)
    error = None
    try:
        triangle, responses = upper[:], targets[:]
        if tree:
            right = array("d", [0.0]) * len(triangle)
            other = array("d", [0.0]) * len(responses)
        _ridge.share_prior(triangle, responses, plan.width, group.size)
        accumulate(triangle, responses)
        if len(triangle) != len(upper) or len(responses) != len(targets):
            raise ValueError("accumulator resized its state")
    except Exception as exc:  # noqa: BLE001 - every rank must receive the failure before returning
        error = exc
    if not all(group.all_gather_objects(error is None)):
        raise ReductionError("shard accumulation failed") from error

    if watch:
        _check_cancellation(group, cancelled)
    count = group.size
    pair_times = ()
    tree_times = ()
    if tree:
        timings = []
        for level in range((count - 1).bit_length()):
            stride = 1 << level
            group._tree_doubles(triangle, right, stride)
            group._tree_doubles(responses, other, stride)
            if group.rank % (2 * stride) == 0 and group.rank + stride < count and error is None:
                try:
                    timings.append(_merge(triangle, responses, plan.width, right, other, measure_cpu))
                except Exception as exc:  # noqa: BLE001 - drain transfers before rejecting on all ranks
                    error = exc
            if watch:
                _check_cancellation(group, cancelled)
        reports = group.all_gather_objects(timings if error is None else None)
        if None in reports:
            raise ReductionError("tree reduction failed") from error
        tree_times = tuple(map(tuple, reports))
        factors, projected = triangle, responses
        count = 1
    else:
        if paired and count > 1:
            right = group._pair_doubles(triangle)
            other = group._pair_doubles(responses)
            elapsed = 0
            if right is not None:
                try:
                    elapsed = _merge(triangle, responses, plan.width, right, other, measure_cpu)
                except Exception as exc:  # noqa: BLE001 - agree on failure before the gather
                    error = exc
            pair_times = tuple(group.all_gather_objects(elapsed if error is None else None))
            if None in pair_times:
                raise ReductionError("pair reduction failed") from error
            if watch:
                _check_cancellation(group, cancelled)
            count = (count + 1) // 2
        factors = group._gather_equal_doubles(triangle, paired=paired)
        projected = group._gather_equal_doubles(responses, paired=paired)
    result = None
    if group.is_root:
        try:
            weights = array("d", [0.0]) * len(targets)
            reduction_cpu_ns = None
            if measure_cpu:
                reduction_cpu_ns = _ridge.measured_solve(count, plan.width, factors, projected,
                                                         weights, time.CLOCK_THREAD_CPUTIME_ID)
            else:
                _ridge.solve(count, plan.width, factors, projected, weights)
            result = RidgeFit(factors[:len(upper)], projected[:len(targets)], weights, reduction_cpu_ns, pair_times, tree_times)
        except Exception as exc:  # noqa: BLE001 - every rank must receive the failure before returning
            error = exc
    if not group.broadcast_object(error is None):
        raise ReductionError("factor reduction failed") from error
    if watch:
        _check_cancellation(group, cancelled)
    return result
