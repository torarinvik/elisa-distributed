"""One collective fit from compatible, independent square-root ridge shards."""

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


class ReductionError(ValueError):
    """No candidate was produced. The caller may retry from the original prior."""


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


def fit(group: ProcessGroup, plan: RidgePlan, shard: int, upper: array, targets: array,
        accumulate: Callable[[array, array], None]) -> RidgeFit | None:
    """Fit one shard per rank, returning a private candidate only on rank zero.

    Each callback adds independent rows to its private share of the prior.
    Empty shards leave it untouched. All ranks must participate in order.
    """
    try:
        manifest = _manifest(plan, shard, upper, targets)
    except (ValueError, TypeError, AttributeError, BufferError):
        manifest = None
    manifests = group.all_gather_objects(manifest)
    if any(not item or item[0] != rank or item[1:] != manifests[0][1:]
           for rank, item in enumerate(manifests)):
        raise ReductionError("invalid shard assignment or incompatible ridge plans or priors")

    error = None
    try:
        triangle, responses = upper[:], targets[:]
        _ridge.share_prior(triangle, responses, plan.width, group.size)
        accumulate(triangle, responses)
        if len(triangle) != len(upper) or len(responses) != len(targets):
            raise ValueError("accumulator resized its state")
    except Exception as exc:  # noqa: BLE001 - every rank must receive the failure before returning
        error = exc
    if not all(group.all_gather_objects(error is None)):
        raise ReductionError("shard accumulation failed") from error

    triangles = group.gather_bytes(triangle)
    responses_by_rank = group.gather_bytes(responses)
    result = None
    if group.is_root:
        try:
            factors = array("d", b"".join(triangles))
            projected = array("d", b"".join(responses_by_rank))
            weights = array("d", [0.0]) * len(targets)
            _ridge.solve(group.size, plan.width, factors, projected, weights)
            result = RidgeFit(factors[:len(upper)], projected[:len(targets)], weights)
        except Exception as exc:  # noqa: BLE001 - every rank must receive the failure before returning
            error = exc
    if not group.broadcast_object(error is None):
        raise ReductionError("factor reduction failed") from error
    return result
