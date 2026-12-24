"""The library in which the processes of a group take one fit of a population together."""

from __future__ import annotations

from ctypes import c_int32, c_uint32, create_string_buffer
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from elisa_learn._callers import refuse_own

from ._group import _MESSAGE_BYTES, COLLECTIVES, GroupError, ProcessGroup
from ._transport_library import VIEW, checked, library_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn.networks._native_fit import Fitted

    from ._population import DistributedPopulation

# The statuses that say another process ended the fit, or withdrew from it.
_CANCELLED: Final = 5
_PARTED: Final = 13
_CANNOT: Final = b"\0"
_READY: Final = b"\1"


@lru_cache(maxsize=1)
def _function() -> Callable[..., int]:
    """The library's one function."""
    from elisa_learn.networks._dense_network import SIGNATURES

    path = library_path("_population_fit")
    if not path.is_file():
        raise ImportError(f"{path.name}, which takes the passes of a population's fit, is missing: build it with "
                          "`make population`")
    function = checked(path, "make population").elisa_population_fit
    function.argtypes = [*SIGNATURES["fit"], c_uint32, *VIEW, c_uint32, *VIEW]
    function.restype = c_int32
    return function


# What a fit takes from its population, which the library does itself. A version of a caller's own would be passed over.
_TAKEN: Final = ("train", "evaluate", "reset_state", "save", "state_dicts", "load_state_dicts")


def check_together(population: DistributedPopulation, kind: type[DistributedPopulation]) -> None:
    """Raise on every process where one of them has no library, or a method of its own that the library would not call."""
    group = population.group
    refuse_own(group, ProcessGroup, COLLECTIVES, "form a ProcessGroup, whose connections the library uses")
    try:
        _function()
        refuse_own(population, kind, _TAKEN, "pass `callback`, `score` or `checkpoint` to `fit`, or call `train` in a loop of your own")
    except (ImportError, RuntimeError, TypeError):
        group.all_gather_bytes(_CANNOT)
        raise
    if _CANNOT in group.all_gather_bytes(_READY):
        raise GroupError(f"rank {group.rank} of {group.size}: another process could not take its part in the fit")


def taken_together(group: ProcessGroup, everyone: int,
                   prepared: Callable[[], Callable[..., Fitted[tuple[float, ...]]] | None]
                   ) -> Fitted[tuple[float, ...]] | None:
    """Every process's networks trained in one call each, or None on all processes where one of them cannot.

    `prepared` gives the function that trains this process's networks beside the companions it is handed.
    """
    function = _function()
    try:
        take = prepared()
    except (TypeError, ValueError):
        # The loop in Python meets the same mistake and reports it.
        take = None
    ready = group.all_gather_bytes(_CANNOT if take is None else _READY)
    if take is None or _CANNOT in ready:
        return None
    from elisa_learn.networks import FitStopped, NetworkError
    from elisa_learn.networks._dense_network import Companions

    message = create_string_buffer(_MESSAGE_BYTES)

    def fit(*arguments: object) -> int:
        return group._lent(lambda rank, sockets, size, timeout: function(
            *arguments, rank, sockets, size, timeout, message, _MESSAGE_BYTES))

    def explained(status: int) -> str:
        from elisa_learn._library_binding import explained as reason
        return message.value.decode(errors="replace") or reason(status)

    try:
        return take(companions=Companions(everyone, fit, explained))
    except (FitStopped, NetworkError) as stopped:
        if stopped.status in (_CANCELLED, _PARTED):
            raise GroupError(group._described(message)) from None
        raise
