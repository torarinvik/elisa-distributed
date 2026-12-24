"""The library in which the processes of a group take one fit of a population together."""

from __future__ import annotations

from ctypes import create_string_buffer
from typing import TYPE_CHECKING, Final

from elisa_learn._callers import refuse_own

from ._group import _MESSAGE_BYTES, COLLECTIVES, GroupError, ProcessGroup
from ._population_library import population_library

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn.networks._dense_network import Elsewhere
    from elisa_learn.networks._native_fit import Fitted

    from ._population import DistributedPopulation

# The statuses that say another process ended the fit, or withdrew from it.
_CANCELLED: Final = 5
_PARTED: Final = 13
_CANNOT: Final = b"\0"
_READY: Final = b"\1"


# What a fit takes from its population, which the library does itself. A version of a caller's own would be passed over.
_TAKEN: Final = ("train", "evaluate", "reset_state", "save", "state_dicts", "load_state_dicts")


def check_together(population: DistributedPopulation, kind: type[DistributedPopulation]) -> None:
    """Raise on every process where one of them has a method of its own that the library would not call."""
    group = population.group
    refuse_own(group, ProcessGroup, COLLECTIVES, "form a ProcessGroup, whose connections the library uses")
    try:
        refuse_own(population, kind, _TAKEN, "pass `callback`, `score` or `checkpoint` to `fit`, or call `train` in a loop of your own")
    except TypeError:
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
    library = population_library()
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

    def seated(function: Callable[..., int]) -> Callable[..., int]:
        def called(*arguments: object) -> int:
            return group._lent(lambda rank, sockets, size, timeout: function(
                *arguments, rank, sockets, size, timeout, message, _MESSAGE_BYTES))
        return called

    def observed(elsewhere: Elsewhere, *arguments: object) -> int:
        return seated(library.elisa_population_fit_observed)(elsewhere.copy, elsewhere.timed, *arguments)

    def explained(status: int) -> str:
        from elisa_learn._library_binding import explained as reason
        return message.value.decode(errors="replace") or reason(status)

    try:
        return take(companions=Companions(everyone, seated(library.elisa_population_fit), observed, explained, group._lock))
    except (FitStopped, NetworkError) as stopped:
        if stopped.status in (_CANCELLED, _PARTED):
            raise GroupError(group._described(message)) from None
        raise
