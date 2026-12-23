"""The library in which the processes of a group take one fit of a population together."""

from __future__ import annotations

import warnings
from ctypes import c_int32, c_uint32, create_string_buffer
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from ._group import _MESSAGE_BYTES, GroupError
from ._transport_library import VIEW, checked, library_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn.networks._native_fit import Fitted

    from ._group import ProcessGroup

# The statuses that say another process ended the fit, or withdrew from it.
_CANCELLED: Final = 5
_PARTED: Final = 13
_CANNOT: Final = b"\0"
_READY: Final = b"\1"


@lru_cache(maxsize=1)
def _function() -> Callable[..., int] | None:
    """The library's one function, or None where `make population` has not built it."""
    from elisa_learn.networks._dense_network import SIGNATURES

    path = library_path("_population_fit")
    if not path.is_file():
        warnings.warn(f"{path.name} is missing, so Python runs the passes of a population's fit: build it with "
                      "`make population`", RuntimeWarning, stacklevel=2)
        return None
    function = checked(path, "make population").elisa_population_fit
    function.argtypes = [*SIGNATURES["fit"], c_uint32, *VIEW, c_uint32, *VIEW]
    function.restype = c_int32
    return function


def taken_together(group: ProcessGroup, everyone: int,
                   prepared: Callable[[], Callable[..., Fitted[tuple[float, ...]]] | None]
                   ) -> Fitted[tuple[float, ...]] | None:
    """Every process's networks trained in one call each, or None on all processes where one of them cannot.

    `prepared` gives the function that trains this process's networks beside the companions it is handed.
    """
    function = _function()
    try:
        take = prepared() if function is not None else None
    except (TypeError, ValueError):
        # The loop in Python meets the same mistake and reports it.
        take = None
    ready = group.all_gather_bytes(_CANNOT if take is None else _READY)
    if function is None or take is None or _CANNOT in ready:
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
