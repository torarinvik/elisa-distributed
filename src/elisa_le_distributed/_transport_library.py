"""The native transport, loaded once per process, with the C signatures of its entry points."""
from __future__ import annotations

import sys
from ctypes import CDLL, c_double, c_int, c_size_t, c_uint16, c_uint32, c_uint64, c_void_p
from pathlib import Path
from threading import Lock
from typing import Final

# An Elisa view parameter crosses the C interface as where its values start and how many there are.
VIEW: Final = (c_void_p, c_size_t)

_LOADED: CDLL | None = None
_LOADING = Lock()


def transport() -> CDLL:
    """The native transport library, loaded the first time it is asked for."""
    global _LOADED
    with _LOADING:
        if _LOADED is None:
            _LOADED = _declared(_opened())
        return _LOADED


def _opened() -> CDLL:
    try:
        return checked(library_path("_transport"), "make")
    except OSError as error:
        raise RuntimeError(f"unable to load the native transport; build it with make: {error}") from error


# The version of the C interface that this package calls.
_ABI_VERSION: Final = 1


def library_path(stem: str) -> Path:
    """Where the library of this name lies on this system, whether or not it has been built."""
    return Path(__file__).with_name(stem + {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so"))


def checked(path: Path, command: str) -> CDLL:
    """The library at `path`, which `command` builds, once it is found to have the C interface this package calls."""
    library = CDLL(str(path))
    version = getattr(library, "elisa_distributed_abi_version", None)
    if version is not None:
        version.argtypes, version.restype = [], c_uint32
    if version is None or version() != _ABI_VERSION:
        raise RuntimeError(f"{path.name} was built for another version of this package: build it again with `{command}`")
    return library


def _declared(native: CDLL) -> CDLL:
    """`native` with every entry point's C signature: the rank, the group's sockets as a view, what the call
    moves, and the room for a failure's message, a view too."""
    native.elisa_group_protocol_version.argtypes = []
    native.elisa_group_protocol_version.restype = c_uint32
    native.elisa_group_place.argtypes = [*VIEW, c_void_p, *VIEW, *VIEW]
    native.elisa_group_share.argtypes = [c_uint64, c_uint32, c_uint32, c_void_p]
    native.elisa_group_owner.argtypes = [c_uint64, c_uint32, c_uint64]
    native.elisa_group_owner.restype = c_uint32
    native.elisa_group_meeting_prefix.argtypes = [*VIEW, c_uint16, *VIEW]
    native.elisa_group_meeting_prefix.restype = c_size_t
    native.elisa_group_join.argtypes = [c_uint32, *VIEW, c_uint16, *VIEW, *VIEW, c_uint32, c_uint32, c_void_p, *VIEW,
                                        *VIEW, *VIEW, *VIEW]
    native.elisa_group_exchange_block.argtypes = [
        c_uint32, *VIEW, *VIEW, c_uint32, c_uint32, c_size_t, c_size_t, *VIEW, *VIEW, *VIEW, *VIEW, *VIEW, *VIEW
    ]
    native.elisa_group_exchange_block.restype = c_int
    native.elisa_group_close.argtypes = [*VIEW]
    native.elisa_group_close.restype = None
    native.elisa_group_barrier.argtypes = [c_uint32, *VIEW, c_uint32, *VIEW]
    native.elisa_group_broadcast.argtypes = [c_uint32, *VIEW, c_uint32, *VIEW, *VIEW]
    for name in ("elisa_group_gather", "elisa_group_all_gather"):
        getattr(native, name).argtypes = [c_uint32, *VIEW, c_uint32, *VIEW, *VIEW, *VIEW, *VIEW]
    native.elisa_group_sum_route.argtypes = [c_uint32, c_uint64]
    native.elisa_group_sum_route.restype = c_uint32
    native.elisa_group_sum_room.argtypes = [c_uint32, c_uint32, c_uint32, c_size_t, c_size_t]
    native.elisa_group_sum_room.restype = c_size_t
    native.elisa_group_mean.argtypes = [c_uint32, *VIEW, c_double, c_double, c_uint32, c_void_p, *VIEW]
    native.elisa_group_tree.argtypes = [c_uint32, *VIEW, *VIEW, c_uint32, c_uint32, *VIEW, *VIEW, *VIEW]
    native.elisa_group_pair.argtypes = [c_uint32, *VIEW, *VIEW, c_uint32, *VIEW, *VIEW, *VIEW]
    for name in ("elisa_group_sum_f32", "elisa_group_sum_f64"):
        getattr(native, name).argtypes = [c_uint32, *VIEW, *VIEW, c_uint32, c_uint32, *VIEW, *VIEW, *VIEW]
    for name in ("elisa_group_join", "elisa_group_barrier", "elisa_group_broadcast", "elisa_group_gather", "elisa_group_all_gather",
                 "elisa_group_sum_f32", "elisa_group_sum_f64", "elisa_group_pair", "elisa_group_tree", "elisa_group_place",
                 "elisa_group_share", "elisa_group_mean"):
        getattr(native, name).restype = c_int
    return native


def protocol_version() -> int:
    """The version of the wire protocol this transport speaks. Processes of a group must all speak the same one;
    a process of another version is turned away when it joins."""
    return transport().elisa_group_protocol_version()
