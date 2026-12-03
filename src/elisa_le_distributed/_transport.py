"""The native transport, loaded once per process, with the C signatures of its entry points."""
from ctypes import CDLL, c_int, c_size_t, c_uint16, c_uint32, c_void_p
from pathlib import Path
import sys
from threading import Lock

# An Elisa view parameter crosses the C interface as where its values start and how many there are.
VIEW = [c_void_p, c_size_t]

_LOADED = None
_LOADING = Lock()


def transport():
    """The native transport library, loaded the first time it is asked for."""
    global _LOADED
    with _LOADING:
        if _LOADED is None:
            _LOADED = _declared(_opened())
        return _LOADED


def _opened():
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    library = Path(__file__).with_name("_transport" + extension)
    try:
        return CDLL(str(library))
    except OSError as error:
        raise RuntimeError(f"unable to load the native transport; build it with make: {error}") from error


def _declared(native):
    """`native` with every entry point's C signature: the rank, the group's sockets as a view, what the call
    moves, and the room for a failure's message, a view too."""
    native.elisa_group_connect.argtypes = [c_uint32, *VIEW, c_uint16, c_uint32, *VIEW, *VIEW]
    native.elisa_group_close.argtypes = [*VIEW]
    native.elisa_group_close.restype = None
    native.elisa_group_barrier.argtypes = [c_uint32, *VIEW, *VIEW]
    native.elisa_group_broadcast.argtypes = [c_uint32, *VIEW, c_uint32, *VIEW, *VIEW]
    for name in ("elisa_group_gather", "elisa_group_all_gather"):
        getattr(native, name).argtypes = [c_uint32, *VIEW, *VIEW, *VIEW, *VIEW, *VIEW]
    native.elisa_group_all_reduce_sum.argtypes = [c_uint32, *VIEW, *VIEW, *VIEW, *VIEW]
    for name in ("elisa_group_connect", "elisa_group_barrier", "elisa_group_broadcast", "elisa_group_gather",
                 "elisa_group_all_gather", "elisa_group_all_reduce_sum"):
        getattr(native, name).restype = c_int
    return native
