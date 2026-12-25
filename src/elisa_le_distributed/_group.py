"""The processes that train together, and the collectives they call on each other."""
from __future__ import annotations

import contextlib
import json
from array import array
from ctypes import byref, c_char, c_double, c_int, c_uint8, c_uint64, create_string_buffer
from itertools import accumulate
from math import ceil
from operator import index
from threading import Lock
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar, overload

from ._environment import DEFAULT_PORT, place_and_openness, secret_from_environment
from ._transport_library import transport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from ctypes import Array
    from typing import SupportsIndex

    from typing_extensions import Buffer, Self


_Answer = TypeVar("_Answer")
_Memory = TypeVar("_Memory", bound="Buffer")

# Room for a failure's message from the transport.
_MESSAGE_BYTES: Final = 1024
# Thirty minutes, as PyTorch's process groups wait by default: long enough for a slow epoch between collectives.
DEFAULT_TIMEOUT: Final = 1800.0
# The library's numbers for the routes of a sum.
_SUM_ROUTES: Final = {"auto": 0, "star": 1, "ring": 2}
# What a group does for its processes, which a caller may have a version of its own of.
COLLECTIVES: Final = ("barrier", "broadcast_bytes", "gather_bytes", "all_gather_bytes", "all_reduce_sum", "all_reduce_sum_into",
                      "broadcast_object", "gather_objects", "all_gather_objects")
# The longest start of a Unix-domain socket's path the transport takes: room for the names it adds to it.
_LONGEST_SOCKET_PREFIX: Final = 87
# The numbers a sum adds, by their buffer format: how the library's functions for them end.
_NUMBERS: Final = {"f": "f32", "d": "f64"}


class GroupError(RuntimeError):
    """Joining a group, or a collective, failed: another process stopped, called something else, or did not
    answer in time."""


def _bytes_of(data: Buffer) -> bytes:
    """A copy of the bytes that `data` holds. A number is refused, of which `bytes` would make that many zeros."""
    return bytes(memoryview(data))


def _lying_at(place: int, length: int) -> bytes:
    """A copy of the bytes that the library keeps at `place`."""
    return (c_char * length).from_address(place).raw if length else b""


def _socket_prefix(address: str, port: int) -> bytes:
    """The start of the paths of the Unix-domain sockets that the processes of a group at `address` and `port` meet
    through, or nothing where they meet over TCP, as the library decides: where `address` is not a loopback address, so
    that some process may run on another machine, on Windows, and where the folder for temporary files has too long a path."""
    named, prefix = address.encode(), create_string_buffer(_LONGEST_SOCKET_PREFIX)
    length = transport().elisa_group_meeting_prefix(named, len(named), port, prefix, len(prefix))
    return prefix.raw[:length]


class ProcessGroup:
    """This process's place among `size` processes that train together, and the collectives they share.

    The process of rank 0 listens on `port` at `address`, which every other
    process connects to, so the group forms a star with rank 0 at its
    centre. Every process also connects to the next rank's process, the last
    to rank 0, which forms a ring for large sums. Processes on machines of
    different operating systems and processors join alike; each checks that
    the others speak its version of the protocol. Every process must call
    the same collectives in the same order;
    one that calls another, or passes another size, makes each of them
    raise GroupError rather than mix their data up. A collective waits at
    most `timeout` seconds for any one message.

    When `address` is a loopback address, such as 127.0.0.1, every process
    runs on this machine, and the processes connect through Unix-domain
    sockets in the folder for temporary files rather than through TCP: they
    carry bytes between processes of one machine several times faster. The
    processes must then run as one user, who owns that folder.
    `unix_sockets=False` keeps them on TCP. Windows groups always use TCP.

    With a `secret`, bytes or text of at least 16 bytes that every process
    passes alike, only processes that know it can join. Without one, anyone who
    can reach the port can, so each process then listens only at the address
    through which it reaches the group, rank 0 at `address`.
    `listen_everywhere=True` makes them listen at every address of their
    machines nevertheless, as they do with a secret.

    `ProcessGroup.from_environment()` takes the rank, size, address, port and
    secret from the environment.
    """

    def __init__(self, rank: SupportsIndex, size: SupportsIndex, address: str = "127.0.0.1",
                 port: SupportsIndex = DEFAULT_PORT, *, timeout: float = DEFAULT_TIMEOUT, unix_sockets: bool = True,
                 secret: str | Buffer | None = None, listen_everywhere: bool = False) -> None:
        rank, size, port = index(rank), index(size), index(port)
        if size < 1 or not 0 <= rank < size:
            raise ValueError(f"rank must lie from 0 below size, and size must be at least 1; found {rank} of {size}")
        if not 0 < port < 65536:
            raise ValueError(f"port must lie from 1 to 65535, not {port}")
        if not timeout > 0:
            raise ValueError("timeout must be a positive number of seconds")
        self._rank, self._size, self._lock = rank, size, Lock()
        self._timeout = max(1, ceil(timeout))
        # The library's number for the group, or 0 for none.
        self._number = c_uint64()
        host = address.encode()
        prefix = _socket_prefix(address, port) if unix_sockets else b""
        secret = b"" if secret is None else secret.encode() if isinstance(secret, str) else _bytes_of(secret)
        self._unix_sockets = bool(prefix) and size > 1
        self._message = create_string_buffer(_MESSAGE_BYTES)
        if not transport().elisa_joined_group_open(
                rank, size, host, len(host), port, prefix, len(prefix), secret, len(secret), bool(listen_everywhere),
                self._timeout, None, byref(self._number), 1, self._message, _MESSAGE_BYTES):
            raise GroupError(self._described(self._message))
        # The star's connections, one per rank, and the ring's, from the left-hand neighbour and to the right-hand one. They
        # lie in the library's memory until the group is closed.
        places = (c_uint64 * 4)()
        transport().elisa_joined_group_lend(self._number, places, len(places))
        self._sockets, self._ring = (c_int * size).from_address(places[0]), (c_int * 2).from_address(places[2])

    @classmethod
    def from_environment(cls, *, timeout: float = DEFAULT_TIMEOUT, environment: Mapping[str, str] | None = None,
                         unix_sockets: bool = True) -> Self:
        """The group that RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT describe, or a group of this process alone
        where they are unset. ELISA_GROUP_SECRET holds its secret, and ELISA_GROUP_EVERYWHERE=1 has its processes listen
        everywhere without one."""
        placement, everywhere = place_and_openness(environment)
        return cls(placement.rank, placement.size, placement.address, placement.port, timeout=timeout,
                   unix_sockets=unix_sockets, secret=secret_from_environment(environment),
                   listen_everywhere=everywhere)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._size

    @property
    def unix_sockets(self) -> bool:
        """Whether the processes meet through Unix-domain sockets, rather than over TCP."""
        return self._unix_sockets

    @property
    def is_root(self) -> bool:
        """Whether this is the process of rank 0, which by convention writes files and prints for the group."""
        return self._rank == 0

    def __repr__(self) -> str:
        state = "open" if self._number else "closed"
        return f"ProcessGroup(rank={self._rank}, size={self._size}, {state})"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_number", None):
            self.close()

    def close(self) -> None:
        """Close this process's connections. The other processes see them close."""
        with self._lock:
            if self._number:
                self._sockets, self._ring = (c_int * 0)(), (c_int * 0)()
                transport().elisa_joined_group_close(self._number)
                self._number = c_uint64()

    def barrier(self) -> None:
        """Return once every process of the group has called `barrier`."""
        self._called("barrier")

    def broadcast_bytes(self, data: Buffer | None = None, *, root: SupportsIndex = 0) -> bytes:
        """Every process's copy of the bytes `data` holds on rank `root`; the other processes pass nothing."""
        root, own = self._root(root), b""
        if self._rank == root:
            if data is None:
                raise TypeError(f"rank {root} is the root of the broadcast, so it must pass the bytes to send")
            own = _bytes_of(data)
        found = (c_uint64 * 2)()
        return self._called("spread", root, own, len(own), found, len(found), answer=lambda: _lying_at(*found))

    def gather_bytes(self, data: Buffer) -> list[bytes] | None:
        """Every process's `data`, in rank order, on rank 0; None on the other processes."""
        gathered = self._gathered(data, everyone=False)
        return gathered if self.is_root else None

    def all_gather_bytes(self, data: Buffer) -> list[bytes]:
        """Every process's `data`, in rank order, on every process."""
        return self._gathered(data, everyone=True)

    def all_reduce_sum(self, values: Iterable[float]) -> tuple[float, ...]:
        """Each of `values` summed over every process in FP64, as a tuple, the same bits on every process. Every
        process passes as many values."""
        totals = array("d", values)
        self.all_reduce_sum_into(totals)
        return tuple(totals)

    def all_reduce_sum_into(self, buffer: _Memory, *, method: Literal["auto", "star", "ring"] = "auto") -> _Memory:
        """Replace each number in `buffer` by its sum over every process, the same bits on every process, and
        return `buffer`.

        `buffer` holds FP32 or FP64 numbers in writable, contiguous memory:
        an `array.array` of type "f" or "d", or any other object with such a
        buffer, such as a NumPy array. Every process passes as many numbers,
        of the same type.

        `method` picks the route. "star" adds every process's numbers on rank
        0, in rank order, and sends the totals back: one round trip, but rank
        0 moves every byte. "ring" passes the numbers round the ring in
        2 × (size − 1) steps that each move 1/size of them, so each process
        moves about twice the buffer, however many processes there are.
        "auto", the default, takes the ring from 64 KiB on.
        Each route adds every number in a fixed order, so runs of a group of
        the same size give the same bits; the two orders differ, so the two
        routes may differ in the last bits.
        """
        if method not in _SUM_ROUTES:
            raise ValueError(f"method must be one of {', '.join(_SUM_ROUTES)}, not {method!r}")
        view = memoryview(buffer)
        kind = view.format.lstrip("@=<")
        if kind not in _NUMBERS or view.readonly or not view.c_contiguous:
            raise TypeError("buffer must hold FP32 or FP64 numbers in writable, contiguous memory, such as "
                            "array('f') or array('d')")
        if self._size == 1:
            return buffer
        values = (c_uint8 * view.nbytes).from_buffer(view) if view.nbytes else None
        self._called(f"sum_{_NUMBERS[kind]}", _SUM_ROUTES[method], values, view.nbytes // view.itemsize)
        return buffer

    def _mean(self, value: float, weight: float) -> float:
        """The mean of every process's `value` by its `weight`, the same bits on every process."""
        found = c_double()
        self._called("mean", value, weight, True, byref(found))
        return found.value

    def _without_value(self) -> None:
        """Tell the processes that call `_mean` that this one found no value, so that they are refused too."""
        with contextlib.suppress(GroupError):
            self._called("mean", 0.0, 0.0, False, byref(c_double()))

    def broadcast_object(self, value: object = None, *, root: SupportsIndex = 0) -> Any:  # noqa: ANN401 - as JSON gives it
        """Every process's copy of `value`, which JSON can hold, as rank `root` passed it."""
        encoded = json.dumps(value, allow_nan=False).encode() if self._rank == self._root(root) else None
        return json.loads(self.broadcast_bytes(encoded, root=root))

    def gather_objects(self, value: object) -> list[Any] | None:
        """Every process's `value`, which JSON can hold, in rank order, on rank 0; None on the others."""
        gathered = self.gather_bytes(json.dumps(value, allow_nan=False).encode())
        return None if gathered is None else [json.loads(part) for part in gathered]

    def all_gather_objects(self, value: object) -> list[Any]:
        """Every process's `value`, which JSON can hold, in rank order, on every process."""
        return [json.loads(part) for part in self.all_gather_bytes(json.dumps(value, allow_nan=False).encode())]

    def _root(self, root: SupportsIndex) -> int:
        root = index(root)
        if not 0 <= root < self._size:
            raise ValueError(f"root must be a rank of the group, from 0 below {self._size}, not {root}")
        return root

    def _gathered(self, data: Buffer, *, everyone: bool) -> list[bytes]:
        """What every process gave, on all of them or on rank 0 alone, where the others get nothing that counts."""
        own, lengths, found = _bytes_of(data), (c_uint64 * self._size)(), (c_uint64 * 2)()

        def parts() -> list[bytes]:
            places = accumulate(lengths, initial=found[0])
            return [_lying_at(place, length) for place, length in zip(places, lengths)]

        return self._called("gather", everyone, own, len(own), lengths, self._size, found, len(found), answer=parts)

    @overload
    def _called(self, name: str, *arguments: object) -> None: ...
    @overload
    def _called(self, name: str, *arguments: object, answer: Callable[[], _Answer]) -> _Answer: ...
    def _called(self, name: str, *arguments: object, answer: Callable[[], object] = lambda: None) -> object:
        """Call the collective `elisa_joined_group_{name}`, and return what `answer` reads before the next call."""
        with self._lock:
            self._require_open()
            if not getattr(transport(), f"elisa_joined_group_{name}")(self._number, *arguments, self._message, _MESSAGE_BYTES):
                raise GroupError(self._described(self._message))
            return answer()

    def _lent(self, work: Callable[[int, Array[c_int], int, int], _Answer]) -> _Answer:
        """What `work` returns for this process's rank, the sockets, how many there are and the timeout, which it
        may use until it returns."""
        with self._lock:
            self._require_open()
            return work(self._rank, self._sockets, self._size, self._timeout)

    def _require_open(self) -> None:
        if not self._number:
            raise GroupError(f"rank {self._rank} of {self._size}: the group has been closed")

    def _described(self, message: Array[c_char]) -> str:
        return f"rank {self._rank} of {self._size}: {message.value.decode(errors='replace')}"
