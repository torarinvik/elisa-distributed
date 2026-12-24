"""The processes that train together, and the collectives they call on each other."""
from __future__ import annotations

import ipaddress
import json
import os
import struct
import sys
import tempfile
from array import array
from ctypes import c_double, c_float, c_int, c_uint8, c_uint64, create_string_buffer
from math import ceil
from operator import index
from threading import Lock
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar

from ._environment import DEFAULT_PORT, listens_everywhere, placement_from_environment, secret_from_environment
from ._transport_library import transport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from ctypes import Array, c_char
    from typing import SupportsIndex

    from typing_extensions import Buffer, Self

    from ._types import Numbers

_Answer = TypeVar("_Answer")
_Memory = TypeVar("_Memory", bound="Buffer")

# Room for a failure's message from the transport.
_MESSAGE_BYTES: Final = 1024
# Thirty minutes, as PyTorch's process groups wait by default: long enough for a slow epoch between collectives.
DEFAULT_TIMEOUT: Final = 1800.0
# How a length crosses between processes: eight bytes, little-endian.
_LENGTH: Final = struct.Struct("<Q")
# From this many bytes on, `all_reduce_sum_into` passes a sum round the ring rather than through rank 0: below it,
# the star's single round trip beats the ring's 2 × (size − 1) steps.
RING_THRESHOLD: Final = 64 * 1024
_SUM_METHODS: Final = ("auto", "star", "ring")
# What a group does for its processes, which a caller may have a version of its own of.
COLLECTIVES: Final = ("barrier", "broadcast_bytes", "gather_bytes", "all_gather_bytes", "all_reduce_sum", "all_reduce_sum_into",
                      "broadcast_object", "gather_objects", "all_gather_objects")
# The longest start of a Unix-domain socket's path the transport takes: room for the names it adds to it.
_LONGEST_SOCKET_PREFIX: Final = 87
# The numbers a sum adds, by their buffer format: the C type and the suffix of the transport's entry points.
_NUMBERS: Final[dict[str, tuple[type[c_float] | type[c_double], str]]] = {"f": (c_float, "f32"), "d": (c_double, "f64")}


class GroupError(RuntimeError):
    """Joining a group, or a collective, failed: another process stopped, called something else, or did not
    answer in time."""


def _view(values: Numbers | None) -> tuple[Numbers | None, int]:
    """A view of `values` for the transport: where they start and how many there are. A ctypes array, or None for
    an empty view."""
    return (None, 0) if values is None or not len(values) else (values, len(values))


def _bytes_in(data: bytes) -> Array[c_uint8] | None:
    """A writable ctypes copy of `data`, or None where it is empty."""
    return (c_uint8 * len(data)).from_buffer_copy(data) if len(data) else None


def _bytes_of(data: Buffer) -> bytes:
    """A copy of the bytes that `data` holds. A number is refused, of which `bytes` would make that many zeros."""
    return bytes(memoryview(data))


def _is_loopback(address: str) -> bool:
    """Whether `address` says that every process runs on this machine. The name of a machine never does, although it
    may stand for a loopback address there, since it stands for another elsewhere."""
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return address == "localhost"


def _socket_prefix(address: str, port: int) -> bytes:
    """The start of the paths of the Unix-domain sockets that the processes of a group at `address` and `port` meet
    through, or nothing where they meet over TCP: where `address` is not a loopback address, so that some process
    may run on another machine, on Windows, and where the folder for temporary files has too long a path. The
    user's number and the port make the paths differ between groups of this machine."""
    if sys.platform == "win32" or not _is_loopback(address):
        return b""
    prefix = os.fsencode(os.path.join(tempfile.gettempdir(), f"elisa-{os.getuid()}-{port}"))
    return prefix if len(prefix) <= _LONGEST_SOCKET_PREFIX else b""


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
        # The star's connections, one per rank, and the ring's, from the left-hand neighbour and to the right-hand one.
        self._sockets = (c_int * size)(*([-1] * size))
        self._ring = (c_int * 2)(-1, -1)
        self._open = False
        self._block_sums: Array[c_double] | tuple[()] = ()
        self._block_scratch: Array[c_double] | tuple[()] = ()
        self._block_loss = (c_double * 1)()
        host = address.encode()
        prefix = _socket_prefix(address, port) if unix_sockets else b""
        secret = b"" if secret is None else secret.encode() if isinstance(secret, str) else _bytes_of(secret)
        self._unix_sockets = bool(prefix) and size > 1
        message = create_string_buffer(_MESSAGE_BYTES)
        places = (c_uint64 * size)()
        if not transport().elisa_group_join(rank, host, len(host), port, prefix, len(prefix), secret, len(secret),
                                            bool(listen_everywhere), self._timeout, None, self._sockets, size, self._ring,
                                            2, places, size, message, len(message)):
            self._closed_connections()
            raise GroupError(self._described(message))
        self._message = message
        self._open = True

    @classmethod
    def from_environment(cls, *, timeout: float = DEFAULT_TIMEOUT, environment: Mapping[str, str] | None = None,
                         unix_sockets: bool = True) -> Self:
        """The group that RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT describe, or a group of this process alone
        where they are unset. ELISA_GROUP_SECRET holds its secret, and ELISA_GROUP_EVERYWHERE=1 has its processes listen
        everywhere without one."""
        placement = placement_from_environment(environment)
        return cls(placement.rank, placement.size, placement.address, placement.port, timeout=timeout,
                   unix_sockets=unix_sockets, secret=secret_from_environment(environment),
                   listen_everywhere=listens_everywhere(environment))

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
        state = "open" if self._open else "closed"
        return f"ProcessGroup(rank={self._rank}, size={self._size}, {state})"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_open", False):
            self.close()

    def close(self) -> None:
        """Close this process's connections. The other processes see them close."""
        with self._lock:
            if self._open:
                self._closed_connections()
                self._open = False
                self._block_sums = self._block_scratch = ()

    def barrier(self) -> None:
        """Return once every process of the group has called `barrier`."""
        self._called("elisa_group_barrier", self._timeout)

    def broadcast_bytes(self, data: Buffer | None = None, *, root: SupportsIndex = 0) -> bytes:
        """Every process's copy of the bytes `data` holds on rank `root`; the other processes pass nothing."""
        root, sent = self._root(root), None
        if self._rank == root:
            if data is None:
                raise TypeError(f"rank {root} is the root of the broadcast, so it must pass the bytes to send")
            sent = _bytes_of(data)
        length = bytearray(_LENGTH.size if sent is None else _LENGTH.pack(len(sent)))
        self._broadcast(length, root)
        payload = bytearray(_LENGTH.unpack(length)[0] if sent is None else sent)
        self._broadcast(payload, root)
        return bytes(payload)

    def gather_bytes(self, data: Buffer) -> list[bytes] | None:
        """Every process's `data`, in rank order, on rank 0; None on the other processes."""
        data = _bytes_of(data)
        if self._size == 1:
            return [data]
        lengths = self._gathered(_LENGTH.pack(len(data)), [_LENGTH.size] * self._size, "elisa_group_gather")
        counts = ([_LENGTH.unpack_from(lengths, position * _LENGTH.size)[0] for position in range(self._size)]
                  if self.is_root else [len(data) if position == self._rank else 0 for position in range(self._size)])
        gathered = self._gathered(data, counts, "elisa_group_gather")
        return self._split(gathered, counts) if self.is_root else None

    def _tree_doubles(self, local: array[float], incoming: array[float], stride: int) -> None:
        """Transfer a fixed-size state along one level of the binary tree."""
        if local.typecode != "d" or incoming.typecode != "d" or not local or local is incoming:
            raise ValueError("expected distinct nonempty double arrays")
        if len(local) != len(incoming) or not 0 < stride < self._size:
            raise ValueError("invalid tree layout")
        buffer = c_double * len(local)
        self._called("elisa_group_tree", self._ring, 2, self._timeout, stride,
                     *_view(buffer.from_buffer(local)), *_view(buffer.from_buffer(incoming)))

    def _pair_doubles(self, local: array[float]) -> array[float] | None:
        """Receive a private copy of the next odd rank's state on each paired even rank."""
        if local.typecode != "d" or not local:
            raise ValueError("expected nonempty double array")
        received = destination = None
        if self._rank % 2 == 0 and self._rank + 1 < self._size:
            received = array("d", [0.0]) * len(local)
            destination = (c_double * len(local)).from_buffer(received)
        source = (c_double * len(local)).from_buffer(local)
        self._called("elisa_group_pair", self._ring, 2, self._timeout, *_view(source), *_view(destination))
        return received

    def _gather_equal_doubles(self, local: array[float], *, paired: bool = False) -> array[float] | None:
        """Gather private FP64 work arrays after agreeing on their layout."""
        if local.typecode != "d" or not local:
            raise ValueError("expected nonempty double array")
        if self._size == 1:
            return local
        length = len(local) * local.itemsize
        step = 2 if paired else 1
        count = len(range(0, self._size, step))
        lengths = (c_uint64 * self._size)(*(0 if i % step else length for i in range(self._size)))
        source = None if self._rank % step else (c_uint8 * length).from_buffer(local)
        gathered = destination = None
        if self.is_root:
            gathered = array("d", [0.0]) * (len(local) * count)
            destination = (c_uint8 * (length * count)).from_buffer(gathered)
        self._called("elisa_group_gather", self._timeout, *_view(source), *_view(destination),
                     lengths, self._size)
        return gathered

    def all_gather_bytes(self, data: Buffer) -> list[bytes]:
        """Every process's `data`, in rank order, on every process."""
        data = _bytes_of(data)
        lengths = self._gathered(_LENGTH.pack(len(data)), [_LENGTH.size] * self._size, "elisa_group_all_gather")
        counts = [_LENGTH.unpack_from(lengths, position * _LENGTH.size)[0] for position in range(self._size)]
        return self._split(self._gathered(data, counts, "elisa_group_all_gather"), counts)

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
        "auto", the default, takes the ring from RING_THRESHOLD bytes on.
        Each route adds every number in a fixed order, so runs of a group of
        the same size give the same bits; the two orders differ, so the two
        routes may differ in the last bits.
        """
        if method not in _SUM_METHODS:
            raise ValueError(f"method must be one of {', '.join(_SUM_METHODS)}, not {method!r}")
        view = memoryview(buffer)
        kind = view.format.lstrip("@=<")
        if kind not in _NUMBERS or view.readonly or not view.c_contiguous:
            raise TypeError("buffer must hold FP32 or FP64 numbers in writable, contiguous memory, such as "
                            "array('f') or array('d')")
        if self._size == 1:
            return buffer
        number, suffix = _NUMBERS[kind]
        count = view.nbytes // view.itemsize
        values = (number * count).from_buffer(view) if count else None
        if method == "ring" or (method == "auto" and view.nbytes >= RING_THRESHOLD):
            scratch = (number * -(-count // self._size))() if count else None
            self._called(f"elisa_group_ring_sum_{suffix}", self._ring, 2, self._timeout, *_view(values),
                         *_view(scratch))
        else:
            arrivals = (number * count)() if count and self.is_root else None
            self._called(f"elisa_group_star_sum_{suffix}", *_view(values), *_view(arrivals))
        return buffer

    def _exchange_block(self, share: int, batch: int, gradient: array[float], calibration: array[float], loss: float
                        ) -> float:
        """Lend a paused block and contiguous FP64 workspace for one native reduction."""
        count = len(gradient) + 2 * (len(calibration) // 3) + 1
        use_ring = count * 8 >= RING_THRESHOLD
        room = -(-count // self._size) if use_ring else count if self.is_root else 0
        gradients = (c_float * len(gradient)).from_buffer(gradient)
        statistics = (c_float * len(calibration)).from_buffer(calibration)
        with self._lock:
            self._require_open()
            # The transport overwrites every used element. Lend only the active
            # prefix, especially when a gradient block is followed by replay.
            if len(self._block_sums) < count:
                self._block_sums = (c_double * count)()
            if len(self._block_scratch) < room:
                self._block_scratch = (c_double * room)()
            self._block_loss[0] = loss
            arguments = (self._ring, 2, self._timeout, use_ring, share, batch, *_view(gradients), *_view(statistics),
                         self._block_loss, 1, self._block_sums, count, self._block_scratch if room else None, room)
            self._call_locked(transport().elisa_group_exchange_block, arguments)
            return self._block_loss[0]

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

    def _broadcast(self, values: bytearray, root: int) -> None:
        """Fill `values`, a bytearray of the same length on every process, with rank `root`'s."""
        buffer = (c_uint8 * len(values)).from_buffer(values) if len(values) else None
        self._called("elisa_group_broadcast", root, *_view(buffer))

    def _gathered(self, data: bytes, counts: Sequence[int],
                  entry: Literal["elisa_group_gather", "elisa_group_all_gather"]) -> bytes:
        """The bytes a gather through `entry` leaves, where rank `r` sends `counts[r]` bytes."""
        lengths = (c_uint64 * self._size)(*counts)
        room = sum(counts) if self.is_root or entry == "elisa_group_all_gather" else 0
        gathered = (c_uint8 * room)() if room else None
        self._called(entry, self._timeout, *_view(_bytes_in(data)), *_view(gathered), lengths, self._size)
        return bytes(gathered) if gathered is not None else b""

    @staticmethod
    def _split(gathered: bytes, counts: Sequence[int]) -> list[bytes]:
        starts = [sum(counts[:position]) for position in range(len(counts))]
        return [gathered[start:start + count] for start, count in zip(starts, counts)]

    def _called(self, entry: str, *arguments: object) -> None:
        """Call the collective `entry` with this process's rank and sockets ahead of `arguments`."""
        with self._lock:
            self._require_open()
            self._call_locked(getattr(transport(), entry), arguments)

    def _lent(self, work: Callable[[int, Array[c_int], int, int], _Answer]) -> _Answer:
        """What `work` returns for this process's rank, the sockets, how many there are and the timeout, which it
        may use until it returns."""
        with self._lock:
            self._require_open()
            return work(self._rank, self._sockets, self._size, self._timeout)

    def _require_open(self) -> None:
        if not self._open:
            raise GroupError(f"rank {self._rank} of {self._size}: the group has been closed")

    def _call_locked(self, function: Callable[..., int], arguments: tuple[object, ...]) -> None:
        if not function(self._rank, self._sockets, self._size, *arguments, self._message, _MESSAGE_BYTES):
            raise GroupError(self._described(self._message))

    def _closed_connections(self) -> None:
        transport().elisa_group_close(self._sockets, self._size)
        transport().elisa_group_close(self._ring, 2)

    def _described(self, message: Array[c_char]) -> str:
        return f"rank {self._rank} of {self._size}: {message.value.decode(errors='replace')}"
