"""The processes that train together, and the collectives they call on each other."""
from array import array
from ctypes import c_double, c_int, c_uint8, c_uint64, create_string_buffer
import json
from math import ceil
from operator import index
import socket
import struct
from threading import Lock

from ._environment import DEFAULT_PORT, placement_from_environment
from ._transport import transport

# Room for a failure's message from the transport.
_MESSAGE_BYTES = 1024
# Thirty minutes, as PyTorch's process groups wait by default: long enough for a slow epoch between collectives.
DEFAULT_TIMEOUT = 1800.0
# How a length crosses between processes: eight bytes, little-endian.
_LENGTH = struct.Struct("<Q")


class GroupError(RuntimeError):
    """Joining a group, or a collective, failed: another process stopped, called something else, or did not
    answer in time."""


def _view(values):
    """A view of `values` for the transport: where they start and how many there are. A ctypes array, or None for
    an empty view."""
    return (None, 0) if values is None or not len(values) else (values, len(values))


def _bytes_in(data):
    """A writable ctypes copy of `data`, or None where it is empty."""
    return (c_uint8 * len(data)).from_buffer_copy(data) if len(data) else None


class ProcessGroup:
    """This process's place among `size` processes that train together, and the collectives they share.

    The process of rank 0 listens on `port` at `address`, which every other
    process connects to, so the group forms a star with rank 0 at its
    centre. Every process must call the same collectives in the same order;
    one that calls another, or passes another size, makes each of them
    raise GroupError rather than mix their data up. A collective waits at
    most `timeout` seconds for any one message.

    `ProcessGroup.from_environment()` takes the rank, size, address and port
    that a launcher put in the environment.
    """

    def __init__(self, rank, size, address="127.0.0.1", port=DEFAULT_PORT, *, timeout=DEFAULT_TIMEOUT):
        rank, size, port = index(rank), index(size), index(port)
        if size < 1 or not 0 <= rank < size:
            raise ValueError(f"rank must lie from 0 below size, and size must be at least 1; found {rank} of {size}")
        if not 0 < port < 65536:
            raise ValueError(f"port must lie from 1 to 65535, not {port}")
        if not timeout > 0:
            raise ValueError("timeout must be a positive number of seconds")
        self._rank, self._size, self._lock = rank, size, Lock()
        self._sockets = (c_int * size)(*([-1] * size))
        self._open = False
        host = socket.gethostbyname(address).encode("ascii")
        message = create_string_buffer(_MESSAGE_BYTES)
        if not transport().elisa_group_connect(rank, host, len(host), port, max(1, ceil(timeout)), self._sockets, size,
                                               message, len(message)):
            transport().elisa_group_close(self._sockets, size)
            raise GroupError(self._described(message))
        self._open = True

    @classmethod
    def from_environment(cls, *, timeout=DEFAULT_TIMEOUT, environment=None):
        """The group that RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT describe, or a group of this process alone
        where they are unset."""
        placement = placement_from_environment(environment)
        return cls(placement.rank, placement.size, placement.address, placement.port, timeout=timeout)

    @property
    def rank(self):
        return self._rank

    @property
    def size(self):
        return self._size

    @property
    def is_root(self):
        """Whether this is the process of rank 0, which by convention writes files and prints for the group."""
        return self._rank == 0

    def __repr__(self):
        state = "open" if self._open else "closed"
        return f"ProcessGroup(rank={self._rank}, size={self._size}, {state})"

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def __del__(self):
        if getattr(self, "_open", False):
            self.close()

    def close(self):
        """Close this process's connections. The other processes see them close."""
        with self._lock:
            if self._open:
                transport().elisa_group_close(self._sockets, self._size)
                self._open = False

    def barrier(self):
        """Return once every process of the group has called `barrier`."""
        self._called("elisa_group_barrier")

    def broadcast_bytes(self, data=None, *, root=0):
        """Every process's copy of the bytes `data` holds on rank `root`; the other processes pass nothing."""
        root = self._root(root)
        if self._rank == root:
            data = bytes(data)
        length = bytearray(_LENGTH.pack(len(data)) if self._rank == root else _LENGTH.size)
        self._broadcast(length, root)
        payload = bytearray(data) if self._rank == root else bytearray(_LENGTH.unpack(length)[0])
        self._broadcast(payload, root)
        return bytes(payload)

    def gather_bytes(self, data):
        """Every process's `data`, in rank order, on rank 0; None on the other processes."""
        data = bytes(data)
        if self._size == 1:
            return [data]
        lengths = self._gathered(_LENGTH.pack(len(data)), [_LENGTH.size] * self._size, "elisa_group_gather")
        counts = ([_LENGTH.unpack_from(lengths, position * _LENGTH.size)[0] for position in range(self._size)]
                  if self.is_root else [len(data) if position == self._rank else 0 for position in range(self._size)])
        gathered = self._gathered(data, counts, "elisa_group_gather")
        return self._split(gathered, counts) if self.is_root else None

    def all_gather_bytes(self, data):
        """Every process's `data`, in rank order, on every process."""
        data = bytes(data)
        lengths = self._gathered(_LENGTH.pack(len(data)), [_LENGTH.size] * self._size, "elisa_group_all_gather")
        counts = [_LENGTH.unpack_from(lengths, position * _LENGTH.size)[0] for position in range(self._size)]
        return self._split(self._gathered(data, counts, "elisa_group_all_gather"), counts)

    def all_reduce_sum(self, values):
        """Each of `values` summed over every process, the same bits on every process: rank 0 adds the processes'
        values in rank order. Every process passes as many values."""
        totals = array("d", values)
        sums = (c_double * len(totals)).from_buffer(totals) if len(totals) else None
        arrivals = (c_double * len(totals))() if len(totals) and self.is_root else None
        self._called("elisa_group_all_reduce_sum", *_view(sums), *_view(arrivals))
        return tuple(totals)

    def broadcast_object(self, value=None, *, root=0):
        """Every process's copy of `value`, which JSON can hold, as rank `root` passed it."""
        encoded = json.dumps(value, allow_nan=False).encode() if self._rank == self._root(root) else None
        return json.loads(self.broadcast_bytes(encoded, root=root))

    def gather_objects(self, value):
        """Every process's `value`, which JSON can hold, in rank order, on rank 0; None on the others."""
        gathered = self.gather_bytes(json.dumps(value, allow_nan=False).encode())
        return None if gathered is None else [json.loads(part) for part in gathered]

    def all_gather_objects(self, value):
        """Every process's `value`, which JSON can hold, in rank order, on every process."""
        return [json.loads(part) for part in self.all_gather_bytes(json.dumps(value, allow_nan=False).encode())]

    def _root(self, root):
        root = index(root)
        if not 0 <= root < self._size:
            raise ValueError(f"root must be a rank of the group, from 0 below {self._size}, not {root}")
        return root

    def _broadcast(self, values, root):
        """Fill `values`, a bytearray of the same length on every process, with rank `root`'s."""
        buffer = (c_uint8 * len(values)).from_buffer(values) if len(values) else None
        self._called("elisa_group_broadcast", root, *_view(buffer))

    def _gathered(self, data, counts, entry):
        """The bytes a gather through `entry` leaves, where rank `r` sends `counts[r]` bytes."""
        lengths = (c_uint64 * self._size)(*counts)
        room = sum(counts) if self.is_root or entry == "elisa_group_all_gather" else 0
        gathered = (c_uint8 * room)() if room else None
        self._called(entry, *_view(_bytes_in(data)), *_view(gathered), lengths, self._size)
        return bytes(gathered) if gathered is not None else b""

    @staticmethod
    def _split(gathered, counts):
        starts = [sum(counts[:position]) for position in range(len(counts))]
        return [gathered[start:start + count] for start, count in zip(starts, counts)]

    def _called(self, entry, *arguments):
        """Call the collective `entry` with this process's rank and sockets ahead of `arguments`."""
        message = create_string_buffer(_MESSAGE_BYTES)
        with self._lock:
            if not self._open:
                raise GroupError(f"rank {self._rank} of {self._size}: the group has been closed")
            if not getattr(transport(), entry)(self._rank, self._sockets, self._size, *arguments, message,
                                               len(message)):
                raise GroupError(self._described(message))

    def _described(self, message):
        return f"rank {self._rank} of {self._size}: {message.value.decode(errors='replace')}"
