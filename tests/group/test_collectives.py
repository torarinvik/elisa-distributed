"""Every collective gives every process what it promises, for groups of one process and of several."""
from __future__ import annotations

import struct
from threading import Event
from typing import TYPE_CHECKING, TypeVar
import unittest

from elisa_le_distributed import ProcessGroup
from harness import TIMEOUT, free_port, gathered_by_lengths, in_threads

if TYPE_CHECKING:
    from collections.abc import Callable

_Result = TypeVar("_Result")


def collectively(size: int, work: Callable[[ProcessGroup], _Result], unix_sockets: bool = True) -> list[_Result]:
    """What `work(group)` returns on each rank of a new group of `size` processes, one thread each, which meet
    through Unix-domain sockets or over TCP."""
    port = free_port()

    def joined(rank: int) -> _Result:
        with ProcessGroup(rank, size, "localhost", port, timeout=TIMEOUT, unix_sockets=unix_sockets) as group:
            return work(group)

    outcomes = in_threads(size, joined)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    return outcomes


class CollectivesTest(unittest.TestCase):
    """Run by processes of one machine, which meet through Unix-domain sockets."""
    UNIX_SOCKETS = True

    def collectively(self, size: int, work: Callable[[ProcessGroup], _Result]) -> list[_Result]:
        return collectively(size, work, self.UNIX_SOCKETS)

    def test_barrier_returns_on_every_process(self) -> None:
        self.assertEqual(self.collectively(4, lambda group: group.barrier() or group.rank), [0, 1, 2, 3])

    def test_broadcast_gives_every_process_the_roots_bytes(self) -> None:
        for root in range(3):
            with self.subTest(root=root):
                sent = b"from rank %d" % root
                outcomes = self.collectively(3, lambda group: group.broadcast_bytes(
                    sent if group.rank == root else None, root=root))
                self.assertEqual(outcomes, [sent] * 3)

    def test_broadcast_carries_nothing(self) -> None:
        self.assertEqual(self.collectively(2, lambda group: group.broadcast_bytes(b"" if group.is_root else None)),
                         [b"", b""])

    def test_gather_puts_every_process_bytes_on_rank_zero_in_rank_order(self) -> None:
        outcomes = self.collectively(3, lambda group: group.gather_bytes(bytes([65 + group.rank]) * group.rank))
        self.assertEqual(outcomes, [[b"", b"B", b"CC"], None, None])

    def test_a_late_process_does_not_hold_up_the_bytes_of_the_others(self) -> None:
        # Rank 2's bytes are far more than a connection buffers, so its send ends only once rank 0 reads them.
        # Rank 0 hears from every process at once, so it reads them while rank 1 is still away.
        counts = [0, 1, 32 * 1024 * 1024]
        sent = Event()

        def gather(group: ProcessGroup) -> tuple[bool, bytes]:
            read = group.rank != 1 or sent.wait(TIMEOUT / 2)
            gathered = gathered_by_lengths(group, bytes([65 + group.rank]) * counts[group.rank], counts)
            if group.rank == 2:
                sent.set()
            return read, gathered

        outcomes = self.collectively(3, gather)
        self.assertEqual(outcomes[0][1], b"B" + b"C" * counts[2])
        self.assertTrue(outcomes[1][0], "rank 2's bytes were not read while rank 1 was away")

    def test_all_gather_gives_every_process_every_process_bytes(self) -> None:
        outcomes = self.collectively(3, lambda group: group.all_gather_bytes(
            bytes([65 + group.rank]) * (3 - group.rank)))
        self.assertEqual(outcomes, [[b"AAA", b"BB", b"C"]] * 3)

    def test_sums_are_the_same_bits_everywhere_and_added_in_rank_order(self) -> None:
        # In rank order, 1e16 + 1 + 1 rounds to 1e16 twice; any other order could round differently.
        values = {0: [1e16, 0.1], 1: [1.0, 0.2], 2: [1.0, 0.3]}
        outcomes = self.collectively(3, lambda group: group.all_reduce_sum(values[group.rank]))
        expected = ((1e16 + 1.0) + 1.0, (0.1 + 0.2) + 0.3)
        self.assertEqual([struct.pack("<2d", *outcome) for outcome in outcomes], [struct.pack("<2d", *expected)] * 3)

    def test_objects_cross_as_json(self) -> None:
        outcomes = self.collectively(2, lambda group: (group.all_gather_objects({"rank": group.rank}),
                                                  group.gather_objects([group.rank]),
                                                  group.broadcast_object("one" if group.rank == 1 else None, root=1)))
        self.assertEqual(outcomes, [([{"rank": 0}, {"rank": 1}], [[0], [1]], "one"),
                                    ([{"rank": 0}, {"rank": 1}], None, "one")])

    def test_a_group_of_one_process_needs_no_connection(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group:
            group.barrier()
            self.assertEqual(group.broadcast_bytes(b"alone"), b"alone")
            self.assertEqual(group.gather_bytes(b"x"), [b"x"])
            self.assertEqual(group.all_gather_bytes(b"y"), [b"y"])
            self.assertEqual(group.all_reduce_sum([1.5, -2.0]), (1.5, -2.0))

    def test_a_number_is_no_bytes(self) -> None:
        """`bytes` makes that many zeros of it, which as a secret anyone could guess."""
        with self.assertRaises(TypeError):
            ProcessGroup(0, 1, port=free_port(), secret=20)  # type: ignore[arg-type]  # which it refuses
        with ProcessGroup(0, 1, port=free_port()) as group:
            for moved in (group.broadcast_bytes, group.gather_bytes, group.all_gather_bytes):
                with self.subTest(moved=moved.__name__), self.assertRaises(TypeError):
                    moved(20)  # type: ignore[arg-type]  # which it refuses
            with self.assertRaisesRegex(TypeError, "rank 0 is the root of the broadcast"):
                group.broadcast_bytes()

    def test_large_messages_arrive_whole(self) -> None:
        payload = bytes(range(256)) * 40000
        outcomes = self.collectively(3, lambda group: group.broadcast_bytes(
            payload if group.rank == 2 else None, root=2))
        self.assertTrue(all(outcome == payload for outcome in outcomes))


class CollectivesOverTcpTest(CollectivesTest):
    """The same collectives over TCP, as processes of several machines meet."""
    UNIX_SOCKETS = False


if __name__ == "__main__":
    unittest.main()
