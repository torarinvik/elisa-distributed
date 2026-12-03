"""Every collective gives every process what it promises, for groups of one process and of several."""
import struct
import unittest

from elisa_le_distributed import ProcessGroup
from harness import TIMEOUT, free_port, in_threads


def collectively(size, work):
    """What `work(group)` returns on each rank of a new group of `size` processes, one thread each."""
    port = free_port()

    def joined(rank):
        with ProcessGroup(rank, size, "localhost", port, timeout=TIMEOUT) as group:
            return work(group)

    outcomes = in_threads(size, joined)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    return outcomes


class CollectivesTest(unittest.TestCase):
    def test_barrier_returns_on_every_process(self):
        self.assertEqual(collectively(4, lambda group: group.barrier() or group.rank), [0, 1, 2, 3])

    def test_broadcast_gives_every_process_the_roots_bytes(self):
        for root in range(3):
            with self.subTest(root=root):
                sent = b"from rank %d" % root
                outcomes = collectively(3, lambda group: group.broadcast_bytes(sent if group.rank == root else None,
                                                                               root=root))
                self.assertEqual(outcomes, [sent] * 3)

    def test_broadcast_carries_nothing(self):
        self.assertEqual(collectively(2, lambda group: group.broadcast_bytes(b"" if group.is_root else None)),
                         [b"", b""])

    def test_gather_puts_every_process_bytes_on_rank_zero_in_rank_order(self):
        outcomes = collectively(3, lambda group: group.gather_bytes(bytes([65 + group.rank]) * group.rank))
        self.assertEqual(outcomes, [[b"", b"B", b"CC"], None, None])

    def test_all_gather_gives_every_process_every_process_bytes(self):
        outcomes = collectively(3, lambda group: group.all_gather_bytes(bytes([65 + group.rank]) * (3 - group.rank)))
        self.assertEqual(outcomes, [[b"AAA", b"BB", b"C"]] * 3)

    def test_sums_are_the_same_bits_everywhere_and_added_in_rank_order(self):
        # In rank order, 1e16 + 1 + 1 rounds to 1e16 twice; any other order could round differently.
        values = {0: [1e16, 0.1], 1: [1.0, 0.2], 2: [1.0, 0.3]}
        outcomes = collectively(3, lambda group: group.all_reduce_sum(values[group.rank]))
        expected = ((1e16 + 1.0) + 1.0, (0.1 + 0.2) + 0.3)
        self.assertEqual([struct.pack("<2d", *outcome) for outcome in outcomes], [struct.pack("<2d", *expected)] * 3)

    def test_objects_cross_as_json(self):
        outcomes = collectively(2, lambda group: (group.all_gather_objects({"rank": group.rank}),
                                                  group.gather_objects([group.rank]),
                                                  group.broadcast_object("one" if group.rank == 1 else None, root=1)))
        self.assertEqual(outcomes, [([{"rank": 0}, {"rank": 1}], [[0], [1]], "one"),
                                    ([{"rank": 0}, {"rank": 1}], None, "one")])

    def test_a_group_of_one_process_needs_no_connection(self):
        with ProcessGroup(0, 1, port=free_port()) as group:
            group.barrier()
            self.assertEqual(group.broadcast_bytes(b"alone"), b"alone")
            self.assertEqual(group.gather_bytes(b"x"), [b"x"])
            self.assertEqual(group.all_gather_bytes(b"y"), [b"y"])
            self.assertEqual(group.all_reduce_sum([1.5, -2.0]), (1.5, -2.0))

    def test_large_messages_arrive_whole(self):
        payload = bytes(range(256)) * 40000
        outcomes = collectively(3, lambda group: group.broadcast_bytes(payload if group.rank == 2 else None, root=2))
        self.assertTrue(all(outcome == payload for outcome in outcomes))


if __name__ == "__main__":
    unittest.main()
