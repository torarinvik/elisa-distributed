"""Sums round the ring: every process ends with the same bits, added in a fixed order, for any length and type."""
from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Literal
import unittest

from elisa_le_distributed import GroupError, ProcessGroup
from harness import TIMEOUT, free_port, in_threads

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

Method = Literal["auto", "star", "ring"]
# The bytes from which "auto" takes the ring.
RING_BYTES = 64 * 1024
METHODS: tuple[Method, ...] = ("auto", "star", "ring")


def summed(size: int, values_of: Callable[[int], Sequence[float]], *, method: Method = "ring",
           typecode: Literal["f", "d"] = "d", repeats: int = 1, unix_sockets: bool = True) -> list[list[list[float]]]:
    """Each rank's buffers after `repeats` sums of `values_of(rank)` in a group of `size`, as lists."""
    port = free_port()

    def run(rank: int) -> list[list[float]]:
        with ProcessGroup(rank, size, port=port, timeout=TIMEOUT, unix_sockets=unix_sockets) as group:
            return [list(group.all_reduce_sum_into(array(typecode, values_of(rank)), method=method))
                    for _ in range(repeats)]

    outcomes = in_threads(size, run)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    return outcomes


def bits(values: Iterable[float], typecode: Literal["f", "d"] = "d") -> bytes:
    return array(typecode, values).tobytes()


class RingSumTest(unittest.TestCase):
    """Run by processes of one machine, which meet through Unix-domain sockets."""
    UNIX_SOCKETS = True

    def summed(self, size: int, values_of: Callable[[int], Sequence[float]], *, method: Method = "ring",
               typecode: Literal["f", "d"] = "d", repeats: int = 1) -> list[list[list[float]]]:
        return summed(size, values_of, method=method, typecode=typecode, repeats=repeats, unix_sockets=self.UNIX_SOCKETS)

    def test_whole_numbers_sum_exactly_for_every_length_and_group_size(self) -> None:
        for size in (2, 3, 4):
            for count in (0, 1, size - 1, size, 7, 1000):
                with self.subTest(size=size, count=count):
                    outcomes = self.summed(size, lambda rank: [rank * 1000 + position for position in range(count)])
                    expected = [sum(rank * 1000 + position for rank in range(size)) for position in range(count)]
                    self.assertEqual(outcomes, [[expected]] * size)

    def test_fp32_sums_round_as_fp32(self) -> None:
        outcomes = self.summed(3, lambda rank: [0.1 * (rank + 1)] * 5, typecode="f")
        first = outcomes[0][0]
        self.assertTrue(all(outcome == [first] for outcome in outcomes))
        self.assertTrue(all(abs(value - 0.6) < 1e-6 for value in first))
        self.assertEqual(bits(first, "f"), array("f", first).tobytes())

    def test_each_chunk_is_added_from_the_rank_it_is_numbered_by_rightwards(self) -> None:
        # Three values over three processes: value c is chunk c, added as ((rank c + rank c+1) + rank c+2).
        # 1e16 + 1 rounds back to 1e16, so the place where 1e16 enters decides the total.
        def values(rank: int) -> list[float]:
            return [1e16 if rank == 0 else 1.0, 1e16 if rank == 0 else 1.0, 1e16 if rank == 0 else 1.0]

        outcomes = self.summed(3, values)
        expected = [(1e16 + 1.0) + 1.0, (1.0 + 1.0) + 1e16, (1.0 + 1e16) + 1.0]
        self.assertEqual([bits(outcome[0]) for outcome in outcomes], [bits(expected)] * 3)

    def test_repeated_sums_give_the_same_bits(self) -> None:
        outcomes = self.summed(4, lambda rank: [0.1 * (rank + position) for position in range(1001)], repeats=3)
        reference = bits(outcomes[0][0])
        self.assertTrue(all(bits(result) == reference for outcome in outcomes for result in outcome))

    def test_auto_takes_the_star_for_small_sums_and_the_ring_for_large_ones(self) -> None:
        # Rank 0's 1e16 absorbs the other ranks' ones where it is added first, as the star always adds it; the ring
        # adds every chunk but the first from another rank on, so the two give different bits.
        def values_of(length: int) -> Callable[[int], list[float]]:
            return lambda rank: [1e16 if rank == 0 else 1.0] * length

        for length, route in ((3, "star"), (RING_BYTES // 8 - 1, "star"), (RING_BYTES // 8, "ring")):
            with self.subTest(length=length):
                results = {method: bits(self.summed(3, values_of(length), method=method)[0][0])
                           for method in METHODS}
                self.assertNotEqual(results["star"], results["ring"])
                self.assertEqual(results["auto"], results[route])

    def test_every_process_stops_when_one_sums_another_length(self) -> None:
        port = free_port()

        def run(rank: int) -> array[float]:
            with ProcessGroup(rank, 3, port=port, timeout=TIMEOUT, unix_sockets=self.UNIX_SOCKETS) as group:
                return group.all_reduce_sum_into(array("d", [1.0] * (4 if rank == 1 else 3)), method="ring")

        outcomes = in_threads(3, run)
        for outcome in outcomes:
            self.assertIsInstance(outcome, GroupError)
            self.assertRegex(str(outcome), r"rank 1 sent 32 bytes where this process expected 24")

    def test_the_buffer_must_be_writable_floating_point_numbers(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group:
            for buffer in (array("i", [1]), b"\x00" * 8, memoryview(array("d", [1.0])).toreadonly()):
                with self.subTest(buffer=buffer), self.assertRaises(TypeError):
                    group.all_reduce_sum_into(buffer)
            with self.assertRaisesRegex(ValueError, "method"):
                group.all_reduce_sum_into(array("d"), method="tree")  # type: ignore[arg-type]  # which it refuses
            alone = array("f", [1.5, 2.5])
            self.assertIs(group.all_reduce_sum_into(alone), alone)
            self.assertEqual(list(alone), [1.5, 2.5])


class RingSumOverTcpTest(RingSumTest):
    """The same sums over TCP, as processes of several machines meet."""
    UNIX_SOCKETS = False


if __name__ == "__main__":
    unittest.main()
