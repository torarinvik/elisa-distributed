"""A group that cannot form, or whose processes disagree, raises GroupError with a message that says why."""
from __future__ import annotations

from threading import Event
from time import monotonic
from typing import TYPE_CHECKING, Any
import unittest

from elisa_le_distributed import GroupError, ProcessGroup
from harness import TIMEOUT, free_port, in_threads

if TYPE_CHECKING:
    from collections.abc import Callable

# The seconds a group waits whose test needs that wait to end: more than those who do come take on a busy machine.
PATIENCE = 3


class JoiningTest(unittest.TestCase):
    def test_rank_zero_reports_processes_that_never_arrive(self) -> None:
        with self.assertRaisesRegex(GroupError, r"rank 0 of 3: only 0 of the 2 other processes connected"):
            ProcessGroup(0, 3, port=free_port(), timeout=1)

    def test_a_process_reports_a_rank_zero_it_cannot_reach(self) -> None:
        with self.assertRaisesRegex(GroupError, r"rank 1 of 2: could not reach rank 0 before the timeout"):
            ProcessGroup(1, 2, port=free_port(), timeout=1)

    def test_processes_of_groups_of_different_sizes_do_not_join(self) -> None:
        port = free_port()
        outcomes = in_threads(2, lambda rank: ProcessGroup(rank, 2 if rank == 0 else 3, port=port, timeout=TIMEOUT))
        self.assertRegex(str(outcomes[0]), r"a process joined as one of 3 processes, but this group has 2")
        self.assertRegex(str(outcomes[1]), r"rank 0 refused: a process joined as one of 3 processes")

    def test_all_who_came_hear_that_others_did_not(self) -> None:
        port = free_port()
        outcomes = in_threads(2, lambda rank: ProcessGroup(rank, 3, port=port, timeout=PATIENCE, unix_sockets=False))
        self.assertRegex(str(outcomes[1]), r"rank 0 refused: only 1 of the 2 other processes connected")

    def test_a_secret_must_be_the_same_everywhere(self) -> None:
        secret = "a secret for these tests"
        for other, pattern in ((None, "one process was given no secret"),
                               ("a different secret altogether", "rank 0 refused: .* does not know the group's secret")):
            for unix_sockets in (False, True):
                with self.subTest(other=other, unix_sockets=unix_sockets):
                    port = free_port()
                    outcomes = in_threads(2, lambda rank: ProcessGroup(rank, 2, port=port, timeout=PATIENCE, unix_sockets=unix_sockets,
                                                                       secret=other if rank else secret))
                    self.assertRegex(str(outcomes[1]), pattern)
                    self.assertRegex(str(outcomes[0]), "turned another away: ")
        with self.assertRaisesRegex(GroupError, "at least 16 bytes"):
            ProcessGroup(0, 2, port=free_port(), timeout=1, secret="short")

    def test_a_name_that_no_machine_has_is_reported(self) -> None:
        with self.assertRaisesRegex(GroupError, "the name of rank 0's machine could not be looked up"):
            ProcessGroup(1, 2, "nowhere.invalid", free_port(), timeout=1)

    def test_rank_zero_does_not_listen_at_an_address_of_another_machine(self) -> None:
        with self.assertRaisesRegex(GroupError, "this machine does not have"):
            ProcessGroup(0, 2, "192.0.2.1", free_port(), timeout=1)

    def test_two_processes_cannot_claim_one_rank(self) -> None:
        """Over TCP rank 0 finds out when both greet it; on one machine the second finds the first listening at its
        ring socket's path, and stops before it greets rank 0."""
        for unix_sockets in (False, True):
            with self.subTest(unix_sockets=unix_sockets):
                port = free_port()
                outcomes = in_threads(3, lambda rank: ProcessGroup(min(rank, 1), 3, port=port, timeout=PATIENCE,
                                                                   unix_sockets=unix_sockets))
                self.assertTrue(any("two processes claimed rank 1" in str(outcome) for outcome in outcomes),
                                outcomes)

    def test_arguments_are_checked_before_connecting(self) -> None:
        for rank, size, port, pattern in ((2, 2, 29500, "rank must lie"), (0, 0, 29500, "size must be at least 1"),
                                          (0, 1, 0, "port must lie")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                ProcessGroup(rank, size, port=port)
        with self.assertRaisesRegex(ValueError, "timeout"):
            ProcessGroup(0, 1, timeout=0)


class DisagreementTest(unittest.TestCase):
    """Run by processes of one machine, which meet through Unix-domain sockets."""
    UNIX_SOCKETS = True

    def joined(self, size: int, work: Callable[[ProcessGroup], object]) -> list[Any]:
        port = free_port()

        def run(rank: int) -> object:
            with ProcessGroup(rank, size, port=port, timeout=TIMEOUT, unix_sockets=self.UNIX_SOCKETS) as group:
                return work(group)

        return in_threads(size, run)

    def test_another_collective_is_named(self) -> None:
        outcomes = self.joined(2, lambda group: group.broadcast_bytes(b"x") if group.is_root else group.barrier())
        self.assertRegex(str(outcomes[1]), r"rank 0 is in a broadcast while this process is in a barrier")
        outcomes = self.joined(2, lambda group: group.all_reduce_sum([1.0]) if group.is_root else group.barrier())
        self.assertRegex(str(outcomes[0]), r"rank 1 is in a barrier while this process is in an all-reduce")

    def test_another_size_is_named(self) -> None:
        outcomes = self.joined(2, lambda group: group.all_reduce_sum([1.0] * (1 + group.rank)))
        self.assertRegex(str(outcomes[0]), r"rank 1 sent 16 bytes where this process expected 8")

    def test_a_process_that_stops_is_noticed(self) -> None:
        outcomes = self.joined(3, lambda group: None if group.rank == 2 else group.barrier())
        self.assertRegex(str(outcomes[0]), r"rank 2 closed its connection")

    def test_a_process_that_stops_during_a_gather_is_noticed_while_another_is_late(self) -> None:
        # Rank 0 hears from every process at once, so rank 2's closing ends the gather before the late rank 1 sends.
        noticed = Event()

        def work(group: ProcessGroup) -> tuple[bool, GroupError | None] | None:
            if group.rank == 2:
                return None
            in_time = group.rank != 1 or noticed.wait(TIMEOUT / 2)
            try:
                group._gathered(b"x" * group.rank, [0, 1, 2], "elisa_group_gather")
            except GroupError as error:
                if group.rank == 0:
                    noticed.set()
                return in_time, error
            return in_time, None

        outcomes = self.joined(3, work)
        self.assertRegex(str(outcomes[0][1]), r"rank 2 closed its connection")
        self.assertTrue(outcomes[1][0], "rank 0 did not notice before rank 1 came")

    def test_a_process_that_never_arrives_at_a_barrier_is_named_after_the_timeout(self) -> None:
        # Rank 2 keeps its connection open but stays away until rank 0 has given up.
        port = free_port()
        over = Event()

        def run(rank: int) -> tuple[float, GroupError | None] | None:
            with ProcessGroup(rank, 3, port=port, timeout=PATIENCE, unix_sockets=self.UNIX_SOCKETS) as group:
                if rank == 2:
                    over.wait(TIMEOUT * 2)
                    return None
                started = monotonic()
                try:
                    group.barrier()
                except GroupError as error:
                    return monotonic() - started, error
                finally:
                    if rank == 0:
                        over.set()
                return monotonic() - started, None

        outcomes = in_threads(3, run)
        waited, error = outcomes[0]
        self.assertRegex(str(error), r"rank 2 did not answer before the timeout")
        self.assertLess(waited, TIMEOUT)

    def test_a_gathered_part_of_another_size_is_named(self) -> None:
        # Rank 2 believes its part has 3 bytes; rank 0 expects 2.
        outcomes = self.joined(3, lambda group: group._gathered(b"x" * (group.rank + (group.rank == 2)),
                                                                [0, 1, 3 if group.rank == 2 else 2], "elisa_group_gather"))
        self.assertRegex(str(outcomes[0]), r"rank 2 sent 3 bytes where this process expected 2")

    def test_a_closed_group_refuses_collectives(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group:
            pass
        with self.assertRaisesRegex(GroupError, "has been closed"):
            group.barrier()

    def test_a_broadcast_root_must_be_a_rank(self) -> None:
        with ProcessGroup(0, 1, port=free_port()) as group, self.assertRaisesRegex(ValueError, "root must be a rank"):
            group.broadcast_bytes(b"x", root=1)


class DisagreementOverTcpTest(DisagreementTest):
    """The same disagreements over TCP, as processes of several machines meet."""
    UNIX_SOCKETS = False


if __name__ == "__main__":
    unittest.main()
