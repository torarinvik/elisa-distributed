"""Processes of one machine meet through Unix-domain sockets, and processes that may run on several over TCP."""
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

from elisa_le_distributed import ProcessGroup
from elisa_le_distributed._group import _socket_prefix
from harness import TIMEOUT, free_port, in_threads


def families(group):
    """The address family of each of `group`'s open connections: the star's, then the ring's."""
    open_sockets = [descriptor for descriptor in (*group._sockets, *group._ring) if descriptor >= 0]
    found = []
    for descriptor in open_sockets:
        with socket.socket(fileno=os.dup(descriptor)) as duplicate:
            found.append(duplicate.family)
    return found


def joined(size, port, work, **options):
    """What `work(group)` returns on each rank of a group of `size` processes, one thread each."""
    def run(rank):
        with ProcessGroup(rank, size, port=port, timeout=TIMEOUT, **options) as group:
            return work(group)

    outcomes = in_threads(size, run)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    return outcomes


@unittest.skipIf(sys.platform == "win32", "Windows groups always meet over TCP")
class MediaTest(unittest.TestCase):
    def test_a_group_at_a_loopback_address_meets_through_unix_domain_sockets(self):
        for says, found in joined(3, free_port(), lambda group: (group.unix_sockets, families(group))):
            self.assertTrue(says)
            self.assertEqual(set(found), {socket.AF_UNIX})

    def test_a_group_told_not_to_meets_over_tcp(self):
        for says, found in joined(3, free_port(), lambda group: (group.unix_sockets, families(group)),
                                  unix_sockets=False):
            self.assertFalse(says)
            self.assertEqual(set(found), {socket.AF_INET})

    def test_only_a_loopback_address_says_every_process_runs_on_this_machine(self):
        self.assertTrue(_socket_prefix("127.0.0.1", 29500).endswith(f"elisa-{os.getuid()}-29500".encode()))
        self.assertTrue(_socket_prefix("127.0.1.1", 29500))
        self.assertEqual(_socket_prefix("10.0.0.1", 29500), b"")
        self.assertEqual(_socket_prefix("192.168.1.20", 29500), b"")
        # A machine's own name may stand for 127.0.1.1 there and for a network address on every other machine.
        self.assertEqual(_socket_prefix(socket.gethostname(), 29500), b"")

    def test_the_sockets_files_are_gone_once_the_group_has_formed(self):
        port = free_port()
        prefix = _socket_prefix("127.0.0.1", port).decode()
        left = joined(3, port, lambda group: group.barrier() or sorted(Path(tempfile.gettempdir()).glob(
            Path(prefix).name + "-*")))
        self.assertEqual(left, [[], [], []])

    def test_a_file_a_stopped_group_left_behind_is_replaced(self):
        port = free_port()
        prefix = _socket_prefix("127.0.0.1", port).decode()
        for name in ("-star", "-ring-0", "-ring-1"):
            Path(prefix + name).write_bytes(b"left behind")
        self.assertEqual(joined(2, port, lambda group: group.all_gather_objects(group.rank)), [[0, 1], [0, 1]])


if __name__ == "__main__":
    unittest.main()
