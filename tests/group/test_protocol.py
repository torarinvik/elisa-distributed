"""The wire format, byte for byte, and the version check every process makes when it joins.

These tests stand in for one side of a connection with a plain TCP socket
that speaks the documented format: little-endian numbers, a 16-byte header
of magic, operation and length, and greetings whose bytes start with the
sender's protocol version. The groups they meet use TCP too, as groups
spread over several machines do.
"""
import socket
import struct
import time
import unittest
from unittest import mock

from elisa_le_distributed import GroupError, ProcessGroup, _transport
from elisa_le_distributed._transport import protocol_version
from harness import free_port, in_threads

MAGIC = 0x54444C45
HEADER = struct.Struct("<IIQ")
VERSION = struct.Struct("<I")
HELLO = struct.Struct("<III")
HELLO_OPERATION, WELCOME_OPERATION = 1, 2


def exactly(connection, count):
    """`count` bytes from `connection`, however many receives that takes; fewer where it closes first.

    A process that closes a connection before reading all that arrived on it
    makes the system reset the connection rather than close it cleanly, so a
    reset counts as a close too."""
    received = b""
    while len(received) < count:
        try:
            part = connection.recv(count - len(received))
        except ConnectionResetError:
            break
        if not part:
            break
        received += part
    return received


def reached(port, seconds=5):
    """A connection to `port` on this machine, tried until a process listens there."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=seconds)
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(.05)


def over_tcp(rank, size, port):
    """The process of rank `rank` of a group of `size` that meets over TCP, as the plain sockets standing in for
    the other side do."""
    return ProcessGroup(rank, size, port=port, timeout=5, unix_sockets=False)


def greeting(operation, version, payload=b""):
    return HEADER.pack(MAGIC, operation, VERSION.size + len(payload)) + VERSION.pack(version) + payload


class ProtocolTest(unittest.TestCase):
    def test_the_transport_speaks_version_two(self):
        self.assertEqual(protocol_version(), 2)

    def test_a_library_of_another_version_is_refused(self):
        path = _transport.library_path("_transport")
        self.assertIsNotNone(_transport.checked(path, "make"))
        with mock.patch.object(_transport, "_ABI_VERSION", 0), self.assertRaisesRegex(RuntimeError, "build it again"):
            _transport.checked(path, "make")

    def test_rank_zero_greets_first_and_turns_away_another_version(self):
        port = free_port()

        def newcomer():
            with reached(port) as connection:
                welcome = exactly(connection, HEADER.size + VERSION.size)
                connection.sendall(greeting(HELLO_OPERATION, 99, HELLO.pack(1, 2, 0)))
                return welcome, exactly(connection, 1)

        outcomes = in_threads(2, lambda rank: over_tcp(0, 2, port) if rank == 0 else newcomer())
        self.assertIsInstance(outcomes[0], GroupError)
        self.assertRegex(str(outcomes[0]), r"a process speaks version 99 of the transport's protocol while this "
                                           r"process speaks version 2")
        welcome, after = outcomes[1]
        self.assertEqual(HEADER.unpack_from(welcome), (MAGIC, WELCOME_OPERATION, VERSION.size))
        self.assertEqual(VERSION.unpack_from(welcome, HEADER.size), (protocol_version(),))
        self.assertEqual(after, b"", "rank 0 closes the connection of a process it turned away")

    def test_a_newcomer_greets_with_its_rank_and_turns_away_another_version_of_rank_zero(self):
        port = free_port()

        def fake_rank_zero():
            with socket.create_server(("127.0.0.1", port)) as listener:
                listener.settimeout(5)
                connection, _ = listener.accept()
                with connection:
                    hello = exactly(connection, HEADER.size + VERSION.size + HELLO.size)
                    connection.sendall(greeting(WELCOME_OPERATION, 3))
                    exactly(connection, 1)
                    return hello

        outcomes = in_threads(2, lambda rank: fake_rank_zero() if rank == 0 else over_tcp(1, 2, port))
        hello = outcomes[0]
        self.assertEqual(HEADER.unpack_from(hello), (MAGIC, HELLO_OPERATION, VERSION.size + HELLO.size))
        self.assertEqual(VERSION.unpack_from(hello, HEADER.size), (protocol_version(),))
        rank, size, ring_port = HELLO.unpack_from(hello, HEADER.size + VERSION.size)
        self.assertEqual((rank, size), (1, 2))
        self.assertTrue(0 < ring_port < 65536, "the newcomer listens for its ring neighbour on a port of its own")
        self.assertIsInstance(outcomes[1], GroupError)
        self.assertRegex(str(outcomes[1]), r"a process speaks version 3 of the transport's protocol while this "
                                           r"process speaks version 2")

    def test_rank_zero_turns_away_bytes_that_are_not_this_transports(self):
        port = free_port()

        def stranger():
            with reached(port) as connection:
                connection.sendall(b"GET / HTTP/1.1\r\nHost: example\r\n\r\n")
                return exactly(connection, 64)

        outcomes = in_threads(2, lambda rank: over_tcp(0, 2, port) if rank == 0 else stranger())
        self.assertRegex(str(outcomes[0]), r"a process that connected sent bytes that are not a message of this "
                                           r"transport")


if __name__ == "__main__":
    unittest.main()
