"""The wire format, byte for byte, and the version check every process makes when it joins.

These tests stand in for one side of a connection with a plain TCP socket
that speaks the documented format: little-endian numbers, a 16-byte header
of magic, operation and length, greetings whose bytes start with the
sender's protocol version, and proofs that Python's own HMAC works out. The
groups they meet use TCP too, as groups spread over several machines do.
"""
from __future__ import annotations

import hashlib
import hmac
import socket
import struct
import time
import unittest
from pathlib import Path
from unittest import mock

from elisa_le_distributed import GroupError, ProcessGroup, _transport_library
from elisa_le_distributed._transport_library import protocol_version
from harness import TIMEOUT, free_port, in_threads

MAGIC = 0x54444C45
HEADER = struct.Struct("<IIQ")
VERSION = struct.Struct("<I")
# Whether the group has a secret, and a nonce.
WELCOME = struct.Struct("<I16s")
# The rank, the group's size, the ring's port, whether the process has a secret, and a nonce.
HELLO = struct.Struct("<IIII16s")
HELLO_OPERATION, WELCOME_OPERATION, PROOF_OPERATION, REFUSAL_OPERATION = 1, 2, 13, 14
JOINING, WELCOMING = 1, 2
SECRET = "a secret for these tests"
NONCE = bytes(range(16))


def proof(secret: str, purpose: int, welcome: bytes, hello: tuple[int, int, int, int, bytes]) -> bytes:
    """What shows that a process knows `secret`, as rank 0's greeting and the newcomer's ask for it."""
    *numbers, nonce = hello
    return hmac.new(secret.encode(), welcome + nonce + struct.pack("<5I", purpose, *numbers), hashlib.sha256).digest()


def message(connection: socket.socket) -> tuple[int, bytes]:
    """The operation and the bytes of the next message on `connection`."""
    _, operation, length = HEADER.unpack(exactly(connection, HEADER.size))
    return operation, exactly(connection, length)


def exactly(connection: socket.socket, count: int) -> bytes:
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


def reached(port: int, seconds: float = TIMEOUT) -> socket.socket:
    """A connection to `port` on this machine, tried until a process listens there."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=seconds)
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(.05)


def over_tcp(rank: int, size: int, port: int, secret: str | None = None, timeout: float = TIMEOUT) -> ProcessGroup:
    """The process of rank `rank` of a group of `size` that meets over TCP, as the plain sockets standing in for
    the other side do."""
    return ProcessGroup(rank, size, port=port, timeout=timeout, unix_sockets=False, secret=secret)


def greeting(operation: int, version: int, payload: bytes = b"") -> bytes:
    return HEADER.pack(MAGIC, operation, VERSION.size + len(payload)) + VERSION.pack(version) + payload


class ProtocolTest(unittest.TestCase):
    def test_the_transport_speaks_version_three(self) -> None:
        self.assertEqual(protocol_version(), 3)

    def test_a_library_of_another_version_is_refused(self) -> None:
        path = _transport_library.library_path("_transport")
        self.assertIsNotNone(_transport_library.checked(path, "make"))
        with mock.patch.object(_transport_library, "_ABI_VERSION", 0):
            with self.assertRaisesRegex(RuntimeError, "build it again"):
                _transport_library.checked(path, "make")

    def test_no_module_has_the_name_of_a_native_library(self) -> None:
        # Where a library's name ends in .so, Python would import the library in place of the module.
        folder = Path(_transport_library.__file__).parent
        libraries = {path.stem for path in folder.iterdir() if path.suffix in {".so", ".dylib", ".dll", ".pyd"}}
        self.assertIn("_transport", libraries)
        self.assertEqual(libraries & {path.stem for path in folder.glob("*.py")}, set())

    def test_rank_zero_greets_first_and_turns_away_another_version(self) -> None:
        port = free_port()

        def newcomer() -> tuple[bytes, bytes]:
            with reached(port) as connection:
                welcome = exactly(connection, HEADER.size + VERSION.size + WELCOME.size)
                connection.sendall(greeting(HELLO_OPERATION, 99, HELLO.pack(1, 2, 0, 0, NONCE)))
                return welcome, exactly(connection, 1)

        outcomes = in_threads(2, lambda rank: over_tcp(0, 2, port) if rank == 0 else newcomer())
        self.assertIsInstance(outcomes[0], GroupError)
        self.assertRegex(str(outcomes[0]), r"a process speaks version 99 of the transport's protocol while this "
                                           r"process speaks version 3")
        welcome, after = outcomes[1]
        self.assertEqual(HEADER.unpack_from(welcome), (MAGIC, WELCOME_OPERATION, VERSION.size + WELCOME.size))
        self.assertEqual(VERSION.unpack_from(welcome, HEADER.size), (protocol_version(),))
        self.assertEqual(after, b"", "rank 0 closes the connection of a process it turned away")

    def test_a_newcomer_greets_with_its_rank_and_turns_away_another_version_of_rank_zero(self) -> None:
        port = free_port()

        def fake_rank_zero() -> bytes:
            with socket.create_server(("127.0.0.1", port)) as listener:
                listener.settimeout(TIMEOUT)
                connection, _ = listener.accept()
                with connection:
                    hello = exactly(connection, HEADER.size + VERSION.size + HELLO.size)
                    connection.sendall(greeting(WELCOME_OPERATION, 2))
                    exactly(connection, 1)
                    return hello

        outcomes = in_threads(2, lambda rank: fake_rank_zero() if rank == 0 else over_tcp(1, 2, port))
        hello = outcomes[0]
        self.assertEqual(HEADER.unpack_from(hello), (MAGIC, HELLO_OPERATION, VERSION.size + HELLO.size))
        self.assertEqual(VERSION.unpack_from(hello, HEADER.size), (protocol_version(),))
        rank, size, ring_port, secured, _ = HELLO.unpack_from(hello, HEADER.size + VERSION.size)
        self.assertEqual((rank, size, secured), (1, 2, 0))
        self.assertTrue(0 < ring_port < 65536, "the newcomer listens for its ring neighbour on a port of its own")
        self.assertIsInstance(outcomes[1], GroupError)
        self.assertRegex(str(outcomes[1]), r"a process speaks version 2 of the transport's protocol while this "
                                           r"process speaks version 3")

    def test_rank_zero_and_a_newcomer_prove_that_they_know_the_secret(self) -> None:
        """A process that answers with a proof under another secret, or repeats an old one, is refused."""
        for known in (SECRET, "a different secret altogether"):
            with self.subTest(known=known):
                port = free_port()

                def newcomer() -> tuple[int, int, bytes, bytes]:
                    with reached(port) as connection:
                        _, welcome = message(connection)
                        secured, nonce = WELCOME.unpack_from(welcome, VERSION.size)
                        hello = (1, 2, 1, 1, NONCE)
                        connection.sendall(greeting(HELLO_OPERATION, protocol_version(), HELLO.pack(*hello)))
                        shown = proof(known, JOINING, nonce, hello)
                        connection.sendall(HEADER.pack(MAGIC, PROOF_OPERATION, len(shown)) + shown)
                        operation, answer = message(connection)
                        return secured, operation, answer, proof(SECRET, WELCOMING, nonce, hello)

                outcomes = in_threads(2, lambda rank: over_tcp(0, 2, port, SECRET, timeout=3) if rank == 0 else newcomer())
                secured, operation, answer, expected = outcomes[1]
                self.assertEqual(secured, 1)
                if known == SECRET:
                    self.assertEqual((operation, answer), (PROOF_OPERATION, expected))
                else:
                    self.assertEqual(operation, REFUSAL_OPERATION)
                    self.assertRegex(str(outcomes[0]), "only 0 of the 1 other processes .* turned another away: "
                                                       "a process that connected does not know the group's secret")

    def test_a_newcomer_turns_away_a_rank_zero_that_does_not_know_the_secret(self) -> None:
        port = free_port()

        def fake_rank_zero() -> None:
            with socket.create_server(("127.0.0.1", port)) as listener:
                listener.settimeout(TIMEOUT)
                connection, _ = listener.accept()
                with connection:
                    connection.sendall(greeting(WELCOME_OPERATION, protocol_version(), WELCOME.pack(1, NONCE)))
                    message(connection)
                    message(connection)
                    connection.sendall(HEADER.pack(MAGIC, PROOF_OPERATION, 32) + bytes(32))
                    exactly(connection, 1)

        outcomes = in_threads(2, lambda rank: fake_rank_zero() if rank == 0 else over_tcp(1, 2, port, SECRET))
        self.assertRegex(str(outcomes[1]), "rank 0 does not know the group's secret")

    def test_strangers_do_not_keep_the_group_from_forming(self) -> None:
        """One speaks another protocol, one says nothing and one closes at once, as a check of the port does."""
        port = free_port()

        def strangers_first() -> tuple[float, ...]:
            with reached(port) as speaking, reached(port) as silent, reached(port):
                speaking.sendall(b"GET / HTTP/1.1\r\nHost: example\r\n\r\n")
                silent.settimeout(TIMEOUT)
                with over_tcp(1, 2, port) as group:
                    return group.all_reduce_sum([1.0])

        def host() -> tuple[float, ...]:
            with over_tcp(0, 2, port) as group:
                return group.all_reduce_sum([2.0])

        self.assertEqual(in_threads(2, lambda rank: strangers_first() if rank else host()), [(3.0,), (3.0,)])


if __name__ == "__main__":
    unittest.main()
