# How the processes talk

The transport is the part of this library that moves bytes between
processes. It is written in Elisa, in `src/native/`, and compiled into a
shared library (`_transport.dylib` on macOS, `_transport.so` on Linux). The
Python class `ProcessGroup` loads it with `ctypes`.

## Design choices

- **Plain TCP sockets.** The transport needs only the C library, so it runs
  wherever Python and a C compiler do, with no MPI or NCCL to install.
- **A star with rank 0 at its centre.** Every process holds one connection,
  to rank 0, and rank 0 holds one to each of the others. All data passes
  through rank 0.
- **Results that do not depend on timing.** Rank 0 combines what it receives
  in rank order, never in arrival order, so every run gives the same bits.
- **No allocation.** The caller lends every buffer the transport writes to,
  so the library has no allocator or runtime of its own.
- **Errors that explain themselves.** A process that calls another
  collective, passes another size or stops gets a message naming the
  process and what went wrong, rather than wrong data or a hang.

## Joining a group

1. Rank 0 listens on the group's port, on every network interface.
2. Every other process connects to rank 0, retrying every 100 ms until it
   gets through or the timeout passes.
3. Each connecting process sends a *hello*: its rank and the size of the
   group it believes it belongs to.
4. Rank 0 checks each hello. It turns away a process that names another
   group size, a rank outside the group, or a rank another process has
   already claimed.
5. Once every rank has connected, rank 0 sends each of them a *welcome*,
   and the group is ready.

If the processes do not all connect within the timeout, rank 0 reports
how many did, and the others report that they could not reach rank 0.

## Messages

Every message starts with a 16-byte header:

| Bytes | Field | Meaning |
| --- | --- | --- |
| 0 to 3 | magic | The letters `ELDT`, to catch a stranger connecting to the port. |
| 4 to 7 | operation | Which collective sent it: barrier, broadcast, gather, all-gather or all-reduce. |
| 8 to 15 | length | How many bytes of data follow. |

The receiver knows which collective it is in and how many bytes it expects.
It checks both against the header before reading the data. A mismatch means
the processes called different collectives or passed different sizes, and
both are reported by name.

## The collectives

| Collective | How the data moves |
| --- | --- |
| barrier | Every process tells rank 0 it has arrived; rank 0 answers all of them once all have. |
| broadcast | The root sends its bytes to rank 0 when it is not rank 0 itself, and rank 0 sends them to every other process. |
| gather | Every process sends its bytes to rank 0, which places them in rank order. |
| all-gather | A gather, then a broadcast of the result from rank 0. |
| all-reduce sum | Every process sends its numbers to rank 0, which adds them in rank order and broadcasts the sums. |

The sizes of a gather's parts can differ from process to process. The
Python side first exchanges each part's length, then the parts.

## Timeouts

A group has one timeout, in seconds. It bounds:

- how long processes wait for the group to form;
- how long any one send or receive waits, so a stopped process is noticed
  rather than waited on forever.

The default of 1800 seconds leaves room for a process that is busy
training between two collectives. A collective waits for the slowest
process to reach it, so the timeout must exceed the longest gap between
collectives.

## What it does not do

- **No security.** Nothing is authenticated or encrypted. Anyone who can
  reach rank 0's port can try to join, so run groups only on networks you
  trust.
- **IPv4 only.**
- **macOS and Linux only.**
- **Same byte order everywhere.** Headers and numbers travel in the
  sender's byte order. Every machine of a group must share it, as all
  common machines do.
- **Rank 0 carries all the traffic.** Each collective sends the data once
  to and once from each other process through rank 0. That suits losses and
  checkpoints. Exchanging large gradients every step would need a ring or
  tree, as [the roadmap](roadmap.md) describes.

## The C interface

Each function takes the calling process's rank and its array of sockets,
one per rank, and writes a message into a caller's buffer when it fails. It
returns 1 when it succeeds and 0 when it fails. Each view crosses the
interface as a pointer and a length.

| Function | Purpose |
| --- | --- |
| `elisa_group_connect` | Join the group, filling the sockets. |
| `elisa_group_close` | Close every socket. |
| `elisa_group_barrier` | Barrier. |
| `elisa_group_broadcast` | Broadcast bytes from a root. |
| `elisa_group_gather` | Gather bytes on rank 0. |
| `elisa_group_all_gather` | Gather bytes on every process. |
| `elisa_group_all_reduce_sum` | Sum 64-bit floats; rank 0 also lends a buffer for what arrives. |

## Source files

| File | What it holds |
| --- | --- |
| `group.elisa` | The entry file: checks arguments and exports the C interface. |
| `rendezvous.elisa` | How a group forms: hello, checks, welcome. |
| `collectives.elisa` | Barrier, broadcast, gather, all-gather and all-reduce over the star. |
| `wire.elisa` | The message header, and sending and receiving whole messages. |
| `sockets.elisa` | Listening, connecting, timeouts and complete sends and receives. |
| `platform.elisa` | The constants and layouts that differ between macOS and Linux. |
| `address.elisa` | Reading a dotted IPv4 address. |
| `faults.elisa` | What went wrong, as a value. |
| `messages.elisa` | Turning a fault into a sentence. |
| `memory.elisa` | Addresses of views and records, for system calls. |
