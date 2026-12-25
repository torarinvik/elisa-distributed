# How the processes talk

The transport is the part of this library that moves bytes between
processes. It is written in Elisa, in `src/native/`, and compiled into a
shared library: `_transport.dylib` on macOS, `_transport.dll` on Windows and
`_transport.so` on Linux and FreeBSD. The Python class `ProcessGroup` loads
it with `ctypes`.

## Design choices

- **Plain sockets.** Processes on different machines talk over TCP, and
  processes of one machine through Unix-domain sockets, which carry their
  bytes several times faster. The transport needs only the C library, and
  Winsock on Windows, so it runs wherever Python and a C compiler do, with
  no MPI or NCCL to install.
- **Two shapes of connection.** A *star*, with rank 0 at its centre, carries
  small messages: joining, barriers, broadcasts, gathers and small sums. A
  *ring*, in which every process talks to the next rank's, carries large
  sums, so that no process moves much more data than any other.
- **Results that do not depend on timing.** Every sum adds its numbers in
  an order fixed by the ranks, never by when messages arrive, so every run
  gives the same bits, and every process gets the same bits.
- **One wire format for every machine.** Numbers travel least significant
  byte first, and processes check that they speak the same version of the
  protocol when they meet, so machines of different processors and
  operating systems can share a group.
- **No allocation.** The caller lends every buffer the transport writes to,
  so the library has no allocator or runtime of its own.
- **Errors that explain themselves.** A process that calls another
  collective, passes another size, speaks another version or stops gets a
  message naming the process and what went wrong, rather than wrong data
  or a hang. When a process finds that another has closed its connection,
  it reads what that process sent before it closed, so a process that
  finished another collective is named as being in it. In the code, each
  step that can fail returns an Elisa error union, and the C entry points
  turn a fault into that message.

## Joining a group

1. Every process listens for its left-hand neighbour on the ring, the
   process of the rank before it: on a port of its own, which the system
   picks, or at a Unix-domain socket's path when every process runs on one
   machine (see [Processes of one machine](#processes-of-one-machine)).
2. Rank 0 listens on the group's port: on every address of its machine if the
   caller asked for it, or if the group has a secret and its address is not
   written as one that starts with 127, and otherwise only at the group's
   address.
3. Every other process looks up rank 0's address, if it is a name, and
   connects, retrying every 100 ms until it gets through or the timeout
   passes. It looks the name up again every 5 seconds, since a machine that
   starts again may have another address. It listens for its neighbour at the
   address it reached rank 0 from.
4. The two greet each other. Rank 0's greeting, the *welcome*, holds the
   version of the protocol it speaks, whether the group has a secret, and a
   random number of 16 bytes. The newcomer's, the *hello*, holds its version,
   its rank, the size of the group it believes it belongs to, its ring port,
   whether it has a secret, and a random number of its own.
5. If the group has a secret, the newcomer and then rank 0 send a *proof*
   (see [Proofs](#proofs)).
6. Rank 0 checks each newcomer. One that names another group size or a rank
   outside the group, or speaks another version in a group without a secret,
   was started wrongly, so rank 0 tells everyone and the group ends. Rank 0
   waits on after any other stranger, and tells it why it is refused where it
   can: one that sends other bytes or none, that does not know the secret, or
   that claims a rank whose process is still connected.
7. Once every process has joined, rank 0 tells each one where its
   right-hand neighbour listens: the address and ring port of the next
   rank, and rank 0's own port for the last rank. Processes of one machine
   already know, from the paths.
8. Every process connects to its right-hand neighbour and says its rank,
   then takes the connection of its left-hand neighbour and checks that
   neighbour's rank, both with proofs if the group has a secret. The group is
   ready.

If the processes do not all connect within the timeout, rank 0 reports how
many did and why it last turned one away, and tells those that came. Another
thread can cancel a process that is joining, through a flag.

### Proofs

A proof is the HMAC-SHA256, under the group's secret, of both random numbers
and five little-endian 32-bit numbers: what the proof is for, the rank, the
group's size, the ring port and whether there is a secret. What it is for
differs for a newcomer, rank 0 and either side of a ring connection, so a
proof cannot be sent back to the one who made it, and the random numbers keep
an old one from serving again. Proofs are compared in constant time.

A group of one process opens no connection at all.

## Processes of one machine

When the address of rank 0 is a loopback address, such as `127.0.0.1`,
every process of the group runs on this machine, and the processes meet
through Unix-domain sockets rather than TCP. The launcher starts groups
this way. Each socket's path starts with the same prefix, made of the
folder for temporary files, which `TMPDIR` names where it is set, the
user's number and the group's port, such as `/tmp/elisa-501-29500`:

| Path | Who listens there |
| --- | --- |
| prefix`-star` | Rank 0, for the other processes to join. |
| prefix`-ring-`rank | Each process, for its left-hand neighbour on the ring. |

Every process can work these paths out, so no process needs telling where
another listens. Rank 0 still holds the group's TCP port while processes
join, so that no other group of the machine takes the same port, and with
it the same paths. Before a process listens at its path, it checks whether
another process listens there already: one that does claimed the same
rank, and this process stops with a message saying so. A file that no
process listens at, left by a group that stopped, is removed. Each process
removes its own socket's file once its neighbour has connected.

Between processes of one machine, TCP passes every byte through the
system's network code, which on macOS serves every connection of the
machine in turn. On an Apple M5, one TCP connection carried 3.9 GB/s and
four at once 5.3 GB/s together, while one Unix-domain socket carried
11 GB/s and four 20 GB/s together. A Unix-domain socket starts with 8 KiB
of room on macOS, which the transport widens to 1 MiB, the size that moved
the most bytes a second.

The processes must run as the same user, since on macOS each user has a
folder for temporary files of their own. `ProcessGroup(...,
unix_sockets=False)` keeps a group on TCP, for processes of different
users. On Windows the transport's Unix-domain sockets work too, and the
ridge trainer uses them, but `ProcessGroup` always uses TCP there.

## Messages

Every message starts with a 16-byte header. Every number in it, and in what
follows, is stored least significant byte first:

| Bytes | Field | Meaning |
| --- | --- | --- |
| 0 to 3 | magic | The letters `ELDT`, to catch a stranger connecting to the port. |
| 4 to 7 | operation | Which step sent it, numbered as the table below lists. |
| 8 to 15 | length | How many bytes follow. |

| Number | Operation | Number | Operation |
| --- | --- | --- | --- |
| 1 | hello | 6 | all-gather |
| 2 | welcome | 7 | star all-reduce |
| 3 | barrier | 8 | ring all-reduce |
| 4 | broadcast | 9 | ring hello |
| 5 | gather | 10 | where the right-hand neighbour listens |
| 13 | proof | 14 | refusal |
| 15 | answer to a ring hello | | |

The receiver knows which step it is in and how many bytes it expects. It
checks both against the header before reading the data. A mismatch means
the processes called different collectives or passed different sizes, and
both are reported by name.

The hello and the welcome are *greetings*: their bytes start with the
sender's protocol version, a 4-byte number, which the receiver checks
before it checks the length. Later versions may greet with other bytes, and
the check still names both versions. This is version 3 of the protocol.
Version 2 had no proofs and no refusals; version 1, the first release's, had
no greetings and no ring.

## The collectives

| Collective | How the data moves |
| --- | --- |
| barrier | Every process tells rank 0 it has arrived; rank 0, hearing from all of them at once, answers all of them once all have. |
| broadcast | The root sends its bytes to rank 0 when it is not rank 0 itself, and rank 0 sends them to every other process. |
| gather | Every process sends its bytes to rank 0, which hears from all of them at once and places them in rank order. |
| all-gather | A gather, then a broadcast of the result from rank 0. |
| star all-reduce | Every process sends its numbers to rank 0, which adds them in rank order and broadcasts the sums. |
| ring all-reduce | The numbers travel round the ring, as the next section explains. |

The sizes of a gather's parts can differ from process to process.
`JoinedGroups::gathered` and `collected`, and the C function
`elisa_joined_group_gather`, first exchange each part's length, then the parts.
`JoinedGroups::spread` sends the length of what the root has ahead of it.

Rank 0 receives a gather's parts through one `poll` over every
connection still owed bytes, so a late process holds up only its own
part: the others' sends finish as soon as rank 0 can read them. Each
part's receive is the same code as any other receive,
`Wire::received_in_turn`, which performs the effect
`Sockets::Readiness` before each read. Elsewhere a handler answers at
once and the read waits on its connection; in a gather, `Hub`'s handler
parks the receive as a one-shot continuation until `poll` finds its
connection readable, and resumes it then. A fault in one part, or a
wait that outlasts the timeout, cancels the parked receives before the
fault is reported.

## Sums

`ProcessGroup.all_reduce_sum_into(buffer)` adds a buffer of 32-bit or
64-bit floating-point numbers across the group, in place. It takes one of
two routes:

- **The star.** Every process sends its numbers to rank 0, which adds them
  in rank order and sends the sums back. It takes one round trip, which
  suits small buffers, but rank 0 receives and sends the whole buffer once
  for every other process.
- **The ring.** The buffer is cut into as many chunks as the group has
  processes. In the first half of the sum, at each step every process
  passes one chunk's running sum to its right-hand neighbour and adds its
  own numbers to the chunk arriving from its left, each number as soon
  as it has arrived whole, while the rest is still on its way: the
  exchange reports its arrivals through an effect whose handler adds them. After one step fewer than the group has processes, each process
  holds one chunk's total. In the second half, the processes pass the
  totals round until each holds all of them. Every process sends and
  receives about twice the buffer, however many processes there are, and
  all of them work at once.

By default the ring takes buffers of 64 KiB or more, and the star smaller
ones; `method="star"` or `method="ring"` picks one. Before a ring sum, the
processes check on the star that each passes the same number of bytes, so
that a mismatch stops every process with the same message, rather than
leaving some waiting for neighbours that stopped.

Both routes add every number in a fixed order. The star adds in rank
order. The ring adds chunk `c` starting from rank `c` and moving right round
the ring: `((x_c + x_c+1) + x_c+2) + ...`. Each route therefore gives the
same bits on every process and on every run of a group of the same size,
but the two routes, or two group sizes, may differ in the last bits.

The ring needs many more trips between machines than the star: on a group of
`N`, `4(N - 1) + 2` one-way delays rather than 2, since each of its steps waits
for the neighbour's header before it sends. On a slow network the star
therefore stays ahead for larger buffers than 64 KiB. Sums of FP32 numbers over
4 machines, simulated by containers with a delay on every packet, took, in
milliseconds:

| One trip | Star, 256 KiB | Ring, 256 KiB | Star, 4 MiB | Ring, 4 MiB |
| --- | --- | --- | --- | --- |
| none | 0.5 | 0.8 | 12 | 12 |
| 3 ms | 6 | 42 | 40 | 42 |
| 22 ms | 45 | 331 | 1175 | 335 |
| 102 ms | 615 | 1548 | 6222 | 1445 |
| 3 ms, 100 Mbit/s | 27 | 78 | 1175 | 568 |

`benchmarks/all_reduce.py` times both routes. Run through the launcher, it
prints the median and the fastest time of each, as seen by the slowest
process, and how many of the rounds each route won, a round being one sum
through each route, one after the other; `--tcp` keeps the processes on
TCP:

```sh
python3 -m elisa_le_distributed.launch --processes 4 benchmarks/all_reduce.py --megabytes 64
```

Four processes summing 64 MB of FP32 numbers on an Apple M5 took:

| Connections | Star | Ring |
| --- | --- | --- |
| Unix-domain sockets | 0.027 s | 0.018 to 0.020 s |
| TCP | 0.044 s | 0.037 to 0.039 s |

On one machine every byte any process sends passes through the same
memory, so the ring gains less than it does between machines, where each
connection has a network link of its own and the star's rank 0 must take
the whole buffer from every process over one link. A test checks that the
ring beats the star on 64 MB with 4 processes: the ring must win most
rounds. A machine busy with other programs makes every process of a sum
wait for a processor, and that wait drifts over a run, so the median or the
fastest sum can follow the load more than the route. The two sums of one
round see nearly the same wait. Under a load of about four processes per
core the ring still won 7 of 9 rounds in each of three runs.

## Timeouts

A group has one timeout, in seconds. It bounds:

- how long processes wait for the group to form;
- how long any one send or receive waits, so a stopped process is noticed
  rather than waited on forever.

A stranger that connects and says nothing holds rank 0 up for a quarter of the
timeout or 10 seconds, whichever is less, but at least a second.

Over TCP, the system also asks a silent machine whether it is still there. One
that has lost its power or its network is noticed after the timeout, or about
two minutes if the timeout is longer. A machine whose program is busy or
stopped still answers, so it is waited for until the timeout.

The default of 1800 seconds leaves room for a process that is busy
training between two collectives. A collective waits for the slowest
process to reach it, so the timeout must exceed the longest gap between
collectives.

## Mixed machines

A group may mix processors and operating systems, for example an x86-64
Linux server, an ARM64 Linux board, a Windows desktop and an ARM64 Mac.
Nothing needs setting up for it:

- Every number on the wire is little-endian, as x86-64 and ARM64 keep
  numbers in memory, so no process converts anything. A build for a
  big-endian processor stops with an error rather than send numbers in the
  wrong order.
- Floating-point numbers are IEEE 754 on every supported processor, so a
  sum's bits mean the same everywhere.
- The protocol version is checked when a process joins.

The devices each process trains on are its own business: one process may
train on a CPU while another trains on a GPU.

The README's [Platforms](../README.md#platforms) section lists which
systems have been tested and which have only been built.

## How the systems differ

Every system call the transport makes goes through `platform.elisa`,
which gives the rest of the transport one set of calls with a socket held
as a 32-bit number, and `system_errors.elisa` reads what went wrong when a
call fails. Underneath:

- **macOS, Linux and FreeBSD** offer the same calls and differ only in a
  few numbers: the first two bytes of a socket address, some option and
  error numbers, and how a write to a closed connection is kept from
  stopping the process (a socket option on macOS and FreeBSD, a flag of
  every send on Linux). macOS also refuses to set up a Unix-domain socket
  whose other end has closed, so a listener is set up before it takes
  connections, which then start set up alike.
- **Windows** offers the same calls through Winsock, which the transport
  starts when a process joins a group. A socket there is a 64-bit handle,
  whose value fits in 32 bits. Timeouts are counted in milliseconds, and
  `poll` is `WSAPoll`. Messages give Winsock's error number, which the C
  library cannot always put into words.

On every system the ring's two sockets are made never to wait, with
`fcntl` or `ioctlsocket`, once the ring has formed: a sum sends to one
neighbour while it receives from the other, and a socket that waits takes
all of a long send before it returns. Asking each send not to wait, with
`MSG_DONTWAIT`, is not enough: macOS still waits for room for the whole
send.

## What it does not do

- **No protection after joining.** A secret decides who may join. The
  messages that follow are neither encrypted nor signed, so someone who can
  change the network's traffic can change a sum. Without a secret, anyone who
  can reach rank 0's port can join. A short secret can be guessed from a
  recorded proof, so use a long random one.
- **IPv4 only.** A name that stands only for IPv6 addresses is not found.
- **Looking up a name may outlast the timeout,** since the system's lookup
  cannot be interrupted.
- **Rank 0 must see each process's real address.** Rank 0 tells each
  process where its ring neighbour is, using the address that neighbour
  connected from. Behind network address translation, that address may not
  be reachable from the other machines.
- **Sums through host memory.** A GPU's gradient is copied to the host,
  added there and copied back. Adding on the GPUs directly, through NCCL or
  RCCL, is future work.

## The C interface

A program can leave the connections to the library, which gives a number for the
group:

| Function | Purpose |
| --- | --- |
| `elisa_joined_group_open`, `_close` | Join, as `elisa_group_join` does, and leave. |
| `elisa_joined_group_barrier`, `_broadcast` | Barrier, and a broadcast of bytes whose number all processes know. |
| `elisa_joined_group_spread` | The root's bytes on every process, however many they are. |
| `elisa_joined_group_gather` | Every process's bytes, and how many each gave, on all processes or on rank 0. |
| `elisa_joined_group_sum_f32`, `_f64` | Sum by a route. The group keeps the room that this needs. |
| `elisa_joined_group_mean` | The mean of every process's value by its weight. |
| `elisa_joined_group_lend` | Where the connections lie, for the functions below and those of the other libraries. |

Or it keeps the connections itself. Each function then takes the calling process's rank and its array of star
sockets, one per rank, and writes a message into a caller's buffer when it
fails. It returns 1 when it succeeds and 0 when it fails. Each view crosses
the interface as a pointer and a length.

| Function | Purpose |
| --- | --- |
| `elisa_distributed_abi_version` | The version of the C interface of this library and of the others that hold the transport. |
| `elisa_group_protocol_version` | The version of the protocol this transport speaks. |
| `elisa_group_place` | This process's place, from its environment or from variables that the caller lists as `NAME=value`, each ended by a zero byte. |
| `elisa_group_share`, `elisa_group_owner` | Which run of a whole a rank has, and which rank has a given one of them. |
| `elisa_group_meeting_prefix` | How the paths of the group's Unix-domain sockets start, or nothing where it meets over TCP. |
| `elisa_group_join` | Join the group at a name or an IPv4 address, with a secret or none, until another thread sets the flag at `cancelled`, which may be null. The rest is as in `elisa_group_connect`. |
| `elisa_group_connect` | Join the group without a secret, filling the star's sockets, the ring's two, and rank 0's table of ring ports. Its `local` view starts the paths of the Unix-domain sockets of a group on one machine, and is empty for TCP. |
| `elisa_group_close` | Close every socket of a view. |
| `elisa_group_barrier` | Barrier, waiting at most `timeout` seconds at a time for any process. |
| `elisa_group_broadcast` | Broadcast bytes from a root. |
| `elisa_group_gather` | Gather bytes on rank 0, waiting at most `timeout` seconds at a time for any part. |
| `elisa_group_all_gather` | Gather bytes on every process, with the same timeout. |
| `elisa_group_sum_f32`, `_f64` | Sum by a route: 0 for whichever suits the number of bytes, 1 for the star, 2 for the ring. Every process asks for the same one. |
| `elisa_group_sum_room`, `elisa_group_sum_route` | How many values a process lends such a sum to receive others' into, and which route a number of bytes takes. |
| `elisa_group_mean` | The mean of every process's value by its weight. A process that found no value says so, and all are refused. |
| `elisa_group_star_sum_f32`, `_f64` | Sum through the star; rank 0 also lends a buffer for what arrives. |
| `elisa_group_ring_sum_f32`, `_f64` | Sum round the ring; every process lends a buffer for one chunk. |

The libraries for populations, block learning and ridge fits hold these
functions too, so that a program that uses one of them needs no other for its
group. Link a program with the object file of one of them at most, and load
further ones as shared libraries.

## Source files

| File | What it holds |
| --- | --- |
| `transport.elisa` | The entry file: all that the library has. |
| `group.elisa` | Checks arguments, and the C interface for programs that keep their connections. |
| `rendezvous.elisa` | How a group forms: greetings, checks, and the ring's links. |
| `collectives.elisa` | Barrier, broadcast, gather, all-gather and the star's sum, and the check before a ring sum. |
| `ring.elisa` | The ring's sum. |
| `placement/placement.elisa` | A process's place, from its environment. |
| `placement/shares.elisa` | Which run of networks, samples or rows each process takes. |
| `placement/joined_group.elisa` | A group that a program in Elisa has joined, with the connections it owns. |
| `placement/joined_collectives.elisa` | What the processes of such a group do together: barrier, broadcast, gather, sum and mean. |
| `placement/joined_interface.elisa` | The C interface of groups that the library keeps. |
| `placement/placement_interface.elisa` | The C interface of places and shares. |
| `sums.elisa` | Which of the two routes a sum takes, and what a process lends it. |
| `hub.elisa` | Rank 0 receiving from every other process at once. |
| `wire.elisa` | The message header, greetings, and sending and receiving whole messages. |
| `exchange.elisa` | Sending to one process while receiving from another. |
| `sockets.elisa` | Listening, connecting, timeouts and complete sends and receives, over TCP or Unix-domain sockets. |
| `meeting.elisa` | Where each process listens and is reached, over the network or at a Unix-domain socket's path. |
| `ports.elisa` | A free port, and where the sockets of a group on one machine lie. |
| `platform.elisa` | Every system call, written once for macOS, Linux and FreeBSD and once for Windows, and the byte-order check. |
| `system_errors.elisa` | The number of the last failed call, and what each system's numbers mean. |
| `address.elisa` | Reading a dotted IPv4 address. |
| `hosts.elisa` | Looking up a machine's name. |
| `authentication.elisa` | The proofs that a process knows the group's secret. |
| `refusals.elisa` | Why rank 0 turns a process away, as it is sent. |
| `liveness.elisa` | Noticing a machine that is gone, and delivering the last message on closing. |
| `faults.elisa` | The error set of everything that can go wrong. |
| `messages.elisa` | Turning a fault into a sentence. |
| `memory.elisa` | Addresses of views and records, for system calls. |
