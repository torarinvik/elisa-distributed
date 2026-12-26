# Elisa Distributed

Train [Elisa Learn](https://github.com/torarinvik/elisa-learn) networks
across processes on one machine or on a cluster. The core library uses
`elisa-learn` for the distribution and checkout directory and `elisa_learn`
for Python imports. Elisa Distributed supports three training modes.

- **A distributed population.** The core library trains a *population* of
  independent networks together on one device. `DistributedPopulation`
  shares such a population out among processes, so that each process, and
  each device, trains only some of the networks. It ends with exactly the
  same numbers as one population trained in a single process.
- **One network, many processes.** `DataParallelNetwork` trains one network
  on every process at once, each on its share of every batch. After every
  block of steps the processes add up their gradients, so every copy of the
  network takes the same step and the network learns as if one process
  had trained it on the whole batch.

- **Independent ridge fits.** Each rank adds its own observations to a
  share of one prior. A fixed binary tree merges the
  factors. Rank zero solves for the coefficients once.

The processes may run on different machines, processors, operating systems
and devices, and join one group with no special setup: a Mac training on
its GPU can work beside a Linux server training on its CPU. They talk
through a small transport written in Elisa, with a C interface that Python
loads. It needs nothing beyond the C library: no MPI and no NCCL.

## What a distributed population does

A group is a set of processes that run the same script. Each one has a
*rank*: a number from 0 up to the group's *size*, minus one. Rank 0
listens on a network port and every other process connects to it.

A population of `count` networks is split into runs of neighbouring
networks, one run per rank. With 8 networks and 3 processes, rank 0 trains
networks 0 to 2, rank 1 trains 3 to 5 and rank 2 trains 6 and 7.
`shard_bounds(count, size, rank)` gives each run.

The networks are independent, so the processes send each other nothing
while they train. They exchange only what reports on every network:

- Losses. `train`, `evaluate` and `fit` return every network's losses, in
  population order, on every process. `fit` therefore picks the same best
  epoch and stops at the same time everywhere.
- Checkpoints. `save` gathers every network to rank 0, which writes one
  file in the format `GLEPopulation.load` reads.
- One network on request. `network(n)` sends network `n` from the process
  that trains it to all the others.

Predictions stay with the process that made them, since rates are large
and a score needs only its own networks'.

A population takes over the networks that a process gives its constructor.
Using one of them afterwards raises an error that says so, and `network(n)`
gives a copy of one on every process. Pass `network.copy()` to keep a network
too. If the shares do not go together, every process keeps its networks. If a
process then cannot make its own share, for want of a GPU for example, the
others have given theirs away already.

All networks of a population are of one kind: each layer has the same
activation, and time constants or backward weights of its own in every network
or in none. That holds across processes too. Shares of one kind each, but not
of the same, are refused with a `ValueError` on every process, so that whether
networks go together does not depend on how many processes share them.
Networks may have taken different numbers of steps and keep different moments.
In Elisa, `made` and `shared_out` give every process networks of one kind, and
a fit of others is refused on all of them.

A population needs the library that `make population CORE=../elisa-learn` builds,
and raises an `ImportError` without it. The library brings every network's
losses together and takes all passes of a `fit` in one native call on each
process, on the processor or a GPU. A `callback`, `score`, `schedule` or
`checkpoint` is asked or written between the passes, at the same time on every
process, and may use the group itself. Rank 0 writes the checkpoint. A callback
that ends the fit on one process ends it on all. A fit whose
settings Elisa Learn's library does not take goes through Python, which names
a setting that is wrong. The library would not call a `train`, `evaluate` or other method of your own, so
`fit` refuses a population that has one with a `TypeError`: use `callback` or
`score`, or call `train` in a loop of your own.
When one process is interrupted or fails, the others end the fit
with a `GroupError` that says so. So they do in `train`, `evaluate` and the other
calls that report on every network.

In Elisa, `PopulationFit::observed` of
[`population_fit.elisa`](src/native/fitting/population_fit.elisa) fits the
networks on the processor and `observed_on` a copy of them on a GPU, with a
handler of `Observation` between the passes, as
[`watched_population.elisa`](tests/native/watched_population.elisa) does. A C
program calls `elisa_population_fit`, or `elisa_population_fit_observed` with
functions of its own between the passes.
[`population.elisa`](src/native/fitting/population.elisa) is the contract, and
[`population_consumer.c`](tests/native/population_consumer.c) a complete
program.

## Get started

You need:

- macOS, Linux, FreeBSD or Windows, on an x86-64 or ARM64 processor.
  [Platforms](#platforms) says which of these have been tested.
- Python 3.9 or newer.
- A C compiler. On Windows, use MinGW's or zig's, which link against
  Winsock.
- An Elisa Stage1 compiler (`elisac-stage1`) built from the compiler's
  `main` branch at commit `c0bfb58e0` or later. Older builds lack things
  that this library or the core library needs: error unions that work in
  generic functions and in `catch` arms, `ELISA_TARGET_BIG_ENDIAN`, the
  standard library's `monotonic_microseconds` clock, and the Metal code
  generation that the core library's Metal kernels are written for. After
  updating the compiler's checkout, build it again there with
  `scripts/elisac_stage1.sh --seed`. The copy installed at
  `~/.elisac/elisac-stage1` does not follow the checkout, so if you use it,
  install it again with the compiler's `scripts/install_stage1.sh`.
- A checkout of the core library beside this one, at
  `../elisa-learn`, built for the devices you want to use.
  Its README says how. `DataParallelNetwork` needs the core library's
  hooks for training one network across processes (a choice of GPU, a
  pause between each block's gradient and its step, and noise numbered by
  a sample's place in the whole batch), which its main branch has.

Build the transport and the launcher, and run the tests, from the repository root:

```sh
make
make test
```

Set `ELISAC=/path/to/elisac-stage1` when the compiler is not on your
`PATH`, and `CORE=/path/to/elisa-learn` when the core library
is somewhere else. If the compiler reports that the "stage1 product is
stale", rebuild it with `~/.elisac/stage1/scripts/elisac_stage1.sh --seed`
or point `ELISAC` at a fresh build. `make` builds everything anew once the
compiler has changed.

`make cross` builds the transport for every other system in
[Platforms](#platforms), into `build/cross/`, linking each with
[zig](https://ziglang.org), which carries every system's C library. For
Windows and Linux it also builds the other libraries, the programs and the C
tests, and it checks that a build for a big-endian processor stops with an
error.

`make windows-folder` gathers the programs, libraries and tests for Windows in
`build/windows-tests/`. Copy that folder to a Windows machine, which needs
nothing installed, and run `run-tests.cmd` in it. It writes each command, its
output and its exit status to `results.txt`.

Then make both libraries importable and run the example on three
processes:

```sh
export PYTHONPATH="$PWD/src:$PWD/../elisa-learn/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m elisa_le_distributed.launch --processes 3 examples/distributed_ensemble.py --device cpu
```

It trains an ensemble of 8 networks on two interleaved half moons and
prints the same lines as the core library's `examples/ensemble.py`.

## Train a distributed population

Write the script as if for one process, with a `ProcessGroup` around it
and `DistributedPopulation` in place of `GLEPopulation`:

```python
from elisa_le_distributed import DistributedPopulation, ProcessGroup

with ProcessGroup.from_environment() as group:
    population = DistributedPopulation.from_widths(8, 16, (2, 16, 2), group=group, seed=0, device="cpu")
    history = population.fit(inputs, targets, epochs=8, eta=0.1, validation=validation, restore_best=True,
                             dt=0.2, tau_m=0.5, tau_r=0.5)
    population.save("ensemble.json")
    if group.is_root:
        print(history.best_epoch)
```

Every process runs every line. Most calls exchange something, so every
process must make the same calls in the same order.

`inputs` and `targets` hold one entry per network, as `GLEPopulation`
takes them. Pass one for every network of the population, and each process
keeps its own, or pass one for each network of this process alone. The
networks a process trains are `population.networks`, a range of positions
in the whole population.

| Call | What each process gets |
| --- | --- |
| `from_widths`, `from_state_dicts`, `load` | Its own networks. Network `n` starts from the seed it would have in one process. `load` reads the file on rank 0 only. |
| `train`, `evaluate`, `train_blocks` | Every network's loss. |
| `train_sequences` | Every network's loss for each sequence. |
| `fit` | Every network's history. `score=` must return one number for each of this process's networks. `verbose=True` prints from rank 0. |
| `predict`, `to_device`, `state_dicts` | Only its own networks'. |
| `network(n)` | Network `n` of the whole population. |
| `save(path)` | Rank 0 writes every network to `path`. |
| `len(population)` | The size of the whole population. |
| `population.local` | Its own networks, as the `GLEPopulation` that trains them. |

A population's `train_blocks` and `train_sequences` need a GPU, as in the core library.

## Train one network on many processes

`DataParallelNetwork` trains one `MultilayerGLE` with block learning on
every process of a group. Each process keeps a copy of the network's
parameters and trains on its share of every batch: with a batch of 16
samples and 4 processes, rank 0 takes samples 0 to 3, rank 1 samples 4 to
7, and so on. After each block, the processes add their gradients, each
weighted by its share of the batch, and what the calibrated boundary
learned from their samples, and every process takes the same step.

The processes train on their processors or on GPUs. `device="cpu"`, which is
the default, needs no GPU and works on every system; `threads` says how many
threads each process may use. `device="auto"` takes a GPU where the process has
one and the processor otherwise, and `network.device` says which. A GPU that is
named and missing is an error. So is a group in which some processes train on
the processor and others on a GPU: the two round a step differently, and the
copies of the network would drift apart.

`make blocks CORE=../elisa-learn` builds the library, written in Elisa, that
adds up each block's numbers between the processes. Every kind of device needs it.
Elisa Learn's own library does the training. The processor computes in single
precision and refuses half.

Where Elisa Learn's training pauses after a pass of a block, a
static handler reduces gradients, calibration
statistics and loss together in FP64 over the same star or ring as a regular
sum. Every rank fits gains from the
rounded statistics. Only rank 0 carries the sums into the next block,
so earlier samples count once. Replay exchanges just the loss. The
optional `before_step` hook runs after the exchange, on every kind of device. A
program in Elisa watches its blocks there by a handler of `BlockPauses` around
`SharedNetworks::learn`, and one in C gives `elisa_shared_network_train` or
`elisa_blocks_train_watched` its function.

```python
from elisa_le_distributed import DataParallelNetwork, ProcessGroup

with ProcessGroup.from_environment() as group:
    network = DataParallelNetwork.from_widths(16, (2, 24, 1), group=group, seed=7, device="auto",
                                              activation="tanh")
    loss = network.train_blocks(inputs, targets, block=20, dt=0.1, tau_m=0.3, tau_r=0.3, eta=0.02)
    network.save("network.json")
```

`inputs` and `targets` hold frames of the whole batch, as
`MultilayerGLE.train_blocks` takes them, and each process keeps its own
samples; frames of this process's samples alone work too, for the inputs,
the targets or both. The losses each call returns are the whole batch's, on
every process.

The network learns as one trained on the whole batch in a single process:
the tests train for 20 blocks, with plain steps, with Gauss-Newton steps
and with empirical Fisher steps, on 1, 2 and 4 processes, and every block's
loss lies within 1e-4, relative, of the single process's. The empirical
Fisher folds the gradient the processes have already added, so its
curvature is the whole batch's too. The sums are added in a fixed order, so
two runs on the same number of processes give the same bits.

Networks train in FP32, whatever the device; only the sums are FP64. So the
weights of several processes differ from those of one in their last digits.
How far depends on how the network learns. `benchmarks/agreement.py` trains five
new networks for every row, in one process and in 2, 4 and 8, and compares all
their weights. The networks have 6 inputs, 20 hidden neurons and 5 outputs with
`tanh`, and learn for 24 blocks of 5 steps on 12 samples of random numbers, with
`dt` 0.1, `tau_m` 0.4 and `tau_r` 0.3. `eta` is 0.05 for plain steps and for a
momentum of 0.5, 0.005 for Adam and 0.5 for a curvature, which takes a probe
with every block. `damping` and `damping_floor` are 0.1 and 0.01, or both 1e-5
in the last rows, which only the processor can take. Each row has the largest
numbers of the processor, Metal and an RTX 4070 Ti SUPER, and the largest weight
that a single process came to:

| Steps | `trust` | `step_bound` | Largest difference | Mean difference | Largest weight |
| --- | --- | --- | --- | --- | --- |
| Plain | | | 8.9e-8 | 1.0e-8 | 0.5 |
| Momentum | | | 1.2e-7 | 1.1e-8 | 0.6 |
| Adam | | | 6.0e-8 | 5.8e-9 | 0.6 |
| Gauss-Newton | True | 0.005 | 3.0e-6 | 2.9e-7 | 0.6 |
| Gauss-Newton | True | None | 1.9e-6 | 1.8e-7 | 1.0 |
| Gauss-Newton | False | 0.005 | 3.3e-7 | 5.4e-8 | 0.6 |
| Gauss-Newton | False | None | every training diverged | | |
| Empirical Fisher | True | 0.005 | 2.0e-6 | 2.4e-7 | 0.5 |
| Empirical Fisher | True | None | 1.8e-6 | 2.0e-7 | 0.9 |
| Empirical Fisher | False | 0.005 | 3.0e-7 | 4.8e-8 | 0.6 |
| Empirical Fisher | False | None | 3.3e-4 | 2.2e-5 | 59.9 |
| Empirical Fisher, damping 1e-5 | True | 0.005 | 1.5e-6 | 1.2e-7 | 0.5 |
| Empirical Fisher, damping 1e-5 | True | None | 1.2e-6 | 9.8e-8 | 1.0 |
| Empirical Fisher, damping 1e-5 | False | 0.005 | 1.5e-6 | 1.2e-7 | 0.5 |
| Empirical Fisher, damping 1e-5 | False | None | 1.4e6 | 4.3e3 | 6.5e5 |

A trust region and a bound keep the steps along a curvature short, and with
either of them the weights differ by 3e-6 or less here. Without both, training
can run away: the weights grow until one process's network and several
processes' have nothing in common, or until a loss is infinite, which raises
`FloatingPointError`.

| Call | What it does |
| --- | --- |
| `DataParallelNetwork(network, group=..., device=..., threads=1)` | Shares `network`, a `MultilayerGLE` for the whole batch, out among the processes. Every process passes the same network. |
| `from_widths`, `from_state_dict`, `load` | Build the network, as `MultilayerGLE` would. `load` reads the file on rank 0 only. |
| `train_blocks(inputs, targets, ...)` | Trains with exact credit over blocks; returns the whole batch's loss. A `before_step` function sees each block with the whole batch's gradient and losses. |
| `evaluate(inputs, targets, ...)` | The whole batch's loss with learning off. Where one process cannot evaluate, the others raise a `GroupError`. |
| `state_dict()`, `network()` | The whole network, every sample's state included, on every process. |
| `save(path)` | Rank 0 writes the whole network in the format `MultilayerGLE.load` reads. |
| `checkpoint(path)`, `resume(path)` | Writes and reads everything the training carries on, as [Stop and go on](#stop-and-go-on) describes. |
| `samples`, `local` | This process's samples, and its share as a `MultilayerGLE`. |

A saved network resumes on any number of processes, since the file holds
the whole batch: `DataParallelNetwork.load(path, group=group)` shares it out
anew.
`examples/data_parallel.py` trains a small network this way:

```sh
python3 -m elisa_le_distributed.launch --processes 2 examples/data_parallel.py --device auto
```

### Stop and go on

`network.save` keeps the network. `network.checkpoint` also keeps what the
training has learned on the side: the boundary's gains, the curvature and the
trust region's damping. After `network.resume(path)`, as many processes as
before go on with the same bits as if they had never stopped, and another
number goes on with the same losses apart from rounding. The exception is a
curvature that needed more than a GPU's precision, whose first inversion
afterwards may round otherwise. A checkpoint from one kind of device resumes on
the other, with the same losses apart from rounding. Those that the processor
writes with a curvature hold it in double precision, and versions of this package
before that refuse them.

`train_blocks(..., cancelled=request)` ends before its next block once any
thread of any process has called `request.set()`, where `request` is an
`elisa_learn._library_binding.Cancellation`. Every process then raises
`TrainingCancelled`, whose `steps` says how many steps the network has learned.
Ctrl-C on one process ends the call on the others in the same way. Processes that pass different settings refuse to
train, and when one is lost the others raise a `GroupError`. The network must
then come from a checkpoint. [`--retries`](#on-one-machine) of the launcher starts
the processes again.

### From C

A C program calls the same library through `build/elisa_blocks.h`.
`elisa_blocks_share` cuts a process's part out of a network from Elisa Learn's
library, `elisa_blocks_train` trains it on the processor, through that same
library, or on the device of one of Elisa Learn's GPU libraries, `elisa_blocks_save` and `elisa_blocks_resume` keep checkpoints
that Python can read too, and `elisa_blocks_collect` gives every process the
whole network back.
[`blocks.elisa`](src/native/blocks/blocks.elisa) is the contract, and
[`blocks_consumer.c`](tests/native/blocks_consumer.c) a complete program.

`elisa_shared_network_open` cuts a process's part out of a network too, and the
library keeps it from then on, with all that it learns, on the processor or on a
GPU. The other functions `elisa_shared_network_*` train, judge, keep and lend it by
its number. [`owner_interface.elisa`](src/native/blocks/owner_interface.elisa) is
the contract.

A network that Elisa Learn's library holds, on the processor or on a GPU, stays
there. `elisa_blocks_join` meets the other processes and answers the context of an
`ElisaLearnBlockPartner`, with which Elisa Learn's own functions train, and
`elisa_blocks_leave` ends the call for all. `elisa_blocks_keep` and
`elisa_blocks_go_on` write and read the same checkpoints for such a network.
`elisa_blocks_divide` cuts a network for the whole batch into the processes'
samples, and `elisa_blocks_whole` puts it together again.
[`shared_calls.elisa`](src/native/blocks/shared_calls.elisa) is the contract, and
[`partners_consumer.c`](tests/native/partners_consumer.c) a complete program.

### From Elisa

A `SharedNetwork` of
[`network_owner.elisa`](src/native/blocks/network_owner.elisa) is one process's
part of a network that a group trains. A process finds its place in the
environment, joins, and makes the same network as the others:

```elisa
group: mutable JoinedGroup[Held] = try JoinedGroups::from_environment(1800, message[:])
seat = BlockGroups::seat_in(&group, message[:])
own: mutable SharedNetwork = try SharedNetworks::made(seat, batch, inputs, layers[:], descent, seed)
try SharedNetworks::to_device(&own, device, message[:])    # or stay on the processor
try SharedNetworks::learn(&own, seat, network_rule, block_rule, lessons, losses[:], null)
loss = try SharedNetworks::judge(&own, seat, network_rule, NetworkTrial{}, unseen[:], wanted[:])
try SharedNetworks::keep(&own, seat, "network.blocks")
SharedNetworks::ended(&own)
JoinedGroups::leave(move group)
```

`shared_out` begins with a network that every process has whole, such as one from
a file. `frames_of` takes a process's samples out of the frames of a batch.
`learn` and `judge` give every process the loss of the whole batch. `go_on` goes
on from a file that `keep` wrote, on any number of processes, and `whole` puts the
network together on every process. `to_processor` brings back what a GPU has
learned, `current` shows the process's part as it is now, and `rest` and
`scale_learning` do what they do for any network.

A program that keeps the network and its learning itself calls
[`shared_networks.elisa`](src/native/blocks/shared_networks.elisa) with its
`SharedNetworks::place_at`: `on_processor` and `on_device` train,
`loss_on_processor` and `loss_on_device` judge, `part_of` and `whole_of` cut a
network and put it together, and `save` and `restore` write a checkpoint and take
over one whose bytes `BlockFormat::read` gives to all processes.

The files in [`placement/`](src/native/placement) hold a process's place, its
share of the work and the joined group. They need nothing of Elisa Learn's.

Whoever trains by other calls that pause after each block handles their effects
with `AddingUp` and `Agreeing` of
[`shared_training.elisa`](src/native/blocks/shared_training.elisa).
[`shared_networks.elisa`](tests/native/shared_networks.elisa) among the tests is
a complete program, which the launcher starts.

#### Go on after a loss

A program that keeps a checkpoint after every pass, and looks for one when it starts,
goes on by itself when the launcher starts it again:

```elisa
own: mutable SharedNetwork = try SharedNetworks::made(seat, batch, inputs, layers[:], descent, seed)
if try SharedFiles::present(seat, "network.blocks"):
    try SharedNetworks::go_on(&own, seat, "network.blocks")
for pass_number in (SharedNetworks::counts(&own)[2].usize() / steps)..<passes |own|:
    try SharedNetworks::learn(&own, seat, network_rule, block_rule, lessons(pass_number), losses[:], null)
    try SharedNetworks::keep(&own, seat, "network.blocks")
```

`SharedFiles::present` of [`shared_files.elisa`](src/native/blocks/shared_files.elisa)
gives every process the answer of rank 0, and removes what a killed writer left half
written. The network's own count of steps says which passes it has learned. So a pass
that was interrupted is learned again from its beginning, and no pass is lost or learned
twice: the last file has the same bytes as one from an undisturbed training on as many
processes. A damaged file is an error, and never a reason to begin anew. A population
does the same with `loaded` and `save`.
[`restarted_training.elisa`](tests/native/restarted_training.elisa) among the tests kills
processes at every one of these moments.

#### A population

A population whose networks are shared out is a value too, a
`SharedPopulation`. Each process has the networks that `Shares` gives it, and
the whole is the population that one process makes from the same seed, bit by
bit:

```elisa
seat = BlockGroups::seat_in(&group, message[:])
own: mutable SharedPopulation = try SharedPopulations::made(seat, networks, batch, inputs, layers[:], descent, seed)
try SharedPopulations::trained(SharedPopulations::views(&own), seat, network_rule, own_inputs, own_targets, losses)
try SharedPopulations::save(SharedPopulations::views(&own), seat, PopulationFile.Checkpoint, path)
```

`SharedPopulations::views` lends the networks to a call and owns nothing. It
may serve many calls and shows what they changed, but it must not outlive the
population, nor be used after the population was lent to a GPU or given room
for more moments. For networks on a GPU, `current` brings the numbers up to
date; ask it again after each call that trains them.

Every process brings the lessons of its own networks and hears the losses of
all. The files in [`populations/`](src/native/populations) have the rest:

| Call | What it does |
| --- | --- |
| `made`, `shared_out`, `loaded` | A population from a seed, from one that every process has whole, or from a file |
| `trained`, `judged`, `fitted` | Learn from a chunk, measure without learning, or take the passes of a fit |
| `network` | One network of the whole, on every process |
| `save` | Write Elisa Learn's checkpoint of a population, or the JSON that Python reads |
| `lent`, `given_back` | Hand this process's networks to a GPU, and take them back with what they learned |
| `trained_on_device`, `judged_on_device` | The same as above on the GPU |
| `trained_blocks_on_device`, `trained_sequences_on_device` | Learn over blocks, or from sequences with a rate each |

A checkpoint opens in a group of any size, whatever size wrote it. Networks that
keep fewer moments of their gradients than others are saved with zeros for the
missing ones. Where there
are more processes than networks, the last ranks have none: they make every call
with no lessons and hear what the others hear. `loaded` goes by what a file
holds and refuses the JSON, which programs in Elisa cannot read yet. A process
that cannot do its part has its own error, and the others get
`SharedError.Parted`.

## Train a ridge model without Python

`build/ridge_train` trains a ridge model on several processes of one
machine. It is written in Elisa, starts and watches its own processes,
and needs only the system's C library.

```sh
make native CORE=../elisa-learn
build/ridge_train rows.bin model.ridge --penalty 0.5 --processes 4
```

Each process learns an equal run of the rows. The processes then merge what
they learned along a fixed tree, and rank 0 writes `model.ridge`, a checkpoint
that [Elisa Learn's library](https://github.com/torarinvik/elisa-learn/blob/main/docs/library.md)
loads from Elisa, C or Python.

| Option | Meaning |
| --- | --- |
| `--penalty P` | The ridge penalty, above zero. Required. |
| `--processes N` | How many processes to start. 1 by default. |
| `--save-every ROWS` | How many rows a process learns before it saves its part again. 65536 by default. |
| `--retries R` | How often to start again after losing a process. 2 by default. |
| `--resume` | Start from the parts an interrupted command left beside the checkpoint. The rows must be the same. |
| `--timeout SECONDS` | How long the processes wait for each other. 3600 by default. |
| `--keep-rounding` | Keep what rounding takes from the learners' numbers, for rows whose features nearly repeat each other. [Elisa Learn](https://github.com/torarinvik/elisa-learn/blob/main/docs/estimation.md#what-rounding-takes) says when that is worth its time. |

When a process is killed, the others stop and all start again from the parts
they had saved. The checkpoint has the same bytes as one from an undisturbed
run with the same number of processes. Another number of processes gives the
same model apart from rounding. If the command itself is killed, its processes
notice and stop.

A row that is not finite ends the command, and a checkpoint that was there
before stays as it is. No parts are left then, since the same rows would be
refused again. After any other failure the parts stay for `--resume`.

The rows file starts with the letters `ELROWS01`. Then come the number of
features, of responses and of rows, as 64-bit integers, and then each row's
features and responses as 64-bit floats, all least significant byte first.

The same training is one call of the library that `make ridge` builds:

| From | Call |
| --- | --- |
| C, with `build/elisa_ridge.h` | `elisa_ridge_train(&job, &lost, &cancelled)` |
| Python | `ridge.train("rows.bin", "model.ridge", penalty=0.5, processes=4)` |

`elisa_ridge_train_rounded` and the argument `rounding` of `ridge.train` are
`--keep-rounding` there.

Either can be cancelled from another thread, and Ctrl-C cancels the one in
Python. The parts then stay for a call that resumes. The library's processes
run the program `ridge_train`, or `ridge_train.exe` on Windows, which must lie
in the library's folder, where `make ridge` puts it, or be named by the
environment variable `ELISA_RIDGE_TRAIN`.

### On several machines

Each machine runs the command itself, with its own rank and the address of
rank 0's machine:

```sh
# On host-a:
ELISA_GROUP_SECRET=... build/ridge_train rows.bin model.ridge --penalty 0.5 --machines 2 --rank 0 --address host-a
# On host-b:
ELISA_GROUP_SECRET=... build/ridge_train rows.bin model.ridge --penalty 0.5 --machines 2 --rank 1 --address host-a
```

| Option | Meaning |
| --- | --- |
| `--machines N`, `--rank R` | How many machines there are, and which of them this is, from 0. |
| `--address HOST`, `--port PORT` | Where rank 0's machine is, by name or IPv4 address, and the port it listens on, 29500 by default. |
| `--own-rows` | The file holds this machine's rows alone. Without it every machine has the same file and learns its part of it. |
| `--everywhere` | Listen on every address without a secret. See [Who may join](#who-may-join). |

Each machine learns its rows by itself, keeps its part beside its checkpoint,
and only then meets the others to merge. Rank 0 writes `model.ridge`, which
has the same bytes as one from as many processes of one machine.

A machine that is lost while it learns is not missed until the merge. One
that is lost during the merge makes the others go back to their parts and
wait up to `--timeout` seconds for it, `--retries` times. Start it again with
`--resume`. If all machines read the same rows, any other machine may take its
rank. If the checkpoint is on a disk they share, the new machine goes on from
the lost one's part; otherwise it learns the part anew. Nothing starts a
machine again by itself.

If a machine is lost just as the last votes are exchanged, rank 0 may have
written the checkpoint while another machine still reports a loss. The
checkpoint is then whole, and the other machine's part can be deleted.

C calls `elisa_ridge_train_across(&job, &place, &lost, &cancelled, message, length)`
and Python calls `ridge.train_across(..., rank=0, machines=2, address="host-a", secret=...)`.

### Fits within a group

The library also has `elisa_ridge_fit`, which merges and solves the learners
that the processes of a group taught their own rows, on one machine or several.
[`ridge_interface.elisa`](src/native/fitting/ridge_interface.elisa) is the
contract, and [`ridge_consumer.c`](tests/native/ridge_consumer.c) uses all of it.

`make test-native` checks the trainer against Python's fit, kills some of its
processes and runs C programs on the generated headers of every library. With
`PYTHON=` it runs only what needs no Python. `make test-without-python` builds
and runs that part where Python can neither start nor load. On Debian and Ubuntu
`make python-free-build` does so as root in a folder that holds no Python at all,
and `make python-free-run` runs there what was built outside, without any
compiler.

A trainer that starts processes of its own finds its program through `/proc` on
Linux. In a container that does not let `/proc` be mounted, `python-free-run`
passes until `process_checks` reaches its fifth check, the first in which
`ridge_train` starts itself, and ends there. That check and the five after it,
which cover checkpoints, killed and interrupted processes, trainers on several
machines, the shared library and a file without rows, were shown on Ubuntu 24.04
outside the folder only. A record of every program started and every file
opened there names no Python program or library.

## Fit a square-root ridge model

Build the transport with `make` and the optional FP64 reduction with
`make ridge CORE=../elisa-learn PYTHON=python3`. Use the same Learn
revision and Python interpreter on each rank.

Call `elisa_le_distributed.ridge.fit(group, plan, shard, upper, targets, accumulate)`
in the same order on every rank. Construct a `RidgePlan` with the feature
width, output count and stable identifiers for the encoder, ordered output
alphabet, model version and batch. Each rank supplies its rank as the shard
number and the **same** packed upper triangle and transformed targets as
`array("d")` buffers. The group checks their digest and the plan before work.

The callback receives private copies scaled by the inverse square root of
the group size. Add the local rows in place using Learn's native update.
For an empty shard, leave both arrays untouched. The caller owns row
assignment and must ensure disjoint data and accurate identifiers.
Rank zero receives a `RidgeFit` with updated factors and weights.
On platforms with a thread CPU clock, `measure_cpu=True` records native
merge and solve CPU time in `reduction_cpu_ns`. The counter excludes
transport, argument conversion, result construction and the local fit. Other
ranks receive `None`. A reported accumulation or merge failure raises
`ReductionError` on every rank. Retry with the original prior. After a
transport failure, create a fresh group first.

Pass `cancelled=event.is_set` on any rank to enable cooperative cancellation.
Use a fast, nonblocking probe returning a boolean. Participants vote before
and after accumulation, after each distributed merge level and after the
root solve. A withdrawal raises `ReductionCancelled` (a `ReductionError`)
on every rank. A probe exception or invalid result fails the fit collectively.
In-flight native calls and transfers finish before the next vote. A request
after the last vote cannot withdraw the returned candidate. Check again
before publishing it. With no probe the fit adds no voting collectives.
Retry the batch from the unchanged prior with the request cleared. The
accumulator must keep any external side effects idempotent.

`Training::reduce` orders pairs through the static `Combine` effect.
The ridge handler uses Learn's QR merge. By default rank zero collects
and merges every state. With `paired=True` on all ranks, each odd rank
sends its factor and targets to its preceding neighbor over the ring.
Even ranks merge those pairs concurrently. An unpaired final rank keeps
its own state. Rank zero then collects one state per pair or singleton
and finishes the same tree, preserving the order of arithmetic. The
extra synchronization may outweigh the benefit for small groups.
Rebuild both with `make ridge` after an update: every rank must run the same version.

With CPU measurement enabled on all ranks, `pair_cpu_ns` on the root
contains each rank's native pair merge time, with zeros for ranks that
did no merge. The root's `reduction_cpu_ns` covers the remaining tree
and solve. Storage on rank zero still grows with group size.
Alternatively, pass `tree=True` on every rank to distribute every
merge level. Choose at most one of `paired` and `tree`. At stride S,
rank 2kS merges rank (2k+1)S if it exists. Strides double from one.
The root receives directly over the star. Other subtrees forward
over disjoint segments of the ring, using the existing connections.
Each rank reuses one incoming factor and projected target buffer.
The root solves once and avoids gathering a factor array proportional
to the number of ranks. Metadata still grows with the group. Relays
can increase total bytes transferred, especially for large strides.
`tree_cpu_ns` lists native merge times by rank in ascending level order
(zero per merge without timing). In this mode `reduction_cpu_ns` covers
the final solve. A failed merge drains the remaining transfers before
every rank rejects the candidate.

The collective does not save or activate a candidate.

## Start the processes

Every process reads its place from these environment variables:

| Variable | Meaning |
| --- | --- |
| `RANK` | This process's rank, from 0. |
| `WORLD_SIZE` | How many processes the group has. |
| `LOCAL_RANK` | This process's rank among those on its machine. |
| `MASTER_ADDR` | The host name or IPv4 address of rank 0's machine. |
| `MASTER_PORT` | The port rank 0 listens on; 29500 when unset. |
| `ELISA_GROUP_PARENT` | The process number of the program that started this one, if any, which the launcher sets. |

They are the variables PyTorch's launchers use. Without `RANK` and
`WORLD_SIZE`, a process forms a group of its own, so a distributed script
also runs as a plain script. A variable that is empty counts as one that is
unset. An error names the variable that is missing or wrong.
Programs in Elisa read the same place with `Placements::read`, and programs in C
with `elisa_group_place`.

A process that waits for its group gives up within about a second once the
program that `ELISA_GROUP_PARENT` names has gone, however it went. Leave the
variable unset where that program runs in another container, whose process
numbers mean nothing here. Where a shell or another wrapper stays between the
two, the process knows the starter by its number alone. It then waits until
its timeout if the number is still taken: by a killed starter whose own parent
has not asked how it ended, or by a later process that got the same number.
While the system looks up a host name nobody is asked. On Windows the system
ends the processes together with the launcher.

### On one machine

The launcher starts the processes and sets the variables:

```sh
python3 -m elisa_le_distributed.launch --processes 4 train.py --epochs 10
python3 -m elisa_le_distributed.launch --processes 4 -m my_package.train
```

It picks a free port from 20000 to 32767 unless you give `--port`. Those
ports lie below the ones the system hands to outgoing connections, so no
other program's connection takes the port before rank 0 listens on it.
When a process fails, the launcher stops the others and exits with the
failed process's status, and a launcher that is interrupted or terminated
stops them first. A process that a signal ended has the status 128 plus the
signal's number, as in a shell.

With `--retries R` the launcher starts all processes again after it lost one, up to
`R` times, and says which rank was lost, how, and which try begins:

```
launch: rank 1 was ended by signal 9; stopping the other processes
launch: starting all processes again, try 2 of 4
```

A process counts as lost when a signal from outside ended it: 1, 2, 9 or 15, as when
the system runs out of memory. One that ends with a status, or by a fault of its own
such as a panic, has an error that would come again, so the launcher returns its
status at once. The others end with a `GroupError` when one is lost, and the launcher
looks past them for the first. It cannot do so where a shell or another wrapper stays
between it and the program, since the wrapper turns the signal into a status. Windows
does not tell who ended a process, so `--retries` is refused there. No launcher starts
the processes of another machine again: that is for the cluster's own system.

The processes must go on by themselves from what they have kept, as
[Go on after a loss](#go-on-after-a-loss) shows.

The launcher is written in Elisa, so no Python process waits beside the
group. `make` puts it at `src/elisa_le_distributed/_launch`, where it also
starts programs in any other language:

```sh
src/elisa_le_distributed/_launch --processes 4 ./my_program --epochs 10
```

On Windows it is `_launch.exe`. A process there cannot be asked to stop, so the
launcher ends the others at once when one fails, and Windows ends them all when
the launcher itself is ended.

Processes of one machine talk through Unix-domain sockets rather than TCP,
which carry their bytes several times faster; the address `127.0.0.1`,
which the launcher sets, says that every process runs here.
[docs/transport.md](docs/transport.md#processes-of-one-machine) explains
how, and `ProcessGroup.from_environment(unix_sockets=False)` keeps a group
on TCP.

`--devices` hands each process a device in turn, through the variable
`ELISA_DEVICE`, which `device_from_environment()` reads. This runs one
process on the CPU and one on the Mac's GPU:

```sh
python3 -m elisa_le_distributed.launch --processes 2 --devices cpu,metal train.py
```

```python
from elisa_le_distributed import DistributedPopulation, ProcessGroup, device_from_environment

with ProcessGroup.from_environment() as group:
    population = DistributedPopulation.from_widths(8, 16, (2, 16, 2), group=group,
                                                   device=device_from_environment("cpu"))
```

### On several machines

Start one process for each rank, with the same `WORLD_SIZE` and
`MASTER_ADDR` everywhere:

```sh
# On host-a:
RANK=0 WORLD_SIZE=2 MASTER_ADDR=host-a python3 train.py
# On host-b:
RANK=1 WORLD_SIZE=2 MASTER_ADDR=host-a python3 train.py
```

The other machines must be able to reach rank 0's port, and all machines
each other's ports for the ring, which the system picks. They may start in any
order. `MASTER_ADDR` may be a name or an IPv4 address. A name is looked up
again while a machine waits, so rank 0's machine may come up later.

### Who may join

Set `ELISA_GROUP_SECRET` to the same text of at least 16 bytes on every
machine, or pass `secret=` to `ProcessGroup`. Make it long and random, for
example with `openssl rand -hex 32`. Every process then proves that it knows
the secret before it takes part, and never sends the secret itself. Rank 0
turns others away and goes on waiting for the right ones. Each process then
listens on every address of its machine, unless `MASTER_ADDR` is written as
127.0.0.1 or another address that starts with 127, which only one machine can
use.

Without a secret, anyone who can reach the port can join. Each process then
listens only at the address through which it reaches the group, rank 0 at
`MASTER_ADDR`. If that name stands for a loopback address on rank 0's own
machine, as on Debian, no other machine can reach it, and the message says so:
use the network address, or a secret. `ELISA_GROUP_EVERYWHERE=1`, or
`listen_everywhere=True`, listens on every address without a secret.

The secret guards joining only. What the processes send afterwards is neither
encrypted nor signed, so whoever can change the network's traffic can change
the training. On a network you do not trust, use a VPN.

### Under Slurm

Slurm starts the processes and numbers them itself. Map its numbers onto
the variables above in the batch script:

```sh
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun bash -c 'RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID \
              CUDA_VISIBLE_DEVICES=$SLURM_LOCALID python3 train.py'
```

### Under Kubernetes

Run one process per pod. Kubeflow's `PyTorchJob` sets `RANK`,
`WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` in each pod, so the script
needs nothing more.

### GPUs

A device name may say which of a backend's GPUs to use: `cuda:1`,
`rocm:0` or `metal:0`. Give each process of a machine a GPU of its own by
its local rank, for example `device=f"cuda:{placement.local_rank}"`, or list
them for the launcher: `--devices cuda:0,cuda:1,cuda:2,cuda:3`. The
launcher's `--gpu-per-process` instead shows each process only GPU `r`,
through `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES`, for scripts that
always use a backend's first GPU. A Mac has one GPU, which all its
processes share.

### Mixed groups

One group may mix machines of different processors and operating systems,
and processes that train on different devices. Each process greets rank 0
with the version of the protocol it speaks, and every number travels in
the same byte order, so nothing needs converting or configuring. Every
process must run the same release of this library. A tested example: one
process trains its share of a population on the CPU and another trains its
share on Metal, and each network learns as it does on its own device in one
process.

Sums have the same bits on every system, but training may round differently
from one system or device to another. The promise of the same bits as one
machine therefore holds for machines of one kind. In groups of a Mac and
ARM64 and x86-64 Linux machines, compared with one machine that did all the
work:

| Work | Largest relative difference |
| --- | --- |
| Transport: every sum and gather | none |
| Ridge fit, on Linux ARM64 with Linux x86-64 | none |
| Ridge fit, on a Mac with Linux, where the Mac uses Accelerate | 2e-15 |
| Population losses, FP32 | 2e-7 |

`DataParallelNetwork` keeps a copy of the weights on every process and takes
every step on each. Devices that round alike keep identical copies on macOS and
Linux. Between devices that do not, the copies stray: by 5e-8 after 16 blocks
in a test. A group that mixes the processor with GPUs is therefore refused. A
checkpoint holds rank 0's copy, so resuming from it makes them
equal again.

## Use the process group directly

`ProcessGroup` also offers the operations the population is built on, for
scripts of your own. Each one is a *collective*: every process of the group
must call it.

| Method | What it does |
| --- | --- |
| `barrier()` | Waits until every process has reached it. |
| `broadcast_bytes(data, root=0)` | Returns rank `root`'s bytes on every process. |
| `gather_bytes(data)` | Returns every process's bytes, in rank order, on rank 0, and `None` elsewhere. |
| `all_gather_bytes(data)` | Returns every process's bytes, in rank order, on every process. |
| `all_reduce_sum(values)` | Returns the sums of every process's numbers, position by position, as a tuple on every process. |
| `all_reduce_sum_into(buffer, method="auto")` | Replaces each number of a buffer of 32-bit or 64-bit floats, such as `array("f")` or a NumPy array, by its sum over every process. |
| `broadcast_object`, `gather_objects`, `all_gather_objects` | Do the same for any value JSON can hold. |

Sums travel through rank 0 for small buffers and round a ring of the
processes for buffers of 64 KiB or more, where every process does an equal
share of the work. Either way the numbers are added in a fixed order, so
every process gets the same bits, run after run.
[docs/transport.md](docs/transport.md) explains both routes.

In Elisa a joined group has the same operations, for numbers of any kind:

```elisa
include "src/native/placement/joined_collectives.elisa"

try JoinedGroups::barrier(&group)
try JoinedGroups::summed[f32](&group, gradient[:])               # in place, by the quicker route
loss = try JoinedGroups::mean(&group, Group::Weighed{value: own_loss, weight: samples})
parts = try JoinedGroups::gathered[f64](&group, scores[:])       # each process may give another number of them
first = JoinedGroups::given_by[f64](&parts, 0)
settings = try JoinedGroups::spread[u8](&group, 0, text[:])      # what rank 0 has, on every process
```

`collected` gathers on rank 0 alone, and `broadcast` fills a view that is equally long on
every process. A call that fails raises a `Faults::Fault`, which names the process and what went
wrong. [`joined_group.elisa`](tests/native/joined_group.elisa) is a complete program. C programs
call `elisa_joined_group_*`, which [docs/transport.md](docs/transport.md#the-c-interface) lists.

A collective waits at most `timeout` seconds for any one message: 1800 by
default, set through `ProcessGroup(..., timeout=...)` or
`ProcessGroup.from_environment(timeout=...)`.

## When something goes wrong

A failed collective raises `GroupError` with a message that names the
process and the cause. Examples:

- `rank 1 of 3: rank 0 closed its connection, so it has probably stopped`
- `rank 0 of 2: rank 1 is in a broadcast while this process is in a gather;
  every process must call the same collectives in the same order`
- `rank 0 of 4: only 2 of the 3 other processes connected to rank 0 before
  the timeout`
- `rank 1 of 3: rank 0 refused: two processes claimed rank 1`

When a machine loses its power or its network, the others notice within the
timeout, or within about two minutes if the timeout is longer. A program that
is stopped but still there is noticed only after the timeout.

[docs/transport.md](docs/transport.md) explains how the processes connect
and talk, and what the transport does not do.

## Platforms

| System | Processor | State |
| --- | --- | --- |
| macOS | ARM64 | Tested: the whole test suite passes, over Unix-domain sockets and TCP, on the CPU and on Metal. Also tested in groups with Linux machines. |
| macOS | x86-64 | Built by `make cross`; not run. |
| Linux | ARM64 | The native libraries are tested in containers and virtual machines, with `make test-machines`; the Python library is not run. |
| Linux | x86-64 | Tested on Ubuntu 24.04: the whole test suite passes, on the CPU and on CUDA. The native libraries are also tested in an emulated virtual machine, in groups with ARM64 Linux and macOS. |
| FreeBSD | x86-64, ARM64 | Built by `make cross`; not run. |
| Windows | ARM64 | The C tests pass on Windows 11: the transport with and without a secret, the launcher, populations, ridge training and training one network on the processor. Groups met over the loopback address alone. The Python package is not tested. |
| Windows | x86-64 | The same, under the emulation of Windows 11 on ARM64; not run on an x86-64 processor. |
| Any big-endian processor | | Refused when building, since the wire's numbers are little-endian. |

| Device | State |
| --- | --- |
| CPU | Tested on an ARM64 Mac and an x86-64 Linux machine, alone and beside a Metal or CUDA process in one group. |
| Metal | Tested: the core library's suite, and groups of Metal processes and of CPU and Metal processes. |
| CUDA | Tested on one GeForce RTX 4090 in the x86-64 Linux machine: the core library's suite, and groups of processes that share the card and of CPU and CUDA processes. Several cards are not tested. |
| ROCm | The core library's `make cross` builds its kernels and its host library for Linux on x86-64 and ARM64; not run. |

An ARM64 Mac with an Apple GPU and a rented x86-64 Linux machine with an NVIDIA
GPU were at hand, never in one group. Windows 11 and the machines of
`make test-machines` were containers and virtual machines on the Mac, each with
its own network address, so groups of separate computers, real networks between
them, and every other system and device are untested. The transport's code for
each system differs
in a few numbers and in Windows' socket calls, all in
`src/native/platform.elisa` and `src/native/system_errors.elisa`, so a
failure on an untested system will most likely show there. The transport
sees only bytes in host memory, whatever the device, so a ROCm process
joins a group as the others do.

## Test

After an edit in Elisa Learn, `make -j4 with-learn` builds its libraries for this
machine and this package's beside each other. Both keep the parts of their objects in
`build/parts`, so an edit compiles again only the functions that it changes and those
that take them in. Set `ELISA_STAGE1_PARTITION_OPTIMIZE=0` to compile every object as a
whole.

`make check` needs no compiler: it runs `ruff`, which also refuses a Python
function without complete type annotations, and fails when Python gains
loops beyond those listed in `tests/python_loops.txt`, since recurring work
belongs in Elisa, or when the C interface loses or changes what
`tests/published_interface.txt` lists. `make test-machines` gives every process a machine of its
own: a container with its own address, on a network that no other computer
reaches. It needs a running Docker and Zig, fetches nothing, and takes about
two minutes once built. It says so and fails where no Docker answers. On 2, 3,
4 and 8 machines it compares the transport and every kind of training with one
machine. It also delays, narrows, cuts and silences the network, and stops,
kills and replaces machines. `make test` runs every other test:

- `tests/group/` checks the transport: every collective, the ring's sums
  for every small group size and many buffer lengths, its order of
  addition and repeated bits, the checks of the protocol's version and of
  strangers connecting, and the messages of every failure.
- `tests/population/` trains one population in a single process and the
  same population on 1, 2 and 3 processes, then compares losses, histories,
  chosen epochs, predictions and saved files byte for byte. One test runs a
  group whose processes train on different devices, the CPU and a GPU.
- `tests/data_parallel/` trains one network on 1, 2 and 4 processes and
  checks every block's loss against one process trained on the whole
  batch, checks that repeated runs give the same bits, and resumes a saved
  network on another number of processes.
- `tests/test_benchmark.py` checks that the ring beats the star on a 64 MB
  sum over 4 processes.
- `tests/test_example.py` runs the examples through the launcher.

The tests that learn in blocks run on the processor, and again on a GPU where
the core library has a backend for one.

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/elisa_le_distributed/` | The Python library: process group, distributed population, launcher. Its `py.typed` tells type checkers to read its annotations; `make ridge` also writes the types of the ridge module. |
| `src/native/` | The transport, the launcher and the ridge trainer, in Elisa. `transport.elisa`, `launch.elisa` and `ridge_train.elisa` are their entry files. `placement/` holds how a process finds its place and its share of the work, `fitting/` the fits of populations and ridge models, and `blocks/` the training of one network. |
| `examples/` | Scripts to run through the launcher. |
| `benchmarks/` | Timings of the transport, and of fits shared by more and more processes, and how far several processes' weights lie from one's. |
| `tests/` | The tests: `group/` for the transport, `population/` for populations, `data_parallel/` for one network on many processes, `native/` for the C interfaces and the programs, `machines/` for groups of several machines, `windows/` for a run on Windows. |
| `docs/` | How the transport works, and what comes next. |

[docs/roadmap.md](docs/roadmap.md) describes what has been done and the
next steps: sums on the GPUs themselves, and running the untested
platforms.

## License

Zero-Clause BSD. See [LICENSE](LICENSE).
