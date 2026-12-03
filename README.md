# Elisa LE Distributed

Train Elisa Latent Equilibrium networks (the `elisa-latent-equilibrium` library) on
several processes at once: on one machine, or on many machines of a
cluster. The core library trains a *population* of independent networks
together on one device. This library shares such a population out among
processes, so that each process, and each GPU, trains only some of the
networks.

A population trained this way ends with exactly the same numbers as one
trained in a single process. On the CPU this holds to the last bit,
whatever the number of processes, and the tests check it.

The processes talk through a small transport written in Elisa, with a C
interface that Python loads. It needs nothing beyond the C library: no MPI
and no NCCL.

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

## Get started

You need:

- macOS or Linux.
- Python 3.9 or newer.
- A C compiler.
- An Elisa Stage1 compiler (`elisac-stage1`).
- A checkout of the core library beside this one, at
  `../elisa-latent-equilibrium`, built for the devices you want to use.
  Its README says how.

Build the transport and run the tests from the repository root:

```sh
make
make test
```

Set `ELISAC=/path/to/elisac-stage1` when the compiler is not on your
`PATH`, and `CORE=/path/to/elisa-latent-equilibrium` when the core library
is somewhere else. If the compiler reports that the "stage1 product is
stale", rebuild it with `~/.elisac/stage1/scripts/elisac_stage1.sh --seed`
or point `ELISAC` at a fresh build.

Then make both libraries importable and run the example on three
processes:

```sh
export PYTHONPATH="$PWD/src:$PWD/../elisa-latent-equilibrium/src${PYTHONPATH:+:$PYTHONPATH}"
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

`train_blocks` and `train_sequences` need a GPU, as in the core library.

## Start the processes

Every process reads its place from these environment variables:

| Variable | Meaning |
| --- | --- |
| `RANK` | This process's rank, from 0. |
| `WORLD_SIZE` | How many processes the group has. |
| `LOCAL_RANK` | This process's rank among those on its machine. |
| `MASTER_ADDR` | The host name or IPv4 address of rank 0's machine. |
| `MASTER_PORT` | The port rank 0 listens on; 29500 when unset. |

They are the variables PyTorch's launchers use. Without `RANK` and
`WORLD_SIZE`, a process forms a group of its own, so a distributed script
also runs as a plain script.

### On one machine

The launcher starts the processes and sets the variables:

```sh
python3 -m elisa_le_distributed.launch --processes 4 train.py --epochs 10
python3 -m elisa_le_distributed.launch --processes 4 -m my_package.train
```

It picks a free port unless you give `--port`. When a process fails, the
launcher stops the others and exits with the failed process's status.

### On several machines

Start one process for each rank, with the same `WORLD_SIZE` and
`MASTER_ADDR` everywhere:

```sh
# On host-a:
RANK=0 WORLD_SIZE=2 MASTER_ADDR=host-a python3 train.py
# On host-b:
RANK=1 WORLD_SIZE=2 MASTER_ADDR=host-a python3 train.py
```

Rank 0 listens on every network interface of its machine, so the other
machines must be able to reach its port.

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

The core library trains on the first GPU a process can see. To give each
process a GPU of its own, show it only that one, through
`CUDA_VISIBLE_DEVICES` on NVIDIA or `HIP_VISIBLE_DEVICES` on AMD. The
launcher's `--gpu-per-process` does this on one machine, giving rank `r`
GPU `r`. A Mac has one GPU, which all its processes share.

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
| `broadcast_object`, `gather_objects`, `all_gather_objects` | Do the same for any value JSON can hold. |

`all_reduce_sum` adds the numbers in rank order on rank 0, so every process
gets the same bits, run after run.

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

[docs/transport.md](docs/transport.md) explains how the processes connect
and talk, and what the transport does not do. It does not authenticate or
encrypt anything, so run groups only on networks you trust.

## Test

`make test` runs every test. The population tests train one population in a
single process and the same population on 1, 2 and 3 processes, then compare
losses, histories, chosen epochs, predictions and saved files byte for byte.
They run on the CPU.

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/elisa_le_distributed/` | The Python library: process group, distributed population, launcher. |
| `src/native/` | The transport, in Elisa. `group.elisa` is its entry file. |
| `examples/` | Scripts to run through the launcher. |
| `tests/` | The tests. `group/` tests the transport, `population/` the population. |
| `docs/` | How the transport works, and what comes next. |

[docs/roadmap.md](docs/roadmap.md) describes the next steps:
data-parallel training of one large network, and what the core library needs
for it.

## License

Zero-Clause BSD. See [LICENSE](LICENSE).
