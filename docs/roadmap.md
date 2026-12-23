# Roadmap

## Done: distributed populations

A population of independent networks can be shared out among processes
and machines, with the same results as in one process. Because the
networks are independent, the processes exchange only losses and
checkpoints.

## Done: one network, many processes

`DataParallelNetwork` trains *one* network faster by splitting each batch
among processes. This is called synchronous data-parallel training. Every
process holds a copy of the same network and works out the gradient its
part of the batch asks for. The processes then add their gradients
together before any of them takes a step, so all copies stay identical,
and the losses match training on the whole batch in one process to about
five significant digits. Repeated runs with the same number of processes
give identical bits.

Block learning in the core library suits this. It computes each block's
gradient in one phase and applies it in the next, so the adding happens
between the two. The core library gained five hooks for it, each covered
by its own tests:

1. **A choice of GPU.** A process can name its GPU, so processes on one
   machine need not hide GPUs from each other.
2. **Access to the gradient.** The device address and stream of the
   gradient buffers.
3. **A pause between gradient and step.** `train_blocks(before_step=...)`
   runs a caller's code after each block's gradient phase and before its
   step phase.
4. **Noise that follows the sample.** Noise drawn per sample is drawn by
   the sample's position in the whole batch (`first_sample` and
   `whole_batch`), so splitting the batch does not change it.
5. **A public fitting loop.** `PopulationFitting` is public, so
   `DistributedPopulation` no longer reuses a private class.

The hooks are on the core library's main branch.

The transport gained what this needs:

- **A ring all-reduce** for 32-bit and 64-bit floats, with a fixed order of
  addition, so every process gets the same bits. Sums of 64 KiB or more
  take the ring by default; on 64 MB with 4 processes it beats the star.
- **Unix-domain sockets between processes of one machine**, which carry
  their bytes about twice as fast as TCP there.
- **A wire format for mixed machines**: little-endian numbers and a
  protocol version checked when a process joins.
- **Mixed devices**: the launcher's `--devices` gives each process its own
  device, so a group can train on CPUs and GPUs at once.
- **Windows**, through Winsock, beside macOS, Linux and FreeBSD.

## Next: sums on the GPU

Today a gradient is copied from the GPU to the host, added there across
processes and copied back. On machines with several GPUs of one kind, the
sum could stay on the devices, through NCCL for CUDA or RCCL for ROCm,
using the gradient's device address and stream that the core library
already offers. The host route would stay for mixed groups, whose GPUs
cannot talk to each other directly.

## Next: test the untested platforms

The whole test suite passes on x86-64 Linux, on the CPU and on one NVIDIA GPU.
`make test-machines` runs the native libraries on ARM64 Linux, in containers, and
the C tests have run on Windows 11. The FreeBSD builds of the transport are
cross-compiled on every change but have not run yet; the README's
[Platforms](../README.md#platforms) section lists each platform's state. The next
steps are the Python package on Windows, several GPUs in one machine, and groups
of separate computers on a real network.

## Later: local updates

The processes could exchange gradients less often: each takes several
steps on its own, then all average their networks. This is research rather
than engineering. It trades exact agreement with single-process training
for less communication.
