# Roadmap

## Done: distributed populations

A population of independent networks can be shared out among processes
and machines, with the same results as in one process. Because the
networks are independent, the processes exchange only losses and
checkpoints, and the core library needed no changes.

## Next: one network, many devices

The next goal is training *one* network faster by splitting each batch
among processes. This is called synchronous data-parallel training. Every
process holds a copy of the same network and works out the weight changes
its part of the batch asks for. The processes then add their changes
together before any of them takes a step. All copies stay identical, and
the result matches training on the whole batch in one process.

Block learning in the core library suits this. It computes each block's
gradient in one phase and applies it in the next, so the adding can happen
between the two.

To make that possible, the core library needs a few small hooks:

1. **A choice of GPU.** The core library always uses the first GPU it can
   see. A process should be able to name its GPU, so that processes on one
   machine need not hide GPUs from each other.
2. **Access to the gradient.** The device address and stream of the
   gradient buffers, so the transport can add them across processes on the
   device itself.
3. **A pause between gradient and step.** A way for a caller to run code
   after the gradient phase and before the step phase of each block.
4. **Noise that follows the sample.** Where noise is drawn per sample, it
   must be drawn by the sample's position in the whole batch, not in the
   process's part, so that splitting the batch does not change it.
5. **A public fitting loop.** `DistributedPopulation` reuses the core
   library's private `PopulationFitting` class. Making it public would make
   that reuse safe.

The transport also needs a faster all-reduce for this. Gradients are large
and are exchanged every step, so they should travel around a ring of
processes, or between GPUs directly, rather than all through rank 0.

## Later: local updates

Once data-parallel training works, the processes could exchange weights
less often: each takes several steps on its own, then all average their
networks. This is research rather than engineering. It trades exact
agreement with single-process training for less communication.
