/* One machine of a group that shares a population of networks out: the losses and the networks must have the bits
   that one machine finds that trains them all. */
#include "elisa_learn_networks.h"
#include "elisa_population.h"
#include "machine.h"

enum { NETWORKS = 9, BATCH = 4, INPUTS = 3, HIDDEN = 12, STEPS = 16, PASSES = 12, COUNTS = 12, FRAME = STEPS * BATCH };

static float inputs[NETWORKS * FRAME * INPUTS], targets[NETWORKS * FRAME];

/* Fit the networks FIRST up to LAST of the population, and leave every network's losses in LOSSES. */
static float *fitted(uint32_t rank, const int32_t *sockets, size_t size, size_t first, size_t last, double *losses, size_t *cells) {
    uint64_t counts[COUNTS], widths[] = {INPUTS, HIDDEN, 1}, activations[] = {1, 0}, extras[] = {0, 0}, passes[2];
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .threads = 1};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .shuffled = 1};
    double rates[PASSES], seconds[PASSES];
    size_t own = last - first;
    for (int pass = 0; pass < PASSES; pass++) rates[pass] = 0.05;
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, 0) == 0);
    *cells = elisa_learn_network_cells(counts, COUNTS);
    float *network = calloc(own * *cells, sizeof *network);
    REQUIRE(network != NULL && elisa_learn_network_begin(counts, COUNTS, network, own * *cells, 1 + 2 * first) == 0);
    REQUIRE(elisa_population_fit(counts, COUNTS, network, own * *cells, &rule, &plan, rates, PASSES,
                                 inputs + first * FRAME * INPUTS, own * FRAME * INPUTS, targets + first * FRAME, own * FRAME,
                                 NULL, 0, NULL, 0, losses, PASSES * NETWORKS, NULL, 0, seconds, PASSES, passes, 2, NULL, rank,
                                 sockets, size, machine.timeout, machine.message, MESSAGE_BYTES) == 0);
    return network;
}

int main(void) {
    int32_t nobody[1] = {-1};
    double whole[PASSES * NETWORKS], shared[PASSES * NETWORKS];
    size_t cells;
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)((index * 37 % 101) / 64.0 - 0.8);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)((index * 53 % 97) / 97.0);
    joined();
    size_t first = machine.rank * (size_t)NETWORKS / machine.size, last = (machine.rank + 1) * (size_t)NETWORKS / machine.size;
    float *one = fitted(0, nobody, 1, 0, NETWORKS, whole, &cells);
    float *part = fitted(machine.rank, machine.sockets, machine.size, first, last, shared, &cells);
    REQUIRE(MIXED || memcmp(whole, shared, sizeof whole) == 0);
    REQUIRE(memcmp(one + first * cells, part, (last - first) * cells * sizeof *part) == 0);
    REQUIRE(whole[PASSES * NETWORKS - 1] < whole[NETWORKS - 1]);
    printf("rank %u: population %016llx, furthest from this machine alone %.1e\n", machine.rank,
           (unsigned long long)named(NAMELESS, shared, sizeof shared), FURTHEST(shared, whole, PASSES * NETWORKS));
    free(one);
    free(part);
    left();
    return 0;
}
