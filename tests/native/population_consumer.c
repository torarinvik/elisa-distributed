/* Processes that fit one population together, as C programs would: Elisa Learn's library makes the networks. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"
#include "elisa_population.h"
#include "members.h"

enum { MEMBERS = 2, NETWORKS = 3, BATCH = 2, INPUTS = 2, HIDDEN = 5, STEPS = 6, PASSES = 20, MANY = 200000, COUNTS = 12 };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static float inputs[NETWORKS * STEPS * BATCH * INPUTS], targets[NETWORKS * STEPS * BATCH];
static uint8_t message[256];
static size_t cells_of_one;
static uint32_t cancelled;

/* Fit the networks FIRST up to LAST of the population, and leave every network's losses in `losses`. */
static float *fitted(uint32_t rank, const int32_t *sockets, size_t size, uint64_t first, uint64_t last, double *losses,
                     double rate, size_t count, int32_t expected) {
    uint64_t counts[COUNTS], widths[] = {INPUTS, HIDDEN, 1}, activations[] = {1, 0}, extras[] = {0, 0}, passes[2];
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .threads = 1};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .shuffled = 1};
    double *rates = calloc(2 * count, sizeof *rates), *seconds = rates + count;
    size_t own = last - first, frame = STEPS * BATCH;
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, 0) == 0);
    cells_of_one = elisa_learn_network_cells(counts, COUNTS);
    size_t cells = own * cells_of_one;
    float *network = calloc(cells, sizeof *network);
    REQUIRE(network != NULL && elisa_learn_network_begin(counts, COUNTS, network, cells, 1 + 2 * first) == 0);
    REQUIRE(rates != NULL);
    for (size_t pass = 0; pass < count; pass++) rates[pass] = rate;
    REQUIRE(elisa_population_fit(counts, COUNTS, network, cells, &rule, &plan, rates, count,
                                 inputs + first * frame * INPUTS, own * frame * INPUTS, targets + first * frame,
                                 own * frame, NULL, 0, NULL, 0, losses, count * NETWORKS, NULL, 0, seconds, count,
                                 passes, 2, &cancelled, rank, sockets, size, 20, message, sizeof message) == expected);
    REQUIRE(expected != 0 || passes[0] == count);
    free(rates);
    return network;
}

/* Cancels the fit once its first pass has left a loss. However slow the machine is, the fit then runs already. */
static void *cancelling(void *losses) {
    while (__atomic_load_n((const uint64_t *)losses, __ATOMIC_ACQUIRE) == 0) pause_for(1);
    __atomic_store_n(&cancelled, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void member(uint32_t rank, uint16_t port, const char *prefix) {
    int32_t sockets[MEMBERS], ring[2], alone[1] = {-1};
    uint64_t places[MEMBERS];
    double whole[PASSES * NETWORKS], shared[PASSES * NETWORKS];
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix,
                                strlen(prefix), 20, sockets, MEMBERS, ring, 2, places, MEMBERS, message, sizeof message));
    uint64_t first = rank == 0 ? 0 : 2, last = rank == 0 ? 2 : NETWORKS;
    float *one = fitted(0, alone, 1, 0, NETWORKS, whole, 0.05, PASSES, 0);
    float *part = fitted(rank, sockets, MEMBERS, first, last, shared, 0.05, PASSES, 0);
    REQUIRE(memcmp(whole, shared, sizeof whole) == 0);
    REQUIRE(memcmp(one + first * cells_of_one, part, (last - first) * cells_of_one * sizeof *part) == 0);
    REQUIRE(whole[PASSES * NETWORKS - 1] < whole[NETWORKS - 1]);
    /* One process's own mistake ends the fit of both, and the group stays usable. */
    free(fitted(rank, sockets, MEMBERS, first, last, shared, rank == 0 ? NAN : 0.05, PASSES, rank == 0 ? 11 : 13));
    REQUIRE(rank == 0 || strstr((char *)message, "another process") != NULL);
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    /* A thread of one process cancels the running fit of both. */
    pthread_t thread;
    double *many = calloc(MANY * NETWORKS, sizeof *many);
    REQUIRE(many != NULL && (rank == 0 || pthread_create(&thread, NULL, cancelling, many) == 0));
    free(fitted(rank, sockets, MEMBERS, first, last, many, 0.05, MANY, 5));
    REQUIRE(many[0] > 0 && (rank == 0 || pthread_join(thread, NULL) == 0));
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    free(many);
    free(one);
    free(part);
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
}

int main(int count, char **arguments) {
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)((index * 37 % 101) / 64.0 - 0.8);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)((index * 53 % 97) / 97.0);
    if (count == 3) {
        char prefix[1100];
        shared_prefix(prefix, sizeof prefix, "p", (unsigned)atoi(arguments[2]));
        member((uint32_t)atoi(arguments[1]), (uint16_t)atoi(arguments[2]), prefix);
        return 0;
    }
#ifndef _WIN32
    this_program = arguments[0];
#endif
    return failed_members(MEMBERS, test_port(7), "", -1) != 0;
}
