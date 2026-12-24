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

/* What `watched` sees: the pass after which to answer with an ending, that answer, and how often it was called. */
typedef struct {
    uint64_t last;
    int32_t answer;
    uint64_t calls;
    double rate;
} Watching;

/* Halves the rate from the third pass on, scores every network by the pass, and ends the fit after pass `last`. */
static int32_t watched(void *context, uint64_t pass, uint32_t stage, double *values, uint64_t count) {
    Watching *watching = context;
    watching->calls++;
    if (stage == 1 && pass > 1) values[0] = watching->rate / 2;
    for (uint64_t index = 0; stage == 2 && index < count; index++) values[index] = (double)pass;
    return stage == 4 && pass == watching->last ? watching->answer : 0;
}

/* As `fitted`, with `watched` between the passes and the networks kept at `path` after each best one. */
static float *observed(uint32_t rank, const int32_t *sockets, size_t size, uint64_t first, uint64_t last, double *losses,
                       double *scores, uint64_t *passes, Watching *watching, const char *path, int32_t expected) {
    uint64_t counts[COUNTS], widths[] = {INPUTS, HIDDEN, 1}, activations[] = {1, 0}, extras[] = {0, 0};
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .threads = 1};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .shuffled = 1};
    ElisaLearnFitObserver observer = {.context = watching, .watch = watched, .network_path = (const uint8_t *)path,
                                      .hold = 1, .stages = 7, .text = 2};
    ElisaLearnFitPlace place = {0};
    double rates[PASSES], seconds[PASSES];
    uint8_t refusal[256];
    size_t own = last - first, frame = STEPS * BATCH;
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, 0) == 0);
    size_t cells = own * elisa_learn_network_cells(counts, COUNTS);
    float *network = calloc(cells, sizeof *network);
    REQUIRE(network != NULL && elisa_learn_network_begin(counts, COUNTS, network, cells, 1 + 2 * first) == 0);
    for (size_t pass = 0; pass < PASSES; pass++) rates[pass] = watching->rate;
    REQUIRE(elisa_population_fit_observed(
                0, 0, counts, COUNTS, network, cells, &rule, &plan, &observer, rates, PASSES, inputs + first * frame * INPUTS,
                own * frame * INPUTS, targets + first * frame, own * frame, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                losses, PASSES * NETWORKS, NULL, 0, scores, PASSES * NETWORKS, seconds, PASSES, passes, 2, NULL, 0, NULL,
                0, &place, refusal, sizeof refusal, &cancelled, rank, sockets, size, 20, message,
                sizeof message) == expected);
    return network;
}

/* Whether the files hold the same bytes, of which there are some. */
static int same_files(const char *one, const char *other) {
    FILE *left = fopen(one, "rb"), *right = fopen(other, "rb");
    int first = 0, second = 0;
    long count = 0;
    REQUIRE(left != NULL && right != NULL);
    while (first == second && first != EOF) {
        first = fgetc(left);
        second = fgetc(right);
        count++;
    }
    fclose(left);
    fclose(right);
    return first == second && count > 100;
}

/* What comes between the passes on one process ends the fit on both, and rank 0 keeps the networks of both. */
static void watching(uint32_t rank, const int32_t *sockets, uint64_t first, uint64_t last) {
    const int32_t alone[1] = {-1};
    double whole[PASSES * NETWORKS], shared[PASSES * NETWORKS], one_scores[PASSES * NETWORKS], scores[PASSES * NETWORKS];
    uint64_t one_passes[2], passes[2];
    char kept[64], file[64];
    snprintf(kept, sizeof kept, "build/population_alone.%u.json", rank);
    snprintf(file, sizeof file, "build/population_shared.%u.json", rank);
    remove(file);
    cancelled = 0;
    Watching ends = {.last = 7, .answer = 1, .rate = 0.05}, goes_on = {.last = PASSES, .rate = 0.05};
    float *one = observed(0, alone, 1, 0, NETWORKS, whole, one_scores, one_passes, &ends, kept, 0);
    float *part = observed(rank, sockets, MEMBERS, first, last, shared, scores, passes, rank == 1 ? &ends : &goes_on, file, 0);
    REQUIRE(passes[0] == 8 && passes[1] == 8 && one_passes[0] == 8 && goes_on.calls + (rank == 1) * 24 == 24);
    REQUIRE(memcmp(whole, shared, 8 * NETWORKS * sizeof *whole) == 0);
    REQUIRE(memcmp(one_scores, scores, 8 * NETWORKS * sizeof *scores) == 0);
    REQUIRE(memcmp(one + first * cells_of_one, part, (last - first) * cells_of_one * sizeof *part) == 0);
    if (rank == 0) {
        REQUIRE(same_files(kept, file));
    } else {
        FILE *none = fopen(file, "rb");
        REQUIRE(none == NULL);
    }
    free(one);
    free(part);
    /* A process that gives up ends the fit of both, and the others hear of it at once. */
    Watching leaves = {.last = 2, .answer = 2, .rate = 0.05};
    free(observed(rank, sockets, MEMBERS, first, last, shared, scores, passes, rank == 1 ? &leaves : &goes_on, NULL, 5));
    REQUIRE(passes[0] == 3 && strstr((char *)message, "withdrew") != NULL);
    /* A file that rank 0 cannot write ends it too. */
    free(observed(rank, sockets, MEMBERS, first, last, shared, scores, passes, &goes_on, "build/missing/file.json",
                  rank == 0 ? 6 : 5));
    REQUIRE(passes[0] == 1 && elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    remove(kept);
    remove(file);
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
    /* Two values for each network, row after row, are heard by both. One process that has none tells the other. */
    double own[2 * NETWORKS], all_values[2 * NETWORKS];
    size_t here = last - first;
    for (size_t row = 0; row < 2; row++)
        for (size_t index = 0; index < here; index++) own[row * here + index] = 10.0 * row + first + index;
    REQUIRE(elisa_population_values(NETWORKS, 2, own, 2 * here, 1, all_values, 2 * NETWORKS, rank, sockets, MEMBERS, 20, message, sizeof message) == 0);
    for (size_t index = 0; index < 2 * NETWORKS; index++) REQUIRE(all_values[index] == 10.0 * (index / NETWORKS) + index % NETWORKS);
    REQUIRE(elisa_population_values(NETWORKS, 2, own, 2 * here, rank, all_values, 2 * NETWORKS, rank, sockets, MEMBERS, 20, message, sizeof message) == 13);
    REQUIRE(elisa_population_values(NETWORKS, 2, own, 2 * here - rank, 1, all_values, 2 * NETWORKS, rank, sockets, MEMBERS, 20, message, sizeof message) == (rank == 0 ? 13 : 1));
    REQUIRE(rank != 0 || strstr((char *)message, "another process") != NULL);
    /* The file is that of the whole population. */
    char path[1200];
    uint64_t counts[COUNTS], widths[] = {INPUTS, HIDDEN, 1}, activations[] = {1, 0}, extras[] = {0, 0}, sizes[2];
    shared_prefix(path, sizeof path, "s", port);
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, 0) == 0);
    REQUIRE(elisa_population_save(counts, COUNTS, part, here * cells_of_one, NETWORKS, 0, path, rank, sockets, MEMBERS, 20, message, sizeof message) == 0);
    if (rank == 0) {
        float *read = calloc(NETWORKS * cells_of_one, sizeof *read);
        REQUIRE(read != NULL && elisa_learn_network_saved_sizes(path, &sizes[0], 1, &sizes[1], 1) == 0 && sizes[1] == NETWORKS * cells_of_one);
        REQUIRE(elisa_learn_network_load(counts, COUNTS, read, NETWORKS * cells_of_one, path) == 0);
        REQUIRE(memcmp(read, one, NETWORKS * cells_of_one * sizeof *one) == 0 && remove(path) == 0);
        free(read);
    }
    REQUIRE(elisa_population_save(counts, COUNTS, part, here * cells_of_one, NETWORKS, 2, path, rank, sockets, MEMBERS, 20, message, sizeof message) == 1);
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
    watching(rank, sockets, first, last);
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
