/* One machine of a group that fits a ridge model to rows spread over the machines.

   ridge fit                  the fits of a group that is connected already, by every route, checked against one
                              machine that merges the same parts
   ridge rows PATH WIDTH ROWS [SIZE RANK]
                              write a file of rows for `ridge_train`, or only the run of them that RANK of SIZE learns */
#include "elisa_learn.h"
#include "elisa_ridge.h"
#include "machine.h"

enum { WIDTH = 24, OUTPUTS = 3, ROWS = 6007, COUNTS = 5, PACKED = WIDTH * (WIDTH + 1) / 2, SOLVED = WIDTH * OUTPUTS };

static double features[ROWS * WIDTH], responses[ROWS * OUTPUTS];

static double value_of(size_t index) { return (double)(index * index * 7 % 10007) / 512.0 - 9.0; }

static size_t first_row(uint32_t rank) { return rank * (size_t)ROWS / machine.size; }

/* A learner of the rows of RANK, from its share of the prior. */
static double *learned(uint32_t rank, uint64_t *counts, size_t *size) {
    size_t first = first_row(rank), rows = first_row(rank + 1) - first;
    *size = elisa_learn_ridge_cells(WIDTH, OUTPUTS);
    double *cells = calloc(*size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_ridge_begin(counts, COUNTS, cells, *size, WIDTH, OUTPUTS, 0.5) == 0);
    REQUIRE(elisa_learn_ridge_share(counts, COUNTS, cells, *size, machine.size) == 0);
    REQUIRE(elisa_learn_ridge_observe(counts, COUNTS, cells, *size, features + first * WIDTH, rows * WIDTH,
                                      responses + first * OUTPUTS, rows * OUTPUTS, NULL) == 0);
    return cells;
}

/* What one machine finds that teaches a learner each part and merges them along the same tree. */
static void alone(double *weights) {
    double *cells[MOST_MACHINES];
    uint64_t counts[MOST_MACHINES][COUNTS];
    size_t size;
    for (uint32_t rank = 0; rank < machine.size; rank++) cells[rank] = learned(rank, counts[rank], &size);
    for (uint32_t stride = 1; stride < machine.size; stride *= 2)
        for (uint32_t left = 0; left + stride < machine.size; left += 2 * stride)
            REQUIRE(elisa_learn_ridge_merge(counts[left], COUNTS, cells[left], size, counts[left + stride], COUNTS,
                                            cells[left + stride], size) == 0);
    REQUIRE(elisa_learn_ridge_solve(counts[0], COUNTS, cells[0], size) == 0);
    REQUIRE(elisa_learn_ridge_coefficients(counts[0], COUNTS, cells[0], size, weights, SOLVED) == 0);
    for (uint32_t rank = 0; rank < machine.size; rank++) free(cells[rank]);
}

/* The same fit from packed factors, by ROUTE. Every machine's rows are a diagonal that depends on its rank. */
static uint64_t factored(uint32_t route) {
    double upper[PACKED] = {0}, targets[SOLVED], weights[SOLVED] = {0};
    uint32_t watched = 9;
    size_t room = elisa_ridge_times(machine.size), diagonal = 0;
    uint64_t *times = calloc(room, sizeof *times);
    REQUIRE(times != NULL);
    for (int row = 0; row < WIDTH; diagonal += (size_t)(WIDTH - row), row++) upper[diagonal] = 1;
    for (size_t index = 0; index < SOLVED; index++) targets[index] = value_of(index);
    REQUIRE(elisa_ridge_begin(upper, PACKED, targets, SOLVED, WIDTH, (const uint8_t *)"plan", 4, 0, &watched, machine.rank,
                              machine.sockets, machine.size, machine.timeout, machine.message, MESSAGE_BYTES) == 0);
    diagonal = 0;
    for (int row = 0; row < WIDTH; diagonal += (size_t)(WIDTH - row), row++) upper[diagonal] += (machine.rank + 1.0) / (row + 3);
    REQUIRE(elisa_ridge_finish(upper, PACKED, targets, SOLVED, weights, SOLVED, WIDTH, 1, route, 0, watched, -1, times, room,
                               machine.rank, machine.sockets, machine.size, machine.ring, 2, machine.timeout, machine.message,
                               MESSAGE_BYTES) == 0);
    free(times);
    return named(NAMELESS, weights, sizeof weights);
}

static void fit(void) {
    uint64_t counts[COUNTS], routes[3];
    size_t size;
    joined();
    double *cells = learned(machine.rank, counts, &size), weights[SOLVED], expected[SOLVED];
    REQUIRE(elisa_ridge_fit(counts, COUNTS, cells, size, (const uint8_t *)"rows", 4, NULL, machine.rank, machine.sockets,
                            machine.size, machine.ring, 2, machine.timeout) == 0);
    for (uint32_t route = 0; route < 3; route++) routes[route] = factored(route);
    REQUIRE(MIXED || (routes[0] == routes[1] && routes[1] == routes[2]));
    if (machine.rank == 0) {
        alone(expected);
        REQUIRE(counts[2] == ROWS);
        REQUIRE(elisa_learn_ridge_coefficients(counts, COUNTS, cells, size, weights, SOLVED) == 0);
        REQUIRE(MIXED || memcmp(weights, expected, sizeof weights) == 0);
        printf("rank 0: ridge %016llx %016llx, furthest from this machine alone %.1e\n",
               (unsigned long long)named(NAMELESS, weights, sizeof weights), (unsigned long long)routes[0],
               FURTHEST(weights, expected, SOLVED));
    }
    free(cells);
    left();
}

static void rows(const char *path, uint64_t width, uint64_t all, uint64_t size, uint64_t rank) {
    uint64_t share = all / size, longer = all % size, first = rank * share + (rank < longer ? rank : longer);
    uint64_t shape[] = {width, 1, share + (rank < longer)};
    FILE *file = fopen(path, "wb");
    REQUIRE(file != NULL && fwrite("ELROWS01", 1, 8, file) == 8 && fwrite(shape, 8, 3, file) == 3);
    for (uint64_t index = first * (width + 1); index < (first + shape[2]) * (width + 1); index++) {
        double value = value_of((index + index / (width + 1) * 31) % 100003);
        REQUIRE(fwrite(&value, 8, 1, file) == 1);
    }
    REQUIRE(fclose(file) == 0);
}

int main(int count, char **arguments) {
    const char *mode = count > 1 ? arguments[1] : "";
    for (size_t index = 0; index < ROWS * WIDTH; index++) features[index] = value_of(index + index / WIDTH);
    for (size_t index = 0; index < ROWS * OUTPUTS; index++) responses[index] = value_of(3 * index + 5);
    if (strcmp(mode, "fit") == 0) return fit(), 0;
    if (strcmp(mode, "rows") != 0 || (count != 5 && count != 7)) return 2;
    rows(arguments[2], strtoull(arguments[3], NULL, 10), strtoull(arguments[4], NULL, 10),
         count == 7 ? strtoull(arguments[5], NULL, 10) : 1, count == 7 ? strtoull(arguments[6], NULL, 10) : 0);
    return 0;
}
