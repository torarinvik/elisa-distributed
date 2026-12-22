/* Ridge fits by several processes through the generated header, with learners of Elisa Learn's library. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "elisa_learn.h"
#include "elisa_ridge.h"

enum { SIZE = 3, WIDTH = 4, OUTPUTS = 2, ROWS = 3001, LONG = 1500000, COUNTS = 5, PACKED = WIDTH * (WIDTH + 1) / 2 };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static uint8_t message[256];
static double features[ROWS * WIDTH], responses[ROWS * OUTPUTS];
static int32_t answer;

static double value_of(size_t index) { return (double)(index * index * 7 % 1009) / 512.0 - 1.0; }

static void write_rows(const char *path, uint64_t rows) {
    FILE *file = fopen(path, "wb");
    uint64_t shape[] = {WIDTH, OUTPUTS, rows};
    REQUIRE(file != NULL && fwrite("ELROWS01", 1, 8, file) == 8 && fwrite(shape, 8, 3, file) == 3);
    for (uint64_t row = 0; row < rows; row++) {
        REQUIRE(fwrite(features + row % ROWS * WIDTH, 8, WIDTH, file) == WIDTH);
        REQUIRE(fwrite(responses + row % ROWS * OUTPUTS, 8, OUTPUTS, file) == OUTPUTS);
    }
    REQUIRE(fclose(file) == 0);
}

static int alike(const double *one, const double *other, size_t count) {
    for (size_t index = 0; index < count; index++)
        if (!(fabs(one[index] - other[index]) <= 1e-9)) return 0;
    return 1;
}

/* The coefficients of the learner in the checkpoint at PATH. */
static void loaded(const char *path, double *weights) {
    uint64_t counts[COUNTS], needed = 0;
    REQUIRE(elisa_learn_ridge_saved_cells(path, &needed, 1) == 0);
    double *cells = calloc(needed, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_ridge_load(counts, COUNTS, cells, needed, path) == 0);
    REQUIRE(elisa_learn_ridge_coefficients(counts, COUNTS, cells, needed, weights, WIDTH * OUTPUTS) == 0);
    free(cells);
}

static void *cancelling(void *flag) {
    usleep(30000);
    __atomic_store_n((uint32_t *)flag, 1, __ATOMIC_RELEASE);
    return NULL;
}

/* One call teaches a learner with processes of its own. */
static void trained(const char *folder, double *weights) {
    char rows[128], checkpoint[128];
    double other[WIDTH * OUTPUTS];
    uint32_t lost = 9, cancelled = 0;
    snprintf(rows, sizeof rows, "%s/rows", folder);
    snprintf(checkpoint, sizeof checkpoint, "%s/model", folder);
    write_rows(rows, ROWS);
    ElisaRidgeJob job = {.rows = rows, .checkpoint = checkpoint, .penalty = 0.5, .save_every = 1024, .processes = 1, .timeout = 20};
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0 && lost == 0);
    loaded(checkpoint, weights);
    job.processes = SIZE;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0 && lost == 0);
    loaded(checkpoint, other);
    REQUIRE(alike(weights, other, WIDTH * OUTPUTS));
    job.penalty = -1;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 66 && strlen(elisa_ridge_status_text(66)) > 0);
    job.processes = 0;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 1);
    /* A thread withdraws the running call, and another call goes on from the parts it kept. */
    pthread_t thread;
    write_rows(rows, LONG);
    job.penalty = 0.5;
    job.processes = SIZE;
    REQUIRE(pthread_create(&thread, NULL, cancelling, &cancelled) == 0);
    REQUIRE(elisa_ridge_train(&job, &lost, &cancelled) == 5 && pthread_join(thread, NULL) == 0);
    job.resume = 1;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0);
    unlink(rows);
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 65);
    unlink(checkpoint);
    REQUIRE(waitpid(-1, NULL, WNOHANG) == -1);
}

static int32_t answered(void) { return answer; }

/* Merge what each process taught its own rows, as learners and as packed factors. */
static void member(uint32_t rank, uint16_t port, const char *prefix, const double *expected) {
    int32_t sockets[SIZE], ring[2];
    uint64_t places[SIZE], counts[COUNTS];
    size_t first = rank * (ROWS / SIZE), last = rank + 1 == SIZE ? ROWS : first + ROWS / SIZE;
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix, strlen(prefix),
                                20, sockets, SIZE, ring, 2, places, SIZE, message, sizeof message));
    size_t size = elisa_learn_ridge_cells(WIDTH, OUTPUTS);
    double *cells = calloc(size, sizeof *cells), weights[WIDTH * OUTPUTS] = {0};
    REQUIRE(cells != NULL);
    for (int turn = 0; turn < 3; turn++) {
        /* First all agree, then one names another prior, and then one withdraws. */
        uint32_t cancelled = turn == 2 && rank == 1;
        uint8_t identity[1] = {turn == 1 && rank == 2 ? 1 : 0};
        REQUIRE(elisa_learn_ridge_begin(counts, COUNTS, cells, size, WIDTH, OUTPUTS, 0.5) == 0);
        REQUIRE(elisa_learn_ridge_share(counts, COUNTS, cells, size, SIZE) == 0);
        REQUIRE(elisa_learn_ridge_observe(counts, COUNTS, cells, size, features + first * WIDTH, (last - first) * WIDTH,
                                          responses + first * OUTPUTS, (last - first) * OUTPUTS, NULL) == 0);
        int32_t status = elisa_ridge_fit(counts, COUNTS, cells, size, identity, 1, &cancelled, rank, sockets, SIZE, ring, 2, 20);
        REQUIRE(status == (turn == 0 ? 0 : turn == 1 ? 70 : 5));
        if (turn == 0 && rank == 0) {
            REQUIRE(counts[2] == ROWS);
            REQUIRE(elisa_learn_ridge_coefficients(counts, COUNTS, cells, size, weights, WIDTH * OUTPUTS) == 0);
            REQUIRE(alike(weights, expected, WIDTH * OUTPUTS));
        }
    }
    size_t room = elisa_ridge_times(SIZE);
    uint64_t *times = calloc(room, sizeof *times);
    REQUIRE(times != NULL);
    for (uint32_t route = 0; route < 4; route++) {
        /* A factor's rows add up alike along every route. The last turn withdraws after the rows. */
        double upper[PACKED] = {2, 0, 0, 0, 2, 0, 0, 2, 0, 2}, targets[WIDTH * OUTPUTS] = {2, 4, 6, 8, 2, 4, 6, 8};
        uint32_t watched = 9;
        answer = 0;
        REQUIRE(elisa_ridge_begin(upper, PACKED, targets, WIDTH * OUTPUTS, WIDTH, (const uint8_t *)"plan", 4,
                                  rank == 1 ? (uintptr_t)answered : 0, &watched, rank, sockets, SIZE, 20, message,
                                  sizeof message) == 0 && watched == 1);
        answer = route == 3;
        REQUIRE(elisa_ridge_finish(upper, PACKED, targets, WIDTH * OUTPUTS, weights, WIDTH * OUTPUTS, WIDTH, 1, route % 3,
                                   rank == 1 ? (uintptr_t)answered : 0, watched, -1, times, room, rank, sockets, SIZE, ring, 2,
                                   20, message, sizeof message) == (route == 3 ? 5 : 0));
        double solution[WIDTH * OUTPUTS] = {1, 2, 3, 4, 1, 2, 3, 4};
        REQUIRE(route == 3 || rank != 0 || alike(weights, solution, WIDTH * OUTPUTS));
    }
    REQUIRE(elisa_group_barrier(rank, sockets, SIZE, 20, message, sizeof message));
    free(times);
    free(cells);
    elisa_group_close(sockets, SIZE);
    elisa_group_close(ring, 2);
}

int main(void) {
    char folder[] = "/tmp/elisa-r-XXXXXX", prefix[64];
    double expected[WIDTH * OUTPUTS];
    uint16_t port = (uint16_t)(20000 + (getpid() + 29) % 12000);
    int failed = elisa_distributed_abi_version() != 1;
    for (size_t index = 0; index < ROWS * WIDTH; index++) features[index] = value_of(index + index / WIDTH);
    for (size_t index = 0; index < ROWS * OUTPUTS; index++) responses[index] = value_of(3 * index + 5);
    REQUIRE(mkdtemp(folder) != NULL);
    trained(folder, expected);
    rmdir(folder);
    snprintf(prefix, sizeof prefix, "/tmp/elisa-r-%d", (int)getpid());
    for (uint32_t rank = 0; rank < SIZE; rank++) {
        pid_t child = fork();
        if (child < 0) return 1;
        if (child == 0) {
            member(rank, port, prefix, expected);
            _exit(0);
        }
    }
    for (int rank = 0; rank < SIZE; rank++) {
        int status = 0;
        if (wait(&status) < 0 || status != 0) failed = 1;
    }
    return failed;
}
