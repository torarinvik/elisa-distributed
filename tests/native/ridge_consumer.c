/* Ridge fits by several processes through the generated header, with learners of Elisa Learn's library. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_ridge.h"
#include "members.h"

enum { MEMBERS = 3, WIDTH = 4, OUTPUTS = 2, ROWS = 3001, MANY = 1500000, COUNTS = 5, PACKED = WIDTH * (WIDTH + 1) / 2 };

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
    FILE *file = file_opened(path, "wb");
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

/* What the learner in the checkpoint at PATH does with what rounding takes. */
static uint32_t kind_of(const char *path) {
    uint64_t counts[COUNTS], needed = 0;
    uint32_t kind = 9;
    REQUIRE(elisa_learn_ridge_saved_cells(path, &needed, 1) == 0);
    double *cells = calloc(needed, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_ridge_load(counts, COUNTS, cells, needed, path) == 0);
    REQUIRE(elisa_learn_ridge_rounding(counts, COUNTS, cells, needed, &kind, 1) == 0);
    free(cells);
    return kind;
}

/* A call to withdraw once rank 0 has kept the part of its work named PART, unless the call has ended before. */
typedef struct {
    char part[1300];
    uint32_t cancelled, ended;
} Withdrawal;

static void *cancelling(void *given) {
    Withdrawal *withdrawal = given;
    FILE *kept = NULL;
    while (kept == NULL && !__atomic_load_n(&withdrawal->ended, __ATOMIC_ACQUIRE)) {
        kept = file_opened(withdrawal->part, "rb");
        if (kept == NULL) pause_for(1);
    }
    if (kept != NULL) fclose(kept);
    __atomic_store_n(&withdrawal->cancelled, 1, __ATOMIC_RELEASE);
    return NULL;
}

/* What the call for JOB answers when a thread withdraws it midway. */
static int32_t withdrawn(const ElisaRidgeJob *job) {
    Withdrawal withdrawal = {.ended = 0};
    uint32_t lost = 0;
    pthread_t thread;
    ridge_part(withdrawal.part, sizeof withdrawal.part, job->checkpoint, MEMBERS, WIDTH, OUTPUTS, MANY, job->penalty);
    REQUIRE(pthread_create(&thread, NULL, cancelling, &withdrawal) == 0);
    int32_t status = elisa_ridge_train(job, &lost, &withdrawal.cancelled);
    __atomic_store_n(&withdrawal.ended, 1, __ATOMIC_RELEASE);
    REQUIRE(pthread_join(thread, NULL) == 0);
    return status;
}

/* One call teaches a learner with processes of its own. */
static void trained(const char *prefix, double *weights) {
    char rows[1200], checkpoint[1200];
    double other[WIDTH * OUTPUTS];
    uint32_t lost = 9;
    int32_t status = 0;
    snprintf(rows, sizeof rows, "%s-rows", prefix);
    snprintf(checkpoint, sizeof checkpoint, "%s-mödel", prefix);
    write_rows(rows, ROWS);
    ElisaRidgeJob job = {.rows = rows, .checkpoint = checkpoint, .penalty = 0.5, .save_every = 1024, .processes = 1, .timeout = 20};
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0 && lost == 0);
    loaded(checkpoint, weights);
    job.processes = MEMBERS;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0 && lost == 0);
    loaded(checkpoint, other);
    REQUIRE(alike(weights, other, WIDTH * OUTPUTS));
    /* A learner that keeps what rounding takes is another kind, and gives the same weights here. */
    REQUIRE(elisa_ridge_train_rounded(&job, 0, &lost, NULL) == 0);
    REQUIRE(kind_of(checkpoint) == 0);
    REQUIRE(elisa_ridge_train_rounded(&job, 1, &lost, NULL) == 0 && lost == 0);
    REQUIRE(kind_of(checkpoint) == 1);
    REQUIRE(elisa_ridge_train_rounded(&job, 2, &lost, NULL) == 1);
    loaded(checkpoint, other);
    REQUIRE(alike(weights, other, WIDTH * OUTPUTS));
    job.penalty = -1;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 66 && strlen(elisa_ridge_status_text(66)) > 0);
    job.processes = 0;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 1);
    /* A thread withdraws the running call, and another call goes on from the parts it kept. A call that ends before it
       hears of that is made again. */
    write_rows(rows, MANY);
    job.penalty = 0.5;
    job.processes = MEMBERS;
    for (int tries = 0; tries < 20 && status == 0; tries++) status = withdrawn(&job);
    REQUIRE(status == 5);
    job.resume = 1;
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 0);
    file_removed(rows);
    REQUIRE(elisa_ridge_train(&job, &lost, NULL) == 65);
    file_removed(checkpoint);
#ifndef _WIN32
    REQUIRE(waitpid(-1, NULL, WNOHANG) == -1);
#endif
}

static int32_t answered(void) { return answer; }

/* Merge what each process taught its own rows, as learners and as packed factors. */
static void member(uint32_t rank, uint16_t port, const char *prefix, const double *expected) {
    int32_t sockets[MEMBERS], ring[2];
    uint64_t places[MEMBERS], counts[COUNTS];
    size_t first = rank * (ROWS / MEMBERS), last = rank + 1 == MEMBERS ? ROWS : first + ROWS / MEMBERS;
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix, strlen(prefix),
                                20, sockets, MEMBERS, ring, 2, places, MEMBERS, message, sizeof message));
    size_t size = elisa_learn_ridge_cells(WIDTH, OUTPUTS);
    double *cells = calloc(size, sizeof *cells), weights[WIDTH * OUTPUTS] = {0};
    REQUIRE(cells != NULL);
    for (int turn = 0; turn < 3; turn++) {
        /* First all agree, then one names another prior, and then one withdraws. */
        uint32_t cancelled = turn == 2 && rank == 1;
        uint8_t identity[1] = {turn == 1 && rank == 2 ? 1 : 0};
        REQUIRE(elisa_learn_ridge_begin(counts, COUNTS, cells, size, WIDTH, OUTPUTS, 0.5) == 0);
        REQUIRE(elisa_learn_ridge_share(counts, COUNTS, cells, size, MEMBERS) == 0);
        REQUIRE(elisa_learn_ridge_observe(counts, COUNTS, cells, size, features + first * WIDTH, (last - first) * WIDTH,
                                          responses + first * OUTPUTS, (last - first) * OUTPUTS, NULL) == 0);
        int32_t status = elisa_ridge_fit(counts, COUNTS, cells, size, identity, 1, &cancelled, rank, sockets, MEMBERS, ring, 2, 20);
        REQUIRE(status == (turn == 0 ? 0 : turn == 1 ? 70 : 5));
        if (turn == 0 && rank == 0) {
            REQUIRE(counts[2] == ROWS);
            REQUIRE(elisa_learn_ridge_coefficients(counts, COUNTS, cells, size, weights, WIDTH * OUTPUTS) == 0);
            REQUIRE(alike(weights, expected, WIDTH * OUTPUTS));
        }
    }
    size_t room = elisa_ridge_times(MEMBERS);
    uint64_t *times = calloc(room, sizeof *times);
    REQUIRE(times != NULL);
    for (uint32_t route = 0; route < 4; route++) {
        /* A factor's rows add up alike along every route. The last turn withdraws after the rows. */
        double upper[PACKED] = {2, 0, 0, 0, 2, 0, 0, 2, 0, 2}, targets[WIDTH * OUTPUTS] = {2, 4, 6, 8, 2, 4, 6, 8};
        uint32_t watched = 9;
        answer = 0;
        REQUIRE(elisa_ridge_begin(upper, PACKED, targets, WIDTH * OUTPUTS, WIDTH, (const uint8_t *)"plan", 4,
                                  rank == 1 ? (uintptr_t)answered : 0, &watched, rank, sockets, MEMBERS, 20, message,
                                  sizeof message) == 0 && watched == 1);
        answer = route == 3;
        REQUIRE(elisa_ridge_finish(upper, PACKED, targets, WIDTH * OUTPUTS, weights, WIDTH * OUTPUTS, WIDTH, 1, route % 3,
                                   rank == 1 ? (uintptr_t)answered : 0, watched, -1, times, room, rank, sockets, MEMBERS, ring, 2,
                                   20, message, sizeof message) == (route == 3 ? 5 : 0));
        double solution[WIDTH * OUTPUTS] = {1, 2, 3, 4, 1, 2, 3, 4};
        REQUIRE(route == 3 || rank != 0 || alike(weights, solution, WIDTH * OUTPUTS));
    }
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    free(times);
    free(cells);
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
}

/* The members take from a file what the training in `main` found. */
static void expected_kept(const char *path, const char *mode, double *expected) {
    FILE *file = file_opened(path, mode);
    REQUIRE(file != NULL);
    size_t moved = mode[0] == 'w' ? fwrite(expected, sizeof *expected, WIDTH * OUTPUTS, file)
                                  : fread(expected, sizeof *expected, WIDTH * OUTPUTS, file);
    REQUIRE(moved == WIDTH * OUTPUTS && fclose(file) == 0);
}

int main(int count, char **arguments) {
    char prefix[1100], kept[1200];
    double expected[WIDTH * OUTPUTS];
    uint16_t port = count == 3 ? (uint16_t)atoi(arguments[2]) : test_port(29);
    shared_prefix(prefix, sizeof prefix, "r", port);
    snprintf(kept, sizeof kept, "%s-expected", prefix);
    for (size_t index = 0; index < ROWS * WIDTH; index++) features[index] = value_of(index + index / WIDTH);
    for (size_t index = 0; index < ROWS * OUTPUTS; index++) responses[index] = value_of(3 * index + 5);
    if (count == 3) {
        expected_kept(kept, "rb", expected);
        member((uint32_t)atoi(arguments[1]), port, prefix, expected);
        return 0;
    }
#ifndef _WIN32
    this_program = arguments[0];
#endif
    if (elisa_distributed_abi_version() != 1) return 1;
    trained(prefix, expected);
    expected_kept(kept, "wb", expected);
    int failed = failed_members(MEMBERS, port, "", -1);
    file_removed(kept);
    return failed != 0;
}
