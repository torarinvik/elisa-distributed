/* A group of processes that use the transport through its generated header alone. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "elisa_group.h"

enum { SIZE = 3, GROUPS = 4, ROUNDS = 200 };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static void member(uint32_t rank, uint16_t port, const char *prefix) {
    uint8_t message[256] = {0}, word[4] = {0}, own[1] = {(uint8_t)(10 + rank)}, all[SIZE] = {0};
    int32_t sockets[SIZE], ring[2];
    uint64_t places[SIZE], lengths[SIZE] = {1, 1, 1};
    double values[2] = {1.0 + rank, 0.5}, arrivals[2], incoming[2] = {0}, local[2] = {rank, 7};
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix,
                                strlen(prefix), 20, sockets, SIZE, ring, 2, places, SIZE, message, sizeof message));
    REQUIRE(elisa_group_barrier(rank, sockets, SIZE, 20, message, sizeof message));
    if (rank == 1) memcpy(word, "word", 4);
    REQUIRE(elisa_group_broadcast(rank, sockets, SIZE, 1, word, 4, message, sizeof message));
    REQUIRE(memcmp(word, "word", 4) == 0);
    REQUIRE(elisa_group_all_gather(rank, sockets, SIZE, 20, own, 1, all, SIZE, lengths, SIZE, message, sizeof message));
    REQUIRE(all[0] == 10 && all[1] == 11 && all[2] == 12);
    REQUIRE(elisa_group_star_sum_f64(rank, sockets, SIZE, values, 2, arrivals, rank == 0 ? 2 : 0, message, sizeof message));
    REQUIRE(values[0] == 6.0 && values[1] == 1.5);
    REQUIRE(elisa_group_tree(rank, sockets, SIZE, ring, 2, 20, 2, local, 2, incoming, 2, message, sizeof message));
    REQUIRE(rank != 0 || (incoming[0] == 2.0 && incoming[1] == 7.0));
    /* A refused call says why and leaves the group usable. */
    REQUIRE(!elisa_group_broadcast(rank, sockets, SIZE, 9, word, 4, message, sizeof message) && message[0] != 0);
    REQUIRE(elisa_group_barrier(rank, sockets, SIZE, 20, message, sizeof message));
    elisa_group_close(sockets, SIZE);
    elisa_group_close(ring, 2);
    REQUIRE(!elisa_group_barrier(rank, sockets, SIZE, 20, message, sizeof message));
}

/* One member of one of several groups whose members are all threads of this process. */
typedef struct {
    uint32_t rank;
    uint16_t port;
    char prefix[64];
} Member;

static void *threaded(void *given) {
    const Member *own = given;
    uint8_t message[256] = {0};
    int32_t sockets[SIZE], ring[2];
    uint64_t places[SIZE];
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(own->rank, (const uint8_t *)address, strlen(address), own->port, (const uint8_t *)own->prefix,
                                strlen(own->prefix), 20, sockets, SIZE, ring, 2, places, SIZE, message, sizeof message));
    for (int round = 0; round < ROUNDS; round++) {
        double sums[2] = {own->port, round * (own->rank + 1.0)}, scratch[2 * SIZE];
        REQUIRE(elisa_group_ring_sum_f64(own->rank, sockets, SIZE, ring, 2, 20, sums, 2, scratch, 2, message, sizeof message));
        REQUIRE(sums[0] == 3.0 * own->port && sums[1] == 6.0 * round);
        REQUIRE(elisa_group_barrier(own->rank, sockets, SIZE, 20, message, sizeof message));
    }
    elisa_group_close(sockets, SIZE);
    elisa_group_close(ring, 2);
    return NULL;
}

static int groups_of_threads(uint16_t port) {
    static Member members[GROUPS * SIZE];
    pthread_t threads[GROUPS * SIZE];
    for (uint32_t index = 0; index < GROUPS * SIZE; index++) {
        members[index] = (Member){.rank = index % SIZE, .port = (uint16_t)(port + 1 + index / SIZE)};
        snprintf(members[index].prefix, sizeof members[index].prefix, "/tmp/elisa-t-%d-%u", (int)getpid(), index / SIZE);
        if (pthread_create(&threads[index], NULL, threaded, &members[index]) != 0) return 1;
    }
    for (uint32_t index = 0; index < GROUPS * SIZE; index++)
        if (pthread_join(threads[index], NULL) != 0) return 1;
    return 0;
}

int main(void) {
    uint16_t port = (uint16_t)(20000 + getpid() % 12000);
    char prefix[64];
    int failed = elisa_distributed_abi_version() != 1 || elisa_group_protocol_version() == 0;
    snprintf(prefix, sizeof prefix, "/tmp/elisa-c-%d", (int)getpid());
    for (uint32_t rank = 0; rank < SIZE; rank++) {
        pid_t child = fork();
        if (child < 0) return 1;
        if (child == 0) {
            member(rank, port, prefix);
            _exit(0);
        }
    }
    for (int rank = 0; rank < SIZE; rank++) {
        int status = 0;
        if (wait(&status) < 0 || status != 0) failed = 1;
    }
    return failed || groups_of_threads(port);
}
