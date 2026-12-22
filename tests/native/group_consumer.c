/* A group of processes that use the transport through its generated header alone. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_group.h"
#include "members.h"

enum { MEMBERS = 3, GROUPS = 4, ROUNDS = 200 };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static void member(uint32_t rank, uint16_t port, const char *prefix) {
    uint8_t message[256] = {0}, word[4] = {0}, own[1] = {(uint8_t)(10 + rank)}, all[MEMBERS] = {0};
    int32_t sockets[MEMBERS], ring[2];
    uint64_t places[MEMBERS], lengths[MEMBERS] = {1, 1, 1};
    double values[2] = {1.0 + rank, 0.5}, arrivals[2], incoming[2] = {0}, local[2] = {rank, 7};
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix,
                                strlen(prefix), 20, sockets, MEMBERS, ring, 2, places, MEMBERS, message, sizeof message));
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    if (rank == 1) memcpy(word, "word", 4);
    REQUIRE(elisa_group_broadcast(rank, sockets, MEMBERS, 1, word, 4, message, sizeof message));
    REQUIRE(memcmp(word, "word", 4) == 0);
    REQUIRE(elisa_group_all_gather(rank, sockets, MEMBERS, 20, own, 1, all, MEMBERS, lengths, MEMBERS, message, sizeof message));
    REQUIRE(all[0] == 10 && all[1] == 11 && all[2] == 12);
    REQUIRE(elisa_group_star_sum_f64(rank, sockets, MEMBERS, values, 2, arrivals, rank == 0 ? 2 : 0, message, sizeof message));
    REQUIRE(values[0] == 6.0 && values[1] == 1.5);
    REQUIRE(elisa_group_tree(rank, sockets, MEMBERS, ring, 2, 20, 2, local, 2, incoming, 2, message, sizeof message));
    REQUIRE(rank != 0 || (incoming[0] == 2.0 && incoming[1] == 7.0));
    /* A refused call says why and leaves the group usable. */
    REQUIRE(!elisa_group_broadcast(rank, sockets, MEMBERS, 9, word, 4, message, sizeof message) && message[0] != 0);
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
    REQUIRE(!elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
}

/* One member of one of several groups whose members are all threads of this process. */
typedef struct {
    uint32_t rank;
    uint16_t port;
    char prefix[1100];
} Seat;

static void *threaded(void *given) {
    const Seat *own = given;
    uint8_t message[256] = {0};
    int32_t sockets[MEMBERS], ring[2];
    uint64_t places[MEMBERS];
    const char *address = "127.0.0.1";
    REQUIRE(elisa_group_connect(own->rank, (const uint8_t *)address, strlen(address), own->port, (const uint8_t *)own->prefix,
                                strlen(own->prefix), 20, sockets, MEMBERS, ring, 2, places, MEMBERS, message, sizeof message));
    for (int round = 0; round < ROUNDS; round++) {
        double sums[2] = {own->port, round * (own->rank + 1.0)}, scratch[2 * MEMBERS];
        REQUIRE(elisa_group_ring_sum_f64(own->rank, sockets, MEMBERS, ring, 2, 20, sums, 2, scratch, 2, message, sizeof message));
        REQUIRE(sums[0] == 3.0 * own->port && sums[1] == 6.0 * round);
        REQUIRE(elisa_group_barrier(own->rank, sockets, MEMBERS, 20, message, sizeof message));
    }
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
    return NULL;
}

static int groups_of_threads(uint16_t port) {
    static Seat members[GROUPS * MEMBERS];
    pthread_t threads[GROUPS * MEMBERS];
    for (uint32_t index = 0; index < GROUPS * MEMBERS; index++) {
        members[index] = (Seat){.rank = index % MEMBERS, .port = (uint16_t)(port + 1 + index / MEMBERS)};
        shared_prefix(members[index].prefix, sizeof members[index].prefix, "t", members[index].port);
        if (pthread_create(&threads[index], NULL, threaded, &members[index]) != 0) return 1;
    }
    for (uint32_t index = 0; index < GROUPS * MEMBERS; index++)
        if (pthread_join(threads[index], NULL) != 0) return 1;
    return 0;
}

int main(int count, char **arguments) {
    uint16_t port = test_port(0);
    if (count == 3) {
        char prefix[1100];
        port = (uint16_t)atoi(arguments[2]);
        shared_prefix(prefix, sizeof prefix, "c", port);
        member((uint32_t)atoi(arguments[1]), port, prefix);
        return 0;
    }
#ifndef _WIN32
    this_program = arguments[0];
#endif
    if (elisa_distributed_abi_version() != 1 || elisa_group_protocol_version() == 0) return 1;
    return failed_members(MEMBERS, port, "", -1) != 0 || groups_of_threads(port);
}
