/* A group of processes that use the transport through its generated header alone. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

/* Samples 3, 2 and 1 of a batch of 6, whose gradients and losses are 1, 2 and 3. Rank 0 alone keeps the running sums. */
static void block(uint32_t rank, const int32_t *sockets, const int32_t *ring) {
    static float gradient[8192];
    static double sums[8192 + 5], lent[8192 + 5];
    uint8_t message[256] = {0};
    const size_t share = MEMBERS - rank, widths[] = {0, 5, 8192};
    for (size_t width = 0; width < sizeof widths / sizeof *widths; width++) {
        const size_t count = widths[width];
        float calibration[6] = {1, 2, 3, 0, 1, 0.25f};
        double loss = 1.0 + rank;
        size_t whole = count + 5, room = elisa_group_sum_room(0, rank, MEMBERS, whole, sizeof *sums);
        uint32_t by_ring = elisa_group_sum_route(0, whole * sizeof *sums) == 2;
        for (size_t index = 0; index < count; index++) gradient[index] = 1.0f + (float)rank;
        REQUIRE(elisa_group_exchange_block(rank, sockets, MEMBERS, ring, 2, 20, by_ring, share, 6, gradient, count, calibration, 6,
                                           &loss, 1, sums, whole, lent, room, message, sizeof message));
        REQUIRE(loss == 10.0 / 6.0);
        for (size_t index = 0; index < count; index++) REQUIRE(gradient[index] == (float)(10.0 / 6.0));
        for (size_t index = 0; index < 4; index++) REQUIRE(calibration[index] == (rank == 0 ? (float[]){3, 6, 9, 0}[index] : 0.0f));
        REQUIRE(calibration[4] == (float)(1.0 / 3.0) && calibration[5] == 0.25f);
    }
    /* A replayed block has just its loss, and a refused one stays as it is. */
    double loss = 1.0 + rank;
    float one[1] = {2}, three[1] = {3};
    REQUIRE(elisa_group_exchange_block(rank, sockets, MEMBERS, ring, 2, 20, 0, share, 6, NULL, 0, NULL, 0, &loss, 1, sums, 1, lent,
                                       elisa_group_sum_room(1, rank, MEMBERS, 1, sizeof *sums), message, sizeof message) && loss == 10.0 / 6.0);
    REQUIRE(!elisa_group_exchange_block(rank, sockets, MEMBERS, ring, 2, 20, 0, share, 6, one, 1, three, 1, &loss, 1, sums, 2, lent,
                                        2, message, sizeof message));
    REQUIRE(strstr((char *)message, "invalid training block") != NULL && one[0] == 2 && three[0] == 3);
    REQUIRE(!elisa_group_exchange_block(rank, sockets, MEMBERS, ring, 2, 20, 0, 7, 6, one, 1, NULL, 0, &loss, 1, sums, 2, lent, 2,
                                        message, sizeof message));
}

/* A group that the library keeps does all of it with a number. Rank r gives r bytes. */
static void numbered(uint32_t rank, uint16_t port, const char *prefix) {
    static double many[8192];
    const char *address = "127.0.0.1", *own = "xyz";
    uint8_t message[256] = {0}, word[4] = {0};
    uint64_t group = 0, places[4], lengths[MEMBERS], found[2];
    double mean = 0;
    REQUIRE(!elisa_joined_group_barrier(0, message, sizeof message) && strstr((char *)message, "not connected") != NULL);
    REQUIRE(!elisa_joined_group_open(3, 3, (const uint8_t *)address, strlen(address), port, NULL, 0, NULL, 0, 0, 20, NULL, &group, 1,
                                     message, sizeof message) && group == 0);
    REQUIRE(elisa_joined_group_open(rank, MEMBERS, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix, strlen(prefix),
                                    NULL, 0, 0, 20, NULL, &group, 1, message, sizeof message));
    REQUIRE(elisa_joined_group_lend(group, places, 4) && places[1] == MEMBERS && places[3] == 2);
    /* Functions that take the connections are part of the same conversation. */
    REQUIRE(elisa_group_barrier(rank, (const int32_t *)(uintptr_t)places[0], MEMBERS, 20, message, sizeof message));
    REQUIRE(elisa_joined_group_barrier(group, message, sizeof message));
    if (rank == 1) memcpy(word, "word", 4);
    REQUIRE(elisa_joined_group_broadcast(group, 1, word, 4, message, sizeof message) && memcmp(word, "word", 4) == 0);
    REQUIRE(!elisa_joined_group_broadcast(group, MEMBERS, word, 4, message, sizeof message));
    REQUIRE(elisa_joined_group_spread(group, 2, (const uint8_t *)own, rank, found, 2, message, sizeof message));
    REQUIRE(found[1] == 2 && memcmp((const void *)(uintptr_t)found[0], "xy", 2) == 0);
    REQUIRE(elisa_joined_group_gather(group, 1, (const uint8_t *)own, rank, lengths, MEMBERS, found, 2, message, sizeof message));
    REQUIRE(lengths[0] == 0 && lengths[1] == 1 && lengths[2] == 2 && found[1] == 3 && memcmp((const void *)(uintptr_t)found[0], "xxy", 3) == 0);
    REQUIRE(elisa_joined_group_gather(group, 0, (const uint8_t *)own, rank, lengths, MEMBERS, found, 2, message, sizeof message));
    REQUIRE(found[1] == (rank == 0 ? 3 : 0));
    for (uint32_t route = 0; route < 3; route++) {
        for (size_t index = 0; index < 8192; index++) many[index] = (double)index * (rank + 1);
        REQUIRE(elisa_joined_group_sum_f64(group, route, many, 8192, message, sizeof message));
        for (size_t index = 0; index < 8192; index++) REQUIRE(many[index] == 6.0 * (double)index);
    }
    float few[2] = {1.0f, (float)rank};
    REQUIRE(elisa_joined_group_sum_f32(group, 0, few, 2, message, sizeof message) && few[0] == 3 && few[1] == 3);
    REQUIRE(!elisa_joined_group_sum_f32(group, 3, few, 2, message, sizeof message));
    REQUIRE(elisa_joined_group_mean(group, rank, 1, 1, &mean, message, sizeof message) && mean == 1);
    REQUIRE(!elisa_joined_group_mean(group, rank, 1, rank != 2, &mean, message, sizeof message));
    elisa_joined_group_close(group);
    elisa_joined_group_close(0);
}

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
    /* The library picks the route by the bytes, and says how many values each process lends. */
    REQUIRE(elisa_group_sum_route(0, 65535) == 1 && elisa_group_sum_route(0, 65536) == 2 && elisa_group_sum_route(3, 1) == 0);
    for (uint32_t route = 0; route < 3; route++) {
        static double many[8192], lent[8192];
        for (size_t count = 5; count <= 8192; count += 8187) {
            size_t room = elisa_group_sum_room(route, rank, MEMBERS, count, sizeof *many);
            int by_ring = route == 2 || (route == 0 && count == 8192);
            REQUIRE(room == (by_ring ? (count + 2) / 3 : rank == 0 ? count : 0));
            for (size_t index = 0; index < count; index++) many[index] = (double)index * (rank + 1);
            REQUIRE(elisa_group_sum_f64(rank, sockets, MEMBERS, ring, 2, 20, route, many, count, lent, room, message, sizeof message));
            for (size_t index = 0; index < count; index++) REQUIRE(many[index] == 6.0 * (double)index);
        }
    }
    REQUIRE(elisa_group_sum_room(1, 3, 3, 5, 8) == 0);
    /* 1, 2 and 3 by the weights 3, 2 and 1. A process without a value has all refused, and the group goes on. */
    double mean = 0;
    REQUIRE(elisa_group_mean(rank, sockets, MEMBERS, rank + 1.0, 3.0 - rank, 1, &mean, message, sizeof message) && mean == 10.0 / 6.0);
    REQUIRE(!elisa_group_mean(rank, sockets, MEMBERS, 1.0, 1.0, rank != 1, &mean, message, sizeof message));
    REQUIRE(strstr((char *)message, rank == 1 ? "this process found no value" : "another process found no value") != NULL);
    REQUIRE(!elisa_group_mean(rank, sockets, MEMBERS, 1.0, 0.0, 1, &mean, message, sizeof message));
    REQUIRE(!elisa_group_sum_f64(rank, sockets, MEMBERS, ring, 2, 20, 3, values, 2, arrivals, 2, message, sizeof message) &&
            strstr((char *)message, "route") != NULL);
    block(rank, sockets, ring);
    REQUIRE(elisa_group_tree(rank, sockets, MEMBERS, ring, 2, 20, 2, local, 2, incoming, 2, message, sizeof message));
    REQUIRE(rank != 0 || (incoming[0] == 2.0 && incoming[1] == 7.0));
    /* A refused call says why and leaves the group usable. */
    REQUIRE(!elisa_group_broadcast(rank, sockets, MEMBERS, 9, word, 4, message, sizeof message) && message[0] != 0);
    REQUIRE(elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
    REQUIRE(!elisa_group_barrier(rank, sockets, MEMBERS, 20, message, sizeof message));
    numbered(rank, port, prefix);
}

static int text(const char *left, const uint8_t *right) { return strcmp(left, (const char *)right) == 0; }

/* A place from variables that a caller lists, or from the environment, and the shares of a whole. */
static void places(void) {
    uint8_t message[512] = {0}, address[64];
    ElisaGroupPlace place;
    const char listed[] = "OTHER=1\0RANK=3\0WORLD_SIZE=8\0LOCAL_RANK=1\0MASTER_ADDR=node-1\0MASTER_PORT=4000\0ELISA_GROUP_EVERYWHERE=1";
    REQUIRE(elisa_group_place((const uint8_t *)listed, sizeof listed, &place, address, sizeof address, message, sizeof message));
    REQUIRE(place.rank == 3 && place.size == 8 && place.local_rank == 1 && place.port == 4000 && place.everywhere == 1);
    REQUIRE(text("node-1", address));
    /* An environment without variables is a group of one. */
    REQUIRE(elisa_group_place((const uint8_t *)"", 1, &place, address, sizeof address, message, sizeof message));
    REQUIRE(place.rank == 0 && place.size == 1 && place.port == 29500 && place.everywhere == 0 && text("127.0.0.1", address));
    static const char *wrong[][2] = {{"RANK=0", "WORLD_SIZE is missing"},
                                     {"WORLD_SIZE=2", "RANK is missing"},
                                     {"RANK=1\nWORLD_SIZE=2", "MASTER_ADDR is missing"},
                                     {"RANK=one\nWORLD_SIZE=2\nMASTER_ADDR=a", "RANK must be a whole number"},
                                     {"RANK=0\nWORLD_SIZE=1\nMASTER_PORT=65536", "MASTER_PORT must be a whole number from 1"},
                                     {"RANK=2\nWORLD_SIZE=2\nMASTER_ADDR=a", "found RANK=2 and WORLD_SIZE=2"}};
    for (size_t index = 0; index < sizeof wrong / sizeof *wrong; index++) {
        char entries[96];
        size_t length = strlen(wrong[index][0]) + 1;
        for (size_t at = 0; at < length; at++) entries[at] = wrong[index][0][at] == '\n' ? 0 : wrong[index][0][at];
        REQUIRE(!elisa_group_place((const uint8_t *)entries, length, &place, address, sizeof address, message, sizeof message));
        REQUIRE(strstr((char *)message, wrong[index][1]) != NULL);
    }
    REQUIRE(!elisa_group_place((const uint8_t *)listed, sizeof listed, &place, address, 6, message, sizeof message));
#ifndef _WIN32
    setenv("RANK", "1", 1), setenv("WORLD_SIZE", "2", 1), setenv("MASTER_ADDR", "node-2", 1);
    REQUIRE(elisa_group_place(NULL, 0, &place, address, sizeof address, message, sizeof message));
    REQUIRE(place.rank == 1 && place.size == 2 && text("node-2", address));
    unsetenv("RANK"), unsetenv("WORLD_SIZE"), unsetenv("MASTER_ADDR");
#endif

    for (uint64_t whole = 0; whole < 40; whole++)
        for (uint32_t size = 1; size < 9; size++) {
            uint64_t next = 0;
            for (uint32_t rank = 0; rank < size; rank++) {
                ElisaGroupShare share;
                REQUIRE(elisa_group_share(whole, size, rank, &share));
                REQUIRE(share.first == next && (share.count == whole / size || share.count == whole / size + 1));
                for (; next < share.first + share.count; next++) REQUIRE(elisa_group_owner(whole, size, next) == rank);
            }
            REQUIRE(next == whole && elisa_group_owner(whole, size, whole) == size);
        }
    REQUIRE(!elisa_group_share(4, 2, 2, &(ElisaGroupShare){0}) && !elisa_group_share(4, 0, 0, &(ElisaGroupShare){0}));
    /* The largest whole there is, whose shares must not overflow. */
    ElisaGroupShare last;
    REQUIRE(elisa_group_share(UINT64_MAX, UINT32_MAX, UINT32_MAX - 1, &last) && last.first + last.count == UINT64_MAX);
    uint8_t prefix[87];
#ifndef _WIN32
    size_t length = elisa_group_meeting_prefix((const uint8_t *)"127.0.0.1", 9, 29500, prefix, sizeof prefix);
    REQUIRE(length > 13 && prefix[0] == '/' && memcmp(prefix + length - 6, "-29500", 6) == 0);
#endif
    REQUIRE(elisa_group_meeting_prefix((const uint8_t *)"10.0.0.1", 8, 29500, prefix, sizeof prefix) == 0);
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

/* A member of a group over TCP, as one of several machines would join it. */
typedef struct {
    const char *secret;
    uint32_t rank, timeout, given_up;
    uint16_t port;
    int joined;
    uint8_t message[256];
} Joiner;

static void *joining(void *given) {
    Joiner *own = given;
    uint8_t *message = own->message;
    int32_t sockets[MEMBERS], ring[2];
    uint64_t places[MEMBERS];
    const char *address = "127.0.0.1";
    own->joined = elisa_group_join(own->rank, (const uint8_t *)address, strlen(address), own->port, NULL, 0,
                                   (const uint8_t *)own->secret, strlen(own->secret), 0, own->timeout, &own->given_up, sockets,
                                   MEMBERS, ring, 2, places, MEMBERS, message, sizeof own->message);
    if (!own->joined) return NULL;
    double sums[2] = {1 + own->rank, 0.5}, scratch[2 * MEMBERS];
    REQUIRE(elisa_group_ring_sum_f64(own->rank, sockets, MEMBERS, ring, 2, 20, sums, 2, scratch, 2, message, sizeof own->message));
    REQUIRE(sums[0] == 6 && sums[1] == 1.5);
    REQUIRE(elisa_group_barrier(own->rank, sockets, MEMBERS, 20, message, sizeof own->message));
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
    return NULL;
}

/* Three members join with these secrets, of whom the first COUNT come at all. How many joined. */
static int joined_with(uint16_t port, const char *const *secrets, uint32_t count, uint32_t timeout, int give_up, Joiner *members) {
    pthread_t threads[MEMBERS];
    int joined = 0;
    for (uint32_t rank = 0; rank < count; rank++) {
        members[rank] = (Joiner){.secret = secrets[rank], .rank = rank, .timeout = timeout, .port = port};
        if (pthread_create(&threads[rank], NULL, joining, &members[rank]) != 0) return -1;
    }
    if (give_up) {
        pause_for(300);
        for (uint32_t rank = 0; rank < count; rank++) __atomic_store_n(&members[rank].given_up, 1, __ATOMIC_RELEASE);
    }
    for (uint32_t rank = 0; rank < count; rank++) {
        if (pthread_join(threads[rank], NULL) != 0) return -1;
        joined += members[rank].joined;
    }
    return joined;
}

/* Groups over TCP with a secret and without one, with a member that knows another, and one that is given up. */
static int groups_over_tcp(uint16_t port) {
    const char *open[MEMBERS] = {"", "", ""}, *shared[MEMBERS] = {"a secret that all know", "a secret that all know", "a secret that all know"},
               *other[MEMBERS] = {"a secret that all know", "another secret altogether", "a secret that all know"}, *none[MEMBERS] = {"a secret that all know", "", "a secret that all know"};
    Joiner members[MEMBERS];
    if (joined_with(port, open, MEMBERS, 20, 0, members) != MEMBERS || joined_with(port + 1, shared, MEMBERS, 20, 0, members) != MEMBERS) {
        fprintf(stderr, "a group did not meet: %s\n", (char *)members[0].message);
        return 1;
    }
    if (joined_with(port + 2, other, MEMBERS, 3, 0, members) != 0 || strstr((char *)members[1].message, "secret") == NULL) {
        fprintf(stderr, "another secret: %s\n", (char *)members[1].message);
        return 1;
    }
    if (joined_with(port + 3, none, MEMBERS, 3, 0, members) != 0 || strstr((char *)members[1].message, "secret") == NULL) {
        fprintf(stderr, "no secret: %s\n", (char *)members[1].message);
        return 1;
    }
    if (joined_with(port + 4, shared, 1, 60, 1, members) != 0 || strstr((char *)members[0].message, "given up") == NULL) {
        fprintf(stderr, "given up: %s\n", (char *)members[0].message);
        return 1;
    }
    return 0;
}

#ifndef _WIN32
/* Whether a member that no other joins gives up soon where STARTER is named as the process that started it. */
static int given_up_by(uint32_t rank, uint16_t port, int starter) {
    uint8_t message[256] = {0};
    int32_t sockets[MEMBERS], ring[2];
    uint64_t places[MEMBERS];
    char number[16];
    const char *address = "127.0.0.1";
    struct timespec begun, ended;
    snprintf(number, sizeof number, "%d", starter);
    setenv("ELISA_GROUP_PARENT", number, 1);
    clock_gettime(CLOCK_MONOTONIC, &begun);
    int joined = elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, NULL, 0, 20, sockets, MEMBERS, ring, 2,
                                     places, MEMBERS, message, sizeof message);
    clock_gettime(CLOCK_MONOTONIC, &ended);
    elisa_group_close(sockets, MEMBERS);
    elisa_group_close(ring, 2);
    return !joined && ended.tv_sec - begun.tv_sec < 15 && strstr((char *)message, "given up") != NULL;
}

/* Members whose starter has gone before they look, and members whose starter lives but is not the process right above them. */
static int groups_with_starters(uint16_t port) {
    const char *open[MEMBERS] = {"", "", ""};
    Joiner members[MEMBERS];
    pid_t gone = fork();
    if (gone == 0) _exit(0);
    if (gone < 0 || waitpid(gone, NULL, 0) != gone) return 1;
    if (!given_up_by(0, port, gone) || !given_up_by(1, port, gone)) {
        fprintf(stderr, "a member waited for a group whose starter has gone\n");
        return 1;
    }
    char number[16];
    snprintf(number, sizeof number, "%d", number_of_this_process());
    const char *living[] = {number, "", "no number"};
    for (int index = 0; index < 3; index++) {
        setenv("ELISA_GROUP_PARENT", living[index], 1);
        if (joined_with((uint16_t)(port + 1 + index), open, MEMBERS, 20, 0, members) != MEMBERS) {
            fprintf(stderr, "starter '%s': %s\n", living[index], (char *)members[0].message);
            return 1;
        }
    }
    unsetenv("ELISA_GROUP_PARENT");
    return 0;
}
#else
static int groups_with_starters(uint16_t port) { return (void)port, 0; }
#endif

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
    places();
    return failed_members(MEMBERS, port, "", -1) != 0 || groups_of_threads(port) || groups_over_tcp(test_port(100)) ||
           groups_with_starters(test_port(300));
}
