/* One machine of a group that uses the transport alone.

   group results              every collective, checked against the sums this program works out by itself
   group times                how long each step takes, and what it costs
   group sums BYTES [CUT]     ring sums until one fails. After CUT seconds this machine cuts its own connection to
                              its right-hand neighbour in the middle of a sum
   group stranger HOST [TEXT] connect to the group's port without belonging there, say TEXT and stay for a while */
#include <math.h>
#include <netdb.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "elisa_group.h"
#include "machine.h"

static double processor_seconds(void) {
    struct rusage used;
    getrusage(RUSAGE_SELF, &used);
    return (double)(used.ru_utime.tv_sec + used.ru_stime.tv_sec) +
           (double)(used.ru_utime.tv_usec + used.ru_stime.tv_usec) * 1e-6;
}

/* Numbers whose sum depends on the order they are added in. */
static double value_of(uint32_t rank, size_t index) {
    uint64_t mixed = (index * 2654435761u + rank * 40503u + 12345u) * 6364136223846793005u;
    return ldexp((double)(int64_t)(mixed >> 20) / 1048576.0, (int)(mixed % 41) - 20);
}

/* The sum a star makes of the numbers at INDEX, and the one a ring makes that starts from rank FIRST. */
#define SUMMED(Kind)                                                                  \
    static Kind summed_##Kind(size_t index, uint32_t first) {                         \
        Kind sum = (Kind)value_of(first, index);                                      \
        for (uint32_t step = 1; step < machine.size; step++)                          \
            sum = sum + (Kind)value_of((first + step) % machine.size, index);         \
        return sum;                                                                   \
    }
SUMMED(float)
SUMMED(double)

/* The chunk of COUNT numbers that INDEX lies in, which is the rank its sum starts from. */
static uint32_t chunk_of(size_t count, size_t index) {
    size_t size = machine.size, share = count / size, longer = count % size;
    return (uint32_t)(index < longer * (share + 1) ? index / (share + 1) : longer + (index - longer * (share + 1)) / share);
}

#define SUMS(Kind, suffix)                                                                                             \
    static uint64_t sums_##Kind(size_t count, uint64_t name) {                                                         \
        Kind *values = calloc(count, sizeof *values), *room = calloc(count, sizeof *room);                             \
        REQUIRE(values != NULL && room != NULL);                                                                       \
        for (size_t index = 0; index < count; index++) values[index] = (Kind)value_of(machine.rank, index);            \
        REQUIRE(elisa_group_star_sum_##suffix(machine.rank, machine.sockets, machine.size, values, count, room,        \
                                              machine.rank == 0 ? count : 0, machine.message, MESSAGE_BYTES));         \
        for (size_t index = 0; index < count; index++) REQUIRE(values[index] == summed_##Kind(index, 0));              \
        name = named(name, values, count * sizeof *values);                                                            \
        for (size_t index = 0; index < count; index++) values[index] = (Kind)value_of(machine.rank, index);            \
        REQUIRE(elisa_group_ring_sum_##suffix(machine.rank, machine.sockets, machine.size, machine.ring, 2,            \
                                              machine.timeout, values, count, room, count, machine.message,            \
                                              MESSAGE_BYTES));                                                         \
        for (size_t index = 0; index < count; index++) REQUIRE(values[index] == summed_##Kind(index, chunk_of(count, index))); \
        name = named(name, values, count * sizeof *values);                                                            \
        free(values);                                                                                                  \
        free(room);                                                                                                    \
        return name;                                                                                                   \
    }
SUMS(float, f32)
SUMS(double, f64)

static void barrier(void) {
    REQUIRE(elisa_group_barrier(machine.rank, machine.sockets, machine.size, machine.timeout, machine.message, MESSAGE_BYTES));
}

/* Every rank sends its bytes, of another length than the others', to rank 0 and then to all. */
static uint64_t gathered(uint64_t name) {
    uint64_t lengths[MOST_MACHINES];
    size_t total = 0, before = 0;
    for (uint32_t rank = 0; rank < machine.size; rank++) {
        lengths[rank] = rank * 70001 % 200003;
        if (rank < machine.rank) before += lengths[rank];
        total += lengths[rank];
    }
    size_t own = lengths[machine.rank];
    uint8_t *expected = malloc(total + 1), *local = malloc(own + 1), *all = calloc(total + 1, 1);
    REQUIRE(expected != NULL && local != NULL && all != NULL);
    for (size_t index = 0; index < total; index++) expected[index] = (uint8_t)(index * 31 % 251);
    memcpy(local, expected + before, own);
    REQUIRE(elisa_group_gather(machine.rank, machine.sockets, machine.size, machine.timeout, local, own, all,
                               machine.rank == 0 ? total : 0, lengths, machine.size, machine.message, MESSAGE_BYTES));
    REQUIRE(machine.rank != 0 || memcmp(all, expected, total) == 0);
    memset(all, 0, total);
    REQUIRE(elisa_group_all_gather(machine.rank, machine.sockets, machine.size, machine.timeout, local, own, all, total, lengths,
                                   machine.size, machine.message, MESSAGE_BYTES));
    REQUIRE(memcmp(all, expected, total) == 0);
    name = named(name, all, total);
    for (uint32_t root = 0; root < machine.size; root++) {
        memset(all, machine.rank == root ? 7 + (int)root : 0, total);
        REQUIRE(elisa_group_broadcast(machine.rank, machine.sockets, machine.size, root, all, total, machine.message, MESSAGE_BYTES));
        for (size_t index = 0; index < total; index++) REQUIRE(all[index] == 7 + root);
    }
    free(expected);
    free(local);
    free(all);
    return name;
}

/* States that move between neighbours and along every level of the tree. */
static void passed_down(void) {
    enum { COUNT = 5000 };
    static double local[COUNT], incoming[COUNT];
    uint32_t rank = machine.rank, size = machine.size;
    for (int index = 0; index < COUNT; index++) local[index] = value_of(rank, (size_t)index);
    int receives = rank % 2 == 0 && rank + 1 < size;
    REQUIRE(elisa_group_pair(rank, machine.sockets, size, machine.ring, 2, machine.timeout, local, COUNT, incoming,
                             receives ? COUNT : 0, machine.message, MESSAGE_BYTES));
    for (int index = 0; receives && index < COUNT; index++) REQUIRE(incoming[index] == value_of(rank + 1, (size_t)index));
    for (uint32_t stride = 1; stride < size; stride *= 2) {
        REQUIRE(elisa_group_tree(rank, machine.sockets, size, machine.ring, 2, machine.timeout, stride, local, COUNT, incoming,
                                 COUNT, machine.message, MESSAGE_BYTES));
        for (int index = 0; rank % (2 * stride) == 0 && rank + stride < size && index < COUNT; index++)
            REQUIRE(incoming[index] == value_of(rank + stride, (size_t)index));
    }
}

static void results(void) {
    const size_t counts[] = {1, 7, 1000, 8192, 100003};
    uint64_t name = NAMELESS;
    joined();
    barrier();
    for (size_t index = 0; index < sizeof counts / sizeof *counts; index++) {
        name = sums_float(counts[index], name);
        name = sums_double(counts[index], name);
    }
    name = gathered(name);
    passed_down();
    barrier();
    left();
    printf("rank %u: results %016llx\n", machine.rank, (unsigned long long)name);
}

static int ascending(const void *one, const void *other) {
    double difference = *(const double *)one - *(const double *)other;
    return (difference > 0) - (difference < 0);
}

/* The middle one of ROUNDS steps in milliseconds. ROUTE is 0 for a barrier, 1 for the star and 2 for the ring. */
static void timed(int route, size_t bytes, int rounds) {
    static double spent[1000];
    size_t count = bytes / sizeof(float);
    float *values = calloc(count + 1, sizeof *values), *room = calloc(count + 1, sizeof *room);
    REQUIRE(values != NULL && room != NULL && rounds <= 1000);
    for (int round = -1; round < rounds; round++) {
        barrier();
        double started = seconds_now(), used = processor_seconds();
        int done = route == 0   ? elisa_group_barrier(machine.rank, machine.sockets, machine.size, machine.timeout,
                                                      machine.message, MESSAGE_BYTES)
                   : route == 1 ? elisa_group_star_sum_f32(machine.rank, machine.sockets, machine.size, values, count, room,
                                                           machine.rank == 0 ? count : 0, machine.message, MESSAGE_BYTES)
                                : elisa_group_ring_sum_f32(machine.rank, machine.sockets, machine.size, machine.ring, 2,
                                                           machine.timeout, values, count, room, count, machine.message,
                                                           MESSAGE_BYTES);
        REQUIRE(done);
        /* The first round warms the connections up. */
        if (round >= 0) spent[round] = 1000 * (seconds_now() - started);
        if (round == rounds - 1) {
            qsort(spent, (size_t)rounds, sizeof *spent, ascending);
            printf("rank %u: time %s %zu %.3f ms, last step %.3f ms of processor\n", machine.rank,
                   route == 0 ? "barrier" : route == 1 ? "star" : "ring", bytes, spent[rounds / 2],
                   1000 * (processor_seconds() - used));
        }
    }
    free(values);
    free(room);
}

static void times(size_t most, int rounds) {
    joined();
    timed(0, 0, rounds);
    for (size_t bytes = 1024; bytes <= most; bytes *= 16) {
        timed(1, bytes, rounds);
        timed(2, bytes, rounds);
    }
    struct rusage used;
    getrusage(RUSAGE_SELF, &used);
    printf("rank %u: memory %ld\n", machine.rank, used.ru_maxrss);
    left();
}

static double cut_after;

static void *cutting(void *unused) {
    usleep((useconds_t)(1e6 * cut_after));
    shutdown(machine.ring[1], SHUT_RDWR);
    return unused;
}

static int sums(size_t bytes) {
    size_t count = bytes / sizeof(double);
    double *values = calloc(count, sizeof *values), *room = calloc(count, sizeof *room);
    unsigned long long done = 0;
    pthread_t thread;
    joined();
    REQUIRE(values != NULL && room != NULL);
    printf("rank %u: ready\n", machine.rank);
    fflush(stdout);
    if (cut_after > 0) REQUIRE(pthread_create(&thread, NULL, cutting, NULL) == 0);
    for (;; done++) {
        for (size_t index = 0; index < count; index++) values[index] = (double)((index + done) % 1000) * (machine.rank + 1);
        double started = seconds_now();
        if (!elisa_group_ring_sum_f64(machine.rank, machine.sockets, machine.size, machine.ring, 2, machine.timeout, values,
                                      count, room, count, machine.message, MESSAGE_BYTES)) {
            printf("rank %u: ended %.1f s into sum %llu: %s\n", machine.rank, seconds_now() - started, done,
                   (char *)machine.message);
            return REFUSED;
        }
        double ranks = machine.size * (machine.size + 1) / 2.0;
        for (size_t index = 0; index < count; index++) REQUIRE(values[index] == (double)((index + done) % 1000) * ranks);
    }
}

static int stranger(const char *host, const char *text) {
    struct addrinfo wanted = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM}, *found;
    int connection = socket(AF_INET, SOCK_STREAM, 0);
    if (getaddrinfo(host, text_from("MASTER_PORT")[0] ? text_from("MASTER_PORT") : "29500", &wanted, &found) != 0 ||
        connect(connection, found->ai_addr, found->ai_addrlen) != 0 || write(connection, text, strlen(text)) < 0)
        return 1;
    sleep(3);
    return 0;
}

int main(int count, char **arguments) {
    const char *mode = count > 1 ? arguments[1] : "";
    if (strcmp(mode, "results") == 0) return results(), 0;
    if (strcmp(mode, "times") == 0) return times(count > 2 ? strtoul(arguments[2], NULL, 10) : 4194304, count > 3 ? atoi(arguments[3]) : 9), 0;
    if (strcmp(mode, "stranger") == 0 && count > 2) return stranger(arguments[2], count > 3 ? arguments[3] : "");
    if (strcmp(mode, "sums") != 0 || count < 3) return 2;
    if (count > 3) cut_after = atof(arguments[3]);
    return sums(strtoul(arguments[2], NULL, 10));
}
