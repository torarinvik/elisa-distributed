/* What the programs that stand for one machine of a group share. Each reads its place from the variables that
   `ProcessGroup.from_environment` reads, joins the group over TCP, and prints what it found on lines that
   `run.sh` compares between machines. */
#ifndef MACHINE_H
#define MACHINE_H

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { MOST_MACHINES = 64, MESSAGE_BYTES = 512, REFUSED = 3 };

typedef struct {
    uint32_t rank, size, timeout;
    int32_t sockets[MOST_MACHINES], ring[2];
    uint64_t places[MOST_MACHINES];
    uint8_t message[MESSAGE_BYTES];
} Machine;

#define REQUIRE(condition)                                                                          \
    do {                                                                                            \
        if (!(condition)) {                                                                         \
            printf("rank %u: line %d of %s: %s: %s\n", machine.rank, __LINE__, __FILE__, #condition, \
                   (char *)machine.message);                                                        \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

static Machine machine;

static uint32_t number_from(const char *name, uint32_t otherwise) {
    const char *text = getenv(name);
    return text == NULL ? otherwise : (uint32_t)strtoul(text, NULL, 10);
}

static const char *text_from(const char *name) {
    const char *text = getenv(name);
    return text == NULL ? "" : text;
}

static double seconds_now(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

/* A short name for some bytes, the same on every system: FNV-1a in 64 bits. */
static uint64_t named(uint64_t name, const void *bytes, size_t count) {
    for (size_t index = 0; index < count; index++) name = (name ^ ((const uint8_t *)bytes)[index]) * 1099511628211u;
    return name;
}

static const uint64_t NAMELESS = 14695981039346656037u;

/* Whether the machines may round differently, since their systems differ. What they find is then compared, not equated. */
#define MIXED (number_from("MIXED_SYSTEMS", 0) == 1)

/* The largest distance between two arrays' numbers, relative to the largest number of the second. */
#define FURTHEST(found, expected, count) __extension__({                                            \
        double largest = 0, distance = 0;                                                           \
        for (size_t place = 0; place < (count); place++) {                                          \
            if (fabs((double)(expected)[place]) > largest) largest = fabs((double)(expected)[place]); \
            double apart = fabs((double)(found)[place] - (double)(expected)[place]);                \
            if (!(apart <= distance)) distance = apart;                                             \
        }                                                                                           \
        distance == 0 ? 0 : distance / largest;                                                     \
    })

static uint32_t given_up;

static void *giving_up(void *unused) {
    sleep(number_from("GIVE_UP_AFTER", 0));
    __atomic_store_n(&given_up, 1, __ATOMIC_RELEASE);
    return unused;
}

/* Join the group that the environment describes, or say why not and leave with the status REFUSED. */
static void joined(void) {
    pthread_t thread;
    const char *address = text_from("MASTER_ADDR"), *secret = text_from("ELISA_GROUP_SECRET");
    machine.rank = number_from("RANK", 0);
    machine.size = number_from("WORLD_SIZE", 1);
    machine.timeout = number_from("GROUP_TIMEOUT", 20);
    if (machine.size > MOST_MACHINES) exit(2);
    /* No test may hang: a machine that outlasts this ends with the status of SIGALRM. */
    alarm(number_from("MACHINE_LIMIT", 120));
    if (number_from("GIVE_UP_AFTER", 0) > 0 && pthread_create(&thread, NULL, giving_up, NULL) != 0) exit(2);
    double started = seconds_now();
    if (elisa_group_join(machine.rank, (const uint8_t *)address, strlen(address), (uint16_t)number_from("MASTER_PORT", 29500),
                         NULL, 0, (const uint8_t *)secret, strlen(secret), number_from("ELISA_GROUP_EVERYWHERE", 0),
                         machine.timeout, &given_up, machine.sockets, machine.size, machine.ring, 2, machine.places, machine.size,
                         machine.message, sizeof machine.message))
        return;
    printf("rank %u: refused after %.1f s: %s\n", machine.rank, seconds_now() - started, (char *)machine.message);
    exit(REFUSED);
}

static void left(void) {
    elisa_group_close(machine.sockets, machine.size);
    elisa_group_close(machine.ring, 2);
}

#endif
