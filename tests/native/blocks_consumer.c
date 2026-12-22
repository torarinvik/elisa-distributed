/* Processes that train one network over blocks on this machine's GPU, as C programs would: Elisa Learn's library makes
   the network, and its Metal library, in the folder given as the argument, holds it. */
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "elisa_blocks.h"
#include "elisa_learn_networks.h"

enum { MOST = 2, BATCH = 6, INPUTS = 3, HIDDEN = 8, OUTPUTS = 2, STEPS = 40, LENGTH = 5, BLOCKS = STEPS / LENGTH,
       LAYERS = 2, COUNTS = 12, WORDS = 32 * LAYERS, LONG = 4000 };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static float inputs[LONG * BATCH * INPUTS], targets[LONG * BATCH * OUTPUTS];
static uint8_t message[512];
static const char *folder;

/* One process's part of a network, on its device. */
typedef struct {
    ElisaBlockDevice device;
    ElisaBlockPlan plan;
    ElisaBlockSeat seat;
    ElisaBlockProgress progress;
    uint32_t layers[WORDS];
} Part;

static char *text_of(const char *name) {
    char path[4096];
    snprintf(path, sizeof path, "%s/_metal_sources/%s", folder, name);
    FILE *file = fopen(path, "rb");
    REQUIRE(file != NULL && fseek(file, 0, SEEK_END) == 0);
    long size = ftell(file);
    char *text = calloc((size_t)size + 1, 1);
    REQUIRE(text != NULL && fseek(file, 0, SEEK_SET) == 0 && fread(text, 1, (size_t)size, file) == (size_t)size);
    fclose(file);
    return text;
}

static void *metal(void) {
    static void *library;
    char path[4096];
    snprintf(path, sizeof path, "%s/_metal.dylib", folder);
    if (library == NULL) library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    return library;
}

static uintptr_t entry(const char *name) {
    uintptr_t address = (uintptr_t)dlsym(metal(), name);
    REQUIRE(address != 0);
    return address;
}

static uintptr_t kernels(void) {
    static uintptr_t compiled;
    if (compiled != 0) return compiled;
    char *training = text_of("training_kernels.metal"), *blocks = text_of("block_kernels.metal");
    compiled = ((uintptr_t(*)(const char *, uint8_t *, size_t))entry("elisa_gpu_compile"))(training, message, sizeof message);
    REQUIRE(compiled != 0);
    REQUIRE(((int32_t(*)(uintptr_t, const char *, uint8_t *, size_t))entry("elisa_gpu_compile_blocks"))(
        compiled, blocks, message, sizeof message));
    free(training);
    free(blocks);
    return compiled;
}

static void described(uint64_t *counts, float **cells, size_t *size) {
    uint64_t widths[] = {INPUTS, HIDDEN, OUTPUTS}, activations[] = {1, 0}, extras[] = {0, 0};
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, 1) == 0);
    *size = elisa_learn_network_cells(counts, COUNTS);
    *cells = calloc(*size, sizeof **cells);
    REQUIRE(*cells != NULL && elisa_learn_network_begin(counts, COUNTS, *cells, *size, 7) == 0);
}

/* The samples of RANK, out of a network that every process builds alike. */
static Part placed(uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    uint32_t samples = BATCH / size;
    Part part = {.plan = {.steps = STEPS, .length = LENGTH, .batch = BATCH, .first_sample = rank * samples, .samples = samples},
                 .seat = {.sockets = sockets, .size = size, .ring = ring, .rank = rank, .timeout = 20},
                 .progress = {.damping = 0.1}};
    uint64_t counts[COUNTS];
    float *cells;
    size_t cell_count;
    described(counts, &cells, &cell_count);
    size_t numbers = elisa_blocks_state_size(counts, COUNTS, samples);
    float *state = calloc(numbers, sizeof *state);
    REQUIRE(state != NULL && elisa_blocks_share(counts, COUNTS, cells, cell_count, rank * samples, samples, part.layers,
                                                WORDS, state, numbers) == 0);
    part.device = (ElisaBlockDevice){
        .trainer = ((uintptr_t(*)(uintptr_t, const float *, size_t, uint8_t *, size_t))entry("elisa_gpu_create_compiled"))(
            kernels(), state, numbers, message, sizeof message),
        .run_blocks = entry("elisa_gpu_run_blocks"), .read_blocks = entry("elisa_gpu_read_blocks"),
        .write_blocks = entry("elisa_gpu_write_blocks"), .read_state = entry("elisa_gpu_read"),
        .write_state = entry("elisa_gpu_write"), .newton = entry("elisa_gpu_newton"),
        .read_curvature = entry("elisa_gpu_read_curvature"), .write_curvature = entry("elisa_gpu_write_curvature"),
        .invert_curvature = entry("elisa_gpu_invert_curvature")};
    REQUIRE(part.device.trainer != 0);
    free(state);
    free(cells);
    return part;
}

static void removed(Part *part) {
    ((void (*)(uintptr_t))entry("elisa_gpu_destroy"))(part->device.trainer);
}

static ElisaBlockRule rule_of(int curved) {
    return (ElisaBlockRule){.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .eta = curved ? 0.5 : 0.05, .momentum = curved ? 0 : 0.5,
                            .forgetting = 0.99, .whiten_cut = 0.1, .calibrated = 1};
}

/* Train on STEPS steps from FIRST on, and leave each block's loss in LOSSES. */
static int32_t trained(Part *part, int curved, uint32_t first, double *losses, double eta, uint32_t *cancelled) {
    ElisaBlockRule rule = rule_of(curved);
    ElisaBlockCurvature curvature = {.decay = 0.95, .damping_floor = 0.01, .step_bound = 0.005, .kind = 1, .trust = 1,
                                     .probe_every = 2, .invert_every = 1};
    size_t steps = part->plan.steps;
    double mean = NAN;
    if (!curved) curvature = (ElisaBlockCurvature){0};
    if (eta != 0) rule.eta = eta;
    int32_t status = elisa_blocks_train(&part->device, part->layers, WORDS, &part->plan, &rule, &curvature, &part->progress,
                                        inputs + first * BATCH * INPUTS, steps * BATCH * INPUTS,
                                        targets + first * BATCH * OUTPUTS, steps * BATCH * OUTPUTS, losses,
                                        (steps + LENGTH - 1) / LENGTH, &mean, cancelled, &part->seat, message, sizeof message);
    REQUIRE(status != 0 || isfinite(mean));
    return status;
}

/* The network's weights and state, for the whole batch. */
static float *collected(Part *part, size_t *size) {
    uint64_t counts[COUNTS];
    float *cells;
    described(counts, &cells, size);
    REQUIRE(elisa_blocks_collect(&part->device, part->layers, WORDS, &part->plan, counts, COUNTS, cells, *size,
                                 &part->progress, &part->seat, message, sizeof message) == 0);
    REQUIRE(counts[2] == part->progress.steps);
    return cells;
}

/* Two processes learn as one does, and go on from a checkpoint as if they had not stopped. */
static void learned_together(uint32_t rank, int32_t *sockets, int32_t *ring, int curved, const char *path) {
    int32_t none[1] = {-1};
    double whole[BLOCKS], shared[BLOCKS], after[BLOCKS], again[BLOCKS];
    Part one = placed(0, 1, none, ring), part = placed(rank, MOST, sockets, ring), other = placed(rank, MOST, sockets, ring);
    REQUIRE(trained(&one, curved, 0, whole, 0, NULL) == 0 && trained(&part, curved, 0, shared, 0, NULL) == 0);
    for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(whole[block] - shared[block]) <= 1e-4 * whole[block]);
    REQUIRE(shared[BLOCKS - 1] != shared[0] && part.progress.steps == STEPS);
    REQUIRE(!curved || part.progress.accepted + part.progress.rejected == BLOCKS);
    REQUIRE(elisa_blocks_save(&part.device, part.layers, WORDS, &part.plan, &part.progress, path, &part.seat, message,
                              sizeof message) == 0);
    REQUIRE(trained(&part, curved, STEPS, after, 0, NULL) == 0);
    uint64_t found[4];
    REQUIRE(elisa_blocks_saved(path, found, 4, &part.seat, message, sizeof message) == 0);
    REQUIRE(found[0] == LAYERS && found[1] == BATCH && found[2] == 1 && (found[3] > 0) == (curved != 0));
    REQUIRE(elisa_blocks_resume(&other.device, other.layers, WORDS, &other.plan, &other.progress, path, &other.seat, message,
                                sizeof message) == 0);
    REQUIRE(trained(&other, curved, STEPS, again, 0, NULL) == 0);
    REQUIRE(memcmp(after, again, sizeof after) == 0 && memcmp(&part.progress, &other.progress, sizeof part.progress) == 0);
    size_t size, other_size;
    float *cells = collected(&part, &size), *other_cells = collected(&other, &other_size);
    REQUIRE(size == other_size && memcmp(cells, other_cells, size * sizeof *cells) == 0);
    free(cells);
    free(other_cells);
    /* One process alone goes on from the file of two. */
    REQUIRE(elisa_blocks_resume(&one.device, one.layers, WORDS, &one.plan, &one.progress, path, &one.seat, message,
                                sizeof message) == 0);
    REQUIRE(trained(&one, curved, STEPS, whole, 0, NULL) == 0);
    for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(whole[block] - after[block]) <= 1e-4 * after[block]);
    removed(&one);
    removed(&part);
    removed(&other);
}

typedef struct {
    ElisaBlockProgress *progress;
    uint32_t cancelled;
} Request;

/* Asks a running call to stop once it has learned something. */
static void *cancelling(void *given) {
    Request *request = given;
    while (__atomic_load_n(&request->progress->steps, __ATOMIC_ACQUIRE) == 0) usleep(1000);
    __atomic_store_n(&request->cancelled, 1, __ATOMIC_RELEASE);
    return NULL;
}

/* A mistake, a request to stop and a loss that explodes end the call on both processes, which stay a group. */
static void ended_together(uint32_t rank, int32_t *sockets, int32_t *ring) {
    double losses[BLOCKS], *many = calloc(LONG, sizeof *many);
    Part part = placed(rank, MOST, sockets, ring);
    REQUIRE(trained(&part, 0, 0, losses, rank == 0 ? NAN : 0, NULL) == (rank == 0 ? 11 : 13));
    REQUIRE(rank == 0 || strstr((char *)message, "another process") != NULL);
    REQUIRE(trained(&part, 0, 0, losses, rank == 0 ? 0.01 : 0.02, NULL) == 13 && strstr((char *)message, "different") != NULL);
    REQUIRE(part.progress.steps == 0);
    Request request = {.progress = &part.progress};
    pthread_t thread;
    part.plan.steps = LONG;
    if (rank == 1) REQUIRE(pthread_create(&thread, NULL, cancelling, &request) == 0);
    REQUIRE(many != NULL && trained(&part, 0, 0, many, 0, &request.cancelled) == 5);
    if (rank == 1) REQUIRE(pthread_join(thread, NULL) == 0);
    uint64_t steps = part.progress.steps, everyone[MOST], lengths[MOST] = {8, 8};
    REQUIRE(steps > 0 && steps < LONG && steps % LENGTH == 0);
    REQUIRE(elisa_group_all_gather(rank, sockets, MOST, 20, (uint8_t *)&steps, 8, (uint8_t *)everyone, sizeof everyone, lengths,
                                   MOST, message, sizeof message) && everyone[0] == everyone[1]);
    part.plan.steps = STEPS;
    REQUIRE(trained(&part, 0, (uint32_t)steps, losses, 0, NULL) == 0);
    REQUIRE(trained(&part, 0, 0, losses, 1e30, NULL) == 12);
    REQUIRE(elisa_group_barrier(rank, sockets, MOST, 20, message, sizeof message));
    removed(&part);
    free(many);
}

static void member(uint32_t rank, uint16_t port, const char *prefix, int lost) {
    int32_t sockets[MOST], ring[2];
    uint64_t places[MOST];
    const char *address = "127.0.0.1";
    char path[128];
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix, strlen(prefix),
                                20, sockets, MOST, ring, 2, places, MOST, message, sizeof message));
    snprintf(path, sizeof path, "%s.blocks", prefix);
    if (lost) {
        /* Rank 1 dies in the middle of a call, and rank 0 hears of it. */
        double *many = calloc(LONG, sizeof *many);
        Part part = placed(rank, MOST, sockets, ring);
        part.plan.steps = LONG;
        REQUIRE(elisa_group_barrier(rank, sockets, MOST, 20, message, sizeof message));
        if (rank == 1) alarm(1);
        for (;;) {
            int32_t status = trained(&part, 0, 0, many, 0, NULL);
            if (status == 0) continue;
            REQUIRE(status == 13 && message[0] != 0);
            _exit(0);
        }
    }
    learned_together(rank, sockets, ring, 0, path);
    learned_together(rank, sockets, ring, 1, path);
    ended_together(rank, sockets, ring);
    if (rank == 0) unlink(path);
    elisa_group_close(sockets, MOST);
    elisa_group_close(ring, 2);
}

/* Each process starts this program anew, for Metal does not work in a process that has only been forked. */
static int group_of(const char *program, int lost) {
    static int groups;
    char port[16], prefix[64], place[16], how[16];
    snprintf(port, sizeof port, "%d", 20000 + (getpid() + 13 + 17 * groups++) % 12000);
    snprintf(how, sizeof how, "%d", lost);
    int failed = 0;
    snprintf(prefix, sizeof prefix, "/tmp/elisa-b-%d-%d", (int)getpid(), lost);
    pid_t children[MOST];
    for (uint32_t rank = 0; rank < MOST; rank++) {
        children[rank] = fork();
        if (children[rank] < 0) return 1;
        if (children[rank] == 0) {
            snprintf(place, sizeof place, "%u", rank);
            execl(program, program, folder, place, port, prefix, how, (char *)NULL);
            _exit(1);
        }
    }
    for (int rank = 0; rank < MOST; rank++) {
        int status = 0;
        if (waitpid(children[rank], &status, 0) < 0) failed = 1;
        /* The process that was to die did so by its alarm. */
        if (lost && rank == 1 ? !WIFSIGNALED(status) : status != 0) failed = 1;
    }
    return failed;
}

int main(int count, char **arguments) {
    char path[4096];
    if (count != 2 && count != 6) return 2;
    folder = arguments[1];
    snprintf(path, sizeof path, "%s/_metal.dylib", folder);
    if (access(path, R_OK) != 0) {
        puts("blocks_consumer: skipped, for Elisa Learn's Metal library is not built here");
        return 0;
    }
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)sin(0.7 * (double)index);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)(0.5 * sin(0.3 * (double)index));
    if (count == 6) {
        member((uint32_t)atoi(arguments[2]), (uint16_t)atoi(arguments[3]), arguments[4], atoi(arguments[5]));
        return 0;
    }
    return elisa_distributed_abi_version() != 1 || group_of(arguments[0], 0) || group_of(arguments[0], 1);
}
