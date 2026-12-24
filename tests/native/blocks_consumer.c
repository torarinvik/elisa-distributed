/* Processes that train one network over blocks, as C programs would. Elisa Learn's library makes the network, and holds
   it on the processor. Where a library of its for GPUs lies in the folder given as the argument, the GPU trains it too. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_blocks.h"
#include "members.h"
#include "elisa_learn_networks.h"

enum { MOST = 4, BATCH = 6, INPUTS = 3, HIDDEN = 8, OUTPUTS = 2, STEPS = 40, LENGTH = 5, BLOCKS = STEPS / LENGTH,
       LAYERS = 2, COUNTS = 12, WORDS = 32 * LAYERS, MANY = 4000,
       PROGRESS = 8 };
/* What holds every process's network. */
enum { PROCESSOR, GPU };
/* What a group is for: to learn, to lose a process at some moment, to see a device fail, or to lose a process in its second
   pass of a kind, whose number is added to the last. */
enum { LEARNING, LOSING, STUMBLING, DYING };

#define REQUIRE(condition)                                                                  \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #condition, (char *)message);    \
            _exit(1);                                                                       \
        }                                                                                   \
    } while (0)

static float inputs[MANY * BATCH * INPUTS], targets[MANY * BATCH * OUTPUTS];
static uint8_t message[512];
static const char *folder;

/* What Elisa Learn builds for each kind of GPU: the library, and the kernels that train and that learn in blocks. */
typedef struct {
    const char *name, *library, *training, *blocks;
} Backend;
static const Backend backends[] = {
    {"Metal", "_metal.dylib", "_metal_sources/training_kernels.metal", "_metal_sources/block_kernels.metal"},
    {"CUDA", "_cuda.so", "_cuda_kernels.ptx", "_cuda_block_kernels.ptx"},
    {"ROCm", "_rocm.so", "_rocm_kernels.hsaco", "_rocm_block_kernels.hsaco"},
};
/* The one that is built here, or NULL. */
static const Backend *backend;

typedef struct {
    ElisaBlockRule rule;
    ElisaBlockCurvature curvature;
    uint64_t moments;
} Case;

#define TIMES .dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .forgetting = 0.99, .whiten_cut = 0.1
#define CURVED .decay = 0.95, .damping_floor = 0.01, .step_bound = 0.005
static Case cases[] = {
    {{TIMES, .eta = 0.05, .weight_decay = 0.01}, {.kind = 0}, 0},
    {{TIMES, .eta = 0.05, .momentum = 0.5, .calibrated = 1}, {.kind = 0}, 1},
    {{TIMES, .eta = 0.02, .momentum = 0.8, .nesterov = 1, .whiten = 0.5, .whiten_band = 0.15}, {.kind = 0}, 1},
    {{TIMES, .eta = 0.003, .momentum = 0.8, .second_decay = 0.99, .epsilon = 1e-8, .adam = 1, .calibrated = 1}, {.kind = 0}, 2},
    {{TIMES, .eta = 0.5, .calibrated = 1}, {CURVED, .kind = 1, .trust = 1, .probe_every = 2, .invert_every = 1}, 0},
    {{TIMES, .eta = 0.5}, {CURVED, .kind = 1, .probe_every = 1, .invert_every = 2, .rows = 3, .seed = 7}, 0},
    {{TIMES, .eta = 0.5, .calibrated = 1}, {CURVED, .kind = 2, .trust = 1, .probe_every = 1, .invert_every = 1}, 0},
};
enum { CASES = sizeof cases / sizeof *cases, MOMENTUM = 1, TRUSTED = 4 };

/* One process's part of a network, on its device. */
typedef struct {
    ElisaBlockDevice device;
    ElisaBlockPlan plan;
    ElisaBlockSeat seat;
    ElisaBlockProgress progress;
    uint32_t layers[WORDS];
    uint64_t moments;
    int gpu;
} Part;

static char *text_of(const char *name) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", folder, name);
    FILE *file = fopen(path, "rb");
    REQUIRE(file != NULL && fseek(file, 0, SEEK_END) == 0);
    long size = ftell(file);
    char *text = calloc((size_t)size + 1, 1);
    REQUIRE(text != NULL && fseek(file, 0, SEEK_SET) == 0 && fread(text, 1, (size_t)size, file) == (size_t)size);
    fclose(file);
    return text;
}

/* A function of the GPU's library, or 0 where it has none of that name. */
static uintptr_t offered(const char *name) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", folder, backend->library);
    return function_of(path, name);
}

static uintptr_t entry(const char *name) {
    uintptr_t address = offered(name);
    REQUIRE(address != 0);
    return address;
}

/* Metal compiles the kernels once, for all trainers of a process. */
static uintptr_t compiled_kernels(void) {
    static uintptr_t compiled;
    if (compiled != 0) return compiled;
    char *training = text_of(backend->training), *blocks = text_of(backend->blocks);
    compiled = ((uintptr_t(*)(const char *, uint8_t *, size_t))entry("elisa_gpu_compile"))(training, message, sizeof message);
    REQUIRE(compiled != 0);
    REQUIRE(((int32_t(*)(uintptr_t, const char *, uint8_t *, size_t))entry("elisa_gpu_compile_blocks"))(
        compiled, blocks, message, sizeof message));
    free(training);
    free(blocks);
    return compiled;
}

/* A trainer of STATE on the GPU. CUDA and ROCm load the kernels into each. */
static uintptr_t gpu_trainer(const float *state, size_t numbers) {
    if (offered("elisa_gpu_compile") != 0)
        return ((uintptr_t(*)(uintptr_t, const float *, size_t, uint8_t *, size_t))entry("elisa_gpu_create_compiled"))(
            compiled_kernels(), state, numbers, message, sizeof message);
    char *training = text_of(backend->training), *blocks = text_of(backend->blocks);
    uintptr_t trainer = ((uintptr_t(*)(const char *, const float *, size_t, uint8_t *, size_t))entry("elisa_gpu_create"))(
        training, state, numbers, message, sizeof message);
    REQUIRE(trainer != 0);
    REQUIRE(((int32_t(*)(uintptr_t, const char *, uint8_t *, size_t))entry("elisa_gpu_load_blocks"))(
        trainer, blocks, message, sizeof message));
    free(training);
    free(blocks);
    return trainer;
}

static void described(uint64_t *counts, uint64_t moments, float **cells, size_t *size) {
    uint64_t widths[] = {INPUTS, HIDDEN, OUTPUTS}, activations[] = {1, 0}, extras[] = {0, 0};
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 3, activations, 2, extras, 2, moments) == 0);
    *size = elisa_learn_network_cells(counts, COUNTS);
    *cells = calloc(*size, sizeof **cells);
    REQUIRE(*cells != NULL && elisa_learn_network_begin(counts, COUNTS, *cells, *size, 7) == 0);
}

/* A trainer of STATE on the processor, or on the GPU. */
static ElisaBlockDevice device_of(int gpu, const float *state, size_t numbers) {
    if (!gpu)
        return (ElisaBlockDevice){
            .trainer = elisa_learn_processor_create(state, numbers, 1, message, sizeof message),
            .run_blocks = (uintptr_t)elisa_learn_processor_run_blocks, .read_blocks = (uintptr_t)elisa_learn_processor_read_blocks,
            .write_blocks = (uintptr_t)elisa_learn_processor_write_blocks, .read_state = (uintptr_t)elisa_learn_processor_read,
            .write_state = (uintptr_t)elisa_learn_processor_write, .newton = (uintptr_t)elisa_learn_processor_newton,
            .read_curvature = (uintptr_t)elisa_learn_processor_read_curvature,
            .write_curvature = (uintptr_t)elisa_learn_processor_write_curvature,
            .invert_curvature = (uintptr_t)elisa_learn_processor_invert_curvature};
    return (ElisaBlockDevice){
        .trainer = gpu_trainer(state, numbers),
        .run_blocks = entry("elisa_gpu_run_blocks"), .read_blocks = entry("elisa_gpu_read_blocks"),
        .write_blocks = entry("elisa_gpu_write_blocks"), .read_state = entry("elisa_gpu_read"),
        .write_state = entry("elisa_gpu_write"), .newton = entry("elisa_gpu_newton"),
        .read_curvature = entry("elisa_gpu_read_curvature"), .write_curvature = entry("elisa_gpu_write_curvature"),
        .invert_curvature = entry("elisa_gpu_invert_curvature")};
}

/* The samples of RANK, out of a network that every process builds alike. The first ranks take one more. */
static Part placed(int device, uint64_t moments, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    const uint32_t least = BATCH / size, more = BATCH % size;
    const uint32_t first = rank * least + (rank < more ? rank : more), samples = least + (rank < more);
    Part part = {.plan = {.steps = STEPS, .length = LENGTH, .batch = BATCH, .first_sample = first, .samples = samples},
                 .seat = {.sockets = sockets, .size = size, .ring = ring, .rank = rank, .timeout = 20},
                 .progress = {.damping = 0.1}, .moments = moments, .gpu = device == GPU};
    uint64_t counts[COUNTS];
    float *cells;
    size_t cell_count;
    described(counts, moments, &cells, &cell_count);
    size_t numbers = elisa_blocks_state_size(counts, COUNTS, samples);
    float *state = calloc(numbers, sizeof *state);
    REQUIRE(state != NULL && elisa_blocks_share(counts, COUNTS, cells, cell_count, first, samples, part.layers, WORDS, state,
                                                numbers) == 0);
    part.device = device_of(part.gpu, state, numbers);
    REQUIRE(part.device.trainer != 0);
    free(state);
    free(cells);
    return part;
}

static void removed(Part *part) {
    if (part->gpu)
        ((void (*)(uintptr_t))entry("elisa_gpu_destroy"))(part->device.trainer);
    else
        elisa_learn_processor_destroy(part->device.trainer);
}

/* What a caller saw of its blocks, by kind, and how it has a hand in them: it multiplies every gradient, and gives up at a block. */
typedef struct {
    uint64_t seen[3], gives_up_at;
    float share;
} Watch;

static int32_t looked(void *context, uint32_t kind, uint64_t block, uint64_t steps, float *numbers, uint64_t count, uint64_t gradient,
                      double *loss) {
    Watch *watch = context;
    REQUIRE(kind < 3 && steps > 0 && steps <= LENGTH && isfinite(*loss) && gradient <= count && (gradient > 0) == (kind < 2));
    watch->seen[kind]++;
    for (uint64_t place = 0; kind == 0 && place < gradient; place++) numbers[place] *= watch->share;
    return block == watch->gives_up_at;
}

/* Train on STEPS steps from FIRST on, and leave each block's loss in LOSSES. WATCH may be NULL. */
static int32_t trained_before(Part *part, const Case *given, uint32_t first, double *losses, double eta, uint32_t *cancelled, Watch *watch) {
    ElisaBlockRule rule = given->rule;
    ElisaBlockCurvature curvature = given->curvature;
    size_t steps = part->plan.steps;
    double mean = NAN;
    if (eta != 0) rule.eta = eta;
    const float *sources = inputs + first * BATCH * INPUTS, *wanted = targets + first * BATCH * OUTPUTS;
    size_t blocks = (steps + LENGTH - 1) / LENGTH;
    int32_t status;
    if (watch == NULL) {
        status = elisa_blocks_train(&part->device, part->layers, WORDS, &part->plan, &rule, &curvature, &part->progress, sources,
                                    steps * BATCH * INPUTS, wanted, steps * BATCH * OUTPUTS, losses, blocks, &mean, cancelled,
                                    &part->seat, message, sizeof message);
    } else {
        ElisaBlockWatcher watcher = {.context = watch, .paused = looked};
        status = elisa_blocks_train_watched(&part->device, part->layers, WORDS, &part->plan, &rule, &curvature, &part->progress, sources,
                                            steps * BATCH * INPUTS, wanted, steps * BATCH * OUTPUTS, losses, blocks, &mean, &watcher,
                                            cancelled, &part->seat, message, sizeof message);
    }
    REQUIRE(status != 0 || isfinite(mean));
    return status;
}

static int32_t trained(Part *part, const Case *given, uint32_t first, double *losses, double eta, uint32_t *cancelled) {
    return trained_before(part, given, first, losses, eta, cancelled, NULL);
}

/* The same for the first STEPS steps, with the whole batch's inputs and only this process's targets. */
static int32_t trained_on_own_targets(Part *part, const Case *given, double *losses) {
    static float own[STEPS * BATCH * OUTPUTS];
    const size_t row = part->plan.samples * OUTPUTS;
    double mean = NAN;
    for (size_t step = 0; step < STEPS; step++)
        memcpy(own + step * row, targets + (step * BATCH + part->plan.first_sample) * OUTPUTS, row * sizeof *own);
    return elisa_blocks_train(&part->device, part->layers, WORDS, &part->plan, &given->rule, &given->curvature, &part->progress, inputs,
                              STEPS * BATCH * INPUTS, own, STEPS * row, losses, BLOCKS, &mean, NULL, &part->seat, message,
                              sizeof message);
}

/* The network's weights and state, for the whole batch. */
static float *collected(Part *part, size_t *size) {
    uint64_t counts[COUNTS];
    float *cells;
    described(counts, part->moments, &cells, size);
    REQUIRE(elisa_blocks_collect(&part->device, part->layers, WORDS, &part->plan, counts, COUNTS, cells, *size,
                                 &part->progress, &part->seat, message, sizeof message) == 0);
    REQUIRE(counts[2] == part->progress.steps);
    return cells;
}

/* One process on the processor ends in the bits of Elisa Learn's own training of whole blocks. */
static void learned_alone(const Case *given, int32_t *ring) {
    int32_t none[1] = {-1};
    const ElisaBlockRule *rule = &given->rule;
    const ElisaBlockCurvature *curvature = &given->curvature;
    ElisaLearnNetworkRule learn_rule = {.dt = rule->dt, .tau_m = rule->tau_m, .tau_r = rule->tau_r, .weight_decay = rule->weight_decay,
                                        .momentum = rule->momentum, .nesterov = rule->nesterov, .adam = rule->adam,
                                        .second_decay = rule->second_decay, .epsilon = rule->epsilon};
    ElisaLearnBlockPlan plan = {.length = LENGTH, .calibrated = rule->calibrated, .forgetting = rule->forgetting,
                                .whiten = rule->whiten, .whiten_cut = rule->whiten_cut, .whiten_band = rule->whiten_band,
                                .damping = 0.1, .damping_floor = curvature->damping_floor, .curvature_decay = curvature->decay,
                                .step_bound = curvature->step_bound, .curvature = curvature->kind, .trust = curvature->trust,
                                .probe_every = curvature->probe_every, .invert_every = curvature->invert_every,
                                .curvature_block = curvature->rows, .probe_seed = curvature->seed};
    uint64_t counts[COUNTS], progress[PROGRESS] = {0};
    double losses[BLOCKS], rate = rule->eta, loss, seconds[4];
    float *cells;
    size_t size, found;
    described(counts, given->moments, &cells, &size);
    size_t kept = elisa_learn_blocks_values(counts, COUNTS, 1, &plan);
    double *values = calloc(kept, sizeof *values);
    REQUIRE(values != NULL && elisa_learn_blocks_begin(counts, COUNTS, cells, size, progress, PROGRESS, values, kept, &plan) == 0);
    Part one = placed(PROCESSOR, given->moments, 0, 1, none, ring);
    for (int call = 0; call < 2; call++) {
        const size_t first = (size_t)call * STEPS * BATCH;
        REQUIRE(elisa_learn_blocks_train(counts, COUNTS, cells, size, progress, PROGRESS, values, kept, &learn_rule, &plan, &rate, 1,
                                         inputs + first * INPUTS, STEPS * BATCH * INPUTS, targets + first * OUTPUTS,
                                         STEPS * BATCH * OUTPUTS, &loss, 1, seconds, 4, 0, message, sizeof message, NULL) == 0);
        REQUIRE(trained(&one, given, (uint32_t)call * STEPS, losses, 0, NULL) == 0);
    }
    float *collected_cells = collected(&one, &found);
    REQUIRE(found == size && memcmp(cells, collected_cells, size * sizeof *cells) == 0);
    free(collected_cells);
    free(values);
    free(cells);
    removed(&one);
}

/* A few processes learn as one does, and go on from a checkpoint as if they had not stopped. */
static void learned_together(int device, const Case *given, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring,
                             const char *path) {
    const int curved = given->curvature.kind != 0;
    int32_t none[1] = {-1};
    double whole[BLOCKS], shared[BLOCKS], after[BLOCKS], again[BLOCKS];
    Part one = placed(device, given->moments, 0, 1, none, ring), part = placed(device, given->moments, rank, size, sockets, ring),
         other = placed(device, given->moments, rank, size, sockets, ring);
    REQUIRE(trained(&one, given, 0, whole, 0, NULL) == 0 && trained(&part, given, 0, shared, 0, NULL) == 0);
    Part apart = placed(device, given->moments, rank, size, sockets, ring);
    REQUIRE(trained_on_own_targets(&apart, given, again) == 0 && memcmp(shared, again, sizeof shared) == 0);
    removed(&apart);
    for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(whole[block] - shared[block]) <= 1e-4 * whole[block]);
    REQUIRE(shared[BLOCKS - 1] != shared[0] && part.progress.steps == STEPS);
    REQUIRE(!given->curvature.trust || part.progress.accepted + part.progress.rejected == BLOCKS);
    REQUIRE(elisa_blocks_save(&part.device, part.layers, WORDS, &part.plan, &part.progress, path, &part.seat, message,
                              sizeof message) == 0);
    REQUIRE(trained(&part, given, STEPS, after, 0, NULL) == 0);
    uint64_t found[4];
    REQUIRE(elisa_blocks_saved(path, found, 4, &part.seat, message, sizeof message) == 0);
    REQUIRE(found[0] == LAYERS && found[1] == BATCH && found[2] == given->moments && (found[3] > 0) == curved);
    REQUIRE(elisa_blocks_resume(&other.device, other.layers, WORDS, &other.plan, &other.progress, path, &other.seat, message,
                                sizeof message) == 0);
    REQUIRE(trained(&other, given, STEPS, again, 0, NULL) == 0);
    REQUIRE(memcmp(after, again, sizeof after) == 0 && memcmp(&part.progress, &other.progress, sizeof part.progress) == 0);
    size_t count, other_count;
    float *cells = collected(&part, &count), *other_cells = collected(&other, &other_count);
    REQUIRE(count == other_count && memcmp(cells, other_cells, count * sizeof *cells) == 0);
    free(cells);
    free(other_cells);
    /* One process alone goes on from the file of all, on either device. */
    for (int holder = PROCESSOR; holder <= device; holder++) {
        Part alone = placed(holder, given->moments, 0, 1, none, ring);
        REQUIRE(elisa_blocks_resume(&alone.device, alone.layers, WORDS, &alone.plan, &alone.progress, path, &alone.seat, message,
                                    sizeof message) == 0);
        REQUIRE(trained(&alone, given, STEPS, whole, 0, NULL) == 0);
        for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(whole[block] - after[block]) <= 1e-4 * after[block]);
        removed(&alone);
    }
    REQUIRE(elisa_group_barrier(rank, sockets, size, 20, message, sizeof message));
    removed(&one);
    removed(&part);
    removed(&other);
}

/* Half of every gradient moves a network as far as half the rate, alone and together, and a watcher that gives up ends the call. */
static void watched(int device, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    int32_t none[1] = {-1};
    Case plain = cases[0];
    plain.rule.weight_decay = 0;
    for (int alone = 0; alone < 2; alone++) {
        Watch halving = {.gives_up_at = UINT64_MAX, .share = 0.5f}, looking = {.gives_up_at = UINT64_MAX, .share = 1}, leaving = {.gives_up_at = 2, .share = 1};
        const uint32_t own = alone ? 0 : rank, all = alone ? 1 : size;
        int32_t *seats = alone ? none : sockets;
        double losses[BLOCKS], expected[BLOCKS];
        Part part = placed(device, 0, own, all, seats, ring), other = placed(device, 0, own, all, seats, ring);
        REQUIRE(trained_before(&part, &plain, 0, losses, 0, NULL, &halving) == 0);
        REQUIRE(trained(&other, &plain, 0, expected, plain.rule.eta / 2, NULL) == 0);
        for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(losses[block] - expected[block]) <= 1e-6 * expected[block]);
        REQUIRE(halving.seen[0] == BLOCKS && halving.seen[1] == 0 && halving.seen[2] == 0);
        removed(&part);
        part = placed(device, 0, own, all, seats, ring);
        REQUIRE(trained_before(&part, &cases[TRUSTED], 0, losses, 0, NULL, &looking) == 0);
        REQUIRE(looking.seen[0] == BLOCKS && looking.seen[1] == (BLOCKS + 1) / 2 && looking.seen[2] == BLOCKS);
        /* Rank 0 alone looks, and nobody goes on once it has left. */
        const int leaves = own == 0;
        REQUIRE(trained_before(&other, &plain, 0, losses, 0, NULL, leaves ? &leaving : NULL) == (leaves ? 5 : 13));
        REQUIRE(other.progress.steps == STEPS + 2 * LENGTH || !leaves);
        removed(&part);
        removed(&other);
    }
    REQUIRE(elisa_group_barrier(rank, sockets, size, 20, message, sizeof message));
}

typedef struct {
    ElisaBlockProgress *progress;
    uint32_t cancelled;
} Request;

/* Asks a running call to stop once it has learned something. */
static void *cancelling(void *given) {
    Request *request = given;
    while (__atomic_load_n(&request->progress->steps, __ATOMIC_ACQUIRE) == 0) pause_for(1);
    __atomic_store_n(&request->cancelled, 1, __ATOMIC_RELEASE);
    return NULL;
}

/* A mistake, a request to stop and a loss that explodes end the call on all processes, which stay a group. */
static void ended_together(int device, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    const Case *given = &cases[MOMENTUM];
    double losses[BLOCKS], *many = calloc(MANY, sizeof *many);
    Part part = placed(device, given->moments, rank, size, sockets, ring);
    REQUIRE(trained(&part, given, 0, losses, rank == 0 ? NAN : 0, NULL) == (rank == 0 ? 11 : 13));
    REQUIRE(rank == 0 || strstr((char *)message, "another process") != NULL);
    REQUIRE(trained(&part, given, 0, losses, rank == 0 ? 0.01 : 0.02, NULL) == 13 && strstr((char *)message, "different") != NULL);
    REQUIRE(part.progress.steps == 0);
    Request request = {.progress = &part.progress};
    pthread_t thread;
    part.plan.steps = MANY;
    if (rank == 1) REQUIRE(pthread_create(&thread, NULL, cancelling, &request) == 0);
    REQUIRE(many != NULL && trained(&part, given, 0, many, 0, &request.cancelled) == 5);
    if (rank == 1) REQUIRE(pthread_join(thread, NULL) == 0);
    uint64_t steps = part.progress.steps, everyone[MOST], lengths[MOST] = {8, 8, 8, 8};
    REQUIRE(steps > 0 && steps < MANY && steps % LENGTH == 0);
    REQUIRE(elisa_group_all_gather(rank, sockets, size, 20, (uint8_t *)&steps, 8, (uint8_t *)everyone, size * sizeof *everyone,
                                   lengths, size, message, sizeof message));
    for (uint32_t other = 0; other < size; other++) REQUIRE(everyone[other] == steps);
    part.plan.steps = STEPS;
    REQUIRE(trained(&part, given, (uint32_t)steps, losses, 0, NULL) == 0);
    REQUIRE(trained(&part, given, 0, losses, 1e30, NULL) == 12);
    REQUIRE(elisa_group_barrier(rank, sockets, size, 20, message, sizeof message));
    removed(&part);
    free(many);
}

/* What the processor has not is refused with a reason, before anything is learned. */
static void refused(int32_t *ring) {
    int32_t none[1] = {-1};
    double losses[BLOCKS];
    Case halved = cases[MOMENTUM], half_rates = cases[MOMENTUM];
    halved.rule.products = 1;
    half_rates.rule.products = half_rates.rule.half_rates = 1;
    Part part = placed(PROCESSOR, halved.moments, 0, 1, none, ring);
    REQUIRE(trained(&part, &halved, 0, losses, 0, NULL) == 64 && strstr((char *)message, "single precision") != NULL);
    REQUIRE(trained(&part, &half_rates, 0, losses, 0, NULL) == 64 && strstr((char *)message, "single precision") != NULL);
    REQUIRE(part.progress.steps == 0 && trained(&part, &cases[MOMENTUM], 0, losses, 0, NULL) == 0);
    removed(&part);
}

/* The kinds of passes that a block makes, in their order. */
enum { CREDIT, PROBE, STEP, REPLAY, KINDS };

/* The device's own functions, and where they stop working: at the call of this number, counted from one, or the process
   dies in its second pass of this kind. */
static ElisaBlockDevice sound;
static int calls, failing_call, deadly_kind = KINDS, passes[KINDS];

static int32_t failing(void) { return ++calls == failing_call; }

static int32_t run_blocks(uintptr_t trainer, uint32_t *layers, uint32_t layer_count, uint32_t networks, uintptr_t frames,
                          uintptr_t signals, uint32_t batch, uint32_t steps, float dt, float tau_m, float tau_r, float eta,
                          float keep, ElisaLearnPhasePlan *plan, float *losses, uintptr_t captured, uint32_t *taken,
                          uint8_t *text, size_t size) {
    const int kind = plan->probing ? PROBE : plan->phases == 1 ? REPLAY : (plan->phases & 1) != 0 ? CREDIT : STEP;
    if (failing()) return 0;
    if (++passes[kind] == 2 && kind == deadly_kind) ended_at_once();
    return ((__typeof__(&run_blocks))sound.run_blocks)(trainer, layers, layer_count, networks, frames, signals, batch, steps, dt,
                                                       tau_m, tau_r, eta, keep, plan, losses, captured, taken, text, size);
}

static int32_t read_blocks(uintptr_t trainer, float *values, size_t count, uint32_t first, uint8_t *text, size_t size) {
    return !failing() && ((__typeof__(&read_blocks))sound.read_blocks)(trainer, values, count, first, text, size);
}

static int32_t write_blocks(uintptr_t trainer, const float *values, size_t count, uint32_t first, uint8_t *text, size_t size) {
    return !failing() && ((__typeof__(&write_blocks))sound.write_blocks)(trainer, values, count, first, text, size);
}

static int32_t read_state(uintptr_t trainer, float *values, size_t count, uint8_t *text, size_t size) {
    return !failing() && ((__typeof__(&read_state))sound.read_state)(trainer, values, count, text, size);
}

static int32_t newton(uintptr_t trainer, uint32_t action, uint32_t layer_count, uint32_t networks, float amount, uint32_t rows,
                      uint8_t *text, size_t size) {
    return !failing() && ((__typeof__(&newton))sound.newton)(trainer, action, layer_count, networks, amount, rows, text, size);
}

/* Learn for three blocks, a curved step each, of which the first and the last draw a probe. */
static int32_t stumbled(int device, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    double losses[BLOCKS];
    Part part = placed(device, cases[TRUSTED].moments, rank, size, sockets, ring);
    part.plan.steps = 3 * LENGTH;
    sound = part.device;
    part.device.run_blocks = (uintptr_t)run_blocks;
    part.device.read_blocks = (uintptr_t)read_blocks;
    part.device.write_blocks = (uintptr_t)write_blocks;
    part.device.read_state = (uintptr_t)read_state;
    part.device.newton = (uintptr_t)newton;
    calls = 0;
    message[0] = 0;
    int32_t status = trained(&part, &cases[TRUSTED], 0, losses, 0, NULL);
    removed(&part);
    return status;
}

/* Wherever the device of one process fails, that process says so, the others hear of it and all stay a group. */
static void stumbling(int device, uint32_t rank, uint32_t size, int32_t *sockets, int32_t *ring) {
    REQUIRE(stumbled(device, rank, size, sockets, ring) == 0);
    const int every_call = calls;
    REQUIRE(every_call > 30);
    for (int call = 1; call <= every_call; call++) {
        const int here = (uint32_t)call % size == rank;
        failing_call = here ? call : 0;
        const int32_t status = stumbled(device, rank, size, sockets, ring);
        if (status != (here ? 64 : 13)) fprintf(stderr, "rank %u, call %d: status %d\n", rank, call, status);
        REQUIRE(status == (here ? 64 : 13) && (here || strstr((char *)message, "another process") != NULL));
    }
    failing_call = 0;
    REQUIRE(stumbled(device, rank, size, sockets, ring) == 0);
}

static void *dying(void *unused) {
    pause_for(1000);
    ended_at_once();
    return unused;
}

static void member(uint32_t rank, uint16_t port, const char *prefix, int purpose, uint32_t size, int device) {
    int32_t sockets[MOST], ring[2];
    uint64_t places[MOST];
    const char *address = "127.0.0.1";
    char path[1200];
    REQUIRE(elisa_group_connect(rank, (const uint8_t *)address, strlen(address), port, (const uint8_t *)prefix, strlen(prefix),
                                20, sockets, size, ring, 2, places, size, message, sizeof message));
    snprintf(path, sizeof path, "%s.blocks", prefix);
    if (purpose >= DYING) {
        if (rank == 1) deadly_kind = purpose - DYING;
        REQUIRE(stumbled(device, rank, size, sockets, ring) == 13 && message[0] != 0);
        _exit(0);
    }
    if (purpose == LOSING) {
        /* Rank 1 dies in the middle of a call, and the others hear of it. */
        pthread_t thread;
        double *many = calloc(MANY, sizeof *many);
        Part part = placed(device, cases[MOMENTUM].moments, rank, size, sockets, ring);
        part.plan.steps = MANY;
        REQUIRE(elisa_group_barrier(rank, sockets, size, 20, message, sizeof message));
        if (rank == 1) REQUIRE(pthread_create(&thread, NULL, dying, NULL) == 0);
        for (;;) {
            int32_t status = trained(&part, &cases[MOMENTUM], 0, many, 0, NULL);
            if (status == 0) continue;
            REQUIRE(status == 13 && message[0] != 0);
            _exit(0);
        }
    }
    if (purpose == STUMBLING) {
        stumbling(device, rank, size, sockets, ring);
    } else {
        for (size_t place = 0; place < CASES; place++) learned_together(device, &cases[place], rank, size, sockets, ring, path);
        watched(device, rank, size, sockets, ring);
        ended_together(device, rank, size, sockets, ring);
        if (rank == 0) file_removed(path);
    }
    elisa_group_close(sockets, size);
    elisa_group_close(ring, 2);
}

/* Groups of two, three and four processes learn on DEVICE. Then the device of one process fails wherever it can, and at last
   processes die: one in the middle, and one in each kind of pass. */
static int failed_groups(int device, int first_port) {
    char rest[64];
    int failed = 0;
    for (int size = 2; size <= MOST; size++) {
        snprintf(rest, sizeof rest, "%d %d %d", LEARNING, size, device);
        failed += failed_members(size, test_port(first_port++), rest, -1);
    }
    for (int purpose = LOSING; purpose < DYING + KINDS; purpose++) {
        snprintf(rest, sizeof rest, "%d %d %d", purpose, MOST - 1, device);
        failed += failed_members(MOST - 1, test_port(first_port++), rest, purpose == STUMBLING ? -1 : 1);
    }
    return failed;
}

int main(int count, char **arguments) {
    char path[4096];
    static char variable[4096];
    int32_t ring[2] = {-1, -1};
    if (count != 2 && count != 6) return 2;
    folder = count == 2 ? arguments[1] : getenv("ELISA_TEST_BLOCKS");
    if (folder == NULL || elisa_distributed_abi_version() != 1) return 2;
    for (size_t place = 0; place < sizeof backends / sizeof *backends && backend == NULL; place++) {
        snprintf(path, sizeof path, "%s/%s", folder, backends[place].library);
        if (access(path, R_OK) == 0) backend = &backends[place];
    }
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)sin(0.7 * (double)index);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)(0.5 * sin(0.3 * (double)index));
    if (count == 6) {
        char prefix[1100];
        shared_prefix(prefix, sizeof prefix, "b", (unsigned)atoi(arguments[2]));
        member((uint32_t)atoi(arguments[1]), (uint16_t)atoi(arguments[2]), prefix, atoi(arguments[3]), (uint32_t)atoi(arguments[4]),
               atoi(arguments[5]));
        return 0;
    }
#ifndef _WIN32
    this_program = arguments[0];
#endif
    snprintf(variable, sizeof variable, "ELISA_TEST_BLOCKS=%s", folder);
    putenv(variable);
    for (size_t place = 0; place < CASES; place++) learned_alone(&cases[place], ring);
    refused(ring);
    int failed = failed_groups(PROCESSOR, 15);
    puts("blocks_consumer: trained on the processor");
    if (backend == NULL) {
        puts("blocks_consumer: the GPU is skipped, for Elisa Learn has no library for one built here");
        return failed != 0;
    }
    failed += failed_groups(GPU, 30);
    printf("blocks_consumer: trained on %s\n", backend->name);
    return failed != 0;
}
