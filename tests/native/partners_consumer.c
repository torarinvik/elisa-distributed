/* Processes that train one network over blocks, each with its own samples, as C programs would whose networks Elisa Learn's
   library holds. The launcher starts them. They learn on the processor and then, where the arguments name a device and the
   folder of its backend, on a copy there. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "elisa_blocks.h"

enum { BATCH = 6, INPUTS = 3, HIDDEN = 8, OUTPUTS = 2, STEPS = 40, LENGTH = 5, BLOCKS = STEPS / LENGTH, COUNTS = 12, PROGRESS = 8,
       PARAMETERS = HIDDEN * (INPUTS + 1) + OUTPUTS * (HIDDEN + 1), MOST = 4 };
enum { SHAPE = 1, CANCELLED = 5, SETTING = 11, DIVERGED = 12, PARTED = 13 };

static uint8_t message[512];
static float inputs[STEPS * BATCH * INPUTS], targets[STEPS * BATCH * OUTPUTS];
static uint32_t rank, size;
static int32_t sockets[MOST], ring[2];
static uint64_t device;
/* Where this process says that its network learns. */
static uint32_t held_on = 1;
static const char *path = "build/partners_consumer.checkpoint";

#define REQUIRE(condition)                                                                                   \
    do {                                                                                                     \
        if (!(condition)) {                                                                                  \
            fprintf(stderr, "rank %u, line %d: %s: %s\n", rank, __LINE__, #condition, (char *)message);      \
            _exit(1);                                                                                        \
        }                                                                                                    \
    } while (0)

typedef struct {
    ElisaLearnNetworkRule rule;
    ElisaLearnBlockPlan plan;
    uint64_t moments;
} Case;

#define TIMES .dt = 0.1, .tau_m = 0.4, .tau_r = 0.3
#define BLOCKED .length = LENGTH, .forgetting = 0.99
static Case cases[] = {
    {{TIMES, .eta = 0.05}, {BLOCKED}, 0},
    {{TIMES, .eta = 0.05, .momentum = 0.5}, {BLOCKED, .calibrated = 1}, 1},
    {{TIMES, .eta = 0.003, .momentum = 0.8, .second_decay = 0.99, .epsilon = 1e-8, .adam = 1}, {BLOCKED, .calibrated = 1}, 2},
    {{TIMES, .eta = 0.5}, {BLOCKED, .calibrated = 1, .curvature = 1, .damping = 0.1, .damping_floor = 0.01, .curvature_decay = 0.95,
                           .step_bound = 0.005, .trust = 1, .probe_every = 2, .invert_every = 1}, 0},
};
enum { CASES = sizeof cases / sizeof *cases };

/* A network for some of the batch's samples, which lies here, or on the device as a copy. */
typedef struct {
    uint64_t counts[COUNTS], learning, network, copy;
    ElisaLearnSampleRange range;
    uint64_t samples;
    size_t cell_count;
    float *cells;
} Network;

static Network made(uint64_t moments, uint32_t first, uint64_t samples) {
    const uint64_t widths[] = {INPUTS, HIDDEN, OUTPUTS}, activations[] = {1, 0}, extras[] = {0, 0};
    Network one = {.range = {.first = first, .whole = BATCH}, .samples = samples};
    REQUIRE(elisa_learn_network_describe(one.counts, COUNTS, samples, widths, 3, activations, 2, extras, 2, moments) == 0);
    one.cell_count = (size_t)elisa_learn_network_cells(one.counts, COUNTS);
    one.cells = calloc(one.cell_count, sizeof *one.cells);
    REQUIRE(one.cells != NULL && elisa_learn_network_begin(one.counts, COUNTS, one.cells, one.cell_count, 7) == 0);
    if (device == 0) {
        REQUIRE(elisa_learn_block_learning_open(one.counts, COUNTS, 1, &one.learning, 1) == 0);
    } else {
        REQUIRE(elisa_learn_network_own(one.counts, COUNTS, one.cells, one.cell_count, &one.network, 1) == 0);
        REQUIRE(elisa_learn_device_network_open(one.network, device, &one.copy, 1, message, sizeof message) == 0);
    }
    return one;
}

/* This process's part. The first ranks take one more. */
static Network own(uint64_t moments) {
    const uint32_t least = BATCH / size, more = BATCH % size;
    return made(moments, rank * least + (rank < more ? rank : more), least + (rank < more));
}

static void released(Network *one) {
    if (device == 0) {
        REQUIRE(elisa_learn_block_learning_close(one->learning) == 0);
    } else {
        elisa_learn_device_network_close(one->copy);
        REQUIRE(elisa_learn_network_disown(one->network) == 0);
    }
    free(one->cells);
}

/* Bring the counts and cells of a network on the device here. */
static void brought(Network *one) {
    uint64_t lent[4];
    if (device == 0) return;
    REQUIRE(elisa_learn_device_network_bring_back(one->copy, message, sizeof message) == 0);
    REQUIRE(elisa_learn_network_lend(one->network, lent, 4) == 0 && lent[1] == COUNTS && lent[3] == one->cell_count);
    memcpy(one->counts, (const void *)(uintptr_t)lent[0], sizeof one->counts);
    memcpy(one->cells, (const void *)(uintptr_t)lent[2], one->cell_count * sizeof *one->cells);
}

static ElisaBlockSeat seat(void) {
    return (ElisaBlockSeat){.sockets = sockets, .size = size, .ring = ring, .rank = rank, .timeout = 20};
}

/* What someone saw of the blocks, and how he has a hand in them: he multiplies every gradient, and gives up at a block. */
typedef struct {
    uint64_t seen[3], gives_up_at;
    float share;
} Watch;

static int32_t looked(void *context, uint32_t kind, uint64_t block, uint64_t steps, float *numbers, uint64_t count, uint64_t gradient,
                      double *loss) {
    Watch *watch = context;
    REQUIRE(kind < 3 && steps == LENGTH && isfinite(*loss) && gradient <= count && gradient == (kind < 2 ? PARAMETERS : 0));
    watch->seen[kind]++;
    for (uint64_t place = 0; kind == 0 && place < gradient; place++) numbers[place] *= watch->share;
    return block == watch->gives_up_at;
}

/* Take a pass over the frames, with the others unless ALONE. */
static int32_t taught(Network *one, Case *given, int alone, double *loss, Watch *watch, uint32_t *cancelled) {
    ElisaLearnBlockDetails details = {.samples = one->range};
    ElisaBlockSeat place = seat();
    ElisaBlockWatcher watcher = {.context = watch, .paused = looked};
    uint64_t context = 0, progress[PROGRESS];
    const size_t in = (size_t)(STEPS * one->samples * INPUTS), out = (size_t)(STEPS * one->samples * OUTPUTS);
    float *own_inputs = calloc(in, sizeof *own_inputs), *own_targets = calloc(out, sizeof *own_targets);
    REQUIRE(own_inputs != NULL && own_targets != NULL);
    REQUIRE(elisa_blocks_frames(inputs, STEPS * BATCH * INPUTS, INPUTS, &one->range, own_inputs, in) == 0);
    REQUIRE(elisa_blocks_frames(targets, STEPS * BATCH * OUTPUTS, OUTPUTS, &one->range, own_targets, out) == 0);
    if (device == 0) {
        REQUIRE(elisa_learn_block_learning_read(one->learning, progress, PROGRESS, NULL, 0) == 0);
    } else {
        ElisaLearnDeviceReport report;
        REQUIRE(elisa_learn_device_network_report(one->copy, &report) == 0);
        progress[0] = report.blocks;
    }
    if (alone) place = (ElisaBlockSeat){.sockets = (int32_t[]){-1}, .size = 1, .ring = ring, .rank = 0, .timeout = 20};
    int32_t status = elisa_blocks_join(&place, held_on, one->counts, COUNTS, &given->rule, &given->plan, &details, STEPS, &given->rule.eta, 1,
                                       progress[0], watch == NULL ? NULL : &watcher, &context, 1, message, sizeof message);
    if (status == 0) {
        ElisaLearnBlockPartner partner = {.context = (void *)(uintptr_t)context, .ends = elisa_blocks_ends, .paused = elisa_blocks_paused};
        status = device == 0 ? elisa_learn_block_learning_train(one->learning, one->counts, COUNTS, one->cells, one->cell_count,
                                                                &given->rule, &given->plan, &details, &given->rule.eta, 1, own_inputs, in,
                                                                own_targets, out, loss, 1, &partner, cancelled)
                             : elisa_learn_device_network_train_with(one->copy, &given->rule, &given->plan, &details, &given->rule.eta, 1,
                                                                     own_inputs, in, own_targets, out, loss, 1, &partner, message,
                                                                     sizeof message, cancelled);
        status = elisa_blocks_leave(context, status);
        brought(one);
    }
    free(own_inputs);
    free(own_targets);
    return status;
}

/* The network's weights and biases. */
static void learned(Network *one, float *parameters) {
    for (uint64_t layer = 0; layer < 2; layer++) {
        for (uint64_t part = 0; part < 2; part++) {
            uint64_t found[2];
            REQUIRE(elisa_learn_network_place(one->counts, COUNTS, layer, part, found, 2) == 0);
            memcpy(parameters, one->cells + found[0], (size_t)found[1] * sizeof *parameters);
            parameters += found[1];
        }
    }
}

static void same_everywhere(const float *parameters) {
    float first[PARAMETERS];
    memcpy(first, parameters, sizeof first);
    REQUIRE(elisa_group_broadcast(rank, sockets, size, 0, (uint8_t *)first, sizeof first, message, sizeof message));
    REQUIRE(memcmp(first, parameters, sizeof first) == 0);
}

/* What a network's blocks go on from, as the arrays of a learner. */
static double *kept(Network *one, uint64_t *progress, size_t *count) {
    *count = (size_t)(device == 0 ? elisa_learn_block_learning_values(one->learning) : elisa_learn_device_network_learning_values(one->copy));
    double *values = calloc(*count, sizeof *values);
    REQUIRE(values != NULL);
    REQUIRE((device == 0 ? elisa_learn_block_learning_read(one->learning, progress, PROGRESS, values, *count)
                         : elisa_learn_device_network_learning_read(one->copy, progress, PROGRESS, values, *count, message, sizeof message)) == 0);
    return values;
}

/* Fill a new network from the file. */
static Network resumed(Case *given) {
    Network one = own(given->moments);
    ElisaBlockSeat place = seat();
    uint64_t progress[PROGRESS] = {0}, found[4];
    REQUIRE(elisa_blocks_saved(path, found, 4, &place, message, sizeof message) == 0);
    REQUIRE(found[0] == 2 && found[1] == BATCH && found[2] == given->moments && (found[3] > 0) == (given->plan.curvature != 0));
    const size_t count = (size_t)elisa_learn_blocks_values(one.counts, COUNTS, 1, &given->plan);
    double *values = calloc(count, sizeof *values);
    REQUIRE(values != NULL);
    REQUIRE(elisa_blocks_go_on(&place, &one.range, one.counts, COUNTS, one.cells, one.cell_count, progress, PROGRESS, values, count,
                               path, message, sizeof message) == 0);
    if (device == 0) {
        REQUIRE(elisa_learn_block_learning_write(one.learning, one.counts, COUNTS, one.cells, one.cell_count, progress, PROGRESS, values,
                                                 count) == 0);
    } else {
        uint64_t lent[4];
        REQUIRE(elisa_learn_network_lend(one.network, lent, 4) == 0);
        memcpy((void *)(uintptr_t)lent[0], one.counts, sizeof one.counts);
        memcpy((void *)(uintptr_t)lent[2], one.cells, one.cell_count * sizeof *one.cells);
        REQUIRE(elisa_learn_device_network_send(one.copy, message, sizeof message) == 0);
        REQUIRE(elisa_learn_device_network_learning_write(one.copy, progress, PROGRESS, values, count, message, sizeof message) == 0);
    }
    free(values);
    return one;
}

/* The processes learn as one does that has the whole batch, all the same, and go on from a file as if they had not stopped. */
static void learned_together(Case *given) {
    double loss, whole_loss, after, again;
    float parameters[PARAMETERS], expected[PARAMETERS];
    Network whole = made(given->moments, 0, BATCH), part = own(given->moments);
    for (int pass = 0; pass < 2; pass++) {
        REQUIRE(taught(&whole, given, 1, &whole_loss, NULL, NULL) == 0 && taught(&part, given, 0, &loss, NULL, NULL) == 0);
        REQUIRE(fabs(whole_loss - loss) <= 1e-4 * whole_loss);
    }
    learned(&part, parameters);
    learned(&whole, expected);
    same_everywhere(parameters);
    for (int place = 0; place < PARAMETERS; place++) REQUIRE(fabsf(parameters[place] - expected[place]) < 1e-4f);
    ElisaBlockSeat place = seat();
    uint64_t progress[PROGRESS];
    size_t count;
    double *values = kept(&part, progress, &count);
    REQUIRE(elisa_blocks_keep(&place, &part.range, part.counts, COUNTS, part.cells, part.cell_count, progress, PROGRESS, values, count,
                              given->plan.invert_every, path, message, sizeof message) == 0);
    free(values);
    Network other = resumed(given);
    REQUIRE(taught(&part, given, 0, &after, NULL, NULL) == 0 && taught(&other, given, 0, &again, NULL, NULL) == 0 && after == again);
    REQUIRE(memcmp(part.counts, other.counts, sizeof part.counts) == 0);
    REQUIRE(memcmp(part.cells, other.cells, part.cell_count * sizeof *part.cells) == 0);
    released(&whole);
    released(&part);
    released(&other);
}

/* Half of every gradient at one rate moves the network as the whole at half the rate. */
static void watched(void) {
    Case plain = cases[0], slower = cases[0];
    slower.rule.eta /= 2;
    Watch halves = {.gives_up_at = BLOCKS, .share = 0.5f}, gives_up = {.gives_up_at = 2, .share = 1}, spoils = {.gives_up_at = BLOCKS, .share = NAN};
    Network halved = own(0), slow = own(0), left = own(0);
    double loss, expected;
    REQUIRE(taught(&halved, &plain, 0, &loss, &halves, NULL) == 0 && taught(&slow, &slower, 0, &expected, NULL, NULL) == 0);
    REQUIRE(loss == expected && memcmp(halved.cells, slow.cells, slow.cell_count * sizeof *slow.cells) == 0 && halves.seen[0] == BLOCKS);
    /* One gives up, and the others hear of it. */
    REQUIRE(taught(&left, &plain, 0, &loss, rank == 0 ? &gives_up : NULL, NULL) == (rank == 0 ? CANCELLED : PARTED));
    const int32_t status = taught(&slow, &plain, 0, &loss, rank == 0 ? &spoils : NULL, NULL);
    REQUIRE(status == (rank == 0 ? DIVERGED : PARTED) || status == DIVERGED);
    released(&halved);
    released(&slow);
    released(&left);
}

/* A training ends for all alike, and the group can take the next. */
static void ended_together(void) {
    Case plain = cases[0], faster = cases[0], wrong = cases[0];
    faster.rule.eta *= 2, wrong.rule.tau_m = -1;
    Network one = own(0);
    ElisaBlockSeat place = seat();
    uint64_t context = 0, before = one.counts[2];
    double loss, rate = 0;
    uint32_t flag = rank == size - 1;
    REQUIRE(taught(&one, &plain, 0, &loss, NULL, &flag) == CANCELLED && one.counts[2] == before);
    if (size > 1) {
        REQUIRE(taught(&one, rank == 1 ? &faster : &plain, 0, &loss, NULL, NULL) == PARTED && message[0] != 0);
        /* One that has nothing to train still takes part, and one that Elisa Learn refuses tells the others as it leaves. */
        ElisaLearnBlockDetails nothing = {0};
        const int32_t status = rank == 1 ? elisa_blocks_join(&place, held_on, NULL, 0, &plain.rule, &plain.plan, &nothing, 0, &rate, 1, 0,
                                                             NULL, &context, 1, message, sizeof message)
                                         : taught(&one, &plain, 0, &loss, NULL, NULL);
        REQUIRE(status == (rank == 1 ? SHAPE : PARTED) && context == 0);
    }
    /* Copies on the processor and on a GPU would drift apart. */
    const uint32_t true_place = held_on;
    if (rank == 1) held_on = 3 - held_on;
    REQUIRE(taught(&one, &plain, 0, &loss, NULL, NULL) == (size > 1 ? PARTED : 0));
    REQUIRE(size == 1 || strstr((char *)message, "on the processor or every one on a GPU") != NULL);
    held_on = 3;
    REQUIRE(taught(&one, &plain, 0, &loss, NULL, NULL) == SHAPE);
    held_on = true_place;
    const int32_t refused = taught(&one, &wrong, 0, &loss, NULL, NULL);
    REQUIRE(refused == SETTING || refused == PARTED);
    REQUIRE(taught(&one, &plain, 0, &loss, NULL, NULL) == 0);
    REQUIRE(elisa_blocks_leave(0, 0) == SHAPE && elisa_blocks_ends(NULL, 0) != 0);
    REQUIRE(elisa_blocks_paused(NULL, 0, 0, 1, NULL, 0, &loss, 1) != 0);
    float none[1];
    REQUIRE(elisa_blocks_frames(inputs, STEPS * BATCH * INPUTS, INPUTS, &one.range, none, 1) == SHAPE);
    REQUIRE(elisa_blocks_frames(inputs, 7, INPUTS, &one.range, none, 1) == SHAPE);
    released(&one);
}

/* A network for the whole batch is cut into the processes' samples and put together again. All must have the same one. */
static void cut(void) {
    Network whole = made(1, 0, BATCH), part = own(1), again = made(1, 0, BATCH);
    ElisaBlockSeat place = seat();
    for (size_t index = 0; index < whole.cell_count; index++) whole.cells[index] = (float)index;
    memset(again.cells, 0, again.cell_count * sizeof *again.cells);
    whole.counts[2] = 9;
    REQUIRE(elisa_blocks_divide(&place, held_on, whole.counts, COUNTS, whole.cells, whole.cell_count, part.counts, COUNTS, part.cells,
                                part.cell_count, message, sizeof message) == 0);
    uint64_t here[2], there[2];
    REQUIRE(elisa_learn_network_place(part.counts, COUNTS, 0, 2, here, 2) == 0 && elisa_learn_network_place(whole.counts, COUNTS, 0, 2, there, 2) == 0);
    REQUIRE(here[1] == part.samples * HIDDEN && part.cells[here[0]] == (float)(there[0] + part.range.first * HIDDEN));
    REQUIRE(elisa_blocks_whole(&place, &part.range, part.counts, COUNTS, part.cells, part.cell_count, again.counts, COUNTS, again.cells,
                               again.cell_count, message, sizeof message) == 0);
    REQUIRE(memcmp(again.counts, whole.counts, sizeof whole.counts) == 0);
    REQUIRE(memcmp(again.cells, whole.cells, whole.cell_count * sizeof *whole.cells) == 0);
    if (rank == 1) whole.cells[0] = 1;
    REQUIRE(elisa_blocks_divide(&place, held_on, whole.counts, COUNTS, whole.cells, whole.cell_count, part.counts, COUNTS, part.cells,
                                part.cell_count, message, sizeof message) == (size > 1 ? SETTING : 0));
    REQUIRE(size == 1 || strstr((char *)message, "rank 1 differs from rank 0") != NULL);
    /* One whose arrays do not fit tells the others. */
    const int32_t status = elisa_blocks_whole(&place, &part.range, part.counts, COUNTS, part.cells, part.cell_count, again.counts, COUNTS,
                                              again.cells, again.cell_count - (rank == 0), message, sizeof message);
    REQUIRE(status == (rank == 0 ? SHAPE : PARTED));
    released(&whole);
    released(&part);
    released(&again);
}

/* Begin a part that the library keeps, from the network for the whole batch, where this process trains. */
static uint64_t part_of(Network *whole) {
    ElisaBlockSeat place = seat();
    uint64_t number = 0;
    REQUIRE(elisa_shared_network_open(&place, whole->counts, COUNTS, whole->cells, whole->cell_count, &number, 1, message, sizeof message) == 0);
    if (device != 0) REQUIRE(elisa_shared_network_to_device(number, device, message, sizeof message) == 0);
    return number;
}

/* The part's cells, whose counts are those of ONE. */
static const float *cells_of(uint64_t number, Network *one) {
    uint64_t lent[4];
    ElisaLearnSampleRange range;
    REQUIRE(elisa_shared_network_lend(number, lent, 4, &range, message, sizeof message) == 0);
    REQUIRE(lent[1] == COUNTS && lent[3] == one->cell_count && range.first == one->range.first && range.whole == BATCH);
    REQUIRE(memcmp((const void *)(uintptr_t)lent[0], one->counts, sizeof one->counts) == 0);
    return (const float *)(uintptr_t)lent[2];
}

/* Whether the part has learned what a network has. Elisa Learn's library may fuse a product and a sum, which this one does not. */
static int near_to(uint64_t number, Network *one) {
    const float *cells = cells_of(number, one);
    for (size_t place = 0; place < one->cell_count; place++) {
        if (!(fabsf(cells[place] - one->cells[place]) < 1e-3f)) return 0;
    }
    return 1;
}

/* A part that the library keeps learns as the one whose blocks this program adds up itself. */
static void kept_by_the_library(Case *given) {
    Network whole = made(given->moments, 0, BATCH), part = own(given->moments), together = made(given->moments, 0, BATCH);
    ElisaBlockSeat place = seat();
    ElisaLearnBlockDetails details = {0};
    ElisaLearnNetworkTrial trial = {0};
    Watch sees = {.gives_up_at = BLOCKS, .share = 1};
    ElisaBlockWatcher watcher = {.context = &sees, .paused = looked};
    const uint64_t number = part_of(&whole), other = part_of(&whole);
    const size_t in = (size_t)(STEPS * part.samples * INPUTS), out = (size_t)(STEPS * part.samples * OUTPUTS);
    float *own_inputs = calloc(in, sizeof *own_inputs), *own_targets = calloc(out, sizeof *own_targets);
    REQUIRE(own_inputs != NULL && own_targets != NULL);
    REQUIRE(elisa_blocks_frames(inputs, STEPS * BATCH * INPUTS, INPUTS, &part.range, own_inputs, in) == 0);
    REQUIRE(elisa_blocks_frames(targets, STEPS * BATCH * OUTPUTS, OUTPUTS, &part.range, own_targets, out) == 0);
    double loss, expected, before, after, again;
    REQUIRE(elisa_shared_network_judge(number, &place, &given->rule, &trial, own_inputs, in, own_targets, out, &before, message, sizeof message) == 0);
    for (int pass = 0; pass < 2; pass++) {
        REQUIRE(taught(&part, given, 0, &expected, NULL, NULL) == 0);
        REQUIRE(elisa_shared_network_train(number, &place, &given->rule, &given->plan, &details, &given->rule.eta, 1, own_inputs, in, own_targets,
                                           out, &loss, 1, pass == 0 ? &watcher : NULL, NULL, message, sizeof message) == 0);
        REQUIRE(fabs(loss - expected) <= 1e-4 * expected && near_to(number, &part));
    }
    REQUIRE(sees.seen[0] == BLOCKS);
    REQUIRE(elisa_shared_network_judge(number, &place, &given->rule, &trial, own_inputs, in, own_targets, out, &after, message, sizeof message) == 0);
    REQUIRE(after < before);
    /* Another part goes on from the file, and both end in the same bits. */
    REQUIRE(elisa_shared_network_keep(number, &place, path, message, sizeof message) == 0);
    REQUIRE(elisa_shared_network_go_on(other, &place, path, message, sizeof message) == 0);
    REQUIRE(taught(&part, given, 0, &expected, NULL, NULL) == 0);
    REQUIRE(elisa_shared_network_train(number, &place, &given->rule, &given->plan, &details, &given->rule.eta, 1, own_inputs, in, own_targets, out,
                                       &loss, 1, NULL, NULL, message, sizeof message) == 0);
    REQUIRE(elisa_shared_network_train(other, &place, &given->rule, &given->plan, &details, &given->rule.eta, 1, own_inputs, in, own_targets, out,
                                       &again, 1, NULL, NULL, message, sizeof message) == 0);
    const size_t bytes = part.cell_count * sizeof *part.cells;
    REQUIRE(loss == again && near_to(other, &part) && memcmp(cells_of(number, &part), cells_of(other, &part), bytes) == 0);
    REQUIRE(elisa_shared_network_whole(other, &place, together.counts, COUNTS, together.cells, together.cell_count, message, sizeof message) == 0);
    REQUIRE(together.cells[0] == cells_of(other, &part)[0] && together.counts[0] == BATCH && together.counts[2] == part.counts[2]);
    REQUIRE(elisa_shared_network_to_processor(other, message, sizeof message) == 0);
    REQUIRE(memcmp(cells_of(number, &part), cells_of(other, &part), bytes) == 0);
    REQUIRE(elisa_shared_network_scale(other, 0, 0.5, message, sizeof message) == 0 && elisa_shared_network_rest(other, message, sizeof message) == 0);
    REQUIRE(memcmp(cells_of(number, &part), cells_of(other, &part), bytes) != 0);
    REQUIRE(elisa_shared_network_scale(other, 0, -1, message, sizeof message) == SETTING);
    REQUIRE(elisa_shared_network_scale(other, 2, 1, message, sizeof message) == SHAPE);
    REQUIRE(elisa_shared_network_to_device(other, 0, message, sizeof message) == SHAPE);
    REQUIRE(elisa_shared_network_rest(0, message, sizeof message) == SHAPE);
    REQUIRE(elisa_shared_network_close(number) == 0 && elisa_shared_network_close(other) == 0 && elisa_shared_network_close(0) == 0);
    /* Processes that bring different networks all hear of it. */
    uint64_t refused = 0;
    if (rank == 1) whole.cells[0] += 1;
    if (size > 1) {
        REQUIRE(elisa_shared_network_open(&place, whole.counts, COUNTS, whole.cells, whole.cell_count, &refused, 1, message, sizeof message) == SETTING);
        REQUIRE(refused == 0 && strstr((char *)message, "rank 1 differs from rank 0") != NULL);
    }
    free(own_inputs);
    free(own_targets);
    released(&whole);
    released(&part);
    released(&together);
}

static void tested(void) {
    cut();
    for (size_t place = 0; place < CASES; place++) {
        learned_together(&cases[place]);
        kept_by_the_library(&cases[place]);
    }
    watched();
    ended_together();
}

int main(int count, char **arguments) {
    uint64_t places[MOST];
    const char *address = getenv("MASTER_ADDR");
    rank = (uint32_t)atoi(getenv("RANK"));
    size = (uint32_t)atoi(getenv("WORLD_SIZE"));
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)sin(0.7 * (double)index);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)(0.5 * sin(0.3 * (double)index));
    REQUIRE(size <= MOST && elisa_group_connect(rank, (const uint8_t *)address, strlen(address), (uint16_t)atoi(getenv("MASTER_PORT")),
                                                NULL, 0, 20, sockets, size, ring, 2, places, size, message, sizeof message));
    tested();
    if (count > 2 && arguments[1][0] != 0) {
        REQUIRE(elisa_learn_device_open(arguments[1], arguments[2], &device, 1, message, sizeof message) == 0);
        held_on = 2;
        tested();
        elisa_learn_device_close(device);
    }
    if (rank == 0) printf("partners_consumer: %u trained on the processor%s%s\n", size, device == 0 ? "" : " and on ", device == 0 ? "" : arguments[1]);
    elisa_group_close(sockets, size);
    elisa_group_close(ring, 2);
    if (rank == 0) unlink(path);
    return 0;
}
