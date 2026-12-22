/* One machine of a group that trains one network over blocks on its processor, through the trainer of Elisa Learn's
   library, which needs no GPU.

   blocks train PATH          train, save to PATH, go on, and go on again from PATH
   blocks resume PATH         go on from a PATH that another number of machines may have written */
#include "elisa_blocks.h"
#include "elisa_learn_networks.h"
#include "machine.h"

enum { BATCH = 24, INPUTS = 3, HIDDEN = 96, OUTPUTS = 2, STEPS = 40, LENGTH = 5, BLOCKS = STEPS / LENGTH, LAYERS = 3,
       COUNTS = 15, LAYER_WORDS = 32, WORDS = LAYER_WORDS * LAYERS, ROOM = 1 << 16 };

static float inputs[2 * STEPS * BATCH * INPUTS], targets[2 * STEPS * BATCH * OUTPUTS];

typedef struct {
    ElisaBlockDevice device;
    ElisaBlockPlan plan;
    ElisaBlockSeat seat;
    ElisaBlockProgress progress;
    uint32_t layers[WORDS];
    size_t numbers;
} Part;

static void described(uint64_t *counts, float **cells, size_t *size) {
    uint64_t widths[] = {INPUTS, HIDDEN, HIDDEN, OUTPUTS}, activations[] = {1, 1, 0}, extras[] = {0, 0, 0};
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 4, activations, 3, extras, 3, 0) == 0);
    *size = elisa_learn_network_cells(counts, COUNTS);
    *cells = calloc(*size, sizeof **cells);
    REQUIRE(*cells != NULL && elisa_learn_network_begin(counts, COUNTS, *cells, *size, 7) == 0);
}

/* The samples of RANK out of a network that every machine builds alike. */
static Part placed(uint32_t rank, uint32_t size, int32_t *sockets) {
    uint32_t samples = BATCH / size;
    Part part = {.plan = {.steps = STEPS, .length = LENGTH, .batch = BATCH, .first_sample = rank * samples, .samples = samples},
                 .seat = {.sockets = sockets, .size = size, .ring = machine.ring, .rank = rank, .timeout = machine.timeout},
                 .progress = {.damping = 0.1}};
    uint64_t counts[COUNTS];
    float *cells;
    size_t cell_count;
    described(counts, &cells, &cell_count);
    part.numbers = elisa_blocks_state_size(counts, COUNTS, samples);
    float *state = calloc(part.numbers, sizeof *state);
    REQUIRE(state != NULL && elisa_blocks_share(counts, COUNTS, cells, cell_count, rank * samples, samples, part.layers, WORDS,
                                                state, part.numbers) == 0);
    part.device = (ElisaBlockDevice){
        .trainer = elisa_learn_processor_create(state, part.numbers, 1, machine.message, MESSAGE_BYTES),
        .run_blocks = (uintptr_t)elisa_learn_processor_run_blocks, .read_blocks = (uintptr_t)elisa_learn_processor_read_blocks,
        .write_blocks = (uintptr_t)elisa_learn_processor_write_blocks, .read_state = (uintptr_t)elisa_learn_processor_read,
        .write_state = (uintptr_t)elisa_learn_processor_write, .newton = (uintptr_t)elisa_learn_processor_newton,
        .read_curvature = (uintptr_t)elisa_learn_processor_read_curvature,
        .write_curvature = (uintptr_t)elisa_learn_processor_write_curvature,
        .invert_curvature = (uintptr_t)elisa_learn_processor_invert_curvature};
    REQUIRE(part.device.trainer != 0);
    free(state);
    free(cells);
    return part;
}

static void trained(Part *part, uint32_t first, double *losses) {
    ElisaBlockRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3, .eta = 0.02, .forgetting = 0.99, .whiten_cut = 0.1};
    ElisaBlockCurvature none = {0};
    double mean;
    REQUIRE(elisa_blocks_train(&part->device, part->layers, WORDS, &part->plan, &rule, &none, &part->progress,
                               inputs + first * BATCH * INPUTS, STEPS * BATCH * INPUTS, targets + first * BATCH * OUTPUTS,
                               STEPS * BATCH * OUTPUTS, losses, BLOCKS, &mean, NULL, &part->seat, machine.message,
                               MESSAGE_BYTES) == 0);
}

/* How far the weights on this machine are from those on rank 0's. */
static double strayed(Part *part) {
    static float own[ROOM], first[ROOM];
    float *state = calloc(part->numbers, sizeof *state);
    size_t count = 0;
    REQUIRE(state != NULL && elisa_learn_processor_read(part->device.trainer, state, part->numbers, machine.message, MESSAGE_BYTES));
    for (const uint32_t *layer = part->layers; layer < part->layers + WORDS; layer += LAYER_WORDS)
        for (uint32_t weight = 0; weight < layer[1] * (layer[0] + 1); weight++) own[count++] = state[layer[2] + weight];
    free(state);
    memcpy(first, own, sizeof first);
    REQUIRE(elisa_group_broadcast(machine.rank, machine.sockets, machine.size, 0, (uint8_t *)first, count * sizeof *first,
                                  machine.message, MESSAGE_BYTES));
    double distance = FURTHEST(own, first, count);
    REQUIRE(MIXED || distance == 0);
    return distance;
}

static uint64_t collected(Part *part) {
    uint64_t counts[COUNTS];
    float *cells;
    size_t size;
    described(counts, &cells, &size);
    REQUIRE(elisa_blocks_collect(&part->device, part->layers, WORDS, &part->plan, counts, COUNTS, cells, size, &part->progress,
                                 &part->seat, machine.message, MESSAGE_BYTES) == 0);
    uint64_t name = named(NAMELESS, cells, size * sizeof *cells);
    free(cells);
    return name;
}

static void alike(const double *one, const double *other) {
    for (int block = 0; block < BLOCKS; block++) REQUIRE(fabs(one[block] - other[block]) <= 1e-4 * one[block]);
}

int main(int count, char **arguments) {
    int32_t nobody[1] = {-1};
    double whole[BLOCKS], shared[BLOCKS], after[BLOCKS], again[BLOCKS];
    if (count != 3) return 2;
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)((index * index * 37 % 1009) / 504.5 - 1);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = 0.5f * inputs[index / OUTPUTS * INPUTS + index % OUTPUTS];
    joined();
    Part one = placed(0, 1, nobody), part = placed(machine.rank, machine.size, machine.sockets);
    trained(&one, 0, whole);
    if (strcmp(arguments[1], "train") == 0) {
        trained(&part, 0, shared);
        alike(whole, shared);
        REQUIRE(shared[BLOCKS - 1] < 0.9 * shared[0]);
        REQUIRE(elisa_blocks_save(&part.device, part.layers, WORDS, &part.plan, &part.progress, arguments[2], &part.seat,
                                  machine.message, MESSAGE_BYTES) == 0);
        trained(&part, STEPS, after);
    }
    Part other = placed(machine.rank, machine.size, machine.sockets);
    REQUIRE(elisa_blocks_resume(&other.device, other.layers, WORDS, &other.plan, &other.progress, arguments[2], &other.seat,
                                machine.message, MESSAGE_BYTES) == 0);
    REQUIRE(other.progress.steps == STEPS);
    trained(&other, STEPS, again);
    trained(&one, STEPS, whole);
    alike(whole, again);
    double distance = strayed(&other);
    uint64_t name = collected(&other);
    if (strcmp(arguments[1], "train") == 0)
        REQUIRE((collected(&part) == name && memcmp(after, again, sizeof after) == 0) || MIXED);
    printf("rank %u: blocks %016llx, furthest from the copy of rank 0 %.1e\n", machine.rank,
           (unsigned long long)named(name, again, sizeof again), distance);
    left();
    return 0;
}
