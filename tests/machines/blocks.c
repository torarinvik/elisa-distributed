/* One machine of a group that trains one network over blocks. The machines of this test have no GPU, so this program
   lends the library a device of its own, which computes on the processor: a network of plain layers without a memory,
   trained by gradient descent. What it learns is of no interest, but every sum, step and checkpoint goes the way that
   a GPU's would.

   blocks train PATH          train, save to PATH, go on, and go on again from PATH
   blocks resume PATH         go on from a PATH that another number of machines may have written */
#include "elisa_blocks.h"
#include "elisa_learn_networks.h"
#include "machine.h"

enum { BATCH = 24, INPUTS = 3, HIDDEN = 96, OUTPUTS = 2, STEPS = 40, LENGTH = 5, BLOCKS = STEPS / LENGTH, LAYERS = 3,
       COUNTS = 15, LAYER_WORDS = 32, WORDS = LAYER_WORDS * LAYERS, ROOM = 1 << 16, GRADIENT = 16, STEP = 32 };

static float inputs[2 * STEPS * BATCH * INPUTS], targets[2 * STEPS * BATCH * OUTPUTS];

/* The device: a network's state, and what its last block left. */
typedef struct {
    float *state, blocks[ROOM];
    size_t numbers;
} Device;

static float bent(float value) { return value / (1 + fabsf(value)); }

/* Adds the gradient of one sample's squared error to GRADIENT, and returns the error. */
static double sample(const float *state, const uint32_t *layers, const float *given, const float *wanted, double *gradient) {
    static float rates[LAYERS + 1][HIDDEN], credits[LAYERS + 1][HIDDEN];
    double error = 0;
    memcpy(rates[0], given, INPUTS * sizeof(float));
    for (int index = 0; index < LAYERS; index++) {
        const uint32_t *layer = layers + index * LAYER_WORDS;
        for (uint32_t row = 0; row < layer[1]; row++) {
            float total = state[layer[3] + row];
            for (uint32_t column = 0; column < layer[0]; column++) total += state[layer[2] + row * layer[0] + column] * rates[index][column];
            rates[index + 1][row] = index + 1 < LAYERS ? bent(total) : total;
        }
    }
    for (int output = 0; output < OUTPUTS; output++) {
        credits[LAYERS][output] = rates[LAYERS][output] - wanted[output];
        error += 0.5 * credits[LAYERS][output] * credits[LAYERS][output];
    }
    size_t start = 0;
    for (int index = 0; index < LAYERS; index++) start += layers[index * LAYER_WORDS + 1] * (layers[index * LAYER_WORDS] + 1);
    for (int index = LAYERS - 1; index >= 0; index--) {
        const uint32_t *layer = layers + index * LAYER_WORDS;
        start -= layer[1] * (layer[0] + 1);
        memset(credits[index], 0, sizeof credits[index]);
        for (uint32_t row = 0; row < layer[1]; row++) {
            float credit = credits[index + 1][row], slope = 1 - fabsf(rates[index + 1][row]);
            if (index + 1 < LAYERS) credit *= slope * slope;
            for (uint32_t column = 0; column < layer[0]; column++) {
                gradient[start + row * layer[0] + column] += credit * rates[index][column];
                credits[index][column] += credit * state[layer[2] + row * layer[0] + column];
            }
            gradient[start + (size_t)layer[1] * layer[0] + row] += credit;
        }
    }
    return error;
}

static int32_t run_blocks(uintptr_t trainer, const uint32_t *layers, uint32_t layer_count, uint32_t networks, const float *given,
                          const float *wanted, uint32_t samples, uint32_t steps, float dt, float tau_m, float tau_r, float eta,
                          float weight_keep, const uint32_t *plan, float *loss, uintptr_t unused, uint32_t *taken,
                          uint8_t *text, size_t text_room) {
    Device *device = (Device *)trainer;
    static double gradient[ROOM];
    size_t next = 0;
    double error = 0;
    (void)networks, (void)dt, (void)tau_m, (void)tau_r, (void)weight_keep, (void)unused, (void)text, (void)text_room;
    if (plan[1] & GRADIENT) {
        memset(gradient, 0, sizeof gradient);
        for (uint32_t row = 0; row < steps * samples; row++)
            error += sample(device->state, layers, given + row * INPUTS, wanted + row * OUTPUTS, gradient);
        for (size_t index = 0; index < ROOM; index++) device->blocks[index] = (float)(gradient[index] / samples);
        *loss = (float)(error / (steps * samples));
    }
    for (uint32_t index = 0; plan[1] & STEP && index < layer_count; index++) {
        const uint32_t *layer = layers + index * LAYER_WORDS;
        for (uint32_t weight = 0; weight < layer[1] * (layer[0] + 1); weight++)
            device->state[layer[2] + weight] -= eta * device->blocks[next++];
    }
    *taken = steps;
    return 1;
}

static int32_t read_blocks(uintptr_t trainer, float *values, size_t count, uint32_t first, uint8_t *text, size_t room) {
    (void)text, (void)room;
    if (first + count > ROOM) return 0;
    memcpy(values, ((Device *)trainer)->blocks + first, count * sizeof *values);
    return 1;
}

static int32_t write_blocks(uintptr_t trainer, const float *values, size_t count, uint32_t first, uint8_t *text, size_t room) {
    (void)text, (void)room;
    if (first + count > ROOM) return 0;
    memcpy(((Device *)trainer)->blocks + first, values, count * sizeof *values);
    return 1;
}

static int32_t read_state(uintptr_t trainer, float *values, size_t count, uint8_t *text, size_t room) {
    (void)text, (void)room;
    memcpy(values, ((Device *)trainer)->state, count * sizeof *values);
    return count == ((Device *)trainer)->numbers;
}

static int32_t write_state(uintptr_t trainer, const float *values, size_t count, uint32_t first, uint8_t *text, size_t room) {
    (void)text, (void)room;
    memcpy(((Device *)trainer)->state + first, values, count * sizeof *values);
    return first + count == ((Device *)trainer)->numbers;
}

typedef struct {
    ElisaBlockDevice device;
    ElisaBlockPlan plan;
    ElisaBlockSeat seat;
    ElisaBlockProgress progress;
    uint32_t layers[WORDS];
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
    Device *device = calloc(1, sizeof *device);
    REQUIRE(device != NULL);
    device->numbers = elisa_blocks_state_size(counts, COUNTS, samples);
    device->state = calloc(device->numbers, sizeof(float));
    REQUIRE(device->state != NULL && elisa_blocks_share(counts, COUNTS, cells, cell_count, rank * samples, samples, part.layers,
                                                        WORDS, device->state, device->numbers) == 0);
    part.device = (ElisaBlockDevice){.trainer = (uintptr_t)device, .run_blocks = (uintptr_t)run_blocks,
                                     .read_blocks = (uintptr_t)read_blocks, .write_blocks = (uintptr_t)write_blocks,
                                     .read_state = (uintptr_t)read_state, .write_state = (uintptr_t)write_state};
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

/* How far the weights on this machine's device are from those on rank 0's. */
static double strayed(Part *part) {
    static float own[ROOM], first[ROOM];
    const float *state = ((Device *)part->device.trainer)->state;
    size_t count = 0;
    for (const uint32_t *layer = part->layers; layer < part->layers + WORDS; layer += LAYER_WORDS)
        for (uint32_t weight = 0; weight < layer[1] * (layer[0] + 1); weight++) own[count++] = state[layer[2] + weight];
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
