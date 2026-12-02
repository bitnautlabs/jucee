#include "ds4_core_rows_follow.h"

#include <stdio.h>
#include <string.h>

static int64_t follow_min(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t follow_max(int64_t a, int64_t b) { return a > b ? a : b; }

static bool follow_targets(uint32_t world, uint32_t total, const uint64_t *speed, uint32_t *target) {
    uint64_t scaled[DS4_ROWS_PLAN_RANKS], rest[DS4_ROWS_PLAN_RANKS], sum = 0;
    for (uint32_t r = 0; r < world; r++) {
        scaled[r] = speed[r];
        sum += scaled[r];
    }
    while (sum >> DS4_ROWS_FOLLOW_SPEED_BITS) {
        sum = 0;
        for (uint32_t r = 0; r < world; r++) {
            scaled[r] >>= 1;
            sum += scaled[r];
        }
    }
    if (!sum) return false;
    uint32_t given = 0;
    for (uint32_t r = 0; r < world; r++) {
        const uint64_t share = (uint64_t)total * scaled[r];
        target[r] = (uint32_t)(share / sum);
        rest[r] = share % sum;
        given += target[r];
    }
    for (; given < total; given++) {
        uint32_t most = 0;
        for (uint32_t r = 1; r < world; r++) if (rest[r] > rest[most]) most = r;
        target[most]++;
        rest[most] = 0;
    }
    return true;
}

static bool follow_cuts(uint32_t world, uint32_t total, const uint32_t *held, const uint32_t *target, int64_t step,
                        int64_t dead_band, const uint32_t *need, const uint32_t *low, const uint32_t *high,
                        uint32_t *out) {
    int64_t needed_from[DS4_ROWS_PLAN_RANKS + 1] = {0}, sum = 0;
    for (uint32_t r = world; r-- > 0;) needed_from[r] = needed_from[r + 1u] + need[r];
    for (uint32_t r = 0; r < world; r++) sum += held[r];
    if (sum != (int64_t)total) return false;
    int64_t cut = 0, aim = 0, moved = 0;
    for (uint32_t k = 1; k < world; k++) {
        const int64_t kept = held[k - 1u];
        cut += kept;
        aim += target[k - 1u];
        int64_t lowest = moved + need[k - 1u], highest = (int64_t)total - needed_from[k];
        lowest = follow_max(lowest, follow_max(low[k], moved + kept - step));
        highest = follow_min(highest, follow_min(high[k], moved + kept + step));
        highest = follow_min(highest, cut + held[k] - need[k]);
        if (cut < lowest || cut > highest) return false;
        int64_t want = cut;
        if (aim - cut > dead_band) want = cut + follow_min(aim - cut, step);
        else if (cut - aim > dead_band) want = cut - follow_min(cut - aim, step);
        want = follow_max(lowest, follow_min(highest, want));
        out[k - 1u] = (uint32_t)(want - moved);
        moved = want;
    }
    out[world - 1u] = (uint32_t)((int64_t)total - moved);
    return true;
}

static void follow_costs(uint32_t world, const ds4_tp_rows_figures *f, ds4_rows_costs *costs) {
    for (uint32_t r = 0; r < world; r++) {
        const uint64_t rows_a_layer = f[r].layers ? f[r].own_row_layers / f[r].layers : 0u;
        if (rows_a_layer)
            costs->row_ns[r] = ((uint64_t)f[r].handoff_us + f[r].stages_us) * 1000u / rows_a_layer;
        if (f[r].experts) costs->expert_ns[r] = (uint64_t)f[r].experts_us * 1000u / f[r].experts;
    }
}

static bool follow_rows(const ds4_rows_plan *held, const ds4_tp_rows_figures *f, const ds4_rows_limits *l,
                        ds4_rows_plan *next) {
    uint64_t speed[DS4_ROWS_PLAN_RANKS];
    uint32_t have[DS4_ROWS_PLAN_RANKS], aim[DS4_ROWS_PLAN_RANKS], need[DS4_ROWS_PLAN_RANKS];
    uint32_t low[DS4_ROWS_PLAN_RANKS] = {0}, high[DS4_ROWS_PLAN_RANKS], out[DS4_ROWS_PLAN_RANKS];
    for (uint32_t r = 0; r < l->world; r++) {
        const uint64_t rows_a_layer = f[r].own_row_layers / f[r].layers;
        const uint64_t us = (uint64_t)f[r].handoff_us + f[r].stages_us;
        if (!rows_a_layer) return false;
        speed[r] = (rows_a_layer << DS4_ROWS_FOLLOW_ROWS_SPEED_SHIFT) / (us ? us : 1u);
        have[r] = held->weight[r];
        const uint64_t floor_weight =
            ((uint64_t)l->floor_rows[r] * DS4_ROWS_PLAN_WEIGHTS + f[r].total_rows - 1u) / f[r].total_rows;
        need[r] = floor_weight > DS4_ROWS_PLAN_WEIGHTS ? DS4_ROWS_PLAN_WEIGHTS + 1u :
            floor_weight ? (uint32_t)floor_weight : 1u;
        high[r] = DS4_ROWS_PLAN_WEIGHTS;
    }
    if (!follow_targets(l->world, DS4_ROWS_PLAN_WEIGHTS, speed, aim) ||
        !follow_cuts(l->world, DS4_ROWS_PLAN_WEIGHTS, have, aim, DS4_ROWS_FOLLOW_ROWS_STEP,
                     DS4_ROWS_FOLLOW_ROWS_DEAD_BAND, need, low, high, out)) return false;
    bool moved = false;
    for (uint32_t r = 0; r < l->world; r++) {
        if (out[r] != have[r]) moved = true;
        next->weight[r] = (uint8_t)out[r];
    }
    return moved;
}

static bool follow_experts(const ds4_rows_plan *held, const ds4_tp_rows_figures *f, const ds4_rows_limits *l,
                           ds4_rows_plan *next) {
    uint64_t speed[DS4_ROWS_PLAN_RANKS];
    uint32_t have[DS4_ROWS_PLAN_RANKS], aim[DS4_ROWS_PLAN_RANKS], need[DS4_ROWS_PLAN_RANKS];
    uint32_t low[DS4_ROWS_PLAN_RANKS] = {0}, high[DS4_ROWS_PLAN_RANKS] = {0}, out[DS4_ROWS_PLAN_RANKS];
    if (!l->n_expert || l->n_expert > UINT16_MAX) return false;
    for (uint32_t r = 0; r < l->world; r++) {
        const uint64_t rows_a_layer = f[r].total_row_layers / f[r].layers;
        if (!held->experts[r] || !f[r].experts || !rows_a_layer) return false;
        speed[r] = (((uint64_t)f[r].experts * rows_a_layer) << DS4_ROWS_FOLLOW_EXPERTS_SPEED_SHIFT) /
            (f[r].experts_us ? f[r].experts_us : 1u);
        have[r] = held->experts[r];
        need[r] = 1u;
        low[r] = l->window_first[r];
        if (r) high[r] = l->window_first[r - 1u] + l->window_count[r - 1u];
    }
    if (!follow_targets(l->world, l->n_expert, speed, aim) ||
        !follow_cuts(l->world, l->n_expert, have, aim, l->n_expert / DS4_ROWS_FOLLOW_EXPERTS_STEP_DIV,
                     l->n_expert / DS4_ROWS_FOLLOW_EXPERTS_DEAD_BAND_DIV, need, low, high, out)) return false;
    bool moved = false;
    for (uint32_t r = 0; r < l->world; r++) {
        if (out[r] != have[r]) moved = true;
        next->experts[r] = (uint16_t)out[r];
    }
    return moved;
}

void ds4_rows_plan_launch(uint32_t world, const uint32_t *weight, const uint32_t *experts, ds4_rows_plan *plan) {
    memset(plan, 0, sizeof(*plan));
    if (world < 2u || world > DS4_ROWS_PLAN_RANKS) return;
    uint64_t speed[DS4_ROWS_PLAN_RANKS];
    uint32_t share[DS4_ROWS_PLAN_RANKS];
    for (uint32_t r = 0; r < world; r++) speed[r] = weight[r];
    if (follow_targets(world, DS4_ROWS_PLAN_WEIGHTS, speed, share)) {
        for (uint32_t r = 0; r < world; r++) {
            if (share[r] || !weight[r]) continue;
            uint32_t most = 0;
            for (uint32_t q = 1; q < world; q++) if (share[q] > share[most]) most = q;
            share[most]--;
            share[r] = 1u;
        }
        for (uint32_t r = 0; r < world; r++) plan->weight[r] = (uint8_t)share[r];
    }
    bool fits = true;
    for (uint32_t r = 0; r < world; r++) if (experts[r] > UINT16_MAX) fits = false;
    for (uint32_t r = 0; r < world; r++) plan->experts[r] = fits ? (uint16_t)experts[r] : 0u;
}

bool ds4_rows_plan_next(const ds4_rows_plan *held, const ds4_tp_rows_figures *figures, const ds4_rows_limits *limits,
                        ds4_rows_plan *next, ds4_rows_costs *costs) {
    const uint32_t world = limits->world;
    *next = *held;
    memset(costs, 0, sizeof(*costs));
    if (world < 2u || world > DS4_ROWS_PLAN_RANKS) return false;
    follow_costs(world, figures, costs);
    for (uint32_t r = 0; r < world; r++) {
        const ds4_tp_rows_figures *f = &figures[r];
        if (f->chunk != figures[0].chunk || f->chunk < DS4_ROWS_FOLLOW_CHUNKS_BEFORE_A_PLAN ||
            f->layers < DS4_ROWS_FOLLOW_MIN_LAYERS || !f->total_rows || f->total_rows != figures[0].total_rows)
            return false;
    }
    const bool rows = follow_rows(held, figures, limits, next);
    const bool experts = follow_experts(held, figures, limits, next);
    if (rows || experts) next->epoch = held->epoch + 1u;
    return rows || experts;
}
bool ds4_tp_drop_due(uint64_t chunk_ns, uint32_t rows, uint64_t alone_row_ns, uint32_t alone_rows,
                     uint32_t line_permille, uint32_t *permille) {
    if (permille) *permille = 0;
    if (rows == 0 || alone_row_ns == 0 || alone_rows == 0 ||
        (uint64_t)rows * 4u < (uint64_t)alone_rows * 3u) return false;
    const __uint128_t scaled = (__uint128_t)chunk_ns * 1000u;
    const __uint128_t got = scaled / ((__uint128_t)rows * alone_row_ns);
    const uint32_t value = got >= UINT32_MAX ? UINT32_MAX : (uint32_t)got;
    if (permille) *permille = value;
    const uint32_t line = line_permille ? line_permille : DS4_TP_DROP_LINE_PERMILLE;
    return value >= line;
}

void ds4_rows_plan_weights_said(const ds4_rows_plan *plan, uint32_t world, char *out, size_t cap) {
    size_t at = 0;
    if (cap) out[0] = '\0';
    for (uint32_t r = 0; r < world && r < DS4_ROWS_PLAN_RANKS && at < cap; r++)
        at += (size_t)snprintf(out + at, cap - at, "%s%u", r ? "," : "", (unsigned)plan->weight[r]);
}

void ds4_rows_plan_experts_said(const ds4_rows_plan *plan, uint32_t world, char *out, size_t cap) {
    size_t at = 0;
    unsigned first = 0;
    if (cap) out[0] = '\0';
    for (uint32_t r = 0; r < world && r < DS4_ROWS_PLAN_RANKS && at < cap; r++) {
        at += (size_t)snprintf(out + at, cap - at, "%s%u+%u", r ? "," : "", first, (unsigned)plan->experts[r]);
        first += plan->experts[r];
    }
}

bool ds4_rows_carry_agrees(const ds4_rows_carry *by_rank, uint32_t world, uint32_t me, char *said, size_t cap) {
    const ds4_rows_carry *mine = &by_rank[me];
    for (uint32_t r = 0; r < world; r++) {
        const ds4_rows_carry *theirs = &by_rank[r];
        if (r == me || (theirs->figures.chunk == mine->figures.chunk && theirs->plan.epoch == mine->plan.epoch &&
                        !memcmp(theirs->plan.experts, mine->plan.experts, sizeof(mine->plan.experts)) &&
                        !memcmp(theirs->plan.weight, mine->plan.weight, sizeof(mine->plan.weight)))) continue;
        char my_weights[48], my_experts[128], their_weights[48], their_experts[128];
        ds4_rows_plan_weights_said(&mine->plan, world, my_weights, sizeof(my_weights));
        ds4_rows_plan_experts_said(&mine->plan, world, my_experts, sizeof(my_experts));
        ds4_rows_plan_weights_said(&theirs->plan, world, their_weights, sizeof(their_weights));
        ds4_rows_plan_experts_said(&theirs->plan, world, their_experts, sizeof(their_experts));
        snprintf(said, cap, "the ranks hold different prefill plans: rank %u at chunk %u of its prompt holds epoch %u "
                            "(rows weights %s of %u, prefill experts %s), rank %u at chunk %u of its prompt holds "
                            "epoch %u (rows weights %s of %u, prefill experts %s)",
                 me, mine->figures.chunk, mine->plan.epoch, my_weights, (unsigned)DS4_ROWS_PLAN_WEIGHTS, my_experts,
                 r, theirs->figures.chunk, theirs->plan.epoch, their_weights, (unsigned)DS4_ROWS_PLAN_WEIGHTS,
                 their_experts);
        return false;
    }
    return true;
}

static uint32_t follow_mix(uint32_t word, uint32_t value) {
    for (uint32_t byte = 0; byte < sizeof(value); byte++, value >>= 8) word = (word ^ (value & 0xffu)) * 16777619u;
    return word;
}

uint32_t ds4_rows_limits_word(const ds4_rows_limits *limits) {
    uint32_t word = follow_mix(follow_mix(2166136261u, limits->world), limits->n_expert);
    for (uint32_t r = 0; r < limits->world && r < DS4_ROWS_PLAN_RANKS; r++) {
        word = follow_mix(word, limits->floor_rows[r]);
        word = follow_mix(word, limits->window_first[r]);
        word = follow_mix(word, limits->window_count[r]);
    }
    return word;
}

bool ds4_rows_limits_agree(const ds4_rows_carry *by_rank, uint32_t world, uint32_t me, uint32_t *other) {
    for (uint32_t r = 0; r < world; r++) {
        if (by_rank[r].limits == by_rank[me].limits) continue;
        *other = r;
        return false;
    }
    return true;
}
