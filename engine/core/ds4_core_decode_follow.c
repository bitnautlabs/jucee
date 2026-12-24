#include "ds4_core_decode_follow.h"
#include "ds4_status.h"

#include <stdio.h>
#include <string.h>

typedef char decode_tables_cross_as_28_bytes[sizeof(ds4_decode_tables) == 28 ? 1 : -1];
typedef char decode_move_crosses_as_104_bytes[sizeof(ds4_decode_move) == 104 ? 1 : -1];

static int64_t follow_min(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t follow_max(int64_t a, int64_t b) { return a > b ? a : b; }

static void follow_ranges_said(const uint32_t *count, uint32_t world, char *out, size_t cap) {
    size_t at = 0;
    uint32_t first = 0, sum = 0;
    if (!cap) return;
    out[0] = '\0';
    for (uint32_t r = 0; r < world && r < DS4_DECODE_FOLLOW_RANKS; r++) sum += count[r];
    if (!sum) {
        snprintf(out, cap, "-");
        return;
    }
    for (uint32_t r = 0; r < world && r < DS4_DECODE_FOLLOW_RANKS && at < cap; r++) {
        at += (size_t)snprintf(out + at, cap - at, "%s%u+%u", r ? "," : "", first, count[r]);
        first += count[r];
    }
}

static void follow_values_said(const uint32_t *value, uint32_t world, char *out, size_t cap) {
    size_t at = 0;
    if (!cap) return;
    out[0] = '\0';
    for (uint32_t r = 0; r < world && r < DS4_DECODE_FOLLOW_RANKS && at < cap; r++)
        at += (size_t)snprintf(out + at, cap - at, "%s%u", r ? "," : "", value[r]);
}

void ds4_decode_tables_experts_said(const ds4_decode_tables *tables, uint32_t world, char *out, size_t cap) {
    uint32_t count[DS4_DECODE_FOLLOW_RANKS];
    for (uint32_t r = 0; r < DS4_DECODE_FOLLOW_RANKS; r++) count[r] = tables->experts[r];
    follow_ranges_said(count, world, out, cap);
}

void ds4_decode_tables_heads_said(const ds4_decode_tables *tables, uint32_t world, char *out, size_t cap) {
    uint32_t count[DS4_DECODE_FOLLOW_RANKS];
    for (uint32_t r = 0; r < DS4_DECODE_FOLLOW_RANKS; r++) count[r] = tables->heads[r];
    follow_ranges_said(count, world, out, cap);
}

void ds4_decode_move_said(const ds4_decode_move *move, const ds4_decode_tables *was, uint32_t rank, uint32_t world,
                          uint32_t head_block, char *out, size_t cap) {
    char experts[128], heads[64], were_experts[128], were_heads[64], attention[96], ffn[96];
    ds4_decode_tables_experts_said(&move->tables, world, experts, sizeof(experts));
    ds4_decode_tables_heads_said(&move->tables, world, heads, sizeof(heads));
    ds4_decode_tables_experts_said(was, world, were_experts, sizeof(were_experts));
    ds4_decode_tables_heads_said(was, world, were_heads, sizeof(were_heads));
    follow_values_said(move->attention_us, world, attention, sizeof(attention));
    follow_values_said(move->ffn_us, world, ffn, sizeof(ffn));
    snprintf(out, cap, "ds4-tp: balance move: rank %u of %u, epoch %u at pass %llu: experts %s, heads %s "
                       "(were experts %s, heads %s); by rank attention %s us and ffn %s us a pass over the %u passes "
                       "before it, a block of %u heads worth %u us",
             rank, world, move->tables.epoch, (unsigned long long)move->passes, experts, heads, were_experts,
             were_heads, attention, ffn, (unsigned)DS4_DECODE_FOLLOW_WINDOW_PASSES, head_block, move->head_block_us);
    {
        char event[640];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "balance", "move");
        ds4_json_uint(&j, "rank", rank);
        ds4_json_uint(&j, "world", world);
        ds4_json_uint(&j, "epoch", move->tables.epoch);
        ds4_json_uint(&j, "pass", move->passes);
        ds4_json_text(&j, "experts", experts);
        ds4_json_text(&j, "heads", heads);
        ds4_json_uint(&j, "headBlock", head_block);
        ds4_json_uint(&j, "headBlockUs", move->head_block_us);
        ds4_json_send(&j);
    }
}

bool ds4_decode_tables_fit(const ds4_decode_tables *tables, const ds4_decode_limits *limits, char *why, size_t cap) {
    const uint32_t world = limits->world;
    if (cap) why[0] = '\0';
    if (world < 2u || world > DS4_DECODE_FOLLOW_RANKS) {
        snprintf(why, cap, "a world of %u ranks", world);
        return false;
    }
    if (limits->n_head) {
        uint32_t sum = 0;
        bool blocks = limits->head_block != 0u;
        for (uint32_t r = 0; r < world; r++) {
            sum += tables->heads[r];
            if (!blocks || !tables->heads[r] || tables->heads[r] % limits->head_block) blocks = false;
        }
        if (!blocks || sum != limits->n_head) {
            char said[64];
            ds4_decode_tables_heads_said(tables, world, said, sizeof(said));
            snprintf(why, cap, "heads %s do not tile 0..%u in blocks of %u with a block on every rank",
                     said, limits->n_head - 1u, limits->head_block);
            return false;
        }
    }
    if (limits->n_expert) {
        uint32_t first = 0, sum = 0;
        for (uint32_t r = 0; r < world; r++) sum += tables->experts[r];
        if (sum != limits->n_expert) {
            char said[128];
            ds4_decode_tables_experts_said(tables, world, said, sizeof(said));
            snprintf(why, cap, "experts %s do not cover 0..%u", said, limits->n_expert - 1u);
            return false;
        }
        for (uint32_t r = 0; r < world; r++) {
            const uint32_t count = tables->experts[r];
            if (!count) {
                snprintf(why, cap, "rank %u would own no expert", r);
                return false;
            }
            if (first < limits->window_first[r] ||
                first + count > limits->window_first[r] + limits->window_count[r]) {
                snprintf(why, cap, "rank %u would own experts %u+%u, outside the %u+%u it mapped at launch",
                         r, first, count, limits->window_first[r], limits->window_count[r]);
                return false;
            }
            first += count;
        }
    }
    return true;
}

static bool follow_experts(const ds4_decode_tables *held, const ds4_tp_decode_figure *figures,
                           const ds4_decode_limits *limits, ds4_decode_tables *next) {
    const uint32_t world = limits->world;
    uint64_t min_ffn = figures[0].ffn_us, max_ffn = figures[0].ffn_us;
    for (uint32_t r = 1; r < world; r++) {
        if (figures[r].ffn_us < min_ffn) min_ffn = figures[r].ffn_us;
        if (figures[r].ffn_us > max_ffn) max_ffn = figures[r].ffn_us;
    }
    if ((max_ffn - min_ffn) * 2u * 100u <=
        (uint64_t)DS4_DECODE_FOLLOW_EXPERTS_DEAD_BAND_PCT * (max_ffn + min_ffn))
        return false;
    const int64_t share = limits->n_expert / DS4_DECODE_FOLLOW_EXPERTS_STEP_DIV, step = share ? share : 1;
    int64_t cut = 0, moved = 0;
    bool any = false;
    for (uint32_t k = 1; k < world; k++) {
        cut += held->experts[k - 1u];
        const uint64_t below = figures[k - 1u].ffn_us, above = figures[k].ffn_us;
        const uint64_t apart = below > above ? below - above : above - below;
        int64_t want = cut;
        if (apart * 2u * 100u > (uint64_t)DS4_DECODE_FOLLOW_EXPERTS_DEAD_BAND_PCT * (below + above)) {
            want = below < above ? cut + step : cut - step;
        } else if (world > 2u) {
            uint64_t below_sum = 0, above_sum = 0;
            for (uint32_t r = 0; r < k; r++) below_sum += figures[r].ffn_us;
            for (uint32_t r = k; r < world; r++) above_sum += figures[r].ffn_us;
            const uint64_t lhs = below_sum * (uint64_t)(world - k);
            const uint64_t rhs = above_sum * (uint64_t)k;
            const uint64_t mean_apart = lhs > rhs ? lhs - rhs : rhs - lhs;
            if (mean_apart * 2u * 100u * (uint64_t)(world - 1u) >
                (uint64_t)DS4_DECODE_FOLLOW_EXPERTS_DEAD_BAND_PCT * (lhs + rhs)) {
                if (lhs < rhs && below <= above) want = cut + step;
                else if (lhs > rhs && below >= above) want = cut - step;
            }
        }
        const int64_t lowest = follow_max(moved + 1, limits->window_first[k]);
        const int64_t highest = follow_min(cut + held->experts[k] - 1,
                                           (int64_t)limits->window_first[k - 1u] + limits->window_count[k - 1u]);
        want = follow_max(lowest, follow_min(highest, want));
        if (want != cut) any = true;
        next->experts[k - 1u] = (uint16_t)(want - moved);
        moved = want;
    }
    next->experts[world - 1u] = (uint16_t)((int64_t)limits->n_expert - moved);
    return any;
}

static bool follow_heads(const ds4_decode_tables *held, const ds4_tp_decode_figure *figures,
                         const ds4_decode_limits *limits, ds4_decode_tables *next, uint32_t *block_us) {
    uint32_t slow = 0, fast = 0;
    for (uint32_t r = 1; r < limits->world; r++) {
        if (figures[r].attention_us > figures[slow].attention_us) slow = r;
        if (figures[r].attention_us < figures[fast].attention_us) fast = r;
    }
    const uint64_t slower = figures[slow].attention_us, faster = figures[fast].attention_us;
    const uint64_t block = limits->head_block;
    const uint64_t worth = slower * block / held->heads[slow] + faster * block / held->heads[fast];
    *block_us = worth > UINT32_MAX ? UINT32_MAX : (uint32_t)worth;
    if (slow == fast || held->heads[slow] < 2u * block ||
        (slower - faster) * DS4_DECODE_FOLLOW_HEADS_DEAD_BAND_DIV <= worth) return false;
    next->heads[slow] = (uint8_t)(held->heads[slow] - block);
    next->heads[fast] = (uint8_t)(held->heads[fast] + block);
    return true;
}

bool ds4_decode_follow_next(const ds4_decode_tables *held, const ds4_tp_decode_figure *figures,
                            const ds4_decode_limits *limits, uint64_t moved_at, ds4_decode_move *move) {
    const uint32_t world = limits->world;
    memset(move, 0, sizeof(*move));
    move->tables = *held;
    if (world < 2u || world > DS4_DECODE_FOLLOW_RANKS) return false;
    for (uint32_t r = 0; r < world; r++) {
        const ds4_tp_decode_figure *f = &figures[r];
        if (f->window != DS4_DECODE_FOLLOW_WINDOW_PASSES || f->epoch != held->epoch || !f->passes ||
            f->passes != figures[0].passes) return false;
        move->attention_us[r] = f->attention_us;
        move->ffn_us[r] = f->ffn_us;
    }
    move->passes = figures[0].passes;
    if (move->passes < moved_at + DS4_DECODE_FOLLOW_PASSES_A_MOVE || !ds4_decode_tables_fit(held, limits, NULL, 0))
        return false;
    const bool experts = limits->n_expert && follow_experts(held, figures, limits, &move->tables);
    const bool heads = limits->n_head && follow_heads(held, figures, limits, &move->tables, &move->head_block_us);
    if (experts || heads) move->tables.epoch = held->epoch + 1u;
    return experts || heads;
}
