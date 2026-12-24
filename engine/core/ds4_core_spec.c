#include "ds4_internal.h"
#include "ds4_distributed.h"
#include "ds4_dflash_proof.h"

uint32_t ds4_spec_window_rows(void) {
    static int rows = -1;
    if (rows < 0) {
        const char *env = getenv("DS4_SPEC_WINDOW");
        const long v = env && env[0] ? strtol(env, NULL, 10) : 0;
        rows = v >= 2 && v <= (long)DS4_SPEC_WINDOW_MAX ? (int)v : 0;
    }
    return (uint32_t)rows;
}

#define SPEC_DEPTH_COST UINT32_MAX
#define SPEC_DEPTH_RATE (UINT32_MAX - 1u)

static uint32_t spec_window_fixed_depth(void) {
    static int64_t depth = -1;
    if (depth < 0) {
        const char *env = getenv("DS4_SPEC_WINDOW_DEPTH");
        char *end = NULL;
        const long v = env && env[0] ? strtol(env, &end, 10) : 0;
        const bool number = env && env[0] && end && *end == '\0' && v >= 1 && v < (long)DS4_SPEC_WINDOW_MAX;
        depth = env && strcmp(env, "cost") == 0 ? (int64_t)SPEC_DEPTH_COST :
                env && strcmp(env, "rate") == 0 ? (int64_t)SPEC_DEPTH_RATE :
                number ? v : 0;
        if (env && env[0] && depth == 0)
            fprintf(stderr, "ds4: DS4_SPEC_WINDOW_DEPTH=%s is not cost, rate or 1-%u; each family keeps its own rule\n",
                    env, DS4_SPEC_WINDOW_MAX - 1u);
    }
    return (uint32_t)depth;
}

#define SPEC_COST_TOP (DS4_SPEC_WINDOW_MAX - 1u)
#define SPEC_KEPT_FIRST 0.6
#define SPEC_KEPT_PRIOR 2.0
#define SPEC_KEPT_MEMORY 0.95
#define SPEC_PROBE_WEIGHT 2.0
#define SPEC_PROBE_FIRST 8u
#define SPEC_PROBE_LAST 64u
#define SPEC_PROBE_LAST_COST 128u
#define SPEC_PROBE_SHARE 0.003
#define SPEC_SHADOW_SHARE 0.001
#define SPEC_SHADOW_MEMORY 0.9
#define SPEC_RESUME_MARGIN 1.03
#define SPEC_RESUME_SEEN 4.0
#define SPEC_GUARD_LOSS 1.05
#define SPEC_GUARD_CYCLES DS4_SPEC_WINDOW_MAX
#define SPEC_GUARD_EPOCH 8u
#define SPEC_GUARD_FIRST 64u
#define SPEC_GUARD_LAST 128u
#define SPEC_GUARD_MARGIN 0.98

static bool spec_cost_cold_fix_on(void) {
    const char *v = getenv("DS4_SPEC_COST_COLD_FIX");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool spec_cost_ramp_fix_on(void) {
    const char *v = getenv("DS4_SPEC_COST_RAMP_FIX");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static void spec_cost_init(ds4_spec_window *win) {
    if (win->cost_ready) return;
    for (uint32_t j = 0; j < SPEC_COST_TOP; j++) win->p[j] = SPEC_KEPT_FIRST;
    memset(win->p_seen, 0, sizeof(win->p_seen));
    memset(win->p_held, 0, sizeof(win->p_held));
    memset(win->ms, 0, sizeof(win->ms));
    win->copy_rate = 0.6;
    win->cost_ready = true;
}

static void spec_cost_fade(ds4_spec_window *win, uint32_t tokens) {
    const double by = pow(SPEC_KEPT_MEMORY, (double)tokens);
    for (uint32_t j = 0; j < SPEC_COST_TOP; j++) {
        win->p_seen[j] *= by;
        win->p_held[j] *= by;
    }
}

static void spec_cost_settle(ds4_spec_window *win) {
    for (uint32_t j = 0; j < SPEC_COST_TOP; j++) {
        const double prior = j ? win->p[j - 1u] : SPEC_KEPT_FIRST;
        win->p[j] = (win->p_held[j] + SPEC_KEPT_PRIOR * prior) / (win->p_seen[j] + SPEC_KEPT_PRIOR);
    }
}

static void spec_cost_observe(ds4_spec_window *win, uint32_t drafts, uint32_t landed) {
    spec_cost_init(win);
    const double weight = win->probing ? SPEC_PROBE_WEIGHT : 1.0;
    win->probing = false;
    spec_cost_fade(win, landed + 1u);
    for (uint32_t j = 0; j < drafts && j < SPEC_COST_TOP && landed >= j; j++) {
        win->p_seen[j] += weight;
        if (landed > j) win->p_held[j] += weight;
    }
    spec_cost_settle(win);
}

static void spec_cost_pass(ds4_spec_window *win, uint32_t tokens) {
    if (!win->cost_ready) return;
    spec_cost_fade(win, tokens);
    spec_cost_settle(win);
}

static void spec_cost_seen(ds4_spec_window *win, uint32_t j, bool kept, double weight) {
    if (!win->cost_ready || j >= SPEC_COST_TOP) return;
    win->p_seen[j] += weight;
    if (kept) win->p_held[j] += weight;
    spec_cost_settle(win);
}

static bool spec_window_trace(void);

static void spec_shadow_drop(ds4_spec_window *win) {
    if (win->shadow_made && spec_window_trace())
        fprintf(stderr, "ds4: spec shadow pos=%u matched=%u/%u\n", win->shadow_at, win->shadow_hits, win->shadow_made);
    win->shadow_made = 0;
    win->shadow_n = 0;
    win->shadow_live = false;
}

void ds4_spec_window_shadow_drop(ds4_spec_window *win) {
    if (!win) return;
    spec_shadow_drop(win);
    win->shadow_due = false;
    win->shadow_steps = 0;
    win->guard_after = false;
    win->pause_left = 0;
    if (win->guard_closed && win->guard_backoff > SPEC_GUARD_FIRST) win->guard_backoff = SPEC_GUARD_FIRST;
}

static void spec_shadow_arm(ds4_spec_window *win, const int *drafts, uint32_t made, uint32_t at, double pass_ms) {
    spec_shadow_drop(win);
    if (made == 0u) return;
    memcpy(win->shadow, drafts, (size_t)made * sizeof(win->shadow[0]));
    win->shadow_n = win->shadow_made = made;
    win->shadow_j = 0;
    win->shadow_at = at;
    win->shadow_hits = 0;
    win->shadow_live = true;
    win->shadow_pos = at + 1u;
    win->shadows++;
    if (spec_window_trace())
        fprintf(stderr, "ds4: spec shadow pos=%u pass=%.2fms drafts=%u\n", at, pass_ms, made);
}

static void spec_shadow_check(ds4_spec_window *win, int token, uint32_t pos) {
    if (!win->shadow_live || pos < win->shadow_pos) return;
    if (win->shadow_n == 0u || pos != win->shadow_pos) {
        spec_shadow_drop(win);
        return;
    }
    const bool kept = win->shadow[0] == token;
    if (win->shadow_j == 0u) {
        for (uint32_t j = 0; j < SPEC_COST_TOP; j++) {
            win->p_seen[j] *= SPEC_SHADOW_MEMORY;
            win->p_held[j] *= SPEC_SHADOW_MEMORY;
        }
        win->shadow_streak = kept ? win->shadow_streak + 1u : 0u;
    }
    spec_cost_seen(win, win->shadow_j, kept, win->shadow_j == 0u ? SPEC_PROBE_WEIGHT : 1.0);
    win->shadow_hits += kept;
    if (!kept || --win->shadow_n == 0u) {
        spec_shadow_drop(win);
        return;
    }
    memmove(win->shadow, win->shadow + 1, (size_t)win->shadow_n * sizeof(win->shadow[0]));
    win->shadow_j++;
    win->shadow_pos++;
}

static double spec_shadow_price(const ds4_spec_window *win, const ds4_spec_window_ops *ops, bool routed) {
    if (!routed || !ops->draft) return -1.0;
    return win->shadow_ms > 0.0 ? win->shadow_ms : 0.0;
}

static void spec_cost_plain(ds4_spec_window *win, double ms) {
    win->plain_ms = win->plain_ms == 0.0 ? ms : win->plain_ms + 0.2 * (ms - win->plain_ms);
    const double sample = win->plain_avg > 0.0 && ms > 2.0 * win->plain_avg ? 2.0 * win->plain_avg : ms;
    if (win->shadow_steps) {
        win->shadow_acc += sample - (win->plain_avg > 0.0 ? win->plain_avg : sample);
        if (--win->shadow_steps == 0u)
            win->shadow_ms = win->shadow_ms == 0.0 ? win->shadow_acc : win->shadow_ms + 0.125 * (win->shadow_acc - win->shadow_ms);
    }
    if (win->guard_after) {
        win->guard_after = false;
        const double excess = win->plain_avg > 0.0 ? sample - win->plain_avg : 0.0;
        win->guard_ms[(win->guard_at + SPEC_GUARD_CYCLES - 1u) % SPEC_GUARD_CYCLES] += excess;
        if (win->guard_last_epoch) win->guard_epoch_ms += excess;
        if (win->after_depth && win->ms[win->after_depth] > 0.0) win->ms[win->after_depth] += 0.2 * excess;
        win->after_depth = 0;
        if (win->guard_routed) return;
    }
    if (win->guard_closed) win->guard_wait++;
    win->plain_avg = win->plain_avg == 0.0 ? ms : win->plain_avg + (sample - win->plain_avg) / 32.0;
}

static void spec_cost_time(ds4_spec_window *win, uint32_t drafts, double ms, double pass_ms) {
    if (drafts > SPEC_COST_TOP || !(ms > 0.0)) return;
    win->ms[drafts] = win->ms[drafts] == 0.0 ? ms : win->ms[drafts] + 0.2 * (ms - win->ms[drafts]);
    if (pass_ms > 0.0) win->pass_ms = win->pass_ms == 0.0 ? pass_ms : win->pass_ms + 0.2 * (pass_ms - win->pass_ms);
}

static bool spec_cost_slope_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_SPEC_COST_SLOPE");
        on = !v || strcmp(v, "0") != 0;
    }
    return on != 0;
}

static bool spec_cost_pos_reset_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_SPEC_COST_POS_RESET");
        on = !v || strcmp(v, "0") != 0;
    }
    return on != 0;
}

static void spec_cost_reset_for_pos(ds4_spec_window *win, uint32_t pos) {
    enum { POS_JUMP = 4096u };
    const uint32_t diff = pos >= win->cost_pos ? pos - win->cost_pos : win->cost_pos - pos;
    const bool jumped = win->cost_pos_set && diff >= POS_JUMP;
    if (jumped && spec_cost_pos_reset_on()) {
        if (spec_window_trace())
            fprintf(stderr, "ds4: spec cost reset at pos=%u (was %u)\n", pos, win->cost_pos);
        win->n = 0;
        win->block_n = 0;
        win->block_offered = 0;
        win->copies = false;
        win->draw_drafts = false;
        win->plain_ms = 0.0;
        win->plain_avg = 0.0;
        win->pass_ms = 0.0;
        memset(win->ms, 0, sizeof(win->ms));
        win->cost_cycles = 0;
        win->skip_run = 0;
        win->draft_run = 0;
        win->probe_gap = 0;
        win->probing = false;
        win->shadow_steps = 0;
        win->shadow_acc = 0.0;
        win->guard_closed = false;
        win->guard_judge = false;
        win->guard_after = false;
        win->guard_last_epoch = false;
        win->guard_n = 0;
        win->guard_at = 0;
        win->guard_wait = 0;
        win->guard_backoff = 0;
        win->guard_left = 0;
        win->after_depth = 0;
        win->guard_epoch_ms = 0.0;
        win->guard_epoch_tok = 0.0;
        win->pause_left = 0;
    }
    win->cost_pos = pos;
    win->cost_pos_set = true;
}

static double spec_cost_base(const ds4_spec_window *win) {
    return win->plain_avg > 0.0 && win->pass_ms > 0.0 ? win->plain_avg + win->pass_ms : 0.0;
}

static double spec_cost_of(const ds4_spec_window *win, uint32_t drafts, double base) {
    if (win->ms[drafts] > 0.0) return win->ms[drafts];
    int under = -1, below = -1, above = -1;
    for (uint32_t d = 0; d <= SPEC_COST_TOP; d++) {
        if (!(win->ms[d] > 0.0)) continue;
        if (d < drafts) {
            under = below;
            below = (int)d;
        } else if (above < 0) {
            above = (int)d;
        }
    }
    if (above < 0) {
        if (below < 0) return 0.0;
        if (base > 0.0 || (under >= 0 && spec_cost_slope_on())) {
            const double from = under < 0 ? base : win->ms[under];
            const double row = (win->ms[below] - from) / (double)(below - (under < 0 ? 0 : under));
            if (row > 0.0) return win->ms[below] + row * (double)(drafts - (uint32_t)below);
        }
        return win->ms[below] * (double)(drafts + 1u) / (double)(below + 1);
    }
    if (below < 0) {
        if (base > 0.0 && win->ms[above] > base)
            return base + (win->ms[above] - base) * (double)drafts / (double)above;
        return win->ms[above];
    }
    const double f = (double)(drafts - (uint32_t)below) / (double)(above - below);
    return win->ms[below] + (win->ms[above] - win->ms[below]) * f;
}

static uint32_t spec_cost_best(const ds4_spec_window *win, uint32_t most, double q, double base) {
    uint32_t pick = most;
    double best = -1.0, expected = 1.0, run = 1.0;
    for (uint32_t d = 1; d <= most; d++) {
        const double c = spec_cost_of(win, d, base);
        if (!(c > 0.0)) return most;
        run *= q >= 0.0 ? q : win->p[d - 1u];
        expected += run;
        if (expected / c > best) {
            best = expected / c;
            pick = d;
        }
    }
    return pick;
}

static uint32_t spec_cost_measured(const ds4_spec_window *win, uint32_t most) {
    uint32_t n = 0;
    for (uint32_t d = 1; d <= most; d++) {
        if (win->ms[d] > 0.0) n++;
    }
    return n;
}

static bool spec_cost_can_extrapolate(const ds4_spec_window *win, uint32_t most, double base) {
    const uint32_t n = spec_cost_measured(win, most);
    return (base > 0.0 && n >= 1u) || (spec_cost_slope_on() && n >= 2u);
}

static uint32_t spec_cost_pick(ds4_spec_window *win, uint32_t most, double base) {
    spec_cost_init(win);
    win->cost_cycles++;
    const bool cold_fix = spec_cost_cold_fix_on();
    const bool ramp_fix = spec_cost_ramp_fix_on();
    const uint32_t measured = spec_cost_measured(win, most);
    if (ramp_fix && measured == 0u) return most >= 2u ? 2u : most;
    if (!ramp_fix || !spec_cost_can_extrapolate(win, most, base)) {
        double expected = 1.0, run = 1.0, below = 0.0;
        for (uint32_t d = 1; d <= most; d++) {
            if (!(win->ms[d] > 0.0)) return d;
            run *= win->p[d - 1u];
            expected += run;
            if (expected / win->ms[d] < below) break;
            below = expected / win->ms[d];
        }
    }
    const uint32_t b = spec_cost_best(win, most, -1.0, base);
    if (b < most && win->cost_cycles % 8u == 0u) return b + 1u;
    if (b > (cold_fix ? 2u : 1u) && win->cost_cycles % 8u == 4u) return b - 1u;
    return b;
}

static uint32_t spec_window_spare(void) {
    static int spare = -1;
    if (spare < 0) {
        const char *v = getenv("DS4_SPEC_WINDOW_SPARE");
        spare = v && strcmp(v, "1") == 0 ? 1 : 0;
    }
    return (uint32_t)spare;
}

static bool spec_window_plain_rule(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_SPEC_WINDOW_PLAIN");
        on = !v || strcmp(v, "0") != 0;
        fprintf(stderr, "ds4: the verify window %s\n", on ?
                "steps alone when no depth's expected tokens a millisecond beat a plain step's" :
                "drafts every cycle (DS4_SPEC_WINDOW_PLAIN=0)");
    }
    return on != 0;
}

static bool spec_window_may_step_alone(const ds4_spec_window_ops *ops) {
    return ops->steps_alone && spec_window_plain_rule();
}

static bool spec_window_by_cost(const ds4_spec_window_ops *ops) {
    const uint32_t fixed = spec_window_fixed_depth();
    return fixed == SPEC_DEPTH_COST || (fixed == 0u && ops->by_cost);
}

static uint32_t spec_window_pays(ds4_spec_window *win, uint32_t want, uint32_t most, bool by_cost, bool routed,
                                 bool guarded, bool piped, double shadow_price, bool *forced, bool *shadow) {
    win->probing = false;
    if (win->pause_left) {
        win->pause_left--;
        return 0;
    }
    if (want == 0u || !win->cost_ready || !(win->plain_ms > 0.0)) return want;
    const bool cold_fix = spec_cost_cold_fix_on();
    if (cold_fix && !routed && win->cycles == 1u) {
        win->skip_run = 0;
        return want;
    }
    const double plain = routed && win->plain_avg > 0.0 ? win->plain_avg : win->plain_ms;
    const double step_ms = plain + win->out_ms, plain_rate = 1.0 / step_ms;
    const double base = routed || spec_cost_slope_on() ? spec_cost_base(win) : 0.0;
    const bool extrap = by_cost && spec_cost_ramp_fix_on() && spec_cost_can_extrapolate(win, most, base);
    const uint32_t top = (routed || extrap) && most > want ? most : want;
    double expected = 1.0, run = 1.0, best = 0.0, least_loss = 0.0, asked = 0.0;
    uint32_t best_d = want;
    for (uint32_t d = 1; d <= top; d++) {
        const double c = spec_cost_of(win, d, base);
        if (!(c > 0.0)) return want;
        run *= win->p[d - 1u];
        expected += run;
        const double rate = expected / (c + win->out_ms);
        if ((extrap || d <= want) && rate > best) {
            best = rate;
            best_d = d;
        }
        if (d == want) asked = rate;
        const double loss = c + win->out_ms - expected * step_ms;
        if (d == 1u || loss < least_loss) least_loss = loss;
    }
    const bool resume = routed && win->draft_run == 0u && !win->guard_closed;
    if (best > plain_rate * (resume ? SPEC_RESUME_MARGIN : 1.0) && (!resume || win->p_seen[0] >= SPEC_RESUME_SEEN)) {
        win->skip_run = 0;
        if (++win->draft_run >= 32u && (guarded || best < 1.5 * plain_rate)) {
            win->draft_run = 0;
            win->pause_left = piped && guarded ? 1u : 0u;
            spec_cost_pass(win, 1u);
            return 0;
        }
        return (routed || (extrap && best_d > want)) && !(asked > plain_rate) ? best_d : want;
    }
    const bool shadows = routed && shadow_price >= 0.0;
    const bool local_fast = cold_fix && !routed && win->cycles > 0u;
    const uint32_t last = routed ? SPEC_PROBE_LAST_COST : (local_fast ? 16u : SPEC_PROBE_LAST);
    const double share = local_fast ? 0.015 : SPEC_PROBE_SHARE;
    const double spend = least_loss / (share * step_ms);
    const double paced = shadows && shadow_price / (SPEC_SHADOW_SHARE * step_ms) < spend ?
                         shadow_price / (SPEC_SHADOW_SHARE * step_ms) : spend;
    const double steps = shadows ? paced / (double)(1u << (win->shadow_streak < 3u ? win->shadow_streak : 3u)) : paced;
    uint32_t gap = steps < (double)SPEC_PROBE_FIRST ? SPEC_PROBE_FIRST :
                   steps > (double)last ? last : (uint32_t)steps;
    if (routed) {
        if (win->skip_run == 0u || gap < win->probe_gap) win->probe_gap = gap;
        gap = win->probe_gap;
    }
    if (++win->skip_run > gap) {
        win->skip_run = 0;
        win->probing = !shadows;
        *forced = true;
        *shadow = shadows;
        return want;
    }
    win->draft_run = 0;
    win->skipped++;
    if (!shadows) spec_cost_pass(win, 1u);
    return 0;
}

static uint32_t spec_window_copy_min(void) {
    static int min = -1;
    if (min < 0) {
        const char *on = getenv("DS4_SPEC_WINDOW_COPY");
        const char *env = getenv("DS4_SPEC_WINDOW_COPY_MIN");
        const long v = env && env[0] ? strtol(env, NULL, 10) : 3;
        min = !(on && on[0] && strcmp(on, "0") != 0) ? 0 : v >= 2 && v <= 8 ? (int)v : 3;
    }
    return (uint32_t)min;
}

static uint32_t spec_window_copy(const ds4_session *s, int next, int *out, uint32_t cap) {
    const uint32_t min = spec_window_copy_min();
    if (min == 0u || cap == 0u) return 0;
    for (int m = 8; m >= (int)min; m--) {
        const int k = context_copy_proposal(s->checkpoint.v, (int)s->checkpoint.len, next, m, out, (int)cap);
        if (k > 0) return (uint32_t)k;
    }
    return 0;
}

static uint32_t spec_window_depth(const ds4_spec_window *win) {
    const uint32_t fixed = spec_window_fixed_depth();
    if (fixed && fixed < DS4_SPEC_WINDOW_MAX) return fixed;
    return win->depth ? win->depth : 3u;
}

static void spec_window_learn(ds4_spec_window *win, bool pair, uint32_t offered, uint32_t landed) {
    if (offered == 0u) return;
    if (win->depth == 0u) {
        win->depth = 3u;
        win->rate = 0.6;
    }
    win->rate = 0.7 * win->rate + 0.3 * (double)landed / (double)offered;
    if (pair) {
        if (win->depth == 3u && win->rate > 0.95) win->depth = 7u;
        else if (win->depth == 7u && win->rate < 0.8) win->depth = 3u;
        return;
    }
    if (win->depth == 3u && win->rate > 0.8) win->depth = 6u;
    else if (win->depth == 6u && win->rate > 0.74) win->depth = 8u;
    else if (win->depth == 8u && win->rate < 0.62) win->depth = 6u;
    else if (win->depth == 6u && win->rate < 0.65) win->depth = 3u;
}

static bool spec_window_trace(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_SPEC_WINDOW_TRACE") != NULL;
    return on != 0;
}

static uint32_t spec_window_block_reuse(ds4_spec_window *win, const int *next_tokens, uint32_t n) {
    const uint32_t offered = win->block_offered, stored = win->block_n;
    win->block_n = win->block_offered = 0;
    if (offered == 0u || n != offered + 1u || stored < offered + 2u ||
        memcmp(next_tokens, win->block, (size_t)offered * sizeof(int)) != 0 || next_tokens[offered] != win->block[offered])
        return 0;
    const uint32_t left = stored - offered - 1u;
    memmove(win->block, win->block + offered + 1u, (size_t)left * sizeof(int));
    return left;
}

enum { SPEC_GUARD_RULE, SPEC_GUARD_TRIAL, SPEC_GUARD_ALONE };

static bool spec_guard_pays(double ms, double tokens, double plain, double margin) {
    return tokens > 0.0 && plain > 0.0 && ms / tokens < margin * plain;
}

static double spec_cost_expected(const ds4_spec_window *win, uint32_t drafts) {
    double expected = 1.0, run = 1.0;
    for (uint32_t j = 0; j < drafts && j < SPEC_COST_TOP; j++) {
        run *= win->p[j];
        expected += run;
    }
    return expected;
}

static void spec_guard_note(ds4_spec_window *win, const ds4_spec_window_ops *ops, bool probe, double ms,
                            uint32_t drafts, uint32_t kept, bool copies) {
    if (!ops->guard || probe) return;
    const double tokens = copies ? (double)kept : spec_cost_expected(win, drafts);
    win->guard_ms[win->guard_at] = ms;
    win->guard_tok[win->guard_at] = tokens;
    win->guard_kept[win->guard_at] = (double)kept;
    win->guard_at = (win->guard_at + 1u) % SPEC_GUARD_CYCLES;
    if (win->guard_n < SPEC_GUARD_CYCLES) win->guard_n++;
    win->guard_after = true;
    win->guard_routed = ops->pipeline;
    win->after_depth = ops->pipeline && !copies && drafts <= SPEC_COST_TOP ? drafts : 0u;
    win->guard_last_epoch = win->guard_left != 0u;
    if (!win->guard_left) return;
    win->guard_epoch_ms += ms;
    win->guard_epoch_tok += tokens;
    if (--win->guard_left == 0u) win->guard_judge = true;
}

static void spec_guard_trial(ds4_spec_window *win, uint32_t pos) {
    if (spec_window_trace())
        fprintf(stderr, "ds4: spec guard trial at pos=%u after %u plain steps: %u cycles\n", pos, win->guard_wait,
                SPEC_GUARD_EPOCH);
    win->guard_left = SPEC_GUARD_EPOCH;
    win->guard_epoch_ms = 0.0;
    win->guard_epoch_tok = 0.0;
    win->guard_n = win->guard_at = 0;
    win->guard_wait = 0;
    win->guard_epochs++;
}

static int spec_guard_gate(ds4_spec_window *win, bool routed, uint32_t pos) {
    const double plain = win->plain_avg;
    if (!(plain > 0.0)) return SPEC_GUARD_RULE;
    double ms = 0.0, tokens = 0.0, kept = 0.0;
    for (uint32_t i = 0; i < win->guard_n; i++) {
        ms += win->guard_ms[i];
        tokens += win->guard_tok[i];
        kept += win->guard_kept[i];
    }
    const bool realised = !routed || spec_guard_pays(ms, kept, plain, SPEC_GUARD_LOSS);
    if (!win->guard_closed) {
        if (win->guard_n < SPEC_GUARD_CYCLES || (spec_guard_pays(ms, tokens, plain, 1.0) && realised))
            return SPEC_GUARD_RULE;
        win->guard_closed = true;
        if (spec_window_trace())
            fprintf(stderr, "ds4: spec guard closed at pos=%u after %u cycles: %.2f ms a token against %.2f plain\n",
                    pos, win->guard_n, tokens > 0.0 ? ms / tokens : 0.0, plain);
        win->guard_backoff = SPEC_GUARD_FIRST;
        win->guard_wait = 0;
        win->guard_closes++;
        return SPEC_GUARD_ALONE;
    }
    if (win->guard_judge && !win->guard_after) {
        win->guard_judge = false;
        if (spec_guard_pays(win->guard_epoch_ms, win->guard_epoch_tok, plain, SPEC_GUARD_MARGIN) && realised) {
            win->guard_closed = false;
            if (spec_window_trace())
                fprintf(stderr,
                        "ds4: spec guard reopened at pos=%u after %u cycles: %.2f ms a token against %.2f plain\n",
                        pos, SPEC_GUARD_EPOCH, win->guard_epoch_ms / win->guard_epoch_tok, plain);
            win->guard_backoff = 0;
            return SPEC_GUARD_RULE;
        }
        win->guard_backoff = win->guard_backoff * 2u < SPEC_GUARD_LAST ? win->guard_backoff * 2u : SPEC_GUARD_LAST;
        win->guard_wait = 0;
    }
    return win->guard_left ? SPEC_GUARD_TRIAL : SPEC_GUARD_ALONE;
}

typedef enum { PROOF_DFLASH, PROOF_REUSE, PROOF_COPY, PROOF_SHADOW } spec_proof_source;

typedef struct {
    uint64_t id, origin;
    uint32_t pos, from, count;
    int parent;
    spec_proof_source source;
} spec_proof_proposal;

typedef struct {
    uint64_t epoch, serial;
    const ds4_spec_window *window;
    spec_proof_proposal pending, block;
} spec_proof;

static __thread spec_proof request_proof;

static spec_proof *spec_proof_for(const ds4_spec_window *window) {
    spec_proof *proof = &request_proof;
    const uint64_t epoch = ds4_restore_diag_request_epoch();
    if (!epoch) return NULL;
    if (proof->epoch != epoch) *proof = (spec_proof){.epoch = epoch, .window = window};
    if (proof->window != window) {
        ds4_restore_diag_fail();
        return NULL;
    }
    return proof;
}

static const char *spec_proof_source_name(spec_proof_source source) {
    switch (source) {
    case PROOF_DFLASH: return "dflash";
    case PROOF_REUSE: return "dflash-reuse";
    case PROOF_COPY: return "copy";
    case PROOF_SHADOW: return "shadow";
    }
    return "unknown";
}

static bool spec_proof_token_ids(char *out, size_t cap, const int *tokens, uint32_t count) {
    size_t at = 0;
    for (uint32_t i = 0; i < count; i++) {
        int n = snprintf(out + at, cap - at, "%s%d", i ? "," : "", tokens[i]);
        if (n < 0 || (size_t)n >= cap - at) return false;
        at += (size_t)n;
    }
    out[at] = '\0';
    return true;
}

static spec_proof_proposal spec_proof_offer(spec_proof *proof, const ds4_session *s,
                                           spec_proof_source source, uint32_t pos, int parent,
                                           const int *picks, uint32_t count) {
    if (!count || !ds4_restore_diag_admit()) return (spec_proof_proposal){0};
    if (count >= DS4_SPEC_WINDOW_MAX) {
        ds4_restore_diag_fail();
        return (spec_proof_proposal){0};
    }
    spec_proof_proposal p = { .id = ++proof->serial, .pos = pos, .count = count,
                              .parent = parent, .source = source };
    char from[16] = "null";
    if (source == PROOF_REUSE) {
        if (!proof->block.id) {
            ds4_restore_diag_fail();
            return (spec_proof_proposal){0};
        }
        p.origin = proof->block.origin ? proof->block.origin : proof->block.id;
        p.from = proof->block.from;
    } else if (source != PROOF_COPY) {
        const ds4_dflash_draft *d = g_ds4_family->stage.dflash(s);
        if (!d || !d->dw || d->ctx_end != pos) {
            ds4_restore_diag_fail();
            return (spec_proof_proposal){0};
        }
        p.from = ds4_dflash_context_start(d, pos);
    }
    if (source != PROOF_COPY) snprintf(from, sizeof(from), "%u", p.from);
    char ids[DS4_SPEC_WINDOW_MAX * 12 + 1];
    if (!spec_proof_token_ids(ids, sizeof(ids), picks, count)) {
        ds4_restore_diag_fail();
        return (spec_proof_proposal){0};
    }
    ds4_restore_diag_emit("\"kind\":\"proposal\",\"proposal\":\"%016llx\",\"origin\":\"%016llx\","
                          "\"source\":\"%s\",\"pos\":%u,\"from\":%s,\"parent\":%d,\"proposed\":%u,\"picks\":[%s]",
                          (unsigned long long)p.id, (unsigned long long)p.origin,
                          spec_proof_source_name(source), pos, from, parent, count, ids);
    return p;
}

static void spec_proof_discard(spec_proof_proposal *p, const char *reason) {
    if (p->id)
        ds4_restore_diag_note("\"kind\":\"discard\",\"proposal\":\"%016llx\",\"source\":\"%s\","
                              "\"pos\":%u,\"reason\":\"%s\"",
                              (unsigned long long)p->id, spec_proof_source_name(p->source), p->pos, reason);
    p->id = 0;
}

void ds4_spec_diag_finish(void) {
    const uint64_t epoch = ds4_restore_diag_request_epoch();
    if (epoch && request_proof.epoch == epoch)
        spec_proof_discard(&request_proof.pending, "request-end");
}

static void spec_proof_verify(const ds4_session *s, const spec_proof_proposal *p, uint32_t pos,
                              const int *tokens, uint32_t offered, uint32_t kept, bool copies) {
    if (!p->id || p->pos != pos || p->parent != tokens[0] || offered - 1u > p->count ||
        (p->source == PROOF_COPY) != copies || p->source == PROOF_SHADOW) {
        ds4_restore_diag_fail();
        return;
    }
    if (!ds4_restore_diag_admit()) return;
    char ids[(DS4_SPEC_PIPE_MAX_DRAFTS + 1u) * 12u + 1u];
    if (!spec_proof_token_ids(ids, sizeof(ids), tokens, offered)) {
        ds4_restore_diag_fail();
        return;
    }
    const uint64_t remote_bytes = (uint64_t)kept * ds4_session_dflash_capture_row_values(s, false) * sizeof(float);
    ds4_restore_diag_emit("\"kind\":\"verify\",\"proposal\":\"%016llx\",\"source\":\"%s\","
                          "\"pos\":%u,\"kept\":%u,\"rejected\":%u,\"remoteCaptureBytes\":%llu,\"tokens\":[%s]",
                          (unsigned long long)p->id, spec_proof_source_name(p->source),
                          pos, kept, offered - kept, (unsigned long long)remote_bytes, ids);
    ds4_session_dflash_diag_capture(s, pos, 0u, kept);
}

static void spec_window_draft(const ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops,
                              void *ctx, const int *next_tokens, uint32_t n, uint32_t pos, uint32_t ctx_cap,
                              uint32_t max) {
    win->n = 0;
    win->copies = false;
    win->parent = next_tokens[n - 1u];
    spec_proof *proof = ops->pipeline && ds4_restore_diag_request_active() ? spec_proof_for(win) : NULL;
    const uint32_t left = spec_window_block_reuse(win, next_tokens, n);
    if (max == 0u || pos + n >= ctx_cap) return;
    const bool by_cost = spec_window_by_cost(ops);
    const bool routed = by_cost && ops->pipeline;
    const double base = routed || spec_cost_slope_on() ? spec_cost_base(win) : 0.0;
    const uint32_t fixed = spec_window_fixed_depth();
    uint32_t want = by_cost ? spec_cost_pick(win, max, base)
                  : (ops->full_depth && fixed == 0u) ? max
                  : spec_window_depth(win);
    if (want > max) want = max;
    const uint32_t at = pos + n;
    int gate = ops->guard && spec_window_may_step_alone(ops) ? spec_guard_gate(win, routed, at) : SPEC_GUARD_RULE;
    bool forced = false, shadow = false;
    if (gate != SPEC_GUARD_TRIAL && spec_window_may_step_alone(ops)) {
        const uint32_t pays = spec_window_pays(win, want, max, by_cost, routed, ops->guard, ops->pipeline,
                                               spec_shadow_price(win, ops, routed), &forced, &shadow);
        if (gate == SPEC_GUARD_ALONE && pays != 0u && !forced) {
            if (win->guard_wait < win->guard_backoff) return;
            spec_guard_trial(win, at);
        }
        if (pays == 0u) return;
        if (routed || (by_cost && !forced && pays > want)) {
            want = pays;
        } else if (forced && by_cost && win->ms[want] > 0.0) {
            const uint32_t best = spec_cost_best(win, max, -1.0, base);
            if (want > best) want = best;
        }
    }
    if (shadow) {
        win->block_n = win->block_offered = 0;
        win->shadow_due = true;
        win->shadow_ask = max;
        return;
    }
    int copy[DS4_SPEC_WINDOW_MAX - 1u];
    uint32_t n_copy = spec_window_copy(s, win->parent, copy, max);
    if (by_cost && n_copy) {
        const uint32_t best = spec_cost_best(win, max, win->copy_rate < 0.99 ? win->copy_rate : 0.99, base);
        if (n_copy > best) n_copy = best;
    }
    const bool use_copy = n_copy > (ops->draft ? want : 0u);
    if (!use_copy && left) {
        win->n = left < want ? left : want;
        win->block_n = left;
        win->block_offered = win->n;
        memcpy(win->drafts, win->block, (size_t)win->n * sizeof(int));
        win->reused++;
        if (proof) proof->pending = spec_proof_offer(proof, s, PROOF_REUSE, at, win->parent, win->drafts, win->n);
        return;
    }
    if (proof) proof->block.id = 0;
    if (ops->draft) {
        const bool holds = ops->holds && ops->logits && s->spec_sampling;
        const bool ahead = ops->block_drafts && spec_window_spare() && !holds && !use_copy;
        uint32_t ask = use_copy ? 1u : ahead ? want + 2u : want;
        if (ask > max) ask = max;
        const uint32_t made = ops->draft(ctx, next_tokens, n, pos, win->drafts, ask);
        win->n = made < want ? made : want;
        if (ahead && made >= win->n + 2u) {
            memcpy(win->block, win->drafts, (size_t)made * sizeof(int));
            win->block_n = made;
            win->block_offered = win->n;
        }
        if (proof && made) {
            if (use_copy) {
                spec_proof_proposal skipped = spec_proof_offer(proof, s, PROOF_DFLASH, at, win->parent, win->drafts, made);
                spec_proof_discard(&skipped, "copy-selected");
            } else {
                proof->pending = spec_proof_offer(proof, s, PROOF_DFLASH, at, win->parent, win->drafts, win->n);
                if (win->block_n) proof->block = proof->pending;
            }
        }
    }
    if (use_copy) {
        memcpy(win->drafts, copy, (size_t)n_copy * sizeof(copy[0]));
        win->n = n_copy;
        win->copies = true;
        if (proof) proof->pending = spec_proof_offer(proof, s, PROOF_COPY, at, win->parent, win->drafts, win->n);
    }
}

bool ds4_verify_expert_overlap_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_VERIFY_EXPERT_OVERLAP") != NULL;
    return on != 0;
}

void ds4_verify_expert_overlap_note(const int32_t *selected, uint32_t rows, uint32_t slots, const char *who) {
    enum { ROWS_MAX = 64, IDS_MAX = 4096 };
    static uint64_t notes[ROWS_MAX + 1], distinct_sum[ROWS_MAX + 1];
    if (!selected || rows < 2u || rows > ROWS_MAX || slots == 0u) return;
    uint64_t seen[IDS_MAX / 64] = {0};
    uint32_t distinct = 0;
    for (uint32_t i = 0; i < rows * slots; i++) {
        const int32_t id = selected[i];
        if (id < 0 || id >= IDS_MAX || (seen[id >> 6] >> (id & 63)) & 1u) continue;
        seen[id >> 6] |= 1ull << (id & 63);
        distinct++;
    }
    distinct_sum[rows] += distinct;
    if (++notes[rows] % 256u == 0u)
        fprintf(stderr, "ds4: %s verify expert overlap: %u rows, %llu layer blocks, %.2f distinct experts of %u slots\n",
                who, rows, (unsigned long long)notes[rows], (double)distinct_sum[rows] / (double)notes[rows],
                rows * slots);
}

uint32_t ds4_spec_block_rows(const ds4_session *s, const int *toks, uint32_t n) {
    if (!s || !s->block_limit || !toks || n == 0u) return n;
    const int rows = s->block_limit(s->block_limit_ud, toks, (int)n);
    return rows <= 0 ? 0u : (uint32_t)rows < n ? (uint32_t)rows : n;
}

bool ds4_spec_block_takes(const ds4_session *s, const int *toks, uint32_t kept, int token) {
    if (!s || !s->block_limit || !toks) return true;
    int block[DS4_SPEC_KEEP_MAX + 2u];
    if (kept + 1u > sizeof(block) / sizeof(block[0])) return true;
    memcpy(block, toks, (size_t)kept * sizeof(block[0]));
    block[kept] = token;
    return ds4_spec_block_rows(s, block, kept + 1u) > kept;
}

static int spec_check_token(ds4_session *s, int tok, const int *toks, uint32_t row) {
    if (vocab_token_is_generation_stop(&s->engine->vocab, tok) ||
        (s->spec_exclude_stop && ds4_token_is_stop_for_think_mode(s->engine, tok, s->spec_think_mode))) return 0;
    const ds4_spec_sampling *sp = s->spec_sampling;
    uint64_t greedy_rng = 0;
    uint64_t *rng = sp ? sp->rng : &greedy_rng;
    const uint64_t rng_before = *rng;
    const float temp = sp ? sp->temperature : 0.0f, top_p = sp ? sp->top_p : 1.0f;
    const int top_k = sp ? sp->top_k : 0;
    const float min_p = sp ? sp->min_p : 0.0f;
    const int target = s->spec_exclude_stop ?
        ds4_session_sample_ignoring_stop(s, temp, top_k, top_p, min_p, rng, s->spec_think_mode) :
        ds4_session_sample(s, temp, top_k, top_p, min_p, rng);
    if (target < 0) return -1;
    if (target == tok) return 1;
    if (!sp) return 0;
    if (vocab_token_is_generation_stop(&s->engine->vocab, target) ||
        !ds4_spec_block_takes(s, toks, row, target)) *sp->rng = rng_before;
    else ds4_spec_hold_next(s, target);
    return 0;
}

int ds4_spec_check_steps(ds4_session *s, const int *toks, uint32_t rows,
                         int *accepted, char *err, size_t errlen) {
    uint32_t keep = 0;
    while (keep < rows) {
        const int tok = toks[keep];
        if (keep) {
            const int judged = spec_check_token(s, tok, toks, keep);
            if (judged < 0 && errlen)
                snprintf(err, errlen, "could not judge a streamed draft at position %d", ds4_session_pos(s));
            if (judged <= 0) return judged < 0 ? -1 : (int)keep;
        }
        if (ds4_session_eval(s, tok, err, errlen) != 0) return -1;
        accepted[keep++] = tok;
    }
    return (int)keep;
}

static void spec_round_prepare(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                               int first_token, uint32_t pos, uint32_t ctx_cap, uint32_t rows, int accepted_cap,
                               ds4_spec_greedy_round *round) {
    uint32_t W = rows < DS4_SPEC_WINDOW_MAX ? rows : DS4_SPEC_WINDOW_MAX;
    if ((uint32_t)accepted_cap < W) W = (uint32_t)accepted_cap;
    if (W == 0u) W = 1u;
    spec_cost_reset_for_pos(win, pos);
    if (win->n && win->parent != first_token) win->n = 0;
    spec_shadow_check(win, first_token, pos);
    if (win->draw_drafts) {
        win->draw_drafts = false;
        if (pos > 0u) {
            const double d0 = now_sec();
            spec_window_draft(s, win, ops, ctx, &first_token, 1u, pos - 1u, ctx_cap, W - 1u);
            win->pending_draft_ms = (now_sec() - d0) * 1000.0;
            win->draft_s += now_sec() - d0;
        }
    }
    uint32_t T = 1u + (win->n < W - 1u ? win->n : W - 1u);
    while (T > 1u && pos + T > ctx_cap) T--;
    int *toks = round->tokens;
    toks[0] = first_token;
    for (uint32_t i = 1; i < T; i++) toks[i] = win->drafts[i - 1u];
    const uint32_t limit = ds4_spec_block_rows(s, toks, T);
    const bool limited = limit < T;
    if (limited) T = limit > 0u ? limit : 1u;
    round->pos = pos;
    round->ctx_cap = ctx_cap;
    round->width = W;
    round->rows = ops->chunk >= 2u ? T : 1u;
    round->started = now_sec();
    round->limited = limited;
    round->copies = win->copies;
    round->probe = win->probing;
    round->drafts_ms = win->pending_draft_ms;
    if (round->rows >= 2u && win->shadow_live) spec_shadow_drop(win);
    win->n = 0;
}

static int spec_round_plain(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                            const ds4_spec_greedy_round *round, int next, int *accepted) {
    const double plain_ms = (now_sec() - round->started) * 1000.0;
    spec_cost_plain(win, plain_ms);
    if (!win->shadow_live) spec_shadow_drop(win);
    win->shadow_due = false;
    win->plain++;
    accepted[0] = round->tokens[0];
    if (ops->logits && s->spec_sampling && ops->holds) {
        win->draw_drafts = true;
        return 1;
    }
    const double t1 = now_sec();
    if (next >= 0) spec_window_draft(s, win, ops, ctx, &next, 1u, round->pos, round->ctx_cap, round->width - 1u);
    win->pending_draft_ms = (now_sec() - t1) * 1000.0;
    win->draft_s += now_sec() - t1;
    return 1;
}

bool ds4_spec_greedy_stop(const ds4_session *s, const ds4_decode_mask *mask, int token) {
    return mask && mask->exclude_stop ?
        token == mask->eos_token || ds4_token_is_stop_for_think_mode(s->engine, token, mask->think_mode) :
        vocab_token_is_generation_stop(&s->engine->vocab, token);
}

static uint32_t spec_greedy_kept(const ds4_session *s, const ds4_decode_mask *mask, const int *tokens,
                                 const int32_t *winners, uint32_t start, uint32_t count, uint32_t rows) {
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t n = start + i + 1u;
        if (n == rows || winners[i] != tokens[n] || ds4_spec_greedy_stop(s, mask, tokens[n]))
            return n;
    }
    return 0u;
}

uint32_t ds4_spec_greedy_prefix(const ds4_session *s, const ds4_decode_mask *mask, const int *tokens,
                                const int32_t *winners, uint32_t rows) {
    return spec_greedy_kept(s, mask, tokens, winners, 0, rows, rows);
}

static int spec_round_verified(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                               const ds4_spec_greedy_round *round, uint32_t kept, uint32_t done, uint32_t forwards,
                               int next, int replacement, int *accepted, char *err, size_t errlen) {
    const uint32_t pos = round->pos, ctx_cap = round->ctx_cap, W = round->width, T = round->rows;
    const int *toks = round->tokens;
    const double t0 = round->started, drafts_ms = round->drafts_ms;
    const bool copies = round->copies, limited = round->limited, probe = round->probe;
    const bool holds = ops->logits && s->spec_sampling && ops->holds;
    if (next < 0 ||
        (ops->ranks && !ds4_tp_send_verify_commit(s->engine->tp.ctx,
                                                  kept == done ? DS4_TP_VERIFY_COMMIT_FULL
                                                               : DS4_TP_VERIFY_COMMIT_PREFIX,
                                                  (int32_t)kept)) ||
        !ops->keep(ctx, pos, kept, done, next)) {
        if (errlen) snprintf(err, errlen, "speculative window: keeping the verified rows failed");
        s->checkpoint_valid = false;
        return -1;
    }
    for (uint32_t i = 0; i < kept; i++) {
        token_vec_push(&s->checkpoint, toks[i]);
        accepted[i] = toks[i];
    }
    s->checkpoint_valid = true;
    int held = -1;
    if (replacement >= 0 && !ds4_spec_block_takes(s, toks, kept, replacement)) {
        held = replacement;
        replacement = -1;
    }
    const bool held_next = replacement >= 0 && holds;
    if (held_next) {
        ds4_spec_hold_next(s, replacement);
        replacement = -1;
    }
    if (replacement >= 0) {
        const double cycle_ms = (now_sec() - t0) * 1000.0 + drafts_ms;
        if (!copies && !limited) {
            spec_cost_observe(win, T - 1u, kept - 1u);
            if (win->cycles ||
                (spec_cost_cold_fix_on() && win->plain_ms > 0.0 && cycle_ms <= 2.2 * win->plain_ms))
                spec_cost_time(win, T - 1u, cycle_ms, drafts_ms);
        }
        int after = -1;
        if (!ops->plain(ctx, replacement, pos + kept, &after, err, errlen)) return -1;
        spec_cost_pass(win, 1u);
        spec_guard_note(win, ops, probe, cycle_ms, T - 1u, kept, copies);
        accepted[kept] = replacement;
        win->cycles++;
        win->forwards += forwards;
        win->drafted += T - 1u;
        win->kept += kept - 1u;
        win->hist[kept - 1u]++;
        win->verify_s += now_sec() - t0;
        if (!copies && !limited && !spec_window_by_cost(ops))
            spec_window_learn(win, ops->pair, T - 1u, kept - 1u);
        const double t1 = now_sec();
        if (after >= 0) spec_window_draft(s, win, ops, ctx, &after, 1u, pos + kept, ctx_cap, W - 1u);
        win->pending_draft_ms = (now_sec() - t1) * 1000.0;
        win->draft_s += now_sec() - t1;
        return (int)kept + 1;
    }
    const double t1 = now_sec();
    int next_tokens[DS4_SPEC_WINDOW_MAX];
    for (uint32_t i = 1; i < kept; i++) next_tokens[i - 1u] = toks[i];
    next_tokens[kept - 1u] = next;
    if (copies) {
        win->copy_cycles++;
        win->copy_drafted += T - 1u;
        win->copy_kept += kept - 1u;
        win->copy_rate = 0.8 * win->copy_rate + 0.2 * (double)(kept - 1u) / (double)(T - 1u);
    } else if (!limited) {
        const double cycle_ms = (t1 - t0) * 1000.0 + drafts_ms;
        spec_cost_observe(win, T - 1u, kept - 1u);
        if (win->cycles ||
            (spec_cost_cold_fix_on() && win->plain_ms > 0.0 && cycle_ms <= 2.2 * win->plain_ms))
            spec_cost_time(win, T - 1u, cycle_ms, drafts_ms);
        if (!spec_window_by_cost(ops)) spec_window_learn(win, ops->pair, T - 1u, kept - 1u);
    }
    spec_guard_note(win, ops, probe, (t1 - t0) * 1000.0 + drafts_ms, T - 1u, kept, copies);
    const uint64_t reused = win->reused;
    if (holds) {
        win->n = 0;
        win->draw_drafts = true;
    } else {
        spec_window_draft(s, win, ops, ctx, next_tokens, kept, pos, ctx_cap, W - 1u);
    }
    const double t2 = now_sec();
    win->pending_draft_ms = (t2 - t1) * 1000.0 + (win->reused != reused ? drafts_ms : 0.0);
    win->cycles++;
    win->forwards += forwards;
    win->drafted += T - 1u;
    win->kept += kept - 1u;
    if (kept == T) win->full++;
    win->hist[kept - 1u]++;
    win->verify_s += t1 - t0;
    win->draft_s += t2 - t1;
    if (spec_window_trace()) {
        fprintf(stderr, "ds4: spec window pos=%u kept=%u/%u forwards=%u verify=%.2fms draft=%.2fms next=%u",
                pos, kept, T, forwards, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, win->n);
        for (uint32_t i = 1; i < T && i <= kept; i++)
            fprintf(stderr, "%s%d", i == 1u ? " kept=" : " ", toks[i]);
        fprintf(stderr, "%s%s\n", held_next ? " +residual held" : "", limited ? " (cut by the caller's rule)" : "");
    }
    if (held >= 0) {
        accepted[kept] = held;
        return (int)kept + 1;
    }
    return (int)kept;
}

static int spec_window_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                             int first_token, uint32_t pos, uint32_t ctx_cap, uint32_t rows,
                             int *accepted, int accepted_cap, char *err, size_t errlen) {
    if (!accepted || accepted_cap <= 0) return 0;
    ds4_spec_greedy_round round;
    spec_round_prepare(s, win, ops, ctx, first_token, pos, ctx_cap, rows, accepted_cap, &round);
    const uint32_t T = round.rows;
    if (T == 1u) {
        int next = -1;
        if (!ops->plain(ctx, first_token, pos, &next, err, errlen)) return -1;
        return spec_round_plain(s, win, ops, ctx, &round, next, accepted);
    }
    const int *toks = round.tokens;
    const ds4_spec_sampling *sp = ops->logits ? s->spec_sampling : NULL;
    const uint32_t chunk = ops->chunk < DS4_SPEC_WINDOW_CHUNK ? ops->chunk : DS4_SPEC_WINDOW_CHUNK;
    if (ops->begin && !ops->begin(ctx, pos, T)) {
        if (errlen) snprintf(err, errlen, "speculative window: saving the state failed");
        s->checkpoint_valid = false;
        return -1;
    }
    int32_t argmax[DS4_SPEC_WINDOW_CHUNK];
    uint32_t done = 0, kept = 0, forwards = 0;
    int next = -1;
    ds4_spec_draws draws;
    int replacement = -1;
    float *row = NULL;
    if (sp) {
        ds4_spec_draws_fill(&draws, sp, T - 1u);
        if (!s->sample_probs) s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
        row = xmalloc((size_t)DS4_N_VOCAB * sizeof(row[0]));
    }
    while (done < T && kept == 0u) {
        const uint32_t c = T - done < chunk ? T - done : chunk;
        for (uint32_t i = 0; i < c; i++) argmax[i] = -1;
        if ((ops->ranks && (done != 0u ||
                            !ds4_tp_send_verify(s->engine->tp.ctx, s->tp_session_id, toks + done, c))) ||
            !ops->forward(ctx, toks + done, pos, done, c, argmax)) {
            if (errlen) snprintf(err, errlen, "speculative window: the verify forward failed");
            s->checkpoint_valid = false;
            return -1;
        }
        forwards++;
        if (!sp) {
            kept = spec_greedy_kept(s, NULL, toks, argmax, done, c, T);
            if (kept) next = argmax[kept - done - 1u];
            done += c;
            continue;
        }
        for (uint32_t i = 0; i < c && kept == 0u; i++) {
            const uint32_t r = done + i;
            if (r + 1u < T && !vocab_token_is_generation_stop(&s->engine->vocab, toks[r + 1u])) {
                int k = -1;
                if (ops->logits(ctx, r, row))
                    k = ds4_spec_keep_sampled(&draws, r, row, DS4_N_VOCAB, toks + r + 1u, 1u,
                                              s->sample_probs, &replacement);
                if (k < 0) {
                    free(row);
                    if (errlen) snprintf(err, errlen, "speculative window: exact sampling's target distribution failed");
                    s->checkpoint_valid = false;
                    return -1;
                }
                if (k == 0) {
                    kept = r + 1u;
                    next = argmax[i];
                }
                continue;
            }
            kept = r + 1u;
            next = argmax[i];
        }
        done += c;
    }
    free(row);
    return spec_round_verified(s, win, ops, ctx, &round, kept, done, forwards, next, replacement,
                               accepted, err, errlen);
}

static void spec_window_gap_start(ds4_spec_window *win) {
    if (win->last_end > 0.0 && win->plain_ms > 0.0) {
        const double gap_ms = (now_sec() - win->last_end) * 1000.0;
        if (gap_ms >= 0.0 && gap_ms < win->plain_ms)
            win->out_ms = win->out_ms == 0.0 ? gap_ms : win->out_ms + 0.2 * (gap_ms - win->out_ms);
    }
}

static int spec_window_gap_end(ds4_spec_window *win, int n) {
    win->last_end = n > 0 ? now_sec() : 0.0;
    return n;
}

void ds4_spec_greedy_prepare(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx, int first,
                             uint32_t pos, uint32_t ctx_cap, uint32_t rows, int accepted_cap,
                             ds4_spec_greedy_round *round) {
    ds4_spec_window *win = &s->spec_window;
    spec_window_gap_start(win);
    spec_round_prepare(s, win, ops, ctx, first, pos, ctx_cap, rows, accepted_cap, round);
    round->forwards = 0;
}

int ds4_spec_greedy_finish(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx,
                           const ds4_spec_greedy_round *round, const int32_t *argmax,
                           const ds4_decode_mask *mask, int *accepted, char *err, size_t errlen) {
    ds4_spec_window *win = &s->spec_window;
    const uint32_t kept = ds4_spec_greedy_prefix(s, mask, round->tokens, argmax, round->rows);
    const int n = round->rows == 1u ? spec_round_plain(s, win, ops, ctx, round, argmax[0], accepted) :
        spec_round_verified(s, win, ops, ctx, round, kept, round->rows, round->forwards, argmax[kept - 1u], -1,
                            accepted, err, errlen);
    return spec_window_gap_end(win, n);
}

int ds4_spec_window_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                          int first_token, uint32_t pos, uint32_t ctx_cap, uint32_t rows,
                          int *accepted, int accepted_cap, char *err, size_t errlen) {
    spec_window_gap_start(win);
    return spec_window_gap_end(win, spec_window_cycle(s, win, ops, ctx, first_token, pos, ctx_cap, rows, accepted,
                                                      accepted_cap, err, errlen));
}

int ds4_spec_window_step(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx, uint32_t pos, uint32_t ctx_cap,
                         uint32_t rows, const ds4_spec_sampling *sp, int first_token, int *accepted,
                         int accepted_cap, char *err, size_t errlen) {
    if (!accepted || accepted_cap <= 0) return 0;
    const bool head_drafts = s->distributed && ds4_session_stage_spec_ready(s);
    if (ops || head_drafts) {
        s->spec_sampling = sp && sp->rng && sp->temperature > 0.0f ? sp : NULL;
        const int n = head_drafts
            ? ds4_spec_pipeline_cycle(s, first_token, ctx_cap, accepted, accepted_cap, err, errlen)
            : ops->pipeline
            ? ds4_spec_dflash_pipeline_cycle(s, &s->spec_window, ops, ctx, first_token, ctx_cap, rows, accepted,
                                             accepted_cap, err, errlen)
            : ds4_spec_window_cycle(s, &s->spec_window, ops, ctx, first_token, pos, ctx_cap, rows, accepted,
                                    accepted_cap, err, errlen);
        s->spec_sampling = NULL;
        if (head_drafts || n != 0) return n;
    }
    if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    return 1;
}

void ds4_spec_window_draft_counts(const ds4_session *s, uint64_t *cycles, uint64_t *proposed) {
    *cycles = s->spec_window.cycles;
    *proposed = s->spec_window.drafted;
}

int ds4_spec_tp_worker_verify(ds4_session *s, const int *tokens, int n, uint32_t pos, uint32_t ctx_cap,
                              uint32_t max_rows, const char *who,
                              bool (*run)(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n),
                              bool (*keep)(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran),
                              char *err, size_t errlen) {
    bool tokens_ok = n >= 2 && n <= (int)max_rows && pos == (uint32_t)s->checkpoint.len &&
                     pos + (uint32_t)n <= ctx_cap;
    for (int i = 0; tokens_ok && i < n; i++) tokens_ok = tokens[i] >= 0 && tokens[i] < (int)DS4_N_VOCAB;
    if (!tokens_ok) {
        if (errlen) snprintf(err, errlen, "tp: a %s verify block of %d rows at %u", who, n, pos);
        s->checkpoint_valid = false;
        return 1;
    }
    const bool ran = run(s, tokens, pos, (uint32_t)n);
    int32_t mode = 0, kept = 0;
    if (!ds4_tp_recv_verify_commit(s->engine->tp.ctx, &mode, &kept)) {
        if (errlen) snprintf(err, errlen, "tp: verify commit frame missing");
        s->checkpoint_valid = false;
        return 1;
    }
    if (!ran || kept < 1 || kept > n || !keep(s, pos, (uint32_t)kept, (uint32_t)n)) {
        if (errlen) snprintf(err, errlen, "tp: the %s verify of %d rows at %u failed (the leader kept %d)",
                             who, n, pos, (int)kept);
        s->checkpoint_valid = false;
        return 1;
    }
    for (int i = 0; i < kept; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return 0;
}

void ds4_spec_window_print(const ds4_spec_window *win, const char *who) {
    if (!win || (!win->cycles && !win->plain)) return;
    char hist[256] = {0};
    size_t used = 0;
    for (uint32_t i = 0; i < DS4_SPEC_WINDOW_MAX && used + 24 < sizeof(hist); i++) {
        if (!win->hist[i]) continue;
        used += (size_t)snprintf(hist + used, sizeof(hist) - used, "%s%u:%" PRIu64, used ? " " : "", i,
                                 win->hist[i]);
    }
    const double cycles = win->cycles ? (double)win->cycles : 1.0;
    char depth[48];
    if (win->cost_cycles) snprintf(depth, sizeof(depth), "depth=cost");
    else snprintf(depth, sizeof(depth), "depth=%u rate=%.2f", spec_window_depth(win), win->rate);
    fprintf(stderr,
            "ds4: %s verify window: rows=%u cycles=%" PRIu64 " forwards=%" PRIu64 " kept=%" PRIu64 "/%" PRIu64
            " (%.1f%%) full=%" PRIu64 " plain=%" PRIu64 " skipped=%" PRIu64 " shadows=%" PRIu64 " closes=%" PRIu64
            " trials=%" PRIu64 " reused=%" PRIu64 " %s copies=%" PRIu64 " kept=%" PRIu64 "/%" PRIu64
            " verify=%.2fms draft=%.2fms kept_a_cycle=[%s]\n",
            who, ds4_spec_window_rows(), win->cycles, win->forwards, win->kept, win->drafted,
            win->drafted ? 100.0 * (double)win->kept / (double)win->drafted : 0.0,
            win->full, win->plain, win->skipped, win->shadows, win->guard_closes, win->guard_epochs, win->reused,
            depth, win->copy_cycles, win->copy_kept,
            win->copy_drafted, 1000.0 * win->verify_s / cycles, 1000.0 * win->draft_s / cycles, hist);
}

void ds4_spec_held_print(const ds4_spec_held *h, const char *who) {
    const uint64_t dropped = h->dropped_match + h->dropped_commits + h->dropped_state + h->dropped_other;
    if (!h->taken && !h->refused && !dropped) return;
    fprintf(stderr, "ds4: %s held rounds: %" PRIu64 " taken, %" PRIu64 " refused, dropped %" PRIu64
            " (first token or rows %" PRIu64 ", a commit between %" PRIu64 ", graph state %" PRIu64
            ", unused %" PRIu64 ")\n", who, h->taken, h->refused, dropped,
            h->dropped_match, h->dropped_commits, h->dropped_state, h->dropped_other);
}

#ifndef DS4_NO_GPU

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    uint64_t blocks_per_row;
    uint32_t src_type;
    const int32_t *ids;
} draft_head_q4_ctx;

static void draft_head_q4_block(const float *x, uint8_t *d) {
    float amax = 0.0f, vmax = 0.0f;
    for (int j = 0; j < 32; j++) {
        if (fabsf(x[j]) > amax) { amax = fabsf(x[j]); vmax = x[j]; }
    }
    const float dq = vmax / -8.0f, id = dq != 0.0f ? 1.0f / dq : 0.0f;
    const uint16_t dh = f32_to_f16(dq);
    memcpy(d, &dh, 2);
    for (int j = 0; j < 16; j++) {
        int q0 = (int)(x[j] * id + 8.5f), q1 = (int)(x[j + 16] * id + 8.5f);
        if (q0 > 15) q0 = 15;
        if (q1 > 15) q1 = 15;
        d[2 + j] = (uint8_t)(q0 | (q1 << 4));
    }
}

static void draft_head_q4_worker(void *vctx, uint64_t r0, uint64_t r1) {
    const draft_head_q4_ctx *c = vctx;
    const uint64_t blocks = c->blocks_per_row;
    if (c->src_type == DS4_TENSOR_Q6_K) {
        const uint64_t sblocks = blocks / 8u;
        const uint64_t row_bytes = sblocks * sizeof(block_q6_K);
        for (uint64_t r = r0; r < r1; r++) {
            const uint64_t row = c->ids ? (uint64_t)c->ids[r] : r;
            const uint8_t *src = c->src + row * row_bytes;
            uint8_t *dst = c->dst + r * blocks * 18u;
            for (uint64_t sb = 0; sb < sblocks; sb++) {
                block_q6_K blk;
                memcpy(&blk, src + sb * sizeof(block_q6_K), sizeof(blk));
                const float d = f16_to_f32(blk.d);
                float x[256];
                for (int h = 0; h < 2; h++) {
                    const uint8_t *qlp = blk.ql + 64 * h;
                    const uint8_t *qhp = blk.qh + 32 * h;
                    const int8_t *scp = blk.scales + 8 * h;
                    float *yp = x + 128 * h;
                    for (int l = 0; l < 32; l++) {
                        const int is = l / 16;
                        const int q1 = (int)((qlp[l] & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = (int)((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = (int)((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = (int)((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                        yp[l +  0] = d * (float)scp[is + 0] * (float)q1;
                        yp[l + 32] = d * (float)scp[is + 2] * (float)q2;
                        yp[l + 64] = d * (float)scp[is + 4] * (float)q3;
                        yp[l + 96] = d * (float)scp[is + 6] * (float)q4;
                    }
                }
                for (int sub = 0; sub < 8; sub++)
                    draft_head_q4_block(x + sub * 32, dst + (sb * 8u + (uint64_t)sub) * 18u);
            }
        }
        return;
    }
    const uint64_t block_bytes = c->src_type == DS4_TENSOR_BF16 ? 64u : 34u;
    for (uint64_t r = r0; r < r1; r++) {
        const uint64_t row = c->ids ? (uint64_t)c->ids[r] : r;
        const uint8_t *src = c->src + row * blocks * block_bytes;
        uint8_t *dst = c->dst + r * blocks * 18u;
        for (uint64_t b = 0; b < blocks; b++) {
            float x[32];
            if (c->src_type == DS4_TENSOR_BF16) {
                const uint8_t *s = src + b * 64u;
                for (int j = 0; j < 32; j++) {
                    uint16_t u;
                    memcpy(&u, s + j * 2, 2);
                    const uint32_t bits = (uint32_t)u << 16;
                    memcpy(&x[j], &bits, 4);
                }
            } else {
                const uint8_t *s = src + b * 34u;
                uint16_t h;
                memcpy(&h, s, 2);
                const float d8 = f16_to_f32(h);
                for (int j = 0; j < 32; j++) x[j] = d8 * (float)(int8_t)s[2 + j];
            }
            draft_head_q4_block(x, dst + b * 18u);
        }
    }
}

typedef struct {
    int32_t *ids;
    uint32_t n, cap;
} draft_head_selection;

static draft_head_selection draft_head_file_ids(const char *path, uint32_t V, const char *who) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "ds4: %s draft vocabulary %s: %s\n", who, path, strerror(errno));
        return (draft_head_selection){0};
    }
    draft_head_selection selected = {0};
    uint8_t *seen = calloc(((size_t)V + 7u) / 8u, 1);
    bool ok = seen != NULL;
    long long v;
    while (ok && fscanf(fp, "%lld", &v) == 1) {
        if (v < 0 || v >= V) continue;
        const uint32_t id = (uint32_t)v;
        const uint8_t bit = (uint8_t)(1u << (id % 8u));
        if (seen[id / 8u] & bit) continue;
        if (selected.n == V - 1u) {
            selected.n++;
            break;
        }
        if (selected.n == selected.cap) {
            uint32_t cap = selected.cap ? selected.cap * 2u : 64u;
            if (cap >= V) cap = V - 1u;
            int32_t *ids = realloc(selected.ids, (size_t)cap * sizeof(*ids));
            if (!ids) {
                ok = false;
                break;
            }
            selected.ids = ids;
            selected.cap = cap;
        }
        seen[id / 8u] |= bit;
        selected.ids[selected.n++] = (int32_t)id;
    }
    fclose(fp);
    free(seen);
    if (ok && (selected.n == 0u || selected.n == V)) {
        fprintf(stderr, "ds4: %s draft vocabulary %s: need 1..%u distinct ids (got %u)\n",
                who, path, V - 1u, selected.n);
        ok = false;
    }
    if (ok) return selected;
    free(selected.ids);
    return (draft_head_selection){0};
}

static draft_head_selection draft_head_base_ids(const ds4_vocab *vocab, uint32_t V, const char *who) {
    int32_t named[25];
    uint32_t extra = 0;
    if (vocab && V > 65536u) {
        const int candidates[] = {
            vocab->bos_id, vocab->eos_id, vocab->system_id, vocab->user_id, vocab->assistant_id,
            vocab->observation_id, vocab->sop_id, vocab->think_start_id, vocab->think_end_id,
            vocab->tool_call_start_id, vocab->tool_call_end_id, vocab->tool_response_start_id,
            vocab->tool_response_end_id, vocab->arg_key_start_id, vocab->arg_key_end_id,
            vocab->arg_value_start_id, vocab->arg_value_end_id, vocab->dsml_id, vocab->im_start_id,
            vocab->im_end_id, vocab->endoftext_id, vocab->start_id, vocab->message_id, vocab->eom_id,
            vocab->eot_id,
        };
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            const int id = candidates[i];
            if (id < 65536 || (uint32_t)id >= V) continue;
            uint32_t j = 0;
            while (j < extra && named[j] != id) j++;
            if (j == extra) named[extra++] = id;
        }
    }
    const uint32_t n = 65536u + extra;
    if (n >= V) {
        fprintf(stderr, "ds4: %s draft head: the base rule keeps every row; the full head stays\n", who);
        return (draft_head_selection){0};
    }
    int32_t *ids = malloc((size_t)n * sizeof(*ids));
    if (!ids) return (draft_head_selection){0};
    for (uint32_t i = 0; i < 65536u; i++) ids[i] = (int32_t)i;
    memcpy(ids + 65536u, named, (size_t)extra * sizeof(*ids));
    return (draft_head_selection){ ids, n, n };
}

static ds4_gpu_tensor *draft_head_rows(const ds4_model *m, const ds4_tensor *w, const int32_t *ids, uint64_t n,
                                       bool q4, uint64_t bytes) {
    uint8_t *staging = malloc(bytes);
    ds4_gpu_tensor *head = staging ? ds4_gpu_tensor_alloc(bytes) : NULL;
    if (head) {
        const uint8_t *src = (const uint8_t *)m->map + w->abs_offset;
        const uint64_t blocks = w->dim[0] / 32u;
        if (q4) {
            draft_head_q4_ctx ctx = { src, staging, blocks, w->type, ids };
            ds4_parallel_for(n, draft_head_q4_worker, &ctx);
        } else {
            const uint64_t row_bytes = blocks * 34u;
            for (uint64_t i = 0; i < n; i++)
                memcpy(staging + i * row_bytes, src + (uint64_t)ids[i] * row_bytes, row_bytes);
        }
        if (!ds4_gpu_tensor_write(head, 0, staging, bytes)) {
            ds4_gpu_tensor_free(head);
            head = NULL;
        }
    }
    free(staging);
    return head;
}

const char *ds4_draft_vocab_spec(void) {
    const char *spec = getenv("DS4_DRAFT_VOCAB");
    if (!spec) return "base";
    return spec[0] && strcmp(spec, "0") != 0 ? spec : NULL;
}

bool ds4_draft_head_load(ds4_draft_head *h, const ds4_model *m, const ds4_tensor *w, const ds4_vocab *vocab,
                         const char *gather_path, const char *who, bool (*fits)(uint64_t)) {
    if (h->tried) return h->rows != NULL;
    h->tried = true;
    const char *spec = ds4_draft_vocab_spec();
    const bool subset = spec != NULL;
    const char *path = subset ? spec : gather_path;
    if (!path || !path[0] || !w) return false;
    const char *q4_env = subset ? getenv("DS4_DRAFT_VOCAB_Q4") : NULL;
    const bool q4 = subset && (!q4_env || strcmp(q4_env, "0") != 0);
    const bool ok_type = w->type == DS4_TENSOR_Q8_0 ||
        (q4 && (w->type == DS4_TENSOR_BF16 || (w->type == DS4_TENSOR_Q6_K && (w->dim[0] % 256u) == 0u)));
    if (!ok_type) {
        fprintf(stderr, "ds4: %s draft head: the head is not Q8_0; the full head stays\n", who);
        return false;
    }
    if (w->ndim < 2 || w->dim[0] % 32u || w->dim[1] <= 1u || w->dim[1] > (uint64_t)INT32_MAX + 1u) return false;
    const uint32_t V = (uint32_t)w->dim[1];
    const bool base = subset && strcmp(spec, "base") == 0;
    const draft_head_selection selected = base ? draft_head_base_ids(vocab, V, who) : draft_head_file_ids(path, V, who);
    if (!selected.n) return false;
    const uint64_t bytes = (uint64_t)selected.n * (w->dim[0] / 32u) * (q4 ? 18u : 34u);
    const uint64_t id_bytes = (uint64_t)selected.n * sizeof(*selected.ids);
    const uint64_t peak = (uint64_t)selected.cap * sizeof(*selected.ids) + bytes +
                          (bytes > id_bytes ? bytes : id_bytes);
    if (fits && !fits(peak)) {
        free(selected.ids);
        return false;
    }
    const double t0 = now_sec();
    h->rows = draft_head_rows(m, w, selected.ids, selected.n, q4, bytes);
    if (!h->rows) {
        fprintf(stderr, "ds4: %s draft head upload failed\n", who);
        free(selected.ids);
        return false;
    }
    h->ids = selected.ids;
    h->n_rows = selected.n;
    h->q4 = q4;
    h->ids_gpu = ds4_gpu_tensor_alloc(id_bytes);
    if (!h->ids_gpu || !ds4_gpu_tensor_write(h->ids_gpu, 0, h->ids, id_bytes)) {
        fprintf(stderr, "ds4: %s draft head: its ids did not reach the GPU; the full head stays\n", who);
        ds4_draft_head_free(h);
        h->tried = true;
        return false;
    }
    fprintf(stderr, "ds4: %s draft head: %u of %u vocabulary rows (%s) in %s, %.0f MiB in %.2fs\n",
            who, h->n_rows, V, base ? "ids below 65,536 and the named special tokens" : path,
            q4 ? "Q4_0" : "Q8_0", (double)bytes / (1024.0 * 1024.0), now_sec() - t0);
    return true;
}

void ds4_draft_head_free(ds4_draft_head *h) {
    ds4_gpu_tensor_free(h->rows);
    ds4_gpu_tensor_free(h->ids_gpu);
    free(h->ids);
    memset(h, 0, sizeof(*h));
}

bool ds4_draft_head_argmax(const ds4_draft_head *h, ds4_gpu_tensor *out_token, ds4_gpu_tensor *scores,
                           ds4_gpu_tensor *partials, uint32_t in_dim, const ds4_gpu_tensor *x) {
    if (!h->rows || !h->ids_gpu) return false;
    const int scored = h->q4 ? ds4_gpu_core_matvec_q4_0_weights_tensor(scores, h->rows, in_dim, h->n_rows, x)
                             : ds4_gpu_core_matvec_q8_0_weights_tensor(scores, h->rows, in_dim, h->n_rows, x);
    return scored && ds4_gpu_core_argmax_tensor(out_token, partials, scores, h->n_rows) &&
           ds4_gpu_core_index_map_tensor(out_token, h->ids_gpu, h->n_rows);
}

bool ds4_draft_head_argmax_prob(const ds4_draft_head *h, ds4_gpu_tensor *out_token, ds4_gpu_tensor *out_prob,
                                ds4_gpu_tensor *scores, ds4_gpu_tensor *partials, uint32_t in_dim,
                                const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag) {
    if (!h->rows || !h->ids_gpu) return false;
    const int scored = h->q4
        ? ds4_gpu_core_matvec_q4_0_weights_gated_tensor(scores, h->rows, in_dim, h->n_rows, x, stop_flag)
        : ds4_gpu_core_matvec_q8_0_weights_tensor(scores, h->rows, in_dim, h->n_rows, x);
    return scored && ds4_gpu_core_argmax_prob_tensor(out_token, out_prob, partials, scores, h->n_rows) &&
           ds4_gpu_core_index_map_tensor(out_token, h->ids_gpu, h->n_rows);
}

ds4_gpu_tensor *ds4_draft_head_q4(const ds4_model *m, const ds4_tensor *w, const char *who) {
    const bool ok_type = w->type == DS4_TENSOR_Q8_0 || w->type == DS4_TENSOR_BF16 ||
        (w->type == DS4_TENSOR_Q6_K && (w->dim[0] % 256u) == 0u);
    if (!ok_type || w->ndim < 2 || (w->dim[0] % 32u) != 0)
        return NULL;
    const uint64_t rows = w->dim[1], blocks = w->dim[0] / 32u, bytes = rows * blocks * 18u;
    const double t0 = now_sec();
    ds4_gpu_tensor *head = draft_head_rows(m, w, NULL, rows, true, bytes);
    if (head)
        fprintf(stderr, "ds4: %s draft head: Q4_0 copy of the output head, %.0f MiB in %.2fs\n",
                who, (double)bytes / (1024.0 * 1024.0), now_sec() - t0);
    else
        fprintf(stderr, "ds4: %s draft head: Q4_0 copy failed, the draft reads the full head\n", who);
    return head;
}
#endif

static bool spec_pipe_guard_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_SPEC_PIPE_GUARD", true);
    return on != 0;
}

int ds4_spec_pipeline_cycle(ds4_session *s, int first_token, uint32_t ctx_cap, int *accepted, int accepted_cap,
                            char *err, size_t errlen) {
    if (!s || !s->distributed || !accepted || accepted_cap <= 0) return -1;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const bool pending = s->spec_pipe.n && s->spec_pipe.parent == first_token && s->spec_pipe.pos == pos;
    uint32_t T = 1u + (pending ? s->spec_pipe.n : 0u);
    const uint32_t cap = (uint32_t)accepted_cap < DS4_SPEC_PIPE_MAX_DRAFTS + 1u ?
        (uint32_t)accepted_cap : DS4_SPEC_PIPE_MAX_DRAFTS + 1u;
    if (T > cap) T = cap;
    while (T > 1u && pos + T > ctx_cap) T--;
    int toks[DS4_SPEC_PIPE_MAX_DRAFTS + 1u];
    toks[0] = first_token;
    for (uint32_t i = 1; i < T; i++) toks[i] = s->spec_pipe.drafts[i - 1u];
    s->spec_pipe.n = 0;
    const uint32_t limit = ds4_spec_block_rows(s, toks, T);
    const bool limited = limit < T;
    if (limited) T = limit > 0u ? limit : 1u;
    int drafts[DS4_SPEC_PIPE_MAX_DRAFTS];
    uint32_t n_drafts = 0, keep = 1;
    int replacement = -1, held = -1;
    ds4_spec_window *win = &s->spec_window;
    const bool mtp_ok = !s->engine->ssd_streaming && ds4_dist_session_mtp_supported(s->distributed, s);
    const bool stateful_pipe_mtp =
        DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_QWEN4_EXP ||
        (DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA && s->engine->support_kind == DS4_SUPPORT_NONE);
    const bool use_guard = mtp_ok && !stateful_pipe_mtp && spec_pipe_guard_on() && spec_window_plain_rule();
    static const ds4_spec_window_ops pipe_ops = {
        .steps_alone = true, .by_cost = true, .guard = true, .pipeline = true,
    };
    if (use_guard) {
        spec_cost_reset_for_pos(win, pos);
        spec_cost_init(win);
    }
    if (s->engine->ssd_streaming) {
        keep = 0;
        while (keep < T) {
            if (keep) {
                const int judged = spec_check_token(s, toks[keep], toks, keep);
                if (judged < 0) {
                    if (errlen) snprintf(err, errlen, "could not judge a streamed pipeline draft");
                    s->checkpoint_valid = false;
                    return -1;
                }
                if (judged == 0) break;
            }
            const bool draft = keep + 1u == T && pos + T < ctx_cap;
            const int rc = draft ?
                ds4_dist_session_eval_drafting(s->distributed, s, &s->checkpoint, toks[keep], s->logits,
                                              drafts, &n_drafts, err, errlen) :
                ds4_dist_session_eval(s->distributed, s, &s->checkpoint, toks[keep], s->logits, err, errlen);
            if (rc != 0) {
                s->checkpoint_valid = false;
                return -1;
            }
            s->checkpoint_valid = true;
            keep++;
        }
    } else if (T < 2u || !mtp_ok) {
        bool want_drafts = mtp_ok && pos + 1u < ctx_cap;
        if (use_guard && want_drafts) {
            if (!(win->plain_avg > 0.0)) {
                want_drafts = false;
            } else {
                const int gate = spec_guard_gate(win, true, pos);
                if (gate == SPEC_GUARD_ALONE) {
                    if (win->guard_after || win->guard_wait < win->guard_backoff) want_drafts = false;
                    else spec_guard_trial(win, pos);
                }
            }
        }
        const double t0 = now_sec();
        const int rc = want_drafts ?
            ds4_dist_session_eval_drafting(s->distributed, s, &s->checkpoint, first_token, s->logits,
                                           drafts, &n_drafts, err, errlen) :
            ds4_dist_session_eval(s->distributed, s, &s->checkpoint, first_token, s->logits, err, errlen);
        if (rc != 0) {
            s->checkpoint_valid = false;
            return -1;
        }
        if (use_guard) {
            const double elapsed_ms = (now_sec() - t0) * 1000.0;
            if (!want_drafts) {
                spec_cost_plain(win, elapsed_ms);
                win->plain++;
            } else {
                win->pending_draft_ms = elapsed_ms > win->plain_avg ? elapsed_ms - win->plain_avg : 0.0;
            }
        }
        s->checkpoint_valid = true;
    } else {
        const double t0 = now_sec();
        if (ds4_dist_session_verify_mtp(s->distributed, s, &s->checkpoint, toks, T, &keep, s->logits,
                                        drafts, &n_drafts, s->spec_sampling ? &replacement : NULL,
                                        err, errlen) != 0) {
            s->checkpoint_valid = false;
            return -1;
        }
        if (ds4_session_stage_spec_commit(s, pos, toks, keep, T, err, errlen) != 0) {
            if (n_drafts == 0) {
                char drain_err[160] = "";
                ds4_dist_session_recv_drafts(s->distributed, drafts, &n_drafts,
                                             drain_err, sizeof(drain_err));
            }
            s->checkpoint_valid = false;
            return -1;
        }
        s->logits_behind = false;
        if (n_drafts == 0 && ds4_dist_session_recv_drafts(s->distributed, drafts, &n_drafts, err, errlen) != 0)
            n_drafts = 0;
        if (replacement >= 0 && !ds4_spec_block_takes(s, toks, keep, replacement)) {
            held = replacement;
            replacement = -1;
            n_drafts = 0;
        }
        if (use_guard) {
            const double cycle_ms = (now_sec() - t0) * 1000.0;
            if (!limited) {
                spec_cost_observe(win, T - 1u, keep - 1u);
                spec_cost_time(win, T - 1u, cycle_ms, win->pending_draft_ms);
            }
            spec_guard_note(win, &pipe_ops, false, cycle_ms, T - 1u, keep, false);
            win->cycles++;
            win->forwards++;
            win->drafted += T - 1u;
            win->kept += keep - 1u;
            if (keep == T) win->full++;
            if (keep - 1u < sizeof(win->hist) / sizeof(win->hist[0])) win->hist[keep - 1u]++;
            win->verify_s += now_sec() - t0;
            if (spec_guard_gate(win, true, pos + keep) == SPEC_GUARD_ALONE) n_drafts = 0;
        }
    }
    if (n_drafts > DS4_SPEC_PIPE_MAX_DRAFTS) n_drafts = DS4_SPEC_PIPE_MAX_DRAFTS;
    const int next = replacement >= 0 ? replacement : sample_argmax(s->logits, DS4_N_VOCAB);
    if (replacement >= 0) ds4_spec_hold_next(s, replacement);
    memcpy(s->spec_pipe.drafts, drafts, (size_t)n_drafts * sizeof(drafts[0]));
    s->spec_pipe.n = n_drafts;
    s->spec_pipe.parent = next;
    s->spec_pipe.pos = pos + keep;
    if (spec_window_trace())
        fprintf(stderr, "ds4: spec pipeline pos=%u rows=%u kept=%u drafts=%u%s\n", pos, T, keep, n_drafts,
                replacement >= 0 ? " +residual held" : held >= 0 ? " +residual not run" : "");
    for (uint32_t i = 0; i < keep; i++) accepted[i] = toks[i];
    if (held >= 0) accepted[keep] = held;
    return (int)keep + (held >= 0 ? 1 : 0);
}

static int spec_dflash_pipeline_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                                      int first_token, uint32_t ctx_cap, uint32_t rows, int *accepted,
                                      int accepted_cap, char *err, size_t errlen) {
    if (!s || !s->distributed || !accepted || accepted_cap <= 0) return -1;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    uint32_t W = rows < DS4_SPEC_PIPE_MAX_DRAFTS + 1u ? rows : DS4_SPEC_PIPE_MAX_DRAFTS + 1u;
    if ((uint32_t)accepted_cap < W) W = (uint32_t)accepted_cap;
    if (W == 0u) W = 1u;
    spec_cost_reset_for_pos(win, pos);
    spec_proof *proof = ds4_restore_diag_request_active() ? spec_proof_for(win) : NULL;
    if (win->n && win->parent != first_token) {
        if (proof) spec_proof_discard(&proof->pending, "parent-mismatch");
        win->n = 0;
    }
    spec_shadow_check(win, first_token, pos);
    uint32_t T = 1u + (win->n < W - 1u ? win->n : W - 1u);
    while (T > 1u && pos + T > ctx_cap) T--;
    int toks[DS4_SPEC_PIPE_MAX_DRAFTS + 1u];
    toks[0] = first_token;
    for (uint32_t i = 1; i < T; i++) toks[i] = win->drafts[i - 1u];
    const uint32_t limit = ds4_spec_block_rows(s, toks, T);
    const bool limited = limit < T;
    if (limited) T = limit > 0u ? limit : 1u;
    const double t0 = now_sec();
    if (T < 2u || !ds4_dist_session_dflash_supported(s->distributed, s)) {
        if (proof) spec_proof_discard(&proof->pending, "plain-fallback");
        win->n = 0;
        int next = -1;
        if (!ops->plain(ctx, first_token, pos, &next, err, errlen)) return -1;
        const double plain_ms = (now_sec() - t0) * 1000.0;
        spec_cost_plain(win, plain_ms);
        if (!win->shadow_live) spec_shadow_drop(win);
        win->shadow_due = false;
        win->plain++;
        accepted[0] = first_token;
        const double t1 = now_sec();
        if (next >= 0) spec_window_draft(s, win, ops, ctx, &next, 1u, pos, ctx_cap, W - 1u);
        win->pending_draft_ms = (now_sec() - t1) * 1000.0;
        win->draft_s += now_sec() - t1;
        return 1;
    }
    const bool copies = win->copies, probe = win->probing;
    const double drafts_ms = win->pending_draft_ms;
    if (win->shadow_live) spec_shadow_drop(win);
    win->n = 0;
    spec_proof_proposal used;
    if (proof) {
        used = proof->pending;
        proof->pending.id = 0;
    }
    uint32_t keep = 0;
    int replacement = -1;
    if (ds4_dist_session_verify_mtp(s->distributed, s, &s->checkpoint, toks, T, &keep, s->logits, NULL, NULL,
                                    s->spec_sampling ? &replacement : NULL, err, errlen) != 0) {
        s->checkpoint_valid = false;
        return -1;
    }
    if (keep < 1u || keep > T) {
        if (errlen) snprintf(err, errlen, "DFlash: the head stage kept %u of %u rows", keep, T);
        s->checkpoint_valid = false;
        return -1;
    }
    if (ds4_session_dflash_stage_commit(s, pos, toks, keep, T, err, errlen) != 0 ||
        ds4_session_dflash_ring_commit(s, pos, keep) != 0) {
        if (errlen && !err[0]) snprintf(err, errlen, "DFlash: keeping the verified rows failed");
        s->checkpoint_valid = false;
        return -1;
    }
    s->logits_behind = false;
    if (proof) spec_proof_verify(s, &used, pos, toks, T, keep, copies);
    for (uint32_t i = 0; i < keep; i++) accepted[i] = toks[i];
    int held = -1;
    if (replacement >= 0 && !ds4_spec_block_takes(s, toks, keep, replacement)) {
        held = replacement;
        replacement = -1;
    }
    if (replacement >= 0) ds4_spec_hold_next(s, replacement);
    const int next = replacement >= 0 ? replacement : sample_argmax(s->logits, DS4_N_VOCAB);
    const double t1 = now_sec();
    if (copies) {
        win->copy_cycles++;
        win->copy_drafted += T - 1u;
        win->copy_kept += keep - 1u;
        win->copy_rate = 0.8 * win->copy_rate + 0.2 * (double)(keep - 1u) / (double)(T - 1u);
    } else if (!limited) {
        spec_cost_observe(win, T - 1u, keep - 1u);
        if (win->cycles)
            spec_cost_time(win, T - 1u, (t1 - t0) * 1000.0 + drafts_ms, drafts_ms);
        if (!spec_window_by_cost(ops)) spec_window_learn(win, ops->pair, T - 1u, keep - 1u);
    }
    int next_tokens[DS4_SPEC_PIPE_MAX_DRAFTS + 1u];
    for (uint32_t i = 1; i < keep; i++) next_tokens[i - 1u] = toks[i];
    next_tokens[keep - 1u] = next;
    spec_guard_note(win, ops, probe, (t1 - t0) * 1000.0 + drafts_ms, T - 1u, keep, copies);
    const uint64_t reused = win->reused;
    if (held < 0) spec_window_draft(s, win, ops, ctx, next_tokens, keep, pos, ctx_cap, W - 1u);
    const double t2 = now_sec();
    win->pending_draft_ms = (t2 - t1) * 1000.0 + (win->reused != reused ? drafts_ms : 0.0);
    win->cycles++;
    win->forwards++;
    win->drafted += T - 1u;
    win->kept += keep - 1u;
    if (keep == T) win->full++;
    win->hist[keep - 1u]++;
    win->verify_s += t1 - t0;
    win->draft_s += t2 - t1;
    if (spec_window_trace())
        fprintf(stderr, "ds4: spec dflash pipeline pos=%u kept=%u/%u verify=%.2fms draft=%.2fms next=%u%s\n",
                pos, keep, T, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, win->n,
                replacement >= 0 ? " +residual held" : held >= 0 ? " +residual not run" : "");
    if (held >= 0) accepted[keep] = held;
    return (int)keep + (held >= 0 ? 1 : 0);
}

int ds4_spec_dflash_pipeline_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                                   int first_token, uint32_t ctx_cap, uint32_t rows, int *accepted, int accepted_cap,
                                   char *err, size_t errlen) {
    spec_window_gap_start(win);
    return spec_window_gap_end(win, spec_dflash_pipeline_cycle(s, win, ops, ctx, first_token, ctx_cap, rows, accepted,
                                                               accepted_cap, err, errlen));
}

bool ds4_session_spec_shadow_due(const ds4_session *s) {
    return s && s->spec_window.shadow_due && g_ds4_family && g_ds4_family->spec.shadow_draft;
}

void ds4_session_spec_shadow(ds4_session *s, int token, uint32_t pos) {
    if (!ds4_session_spec_shadow_due(s)) return;
    ds4_spec_window *win = &s->spec_window;
    win->shadow_due = false;
    int drafts[DS4_SPEC_WINDOW_MAX - 1u];
    const uint32_t ask = win->shadow_ask < DS4_SPEC_WINDOW_MAX - 1u ? win->shadow_ask : DS4_SPEC_WINDOW_MAX - 1u;
    const double t0 = now_sec();
    const uint32_t made = g_ds4_family->spec.shadow_draft(s, token, pos, drafts, ask);
    if (made && ds4_restore_diag_request_active()) {
        spec_proof *proof = spec_proof_for(win);
        if (proof) {
            spec_proof_proposal shadow = spec_proof_offer(proof, s, PROOF_SHADOW, pos, token, drafts, made);
            spec_proof_discard(&shadow, "shadow-only");
        }
    }
    spec_shadow_arm(win, drafts, made, pos, (now_sec() - t0) * 1000.0);
    win->shadow_steps = 2u;
    win->shadow_acc = 0.0;
}

static bool spec_exact_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_SPEC_EXACT_LOG") != NULL;
    return on != 0;
}

void ds4_spec_draws_fill(ds4_spec_draws *d, const ds4_spec_sampling *sp, uint32_t drafts) {
    if (drafts > DS4_SPEC_KEEP_MAX) drafts = DS4_SPEC_KEEP_MAX;
    d->temperature = sp->temperature;
    d->top_k = sp->top_k;
    d->top_p = sp->top_p;
    d->min_p = sp->min_p;
    d->n = drafts;
    for (uint32_t i = 0; i <= drafts; i++) d->u[i] = ds4_sample_uniform(sp->rng);
}

int ds4_spec_keep_sampled(const ds4_spec_draws *d, uint32_t u0, const float *rows, size_t row_stride,
                          const int *drafts, uint32_t n, float *probs, int *replacement) {
    static uint64_t tested, kept_n;
    static double p_sum;
    *replacement = -1;
    if (!d || !rows || !drafts || !probs || u0 + n > d->n) return -1;
    for (uint32_t i = 0; i < n; i++) {
        if (drafts[i] < 0 || drafts[i] >= (int)DS4_N_VOCAB) return -1;
        if (!sample_build_probabilities(rows + (size_t)i * row_stride, DS4_N_VOCAB, d->temperature,
                                        d->top_k, d->top_p, d->min_p, probs))
            return -1;
        const float p = probs[drafts[i]];
        const bool keep = p > 0.0f && d->u[u0 + i] < p;
        if (spec_exact_log()) {
            tested++; kept_n += keep; p_sum += p;
            if (tested % 256u == 0u)
                fprintf(stderr, "ds4: exact sampling: %llu drafts tested, %llu kept (%.4f), mean target probability %.4f\n",
                        (unsigned long long)tested, (unsigned long long)kept_n,
                        (double)kept_n / (double)tested, p_sum / (double)tested);
        }
        if (keep) continue;
        probs[drafts[i]] = 0.0f;
        double sum = 0.0;
        for (uint32_t v = 0; v < DS4_N_VOCAB; v++) sum += probs[v];
        if (!(sum > 0.0)) return -1;
        double r = (double)d->u[d->n] * sum;
        int token = -1;
        for (uint32_t v = 0; v < DS4_N_VOCAB; v++) {
            if (probs[v] <= 0.0f) continue;
            token = (int)v;
            r -= probs[v];
            if (r < 0.0) break;
        }
        if (token < 0 || token == drafts[i]) return -1;
        *replacement = token;
        return (int)i;
    }
    return (int)n;
}

int ds4_spec_judge_rows(ds4_session *s, const float *rows, size_t row_stride, const int *toks, uint32_t rows_n,
                        uint32_t *kept, int *replacement, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    *kept = rows_n;
    *replacement = -1;
    if (!e || !toks || rows_n < 2u || rows_n > DS4_SPEC_KEEP_MAX + 1u) {
        if (errlen) snprintf(err, errlen, "a speculative judgement of %u rows", rows_n);
        return -1;
    }
    if (!s->spec_sampling || !rows) {
        if (errlen) snprintf(err, errlen, "a sampled block judged without its draws");
        return -1;
    }
    if (!s->sample_probs) s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    ds4_spec_draws draws;
    ds4_spec_draws_fill(&draws, s->spec_sampling, rows_n - 1u);
    for (uint32_t i = 1; i < rows_n; i++) {
        if (vocab_token_is_generation_stop(&e->vocab, toks[i])) {
            *kept = i;
            break;
        }
        int r = -1;
        const int k = ds4_spec_keep_sampled(&draws, i - 1u, rows + (size_t)(i - 1u) * row_stride, row_stride,
                                            toks + i, 1u, s->sample_probs, &r);
        if (k < 0) {
            if (errlen) snprintf(err, errlen, "exact sampling's target distribution failed");
            return -1;
        }
        if (k == 0) {
            *kept = i;
            *replacement = r;
            break;
        }
    }
    return 0;
}

int ds4_spec_tp_verdict(ds4_session *s, const float *rows, size_t row_stride, const int *toks, uint32_t rows_n,
                        uint32_t *kept, int *replacement, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    *kept = rows_n;
    *replacement = -1;
    if (!e || !e->tp.active || !toks || rows_n < 2u || rows_n > DS4_SPEC_KEEP_MAX + 1u ||
        rows_n > DS4_TP_GLM_SPEC_LIMIT_MAX) {
        if (errlen) snprintf(err, errlen, "tp: a speculative verdict of %u rows outside a tensor world", rows_n);
        return -1;
    }
    if (e->tp.rank != 0) {
        int32_t k = 0, r = -1;
        if (!ds4_tp_recv_spec_verdict(e->tp.ctx, &k, &r) || (uint32_t)k > rows_n || r >= (int32_t)DS4_N_VOCAB) {
            if (errlen) snprintf(err, errlen, "tp: the leader's verdict on %u rows did not arrive whole", rows_n);
            return -1;
        }
        *kept = (uint32_t)k;
        *replacement = r;
        return 0;
    }
    if (ds4_spec_judge_rows(s, rows, row_stride, toks, rows_n, kept, replacement, err, errlen) != 0) return -1;
    if (!ds4_tp_send_spec_verdict(e->tp.ctx, (int32_t)*kept, *replacement)) {
        if (errlen) snprintf(err, errlen, "tp: the verdict on %u rows did not reach every worker", rows_n);
        return -1;
    }
    return 0;
}

static uint32_t spec_f32_word(float f) { uint32_t w; memcpy(&w, &f, sizeof(w)); return w; }
static float spec_word_f32(uint32_t w) { float f; memcpy(&f, &w, sizeof(f)); return f; }

uint32_t ds4_session_spec_draws_words(ds4_session *s, uint32_t drafts, int *words) {
    if (!s || !s->spec_sampling || !words || drafts == 0u || drafts > DS4_SPEC_KEEP_MAX) return 0;
    ds4_spec_draws d;
    ds4_spec_draws_fill(&d, s->spec_sampling, drafts);
    uint32_t w[DS4_SPEC_DRAWS_WORDS_MAX];
    w[0] = spec_f32_word(d.temperature);
    w[1] = (uint32_t)d.top_k;
    w[2] = spec_f32_word(d.top_p);
    w[3] = spec_f32_word(d.min_p);
    w[4] = d.n;
    for (uint32_t i = 0; i <= d.n; i++) w[5u + i] = spec_f32_word(d.u[i]);
    const uint32_t count = 5u + d.n + 1u;
    memcpy(words, w, (size_t)count * sizeof(w[0]));
    return count;
}

int ds4_session_stage_judge_sampled(ds4_session *s, const int *toks, uint32_t rows, const float *logits,
                                    const int *words, uint32_t n_words, uint32_t *keep, int *replacement) {
    *replacement = -1;
    if (!s || !toks || !logits || !words || !keep || rows < 2u || n_words < 6u) return -1;
    uint32_t w[DS4_SPEC_DRAWS_WORDS_MAX];
    memcpy(w, words, 5u * sizeof(w[0]));
    if (w[4] > DS4_SPEC_KEEP_MAX || n_words != 5u + w[4] + 1u || w[4] < rows - 1u) return -1;
    memcpy(w + 5, words + 5, (size_t)(w[4] + 1u) * sizeof(w[0]));
    ds4_spec_draws d;
    d.temperature = spec_word_f32(w[0]);
    d.top_k = (int)w[1];
    d.top_p = spec_word_f32(w[2]);
    d.min_p = spec_word_f32(w[3]);
    d.n = w[4];
    for (uint32_t i = 0; i <= d.n; i++) d.u[i] = spec_word_f32(w[5u + i]);
    if (!(d.temperature > 0.0f) || !isfinite(d.temperature)) return -1;
    if (!s->sample_probs) s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    const int k = ds4_spec_keep_sampled(&d, 0u, logits, DS4_N_VOCAB, toks + 1, rows - 1u, s->sample_probs,
                                        replacement);
    if (k < 0) return -1;
    *keep = 1u + (uint32_t)k;
    return 0;
}

static void spec_held_release(ds4_spec_held *h) {
    ds4_gpu_held_drop(h->cb);
    h->cb = NULL;
    h->owner = NULL;
}

void ds4_spec_held_drop(ds4_spec_held *h) {
    if (!h) return;
    if (h->cb) h->dropped_other++;
    spec_held_release(h);
}

void ds4_spec_held_free(ds4_spec_held *h) {
    if (!h) return;
    ds4_spec_held_drop(h);
    free(h->before);
    free(h->after);
    h->before = h->after = NULL;
    h->bytes = 0;
    for (uint32_t i = 0; i < DS4_SPEC_HELD_ALSO; i++) {
        free(h->also[i].before);
        free(h->also[i].after);
        memset(&h->also[i], 0, sizeof(h->also[i]));
    }
    h->n_also = 0;
}

void *ds4_spec_held_begin(ds4_spec_held *h, const void *owner, const void *state, size_t bytes) {
    if (!h || !owner || !state || bytes == 0) return NULL;
    ds4_spec_held_drop(h);
    h->n_also = 0;
    if (h->bytes != bytes) {
        free(h->before);
        free(h->after);
        h->before = malloc(bytes);
        h->after = malloc(bytes);
        h->bytes = h->before && h->after ? bytes : 0;
        if (!h->bytes) return NULL;
    }
    if (!ds4_gpu_held_begin()) return NULL;
    memcpy(h->before, state, bytes);
    memcpy(h->after, state, bytes);
    h->owner = owner;
    return h->after;
}

bool ds4_spec_held_also(ds4_spec_held *h, void *state, size_t bytes) {
    if (!h || !h->owner || !state || bytes == 0 || h->n_also == DS4_SPEC_HELD_ALSO) return false;
    ds4_spec_held_region *r = &h->also[h->n_also];
    if (r->bytes != bytes) {
        free(r->before);
        free(r->after);
        r->before = malloc(bytes);
        r->after = malloc(bytes);
        r->bytes = r->before && r->after ? bytes : 0;
        if (!r->bytes) return false;
    }
    memcpy(r->before, state, bytes);
    r->state = state;
    h->n_also++;
    return true;
}

bool ds4_spec_held_end(ds4_spec_held *h, bool ok, uint32_t pos, uint32_t rows, int first_token) {
    for (uint32_t i = 0; i < h->n_also; i++) {
        ds4_spec_held_region *r = &h->also[i];
        memcpy(r->after, r->state, r->bytes);
        memcpy(r->state, r->before, r->bytes);
    }
    h->cb = ds4_gpu_held_end(ok ? 1 : 0);
    if (!h->cb) {
        h->owner = NULL;
        h->refused++;
        return false;
    }
    h->pos = pos;
    h->rows = rows;
    h->first_token = first_token;
    return true;
}

static bool spec_held_also_same(const ds4_spec_held *h) {
    for (uint32_t i = 0; i < h->n_also; i++)
        if (memcmp(h->also[i].state, h->also[i].before, h->also[i].bytes) != 0) return false;
    return true;
}

bool ds4_spec_held_take(ds4_spec_held *h, const void *owner, void *state, uint32_t pos, uint32_t rows,
                        int first_token) {
    if (!h || !h->cb) return false;
    uint64_t *reason = h->owner != owner || h->pos != pos || h->rows != rows || h->first_token != first_token
        ? &h->dropped_match
        : ds4_gpu_engine_commits() != ds4_gpu_held_commits(h->cb) ? &h->dropped_commits
        : memcmp(state, h->before, h->bytes) != 0 || !spec_held_also_same(h) ? &h->dropped_state
        : NULL;
    if (reason) {
        (*reason)++;
        spec_held_release(h);
        return false;
    }
    memcpy(state, h->after, h->bytes);
    for (uint32_t i = 0; i < h->n_also; i++) memcpy(h->also[i].state, h->also[i].after, h->also[i].bytes);
    h->taken++;
    return true;
}

bool ds4_spec_held_commit(ds4_spec_held *h) {
    ds4_gpu_held *cb = h->cb;
    h->cb = NULL;
    h->owner = NULL;
    return ds4_gpu_held_commit(cb) != 0;
}
