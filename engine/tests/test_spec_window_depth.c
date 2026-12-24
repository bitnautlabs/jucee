#define now_sec ds4_now_sec_wall
#include "../ds4_unity.c"
#undef now_sec
#include <sys/wait.h>

static bool fake_clock_on;
static double fake_clock;

double now_sec(void) {
    return fake_clock_on ? fake_clock : ds4_now_sec_wall();
}

enum { V = 32, P0 = 10, CTX = 1u << 17, ROWS = 5 };

typedef struct {
    double plain_ms, forward_ms, row_ms, draft_ms;
    double verify_ms[DS4_SPEC_WINDOW_CHUNK + 1u];
    double after_verify_ms, first_verify_ms, after_shadow_ms;
    double accept;
} costs;

typedef struct {
    uint32_t until;
    int mode;
    costs cost;
} phase;

typedef struct {
    ds4_session *s;
    uint32_t pos;
    bool iid;
    uint64_t stream;
    const phase *phases;
    uint32_t n_phases;
    int forwarded[DS4_SPEC_WINDOW_MAX];
    float rows[DS4_SPEC_WINDOW_MAX][V];
    uint8_t *commits;
    uint8_t *by_plain;
    uint8_t *starts;
    int *committed;
    uint64_t plains, forwards, fails, draft_calls;
    uint32_t asked, first_rows, max_rows;
    uint32_t asks[16], n_asks;
    uint64_t ask_plains[16];
    uint32_t offers[16], n_offers;
    bool after_verify, lost_guess;
    uint64_t shadow_passes;
} fake;

static int tgt(uint32_t q) {
    return (int)((q * 7u + 3u) % 30u);
}

static void fail(fake *f, const char *what, uint32_t a, uint32_t b) {
    if (f->fails++ < 8) fprintf(stderr, "test_spec_window_depth: %s (%u, %u)\n", what, a, b);
}

static const phase *phase_at(const fake *f, uint32_t q) {
    for (uint32_t i = 0; i < f->n_phases; i++)
        if (q < f->phases[i].until) return &f->phases[i];
    return &f->phases[f->n_phases - 1u];
}

static void spin(double ms) {
    if (fake_clock_on) {
        fake_clock += ms / 1000.0;
        return;
    }
    const double end = ds4_now_sec_wall() + ms / 1000.0;
    while (ds4_now_sec_wall() < end) {}
}

static void target_row(const fake *f, uint32_t q, float *out) {
    for (int v = 0; v < V; v++) out[v] = -1.0e30f;
    if (f->iid) {
        out[0] = logf(0.6f);
        out[1] = logf(0.3f);
        out[2] = logf(0.1f);
    } else {
        out[tgt(q + 1u)] = 0.0f;
    }
}

static void commit(fake *f, uint32_t q, int token, bool plain) {
    if (q >= CTX) return;
    f->commits[q]++;
    f->committed[q] = token;
    f->by_plain[q] = plain;
}

static bool f_plain(void *ctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    (void)err; (void)errlen;
    fake *f = ctx;
    if (pos != f->pos) fail(f, "a plain step away from the live position", pos, f->pos);
    const costs *c = &phase_at(f, pos)->cost;
    spin(c->plain_ms + (f->after_verify ? c->after_verify_ms : 0.0) + (f->lost_guess ? c->after_shadow_ms : 0.0));
    f->after_verify = false;
    f->lost_guess = false;
    if (ds4_session_spec_shadow_due(f->s)) {
        ds4_session_spec_shadow(f->s, token, pos);
        f->lost_guess = true;
    }
    f->plains++;
    commit(f, pos, token, true);
    target_row(f, pos, f->s->logits);
    int best = 0;
    for (int v = 1; v < V; v++) if (f->s->logits[v] > f->s->logits[best]) best = v;
    *next = best;
    f->pos = pos + 1u;
    return true;
}

static bool f_begin(void *ctx, uint32_t pos, uint32_t rows) {
    fake *f = ctx;
    if (pos != f->pos) fail(f, "a verify away from the live position", pos, f->pos);
    if (pos < CTX) f->starts[pos] = 1u;
    if (f->first_rows == 0u) f->first_rows = rows;
    if (rows > f->max_rows) f->max_rows = rows;
    if (f->n_offers < 16u) f->offers[f->n_offers++] = rows - 1u;
    return true;
}

static double draft_luck(const fake *f, uint32_t q) {
    uint64_t z = (f->stream << 32 | q) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return (double)(z >> 11) / 9007199254740992.0;
}

static int fake_draft_at(const fake *f, uint32_t q) {
    const int right = f->iid ? 0 : tgt(q);
    const phase *ph = phase_at(f, q);
    const bool wrong = ph->mode == 0 || (ph->mode == 2 && q % 9u == 0u) ||
                       (ph->mode == 3 && draft_luck(f, q) >= ph->cost.accept);
    return wrong ? (right + 1) % 30 : right;
}

static bool f_forward(void *ctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n, int32_t *argmax) {
    fake *f = ctx;
    const costs *c = &phase_at(f, pos)->cost;
    const double warm = row0 == 0u && f->forwards == 0u ? c->first_verify_ms : 0.0;
    spin((c->verify_ms[n] > 0.0 ? c->verify_ms[n] : c->forward_ms + c->row_ms * (double)n) + warm);
    if (row0 == 0u) f->forwards++;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t r = row0 + i;
        if (r > 0u && tokens[i] != fake_draft_at(f, pos + r))
            fail(f, "a verified draft that a fresh pass would not have drafted for its position", pos + r, (uint32_t)tokens[i]);
        f->forwarded[r] = tokens[i];
        target_row(f, pos + r, f->rows[r]);
        int best = 0;
        for (int v = 1; v < V; v++) if (f->rows[r][v] > f->rows[r][best]) best = v;
        argmax[i] = best;
    }
    return true;
}

static bool f_keep(void *ctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    fake *f = ctx;
    (void)ran; (void)next;
    for (uint32_t i = 0; i < kept; i++) commit(f, pos + i, f->forwarded[i], false);
    memcpy(f->s->logits, f->rows[kept - 1u], sizeof(f->rows[0]));
    f->pos = pos + kept;
    f->after_verify = true;
    return true;
}

static uint32_t f_draft(void *ctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts, uint32_t max) {
    fake *f = ctx;
    (void)next_tokens;
    const uint32_t P = pos + n;
    if (P != f->pos) fail(f, "a draft for a position other than the next one", P, f->pos);
    const phase *ph = phase_at(f, P);
    spin(ph->cost.draft_ms);
    f->draft_calls++;
    for (uint32_t i = 0; i < max; i++) drafts[i] = fake_draft_at(f, P + 1u + i);
    f->asked = max;
    if (f->n_asks < 16u) {
        f->ask_plains[f->n_asks] = f->plains;
        f->asks[f->n_asks++] = max;
    }
    return max;
}

static fake *g_shadow_fake;

static uint32_t fake_shadow_draft(ds4_session *s, int parent, uint32_t at, int *drafts, uint32_t max) {
    fake *f = g_shadow_fake;
    (void)parent;
    if (!f || f->s != s || at != f->pos) {
        if (f) fail(f, "a shadow pass away from the step being sent", at, f->pos);
        return 0;
    }
    f->shadow_passes++;
    for (uint32_t i = 0; i < max; i++) drafts[i] = fake_draft_at(f, at + 1u + i);
    return max;
}

static bool f_logits(void *ctx, uint32_t row, float *out) {
    fake *f = ctx;
    memcpy(out, f->rows[row], sizeof(f->rows[0]));
    return true;
}

typedef struct {
    fake f;
    uint64_t freq[3];
    uint64_t pairs[3][3];
    uint64_t skipped, reused, cycles, shadows, closes, epochs;
    double spent_ms;
    double ms[DS4_SPEC_WINDOW_MAX];
} run_result;

typedef struct {
    bool iid, greedy, steps_alone, block_drafts, holds, by_cost, full_depth, clock, pipeline, guard;
    uint32_t rows;
    uint64_t stream;
} run_opts;

static run_result run(const phase *phases, uint32_t n_phases, run_opts o, uint64_t seed) {
    static ds4_engine e;
    memset(&e, 0, sizeof(e));
    e.vocab.eos_id = V - 1;
    e.vocab.endoftext_id = -1;
    ds4_session *s = calloc(1, sizeof(*s));
    s->engine = &e;
    s->logits = calloc(V, sizeof(float));
    s->sample_probs = calloc(V, sizeof(float));
    s->checkpoint_valid = true;
    for (int i = 0; i < P0; i++) token_vec_push(&s->checkpoint, 0);
    run_result r = {0};
    fake *f = &r.f;
    *f = (fake){.s = s, .pos = P0, .iid = o.iid, .stream = o.stream, .phases = phases, .n_phases = n_phases};
    g_shadow_fake = f;
    f->commits = calloc(CTX, 1);
    f->by_plain = calloc(CTX, 1);
    f->starts = calloc(CTX, 1);
    f->committed = calloc(CTX, sizeof(int));
    uint64_t rng = seed;
    const ds4_spec_sampling sp = {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f, .rng = &rng};
    s->spec_sampling = o.greedy ? NULL : &sp;
    ds4_spec_window *win = &s->spec_window;
    fake_clock_on = o.clock;
    fake_clock = 1.0;
    const ds4_spec_window_ops ops = {
        .chunk = 8u, .holds = o.holds, .steps_alone = o.steps_alone, .by_cost = o.by_cost,
        .full_depth = o.full_depth, .block_drafts = o.block_drafts, .pipeline = o.pipeline, .guard = o.guard,
        .plain = f_plain, .begin = f_begin,
        .forward = f_forward, .keep = f_keep, .draft = f_draft, .logits = f_logits,
    };
    target_row(f, P0 - 1u, s->logits);
    int token = ds4_session_sample(s, 1.0f, 0, 1.0f, 0.0f, &rng);
    const uint32_t end = phases[n_phases - 1u].until;
    while (f->pos < end) {
        int accepted[DS4_SPEC_WINDOW_MAX];
        char err[256] = {0};
        const uint32_t pos0 = f->pos;
        const int n = ds4_spec_window_cycle(s, win, &ops, f, token, f->pos, CTX, o.rows, accepted,
                                            DS4_SPEC_WINDOW_MAX, err, sizeof(err));
        if (n < 1) {
            fail(f, "a cycle failed", (uint32_t)n, f->pos);
            break;
        }
        if (accepted[0] != token) fail(f, "the cycle did not take its first token first", (uint32_t)accepted[0], (uint32_t)token);
        if (f->pos != pos0 + (uint32_t)n) fail(f, "the cycle's tokens and the live position part", f->pos, pos0 + (uint32_t)n);
        token = ds4_session_sample(s, 1.0f, 0, 1.0f, 0.0f, &rng);
    }
    for (uint32_t q = P0; q < f->pos; q++) {
        if (f->commits[q] != 1u) fail(f, "a position evaluated other than once", q, f->commits[q]);
        if (!o.iid && f->committed[q] != tgt(q)) fail(f, "a position took a token the target never gives", q, (uint32_t)f->committed[q]);
        if (o.iid && f->committed[q] >= 0 && f->committed[q] < 3) {
            r.freq[f->committed[q]]++;
            if (q > P0) r.pairs[f->committed[q - 1u]][f->committed[q]]++;
        } else if (o.iid) {
            fail(f, "a token outside the target's support", q, (uint32_t)f->committed[q]);
        }
    }
    r.skipped = win->skipped;
    r.cycles = win->cycles;
    r.shadows = win->shadows;
    r.closes = win->guard_closes;
    r.epochs = win->guard_epochs;
    r.spent_ms = (fake_clock - 1.0) * 1000.0;
    memcpy(r.ms, win->ms, sizeof(r.ms));
    r.reused = win->reused;
    g_shadow_fake = NULL;
    free(s->logits);
    free(s->sample_probs);
    free(s->checkpoint.v);
    free(s);
    return r;
}

static double plain_share(const run_result *r, uint32_t lo, uint32_t hi) {
    uint32_t n = 0;
    for (uint32_t q = lo; q < hi; q++) n += r->f.by_plain[q];
    return (double)n / (double)(hi - lo);
}

static void run_free(run_result *r) {
    free(r->f.commits);
    free(r->f.by_plain);
    free(r->f.starts);
    free(r->f.committed);
}

static int check(bool ok, const char *what) {
    if (!ok) fprintf(stderr, "test_spec_window_depth: FAIL %s\n", what);
    return ok ? 0 : 1;
}

#define SLOW_COSTS {.plain_ms = 1.0, .forward_ms = 1.0, .row_ms = 0.15, .draft_ms = 0.2}
static const phase flip[] = {
    {P0 + 600u, 0, SLOW_COSTS}, {P0 + 1400u, 1, SLOW_COSTS}, {P0 + 2000u, 0, SLOW_COSTS},
};

static int flip_checks(bool greedy) {
    const char *mode = greedy ? "greedy" : "sampled";
    run_result r = run(flip, 3, (run_opts){.greedy = greedy, .steps_alone = true, .holds = true, .rows = ROWS}, 0x2468u);
    const double lost = plain_share(&r, P0 + 300u, P0 + 600u);
    const double paid = plain_share(&r, P0 + 900u, P0 + 1400u);
    const double lost_again = plain_share(&r, P0 + 1700u, P0 + 2000u);
    fprintf(stderr, "test_spec_window_depth: %s, drafts never kept, then always, then never: tokens stepped alone "
            "%.2f / %.2f / %.2f, %llu verifies, %llu plain steps, %llu chosen\n", mode, lost, paid, lost_again,
            (unsigned long long)r.f.forwards, (unsigned long long)r.f.plains, (unsigned long long)r.skipped);
    char what[128];
    int bad = 0;
    snprintf(what, sizeof(what), "%s: positions and tokens across the policy's switches", mode);
    bad += check(r.f.fails == 0, what);
    snprintf(what, sizeof(what), "%s: drafts that are never kept: the window steps alone", mode);
    bad += check(lost > 0.7, what);
    snprintf(what, sizeof(what), "%s: drafts that are always kept: the window drafts again", mode);
    bad += check(paid < 0.15, what);
    snprintf(what, sizeof(what), "%s: drafts that stop being kept: the window steps alone again", mode);
    bad += check(lost_again > 0.7, what);
    run_free(&r);
    return bad;
}

static int fed_by_draft_checks(void) {
    run_result r = run(flip, 3, (run_opts){.greedy = true, .rows = ROWS}, 0x2468u);
    const double lost = plain_share(&r, P0 + 300u, P0 + 600u);
    const double lost_again = plain_share(&r, P0 + 1700u, P0 + 2000u);
    fprintf(stderr, "test_spec_window_depth: greedy, a drafter fed only by its draft call: tokens stepped alone "
            "%.2f / %.2f, %llu verifies, %llu plain steps\n", lost, lost_again, (unsigned long long)r.f.forwards,
            (unsigned long long)r.f.plains);
    const int bad = check(r.f.fails == 0 && lost == 0.0 && lost_again == 0.0,
                          "a drafter fed only by its draft call: the window drafts every cycle");
    run_free(&r);
    return bad;
}

#define CHEAP_COSTS {.plain_ms = 0.05, .forward_ms = 0.05, .row_ms = 0.005, .draft_ms = 0.01}
static const phase always[] = {{P0 + 2000u, 1, CHEAP_COSTS}};
static const phase every_ninth_wrong[] = {{P0 + 2000u, 2, CHEAP_COSTS}};

static int block_checks(uint32_t spare) {
    enum { BLOCK_ROWS = 16 };
    int bad = 0;
    char what[160];
    run_result r = run(always, 1, (run_opts){.greedy = true, .block_drafts = true, .rows = BLOCK_ROWS}, 0x1357u);
    fprintf(stderr, "test_spec_window_depth: spare %u, greedy, drafts always kept: %llu verifies, %llu draft calls, "
            "%llu reused\n", spare, (unsigned long long)r.f.forwards, (unsigned long long)r.f.draft_calls,
            (unsigned long long)r.reused);
    snprintf(what, sizeof(what), "spare %u, drafts always kept: %s", spare,
             spare ? "the stored spare serves the next cycle without a pass" : "no draft is stored, every verify has a pass");
    bad += check(r.f.fails == 0 && (spare ? r.reused > 0 && 4u * r.f.draft_calls < 3u * r.f.forwards
                                          : r.reused == 0 && r.f.draft_calls >= r.f.forwards), what);
    run_free(&r);
    r = run(always, 1, (run_opts){.greedy = true, .rows = BLOCK_ROWS}, 0x1357u);
    bad += check(r.f.fails == 0 && r.reused == 0 && r.f.draft_calls >= r.f.forwards,
                 "no spare drafts: the window calls the drafter for every verify");
    run_free(&r);
    r = run(every_ninth_wrong, 1, (run_opts){.greedy = true, .block_drafts = true, .rows = BLOCK_ROWS}, 0x2468u);
    fprintf(stderr, "test_spec_window_depth: spare %u, greedy, every ninth draft wrong: %llu verifies, %llu draft "
            "calls, %llu reused\n", spare, (unsigned long long)r.f.forwards, (unsigned long long)r.f.draft_calls,
            (unsigned long long)r.reused);
    snprintf(what, sizeof(what), "spare %u across rejections: a reused draft is the one its position would be drafted",
             spare);
    bad += check(r.f.fails == 0 && (spare ? r.reused > 0 : r.reused == 0), what);
    run_free(&r);
    r = run(always, 1, (run_opts){.block_drafts = true, .holds = true, .rows = BLOCK_ROWS}, 0x9753u);
    bad += check(r.f.fails == 0 && r.reused == 0, "a window that holds rounds never asks for spare drafts");
    run_free(&r);
    return bad;
}

typedef struct {
    ds4_session *s;
    fake f;
    ds4_spec_window win;
    ds4_spec_window_ops ops;
} rig;

static void rig_open(rig *g, const phase *phases, uint32_t n_phases, bool block_drafts, bool by_cost) {
    static ds4_engine e;
    memset(&e, 0, sizeof(e));
    e.vocab.eos_id = V - 1;
    e.vocab.endoftext_id = -1;
    memset(g, 0, sizeof(*g));
    g->s = calloc(1, sizeof(*g->s));
    g->s->engine = &e;
    g->s->logits = calloc(V, sizeof(float));
    g->s->sample_probs = calloc(V, sizeof(float));
    g->s->checkpoint_valid = true;
    for (int i = 0; i < P0; i++) token_vec_push(&g->s->checkpoint, 0);
    g->f = (fake){.s = g->s, .pos = P0, .phases = phases, .n_phases = n_phases};
    g->f.commits = calloc(CTX, 1);
    g->f.by_plain = calloc(CTX, 1);
    g->f.starts = calloc(CTX, 1);
    g->f.committed = calloc(CTX, sizeof(int));
    g->ops = (ds4_spec_window_ops){
        .chunk = 8u, .by_cost = by_cost, .block_drafts = block_drafts, .plain = f_plain, .begin = f_begin,
        .forward = f_forward, .keep = f_keep, .draft = f_draft, .logits = f_logits,
    };
}

static void rig_cycle(rig *g) {
    int accepted[DS4_SPEC_WINDOW_MAX];
    char err[256] = {0};
    const int n = ds4_spec_window_cycle(g->s, &g->win, &g->ops, &g->f, tgt(g->f.pos), g->f.pos, CTX, 8u, accepted,
                                        DS4_SPEC_WINDOW_MAX, err, sizeof(err));
    if (n < 1) fail(&g->f, "a cycle failed", (uint32_t)n, g->f.pos);
}

static void rig_close(rig *g) {
    free(g->f.commits);
    free(g->f.by_plain);
    free(g->f.starts);
    free(g->f.committed);
    free(g->s->logits);
    free(g->s->sample_probs);
    free(g->s->checkpoint.v);
    free(g->s);
}

static bool grouped_plain(void *ctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    fake *f = ctx;
    if (!f_plain(f, token, pos, next, err, errlen)) return false;
    token_vec_push(&f->s->checkpoint, token);
    return true;
}

static int grouped_greedy_checks(void) {
    const phase phases[] = {{.until = CTX, .mode = 1}, {.until = CTX, .mode = 2}};
    rig scalar[2], group[2];
    for (int i = 0; i < 2; i++) {
        rig_open(&scalar[i], &phases[i], 1, false, false);
        rig_open(&group[i], &phases[i], 1, false, false);
        scalar[i].ops.plain = grouped_plain;
        group[i].ops.plain = grouped_plain;
    }
    group[0].s->engine->vocab.eos_id = tgt(P0 + 2u);
    bool equal = true, accepted_draft = false, rejected_draft = false, stopped = false;
    for (int step = 0; equal && step < 24; step++) {
        ds4_spec_greedy_round rounds[2];
        int32_t winners[2][8];
        int expected[2][8], counts[2];
        char err[128] = {0};
        const int cap = step % 6 == 4 ? 1 : 8;
        for (int i = 0; i < 2; i++) {
            rig *a = &scalar[i], *b = &group[i];
            const int token = tgt(a->f.pos);
            counts[i] = ds4_spec_window_cycle(a->s, &a->s->spec_window, &a->ops, &a->f, token, a->f.pos,
                                               CTX, 8, expected[i], cap, err, sizeof(err));
            ds4_spec_greedy_prepare(b->s, &b->ops, &b->f, token, b->f.pos, CTX, 8, cap, &rounds[i]);
        }
        for (int i = 1; i >= 0 && equal; i--) {
            rig *a = &scalar[i], *b = &group[i];
            ds4_spec_greedy_round *r = &rounds[i];
            int actual[8];
            if (r->rows == 1) {
                equal = b->ops.plain(&b->f, r->tokens[0], r->pos, &winners[i][0], err, sizeof(err));
            } else {
                equal = f_begin(&b->f, r->pos, r->rows) &&
                        f_forward(&b->f, r->tokens, r->pos, 0, r->rows, winners[i]);
                r->forwards = 1;
            }
            if (!equal) break;
            const int n = ds4_spec_greedy_finish(b->s, &b->ops, &b->f, r, winners[i], NULL, actual, err, sizeof(err));
            equal = n >= 1 && n <= cap && n == counts[i] && a->f.pos == b->f.pos &&
                    !memcmp(expected[i], actual, (size_t)n * sizeof(int)) &&
                    a->s->checkpoint.len == (int)a->f.pos && b->s->checkpoint.len == (int)b->f.pos &&
                    !memcmp(a->s->checkpoint.v + r->pos, expected[i], (size_t)n * sizeof(int)) &&
                    !memcmp(b->s->checkpoint.v + r->pos, actual, (size_t)n * sizeof(int)) &&
                    !memcmp(a->s->checkpoint.v, b->s->checkpoint.v, a->f.pos * sizeof(int)) &&
                    !memcmp(a->s->logits, b->s->logits, V * sizeof(float)) &&
                    !memcmp(a->f.commits + P0, b->f.commits + P0, a->f.pos - P0) &&
                    a->f.fails == 0 && b->f.fails == 0;
            accepted_draft |= n > 1;
            if (n > 0 && (uint32_t)n < r->rows) {
                stopped |= r->tokens[n] == b->s->engine->vocab.eos_id && winners[i][n - 1] == r->tokens[n];
                rejected_draft |= winners[i][n - 1] != r->tokens[n];
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        rig_close(&scalar[i]);
        rig_close(&group[i]);
    }
    return check(equal && accepted_draft && rejected_draft && stopped,
                 "interleaved greedy windows match solo tokens, logits and commits across rejection, stop and one-token budgets");
}

static int masked_greedy_checks(void) {
    const int tokens[] = {5, 6, 7, 8, 9, 10};
    const int32_t winners[] = {6, 7, 8, 9, 10, 11};
    rig g;
    rig_open(&g, always, 1, false, false);
    g.s->engine->vocab.think_start_id = 7;
    g.s->engine->vocab.think_end_id = 9;
    g.s->engine->vocab.endoftext_id = 10;
    ds4_decode_mask mask = {.exclude_stop = true, .eos_token = 8, .think_mode = DS4_THINK_NONE};
    bool ok = ds4_spec_greedy_prefix(g.s, &mask, tokens, winners, 6) == 2;
    mask.think_mode = DS4_THINK_HIGH;
    ok = ok && ds4_spec_greedy_prefix(g.s, &mask, tokens, winners, 6) == 3;
    mask.exclude_stop = false;
    ok = ok && ds4_spec_greedy_prefix(g.s, &mask, tokens, winners, 6) == 5;
    rig_close(&g);
    return check(ok, "matching greedy proposals stop at the request's first excluded token, not its neighbor's");
}

static int ask_checks(uint32_t spare) {
    int bad = 0;
    char what[160];
    for (uint32_t d = 1; d < 8u; d++) {
        const uint32_t want = spare ? (d + 2u < 7u ? d + 2u : 7u) : d;
        rig g;
        rig_open(&g, always, 1, true, false);
        g.win.depth = d;
        rig_cycle(&g);
        fprintf(stderr, "test_spec_window_depth: spare %u, offered depth %u: %u drafts asked, a Muse pass of %u rows\n",
                spare, d, g.f.asked, g.f.asked + 1u);
        snprintf(what, sizeof(what), "spare %u, offered depth %u: the pass asks for the depth%s, at most 7", spare, d,
                 spare ? ", the bonus check and the spare" : " alone");
        bad += check(g.f.fails == 0 && g.f.draft_calls == 1u && g.f.asked == want && g.win.n == d &&
                     g.win.block_n == (want >= d + 2u ? want : 0u), what);
        rig_close(&g);
        rig_open(&g, always, 1, false, false);
        g.win.depth = d;
        rig_cycle(&g);
        snprintf(what, sizeof(what), "no spare drafts, offered depth %u: the pass asks for the depth alone", d);
        bad += check(g.f.fails == 0 && g.f.asked == d && g.win.n == d && g.win.block_n == 0u, what);
        rig_close(&g);
    }
    return bad;
}

static const phase second_draft_wrong[] = {
    {P0 + 3u, 1, CHEAP_COSTS}, {P0 + 4u, 0, CHEAP_COSTS}, {P0 + 2000u, 1, CHEAP_COSTS},
};

static int reuse_checks(uint32_t spare) {
    int bad = 0;
    char what[160];
    rig g;
    rig_open(&g, always, 1, true, false);
    g.win.depth = 2u;
    rig_cycle(&g);
    rig_cycle(&g);
    snprintf(what, sizeof(what), "spare %u, both offered drafts kept and the bonus the stored next draft: %s", spare,
             spare ? "the stored spare is offered without a pass" : "nothing is stored, the pass runs");
    bad += check(g.f.fails == 0 &&
                 (spare ? g.win.reused == 1u && g.f.draft_calls == 1u && g.win.n == 1u &&
                          g.win.drafts[0] == fake_draft_at(&g.f, g.f.pos + 1u)
                        : g.win.reused == 0u && g.f.draft_calls == 2u), what);
    rig_cycle(&g);
    snprintf(what, sizeof(what), "spare %u: the next verify takes the draft a fresh pass gives its position", spare);
    bad += check(g.f.fails == 0, what);
    rig_close(&g);
    if (!spare) return bad;
    rig_open(&g, always, 1, true, false);
    g.win.depth = 2u;
    rig_cycle(&g);
    g.win.block[2] = (g.win.block[2] + 1) % 30;
    rig_cycle(&g);
    bad += check(g.f.fails == 0 && g.win.reused == 0u && g.f.draft_calls == 2u,
                 "a bonus other than the stored next draft: the pass runs");
    rig_close(&g);
    rig_open(&g, second_draft_wrong, 3, true, false);
    g.win.depth = 2u;
    rig_cycle(&g);
    rig_cycle(&g);
    bad += check(g.f.fails == 0 && g.win.reused == 0u && g.f.draft_calls == 2u,
                 "an offered draft rejected: the pass runs");
    rig_close(&g);
    return bad;
}

static int spare_default_checks(void) {
    fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        unsetenv("DS4_SPEC_WINDOW_SPARE");
        const int bad = ask_checks(0u) + reuse_checks(0u) + block_checks(0u);
        fflush(stderr);
        _exit(bad ? 1 : 0);
    }
    int status = 0;
    const bool waited = pid > 0 && waitpid(pid, &status, 0) == pid;
    return check(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                 "no DS4_SPEC_WINDOW_SPARE: the pass asks for the offered depth alone and nothing is reused");
}

static const phase pricey_pass[] = {
    {P0 + 1500u, 1, {.plain_ms = 0.1, .forward_ms = 0.1, .row_ms = 0.01, .draft_ms = 1.0}},
};

static int reused_cost_checks(void) {
    run_result r = run(pricey_pass, 1, (run_opts){.greedy = true, .block_drafts = true, .rows = 16u}, 0x7531u);
    double cheapest = 0.0;
    for (uint32_t d = 1; d < DS4_SPEC_WINDOW_MAX; d++)
        if (r.ms[d] > 0.0 && (cheapest == 0.0 || r.ms[d] < cheapest)) cheapest = r.ms[d];
    fprintf(stderr, "test_spec_window_depth: a 1 ms pass, reused spares: %llu reused, depth 1 (the reused cycles) "
            "%.2f ms, cheapest depth %.2f ms\n", (unsigned long long)r.reused, r.ms[1], cheapest);
    const int bad = check(r.f.fails == 0 && r.reused > 0 && r.ms[1] > 0.0 && cheapest >= 1.0,
                          "a reused cycle is priced with the pass it reused: no depth's cost leaves the pass out");
    run_free(&r);
    return bad;
}

static uint32_t pick_after(const double *ms, uint64_t cycles) {
    rig g;
    rig_open(&g, always, 1, false, true);
    if (ms) {
        g.win.cost_ready = true;
        g.win.copy_rate = 0.6;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g.win.p[j] = 0.7;
        memcpy(g.win.ms, ms, 8u * sizeof(ms[0]));
    }
    g.win.cost_cycles = cycles;
    rig_cycle(&g);
    const uint32_t asked = g.f.fails == 0 ? g.f.asked : 0u;
    rig_close(&g);
    return asked;
}

static const phase dear_rows[] = {
    {P0 + 400u, 0, {.plain_ms = 0.2, .forward_ms = 0.2, .row_ms = 1.0, .draft_ms = 0.1}},
};

static int search_checks(void) {
    static const double one[8] = {0, 10.0};
    static const double two_slower[8] = {0, 10.0, 100.0};
    static const double two_faster[8] = {0, 10.0, 11.0};
    static const double three_slower[8] = {0, 10.0, 11.0, 100.0};
    int bad = 0;
    const char *cf_env = getenv("DS4_SPEC_COST_COLD_FIX");
    const bool cold_fix = !cf_env || !cf_env[0] || strcmp(cf_env, "0") != 0;
    const char *rf_env = getenv("DS4_SPEC_COST_RAMP_FIX");
    const bool ramp_fix = !rf_env || !rf_env[0] || strcmp(rf_env, "0") != 0;
    bad += check(pick_after(NULL, 0u) == (ramp_fix ? 2u : 1u),
                 "the first cost search starts at depth 2 with ramp fix (or depth 1 when off)");
    bad += check(pick_after(one, 0u) == 2u, "depth 1 measured: the search climbs to depth 2");
    bad += check(pick_after(two_faster, 0u) == (ramp_fix ? 4u : 3u),
                 "depth 2 faster a token than depth 1: slope jumps to optimal 4 (or climbs to 3 when off)");
    bad += check(pick_after(two_slower, 0u) == 1u,
                 "depth 2 slower a token than depth 1: the search stops and takes depth 1, not an unmeasured 7");
    bad += check(pick_after(three_slower, 0u) == 2u, "stopped above depth 2: the best measured depth");
    bad += check(pick_after(three_slower, 7u) == 3u, "every eighth cycle probes one deeper");
    bad += check(pick_after(three_slower, 3u) == (cold_fix ? 2u : 1u),
                 "four cycles later it holds depth 2 with cold fix (or probes 1 when off)");
    static const double four_slower[8] = {0, 10.0, 11.0, 12.0, 100.0};
    bad += check(pick_after(four_slower, 3u) == 2u, "four cycles later depth 3 still probes one shallower (depth 2)");
    run_result r = run(dear_rows, 1, (run_opts){.greedy = true, .by_cost = true, .clock = true, .rows = 8u}, 0x1122u);
    fake_clock_on = false;
    fprintf(stderr, "test_spec_window_depth: cost rule, dear rows, drafts never kept, the fake's clock: first verify "
            "%u rows, widest %u rows, %llu verifies\n", r.f.first_rows, r.f.max_rows, (unsigned long long)r.f.forwards);
    bad += check(r.f.fails == 0 && r.f.first_rows == (ramp_fix ? 3u : 2u) && r.f.max_rows == 3u,
                 "cost rule, dear rows: the search never verifies deeper than the depth past the best");
    bad += check(fabs(r.ms[1] - 2.3) < 1e-9 && fabs(r.ms[2] - 3.3) < 1e-9,
                 "the window's cost table holds the fake clock's cycle times (2.3 and 3.3 ms), not wall time");
    run_free(&r);
    return bad;
}

static void alone_open(rig *g, const phase *phases, const double *ms, uint32_t n_ms) {
    rig_open(g, phases, 1, false, true);
    g->ops.steps_alone = true;
    g->win.cost_ready = true;
    g->win.copy_rate = 0.6;
    for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g->win.p[j] = 0.7;
    memcpy(g->win.ms, ms, n_ms * sizeof(ms[0]));
    g->win.plain_ms = 1.0;
}

static const double best_one[8] = {0, 10.0, 100.0};

static uint32_t alone_pick(const double *ms, uint32_t n_ms, uint64_t cycles, uint32_t skip_run) {
    rig g;
    alone_open(&g, always, ms, n_ms);
    g.win.cost_cycles = cycles;
    g.win.skip_run = skip_run;
    rig_cycle(&g);
    const uint32_t asked = g.f.fails == 0 && g.f.draft_calls == 1u ? g.f.asked : 0u;
    rig_close(&g);
    return asked;
}

static const phase alone_rows[] = {
    {P0 + 400u, 0, {.plain_ms = 1.0, .forward_ms = 5.0, .row_ms = 5.0, .draft_ms = 1.0}},
};

static const phase alone_kept[] = {
    {P0 + 400u, 1, {.plain_ms = 1.0, .forward_ms = 5.0, .row_ms = 5.0, .draft_ms = 1.0}},
};

static uint64_t plains_to_forced(double depth_one_ms) {
    rig g;
    const double ms[3] = {0, depth_one_ms, 100.0};
    alone_open(&g, alone_rows, ms, 3u);
    for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g.win.p[j] = 0.6;
    fake_clock_on = true;
    fake_clock = 1.0;
    while (g.f.n_asks == 0u && g.f.pos < P0 + 200u) rig_cycle(&g);
    fake_clock_on = false;
    const uint64_t plains = g.f.fails == 0 && g.f.n_asks == 1u ? g.f.ask_plains[0] : 0u;
    rig_close(&g);
    return plains;
}

static int alone_probe_checks(void) {
    int bad = 0;
    bad += check(alone_pick(best_one, 3u, 0u, 0u) == 0u, "no depth pays a plain step's rate: the window steps alone, no pass");
    bad += check(alone_pick(best_one, 3u, 0u, 64u) == 1u, "a forced draft measures the best depth again");
    bad += check(alone_pick(best_one, 2u, 0u, 64u) == 2u, "a forced draft at an unmeasured depth measures that depth");
    static const double best_three[8] = {0, 10.0, 11.0, 12.0, 100.0};
    bad += check(alone_pick(best_three, 5u, 3u, 64u) == 2u,
                 "a forced draft whose pick is the shallower probe asks the shallower depth");
    bad += check(alone_pick(best_one, 3u, 7u, 64u) == 1u, "a forced draft on the deeper probe's turn asks the best depth");
    const uint64_t paced = plains_to_forced(1.6615), soonest = plains_to_forced(1.61), latest = plains_to_forced(5.0);
    fprintf(stderr, "test_spec_window_depth: stepping alone, a cycle believed to lose 0.0615 / 0.01 / 3.4 ms against "
            "1 ms plain steps: the forced draft after %llu / %llu / %llu plain steps\n", (unsigned long long)paced,
            (unsigned long long)soonest, (unsigned long long)latest);
    bad += check(paced == 21u, "a forced draft comes once the plain steps since the last are worth its loss 333 times");
    bad += check(soonest == 9u && latest == 65u, "forced drafts come no sooner than eight plain steps, no later than 64");
    rig h;
    alone_open(&h, alone_kept, best_one, 3u);
    fake_clock_on = true;
    fake_clock = 1.0;
    h.win.skip_run = 5u;
    h.win.plain_ms = 1000.0;
    rig_cycle(&h);
    rig_cycle(&h);
    fake_clock_on = false;
    bad += check(h.f.fails == 0 && h.f.n_asks >= 1u && h.win.skip_run == 0u,
                 "a call that pays restarts the count to the next forced draft");
    rig_close(&h);
    rig d;
    alone_open(&d, alone_rows, best_one, 3u);
    d.win.p_seen[0] = 10.0;
    d.win.p_held[0] = 9.0;
    d.win.p_seen[1] = 10.0;
    d.win.p_held[1] = 2.0;
    d.win.p[0] = 0.85;
    d.win.p[1] = 0.3;
    const double apart = d.win.p[0] - d.win.p[1];
    fake_clock_on = true;
    fake_clock = 1.0;
    for (int i = 0; i < 60; i++) rig_cycle(&d);
    fake_clock_on = false;
    const double after = fabs(d.win.p[0] - d.win.p[1]);
    fprintf(stderr, "test_spec_window_depth: 60 plain steps alone: the second draft's chance %.3f from the first's, was "
            "%.3f\n", after, apart);
    bad += check(d.f.fails == 0 && d.f.n_asks == 0u && after < 0.25 * apart,
                 "a depth the window no longer offers drifts to the shallower depth's chance");
    rig_close(&d);
    rig g;
    rig_open(&g, alone_rows, 1, false, true);
    g.ops.steps_alone = true;
    g.win.cost_ready = true;
    g.win.copy_rate = 0.6;
    for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g.win.p[j] = 0.7;
    g.win.ms[1] = 50.0;
    g.win.ms[2] = 200.0;
    g.win.plain_ms = 1.0;
    fake_clock_on = true;
    fake_clock = 1.0;
    while (g.f.n_asks < 3u && g.f.pos < P0 + 400u) rig_cycle(&g);
    fake_clock_on = false;
    bool best_only = g.f.n_asks == 3u;
    for (uint32_t i = 0; i < g.f.n_asks; i++) best_only = best_only && g.f.asks[i] == 1u;
    fprintf(stderr, "test_spec_window_depth: stepping alone, depth 1's first sample 50 ms against 16: forced drafts "
            "asked %u %u %u, the first after %llu plain steps, depth 1 now %.2f ms\n", g.f.asks[0], g.f.asks[1],
            g.f.asks[2], (unsigned long long)g.f.ask_plains[0], g.win.ms[1]);
    bad += check(g.f.fails == 0 && best_only, "forced drafts while stepping alone ask the best depth");
    bad += check(g.f.ask_plains[0] <= 65u && g.win.ms[1] < 50.0,
                 "an inflated first sample of the best depth is measured again within 64 plain steps");
    rig_close(&g);
    return bad;
}

#define BRIEF_VERIFY {[2] = 63.0, [3] = 79.0, [4] = 79.0, [5] = 99.0, [6] = 119.0, [7] = 139.0, [8] = 159.0}
static const phase two_stages_brief[] = {
    {P0 + 512u, 3, {.plain_ms = 42.4, .draft_ms = 11.0, .verify_ms = BRIEF_VERIFY, .after_shadow_ms = 1.8, .accept = 0.67}},
};
#define AS_RUN_VERIFY {[2] = 68.7, [3] = 90.9, [4] = 113.1, [5] = 135.3, [6] = 157.5, [7] = 179.7, [8] = 201.9}
#define AS_RUN_COSTS(keep) {.plain_ms = 42.4, .draft_ms = 11.0, .verify_ms = AS_RUN_VERIFY, .after_shadow_ms = 1.8, \
                            .accept = keep}
static const phase two_stages_poor[] = {{P0 + 512u, 3, AS_RUN_COSTS(0.45)}};
static const phase two_stages_as_run[] = {{P0 + 512u, 3, AS_RUN_COSTS(0.73)}};
#define ALONE_VERIFY {[2] = 51.0, [3] = 65.0, [4] = 79.0, [5] = 93.0, [6] = 107.0, [7] = 121.0, [8] = 135.0}
#define ALONE_COSTS(keep) {.plain_ms = 38.0, .draft_ms = 11.7, .verify_ms = ALONE_VERIFY, .accept = keep}
static const phase alone_rise[] = {{P0 + 2000u, 3, ALONE_COSTS(0.45)}, {P0 + 3000u, 3, ALONE_COSTS(0.85)}};
static const phase alone_fall[] = {{P0 + 1000u, 3, ALONE_COSTS(0.85)}, {P0 + 2000u, 3, ALONE_COSTS(0.45)}};
static const phase tensor_pair[] = {
    {P0 + 512u, 3, {.plain_ms = 38.5, .draft_ms = 11.5, .accept = 0.68,
                    .verify_ms = {[2] = 50.0, [3] = 63.0, [4] = 78.0, [5] = 98.0, [6] = 113.0, [7] = 127.0, [8] = 140.0}}},
};
static const phase tensor_pair_cold[] = {
    {P0 + 512u, 3, {.plain_ms = 38.5, .draft_ms = 11.5, .accept = 0.9, .first_verify_ms = 200.0,
                    .verify_ms = {[2] = 50.0, [3] = 63.0, [4] = 78.0, [5] = 98.0, [6] = 113.0, [7] = 127.0, [8] = 140.0}}},
};
static const phase hy4_mbp_code[] = {
    {P0 + 512u, 3, {.plain_ms = 27.5, .draft_ms = 3.0, .accept = 0.80,
                    .verify_ms = {[2] = 34.5, [3] = 40.5, [4] = 46.5, [5] = 52.5}}},
};
#define STAGES_VERIFY {[2] = 71.0, [3] = 97.0, [4] = 115.0, [5] = 147.0, [6] = 172.0, [7] = 197.0, [8] = 222.0}
#define STAGES_COSTS(keep) {.plain_ms = 44.4, .draft_ms = 12.0, .verify_ms = STAGES_VERIFY, .after_verify_ms = 2.0, \
                            .after_shadow_ms = 1.8, .first_verify_ms = 36.0, .accept = keep}
static const phase stages_prose[] = {{P0 + 2048u, 3, STAGES_COSTS(0.3)}};
static const phase stages_code[] = {{P0 + 2048u, 3, STAGES_COSTS(0.7)}};
static const phase stages_high[] = {{P0 + 2048u, 3, STAGES_COSTS(0.9)}};
static const phase stages_rise[] = {{P0 + 2000u, 3, STAGES_COSTS(0.45)}, {P0 + 4000u, 3, STAGES_COSTS(0.9)}};
static const phase stages_fall[] = {{P0 + 1000u, 3, STAGES_COSTS(0.9)}, {P0 + 2000u, 3, STAGES_COSTS(0.45)}};
static const phase stages_drop[] = {{P0 + 1000u, 3, STAGES_COSTS(0.9)}, {P0 + 2000u, 3, STAGES_COSTS(0.6)}};
#define EVEN_VERIFY {[2] = 67.8, [3] = 89.9, [4] = 111.4, [5] = 143.4, [6] = 168.0, [7] = 193.0, [8] = 218.0}
static const phase stages_even[] = {
    {P0 + 2048u, 3, {.plain_ms = 43.5, .draft_ms = 10.5, .verify_ms = EVEN_VERIFY, .after_verify_ms = 2.0,
                     .after_shadow_ms = 1.8, .first_verify_ms = 36.0, .accept = 0.7}},
};

static int measured_checks(const phase *ph, const char *label, double least, bool must_draft, bool routed) {
    enum { STREAMS = 8 };
    double tokens = 0.0, spent = 0.0, lucky = 0.0;
    uint64_t forwards = 0, plains = 0, fails = 0, shadows = 0, closes = 0, epochs = 0;
    for (uint64_t k = 1; k <= STREAMS; k++) {
        run_result r = run(ph, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true, .clock = true,
                                             .pipeline = routed, .guard = true, .rows = 8u, .stream = k}, 0x4242u);
        fake_clock_on = false;
        tokens += (double)(r.f.pos - P0);
        spent += r.spent_ms;
        forwards += r.f.forwards;
        plains += r.f.plains;
        fails += r.f.fails;
        shadows += r.shadows;
        closes += r.closes;
        epochs += r.epochs;
        for (uint32_t q = P0; q < r.f.pos; q++) lucky += draft_luck(&r.f, q) < ph->cost.accept;
        run_free(&r);
    }
    const double against_plain = tokens / spent * ph->cost.plain_ms;
    fprintf(stderr, "test_spec_window_depth: cost rule, %s: %.0f tokens over %d sessions in %.1f ms, drafts right "
            "%.3f, %.3f of plain stepping's tokens a millisecond, %llu verifies, %llu plain steps, %llu shadow "
            "passes, guard closed %llu times, %llu trials\n", label, tokens, STREAMS, spent, lucky / tokens,
            against_plain, (unsigned long long)forwards, (unsigned long long)plains, (unsigned long long)shadows,
            (unsigned long long)closes, (unsigned long long)epochs);
    char what[200];
    snprintf(what, sizeof(what), "cost rule, %s: %s %.3f of plain stepping's tokens a millisecond", label,
             must_draft ? "it drafts and makes at least" : "at least", least);
    return check(fails == 0 && against_plain >= least && (!must_draft || forwards > 0u), what);
}

static int hy4_slope_checks(void) {
    int bad = 0;
    {
        rig g;
        static const phase hy4_plain19[] = {{P0 + 400u, 1, {.plain_ms = 19.0, .draft_ms = 2.0}}};
        static const double two_hy4[8] = {0, 40.0, 47.0};
        alone_open(&g, hy4_plain19, two_hy4, 3u);
        g.win.plain_ms = 19.0;
        g.win.plain_avg = 19.0;
        g.win.pass_ms = 2.0;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g.win.p[j] = 0.80;
        fake_clock_on = true;
        fake_clock = 1.0;
        rig_cycle(&g);
        fake_clock_on = false;
        const char *rf_env = getenv("DS4_SPEC_COST_RAMP_FIX");
        const bool ramp_fix = !rf_env || !rf_env[0] || strcmp(rf_env, "0") != 0;
        const uint32_t asked = g.f.fails == 0 && g.f.draft_calls == 1u ? g.f.asked : 0u;
        fprintf(stderr, "test_spec_window_depth: single-machine slope check (plain=19, ms[1]=40, ms[2]=47, p=0.80): "
                "asked=%u\n", asked);
        bad += check(asked == (ramp_fix ? 4u : 3u),
                     "single-machine unmeasured depth extrapolates slope and drafts optimal depth instead of stepping alone");
        rig_close(&g);
    }
    enum { STREAMS = 8 };
    double tokens = 0.0, spent = 0.0;
    uint64_t fails = 0, forwards = 0;
    uint32_t max_rows = 0;
    for (uint64_t k = 1; k <= STREAMS; k++) {
        run_result r = run(hy4_mbp_code, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                       .clock = true, .guard = true, .rows = 5u, .stream = k},
                           0x4242u);
        fake_clock_on = false;
        tokens += (double)(r.f.pos - P0);
        spent += r.spent_ms;
        fails += r.f.fails;
        forwards += r.f.forwards;
        if (r.f.max_rows > max_rows) max_rows = r.f.max_rows;
        run_free(&r);
    }
    const double against_plain = tokens / spent * hy4_mbp_code[0].cost.plain_ms;
    fprintf(stderr, "test_spec_window_depth: cost rule, HY4-Flash alone (rows=5, kept 0.80): %.3f of plain, "
            "widest %u rows, %llu verifies\n", against_plain, max_rows, (unsigned long long)forwards);
    bad += check(fails == 0 && max_rows == 5u && against_plain >= 1.50,
                 "HY4-Flash alone at 0.80 kept climbs to 5 verify rows and makes at least 1.50x plain");
    return bad;
}

static int cold_first_checks(void) {
    run_result r = run(tensor_pair_cold, 1, (run_opts){.greedy = true, .steps_alone = true, .clock = true, .rows = 8u},
                       0x4242u);
    fake_clock_on = false;
    const double stepped = plain_share(&r, P0, P0 + 200u);
    fprintf(stderr, "test_spec_window_depth: a tensor pair kept 0.9, its first verify 200 ms slower: %.3f of the first "
            "200 tokens stepped alone\n", stepped);
    const int bad = check(r.f.fails == 0 && stepped < 0.2, "one slow first cycle does not stop a window that steps "
                          "alone from drafting");
    run_free(&r);
    return bad;
}

static uint32_t plains_to_resume(const fake *f, uint32_t from, uint32_t to) {
    uint32_t plains = 0;
    for (uint32_t q = from; q < to; q++) {
        if (f->by_plain[q]) {
            plains++;
            continue;
        }
        if (!f->starts[q]) continue;
        uint32_t r = q + 1u;
        while (r < to && !f->by_plain[r] && !f->starts[r]) r++;
        if (r < to && f->starts[r]) return plains;
    }
    return plains;
}

static uint32_t cycles_to_stop(const fake *f, uint32_t from, uint32_t to) {
    uint32_t cycles = 0;
    for (uint32_t q = from; q + 1u < to; q++) {
        if (f->by_plain[q] && f->by_plain[q + 1u]) return cycles;
        cycles += f->starts[q];
    }
    return cycles;
}

static int shift_checks(const phase *ph, const char *label, bool rises, uint32_t most, bool routed) {
    enum { STREAMS = 8 };
    const uint32_t change = ph[0].until;
    uint32_t worst = 0, sum = 0;
    uint64_t fails = 0;
    for (uint64_t k = 1; k <= STREAMS; k++) {
        run_result r = run(ph, 2, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true, .clock = true,
                                             .pipeline = routed, .guard = true, .rows = 8u, .stream = k}, 0x4242u);
        fake_clock_on = false;
        const uint32_t n = rises ? plains_to_resume(&r.f, change, r.f.pos) : cycles_to_stop(&r.f, change, r.f.pos);
        if (n > worst) worst = n;
        sum += n;
        fails += r.f.fails;
        run_free(&r);
    }
    fprintf(stderr, "test_spec_window_depth: cost rule, %s: %s after the change %.1f on average, %u at worst over %d "
            "sessions\n", label, rises ? "plain steps before drafting resumes" : "verifies before stepping alone",
            (double)sum / STREAMS, worst, STREAMS);
    char what[160];
    snprintf(what, sizeof(what), "cost rule, %s: %s within %u %s", label,
             rises ? "drafting resumes" : "the window steps alone", most, rises ? "plain steps" : "verifies");
    return check(fails == 0 && worst <= most, what);
}

enum { RING_FEAT = 16, RING_POS = 1024 };

typedef struct {
    uint32_t feat[RING_FEAT];
    uint32_t ring[RING_POS];
    uint32_t pos, behind, end, plain_commits;
} ring_model;

static void ring_commit(ring_model *m, uint32_t pos0, uint32_t rows) {
    for (uint32_t i = 0; i < rows; i++) m->ring[pos0 + i] = m->feat[i];
    m->end = pos0 + rows;
}

static void ring_forward(ring_model *m, uint32_t T, bool lazy, bool verify, uint32_t kept) {
    const muse_ring_plan p = muse_ring_plan_for(m->behind, RING_FEAT, !verify && lazy && T == 1u, T, 0u);
    if (p.flush) {
        ring_commit(m, m->pos - m->behind, m->behind);
        m->behind = 0;
        if (lazy && T == 1u) m->plain_commits++;
    }
    for (uint32_t i = 0; i < T; i++) m->feat[p.row + i] = m->pos + i + 1u;
    if (!verify && p.defer) {
        m->behind += T;
    } else if (!verify) {
        ring_commit(m, m->pos, T);
        if (lazy && T == 1u) m->plain_commits++;
    }
    if (verify) ring_commit(m, m->pos, kept);
    m->pos += verify ? kept : T;
}

static void ring_catch_up(ring_model *m) {
    if (m->behind) ring_commit(m, m->pos - m->behind, m->behind);
    m->behind = 0;
}

static int ring_checks(void) {
    static ring_model eager, lazy;
    memset(&eager, 0, sizeof(eager));
    memset(&lazy, 0, sizeof(lazy));
    ring_forward(&eager, 10u, false, false, 0u);
    ring_forward(&lazy, 10u, false, false, 0u);
    uint64_t rng = 0x5151u;
    uint32_t plains = 0, drafts = 0, parted = 0;
    while (lazy.pos + 64u < RING_POS) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t steps = 1u + (uint32_t)(rng >> 33) % 40u;
        for (uint32_t i = 0; i < steps; i++) {
            ring_forward(&eager, 1u, false, false, 0u);
            ring_forward(&lazy, 1u, true, false, 0u);
        }
        plains += steps;
        if ((rng >> 20) % 5u == 0u) {
            ring_forward(&eager, 1u, false, false, 0u);
            ring_forward(&lazy, 1u, false, false, 0u);
        }
        ring_catch_up(&lazy);
        drafts++;
        for (uint32_t q = 0; q < lazy.pos; q++)
            if (lazy.ring[q] != eager.ring[q] || lazy.ring[q] != q + 1u) parted++;
        if (lazy.end != lazy.pos || eager.end != eager.pos || lazy.pos != eager.pos) parted++;
        const uint32_t T = 2u + (uint32_t)(rng >> 40) % 7u;
        const uint32_t kept = 1u + (uint32_t)(rng >> 48) % T;
        ring_forward(&eager, T, false, true, kept);
        ring_forward(&lazy, T, true, true, kept);
    }
    fprintf(stderr, "test_spec_window_depth: ring backlog of at most %u rows: %u plain steps, %u drafting resumptions, "
            "%u ring commits from plain steps, %u positions parted\n", RING_FEAT, plains, drafts, lazy.plain_commits,
            parted);
    int bad = check(parted == 0u, "a deferred ring commit gives the drafter the ring that committing every step gives");
    bad += check(lazy.plain_commits <= plains / RING_FEAT,
                 "plain steps commit the ring only when the backlog reaches the feature buffer's rows");
    return bad;
}

enum { HELD_CAP = 16, HELD_POS = 4096, HELD_WRONG = 0x7fffffff };

typedef struct {
    ds4_dflash_draft d;
    uint32_t feat[HELD_CAP];
    uint32_t ring[HELD_POS];
    uint32_t end, overwritten;
} held_model;

static uint32_t held_settle(held_model *m) {
    if (m->d.held == 0u) return 0u;
    for (uint32_t k = 0; k < m->d.held; k++) {
        const uint32_t q = m->d.held_pos + k;
        m->ring[q] = m->feat[ds4_dflash_draft_row(&m->d, q)];
    }
    m->end = m->d.held_pos + m->d.held;
    (void)ds4_dflash_draft_settle(&m->d);
    return 1u;
}

static uint32_t held_eval(held_model *m, uint32_t row0, uint32_t rows, uint32_t pos, bool right) {
    const uint32_t settled = ds4_dflash_draft_holds(&m->d, row0, rows) ? held_settle(m) : 0u;
    if (ds4_dflash_draft_holds(&m->d, row0, rows)) m->overwritten++;
    for (uint32_t i = 0; i < rows; i++) m->feat[row0 + i] = right ? pos + i + 1u : HELD_WRONG;
    return settled;
}

static int held_checks(void) {
    static held_model m;
    memset(&m, 0, sizeof(m));
    m.d.feat_cap = HELD_CAP;
    uint64_t rng = 0x7171u;
    uint32_t pos = 0, plains = 0, passes = 0, parted = 0, kept_guesses = 0, plain_settles = 0;
    bool guessed = false;
    while (pos + 80u < HELD_POS) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t steps = 1u + (uint32_t)(rng >> 33) % 60u;
        for (uint32_t i = 0; i < steps; i++) {
            if (guessed) kept_guesses++;
            else plain_settles += held_eval(&m, ds4_dflash_draft_row(&m.d, pos), 1u, pos, true);
            const uint32_t next = ds4_dflash_draft_row(&m.d, pos + 1u);
            if (ds4_dflash_draft_holds(&m.d, next, 1u)) plain_settles += held_settle(&m);
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            guessed = (rng >> 40) % 10u < 3u;
            plain_settles += held_eval(&m, next, 1u, pos + 1u, guessed);
            if (!ds4_dflash_draft_hold(&m.d, pos)) {
                plain_settles += held_settle(&m);
                if (!ds4_dflash_draft_hold(&m.d, pos)) parted++;
            }
            pos++;
            plains++;
        }
        guessed = false;
        held_settle(&m);
        passes++;
        if (m.end != pos) parted++;
        for (uint32_t q = 0; q < pos; q++) parted += m.ring[q] != q + 1u;
        const uint32_t T = 2u + (uint32_t)(rng >> 44) % 7u;
        const uint32_t kept = 1u + (uint32_t)(rng >> 52) % T;
        held_eval(&m, 0u, T, pos, true);
        held_settle(&m);
        for (uint32_t i = 0; i < kept; i++) m.ring[pos + i] = m.feat[i];
        m.end = pos + kept;
        pos += kept;
    }
    fprintf(stderr, "test_spec_window_depth: routed backlog in a feature buffer of %u rows, the next row guessed ahead: "
            "%u plain steps, %u kept guesses, %u draft passes, %u commits from plain steps, %u rows overwritten "
            "while held, %u positions parted\n", HELD_CAP, plains, kept_guesses, passes, plain_settles, m.overwritten,
            parted);
    int bad = check(parted == 0u && m.overwritten == 0u,
                    "a routed backlog gives every draft pass the ring that committing every step gives, and no "
                    "capture lands on a held row");
    bad += check(plain_settles <= plains / (HELD_CAP - 1u),
                 "plain steps commit the routed backlog only when the next row would land on a held one");
    return bad;
}

static int distribution_checks(const run_result *r, const char *label) {
    static const double p[3] = {0.6, 0.3, 0.1};
    double chi = 0.0, chi_pairs = 0.0;
    uint64_t total = 0, pair_total = 0;
    for (int a = 0; a < 3; a++) {
        total += r->freq[a];
        for (int b = 0; b < 3; b++) pair_total += r->pairs[a][b];
    }
    for (int a = 0; a < 3; a++) {
        const double want = p[a] * (double)total;
        chi += ((double)r->freq[a] - want) * ((double)r->freq[a] - want) / want;
        for (int b = 0; b < 3; b++) {
            const double wp = p[a] * p[b] * (double)pair_total;
            chi_pairs += ((double)r->pairs[a][b] - wp) * ((double)r->pairs[a][b] - wp) / wp;
        }
    }
    fprintf(stderr, "test_spec_window_depth: %s: %llu tokens, %.4f / %.4f / %.4f against 0.6 / 0.3 / 0.1, chi-square "
            "%.2f (2 df), pairs %.2f (8 df), %.2f stepped alone, %llu verifies, %llu plain steps, %llu reused\n", label,
            (unsigned long long)total, (double)r->freq[0] / (double)total, (double)r->freq[1] / (double)total,
            (double)r->freq[2] / (double)total, chi, chi_pairs, plain_share(r, P0, P0 + 60000u),
            (unsigned long long)r->f.forwards, (unsigned long long)r->f.plains, (unsigned long long)r->reused);
    char what[160];
    snprintf(what, sizeof(what), "%s: the drawn tokens follow the target (p = 0.0001 bounds)", label);
    return check(chi < 18.42 && chi_pairs < 26.12, what);
}

static int pos_jump_run(bool reset_on, double *against_plain_out, uint64_t *closes_out, double *plain_avg_out) {
    static const phase jump_phases[] = {
        {10000u, 3, {.plain_ms = 37.7, .draft_ms = 11.0, .accept = 0.72,
                     .verify_ms = {[2] = 49.0, [3] = 61.0, [4] = 73.0, [5] = 89.0, [6] = 104.0, [7] = 120.0, [8] = 135.0}}},
        {CTX, 3, {.plain_ms = 61.1, .draft_ms = 12.5, .accept = 0.72,
                  .verify_ms = {[2] = 79.0, [3] = 95.0, [4] = 111.0, [5] = 127.0, [6] = 143.0, [7] = 159.0, [8] = 175.0}}},
    };
    fflush(stderr);
    int fd[2];
    if (pipe(fd) != 0) return 1;
    const pid_t pid = fork();
    if (pid == 0) {
        close(fd[0]);
        if (reset_on) unsetenv("DS4_SPEC_COST_POS_RESET");
        else setenv("DS4_SPEC_COST_POS_RESET", "0", 1);
        rig g;
        rig_open(&g, jump_phases, 2, false, true);
        g.ops.steps_alone = true;
        g.ops.guard = true;
        g.f.stream = 7u;
        g.f.pos = 1300u;
        fake_clock_on = true;
        fake_clock = 1.0;
        while (g.f.pos < 1556u) rig_cycle(&g);
        const uint64_t closes0 = g.win.guard_closes;
        g.f.pos = 111000u;
        g.win.parent = tgt(g.f.pos);
        g.win.n = 3u;
        g.win.draw_drafts = true;
        const double t0 = fake_clock;
        const uint32_t p0 = g.f.pos;
        while (g.f.pos < 111256u) rig_cycle(&g);
        const double spent = (fake_clock - t0) * 1000.0;
        const double against = (double)(g.f.pos - p0) / spent * 61.1;
        const uint64_t closes = g.win.guard_closes - closes0;
        const double plain_avg = g.win.plain_avg;
        double down_plain = 0.0, eq_plain = 0.0;
        if (reset_on) {
            g.f.pos = 7000u;
            rig_cycle(&g);
            down_plain = g.win.plain_avg;
            g.f.pos = g.win.cost_pos + 4096u;
            rig_cycle(&g);
            eq_plain = g.win.plain_avg;
        }
        const uint64_t fails = g.f.fails;
        fake_clock_on = false;
        rig_close(&g);
        struct { double against, plain_avg, down_plain, eq_plain; uint64_t closes, fails; } out = {
            against, plain_avg, down_plain, eq_plain, closes, fails,
        };
        const ssize_t w = write(fd[1], &out, sizeof(out));
        close(fd[1]);
        _exit(w == (ssize_t)sizeof(out) ? 0 : 1);
    }
    close(fd[1]);
    struct { double against, plain_avg, down_plain, eq_plain; uint64_t closes, fails; } out = {0};
    const ssize_t n = read(fd[0], &out, sizeof(out));
    close(fd[0]);
    int status = 0;
    const bool waited = pid > 0 && waitpid(pid, &status, 0) == pid;
    if (!waited || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || n != (ssize_t)sizeof(out) || out.fails != 0)
        return 1;
    if (reset_on && (fabs(out.down_plain - 37.7) > 1.0 || fabs(out.eq_plain - 61.1) > 1.0)) return 1;
    *against_plain_out = out.against;
    *closes_out = out.closes;
    *plain_avg_out = out.plain_avg;
    return 0;
}

static int glm53_dfly2_short_checks(void) {
    static const double vms[DS4_SPEC_WINDOW_CHUNK + 1u] = {
        [2] = 23.9, [3] = 28.0, [4] = 32.3, [5] = 36.5, [6] = 40.7
    };
    const double accs[] = {0.65, 0.55, 0.25};
    const char *names[] = {"normal 0.65", "medium 0.55", "hard 0.25"};
    const char *cf_env = getenv("DS4_SPEC_COST_COLD_FIX");
    const bool cold_fix = !cf_env || !cf_env[0] || strcmp(cf_env, "0") != 0;
    const char *rf_env = getenv("DS4_SPEC_COST_RAMP_FIX");
    const bool ramp_fix = !rf_env || !rf_env[0] || strcmp(rf_env, "0") != 0;
    int bad = 0;
    for (size_t ai = 0; ai < 3u; ai++) {
        phase ph = {P0 + 128u, 3, {.plain_ms = 18.5, .draft_ms = 3.4, .accept = accs[ai]}};
        memcpy(ph.cost.verify_ms, vms, sizeof(vms));
        double tokens = 0.0, spent = 0.0;
        uint64_t forwards = 0, plains = 0, closes = 0, fails = 0;
        for (uint64_t k = 1; k <= 32u; k++) {
            run_result r = run(&ph, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                  .clock = true, .guard = true, .rows = 6u, .stream = k}, 0x4242u);
            fake_clock_on = false;
            tokens += (double)(r.f.pos - P0);
            spent += r.spent_ms;
            forwards += r.f.forwards;
            plains += r.f.plains;
            closes += r.closes;
            fails += r.f.fails;
            run_free(&r);
        }
        const double against = tokens / spent * 18.5;
        fprintf(stderr, "test_spec_window_depth: GLM-5.3 DFly2 128-tok (%s): %.3fx plain, %llu verifies, %llu plains, %llu closes\n",
                names[ai], against, (unsigned long long)forwards, (unsigned long long)plains, (unsigned long long)closes);
        if (ai == 0u) {
            bad += check(fails == 0 && against >= (cold_fix ? 1.175 : 1.15) &&
                         plains <= (cold_fix ? (ramp_fix ? 460u : 360u) : 550u),
                         "GLM-5.3 DFly2 128-tok normal 0.65 beats plain cleanly");
        }
        if (ai == 1u) {
            bad += check(fails == 0 && against >= (cold_fix ? 1.045 : 1.02),
                         "GLM-5.3 DFly2 128-tok medium 0.55 beats plain");
        }
        if (ai == 2u) bad += check(fails == 0 && against >= 0.93, "GLM-5.3 DFly2 128-tok hard 0.25 avoids runaway loss");
    }
    {
        phase burst[2] = {
            {P0 + 12u, 3, {.plain_ms = 18.5, .draft_ms = 3.4, .accept = 0.15}},
            {P0 + 128u, 3, {.plain_ms = 18.5, .draft_ms = 3.4, .accept = 0.72}},
        };
        memcpy(burst[0].cost.verify_ms, vms, sizeof(vms));
        memcpy(burst[1].cost.verify_ms, vms, sizeof(vms));
        double tokens = 0.0, spent = 0.0;
        uint64_t forwards = 0, plains = 0, closes = 0, fails = 0;
        for (uint64_t k = 1; k <= 32u; k++) {
            run_result r = run(burst, 2, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                    .clock = true, .guard = true, .rows = 6u, .stream = k}, 0x4242u);
            fake_clock_on = false;
            tokens += (double)(r.f.pos - P0);
            spent += r.spent_ms;
            forwards += r.f.forwards;
            plains += r.f.plains;
            closes += r.closes;
            fails += r.f.fails;
            run_free(&r);
        }
        const double against = tokens / spent * 18.5;
        fprintf(stderr, "test_spec_window_depth: GLM-5.3 DFly2 128-tok (burst 0.15->0.72): %.3fx plain, %llu verifies, %llu plains, %llu closes\n",
                against, (unsigned long long)forwards, (unsigned long long)plains, (unsigned long long)closes);
        bad += check(fails == 0 && against >= (cold_fix ? (ramp_fix ? 1.26 : 1.265) : 1.23),
                     "GLM-5.3 DFly2 128-tok bursty start recovers cleanly");
    }
    {
        phase warm_c0[1] = {{P0 + 64u, 3, {.plain_ms = 18.5, .draft_ms = 3.4, .accept = 0.0}}};
        memcpy(warm_c0[0].cost.verify_ms, vms, sizeof(vms));
        rig g;
        rig_open(&g, warm_c0, 1, false, true);
        g.ops.steps_alone = true;
        g.win.cost_ready = true;
        g.win.plain_ms = 18.5;
        g.win.plain_avg = 18.5;
        g.win.n = 1u;
        g.win.parent = tgt(g.f.pos);
        g.win.drafts[0] = (tgt(g.f.pos + 1u) + 1) % 30;
        g.win.pending_draft_ms = 3.4;
        fake_clock_on = true;
        fake_clock = 1.0;
        rig_cycle(&g);
        fake_clock_on = false;
        const bool timed_ok = cold_fix ? (fabs(g.win.ms[1] - 27.3) < 0.5) : (g.win.ms[1] == 0.0);
        bad += check(g.f.fails == 0 && timed_ok,
                     "Cycle-0 non-outlier timing is recorded only when DS4_SPEC_COST_COLD_FIX is on");
        rig_close(&g);

        rig c1;
        const double ms_c1[3] = {0, 27.3, 100.0};
        alone_open(&c1, alone_rows, ms_c1, 3u);
        c1.win.plain_ms = 18.5;
        c1.win.p[0] = 0.0;
        c1.win.cycles = 1u;
        c1.win.skip_run = 1u;
        fake_clock_on = true;
        fake_clock = 1.0;
        rig_cycle(&c1);
        fake_clock_on = false;
        const bool c1_ok = cold_fix ? (c1.win.n > 0u && c1.win.skip_run == 0u) : (c1.win.n == 0u);
        bad += check(c1.f.fails == 0 && c1_ok,
                     "Cycle-1 single-machine hold resumes drafting and clears skip_run when DS4_SPEC_COST_COLD_FIX is on");
        rig_close(&c1);

        phase spike_c0[1] = {{P0 + 64u, 3, {.plain_ms = 18.5, .draft_ms = 3.4, .first_verify_ms = 80.0, .accept = 1.0}}};
        memcpy(spike_c0[0].cost.verify_ms, vms, sizeof(vms));
        rig s;
        rig_open(&s, spike_c0, 1, false, true);
        s.ops.steps_alone = true;
        s.win.cost_ready = true;
        s.win.plain_ms = 18.5;
        s.win.plain_avg = 18.5;
        s.win.n = 1u;
        s.win.parent = tgt(s.f.pos);
        s.win.drafts[0] = tgt(s.f.pos + 1u);
        s.win.pending_draft_ms = 3.4;
        fake_clock_on = true;
        fake_clock = 1.0;
        rig_cycle(&s);
        fake_clock_on = false;
        bad += check(s.f.fails == 0 && s.win.ms[1] == 0.0,
                     "Cycle-0 cold spike (> 2.2x plain_ms) is still skipped");
        rig_close(&s);

        rig r;
        const double ms_cap[3] = {0, 5.0, 100.0};
        alone_open(&r, alone_rows, ms_cap, 3u);
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) r.win.p[j] = 0.6;
        r.win.cycles = 4u;
        fake_clock_on = true;
        fake_clock = 1.0;
        while (r.f.n_asks == 0u && r.f.pos < P0 + 200u) rig_cycle(&r);
        fake_clock_on = false;
        const uint64_t cap_plains = r.f.fails == 0 && r.f.n_asks == 1u ? r.f.ask_plains[0] : 0u;
        bad += check(cap_plains == (cold_fix ? 17u : 65u),
                     "local recovery cap after Cycle 0 probes within 16 plain steps (64 when off)");
        rig_close(&r);
    }
    return bad;
}

static int pos_jump_checks(void) {
    double on_speed = 0.0, off_speed = 0.0, on_plain = 0.0, off_plain = 0.0;
    uint64_t on_closes = 0, off_closes = 0;
    int bad = 0;
    bad += check(pos_jump_run(true, &on_speed, &on_closes, &on_plain) == 0,
                 "position jump 1.3K -> 111K with DS4_SPEC_COST_POS_RESET=1 ran cleanly");
    bad += check(pos_jump_run(false, &off_speed, &off_closes, &off_plain) == 0,
                 "position jump 1.3K -> 111K with DS4_SPEC_COST_POS_RESET=0 ran cleanly");
    fprintf(stderr, "test_spec_window_depth: pos jump 1.3K -> 111K: reset=1 %.3fx plain (plain_avg=%.1fms, closes=%llu), "
            "reset=0 %.3fx plain (plain_avg=%.1fms, closes=%llu)\n",
            on_speed, on_plain, (unsigned long long)on_closes, off_speed, off_plain, (unsigned long long)off_closes);
    bad += check(on_closes == 0u && on_speed >= 1.20 && fabs(on_plain - 61.1) < 1.0,
                 "position jump resets stale short-context plain_avg and keeps drafting at 111K");
    bad += check(off_closes > 0u && on_speed > off_speed + 0.10,
                 "without position-jump reset, stale short-context plain_avg falsely trips the spec guard");
    return bad;
}

static int ramp_fix_checks(void) {
    int bad = 0;
    const char *orig_env = getenv("DS4_SPEC_COST_RAMP_FIX");
    char saved_env[64] = {0};
    const bool had_env = orig_env != NULL;
    if (had_env) snprintf(saved_env, sizeof(saved_env), "%s", orig_env);

    const char *cf_env = getenv("DS4_SPEC_COST_COLD_FIX");
    const bool cold_fix = !cf_env || !cf_env[0] || strcmp(cf_env, "0") != 0;
    setenv("DS4_SPEC_COST_RAMP_FIX", "1", 1);
    {
        static const phase short_ok[] = {{P0 + 32u, 1, {.plain_ms = 18.5, .draft_ms = 3.4,
                                          .verify_ms = {[2] = 23.9, [3] = 28.0, [4] = 32.3, [5] = 36.5, [6] = 40.7}}}};
        const uint32_t jump_at = cold_fix ? 1u : 2u;
        run_result r_most5 = run(short_ok, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                         .clock = true, .rows = 6u}, 0x4242u);
        fake_clock_on = false;
        bad += check(r_most5.f.fails == 0 && r_most5.f.n_asks >= 2u && r_most5.f.asks[0] == 2u &&
                     r_most5.f.offers[0] == 2u,
                     "ramp fix cold start probes d=2 when most >= 2");
        bad += check(r_most5.f.n_offers > jump_at && r_most5.f.offers[jump_at] >= 4u &&
                     fabs(r_most5.ms[2] - 31.4) < 1e-6 &&
                     fabs(r_most5.ms[r_most5.f.offers[jump_at]] - (23.9 + 4.2 * (r_most5.f.offers[jump_at] - 1u) + 3.4)) < 0.25,
                     "ramp fix jumps straight from d=2 to optimal d>=4 in one cycle via linear slope");
        fprintf(stderr, "test_spec_window_depth: ramp fix=1 cold-start offers=%u -> %u -> %u\n",
                r_most5.f.offers[0], r_most5.f.offers[1], r_most5.f.n_offers > 2u ? r_most5.f.offers[2] : 0u);
        run_free(&r_most5);

        run_result r_most2 = run(short_ok, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                         .clock = true, .rows = 3u}, 0x4242u);
        fake_clock_on = false;
        bad += check(r_most2.f.fails == 0 && r_most2.f.n_asks >= 1u && r_most2.f.asks[0] == 2u,
                     "ramp fix cold start probes d=2 when most == 2");
        run_free(&r_most2);

        run_result r_most1 = run(short_ok, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                         .clock = true, .rows = 2u}, 0x4242u);
        fake_clock_on = false;
        bad += check(r_most1.f.fails == 0 && r_most1.f.n_asks >= 1u && r_most1.f.asks[0] == 1u &&
                     r_most1.f.offers[0] == 1u,
                     "ramp fix cold start probes d=1 when most == 1");
        run_free(&r_most1);

        setenv("DS4_SPEC_COST_RAMP_FIX", "0", 1);
        run_result r_legacy = run(short_ok, 1, (run_opts){.greedy = true, .steps_alone = true, .by_cost = true,
                                                          .clock = true, .rows = 6u}, 0x4242u);
        fake_clock_on = false;
        bad += check(r_legacy.f.fails == 0 && r_legacy.f.n_offers >= jump_at + 2u &&
                     r_legacy.f.offers[0] == 1u && r_legacy.f.offers[jump_at] == 2u &&
                     r_legacy.f.offers[jump_at + 1u] == 3u,
                     "DS4_SPEC_COST_RAMP_FIX=0 preserves legacy d=1,2,3 1-by-1 ramp");
        run_free(&r_legacy);
    }

    {
        static const phase marginal_d1[] = {
            {P0 + 128u, 1, {.plain_ms = 19.0, .draft_ms = 21.0,
                            .verify_ms = {[2] = 22.0, [3] = 25.0, [4] = 28.0, [5] = 31.0, [6] = 34.0}}},
        };
        static const double d1_only[8] = {0, 43.0};
        rig g_on, g_off;
        alone_open(&g_on, marginal_d1, d1_only, 2u);
        g_on.win.plain_ms = 19.0;
        g_on.win.plain_avg = 19.0;
        g_on.win.pass_ms = 21.0;
        g_on.win.cycles = 2u;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g_on.win.p[j] = 0.75;

        alone_open(&g_off, marginal_d1, d1_only, 2u);
        g_off.win.plain_ms = 19.0;
        g_off.win.plain_avg = 19.0;
        g_off.win.pass_ms = 21.0;
        g_off.win.cycles = 2u;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) g_off.win.p[j] = 0.75;

        setenv("DS4_SPEC_COST_RAMP_FIX", "1", 1);
        fake_clock_on = true;
        fake_clock = 1.0;
        {
            int accepted[DS4_SPEC_WINDOW_MAX];
            char err[256] = {0};
            (void)ds4_spec_window_cycle(g_on.s, &g_on.win, &g_on.ops, &g_on.f, tgt(g_on.f.pos), g_on.f.pos,
                                        CTX, 6u, accepted, DS4_SPEC_WINDOW_MAX, err, sizeof(err));
        }
        setenv("DS4_SPEC_COST_RAMP_FIX", "0", 1);
        fake_clock = 1.0;
        {
            int accepted[DS4_SPEC_WINDOW_MAX];
            char err[256] = {0};
            (void)ds4_spec_window_cycle(g_off.s, &g_off.win, &g_off.ops, &g_off.f, tgt(g_off.f.pos), g_off.f.pos,
                                        CTX, 6u, accepted, DS4_SPEC_WINDOW_MAX, err, sizeof(err));
        }
        fake_clock_on = false;
        const uint32_t asked_on = g_on.f.fails == 0 && g_on.f.draft_calls == 1u ? g_on.f.asked : 0u;
        const uint32_t asked_off = g_off.f.fails == 0 && g_off.f.draft_calls == 1u ? g_off.f.asked : 0u;
        fprintf(stderr, "test_spec_window_depth: marginal d=1 pays check (plain=19, base=40, ms[1]=43, p=0.75): "
                "ramp=1 asked=%u (skipped=%llu), ramp=0 asked=%u (skipped=%llu)\n",
                asked_on, (unsigned long long)g_on.win.skipped, asked_off, (unsigned long long)g_off.win.skipped);
        bad += check(asked_on == 5u && g_on.win.skipped == 0u && asked_off == 0u && g_off.win.skipped == 1u,
                     "marginal d=1 with linear slope jumps to paying d=5 instead of tripping plain steps");
        rig_close(&g_on);
        rig_close(&g_off);

        static const double d1234[8] = {0, 43.0, 46.0, 49.0, 200.0};
        rig p_on, p_off;
        alone_open(&p_on, marginal_d1, d1234, 5u);
        p_on.win.plain_ms = 19.0;
        p_on.win.plain_avg = 19.0;
        p_on.win.pass_ms = 21.0;
        p_on.win.cycles = 4u;
        p_on.win.cost_cycles = 3u;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) p_on.win.p[j] = 0.75;

        alone_open(&p_off, marginal_d1, d1234, 5u);
        p_off.win.plain_ms = 19.0;
        p_off.win.plain_avg = 19.0;
        p_off.win.pass_ms = 21.0;
        p_off.win.cycles = 4u;
        p_off.win.cost_cycles = 3u;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) p_off.win.p[j] = 0.75;

        setenv("DS4_SPEC_COST_RAMP_FIX", "1", 1);
        fake_clock_on = true;
        fake_clock = 1.0;
        {
            int accepted[DS4_SPEC_WINDOW_MAX];
            char err[256] = {0};
            (void)ds4_spec_window_cycle(p_on.s, &p_on.win, &p_on.ops, &p_on.f, tgt(p_on.f.pos), p_on.f.pos,
                                        CTX, 6u, accepted, DS4_SPEC_WINDOW_MAX, err, sizeof(err));
        }
        setenv("DS4_SPEC_COST_RAMP_FIX", "0", 1);
        fake_clock = 1.0;
        {
            int accepted[DS4_SPEC_WINDOW_MAX];
            char err[256] = {0};
            (void)ds4_spec_window_cycle(p_off.s, &p_off.win, &p_off.ops, &p_off.f, tgt(p_off.f.pos), p_off.f.pos,
                                        CTX, 6u, accepted, DS4_SPEC_WINDOW_MAX, err, sizeof(err));
        }
        fake_clock_on = false;
        bad += check(p_on.f.fails == 0 && p_on.f.draft_calls == 1u && p_on.f.asked == 3u && p_on.win.skipped == 0u &&
                     p_off.f.fails == 0 && p_off.f.draft_calls == 0u && p_off.win.skipped == 1u,
                     "spec_window_pays evaluates top=most and promotes losing shallower probe d=2 to paying d=3");
        rig_close(&p_on);
        rig_close(&p_off);

        setenv("DS4_SPEC_COST_RAMP_FIX", "1", 1);
        rig s128;
        alone_open(&s128, marginal_d1, d1_only, 2u);
        s128.win.plain_ms = 19.0;
        s128.win.plain_avg = 19.0;
        s128.win.pass_ms = 21.0;
        s128.win.cycles = 2u;
        for (uint32_t j = 0; j < DS4_SPEC_WINDOW_MAX - 1u; j++) s128.win.p[j] = 0.80;
        fake_clock_on = true;
        fake_clock = 1.0;
        while (s128.f.pos < P0 + 128u) {
            int accepted[DS4_SPEC_WINDOW_MAX];
            char err[256] = {0};
            const int n = ds4_spec_window_cycle(s128.s, &s128.win, &s128.ops, &s128.f, tgt(s128.f.pos), s128.f.pos,
                                                CTX, 6u, accepted, DS4_SPEC_WINDOW_MAX, err, sizeof(err));
            if (n < 1) { fail(&s128.f, "short marginal d=1 cycle failed", (uint32_t)n, s128.f.pos); break; }
        }
        fake_clock_on = false;
        const double s128_spent = (fake_clock - 1.0) * 1000.0;
        const double s128_speed = (double)(s128.f.pos - P0) / s128_spent * 19.0;
        fprintf(stderr, "test_spec_window_depth: short 128-tok high-accept after marginal d=1: %.3fx plain, "
                "%llu verifies, %llu plains, %llu skipped, first_offer=%u\n",
                s128_speed, (unsigned long long)s128.f.forwards, (unsigned long long)s128.f.plains,
                (unsigned long long)s128.win.skipped, s128.f.n_offers ? s128.f.offers[0] : 0u);
        bad += check(s128.f.fails == 0 && s128.win.skipped == 0u && s128.f.plains == 1u &&
                     s128.f.n_offers > 0u && s128.f.offers[0] >= 4u && s128_speed >= 1.80,
                     "short 128-tok high-acceptance prompt after marginal d=1 does not fall back to plain steps");
        rig_close(&s128);
    }

    if (had_env) setenv("DS4_SPEC_COST_RAMP_FIX", saved_env, 1);
    else unsetenv("DS4_SPEC_COST_RAMP_FIX");
    return bad;
}

static int full_depth_checks(void) {
    int bad = 0;
    const costs c = {.plain_ms = 20.0, .forward_ms = 20.0, .row_ms = 2.0, .draft_ms = 5.0, .accept = 0.50};
    const phase p[] = {{P0 + 64u, 3, c}};
    run_result r = run(p, 1, (run_opts){.greedy = true, .full_depth = true, .clock = true, .rows = 6u}, 0x41414141u);
    bool all_five = r.f.n_asks > 0u;
    for (uint32_t i = 0; i < r.f.n_asks; i++) all_five = all_five && r.f.asks[i] == 5u;
    bad += check(r.f.fails == 0 && all_five && r.f.plains == 1u,
                 "full_depth offers max drafts without capping at 3 or pausing into plain steps");
    run_free(&r);
    r = run(p, 1, (run_opts){.greedy = true, .full_depth = false, .clock = true, .rows = 6u}, 0x41414141u);
    bool capped_three = r.f.n_asks > 0u;
    for (uint32_t i = 0; i < r.f.n_asks; i++) capped_three = capped_three && r.f.asks[i] == 3u;
    bad += check(r.f.fails == 0 && capped_three, "without full_depth, rate policy caps asks at 3 below 0.80");
    run_free(&r);
    return bad;
}

int main(void) {
    static const ds4_family_ops fam = {.spec.shadow_draft = fake_shadow_draft};
    g_ds4_family = &fam;
    g_ds4_shape.n_vocab = V;
    int bad = spare_default_checks();
    bad += full_depth_checks();
    bad += grouped_greedy_checks();
    bad += masked_greedy_checks();
    setenv("DS4_SPEC_WINDOW_SPARE", "1", 1);
    bad += flip_checks(false) + flip_checks(true) + fed_by_draft_checks() + block_checks(1u);
    bad += ask_checks(1u) + reuse_checks(1u) + reused_cost_checks() + search_checks() + alone_probe_checks();
    bad += measured_checks(two_stages_brief, "the pipeline at the brief's 63 / 79 / 79 ms, kept 0.67", 0.98, false, true);
    bad += measured_checks(two_stages_poor, "the pipeline at its lines' 46.5 + 22.2 ms a draft, kept 0.45", 0.98, false,
                           true);
    bad += measured_checks(two_stages_as_run, "the pipeline at its lines' 46.5 + 22.2 ms a draft, kept 0.73", 0.98, false,
                           true);
    bad += measured_checks(tensor_pair, "a tensor pair's measured costs", 1.052, true, false) + cold_first_checks();
    bad += hy4_slope_checks();
    bad += glm53_dfly2_short_checks();
    bad += ramp_fix_checks();
    bad += pos_jump_checks();
    bad += measured_checks(stages_prose, "two stages at 44.4 ms a step, 71 / 97 / 115 / 147 ms, kept 0.3", 0.995, false,
                           true);
    bad += measured_checks(stages_code, "two stages at 44.4 ms a step, 71 / 97 / 115 / 147 ms, kept 0.7", 0.992, false,
                           true);
    bad += measured_checks(stages_high, "two stages at 44.4 ms a step, 71 / 97 / 115 / 147 ms, kept 0.9", 1.10, true,
                           true);
    bad += measured_checks(stages_even, "two stages at 43.5 ms a step, cycles of 67.8 / 89.9 / 111.4 ms, kept 0.7", 0.992,
                           false, true);
    bad += shift_checks(stages_rise, "two stages, drafts kept 0.45 then 0.9", true, 400u, true);
    bad += shift_checks(alone_rise, "Muse alone, drafts kept 0.45 then 0.85", true, 150u, false);
    bad += shift_checks(stages_fall, "two stages, drafts kept 0.9 then 0.45", false, 12u, true);
    bad += shift_checks(stages_drop, "two stages, drafts kept 0.9 then 0.6", false, 16u, true);
    bad += shift_checks(alone_fall, "Muse alone, drafts kept 0.85 then 0.45", false, 24u, false);
    bad += ring_checks() + held_checks();

    const costs cheap = CHEAP_COSTS;
    const costs dear = {.plain_ms = 0.05, .forward_ms = 0.05, .row_ms = 0.1, .draft_ms = 0.05};
    phase mixed[30];
    for (uint32_t i = 0; i < 30u; i++) mixed[i] = (phase){P0 + 2000u * (i + 1u), 1, i % 2u ? dear : cheap};
    run_result r = run(mixed, 30, (run_opts){.iid = true, .steps_alone = true, .holds = true, .rows = ROWS},
                       0xc0ffee77u);
    bad += check(r.f.fails == 0, "the likeliest token drafted while the costs alternate");
    const double stepped = plain_share(&r, P0, P0 + 60000u);
    bad += check(stepped > 0.2 && stepped < 0.8, "the policy both drafts and steps alone");
    bad += distribution_checks(&r, "costs alternating every 2,000 tokens");
    run_free(&r);

    r = run(mixed, 30, (run_opts){.iid = true, .steps_alone = true, .block_drafts = true, .rows = 16u}, 0x5eed5eedu);
    bad += check(r.f.fails == 0 && r.reused > 0, "sampled, spare drafts: a stored spare serves the next cycle");
    bad += distribution_checks(&r, "sampled, spare drafts, no holds");
    run_free(&r);

    fprintf(stderr, "test_spec_window_depth: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
