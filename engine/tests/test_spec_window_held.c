#include "../ds4_unity.c"

enum { V = 32, EOS = 31, P0 = 10, CTX = 1u << 16, ROWS = 5 };

typedef struct {
    ds4_session *s;
    uint32_t pos;
    int mode;
    bool iid;
    int forwarded[DS4_SPEC_WINDOW_MAX];
    float rows[DS4_SPEC_WINDOW_MAX][V];
    uint8_t *commits;
    int *committed;
    uint64_t plains, forwards, drafts, draft_mismatch, first_mismatch, fails;
    int cycle_first;
    uint32_t cycle_pos;
    bool drafting_in_cycle;
    bool expect_held_first;
    int held_token;
} fake;

static int tgt(uint32_t q) {
    return (int)((q * 7u + 3u) % 30u);
}

static void fail(fake *f, const char *what, uint32_t a, uint32_t b) {
    if (f->fails++ < 8) fprintf(stderr, "test_spec_window_held: %s (%u, %u)\n", what, a, b);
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

static void commit(fake *f, uint32_t q, int token) {
    if (q >= CTX) return;
    f->commits[q]++;
    f->committed[q] = token;
}

static bool f_plain(void *ctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    (void)err; (void)errlen;
    fake *f = ctx;
    if (pos != f->pos) fail(f, "a plain step away from the live position", pos, f->pos);
    if (f->expect_held_first && token != f->held_token) fail(f, "a plain step not of the held token", token, f->held_token);
    f->plains++;
    commit(f, pos, token);
    target_row(f, pos, f->s->logits);
    int best = 0;
    for (int v = 1; v < V; v++) if (f->s->logits[v] > f->s->logits[best]) best = v;
    *next = best;
    f->pos = pos + 1u;
    return true;
}

static bool f_begin(void *ctx, uint32_t pos, uint32_t rows) {
    fake *f = ctx;
    (void)rows;
    if (pos != f->pos) fail(f, "a verify away from the live position", pos, f->pos);
    return true;
}

static bool f_forward(void *ctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n, int32_t *argmax) {
    fake *f = ctx;
    if (row0 == 0u) {
        f->forwards++;
        if (f->expect_held_first && tokens[0] != f->held_token)
            fail(f, "the verify's first row is not the held token", (uint32_t)tokens[0], (uint32_t)f->held_token);
    }
    for (uint32_t i = 0; i < n; i++) {
        f->forwarded[row0 + i] = tokens[i];
        target_row(f, pos + row0 + i, f->rows[row0 + i]);
        int best = 0;
        for (int v = 1; v < V; v++) if (f->rows[row0 + i][v] > f->rows[row0 + i][best]) best = v;
        argmax[i] = best;
    }
    return true;
}

static bool f_keep(void *ctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    fake *f = ctx;
    (void)ran; (void)next;
    for (uint32_t i = 0; i < kept; i++) commit(f, pos + i, f->forwarded[i]);
    memcpy(f->s->logits, f->rows[kept - 1u], sizeof(f->rows[0]));
    f->pos = pos + kept;
    return true;
}

static uint32_t f_draft(void *ctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts, uint32_t max) {
    fake *f = ctx;
    const uint32_t P = pos + n;
    const int parent = next_tokens[n - 1u];
    f->drafts++;
    if (P != f->pos) fail(f, "a draft for a position other than the next one", P, f->pos);
    if (f->drafting_in_cycle && (parent != f->cycle_first || P != f->cycle_pos)) f->first_mismatch++;
    const uint32_t made = max < 4u ? max : 4u;
    for (uint32_t i = 0; i < made; i++) {
        const int right = f->iid ? 0 : tgt(P + 1u + i);
        drafts[i] = f->mode == 0 ? (right + 1) % 30 : f->mode == 1 ? right : (i == 0 ? right : (right + 1) % 30);
    }
    return made;
}

static bool f_logits(void *ctx, uint32_t row, float *out) {
    fake *f = ctx;
    memcpy(out, f->rows[row], sizeof(f->rows[0]));
    return true;
}

typedef struct {
    uint64_t plains, forwards, drafts, wasted, fails, tokens;
    uint64_t freq[3];
    uint64_t pairs[3][3];
} run_result;

static run_result run(int mode, bool iid, bool holds, bool sampled, uint32_t tokens_wanted, uint64_t seed) {
    static ds4_engine e;
    memset(&e, 0, sizeof(e));
    e.vocab.eos_id = EOS;
    e.vocab.endoftext_id = -1;
    ds4_session *s = calloc(1, sizeof(*s));
    s->engine = &e;
    s->logits = calloc(V, sizeof(float));
    s->sample_probs = calloc(V, sizeof(float));
    s->checkpoint_valid = true;
    for (int i = 0; i < P0; i++) token_vec_push(&s->checkpoint, 0);
    fake f = {.s = s, .pos = P0, .mode = mode, .iid = iid};
    f.commits = calloc(CTX, 1);
    f.committed = calloc(CTX, sizeof(int));
    uint64_t rng = seed;
    const ds4_spec_sampling sp = {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f, .rng = &rng};
    s->spec_sampling = sampled ? &sp : NULL;
    ds4_spec_window win;
    memset(&win, 0, sizeof(win));
    const ds4_spec_window_ops ops = {
        .chunk = 8u, .holds = holds, .plain = f_plain, .begin = f_begin, .forward = f_forward, .keep = f_keep,
        .draft = f_draft, .logits = f_logits,
    };
    target_row(&f, P0 - 1u, s->logits);
    int token = sampled ? ds4_session_sample(s, 1.0f, 0, 1.0f, 0.0f, &rng) : ds4_session_argmax(s);
    run_result r = {0};
    while (f.pos < P0 + tokens_wanted) {
        f.cycle_first = token;
        f.cycle_pos = f.pos;
        f.drafting_in_cycle = true;
        int accepted[DS4_SPEC_WINDOW_MAX];
        char err[256] = {0};
        const uint32_t pos0 = f.pos;
        const int n = ds4_spec_window_cycle(s, &win, &ops, &f, token, f.pos, CTX, ROWS, accepted, DS4_SPEC_WINDOW_MAX,
                                            err, sizeof(err));
        f.drafting_in_cycle = false;
        f.expect_held_first = false;
        if (n < 1) {
            fail(&f, "a cycle failed", (uint32_t)n, f.pos);
            break;
        }
        if (accepted[0] != token) fail(&f, "the cycle did not take its first token first", (uint32_t)accepted[0], (uint32_t)token);
        if (f.pos != pos0 + (uint32_t)n) fail(&f, "the cycle's tokens and the live position part", f.pos, pos0 + (uint32_t)n);
        if (s->spec_next_held) {
            f.expect_held_first = true;
            f.held_token = s->spec_next_token;
            if (!holds || !sampled) fail(&f, "a token held without the hold", (uint32_t)holds, (uint32_t)sampled);
        }
        token = sampled ? ds4_session_sample(s, 1.0f, 0, 1.0f, 0.0f, &rng) : ds4_session_argmax(s);
        if (f.expect_held_first && token != f.held_token)
            fail(&f, "the caller's draw did not take the held token", (uint32_t)token, (uint32_t)f.held_token);
        if (s->spec_next_held) fail(&f, "the held token outlived the caller's draw", 0, 0);
    }
    for (uint32_t q = P0; q < f.pos; q++) {
        if (f.commits[q] != 1u) fail(&f, "a position evaluated other than once", q, f.commits[q]);
        if (!iid && f.committed[q] != tgt(q)) fail(&f, "a position took a token the target never gives", q, (uint32_t)f.committed[q]);
        if (iid && f.committed[q] >= 0 && f.committed[q] < 3) {
            r.freq[f.committed[q]]++;
            if (q > P0 && f.committed[q - 1u] >= 0 && f.committed[q - 1u] < 3) r.pairs[f.committed[q - 1u]][f.committed[q]]++;
        } else if (iid) {
            fail(&f, "a token outside the target's support", q, (uint32_t)f.committed[q]);
        }
    }
    r.plains = f.plains;
    r.forwards = f.forwards;
    r.drafts = f.drafts;
    r.wasted = f.first_mismatch;
    r.fails = f.fails;
    r.tokens = f.pos - P0;
    free(f.commits);
    free(f.committed);
    free(s->logits);
    free(s->sample_probs);
    free(s->checkpoint.v);
    free(s);
    return r;
}

static int check(bool ok, const char *what) {
    if (!ok) fprintf(stderr, "test_spec_window_held: FAIL %s\n", what);
    return ok ? 0 : 1;
}

int main(void) {
    static const ds4_family_ops fam;
    g_ds4_family = &fam;
    g_ds4_shape.n_vocab = V;
    setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);
    int bad = 0;
    const run_result rej = run(0, false, true, true, 400, 0x1234u);
    bad += check(rej.fails == 0, "every draft rejected, held: positions, held tokens and first rows");
    bad += check(rej.plains == 1, "every draft rejected, held: only the request's first token stepped alone");
    bad += check(rej.wasted == 0, "every draft rejected, held: drafts made from another token or position");
    fprintf(stderr, "test_spec_window_held: every draft rejected, held: %llu tokens in %llu verifies, %llu plain step%s, "
            "%llu drafts\n", (unsigned long long)rej.tokens, (unsigned long long)rej.forwards,
            (unsigned long long)rej.plains, rej.plains == 1 ? "" : "s", (unsigned long long)rej.drafts);
    const run_result old = run(0, false, false, true, 400, 0x1234u);
    bad += check(old.fails == 0, "every draft rejected, stepped (the opt-out): positions");
    bad += check(old.plains > old.forwards / 2u, "every draft rejected, stepped (the opt-out): the replacement stepped");
    fprintf(stderr, "test_spec_window_held: every draft rejected, stepped: %llu tokens in %llu verifies and %llu plain "
            "steps\n", (unsigned long long)old.tokens, (unsigned long long)old.forwards, (unsigned long long)old.plains);
    const run_result acc = run(1, false, true, true, 400, 0x9876u);
    bad += check(acc.fails == 0 && acc.plains == 1 && acc.wasted == 0, "every draft kept, held: drafts from the drawn bonus");
    const run_result mix = run(2, false, true, true, 400, 0x5555u);
    bad += check(mix.fails == 0 && mix.plains == 1 && mix.wasted == 0, "one draft kept a cycle, held");
    const run_result greedy = run(2, false, true, false, 400, 0x7777u);
    bad += check(greedy.fails == 0, "greedy cycles beside the hold: positions and tokens");
    static const struct { const char *name; int mode; bool holds; } dist[] = {
        {"drafts the likeliest token (0.6), held", 1, true}, {"drafts the second token (0.3), held", 0, true},
        {"drafts the likeliest token (0.6), stepped", 1, false}};
    for (unsigned k = 0; k < sizeof(dist) / sizeof(*dist); k++) {
        const uint32_t N = 60000;
        const run_result d = run(dist[k].mode, true, dist[k].holds, true, N, 0xc0ffee11u + k);
        bad += check(d.fails == 0, dist[k].name);
        static const double p[3] = {0.6, 0.3, 0.1};
        double chi = 0.0, chi_pairs = 0.0;
        uint64_t total = 0, pair_total = 0;
        for (int a = 0; a < 3; a++) {
            total += d.freq[a];
            for (int b = 0; b < 3; b++) pair_total += d.pairs[a][b];
        }
        for (int a = 0; a < 3; a++) {
            const double want = p[a] * (double)total;
            chi += ((double)d.freq[a] - want) * ((double)d.freq[a] - want) / want;
            for (int b = 0; b < 3; b++) {
                const double wp = p[a] * p[b] * (double)pair_total;
                chi_pairs += ((double)d.pairs[a][b] - wp) * ((double)d.pairs[a][b] - wp) / wp;
            }
        }
        fprintf(stderr, "test_spec_window_held: %s: %llu tokens, %.4f / %.4f / %.4f against 0.6 / 0.3 / 0.1, "
                "chi-square %.2f (2 df), pairs %.2f (8 df), %llu verifies, %llu plain steps\n", dist[k].name,
                (unsigned long long)total, (double)d.freq[0] / (double)total, (double)d.freq[1] / (double)total,
                (double)d.freq[2] / (double)total, chi, chi_pairs, (unsigned long long)d.forwards,
                (unsigned long long)d.plains);
        bad += check(chi < 18.42 && chi_pairs < 26.12, "the drawn tokens follow the target (p = 0.0001 bounds)");
    }
    fprintf(stderr, "test_spec_window_held: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
