#include "ds4_internal.h"

#include <sys/mman.h>

enum { E = 256, V = 512, CAP = 512, CYCLES = 96, ROWS = 2 };

typedef struct {
    uint32_t marks[CAP];
    uint64_t encodes;
} toy_side;

typedef struct {
    uint32_t pos;
    uint64_t rounds;
    toy_side *side;
    ds4_gpu_tensor *cache, *dcache, *x, *h, *logits, *argmax, *scratch, *dx;
} toy;

typedef struct {
    int tokens[2 * CYCLES + 2];
    uint32_t n_tokens;
    uint32_t cache_words[CAP * E];
    uint32_t dcache_words[CAP * E];
    uint32_t pos;
    uint64_t rounds;
    toy_side side;
    uint32_t taken, dropped, refused;
} toy_run;

typedef struct {
    ds4_gpu_tensor *t;
    uint64_t offset, bytes;
    uint8_t *saved;
} poisoned;

static uint8_t *g_map;
static uint64_t g_map_bytes, g_w_off, g_wd_off;

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", what);
        exit(1);
    }
}

static void fill_q8(uint8_t *dst, uint32_t rows, uint32_t salt) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < E / 32u; b++) {
            uint8_t *block = dst + ((uint64_t)r * (E / 32u) + b) * 34u;
            const _Float16 d = (_Float16)0.0078125f;
            memcpy(block, &d, sizeof(d));
            for (uint32_t i = 0; i < 32u; i++) {
                const uint32_t v = (r * 2654435761u) ^ (b * 40503u + i * 9973u) ^
                                   ((salt && (r % 5u) == 0u) ? salt * (i + 1u) : 0u);
                block[2u + i] = (uint8_t)(int8_t)((int)(v % 41u) - 20);
            }
        }
    }
}

static void embed(int token, float *out) {
    for (uint32_t i = 0; i < E; i++) out[i] = sinf((float)token * 0.37f + (float)i * 0.11f) * 0.5f;
}

static ds4_gpu_tensor *rows_of(ds4_gpu_tensor *t, uint32_t row, uint32_t n, uint32_t width) {
    return ds4_gpu_tensor_view(t, (uint64_t)row * width * sizeof(float), (uint64_t)n * width * sizeof(float));
}

static bool toy_argmax_rows(toy *s, uint32_t T) {
    bool ok = true;
    for (uint32_t t = 0; ok && t < T; t++) {
        ds4_gpu_tensor *src = rows_of(s->logits, t, 1u, V);
        ds4_gpu_tensor *dst = ds4_gpu_tensor_view(s->argmax, (uint64_t)t * sizeof(int32_t), sizeof(int32_t));
        ok = src && dst && ds4_gpu_core_argmax_tensor(dst, s->scratch, src, V) != 0;
        ds4_gpu_tensor_free(dst);
        ds4_gpu_tensor_free(src);
    }
    return ok;
}

static bool toy_verify_encode(toy *s, uint32_t T) {
    bool ok = true;
    for (uint32_t t = 0; ok && t < T; t++) {
        ds4_gpu_tensor *x = rows_of(s->x, t, 1u, E), *h = rows_of(s->h, t, 1u, E);
        ds4_gpu_tensor *prev = rows_of(s->cache, s->pos + t - 1u, 1u, E);
        ok = x && h && prev && ds4_gpu_add_tensor(h, x, prev, E) != 0 &&
             ds4_gpu_tensor_copy(s->cache, (uint64_t)(s->pos + t) * E * sizeof(float), h, 0,
                                 E * sizeof(float)) != 0;
        ds4_gpu_tensor_free(prev);
        ds4_gpu_tensor_free(h);
        ds4_gpu_tensor_free(x);
    }
    ok = ok && ds4_gpu_matmul_q8_0_tensor(s->logits, g_map, g_map_bytes, g_w_off, E, V, s->h, T) != 0 &&
         toy_argmax_rows(s, T);
    for (uint32_t t = 0; t < T; t++) s->side->marks[s->pos + t] = s->pos + t + 1u;
    s->side->encodes++;
    s->rounds++;
    return ok;
}

static bool toy_stage(toy *s, const int *toks, uint32_t T) {
    float row[E];
    for (uint32_t t = 0; t < T; t++) {
        embed(toks[t], row);
        if (!ds4_gpu_tensor_write(s->x, (uint64_t)t * E * sizeof(float), row, sizeof(row))) return false;
    }
    return true;
}

static bool toy_draft_encode(toy *s, int parent, uint32_t idx) {
    float row[E];
    embed(parent, row);
    if (!ds4_gpu_tensor_write(s->dx, 0, row, sizeof(row)) || !ds4_gpu_begin_commands()) return false;
    ds4_gpu_tensor *prev = rows_of(s->cache, idx, 1u, E), *h = rows_of(s->h, 0u, 1u, E);
    const bool ok = prev && h && ds4_gpu_add_tensor(h, s->dx, prev, E) != 0 &&
        ds4_gpu_tensor_copy(s->dcache, (uint64_t)idx * E * sizeof(float), h, 0, E * sizeof(float)) != 0 &&
        ds4_gpu_matmul_q8_0_tensor(s->logits, g_map, g_map_bytes, g_wd_off, E, V, s->h, 1u) != 0 &&
        toy_argmax_rows(s, 1u);
    ds4_gpu_tensor_free(h);
    ds4_gpu_tensor_free(prev);
    return ok;
}

static void toy_alloc(toy *s) {
    memset(s, 0, sizeof(*s));
    s->cache = ds4_gpu_tensor_alloc((uint64_t)CAP * E * sizeof(float));
    s->dcache = ds4_gpu_tensor_alloc((uint64_t)CAP * E * sizeof(float));
    s->x = ds4_gpu_tensor_alloc((uint64_t)ROWS * E * sizeof(float));
    s->h = ds4_gpu_tensor_alloc((uint64_t)ROWS * E * sizeof(float));
    s->logits = ds4_gpu_tensor_alloc((uint64_t)ROWS * V * sizeof(float));
    s->argmax = ds4_gpu_tensor_alloc(ROWS * sizeof(int32_t));
    s->scratch = ds4_gpu_tensor_alloc(64u);
    s->dx = ds4_gpu_tensor_alloc(E * sizeof(float));
    require_ok(s->cache && s->dcache && s->x && s->h && s->logits && s->argmax && s->scratch && s->dx, "toy buffers");
    require_ok(ds4_gpu_tensor_fill_f32(s->cache, 0.0f, (uint64_t)CAP * E) &&
               ds4_gpu_tensor_fill_f32(s->dcache, 0.0f, (uint64_t)CAP * E), "toy caches");
    float row[E];
    embed(1, row);
    require_ok(ds4_gpu_tensor_write(s->cache, 0, row, sizeof(row)), "toy first row");
    s->pos = 1u;
    s->side = calloc(1, sizeof(*s->side));
    require_ok(s->side != NULL, "toy side");
}

static void toy_free(toy *s) {
    ds4_gpu_tensor *all[] = {s->cache, s->dcache, s->x, s->h, s->logits, s->argmax, s->scratch, s->dx};
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(s->side);
}

static void poison(poisoned *p, ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    p->t = t;
    p->offset = offset;
    p->bytes = bytes;
    p->saved = malloc(bytes);
    uint8_t *fill = malloc(bytes);
    require_ok(p->saved && fill && ds4_gpu_tensor_read(t, offset, p->saved, bytes), "poison save");
    for (uint64_t i = 0; i < bytes; i++) fill[i] = (uint8_t)(0xa5u ^ (uint8_t)i);
    require_ok(ds4_gpu_tensor_write(t, offset, fill, bytes), "poison write");
    free(fill);
}

static void poison_check_restore(poisoned *p) {
    uint8_t *now = malloc(p->bytes);
    require_ok(now && ds4_gpu_tensor_read(p->t, p->offset, now, p->bytes), "poison read");
    for (uint64_t i = 0; i < p->bytes; i++) {
        if (now[i] != (uint8_t)(0xa5u ^ (uint8_t)i)) {
            fprintf(stderr, "FAIL a dropped held round wrote byte %llu of a poisoned output\n", (unsigned long long)i);
            exit(1);
        }
    }
    require_ok(ds4_gpu_tensor_write(p->t, p->offset, p->saved, p->bytes), "poison restore");
    free(now);
    free(p->saved);
}

static void drop_checked(ds4_spec_held *held, toy *s, const int *toks, uint32_t T, uint32_t c) {
    poisoned p[4];
    poison(&p[0], s->cache, (uint64_t)s->pos * E * sizeof(float), (uint64_t)ROWS * E * sizeof(float));
    poison(&p[1], s->h, 0, (uint64_t)ROWS * E * sizeof(float));
    poison(&p[2], s->logits, 0, (uint64_t)ROWS * V * sizeof(float));
    poison(&p[3], s->argmax, 0, ROWS * sizeof(int32_t));
    const toy before = *s;
    const toy_side side_before = *s->side;
    int first = toks[0];
    if (c % 2u) require_ok(ds4_gpu_synchronize(), "an unrelated commit");
    else first = (toks[0] + 1) % V;
    require_ok(!ds4_spec_held_take(held, s, s, s->pos, T, first), "a held round refused after a mismatch");
    require_ok(held->cb == NULL, "a mismatched held round dropped");
    require_ok(ds4_gpu_synchronize(), "the queue drained after a drop");
    require_ok(memcmp(&before, s, sizeof(*s)) == 0 && memcmp(&side_before, s->side, sizeof(side_before)) == 0,
               "a dropped held round left the host state as it was");
    for (uint32_t i = 0; i < 4u; i++) poison_check_restore(&p[i]);
}

static void check_guards(void) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(64u);
    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    require_ok(t != NULL && ds4_gpu_held_begin(), "a held round begun");
    require_ok(ds4_gpu_tensor_write(t, 0, v, sizeof(v)) == 0, "a host write refused while a round is held");
    require_ok(ds4_gpu_tensor_read(t, 0, v, sizeof(v)) == 0, "a host read refused while a round is held");
    require_ok(ds4_gpu_tensor_contents(t) == NULL, "a host pointer refused while a round is held");
    require_ok(!ds4_gpu_end_commands() && !ds4_gpu_flush_commands() && !ds4_gpu_wait_committed() &&
               !ds4_gpu_synchronize(), "commits and waits refused while a round is held");
    require_ok(!ds4_gpu_held_begin(), "a second held round refused");
    require_ok(ds4_gpu_commit_point(), "a commit point passes while a round is held");
    const uint64_t commits = ds4_gpu_engine_commits();
    require_ok(ds4_gpu_held_end(1) == NULL, "a round that touched the host is not kept");
    require_ok(ds4_gpu_engine_commits() == commits, "a refused round committed nothing");
    require_ok(ds4_gpu_tensor_write(t, 0, v, sizeof(v)) && ds4_gpu_synchronize(), "host access after the round");
    ds4_gpu_tensor_free(t);
}

static void check_commit_point(void) {
    ds4_gpu_tensor *a = ds4_gpu_tensor_alloc(64u), *b = ds4_gpu_tensor_alloc(64u);
    require_ok(a && b && ds4_gpu_synchronize(), "commit point buffers");
    const uint64_t commits = ds4_gpu_engine_commits();
    require_ok(ds4_gpu_held_begin() && ds4_gpu_add_tensor(b, a, a, 16u) && ds4_gpu_commit_point(),
               "a commit point after work inside a held encode");
    ds4_gpu_held *cb = ds4_gpu_held_end(1);
    require_ok(cb != NULL && ds4_gpu_engine_commits() == commits, "a commit point neither commits nor refuses the round");
    ds4_gpu_held_drop(cb);
    ds4_gpu_tensor_free(a);
    ds4_gpu_tensor_free(b);
}

static void run(bool hold, toy_run *out) {
    toy s;
    toy_alloc(&s);
    ds4_spec_held held = {0};
    memset(out, 0, sizeof(*out));
    int first = 1, draft = 7;
    out->tokens[out->n_tokens++] = first;
    for (uint32_t c = 0; c < CYCLES; c++) {
        const uint32_t T = c % 9u == 8u ? 1u : 2u;
        if (c % 4u == 1u) draft = (draft + 1) % V;
        const int toks[2] = { first, draft };
        bool taken = false;
        if (hold && held.cb && T == 2u && c % 7u == 3u) {
            drop_checked(&held, &s, toks, T, c);
            out->dropped++;
        }
        if (hold && held.cb) {
            taken = ds4_spec_held_take(&held, &s, &s, s.pos, T, toks[0]);
            if (!taken) out->dropped++;
        }
        require_ok(toy_stage(&s, toks, T), "stage");
        if (taken) {
            out->taken++;
            require_ok(ds4_spec_held_commit(&held) && ds4_gpu_synchronize(), "held verify");
        } else {
            require_ok(ds4_gpu_begin_commands() && toy_verify_encode(&s, T) && ds4_gpu_end_commands(), "verify");
        }
        int32_t am[ROWS];
        require_ok(ds4_gpu_tensor_read(s.argmax, 0, am, T * sizeof(int32_t)), "verify read");
        const bool accept = T == 2u && am[0] == draft;
        const uint32_t kept = accept ? 2u : 1u;
        if (accept) out->tokens[out->n_tokens++] = draft;
        const int parent = am[kept - 1u];
        s.pos += kept;
        out->tokens[out->n_tokens++] = parent;
        require_ok(toy_draft_encode(&s, parent, s.pos - 1u), "draft encode");
        if (hold) {
            require_ok(ds4_gpu_flush_commands(), "draft commit");
            toy *copy = ds4_spec_held_begin(&held, &s, &s, sizeof(s));
            require_ok(copy != NULL && ds4_spec_held_also(&held, s.side, sizeof(*s.side)), "held begin");
            const bool refuse = c % 11u == 10u;
            bool ok = toy_verify_encode(copy, 2u);
            if (refuse) ok = ds4_gpu_tensor_write(s.x, 0, &ok, 0u) && ok;
            require_ok(ds4_spec_held_end(&held, ok, s.pos, 2u, parent) == !refuse, "held round kept unless refused");
            if (refuse) out->refused++;
            require_ok(ds4_gpu_synchronize(), "draft wait");
        } else {
            require_ok(ds4_gpu_end_commands(), "draft wait");
        }
        int32_t d = -1;
        require_ok(ds4_gpu_tensor_read(s.argmax, 0, &d, sizeof(d)) && d >= 0 && d < V, "draft read");
        draft = d;
        first = parent;
    }
    require_ok(held.taken == out->taken && held.refused == out->refused &&
               held.dropped_match + held.dropped_commits + held.dropped_state == out->dropped &&
               (!hold || held.dropped_commits > 0u), "the record counts what it took, refused and dropped");
    ds4_spec_held_free(&held);
    require_ok(ds4_gpu_synchronize() &&
               ds4_gpu_tensor_read(s.cache, 0, out->cache_words, sizeof(out->cache_words)) &&
               ds4_gpu_tensor_read(s.dcache, 0, out->dcache_words, sizeof(out->dcache_words)), "final read");
    out->pos = s.pos;
    out->rounds = s.rounds;
    out->side = *s.side;
    toy_free(&s);
}

static void check_bf16_draft_head(void) {
    const uint32_t V_ODD = 71u, K = 256u;
    uint16_t *bf = calloc((size_t)V_ODD * K, sizeof(uint16_t));
    float *x = calloc(K, sizeof(float));
    require_ok(bf && x, "bf16 draft head alloc");
    uint64_t rng = 0x13579bdfull;
    for (uint32_t k = 0; k < K; k++) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        x[k] = ((float)((int32_t)(rng >> 40) % 2001 - 1000)) / 1000.0f;
    }
    int best_ref = 0;
    double best_dot = -1e30;
    for (uint32_t r = 0; r < V_ODD; r++) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            float v = ((float)((int32_t)(rng >> 40) % 2001 - 1000)) / 1000.0f;
            if (r == 70u) v += 0.5f * x[k];
            uint32_t bits;
            memcpy(&bits, &v, 4);
            const uint16_t b = (uint16_t)(bits >> 16);
            bf[(size_t)r * K + k] = b;
            uint32_t rb = (uint32_t)b << 16;
            float fv;
            memcpy(&fv, &rb, 4);
            acc += (double)fv * (double)x[k];
        }
        if (acc > best_dot) { best_dot = acc; best_ref = (int)r; }
    }
    ds4_model m = { .map = (const uint8_t *)bf, .size = (uint64_t)V_ODD * K * sizeof(uint16_t) };
    ds4_tensor w = { .type = DS4_TENSOR_BF16, .ndim = 2, .dim = { K, V_ODD, 1, 1 }, .abs_offset = 0 };
    ds4_gpu_tensor *q4 = ds4_draft_head_q4(&m, &w, "test BF16 odd");
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)K * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)V_ODD * sizeof(float));
    ds4_gpu_tensor *partials = ds4_gpu_tensor_alloc(64u);
    ds4_gpu_tensor *out_tok = ds4_gpu_tensor_alloc(sizeof(int32_t));
    int32_t got_tok = -1;
    require_ok(q4 && gx && scores && partials && out_tok &&
               ds4_gpu_tensor_write(gx, 0, x, (uint64_t)K * sizeof(float)) &&
               ds4_gpu_core_matvec_q4_0_weights_tensor(scores, q4, K, V_ODD, gx) != 0 &&
               ds4_gpu_core_argmax_tensor(out_tok, partials, scores, V_ODD) != 0 &&
               ds4_gpu_tensor_read(out_tok, 0, &got_tok, sizeof(got_tok)) &&
               got_tok == best_ref && best_ref == 70,
               "BF16->Q4_0 full draft head odd rows");
    ds4_gpu_tensor_free(out_tok);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(gx);
    ds4_gpu_tensor_free(q4);
    free(bf);

    const uint32_t V_SUB = 65538u, KS = 64u;
    uint16_t *bfs = calloc((size_t)V_SUB * KS, sizeof(uint16_t));
    require_ok(bfs != NULL, "bf16 subset alloc");
    for (uint32_t k = 0; k < KS; k++) {
        float v = x[k];
        uint32_t bits;
        memcpy(&bits, &v, 4);
        bfs[(size_t)65536u * KS + k] = (uint16_t)(bits >> 16);
    }
    ds4_model ms = { .map = (const uint8_t *)bfs, .size = (uint64_t)V_SUB * KS * sizeof(uint16_t) };
    ds4_tensor ws = { .type = DS4_TENSOR_BF16, .ndim = 2, .dim = { KS, V_SUB, 1, 1 }, .abs_offset = 0 };
    ds4_vocab vocab;
    memset(&vocab, 0, sizeof(vocab));
    vocab.bos_id = vocab.system_id = vocab.user_id = vocab.assistant_id = vocab.observation_id = -1;
    vocab.sop_id = vocab.think_start_id = vocab.think_end_id = vocab.tool_call_start_id = -1;
    vocab.tool_call_end_id = vocab.tool_response_start_id = vocab.tool_response_end_id = -1;
    vocab.arg_key_start_id = vocab.arg_key_end_id = vocab.arg_value_start_id = vocab.arg_value_end_id = -1;
    vocab.dsml_id = vocab.im_start_id = vocab.im_end_id = vocab.endoftext_id = -1;
    vocab.start_id = vocab.message_id = vocab.eom_id = vocab.eot_id = -1;
    vocab.eos_id = 65536;
    ds4_draft_head dh;
    memset(&dh, 0, sizeof(dh));
    require_ok(ds4_draft_head_load(&dh, &ms, &ws, &vocab, NULL, "test BF16 subset", NULL) && dh.n_rows == 65537u,
               "BF16->Q4_0 subset draft head odd row count");
    gx = ds4_gpu_tensor_alloc((uint64_t)KS * sizeof(float));
    scores = ds4_gpu_tensor_alloc((uint64_t)dh.n_rows * sizeof(float));
    partials = ds4_gpu_tensor_alloc(((dh.n_rows + 4095u) / 4096u) * 8u);
    out_tok = ds4_gpu_tensor_alloc(sizeof(int32_t));
    got_tok = -1;
    require_ok(gx && scores && partials && out_tok &&
               ds4_gpu_tensor_write(gx, 0, x, (uint64_t)KS * sizeof(float)) &&
               ds4_draft_head_argmax(&dh, out_tok, scores, partials, KS, gx) &&
               ds4_gpu_tensor_read(out_tok, 0, &got_tok, sizeof(got_tok)) &&
               got_tok == 65536,
               "BF16->Q4_0 subset draft head odd last row argmax");
    ds4_draft_head_free(&dh);
    ds4_gpu_tensor_free(out_tok);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(gx);
    free(bfs);
    free(x);
    printf("bf16 draft head: full odd rows (%u -> %d) and base subset odd rows (%u -> %d) match reference\n",
           V_ODD, best_ref, 65537u, got_tok);
}

int main(void) {
    g_w_off = 0;
    g_wd_off = (uint64_t)V * (E / 32u) * 34u;
    g_map_bytes = (2u * g_wd_off + 16383u) & ~(uint64_t)16383u;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(g_map != MAP_FAILED, "weight map");
    fill_q8(g_map + g_w_off, V, 0u);
    fill_q8(g_map + g_wd_off, V, 7u);
    require_ok(ds4_gpu_init() && ds4_gpu_set_model_map(g_map, g_map_bytes), "GPU initialization");
    check_guards();
    check_commit_point();
    static toy_run serial, overlapped;
    run(false, &serial);
    run(true, &overlapped);
    require_ok(serial.n_tokens == overlapped.n_tokens &&
               memcmp(serial.tokens, overlapped.tokens, serial.n_tokens * sizeof(int)) == 0, "tokens equal");
    require_ok(serial.pos == overlapped.pos && serial.rounds == overlapped.rounds, "positions and rounds equal");
    require_ok(memcmp(serial.cache_words, overlapped.cache_words, sizeof(serial.cache_words)) == 0,
               "every cache word equal");
    require_ok(memcmp(serial.dcache_words, overlapped.dcache_words, sizeof(serial.dcache_words)) == 0,
               "every drafter cache word equal");
    require_ok(memcmp(&serial.side, &overlapped.side, sizeof(serial.side)) == 0,
               "every word of the in-place host region equal");
    require_ok(overlapped.taken > 0u && overlapped.dropped > 0u && overlapped.refused > 0u,
               "held rounds taken, dropped and refused");
    printf("held rounds: %u tokens over %u cycles; %u taken, %u dropped, %u refused; tokens, positions and every cache word equal to the serial loop\n",
           serial.n_tokens, CYCLES, overlapped.taken, overlapped.dropped, overlapped.refused);
    check_bf16_draft_head();
    ds4_gpu_cleanup();
    return 0;
}
