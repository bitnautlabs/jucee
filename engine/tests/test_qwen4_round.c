#include "../ds4_unity.c"
#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>

enum { WANT_TOKENS = 192, MAX_CYCLES = 256, REWIND_RUN_TOKENS = 96, REWIND_TOKENS = 12 };

static const float sample_temperature = 0.8f, sample_top_p = 0.95f;
static const int sample_top_k = 20;
static const uint64_t sample_seed = 0x5eed2026u;
static const char *const fake_image = "4:16:4:4";
static const int32_t fake_image_delta = -12;

static const char *const prompt_text =
    "Write a C function that reverses a singly linked list in place, then a main function that builds a list "
    "of ten nodes holding 1 to 10, reverses it, prints every value on its own line and frees the nodes.";

typedef struct {
    int have, parent, draft, have2, draft2;
} offer;

typedef struct {
    bool valid, gpu, rewound;
    uint32_t pos, n_cont;
    ds4_rewind_outcome outcome;
    int argmax;
    uint64_t hash;
    int cont[REWIND_TOKENS + 4];
} rewind_record;

typedef struct {
    int tokens[WANT_TOKENS + 4];
    uint32_t n_tokens;
    int counts[MAX_CYCLES];
    offer offers[MAX_CYCLES];
    uint32_t cycles, settled;
    uint64_t verify_cycles, rounds, deep_cycles, accepted, accepted2;
    int32_t mrope_delta;
    uint32_t prompt_len;
    rewind_record back;
    char *hashes;
    size_t hash_bytes;
} run_record;

static void require(bool ok, const char *what, const char *config, uint64_t a, uint64_t b) {
    if (ok) return;
    fprintf(stderr, "test_qwen4_round: %s: %s differ: %" PRIu64 " against %" PRIu64 "\n", config, what, a, b);
    exit(1);
}

static void same_ints(const int *a, uint32_t na, const int *b, uint32_t nb, const char *what, const char *config) {
    require(na == nb, what, config, na, nb);
    for (uint32_t i = 0; i < na; i++) {
        if (a[i] == b[i]) continue;
        fprintf(stderr, "test_qwen4_round: %s: %s differ at %u: %d against %d\n", config, what, i, a[i], b[i]);
        exit(1);
    }
}

static long file_bytes(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long)st.st_size : 0;
}

static char *file_tail(const char *path, long from, size_t *len) {
    FILE *f = fopen(path, "rb");
    *len = 0;
    if (!f) return NULL;
    assert(!fseek(f, 0, SEEK_END));
    const long end = ftell(f);
    char *buf = malloc(end > from ? (size_t)(end - from) : 1u);
    assert(buf && !fseek(f, from, SEEK_SET));
    *len = end > from ? fread(buf, 1, (size_t)(end - from), f) : 0;
    fclose(f);
    return buf;
}

static void round_switch(int round) {
    if (round) unsetenv("DS4_QWEN4_ROUND");
    else setenv("DS4_QWEN4_ROUND", "0", 1);
    g_qwen4_round = -1;
    (void)qwen4_round_on();
}

static void record_session(const ds4_session *s, run_record *r) {
    r->verify_cycles = s->qwen4_spec_cycles;
    r->rounds = s->qwen4_round_cycles;
    r->deep_cycles = s->qwen4_depth3_cycles;
    r->accepted = s->qwen4_spec_accepted;
    r->accepted2 = s->qwen4_depth3_accept2;
    r->mrope_delta = s->qwen4_graph.mrope_delta;
}

static offer offered(ds4_session *s) {
    offer o = {s->glm_mtp_have, s->glm_mtp_parent, s->glm_mtp_draft, s->glm_mtp_have2, s->glm_mtp_draft2};
    if (o.have && o.draft == QWEN4_DRAFT_ON_GPU) {
        int32_t words[QWEN4_ROUND_ROWS];
        assert(ds4_gpu_synchronize() && ds4_gpu_tensor_read(s->qwen4_graph.round_tok, 0, words, sizeof(words)));
        o.draft = words[1];
        if (o.have2) o.draft2 = words[2];
    }
    if (!o.have) o = (offer){0, -1, -1, 0, -1};
    if (!o.have2) o.draft2 = -1;
    return o;
}

static void run(ds4_engine *e, const ds4_tokens *prompt, int round, uint32_t off_at, const char *hash_path,
                run_record *r) {
    free(r->hashes);
    memset(r, 0, sizeof(*r));
    round_switch(round);
    ds4_session *s = NULL;
    char err[256] = {0};
    assert(ds4_session_create(&s, e, 4096) == 0);
    assert(ds4_session_sync(s, prompt, err, sizeof(err)) == 0);
    const long hash_from = hash_path ? file_bytes(hash_path) : 0;
    int token = ds4_session_argmax(s);
    while (r->n_tokens < WANT_TOKENS && r->cycles < MAX_CYCLES) {
        int accepted[3];
        const bool skip = round && off_at && !r->settled && r->cycles >= off_at && s->glm_mtp_have &&
            s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU;
        if (skip) {
            g_qwen4_round = 0;
            r->settled++;
        }
        const int n = ds4_session_eval_speculative_argmax(s, token, 3, -1, accepted, 3, err, sizeof(err));
        if (n < 1 || accepted[0] != token) {
            fprintf(stderr, "test_qwen4_round: cycle %u with the round %s failed: %s\n", r->cycles,
                    round ? "on" : "off", err);
            exit(1);
        }
        if (skip) round_switch(round);
        r->counts[r->cycles] = n;
        if (hash_path) r->offers[r->cycles] = offered(s);
        r->cycles++;
        for (int i = 0; i < n; i++) r->tokens[r->n_tokens++] = accepted[i];
        token = ds4_session_argmax(s);
    }
    record_session(s, r);
    if (hash_path) r->hashes = file_tail(hash_path, hash_from, &r->hash_bytes);
    ds4_session_free(s);
}

static void compare(const run_record *off, const run_record *on, const char *config, bool deep, bool hashes) {
    same_ints(off->tokens, off->n_tokens, on->tokens, on->n_tokens, "the tokens (off against on)", config);
    same_ints(off->counts, off->cycles, on->counts, on->cycles, "the tokens kept a cycle (off against on)", config);
    for (uint32_t i = 0; hashes && i < off->cycles; i++) {
        const offer *a = &off->offers[i], *b = &on->offers[i];
        if (a->have != b->have || a->parent != b->parent || a->draft != b->draft || a->have2 != b->have2 ||
            a->draft2 != b->draft2) {
            fprintf(stderr, "test_qwen4_round: %s: after cycle %u the drafts offered differ: "
                    "off %d %d %d %d %d, on %d %d %d %d %d\n", config, i, a->have, a->parent, a->draft, a->have2,
                    a->draft2, b->have, b->parent, b->draft, b->have2, b->draft2);
            exit(1);
        }
    }
    require(off->verify_cycles == on->verify_cycles, "the verify cycles (off against on)", config,
            off->verify_cycles, on->verify_cycles);
    require(off->deep_cycles == on->deep_cycles, "the three-row cycles (off against on)", config,
            off->deep_cycles, on->deep_cycles);
    require(off->accepted == on->accepted, "the drafts accepted (off against on)", config, off->accepted,
            on->accepted);
    require(off->accepted2 == on->accepted2, "the second drafts accepted (off against on)", config,
            off->accepted2, on->accepted2);
    require(off->rounds == 0, "the GPU rounds with the switch off (against none)", config, off->rounds, 0);
    require(on->rounds > 0 && on->rounds == on->verify_cycles,
            "the GPU rounds with the switch on (against its verify cycles)", config, on->rounds, on->verify_cycles);
    if (deep) require(on->deep_cycles > 0, "the three-row rounds that ran (against at least one)", config,
                      on->deep_cycles, 1);
    if (hashes) {
        require(off->hash_bytes > 0 && off->hash_bytes == on->hash_bytes,
                "the layer hash bytes (off against on)", config, off->hash_bytes, on->hash_bytes);
        size_t at = 0;
        while (at < off->hash_bytes && off->hashes[at] == on->hashes[at]) at++;
        require(at == off->hash_bytes, "the layer hashes (the first differing byte against the length)", config,
                at, off->hash_bytes);
    }
    printf("Qwen3.8 GPU round, %s: %u tokens in %u cycles, %" PRIu64 " rounds (%" PRIu64 " of three rows), the same "
           "tokens and acceptance%s as the cycle before it\n", config, on->n_tokens, on->cycles, on->rounds,
           on->deep_cycles, hashes ? ", drafts offered and layer hashes" : "");
}

static void same_run(const run_record *off, const run_record *on, const char *config) {
    same_ints(off->tokens, off->n_tokens, on->tokens, on->n_tokens, "the tokens (off against on)", config);
    same_ints(off->counts, off->cycles, on->counts, on->cycles, "the tokens kept a cycle (off against on)", config);
    require(off->verify_cycles == on->verify_cycles, "the verify cycles (off against on)", config,
            off->verify_cycles, on->verify_cycles);
    require(off->accepted == on->accepted, "the drafts accepted (off against on)", config, off->accepted,
            on->accepted);
    require(off->accepted2 == on->accepted2, "the second drafts accepted (off against on)", config,
            off->accepted2, on->accepted2);
}

static void run_batch(ds4_engine *e, const ds4_tokens *prompt, int round, run_record r[2], uint32_t *settles,
                      uint32_t *calls, uint32_t *taken) {
    char err[256] = {0};
    ds4_session *s[2] = {NULL, NULL};
    int token[2];
    const bool shared = e->share_session_prefill_workspace;
    e->share_session_prefill_workspace = true;
    round_switch(round);
    *settles = *calls = *taken = 0;
    e->qwen4_batch_width = 0;
    for (int i = 0; i < 2; i++) {
        free(r[i].hashes);
        memset(&r[i], 0, sizeof(r[i]));
        assert(ds4_session_create(&s[i], e, 4096) == 0);
        assert(ds4_session_sync(s[i], prompt, err, sizeof(err)) == 0);
        token[i] = ds4_session_argmax(s[i]);
    }
    for (uint32_t step = 0;; step++) {
        bool room = true;
        for (int i = 0; i < 2; i++)
            room = room && r[i].n_tokens + DS4_BATCH_SPEC_MAX_TOKENS <= WANT_TOKENS && r[i].cycles < MAX_CYCLES;
        if (!room) break;
        if (step % 4u == 3u) {
            ds4_decode_item items[2];
            int accepted[2][DS4_BATCH_SPEC_MAX_TOKENS], n[2] = {0, 0};
            for (int i = 0; i < 2; i++) {
                items[i] = (ds4_decode_item){s[i], token[i]};
                if (s[i]->glm_mtp_have && s[i]->glm_mtp_draft == QWEN4_DRAFT_ON_GPU) (*settles)++;
            }
            if (ds4_sessions_eval_batch_speculative_argmax_wide(items, 2, accepted, n, err, sizeof(err)) != 0) {
                fprintf(stderr, "test_qwen4_round: batch step %u with the round %s failed: %s\n", step,
                        round ? "on" : "off", err);
                exit(1);
            }
            (*calls)++;
            for (int i = 0; i < 2; i++) {
                if (n[i] < 1 || accepted[i][0] != token[i]) {
                    fprintf(stderr, "test_qwen4_round: batch step %u kept no token for session %d\n", step, i);
                    exit(1);
                }
                r[i].counts[r[i].cycles++] = n[i];
                for (int k = 0; k < n[i]; k++) r[i].tokens[r[i].n_tokens++] = accepted[i][k];
                token[i] = ds4_session_argmax(s[i]);
            }
            continue;
        }
        for (int i = 0; i < 2; i++) {
            int accepted[3];
            const int n = ds4_session_eval_speculative_argmax(s[i], token[i], 3, -1, accepted, 3, err, sizeof(err));
            if (n < 1 || accepted[0] != token[i]) {
                fprintf(stderr, "test_qwen4_round: batch arm session %d with the round %s failed: %s\n", i,
                        round ? "on" : "off", err);
                exit(1);
            }
            r[i].counts[r[i].cycles++] = n;
            for (int k = 0; k < n; k++) r[i].tokens[r[i].n_tokens++] = accepted[k];
            token[i] = ds4_session_argmax(s[i]);
        }
    }
    *taken = e->qwen4_batch_width == 2u ? e->qwen4_batch_cycles : 0u;
    for (int i = 0; i < 2; i++) {
        record_session(s[i], &r[i]);
        ds4_session_free(s[i]);
    }
    e->share_session_prefill_workspace = shared;
}

static uint64_t logits_hash(const float *x, size_t n) {
    const unsigned char *p = (const unsigned char *)x;
    uint64_t h = 1469598103934665603u;
    for (size_t i = 0; i < n * sizeof(float); i++) h = (h ^ p[i]) * 1099511628211u;
    return h;
}

enum { WIDE_MEMBERS = 16, WIDE_STEPS = 3, WIDE_CTX = 128 };

enum { WIDE_PREDICTOR_TENSORS = 4 };

typedef struct {
    void *data[WIDE_PREDICTOR_TENSORS];
    uint32_t from, pos;
} wide_predictor;

static wide_predictor wide_read_predictor(const ds4_session *s, uint32_t from, uint32_t pos);
static void wide_compare_predictor(const wide_predictor *got, const wide_predictor *want, uint32_t exact_to,
                                   const char *config);
static void wide_compare_predictor_drift(const wide_predictor *wide, const wide_predictor *narrow,
                                         const wide_predictor *scalar, const char *config);
static void wide_free_predictor(wide_predictor *p);
static void wide_near(const void *got, const void *want, size_t n, bool half, const char *what);

typedef struct {
    ds4_tokens prompt;
    int token[WIDE_STEPS], draft[WIDE_STEPS], kept[WIDE_STEPS];
    int warmup[3], n_warmup;
    bool natural;
    float *rows[WIDE_STEPS];
    wide_predictor predictor[WIDE_STEPS - 1];
} wide_member;

static int wide_sync(ds4_session *s, wide_member *m, bool pending) {
    char err[256] = {0};
    assert(ds4_session_sync(s, &m->prompt, err, sizeof(err)) == 0);
    assert(ds4_gpu_wait_committed());
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    int token = ds4_session_argmax(s), warmup[3];
    assert(token >= 0 && g->mtp_prime_last_valid && g->mtp_pos + 1u == g->pos);
    const bool gpu_round = pending && qwen4_round_wanted(s);
    const uint64_t rounds = s->qwen4_round_cycles;
    assert(ds4_session_eval_speculative_argmax(s, token, 2, -1, warmup, 2, err, sizeof(err)) == 1);
    int n = 1;
    token = ds4_session_argmax(s);
    if (gpu_round) {
        assert(token >= 0 && s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU);
        const int kept = ds4_session_eval_speculative_argmax(s, token, 2, -1, warmup + 1, 2, err, sizeof(err));
        assert(kept >= 1 && kept <= 2 && s->qwen4_round_cycles == rounds + 1u && s->qwen4_device_logits_valid);
        n += kept;
        token = ds4_session_argmax(s);
        assert(token >= 0 && s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU &&
               s->glm_mtp_parent == token && g->snap_logits_valid);
    } else {
        assert(ds4_gpu_wait_committed());
        s->glm_mtp_have = 0;
    }
    if (!m->n_warmup) {
        m->n_warmup = n;
        memcpy(m->warmup, warmup, (size_t)n * sizeof(int));
    }
    same_ints(warmup, n, m->warmup, m->n_warmup, "the scalar warmup", "wide fixture");
    assert(g->mtp_prime_last_valid && g->mtp_prime_last_pos + 1u == g->pos &&
           g->mtp_prime_last_token == token && g->mtp_pos == g->pos);
    return token;
}

static void wide_offer(ds4_session *s, int token, int draft) {
    if (s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU) {
        const int32_t seed = draft;
        assert(s->qwen4_device_logits_valid && s->glm_mtp_parent == token);
        assert(ds4_gpu_synchronize() &&
               ds4_gpu_tensor_write(s->qwen4_graph.round_tok, sizeof(int32_t), &seed, sizeof(seed)));
    } else {
        s->glm_mtp_have = 1;
        s->glm_mtp_parent = token;
        s->glm_mtp_draft = draft;
    }
}

static void wide_batch(ds4_engine *e, ds4_decode_item *items, int count, int (*accepted)[2], int *kept,
                       unsigned rows, const char *config) {
    uint64_t verify[WIDE_MEMBERS];
    const float *host_verify[WIDE_MEMBERS];
    bool offered_draft[WIDE_MEMBERS];
    for (int i = 0; i < count; i++) {
        verify[i] = items[i].session->qwen4_spec_cycles;
        host_verify[i] = items[i].session->qwen4_verify_logits;
        offered_draft[i] = items[i].session->glm_mtp_have && items[i].session->glm_mtp_parent == items[i].token;
        kept[i] = accepted[i][0] = accepted[i][1] = -2;
    }
    const bool same_width = e->qwen4_batch_width == (uint32_t)count;
    const uint32_t cycles = same_width ? e->qwen4_batch_cycles : 0;
    const uint32_t spec = same_width ? e->qwen4_batch_spec_cycles : 0;
    char err[256] = {0};
    require(g_ds4_family->batch.spec_argmax != NULL, "a native speculative entry point", config, 0, 1);
    const int rc = g_ds4_family->batch.spec_argmax(items, count, e, &accepted[0][0], 2, kept, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "test_qwen4_round: %s: native %d-member, %u-row batch returned %d%s%s\n",
                config, count, rows, rc, err[0] ? ": " : "", err);
        exit(1);
    }
    require(e->qwen4_batch_width == (uint32_t)count, "native width", config, e->qwen4_batch_width, count);
    require(e->qwen4_batch_cycles == cycles + 1u, "native cycle count", config, e->qwen4_batch_cycles, cycles + 1u);
    const uint32_t spec_after = spec + (rows > (unsigned)count);
    require(e->qwen4_batch_spec_cycles == spec_after, "native verification cycles", config,
            e->qwen4_batch_spec_cycles, spec_after);
    unsigned actual = (unsigned)count;
    for (int i = 0; i < count; i++) {
        assert(items[i].session->qwen4_verify_logits == host_verify[i]);
        const uint64_t n = items[i].session->qwen4_spec_cycles - verify[i];
        require(n == (uint64_t)offered_draft[i], "the slot's draft verification cycles", config, n, offered_draft[i]);
        actual += (unsigned)n;
    }
    require(actual == rows, "packed rows from member verification counts", config, actual, rows);
}

static void same_wide_logits(const float *a, const float *b, const char *what, const char *config) {
    if (memcmp(a, b, (size_t)DS4_N_VOCAB * sizeof(float)) != 0)
        require(false, what, config, logits_hash(a, DS4_N_VOCAB), logits_hash(b, DS4_N_VOCAB));
}

static int wide_order(int slot, int count, int step) {
    return step == 1 ? (5 * slot + 3) % count : slot;
}

static void wide_full_head(ds4_engine *e, ds4_session **sessions, wide_member *members, int step) {
    const char *config = step == 0 ? "32 packed rows with the full proposal head" : "24 ragged rows";
    ds4_session *ref = NULL;
    char err[256] = {0};
    const int last_slot = WIDE_MEMBERS - 1, last = wide_order(last_slot, WIDE_MEMBERS, step);
    const char *argmax = getenv("DS4_QWEN4_MTP_GPU_ARGMAX");
    const size_t bytes = (size_t)DS4_N_VOCAB * sizeof(float);
    const size_t offset = argmax && strcmp(argmax, "0") == 0 ? (size_t)last_slot * bytes : 0;
    float *scores = xmalloc(2u * bytes), *scalar_scores = scores + DS4_N_VOCAB;
    assert(ds4_gpu_tensor_read(e->qwen4_shared_workspace->batch_logits, offset, scores, bytes));
    assert(ds4_session_create(&ref, e, WIDE_CTX) == 0);
    for (int i = WIDE_MEMBERS - 1; i >= WIDE_MEMBERS - 3; i--) {
        wide_member *m = &members[i];
        int token = wide_sync(ref, m, i == WIDE_MEMBERS - 1);
        for (int j = 0; j <= step; j++) {
            require(token == m->token[j], "scalar input", config, token, m->token[j]);
            if (j == 0) {
                if (m->natural) {
                    const offer incoming = offered(ref);
                    require(incoming.have && incoming.draft == m->draft[0], "the natural GPU offer against scalar",
                            config, incoming.draft, m->draft[0]);
                } else {
                    wide_offer(ref, token, m->draft[0]);
                }
            } else if (i % 2) {
                ref->glm_mtp_have = 0;
            }
            int accepted[2];
            const int n = ds4_session_eval_speculative_argmax(ref, token, 2, -1, accepted, 2, err, sizeof(err));
            require(n == m->kept[j], "scalar acceptance", config, n, m->kept[j]);
            token = ds4_session_argmax(ref);
        }
        const offer want = offered(ref);
        const ds4_session *s = sessions[i];
        require(want.have && s->glm_mtp_have && want.parent == s->glm_mtp_parent,
                "proposal parent against scalar", config, s->glm_mtp_parent, want.parent);
        require(want.draft == s->glm_mtp_draft, "full-head winner against scalar", config, s->glm_mtp_draft, want.draft);
        if (i == last) {
            assert(ds4_gpu_tensor_read(ref->qwen4_graph.logits, 0, scalar_scores, bytes));
            wide_near(scores, scalar_scores, DS4_N_VOCAB, false, "the full proposal score row");
            const int native_max = sample_argmax(scores, DS4_N_VOCAB);
            const int scalar_max = sample_argmax(scalar_scores, DS4_N_VOCAB);
            require(native_max == s->glm_mtp_draft, "the argmax of the native score row", config, native_max,
                    s->glm_mtp_draft);
            require(scalar_max == want.draft, "the argmax of the scalar score row", config, scalar_max, want.draft);
        }
        const wide_predictor *narrow = &m->predictor[step];
        const uint32_t pos = (uint32_t)ref->checkpoint.len;
        require(pos == narrow->pos && ref->qwen4_graph.mtp_pos == pos, "scalar predictor position", config,
                ref->qwen4_graph.mtp_pos, narrow->pos);
        wide_predictor scalar = wide_read_predictor(ref, narrow->from, pos);
        wide_predictor wide = wide_read_predictor(s, narrow->from, pos);
        wide_compare_predictor_drift(&wide, narrow, &scalar, config);
        wide_free_predictor(&wide);
        wide_free_predictor(&scalar);
    }
    free(scores);
    ds4_session_free(ref);
}

static void run_wide_group(ds4_engine *e, wide_member *members, int base, int count) {
    ds4_session *sessions[WIDE_MEMBERS] = {0};
    ds4_decode_item items[WIDE_MEMBERS];
    int accepted[WIDE_MEMBERS][2], kept[WIDE_MEMBERS];
    int suffix[WIDE_MEMBERS][3 + 2 * WIDE_STEPS], n_suffix[WIDE_MEMBERS] = {0};
    const bool reference = count == 2;
    const size_t row_bytes = (size_t)DS4_N_VOCAB * sizeof(float);
    float *verify = xmalloc(2u * row_bytes);
    for (int i = 0; i < count; i++) {
        ds4_session *s = NULL;
        assert(ds4_session_create(&s, e, WIDE_CTX) == 0);
        const int token = wide_sync(s, &members[base + i], base + i == WIDE_MEMBERS - 1);
        sessions[i] = s;
        if (reference) {
            items[i] = (ds4_decode_item){s, token};
            wide_offer(s, token, token);
        }
    }
    if (reference) {
        assert(setenv("DS4_QWEN4_NO_BATCH_DRAFT", "1", 1) == 0);
        wide_batch(e, items, count, accepted, kept, 4, "two-member draft guide");
        for (int i = 0; i < count; i++) {
            ds4_session *s = sessions[i];
            wide_member *m = &members[base + i];
            assert(qwen4_graph_read_saved_logit_row(&s->qwen4_graph, 0u, verify));
            const int target = sample_argmax(verify, DS4_N_VOCAB);
            assert(target >= 0);
            m->draft[0] = (base + i) % 2 == 0 ? target : (target + 1) % (int)DS4_N_VOCAB;
            (void)wide_sync(s, m, base + i == WIDE_MEMBERS - 1);
            m->natural = s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU;
            if (m->natural) m->draft[0] = offered(s).draft;
        }
    }
    for (int i = 0; i < count; i++) {
        const wide_member *m = &members[base + i];
        n_suffix[i] = m->n_warmup;
        memcpy(suffix[i], m->warmup, (size_t)m->n_warmup * sizeof(int));
    }
    e->qwen4_batch_width = 0;
    assert(unsetenv("DS4_QWEN4_NO_BATCH_DRAFT") == 0);
    for (int step = 0; step < WIDE_STEPS; step++) {
        if (step == 1) e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
        if (step == 2) assert(setenv("DS4_QWEN4_NO_BATCH_DRAFT", "1", 1) == 0);
        char batch[64];
        snprintf(batch, sizeof(batch), "native width %d, step %d", count, step);
        for (int slot = 0; slot < count; slot++) {
            const int i = wide_order(slot, count, step);
            const int id = base + i;
            ds4_session *s = sessions[i];
            wide_member *m = &members[id];
            const int token = ds4_session_argmax(s);
            assert(token >= 0);
            if (reference && step == 0) m->token[0] = token;
            require(token == m->token[step], "the next token at the member's frontier", batch, token, m->token[step]);
            items[slot] = (ds4_decode_item){s, token};
            if (step == 0) {
                if (m->natural) {
                    assert(s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU &&
                           s->glm_mtp_parent == token && s->qwen4_device_logits_valid);
                } else {
                    wide_offer(s, token, m->draft[0]);
                }
            }
            if ((step == 1 && id % 2) || step == 2) s->glm_mtp_have = 0;
        }
        const unsigned rows = step == 0 ? 2u * count : step == 1 ? 3u * count / 2u : (unsigned)count;
        wide_batch(e, items, count, accepted, kept, rows, batch);
        if (!reference && step < 2) wide_full_head(e, sessions, members, step);
        for (int slot = 0; slot < count; slot++) {
            const int i = wide_order(slot, count, step);
            const int id = base + i;
            ds4_session *s = sessions[i];
            wide_member *m = &members[id];
            char config[96];
            snprintf(config, sizeof(config), "%s, member %d", batch, id);
            const int draft = (step == 0 || (step == 1 && id % 2 == 0)) ? m->draft[step] : -1;
            const int n_rows = 1 + (draft >= 0), n = kept[slot];
            if (n_rows == 2) {
                for (uint32_t r = 0; r < 2u; r++)
                    assert(qwen4_graph_read_saved_logit_row(&s->qwen4_graph, r, verify + (size_t)r * DS4_N_VOCAB));
            } else {
                assert(!s->qwen4_graph.snap_logits_valid);
                memcpy(verify, s->logits, row_bytes);
            }
            require(n >= 1 && n <= n_rows, "the committed count in the verified rows", config, n, n_rows);
            const int expected = 1 + (draft >= 0 && sample_argmax(verify, DS4_N_VOCAB) == draft);
            require(n == expected, "the committed count against the verification decision", config, n, expected);
            if (step == 0 && !m->natural)
                require(n == 2 - id % 2, "the fixture's alternating accepts and rejects", config, n, 2 - id % 2);
            const int tokens[2] = {m->token[step], n == 2 ? draft : -1};
            same_ints(accepted[slot], 2, tokens, 2, "the member's accepted output", config);
            for (int k = 0; k < n; k++) suffix[i][n_suffix[i]++] = tokens[k];
            const int pos = m->prompt.len + n_suffix[i];
            require(s->checkpoint_valid && s->checkpoint.len == pos && s->qwen4_graph.pos == (uint32_t)pos,
                    "the member's committed position", config, s->qwen4_graph.pos, pos);
            same_ints(s->checkpoint.v, m->prompt.len, m->prompt.v, m->prompt.len, "the member's prompt", config);
            same_ints(s->checkpoint.v + m->prompt.len, n_suffix[i], suffix[i], n_suffix[i],
                      "the member's committed suffix", config);
            require(!s->qwen4_device_logits_valid, "no stale device logits at the boundary", config,
                    s->qwen4_device_logits_valid, 0);
            if (reference) {
                m->kept[step] = n;
                m->rows[step] = xmalloc((size_t)n_rows * row_bytes);
                memcpy(m->rows[step], verify, (size_t)n_rows * row_bytes);
            }
            require(n == m->kept[step], "the committed count against the narrow control", config, n, m->kept[step]);
            for (int r = 0; !reference && r < n_rows; r++)
                same_wide_logits(verify + (size_t)r * DS4_N_VOCAB, m->rows[step] + (size_t)r * DS4_N_VOCAB,
                                 r ? "the draft verification row" : "the first verification row", config);
            same_wide_logits(s->logits, m->rows[step] + (size_t)(n - 1) * DS4_N_VOCAB,
                             "the committed logits", config);
            require(s->glm_mtp_have == (step < 2), "a native next draft after packed or ragged verification", config,
                    s->glm_mtp_have, step < 2);
            if (step < 2) {
                const int next = s->glm_mtp_draft;
                require(next >= 0 && (uint32_t)next < DS4_N_VOCAB, "the next draft token in vocabulary", config,
                        next, DS4_N_VOCAB);
                require(s->qwen4_graph.mtp_pos == (uint32_t)pos, "the next draft's committed position", config,
                        s->qwen4_graph.mtp_pos, pos);
                const uint32_t from = (uint32_t)(pos - n);
                wide_predictor pred = wide_read_predictor(s, from, (uint32_t)pos);
                if (reference) {
                    m->predictor[step] = pred;
                } else {
                    wide_compare_predictor(&pred, &m->predictor[step], from, config);
                    wide_free_predictor(&pred);
                }
                if (reference) {
                    m->token[step + 1] = sample_argmax(s->logits, DS4_N_VOCAB);
                    m->draft[step + 1] = next;
                }
                require(s->glm_mtp_parent == m->token[step + 1], "the next draft's parent", config,
                        s->glm_mtp_parent, m->token[step + 1]);
                require(next == m->draft[step + 1], "the next draft against the narrow control", config,
                        next, m->draft[step + 1]);
            }
        }
    }
    free(verify);
    for (int i = 0; i < count; i++) ds4_session_free(sessions[i]);
}

static void wide_near(const void *got, const void *want, size_t n, bool half, const char *what) {
    for (size_t i = 0; i < n; i++) {
        const float a = half ? f16_to_f32(((const uint16_t *)got)[i]) : ((const float *)got)[i];
        const float b = half ? f16_to_f32(((const uint16_t *)want)[i]) : ((const float *)want)[i];
        if (isfinite(a) && isfinite(b) && fabsf(a - b) <= (half ? 0.002f : 0.005f) * (1.0f + fabsf(b))) continue;
        fprintf(stderr, "test_qwen4_round: %s[%zu]: native %.9g against scalar %.9g\n", what, i, a, b);
        exit(1);
    }
}

static void wide_scalar_step(ds4_session *s, int token, bool draft) {
    char err[256] = {0};
    int accepted[2];
    s->glm_mtp_have = 0;
    const int cap = draft ? 2 : 1;
    assert(ds4_session_eval_speculative_argmax(s, token, cap, -1, accepted, cap, err, sizeof(err)) == 1);
    assert(accepted[0] == token && ds4_gpu_wait_committed() && ds4_session_materialize_logits(s));
}

static size_t wide_predictor_values(int i, uint32_t from, uint32_t pos) {
    const size_t dim = i < 2 ? (size_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM : DS4_N_INDEXER_HEAD_DIM;
    return dim * (i == 3 ? pos / 4u - from / 4u : pos - from);
}

static wide_predictor wide_read_predictor(const ds4_session *s, uint32_t from, uint32_t pos) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t il = DS4_N_LAYER - 1u;
    assert(from <= pos && pos <= g->mtp_pos);
    ds4_gpu_tensor *const tensors[] = {g->layer_k_cache[il], g->layer_v_cache[il], g->layer_ik_cache[il],
                                       g->layer_block_key[il]};
    wide_predictor p = {.from = from, .pos = pos};
    for (int i = 0; i < WIDE_PREDICTOR_TENSORS; i++) {
        const size_t cell = i != 2 ? sizeof(uint16_t) : sizeof(float);
        const size_t bytes = wide_predictor_values(i, from, pos) * cell;
        if (!bytes) continue;
        p.data[i] = xmalloc(bytes);
        assert(ds4_gpu_tensor_read(tensors[i], wide_predictor_values(i, 0, from) * cell, p.data[i], bytes));
    }
    return p;
}

static void wide_compare_predictor(const wide_predictor *got, const wide_predictor *want, uint32_t exact_to,
                                   const char *config) {
    assert(got->from == want->from && got->pos == want->pos && got->from <= exact_to && exact_to <= got->pos);
    const char *const names[] = {"predictor K", "predictor V", "predictor indexer K", "predictor block keys"};
    for (int i = 0; i < WIDE_PREDICTOR_TENSORS; i++) {
        const bool half = i != 2;
        const size_t cell = half ? sizeof(uint16_t) : sizeof(float);
        const size_t n = wide_predictor_values(i, got->from, got->pos);
        const size_t exact = wide_predictor_values(i, got->from, exact_to);
        if (exact && memcmp(got->data[i], want->data[i], exact * cell) != 0) {
            fprintf(stderr, "test_qwen4_round: %s: %s changed in the exact prefix [%u, %u)\n",
                    config, names[i], got->from, exact_to);
            exit(1);
        }
        if (n > exact)
            wide_near((const char *)got->data[i] + exact * cell, (const char *)want->data[i] + exact * cell,
                      n - exact, half, names[i]);
    }
}

static void wide_compare_predictor_drift(const wide_predictor *wide, const wide_predictor *narrow,
                                         const wide_predictor *scalar, const char *config) {
    assert(wide->from == narrow->from && wide->from == scalar->from &&
           wide->pos == narrow->pos && wide->pos == scalar->pos);
    const char *const names[] = {"predictor K", "predictor V", "predictor indexer K", "predictor block keys"};
    for (int i = 0; i < WIDE_PREDICTOR_TENSORS; i++) {
        const size_t n = wide_predictor_values(i, wide->from, wide->pos);
        for (size_t j = 0; j < n; j++) {
            const bool half = i != 2;
            const float a = half ? f16_to_f32(((const uint16_t *)wide->data[i])[j]) : ((const float *)wide->data[i])[j];
            const float b = half ? f16_to_f32(((const uint16_t *)narrow->data[i])[j]) : ((const float *)narrow->data[i])[j];
            const float c = half ? f16_to_f32(((const uint16_t *)scalar->data[i])[j]) : ((const float *)scalar->data[i])[j];
            if (isfinite(a) && isfinite(b) && isfinite(c) && fabs((double)a - c) <= fabs((double)b - c)) continue;
            fprintf(stderr, "test_qwen4_round: %s: %s[%zu]: wide %.9g, narrow %.9g, scalar %.9g\n",
                    config, names[i], j, a, b, c);
            exit(1);
        }
    }
}

static void wide_free_predictor(wide_predictor *p) {
    for (int i = 0; i < WIDE_PREDICTOR_TENSORS; i++) free(p->data[i]);
}

static void wide_predictor_state(const ds4_session *s, const ds4_session *scalar, uint32_t from, bool exact_first,
                                 const char *config) {
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    require(s->qwen4_graph.mtp_pos == pos && scalar->qwen4_graph.mtp_pos == pos,
            "the contiguous predictor position", config, s->qwen4_graph.mtp_pos, pos);
    wide_predictor got = wide_read_predictor(s, from, pos), want = wide_read_predictor(scalar, from, pos);
    wide_compare_predictor(&got, &want, from + exact_first, config);
    wide_free_predictor(&want);
    wide_free_predictor(&got);
}

enum { WIDE_RUNTIME_MEMBERS = 5, WIDE_REWIND_PROBES = 3 };

static void wide_runtime_batch(ds4_engine *e, ds4_session **s, ds4_session **refs, wide_member *members, int mapped) {
    enum { N = WIDE_RUNTIME_MEMBERS, CONTROLS = 2 };
    ds4_decode_item items[N];
    int accepted[N][2], kept[N];
    wide_predictor prior[CONTROLS] = {0};
    char err[256] = {0};
    for (int i = 0; i < CONTROLS; i++)
        assert(ds4_session_sync(refs[i], &members[N - CONTROLS + i].prompt, err, sizeof(err)) == 0 &&
               ds4_gpu_wait_committed());
    e->qwen4_batch_width = 0;
    for (int step = 0; step < 4; step++) {
        const bool draft = step != 1, verify = step == 3;
        const char *config = step == 0 ? "public prefill" : step == 1 ? "skipped draft" :
                             step == 2 ? "resumed draft" : "verification of resumed draft";
        assert((draft ? unsetenv("DS4_QWEN4_NO_BATCH_DRAFT") : setenv("DS4_QWEN4_NO_BATCH_DRAFT", "1", 1)) == 0);
        e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
        int seeds[N], expected[CONTROLS];
        offer offers[CONTROLS];
        float scalar_score = 0.0f;
        for (int i = 0; i < N; i++) {
            if (!draft) s[i]->glm_mtp_have = 0;
            items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
            seeds[i] = verify ? s[i]->glm_mtp_draft : -1;
        }
        for (int i = 0; i < CONTROLS; i++) {
            const int slot = N - CONTROLS + i;
            const ds4_tokens *prompt = &members[slot].prompt;
            ds4_session *ref = refs[i];
            int token = ds4_session_argmax(ref);
            require(items[slot].token == token, "input token against scalar", config, items[slot].token, token);
            if ((i == 1 && step == 0) || step == 2) {
                token = token == prompt->v[0] ? (token + 1) % (int)DS4_N_VOCAB : prompt->v[0];
                items[slot].token = token;
            }
            wide_scalar_step(ref, token, draft);
            const int next = ds4_session_argmax(ref);
            if (!draft && i == 0) {
                seeds[slot] = next;
                wide_offer(s[slot], token, next);
            }
            const bool take = seeds[slot] == next;
            expected[i] = 1 + take;
            if (take) wide_scalar_step(ref, next, draft);
            if (!draft) continue;
            offers[i] = offered(ref);
            assert(offers[i].have);
            if (mapped >= 0) {
                require(offers[i].draft == mapped, "scalar mapped draft", config, offers[i].draft, mapped);
                const ds4_draft_head *head = &e->qwen4_draft.gathered;
                assert(head->q4 && head->n_rows == 1 && head->ids[0] == mapped);
                if (i == 1)
                    assert(ds4_gpu_tensor_read(ref->qwen4_graph.logits, 0, &scalar_score, sizeof(scalar_score)));
            }
        }
        wide_batch(e, items, N, accepted, kept, verify ? 2u * N : !draft ? N + 1u : N, config);
        for (int i = 0; i < N; i++) {
            const int n = kept[i], tokens[2] = {items[i].token, n == 2 ? seeds[i] : -1};
            require((n == 1 || (seeds[i] >= 0 && n == 2)) && s[i]->glm_mtp_have == draft,
                    "kept tokens and expected draft policy", config, s[i]->glm_mtp_have, draft);
            same_ints(accepted[i], 2, tokens, 2, "accepted output", config);
            if (draft && mapped >= 0)
                require(s[i]->glm_mtp_draft == mapped, "native mapped draft", config, s[i]->glm_mtp_draft, mapped);
        }
        for (int i = 0; i < CONTROLS; i++) {
            const int slot = N - CONTROLS + i;
            ds4_session *live = s[slot], *ref = refs[i];
            require(kept[slot] == expected[i], "acceptance against scalar", config, kept[slot], expected[i]);
            same_ints(live->checkpoint.v, live->checkpoint.len, ref->checkpoint.v, ref->checkpoint.len,
                      "committed history", config);
            wide_near(live->logits, ref->logits, DS4_N_VOCAB, false, config);
            if (step) {
                wide_predictor prefix = wide_read_predictor(live, 0, prior[i].pos);
                wide_compare_predictor(&prefix, &prior[i], prior[i].pos, config);
                wide_free_predictor(&prefix);
            }
            if (!draft) continue;
            require(live->glm_mtp_parent == offers[i].parent && live->glm_mtp_draft == offers[i].draft,
                    "native proposal against scalar", config, live->glm_mtp_draft, offers[i].draft);
            if (mapped >= 0 && i == 1) {
                float native_score;
                assert(ds4_gpu_tensor_read(e->qwen4_shared_workspace->batch_logits, 0, &native_score, sizeof(native_score)));
                wide_near(&native_score, &scalar_score, 1, false, "the mapped proposal's logit");
            }
            const uint32_t from = step ? prior[i].pos : (uint32_t)members[slot].prompt.len - 1u;
            wide_predictor_state(live, ref, from, step == 0, config);
            wide_free_predictor(&prior[i]);
            prior[i] = wide_read_predictor(live, 0, (uint32_t)live->checkpoint.len);
        }
    }
    for (int i = 0; i < CONTROLS; i++) wide_free_predictor(&prior[i]);
}

static void wide_replay_history(ds4_session *ref, const ds4_tokens *base, const ds4_tokens *history) {
    char err[256] = {0};
    assert(history->len >= base->len &&
           memcmp(history->v, base->v, (size_t)base->len * sizeof(int)) == 0);
    ds4_session_invalidate(ref);
    assert(ds4_session_sync(ref, base, err, sizeof(err)) == 0 && ds4_gpu_wait_committed());
    for (int i = base->len; i < history->len; i++) wide_scalar_step(ref, history->v[i], false);
}

static void wide_changed_parent(ds4_engine *e, ds4_session **s, ds4_session *ref,
                                const ds4_tokens *base_prompt, int mapped) {
    enum { N = WIDE_RUNTIME_MEMBERS };
    const char *config = "a different token after a live proposal";
    char err[256] = {0};
    ds4_session *live = s[N - 1], *restored = s[N - 2];
    const offer old = offered(live);
    require(old.have && old.parent == ds4_session_argmax(live), "the live proposal's parent", config,
            old.parent, ds4_session_argmax(live));
    const int pos = live->checkpoint.len;
    ds4_session_snapshot saved = {0};
    assert(ds4_session_save_snapshot(live, &saved, err, sizeof(err)) == 0);
    assert(ds4_session_load_snapshot(restored, &saved, err, sizeof(err)) == 0);
    ds4_session_snapshot_free(&saved);
    require(!restored->glm_mtp_have && restored->qwen4_graph.mtp_prime_last_valid &&
            restored->qwen4_graph.mtp_pos + 1u == (uint32_t)pos,
            "the restored offer's unconditioned predictor prefix", config, restored->qwen4_graph.mtp_pos, pos - 1);
    same_wide_logits(restored->logits, live->logits, "restored live-offer logits", config);
    const int token = old.parent == live->checkpoint.v[0] ?
        (old.parent + 1) % (int)DS4_N_VOCAB : live->checkpoint.v[0];
    ds4_tokens history = {0};
    ds4_tokens_copy(&history, &live->checkpoint);
    wide_replay_history(ref, base_prompt, &history);
    require(ds4_session_sync_start(ref) == 0 && ref->qwen4_graph.mtp_pos + 1u == (uint32_t)pos,
            "the cold replay's pending predictor row", config, ref->qwen4_graph.mtp_pos + 1u, pos);
    wide_scalar_step(ref, old.parent, false);
    wide_predictor cold_old = wide_read_predictor(ref, (uint32_t)pos - 1u, (uint32_t)pos);
    wide_replay_history(ref, base_prompt, &history);
    wide_scalar_step(ref, token, true);
    const offer want = offered(ref);
    wide_predictor previous = wide_read_predictor(live, (uint32_t)pos - 1u, (uint32_t)pos);
    ds4_decode_item items[N];
    int accepted[N][2], kept[N];
    for (int i = 0; i < N - 1; i++) {
        s[i]->glm_mtp_have = 0;
        items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
    }
    items[N - 2].token = token;
    items[N - 1] = (ds4_decode_item){live, token};
    e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
    wide_batch(e, items, N, accepted, kept, N, config);
    const int tokens[2] = {token, -1};
    for (int i = N - 2; i < N; i++) {
        require(kept[i] == 1, "discarded proposal", config, kept[i], 1);
        same_ints(accepted[i], 2, tokens, 2, "the supplied token", config);
        same_ints(s[i]->checkpoint.v, s[i]->checkpoint.len, ref->checkpoint.v, ref->checkpoint.len,
                  "cold actual history", config);
    }
    same_wide_logits(restored->logits, live->logits, "native logits after a restored offer and a live offer", config);
    wide_near(live->logits, ref->logits, DS4_N_VOCAB, false, config);
    const offer got = offered(live);
    require(got.have && want.have && got.parent == want.parent && got.draft == want.draft,
            "a new proposal against cold replay", config, got.draft, want.draft);
    const offer loaded = offered(restored);
    require(loaded.have && loaded.parent == got.parent && loaded.draft == got.draft,
            "the restored session's proposal", config, loaded.draft, got.draft);
    if (mapped >= 0) require(got.draft == mapped, "mapped proposal after parent change", config, got.draft, mapped);
    wide_predictor_state(live, ref, (uint32_t)pos - 1u, false, config);
    wide_predictor repaired = wide_read_predictor(live, (uint32_t)pos - 1u, (uint32_t)pos);
    wide_predictor loaded_row = wide_read_predictor(restored, (uint32_t)pos - 1u, (uint32_t)pos);
    wide_compare_predictor(&loaded_row, &repaired, (uint32_t)pos, config);
    wide_free_predictor(&loaded_row);
    const size_t bytes = wide_predictor_values(1, (uint32_t)pos - 1u, (uint32_t)pos) * sizeof(uint16_t);
    wide_predictor cold_new = wide_read_predictor(ref, (uint32_t)pos - 1u, (uint32_t)pos);
    if (memcmp(cold_old.data[1], cold_new.data[1], bytes) != 0)
        require(memcmp(repaired.data[1], previous.data[1], bytes) != 0, "replaced predictor V row", config, 0, 1);
    wide_free_predictor(&cold_new);
    wide_free_predictor(&cold_old);
    wide_free_predictor(&repaired);
    wide_free_predictor(&previous);
    ds4_tokens_free(&history);
}

static void wide_runtime_rewind(ds4_engine *e, ds4_session **s, ds4_session **scalar, wide_member *members, int mapped) {
    enum { N = WIDE_RUNTIME_MEMBERS, PROBES = WIDE_REWIND_PROBES };
    const size_t bytes = (size_t)DS4_N_VOCAB * sizeof(float);
    const char *config = "mixed verification after solo decode";
    ds4_decode_item items[N];
    int accepted[N][2], kept[N], pos[PROBES], next[PROBES];
    float *rows = xmalloc(3u * PROBES * bytes), *before = xmalloc(bytes);
    char err[256] = {0};
    const bool exact = e->dspark_exact_sampling;
    e->dspark_exact_sampling = true;
    for (int i = 0; i < N - PROBES; i++) {
        s[i]->glm_mtp_have = 0;
        items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
    }
    for (int i = 0; i < PROBES; i++) {
        const int slot = N - PROBES + i;
        ds4_session *live = s[slot], *ref = scalar[i];
        wide_member m = {.prompt = members[slot].prompt};
        ds4_session_set_greedy_request(live, false);
        const int token = wide_sync(live, &m, true);
        const int ref_token = wide_sync(ref, &m, true);
        require(token == ref_token, "the solo handoff token", config, token, ref_token);
        pos[i] = live->checkpoint.len;
        float *r = rows + (size_t)i * 3u * DS4_N_VOCAB;
        assert(ds4_session_materialize_logits(ref));
        memcpy(r, ref->logits, bytes);
        if (i == 2) {
            if (live->qwen4_device_logits_valid) {
                assert(qwen4_graph_read_saved_logit_row(&live->qwen4_graph, live->qwen4_device_logits_row, before));
            } else {
                memcpy(before, live->logits, bytes);
                puts("Qwen3.8 native speculative batch: the round declined; checking host rewind logits");
            }
            same_wide_logits(before, r, "the identical logits before branching", config);
        }
        wide_scalar_step(ref, ref_token, true);
        memcpy(r + DS4_N_VOCAB, ref->logits, bytes);
        next[i] = ds4_session_argmax(ref);
        wide_scalar_step(ref, next[i], true);
        memcpy(r + 2u * DS4_N_VOCAB, ref->logits, bytes);
        const int seed = i ? next[i] : (next[i] + 1) % (int)DS4_N_VOCAB;
        const int ref_start = wide_sync(ref, &m, true);
        require(token == ref_start, "scalar replay start", config, ref_start, token);
        wide_offer(ref, token, seed);
        int ref_accepted[2];
        const int ref_kept = ds4_session_eval_speculative_argmax(ref, token, 2, -1, ref_accepted, 2, err, sizeof(err));
        require(ref_kept == (i ? 2 : 1), "scalar verification decision", config, ref_kept, i ? 2 : 1);
        assert(ds4_gpu_wait_committed() && ds4_session_materialize_logits(ref));
        items[slot] = (ds4_decode_item){live, token};
        wide_offer(live, token, seed);
    }
    e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
    wide_batch(e, items, N, accepted, kept, N + PROBES, config);
    for (int i = 0; i < PROBES; i++) {
        const int slot = N - PROBES + i, n = i ? 2 : 1;
        ds4_session *live = s[slot], *ref = scalar[i];
        const float *r = rows + (size_t)i * 3u * DS4_N_VOCAB;
        require(kept[slot] == n, "known acceptance in the mixed batch", config, kept[slot], n);
        const int tokens[2] = {items[slot].token, i ? next[i] : -1};
        same_ints(accepted[slot], 2, tokens, 2, "mixed batch output", config);
        same_ints(live->checkpoint.v, live->checkpoint.len, ref->checkpoint.v, ref->checkpoint.len,
                  "committed history after the mixed batch", config);
        wide_near(live->logits, r + (size_t)n * DS4_N_VOCAB, DS4_N_VOCAB, false, config);
        const offer want = offered(ref);
        require(live->glm_mtp_have && want.have && live->glm_mtp_draft == want.draft,
                "mixed batch's draft against scalar", config, live->glm_mtp_draft, want.draft);
        if (mapped >= 0)
            require(want.draft == mapped, "mixed batch's mapped draft", config, want.draft, mapped);
        wide_predictor_state(live, ref, (uint32_t)pos[i], false, config);
        if (!i) {
            require(ds4_session_argmax(live) == next[i], "continuation after rejection", config,
                    ds4_session_argmax(live), next[i]);
            assert(ds4_session_eval(live, next[i], err, sizeof(err)) == 0 && ds4_session_materialize_logits(live));
            wide_near(live->logits, r + 2u * DS4_N_VOCAB, DS4_N_VOCAB, false, "no-draft continuation after rejection");
            continue;
        }
        const int back = i == 1 ? 1 : 0, at = pos[i] + back;
        float *expected = back ? live->qwen4_graph.host_logits : before;
        if (back) assert(qwen4_graph_read_saved_logit_row(&live->qwen4_graph, 0u, expected));
        const ds4_rewind_outcome outcome = ds4_session_rewind(live, at);
        require(outcome == DS4_REWIND_KEPT && !live->qwen4_rewound && live->checkpoint.len == at,
                "in-place rewind position", config, live->checkpoint.len, at);
        const ds4_qwen4_gpu_graph *g = &live->qwen4_graph;
        require(g->mtp_prime_last_valid && g->mtp_prime_last_token == -1 &&
                g->mtp_pos + 1u == (uint32_t)at && g->mtp_prime_last_pos == g->mtp_pos,
                "the rewound predictor awaits the actual next token", config, g->mtp_pos + 1u, at);
        assert(ds4_session_materialize_logits(live));
        same_wide_logits(live->logits, expected,
                         back ? "rewind to first verified row" : "rewind to pre-block logits", config);
        wide_near(live->logits, r + (size_t)back * DS4_N_VOCAB, DS4_N_VOCAB, false, "rewound logits against scalar");
        const int token = back ? next[i] : items[slot].token;
        require(ds4_session_argmax(live) == token, "rewound continuation token", config, ds4_session_argmax(live), token);
        assert(ds4_session_eval(live, token, err, sizeof(err)) == 0 && ds4_session_materialize_logits(live));
        require(g->mtp_prime_last_valid && g->mtp_prime_last_token == -1 &&
                g->mtp_pos == (uint32_t)at && g->mtp_prime_last_pos == g->mtp_pos,
                "one actual token advances the pending predictor", config, g->mtp_pos, at);
        if (!back) same_wide_logits(live->logits, r + DS4_N_VOCAB, "continuation from the same pre-block state", config);
        else wide_near(live->logits, r + 2u * DS4_N_VOCAB, DS4_N_VOCAB, false, "continuation after one-row rewind");
    }
    e->dspark_exact_sampling = exact;
    free(before);
    free(rows);
}

static void wide_checkpoint(ds4_engine *e, ds4_session **s, ds4_session *ref, const ds4_tokens *prefix) {
    enum { N = WIDE_RUNTIME_MEMBERS };
    const char *config = "saved prefill frontier followed by a new suffix";
    ds4_session *live = s[N - 1];
    ds4_qwen4_gpu_graph *g = &live->qwen4_graph;
    char err[256] = {0};
    ds4_session_invalidate(live);
    ds4_session_invalidate(ref);
    assert(ds4_session_sync(live, prefix, err, sizeof(err)) == 0 && ds4_gpu_wait_committed());
    const int boundary = prefix->len;
    assert(g->mtp_prime_last_valid && g->mtp_pos + 1u == (uint32_t)boundary);
    assert(boundary > 1 && (uint32_t)boundary <= g->cap_tokens);
    qwen4_prefill_snap_save(g, live->logits, (uint32_t)boundary, g->R, (uint32_t)boundary - 1u);
    require(ds4_session_prefill_snapshot_atmost(live, boundary) == boundary, "saved boundary", config,
            ds4_session_prefill_snapshot_atmost(live, boundary), boundary);

    const uint64_t local_bytes = ds4_session_payload_bytes(live);
    assert(!e->tp.bound && !e->tp.active);
    e->tp.bound = true;
    const uint64_t parked_bytes = ds4_session_payload_bytes(live);
    e->tp.active = true;
    const uint64_t active_bytes = ds4_session_payload_bytes(live);
    e->tp.active = e->tp.bound = false;
    require(local_bytes > 0 && parked_bytes == local_bytes, "payload sizing while bound and parked", config,
            parked_bytes, local_bytes);
    require(active_bytes == local_bytes, "payload sizing while bound and active", config, active_bytes, local_bytes);
    ds4_session_snapshot saved = {0};
    assert(ds4_session_save_snapshot(live, &saved, err, sizeof(err)) == 0);
    require(saved.len == local_bytes, "written snapshot size against all sizing modes", config, saved.len, local_bytes);
    assert(ds4_session_load_snapshot(ref, &saved, err, sizeof(err)) == 0);
    require(ref->qwen4_graph.mtp_pos + 1u == (uint32_t)boundary && ref->qwen4_graph.mtp_prime_last_valid,
            "restored snapshot's pending predictor row", config, ref->qwen4_graph.mtp_pos + 1u, boundary);
    ds4_session_snapshot_free(&saved);

    ds4_tokens branch = {0};
    ds4_tokens_copy(&branch, prefix);
    const int tok = ds4_session_argmax(live);
    token_vec_push(&branch, tok);
    token_vec_push(&branch, prefix->v[0]);
    assert(ds4_session_sync(live, &branch, err, sizeof(err)) == 0);
    assert(ds4_session_rewind(live, boundary) == DS4_REWIND_FROM_ZERO);
    assert(ds4_session_restore_prefill_snapshot(live, boundary) == 0);
    require(ds4_session_resume_pos(live) == boundary, "restored boundary", config,
            ds4_session_resume_pos(live), boundary);
    same_wide_logits(live->logits, ref->logits, "restored boundary logits", config);
    branch.v[boundary] = (tok + 1) % (int)DS4_N_VOCAB;
    assert(ds4_session_sync(live, &branch, err, sizeof(err)) == 0);
    assert(ds4_session_sync(ref, &branch, err, sizeof(err)) == 0 && ds4_gpu_wait_committed());
    require(ds4_session_sync_start(live) == boundary && ds4_session_sync_start(ref) == boundary,
            "suffix without replaying the saved prefix", config, ds4_session_sync_start(live), boundary);
    same_wide_logits(live->logits, ref->logits, "new suffix logits", config);
    const uint32_t frontier = (uint32_t)branch.len - 1u;
    ds4_qwen4_gpu_graph *r = &ref->qwen4_graph;
    require(g->mtp_pos == frontier && r->mtp_pos == frontier &&
            g->mtp_prime_last_valid && r->mtp_prime_last_valid,
            "predictor frontier after the same suffix", config, g->mtp_pos, frontier);
    wide_predictor got = wide_read_predictor(live, 0, frontier), want_kv = wide_read_predictor(ref, 0, frontier);
    wide_compare_predictor(&got, &want_kv, frontier, config);
    wide_free_predictor(&want_kv);
    wide_free_predictor(&got);
    const size_t frontier_bytes = (size_t)DS4_N_HC * DS4_N_EMBD * sizeof(float);
    unsigned char *residuals = xmalloc(2u * frontier_bytes);
    assert(ds4_gpu_tensor_read(g->mtp_prime_last_R, 0, residuals, frontier_bytes) &&
           ds4_gpu_tensor_read(r->mtp_prime_last_R, 0, residuals + frontier_bytes, frontier_bytes));
    require(memcmp(residuals, residuals + frontier_bytes, frontier_bytes) == 0,
            "bitwise predictor residual after the same suffix", config, 1, 0);
    free(residuals);
    ds4_tokens_free(&branch);

    ds4_decode_item items[N];
    int accepted[N][2], kept[N];
    for (int i = 0; i < N; i++) {
        s[i]->glm_mtp_have = 0;
        items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
    }
    wide_scalar_step(ref, items[N - 1].token, true);
    const offer want = offered(ref);
    e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
    wide_batch(e, items, N, accepted, kept, N, config);
    require(kept[N - 1] == 1 && accepted[N - 1][0] == items[N - 1].token &&
            live->glm_mtp_have && want.have && live->glm_mtp_parent == want.parent && live->glm_mtp_draft == want.draft,
            "continuation and proposal after restoring the boundary", config, live->glm_mtp_draft, want.draft);
    wide_near(live->logits, ref->logits, DS4_N_VOCAB, false, config);
    wide_predictor_state(live, ref, frontier, true, config);
}

static void wide_checkpoint_from_pipeline(ds4_dist_session *route, ds4_session *stage, ds4_session *local,
                                          const char *config, char *err, size_t errlen) {
    FILE *fp = tmpfile();
    assert(fp && ds4_dist_session_save_payload(route, stage, fp, err, errlen) == 0);
    const off_t bytes = ftello(fp);
    assert(bytes > 0 && fseeko(fp, 0, SEEK_SET) == 0);
    assert(ds4_session_load_payload(local, fp, (uint64_t)bytes, err, errlen) == 0 && ftello(fp) == bytes);
    same_wide_logits(local->logits, stage->logits, "reassembled target logits", config);
    fclose(fp);
}

static void wide_pipeline_checkpoint(ds4_engine *e, ds4_session *local, ds4_session *stage) {
    const char *config = "checkpoint between a local session and a pipeline head";
    char err[256] = {0};
    const uint32_t rows = (uint32_t)local->checkpoint.len;
    const uint64_t frontier = ds4_qwen4_payload_frontier_bytes(rows, rows - 1u);
    ds4_session_snapshot saved = {0};
    assert(frontier && qwen4_mtp_payload_frontier(local, rows));
    assert(ds4_session_save_snapshot(local, &saved, err, sizeof(err)) == 0 && saved.len > frontier);
    const ds4_session_snapshot legacy = {.ptr = saved.ptr, .len = saved.len - frontier};
    assert(qwen4_mtp_wide_configured(local));
    assert(ds4_session_load_snapshot(stage, &legacy, err, sizeof(err)) == 0);
    assert(stage->qwen4_graph.mtp_prefix_unverified && !stage->qwen4_graph.mtp_prime_last_valid);
    const char *wide = getenv("DS4_QWEN4_BATCH_WIDE16");
    char *saved_wide = wide ? strdup(wide) : NULL;
    assert(!wide || saved_wide);
    assert(qwen4_session_wide_requested());
    assert(setenv("DS4_QWEN4_BATCH_WIDE16", "0", 1) == 0);
    ds4_decode_item legacy_items[] = {{local, ds4_session_argmax(local)}, {stage, ds4_session_argmax(stage)}};
    assert(qwen4_graph_native_session_batch_check(legacy_items, 2, e, false));
    assert(!qwen4_graph_native_session_batch_check(legacy_items, 2, e, true));
    assert((saved_wide ? setenv("DS4_QWEN4_BATCH_WIDE16", saved_wide, 1) : unsetenv("DS4_QWEN4_BATCH_WIDE16")) == 0);
    free(saved_wide);

    ds4_gpu_tensor_free(stage->qwen4_graph.mtp_prime_last_R);
    stage->qwen4_graph.mtp_prime_last_R = NULL;
    const uint64_t limit = ds4_gpu_memory_limit();
    ds4_gpu_set_memory_ceiling(ds4_gpu_current_allocated_size() + 1u);
    assert(!qwen4_gpu_has_room(frontier));
    FILE *cold = fmemopen(saved.ptr, saved.len - 1u, "rb");
    assert(cold && ds4_session_load_payload(stage, cold, saved.len, err, sizeof(err)) != 0);
    fclose(cold);
    cold = fmemopen(saved.ptr, saved.len, "rb");
    assert(cold && ds4_session_load_payload(stage, cold, saved.len, err, sizeof(err)) == 0);
    assert(ftello(cold) == (off_t)saved.len);
    fclose(cold);
    ds4_gpu_set_memory_ceiling(limit);
    assert(stage->qwen4_graph.mtp_prefix_unverified && !stage->qwen4_graph.mtp_prime_last_valid &&
           !stage->qwen4_graph.mtp_prime_last_R);
    same_wide_logits(stage->logits, local->logits, "target logits without room for the predictor", config);
    const int cold_token = ds4_session_argmax(stage);
    const uint32_t end = ds4_model_normal_layer_count() - 1u;
    assert(ds4_session_eval_layer_slice(stage, &cold_token, 1u, rows, 0, end, NULL, NULL, true,
                                        stage->logits, err, sizeof(err)) == 0);
    int cold_drafts[DS4_SPEC_PIPE_MAX_DRAFTS];
    uint32_t cold_count = 1;
    assert(ds4_session_stage_spec_draft(stage, rows, &cold_token, 1u, ds4_session_argmax(stage),
                                        cold_drafts, &cold_count, err, sizeof(err)) == 0);
    assert(cold_count == 0 && stage->qwen4_graph.mtp_pos == rows - 1u);

    assert(ds4_session_load_snapshot(stage, &saved, err, sizeof(err)) == 0);
    assert(ds4_gpu_wait_committed());
    qwen4_graph_mtp_prime_scratch_free(&stage->qwen4_graph);
    ds4_gpu_set_memory_ceiling(ds4_gpu_current_allocated_size() + 1u);
    assert(ds4_qwen4_tp_prepare_restore(stage, err, sizeof(err)) == DS4_TP_STATE_TARGET_ONLY);
    assert(stage->qwen4_graph.mtp_prime_last_valid && !stage->qwen4_graph.mtp_tp_restore_pending &&
           !stage->qwen4_graph.mtp_prime_rows_cap && ds4_session_checkpoint_valid(stage));
    ds4_gpu_set_memory_ceiling(limit);
    assert(ds4_qwen4_tp_prepare_restore(stage, err, sizeof(err)) == 0);
    assert(stage->qwen4_graph.mtp_tp_restore_pending && stage->qwen4_graph.mtp_prime_rows_cap == 1u);
    const bool was_bound = e->tp.bound;
    e->tp.bound = true;
    assert(ds4_session_eval(stage, cold_token, err, sizeof(err)) == 0);
    e->tp.bound = was_bound;
    assert(!stage->qwen4_graph.mtp_tp_restore_pending && stage->qwen4_graph.mtp_prefix_unverified);
    assert(stage->qwen4_graph.mtp_pos == rows - 1u && ds4_session_pos(stage) == (int)rows + 1);

    assert(ds4_session_load_snapshot(stage, &saved, err, sizeof(err)) == 0);
    assert(ds4_qwen4_tp_prepare_restore(stage, err, sizeof(err)) == 0);
    ds4_tokens ext = {0};
    for (int i = 0; i < local->checkpoint.len; i++) ds4_tokens_push(&ext, local->checkpoint.v[i]);
    ds4_tokens_push(&ext, cold_token);
    e->tp.bound = true;
    assert(ds4_session_sync(stage, &ext, err, sizeof(err)) == 0);
    e->tp.bound = was_bound;
    ds4_tokens_free(&ext);
    assert(!stage->qwen4_graph.mtp_tp_restore_pending && !stage->qwen4_graph.mtp_prefix_unverified);
    assert(stage->qwen4_graph.mtp_prime_last_valid && stage->qwen4_graph.mtp_pos == rows &&
           ds4_session_pos(stage) == (int)rows + 1);

    const char *batch = getenv("DS4_QWEN4_SESSION_BATCH");
    char *saved_batch = batch ? strdup(batch) : NULL;
    assert(!batch || saved_batch);
    assert(setenv("DS4_QWEN4_SESSION_BATCH", "0", 1) == 0);
    assert(!qwen4_mtp_wide_configured(local));
    assert((saved_batch ? setenv("DS4_QWEN4_SESSION_BATCH", saved_batch, 1) :
                          unsetenv("DS4_QWEN4_SESSION_BATCH")) == 0);
    free(saved_batch);
    ds4_qwen4_gpu_graph *arena = e->qwen4_shared_workspace;
    const uint32_t cap = arena->cap_tokens;
    arena->cap_tokens = 9;
    assert(!qwen4_mtp_wide_configured(local));
    arena->cap_tokens = cap;
    assert(qwen4_mtp_wide_configured(local));
    local->qwen4_graph.steer_attn_scale = 1.0f;
    assert(!qwen4_mtp_wide_configured(local));
    local->qwen4_graph.steer_attn_scale = 0.0f;
    local->qwen4_graph.steer_ffn_scale = 1.0f;
    assert(!qwen4_mtp_wide_configured(local));
    local->qwen4_graph.steer_ffn_scale = 0.0f;
    assert(qwen4_mtp_wide_configured(local));

    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t addrlen = sizeof(addr);
    assert(fd >= 0 && bind(fd, (struct sockaddr *)&addr, addrlen) == 0 &&
           getsockname(fd, (struct sockaddr *)&addr, &addrlen) == 0 && close(fd) == 0);
    const ds4_dist_options opt = {
        .role = DS4_DISTRIBUTED_COORDINATOR, .listen_host = "127.0.0.1", .listen_port = ntohs(addr.sin_port),
        .layers = {.start = 0, .end = end, .has_output = true, .set = true},
    };
    ds4_dist_session *route = NULL;
    assert(ds4_dist_session_create(&route, e, &opt, stage, stage->ctx_size, err, sizeof(err)) == 0);
    ds4_tokens prompt = {0};
    ds4_tokens_copy(&prompt, &local->checkpoint);
    int reused = 0;
    assert(ds4_dist_session_sync(route, stage, NULL, &prompt, stage->logits, &reused, err, sizeof(err)) == 0);
    assert(stage->qwen4_graph.mtp_pos == 0 && !stage->qwen4_graph.mtp_prime_last_valid);
    wide_checkpoint_from_pipeline(route, stage, local, config, err, sizeof(err));
    assert(local->qwen4_graph.mtp_prefix_unverified && !qwen4_mtp_wide_configured(local));
    const int next = ds4_session_argmax(stage);
    ds4_decode_item items[] = {{local, next}, {stage, next}};
    assert(qwen4_graph_native_session_batch_check(items, 2, e, false));
    assert(!qwen4_graph_native_session_batch_check(items, 2, e, true));
    wide_scalar_step(local, next, true);
    assert(!local->glm_mtp_have && local->qwen4_graph.mtp_pos == 0);
    assert(ds4_session_eval_layer_slice(stage, &next, 1u, rows, 0, end, NULL, NULL, true,
                                        stage->logits, err, sizeof(err)) == 0);
    wide_near(stage->logits, local->logits, DS4_N_VOCAB, false, config);
    ds4_tokens_free(&prompt);

    const uint64_t actual[] = {legacy.len + 1u, saved.len - 1u, legacy.len, saved.len};
    const uint64_t declared[] = {legacy.len + 1u, saved.len, legacy.len, saved.len};
    for (uint32_t i = 0; i < 4u; i++) {
        FILE *fp = fmemopen(saved.ptr, actual[i], "rb");
        assert(fp);
        const int rc = ds4_dist_session_load_payload(route, stage, fp, declared[i], err, sizeof(err));
        assert((rc == 0) == (i >= 2u));
        if (rc == 0) {
            assert(ftello(fp) == (off_t)declared[i]);
            assert(stage->qwen4_graph.mtp_pos == rows - 1u);
            assert(stage->qwen4_graph.mtp_prime_last_valid == (i == 3u));
            assert(stage->qwen4_graph.mtp_prefix_unverified == (i == 2u));
        }
        fclose(fp);
    }
    assert(local->qwen4_graph.mtp_prefix_unverified);
    assert(ds4_session_load_snapshot(local, &saved, err, sizeof(err)) == 0);
    assert(qwen4_mtp_wide_configured(local));
    same_wide_logits(stage->logits, local->logits, "transported target logits", config);
    ds4_session_snapshot_free(&saved);

    const int token = (ds4_session_argmax(stage) + 1) % (int)DS4_N_VOCAB;
    wide_scalar_step(local, token, true);
    assert(ds4_session_eval_layer_slice(stage, &token, 1u, rows, 0, end, NULL, NULL, true,
                                        stage->logits, err, sizeof(err)) == 0);
    wide_near(stage->logits, local->logits, DS4_N_VOCAB, false, config);
    const int parent = ds4_session_argmax(stage);
    int drafts[DS4_SPEC_PIPE_MAX_DRAFTS];
    uint32_t n_drafts = 0;
    assert(ds4_session_stage_spec_draft(stage, rows, &token, 1u, parent, drafts, &n_drafts, err, sizeof(err)) == 0);
    const offer want = offered(local);
    assert(n_drafts && want.have && want.parent == parent && drafts[0] == want.draft);
    wide_predictor got = wide_read_predictor(stage, 0, rows + 1u);
    wide_predictor expected = wide_read_predictor(local, 0, rows + 1u);
    wide_compare_predictor(&got, &expected, rows - 1u, config);
    wide_free_predictor(&got);
    wide_free_predictor(&expected);

    wide_checkpoint_from_pipeline(route, stage, local, config, err, sizeof(err));
    assert(local->qwen4_graph.mtp_pos == rows && qwen4_mtp_payload_frontier(local, rows + 1u));
    assert(qwen4_mtp_wide_configured(local));

    ds4_tokens_copy(&prompt, &stage->checkpoint);
    token_vec_push(&prompt, ds4_session_argmax(stage));
    assert(ds4_dist_session_sync(route, stage, &stage->checkpoint, &prompt, stage->logits, &reused, err, sizeof(err)) == 0);
    wide_checkpoint_from_pipeline(route, stage, local, config, err, sizeof(err));
    assert(local->qwen4_graph.mtp_prefix_unverified && !qwen4_mtp_wide_configured(local));
    assert(!qwen4_mtp_payload_frontier(local, (uint32_t)prompt.len));
    ds4_tokens_free(&prompt);
    ds4_dist_session_free(route);
}

static void wide_legacy_narrow(ds4_engine *e, wide_member *members) {
    char err[256] = {0};
    ds4_session *s[2] = {0};
    ds4_decode_item items[2];
    int accepted[2][2], kept[2];
    assert(setenv("DS4_QWEN4_NO_BATCH_DRAFT", "1", 1) == 0);
    for (int i = 0; i < 2; i++) assert(ds4_session_create(&s[i], e, WIDE_CTX) == 0);
    const char *saved_wide_env = getenv("DS4_QWEN4_BATCH_WIDE16");
    char *saved_wide = saved_wide_env ? strdup(saved_wide_env) : NULL;
    assert(!saved_wide_env || saved_wide);
    for (int mode = 0; mode < 2; mode++) {
        const char *config = mode ? "legacy narrow with prime off" : "legacy narrow with wide off";
        assert(setenv("DS4_QWEN4_BATCH_WIDE16", mode ? "1" : "0", 1) == 0);
        assert((mode ? setenv("DS4_QWEN4_MTP_PRIME", "0", 1) : unsetenv("DS4_QWEN4_MTP_PRIME")) == 0);
        for (int i = 0; i < 2; i++) {
            ds4_session_invalidate(s[i]);
            assert(ds4_session_sync(s[i], &members[i].prompt, err, sizeof(err)) == 0);
            if (!mode && i == 0) {
                qwen4_prefill_snap_save(&s[0]->qwen4_graph, s[0]->logits, s[0]->qwen4_graph.pos, NULL, 0);
                assert(ds4_session_restore_prefill_snapshot(s[0], (int)s[0]->qwen4_graph.pos) == 0);
                assert(!s[0]->qwen4_graph.mtp_prefix_unverified);
            }
            assert(ds4_session_eval(s[i], ds4_session_argmax(s[i]), err, sizeof(err)) == 0);
            assert(s[i]->qwen4_graph.mtp_pos + 1u < s[i]->qwen4_graph.pos);
            items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
        }
        wide_batch(e, items, 2, accepted, kept, 2, config);
        for (int i = 0; i < 2; i++) {
            const int tokens[2] = {items[i].token, -1};
            require(kept[i] == 1, "the legacy narrow cycle's kept tokens", config, kept[i], 1);
            same_ints(accepted[i], 2, tokens, 2, "the legacy narrow output", config);
        }
    }
    for (int i = 0; i < 2; i++) ds4_session_free(s[i]);
    assert((saved_wide ? setenv("DS4_QWEN4_BATCH_WIDE16", saved_wide, 1) : unsetenv("DS4_QWEN4_BATCH_WIDE16")) == 0 &&
           unsetenv("DS4_QWEN4_MTP_PRIME") == 0 && unsetenv("DS4_QWEN4_NO_BATCH_DRAFT") == 0);
    free(saved_wide);
}

static void wide_runtime(ds4_engine *e, wide_member *members) {
    enum { N = WIDE_RUNTIME_MEMBERS, PROBES = WIDE_REWIND_PROBES };
    const char *gpu_argmax = getenv("DS4_QWEN4_MTP_GPU_ARGMAX");
    const bool mapping = e->weights.output->type == DS4_TENSOR_Q8_0 && (!gpu_argmax || strcmp(gpu_argmax, "0") != 0);
    const int mapped = mapping ? (int)DS4_N_VOCAB - 1 : -1;
    char path[] = "/tmp/ds4-qwen4-draft-XXXXXX", err[256] = {0};
    const ds4_draft_head *head = &e->qwen4_draft.gathered;
    const ds4_gpu_tensor *rows = NULL, *ids_gpu = NULL;
    if (mapping) {
        const int fd = mkstemp(path);
        assert(fd >= 0);
        FILE *ids = fdopen(fd, "w");
        assert(ids && fprintf(ids, "%d\n", mapped) > 0 && fclose(ids) == 0);
        assert(setenv("DS4_DRAFT_VOCAB", path, 1) == 0 && setenv("DS4_DRAFT_VOCAB_Q4", "1", 1) == 0);
        assert(ds4_gpu_wait_committed());
        ds4_draft_head_free(&e->qwen4_draft.gathered);
        atomic_store(&e->qwen4_draft.gathered_ready, false);
        ds4_session *trigger = NULL;
        const bool shared = e->share_session_prefill_workspace;
        e->share_session_prefill_workspace = false;
        assert(ds4_session_create(&trigger, e, WIDE_CTX) == 0);
        e->share_session_prefill_workspace = shared;
        assert(trigger->qwen4_graph.owns_scratch);
        assert(ds4_session_sync(trigger, &members[N - 1].prompt, err, sizeof(err)) == 0 && ds4_gpu_wait_committed());
        wide_scalar_step(trigger, ds4_session_argmax(trigger), true);
        const offer got = offered(trigger);
        require(got.have && got.draft == mapped, "the engine head populated by solo drafting", "mapped draft head",
                got.draft, mapped);
        assert(atomic_load(&e->qwen4_draft.gathered_ready) && head->rows && head->ids_gpu);
        rows = head->rows;
        ids_gpu = head->ids_gpu;
        ds4_session_free(trigger);
        assert(unlink(path) == 0);
    }
    ds4_session *s[N] = {0}, *scalar[PROBES] = {0};
    for (int i = 0; i < N; i++) {
        assert(ds4_session_create(&s[i], e, WIDE_CTX) == 0);
        assert(ds4_session_sync(s[i], &members[i].prompt, err, sizeof(err)) == 0 && ds4_gpu_wait_committed());
        assert(s[i]->qwen4_graph.mtp_prime_last_valid && s[i]->qwen4_graph.mtp_pos + 1u == s[i]->qwen4_graph.pos);
    }
    for (int i = 0; i < PROBES; i++) assert(ds4_session_create(&scalar[i], e, WIDE_CTX) == 0);
    wide_runtime_batch(e, s, scalar, members, mapped);
    if (mapping) {
        require(head->rows == rows, "reused GPU weight rows after wide drafting", "mapped draft head",
                (uintptr_t)head->rows, (uintptr_t)rows);
        require(head->ids_gpu == ids_gpu, "reused GPU token map after wide drafting", "mapped draft head",
                (uintptr_t)head->ids_gpu, (uintptr_t)ids_gpu);
    }
    ds4_session_invalidate(scalar[2]);
    wide_changed_parent(e, s, scalar[2], &members[N - 1].prompt, mapped);
    wide_runtime_rewind(e, s, scalar, members, mapped);
    wide_checkpoint(e, s, scalar[2], &members[N - 1].prompt);
    wide_pipeline_checkpoint(e, s[N - 1], scalar[2]);
    for (int i = 0; i < PROBES; i++) ds4_session_free(scalar[i]);
    for (int i = 0; i < N; i++) ds4_session_free(s[i]);
    printf("Qwen3.8 native speculative batch: scalar predictor state, %s drafts, rewind logits and continuation\n",
           mapping ? "mapped" : "full-vocabulary");
}

static void wide_window_handoff(ds4_engine *e) {
    enum { N = WIDE_RUNTIME_MEMBERS };
    const char *config = "public speculative window into a native batch";
    char err[256] = {0};
    assert(ds4_spec_window_rows() == 3u && qwen4_session_wide_requested());
    e->share_session_prefill_workspace = true;
    ds4_tokens prompt = {0};
    ds4_tokenize_text(e, "The next numbers in order are one, two, three,", &prompt);
    ds4_session *s[N] = {0}, *ref = NULL;
    for (int i = 0; i < N; i++) {
        assert(ds4_session_create(&s[i], e, WIDE_CTX) == 0);
        assert(ds4_session_sync(s[i], &prompt, err, sizeof(err)) == 0);
    }
    ds4_session *live = s[N - 1];
    int solo[3];
    int token = ds4_session_argmax(live);
    assert(ds4_session_eval_speculative_argmax(live, token, 3, -1, solo, 3, err, sizeof(err)) == 1);
    require(live->spec_window.n > 0, "a genuine window offer", config, live->spec_window.n, 1);
    token = ds4_session_argmax(live);
    const int n = ds4_session_eval_speculative_argmax(live, token, 3, -1, solo, 3, err, sizeof(err));
    require(n >= 1 && live->spec_window.cycles > 0 && live->spec_window.drafted > 0 &&
            live->qwen4_device_logits_valid, "an actual window verify and deferred logits", config,
            live->spec_window.cycles, 1);
    require(live->spec_window.n > 0 && live->spec_window.parent == ds4_session_argmax(live),
            "a pending window offer at handoff", config, live->spec_window.n, 1);
    const uint32_t from = (uint32_t)live->checkpoint.len - 1u;
    const ds4_qwen4_gpu_graph *g = &live->qwen4_graph;
    require(g->mtp_prime_last_valid && g->mtp_prime_last_pos == from &&
            g->mtp_prime_last_token == live->spec_window.parent && g->mtp_pos == from + 1u,
            "the window's retained frontier and conditioning token", config, g->mtp_prime_last_token,
            live->spec_window.parent);
    ds4_tokens history = {0};
    ds4_tokens_copy(&history, &live->checkpoint);
    assert(ds4_session_create(&ref, e, WIDE_CTX) == 0);
    wide_replay_history(ref, &prompt, &history);
    ds4_tokens_free(&history);

    ds4_decode_item items[N];
    int accepted[N][2], kept[N];
    for (int i = 0; i < N; i++) items[i] = (ds4_decode_item){s[i], ds4_session_argmax(s[i])};
    token = items[N - 1].token;
    require(token == ds4_session_argmax(ref), "window's next token against cold replay", config,
            token, ds4_session_argmax(ref));
    token = token == prompt.v[0] ? (token + 1) % (int)DS4_N_VOCAB : prompt.v[0];
    items[N - 1].token = token;
    wide_scalar_step(ref, token, true);
    require(ref->spec_window.n == 1u, "one scalar window offer", config, ref->spec_window.n, 1);
    wide_batch(e, items, N, accepted, kept, N, config);
    const int tokens[2] = {token, -1};
    require(kept[N - 1] == 1 && !live->qwen4_device_logits_valid,
            "one kept token and retired device logits", config, kept[N - 1], 1);
    require(live->spec_window.n == 0, "retired window offer", config, live->spec_window.n, 0);
    same_ints(accepted[N - 1], 2, tokens, 2, "window continuation", config);
    same_ints(live->checkpoint.v, live->checkpoint.len, ref->checkpoint.v, ref->checkpoint.len,
              "window history", config);
    wide_near(live->logits, ref->logits, DS4_N_VOCAB, false, config);
    const offer got = offered(live);
    require(got.have && got.parent == ref->spec_window.parent && got.draft == ref->spec_window.drafts[0],
            "native draft against a cold window", config, got.draft, ref->spec_window.drafts[0]);
    wide_predictor_state(live, ref, from, false, config);
    ds4_session_free(ref);
    for (int i = 0; i < N; i++) ds4_session_free(s[i]);
    ds4_tokens_free(&prompt);
    puts("Qwen3.8 speculative window into native batch: verify, predictor and continuation match cold replay");
}

static void run_wide_spec(ds4_engine *e) {
    wide_member members[WIDE_MEMBERS] = {0};
    e->share_session_prefill_workspace = true;
    assert(unsetenv("DS4_QWEN4_SPEC_FORCE_ACCEPT") == 0);
    assert(setenv("DS4_DRAFT_VOCAB", "0", 1) == 0 && unsetenv("DS4_QWEN4_MTP_DRAFT_VOCAB") == 0 &&
           setenv("DS4_QWEN4_MTP_Q8_DRAFT_HEAD", "1", 1) == 0 && unsetenv("DS4_QWEN4_MTP_DRAFT_ROWS") == 0);
    assert(ds4_gpu_wait_committed());
    ds4_draft_head_free(&e->qwen4_draft.gathered);
    atomic_store(&e->qwen4_draft.gathered_ready, false);
    for (int i = 0; i < WIDE_MEMBERS; i++) {
        char text[64];
        snprintf(text, sizeof(text), "Member %02d:%s", i, i % 2 ? " the next number is" : " One plus");
        ds4_tokenize_text(e, text, &members[i].prompt);
    }
    for (int i = 0; i < WIDE_MEMBERS; i += 2) run_wide_group(e, members, i, 2);
    run_wide_group(e, members, 0, WIDE_MEMBERS);
    wide_runtime(e, members);
    wide_legacy_narrow(e, members);
    for (int i = 0; i < WIDE_MEMBERS; i++) {
        for (int step = 0; step < WIDE_STEPS; step++) free(members[i].rows[step]);
        for (int step = 0; step < WIDE_STEPS - 1; step++) wide_free_predictor(&members[i].predictor[step]);
        ds4_tokens_free(&members[i].prompt);
    }
    puts("Qwen3.8 native speculative batch: 16 members, 32 packed rows, next drafts, 24 reordered ragged rows and "
         "continuation match the two-member controls");
}

static int next_token(ds4_session *s, bool sampled, uint64_t *rng) {
    return sampled ? ds4_session_sample(s, sample_temperature, sample_top_k, sample_top_p, 0.0f, rng)
                   : ds4_session_argmax(s);
}

static void rewind_back(ds4_session *s, run_record *r, bool sampled) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    rewind_record *b = &r->back;
    b->valid = g->snap0_valid;
    b->gpu = g->snap0_logits_gpu;
    b->pos = g->snap0_pos;
    if (!b->valid) return;
    b->outcome = ds4_session_rewind(s, (int)b->pos);
    b->rewound = s->qwen4_rewound;
    if (b->outcome != DS4_REWIND_KEPT || b->rewound || !s->checkpoint_valid) return;
    assert(ds4_session_materialize_logits(s));
    b->hash = logits_hash(s->logits, DS4_N_VOCAB);
    b->argmax = ds4_session_argmax(s);
    uint64_t rng = sample_seed + 1u;
    char err[256] = {0};
    int token = next_token(s, sampled, &rng);
    while (b->n_cont < REWIND_TOKENS) {
        int accepted[3];
        const int n = sampled
            ? ds4_session_eval_speculative(s, token, 3, -1, sample_temperature, sample_top_k, sample_top_p, 0.0f, &rng,
                                           accepted, 3, err, sizeof(err))
            : ds4_session_eval_speculative_argmax(s, token, 3, -1, accepted, 3, err, sizeof(err));
        if (n < 1 || accepted[0] != token) {
            fprintf(stderr, "test_qwen4_round: the cycle after the rewind to %u failed: %s\n", b->pos, err);
            exit(1);
        }
        for (int i = 0; i < n; i++) b->cont[b->n_cont++] = accepted[i];
        token = next_token(s, sampled, &rng);
    }
}

static void same_rewind(const run_record *off, const run_record *on, const char *config, bool greedy) {
    const rewind_record *a = &off->back, *b = &on->back;
    require(a->valid && b->valid, "a start snapshot at the end of the run (off, on)", config, a->valid, b->valid);
    require(a->pos == b->pos, "the start snapshot's position (off against on)", config, a->pos, b->pos);
    require(a->outcome == DS4_REWIND_KEPT && !a->rewound, "the rewind to the snapshot with the round off kept its "
            "state (outcome against kept)", config, (uint64_t)a->outcome + (a->rewound ? 10u : 0u), DS4_REWIND_KEPT);
    require(b->outcome == DS4_REWIND_KEPT && !b->rewound, "the rewind to the snapshot with the round on kept its "
            "state (outcome against kept)", config, (uint64_t)b->outcome + (b->rewound ? 10u : 0u), DS4_REWIND_KEPT);
    require(a->hash == b->hash, "the logits put back at the snapshot (hash off against on)", config, a->hash, b->hash);
    same_ints(a->cont, REWIND_TOKENS, b->cont, REWIND_TOKENS, "the tokens after the rewind (off against on)", config);
    if (!greedy) return;
    const uint32_t at = b->pos - on->prompt_len, kept = on->n_tokens - at;
    require(b->pos >= on->prompt_len && at < on->n_tokens, "the snapshot inside the run's tokens (position against "
            "the run's end)", config, b->pos, on->prompt_len + on->n_tokens);
    require(b->argmax == on->tokens[at], "the argmax of the logits put back (against the token the run took there)",
            config, (uint64_t)b->argmax, (uint64_t)on->tokens[at]);
    same_ints(b->cont, kept < REWIND_TOKENS ? kept : REWIND_TOKENS, on->tokens + at,
              kept < REWIND_TOKENS ? kept : REWIND_TOKENS, "the tokens after the rewind (against the run's own)", config);
}

static void run_greedy_exact(ds4_engine *e, const ds4_tokens *prompt, int round, run_record *r) {
    free(r->hashes);
    memset(r, 0, sizeof(*r));
    round_switch(round);
    const bool exact = e->dspark_exact_sampling;
    e->dspark_exact_sampling = true;
    ds4_session *s = NULL;
    char err[256] = {0};
    assert(ds4_session_create(&s, e, 4096) == 0);
    assert(ds4_session_sync(s, prompt, err, sizeof(err)) == 0);
    ds4_session_set_greedy_request(s, false);
    r->prompt_len = (uint32_t)prompt->len;
    int token = ds4_session_argmax(s);
    while (r->n_tokens < REWIND_RUN_TOKENS && r->cycles < MAX_CYCLES) {
        int accepted[3];
        const int n = ds4_session_eval_speculative_argmax(s, token, 3, -1, accepted, 3, err, sizeof(err));
        if (n < 1 || accepted[0] != token) {
            fprintf(stderr, "test_qwen4_round: greedy cycle %u under exact sampling with the round %s failed: %s\n",
                    r->cycles, round ? "on" : "off", err);
            exit(1);
        }
        r->counts[r->cycles++] = n;
        for (int i = 0; i < n; i++) r->tokens[r->n_tokens++] = accepted[i];
        token = ds4_session_argmax(s);
    }
    record_session(s, r);
    rewind_back(s, r, false);
    ds4_session_free(s);
    e->dspark_exact_sampling = exact;
}

static void run_sampled(ds4_engine *e, const ds4_tokens *prompt, int round, run_record *r) {
    free(r->hashes);
    memset(r, 0, sizeof(*r));
    round_switch(round);
    const bool exact = e->dspark_exact_sampling;
    e->dspark_exact_sampling = true;
    ds4_session *s = NULL;
    char err[256] = {0};
    assert(ds4_session_create(&s, e, 4096) == 0);
    assert(ds4_session_sync(s, prompt, err, sizeof(err)) == 0);
    ds4_session_set_greedy_request(s, false);
    r->prompt_len = (uint32_t)prompt->len;
    uint64_t rng = sample_seed;
    int token = ds4_session_sample(s, sample_temperature, sample_top_k, sample_top_p, 0.0f, &rng);
    while (r->n_tokens < WANT_TOKENS && r->cycles < MAX_CYCLES) {
        int accepted[3];
        const int n = ds4_session_eval_speculative(s, token, 3, -1, sample_temperature, sample_top_k, sample_top_p,
                                                   0.0f, &rng, accepted, 3, err, sizeof(err));
        if (n < 1 || accepted[0] != token) {
            fprintf(stderr, "test_qwen4_round: sampled cycle %u with the round %s failed: %s\n", r->cycles,
                    round ? "on" : "off", err);
            exit(1);
        }
        r->counts[r->cycles++] = n;
        for (int i = 0; i < n; i++) r->tokens[r->n_tokens++] = accepted[i];
        token = ds4_session_sample(s, sample_temperature, sample_top_k, sample_top_p, 0.0f, &rng);
    }
    record_session(s, r);
    rewind_back(s, r, true);
    ds4_session_free(s);
    e->dspark_exact_sampling = exact;
}

static const char *round_declines(ds4_engine *e, const ds4_tokens *prompt) {
    ds4_session *s = NULL;
    char err[256] = {0};
    assert(ds4_session_create(&s, e, 4096) == 0);
    assert(ds4_session_sync(s, prompt, err, sizeof(err)) == 0);
    round_switch(1);
    const char *why = qwen4_round_wanted(s) ? NULL : qwen4_round_declines(s);
    ds4_session_free(s);
    return why;
}

static void pricing_arm(ds4_engine *e) {
    const char *config = "the n-gram table's price";
    const int ctx = 262144;
    const uint64_t table = qwen4_family_gpu_table_bytes(e);
    if (!qwen4_ngram_gpu_table(e)) {
        printf("Qwen3.8 GPU round, %s: this machine does not keep the table resident (priced %" PRIu64 " bytes); "
               "the guard's edge was not run\n", config, table);
        return;
    }
    require(table == qwen4_ngram_map_bytes(e->model.ngram_tensor),
            "the table the guard prices where the round keeps it (against the page-rounded table)", config, table,
            qwen4_ngram_map_bytes(e->model.ngram_tensor));
    const int hint = e->placement_session_count_hint;
    const uint64_t companions = e->companion_bytes, draft = e->draft_bytes, launch = e->launch_session_bytes;
    const uint32_t draft_cap = e->spec_draft_capacity, refused_n = e->gpu_table_refused_sessions;
    const bool refused = e->gpu_table_refused;
    const ds4_engine_options none = {0};
    ds4_startup_memory three, bare;
    e->gpu_table_refused = false;
    e->placement_session_count_hint = 3;
    ds4_engine_startup_memory(e, ctx, &three);
    require(three.gpu_table_bytes == table && three.resident_model_bytes > table,
            "the table inside the resident model (the table against the priced)", config, table, three.gpu_table_bytes);
    const uint64_t room = ds4_gpu_resident_limit();
    if (three.total > room) {
        printf("Qwen3.8 GPU round, %s: three sessions and the table (%.2f GiB) pass what this GPU may hold (%.2f "
               "GiB); the guard's edge was not run\n", config, (double)three.total / 1073741824.0,
               (double)room / 1073741824.0);
        e->placement_session_count_hint = hint;
        e->gpu_table_refused = refused;
        return;
    }
    assert(ds4_engine_memory_admit(e, ctx, &none, three.total));
    require(!e->gpu_table_refused && e->placement_session_count_hint == 3,
            "three sessions beside the table at a ceiling of their sum (the sessions against three)", config,
            (uint64_t)e->placement_session_count_hint + (e->gpu_table_refused ? 100u : 0u), 3);
    const uint64_t seated = three.kv_bytes + three.mem.scratch_bytes + three.more_sessions_bytes;
    require(seated > 0 && e->launch_session_bytes == seated,
            "the launch's session bytes the keep check reserves (against three sessions' cache and buffers)", config,
            e->launch_session_bytes, seated);
    e->gpu_table_refused = true;
    ds4_engine_startup_memory(e, ctx, &bare);
    require(bare.gpu_table_bytes == 0 && bare.total == three.total - table,
            "the launch with the table left out (against the same launch less the table)", config, bare.total,
            three.total - table);
    e->gpu_table_refused = false;
    e->placement_session_count_hint = 3;
    assert(ds4_engine_memory_admit(e, ctx, &none, three.total - 1u));
    require(e->gpu_table_refused && e->gpu_table_refused_sessions == 3 && e->placement_session_count_hint == 3,
            "one byte short of three sessions and the table: the table left out, the sessions kept (sessions "
            "against three)", config, (uint64_t)e->placement_session_count_hint + (e->gpu_table_refused ? 0u : 100u),
            3);
    require(e->launch_session_bytes == bare.kv_bytes + bare.mem.scratch_bytes + bare.more_sessions_bytes,
            "the launch's session bytes with the table left out (against three sessions')", config,
            e->launch_session_bytes, bare.kv_bytes + bare.mem.scratch_bytes + bare.more_sessions_bytes);
    printf("Qwen3.8 GPU round, %s: %.2f GiB counted in the resident model; three sessions at %.2f GiB keep it, one "
           "byte less leaves it out and keeps the three sessions\n", config, (double)table / 1073741824.0,
           (double)three.total / 1073741824.0);
    e->placement_session_count_hint = hint;
    e->companion_bytes = companions;
    e->draft_bytes = draft;
    e->launch_session_bytes = launch;
    e->spec_draft_capacity = draft_cap;
    e->gpu_table_refused = refused;
    e->gpu_table_refused_sessions = refused_n;
}

static void check_cold_batch_room(ds4_engine *e) {
    const bool share = e->share_session_prefill_workspace;
    e->share_session_prefill_workspace = true;
    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(e, NULL, "Reply with a short greeting.", DS4_THINK_NONE, &prompt);
    assert(prompt.len > 2);
    const uint64_t limit = ds4_gpu_memory_limit();
    char err[256] = {0};
    ds4_session *short_session = NULL;
    assert(ds4_session_create(&short_session, e, WIDE_CTX) == 0 && ds4_gpu_wait_committed());
    const ds4_qwen4_gpu_graph *short_graph = &short_session->qwen4_graph;
    const uint64_t short_bytes = qwen4_graph_mtp_prime_one_bytes(short_graph) + qwen4_mtp_frontier_bytes();
    ds4_gpu_set_memory_ceiling(ds4_gpu_current_allocated_size() + short_bytes - 1u);
    prompt.len = 2;
    assert(ds4_session_sync(short_session, &prompt, err, sizeof(err)) == 0);
    assert(ds4_session_checkpoint_valid(short_session) && ds4_session_pos(short_session) == prompt.len);
    assert(short_graph->mtp_prefix_unverified && !short_graph->mtp_prime_rows_cap &&
           !short_graph->mtp_prime_last_R && !short_graph->mtp_prime_last_valid);
    ds4_gpu_set_memory_ceiling(limit);
    const int next = ds4_session_argmax(short_session);
    assert(next >= 0 && ds4_session_eval(short_session, next, err, sizeof(err)) == 0);
    ds4_session_free(short_session);
    prompt.len = 1;
    ds4_decode_item items[WIDE_MEMBERS];
    ds4_session *sessions[WIDE_MEMBERS] = {0};
    int accepted[WIDE_MEMBERS][2], kept[WIDE_MEMBERS];
    for (int i = 0; i < WIDE_MEMBERS; i++) {
        assert(ds4_session_create(&sessions[i], e, WIDE_CTX) == 0);
        assert(ds4_session_sync(sessions[i], &prompt, err, sizeof(err)) == 0);
        items[i] = (ds4_decode_item){ .session = sessions[i], .token = ds4_session_argmax(sessions[i]) };
        assert(qwen4_graph_mtp_has_frontier(&sessions[i]->qwen4_graph, 1u));
        assert(!sessions[i]->qwen4_graph.mtp_prime_rows_cap && !sessions[i]->qwen4_verify_logits);
    }
    assert(ds4_gpu_wait_committed());
    ds4_qwen4_gpu_graph *arena = e->qwen4_shared_workspace;
    assert(arena && !arena->batch_logits && !arena->batch_head_x);
    ds4_gpu_set_memory_ceiling(ds4_gpu_current_allocated_size() + 1u);
    assert(ds4_sessions_eval_batch_rows(items, WIDE_MEMBERS, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
    assert(qwen4_family_batch_spec_argmax(items, WIDE_MEMBERS, e, &accepted[0][0], 2, kept,
                                       err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
    assert(!arena->batch_logits && !arena->batch_head_x && !arena->batch_gdn_rows &&
           !arena->batch_attn_rows && !arena->batch_attn_part);
    for (int i = 0; i < WIDE_MEMBERS; i++)
        assert(ds4_session_checkpoint_valid(sessions[i]) && ds4_session_pos(sessions[i]) == prompt.len);
    const uint64_t prime = qwen4_graph_mtp_prime_one_bytes(&sessions[0]->qwen4_graph);
    const uint64_t live = ds4_gpu_current_allocated_size();
    for (unsigned speculative = 0; speculative < 2u; speculative++) {
        uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS], need = WIDE_MEMBERS * prime;
        qwen4_native_session_batch_scratch_sizes(sessions[0], WIDE_MEMBERS, speculative != 0, sizes);
        for (size_t i = 0; i < QWEN4_BATCH_SCRATCH_SLOTS; i++) need += sizes[i];
        const bool exact = e->dspark_exact_sampling;
        if (speculative) {
            wide_offer(sessions[0], items[0].token, items[0].token);
            ds4_session_set_greedy_request(sessions[0], false);
            e->dspark_exact_sampling = true;
            need += 2u * qwen4_mtp_frontier_bytes() + qwen4_batch_missing_snap0_bytes(&sessions[0]->qwen4_graph);
        }
        ds4_gpu_set_memory_ceiling(live + need - 1u);
        const int rc = speculative
            ? qwen4_family_batch_spec_argmax(items, WIDE_MEMBERS, e, &accepted[0][0], 2, kept, err, sizeof(err))
            : ds4_sessions_eval_batch_rows(items, WIDE_MEMBERS, err, sizeof(err));
        assert(rc == DS4_BATCH_ROWS_REFUSED);
        assert(!arena->batch_logits && !arena->batch_head_x && !arena->batch_gdn_rows &&
               !arena->batch_attn_rows && !arena->batch_attn_part);
        assert(!sessions[0]->qwen4_graph.snap0_ple_hist && !sessions[0]->qwen4_graph.mtp_rewind_R[1]);
        if (speculative) assert(sessions[0]->glm_mtp_have && sessions[0]->glm_mtp_draft == items[0].token);
        e->dspark_exact_sampling = exact;
    }
    for (int i = 0; i < WIDE_MEMBERS; i++) {
        ds4_session *s = sessions[i];
        assert(ds4_session_checkpoint_valid(s) && ds4_session_pos(s) == prompt.len);
        assert(!s->qwen4_graph.mtp_prime_rows_cap && !s->qwen4_graph.mtp_rewind_R[0] && !s->qwen4_verify_logits);
    }
    ds4_gpu_set_memory_ceiling(ds4_gpu_current_allocated_size() + 1u);
    assert(!qwen4_mtp_wide_prepare(sessions[0], 2u));
    assert(sessions[0]->qwen4_graph.mtp_wide_memory_refused && !sessions[0]->qwen4_graph.mtp_rewind_R[0]);
    assert(ds4_sessions_eval_batch(items, WIDE_MEMBERS, err, sizeof(err)) == 0);
    ds4_gpu_set_memory_ceiling(limit);
    for (int i = 0; i < WIDE_MEMBERS; i++) {
        assert(ds4_session_checkpoint_valid(sessions[i]) && ds4_session_pos(sessions[i]) == prompt.len + 1);
        assert(ds4_session_tokens(sessions[i])->v[prompt.len] == items[i].token);
        ds4_session_free(sessions[i]);
    }
    ds4_tokens_free(&prompt);
    e->share_session_prefill_workspace = share;
    puts("Qwen3.8: cold prefill kept target state; combined native reservations refused before advancing");
}

static void batch_ngram_gpu_arm(ds4_engine *e, const ds4_tokens *prompt) {
    const char *config = "batched GPU n-gram gather";
    if (!qwen4_ngram_gpu_table(e)) {
        printf("Qwen3.8 %s: this machine does not keep the table resident; skipped\n", config);
        return;
    }
    const bool saved_share = e->share_session_prefill_workspace;
    const bool saved_refused = e->gpu_table_refused;
    const uint32_t saved_width = e->qwen4_batch_width;
    e->share_session_prefill_workspace = true;
    char err[256] = {0};
    const uint32_t V = DS4_N_VOCAB;
    enum { PLAIN_N = 4, PLAIN_STEPS = 3, SPEC_N = 2, SPEC_STEPS = 4 };
    float *plain_ref = xmalloc((size_t)PLAIN_N * V * sizeof(float));
    int plain_tok_ref[PLAIN_N * PLAIN_STEPS];
    for (int mode = 0; mode < 3; mode++) {
        if (mode == 0) setenv("DS4_QWEN4_BATCH_NGRAM_GPU", "0", 1);
        else unsetenv("DS4_QWEN4_BATCH_NGRAM_GPU");
        g_qwen4_batch_ngram_gpu = -1;
        e->gpu_table_refused = mode == 2;
        e->qwen4_batch_width = 0;
        ds4_session *s[PLAIN_N] = {0};
        ds4_decode_item items[PLAIN_N];
        for (int i = 0; i < PLAIN_N; i++) {
            ds4_tokens p = *prompt;
            assert(p.len > PLAIN_N);
            p.len -= i;
            assert(ds4_session_create(&s[i], e, 4096) == 0);
            assert(ds4_session_sync(s[i], &p, err, sizeof(err)) == 0);
            items[i] = (ds4_decode_item){ .session = s[i], .token = ds4_session_argmax(s[i]) };
        }
        const uint64_t calls0 = g_qwen4_batch_ngram_gpu_calls;
        for (int step = 0; step < PLAIN_STEPS; step++) {
            assert(ds4_sessions_eval_batch_rows(items, PLAIN_N, err, sizeof(err)) == 0);
            for (int i = 0; i < PLAIN_N; i++) {
                const int tok = ds4_session_argmax(s[i]);
                if (mode == 0) plain_tok_ref[step * PLAIN_N + i] = tok;
                else require(tok == plain_tok_ref[step * PLAIN_N + i], "plain batch token (CPU vs GPU n-gram)",
                             config, (uint64_t)(uint32_t)tok, (uint64_t)(uint32_t)plain_tok_ref[step * PLAIN_N + i]);
                items[i].token = tok;
            }
        }
        const uint64_t delta = g_qwen4_batch_ngram_gpu_calls - calls0;
        const uint64_t want_calls = mode == 1 ? PLAIN_STEPS : 0u;
        require(delta == want_calls, "plain batch GPU n-gram gather count", config, delta, want_calls);
        for (int i = 0; i < PLAIN_N; i++) {
            if (mode == 0) memcpy(plain_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float));
            else assert(memcmp(plain_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float)) == 0);
            ds4_session_free(s[i]);
        }
    }
    free(plain_ref);

    float *spec_ref = xmalloc((size_t)SPEC_N * V * sizeof(float));
    int spec_tok_ref[SPEC_N * SPEC_STEPS * DS4_BATCH_SPEC_MAX_TOKENS];
    int spec_n_ref[SPEC_N * SPEC_STEPS];
    e->gpu_table_refused = false;
    round_switch(1);
    for (int mode = 0; mode < 2; mode++) {
        if (mode == 0) setenv("DS4_QWEN4_BATCH_NGRAM_GPU", "0", 1);
        else unsetenv("DS4_QWEN4_BATCH_NGRAM_GPU");
        g_qwen4_batch_ngram_gpu = -1;
        e->qwen4_batch_width = 0;
        ds4_session *s[SPEC_N] = {0};
        ds4_decode_item items[SPEC_N];
        for (int i = 0; i < SPEC_N; i++) {
            ds4_tokens p = *prompt;
            p.len -= i;
            assert(ds4_session_create(&s[i], e, 4096) == 0);
            assert(ds4_session_sync(s[i], &p, err, sizeof(err)) == 0);
            items[i] = (ds4_decode_item){ .session = s[i], .token = ds4_session_argmax(s[i]) };
        }
        const uint64_t calls0 = g_qwen4_batch_ngram_gpu_calls;
        for (int step = 0; step < SPEC_STEPS; step++) {
            int accepted[SPEC_N][DS4_BATCH_SPEC_MAX_TOKENS] = {{0}}, n[SPEC_N] = {0};
            assert(ds4_sessions_eval_batch_speculative_argmax_wide(items, SPEC_N, accepted, n, err, sizeof(err)) == 0);
            for (int i = 0; i < SPEC_N; i++) {
                const int idx = step * SPEC_N + i;
                if (mode == 0) {
                    spec_n_ref[idx] = n[i];
                    memcpy(&spec_tok_ref[idx * DS4_BATCH_SPEC_MAX_TOKENS], accepted[i], sizeof(accepted[i]));
                } else {
                    require(n[i] == spec_n_ref[idx], "spec batch accepted count (CPU vs GPU n-gram)",
                            config, (uint64_t)n[i], (uint64_t)spec_n_ref[idx]);
                    assert(memcmp(&spec_tok_ref[idx * DS4_BATCH_SPEC_MAX_TOKENS], accepted[i], sizeof(accepted[i])) == 0);
                }
                items[i].token = ds4_session_argmax(s[i]);
            }
        }
        const uint64_t delta = g_qwen4_batch_ngram_gpu_calls - calls0;
        const uint64_t want_calls = mode == 1 ? SPEC_STEPS : 0u;
        require(delta == want_calls, "spec ragged batch GPU n-gram gather count", config, delta, want_calls);
        for (int i = 0; i < SPEC_N; i++) {
            if (mode == 0) memcpy(spec_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float));
            else assert(memcmp(spec_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float)) == 0);
            ds4_session_free(s[i]);
        }
    }
    free(spec_ref);
    unsetenv("DS4_QWEN4_BATCH_NGRAM_GPU");
    g_qwen4_batch_ngram_gpu = -1;
    e->gpu_table_refused = saved_refused;
    e->qwen4_batch_width = saved_width;
    e->share_session_prefill_workspace = saved_share;
    printf("Qwen3.8 %s: 4-session plain (%d steps) and 2-session ragged spec (%d steps) match CPU bit-for-bit, "
           "refused fallback verified OK\n", config, PLAIN_STEPS, SPEC_STEPS);
}

static void batch_mtp_sync_in_cb_arm(ds4_engine *e, const ds4_tokens *prompt) {
    if (!e || DS4_N_NEXTN_PREDICT == 0u || !e->weights.layer[DS4_N_LAYER - 1u].nextn_eh_proj || prompt->len < 16) return;
    enum { N = 4, STEPS = 4 };
    const char *config = "plain batch in-CB MTP sync";
    const uint32_t V = DS4_N_VOCAB;
    const bool saved_share = e->share_session_prefill_workspace;
    const uint32_t saved_width = e->qwen4_batch_width;
    e->share_session_prefill_workspace = true;
    char err[256] = {0};

    float *logits_ref = xmalloc((size_t)N * V * sizeof(float));
    wide_predictor kv_ref[N];
    uint32_t mtp_pos_ref[N] = {0}, prefill_mtp[N] = {0};
    memset(kv_ref, 0, sizeof(kv_ref));
    for (int mode = 0; mode < 2; mode++) {
        setenv("DS4_QWEN4_BATCH_MTP_SYNC_FUSED", mode ? "1" : "0", 1);
        setenv("DS4_QWEN4_BATCH_EARLY_FLUSH", mode ? "1" : "0", 1);
        e->qwen4_batch_width = 0;
        ds4_session *s[N] = {0};
        ds4_decode_item items[N];
        for (int i = 0; i < N; i++) {
            ds4_tokens p = *prompt;
            p.len -= i;
            assert(ds4_session_create(&s[i], e, 4096) == 0);
            assert(ds4_session_sync(s[i], &p, err, sizeof(err)) == 0);
            if (mode == 0) prefill_mtp[i] = s[i]->qwen4_graph.mtp_pos;
            else require(s[i]->qwen4_graph.mtp_pos == prefill_mtp[i], "plain batch prefill MTP pos",
                         config, s[i]->qwen4_graph.mtp_pos, prefill_mtp[i]);
            items[i] = (ds4_decode_item){ .session = s[i], .token = ds4_session_argmax(s[i]) };
        }
        const uint64_t calls0 = g_qwen4_batch_mtp_sync_in_cb_calls;
        for (int step = 0; step < STEPS; step++) {
            assert(ds4_sessions_eval_batch_native(items, N, e, NULL, NULL, err, sizeof(err)) == 0);
            for (int i = 0; i < N; i++) items[i].token = ds4_session_argmax(s[i]);
        }
        const uint64_t delta = g_qwen4_batch_mtp_sync_in_cb_calls - calls0;
        require(delta == (mode ? (uint64_t)STEPS : 0u), "plain batch in-CB MTP sync call count",
                config, delta, mode ? (uint64_t)STEPS : 0u);
        for (int i = 0; i < N; i++) {
            const uint32_t mp = s[i]->qwen4_graph.mtp_pos;
            if (mode == 0) {
                memcpy(logits_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float));
                mtp_pos_ref[i] = mp;
                kv_ref[i] = wide_read_predictor(s[i], 0u, mp);
            } else {
                require(mp == mtp_pos_ref[i], "plain batch MTP pos parity", config, mp, mtp_pos_ref[i]);
                assert(memcmp(logits_ref + (size_t)i * V, s[i]->logits, (size_t)V * sizeof(float)) == 0);
                wide_predictor got = wide_read_predictor(s[i], 0u, mp);
                wide_compare_predictor(&got, &kv_ref[i], prefill_mtp[i], config);
                wide_free_predictor(&got);
                wide_free_predictor(&kv_ref[i]);
            }
            ds4_session_free(s[i]);
        }
    }
    free(logits_ref);
    unsetenv("DS4_QWEN4_BATCH_MTP_SYNC_FUSED");
    unsetenv("DS4_QWEN4_BATCH_EARLY_FLUSH");
    e->qwen4_batch_width = saved_width;
    e->share_session_prefill_workspace = saved_share;
    printf("Qwen3.8 %s: 4-session plain (%d steps) fused in-CB + early flush matches rollback (exact logits/prefix, near primed KV)\n",
           config, STEPS);
}

int main(int argc, char **argv) {
    const bool window = argc == 3 && strcmp(argv[2], "wide-window") == 0;
    if (argc < 2 || argc > 3 || (argc == 3 && !window && strcmp(argv[2], "hashes") != 0 &&
                                 strcmp(argv[2], "image") != 0)) {
        fprintf(stderr, "usage: %s QWEN_GGUF [hashes|image|wide-window]\n", argv[0]);
        return 2;
    }
    const bool hashes = argc == 3 && strcmp(argv[2], "hashes") == 0;
    const bool image = argc == 3 && strcmp(argv[2], "image") == 0;
    if (image) setenv("DS4_QWEN4_FAKE_IMAGE", fake_image, 1);
    char hash_prefix[64] = {0}, hash_path[80] = {0};
    if (hashes) {
        snprintf(hash_prefix, sizeof(hash_prefix), "/tmp/ds4-qwen4-round-%d", (int)getpid());
        snprintf(hash_path, sizeof(hash_path), "%s.hashes", hash_prefix);
        unlink(hash_path);
        setenv("DS4_METAL_GRAPH_DUMP_PREFIX", hash_prefix, 1);
        setenv("DS4_METAL_GRAPH_HASH", "1", 1);
    }
    ds4_engine *engine = NULL;
    ds4_engine_options opt = {.model_path = argv[1], .backend = DS4_BACKEND_METAL, .glm_mtp = true};
    assert(ds4_engine_open(&engine, &opt) == 0);
    assert(ds4_engine_is_qwen4(engine));
    if (argc == 2 && qwen4_session_wide_requested()) check_cold_batch_room(engine);
    if (window) {
        wide_window_handoff(engine);
        ds4_engine_close(engine);
        return 0;
    }
    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(engine, NULL, prompt_text, DS4_THINK_NONE, &prompt);
    round_switch(1);
    pricing_arm(engine);
    static run_record off, on, mid, boff[2], bon[2], soff, son, goff, gon;
    static const char *const depths[] = {NULL, "3"};
    for (size_t d = 0; d < sizeof(depths) / sizeof(depths[0]); d++) {
        if (depths[d]) setenv("DS4_QWEN4_MTP_DEPTH", depths[d], 1);
        else unsetenv("DS4_QWEN4_MTP_DEPTH");
        const char *config = image ? (depths[d] ? "an image prompt, three rows a cycle (DS4_QWEN4_MTP_DEPTH=3)"
                                                : "an image prompt, the depth rule")
                                   : depths[d] ? "three rows a cycle (DS4_QWEN4_MTP_DEPTH=3)" : "the depth rule";
        const char *why = round_declines(engine, &prompt);
        run(engine, &prompt, 0, 0, hashes ? hash_path : NULL, &off);
        if (why) {
            require(!qwen4_ngram_gpu_table(engine), "a decline with the n-gram table kept resident (against none)",
                    config, 1, 0);
            printf("Qwen3.8 GPU round, %s: the round declined on this machine (%s); the round-off checks ran "
                   "alone\n", config, why);
            run(engine, &prompt, 1, 0, NULL, &on);
            same_run(&off, &on, config);
            require(on.rounds == 0, "the GPU rounds with the round declined (against none)", config, on.rounds, 0);
            continue;
        }
        run(engine, &prompt, 1, 0, hashes ? hash_path : NULL, &on);
        compare(&off, &on, config, depths[d] != NULL, hashes);
        if (image) {
            require(off.mrope_delta == fake_image_delta && on.mrope_delta == fake_image_delta,
                    "the positions the image moved, off and on (against the image's)", config,
                    (uint64_t)(int64_t)on.mrope_delta, (uint64_t)(int64_t)fake_image_delta);
            continue;
        }
        run(engine, &prompt, 1, 8, NULL, &mid);
        require(mid.settled == 1, "the cycles declined mid-run with a draft on the GPU (against one)", config,
                mid.settled, 1);
        same_run(&off, &mid, config);
        require(mid.rounds > 0 && mid.rounds < mid.verify_cycles,
                "the GPU rounds with one cycle declined (against the verify cycles, which must be more)", config,
                mid.rounds, mid.verify_cycles);
        printf("Qwen3.8 GPU round, %s: a cycle declined mid-run settles its GPU draft, the same tokens and "
               "acceptance as the cycle before it\n", config);
        uint32_t settles_off, calls_off, taken_off, settles_on, calls_on, taken_on;
        setenv("DS4_METAL_SESSION_BATCH_LOG", "1", 1);
        run_batch(engine, &prompt, 0, boff, &settles_off, &calls_off, &taken_off);
        run_batch(engine, &prompt, 1, bon, &settles_on, &calls_on, &taken_on);
        unsetenv("DS4_METAL_SESSION_BATCH_LOG");
        require(calls_off > 0 && taken_off == calls_off,
                "the two-session batches the session batch took with the round off (against the calls)", config,
                taken_off, calls_off);
        require(calls_on > 0 && taken_on == calls_on,
                "the two-session batches the session batch took with the round on (against the calls)", config,
                taken_on, calls_on);
        for (int i = 0; i < 2; i++) same_run(&boff[i], &bon[i], config);
        require(settles_off == 0, "the GPU drafts at a batch with the round off (against none)", config,
                settles_off, 0);
        require(settles_on > 0, "the GPU drafts settled at a batch with the round on (against at least one)", config,
                settles_on, 1);
        printf("Qwen3.8 GPU round, %s: %u two-session batches settled %u GPU drafts, the same tokens and "
               "acceptance as the cycle before it\n", config, taken_on, settles_on);
        if (depths[d]) continue;
        run_sampled(engine, &prompt, 0, &soff);
        run_sampled(engine, &prompt, 1, &son);
        same_run(&soff, &son, "a sampled request");
        require(soff.rounds == 0, "the GPU rounds of a sampled request with the round off (against none)",
                "a sampled request", soff.rounds, 0);
        require(son.rounds > 0 && son.rounds == son.verify_cycles,
                "the GPU rounds of a sampled request with the round on (against its verify cycles)",
                "a sampled request", son.rounds, son.verify_cycles);
        printf("Qwen3.8 GPU round, a sampled request (temperature %.2f, top-k %d, top-p %.2f, exact sampling): "
               "%u tokens in %u cycles, %" PRIu64 " rounds, the same tokens for the same seed and acceptance as "
               "the cycle before it\n", (double)sample_temperature, sample_top_k, (double)sample_top_p,
               son.n_tokens, son.cycles, son.rounds);
        require(!soff.back.gpu && !son.back.gpu, "a sampled request's start snapshot copied on the GPU (off, on)",
                "a sampled request", soff.back.gpu, son.back.gpu);
        same_rewind(&soff, &son, "a sampled request, rewound to its last start snapshot", false);
        printf("Qwen3.8 GPU round, a sampled request rewound to its last start snapshot (position %u): the same "
               "logits put back and the same %d tokens after it for one seed as the cycle before it\n", son.back.pos,
               REWIND_TOKENS);
        run_greedy_exact(engine, &prompt, 0, &goff);
        run_greedy_exact(engine, &prompt, 1, &gon);
        const char *gconfig = "a greedy request under exact sampling";
        same_run(&goff, &gon, gconfig);
        require(gon.rounds > 0 && gon.rounds == gon.verify_cycles,
                "the GPU rounds of a greedy request under exact sampling (against its verify cycles)", gconfig,
                gon.rounds, gon.verify_cycles);
        require(!goff.back.gpu && gon.back.gpu,
                "the start snapshot's logit row copied on the GPU (off must not, on must)", gconfig, goff.back.gpu,
                gon.back.gpu);
        same_rewind(&goff, &gon, gconfig, true);
        printf("Qwen3.8 GPU round, %s: %u tokens in %u cycles, every verify a round; rewound to the last start "
               "snapshot (position %u, its logit row copied on the GPU), the same logits, argmax and %d tokens after "
               "it as the cycle before it\n", gconfig, gon.n_tokens, gon.cycles, gon.back.pos, REWIND_TOKENS);
    }
    free(off.hashes);
    free(on.hashes);
    free(mid.hashes);
    if (hashes) unlink(hash_path);
    if (argc == 2) {
        batch_ngram_gpu_arm(engine, &prompt);
        batch_mtp_sync_in_cb_arm(engine, &prompt);
    }
    ds4_tokens_free(&prompt);
    if (argc == 2 && qwen4_session_wide_requested()) run_wide_spec(engine);
    ds4_engine_close(engine);
    return 0;
}
