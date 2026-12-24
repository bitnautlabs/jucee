#include "../ds4_unity.c"
#include <assert.h>

enum { ROWS = 1000, WIDTH = 160, HEADS = 16, PER = 8, NGRAM = 3, EOS = 7, MAX_T = 8, MAX_BATCH_T = 32, CASES = 640, VOCAB = 248320 };

static const uint32_t head_vocab[HEADS] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 565};
static const uint64_t multipliers[NGRAM] = {0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull};

static void u32(FILE *f, uint32_t n) { assert(fwrite(&n, 4, 1, f) == 1); }
static void u64(FILE *f, uint64_t n) { assert(fwrite(&n, 8, 1, f) == 1); }
static void str(FILE *f, const char *s) { u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static uint16_t value(size_t row, size_t col) {
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f};
    return col < sizeof(edge)/sizeof(*edge) ? edge[col] : (uint16_t)(0x3000 + (row*17+col) % 4096);
}

static void fixture(const char *path) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, 1); u64(f, 1); u32(f, 0); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, WIDTH); u64(f, ROWS); u32(f, 30);
    const uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start);
    assert(!fseek(f, (long)start, SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fseek(f, 65536, SEEK_SET));
    for (size_t r = 0; r < ROWS; r++) {
        for (size_t c = 0; c < WIDTH; c++) {
            const uint16_t v = value(r, c);
            const uint8_t bytes[2] = {v & 255, v >> 8};
            assert(fwrite(bytes, 2, 1, f) == 1);
        }
    }
    assert(!fclose(f));
}

static void configure(void) {
    g_ds4_shape.n_embd = HEADS * WIDTH;
    g_ds4_shape.n_vocab = VOCAB;
    g_ds4_shape.n_ple_ngram = NGRAM;
    g_ds4_shape.n_ple_heads_per_ngram = PER;
    g_ds4_shape.ple_eos_id = EOS;
    uint32_t offset = 0;
    for (uint32_t h = 0; h < HEADS; h++) {
        g_ds4_qwen4_ple.head_offset[h] = offset;
        g_ds4_qwen4_ple.head_vocab[h] = head_vocab[h];
        offset += head_vocab[h];
    }
    assert(offset == ROWS);
    for (uint32_t i = 0; i < NGRAM; i++) g_ds4_qwen4_ple.multiplier[i] = multipliers[i];
    g_ds4_qwen4_ple.n_rows = ROWS;
    g_ds4_qwen4_ple.n_heads = HEADS;
}

static uint64_t rng = 0x243f6a8885a308d3ull;

static uint32_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static int pick_token(void) {
    const uint32_t r = rnd() % 16u;
    return r == 0 ? EOS : r == 1 ? 0 : r == 2 ? VOCAB - 1 : (int)(rnd() % VOCAB);
}

static void pick_case(int *prev0, int *tokens, uint32_t T) {
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = pick_token();
    for (uint32_t t = 0; t < T; t++) tokens[t] = pick_token();
}

static void host_ids(const int *prev0, const int *tokens, uint32_t T, uint32_t *ids) {
    int prev[DS4_MAX_PLE_NGRAM];
    memcpy(prev, prev0, sizeof(prev));
    for (uint32_t t = 0; t < T; t++) qwen4_ple_step(tokens[t], prev, ids + (size_t)t * HEADS);
}

typedef struct {
    ds4_gpu_tensor *tok, *out, *bad;
} gpu_bufs;

static float gpu_got[MAX_T * HEADS * WIDTH], host_want[MAX_T * HEADS * WIDTH];

static uint32_t gpu_rows(const ds4_model *m, const gpu_bufs *b, const int *prev0, const int *tokens, uint32_t T) {
    static uint32_t poison[MAX_T * HEADS * WIDTH];
    memset(poison, 0xff, sizeof(poison));
    const uint32_t zero = 0;
    assert(ds4_gpu_tensor_write(b->tok, 0, tokens, (uint64_t)T * sizeof(int32_t)));
    assert(ds4_gpu_tensor_write(b->out, 0, poison, sizeof(poison)));
    assert(ds4_gpu_tensor_write(b->bad, 0, &zero, sizeof(zero)));
    assert(qwen4_graph_ngram_rows_gpu(m, prev0, b->tok, T, b->out, b->bad));
    uint32_t bad = 2;
    assert(ds4_gpu_tensor_read(b->out, 0, gpu_got, sizeof(gpu_got)));
    assert(ds4_gpu_tensor_read(b->bad, 0, &bad, sizeof(bad)));
    const size_t n = (size_t)T * HEADS * WIDTH;
    assert(!memcmp(gpu_got + n, poison, sizeof(gpu_got) - n * sizeof(float)));
    return bad;
}

static void check_case(const ds4_model *m, const gpu_bufs *b, const int *prev0, const int *tokens, uint32_t T,
                       uint8_t *hit) {
    uint32_t ids[MAX_T * HEADS];
    host_ids(prev0, tokens, T, ids);
    assert(qwen4_ngram_read(m, ids, (size_t)T * HEADS, host_want));
    assert(gpu_rows(m, b, prev0, tokens, T) == 0);
    assert(!memcmp(host_want, gpu_got, (size_t)T * HEADS * WIDTH * sizeof(float)));
    for (uint32_t i = 0; i < T * HEADS; i++) hit[ids[i]] = 1;
}

static bool aim(const int *prev0, int *tokens, uint32_t k, uint32_t head, uint32_t want) {
    uint32_t ids[MAX_T * HEADS];
    for (int cand = 0; cand < VOCAB; cand++) {
        tokens[k] = cand;
        host_ids(prev0, tokens, k + 1u, ids);
        if (ids[k * HEADS + head] == want) return true;
    }
    return false;
}

int main(void) {
    char path[] = "/tmp/ds4-qwen-ngram-gpu-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    fixture(path);
    setenv("DS4_DISK_TABLE_CACHE", "1", 1);
    ds4_model m;
    model_open(&m, path, false, false);
    assert(m.ngram_tensor && m.ngram_map);
    configure();
    assert(ds4_gpu_add_weight_map(m.ngram_map, qwen4_ngram_map_bytes(m.ngram_tensor)));
    const gpu_bufs b = {
        ds4_gpu_tensor_alloc(MAX_T * sizeof(int32_t)),
        ds4_gpu_tensor_alloc(sizeof(gpu_got)),
        ds4_gpu_tensor_alloc(sizeof(uint32_t)),
    };
    assert(b.tok && b.out && b.bad);
    static uint8_t hit[ROWS];
    int prev0[DS4_MAX_PLE_NGRAM], tokens[MAX_T];
    uint32_t cases = 0;
    for (uint32_t c = 0; c < CASES; c++, cases++) {
        const uint32_t T = 1u + c % MAX_T;
        pick_case(prev0, tokens, T);
        check_case(&m, &b, prev0, tokens, T, hit);
    }
    for (uint32_t h = 0; h < HEADS; h++) {
        for (uint32_t edge = 0; edge < 2u; edge++, cases++) {
            const uint32_t want = g_ds4_qwen4_ple.head_offset[h] + (edge ? head_vocab[h] - 1u : 0u);
            const uint32_t T = 1u + rnd() % MAX_T, k = rnd() % T;
            pick_case(prev0, tokens, T);
            assert(aim(prev0, tokens, k, h, want));
            check_case(&m, &b, prev0, tokens, T, hit);
        }
    }
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = EOS;
    for (uint32_t t = 0; t < MAX_T; t++) tokens[t] = 0;
    check_case(&m, &b, prev0, tokens, MAX_T, hit);
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = VOCAB - 1;
    for (uint32_t t = 0; t < MAX_T; t++) tokens[t] = VOCAB - 1;
    check_case(&m, &b, prev0, tokens, MAX_T, hit);
    cases += 2u;
    for (uint32_t h = 0; h < HEADS; h++)
        assert(hit[g_ds4_qwen4_ple.head_offset[h]] && hit[g_ds4_qwen4_ple.head_offset[h] + head_vocab[h] - 1u]);
    assert(hit[0] && hit[ROWS - 1]);

    uint32_t ids[MAX_T * HEADS];
    pick_case(prev0, tokens, 3u);
    host_ids(prev0, tokens, 3u, ids);
    const uint32_t victim = ids[HEADS + 4u];
    fd = open(path, O_WRONLY);
    assert(fd >= 0);
    const off_t at = (off_t)(65536 + (uint64_t)victim * WIDTH * 2u + 10u);
    const uint8_t nan[2] = {0xc0, 0x7f};
    assert(pwrite(fd, nan, 2, at) == 2);
    assert(gpu_rows(&m, &b, prev0, tokens, 3u) == 1u);
    static ds4_qwen4_gpu_graph rg;
    rg.round_tok = ds4_gpu_tensor_alloc(QWEN4_ROUND_WORDS * sizeof(int32_t));
    ds4_gpu_tensor *flag = rg.round_tok ? ds4_gpu_tensor_view(rg.round_tok, QWEN4_ROUND_BAD_WORD * sizeof(int32_t),
                                                               sizeof(int32_t)) : NULL;
    int32_t words[QWEN4_ROUND_WORDS];
    assert(flag && qwen4_round_tokens_reset(&rg, tokens[0]));
    assert(qwen4_graph_ngram_rows_gpu(&m, prev0, b.tok, 3u, b.out, flag));
    assert(ds4_gpu_tensor_read(rg.round_tok, 0, words, sizeof(words)) && words[QWEN4_ROUND_BAD_WORD] == 1);
    assert(qwen4_round_tokens_reset(&rg, tokens[0]));
    assert(ds4_gpu_tensor_read(rg.round_tok, 0, words, sizeof(words)) &&
           words[0] == tokens[0] && words[QWEN4_ROUND_BAD_WORD] == 0);
    ds4_gpu_tensor_free(flag);
    ds4_gpu_tensor_free(rg.round_tok);
    assert(!qwen4_ngram_read(&m, ids, 3u * HEADS, host_want) && errno == EDOM);
    const uint16_t keep = value(victim, 5);
    const uint8_t back[2] = {keep & 255, keep >> 8};
    assert(pwrite(fd, back, 2, at) == 2);
    assert(gpu_rows(&m, &b, prev0, tokens, 3u) == 0u);
    close(fd);

    ds4_gpu_tensor_free(b.tok);
    ds4_gpu_tensor_free(b.out);
    ds4_gpu_tensor_free(b.bad);

    static float batch_gpu_got[MAX_BATCH_T * HEADS * WIDTH], batch_host_want[MAX_BATCH_T * HEADS * WIDTH];
    static uint32_t batch_poison[MAX_BATCH_T * HEADS * WIDTH];
    memset(batch_poison, 0xff, sizeof(batch_poison));
    ds4_qwen4_gpu_graph bg = {0};
    bg.tok_ids = ds4_gpu_tensor_alloc(MAX_BATCH_T * sizeof(uint32_t));
    bg.ple_key = ds4_gpu_tensor_alloc((uint64_t)MAX_BATCH_T * HEADS * WIDTH * 4u * sizeof(float));
    bg.ple_emb = ds4_gpu_tensor_alloc(sizeof(batch_gpu_got));
    assert(bg.tok_ids && bg.ple_key && bg.ple_emb);
    uint32_t bids[MAX_BATCH_T * HEADS];
    uint32_t batch_cases = 0;
    const uint32_t batch_sizes[] = {1u, 2u, 4u, 8u, 15u, 16u, 17u, 32u};
    for (size_t s = 0; s < sizeof(batch_sizes) / sizeof(batch_sizes[0]); s++) {
        const uint32_t R = batch_sizes[s];
        for (uint32_t c = 0; c < 16u; c++, batch_cases++) {
            for (uint32_t r = 0; r < R; r++) {
                int p[DS4_MAX_PLE_NGRAM], tok[1];
                pick_case(p, tok, 1u);
                host_ids(p, tok, 1u, bids + (size_t)r * HEADS);
            }
            assert(qwen4_ngram_read(&m, bids, (size_t)R * HEADS, batch_host_want));
            const uint32_t zero = 0u;
            assert(ds4_gpu_tensor_write(bg.tok_ids, 0, &zero, sizeof(zero)));
            assert(ds4_gpu_tensor_write(bg.ple_emb, 0, batch_poison, sizeof(batch_poison)));
            const uint64_t before = g_qwen4_batch_ngram_gpu_calls;
            assert(qwen4_batch_stage_ngrams_gpu(&m, &bg, bids, R));
            assert(g_qwen4_batch_ngram_gpu_calls == before + 1u);
            assert(qwen4_batch_ngram_gpu_ok(&bg));
            assert(ds4_gpu_tensor_read(bg.ple_emb, 0, batch_gpu_got, sizeof(batch_gpu_got)));
            const size_t n = (size_t)R * HEADS * WIDTH;
            assert(!memcmp(batch_host_want, batch_gpu_got, n * sizeof(float)));
            assert(!memcmp(batch_gpu_got + n, batch_poison, sizeof(batch_gpu_got) - n * sizeof(float)));
        }
    }
    for (uint32_t i = 0; i < MAX_BATCH_T * HEADS; i++) bids[i] = i % ROWS;
    bids[0] = 0u;
    bids[MAX_BATCH_T * HEADS - 1u] = ROWS - 1u;
    {
        const uint32_t zero = 0u;
        assert(qwen4_ngram_read(&m, bids, (size_t)MAX_BATCH_T * HEADS, batch_host_want));
        assert(ds4_gpu_tensor_write(bg.tok_ids, 0, &zero, sizeof(zero)));
        assert(qwen4_batch_stage_ngrams_gpu(&m, &bg, bids, MAX_BATCH_T));
        assert(qwen4_batch_ngram_gpu_ok(&bg));
        assert(ds4_gpu_tensor_read(bg.ple_emb, 0, batch_gpu_got, sizeof(batch_gpu_got)));
        assert(!memcmp(batch_host_want, batch_gpu_got, sizeof(batch_gpu_got)));
    }
    {
        const uint32_t oob[] = {ROWS, UINT32_MAX};
        for (size_t k = 0; k < 2; k++) {
            const uint32_t zero = 0u;
            bids[5u * HEADS + 11u] = oob[k];
            assert(ds4_gpu_tensor_write(bg.tok_ids, 0, &zero, sizeof(zero)));
            assert(qwen4_batch_stage_ngrams_gpu(&m, &bg, bids, 8u));
            assert(!qwen4_batch_ngram_gpu_ok(&bg));
        }
        bids[5u * HEADS + 11u] = 0u;
    }
    {
        fd = open(path, O_WRONLY);
        assert(fd >= 0);
        const uint32_t bvictim = 123u;
        bids[2u * HEADS + 7u] = bvictim;
        const off_t bat = (off_t)(65536 + (uint64_t)bvictim * WIDTH * 2u + 14u);
        const uint8_t bad_vals[2][2] = {{0xc0, 0x7f}, {0x80, 0x7f}};
        for (size_t k = 0; k < 2; k++) {
            const uint32_t zero = 0u;
            assert(pwrite(fd, bad_vals[k], 2, bat) == 2);
            assert(ds4_gpu_tensor_write(bg.tok_ids, 0, &zero, sizeof(zero)));
            assert(qwen4_batch_stage_ngrams_gpu(&m, &bg, bids, 4u));
            assert(!qwen4_batch_ngram_gpu_ok(&bg));
        }
        const uint16_t bkeep = value(bvictim, 7);
        const uint8_t bback[2] = {bkeep & 255, bkeep >> 8};
        assert(pwrite(fd, bback, 2, bat) == 2);
        close(fd);
        const uint32_t zero = 0u;
        assert(ds4_gpu_tensor_write(bg.tok_ids, 0, &zero, sizeof(zero)));
        assert(qwen4_batch_stage_ngrams_gpu(&m, &bg, bids, 4u));
        assert(qwen4_batch_ngram_gpu_ok(&bg));
    }
    {
        const uint32_t saved_n_layer = g_ds4_shape.n_layer;
        const uint32_t saved_n_nextn = g_ds4_shape.n_nextn_predict;
        const uint32_t saved_ple_layer = g_ds4_shape.n_ple_layer;
        const uint8_t *saved_kept = g_qwen4_ngram_kept_map;
        const uint8_t *saved_refused = g_qwen4_ngram_refused_map;
        g_ds4_shape.n_layer = 49u;
        g_ds4_shape.n_nextn_predict = 1u;
        g_ds4_shape.n_ple_layer = 1u;
        ds4_engine eng;
        memset(&eng, 0, sizeof(eng));
        eng.backend = DS4_BACKEND_METAL;
        eng.model = m;
        eng.glm_mtp = false;
        eng.share_session_prefill_workspace = true;
        eng.weights.bound_layer_start = 0u;
        eng.weights.bound_layer_end = ds4_model_normal_layer_count() - 1u;
        unsetenv("DS4_QWEN4_BATCH_NGRAM_GPU");
        g_qwen4_batch_ngram_gpu = -1;
        if (ds4_gpu_model_residency_planned()) {
            assert(qwen4_batch_ngram_gpu_engine_ok(&eng));
            assert(qwen4_family_gpu_table_bytes(&eng) == qwen4_ngram_map_bytes(m.ngram_tensor));
            eng.tp.active = true;
            assert(qwen4_family_gpu_table_bytes(&eng) == qwen4_ngram_map_bytes(m.ngram_tensor));
            g_qwen4_ngram_kept_map = NULL;
            g_qwen4_ngram_refused_map = NULL;
            assert(!qwen4_batch_ngram_gpu_wanted(&eng, &bg));
            assert(g_qwen4_ngram_kept_map == NULL && g_qwen4_ngram_refused_map == NULL);
            eng.gpu_table_refused = true;
            qwen4_ngram_gpu_table_prewarm(&eng);
            assert(g_qwen4_ngram_kept_map == NULL && g_qwen4_ngram_refused_map == NULL);
            eng.gpu_table_refused = false;
            qwen4_ngram_gpu_table_prewarm(&eng);
            assert(g_qwen4_ngram_kept_map == m.ngram_map || g_qwen4_ngram_refused_map == m.ngram_map);
            g_qwen4_ngram_refused_map = NULL;
            g_qwen4_ngram_kept_map = m.ngram_map;
            assert(qwen4_batch_ngram_gpu_wanted(&eng, &bg));
            eng.gpu_table_refused = true;
            assert(!qwen4_batch_ngram_gpu_wanted(&eng, &bg));
            eng.gpu_table_refused = false;
            eng.tp.active = false;
            eng.model.ngram_map_delta = 16u;
            assert(!qwen4_batch_ngram_gpu_engine_ok(&eng));
            eng.model.ngram_map_delta = 0u;
            eng.weights.bound_layer_start = 2u;
            assert(!qwen4_batch_ngram_gpu_engine_ok(&eng));
            eng.weights.bound_layer_start = 0u;
            eng.share_session_prefill_workspace = false;
            assert(!qwen4_batch_ngram_gpu_engine_ok(&eng));
            assert(qwen4_family_gpu_table_bytes(&eng) == 0u);
            eng.share_session_prefill_workspace = true;
            setenv("DS4_QWEN4_BATCH_NGRAM_GPU", "0", 1);
            g_qwen4_batch_ngram_gpu = -1;
            assert(!qwen4_batch_ngram_gpu_engine_ok(&eng));
            assert(!qwen4_batch_ngram_gpu_wanted(&eng, &bg));
            assert(qwen4_family_gpu_table_bytes(&eng) == 0u);
            unsetenv("DS4_QWEN4_BATCH_NGRAM_GPU");
            g_qwen4_batch_ngram_gpu = -1;

            ds4_tensor te = {
                .type = DS4_TENSOR_BF16,
                .ndim = 2,
                .dim = { HEADS * WIDTH, 4u },
                .abs_offset = 4096u,
                .bytes = 4u * HEADS * WIDTH * sizeof(uint16_t),
            };
            eng.weights.token_embd = &te;
            eng.share_session_prefill_workspace = false;
            unsetenv("DS4_QWEN4_NGRAM_GPU");
            g_qwen4_ngram_gpu = -1;
            assert(qwen4_ngram_gpu_engine_ok(&eng));
            assert(qwen4_family_gpu_table_bytes(&eng) == qwen4_ngram_map_bytes(m.ngram_tensor));
            eng.tp.active = true;
            eng.tp.planned_world = 2u;
            assert(qwen4_ngram_gpu_engine_ok(&eng));
            assert(qwen4_family_gpu_table_bytes(&eng) == qwen4_ngram_map_bytes(m.ngram_tensor));
            {
                const uint32_t saved_hc = g_ds4_shape.n_hc;
                g_ds4_shape.n_hc = 4u;
                const uint32_t E = HEADS * WIDTH, hc_dim = E * 4u, ST = 3u;
                const int stoks[3] = { 0, 1, 2 };
                ds4_weights sw = { .token_embd = &te };
                ds4_qwen4_gpu_graph sg1 = {0}, sg2 = {0};
                sg1.tp_world = 1u;
                sg2.tp_world = 2u;
                sg1.owns_ple = sg2.owns_ple = true;
                sg1.draft_engine = sg2.draft_engine = &eng;
                sg1.ctx_cap = sg2.ctx_cap = 16u;
                sg1.R = ds4_gpu_tensor_alloc((uint64_t)ST * hc_dim * sizeof(float));
                sg2.R = ds4_gpu_tensor_alloc((uint64_t)ST * hc_dim * sizeof(float));
                sg1.tok_ids = ds4_gpu_tensor_alloc((ST + 1u) * sizeof(uint32_t));
                sg2.tok_ids = ds4_gpu_tensor_alloc((ST + 1u) * sizeof(uint32_t));
                sg1.pos3 = ds4_gpu_tensor_alloc(16u * 16u);
                sg2.pos3 = ds4_gpu_tensor_alloc(16u * 16u);
                sg1.ple_emb = ds4_gpu_tensor_alloc((uint64_t)ST * E * sizeof(float));
                sg2.ple_emb = ds4_gpu_tensor_alloc((uint64_t)ST * E * sizeof(float));
                sg1.host_row = calloc((size_t)ST * hc_dim, sizeof(float));
                sg2.host_row = calloc((size_t)ST * hc_dim, sizeof(float));
                sg1.host_pos3 = calloc((size_t)ST * 4u, sizeof(uint32_t));
                sg2.host_pos3 = calloc((size_t)ST * 4u, sizeof(uint32_t));
                assert(ds4_gpu_set_model_map(m.map, m.size));
                assert(ds4_gpu_add_weight_map(m.ngram_map, qwen4_ngram_map_bytes(m.ngram_tensor)));
                assert(sg1.R && sg2.R && sg1.tok_ids && sg2.tok_ids && sg1.pos3 && sg2.pos3 &&
                       sg1.ple_emb && sg2.ple_emb && sg1.host_row && sg2.host_row &&
                       sg1.host_pos3 && sg2.host_pos3);
                for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) sg1.ple_prev[i] = sg2.ple_prev[i] = EOS;
                g_qwen4_ngram_kept_map = m.ngram_map;
                g_qwen4_ngram_refused_map = NULL;
                eng.gpu_table_refused = false;
                bool def1 = true, bad1 = false, def2 = true, bad2 = false;
                assert(qwen4_graph_stage_inputs(&sg1, &m, &sw, stoks, ST, NULL, true, NULL, &def1, &bad1));
                assert(ds4_gpu_end_commands() && !def1 && bad1);
                assert(qwen4_graph_stage_inputs(&sg2, &m, &sw, stoks, ST, NULL, true, NULL, &def2, &bad2));
                assert(ds4_gpu_end_commands() && !def2 && bad2);
                uint32_t bw2 = 1u;
                assert(ds4_gpu_tensor_read(sg2.tok_ids, (uint64_t)ST * sizeof(uint32_t), &bw2, sizeof(bw2)) && bw2 == 0u);
                float *r1 = malloc((size_t)ST * hc_dim * sizeof(float));
                float *r2 = malloc((size_t)ST * hc_dim * sizeof(float));
                float *p1 = malloc((size_t)ST * E * sizeof(float));
                float *p2 = malloc((size_t)ST * E * sizeof(float));
                assert(r1 && r2 && p1 && p2);
                assert(ds4_gpu_tensor_read(sg1.R, 0, r1, (uint64_t)ST * hc_dim * sizeof(float)));
                assert(ds4_gpu_tensor_read(sg2.R, 0, r2, (uint64_t)ST * hc_dim * sizeof(float)));
                assert(ds4_gpu_tensor_read(sg1.ple_emb, 0, p1, (uint64_t)ST * E * sizeof(float)));
                assert(ds4_gpu_tensor_read(sg2.ple_emb, 0, p2, (uint64_t)ST * E * sizeof(float)));
                assert(memcmp(r1, r2, (size_t)ST * hc_dim * sizeof(float)) == 0);
                assert(memcmp(p1, p2, (size_t)ST * E * sizeof(float)) == 0);
                eng.gpu_table_refused = true;
                uint32_t defer_ids[3u * DS4_MAX_PLE_HEADS] = {0};
                bool def_ref = false, bad_ref = true;
                assert(qwen4_graph_stage_inputs(&sg2, &m, &sw, stoks, ST, NULL, true, defer_ids, &def_ref, &bad_ref));
                if (ds4_gpu_commands_active()) assert(ds4_gpu_end_commands());
                assert(def_ref && !bad_ref);
                eng.gpu_table_refused = false;
                free(p2); free(p1); free(r2); free(r1);
                free(sg2.host_pos3); free(sg1.host_pos3);
                free(sg2.host_row); free(sg1.host_row);
                ds4_gpu_tensor_free(sg2.ple_emb); ds4_gpu_tensor_free(sg1.ple_emb);
                ds4_gpu_tensor_free(sg2.pos3); ds4_gpu_tensor_free(sg1.pos3);
                ds4_gpu_tensor_free(sg2.tok_ids); ds4_gpu_tensor_free(sg1.tok_ids);
                ds4_gpu_tensor_free(sg2.R); ds4_gpu_tensor_free(sg1.R);
                g_ds4_shape.n_hc = saved_hc;
            }
            eng.tp.active = false;
            eng.tp.planned_world = 0u;
            setenv("DS4_QWEN4_NGRAM_GPU", "0", 1);
            g_qwen4_ngram_gpu = -1;
            assert(!qwen4_ngram_gpu_engine_ok(&eng));
            assert(qwen4_family_gpu_table_bytes(&eng) == 0u);
            unsetenv("DS4_QWEN4_NGRAM_GPU");
            g_qwen4_ngram_gpu = -1;
            eng.weights.token_embd = NULL;
        }
        g_qwen4_ngram_kept_map = saved_kept;
        g_qwen4_ngram_refused_map = saved_refused;
        g_ds4_shape.n_layer = saved_n_layer;
        g_ds4_shape.n_nextn_predict = saved_n_nextn;
        g_ds4_shape.n_ple_layer = saved_ple_layer;
    }
    ds4_gpu_tensor_free(bg.tok_ids);
    ds4_gpu_tensor_free(bg.ple_key);
    ds4_gpu_tensor_free(bg.ple_emb);

    model_close(&m);
    unlink(path);
    printf("Qwen3.8 GPU n-gram rows: %u round cases (1..%u) + %u batch gather cases (1..%u) equal host hash/read "
           "word for word, edge/OOB/non-finite rows flagged, policy checks OK\n",
           cases, (unsigned)MAX_T, batch_cases, (unsigned)MAX_BATCH_T);
    return 0;
}
