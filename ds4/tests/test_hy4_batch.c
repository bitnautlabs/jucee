#include "../ds4_unity.c"
#include "muse_arena.h"

enum {
    BATCH = 9, GROUPED = 129, ENGRAM_ROWS = 4, CTX = 2048, SMALL_CTX = 128, LAYERS = 3, ENGRAM_LAYER = 1,
    MOE_LAYER = 1, ENGRAM_PRIME = 97, VOCAB = 120832,
    STEERING_CONTROL = 3,
};

static muse_arena g_arena;
static ds4_tensor g_tensors[192];
static uint32_t g_tensor_n;

static void hy4_shape_set(void) {
    g_ds4_shape.family = DS4_MODEL_FAMILY_HY4;
    g_ds4_shape.n_layer = 43;
    g_ds4_shape.n_nextn_predict = 1;
    g_ds4_shape.n_embd = HY4_N_EMBD;
    g_ds4_shape.n_vocab = VOCAB;
    g_ds4_shape.n_head = HY4_N_HEAD_SWA;
    g_ds4_shape.n_head_kv = 1;
    g_ds4_shape.n_head_dim = HY4_N_HEAD_DIM;
    g_ds4_shape.n_value_dim = HY4_N_HEAD_DIM;
    g_ds4_shape.n_rot = HY4_N_ROT;
    g_ds4_shape.n_kv_lora = HY4_N_KV_LORA;
    g_ds4_shape.n_lora_q = HY4_N_LORA_Q;
    g_ds4_shape.n_key_mla = HY4_N_KEY_MLA;
    g_ds4_shape.n_value_mla = HY4_N_VALUE_MLA;
    g_ds4_shape.n_swa = HY4_N_SWA;
    g_ds4_shape.n_indexer_head = HY4_N_INDEXER_HEAD;
    g_ds4_shape.n_indexer_head_dim = HY4_N_INDEXER_HEAD_DIM;
    g_ds4_shape.n_indexer_top_k = HY4_N_INDEXER_TOP_K;
    g_ds4_shape.n_expert = HY4_N_EXPERT;
    g_ds4_shape.n_expert_used = HY4_N_EXPERT_USED;
    g_ds4_shape.n_expert_shared = 1;
    g_ds4_shape.n_ff_exp = HY4_N_FF_EXP;
    g_ds4_shape.n_moe_latent = HY4_N_FF_EXP;
    g_ds4_shape.n_ff_dense = HY4_N_FF_DENSE;
    g_ds4_shape.n_leading_dense = HY4_N_LEADING_DENSE;
    g_ds4_shape.n_hc = HY4_N_HC;
    g_ds4_shape.rms_eps = 1e-6f;
    g_ds4_shape.post_norm_eps = 1e-6f;
    g_ds4_shape.expert_weight_scale = 2.5f;
    g_ds4_shape.swiglu_clamp_exp = 7.0f;
    g_ds4_shape.rope_freq_base = 10000.0f;
    g_ds4_shape.rope_scale_factor = 1.0f;
    g_ds4_shape.rope_orig_ctx = 65536;
    g_hy4_rope_base = 10000.0f;
    g_hy4_rope_swa = 10000.0f;
    for (uint32_t il = 0; il < 42; il++) g_hy4_sparse[il] = il < 2 || il % 4 == 1;
    g_hy4_engram[ENGRAM_LAYER] = true;
}

static void fill_f16_pair(uint8_t *p, float v) {
    const uint16_t h = muse_f32_to_f16(v);
    memcpy(p, &h, sizeof(h));
}

static void fill_bf16(uint8_t *p, float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    const uint16_t h = (uint16_t)(bits >> 16);
    memcpy(p, &h, sizeof(h));
}

static uint64_t row_bytes(uint32_t type, uint64_t cols) {
    switch (type) {
    case DS4_TENSOR_Q8_0: return cols / 32u * 34u;
    case DS4_TENSOR_Q4_K: return cols / 256u * 144u;
    case DS4_TENSOR_Q6_K: return cols / 256u * 210u;
    case DS4_TENSOR_F16:
    case DS4_TENSOR_BF16: return cols * 2u;
    default: return cols * 4u;
    }
}

static void fill_rows(uint8_t *p, uint32_t type, uint64_t rows, uint64_t cols, float scale) {
    const uint64_t rb = row_bytes(type, cols);
    for (uint64_t r = 0; r < rows; r++) {
        uint8_t *row = p + r * rb;
        if (type == DS4_TENSOR_F32) {
            for (uint64_t c = 0; c < cols; c++) ((float *)(void *)row)[c] = scale * muse_frand();
            continue;
        }
        if (type == DS4_TENSOR_F16 || type == DS4_TENSOR_BF16) {
            for (uint64_t c = 0; c < cols; c++)
                (type == DS4_TENSOR_F16 ? fill_f16_pair : fill_bf16)(row + 2u * c, scale * muse_frand());
            continue;
        }
        for (uint64_t i = 0; i < rb; i++) row[i] = (uint8_t)muse_rand_u32();
        if (type == DS4_TENSOR_Q8_0) {
            for (uint64_t b = 0; b < cols / 32u; b++) fill_f16_pair(row + b * 34u, scale / 127.0f);
        } else if (type == DS4_TENSOR_Q4_K) {
            for (uint64_t b = 0; b < cols / 256u; b++) {
                fill_f16_pair(row + b * 144u, scale / 15.0f / 63.0f);
                fill_f16_pair(row + b * 144u + 2u, scale / 63.0f);
            }
        } else if (type == DS4_TENSOR_Q6_K) {
            for (uint64_t b = 0; b < cols / 256u; b++) {
                int8_t *sc = (int8_t *)(row + b * 210u + 192u);
                for (uint32_t i = 0; i < 16u; i++) sc[i] = (int8_t)(muse_rand_u32() % 63u) - 31;
                fill_f16_pair(row + b * 210u + 208u, scale / 32.0f / 31.0f);
            }
        }
    }
}

static ds4_tensor *tensor(uint32_t type, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2, float scale) {
    ds4_tensor *t = &g_tensors[g_tensor_n++];
    memset(t, 0, sizeof(*t));
    t->type = type;
    t->ndim = ndim;
    t->dim[0] = d0;
    t->dim[1] = ndim > 1 ? d1 : 1;
    t->dim[2] = ndim > 2 ? d2 : 1;
    const uint64_t rows = t->dim[1] * t->dim[2];
    t->bytes = rows * row_bytes(type, d0);
    t->elements = d0 * rows;
    t->abs_offset = muse_arena_alloc(&g_arena, t->bytes);
    fill_rows(g_arena.base + t->abs_offset, type, rows, d0, scale);
    return t;
}

static ds4_tensor *norm_weight(uint64_t n) {
    ds4_tensor *t = tensor(DS4_TENSOR_F32, 1, n, 0, 0, 0.1f);
    float *w = (float *)(void *)(g_arena.base + t->abs_offset);
    for (uint64_t i = 0; i < n; i++) w[i] += 1.0f;
    return t;
}

static void layer_bind(ds4_layer_weights *l, uint32_t il) {
    const uint64_t E = HY4_N_EMBD, NH = ds4_hy4_layer_n_head(il), QD = NH * HY4_N_HEAD_DIM;
    const uint64_t FF = HY4_N_FF_EXP, IDXW = HY4_N_INDEXER_HEAD_DIM;
    memset(l, 0, sizeof(*l));
    l->attn_norm = norm_weight(E);
    l->attn_q_a = tensor(DS4_TENSOR_Q8_0, 2, E, HY4_N_LORA_Q, 0, 0.05f);
    l->attn_q_a_norm = norm_weight(HY4_N_LORA_Q);
    l->attn_q_b = tensor(DS4_TENSOR_Q8_0, 2, HY4_N_LORA_Q, QD, 0, 0.05f);
    l->attn_kv_a_mqa = tensor(DS4_TENSOR_Q8_0, 2, E, HY4_N_KV_LORA + HY4_N_ROT, 0, 0.05f);
    l->attn_kv_a_norm = norm_weight(HY4_N_KV_LORA);
    l->attn_k_b = tensor(DS4_TENSOR_Q8_0, 3, HY4_N_KEY_MLA, HY4_N_KV_LORA, NH, 0.05f);
    l->attn_v_b = tensor(DS4_TENSOR_Q8_0, 3, HY4_N_KV_LORA, HY4_N_VALUE_MLA, NH, 0.05f);
    l->attn_sinks = tensor(DS4_TENSOR_F32, 1, NH, 0, 0, 0.5f);
    l->attn_gate = tensor(DS4_TENSOR_Q4_K, 2, E, QD, 0, 0.05f);
    l->attn_output_a = tensor(DS4_TENSOR_Q8_0, 2, QD, E, 0, 0.05f);
    l->post_attention_norm = norm_weight(E);
    l->hc_attn_fn = tensor(DS4_TENSOR_F32, 2, HY4_N_HC * E, 2u * HY4_N_HC, 0, 0.02f);
    l->hc_attn_scale = tensor(DS4_TENSOR_F32, 1, 2, 0, 0, 0.5f);
    l->hc_attn_base = tensor(DS4_TENSOR_F32, 1, 2u * HY4_N_HC, 0, 0, 0.5f);
    l->ffn_norm = norm_weight(E);
    l->hc_ffn_fn = tensor(DS4_TENSOR_F32, 2, HY4_N_HC * E, 2u * HY4_N_HC, 0, 0.02f);
    l->hc_ffn_scale = tensor(DS4_TENSOR_F32, 1, 2, 0, 0, 0.5f);
    l->hc_ffn_base = tensor(DS4_TENSOR_F32, 1, 2u * HY4_N_HC, 0, 0, 0.5f);
    l->post_ffw_norm = norm_weight(E);
    if (il < HY4_N_LEADING_DENSE) {
        l->ffn_gate = tensor(DS4_TENSOR_Q8_0, 2, E, HY4_N_FF_DENSE, 0, 0.05f);
        l->ffn_up = tensor(DS4_TENSOR_Q8_0, 2, E, HY4_N_FF_DENSE, 0, 0.05f);
        l->ffn_down = tensor(DS4_TENSOR_Q8_0, 2, HY4_N_FF_DENSE, E, 0, 0.05f);
    } else {
        l->ffn_gate_inp = tensor(DS4_TENSOR_F32, 2, E, HY4_N_EXPERT, 0, 0.05f);
        l->ffn_exp_probs_b = tensor(DS4_TENSOR_F32, 1, HY4_N_EXPERT, 0, 0, 0.1f);
        l->ffn_gate_shexp = tensor(DS4_TENSOR_Q4_K, 2, E, FF, 0, 0.05f);
        l->ffn_up_shexp = tensor(DS4_TENSOR_Q4_K, 2, E, FF, 0, 0.05f);
        l->ffn_down_shexp = tensor(DS4_TENSOR_Q6_K, 2, FF, E, 0, 0.05f);
        l->ffn_latent_down = tensor(DS4_TENSOR_Q6_K, 2, E, FF, 0, 0.05f);
        l->ffn_latent_up = tensor(DS4_TENSOR_Q8_0, 2, FF, E, 0, 0.05f);
        l->ffn_gate_exps = tensor(DS4_TENSOR_Q4_K, 3, FF, FF, HY4_N_EXPERT, 0.05f);
        l->ffn_up_exps = tensor(DS4_TENSOR_Q4_K, 3, FF, FF, HY4_N_EXPERT, 0.05f);
        l->ffn_down_exps = tensor(DS4_TENSOR_Q6_K, 3, FF, FF, HY4_N_EXPERT, 0.05f);
    }
    if (ds4_hy4_layer_has_engram(il)) {
        l->engram_pre_gamma = norm_weight(E);
        l->engram_lookup_norm = tensor(DS4_TENSOR_F32, 2, HY4_N_PLE_HEAD_DIM, 2u * HY4_N_PLE_HEADS, 0, 0.1f);
        l->engram_kv = tensor(DS4_TENSOR_Q8_0, 2, FF, (uint64_t)HY4_N_PLE_HEADS * HY4_N_PLE_HEAD_DIM * 20u, 0, 0.05f);
        l->engram_kv_b = tensor(DS4_TENSOR_F32, 2, E, 5, 0, 0.05f);
        l->engram_gate = tensor(DS4_TENSOR_F32, 2, E, HY4_N_HC, 0, 0.05f);
        l->engram_hc_scale = tensor(DS4_TENSOR_F32, 2, E, HY4_N_HC, 0, 0.5f);
    }
    if (!ds4_hy4_layer_is_sparse(il)) return;
    l->indexer_attn_k = tensor(DS4_TENSOR_Q8_0, 2, E, IDXW, 0, 0.05f);
    l->indexer_k_norm = norm_weight(IDXW);
    l->indexer_attn_q_b = tensor(DS4_TENSOR_Q8_0, 2, HY4_N_LORA_Q, HY4_N_INDEXER_HEAD * IDXW, 0, 0.05f);
    l->indexer_proj = tensor(il == 0 ? DS4_TENSOR_Q8_0 : DS4_TENSOR_F32, 2, E, HY4_N_INDEXER_HEAD, 0, 0.05f);
    l->attn_compressor_kv = tensor(DS4_TENSOR_F16, 2, IDXW, IDXW, 0, 0.05f);
    l->attn_compressor_gate = tensor(DS4_TENSOR_F16, 2, IDXW, IDXW, 0, 0.05f);
    l->attn_compressor_ape = tensor(DS4_TENSOR_F32, 2, IDXW, HY4_POOL_RATIO, 0, 0.1f);
    l->attn_compressor_norm = norm_weight(IDXW);
}

static void head_bind(ds4_weights *w) {
    const uint64_t E = HY4_N_EMBD;
    w->output_norm = norm_weight(E);
    w->token_embd = tensor(DS4_TENSOR_Q8_0, 2, E, VOCAB, 0, 0.5f);
    w->output = tensor(DS4_TENSOR_BF16, 2, E, VOCAB, 0, 0.05f);
    w->output_hc_fn = tensor(DS4_TENSOR_F32, 2, HY4_N_HC * E, HY4_N_HC, 0, 0.02f);
    w->output_hc_scale = tensor(DS4_TENSOR_F32, 1, 1, 0, 0, 0.5f);
    w->output_hc_base = tensor(DS4_TENSOR_F32, 1, HY4_N_HC, 0, 0, 0.5f);
}

static bool poison(ds4_gpu_tensor *t, uint64_t bytes) {
    uint8_t *p = malloc(bytes);
    if (p) memset(p, 0xff, bytes);
    const bool ok = p && ds4_gpu_tensor_write(t, 0, p, bytes);
    free(p);
    return ok;
}

static bool poison_scratch(struct ds4_hy4_graph *g) {
    hy4_buf plan[HY4_SCRATCH_MAX];
    const uint32_t n = hy4_scratch_plan(g->ctx, g->cap, g->layer_start, g->layer_end, false, plan);
    bool ok = true;
    for (uint32_t i = 0; ok && i < n; i++) ok = poison(*hy4_field(g, plan[i].field), plan[i].bytes);
    return ok;
}

static bool same_bytes(const uint8_t *x, const uint8_t *y, uint64_t bytes, const char *what, uint32_t r) {
    if (memcmp(x, y, bytes) == 0) return true;
    uint64_t at = 0;
    while (at < bytes && x[at] == y[at]) at++;
    fprintf(stderr, "hy4 batch: session %u's %s differs from the session alone at byte %llu of %llu\n",
            r, what, (unsigned long long)at, (unsigned long long)bytes);
    return false;
}

static bool same_tensor(const ds4_gpu_tensor *a, uint64_t a_off, const ds4_gpu_tensor *b, uint64_t b_off,
                        uint64_t bytes, const char *what, uint32_t r) {
    uint8_t *x = malloc(bytes), *y = malloc(bytes);
    bool ok = x && y && ds4_gpu_tensor_read(a, a_off, x, bytes) && ds4_gpu_tensor_read(b, b_off, y, bytes) &&
              same_bytes(x, y, bytes, what, r);
    free(x);
    free(y);
    return ok;
}

static void random_floats(float *p, uint64_t n, float scale) {
    for (uint64_t i = 0; i < n; i++) p[i] = scale * muse_frand();
}

static bool seed_caches(struct ds4_hy4_graph *const *g, uint32_t n) {
    const struct ds4_hy4_graph *a = g[0];
    bool ok = true;
    for (uint32_t il = a->layer_start; ok && il <= a->layer_end; il++) {
        const ds4_hy4_layer_cache *ca = &a->layer[il];
        ds4_gpu_tensor *ta[] = {ca->ring_latent, ca->ring_rot, ca->pool, ca->pool_carry};
        for (size_t i = 0; ok && i < 4u; i++) {
            if (!ta[i]) continue;
            const uint64_t bytes = ds4_gpu_tensor_bytes(ta[i]);
            const uint64_t elem = i < 2u ? hy4_kv_elem() : sizeof(float);
            uint8_t *p = malloc(bytes);
            for (uint64_t k = 0; p && k < bytes / elem; k++) {
                const float v = 0.5f * muse_frand();
                const uint16_t h = muse_f32_to_f16(v);
                memcpy(p + k * elem, elem == sizeof(h) ? (const void *)&h : (const void *)&v, elem);
            }
            ok = p && ds4_gpu_tensor_write(ta[i], 0, p, bytes);
            for (uint32_t r = 1; ok && r < n; r++) {
                const ds4_hy4_layer_cache *c = &g[r]->layer[il];
                ds4_gpu_tensor *t[] = {c->ring_latent, c->ring_rot, c->pool, c->pool_carry};
                ok = ds4_gpu_tensor_write(t[i], 0, p, bytes);
            }
            free(p);
        }
    }
    return ok;
}

static void engram_shape_set(void) {
    uint32_t compressed = 0;
    for (uint32_t i = 0; i < g_hy4_token_map_n; i++)
        if (g_hy4_token_map[i] >= compressed) compressed = g_hy4_token_map[i] + 1u;
    g_hy4_engram_shape = (ds4_engram_shape){
        .token_map = g_hy4_token_map, .vocab_size = g_hy4_token_map_n, .compressed_vocab_size = compressed,
        .pad_id = g_hy4_token_map[1], .dead = DS4_ENGRAM_DEAD, .cut = false,
        .layers = HY4_N_ENGRAM_TABLES, .ngram = HY4_N_PLE_NGRAM, .heads = HY4_N_PLE_HEADS,
        .multipliers = g_hy4_mult, .primes = g_hy4_primes, .offsets = g_hy4_offs,
        .token_stride = HY4_N_PLE_COLS, .layer_stride = 4096u * HY4_N_PLE_COLS,
    };
}

static void engram_ids_poison(void) {
    memset(g_hy4_eng_ids, 0xff, sizeof(g_hy4_eng_ids));
    memset(g_hy4_eng_valid, 0xff, sizeof(g_hy4_eng_valid));
    memset(g_hy4_eng_any, 0xff, sizeof(g_hy4_eng_any));
}

static int engram_rows_check(void) {
    static uint32_t map[64];
    for (uint32_t i = 0; i < 64u; i++) map[i] = i * 7u + 3u;
    g_hy4_token_map = map;
    g_hy4_token_map_n = 64;
    for (uint32_t i = 0; i < HY4_N_ENGRAM_TABLES * HY4_N_PLE_NGRAM; i++) g_hy4_mult[i] = 1000003ull * (i + 11u);
    for (uint32_t i = 0; i < HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS; i++) {
        g_hy4_primes[i] = 10007u + 2u * i;
        g_hy4_offs[i] = 20000u * i;
    }
    engram_shape_set();
    struct ds4_hy4_graph alone[ENGRAM_ROWS], batch[ENGRAM_ROWS];
    const int hist[ENGRAM_ROWS][2] = {{5, 9}, {-1, 2}, {40, 41}, {7, 7}};
    const int tok[ENGRAM_ROWS] = {12, 30, 63, 4};
    const uint32_t cols = HY4_N_PLE_COLS;
    uint32_t want_ids[ENGRAM_ROWS][HY4_N_ENGRAM_TABLES][HY4_N_PLE_COLS];
    float want_valid[ENGRAM_ROWS][HY4_N_ENGRAM_TABLES][HY4_N_PLE_COLS], want_any[ENGRAM_ROWS][HY4_N_ENGRAM_TABLES];
    for (uint32_t r = 0; r < ENGRAM_ROWS; r++) {
        memset(&alone[r], 0, sizeof(alone[r]));
        alone[r].eng_tail[0] = hist[r][1];
        alone[r].eng_tail[1] = hist[r][0] < 0 ? DS4_ENGRAM_DEAD : hist[r][0];
        batch[r] = alone[r];
        int32_t tail[HY4_N_PLE_NGRAM - 1];
        memcpy(tail, alone[r].eng_tail, sizeof(tail));
        engram_ids_poison();
        if (!hy4_engram_ids_build(&alone[r], &tok[r], 100u + r, 1, 0, tail)) return 1;
        for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
            memcpy(want_ids[r][e], g_hy4_eng_ids + (size_t)e * 4096u * cols, cols * sizeof(uint32_t));
            memcpy(want_valid[r][e], g_hy4_eng_valid + (size_t)e * 4096u * cols, cols * sizeof(float));
            want_any[r][e] = g_hy4_eng_any[(size_t)e * 4096u];
            if (!isfinite(want_any[r][e]) || !isfinite(want_valid[r][e][0]) || want_ids[r][e][0] == 0xffffffffu) {
                fprintf(stderr, "hy4 batch: session %u alone left its Engram row unwritten in table %u\n", r, e);
                return 1;
            }
        }
    }
    engram_ids_poison();
    for (uint32_t r = 0; r < ENGRAM_ROWS; r++) {
        int32_t tail[HY4_N_PLE_NGRAM - 1];
        memcpy(tail, batch[r].eng_tail, sizeof(tail));
        if (!hy4_engram_ids_build(&batch[r], &tok[r], 100u + r, 1, r, tail)) return 1;
    }
    int bad = 0;
    for (uint32_t r = 0; r < ENGRAM_ROWS; r++)
        for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++)
            bad += memcmp(want_ids[r][e], g_hy4_eng_ids + ((size_t)e * 4096u + r) * cols, cols * sizeof(uint32_t)) != 0 ||
                   memcmp(want_valid[r][e], g_hy4_eng_valid + ((size_t)e * 4096u + r) * cols, cols * sizeof(float)) != 0 ||
                   want_any[r][e] != g_hy4_eng_any[(size_t)e * 4096u + r];
    if (bad) {
        fprintf(stderr, "hy4 batch: %d session/table Engram rows built in the batch differ from the session alone\n", bad);
        return 1;
    }
    printf("hy4 batch: each session's Engram ids, built at its own batch row, equal the session alone\n");
    return 0;
}

static int engram_table_open(uint64_t rows) {
    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof(path), "%s/hy4-batch-engram-XXXXXX", dir && dir[0] ? dir : ".");
    const int fd = mkstemp(path);
    if (fd < 0) return -1;
    unlink(path);
    const size_t bytes = (size_t)rows * HY4_N_PLE_HEAD_DIM;
    uint8_t *p = malloc(bytes);
    for (size_t i = 0; p && i < bytes; i++) p[i] = (uint8_t)(muse_rand_u32() & 0xb7u);
    const bool ok = p && pwrite(fd, p, bytes, 0) == (ssize_t)bytes;
    free(p);
    if (ok) return fd;
    close(fd);
    return -1;
}

static ds4_engine *engine_make(ds4_tensor *table) {
    for (uint32_t i = 0; i < HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS; i++) {
        g_hy4_primes[i] = ENGRAM_PRIME;
        g_hy4_offs[i] = ENGRAM_PRIME * i;
    }
    engram_shape_set();
    const uint64_t table_rows = ENGRAM_PRIME * HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS;
    *table = (ds4_tensor){.type = DS4_TENSOR_F32, .ndim = 2, .dim = {HY4_N_PLE_HEAD_DIM, table_rows, 1}};
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (uint32_t il = 0; il < LAYERS; il++) layer_bind(&e->weights.layer[il], il);
    for (uint32_t il = LAYERS; il < HY4_N_TRUNK; il++)
        e->weights.layer[il] = e->weights.layer[ds4_hy4_layer_is_sparse(il) ? 1 : 2];
    head_bind(&e->weights);
    weights_validate_hy4_layout(&e->weights, 0, HY4_N_TRUNK - 1u, true, true);
    e->weights.bound_layer_start = 0;
    e->weights.bound_layer_end = HY4_N_TRUNK - 1u;
    e->model.map = g_arena.base;
    e->model.size = g_arena.used;
    e->model.fd = -1;
    e->model.ngram_fd = engram_table_open(table_rows);
    e->model.ngram_tensor = table;
    e->backend = DS4_BACKEND_METAL;
    e->share_session_prefill_workspace = true;
    g_ds4_family = &ds4_family_hy4;
    if (e->model.ngram_fd >= 0 && ds4_gpu_set_model_map(e->model.map, e->model.size)) return e;
    if (e->model.ngram_fd >= 0) close(e->model.ngram_fd);
    free(e);
    return NULL;
}

static ds4_session *session_new(ds4_engine *e, uint32_t ctx) {
    ds4_session *s = calloc(1, sizeof(*s)), *out = NULL;
    if (!s) return NULL;
    s->engine = e;
    s->ctx_size = (int)ctx;
    return ds4_family_hy4.session.create(&out, s, e, (int)ctx) == 0 ? out : NULL;
}

static bool same_session_state(const struct ds4_hy4_graph *b, const struct ds4_hy4_graph *a, uint32_t r) {
    if (b->pos == a->pos && b->valid == a->valid && memcmp(b->eng_tail, a->eng_tail, sizeof(a->eng_tail)) == 0)
        return true;
    fprintf(stderr, "hy4 batch: session %u's position %u and Engram tail (%d, %d) after the batch hooks "
                    "differ from the session alone (%u, %d, %d)\n", r, b->pos, b->eng_tail[0], b->eng_tail[1], a->pos,
            a->eng_tail[0], a->eng_tail[1]);
    return false;
}

static bool same_rope_state(const struct ds4_hy4_graph *b, const struct ds4_hy4_graph *a, uint32_t r) {
    if (b->mrope == a->mrope && b->chunk_mrope == a->chunk_mrope && b->pos_delta == a->pos_delta &&
        b->rope_pos0 == a->rope_pos0 && memcmp(b->open_pos3, a->open_pos3, sizeof(a->open_pos3)) == 0)
        return true;
    fprintf(stderr, "hy4 batch: session %u's rotary position state differs from the session alone\n", r);
    return false;
}

static bool same_caches(const struct ds4_hy4_graph *b, const struct ds4_hy4_graph *a, uint32_t pos, uint32_t r) {
    bool ok = true;
    for (uint32_t il = a->layer_start; ok && il <= a->layer_end; il++) {
        const ds4_hy4_layer_cache *ca = &a->layer[il], *cb = &b->layer[il];
        const uint64_t slot = pos % ca->ring_rows, e = hy4_kv_elem();
        ok = same_tensor(cb->ring_latent, slot * HY4_N_KV_LORA * e, ca->ring_latent, slot * HY4_N_KV_LORA * e,
                         HY4_N_KV_LORA * e, "latent cache row", r) &&
             same_tensor(cb->ring_rot, slot * HY4_N_ROT * e, ca->ring_rot, slot * HY4_N_ROT * e,
                         HY4_N_ROT * e, "rope cache row", r) &&
             (!ca->pool || (same_tensor(cb->pool, 0, ca->pool, 0, ds4_gpu_tensor_bytes(ca->pool), "key pool", r) &&
                            same_tensor(cb->pool_carry, 0, ca->pool_carry, 0, HY4_POOL_CARRY_BYTES, "pool carry", r)));
    }
    return ok;
}

static bool experts_step(struct ds4_hy4_graph *g, const ds4_engine *e, uint32_t rows) {
    const ds4_layer_weights *l = &e->weights.layer[MOE_LAYER];
    bool ok = ds4_gpu_begin_commands() != 0;
    const hy4_xin x = {g->latent, g->selected, g->weights, false};
    ok = ok && hy4_router(g, &e->model, l, rows, g->selected, g->weights) &&
         hy4_experts(g, &e->model, l, MOE_LAYER, rows, &x, false, false);
    return ds4_gpu_end_commands() != 0 && ok;
}

static int rank_split_check(const ds4_engine *e, struct ds4_hy4_graph *o, struct ds4_hy4_graph **alone, uint32_t n) {
    const uint64_t NE = HY4_N_EXPERT, L = HY4_N_FF_EXP, row = ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP);
    uint8_t *whole = malloc(n * row), *part = malloc(n * row), *sum = malloc(n * row), *one = malloc(row);
    float *router = malloc(n * NE * sizeof(float)), *latent = malloc(n * L * sizeof(float));
    bool ok = whole && part && sum && one && router && latent;
    if (ok) {
        random_floats(router, n * NE, 1.0f);
        random_floats(latent, n * L, 0.5f);
    }
    ok = ok && ds4_gpu_tensor_write(o->router, 0, router, n * NE * sizeof(float)) &&
         ds4_gpu_tensor_write(o->latent, 0, latent, n * L * sizeof(float));
    for (uint32_t world = 1; ok && world <= 2u; world++) {
        memset(sum, 0, n * row);
        for (uint32_t rank = 0; ok && rank < world; rank++) {
            ok = world == 1u || ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL);
            ok = ok && experts_step(o, e, n) && ds4_gpu_tensor_read(o->moe_exact, 0, part, n * row);
            for (uint32_t r = 0; ok && r < n; r++) {
                ok = ds4_gpu_tensor_write(alone[r]->router, 0, router + r * NE, NE * sizeof(float)) &&
                     ds4_gpu_tensor_write(alone[r]->latent, 0, latent + r * L, L * sizeof(float)) &&
                     experts_step(alone[r], e, 1) && ds4_gpu_tensor_read(alone[r]->moe_exact, 0, one, row);
                if (ok && memcmp(one, part + r * row, row) != 0) {
                    fprintf(stderr, "hy4 batch: session %u's expert partial on rank %u of %u differs from the "
                                    "session alone\n", r, rank, world);
                    ok = false;
                }
            }
            if (world > 1u) ds4_gpu_tp_shutdown();
            for (uint32_t r = 0; ok && r < n; r++) {
                uint64_t *dst = (uint64_t *)(sum + r * row);
                const uint64_t *src = (const uint64_t *)(part + r * row);
                int8_t *dh = (int8_t *)(dst + L);
                const int8_t *sh = (const int8_t *)(src + L);
                for (uint32_t i = 0; i < L; i++) {
                    const uint64_t low = dst[i] + src[i];
                    dh[i] = (int8_t)(dh[i] + sh[i] + (low < dst[i]));
                    dst[i] = low;
                }
            }
        }
        if (ok && world == 1u) memcpy(whole, sum, n * row);
        if (ok && memcmp(whole, sum, n * row) != 0) {
            fprintf(stderr, "hy4 batch: %u ranks' expert partials of a %u-session batch do not sum to one machine's\n",
                    world, n);
            ok = false;
        }
    }
    free(whole);
    free(part);
    free(sum);
    free(one);
    free(router);
    free(latent);
    if (!ok) return 1;
    printf("hy4 batch: %u sessions' expert partials on each of two mirrored ranks equal each session alone on that "
           "rank, and sum to one machine's\n", n);
    return 0;
}

static uint32_t case_pos(uint32_t r, uint32_t ctx) {
    return (r * 523u + 3u) % (ctx - 1u);
}

static bool steering_set(ds4_steering *st, uint32_t vector, float attn, float ffn) {
    const uint64_t n = (uint64_t)HY4_N_TRUNK * HY4_N_EMBD;
    float *dirs = calloc(n, sizeof(*dirs));
    if (!dirs) return false;
    for (uint32_t il = 0; il < HY4_N_TRUNK; il++)
        for (uint32_t i = 0; i < 16u; i++) {
            const uint32_t d = (il * 23u + vector * 73u + i * 193u) % HY4_N_EMBD;
            dirs[(uint64_t)il * HY4_N_EMBD + d] = i & 1u ? -0.25f : 0.25f;
        }
    *st = (ds4_steering){.dirs = ds4_gpu_tensor_alloc(n * sizeof(*dirs)), .attn_scale = attn, .ffn_scale = ffn};
    const bool ok = st->dirs && ds4_gpu_tensor_write(st->dirs, 0, dirs, n * sizeof(*dirs));
    free(dirs);
    return ok;
}

static bool case_steering(ds4_session *s, struct ds4_hy4_graph *alone, uint32_t r) {
    static const struct { uint32_t vector; float attn, ffn; } profiles[] = {
        {0, 0.75f, -0.5f},
        {0, 0.0f, 0.0f},
        {1, 0.75f, -0.5f},
        [STEERING_CONTROL] = {0, 0.75f, 1.25f},
        {1, -0.75f, 0.0f},
        {1, 0.0f, 1.25f},
    };
    if (r == GROUPED - 1u) r = 5u;
    if (r >= sizeof(profiles) / sizeof(profiles[0])) return true;
    return steering_set(&alone->steer, profiles[r].vector, profiles[r].attn, profiles[r].ffn) &&
           steering_set(&s->hy4_graph->steer, profiles[r].vector, profiles[r].attn, 0.0f) &&
           ds4_session_set_directional_steering_ffn(s, profiles[r].ffn) == 0;
}

static bool steering_owner_check(ds4_engine *e, struct ds4_hy4_graph *control, const ds4_steering *owner,
                                 int tok, uint32_t pos, const float *want) {
    const uint64_t bytes = (uint64_t)VOCAB * sizeof(float);
    float *wrong = malloc(bytes);
    control->steer = *owner;
    control->steer.dirs = ds4_gpu_tensor_view(owner->dirs, 0, ds4_gpu_tensor_bytes(owner->dirs));
    bool ok = wrong && control->steer.dirs &&
              hy4_forward(control, e, &tok, 1, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, wrong);
    if (ok && memcmp(want, wrong, bytes) == 0) {
        fprintf(stderr, "hy4 batch: the steering oracle did not distinguish the owner's FFN scale\n");
        ok = false;
    }
    free(wrong);
    return ok;
}

static bool steering_failure_check(ds4_engine *e, ds4_decode_item *items, uint32_t n) {
    ds4_steering *bad = &items[n - 1u].session->hy4_graph->steer;
    bad->dirs = ds4_gpu_tensor_alloc(sizeof(float));
    bad->ffn_scale = 1.0f;
    if (!bad->dirs || !ds4_gpu_begin_commands()) return false;
    ds4_batch_paths paths = {0};
    const bool rejected = !ds4_family_hy4.batch.encode(items, (int)n, e, NULL, NULL, 0, &paths);
    const bool ok = ds4_gpu_end_commands() && rejected;
    if (!ok) fprintf(stderr, "hy4 batch: invalid FFN steering did not fail the batch cleanly\n");
    return ok;
}

static bool case_previous_image(ds4_engine *e, struct ds4_hy4_graph *a, struct ds4_hy4_graph *b, uint32_t *pos) {
    float embeddings[4u * HY4_N_EMBD];
    random_floats(embeddings, sizeof(embeddings) / sizeof(embeddings[0]), 0.03f);
    const ds4_vision_span image = {
        .token_start = HY4_POOL_RATIO - 1u,
        .embedding = {.data = embeddings, .token_count = 4, .grid_width = 2, .grid_height = 2},
    };
    const int tokens[] = {1, 2, 3, 5, 5, 5, 5};
    struct ds4_hy4_graph *graphs[] = {a, b};
    for (uint32_t i = 0; i < 2u; i++) {
        struct ds4_hy4_graph *g = graphs[i];
        g->vis_spans = &image;
        g->vis_span_count = 1;
        const bool ok = hy4_forward(g, e, tokens, sizeof(tokens) / sizeof(tokens[0]), 0, 0, HY4_N_TRUNK - 1u,
                                    NULL, NULL, NULL);
        g->vis_spans = NULL;
        g->vis_span_count = 0;
        if (!ok || !g->mrope || g->pos_delta != -2) return false;
    }
    *pos = a->pos;
    return true;
}

static int case_run(ds4_engine *e, uint32_t n, uint32_t ctx, const char *what, bool ranks, bool steering,
                    bool mixed_image) {
    const uint64_t V = (uint64_t)VOCAB * sizeof(float);
    ds4_session **sessions = calloc(n, sizeof(*sessions));
    ds4_decode_item *items = calloc(n, sizeof(*items));
    struct ds4_hy4_graph **alone = calloc(n, sizeof(*alone));
    struct ds4_hy4_graph *control = NULL;
    uint32_t *pos = calloc(n, sizeof(*pos));
    int *tok = calloc(n, sizeof(*tok));
    float *want = malloc(n * V);
    bool ok = sessions && items && alone && pos && tok && want;
    for (uint32_t r = 0; ok && r < n; r++) {
        const bool owner_row = mixed_image && r == 1u;
        const uint32_t row_ctx = owner_row ? 2u * SMALL_CTX : ctx;
        alone[r] = hy4_graph_alloc(row_ctx, 0, HY4_N_TRUNK - 1u, e, r && !owner_row ? alone[0] : NULL);
        sessions[r] = session_new(e, row_ctx);
        struct ds4_hy4_graph *g = sessions[r] ? sessions[r]->hy4_graph : NULL;
        const struct ds4_hy4_graph *ws = e->session_workspace;
        const bool control_row = steering && n == BATCH && r == STEERING_CONTROL;
        if (control_row) control = hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, alone[0]);
        struct ds4_hy4_graph *seeds[] = {alone[r], g, control};
        ok = alone[r] && g && ws && (owner_row ? g->owns_scratch : !g->owns_scratch && g->x == ws->x) &&
             (r || poison_scratch(alone[0])) && (r || poison_scratch(g)) && poison(g->logits, V) &&
             (!control_row || control) && seed_caches(seeds, control_row ? 3u : 2u) &&
             (!steering || case_steering(sessions[r], alone[r], r));
        if (!ok) {
            fprintf(stderr, "hy4 batch: session %u of %u could not be made, or did not borrow the workspace\n", r, n);
            break;
        }
        pos[r] = case_pos(r, row_ctx);
        tok[r] = (int)((r * 13u + 5u) % 80u);
        alone[r]->eng_tail[0] = (int32_t)((r * 11u + 3u) % 64u);
        alone[r]->eng_tail[1] = r % 5u == 4u ? DS4_ENGRAM_DEAD : (int32_t)(r * 5u % 64u);
        memcpy(g->eng_tail, alone[r]->eng_tail, sizeof(g->eng_tail));
        if (mixed_image && r == SMALL_CTX && !case_previous_image(e, alone[r], g, &pos[r])) {
            fprintf(stderr, "hy4 batch: could not condition session %u on the preceding image\n", r);
            ok = false;
            break;
        }
        alone[r]->pos = g->pos = pos[r];
        if (control_row) {
            memcpy(control->eng_tail, g->eng_tail, sizeof(g->eng_tail));
            control->pos = pos[r];
        }
        g->valid = true;
        sessions[r]->checkpoint.len = pos[r];
        sessions[r]->checkpoint_valid = true;
        items[r] = (ds4_decode_item){sessions[r], tok[r]};
        ok = ds4_family_hy4.batch.session_ok(sessions[r], e);
        if (!ok) fprintf(stderr, "hy4 batch: the family refused session %u of %u\n", r, n);
    }
    if (ok && mixed_image) {
        const struct ds4_hy4_graph *owner = hy4_batch_owner(items, (int)n);
        ok = n == SMALL_CTX + 1u && owner == sessions[1]->hy4_graph && owner->cap == 2u * SMALL_CTX &&
             sessions[SMALL_CTX]->hy4_graph->cap == SMALL_CTX;
        if (!ok) fprintf(stderr, "hy4 batch: mixed image fixture did not put row %u beyond its own position capacity\n",
                         SMALL_CTX);
    }
    for (uint32_t r = 0; ok && r < n; r++)
        ok = hy4_forward(alone[r], e, &tok[r], 1, pos[r], 0, HY4_N_TRUNK - 1u, NULL, NULL, want + (uint64_t)r * VOCAB);
    if (ok && control) {
        const ds4_steering *owner = &hy4_batch_owner(items, (int)n)->steer;
        ok = steering_owner_check(e, control, owner, tok[STEERING_CONTROL], pos[STEERING_CONTROL],
                                 want + (uint64_t)STEERING_CONTROL * VOCAB);
    }
    if (ok && n > 1u) ok = ds4_sessions_eval_batch_metal_supported(items, (int)n, e);
    ds4_batch_paths paths = {0};
    ok = ok && ds4_gpu_begin_commands() != 0 && ds4_family_hy4.batch.encode(items, (int)n, e, NULL, NULL, 0, &paths);
    ok = ds4_gpu_end_commands() != 0 && ok;
    ok = ok && ds4_family_hy4.batch.read_logits(items, (int)n, e, NULL, &paths);
    for (uint32_t r = 0; ok && r < n; r++) ds4_family_hy4.batch.committed(sessions[r], pos[r], false, &paths);
    if (!ok) fprintf(stderr, "hy4 batch: a GPU step of the %u-session %s failed\n", n, what);
    for (uint32_t r = 0; ok && r < n; r++)
        ok = same_bytes((const uint8_t *)sessions[r]->logits, (const uint8_t *)(want + (uint64_t)r * VOCAB), V,
                        "logits", r) &&
             same_session_state(sessions[r]->hy4_graph, alone[r], r) &&
             same_rope_state(sessions[r]->hy4_graph, alone[r], r) &&
             same_caches(sessions[r]->hy4_graph, alone[r], pos[r], r);
    if (ok)
        printf("hy4 batch: %u sessions decoded as one batch (%s) equal each decoded alone, bit for bit: logits read "
               "by the hook, every layer's caches and key pools, position and Engram history\n", n, what);
    int rc = ok ? 0 : 1;
    if (ok && ranks) rc = rank_split_check(e, hy4_batch_owner(items, (int)n), alone, n);
    if (!rc && control && !steering_failure_check(e, items, n)) rc = 1;
    hy4_graph_free(control);
    for (uint32_t r = 0; sessions && r < n; r++) ds4_session_free(sessions[r]);
    for (uint32_t r = n; alone && r-- > 0;) hy4_graph_free(alone[r]);
    free(sessions);
    free(items);
    free(alone);
    free(pos);
    free(tok);
    free(want);
    return rc;
}

static bool worker_logits_check(ds4_engine *e) {
    struct ds4_hy4_graph g[2] = {{.tp_experts_only = true}, {.tp_experts_only = true}};
    float *logits = malloc(2u * VOCAB * sizeof(*logits));
    if (!logits) return false;
    for (uint32_t i = 0; i < 2u * VOCAB; i++) logits[i] = 0.5f;
    ds4_session sessions[] = {
        {.engine = e, .hy4_graph = &g[0], .logits = logits},
        {.engine = e, .hy4_graph = &g[1], .logits = logits + VOCAB},
    };
    ds4_decode_item items[] = {{&sessions[0], 5}, {&sessions[1], 6}};
    ds4_batch_paths paths = {0};
    FILE *fp = tmpfile();
    char err[256] = "";
    bool ok = fp && ds4_family_hy4.batch.read_logits(items, 2, e, NULL, &paths);
    for (uint32_t i = 0; ok && i < 2u; i++) {
        ds4_family_hy4.batch.committed(&sessions[i], 0, false, &paths);
        ok = ds4_session_payload_write_logits(&sessions[i], fp, err, sizeof(err)) == 0;
    }
    for (uint32_t i = 0; ok && i < 2u * VOCAB; i++) ok = logits[i] == 0.5f;
    uint64_t remaining = 2u * VOCAB * sizeof(*logits);
    ok = ok && fseek(fp, 0, SEEK_SET) == 0;
    for (uint32_t i = 0; ok && i < 2u; i++) {
        sessions[i].logits_behind = false;
        ok = ds4_session_payload_read_logits(&sessions[i], fp, &remaining, err, sizeof(err)) == 0 &&
             sessions[i].logits_behind;
    }
    ok = ok && remaining == 0;
    if (fp) fclose(fp);
    free(logits);
    if (!ok) fprintf(stderr, "hy4 batch: expert-only worker read or advertised fresh logits: %s\n", err);
    return ok;
}

static bool batch_logits_continuation(ds4_engine *e) {
    enum { N = 3, RESTORE = 1 };
    const size_t bytes = VOCAB * sizeof(float);
    ds4_session *batch[N] = {0}, *alone[N] = {0}, *restore = NULL;
    char err[256] = "";
    bool ok = true;
    for (int r = 0; ok && r < N; r++) {
        int token = 19 + r;
        const ds4_tokens prefix = {.v = &token, .len = 1};
        batch[r] = session_new(e, SMALL_CTX);
        alone[r] = session_new(e, SMALL_CTX);
        ok = batch[r] && alone[r] &&
             ds4_session_sync(batch[r], &prefix, err, sizeof(err)) == 0 &&
             ds4_session_sync(alone[r], &prefix, err, sizeof(err)) == 0;
    }
    for (int step = 0; ok && step < 2; step++) {
        ds4_decode_item items[N];
        for (int i = 0; ok && i < N; i++) {
            const int r = (i + step) % N;
            const int token = 11 * (1 + step) + r;
            items[i] = (ds4_decode_item){batch[r], token};
            ok = ds4_session_eval(alone[r], token, err, sizeof(err)) == 0;
        }
        ok = ok && ds4_sessions_eval_batch_metal_supported(items, N, e) &&
             ds4_sessions_eval_batch_native(items, N, e, NULL, NULL, err, sizeof(err)) == 0;
        for (int r = 0; ok && r < N; r++) {
            ok = same_bytes((const uint8_t *)batch[r]->logits, (const uint8_t *)alone[r]->logits, bytes,
                            "batch logits with reordered sessions", r);
        }
        if (ok && step == 0) {
            FILE *fp = tmpfile();
            const uint64_t payload_bytes = ds4_session_payload_bytes(batch[RESTORE]);
            restore = session_new(e, SMALL_CTX);
            ok = fp && restore && payload_bytes &&
                 ds4_session_save_payload(batch[RESTORE], fp, err, sizeof(err)) == 0 &&
                 fseek(fp, 0, SEEK_SET) == 0 &&
                 ds4_session_load_payload(restore, fp, payload_bytes, err, sizeof(err)) == 0 &&
                 !restore->logits_behind &&
                 same_bytes((const uint8_t *)restore->logits, (const uint8_t *)alone[RESTORE]->logits, bytes,
                            "restored batch logits", RESTORE);
            if (fp) fclose(fp);
            if (ok) {
                ds4_session_free(batch[RESTORE]);
                batch[RESTORE] = restore;
                restore = NULL;
            }
        }
    }
    ok = ok && ds4_session_eval(batch[RESTORE], 42, err, sizeof(err)) == 0 &&
         ds4_session_eval(alone[RESTORE], 42, err, sizeof(err)) == 0 &&
         same_bytes((const uint8_t *)batch[RESTORE]->logits, (const uint8_t *)alone[RESTORE]->logits, bytes,
                    "standalone logits after native batching", RESTORE);
    ds4_session_free(restore);
    for (int r = 0; r < N; r++) {
        ds4_session_free(batch[r]);
        ds4_session_free(alone[r]);
    }
    if (!ok) fprintf(stderr, "hy4 batch: batch logits did not survive shuffled continuation and restore: %s\n", err);
    return ok;
}

static int workspace_lifetime_check(ds4_engine *e, uint32_t ctx) {
    struct ds4_hy4_graph *holder = e->session_workspace;
    if (!holder || e->session_workspace_users != 0) {
        fprintf(stderr, "hy4 batch: the shared workspace did not outlive the engine's last session\n");
        return 1;
    }
    ds4_session *again = session_new(e, ctx);
    const bool lent = again && e->session_workspace == holder && e->session_workspace_users == 1 &&
                      !again->hy4_graph->owns_scratch && again->hy4_graph->x == holder->x;
    ds4_session_free(again);
    if (!lent) {
        fprintf(stderr, "hy4 batch: a session made after the last one ended did not borrow the kept workspace\n");
        return 1;
    }
    hy4_buf plan[HY4_SCRATCH_MAX];
    const uint32_t n = hy4_scratch_plan(holder->ctx, holder->cap, holder->layer_start, holder->layer_end, false, plan);
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < n; i++) bytes += plan[i].bytes;
    const uint64_t before = ds4_gpu_current_allocated_size();
    ds4_engine_session_workspace_free(e);
    const bool committed = ds4_gpu_begin_commands() != 0 && ds4_gpu_end_commands() != 0;
    const uint64_t after = ds4_gpu_current_allocated_size();
    if (!committed) {
        fprintf(stderr, "hy4 batch: the command batch that commits the residency set's removals failed\n");
        return 1;
    }
    if (e->session_workspace || after > before || before - after < bytes) {
        fprintf(stderr, "hy4 batch: closing the engine's workspace released %lld of its %llu bytes\n",
                (long long)(before - after), (unsigned long long)bytes);
        return 1;
    }
    printf("hy4 batch: the shared workspace outlives every session, is lent to the next one, and is freed "
           "with the engine\n");
    return 0;
}

static bool early_step(struct ds4_hy4_graph *g, ds4_engine *e, const int *tok, uint32_t rows, uint32_t pos,
                       int early, float *logits) {
    g_hy4_engram_early = early;
    const bool ok = hy4_forward(g, e, tok, rows, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, logits);
    g_hy4_engram_early = -1;
    return ok;
}

static int engram_early_check(ds4_engine *e, uint32_t ctx) {
    const uint64_t V = (uint64_t)VOCAB * sizeof(float);
    struct ds4_hy4_graph *a = hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, NULL);
    struct ds4_hy4_graph *b = a ? hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, a) : NULL;
    float *la = malloc(V), *lb = malloc(V);
    const uint32_t pos = 301;
    const int one[1] = { 17 }, three[3] = { 5, 42, 63 };
    struct ds4_hy4_graph *seeds[] = {a, b};
    bool ok = a && b && la && lb && seed_caches(seeds, 2u);
    if (ok) {
        a->pos = b->pos = pos;
        a->valid = b->valid = true;
        a->eng_tail[0] = b->eng_tail[0] = 9;
        a->eng_tail[1] = b->eng_tail[1] = 31;
    }
    ok = ok && early_step(a, e, one, 1, pos, 0, la) && early_step(b, e, one, 1, pos, 1, lb) &&
         same_bytes((const uint8_t *)lb, (const uint8_t *)la, V, "one-row logits with the Engram reads started early", 0) &&
         same_session_state(b, a, 0) && same_caches(b, a, pos, 0);
    ok = ok && early_step(a, e, three, 3, pos + 1u, 0, la) && early_step(b, e, three, 3, pos + 1u, 1, lb) &&
         same_bytes((const uint8_t *)lb, (const uint8_t *)la, V, "three-row logits with the Engram reads started early",
                    0) &&
         same_session_state(b, a, 0);
    for (uint32_t r = 0; ok && r < 3u; r++) ok = same_caches(b, a, pos + 1u + r, 0);
    if (b) hy4_graph_free(b);
    if (a) hy4_graph_free(a);
    free(la);
    free(lb);
    if (!ok) return 1;
    printf("hy4 batch: a decode step and a three-row step with the Engram reads started at the step's start "
           "(DS4_HY4_ENGRAM_EARLY) equal the staging at layer 1, bit for bit: logits, Engram history and caches\n");
    return 0;
}

typedef struct {
    ds4_session *session;
    FILE *file;
    char err[256];
    uint64_t bytes;
    bool cancel;
} hy4_progress_snapshot;

static void stage_snapshot_progress(void *ud, const char *event, int current, int total) {
    hy4_progress_snapshot *p = ud;
    if (strcmp(event, "prefill_chunk") || current != total - 1) return;
    const uint64_t bytes = ds4_session_payload_bytes(p->session);
    if (bytes && ds4_session_save_payload(p->session, p->file, p->err, sizeof(p->err)) == 0) p->bytes = bytes;
}

static bool stage_snapshot_cancel(void *ud) {
    const hy4_progress_snapshot *p = ud;
    return p->cancel && p->bytes != 0;
}

static int stage_snapshot_advance(void *ud, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                                  char *err, size_t errlen) {
    (void)ud;
    if (upto != chunk + 1u || ds4_session_pos(s) != 0 ||
        ds4_session_eval_layer_slice(s, tokens, chunk, 0, 0, HY4_N_TRUNK - 1u,
                                     NULL, NULL, false, NULL, err, errlen) != 0)
        return 1;
    ds4_session_report_progress(s, "prefill_chunk", (int)chunk, (int)upto);
    return 0;
}

static bool stage_output_logits_check(ds4_session *s, ds4_session *reference, const ds4_tokens *one) {
    const uint32_t last = HY4_N_TRUNK - 1u;
    const size_t bytes = VOCAB * sizeof(float);
    float *external = malloc(bytes);
    FILE *shard = tmpfile();
    char err[256] = "";
    ds4_session_invalidate(reference);
    bool ok = external && shard && ds4_session_sync(reference, one, err, sizeof(err)) == 0;
    for (int own = 0; ok && own < 2; own++) {
        ds4_session_invalidate(s);
        s->logits[0] = FLT_MAX;
        float *out = own ? s->logits : external;
        ok = ds4_session_eval_layer_slice(s, one->v, 1, 0, 0, last, NULL, NULL, true, out, err, sizeof(err)) == 0 &&
             (own || s->logits[0] == FLT_MAX) &&
             same_bytes((const uint8_t *)out, (const uint8_t *)reference->logits, bytes, "stage output", own) &&
             ds4_session_sync(s, one, err, sizeof(err)) == 0 && ds4_session_sync_start(s) == own &&
             same_bytes((const uint8_t *)s->logits, (const uint8_t *)reference->logits, bytes, "stage session logits", own);
    }
    const uint64_t shard_bytes = ok ? ds4_session_layer_payload_bytes(s, 0, last) : 0;
    ok = shard_bytes && ds4_session_save_layer_payload(s, shard, 0, last, err, sizeof(err)) == 0 &&
         fseek(shard, 0, SEEK_SET) == 0;
    if (ok) {
        s->logits[0] = FLT_MAX;
        ok = ds4_session_load_layer_payload(s, shard, shard_bytes, one->v, 1, 0, last, err, sizeof(err)) == 0 &&
             ds4_session_sync(s, one, err, sizeof(err)) == 0 && ds4_session_sync_start(s) == 0 &&
             same_bytes((const uint8_t *)s->logits, (const uint8_t *)reference->logits, bytes, "shard session logits", 0);
    }
    if (shard) fclose(shard);
    free(external);
    if (!ok) fprintf(stderr, "hy4 batch: stage logits ownership or shard restore failed: %s\n", err);
    return ok;
}

static int stage_progress_logits_check(ds4_engine *e) {
    const size_t bytes = VOCAB * sizeof(float);
    ds4_session *s = session_new(e, SMALL_CTX + 2u), *reference = session_new(e, SMALL_CTX + 2u);
    float *want = malloc(2u * bytes);
    int tokens[SMALL_CTX + 1u];
    for (int i = 0; i <= SMALL_CTX; i++) tokens[i] = 17 + i % 7;
    const ds4_tokens prompt = {.v = tokens, .len = SMALL_CTX + 1}, prefix = {.v = tokens, .len = SMALL_CTX};
    char err[256] = "";
    bool ok = s && reference && want && ds4_session_prefill_chunk(s) == prefix.len &&
              ds4_session_sync(reference, &prefix, err, sizeof(err)) == 0;
    if (ok) {
        memcpy(want, reference->logits, bytes);
        ok = ds4_session_sync(reference, &prompt, err, sizeof(err)) == 0;
        if (ok) memcpy(want + VOCAB, reference->logits, bytes);
    }
    for (int cancel = 0; ok && cancel < 2; cancel++) {
        hy4_progress_snapshot p = {.session = s, .file = tmpfile(), .cancel = cancel != 0};
        ds4_session_invalidate(s);
        for (uint32_t i = 0; i < VOCAB; i++) s->logits[i] = FLT_MAX;
        ds4_session_set_progress(s, stage_snapshot_progress, &p);
        ds4_session_set_cancel(s, stage_snapshot_cancel, &p);
        ds4_engine_set_prefill_helper(e, stage_snapshot_advance, NULL);
        const int rc = p.file ? ds4_session_sync(s, &prompt, err, sizeof(err)) : 1;
        ds4_engine_set_prefill_helper(e, NULL, NULL);
        ds4_session_set_cancel(s, NULL, NULL);
        ds4_session_set_progress(s, NULL, NULL);
        ok = p.bytes && rc == (cancel ? DS4_SESSION_SYNC_INTERRUPTED : 0) &&
             ds4_session_pos(s) == (cancel ? prefix.len : prompt.len) &&
             ds4_session_sync_start(s) == (cancel ? -1 : prefix.len);
        if (ok && !cancel) {
            ok = same_bytes((const uint8_t *)s->logits, (const uint8_t *)(want + VOCAB), bytes,
                            "completed helper logits", 0);
            for (int extend = 1; ok && extend >= 0; extend--) {
                ok = fseek(p.file, 0, SEEK_SET) == 0 &&
                     ds4_session_load_payload(reference, p.file, p.bytes, err, sizeof(err)) == 0 &&
                     ds4_session_pos(reference) == prefix.len && reference->logits_behind;
                if (ok && extend)
                    ok = ds4_session_sync(reference, &prompt, err, sizeof(err)) == 0 &&
                         ds4_session_sync_start(reference) == prefix.len &&
                         same_bytes((const uint8_t *)reference->logits, (const uint8_t *)(want + VOCAB), bytes,
                                    "extended snapshot logits", 0);
            }
        }
        ds4_session *resumed = cancel ? s : reference;
        ok = ok && ds4_session_sync(resumed, &prefix, err, sizeof(err)) == 0 &&
             ds4_session_sync_start(resumed) == 0 &&
             same_bytes((const uint8_t *)resumed->logits, (const uint8_t *)want, bytes, "resumed prefix logits", cancel);
        if (p.file) fclose(p.file);
        if (!ok) fprintf(stderr, "hy4 batch: progress checkpoint (cancel=%d) failed: %s %s\n", cancel, p.err, err);
    }
    const ds4_tokens one = {.v = tokens, .len = 1};
    ok = ok && stage_output_logits_check(s, reference, &one);
    free(want);
    ds4_session_free(reference);
    ds4_session_free(s);
    ds4_engine_session_workspace_free(e);
    if (ok) puts("hy4 batch: progress checkpoints and stage logits preserve exact-prefix reuse");
    return !ok;
}

static bool verify_router_fallback_check(const ds4_engine *e) {
    enum { ROWS = DS4_SPEC_WINDOW_CHUNK, IN = HY4_N_EMBD, OUT = HY4_N_EXPERT };
    const ds4_tensor *router = e->weights.layer[MOE_LAYER].ffn_gate_inp;
    float input[ROWS * IN], verified[ROWS * OUT], decoded[ROWS * OUT];
    random_floats(input, ROWS * IN, 0.1f);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(sizeof(verified));
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(sizeof(decoded));
    bool ok = x && y && ref && ds4_gpu_tensor_write(x, 0, input, sizeof(input)) &&
              poison(y, sizeof(verified)) && poison(ref, sizeof(decoded));
    for (uint32_t r = 0; ok && r < ROWS; r++) {
        ds4_gpu_tensor *xi = metal_graph_tensor_row_view(x, r, IN);
        ds4_gpu_tensor *yi = metal_graph_tensor_row_view(ref, r, OUT);
        ok = xi && yi && hy4_mm(yi, &e->model, router, xi, 1);
        ds4_gpu_tensor_free(xi);
        ds4_gpu_tensor_free(yi);
    }
    ds4_gpu_set_verify_rows_exact(ROWS);
    if (ok) ok = hy4_mm(y, &e->model, router, x, ROWS);
    ds4_gpu_set_verify_rows_exact(0);
    ok = ok && ds4_gpu_tensor_read(y, 0, verified, sizeof(verified)) &&
         ds4_gpu_tensor_read(ref, 0, decoded, sizeof(decoded)) &&
         same_bytes((const uint8_t *)verified, (const uint8_t *)decoded, sizeof(verified), "DFly2 router rows", 0);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(ref);
    if (!ok) fprintf(stderr, "hy4 batch: exact DFly2 router fallback failed\n");
    return ok;
}

int main(int argc, char **argv) {
    hy4_shape_set();
    if (engram_rows_check()) return 1;
    if (argc == 2 && strcmp(argv[1], "--cpu") == 0) return 0;
    if (!muse_arena_open(&g_arena, (uint64_t)8 << 30)) return 1;
    ds4_tensor table;
    ds4_engine *e = engine_make(&table);
    if (!e) return 1;
    char what[64];
    for (uint32_t n = 1; n <= BATCH; n++) {
        snprintf(what, sizeof(what), n == BATCH ? "%u rows with mixed steering" : "%u rows", n);
        if (case_run(e, n, CTX, what, n == BATCH, n == BATCH, false)) return 1;
    }
    if (!worker_logits_check(e) || !batch_logits_continuation(e) ||
        case_run(e, DS4_SESSION_BATCH_ROWS, CTX, "full head chunk", false, false, false))
        return 1;
    if (case_run(e, 16, CTX, "sixteen sessions across head chunks", true, true, false)) return 1;
    setenv("DS4_METAL_DISABLE_F32_MV_TOK", "1", 1);
    const bool fallback = verify_router_fallback_check(e) &&
        case_run(e, BATCH, CTX, "F32 rows a row at a time", false, false, false) == 0;
    unsetenv("DS4_METAL_DISABLE_F32_MV_TOK");
    if (!fallback) return 1;
    if (case_run(e, GROUPED, SMALL_CTX, "two steered groups past the workspace's rows", false, true, false)) return 1;
    if (case_run(e, GROUPED, SMALL_CTX, "previous image beyond its own workspace's rows", false, false, true)) return 1;
    if (engram_early_check(e, CTX)) return 1;
    if (workspace_lifetime_check(e, SMALL_CTX)) return 1;
    if (stage_progress_logits_check(e)) return 1;
    return 0;
}
