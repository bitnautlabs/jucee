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

static int engram_table_open(uint64_t rows);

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
    {
        enum { N_TABLE = 256u, N_QUERY = 24u };
        const int fd = engram_table_open(N_TABLE);
        if (fd < 0) return 1;
        struct hy4_engram_cache *cache = hy4_engram_cache_alloc(fd, 0, N_TABLE);
        const ds4_disk_rows_source src = {
            .table = { fd, 0, N_TABLE, HY4_N_PLE_HEAD_DIM },
            .out_width = HY4_N_PLE_HEAD_DIM,
            .decode = hy4_engram_decode_block,
        };
        uint32_t ids[N_QUERY];
        for (uint32_t i = 0; i < N_QUERY; i++) ids[i] = (i * 37u + (i & 3u) * 11u) % N_TABLE;
        ids[5] = ids[1];
        ids[13] = ids[1];
        float want[N_QUERY * HY4_N_PLE_HEAD_DIM], cold[N_QUERY * HY4_N_PLE_HEAD_DIM], warm[N_QUERY * HY4_N_PLE_HEAD_DIM];
        memset(cold, 0x7f, sizeof(cold));
        memset(warm, 0x7f, sizeof(warm));
        const bool cache_ok = cache &&
            ds4_disk_rows_read(&src, ids, N_QUERY, want, 16, 8) &&
            hy4_engram_rows_read(cache, &src, ids, N_QUERY, cold) &&
            memcmp(want, cold, sizeof(want)) == 0 &&
            hy4_engram_rows_read(cache, &src, ids, N_QUERY, warm) &&
            memcmp(want, warm, sizeof(want)) == 0;
        hy4_engram_cache_free(cache);
        close(fd);
        if (!cache_ok) {
            fprintf(stderr, "hy4 batch: cached Engram row decode differed from direct disk read\n");
            return 1;
        }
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
    const int saved_moe_tiled = g_hy4_moe_tiled;
    g_hy4_moe_tiled = 0;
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
    g_hy4_moe_tiled = saved_moe_tiled;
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
    const int saved_moe_tiled = g_hy4_moe_tiled;
    g_hy4_moe_tiled = 0;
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
    g_hy4_moe_tiled = saved_moe_tiled;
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
                      !again->hy4_graph->owns_scratch && again->hy4_graph->x == holder->x &&
                      holder->eng_cache != NULL && again->hy4_graph->eng_cache == holder->eng_cache;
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

static void session_seed_pos(ds4_session *s, uint32_t pos) {
    s->hy4_graph->pos = pos;
    s->hy4_graph->valid = true;
    s->checkpoint.len = 0;
    for (uint32_t i = 0; i < pos; i++) token_vec_push(&s->checkpoint, 1);
    s->checkpoint_valid = true;
}

static double max_rel_err_f32(const float *got, const float *ref, uint64_t n) {
    double max_abs = 0.0, max_diff = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        const double a = fabs((double)ref[i]);
        const double d = fabs((double)got[i] - (double)ref[i]);
        if (a > max_abs) max_abs = a;
        if (d > max_diff) max_diff = d;
    }
    return max_diff / (max_abs > 1e-6 ? max_abs : 1.0);
}

static void compact_sum_add(uint8_t *dst_row, const uint8_t *src_row, uint32_t dim) {
    uint64_t *dst = (uint64_t *)(void *)dst_row;
    const uint64_t *src = (const uint64_t *)(const void *)src_row;
    int8_t *dh = (int8_t *)(dst + dim);
    const int8_t *sh = (const int8_t *)(src + dim);
    for (uint32_t i = 0; i < dim; i++) {
        const uint64_t low = dst[i] + src[i];
        dh[i] = (int8_t)(dh[i] + sh[i] + (low < dst[i]));
        dst[i] = low;
    }
}

static int moe_tiled_check(ds4_engine *e) {
    const uint64_t NE = HY4_N_EXPERT, L = HY4_N_FF_EXP, row = ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP);
    const uint32_t bs[] = { 2u, 4u, 8u, 16u };
    ds4_tensor *saved_down = e->weights.layer[MOE_LAYER].ffn_down_exps;
    ds4_tensor *q4k_down = e->weights.layer[2].ffn_gate_exps;
    struct ds4_hy4_graph *o = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
    struct ds4_hy4_graph *one = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
    uint8_t *ref_ex = malloc(16u * row), *got_ex = malloc(16u * row), *rb_ex = malloc(16u * row);
    uint8_t *part_ex = malloc(16u * row), *sum_ex = malloc(16u * row), *one_ex = malloc(row);
    float *ref_f32 = malloc(16u * L * sizeof(float)), *got_f32 = malloc(16u * L * sizeof(float));
    float *router = malloc(16u * NE * sizeof(float)), *latent = malloc(16u * L * sizeof(float));
    bool ok = o && one && ref_ex && got_ex && rb_ex && part_ex && sum_ex && one_ex &&
              ref_f32 && got_f32 && router && latent;
    const int saved_moe_tiled = g_hy4_moe_tiled;
    uint32_t tiled_cases = 0u;

    for (uint32_t dc = 0; ok && dc < 2u; dc++) {
        e->weights.layer[MOE_LAYER].ffn_down_exps = dc == 0u ? q4k_down : saved_down;
        const uint32_t gtype = e->weights.layer[MOE_LAYER].ffn_gate_exps->type;
        const uint32_t dtype = e->weights.layer[MOE_LAYER].ffn_down_exps->type;
        for (size_t bi = 0; ok && bi < sizeof(bs) / sizeof(bs[0]); bi++) {
            const uint32_t n = bs[bi];
            const bool supported = ds4_gpu_core_moe_mv_tiled_supported(
                gtype, dtype, HY4_N_EXPERT, n, HY4_N_EXPERT_USED, HY4_N_FF_EXP, HY4_N_FF_EXP);
            if (dc == 0u && !supported) {
                fprintf(stderr, "hy4 batch: Q4_K+Q4_K tiled MoE unexpectedly unsupported at B=%u\n", n);
                ok = false;
                break;
            }
            if (supported) tiled_cases++;
            random_floats(router, n * NE, 1.0f);
            random_floats(latent, n * L, 0.5f);
            ok = ds4_gpu_tensor_write(o->router, 0, router, n * NE * sizeof(float)) &&
                 ds4_gpu_tensor_write(o->latent, 0, latent, n * L * sizeof(float));
            g_hy4_moe_tiled = 0;
            ok = ok && experts_step(o, e, n) &&
                 ds4_gpu_tensor_read(o->moe_exact, 0, ref_ex, n * row) &&
                 ds4_gpu_tensor_read(o->moe, 0, ref_f32, n * L * sizeof(float));
            unsetenv("DS4_HY4_MOE_TILED");
            g_hy4_moe_tiled = -1;
            ok = ok && poison(o->moe_exact, n * row) && poison(o->moe, n * L * sizeof(float)) &&
                 experts_step(o, e, n) &&
                 ds4_gpu_tensor_read(o->moe_exact, 0, got_ex, n * row) &&
                 ds4_gpu_tensor_read(o->moe, 0, got_f32, n * L * sizeof(float));
            if (ok) {
                const double err = max_rel_err_f32(got_f32, ref_f32, n * L);
                bool bypass_ok = true;
                if (supported) {
                    for (uint64_t bi2 = 0; bi2 < n * row; bi2++)
                        if (got_ex[bi2] != 0xffu) { bypass_ok = false; break; }
                }
                if (!(err <= 1e-4) || !bypass_ok || (!supported && memcmp(got_ex, ref_ex, n * row) != 0)) {
                    fprintf(stderr, "hy4 batch: tiled MoE mismatch (down=%u B=%u supported=%d bypass=%d rel_err=%.4g)\n",
                            dtype, n, supported, bypass_ok, err);
                    ok = false;
                }
            }
            if (ok) {
                const ds4_layer_weights *lw = &e->weights.layer[MOE_LAYER];
                const ds4_tensor *exps[3] = { lw->ffn_gate_exps, lw->ffn_up_exps, lw->ffn_down_exps };
                uint64_t rbytes[3] = {0}, in_d[3] = {0}, out_d[3] = {0};
                for (uint32_t k = 0; k < 3u; k++) tensor_expert_bytes(&e->model, exps[k], 0, &in_d[k], &out_d[k], &rbytes[k]);
                const hy4_xin xin = { o->latent, o->selected, o->weights, false };
                bool sd = false, td = false;
                if (supported) {
                    ok = ds4_gpu_begin_commands() != 0 &&
                         ds4_gpu_core_moe_tiled_tensor(o->moe_exact, o->moe_mid, e->model.map, e->model.size,
                                                       lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset,
                                                       lw->ffn_down_exps->abs_offset, lw->ffn_gate_exps->type,
                                                       lw->ffn_up_exps->type, lw->ffn_down_exps->type,
                                                       HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_FF_EXP,
                                                       o->selected, o->weights, HY4_N_EXPERT, HY4_N_EXPERT_USED,
                                                       DS4_SWIGLU_CLAMP_EXP, MOE_LAYER, o->latent, n,
                                                       DS4_GPU_MOE_SUM_COMPACT) != 0;
                    ok = ds4_gpu_end_commands() != 0 && ok && ds4_gpu_tensor_read(o->moe_exact, 0, got_ex, n * row);
                }
                memset(sum_ex, 0, n * row);
                o->tp_world = 2u;
                for (uint32_t rank = 0; ok && rank < 2u; rank++) {
                    sd = td = false;
                    ok = ds4_gpu_tp_init(rank, 2u, NULL, 0, 0, 0, NULL, NULL) &&
                         ds4_gpu_begin_commands() != 0 &&
                         hy4_expert_pairs(o, o->moe_exact, &e->model, lw, MOE_LAYER, n, &xin, rbytes, NULL, &sd, &td);
                    ok = ds4_gpu_end_commands() != 0 && ok && !sd &&
                         ds4_gpu_tensor_read(o->moe_exact, 0, part_ex, n * row);
                    ds4_gpu_tp_shutdown();
                    for (uint32_t r = 0; ok && r < n; r++)
                        compact_sum_add(sum_ex + r * row, part_ex + r * row, (uint32_t)L);
                }
                o->tp_world = 0u;
                if (ok && memcmp(got_ex, sum_ex, n * row) != 0) {
                    fprintf(stderr, "hy4 batch: 2-rank tiled MoE compact sum mismatch (down=%u B=%u)\n", dtype, n);
                    ok = false;
                }
            }
            if (ok) {
                setenv("DS4_HY4_MOE_TILED", "0", 1);
                g_hy4_moe_tiled = -1;
                ok = experts_step(o, e, n) &&
                     ds4_gpu_tensor_read(o->moe_exact, 0, rb_ex, n * row) &&
                     memcmp(rb_ex, ref_ex, n * row) == 0;
                for (uint32_t r = 0; ok && r < n; r++) {
                    ok = ds4_gpu_tensor_write(one->router, 0, router + r * NE, NE * sizeof(float)) &&
                         ds4_gpu_tensor_write(one->latent, 0, latent + r * L, L * sizeof(float)) &&
                         experts_step(one, e, 1) &&
                         ds4_gpu_tensor_read(one->moe_exact, 0, one_ex, row) &&
                         memcmp(one_ex, rb_ex + r * row, row) == 0;
                }
                unsetenv("DS4_HY4_MOE_TILED");
                g_hy4_moe_tiled = -1;
                if (!ok) fprintf(stderr, "hy4 batch: DS4_HY4_MOE_TILED=0 rollback failed (down=%u B=%u)\n", dtype, n);
            }
        }
    }
    e->weights.layer[MOE_LAYER].ffn_down_exps = saved_down;

    if (ok) {
        enum { N = 4 };
        ds4_tensor *saved_all[HY4_N_TRUNK];
        for (uint32_t il = HY4_N_LEADING_DENSE; il < HY4_N_TRUNK; il++) {
            saved_all[il] = e->weights.layer[il].ffn_down_exps;
            e->weights.layer[il].ffn_down_exps = q4k_down;
        }
        ds4_session *u_s[N] = {0}, *t_s[N] = {0};
        ds4_decode_item u_it[N], t_it[N];
        for (uint32_t r = 0; ok && r < N; r++) {
            u_s[r] = session_new(e, SMALL_CTX);
            t_s[r] = session_new(e, SMALL_CTX);
            struct ds4_hy4_graph *seeds[2] = { u_s[r] ? u_s[r]->hy4_graph : NULL, t_s[r] ? t_s[r]->hy4_graph : NULL };
            ok = seeds[0] && seeds[1] && seed_caches(seeds, 2u);
            if (!ok) break;
            const uint32_t p = case_pos(r, SMALL_CTX);
            const int tok = (int)((r * 17u + 3u) % 64u);
            ds4_session *pair[2] = { u_s[r], t_s[r] };
            for (uint32_t k = 0; k < 2u; k++) session_seed_pos(pair[k], p);
            u_it[r] = (ds4_decode_item){ u_s[r], tok };
            t_it[r] = (ds4_decode_item){ t_s[r], tok };
        }
        char err[256] = "";
        g_hy4_moe_tiled = 0;
        ok = ok && ds4_sessions_eval_batch_native(u_it, N, e, NULL, NULL, err, sizeof(err)) == 0;
        unsetenv("DS4_HY4_MOE_TILED");
        g_hy4_moe_tiled = -1;
        ok = ok && ds4_sessions_eval_batch_native(t_it, N, e, NULL, NULL, err, sizeof(err)) == 0;
        double worst_41 = 0.0;
        for (uint32_t r = 0; ok && r < N; r++) {
            const double err_v = max_rel_err_f32(t_s[r]->logits, u_s[r]->logits, VOCAB);
            if (err_v > worst_41) worst_41 = err_v;
            if (!(err_v <= 5e-3) || !same_session_state(t_s[r]->hy4_graph, u_s[r]->hy4_graph, r)) {
                fprintf(stderr, "hy4 batch: full Q4_K+Q4_K tiled batch mismatch on session %u (rel_err=%.4g)\n",
                        r, err_v);
                ok = false;
            }
        }
        if (ok) printf("hy4 batch: full 42-layer Q4_K+Q4_K tiled batch (B=%u) matches untiled within %.4g (bound 5e-3)\n",
                       N, worst_41);
        for (uint32_t r = 0; r < N; r++) {
            ds4_session_free(u_s[r]);
            ds4_session_free(t_s[r]);
        }
        for (uint32_t il = HY4_N_LEADING_DENSE; il < HY4_N_TRUNK; il++)
            e->weights.layer[il].ffn_down_exps = saved_all[il];
    }

    unsetenv("DS4_HY4_MOE_TILED");
    g_hy4_moe_tiled = saved_moe_tiled;
    hy4_graph_free(one);
    hy4_graph_free(o);
    free(ref_ex); free(got_ex); free(rb_ex); free(part_ex); free(sum_ex); free(one_ex);
    free(ref_f32); free(got_f32); free(router); free(latent);
    ds4_engine_session_workspace_free(e);
    if (!ok) return 1;
    printf("hy4 batch: tiled MoE (DS4_HY4_MOE_TILED, %u supported arms) matches untiled <= 1e-4, 2-rank TP sum bit-exact, "
           "rollback=0 bit-exact\n", tiled_cases);
    return 0;
}

static bool dfly_synth_attach(struct ds4_hy4_graph *g, bool drafts) {
    hy4_dfly_state *df = calloc(1, sizeof(*df));
    if (!df) return false;
    df->drafts = drafts;
    df->block = HY4_DFLY_CHUNK;
    df->sel_width = hy4_dfly_sel_width(g->pool_rows);
    df->picked = df->sel_width - HY4_POOL_RATIO;
    df->key_width = df->sel_width + HY4_DFLY_CHUNK;
    df->snap_pos0 = 999u;
    df->snap_rows = 7u;
    const uint64_t hbytes = (uint64_t)HY4_DFLY_CHUNK * HY4_N_EMBD * sizeof(float);
    const uint64_t sbytes = (uint64_t)HY4_DFLY_CHUNK * df->sel_width * sizeof(uint32_t);
    df->hidden = hy4_alloc(hbytes);
    bool ok = df->hidden && poison(df->hidden, hbytes);
    for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++) {
        df->sel[i] = hy4_alloc(sbytes);
        ok = df->sel[i] && poison(df->sel[i], sbytes);
    }
    if (!ok) {
        hy4_dfly_free(df);
        return false;
    }
    g->df = df;
    return true;
}

static int batch_dfly_snap_check(ds4_engine *e) {
    enum { N = 10, NO_DRAFTS = 7, NO_DF = 8 };
    const hy4_dfly_weights saved_dfly = g_hy4_dfly;
    const int saved_moe_tiled = g_hy4_moe_tiled;
    const int saved_dfly_snap = g_hy4_batch_dfly_snap;
    const uint32_t idx_layers[HY4_DFLY_LAYERS] = { 1u, 9u, 17u, 25u, 37u };
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) g_hy4_dfly.index_layer[i] = idx_layers[i];
    g_hy4_moe_tiled = 0;
    unsetenv("DS4_HY4_BATCH_DFLY_SNAP");
    g_hy4_batch_dfly_snap = -1;

    ds4_session *batch[N] = {0};
    struct ds4_hy4_graph *alone[N] = {0};
    ds4_decode_item items[N];
    uint32_t pos[N];
    int tok[N];
    float *want = malloc((uint64_t)VOCAB * sizeof(float));
    bool ok = want != NULL;

    for (uint32_t r = 0; ok && r < N; r++) {
        const uint32_t rctx = (r & 1u) ? CTX : SMALL_CTX;
        batch[r] = session_new(e, rctx);
        alone[r] = hy4_graph_alloc(rctx, 0, HY4_N_TRUNK - 1u, e, NULL);
        struct ds4_hy4_graph *seeds[2] = { batch[r] ? batch[r]->hy4_graph : NULL, alone[r] };
        ok = seeds[0] && seeds[1] && seed_caches(seeds, 2u);
        if (ok && r != NO_DF) {
            const bool drafts = r != NO_DRAFTS;
            ok = dfly_synth_attach(batch[r]->hy4_graph, drafts) && dfly_synth_attach(alone[r], drafts);
        }
        if (!ok) break;
        pos[r] = case_pos(r, rctx);
        tok[r] = (int)((r * 19u + 7u) % 64u);
        const int32_t t0 = (int32_t)((r * 7u + 1u) % 64u);
        const int32_t t1 = (int32_t)((r * 3u + 5u) % 64u);
        batch[r]->hy4_graph->eng_tail[0] = alone[r]->eng_tail[0] = t0;
        batch[r]->hy4_graph->eng_tail[1] = alone[r]->eng_tail[1] = t1;
        alone[r]->pos = pos[r];
        alone[r]->valid = true;
        session_seed_pos(batch[r], pos[r]);
        items[r] = (ds4_decode_item){ batch[r], tok[r] };
    }

    for (uint32_t r = 0; ok && r < N; r++)
        ok = hy4_forward(alone[r], e, &tok[r], 1u, pos[r], 0, HY4_N_TRUNK - 1u, NULL, NULL, want);

    char err[256] = "";
    ok = ok && ds4_sessions_eval_batch_native(items, N, e, NULL, NULL, err, sizeof(err)) == 0;
    for (uint32_t r = 0; ok && r < N; r++) {
        hy4_dfly_state *bd = batch[r]->hy4_graph->df;
        hy4_dfly_state *ad = alone[r]->df;
        if (r == NO_DF) {
            ok = bd == NULL && ad == NULL;
            continue;
        }
        if (r == NO_DRAFTS) {
            ok = bd && bd->snap == 0u && !bd->batch_snap && bd->snap_rows == 0u;
            continue;
        }
        ok = bd && ad && bd->snap == 0u && !bd->batch_snap &&
             bd->snap_rows == 1u && ad->snap_rows == 1u &&
             bd->snap_pos0 == pos[r] && ad->snap_pos0 == pos[r] &&
             same_tensor(bd->hidden, 0, ad->hidden, 0, (uint64_t)HY4_N_EMBD * sizeof(float), "dfly hidden", r);
        for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++)
            ok = same_tensor(bd->sel[i], 0, ad->sel[i], 0, (uint64_t)bd->sel_width * sizeof(uint32_t), "dfly sel", r);
    }
    if (!ok) fprintf(stderr, "hy4 batch: DFly2 batch snapshot parity across %u mixed-ctx sessions failed: %s\n", N, err);

    if (ok) {
        ds4_decode_item pair[2] = { { batch[0], 11 }, { batch[1], 13 } };
        setenv("DS4_HY4_BATCH_DFLY_SNAP", "0", 1);
        g_hy4_batch_dfly_snap = -1;
        err[0] = '\0';
        ok = ds4_sessions_eval_batch_native(pair, 2, e, NULL, NULL, err, sizeof(err)) == 0 &&
             batch[0]->hy4_graph->df->snap_rows == 0u && batch[1]->hy4_graph->df->snap_rows == 0u &&
             batch[0]->hy4_graph->df->snap == 0u && !batch[0]->hy4_graph->df->batch_snap &&
             batch[1]->hy4_graph->df->snap == 0u && !batch[1]->hy4_graph->df->batch_snap;
        unsetenv("DS4_HY4_BATCH_DFLY_SNAP");
        g_hy4_batch_dfly_snap = -1;
        if (!ok) fprintf(stderr, "hy4 batch: DS4_HY4_BATCH_DFLY_SNAP=0 rollback failed: %s\n", err);
    }

    if (ok) {
        ds4_decode_item pair[2] = { { batch[0], 17 }, { batch[1], 19 } };
        err[0] = '\0';
        ok = ds4_sessions_eval_batch_native(pair, 2, e, NULL, NULL, err, sizeof(err)) == 0 &&
             batch[0]->hy4_graph->df->snap_rows == 1u && batch[1]->hy4_graph->df->snap_rows == 1u;
        const uint32_t saved_sw = batch[1]->hy4_graph->df->sel_width;
        batch[1]->hy4_graph->df->sel_width = 0u;
        err[0] = '\0';
        ok = ok && ds4_sessions_eval_batch_native(pair, 2, e, NULL, NULL, err, sizeof(err)) != 0 &&
             batch[0]->hy4_graph->df->snap == 0u && !batch[0]->hy4_graph->df->batch_snap &&
             batch[0]->hy4_graph->df->snap_rows == 0u &&
             batch[1]->hy4_graph->df->snap == 0u && !batch[1]->hy4_graph->df->batch_snap &&
             batch[1]->hy4_graph->df->snap_rows == 0u;
        batch[1]->hy4_graph->df->sel_width = saved_sw;
        if (!ok) fprintf(stderr, "hy4 batch: DFly2 mid-batch failure did not clear snap state cleanly\n");
    }

    for (uint32_t r = 0; r < N; r++) {
        ds4_session_free(batch[r]);
        hy4_graph_free(alone[r]);
    }
    free(want);
    unsetenv("DS4_HY4_BATCH_DFLY_SNAP");
    g_hy4_dfly = saved_dfly;
    g_hy4_moe_tiled = saved_moe_tiled;
    g_hy4_batch_dfly_snap = saved_dfly_snap;
    ds4_engine_session_workspace_free(e);
    if (!ok) return 1;
    printf("hy4 batch: DFly2 snapshot preserved bit for bit across %u mixed-ctx sessions (>8 head chunk), "
           "failure clears snap state, rollback=0 OK\n", N);
    return 0;
}

static bool dfly_synth_attach_verify(struct ds4_hy4_graph *g, uint32_t block, bool drafts) {
    hy4_dfly_state *df = calloc(1, sizeof(*df));
    if (!df) return false;
    const uint64_t f = sizeof(float), B = HY4_DFLY_CHUNK, E = HY4_N_EMBD, V = DS4_N_VOCAB;
    df->drafts = drafts;
    df->block = block;
    df->sel_width = hy4_dfly_sel_width(g->pool_rows);
    df->picked = df->sel_width - HY4_POOL_RATIO;
    df->key_width = df->sel_width + HY4_DFLY_CHUNK;
    df->host_logits = malloc((size_t)(B * V * f));
    df->hidden = hy4_alloc(B * E * f);
    df->logits = hy4_alloc(B * V * f);
    df->chain = hy4_alloc(B * sizeof(int32_t));
    df->argmax = hy4_alloc((V + 4095u) / 4096u * 8u);
    bool ok = df->host_logits && df->hidden && df->logits && df->chain && df->argmax &&
              poison(df->hidden, B * E * f) && poison(df->logits, B * V * f);
    for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++) {
        df->sel[i] = hy4_alloc(B * df->sel_width * sizeof(uint32_t));
        ok = df->sel[i] && poison(df->sel[i], B * df->sel_width * sizeof(uint32_t));
    }
    for (uint32_t il = g->layer_start; ok && il <= g->layer_end; il++) {
        if (!g->layer[il].pool_carry) continue;
        df->carry[il] = hy4_alloc(HY4_POOL_CARRY_BYTES);
        df->stash_v[il] = hy4_alloc(B * HY4_N_INDEXER_HEAD_DIM * f);
        df->stash_g[il] = hy4_alloc(B * HY4_N_INDEXER_HEAD_DIM * f);
        ok = df->carry[il] && df->stash_v[il] && df->stash_g[il];
    }
    if (!ok) {
        hy4_dfly_free(df);
        return false;
    }
    g->df = df;
    return true;
}

static int spec_wide_check(ds4_engine *e) {
    enum { N = 9, STRIDE = DS4_BATCH_SPEC_MAX_TOKENS, BLOCK = 5 };
    const hy4_dfly_weights saved_dfly = g_hy4_dfly;
    const ds4_support_kind saved_support = e->support_kind;
    const int saved_moe_tiled = g_hy4_moe_tiled;
    const int saved_wide = g_hy4_batch_spec_wide;
    const uint32_t idx_layers[HY4_DFLY_LAYERS] = { 1u, 9u, 17u, 25u, 37u };
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) g_hy4_dfly.index_layer[i] = idx_layers[i];
    g_hy4_dfly.block = BLOCK;
    e->support_kind = DS4_SUPPORT_DFLASH;
    g_hy4_moe_tiled = 0;
    unsetenv("DS4_HY4_BATCH_SPEC_WIDE");
    unsetenv("DS4_BATCH_SPEC_SAMPLED");
    g_hy4_batch_spec_wide = -1;

    bool ok = true;
    char err[256] = "";

    {
        ds4_session *s0 = session_new(e, SMALL_CTX), *s1 = session_new(e, SMALL_CTX);
        ok = s0 && s1 && dfly_synth_attach_verify(s0->hy4_graph, BLOCK, true) &&
             dfly_synth_attach_verify(s1->hy4_graph, BLOCK, true);
        if (ok) {
            session_seed_pos(s0, 12u);
            session_seed_pos(s1, 18u);
            ds4_decode_item pair[2] = { { s0, 7 }, { s1, 9 } };
            ds4_decode_item dup[2] = { { s0, 7 }, { s0, 9 } };
            int acc[2 * STRIDE], nacc[2];
            uint32_t glim = 0u;
            ok = hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, &glim) && glim == HY4_WIDE_GROUP_ROWS;
            ok = ok && hy4_family_batch_spec_wide(pair, NULL, 1, e, acc, STRIDE, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED;
            ok = ok && hy4_family_batch_spec_wide(pair, NULL, 17, e, acc, STRIDE, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED;
            ok = ok && hy4_family_batch_spec_wide(dup, NULL, 2, e, acc, STRIDE, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED;
            setenv("DS4_HY4_BATCH_SPEC_WIDE", "0", 1);
            g_hy4_batch_spec_wide = -1;
            ok = ok && hy4_family_batch_spec_wide(pair, NULL, 2, e, acc, STRIDE, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED;
            unsetenv("DS4_HY4_BATCH_SPEC_WIDE");
            g_hy4_batch_spec_wide = -1;
            const uint32_t saved_cap = s0->hy4_graph->cap;
            s0->hy4_graph->cap = 16u;
            s1->hy4_graph->cap = 16u;
            ok = ok && hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, &glim) && glim == 16u;
            s0->hy4_graph->cap = BLOCK - 1u;
            s1->hy4_graph->cap = BLOCK - 1u;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->hy4_graph->cap = saved_cap;
            s1->hy4_graph->cap = saved_cap;
            e->tp.active = true;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            {
                ds4_tp *const saved_block_ctx = g_tp_block_ctx;
                static uint64_t dummy_tp_mem[2048];
                memset(dummy_tp_mem, 0, sizeof(dummy_tp_mem));
                ds4_tp *dummy_tp = (ds4_tp *)(void *)dummy_tp_mem;
                ds4_gpu_tensor *dummy_views[1] = { s0->hy4_graph->emb };
                e->tp.ctx = dummy_tp;
                e->tp.rank = 0;
                g_tp_block_ctx = dummy_tp;
                s0->tp_session_id = 1u;
                s1->tp_session_id = 2u;
                s0->hy4_graph->tp_world = 2u;
                s1->hy4_graph->tp_world = 2u;
                s0->hy4_graph->tp_batch_out = s0->hy4_graph->tp_batch_in = dummy_views;
                s1->hy4_graph->tp_batch_out = s1->hy4_graph->tp_batch_in = dummy_views;
                ok = ok && hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, &glim) && glim == HY4_WIDE_GROUP_ROWS;
                s0->tp_workers_behind = true;
                ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
                s0->tp_workers_behind = false;
                e->tp.vocab_split = true;
                ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
                e->tp.vocab_split = false;

                e->tp.rank = 1;
                ds4_decode_item wrep[4] = { { s0, 7 }, { s0, 8 }, { s1, 9 }, { s1, 10 } };
                ds4_decode_item wbad[3] = { { s0, 7 }, { s1, 9 }, { s0, 8 } };
                ok = ok && hy4_family_batch_supported(wrep, 4, e) &&
                     !hy4_family_batch_supported(wbad, 3, e);
                e->tp.rank = 0;
                ok = ok && !hy4_family_batch_supported(wrep, 4, e);

                s0->hy4_graph->tp_experts_only = true;
                s0->hy4_graph->pos = 15u;
                ok = ok && hy4_family_rewind_state(s0, 13) && s0->hy4_graph->pos == 13u && s0->logits_behind;
                s0->hy4_graph->tp_experts_only = false;
                s0->hy4_graph->pos = 12u;
                s0->logits_behind = false;

                s0->tp_session_id = s1->tp_session_id = 0u;
                s0->hy4_graph->tp_world = s1->hy4_graph->tp_world = 0u;
                s0->hy4_graph->tp_batch_out = s0->hy4_graph->tp_batch_in = NULL;
                s1->hy4_graph->tp_batch_out = s1->hy4_graph->tp_batch_in = NULL;
                e->tp.ctx = NULL;
                g_tp_block_ctx = saved_block_ctx;
            }
            e->tp.active = false;
            s0->hy4_graph->tp_bound_world = 2u; s0->hy4_graph->tp_world = 1u;
            s1->hy4_graph->tp_bound_world = 2u; s1->hy4_graph->tp_world = 1u;
            ok = ok && hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->hy4_graph->tp_bound_world = 0u; s0->hy4_graph->tp_world = 0u;
            s1->hy4_graph->tp_bound_world = 0u; s1->hy4_graph->tp_world = 0u;
            e->ssd_streaming = true;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            e->ssd_streaming = false;
            s0->spec_next_held = true;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->spec_next_held = false;
            s0->hy4_graph->df->verify = true;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->hy4_graph->df->verify = false;
            s0->hy4_graph->df->drafts = false;
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->hy4_graph->df->drafts = true;
            ds4_decode_mask ms[2] = { { .exclude_stop = true, .eos_token = 7 }, { 0 } };
            ok = ok && !hy4_spec_wide_admit(pair, ms, 2, e, STRIDE, NULL);
            uint64_t rng = 0x123456789abcdef0ull;
            ds4_spec_sampling sp = { .temperature = 0.8f, .top_k = 40, .top_p = 0.9f, .min_p = 0.05f, .rng = &rng };
            s0->spec_sampling = &sp;
            setenv("DS4_BATCH_SPEC_SAMPLED", "0", 1);
            ok = ok && !hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            unsetenv("DS4_BATCH_SPEC_SAMPLED");
            ok = ok && hy4_spec_wide_admit(pair, NULL, 2, e, STRIDE, NULL);
            s0->spec_sampling = NULL;
        }
        ds4_session_free(s0);
        ds4_session_free(s1);
        ds4_engine_session_workspace_free(e);
        if (!ok) fprintf(stderr, "hy4 batch: DFly2 spec_wide admission/rollback checks failed\n");
    }

    if (ok) {
        const uint32_t want_rows[N] = { 5u, 5u, 5u, 4u, 4u, 3u, 2u, 1u, 1u };
        const uint32_t want_keep[N] = { 5u, 3u, 1u, 4u, 2u, 2u, 2u, 1u, 1u };
        ds4_session *batch[N] = {0}, *alone[N] = {0};
        ds4_decode_item items[N];
        uint32_t pos[N];
        int tok[N];
        float *probe_logits = malloc((uint64_t)VOCAB * sizeof(float));
        ok = probe_logits != NULL;
        for (uint32_t r = 0; ok && r < N; r++) {
            const uint32_t rctx = (r & 1u) ? CTX : SMALL_CTX;
            batch[r] = session_new(e, rctx);
            alone[r] = session_new(e, rctx);
            struct ds4_hy4_graph *probe = hy4_graph_alloc(rctx, 0, HY4_N_TRUNK - 1u, e, NULL);
            struct ds4_hy4_graph *seeds[3] = {
                batch[r] ? batch[r]->hy4_graph : NULL,
                alone[r] ? alone[r]->hy4_graph : NULL,
                probe,
            };
            ok = seeds[0] && seeds[1] && seeds[2] && seed_caches(seeds, 3u) &&
                 dfly_synth_attach_verify(batch[r]->hy4_graph, BLOCK, true) &&
                 dfly_synth_attach_verify(alone[r]->hy4_graph, BLOCK, true);
            if (!ok) { hy4_graph_free(probe); break; }
            pos[r] = case_pos(r, rctx);
            tok[r] = (int)((r * 13u + 5u) % 64u);
            const int32_t t0 = (int32_t)((r * 7u + 2u) % 64u);
            const int32_t t1 = (int32_t)((r * 5u + 9u) % 64u);
            for (uint32_t k = 0; k < 3u; k++) {
                seeds[k]->eng_tail[0] = t0;
                seeds[k]->eng_tail[1] = t1;
            }
            probe->pos = pos[r];
            probe->valid = true;
            session_seed_pos(batch[r], pos[r]);
            session_seed_pos(alone[r], pos[r]);
            int seq[BLOCK];
            seq[0] = tok[r];
            for (uint32_t d = 0; ok && d + 1u < want_rows[r]; d++) {
                ok = hy4_forward(probe, e, &seq[d], 1u, pos[r] + d, 0, HY4_N_TRUNK - 1u, NULL, NULL, probe_logits);
                if (ok) seq[d + 1u] = sample_argmax(probe_logits, VOCAB);
            }
            hy4_graph_free(probe);
            if (!ok) break;
            if (want_rows[r] > 1u) {
                const uint32_t nd = want_rows[r] - 1u;
                int drafts[BLOCK];
                for (uint32_t d = 0; d < nd; d++) {
                    drafts[d] = seq[d + 1u];
                    if (d + 1u == want_keep[r]) drafts[d] = (drafts[d] + 1) % (int)VOCAB;
                }
                ds4_session *pair[2] = { batch[r], alone[r] };
                for (uint32_t k = 0; k < 2u; k++) {
                    pair[k]->spec_window.n = nd;
                    pair[k]->spec_window.parent = tok[r];
                    for (uint32_t d = 0; d < nd; d++) pair[k]->spec_window.drafts[d] = drafts[d];
                }
            }
            items[r] = (ds4_decode_item){ batch[r], tok[r] };
        }
        free(probe_logits);
        int accepted[N * STRIDE], n_acc[N];
        memset(accepted, 0, sizeof(accepted));
        memset(n_acc, 0, sizeof(n_acc));
        const uint64_t g0 = g_hy4_wide_groups;
        err[0] = '\0';
        ok = ok && hy4_family_batch_spec_wide(items, NULL, N, e, accepted, STRIDE, n_acc, err, sizeof(err)) == 0 &&
             g_hy4_wide_groups == g0 + 1u;
        for (uint32_t r = 0; ok && r < N; r++) {
            int serial_acc[STRIDE];
            err[0] = '\0';
            const int serial_n = hy4_family_argmax_cycle(alone[r], tok[r], BLOCK, -1, true, DS4_THINK_NONE,
                                                         serial_acc, STRIDE, err, sizeof(err));
            const int *got_acc = accepted + r * STRIDE;
            ok = serial_n == (int)want_keep[r] && n_acc[r] == serial_n &&
                 memcmp(got_acc, serial_acc, (size_t)serial_n * sizeof(int)) == 0;
            for (int j = serial_n; ok && j < STRIDE; j++) ok = got_acc[j] == -1;
            const struct ds4_hy4_graph *bg = batch[r]->hy4_graph, *ag = alone[r]->hy4_graph;
            const hy4_dfly_state *bd = bg->df, *ad = ag->df;
            ok = ok &&
                 same_bytes((const uint8_t *)batch[r]->logits, (const uint8_t *)alone[r]->logits,
                            (uint64_t)VOCAB * sizeof(float), "spec_wide greedy logits", r) &&
                 same_session_state(bg, ag, r) &&
                 batch[r]->checkpoint.len == alone[r]->checkpoint.len &&
                 memcmp(batch[r]->checkpoint.v, alone[r]->checkpoint.v,
                        (size_t)batch[r]->checkpoint.len * sizeof(int)) == 0 &&
                 !bd->verify && bd->snap == 0u && bd->verify_rows == 0u &&
                 bd->snap_pos0 == pos[r] && bd->snap_rows >= (uint32_t)serial_n;
            for (int k = 0; ok && k < serial_n; k++)
                ok = same_caches(bg, ag, pos[r] + (uint32_t)k, r);
            const uint64_t row_off = (uint64_t)(serial_n - 1);
            ok = ok && same_tensor(bd->hidden, row_off * HY4_N_EMBD * sizeof(float),
                                   ad->hidden, row_off * HY4_N_EMBD * sizeof(float),
                                   (uint64_t)HY4_N_EMBD * sizeof(float), "spec_wide dfly hidden", r);
            for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++)
                ok = same_tensor(bd->sel[i], row_off * bd->sel_width * sizeof(uint32_t),
                                 ad->sel[i], row_off * ad->sel_width * sizeof(uint32_t),
                                 (uint64_t)bd->sel_width * sizeof(uint32_t), "spec_wide dfly sel", r);
        }
        for (uint32_t r = 0; r < N; r++) {
            ds4_session_free(batch[r]);
            ds4_session_free(alone[r]);
        }
        ds4_engine_session_workspace_free(e);
        if (!ok) fprintf(stderr, "hy4 batch: DFly2 spec_wide 9-session greedy parity failed: %s\n", err);
    }

    if (ok) {
        enum { M = 4 };
        ds4_session *ms[M] = {0}, *g_ref = NULL;
        ds4_decode_item items[M];
        ds4_decode_mask masks[M];
        memset(masks, 0, sizeof(masks));
        uint32_t pos[M];
        int tok[M];
        uint64_t rngs[2] = { 0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull };
        uint64_t rngs_ref[2] = { rngs[0], rngs[1] };
        ds4_spec_sampling sps[2] = {
            { .temperature = 0.8f, .top_k = 40, .top_p = 0.9f, .min_p = 0.05f, .rng = &rngs[0] },
            { .temperature = 1.1f, .top_k = 64, .top_p = 0.95f, .min_p = 0.02f, .rng = &rngs[1] },
        };
        float *probe_logits = malloc((uint64_t)VOCAB * sizeof(float));
        ok = probe_logits != NULL;
        for (uint32_t r = 0; ok && r < M; r++) {
            ms[r] = session_new(e, SMALL_CTX);
            if (r == 0u) g_ref = session_new(e, SMALL_CTX);
            struct ds4_hy4_graph *probe = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
            struct ds4_hy4_graph *seeds[3] = {
                ms[r] ? ms[r]->hy4_graph : NULL,
                probe,
                r == 0u && g_ref ? g_ref->hy4_graph : NULL,
            };
            ok = seeds[0] && seeds[1] && (r != 0u || seeds[2]) && seed_caches(seeds, r == 0u ? 3u : 2u) &&
                 dfly_synth_attach_verify(ms[r]->hy4_graph, BLOCK, true) &&
                 (r != 0u || dfly_synth_attach_verify(g_ref->hy4_graph, BLOCK, true));
            if (!ok) { hy4_graph_free(probe); break; }
            pos[r] = 10u + r * 7u;
            tok[r] = (int)(11u + r * 5u);
            probe->pos = pos[r];
            probe->valid = true;
            session_seed_pos(ms[r], pos[r]);
            if (r == 0u) session_seed_pos(g_ref, pos[r]);
            int seq[4];
            seq[0] = tok[r];
            for (uint32_t d = 0; ok && d < 3u; d++) {
                ok = hy4_forward(probe, e, &seq[d], 1u, pos[r] + d, 0, HY4_N_TRUNK - 1u, NULL, NULL, probe_logits);
                if (ok) seq[d + 1u] = sample_argmax(probe_logits, VOCAB);
            }
            hy4_graph_free(probe);
            if (!ok) break;
            ms[r]->spec_window.n = 3u;
            ms[r]->spec_window.parent = tok[r];
            for (uint32_t d = 0; d < 3u; d++) ms[r]->spec_window.drafts[d] = seq[d + 1u];
            if (r == 0u) {
                g_ref->spec_window.n = 3u;
                g_ref->spec_window.parent = tok[r];
                for (uint32_t d = 0; d < 3u; d++) g_ref->spec_window.drafts[d] = seq[d + 1u];
            } else if (r == 1u) {
                masks[1] = (ds4_decode_mask){ .exclude_stop = true, .eos_token = seq[2] };
            } else {
                ms[r]->spec_sampling = &sps[r - 2u];
                if (r == 2u) ms[r]->spec_window.drafts[0] = (seq[1] + 77) % (int)VOCAB;
            }
            items[r] = (ds4_decode_item){ ms[r], tok[r] };
        }
        free(probe_logits);
        int accepted[M * STRIDE], n_acc[M];
        err[0] = '\0';
        ok = ok && hy4_family_batch_spec_wide(items, masks, M, e, accepted, STRIDE, n_acc, err, sizeof(err)) == 0;
        if (ok) {
            int ref_acc[STRIDE];
            const int ref_n = hy4_family_argmax_cycle(g_ref, tok[0], BLOCK, -1, true, DS4_THINK_NONE,
                                                      ref_acc, STRIDE, err, sizeof(err));
            ok = ref_n == 4 && n_acc[0] == 4 && memcmp(accepted, ref_acc, 4u * sizeof(int)) == 0 &&
                 same_bytes((const uint8_t *)ms[0]->logits, (const uint8_t *)g_ref->logits,
                            (uint64_t)VOCAB * sizeof(float), "mixed spec_wide greedy logits", 0);
            ok = ok && n_acc[1] == 2 && ms[1]->hy4_graph->pos == pos[1] + 2u;
        }
        for (uint32_t r = 2u; ok && r < M; r++) {
            ds4_spec_sampling sp_ref = sps[r - 2u];
            sp_ref.rng = &rngs_ref[r - 2u];
            const ds4_spec_sampling *saved_sp = ms[r]->spec_sampling;
            ms[r]->spec_sampling = &sp_ref;
            int toks4[4] = { tok[r], 0, 0, 0 };
            for (uint32_t d = 0; d < 3u; d++) toks4[d + 1u] = ms[r]->hy4_graph->df->verify_tokens[d + 1u];
            uint32_t ref_kept = 0u;
            int ref_repl = -1;
            ok = ds4_spec_judge_rows(ms[r], ms[r]->hy4_graph->df->host_logits, VOCAB, toks4, 4u,
                                     &ref_kept, &ref_repl, err, sizeof(err)) == 0;
            ms[r]->spec_sampling = saved_sp;
            ok = ok && n_acc[r] == (int)ref_kept && ms[r]->hy4_graph->pos == pos[r] + ref_kept &&
                 ms[r]->spec_window.draw_drafts &&
                 ms[r]->spec_next_held == (ref_repl >= 0) &&
                 (ref_repl < 0 || ms[r]->spec_next_token == ref_repl) &&
                 same_bytes((const uint8_t *)ms[r]->logits,
                            (const uint8_t *)(ms[r]->hy4_graph->df->host_logits + (size_t)(ref_kept - 1u) * VOCAB),
                            (uint64_t)VOCAB * sizeof(float), "mixed spec_wide sampled logits", r);
            ms[r]->spec_sampling = NULL;
        }
        ds4_session_free(g_ref);
        for (uint32_t r = 0; r < M; r++) ds4_session_free(ms[r]);
        ds4_engine_session_workspace_free(e);
        if (!ok) fprintf(stderr, "hy4 batch: DFly2 spec_wide mixed greedy/masked/sampled parity failed: %s\n", err);
    }

    if (ok) {
        enum { F = 3 };
        ds4_session *fs[F] = {0};
        ds4_decode_item items[F];
        for (uint32_t r = 0; ok && r < F; r++) {
            fs[r] = session_new(e, SMALL_CTX);
            ok = fs[r] && dfly_synth_attach_verify(fs[r]->hy4_graph, BLOCK, true);
            if (!ok) break;
            session_seed_pos(fs[r], 15u + r);
            fs[r]->spec_window.n = 2u;
            fs[r]->spec_window.parent = (int)(3u + r);
            fs[r]->spec_window.drafts[0] = 7;
            fs[r]->spec_window.drafts[1] = 8;
            items[r] = (ds4_decode_item){ fs[r], (int)(3u + r) };
        }
        if (ok) {
            const uint32_t saved_sw = fs[1]->hy4_graph->df->sel_width;
            fs[1]->hy4_graph->df->sel_width = 0u;
            int acc[F * STRIDE], nacc[F];
            err[0] = '\0';
            const int rc = hy4_family_batch_spec_wide(items, NULL, F, e, acc, STRIDE, nacc, err, sizeof(err));
            ok = rc == 1;
            for (uint32_t r = 0; ok && r < F; r++) {
                const struct ds4_hy4_graph *g = fs[r]->hy4_graph;
                const hy4_dfly_state *df = g->df;
                ok = !g->valid && !g->eng_gpu_used && !fs[r]->spec_next_held &&
                     !fs[r]->spec_window.n && !fs[r]->spec_window.draw_drafts &&
                     !df->verify && !df->snap && !df->snap_rows && !df->verify_rows && !df->batch_snap;
            }
            fs[1]->hy4_graph->df->sel_width = saved_sw;
        }
        for (uint32_t r = 0; r < F; r++) ds4_session_free(fs[r]);
        ds4_engine_session_workspace_free(e);
        if (!ok) fprintf(stderr, "hy4 batch: DFly2 spec_wide failure cleanup check failed\n");
    }

    unsetenv("DS4_HY4_BATCH_SPEC_WIDE");
    unsetenv("DS4_BATCH_SPEC_SAMPLED");
    g_hy4_dfly = saved_dfly;
    e->support_kind = saved_support;
    g_hy4_moe_tiled = saved_moe_tiled;
    g_hy4_batch_spec_wide = saved_wide;
    if (!ok) return 1;
    printf("hy4 batch: DFly2 packed spec_wide (C=9 -> 1 group <=48 rows, greedy bit-exact vs serial, masked stop, "
           "mixed greedy+sampled exact rejection/hold, TP admission, failure cleanup, rollbacks) OK\n");
    return 0;
}

static int engram_gpu_batch_parity(ds4_engine *e, uint32_t n, uint32_t ctx, bool check_refused) {
    const uint64_t V = (uint64_t)VOCAB * sizeof(float);
    ds4_session **cpu_s = calloc(n, sizeof(*cpu_s));
    ds4_session **gpu_s = calloc(n, sizeof(*gpu_s));
    ds4_session **ref_s = check_refused ? calloc(n, sizeof(*ref_s)) : NULL;
    ds4_decode_item *cpu_it = calloc(n, sizeof(*cpu_it));
    ds4_decode_item *gpu_it = calloc(n, sizeof(*gpu_it));
    ds4_decode_item *ref_it = check_refused ? calloc(n, sizeof(*ref_it)) : NULL;
    uint32_t *pos = calloc(n, sizeof(*pos));
    int *tok = calloc(n, sizeof(*tok));
    bool ok = cpu_s && gpu_s && cpu_it && gpu_it && pos && tok && (!check_refused || (ref_s && ref_it));
    for (uint32_t r = 0; ok && r < n; r++) {
        cpu_s[r] = session_new(e, ctx);
        gpu_s[r] = session_new(e, ctx);
        if (check_refused) ref_s[r] = session_new(e, ctx);
        struct ds4_hy4_graph *seeds[3] = {
            cpu_s[r] ? cpu_s[r]->hy4_graph : NULL,
            gpu_s[r] ? gpu_s[r]->hy4_graph : NULL,
            check_refused && ref_s[r] ? ref_s[r]->hy4_graph : NULL,
        };
        ok = seeds[0] && seeds[1] && (!check_refused || seeds[2]) && seed_caches(seeds, check_refused ? 3u : 2u);
        if (!ok) break;
        pos[r] = case_pos(r, ctx);
        tok[r] = (int)((r * 13u + 5u) % 64u);
        const int32_t t0 = (int32_t)((r * 11u + 3u) % 64u);
        const int32_t t1 = r % 5u == 4u ? DS4_ENGRAM_DEAD : (int32_t)(r * 5u % 64u);
        ds4_session *slist[3] = { cpu_s[r], gpu_s[r], check_refused ? ref_s[r] : NULL };
        for (uint32_t k = 0; k < (check_refused ? 3u : 2u); k++) {
            slist[k]->hy4_graph->eng_tail[0] = t0;
            slist[k]->hy4_graph->eng_tail[1] = t1;
            session_seed_pos(slist[k], pos[r]);
        }
        cpu_it[r] = (ds4_decode_item){ cpu_s[r], tok[r] };
        gpu_it[r] = (ds4_decode_item){ gpu_s[r], tok[r] };
        if (check_refused) ref_it[r] = (ds4_decode_item){ ref_s[r], tok[r] };
    }
    if (ok) {
        ds4_batch_paths paths = {0};
        const uint64_t before_cpu = g_hy4_engram_gpu_calls;
        g_hy4_engram_gpu = 0;
        ok = ds4_gpu_begin_commands() != 0 &&
             ds4_family_hy4.batch.encode(cpu_it, (int)n, e, NULL, NULL, 0, &paths);
        ok = ds4_gpu_end_commands() != 0 && ok;
        ok = ok && ds4_family_hy4.batch.read_logits(cpu_it, (int)n, e, NULL, &paths) &&
             g_hy4_engram_gpu_calls == before_cpu;
        for (uint32_t r = 0; ok && r < n; r++) ds4_family_hy4.batch.committed(cpu_s[r], pos[r], false, &paths);
    }
    if (ok) {
        ds4_batch_paths paths = {0};
        const uint64_t before_gpu = g_hy4_engram_gpu_calls;
        g_hy4_engram_gpu = 1;
        ok = ds4_gpu_begin_commands() != 0 &&
             ds4_family_hy4.batch.encode(gpu_it, (int)n, e, NULL, NULL, 0, &paths);
        ok = ds4_gpu_end_commands() != 0 && ok;
        ok = ok && ds4_family_hy4.batch.read_logits(gpu_it, (int)n, e, NULL, &paths) &&
             g_hy4_engram_gpu_calls == before_gpu + 1u;
        for (uint32_t r = 0; ok && r < n; r++) ds4_family_hy4.batch.committed(gpu_s[r], pos[r], false, &paths);
    }
    if (ok && check_refused) {
        ds4_batch_paths paths = {0};
        const uint64_t before_ref = g_hy4_engram_gpu_calls;
        e->gpu_table_refused = true;
        g_hy4_engram_gpu = 1;
        ok = ds4_gpu_begin_commands() != 0 &&
             ds4_family_hy4.batch.encode(ref_it, (int)n, e, NULL, NULL, 0, &paths);
        ok = ds4_gpu_end_commands() != 0 && ok;
        ok = ok && ds4_family_hy4.batch.read_logits(ref_it, (int)n, e, NULL, &paths) &&
             g_hy4_engram_gpu_calls == before_ref;
        e->gpu_table_refused = false;
        for (uint32_t r = 0; ok && r < n; r++) ds4_family_hy4.batch.committed(ref_s[r], pos[r], false, &paths);
    }
    g_hy4_engram_gpu = -1;
    for (uint32_t r = 0; ok && r < n; r++) {
        ok = same_bytes((const uint8_t *)gpu_s[r]->logits, (const uint8_t *)cpu_s[r]->logits, V,
                        "GPU Engram batch logits", r) &&
             same_session_state(gpu_s[r]->hy4_graph, cpu_s[r]->hy4_graph, r) &&
             same_caches(gpu_s[r]->hy4_graph, cpu_s[r]->hy4_graph, pos[r], r);
        if (ok && check_refused)
            ok = same_bytes((const uint8_t *)ref_s[r]->logits, (const uint8_t *)cpu_s[r]->logits, V,
                            "refused Engram fallback batch logits", r);
    }
    for (uint32_t r = 0; r < n; r++) {
        if (cpu_s) ds4_session_free(cpu_s[r]);
        if (gpu_s) ds4_session_free(gpu_s[r]);
        if (ref_s) ds4_session_free(ref_s[r]);
    }
    free(cpu_s); free(gpu_s); free(ref_s);
    free(cpu_it); free(gpu_it); free(ref_it);
    free(pos); free(tok);
    if (!ok) fprintf(stderr, "hy4 batch: GPU Engram parity failed for B=%u\n", n);
    return ok ? 0 : 1;
}

static int engram_gpu_check(ds4_engine *e, uint32_t ctx) {
    const uint64_t table_rows = ENGRAM_PRIME * HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS;
    const uint64_t table_bytes = table_rows * HY4_N_PLE_HEAD_DIM;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t delta = 4192u;
    const uint64_t file_offset = page + delta;
    const uint64_t map_bytes = ((delta + table_bytes + page - 1u) / page) * page;
    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof(path), "%s/hy4-engram-gpu-XXXXXX", dir && dir[0] ? dir : ".");
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    unlink(path);

    const size_t file_size = (size_t)(page + map_bytes);
    uint8_t *buf = malloc(file_size);
    if (!buf) { close(fd); return 1; }
    memset(buf, 0x7f, file_size);
    uint32_t code = 0u;
    for (uint64_t i = 0; i < table_bytes; i++) {
        uint8_t b;
        if (code < 256u) {
            while (code < 256u && (code & 0x7fu) == 0x7fu) code++;
            b = code < 256u ? (uint8_t)code++ : 0u;
        } else {
            b = (uint8_t)(muse_rand_u32() & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b ^= 1u;
        }
        buf[file_offset + i] = b;
    }
    const bool wrote = pwrite(fd, buf, file_size, 0) == (ssize_t)file_size;
    free(buf);
    if (!wrote) { close(fd); return 1; }

    void *map = mmap(NULL, (size_t)map_bytes, PROT_READ, MAP_SHARED, fd, (off_t)page);
    if (map == MAP_FAILED) { close(fd); return 1; }

    const ds4_model saved_model = e->model;
    ds4_engine_session_workspace_free(e);
    bool saved_engram[DS4_MAX_LAYER];
    memcpy(saved_engram, g_hy4_engram, sizeof(saved_engram));
    g_hy4_engram[1] = g_hy4_engram[5] = g_hy4_engram[13] = g_hy4_engram[21] = true;

    ds4_tensor e4m3_table = {
        .type = DS4_TENSOR_F8_E4M3,
        .ndim = 2,
        .dim = { HY4_N_PLE_HEAD_DIM, table_rows, 1 },
        .abs_offset = file_offset,
        .bytes = table_bytes,
    };
    e->model.ngram_fd = fd;
    e->model.ngram_tensor = &e4m3_table;
    e->model.ngram_map = (const uint8_t *)map;
    e->model.ngram_map_bytes = map_bytes;
    e->model.ngram_map_delta = (uint32_t)delta;
    e->model.ngram_configured = true;
    g_hy4_engram_kept_map = g_hy4_engram_refused_map = NULL;
    g_hy4_engram_kept_bytes = g_hy4_engram_refused_bytes = 0u;
    g_hy4_engram_gpu = -1;
    unsetenv("DS4_HY4_ENGRAM_GPU");

    bool ok = hy4_engram_table_readable(&e->model);
    e->model.ngram_map_delta = (uint32_t)map_bytes;
    ok = ok && !hy4_engram_table_readable(&e->model);
    e->model.ngram_map_delta = (uint32_t)delta;
    e->model.ngram_map_bytes = map_bytes - 1u;
    ok = ok && !hy4_engram_table_readable(&e->model);
    e->model.ngram_map_bytes = map_bytes;

    struct ds4_hy4_graph *probe = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
    ok = ok && probe != NULL;
    if (ok && ds4_gpu_model_residency_planned()) {
        ok = hy4_engram_gpu_engine_ok(e) && hy4_family_gpu_table_bytes(e) == map_bytes;
        ds4_startup_memory sm;
        ds4_engine_startup_memory(e, (int)SMALL_CTX, &sm);
        ok = ok && sm.gpu_table_bytes == map_bytes &&
             ds4_engine_memory_admit(e, (int)SMALL_CTX, NULL, sm.total) && !e->gpu_table_refused &&
             ds4_engine_memory_admit(e, (int)SMALL_CTX, NULL, sm.total - 1u) && e->gpu_table_refused;
        e->gpu_table_refused = false;

        g_hy4_engram_kept_map = e->model.ngram_map;
        g_hy4_engram_kept_bytes = e->model.ngram_map_bytes;
        g_hy4_engram_refused_map = e->model.ngram_map;
        g_hy4_engram_refused_bytes = e->model.ngram_map_bytes;
        ok = ok && hy4_family_prepare(e, NULL, NULL) == 0 &&
             !g_hy4_engram_kept_map && !g_hy4_engram_kept_bytes &&
             !g_hy4_engram_refused_map && !g_hy4_engram_refused_bytes;
        g_hy4_engram_kept_map = e->model.ngram_map;
        g_hy4_engram_kept_bytes = e->model.ngram_map_bytes;
        const ds4_engine_options tp_none = {0};
        ok = ok && hy4_family_tp_open(e, &tp_none, false) &&
             !g_hy4_engram_kept_map && !g_hy4_engram_kept_bytes;

        g_hy4_tp_worker = true;
        g_hy4_tp_arm = HY4_TP_EXPERTS;
        ok = ok && hy4_family_gpu_table_bytes(e) == 0u;
        g_hy4_tp_worker = false;
        e->ssd_streaming = true;
        ok = ok && hy4_family_gpu_table_bytes(e) == 0u && !hy4_engram_gpu_wanted(e, probe);
        e->ssd_streaming = false;
        e->weights.bound_layer_end = 0u;
        ok = ok && hy4_family_gpu_table_bytes(e) == 0u;
        e->weights.bound_layer_end = HY4_N_TRUNK - 1u;
        e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
        e->distributed.layers.set = true;
        e->distributed.layers.start = 0u;
        e->distributed.layers.end = 20u;
        ok = ok && hy4_family_gpu_table_bytes(e) == map_bytes;
        e->distributed.role = DS4_DISTRIBUTED_NONE;
        e->distributed.layers.set = false;
        setenv("DS4_TP_TABLES_FROM_LEADER", "1", 1);
        ds4_disk_rows_set_worker(true);
        ok = ok && ds4_disk_rows_tables_remote() && hy4_family_gpu_table_bytes(e) == 0u &&
             !hy4_engram_gpu_wanted(e, probe);
        ds4_disk_rows_set_worker(false);
        unsetenv("DS4_TP_TABLES_FROM_LEADER");
        setenv("DS4_HY4_ENGRAM_GPU", "0", 1);
        g_hy4_engram_gpu = -1;
        ok = ok && !hy4_engram_gpu_engine_ok(e) && hy4_family_gpu_table_bytes(e) == 0u &&
             !hy4_engram_gpu_wanted(e, probe);
        unsetenv("DS4_HY4_ENGRAM_GPU");
        g_hy4_engram_gpu = -1;

        e->tp.active = true;
        e->tp.rank = 1;
        g_hy4_tp_arm = HY4_TP_HEADS;
        ok = ok && !hy4_engram_gpu_table_ready(e) && !hy4_engram_gpu_wanted(e, probe);
        ds4_session *tp_s = ok ? session_new(e, SMALL_CTX) : NULL;
        ok = ok && tp_s != NULL && hy4_engram_gpu_table_ready(e) &&
             hy4_engram_gpu_wanted(e, tp_s->hy4_graph);
        e->gpu_table_refused = true;
        ok = ok && !hy4_engram_gpu_wanted(e, tp_s->hy4_graph);
        e->gpu_table_refused = false;
        ds4_session_free(tp_s);
        e->tp.active = false;
        e->tp.rank = 0;
        g_hy4_tp_arm = HY4_TP_EXPERTS;
        ds4_engine_session_workspace_free(e);
    }
    hy4_graph_free(probe);
    if (!ok) fprintf(stderr, "hy4 batch: GPU Engram residency policy checks failed\n");

    const bool pinned = ok && ds4_gpu_model_residency_planned() && hy4_engram_gpu_table_ready(e);
    if (ok && ds4_gpu_model_residency_planned() && !pinned) {
        fprintf(stderr, "hy4 batch: could not pin synthetic HY4 Engram table for GPU tests\n");
        ok = false;
    }

    if (ok && pinned) {
        const uint64_t V = (uint64_t)VOCAB * sizeof(float);
        struct ds4_hy4_graph *a = hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, NULL);
        struct ds4_hy4_graph *b = a ? hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, a) : NULL;
        struct ds4_hy4_graph *c = a ? hy4_graph_alloc(ctx, 0, HY4_N_TRUNK - 1u, e, a) : NULL;
        float *la = malloc(V), *lb = malloc(V), *lc = malloc(V);
        const uint32_t pos = 301u;
        const int one[1] = { 17 }, four[4] = { 5, 42, 63, 19 };
        struct ds4_hy4_graph *seeds[] = { a, b, c };
        ok = a && b && c && la && lb && lc && seed_caches(seeds, 3u);
        if (ok) {
            for (uint32_t k = 0; k < 3u; k++) {
                seeds[k]->pos = pos;
                seeds[k]->valid = true;
                seeds[k]->eng_tail[0] = 9;
                seeds[k]->eng_tail[1] = 31;
            }
            const uint64_t c0 = g_hy4_engram_gpu_calls;
            g_hy4_engram_gpu = 0;
            ok = hy4_forward(a, e, one, 1u, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, la) &&
                 g_hy4_engram_gpu_calls == c0;
            g_hy4_engram_gpu = 1;
            ok = ok && hy4_forward(b, e, one, 1u, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, lb) &&
                 g_hy4_engram_gpu_calls == c0 + 1u;
            e->gpu_table_refused = true;
            ok = ok && hy4_forward(c, e, one, 1u, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, lc) &&
                 g_hy4_engram_gpu_calls == c0 + 1u;
            e->gpu_table_refused = false;
            ok = ok && same_bytes((const uint8_t *)lb, (const uint8_t *)la, V, "single-stream GPU Engram logits", 0) &&
                 same_bytes((const uint8_t *)lc, (const uint8_t *)la, V, "single-stream refused Engram logits", 0) &&
                 same_session_state(b, a, 0) && same_caches(b, a, pos, 0);

            const uint64_t c1 = g_hy4_engram_gpu_calls;
            g_hy4_engram_gpu = 0;
            ok = ok && hy4_forward(a, e, four, 4u, pos + 1u, 0, HY4_N_TRUNK - 1u, NULL, NULL, la) &&
                 g_hy4_engram_gpu_calls == c1;
            g_hy4_engram_gpu = 1;
            ok = ok && hy4_forward(b, e, four, 4u, pos + 1u, 0, HY4_N_TRUNK - 1u, NULL, NULL, lb) &&
                 g_hy4_engram_gpu_calls == c1 + 1u &&
                 same_bytes((const uint8_t *)lb, (const uint8_t *)la, V, "four-row GPU Engram logits", 0) &&
                 same_session_state(b, a, 0);
            for (uint32_t r = 0; ok && r < 4u; r++) ok = same_caches(b, a, pos + 1u + r, 0);
            g_hy4_engram_gpu = -1;
        }
        hy4_graph_free(c);
        hy4_graph_free(b);
        hy4_graph_free(a);
        free(la); free(lb); free(lc);
        if (!ok) fprintf(stderr, "hy4 batch: single-stream GPU Engram parity failed\n");
    }

    const uint32_t batch_ns[] = { 1u, 4u, 8u, 16u, 32u };
    for (size_t i = 0; ok && pinned && i < sizeof(batch_ns) / sizeof(batch_ns[0]); i++)
        ok = engram_gpu_batch_parity(e, batch_ns[i], SMALL_CTX, batch_ns[i] == 4u) == 0;

    if (ok && pinned) {
        const uint32_t pos = 50u;
        const int tok0 = 17;
        struct ds4_hy4_graph *g1 = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
        float *logits = malloc((size_t)VOCAB * sizeof(float));
        ok = g1 != NULL && logits != NULL;
        uint32_t target_row = 0u;
        if (ok) {
            g1->pos = pos;
            g1->valid = true;
            g1->eng_tail[0] = 9;
            g1->eng_tail[1] = 31;
            int32_t tail_probe[HY4_N_PLE_NGRAM - 1] = { 9, 31 };
            ok = hy4_engram_ids_build(g1, &tok0, pos, 1u, 0u, tail_probe);
            target_row = g_hy4_eng_ids[((size_t)2u * 4096u + 0u) * HY4_N_PLE_COLS + 5u];
        }
        const off_t byte_at = (off_t)(file_offset + (uint64_t)target_row * HY4_N_PLE_HEAD_DIM + 33u);
        uint8_t saved_byte = 0u;
        ok = ok && pread(fd, &saved_byte, 1, byte_at) == 1;
        const uint8_t nan_bytes[2] = { 0x7fu, 0xffu };
        for (size_t k = 0; ok && k < 2u; k++) {
            ok = pwrite(fd, &nan_bytes[k], 1, byte_at) == 1;
            g_hy4_engram_gpu = 1;
            ok = ok && !hy4_forward(g1, e, &tok0, 1u, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, logits) &&
                 g1->pos == pos && g1->eng_tail[0] == 9 && g1->eng_tail[1] == 31 && !g1->eng_gpu_used;

            ds4_session *bs[4] = {0};
            ds4_decode_item bit[4];
            for (uint32_t r = 0; ok && r < 4u; r++) {
                bs[r] = session_new(e, SMALL_CTX);
                ok = bs[r] != NULL;
                if (!ok) break;
                bs[r]->hy4_graph->pos = pos;
                bs[r]->hy4_graph->valid = true;
                bs[r]->hy4_graph->eng_tail[0] = r == 0u ? 9 : (int32_t)(r + 2u);
                bs[r]->hy4_graph->eng_tail[1] = r == 0u ? 31 : (int32_t)(r + 5u);
                session_seed_pos(bs[r], pos);
                bit[r] = (ds4_decode_item){ bs[r], r == 0u ? tok0 : (int)(r + 1u) };
            }
            char err[256] = "";
            ok = ok && ds4_sessions_eval_batch_native(bit, 4, e, NULL, NULL, err, sizeof(err)) != 0;
            for (uint32_t r = 0; ok && r < 4u; r++)
                ok = bs[r]->hy4_graph->pos == pos && bs[r]->checkpoint.len == 0 && !bs[r]->checkpoint_valid;
            for (uint32_t r = 0; r < 4u; r++) ds4_session_free(bs[r]);

            if (ok && k == 0u) {
                const uint32_t mg = SMALL_CTX + 1u;
                ds4_session **ms = calloc(mg, sizeof(*ms));
                ds4_decode_item *mit = calloc(mg, sizeof(*mit));
                ok = ms && mit;
                for (uint32_t r = 0; ok && r < mg; r++) {
                    ms[r] = session_new(e, SMALL_CTX);
                    ok = ms[r] != NULL;
                    if (!ok) break;
                    ms[r]->hy4_graph->pos = pos;
                    ms[r]->hy4_graph->valid = true;
                    ms[r]->hy4_graph->eng_tail[0] = r == 0u ? 9 : 1;
                    ms[r]->hy4_graph->eng_tail[1] = r == 0u ? 31 : 2;
                    session_seed_pos(ms[r], pos);
                    mit[r] = (ds4_decode_item){ ms[r], r == 0u ? tok0 : 3 };
                }
                err[0] = '\0';
                const uint64_t mg_calls = g_hy4_engram_gpu_calls;
                ok = ok && ds4_sessions_eval_batch_native(mit, (int)mg, e, NULL, NULL, err, sizeof(err)) != 0 &&
                     g_hy4_engram_gpu_calls == mg_calls + 1u;
                for (uint32_t r = 0; ok && r < mg; r++)
                    ok = ms[r]->hy4_graph->pos == pos && ms[r]->checkpoint.len == 0 && !ms[r]->checkpoint_valid;
                for (uint32_t r = 0; r < mg; r++) ds4_session_free(ms[r]);
                free(ms);
                free(mit);
            }
        }
        ok = ok && pwrite(fd, &saved_byte, 1, byte_at) == 1;
        g_hy4_engram_gpu = 1;
        ok = ok && hy4_forward(g1, e, &tok0, 1u, pos, 0, HY4_N_TRUNK - 1u, NULL, NULL, logits) &&
             g1->pos == pos + 1u && !g1->eng_gpu_used;
        g_hy4_engram_gpu = -1;
        hy4_graph_free(g1);
        free(logits);
        if (!ok) fprintf(stderr, "hy4 batch: GPU Engram NaN state preservation or recovery check failed\n");
    }

    ds4_engine_session_workspace_free(e);
    ds4_gpu_cleanup();
    munmap(map, (size_t)map_bytes);
    close(fd);
    e->model = saved_model;
    memcpy(g_hy4_engram, saved_engram, sizeof(saved_engram));
    g_hy4_engram_kept_map = g_hy4_engram_refused_map = NULL;
    g_hy4_engram_kept_bytes = g_hy4_engram_refused_bytes = 0u;
    g_hy4_engram_gpu = -1;
    if (!ok) return 1;
    printf("hy4 batch: GPU-resident Engram (4 tables, delta=%llu) matches CPU bit for bit on single-stream (1,4) "
           "and batches (1,4,8,16,32), flags 0x7f/0xff before advancing state (incl. multi-group), policy/fallback OK\n",
           (unsigned long long)delta);
    return 0;
}

static int batch_tapes_check(ds4_engine *e) {
    const int saved_moe_tiled = g_hy4_moe_tiled;
    const int saved_tapes = g_hy4_batch_tapes;
    const int saved_attn_batch = g_hy4_attn_batch;
    const uint64_t V_bytes = (uint64_t)VOCAB * sizeof(float);
    bool ok = true;
    g_hy4_moe_tiled = 0;

    const uint32_t ns[3] = { 4u, 8u, 16u };
    for (size_t ni = 0; ok && ni < 3u; ni++) {
        const uint32_t n = ns[ni];
        ds4_session *bat_s[16] = {0}, *tap_s[16] = {0}, *off_s[16] = {0};
        ds4_decode_item bat_it[16], tap_it[16], off_it[16];
        uint32_t pos[16];
        for (uint32_t r = 0; ok && r < n; r++) {
            const uint32_t rctx = (r & 1u) ? CTX : SMALL_CTX;
            bat_s[r] = session_new(e, rctx);
            tap_s[r] = session_new(e, rctx);
            off_s[r] = session_new(e, rctx);
            struct ds4_hy4_graph *seeds[3] = { bat_s[r] ? bat_s[r]->hy4_graph : NULL,
                                               tap_s[r] ? tap_s[r]->hy4_graph : NULL,
                                               off_s[r] ? off_s[r]->hy4_graph : NULL };
            ok = seeds[0] && seeds[1] && seeds[2] && seed_caches(seeds, 3u);
            if (!ok) break;
            pos[r] = case_pos(r, rctx);
            const int tok = (int)((r * 17u + 3u) % 64u);
            session_seed_pos(bat_s[r], pos[r]);
            session_seed_pos(tap_s[r], pos[r]);
            session_seed_pos(off_s[r], pos[r]);
            bat_it[r] = (ds4_decode_item){ bat_s[r], tok };
            tap_it[r] = (ds4_decode_item){ tap_s[r], tok };
            off_it[r] = (ds4_decode_item){ off_s[r], tok };
        }
        char err[256] = "";
        setenv("DS4_HY4_ATTN_BATCH", "0", 1);
        setenv("DS4_HY4_BATCH_TAPES", "0", 1);
        g_hy4_attn_batch = -1;
        g_hy4_batch_tapes = -1;
        const uint64_t t_off0 = g_hy4_batch_tapes_calls, r_off0 = g_hy4_batch_rope_calls;
        const uint64_t o_off0 = g_hy4_attn_batch_own_calls, l_off0 = g_hy4_attn_batch_look_calls;
        ok = ok && ds4_sessions_eval_batch_native(off_it, (int)n, e, NULL, NULL, err, sizeof(err)) == 0 &&
             g_hy4_batch_tapes_calls == t_off0 && g_hy4_batch_rope_calls == r_off0 &&
             g_hy4_attn_batch_own_calls == o_off0 && g_hy4_attn_batch_look_calls == l_off0;

        unsetenv("DS4_HY4_BATCH_TAPES");
        g_hy4_batch_tapes = -1;
        const uint64_t t_tap0 = g_hy4_batch_tapes_calls, r_tap0 = g_hy4_batch_rope_calls;
        const uint64_t o_tap0 = g_hy4_attn_batch_own_calls, l_tap0 = g_hy4_attn_batch_look_calls;
        ok = ok && ds4_sessions_eval_batch_native(tap_it, (int)n, e, NULL, NULL, err, sizeof(err)) == 0 &&
             g_hy4_batch_tapes_calls > t_tap0 && g_hy4_batch_rope_calls == r_tap0 + HY4_N_TRUNK &&
             g_hy4_attn_batch_own_calls == o_tap0 && g_hy4_attn_batch_look_calls == l_tap0;

        unsetenv("DS4_HY4_ATTN_BATCH");
        g_hy4_attn_batch = -1;
        const uint64_t t_bat0 = g_hy4_batch_tapes_calls, r_bat0 = g_hy4_batch_rope_calls;
        const uint64_t o_bat0 = g_hy4_attn_batch_own_calls, l_bat0 = g_hy4_attn_batch_look_calls;
        ok = ok && ds4_sessions_eval_batch_native(bat_it, (int)n, e, NULL, NULL, err, sizeof(err)) == 0 &&
             g_hy4_batch_tapes_calls == t_bat0 && g_hy4_batch_rope_calls == r_bat0 + HY4_N_TRUNK &&
             g_hy4_attn_batch_own_calls == o_bat0 + HY4_N_TRUNK &&
             g_hy4_attn_batch_look_calls == l_bat0 + HY4_N_TRUNK;

        for (uint32_t r = 0; ok && r < n; r++) {
            ok = same_bytes((const uint8_t *)bat_s[r]->logits, (const uint8_t *)off_s[r]->logits, V_bytes,
                            "direct batch attn logits", r) &&
                 same_session_state(bat_s[r]->hy4_graph, off_s[r]->hy4_graph, r) &&
                 same_caches(bat_s[r]->hy4_graph, off_s[r]->hy4_graph, pos[r], r) &&
                 same_bytes((const uint8_t *)tap_s[r]->logits, (const uint8_t *)off_s[r]->logits, V_bytes,
                            "batch tapes logits", r) &&
                 same_session_state(tap_s[r]->hy4_graph, off_s[r]->hy4_graph, r) &&
                 same_caches(tap_s[r]->hy4_graph, off_s[r]->hy4_graph, pos[r], r);
        }
        if (ok) {
            struct ds4_hy4_graph *o = hy4_batch_owner(bat_it, (int)n);
            int32_t gpu_ids[16];
            ok = ds4_gpu_begin_commands() != 0 &&
                 ds4_gpu_core_argmax_rows_tensor(o->tok_ids, o->batch_logits, VOCAB, n) != 0;
            ok = ds4_gpu_end_commands() != 0 && ok &&
                 ds4_gpu_tensor_read(o->tok_ids, 0, gpu_ids, (uint64_t)n * sizeof(int32_t)) != 0;
            for (uint32_t r = 0; ok && r < n; r++)
                ok = gpu_ids[r] == sample_argmax(bat_s[r]->logits, VOCAB);
        }
        for (uint32_t r = 0; r < n; r++) {
            ds4_session_free(bat_s[r]);
            ds4_session_free(tap_s[r]);
            ds4_session_free(off_s[r]);
        }
        ds4_engine_session_workspace_free(e);
        if (ok && (n == 8u || n == 16u)) {
            ds4_session *bm_s[16] = {0};
            ds4_decode_item bm_it[16];
            struct ds4_hy4_graph *bm_g[16];
            uint32_t bm_pos[16];
            hy4_rows *bm_v[2] = { calloc(n, sizeof(hy4_rows)), calloc(n, sizeof(hy4_rows)) };
            bool bm_ok = bm_v[0] && bm_v[1];
            for (uint32_t r = 0; bm_ok && r < n; r++) {
                bm_s[r] = session_new(e, CTX);
                bm_ok = bm_s[r] != NULL && seed_caches(&bm_s[r]->hy4_graph, 1u);
                if (!bm_ok) break;
                bm_g[r] = bm_s[r]->hy4_graph;
                bm_g[r]->rows_exact = true;
                bm_pos[r] = 1800u + r * 13u;
                session_seed_pos(bm_s[r], bm_pos[r]);
                bm_it[r] = (ds4_decode_item){ bm_s[r], (int)((r * 17u + 3u) % 64u) };
            }
            struct ds4_hy4_graph *bm_o = bm_ok ? hy4_batch_owner(bm_it, (int)n) : NULL;
            for (uint32_t r = 0; bm_ok && r < n; r++) {
                bm_ok = hy4_rows_view(&bm_v[0][r], bm_o, r, HY4_N_HEAD_SWA) &&
                        hy4_rows_view(&bm_v[1][r], bm_o, r, HY4_N_HEAD);
            }
            if (bm_ok) {
                const int bm_rounds = 6;
                double own_ms[3] = { 0.0, 0.0, 0.0 }, look_ms[3] = { 0.0, 0.0, 0.0 };
                double own_gpu[3] = { 0.0, 0.0, 0.0 }, look_gpu[3] = { 0.0, 0.0, 0.0 };
                for (int rd = -1; bm_ok && rd < bm_rounds; rd++) {
                    for (int mode = 0; bm_ok && mode < 3; mode++) {
                        g_hy4_attn_batch = mode == 2 ? 1 : 0;
                        g_hy4_batch_tapes = mode == 1 ? 1 : 0;
                        (void)ds4_gpu_take_busy_ms();
                        const double t0 = now_sec();
                        bm_ok = ds4_gpu_begin_commands() != 0;
                        for (uint32_t il = 0; bm_ok && il < HY4_N_TRUNK; il++) {
                            const bool sp = ds4_hy4_layer_is_sparse(il);
                            const hy4_rows_stage_ctx sc = { bm_g, bm_v[sp ? 1 : 0], bm_pos, &e->model, &e->weights.layer[il], il, true };
                            bm_ok = mode == 2
                                ? hy4_rows_own_batch(bm_o, bm_g, bm_pos, n, &e->model, &e->weights.layer[il], il)
                                : hy4_rows_taped_run(n, hy4_rows_own_cb, (void *)&sc, true);
                        }
                        bm_ok = ds4_gpu_end_commands() != 0 && bm_ok;
                        ds4_gpu_synchronize();
                        const double dt_o = (now_sec() - t0) * 1e3, g_o = ds4_gpu_take_busy_ms();

                        (void)ds4_gpu_take_busy_ms();
                        const double t1 = now_sec();
                        bm_ok = bm_ok && ds4_gpu_begin_commands() != 0;
                        for (uint32_t il = 0; bm_ok && il < HY4_N_TRUNK; il++) {
                            const bool sp = ds4_hy4_layer_is_sparse(il);
                            const hy4_rows_stage_ctx sc = { bm_g, bm_v[sp ? 1 : 0], bm_pos, &e->model, &e->weights.layer[il], il, true };
                            bm_ok = mode == 2
                                ? hy4_rows_look_batch(bm_o, bm_g, bm_pos, n, &e->model, &e->weights.layer[il], il)
                                : hy4_rows_taped_run(n, hy4_rows_look_cb, (void *)&sc, true);
                        }
                        bm_ok = ds4_gpu_end_commands() != 0 && bm_ok;
                        ds4_gpu_synchronize();
                        const double dt_l = (now_sec() - t1) * 1e3, g_l = ds4_gpu_take_busy_ms();
                        if (rd >= 0) {
                            own_ms[mode] += dt_o; own_gpu[mode] += g_o;
                            look_ms[mode] += dt_l; look_gpu[mode] += g_l;
                        }
                    }
                }
                if (bm_ok) {
                    printf("hy4 batch: 42L own (B=%u, CTX=%u, wall/gpu): serial %.2f/%.2f ms | taped %.2f/%.2f ms | batch %.2f/%.2f ms (%.2fx vs taped)\n",
                           n, CTX, own_ms[0] / bm_rounds, own_gpu[0] / bm_rounds,
                           own_ms[1] / bm_rounds, own_gpu[1] / bm_rounds,
                           own_ms[2] / bm_rounds, own_gpu[2] / bm_rounds,
                           own_ms[1] / own_ms[2]);
                    printf("hy4 batch: 42L look (B=%u, CTX=%u, wall/gpu): serial %.2f/%.2f ms | taped %.2f/%.2f ms | batch %.2f/%.2f ms (%.2fx vs taped)\n",
                           n, CTX, look_ms[0] / bm_rounds, look_gpu[0] / bm_rounds,
                           look_ms[1] / bm_rounds, look_gpu[1] / bm_rounds,
                           look_ms[2] / bm_rounds, look_gpu[2] / bm_rounds,
                           look_ms[1] / look_ms[2]);
                    fflush(stdout);
                }
                g_hy4_moe_tiled = 1;
                double step_ms[2] = { 0, 0 }, step_gpu[2] = { 0, 0 };
                for (int rd = -1; bm_ok && rd < bm_rounds; rd++) {
                    for (int mi = 0; bm_ok && mi < 2; mi++) {
                        g_hy4_attn_batch = mi;
                        g_hy4_batch_tapes = 1;
                        for (uint32_t r = 0; r < n; r++) session_seed_pos(bm_s[r], bm_pos[r]);
                        (void)ds4_gpu_take_busy_ms();
                        const double t0 = now_sec();
                        bm_ok = ds4_sessions_eval_batch_native(bm_it, (int)n, e, NULL, NULL, err, sizeof(err)) == 0;
                        ds4_gpu_synchronize();
                        const double dt = (now_sec() - t0) * 1e3, gp = ds4_gpu_take_busy_ms();
                        if (rd >= 0) { step_ms[mi] += dt; step_gpu[mi] += gp; }
                    }
                }
                if (bm_ok) {
                    printf("hy4 batch: 42L step interleaved (B=%u, wall/gpu): taped %.2f/%.2f ms | batch %.2f/%.2f ms (%.2fx)\n",
                           n, step_ms[0] / bm_rounds, step_gpu[0] / bm_rounds,
                           step_ms[1] / bm_rounds, step_gpu[1] / bm_rounds, step_ms[0] / step_ms[1]);
                    fflush(stdout);
                }
                g_hy4_moe_tiled = 0;
                g_hy4_attn_batch = -1;
                g_hy4_batch_tapes = -1;
            }
            for (uint32_t r = 0; r < n; r++) {
                if (bm_v[0]) hy4_rows_free(&bm_v[0][r]);
                if (bm_v[1]) hy4_rows_free(&bm_v[1][r]);
                ds4_session_free(bm_s[r]);
            }
            free(bm_v[0]);
            free(bm_v[1]);
            ds4_engine_session_workspace_free(e);
            ok = ok && bm_ok;
        }
        if (!ok) fprintf(stderr, "hy4 batch: batch attn/tapes/RoPE/argmax parity failed for B=%u: %s\n", n, err);
    }

    if (ok) {
        enum { E = HY4_N_EMBD, LAT = HY4_N_FF_EXP };
        const uint32_t rows_list[5] = { 2u, 4u, 8u, 9u, 16u };
        const ds4_tensor *w0 = e->weights.layer[2].ffn_gate_exps;
        ds4_tensor q4_a = *w0, q4_b = *w0;
        q4_a.dim[0] = LAT; q4_a.dim[1] = E; q4_a.type = DS4_TENSOR_Q4_K;
        q4_b.dim[0] = LAT; q4_b.dim[1] = E; q4_b.type = DS4_TENSOR_Q4_K;
        q4_b.abs_offset = e->weights.layer[2].ffn_up_exps->abs_offset;
        struct ds4_hy4_graph *g = hy4_graph_alloc(SMALL_CTX, 0, HY4_N_TRUNK - 1u, e, NULL);
        if (g) g->rows_exact = true;
        float *x0 = malloc(16u * LAT * sizeof(float)), *x1 = malloc(16u * LAT * sizeof(float));
        float *got0 = malloc(16u * E * sizeof(float)), *got1 = malloc(16u * E * sizeof(float));
        float *ref0 = malloc(16u * E * sizeof(float)), *ref1 = malloc(16u * E * sizeof(float));
        ok = g && x0 && x1 && got0 && got1 && ref0 && ref1;
        if (ok) {
            random_floats(x0, 16u * LAT, 0.5f);
            random_floats(x1, 16u * LAT, 0.5f);
            ok = ds4_gpu_tensor_write(g->moe, 0, x0, 16u * LAT * sizeof(float)) &&
                 ds4_gpu_tensor_write(g->shared_mid, 0, x1, 16u * LAT * sizeof(float));
        }
        for (size_t ri = 0; ok && ri < 5u; ri++) {
            const uint32_t rows = rows_list[ri];
            ds4_gpu_tensor *const outs[2] = { g->ffn_out, g->shared_down };
            const ds4_tensor *const ws[2] = { &q4_a, &q4_b };
            const ds4_gpu_tensor *const xs[2] = { g->moe, g->shared_mid };
            ok = poison(g->ffn_out, (uint64_t)rows * E * sizeof(float)) &&
                 poison(g->shared_down, (uint64_t)rows * E * sizeof(float)) &&
                 ds4_gpu_begin_commands() != 0 &&
                 hy4_dense_join_each(g, &e->model, 2u, outs, ws, xs, rows);
            ok = ds4_gpu_end_commands() != 0 && ok &&
                 ds4_gpu_tensor_read(g->ffn_out, 0, got0, (uint64_t)rows * E * sizeof(float)) &&
                 ds4_gpu_tensor_read(g->shared_down, 0, got1, (uint64_t)rows * E * sizeof(float));
            ok = ok && ds4_gpu_begin_commands() != 0 &&
                 hy4_dense(g, g->ffn_out, &e->model, &q4_a, g->moe, rows) &&
                 hy4_dense(g, g->shared_down, &e->model, &q4_b, g->shared_mid, rows);
            ok = ds4_gpu_end_commands() != 0 && ok &&
                 ds4_gpu_tensor_read(g->ffn_out, 0, ref0, (uint64_t)rows * E * sizeof(float)) &&
                 ds4_gpu_tensor_read(g->shared_down, 0, ref1, (uint64_t)rows * E * sizeof(float)) &&
                 same_bytes((const uint8_t *)got0, (const uint8_t *)ref0, (uint64_t)rows * E * sizeof(float),
                            "Q4_K join_each out0", rows) &&
                 same_bytes((const uint8_t *)got1, (const uint8_t *)ref1, (uint64_t)rows * E * sizeof(float),
                            "Q4_K join_each out1", rows);
        }
        hy4_graph_free(g);
        free(x0); free(x1); free(got0); free(got1); free(ref0); free(ref1);
        if (!ok) fprintf(stderr, "hy4 batch: Q4_K join_each parity check failed\n");
    }

#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (ok) {
        enum { N = DS4_SESSION_BATCH_ROWS };
        ds4_session *gs[N] = {0}, *rs[N] = {0};
        ds4_decode_item git[N], rit[N];
        for (uint32_t r = 0; ok && r < N; r++) {
            gs[r] = session_new(e, SMALL_CTX);
            rs[r] = session_new(e, SMALL_CTX);
            struct ds4_hy4_graph *seeds[2] = { gs[r] ? gs[r]->hy4_graph : NULL, rs[r] ? rs[r]->hy4_graph : NULL };
            ok = seeds[0] && seeds[1] && seed_caches(seeds, 2u);
            if (!ok) break;
            const uint32_t p = case_pos(r, SMALL_CTX);
            const int tok = (int)(5u + r * 7u);
            session_seed_pos(gs[r], p);
            session_seed_pos(rs[r], p);
            git[r] = (ds4_decode_item){ gs[r], tok };
            rit[r] = (ds4_decode_item){ rs[r], tok };
        }
        char err[256] = "";
        ok = ok && ds4_sessions_eval_batch_native(rit, N, e, NULL, NULL, err, sizeof(err)) == 0;
        if (ok) {
            const int stop_tok = sample_argmax(rs[1]->logits, VOCAB);
            const int saved_eos = e->vocab.eos_id;
            e->vocab.eos_id = stop_tok;
            for (uint32_t r = 0; r < N; r++) {
                ds4_decode_mask mask = {0};
                if (r == 1u) { mask.exclude_stop = true; mask.eos_token = stop_tok; }
                gs[r]->spec_greedy_request = true;
                ds4_session_set_batch_gpu_argmax(gs[r], true, &mask);
            }
            ds4_batch_paths paths = {0};
            ok = ds4_gpu_begin_commands() != 0 &&
                 ds4_family_hy4.batch.encode(git, N, e, NULL, NULL, 0, &paths);
            ok = ds4_gpu_end_commands() != 0 && ok && paths.decode_gpu_argmax &&
                 paths.decode_logits == DS4_BATCH_LOGITS_FAMILY &&
                 ds4_family_hy4.batch.read_logits(git, N, e, NULL, &paths);
            for (uint32_t r = 0; ok && r < N; r++) {
                const uint32_t old_pos = gs[r]->hy4_graph->pos;
                ds4_family_hy4.batch.committed(gs[r], old_pos, false, &paths);
                if (r == 1u) {
                    ok = !gs[r]->logits_behind &&
                         same_bytes((const uint8_t *)gs[r]->logits, (const uint8_t *)rs[r]->logits, V_bytes,
                                    "GPU argmax stop-fallback logits", r);
                } else {
                    ok = gs[r]->logits_behind &&
                         ds4_session_argmax(gs[r]) == sample_argmax(rs[r]->logits, VOCAB);
                }
            }
            for (uint32_t r = 0; r < N; r++) ds4_session_set_batch_gpu_argmax(gs[r], false, NULL);
            e->vocab.eos_id = saved_eos;
        }
        for (uint32_t r = 0; r < N; r++) {
            ds4_session_free(gs[r]);
            ds4_session_free(rs[r]);
        }
        ds4_engine_session_workspace_free(e);
        if (!ok) fprintf(stderr, "hy4 batch: greedy batch GPU argmax parity/fallback check failed: %s\n", err);
    }
#endif

    unsetenv("DS4_HY4_ATTN_BATCH");
    unsetenv("DS4_HY4_BATCH_TAPES");
    g_hy4_attn_batch = saved_attn_batch;
    g_hy4_batch_tapes = saved_tapes;
    g_hy4_moe_tiled = saved_moe_tiled;
    if (!ok) return 1;
    printf("hy4 batch: direct batched attention/cache + taped rollback + serial rollback (B=4,8,16, bit-exact), "
           "Q4_K join_each (rows 2,4,8,9,16), and batch GPU argmax parity OK\n");
    return 0;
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
    if (moe_tiled_check(e)) return 1;
    if (batch_dfly_snap_check(e)) return 1;
    if (spec_wide_check(e)) return 1;
    if (batch_tapes_check(e)) return 1;
    if (engram_gpu_check(e, CTX)) return 1;
    return 0;
}
