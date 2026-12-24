#include "ds4_internal.h"
#include "core/ds4_core_moe_exact.h"
#include "models/hy4/ds4_hy4_gpu.h"

#define HY4_ARCH "hy4"
#define HY4_N_TRUNK (DS4_N_LAYER - DS4_N_NEXTN_PREDICT)
#define HY4_ARCH_ALT "hy_v4_flash"
#define HY4_KEY(name) snprintf(key, sizeof(key), "%s.%s", HY4_ARCH, name)
#define HY4_KEY_ALT(name) snprintf(key, sizeof(key), "%s.%s", HY4_ARCH_ALT, name)

enum {
    HY4_N_LAYER        = 42,
    HY4_N_EMBD         = 3072,
    HY4_N_HEAD         = 32,
    HY4_N_HEAD_SWA     = 64,
    HY4_N_HEAD_DIM     = 256,
    HY4_N_ROT          = 64,
    HY4_N_KEY_MLA      = 192,
    HY4_N_VALUE_MLA    = 256,
    HY4_N_KV_LORA      = 512,
    HY4_N_LORA_Q       = 1024,
    HY4_N_LORA_O       = 8192,
    HY4_N_OUT_GROUP    = 1,
    HY4_N_EXPERT       = 512,
    HY4_N_EXPERT_USED  = 16,
    HY4_N_EXPERT_SHARED = 1,
    HY4_N_FF_EXP       = 1536,
    HY4_N_FF_DENSE     = 13824,
    HY4_N_HC           = 4,
    HY4_N_SWA          = 512,
    HY4_N_KEY_POOL     = 2048,
    HY4_POOL_RATIO     = 4,
    HY4_N_INDEXER_HEAD = 16,
    HY4_N_INDEXER_HEAD_DIM = 128,
    HY4_N_INDEXER_TOP_K = 2048,
    HY4_N_PLE_HEAD_DIM = 96,
    HY4_N_PLE_COLS     = 16,
    HY4_N_PLE_HEADS    = 8,
    HY4_N_PLE_NGRAM    = 3,
    HY4_N_LEADING_DENSE = 1,
    HY4_N_ENGRAM_TABLES = 4,
    HY4_N_VISION_LAYER = 27,
    HY4_N_VISION_HEAD  = 16,
    HY4_N_VISION_EMBD  = 1152,
    HY4_N_VISION_MLP   = 4304,
    HY4_N_VISION_PATCH = 16,
    HY4_N_VISION_POS   = 128,
    HY4_N_VISION_MERGE = 2,
    HY4_N_VISION_OUT   = 3072,
    HY4_VISION_MIN_PIXELS = 4096,
    HY4_VISION_MAX_PIXELS = 4194304,
    HY4_MROPE_H        = 10,
    HY4_MROPE_W        = 10,
    HY4_PAYLOAD_STATE_WORDS = HY4_N_PLE_NGRAM - 1 + 5,
};

#define HY4_SPARSE_EVERY 4u
#define HY4_ENGRAM_FIRST_LAYER 1u
#define HY4_ENGRAM_STRIDE 10u
#define HY4_POOL_CARRY_BYTES ((uint64_t)HY4_POOL_RATIO * 2u * HY4_N_INDEXER_HEAD_DIM * sizeof(float))
#define HY4_PAYLOAD_TAG 0x48593402u
#define HY4_PAYLOAD_TAG_HALF 0x48593412u
#define HY4_SEAT_GUARD 0x48593453u

static bool g_hy4_sparse[DS4_MAX_LAYER];
static bool g_hy4_engram[DS4_MAX_LAYER];
static bool g_hy4_ready;

bool ds4_hy4_layer_is_sparse(uint32_t il) {
    return il < DS4_MAX_LAYER && g_hy4_sparse[il];
}

bool ds4_hy4_layer_has_engram(uint32_t il) {
    return il < DS4_MAX_LAYER && g_hy4_engram[il];
}

uint32_t ds4_hy4_layer_n_head(uint32_t il) {
    return ds4_hy4_layer_is_sparse(il) ? HY4_N_HEAD : HY4_N_HEAD_SWA;
}

static uint32_t hy4_u32(const ds4_model *m, const char *name) {
    char key[96];
    HY4_KEY(name);
    uint32_t v = 0;
    if (model_get_u32(m, key, &v)) return v;
    HY4_KEY_ALT(name);
    if (model_get_u32(m, key, &v)) return v;
    fprintf(stderr, "ds4: HY4-Flash's required metadata key is missing: %s.%s\n", HY4_ARCH, name);
    exit(1);
}

static bool hy4_u32_opt(const ds4_model *m, const char *name, uint32_t *out) {
    char key[96];
    HY4_KEY(name);
    if (model_get_u32(m, key, out)) return true;
    HY4_KEY_ALT(name);
    return model_get_u32(m, key, out);
}

static float hy4_f32(const ds4_model *m, const char *name) {
    char key[96];
    float v = 0.0f;
    HY4_KEY(name);
    if (model_get_f32_compat(m, key, &v)) return v;
    HY4_KEY_ALT(name);
    if (model_get_f32_compat(m, key, &v)) return v;
    fprintf(stderr, "ds4: HY4-Flash's required metadata key is missing: %s.%s\n", HY4_ARCH, name);
    exit(1);
}

static bool hy4_bool_opt(const ds4_model *m, const char *name, bool *out) {
    char key[96];
    HY4_KEY(name);
    if (model_get_bool(m, key, out)) return true;
    HY4_KEY_ALT(name);
    return model_get_bool(m, key, out);
}

static uint32_t hy4_u32_array(const ds4_model *m, const char *name, uint32_t *out, uint32_t cap,
                              uint32_t *n_out) {
    char first[96], second[96], key[96];
    const char *keys[2];
    HY4_KEY(name); snprintf(first, sizeof(first), "%s", key);
    HY4_KEY_ALT(name); snprintf(second, sizeof(second), "%s", key);
    keys[0] = first; keys[1] = second;
    return model_get_u32_array_any(m, keys, 2, out, cap, n_out);
}

static uint32_t *g_hy4_token_map;
static uint32_t g_hy4_token_map_n, g_hy4_token_map_capacity;
static uint64_t g_hy4_mult[HY4_N_ENGRAM_TABLES * HY4_N_PLE_NGRAM];
static uint32_t g_hy4_offs[HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS];
static uint32_t g_hy4_primes[HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS];
static ds4_engram_shape g_hy4_engram_shape;
static float g_hy4_rope_base;
static float g_hy4_rope_swa;

static void hy4_u64_array(const ds4_model *m, const char *name, uint64_t *out, uint32_t cap, uint32_t *n_out) {
    char key[96], first[96], second[96];
    HY4_KEY(name); snprintf(first, sizeof(first), "%s", key);
    HY4_KEY_ALT(name); snprintf(second, sizeof(second), "%s", key);
    config_read_u64_array(m, first, second, out, cap, n_out);
}

static bool hy4_f32_array(const ds4_model *m, const char *name, float *out, uint32_t cap,
                          uint32_t *n_out) {
    char key[96], first[96], second[96];
    HY4_KEY(name); snprintf(first, sizeof(first), "%s", key);
    HY4_KEY_ALT(name); snprintf(second, sizeof(second), "%s", key);
    const char *keys[2] = {first, second};
    for (int ik = 0; ik < 2; ik++) {
        ds4_array_ref arr = {0};
        if (!model_get_array(m, keys[ik], &arr) || arr.type != GGUF_VALUE_FLOAT32) continue;
        ds4_cursor c = cursor_at(m, arr.data_pos);
        const uint32_t n = arr.len < cap ? (uint32_t)arr.len : cap;
        for (uint32_t i = 0; i < n; i++)
            if (!cursor_read(&c, &out[i], sizeof(out[i]))) return false;
        *n_out = n;
        return true;
    }
    return false;
}

static void hy4_validate_config(const ds4_model *m) {
    ds4_shape s;
    memset(&s, 0, sizeof(s));
    s.name = "HY4-Flash";
    s.family = DS4_MODEL_FAMILY_HY4;
    s.variant = DS4_VARIANT_HY4;

    const uint32_t blocks = hy4_u32(m, "block_count");
    uint32_t draft = 0;
    (void)hy4_u32_opt(m, "nextn_predict_layers", &draft);
    s.n_layer = blocks;
    s.n_nextn_predict = draft;
    s.n_embd = hy4_u32(m, "embedding_length");
    s.n_head = HY4_N_HEAD_SWA;
    s.n_head_kv = hy4_u32(m, "attention.head_count_kv");
    s.n_head_dim = HY4_N_HEAD_DIM;
    s.n_value_dim = s.n_head_dim;
    s.n_rot = hy4_u32(m, "rope.dimension_count");
    s.n_kv_lora = hy4_u32(m, "attention.kv_lora_rank");
    s.n_lora_q = hy4_u32(m, "attention.q_lora_rank");
    s.n_lora_o = HY4_N_LORA_O;
    s.n_key_mla = HY4_N_KEY_MLA;
    s.n_value_mla = HY4_N_VALUE_MLA;
    s.n_out_group = 1;
    s.n_swa = hy4_u32(m, "attention.sliding_window");
    s.n_indexer_head = hy4_u32(m, "attention.indexer.head_count");
    s.n_indexer_head_dim = hy4_u32(m, "attention.indexer.key_length");
    s.n_indexer_top_k = hy4_u32(m, "attention.indexer.top_k");
    s.n_expert = hy4_u32(m, "expert_count");
    s.n_expert_used = hy4_u32(m, "expert_used_count");
    s.n_expert_shared = hy4_u32(m, "expert_shared_count");
    s.n_ff_exp = hy4_u32(m, "expert_feed_forward_length");
    s.n_moe_latent = hy4_u32(m, "expert_latent_length");
    s.n_ff_dense = hy4_u32(m, "feed_forward_length");
    s.n_leading_dense = hy4_u32(m, "leading_dense_block_count");
    s.n_hc = hy4_u32(m, "hyper_connection.count");
    s.n_ple_layer = HY4_N_ENGRAM_TABLES;
    s.n_ple_ngram = hy4_u32(m, "ple.ngram_size");
    s.n_ple_heads_per_ngram = hy4_u32(m, "ple.heads_per_ngram");
    s.n_ple_head_dim = hy4_u32(m, "embedding_length_per_layer_input");
    s.rms_eps = hy4_f32(m, "attention.layer_norm_rms_epsilon");
    s.post_norm_eps = s.rms_eps;
    s.expert_weight_scale = hy4_f32(m, "expert_weights_scale");
    s.rope_freq_base = hy4_f32(m, "rope.freq_base");
    s.compress_rope_freq_base = hy4_f32(m, "rope.freq_base_swa");
    g_hy4_rope_base = s.rope_freq_base > 0.0f ? s.rope_freq_base : DS4_ROPE_FREQ_BASE;
    g_hy4_rope_swa = s.compress_rope_freq_base > 0.0f ? s.compress_rope_freq_base : g_hy4_rope_base;
    s.rope_scale_factor = 1.0f;
    s.logit_scale = 1.0f;
    s.logit_softcap = 0.0f;

    uint32_t heads[DS4_MAX_LAYER], pattern[DS4_MAX_LAYER], indexer[DS4_MAX_LAYER];
    uint32_t n_heads = 0, n_pattern = 0, n_indexer = 0, n_clamp = 0;
    if (!hy4_u32_array(m, "attention.head_count", heads, DS4_MAX_LAYER, &n_heads) || n_heads != blocks)
        ds4_die("HY4-Flash's header does not carry one head count per block");
    if (!hy4_u32_array(m, "attention.sliding_window_pattern", pattern, DS4_MAX_LAYER, &n_pattern) ||
        n_pattern != blocks)
        ds4_die("HY4-Flash's header does not carry one window flag per block");
    if (!hy4_u32_array(m, "attention.indexer.types", indexer, DS4_MAX_LAYER, &n_indexer) ||
        n_indexer + draft != blocks)
        ds4_die("HY4-Flash's header does not carry one indexer flag per trunk block");
    float clamp[DS4_MAX_LAYER];
    if (!hy4_f32_array(m, "swiglu_clamp_exp", clamp, DS4_MAX_LAYER, &n_clamp) || n_clamp != blocks)
        ds4_die("HY4-Flash's header does not carry one SwiGLU clamp per block");
    for (uint32_t il = 1; il < n_clamp; il++)
        if (clamp[il] != clamp[0]) ds4_die("HY4-Flash's blocks do not share one SwiGLU clamp");
    s.swiglu_clamp_exp = clamp[0];
    for (uint32_t il = 0; il < s.n_layer; il++) {
        if (heads[il] != HY4_N_HEAD && heads[il] != HY4_N_HEAD_SWA)
            ds4_die("HY4-Flash's blocks are not 32 heads sparse and 64 heads windowed");
        g_hy4_sparse[il] = il < n_indexer ? indexer[il] != 0 : pattern[il] == 0;
    }
    memset(g_hy4_sparse + s.n_layer, 0, (DS4_MAX_LAYER - s.n_layer) * sizeof(*g_hy4_sparse));
    uint32_t ple_layers[DS4_MAX_LAYER], n_ple = 0;
    if (!hy4_u32_array(m, "ple.layers", ple_layers, DS4_MAX_LAYER, &n_ple) || n_ple != HY4_N_ENGRAM_TABLES)
        ds4_die("HY4-Flash's header does not name four Engram layers");
    memset(g_hy4_engram, 0, sizeof(g_hy4_engram));
    for (uint32_t i = 0; i < n_ple; i++) {
        if (ple_layers[i] >= DS4_MAX_LAYER) ds4_die("HY4-Flash's Engram layer is past this build's layers");
        if (i && ple_layers[i] <= ple_layers[i - 1])
            ds4_die("HY4-Flash's Engram layers are out of order");
        g_hy4_engram[ple_layers[i]] = true;
    }
    uint32_t n_mult = 0, n_offs = 0, n_primes = 0;
    hy4_u64_array(m, "ple.layer_multipliers", g_hy4_mult, HY4_N_ENGRAM_TABLES * HY4_N_PLE_NGRAM, &n_mult);
    if (n_mult != HY4_N_ENGRAM_TABLES * HY4_N_PLE_NGRAM)
        ds4_die("HY4-Flash's header does not carry three n-gram multipliers for each Engram layer");
    uint64_t offs64[HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS];
    uint64_t primes64[HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS];
    hy4_u64_array(m, "ple.head_offsets", offs64, HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS, &n_offs);
    hy4_u64_array(m, "ple.head_vocab_sizes", primes64, HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS, &n_primes);
    if (n_offs != HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS || n_primes != HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS)
        ds4_die("HY4-Flash's header does not carry sixteen Engram buckets for each Engram layer");
    const uint64_t bucket_rows = config_engram_buckets("HY4-Flash's Engram", offs64, primes64, n_offs,
                                                       g_hy4_offs, g_hy4_primes);
    const ds4_tensor *table = m->ngram_tensor ? m->ngram_tensor : model_find_tensor(m, "per_layer_token_embd.weight");
    if (table) {
        tensor_expect_layout(table, DS4_TENSOR_F8_E4M3, 2, HY4_N_PLE_HEAD_DIM, table->dim[1], 0);
        if (table->dim[1] > UINT32_MAX || table->bytes != table->dim[1] * HY4_N_PLE_HEAD_DIM)
            ds4_die("HY4-Flash's Engram table has invalid packed rows");
        if (table->dim[1] < bucket_rows) {
            fprintf(stderr, "ds4: HY4-Flash's Engram table has %" PRIu64 " rows, but its buckets reach %" PRIu64 " rows\n",
                    table->dim[1], bucket_rows);
            exit(1);
        }
    }
    const uint32_t pad_token = hy4_u32(m, "engram.pad_token_id");
    {
        char key[96];
        HY4_KEY("engram.token_map");
        ds4_array_ref ref = {0};
        if (!model_get_array(m, key, &ref)) {
            HY4_KEY_ALT("engram.token_map");
            if (!model_get_array(m, key, &ref))
                ds4_die("HY4-Flash's header does not carry its Engram token map");
        }
        if ((ref.type != GGUF_VALUE_UINT32 && ref.type != GGUF_VALUE_INT32) ||
            ref.len == 0 || ref.len > UINT32_MAX)
            ds4_die("HY4-Flash's Engram token map is not a u32 array");
        const uint32_t n_map = (uint32_t)ref.len;
        if (n_map > g_hy4_token_map_capacity) {
            uint32_t *map = malloc((size_t)n_map * sizeof(*map));
            if (!map) ds4_die("out of memory reading HY4-Flash's Engram token map");
            free(g_hy4_token_map);
            g_hy4_token_map = map;
            g_hy4_token_map_capacity = n_map;
        }
        uint32_t got = 0;
        if (!hy4_u32_array(m, "engram.token_map", g_hy4_token_map, n_map, &got) || got != n_map)
            ds4_die("HY4-Flash's Engram token map was not read");
        g_hy4_token_map_n = n_map;
        uint32_t compressed = 0;
        for (uint32_t i = 0; i < n_map; i++)
            if (g_hy4_token_map[i] >= compressed) compressed = g_hy4_token_map[i] + 1u;
        if (compressed == 0 || compressed > INT32_MAX) ds4_die("HY4-Flash's Engram token map is out of range");
        if (pad_token >= n_map) ds4_die("HY4-Flash's Engram pad token is outside its token map");
        g_hy4_engram_shape = (ds4_engram_shape){
            .token_map = g_hy4_token_map, .vocab_size = n_map, .compressed_vocab_size = compressed,
            .pad_id = g_hy4_token_map[pad_token], .dead = DS4_ENGRAM_DEAD, .cut = false,
            .layers = HY4_N_ENGRAM_TABLES, .ngram = HY4_N_PLE_NGRAM, .heads = HY4_N_PLE_HEADS,
            .multipliers = g_hy4_mult, .primes = g_hy4_primes, .offsets = g_hy4_offs,
            .token_stride = HY4_N_PLE_COLS, .layer_stride = 4096u * HY4_N_PLE_COLS,
        };
    }

    ds4_array_ref tokens;
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING)
        ds4_die("HY4-Flash's token table is missing");
    s.n_vocab = (uint32_t)tokens.len;

    family_limit("HY4-Flash", "layer count", s.n_layer, DS4_MAX_LAYER);
    family_limit("HY4-Flash", "head count", HY4_N_HEAD_SWA, DS4_MAX_HEAD);
    family_limit("HY4-Flash", "head width", s.n_head_dim, DS4_MAX_HEAD_DIM);
    family_limit("HY4-Flash", "expert count", s.n_expert, DS4_MAX_EXPERT);
    family_limit("HY4-Flash", "experts a token", s.n_expert_used, DS4_MAX_EXPERT_USED);
    family_limit("HY4-Flash", "expert width", s.n_ff_exp, DS4_MAX_FF_EXP);
    family_limit("HY4-Flash", "window", s.n_swa, DS4_MAX_SWA);
    family_limit("HY4-Flash", "hyper-connection count", s.n_hc, DS4_MAX_HC);
    family_limit("HY4-Flash", "Engram heads", s.n_ple_heads_per_ngram, DS4_MAX_PLE_HEADS);
    family_limit("HY4-Flash", "Engram n-gram", s.n_ple_ngram, DS4_MAX_PLE_NGRAM);

    bool interleaved = true;
    (void)hy4_bool_opt(m, "rope.mrope_interleaved", &interleaved);
    if (!interleaved)
        ds4_die("HY4-Flash's rotary positions are not the interleaved sections this family reads");

    g_ds4_shape = s;
    g_hy4_ready = true;
}

static void hy4_set_prefill_chunk(uint32_t chunk);

static bool hy4_family_check(ds4_engine *e, const ds4_engine_options *opt,
                             const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    (void)opt; (void)gpu_cfg; (void)load;
    hy4_set_prefill_chunk(e->prefill_chunk);
    if (!g_hy4_ready) {
        fprintf(stderr, "ds4: HY4-Flash's shape was not read before its weights\n");
        return false;
    }
    if (DS4_N_HC != HY4_N_HC) {
        fprintf(stderr, "ds4: HY4-Flash's four residual streams need a build whose hyper-connection count is four\n");
        return false;
    }
    const ds4_model *m = &e->model;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        const bool table = ds4_streq(t->name, "per_layer_token_embd.weight");
        if (t->type == DS4_TENSOR_Q4_0 && ds4_streq(t->name, "token_embd.weight")) continue;
        switch (t->type) {
        case DS4_TENSOR_F32:
        case DS4_TENSOR_F16:
        case DS4_TENSOR_BF16:
        case DS4_TENSOR_Q8_0:
        case DS4_TENSOR_Q4_K:
        case DS4_TENSOR_Q5_K:
        case DS4_TENSOR_Q6_K:
            break;
        case DS4_TENSOR_F8_E4M3:
            if (table) break;
            fprintf(stderr, "ds4: HY4-Flash's %.*s is e4m3, a type only its Engram table carries\n",
                    (int)t->name.len, t->name.ptr);
            return false;
        default:
            fprintf(stderr, "ds4: HY4-Flash's %.*s is quantized with a type this family does not decode (%u)\n",
                    (int)t->name.len, t->name.ptr, t->type);
            return false;
        }
    }
    return true;
}

static bool hy4_family_vision_supported(void) {
    return true;
}

static void hy4_family_vision_bind(ds4_engine *e) {
#ifndef DS4_NO_GPU
    const ds4_model *m = &e->vision_model;
    ds4_gpu_core_vit_weights *w = &e->hy4_vision_weights;
    memset(w, 0, sizeof(*w));
    w->map = m->map;
    w->size = m->size;
    w->gelu_tanh = false;
    uint32_t patch = HY4_N_VISION_PATCH, n_out = 0;
    if (!model_get_u32(m, "clip.vision.block_count", &w->n_layer) ||
        !model_get_u32(m, "clip.vision.embedding_length", &w->n_embd) ||
        !model_get_u32(m, "clip.vision.feed_forward_length", &w->n_ff) ||
        !model_get_u32(m, "clip.vision.attention.head_count", &w->n_head) ||
        !model_get_u32(m, "clip.vision.projection_dim", &n_out))
        ds4_die("HY4-Flash's tower has no clip.vision.* shape keys");
    (void)model_get_u32(m, "clip.vision.patch_size", &patch);
    w->merge = HY4_N_VISION_MERGE;
    (void)model_get_u32(m, "clip.vision.spatial_merge_size", &w->merge);
    float eps = 1e-6f;
    (void)model_get_f32_compat(m, "clip.vision.attention.layer_norm_epsilon", &eps);
    w->eps = eps;
    w->rope_theta = 0.0f;
    w->head_dim = w->n_head ? w->n_embd / w->n_head : 0;
    if (w->n_layer == 0 || w->n_layer > DS4_CORE_VIT_MAX_LAYERS || w->head_dim * w->n_head != w->n_embd ||
        !ds4_gpu_vision_attention_head_dim_supported(w->head_dim) ||
        w->n_embd != HY4_N_VISION_EMBD || w->n_ff != HY4_N_VISION_MLP ||
        patch != HY4_N_VISION_PATCH || w->merge != HY4_N_VISION_MERGE || n_out != HY4_N_EMBD) {
        char msg[240];
        snprintf(msg, sizeof(msg),
                 "HY4-Flash's tower is %u layers of %u heads of %u into %u with patches of %u and merge %u, not SigLIP2-So400m",
                 w->n_layer, w->n_head, w->head_dim, n_out, patch, w->merge);
        ds4_die(msg);
    }
    w->in_patch = 3u * patch * patch;
    w->n_out = n_out;
    const uint32_t E = w->n_embd, M = w->merge, ME = E * M * M;
    w->patch_w = ds4_vision_bind_tensor(required_tensor(m, "v.patch_embd.weight"), w->in_patch, E, NULL);
    w->patch_b = ds4_vision_bind_tensor(required_tensor(m, "v.patch_embd.bias"), E, 0, NULL);
    w->pre_norm_w = ds4_vision_bind_tensor(required_tensor(m, "mm.pre_norm.weight"), E, 0, NULL);
    const ds4_tensor *mm0 = required_tensor(m, "mm.0.weight"), *mm2 = required_tensor(m, "mm.2.weight");
    const uint64_t hidden = mm0->dim[3];
    const bool mlp = (mm2->ndim == 4 && mm2->dim[0] == 1 && mm2->dim[1] == 1 && mm2->dim[2] == hidden) ||
                     (mm2->ndim == 2 && mm2->dim[0] == hidden);
    if (mm0->ndim != 4 || mm0->dim[0] != M || mm0->dim[1] != M || mm0->dim[2] != E ||
        hidden == 0 || hidden > UINT32_MAX || !mlp)
        ds4_die("HY4-Flash's tower: the projector is not a 2x2 merge into an MLP");
    w->mm0_out = (uint32_t)hidden;
    w->mm0_w = ds4_vision_bind_tensor(mm0, ME, w->mm0_out, &w->mm0_type);
    w->mm2_w = ds4_vision_bind_tensor(mm2, w->mm0_out, n_out, &w->mm2_type);
    w->mm0_b = ds4_vision_bind_tensor(required_tensor(m, "mm.0.bias"), w->mm0_out, 0, NULL);
    w->mm2_b = ds4_vision_bind_tensor(required_tensor(m, "mm.2.bias"), n_out, 0, NULL);
    w->newline_w = ds4_vision_bind_tensor(required_tensor(m, "v.image_newline"), n_out, 0, NULL);
    const ds4_tensor *pos = required_tensor(m, "v.position_embd.weight");
    const uint32_t positions = HY4_N_VISION_POS * HY4_N_VISION_POS;
    tensor_expect_shape(pos, 2, E, positions, 0);
    w->pos_w = ds4_vision_bind_tensor(pos, E, positions, NULL);
    w->pos_side = HY4_N_VISION_POS;
    for (uint32_t il = 0; il < w->n_layer; il++) {
        ds4_gpu_core_vit_layer *l = &w->layer[il];
        ds4_vision_bind_vit_layer(m, il, l, E, w->n_ff);
        l->global = true;
    }
    e->vision_kind = DS4_VISION_HY4;
#else
    (void)e;
#endif
}

#ifndef DS4_NO_GPU
static void hy4_vision_pos_embed(const float *table, uint32_t side, uint32_t n_embd, uint32_t gh, uint32_t gw,
                                 float *out) {
    const float sx = ((float)gw + 0.1f) / (float)side, sy = ((float)gh + 0.1f) / (float)side;
    const int last = (int)side - 1;
    for (uint32_t y = 0; y < gh; y++) {
        const float fy = ((float)y + 0.5f) / sy - 0.5f;
        int y0 = (int)floorf(fy), y1 = y0 + 1;
        y0 = y0 < 0 ? 0 : y0 > last ? last : y0;
        y1 = y1 < 0 ? 0 : y1 > last ? last : y1;
        const float wy1 = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f), wy0 = 1.0f - wy1;
        for (uint32_t x = 0; x < gw; x++) {
            const float fx = ((float)x + 0.5f) / sx - 0.5f;
            int x0 = (int)floorf(fx), x1 = x0 + 1;
            x0 = x0 < 0 ? 0 : x0 > last ? last : x0;
            x1 = x1 < 0 ? 0 : x1 > last ? last : x1;
            const float wx1 = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f), wx0 = 1.0f - wx1;
            const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            const float *s00 = table + ((size_t)y0 * side + (uint32_t)x0) * n_embd;
            const float *s01 = table + ((size_t)y0 * side + (uint32_t)x1) * n_embd;
            const float *s10 = table + ((size_t)y1 * side + (uint32_t)x0) * n_embd;
            const float *s11 = table + ((size_t)y1 * side + (uint32_t)x1) * n_embd;
            float *d = out + ((size_t)y * gw + x) * n_embd;
            for (uint32_t c = 0; c < n_embd; c++) d[c] = w00 * s00[c] + w01 * s01[c] + w10 * s10[c] + w11 * s11[c];
        }
    }
}
#endif

static int hy4_family_vision_encode_image(ds4_engine *e, const ds4_image *image, float **embedding,
                                          uint32_t *token_count, uint32_t *content_w, uint32_t *content_h,
                                          uint32_t *grid_w, uint32_t *grid_h, char *error, size_t error_cap) {
#ifndef DS4_NO_GPU
    const ds4_gpu_core_vit_weights *w = &e->hy4_vision_weights;
    const uint32_t side = w->pos_side;
    ds4_image_patches patches = {0};
    if (!ds4_image_preprocess_hy4(&patches, image, HY4_N_VISION_PATCH, w->merge, HY4_VISION_MIN_PIXELS,
                                  HY4_VISION_MAX_PIXELS, error, error_cap)) return 0;
    const uint32_t rows = patches.patch_count, gh = patches.grid_height, gw = patches.grid_width;
    int32_t *perm = malloc((size_t)rows * sizeof(int32_t)), *inv = malloc((size_t)rows * sizeof(int32_t));
    int32_t *pos_wh = malloc((size_t)rows * 2u * sizeof(int32_t));
    uint32_t *seg_end = malloc((size_t)rows * sizeof(uint32_t));
    float *pos = malloc((size_t)rows * w->n_embd * sizeof(float));
    float *emb = malloc((size_t)patches.image_token_count * w->n_out * sizeof(float));
    const int alloced = perm && inv && pos_wh && seg_end && pos && emb;
    int ok = alloced;
    if (ok) {
        uint32_t n_seg = 0;
        ds4_gpu_core_vit_window_order(gh, gw, side, perm, inv, pos_wh, seg_end, &n_seg);
        hy4_vision_pos_embed((const float *)((const char *)w->map + w->pos_w), side, w->n_embd, gh, gw, pos);
        ok = ds4_gpu_core_vit_encode(w, patches.patches, rows, gh, gw, pos, perm, inv, pos_wh, seg_end, n_seg, emb);
    }
    free(perm); free(inv); free(pos_wh); free(seg_end); free(pos);
    if (!ok) {
        free(emb);
        ds4_image_patches_free(&patches);
        if (error && error_cap)
            snprintf(error, error_cap,
                     alloced ? "HY4-Flash's tower could not encode the image (%u rows, %ux%u patches)"
                             : "HY4-Flash's tower could not hold its %u rows", rows, gh, gw);
        return 0;
    }
    const uint32_t mw = gw / w->merge, mh = gh / w->merge;
    const float *newline = (const float *)((const char *)e->vision_model.map + w->newline_w);
    float *placed = malloc((size_t)(mw * mh + mh) * w->n_out * sizeof(float));
    if (!placed) {
        free(emb);
        ds4_image_patches_free(&patches);
        if (error && error_cap) snprintf(error, error_cap, "HY4-Flash's tower could not place its rows");
        return 0;
    }
    for (uint32_t r = 0; r < mh; r++) {
        memcpy(placed + (size_t)r * (mw + 1u) * w->n_out, emb + (size_t)r * mw * w->n_out,
               (size_t)mw * w->n_out * sizeof(float));
        memcpy(placed + ((size_t)r * (mw + 1u) + mw) * w->n_out, newline,
               (size_t)w->n_out * sizeof(float));
    }
    free(emb);
    *embedding = placed;
    *token_count = mw * mh + mh;
    if (content_w) *content_w = patches.content_width;
    if (content_h) *content_h = patches.content_height;
    if (grid_w) *grid_w = mw + 1u;
    if (grid_h) *grid_h = mh;
    ds4_image_patches_free(&patches);
    return 1;
#else
    (void)e; (void)image; (void)embedding; (void)token_count; (void)content_w; (void)content_h;
    (void)grid_w; (void)grid_h;
    if (error && error_cap) snprintf(error, error_cap, "this build has no GPU vision backend");
    return 0;
#endif
}

static const uint32_t hy4_dense_types[] = {
    DS4_TENSOR_Q8_0, DS4_TENSOR_Q4_K, DS4_TENSOR_Q5_K, DS4_TENSOR_Q6_K,
    DS4_TENSOR_F16, DS4_TENSOR_BF16, DS4_TENSOR_F32,
};

#define HY4_EXPECT(t, ndim, d0, d1, d2, types, role) \
    tensor_expect_types(t, ndim, d0, d1, d2, types, sizeof(types) / sizeof(types[0]), \
                        "HY4-Flash decodes Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 and F32", role)
#define HY4_DENSE(t, d0, d1) HY4_EXPECT(t, 2, d0, d1, 0, hy4_dense_types, "a dense projection")
#define HY4_EXPERT(t, d0, d1, d2) tensor_expect_shape(t, 3, d0, d1, d2)

static void hy4_expect_matrix_rows(const ds4_tensor *t, uint64_t in) {
    const gguf_type_info *info = tensor_type(t->type);
    if (in % info->block_elems == 0) return;
    fprintf(stderr, "ds4: tensor %.*s has row width %" PRIu64 ", not divisible by its %s block size %u\n",
            (int)t->name.len, t->name.ptr, in, info->name, info->block_elems);
    exit(1);
}

static void hy4_expect_embedding(const ds4_tensor *t, uint64_t width, uint64_t vocab) {
    static const uint32_t types[] = { DS4_TENSOR_Q8_0, DS4_TENSOR_Q4_0, DS4_TENSOR_Q4_K };
    tensor_expect_types(t, 2, width, vocab, 0, types, sizeof(types) / sizeof(types[0]),
                        "HY4-Flash gathers Q8_0, Q4_0 and Q4_K", "a token embedding");
    hy4_expect_matrix_rows(t, width);
}

static bool weights_hy4_output_head(const ds4_weights *w) {
    return w && w->output_norm && w->output && w->output_hc_fn && w->output_hc_base && w->output_hc_scale;
}

static bool weights_hy4_partial_output_head(const ds4_weights *w) {
    return w && (w->output_norm || w->output || w->output_hc_fn || w->output_hc_base || w->output_hc_scale);
}

static void hy4_expect_output_head(const ds4_weights *w) {
    const uint64_t E = DS4_N_EMBD;
    if (!weights_hy4_output_head(w)) ds4_die("HY4-Flash's output head is missing");
    tensor_expect_layout(w->output_norm, DS4_TENSOR_F32, 1, E, 0, 0);
    HY4_DENSE(w->output, E, DS4_N_VOCAB);
    HY4_DENSE(w->output_hc_fn, E * HY4_N_HC, HY4_N_HC);
    tensor_expect_layout(w->output_hc_base, DS4_TENSOR_F32, 1, HY4_N_HC, 0, 0);
    tensor_expect_layout(w->output_hc_scale, DS4_TENSOR_F32, 1, 1, 0, 0);
}

static void hy4_expect_expert_types(const ds4_tensor *gate, const ds4_tensor *up, const ds4_tensor *down) {
    const bool q4_k_m = gate->type == DS4_TENSOR_Q4_K && up->type == DS4_TENSOR_Q4_K &&
                        (down->type == DS4_TENSOR_Q4_K || down->type == DS4_TENSOR_Q6_K);
    const bool q8_0 = gate->type == DS4_TENSOR_Q8_0 && up->type == DS4_TENSOR_Q8_0 &&
                      down->type == DS4_TENSOR_Q8_0;
    bool runs = q4_k_m || q8_0;
#ifndef DS4_NO_GPU
    runs = runs && ds4_gpu_core_moe_pair_runs_types(gate->type, up->type, down->type);
#endif
    if (runs) return;
    fprintf(stderr, "ds4: %.*s, %.*s and %.*s are tensor types %u, %u and %u: HY4-Flash runs routed experts as "
                    "Q4_K gate and up with a Q4_K or Q6_K down, or Q8_0 for all three\n",
            (int)gate->name.len, gate->name.ptr, (int)up->name.len, up->name.ptr,
            (int)down->name.len, down->name.ptr, gate->type, up->type, down->type);
    exit(1);
}

static void weights_bind_hy4_output(ds4_weights *w, const ds4_model *m, bool required, bool optional) {
    w->output_norm = model_find_tensor(m, "output_norm.weight");
    w->output = model_find_tensor(m, "output.weight");
    w->output_hc_base = model_find_tensor(m, "output_hc_base.weight");
    w->output_hc_fn = model_find_tensor(m, "output_hc_fn.weight");
    w->output_hc_scale = model_find_tensor(m, "output_hc_scale.weight");
    w->ple_embd = model_find_tensor(m, "per_layer_token_embd.weight");
    if (required && !weights_hy4_output_head(w)) ds4_die("HY4-Flash's output head is missing");
    if (!required && optional && weights_hy4_output_head(w)) hy4_expect_output_head(w);
}

static void weights_bind_hy4_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", il);
    l->attn_q_a = required_tensorf(m, "blk.%u.attn_q_a.weight", il);
    l->attn_q_a_norm = required_tensorf(m, "blk.%u.attn_q_a_norm.weight", il);
    l->attn_q_b = required_tensorf(m, "blk.%u.attn_q_b.weight", il);
    l->attn_kv_a_mqa = required_tensorf(m, "blk.%u.attn_kv_a_mqa.weight", il);
    l->attn_kv_a_norm = required_tensorf(m, "blk.%u.attn_kv_a_norm.weight", il);
    l->attn_k_b = required_tensorf(m, "blk.%u.attn_k_b.weight", il);
    l->attn_v_b = required_tensorf(m, "blk.%u.attn_v_b.weight", il);
    l->attn_sinks = required_tensorf(m, "blk.%u.attn_sinks.weight", il);
    l->attn_gate = required_tensorf(m, "blk.%u.attn_gate.weight", il);
    l->attn_output_a = required_tensorf(m, "blk.%u.attn_output.weight", il);
    l->post_attention_norm = required_tensorf(m, "blk.%u.post_attention_norm.weight", il);
    const bool draft = il >= DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    l->hc_attn_fn = draft ? tensor_by_namef(m, "blk.%u.hc_attn_fn.weight", il)
                          : required_tensorf(m, "blk.%u.hc_attn_fn.weight", il);
    l->hc_attn_scale = draft ? tensor_by_namef(m, "blk.%u.hc_attn_scale.weight", il)
                             : required_tensorf(m, "blk.%u.hc_attn_scale.weight", il);
    l->hc_attn_base = draft ? tensor_by_namef(m, "blk.%u.hc_attn_base.weight", il)
                            : required_tensorf(m, "blk.%u.hc_attn_base.weight", il);
    l->ffn_norm = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
    l->hc_ffn_fn = draft ? tensor_by_namef(m, "blk.%u.hc_ffn_fn.weight", il)
                         : required_tensorf(m, "blk.%u.hc_ffn_fn.weight", il);
    l->hc_ffn_scale = draft ? tensor_by_namef(m, "blk.%u.hc_ffn_scale.weight", il)
                            : required_tensorf(m, "blk.%u.hc_ffn_scale.weight", il);
    l->hc_ffn_base = draft ? tensor_by_namef(m, "blk.%u.hc_ffn_base.weight", il)
                           : required_tensorf(m, "blk.%u.hc_ffn_base.weight", il);
    if (draft) {
        l->nextn_enorm = required_tensorf(m, "blk.%u.nextn.enorm.weight", il);
        l->nextn_hnorm = required_tensorf(m, "blk.%u.nextn.hnorm.weight", il);
        l->nextn_eh_proj = required_tensorf(m, "blk.%u.nextn.eh_proj.weight", il);
        l->nextn_shared_head_norm = required_tensorf(m, "blk.%u.nextn.shared_head_norm.weight", il);
    }
    l->post_ffw_norm = required_tensorf(m, "blk.%u.post_ffw_norm.weight", il);
    if (ds4_hy4_layer_has_engram(il)) {
        l->engram_pre_gamma = required_tensorf(m, "blk.%u.engram_pre_gamma.weight", il);
        l->engram_lookup_norm = required_tensorf(m, "blk.%u.engram_lookup_norm.weight", il);
        l->engram_kv = required_tensorf(m, "blk.%u.engram_kv.weight", il);
        l->engram_kv_b = required_tensorf(m, "blk.%u.engram_kv_b.weight", il);
        l->engram_gate = required_tensorf(m, "blk.%u.engram_gate.weight", il);
        l->engram_hc_scale = required_tensorf(m, "blk.%u.engram_hc_scale.weight", il);
    }
    if (il < HY4_N_LEADING_DENSE) {
        l->ffn_gate = required_tensorf(m, "blk.%u.ffn_gate.weight", il);
        l->ffn_up = required_tensorf(m, "blk.%u.ffn_up.weight", il);
        l->ffn_down = required_tensorf(m, "blk.%u.ffn_down.weight", il);
    } else {
        l->ffn_gate_inp = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
        l->ffn_exp_probs_b = required_tensorf(m, "blk.%u.exp_probs_b.bias", il);
        l->ffn_gate_shexp = required_tensorf(m, "blk.%u.ffn_gate_shexp.weight", il);
        l->ffn_up_shexp = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
        l->ffn_down_shexp = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
        l->ffn_latent_down = required_tensorf(m, "blk.%u.ffn_routed_down.weight", il);
        l->ffn_latent_up = required_tensorf(m, "blk.%u.ffn_routed_up.weight", il);
        l->ffn_gate_exps = required_tensorf(m, "blk.%u.ffn_gate_exps.weight", il);
        l->ffn_up_exps = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
        l->ffn_down_exps = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
    }
    if (ds4_hy4_layer_is_sparse(il)) {
        l->indexer_attn_k = required_tensorf(m, "blk.%u.indexer.attn_k.weight", il);
        l->indexer_k_norm = required_tensorf(m, "blk.%u.indexer.k_norm.weight", il);
        l->indexer_attn_q_b = required_tensorf(m, "blk.%u.indexer.attn_q_b.weight", il);
        l->indexer_proj = required_tensorf(m, "blk.%u.indexer.proj.weight", il);
        l->attn_compressor_kv = required_tensorf(m, "blk.%u.indexer_compressor_value.weight", il);
        l->attn_compressor_gate = required_tensorf(m, "blk.%u.indexer_compressor_gate.weight", il);
        l->attn_compressor_ape = required_tensorf(m, "blk.%u.indexer_compressor_ape.weight", il);
        l->attn_compressor_norm = required_tensorf(m, "blk.%u.indexer_compressor_norm.weight", il);
    }
}

static bool weights_hy4_layer_has_required(const ds4_layer_weights *l, uint32_t il) {
    if (!l->attn_norm || !l->attn_q_a || !l->attn_q_a_norm || !l->attn_q_b ||
        !l->attn_kv_a_mqa || !l->attn_kv_a_norm || !l->attn_k_b || !l->attn_v_b ||
        !l->attn_sinks || !l->attn_gate || !l->attn_output_a ||
        !l->post_attention_norm || !l->post_ffw_norm)
        return false;
    if (il < DS4_N_LAYER - DS4_N_NEXTN_PREDICT)
        return l->hc_attn_fn && l->hc_attn_scale && l->hc_attn_base &&
               l->hc_ffn_fn && l->hc_ffn_scale && l->hc_ffn_base;
    if (il < HY4_N_LEADING_DENSE)
        return l->ffn_gate && l->ffn_up && l->ffn_down;
    if (!l->ffn_gate_inp || !l->ffn_exp_probs_b ||
        !l->ffn_gate_shexp || !l->ffn_up_shexp || !l->ffn_down_shexp)
        return false;
    if (!l->ffn_latent_down || !l->ffn_latent_up ||
        !l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps)
        return false;
    if (ds4_hy4_layer_is_sparse(il))
        return l->attn_compressor_kv && l->attn_compressor_gate &&
               l->attn_compressor_ape && l->attn_compressor_norm &&
               l->indexer_attn_k && l->indexer_k_norm && l->indexer_attn_q_b && l->indexer_proj;
    return true;
}

static void hy4_expect_head_projection(const ds4_tensor *t, uint64_t in, uint64_t out, uint64_t heads) {
    HY4_EXPECT(t, 3, in, out, heads, hy4_dense_types, "a dense projection");
    hy4_expect_matrix_rows(t, in);
}

static void hy4_expect_head(const ds4_layer_weights *l, uint32_t il) {
    const uint64_t E = DS4_N_EMBD, D = HY4_N_HEAD_DIM;
    const uint64_t LQ = HY4_N_LORA_Q, KV = HY4_N_KV_LORA;
    const uint64_t QD = (uint64_t)ds4_hy4_layer_n_head(il) * D;
    const uint64_t OL = (uint64_t)HY4_N_OUT_GROUP * (HY4_N_VALUE_MLA / HY4_N_OUT_GROUP);
    tensor_expect_layout(l->attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
    HY4_DENSE(l->attn_q_a, E, LQ);
    tensor_expect_layout(l->attn_q_a_norm, DS4_TENSOR_F32, 1, LQ, 0, 0);
    HY4_DENSE(l->attn_q_b, LQ, QD);
    HY4_DENSE(l->attn_kv_a_mqa, E, KV + HY4_N_ROT);
    tensor_expect_layout(l->attn_kv_a_norm, DS4_TENSOR_F32, 1, KV, 0, 0);
    hy4_expect_head_projection(l->attn_k_b, HY4_N_KEY_MLA, KV, ds4_hy4_layer_n_head(il));
    hy4_expect_head_projection(l->attn_v_b, KV, HY4_N_VALUE_MLA, ds4_hy4_layer_n_head(il));
    tensor_expect_layout(l->attn_sinks, DS4_TENSOR_F32, 1, ds4_hy4_layer_n_head(il), 0, 0);
    HY4_DENSE(l->attn_gate, E, QD);
    HY4_DENSE(l->attn_output_a, QD, E);
    tensor_expect_layout(l->post_attention_norm, DS4_TENSOR_F32, 1, E, 0, 0);
    HY4_EXPECT(l->hc_attn_fn, 2, (uint64_t)HY4_N_HC * E, 2u * HY4_N_HC, 0, hy4_dense_types, "a dense projection");
    tensor_expect_layout(l->hc_attn_scale, DS4_TENSOR_F32, 1, 2, 0, 0);
    tensor_expect_layout(l->hc_attn_base, DS4_TENSOR_F32, 1, 2u * HY4_N_HC, 0, 0);
    tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
    HY4_EXPECT(l->hc_ffn_fn, 2, (uint64_t)HY4_N_HC * E, 2u * HY4_N_HC, 0, hy4_dense_types, "a dense projection");
    tensor_expect_layout(l->hc_ffn_scale, DS4_TENSOR_F32, 1, 2, 0, 0);
    tensor_expect_layout(l->hc_ffn_base, DS4_TENSOR_F32, 1, 2u * HY4_N_HC, 0, 0);
    tensor_expect_layout(l->post_ffw_norm, DS4_TENSOR_F32, 1, E, 0, 0);
    if (ds4_hy4_layer_has_engram(il)) {
        tensor_expect_layout(l->engram_pre_gamma, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->engram_lookup_norm, DS4_TENSOR_F32, 2, HY4_N_PLE_HEAD_DIM,
                             HY4_N_PLE_HEADS * 2u, 0);
        tensor_expect_layout(l->engram_kv, DS4_TENSOR_Q8_0, 2, HY4_N_FF_EXP,
                             (uint64_t)HY4_N_PLE_HEADS * HY4_N_PLE_HEAD_DIM * 20u, 0);
        tensor_expect_layout(l->engram_kv_b, DS4_TENSOR_F32, 2, E, 5, 0);
        tensor_expect_layout(l->engram_gate, DS4_TENSOR_F32, 2, E, HY4_N_HC, 0);
        tensor_expect_layout(l->engram_hc_scale, DS4_TENSOR_F32, 2, E, HY4_N_HC, 0);
    }
    if (il < HY4_N_LEADING_DENSE) {
        HY4_DENSE(l->ffn_gate, E, (uint64_t)HY4_N_FF_DENSE);
        HY4_DENSE(l->ffn_up, E, (uint64_t)HY4_N_FF_DENSE);
        HY4_DENSE(l->ffn_down, (uint64_t)HY4_N_FF_DENSE, E);
    } else {
        tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_F32, 2, E, HY4_N_EXPERT, 0);
        tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, HY4_N_EXPERT, 0, 0);
        HY4_DENSE(l->ffn_gate_shexp, E, (uint64_t)HY4_N_FF_EXP);
        HY4_DENSE(l->ffn_up_shexp, E, (uint64_t)HY4_N_FF_EXP);
        HY4_DENSE(l->ffn_down_shexp, (uint64_t)HY4_N_FF_EXP, E);
        HY4_DENSE(l->ffn_latent_down, E, (uint64_t)HY4_N_FF_EXP);
        HY4_DENSE(l->ffn_latent_up, (uint64_t)HY4_N_FF_EXP, E);
        HY4_EXPERT(l->ffn_gate_exps, (uint64_t)HY4_N_FF_EXP, (uint64_t)HY4_N_FF_EXP, HY4_N_EXPERT);
        HY4_EXPERT(l->ffn_up_exps, (uint64_t)HY4_N_FF_EXP, (uint64_t)HY4_N_FF_EXP, HY4_N_EXPERT);
        HY4_EXPERT(l->ffn_down_exps, (uint64_t)HY4_N_FF_EXP, (uint64_t)HY4_N_FF_EXP, HY4_N_EXPERT);
        hy4_expect_expert_types(l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps);
    }
    if (ds4_hy4_layer_is_sparse(il)) {
        HY4_DENSE(l->indexer_attn_k, E, (uint64_t)HY4_N_INDEXER_HEAD_DIM);
        tensor_expect_layout(l->indexer_k_norm, DS4_TENSOR_F32, 1, HY4_N_INDEXER_HEAD_DIM, 0, 0);
        HY4_DENSE(l->indexer_attn_q_b, LQ, (uint64_t)HY4_N_INDEXER_HEAD * HY4_N_INDEXER_HEAD_DIM);
        HY4_DENSE(l->indexer_proj, E, HY4_N_INDEXER_HEAD);
        HY4_DENSE(l->attn_compressor_kv, (uint64_t)HY4_N_INDEXER_HEAD_DIM, (uint64_t)HY4_N_INDEXER_HEAD_DIM);
        HY4_DENSE(l->attn_compressor_gate, (uint64_t)HY4_N_INDEXER_HEAD_DIM, (uint64_t)HY4_N_INDEXER_HEAD_DIM);
        hy4_expect_matrix_rows(l->attn_compressor_kv, HY4_N_INDEXER_HEAD_DIM);
        hy4_expect_matrix_rows(l->attn_compressor_gate, HY4_N_INDEXER_HEAD_DIM);
        tensor_expect_layout(l->attn_compressor_ape, DS4_TENSOR_F32, 2, HY4_N_INDEXER_HEAD_DIM,
                             HY4_POOL_RATIO, 0);
        tensor_expect_layout(l->attn_compressor_norm, DS4_TENSOR_F32, 1, HY4_N_INDEXER_HEAD_DIM, 0, 0);
    }
    (void)OL;
}

static void weights_validate_hy4_layout(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end,
                                        bool require_token_embd, bool require_output) {
    const uint64_t E = DS4_N_EMBD;
    if (require_token_embd && !w->token_embd) ds4_die("HY4-Flash's token embedding is missing");
    if (w->token_embd) hy4_expect_embedding(w->token_embd, E, DS4_N_VOCAB);
    if (require_output) hy4_expect_output_head(w);
    if (layer_end == UINT32_MAX) layer_end = HY4_N_TRUNK - 1u;
    if (layer_start >= HY4_N_TRUNK || layer_end >= HY4_N_TRUNK || layer_end < layer_start)
        ds4_die("invalid layer range in HY4-Flash weight layout validation");
    for (uint32_t il = layer_start; il <= layer_end; il++) hy4_expect_head(&w->layer[il], il);
}

enum { HY4_DFLY_LAYERS = 5, HY4_DFLY_CHUNK = DS4_SPEC_WINDOW_CHUNK };
_Static_assert(HY4_DFLY_CHUNK <= DS4_HY4_ATTN_NAX_FEW_ROWS,
               "a verify block's attention is a decode row's bits only within the few-row attention");

typedef struct {
    const ds4_tensor *attn_norm, *q_a, *q_a_norm, *q_b, *kv_a, *kv_a_norm, *k_b, *v_b, *sinks, *gate, *out;
    const ds4_tensor *post_norm, *ffn_norm, *ffn_gate, *ffn_up, *ffn_down;
} hy4_dfly_layer;

typedef struct {
    bool ready;
    uint32_t block, mask, n_ff;
    uint32_t index_layer[HY4_DFLY_LAYERS], kv_layer[HY4_DFLY_LAYERS];
    hy4_dfly_layer layer[HY4_DFLY_LAYERS];
    const ds4_tensor *output_norm, *fuse_enorm, *fuse_hnorm, *fuse_proj;
    const ds4_tensor *fix_hnorm, *fix_enorm, *fix_gate, *fix_up, *fix_down;
} hy4_dfly_weights;

static hy4_dfly_weights g_hy4_dfly;

static bool hy4_dfly_layers(const ds4_engine *e, const char *key, uint32_t vocab, uint32_t layers, uint32_t *out,
                            char *what, size_t whatlen) {
    uint32_t n = 0;
    const char *const keys[] = { key };
    if (!model_get_u32_array_any(&e->mtp_model, keys, 1, out, HY4_DFLY_LAYERS, &n) || n != HY4_DFLY_LAYERS) {
        snprintf(what, whatlen, "the DFly2 drafter's %s does not name one target layer per draft layer", key);
        return false;
    }
    if (!dflash_target_matches(e, HY4_N_TRUNK, HY4_N_EMBD, vocab, layers, out, n, what, whatlen)) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (!ds4_hy4_layer_is_sparse(out[i])) {
            snprintf(what, whatlen, "the DFly2 drafter reads target layer %u, which is not a sparse layer of HY4-Flash",
                     out[i]);
            return false;
        }
    }
    return true;
}

static bool hy4_drafter_bind(ds4_engine *e, char *what, size_t whatlen) {
    hy4_dfly_weights *w = &g_hy4_dfly;
    memset(w, 0, sizeof(*w));
    const ds4_model *m = &e->mtp_model;
    ds4_str arch = {0}, fusion = {0};
    if (!model_get_string(m, "general.architecture", &arch) || !ds4_streq(arch, "dfly2")) {
        snprintf(what, whatlen, "HY4-Flash drafts with DFly2, and the support file is not a DFly2 drafter");
        return false;
    }
    if (e->distributed.role != DS4_DISTRIBUTED_NONE && !e->distributed.layers.set) {
        snprintf(what, whatlen, "DFly2 drafts on one machine, tensor ranks in step or pipeline stages "
                                "with their layer ranges");
        return false;
    }
    static const struct { const char *key; uint32_t want; } fixed[] = {
        { "dfly2.block_count", HY4_DFLY_LAYERS },
        { "dfly2.embedding_length", HY4_N_EMBD },
        { "dfly2.attention.head_count", HY4_N_HEAD },
        { "dfly2.attention.q_lora_rank", HY4_N_LORA_Q },
        { "dfly2.attention.kv_lora_rank", HY4_N_KV_LORA },
        { "dfly2.attention.key_length", HY4_N_HEAD_DIM },
        { "dfly2.attention.key_length_mla", HY4_N_KEY_MLA },
        { "dfly2.attention.value_length", HY4_N_VALUE_MLA },
        { "dfly2.rope.dimension_count", HY4_N_ROT },
        { "dfly2.target_index_topk", HY4_N_INDEXER_TOP_K },
    };
    for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++) {
        uint32_t v = 0;
        if (!model_get_u32(m, fixed[i].key, &v) || v != fixed[i].want) {
            snprintf(what, whatlen, "the DFly2 drafter's %s is not HY4-Flash's %u", fixed[i].key, fixed[i].want);
            return false;
        }
    }
    uint32_t vocab = 0, layers = 0;
    float eps = 0.0f;
    bool causal = false, correction = false;
    if (!model_get_u32(m, "dfly2.vocab_size", &vocab) ||
        !model_get_u32(m, "dfly2.target_layer_count", &layers) ||
        !model_get_u32(m, "dfly2.block_size", &w->block) || w->block < 2u || w->block > HY4_DFLY_CHUNK ||
        !model_get_u32(m, "dfly2.mask_token_id", &w->mask) || w->mask >= vocab ||
        !model_get_u32(m, "dfly2.feed_forward_length", &w->n_ff) || w->n_ff == 0u || w->n_ff % 32u ||
        w->n_ff > HY4_N_FF_DENSE ||
        !model_get_f32_compat(m, "dfly2.attention.layer_norm_rms_epsilon", &eps) || eps != g_ds4_shape.rms_eps ||
        !model_get_bool(m, "dfly2.attention.causal", &causal) || !causal ||
        !model_get_bool(m, "dfly2.hidden_correction", &correction) || !correction ||
        !model_get_string(m, "dfly2.mtp_fusion", &fusion) || !ds4_streq(fusion, "slot0")) {
        snprintf(what, whatlen, "the DFly2 drafter is not one HY4-Flash runs: its vocabulary, target, block, "
                                "feed-forward, norm, causal block, hidden correction or slot-0 fusion differ");
        return false;
    }
    if (!hy4_dfly_layers(e, "dfly2.target_index_layers", vocab, layers, w->index_layer, what, whatlen) ||
        !hy4_dfly_layers(e, "dfly2.target_kv_layers", vocab, layers, w->kv_layer, what, whatlen))
        return false;
    const uint64_t E = HY4_N_EMBD, LQ = HY4_N_LORA_Q, KV = HY4_N_KV_LORA, R = HY4_N_ROT;
    const uint64_t QD = (uint64_t)HY4_N_HEAD * HY4_N_HEAD_DIM, VD = (uint64_t)HY4_N_HEAD * HY4_N_VALUE_MLA;
    const uint32_t MAT = DS4_TENSOR_BF16, Q8 = DS4_TENSOR_Q8_0, F32 = DS4_TENSOR_F32;
    char name[96];
#define HY4_DFLY_BIND(dst, nm, ta, tb, a, b, c) do { \
        if (!((dst) = dflash_bind(m, (nm), (ta), (tb), (a), (b), (c), what, whatlen))) return false; \
    } while (0)
#define HY4_DFLY_LAYER(dst, suffix, ta, tb, a, b, c) do { \
        snprintf(name, sizeof(name), "blk.%u.%s", il, (suffix)); \
        HY4_DFLY_BIND(dst, name, ta, tb, a, b, c); \
    } while (0)
    for (uint32_t il = 0; il < HY4_DFLY_LAYERS; il++) {
        hy4_dfly_layer *l = &w->layer[il];
        HY4_DFLY_LAYER(l->attn_norm, "attn_norm.weight", F32, F32, E, 0, 0);
        HY4_DFLY_LAYER(l->q_a, "attn_q_a.weight", MAT, Q8, E, LQ, 0);
        HY4_DFLY_LAYER(l->q_a_norm, "attn_q_a_norm.weight", F32, F32, LQ, 0, 0);
        HY4_DFLY_LAYER(l->q_b, "attn_q_b.weight", MAT, Q8, LQ, QD, 0);
        HY4_DFLY_LAYER(l->kv_a, "attn_kv_a_mqa.weight", MAT, Q8, E, KV + R, 0);
        HY4_DFLY_LAYER(l->kv_a_norm, "attn_kv_a_norm.weight", F32, F32, KV, 0, 0);
        HY4_DFLY_LAYER(l->k_b, "attn_k_b.weight", Q8, Q8, HY4_N_KEY_MLA, KV, HY4_N_HEAD);
        HY4_DFLY_LAYER(l->v_b, "attn_v_b.weight", Q8, Q8, KV, HY4_N_VALUE_MLA, HY4_N_HEAD);
        HY4_DFLY_LAYER(l->sinks, "attn_sinks.weight", F32, F32, HY4_N_HEAD, 0, 0);
        HY4_DFLY_LAYER(l->gate, "attn_gate.weight", MAT, Q8, E, VD, 0);
        HY4_DFLY_LAYER(l->out, "attn_output.weight", MAT, Q8, VD, E, 0);
        HY4_DFLY_LAYER(l->post_norm, "post_attention_norm.weight", F32, F32, E, 0, 0);
        HY4_DFLY_LAYER(l->ffn_norm, "ffn_norm.weight", F32, F32, E, 0, 0);
        HY4_DFLY_LAYER(l->ffn_gate, "ffn_gate.weight", MAT, Q8, E, w->n_ff, 0);
        HY4_DFLY_LAYER(l->ffn_up, "ffn_up.weight", MAT, Q8, E, w->n_ff, 0);
        HY4_DFLY_LAYER(l->ffn_down, "ffn_down.weight", MAT, Q8, w->n_ff, E, 0);
    }
    HY4_DFLY_BIND(w->output_norm, "output_norm.weight", F32, F32, E, 0, 0);
    HY4_DFLY_BIND(w->fuse_enorm, "mtp_fusion.enorm.weight", F32, F32, E, 0, 0);
    HY4_DFLY_BIND(w->fuse_hnorm, "mtp_fusion.hnorm.weight", F32, F32, E, 0, 0);
    HY4_DFLY_BIND(w->fuse_proj, "mtp_fusion.eh_proj.weight", MAT, Q8, 2u * E, E, 0);
    HY4_DFLY_BIND(w->fix_hnorm, "hidden_correction.hidden_norm.weight", F32, F32, E, 0, 0);
    HY4_DFLY_BIND(w->fix_enorm, "hidden_correction.embed_norm.weight", F32, F32, E, 0, 0);
    HY4_DFLY_BIND(w->fix_gate, "hidden_correction.gate.weight", MAT, Q8, 2u * E, E, 0);
    HY4_DFLY_BIND(w->fix_up, "hidden_correction.up.weight", MAT, Q8, 2u * E, E, 0);
    HY4_DFLY_BIND(w->fix_down, "hidden_correction.down.weight", MAT, Q8, E, E, 0);
#undef HY4_DFLY_LAYER
#undef HY4_DFLY_BIND
    w->ready = true;
    snprintf(what, whatlen, "DFly2 drafter (layers=%u block=%u target layers=%u,%u,%u,%u,%u weights=%s)",
             (unsigned)HY4_DFLY_LAYERS, w->block, w->index_layer[0], w->index_layer[1], w->index_layer[2],
             w->index_layer[3], w->index_layer[4], tensor_type_name(w->layer[0].q_b->type));
    return true;
}

static const ds4_hy4_tags g_hy4_tags_internal = DS4_HY4_TAGS_INIT(DS4_HY4_TK);
static const ds4_hy4_tags g_hy4_tags_opensource = DS4_HY4_TAGS_INIT(DS4_HY4_TK_OPENSOURCE);
static const ds4_hy4_tags *g_hy4_tags_active = &g_hy4_tags_internal;

const ds4_hy4_tags *ds4_hy4_active_tags(void) {
    return g_hy4_tags_active;
}

void ds4_hy4_set_opensource_tags(bool opensource) {
    g_hy4_tags_active = opensource ? &g_hy4_tags_opensource : &g_hy4_tags_internal;
}

static int hy4_reasoning_mode_id = -1;

static void hy4_markers(ds4_vocab *vocab, const ds4_model *model) {
    if (vocab_pre_tokenizer(vocab, model)) return;
    ds4_hy4_set_opensource_tags(vocab_lookup_optional(vocab, g_hy4_tags_opensource.start) >= 0);
    const ds4_hy4_tags *tk = ds4_hy4_active_tags();
    if (!model_get_token_id(model, "tokenizer.ggml.bos_token_id", &vocab->bos_id))
        vocab->bos_id = vocab_lookup(vocab, tk->start);
    if (!model_get_token_id(model, "tokenizer.ggml.eos_token_id", &vocab->eos_id))
        vocab->eos_id = vocab_lookup(vocab, tk->end);
    vocab->start_id = vocab_lookup(vocab, tk->start);
    vocab->message_id = vocab_lookup(vocab, tk->middle);
    vocab->eot_id = vocab_lookup(vocab, tk->end);
    vocab->sop_id = vocab->start_id;
    vocab->system_id = -1;
    vocab->user_id = -1;
    vocab->assistant_id = -1;
    vocab->observation_id = -1;
    vocab->im_start_id = -1;
    vocab->im_end_id = -1;
    vocab->endoftext_id = vocab->eot_id;
    vocab->think_start_id = vocab_lookup(vocab, tk->think_start);
    vocab->think_end_id = vocab_lookup(vocab, tk->think_end);
    vocab->tool_call_start_id = vocab_lookup(vocab, tk->tool_call_start);
    vocab->tool_call_end_id = vocab_lookup(vocab, tk->tool_call_end);
    vocab->tool_response_start_id = vocab_lookup(vocab, tk->tool_response_start);
    vocab->tool_response_end_id = vocab_lookup(vocab, tk->tool_response_end);
    vocab->arg_key_start_id = vocab_lookup(vocab, tk->arg_key_start);
    vocab->arg_key_end_id = vocab_lookup(vocab, tk->arg_key_end);
    vocab->arg_value_start_id = vocab_lookup(vocab, tk->arg_value_start);
    vocab->arg_value_end_id = vocab_lookup(vocab, tk->arg_value_end);
    vocab->dsml_id = -1;
    hy4_reasoning_mode_id = vocab_lookup(vocab, tk->reasoning_mode);
    ds4_array_ref types;
    if (!model_get_array(model, "tokenizer.ggml.token_type", &types) ||
        types.type != GGUF_VALUE_INT32 || types.len != (uint64_t)vocab->n_vocab) {
        ds4_die("HY4 GGUF tokenizer.ggml.token_type is missing or does not cover the vocabulary");
    }
    int n = 0;
    ds4_cursor c = cursor_at(model, types.data_pos);
    for (int i = 0; i < vocab->n_vocab; i++) {
        uint32_t type;
        if (!cursor_u32(&c, &type)) ds4_die(c.error);
        n += type == 3 || type == 4;
    }
    vocab->extra_special_id = xmalloc((size_t)n * sizeof(vocab->extra_special_id[0]));
    vocab->n_extra_special = 0;
    c = cursor_at(model, types.data_pos);
    for (int i = 0; i < vocab->n_vocab; i++) {
        uint32_t type;
        cursor_u32(&c, &type);
        if (type == 3 || type == 4) vocab->extra_special_id[vocab->n_extra_special++] = i;
    }
    vocab_index_extra_specials(vocab);
    vocab_build_marker_list(vocab);
}

const char *ds4_hy4_reasoning_effort_text(ds4_think_mode mode) {
    switch (mode) {
    case DS4_THINK_NONE: return "no_think";
    case DS4_THINK_LOW:  return "low";
    case DS4_THINK_MAX:  return "max";
    default:             return "high";
    }
}

static void hy4_open(const ds4_vocab *vocab, const char *role, token_vec *out) {
    token_vec_push(out, vocab->start_id);
    bpe_tokenize_text(vocab, role, out);
    token_vec_push(out, vocab->message_id);
}

static void hy4_close(const ds4_vocab *vocab, token_vec *out) {
    token_vec_push(out, vocab->eot_id);
}

static void hy4_reasoning_mode(const ds4_vocab *vocab, ds4_think_mode mode, token_vec *out) {
    if (hy4_reasoning_mode_id < 0) return;
    token_vec_push(out, hy4_reasoning_mode_id);
    char text[64];
    snprintf(text, sizeof(text), "reasoning_effort:%s", ds4_hy4_reasoning_effort_text(mode));
    bpe_tokenize_text(vocab, text, out);
}

static void hy4_think_prefix(const ds4_vocab *vocab, ds4_think_mode mode, token_vec *out) {
    if (vocab->think_start_id < 0) return;
    token_vec_push(out, vocab->think_start_id);
    if (mode == DS4_THINK_NONE && vocab->think_end_id >= 0)
        token_vec_push(out, vocab->think_end_id);
}

static void hy4_tokenize_escaped(const ds4_vocab *vocab, const char *text, bool tool, token_vec *out) {
    bpe_tokenize_marker_escaped(vocab, text, vocab_marker_list(vocab),
                                tool ? ds4_hy4_active_tags()->tool_response_end : NULL, out);
}

static void hy4_encode_prompt(const ds4_vocab *vocab, const char *system, const char *prompt,
                              ds4_think_mode mode, token_vec *out) {
    if (vocab->start_id < 0 || vocab->message_id < 0 || vocab->eot_id < 0)
        ds4_die("this tokenizer does not provide the HY4-Flash chat markers; use raw prompt tokenization");
    hy4_open(vocab, "system", out);
    if (system && system[0]) hy4_tokenize_escaped(vocab, system, false, out);
    hy4_reasoning_mode(vocab, mode, out);
    hy4_close(vocab, out);
    hy4_open(vocab, "user", out);
    hy4_tokenize_escaped(vocab, prompt, false, out);
    hy4_close(vocab, out);
    hy4_open(vocab, "assistant", out);
    hy4_think_prefix(vocab, mode, out);
}

static void hy4_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                               const char *content) {
    const bool tool = !strcmp(role, "tool") || !strcmp(role, "observation") ||
                      !strcmp(role, "function");
    hy4_open(vocab, tool ? "tool" : role, tokens);
    if (!strcmp(role, "assistant")) {
        hy4_think_prefix(vocab, DS4_THINK_NONE, tokens);
        hy4_tokenize_escaped(vocab, content, false, tokens);
    } else if (tool) {
        if (vocab->tool_response_start_id >= 0) token_vec_push(tokens, vocab->tool_response_start_id);
        hy4_tokenize_escaped(vocab, content, true, tokens);
        if (vocab->tool_response_end_id >= 0) token_vec_push(tokens, vocab->tool_response_end_id);
    } else {
        hy4_tokenize_escaped(vocab, content, false, tokens);
    }
    hy4_close(vocab, tokens);
}

static void hy4_append_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode mode,
                                        token_vec *out) {
    hy4_open(vocab, "assistant", out);
    hy4_think_prefix(vocab, mode, out);
}

static void hy4_append_system_rendered(const ds4_vocab *vocab, token_vec *out, const char *rendered,
                                       bool with_think_mode, ds4_think_mode mode) {
    hy4_open(vocab, "system", out);
    tokenize_rendered_chat_vocab(vocab, rendered, out);
    if (with_think_mode) hy4_reasoning_mode(vocab, mode, out);
    hy4_close(vocab, out);
}

static void hy4_vision_turn_open(const ds4_vocab *vocab, bool tool, token_vec *out) {
    hy4_open(vocab, tool ? "tool" : "user", out);
    if (tool && vocab->tool_response_start_id >= 0)
        token_vec_push(out, vocab->tool_response_start_id);
}

static void hy4_vision_turn_close(const ds4_vocab *vocab, bool tool, token_vec *out) {
    if (tool && vocab->tool_response_end_id >= 0)
        token_vec_push(out, vocab->tool_response_end_id);
    hy4_close(vocab, out);
}

typedef struct {
    ds4_gpu_tensor *ring_latent, *ring_rot, *pool, *pool_carry;
    uint32_t ring_rows;
} ds4_hy4_layer_cache;

typedef struct {
    ds4_rows_ahead ahead;
    ds4_disk_rows_source src;
    struct hy4_engram_cache *cache;
    uint32_t *ids;
    float *rows;
    size_t n_ids, cap;
} hy4_engram_ahead_job;

struct hy4_engram_ahead {
    hy4_engram_ahead_job jobs[2];
    ds4_rows_ahead_pair pair;
};

struct hy4_engram_early {
    hy4_engram_ahead_job jobs[HY4_N_ENGRAM_TABLES];
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    uint32_t n_mod, next_k;
    bool armed[HY4_N_ENGRAM_TABLES];
};

static void hy4_engram_early_drop(struct hy4_engram_early *x) {
    if (!x) return;
    for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
        if (x->armed[e]) ds4_rows_ahead_join(&x->jobs[e].ahead, true);
        x->armed[e] = false;
    }
    x->n_mod = x->next_k = 0;
}

typedef struct {
    bool drafts, verify, batch_snap;
    uint32_t block, sel_width, picked, key_width;
    uint32_t snap, snap_pos0, snap_rows;
    uint32_t verify_pos0, verify_rows;
    int verify_tokens[HY4_DFLY_CHUNK];
    uint32_t state[HY4_PAYLOAD_STATE_WORDS];
    float *host_logits;
    ds4_gpu_tensor *hidden, *logits, *chain, *probs, *ac_stop, *argmax, *cat, *fix_gate, *fix_up, *fix_mid, *fix_out;
    ds4_gpu_tensor *sel[HY4_DFLY_LAYERS], *keys[HY4_DFLY_LAYERS];
    ds4_gpu_tensor *carry[DS4_MAX_LAYER], *stash_v[DS4_MAX_LAYER], *stash_g[DS4_MAX_LAYER];
    ds4_draft_head draft_head;
    bool rewind_pending, logits_pending;
    uint32_t rewind_pos, rewind_kept, logits_pending_row, logits_pending_pos;
    uint32_t last_draft_rows, adapt_hist[4], adapt_at;
    int32_t stage_argmax[HY4_DFLY_CHUNK];
    uint32_t stage_argmax_rows;
} hy4_dfly_state;

static uint32_t hy4_dfly_sel_width(uint32_t pool_rows) {
    const uint32_t top_pools = HY4_N_INDEXER_TOP_K / HY4_POOL_RATIO - 1u;
    return (top_pools < pool_rows ? top_pools : pool_rows) * HY4_POOL_RATIO + HY4_POOL_RATIO;
}

static uint64_t hy4_dfly_argmax_bytes(uint64_t vocab, uint64_t rows) {
    const uint64_t blocks = (vocab + 4095u) / 4096u * 16u;
    const uint64_t out = rows * sizeof(int32_t);
    return blocks >= out ? blocks : out;
}

static uint64_t hy4_dfly_bytes(uint32_t ctx, uint32_t ls, uint32_t le) {
    const uint64_t f = sizeof(float), B = HY4_DFLY_CHUNK, E = HY4_N_EMBD;
    const uint64_t sel = hy4_dfly_sel_width((ctx + HY4_POOL_RATIO - 1u) / HY4_POOL_RATIO);
    uint64_t bytes = B * E * f + B * DS4_N_VOCAB * f + B * sizeof(int32_t) + B * f + 16u +
                     hy4_dfly_argmax_bytes(DS4_N_VOCAB, B) +
                     2u * E * f + 4u * E * f +
                     HY4_DFLY_LAYERS * B * (2u * sel + B) * sizeof(uint32_t);
    for (uint32_t il = ls; il <= le && il < DS4_N_LAYER; il++)
        if (ds4_hy4_layer_is_sparse(il))
            bytes += HY4_POOL_CARRY_BYTES + 2u * B * HY4_N_INDEXER_HEAD_DIM * f;
    return bytes;
}

struct ds4_hy4_graph {
    uint32_t ctx, cap, ring, pool_rows;
    uint32_t layer_start, layer_end;
    uint32_t pos, tp_last_rows;
    bool valid, check_finite, owns_scratch, rows_exact, held_encode;
    ds4_gpu_tensor *x, *flat, *split, *pre, *normed;
    const ds4_tensor *seam_fn, *seam_read;
    ds4_gpu_tensor *q_a, *q_a_n, *q, *q_abs;
    ds4_gpu_tensor *kv, *kv_lat, *kv_rot, *gate_full;
    ds4_gpu_tensor *heads_abs, *heads, *out_e;
    ds4_gpu_tensor *router, *router_probs, *selected, *weights, *latent, *moe;
    ds4_gpu_tensor *shared_gate, *shared_up, *shared_mid, *shared_down, *ffn_out;
    ds4_gpu_tensor *eng_ids[HY4_N_ENGRAM_TABLES], *eng_valid[HY4_N_ENGRAM_TABLES];
    ds4_gpu_tensor *eng_val[HY4_N_ENGRAM_TABLES], *eng_any[HY4_N_ENGRAM_TABLES];
    ds4_gpu_tensor *eng_k, *eng_out, *eng_gate, *emb, *tok_ids;
    ds4_gpu_tensor *idx_k, *idx_v, *idx_g, *idx_q, *idx_w, *idx_scores, *idx_picked, *idx_sel;
    int32_t eng_tail[HY4_N_PLE_NGRAM - 1];
    uint32_t tp_world, tp_rank, tp_bound_world;
    bool tp_attn, tp_bound_attn, tp_experts_only;
    uint32_t tp_head0[DS4_MAX_LAYER], tp_heads[DS4_MAX_LAYER];
    ds4_gpu_tensor **tp_gate_out, **tp_gate_in, **tp_batch_out, **tp_batch_in;
    ds4_gpu_tensor *tp_bounce_out, *tp_bounce_in, *tp_sum;
    ds4_gpu_tensor *tp_xin_out, *tp_xin_in;
    ds4_gpu_tensor *tp_xin_mine[DS4_MAX_LAYER][3], *tp_xin_theirs[DS4_MAX_LAYER][3];
    ds4_gpu_tensor *moe_mid, *moe_exact;
    ds4_gpu_tensor *batch_logits;
    ds4_gpu_tensor *logits;
    const ds4_vision_span *vis_spans;
    size_t vis_span_count;
    struct hy4_engram_ahead *eng_ahead;
    struct hy4_engram_early *eng_early;
    struct hy4_engram_cache *eng_cache;
    int32_t pos_delta;
    uint32_t rope_pos0;
    uint32_t open_pos3[3];
    bool mrope, chunk_mrope;
    ds4_gpu_tensor *pos3, *pool_pos3;
    uint64_t eng_table_offset;
    uint64_t eng_table_rows;
    bool eng_gpu_used;
    ds4_steering steer;
    uint32_t power;
    uint32_t step_pos, step_rows;
    uint32_t step_before[HY4_PAYLOAD_STATE_WORDS], step_after[HY4_PAYLOAD_STATE_WORDS];
    ds4_hy4_layer_cache *layer;
    hy4_dfly_state *df;
};

#define HY4_ROWS_MAX 4096u
#define HY4_ROWS_DEFAULT 2048u
#define HY4_ROWS_MIN 128u
#define HY4_BATCH_MAX 1024u

static uint32_t g_hy4_chunk;

static uint32_t hy4_chunk_clamp(uint32_t chunk) {
    return !chunk ? 0u : chunk < HY4_ROWS_MIN ? HY4_ROWS_MIN : chunk > HY4_ROWS_MAX ? HY4_ROWS_MAX : chunk;
}

static void hy4_set_prefill_chunk(uint32_t chunk) {
    g_hy4_chunk = hy4_chunk_clamp(chunk);
}

static uint32_t hy4_prefill_cap_for(uint32_t chunk, uint32_t ctx) {
    uint32_t cap = chunk ? hy4_chunk_clamp(chunk) : HY4_ROWS_DEFAULT;
    while (cap > HY4_ROWS_MIN && cap > ctx) cap /= 2;
    return cap;
}

static uint32_t hy4_prefill_cap(uint32_t ctx) {
    return hy4_prefill_cap_for(g_hy4_chunk, ctx);
}

uint32_t ds4_hy4_tp_prefill_chunk(uint32_t model_id) {
    return model_id == DS4_VARIANT_HY4 ? hy4_prefill_cap(HY4_ROWS_MAX) : 0u;
}

uint32_t ds4_hy4_tp_exact_dim(uint32_t model_id) {
    return model_id == DS4_VARIANT_HY4 ? HY4_N_FF_EXP : 0u;
}

static uint64_t hy4_layer_ring_rows(uint32_t il, uint32_t ctx, uint32_t cap) {
    if (ds4_hy4_layer_is_sparse(il)) return ctx;
    const uint64_t need = (uint64_t)HY4_N_SWA + cap;
    return need < ctx ? need : ctx;
}

static uint64_t hy4_ring_rows(uint32_t ctx, uint32_t cap) {
    const uint64_t need = (uint64_t)HY4_N_SWA + cap;
    return need < ctx ? need : ctx;
}

static const char hy4_kv_f32_env[] = "DS4_HY4_KV_F32";
static int g_hy4_kv_half = -1;

static bool hy4_kv_half(void) {
    if (g_hy4_kv_half < 0) g_hy4_kv_half = ds4_env_flag(hy4_kv_f32_env, false) ? 0 : 1;
    return g_hy4_kv_half != 0;
}

static uint64_t hy4_kv_elem(void) {
    return hy4_kv_half() ? sizeof(uint16_t) : sizeof(float);
}

static uint32_t hy4_payload_tag(void) {
    return hy4_kv_half() ? HY4_PAYLOAD_TAG_HALF : HY4_PAYLOAD_TAG;
}

uint32_t ds4_hy4_kv_bits(uint32_t model_id) {
    return model_id == DS4_VARIANT_HY4 ? (uint32_t)(8u * hy4_kv_elem()) : 0u;
}

static uint32_t hy4_payload_layer_rows(uint32_t il, uint32_t rows) {
    return ds4_hy4_layer_is_sparse(il) || rows < HY4_N_SWA ? rows : HY4_N_SWA;
}

static uint64_t hy4_payload_layers_bytes(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    uint64_t bytes = (uint64_t)HY4_PAYLOAD_STATE_WORDS * sizeof(uint32_t);
    for (uint32_t il = layer_start; il <= layer_end && il < DS4_N_LAYER; il++) {
        bytes += (uint64_t)hy4_payload_layer_rows(il, rows) * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem();
        if (ds4_hy4_layer_is_sparse(il))
            bytes += (uint64_t)(rows / HY4_POOL_RATIO) * HY4_N_INDEXER_HEAD_DIM * sizeof(float) +
                     HY4_POOL_CARRY_BYTES;
    }
    return bytes;
}

static void hy4_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx,
                               uint32_t rows, uint32_t vocab) {
    const uint32_t v[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, ctx, prefill_cap, graph_ctx, HY4_N_SWA,
        HY4_N_EMBD, rows, HY4_N_TRUNK, HY4_N_HEAD_DIM, 1u, vocab, hy4_payload_tag(),
    };
    memcpy(h, v, sizeof(v));
}

static bool hy4_payload_header_ok(const uint32_t *h, uint32_t vocab) {
    return h[0] == DS4_SESSION_PAYLOAD_MAGIC && h[1] == DS4_SESSION_PAYLOAD_VERSION &&
           h[12] == hy4_payload_tag() && h[8] == HY4_N_TRUNK && h[9] == HY4_N_HEAD_DIM &&
           h[10] == 1u && h[11] == vocab && h[6] == HY4_N_EMBD && h[5] == HY4_N_SWA;
}

static ds4_stage_payload_shape hy4_payload_shape = {
    HY4_PAYLOAD_TAG, (uint64_t)HY4_PAYLOAD_STATE_WORDS * sizeof(uint32_t), hy4_payload_layers_bytes, hy4_payload_header,
    hy4_payload_header_ok,
};

#define HY4_XIN_ALIGN 256u

typedef struct {
    size_t field;
    uint64_t bytes;
} hy4_buf;

enum { HY4_SCRATCH_MAX = 96 };

#define HY4_BUF(name, n) (hy4_buf){offsetof(struct ds4_hy4_graph, name), (uint64_t)(n)}

static uint32_t hy4_engram_module(uint32_t il) {
    uint32_t e = 0;
    for (uint32_t j = 0; j < il && j < DS4_MAX_LAYER; j++) e += ds4_hy4_layer_has_engram(j) ? 1u : 0u;
    return e;
}

static uint32_t hy4_scratch_plan(uint32_t ctx, uint32_t cap, uint32_t ls, uint32_t le, bool experts_only,
                                 hy4_buf *b) {
    const uint64_t T = cap, E = HY4_N_EMBD, HC = HY4_N_HC, NH = HY4_N_HEAD_SWA;
    const uint64_t LQ = HY4_N_LORA_Q, KV = HY4_N_KV_LORA, R = HY4_N_ROT, D = HY4_N_HEAD_DIM;
    const uint64_t K = HY4_N_EXPERT_USED, FF = HY4_N_FF_EXP, F = sizeof(float);
    const uint64_t ffw = ls < HY4_N_LEADING_DENSE ? HY4_N_FF_DENSE : HY4_N_FF_EXP;
    const uint64_t pool_rows = ((uint64_t)ctx + HY4_POOL_RATIO - 1u) / HY4_POOL_RATIO;
    const uint64_t eng = (uint64_t)HY4_N_PLE_COLS * HY4_N_PLE_HEAD_DIM;
    uint32_t n = 0;
    if (experts_only) {
        b[n++] = HY4_BUF(moe_mid, T * K * FF * F);
        return n;
    }
    b[n++] = HY4_BUF(x, T * HC * E * F);
    b[n++] = HY4_BUF(flat, T * HC * E * F);
    b[n++] = HY4_BUF(split, T * 2u * HC * F);
    b[n++] = HY4_BUF(pre, T * E * F);
    b[n++] = HY4_BUF(normed, T * E * F);
    b[n++] = HY4_BUF(q_a, T * LQ * F);
    b[n++] = HY4_BUF(q_a_n, T * LQ * F);
    b[n++] = HY4_BUF(q, T * NH * D * F);
    b[n++] = HY4_BUF(q_abs, T * NH * KV * F);
    b[n++] = HY4_BUF(kv, T * (KV + R) * F);
    b[n++] = HY4_BUF(kv_lat, T * KV * F);
    b[n++] = HY4_BUF(kv_rot, T * R * F);
    b[n++] = HY4_BUF(gate_full, T * NH * D * F);
    b[n++] = HY4_BUF(heads_abs, T * NH * KV * F);
    b[n++] = HY4_BUF(heads, T * NH * HY4_N_VALUE_MLA * F);
    b[n++] = HY4_BUF(out_e, T * E * F);
    b[n++] = HY4_BUF(router, T * HY4_N_EXPERT * F);
    b[n++] = HY4_BUF(router_probs, T * HY4_N_EXPERT * F);
    b[n++] = HY4_BUF(selected, T * K * sizeof(uint32_t));
    b[n++] = HY4_BUF(weights, T * K * F);
    b[n++] = HY4_BUF(latent, T * FF * F);
    b[n++] = HY4_BUF(moe, T * FF * F);
    b[n++] = HY4_BUF(shared_gate, T * ffw * F);
    b[n++] = HY4_BUF(shared_up, T * ffw * F);
    b[n++] = HY4_BUF(shared_mid, T * ffw * F);
    b[n++] = HY4_BUF(shared_down, T * E * F);
    b[n++] = HY4_BUF(ffn_out, T * E * F);
    bool any_sparse = false;
    for (uint32_t il = ls; il <= le && il < DS4_N_LAYER; il++) {
        any_sparse = any_sparse || ds4_hy4_layer_is_sparse(il);
        if (!ds4_hy4_layer_has_engram(il)) continue;
        const uint32_t e = hy4_engram_module(il);
        if (e >= HY4_N_ENGRAM_TABLES) continue;
        const size_t p = sizeof(ds4_gpu_tensor *) * e;
        b[n++] = (hy4_buf){offsetof(struct ds4_hy4_graph, eng_ids) + p, T * HY4_N_PLE_COLS * sizeof(uint32_t)};
        b[n++] = (hy4_buf){offsetof(struct ds4_hy4_graph, eng_valid) + p, T * HY4_N_PLE_COLS * F};
        b[n++] = (hy4_buf){offsetof(struct ds4_hy4_graph, eng_val) + p, T * eng * F};
        b[n++] = (hy4_buf){offsetof(struct ds4_hy4_graph, eng_any) + p, T * F};
    }
    b[n++] = HY4_BUF(eng_k, T * eng * F);
    b[n++] = HY4_BUF(eng_out, T * E * (HC + 1u) * F);
    b[n++] = HY4_BUF(eng_gate, T * HC * F);
    b[n++] = HY4_BUF(emb, T * E * F);
    b[n++] = HY4_BUF(tok_ids, T * sizeof(uint32_t));
    b[n++] = HY4_BUF(moe_mid, T * K * FF * F);
    b[n++] = HY4_BUF(moe_exact, T * ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP));
    b[n++] = HY4_BUF(batch_logits, (uint64_t)DS4_SESSION_BATCH_ROWS * DS4_N_VOCAB * F);
    if (any_sparse) {
        const uint64_t IDXW = HY4_N_INDEXER_HEAD_DIM, IH = HY4_N_INDEXER_HEAD;
        b[n++] = HY4_BUF(idx_k, T * IDXW * F);
        b[n++] = HY4_BUF(idx_v, T * IDXW * F);
        b[n++] = HY4_BUF(idx_g, T * IDXW * F);
        b[n++] = HY4_BUF(idx_q, T * IH * IDXW * F);
        b[n++] = HY4_BUF(idx_w, T * IH * F);
        b[n++] = HY4_BUF(idx_scores, T * pool_rows * F);
        b[n++] = HY4_BUF(idx_picked, T * HY4_N_INDEXER_TOP_K * sizeof(uint32_t));
        b[n++] = HY4_BUF(idx_sel, T * HY4_N_INDEXER_TOP_K * sizeof(uint32_t));
    }
    b[n++] = HY4_BUF(pos3, T * 3u * sizeof(uint32_t));
    b[n++] = HY4_BUF(pool_pos3, T * 3u * sizeof(uint32_t));
    return n;
}

static uint64_t hy4_session_scratch_bytes(void) {
    return (uint64_t)DS4_N_VOCAB * sizeof(float);
}

static bool hy4_moe_tiles(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_MOE_TILES", true);
    return on != 0;
}

static bool hy4_moe_nax(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_MOE_NAX", true);
    return on != 0;
}

static int g_hy4_moe_per_row = -1;

static bool hy4_moe_per_row(void) {
    if (g_hy4_moe_per_row < 0) g_hy4_moe_per_row = ds4_env_flag("DS4_HY4_MOE_PER_ROW", false) ? 1 : 0;
    return g_hy4_moe_per_row != 0;
}

enum { HY4_MOE_TILES_MIN_ROWS = 96 };

static uint64_t hy4_tile_scratch_bytes_for(uint32_t rows, uint32_t le, bool tp, bool tensor_units) {
    if (rows < HY4_MOE_TILES_MIN_ROWS || le < HY4_N_LEADING_DENSE ||
        !hy4_moe_tiles() || hy4_moe_per_row()) return 0;
    const uint64_t grouped = ds4_moe_exact_grouped_scratch_bytes(rows, HY4_N_FF_EXP, HY4_N_FF_EXP,
                                                               HY4_N_EXPERT, HY4_N_EXPERT_USED);
    if (!tensor_units || !hy4_moe_nax()) return grouped;
    const char *serial = getenv("DS4_METAL_MOE_LISTS_SERIAL");
    const bool parallel = !serial || !serial[0] || strcmp(serial, "0") == 0;
    const uint64_t nax = ds4_moe_exact_nax_scratch_bytes(rows, HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_FF_EXP,
                                                       HY4_N_EXPERT, HY4_N_EXPERT_USED, tp, parallel);
    return tp ? grouped + nax : (nax > grouped ? nax : grouped);
}

static uint64_t hy4_tile_scratch_bytes(uint32_t rows, uint32_t le, bool tp) {
    return hy4_tile_scratch_bytes_for(rows, le, tp, true);
}

enum { HY4_PREFILL_MM_ROWS = 96 };

static bool hy4_rowdot_mm(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_ROWDOT_MM", true);
    return on != 0;
}

static bool hy4_hc_fused(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_HC_FUSED", true);
    return on != 0;
}

static bool hy4_seam_fold(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_SEAM_FOLD", true) && ds4_gpu_hy4_norm_hc_post_mix_available(HY4_N_EMBD);
    return on != 0;
}

static bool hy4_seam_read(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_SEAM_READ", true);
    return on != 0;
}

static bool hy4_decode_fold(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_DECODE_FOLD", true);
    return on != 0;
}

static bool hy4_ride(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_RIDE", true);
    return on != 0;
}

static bool hy4_moe_tail(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_MOE_TAIL", true);
    return on != 0;
}

static bool hy4_gate_ride(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_GATE_RIDE", true);
    return on != 0;
}

static bool hy4_fused_head_gate(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_FUSED_HEAD_GATE", true);
    return on != 0;
}

static bool hy4_topk_radix(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_TOPK_RADIX", true);
    return on != 0;
}

static bool hy4_attn_nax(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_ATTN_NAX", true);
    return on != 0;
}

static bool hy4_select_nax(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_SELECT_NAX", true);
    return on != 0;
}

static bool hy4_attn_nax_rows(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_ATTN_NAX_ROWS", true);
    return on != 0;
}

static bool hy4_dfly_nax(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_DFLY_NAX", true);
    return on != 0;
}

static bool hy4_mv_join_rows(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_CORE_MV_JOIN4_ROWS", true);
    return on != 0;
}

enum { HY4_FLUSH_LAYERS = 4 };

static bool hy4_layer_flush(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_LAYER_FLUSH", true);
    return on != 0;
}

static bool hy4_step_overlap(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_STEP_OVERLAP", true);
    return on != 0;
}

static bool hy4_half_quant(uint32_t type) {
    return type == DS4_TENSOR_Q8_0 || type == DS4_TENSOR_Q4_K ||
           type == DS4_TENSOR_Q5_K || type == DS4_TENSOR_Q6_K;
}

typedef struct {
    uint32_t rows, q8_mv_rows, bf16_fallback_out;
    bool staged, force_staged, small, tail, bf16_narrow;
} hy4_mm_scratch_policy;

typedef struct {
    uint64_t half;
    uint32_t tail_in, tail_out;
} hy4_mm_scratch_peak;

static uint32_t hy4_q8_mv_rows(void) {
    const char *v = getenv("DS4_METAL_Q8_MV_EXT_MAX_TOKENS");
    if (!v || !v[0]) return 16u;
    char *end = NULL;
    errno = 0;
    const unsigned long long rows = strtoull(v, &end, 10);
    if (end == v || errno == ERANGE || rows < 2u) return 16u;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return 16u;
    return rows > 128u ? 128u : (uint32_t)rows;
}

static uint32_t hy4_bf16_fallback_out(void) {
    if (!ds4_env_flag("DS4_GLM53_BF16_CORE", true)) return 0;
    if (getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") ||
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI")) return UINT32_MAX;
    if (!getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK")) return 0;
    const char *limit = getenv("DS4_METAL_GLM53_BF16_SPLITK_MAX_ROWS");
    return limit && limit[0] ? (uint32_t)strtoul(limit, NULL, 10) : 512u;
}

static void hy4_dense_mm_scratch(hy4_mm_scratch_peak *peak, const hy4_mm_scratch_policy *p,
                                  uint32_t type, uint32_t in, uint32_t out) {
    if (!in || !out || in % 32u || out % 64u) return;
    const bool bf16 = type == DS4_TENSOR_BF16;
    if (bf16 ? (p->rows < 32u || out >= p->bf16_fallback_out) :
        (type != DS4_TENSOR_F16 && !hy4_half_quant(type))) return;
    const uint32_t prefix_min = bf16 ? 32u : 192u;
    const uint32_t mv_rows = in % 128u ? 1u : type == DS4_TENSOR_Q8_0 ? p->q8_mv_rows : 8u;
    const bool ragged = p->staged && (bf16 ? p->bf16_narrow && p->tail :
        (p->rows > mv_rows && (p->rows < prefix_min ? p->small : p->tail)));
    const uint32_t aligned = p->rows - p->rows % 32u;
    const uint32_t rows = ragged ? p->rows : aligned > mv_rows ? aligned : 0;
    const uint64_t half = ds4_prefill_half_activation_bytes(rows, in, 0, 0, 0);
    if (half > peak->half) peak->half = half;
    if (p->tail && p->rows > prefix_min && (!bf16 || p->bf16_narrow) &&
        (!p->force_staged || in % 64u)) {
        if (in > peak->tail_in) peak->tail_in = in;
        if (out > peak->tail_out) peak->tail_out = out;
    }
}

static void hy4_portable_mm_scratch(hy4_mm_scratch_peak *peak, const hy4_mm_scratch_policy *p,
                                     uint32_t il, uint32_t nh, bool head_worker) {
    const uint32_t ff = il < HY4_N_LEADING_DENSE ? HY4_N_FF_DENSE : HY4_N_FF_EXP;
    const uint32_t q = nh * HY4_N_HEAD_DIM;
    const uint32_t projections[][2] = {
        {head_worker ? 0 : nh * HY4_N_VALUE_MLA, HY4_N_EMBD}, {HY4_N_EMBD, q}, {HY4_N_LORA_Q, q},
        {HY4_N_EMBD, HY4_N_LORA_Q}, {HY4_N_EMBD, HY4_N_KV_LORA + HY4_N_ROT},
        {HY4_N_EMBD, ff}, {ff, HY4_N_EMBD},
    };
    const uint32_t type = p->q8_mv_rows < 8u ? DS4_TENSOR_Q8_0 : DS4_TENSOR_F16;
    for (size_t j = 0; j < sizeof(projections) / sizeof(projections[0]); j++) {
        hy4_dense_mm_scratch(peak, p, type, projections[j][0], projections[j][1]);
        if (p->bf16_fallback_out)
            hy4_dense_mm_scratch(peak, p, DS4_TENSOR_BF16, projections[j][0], projections[j][1]);
    }
    if (ds4_hy4_layer_is_sparse(il)) {
        hy4_dense_mm_scratch(peak, p, DS4_TENSOR_BF16, HY4_N_EMBD, HY4_N_INDEXER_HEAD_DIM);
        hy4_dense_mm_scratch(peak, p, DS4_TENSOR_BF16, HY4_N_LORA_Q,
                             HY4_N_INDEXER_HEAD * HY4_N_INDEXER_HEAD_DIM);
    }
    if (ds4_hy4_layer_has_engram(il))
        hy4_dense_mm_scratch(peak, p, DS4_TENSOR_Q8_0, HY4_N_FF_EXP,
                             HY4_N_PLE_HEADS * HY4_N_PLE_HEAD_DIM * 20u);
}

static uint64_t hy4_prefill_mm_scratch_bytes(uint32_t rows, uint32_t ls, uint32_t le,
                                             const ds4_weights *w, bool head_worker) {
    const char *kernel = getenv("DS4_CORE_MM_KERNEL");
    const bool force_staged = kernel && strcmp(kernel, "staged") == 0;
    hy4_mm_scratch_policy p = {
        .rows = rows,
        .q8_mv_rows = hy4_q8_mv_rows(),
        .bf16_fallback_out = hy4_bf16_fallback_out(),
        .staged = !kernel || force_staged,
        .force_staged = force_staged,
        .small = ds4_env_flag("DS4_CORE_MM_STAGED_SMALL", true),
        .tail = ds4_env_flag("DS4_CORE_MM_TAIL", true),
        .bf16_narrow = ds4_env_flag("DS4_GLM53_BF16_NARROW_CORE", true),
    };
    hy4_mm_scratch_peak peak = {0};
    if (w && p.q8_mv_rows < 8u && !getenv("DS4_METAL_DISABLE_Q8_MV_TOK")) p.q8_mv_rows = 8u;
    if (w && w->output && p.q8_mv_rows < 8u) {
        hy4_mm_scratch_policy verify = p;
        if (verify.rows > DS4_SPEC_WINDOW_CHUNK) verify.rows = DS4_SPEC_WINDOW_CHUNK;
        hy4_dense_mm_scratch(&peak, &verify, w->output->type, (uint32_t)w->output->dim[0], (uint32_t)w->output->dim[1]);
    }
    const uint32_t head_rows = rows >= HY4_PREFILL_MM_ROWS && hy4_rowdot_mm() ? rows : 0;
    for (uint32_t il = ls; il <= le && il < HY4_N_TRUNK; il++) {
        const uint32_t nh = ds4_hy4_layer_n_head(il);
        const ds4_layer_weights *l = w ? &w->layer[il] : NULL;
        if (!l) {
            hy4_portable_mm_scratch(&peak, &p, il, nh, head_worker);
        } else {
            const ds4_tensor *const projections[] = {
                head_worker ? NULL : l->attn_output_a, l->attn_q_a, l->attn_q_b, l->attn_kv_a_mqa,
                l->attn_gate, l->indexer_attn_k, l->indexer_attn_q_b, l->attn_compressor_kv,
                l->attn_compressor_gate, l->ffn_gate, l->ffn_up, l->ffn_down, l->ffn_gate_shexp,
                l->ffn_up_shexp, l->ffn_down_shexp, l->ffn_latent_down, l->ffn_latent_up, l->engram_kv,
            };
            for (size_t j = 0; j < sizeof(projections) / sizeof(projections[0]); j++) {
                const ds4_tensor *t = projections[j];
                if (t) hy4_dense_mm_scratch(&peak, &p, t->type, (uint32_t)t->dim[0], (uint32_t)t->dim[1]);
            }
        }
        uint64_t head = 0;
        if (!l || (l->attn_v_b && hy4_half_quant(l->attn_v_b->type))) {
            const uint32_t span = nh * HY4_N_KV_LORA;
            head = ds4_prefill_half_activation_bytes(0, 0, head_rows, span, span);
        } else if (l->attn_k_b && l->attn_k_b->type == DS4_TENSOR_Q8_0) {
            const uint32_t stride = nh * HY4_N_HEAD_DIM;
            head = ds4_prefill_half_activation_bytes(0, 0, head_rows, stride, stride - HY4_N_HEAD_DIM + HY4_N_KEY_MLA);
        }
        if (head > peak.half) peak.half = head;
    }
    return peak.half + ds4_prefill_padded_tail_bytes(peak.tail_in, peak.tail_out);
}

static uint64_t hy4_workspace_bytes(uint32_t ctx, uint32_t cap, uint32_t ls, uint32_t le, bool experts_only) {
    hy4_buf plan[HY4_SCRATCH_MAX];
    const uint32_t n = hy4_scratch_plan(ctx, cap, ls, le, experts_only, plan);
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < n; i++) bytes += plan[i].bytes;
    return bytes;
}

static uint32_t hy4_top_pool_count(uint32_t pools) {
    const uint32_t max = HY4_N_INDEXER_TOP_K / HY4_POOL_RATIO - 1u;
    return pools < max ? pools : max;
}

static ds4_context_memory hy4_layers_context(uint32_t ctx, uint32_t cap, uint32_t ls, uint32_t le,
                                              uint64_t process) {
    const uint32_t pool_rows = (uint32_t)(((uint64_t)ctx + HY4_POOL_RATIO - 1u) / HY4_POOL_RATIO);
    uint32_t sparse_layers = 0;
    uint64_t caches = 0;
    for (uint32_t il = ls; il <= le && il < DS4_N_LAYER; il++) {
        caches += hy4_layer_ring_rows(il, ctx, (uint32_t)cap) * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem();
        if (ds4_hy4_layer_is_sparse(il)) {
            caches += (uint64_t)pool_rows * HY4_N_INDEXER_HEAD_DIM * sizeof(float) + HY4_POOL_CARRY_BYTES;
            sparse_layers++;
        }
    }
    if (sparse_layers) {
        const bool rank_check = getenv("DS4_METAL_TOPK_RANK_CHECK") && !getenv("DS4_METAL_DISABLE_TOPK_RANK");
        process += ds4_hy4_topk_process_bytes(pool_rows, hy4_top_pool_count(pool_rows), ctx < cap ? ctx : cap,
                                             sparse_layers, rank_check);
    }
    const uint64_t workspace = hy4_workspace_bytes(ctx, cap, ls, le, false);
    const uint64_t scratch = hy4_session_scratch_bytes() + workspace + process;
    return (ds4_context_memory){
        .total_bytes = caches + scratch,
        .raw_bytes = caches,
        .scratch_bytes = scratch,
        .shared_scratch_bytes = workspace,
        .process_scratch_bytes = process,
        .raw_cap = ctx,
        .prefill_cap = cap,
    };
}

typedef enum { HY4_TP_EXPERTS, HY4_TP_HEADS } hy4_tp_arm;

static hy4_tp_arm g_hy4_tp_arm;
static uint32_t g_hy4_tp_world;
static bool g_hy4_tp_worker;

enum { HY4_EXPERT_GROUPED = 1u, HY4_EXPERT_NAX = 2u };
#ifndef DS4_NO_GPU
static uint8_t g_hy4_tp_expert_math[DS4_MAX_LAYER - HY4_N_LEADING_DENSE];
#endif

static uint64_t hy4_xin_ids_bytes(uint32_t rows) {
    return (uint64_t)rows * HY4_N_EXPERT_USED * sizeof(uint32_t);
}

static uint64_t hy4_xin_wts_off(uint32_t rows) {
    return (hy4_xin_ids_bytes(rows) + HY4_XIN_ALIGN - 1u) / HY4_XIN_ALIGN * HY4_XIN_ALIGN;
}

static uint64_t hy4_xin_lat_off(uint32_t rows, uint64_t row_stride) {
    return row_stride ? row_stride : 2u * hy4_xin_wts_off(rows);
}

static uint64_t hy4_xin_bytes(uint32_t rows, uint64_t row_stride) {
    return hy4_xin_lat_off(rows, row_stride) + (uint64_t)rows * HY4_N_FF_EXP * sizeof(float);
}

static bool hy4_tp_xin_batch_fits(uint32_t rows, uint64_t vec) {
    return vec > DS4_TP_SELECT_FOOTER_BYTES &&
           2u * hy4_xin_wts_off(rows) <= vec - DS4_TP_SELECT_FOOTER_BYTES &&
           hy4_xin_bytes(rows, vec) <= (uint64_t)rows * vec;
}

static uint32_t hy4_tp_layer_gates(uint32_t il) {
    if (il >= HY4_N_TRUNK) return 0;
    const bool moe = il >= HY4_N_LEADING_DENSE;
    const bool next_moe = il + 1u >= HY4_N_LEADING_DENSE && il + 1u < HY4_N_TRUNK;
    return (g_hy4_tp_arm == HY4_TP_HEADS ? 1u << DS4_TP_GATE_ATTN : 0u) |
           (moe ? 1u << DS4_TP_GATE_FFN : 0u) |
           (g_hy4_tp_arm == HY4_TP_EXPERTS && next_moe ? 1u << DS4_TP_GATE_SELECT : 0u);
}

static uint32_t hy4_tp_select_slot(uint32_t il) {
    return (il - 1u) * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_SELECT;
}

typedef struct {
    uint64_t mid, bounce, bounce_in, sum, xin, xin_in;
} hy4_tp_sizes;

static hy4_tp_sizes hy4_tp_sizes_of(uint32_t rows, uint32_t world) {
    const uint64_t peers = world > 2u ? world - 1u : 1u;
    const uint64_t exact = ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP);
    const uint64_t dense = (uint64_t)HY4_N_EMBD * sizeof(float);
    const uint64_t bounce = (uint64_t)rows * (exact > dense ? exact : dense);
    const uint64_t xin = hy4_xin_bytes(rows, 0);
    return (hy4_tp_sizes){
        (uint64_t)rows * HY4_N_EXPERT_USED * HY4_N_FF_EXP * sizeof(float), bounce, peers * bounce,
        (uint64_t)rows * exact, xin, peers * xin,
    };
}

static uint64_t hy4_tp_scratch_bytes(uint32_t cap, uint32_t world) {
    if (world < 2u) return 0;
    const hy4_tp_sizes z = hy4_tp_sizes_of(cap, world);
    return z.bounce + z.bounce_in + z.sum + (g_hy4_tp_arm == HY4_TP_EXPERTS ? z.xin + z.xin_in : 0u);
}

#ifndef DS4_NO_GPU
static ds4_gpu_tensor *hy4_alloc(uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (!t) {
        fprintf(stderr, "ds4: HY4-Flash could not allocate %.2f MiB of graph\n",
                ds4_bytes_to_gib(bytes) * 1024.0);
        return NULL;
    }
    return t;
}

static ds4_gpu_tensor **hy4_field(struct ds4_hy4_graph *g, size_t field) {
    return (ds4_gpu_tensor **)(void *)((char *)g + field);
}

static ds4_gpu_tensor *hy4_field_of(const struct ds4_hy4_graph *g, size_t field) {
    ds4_gpu_tensor *t;
    memcpy(&t, (const char *)g + field, sizeof(t));
    return t;
}

static void hy4_scratch_each(struct ds4_hy4_graph *g, const struct ds4_hy4_graph *from) {
    hy4_buf plan[HY4_SCRATCH_MAX];
    uint32_t n = hy4_scratch_plan(g->ctx, g->cap, g->layer_start, g->layer_end, g->tp_experts_only, plan);
    plan[n++] = HY4_BUF(tp_bounce_out, 0);
    plan[n++] = HY4_BUF(tp_bounce_in, 0);
    plan[n++] = HY4_BUF(tp_sum, 0);
    plan[n++] = HY4_BUF(tp_xin_out, 0);
    plan[n++] = HY4_BUF(tp_xin_in, 0);
    for (uint32_t i = 0; i < n; i++) {
        ds4_gpu_tensor **t = hy4_field(g, plan[i].field);
        if (from) {
            *t = hy4_field_of(from, plan[i].field);
        } else {
            if (*t) ds4_gpu_tensor_free(*t);
            *t = NULL;
        }
    }
}

static void hy4_dfly_free(hy4_dfly_state *df) {
    if (!df) return;
    ds4_draft_head_free(&df->draft_head);
    ds4_gpu_tensor *own[] = {
        df->hidden, df->logits, df->chain, df->probs, df->ac_stop, df->argmax,
        df->cat, df->fix_gate, df->fix_up, df->fix_mid, df->fix_out,
    };
    for (size_t i = 0; i < sizeof(own) / sizeof(own[0]); i++) ds4_gpu_tensor_free(own[i]);
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) {
        ds4_gpu_tensor_free(df->sel[i]);
        ds4_gpu_tensor_free(df->keys[i]);
    }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(df->carry[il]);
        ds4_gpu_tensor_free(df->stash_v[il]);
        ds4_gpu_tensor_free(df->stash_g[il]);
    }
    free(df->host_logits);
    free(df);
}

static struct hy4_engram_cache *hy4_engram_cache_alloc(int fd, uint64_t offset, uint32_t n_rows);
static void hy4_engram_cache_free(struct hy4_engram_cache *c);
static bool hy4_range_has_engram(uint32_t layer_start, uint32_t layer_end);

static void hy4_graph_free(struct ds4_hy4_graph *g) {
    if (!g) return;
    hy4_dfly_free(g->df);
    g->df = NULL;
    if (g->owns_scratch) hy4_scratch_each(g, NULL);
    ds4_gpu_tensor **own[] = {&g->logits, &g->steer.dirs};
    for (size_t i = 0; i < sizeof(own) / sizeof(own[0]); i++) {
        if (*own[i]) ds4_gpu_tensor_free(*own[i]);
        *own[i] = NULL;
    }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        for (uint32_t k = 0; k < 3u; k++) {
            if (g->tp_xin_mine[il][k]) ds4_gpu_tensor_free(g->tp_xin_mine[il][k]);
            if (g->tp_xin_theirs[il][k]) ds4_gpu_tensor_free(g->tp_xin_theirs[il][k]);
            g->tp_xin_mine[il][k] = g->tp_xin_theirs[il][k] = NULL;
        }
    }
    if (g->layer) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            ds4_hy4_layer_cache *c = &g->layer[il];
            if (c->ring_latent) ds4_gpu_tensor_free(c->ring_latent);
            if (c->ring_rot) ds4_gpu_tensor_free(c->ring_rot);
            if (c->pool) ds4_gpu_tensor_free(c->pool);
            if (c->pool_carry) ds4_gpu_tensor_free(c->pool_carry);
        }
        free(g->layer);
    }
    if (g->eng_ahead) {
        ds4_rows_ahead_pair_join(&g->eng_ahead->pair);
        for (unsigned j = 0; j < 2; j++) {
            free(g->eng_ahead->jobs[j].ids);
            free(g->eng_ahead->jobs[j].rows);
        }
        free(g->eng_ahead);
    }
    if (g->eng_early) {
        hy4_engram_early_drop(g->eng_early);
        for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
            free(g->eng_early->jobs[e].ids);
            free(g->eng_early->jobs[e].rows);
        }
        free(g->eng_early);
    }
    if (g->owns_scratch && g->eng_cache) {
        hy4_engram_cache_free(g->eng_cache);
        g->eng_cache = NULL;
    }
    free(g);
}

static bool hy4_graph_alloc_tp(struct ds4_hy4_graph *g, uint32_t ls, uint32_t le);

static void hy4_graph_tp_heads(struct ds4_hy4_graph *g) {
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        g->tp_head0[il] = 0;
        g->tp_heads[il] = ds4_hy4_layer_n_head(il);
        if (g->tp_attn)
            ds4_tp_dense_split(g->tp_rank, g->tp_world, ds4_hy4_layer_n_head(il), 1u,
                               &g->tp_head0[il], &g->tp_heads[il]);
    }
}

static bool hy4_graph_lends(const struct ds4_hy4_graph *shared, uint32_t ctx, uint32_t ls, uint32_t le) {
    return shared && shared->ctx == ctx && shared->layer_start == ls && shared->layer_end == le;
}

static struct ds4_hy4_graph *hy4_graph_alloc(uint32_t ctx, uint32_t ls, uint32_t le, ds4_engine *e,
                                             const struct ds4_hy4_graph *shared) {
    if (shared && !hy4_graph_lends(shared, ctx, ls, le)) return NULL;
    hy4_payload_shape.tag = hy4_payload_tag();
    struct ds4_hy4_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) g->eng_tail[i] = DS4_ENGRAM_DEAD;
    if (e) {
        const ds4_tensor *table = e->model.ngram_tensor ?
            e->model.ngram_tensor : model_find_tensor(&e->model, "per_layer_token_embd.weight");
        if (table && table->dim[0] != HY4_N_PLE_HEAD_DIM) {
            fprintf(stderr, "ds4: HY4-Flash's Engram table rows are %llu wide, want %u\n",
                    (unsigned long long)table->dim[0], (unsigned)HY4_N_PLE_HEAD_DIM);
            free(g);
            return NULL;
        }
        if (table) {
            g->eng_table_offset = table->abs_offset;
            g->eng_table_rows = table->dim[1];
        }
    }
    if (e && e->tp.ctx && e->tp.active) {
        g->tp_world = ds4_tp_world(e->tp.ctx);
        g->tp_rank = (uint32_t)e->tp.rank;
        g->tp_gate_out = e->tp.out_views;
        g->tp_gate_in = e->tp.in_views;
        g->tp_batch_out = e->tp.batch_out_views;
        g->tp_batch_in = e->tp.batch_in_views;
    }
    g->tp_attn = g_hy4_tp_arm == HY4_TP_HEADS && g->tp_world >= 2u && g->tp_world <= HY4_N_HEAD;
    g->tp_experts_only = g->tp_world >= 2u && g_hy4_tp_arm == HY4_TP_EXPERTS && g->tp_rank != 0u;
    hy4_graph_tp_heads(g);
    g->ctx = ctx;
    g->cap = hy4_prefill_cap(ctx);
    g->ring = (uint32_t)hy4_ring_rows(ctx, g->cap);
    g->pool_rows = (ctx + HY4_POOL_RATIO - 1u) / HY4_POOL_RATIO;
    g->layer_start = ls;
    g->layer_end = le;
    bool ok = true;
    if (shared) {
        hy4_scratch_each(g, shared);
        g->eng_cache = shared->eng_cache;
        g->owns_scratch = false;
    } else {
        g->owns_scratch = true;
        hy4_buf plan[HY4_SCRATCH_MAX];
        const uint32_t n = hy4_scratch_plan(ctx, g->cap, ls, le, g->tp_experts_only, plan);
        for (uint32_t i = 0; ok && i < n; i++) ok = (*hy4_field(g, plan[i].field) = hy4_alloc(plan[i].bytes)) != NULL;
        if (ok && !g->tp_experts_only && e && e->model.ngram_tensor && !e->model.ngram_map &&
            e->model.ngram_fd >= 0 && g->eng_table_rows > 0u && g->eng_table_rows <= UINT32_MAX &&
            !e->ssd_streaming && !ds4_disk_rows_leader() && !ds4_disk_rows_tables_remote() &&
            hy4_range_has_engram(ls, le) && ds4_env_flag("DS4_HY4_ENGRAM_CACHE", true)) {
            g->eng_cache = hy4_engram_cache_alloc(e->model.ngram_fd, g->eng_table_offset,
                                                  (uint32_t)g->eng_table_rows);
        }
    }
    if (ok && g->tp_world >= 2u && !hy4_graph_alloc_tp(g, ls, le)) {
        fprintf(stderr, "ds4: HY4-Flash could not take its place in the tensor world (rank %u of %u)\n",
                g->tp_rank, g->tp_world);
        ok = false;
    }
    if (ok && !g->tp_experts_only) ok = (g->logits = hy4_alloc(hy4_session_scratch_bytes())) != NULL;
    g->layer = ok ? calloc(DS4_N_LAYER, sizeof(ds4_hy4_layer_cache)) : NULL;
    ok = g->layer != NULL;
    for (uint32_t il = ls; ok && !g->tp_experts_only && il <= le && il < DS4_N_LAYER; il++) {
        ds4_hy4_layer_cache *c = &g->layer[il];
        c->ring_rows = (uint32_t)hy4_layer_ring_rows(il, ctx, g->cap);
        c->ring_latent = hy4_alloc((uint64_t)c->ring_rows * HY4_N_KV_LORA * hy4_kv_elem());
        c->ring_rot = hy4_alloc((uint64_t)c->ring_rows * HY4_N_ROT * hy4_kv_elem());
        ok = c->ring_latent && c->ring_rot;
        if (ok && ds4_hy4_layer_is_sparse(il)) {
            c->pool = hy4_alloc((uint64_t)g->pool_rows * HY4_N_INDEXER_HEAD_DIM * sizeof(float));
            c->pool_carry = hy4_alloc(HY4_POOL_CARRY_BYTES);
            ok = c->pool && c->pool_carry;
        }
    }
    if (!ok) {
        hy4_graph_free(g);
        return NULL;
    }
    return g;
}

static bool hy4_graph_alloc_tp(struct ds4_hy4_graph *g, uint32_t ls, uint32_t le) {
    const hy4_tp_sizes z = hy4_tp_sizes_of(g->cap, g->tp_world);
    if (!g->tp_gate_out || !g->tp_gate_in)
        return false;
    if (g->owns_scratch) {
        g->tp_bounce_out = hy4_alloc(z.bounce);
        g->tp_bounce_in = hy4_alloc(z.bounce_in);
        g->tp_sum = hy4_alloc(z.sum);
    }
    if (!g->tp_bounce_out || !g->tp_bounce_in || !g->tp_sum) return false;
    if (g_hy4_tp_arm != HY4_TP_EXPERTS) return true;
    const uint64_t vec = (uint64_t)DS4_N_EMBD * sizeof(float);
    if (vec <= DS4_TP_SELECT_FOOTER_BYTES || hy4_xin_bytes(1, 0) > vec - DS4_TP_SELECT_FOOTER_BYTES)
        return false;
    if (g->owns_scratch) {
        g->tp_xin_out = hy4_alloc(z.xin);
        g->tp_xin_in = hy4_alloc(z.xin_in);
    }
    if (!g->tp_xin_out || !g->tp_xin_in) return false;
    const uint64_t off[3] = {hy4_xin_lat_off(1, 0), 0, hy4_xin_wts_off(1)};
    const uint64_t len[3] = {(uint64_t)HY4_N_FF_EXP * sizeof(float), hy4_xin_ids_bytes(1),
                             (uint64_t)HY4_N_EXPERT_USED * sizeof(float)};
    for (uint32_t il = ls; il <= le && il < DS4_N_LAYER; il++) {
        if (!(hy4_tp_layer_gates(il) & (1u << DS4_TP_GATE_FFN))) continue;
        const uint32_t slot = hy4_tp_select_slot(il);
        for (uint32_t k = 0; k < 3u; k++) {
            g->tp_xin_mine[il][k] = ds4_gpu_tensor_view(g->tp_gate_out[slot], off[k], len[k]);
            g->tp_xin_theirs[il][k] = ds4_gpu_tensor_view(g->tp_gate_in[slot], off[k], len[k]);
            if (!g->tp_xin_mine[il][k] || !g->tp_xin_theirs[il][k]) return false;
        }
    }
    return true;
}

static void hy4_dfly_forget(struct ds4_hy4_graph *g) {
    if (g && g->df) {
        g->df->snap_rows = 0;
        g->df->batch_snap = false;
        g->df->rewind_pending = false;
        g->df->logits_pending = false;
        g->df->last_draft_rows = 0;
        memset(g->df->adapt_hist, 0, sizeof(g->df->adapt_hist));
        g->df->adapt_at = 0;
        g->df->stage_argmax_rows = 0;
    }
}

static void hy4_graph_reset(struct ds4_hy4_graph *g) {
    g->pos = 0;
    g->valid = false;
    for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) g->eng_tail[i] = DS4_ENGRAM_DEAD;
    g->pos_delta = 0;
    memset(g->open_pos3, 0, sizeof(g->open_pos3));
    g->mrope = false;
    g->check_finite = false;
    g->step_rows = 0;
    hy4_dfly_forget(g);
}

static bool hy4_rows_exact(uint64_t rows) {
    return rows > 1u && rows <= ds4_gpu_verify_rows_exact();
}

static uint32_t hy4_q8_exact_nax_max_rows(void) {
    const char *v = getenv("DS4_HY4_Q8_EXACT_NAX_MAX_ROWS");
    if (!v) return 64u;
    while (isspace((unsigned char)*v)) v++;
    if (!v[0] || v[0] == '-') return 64u;
    char *end = NULL;
    errno = 0;
    const unsigned long long rows = strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return 64u;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return 64u;
    return rows > 2048u ? 2048u : (uint32_t)rows;
}

static bool hy4_mm(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *t,
                   const ds4_gpu_tensor *x, uint64_t rows) {
    switch (t->type) {
    case DS4_TENSOR_Q8_0:
        if (rows > hy4_q8_mv_rows() && rows <= hy4_q8_exact_nax_max_rows() &&
            (t->dim[0] % 32u) == 0 && (t->dim[1] % 64u) == 0 &&
            ds4_gpu_matmul_q8_0_exact_nax_tensor(out, m->map, m->size, t->abs_offset,
                                                 t->dim[0], t->dim[1], x, rows) != 0)
            return true;
        return ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, t->abs_offset,
                                          t->dim[0], t->dim[1], x, rows) != 0;
    case DS4_TENSOR_F32:
        if (hy4_rows_exact(rows))
            return ds4_gpu_matmul_rows_exact_tensor(out, m->map, m->size, t->abs_offset, t->type,
                                                    t->dim[0], t->dim[1], x, (uint32_t)rows, false) != 0;
        return ds4_gpu_matmul_f32_tensor(out, m->map, m->size, t->abs_offset,
                                         t->dim[0], t->dim[1], x, rows) != 0;
    case DS4_TENSOR_F16:
        return ds4_gpu_matmul_f16_tensor(out, m->map, m->size, t->abs_offset,
                                         t->dim[0], t->dim[1], x, rows) != 0;
    case DS4_TENSOR_BF16: {
        if (rows == 1)
            return ds4_gpu_core_matmul_bf16_decode_rows_tensor(out, m->map, m->size, t->abs_offset,
                                                              (uint32_t)t->dim[0], (uint32_t)t->dim[1],
                                                              x, 1) != 0;
        if (hy4_rows_exact(rows))
            return ds4_gpu_core_matmul_bf16(out, m->map, m->size, t->abs_offset, (uint32_t)t->dim[0],
                                            (uint32_t)t->dim[1], x, (uint32_t)rows) != 0;
        const ds4_gpu_matvec_item item = {out, t->abs_offset, t->dim[0], t->dim[1], x};
        return ds4_gpu_core_matmul_bf16_multi_rows_tensor(&item, 1, (uint32_t)rows,
                                                          m->map, m->size) != 0;
    }
    default:
        return ds4_gpu_matmul_quant_tensor(out, m->map, m->size, t->abs_offset, t->type,
                                           t->dim[0], t->dim[1], x, rows) != 0;
    }
}

static bool hy4_mm_rows(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *t,
                        const ds4_gpu_tensor *x, uint32_t rows) {
    if (rows == 1u) return hy4_mm(out, m, t, x, 1);
    if (t->type == DS4_TENSOR_Q8_0)
        return ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, t->abs_offset,
                                                     t->dim[0], t->dim[1], x, rows) != 0;
    if (t->type == DS4_TENSOR_Q6_K)
        return ds4_gpu_matmul_q6_K_batch_rows_tensor(out, m->map, m->size, t->abs_offset,
                                                     t->dim[0], t->dim[1], x, rows, false) != 0;
    if (ds4_gpu_matmul_rows_exact_takes(t->type, t->dim[0]))
        return ds4_gpu_matmul_rows_exact_tensor(out, m->map, m->size, t->abs_offset, t->type, t->dim[0], t->dim[1], x,
                                                rows, false) != 0;
    bool ok = true;
    for (uint32_t r = 0; ok && r < rows; r++) {
        ds4_gpu_tensor *out_r = metal_graph_tensor_row_view(out, r, t->dim[1]);
        ds4_gpu_tensor *x_r = metal_graph_tensor_row_view(x, r, t->dim[0]);
        ok = out_r && x_r && hy4_mm(out_r, m, t, x_r, 1);
        ds4_gpu_tensor_free(x_r);
        ds4_gpu_tensor_free(out_r);
    }
    return ok;
}

static bool hy4_dense(const struct ds4_hy4_graph *g, ds4_gpu_tensor *out, const ds4_model *m,
                      const ds4_tensor *t, const ds4_gpu_tensor *x, uint32_t rows) {
    return g->rows_exact ? hy4_mm_rows(out, m, t, x, rows) : hy4_mm(out, m, t, x, rows);
}

static bool hy4_dense_join_each(const struct ds4_hy4_graph *g, const ds4_model *m, uint32_t n,
                                ds4_gpu_tensor *const *out, const ds4_tensor *const *w,
                                const ds4_gpu_tensor *const *x, uint32_t rows) {
    ds4_gpu_matvec_join_item items[4];
    const uint32_t wtype = n ? w[0]->type : 0u;
    const uint32_t join_max = g->rows_exact ? 16u : 8u;
    bool join = rows >= 1u && rows <= join_max && n >= 2u && n <= 4u &&
                (wtype == DS4_TENSOR_Q8_0 || (rows >= 2u && wtype == DS4_TENSOR_Q4_K));
    for (uint32_t i = 0; join && i < n; i++) {
        join = w[i]->type == wtype && w[i]->dim[0] == w[0]->dim[0];
        items[i] = (ds4_gpu_matvec_join_item){out[i], w[i]->abs_offset, wtype, w[i]->dim[1], x[i]};
    }
    if (join && rows == 1u && ds4_gpu_matmul_join_decode_takes(items, (int)n, w[0]->dim[0]))
        return ds4_gpu_matmul_join_decode_tensor(items, (int)n, m->map, m->size, w[0]->dim[0], x[0]) != 0;
    if (join && rows >= 2u && ds4_gpu_matmul_join_rows_takes(items, (int)n, w[0]->dim[0], rows))
        return ds4_gpu_matmul_join_rows_tensor(items, (int)n, m->map, m->size, w[0]->dim[0], x[0], rows) != 0;
    if (join && rows > 8u && wtype == DS4_TENSOR_Q4_K &&
        ds4_gpu_matmul_join_rows_takes(items, (int)n, w[0]->dim[0], 8u)) {
        const uint64_t in_dim = w[0]->dim[0];
        for (uint32_t r0 = 0; r0 < rows; r0 += 8u) {
            const uint32_t cn = rows - r0 < 8u ? rows - r0 : 8u;
            ds4_gpu_tensor *ov[4] = {0}, *xv[4] = {0};
            ds4_gpu_matvec_join_item sub[4];
            bool ok = true;
            for (uint32_t i = 0; ok && i < n; i++) {
                ov[i] = ds4_gpu_tensor_view(out[i], (uint64_t)r0 * w[i]->dim[1] * sizeof(float),
                                            (uint64_t)cn * w[i]->dim[1] * sizeof(float));
                xv[i] = ds4_gpu_tensor_view(x[i], (uint64_t)r0 * in_dim * sizeof(float),
                                            (uint64_t)cn * in_dim * sizeof(float));
                ok = ov[i] != NULL && xv[i] != NULL;
                sub[i] = (ds4_gpu_matvec_join_item){ov[i], w[i]->abs_offset, wtype, w[i]->dim[1], xv[i]};
            }
            if (ok) {
                if (cn == 1u) {
                    if (ds4_gpu_matmul_join_decode_takes(sub, (int)n, in_dim)) {
                        ok = ds4_gpu_matmul_join_decode_tensor(sub, (int)n, m->map, m->size, in_dim, xv[0]) != 0;
                    } else {
                        for (uint32_t i = 0; ok && i < n; i++)
                            ok = hy4_dense(g, ov[i], m, w[i], xv[i], 1u);
                    }
                } else if (ds4_gpu_matmul_join_rows_takes(sub, (int)n, in_dim, cn)) {
                    ok = ds4_gpu_matmul_join_rows_tensor(sub, (int)n, m->map, m->size, in_dim, xv[0], cn) != 0;
                } else {
                    for (uint32_t i = 0; ok && i < n; i++)
                        ok = hy4_dense(g, ov[i], m, w[i], xv[i], cn);
                }
            }
            for (uint32_t i = 0; i < n; i++) {
                ds4_gpu_tensor_free(xv[i]);
                ds4_gpu_tensor_free(ov[i]);
            }
            if (!ok) return false;
        }
        return true;
    }
    const int cg = (rows <= 8u && n > 1u) ? ds4_gpu_concurrent_group_begin() : 0;
    bool same_x = !g->rows_exact && rows > 8u && n > 1u && x[0] != NULL;
    for (uint32_t i = 1; same_x && i < n; i++) same_x = x[i] == x[0];
    if (same_x) ds4_gpu_core_mm_same_input(1);
    bool ok = true;
    for (uint32_t i = 0; ok && i < n; i++)
        ok = hy4_dense(g, out[i], m, w[i], x[i], rows);
    if (same_x) ds4_gpu_core_mm_same_input(0);
    ds4_gpu_concurrent_group_end(cg);
    return ok;
}

static bool hy4_dense_join(const struct ds4_hy4_graph *g, const ds4_model *m, uint32_t n, ds4_gpu_tensor *const *out,
                           const ds4_tensor *const *w, const ds4_gpu_tensor *x, uint32_t rows) {
    const ds4_gpu_tensor *const xs[4] = {x, x, x, x};
    return hy4_dense_join_each(g, m, n, out, w, xs, rows);
}

static bool hy4_dense_swiglu(const struct ds4_hy4_graph *g, const ds4_model *m, const ds4_tensor *wg,
                             const ds4_tensor *wu, const ds4_gpu_tensor *x, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
                             ds4_gpu_tensor *mid, uint32_t width, uint32_t rows) {
    if (rows == 1u && wg->type == DS4_TENSOR_Q8_0 && wu->type == DS4_TENSOR_Q8_0 && wg->dim[0] == wu->dim[0] &&
        wg->dim[0] > 256u && wg->dim[1] == width && wu->dim[1] == width && width <= 65536u)
        return ds4_gpu_shared_mid_swiglu_q8_0_tensor(mid, m->map, m->size, wg->abs_offset, wu->abs_offset,
                                                     wg->dim[0], width, x, 0.0f) != 0;
    ds4_gpu_tensor *const outs[2] = {gate, up};
    const ds4_tensor *const ws[2] = {wg, wu};
    return hy4_dense_join(g, m, 2u, outs, ws, x, rows) &&
           ds4_gpu_swiglu_tensor(mid, gate, up, rows * width, 0.0f, 1.0f) != 0;
}

static bool hy4_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_model *m,
                     const ds4_tensor *weight, uint32_t width, uint32_t rows) {
    return ds4_gpu_rms_norm_weight_rows_tensor(out, x, m->map, m->size, weight->abs_offset,
                                               width, rows, g_ds4_shape.rms_eps) != 0;
}

static bool hy4_hc_pre(struct ds4_hy4_graph *g, const ds4_model *m,
                       const ds4_layer_weights *l, bool ffn, uint32_t rows) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
    const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
    if (!ds4_gpu_rms_norm_plain_rows_tensor(g->flat, g->x, HY4_N_HC * HY4_N_EMBD, rows,
                                            g_ds4_shape.rms_eps)) return false;
    if (!hy4_dense(g, g->router, m, fn, g->flat, rows)) return false;
    return ds4_gpu_hy4_hc_pre_tensor(g->split, g->router, m->map, m->size,
                                     scale->abs_offset, base->abs_offset,
                                     HY4_N_EMBD, HY4_N_HC, rows) != 0;
}

static bool hy4_hc_read(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_tensor *norm, uint32_t rows) {
    return ds4_gpu_hy4_hc_read_norm_tensor(g->pre, g->normed, g->x, g->split, m->map, m->size, norm->abs_offset,
                                           HY4_N_EMBD, HY4_N_HC, rows, g_ds4_shape.rms_eps) != 0;
}

static const ds4_tensor *hy4_hc_mix_fn(const ds4_layer_weights *l, bool ffn) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    return hy4_hc_fused() && fn && fn->type == DS4_TENSOR_F32 && fn->dim[0] == HY4_N_HC * HY4_N_EMBD &&
           fn->dim[1] == 2u * HY4_N_HC ? fn : NULL;
}

static bool hy4_hc_read_in(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l, bool ffn,
                           uint32_t rows) {
    const ds4_tensor *fn = hy4_hc_mix_fn(l, ffn);
    const ds4_tensor *norm = ffn ? l->ffn_norm : l->attn_norm;
    const bool mixed = fn && g->seam_fn == fn, read = fn && g->seam_read == fn;
    g->seam_fn = NULL;
    g->seam_read = NULL;
    if (read) return true;
    if (fn) {
        const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
        const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
        if (mixed)
            return ds4_gpu_hy4_hc_read_mixed_tensor(g->split, g->pre, g->normed, g->flat, g->x, m->map, m->size,
                                                    fn->abs_offset, scale->abs_offset, base->abs_offset,
                                                    norm->abs_offset, HY4_N_EMBD, HY4_N_HC, rows,
                                                    g_ds4_shape.rms_eps) != 0;
        return ds4_gpu_hy4_hc_pre_read_tensor(g->split, g->pre, g->normed, g->flat, g->x, m->map, m->size,
                                              fn->abs_offset, scale->abs_offset, base->abs_offset,
                                              norm->abs_offset, HY4_N_EMBD, HY4_N_HC, rows,
                                              g_ds4_shape.rms_eps) != 0;
    }
    return hy4_hc_pre(g, m, l, ffn, rows) && hy4_hc_read(g, m, norm, rows);
}

static uint8_t g_hy4_eng_mask[4096];

static bool hy4_engram_decode_block(const uint8_t *raw, float *out, const void *ctx);
static uint32_t g_hy4_eng_ids[HY4_N_ENGRAM_TABLES * 4096u * HY4_N_PLE_COLS];
static float g_hy4_eng_valid[HY4_N_ENGRAM_TABLES * 4096u * HY4_N_PLE_COLS];
static float g_hy4_eng_any[HY4_N_ENGRAM_TABLES * 4096u];

static bool hy4_engram_ids_build(struct ds4_hy4_graph *g, const int *tokens, uint32_t pos0, uint32_t rows, uint32_t at,
                                 int32_t *tail) {
    if (at > 4096u || (at && rows > 4096u - at)) return false;
    for (uint32_t r0 = 0; r0 < rows; r0 += 4096u) {
        const uint32_t n = rows - r0 < 4096u ? rows - r0 : 4096u;
        for (uint32_t r = 0; r < n; r++) {
            const int t = tokens[r0 + r];
            const bool live = !ds4_vision_span_at(g->vis_spans, g->vis_span_count, pos0 + r0 + r) && t >= 0 &&
                              (uint32_t)t < g_hy4_token_map_n;
            g_hy4_eng_mask[r] = live;
            for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
                float *valid = g_hy4_eng_valid + ((size_t)e * 4096u + at + r) * HY4_N_PLE_COLS;
                for (uint32_t c = 0; c < HY4_N_PLE_COLS; c++) valid[c] = live ? 1.0f : 0.0f;
                g_hy4_eng_any[(size_t)e * 4096u + at + r] = live ? 1.0f : 0.0f;
            }
        }
        if (!ds4_engram_hash(&g_hy4_engram_shape, tail, HY4_N_PLE_NGRAM - 1u, tokens + r0, g_hy4_eng_mask, n,
                             g_hy4_eng_ids + (size_t)at * HY4_N_PLE_COLS))
            return false;
    }
    return true;
}

static bool hy4_positions(struct ds4_hy4_graph *g, const struct ds4_hy4_graph *dst, uint32_t at,
                          uint32_t pos0, uint32_t rows) {
    if (!rows || at > dst->cap || rows > dst->cap - at || rows > UINT32_MAX - pos0) return false;
    if (pos0 == 0) {
        g->pos_delta = 0;
        g->mrope = false;
    }
    g->rope_pos0 = (uint32_t)((int64_t)pos0 + g->pos_delta);
    g->chunk_mrope = false;
    for (uint32_t r = 0; r < rows && !g->chunk_mrope; r++)
        g->chunk_mrope = ds4_vision_span_at(g->vis_spans, g->vis_span_count, pos0 + r) != NULL;
    if (!g->chunk_mrope && !g->mrope) {
        const uint32_t open = (uint32_t)((int64_t)((pos0 + rows - 1u) / HY4_POOL_RATIO * HY4_POOL_RATIO) + g->pos_delta);
        g->open_pos3[0] = g->open_pos3[1] = g->open_pos3[2] = open;
        return true;
    }
    uint32_t *p3 = malloc((size_t)rows * 3u * sizeof(uint32_t));
    uint32_t *pools = malloc(((size_t)rows / HY4_POOL_RATIO + 2u) * 3u * sizeof(uint32_t));
    if (!p3 || !pools) {
        free(p3);
        free(pools);
        return false;
    }
    uint32_t n_pools = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t p = pos0 + r;
        uint32_t *at = p3 + 3u * r;
        ds4_vision_mrope_pos(g->vis_spans, g->vis_span_count, p, &g->pos_delta, at);
        if (p % HY4_POOL_RATIO == 0) memcpy(g->open_pos3, at, sizeof(g->open_pos3));
        if ((p + 1u) % HY4_POOL_RATIO == 0) memcpy(pools + 3u * n_pools++, g->open_pos3, sizeof(g->open_pos3));
    }
    g->mrope = g->mrope || g->chunk_mrope;
    const uint64_t slot = (uint64_t)at * 3u * sizeof(uint32_t);
    bool ok = (!g->chunk_mrope || ds4_gpu_tensor_write(dst->pos3, slot, p3, (uint64_t)rows * 3u * sizeof(uint32_t)) != 0) &&
              (!n_pools || ds4_gpu_tensor_write(dst->pool_pos3, slot, pools,
                                               (uint64_t)n_pools * 3u * sizeof(uint32_t)) != 0);
    free(p3);
    free(pools);
    return ok;
}

static uint32_t hy4_engram_owned(const struct ds4_hy4_graph *g, uint32_t *mods) {
    uint32_t n_mod = 0;
    for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++)
        if (g->eng_ids[e]) mods[n_mod++] = e;
    return n_mod;
}

static bool hy4_engram_source(const struct ds4_hy4_graph *g, const ds4_model *m, ds4_disk_rows_source *src) {
    ds4_disk_rows_client *leader = ds4_disk_rows_leader();
    if (!g->eng_table_rows || (!leader && (m->ngram_fd < 0 || ds4_disk_rows_tables_remote()))) {
        errno = EINVAL;
        return false;
    }
    *src = (ds4_disk_rows_source){
        .table = {m->ngram_fd, g->eng_table_offset, (uint32_t)g->eng_table_rows, HY4_N_PLE_HEAD_DIM},
        .map = leader || !m->ngram_map ? NULL : m->ngram_map + m->ngram_map_delta,
        .remote = leader, .remote_table = 0,
        .out_width = HY4_N_PLE_HEAD_DIM, .decode = hy4_engram_decode_block,
    };
    return true;
}

static void hy4_engram_gather(const uint32_t *mods, uint32_t n_mod, uint32_t rows, uint32_t *ids) {
    const uint64_t per = (uint64_t)rows * HY4_N_PLE_COLS;
    for (uint32_t k = 0; k < n_mod; k++)
        memcpy(ids + k * per, g_hy4_eng_ids + (size_t)mods[k] * 4096u * HY4_N_PLE_COLS, (size_t)per * sizeof(uint32_t));
}

enum {
    HY4_ENG_CACHE_SETS = 32768u,
    HY4_ENG_CACHE_WAYS = 4u,
    HY4_ENG_CACHE_ROWS = HY4_ENG_CACHE_SETS * HY4_ENG_CACHE_WAYS,
};

struct hy4_engram_cache {
    pthread_mutex_t mu;
    int fd;
    uint64_t offset;
    uint32_t n_rows;
    uint32_t tags[HY4_ENG_CACHE_SETS][HY4_ENG_CACHE_WAYS];
    uint8_t clock[HY4_ENG_CACHE_SETS];
    _Float16 data[(size_t)HY4_ENG_CACHE_ROWS * HY4_N_PLE_HEAD_DIM];
};

static struct hy4_engram_cache *hy4_engram_cache_alloc(int fd, uint64_t offset, uint32_t n_rows) {
    struct hy4_engram_cache *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }
    c->fd = fd;
    c->offset = offset;
    c->n_rows = n_rows;
    memset(c->tags, 0xFF, sizeof(c->tags));
    return c;
}

static void hy4_engram_cache_free(struct hy4_engram_cache *c) {
    if (!c) return;
    pthread_mutex_destroy(&c->mu);
    free(c);
}

static inline uint32_t hy4_engram_cache_set(uint32_t id) {
    return ((id * 2654435761u) >> 17) & (HY4_ENG_CACHE_SETS - 1u);
}

static bool hy4_engram_rows_read(struct hy4_engram_cache *cache, const ds4_disk_rows_source *src,
                                 const uint32_t *ids, size_t n_ids, float *out) {
    if (!n_ids) return true;
    if (!cache || src->remote || src->map || src->table.fd != cache->fd ||
        src->table.offset != cache->offset || src->table.rows != cache->n_rows)
        return ds4_disk_rows_read(src, ids, n_ids, out, 16, 8);
    uint8_t stack_hit[512];
    uint8_t *hit = n_ids <= sizeof(stack_hit) ? stack_hit : malloc(n_ids);
    if (!hit) return ds4_disk_rows_read(src, ids, n_ids, out, 16, 8);
    size_t n_miss = 0;
    pthread_mutex_lock(&cache->mu);
    for (size_t i = 0; i < n_ids; i++) {
        const uint32_t id = ids[i];
        uint8_t found = 0;
        if (id < cache->n_rows && id != UINT32_MAX) {
            const uint32_t set = hy4_engram_cache_set(id);
            for (uint32_t w = 0; w < HY4_ENG_CACHE_WAYS; w++) {
                if (cache->tags[set][w] == id) {
                    const _Float16 *row = cache->data + ((size_t)set * HY4_ENG_CACHE_WAYS + w) * HY4_N_PLE_HEAD_DIM;
                    float *dst = out + i * HY4_N_PLE_HEAD_DIM;
                    for (uint32_t d = 0; d < HY4_N_PLE_HEAD_DIM; d++) dst[d] = (float)row[d];
                    found = 1;
                    break;
                }
            }
        }
        hit[i] = found;
        if (!found) n_miss++;
    }
    pthread_mutex_unlock(&cache->mu);
    if (!n_miss) {
        if (hit != stack_hit) free(hit);
        return true;
    }
    size_t ht_cap = 16;
    while (ht_cap < n_miss * 2u) ht_cap <<= 1;
    uint32_t *u_ids = malloc(n_miss * sizeof(*u_ids));
    size_t *miss_pos = malloc(n_miss * sizeof(*miss_pos));
    uint32_t *miss_u = malloc(n_miss * sizeof(*miss_u));
    uint32_t *ht_key = malloc(ht_cap * sizeof(*ht_key));
    uint32_t *ht_val = malloc(ht_cap * sizeof(*ht_val));
    if (!u_ids || !miss_pos || !miss_u || !ht_key || !ht_val) {
        free(u_ids); free(miss_pos); free(miss_u); free(ht_key); free(ht_val);
        if (hit != stack_hit) free(hit);
        return ds4_disk_rows_read(src, ids, n_ids, out, 16, 8);
    }
    memset(ht_val, 0xFF, ht_cap * sizeof(*ht_val));
    const size_t ht_mask = ht_cap - 1u;
    size_t m_idx = 0, n_uniq = 0;
    for (size_t i = 0; i < n_ids; i++) {
        if (hit[i]) continue;
        const uint32_t id = ids[i];
        size_t slot = ((size_t)(id * 2654435761u)) & ht_mask;
        uint32_t u = UINT32_MAX;
        while (ht_val[slot] != UINT32_MAX) {
            if (ht_key[slot] == id) {
                u = ht_val[slot];
                break;
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (u == UINT32_MAX) {
            u = (uint32_t)n_uniq++;
            u_ids[u] = id;
            ht_key[slot] = id;
            ht_val[slot] = u;
        }
        miss_pos[m_idx] = i;
        miss_u[m_idx] = u;
        m_idx++;
    }
    free(ht_key);
    free(ht_val);
    if (hit != stack_hit) free(hit);
    float *u_rows = malloc(n_uniq * HY4_N_PLE_HEAD_DIM * sizeof(*u_rows));
    if (!u_rows) {
        free(u_ids); free(miss_pos); free(miss_u);
        return ds4_disk_rows_read(src, ids, n_ids, out, 16, 8);
    }
    const bool ok = ds4_disk_rows_read(src, u_ids, n_uniq, u_rows, 16, 8);
    const int saved_errno = errno;
    if (ok) {
        for (size_t m = 0; m < n_miss; m++) {
            memcpy(out + miss_pos[m] * HY4_N_PLE_HEAD_DIM,
                   u_rows + (size_t)miss_u[m] * HY4_N_PLE_HEAD_DIM,
                   HY4_N_PLE_HEAD_DIM * sizeof(float));
        }
        pthread_mutex_lock(&cache->mu);
        for (size_t u = 0; u < n_uniq; u++) {
            const uint32_t id = u_ids[u];
            if (id >= cache->n_rows || id == UINT32_MAX) continue;
            const uint32_t set = hy4_engram_cache_set(id);
            bool present = false;
            for (uint32_t w = 0; w < HY4_ENG_CACHE_WAYS; w++) {
                if (cache->tags[set][w] == id) {
                    present = true;
                    break;
                }
            }
            if (present) continue;
            const uint32_t way = (cache->clock[set]++) & (HY4_ENG_CACHE_WAYS - 1u);
            cache->tags[set][way] = id;
            _Float16 *dst_h = cache->data + ((size_t)set * HY4_ENG_CACHE_WAYS + way) * HY4_N_PLE_HEAD_DIM;
            const float *src_f = u_rows + u * HY4_N_PLE_HEAD_DIM;
            for (uint32_t d = 0; d < HY4_N_PLE_HEAD_DIM; d++) dst_h[d] = (_Float16)src_f[d];
        }
        pthread_mutex_unlock(&cache->mu);
    }
    free(u_rows);
    free(u_ids);
    free(miss_pos);
    free(miss_u);
    errno = saved_errno;
    return ok;
}

static bool hy4_engram_ahead_read(ds4_rows_ahead *ahead, void *context) {
    hy4_engram_ahead_job *job = context;
    if (ds4_rows_ahead_cancelled(ahead) || !hy4_engram_rows_read(job->cache, &job->src, job->ids, job->n_ids, job->rows))
        return false;
    ds4_rows_ahead_publish(ahead, ahead->count);
    return true;
}

static void hy4_engram_read_ahead(struct ds4_hy4_graph *g, const ds4_model *m, uint32_t pos0,
                                  const int *tokens, uint32_t rows, uint32_t next_rows) {
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    ds4_disk_rows_source src;
    if (!n_mod || next_rows > 4096u || !hy4_engram_source(g, m, &src)) return;
    struct hy4_engram_ahead *a = g->eng_ahead;
    if (!a) {
        if (!(a = g->eng_ahead = calloc(1, sizeof(*a)))) return;
        ds4_rows_ahead_pair_bind(&a->pair, &a->jobs[0].ahead, &a->jobs[1].ahead);
    }
    const unsigned j = ds4_rows_ahead_pair_claim(&a->pair, pos0);
    hy4_engram_ahead_job *job = &a->jobs[j];
    const size_t n_ids = (size_t)n_mod * next_rows * HY4_N_PLE_COLS;
    if (job->cap < n_ids) {
        uint32_t *ids = realloc(job->ids, n_ids * sizeof(*ids));
        if (ids) job->ids = ids;
        float *out = realloc(job->rows, n_ids * HY4_N_PLE_HEAD_DIM * sizeof(*out));
        if (out) job->rows = out;
        if (!ids || !out) return;
        job->cap = n_ids;
    }
    int32_t tail[HY4_N_PLE_NGRAM - 1];
    if (pos0 == 0)
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) tail[i] = DS4_ENGRAM_DEAD;
    else
        memcpy(tail, g->eng_tail, sizeof(tail));
    if (!hy4_engram_ids_build(g, tokens, pos0, rows, 0, tail) ||
        !hy4_engram_ids_build(g, tokens + rows, pos0 + rows, next_rows, 0, tail))
        return;
    hy4_engram_gather(mods, n_mod, next_rows, job->ids);
    job->src = src;
    job->cache = g->eng_cache;
    job->n_ids = n_ids;
    ds4_rows_ahead_pair_arm(&a->pair, j, pos0 + rows,
                            ds4_rows_ahead_start(&job->ahead, next_rows, hy4_engram_ahead_read, job));
}

static const float *hy4_engram_ahead_take(struct ds4_hy4_graph *g, uint32_t pos0, const uint32_t *ids, size_t n_ids) {
    struct hy4_engram_ahead *a = g->eng_ahead;
    const unsigned taken = a ? ds4_rows_ahead_pair_take(&a->pair, pos0) : 0u;
    const float *rows = NULL;
    for (unsigned j = 0; j < 2; j++) {
        if (!(taken & (1u << j))) continue;
        hy4_engram_ahead_job *job = &a->jobs[j];
        if (!rows && job->n_ids == n_ids && !memcmp(job->ids, ids, n_ids * sizeof(*ids)) &&
            ds4_rows_ahead_join(&job->ahead, false))
            rows = job->rows;
        else
            ds4_rows_ahead_join(&job->ahead, true);
    }
    return rows;
}

static bool hy4_engram_stage(struct ds4_hy4_graph *g, const ds4_model *m, uint32_t pos0, uint32_t rows) {
    const uint32_t cols = HY4_N_PLE_COLS, dim = HY4_N_PLE_HEAD_DIM;
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    if (!n_mod) return true;
    ds4_disk_rows_source src;
    if (rows > 4096u || !hy4_engram_source(g, m, &src)) return false;
    const uint64_t per = (uint64_t)rows * cols;
    uint32_t *ids = malloc((size_t)(n_mod * per) * sizeof(uint32_t));
    bool ok = ids != NULL;
    if (ok) hy4_engram_gather(mods, n_mod, rows, ids);
    for (uint32_t k = 0; ok && k < n_mod; k++) {
        const uint32_t e = mods[k];
        ok = ds4_gpu_tensor_write(g->eng_ids[e], 0, ids + k * per, per * sizeof(uint32_t)) != 0 &&
             ds4_gpu_tensor_write(g->eng_valid[e], 0, g_hy4_eng_valid + (size_t)e * 4096u * cols,
                                  per * sizeof(float)) != 0 &&
             ds4_gpu_tensor_write(g->eng_any[e], 0, g_hy4_eng_any + (size_t)e * 4096u,
                                  (uint64_t)rows * sizeof(float)) != 0;
    }
    const float *out = ok ? hy4_engram_ahead_take(g, pos0, ids, (size_t)(n_mod * per)) : NULL;
    float *read = NULL;
    if (ok && !out) {
        read = malloc((size_t)(n_mod * per * dim) * sizeof(float));
        ok = read && hy4_engram_rows_read(g->eng_cache, &src, ids, (size_t)(n_mod * per), read);
        if (read && !ok) {
            const int saved_errno = errno;
            fprintf(stderr, "ds4: HY4-Flash Engram rows: %s\n", strerror(saved_errno));
            errno = saved_errno;
        }
        out = read;
    }
    for (uint32_t k = 0; ok && k < n_mod; k++)
        ok = ds4_gpu_tensor_write(g->eng_val[mods[k]], 0, out + k * per * dim, per * dim * sizeof(float)) != 0;
    free(ids);
    free(read);
    return ok;
}

static int g_hy4_engram_early = -1;

static bool hy4_engram_early(void) {
    if (g_hy4_engram_early < 0) g_hy4_engram_early = ds4_env_flag("DS4_HY4_ENGRAM_EARLY", true);
    return g_hy4_engram_early != 0;
}

static bool hy4_engram_ahead_pending(const struct ds4_hy4_graph *g, uint32_t pos0) {
    const struct hy4_engram_ahead *a = g->eng_ahead;
    for (unsigned j = 0; a && j < 2; j++)
        if (a->pair.live[j] && a->pair.pos[j] == pos0) return true;
    return false;
}

static bool hy4_engram_early_start(struct ds4_hy4_graph *g, const ds4_model *m, uint32_t rows) {
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    ds4_disk_rows_source src;
    if (!n_mod) return true;
    if (rows > 4096u || !hy4_engram_source(g, m, &src)) return false;
    if (!g->eng_early && !(g->eng_early = calloc(1, sizeof(*g->eng_early)))) return false;
    struct hy4_engram_early *x = g->eng_early;
    hy4_engram_early_drop(x);
    const size_t n_ids = (size_t)rows * HY4_N_PLE_COLS;
    for (uint32_t k = 0; k < n_mod; k++) {
        hy4_engram_ahead_job *job = &x->jobs[mods[k]];
        if (job->cap < n_ids) {
            uint32_t *ids = realloc(job->ids, n_ids * sizeof(*ids));
            if (ids) job->ids = ids;
            float *out = realloc(job->rows, n_ids * HY4_N_PLE_HEAD_DIM * sizeof(*out));
            if (out) job->rows = out;
            if (!ids || !out) return false;
            job->cap = n_ids;
        }
        hy4_engram_gather(&mods[k], 1, rows, job->ids);
        job->src = src;
        job->cache = g->eng_cache;
        job->n_ids = n_ids;
        x->mods[k] = mods[k];
    }
    x->n_mod = n_mod;
    x->next_k = 1u;
    x->armed[mods[0]] = ds4_rows_ahead_start(&x->jobs[mods[0]].ahead, rows, hy4_engram_ahead_read, &x->jobs[mods[0]]);
    return true;
}

static bool hy4_engram_early_take(struct ds4_hy4_graph *g, const ds4_model *m, uint32_t e, uint32_t rows) {
    struct hy4_engram_early *x = g->eng_early;
    if (!x || e >= HY4_N_ENGRAM_TABLES || !g->eng_ids[e]) return false;
    const uint32_t cols = HY4_N_PLE_COLS, dim = HY4_N_PLE_HEAD_DIM;
    const uint64_t per = (uint64_t)rows * cols;
    hy4_engram_ahead_job *job = &x->jobs[e];
    if (job->n_ids != per) return false;
    const bool read = x->armed[e] && ds4_rows_ahead_join(&job->ahead, false);
    x->armed[e] = false;
    bool ok = ds4_gpu_tensor_write(g->eng_ids[e], 0, job->ids, per * sizeof(uint32_t)) != 0 &&
              ds4_gpu_tensor_write(g->eng_valid[e], 0, g_hy4_eng_valid + (size_t)e * 4096u * cols,
                                   per * sizeof(float)) != 0 &&
              ds4_gpu_tensor_write(g->eng_any[e], 0, g_hy4_eng_any + (size_t)e * 4096u,
                                   (uint64_t)rows * sizeof(float)) != 0;
    if (ok && !read) {
        ds4_disk_rows_source src;
        ok = hy4_engram_source(g, m, &src) &&
             hy4_engram_rows_read(g->eng_cache, &src, job->ids, (size_t)per, job->rows);
        if (!ok) {
            const int saved_errno = errno;
            fprintf(stderr, "ds4: HY4-Flash Engram rows: %s\n", strerror(saved_errno));
            errno = saved_errno;
        }
    }
    if (ok) {
        while (x->next_k < x->n_mod) {
            const uint32_t next_e = x->mods[x->next_k++];
            if (next_e == e || x->armed[next_e]) continue;
            hy4_engram_ahead_job *njob = &x->jobs[next_e];
            if (njob->n_ids == per)
                x->armed[next_e] = ds4_rows_ahead_start(&njob->ahead, rows, hy4_engram_ahead_read, njob);
            break;
        }
    }
    return ok && ds4_gpu_tensor_write(g->eng_val[e], 0, job->rows, per * dim * sizeof(float)) != 0;
}

static bool hy4_range_has_engram(uint32_t layer_start, uint32_t layer_end) {
    for (uint32_t il = layer_start; il <= layer_end && il < DS4_N_LAYER; il++)
        if (ds4_hy4_layer_has_engram(il)) return true;
    return false;
}

static int g_hy4_engram_gpu = -1;
static const uint8_t *g_hy4_engram_kept_map, *g_hy4_engram_refused_map;
static uint64_t g_hy4_engram_kept_bytes, g_hy4_engram_refused_bytes;
static uint64_t g_hy4_engram_gpu_calls;

static void hy4_engram_gpu_reset(void) {
    g_hy4_engram_kept_map = NULL;
    g_hy4_engram_kept_bytes = 0u;
    g_hy4_engram_refused_map = NULL;
    g_hy4_engram_refused_bytes = 0u;
}

static int hy4_family_prepare(ds4_engine *e, const ds4_engine_options *opt, const ds4_family_load *load) {
    (void)e; (void)opt; (void)load;
    hy4_engram_gpu_reset();
    return 0;
}

static bool hy4_engram_gpu_on(void) {
    if (g_hy4_engram_gpu < 0) g_hy4_engram_gpu = ds4_env_flag("DS4_HY4_ENGRAM_GPU", true) ? 1 : 0;
    return g_hy4_engram_gpu != 0;
}

static uint64_t hy4_engram_map_bytes(const ds4_model *m) {
    return m && m->ngram_map ? m->ngram_map_bytes : 0u;
}

static bool hy4_engram_table_readable(const ds4_model *m) {
    const ds4_tensor *t = m ? m->ngram_tensor : NULL;
    const uint64_t page = (uint64_t)getpagesize();
    if (!t || !m->ngram_map || page == 0u ||
        ds4_disk_rows_leader() || ds4_disk_rows_tables_remote())
        return false;
    if (t->type != DS4_TENSOR_F8_E4M3 || t->dim[0] != HY4_N_PLE_HEAD_DIM ||
        t->dim[1] == 0u || t->dim[1] > UINT32_MAX ||
        t->bytes != t->dim[1] * HY4_N_PLE_HEAD_DIM)
        return false;
    if (((uintptr_t)m->ngram_map & (uintptr_t)(page - 1u)) != 0 ||
        m->ngram_map_bytes == 0u || (m->ngram_map_bytes % page) != 0)
        return false;
    const uint64_t delta = (uint64_t)m->ngram_map_delta;
    return delta <= m->ngram_map_bytes && t->bytes <= m->ngram_map_bytes - delta;
}

static bool hy4_engram_gpu_engine_ok(const ds4_engine *e) {
    if (!e || !hy4_engram_gpu_on() || e->backend != DS4_BACKEND_METAL || e->ssd_streaming)
        return false;
    if ((g_hy4_tp_worker || e->tp.planned_worker || (e->tp.active && e->tp.rank != 0)) &&
        g_hy4_tp_arm == HY4_TP_EXPERTS)
        return false;
    uint32_t ls = e->weights.bound_layer_start;
    uint32_t le = e->weights.bound_layer_end;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) {
        ls = e->distributed.layers.start;
        le = e->distributed.layers.end;
    }
    if (!hy4_range_has_engram(ls, le)) return false;
    return hy4_engram_table_readable(&e->model) && ds4_gpu_model_residency_planned();
}

static uint64_t hy4_family_gpu_table_bytes(const ds4_engine *e) {
    return hy4_engram_gpu_engine_ok(e) ? hy4_engram_map_bytes(&e->model) : 0u;
}

static bool hy4_engram_gpu_table_ready(const ds4_engine *e) {
    const ds4_model *m = e ? &e->model : NULL;
    return e && !e->gpu_table_refused && !e->ssd_streaming && hy4_engram_table_readable(m) &&
           g_hy4_engram_kept_map == m->ngram_map && g_hy4_engram_kept_bytes == m->ngram_map_bytes;
}

static bool hy4_engram_gpu_table(const ds4_engine *e) {
    const ds4_model *m = e ? &e->model : NULL;
    if (!e || e->gpu_table_refused || e->ssd_streaming || !hy4_engram_table_readable(m)) return false;
    const ds4_tensor *t = m->ngram_tensor;
    if (g_hy4_engram_kept_map == m->ngram_map && g_hy4_engram_kept_bytes == m->ngram_map_bytes) return true;
    if (g_hy4_engram_refused_map == m->ngram_map && g_hy4_engram_refused_bytes == m->ngram_map_bytes) return false;
    const double t0 = now_sec();
    uint64_t resident = 0, limit = 0;
    const int kept = ds4_gpu_keep_weight_map_resident(m->ngram_map, m->ngram_map_bytes,
                                                      e->launch_session_bytes, &resident, &limit);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr, "ds4: HY4-Flash Engram table: %.1f GiB %s, %.1f GiB resident with it and the launch's sessions "
            "against %.1f GiB the GPU may hold (the working set less 2 GiB, or the memory ceiling) (%.1f ms)\n",
            (double)t->bytes / gib,
            kept == DS4_GPU_KEEP_RESIDENT ? "mapped for the GPU and kept resident"
            : kept == DS4_GPU_KEEP_TOO_BIG ? "not mapped for the GPU: it would pass what the GPU may hold"
            : kept == DS4_GPU_KEEP_NO_SET ? "not mapped for the GPU: this process keeps no weights residency set"
                                          : "not mapped for the GPU: Metal made no view of it",
            (double)resident / gib, (double)limit / gib, 1e3 * (now_sec() - t0));
    if (kept == DS4_GPU_KEEP_RESIDENT) {
        g_hy4_engram_kept_map = m->ngram_map;
        g_hy4_engram_kept_bytes = m->ngram_map_bytes;
    } else {
        g_hy4_engram_refused_map = m->ngram_map;
        g_hy4_engram_refused_bytes = m->ngram_map_bytes;
    }
    return kept == DS4_GPU_KEEP_RESIDENT;
}

static bool hy4_engram_gpu_wanted(const ds4_engine *e, const struct ds4_hy4_graph *g) {
    if (!e || !g || !g->emb || g->tp_experts_only) return false;
    if (!hy4_engram_gpu_on() || e->backend != DS4_BACKEND_METAL) return false;
    if (!e->model.ngram_tensor || g->eng_table_rows != e->model.ngram_tensor->dim[1]) return false;
    return hy4_engram_gpu_table_ready(e);
}

static bool hy4_family_tp_auto_leader_tables(const ds4_engine *e, bool is_worker) {
    if (!e || e->backend != DS4_BACKEND_METAL || e->ssd_streaming) return false;
    const ds4_model *m = &e->model;
    if (!m->ngram_tensor) return false;
    if (hy4_engram_gpu_on() && hy4_engram_gpu_engine_ok(e)) (void)hy4_engram_gpu_table(e);
    if (!is_worker) return hy4_engram_gpu_table_ready(e) || m->ngram_map != NULL;
    return !hy4_engram_gpu_table_ready(e);
}

static bool hy4_engram_stage_gpu_inputs(struct ds4_hy4_graph *g, uint32_t rows) {
    const uint32_t cols = HY4_N_PLE_COLS;
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    if (!n_mod) return true;
    const uint64_t per = (uint64_t)rows * cols;
    bool ok = true;
    for (uint32_t k = 0; ok && k < n_mod; k++) {
        const uint32_t e = mods[k];
        if (!g->eng_ids[e] || !g->eng_valid[e] || !g->eng_any[e] || !g->eng_val[e]) return false;
        ok = ds4_gpu_tensor_write(g->eng_ids[e], 0, g_hy4_eng_ids + (size_t)e * 4096u * cols,
                                  per * sizeof(uint32_t)) != 0 &&
             ds4_gpu_tensor_write(g->eng_valid[e], 0, g_hy4_eng_valid + (size_t)e * 4096u * cols,
                                  per * sizeof(float)) != 0 &&
             ds4_gpu_tensor_write(g->eng_any[e], 0, g_hy4_eng_any + (size_t)e * 4096u,
                                  (uint64_t)rows * sizeof(float)) != 0;
    }
    return ok;
}

static bool hy4_engram_stage_gpu(struct ds4_hy4_graph *g, const ds4_model *m, uint32_t rows) {
    const uint32_t cols = HY4_N_PLE_COLS, dim = HY4_N_PLE_HEAD_DIM;
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    if (!n_mod) return true;
    if (!g || !g->emb || rows == 0u || rows > 4096u || !hy4_engram_table_readable(m)) return false;
    if (!g->held_encode && !hy4_engram_stage_gpu_inputs(g, rows)) return false;
    const ds4_tensor *t = m->ngram_tensor;
    bool ok = true;
    for (uint32_t k = 0; ok && k < n_mod; k++) {
        const uint32_t e = mods[k];
        if (!g->eng_ids[e] || !g->eng_valid[e] || !g->eng_any[e] || !g->eng_val[e]) {
            ok = false;
            break;
        }
        ok = ds4_gpu_hy4_engram_gather_tensor(g->eng_val[e], g->emb, g->eng_ids[e],
                                              m->ngram_map, m->ngram_map_bytes, (uint64_t)m->ngram_map_delta,
                                              t->dim[1], cols, dim, rows, k == 0u) != 0;
    }
    if (ok) {
        g->eng_gpu_used = true;
        g_hy4_engram_gpu_calls++;
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: HY4-Flash gathers Engram rows on the GPU from the resident table "
                            "(DS4_HY4_ENGRAM_GPU=0 reads them on the host)\n");
        }
    }
    return ok;
}

static bool hy4_engram_gpu_ok(struct ds4_hy4_graph *g) {
    if (!g || !g->eng_gpu_used) return true;
    g->eng_gpu_used = false;
    if (!g->emb) return false;
    uint32_t bad = 0u;
    if (!ds4_gpu_tensor_read(g->emb, 0, &bad, sizeof(bad))) return false;
    if (bad != 0u) {
        errno = EDOM;
        fprintf(stderr, "ds4: HY4-Flash Engram rows: %s\n", strerror(EDOM));
        return false;
    }
    return true;
}

static bool hy4_tp_batch_rows(const struct ds4_hy4_graph *g, uint32_t T) {
    const uint64_t vec = (uint64_t)DS4_N_EMBD * sizeof(float);
    return T > 1u && g->tp_batch_out && g->tp_batch_in && ds4_tp_rows_take_flag_gate(T) &&
           (g_hy4_tp_arm != HY4_TP_EXPERTS || hy4_tp_xin_batch_fits(T, vec));
}

static ds4_gpu_tensor *hy4_tp_partial(const struct ds4_hy4_graph *g, uint32_t il, uint32_t gate, uint32_t T) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    return T == 1u ? g->tp_gate_out[slot] : hy4_tp_batch_rows(g, T) ? g->tp_batch_out[slot] : g->tp_bounce_out;
}

static bool hy4_tp_gate(struct ds4_hy4_graph *g, uint32_t il, uint32_t gate, uint32_t T,
                        ds4_gpu_tensor **mine, ds4_gpu_tensor **theirs) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    if (T == 1u) {
        if (!ds4_gpu_tp_gate_encode(il, gate)) return false;
        *mine = g->tp_gate_out[slot];
        *theirs = g->tp_gate_in[slot];
        return true;
    }
    if (hy4_tp_batch_rows(g, T)) {
        if (!ds4_gpu_tp_batch_gate_encode(il, gate, T)) return false;
        *mine = g->tp_batch_out[slot];
        *theirs = g->tp_batch_in[slot];
        return true;
    }
    const bool ffn = gate == DS4_TP_GATE_FFN;
    const uint64_t bytes = (uint64_t)T * (ffn ? ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP)
                                              : (uint64_t)HY4_N_EMBD * sizeof(float));
    if (T > g->cap ||
        !ds4_gpu_tp_big_gate_encode(il, T, g->tp_bounce_out, g->tp_bounce_in, bytes,
                                    DS4_TP_BIG_SHAPE_REDUCE | (ffn ? DS4_TP_BIG_SHAPE_HY4_EXACT : 0u))) return false;
    *mine = g->tp_bounce_out;
    *theirs = g->tp_bounce_in;
    return true;
}

static bool hy4_tp_attn_gate(struct ds4_hy4_graph *g, uint32_t il, uint32_t T) {
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (!hy4_tp_gate(g, il, DS4_TP_GATE_ATTN, T, &mine, &theirs)) return false;
    if (g->tp_world == 2u) return ds4_gpu_add_tensor(g->out_e, mine, theirs, T * HY4_N_EMBD) != 0;
    return ds4_tp_slot_copy(g->out_e, g->tp_rank == 0u ? mine : theirs, (uint64_t)T * HY4_N_EMBD * sizeof(float));
}

static bool hy4_tp_ffn_gate(struct ds4_hy4_graph *g, uint32_t il, uint32_t T) {
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (!hy4_tp_gate(g, il, DS4_TP_GATE_FFN, T, &mine, &theirs)) return false;
    const bool ok = g->tp_world == 2u
        ? ds4_gpu_core_moe_exact_add_compact_tensor(g->tp_sum, g->tp_rank == 0u ? mine : theirs,
                                                    g->tp_rank == 0u ? theirs : mine, T, HY4_N_FF_EXP) != 0
        : ds4_tp_slot_copy(g->tp_sum, g->tp_rank == 0u ? mine : theirs,
                           T * ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP));
    if (!ok || g->tp_experts_only) return ok;
    return ds4_gpu_core_moe_exact_to_f32_compact_tensor(g->moe, g->tp_sum, T, HY4_N_FF_EXP) != 0;
}

static bool hy4_tp_expert_servers(const struct ds4_hy4_graph *g) {
    return g->tp_world >= 2u && g_hy4_tp_arm == HY4_TP_EXPERTS;
}

typedef struct {
    ds4_gpu_tensor *lat, *sel, *wts;
    bool owned;
} hy4_xin;

static void hy4_xin_drop(hy4_xin *x) {
    if (x->owned) {
        if (x->lat) ds4_gpu_tensor_free(x->lat);
        if (x->sel) ds4_gpu_tensor_free(x->sel);
        if (x->wts) ds4_gpu_tensor_free(x->wts);
    }
    *x = (hy4_xin){0};
}

static ds4_gpu_tensor *hy4_tp_xin_base(const struct ds4_hy4_graph *g, uint32_t il, uint32_t T, bool theirs) {
    const uint32_t slot = hy4_tp_select_slot(il);
    if (T == 1u) return theirs ? g->tp_gate_in[slot] : g->tp_gate_out[slot];
    if (hy4_tp_batch_rows(g, T)) return theirs ? g->tp_batch_in[slot] : g->tp_batch_out[slot];
    return theirs ? g->tp_xin_in : g->tp_xin_out;
}

static uint64_t hy4_tp_xin_stride(const struct ds4_hy4_graph *g, uint32_t T) {
    return T > 1u && hy4_tp_batch_rows(g, T) ? (uint64_t)DS4_N_EMBD * sizeof(float) : 0u;
}

static bool hy4_xin_take(struct ds4_hy4_graph *g, uint32_t il, uint32_t T, bool theirs, hy4_xin *x) {
    if (!hy4_tp_expert_servers(g)) {
        *x = (hy4_xin){g->latent, g->selected, g->weights, false};
        return true;
    }
    if (T == 1u) {
        ds4_gpu_tensor **v = theirs ? g->tp_xin_theirs[il] : g->tp_xin_mine[il];
        *x = (hy4_xin){v[0], v[1], v[2], false};
        return v[0] && v[1] && v[2];
    }
    ds4_gpu_tensor *base = hy4_tp_xin_base(g, il, T, theirs);
    *x = (hy4_xin){
        ds4_gpu_tensor_view(base, hy4_xin_lat_off(T, hy4_tp_xin_stride(g, T)),
                            (uint64_t)T * HY4_N_FF_EXP * sizeof(float)),
        ds4_gpu_tensor_view(base, 0, hy4_xin_ids_bytes(T)),
        ds4_gpu_tensor_view(base, hy4_xin_wts_off(T), (uint64_t)T * HY4_N_EXPERT_USED * sizeof(float)),
        true,
    };
    if (x->lat && x->sel && x->wts) return true;
    hy4_xin_drop(x);
    return false;
}

static uint32_t hy4_tp_xin_rows(uint32_t T) {
    const uint64_t vec = (uint64_t)DS4_N_EMBD * sizeof(float);
    return (uint32_t)((hy4_xin_bytes(T, vec) + vec - 1u) / vec);
}

static bool hy4_tp_xin_gate(struct ds4_hy4_graph *g, uint32_t il, uint32_t T) {
    const uint32_t role = g->tp_rank == 0u ? DS4_TP_ROLE_SEND : DS4_TP_ROLE_RECV;
    if (T == 1u) return ds4_gpu_tp_gate_encode_role(il - 1u, DS4_TP_GATE_SELECT, role, il) != 0;
    if (hy4_tp_batch_rows(g, T)) {
        return ds4_gpu_tp_batch_gate_encode_role(il - 1u, DS4_TP_GATE_SELECT, hy4_tp_xin_rows(T), role, il) != 0;
    }
    return T <= g->cap &&
           ds4_gpu_tp_big_gate_encode(il - 1u, T, g->tp_xin_out, g->tp_xin_in, hy4_xin_bytes(T, 0),
                                      DS4_TP_BIG_SHAPE_SELECT) != 0;
}

static uint32_t hy4_tp_window_slots(const struct ds4_hy4_graph *g, uint32_t T, uint32_t layer_start,
                                    uint32_t layer_end, uint32_t *slots, uint32_t *slot_rows) {
    uint32_t n = 0;
    const bool heads = !g->tp_experts_only && g->tp_attn;
    const bool experts = hy4_tp_expert_servers(g);
    const uint32_t xin_rows = experts ? hy4_tp_xin_rows(T) : 0u;
    for (uint32_t il = layer_start; il <= layer_end && il < HY4_N_TRUNK; il++) {
        if (heads) {
            slots[n] = ds4_tp_batch_slot(il, DS4_TP_GATE_ATTN);
            slot_rows[n++] = T;
        }
        if (il >= HY4_N_LEADING_DENSE) {
            if (experts) {
                slots[n] = hy4_tp_select_slot(il);
                slot_rows[n++] = xin_rows;
            }
            slots[n] = ds4_tp_batch_slot(il, DS4_TP_GATE_FFN);
            slot_rows[n++] = T;
        }
    }
    return n;
}

static bool hy4_tp_window_wanted(const struct ds4_hy4_graph *g, uint32_t T, uint32_t layer_start,
                                 uint32_t layer_end) {
    if (g->tp_world < 2u || !g_tp_block_ctx || !hy4_tp_batch_rows(g, T)) return false;
    const bool heads = !g->tp_experts_only && g->tp_attn;
    for (uint32_t il = layer_start; il <= layer_end && il < HY4_N_TRUNK; il++)
        if (heads || il >= HY4_N_LEADING_DENSE) return true;
    return false;
}

static bool hy4_tp_window_begin(const struct ds4_hy4_graph *g, uint32_t T, uint32_t layer_start,
                                uint32_t layer_end) {
    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    uint32_t slot_rows[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    const uint32_t n = hy4_tp_window_slots(g, T, layer_start, layer_end, slots, slot_rows);
    if (!n) return false;
    const uint32_t *per_slot = hy4_tp_expert_servers(g) ? slot_rows : NULL;
    if (!ds4_tp_batch_block_begin_slot_rows(g_tp_block_ctx, T, slots, per_slot, n, DS4_TP_BLOCK_WHOLE_ROWS)) {
        fprintf(stderr, "ds4: HY4-Flash tensor window could not arm (%u rows)\n", T);
        return false;
    }
    return true;
}

static bool hy4_tp_window_end(void) {
    if (ds4_tp_batch_block_end(g_tp_block_ctx)) return true;
    fprintf(stderr, "ds4: HY4-Flash tensor window did not close\n");
    return false;
}

typedef struct {
    ds4_gpu_tensor *q, *kv_lat, *kv_rot, *q_abs, *heads_abs;
    ds4_gpu_tensor *idx_v, *idx_g, *idx_q, *idx_w, *idx_scores, *idx_picked, *idx_sel;
    ds4_gpu_tensor *pos3, *pool_pos3, *kv;
    ds4_gpu_tensor *steer_x;
    const ds4_steering *steer;
    bool owned;
} hy4_rows;

typedef struct {
    const hy4_rows *views;
    bool attn, ffn;
} hy4_batch_steering;

static hy4_rows hy4_rows_whole(const struct ds4_hy4_graph *g) {
    return (hy4_rows){
        .q = g->q, .kv_lat = g->kv_lat, .kv_rot = g->kv_rot, .q_abs = g->q_abs, .heads_abs = g->heads_abs,
        .idx_v = g->idx_v, .idx_g = g->idx_g, .idx_q = g->idx_q, .idx_w = g->idx_w, .idx_scores = g->idx_scores,
        .idx_picked = g->idx_picked, .idx_sel = g->idx_sel, .pos3 = g->pos3, .pool_pos3 = g->pool_pos3, .kv = g->kv,
    };
}

enum { HY4_ROW_VIEWS = 15 };

static void hy4_rows_slots(hy4_rows *v, ds4_gpu_tensor **slots[HY4_ROW_VIEWS]) {
    ds4_gpu_tensor **s[HY4_ROW_VIEWS] = {&v->q, &v->kv_lat, &v->kv_rot, &v->q_abs, &v->heads_abs,
                                         &v->idx_v, &v->idx_g, &v->idx_q, &v->idx_w, &v->idx_scores,
                                         &v->idx_picked, &v->idx_sel, &v->pos3, &v->pool_pos3, &v->kv};
    memcpy(slots, s, sizeof(s));
}

static void hy4_rows_free(hy4_rows *v) {
    if (v->owned) {
        ds4_gpu_tensor **slots[HY4_ROW_VIEWS];
        hy4_rows_slots(v, slots);
        ds4_rows_views_free(slots, HY4_ROW_VIEWS);
        v->owned = false;
    }
    if (v->steer_x) ds4_gpu_tensor_free(v->steer_x);
    v->steer_x = NULL;
    v->steer = NULL;
}

static bool hy4_rows_span_view(hy4_rows *v, const struct ds4_hy4_graph *o, uint32_t row0,
                               uint32_t span_rows, uint32_t nh) {
    hy4_rows whole = hy4_rows_whole(o);
    ds4_gpu_tensor **slots[HY4_ROW_VIEWS], *bases[HY4_ROW_VIEWS];
    hy4_rows_slots(&whole, slots);
    for (uint32_t i = 0; i < HY4_ROW_VIEWS; i++) bases[i] = *slots[i];
    const uint64_t widths[HY4_ROW_VIEWS] = {
        (uint64_t)nh * HY4_N_HEAD_DIM, HY4_N_KV_LORA, HY4_N_ROT, (uint64_t)nh * HY4_N_KV_LORA,
        (uint64_t)nh * HY4_N_KV_LORA, HY4_N_INDEXER_HEAD_DIM, HY4_N_INDEXER_HEAD_DIM,
        (uint64_t)HY4_N_INDEXER_HEAD * HY4_N_INDEXER_HEAD_DIM, HY4_N_INDEXER_HEAD, o->pool_rows, HY4_N_INDEXER_TOP_K,
        HY4_N_INDEXER_TOP_K, 3u, 3u, (uint64_t)HY4_N_KV_LORA + HY4_N_ROT,
    };
    *v = (hy4_rows){.owned = true};
    hy4_rows_slots(v, slots);
    for (uint32_t i = 0; i < HY4_ROW_VIEWS; i++) {
        if (!bases[i]) {
            *slots[i] = NULL;
            continue;
        }
        const uint64_t row_bytes = widths[i] * sizeof(float);
        *slots[i] = ds4_gpu_tensor_view(bases[i], (uint64_t)row0 * row_bytes, (uint64_t)span_rows * row_bytes);
        if (!*slots[i]) {
            hy4_rows_free(v);
            return false;
        }
    }
    return true;
}

static bool hy4_rows_view(hy4_rows *v, const struct ds4_hy4_graph *o, uint32_t r, uint32_t nh) {
    hy4_rows whole = hy4_rows_whole(o);
    ds4_gpu_tensor **slots[HY4_ROW_VIEWS], *bases[HY4_ROW_VIEWS];
    hy4_rows_slots(&whole, slots);
    for (uint32_t i = 0; i < HY4_ROW_VIEWS; i++) bases[i] = *slots[i];
    const uint64_t widths[HY4_ROW_VIEWS] = {
        (uint64_t)nh * HY4_N_HEAD_DIM, HY4_N_KV_LORA, HY4_N_ROT, (uint64_t)nh * HY4_N_KV_LORA,
        (uint64_t)nh * HY4_N_KV_LORA, HY4_N_INDEXER_HEAD_DIM, HY4_N_INDEXER_HEAD_DIM,
        (uint64_t)HY4_N_INDEXER_HEAD * HY4_N_INDEXER_HEAD_DIM, HY4_N_INDEXER_HEAD, o->pool_rows, HY4_N_INDEXER_TOP_K,
        HY4_N_INDEXER_TOP_K, 3u, 3u, (uint64_t)HY4_N_KV_LORA + HY4_N_ROT,
    };
    *v = (hy4_rows){.owned = true};
    hy4_rows_slots(v, slots);
    return ds4_rows_views_make(slots, bases, widths, HY4_ROW_VIEWS, r);
}

static bool hy4_rope(const struct ds4_hy4_graph *g, const ds4_gpu_tensor *pos3, ds4_gpu_tensor *x, uint32_t rows,
                     uint32_t heads, uint32_t head_dim, float base) {
    if (g->chunk_mrope)
        return ds4_gpu_hy4_mrope_tensor(x, pos3, rows, heads, head_dim, HY4_N_ROT, HY4_MROPE_H, HY4_MROPE_W,
                                        base) != 0;
    return ds4_gpu_rope_tail_tensor(x, rows, heads, head_dim, HY4_N_ROT, g->rope_pos0, (uint32_t)DS4_ROPE_ORIG_CTX,
                                    false, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f) != 0;
}

static bool hy4_dfly_stash(struct ds4_hy4_graph *g, const hy4_rows *v, uint32_t il, uint32_t rows) {
    hy4_dfly_state *df = g->df;
    const uint64_t bytes = (uint64_t)rows * HY4_N_INDEXER_HEAD_DIM * sizeof(float);
    return rows <= HY4_DFLY_CHUNK && df->carry[il] &&
           ds4_gpu_tensor_copy(df->carry[il], 0, g->layer[il].pool_carry, 0, HY4_POOL_CARRY_BYTES) &&
           ds4_gpu_tensor_copy(df->stash_v[il], 0, v->idx_v, 0, bytes) &&
           ds4_gpu_tensor_copy(df->stash_g[il], 0, v->idx_g, 0, bytes);
}

static bool hy4_dfly_snap_sel_at(struct ds4_hy4_graph *g, const ds4_gpu_tensor *idx_sel, uint64_t base_off,
                                 uint32_t il, uint32_t rows, uint32_t sel_width) {
    hy4_dfly_state *df = g->df;
    if (sel_width != df->sel_width || df->snap > rows) return false;
    const uint64_t row_bytes = (uint64_t)sel_width * sizeof(uint32_t);
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) {
        if (g_hy4_dfly.index_layer[i] != il) continue;
        if (!ds4_gpu_tensor_copy(df->sel[i], 0, idx_sel, base_off + (uint64_t)(rows - df->snap) * row_bytes,
                                 (uint64_t)df->snap * row_bytes))
            return false;
    }
    return true;
}

static bool hy4_dfly_snap_sel(struct ds4_hy4_graph *g, const hy4_rows *v, uint32_t il, uint32_t rows,
                              uint32_t sel_width) {
    return hy4_dfly_snap_sel_at(g, v->idx_sel, 0u, il, rows, sel_width);
}

static const ds4_tensor *hy4_seam_next(const struct ds4_hy4_graph *g, const ds4_layer_weights *l, uint32_t il,
                                       uint32_t rows, bool attn) {
    if (!hy4_seam_fold() || (!g->rows_exact && rows >= HY4_PREFILL_MM_ROWS)) return NULL;
    if (attn) return hy4_hc_mix_fn(l, true);
    if (il + 1u >= HY4_N_TRUNK || il + 1u > g->layer_end || ds4_hy4_layer_has_engram(il + 1u)) return NULL;
    return hy4_hc_mix_fn(l + 1, false);
}

static bool hy4_post(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                     const ds4_tensor *norm, ds4_gpu_tensor *out, const ds4_gpu_tensor *add, uint32_t il,
                     uint32_t rows, bool attn, const hy4_batch_steering *batch) {
    g->seam_fn = NULL;
    g->seam_read = NULL;
    const bool steering = batch ? (attn ? batch->attn : batch->ffn) : ds4_steering_on(&g->steer, attn);
    if (!steering) {
        const ds4_tensor *next = hy4_seam_next(g, l, il, rows, attn);
        if (!next)
            return ds4_gpu_hy4_norm_hc_post_tensor(g->x, g->normed, out, add, g->split, m->map, m->size,
                                                   norm->abs_offset, HY4_N_EMBD, HY4_N_HC, rows,
                                                   g_ds4_shape.rms_eps) != 0;
        if (hy4_seam_read()) {
            const ds4_layer_weights *nl = attn ? l : l + 1;
            const ds4_tensor *scale = attn ? nl->hc_ffn_scale : nl->hc_attn_scale;
            const ds4_tensor *base = attn ? nl->hc_ffn_base : nl->hc_attn_base;
            const ds4_tensor *rnorm = attn ? nl->ffn_norm : nl->attn_norm;
            bool rode = false;
            if (!ds4_gpu_hy4_norm_hc_post_mix_read_tensor(g->x, g->normed, g->flat, out, add, g->split, g->pre,
                                                          m->map, m->size, norm->abs_offset, next->abs_offset,
                                                          scale->abs_offset, base->abs_offset, rnorm->abs_offset,
                                                          HY4_N_EMBD, HY4_N_HC, rows, g_ds4_shape.rms_eps,
                                                          g_ds4_shape.rms_eps, &rode))
                return false;
            if (rode) g->seam_read = next;
            else g->seam_fn = next;
            return true;
        }
        if (!ds4_gpu_hy4_norm_hc_post_mix_tensor(g->x, g->normed, g->flat, out, add, g->split, m->map, m->size,
                                                 norm->abs_offset, next->abs_offset, HY4_N_EMBD, HY4_N_HC, rows,
                                                 g_ds4_shape.rms_eps))
            return false;
        g->seam_fn = next;
        return true;
    }
    if ((add && !ds4_gpu_add_tensor(out, out, add, rows * HY4_N_EMBD)) ||
        !hy4_norm(g->normed, out, m, norm, HY4_N_EMBD, rows)) return false;
    if (batch) {
        for (uint32_t r = 0; r < rows; r++) {
            const hy4_rows *v = &batch->views[r];
            if (v->steer && !ds4_steering_apply(v->steer, v->steer_x, il, 1, attn, false)) {
                fprintf(stderr, "ds4: HY4-Flash %s steering failed at layer %u for batch row %u\n",
                        attn ? "attention" : "feed-forward", il, r);
                return false;
            }
        }
    } else if (!ds4_steering_apply(&g->steer, g->normed, il, rows, attn, false)) {
        return false;
    }
    return ds4_gpu_hy4_hc_post_tensor(g->x, g->normed, g->split, NULL, NULL, NULL, HY4_N_EMBD, HY4_N_HC, rows) != 0;
}

static float hy4_rope_base(uint32_t il) {
    return ds4_hy4_layer_is_sparse(il) ? g_hy4_rope_base : g_hy4_rope_swa;
}

static bool hy4_ride_kv(const struct ds4_hy4_graph *g, const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    if (rows != 1u || !hy4_ride() || !hy4_decode_fold() || g->chunk_mrope) return false;
    const ds4_tensor *qb = l->attn_q_b, *iqb = l->indexer_attn_q_b;
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    if (qb->type != DS4_TENSOR_Q8_0 || qb->dim[1] > 65536u || (qb->dim[0] & 31u)) return false;
    if (sparse && (!iqb || iqb->type != DS4_TENSOR_Q8_0 || iqb->dim[0] != qb->dim[0] || iqb->dim[1] > 65536u))
        return false;
    const uint64_t most = sparse && iqb->dim[1] > qb->dim[1] ? iqb->dim[1] : qb->dim[1];
    return ds4_gpu_hy4_qb_kv_fold_available((uint32_t)qb->dim[0], (uint32_t)most, HY4_N_KV_LORA) != 0;
}

static bool hy4_ride_rope(const struct ds4_hy4_graph *g, const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    return rows == 1u && hy4_ride() && hy4_decode_fold() && !g->chunk_mrope && g->tp_head0[il] == 0u &&
           g->tp_heads[il] == ds4_hy4_layer_n_head(il) && l->attn_k_b->type == DS4_TENSOR_Q8_0 &&
           HY4_N_KEY_MLA % 32u == 0u && HY4_N_KEY_MLA + HY4_N_ROT == HY4_N_HEAD_DIM;
}

static bool hy4_attn_in(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                        uint32_t rows, bool ride, uint32_t pos0) {
    const uint32_t LQ = HY4_N_LORA_Q, KV = HY4_N_KV_LORA, R = HY4_N_ROT, IDXW = HY4_N_INDEXER_HEAD_DIM;
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    ds4_gpu_tensor *const from_normed[4] = {g->q_a, g->kv, g->gate_full, g->idx_k};
    const ds4_tensor *const w_normed[4] = {l->attn_q_a, l->attn_kv_a_mqa, l->attn_gate, l->indexer_attn_k};
    ds4_gpu_tensor *const from_q[2] = {g->q, g->idx_q};
    const ds4_tensor *const w_q[2] = {l->attn_q_b, l->indexer_attn_q_b};
    ds4_hy4_layer_cache *c = &g->layer[il];
    if (sparse && rows <= 8u) {
        const int cg1 = ds4_gpu_concurrent_group_begin();
        const bool ok1 = hy4_dense_join(g, m, 4u, from_normed, w_normed, g->normed, rows) &&
                         hy4_dense(g, g->idx_w, m, l->indexer_proj, g->normed, rows);
        ds4_gpu_concurrent_group_end(cg1);
        if (!ok1) return false;
        const int cg2 = ds4_gpu_concurrent_group_begin();
        const bool ok2 = hy4_norm(g->q_a_n, g->q_a, m, l->attn_q_a_norm, LQ, rows) &&
                         hy4_norm(g->idx_k, g->idx_k, m, l->indexer_k_norm, IDXW, rows) &&
                         (hy4_decode_fold() ||
                          ds4_gpu_hy4_kv_norm_tensor(g->kv_lat, g->kv_rot, g->kv, m->map, m->size,
                                                     l->attn_kv_a_norm->abs_offset, KV, R, rows,
                                                     g_ds4_shape.rms_eps));
        ds4_gpu_concurrent_group_end(cg2);
        if (!ok2) return false;
        ds4_gpu_tensor *const from_k[2] = {g->idx_v, g->idx_g};
        const ds4_tensor *const w_k[2] = {l->attn_compressor_kv, l->attn_compressor_gate};
        const int cg3 = ds4_gpu_concurrent_group_begin();
        const bool ok3 = (ride ? ds4_gpu_hy4_qb_kv_fold_tensor(g->q, l->attn_q_b->abs_offset, (uint32_t)l->attn_q_b->dim[1],
                                                               g->idx_q, l->indexer_attn_q_b->abs_offset,
                                                               (uint32_t)l->indexer_attn_q_b->dim[1], g->q_a_n,
                                                               (uint32_t)l->attn_q_b->dim[0], c->ring_latent, c->ring_rot,
                                                               g->kv_lat, g->kv_rot, g->kv, m->map, m->size,
                                                               l->attn_kv_a_norm->abs_offset, KV, R, c->ring_rows, pos0,
                                                               g->rope_pos0, (uint32_t)DS4_ROPE_ORIG_CTX, hy4_rope_base(il),
                                                               g_ds4_shape.rms_eps, hy4_kv_half()) != 0
                               : hy4_dense_join(g, m, 2u, from_q, w_q, g->q_a_n, rows)) &&
                         hy4_dense_join(g, m, 2u, from_k, w_k, g->idx_k, rows);
        ds4_gpu_concurrent_group_end(cg3);
        return ok3;
    }
    if (!hy4_dense_join(g, m, sparse ? 4u : 3u, from_normed, w_normed, g->normed, rows) ||
        !hy4_norm(g->q_a_n, g->q_a, m, l->attn_q_a_norm, LQ, rows) ||
        (ride ? !ds4_gpu_hy4_qb_kv_fold_tensor(g->q, l->attn_q_b->abs_offset, (uint32_t)l->attn_q_b->dim[1],
                                               sparse ? g->idx_q : NULL,
                                               sparse ? l->indexer_attn_q_b->abs_offset : 0u,
                                               sparse ? (uint32_t)l->indexer_attn_q_b->dim[1] : 0u, g->q_a_n,
                                               (uint32_t)l->attn_q_b->dim[0], c->ring_latent, c->ring_rot,
                                               g->kv_lat, g->kv_rot, g->kv, m->map, m->size,
                                               l->attn_kv_a_norm->abs_offset, KV, R, c->ring_rows, pos0,
                                               g->rope_pos0, (uint32_t)DS4_ROPE_ORIG_CTX, hy4_rope_base(il),
                                               g_ds4_shape.rms_eps, hy4_kv_half())
              : !hy4_dense_join(g, m, sparse ? 2u : 1u, from_q, w_q, g->q_a_n, rows)) ||
        (!hy4_decode_fold() &&
         !ds4_gpu_hy4_kv_norm_tensor(g->kv_lat, g->kv_rot, g->kv, m->map, m->size, l->attn_kv_a_norm->abs_offset,
                                     KV, R, rows, g_ds4_shape.rms_eps))) return false;
    if (!sparse) return true;
    ds4_gpu_tensor *const from_k[2] = {g->idx_v, g->idx_g};
    const ds4_tensor *const w_k[2] = {l->attn_compressor_kv, l->attn_compressor_gate};
    return hy4_norm(g->idx_k, g->idx_k, m, l->indexer_k_norm, IDXW, rows) &&
           hy4_dense_join(g, m, 2u, from_k, w_k, g->idx_k, rows) &&
           hy4_dense(g, g->idx_w, m, l->indexer_proj, g->normed, rows);
}

static bool hy4_attn_own_step(struct ds4_hy4_graph *g, const hy4_rows *v, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t il, uint32_t pos0, uint32_t rows, bool kv_done,
                              bool rope_later, bool idx_rope_later, bool stash_here) {
    const uint32_t KV = HY4_N_KV_LORA, R = HY4_N_ROT, P = HY4_POOL_RATIO, IDXW = HY4_N_INDEXER_HEAD_DIM;
    ds4_hy4_layer_cache *c = &g->layer[il];
    const float base = hy4_rope_base(il);
    if (hy4_decode_fold() && !g->chunk_mrope) {
        if ((!kv_done &&
             !ds4_gpu_hy4_kv_fold_tensor(c->ring_latent, c->ring_rot, v->kv_lat, v->kv_rot, v->kv, m->map, m->size,
                                         l->attn_kv_a_norm->abs_offset, KV, R, c->ring_rows, pos0, g->rope_pos0,
                                         (uint32_t)DS4_ROPE_ORIG_CTX, base, rows, g_ds4_shape.rms_eps,
                                         hy4_kv_half())) ||
            (!rope_later && !hy4_rope(g, v->pos3, v->q, rows, ds4_hy4_layer_n_head(il), HY4_N_HEAD_DIM, base)))
            return false;
    } else if ((hy4_decode_fold() &&
                !ds4_gpu_hy4_kv_norm_tensor(v->kv_lat, v->kv_rot, v->kv, m->map, m->size,
                                            l->attn_kv_a_norm->abs_offset, KV, R, rows, g_ds4_shape.rms_eps)) ||
               !hy4_rope(g, v->pos3, v->kv_rot, rows, 1, R, base) ||
               (!rope_later && !hy4_rope(g, v->pos3, v->q, rows, ds4_hy4_layer_n_head(il), HY4_N_HEAD_DIM, base)) ||
               !ds4_gpu_hy4_kv_store_tensor(c->ring_latent, c->ring_rot, v->kv_lat, v->kv_rot,
                                            KV, R, c->ring_rows, pos0, rows, hy4_kv_half())) return false;
    if (!ds4_hy4_layer_is_sparse(il)) return true;
    const uint32_t first_pool = pos0 / P;
    const uint32_t new_pools = (pos0 + rows) / P - first_pool;
    if (stash_here && g->df && g->df->verify && !hy4_dfly_stash(g, v, il, rows)) return false;
    if (!ds4_gpu_hy4_pool_write_tensor(c->pool, v->idx_v, v->idx_g, c->pool_carry, m->map, m->size,
                                       l->attn_compressor_ape->abs_offset, IDXW, pos0, rows, P,
                                       first_pool, new_pools) ||
        !ds4_gpu_hy4_pool_carry_tensor(c->pool_carry, v->idx_v, v->idx_g, IDXW, pos0, rows, P))
        return false;
    if (new_pools &&
        !ds4_gpu_hy4_pool_norm_rope_tensor(c->pool, m->map, m->size, l->attn_compressor_norm->abs_offset,
                                           DS4_RMS_EPS, base, IDXW, R, first_pool, new_pools, P,
                                           g->mrope ? v->pool_pos3 : NULL, HY4_MROPE_H, HY4_MROPE_W))
        return false;
    return idx_rope_later || hy4_rope(g, v->pos3, v->idx_q, rows, HY4_N_INDEXER_HEAD, IDXW, base);
}

static bool hy4_attn_own(struct ds4_hy4_graph *g, const hy4_rows *v, const ds4_model *m,
                         const ds4_layer_weights *l, uint32_t il, uint32_t pos0, uint32_t rows, bool kv_done,
                         bool rope_later) {
    return hy4_attn_own_step(g, v, m, l, il, pos0, rows, kv_done, rope_later, false, true);
}

static bool hy4_head_dot_mm(const struct ds4_hy4_graph *g, const ds4_tensor *w, uint32_t n_in, uint32_t x_stride,
                            uint32_t n_out, uint32_t rows) {
    return hy4_rowdot_mm() && !g->rows_exact && rows >= HY4_PREFILL_MM_ROWS &&
           ds4_gpu_core_head_mm_rows_available(w->type, n_in, x_stride, n_out);
}

static bool hy4_head_dot(const struct ds4_hy4_graph *g, ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                         const ds4_model *m, const ds4_tensor *w, uint32_t il, uint32_t n_in, uint32_t x_stride,
                         uint32_t n_out, uint32_t rows) {
    const uint32_t NH = ds4_hy4_layer_n_head(il), h0 = g->tp_head0[il], hrun = g->tp_heads[il];
    if (hy4_head_dot_mm(g, w, n_in, x_stride, n_out, rows))
        return ds4_gpu_core_head_mm_rows_tensor(out, x, m->map, m->size, w->abs_offset, w->type, hrun, NH, h0, n_in,
                                                x_stride, n_out, rows) != 0;
    return ds4_gpu_core_head_rowdot_rows_tensor(out, x, m->map, m->size, w->abs_offset, w->type, hrun, NH, h0, n_in,
                                                x_stride, n_out, rows) != 0;
}

static bool hy4_gate_rides(const ds4_tensor *v_b, uint32_t n_in) {
    return hy4_gate_ride() && v_b->type == DS4_TENSOR_Q8_0 && n_in % 32u == 0u;
}

static bool hy4_attn_mid(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                         uint32_t rows, bool rope_q) {
    if (rope_q)
        return ds4_gpu_hy4_rowdot_q_rope_tensor(g->q_abs, g->q, m->map, m->size, l->attn_k_b->abs_offset,
                                                ds4_hy4_layer_n_head(il), HY4_N_KEY_MLA, HY4_N_HEAD_DIM,
                                                HY4_N_KV_LORA, HY4_N_ROT, g->rope_pos0,
                                                (uint32_t)DS4_ROPE_ORIG_CTX, hy4_rope_base(il)) != 0;
    return hy4_head_dot(g, g->q_abs, g->q, m, l->attn_k_b, il, HY4_N_KEY_MLA, HY4_N_HEAD_DIM, HY4_N_KV_LORA, rows);
}

static bool hy4_attn_look_step(struct ds4_hy4_graph *g, const hy4_rows *v, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t pos0, uint32_t rows,
                               bool snap_sel_here) {
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    const uint32_t NH = ds4_hy4_layer_n_head(il), h0 = g->tp_head0[il], hrun = g->tp_heads[il];
    const uint32_t P = HY4_POOL_RATIO;
    ds4_hy4_layer_cache *c = &g->layer[il];
    uint32_t sel_width = 0;
    const bool chunk = !g->rows_exact && rows >= HY4_PREFILL_MM_ROWS;
    if (sparse) {
        const uint32_t n_top = hy4_top_pool_count(g->pool_rows);
        const uint32_t live = (pos0 + rows + P - 1u) / P;
        const uint32_t want = live > n_top ? live : n_top;
        const uint32_t n_comp = want < g->pool_rows ? want : g->pool_rows;
        sel_width = n_top * P + P;
        const bool radix = hy4_topk_radix() && ds4_gpu_hy4_topk_expand_takes(n_top, n_comp);
        if (!(chunk
                  ? ds4_gpu_hy4_select_score_prefill_tensor(v->idx_scores, v->idx_q, c->pool, v->idx_w,
                                                            HY4_N_INDEXER_HEAD, HY4_N_INDEXER_HEAD_DIM, n_comp, pos0,
                                                            rows, P, hy4_select_nax())
                  : ds4_gpu_hy4_select_score_tensor(v->idx_scores, v->idx_q, c->pool, v->idx_w, HY4_N_INDEXER_HEAD,
                                                    HY4_N_INDEXER_HEAD_DIM, n_comp, pos0, rows, P, hy4_select_nax())))
            return false;
        if (radix ? !ds4_gpu_hy4_topk_expand_tensor(v->idx_sel, v->idx_scores, n_top, n_comp, pos0, rows, P)
                  : (!ds4_gpu_indexer_topk_chunked_tensor(v->idx_picked, v->idx_scores, n_comp, rows, n_top,
                                                        HY4_TOPK_SORT_ROWS) ||
                     !ds4_gpu_hy4_pool_expand_tensor(v->idx_sel, v->idx_picked, n_top, n_comp, pos0, rows, P)))
            return false;
        if (snap_sel_here && g->df && g->df->snap && !hy4_dfly_snap_sel(g, v, il, rows, sel_width)) return false;
    }
    if ((chunk ? hy4_attn_nax() : hy4_attn_nax_rows()) && hy4_kv_half() && ds4_gpu_hy4_attention_nax_available())
        return (chunk
                    ? ds4_gpu_hy4_attention_nax_prefill_tensor(v->heads_abs, v->q_abs, v->q, c->ring_latent,
                                                               c->ring_rot, m->map, m->size, l->attn_sinks->abs_offset,
                                                               sparse ? v->idx_sel : NULL, NH, hrun, h0, HY4_N_KV_LORA,
                                                               HY4_N_ROT, HY4_N_HEAD_DIM, c->ring_rows, pos0, rows,
                                                               HY4_N_SWA, sel_width, sparse)
                    : ds4_gpu_hy4_attention_nax_tensor(v->heads_abs, v->q_abs, v->q, c->ring_latent, c->ring_rot,
                                                       m->map, m->size, l->attn_sinks->abs_offset,
                                                       sparse ? v->idx_sel : NULL, NH, hrun, h0, HY4_N_KV_LORA,
                                                       HY4_N_ROT, HY4_N_HEAD_DIM, c->ring_rows, pos0, rows, HY4_N_SWA,
                                                       sel_width, sparse)) != 0;
    return ds4_gpu_hy4_attention_tensor(v->heads_abs, v->q_abs, v->q, c->ring_latent, c->ring_rot,
                                        m->map, m->size, l->attn_sinks->abs_offset, sparse ? v->idx_sel : NULL,
                                        NH, hrun, h0, HY4_N_KV_LORA, HY4_N_ROT, HY4_N_HEAD_DIM, c->ring_rows,
                                        pos0, rows, HY4_N_SWA, sel_width, sparse, hy4_kv_half()) != 0;
}

static bool hy4_attn_look(struct ds4_hy4_graph *g, const hy4_rows *v, const ds4_model *m,
                          const ds4_layer_weights *l, uint32_t il, uint32_t pos0, uint32_t rows) {
    return hy4_attn_look_step(g, v, m, l, il, pos0, rows, true);
}

static bool hy4_tp_opt_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_TP_OPT", true);
    return on != 0;
}

static bool hy4_pipe_opt_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_PIPE_OPT", true);
    return on != 0;
}

static bool hy4_attn_out_slice(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                               uint32_t il, uint32_t rows) {
    const uint32_t NH = ds4_hy4_layer_n_head(il), h0 = g->tp_head0[il], hrun = g->tp_heads[il];
    ds4_gpu_tensor *part = hy4_tp_partial(g, il, DS4_TP_GATE_ATTN, rows);
    if (l->attn_output_a->type != DS4_TENSOR_Q8_0) {
        const uint64_t W = (uint64_t)NH * HY4_N_VALUE_MLA;
        const uint64_t k_off = (uint64_t)h0 * HY4_N_VALUE_MLA;
        const uint64_t k_cnt = (uint64_t)hrun * HY4_N_VALUE_MLA;
        if (rows == 1u || hrun == NH) {
            ds4_gpu_tensor *x = k_off
                ? ds4_gpu_tensor_view(g->heads, k_off * sizeof(float), (uint64_t)rows * k_cnt * sizeof(float))
                : g->heads;
            const bool ok = x && ds4_gpu_matmul_quant_kslice_rows_tensor(
                part, m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_a->type,
                W, k_off, k_cnt, HY4_N_EMBD, x, rows) != 0;
            if (k_off && x) ds4_gpu_tensor_free(x);
            return ok;
        }
        if (!g->rows_exact && rows > 8u && g->heads_abs &&
            ds4_gpu_tensor_bytes(g->heads_abs) >= (uint64_t)rows * k_cnt * sizeof(float)) {
            for (uint32_t r = 0; r < rows; r++) {
                if (!ds4_gpu_tensor_copy(g->heads_abs, (uint64_t)r * k_cnt * sizeof(float),
                                         g->heads, ((uint64_t)r * W + k_off) * sizeof(float),
                                         k_cnt * sizeof(float)))
                    return false;
            }
            return ds4_gpu_matmul_quant_kslice_rows_tensor(
                part, m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_a->type,
                W, k_off, k_cnt, HY4_N_EMBD, g->heads_abs, rows) != 0;
        }
        bool ok = true;
        for (uint32_t r = 0; ok && r < rows; r++) {
            ds4_gpu_tensor *o = metal_graph_tensor_row_view(part, r, HY4_N_EMBD);
            ds4_gpu_tensor *x = ds4_gpu_tensor_view(g->heads, ((uint64_t)r * W + k_off) * sizeof(float),
                                                    k_cnt * sizeof(float));
            ok = o && x && ds4_gpu_matmul_quant_kslice_rows_tensor(
                o, m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_a->type,
                W, k_off, k_cnt, HY4_N_EMBD, x, 1) != 0;
            ds4_gpu_tensor_free(x);
            ds4_gpu_tensor_free(o);
        }
        return ok;
    }
    if (!g->rows_exact || rows == 1u)
        return ds4_gpu_hy4_attn_out_kslice_tensor(part, m->map, m->size, l->attn_output_a->abs_offset, NH,
                                                  HY4_N_VALUE_MLA, h0, hrun, HY4_N_EMBD, g->heads, rows) != 0;
    const uint64_t in = (uint64_t)NH * HY4_N_VALUE_MLA;
    bool ok = true;
    for (uint32_t r = 0; ok && r < rows; r++) {
        ds4_gpu_tensor *o = metal_graph_tensor_row_view(part, r, HY4_N_EMBD);
        ds4_gpu_tensor *x = metal_graph_tensor_row_view(g->heads, r, in);
        ok = o && x && ds4_gpu_hy4_attn_out_kslice_tensor(o, m->map, m->size, l->attn_output_a->abs_offset, NH,
                                                          HY4_N_VALUE_MLA, h0, hrun, HY4_N_EMBD, x, 1) != 0;
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(o);
    }
    return ok;
}

static bool hy4_attn_out(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                         uint32_t rows, const hy4_batch_steering *batch) {
    const uint32_t NH = ds4_hy4_layer_n_head(il);
    const uint32_t KV = HY4_N_KV_LORA, V = HY4_N_VALUE_MLA;
    if (hy4_gate_rides(l->attn_v_b, KV) && g->tp_head0[il] == 0u && g->tp_heads[il] == NH &&
        !hy4_head_dot_mm(g, l->attn_v_b, KV, KV, V, rows)) {
        if (!ds4_gpu_hy4_rowdot_gate_tensor(g->heads, g->heads_abs, g->gate_full, m->map, m->size,
                                            l->attn_v_b->abs_offset, NH, KV, KV, V, rows)) return false;
    } else if (hy4_fused_head_gate() && l->attn_v_b->type == DS4_TENSOR_Q8_0 &&
               hy4_head_dot_mm(g, l->attn_v_b, KV, KV, V, rows) &&
               ds4_gpu_hy4_head_mm_gate_rows_tensor(g->heads, g->heads_abs, g->gate_full, m->map, m->size,
                                                    l->attn_v_b->abs_offset, g->tp_heads[il], NH, g->tp_head0[il],
                                                    KV, KV, V, rows)) {
    } else if (!hy4_head_dot(g, g->heads, g->heads_abs, m, l->attn_v_b, il, KV, KV, V, rows) ||
               !ds4_gpu_hy4_gate_mul_tensor(g->heads, g->gate_full, NH, V, rows)) {
        return false;
    }
    if (!g->tp_attn) {
        if (!hy4_dense(g, g->out_e, m, l->attn_output_a, g->heads, rows)) return false;
    } else if (!hy4_attn_out_slice(g, m, l, il, rows) || !hy4_tp_attn_gate(g, il, rows)) {
        return false;
    }
    return hy4_post(g, m, l, l->post_attention_norm, g->out_e, NULL, il, rows, true, batch);
}

static bool hy4_layer_attention_body(struct ds4_hy4_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t il, uint32_t pos0,
                                     uint32_t rows) {
    const hy4_rows v = hy4_rows_whole(g);
    const bool ride_kv = hy4_ride_kv(g, l, il, rows), ride_rope = hy4_ride_rope(g, l, il, rows);
    return hy4_attn_in(g, m, l, il, rows, ride_kv, pos0) &&
           hy4_attn_own(g, &v, m, l, il, pos0, rows, ride_kv, ride_rope) &&
           hy4_attn_mid(g, m, l, il, rows, ride_rope) && hy4_attn_look(g, &v, m, l, il, pos0, rows) &&
           hy4_attn_out(g, m, l, il, rows, NULL);
}

static bool hy4_layer_attention(struct ds4_hy4_graph *g, const ds4_model *m,
                                const ds4_layer_weights *l, uint32_t il, uint32_t pos0,
                                uint32_t rows) {
    if (hy4_layer_attention_body(g, m, l, il, pos0, rows)) return true;
    fprintf(stderr, "ds4: HY4-Flash attention failed at layer %u (%u rows from %u)\n",
            il, rows, pos0);
    return false;
}

static bool hy4_expert_registered(const ds4_model *m, const ds4_layer_weights *l, const uint64_t row_bytes[3]) {
    const uint64_t offsets[] = {l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset};
    const uint64_t bytes[] = {HY4_N_FF_EXP * row_bytes[0], HY4_N_FF_EXP * row_bytes[1],
                             HY4_N_FF_EXP * row_bytes[2]};
    return ds4_gpu_core_moe_expert_ranges_registered(m->map, m->size, offsets, bytes, HY4_N_EXPERT);
}

static bool hy4_expert_nax_available(const ds4_layer_weights *l) {
    return hy4_moe_nax() &&
        ds4_gpu_core_moe_mm_exact_available(l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type,
                                            HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_EXPERT);
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool hy4_ssd_prefill_geometry(const ds4_model *m, const ds4_layer_weights *l,
                                     uint64_t *gate_out, uint64_t *down_out) {
    if (!m || !l || !l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) return false;
    const ds4_tensor *exps[3] = {l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps};
    uint64_t in[3] = {0}, out[3] = {0}, row_bytes[3] = {0};
    for (uint32_t i = 0; i < 3u; i++) {
        tensor_expert_bytes(m, exps[i], 0, &in[i], &out[i], &row_bytes[i]);
        if (in[i] != HY4_N_FF_EXP || out[i] != HY4_N_FF_EXP || row_bytes[i] == 0) return false;
    }
    if (row_bytes[0] != row_bytes[1] ||
        row_bytes[0] > UINT64_MAX / HY4_N_FF_EXP ||
        row_bytes[2] > UINT64_MAX / HY4_N_FF_EXP) return false;
    *gate_out = row_bytes[0] * HY4_N_FF_EXP;
    *down_out = row_bytes[2] * HY4_N_FF_EXP;
    return true;
}

static bool hy4_ssd_prefill_stage_eligible(const ds4_engine *e, const struct ds4_hy4_graph *g,
                                           const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    if (!e || !g || !l) return false;
    if (!e->ssd_streaming || g->tp_world >= 2u || g->tp_experts_only ||
        il < HY4_N_LEADING_DENSE  || rows < HY4_MOE_TILES_MIN_ROWS || g->rows_exact ||
        (g->df && g->df->verify) || hy4_moe_per_row() || !hy4_moe_tiles() ||
        !hy4_expert_nax_available(l) || e->ssd_streaming_prefill_headroom_bytes == 0 ||
        !ds4_gpu_ssd_prefill_prefetch_enabled() || getenv("DS4_SSD_PREFILL_FORCE_FAIL") != NULL)
        return false;
    uint64_t gate = 0, down = 0;
    if (!hy4_ssd_prefill_geometry(&e->model, l, &gate, &down)) return false;
    const uint64_t n = HY4_N_EXPERT;
    if (gate > UINT64_MAX / n || down > UINT64_MAX / n) return false;
    const uint64_t gate_total = gate * n, down_total = down * n;
    if (gate_total > UINT64_MAX / 2u) return false;
    const uint64_t total = gate_total * 2u + down_total;
    return total >= gate_total && total <= e->ssd_streaming_prefill_headroom_bytes / 2u;
}

static bool hy4_ssd_prefill_stage_submit(ds4_engine *e, uint32_t il) {
    if (!e || il >= DS4_N_LAYER) return false;
    const ds4_layer_weights *l = &e->weights.layer[il];
    uint64_t gate = 0, down = 0;
    if (!hy4_ssd_prefill_geometry(&e->model, l, &gate, &down)) return false;
    const ds4_gpu_stream_expert_table table = graph_stream_expert_table_make(&e->model, l, il, gate, down);
    if (!ds4_gpu_wait_committed()) return false;
    if (!glm_graph_begin_commands_if_needed()) return false;
    return ds4_gpu_ssd_prefill_stage_submit(&table, e->ssd_streaming_prefill_headroom_bytes) != 0;
}

static bool hy4_ssd_prefill_stage_seed(struct ds4_hy4_graph *g, ds4_engine *e, uint32_t il, uint32_t rows) {
    const uint32_t K = HY4_N_EXPERT_USED, NE = HY4_N_EXPERT;
    if (!g->selected || rows == 0) return false;
    int32_t *selected = malloc((size_t)rows * K * sizeof(*selected));
    if (!selected) return false;
    bool ok = ds4_gpu_end_commands() != 0 &&
              ds4_gpu_tensor_read(g->selected, 0, selected,
                                  (uint64_t)rows * K * sizeof(*selected));
    if (ok) {
        uint32_t frequency[HY4_N_EXPERT] = {0};
        const uint32_t recent = rows < 32u ? rows : 32u;
        for (uint32_t t = 0; ok && t < rows; t++) {
            for (uint32_t j = 0; j < K; j++) {
                const int32_t id = selected[(uint64_t)t * K + j];
                if (id < 0 || (uint32_t)id >= NE) { ok = false; break; }
                frequency[id] += 1u + (t >= rows - recent ? rows * K : 0u);
            }
        }
        uint32_t target = ds4_gpu_stream_expert_cache_configured_count() /
            (uint32_t)(HY4_N_TRUNK - HY4_N_LEADING_DENSE);
        if (target > NE) target = NE;
        int32_t experts[HY4_N_EXPERT];
        uint32_t priority[HY4_N_EXPERT], n = 0;
        while (ok && n < target) {
            uint32_t best = 0;
            for (uint32_t i = 1u; i < NE; i++)
                if (frequency[i] > frequency[best]) best = i;
            if (!frequency[best]) break;
            experts[n] = (int32_t)best;
            priority[n] = metal_graph_streaming_builtin_hotness(target - n, target);
            n++;
            frequency[best] = 0;
        }
        ok = ok && (ds4_gpu_commands_active() || ds4_gpu_begin_commands());
        if (ok && n) {
            uint64_t gate = 0, down = 0;
            ok = hy4_ssd_prefill_geometry(&e->model, &e->weights.layer[il], &gate, &down);
            if (ok) {
                const ds4_gpu_stream_expert_table table =
                    graph_stream_expert_table_make(&e->model, &e->weights.layer[il], il, gate, down);
                ok = ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, experts, priority, n) != 0;
            }
        }
    }
    free(selected);
    return ok;
}

static int hy4_ssd_prefill_stage_overlap_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on;
}

static void hy4_ssd_prefill_stage_cleanup(int *active) {
    if (active && *active) ds4_gpu_ssd_prefill_stage_release();
}
#endif

static int g_hy4_moe_tiled = -1;

static bool hy4_moe_tiled(void) {
    if (g_hy4_moe_tiled < 0) g_hy4_moe_tiled = ds4_env_flag("DS4_HY4_MOE_TILED", true) ? 1 : 0;
    return g_hy4_moe_tiled != 0;
}

static bool hy4_expert_pairs(const struct ds4_hy4_graph *g, ds4_gpu_tensor *part, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t rows, const hy4_xin *x,
                             const uint64_t *row_bytes, const ds4_gpu_moe_tail *tail, bool *sum_done,
                             bool *tail_done) {
    const uint32_t K = HY4_N_EXPERT_USED, LAT = HY4_N_FF_EXP;
    const bool tp = g->tp_world >= 2u;
    const bool tiles = !g->rows_exact && rows >= HY4_MOE_TILES_MIN_ROWS && (tp || hy4_moe_tiles());
    const uint8_t math = tp ? g_hy4_tp_expert_math[il - HY4_N_LEADING_DENSE] : 0u;
    if (tiles && rows >= HY4_MOE_TILES_MIN_ROWS &&
        (tp ? (math & HY4_EXPERT_NAX) != 0u
            : hy4_expert_nax_available(l) && hy4_expert_registered(m, l, row_bytes))) {
        const bool f32_sum = !tp && !g->rows_exact && !ds4_gpu_quality_mode();
        const ds4_gpu_moe_sum_format sum_fmt = f32_sum ? DS4_GPU_MOE_SUM_F32 : DS4_GPU_MOE_SUM_COMPACT;
        ds4_gpu_tensor *dst = f32_sum ? g->moe : part;
        const int ok = ds4_gpu_core_moe_mm_exact_tensor(dst, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                                        l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                                                        l->ffn_gate_exps->type, l->ffn_down_exps->type, LAT, LAT, LAT,
                                                        x->sel, x->wts, HY4_N_EXPERT, K, DS4_SWIGLU_CLAMP_EXP, x->lat,
                                                        rows, sum_fmt);
        if (ok && f32_sum) *sum_done = true;
        return ok != 0;
    }
    if (tiles && (!tp || (math & HY4_EXPERT_GROUPED)))
        return ds4_gpu_core_moe_pair_batch_tiles_tensor(part, g->moe_mid, m->map, m->size,
                                                        l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                                        l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type,
                                                        l->ffn_up_exps->type, l->ffn_down_exps->type,
                                                        (uint64_t)LAT * row_bytes[0], row_bytes[0],
                                                        (uint64_t)LAT * row_bytes[1], row_bytes[1],
                                                        (uint64_t)LAT * row_bytes[2], row_bytes[2], LAT, LAT, LAT,
                                                        x->sel, x->wts, HY4_N_EXPERT, K, DS4_SWIGLU_CLAMP_EXP, il,
                                                        x->lat, rows, K * LAT, tp, DS4_GPU_MOE_SUM_COMPACT) != 0;
    if (!g->rows_exact && !hy4_rows_exact(rows) && rows >= 2u && rows <= 16u && hy4_moe_tiled()) {
        const ds4_gpu_moe_sum_format sum_fmt = tp ? DS4_GPU_MOE_SUM_COMPACT : DS4_GPU_MOE_SUM_F32;
        ds4_gpu_tensor *dst = tp ? part : g->moe;
        if (ds4_gpu_core_moe_tiled_tensor(dst, g->moe_mid, m->map, m->size,
                                          l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                          l->ffn_down_exps->abs_offset,
                                          l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type,
                                          LAT, LAT, LAT, x->sel, x->wts, HY4_N_EXPERT, K,
                                          DS4_SWIGLU_CLAMP_EXP, il, x->lat, rows, sum_fmt) != 0) {
            if (!tp) *sum_done = true;
            return true;
        }
    }
    if (rows >= 3u && rows <= 8u &&
        ds4_gpu_hy4_moe_fast_exact_tensor(part, tail ? tail->out_f32 : NULL, g->moe_mid, m->map, m->size,
                                          l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                          l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type,
                                          l->ffn_up_exps->type, l->ffn_down_exps->type,
                                          (uint64_t)LAT * row_bytes[0], row_bytes[0],
                                          (uint64_t)LAT * row_bytes[1], row_bytes[1],
                                          (uint64_t)LAT * row_bytes[2], row_bytes[2], LAT, LAT, LAT,
                                          x->sel, x->wts, HY4_N_EXPERT, K, DS4_SWIGLU_CLAMP_EXP, il,
                                          x->lat, rows, K * LAT, true) != 0) {
        if (tail && tail->out_f32) *sum_done = true;
        return true;
    }
    if (tail) {
        *sum_done = true;
        *tail_done = true;
        return ds4_gpu_core_moe_pair_batch_tail_tensor(part, g->moe_mid, m->map, m->size,
                                                       l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                                       l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type,
                                                       l->ffn_up_exps->type, l->ffn_down_exps->type,
                                                       (uint64_t)LAT * row_bytes[0], row_bytes[0],
                                                       (uint64_t)LAT * row_bytes[1], row_bytes[1],
                                                       (uint64_t)LAT * row_bytes[2], row_bytes[2], LAT, LAT, LAT,
                                                       x->sel, x->wts, HY4_N_EXPERT, K, DS4_SWIGLU_CLAMP_EXP, il,
                                                       x->lat, rows, K * LAT, DS4_GPU_MOE_SUM_COMPACT, tail) != 0;
    }
    return ds4_gpu_core_moe_pair_batch_tensor(part, g->moe_mid, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                              l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                                              l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type,
                                              (uint64_t)LAT * row_bytes[0], row_bytes[0],
                                              (uint64_t)LAT * row_bytes[1], row_bytes[1],
                                              (uint64_t)LAT * row_bytes[2], row_bytes[2], LAT, LAT, LAT, x->sel,
                                              x->wts, HY4_N_EXPERT, K, DS4_SWIGLU_CLAMP_EXP, il, x->lat, rows,
                                              K * LAT, false, DS4_GPU_MOE_SUM_COMPACT) != 0;
}

static bool hy4_experts_per_row(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                uint32_t il, uint32_t rows, const uint64_t *row_bytes) {
    const uint32_t K = HY4_N_EXPERT_USED, LAT = HY4_N_FF_EXP;
    const uint64_t offsets[] = {l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                l->ffn_down_exps->abs_offset};
    const uint64_t bytes[] = {LAT * row_bytes[0], LAT * row_bytes[1], LAT * row_bytes[2]};
    if (!ds4_gpu_core_moe_expert_ranges_registered(m->map, m->size, offsets, bytes, HY4_N_EXPERT)) {
        const uint32_t types[] = {l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type};
        return ds4_gpu_core_moe_pair_stream_compare_rows_tensor(g->moe, g->moe_mid, m->map, m->size,
            offsets, types, row_bytes, LAT, g->selected, g->weights, HY4_N_EXPERT, K,
            DS4_SWIGLU_CLAMP_EXP, il, g->latent, rows) != 0;
    }
    for (uint32_t i = 0; i < rows; i++) {
        ds4_gpu_tensor *x_i = ds4_gpu_tensor_view(g->latent, (uint64_t)i * LAT * sizeof(float),
                                                  (uint64_t)LAT * sizeof(float));
        ds4_gpu_tensor *out_i = ds4_gpu_tensor_view(g->moe, (uint64_t)i * LAT * sizeof(float),
                                                    (uint64_t)LAT * sizeof(float));
        ds4_gpu_tensor *mid_i = ds4_gpu_tensor_view(g->moe_mid,
                                                    (uint64_t)i * K * LAT * sizeof(float),
                                                    (uint64_t)K * LAT * sizeof(float));
        ds4_gpu_tensor *sel_i = ds4_gpu_tensor_view(g->selected, (uint64_t)i * K * sizeof(uint32_t),
                                                    (uint64_t)K * sizeof(uint32_t));
        ds4_gpu_tensor *w_i = ds4_gpu_tensor_view(g->weights, (uint64_t)i * K * sizeof(float),
                                                  (uint64_t)K * sizeof(float));
        const bool ok = x_i && out_i && mid_i && sel_i && w_i &&
            ds4_gpu_core_moe_pair_one_tensor(out_i, mid_i, m->map, m->size,
                                             l->ffn_gate_exps->abs_offset,
                                             l->ffn_up_exps->abs_offset,
                                             l->ffn_down_exps->abs_offset,
                                             l->ffn_gate_exps->type, l->ffn_up_exps->type,
                                             l->ffn_down_exps->type,
                                             (uint64_t)LAT * row_bytes[0], row_bytes[0],
                                             (uint64_t)LAT * row_bytes[1], row_bytes[1],
                                             (uint64_t)LAT * row_bytes[2], row_bytes[2],
                                             LAT, LAT, LAT, sel_i, w_i, HY4_N_EXPERT, K,
                                             DS4_SWIGLU_CLAMP_EXP, il, x_i, false);
        if (w_i) ds4_gpu_tensor_free(w_i);
        if (sel_i) ds4_gpu_tensor_free(sel_i);
        if (mid_i) ds4_gpu_tensor_free(mid_i);
        if (out_i) ds4_gpu_tensor_free(out_i);
        if (x_i) ds4_gpu_tensor_free(x_i);
        if (!ok) return false;
    }
    return true;
}

static bool hy4_experts(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                        uint32_t il, uint32_t rows, const hy4_xin *x, bool tail, bool tail_swiglu) {
    const uint32_t LAT = HY4_N_FF_EXP;
    uint64_t row_bytes[3] = {0}, in[3] = {0}, out[3] = {0};
    const ds4_tensor *exps[3] = {l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps};
    for (uint32_t i = 0; i < 3u; i++) {
        tensor_expert_bytes(m, exps[i], 0, &in[i], &out[i], &row_bytes[i]);
        if (in[i] != LAT || out[i] != LAT) {
            fprintf(stderr, "ds4: HY4-Flash expert layout is not the latent's at layer %u\n", il);
            return false;
        }
    }
    const char *step = NULL;
#define HY4_STEP(name, call) do { if (!(call)) { step = name; goto failed; } } while (0)
    const ds4_gpu_moe_tail t = {g->moe, tail_swiglu ? g->shared_gate : NULL, tail_swiglu ? g->shared_up : NULL,
                                tail_swiglu ? g->shared_mid : NULL, tail_swiglu ? LAT : 0u};
    bool sum_done = false, tail_done = false;
    if (hy4_moe_per_row()) {
        HY4_STEP("expert pair per row", hy4_experts_per_row(g, m, l, il, rows, row_bytes));
    } else {
        ds4_gpu_tensor *part = g->tp_world >= 2u ? hy4_tp_partial(g, il, DS4_TP_GATE_FFN, rows) : g->moe_exact;
        HY4_STEP("expert pairs", hy4_expert_pairs(g, part, m, l, il, rows, x, row_bytes, tail ? &t : NULL,
                                                  &sum_done, &tail_done));
        if (g->tp_world >= 2u) {
            HY4_STEP("expert gate", hy4_tp_ffn_gate(g, il, rows));
        } else if (!sum_done) {
            HY4_STEP("expert sum", ds4_gpu_core_moe_exact_to_f32_compact_tensor(g->moe, g->moe_exact, rows, LAT));
        }
    }
    if (tail_swiglu && !tail_done)
        HY4_STEP("shared SwiGLU", ds4_gpu_swiglu_tensor(g->shared_mid, g->shared_gate, g->shared_up, LAT, 0.0f,
                                                        1.0f));
    return true;
failed:
    fprintf(stderr, "ds4: HY4-Flash %s failed at layer %u (%u rows)\n", step, il, rows);
    return false;
#undef HY4_STEP
}

static bool hy4_router_one(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
                           const ds4_gpu_tensor *router, const ds4_model *m, const ds4_layer_weights *l) {
    return ds4_gpu_router_sigmoid_select_tensor(selected, weights, probs, m->map, m->size,
                                                l->ffn_exp_probs_b->abs_offset, router, HY4_N_EXPERT,
                                                HY4_N_EXPERT_USED, g_ds4_shape.expert_weight_scale) != 0;
}

static bool hy4_router(struct ds4_hy4_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t rows,
                       ds4_gpu_tensor *selected, ds4_gpu_tensor *weights) {
    if (rows == 1u) return hy4_router_one(selected, weights, g->router_probs, g->router, m, l);
    return ds4_gpu_router_sigmoid_select_batch_tensor(selected, weights, g->router_probs, m->map, m->size,
                                                      l->ffn_exp_probs_b->abs_offset, g->router, HY4_N_EXPERT,
                                                      HY4_N_EXPERT_USED, g_ds4_shape.expert_weight_scale,
                                                      rows) != 0;
}

static bool hy4_layer_ffn_body(struct ds4_hy4_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t rows,
                               const hy4_batch_steering *batch) {
    const uint32_t E = HY4_N_EMBD, FF = HY4_N_FF_EXP;
    const char *step = NULL;
    hy4_xin xin = {0};
    const ds4_gpu_tensor *shared = NULL;
#define HY4_STEP(name, call) do { if (!(call)) { step = name; goto failed; } } while (0)
    HY4_STEP("feed-forward four-stream read", hy4_hc_read_in(g, m, l, true, rows));
    if (il < HY4_N_LEADING_DENSE) {
        HY4_STEP("dense gate and up", hy4_dense_swiglu(g, m, l->ffn_gate, l->ffn_up, g->normed, g->shared_gate,
                                                       g->shared_up, g->shared_mid, HY4_N_FF_DENSE, rows));
        HY4_STEP("dense down", hy4_dense(g, g->ffn_out, m, l->ffn_down, g->shared_mid, rows));
    } else {
        const uint32_t join_max = g->rows_exact ? 16u : 8u;
        const bool join = rows <= join_max && !hy4_tp_expert_servers(g);
        const bool tail = hy4_moe_tail() && g->tp_world < 2u && !hy4_moe_per_row() && rows <= join_max;
        const bool tail_swiglu = rows == 1u && join && tail;
        HY4_STEP("expert inputs", hy4_xin_take(g, il, rows, false, &xin));
        bool prefill_shared_done = false;
        if (join) {
            ds4_gpu_tensor *const outs[3] = {xin.lat, g->shared_gate, g->shared_up};
            const ds4_tensor *const ws[3] = {l->ffn_latent_down, l->ffn_gate_shexp, l->ffn_up_shexp};
            const int cg_f1 = rows <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
            const bool f1_ok = hy4_dense_join(g, m, 3u, outs, ws, g->normed, rows) &&
                               hy4_dense(g, g->router, m, l->ffn_gate_inp, g->normed, rows);
            ds4_gpu_concurrent_group_end(cg_f1);
            HY4_STEP("latent down, shared gate, up and router", f1_ok);
            if (!tail_swiglu) {
                const int cg_f2 = rows <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
                const bool f2_ok = ds4_gpu_swiglu_tensor(g->shared_mid, g->shared_gate, g->shared_up,
                                                         rows * FF, 0.0f, 1.0f) != 0 &&
                                   hy4_router(g, m, l, rows, xin.sel, xin.wts);
                ds4_gpu_concurrent_group_end(cg_f2);
                HY4_STEP("shared SwiGLU and router", f2_ok);
            } else {
                HY4_STEP("router", hy4_router(g, m, l, rows, xin.sel, xin.wts));
            }
        } else if (!g->rows_exact && g->tp_world < 2u) {
            ds4_gpu_tensor *const outs[3] = {xin.lat, g->shared_gate, g->shared_up};
            const ds4_tensor *const ws[3] = {l->ffn_latent_down, l->ffn_gate_shexp, l->ffn_up_shexp};
            HY4_STEP("latent down and shared gate/up", hy4_dense_join(g, m, 3u, outs, ws, g->normed, rows));
            HY4_STEP("shared SwiGLU", ds4_gpu_swiglu_tensor(g->shared_mid, g->shared_gate, g->shared_up,
                                                            rows * FF, 0.0f, 1.0f) != 0);
            HY4_STEP("router projection", hy4_dense(g, g->router, m, l->ffn_gate_inp, g->normed, rows));
            HY4_STEP("router", hy4_router(g, m, l, rows, xin.sel, xin.wts));
            prefill_shared_done = true;
        } else {
            HY4_STEP("latent down", hy4_dense(g, xin.lat, m, l->ffn_latent_down, g->normed, rows));
            HY4_STEP("router projection", hy4_dense(g, g->router, m, l->ffn_gate_inp, g->normed, rows));
            HY4_STEP("router", hy4_router(g, m, l, rows, xin.sel, xin.wts));
        }
        if (hy4_tp_expert_servers(g)) HY4_STEP("expert inputs gate", hy4_tp_xin_gate(g, il, rows));
        HY4_STEP("routed experts", hy4_experts(g, m, l, il, rows, &xin, tail, tail_swiglu));
        hy4_xin_drop(&xin);
        if (join) {
            ds4_gpu_tensor *const outs[2] = {g->ffn_out, g->shared_down};
            const ds4_tensor *const ws[2] = {l->ffn_latent_up, l->ffn_down_shexp};
            const ds4_gpu_tensor *const xs[2] = {g->moe, g->shared_mid};
            HY4_STEP("expert up and shared down", hy4_dense_join_each(g, m, 2u, outs, ws, xs, rows));
        } else {
            HY4_STEP("expert up projection", hy4_dense(g, g->ffn_out, m, l->ffn_latent_up, g->moe, rows));
            if (!prefill_shared_done)
                HY4_STEP("shared gate and up", hy4_dense_swiglu(g, m, l->ffn_gate_shexp, l->ffn_up_shexp, g->normed,
                                                                g->shared_gate, g->shared_up, g->shared_mid, FF, rows));
            HY4_STEP("shared down", hy4_dense(g, g->shared_down, m, l->ffn_down_shexp, g->shared_mid, rows));
        }
        if (hy4_decode_fold()) shared = g->shared_down;
        else HY4_STEP("shared expert add", ds4_gpu_add_tensor(g->ffn_out, g->ffn_out, g->shared_down, rows * E));
    }
    HY4_STEP("post feed-forward norm", hy4_post(g, m, l, l->post_ffw_norm, g->ffn_out, shared, il, rows, false, batch));
    return true;
failed:
    hy4_xin_drop(&xin);
    fprintf(stderr, "ds4: HY4-Flash %s failed at layer %u (%u rows)\n", step, il, rows);
    return false;
#undef HY4_STEP
}

static bool hy4_layer_ffn(struct ds4_hy4_graph *g, const ds4_model *m,
                          const ds4_layer_weights *l, uint32_t il, uint32_t rows, const hy4_batch_steering *batch) {
    if (hy4_layer_ffn_body(g, m, l, il, rows, batch)) return true;
    fprintf(stderr, "ds4: HY4-Flash feed-forward failed at layer %u (%u rows, %s)\n",
            il, rows, il < HY4_N_LEADING_DENSE ? "dense" : "latent experts");
    return false;
}

static bool hy4_engram_decode_block(const uint8_t *raw, float *out, const void *ctx) {
    (void)ctx;
    for (uint32_t i = 0; i < HY4_N_PLE_HEAD_DIM; i++) {
        if ((raw[i] & 0x7fu) == 0x7fu) {
            errno = EDOM;
            return false;
        }
        out[i] = ds4_e4m3fn_value(raw[i]);
    }
    return true;
}

static bool hy4_layer_engram_body(struct ds4_hy4_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    const uint32_t e = hy4_engram_module(il);
    if (e >= HY4_N_ENGRAM_TABLES || !g->eng_val[e]) return false;
    if (!ds4_gpu_hy4_engram_lookup_tensor(g->eng_k, g->eng_val[e], m->map, m->size,
                                          l->engram_lookup_norm->abs_offset, g->eng_valid[e],
                                          HY4_N_PLE_COLS, HY4_N_PLE_HEAD_DIM, rows)) return false;
    if (!hy4_dense(g, g->eng_out, m, l->engram_kv, g->eng_k, rows)) return false;
    if (!ds4_gpu_core_add_row_bias_f32_tensor(g->eng_out, m->map, m->size, l->engram_kv_b->abs_offset,
                                             rows, HY4_N_EMBD * (HY4_N_HC + 1u))) return false;
    if (!ds4_gpu_hy4_engram_gate_tensor(g->eng_gate, g->x, g->eng_out, m->map, m->size,
                                        l->engram_gate->abs_offset,
                                        HY4_N_EMBD, HY4_N_HC, rows)) return false;
    return ds4_gpu_hy4_engram_delta_tensor(g->x, g->eng_out, g->eng_gate, g->eng_any[e], m->map, m->size,
                                           l->engram_pre_gamma->abs_offset,
                                           l->engram_hc_scale->abs_offset,
                                           HY4_N_EMBD, HY4_N_HC, rows) != 0;
}

static bool hy4_layer_engram(struct ds4_hy4_graph *g, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t pos0, uint32_t rows) {
    g->seam_fn = NULL;
    g->seam_read = NULL;
    if (hy4_layer_engram_body(g, m, l, il, rows)) return true;
    fprintf(stderr, "ds4: HY4-Flash Engram table failed at layer %u (%u rows from %u)\n",
            il, rows, pos0);
    return false;
}

static bool hy4_head_bound(const ds4_weights *w) {
    if (weights_hy4_output_head(w)) return true;
    fprintf(stderr, "ds4: HY4-Flash's head is not bound on this slice\n");
    return false;
}

static const char *hy4_head_mix(struct ds4_hy4_graph *g, const ds4_weights *w, const ds4_model *m, uint32_t rows) {
    if (!ds4_gpu_rms_norm_plain_rows_tensor(g->flat, g->x, HY4_N_HC * HY4_N_EMBD, rows, g_ds4_shape.rms_eps))
        return "head norm";
    if (!hy4_dense(g, g->router, m, w->output_hc_fn, g->flat, rows)) return "head gate mix";
    if (!ds4_gpu_hy4_hc_out_tensor(g->split, g->router, m->map, m->size, w->output_hc_scale->abs_offset,
                                   w->output_hc_base->abs_offset, HY4_N_EMBD, HY4_N_HC, rows)) return "head gate";
    if (!ds4_gpu_hc_weighted_sum_rows_tensor(g->pre, HY4_N_EMBD * sizeof(float), g->x, g->split,
                                             (uint64_t)HY4_N_HC * sizeof(float), HY4_N_EMBD, HY4_N_HC, rows))
        return "head sum";
    return NULL;
}

static const char *hy4_head_project(struct ds4_hy4_graph *g, const ds4_weights *w, const ds4_model *m,
                                    uint32_t first, uint32_t n, ds4_gpu_tensor *normed, ds4_gpu_tensor *out) {
    const uint64_t E = (uint64_t)HY4_N_EMBD * sizeof(float);
    ds4_gpu_tensor *rows = ds4_gpu_tensor_view(g->pre, (uint64_t)first * E, (uint64_t)n * E);
    const char *step = !rows ? "head row view"
        : !hy4_norm(normed, rows, m, w->output_norm, HY4_N_EMBD, n) ? "head output norm"
        : !hy4_dense(g, out, m, w->output, normed, n) ? "head projection" : NULL;
    if (rows) ds4_gpu_tensor_free(rows);
    return step;
}

static bool hy4_head_steps(struct ds4_hy4_graph *g, ds4_engine *e, uint32_t rows, uint32_t n_out) {
    const ds4_weights *w = &e->weights;
    if (!hy4_head_bound(w)) return false;
    const bool all = n_out > 1u;
    const char *step = hy4_head_mix(g, w, &e->model, rows);
    if (!step)
        step = hy4_head_project(g, w, &e->model, rows - n_out, n_out, all ? g->df->hidden : g->normed,
                                all ? g->df->logits : g->logits);
    if (!step && !all && g->df && g->df->snap &&
        !ds4_gpu_tensor_copy(g->df->hidden, 0, g->normed, 0, (uint64_t)HY4_N_EMBD * sizeof(float)))
        step = "drafter hidden copy";
    if (step) {
        fprintf(stderr, "ds4: HY4-Flash %s failed (%u rows)\n", step, rows);
        return false;
    }
    return true;
}

static void hy4_logits_check(struct ds4_hy4_graph *g, uint32_t pos, const float *logits) {
    uint32_t bad = 0;
    for (uint32_t v = 0; v < DS4_N_VOCAB; v++) bad += !isfinite(logits[v]);
    if (bad && !g->check_finite) {
        fprintf(stderr, "ds4: HY4-Flash: %u of %u logits are not finite at position %u; "
                        "the next step names the first layer that is not\n",
                bad, (uint32_t)DS4_N_VOCAB, pos);
        g->check_finite = true;
    }
}

static bool hy4_head_logits(struct ds4_hy4_graph *g, uint32_t pos0, uint32_t rows, uint32_t n_out, float *logits) {
    const uint64_t n = (uint64_t)n_out * DS4_N_VOCAB;
    if (!ds4_gpu_tensor_read(n_out > 1u ? g->df->logits : g->logits, 0, logits, n * sizeof(float))) {
        fprintf(stderr, "ds4: HY4-Flash head logits read failed (%u rows)\n", rows);
        return false;
    }
    for (uint32_t r = 0; r < n_out; r++)
        hy4_logits_check(g, pos0 + rows - n_out + r, logits + (uint64_t)r * DS4_N_VOCAB);
    return true;
}

static bool hy4_finite_wanted(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_HY4_FINITE") != NULL;
    return on != 0;
}

static bool hy4_finite_check(struct ds4_hy4_graph *g, const uint32_t *pos, uint32_t pos0, uint32_t rows, uint32_t il,
                             const char *after, bool *reported, uint32_t *bad_row) {
    if (*reported) return true;
    if (!ds4_gpu_end_commands()) return false;
    const uint64_t row = (uint64_t)HY4_N_HC * HY4_N_EMBD, n = (uint64_t)rows * row;
    float *x = malloc((size_t)n * sizeof(float));
    bool ok = x && ds4_gpu_tensor_read(g->x, 0, x, n * sizeof(float)) != 0;
    for (uint64_t i = 0; ok && i < n; i++) {
        if (isfinite(x[i])) continue;
        const uint32_t r = (uint32_t)(i / row), rest = (uint32_t)(i % row);
        fprintf(stderr, "ds4: HY4-Flash first non-finite stream value at layer %u after %s: position %u, "
                        "stream %u, column %u is %g (row %u of %u)\n",
                il, after, pos ? pos[r] : pos0 + r, rest / HY4_N_EMBD, rest % HY4_N_EMBD, (double)x[i], r, rows);
        if (bad_row) *bad_row = r;
        *reported = true;
        break;
    }
    free(x);
    return ok && ds4_gpu_begin_commands() != 0;
}

static void hy4_state_pack(const struct ds4_hy4_graph *g, uint32_t *w);

static bool hy4_encode_experts(struct ds4_hy4_graph *g, const ds4_engine *e, uint32_t rows, uint32_t pos0,
                               uint32_t layer_start, uint32_t layer_end) {
    bool ok = true;
    for (uint32_t il = layer_start; ok && il <= layer_end && il < DS4_N_LAYER; il++) {
        if (!(hy4_tp_layer_gates(il) & (1u << DS4_TP_GATE_FFN))) continue;
        hy4_xin xin = {0};
        ok = hy4_tp_xin_gate(g, il, rows) && hy4_xin_take(g, il, rows, true, &xin) &&
             hy4_experts(g, &e->model, &e->weights.layer[il], il, rows, &xin, false, false);
        hy4_xin_drop(&xin);
        if (!ok) fprintf(stderr, "ds4: HY4-Flash expert server failed at layer %u (%u rows, first position %u)\n",
                         il, rows, pos0);
    }
    return ok;
}

static bool hy4_forward_experts(struct ds4_hy4_graph *g, ds4_engine *e, uint32_t rows, uint32_t pos0,
                                uint32_t layer_start, uint32_t layer_end) {
    const bool tp_window = hy4_tp_window_wanted(g, rows, layer_start, layer_end);
    if (tp_window && !hy4_tp_window_begin(g, rows, layer_start, layer_end)) return false;
    if (!ds4_gpu_begin_commands()) {
        fprintf(stderr, "ds4: HY4-Flash could not open a command batch\n");
        if (tp_window) (void)hy4_tp_window_end();
        return false;
    }
    g->rows_exact = rows == 1u;
    bool ok = hy4_encode_experts(g, e, rows, pos0, layer_start, layer_end);
    if (!ds4_gpu_end_commands()) {
        if (ok) fprintf(stderr, "ds4: HY4-Flash's expert command batch failed at layer %u\n", layer_end);
        ok = false;
    }
    if (!ok) (void)ds4_gpu_synchronize();
    if (tp_window && !hy4_tp_window_end()) ok = false;
    if (!ok) return false;
    g->pos = pos0 + rows;
    g->tp_last_rows = rows;
    g->valid = true;
    return true;
}

static bool hy4_embed_tokens_upload(struct ds4_hy4_graph *g, const int *tokens, uint32_t rows) {
    if (rows == 1u) {
        const uint32_t id = (uint32_t)*tokens;
        if (!ds4_gpu_tensor_write(g->tok_ids, 0, &id, sizeof(id))) {
            fprintf(stderr, "ds4: HY4-Flash could not write the token id\n");
            return false;
        }
        return true;
    }
    uint32_t ids[HY4_ROWS_MAX];
    if (rows > HY4_ROWS_MAX) {
        fprintf(stderr, "ds4: HY4-Flash cannot embed %u rows at once\n", rows);
        return false;
    }
    for (uint32_t r = 0; r < rows; r++) ids[r] = (uint32_t)tokens[r];
    if (!ds4_gpu_tensor_write(g->tok_ids, 0, ids, (uint64_t)rows * sizeof(ids[0]))) {
        fprintf(stderr, "ds4: HY4-Flash could not write %u token ids\n", rows);
        return false;
    }
    return true;
}

static bool hy4_embed_tokens(struct ds4_hy4_graph *g, const ds4_engine *e, const int *tokens, uint32_t rows) {
    const ds4_model *m = &e->model;
    const ds4_tensor *t = e->weights.token_embd;
    if (!g->held_encode && !hy4_embed_tokens_upload(g, tokens, rows)) return false;
    if (rows > HY4_ROWS_MAX) return false;
    if (ds4_gpu_embed_tokens_quant_tensor(g->emb, g->tok_ids, m->map, m->size, t->abs_offset, t->type, DS4_N_VOCAB,
                                          rows, HY4_N_EMBD))
        return true;
    fprintf(stderr, "ds4: HY4-Flash embedding failed (%u rows, token type %u)\n", rows, t->type);
    return false;
}

static bool hy4_place_image_rows(struct ds4_hy4_graph *g, ds4_gpu_tensor *emb, uint32_t at, uint32_t pos0,
                                 uint32_t rows) {
    if (!g->vis_span_count) return true;
    ds4_gpu_tensor *dst = at ? ds4_gpu_tensor_view(emb, (uint64_t)at * HY4_N_EMBD * sizeof(float),
                                                   (uint64_t)rows * HY4_N_EMBD * sizeof(float)) : emb;
    const bool ok = dst && ds4_vision_place_rows(g->vis_spans, g->vis_span_count, pos0, rows, HY4_N_EMBD, false, dst,
                                                 "HY4-Flash");
    if (dst && dst != emb) ds4_gpu_tensor_free(dst);
    return ok;
}

static bool hy4_spread_embedding(struct ds4_hy4_graph *g, uint32_t rows) {
    if (ds4_gpu_repeat_hc_rows_tensor(g->x, g->emb, rows, HY4_N_EMBD, HY4_N_HC)) return true;
    fprintf(stderr, "ds4: HY4-Flash could not spread the embedding over %d streams\n", HY4_N_HC);
    return false;
}

static bool hy4_outputs_logits(const struct ds4_hy4_graph *g, uint32_t layer_end) {
    return !g->tp_experts_only && layer_end + 1u == HY4_N_TRUNK;
}

static bool hy4_forward_impl(struct ds4_hy4_graph *g, ds4_engine *e, const int *tokens,
                             uint32_t rows, uint32_t pos0, uint32_t layer_start, uint32_t layer_end,
                             const float *input_hc, float *output_hc, float *logits,
                             bool gpu_verify_argmax, int32_t *argmax_out) {
    if (g->tp_experts_only) return hy4_forward_experts(g, e, rows, pos0, layer_start, layer_end);
    const bool held = g->held_encode;
    hy4_dfly_state *df = g->df;
    const uint32_t n_out = df && df->verify ? rows : 1u;
    const bool want_argmax = gpu_verify_argmax && df && df->verify && n_out > 1u &&
                             hy4_outputs_logits(g, layer_end);
    const bool want_logits = logits && hy4_outputs_logits(g, layer_end);
    const bool want_head = want_logits || want_argmax;
    const double started = now_sec();
    const ds4_weights *w = &e->weights;
    const ds4_model *m = &e->model;
    if (df) {
        df->snap = 0;
        df->snap_rows = 0;
        df->batch_snap = false;
    }
    int32_t tail[HY4_N_PLE_NGRAM - 1];
    if (pos0 == 0)
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) tail[i] = DS4_ENGRAM_DEAD;
    else
        memcpy(tail, g->eng_tail, sizeof(tail));
    const bool has_engram = (tokens || held) && hy4_range_has_engram(layer_start, layer_end);
    const bool gpu_engram = has_engram && hy4_engram_gpu_wanted(e, g);
    const bool overlap = !held && !gpu_engram && g->tp_world < 2u && hy4_step_overlap();
    bool staged = !has_engram || held;
    const bool early = overlap && !staged && hy4_engram_early() && !hy4_engram_ahead_pending(g, pos0);
    if (!held && tokens && (!hy4_engram_ids_build(g, tokens, pos0, rows, 0, tail) ||
                            (!gpu_engram && !overlap && !staged && !hy4_engram_stage(g, m, pos0, rows)) ||
                            (early && !hy4_engram_early_start(g, m, rows)))) {
        fprintf(stderr, "ds4: HY4-Flash could not read the Engram rows for %u rows from %u\n", rows, pos0);
        hy4_engram_early_drop(g->eng_early);
        return false;
    }
    if (!gpu_engram && !overlap) staged = true;
    uint32_t first_engram = UINT32_MAX;
    for (uint32_t il = layer_start; early && first_engram == UINT32_MAX && il <= layer_end && il < DS4_N_LAYER; il++)
        if (ds4_hy4_layer_has_engram(il)) first_engram = il;
    g->rows_exact = rows == 1u;
    g->seam_fn = g->seam_read = NULL;
    g->step_rows = 0;
    g->eng_gpu_used = false;
    if (pos0 == 0)
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) g->eng_tail[i] = DS4_ENGRAM_DEAD;
    hy4_state_pack(g, g->step_before);
    if (!hy4_positions(g, g, 0, pos0, rows)) {
        fprintf(stderr, "ds4: HY4-Flash could not lay out the positions of %u rows from %u\n", rows, pos0);
        hy4_engram_early_drop(g->eng_early);
        return false;
    }
    if (!held) ds4_gpu_hy4_attention_counters_reset();
    const bool tp_window = !held && hy4_tp_window_wanted(g, rows, layer_start, layer_end);
    if (tp_window && !hy4_tp_window_begin(g, rows, layer_start, layer_end)) {
        hy4_engram_early_drop(g->eng_early);
        return false;
    }
    if (!held && !ds4_gpu_begin_commands()) {
        fprintf(stderr, "ds4: HY4-Flash could not open a command batch\n");
        if (tp_window) (void)hy4_tp_window_end();
        hy4_engram_early_drop(g->eng_early);
        return false;
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    int hy4_ssd_prefill_stage __attribute__((cleanup(hy4_ssd_prefill_stage_cleanup))) = 0;
    uint32_t hy4_stage_prefetched = UINT32_MAX;
    bool hy4_stage_on = !held && e->ssd_streaming && g->tp_world < 2u && !g->tp_experts_only &&
        rows >= HY4_MOE_TILES_MIN_ROWS && !g->rows_exact && !(df && df->verify) &&
        !hy4_moe_per_row() && hy4_moe_tiles() && e->ssd_streaming_prefill_headroom_bytes != 0 &&
        ds4_gpu_ssd_prefill_prefetch_enabled() && getenv("DS4_SSD_PREFILL_FORCE_FAIL") == NULL;
#endif
    if (df) df->snap = df->drafts && want_head ? n_out : 0u;
    bool ok = true;
    if (layer_start == 0) {
        ok = hy4_embed_tokens(g, e, tokens, rows);
        if (ok && !hy4_place_image_rows(g, g->emb, 0, pos0, rows)) {
            ok = false;
            fprintf(stderr, "ds4: HY4-Flash could not place the image rows of %u rows from %u\n", rows, pos0);
        }
        ok = ok && hy4_spread_embedding(g, rows);
    } else if (input_hc) {
        if (!ds4_gpu_tensor_write(g->x, 0, input_hc, (uint64_t)rows * HY4_N_HC * HY4_N_EMBD * sizeof(float))) ok = false;
    }
    if (ok && gpu_engram) {
        if (!hy4_engram_stage_gpu(g, m, rows)) {
            fprintf(stderr, "ds4: HY4-Flash could not read the Engram rows for %u rows from %u\n", rows, pos0);
            ok = false;
        } else {
            staged = true;
        }
    }
    bool reported = false;
    const bool finite = !held && (hy4_finite_wanted() || g->check_finite);
    const bool flush = !held && g->tp_world < 2u && hy4_layer_flush();
    for (uint32_t il = layer_start; ok && il <= layer_end && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!staged && ds4_hy4_layer_has_engram(il)) {
            if (early ? !hy4_engram_early_take(g, m, hy4_engram_module(il), rows) : !hy4_engram_stage(g, m, pos0, rows)) {
                fprintf(stderr, "ds4: HY4-Flash could not read the Engram rows for %u rows from %u\n", rows, pos0);
                ok = false;
                break;
            }
            staged = !early;
        }
        if (ds4_hy4_layer_has_engram(il) && !hy4_layer_engram(g, m, l, il, pos0, rows)) { ok = false; break; }
        if (finite && !hy4_finite_check(g, NULL, pos0, rows, il, "Engram", &reported, NULL)) { ok = false; break; }
        if (!hy4_hc_read_in(g, m, l, false, rows)) {
            fprintf(stderr, "ds4: HY4-Flash hyper-connection read failed at layer %u\n", il);
            ok = false;
            break;
        }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        bool hy4_staged_here = false;
        if (hy4_stage_on && hy4_ssd_prefill_stage_eligible(e, g, l, il, rows)) {
            if (hy4_stage_prefetched != il) {
                if (hy4_ssd_prefill_stage_submit(e, il)) hy4_stage_prefetched = il;
                else { ds4_gpu_ssd_prefill_stage_release(); hy4_stage_on = false; }
            }
            if (hy4_stage_on && hy4_stage_prefetched == il) {
                ds4_gpu_ssd_prefill_stage stage;
                if (ds4_gpu_ssd_prefill_stage_wait(il) && ds4_gpu_ssd_prefill_stage_get(il, &stage)) {
                    hy4_ssd_prefill_stage = 1;
                    hy4_staged_here = true;
                } else {
                    ds4_gpu_ssd_prefill_stage_release();
                    hy4_stage_on = false;
                }
            }
            hy4_stage_prefetched = UINT32_MAX;
            if (hy4_stage_on && hy4_staged_here && il < layer_end &&
                hy4_ssd_prefill_stage_overlap_on() &&
                hy4_ssd_prefill_stage_eligible(e, g, &w->layer[il + 1u], il + 1u, rows) &&
                hy4_ssd_prefill_stage_submit(e, il + 1u)) {
                hy4_stage_prefetched = il + 1u;
            }
        } else {
            hy4_stage_prefetched = UINT32_MAX;
        }
#endif
        if (!hy4_layer_attention(g, m, l, il, pos0, rows)) { ok = false; break; }
        if (finite && !hy4_finite_check(g, NULL, pos0, rows, il, "attention", &reported, NULL)) { ok = false; break; }
        if (!hy4_layer_ffn(g, m, l, il, rows, NULL)) { ok = false; break; }
        if (finite && !hy4_finite_check(g, NULL, pos0, rows, il, "feed-forward", &reported, NULL)) {
            ok = false;
            break;
        }
        if (flush && il < layer_end && (ds4_core_commit_after(il, layer_start, HY4_FLUSH_LAYERS) ||
                                        (overlap && (il == layer_start || il == first_engram ||
                                                     (early && ds4_hy4_layer_has_engram(il))))) &&
            !ds4_gpu_flush_commands()) {
            fprintf(stderr, "ds4: HY4-Flash could not commit its batch after layer %u\n", il);
            ok = false;
            break;
        }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        if (ok && hy4_staged_here) {
            ok = hy4_ssd_prefill_stage_seed(g, e, il, rows) &&
                 ds4_gpu_wait_committed() && glm_graph_begin_commands_if_needed();
        }
#endif
    }
    if (ok && want_head && !hy4_head_steps(g, e, rows, n_out)) ok = false;
    if (ok && want_argmax && !ds4_gpu_core_argmax_rows_tensor(df->argmax, df->logits, DS4_N_VOCAB, n_out)) {
        fprintf(stderr, "ds4: HY4-Flash verify argmax failed (%u rows)\n", n_out);
        ok = false;
    }
    if (held) {
        if (df) {
            df->snap_pos0 = pos0 + rows - df->snap;
            df->snap_rows = ok ? df->snap : 0u;
            df->snap = 0;
        }
        if (!ok) {
            g->eng_gpu_used = false;
            return false;
        }
        g->pos = pos0 + rows;
        hy4_state_pack(g, g->step_after);
        g->step_pos = pos0;
        g->step_rows = rows;
        g->tp_last_rows = rows;
        g->valid = true;
        return true;
    }
    if (!ds4_gpu_end_commands()) {
        if (ok) fprintf(stderr, "ds4: HY4-Flash's command batch failed at layer %u\n", layer_end);
        ok = false;
    }
    if (!ok) (void)ds4_gpu_synchronize();
    if (tp_window && !hy4_tp_window_end()) ok = false;
    if (ok && !hy4_engram_gpu_ok(g)) ok = false;
    g->eng_gpu_used = false;
    if (df) {
        df->snap_pos0 = pos0 + rows - df->snap;
        df->snap_rows = ok ? df->snap : 0u;
        df->snap = 0;
    }
    if (!ok) {
        hy4_engram_early_drop(g->eng_early);
        return false;
    }
    if (tokens) memcpy(g->eng_tail, tail, sizeof(tail));
    g->pos = pos0 + rows;
    hy4_state_pack(g, g->step_after);
    g->step_pos = pos0;
    g->step_rows = rows;
    g->tp_last_rows = rows;
    g->valid = true;
    power_sleep(now_sec() - started, g->power);
    if (output_hc) {
        if (!ds4_gpu_tensor_read(g->x, 0, output_hc, (uint64_t)rows * HY4_N_HC * HY4_N_EMBD * sizeof(float)))
            return false;
    }
    if (want_argmax && argmax_out) {
        if (!ds4_gpu_tensor_read(df->argmax, 0, argmax_out, (uint64_t)n_out * sizeof(int32_t))) return false;
        for (uint32_t r = 0; r < n_out; r++)
            if (argmax_out[r] < 0 || (uint32_t)argmax_out[r] >= DS4_N_VOCAB) return false;
    }
    if (want_logits) return hy4_head_logits(g, pos0, rows, n_out, logits);
    return true;
}

static bool hy4_forward(struct ds4_hy4_graph *g, ds4_engine *e, const int *tokens,
                        uint32_t rows, uint32_t pos0, uint32_t layer_start, uint32_t layer_end,
                        const float *input_hc, float *output_hc, float *logits) {
    return hy4_forward_impl(g, e, tokens, rows, pos0, layer_start, layer_end,
                            input_hc, output_hc, logits, false, NULL);
}

static int hy4_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                            uint32_t layer_start, uint32_t layer_end, const float *input_hc, float *output_hc,
                            bool output_logits, float *logits, char *err, size_t errlen);

static int hy4_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                          uint32_t layer_start, uint32_t layer_end, const float *input_hc,
                          float *output_hc, bool output_logits, float *logits,
                          char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) {
        snprintf(err, errlen, "HY4-Flash graph is not initialized");
        return 1;
    }
    const bool upper = input_hc && layer_start > g->layer_start && layer_start <= g->layer_end &&
                       layer_end == g->layer_end;
    if ((layer_start != g->layer_start && !upper) || layer_end != g->layer_end) {
        snprintf(err, errlen, "requested HY4-Flash layer slice %u:%u does not match the loaded slice %u:%u",
                 layer_start, layer_end, g->layer_start, g->layer_end);
        s->checkpoint_valid = false;
        return 1;
    }
    if (g->pos != pos0) {
        snprintf(err, errlen, "HY4-Flash layer-slice position mismatch: have %u want %u", g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (!tokens || n_tokens == 0) {
        snprintf(err, errlen, "HY4-Flash layer-slice chunk is empty");
        return 1;
    }
    if (g->df && layer_start == g->layer_start && ds4_session_stage_verifies(s, n_tokens))
        return ds4_session_stage_verify(s, tokens, n_tokens, pos0, layer_start, layer_end, input_hc, output_hc,
                                        output_logits, logits, err, errlen);
    const uint64_t width = (uint64_t)HY4_N_HC * HY4_N_EMBD;
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    bool ok = true;
    for (uint32_t done = 0; ok && done < n_tokens;) {
        const uint32_t count = n_tokens - done < g->cap ? n_tokens - done : g->cap;
        const bool last = done + count == n_tokens;
        ok = hy4_forward(g, s->engine, tokens + done, count, pos0 + done, layer_start, layer_end,
                         input_hc ? input_hc + (uint64_t)done * width : NULL,
                         output_hc ? output_hc + (uint64_t)done * width : NULL,
                         last && output_logits ? logits : NULL);
        if (ok) ds4_session_slice_commit_timeline(s, tokens + done, count);
        done += count;
    }
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    if (!ok) {
        snprintf(err, errlen, "HY4-Flash layer-slice forward failed at layers %u:%u", layer_start, layer_end);
        s->checkpoint_valid = false;
        g->valid = false;
        return 1;
    }
    return 0;
}

static void hy4_family_stage_read_ahead(ds4_session *s, uint32_t pos0, const int *tokens, uint32_t rows,
                                        uint32_t next_rows) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || (pos0 != 0u && g->pos != pos0) || g->layer_start != 0u || next_rows > g->cap ||
        hy4_engram_gpu_wanted(s->engine, g))
        return;
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    hy4_engram_read_ahead(g, &s->engine->model, pos0, tokens, rows, next_rows);
    g->vis_spans = NULL;
    g->vis_span_count = 0;
}

static int hy4_stage_reset(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
    ds4_spec_held_drop(&s->spec_held);
    if (s->hy4_graph) hy4_graph_reset(s->hy4_graph);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    return 0;
}

static int hy4_stage_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                 float *logits, char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    const uint64_t width = (uint64_t)HY4_N_HC * HY4_N_EMBD;
    if (!g || hidden_dim != width) {
        snprintf(err, errlen, "HY4-Flash output head: %s",
                 g ? "the hidden row is not the four streams' width" : "no graph");
        return 1;
    }
    bool ok = ds4_gpu_tensor_write(g->x, 0, last_hc, width * sizeof(float)) != 0 &&
              ds4_gpu_begin_commands() != 0;
    if (ok) {
        g->rows_exact = true;
        ok = hy4_head_steps(g, s->engine, 1, 1);
        ok = ds4_gpu_end_commands() != 0 && ok;
    }
    if (!ok || !hy4_head_logits(g, g->pos ? g->pos - 1u : 0u, 1, 1, logits)) {
        (void)ds4_gpu_synchronize();
        snprintf(err, errlen, "HY4-Flash output-head evaluation failed");
        return 1;
    }
    return 0;
}

static void hy4_state_pack(const struct ds4_hy4_graph *g, uint32_t *w) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) w[n++] = (uint32_t)g->eng_tail[i];
    w[n++] = (uint32_t)g->pos_delta;
    for (uint32_t i = 0; i < 3u; i++) w[n++] = g->open_pos3[i];
    w[n++] = g->mrope ? 1u : 0u;
}

static void hy4_state_unpack(struct ds4_hy4_graph *g, const uint32_t *w) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) g->eng_tail[i] = (int32_t)w[n++];
    g->pos_delta = (int32_t)w[n++];
    for (uint32_t i = 0; i < 3u; i++) g->open_pos3[i] = w[n++];
    g->mrope = w[n++] != 0;
}

static int hy4_payload_ring_io(FILE *fp, ds4_hy4_layer_cache *c, uint32_t il, uint32_t rows, bool write,
                               uint8_t *buf, uint64_t *remaining, char *err, size_t errlen) {
    const uint32_t n = hy4_payload_layer_rows(il, rows);
    const uint32_t first = (rows - n) % c->ring_rows;
    const uint32_t tail = first + n <= c->ring_rows ? n : c->ring_rows - first;
    ds4_gpu_tensor *ring[2] = {c->ring_latent, c->ring_rot};
    const uint64_t row_bytes[2] = {(uint64_t)HY4_N_KV_LORA * hy4_kv_elem(), (uint64_t)HY4_N_ROT * hy4_kv_elem()};
    for (int k = 0; k < 2; k++) {
        const uint64_t spans[2][2] = {{(uint64_t)first * row_bytes[k], (uint64_t)tail * row_bytes[k]},
                                      {0, (uint64_t)(n - tail) * row_bytes[k]}};
        for (int j = 0; j < 2; j++) {
            if (spans[j][1] == 0) continue;
            const int rc = write
                ? payload_write_tensor_span(fp, ring[k], spans[j][0], spans[j][1], buf, DS4_SESSION_IO_CHUNK,
                                            err, errlen)
                : payload_read_tensor_span(fp, ring[k], spans[j][0], spans[j][1], buf, DS4_SESSION_IO_CHUNK,
                                           remaining, err, errlen);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static int hy4_payload_layers_io(FILE *fp, struct ds4_hy4_graph *g, uint32_t layer_start, uint32_t layer_end,
                                 uint32_t rows, bool write, uint64_t *remaining, char *err, size_t errlen) {
    uint32_t state[HY4_PAYLOAD_STATE_WORDS];
    if (write) hy4_state_pack(g, state);
    int rc = write ? payload_write_bytes(fp, state, sizeof(state), err, errlen)
                   : payload_read_bytes(fp, state, sizeof(state), remaining, err, errlen);
    if (rc != 0) return rc;
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf) {
        payload_set_err(err, errlen, "out of memory moving HY4-Flash's KV rows");
        return 1;
    }
    const uint64_t pool_bytes = (uint64_t)(rows / HY4_POOL_RATIO) * HY4_N_INDEXER_HEAD_DIM * sizeof(float);
    for (uint32_t il = layer_start; rc == 0 && il <= layer_end; il++) {
        ds4_hy4_layer_cache *c = &g->layer[il];
        rc = hy4_payload_ring_io(fp, c, il, rows, write, buf, remaining, err, errlen);
        if (rc != 0 || !ds4_hy4_layer_is_sparse(il)) continue;
        rc = write
            ? payload_write_tensor_span(fp, c->pool, 0, pool_bytes, buf, DS4_SESSION_IO_CHUNK, err, errlen)
            : payload_read_tensor_span(fp, c->pool, 0, pool_bytes, buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0)
            rc = write
                ? payload_write_tensor_span(fp, c->pool_carry, 0, HY4_POOL_CARRY_BYTES, buf, DS4_SESSION_IO_CHUNK,
                                            err, errlen)
                : payload_read_tensor_span(fp, c->pool_carry, 0, HY4_POOL_CARRY_BYTES, buf, DS4_SESSION_IO_CHUNK,
                                           remaining, err, errlen);
    }
    free(buf);
    if (!write) g->step_rows = 0;
    if (rc == 0 && !write) hy4_state_unpack(g, state);
    return rc;
}

static bool hy4_payload_ready(const ds4_session *s) {
    const struct ds4_hy4_graph *g = s->hy4_graph;
    return g && !g->tp_experts_only && g->valid && s->checkpoint_valid && g->pos == (uint32_t)s->checkpoint.len &&
           g->pos > 0;
}

static uint64_t hy4_session_payload_bytes(ds4_session *s) {
    if (!hy4_payload_ready(s)) return 0;
    const struct ds4_hy4_graph *g = s->hy4_graph;
    return (uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + (uint64_t)g->pos * sizeof(uint32_t) +
           (uint64_t)DS4_N_VOCAB * sizeof(float) + hy4_payload_layers_bytes(g->layer_start, g->layer_end, g->pos);
}

static int hy4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    if (!hy4_payload_ready(s)) {
        payload_set_err(err, errlen, "HY4-Flash snapshot requires a valid checkpoint at the graph's position");
        return 1;
    }
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before HY4-Flash snapshot");
        return 1;
    }
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    hy4_payload_header(h, (uint32_t)s->ctx_size, s->prefill_cap, g->ctx, g->pos, DS4_N_VOCAB);
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    for (int i = 0; i < s->checkpoint.len; i++)
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen) != 0) return 1;
    if (ds4_session_payload_write_logits(s, fp, err, errlen) != 0) return 1;
    return hy4_payload_layers_io(fp, g, g->layer_start, g->layer_end, g->pos, true, NULL, err, errlen);
}

static int hy4_session_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) {
        payload_set_err(err, errlen, "HY4-Flash graph is not ready for restore");
        return 1;
    }
    hy4_dfly_forget(g);
    const uint32_t rows = h[7];
    if (!hy4_payload_header_ok(h, DS4_N_VOCAB)) {
        payload_set_err(err, errlen, "KV checkpoint was written by a different model family or shape");
        return 1;
    }
    if (rows == 0 || rows >= g->ctx || rows >= (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "KV checkpoint is longer than this session's context");
        return 1;
    }
    if (remaining != (uint64_t)rows * sizeof(uint32_t) + (uint64_t)DS4_N_VOCAB * sizeof(float) +
                         hy4_payload_layers_bytes(g->layer_start, g->layer_end, rows)) {
        payload_set_err(err, errlen, "HY4-Flash KV checkpoint is not the size its rows make");
        return 1;
    }
    token_vec checkpoint = {0};
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok = 0;
        if (payload_read_u32(fp, &tok, &remaining, err, errlen) != 0 || tok >= DS4_N_VOCAB) {
            token_vec_free(&checkpoint);
            if (tok >= DS4_N_VOCAB) payload_set_err(err, errlen, "KV checkpoint token id is outside the vocabulary");
            return 1;
        }
        token_vec_push(&checkpoint, (int)tok);
    }
    s->checkpoint_valid = false;
    ds4_session_discard_deferred_logits(s);
    int rc = ds4_session_payload_read_logits(s, fp, &remaining, err, errlen);
    if (rc == 0 && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before HY4-Flash restore");
        rc = 1;
    }
    if (rc == 0 && g->tp_experts_only) {
        uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
        rc = payload_skip_bytes(fp, remaining, buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
        free(buf);
    } else if (rc == 0) {
        rc = hy4_payload_layers_io(fp, g, g->layer_start, g->layer_end, rows, false, &remaining, err, errlen);
    }
    if (rc != 0) {
        token_vec_free(&checkpoint);
        hy4_graph_reset(g);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->valid = true;
    token_vec_free(&s->checkpoint);
    s->checkpoint = checkpoint;
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    return 0;
}

static bool hy4_stage_payload_ready(const ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    const struct ds4_hy4_graph *g = s->hy4_graph;
    return hy4_payload_ready(s) && layer_start == g->layer_start && layer_end == g->layer_end;
}

static uint64_t hy4_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    if (!hy4_stage_payload_ready(s, layer_start, layer_end)) return 0;
    return (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t) +
           hy4_payload_layers_bytes(layer_start, layer_end, s->hy4_graph->pos);
}

static int hy4_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                  char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!hy4_stage_payload_ready(s, layer_start, layer_end)) {
        if (errlen)
            snprintf(err, errlen, "HY4-Flash stage has no complete frontier for this layer snapshot "
                     "(graph %s, valid %d, at %u of %d tokens, slice %u:%u asked %u:%u)",
                     g ? "ready" : "missing", s->checkpoint_valid, g ? g->pos : 0u, s->checkpoint.len,
                     g ? g->layer_start : 0u, g ? g->layer_end : 0u, layer_start, layer_end);
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before HY4-Flash layer snapshot");
        return 1;
    }
    const ds4_stage_shard_header h = {
        .tag = hy4_payload_tag(), .ctx = (uint32_t)s->ctx_size, .prefill_cap = s->prefill_cap,
        .graph_ctx = g->ctx, .rows = g->pos, .layer_start = layer_start, .layer_end = layer_end,
    };
    if (ds4_stage_shard_write(fp, &h, err, errlen) != 0) return 1;
    return hy4_payload_layers_io(fp, g, layer_start, layer_end, g->pos, true, NULL, err, errlen);
}

static int hy4_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                  const int *tokens, uint32_t n_tokens,
                                  uint32_t layer_start, uint32_t layer_end,
                                  bool *changed, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested HY4-Flash KV shard does not match loaded slice");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    ds4_stage_shard_header h;
    if (ds4_stage_shard_read(fp, &h, &remaining, err, errlen) != 0) return 1;
    const uint32_t rows = h.rows;
    if (!ds4_stage_shard_matches(&h, hy4_payload_tag(), n_tokens, layer_start, layer_end) ||
        rows == 0 || rows >= g->ctx || rows >= (uint32_t)s->ctx_size ||
        remaining != hy4_payload_layers_bytes(layer_start, layer_end, rows)) {
        payload_set_err(err, errlen, "HY4-Flash KV shard does not match this stage or its context");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV shard token is outside vocabulary");
            return 1;
        }
    }
    hy4_dfly_forget(g);
    if (changed) *changed = true;
    s->checkpoint_valid = false;
    ds4_session_discard_deferred_logits(s);
    int rc = ds4_gpu_synchronize() == 0 ? 1 : 0;
    if (rc != 0) payload_set_err(err, errlen, "failed to synchronize accelerator before HY4-Flash KV shard restore");
    if (rc == 0) rc = hy4_payload_layers_io(fp, g, layer_start, layer_end, rows, false, &remaining, err, errlen);
    if (rc != 0) {
        hy4_graph_reset(g);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->valid = true;
    s->logits_behind = true;
    token_vec_free(&s->checkpoint);
    memset(&s->checkpoint, 0, sizeof(s->checkpoint));
    for (uint32_t i = 0; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return 0;
}

static bool hy4_tp_attn_output_ok(const ds4_weights *w, uint32_t *bad_layer, uint32_t *bad_type) {
    const bool ext = hy4_tp_opt_on();
    for (uint32_t il = 0; il < HY4_N_TRUNK; il++) {
        const ds4_tensor *t = w->layer[il].attn_output_a;
        if (!t || t->type == DS4_TENSOR_Q8_0) continue;
        if (ext && (t->type == DS4_TENSOR_Q4_K || t->type == DS4_TENSOR_Q5_K ||
                    t->type == DS4_TENSOR_Q6_K || t->type == DS4_TENSOR_Q4_0))
            continue;
        *bad_layer = il;
        *bad_type = t->type;
        return false;
    }
    return true;
}

static bool hy4_family_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard) {
    (void)tp_shard;
    hy4_engram_gpu_reset();
    g_hy4_tp_arm = HY4_TP_EXPERTS;
    g_hy4_tp_world = 0;
    g_hy4_tp_worker = false;
    memset(g_hy4_tp_expert_math, 0, sizeof(g_hy4_tp_expert_math));
    if (opt->tp.role == DS4_TP_NONE) return true;
    const uint32_t world = opt->tp.role == DS4_TP_WORKER ? (opt->tp.workers ? opt->tp.workers : 2u)
                                                         : ds4_tp_world_size(&opt->tp);
    if (world < 2u) return true;
    if (world > (uint32_t)HY4_N_EXPERT) {
        fprintf(stderr, "ds4: HY4-Flash has %d experts and cannot take a world of %u\n",
                HY4_N_EXPERT, world);
        return false;
    }
    _Static_assert((uint32_t)HY4_N_HEAD >= DS4_ROWS_MAX_WORLD &&
                   (uint32_t)HY4_N_HEAD_SWA >= DS4_ROWS_MAX_WORLD,
                   "every supported HY4 head-split rank needs at least one head");
    if (world > DS4_ROWS_MAX_WORLD) {
        fprintf(stderr, "ds4: HY4-Flash takes a world of at most %d ranks, not %u\n",
                DS4_ROWS_MAX_WORLD, world);
        return false;
    }
    if (hy4_moe_per_row()) {
        fprintf(stderr, "ds4: HY4-Flash's per-row experts (DS4_HY4_MOE_PER_ROW) are one machine's; "
                        "a tensor world sums the exact pairs\n");
        return false;
    }
    const bool heads = ds4_env_flag("DS4_HY4_TP_ATTN_SPLIT", false);
    uint32_t bad_layer = 0, bad_type = 0;
    if (heads && !hy4_tp_attn_output_ok(&e->weights, &bad_layer, &bad_type)) {
        fprintf(stderr, "ds4: HY4-Flash's head cut (DS4_HY4_TP_ATTN_SPLIT) needs a Q8_0 attention output; "
                        "layer %u is %s\n", bad_layer, tensor_type_name(bad_type));
        return false;
    }
    g_hy4_tp_arm = heads ? HY4_TP_HEADS : HY4_TP_EXPERTS;
    g_hy4_tp_world = world;
    g_hy4_tp_worker = opt->tp.role == DS4_TP_WORKER;
    return true;
}

static bool hy4_family_tp_attention_cut(const ds4_engine *e, uint32_t rank, uint32_t world,
                                        uint32_t *head0, uint32_t *n_heads, uint32_t *total,
                                        uint32_t *block) {
    (void)e;
    if (g_hy4_tp_arm != HY4_TP_HEADS || world < 2u || world > (uint32_t)HY4_N_HEAD || rank >= world) return false;
    ds4_tp_dense_split(rank, world, HY4_N_HEAD, 1u, head0, n_heads);
    *total = HY4_N_HEAD;
    *block = 1u;
    return true;
}

static void hy4_family_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step, uint32_t *per_token,
                                        uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    *start = 0;
    *step = 1;
    *per_token = ds4_tp_gate_mask(HY4_N_TRUNK, hy4_tp_layer_gates, mask);
}

static bool hy4_family_residual_hash(ds4_session *s, uint64_t *hash) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) return false;
    if (hy4_tp_expert_servers(g)) {
        const uint32_t rows = g->tp_last_rows ? g->tp_last_rows : 1u;
        ds4_gpu_tensor *base = hy4_tp_xin_base(g, g->layer_end, rows, g->tp_experts_only);
        return ds4_session_tp_hash_tensor(base, 0, hy4_xin_ids_bytes(rows), hash) &&
               ds4_session_tp_hash_tensor(base, hy4_xin_wts_off(rows),
                                          (uint64_t)rows * HY4_N_EXPERT_USED * sizeof(float), hash) &&
               ds4_session_tp_hash_tensor(base, hy4_xin_lat_off(rows, hy4_tp_xin_stride(g, rows)),
                                          (uint64_t)rows * HY4_N_FF_EXP * sizeof(float), hash) &&
               ds4_session_tp_hash_tensor(g->tp_sum, 0, ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP), hash);
    }
    return ds4_session_tp_hash_tensor(g->x, 0, (uint64_t)HY4_N_HC * HY4_N_EMBD * sizeof(float), hash);
}

static uint8_t hy4_tp_expert_offer(const ds4_engine *e, const ds4_layer_weights *l) {
    if (e->ssd_streaming || !hy4_moe_tiles()) return 0u;
    const ds4_tensor *exps[] = {l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps};
    uint64_t row_bytes[3];
    for (uint32_t i = 0; i < 3u; i++) {
        uint64_t in, out;
        if (!exps[i]) return 0u;
        tensor_expert_bytes(&e->model, exps[i], 0, &in, &out, &row_bytes[i]);
        if (in != HY4_N_FF_EXP || out != HY4_N_FF_EXP) return 0u;
    }
    if (!hy4_expert_registered(&e->model, l, row_bytes)) return 0u;
    const uint32_t gate = exps[0]->type, up = exps[1]->type, down = exps[2]->type;
    uint8_t offer = 0u;
    if (ds4_gpu_core_moe_pair_batch_grouped_available(gate, up, down, HY4_N_EXPERT_USED, HY4_MOE_TILES_MIN_ROWS))
        offer |= HY4_EXPERT_GROUPED;
    if (hy4_expert_nax_available(l) && ds4_gpu_core_moe_mm_exact_kernels_available(gate, down))
        offer |= HY4_EXPERT_NAX;
    return offer;
}

static bool hy4_tp_agree_expert_math(ds4_engine *e, ds4_tp *tp) {
    enum { max_layers = sizeof(g_hy4_tp_expert_math) };
    _Static_assert(max_layers <= DS4_TP_AGREE_CARRY_MAX, "HY4 expert choices fit one TP agreement");
    if (DS4_N_NEXTN_PREDICT >= DS4_N_LAYER || HY4_N_TRUNK <= HY4_N_LEADING_DENSE ||
        HY4_N_TRUNK > DS4_MAX_LAYER) return false;
    const uint32_t layers = HY4_N_TRUNK - HY4_N_LEADING_DENSE;
    uint8_t mine[max_layers], by_rank[DS4_TP_SHARE_SLOTS * max_layers];
    for (uint32_t i = 0; i < layers; i++)
        mine[i] = hy4_tp_expert_offer(e, &e->weights.layer[i + HY4_N_LEADING_DENSE]);
    uint32_t agreed = 0;
    const uint32_t world = ds4_tp_world(tp);
    if (!ds4_tp_agree_min_u32_carry(tp, &agreed, mine, by_rank, layers)) return false;
    for (uint32_t i = 0; i < layers; i++) {
        uint8_t common = mine[i];
        for (uint32_t r = 0; r < world; r++) common &= by_rank[r * layers + i];
        g_hy4_tp_expert_math[i] = common;
    }
    return true;
}

static int hy4_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                              char *err, size_t errlen) {
    if (!hy4_tp_agree_expert_math(e, tp)) {
        snprintf(err, errlen, "tp: HY4-Flash could not agree on routed expert arithmetic");
        return 0;
    }
    if (hy4_engram_gpu_engine_ok(e)) (void)hy4_engram_gpu_table(e);
    const uint32_t world = ds4_tp_world(tp), rank = (uint32_t)e->tp.rank;
    ds4_tp_splits_add(splits, splits_cap, "experts by rank, exact integer sum in the latent");
    if (g_hy4_tp_arm == HY4_TP_EXPERTS) {
        ds4_tp_splits_add(splits, splits_cap,
                          "rank 0 runs the graph and selects each MoE layer's latent, ids and weights to every "
                          "rank; the workers hold no KV and run only their experts");
        return 1;
    }
    uint32_t h0 = 0, nh = 0, w0 = 0, nw = 0;
    ds4_tp_dense_split(rank, world, HY4_N_HEAD, 1u, &h0, &nh);
    ds4_tp_dense_split(rank, world, HY4_N_HEAD_SWA, 1u, &w0, &nw);
    char line[160];
    snprintf(line, sizeof(line),
             "attention heads by rank (DS4_HY4_TP_ATTN_SPLIT, float sum): sparse %u+%u of %d, window %u+%u of %d",
             h0, nh, HY4_N_HEAD, w0, nw, HY4_N_HEAD_SWA);
    ds4_tp_splits_add(splits, splits_cap, line);
    return 1;
}

static const char *hy4_tp_leader_alone_refused(const ds4_session *s) {
    const struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) return "the session has no graph";
    const uint32_t world = g->tp_bound_world ? g->tp_bound_world : g->tp_world;
    if (world < 2u) return "a world of one";
    return ds4_tp_leader_expert_window_refused(world);
}

static void hy4_graph_tp_world_alone(struct ds4_hy4_graph *g, bool on) {
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_attn = g->tp_attn;
        g->tp_world = 0u;
        g->tp_attn = false;
    } else if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_attn = g->tp_bound_attn;
        g->tp_bound_world = 0u;
    }
    hy4_graph_tp_heads(g);
}

static bool hy4_family_tp_leader_alone(ds4_session *s, bool on) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) return false;
    hy4_graph_tp_world_alone(g, on);
    return true;
}

static uint32_t hy4_family_tp_lockstep_min_rows(void) {
    return 2u * hy4_prefill_cap(UINT32_MAX);
}

#endif

#ifndef DS4_NO_GPU
static uint32_t hy4_family_stage_helper_env(uint32_t *hashes, uint32_t cap) {
    if (cap) hashes[0] = hy4_payload_tag();
    return 1u;
}

static const char *const *hy4_family_stage_helper_env_names(uint32_t *count) {
    static const char *const names[] = {hy4_kv_f32_env};
    if (count) *count = 1u;
    return names;
}

static uint32_t hy4_lower_pools(uint32_t pos0, uint32_t rows) {
    return (pos0 + rows) / HY4_POOL_RATIO - pos0 / HY4_POOL_RATIO;
}

static uint64_t hy4_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                      uint32_t rows) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u) return 0;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        total += (uint64_t)hy4_payload_layer_rows(il, rows) * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem();
        if (ds4_hy4_layer_is_sparse(il))
            total += (uint64_t)hy4_lower_pools(pos0, rows) * HY4_N_INDEXER_HEAD_DIM * sizeof(float) +
                     HY4_POOL_CARRY_BYTES;
    }
    return total;
}

static uint64_t hy4_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return hy4_stage_range_bytes(s, 0u, first, pos0, rows);
}

#endif

#ifndef DS4_NO_GPU
static int hy4_stage_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                              uint8_t *buf, bool out, char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u) {
        snprintf(err, errlen, "HY4-Flash layers %u:%u are not inside this session's state", layer_start, first - 1u);
        return 1;
    }
    if (pos0 > g->ctx || rows > g->ctx - pos0) {
        snprintf(err, errlen, "HY4-Flash rows %u..%u are outside the session's %u-token context",
                 pos0, pos0 + rows, g->ctx);
        return 1;
    }
    const uint64_t row_bytes[2] = {(uint64_t)HY4_N_KV_LORA * hy4_kv_elem(), (uint64_t)HY4_N_ROT * hy4_kv_elem()};
    const uint64_t pool_row = (uint64_t)HY4_N_INDEXER_HEAD_DIM * sizeof(float);
    uint64_t at = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        ds4_hy4_layer_cache *c = &g->layer[il];
        const uint32_t n = hy4_payload_layer_rows(il, rows), slot = (pos0 + rows - n) % c->ring_rows;
        const uint32_t tail = slot + n <= c->ring_rows ? n : c->ring_rows - slot;
        ds4_gpu_tensor *ring[2] = {c->ring_latent, c->ring_rot};
        for (int k = 0; k < 2; k++) {
            const uint64_t spans[2][2] = {{(uint64_t)slot * row_bytes[k], (uint64_t)tail * row_bytes[k]},
                                          {0, (uint64_t)(n - tail) * row_bytes[k]}};
            for (int j = 0; j < 2; j++) {
                if (!spans[j][1]) continue;
                if (!(out ? ds4_gpu_tensor_read(ring[k], spans[j][0], buf + at, spans[j][1])
                          : ds4_gpu_tensor_write(ring[k], spans[j][0], buf + at, spans[j][1]))) {
                    snprintf(err, errlen, "HY4-Flash could not move layer %u's rows %u..%u", il, pos0 + rows - n,
                             pos0 + rows);
                    return 1;
                }
                at += spans[j][1];
            }
        }
        if (!ds4_hy4_layer_is_sparse(il)) continue;
        const uint64_t pools = (uint64_t)hy4_lower_pools(pos0, rows) * pool_row;
        const uint64_t pool_off = (uint64_t)(pos0 / HY4_POOL_RATIO) * pool_row;
        const bool moved = out
            ? (!pools || ds4_gpu_tensor_read(c->pool, pool_off, buf + at, pools)) &&
              ds4_gpu_tensor_read(c->pool_carry, 0, buf + at + pools, HY4_POOL_CARRY_BYTES)
            : (!pools || ds4_gpu_tensor_write(c->pool, pool_off, buf + at, pools)) &&
              ds4_gpu_tensor_write(c->pool_carry, 0, buf + at + pools, HY4_POOL_CARRY_BYTES);
        if (!moved) {
            snprintf(err, errlen, "HY4-Flash could not move layer %u's key pools for rows %u..%u", il, pos0,
                     pos0 + rows);
            return 1;
        }
        at += pools + HY4_POOL_CARRY_BYTES;
    }
    return 0;
}

static int hy4_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                  uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return hy4_stage_range_io(s, layer_start, first, pos0, rows, out, true, err, errlen);
}

static int hy4_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                  uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return hy4_stage_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static int hy4_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                  uint8_t *out, char *err, size_t errlen) {
    return hy4_stage_range_io(s, 0u, first, pos0, rows, out, true, err, errlen);
}

static int hy4_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                  const uint8_t *in, char *err, size_t errlen) {
    return hy4_stage_range_io(s, 0u, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static uint64_t hy4_family_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s; (void)from; (void)pos0;
    return (1u + (uint64_t)HY4_PAYLOAD_STATE_WORDS) * sizeof(uint32_t);
}

static int hy4_family_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err,
                                        size_t errlen) {
    (void)from;
    const struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || g->pos != pos0 || (pos0 > 0 && !g->valid)) {
        payload_set_err(err, errlen, "HY4-Flash session is not at the position it hands the helper");
        return 1;
    }
    uint32_t w[1 + HY4_PAYLOAD_STATE_WORDS] = {HY4_SEAT_GUARD};
    hy4_state_pack(g, w + 1);
    memcpy(out, w, sizeof(w));
    return 0;
}

static int hy4_family_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in, char *err,
                                 size_t errlen) {
    (void)from;
    struct ds4_hy4_graph *g = s->hy4_graph;
    const uint32_t keep = HY4_N_PLE_NGRAM - 1u;
    uint32_t w[1 + HY4_PAYLOAD_STATE_WORDS];
    memcpy(w, in, sizeof(w));
    bool ok = g && g->layer_start <= g->layer_end && pos0 <= g->ctx && w[0] == HY4_SEAT_GUARD &&
              w[HY4_PAYLOAD_STATE_WORDS] <= 1u;
    for (uint32_t i = 0; ok && i < keep; i++) ok = (int32_t)w[1 + i] >= DS4_ENGRAM_DEAD;
    if (!ok) {
        payload_set_err(err, errlen, "the main machine's HY4-Flash state does not seat this helper");
        return 1;
    }
    hy4_state_unpack(g, w + 1);
    g->pos = pos0;
    g->valid = true;
    s->logits_behind = pos0 != 0u;
    g->step_rows = 0;
    return 0;
}

static uint32_t hy4_family_stage_seat_ring(ds4_session *s) {
    return s && s->hy4_graph ? (uint32_t)HY4_N_SWA : 0u;
}

static int hy4_family_stage_set_position(ds4_session *s, uint32_t pos) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || !g->valid || g->step_rows != 1u || pos > g->ctx) return 1;
    if (pos == g->step_pos) hy4_state_unpack(g, g->step_before);
    else if (pos == g->step_pos + 1u) hy4_state_unpack(g, g->step_after);
    else return 1;
    g->pos = pos;
    return 0;
}

#endif

#ifndef DS4_NO_GPU
static void hy4_workspace_free(void *workspace) {
    hy4_graph_free(workspace);
}

static void hy4_workspace_hold(ds4_engine *e, struct ds4_hy4_graph *g) {
    struct ds4_hy4_graph *holder = calloc(1, sizeof(*holder));
    if (!holder) return;
    holder->ctx = g->ctx;
    holder->cap = g->cap;
    holder->pool_rows = g->pool_rows;
    holder->layer_start = g->layer_start;
    holder->layer_end = g->layer_end;
    holder->tp_experts_only = g->tp_experts_only;
    hy4_scratch_each(holder, g);
    holder->eng_cache = g->eng_cache;
    holder->owns_scratch = true;
    g->owns_scratch = false;
    e->session_workspace = holder;
    const uint64_t scratch = hy4_workspace_bytes(g->ctx, g->cap, g->layer_start, g->layer_end, g->tp_experts_only) +
                             hy4_tp_scratch_bytes(g->cap, g->tp_world);
    fprintf(stderr, "ds4: shared HY4-Flash session workspace: %u rows, %.2f GiB once; each further session "
                    "costs its caches and its logits\n", g->cap, ds4_bytes_to_gib(scratch));
}

static bool hy4_engine_dfly_on(const ds4_engine *e) {
    return e && g_hy4_dfly.ready && e->dflash && e->support_kind == DS4_SUPPORT_DFLASH &&
           e->backend == DS4_BACKEND_METAL &&
           (e->distributed.role == DS4_DISTRIBUTED_NONE || (e->distributed.layers.set && !e->tp.active));
}

static bool hy4_engine_drafts(const ds4_engine *e) {
    return hy4_engine_dfly_on(e) && (!e->tp.active || e->tp.rank == 0);
}

static bool hy4_dfly_head(const struct ds4_hy4_graph *g, const ds4_engine *e) {
    if (g->layer_end + 1u != HY4_N_TRUNK || !e->weights.token_embd || !weights_hy4_output_head(&e->weights))
        return false;
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++)
        if (g_hy4_dfly.index_layer[i] < g->layer_start || g_hy4_dfly.kv_layer[i] < g->layer_start) return false;
    return true;
}

static uint32_t hy4_draft_head_mode(void) {
    const char *v = getenv("DS4_HY4_DRAFT_HEAD_Q4");
    if (!v || !v[0]) return 1u;
    if (strcmp(v, "0") == 0) return 0u;
    if (strcmp(v, "2") == 0) return 2u;
    return 1u;
}

static bool hy4_dfly_ac_q4_on(void) {
    const char *v = getenv("DS4_HY4_DFLY_AC_Q4");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static float hy4_dfly_conf_tau(void) {
    const char *v = getenv("DS4_HY4_DFLY_CONF");
    if (!v || !v[0]) return 0.22f;
    const float tau = (float)atof(v);
    return isfinite(tau) && tau > 0.0f && tau <= 1.0f ? tau : 0.0f;
}

static float hy4_dfly_conf_keep_tau(float tau) {
    const char *v = getenv("DS4_HY4_DFLY_CONF_KEEP");
    float keep = 0.12f;
    if (v && v[0]) {
        const float parsed = (float)atof(v);
        keep = isfinite(parsed) && parsed >= 0.0f ? parsed : 0.0f;
    }
    return keep < tau ? keep : tau;
}

static bool hy4_dfly_gpu_stop_on(void) {
    const char *v = getenv("DS4_HY4_DFLY_GPU_STOP");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static pthread_mutex_t hy4_draft_init_lock = PTHREAD_MUTEX_INITIALIZER;

static bool hy4_dfly_ac_q4_ready(ds4_engine *e) {
    if (!e || !e->mtp_model.map || !hy4_dfly_ac_q4_on()) return false;
    if (!atomic_load_explicit(&e->hy4_dfly_ac_q4_ready, memory_order_acquire)) {
        pthread_mutex_lock(&hy4_draft_init_lock);
        if (!atomic_load_explicit(&e->hy4_dfly_ac_q4_ready, memory_order_relaxed)) {
            const ds4_tensor *src[3] = { g_hy4_dfly.fix_gate, g_hy4_dfly.fix_up, g_hy4_dfly.fix_down };
            for (int i = 0; i < 3; i++) {
                if (src[i]) e->hy4_dfly_ac_q4[i] = ds4_draft_head_q4(&e->mtp_model, src[i], "HY4-Flash DFly2 AC");
            }
            atomic_store_explicit(&e->hy4_dfly_ac_q4_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&hy4_draft_init_lock);
    }
    return e->hy4_dfly_ac_q4[0] && e->hy4_dfly_ac_q4[1] && e->hy4_dfly_ac_q4[2];
}

static ds4_gpu_tensor *hy4_draft_head_q4(ds4_engine *e) {
    if (!e || !e->model.map || !e->weights.output) return NULL;
    if (!atomic_load_explicit(&e->hy4_draft_q4_ready, memory_order_acquire)) {
        pthread_mutex_lock(&hy4_draft_init_lock);
        if (!atomic_load_explicit(&e->hy4_draft_q4_ready, memory_order_relaxed)) {
            e->hy4_draft_q4 = ds4_draft_head_q4(&e->model, e->weights.output, "HY4-Flash DFly2");
            atomic_store_explicit(&e->hy4_draft_q4_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&hy4_draft_init_lock);
    }
    return e->hy4_draft_q4;
}

static bool hy4_dfly_attach(struct ds4_hy4_graph *g, ds4_engine *e) {
    hy4_dfly_state *df = calloc(1, sizeof(*df));
    if (!df) return false;
    const uint64_t f = sizeof(float), B = HY4_DFLY_CHUNK, E = HY4_N_EMBD, V = DS4_N_VOCAB;
    df->drafts = hy4_engine_drafts(e) && hy4_dfly_head(g, e);
    df->block = g_hy4_dfly.block;
    df->sel_width = hy4_dfly_sel_width(g->pool_rows);
    df->picked = df->sel_width - HY4_POOL_RATIO;
    df->key_width = df->sel_width + HY4_DFLY_CHUNK;
    bool ok = (df->host_logits = malloc((size_t)(B * V * f))) != NULL;
    ds4_gpu_tensor **one[] = {
        &df->hidden, &df->logits, &df->chain, &df->probs, &df->ac_stop, &df->argmax, &df->cat,
        &df->fix_gate, &df->fix_up, &df->fix_mid, &df->fix_out,
    };
    const uint64_t bytes[] = {
        B * E * f, B * V * f, B * sizeof(int32_t), B * f, 16u, hy4_dfly_argmax_bytes(V, B),
        2u * E * f, E * f, E * f, E * f, E * f,
    };
    for (size_t i = 0; ok && i < sizeof(one) / sizeof(one[0]); i++) ok = (*one[i] = hy4_alloc(bytes[i])) != NULL;
    for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++)
        ok = (df->sel[i] = hy4_alloc(B * df->sel_width * sizeof(uint32_t))) != NULL &&
             (df->keys[i] = hy4_alloc(B * df->key_width * sizeof(uint32_t))) != NULL;
    for (uint32_t il = g->layer_start; ok && il <= g->layer_end; il++) {
        if (!g->layer[il].pool_carry) continue;
        ok = (df->carry[il] = hy4_alloc(HY4_POOL_CARRY_BYTES)) != NULL &&
             (df->stash_v[il] = hy4_alloc(B * HY4_N_INDEXER_HEAD_DIM * f)) != NULL &&
             (df->stash_g[il] = hy4_alloc(B * HY4_N_INDEXER_HEAD_DIM * f)) != NULL;
    }
    if (!ok) {
        hy4_dfly_free(df);
        return false;
    }
    if (df->drafts && e->model.map && e->weights.output) {
        const uint32_t dh_mode = hy4_draft_head_mode();
        const bool sub_ok = dh_mode == 2u &&
            ds4_draft_head_load(&df->draft_head, &e->model, e->weights.output, &e->vocab, NULL, "HY4-Flash DFly2", NULL);
        if (dh_mode != 0u && !sub_ok) (void)hy4_draft_head_q4(e);
        (void)hy4_dfly_ac_q4_ready(e);
    }
    g->df = df;
    return true;
}

static int hy4_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    if (!e || !s) return 1;
    uint32_t ls = 0, le = 0;
    char why[160];
    if (!ds4_engine_layer_slice(e, HY4_N_TRUNK, &ls, &le, why, sizeof(why))) {
        fprintf(stderr, "ds4: %s\n", why);
        free(s);
        return 1;
    }
    if (ctx_size <= 0 || ctx_size > 1048576) {
        fprintf(stderr, "ds4: HY4-Flash takes a context of 1 to 1048576 tokens, not %d\n", ctx_size);
        free(s);
        return 1;
    }
    const bool share = ds4_engine_session_workspace_allowed(e);
    const struct ds4_hy4_graph *held = e->session_workspace;
    why[0] = '\0';
    if (held) snprintf(why, sizeof(why), "serves a context of %u and layers %u-%u", held->ctx, held->layer_start,
                       held->layer_end);
    const struct ds4_hy4_graph *shared = share && held ?
        ds4_engine_session_workspace_lend(e, hy4_graph_lends(held, (uint32_t)ctx_size, ls, le), "HY4-Flash", why) :
        NULL;
    s->hy4_graph = hy4_graph_alloc((uint32_t)ctx_size, ls, le, e, shared);
    if (!s->hy4_graph) {
        free(s);
        return 1;
    }
    struct ds4_hy4_graph *g = s->hy4_graph;
    g->power = (uint32_t)e->power_percent;
    if (ds4_steering_load(&g->steer, e, "HY4-Flash")) {
        hy4_graph_free(g);
        s->hy4_graph = NULL;
        free(s);
        return 1;
    }
    if (hy4_engine_dfly_on(e) && !hy4_dfly_attach(g, e)) {
        fprintf(stderr, "ds4: DFly2: the HY4-Flash drafter's buffers could not be allocated\n");
        hy4_graph_free(g);
        s->hy4_graph = NULL;
        free(s);
        return 1;
    }
    if (share && !e->session_workspace) hy4_workspace_hold(e, g);
    if (!g->owns_scratch) e->session_workspace_users++;
    if (!g->tp_experts_only && hy4_engram_gpu_engine_ok(e)) (void)hy4_engram_gpu_table(e);
    s->prefill_cap = s->hy4_graph->cap;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->logits[0]));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static int hy4_family_set_power(ds4_session *s, int power_percent) {
    s->engine->power_percent = power_percent;
    if (s->hy4_graph) s->hy4_graph->power = (uint32_t)power_percent;
    return 0;
}

static ds4_steering *hy4_family_steering(ds4_session *s) {
    return s->hy4_graph ? &s->hy4_graph->steer : NULL;
}

static void hy4_family_session_context(const ds4_engine *e, ds4_context_memory *mem) {
    const uint32_t world = e->tp.ctx ? ds4_tp_world(e->tp.ctx) : g_hy4_tp_world;
    if (world >= 2u) {
        const uint64_t slab = e->tp.ctx ? ds4_tp_slab_bytes_for_link(e->tp.ctx) :
            ds4_tp_slab_layout_bytes(DS4_N_LAYER, DS4_N_EMBD, ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP), world - 1u);
        const uint64_t link = slab + (uint64_t)DS4_N_EMBD * sizeof(float);
        ds4_context_memory_add_scratch(mem, link, 0);
        mem->process_scratch_bytes += link;
        if (!g_hy4_tp_worker || g_hy4_tp_arm != HY4_TP_EXPERTS)
            ds4_context_memory_add_scratch(mem, 0, hy4_tp_scratch_bytes(mem->prefill_cap, world));
    }
    if (!hy4_engine_dfly_on(e)) return;
    uint32_t ls = 0, le = HY4_N_TRUNK - 1u;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE) {
        ls = e->distributed.layers.start;
        le = e->distributed.layers.has_output ? HY4_N_TRUNK - 1u : e->distributed.layers.end;
    }
    ds4_context_memory_add_scratch(mem, hy4_dfly_bytes(mem->raw_cap, ls, le), 0);
}
#endif

static ds4_context_memory hy4_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                   bool ssd_streaming) {
    (void)ssd_streaming;
    const uint32_t cap = hy4_prefill_cap_for(prefill_chunk, ctx), last = HY4_N_TRUNK - 1u;
    const uint32_t rows = ctx < cap ? ctx : cap;
    const uint64_t tiles = hy4_tile_scratch_bytes(rows, last, false);
    return hy4_layers_context(ctx, cap, 0, last, tiles + hy4_prefill_mm_scratch_bytes(rows, 0, last, NULL, false));
}

static ds4_context_memory hy4_worker_context(uint32_t ctx, uint32_t world, uint64_t process) {
    ds4_context_memory mem;
    memset(&mem, 0, sizeof(mem));
    const uint32_t cap = hy4_prefill_cap(ctx);
    const hy4_tp_sizes z = hy4_tp_sizes_of(cap, world);
    mem.shared_scratch_bytes = z.mid + z.bounce + z.bounce_in + z.sum + z.xin + z.xin_in;
    mem.process_scratch_bytes = process;
    mem.total_bytes = mem.scratch_bytes = mem.shared_scratch_bytes + mem.process_scratch_bytes;
    mem.raw_cap = ctx;
    mem.prefill_cap = cap;
    return mem;
}

static bool hy4_family_slice_context(const ds4_engine *e, int ctx_size, ds4_context_memory *out) {
    if (ctx_size <= 0) return false;
    const uint32_t world = e->tp.ctx ? ds4_tp_world(e->tp.ctx) : g_hy4_tp_world;
    const bool tiled = !e->quality;
    bool tensor_units = e->backend == DS4_BACKEND_METAL && !e->quality;
#ifndef DS4_NO_GPU
    if (tensor_units && e->metal_ready) tensor_units = (ds4_gpu_kernel_class() & DS4_GPU_CLASS_TENSOR_UNITS) != 0;
#endif
    const uint32_t ctx = (uint32_t)ctx_size, cap = hy4_prefill_cap(ctx);
    const uint32_t rows = ctx < cap ? ctx : cap;
    if (g_hy4_tp_worker && g_hy4_tp_arm == HY4_TP_EXPERTS) {
        const uint64_t process = tiled ? hy4_tile_scratch_bytes_for(rows, HY4_N_TRUNK - 1u, true, tensor_units) : 0;
        *out = hy4_worker_context(ctx, world, process);
        return true;
    }
    uint32_t ls = 0, le = 0;
    if (!ds4_engine_layer_slice(e, HY4_N_TRUNK, &ls, &le, NULL, 0) ||
        ls != e->weights.bound_layer_start || le != e->weights.bound_layer_end ||
        !e->weights.layer[ls].attn_norm)
        return false;
    uint64_t process = tiled ? hy4_tile_scratch_bytes_for(rows, le, world >= 2u, tensor_units) : 0;
    if (tensor_units)
        process += hy4_prefill_mm_scratch_bytes(rows, ls, le, &e->weights,
                                               world >= 2u && g_hy4_tp_worker && g_hy4_tp_arm == HY4_TP_HEADS);
    *out = hy4_layers_context(ctx, cap, ls, le, process);
    return true;
}

#ifndef DS4_NO_GPU
static int hy4_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) {
        snprintf(err, errlen, "HY4-Flash graph is not initialized");
        return 1;
    }
    if (!s->checkpoint_valid || !g->valid || g->pos != (uint32_t)s->checkpoint.len ||
        !ds4_tokens_starts_with(prompt, &s->checkpoint)) {
        hy4_graph_reset(g);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
    }
    s->sync_start = s->checkpoint.len;
    s->mtp_draft_valid = false;
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    for (int i = s->checkpoint.len; i < prompt->len;) {
        if (ds4_session_cancelled(s)) {
            s->checkpoint_valid = g->valid && s->checkpoint.len > 0 && g->pos == (uint32_t)s->checkpoint.len;
            g->vis_spans = NULL;
            g->vis_span_count = 0;
            snprintf(err, errlen, "interrupted");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        const uint32_t remaining = (uint32_t)(prompt->len - i);
        const uint32_t count = remaining < g->cap ? remaining : g->cap;
        const bool last = count == remaining;
        if (!last && !hy4_engram_gpu_wanted(s->engine, g))
            hy4_engram_read_ahead(g, &s->engine->model, (uint32_t)i, prompt->v + i, count,
                                  remaining - count < g->cap ? remaining - count : g->cap);
        ds4_helper_carried c;
        const bool carried = ds4_session_helper_take_carried(s, (uint32_t)i, count, g->layer_start, g->layer_end,
                                                             false, &c);
        const uint32_t first = carried ? c.first : g->layer_start;
        const bool lower_ok = !carried || hy4_stage_import_lower(s, first, (uint32_t)i, count, c.lower, err, errlen) == 0;
        float *logits = last && hy4_outputs_logits(g, g->layer_end) ? s->logits : NULL;
        if (!lower_ok || !hy4_forward(g, s->engine, prompt->v + i, count, (uint32_t)i,
                                      first, g->layer_end, carried ? c.rows : NULL, NULL, logits)) {
            s->checkpoint_valid = false;
            g->valid = false;
            g->vis_spans = NULL;
            g->vis_span_count = 0;
            snprintf(err, errlen, "HY4-Flash prefill failed at position %d", i);
            return 1;
        }
        for (uint32_t t = 0; t < count; t++) token_vec_push(&s->checkpoint, prompt->v[i + (int)t]);
        i += (int)count;
        s->checkpoint_valid = true;
        s->logits_behind = !logits;
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
    }
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    return 0;
}

static int hy4_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    (void)probe_mtp;
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) {
        snprintf(err, errlen, "HY4-Flash graph is not initialized");
        return 1;
    }
    if ((!s->checkpoint_valid && s->checkpoint.len != 0) || g->pos != (uint32_t)s->checkpoint.len) {
        s->checkpoint_valid = false;
        snprintf(err, errlen, "HY4-Flash decode at position %u where the session holds %d tokens",
                 g->pos, s->checkpoint.len);
        return 1;
    }
    float *logits = hy4_outputs_logits(g, g->layer_end) ? s->logits : NULL;
    if (!hy4_forward(g, s->engine, &token, 1, g->pos, g->layer_start, g->layer_end,
                     NULL, NULL, logits)) {
        s->checkpoint_valid = false;
        snprintf(err, errlen, "HY4-Flash decode failed at position %d", s->checkpoint.len);
        return 1;
    }
    token_vec_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    s->logits_behind = !logits;
    s->mtp_draft_valid = false;
    return 0;
}

static bool hy4_verify_begin(struct ds4_hy4_graph *g, uint32_t pos, uint32_t n) {
    hy4_dfly_state *df = g->df;
    if (!df || n == 0u || n > HY4_DFLY_CHUNK || g->pos != pos || pos + n > g->ctx) return false;
    hy4_state_pack(g, df->state);
    df->verify_pos0 = pos;
    df->verify_rows = 0;
    return true;
}

static bool hy4_verify_forward(struct ds4_hy4_graph *g, ds4_engine *e, const int *tokens, uint32_t n,
                               uint32_t pos, uint32_t layer_start, const float *input_hc, float *output_hc,
                               float *logits) {
    hy4_dfly_state *df = g->df;
    if (!df || df->verify_pos0 != pos || df->verify_rows != 0u || g->pos != pos || n == 0u ||
        n > HY4_DFLY_CHUNK || pos + n > g->ctx)
        return false;
    if (tokens) memcpy(df->verify_tokens, tokens, (size_t)n * sizeof(tokens[0]));
    df->verify = true;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    const bool ok = hy4_forward(g, e, tokens, n, pos, layer_start, g->layer_end, input_hc, output_hc, logits);
    ds4_gpu_set_verify_rows_exact(0u);
    df->verify = false;
    if (ok) df->verify_rows = n;
    return ok;
}

static bool hy4_verify_forward_argmax(struct ds4_hy4_graph *g, ds4_engine *e, const int *tokens, uint32_t n,
                                      uint32_t pos, int32_t *argmax) {
    hy4_dfly_state *df = g->df;
    if (!df || df->verify_pos0 != pos || df->verify_rows != 0u || g->pos != pos || n == 0u ||
        n > HY4_DFLY_CHUNK || pos + n > g->ctx)
        return false;
    if (tokens) memcpy(df->verify_tokens, tokens, (size_t)n * sizeof(tokens[0]));
    df->verify = true;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    const bool ok = hy4_forward_impl(g, e, tokens, n, pos, g->layer_start, g->layer_end,
                                     NULL, NULL, NULL, true, argmax);
    ds4_gpu_set_verify_rows_exact(0u);
    df->verify = false;
    if (ok) df->verify_rows = n;
    return ok;
}

static __thread const ds4_session *g_hy4_held_arm_session;

static bool hy4_dfly_held_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_DFLY_HELD", true);
    return on != 0;
}

static bool hy4_dfly_held_wanted(const ds4_session *s, uint32_t at, uint32_t n) {
    const struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    const ds4_engine *e = s ? s->engine : NULL;
    return s && g_hy4_held_arm_session == s && hy4_dfly_held_on() && !s->spec_sampling &&
           g && g->df && e && e->distributed.role == DS4_DISTRIBUTED_NONE &&
           !e->tp.active && g->tp_world < 2u && !g->tp_experts_only &&
           !e->ssd_streaming && !e->quality && !hy4_finite_wanted() && !g->check_finite &&
           !g->vis_span_count && !g->mrope && g->layer_start == 0u &&
           (!hy4_range_has_engram(g->layer_start, g->layer_end) || hy4_engram_gpu_wanted(e, g)) &&
           hy4_outputs_logits(g, g->layer_end) && n >= 2u && n <= g->df->block && at + n <= g->ctx;
}

static size_t hy4_dfly_held_also_bytes(void) {
    return offsetof(hy4_dfly_state, rewind_pending);
}

static void hy4_held_encode_next(ds4_session *s, uint32_t pos, uint32_t n, int first_token) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g || !g->df) return;
    const hy4_dfly_state saved_df = *g->df;
    if (!hy4_verify_begin(g, pos, n)) return;
    struct ds4_hy4_graph *h = ds4_spec_held_begin(&s->spec_held, s, g, sizeof(*g));
    if (!h) {
        *g->df = saved_df;
        return;
    }
    bool ok = ds4_spec_held_also(&s->spec_held, g->df, hy4_dfly_held_also_bytes());
    h->held_encode = true;
    if (ok) ok = hy4_verify_forward_argmax(h, s->engine, NULL, n, pos, NULL);
    h->held_encode = false;
    (void)ds4_spec_held_end(&s->spec_held, ok && h->tok_ids == g->tok_ids, pos, n, first_token);
    *g->df = saved_df;
}

static bool hy4_held_take(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    if (!s->spec_held.cb) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            ds4_spec_held_drop(&s->spec_held);
            return false;
        }
    }
    return ds4_spec_held_take(&s->spec_held, s, s->hy4_graph, pos, n, tokens[0]);
}

static bool hy4_held_stage(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n, int32_t *argmax) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    ds4_engine *e = s->engine;
    const double started = now_sec();
    memcpy(g->df->verify_tokens, tokens, (size_t)n * sizeof(tokens[0]));
    int32_t tail[HY4_N_PLE_NGRAM - 1];
    for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++)
        tail[i] = pos == 0u ? DS4_ENGRAM_DEAD : (int32_t)g->step_before[i];
    const bool has_engram = hy4_range_has_engram(g->layer_start, g->layer_end);
    bool ok = hy4_engram_ids_build(g, tokens, pos, n, 0, tail) &&
              hy4_embed_tokens_upload(g, tokens, n);
    if (ok && has_engram) {
        if (g->eng_gpu_used) ok = hy4_engram_stage_gpu_inputs(g, n);
        else ok = hy4_engram_stage(g, &e->model, pos, n);
    }
    if (ok) {
        memcpy(g->eng_tail, tail, sizeof(tail));
        hy4_state_pack(g, g->step_after);
        ds4_gpu_hy4_attention_counters_reset();
        ok = ds4_spec_held_commit(&s->spec_held);
    } else {
        ds4_spec_held_drop(&s->spec_held);
    }
    ok = ok && ds4_gpu_synchronize() != 0 && hy4_engram_gpu_ok(g);
    g->eng_gpu_used = false;
    ok = ok && ds4_gpu_tensor_read(g->df->argmax, 0, argmax, (uint64_t)n * sizeof(int32_t)) != 0;
    for (uint32_t r = 0; ok && r < n; r++)
        if (argmax[r] < 0 || (uint32_t)argmax[r] >= DS4_N_VOCAB) ok = false;
    if (!ok) {
        g->df->snap_rows = 0u;
        g->df->verify_rows = 0u;
        g->valid = false;
        return false;
    }
    power_sleep(now_sec() - started, g->power);
    return true;
}

static bool hy4_dfly_fuse_keep_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_DFLY_FUSE_KEEP", true);
    return on != 0;
}

static bool hy4_dfly_adapt_rows_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_HY4_DFLY_ADAPT_ROWS", true);
    return on != 0;
}

static bool hy4_dfly_encode_pending_rewind(struct ds4_hy4_graph *g) {
    hy4_dfly_state *df = g ? g->df : NULL;
    if (!df || !df->rewind_pending) return true;
    bool ok = true;
    for (uint32_t il = g->layer_start; ok && il <= g->layer_end; il++) {
        if (!df->carry[il]) continue;
        ds4_gpu_tensor *carry = g->layer[il].pool_carry;
        ok = ds4_gpu_tensor_copy(carry, 0, df->carry[il], 0, HY4_POOL_CARRY_BYTES) &&
             ds4_gpu_hy4_pool_carry_tensor(carry, df->stash_v[il], df->stash_g[il], HY4_N_INDEXER_HEAD_DIM,
                                           df->rewind_pos, df->rewind_kept, HY4_POOL_RATIO);
    }
    if (ok) df->rewind_pending = false;
    return ok;
}

static bool hy4_dfly_finish_logits(ds4_session *s) {
    struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    hy4_dfly_state *df = g ? g->df : NULL;
    if (!df || !df->logits_pending) return true;
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0]);
    if (!ds4_gpu_tensor_read(df->logits, (uint64_t)df->logits_pending_row * V_bytes, s->logits, V_bytes))
        return false;
    df->logits_pending = false;
    hy4_logits_check(g, df->logits_pending_pos, s->logits);
    return true;
}

static bool hy4_dfly_flush_pending(ds4_session *s) {
    struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    hy4_dfly_state *df = g ? g->df : NULL;
    bool ok = true;
    if (df && df->rewind_pending) {
        ok = ds4_gpu_begin_commands() != 0 && hy4_dfly_encode_pending_rewind(g);
        if (ok) ok = ds4_gpu_end_commands() != 0;
        else (void)ds4_gpu_synchronize();
        if (!ok) df->rewind_pending = true;
    }
    if (!hy4_dfly_finish_logits(s)) ok = false;
    return ok;
}

static bool hy4_verify_rewind_impl(struct ds4_hy4_graph *g, uint32_t kept, bool defer_gpu) {
    hy4_dfly_state *df = g->df;
    const uint32_t pos = df->verify_pos0;
    if (kept == 0u || kept > df->verify_rows) return false;
    g->pos = pos + kept;
    if (kept == df->verify_rows) return true;
    hy4_state_unpack(g, df->state);
    if (!hy4_engram_ids_build(g, df->verify_tokens, pos, kept, 0, g->eng_tail) ||
        !hy4_positions(g, g, 0, pos, kept))
        return false;
    if (defer_gpu) {
        df->rewind_pending = true;
        df->rewind_pos = pos;
        df->rewind_kept = kept;
        return true;
    }
    if (!ds4_gpu_begin_commands()) return false;
    df->rewind_pending = true;
    df->rewind_pos = pos;
    df->rewind_kept = kept;
    const bool ok = hy4_dfly_encode_pending_rewind(g);
    if (ok) return ds4_gpu_end_commands() != 0;
    (void)ds4_gpu_synchronize();
    return false;
}

static bool hy4_verify_rewind(struct ds4_hy4_graph *g, uint32_t kept) {
    return hy4_verify_rewind_impl(g, kept, false);
}

static bool hy4_verify_forward_stage_argmax(struct ds4_hy4_graph *g, ds4_engine *e, const int *tokens,
                                            uint32_t n, uint32_t pos, uint32_t layer_start,
                                            const float *input_hc, float *output_hc, int32_t *argmax) {
    hy4_dfly_state *df = g->df;
    if (!df || df->verify_pos0 != pos || df->verify_rows != 0u || g->pos != pos || n == 0u ||
        n > HY4_DFLY_CHUNK || pos + n > g->ctx)
        return false;
    if (tokens) memcpy(df->verify_tokens, tokens, (size_t)n * sizeof(tokens[0]));
    df->verify = true;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    const bool ok = hy4_forward_impl(g, e, tokens, n, pos, layer_start, g->layer_end,
                                     input_hc, output_hc, NULL, true, argmax);
    ds4_gpu_set_verify_rows_exact(0u);
    df->verify = false;
    if (ok) df->verify_rows = n;
    return ok;
}

static int hy4_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                            uint32_t layer_start, uint32_t layer_end, const float *input_hc, float *output_hc,
                            bool output_logits, float *logits, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (g && g->df) g->df->stage_argmax_rows = 0u;
    const bool gpu_judge = hy4_pipe_opt_on() && output_logits && !s->dist_verify_sampled &&
                           n_tokens > 1u && g && g->df && hy4_outputs_logits(g, layer_end);
    const bool ok = hy4_verify_begin(g, pos0, n_tokens) &&
        (gpu_judge
         ? hy4_verify_forward_stage_argmax(g, s->engine, tokens, n_tokens, pos0, layer_start,
                                           input_hc, output_hc, g->df->stage_argmax)
         : hy4_verify_forward(g, s->engine, tokens, n_tokens, pos0, layer_start, input_hc, output_hc,
                              output_logits ? logits : NULL));
    if (!ok) {
        snprintf(err, errlen, "HY4-Flash verify of %u rows at %u failed at layers %u:%u", n_tokens, pos0,
                 layer_start, layer_end);
        g->valid = false;
        return 1;
    }
    if (gpu_judge) g->df->stage_argmax_rows = n_tokens;
    return 0;
}

static bool hy4_dfly_rope(ds4_gpu_tensor *x, uint32_t rows, uint32_t heads, uint32_t head_dim, uint32_t pos0) {
    return ds4_gpu_rope_tail_tensor(x, rows, heads, head_dim, HY4_N_ROT, pos0, (uint32_t)DS4_ROPE_ORIG_CTX,
                                    false, g_hy4_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f) != 0;
}

static bool hy4_dfly_keys(struct ds4_hy4_graph *g, uint32_t row, uint32_t at, uint32_t n) {
    const hy4_dfly_state *df = g->df;
    uint32_t run[HY4_POOL_RATIO + HY4_DFLY_CHUNK];
    const uint32_t n_run = df->key_width - df->picked, first = (at - 1u) / HY4_POOL_RATIO * HY4_POOL_RATIO;
    for (uint32_t k = 0; k < n_run; k++) run[k] = first + k;
    const uint64_t key_row = (uint64_t)df->key_width * sizeof(uint32_t);
    const uint64_t picked = (uint64_t)df->picked * sizeof(uint32_t);
    const uint64_t src = (uint64_t)row * df->sel_width * sizeof(uint32_t);
    if (!ds4_gpu_commands_active()) {
        bool all_host = true;
        for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++)
            if (!ds4_gpu_tensor_contents(df->keys[i]) || !ds4_gpu_tensor_contents(df->sel[i])) all_host = false;
        if (all_host) {
            for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) {
                uint8_t *dst = (uint8_t *)ds4_gpu_tensor_contents(df->keys[i]);
                const uint8_t *srcp = (const uint8_t *)ds4_gpu_tensor_contents(df->sel[i]) + src;
                for (uint32_t q = 0; q < n; q++) {
                    memcpy(dst + q * key_row, srcp, (size_t)picked);
                    memcpy(dst + q * key_row + picked, run, (size_t)n_run * sizeof(uint32_t));
                }
            }
            return true;
        }
    }
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++)
        for (uint32_t q = 0; q < n; q++)
            if (!ds4_gpu_tensor_write(df->keys[i], q * key_row + picked, run, (uint64_t)n_run * sizeof(uint32_t)) ||
                !ds4_gpu_tensor_copy(df->keys[i], q * key_row, df->sel[i], src, picked))
                return false;
    return true;
}

static bool hy4_dfly_layer_pass(struct ds4_hy4_graph *g, const ds4_model *dm, uint32_t i, uint32_t at, uint32_t n) {
    const hy4_dfly_layer *l = &g_hy4_dfly.layer[i];
    ds4_hy4_layer_cache *c = &g->layer[g_hy4_dfly.kv_layer[i]];
    const uint32_t E = HY4_N_EMBD, NH = HY4_N_HEAD, LQ = HY4_N_LORA_Q, KV = HY4_N_KV_LORA, R = HY4_N_ROT;
    const uint32_t rope0 = (uint32_t)((int64_t)at + g->pos_delta);
    const bool join_dfly = hy4_mv_join_rows();
    const bool was_exact = g->rows_exact;
    g->rows_exact = false;
    ds4_gpu_tensor *const from_normed[3] = {g->q_a, g->kv, g->gate_full};
    const ds4_tensor *const w_normed[3] = {l->q_a, l->kv_a, l->gate};
    const bool ok = hy4_norm(g->normed, g->pre, dm, l->attn_norm, E, n) &&
           (join_dfly
                ? hy4_dense_join(g, dm, 3u, from_normed, w_normed, g->normed, n) &&
                      hy4_norm(g->q_a_n, g->q_a, dm, l->q_a_norm, LQ, n) &&
                      hy4_mm(g->q, dm, l->q_b, g->q_a_n, n)
                : hy4_mm(g->q_a, dm, l->q_a, g->normed, n) &&
                      hy4_norm(g->q_a_n, g->q_a, dm, l->q_a_norm, LQ, n) &&
                      hy4_mm(g->q, dm, l->q_b, g->q_a_n, n) &&
                      hy4_mm(g->kv, dm, l->kv_a, g->normed, n) &&
                      hy4_mm(g->gate_full, dm, l->gate, g->normed, n)) &&
           (hy4_decode_fold()
                ? ds4_gpu_hy4_kv_fold_tensor(c->ring_latent, c->ring_rot, g->kv_lat, g->kv_rot, g->kv, dm->map,
                                             dm->size, l->kv_a_norm->abs_offset, KV, R, c->ring_rows, at, rope0,
                                             (uint32_t)DS4_ROPE_ORIG_CTX, g_hy4_rope_base, n,
                                             g_ds4_shape.rms_eps, hy4_kv_half())
                : ds4_gpu_hy4_kv_norm_tensor(g->kv_lat, g->kv_rot, g->kv, dm->map, dm->size,
                                             l->kv_a_norm->abs_offset, KV, R, n, g_ds4_shape.rms_eps) &&
                      hy4_dfly_rope(g->kv_rot, n, 1, R, rope0) &&
                      ds4_gpu_hy4_kv_store_tensor(c->ring_latent, c->ring_rot, g->kv_lat, g->kv_rot, KV, R,
                                                  c->ring_rows, at, n, hy4_kv_half())) &&
           hy4_dfly_rope(g->q, n, NH, HY4_N_HEAD_DIM, rope0) &&
           ds4_gpu_core_head_rowdot_rows_tensor(g->q_abs, g->q, dm->map, dm->size, l->k_b->abs_offset, l->k_b->type,
                                     NH, NH, 0, HY4_N_KEY_MLA, HY4_N_HEAD_DIM, KV, n) &&
           (hy4_dfly_nax() && hy4_attn_nax_rows() && hy4_kv_half() &&
            n <= DS4_HY4_ATTN_NAX_FEW_ROWS && g->df->key_width <= 4096u &&
            ds4_gpu_hy4_attention_nax_available()
                ? ds4_gpu_hy4_attention_nax_tensor(g->heads_abs, g->q_abs, g->q, c->ring_latent, c->ring_rot,
                                                   dm->map, dm->size, l->sinks->abs_offset, g->df->keys[i],
                                                   NH, NH, 0, KV, R, HY4_N_HEAD_DIM, c->ring_rows, at, n,
                                                   HY4_N_SWA, g->df->key_width, true)
                : ds4_gpu_hy4_attention_tensor(g->heads_abs, g->q_abs, g->q, c->ring_latent, c->ring_rot,
                                               dm->map, dm->size, l->sinks->abs_offset, g->df->keys[i],
                                               NH, NH, 0, KV, R, HY4_N_HEAD_DIM, c->ring_rows, at, n,
                                               HY4_N_SWA, g->df->key_width, true, hy4_kv_half())) &&
           (hy4_gate_rides(l->v_b, KV)
                ? ds4_gpu_hy4_rowdot_gate_tensor(g->heads, g->heads_abs, g->gate_full, dm->map, dm->size,
                                                 l->v_b->abs_offset, NH, KV, KV, HY4_N_VALUE_MLA, n) != 0
                : ds4_gpu_core_head_rowdot_rows_tensor(g->heads, g->heads_abs, dm->map, dm->size, l->v_b->abs_offset,
                                                       l->v_b->type, NH, NH, 0, KV, KV, HY4_N_VALUE_MLA, n) &&
                      ds4_gpu_hy4_gate_mul_tensor(g->heads, g->gate_full, NH, HY4_N_VALUE_MLA, n)) &&
           hy4_mm(g->out_e, dm, l->out, g->heads, n) &&
           hy4_norm(g->out_e, g->out_e, dm, l->post_norm, E, n) &&
           ds4_gpu_add_tensor(g->pre, g->pre, g->out_e, n * E) &&
           hy4_norm(g->normed, g->pre, dm, l->ffn_norm, E, n) &&
           (join_dfly
                ? hy4_dense_swiglu(g, dm, l->ffn_gate, l->ffn_up, g->normed, g->shared_gate, g->shared_up,
                                   g->shared_mid, g_hy4_dfly.n_ff, n)
                : hy4_mm(g->shared_gate, dm, l->ffn_gate, g->normed, n) &&
                      hy4_mm(g->shared_up, dm, l->ffn_up, g->normed, n) &&
                      ds4_gpu_swiglu_tensor(g->shared_mid, g->shared_gate, g->shared_up,
                                            n * g_hy4_dfly.n_ff, 0.0f, 1.0f)) &&
           hy4_mm(g->ffn_out, dm, l->ffn_down, g->shared_mid, n) &&
           ds4_gpu_add_tensor(g->pre, g->pre, g->ffn_out, n * E);
    g->rows_exact = was_exact;
    return ok;
}

static bool hy4_dfly_chain_step(struct ds4_hy4_graph *g, ds4_engine *e, uint32_t j,
                                const ds4_draft_head *sub_head, ds4_gpu_tensor *q4_head,
                                bool ac_q4, bool use_conf, bool gpu_stop,
                                float conf_tau, float keep_tau, const ds4_gpu_tensor *gate_stop) {
    const hy4_dfly_weights *dw = &g_hy4_dfly;
    const hy4_dfly_state *df = g->df;
    const ds4_model *m = &e->model, *dm = &e->mtp_model;
    const ds4_tensor *embd = e->weights.token_embd;
    const uint32_t E = HY4_N_EMBD;
    const uint64_t row = (uint64_t)E * sizeof(float);
    ds4_gpu_tensor *z = ds4_gpu_tensor_view(g->shared_down, (uint64_t)j * row, row);
    ds4_gpu_tensor *lo = ds4_gpu_tensor_view(df->cat, 0, row);
    ds4_gpu_tensor *hi = ds4_gpu_tensor_view(df->cat, row, row);
    ds4_gpu_tensor *prev = ds4_gpu_tensor_view(df->chain, (uint64_t)j * sizeof(int32_t), sizeof(int32_t));
    ds4_gpu_tensor *pick = ds4_gpu_tensor_view(df->chain, (uint64_t)(j + 1u) * sizeof(int32_t), sizeof(int32_t));
    ds4_gpu_tensor *prob_j = use_conf
        ? ds4_gpu_tensor_view(df->probs, (uint64_t)j * sizeof(float), sizeof(float))
        : NULL;
    const bool ok = z && lo && hi && prev && pick && (!use_conf || prob_j) &&
        ds4_gpu_embed_tokens_quant_tensor(g->emb, prev, m->map, m->size, embd->abs_offset, embd->type,
                                          DS4_N_VOCAB, 1, E) &&
        hy4_norm(lo, z, dm, dw->fix_hnorm, E, 1) &&
        hy4_norm(hi, g->emb, dm, dw->fix_enorm, E, 1) &&
        (ac_q4
            ? (ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(df->fix_mid, e->hy4_dfly_ac_q4[0],
                                                            e->hy4_dfly_ac_q4[1], 2u * E, E, df->cat,
                                                            gate_stop) != 0 &&
               ds4_gpu_core_matvec_q4_0_weights_gated_tensor(df->fix_out, e->hy4_dfly_ac_q4[2],
                                                             E, E, df->fix_mid, gate_stop) != 0)
            : (hy4_dense_swiglu(g, dm, dw->fix_gate, dw->fix_up, df->cat, df->fix_gate, df->fix_up, df->fix_mid, E, 1) &&
               hy4_mm(df->fix_out, dm, dw->fix_down, df->fix_mid, 1))) &&
        ds4_gpu_add_tensor(df->fix_out, df->fix_out, z, E) &&
        (sub_head
            ? (use_conf
                ? ds4_draft_head_argmax_prob(sub_head, pick, prob_j, g->logits, df->argmax, E, df->fix_out, gate_stop)
                : ds4_draft_head_argmax(sub_head, pick, g->logits, df->argmax, E, df->fix_out))
            : ((q4_head
                ? ds4_gpu_core_matvec_q4_0_weights_gated_tensor(g->logits, q4_head, E, DS4_N_VOCAB, df->fix_out, gate_stop) != 0
                : hy4_mm(g->logits, m, e->weights.output, df->fix_out, 1)) &&
               (use_conf
                ? (gate_stop
                    ? ds4_gpu_core_argmax_prob_gated_tensor(pick, prob_j, df->argmax, g->logits, DS4_N_VOCAB, gate_stop) != 0
                    : ds4_gpu_core_argmax_prob_tensor(pick, prob_j, df->argmax, g->logits, DS4_N_VOCAB) != 0)
                : ds4_gpu_core_argmax_tensor(pick, df->argmax, g->logits, DS4_N_VOCAB) != 0))) &&
        (!gpu_stop || ds4_gpu_core_conf_update_tensor(df->ac_stop, prob_j, conf_tau, keep_tau) != 0);
    ds4_gpu_tensor *views[] = { z, lo, hi, prev, pick, prob_j };
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) ds4_gpu_tensor_free(views[i]);
    return ok;
}

static bool hy4_dfly_fuse(struct ds4_hy4_graph *g, ds4_engine *e, uint32_t row) {
    const hy4_dfly_weights *dw = &g_hy4_dfly;
    const hy4_dfly_state *df = g->df;
    const ds4_model *dm = &e->mtp_model;
    const uint32_t E = HY4_N_EMBD;
    const uint64_t bytes = (uint64_t)E * sizeof(float);
    ds4_gpu_tensor *x0 = ds4_gpu_tensor_view(g->pre, 0, bytes);
    ds4_gpu_tensor *h = ds4_gpu_tensor_view(df->hidden, (uint64_t)row * bytes, bytes);
    ds4_gpu_tensor *lo = ds4_gpu_tensor_view(df->cat, 0, bytes);
    ds4_gpu_tensor *hi = ds4_gpu_tensor_view(df->cat, bytes, bytes);
    const bool ok = x0 && h && lo && hi &&
        hy4_norm(lo, x0, dm, dw->fuse_enorm, E, 1) &&
        hy4_norm(hi, h, dm, dw->fuse_hnorm, E, 1) &&
        hy4_mm(df->fix_out, dm, dw->fuse_proj, df->cat, 1) &&
        ds4_gpu_add_tensor(x0, x0, df->fix_out, E);
    ds4_gpu_tensor *views[] = { x0, h, lo, hi };
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) ds4_gpu_tensor_free(views[i]);
    return ok;
}

static uint32_t hy4_dfly_adapt_want_cap(const hy4_dfly_state *df, uint32_t want_cap, float conf_tau) {
    if (!df || conf_tau <= 0.0f || !hy4_dfly_adapt_rows_on() || df->last_draft_rows == 0u) return want_cap;
    uint32_t max_recent = 0u;
    for (uint32_t i = 0; i < 4u; i++)
        if (df->adapt_hist[i] > max_recent) max_recent = df->adapt_hist[i];
    uint32_t cap_w = max_recent + 1u;
    if (cap_w < 2u) cap_w = 2u;
    return cap_w < want_cap ? cap_w : want_cap;
}

static uint32_t hy4_dfly_draft(ds4_session *s, int parent, uint32_t at, int *drafts, uint32_t max) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g ? g->df : NULL;
    if (!df || !df->drafts || max == 0u || parent < 0 || (uint32_t)parent >= DS4_N_VOCAB) {
        (void)hy4_dfly_flush_pending(s);
        return 0;
    }
    const float conf_tau = hy4_dfly_conf_tau();
    const float keep_tau = hy4_dfly_conf_keep_tau(conf_tau);
    const uint32_t base_cap = max < df->block - 1u ? max : df->block - 1u;
    const uint32_t want_cap = hy4_dfly_adapt_want_cap(df, base_cap, conf_tau);
    const uint32_t n = want_cap + 1u;
    if (n < 2u || at == 0u || g->pos != at || at + n > g->ctx || df->snap_rows == 0u ||
        at - 1u < df->snap_pos0 || at - 1u - df->snap_pos0 >= df->snap_rows) {
        (void)hy4_dfly_flush_pending(s);
        return 0;
    }
    ds4_engine *e = s->engine;
    const ds4_model *m = &e->model, *dm = &e->mtp_model;
    if (!dm->map || !g_hy4_dfly.fuse_enorm) {
        (void)hy4_dfly_flush_pending(s);
        return 0;
    }
    const ds4_tensor *embd = e->weights.token_embd;
    const uint32_t E = HY4_N_EMBD, row = at - 1u - df->snap_pos0;
    uint32_t ids[HY4_DFLY_CHUNK];
    ids[0] = (uint32_t)parent;
    for (uint32_t i = 1; i < n; i++) ids[i] = g_hy4_dfly.mask;
    const uint32_t dh_mode = hy4_draft_head_mode();
    const ds4_draft_head *sub_head =
        dh_mode == 2u && ds4_draft_head_load(&df->draft_head, m, e->weights.output, &e->vocab, NULL, "HY4-Flash DFly2", NULL)
            ? &df->draft_head
            : NULL;
    ds4_gpu_tensor *q4_head = !sub_head && dh_mode != 0u ? hy4_draft_head_q4(e) : NULL;
    const bool ac_q4 = hy4_dfly_ac_q4_ready(e);
    const bool use_conf = conf_tau > 0.0f && n > 2u;
    const bool gpu_stop = use_conf && hy4_dfly_gpu_stop_on();
    typedef struct { float cum; uint32_t stopped; uint32_t produced; uint32_t pad; } hy4_conf_state;
    const hy4_conf_state init_stop = { 1.0f, 0u, 0u, 0u };
    ds4_gpu_tensor *stop_flag = gpu_stop ? ds4_gpu_tensor_view(df->ac_stop, sizeof(float), sizeof(uint32_t)) : NULL;
    ds4_gpu_tensor *tail = ds4_gpu_tensor_view(g->pre, (uint64_t)E * sizeof(float),
                                               (uint64_t)(n - 1u) * E * sizeof(float));
    const bool had_rewind = df->rewind_pending;
    bool rewind_committed = false;
    const char *step = NULL;
#define HY4_DFLY_STEP(name, call) do { if (!step && !(call)) step = (name); } while (0)
    ds4_gpu_hy4_attention_counters_reset();
    HY4_DFLY_STEP("key rows", hy4_dfly_keys(g, row, at, n));
    HY4_DFLY_STEP("command batch", tail && (!gpu_stop || stop_flag) && ds4_gpu_begin_commands() &&
                                   hy4_dfly_encode_pending_rewind(g));
    HY4_DFLY_STEP("token rows", ds4_gpu_tensor_write(g->tok_ids, 0, ids, (uint64_t)n * sizeof(ids[0])) &&
                                ds4_gpu_tensor_write(df->chain, 0, ids, sizeof(ids[0])) &&
                                (!gpu_stop || ds4_gpu_tensor_write(df->ac_stop, 0, &init_stop, sizeof(init_stop))));
    HY4_DFLY_STEP("embedding", ds4_gpu_embed_tokens_quant_tensor(g->pre, g->tok_ids, m->map, m->size,
                                                                 embd->abs_offset, embd->type,
                                                                 DS4_N_VOCAB, n, E));
    HY4_DFLY_STEP("fusion", hy4_dfly_fuse(g, e, row));
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) HY4_DFLY_STEP("layer", hy4_dfly_layer_pass(g, dm, i, at, n));
    HY4_DFLY_STEP("final norm", hy4_norm(g->shared_down, tail, dm, g_hy4_dfly.output_norm, E, n - 1u));
    for (uint32_t j = 0; j + 1u < n; j++) {
        const ds4_gpu_tensor *gate_stop = gpu_stop && j > 0u ? stop_flag : NULL;
        HY4_DFLY_STEP("correction and head", hy4_dfly_chain_step(g, e, j, sub_head, q4_head, ac_q4,
                                                                 use_conf, gpu_stop, conf_tau, keep_tau, gate_stop));
    }
#undef HY4_DFLY_STEP
    if (stop_flag) ds4_gpu_tensor_free(stop_flag);
    if (tail) ds4_gpu_tensor_free(tail);
    const bool hold = !step && hy4_dfly_held_wanted(s, at, n);
    const bool has_logits = !step && df->logits_pending;
    if (!step && (hold || has_logits)) {
        if (!ds4_gpu_flush_commands()) step = "command batch flush";
        if (!step && has_logits && !hy4_dfly_finish_logits(s)) step = "logits read";
        if (!step && hold) hy4_held_encode_next(s, at, n, parent);
        if (ds4_gpu_synchronize()) {
            if (!step || strcmp(step, "logits read") == 0) rewind_committed = true;
        } else if (!step) {
            step = "command batch end";
        }
    } else if (!step) {
        if (ds4_gpu_end_commands()) rewind_committed = true;
        else step = "command batch end";
    }
    if (step) {
        if (had_rewind && !rewind_committed) df->rewind_pending = true;
        (void)ds4_gpu_synchronize();
        (void)hy4_dfly_flush_pending(s);
    }
    int32_t picks[HY4_DFLY_CHUNK];
    float probs[HY4_DFLY_CHUNK];
    hy4_conf_state stop_out = { 0.0f, 0u, 0u, 0u };
    if (!step && (!ds4_gpu_tensor_read(df->chain, sizeof(int32_t), picks, (uint64_t)(n - 1u) * sizeof(picks[0])) ||
                  (gpu_stop && !ds4_gpu_tensor_read(df->ac_stop, 0, &stop_out, sizeof(stop_out))) ||
                  (use_conf && !gpu_stop && !ds4_gpu_tensor_read(df->probs, 0, probs, (uint64_t)(n - 1u) * sizeof(probs[0])))))
        step = "draft read";
    if (step) {
        if (hold) ds4_spec_held_drop(&s->spec_held);
        static bool said;
        if (!said) fprintf(stderr, "ds4: HY4-Flash's DFly2 draft failed at its %s (position %u); the step runs plain\n",
                           step, at);
        said = true;
        return 0;
    }
    const uint32_t want = n - 1u;
    const uint32_t limit = gpu_stop && stop_out.produced < want ? stop_out.produced : want;
    float cum = 1.0f;
    uint32_t out_n = 0u;
    for (uint32_t i = 0; i < limit; i++) {
        if (picks[i] < 0 || (uint32_t)picks[i] >= DS4_N_VOCAB) break;
        if (use_conf && !gpu_stop) {
            const float p = isfinite(probs[i]) && probs[i] > 0.0f ? probs[i] : 0.0f;
            cum *= p;
            if (cum < keep_tau) break;
            drafts[out_n++] = picks[i];
            if (cum < conf_tau) break;
        } else {
            drafts[out_n++] = picks[i];
        }
    }
    df->last_draft_rows = 1u + out_n;
    df->adapt_hist[df->adapt_at & 3u] = out_n;
    df->adapt_at++;
    if (hold && out_n != want) ds4_spec_held_drop(&s->spec_held);
    return out_n;
}

static bool hy4_drafts(const ds4_session *s) {
    const struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    return g && g->df && g->df->drafts && s->engine->distributed.role == DS4_DISTRIBUTED_NONE && g->valid &&
           g->pos == (uint32_t)s->checkpoint.len;
}

static bool hy4_window_plain(void *ctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    ds4_session *s = ctx;
    ds4_spec_held_drop(&s->spec_held);
    if (!hy4_dfly_flush_pending(s)) return false;
    if (s->hy4_graph->pos != pos) {
        if (errlen) snprintf(err, errlen, "HY4-Flash verify: a plain step at position %u with the graph at %u",
                             pos, s->hy4_graph->pos);
        return false;
    }
    if (ds4_session_eval(s, token, err, errlen) != 0) return false;
    *next = sample_argmax(s->logits, DS4_N_VOCAB);
    return true;
}

static bool hy4_window_begin(void *ctx, uint32_t pos, uint32_t rows) {
    ds4_session *s = ctx;
    if (!hy4_dfly_flush_pending(s)) return false;
    return hy4_verify_begin(s->hy4_graph, pos, rows);
}

static bool hy4_window_forward(void *ctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n,
                               int32_t *argmax) {
    ds4_session *s = ctx;
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g->df;
    if (!hy4_dfly_flush_pending(s)) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    if (row0 != 0u || n < 2u || n > df->block) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    if (hy4_held_take(s, tokens, pos, n)) return hy4_held_stage(s, tokens, pos, n, argmax);
    return hy4_verify_forward_argmax(g, s->engine, tokens, n, pos, argmax);
}

static bool hy4_window_keep(void *ctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    ds4_session *s = ctx;
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g->df;
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0]);
    (void)next;
    if (pos != df->verify_pos0 || ran != df->verify_rows || kept == 0u || kept > ran) return false;
    const bool fuse = g_hy4_held_arm_session == s && hy4_dfly_fuse_keep_on() && !s->spec_sampling &&
                      s->engine && s->engine->distributed.role == DS4_DISTRIBUTED_NONE && g->tp_world < 2u;
    if (!hy4_verify_rewind_impl(g, kept, fuse)) return false;
    if (fuse) {
        df->logits_pending = true;
        df->logits_pending_row = kept - 1u;
        df->logits_pending_pos = pos + kept - 1u;
    } else {
        if (!ds4_gpu_tensor_read(df->logits, (uint64_t)(kept - 1u) * V_bytes, s->logits, V_bytes)) return false;
        hy4_logits_check(g, pos + kept - 1u, s->logits);
    }
    s->logits_behind = false;
    s->checkpoint_valid = true;
    return true;
}

static bool hy4_window_logits(void *ctx, uint32_t row, float *out) {
    const ds4_session *s = ctx;
    const hy4_dfly_state *df = s->hy4_graph->df;
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(out[0]);
    if (row >= df->verify_rows) return false;
    return ds4_gpu_tensor_read(df->logits, (uint64_t)row * V_bytes, out, V_bytes) != 0;
}

static uint32_t hy4_window_draft(void *ctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts,
                                 uint32_t max) {
    return n ? hy4_dfly_draft(ctx, next_tokens[n - 1u], pos + n, drafts, max) : 0u;
}

static int hy4_window_step(ds4_session *s, const ds4_spec_sampling *sp, int first_token, int *accepted,
                           int accepted_cap, char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (sp || !hy4_drafts(s)) ds4_spec_held_drop(&s->spec_held);
    if (!hy4_drafts(s))
        return ds4_spec_window_step(s, NULL, NULL, 0, g ? g->ctx : 0, 0, sp, first_token, accepted, accepted_cap,
                                    err, errlen);
    const ds4_spec_window_ops ops = {
        .chunk = g->df->block,
        .steps_alone = true,
        .by_cost = true,
        .block_drafts = true,
        .guard = true,
        .holds = true,
        .ranks = g->tp_world >= 2u,
        .plain = hy4_window_plain,
        .begin = hy4_window_begin,
        .forward = hy4_window_forward,
        .keep = hy4_window_keep,
        .draft = hy4_window_draft,
        .logits = hy4_window_logits,
    };
    const ds4_session *prev_arm = g_hy4_held_arm_session;
    g_hy4_held_arm_session = sp ? NULL : s;
    int rc = ds4_spec_window_step(s, &ops, s, g->pos, g->ctx, g->df->block, sp, first_token, accepted,
                                  accepted_cap, err, errlen);
    g_hy4_held_arm_session = prev_arm;
    if (!hy4_dfly_flush_pending(s)) {
        if (rc >= 0 && errlen) snprintf(err, errlen, "HY4-Flash verify: flushing deferred rewind or logits failed");
        s->checkpoint_valid = false;
        return -1;
    }
    return rc;
}

static bool hy4_stage_spec_ready(const ds4_session *s) {
    return s && s->hy4_graph && s->hy4_graph->df && s->engine->distributed.role != DS4_DISTRIBUTED_NONE;
}

static bool hy4_stage_spec_drafts(const ds4_session *s) {
    return hy4_stage_spec_ready(s) && s->hy4_graph->df->drafts;
}

static int hy4_stage_spec_judge(ds4_session *s, const int *toks, uint32_t rows, uint32_t *keep,
                                int *parent, float *rows_buf, int vocab, char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    hy4_dfly_state *df = g ? g->df : NULL;
    if (!df || !toks || !keep || !parent || !rows_buf || rows < 2u || rows > HY4_DFLY_CHUNK ||
        vocab != (int)DS4_N_VOCAB) {
        if (errlen) snprintf(err, errlen, "HY4-Flash verify judge: invalid %u rows", rows);
        return 1;
    }
    const char *force_keep = getenv("DS4_DFLASH_FORCE_KEEP");
    const uint32_t fk = force_keep && atoi(force_keep) >= 1 ? (uint32_t)atoi(force_keep) : 0u;
    if (df->stage_argmax_rows == rows) {
        uint32_t a = 0u;
        while (a + 1u < rows && toks[a + 1u] == df->stage_argmax[a] &&
               !vocab_token_is_generation_stop(&s->engine->vocab, toks[a + 1u]))
            a++;
        if (fk && a + 1u > fk) a = fk - 1u;
        *keep = a + 1u;
        *parent = df->stage_argmax[a];
        df->stage_argmax_rows = 0u;
        if (*parent < 0 || *parent >= vocab) {
            if (errlen) snprintf(err, errlen, "HY4-Flash verify judge: invalid parent token %d", *parent);
            return 1;
        }
        const uint64_t row_bytes = (uint64_t)vocab * sizeof(float);
        float *dst = rows_buf + (size_t)a * (size_t)vocab;
        if (!ds4_gpu_tensor_read(df->logits, (uint64_t)a * row_bytes, dst, row_bytes)) {
            if (errlen) snprintf(err, errlen, "HY4-Flash verify judge: failed reading kept row logits");
            return 1;
        }
        hy4_logits_check(g, df->verify_pos0 + a, dst);
        return 0;
    }
    uint32_t a = 0u;
    while (a + 1u < rows &&
           toks[a + 1u] == sample_argmax(rows_buf + (size_t)a * (size_t)vocab, vocab) &&
           !vocab_token_is_generation_stop(&s->engine->vocab, toks[a + 1u]))
        a++;
    if (fk && a + 1u > fk) a = fk - 1u;
    *keep = a + 1u;
    *parent = sample_argmax(rows_buf + (size_t)a * (size_t)vocab, vocab);
    return 0;
}

static int hy4_stage_spec_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                                 char *err, size_t errlen) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g ? g->df : NULL;
    if (!df || !toks || df->verify_rows != rows || df->verify_pos0 != pos || keep < 1u || keep > rows ||
        !hy4_verify_rewind(g, keep)) {
        if (errlen) snprintf(err, errlen, "HY4-Flash verify commit: %u of %u rows at %u is not the verify this "
                                          "stage ran", keep, rows, pos);
        s->checkpoint_valid = false;
        return 1;
    }
    df->verify_rows = 0;
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    return 0;
}

static int hy4_stage_spec_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, int parent,
                                int *drafts, uint32_t *n_drafts, char *err, size_t errlen) {
    (void)toks;
    *n_drafts = 0;
    if (!hy4_stage_spec_drafts(s) || !drafts) {
        if (errlen) snprintf(err, errlen, "HY4-Flash draft: this stage holds no DFly2 drafter");
        return 1;
    }
    const uint32_t most = s->hy4_graph->df->block - 1u;
    *n_drafts = hy4_dfly_draft(s, parent, pos + keep, drafts,
                               most < DS4_SPEC_PIPE_MAX_DRAFTS ? most : DS4_SPEC_PIPE_MAX_DRAFTS);
    return 0;
}

static int hy4_verify(ds4_session *s, int first_token, int max_tokens, int eos_token,
                      float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                      int *accepted, int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token;
    const ds4_spec_sampling sp = {
        .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
    };
    return hy4_window_step(s, &sp, first_token, accepted, accepted_cap, err, errlen);
}

static int hy4_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                   bool ignore_eos, ds4_think_mode think_mode, int *accepted,
                                   int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token; (void)ignore_eos; (void)think_mode;
    return hy4_window_step(s, NULL, first_token, accepted, accepted_cap, err, errlen);
}

static int hy4_family_draft_tokens(ds4_engine *e) {
    if (!hy4_engine_drafts(e)) return 0;
    const int most = (int)g_hy4_dfly.block - 1;
    if (e->distributed.role == DS4_DISTRIBUTED_COORDINATOR)
        return most < (int)DS4_SPEC_PIPE_MAX_DRAFTS ? most : (int)DS4_SPEC_PIPE_MAX_DRAFTS;
    return e->distributed.role == DS4_DISTRIBUTED_NONE ? most : 0;
}

static bool hy4_worker_run(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    return hy4_verify_begin(g, pos, n) &&
           hy4_verify_forward(g, s->engine, tokens, n, pos, g->layer_start, NULL, NULL, NULL);
}

static bool hy4_worker_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran) {
    (void)pos; (void)ran;
    if (!hy4_verify_rewind(s->hy4_graph, kept)) return false;
    s->logits_behind = true;
    return true;
}

static int hy4_family_worker_verify(ds4_session *s, const int *tokens, int n, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
    if (!e || !e->tp.active || e->tp.rank == 0 || !g) return -2;
    if (!g->df) {
        snprintf(err, errlen, "tp: this HY4-Flash rank holds no DFly2 verify state; start it with the drafter");
        s->checkpoint_valid = false;
        return 1;
    }
    return ds4_spec_tp_worker_verify(s, tokens, n, g->pos, g->ctx, HY4_DFLY_CHUNK, "HY4-Flash", hy4_worker_run,
                                     hy4_worker_keep, err, errlen);
}

static void hy4_release(ds4_session *s) {
    if (!s) return;
    ds4_spec_held_free(&s->spec_held);
    if (s->spec_window.cycles || s->spec_window.plain) ds4_spec_window_print(&s->spec_window, "HY4-Flash");
    if (!s->hy4_graph) return;
    if (!s->hy4_graph->owns_scratch) ds4_engine_session_workspace_leave(s->engine);
    hy4_graph_free(s->hy4_graph);
    s->hy4_graph = NULL;
}

static struct ds4_hy4_graph *hy4_batch_owner(ds4_decode_item *items, int count) {
    struct ds4_hy4_graph *o = NULL;
    for (int i = 0; i < count; i++) {
        struct ds4_hy4_graph *g = items[i].session->hy4_graph;
        if (!o || g->pool_rows > o->pool_rows) o = g;
    }
    return o;
}

static bool hy4_family_batch_session_ok(ds4_session *s, const ds4_engine *e) {
    (void)e;
    const struct ds4_hy4_graph *g = s->hy4_graph;
    return g && g->valid && g->pos == (uint32_t)s->checkpoint.len && g->pos < g->ctx && g->layer_start == 0 &&
           g->layer_end + 1u == HY4_N_TRUNK;
}

static bool hy4_rows_inputs(struct ds4_hy4_graph *o, struct ds4_hy4_graph **g, const int *tok, const uint32_t *pos,
                            uint32_t n, const ds4_engine *e) {
    const bool engram = hy4_range_has_engram(0, HY4_N_TRUNK - 1u);
    const bool gpu_engram = engram && hy4_engram_gpu_wanted(e, o);
    bool ok = true;
    int32_t tail[HY4_BATCH_MAX][HY4_N_PLE_NGRAM - 1];
    o->eng_gpu_used = false;
    if (n > HY4_BATCH_MAX) return false;
    for (uint32_t r = 0; ok && r < n; r++) {
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) tail[r][i] = pos[r] ? g[r]->eng_tail[i] : DS4_ENGRAM_DEAD;
        ok = hy4_engram_ids_build(g[r], &tok[r], pos[r], 1, r, tail[r]);
    }
    if (ok && engram && !gpu_engram) ok = hy4_engram_stage(o, &e->model, pos[0], n);
    if (!ok) fprintf(stderr, "ds4: HY4-Flash could not read the Engram rows of a %u-session batch\n", n);
    for (uint32_t r = 0; ok && r < n; r++) ok = hy4_positions(g[r], o, r, pos[r], 1);
    ok = ok && hy4_embed_tokens(o, e, tok, n);
    for (uint32_t r = 0; ok && r < n; r++) ok = hy4_place_image_rows(g[r], o->emb, r, pos[r], 1);
    ok = ok && hy4_spread_embedding(o, n);
    if (ok && gpu_engram) {
        ok = hy4_engram_stage_gpu(o, &e->model, n);
        if (!ok) fprintf(stderr, "ds4: HY4-Flash could not read the Engram rows of a %u-session batch\n", n);
    }
    for (uint32_t r = 0; ok && r < n; r++) memcpy(g[r]->eng_tail, tail[r], sizeof(tail[r]));
    return ok;
}

static int g_hy4_batch_tapes = -1;
static int g_hy4_attn_batch = -1;
static uint64_t g_hy4_batch_tapes_calls, g_hy4_batch_rope_calls;
static uint64_t g_hy4_attn_batch_own_calls, g_hy4_attn_batch_look_calls;

static bool hy4_batch_tapes_on(void) {
    if (g_hy4_batch_tapes < 0)
        g_hy4_batch_tapes = ds4_env_flag("DS4_HY4_BATCH_TAPES", true) ? 1 : 0;
    return g_hy4_batch_tapes != 0;
}

static bool hy4_attn_batch_on(void) {
    if (g_hy4_attn_batch < 0)
        g_hy4_attn_batch = ds4_env_flag("DS4_HY4_ATTN_BATCH", true) ? 1 : 0;
    return g_hy4_attn_batch != 0;
}

static bool hy4_rows_taped_run(uint32_t n, ds4_rows_tape_row_fn fn, void *ctx, bool allow_tape) {
    if (allow_tape && n >= 2u && hy4_batch_tapes_on()) {
        const ds4_rows_taped_result taped = ds4_rows_taped(n, fn, ctx);
        if (taped == DS4_ROWS_TAPED_REPLAYED) {
            static bool said;
            g_hy4_batch_tapes_calls++;
            ds4_session_batch_say_once(&said, "ds4: HY4-Flash's session batch replays %u rows' own attention and cache "
                                              "stages side by side (DS4_HY4_BATCH_TAPES=0 runs them one row at a time)\n",
                                       n);
            return true;
        }
        if (taped != DS4_ROWS_TAPED_UNRECORDED) return false;
    }
    for (uint32_t r = 0; r < n; r++)
        if (!fn(ctx, r)) return false;
    return true;
}

typedef struct {
    struct ds4_hy4_graph **g;
    const hy4_rows *vs;
    const uint32_t *pos;
    const ds4_model *m;
    const ds4_layer_weights *l;
    uint32_t il;
    bool rope_done;
} hy4_rows_stage_ctx;

static bool hy4_rows_own_cb(void *ctx, uint32_t r) {
    const hy4_rows_stage_ctx *c = ctx;
    return hy4_attn_own_step(c->g[r], &c->vs[r], c->m, c->l, c->il, c->pos[r], 1u, false, c->rope_done, c->rope_done,
                             false);
}

static bool hy4_rows_look_cb(void *ctx, uint32_t r) {
    const hy4_rows_stage_ctx *c = ctx;
    return hy4_attn_look_step(c->g[r], &c->vs[r], c->m, c->l, c->il, c->pos[r], 1u, false);
}

static bool hy4_rows_batch_rope(struct ds4_hy4_graph *o, const uint32_t *rope_pos, uint32_t total_rows, uint32_t il) {
    const float base = hy4_rope_base(il);
    if (!ds4_gpu_hy4_rope_tail_batch_tensor(o->q, rope_pos, total_rows, ds4_hy4_layer_n_head(il), HY4_N_HEAD_DIM,
                                            HY4_N_ROT, (uint32_t)DS4_ROPE_ORIG_CTX, base))
        return false;
    if (ds4_hy4_layer_is_sparse(il) &&
        !ds4_gpu_hy4_rope_tail_batch_tensor(o->idx_q, rope_pos, total_rows, HY4_N_INDEXER_HEAD,
                                            HY4_N_INDEXER_HEAD_DIM, HY4_N_ROT, (uint32_t)DS4_ROPE_ORIG_CTX, base))
        return false;
    g_hy4_batch_rope_calls++;
    return true;
}

static bool hy4_rows_own_batch(struct ds4_hy4_graph *o, struct ds4_hy4_graph **g, const uint32_t *pos,
                               uint32_t n, const ds4_model *m, const ds4_layer_weights *l, uint32_t il) {
    enum { STACK_N = 64u };
    const uint32_t KV = HY4_N_KV_LORA, R = HY4_N_ROT, P = HY4_POOL_RATIO, IDXW = HY4_N_INDEXER_HEAD_DIM;
    const float base = hy4_rope_base(il);
    ds4_gpu_hy4_kv_fold_row kv_stack[STACK_N];
    ds4_gpu_hy4_kv_fold_row *kv_desc = n <= STACK_N ? kv_stack : malloc((size_t)n * sizeof(*kv_desc));
    if (!kv_desc) return false;
    for (uint32_t r = 0; r < n; r++) {
        ds4_hy4_layer_cache *c = &g[r]->layer[il];
        kv_desc[r] = (ds4_gpu_hy4_kv_fold_row){
            c->ring_latent, c->ring_rot, c->ring_rows, pos[r], g[r]->rope_pos0,
        };
    }
    bool ok = ds4_gpu_hy4_kv_fold_batch_tensor(kv_desc, o->kv_lat, o->kv_rot, o->kv, m->map, m->size,
                                               l->attn_kv_a_norm->abs_offset, KV, R, (uint32_t)DS4_ROPE_ORIG_CTX,
                                               base, n, g_ds4_shape.rms_eps, hy4_kv_half()) != 0;
    if (kv_desc != kv_stack) free(kv_desc);
    if (!ok) return false;
    if (ds4_hy4_layer_is_sparse(il)) {
        ds4_gpu_hy4_pool_step_row pool_stack[STACK_N];
        ds4_gpu_hy4_pool_step_row *pool_desc = n <= STACK_N ? pool_stack : malloc((size_t)n * sizeof(*pool_desc));
        if (!pool_desc) return false;
        for (uint32_t r = 0; r < n; r++) {
            ds4_hy4_layer_cache *c = &g[r]->layer[il];
            const uint32_t first_pool = pos[r] / P;
            const uint32_t new_pools = (pos[r] + 1u) / P - first_pool;
            pool_desc[r] = (ds4_gpu_hy4_pool_step_row){
                c->pool, c->pool_carry, pos[r], first_pool, new_pools, g[r]->mrope,
            };
        }
        ok = ds4_gpu_hy4_pool_step_batch_tensor(pool_desc, o->idx_v, o->idx_g, m->map, m->size,
                                                l->attn_compressor_ape->abs_offset,
                                                l->attn_compressor_norm->abs_offset, DS4_RMS_EPS, base,
                                                IDXW, R, P, o->pool_pos3, HY4_MROPE_H, HY4_MROPE_W, n) != 0;
        if (pool_desc != pool_stack) free(pool_desc);
        if (!ok) return false;
    }
    g_hy4_attn_batch_own_calls++;
    return true;
}

static bool hy4_rows_look_batch_possible(struct ds4_hy4_graph **g, const uint32_t *pos, uint32_t n, uint32_t il) {
    if (n < 2u || n > HY4_BATCH_MAX || !hy4_attn_batch_on() || !hy4_attn_nax_rows() || !hy4_kv_half() ||
        !ds4_gpu_hy4_attention_nax_batch_available())
        return false;
    const uint32_t h0 = g[0]->tp_head0[il], hrun = g[0]->tp_heads[il];
    for (uint32_t r = 1u; r < n; r++)
        if (g[r]->tp_head0[il] != h0 || g[r]->tp_heads[il] != hrun) return false;
    if (!ds4_hy4_layer_is_sparse(il)) return true;
    if (!hy4_select_nax() || !ds4_gpu_hy4_select_score_nax_available() || !hy4_topk_radix()) return false;
    const uint32_t P = HY4_POOL_RATIO;
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t n_top = hy4_top_pool_count(g[r]->pool_rows);
        const uint32_t live = (pos[r] + 1u + P - 1u) / P;
        const uint32_t want = live > n_top ? live : n_top;
        const uint32_t n_comp = want < g[r]->pool_rows ? want : g[r]->pool_rows;
        if (!ds4_gpu_hy4_topk_expand_takes(n_top, n_comp)) return false;
    }
    return true;
}

static bool hy4_rows_look_batch(struct ds4_hy4_graph *o, struct ds4_hy4_graph **g, const uint32_t *pos,
                                uint32_t n, const ds4_model *m, const ds4_layer_weights *l, uint32_t il) {
    enum { STACK_N = 64u };
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    const uint32_t NH = ds4_hy4_layer_n_head(il), h0 = g[0]->tp_head0[il], hrun = g[0]->tp_heads[il];
    const uint32_t P = HY4_POOL_RATIO;
    bool ok = true;
    if (sparse) {
        ds4_gpu_hy4_select_row sel_stack[STACK_N];
        ds4_gpu_hy4_topk_row topk_stack[STACK_N];
        ds4_gpu_hy4_select_row *sel_desc = n <= STACK_N ? sel_stack : malloc((size_t)n * sizeof(*sel_desc));
        ds4_gpu_hy4_topk_row *topk_desc = n <= STACK_N ? topk_stack : malloc((size_t)n * sizeof(*topk_desc));
        if (!sel_desc || !topk_desc) {
            if (sel_desc != sel_stack) free(sel_desc);
            if (topk_desc != topk_stack) free(topk_desc);
            return false;
        }
        for (uint32_t r = 0; r < n; r++) {
            const uint32_t n_top = hy4_top_pool_count(g[r]->pool_rows);
            const uint32_t live = (pos[r] + 1u + P - 1u) / P;
            const uint32_t want = live > n_top ? live : n_top;
            const uint32_t n_comp = want < g[r]->pool_rows ? want : g[r]->pool_rows;
            sel_desc[r] = (ds4_gpu_hy4_select_row){ g[r]->layer[il].pool, n_comp, pos[r] };
            topk_desc[r] = (ds4_gpu_hy4_topk_row){ n_comp, n_top, pos[r] };
        }
        ok = ds4_gpu_hy4_select_score_batch_tensor(o->idx_scores, o->pool_rows, o->idx_q, sel_desc, o->idx_w,
                                                   HY4_N_INDEXER_HEAD, HY4_N_INDEXER_HEAD_DIM, P, n) != 0 &&
             ds4_gpu_hy4_topk_expand_batch_tensor(o->idx_sel, HY4_N_INDEXER_TOP_K, o->idx_scores, o->pool_rows,
                                                  topk_desc, P, n) != 0;
        if (sel_desc != sel_stack) free(sel_desc);
        if (topk_desc != topk_stack) free(topk_desc);
        if (!ok) return false;
    }
    ds4_gpu_hy4_attn_row attn_stack[STACK_N];
    ds4_gpu_hy4_attn_row *attn_desc = n <= STACK_N ? attn_stack : malloc((size_t)n * sizeof(*attn_desc));
    if (!attn_desc) return false;
    for (uint32_t r = 0; r < n; r++) {
        ds4_hy4_layer_cache *c = &g[r]->layer[il];
        const uint32_t sel_width = sparse ? hy4_top_pool_count(g[r]->pool_rows) * P + P : 0u;
        attn_desc[r] = (ds4_gpu_hy4_attn_row){ c->ring_latent, c->ring_rot, c->ring_rows, pos[r], sel_width };
    }
    ok = ds4_gpu_hy4_attention_nax_batch_tensor(o->heads_abs, o->q_abs, o->q, attn_desc, m->map, m->size,
                                                l->attn_sinks->abs_offset, sparse ? o->idx_sel : NULL,
                                                HY4_N_INDEXER_TOP_K, NH, hrun, h0, HY4_N_KV_LORA, HY4_N_ROT,
                                                HY4_N_HEAD_DIM, n, HY4_N_SWA, sparse) != 0;
    if (attn_desc != attn_stack) free(attn_desc);
    if (!ok) return false;
    static bool said;
    ds4_session_batch_say_once(&said, "ds4: HY4-Flash's session batch runs %u rows' KV fold, key pool, indexer and "
                                      "attention in direct batched dispatches (DS4_HY4_ATTN_BATCH=0 rolls back to "
                                      "taped replay)\n", n);
    g_hy4_attn_batch_look_calls++;
    return true;
}

static bool hy4_rows_views_ensure(hy4_rows *v[2], bool ready[2], const struct ds4_hy4_graph *o, uint32_t n,
                                  bool sparse) {
    const uint32_t k = sparse ? 1u : 0u;
    if (ready[k]) return true;
    const uint32_t nh = sparse ? HY4_N_HEAD : HY4_N_HEAD_SWA;
    for (uint32_t r = 0; r < n; r++) {
        ds4_gpu_tensor *sx = v[k][r].steer_x;
        const ds4_steering *st = v[k][r].steer;
        if (!hy4_rows_view(&v[k][r], o, r, nh)) {
            v[k][r].steer_x = sx;
            v[k][r].steer = st;
            fprintf(stderr, "ds4: HY4-Flash could not make views for batch row %u\n", r);
            return false;
        }
        v[k][r].steer_x = sx;
        v[k][r].steer = st;
    }
    ready[k] = true;
    return true;
}

static bool hy4_rows_layer(struct ds4_hy4_graph *o, struct ds4_hy4_graph **g, hy4_rows *v[2], bool views_ready[2],
                           const uint32_t *pos, uint32_t n, const ds4_model *m, const ds4_layer_weights *l,
                           uint32_t il, const hy4_batch_steering *batch) {
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    if (ds4_hy4_layer_has_engram(il) && !hy4_layer_engram(o, m, l, il, pos[0], n)) return false;
    if (!hy4_hc_read_in(o, m, l, false, n) || !hy4_attn_in(o, m, l, il, n, false, 0u))
        return false;
    bool any_mrope = false;
    for (uint32_t r = 0; r < n && !any_mrope; r++) any_mrope = g[r]->chunk_mrope;
    const bool batch_rope = n >= 2u && n <= HY4_BATCH_MAX && (hy4_attn_batch_on() || hy4_batch_tapes_on()) && !any_mrope;
    if (batch_rope) {
        uint32_t rope_pos[HY4_BATCH_MAX];
        for (uint32_t r = 0; r < n; r++) rope_pos[r] = g[r]->rope_pos0;
        if (!hy4_rows_batch_rope(o, rope_pos, n, il)) return false;
    }
    if (batch_rope && hy4_attn_batch_on() && hy4_decode_fold()) {
        if (!hy4_rows_own_batch(o, g, pos, n, m, l, il)) return false;
    } else {
        if (!hy4_rows_views_ensure(v, views_ready, o, n, sparse)) return false;
        const hy4_rows_stage_ctx sc = {g, v[sparse ? 1 : 0], pos, m, l, il, batch_rope};
        if (!hy4_rows_taped_run(n, hy4_rows_own_cb, (void *)&sc, true)) return false;
    }
    if (!hy4_attn_mid(o, m, l, il, n, false)) return false;
    if (hy4_rows_look_batch_possible(g, pos, n, il)) {
        if (!hy4_rows_look_batch(o, g, pos, n, m, l, il)) return false;
    } else {
        if (!hy4_rows_views_ensure(v, views_ready, o, n, sparse)) return false;
        const hy4_rows_stage_ctx sc = {g, v[sparse ? 1 : 0], pos, m, l, il, batch_rope};
        const bool tape_look = hy4_attn_nax_rows() && hy4_kv_half() && ds4_gpu_hy4_attention_nax_available();
        if (!hy4_rows_taped_run(n, hy4_rows_look_cb, (void *)&sc, tape_look)) return false;
    }
    if (sparse) {
        for (uint32_t r = 0; r < n; r++) {
            if (!g[r]->df || !g[r]->df->snap) continue;
            const uint32_t sel_width = hy4_top_pool_count(g[r]->pool_rows) * HY4_POOL_RATIO + HY4_POOL_RATIO;
            const uint64_t row_off = (uint64_t)r * HY4_N_INDEXER_TOP_K * sizeof(uint32_t);
            if (!hy4_dfly_snap_sel_at(g[r], o->idx_sel, row_off, il, 1u, sel_width)) return false;
        }
    }
    return hy4_attn_out(o, m, l, il, n, batch) && hy4_layer_ffn(o, m, l, il, n, batch);
}

static int g_hy4_batch_dfly_snap = -1;

static bool hy4_batch_dfly_snap_on(void) {
    if (g_hy4_batch_dfly_snap < 0)
        g_hy4_batch_dfly_snap = ds4_env_flag("DS4_HY4_BATCH_DFLY_SNAP", true) ? 1 : 0;
    return g_hy4_batch_dfly_snap != 0;
}

static const char *hy4_rows_head(struct ds4_hy4_graph *o, struct ds4_hy4_graph *const *g, uint32_t n,
                                 const ds4_engine *e, bool gpu_argmax) {
    const ds4_weights *w = &e->weights;
    const char *step = hy4_head_mix(o, w, &e->model, n);
    for (uint32_t c0 = 0; !step && c0 < n; c0 += DS4_SESSION_BATCH_ROWS) {
        const uint32_t cn = n - c0 < DS4_SESSION_BATCH_ROWS ? n - c0 : DS4_SESSION_BATCH_ROWS;
        ds4_gpu_tensor *logits[DS4_SESSION_BATCH_ROWS];
        for (uint32_t i = 0; i < cn; i++) logits[i] = g[c0 + i]->logits;
        step = hy4_head_project(o, w, &e->model, c0, cn, o->normed, o->batch_logits);
        if (!step) {
            if (gpu_argmax) {
                if (!ds4_gpu_core_argmax_rows_tensor(o->tok_ids, o->batch_logits, DS4_N_VOCAB, cn))
                    step = "batch argmax";
            } else if (!ds4_rows_logits_copy(logits, o->batch_logits, cn)) {
                step = "logits copy";
            }
        }
        for (uint32_t i = 0; !step && i < cn; i++) {
            hy4_dfly_state *df = g[c0 + i]->df;
            if (df && df->snap &&
                !ds4_gpu_tensor_copy(df->hidden, 0, o->normed, (uint64_t)i * HY4_N_EMBD * sizeof(float),
                                     (uint64_t)HY4_N_EMBD * sizeof(float)))
                step = "drafter hidden copy";
        }
    }
    return step;
}

static bool hy4_rows_step_mode(struct ds4_hy4_graph *o, ds4_decode_item *items, uint32_t n, const ds4_engine *e,
                               bool gpu_argmax) {
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    struct ds4_hy4_graph *g[HY4_BATCH_MAX];
    uint32_t pos[HY4_BATCH_MAX];
    int tok[HY4_BATCH_MAX];
    if (n == 0 || n > o->cap || n > sizeof(g) / sizeof(g[0]) || !hy4_head_bound(w)) return false;
    hy4_rows *v[2] = {calloc(n, sizeof(hy4_rows)), calloc(n, sizeof(hy4_rows))};
    hy4_batch_steering batch = {.views = v[0]};
    const bool dfly_snap = hy4_batch_dfly_snap_on();
    bool ok = v[0] && v[1];
    for (uint32_t r = 0; r < n; r++) {
        g[r] = items[r].session->hy4_graph;
        pos[r] = g[r]->pos;
        tok[r] = items[r].token;
        if (g[r]->df) {
            g[r]->df->snap_rows = 0u;
            g[r]->df->batch_snap = false;
            g[r]->df->snap = dfly_snap && g[r]->df->drafts ? 1u : 0u;
        }
    }
    bool views_ready[2] = {false, false};
    for (uint32_t r = 0; ok && r < n; r++) {
        const ds4_steering *st = &g[r]->steer;
        const bool attn = ds4_steering_on(st, true), ffn = ds4_steering_on(st, false);
        batch.attn |= attn;
        batch.ffn |= ffn;
        if (ok && (attn || ffn)) {
            v[0][r].steer_x = metal_graph_tensor_row_view(o->normed, r, HY4_N_EMBD);
            v[0][r].steer = st;
            ok = v[0][r].steer_x != NULL;
        }
        if (!ok) fprintf(stderr, "ds4: HY4-Flash could not make views for batch row %u\n", r);
    }
    ds4_gpu_hy4_attention_counters_reset();
    o->rows_exact = true;
    const uint32_t prev_verify_exact = ds4_gpu_verify_rows_exact();
    if (n > prev_verify_exact) ds4_gpu_set_verify_rows_exact(n);
    o->seam_fn = NULL;
    o->seam_read = NULL;
    ok = ok && hy4_rows_inputs(o, g, tok, pos, n, e);
    bool finite = hy4_finite_wanted(), reported = false;
    for (uint32_t r = 0; r < n; r++) finite = finite || g[r]->check_finite;
    const bool flush = o->tp_world < 2u && !finite && hy4_layer_flush();
    for (uint32_t il = 0; ok && il < HY4_N_TRUNK; il++) {
        ok = hy4_rows_layer(o, g, v, views_ready, pos, n, m, &w->layer[il], il, &batch);
        if (!ok) fprintf(stderr, "ds4: HY4-Flash's session batch failed at layer %u (%u sessions)\n", il, n);
        uint32_t bad = n;
        if (ok && finite) ok = hy4_finite_check(o, pos, 0, n, il, "the layer", &reported, &bad);
        if (bad < n) g[bad]->check_finite = true;
        if (ok && flush && il + 1u < HY4_N_TRUNK && ds4_core_commit_after(il, 0u, HY4_FLUSH_LAYERS) &&
            !ds4_gpu_flush_commands()) {
            fprintf(stderr, "ds4: HY4-Flash's session batch could not commit its batch after layer %u\n", il);
            ok = false;
        }
    }
    const char *step = ok ? hy4_rows_head(o, g, n, e, gpu_argmax) : NULL;
    if (step) {
        fprintf(stderr, "ds4: HY4-Flash's session batch %s failed (%u sessions)\n", step, n);
        ok = false;
    }
    for (uint32_t r = 0; r < n; r++) {
        if (g[r]->df) {
            g[r]->df->batch_snap = ok && g[r]->df->snap == 1u;
            g[r]->df->snap = 0u;
        }
        if (v[0]) hy4_rows_free(&v[0][r]);
        if (v[1]) hy4_rows_free(&v[1][r]);
    }
    free(v[0]);
    free(v[1]);
    ds4_gpu_set_verify_rows_exact(prev_verify_exact);
    return ok;
}

static bool hy4_rows_step(struct ds4_hy4_graph *o, ds4_decode_item *items, uint32_t n, const ds4_engine *e) {
    return hy4_rows_step_mode(o, items, n, e, false);
}

#ifdef DS4_HAS_BATCH_GPU_ARGMAX
static bool hy4_rows_step_argmax(struct ds4_hy4_graph *o, ds4_decode_item *items, uint32_t n, const ds4_engine *e) {
    return hy4_rows_step_mode(o, items, n, e, true);
}
#endif

typedef bool (*hy4_batch_encode_group_fn)(struct ds4_hy4_graph *, ds4_decode_item *, uint32_t, const ds4_engine *);

static bool hy4_rows_experts(struct ds4_hy4_graph *o, ds4_decode_item *items, uint32_t n, const ds4_engine *e) {
    o->rows_exact = true;
    return hy4_encode_experts(o, e, n, items[0].session->hy4_graph->pos, o->layer_start, o->layer_end);
}

static bool hy4_batch_encode_groups(ds4_decode_item *items, int count, const ds4_engine *e,
                                    hy4_batch_encode_group_fn encode_group) {
    struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
    uint32_t group = o->cap < HY4_BATCH_MAX ? o->cap : HY4_BATCH_MAX;
    if (group > (uint32_t)count) group = (uint32_t)count;
    if (e->tp.active && count > (int)(HY4_ROWS_MIN / 2u) && !ds4_gpu_tp_agree_min_u32(&group)) return false;
    bool prev_ended = false;
    for (uint32_t off = 0; off < (uint32_t)count;) {
        if (off && !prev_ended) {
            if (!(ds4_gpu_end_commands() && ds4_gpu_wait_committed())) {
                o->eng_gpu_used = false;
                return false;
            }
            if (!hy4_engram_gpu_ok(o)) return false;
            if (!ds4_gpu_begin_commands()) return false;
        }
        const uint32_t remain = (uint32_t)count - off;
        const uint32_t n = remain < group ? remain : group;
        const bool tp_window = hy4_tp_window_wanted(o, n, o->layer_start, o->layer_end);
        if (tp_window && !hy4_tp_window_begin(o, n, o->layer_start, o->layer_end)) return false;
        bool ok = encode_group(o, items + off, n, e);
        prev_ended = false;
        if (tp_window) {
            if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            if (!ok) (void)ds4_gpu_synchronize();
            if (!hy4_tp_window_end()) ok = false;
            if (ok && !hy4_engram_gpu_ok(o)) ok = false;
            o->eng_gpu_used = false;
            if (ok && !ds4_gpu_begin_commands()) ok = false;
            prev_ended = true;
        }
        if (!ok) {
            o->eng_gpu_used = false;
            return false;
        }
        off += n;
    }
    return true;
}

enum { HY4_WIDE_MAX_MEMBERS = 16, HY4_WIDE_GROUP_ROWS = DS4_TP_BATCH_MAX_ROWS };

static bool hy4_family_batch_support_ok(const ds4_engine *e) {
    return e->support_kind == DS4_SUPPORT_DFLASH;
}

static uint32_t hy4_family_batch_checked_descriptor(ds4_decode_item *items, int count, const ds4_engine *e) {
    if (!hy4_tp_opt_on() || !e || !e->tp.active || count < 2 || (uint32_t)count > DS4_TP_BATCH_MAX_ROWS)
        return 0u;
    if (items) {
        const struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
        if (!o || o->cap < (uint32_t)count || !hy4_tp_batch_rows(o, (uint32_t)count)) return 0u;
    } else if (g_hy4_tp_arm == HY4_TP_EXPERTS &&
               !hy4_tp_xin_batch_fits((uint32_t)count, (uint64_t)DS4_N_EMBD * sizeof(float))) {
        return 0u;
    }
    return ds4_tp_batch_rows_descriptor(items, count, e);
}

static bool hy4_family_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    if (!items || count < 2 || !e || e->backend != DS4_BACKEND_METAL) return false;
    bool any_repeat = false;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) ||
            !s->checkpoint_valid || !hy4_family_batch_session_ok(s, e))
            return false;
        int span_start = i;
        while (span_start > 0 && items[span_start - 1].session == s) span_start--;
        if (span_start < i) any_repeat = true;
        for (int k = 0; k < span_start; k++)
            if (items[k].session == s) return false;
    }
    if (!any_repeat) return true;
    if (!e->tp.active || e->tp.rank == 0 || count > HY4_WIDE_GROUP_ROWS) return false;
    const struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
    if (!o || o->cap < (uint32_t)count) return false;
    for (int i = 0; i < count;) {
        ds4_session *s = items[i].session;
        const struct ds4_hy4_graph *g = s->hy4_graph;
        int j = i + 1;
        while (j < count && items[j].session == s) j++;
        const uint32_t span_rows = (uint32_t)(j - i);
        if (g->pos + span_rows > g->ctx) return false;
        if (!g->tp_experts_only && span_rows > 1u &&
            (!g->df || g->df->verify || span_rows > HY4_DFLY_CHUNK))
            return false;
        i = j;
    }
    return true;
}

typedef struct {
    ds4_session *s;
    struct ds4_hy4_graph *g;
    const int *tokens;
    uint32_t pos0, rows, row0;
    bool sampled;
} hy4_wide_span;

static bool hy4_rows_step_spans(struct ds4_hy4_graph *o, const hy4_wide_span *spans, uint32_t n_spans,
                                uint32_t total_rows, const ds4_engine *e);

static bool hy4_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                    const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
                                    ds4_batch_paths *paths) {
    (void)prefill; (void)prefill_prompt; (void)prefill_rows;
    for (int i = 0; items && i < count; i++)
        if (items[i].session && items[i].session->spec_held.cb) ds4_spec_held_drop(&items[i].session->spec_held);
    bool any_repeat = false;
    for (int i = 1; i < count && !any_repeat; i++)
        any_repeat = items[i].session == items[i - 1].session;
    if (items[0].session->hy4_graph->tp_experts_only) {
        const bool ok = hy4_batch_encode_groups(items, count, e, hy4_rows_experts);
        if (ok) {
            paths->native_rows = true;
            if (any_repeat) paths->decode_logits = DS4_BATCH_LOGITS_MISSING;
        }
        return ok;
    }
    if (any_repeat) {
        if (!e->tp.active || e->tp.rank == 0 || count <= 0 || count > HY4_WIDE_GROUP_ROWS)
            return false;
        struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
        if (!o || o->cap < (uint32_t)count) return false;
        hy4_wide_span spans[HY4_WIDE_MAX_MEMBERS];
        int flat_toks[HY4_WIDE_GROUP_ROWS];
        uint32_t n_spans = 0u;
        for (int i = 0; i < count;) {
            if (n_spans >= HY4_WIDE_MAX_MEMBERS) return false;
            ds4_session *s = items[i].session;
            struct ds4_hy4_graph *g = s->hy4_graph;
            int j = i;
            while (j < count && items[j].session == s) {
                flat_toks[j] = items[j].token;
                j++;
            }
            const uint32_t span_rows = (uint32_t)(j - i);
            if (!g->df) return false;
            g->df->verify_rows = 0u;
            if (span_rows > 1u) {
                if (!hy4_verify_begin(g, g->pos, span_rows)) return false;
                memcpy(g->df->verify_tokens, flat_toks + i, (size_t)span_rows * sizeof(int));
            }
            spans[n_spans++] = (hy4_wide_span){
                .s = s, .g = g, .tokens = flat_toks + i,
                .pos0 = g->pos, .rows = span_rows, .row0 = (uint32_t)i, .sampled = false,
            };
            i = j;
        }
        const bool ok = hy4_rows_step_spans(o, spans, n_spans, (uint32_t)count, e);
        if (ok) {
            paths->native_rows = true;
            paths->decode_logits = DS4_BATCH_LOGITS_MISSING;
        }
        return ok;
    }
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    bool any_finite = hy4_finite_wanted();
    for (int i = 0; i < count && !any_finite; i++) any_finite = items[i].session->hy4_graph->check_finite;
    const bool gpu_argmax = count >= 2 && count <= (int)DS4_SESSION_BATCH_ROWS &&
                            !(e->tp.active && e->tp.rank != 0) && !any_finite &&
                            hy4_batch_owner(items, count)->cap >= (uint32_t)count &&
                            ds4_batch_gpu_argmax_wanted(items, count, e);
    const bool ok = hy4_batch_encode_groups(items, count, e, gpu_argmax ? hy4_rows_step_argmax : hy4_rows_step);
#else
    const bool gpu_argmax = false;
    const bool ok = hy4_batch_encode_groups(items, count, e, hy4_rows_step);
#endif
    static bool said;
    if (ok) {
        paths->native_rows = true;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        if (gpu_argmax) {
            paths->decode_gpu_argmax = true;
            paths->decode_logits = DS4_BATCH_LOGITS_FAMILY;
        }
#else
        (void)gpu_argmax;
#endif
        ds4_session_batch_say_once(&said, "ds4: HY4-Flash's session batch runs %d sessions' rows in one step, every "
                                          "dense projection over all rows on the core's exact multi-row forms; each "
                                          "session's rope, caches, indexer and attention on its own rows\n", count);
    }
    return ok;
}

static ds4_gpu_tensor *hy4_session_logits(const ds4_session *s) {
    return s->hy4_graph->logits;
}

static bool hy4_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                         const ds4_batch_paths *paths) {
    (void)e; (void)prefill;
    if (items[0].session->hy4_graph->tp_experts_only) return true;
    struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
    if (!hy4_engram_gpu_ok(o)) return false;
    if (paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING) return true;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (paths && paths->decode_gpu_argmax) {
        if (count <= 0 || count > (int)DS4_SESSION_BATCH_ROWS) return false;
        int32_t ids[DS4_SESSION_BATCH_ROWS];
        if (!ds4_gpu_tensor_read(o->tok_ids, 0, ids, (uint64_t)count * sizeof(ids[0]))) return false;
        const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (ds4_session_publish_batch_argmax(s, ids[i])) continue;
            if (!ds4_gpu_tensor_read(o->batch_logits, (uint64_t)i * row_bytes, s->logits, row_bytes)) return false;
            hy4_logits_check(s->hy4_graph, s->hy4_graph->pos, s->logits);
            ds4_session_publish_batch_host_logits(s);
        }
        return true;
    }
#endif
    if (!ds4_session_batch_read_logits(items, count, hy4_session_logits)) return false;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        hy4_logits_check(s->hy4_graph, s->hy4_graph->pos, s->logits);
    }
    return true;
}

static void hy4_family_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated,
                                       const ds4_batch_paths *paths) {
    (void)dense_updated;
    struct ds4_hy4_graph *g = s->hy4_graph;
    g->pos = pos + 1u;
    g->tp_last_rows = 1u;
    g->valid = true;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (!(paths && paths->decode_gpu_argmax)) s->logits_behind = g->tp_experts_only;
#else
    s->logits_behind = g->tp_experts_only;
#endif
    s->spec_window.n = 0;
    if (paths && paths->native_rows && !g->tp_experts_only && g->df && g->df->drafts && g->df->batch_snap) {
        g->df->snap_pos0 = pos;
        g->df->snap_rows = 1u;
        g->df->batch_snap = false;
        s->spec_window.draw_drafts = true;
    } else {
        s->spec_window.draw_drafts = false;
        hy4_dfly_forget(g);
    }
}

static int g_hy4_batch_spec_wide = -1;
static uint64_t g_hy4_wide_groups, g_hy4_wide_members;

static bool hy4_batch_spec_wide_on(void) {
    if (g_hy4_batch_spec_wide < 0)
        g_hy4_batch_spec_wide = ds4_env_flag("DS4_HY4_BATCH_SPEC_WIDE", true) ? 1 : 0;
    return g_hy4_batch_spec_wide != 0;
}

static bool hy4_batch_spec_sampled_on(void) {
    const char *v = getenv("DS4_BATCH_SPEC_SAMPLED");
    return !(v && strcmp(v, "0") == 0);
}

typedef struct {
    ds4_session *s;
    ds4_spec_greedy_round round;
    int32_t argmax[HY4_DFLY_CHUNK];
    double target_s;
    bool sampled;
} hy4_wide_member;

static bool hy4_rows_span_inputs(struct ds4_hy4_graph *o, const hy4_wide_span *spans, uint32_t n_spans,
                                 uint32_t total_rows, const ds4_engine *e) {
    const bool engram = hy4_range_has_engram(0, HY4_N_TRUNK - 1u);
    const bool gpu_engram = engram && hy4_engram_gpu_wanted(e, o);
    bool ok = total_rows > 0u && total_rows <= HY4_WIDE_GROUP_ROWS && n_spans <= HY4_WIDE_MAX_MEMBERS;
    int32_t tail[HY4_WIDE_MAX_MEMBERS][HY4_N_PLE_NGRAM - 1];
    int flat_tok[HY4_WIDE_GROUP_ROWS];
    o->eng_gpu_used = false;
    for (uint32_t s = 0; ok && s < n_spans; s++) {
        const hy4_wide_span *sp = &spans[s];
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++)
            tail[s][i] = sp->pos0 ? sp->g->eng_tail[i] : DS4_ENGRAM_DEAD;
        ok = hy4_engram_ids_build(sp->g, sp->tokens, sp->pos0, sp->rows, sp->row0, tail[s]);
        for (uint32_t r = 0; r < sp->rows; r++) flat_tok[sp->row0 + r] = sp->tokens[r];
    }
    if (ok && engram && !gpu_engram) ok = hy4_engram_stage(o, &e->model, spans[0].pos0, total_rows);
    for (uint32_t s = 0; ok && s < n_spans; s++)
        ok = hy4_positions(spans[s].g, o, spans[s].row0, spans[s].pos0, spans[s].rows);
    ok = ok && hy4_embed_tokens(o, e, flat_tok, total_rows);
    for (uint32_t s = 0; ok && s < n_spans; s++)
        ok = hy4_place_image_rows(spans[s].g, o->emb, spans[s].row0, spans[s].pos0, spans[s].rows);
    ok = ok && hy4_spread_embedding(o, total_rows);
    if (ok && gpu_engram) ok = hy4_engram_stage_gpu(o, &e->model, total_rows);
    for (uint32_t s = 0; ok && s < n_spans; s++) memcpy(spans[s].g->eng_tail, tail[s], sizeof(tail[s]));
    return ok;
}

typedef struct {
    const hy4_wide_span *spans;
    const hy4_rows *vs;
    const ds4_model *m;
    const ds4_layer_weights *l;
    uint32_t il;
    bool rope_done;
} hy4_spans_stage_ctx;

static bool hy4_spans_own_cb(void *ctx, uint32_t s) {
    const hy4_spans_stage_ctx *c = ctx;
    return hy4_attn_own_step(c->spans[s].g, &c->vs[s], c->m, c->l, c->il, c->spans[s].pos0, c->spans[s].rows, false,
                             c->rope_done, c->rope_done, false);
}

static bool hy4_spans_look_cb(void *ctx, uint32_t s) {
    const hy4_spans_stage_ctx *c = ctx;
    return hy4_attn_look_step(c->spans[s].g, &c->vs[s], c->m, c->l, c->il, c->spans[s].pos0, c->spans[s].rows, false);
}

static bool hy4_rows_span_layer(struct ds4_hy4_graph *o, const hy4_wide_span *spans, uint32_t n_spans,
                                uint32_t total_rows, hy4_rows *const *v, const ds4_model *m,
                                const ds4_layer_weights *l, uint32_t il) {
    const bool sparse = ds4_hy4_layer_is_sparse(il);
    const hy4_rows *vs = v[sparse ? 1 : 0];
    if (ds4_hy4_layer_has_engram(il) && !hy4_layer_engram(o, m, l, il, spans[0].pos0, total_rows)) return false;
    if (!hy4_hc_read_in(o, m, l, false, total_rows) || !hy4_attn_in(o, m, l, il, total_rows, false, 0u))
        return false;
    if (sparse) {
        for (uint32_t s = 0; s < n_spans; s++) {
            if (spans[s].g->df && spans[s].g->df->verify && !hy4_dfly_stash(spans[s].g, &vs[s], il, spans[s].rows))
                return false;
        }
    }
    bool any_mrope = false;
    for (uint32_t s = 0; s < n_spans && !any_mrope; s++) any_mrope = spans[s].g->chunk_mrope;
    const bool batch_rope = n_spans >= 2u && total_rows <= HY4_WIDE_GROUP_ROWS && hy4_batch_tapes_on() && !any_mrope;
    if (batch_rope) {
        uint32_t rope_pos[HY4_WIDE_GROUP_ROWS];
        for (uint32_t s = 0; s < n_spans; s++)
            for (uint32_t j = 0; j < spans[s].rows; j++)
                rope_pos[spans[s].row0 + j] = spans[s].g->rope_pos0 + j;
        if (!hy4_rows_batch_rope(o, rope_pos, total_rows, il)) return false;
    }
    const hy4_spans_stage_ctx sc = {spans, vs, m, l, il, batch_rope};
    if (!hy4_rows_taped_run(n_spans, hy4_spans_own_cb, (void *)&sc, true)) return false;
    if (!hy4_attn_mid(o, m, l, il, total_rows, false)) return false;
    const bool tape_look = hy4_attn_nax_rows() && hy4_kv_half() && ds4_gpu_hy4_attention_nax_available();
    if (!hy4_rows_taped_run(n_spans, hy4_spans_look_cb, (void *)&sc, tape_look)) return false;
    if (sparse) {
        for (uint32_t s = 0; s < n_spans; s++) {
            if (!spans[s].g->df || !spans[s].g->df->snap) continue;
            const uint32_t sel_width = hy4_top_pool_count(spans[s].g->pool_rows) * HY4_POOL_RATIO + HY4_POOL_RATIO;
            if (!hy4_dfly_snap_sel(spans[s].g, &vs[s], il, spans[s].rows, sel_width)) return false;
        }
    }
    return hy4_attn_out(o, m, l, il, total_rows, NULL) && hy4_layer_ffn(o, m, l, il, total_rows, NULL);
}

static const char *hy4_rows_span_head(struct ds4_hy4_graph *o, const hy4_wide_span *spans, uint32_t total_rows,
                                      const uint32_t *row_owner, const uint32_t *row_local, const ds4_engine *e) {
    const ds4_weights *w = &e->weights;
    const uint64_t E_bytes = (uint64_t)HY4_N_EMBD * sizeof(float);
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    const char *step = hy4_head_mix(o, w, &e->model, total_rows);
    for (uint32_t c0 = 0; !step && c0 < total_rows; c0 += DS4_SESSION_BATCH_ROWS) {
        const uint32_t cn = total_rows - c0 < DS4_SESSION_BATCH_ROWS ? total_rows - c0 : DS4_SESSION_BATCH_ROWS;
        step = hy4_head_project(o, w, &e->model, c0, cn, o->normed, o->batch_logits);
        if (!step) {
            ds4_gpu_tensor *pick = c0 ? ds4_gpu_tensor_view(o->tok_ids, (uint64_t)c0 * sizeof(int32_t),
                                                            (uint64_t)cn * sizeof(int32_t))
                                      : o->tok_ids;
            const bool aok = pick && ds4_gpu_core_argmax_rows_tensor(pick, o->batch_logits, DS4_N_VOCAB, cn) != 0;
            if (c0 && pick) ds4_gpu_tensor_free(pick);
            if (!aok) step = "verify argmax";
        }
        for (uint32_t i = 0; !step && i < cn; i++) {
            const uint32_t r = c0 + i, si = row_owner[r], lr = row_local[r];
            hy4_dfly_state *df = spans[si].g->df;
            if (!ds4_gpu_tensor_copy(df->hidden, (uint64_t)lr * E_bytes, o->normed, (uint64_t)i * E_bytes, E_bytes)) {
                step = "drafter hidden copy";
                break;
            }
            if (!ds4_gpu_tensor_copy(df->logits, (uint64_t)lr * V_bytes, o->batch_logits,
                                     (uint64_t)i * V_bytes, V_bytes)) {
                step = "verify logits copy";
                break;
            }
        }
    }
    return step;
}

static bool hy4_rows_step_spans(struct ds4_hy4_graph *o, const hy4_wide_span *spans, uint32_t n_spans,
                                uint32_t total_rows, const ds4_engine *e) {
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const bool run_head = !(e->tp.active && e->tp.rank > 0);
    if (n_spans == 0u || n_spans > HY4_WIDE_MAX_MEMBERS || total_rows == 0u ||
        total_rows > HY4_WIDE_GROUP_ROWS || total_rows > o->cap || (run_head && !hy4_head_bound(w)))
        return false;
    uint32_t row_owner[HY4_WIDE_GROUP_ROWS], row_local[HY4_WIDE_GROUP_ROWS], flat_pos[HY4_WIDE_GROUP_ROWS];
    for (uint32_t s = 0; s < n_spans; s++) {
        for (uint32_t r = 0; r < spans[s].rows; r++) {
            const uint32_t at = spans[s].row0 + r;
            if (at >= total_rows) return false;
            row_owner[at] = s;
            row_local[at] = r;
            flat_pos[at] = spans[s].pos0 + r;
        }
    }
    hy4_rows *v[2] = { calloc(n_spans, sizeof(hy4_rows)), calloc(n_spans, sizeof(hy4_rows)) };
    bool ok = v[0] && v[1];
    for (uint32_t s = 0; s < n_spans; s++) {
        hy4_dfly_state *df = spans[s].g->df;
        df->snap_rows = 0u;
        df->batch_snap = false;
        df->snap = df->drafts ? spans[s].rows : 0u;
        df->verify = spans[s].rows > 1u;
    }
    for (uint32_t s = 0; ok && s < n_spans; s++) {
        ok = hy4_rows_span_view(&v[0][s], o, spans[s].row0, spans[s].rows, HY4_N_HEAD_SWA) &&
             hy4_rows_span_view(&v[1][s], o, spans[s].row0, spans[s].rows, HY4_N_HEAD);
    }
    ds4_gpu_hy4_attention_counters_reset();
    o->rows_exact = true;
    const uint32_t prev_verify_exact = ds4_gpu_verify_rows_exact();
    if (total_rows > prev_verify_exact) ds4_gpu_set_verify_rows_exact(total_rows);
    o->seam_fn = NULL;
    o->seam_read = NULL;
    const bool tp_window = ok && hy4_tp_window_wanted(o, total_rows, o->layer_start, o->layer_end);
    if (tp_window && !hy4_tp_window_begin(o, total_rows, o->layer_start, o->layer_end)) ok = false;
    if (ok) ok = hy4_rows_span_inputs(o, spans, n_spans, total_rows, e);
    bool finite = hy4_finite_wanted(), reported = false;
    for (uint32_t s = 0; s < n_spans; s++) finite = finite || spans[s].g->check_finite;
    const bool flush = o->tp_world < 2u && !finite && hy4_layer_flush();
    for (uint32_t il = 0; ok && il < HY4_N_TRUNK; il++) {
        ok = hy4_rows_span_layer(o, spans, n_spans, total_rows, v, m, &w->layer[il], il);
        uint32_t bad = total_rows;
        if (ok && finite) ok = hy4_finite_check(o, flat_pos, 0, total_rows, il, "the layer", &reported, &bad);
        if (bad < total_rows) spans[row_owner[bad]].g->check_finite = true;
        if (ok && flush && il + 1u < HY4_N_TRUNK && ds4_core_commit_after(il, 0u, HY4_FLUSH_LAYERS) &&
            !ds4_gpu_flush_commands())
            ok = false;
    }
    if (tp_window) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        if (!ok) (void)ds4_gpu_synchronize();
        if (!hy4_tp_window_end()) ok = false;
        if (ok && !hy4_engram_gpu_ok(o)) ok = false;
        o->eng_gpu_used = false;
        if (ok && !ds4_gpu_begin_commands()) ok = false;
    }
    const char *step = (ok && run_head) ? hy4_rows_span_head(o, spans, total_rows, row_owner, row_local, e) : NULL;
    if (step) {
        fprintf(stderr, "ds4: HY4-Flash's packed verify %s failed (%u sessions, %u rows)\n", step, n_spans, total_rows);
        ok = false;
    }
    for (uint32_t s = 0; s < n_spans; s++) {
        hy4_dfly_state *df = spans[s].g->df;
        df->verify = false;
        df->snap = 0u;
        if (ok) {
            if (df->drafts) {
                df->snap_pos0 = spans[s].pos0;
                df->snap_rows = spans[s].rows;
            }
            if (spans[s].rows > 1u) df->verify_rows = spans[s].rows;
        } else {
            df->snap_rows = 0u;
            df->verify_rows = 0u;
        }
        if (v[0]) hy4_rows_free(&v[0][s]);
        if (v[1]) hy4_rows_free(&v[1][s]);
    }
    free(v[0]);
    free(v[1]);
    ds4_gpu_set_verify_rows_exact(prev_verify_exact);
    return ok;
}

static bool hy4_wide_keep(void *ctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    ds4_session *s = ctx;
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g->df;
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0]);
    (void)next;
    if (pos != df->verify_pos0 || ran != df->verify_rows || kept == 0u || kept > ran) return false;
    if (!hy4_verify_rewind(g, kept)) return false;
    if (s->spec_sampling) {
        memcpy(s->logits, df->host_logits + (size_t)(kept - 1u) * DS4_N_VOCAB, (size_t)V_bytes);
    } else if (!ds4_gpu_tensor_read(df->logits, (uint64_t)(kept - 1u) * V_bytes, s->logits, V_bytes)) {
        return false;
    }
    hy4_logits_check(g, pos + kept - 1u, s->logits);
    df->verify_rows = 0u;
    s->logits_behind = false;
    s->checkpoint_valid = true;
    return true;
}

static bool hy4_spec_wide_admit(const ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                const ds4_engine *e, int stride, uint32_t *group_limit_out) {
    if (!hy4_batch_spec_wide_on() || !items || !e || count < 2 || count > HY4_WIDE_MAX_MEMBERS || stride < 1)
        return false;
    if (e->backend != DS4_BACKEND_METAL || e->support_kind != DS4_SUPPORT_DFLASH ||
        e->distributed.role != DS4_DISTRIBUTED_NONE || e->ssd_streaming ||
        !hy4_head_bound(&e->weights))
        return false;
    const bool tp_leader = e->tp.active;
    if (tp_leader && (e->tp.rank != 0 || e->tp.vocab_split || !e->tp.ctx ||
                      !g_tp_block_ctx || ds4_tp_failed(e->tp.ctx)))
        return false;
    if (g_hy4_dfly.block < 2u || g_hy4_dfly.block > HY4_DFLY_CHUNK) return false;
    const bool sampled_ok = hy4_batch_spec_sampled_on();
    uint32_t max_block = 2u;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        const struct ds4_hy4_graph *g = s ? s->hy4_graph : NULL;
        if (!s || s->engine != e || !g || !g->df || !g->df->drafts || g->df->verify ||
            !g->df->hidden || !g->df->logits || !g->df->chain || !g->df->argmax || !g->df->host_logits ||
            g->df->block < 2u || g->df->block > HY4_DFLY_CHUNK || g->cap < g->df->block)
            return false;
        if (!hy4_family_batch_session_ok(s, e) || g->tp_experts_only ||
            g->steer.dirs || s->spec_next_held || s->spec_held.cb)
            return false;
        if (tp_leader) {
            const struct ds4_hy4_graph *g0 = items[0].session->hy4_graph;
            const bool world_ok = hy4_tp_opt_on()
                ? (g->tp_world >= 2u && g->tp_world <= DS4_ROWS_MAX_WORLD &&
                   g->tp_world == g0->tp_world && g->tp_attn == g0->tp_attn)
                : (g->tp_world == 2u);
            if (!world_ok || g->tp_rank != 0u || s->tp_session_id == 0 ||
                s->tp_workers_behind || s->tp_alone_whole || !g->tp_batch_out || !g->tp_batch_in)
                return false;
        } else if (g->tp_world > 1u) {
            return false;
        }
        if (items[i].token < 0 || (uint32_t)items[i].token >= DS4_N_VOCAB) return false;
        if (s->spec_sampling && (!sampled_ok || !s->spec_sampling->rng || !(s->spec_sampling->temperature > 0.0f)))
            return false;
        if (masks && masks[i].exclude_stop && ds4_spec_greedy_stop(s, &masks[i], items[i].token))
            return false;
        for (int j = 0; j < i; j++)
            if (items[j].session == s) return false;
        if (g->df->block > max_block) max_block = g->df->block;
    }
    const struct ds4_hy4_graph *o = hy4_batch_owner((ds4_decode_item *)items, count);
    const uint32_t min_group = tp_leader ? max_block + 2u : max_block;
    const uint32_t limit = o ? (o->cap < HY4_WIDE_GROUP_ROWS ? o->cap : HY4_WIDE_GROUP_ROWS) : 0u;
    if (!o || limit < min_group || (tp_leader && !hy4_tp_batch_rows(o, limit))) return false;
    if (group_limit_out) *group_limit_out = limit;
    return true;
}

static int hy4_wide_finish_sampled(hy4_wide_member *m, const ds4_decode_mask *mask, int *out, int stride,
                                   char *err, size_t errlen) {
    ds4_session *s = m->s;
    struct ds4_hy4_graph *g = s->hy4_graph;
    hy4_dfly_state *df = g->df;
    const uint32_t T = m->round.rows;
    const int *toks = m->round.tokens;
    if (!s->sample_probs) s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    ds4_spec_draws draws;
    ds4_spec_draws_fill(&draws, s->spec_sampling, T - 1u);
    uint32_t kept = T;
    int replacement = -1;
    for (uint32_t r = 0; r + 1u < T; r++) {
        if (ds4_spec_greedy_stop(s, mask, toks[r + 1u])) {
            kept = r + 1u;
            break;
        }
        int repl = -1;
        const int k = ds4_spec_keep_sampled(&draws, r, df->host_logits + (size_t)r * DS4_N_VOCAB,
                                            DS4_N_VOCAB, toks + r + 1u, 1u, s->sample_probs, &repl);
        if (k < 0) {
            if (err && errlen) snprintf(err, errlen, "HY4-Flash packed verify: exact sampling target distribution failed");
            return -1;
        }
        if (k == 0) {
            kept = r + 1u;
            replacement = repl;
            break;
        }
    }
    if (!hy4_wide_keep(s, m->round.pos, kept, T, m->argmax[kept - 1u])) {
        if (err && errlen) snprintf(err, errlen, "HY4-Flash packed verify: keeping verified sampled rows failed");
        return -1;
    }
    for (uint32_t i = 0; i < kept; i++) {
        token_vec_push(&s->checkpoint, toks[i]);
        out[i] = toks[i];
    }
    s->mtp_draft_valid = false;
    ds4_session_discard_deferred_logits(s);
    ds4_spec_window *win = &s->spec_window;
    win->cycles++;
    win->forwards += m->round.forwards;
    win->drafted += T - 1u;
    win->kept += kept - 1u;
    if (kept == T) win->full++;
    win->hist[kept - 1u]++;
    win->verify_s += m->target_s;
    win->last_end = now_sec();
    win->n = 0;
    int got = (int)kept;
    if (replacement >= 0) {
        if (!ds4_spec_block_takes(s, toks, kept, replacement)) {
            if (got < stride) out[got++] = replacement;
            win->draw_drafts = false;
        } else {
            ds4_spec_hold_next(s, replacement);
            win->draw_drafts = true;
        }
    } else {
        win->draw_drafts = true;
    }
    return got;
}

static int hy4_family_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                      ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                      char *err, size_t errlen) {
    if (items && count >= 2 && count <= HY4_WIDE_MAX_MEMBERS) {
        for (int i = 0; i < count; i++)
            if (items[i].session && items[i].session->spec_held.cb) ds4_spec_held_drop(&items[i].session->spec_held);
    }
    uint32_t group_limit = 0u;
    if (!accepted || !n_accepted || !hy4_spec_wide_admit(items, masks, count, e, stride, &group_limit))
        return DS4_BATCH_ROWS_REFUSED;
    struct ds4_hy4_graph *o = hy4_batch_owner(items, count);
    const ds4_spec_window_ops ops = {
        .chunk = g_hy4_dfly.block,
        .steps_alone = true,
        .by_cost = true,
        .block_drafts = true,
        .guard = true,
        .holds = true,
        .begin = hy4_window_begin,
        .keep = hy4_wide_keep,
        .draft = hy4_window_draft,
        .logits = hy4_window_logits,
    };
    hy4_wide_member members[HY4_WIDE_MAX_MEMBERS] = {0};
    ds4_spec_window saved_win[HY4_WIDE_MAX_MEMBERS];
    bool saved_held[HY4_WIDE_MAX_MEMBERS];
    const bool tp_mirror = e->tp.active && e->tp.rank == 0;
    const uint32_t fair_rows = (uint32_t)count > 0u && group_limit >= 2u * (uint32_t)count
        ? group_limit / (uint32_t)count : 2u;
    uint32_t remaining = 0u, n_multi = 0u;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        struct ds4_hy4_graph *g = s->hy4_graph;
        hy4_wide_member *m = &members[i];
        saved_win[i] = s->spec_window;
        saved_held[i] = s->spec_next_held;
        m->s = s;
        m->sampled = s->spec_sampling != NULL;
        s->spec_next_held = false;
        if (m->sampled && !s->spec_window.n && g->pos > 0u && g->df->snap_rows &&
            g->pos - 1u >= g->df->snap_pos0 && g->pos - 1u - g->df->snap_pos0 < g->df->snap_rows)
            s->spec_window.draw_drafts = true;
        const uint32_t win_rows = g->df->block < fair_rows ? g->df->block : fair_rows;
        ds4_spec_greedy_prepare(s, &ops, s, items[i].token, g->pos, g->ctx, win_rows, stride, &m->round);
        remaining += m->round.rows;
        if (m->round.rows > 1u) n_multi++;
    }
    if (tp_mirror && (remaining <= (uint32_t)count ||
                      n_multi < (remaining + group_limit - 1u) / group_limit)) {
        for (int i = 0; i < count; i++) {
            items[i].session->spec_window = saved_win[i];
            items[i].session->spec_next_held = saved_held[i];
        }
        return DS4_BATCH_ROWS_REFUSED;
    }
    bool ok = true;
    for (int i = 0; ok && i < count; i++) {
        struct ds4_hy4_graph *g = items[i].session->hy4_graph;
        hy4_wide_member *m = &members[i];
        if (m->round.rows > 1u) {
            ok = hy4_verify_begin(g, m->round.pos, m->round.rows);
            if (ok) memcpy(g->df->verify_tokens, m->round.tokens, m->round.rows * sizeof(int));
        }
    }
    int order[HY4_WIDE_MAX_MEMBERS];
    for (int i = 0; i < count; i++) order[i] = i;
    for (int i = 1; i < count; i++) {
        const int idx = order[i];
        int j = i - 1;
        while (j >= 0 && members[order[j]].round.rows < members[idx].round.rows) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = idx;
    }
    bool placed[HY4_WIDE_MAX_MEMBERS] = {0};
    int done_members = 0;
    uint32_t groups_run = 0u;
    const uint64_t V_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    while (ok && done_members < count) {
        hy4_wide_span spans[HY4_WIDE_MAX_MEMBERS];
        int span_member[HY4_WIDE_MAX_MEMBERS];
        uint32_t n_spans = 0u, total_rows = 0u;
        for (int k = 0; k < count; k++) {
            const int idx = order[k];
            if (placed[idx]) continue;
            hy4_wide_member *m = &members[idx];
            if (total_rows + m->round.rows > group_limit) continue;
            if (tp_mirror && remaining > group_limit &&
                remaining - (total_rows + m->round.rows) == 1u && total_rows >= 2u) continue;
            if (tp_mirror && remaining > group_limit && total_rows > n_spans && m->round.rows > 1u) {
                const uint32_t rem_after = remaining - (total_rows + m->round.rows);
                uint32_t rem_multi = 0u;
                for (int r_idx = k + 1; r_idx < count; r_idx++) {
                    if (!placed[order[r_idx]] && members[order[r_idx]].round.rows > 1u) rem_multi++;
                }
                const uint32_t min_rem_groups = (rem_after + group_limit - 1u) / group_limit;
                if (rem_after > 0u && rem_multi < min_rem_groups) continue;
            }
            spans[n_spans] = (hy4_wide_span){
                .s = m->s, .g = m->s->hy4_graph, .tokens = m->round.tokens,
                .pos0 = m->round.pos, .rows = m->round.rows, .row0 = total_rows, .sampled = m->sampled,
            };
            span_member[n_spans] = idx;
            placed[idx] = true;
            total_rows += m->round.rows;
            n_spans++;
            done_members++;
        }
        if (n_spans == 0u || (tp_mirror && total_rows <= n_spans)) {
            ok = false;
            break;
        }
        remaining -= total_rows;
        if (tp_mirror) {
            ds4_tp_batch_item wire[HY4_WIDE_GROUP_ROWS];
            for (uint32_t si = 0; si < n_spans; si++) {
                const hy4_wide_span *sp = &spans[si];
                for (uint32_t r = 0; r < sp->rows; r++)
                    wire[sp->row0 + r] = (ds4_tp_batch_item){
                        .session_id = sp->s->tp_session_id, .token = (int32_t)sp->tokens[r],
                    };
            }
            if (!ds4_tp_send_eval_batch(e->tp.ctx, wire, total_rows)) {
                if (err && errlen) snprintf(err, errlen, "tp: HY4-Flash spec_wide worker batch send failed");
                ok = false;
                break;
            }
        }
        const double started = now_sec();
#if defined(__APPLE__)
        const uint32_t tp_exec = tp_mirror ? hy4_family_batch_checked_descriptor(NULL, (int)total_rows, e) : 0u;
        const bool session_batch_mode = tp_mirror &&
            !ds4_tp_batch_coherent_gates_wanted(NULL, (int)total_rows, e, NULL, tp_exec);
        if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(1);
#endif
        ok = (!tp_mirror || ds4_gpu_wait_committed() != 0) &&
             ds4_gpu_begin_commands() != 0 && hy4_rows_step_spans(o, spans, n_spans, total_rows, e);
        ok = ds4_gpu_end_commands() != 0 && ok;
#if defined(__APPLE__)
        if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(0);
#endif
        if (e->tp.active && ds4_gpu_tp_failed()) {
            ds4_tp_mark_failed(e->tp.ctx);
            if (ok && err && errlen) snprintf(err, errlen, "tp: HY4-Flash spec_wide gate transport failed");
            ok = false;
        }
        ok = ok && hy4_engram_gpu_ok(o);
        const double elapsed = now_sec() - started;
        if (ok) groups_run++;
        int32_t group_argmax[HY4_WIDE_GROUP_ROWS];
        ok = ok && ds4_gpu_tensor_read(o->tok_ids, 0, group_argmax, (uint64_t)total_rows * sizeof(int32_t)) != 0;
        for (uint32_t si = 0; ok && si < n_spans; si++) {
            hy4_wide_member *m = &members[span_member[si]];
            hy4_dfly_state *df = m->s->hy4_graph->df;
            const uint32_t sr = m->round.rows;
            memcpy(m->argmax, group_argmax + spans[si].row0, (size_t)sr * sizeof(int32_t));
            for (uint32_t r = 0; ok && r < sr; r++)
                if (m->argmax[r] < 0 || (uint32_t)m->argmax[r] >= DS4_N_VOCAB) ok = false;
            if (ok && m->sampled)
                ok = ds4_gpu_tensor_read(df->logits, 0, df->host_logits, (uint64_t)sr * V_bytes) != 0;
            m->round.forwards = 1u;
            m->target_s = elapsed;
        }
        if (ok && tp_mirror)
            ok = ds4_tp_leader_wait_command_ack(e->tp.ctx, 0, "HY4-Flash spec_wide verify", err, errlen);
    }
    for (int i = 0; ok && i < count; i++) {
        hy4_wide_member *m = &members[i];
        ds4_session *s = m->s;
        struct ds4_hy4_graph *g = s->hy4_graph;
        int *out = accepted + (size_t)i * (size_t)stride;
        const ds4_decode_mask *mask = masks ? &masks[i] : NULL;
        int got = -1;
        if (m->round.rows == 1u) {
            if (m->sampled) memcpy(s->logits, g->df->host_logits, (size_t)V_bytes);
            else ok = ds4_gpu_tensor_read(g->df->logits, 0, s->logits, V_bytes) != 0;
            if (ok) {
                hy4_logits_check(g, m->round.pos, s->logits);
                g->pos = m->round.pos + 1u;
                g->valid = true;
                s->logits_behind = false;
                s->checkpoint_valid = true;
                s->mtp_draft_valid = false;
                token_vec_push(&s->checkpoint, m->round.tokens[0]);
                ds4_session_discard_deferred_logits(s);
                m->round.started = now_sec() - m->target_s;
                got = ds4_spec_greedy_finish(s, &ops, s, &m->round, m->argmax, mask, out, err, errlen);
            }
        } else if (m->sampled) {
            got = hy4_wide_finish_sampled(m, mask, out, stride, err, errlen);
        } else {
            s->mtp_draft_valid = false;
            ds4_session_discard_deferred_logits(s);
            m->round.started = now_sec() - m->target_s;
            got = ds4_spec_greedy_finish(s, &ops, s, &m->round, m->argmax, mask, out, err, errlen);
        }
        ok = ok && got > 0;
        if (ok && tp_mirror && s->checkpoint.len < (int)(m->round.pos + m->round.rows)) {
            if (!ds4_tp_send_rewind(e->tp.ctx, s->tp_session_id, s->checkpoint.len)) {
                s->checkpoint_valid = false;
                if (err && errlen && !err[0]) snprintf(err, errlen, "tp: HY4-Flash spec_wide worker rewind send failed");
                ok = false;
            }
        }
        if (ok) {
            n_accepted[i] = got;
            for (int j = got; j < stride; j++) out[j] = -1;
        }
    }
    if (!ok) {
        (void)ds4_gpu_synchronize();
        o->eng_gpu_used = false;
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            struct ds4_hy4_graph *g = s->hy4_graph;
            s->spec_next_held = false;
            s->spec_window.n = 0;
            s->spec_window.draw_drafts = false;
            g->valid = false;
            g->eng_gpu_used = false;
            if (g->df) {
                g->df->verify = false;
                g->df->snap = 0u;
                g->df->verify_rows = 0u;
                hy4_dfly_forget(g);
            }
        }
        if (err && errlen && !err[0]) snprintf(err, errlen, "HY4-Flash DFly2 packed verify failed");
        return 1;
    }
    g_hy4_wide_groups += groups_run;
    g_hy4_wide_members += (uint64_t)count;
    return 0;
}

static bool hy4_family_drafts_rewind_in_place(const ds4_session *s) {
    (void)s;
    return false;
}

static bool hy4_family_rewind_state(ds4_session *s, int pos) {
    if (!s || !s->hy4_graph || pos <= 0) return false;
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g->valid) return false;
    if (g->tp_experts_only) {
        if ((uint32_t)pos >= g->pos) return false;
        g->pos = (uint32_t)pos;
        s->logits_behind = true;
        return true;
    }
    hy4_dfly_state *df = g->df;
    if (!df || df->verify_rows <= 1u || df->verify_pos0 + df->verify_rows != g->pos)
        return false;
    if ((uint32_t)pos <= df->verify_pos0 || (uint32_t)pos >= g->pos)
        return false;
    const uint32_t kept = (uint32_t)pos - df->verify_pos0;
    const bool ok = hy4_verify_rewind(g, kept) && g->pos == (uint32_t)pos;
    df->verify_rows = 0u;
    if (ok) s->logits_behind = true;
    else g->valid = false;
    return ok;
}
#endif

static size_t hy4_family_layer_kv_bytes(uint32_t il, int ctx_size, uint32_t prefill_chunk) {
    const uint64_t ring = hy4_layer_ring_rows(il, (uint32_t)ctx_size, hy4_prefill_cap_for(prefill_chunk, (uint32_t)ctx_size));
    uint64_t bytes = ring * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem();
    if (ds4_hy4_layer_is_sparse(il)) {
        const uint64_t pool = ((uint64_t)ctx_size + HY4_POOL_RATIO - 1u) / HY4_POOL_RATIO;
        bytes += pool * HY4_N_INDEXER_HEAD_DIM * sizeof(float) + HY4_POOL_CARRY_BYTES;
    }
    return (size_t)bytes;
}

static uint64_t hy4_streaming_slot_bytes(uint64_t triplet_bytes) {
    return ds4_moe_exact_stream_slot_bytes(triplet_bytes, (uint64_t)getpagesize(), true);
}

static uint64_t hy4_streaming_expert_peak_bytes(const ds4_engine *e, int ctx_size, uint64_t cache_bytes) {
    const ds4_weights *w = &e->weights;
    const uint32_t first = w->bound_layer_start < HY4_N_LEADING_DENSE ?
        HY4_N_LEADING_DENSE : w->bound_layer_start;
    const uint32_t last = w->bound_layer_end;
    uint64_t triplet = 0;
    if (first > last || !ds4_streaming_routed_expert_bytes(w, &triplet)) return 0;
    const uint64_t page = (uint64_t)getpagesize();
    if (hy4_moe_per_row()) return ds4_moe_compare_stream_peak_bytes(triplet, HY4_N_EXPERT_USED, page);
    const uint32_t ctx = ctx_size > 0 ? (uint32_t)ctx_size : 4096u;
    const uint32_t cap = hy4_prefill_cap_for(e->prefill_chunk, ctx);
    uint32_t rows = ctx < cap ? ctx : cap;
    uint32_t batch = engine_placement_session_count(e);
    if (batch > HY4_BATCH_MAX) batch = HY4_BATCH_MAX;
    if (batch > cap) batch = cap;
    if (batch > rows) rows = batch;
    const uint64_t cold = ds4_moe_exact_stream_cold_bytes(triplet, HY4_N_FF_EXP, page);
    const uint64_t cached = ds4_moe_exact_stream_cache_bytes(cache_bytes, rows,
        HY4_N_EXPERT_USED, HY4_N_EXPERT, last - first + 1u, e->ssd_streaming_cache_experts);
    return cached > cold ? cached : cold;
}

static uint64_t hy4_streaming_prefill_headroom_bytes(const ds4_engine *e) {
    if (!e) return 0;
    const ds4_weights *w = &e->weights;
    const uint32_t first = w->bound_layer_start < HY4_N_LEADING_DENSE ?
        HY4_N_LEADING_DENSE : w->bound_layer_start;
    const uint32_t last = w->bound_layer_end;
    uint64_t largest = 0;
    for (uint32_t il = first; il <= last && il < DS4_N_LAYER; il++) {
        uint64_t bytes = 0;
        if (!streaming_layer_routed_expert_bytes(&w->layer[il], &bytes)) continue;
        if (bytes > largest) largest = bytes;
    }
    if (!largest || largest > UINT64_MAX / ((uint64_t)HY4_N_EXPERT * 2u)) return 0;
    return largest * ((uint64_t)HY4_N_EXPERT * 2u);
}

static const ds4_disk_table_spec hy4_disk_table_spec = {
    .tensor_type = DS4_TENSOR_F8_E4M3,
    .require_page_align = false,
    .layout_error = "HY4-Flash requires an e4m3 Engram table of at most 160 values a row",
    .resident_error = "unsupported HY4-Flash resident tensor type",
    .align_error = "HY4-Flash's Engram table must follow the weights it reads",
    .changed_error = "HY4-Flash's GGUF changed while opening its Engram table",
};

static void hy4_configure_disk_table(ds4_model *m, const char *path) {
    ds4_model_configure_disk_table_common(m, path, "HY4-Flash Engram table");
}

const ds4_family_ops ds4_family_hy4 = {
    .name = "HY4-Flash",
    .load.validate_config = hy4_validate_config,
    .load.disk_table = &hy4_disk_table_spec,
    .load.configure_disk_table = hy4_configure_disk_table,
    .load.check = hy4_family_check,
    .load.vision_supported = hy4_family_vision_supported,
#ifndef DS4_NO_GPU
    .load.prepare = hy4_family_prepare,
    .load.vision_bind = hy4_family_vision_bind,
    .load.vision_encode_image = hy4_family_vision_encode_image,
#endif
    .load.vision_placeholders = true,
    .load.ssd_static_decode_spans = true,
    .streaming.largest_slot = true,
    .streaming.slice_without_experts = true,
    .streaming.bypass_cache = hy4_moe_per_row,
    .streaming.slot_bytes = hy4_streaming_slot_bytes,
    .streaming.expert_peak_bytes = hy4_streaming_expert_peak_bytes,
    .streaming.prefill_headroom_bytes = hy4_streaming_prefill_headroom_bytes,
    .weights.bind_output = weights_bind_hy4_output,
    .weights.output_head = weights_hy4_output_head,
    .weights.partial_output_head = weights_hy4_partial_output_head,
    .weights.bind_layer = weights_bind_hy4_layer,
    .weights.nextn_apart = true,
    .weights.layer_has_required = weights_hy4_layer_has_required,
    .weights.validate_layout = weights_validate_hy4_layout,
    .chat.tokenize = bpe_tokenize_text_joyai,
    .chat.markers = hy4_markers,
    .chat.think_prefix = hy4_think_prefix,
    .chat.encode_prompt = hy4_encode_prompt,
    .chat.append_message = hy4_append_message,
    .chat.append_assistant_prefix = hy4_append_assistant_prefix,
    .chat.vision_turn_open = hy4_vision_turn_open,
    .chat.vision_turn_text = hy4_tokenize_escaped,
    .chat.vision_turn_close = hy4_vision_turn_close,
    .chat.append_system_rendered = hy4_append_system_rendered,
    .chat.image_messages = true,
    .chat.think_max_any_context = true,
    .stage.one_residual = false,
    .stage.image_spans = true,
    .stage.payload_shape = &hy4_payload_shape,
    .tp.coherent_gates = true,
    .tp.expert_slots_unused = "HY4-Flash's ranks own whole experts by range and sum their pairs exactly",
    .tp.prefill_expert_shares_unused = "HY4-Flash's prefill chunks take decode's expert shares",
    .tp.prefill_dense_shares_unused = "HY4-Flash's prefill attention runs on rank 0, or by decode's heads under "
                                      "DS4_HY4_TP_ATTN_SPLIT",
    .tp.prefill_rows_shares_unused = "HY4-Flash's prefill has no rows split",
#ifndef DS4_NO_GPU
    .session.create = hy4_session_create,
    .session.payload_bytes = hy4_session_payload_bytes,
    .session.save_payload = hy4_session_save_payload,
    .session.load_payload = hy4_session_load_payload,
    .session.set_power = hy4_family_set_power,
    .session.steering = hy4_family_steering,
    .session.steering_loaded = ds4_steering_session_loaded,
    .session.steering_ffn = ds4_steering_session_ffn,
    .session.set_steering_ffn = ds4_steering_session_set_ffn,
    .session.drafts_rewind_in_place = hy4_family_drafts_rewind_in_place,
    .session.rewind_state = hy4_family_rewind_state,
    .session.draft_counts = ds4_spec_window_draft_counts,
    .spec.draft_tokens = hy4_family_draft_tokens,
    .spec.argmax_cycle = hy4_family_argmax_cycle,
    .tp.worker_verify = hy4_family_worker_verify,
    .stage.spec_ready = hy4_stage_spec_ready,
    .stage.spec_drafts = hy4_stage_spec_drafts,
    .stage.spec_judge = hy4_stage_spec_judge,
    .stage.spec_commit = hy4_stage_spec_commit,
    .stage.spec_draft = hy4_stage_spec_draft,
#endif
    .memory.graph_context = hy4_family_graph_context,
    .memory.layer_kv_bytes = hy4_family_layer_kv_bytes,
    .memory.slice_context = hy4_family_slice_context,
#ifndef DS4_NO_GPU
    .stage.eval = hy4_stage_eval,
    .stage.read_ahead = hy4_family_stage_read_ahead,
    .stage.verify = hy4_stage_verify,
    .stage.reset = hy4_stage_reset,
    .stage.output_head = hy4_stage_output_head,
    .stage.payload_bytes = hy4_stage_payload_bytes,
    .stage.save_payload = hy4_stage_save_payload,
    .stage.load_payload = hy4_stage_load_payload,
    .tp.open = hy4_family_tp_open,
    .tp.bind = hy4_family_tp_bind,
    .tp.gate_schedule = hy4_family_tp_gate_schedule,
    .tp.residual_hash = hy4_family_residual_hash,
    .tp.attention_cut = hy4_family_tp_attention_cut,
    .tp.leader_alone = hy4_family_tp_leader_alone,
    .tp.leader_alone_refused = hy4_tp_leader_alone_refused,
    .tp.lockstep_min_rows = hy4_family_tp_lockstep_min_rows,
    .stage.helper_env = hy4_family_stage_helper_env,
    .stage.helper_env_names = hy4_family_stage_helper_env_names,
    .stage.lower_bytes = hy4_stage_lower_bytes,
    .stage.export_lower = hy4_stage_export_lower,
    .stage.import_lower = hy4_stage_import_lower,
    .stage.range_bytes = hy4_stage_range_bytes,
    .stage.export_range = hy4_stage_export_range,
    .stage.import_range = hy4_stage_import_range,
    .stage.seat_bytes = hy4_family_stage_seat_bytes,
    .stage.export_seat = hy4_family_stage_export_seat,
    .stage.seat = hy4_family_stage_seat,
    .stage.seat_ring = hy4_family_stage_seat_ring,
    .stage.carries = true,
    .stage.helps_images = true,
    .stage.set_position = hy4_family_stage_set_position,
    .tp.disk_tables = ds4_model_ngram_disk_tables,
    .tp.auto_leader_tables = hy4_family_tp_auto_leader_tables,
    .prefill = hy4_prefill,
    .decode = hy4_decode,
    .verify = hy4_verify,
    .release = hy4_release,
    .memory.shares_workspace = ds4_engine_session_workspace_allowed,
    .memory.free_workspace = hy4_workspace_free,
    .memory.session_context = hy4_family_session_context,
    .memory.gpu_table_bytes = hy4_family_gpu_table_bytes,
    .batch.support_ok = hy4_family_batch_support_ok,
    .batch.supported = hy4_family_batch_supported,
    .batch.session_ok = hy4_family_batch_session_ok,
    .batch.encode = hy4_family_batch_encode,
    .batch.read_logits = hy4_family_batch_read_logits,
    .batch.committed = hy4_family_batch_committed,
    .batch.spec_wide = hy4_family_batch_spec_wide,
    .batch.checked_descriptor = hy4_family_batch_checked_descriptor,
    .batch.group_width = DS4_TP_BATCH_MAX_ROWS,
    .batch.log_family = "hy4",
    .batch.no_mixed_prefill = true,
#endif
    .drafter.bind = hy4_drafter_bind,
    .drafter.head_embeds = true,
};

