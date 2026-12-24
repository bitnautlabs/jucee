#include "../ds4_unity.c"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    exit(1); \
} } while (0)

enum {
    SYN_LAYERS = 3,
    SYN_LEADING_DENSE = 1,
    SYN_EMBD = 256,
    SYN_VOCAB = 256,
    SYN_FF_DENSE = 256,
    SYN_FF_EXP = 256,
    SYN_EXPERT = 128,
    SYN_EXPERT_USED = 8,
    SYN_HC = 4,
    SYN_KDA_HEAD = 4,
    SYN_KDA_HEAD_DIM = 128,
    SYN_KDA_CONV = 4,
    SYN_CTX = 64,
    SYN_PROMPT = 4,
    SYN_DECODE = 4,
    SYN_MAX_TENSORS = 128
};

static uint32_t g_rng = 0x53a19c7du;

static uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float rand_sym(float amp) {
    return ((float)(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f) * amp;
}

static uint64_t row_bytes_of(uint32_t type, uint64_t cols) {
    if (type == DS4_TENSOR_F32) return cols * 4u;
    if (type == DS4_TENSOR_BF16) return cols * 2u;
    if (type == DS4_TENSOR_Q8_0) return (cols / 32u) * 34u;
    if (type == DS4_TENSOR_Q4_K) return (cols / 256u) * 144u;
    if (type == DS4_TENSOR_Q2_K) return (cols / 256u) * 84u;
    if (type == DS4_TENSOR_IQ2_XXS) return (cols / 256u) * 66u;
    CHECK(0);
    return 0;
}

typedef struct {
    ds4_model model;
    ds4_weights weights;
    ds4_tensor tensors[SYN_MAX_TENSORS];
    uint32_t n_tensors;
    uint8_t *map;
    uint64_t size;
    int fd;
} syn_glm53;

static ds4_tensor *add_tensor(syn_glm53 *syn, uint64_t *at, uint32_t type,
                              uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    CHECK(syn->n_tensors < SYN_MAX_TENSORS);
    ds4_tensor *t = &syn->tensors[syn->n_tensors++];
    memset(t, 0, sizeof(*t));
    const uint64_t rows = ndim == 1u ? 1u : (ndim == 2u ? d1 : d1 * d2);
    const uint64_t elems = ndim == 1u ? d0 : (ndim == 2u ? d0 * d1 : d0 * d1 * d2);
    const uint64_t bytes = rows * row_bytes_of(type, d0);
    t->ndim = ndim;
    t->dim[0] = d0;
    t->dim[1] = ndim >= 2u ? d1 : 1u;
    t->dim[2] = ndim >= 3u ? d2 : 1u;
    t->type = type;
    t->abs_offset = *at;
    t->elements = elems;
    t->bytes = bytes;
    *at = (*at + bytes + 16383u) & ~(uint64_t)16383u;
    return t;
}

static void fill_tensor_f32_or_bf16(uint8_t *map, const ds4_tensor *t, float base, float amp) {
    for (uint64_t i = 0; i < t->elements; i++) {
        const float v = base + rand_sym(amp);
        if (t->type == DS4_TENSOR_F32) {
            memcpy(map + t->abs_offset + i * 4u, &v, 4u);
        } else {
            uint32_t bits = 0;
            memcpy(&bits, &v, 4u);
            const uint16_t h = (uint16_t)(bits >> 16);
            memcpy(map + t->abs_offset + i * 2u, &h, 2u);
        }
    }
}

static void fill_tensor_quant(uint8_t *map, const ds4_tensor *t) {
    uint8_t *p = map + t->abs_offset;
    if (t->type == DS4_TENSOR_Q8_0) {
        const uint64_t n = t->bytes / 34u;
        for (uint64_t b = 0; b < n; b++, p += 34u) {
            const _Float16 d = (_Float16)(0.004f + 0.003f * (rand_sym(1.0f) + 1.0f));
            memcpy(p, &d, sizeof(d));
            for (uint64_t i = 2u; i < 34u; i++) p[i] = (uint8_t)(next_u32() >> 24);
        }
        return;
    }
    if (t->type == DS4_TENSOR_Q4_K) {
        const uint64_t n = t->bytes / 144u;
        for (uint64_t b = 0; b < n; b++, p += 144u) {
            const _Float16 d = (_Float16)(0.004f + 0.003f * (rand_sym(1.0f) + 1.0f));
            const _Float16 dm = (_Float16)(0.001f + 0.002f * (rand_sym(1.0f) + 1.0f));
            memcpy(p, &d, sizeof(d));
            memcpy(p + 2u, &dm, sizeof(dm));
            for (uint64_t i = 4u; i < 144u; i++) p[i] = (uint8_t)(next_u32() >> 24);
        }
        return;
    }
    if (t->type == DS4_TENSOR_Q2_K) {
        const uint64_t n = t->bytes / 84u;
        for (uint64_t b = 0; b < n; b++, p += 84u) {
            for (uint64_t i = 0; i < 80u; i++) p[i] = (uint8_t)(next_u32() >> 24);
            const _Float16 d = (_Float16)(0.004f + 0.003f * (rand_sym(1.0f) + 1.0f));
            const _Float16 dm = (_Float16)(0.001f + 0.002f * (rand_sym(1.0f) + 1.0f));
            memcpy(p + 80u, &d, sizeof(d));
            memcpy(p + 82u, &dm, sizeof(dm));
        }
        return;
    }
    if (t->type == DS4_TENSOR_IQ2_XXS) {
        const uint64_t n = t->bytes / 66u;
        for (uint64_t b = 0; b < n; b++, p += 66u) {
            const _Float16 d = (_Float16)(0.004f + 0.003f * (rand_sym(1.0f) + 1.0f));
            memcpy(p, &d, sizeof(d));
            for (uint64_t i = 2u; i < 66u; i++) p[i] = (uint8_t)(next_u32() >> 24);
        }
        return;
    }
    CHECK(0);
}

static void init_syn_shape(void) {
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_family = &ds4_family_glm53;
    g_ds4_shape.n_layer = SYN_LAYERS;
    g_ds4_shape.n_nextn_predict = 0;
    g_ds4_shape.n_leading_dense = SYN_LEADING_DENSE;
    g_ds4_shape.n_embd = SYN_EMBD;
    g_ds4_shape.n_vocab = SYN_VOCAB;
    g_ds4_shape.n_ff_dense = SYN_FF_DENSE;
    g_ds4_shape.n_ff_exp = SYN_FF_EXP;
    g_ds4_shape.n_expert = SYN_EXPERT;
    g_ds4_shape.n_expert_used = SYN_EXPERT_USED;
    g_ds4_shape.n_expert_shared = 1;
    g_ds4_shape.n_hc = SYN_HC;
    g_ds4_shape.n_hc_sinkhorn_iter = 4;
    g_ds4_shape.n_kda_head = SYN_KDA_HEAD;
    g_ds4_shape.n_kda_head_dim = SYN_KDA_HEAD_DIM;
    g_ds4_shape.n_kda_conv = SYN_KDA_CONV;
    g_ds4_shape.n_head = 8;
    g_ds4_shape.n_head_kv = 1;
    g_ds4_shape.n_head_dim = 512;
    g_ds4_shape.n_value_dim = 256;
    g_ds4_shape.n_rot = 0;
    g_ds4_shape.n_lora_q = 256;
    g_ds4_shape.n_kv_lora = 512;
    g_ds4_shape.n_key_mla = 256;
    g_ds4_shape.n_value_mla = 256;
    g_ds4_shape.n_indexer_head = 8;
    g_ds4_shape.n_indexer_head_dim = 128;
    g_ds4_shape.n_indexer_top_k = 64;
}

static void build_syn_glm53(syn_glm53 *syn, uint32_t gate_type, uint32_t down_type, uint32_t seed) {
    memset(syn, 0, sizeof(*syn));
    g_rng = seed;
    const uint64_t hc_dim = (uint64_t)SYN_HC * SYN_EMBD;
    const uint64_t hc_mix = (uint64_t)SYN_HC * (SYN_HC + 2u);
    const uint64_t kda_proj = (uint64_t)SYN_KDA_HEAD * SYN_KDA_HEAD_DIM;
    uint64_t at = 0;

    syn->weights.token_embd = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_VOCAB, 0);
    for (uint32_t il = 0; il < SYN_LAYERS; il++) {
        ds4_layer_weights *l = &syn->weights.layer[il];
        l->hc_attn_fn = add_tensor(syn, &at, DS4_TENSOR_BF16, 2, hc_dim, hc_mix, 0);
        l->hc_attn_scale = add_tensor(syn, &at, DS4_TENSOR_F32, 1, 3, 0, 0);
        l->hc_attn_base = add_tensor(syn, &at, DS4_TENSOR_F32, 1, hc_mix, 0, 0);
        l->hc_ffn_fn = add_tensor(syn, &at, DS4_TENSOR_BF16, 2, hc_dim, hc_mix, 0);
        l->hc_ffn_scale = add_tensor(syn, &at, DS4_TENSOR_F32, 1, 3, 0, 0);
        l->hc_ffn_base = add_tensor(syn, &at, DS4_TENSOR_F32, 1, hc_mix, 0, 0);
        l->attn_norm = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_EMBD, 0, 0);
        l->kda_q = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, kda_proj, 0);
        l->kda_k = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, kda_proj, 0);
        l->kda_v = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, kda_proj, 0);
        l->kda_q_conv = add_tensor(syn, &at, DS4_TENSOR_F32, 2, SYN_KDA_CONV, kda_proj, 0);
        l->kda_k_conv = add_tensor(syn, &at, DS4_TENSOR_F32, 2, SYN_KDA_CONV, kda_proj, 0);
        l->kda_v_conv = add_tensor(syn, &at, DS4_TENSOR_F32, 2, SYN_KDA_CONV, kda_proj, 0);
        l->kda_f_a = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_KDA_HEAD_DIM, 0);
        l->kda_f_b = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_KDA_HEAD_DIM, kda_proj, 0);
        l->kda_dt_bias = add_tensor(syn, &at, DS4_TENSOR_F32, 1, kda_proj, 0, 0);
        l->kda_a_log = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_KDA_HEAD, 0, 0);
        l->kda_beta = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_KDA_HEAD, 0);
        l->kda_g_a = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_KDA_HEAD_DIM, 0);
        l->kda_g_b = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_KDA_HEAD_DIM, kda_proj, 0);
        l->kda_o_norm = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_KDA_HEAD_DIM, 0, 0);
        l->kda_output = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, kda_proj, SYN_EMBD, 0);
        l->ffn_norm = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_EMBD, 0, 0);
        if (il < SYN_LEADING_DENSE) {
            l->ffn_gate = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_FF_DENSE, 0);
            l->ffn_up = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_FF_DENSE, 0);
            l->ffn_down = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_FF_DENSE, SYN_EMBD, 0);
        } else {
            l->ffn_gate_inp = add_tensor(syn, &at, DS4_TENSOR_F32, 2, SYN_EMBD, SYN_EXPERT, 0);
            l->ffn_exp_probs_b = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_EXPERT, 0, 0);
            l->ffn_gate_exps = add_tensor(syn, &at, gate_type, 3, SYN_EMBD, SYN_FF_EXP, SYN_EXPERT);
            l->ffn_up_exps = add_tensor(syn, &at, gate_type, 3, SYN_EMBD, SYN_FF_EXP, SYN_EXPERT);
            l->ffn_down_exps = add_tensor(syn, &at, down_type, 3, SYN_FF_EXP, SYN_EMBD, SYN_EXPERT);
            l->ffn_gate_shexp = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_FF_EXP, 0);
            l->ffn_up_shexp = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_FF_EXP, 0);
            l->ffn_down_shexp = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_FF_EXP, SYN_EMBD, 0);
        }
    }
    syn->weights.output_norm = add_tensor(syn, &at, DS4_TENSOR_F32, 1, SYN_EMBD, 0, 0);
    syn->weights.output = add_tensor(syn, &at, DS4_TENSOR_Q8_0, 2, SYN_EMBD, SYN_VOCAB, 0);

    CHECK(posix_memalign((void **)&syn->map, 16384, (size_t)at) == 0);
    memset(syn->map, 0, (size_t)at);
    syn->size = at;

    fill_tensor_quant(syn->map, syn->weights.token_embd);
    for (uint32_t il = 0; il < SYN_LAYERS; il++) {
        const ds4_layer_weights *l = &syn->weights.layer[il];
        fill_tensor_f32_or_bf16(syn->map, l->hc_attn_fn, 0.0f, 0.04f);
        fill_tensor_f32_or_bf16(syn->map, l->hc_attn_scale, 0.1f, 0.02f);
        fill_tensor_f32_or_bf16(syn->map, l->hc_attn_base, 0.25f, 0.05f);
        fill_tensor_f32_or_bf16(syn->map, l->hc_ffn_fn, 0.0f, 0.04f);
        fill_tensor_f32_or_bf16(syn->map, l->hc_ffn_scale, 0.1f, 0.02f);
        fill_tensor_f32_or_bf16(syn->map, l->hc_ffn_base, 0.25f, 0.05f);
        fill_tensor_f32_or_bf16(syn->map, l->attn_norm, 1.0f, 0.1f);
        fill_tensor_quant(syn->map, l->kda_q);
        fill_tensor_quant(syn->map, l->kda_k);
        fill_tensor_quant(syn->map, l->kda_v);
        fill_tensor_f32_or_bf16(syn->map, l->kda_q_conv, 0.0f, 0.2f);
        fill_tensor_f32_or_bf16(syn->map, l->kda_k_conv, 0.0f, 0.2f);
        fill_tensor_f32_or_bf16(syn->map, l->kda_v_conv, 0.0f, 0.2f);
        fill_tensor_quant(syn->map, l->kda_f_a);
        fill_tensor_quant(syn->map, l->kda_f_b);
        fill_tensor_f32_or_bf16(syn->map, l->kda_dt_bias, 0.0f, 0.2f);
        fill_tensor_f32_or_bf16(syn->map, l->kda_a_log, -0.5f, 0.2f);
        fill_tensor_quant(syn->map, l->kda_beta);
        fill_tensor_quant(syn->map, l->kda_g_a);
        fill_tensor_quant(syn->map, l->kda_g_b);
        fill_tensor_f32_or_bf16(syn->map, l->kda_o_norm, 1.0f, 0.1f);
        fill_tensor_quant(syn->map, l->kda_output);
        fill_tensor_f32_or_bf16(syn->map, l->ffn_norm, 1.0f, 0.1f);
        if (il < SYN_LEADING_DENSE) {
            fill_tensor_quant(syn->map, l->ffn_gate);
            fill_tensor_quant(syn->map, l->ffn_up);
            fill_tensor_quant(syn->map, l->ffn_down);
        } else {
            fill_tensor_f32_or_bf16(syn->map, l->ffn_gate_inp, 0.0f, 0.15f);
            fill_tensor_f32_or_bf16(syn->map, l->ffn_exp_probs_b, 0.0f, 0.05f);
            fill_tensor_quant(syn->map, l->ffn_gate_exps);
            fill_tensor_quant(syn->map, l->ffn_up_exps);
            fill_tensor_quant(syn->map, l->ffn_down_exps);
            fill_tensor_quant(syn->map, l->ffn_gate_shexp);
            fill_tensor_quant(syn->map, l->ffn_up_shexp);
            fill_tensor_quant(syn->map, l->ffn_down_shexp);
        }
    }
    fill_tensor_f32_or_bf16(syn->map, syn->weights.output_norm, 1.0f, 0.1f);
    fill_tensor_quant(syn->map, syn->weights.output);

    char tmpl[] = "tests/.glm53_stream_pipeline_XXXXXX";
    syn->fd = mkstemp(tmpl);
    CHECK(syn->fd >= 0);
    CHECK(unlink(tmpl) == 0);
    for (uint64_t done = 0; done < syn->size;) {
        const ssize_t wr = pwrite(syn->fd, syn->map + done, (size_t)(syn->size - done), (off_t)done);
        CHECK(wr > 0);
        done += (uint64_t)wr;
    }

    syn->model.fd = syn->fd;
    syn->model.ngram_fd = -1;
    syn->model.map = syn->map;
    syn->model.size = syn->size;
    syn->model.file_size = syn->size;
    syn->model.tensors = syn->tensors;
    syn->model.n_tensors = syn->n_tensors;
}

static void free_syn_glm53(syn_glm53 *syn) {
    g_glm_streaming_runtime_static_map_enabled = false;
    ds4_gpu_cleanup();
    if (syn->fd >= 0) {
        (void)ds4_gpu_set_model_fd(-1);
        close(syn->fd);
    }
    free(syn->map);
    memset(syn, 0, sizeof(*syn));
    syn->fd = -1;
}

static bool compare_f32(const char *label, const float *got, const float *want,
                        size_t n, float tol, float *max_err_out) {
    float max_err = 0.0f;
    size_t bad_idx = 0;
    bool ok = true;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(want[i])) {
            if (ok) {
                bad_idx = i;
                ok = false;
            }
            continue;
        }
        const float err = fabsf(got[i] - want[i]);
        if (err > max_err) max_err = err;
        if (err > tol && ok) {
            bad_idx = i;
            ok = false;
        }
    }
    if (max_err_out) *max_err_out = max_err;
    if (!ok) {
        fprintf(stderr, "FAIL %s: idx=%zu got=%g want=%g max_err=%g (tol=%g)\n",
                label, bad_idx, got[bad_idx], want[bad_idx], max_err, tol);
    }
    return ok;
}

static int syn_argmax_f32(const float *v, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return (int)best;
}

typedef struct {
    float prefill_hc[SYN_PROMPT * SYN_HC * SYN_EMBD];
    float prefill_logits[SYN_VOCAB];
    float decode_hc[SYN_DECODE][SYN_HC * SYN_EMBD];
    float decode_logits[SYN_DECODE][SYN_VOCAB];
} pipeline_capture;

static bool run_pipeline_pass(syn_glm53 *syn, bool streaming, bool indexed_prefill,
                              bool unsynced_prefill, pipeline_capture *cap,
                              const char *tag) {
    const int prompt[SYN_PROMPT] = { 3, 17, 42, 109 };
    const int decode_toks[SYN_DECODE] = { 7, 55, 128, 211 };
    const size_t hc_elems = (size_t)SYN_HC * SYN_EMBD;

    if (unsynced_prefill) {
        CHECK(setenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER", "0", 1) == 0);
    } else {
        CHECK(unsetenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER") == 0);
    }

    g_glm_streaming_runtime_static_map_enabled = streaming;
    ds4_gpu_set_ssd_streaming(streaming);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(0);
    ds4_gpu_set_streaming_expert_cache_budget(streaming ? (uint32_t)SYN_EXPERT : 0u);
    CHECK(ds4_gpu_set_model_fd(syn->fd) != 0);
    CHECK(ds4_gpu_set_model_map(syn->map, syn->size) != 0);

    ds4_glm_gpu_graph g0;
    ds4_glm_gpu_graph g1;
    memset(&g0, 0, sizeof(g0));
    memset(&g1, 0, sizeof(g1));
    CHECK(glm_graph_alloc_slice(&g0, &syn->model, &syn->weights, SYN_CTX,
                                streaming, false, 0, 0u, 1u, true, false,
                                NULL, false));
    CHECK(glm_graph_alloc_slice(&g1, &syn->model, &syn->weights, SYN_CTX,
                                streaming, false, 0, 2u, 2u, false, true,
                                NULL, false));
    g0.full_kv_cache = !indexed_prefill;
    g1.full_kv_cache = !indexed_prefill;
    CHECK(glm_graph_reset_kda_state(&g0));
    CHECK(glm_graph_reset_kda_state(&g1));

    for (size_t i = 0; i < SYN_PROMPT * hc_elems; i++) cap->prefill_hc[i] = NAN;
    for (size_t i = 0; i < SYN_VOCAB; i++) cap->prefill_logits[i] = NAN;
    CHECK(ds4_gpu_tensor_fill_f32(g0.batch_hc_cur, NAN, (uint64_t)SYN_PROMPT * hc_elems) != 0);
    CHECK(ds4_gpu_tensor_fill_f32(g0.batch_hc_next, NAN, (uint64_t)SYN_PROMPT * hc_elems) != 0);
    CHECK(ds4_gpu_synchronize() != 0);

    bool ok = true;
    const bool p0 = indexed_prefill
        ? glm_graph_forward_indexed_tokens(&g0, &syn->model, &syn->weights,
                                           prompt, NULL, NULL, 0, 0u, SYN_PROMPT,
                                           cap->prefill_hc, NULL, NULL, NULL, 0u, 0u, SYN_PROMPT)
        : glm_graph_forward_tokens(&g0, &syn->model, &syn->weights,
                                   prompt, NULL, NULL, 0, 0u, SYN_PROMPT,
                                   cap->prefill_hc, NULL, NULL, NULL, 0u, 0u, SYN_PROMPT);
    if (!p0) {
        fprintf(stderr, "FAIL %s: stage 0 prefill returned false\n", tag);
        ok = false;
    }
    if (ds4_gpu_commands_active()) {
        fprintf(stderr, "FAIL %s: stage 0 prefill left Metal command buffer active after output_hc readback\n",
                tag);
        (void)ds4_gpu_end_commands();
        ok = false;
    }

    if (ok) {
        const bool p1 = indexed_prefill
            ? glm_graph_forward_indexed_tokens(&g1, &syn->model, &syn->weights,
                                               prompt, cap->prefill_hc, NULL, 0, 0u, SYN_PROMPT,
                                               NULL, cap->prefill_logits, NULL, NULL, 0u, 0u, SYN_PROMPT)
            : glm_graph_forward_tokens(&g1, &syn->model, &syn->weights,
                                       prompt, cap->prefill_hc, NULL, 0, 0u, SYN_PROMPT,
                                       NULL, cap->prefill_logits, NULL, NULL, 0u, 0u, SYN_PROMPT);
        if (!p1) {
            fprintf(stderr, "FAIL %s: stage 1 prefill returned false\n", tag);
            ok = false;
        }
        if (ds4_gpu_commands_active()) {
            fprintf(stderr, "FAIL %s: stage 1 prefill left Metal command buffer active\n", tag);
            (void)ds4_gpu_end_commands();
            ok = false;
        }
    }

    for (uint32_t step = 0; ok && step < SYN_DECODE; step++) {
        const uint32_t pos = SYN_PROMPT + step;
        for (size_t i = 0; i < hc_elems; i++) cap->decode_hc[step][i] = NAN;
        for (size_t i = 0; i < SYN_VOCAB; i++) cap->decode_logits[step][i] = NAN;
        if (step == 0u) {
            CHECK(ds4_gpu_tensor_fill_f32(g0.hc_cur, NAN, hc_elems) != 0);
            CHECK(ds4_gpu_tensor_fill_f32(g0.hc_next, NAN, hc_elems) != 0);
            CHECK(ds4_gpu_synchronize() != 0);
        }
        const bool d0 = glm_graph_forward_token(&g0, &syn->model, &syn->weights,
                                                decode_toks[step], NULL, pos,
                                                cap->decode_hc[step], NULL, false);
        if (!d0) {
            fprintf(stderr, "FAIL %s: stage 0 decode pos=%u returned false\n", tag, pos);
            ok = false;
            break;
        }
        if (ds4_gpu_commands_active()) {
            fprintf(stderr, "FAIL %s: stage 0 decode pos=%u left Metal command buffer active\n",
                    tag, pos);
            (void)ds4_gpu_end_commands();
            ok = false;
            break;
        }
        const bool d1 = glm_graph_forward_token(&g1, &syn->model, &syn->weights,
                                                decode_toks[step], cap->decode_hc[step], pos,
                                                NULL, cap->decode_logits[step], false);
        if (!d1) {
            fprintf(stderr, "FAIL %s: stage 1 decode pos=%u returned false\n", tag, pos);
            ok = false;
            break;
        }
        if (ds4_gpu_commands_active()) {
            fprintf(stderr, "FAIL %s: stage 1 decode pos=%u left Metal command buffer active\n",
                    tag, pos);
            (void)ds4_gpu_end_commands();
            ok = false;
            break;
        }
    }

    glm_graph_free(&g1);
    glm_graph_free(&g0);
    CHECK(unsetenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER") == 0);
    return ok;
}

static bool run_three_stage_pass(syn_glm53 *syn, bool streaming, bool indexed_prefill,
                                 bool unsynced_prefill, pipeline_capture *cap,
                                 const char *tag) {
    const int prompt[SYN_PROMPT] = { 3, 17, 42, 109 };
    const int decode_toks[SYN_DECODE] = { 7, 55, 128, 211 };
    const size_t hc_elems = (size_t)SYN_HC * SYN_EMBD;
    float mid_prefill_hc[SYN_PROMPT * SYN_HC * SYN_EMBD];
    float mid_decode_hc[SYN_HC * SYN_EMBD];

    if (unsynced_prefill) {
        CHECK(setenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER", "0", 1) == 0);
    } else {
        CHECK(unsetenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER") == 0);
    }

    g_glm_streaming_runtime_static_map_enabled = streaming;
    ds4_gpu_set_ssd_streaming(streaming);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(0);
    ds4_gpu_set_streaming_expert_cache_budget(streaming ? (uint32_t)SYN_EXPERT : 0u);
    CHECK(ds4_gpu_set_model_fd(syn->fd) != 0);
    CHECK(ds4_gpu_set_model_map(syn->map, syn->size) != 0);

    ds4_glm_gpu_graph g[3];
    const uint32_t ls[3] = { 0u, 1u, 2u };
    const uint32_t le[3] = { 0u, 1u, 2u };
    for (int s = 0; s < 3; s++) {
        memset(&g[s], 0, sizeof(g[s]));
        CHECK(glm_graph_alloc_slice(&g[s], &syn->model, &syn->weights, SYN_CTX,
                                    streaming, false, 0, ls[s], le[s], s == 0, s == 2,
                                    NULL, false));
        g[s].full_kv_cache = !indexed_prefill;
        CHECK(glm_graph_reset_kda_state(&g[s]));
    }

    for (size_t i = 0; i < SYN_PROMPT * hc_elems; i++) {
        mid_prefill_hc[i] = NAN;
        cap->prefill_hc[i] = NAN;
    }
    for (size_t i = 0; i < SYN_VOCAB; i++) cap->prefill_logits[i] = NAN;
    for (int s = 0; s < 2; s++) {
        CHECK(ds4_gpu_tensor_fill_f32(g[s].batch_hc_cur, NAN, (uint64_t)SYN_PROMPT * hc_elems) != 0);
        CHECK(ds4_gpu_tensor_fill_f32(g[s].batch_hc_next, NAN, (uint64_t)SYN_PROMPT * hc_elems) != 0);
    }
    CHECK(ds4_gpu_synchronize() != 0);

    bool ok = true;
    const float *in_p[3] = { NULL, mid_prefill_hc, cap->prefill_hc };
    float *out_p[3] = { mid_prefill_hc, cap->prefill_hc, NULL };
    float *log_p[3] = { NULL, NULL, cap->prefill_logits };
    for (int s = 0; ok && s < 3; s++) {
        const bool p = indexed_prefill
            ? glm_graph_forward_indexed_tokens(&g[s], &syn->model, &syn->weights,
                                               prompt, in_p[s], NULL, 0, 0u, SYN_PROMPT,
                                               out_p[s], log_p[s], NULL, NULL, 0u, 0u, SYN_PROMPT)
            : glm_graph_forward_tokens(&g[s], &syn->model, &syn->weights,
                                       prompt, in_p[s], NULL, 0, 0u, SYN_PROMPT,
                                       out_p[s], log_p[s], NULL, NULL, 0u, 0u, SYN_PROMPT);
        if (!p) {
            fprintf(stderr, "FAIL %s: stage %d prefill returned false\n", tag, s);
            ok = false;
        }
        if (ds4_gpu_commands_active()) {
            fprintf(stderr, "FAIL %s: stage %d prefill left Metal command buffer active\n", tag, s);
            (void)ds4_gpu_end_commands();
            ok = false;
        }
    }

    for (uint32_t step = 0; ok && step < SYN_DECODE; step++) {
        const uint32_t pos = SYN_PROMPT + step;
        for (size_t i = 0; i < hc_elems; i++) {
            mid_decode_hc[i] = NAN;
            cap->decode_hc[step][i] = NAN;
        }
        for (size_t i = 0; i < SYN_VOCAB; i++) cap->decode_logits[step][i] = NAN;
        if (step == 0u) {
            for (int s = 0; s < 2; s++) {
                CHECK(ds4_gpu_tensor_fill_f32(g[s].hc_cur, NAN, hc_elems) != 0);
                CHECK(ds4_gpu_tensor_fill_f32(g[s].hc_next, NAN, hc_elems) != 0);
            }
            CHECK(ds4_gpu_synchronize() != 0);
        }
        const float *in_d[3] = { NULL, mid_decode_hc, cap->decode_hc[step] };
        float *out_d[3] = { mid_decode_hc, cap->decode_hc[step], NULL };
        float *log_d[3] = { NULL, NULL, cap->decode_logits[step] };
        for (int s = 0; ok && s < 3; s++) {
            const bool d = glm_graph_forward_token(&g[s], &syn->model, &syn->weights,
                                                   decode_toks[step], in_d[s], pos,
                                                   out_d[s], log_d[s], false);
            if (!d) {
                fprintf(stderr, "FAIL %s: stage %d decode pos=%u returned false\n", tag, s, pos);
                ok = false;
                break;
            }
            if (ds4_gpu_commands_active()) {
                fprintf(stderr, "FAIL %s: stage %d decode pos=%u left Metal command buffer active\n",
                        tag, s, pos);
                (void)ds4_gpu_end_commands();
                ok = false;
                break;
            }
        }
    }

    for (int s = 2; s >= 0; s--) glm_graph_free(&g[s]);
    CHECK(unsetenv("DS4_METAL_GLM_STREAMING_PREFILL_SYNC_EACH_LAYER") == 0);
    return ok;
}

static int verify_capture(const char *tag, bool streamed,
                          const pipeline_capture *got, const pipeline_capture *ref,
                          bool run_ok) {
    bool ok = run_ok;
    float prefill_hc_err = 0.0f;
    float prefill_logits_err = 0.0f;
    float decode_hc_err = 0.0f;
    float decode_logits_err = 0.0f;

    if (ok) {
        char label[160];
        snprintf(label, sizeof(label), "%s prefill output_hc", tag);
        if (!compare_f32(label, got->prefill_hc, ref->prefill_hc,
                         (size_t)SYN_PROMPT * SYN_HC * SYN_EMBD, 1e-3f, &prefill_hc_err)) {
            ok = false;
        }
        snprintf(label, sizeof(label), "%s prefill logits", tag);
        if (!compare_f32(label, got->prefill_logits, ref->prefill_logits,
                         SYN_VOCAB, 2e-3f, &prefill_logits_err)) {
            ok = false;
        }
        if (ok && syn_argmax_f32(got->prefill_logits, SYN_VOCAB) !=
                  syn_argmax_f32(ref->prefill_logits, SYN_VOCAB)) {
            fprintf(stderr, "FAIL %s: prefill argmax got=%d want=%d\n",
                    tag,
                    syn_argmax_f32(got->prefill_logits, SYN_VOCAB),
                    syn_argmax_f32(ref->prefill_logits, SYN_VOCAB));
            ok = false;
        }
        for (uint32_t step = 0; step < SYN_DECODE; step++) {
            float step_hc_err = 0.0f;
            float step_lg_err = 0.0f;
            snprintf(label, sizeof(label), "%s decode step %u output_hc", tag, step);
            if (!compare_f32(label, got->decode_hc[step], ref->decode_hc[step],
                             (size_t)SYN_HC * SYN_EMBD, 1e-3f, &step_hc_err)) {
                ok = false;
            }
            if (step_hc_err > decode_hc_err) decode_hc_err = step_hc_err;
            snprintf(label, sizeof(label), "%s decode step %u logits", tag, step);
            if (!compare_f32(label, got->decode_logits[step], ref->decode_logits[step],
                             SYN_VOCAB, 2e-3f, &step_lg_err)) {
                ok = false;
            }
            if (step_lg_err > decode_logits_err) decode_logits_err = step_lg_err;
            if (ok && syn_argmax_f32(got->decode_logits[step], SYN_VOCAB) !=
                      syn_argmax_f32(ref->decode_logits[step], SYN_VOCAB)) {
                fprintf(stderr, "FAIL %s: decode step %u argmax got=%d want=%d\n",
                        tag, step,
                        syn_argmax_f32(got->decode_logits[step], SYN_VOCAB),
                        syn_argmax_f32(ref->decode_logits[step], SYN_VOCAB));
                ok = false;
            }
        }
    }
    printf("%s %s: decode_experts_streamed=%d prefill_hc_err=%.3e prefill_logits_err=%.3e "
           "decode_hc_err=%.3e decode_logits_err=%.3e\n",
           ok ? "PASS" : "FAIL", tag, streamed ? 1 : 0,
           prefill_hc_err, prefill_logits_err, decode_hc_err, decode_logits_err);
    return ok ? 0 : 1;
}

static int run_quant_suite(const char *name, uint32_t gate_type, uint32_t down_type,
                           bool expect_decode_streamed, uint32_t seed) {
    CHECK(ds4_gpu_init() != 0);
    syn_glm53 syn;
    build_syn_glm53(&syn, gate_type, down_type, seed);
    const bool streamed = glm_stream_decode_experts_are_streamed(
            &syn.weights, &syn.weights.layer[1], 1u);
    CHECK(streamed == expect_decode_streamed);

    int failures = 0;
    for (int mode = 0; mode < 2; mode++) {
        const bool indexed = mode == 1;
        const char *mname = indexed ? "indexed" : "dense";
        pipeline_capture ref;
        pipeline_capture got;
        char tag[128];

        snprintf(tag, sizeof(tag), "%s/%s/ref", name, mname);
        CHECK(run_pipeline_pass(&syn, false, indexed, false, &ref, tag));

        for (int unsync = 0; unsync < 2; unsync++) {
            const char *uname = unsync ? "prefill_unsynced" : "prefill_synced";
            snprintf(tag, sizeof(tag), "%s/%s/2stage/%s", name, mname, uname);
            const bool ok2 = run_pipeline_pass(&syn, true, indexed, unsync != 0, &got, tag);
            failures += verify_capture(tag, streamed, &got, &ref, ok2);

            snprintf(tag, sizeof(tag), "%s/%s/3stage/%s", name, mname, uname);
            const bool ok3 = run_three_stage_pass(&syn, true, indexed, unsync != 0, &got, tag);
            failures += verify_capture(tag, streamed, &got, &ref, ok3);
        }
    }

    free_syn_glm53(&syn);
    return failures;
}

int main(void) {
    init_syn_shape();

    int failures = 0;
    failures += run_quant_suite("glm53-q2-iq2xxs-q2k", DS4_TENSOR_IQ2_XXS, DS4_TENSOR_Q2_K,
                                false, 0x53020001u);
    failures += run_quant_suite("glm53-q4-q4k", DS4_TENSOR_Q4_K, DS4_TENSOR_Q4_K,
                                true, 0x53040001u);

    if (failures != 0) {
        fprintf(stderr, "FAIL test_glm53_stream_pipeline: %d case(s) failed\n", failures);
        return 1;
    }
    printf("PASS test_glm53_stream_pipeline: all 16 GLM-5.3 Pipeline + SSD streaming cases passed\n");
    return 0;
}
