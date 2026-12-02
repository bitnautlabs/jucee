#include "ds4_qwen_runtime.h"

#include "ds4_gpu.h"
#include "ds4_model_access.h"
#include "ds4_qwen_config.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    QW_T_F32 = 0,
    QW_T_BF16 = 30,
    QW_T_Q4_K = 12,
};

typedef struct {
    ds4_aux_tensor_info attn_norm;
    ds4_aux_tensor_info ffn_norm;
    ds4_aux_tensor_info ffn_gate;
    ds4_aux_tensor_info ffn_up;
    ds4_aux_tensor_info ffn_down;
    int full_attention;
    ds4_aux_tensor_info q;
    ds4_aux_tensor_info k;
    ds4_aux_tensor_info v;
    ds4_aux_tensor_info output;
    ds4_aux_tensor_info q_norm;
    ds4_aux_tensor_info k_norm;
    ds4_aux_tensor_info z;
    ds4_aux_tensor_info a;
    ds4_aux_tensor_info b;
    ds4_aux_tensor_info conv;
    ds4_aux_tensor_info a_log;
    ds4_aux_tensor_info dt_bias;
    ds4_aux_tensor_info gdn_norm;
} qwen_layer;

struct ds4_qwen_runtime {
    ds4_aux_model *model;
    const void *map;
    uint64_t model_size;
    ds4_aux_tensor_info embedding;
    ds4_aux_tensor_info output_norm;
    ds4_qwen_config cfg;
    qwen_layer *layer;
    uint32_t *layer_type;
    uint32_t chunk;
    uint32_t capacity;
    float norm_eps;
    float rope_theta;
    ds4_qwen_cancel_fn cancelled;
    void *cancel_opaque;

    ds4_gpu_tensor *token_ids;
    ds4_gpu_tensor *hidden;
    ds4_gpu_tensor *post_attention;
    ds4_gpu_tensor *norm;
    ds4_gpu_tensor *gdn_qkv;
    ds4_gpu_tensor *gdn_prepared_qkv;
    ds4_gpu_tensor *gdn_z;
    ds4_gpu_tensor *gdn_a;
    ds4_gpu_tensor *gdn_b;
    ds4_gpu_tensor *attention_qg;
    ds4_gpu_tensor *attention_q;
    ds4_gpu_tensor *attention_gate;
    ds4_gpu_tensor *attention_k;
    ds4_gpu_tensor *attention_v;
    ds4_gpu_tensor *attention_out;
    ds4_gpu_tensor *ffn_gate;
    ds4_gpu_tensor *ffn_up;
    ds4_gpu_tensor *ffn_mid;
    ds4_gpu_tensor *last_hidden;
    ds4_gpu_tensor *logits;
    ds4_gpu_tensor *argmax;
    ds4_gpu_tensor *conv_state[QW_CFG_MAX_LAYERS];
    ds4_gpu_tensor *recurrent_state[QW_CFG_MAX_LAYERS];
    ds4_gpu_tensor *key_cache[QW_CFG_MAX_LAYERS];
    ds4_gpu_tensor *value_cache[QW_CFG_MAX_LAYERS];
    ds4_gpu_tensor *head_scores;
    ds4_gpu_tensor *layer_scores;
    ds4_gpu_tensor *step_scores;
    ds4_gpu_tensor *score_sum;
    uint64_t kv_bytes;
    uint64_t recurrent_bytes;
    uint64_t workspace_bytes;

    ds4_gpu_tensor *conv_snapshot[QW_CFG_MAX_LAYERS];
    ds4_gpu_tensor *recurrent_snapshot[QW_CFG_MAX_LAYERS];
    int *cached_ids;
    uint32_t cached_tokens;
    uint32_t stable_tokens;
    int reuse_enabled;
    int snapshot_valid;
    uint64_t cache_bytes;
    int prof;
    double prof_acc[24];
    uint32_t prof_marks[24];
    double prof_t;
};

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static int cancelled(const ds4_qwen_runtime *r) {
    return r->cancelled && r->cancelled(r->cancel_opaque);
}

enum {
    PROF_EMBED = 0,
    PROF_IN_NORM,
    PROF_GDN_MM,
    PROF_GDN_CORE,
    PROF_GDN_OUT,
    PROF_ATTN_MM,
    PROF_ATTN_PREP,
    PROF_ATTN_FLASH,
    PROF_ATTN_SCORES,
    PROF_ATTN_OUT,
    PROF_FFN_EL1,
    PROF_FFN_MM,
    PROF_FFN_SG,
    PROF_FFN_DN,
    PROF_LOGITS,
    PROF_N
};
static const char *const prof_names[PROF_N] = {
    "embed/score", "in_norm", "gdn_mm", "gdn_core", "gdn_out",
    "attn_mm", "attn_prep", "attn_flash", "attn_score",
    "attn_out", "ffn_el1", "ffn_mm", "ffn_sg", "ffn_dn", "logits"
};
typedef char ds4_prof_capacity_check[(int)PROF_N <= 24 ? 1 : -1];

static void prof_mark(ds4_qwen_runtime *r, int slot) {
    double t0 = now_seconds();
    if (!ds4_gpu_end_commands()) return;
    double t1 = now_seconds();
    r->prof_acc[slot] += t1 - t0;
    r->prof_marks[slot]++;
    r->prof_t = t1;
    if (!ds4_gpu_begin_commands()) return;
}

static int tensor_named(ds4_qwen_runtime *r, ds4_aux_tensor_info *out,
                        const char *format, uint32_t layer) {
    char name[96];
    snprintf(name, sizeof(name), format, layer);
    if (!ds4_aux_model_tensor(r->model, name, out)) {
        fprintf(stderr, "[sp-native] missing Qwen tensor %s\n", name);
        return 0;
    }
    return 1;
}

static int matrix_ok(const ds4_aux_tensor_info *t,
                     uint32_t in_dim, uint32_t out_dim) {
    return t->ndim == 2 && t->dim[0] == in_dim && t->dim[1] == out_dim &&
           (t->type == QW_T_Q4_K || t->type == QW_T_BF16);
}

static int vector_ok(const ds4_aux_tensor_info *t, uint32_t width) {
    return t->ndim == 1 && t->dim[0] == width && t->type == QW_T_F32;
}

static int bind_layer(ds4_qwen_runtime *r, uint32_t i) {
    qwen_layer *w = &r->layer[i];
    const ds4_qwen_config *c = &r->cfg;
    if (!tensor_named(r, &w->attn_norm, "blk.%u.attn_norm.weight", i) ||
        !tensor_named(r, &w->ffn_norm, "blk.%u.ffn_norm.weight", i) ||
        !tensor_named(r, &w->ffn_gate, "blk.%u.ffn_gate.weight", i) ||
        !tensor_named(r, &w->ffn_up, "blk.%u.ffn_up.weight", i) ||
        !tensor_named(r, &w->ffn_down, "blk.%u.ffn_down.weight", i))
        return 0;
    if (!vector_ok(&w->attn_norm, c->hidden) ||
        !vector_ok(&w->ffn_norm, c->hidden) ||
        !matrix_ok(&w->ffn_gate, c->hidden, c->ffn) ||
        !matrix_ok(&w->ffn_up, c->hidden, c->ffn) ||
        !matrix_ok(&w->ffn_down, c->ffn, c->hidden)) return 0;

    w->full_attention = r->layer_type[i] == 1u;
    if (w->full_attention) {
        if (!tensor_named(r, &w->q, "blk.%u.attn_q.weight", i) ||
            !tensor_named(r, &w->k, "blk.%u.attn_k.weight", i) ||
            !tensor_named(r, &w->v, "blk.%u.attn_v.weight", i) ||
            !tensor_named(r, &w->output, "blk.%u.attn_output.weight", i) ||
            !tensor_named(r, &w->q_norm, "blk.%u.attn_q_norm.weight", i) ||
            !tensor_named(r, &w->k_norm, "blk.%u.attn_k_norm.weight", i))
            return 0;
        return matrix_ok(&w->q, c->hidden, c->attn_qg) &&
               matrix_ok(&w->k, c->hidden, c->attn_kv) &&
               matrix_ok(&w->v, c->hidden, c->attn_kv) &&
               matrix_ok(&w->output, c->attn_proj, c->hidden) &&
               vector_ok(&w->q_norm, c->attn_head_dim) &&
               vector_ok(&w->k_norm, c->attn_head_dim);
    }

    if (!tensor_named(r, &w->q, "blk.%u.gdn_in_proj_qkv.weight", i) ||
        !tensor_named(r, &w->z, "blk.%u.gdn_in_proj_z.weight", i) ||
        !tensor_named(r, &w->a, "blk.%u.gdn_in_proj_a.weight", i) ||
        !tensor_named(r, &w->b, "blk.%u.gdn_in_proj_b.weight", i) ||
        !tensor_named(r, &w->conv, "blk.%u.gdn_conv1d.weight", i) ||
        !tensor_named(r, &w->a_log, "blk.%u.gdn_a_log.weight", i) ||
        !tensor_named(r, &w->dt_bias, "blk.%u.gdn_dt_bias.weight", i) ||
        !tensor_named(r, &w->gdn_norm, "blk.%u.gdn_norm.weight", i) ||
        !tensor_named(r, &w->output, "blk.%u.gdn_output.weight", i))
        return 0;
    return matrix_ok(&w->q, c->hidden, c->gdn_qkv) &&
           matrix_ok(&w->z, c->hidden, c->gdn_proj) &&
           matrix_ok(&w->a, c->hidden, c->gdn_heads) &&
           matrix_ok(&w->b, c->hidden, c->gdn_heads) &&
           w->conv.ndim == 2 && w->conv.dim[0] == c->conv_width &&
           w->conv.dim[1] == c->gdn_qkv && w->conv.type == QW_T_F32 &&
           vector_ok(&w->a_log, c->gdn_heads) &&
           vector_ok(&w->dt_bias, c->gdn_heads) &&
           vector_ok(&w->gdn_norm, c->gdn_head_dim) &&
           matrix_ok(&w->output, c->gdn_proj, c->hidden);
}

static ds4_gpu_tensor *alloc_f32(uint64_t elements, uint64_t *account) {
    if (elements > UINT64_MAX / sizeof(float)) return NULL;
    uint64_t bytes = elements * sizeof(float);
    ds4_gpu_tensor *tensor = ds4_gpu_tensor_alloc(bytes);
    if (tensor && account) *account += bytes;
    return tensor;
}

static int allocate_runtime(ds4_qwen_runtime *r) {
    const uint64_t rows = r->chunk;
    const ds4_qwen_config *c = &r->cfg;
#define WALLOC(field, elements) \
    do { r->field = alloc_f32((elements), &r->workspace_bytes); \
         if (!r->field) return 0; } while (0)
    r->token_ids = ds4_gpu_tensor_alloc(rows * sizeof(int32_t));
    if (!r->token_ids) return 0;
    r->workspace_bytes += rows * sizeof(int32_t);
    WALLOC(hidden, rows * c->hidden);
    WALLOC(post_attention, rows * c->hidden);
    WALLOC(norm, rows * c->hidden);
    WALLOC(gdn_qkv, rows * c->gdn_qkv);
    WALLOC(gdn_prepared_qkv, rows * c->gdn_qkv);
    WALLOC(gdn_z, rows * c->gdn_proj);
    WALLOC(gdn_a, rows * c->gdn_heads);
    WALLOC(gdn_b, rows * c->gdn_heads);
    WALLOC(attention_qg, rows * c->attn_qg);
    WALLOC(attention_q, rows * c->attn_proj);
    WALLOC(attention_gate, rows * c->attn_proj);
    WALLOC(attention_k, rows * c->attn_kv);
    WALLOC(attention_v, rows * c->attn_kv);
    WALLOC(attention_out, rows * c->attn_proj);
    WALLOC(ffn_gate, rows * c->ffn);
    WALLOC(ffn_up, rows * c->ffn);
    WALLOC(ffn_mid, rows * c->ffn);
    WALLOC(last_hidden, c->hidden);
    WALLOC(logits, c->vocab);
    r->argmax = ds4_gpu_tensor_alloc(sizeof(int32_t));
    if (!r->argmax) return 0;
    r->workspace_bytes += sizeof(int32_t);
    WALLOC(head_scores, (uint64_t)c->attn_heads * r->capacity);
    WALLOC(layer_scores, r->capacity);
    WALLOC(step_scores, r->capacity);
    WALLOC(score_sum, r->capacity);
#undef WALLOC

    for (uint32_t i = 0; i < r->cfg.layers; i++) {
        if (r->layer[i].full_attention) {
            const uint64_t one_cache =
                (uint64_t)r->capacity * c->attn_kv_heads *
                c->attn_head_dim * sizeof(uint16_t);
            r->key_cache[i] = ds4_gpu_tensor_alloc(one_cache);
            r->value_cache[i] = ds4_gpu_tensor_alloc(one_cache);
            if (!r->key_cache[i] || !r->value_cache[i]) return 0;
            r->kv_bytes += 2u * one_cache;
        } else {
            const uint64_t conv_elems =
                (c->conv_width - 1u) * c->gdn_qkv;
            const uint64_t state_elems =
                c->gdn_heads * c->gdn_head_dim * c->gdn_head_dim;
            r->conv_state[i] = alloc_f32(conv_elems, &r->recurrent_bytes);
            r->recurrent_state[i] =
                alloc_f32(state_elems, &r->recurrent_bytes);
            if (!r->conv_state[i] || !r->recurrent_state[i]) return 0;
        }
    }
    return 1;
}

static void free_tensor(ds4_gpu_tensor **tensor) {
    if (*tensor) ds4_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static int matmul(ds4_qwen_runtime *r, ds4_gpu_tensor *out,
                  const ds4_aux_tensor_info *weight,
                  uint32_t in_dim, uint32_t out_dim,
                  const ds4_gpu_tensor *x, uint32_t rows) {
    if (!matrix_ok(weight, in_dim, out_dim)) return 0;
    if (weight->type == QW_T_Q4_K)
        return ds4_gpu_matmul_quant_tensor(
            out, r->map, r->model_size, weight->offset, weight->type,
            in_dim, out_dim, x, rows);
    return ds4_gpu_core_matmul_bf16(
        out, r->map, r->model_size, weight->offset,
        in_dim, out_dim, x, rows);
}

static int qw_reuse_enabled(uint32_t stable_tokens) {
    const char *on = getenv("DS4_QWEN35_KV_REUSE");
    if (!on || strcmp(on, "0") == 0) return 0;
    return stable_tokens > 0;
}

static int reset_state(ds4_qwen_runtime *r) {
    for (uint32_t i = 0; i < r->cfg.layers; i++) {
        if (r->layer[i].full_attention) continue;
        if (!ds4_gpu_tensor_fill_f32(
                r->conv_state[i], 0.0f,
                (r->cfg.conv_width - 1u) * r->cfg.gdn_qkv) ||
            !ds4_gpu_tensor_fill_f32(
                r->recurrent_state[i], 0.0f,
                r->cfg.gdn_heads * r->cfg.gdn_head_dim *
                r->cfg.gdn_head_dim)) return 0;
    }
    return 1;
}

static int gdn_state_transfer(ds4_qwen_runtime *r, int to_snapshots) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = 1;
    for (uint32_t i = 0; ok && i < r->cfg.layers; i++) {
        if (r->layer[i].full_attention) continue;
        ds4_gpu_tensor *work_conv =
            to_snapshots ? r->conv_state[i] : r->conv_snapshot[i];
        ds4_gpu_tensor *work_rec =
            to_snapshots ? r->recurrent_state[i] : r->recurrent_snapshot[i];
        ds4_gpu_tensor *dst_conv =
            to_snapshots ? r->conv_snapshot[i] : r->conv_state[i];
        ds4_gpu_tensor *dst_rec =
            to_snapshots ? r->recurrent_snapshot[i] : r->recurrent_state[i];
        if (!dst_conv || !dst_rec ||
            ds4_gpu_tensor_bytes(dst_conv) < ds4_gpu_tensor_bytes(work_conv) ||
            ds4_gpu_tensor_bytes(dst_rec) < ds4_gpu_tensor_bytes(work_rec))
            return 0;
        ok = ds4_gpu_tensor_copy(dst_conv, 0, work_conv, 0,
                                 ds4_gpu_tensor_bytes(work_conv)) &&
             ds4_gpu_tensor_copy(dst_rec, 0, work_rec, 0,
                                 ds4_gpu_tensor_bytes(work_rec));
    }
    if (!ds4_gpu_end_commands()) ok = 0;
    return ok;
}

static int ensure_snapshot_storage(ds4_qwen_runtime *r) {
    for (uint32_t i = 0; i < r->cfg.layers; i++) {
        if (r->layer[i].full_attention) continue;
        if (!r->conv_snapshot[i]) {
            uint64_t conv_bytes = ds4_gpu_tensor_bytes(r->conv_state[i]);
            uint64_t rec_bytes = ds4_gpu_tensor_bytes(r->recurrent_state[i]);
            r->conv_snapshot[i] = ds4_gpu_tensor_alloc(conv_bytes);
            r->recurrent_snapshot[i] = ds4_gpu_tensor_alloc(rec_bytes);
            if (!r->conv_snapshot[i] || !r->recurrent_snapshot[i]) return 0;
            r->cache_bytes += conv_bytes + rec_bytes;
        }
    }
    return 1;
}

static int commit_stable_prefix(ds4_qwen_runtime *r, const int *prompt_ids,
                               uint32_t stable_at) {
    if (!ensure_snapshot_storage(r)) return 0;
    if (!gdn_state_transfer(r, 1)) return 0;
    int *copy = malloc((uint64_t)stable_at * sizeof(int));
    if (!copy) return 0;
    memcpy(copy, prompt_ids, (uint64_t)stable_at * sizeof(int));
    free(r->cached_ids);
    r->cached_ids = copy;
    r->cached_tokens = stable_at;
    r->snapshot_valid = 1;
    fprintf(stderr,
            "[sp-native] draft KV commit: cached=%u total=%u "
            "source=logical-prefix snap=%.2f MiB\n",
            stable_at, stable_at,
            (double)r->cache_bytes / 1048576.0);
    return 1;
}

static int begin_batch_recovering(void) {
    if (ds4_gpu_begin_commands()) return 1;
    (void)ds4_gpu_end_commands();
    return ds4_gpu_begin_commands();
}

static int forward_chunk(ds4_qwen_runtime *r, const int *ids,
                         uint32_t rows, uint32_t pos0,
                         uint32_t score_len, int capture_scores,
                         int compute_next,
                         int *next_token) {
    if (!ds4_gpu_tensor_write(r->token_ids, 0, ids,
                              (uint64_t)rows * sizeof(int32_t))) {
        fprintf(stderr, "[sp-native] forward_chunk FAILED: gpu_tensor_write "
                "rows=%u pos0=%u capacity=%u\n", rows, pos0, r->capacity);
        return 0;
    }
    if (!begin_batch_recovering()) {
        fprintf(stderr, "[sp-native] forward_chunk FAILED: gpu_begin_commands "
                "rows=%u pos0=%u capacity=%u (Metal refused a command buffer)\n",
                rows, pos0, r->capacity);
        return 0;
    }
    const int p = r->prof;
    if (p) r->prof_t = now_seconds();
    int ok = ds4_gpu_embed_tokens_quant_tensor(
        r->hidden, r->token_ids, r->map, r->model_size,
        r->embedding.offset, r->embedding.type,
        r->cfg.vocab, rows, r->cfg.hidden);
    if (p && ok) prof_mark(r, PROF_EMBED);
    if (capture_scores)
        ok = ok && ds4_gpu_tensor_fill_f32(r->step_scores, 0.0f, score_len);

    uint32_t i = 0;
    for (; ok && i < r->cfg.layers; i++) {
        qwen_layer *w = &r->layer[i];
        ok = ds4_gpu_qwen35_rms_norm_1p(
            r->norm, r->hidden, r->map, r->model_size,
            w->attn_norm.offset, r->cfg.hidden, rows, r->norm_eps);
        if (p) prof_mark(r, PROF_IN_NORM);
        if (w->full_attention) {
            ok = ok && matmul(r, r->attention_qg, &w->q,
                              r->cfg.hidden, r->cfg.attn_qg, r->norm, rows);
            ok = ok && matmul(r, r->attention_k, &w->k,
                              r->cfg.hidden, r->cfg.attn_kv, r->norm, rows);
            ok = ok && matmul(r, r->attention_v, &w->v,
                              r->cfg.hidden, r->cfg.attn_kv, r->norm, rows);
            if (p) prof_mark(r, PROF_ATTN_MM);
            ok = ok && ds4_gpu_qwen35_prepare_attention(
                r->attention_q, r->attention_gate, r->attention_k,
                r->attention_qg, r->map, r->model_size,
                w->q_norm.offset, w->k_norm.offset,
                pos0, rows, r->cfg.attn_heads, r->cfg.attn_kv_heads,
                r->cfg.attn_head_dim, r->cfg.rope_dim,
                r->norm_eps, r->rope_theta);
            ok = ok && ds4_gpu_qwen35_store_kv(
                r->key_cache[i], r->value_cache[i],
                r->attention_k, r->attention_v,
                pos0, rows, r->capacity, r->cfg.attn_kv_heads, r->cfg.attn_head_dim);
            if (p) prof_mark(r, PROF_ATTN_PREP);
            ok = ok && ds4_gpu_qwen35_attention(
                r->attention_out, r->attention_q,
                r->key_cache[i], r->value_cache[i], pos0, rows,
                pos0 + rows, r->capacity,
                r->cfg.attn_heads, r->cfg.attn_kv_heads,
                r->cfg.attn_head_dim);
            if (p) prof_mark(r, PROF_ATTN_FLASH);
            if (ok && capture_scores) {
                ok = ok && ds4_gpu_qwen35_attention_scores(
                    r->layer_scores, r->head_scores, r->attention_q,
                    r->key_cache[i], pos0 + rows, score_len, r->capacity,
                    r->cfg.attn_heads, r->cfg.attn_kv_heads,
                    r->cfg.attn_head_dim);
                ok = ok && ds4_gpu_qwen35_score_max_inplace(
                    r->step_scores, r->layer_scores, score_len);
            }
            if (p) prof_mark(r, PROF_ATTN_SCORES);
            ok = ok && ds4_gpu_qwen35_sigmoid_gate(
                r->attention_out, r->attention_out, r->attention_gate,
                (uint64_t)rows * r->cfg.attn_proj);
            ok = ok && matmul(r, r->norm, &w->output,
                              r->cfg.attn_proj, r->cfg.hidden,
                              r->attention_out, rows);
            if (p) prof_mark(r, PROF_ATTN_OUT);
        } else {
            ok = ok && matmul(r, r->gdn_qkv, &w->q,
                              r->cfg.hidden, r->cfg.gdn_qkv, r->norm, rows);
            ok = ok && matmul(r, r->gdn_z, &w->z,
                              r->cfg.hidden, r->cfg.gdn_proj, r->norm, rows);
            ok = ok && matmul(r, r->gdn_a, &w->a,
                              r->cfg.hidden, r->cfg.gdn_heads, r->norm, rows);
            ok = ok && matmul(r, r->gdn_b, &w->b,
                              r->cfg.hidden, r->cfg.gdn_heads, r->norm, rows);
            if (p) prof_mark(r, PROF_GDN_MM);
            ok = ok && ds4_gpu_qwen35_gdn(
                r->attention_out, r->conv_state[i], r->recurrent_state[i],
                r->gdn_prepared_qkv, r->gdn_qkv,
                r->gdn_z, r->gdn_a, r->gdn_b,
                r->map, r->model_size, w->conv.offset, w->a_log.offset,
                w->dt_bias.offset, w->gdn_norm.offset,
                rows, r->cfg.gdn_heads, r->cfg.gdn_head_dim,
                r->cfg.conv_width, r->norm_eps);
            if (p) prof_mark(r, PROF_GDN_CORE);
            ok = ok && matmul(r, r->norm, &w->output,
                              r->cfg.gdn_proj, r->cfg.hidden,
                              r->attention_out, rows);
            if (p) prof_mark(r, PROF_GDN_OUT);
        }
        ok = ok && ds4_gpu_add_tensor(
            r->post_attention, r->hidden, r->norm, rows * r->cfg.hidden);
        ok = ok && ds4_gpu_qwen35_rms_norm_1p(
            r->norm, r->post_attention, r->map, r->model_size,
            w->ffn_norm.offset, r->cfg.hidden, rows, r->norm_eps);
        if (p) prof_mark(r, PROF_FFN_EL1);
        ok = ok && matmul(r, r->ffn_gate, &w->ffn_gate,
                          r->cfg.hidden, r->cfg.ffn, r->norm, rows);
        ok = ok && matmul(r, r->ffn_up, &w->ffn_up,
                          r->cfg.hidden, r->cfg.ffn, r->norm, rows);
        if (p) prof_mark(r, PROF_FFN_MM);
        ok = ok && ds4_gpu_swiglu_tensor(
            r->ffn_mid, r->ffn_gate, r->ffn_up,
            rows * r->cfg.ffn, 0.0f, 1.0f);
        if (p) prof_mark(r, PROF_FFN_SG);
        ok = ok && matmul(r, r->norm, &w->ffn_down,
                          r->cfg.ffn, r->cfg.hidden, r->ffn_mid, rows);
        ok = ok && ds4_gpu_add_tensor(
            r->hidden, r->post_attention, r->norm, rows * r->cfg.hidden);
        if (p) prof_mark(r, PROF_FFN_DN);
    }

    if (ok && capture_scores)
        ok = ds4_gpu_qwen35_score_add_inplace(
            r->score_sum, r->step_scores, score_len);
    ds4_gpu_tensor *last = NULL;
    if (ok && compute_next) {
        last = ds4_gpu_tensor_view(
            r->hidden, (uint64_t)(rows - 1u) * r->cfg.hidden * sizeof(float),
            r->cfg.hidden * sizeof(float));
        ok = last != NULL;
    }
    if (ok && compute_next) ok = ds4_gpu_qwen35_rms_norm_1p(
        r->last_hidden, last, r->map, r->model_size,
        r->output_norm.offset, r->cfg.hidden, 1, r->norm_eps);
    if (ok && compute_next) ok = matmul(r, r->logits, &r->embedding,
                        r->cfg.hidden, r->cfg.vocab, r->last_hidden, 1);
    if (ok && compute_next)
        ok = ds4_gpu_argmax_tensor(r->argmax, r->logits, r->cfg.vocab);
    if (last) ds4_gpu_tensor_free(last);
    if (p && ok) {
        prof_mark(r, compute_next ? PROF_LOGITS : PROF_EMBED);
    }
    int logged = 0;
    if (!ds4_gpu_end_commands()) {
        fprintf(stderr, "[sp-native] forward_chunk FAILED: gpu_end_commands "
                "rows=%u pos0=%u capacity=%u (Metal commit/wait failed)\n",
                rows, pos0, r->capacity);
        logged = 1;
        ok = 0;
    }
    if (ok && compute_next &&
        !ds4_gpu_tensor_read(r->argmax, 0, next_token, sizeof(*next_token))) {
        fprintf(stderr, "[sp-native] forward_chunk FAILED: gpu_tensor_read "
                "rows=%u pos0=%u\n", rows, pos0);
        logged = 1;
        ok = 0;
    }
    if (!ok && !logged)
        fprintf(stderr, "[sp-native] forward_chunk FAILED: layer op at "
                "layer=%u of %u rows=%u pos0=%u capacity=%u\n",
                i, r->cfg.layers, rows, pos0, r->capacity);
    return ok;
}

static void prof_report(ds4_qwen_runtime *r, uint32_t total, uint32_t hit) {
    (void)ds4_gpu_end_commands();
    double e0 = now_seconds();
    if (!ds4_gpu_begin_commands()) return;
    (void)ds4_gpu_end_commands();
    double empty_drain = now_seconds() - e0;
    fprintf(stderr, "[sp-prod] stage profile %u tokens (cold %u), "
            "empty-drain %.3f ms/mark\n",
            total, total - hit, empty_drain * 1000.0);
    double net_total = 0.0;
    for (int i = 0; i < PROF_N; i++) if (r->prof_acc[i] > 0) {
        double net = r->prof_acc[i] -
                     (double)r->prof_marks[i] * empty_drain;
        if (net < 0) net = 0;
        r->prof_acc[i] = net;
        net_total += net;
    }
    for (int i = 0; i < PROF_N; i++)
        if (r->prof_acc[i] > 0.0005)
            fprintf(stderr, "[sp-prod]   %-10s %8.1f ms  (%4.1f%%)\n",
                    prof_names[i], r->prof_acc[i] * 1000.0,
                    100.0 * r->prof_acc[i] / (net_total + 1e-9));
    fprintf(stderr, "[sp-prod]   %-10s %8.1f ms\n", "net-total",
            net_total * 1000.0);
}

ds4_qwen_runtime *ds4_qwen_runtime_open(
        const char *model_path, const ds4_qwen_runtime_options *options) {
    if (!model_path || !options || options->context_capacity == 0) return NULL;
    ds4_qwen_runtime *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->chunk = options->prefill_chunk ? options->prefill_chunk : 2048u;
    {
      const char *c = getenv("DS4_QWEN35_CHUNK");
      if (c) { long v = strtol(c, NULL, 10);
               if (v >= 256 && v <= 65536) r->chunk = (uint32_t)v; } }
    r->capacity = (options->context_capacity + 63u) & ~63u;
    r->cancelled = options->cancelled;
    r->cancel_opaque = options->cancel_opaque;
    r->stable_tokens = options->stable_tokens;
    r->reuse_enabled = qw_reuse_enabled(r->stable_tokens);
    { const char *on = getenv("DS4_QWEN35_PROF");
      r->prof = on && strcmp(on, "0") != 0; }
    r->model = ds4_aux_model_open_qwen35(model_path, 1);
    if (!r->model) goto fail;
    r->map = ds4_aux_model_map(r->model);
    r->model_size = ds4_aux_model_size(r->model);
    if (!ds4_qwen_config_read(r->model, &r->cfg) ||
        !ds4_qwen_config_derive(&r->cfg)) {
        fprintf(stderr, "[sp-native] unsupported Qwen3.5 geometry:"
                " layers=%u hidden=%u ffn=%u vocab=%u qh=%u kvh=%u hd=%u"
                " gdn_h=%u gdn_d=%u conv=%u\n",
                r->cfg.layers, r->cfg.hidden, r->cfg.ffn, r->cfg.vocab,
                r->cfg.attn_heads, r->cfg.attn_kv_heads, r->cfg.attn_head_dim,
                r->cfg.gdn_heads, r->cfg.gdn_head_dim, r->cfg.conv_width);
        goto fail;
    }
    fprintf(stderr, "[sp-native] arch: layers=%u hidden=%u ffn=%u vocab=%u "
            "qh=%u kvh=%u hd=%u rope=%u ctx=%u gdn_h=%u gdn_d=%u conv=%u\n",
            r->cfg.layers, r->cfg.hidden, r->cfg.ffn, r->cfg.vocab,
            r->cfg.attn_heads, r->cfg.attn_kv_heads, r->cfg.attn_head_dim,
            r->cfg.rope_dim, r->cfg.context_length,
            r->cfg.gdn_heads, r->cfg.gdn_head_dim, r->cfg.conv_width);
    r->layer = calloc(r->cfg.layers, sizeof(*r->layer));
    r->layer_type = calloc(r->cfg.layers, sizeof(*r->layer_type));
    if (!r->layer || !r->layer_type) goto fail;
    if (!ds4_aux_model_f32(r->model,
            "qwen35.attention.layer_norm_rms_epsilon", &r->norm_eps) ||
        !ds4_aux_model_f32(r->model,
            "qwen35.attention.rope_theta", &r->rope_theta) ||
        !ds4_aux_model_u32_array(r->model, "qwen35.layer_types",
                                 r->layer_type, r->cfg.layers) ||
        !ds4_aux_model_tensor(r->model, "token_embd.weight", &r->embedding) ||
        !ds4_aux_model_tensor(r->model, "output_norm.weight", &r->output_norm))
        goto fail;
    {
        const char *env = getenv("DS4_QWEN35_YARN_FACTOR");
        double factor = env ? atof(env) : 0.0;
        const bool from_env = factor > 1.0;
        if (!from_env)
            factor = ds4_qwen_yarn_factor_for_limit(r->cfg.context_length,
                                                    options->context_limit);
        const bool yarn = ds4_qwen_yarn_enabled(r->cfg.context_length,
                                                r->rope_theta, factor);
        float freq[QW_CFG_MAX_ROPE_PAIRS];
        float mscale = 1.0f;
        if (yarn)
            mscale = ds4_qwen_yarn_freq_table(r->cfg.rope_dim, r->rope_theta,
                                              r->cfg.context_length, factor,
                                              freq);
        ds4_gpu_qwen35_set_rope(yarn ? freq : NULL,
                                yarn ? r->cfg.rope_dim / 2u : 0u, mscale);
        if (yarn)
            fprintf(stderr,
                    "[sp-native] Qwen3.5 draft YaRN factor %g over %u native "
                    "tokens (pairs=%u mscale=%.4f, %s); positions past that "
                    "window are scaled\n",
                    factor, r->cfg.context_length, r->cfg.rope_dim / 2u,
                    mscale, from_env ? "from the environment" : "sized for the target context");
    }
    if (r->cfg.attn_head_dim != 256u ||
        r->cfg.gdn_head_dim != 128u || r->cfg.conv_width != 4u ||
        r->cfg.rope_dim / 2u > QW_CFG_MAX_ROPE_PAIRS) {
        fprintf(stderr, "[sp-native] unsupported fused-kernel shapes:"
                " attn head_dim=%u (need 256), gdn head_dim=%u conv=%u"
                " (need 128/4), rope pairs=%u (need <= %u)\n",
                r->cfg.attn_head_dim, r->cfg.gdn_head_dim, r->cfg.conv_width,
                r->cfg.rope_dim / 2u, QW_CFG_MAX_ROPE_PAIRS);
        goto fail;
    }
    if (!matrix_ok(&r->embedding, r->cfg.hidden, r->cfg.vocab) ||
        !vector_ok(&r->output_norm, r->cfg.hidden)) goto fail;
    for (uint32_t i = 0; i < r->cfg.layers; i++)
        if (!bind_layer(r, i)) goto fail;
    if (!ds4_gpu_set_model_map_range(
            r->map, r->model_size, ds4_aux_model_data_offset(r->model),
            r->model_size - ds4_aux_model_data_offset(r->model),
            ds4_aux_model_max_tensor_bytes(r->model))) goto fail;
    if (!allocate_runtime(r)) goto fail;
    fprintf(stderr,
            "[sp-native] Qwen3.5 runtime ready: chunk=%u capacity=%u "
            "weights=%.2f GiB kv=%.2f GiB recurrent=%.2f MiB workspace=%.2f MiB\n",
            r->chunk, r->capacity,
            (double)r->model_size / 1073741824.0,
            (double)r->kv_bytes / 1073741824.0,
            (double)r->recurrent_bytes / 1048576.0,
            (double)r->workspace_bytes / 1048576.0);
    return r;
fail:
    fprintf(stderr, "[sp-native] failed to initialize Qwen3.5 runtime\n");
    ds4_qwen_runtime_close(r);
    return NULL;
}

int ds4_qwen_runtime_grow(ds4_qwen_runtime *r, uint32_t new_capacity) {
    if (!r) return 0;
    if (new_capacity <= r->capacity) return 1;
    const ds4_qwen_config *c = &r->cfg;
    const uint64_t row_bytes =
        (uint64_t)c->attn_kv_heads * c->attn_head_dim * sizeof(uint16_t);
    const uint64_t old_one = (uint64_t)r->capacity * row_bytes;
    const uint64_t new_one = (uint64_t)new_capacity * row_bytes;
    const uint64_t keep_bytes = (uint64_t)r->cached_tokens * row_bytes;
    const uint64_t old_ws =
        (uint64_t)r->capacity * sizeof(float) * (uint64_t)(c->attn_heads + 3u);
    const uint64_t new_ws =
        (uint64_t)new_capacity * sizeof(float) * (uint64_t)(c->attn_heads + 3u);

    ds4_gpu_tensor *nk[QW_CFG_MAX_LAYERS] = {0};
    ds4_gpu_tensor *nv[QW_CFG_MAX_LAYERS] = {0};
    ds4_gpu_tensor *nh = NULL, *nl = NULL, *ns = NULL, *nm = NULL;
    int ok = 1;

    for (uint32_t i = 0; ok && i < c->layers; i++) {
        if (!r->layer[i].full_attention) continue;
        nk[i] = ds4_gpu_tensor_alloc(new_one);
        nv[i] = ds4_gpu_tensor_alloc(new_one);
        if (!nk[i] || !nv[i]) { ok = 0; break; }
    }
    if (ok) {
        nh = ds4_gpu_tensor_alloc((uint64_t)c->attn_heads * new_capacity * sizeof(float));
        nl = ds4_gpu_tensor_alloc((uint64_t)new_capacity * sizeof(float));
        ns = ds4_gpu_tensor_alloc((uint64_t)new_capacity * sizeof(float));
        nm = ds4_gpu_tensor_alloc((uint64_t)new_capacity * sizeof(float));
        if (!nh || !nl || !ns || !nm) ok = 0;
    }
    if (ok && keep_bytes) {
        if (!begin_batch_recovering()) {
            ok = 0;
        } else {
            for (uint32_t i = 0; ok && i < c->layers; i++) {
                if (!r->layer[i].full_attention) continue;
                if (!ds4_gpu_tensor_copy(nk[i], 0, r->key_cache[i], 0, keep_bytes) ||
                    !ds4_gpu_tensor_copy(nv[i], 0, r->value_cache[i], 0, keep_bytes))
                    ok = 0;
            }
            if (!ds4_gpu_end_commands()) ok = 0;
        }
    }
    if (!ok) {
        for (uint32_t i = 0; i < c->layers; i++) {
            if (nk[i]) ds4_gpu_tensor_free(nk[i]);
            if (nv[i]) ds4_gpu_tensor_free(nv[i]);
        }
        if (nh) ds4_gpu_tensor_free(nh);
        if (nl) ds4_gpu_tensor_free(nl);
        if (ns) ds4_gpu_tensor_free(ns);
        if (nm) ds4_gpu_tensor_free(nm);
        fprintf(stderr, "[sp-native] in-place draft grow to %u failed; "
                "the caller will reopen cold\n", new_capacity);
        return 0;
    }

    uint32_t n_attn = 0;
    for (uint32_t i = 0; i < c->layers; i++) {
        if (!r->layer[i].full_attention) continue;
        n_attn++;
        ds4_gpu_tensor_free(r->key_cache[i]);
        ds4_gpu_tensor_free(r->value_cache[i]);
        r->key_cache[i] = nk[i];
        r->value_cache[i] = nv[i];
    }
    ds4_gpu_tensor_free(r->head_scores);
    ds4_gpu_tensor_free(r->layer_scores);
    ds4_gpu_tensor_free(r->step_scores);
    ds4_gpu_tensor_free(r->score_sum);
    r->head_scores = nh;
    r->layer_scores = nl;
    r->step_scores = ns;
    r->score_sum = nm;
    r->kv_bytes += (uint64_t)n_attn * 2u * (new_one - old_one);
    r->workspace_bytes += new_ws - old_ws;
    r->capacity = new_capacity;
    fprintf(stderr, "[sp-native] draft runtime grown in place to %u tokens; "
            "committed prefix %u preserved\n", new_capacity, r->cached_tokens);
    return 1;
}

void ds4_qwen_runtime_close(ds4_qwen_runtime *r) {
    if (!r) return;
#define FREE_FIELD(field) free_tensor(&r->field)
    FREE_FIELD(token_ids); FREE_FIELD(hidden); FREE_FIELD(post_attention);
    FREE_FIELD(norm); FREE_FIELD(gdn_qkv); FREE_FIELD(gdn_prepared_qkv);
    FREE_FIELD(gdn_z);
    FREE_FIELD(gdn_a); FREE_FIELD(gdn_b); FREE_FIELD(attention_qg);
    FREE_FIELD(attention_q); FREE_FIELD(attention_gate);
    FREE_FIELD(attention_k); FREE_FIELD(attention_v);
    FREE_FIELD(attention_out); FREE_FIELD(ffn_gate); FREE_FIELD(ffn_up);
    FREE_FIELD(ffn_mid); FREE_FIELD(last_hidden); FREE_FIELD(logits);
    FREE_FIELD(argmax); FREE_FIELD(head_scores); FREE_FIELD(layer_scores);
    FREE_FIELD(step_scores); FREE_FIELD(score_sum);
#undef FREE_FIELD
    for (uint32_t i = 0; i < r->cfg.layers; i++) {
        free_tensor(&r->conv_state[i]);
        free_tensor(&r->recurrent_state[i]);
        free_tensor(&r->key_cache[i]);
        free_tensor(&r->value_cache[i]);
        free_tensor(&r->conv_snapshot[i]);
        free_tensor(&r->recurrent_snapshot[i]);
    }
    free(r->cached_ids);
    free(r->layer);
    free(r->layer_type);
    ds4_aux_model_close(r->model);
    free(r);
}

int ds4_qwen_runtime_score(ds4_qwen_runtime *r,
                           const int *prompt_ids,
                           uint32_t prompt_tokens,
                           uint32_t lookahead,
                           ds4_qwen_score_result *result) {
    return ds4_qwen_runtime_score_stable(r, prompt_ids, prompt_tokens,
                                         lookahead, r ? r->stable_tokens : 0,
                                         result);
}

int ds4_qwen_runtime_score_stable(ds4_qwen_runtime *r,
                                  const int *prompt_ids,
                                  uint32_t prompt_tokens,
                                  uint32_t lookahead,
                                  uint32_t stable_tokens,
                                  ds4_qwen_score_result *result) {
    if (!r || !prompt_ids || !result || prompt_tokens == 0 || lookahead == 0)
        return DS4_QWEN_RUN_ERROR;
    memset(result, 0, sizeof(*result));
    if (prompt_tokens > r->capacity ||
        lookahead > r->capacity - prompt_tokens) return DS4_QWEN_RUN_CONTEXT;
    r->stable_tokens = stable_tokens;
    r->reuse_enabled = qw_reuse_enabled(r->stable_tokens);

    uint32_t hit = 0;
    if (r->reuse_enabled && r->snapshot_valid && r->cached_tokens &&
        r->cached_tokens <= r->stable_tokens &&
        r->cached_tokens < prompt_tokens &&
        memcmp(r->cached_ids, prompt_ids,
               (uint64_t)r->cached_tokens * sizeof(int)) == 0 &&
        gdn_state_transfer(r, 0)) {
        hit = r->cached_tokens;
    } else {
        free(r->cached_ids);
        r->cached_ids = NULL;
        r->cached_tokens = 0;
        r->snapshot_valid = 0;
        if (!reset_state(r)) return DS4_QWEN_RUN_ERROR;
    }
    if (!ds4_gpu_tensor_fill_f32(r->score_sum, 0.0f, prompt_tokens))
        return DS4_QWEN_RUN_ERROR;
    fprintf(stderr, "[sp-native] draft KV cache: %s | cached=%u new=%u "
            "total=%u reuse=%.1f%%\n", hit ? "hit" : "miss", hit,
            prompt_tokens - hit, prompt_tokens,
            100.0 * (double)hit / prompt_tokens);

    double started = now_seconds();
    uint32_t pos = hit;
    result->reused_tokens = hit;
    double last_t = started;
    uint32_t last_pos = pos;
    if (r->prof) {
        for (int i = 0; i < PROF_N; i++) {
            r->prof_acc[i] = 0.0;
            r->prof_marks[i] = 0;
        }
        r->prof_t = started;
    }
    uint32_t commit_at = 0;
    if (r->reuse_enabled && r->stable_tokens > hit &&
        r->stable_tokens <= prompt_tokens)
        commit_at = r->stable_tokens;
    int next = -1;
    while (pos < prompt_tokens) {
        if (cancelled(r)) return DS4_QWEN_RUN_CANCELLED;
        uint32_t rows = prompt_tokens - pos;
        if (rows > r->chunk) rows = r->chunk;
        if (commit_at && pos < commit_at && pos + rows > commit_at)
            rows = commit_at - pos;
        const int final_chunk = pos + rows == prompt_tokens;
        if (!forward_chunk(r, prompt_ids + pos, rows, pos, 0, 0,
                           final_chunk, &next))
            return DS4_QWEN_RUN_ERROR;
        pos += rows;
        if (commit_at && pos == commit_at &&
            !commit_stable_prefix(r, prompt_ids, commit_at))
            return DS4_QWEN_RUN_ERROR;
        const double now = now_seconds();
        const double chunk_seconds = now - last_t;
        const double total_seconds = now - started;
        fprintf(stderr, "[sp-native] draft prefill %u/%u (%.1f%%) "
                "chunk=%.1f tok/s avg=%.1f tok/s elapsed=%.2fs\n",
                pos, prompt_tokens, 100.0 * (double)pos / prompt_tokens,
                chunk_seconds > 0.0 ?
                    (double)(pos - last_pos) / chunk_seconds : 0.0,
                total_seconds > 0.0 ?
                    (double)(pos - hit) / total_seconds : 0.0,
                total_seconds);
        last_t = now;
        last_pos = pos;
    }
    result->prefill_seconds = now_seconds() - started;
    if (r->prof) prof_report(r, prompt_tokens, hit);

    result->lookahead_ids = calloc(lookahead, sizeof(int));
    if (!result->lookahead_ids) return DS4_QWEN_RUN_ERROR;
    started = now_seconds();
    for (uint32_t step = 0; step < lookahead; step++) {
        if (cancelled(r)) {
            ds4_qwen_score_result_free(result);
            return DS4_QWEN_RUN_CANCELLED;
        }
        if ((uint32_t)next == r->cfg.eos) break;
        result->lookahead_ids[result->n_lookahead++] = next;
        int scored = next;
        if (!forward_chunk(r, &scored, 1, prompt_tokens + step,
                           prompt_tokens, 1, 1, &next)) {
            ds4_qwen_score_result_free(result);
            return DS4_QWEN_RUN_ERROR;
        }
        fprintf(stderr, "[sp-native] lookahead %u/%u token=%d\n",
                result->n_lookahead, lookahead, scored);
    }
    result->lookahead_seconds = now_seconds() - started;
    if (result->n_lookahead == 0) {
        ds4_qwen_score_result_free(result);
        return DS4_QWEN_RUN_ERROR;
    }
    if (!ds4_gpu_qwen35_score_scale_inplace(
            r->score_sum, prompt_tokens,
            1.0f / (float)result->n_lookahead)) {
        ds4_qwen_score_result_free(result);
        return DS4_QWEN_RUN_ERROR;
    }
    result->importance = malloc((uint64_t)prompt_tokens * sizeof(float));
    if (!result->importance || !ds4_gpu_tensor_read(
            r->score_sum, 0, result->importance,
            (uint64_t)prompt_tokens * sizeof(float))) {
        ds4_qwen_score_result_free(result);
        return DS4_QWEN_RUN_ERROR;
    }
    result->prompt_tokens = prompt_tokens;
    result->mapped_weight_bytes = r->model_size;
    result->kv_bytes = r->kv_bytes;
    result->recurrent_bytes = r->recurrent_bytes;
    result->workspace_bytes = r->workspace_bytes;
    return DS4_QWEN_RUN_OK;
}

void ds4_qwen_runtime_set_cancel(ds4_qwen_runtime *r,
                                 ds4_qwen_cancel_fn cancelled,
                                 void *cancel_opaque) {
    if (!r) return;
    r->cancelled = cancelled;
    r->cancel_opaque = cancel_opaque;
}

void ds4_qwen_runtime_invalidate_prefix(ds4_qwen_runtime *r) {
    if (!r) return;
    free(r->cached_ids);
    r->cached_ids = NULL;
    r->cached_tokens = 0;
    r->snapshot_valid = 0;
}

void ds4_qwen_score_result_free(ds4_qwen_score_result *result) {
    if (!result) return;
    free(result->importance);
    free(result->lookahead_ids);
    memset(result, 0, sizeof(*result));
}
