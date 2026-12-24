#include "../ds4_unity.c"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M5CPU_STREAMS 3u
#define M5CPU_Q8_BLOCK_BYTES 34u
#define M5CPU_MXFP4_BLOCK_BYTES 17u

typedef struct {
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t expert_count;
    uint32_t expert_used;
    uint32_t n_ff_exp;
    uint32_t n_ff_shared;
    uint32_t n_latent;
    float routed_scale;
    bool bias_on_logits;
    float clamp_scale;
    uint32_t head_count;
    uint32_t head_count_kv;
    uint32_t key_length;
    uint32_t value_length;
    float rms_eps;
    uint32_t idx_heads;
    uint32_t idx_length;
    uint32_t idx_topk;
    float idx_eps;
    uint32_t gdp_qk_heads;
    uint32_t gdp_v_heads;
    uint32_t gdp_qk_dim;
    uint32_t gdp_v_dim;
    uint32_t gdp_conv;
    uint32_t gdp_house;
    bool has_decay_lower;
    float decay_lower;
    uint32_t n_streams;
    float max_forget;
    uint32_t vocab;
} m5cpu_cfg;

typedef struct {
    char mixer;
    char ffn;
} m5cpu_block;

typedef struct {
    const ds4_tensor *attn_norm;
    const ds4_tensor *attn_read;
    const ds4_tensor *attn_write;
    const ds4_tensor *attn_retention;
    const ds4_tensor *ffn_norm;
    const ds4_tensor *ffn_read;
    const ds4_tensor *ffn_write;
    const ds4_tensor *ffn_retention;
    const ds4_tensor *gdp_wq;
    const ds4_tensor *gdp_wk;
    const ds4_tensor *gdp_wv;
    const ds4_tensor *gdp_w_beta;
    const ds4_tensor *gdp_w_decay;
    const ds4_tensor *gdp_wo_gate;
    const ds4_tensor *gdp_wo;
    const ds4_tensor *gdp_q_conv;
    const ds4_tensor *gdp_k_conv;
    const ds4_tensor *gdp_v_conv;
    const ds4_tensor *gdp_a_log;
    const ds4_tensor *gdp_dt_bias;
    const ds4_tensor *gdp_o_norm;
    const ds4_tensor *attn_wq;
    const ds4_tensor *attn_wk;
    const ds4_tensor *attn_wv;
    const ds4_tensor *attn_wo;
    const ds4_tensor *idx_wq_b;
    const ds4_tensor *idx_wk;
    const ds4_tensor *idx_weights_proj;
    const ds4_tensor *idx_q_norm;
    const ds4_tensor *idx_q_norm_b;
    const ds4_tensor *idx_k_norm;
    const ds4_tensor *idx_k_norm_b;
    const ds4_tensor *ffn_w1;
    const ds4_tensor *ffn_w2;
    const ds4_tensor *moe_gate;
    const ds4_tensor *moe_router_biases;
    const ds4_tensor *moe_routed_down;
    const ds4_tensor *moe_routed_up;
    const ds4_tensor *moe_routed_norm;
    const ds4_tensor *moe_shortcut_norm;
    const ds4_tensor *moe_shortcut_read_logit;
    const ds4_tensor *moe_shared_w1;
    const ds4_tensor *moe_shared_w2;
    const ds4_tensor *moe_experts_w1;
    const ds4_tensor *moe_experts_w2;
} m5cpu_block_weights;

typedef struct {
    const ds4_model *model;
    m5cpu_cfg cfg;
    m5cpu_block *blocks;
    m5cpu_block_weights *weights;
    const ds4_tensor *token_embd;
    const ds4_tensor *output;
    const ds4_tensor *output_norm;
    const ds4_tensor *output_wide_read;
    uint32_t mtp_layers;
    const ds4_tensor *mtp_enorm;
    const ds4_tensor *mtp_hnorm;
    const ds4_tensor *mtp_norm;
    const ds4_tensor *mtp_eh_proj;
} m5cpu_model;

static float m5cpu_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static float m5cpu_silu(float x)
{
    return x * m5cpu_sigmoid(x);
}

static float m5cpu_softplus(float x)
{
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

static float m5cpu_clamped_relu2(float x, float clamp_scale)
{
    float clamped = clamp_scale * tanhf(x / clamp_scale);
    if (clamped > 0.0f) return clamped * clamped;
    return 0.0f;
}

static void m5cpu_rmsnorm(float *out, const float *x, const float *weight, uint32_t n, float eps)
{
    float total = 0.0f;
    for (uint32_t i = 0; i < n; i++) total += x[i] * x[i];
    float inv = 1.0f / sqrtf(total / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
}

static void m5cpu_layernorm(float *out, const float *x, const float *weight, const float *bias,
                            uint32_t n, float eps)
{
    float mean = 0.0f;
    for (uint32_t i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float total = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float d = x[i] - mean;
        total += d * d;
    }
    float inv = 1.0f / sqrtf(total / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
}

static void m5cpu_l2norm(float *x, uint32_t n, float eps)
{
    float total = 0.0f;
    for (uint32_t i = 0; i < n; i++) total += x[i] * x[i];
    float inv = 1.0f / sqrtf(total + eps);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static float m5cpu_f16_to_f32(uint16_t h)
{
    return f16_to_f32(h);
}

static uint16_t m5cpu_read_u16(const uint8_t *p)
{
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void m5cpu_dequant_q8_0(float *out, const uint8_t *row, uint32_t n)
{
    uint32_t blocks = n / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * M5CPU_Q8_BLOCK_BYTES;
        float d = m5cpu_f16_to_f32(m5cpu_read_u16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2);
        for (uint32_t i = 0; i < 32u; i++) out[(size_t)b * 32u + i] = d * (float)qs[i];
    }
}

static float m5cpu_dot_q8_0(const uint8_t *row, const float *x, uint32_t n)
{
    uint32_t blocks = n / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * M5CPU_Q8_BLOCK_BYTES;
        float d = m5cpu_f16_to_f32(m5cpu_read_u16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32u;
        float block_acc = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) block_acc += (float)qs[i] * xb[i];
        acc += d * block_acc;
    }
    return acc;
}

static void m5cpu_dequant_mxfp4(float *out, const uint8_t *row, uint32_t n)
{
    uint32_t blocks = n / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * M5CPU_MXFP4_BLOCK_BYTES;
        float d = ds4_e8m0_to_f32(blk[0]);
        const uint8_t *qs = blk + 1;
        for (uint32_t i = 0; i < 16u; i++) {
            out[(size_t)b * 32u + i] = d * ds4_mxfp4_values[qs[i] & 0x0fu];
            out[(size_t)b * 32u + 16u + i] = d * ds4_mxfp4_values[qs[i] >> 4];
        }
    }
}

static float m5cpu_dot_mxfp4(const uint8_t *row, const float *x, uint32_t n)
{
    uint32_t blocks = n / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * M5CPU_MXFP4_BLOCK_BYTES;
        float d = ds4_e8m0_to_f32(blk[0]);
        const uint8_t *qs = blk + 1;
        const float *xb = x + (size_t)b * 32u;
        float block_acc = 0.0f;
        for (uint32_t i = 0; i < 16u; i++) {
            block_acc += ds4_mxfp4_values[qs[i] & 0x0fu] * xb[i];
            block_acc += ds4_mxfp4_values[qs[i] >> 4] * xb[16u + i];
        }
        acc += d * block_acc;
    }
    return acc;
}

static void m5cpu_matvec_q8_0(const m5cpu_model *mm, float *out, const ds4_tensor *w, const float *x)
{
    uint32_t in_dim = (uint32_t)w->dim[0];
    uint32_t out_dim = (uint32_t)w->dim[1];
    uint64_t row_bytes = (uint64_t)(in_dim / 32u) * M5CPU_Q8_BLOCK_BYTES;
    const uint8_t *base = (const uint8_t *)tensor_data(mm->model, w);
    for (uint32_t r = 0; r < out_dim; r++) out[r] = m5cpu_dot_q8_0(base + (size_t)r * row_bytes, x, in_dim);
}

static void m5cpu_matvec_f32(const m5cpu_model *mm, float *out, const ds4_tensor *w, const float *x)
{
    uint32_t in_dim = (uint32_t)w->dim[0];
    uint32_t out_dim = (uint32_t)w->dim[1];
    const float *base = (const float *)tensor_data(mm->model, w);
    for (uint32_t r = 0; r < out_dim; r++) {
        const float *row = base + (size_t)r * in_dim;
        float acc = 0.0f;
        for (uint32_t i = 0; i < in_dim; i++) acc += row[i] * x[i];
        out[r] = acc;
    }
}

static void m5cpu_matvec_mxfp4_expert(const m5cpu_model *mm, float *out, const ds4_tensor *w,
                                     uint32_t expert, const float *x)
{
    uint32_t in_dim = (uint32_t)w->dim[0];
    uint32_t out_dim = (uint32_t)w->dim[1];
    uint64_t row_bytes = (uint64_t)(in_dim / 32u) * M5CPU_MXFP4_BLOCK_BYTES;
    uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint8_t *base = (const uint8_t *)tensor_data(mm->model, w) + (size_t)expert * expert_bytes;
    for (uint32_t r = 0; r < out_dim; r++) out[r] = m5cpu_dot_mxfp4(base + (size_t)r * row_bytes, x, in_dim);
}

static bool m5cpu_key_worse(uint32_t a, uint32_t b, const float *keys)
{
    if (keys[a] != keys[b]) return keys[a] < keys[b];
    return a > b;
}

static void m5cpu_heap_sift(uint32_t *heap, uint32_t n, uint32_t at, const float *keys)
{
    for (;;) {
        uint32_t left = at * 2u + 1u;
        uint32_t right = left + 1u;
        uint32_t worst = at;
        if (left < n && m5cpu_key_worse(heap[left], heap[worst], keys)) worst = left;
        if (right < n && m5cpu_key_worse(heap[right], heap[worst], keys)) worst = right;
        if (worst == at) return;
        uint32_t tmp = heap[at];
        heap[at] = heap[worst];
        heap[worst] = tmp;
        at = worst;
    }
}

static uint32_t m5cpu_topk(const float *keys, uint32_t n, uint32_t k, uint32_t *out)
{
    if (k > n) k = n;
    for (uint32_t i = 0; i < k; i++) out[i] = i;
    for (uint32_t i = k / 2u; i > 0; i--) m5cpu_heap_sift(out, k, i - 1u, keys);
    for (uint32_t i = k; i < n; i++) {
        if (!m5cpu_key_worse(i, out[0], keys)) {
            out[0] = i;
            m5cpu_heap_sift(out, k, 0, keys);
        }
    }
    return k;
}

static void m5cpu_conv_silu(const float *weight, float *x,
                            uint32_t ntok, uint32_t channels, uint32_t kernel)
{
    float *tmp = xcalloc((size_t)ntok * channels, sizeof(float));
    for (uint32_t c = 0; c < channels; c++) {
        const float *wc = weight + (size_t)c * kernel;
        for (uint32_t t = 0; t < ntok; t++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < kernel; j++) {
                int64_t src = (int64_t)t - (int64_t)(kernel - 1u) + (int64_t)j;
                if (src < 0) continue;
                acc += wc[j] * x[(size_t)src * channels + c];
            }
            tmp[(size_t)t * channels + c] = m5cpu_silu(acc);
        }
    }
    memcpy(x, tmp, (size_t)ntok * channels * sizeof(float));
    free(tmp);
}

static void m5cpu_wide_read(float *out, const float *h, uint32_t ntok, uint32_t n_embd,
                            const float *read_logit)
{
    float factor[M5CPU_STREAMS];
    for (uint32_t s = 0; s < M5CPU_STREAMS; s++) factor[s] = m5cpu_sigmoid(read_logit[s]);
    for (uint32_t t = 0; t < ntok; t++) {
        const float *stream = h + (size_t)t * M5CPU_STREAMS * n_embd;
        float *row = out + (size_t)t * n_embd;
        for (uint32_t d = 0; d < n_embd; d++) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < M5CPU_STREAMS; s++) acc += factor[s] * stream[(size_t)s * n_embd + d];
            row[d] = acc;
        }
    }
}

static void m5cpu_wide_write(float *h, const float *update, uint32_t ntok, uint32_t n_embd,
                             const float *write_logit, const float *retention_logit, float max_forget)
{
    float write[M5CPU_STREAMS];
    float retention[M5CPU_STREAMS];
    for (uint32_t s = 0; s < M5CPU_STREAMS; s++) {
        write[s] = 2.0f * m5cpu_sigmoid(write_logit[s]);
        retention[s] = 1.0f - max_forget * m5cpu_sigmoid(-retention_logit[s]);
    }
    for (uint32_t t = 0; t < ntok; t++) {
        float *stream = h + (size_t)t * M5CPU_STREAMS * n_embd;
        const float *upd = update + (size_t)t * n_embd;
        for (uint32_t s = 0; s < M5CPU_STREAMS; s++) {
            float *row = stream + (size_t)s * n_embd;
            for (uint32_t d = 0; d < n_embd; d++) row[d] = retention[s] * row[d] + write[s] * upd[d];
        }
    }
}

static float *m5cpu_floats(uint64_t n)
{
    return xcalloc((size_t)n, sizeof(float));
}

static void m5cpu_read_norm(m5cpu_model *mm, float *out, const float *h, uint32_t ntok,
                            const ds4_tensor *read_logit_t, const ds4_tensor *norm_t)
{
    m5cpu_wide_read(out, h, ntok, mm->cfg.n_embd, (const float *)tensor_data(mm->model, read_logit_t));
    const float *weight = (const float *)tensor_data(mm->model, norm_t);
    for (uint32_t t = 0; t < ntok; t++)
        m5cpu_rmsnorm(out + (size_t)t * mm->cfg.n_embd, out + (size_t)t * mm->cfg.n_embd,
                      weight, mm->cfg.n_embd, mm->cfg.rms_eps);
}

static void m5cpu_gdp_update(m5cpu_model *mm, const m5cpu_block_weights *w,
                             const float *xnorm, uint32_t ntok, float *update)
{
    const m5cpu_cfg *c = &mm->cfg;
    uint32_t n_embd = c->n_embd;
    uint32_t q_dim = c->gdp_qk_heads * c->gdp_qk_dim;
    uint32_t k_dim = c->gdp_qk_heads * c->gdp_house * c->gdp_qk_dim;
    uint32_t v_dim = c->gdp_v_heads * c->gdp_house * c->gdp_v_dim;
    uint32_t o_dim = c->gdp_v_heads * c->gdp_v_dim;
    uint32_t qk_dim = c->gdp_qk_dim;
    uint32_t head_v_dim = c->gdp_v_dim;
    uint32_t n_heads = c->gdp_v_heads;
    uint32_t house = c->gdp_house;

    float *q = m5cpu_floats((uint64_t)ntok * q_dim);
    float *kv = m5cpu_floats((uint64_t)ntok * k_dim);
    float *vv = m5cpu_floats((uint64_t)ntok * v_dim);
    float *gate = m5cpu_floats((uint64_t)ntok * o_dim);
    float *beta_logit = m5cpu_floats((uint64_t)ntok * n_heads * house);
    float *decay_logit = m5cpu_floats((uint64_t)ntok * n_heads);

    for (uint32_t t = 0; t < ntok; t++) {
        const float *x = xnorm + (size_t)t * n_embd;
        m5cpu_matvec_q8_0(mm, q + (size_t)t * q_dim, w->gdp_wq, x);
        m5cpu_matvec_q8_0(mm, kv + (size_t)t * k_dim, w->gdp_wk, x);
        m5cpu_matvec_q8_0(mm, vv + (size_t)t * v_dim, w->gdp_wv, x);
        m5cpu_matvec_q8_0(mm, gate + (size_t)t * o_dim, w->gdp_wo_gate, x);
        m5cpu_matvec_q8_0(mm, beta_logit + (size_t)t * n_heads * house, w->gdp_w_beta, x);
        m5cpu_matvec_q8_0(mm, decay_logit + (size_t)t * n_heads, w->gdp_w_decay, x);
    }

    m5cpu_conv_silu((const float *)tensor_data(mm->model, w->gdp_q_conv), q, ntok, q_dim, c->gdp_conv);
    m5cpu_conv_silu((const float *)tensor_data(mm->model, w->gdp_k_conv), kv, ntok, k_dim, c->gdp_conv);
    m5cpu_conv_silu((const float *)tensor_data(mm->model, w->gdp_v_conv), vv, ntok, v_dim, c->gdp_conv);

    for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t h = 0; h < n_heads; h++)
            m5cpu_l2norm(q + (size_t)t * q_dim + (size_t)h * qk_dim, qk_dim, 1e-6f);
        for (uint32_t h = 0; h < n_heads; h++)
            for (uint32_t hh = 0; hh < house; hh++)
                m5cpu_l2norm(kv + (size_t)t * k_dim + (size_t)(h * house + hh) * qk_dim, qk_dim, 1e-6f);
    }

    const float *a_log = (const float *)tensor_data(mm->model, w->gdp_a_log);
    const float *dt_bias = (const float *)tensor_data(mm->model, w->gdp_dt_bias);
    float *g = m5cpu_floats((uint64_t)ntok * n_heads);
    float *beta = m5cpu_floats((uint64_t)ntok * n_heads * house);
    for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t h = 0; h < n_heads; h++) {
            float log_decay = -expf(a_log[h]) * m5cpu_softplus(decay_logit[(size_t)t * n_heads + h] + dt_bias[h]);
            if (c->has_decay_lower && log_decay < c->decay_lower) log_decay = c->decay_lower;
            g[(size_t)t * n_heads + h] = log_decay;
            for (uint32_t hh = 0; hh < house; hh++)
                beta[(size_t)t * n_heads * house + h * house + hh] =
                    m5cpu_sigmoid(beta_logit[(size_t)t * n_heads * house + h * house + hh]);
        }
    }

    float *state = m5cpu_floats((uint64_t)n_heads * head_v_dim * qk_dim);
    float *dot = m5cpu_floats(head_v_dim);
    float *delta = m5cpu_floats(head_v_dim);
    float *mix = m5cpu_floats((uint64_t)ntok * o_dim);
    float scale = 1.0f / sqrtf((float)qk_dim);
    for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t h = 0; h < n_heads; h++) {
            float *st = state + (size_t)h * head_v_dim * qk_dim;
            float decay = expf(g[(size_t)t * n_heads + h]);
            for (uint64_t i = 0; i < (uint64_t)head_v_dim * qk_dim; i++) st[i] *= decay;
            for (uint32_t hh = 0; hh < house; hh++) {
                const float *kh = kv + (size_t)t * k_dim + (size_t)(h * house + hh) * qk_dim;
                const float *vh = vv + (size_t)t * v_dim + (size_t)(h * house + hh) * head_v_dim;
                float bet = beta[(size_t)t * n_heads * house + h * house + hh];
                for (uint32_t d = 0; d < head_v_dim; d++) {
                    const float *row = st + (size_t)d * qk_dim;
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < qk_dim; j++) acc += row[j] * kh[j];
                    dot[d] = acc;
                    delta[d] = (vh[d] - acc) * bet;
                }
                for (uint32_t d = 0; d < head_v_dim; d++) {
                    float *row = st + (size_t)d * qk_dim;
                    float dv = delta[d];
                    for (uint32_t j = 0; j < qk_dim; j++) row[j] += kh[j] * dv;
                }
            }
            const float *qh = q + (size_t)t * q_dim + (size_t)h * qk_dim;
            for (uint32_t d = 0; d < head_v_dim; d++) {
                const float *row = st + (size_t)d * qk_dim;
                float acc = 0.0f;
                for (uint32_t j = 0; j < qk_dim; j++) acc += row[j] * qh[j];
                mix[(size_t)t * o_dim + (size_t)h * head_v_dim + d] = acc * scale;
            }
        }
    }
    free(state);
    free(dot);
    free(delta);

    const float *o_norm = (const float *)tensor_data(mm->model, w->gdp_o_norm);
    float *gated = m5cpu_floats((uint64_t)ntok * o_dim);
    for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t h = 0; h < n_heads; h++) {
            float total = 0.0f;
            for (uint32_t d = 0; d < head_v_dim; d++) {
                size_t idx = (size_t)t * o_dim + (size_t)h * head_v_dim + d;
                float val = mix[idx] * m5cpu_silu(gate[idx]);
                gated[idx] = val;
                total += val * val;
            }
            float inv = 1.0f / sqrtf(total / (float)head_v_dim + c->rms_eps);
            for (uint32_t d = 0; d < head_v_dim; d++) {
                size_t idx = (size_t)t * o_dim + (size_t)h * head_v_dim + d;
                gated[idx] = gated[idx] * inv * o_norm[h * head_v_dim + d];
            }
        }
        m5cpu_matvec_q8_0(mm, update + (size_t)t * n_embd, w->gdp_wo, gated + (size_t)t * o_dim);
    }

    free(gated);
    free(g);
    free(beta);
    free(mix);
    free(q);
    free(kv);
    free(vv);
    free(gate);
    free(beta_logit);
    free(decay_logit);
}

static void m5cpu_mqa_update(m5cpu_model *mm, const m5cpu_block_weights *w,
                             const float *xnorm, uint32_t ntok, float *update)
{
    const m5cpu_cfg *c = &mm->cfg;
    uint32_t n_embd = c->n_embd;
    uint32_t q_dim = c->head_count * c->key_length;
    uint32_t kv_dim = c->head_count_kv * c->key_length;
    uint32_t v_dim = c->head_count_kv * c->value_length;
    uint32_t attn_dim = c->head_count * c->value_length;
    uint32_t idx_dim = c->idx_length;
    uint32_t idx_heads = c->idx_heads;

    float *q = m5cpu_floats((uint64_t)ntok * q_dim);
    float *k = m5cpu_floats((uint64_t)ntok * kv_dim);
    float *v = m5cpu_floats((uint64_t)ntok * v_dim);
    float *idx_q = m5cpu_floats((uint64_t)ntok * idx_heads * idx_dim);
    float *idx_k = m5cpu_floats((uint64_t)ntok * idx_dim);
    float *idx_w = m5cpu_floats((uint64_t)ntok * idx_heads);
    float *q_in = m5cpu_floats(n_embd);

    const float *q_norm_w = (const float *)tensor_data(mm->model, w->idx_q_norm);
    const float *q_norm_b = (const float *)tensor_data(mm->model, w->idx_q_norm_b);
    const float *k_norm_w = (const float *)tensor_data(mm->model, w->idx_k_norm);
    const float *k_norm_b = (const float *)tensor_data(mm->model, w->idx_k_norm_b);

    for (uint32_t t = 0; t < ntok; t++) {
        const float *x = xnorm + (size_t)t * n_embd;
        m5cpu_matvec_q8_0(mm, q + (size_t)t * q_dim, w->attn_wq, x);
        m5cpu_matvec_q8_0(mm, k + (size_t)t * kv_dim, w->attn_wk, x);
        m5cpu_matvec_q8_0(mm, v + (size_t)t * v_dim, w->attn_wv, x);
        m5cpu_layernorm(q_in, x, q_norm_w, q_norm_b, n_embd, c->idx_eps);
        m5cpu_matvec_q8_0(mm, idx_q + (size_t)t * idx_heads * idx_dim, w->idx_wq_b, q_in);
        m5cpu_matvec_q8_0(mm, idx_k + (size_t)t * idx_dim, w->idx_wk, x);
        m5cpu_layernorm(idx_k + (size_t)t * idx_dim, idx_k + (size_t)t * idx_dim,
                        k_norm_w, k_norm_b, idx_dim, c->idx_eps);
        m5cpu_matvec_q8_0(mm, idx_w + (size_t)t * idx_heads, w->idx_weights_proj, x);
    }

    float ws_scale = 1.0f / (sqrtf((float)idx_dim) * sqrtf((float)idx_heads));
    float attn_scale = 1.0f / sqrtf((float)c->key_length);
    float *scores = m5cpu_floats(ntok);
    float *att = m5cpu_floats(c->idx_topk);
    uint32_t *sel = xcalloc((size_t)c->idx_topk, sizeof(uint32_t));
    float *out = m5cpu_floats((uint64_t)ntok * attn_dim);

    for (uint32_t t = 0; t < ntok; t++) {
        uint32_t nvalid = t + 1u;
        uint32_t nsel = nvalid < c->idx_topk ? nvalid : c->idx_topk;
        if (nvalid <= c->idx_topk) {
            for (uint32_t j = 0; j < nvalid; j++) sel[j] = j;
        } else {
            for (uint32_t j = 0; j < nvalid; j++) {
                float score = 0.0f;
                for (uint32_t h = 0; h < idx_heads; h++) {
                    const float *qh = idx_q + ((size_t)t * idx_heads + h) * idx_dim;
                    const float *kj = idx_k + (size_t)j * idx_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < idx_dim; d++) dot += qh[d] * kj[d];
                    if (dot > 0.0f) score += idx_w[(size_t)t * idx_heads + h] * dot;
                }
                scores[j] = score * ws_scale;
            }
            nsel = m5cpu_topk(scores, nvalid, c->idx_topk, sel);
        }
        for (uint32_t h = 0; h < c->head_count; h++) {
            const float *qh = q + (size_t)t * q_dim + (size_t)h * c->key_length;
            float max_val = -INFINITY;
            for (uint32_t i = 0; i < nsel; i++) {
                const float *kj = k + (size_t)sel[i] * kv_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < c->key_length; d++) dot += qh[d] * kj[d];
                att[i] = dot * attn_scale;
                if (att[i] > max_val) max_val = att[i];
            }
            float total = 0.0f;
            for (uint32_t i = 0; i < nsel; i++) {
                att[i] = expf(att[i] - max_val);
                total += att[i];
            }
            float inv = 1.0f / total;
            float *oh = out + (size_t)t * attn_dim + (size_t)h * c->value_length;
            for (uint32_t i = 0; i < nsel; i++) {
                const float *vj = v + (size_t)sel[i] * v_dim;
                float p = att[i] * inv;
                for (uint32_t d = 0; d < c->value_length; d++) oh[d] += p * vj[d];
            }
        }
        m5cpu_matvec_q8_0(mm, update + (size_t)t * n_embd, w->attn_wo, out + (size_t)t * attn_dim);
    }

    free(scores);
    free(att);
    free(sel);
    free(out);
    free(idx_q);
    free(idx_k);
    free(idx_w);
    free(q_in);
    free(q);
    free(k);
    free(v);
}

static void m5cpu_dense_ffn_update(m5cpu_model *mm, const m5cpu_block_weights *w,
                                   const float *ffn_input, uint32_t ntok, float *update)
{
    const m5cpu_cfg *c = &mm->cfg;
    uint32_t n_embd = c->n_embd;
    uint32_t n_ff = c->n_ff;
    float *hidden = m5cpu_floats(n_ff);
    for (uint32_t t = 0; t < ntok; t++) {
        m5cpu_matvec_q8_0(mm, hidden, w->ffn_w1, ffn_input + (size_t)t * n_embd);
        for (uint32_t i = 0; i < n_ff; i++) hidden[i] = m5cpu_clamped_relu2(hidden[i], c->clamp_scale);
        m5cpu_matvec_q8_0(mm, update + (size_t)t * n_embd, w->ffn_w2, hidden);
    }
    free(hidden);
}

static void m5cpu_moe_update(m5cpu_model *mm, const m5cpu_block_weights *w,
                             const float *ffn_input, const float *shortcut_normed,
                             uint32_t ntok, float *update)
{
    const m5cpu_cfg *c = &mm->cfg;
    uint32_t n_embd = c->n_embd;
    uint32_t n_expert = c->expert_count;
    uint32_t expert_used = c->expert_used;
    uint32_t n_latent = c->n_latent;
    uint32_t n_ff_exp = c->n_ff_exp;
    uint32_t n_ff_shared = c->n_ff_shared;

    float *logits = m5cpu_floats((uint64_t)ntok * n_expert);
    float *z = m5cpu_floats((uint64_t)ntok * n_latent);
    for (uint32_t t = 0; t < ntok; t++) {
        m5cpu_matvec_f32(mm, logits + (size_t)t * n_expert, w->moe_gate, shortcut_normed + (size_t)t * n_embd);
        m5cpu_matvec_q8_0(mm, z + (size_t)t * n_latent, w->moe_routed_down, shortcut_normed + (size_t)t * n_embd);
    }

    const float *bias = (const float *)tensor_data(mm->model, w->moe_router_biases);
    const float *routed_norm = (const float *)tensor_data(mm->model, w->moe_routed_norm);
    float *scores = m5cpu_floats(n_expert);
    float *keys = m5cpu_floats(n_expert);
    uint32_t *sel = xcalloc((size_t)expert_used, sizeof(uint32_t));
    float *routed = m5cpu_floats(n_latent);
    float *expert_hidden = m5cpu_floats(n_ff_exp);
    float *expert_out = m5cpu_floats(n_latent);
    float *shared_hidden = m5cpu_floats(n_ff_shared);
    float *shared_out = m5cpu_floats(n_embd);
    float *routed_out = m5cpu_floats(n_embd);

    for (uint32_t t = 0; t < ntok; t++) {
        const float *lt = logits + (size_t)t * n_expert;
        for (uint32_t e = 0; e < n_expert; e++) {
            scores[e] = m5cpu_sigmoid(lt[e]);
            keys[e] = (c->bias_on_logits ? lt[e] : scores[e]) + bias[e];
        }
        for (uint32_t j = 0; j < n_latent; j++) routed[j] = 0.0f;
        uint32_t picked = m5cpu_topk(keys, n_expert, expert_used, sel);
        float total = 0.0f;
        for (uint32_t i = 0; i < picked; i++) total += scores[sel[i]];
        float factor = c->routed_scale / total;
        for (uint32_t i = 0; i < picked; i++) {
            uint32_t e = sel[i];
            float weight = scores[e] * factor;
            m5cpu_matvec_mxfp4_expert(mm, expert_hidden, w->moe_experts_w1, e, z + (size_t)t * n_latent);
            for (uint32_t j = 0; j < n_ff_exp; j++)
                expert_hidden[j] = m5cpu_clamped_relu2(expert_hidden[j], c->clamp_scale);
            m5cpu_matvec_mxfp4_expert(mm, expert_out, w->moe_experts_w2, e, expert_hidden);
            for (uint32_t j = 0; j < n_latent; j++) routed[j] += weight * expert_out[j];
        }
        m5cpu_rmsnorm(routed, routed, routed_norm, n_latent, c->rms_eps);
        m5cpu_matvec_q8_0(mm, routed_out, w->moe_routed_up, routed);
        m5cpu_matvec_q8_0(mm, shared_hidden, w->moe_shared_w1, ffn_input + (size_t)t * n_embd);
        for (uint32_t j = 0; j < n_ff_shared; j++)
            shared_hidden[j] = m5cpu_clamped_relu2(shared_hidden[j], c->clamp_scale);
        m5cpu_matvec_q8_0(mm, shared_out, w->moe_shared_w2, shared_hidden);
        for (uint32_t d = 0; d < n_embd; d++)
            update[(size_t)t * n_embd + d] = routed_out[d] + shared_out[d];
    }

    free(logits);
    free(z);
    free(scores);
    free(keys);
    free(sel);
    free(routed);
    free(expert_hidden);
    free(expert_out);
    free(shared_hidden);
    free(shared_out);
    free(routed_out);
}

static void m5cpu_forward(m5cpu_model *mm, const uint32_t *tokens, uint32_t ntok, float *logits,
                          float *hidden_out)
{
    const m5cpu_cfg *c = &mm->cfg;
    uint32_t n_embd = c->n_embd;
    uint64_t stream_elems = (uint64_t)ntok * M5CPU_STREAMS * n_embd;

    float *h = m5cpu_floats(stream_elems);
    float *read = m5cpu_floats((uint64_t)ntok * n_embd);
    float *xnorm = m5cpu_floats((uint64_t)ntok * n_embd);
    float *update = m5cpu_floats((uint64_t)ntok * n_embd);
    float *ffn_input = m5cpu_floats((uint64_t)ntok * n_embd);
    float *ffn_update = m5cpu_floats((uint64_t)ntok * n_embd);
    float *shortcut = m5cpu_floats((uint64_t)ntok * n_embd);

    uint64_t embd_row_bytes = (uint64_t)(n_embd / 32u) * M5CPU_Q8_BLOCK_BYTES;
    const uint8_t *embd_base = (const uint8_t *)tensor_data(mm->model, mm->token_embd);
    for (uint32_t t = 0; t < ntok; t++) {
        uint32_t tok = tokens[t];
        if (tok >= c->vocab) {
            fprintf(stderr, "mistral5 cpu reference: token %u is outside the vocab %u\n", tok, c->vocab);
            exit(1);
        }
        const uint8_t *row = embd_base + (size_t)tok * embd_row_bytes;
        float *first = h + (size_t)t * M5CPU_STREAMS * n_embd;
        m5cpu_dequant_q8_0(first, row, n_embd);
        memcpy(first + n_embd, first, (size_t)n_embd * sizeof(float));
        memcpy(first + (size_t)2 * n_embd, first, (size_t)n_embd * sizeof(float));
    }

    for (uint32_t b = 0; b < c->n_layer; b++) {
        m5cpu_block *blk = &mm->blocks[b];
        m5cpu_block_weights *bw = &mm->weights[b];

        m5cpu_read_norm(mm, xnorm, h, ntok, bw->attn_read, bw->attn_norm);
        if (blk->mixer == 'M')
            m5cpu_gdp_update(mm, bw, xnorm, ntok, update);
        else
            m5cpu_mqa_update(mm, bw, xnorm, ntok, update);

        if (blk->ffn == 'E')
            m5cpu_read_norm(mm, shortcut, h, ntok, bw->moe_shortcut_read_logit, bw->moe_shortcut_norm);

        m5cpu_wide_write(h, update, ntok, n_embd,
                         (const float *)tensor_data(mm->model, bw->attn_write),
                         (const float *)tensor_data(mm->model, bw->attn_retention), c->max_forget);

        if (blk->ffn != 0) {
            m5cpu_read_norm(mm, ffn_input, h, ntok, bw->ffn_read, bw->ffn_norm);
            if (blk->ffn == '-')
                m5cpu_dense_ffn_update(mm, bw, ffn_input, ntok, ffn_update);
            else
                m5cpu_moe_update(mm, bw, ffn_input, shortcut, ntok, ffn_update);
            m5cpu_wide_write(h, ffn_update, ntok, n_embd,
                             (const float *)tensor_data(mm->model, bw->ffn_write),
                             (const float *)tensor_data(mm->model, bw->ffn_retention), c->max_forget);
        }
    }

    m5cpu_wide_read(read, h, ntok, n_embd,
                    (const float *)tensor_data(mm->model, mm->output_wide_read));
    const float *out_norm = (const float *)tensor_data(mm->model, mm->output_norm);
    for (uint32_t t = 0; t < ntok; t++)
        m5cpu_rmsnorm(read + (size_t)t * n_embd, read + (size_t)t * n_embd,
                      out_norm, n_embd, c->rms_eps);

    uint64_t out_row_bytes = (uint64_t)(n_embd / 32u) * M5CPU_Q8_BLOCK_BYTES;
    const uint8_t *out_base = (const uint8_t *)tensor_data(mm->model, mm->output);
    for (uint32_t t = 0; t < ntok; t++) {
        const float *x = read + (size_t)t * n_embd;
        for (uint32_t v = 0; v < c->vocab; v++)
            logits[(size_t)t * c->vocab + v] = m5cpu_dot_q8_0(out_base + (size_t)v * out_row_bytes, x, n_embd);
    }

    if (hidden_out) memcpy(hidden_out, read, (size_t)ntok * n_embd * sizeof(float));
    free(h);
    free(read);
    free(xnorm);
    free(update);
    free(ffn_input);
    free(ffn_update);
    free(shortcut);
}

static const ds4_tensor *m5cpu_block_tensor(const ds4_model *m, uint32_t b, const char *suffix)
{
    char name[192];
    int32_t n = snprintf(name, sizeof(name), "blk.%u.%s", b, suffix);
    if (n < 0 || (size_t)n >= sizeof(name)) ds4_die("mistral5 cpu reference: tensor name is too long");
    return required_tensor(m, name);
}

static const ds4_tensor *m5cpu_expect(const ds4_tensor *t, uint32_t type, uint32_t ndim,
                                      uint64_t d0, uint64_t d1, uint64_t d2)
{
    tensor_expect_layout(t, type, ndim, d0, d1, d2);
    return t;
}

static const ds4_tensor *m5cpu_q8(const ds4_model *m, uint32_t b, const char *suffix,
                                  uint64_t in, uint64_t out)
{
    return m5cpu_expect(m5cpu_block_tensor(m, b, suffix), DS4_TENSOR_Q8_0, 2, in, out, 0);
}

static const ds4_tensor *m5cpu_f32(const ds4_model *m, uint32_t b, const char *suffix, uint64_t n)
{
    return m5cpu_expect(m5cpu_block_tensor(m, b, suffix), DS4_TENSOR_F32, 1, n, 0, 0);
}

static const ds4_tensor *m5cpu_f32_2d(const ds4_model *m, uint32_t b, const char *suffix,
                                      uint64_t d0, uint64_t d1)
{
    return m5cpu_expect(m5cpu_block_tensor(m, b, suffix), DS4_TENSOR_F32, 2, d0, d1, 0);
}

static const ds4_tensor *m5cpu_logit(const ds4_model *m, uint32_t b, const char *suffix)
{
    return m5cpu_expect(m5cpu_block_tensor(m, b, suffix), DS4_TENSOR_F32, 1, M5CPU_STREAMS, 0, 0);
}

static void m5cpu_load_config(m5cpu_model *mm, const ds4_model *m)
{
    m5cpu_cfg *c = &mm->cfg;
    c->n_layer = required_u32(m, "mistral5.block_count");
    c->n_embd = required_u32(m, "mistral5.embedding_length");
    c->n_ff = required_u32(m, "mistral5.feed_forward_length");
    c->expert_count = required_u32(m, "mistral5.expert_count");
    c->expert_used = required_u32(m, "mistral5.expert_used_count");
    c->n_ff_exp = required_u32(m, "mistral5.expert_feed_forward_length");
    c->n_ff_shared = required_u32(m, "mistral5.expert_shared_feed_forward_length");
    c->n_latent = required_u32(m, "mistral5.expert_latent_dim");
    c->routed_scale = required_f32(m, "mistral5.expert_weights_scale");
    c->clamp_scale = required_f32(m, "mistral5.activation_tanh_clamp_scale");
    c->head_count = required_u32(m, "mistral5.attention.head_count");
    c->head_count_kv = required_u32(m, "mistral5.attention.head_count_kv");
    c->key_length = required_u32(m, "mistral5.attention.key_length");
    c->value_length = required_u32(m, "mistral5.attention.value_length");
    c->rms_eps = required_f32(m, "mistral5.attention.layer_norm_rms_epsilon");
    c->idx_heads = required_u32(m, "mistral5.attention.indexer.head_count");
    c->idx_length = required_u32(m, "mistral5.attention.indexer.key_length");
    c->idx_topk = required_u32(m, "mistral5.attention.indexer.top_k");
    c->idx_eps = required_f32(m, "mistral5.attention.indexer.norm_eps");
    c->gdp_qk_heads = required_u32(m, "mistral5.gdp.n_qk_heads");
    c->gdp_v_heads = required_u32(m, "mistral5.gdp.n_v_heads");
    c->gdp_qk_dim = required_u32(m, "mistral5.gdp.qk_head_dim");
    c->gdp_v_dim = required_u32(m, "mistral5.gdp.v_head_dim");
    c->gdp_conv = required_u32(m, "mistral5.gdp.conv_kernel");
    c->gdp_house = required_u32(m, "mistral5.gdp.num_householder");
    c->n_streams = required_u32(m, "mistral5.residual.count");
    c->max_forget = required_f32(m, "mistral5.residual.max_forget");

    ds4_str space = {0};
    if (!model_get_string(m, "mistral5.expert_router_bias_space", &space)) {
        fprintf(stderr, "mistral5 cpu reference: missing mistral5.expert_router_bias_space\n");
        exit(1);
    }
    if (ds4_streq(space, "score")) c->bias_on_logits = false;
    else if (ds4_streq(space, "logit")) c->bias_on_logits = true;
    else {
        fprintf(stderr, "mistral5 cpu reference: unsupported router bias space\n");
        exit(1);
    }

    if (model_get_f32_compat(m, "mistral5.gdp.decay_lower_bound", &c->decay_lower))
        c->has_decay_lower = true;

    bool wide_embedding = false;
    if (model_get_bool(m, "mistral5.residual.wide_embedding", &wide_embedding) && wide_embedding) {
        fprintf(stderr, "mistral5 cpu reference: wide_embedding is not supported\n");
        exit(1);
    }
    bool shortcut_pos1 = true;
    if (model_get_bool(m, "mistral5.expert_shortcut_moe_pos1", &shortcut_pos1) && !shortcut_pos1) {
        fprintf(stderr, "mistral5 cpu reference: shortcut_moe_pos1 is required\n");
        exit(1);
    }

    if (c->n_streams != M5CPU_STREAMS) {
        fprintf(stderr, "mistral5 cpu reference: expected three residual streams\n");
        exit(1);
    }
    if (c->head_count_kv != 1u) {
        fprintf(stderr, "mistral5 cpu reference: sparse MQA expects a single KV head\n");
        exit(1);
    }
    if (c->gdp_qk_heads != c->gdp_v_heads) {
        fprintf(stderr, "mistral5 cpu reference: GDP expects one value head per QK head\n");
        exit(1);
    }
    if (c->gdp_conv == 0u || c->gdp_house == 0u || c->expert_used == 0u || c->idx_topk == 0u) {
        fprintf(stderr, "mistral5 cpu reference: unsupported zero-sized dimension\n");
        exit(1);
    }
}

static void m5cpu_parse_pattern(m5cpu_model *mm, ds4_str pattern)
{
    uint32_t n = 0;
    for (uint64_t i = 0; i < pattern.len; i++) {
        char ch = pattern.ptr[i];
        if (ch == 'M' || ch == '*') {
            if (n >= mm->cfg.n_layer) ds4_die("mistral5 cpu reference: layer pattern has too many mixers");
            mm->blocks[n].mixer = ch;
            mm->blocks[n].ffn = 0;
            n++;
        } else if (ch == '-' || ch == 'E') {
            if (n == 0 || mm->blocks[n - 1].ffn != 0)
                ds4_die("mistral5 cpu reference: layer pattern has a stray FFN");
            mm->blocks[n - 1].ffn = ch;
        } else {
            ds4_die("mistral5 cpu reference: layer pattern has an unknown symbol");
        }
    }
    if (n != mm->cfg.n_layer) ds4_die("mistral5 cpu reference: layer pattern mixer count does not match block_count");
}

static void m5cpu_bind_block(m5cpu_model *mm, uint32_t b, m5cpu_block_weights *w)
{
    const ds4_model *m = mm->model;
    const m5cpu_cfg *c = &mm->cfg;
    m5cpu_block *blk = &mm->blocks[b];
    uint32_t n_embd = c->n_embd;

    w->attn_norm = m5cpu_f32(m, b, "attn_norm.weight", n_embd);
    w->attn_read = m5cpu_logit(m, b, "attn_wide.read_logit");
    w->attn_write = m5cpu_logit(m, b, "attn_wide.write_logit");
    w->attn_retention = m5cpu_logit(m, b, "attn_wide.retention_logit");

    if (blk->ffn != 0) {
        w->ffn_norm = m5cpu_f32(m, b, "ffn_norm.weight", n_embd);
        w->ffn_read = m5cpu_logit(m, b, "ffn_wide.read_logit");
        w->ffn_write = m5cpu_logit(m, b, "ffn_wide.write_logit");
        w->ffn_retention = m5cpu_logit(m, b, "ffn_wide.retention_logit");
    }

    if (blk->mixer == 'M') {
        uint32_t q_dim = c->gdp_qk_heads * c->gdp_qk_dim;
        uint32_t k_dim = c->gdp_qk_heads * c->gdp_house * c->gdp_qk_dim;
        uint32_t v_dim = c->gdp_v_heads * c->gdp_house * c->gdp_v_dim;
        uint32_t o_dim = c->gdp_v_heads * c->gdp_v_dim;
        w->gdp_wq = m5cpu_q8(m, b, "gdp_wq.weight", n_embd, q_dim);
        w->gdp_wk = m5cpu_q8(m, b, "gdp_wk.weight", n_embd, k_dim);
        w->gdp_wv = m5cpu_q8(m, b, "gdp_wv.weight", n_embd, v_dim);
        w->gdp_w_beta = m5cpu_q8(m, b, "gdp_w_beta.weight", n_embd, c->gdp_v_heads * c->gdp_house);
        w->gdp_w_decay = m5cpu_q8(m, b, "gdp_w_decay.weight", n_embd, c->gdp_v_heads);
        w->gdp_wo_gate = m5cpu_q8(m, b, "gdp_wo_gate.weight", n_embd, o_dim);
        w->gdp_wo = m5cpu_q8(m, b, "gdp_wo.weight", o_dim, n_embd);
        w->gdp_q_conv = m5cpu_f32_2d(m, b, "gdp_q_conv.weight", c->gdp_conv, q_dim);
        w->gdp_k_conv = m5cpu_f32_2d(m, b, "gdp_k_conv.weight", c->gdp_conv, k_dim);
        w->gdp_v_conv = m5cpu_f32_2d(m, b, "gdp_v_conv.weight", c->gdp_conv, v_dim);
        w->gdp_a_log = m5cpu_f32(m, b, "gdp_a_log", c->gdp_v_heads);
        w->gdp_dt_bias = m5cpu_f32(m, b, "gdp_dt_bias", c->gdp_v_heads);
        w->gdp_o_norm = m5cpu_f32(m, b, "gdp_o_norm.weight", o_dim);
    } else {
        w->attn_wq = m5cpu_q8(m, b, "attn_wq.weight", n_embd, c->head_count * c->key_length);
        w->attn_wk = m5cpu_q8(m, b, "attn_wk.weight", n_embd, c->head_count_kv * c->key_length);
        w->attn_wv = m5cpu_q8(m, b, "attn_wv.weight", n_embd, c->head_count_kv * c->value_length);
        w->attn_wo = m5cpu_q8(m, b, "attn_wo.weight", c->head_count * c->value_length, n_embd);
        w->idx_wq_b = m5cpu_q8(m, b, "indexer.wq_b.weight", n_embd, c->idx_heads * c->idx_length);
        w->idx_wk = m5cpu_q8(m, b, "indexer.wk.weight", n_embd, c->idx_length);
        w->idx_weights_proj = m5cpu_q8(m, b, "indexer.weights_proj.weight", n_embd, c->idx_heads);
        w->idx_q_norm = m5cpu_f32(m, b, "indexer.q_input_norm.weight", n_embd);
        w->idx_q_norm_b = m5cpu_f32(m, b, "indexer.q_input_norm.bias", n_embd);
        w->idx_k_norm = m5cpu_f32(m, b, "indexer.k_norm.weight", c->idx_length);
        w->idx_k_norm_b = m5cpu_f32(m, b, "indexer.k_norm.bias", c->idx_length);
    }

    if (blk->ffn == '-') {
        w->ffn_w1 = m5cpu_q8(m, b, "ffn_w1.weight", n_embd, c->n_ff);
        w->ffn_w2 = m5cpu_q8(m, b, "ffn_w2.weight", c->n_ff, n_embd);
    } else if (blk->ffn == 'E') {
        w->moe_gate = m5cpu_f32_2d(m, b, "moe_gate.weight", n_embd, c->expert_count);
        w->moe_router_biases = m5cpu_f32(m, b, "moe_router_biases", c->expert_count);
        w->moe_routed_down = m5cpu_q8(m, b, "moe_routed_down.weight", n_embd, c->n_latent);
        w->moe_routed_up = m5cpu_q8(m, b, "moe_routed_up.weight", c->n_latent, n_embd);
        w->moe_routed_norm = m5cpu_f32(m, b, "moe_routed_norm.weight", c->n_latent);
        w->moe_shortcut_norm = m5cpu_f32(m, b, "moe_shortcut_norm.weight", n_embd);
        w->moe_shortcut_read_logit = m5cpu_logit(m, b, "moe_shortcut_read_logit");
        w->moe_shared_w1 = m5cpu_q8(m, b, "moe_shared_w1.weight", n_embd, c->n_ff_shared);
        w->moe_shared_w2 = m5cpu_q8(m, b, "moe_shared_w2.weight", c->n_ff_shared, n_embd);
        w->moe_experts_w1 = m5cpu_expect(m5cpu_block_tensor(m, b, "moe_experts.w1.weight"),
                                         DS4_TENSOR_MXFP4, 3, c->n_latent, c->n_ff_exp, c->expert_count);
        w->moe_experts_w2 = m5cpu_expect(m5cpu_block_tensor(m, b, "moe_experts.w2.weight"),
                                         DS4_TENSOR_MXFP4, 3, c->n_ff_exp, c->n_latent, c->expert_count);
    }
}

static void m5cpu_bind_mtp_block(m5cpu_model *mm, uint32_t b, m5cpu_block_weights *w)
{
    const ds4_model *m = mm->model;
    const m5cpu_cfg *c = &mm->cfg;
    const uint32_t n_embd = c->n_embd;
    w->attn_norm = m5cpu_f32(m, b, "attn_norm.weight", n_embd);
    w->attn_wq = m5cpu_q8(m, b, "attn_wq.weight", n_embd, c->head_count * c->key_length);
    w->attn_wk = m5cpu_q8(m, b, "attn_wk.weight", n_embd, c->head_count_kv * c->key_length);
    w->attn_wv = m5cpu_q8(m, b, "attn_wv.weight", n_embd, c->head_count_kv * c->value_length);
    w->attn_wo = m5cpu_q8(m, b, "attn_wo.weight", c->head_count * c->value_length, n_embd);
    w->idx_wq_b = m5cpu_q8(m, b, "indexer.wq_b.weight", n_embd, c->idx_heads * c->idx_length);
    w->idx_wk = m5cpu_q8(m, b, "indexer.wk.weight", n_embd, c->idx_length);
    w->idx_weights_proj = m5cpu_q8(m, b, "indexer.weights_proj.weight", n_embd, c->idx_heads);
    w->idx_q_norm = m5cpu_f32(m, b, "indexer.q_input_norm.weight", n_embd);
    w->idx_q_norm_b = m5cpu_f32(m, b, "indexer.q_input_norm.bias", n_embd);
    w->idx_k_norm = m5cpu_f32(m, b, "indexer.k_norm.weight", c->idx_length);
    w->idx_k_norm_b = m5cpu_f32(m, b, "indexer.k_norm.bias", c->idx_length);
    w->ffn_norm = m5cpu_f32(m, b, "ffn_norm.weight", n_embd);
    w->moe_gate = m5cpu_f32_2d(m, b, "moe_gate.weight", n_embd, c->expert_count);
    w->moe_router_biases = m5cpu_f32(m, b, "moe_router_biases", c->expert_count);
    w->moe_routed_down = m5cpu_q8(m, b, "moe_routed_down.weight", n_embd, c->n_latent);
    w->moe_routed_up = m5cpu_q8(m, b, "moe_routed_up.weight", c->n_latent, n_embd);
    w->moe_routed_norm = m5cpu_f32(m, b, "moe_routed_norm.weight", c->n_latent);
    w->moe_shortcut_norm = m5cpu_f32(m, b, "moe_shortcut_norm.weight", n_embd);
    w->moe_shared_w1 = m5cpu_q8(m, b, "moe_shared_w1.weight", n_embd, c->n_ff_shared);
    w->moe_shared_w2 = m5cpu_q8(m, b, "moe_shared_w2.weight", c->n_ff_shared, n_embd);
    w->moe_experts_w1 = m5cpu_expect(m5cpu_block_tensor(m, b, "moe_experts.w1.weight"),
                                     DS4_TENSOR_MXFP4, 3, c->n_latent, c->n_ff_exp, c->expert_count);
    w->moe_experts_w2 = m5cpu_expect(m5cpu_block_tensor(m, b, "moe_experts.w2.weight"),
                                     DS4_TENSOR_MXFP4, 3, c->n_ff_exp, c->n_latent, c->expert_count);
}

static void m5cpu_mtp_forward(m5cpu_model *mm, const uint32_t *tokens, uint32_t ntok,
                              const float *hidden, uint32_t next_token, float *logits)
{
    const m5cpu_cfg *c = &mm->cfg;
    const uint32_t E = c->n_embd;
    const uint32_t b = c->n_layer;
    const m5cpu_block_weights *bw = &mm->weights[b];
    float *e = m5cpu_floats((uint64_t)ntok * E);
    float *h = m5cpu_floats((uint64_t)ntok * E);
    float *cat = m5cpu_floats((uint64_t)ntok * 2u * E);
    float *x = m5cpu_floats((uint64_t)ntok * E);
    float *n1 = m5cpu_floats((uint64_t)ntok * E);
    float *attn = m5cpu_floats((uint64_t)ntok * E);
    float *r1 = m5cpu_floats((uint64_t)ntok * E);
    float *n2 = m5cpu_floats((uint64_t)ntok * E);
    float *sc = m5cpu_floats((uint64_t)ntok * E);
    float *ffn = m5cpu_floats((uint64_t)ntok * E);
    const float *enorm = (const float *)tensor_data(mm->model, mm->mtp_enorm);
    const float *hnorm = (const float *)tensor_data(mm->model, mm->mtp_hnorm);
    const float *onorm = (const float *)tensor_data(mm->model, mm->mtp_norm);
    for (uint32_t t = 0; t < ntok; t++) {
        const uint32_t dtok = t + 1u < ntok ? tokens[t + 1u] : next_token;
        const uint8_t *emb = (const uint8_t *)tensor_data(mm->model, mm->token_embd) +
            (size_t)dtok * (size_t)(E / 32u) * M5CPU_Q8_BLOCK_BYTES;
        m5cpu_dequant_q8_0(e + (size_t)t * E, emb, E);
        memcpy(h + (size_t)t * E, hidden + (size_t)t * E, E * sizeof(float));
        m5cpu_rmsnorm(e + (size_t)t * E, e + (size_t)t * E, enorm, E, c->rms_eps);
        m5cpu_rmsnorm(h + (size_t)t * E, h + (size_t)t * E, hnorm, E, c->rms_eps);
        memcpy(cat + (size_t)t * 2u * E, e + (size_t)t * E, E * sizeof(float));
        memcpy(cat + (size_t)t * 2u * E + E, h + (size_t)t * E, E * sizeof(float));
        m5cpu_matvec_q8_0(mm, x + (size_t)t * E, mm->mtp_eh_proj, cat + (size_t)t * 2u * E);
    }
    for (uint32_t t = 0; t < ntok; t++) {
        m5cpu_rmsnorm(n1 + (size_t)t * E, x + (size_t)t * E,
                      (const float *)tensor_data(mm->model, bw->attn_norm), E, c->rms_eps);
    }
    m5cpu_mqa_update(mm, bw, n1, ntok, attn);
    for (uint32_t i = 0; i < (size_t)ntok * E; i++) r1[i] = x[i] + attn[i];
    for (uint32_t t = 0; t < ntok; t++) {
        m5cpu_rmsnorm(n2 + (size_t)t * E, r1 + (size_t)t * E,
                      (const float *)tensor_data(mm->model, bw->ffn_norm), E, c->rms_eps);
        m5cpu_rmsnorm(sc + (size_t)t * E, x + (size_t)t * E,
                      (const float *)tensor_data(mm->model, bw->moe_shortcut_norm), E, c->rms_eps);
    }
    m5cpu_moe_update(mm, bw, n2, sc, ntok, ffn);
    for (uint32_t i = 0; i < (size_t)ntok * E; i++) r1[i] += ffn[i];
    for (uint32_t t = 0; t < ntok; t++) {
        m5cpu_rmsnorm(r1 + (size_t)t * E, r1 + (size_t)t * E, onorm, E, c->rms_eps);
        for (uint32_t v = 0; v < c->vocab; v++)
            logits[(size_t)t * c->vocab + v] = m5cpu_dot_q8_0(
                (const uint8_t *)tensor_data(mm->model, mm->output) +
                    (size_t)v * (size_t)(E / 32u) * M5CPU_Q8_BLOCK_BYTES,
                r1 + (size_t)t * E, E);
    }
    free(e); free(h); free(cat); free(x); free(n1); free(attn);
    free(r1); free(n2); free(sc); free(ffn);
}

static void m5cpu_bind_model(m5cpu_model *mm, const char *path)
{
    memset(mm, 0, sizeof(*mm));
    ds4_model *m = xcalloc(1, sizeof(ds4_model));
    mm->model = m;
    model_open(m, path, false, false);
    m5cpu_load_config(mm, m);

    mm->mtp_layers = required_u32(m, "mistral5.mtp.layers");
    mm->blocks = xcalloc(mm->cfg.n_layer + mm->mtp_layers, sizeof(m5cpu_block));
    mm->weights = xcalloc(mm->cfg.n_layer + mm->mtp_layers, sizeof(m5cpu_block_weights));

    ds4_str pattern = {0};
    if (!model_get_string(m, "mistral5.layer_pattern", &pattern))
        ds4_die("mistral5 cpu reference: missing mistral5.layer_pattern");
    m5cpu_parse_pattern(mm, pattern);

    mm->token_embd = required_tensor(m, "token_embd.weight");
    tensor_expect_layout(mm->token_embd, DS4_TENSOR_Q8_0, 2, mm->cfg.n_embd, mm->token_embd->dim[1], 0);
    mm->cfg.vocab = (uint32_t)mm->token_embd->dim[1];
    mm->output = m5cpu_expect(required_tensor(m, "output.weight"), DS4_TENSOR_Q8_0, 2,
                              mm->cfg.n_embd, mm->cfg.vocab, 0);
    mm->output_norm = m5cpu_expect(required_tensor(m, "output_norm.weight"), DS4_TENSOR_F32, 1,
                                   mm->cfg.n_embd, 0, 0);
    mm->output_wide_read = m5cpu_expect(required_tensor(m, "output_wide.read_logit"), DS4_TENSOR_F32, 1,
                                        M5CPU_STREAMS, 0, 0);

    for (uint32_t b = 0; b < mm->cfg.n_layer; b++)
        m5cpu_bind_block(mm, b, &mm->weights[b]);
    for (uint32_t m = 0; m < mm->mtp_layers; m++) {
        const uint32_t b = mm->cfg.n_layer + m;
        mm->blocks[b].mixer = '*';
        mm->blocks[b].ffn = 'E';
        m5cpu_bind_mtp_block(mm, b, &mm->weights[b]);
    }
    if (mm->mtp_layers) {
        mm->mtp_enorm = m5cpu_expect(required_tensor(m, "mtp.enorm.weight"), DS4_TENSOR_F32, 1,
                                     mm->cfg.n_embd, 0, 0);
        mm->mtp_hnorm = m5cpu_expect(required_tensor(m, "mtp.hnorm.weight"), DS4_TENSOR_F32, 1,
                                     mm->cfg.n_embd, 0, 0);
        mm->mtp_norm = m5cpu_expect(required_tensor(m, "mtp.norm.weight"), DS4_TENSOR_F32, 1,
                                    mm->cfg.n_embd, 0, 0);
        mm->mtp_eh_proj = m5cpu_expect(required_tensor(m, "mtp.eh_proj.weight"), DS4_TENSOR_Q8_0, 2,
                                       2u * mm->cfg.n_embd, mm->cfg.n_embd, 0);
    }
}

static void m5cpu_free_model(m5cpu_model *mm)
{
    free(mm->blocks);
    free(mm->weights);
    if (mm->model) {
        close(mm->model->fd);
        munmap((void *)mm->model->map, (size_t)mm->model->size);
        free((void *)mm->model);
    }
}

static bool m5cpu_near(float a, float b, float tol)
{
    return fabsf(a - b) <= tol * (1.0f + fabsf(b));
}

static int32_t m5cpu_selftest(void)
{
    uint8_t q8[2u * M5CPU_Q8_BLOCK_BYTES];
    memset(q8, 0, sizeof(q8));
    uint16_t half = 0x3800u;
    memcpy(q8, &half, sizeof(half));
    for (uint32_t i = 0; i < 32u; i++) q8[2u + i] = (uint8_t)(int8_t)((int32_t)(i % 9u) - 4);
    half = 0x3c00u;
    memcpy(q8 + M5CPU_Q8_BLOCK_BYTES, &half, sizeof(half));
    for (uint32_t i = 0; i < 32u; i++)
        q8[M5CPU_Q8_BLOCK_BYTES + 2u + i] = (uint8_t)(int8_t)((int32_t)i - 16);

    float dq[64];
    m5cpu_dequant_q8_0(dq, q8, 64u);
    for (uint32_t i = 0; i < 32u; i++) {
        float want = 0.5f * (float)((int32_t)(i % 9u) - 4);
        if (!m5cpu_near(dq[i], want, 1e-6f)) return 1;
        float want2 = (float)((int32_t)i - 16);
        if (!m5cpu_near(dq[32u + i], want2, 1e-6f)) return 2;
    }

    float x[64];
    for (uint32_t i = 0; i < 64u; i++) x[i] = (float)((int32_t)((i * 7u) % 11u) - 5) * 0.25f;
    double want_dot = 0.0;
    for (uint32_t i = 0; i < 64u; i++) want_dot += (double)dq[i] * (double)x[i];
    float got_dot = m5cpu_dot_q8_0(q8, x, 64u);
    if (!m5cpu_near(got_dot, (float)want_dot, 2e-5f)) return 3;

    uint8_t mxf[3u * M5CPU_MXFP4_BLOCK_BYTES];
    memset(mxf, 0, sizeof(mxf));
    mxf[0] = 127u;
    for (uint32_t i = 0; i < 16u; i++) mxf[1u + i] = (uint8_t)((i % 16u) | (((i + 5u) % 16u) << 4));
    mxf[17] = 125u;
    for (uint32_t i = 0; i < 16u; i++) mxf[18u + i] = (uint8_t)(((i + 3u) % 16u) | (((i + 9u) % 16u) << 4));
    mxf[34] = 0u;
    for (uint32_t i = 0; i < 16u; i++) mxf[35u + i] = (uint8_t)((i % 16u) | (((15u - i) % 16u) << 4));

    float mdq[96];
    m5cpu_dequant_mxfp4(mdq, mxf, 96u);
    for (uint32_t i = 0; i < 16u; i++) {
        if (!m5cpu_near(mdq[i], ds4_mxfp4_values[i % 16u], 1e-6f)) return 4;
        if (!m5cpu_near(mdq[16u + i], ds4_mxfp4_values[(i + 5u) % 16u], 1e-6f)) return 5;
        if (!m5cpu_near(mdq[32u + i], 0.25f * ds4_mxfp4_values[(i + 3u) % 16u], 1e-6f)) return 6;
        if (!m5cpu_near(mdq[48u + i], 0.25f * ds4_mxfp4_values[(i + 9u) % 16u], 1e-6f)) return 7;
        if (!m5cpu_near(mdq[64u + i], ds4_e8m0_to_f32(0u) * ds4_mxfp4_values[i % 16u], 1e-6f)) return 8;
        if (!m5cpu_near(mdq[80u + i], ds4_e8m0_to_f32(0u) * ds4_mxfp4_values[(15u - i) % 16u], 1e-6f)) return 9;
    }

    float mx[96];
    for (uint32_t i = 0; i < 96u; i++) mx[i] = (float)((int32_t)((i * 5u) % 13u) - 6) * 0.125f;
    double want_mx = 0.0;
    for (uint32_t i = 0; i < 96u; i++) want_mx += (double)mdq[i] * (double)mx[i];
    float got_mx = m5cpu_dot_mxfp4(mxf, mx, 96u);
    if (!m5cpu_near(got_mx, (float)want_mx, 2e-5f)) return 10;

    float keys[5] = {1.0f, 3.0f, 3.0f, 2.0f, 0.5f};
    uint32_t sel[3];
    uint32_t n = m5cpu_topk(keys, 5u, 3u, sel);
    if (n != 3u) return 11;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (sel[i] == 1u || sel[i] == 2u || sel[i] == 3u) seen++;
    }
    if (seen != 3u) return 12;

    float conv_x[10];
    for (uint32_t i = 0; i < 10u; i++) conv_x[i] = (float)i + 1.0f;
    float conv_w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float conv_out[6];
    for (uint32_t t = 0; t < 6u; t++) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < 4u; j++) {
            int32_t src = (int32_t)t - 3 + (int32_t)j;
            if (src >= 0) acc += conv_w[j] * conv_x[(size_t)src];
        }
        conv_out[t] = m5cpu_silu(acc);
    }
    m5cpu_conv_silu(conv_w, conv_x, 6u, 1u, 4u);
    for (uint32_t i = 0; i < 6u; i++) {
        if (!m5cpu_near(conv_x[i], conv_out[i], 1e-6f)) return 13;
    }

    return 0;
}

static int32_t m5cpu_parse_tokens(const char *text, uint32_t **out_tokens)
{
    uint32_t cap = 4u;
    uint32_t len = 0;
    uint32_t *tokens = xcalloc(cap, sizeof(uint32_t));
    const char *p = text;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p || v > UINT32_MAX) {
            free(tokens);
            return 0;
        }
        if (len == cap) {
            cap *= 2u;
            tokens = xrealloc(tokens, (size_t)cap * sizeof(uint32_t));
        }
        tokens[len++] = (uint32_t)v;
        p = end;
    }
    if (len == 0u) {
        free(tokens);
        return 0;
    }
    *out_tokens = tokens;
    return (int32_t)len;
}

static double m5cpu_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void m5cpu_print_top(const float *logits, uint32_t vocab, uint32_t count)
{
    uint32_t *top = xcalloc(count, sizeof(uint32_t));
    float *topv = xcalloc(count, sizeof(float));
    uint32_t filled = 0;
    for (uint32_t v = 0; v < vocab; v++) {
        float score = logits[v];
        if (filled < count) {
            uint32_t at = filled++;
            while (at > 0 && topv[at - 1] < score) {
                topv[at] = topv[at - 1];
                top[at] = top[at - 1];
                at--;
            }
            topv[at] = score;
            top[at] = v;
        } else if (score > topv[count - 1]) {
            uint32_t at = count - 1;
            while (at > 0 && topv[at - 1] < score) {
                topv[at] = topv[at - 1];
                top[at] = top[at - 1];
                at--;
            }
            topv[at] = score;
            top[at] = v;
        }
    }
    for (uint32_t i = 0; i < filled; i++) printf("top %u %u %.8f\n", i + 1u, top[i], topv[i]);
    free(top);
    free(topv);
}

static void m5cpu_usage(const char *argv0)
{
    fprintf(stderr, "usage: %s --selftest\n", argv0);
    fprintf(stderr, "       DS4_TEST_MODEL=model.gguf DS4_MISTRAL5_TOKENS=1,2,3 %s [--tokens 1,2,3]\n", argv0);
    fprintf(stderr, "       %s --model model.gguf --tokens 1,2,3 [--dump-logits path] [--top N]\n", argv0);
}

int main(int argc, char **argv)
{
    const char *model_path = getenv("DS4_TEST_MODEL");
    const char *token_text = getenv("DS4_MISTRAL5_TOKENS");
    const char *dump_path = NULL;
    uint32_t top_n = 5u;
    bool selftest = false;

    for (int32_t i = 1; i < (int32_t)argc; i++) {
        if (strcmp(argv[i], "--selftest") == 0) {
            selftest = true;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < (int32_t)argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < (int32_t)argc) {
            token_text = argv[++i];
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < (int32_t)argc) {
            dump_path = argv[++i];
        } else if (strcmp(argv[i], "--top") == 0 && i + 1 < (int32_t)argc) {
            int32_t v = atoi(argv[++i]);
            if (v > 0) top_n = (uint32_t)v;
        } else {
            m5cpu_usage(argv[0]);
            return 2;
        }
    }

    if (selftest) {
        int32_t rc = m5cpu_selftest();
        if (rc != 0) {
            fprintf(stderr, "mistral5 cpu selftest: FAIL at check %d\n", rc);
            return 1;
        }
        printf("mistral5 cpu selftest: PASS\n");
        return 0;
    }
    if (!model_path || !token_text) {
        m5cpu_usage(argv[0]);
        return 2;
    }
    uint32_t *tokens = NULL;
    int32_t ntok = m5cpu_parse_tokens(token_text, &tokens);
    if (ntok <= 0) {
        fprintf(stderr, "mistral5 cpu reference: --tokens must be a comma-separated token list\n");
        return 2;
    }

    m5cpu_model mm;
    double load_start = m5cpu_now();
    m5cpu_bind_model(&mm, model_path);
    double load_end = m5cpu_now();
    float *logits = m5cpu_floats((uint64_t)ntok * mm.cfg.vocab);
    float *hidden = m5cpu_floats((uint64_t)ntok * mm.cfg.n_embd);
    double run_start = m5cpu_now();
    m5cpu_forward(&mm, tokens, (uint32_t)ntok, logits, hidden);
    double run_end = m5cpu_now();

    printf("model %s\n", model_path);
    printf("blocks %u embd %u vocab %u\n", mm.cfg.n_layer, mm.cfg.n_embd, mm.cfg.vocab);
    printf("tokens");
    for (int32_t i = 0; i < ntok; i++) printf(" %u", tokens[i]);
    printf("\n");
    printf("load_seconds %.3f\n", load_end - load_start);
    printf("forward_seconds %.3f\n", run_end - run_start);
    for (int32_t t = 0; t < ntok; t++) {
        const float *row = logits + (size_t)t * mm.cfg.vocab;
        uint32_t argmax = 0;
        for (uint32_t v = 1; v < mm.cfg.vocab; v++)
            if (row[v] > row[argmax]) argmax = v;
        printf("position %d argmax %u logit %.8f\n", t, argmax, row[argmax]);
        uint32_t show = top_n < mm.cfg.vocab ? top_n : mm.cfg.vocab;
        m5cpu_print_top(row, mm.cfg.vocab, show);
    }
    if (mm.mtp_layers) {
        float *ml = m5cpu_floats((uint64_t)ntok * mm.cfg.vocab);
        uint32_t next_token = 0;
        for (uint32_t v = 1; v < mm.cfg.vocab; v++)
            if (logits[(size_t)(ntok - 1) * mm.cfg.vocab + v] >
                logits[(size_t)(ntok - 1) * mm.cfg.vocab + next_token]) next_token = v;
        m5cpu_mtp_forward(&mm, tokens, (uint32_t)ntok, hidden, next_token, ml);
        for (int32_t t = 0; t < ntok; t++) {
            const float *row = ml + (size_t)t * mm.cfg.vocab;
            uint32_t argmax = 0;
            for (uint32_t v = 1; v < mm.cfg.vocab; v++) if (row[v] > row[argmax]) argmax = v;
            printf("mtp position %d argmax %u logit %.8f\n", t, argmax, row[argmax]);
        }
        free(ml);
    }
    if (dump_path) {
        FILE *fp = fopen(dump_path, "wb");
        if (!fp) {
            fprintf(stderr, "mistral5 cpu reference: cannot write %s\n", dump_path);
            return 1;
        }
        size_t n = (size_t)ntok * mm.cfg.vocab;
        if (fwrite(logits, sizeof(float), n, fp) != n) {
            fprintf(stderr, "mistral5 cpu reference: short logits write\n");
            fclose(fp);
            return 1;
        }
        fclose(fp);
    }

    free(logits);
    free(tokens);
    m5cpu_free_model(&mm);
    return 0;
}
