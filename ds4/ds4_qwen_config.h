#ifndef DS4_QWEN_CONFIG_H
#define DS4_QWEN_CONFIG_H

#include <stdbool.h>
#include <stdint.h>
#include <math.h>

#define QW_CFG_MAX_LAYERS 64u

typedef struct {
    uint32_t layers;
    uint32_t hidden;
    uint32_t vocab;
    uint32_t ffn;
    uint32_t attn_heads;
    uint32_t attn_kv_heads;
    uint32_t attn_head_dim;
    uint32_t rope_dim;
    uint32_t gdn_heads;
    uint32_t gdn_head_dim;
    uint32_t conv_width;
    uint32_t eos;
    uint32_t context_length;

    uint32_t attn_proj;
    uint32_t attn_qg;
    uint32_t attn_kv;
    uint32_t gdn_proj;
    uint32_t gdn_qkv;
} ds4_qwen_config;

static inline int ds4_qwen_config_derive(ds4_qwen_config *c) {
    if (!c || c->layers == 0u || c->layers > QW_CFG_MAX_LAYERS ||
        c->hidden == 0u || c->vocab == 0u || c->ffn == 0u ||
        c->attn_heads == 0u || c->attn_kv_heads == 0u ||
        c->attn_head_dim == 0u || c->gdn_heads == 0u ||
        c->gdn_head_dim == 0u || c->conv_width < 2u) return 0;
    if ((c->rope_dim & 1u) || c->rope_dim > c->attn_head_dim) return 0;
    if ((c->attn_head_dim % 64u) != 0u) return 0;
    c->attn_proj = c->attn_heads * c->attn_head_dim;
    c->attn_qg   = c->attn_proj * 2u;
    c->attn_kv   = c->attn_kv_heads * c->attn_head_dim;
    c->gdn_proj  = c->gdn_heads * c->gdn_head_dim;
    c->gdn_qkv   = c->gdn_proj * 3u;
    if ((c->attn_proj & 31u) || (c->attn_kv & 31u) ||
        (c->gdn_proj & 31u) || (c->ffn & 31u)) return 0;
    if ((c->attn_heads % c->attn_kv_heads) != 0u) return 0;
    if (c->vocab < 256u || c->vocab > 3000000u) return 0;
    return 1;
}

#define QW_CFG_MAX_ROPE_PAIRS 32u

static inline bool ds4_qwen_yarn_enabled(uint32_t native_ctx, float base_f,
                                         double factor) {
    return factor > 1.0 && native_ctx > 0 && (double)base_f > 1.0;
}

static inline double ds4_qwen_yarn_factor_for_limit(uint32_t native_ctx,
                                                    uint32_t limit) {
    if (native_ctx == 0u || limit <= native_ctx) return 1.0;
    return (double)((limit + native_ctx - 1u) / native_ctx);
}

static inline float ds4_qwen_yarn_freq_table(
        uint32_t rope_dim, float base_f, uint32_t native_ctx, double factor,
        float freq[QW_CFG_MAX_ROPE_PAIRS]) {
    const uint32_t half = rope_dim / 2u;
    const double base = (double)base_f;
    const bool yarn = ds4_qwen_yarn_enabled(native_ctx, base_f, factor);
    double low = 0.0, high = 0.0;
    if (yarn) {
        low = fmax(0.0, floor((double)rope_dim *
              log((double)native_ctx / (32.0 * 2.0 * M_PI)) / (2.0 * log(base))));
        high = fmin((double)rope_dim - 1.0, ceil((double)rope_dim *
               log((double)native_ctx / (2.0 * M_PI)) / (2.0 * log(base))));
        if (high == low) high += 0.001;
    }
    for (uint32_t i = 0; i < QW_CFG_MAX_ROPE_PAIRS; i++) {
        double f = i < half ? pow(base, -2.0 * (double)i / (double)rope_dim) : 0.0;
        if (yarn && i < half) {
            const double extrap =
                1.0 - fmin(1.0, fmax(0.0, ((double)i - low) / (high - low)));
            f = (f / factor) * (1.0 - extrap) + f * extrap;
        }
        freq[i] = (float)f;
    }
    return yarn ? (float)(0.1 * log(factor) + 1.0) : 1.0f;
}

#endif
