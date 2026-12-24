#ifndef DS4_TEST_ERGO_FIXTURE_H
#define DS4_TEST_ERGO_FIXTURE_H

#include "../gguf-tools/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ERGO_FIX_LAYERS = 4,
    ERGO_FIX_LEAD_DENSE = 1,
    ERGO_FIX_GLOBAL_PERIOD = 2,
    ERGO_FIX_EMBD = 256,
    ERGO_FIX_HEAD = 8,
    ERGO_FIX_HEAD_KV = 4,
    ERGO_FIX_HEAD_DIM = 64,
    ERGO_FIX_SWA = 4,
    ERGO_FIX_FF_DENSE = 512,
    ERGO_FIX_FF_SHARED = 256,
    ERGO_FIX_FF_EXP = 256,
    ERGO_FIX_EXPERT = 8,
    ERGO_FIX_USED = 2,
    ERGO_FIX_CTX = 128,
    ERGO_FIX_ALIGN = 16384,
};

typedef struct {
    uint8_t *p;
    size_t len, cap;
} ergo_buf;

static void ergo_buf_grow(ergo_buf *b, size_t add) {
    if (b->len + add <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 4096;
    while (nc < b->len + add) nc *= 2;
    uint8_t *np = realloc(b->p, nc);
    if (!np) abort();
    b->p = np;
    b->cap = nc;
}

static void ergo_buf_bytes(ergo_buf *b, const void *src, size_t n) {
    ergo_buf_grow(b, n);
    memcpy(b->p + b->len, src, n);
    b->len += n;
}

static void ergo_buf_u32(ergo_buf *b, uint32_t v) { ergo_buf_bytes(b, &v, 4); }
static void ergo_buf_i32(ergo_buf *b, int32_t v) { ergo_buf_bytes(b, &v, 4); }
static void ergo_buf_u64(ergo_buf *b, uint64_t v) { ergo_buf_bytes(b, &v, 8); }
static void ergo_buf_f32(ergo_buf *b, float v) { ergo_buf_bytes(b, &v, 4); }
static void ergo_buf_u8(ergo_buf *b, uint8_t v) { ergo_buf_bytes(b, &v, 1); }

static void ergo_buf_str(ergo_buf *b, const char *s) {
    const uint64_t n = (uint64_t)strlen(s);
    ergo_buf_u64(b, n);
    ergo_buf_bytes(b, s, (size_t)n);
}

static void ergo_kv_str(ergo_buf *b, uint64_t *nkv, const char *k, const char *v) {
    ergo_buf_str(b, k);
    ergo_buf_u32(b, 8u);
    ergo_buf_str(b, v);
    (*nkv)++;
}

static void ergo_kv_u32(ergo_buf *b, uint64_t *nkv, const char *k, uint32_t v) {
    ergo_buf_str(b, k);
    ergo_buf_u32(b, 4u);
    ergo_buf_u32(b, v);
    (*nkv)++;
}

static void ergo_kv_f32(ergo_buf *b, uint64_t *nkv, const char *k, float v) {
    ergo_buf_str(b, k);
    ergo_buf_u32(b, 6u);
    ergo_buf_f32(b, v);
    (*nkv)++;
}

static void ergo_kv_bool(ergo_buf *b, uint64_t *nkv, const char *k, uint8_t v) {
    ergo_buf_str(b, k);
    ergo_buf_u32(b, 7u);
    ergo_buf_u8(b, v ? 1u : 0u);
    (*nkv)++;
}

typedef struct {
    char name[96];
    uint32_t ndim;
    uint64_t dim[3];
    uint32_t qtype;
    uint64_t off;
    uint8_t *data;
    size_t bytes;
} ergo_fix_tensor;

typedef struct {
    ergo_fix_tensor *v;
    size_t len, cap;
    uint64_t next_off;
} ergo_fix_list;

static uint64_t ergo_align_up(uint64_t x, uint64_t a) {
    return (x + a - 1u) / a * a;
}

static float ergo_fix_val(uint32_t seed, size_t idx, float scale) {
    const uint64_t h = ((uint64_t)seed * 6364136223846793005ull + (uint64_t)idx * 1442695040888963407ull) >> 33;
    const float u = (float)(h & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

static void ergo_fix_add(ergo_fix_list *list, const char *name, uint32_t ndim,
                         uint64_t d0, uint64_t d1, uint64_t d2, uint32_t qtype,
                         uint32_t seed, float scale, float bias) {
    if (list->len == list->cap) {
        list->cap = list->cap ? list->cap * 2 : 128;
        list->v = realloc(list->v, list->cap * sizeof(*list->v));
        if (!list->v) abort();
    }
    ergo_fix_tensor *t = &list->v[list->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = ndim;
    t->dim[0] = d0;
    t->dim[1] = ndim > 1 ? d1 : 1;
    t->dim[2] = ndim > 2 ? d2 : 1;
    t->qtype = qtype;
    t->off = list->next_off;

    const size_t nrows = (size_t)t->dim[1] * (size_t)t->dim[2];
    const size_t ncols = (size_t)t->dim[0];
    const size_t row_bytes = ds4q_row_size((ds4q_type)qtype, (int64_t)ncols);
    t->bytes = nrows * row_bytes;
    t->data = calloc(1, t->bytes);
    if (!t->data) abort();

    float *f = malloc(nrows * ncols * sizeof(float));
    if (!f) abort();
    for (size_t i = 0; i < nrows * ncols; i++) f[i] = bias + ergo_fix_val(seed, i, scale);

    if (qtype == DS4Q_TYPE_F32) {
        memcpy(t->data, f, t->bytes);
    } else if (qtype == DS4Q_TYPE_BF16) {
        ds4q_f32_to_bf16_row(f, (uint16_t *)t->data, (int64_t)(nrows * ncols));
    } else {
        float *imp = malloc(ncols * sizeof(float));
        if (!imp) abort();
        for (size_t i = 0; i < ncols; i++) imp[i] = 1.0f;
        ds4q_quantize_init((ds4q_type)qtype);
        const size_t exp_rows = (size_t)t->dim[1];
        const size_t exp_bytes = exp_rows * row_bytes;
        for (size_t e = 0; e < (size_t)t->dim[2]; e++) {
            if (ds4q_quantize_chunk((ds4q_type)qtype, f + e * exp_rows * ncols,
                                    t->data + e * exp_bytes, 0, (int64_t)exp_rows, (int64_t)ncols, imp) != exp_bytes)
                abort();
        }
        free(imp);
    }
    free(f);
    list->next_off = ergo_align_up(list->next_off + t->bytes, ERGO_FIX_ALIGN);
}

static int ergo_fix_build_vocab(char ***toks_out, int32_t **types_out, char ***merges_out, size_t *nmerges_out) {
    static const char *const ctrls[] = {
        "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl5>", "[UNUSED0]", "<ctrl100>",
    };
    static const char *const extras[] = {
        "a", "b", "c", "x", "y", "z", "!", "?", " ", "\xe2\x96\x81",
        "ab", "xy", "xyz", "\xe2\x96\x81" "ab", "\xe2\x96\x81" "xyz",
        "System", "User", "Assistant", "Tool", "Result",
        "hello", "world", "\xe2\x96\x81" "hello", "\xe2\x96\x81" "world",
        "\n", ":", "/", "<", ">", "|", "[", "]",
        "think", "literal", "gMASK", "im_start", "assistant",
    };
    const int n_ctrl = (int)(sizeof(ctrls) / sizeof(ctrls[0]));
    const int n_extra = (int)(sizeof(extras) / sizeof(extras[0]));
    const int n_vocab = 4 + n_ctrl + 256 + n_extra;
    char **toks = calloc((size_t)n_vocab, sizeof(char *));
    int32_t *types = calloc((size_t)n_vocab, sizeof(int32_t));
    if (!toks || !types) abort();
    toks[0] = strdup("<pad>"); types[0] = 3;
    toks[1] = strdup("<eos>"); types[1] = 3;
    toks[2] = strdup("<bos>"); types[2] = 3;
    toks[3] = strdup("<unk>"); types[3] = 2;
    for (int i = 0; i < n_ctrl; i++) {
        toks[4 + i] = strdup(ctrls[i]);
        types[4 + i] = 3;
    }
    for (int b = 0; b < 256; b++) {
        char buf[16];
        snprintf(buf, sizeof(buf), "<0x%02X>", b);
        toks[4 + n_ctrl + b] = strdup(buf);
        types[4 + n_ctrl + b] = 6;
    }
    for (int i = 0; i < n_extra; i++) {
        toks[4 + n_ctrl + 256 + i] = strdup(extras[i]);
        types[4 + n_ctrl + 256 + i] = 1;
    }
    static const char *const merges[] = {
        "a b",
        "x y",
        "xy z",
        "\xe2\x96\x81 ab",
        "\xe2\x96\x81 xyz",
    };
    const size_t nm = sizeof(merges) / sizeof(merges[0]);
    char **ms = calloc(nm, sizeof(char *));
    if (!ms) abort();
    for (size_t i = 0; i < nm; i++) ms[i] = strdup(merges[i]);
    *toks_out = toks;
    *types_out = types;
    *merges_out = ms;
    *nmerges_out = nm;
    return n_vocab;
}

static uint32_t ergo_fix_dense_type(int dense_mode, uint32_t slot) {
    if (dense_mode == 1) return DS4Q_TYPE_Q8_0;
    if (dense_mode == 2) return (slot & 1u) ? DS4Q_TYPE_Q8_0 : DS4Q_TYPE_BF16;
    if (dense_mode == 3) return (slot & 1u) ? DS4Q_TYPE_BF16 : DS4Q_TYPE_Q8_0;
    return DS4Q_TYPE_BF16;
}

static int ergo_fix_write_gguf_dense(const char *path, int *vocab_out, uint32_t up_qt, uint32_t down_qt,
                                     int dense_mode) {
    char **toks = NULL, **merges = NULL;
    int32_t *ttypes = NULL;
    size_t nmerges = 0;
    const int vocab = ergo_fix_build_vocab(&toks, &ttypes, &merges, &nmerges);
    if (vocab_out) *vocab_out = vocab;

    ergo_buf kv = {0};
    uint64_t nkv = 0;
    ergo_kv_str(&kv, &nkv, "general.architecture", "ergo");
    ergo_kv_str(&kv, &nkv, "general.name", "Amazon Ergo Synthetic");
    ergo_kv_u32(&kv, &nkv, "general.alignment", ERGO_FIX_ALIGN);
    ergo_kv_u32(&kv, &nkv, "general.quantization_version", 2u);
    ergo_kv_str(&kv, &nkv, "ergo.calibration.sha256",
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
    ergo_kv_u32(&kv, &nkv, "ergo.block_count", ERGO_FIX_LAYERS);
    ergo_kv_u32(&kv, &nkv, "ergo.context_length", ERGO_FIX_CTX);
    ergo_kv_u32(&kv, &nkv, "ergo.embedding_length", ERGO_FIX_EMBD);
    ergo_kv_u32(&kv, &nkv, "ergo.feed_forward_length", ERGO_FIX_FF_DENSE);
    ergo_kv_u32(&kv, &nkv, "ergo.leading_dense_block_count", ERGO_FIX_LEAD_DENSE);
    ergo_kv_u32(&kv, &nkv, "ergo.expert_count", ERGO_FIX_EXPERT);
    ergo_kv_u32(&kv, &nkv, "ergo.expert_used_count", ERGO_FIX_USED);
    ergo_kv_u32(&kv, &nkv, "ergo.expert_feed_forward_length", ERGO_FIX_FF_EXP);
    ergo_kv_u32(&kv, &nkv, "ergo.expert_shared_feed_forward_length", ERGO_FIX_FF_SHARED);
    ergo_kv_u32(&kv, &nkv, "ergo.attention.head_count", ERGO_FIX_HEAD);
    ergo_kv_u32(&kv, &nkv, "ergo.attention.head_count_kv", ERGO_FIX_HEAD_KV);
    ergo_kv_u32(&kv, &nkv, "ergo.attention.key_length", ERGO_FIX_HEAD_DIM);
    ergo_kv_u32(&kv, &nkv, "ergo.attention.sliding_window", ERGO_FIX_SWA);
    ergo_kv_u32(&kv, &nkv, "ergo.attention.global_period", ERGO_FIX_GLOBAL_PERIOD);
    ergo_kv_f32(&kv, &nkv, "ergo.rope.freq_base", 10000.0f);
    ergo_kv_f32(&kv, &nkv, "ergo.attention.layer_norm_rms_epsilon", 1e-6f);
    ergo_kv_f32(&kv, &nkv, "ergo.expert_weights_scale", 2.8284271247461903f);
    ergo_kv_str(&kv, &nkv, "tokenizer.ggml.model", "gpt2");
    ergo_kv_str(&kv, &nkv, "tokenizer.ggml.pre", "ergo");
    ergo_kv_u32(&kv, &nkv, "tokenizer.ggml.bos_token_id", 2u);
    ergo_kv_u32(&kv, &nkv, "tokenizer.ggml.eos_token_id", 1u);
    ergo_kv_bool(&kv, &nkv, "tokenizer.ggml.add_bos_token", 1u);

    ergo_buf_str(&kv, "ergo.expert_preload_order");
    ergo_buf_u32(&kv, 9u);
    ergo_buf_u32(&kv, 4u);
    ergo_buf_u64(&kv, (uint64_t)(ERGO_FIX_LAYERS - ERGO_FIX_LEAD_DENSE) * ERGO_FIX_EXPERT);
    for (uint32_t il = ERGO_FIX_LEAD_DENSE; il < ERGO_FIX_LAYERS; il++)
        for (uint32_t e = 0; e < ERGO_FIX_EXPERT; e++)
            ergo_buf_u32(&kv, il * ERGO_FIX_EXPERT + (ERGO_FIX_EXPERT - 1u - e));
    nkv++;

    ergo_buf_str(&kv, "tokenizer.ggml.tokens");
    ergo_buf_u32(&kv, 9u);
    ergo_buf_u32(&kv, 8u);
    ergo_buf_u64(&kv, (uint64_t)vocab);
    for (int i = 0; i < vocab; i++) ergo_buf_str(&kv, toks[i]);
    nkv++;

    ergo_buf_str(&kv, "tokenizer.ggml.token_type");
    ergo_buf_u32(&kv, 9u);
    ergo_buf_u32(&kv, 5u);
    ergo_buf_u64(&kv, (uint64_t)vocab);
    for (int i = 0; i < vocab; i++) ergo_buf_i32(&kv, ttypes[i]);
    nkv++;

    ergo_buf_str(&kv, "tokenizer.ggml.merges");
    ergo_buf_u32(&kv, 9u);
    ergo_buf_u32(&kv, 8u);
    ergo_buf_u64(&kv, (uint64_t)nmerges);
    for (size_t i = 0; i < nmerges; i++) ergo_buf_str(&kv, merges[i]);
    nkv++;

    ergo_fix_list list = {0};
    uint32_t seed = 100u;
    const uint64_t E = ERGO_FIX_EMBD, D = ERGO_FIX_HEAD_DIM;
    const uint64_t QKV = (ERGO_FIX_HEAD + 2u * ERGO_FIX_HEAD_KV) * D;
    const uint64_t QD = ERGO_FIX_HEAD * D;
    ergo_fix_add(&list, "token_embd.weight", 2, E, (uint64_t)vocab, 1, DS4Q_TYPE_F32, seed++, 0.25f, 0.0f);
    ergo_fix_add(&list, "output_norm.weight", 1, E, 1, 1, DS4Q_TYPE_F32, seed++, 0.1f, 1.0f);
    ergo_fix_add(&list, "output.weight", 2, E, (uint64_t)vocab, 1, DS4Q_TYPE_BF16, seed++, 0.15f, 0.0f);
    for (uint32_t il = 0; il < ERGO_FIX_LAYERS; il++) {
        char nm[96];
        const char *norms[] = {
            "attn_norm", "post_attn_norm", "attn_residual", "ffn_norm", "post_ffn_norm", "ffn_residual"
        };
        for (size_t k = 0; k < sizeof(norms) / sizeof(norms[0]); k++) {
            snprintf(nm, sizeof(nm), "blk.%u.%s.weight", il, norms[k]);
            const float b = (k == 2 || k == 5) ? 0.0f : 1.0f;
            const float s = (k == 2 || k == 5) ? 0.3f : 0.1f;
            ergo_fix_add(&list, nm, 1, E, 1, 1, DS4Q_TYPE_F32, seed++, s, b);
        }
        snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", il);
        ergo_fix_add(&list, nm, 2, E, QKV, 1, ergo_fix_dense_type(dense_mode, il), seed++, 0.12f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);
        ergo_fix_add(&list, nm, 2, QD, E, 1, ergo_fix_dense_type(dense_mode, il + 1u), seed++, 0.12f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);
        ergo_fix_add(&list, nm, 1, D, 1, 1, DS4Q_TYPE_F32, seed++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);
        ergo_fix_add(&list, nm, 1, D, 1, 1, DS4Q_TYPE_F32, seed++, 0.1f, 1.0f);
        if (il < ERGO_FIX_LEAD_DENSE) {
            snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", il);
            ergo_fix_add(&list, nm, 2, E, ERGO_FIX_FF_DENSE, 1, ergo_fix_dense_type(dense_mode, il + 1u), seed++, 0.12f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", il);
            ergo_fix_add(&list, nm, 2, ERGO_FIX_FF_DENSE, E, 1, ergo_fix_dense_type(dense_mode, il), seed++, 0.12f, 0.0f);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);
            ergo_fix_add(&list, nm, 2, E, ERGO_FIX_EXPERT, 1, DS4Q_TYPE_BF16, seed++, 0.25f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.exp_probs_b.weight", il);
            ergo_fix_add(&list, nm, 1, ERGO_FIX_EXPERT, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_exp_norm.weight", il);
            ergo_fix_add(&list, nm, 2, E, ERGO_FIX_EXPERT, 1, DS4Q_TYPE_F32, seed++, 0.1f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_shexp_norm.weight", il);
            ergo_fix_add(&list, nm, 1, E, 1, 1, DS4Q_TYPE_F32, seed++, 0.1f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);
            ergo_fix_add(&list, nm, 2, E, ERGO_FIX_FF_SHARED, 1, ergo_fix_dense_type(dense_mode, il + 1u), seed++, 0.12f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);
            ergo_fix_add(&list, nm, 2, ERGO_FIX_FF_SHARED, E, 1, ergo_fix_dense_type(dense_mode, il), seed++, 0.12f, 0.0f);
        }
    }
    for (uint32_t il = ERGO_FIX_LEAD_DENSE; il < ERGO_FIX_LAYERS; il++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il);
        ergo_fix_add(&list, nm, 3, E, ERGO_FIX_FF_EXP, ERGO_FIX_EXPERT, up_qt, seed++, 0.18f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il);
        ergo_fix_add(&list, nm, 3, ERGO_FIX_FF_EXP, E, ERGO_FIX_EXPERT, down_qt, seed++, 0.18f, 0.0f);
    }

    ergo_buf hdr = {0};
    ergo_buf_bytes(&hdr, "GGUF", 4);
    ergo_buf_u32(&hdr, 3u);
    ergo_buf_u64(&hdr, (uint64_t)list.len);
    ergo_buf_u64(&hdr, nkv);
    ergo_buf_bytes(&hdr, kv.p, kv.len);
    for (size_t i = 0; i < list.len; i++) {
        const ergo_fix_tensor *t = &list.v[i];
        ergo_buf_str(&hdr, t->name);
        ergo_buf_u32(&hdr, t->ndim);
        for (uint32_t d = 0; d < t->ndim; d++) ergo_buf_u64(&hdr, t->dim[d]);
        ergo_buf_u32(&hdr, t->qtype);
        ergo_buf_u64(&hdr, t->off);
    }
    const uint64_t data_start = ergo_align_up((uint64_t)hdr.len, ERGO_FIX_ALIGN);
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    int ok = fwrite(hdr.p, 1, hdr.len, fp) == hdr.len;
    if (ok && data_start > hdr.len) {
        uint8_t *pad = calloc(1, (size_t)(data_start - hdr.len));
        ok = pad && fwrite(pad, 1, (size_t)(data_start - hdr.len), fp) == (size_t)(data_start - hdr.len);
        free(pad);
    }
    uint64_t cur = 0;
    for (size_t i = 0; ok && i < list.len; i++) {
        const ergo_fix_tensor *t = &list.v[i];
        if (t->off > cur) {
            uint8_t *pad = calloc(1, (size_t)(t->off - cur));
            ok = pad && fwrite(pad, 1, (size_t)(t->off - cur), fp) == (size_t)(t->off - cur);
            free(pad);
            cur = t->off;
        }
        ok = ok && fwrite(t->data, 1, t->bytes, fp) == t->bytes;
        cur += t->bytes;
    }
    if (ok && list.next_off > cur) {
        uint8_t *pad = calloc(1, (size_t)(list.next_off - cur));
        ok = pad && fwrite(pad, 1, (size_t)(list.next_off - cur), fp) == (size_t)(list.next_off - cur);
        free(pad);
    }
    ok = ok && fclose(fp) == 0;

    for (size_t i = 0; i < list.len; i++) free(list.v[i].data);
    free(list.v);
    free(kv.p);
    free(hdr.p);
    for (int i = 0; i < vocab; i++) free(toks[i]);
    free(toks);
    free(ttypes);
    for (size_t i = 0; i < nmerges; i++) free(merges[i]);
    free(merges);
    return ok;
}

static int ergo_fix_write_gguf_ex(const char *path, int *vocab_out, uint32_t up_qt, uint32_t down_qt) {
    return ergo_fix_write_gguf_dense(path, vocab_out, up_qt, down_qt, 0);
}

static int ergo_fix_write_gguf(const char *path, int *vocab_out) {
    return ergo_fix_write_gguf_ex(path, vocab_out, DS4Q_TYPE_IQ2_XXS, DS4Q_TYPE_Q2_K);
}

static int ergo_fix_write_dspark_gguf(const char *path, int vocab, int q8) {
    enum {
        DF_LAYERS = 2,
        DF_EMBD = ERGO_FIX_EMBD,
        DF_FF = 512,
        DF_HEAD = ERGO_FIX_HEAD,
        DF_HEAD_KV = ERGO_FIX_HEAD_KV,
        DF_HEAD_DIM = ERGO_FIX_HEAD_DIM,
        DF_BLOCK = 4,
        DF_MASK = 4,
        DF_RANK = 16,
        DF_WIN = 32,
        DF_ALIGN = 32,
    };
    const uint32_t targets[ERGO_FIX_LAYERS] = { 0u, 1u, 2u, 3u };
    ergo_buf kv = {0};
    uint64_t nkv = 0;
    ergo_kv_str(&kv, &nkv, "general.architecture", "dspark");
    ergo_kv_str(&kv, &nkv, "general.name", "Ergo-DSpark-Synthetic");
    ergo_kv_u32(&kv, &nkv, "general.alignment", DF_ALIGN);
    ergo_kv_u32(&kv, &nkv, "dspark.block_count", DF_LAYERS);
    ergo_kv_u32(&kv, &nkv, "dspark.embedding_length", DF_EMBD);
    ergo_kv_u32(&kv, &nkv, "dspark.feed_forward_length", DF_FF);
    ergo_kv_u32(&kv, &nkv, "dspark.attention.head_count", DF_HEAD);
    ergo_kv_u32(&kv, &nkv, "dspark.attention.head_count_kv", DF_HEAD_KV);
    ergo_kv_u32(&kv, &nkv, "dspark.attention.key_length", DF_HEAD_DIM);
    ergo_kv_f32(&kv, &nkv, "dspark.attention.layer_norm_rms_epsilon", 1e-12f);
    ergo_kv_u32(&kv, &nkv, "dspark.attention.sliding_window", DF_WIN);
    ergo_kv_bool(&kv, &nkv, "dspark.attention.causal", 1u);
    ergo_kv_f32(&kv, &nkv, "dspark.rope.freq_base", 1000000.0f);
    ergo_kv_u32(&kv, &nkv, "dspark.vocab_size", (uint32_t)vocab);
    ergo_kv_u32(&kv, &nkv, "dspark.block_size", DF_BLOCK);
    ergo_kv_u32(&kv, &nkv, "dspark.mask_token_id", DF_MASK);
    ergo_buf_str(&kv, "dspark.target_layer_ids");
    ergo_buf_u32(&kv, 9u);
    ergo_buf_u32(&kv, 4u);
    ergo_buf_u64(&kv, ERGO_FIX_LAYERS);
    for (uint32_t i = 0; i < ERGO_FIX_LAYERS; i++) ergo_buf_u32(&kv, targets[i]);
    nkv++;
    ergo_kv_u32(&kv, &nkv, "dspark.target_layer_count", ERGO_FIX_LAYERS);
    ergo_kv_u32(&kv, &nkv, "dspark.target_embedding_length", DF_EMBD);
    ergo_kv_u32(&kv, &nkv, "dspark.markov.rank", DF_RANK);
    ergo_kv_bool(&kv, &nkv, "dspark.confidence.with_markov", 1u);
    ergo_kv_bool(&kv, &nkv, "dspark.sample_from_anchor", 1u);

    const uint32_t mat_qt = q8 ? DS4Q_TYPE_Q8_0 : DS4Q_TYPE_BF16;
    const uint64_t A = (uint64_t)DF_HEAD * DF_HEAD_DIM;
    const uint64_t KV = (uint64_t)DF_HEAD_KV * DF_HEAD_DIM;
    ergo_fix_list list = {0};
    uint32_t seed = 900u;
    ergo_fix_add(&list, "dflash.fc.weight", 2, (uint64_t)ERGO_FIX_LAYERS * DF_EMBD, DF_EMBD, 1, mat_qt, seed++, 0.08f, 0.0f);
    ergo_fix_add(&list, "dflash.hidden_norm.weight", 1, DF_EMBD, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
    ergo_fix_add(&list, "dflash.output_norm.weight", 1, DF_EMBD, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
    ergo_fix_add(&list, "dspark.markov.w1.weight", 2, DF_RANK, (uint64_t)vocab, 1, DS4Q_TYPE_BF16, seed++, 0.2f, 0.0f);
    ergo_fix_add(&list, "dspark.markov.w2.weight", 2, DF_RANK, (uint64_t)vocab, 1, DS4Q_TYPE_BF16, seed++, 0.2f, 0.0f);
    ergo_fix_add(&list, "dspark.confidence.proj.weight", 1, DF_EMBD + DF_RANK, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 0.0f);
    ergo_fix_add(&list, "dspark.confidence.proj.bias", 1, 1, 1, 1, DS4Q_TYPE_F32, seed++, 0.0f, 0.375f);
    for (uint32_t il = 0; il < DF_LAYERS; il++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", il);
        ergo_fix_add(&list, nm, 1, DF_EMBD, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", il);
        ergo_fix_add(&list, nm, 1, DF_EMBD, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);
        ergo_fix_add(&list, nm, 2, DF_EMBD, A, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);
        ergo_fix_add(&list, nm, 2, DF_EMBD, KV, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);
        ergo_fix_add(&list, nm, 2, DF_EMBD, KV, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);
        ergo_fix_add(&list, nm, 2, A, DF_EMBD, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);
        ergo_fix_add(&list, nm, 1, DF_HEAD_DIM, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);
        ergo_fix_add(&list, nm, 1, DF_HEAD_DIM, 1, 1, DS4Q_TYPE_F32, seed++, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", il);
        ergo_fix_add(&list, nm, 2, DF_EMBD, DF_FF, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", il);
        ergo_fix_add(&list, nm, 2, DF_EMBD, DF_FF, 1, mat_qt, seed++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", il);
        ergo_fix_add(&list, nm, 2, DF_FF, DF_EMBD, 1, mat_qt, seed++, 0.1f, 0.0f);
    }

    ergo_buf hdr = {0};
    ergo_buf_bytes(&hdr, "GGUF", 4);
    ergo_buf_u32(&hdr, 3u);
    ergo_buf_u64(&hdr, (uint64_t)list.len);
    ergo_buf_u64(&hdr, nkv);
    ergo_buf_bytes(&hdr, kv.p, kv.len);
    for (size_t i = 0; i < list.len; i++) {
        const ergo_fix_tensor *t = &list.v[i];
        ergo_buf_str(&hdr, t->name);
        ergo_buf_u32(&hdr, t->ndim);
        for (uint32_t d = 0; d < t->ndim; d++) ergo_buf_u64(&hdr, t->dim[d]);
        ergo_buf_u32(&hdr, t->qtype);
        ergo_buf_u64(&hdr, t->off);
    }
    const uint64_t data_start = ergo_align_up((uint64_t)hdr.len, DF_ALIGN);
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    int ok = fwrite(hdr.p, 1, hdr.len, fp) == hdr.len;
    if (ok && data_start > hdr.len) {
        uint8_t *pad = calloc(1, (size_t)(data_start - hdr.len));
        ok = pad && fwrite(pad, 1, (size_t)(data_start - hdr.len), fp) == (size_t)(data_start - hdr.len);
        free(pad);
    }
    uint64_t cur = 0;
    for (size_t i = 0; ok && i < list.len; i++) {
        const ergo_fix_tensor *t = &list.v[i];
        if (t->off > cur) {
            uint8_t *pad = calloc(1, (size_t)(t->off - cur));
            ok = pad && fwrite(pad, 1, (size_t)(t->off - cur), fp) == (size_t)(t->off - cur);
            free(pad);
            cur = t->off;
        }
        ok = ok && fwrite(t->data, 1, t->bytes, fp) == t->bytes;
        cur += t->bytes;
    }
    if (ok && list.next_off > cur) {
        uint8_t *pad = calloc(1, (size_t)(list.next_off - cur));
        ok = pad && fwrite(pad, 1, (size_t)(list.next_off - cur), fp) == (size_t)(list.next_off - cur);
        free(pad);
    }
    ok = ok && fclose(fp) == 0;
    for (size_t i = 0; i < list.len; i++) free(list.v[i].data);
    free(list.v);
    free(kv.p);
    free(hdr.p);
    return ok;
}

#endif
