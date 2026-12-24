#include "gguf.h"
#include "../engine/gguf-tools/quants.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool read_exact(FILE *f, void *dst, size_t n) {
    return fread(dst, 1, n, f) == n;
}

static bool rd_u32(FILE *f, uint32_t *out) {
    unsigned char b[4];
    if (!read_exact(f, b, 4)) return false;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
           ((uint32_t)b[3] << 24);
    return true;
}

static bool rd_u64(FILE *f, uint64_t *out) {
    unsigned char b[8];
    if (!read_exact(f, b, 8)) return false;
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | b[i];
    *out = v;
    return true;
}

static bool rd_string(FILE *f, char *out, size_t cap) {
    uint64_t len = 0;
    if (!rd_u64(f, &len)) return false;
    if (len > (1u << 24)) return false;
    size_t take = len < cap - 1 ? (size_t)len : cap - 1;
    if (take && !read_exact(f, out, take)) return false;
    out[take] = '\0';
    if (len > take && fseek(f, (long)(len - take), SEEK_CUR) != 0) return false;
    return true;
}

#define GGUF_ARRAY_MAX_ITEMS (1u << 22)

static bool skip_value(FILE *f, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return fseek(f, 1, SEEK_CUR) == 0;
        case 2: case 3: return fseek(f, 2, SEEK_CUR) == 0;
        case 4: case 5: case 6: return fseek(f, 4, SEEK_CUR) == 0;
        case 10: case 11: case 12: return fseek(f, 8, SEEK_CUR) == 0;
        case 8: {
            char discard[256];
            uint64_t len = 0;
            if (!rd_u64(f, &len)) return false;
            while (len > 0) {
                size_t take = len < sizeof(discard) ? (size_t)len : sizeof(discard);
                if (!read_exact(f, discard, take)) return false;
                len -= take;
            }
            return true;
        }
        case 9: {
            uint32_t item = 0;
            uint64_t count = 0;
            if (!rd_u32(f, &item) || !rd_u64(f, &count)) return false;
            if (item == 9) return false;
            if (count > GGUF_ARRAY_MAX_ITEMS) return false;
            static const uint64_t width[] = {1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8};
            const uint64_t per_item = item < 13 ? width[item] : 0;
            if (per_item == 0) return false;
            const long here = ftell(f);
            if (here < 0) return false;
            if (fseek(f, 0, SEEK_END) != 0) return false;
            const long end = ftell(f);
            if (end < 0 || fseek(f, here, SEEK_SET) != 0) return false;
            if (count > (uint64_t)(end - here) / per_item) return false;
            for (uint64_t i = 0; i < count; i++)
                if (!skip_value(f, item)) return false;
            return true;
        }
        default: return false;
    }
}

static const char *const qwen_markers[] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
};

static bool rd_qwen_token(FILE *f, uint64_t id, uint64_t *markers) {
    char text[256];
    uint64_t len;
    if (!rd_u64(f, &len)) return false;
    if (len >= sizeof(text)) {
        while (len) {
            const size_t take = len < sizeof(text) ? (size_t)len : sizeof(text);
            if (!read_exact(f, text, take)) return false;
            len -= take;
        }
        return true;
    }
    if (!read_exact(f, text, (size_t)len)) return false;
    if (len < sizeof("<think>") - 1 || len > sizeof("</tool_response>") - 1) return true;
    for (size_t i = 0; i < sizeof(qwen_markers) / sizeof(*qwen_markers); i++)
        if (strlen(qwen_markers[i]) == len && memcmp(qwen_markers[i], text, (size_t)len) == 0)
            markers[i] = id;
    return true;
}

static bool type_is_int(uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; }
static bool rd_int(FILE *f, uint32_t type, int64_t *out) {
    uint8_t b[8] = {0};
    const size_t n = type == 2 || type == 3 ? 2 : type == 4 || type == 5 ? 4 : type == 10 || type == 11 ? 8 : 1;
    if (!type_is_int(type) || !read_exact(f, b, n)) return false;
    uint64_t u = 0;
    for (size_t i = 0; i < n; i++) u |= (uint64_t)b[i] << (8 * i);
    if (type == 1) *out = (int8_t)u;
    else if (type == 3) *out = (int16_t)u;
    else if (type == 5) *out = (int32_t)u;
    else if (type == 11 || (type == 10 && u <= INT64_MAX)) *out = (int64_t)u;
    else *out = type == 10 ? INT64_MAX : (int64_t)u;
    return true;
}

static bool rd_count(FILE *f, uint32_t type, uint32_t *out) {
    int64_t v = 0;
    if (!rd_int(f, type, &v)) return false;
    *out = v < 0 ? 0 : v > INT32_MAX ? INT32_MAX : (uint32_t)v;
    return true;
}

static bool shape_key(const char *key) {
    return strchr(key, '.') && strncmp(key, "general.", 8) != 0 && strncmp(key, "tokenizer.", 10) != 0 &&
           strncmp(key, "split.", 6) != 0 && strncmp(key, "quantize.", 9) != 0;
}

static void shape_put(gguf_header *out, const char *key, int64_t v) {
    if (out->shape_count >= GGUF_SHAPE_KEYS || strlen(key) >= sizeof(out->shape[0].key)) return;
    snprintf(out->shape[out->shape_count].key, sizeof(out->shape[0].key), "%s", key);
    out->shape[out->shape_count++].value = v;
}

enum { WIRE_U32 = 4, WIRE_I32, WIRE_BOOL = 7, WIRE_STRING, WIRE_ARRAY };
static const struct { const char *key; uint8_t type; } proof_fields[] = {
    {"general.architecture", WIRE_STRING},
    {"tokenizer.ggml.tokens", WIRE_ARRAY},
    {"muse-spark.attention.sliding_window_pattern", WIRE_ARRAY},
    {"dflash2.target_layer_ids", WIRE_ARRAY},
    {"muse-spark.block_count", WIRE_U32}, {"muse-spark.embedding_length", WIRE_U32},
    {"muse-spark.attention.head_count", WIRE_U32}, {"muse-spark.attention.head_count_kv", WIRE_U32},
    {"muse-spark.attention.key_length", WIRE_U32}, {"muse-spark.attention.sliding_window", WIRE_U32},
    {"muse-spark.moe_latent_size", WIRE_U32}, {"muse-spark.expert_feed_forward_length", WIRE_U32},
    {"muse-spark.expert_count", WIRE_U32}, {"muse-spark.expert_used_count", WIRE_U32},
    {"dflash2.block_count", WIRE_U32}, {"dflash2.embedding_length", WIRE_U32},
    {"dflash2.feed_forward_length", WIRE_U32}, {"dflash2.attention.head_count", WIRE_U32},
    {"dflash2.attention.head_count_kv", WIRE_U32}, {"dflash2.attention.key_length", WIRE_U32},
    {"dflash2.attention.sliding_window", WIRE_U32}, {"dflash2.block_size", WIRE_U32},
    {"dflash2.selector.rank", WIRE_U32}, {"dflash2.conv.group_size", WIRE_U32},
    {"dflash2.vocab_size", WIRE_U32}, {"dflash2.target_layer_count", WIRE_U32},
    {"dflash2.target_embedding_length", WIRE_U32},
};

static bool proof_field_type(const char *key, uint32_t type, uint64_t *seen) {
    for (size_t i = 0; i < sizeof(proof_fields) / sizeof(proof_fields[0]); i++) {
        if (strcmp(key, proof_fields[i].key)) continue;
        const uint64_t bit = 1ull << i;
        if ((*seen & bit) || type != proof_fields[i].type) return false;
        *seen |= bit;
        break;
    }
    return true;
}

static bool proof_fields_present(const char *arch, uint64_t seen) {
    const size_t len = strlen(arch);
    for (size_t i = 0; i < sizeof(proof_fields) / sizeof(proof_fields[0]); i++) {
        const char *key = proof_fields[i].key;
        const bool required = (!strncmp(key, arch, len) && key[len] == '.') ||
            (!strcmp(arch, "muse-spark") && !strcmp(key, "tokenizer.ggml.tokens"));
        if (required && !(seen & (1ull << i))) return false;
    }
    return true;
}

static bool shape_take(FILE *f, gguf_header *out, const char *key, uint32_t type, bool strict) {
    if (type_is_int(type)) {
        int64_t v = 0;
        if (!rd_int(f, type, &v)) return false;
        shape_put(out, key, v);
        return true;
    }
    if (type != 9) return skip_value(f, type);
    uint32_t item = 0;
    uint64_t count = 0;
    if (!rd_u32(f, &item) || !rd_u64(f, &count)) return false;
    if (strict && ((!strcmp(key, "muse-spark.attention.sliding_window_pattern") && item != WIRE_BOOL) ||
                   (!strcmp(key, "dflash2.target_layer_ids") && item != WIRE_I32 && item != WIRE_U32))) return false;
    if (item == 9 || count > GGUF_ARRAY_MAX_ITEMS) return false;
    const bool keep = type_is_int(item) && count <= GGUF_MAX_LAYERS && out->shape_array_count < GGUF_SHAPE_ARRAYS &&
                      strlen(key) < sizeof(out->shape_array[0].key);
    if (!keep) {
        for (uint64_t c = 0; c < count; c++)
            if (!skip_value(f, item)) return false;
        return true;
    }
    __typeof__(out->shape_array[0]) *a = &out->shape_array[out->shape_array_count];
    for (uint64_t c = 0; c < count; c++)
        if (!rd_int(f, item, &a->value[c])) return false;
    snprintf(a->key, sizeof(a->key), "%s", key);
    a->count = (uint32_t)count;
    out->shape_array_count++;
    return true;
}

static const char *hy4_preferred_shape_name(const char *key) {
    const char prefix[] = GGUF_HY4_ARCH ".";
    const size_t len = sizeof(prefix) - 1;
    return strncmp(key, prefix, len) == 0 ? key + len : NULL;
}

static const char *hy4_legacy_shape_name(const char *key) {
    const char prefix[] = GGUF_HY4_LEGACY_ARCH ".";
    const size_t len = sizeof(prefix) - 1;
    return strncmp(key, prefix, len) == 0 ? key + len : NULL;
}

const char *gguf_hy4_shape_name(const gguf_header *g, const char *key) {
    const char *name = hy4_preferred_shape_name(key);
    if (name) return name;
    name = hy4_legacy_shape_name(key);
    if (!name || !g->hy4_shape_preferred) return name;
    for (uint32_t i = 0; i < g->shape_count; i++) {
        const char *preferred = hy4_preferred_shape_name(g->shape[i].key);
        if (preferred && strcmp(name, preferred) == 0) return NULL;
    }
    for (uint32_t i = 0; i < g->shape_array_count; i++) {
        const char *preferred = hy4_preferred_shape_name(g->shape_array[i].key);
        if (preferred && strcmp(name, preferred) == 0) return NULL;
    }
    return name;
}

static uint32_t hy4_shape_count(const gguf_header *g, const char *name, uint32_t fallback) {
    for (uint32_t i = 0; i < g->shape_count; i++) {
        const char *key = g->shape[i].key;
        const char *preferred = hy4_preferred_shape_name(key);
        const char *suffix = preferred ? preferred : hy4_legacy_shape_name(key);
        if (suffix && strcmp(name, suffix) == 0) {
            const int64_t v = g->shape[i].value;
            fallback = v < 0 ? 0 : v > INT32_MAX ? INT32_MAX : (uint32_t)v;
            if (preferred) break;
        }
    }
    return fallback;
}

static bool disk_only_tensor(const char *name) {
    return strcmp(name, "per_layer_token_embd.weight") == 0 ||
           strcmp(name, "blk.1.engram_embd.weight") == 0 ||
           strcmp(name, "blk.14.engram_embd.weight") == 0;
}

static bool scale_tensor(const char *name) {
    const size_t n = strlen(name);
    return (n > 6 && (strcmp(name + n - 6, "_scale") == 0 || strcmp(name + n - 6, ".scale") == 0)) ||
           (n > 7 && (strcmp(name + n - 7, "_scales") == 0 || strcmp(name + n - 7, ".scales") == 0));
}

static bool nextn_block_tensor(const char *name, uint32_t trunk_layers) {
    if (!trunk_layers || strncmp(name, "blk.", 4) != 0) return false;
    const char *rest = name + 4;
    const char *digits = rest;
    uint64_t n = 0;
    while (*rest >= '0' && *rest <= '9' && n < (1u << 20)) n = n * 10 + (uint64_t)(*rest++ - '0');
    return *rest == '.' && rest != digits && n >= trunk_layers;
}

static int routed_expert_role(const char *name, uint32_t *layer) {
    if (strncmp(name, "blk.", 4) != 0) return 0;
    const char *rest = name + 4;
    const char *digits = rest;
    uint64_t n = 0;
    while (*rest >= '0' && *rest <= '9' && n < (1u << 20)) n = n * 10 + (uint64_t)(*rest++ - '0');
    if (*rest != '.' || rest == digits) return 0;
    rest++;
    *layer = (uint32_t)n;
    return strcmp(rest, "ffn_gate_exps.weight") == 0 ? 1
         : strcmp(rest, "ffn_up_exps.weight") == 0 || strcmp(rest, "moe_experts.w1.weight") == 0 ? 2
         : strcmp(rest, "ffn_down_exps.weight") == 0 || strcmp(rest, "moe_experts.w2.weight") == 0 ? 4 : 0;
}

enum { GGUF_Q2_K = 10, GGUF_Q4_K = 12, GGUF_IQ2_XXS = 16 };

static bool glm_resident_expert_types(const uint32_t types[3]) {
    if (types[0] != types[1]) return false;
    if (types[0] == GGUF_IQ2_XXS) return types[2] == GGUF_IQ2_XXS || types[2] == GGUF_Q2_K;
    return types[2] == types[0] && (types[0] == GGUF_Q2_K || types[0] == GGUF_Q4_K);
}

static uint64_t expert_slice_bytes(uint32_t type, uint32_t dims, const uint64_t dim[4]) {
    uint64_t block = 0, elems = 0;
    switch (type) {
        case DS4Q_TYPE_F32:  elems = 1;   block = 4;  break;
        case DS4Q_TYPE_F16:  elems = 1;   block = 2;  break;
        case 8:  elems = 32;  block = 34;  break;
        case GGUF_Q2_K: elems = 256; block = 84; break;
        case GGUF_Q4_K: elems = 256; block = 144; break;
        case 13: elems = 256; block = 176; break;
        case 14: elems = 256; block = 210; break;
        case GGUF_IQ2_XXS: elems = 256; block = 66; break;
        case DS4Q_TYPE_BF16: elems = 1;   block = 2;  break;
        case 39: elems = 32;  block = 17;  break;
        default: return 0;
    }
    if (dims < 2 || dim[0] % elems != 0) return 0;
    return dim[0] / elems * block * dim[1];
}

#define TENSOR_EMBED GGUF_STREAM_EMBED
#define TENSOR_HEAD GGUF_STREAM_HEAD
#define TENSOR_OTHER (-3)
#define TENSOR_NEXTN GGUF_STREAM_NEXTN
static int32_t tensor_group(const char *name, uint32_t trunk_layers) {
    if (strcmp(name, "token_embd.weight") == 0) return TENSOR_EMBED;
    if (strncmp(name, "output", 6) == 0 && (name[6] == '.' || name[6] == '_')) return TENSOR_HEAD;
    if (strncmp(name, "blk.", 4) != 0) return TENSOR_OTHER;
    const char *rest = name + 4;
    const char *digits = rest;
    uint64_t n = 0;
    while (*rest >= '0' && *rest <= '9' && n < (1u << 20)) n = n * 10 + (uint64_t)(*rest++ - '0');
    if (*rest != '.' || rest == digits) return TENSOR_OTHER;
    return n < trunk_layers ? (int32_t)n : TENSOR_OTHER;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

typedef struct {
    uint64_t mandatory, isolated, stream, narrow, expert, off;
    int32_t stream_group;
    bool known;
} tensor_payload_entry;

static int cmp_payload_off(const void *a, const void *b) {
    const uint64_t x = ((const tensor_payload_entry *)a)->off, y = ((const tensor_payload_entry *)b)->off;
    return x < y ? -1 : x > y;
}

static void stream_group_bytes(gguf_header *g, int group, uint64_t bytes) {
    if (group >= 0) g->layer_stream_bytes[group] += bytes;
    else if (group == TENSOR_EMBED) g->stream_embed_bytes += bytes;
    else if (group == TENSOR_HEAD) g->stream_head_bytes += bytes;
    else if (group == TENSOR_NEXTN) g->stream_nextn_bytes += bytes;
}

static bool stream_finish_page(gguf_header *g, const int16_t *groups, uint8_t n, uint64_t page) {
    if (n == 1) stream_group_bytes(g, groups[0], page);
    if (n < 2) return true;
    if (g->stream_shared_pages == GGUF_MAX_STREAM_SHARED_PAGES) return false;
    const uint16_t at = g->stream_shared_pages++;
    g->stream_shared[at].count = n;
    memcpy(g->stream_shared[at].group, groups, n * sizeof(groups[0]));
    return true;
}

static bool stream_page_profile(gguf_header *g, tensor_payload_entry *items, size_t count, uint64_t start,
                                uint64_t end, bool tied, bool ergo, bool mistral5) {
    qsort(items, count, sizeof(*items), cmp_payload_off);
    bool seen[GGUF_MAX_LAYERS] = {0}, token = false, head = false;
    uint8_t expert[GGUF_MAX_LAYERS] = {0};
    const uint8_t need_experts = (ergo || mistral5) ? 2 : 3;
    const uint64_t page = (uint64_t)getpagesize();
    uint64_t previous_end = 0, pending = 0;
    int16_t groups[GGUF_MAX_STREAM_PAGE_GROUPS];
    uint8_t n = 0;
    for (size_t i = 0; i < count; i++) {
        const tensor_payload_entry *t = &items[i];
        const int group = t->stream_group;
        if (group == TENSOR_OTHER) continue;
        if ((!t->known && !t->expert) || t->off >= end ||
            t->stream > end - t->off || t->expert > end - t->off) return false;
        if (t->expert && group >= 0) {
            g->layer_expert_bytes[group] += t->expert;
            expert[group]++;
        }
        if (!t->stream) continue;
        if (t->off < previous_end) return false;
        previous_end = t->off + t->stream;
        if (group >= 0) {
            seen[group] = true;
        } else if (group == TENSOR_EMBED) token = true;
        else if (group == TENSOR_HEAD) head = true;
        const uint64_t last = (start + previous_end - 1) / page;
        uint64_t first = (start + t->off) / page;
        if (n && first == pending) {
            uint8_t j = 0;
            while (j < n && groups[j] != group) j++;
            if (j == n) {
                if (n == GGUF_MAX_STREAM_PAGE_GROUPS) return false;
                groups[n++] = (int16_t)group;
            }
            first++;
        }
        if (first > last) continue;
        if (!stream_finish_page(g, groups, n, page)) return false;
        stream_group_bytes(g, group, (last - first) * page);
        pending = last;
        groups[0] = (int16_t)group;
        n = 1;
    }
    for (uint32_t l = 0; l < g->block_count; l++)
        if (!seen[l] || (expert[l] && expert[l] != need_experts)) return false;
    g->stream_tied_head = tied;
    return (ergo || token) && head && stream_finish_page(g, groups, n, page);
}

static uint64_t tensor_payload(uint32_t type, uint64_t elements, bool *proof_only) {
    static const struct { uint16_t block, bytes; bool proof_only; } widths[] = {
        [DS4Q_TYPE_F32] = {1, 4, false}, [DS4Q_TYPE_F16] = {1, 2, false},
        [DS4Q_TYPE_BF16] = {1, 2, false}, [DS4Q_TYPE_Q4_0] = {32, 18, false},
        [DS4Q_TYPE_Q8_0] = {32, 34, false}, [DS4Q_TYPE_MXFP4] = {32, 17, false},
        [DS4Q_TYPE_Q2_K] = {256, 84, false}, [DS4Q_TYPE_Q3_K] = {256, 110, true},
        [DS4Q_TYPE_Q4_K] = {256, 144, false}, [DS4Q_TYPE_Q5_K] = {256, 176, false},
        [DS4Q_TYPE_Q6_K] = {256, 210, false}, [DS4Q_TYPE_IQ2_XXS] = {256, 66, false},
        [DS4Q_TYPE_IQ2_XS] = {256, 74, false}, [DS4Q_TYPE_IQ3_XXS] = {256, 98, true},
        [DS4Q_TYPE_IQ3_S] = {256, 110, true}, [DS4Q_TYPE_IQ2_S] = {256, 82, true},
        [DS4Q_TYPE_IQ4_XS] = {256, 136, false}, [DS4Q_TYPE_I8] = {1, 1, true},
        [DS4Q_TYPE_I16] = {1, 2, true}, [DS4Q_TYPE_I32] = {1, 4, true},
        [DS4Q_TYPE_I64] = {1, 8, true},
    };
    if (!elements || type >= sizeof(widths) / sizeof(widths[0]) || !widths[type].block ||
        (!proof_only && widths[type].proof_only)) return 0;
    if (proof_only) *proof_only = widths[type].proof_only;
    const unsigned block = widths[type].block, bytes = widths[type].bytes;
    const uint64_t blocks = elements / block + (elements % block != 0);
    return blocks <= UINT64_MAX / bytes ? blocks * bytes : 0;
}

static bool isolated_payload(uint32_t type, uint64_t bytes) {
    return (type == DS4Q_TYPE_Q4_K || type == DS4Q_TYPE_MXFP4) && bytes >= (UINT64_C(2) << 30);
}

static bool mandatory_layer_tensor(const char *name, bool norms, bool dense, bool experts) {
    if (name[4] == '0' && name[5] != '.') return false;
    const char *field = strchr(name + 4, '.');
    return field && ((norms && (!strcmp(field, ".attn_norm.weight") || !strcmp(field, ".ffn_norm.weight"))) ||
                     (dense && (!strcmp(field, ".ffn_gate.weight") || !strcmp(field, ".ffn_up.weight") ||
                                !strcmp(field, ".ffn_down.weight") || !strcmp(field, ".ffn_w1.weight") ||
                                !strcmp(field, ".ffn_w2.weight"))) ||
                     (experts && (!strcmp(field, ".ffn_gate_exps.weight") ||
                                  !strcmp(field, ".ffn_up_exps.weight") ||
                                  !strcmp(field, ".ffn_down_exps.weight") ||
                                  !strcmp(field, ".moe_experts.w1.weight") ||
                                  !strcmp(field, ".moe_experts.w2.weight"))));
}

static void dspark_shape(gguf_header *g) {
    static const char *const block[] = { "deepseek4.dspark.block_size", "deepseek4.dspark_block_size", "dspark.block_size" };
    static const char *const markov[] = { "deepseek4.dspark.markov_rank", "deepseek4.dspark_markov_rank", "dspark.markov_rank" };
    static const char *const targets[] = { "deepseek4.dspark.target_layer_ids", "deepseek4.dspark_target_layer_ids", "dspark.target_layer_ids" };
    for (int k = 2; k >= 0; k--) {
        for (uint32_t i = 0; i < g->shape_count; i++) {
            const int64_t v = g->shape[i].value;
            if (v < 0 || v > UINT32_MAX) continue;
            if (!strcmp(g->shape[i].key, block[k])) g->dspark_block = (uint32_t)v;
            if (!strcmp(g->shape[i].key, markov[k])) g->dspark_markov = (uint32_t)v;
        }
        for (uint32_t i = 0; i < g->shape_array_count; i++) {
            if (strcmp(g->shape_array[i].key, targets[k])) continue;
            const uint32_t n = g->shape_array[i].count;
            if (!n || n > GGUF_DSPARK_MAX_TARGETS) continue;
            bool valid = true;
            for (uint32_t j = 0; j < n; j++) {
                const int64_t id = g->shape_array[i].value[j];
                if (id < 0 || id > UINT32_MAX) { valid = false; break; }
            }
            if (!valid) continue;
            g->dspark_targets = n;
            for (uint32_t j = 0; j < n; j++) g->dspark_capture[j] = (uint32_t)g->shape_array[i].value[j];
        }
    }
}

static void gguf_read_file(FILE *f, gguf_header *out, bool strict) {
    char magic[4];
    uint32_t version = 0;
    uint64_t pairs = 0, tensors = 0;
    if (!read_exact(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0) {
        snprintf(out->detail, sizeof(out->detail), "not a GGUF file");
        fclose(f);
        return;
    }
    if (!rd_u32(f, &version) || version < 2 || version > 3 || (strict && version != 3)) {
        snprintf(out->detail, sizeof(out->detail), "unsupported GGUF version %u", version);
        fclose(f);
        return;
    }
    if (!rd_u64(f, &tensors) || !rd_u64(f, &pairs)) {
        snprintf(out->detail, sizeof(out->detail), "the header ends early");
        fclose(f);
        return;
    }
    out->tensor_count = tensors;
    if (pairs > 4096) {
        snprintf(out->detail, sizeof(out->detail), "implausible metadata count");
        fclose(f);
        return;
    }

    char arch[64] = "";
    uint32_t trunk = 0;
    uint32_t nextn = UINT32_MAX;
    uint64_t alignment = 32;
    uint64_t proof_seen = 0;
    uint64_t qwen_marker_ids[sizeof(qwen_markers) / sizeof(*qwen_markers)] = {0};
    bool walked = true;
    for (uint64_t i = 0; i < pairs; i++) {
        char key[256] = "";
        uint32_t type = 0;
        if (!rd_string(f, key, sizeof(key)) || !rd_u32(f, &type)) { walked = false; break; }
        if (!out->hy4_shape_preferred && hy4_preferred_shape_name(key)) out->hy4_shape_preferred = true;
        if (strict && !proof_field_type(key, type, &proof_seen)) { walked = false; break; }

        if (strcmp(key, "general.architecture") == 0 && type == 8) {
            if (!rd_string(f, arch, sizeof(arch))) { walked = false; break; }
        } else if (strcmp(key, "general.name") == 0 && type == 8) {
            if (!rd_string(f, out->name, sizeof(out->name))) { walked = false; break; }
        } else if (strcmp(key, "general.alignment") == 0 && type == 4) {
            uint32_t v = 0;
            if (!rd_u32(f, &v)) { walked = false; break; }
            if (v > 0 && v <= (1u << 20)) alignment = v;
        } else if (type == 6 && (!strcmp(key, "dflash2.attention.layer_norm_rms_epsilon") ||
                                !strcmp(key, "dflash2.rope.freq_base") ||
                                !strcmp(key, "dspark.attention.layer_norm_rms_epsilon") ||
                                !strcmp(key, "dspark.rope.freq_base"))) {
            uint32_t bits = 0;
            if (!rd_u32(f, &bits)) { walked = false; break; }
            float *value = (!strcmp(key, "dflash2.rope.freq_base") || !strcmp(key, "dspark.rope.freq_base"))
                ? &out->dflash_rope_base : &out->dflash_rms_epsilon;
            memcpy(value, &bits, sizeof(bits));
        } else if (type_is_int(type) && (strstr(key, ".block_count") ||
                                 strstr(key, ".num_hidden_layers"))) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 || out->block_count == 0)
                out->block_count = v;
            shape_put(out, key, v);
        } else if (type_is_int(type) && strstr(key, ".trunk_block_count")) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 || trunk == 0)
                trunk = v;
            shape_put(out, key, v);
        } else if (type_is_int(type) && strstr(key, ".nextn_predict_layers")) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 || nextn == UINT32_MAX)
                nextn = v;
            shape_put(out, key, v);
        } else if (type_is_int(type) && strstr(key, ".context_length")) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 ||
                out->context_length == 0)
                out->context_length = v;
            shape_put(out, key, v);
        } else if (type_is_int(type) && (strstr(key, ".expert_count") || strstr(key, ".n_routed_experts"))) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 || out->expert_count == 0)
                out->expert_count = v;
            shape_put(out, key, v);
        } else if (type_is_int(type) && (strstr(key, ".expert_used_count") || strstr(key, ".num_experts_per_tok"))) {
            uint32_t v = 0;
            if (!rd_count(f, type, &v)) { walked = false; break; }
            if (!arch[0] || strncmp(key, arch, strlen(arch)) == 0 || out->expert_used_count == 0)
                out->expert_used_count = v;
            shape_put(out, key, v);
        } else if (type == 7 && strstr(key, ".vision.sidecar_required")) {
            uint8_t v = 0;
            if (!read_exact(f, &v, 1)) { walked = false; break; }
            out->vision_sidecar = v ? 1 : 0;
        } else if (type == 9 && strcmp(key, "tokenizer.ggml.tokens") == 0) {
            uint32_t item = 0;
            uint64_t count = 0;
            if (!rd_u32(f, &item) || !rd_u64(f, &count) || item == 9 || (strict && item != 8) ||
                count > GGUF_ARRAY_MAX_ITEMS) {
                walked = false;
                break;
            }
            for (uint64_t c = 0; c < count; c++) {
                if (!(item == 8 && (!arch[0] || strcmp(arch, "qwen4exp") == 0) ?
                      rd_qwen_token(f, c, qwen_marker_ids) : skip_value(f, item))) {
                    walked = false;
                    break;
                }
            }
            if (!walked) break;
            out->token_count = count;
        } else if (type == 8 && strcmp(key, "mistral5.layer_pattern") == 0) {
            char pat[1024] = "";
            if (!rd_string(f, pat, sizeof(pat))) { walked = false; break; }
            int64_t mix[GGUF_MAX_LAYERS] = {0}, ffn[GGUF_MAX_LAYERS] = {0};
            uint32_t nb = 0;
            bool ok_pat = pat[0] != '\0';
            for (size_t k = 0; ok_pat && pat[k]; k++) {
                const char c = pat[k];
                if (c == 'M' || c == '*') {
                    if (nb >= GGUF_MAX_LAYERS) { ok_pat = false; break; }
                    mix[nb] = c == 'M' ? 1 : 2;
                    ffn[nb] = 0;
                    nb++;
                } else if (c == '-' || c == 'E') {
                    if (nb == 0 || ffn[nb - 1] != 0) { ok_pat = false; break; }
                    ffn[nb - 1] = c == '-' ? 1 : 2;
                } else {
                    ok_pat = false;
                }
            }
            if (ok_pat && nb > 0) {
                if (out->shape_array_count < GGUF_SHAPE_ARRAYS) {
                    __typeof__(out->shape_array[0]) *a = &out->shape_array[out->shape_array_count++];
                    snprintf(a->key, sizeof(a->key), "mistral5.layer_mixer_types");
                    a->count = nb;
                    memcpy(a->value, mix, nb * sizeof(mix[0]));
                }
                if (out->shape_array_count < GGUF_SHAPE_ARRAYS) {
                    __typeof__(out->shape_array[0]) *a = &out->shape_array[out->shape_array_count++];
                    snprintf(a->key, sizeof(a->key), "mistral5.layer_ffn_types");
                    a->count = nb;
                    memcpy(a->value, ffn, nb * sizeof(ffn[0]));
                }
            }
        } else if (shape_key(key) && (type_is_int(type) || type == 9)) {
            if (!shape_take(f, out, key, type, strict)) { walked = false; break; }
        } else if (!skip_value(f, type)) {
            walked = false;
            break;
        }
    }
    if (strict && !proof_fields_present(arch, proof_seen)) walked = false;

    const bool hy4 = gguf_arch_is_hy4(arch);
    if (hy4) {
        out->block_count = hy4_shape_count(out, "block_count", out->block_count);
        out->context_length = hy4_shape_count(out, "context_length", out->context_length);
        out->expert_count = hy4_shape_count(out, "expert_count", out->expert_count);
        out->expert_used_count = hy4_shape_count(out, "expert_used_count", out->expert_used_count);
        trunk = hy4_shape_count(out, "trunk_block_count", 0);
        nextn = hy4_shape_count(out, "nextn_predict_layers", UINT32_MAX);
    }

    if (trunk > 0 && trunk < out->block_count) {
        out->block_count = trunk;
    } else if (nextn != UINT32_MAX && nextn < out->block_count
               && (strncmp(arch, "glm-dsa", 7) == 0
                   || strncmp(arch, "qwen4exp", 8) == 0
                   || hy4)) {
        out->block_count -= nextn;
    }

    bool complete = false;
    if (walked && tensors > 0 && tensors <= (1u << 20)) {
        uint64_t first_disk_only = 0;
        uint64_t disk_only_sum = 0;
        bool truncated = false;
        uint64_t max_extent = 0;
        uint64_t *offsets = malloc(sizeof(uint64_t) * (size_t)tensors);
        uint64_t *experts = malloc(sizeof(uint64_t) * (size_t)tensors);
        int32_t *groups = malloc(sizeof(int32_t) * (size_t)tensors);
        uint64_t expert_count = 0;
        uint64_t total_params = 0, routed_params = 0, active_base_params = 0;
        uint8_t slot_parts[GGUF_MAX_LAYERS] = { 0 };
        uint32_t expert_types[GGUF_MAX_LAYERS][3] = { {0} };
        typedef struct { uint64_t index, offset, bytes; uint32_t type; bool present; } tensor_extent;
        tensor_extent embed = {0}, head = {0};
        tensor_payload_entry *payload =
            groups ? calloc((size_t)tensors, sizeof(*payload)) : NULL;
        const bool v41 = !strcmp(arch, "deepseek41"), muse = !strcmp(arch, "muse-spark");
        const bool glm = !strcmp(arch, "glm5-next"), qwen = !strcmp(arch, "qwen4exp");
        const bool v4 = !strcmp(arch, "deepseek4"), glm_any = glm || !strcmp(arch, "glm-dsa");
        const bool ergo = !strcmp(arch, "ergo");
        const bool mistral5 = !strcmp(arch, "mistral5");
        const bool stream_arch = v41 || v4 || muse || glm_any || ergo || mistral5;
        const char *head_norm = qwen ? "output_hc_norm.weight" : "output_norm.weight";
        int64_t glm_dense = -1;
        int64_t ergo_dense = ergo ? 1 : -1;
        const int64_t *m5_ffn = NULL;
        uint32_t m5_ffn_n = 0;
        for (uint32_t k = 0; glm && k < out->shape_count; k++)
            if (!strcmp(out->shape[k].key, "glm5-next.leading_dense_block_count"))
                glm_dense = out->shape[k].value;
        for (uint32_t k = 0; ergo && k < out->shape_count; k++)
            if (!strcmp(out->shape[k].key, "ergo.leading_dense_block_count"))
                ergo_dense = out->shape[k].value;
        for (uint32_t k = 0; mistral5 && k < out->shape_array_count; k++)
            if (!strcmp(out->shape_array[k].key, "mistral5.layer_ffn_types")) {
                m5_ffn = out->shape_array[k].value;
                m5_ffn_n = out->shape_array[k].count;
            }
        if (!offsets || !experts) { free(offsets); free(experts); offsets = NULL; experts = NULL; }
        for (uint64_t i = 0; i < tensors; i++) {
            char name[256] = "";
            uint32_t dims = 0;
            if (!rd_string(f, name, sizeof(name)) || !rd_u32(f, &dims)) { truncated = true; break; }
            if (!strncmp(name, "mtp.", 4)) {
                unsigned stage = 0;
                int end = 0;
                if (sscanf(name + 4, "%u.%n", &stage, &end) == 1 && end > 0 && stage < 8 &&
                    stage + 1 > out->dspark_stages)
                    out->dspark_stages = stage + 1;
            }
            if (dims > 8) { truncated = true; break; }
            const bool ergo_disk_embed = ergo && strcmp(name, "token_embd.weight") == 0;
            const bool disk_only = disk_only_tensor(name) || ergo_disk_embed;
            tensor_extent *projection = !ergo_disk_embed && strcmp(name, "token_embd.weight") == 0 ? &embed
                                      : strcmp(name, "output.weight") == 0 ? &head : NULL;
            uint64_t dim[4] = { 0 };
            uint64_t elements = 1;
            uint64_t cols = 0, rows = 0, depth = 0;
            for (uint32_t d = 0; d < dims; d++) {
                uint64_t dv = 0;
                if (!rd_u64(f, &dv)) { truncated = true; break; }
                if (d < 4) dim[d] = dv;
                if (d == 0) cols = dv;
                else if (d == 1) rows = dv;
                else if (d == 2) depth = dv;
                elements = dv && elements <= UINT64_MAX / dv ? elements * dv : 0;
                if (strict && !elements) { truncated = true; break; }
            }
            if (truncated) break;
            uint32_t type = 0;
            uint64_t offset = 0;
            if (!rd_u32(f, &type) || !rd_u64(f, &offset)) { truncated = true; break; }
            bool proof_only = false;
            const uint64_t stored_bytes = dims ? tensor_payload(type, elements, strict || stream_arch ? &proof_only : NULL) : 0;
            if (strict) {
                if (!stored_bytes || (alignment && offset % alignment) || stored_bytes > UINT64_MAX - offset) {
                    truncated = true;
                    break;
                }
                const uint64_t end = offset + stored_bytes;
                if (end > max_extent) max_extent = end;
            }
            const uint64_t bytes = proof_only ? 0 : stored_bytes;
            if (projection) *projection = (tensor_extent){i, offset, bytes, type, true};
            if (dims == 2 && strcmp(arch, "qwen4exp") == 0 && strcmp(name, "output.weight") == 0) {
                out->qwen_output_type = type;
                memcpy(out->qwen_output_dims, dim, sizeof(out->qwen_output_dims));
            }
            if (offsets) offsets[i] = offset;
            if (ergo && dims == 2 && !strncmp(name, "blk.", 4)) {
                const char *suffix = strchr(name + 4, '.');
                if (suffix && (!strcmp(suffix, ".attn_qkv.weight") || !strcmp(suffix, ".attn_output.weight")))
                    out->ergo_attn_bytes += stored_bytes;
                else if (suffix && (!strcmp(suffix, ".ffn_up.weight") || !strcmp(suffix, ".ffn_down.weight")))
                    out->ergo_ffn_dense_bytes += stored_bytes;
                else if (suffix && (!strcmp(suffix, ".ffn_up_shexp.weight") || !strcmp(suffix, ".ffn_down_shexp.weight")))
                    out->ergo_ffn_shared_bytes += stored_bytes;
            }
            uint32_t layer = 0;
            const int role = routed_expert_role(name, &layer);
            const bool routed = role != 0;
            if (elements > 0 && !scale_tensor(name) && strncmp(name, "mtp.", 4) != 0 &&
                !nextn_block_tensor(name, out->block_count)) {
                total_params += elements;
                if (!disk_only) {
                    if (routed) routed_params += elements;
                    else active_base_params += elements;
                }
            }
            if (experts && routed) {
                experts[expert_count++] = i;
                if (!out->expert_type) out->expert_type = type;
            }
            if (role && layer < GGUF_MAX_LAYERS) {
                const uint64_t part = expert_slice_bytes(type, dims, dim);
                slot_parts[layer] |= part ? (uint8_t)role : 8;
                out->expert_slot_bytes[layer] += part;
                if (layer >= out->expert_slot_layers) out->expert_slot_layers = layer + 1;
                if (glm) expert_types[layer][role == 1 ? 0 : role == 2 ? 1 : 2] = type;
            }
            if (groups) groups[i] = disk_only
                ? TENSOR_OTHER : tensor_group(name, out->block_count);
            if (payload) {
                const int32_t g = groups[i];
                payload[i].stream_group = g;
                payload[i].off = offset;
                if (glm_any && g == TENSOR_OTHER && tensor_group(name, out->block_count + 1) == (int32_t)out->block_count)
                    payload[i].stream_group = TENSOR_NEXTN;
                if (stream_arch && payload[i].stream_group != TENSOR_OTHER && !routed) {
                    payload[i].known = stored_bytes != 0;
                    payload[i].stream = stored_bytes;
                }
                if (stream_arch && routed && dims == 3 && depth && stored_bytes % depth == 0)
                    payload[i].expert = stored_bytes / depth;
                if (stream_arch && g >= 0 && dims == 2 && stored_bytes) {
                    const char *suffix = strchr(name + 4, '.');
                    if (suffix && (muse || glm_any) && type == DS4Q_TYPE_F32 && !strcmp(suffix, ".ffn_gate_inp.weight"))
                        payload[i].narrow = elements * 2;
                    if (suffix && v4 && type == DS4Q_TYPE_F16 && !strcmp(suffix, ".indexer.attn_q_b.weight"))
                        payload[i].narrow = elements + (cols / 32) * (rows / 32) * 4;
                }
                if (isolated_payload(type, bytes)) payload[i].isolated = bytes;
                const int32_t layer = groups[i];
                const bool glm_layer = glm && glm_dense >= 0;
                const int64_t m5f = (mistral5 && m5_ffn && layer >= 0 && (uint32_t)layer < m5_ffn_n)
                    ? m5_ffn[layer] : 0;
                if ((layer >= 0 && mandatory_layer_tensor(name, v41 || muse || glm || ergo || mistral5,
                      (glm_layer && layer < glm_dense) || (ergo && layer < ergo_dense) || (mistral5 && m5f == 1),
                      v41 || muse || qwen || (glm_layer && layer >= glm_dense) ||
                      (ergo && layer >= ergo_dense) || (mistral5 && m5f == 2))) ||
                    ((v41 || muse || glm || qwen || ergo || mistral5) && !strcmp(name, head_norm)))
                    payload[i].mandatory = bytes;
            }
            if (ergo_disk_embed)
                disk_only_sum += stored_bytes;
            else if (disk_only_tensor(name) && (first_disk_only == 0 || offset < first_disk_only))
                first_disk_only = offset;
        }
        bool any_slot = false;
        const uint8_t want_slot_parts = (ergo || mistral5) ? 6 : 7;
        for (uint32_t l = 0; l < out->expert_slot_layers; l++) {
            if (truncated || slot_parts[l] != want_slot_parts) out->expert_slot_bytes[l] = 0;
            any_slot = any_slot || out->expert_slot_bytes[l];
        }
        if (!any_slot) out->expert_slot_layers = 0;
        if (glm && any_slot) {
            char dense_key[96];
            snprintf(dense_key, sizeof(dense_key), "%s.leading_dense_block_count", arch);
            uint32_t dense = 0;
            for (uint32_t i = 0; i < out->shape_count; i++) {
                if (strcmp(out->shape[i].key, dense_key) != 0) continue;
                const int64_t n = out->shape[i].value;
                if (n > 0) dense = n < GGUF_MAX_LAYERS ? (uint32_t)n : GGUF_MAX_LAYERS;
                break;
            }
            out->expert_resident_layers = out->block_count < out->expert_slot_layers ?
                out->block_count : out->expert_slot_layers;
            for (uint32_t l = dense; l < out->expert_resident_layers; l++)
                out->expert_resident[l] = out->expert_slot_bytes[l] != 0 && glm_resident_expert_types(expert_types[l]);
        }
        if (truncated) {
            out->qwen_output_dims[0] = 0;
            out->ergo_attn_bytes = 0;
            out->ergo_ffn_dense_bytes = 0;
            out->ergo_ffn_shared_bytes = 0;
        }
        if (out->qwen_output_dims[0] && out->token_count) {
            const uint64_t rows = out->qwen_output_dims[1];
            uint64_t base = rows < 65536u ? rows : 65536u;
            for (size_t i = 0; i < sizeof(qwen_marker_ids) / sizeof(*qwen_marker_ids); i++)
                if (qwen_marker_ids[i] >= 65536u && qwen_marker_ids[i] < rows) base++;
            if (base < rows) out->qwen_base_rows = (uint32_t)base;
        }
        if (!truncated) {
            long pos = ftell(f);
            if (pos > 0) {
                uint64_t data_start = (uint64_t)pos;
                if (alignment > 1)
                    data_start = (data_start + alignment - 1) / alignment * alignment;
                out->data_start = data_start;
                complete = data_start <= out->file_bytes && max_extent <= out->file_bytes - data_start;
                if (first_disk_only > 0) {
                    uint64_t resident = data_start + first_disk_only;
                    if (resident > 0 && resident < out->file_bytes) {
                        out->resident_bytes = resident;
                        out->disk_only_bytes = out->file_bytes - resident;
                    }
                } else if (disk_only_sum > 0 && disk_only_sum < out->file_bytes) {
                    out->disk_only_bytes = disk_only_sum;
                    out->resident_bytes = out->file_bytes - disk_only_sum;
                }
                if (experts && expert_count > 0 && offsets) {
                    uint64_t data_end = out->file_bytes > data_start
                        ? out->file_bytes - data_start : 0;
                    for (uint64_t e = 0; e < expert_count; e++) {
                        uint64_t lo = offsets[experts[e]];
                        uint64_t hi = data_end;
                        if (first_disk_only > 0 && lo < first_disk_only)
                            hi = first_disk_only < hi ? first_disk_only : hi;
                        for (uint64_t j = 0; j < tensors; j++) {
                            const uint64_t o = offsets[j];
                            if (o > lo && o < hi) hi = o;
                        }
                        if (hi > lo) out->expert_bytes += hi - lo;
                    }
                }
                uint64_t *sorted = offsets && groups
                    ? malloc(sizeof(uint64_t) * (size_t)tensors) : NULL;
                if (sorted && out->block_count > 0 && out->block_count <= GGUF_MAX_LAYERS) {
                    memcpy(sorted, offsets, sizeof(uint64_t) * (size_t)tensors);
                    qsort(sorted, (size_t)tensors, sizeof(uint64_t), cmp_u64);
                    const uint64_t data_end = out->file_bytes > data_start
                        ? out->file_bytes - data_start : 0;
                    if (embed.offset > data_end || embed.bytes > data_end - embed.offset) embed.bytes = 0;
                    if (head.offset > data_end || head.bytes > data_end - head.offset) head.bytes = 0;
                    out->embed_payload_bytes = embed.bytes;
                    out->head_payload_min = head.bytes;
                    out->embed_head_overlap_known = (!embed.present || embed.bytes) && (!head.present || head.bytes);
                    uint64_t projection_overlap = 0;
                    if (embed.bytes && head.bytes) {
                        const uint64_t lo = embed.offset > head.offset ? embed.offset : head.offset;
                        const uint64_t ea = embed.offset + embed.bytes, ha = head.offset + head.bytes;
                        const uint64_t hi = ea < ha ? ea : ha;
                        if (hi > lo) projection_overlap = hi - lo;
                    }
                    if (projection_overlap && !isolated_payload(embed.type, embed.bytes) &&
                        !isolated_payload(head.type, head.bytes)) {
                        const uint64_t lo = embed.offset < head.offset ? embed.offset : head.offset;
                        const uint64_t ea = embed.offset + embed.bytes, ha = head.offset + head.bytes;
                        const uint64_t hi = ea > ha ? ea : ha;
                        bool mergeable = payload != NULL;
                        for (uint64_t t = 0; mergeable && t < tensors; t++) {
                            const uint64_t off = offsets[t], bytes = payload[t].isolated;
                            if (bytes && off < hi && off <= data_end && bytes <= data_end - off &&
                                off + bytes > lo) mergeable = false;
                        }
                        out->embed_head_overlap_known = mergeable;
                        if (mergeable) out->embed_head_overlap_bytes = projection_overlap;
                    }
                    for (uint64_t t = 0; t < tensors; t++) {
                        if (groups[t] == TENSOR_OTHER) continue;
                        const uint64_t lo = offsets[t];
                        uint64_t hi = data_end;
                        if (first_disk_only > 0 && lo < first_disk_only && first_disk_only < hi)
                            hi = first_disk_only;
                        size_t a = 0, z = (size_t)tensors;
                        while (a < z) {
                            const size_t mid = a + (z - a) / 2;
                            if (sorted[mid] <= lo) a = mid + 1; else z = mid;
                        }
                        if (a < (size_t)tensors && sorted[a] < hi) hi = sorted[a];
                        const uint64_t span = hi > lo ? hi - lo : 0;
                        const uint64_t named = t == embed.index && embed.present ? embed.bytes
                                             : t == head.index && head.present ? head.bytes : 0;
                        uint64_t minimum = 0;
                        if (payload && payload[t].mandatory) {
                            const uint64_t bytes = payload[t].mandatory;
                            if (payload[t].isolated && lo <= data_end && bytes <= data_end - lo)
                                minimum = bytes;
                            else if (!(embed.bytes && lo >= embed.offset && lo < embed.offset + embed.bytes) &&
                                     !(head.bytes && lo >= head.offset && lo < head.offset + head.bytes) &&
                                     !(a > 1 && sorted[a - 2] == lo))
                                minimum = bytes < span ? bytes : span;
                        }
                        const uint64_t estimate = named ? named : span > minimum ? span : minimum;
                        if (groups[t] == TENSOR_EMBED) out->embed_bytes += estimate;
                        else if (groups[t] == TENSOR_HEAD) {
                            out->head_bytes += estimate;
                            out->head_payload_min += minimum;
                        } else {
                            out->layer_bytes[groups[t]] += estimate;
                            out->layer_payload_min[groups[t]] += minimum;
                            if (payload && payload[t].narrow)
                                out->layer_narrow_bytes[groups[t]] += payload[t].narrow;
                        }
                    }
                    if (payload && stream_arch)
                        out->stream_measured = stream_page_profile(out, payload, (size_t)tensors, data_start, data_end,
                                                                  glm_any && !head.present, ergo, mistral5);
                    out->layers_measured = true;
                    for (uint32_t l = 0; l < out->block_count; l++)
                        if (!out->layer_bytes[l]) out->layers_measured = false;
                }
                free(sorted);
            }
        }
        if (!truncated) {
            out->parameter_count = total_params;
            if (routed_params > 0 && out->expert_count > 0 && out->expert_used_count > 0 &&
                out->expert_used_count < out->expert_count) {
                out->active_parameter_count = active_base_params +
                    (uint64_t)((double)routed_params * ((double)out->expert_used_count / (double)out->expert_count));
            } else {
                const uint64_t active_all = active_base_params + routed_params;
                out->active_parameter_count = active_all > 0 ? active_all : total_params;
            }
        }
        free(offsets);
        free(experts);
        free(groups);
        free(payload);
    }
    fclose(f);

    if (strict && !complete) {
        snprintf(out->detail, sizeof(out->detail), "incomplete or unsupported tensor extents");
        return;
    }
    if (!arch[0]) {
        snprintf(out->detail, sizeof(out->detail), "no general.architecture in the file");
        return;
    }
    snprintf(out->arch, sizeof(out->arch), "%s", arch);
    out->ds4_family = gguf_arch_supported(arch);
    if (out->dspark_stages) dspark_shape(out);
    out->readable = true;
}

void gguf_read(const char *path, gguf_header *out) {
    memset(out, 0, sizeof(*out));
    out->vision_sidecar = -1;
    struct stat st;
    if (stat(path, &st) != 0) {
        snprintf(out->detail, sizeof(out->detail), "%s", strerror(errno));
        return;
    }
    out->file_bytes = out->resident_bytes = (uint64_t)st.st_size;
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(out->detail, sizeof(out->detail), "%s", strerror(errno));
        return;
    }
    gguf_read_file(f, out, false);
}

void gguf_proof_read(int fd, gguf_header *out) {
    memset(out, 0, sizeof(*out));
    out->vision_sidecar = -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return;
    const int scan = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (scan < 0) return;
    FILE *f = fdopen(scan, "rb");
    if (!f) { close(scan); return; }
    out->file_bytes = out->resident_bytes = (uint64_t)st.st_size;
    gguf_read_file(f, out, true);
    if (lseek(fd, 0, SEEK_SET) != 0) out->readable = false;
}
