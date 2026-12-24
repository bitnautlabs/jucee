#include "ds4_internal.h"

#define ERGO_ARCH "ergo"
#define ERGO_KEY(name) ERGO_ARCH "." name

static uint32_t g_ergo_calib_hash;

const char *ds4_ergo_default_system(void) {
    return "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
           "Do not present yourself as a real human being; act as a helpful assistant.";
}

static uint64_t g_ergo_batch_grouped_layers;
static uint64_t g_ergo_batch_fast_layers;
static uint64_t g_ergo_batch_fence_layers;
static uint64_t g_ergo_batch_tp_steps;

void ds4_ergo_batch_stats(uint64_t *grouped_layers, uint64_t *fast_layers,
                          uint64_t *fence_layers, uint64_t *tp_steps) {
    if (grouped_layers) *grouped_layers = g_ergo_batch_grouped_layers;
    if (fast_layers) *fast_layers = g_ergo_batch_fast_layers;
    if (fence_layers) *fence_layers = g_ergo_batch_fence_layers;
    if (tp_steps) *tp_steps = g_ergo_batch_tp_steps;
}

bool ds4_ergo_batch_gpu_argmax_set(ds4_session *s, bool allow) {
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    ds4_session_set_greedy_request(s, allow);
    ds4_session_set_batch_gpu_argmax(s, allow, NULL);
    return true;
#else
    (void)s;
    (void)allow;
    return false;
#endif
}

static bool ergo_layer_is_sliding(uint32_t il) {
    return g_ds4_shape.n_full_attn_interval > 0u &&
           ((il + 1u) % g_ds4_shape.n_full_attn_interval) != 0u;
}

uint64_t ds4_ergo_tp_ffn_row_bytes(uint32_t model_id, uint32_t n_embd, uint32_t world) {
    if (model_id != DS4_VARIANT_ERGO || !ds4_env_flag("DS4_ERGO_TP_FFN_SPLIT", true)) return 0u;
    if (world >= 2u && (DS4_N_FF_DENSE < world || g_ds4_shape.n_ff_shared < world)) return 0u;
    return 2ull * (uint64_t)n_embd * sizeof(float);
}

#ifdef DS4_NO_GPU
void ds4_ergo_set_vocab_slice(ds4_session *s, bool on) {
    (void)s;
    (void)on;
}
#endif

static uint32_t ergo_fnv1a_32(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void config_validate_ergo_model(const ds4_model *m) {
    ds4_shape s;
    memset(&s, 0, sizeof(s));
    s.name = "Amazon Ergo";
    s.family = DS4_MODEL_FAMILY_ERGO;
    s.variant = DS4_VARIANT_ERGO;

    s.n_layer = required_u32(m, ERGO_KEY("block_count"));
    s.n_embd = required_u32(m, ERGO_KEY("embedding_length"));
    s.n_head = required_u32(m, ERGO_KEY("attention.head_count"));
    s.n_head_kv = required_u32(m, ERGO_KEY("attention.head_count_kv"));
    s.n_head_dim = required_u32(m, ERGO_KEY("attention.key_length"));
    s.n_value_dim = s.n_head_dim;
    s.n_rot = s.n_head_dim;
    s.n_swa = required_u32(m, ERGO_KEY("attention.sliding_window"));
    s.n_full_attn_interval = required_u32(m, ERGO_KEY("attention.global_period"));
    s.n_leading_dense = required_u32(m, ERGO_KEY("leading_dense_block_count"));
    s.n_ff_dense = required_u32(m, ERGO_KEY("feed_forward_length"));
    s.n_ff_shared = required_u32(m, ERGO_KEY("expert_shared_feed_forward_length"));
    s.n_expert = required_u32(m, ERGO_KEY("expert_count"));
    s.n_expert_used = required_u32(m, ERGO_KEY("expert_used_count"));
    s.n_expert_shared = 1u;
    s.n_ff_exp = required_u32(m, ERGO_KEY("expert_feed_forward_length"));
    s.n_hc = 1u;
    s.rms_eps = required_f32(m, ERGO_KEY("attention.layer_norm_rms_epsilon"));
    s.expert_weight_scale = required_f32(m, ERGO_KEY("expert_weights_scale"));
    s.rope_freq_base = required_f32(m, ERGO_KEY("rope.freq_base"));
    s.rope_scale_factor = 1.0f;

    if (s.n_head_kv == 0u || s.n_head % s.n_head_kv != 0u)
        ds4_die("Ergo's head_count is not a multiple of head_count_kv");
    if (s.n_head_dim == 0u || s.n_head_dim > 128u || (s.n_head_dim & 1u) != 0u)
        ds4_die("Ergo's attention key_length must be even and at most 128");
    if (s.n_full_attn_interval == 0u)
        ds4_die("Ergo's attention.global_period must be positive");
    if (s.n_leading_dense > s.n_layer)
        ds4_die("Ergo's leading_dense_block_count exceeds block_count");
    if (s.n_expert_used == 0u || s.n_expert_used > s.n_expert)
        ds4_die("Ergo's expert_used_count is not within expert_count");

    ds4_array_ref tokens;
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING)
        ds4_die("Ergo's token table is missing");
    s.n_vocab = (uint32_t)tokens.len;

    family_limit("Ergo", "layer count", s.n_layer, DS4_MAX_LAYER);
    family_limit("Ergo", "embedding width", s.n_embd, DS4_MAX_EMBD);
    family_limit("Ergo", "vocabulary size", s.n_vocab, DS4_MAX_VOCAB);
    family_limit("Ergo", "head count", s.n_head, DS4_MAX_HEAD);
    family_limit("Ergo", "KV head count", s.n_head_kv, DS4_MAX_HEAD_KV);
    family_limit("Ergo", "expert count", s.n_expert, DS4_MAX_EXPERT);
    family_limit("Ergo", "experts a token", s.n_expert_used, DS4_MAX_EXPERT_USED);
    family_limit("Ergo", "expert width", s.n_ff_exp, DS4_MAX_FF_EXP);
    family_limit("Ergo", "window", s.n_swa, DS4_MAX_SWA);

    ds4_str calib = {0};
    g_ergo_calib_hash = 0u;
    if (model_get_string(m, ERGO_KEY("calibration.sha256"), &calib)) {
        if (calib.len != 64u) ds4_die("Ergo's calibration.sha256 must be 64 characters");
        g_ergo_calib_hash = ergo_fnv1a_32(calib.ptr, (size_t)calib.len);
    }

    g_ds4_shape = s;
}

static bool ergo_family_check(ds4_engine *e, const ds4_engine_options *opt,
                              const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    (void)e; (void)opt; (void)gpu_cfg; (void)load;
    if (DS4_N_HEAD_DIM == 0u || DS4_N_HEAD_DIM > 128u || (DS4_N_HEAD_DIM & 1u) != 0u) {
        fprintf(stderr, "ds4: Ergo attention requires even head_dim <= 128; this file has %u\n", DS4_N_HEAD_DIM);
        return false;
    }
    return true;
}

static void weights_bind_ergo_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    l->attn_norm           = required_tensorf(m, "blk.%u.attn_norm.weight", il);
    l->attn_qkv            = required_tensorf(m, "blk.%u.attn_qkv.weight", il);
    l->attn_q_norm         = required_tensorf(m, "blk.%u.attn_q_norm.weight", il);
    l->attn_k_norm         = required_tensorf(m, "blk.%u.attn_k_norm.weight", il);
    l->attn_output         = required_tensorf(m, "blk.%u.attn_output.weight", il);
    l->post_attention_norm = required_tensorf(m, "blk.%u.post_attn_norm.weight", il);
    l->attn_residual       = required_tensorf(m, "blk.%u.attn_residual.weight", il);
    l->ffn_norm            = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
    l->post_ffw_norm       = required_tensorf(m, "blk.%u.post_ffn_norm.weight", il);
    l->ffn_residual        = required_tensorf(m, "blk.%u.ffn_residual.weight", il);
    if (il < DS4_N_LEADING_DENSE) {
        l->ffn_up          = required_tensorf(m, "blk.%u.ffn_up.weight", il);
        l->ffn_down        = required_tensorf(m, "blk.%u.ffn_down.weight", il);
    } else {
        l->ffn_up_shexp    = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
        l->ffn_down_shexp  = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
        l->ffn_gate_inp    = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
        l->ffn_exp_probs_b = required_tensorf(m, "blk.%u.exp_probs_b.weight", il);
        l->ffn_exp_norm    = required_tensorf(m, "blk.%u.ffn_exp_norm.weight", il);
        l->ffn_shexp_norm  = required_tensorf(m, "blk.%u.ffn_shexp_norm.weight", il);
        l->ffn_up_exps     = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
        l->ffn_down_exps   = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
    }
}

static bool weights_ergo_layer_has_required(const ds4_layer_weights *l, uint32_t il) {
    if (!l->attn_norm || !l->attn_qkv || !l->attn_q_norm || !l->attn_k_norm || !l->attn_output ||
        !l->post_attention_norm || !l->attn_residual || !l->ffn_norm || !l->post_ffw_norm || !l->ffn_residual)
        return false;
    if (il < DS4_N_LEADING_DENSE) return l->ffn_up && l->ffn_down;
    return l->ffn_up_shexp && l->ffn_down_shexp && l->ffn_gate_inp && l->ffn_exp_probs_b &&
           l->ffn_exp_norm && l->ffn_shexp_norm && l->ffn_up_exps && l->ffn_down_exps;
}

static bool ergo_expert_type_ok(uint32_t t) {
    return t == DS4_TENSOR_IQ2_XXS || t == DS4_TENSOR_Q2_K || t == DS4_TENSOR_MXFP4;
}

static uint64_t ergo_dense_slice_bytes(const ds4_tensor *t, uint64_t width) {
    return t->type == DS4_TENSOR_Q8_0 ? width / 32u * 34u : width * 2u;
}

static uint64_t ergo_dense_row_bytes(const ds4_tensor *t) {
    return ergo_dense_slice_bytes(t, t->dim[0]);
}

static void ergo_expect_dense(const ds4_tensor *t, const char *role, uint32_t il, uint64_t in_dim, uint64_t out_dim,
                              uint64_t cut_unit) {
    if (!t) ds4_die("internal error: missing Ergo dense tensor while validating layout");
    const bool q8 = t->type == DS4_TENSOR_Q8_0;
    const bool cut_ok = cut_unit == 0u || ((cut_unit % 32u) == 0u && in_dim >= DS4_TP_SHARE_SLOTS * 32u);
    if (t->type != DS4_TENSOR_BF16 && !(q8 && (in_dim % 32u) == 0u && cut_ok)) {
        char msg[224];
        snprintf(msg, sizeof(msg),
                 "Ergo blk.%u.%s.weight has unsupported quant type %u (expected BF16, or Q8_0 on a width "
                 "that splits across Macs in 32s)",
                 il, role, (unsigned)t->type);
        ds4_die(msg);
    }
    tensor_expect_layout(t, t->type, 2, in_dim, out_dim, 0);
}

static void weights_validate_ergo_layout(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end,
                                         bool require_token_embd, bool require_output) {
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM;
    const uint64_t QD = (uint64_t)DS4_N_HEAD * D;
    const uint64_t QKV = ((uint64_t)DS4_N_HEAD + 2u * (uint64_t)DS4_N_HEAD_KV) * D;
    const uint64_t N = DS4_N_EXPERT, FF = DS4_N_FF_EXP;
    const uint64_t FFD = DS4_N_FF_DENSE, FFS = g_ds4_shape.n_ff_shared;
    if (require_token_embd)
        tensor_expect_layout(w->token_embd, DS4_TENSOR_F32, 2, E, DS4_N_VOCAB, 0);
    if (require_output) {
        tensor_expect_layout(w->output_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(w->output, DS4_TENSOR_BF16, 2, E, DS4_N_VOCAB, 0);
    }
    if (layer_end == UINT32_MAX) layer_end = DS4_N_LAYER - 1u;
    if (layer_start >= DS4_N_LAYER || layer_end >= DS4_N_LAYER || layer_end < layer_start)
        ds4_die("invalid layer range in Ergo weight layout validation");
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        tensor_expect_layout(l->attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        ergo_expect_dense(l->attn_qkv, "attn_qkv", il, E, QKV, 0u);
        tensor_expect_layout(l->attn_q_norm, DS4_TENSOR_F32, 1, D, 0, 0);
        tensor_expect_layout(l->attn_k_norm, DS4_TENSOR_F32, 1, D, 0, 0);
        ergo_expect_dense(l->attn_output, "attn_output", il, QD, E, (uint64_t)(DS4_N_HEAD / DS4_N_HEAD_KV) * DS4_N_HEAD_DIM);
        tensor_expect_layout(l->post_attention_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->attn_residual, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->post_ffw_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_residual, DS4_TENSOR_F32, 1, E, 0, 0);
        if (il < DS4_N_LEADING_DENSE) {
            ergo_expect_dense(l->ffn_up, "ffn_up", il, E, FFD, 0u);
            ergo_expect_dense(l->ffn_down, "ffn_down", il, FFD, E, 32u);
        } else {
            ergo_expect_dense(l->ffn_up_shexp, "ffn_up_shexp", il, E, FFS, 0u);
            ergo_expect_dense(l->ffn_down_shexp, "ffn_down_shexp", il, FFS, E, 32u);
            tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_BF16, 2, E, N, 0);
            tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, N, 0, 0);
            tensor_expect_layout(l->ffn_exp_norm, DS4_TENSOR_F32, 2, E, N, 0);
            tensor_expect_layout(l->ffn_shexp_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            if (!ergo_expert_type_ok(l->ffn_up_exps->type)) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "Ergo blk.%u.ffn_up_exps.weight has unsupported quant type %u (expected IQ2_XXS, Q2_K, or MXFP4)",
                         il, (unsigned)l->ffn_up_exps->type);
                ds4_die(msg);
            }
            if (!ergo_expert_type_ok(l->ffn_down_exps->type)) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "Ergo blk.%u.ffn_down_exps.weight has unsupported quant type %u (expected IQ2_XXS, Q2_K, or MXFP4)",
                         il, (unsigned)l->ffn_down_exps->type);
                ds4_die(msg);
            }
            tensor_expect_layout(l->ffn_up_exps, l->ffn_up_exps->type, 3, E, FF, N);
            tensor_expect_layout(l->ffn_down_exps, l->ffn_down_exps->type, 3, FF, E, N);
        }
    }
}

typedef struct {
    int next, prev;
    size_t begin, end;
} ergo_symbol;

typedef struct {
    int rank, left, right;
    size_t end;
} ergo_pair;

static bool ergo_pair_before(ergo_pair a, ergo_pair b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static void ergo_offer_pair(const ds4_vocab *v, const char *text, ergo_symbol *s, int left,
                            ergo_pair *heap, int *n) {
    if (left < 0 || s[left].next < 0) return;
    const int right = s[left].next;
    owned_str a = { (char *)text + s[left].begin, s[left].end - s[left].begin };
    owned_str b = { (char *)text + s[right].begin, s[right].end - s[right].begin };
    const int rank = bpe_rank(v, &a, &b);
    if (rank < 0) return;
    ergo_pair p = { rank, left, right, s[right].end };
    int i = (*n)++;
    while (i && ergo_pair_before(p, heap[(i - 1) / 2])) {
        heap[i] = heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    heap[i] = p;
}

static void ergo_bpe_span(const ds4_vocab *v, const char *text, const uint64_t *orig,
                          size_t start_off, size_t len, uint64_t base, token_vec *out) {
    if (!len) return;
    if (len > INT_MAX / 3) ds4_die("Ergo tokenizer input too long");
    ergo_symbol *s = xcalloc(len, sizeof(*s));
    ergo_pair *heap = xcalloc(3 * len, sizeof(*heap));
    int count = 0, n = 0;
    for (size_t i = 0; i < len;) {
        unsigned width = utf8_len_from_first_byte((uint8_t)text[i]);
        if (width > len - i) width = 1u;
        s[count] = (ergo_symbol){ count + 1, count - 1, i, i + width };
        count++;
        i += width;
    }
    s[count - 1].next = -1;
    for (int i = 0; i < count - 1; i++)
        ergo_offer_pair(v, text, s, i, heap, &n);
    while (n) {
        ergo_pair best = heap[0], last = heap[--n];
        int i = 0;
        while (2 * i + 1 < n) {
            int c = 2 * i + 1;
            if (c + 1 < n && ergo_pair_before(heap[c + 1], heap[c])) c++;
            if (!ergo_pair_before(heap[c], last)) break;
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = last;
        const int l = best.left, r = best.right;
        if (s[l].next != r || s[r].end != best.end) continue;
        s[l].end = s[r].end;
        s[l].next = s[r].next;
        s[r].next = -2;
        if (s[l].next >= 0) s[s[l].next].prev = l;
        ergo_offer_pair(v, text, s, s[l].prev, heap, &n);
        ergo_offer_pair(v, text, s, l, heap, &n);
    }
    for (int i = 0; i >= 0; i = s[i].next) {
        int token = -1;
        if (table_get(&v->token_to_id, text + s[i].begin, s[i].end - s[i].begin, &token)) {
            token_vec_push_off(out, token, base + orig[start_off + s[i].begin],
                               base + orig[start_off + s[i].end]);
        } else {
            for (size_t j = s[i].begin; j < s[i].end; j++) {
                token_vec_push_off(out, v->ergo_byte_id[(uint8_t)text[j]],
                                   base + orig[start_off + j],
                                   base + orig[start_off + j + 1]);
            }
        }
    }
    free(heap);
    free(s);
}

static void ergo_tokenize_text(const ds4_vocab *v, const char *text, uint64_t base, token_vec *out) {
    const size_t len = strlen(text);
    if (len > INT_MAX / 3) ds4_die("Ergo tokenizer input too long");
    char *buf = xmalloc(3 * len + 1);
    uint64_t *orig = xmalloc((3 * len + 1) * sizeof(*orig));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') {
            buf[n] = (char)0xe2; orig[n++] = i;
            buf[n] = (char)0x96; orig[n++] = i;
            buf[n] = (char)0x81; orig[n++] = i;
        } else {
            buf[n] = text[i];
            orig[n++] = i;
        }
    }
    orig[n] = len;
    size_t start = 0;
    for (size_t i = 0; i < n;) {
        size_t matched = 0;
        int id = -1;
        if (v->ergo_added_start[(uint8_t)buf[i]]) {
            for (int j = 0; j < v->ergo_added_count; j++) {
                const ds4_str t = v->token[j];
                if (t.len > matched && t.len <= n - i && !memcmp(buf + i, t.ptr, (size_t)t.len)) {
                    matched = (size_t)t.len;
                    id = j;
                }
            }
        }
        if (id < 0) {
            i++;
            continue;
        }
        ergo_bpe_span(v, buf + start, orig, start, i - start, base, out);
        token_vec_push_off(out, id, base + orig[i], base + orig[i + matched]);
        i += matched;
        start = i;
    }
    ergo_bpe_span(v, buf + start, orig, start, n - start, base, out);
    free(orig);
    free(buf);
}

static void vocab_ergo_markers(ds4_vocab *vocab, const ds4_model *model) {
    if (!model_get_token_id(model, "tokenizer.ggml.bos_token_id", &vocab->bos_id))
        vocab->bos_id = vocab_lookup(vocab, "<bos>");
    vocab->eos_id = vocab_lookup(vocab, "<ctrl100>");
    vocab->endoftext_id = vocab_lookup(vocab, "<eos>");
    vocab->im_start_id = vocab_lookup(vocab, "<ctrl0>");
    vocab->im_end_id = vocab->eos_id;
    vocab->think_start_id = vocab_lookup(vocab, "<ctrl1>");
    vocab->think_end_id = vocab_lookup(vocab, "<ctrl2>");
    vocab->tool_call_start_id = vocab_lookup(vocab, "<ctrl3>");
    vocab->tool_call_end_id = vocab_lookup(vocab, "<ctrl4>");
    vocab->system_id = -1;
    vocab->user_id = -1;
    vocab->assistant_id = -1;
    vocab->observation_id = -1;
    vocab->sop_id = -1;
    vocab->tool_response_start_id = -1;
    vocab->tool_response_end_id = -1;
    vocab->arg_key_start_id = -1;
    vocab->arg_key_end_id = -1;
    vocab->arg_value_start_id = -1;
    vocab->arg_value_end_id = -1;
    vocab->dsml_id = -1;
    vocab->start_id = -1;
    vocab->message_id = -1;
    vocab->eom_id = -1;
    vocab->eot_id = -1;

    for (int b = 0; b < 256; b++) {
        char name[8];
        snprintf(name, sizeof(name), "<0x%02X>", b);
        vocab->ergo_byte_id[b] = vocab_lookup(vocab, name);
    }
    vocab->ergo_added_count = vocab->ergo_byte_id[0] > 0 ? vocab->ergo_byte_id[0] : 0;
    memset(vocab->ergo_added_start, 0, sizeof(vocab->ergo_added_start));
    for (int j = 0; j < vocab->ergo_added_count; j++) {
        if (vocab->token[j].len > 0)
            vocab->ergo_added_start[(uint8_t)vocab->token[j].ptr[0]] = 1;
    }

    vocab->extra_special_id = xmalloc((size_t)(vocab->ergo_added_count > 0 ? vocab->ergo_added_count : 1) *
                                      sizeof(vocab->extra_special_id[0]));
    vocab->n_extra_special = 0;
    for (int j = 0; j < vocab->ergo_added_count; j++) {
        if (vocab->token[j].len > 0) vocab->extra_special_id[vocab->n_extra_special++] = j;
    }
    vocab_index_extra_specials(vocab);
}

static void ergo_chat_think_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode, token_vec *out) {
    (void)vocab;
    (void)think_mode;
    (void)out;
}

static void ergo_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role, const char *content) {
    if (tokens->len) ergo_tokenize_text(vocab, "\n", 0, tokens);
    const char *label = !strcmp(role, "assistant") ? "Assistant"
                      : !strcmp(role, "user") ? "User"
                      : (!strcmp(role, "tool") || !strcmp(role, "function")) ? "CodeExecutor"
                      : "System";
    ergo_tokenize_text(vocab, label, 0, tokens);
    token_vec_push(tokens, vocab->im_start_id);
    if (!strcmp(role, "assistant")) {
        token_vec_push(tokens, vocab->think_start_id);
        token_vec_push(tokens, vocab->think_end_id);
    }
    ergo_tokenize_text(vocab, content ? content : "", 0, tokens);
    token_vec_push(tokens, vocab->eos_id);
}

static void ergo_chat_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode, token_vec *out) {
    if (!out->len) {
        ergo_tokenize_text(vocab, "System", 0, out);
        token_vec_push(out, vocab->im_start_id);
        ergo_tokenize_text(vocab, ds4_ergo_default_system(), 0, out);
        token_vec_push(out, vocab->eos_id);
    }
    ergo_tokenize_text(vocab, "\nAssistant<ctrl0><ctrl1>", 0, out);
    if (!ds4_think_mode_enabled(think_mode))
        token_vec_push(out, vocab->think_end_id);
}

static void ergo_encode_chat_prompt(const ds4_vocab *vocab, const char *system, const char *prompt,
                                    ds4_think_mode think_mode, token_vec *out) {
    const char *sys = system ? system : ds4_ergo_default_system();
    ergo_tokenize_text(vocab, "System", 0, out);
    token_vec_push(out, vocab->im_start_id);
    ergo_tokenize_text(vocab, sys, 0, out);
    token_vec_push(out, vocab->eos_id);
    ergo_tokenize_text(vocab, "\nUser", 0, out);
    token_vec_push(out, vocab->im_start_id);
    ergo_tokenize_text(vocab, prompt ? prompt : "", 0, out);
    token_vec_push(out, vocab->eos_id);
    ergo_chat_assistant_prefix(vocab, think_mode, out);
}

static uint32_t ergo_live_rows(uint32_t il, uint32_t rows) {
    return ergo_layer_is_sliding(il) && rows > DS4_N_SWA ? DS4_N_SWA : rows;
}

static uint64_t ds4_ergo_payload_layer_bytes(uint32_t il, uint32_t rows) {
    return 2ull * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * ergo_live_rows(il, rows) * sizeof(uint16_t);
}

static void ds4_ergo_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx,
                                    uint32_t kv_heads, uint32_t rows, uint32_t vocab) {
    (void)graph_ctx;
    const uint32_t tmp[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, ctx, prefill_cap, g_ergo_calib_hash,
        (DS4_N_SWA & 0xffffu) | ((g_ds4_shape.n_full_attn_interval & 0xffffu) << 16),
        DS4_N_EMBD, rows, DS4_N_LAYER, DS4_N_HEAD_DIM, kv_heads, vocab, DS4_ERGO_PAYLOAD_TAG,
    };
    memcpy(h, tmp, sizeof(tmp));
}

static bool ds4_ergo_payload_header_ok(const uint32_t *h, uint32_t vocab, uint32_t kv_heads) {
    const uint32_t swa_pack = (DS4_N_SWA & 0xffffu) | ((g_ds4_shape.n_full_attn_interval & 0xffffu) << 16);
    return h[0] == DS4_SESSION_PAYLOAD_MAGIC && h[1] == DS4_SESSION_PAYLOAD_VERSION &&
           h[4] == g_ergo_calib_hash && h[5] == swa_pack &&
           h[6] == DS4_N_EMBD && h[8] == DS4_N_LAYER && h[9] == DS4_N_HEAD_DIM &&
           h[10] == kv_heads && h[11] == vocab && h[12] == DS4_ERGO_PAYLOAD_TAG;
}

static uint64_t ergo_stage_payload_layers_bytes(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    uint64_t bytes = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++)
        bytes += ds4_ergo_payload_layer_bytes(il, rows);
    return bytes;
}

static void ergo_stage_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx,
                                      uint32_t rows, uint32_t vocab) {
    ds4_ergo_payload_header(h, ctx, prefill_cap, graph_ctx, DS4_N_HEAD_KV, rows, vocab);
}

static bool ergo_stage_payload_header_ok(const uint32_t *h, uint32_t vocab) {
    return ds4_ergo_payload_header_ok(h, vocab, DS4_N_HEAD_KV);
}

static const ds4_stage_payload_shape ergo_payload_shape = {
    DS4_ERGO_PAYLOAD_TAG, 0, ergo_stage_payload_layers_bytes, ergo_stage_payload_header,
    ergo_stage_payload_header_ok,
};

static inline uint32_t ergo_ring_min_after_write(uint32_t ring_min_pos, uint32_t ring_cap, uint32_t end) {
    if (ring_cap == 0u || end <= ring_cap) return ring_min_pos;
    const uint32_t oldest = end - ring_cap;
    return oldest > ring_min_pos ? oldest : ring_min_pos;
}

static inline uint32_t ergo_ring_min_for_restore(uint32_t rows, uint32_t swa) {
    return rows > swa ? rows - swa : 0u;
}

static inline bool ergo_ring_rewind_allowed(uint32_t pos, uint32_t ring_min_pos, uint32_t swa, uint32_t target) {
    if (target > pos) return false;
    if (target == 0u) return true;
    const uint32_t first = target > swa ? target - swa : 0u;
    return first >= ring_min_pos;
}

#ifndef DS4_NO_GPU

enum {
    ERGO_DEFAULT_PREFILL_CAP = 2048,
    ERGO_MAX_PREFILL_CAP = 8192,
    ERGO_FILE_BUFFER = 16 * 1024 * 1024,
    ERGO_RANK_STATE_U32 = 3,
    ERGO_SEAT_GUARD = 0x4572676fu,
};

typedef struct {
    ds4_gpu_tensor *up, *down;
    void *up_ptr, *down_ptr;
    uint64_t age;
    int key;
} ergo_slot;

typedef struct {
    uint64_t up_off, down_off;
    void *up_ptr, *down_ptr;
    uint32_t pairs, index;
} ergo_job;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work, finished;
    pthread_t workers[4];
    int started, fd;
    bool stop, error;
    ergo_job *jobs;
    uint32_t *done, head, end, completed;
    uint64_t up_bytes, down_bytes;
    ergo_slot *slots;
} ergo_io;

typedef struct ds4_ergo_workspace {
    uint32_t prefill_cap;
    uint64_t scratch_bytes;
    ds4_gpu_tensor *rope, *state, *norm, *qkv, *q, *attn, *branch, *mid, *shared;
    ds4_gpu_tensor *expert_x, *expert_y, *routes, *map, *scores, *prob, *owned_mask;
    ds4_gpu_tensor *batch_logits, *batch_argmax;
    int *map_host, *owned_host;
    float *scores_host, *prob_host, *emb_host;
    bool streaming;
    uint32_t nslots;
    uint32_t main_cap;
    uint32_t bank_slots;
    uint32_t staged_layer;
    uint32_t stage_hits, stage_misses;
    ergo_io io;
    ergo_slot banks[2];
    int *directory;
    uint64_t epoch, read_bytes, hits, misses, staged_reads, staged_used;
    uint32_t preloaded_count;
} ds4_ergo_workspace;

typedef struct ds4_ergo_tp_pack {
    uint32_t rank, world;
    bool attn_split, ffn_split;
    uint32_t kv0, nkv, h0, hr;
    uint32_t dense_c0, dense_nc;
    uint32_t shared_c0, shared_nc;
    uint64_t total_bytes;
    ds4_gpu_tensor *attn_output[DS4_MAX_LAYER];
    ds4_gpu_tensor *ffn_down[DS4_MAX_LAYER];
} ds4_ergo_tp_pack;

struct ds4_ergo_graph {
    uint32_t ctx, pos, full_pos, ring_min_pos, prefill_cap, ring_cap;
    uint32_t layer_start, layer_end;
    uint64_t allocation_bytes;
    bool valid, failed, owns_ws, cache_whole;
    ds4_ergo_workspace *ws;
    ds4_gpu_tensor *kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *head;
    ds4_steering steer;
    uint32_t tp_world, tp_rank, tp_first, tp_count;
    uint32_t tp_kv0, tp_nkv;
    uint32_t tp_dense_c0, tp_dense_nc, tp_shared_c0, tp_shared_nc;
    uint32_t tp_vocab_v0, tp_vocab_nv;
    bool tp_attn, tp_ffn, tp_vocab_slice, tp_prefill_logged;
    uint32_t tp_bound_world;
    bool tp_bound_attn, tp_bound_ffn, tp_bound_vocab_slice;
    ds4_gpu_tensor **tp_out, **tp_in, **tp_batch_out, **tp_batch_in;
    ds4_gpu_tensor *tp_bounce_out, *tp_bounce_in, *tp_vocab_logits;
    ds4_dflash_draft df;
    bool df_verify;
    bool df_keep_pending;
    uint32_t df_keep_pos, df_keep_rows;
    bool win_logits_ready;
    bool dspark_head_q4_tried;
    ds4_gpu_tensor *dspark_head_q4;
    uint32_t win_rows;
    ds4_gpu_tensor *win_logits;
    float *win_host;
    float *mask_emb;
};

static uint32_t g_ergo_tp_plan_world;
static bool g_ergo_tp_attn_split;
static bool g_ergo_tp_ffn_split;
static bool g_ergo_tp_vocab_split;
static uint64_t g_ergo_session_bytes;
static uint32_t g_ergo_sessions;
static uint64_t g_ergo_shared_bytes;

void ds4_ergo_set_vocab_slice(ds4_session *s, bool on) {
    if (s && s->ergo_graph) s->ergo_graph->tp_vocab_slice = on;
}

static uint32_t ergo_tp_ffn_align(uint32_t width, uint32_t world) {
    return ds4_ergo_tp_ffn_align_inline(width, world);
}

static bool ergo_tp_rank_needs_full_output(int rank) {
    return rank == 0 || ds4_env_flag("DS4_TP_WORKER_HEAD", false);
}

static uint32_t ergo_prefill_cap_for(uint32_t ctx, uint32_t chunk) {
    uint32_t cap = chunk ? chunk : ERGO_DEFAULT_PREFILL_CAP;
    if (cap > ERGO_MAX_PREFILL_CAP) cap = ERGO_MAX_PREFILL_CAP;
    if (cap > ctx) cap = ctx;
    if (cap < 1u) cap = 1u;
    return cap;
}

static uint32_t ergo_layer_kv_cap(uint32_t il, uint32_t ctx, uint32_t prefill_cap) {
    if (!ergo_layer_is_sliding(il)) return ctx;
    const uint64_t limit = (uint64_t)DS4_N_SWA + prefill_cap;
    return limit < ctx ? (uint32_t)limit : ctx;
}

static uint64_t ergo_workspace_row_floats(void) {
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM;
    const uint64_t QD = (uint64_t)DS4_N_HEAD * D, KD = (uint64_t)DS4_N_HEAD_KV * D;
    uint64_t maxmid = DS4_N_FF_DENSE;
    if (g_ds4_shape.n_ff_shared > maxmid) maxmid = g_ds4_shape.n_ff_shared;
    if (DS4_N_FF_EXP > maxmid) maxmid = DS4_N_FF_EXP;
    return 6ull * E + 3ull * QD + 2ull * KD + maxmid + (uint64_t)DS4_N_EXPERT_USED * E +
           4ull * DS4_N_EXPERT_USED + DS4_N_EXPERT + D;
}

static uint64_t ergo_scratch_bytes(uint32_t cap) {
    return ((uint64_t)cap * ergo_workspace_row_floats() + (uint64_t)DS4_N_VOCAB) * sizeof(float);
}

static uint64_t ergo_shared_scratch_bytes(uint32_t cap) {
    return (uint64_t)cap * ergo_workspace_row_floats() * sizeof(float);
}

static uint64_t ergo_graph_slice_bytes(uint32_t ctx, uint32_t chunk, uint32_t ls, uint32_t le,
                                       uint64_t *caches_out, uint64_t *scratch_out) {
    const uint32_t cap = ergo_prefill_cap_for(ctx, chunk);
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t caches = 0;
    for (uint32_t il = ls; il <= le; il++)
        caches += 2ull * sizeof(uint16_t) * kv_dim * ergo_layer_kv_cap(il, ctx, cap);
    const uint64_t scratch = ergo_scratch_bytes(cap);
    if (caches_out) *caches_out = caches;
    if (scratch_out) *scratch_out = scratch;
    return caches + scratch;
}

static ds4_context_memory ergo_layers_context(uint32_t ctx, uint32_t chunk, uint32_t ls, uint32_t le) {
    ds4_context_memory mem;
    memset(&mem, 0, sizeof(mem));
    uint64_t caches = 0, scratch = 0;
    mem.total_bytes = ergo_graph_slice_bytes(ctx, chunk, ls, le, &caches, &scratch);
    mem.raw_bytes = caches;
    mem.scratch_bytes = scratch;
    mem.prefill_cap = ergo_prefill_cap_for(ctx, chunk);
    mem.shared_scratch_bytes = ergo_shared_scratch_bytes(mem.prefill_cap);
    mem.raw_cap = ctx;
    return mem;
}

static bool ergo_read(int fd, uint64_t off, uint64_t bytes, void *target) {
    char *p = target;
    while (bytes) {
        const size_t chunk = (size_t)(bytes < ERGO_FILE_BUFFER ? bytes : ERGO_FILE_BUFFER);
        const ssize_t got = pread(fd, p, chunk, (off_t)off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got;
        off += (uint64_t)got;
        bytes -= (uint64_t)got;
    }
    return true;
}

static bool ergo_read_weights(int fd, uint64_t off, uint64_t bytes, void *target, void *staging) {
    const size_t cap = bytes < ERGO_FILE_BUFFER ? (size_t)bytes : ERGO_FILE_BUFFER;
    void *buffer = staging ? staging : malloc(cap);
    if (!buffer) return false;
    unsigned char *dst = target;
    bool ok = true;
    while (bytes) {
        const size_t n = bytes < cap ? (size_t)bytes : cap;
        if (!ergo_read(fd, off, n, buffer)) {
            ok = false;
            break;
        }
        memcpy(dst, buffer, n);
        dst += n;
        off += n;
        bytes -= n;
    }
    if (!staging) free(buffer);
    return ok;
}

static void *ergo_reader(void *arg) {
    ergo_io *io = arg;
    void *staging = malloc(ERGO_FILE_BUFFER);
    for (;;) {
        pthread_mutex_lock(&io->lock);
        while (io->head == io->end && !io->stop)
            pthread_cond_wait(&io->work, &io->lock);
        if (io->stop) {
            pthread_mutex_unlock(&io->lock);
            free(staging);
            return NULL;
        }
        const ergo_job job = io->jobs[io->head++];
        pthread_mutex_unlock(&io->lock);
        const bool ok = ergo_read_weights(io->fd, job.up_off, (uint64_t)job.pairs * io->up_bytes,
                                          job.up_ptr, staging) &&
                        ergo_read_weights(io->fd, job.down_off, (uint64_t)job.pairs * io->down_bytes,
                                          job.down_ptr, staging);
        pthread_mutex_lock(&io->lock);
        io->error |= !ok;
        io->done[io->completed++] = job.index;
        pthread_cond_broadcast(&io->finished);
        pthread_mutex_unlock(&io->lock);
    }
}

static void ergo_start_reads(ergo_io *io, uint32_t count) {
    pthread_mutex_lock(&io->lock);
    io->head = io->completed = 0u;
    io->end = count;
    io->error = false;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
}

static bool ergo_wait_reads(ergo_io *io, uint32_t count, uint32_t *index) {
    pthread_mutex_lock(&io->lock);
    while (io->completed < count)
        pthread_cond_wait(&io->finished, &io->lock);
    if (index && count > 0u) *index = io->done[count - 1u];
    const bool ok = !io->error;
    pthread_mutex_unlock(&io->lock);
    return ok;
}

static void ergo_workspace_free(void *ptr) {
    ds4_ergo_workspace *ws = ptr;
    if (!ws) return;
    if (ws->streaming) {
        if (getenv("DS4_ERGO_SSD_STATS")) {
            fprintf(stderr, "ds4: Ergo expert I/O %.2f GiB, %" PRIu64 " cache hits, %" PRIu64
                            " misses, %" PRIu64 "/%" PRIu64 " staged pairs used\n",
                    ds4_bytes_to_gib(ws->read_bytes), ws->hits, ws->misses, ws->staged_used, ws->staged_reads);
        }
        ergo_io *io = &ws->io;
        pthread_mutex_lock(&io->lock);
        io->stop = true;
        pthread_cond_broadcast(&io->work);
        pthread_mutex_unlock(&io->lock);
        for (int i = 0; i < io->started; i++) pthread_join(io->workers[i], NULL);
        pthread_cond_destroy(&io->finished);
        pthread_cond_destroy(&io->work);
        pthread_mutex_destroy(&io->lock);
        for (uint32_t j = 0; io->slots && j < ws->nslots; j++) {
            ds4_gpu_tensor_free(io->slots[j].up);
            ds4_gpu_tensor_free(io->slots[j].down);
        }
        for (uint32_t j = 0; j < 2u; j++) {
            ds4_gpu_tensor_free(ws->banks[j].up);
            ds4_gpu_tensor_free(ws->banks[j].down);
        }
        free(io->slots);
        free(io->done);
        free(io->jobs);
        free(ws->directory);
    }
    ds4_gpu_tensor *bufs[] = {
        ws->rope, ws->state, ws->norm, ws->qkv, ws->q, ws->attn, ws->branch, ws->mid,
        ws->shared, ws->expert_x, ws->expert_y, ws->routes, ws->map, ws->scores, ws->prob,
        ws->owned_mask, ws->batch_logits, ws->batch_argmax,
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); i++) ds4_gpu_tensor_free(bufs[i]);
    free(ws->map_host);
    free(ws->owned_host);
    free(ws->scores_host);
    free(ws->prob_host);
    free(ws->emb_host);
    free(ws);
}

static bool ergo_reserve_slots(ds4_ergo_workspace *ws, const ds4_layer_weights *lw, uint32_t il,
                               const uint32_t *experts, uint32_t count, int *slots, bool *hit) {
    ergo_io *io = &ws->io;
    const uint32_t n = DS4_N_EXPERT;
    ++ws->epoch;
    const uint32_t cache_slots = ws->main_cap ? ws->main_cap : ws->nslots;
    for (uint32_t j = 0; j < count; j++) {
        slots[j] = ws->directory[il * n + experts[j]];
        hit[j] = slots[j] >= 0;
        if (hit[j]) {
            io->slots[slots[j]].age = ws->epoch;
            ws->hits++;
        }
    }
    uint32_t missing = 0;
    for (uint32_t j = 0; j < count; j++) {
        if (hit[j]) continue;
        uint32_t best = 0;
        for (uint32_t k = 1u; k < cache_slots; k++)
            if (io->slots[k].age < io->slots[best].age) best = k;
        ergo_slot *slot = io->slots + best;
        if (slot->age == ws->epoch) return false;
        if (!slot->up) {
            slot->up = ds4_gpu_tensor_alloc_managed(io->up_bytes);
            slot->down = ds4_gpu_tensor_alloc_managed(io->down_bytes);
            slot->up_ptr = slot->up ? ds4_gpu_tensor_contents(slot->up) : NULL;
            slot->down_ptr = slot->down ? ds4_gpu_tensor_contents(slot->down) : NULL;
            if (!slot->up_ptr || !slot->down_ptr) return false;
        }
        if (slot->key >= 0 && ws->directory[slot->key] == (int)best)
            ws->directory[slot->key] = -1;
        slot->key = (int)(il * n + experts[j]);
        slot->age = ws->epoch;
        io->jobs[missing++] = (ergo_job){
            .up_off = lw->ffn_up_exps->abs_offset + (uint64_t)experts[j] * io->up_bytes,
            .down_off = lw->ffn_down_exps->abs_offset + (uint64_t)experts[j] * io->down_bytes,
            .up_ptr = slot->up_ptr,
            .down_ptr = slot->down_ptr,
            .pairs = 1u,
            .index = j,
        };
        slots[j] = (int)best;
        ws->directory[slot->key] = (int)best;
        ws->misses++;
        ws->read_bytes += io->up_bytes + io->down_bytes;
    }
    ergo_start_reads(io, missing);
    return true;
}

static bool ergo_preload(ds4_ergo_workspace *ws, const ds4_engine *e, uint32_t ls, uint32_t le,
                         uint32_t exp_first, uint32_t exp_count) {
    uint32_t limit = e->ssd_streaming_preload_experts;
    if (!ws->streaming || e->ssd_streaming_cold || !limit || ws->nslots == 0u) return true;
    ds4_array_ref order = {0};
    if (!model_get_array(&e->model, ERGO_KEY("expert_preload_order"), &order)) return true;
    if (order.type != GGUF_VALUE_UINT32) return false;
    uint32_t moe_layers = 0u;
    for (uint32_t il = ls; il <= le; il++)
        if (il >= DS4_N_LEADING_DENSE) moe_layers++;
    uint32_t bank_reserve = 0u;
    if (moe_layers && ws->nslots >= 2u * exp_count + DS4_N_EXPERT_USED &&
        ws->nslots < (uint64_t)moe_layers * exp_count)
        bank_reserve = 2u * exp_count;
    if (limit > ws->nslots - bank_reserve) limit = ws->nslots - bank_reserve;
    const uint32_t n = DS4_N_EXPERT, layers = DS4_N_LAYER;
    bool *selected = calloc((size_t)layers * n, sizeof(*selected));
    if (!selected) return false;
    ds4_cursor c = cursor_at(&e->model, order.data_pos);
    uint32_t loaded = 0;
    bool ok = true;
    for (uint64_t i = 0; i < order.len && loaded < limit; i++) {
        uint32_t key = 0;
        if (!cursor_u32(&c, &key)) { ok = false; break; }
        if (key == UINT32_MAX) break;
        const uint32_t layer = key / n, exp = key % n;
        if (layer >= layers || layer < DS4_N_LEADING_DENSE || selected[key]) { ok = false; break; }
        if (layer < ls || layer > le || exp < exp_first || exp >= exp_first + exp_count) continue;
        selected[key] = true;
        loaded++;
    }
    for (uint32_t il = ls; ok && il <= le; il++) {
        if (il < DS4_N_LEADING_DENSE) continue;
        uint32_t experts[DS4_MAX_EXPERT], count = 0;
        int slots[DS4_MAX_EXPERT];
        bool hit[DS4_MAX_EXPERT];
        for (uint32_t j = 0; j < n; j++)
            if (selected[il * n + j]) experts[count++] = j;
        if (!count) continue;
        ok = ergo_reserve_slots(ws, &e->weights.layer[il], il, experts, count, slots, hit);
        if (ok) ok = ergo_wait_reads(&ws->io, ws->io.end, NULL);
    }
    free(selected);
    ws->preloaded_count = loaded;
    if (ok && loaded > 0u)
        fprintf(stderr, "ds4: preloaded %u calibrated Ergo expert pairs\n", loaded);
    return ok;
}

static bool ergo_banks_init(ds4_ergo_workspace *ws, uint32_t bank_n) {
    if (ws->banks[0].up) return true;
    if (bank_n == 0u || ws->nslots < 2u * bank_n) return false;
    const uint32_t first = ws->nslots - 2u * bank_n;
    ws->main_cap = first;
    ws->bank_slots = 2u * bank_n;
    ergo_io *io = &ws->io;
    for (uint32_t i = first; i < ws->nslots; i++) {
        ergo_slot *slot = &io->slots[i];
        if (slot->key >= 0 && ws->directory[slot->key] == (int)i)
            ws->directory[slot->key] = -1;
        ds4_gpu_tensor_free(slot->up);
        ds4_gpu_tensor_free(slot->down);
        *slot = (ergo_slot){ .key = -1 };
    }
    for (uint32_t j = 0; j < 2u; j++) {
        ergo_slot *bank = &ws->banks[j];
        bank->up = ds4_gpu_tensor_alloc_managed((uint64_t)bank_n * io->up_bytes);
        bank->down = ds4_gpu_tensor_alloc_managed((uint64_t)bank_n * io->down_bytes);
        bank->up_ptr = bank->up ? ds4_gpu_tensor_contents(bank->up) : NULL;
        bank->down_ptr = bank->down ? ds4_gpu_tensor_contents(bank->down) : NULL;
        if (!bank->up_ptr || !bank->down_ptr) goto fail;
        for (uint32_t i = 0; i < bank_n; i++) {
            ergo_slot *slot = &io->slots[first + j * bank_n + i];
            slot->up = ds4_gpu_tensor_view(bank->up, (uint64_t)i * io->up_bytes, io->up_bytes);
            slot->down = ds4_gpu_tensor_view(bank->down, (uint64_t)i * io->down_bytes, io->down_bytes);
            if (!slot->up || !slot->down) goto fail;
            slot->up_ptr = (char *)bank->up_ptr + (uint64_t)i * io->up_bytes;
            slot->down_ptr = (char *)bank->down_ptr + (uint64_t)i * io->down_bytes;
        }
    }
    return true;
fail:
    ws->main_cap = ws->nslots;
    ws->bank_slots = 0u;
    for (uint32_t i = first; i < ws->nslots; i++) {
        ds4_gpu_tensor_free(io->slots[i].up);
        ds4_gpu_tensor_free(io->slots[i].down);
        io->slots[i] = (ergo_slot){ .key = -1 };
    }
    for (uint32_t j = 0; j < 2u; j++) {
        ds4_gpu_tensor_free(ws->banks[j].up);
        ds4_gpu_tensor_free(ws->banks[j].down);
        ws->banks[j] = (ergo_slot){ 0 };
    }
    return false;
}

static void ergo_profile_note_staged(ds4_ergo_workspace *ws, double wait_seconds) {
    const uint64_t bytes = (uint64_t)ws->stage_misses *
                           (ws->io.up_bytes + ws->io.down_bytes);
    ds4_gpu_ssd_profile_add_native(ws->stage_hits, ws->stage_misses, bytes,
                                   wait_seconds > 0.0 ? wait_seconds * 1000.0 : 0.0);
}

static bool ergo_ssd_prefill_overlap_enabled(void) {
    const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static bool ergo_bank_copy(ds4_gpu_tensor *dst, void *dst_ptr,
                           const ds4_gpu_tensor *src, const void *src_ptr,
                           uint64_t bytes) {
    if (ds4_gpu_commands_active()) {
        if (!dst || !src) return false;
        return ds4_gpu_tensor_copy(dst, 0, src, 0, bytes) != 0;
    }
    if (!dst_ptr || !src_ptr) return false;
    memcpy(dst_ptr, src_ptr, (size_t)bytes);
    return true;
}

static bool ergo_stage_layer(ds4_ergo_workspace *ws, const ds4_layer_weights *lw, uint32_t il,
                             uint32_t exp_first, uint32_t exp_count) {
    ergo_io *io = &ws->io;
    const uint32_t n = DS4_N_EXPERT;
    const uint32_t first = ws->nslots - 2u * exp_count + (il % 2u) * exp_count;
    if (exp_count > DS4_N_EXPERT || first < ws->main_cap ||
        first + exp_count > ws->nslots) return false;
    ++ws->epoch;
    bool miss[DS4_N_EXPERT];
    memset(miss, 0, sizeof(miss));
    for (uint32_t i = 0; i < exp_count; i++) {
        ergo_slot *slot = &io->slots[first + i];
        if (slot->key >= 0 && ws->directory[slot->key] == (int)(first + i))
            ws->directory[slot->key] = -1;
        slot->key = -1;
        slot->age = 0;
    }
    uint32_t hits = 0u, misses = 0u;
    for (uint32_t i = 0; i < exp_count; i++) {
        const uint32_t key = il * n + exp_first + i;
        ergo_slot *slot = &io->slots[first + i];
        const int cached = ws->directory[key];
        if (cached >= 0 && (uint32_t)cached < ws->main_cap &&
            io->slots[cached].key == (int)key && io->slots[cached].up_ptr &&
            io->slots[cached].down_ptr) {
            if (!ergo_bank_copy(slot->up, slot->up_ptr, io->slots[cached].up,
                                io->slots[cached].up_ptr, io->up_bytes) ||
                !ergo_bank_copy(slot->down, slot->down_ptr, io->slots[cached].down,
                                io->slots[cached].down_ptr, io->down_bytes))
                return false;
            io->slots[cached].age = ws->epoch;
            ws->hits++;
            hits++;
        } else {
            if (cached >= 0) ws->directory[key] = -1;
            slot->key = (int)key;
            slot->age = ws->epoch;
            ws->misses++;
            misses++;
            miss[i] = true;
        }
    }
    uint32_t runs[DS4_N_EXPERT], run_len[DS4_N_EXPERT], nruns = 0u;
    for (uint32_t i = 0; i < exp_count;) {
        if (!miss[i]) { i++; continue; }
        const uint32_t start = i;
        while (i < exp_count && miss[i]) i++;
        runs[nruns] = start;
        run_len[nruns] = i - start;
        nruns++;
    }
    uint32_t jobs = 0u;
    if (nruns) {
        const uint32_t base = DS4_N_EXPERT / nruns, extra = DS4_N_EXPERT % nruns;
        for (uint32_t r = 0; r < nruns; r++) {
            uint32_t parts = base + (r < extra ? 1u : 0u);
            if (parts > 4u) parts = 4u;
            if (parts > run_len[r]) parts = run_len[r];
            for (uint32_t j = 0; j < parts; j++) {
                const uint32_t start = runs[r] + run_len[r] * j / parts;
                const uint32_t end = runs[r] + run_len[r] * (j + 1u) / parts;
                if (end == start) continue;
                ergo_slot *slot = &io->slots[first + start];
                io->jobs[jobs] = (ergo_job){
                    .up_off = lw->ffn_up_exps->abs_offset +
                              (uint64_t)(exp_first + start) * io->up_bytes,
                    .down_off = lw->ffn_down_exps->abs_offset +
                                (uint64_t)(exp_first + start) * io->down_bytes,
                    .up_ptr = slot->up_ptr,
                    .down_ptr = slot->down_ptr,
                    .pairs = end - start,
                    .index = (uint32_t)jobs,
                };
                jobs++;
            }
        }
    }
    ws->read_bytes += (uint64_t)misses * (io->up_bytes + io->down_bytes);
    ws->staged_reads += misses;
    ws->stage_hits = hits;
    ws->stage_misses = misses;
    ws->staged_layer = il;
    ergo_start_reads(io, jobs);
    return true;
}

static bool ergo_promote_staged(ds4_ergo_workspace *ws, uint32_t il, uint32_t exp_count) {
    ergo_io *io = &ws->io;
    const uint32_t first = ws->nslots - 2u * exp_count + (il % 2u) * exp_count;
    for (uint32_t i = 0; i < exp_count; i++) {
        ergo_slot *slot = &io->slots[first + i];
        const int key = slot->key;
        if (key < 0) continue;
        uint32_t victim = UINT32_MAX;
        for (uint32_t k = 0; k < ws->main_cap; k++) {
            if (io->slots[k].key < 0) { victim = k; break; }
        }
        if (victim == UINT32_MAX) break;
        ergo_slot *cand = &io->slots[victim];
        if (cand->key >= 0) {
            if (ws->directory[cand->key] == (int)victim) ws->directory[cand->key] = -1;
        } else if (!cand->up) {
            ds4_gpu_tensor *new_up = ds4_gpu_tensor_alloc_managed(io->up_bytes);
            ds4_gpu_tensor *new_down = ds4_gpu_tensor_alloc_managed(io->down_bytes);
            if (!new_up || !new_down) {
                ds4_gpu_tensor_free(new_up);
                ds4_gpu_tensor_free(new_down);
                return false;
            }
            cand->up = new_up;
            cand->down = new_down;
            cand->up_ptr = ds4_gpu_tensor_contents(cand->up);
            cand->down_ptr = ds4_gpu_tensor_contents(cand->down);
            if (!cand->up_ptr || !cand->down_ptr) return false;
        }
        if (!ergo_bank_copy(cand->up, cand->up_ptr, slot->up, slot->up_ptr, io->up_bytes) ||
            !ergo_bank_copy(cand->down, cand->down_ptr, slot->down, slot->down_ptr, io->down_bytes))
            return false;
        cand->key = key;
        cand->age = ws->epoch;
        ws->directory[key] = (int)victim;
        slot->key = -1;
    }
    return true;
}

static void ergo_banks_release(ds4_ergo_workspace *ws) {
    if (!ws->bank_slots) return;
    ergo_io *io = &ws->io;
    for (uint32_t i = ws->main_cap; i < ws->nslots; i++) {
        ergo_slot *slot = &io->slots[i];
        if (slot->key >= 0 && ws->directory[slot->key] == (int)i)
            ws->directory[slot->key] = -1;
        ds4_gpu_tensor_free(slot->up);
        ds4_gpu_tensor_free(slot->down);
        *slot = (ergo_slot){ .key = -1 };
    }
    for (uint32_t j = 0; j < 2u; j++) {
        ds4_gpu_tensor_free(ws->banks[j].up);
        ds4_gpu_tensor_free(ws->banks[j].down);
        ws->banks[j] = (ergo_slot){0};
    }
    ws->main_cap = ws->nslots;
    ws->bank_slots = 0u;
    ws->staged_layer = UINT32_MAX;
}

static bool ergo_finish_staged_forward(ds4_ergo_workspace *ws, uint32_t pos, uint32_t b,
                                       uint32_t total_tokens, bool staged) {
    if (!ws->bank_slots) return true;
    if (total_tokens != 0u) {
        if (pos + b < total_tokens) return true;
    } else if (staged) {
        return true;
    }
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
    if (!ds4_gpu_synchronize()) return false;
    ergo_banks_release(ws);
    return true;
}

static bool ergo_staged_grouped_prepare(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws,
                                        const ds4_engine *e, uint32_t il, uint32_t exp_first,
                                        uint32_t exp_count) {
    if (!ws->streaming || ws->bank_slots == 0u) return false;
    const bool overlap = ergo_ssd_prefill_overlap_enabled();
    if (!overlap) {
        if (ws->staged_layer != il) {
            if (!ds4_gpu_flush_commands() || !ds4_gpu_wait_committed() ||
                !ds4_gpu_begin_commands()) return false;
            if (!ergo_stage_layer(ws, &e->weights.layer[il], il, exp_first, exp_count)) return false;
        }
    } else if (ws->staged_layer != il) {
        if (!ds4_gpu_flush_commands() || !ds4_gpu_wait_committed() ||
            !ds4_gpu_begin_commands()) return false;
        if (!ergo_stage_layer(ws, &e->weights.layer[il], il, exp_first, exp_count)) return false;
    }
    const double wait_t0 = now_sec();
    if (!ergo_wait_reads(&ws->io, ws->io.end, NULL)) return false;
    ergo_profile_note_staged(ws, now_sec() - wait_t0);
    if (overlap) {
        if (!ds4_gpu_wait_committed() || !ds4_gpu_begin_commands()) return false;
    }
    if (!ergo_promote_staged(ws, il, exp_count)) return false;
    if (overlap && il + 1u <= g->layer_end &&
        !ergo_stage_layer(ws, &e->weights.layer[il + 1u], il + 1u, exp_first, exp_count))
        return false;
    return ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0;
}

static bool ergo_staged_views_add(const ds4_model *mdl, ds4_ergo_workspace *ws,
                                  const ds4_layer_weights *lw, uint32_t il,
                                  uint32_t exp_first, uint32_t exp_count) {
    ergo_io *io = &ws->io;
    if (!mdl || !mdl->map || !ws->bank_slots || exp_count == 0u) return false;
    const uint64_t up = lw->ffn_up_exps->abs_offset + (uint64_t)exp_first * io->up_bytes;
    const uint64_t down = lw->ffn_down_exps->abs_offset + (uint64_t)exp_first * io->down_bytes;
    const uint64_t up_bytes = (uint64_t)exp_count * io->up_bytes;
    const uint64_t down_bytes = (uint64_t)exp_count * io->down_bytes;
    if (!ds4_gpu_model_view_add_alias(mdl->map, mdl->size, up, up_bytes, ws->banks[il % 2u].up))
        return false;
    if (!ds4_gpu_model_view_add_alias(mdl->map, mdl->size, down, down_bytes, ws->banks[il % 2u].down)) {
        ds4_gpu_model_view_remove_alias(mdl->map, mdl->size, up, up_bytes);
        return false;
    }
    return true;
}

static void ergo_staged_views_remove(const ds4_model *mdl, ds4_ergo_workspace *ws,
                                     const ds4_layer_weights *lw, uint32_t il,
                                     uint32_t exp_first, uint32_t exp_count) {
    (void)il;
    if (!mdl || !mdl->map || !ws->bank_slots || exp_count == 0u) return;
    const uint64_t up = lw->ffn_up_exps->abs_offset + (uint64_t)exp_first * ws->io.up_bytes;
    const uint64_t down = lw->ffn_down_exps->abs_offset + (uint64_t)exp_first * ws->io.down_bytes;
    ds4_gpu_model_view_remove_alias(mdl->map, mdl->size, up, (uint64_t)exp_count * ws->io.up_bytes);
    ds4_gpu_model_view_remove_alias(mdl->map, mdl->size, down, (uint64_t)exp_count * ws->io.down_bytes);
}

static bool ergo_safe_memory_budget(uint64_t *budget, const char **source) {
    const uint64_t limit = ds4_gpu_memory_limit();
    const uint64_t recommended = ds4_gpu_recommended_working_set_size();
    if (limit > 0 && (recommended == 0 || limit < recommended)) {
        *budget = limit;
        *source = "memory ceiling";
    } else if (recommended > 0) {
        *budget = recommended;
        *source = "Metal recommended working set";
    } else {
        return false;
    }
    return true;
}

static uint64_t ergo_expert_pair_bytes(const ds4_engine *e, uint64_t *up_out, uint64_t *down_out) {
    for (uint32_t il = DS4_N_LEADING_DENSE; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &e->weights.layer[il];
        if (!l->ffn_up_exps || !l->ffn_down_exps) continue;
        const uint64_t up = l->ffn_up_exps->bytes / DS4_N_EXPERT;
        const uint64_t down = l->ffn_down_exps->bytes / DS4_N_EXPERT;
        if (up_out) *up_out = up;
        if (down_out) *down_out = down;
        return up + down;
    }
    if (up_out) *up_out = 0;
    if (down_out) *down_out = 0;
    return 0;
}

static uint32_t ergo_choose_ssd_slots(const ds4_engine *e, uint32_t ls, uint32_t le,
                                      uint32_t exp_count, uint64_t graph_bytes) {
    uint64_t up_bytes = 0, down_bytes = 0;
    const uint64_t per = ergo_expert_pair_bytes(e, &up_bytes, &down_bytes);
    if (!per) return 0u;
    uint32_t moe_layers = 0u;
    for (uint32_t il = ls; il <= le; il++)
        if (il >= DS4_N_LEADING_DENSE) moe_layers++;
    const uint64_t logical = (uint64_t)moe_layers * exp_count;
    if (!logical) return 0u;
    uint64_t budget = 0;
    const char *src = NULL;
    if (!ergo_safe_memory_budget(&budget, &src)) return (uint32_t)(logical < 64u ? logical : 64u);
    const uint64_t margin = UINT64_C(2) << 30;
    const uint64_t used = ds4_add_sat_u64(
        ds4_add_sat_u64(e->startup_model_span_bytes, graph_bytes),
        ds4_add_sat_u64(e->simulated_memory.bytes, margin));
    const uint64_t available = budget > used ? (budget - used) / per : 0u;
    uint64_t wanted = available;
    if (e->ssd_streaming_cache_bytes) {
        wanted = e->ssd_streaming_cache_bytes / per;
    } else if (e->ssd_streaming_cache_experts) {
        wanted = e->ssd_streaming_cache_experts;
    } else if (e->model.size > budget) {
        wanted = (available + 4u) / 5u;
    }
    if (e->ssd_streaming_prefill_headroom_bytes && per) {
        const uint64_t headroom_slots =
            (e->ssd_streaming_prefill_headroom_bytes + per - 1u) / per;
        wanted = ds4_add_sat_u64(wanted, headroom_slots);
    }
    if (wanted > logical) wanted = logical;
    if (wanted > available) wanted = available;
    return (uint32_t)wanted;
}

static ds4_ergo_workspace *ergo_workspace_alloc(const ds4_engine *e, uint32_t cap, uint32_t ls, uint32_t le,
                                                uint32_t exp_first, uint32_t exp_count, uint64_t graph_bytes) {
    ds4_ergo_workspace *ws = calloc(1, sizeof(*ws));
    if (!ws) return NULL;
    ws->prefill_cap = cap;
    ws->scratch_bytes = ergo_shared_scratch_bytes(cap);
    ws->staged_layer = UINT32_MAX;
    const uint64_t b = cap, E = DS4_N_EMBD, D = DS4_N_HEAD_DIM;
    const uint64_t QD = (uint64_t)DS4_N_HEAD * D, KD = (uint64_t)DS4_N_HEAD_KV * D;
    const uint64_t K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT;
    uint64_t maxmid = DS4_N_FF_DENSE;
    if (g_ds4_shape.n_ff_shared > maxmid) maxmid = g_ds4_shape.n_ff_shared;
    if (DS4_N_FF_EXP > maxmid) maxmid = DS4_N_FF_EXP;

    ws->rope = ds4_gpu_tensor_alloc(b * D * sizeof(float));
    ws->state = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->norm = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->qkv = ds4_gpu_tensor_alloc(b * (QD + 2u * KD) * sizeof(float));
    ws->q = ds4_gpu_tensor_alloc(b * QD * sizeof(float));
    ws->attn = ds4_gpu_tensor_alloc(b * QD * sizeof(float));
    ws->branch = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->mid = ds4_gpu_tensor_alloc(b * maxmid * sizeof(float));
    ws->shared = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->expert_x = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->expert_y = ds4_gpu_tensor_alloc(b * E * sizeof(float));
    ws->routes = ds4_gpu_tensor_alloc(b * K * E * sizeof(float));
    ws->map = ds4_gpu_tensor_alloc(2u * b * K * sizeof(int32_t));
    ws->prob = ds4_gpu_tensor_alloc(b * K * sizeof(float));
    ws->owned_mask = ds4_gpu_tensor_alloc(b * K * sizeof(int32_t));
    ws->scores = ds4_gpu_tensor_alloc(b * NE * sizeof(float));
    ws->map_host = calloc(2u * b * K, sizeof(int));
    ws->owned_host = calloc(b * K, sizeof(int));
    ws->scores_host = calloc(b * NE, sizeof(float));
    ws->prob_host = calloc(b * K, sizeof(float));
    ws->emb_host = calloc(b * E, sizeof(float));
    if (!ws->rope || !ws->state || !ws->norm || !ws->qkv || !ws->q || !ws->attn || !ws->branch ||
        !ws->mid || !ws->shared || !ws->expert_x || !ws->expert_y || !ws->routes || !ws->map ||
        !ws->prob || !ws->owned_mask || !ws->scores || !ws->map_host || !ws->owned_host ||
        !ws->scores_host || !ws->prob_host || !ws->emb_host) {
        ergo_workspace_free(ws);
        return NULL;
    }

    if (e->ssd_streaming) {
        uint64_t up_bytes = 0, down_bytes = 0;
        const uint64_t per = ergo_expert_pair_bytes(e, &up_bytes, &down_bytes);
        if (per > 0u) {
            ws->streaming = true;
            ergo_io *io = &ws->io;
            pthread_mutex_init(&io->lock, NULL);
            pthread_cond_init(&io->work, NULL);
            pthread_cond_init(&io->finished, NULL);
            io->up_bytes = up_bytes;
            io->down_bytes = down_bytes;
            io->fd = e->model.fd;
            const uint32_t nslots = ergo_choose_ssd_slots(e, ls, le, exp_count, graph_bytes);
            if (!nslots) {
                fprintf(stderr, "ds4: Ergo SSD cache needs at least one expert pair (%" PRIu64 " bytes)\n", per);
                ergo_workspace_free(ws);
                return NULL;
            }
            ws->nslots = nslots;
            ws->main_cap = nslots;
            io->jobs = calloc(NE, sizeof(*io->jobs));
            io->done = calloc(NE, sizeof(*io->done));
            io->slots = calloc(nslots, sizeof(*io->slots));
            ws->directory = malloc((size_t)DS4_N_LAYER * NE * sizeof(*ws->directory));
            if (!io->jobs || !io->done || !io->slots || !ws->directory) {
                ergo_workspace_free(ws);
                return NULL;
            }
            memset(ws->directory, -1, (size_t)DS4_N_LAYER * NE * sizeof(*ws->directory));
            for (uint32_t j = 0; j < nslots; j++) io->slots[j].key = -1;
            for (int t = 0; t < 4; t++) {
                if (pthread_create(io->workers + t, NULL, ergo_reader, io) != 0) {
                    ergo_workspace_free(ws);
                    return NULL;
                }
                io->started++;
            }
            fprintf(stderr, "ds4: Ergo SSD capacity %u expert pairs (%.2f GiB), prefill chunk %u\n",
                    ws->nslots, ds4_bytes_to_gib((uint64_t)ws->nslots * per), cap);
            if (!ergo_preload(ws, e, ls, le, exp_first, exp_count)) {
                ergo_workspace_free(ws);
                return NULL;
            }
        }
    }
    return ws;
}

static void ergo_graph_free(struct ds4_ergo_graph *g) {
    if (!g) return;
    ds4_dflash_draft_free(&g->df);
    ds4_gpu_tensor_free(g->dspark_head_q4);
    ds4_gpu_tensor_free(g->win_logits);
    free(g->win_host);
    free(g->mask_emb);
    ds4_gpu_tensor_free(g->steer.dirs);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) ds4_gpu_tensor_free(g->kv[il]);
    ds4_gpu_tensor_free(g->head);
    ds4_gpu_tensor_free(g->tp_bounce_out);
    ds4_gpu_tensor_free(g->tp_bounce_in);
    ds4_gpu_tensor_free(g->tp_vocab_logits);
    if (g->owns_ws) ergo_workspace_free(g->ws);
    free(g);
}

static bool ergo_engine_shares_workspace(const ds4_engine *e) {
    return ds4_engine_session_workspace_allowed(e);
}

static uint64_t ergo_streamed_workspace(const ds4_engine *e, int ctx, bool *borrow) {
    const ds4_ergo_workspace *held = e ? e->session_workspace : NULL;
    const uint32_t cap = ergo_prefill_cap_for(ctx > 0 ? (uint32_t)ctx : 1u, e ? e->prefill_chunk : 0u);
    *borrow = ergo_engine_shares_workspace(e) && held && held->prefill_cap >= cap;
    return *borrow || (e && e->session_workspace_users) ? g_ergo_shared_bytes : 0;
}

static bool ergo_rows_map_call(uint32_t op, uint32_t rows, uint32_t dim, ds4_gpu_tensor *out,
                               ds4_gpu_tensor *aux, const ds4_gpu_tensor *x,
                               const ds4_model *mdl, const ds4_tensor *w, const ds4_tensor *v,
                               const ds4_gpu_tensor *v_tensor, const ds4_gpu_tensor *map,
                               uint32_t expert, uint32_t used) {
    const ds4_ergo_args p = {
        .op = op, .dim = dim, .rows = rows, .used = used, .expert = expert, .eps = DS4_RMS_EPS,
    };
    return ds4_gpu_ergo_rows_map(&p, out, aux, x, mdl ? mdl->map : NULL, mdl ? mdl->size : 0u,
                                 w ? w->abs_offset : 0u, w ? w->bytes : 0u,
                                 v ? v->abs_offset : 0u, v ? v->bytes : 0u,
                                 v_tensor, map) != 0;
}

static float ergo_bf_host(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, 4);
    return x;
}

static bool ergo_tp_batch_rows(const struct ds4_ergo_graph *g, uint32_t T) {
    return T > 1u && g->tp_batch_out && g->tp_batch_in && ds4_tp_rows_take_flag_gate(T);
}

static ds4_gpu_tensor *ergo_tp_partial(struct ds4_ergo_graph *g, uint32_t il, uint32_t gate, uint32_t T) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    return T == 1u ? g->tp_out[slot] : ergo_tp_batch_rows(g, T) ? g->tp_batch_out[slot] : g->tp_bounce_out;
}

static uint32_t ergo_tp_window_slots(const struct ds4_ergo_graph *g, uint32_t first, uint32_t last,
                                     uint32_t *slots) {
    uint32_t n = 0u;
    for (uint32_t il = first; il <= last; il++) {
        if (g->tp_attn) slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_ATTN);
        if (g->tp_ffn || il >= DS4_N_LEADING_DENSE) slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_FFN);
    }
    return n;
}

static bool ergo_tp_window_wanted(const struct ds4_ergo_graph *g, uint32_t b, uint32_t layer_start,
                                  uint32_t layer_end) {
    if (g->tp_world < 2u || !g_tp_block_ctx || !ergo_tp_batch_rows(g, b)) return false;
    for (uint32_t il = layer_start; il <= layer_end; il++)
        if (g->tp_attn || g->tp_ffn || il >= DS4_N_LEADING_DENSE) return true;
    return false;
}

static bool ergo_tp_window_begin(const struct ds4_ergo_graph *g, uint32_t b, uint32_t layer_start,
                                 uint32_t layer_end) {
    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    const uint32_t n = ergo_tp_window_slots(g, layer_start, layer_end, slots);
    if (!n) return false;
    if (!ds4_tp_batch_block_begin(g_tp_block_ctx, b, slots, n, DS4_TP_BLOCK_WHOLE_ROWS)) {
        fprintf(stderr, "ds4: Ergo tensor window could not arm (%u rows)\n", b);
        return false;
    }
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4-tp: rank %u armed a verify window: %u rows, %u of %u gates\n",
                g->tp_rank, b, n, (unsigned)DS4_N_LAYER * (unsigned)DS4_TP_GATES_PER_LAYER);
    }
    return true;
}

static bool ergo_tp_window_end(void) {
    if (ds4_tp_batch_block_end(g_tp_block_ctx)) return true;
    fprintf(stderr, "ds4: Ergo tensor window did not close\n");
    return false;
}

static bool ergo_tp_big_gate_bf16(const ds4_engine *e) {
    return (!e || !e->quality) && ds4_env_flag("DS4_ERGO_TP_BIG_GATE_BF16", true);
}

static bool ergo_tp_prefill_halves_on(void) {
    return ds4_env_flag("DS4_ERGO_TP_PREFILL_HALVES", true);
}

static uint32_t ergo_tp_prefill_half_min(void) {
    return ds4_env_flag("DS4_ERGO_TP_PREFILL_HALVES_SMALL", false) ? 18u : 256u;
}

typedef struct {
    ds4_gpu_tensor *out;
    ds4_gpu_tensor *in;
} ergo_tp_slot;

typedef struct {
    ds4_gpu_tensor *state[2];
    ds4_gpu_tensor *rope[2];
    ds4_gpu_tensor *shared[2];
    ergo_tp_slot slot[2];
    uint32_t row0[2];
    uint32_t rows[2];
} ergo_halves_views;

static void ergo_halves_views_free(ergo_halves_views *hv) {
    for (int h = 0; h < 2; h++) {
        ds4_gpu_tensor_free(hv->state[h]);
        ds4_gpu_tensor_free(hv->rope[h]);
        ds4_gpu_tensor_free(hv->shared[h]);
        ds4_gpu_tensor_free(hv->slot[h].out);
        ds4_gpu_tensor_free(hv->slot[h].in);
    }
    memset(hv, 0, sizeof(*hv));
}

static bool ergo_halves_views_init(ergo_halves_views *hv, const struct ds4_ergo_graph *g,
                                   const ds4_ergo_workspace *ws, uint32_t b) {
    memset(hv, 0, sizeof(*hv));
    if (!g || !ws || !g->tp_bounce_out || !g->tp_bounce_in || b < 18u || b > g->prefill_cap) return false;
    uint32_t h0 = b / 2u;
    if (b >= 128u) {
        h0 = (h0 + 31u) & ~63u;
        if (h0 < 64u) h0 = 64u;
        if (h0 > b - 64u) h0 = b - 64u;
    }
    const uint32_t h1 = b - h0;
    if (h0 <= 8u || h1 <= 8u || ergo_tp_batch_rows(g, h0) || ergo_tp_batch_rows(g, h1)) return false;
    hv->row0[0] = 0u;
    hv->rows[0] = h0;
    hv->row0[1] = h0;
    hv->rows[1] = h1;
    const uint64_t f_mult = g->tp_ffn ? 2ull : 1ull;
    const uint64_t in_mult = g->tp_world > 2u ? (uint64_t)(g->tp_world - 1u) : 1ull;
    const uint64_t r0_out = f_mult * (uint64_t)h0 * DS4_N_EMBD * sizeof(float);
    const uint64_t r1_out = f_mult * (uint64_t)h1 * DS4_N_EMBD * sizeof(float);
    if (r0_out + r1_out > ds4_gpu_tensor_bytes(g->tp_bounce_out) ||
        in_mult * (r0_out + r1_out) > ds4_gpu_tensor_bytes(g->tp_bounce_in))
        return false;
    const uint64_t out_off[2] = { 0u, r0_out };
    const uint64_t out_len[2] = { r0_out, r1_out };
    for (int h = 0; h < 2; h++) {
        const uint64_t state_off = (uint64_t)hv->row0[h] * DS4_N_EMBD * sizeof(float);
        const uint64_t state_len = (uint64_t)hv->rows[h] * DS4_N_EMBD * sizeof(float);
        const uint64_t rope_off = (uint64_t)hv->row0[h] * DS4_N_HEAD_DIM * sizeof(float);
        const uint64_t rope_len = (uint64_t)hv->rows[h] * DS4_N_HEAD_DIM * sizeof(float);
        hv->state[h] = ds4_gpu_tensor_view(ws->state, state_off, state_len);
        hv->rope[h] = ds4_gpu_tensor_view(ws->rope, rope_off, rope_len);
        hv->shared[h] = ds4_gpu_tensor_view(ws->shared, state_off, state_len);
        hv->slot[h].out = ds4_gpu_tensor_view(g->tp_bounce_out, out_off[h], out_len[h]);
        hv->slot[h].in = ds4_gpu_tensor_view(g->tp_bounce_in, in_mult * out_off[h], in_mult * out_len[h]);
        if (!hv->state[h] || !hv->rope[h] || !hv->shared[h] || !hv->slot[h].out || !hv->slot[h].in) {
            ergo_halves_views_free(hv);
            return false;
        }
    }
    return true;
}

static bool ergo_tp_big_kick(struct ds4_ergo_graph *g, uint32_t il, uint32_t gate, uint32_t T,
                             const ds4_gpu_tensor *src, ergo_tp_slot slot, bool bf16, uint64_t *seq_out) {
    if (!g || !slot.out || !slot.in || !seq_out || T == 0u) return false;
    const uint64_t elems = (uint64_t)T * DS4_N_EMBD;
    const uint64_t bytes = elems * (bf16 ? sizeof(uint16_t) : sizeof(float));
    if (bf16) {
        if (!src || !ds4_gpu_tensor_copy_f32_bf16_rne(slot.out, 0, src, 0, elems)) return false;
    } else if (src && src != slot.out) {
        if (!ds4_gpu_tensor_copy(slot.out, 0, src, 0, bytes)) return false;
    }
    const uint32_t shape = DS4_TP_BIG_SHAPE_REDUCE | (bf16 ? DS4_TP_BIG_SHAPE_BF16 : 0u);
    *seq_out = ds4_gpu_tp_big_gate_publish_kind(il, gate, T, slot.out, bytes, slot.in, bytes, shape);
    return *seq_out != 0u;
}

static bool ergo_tp_big_finish(struct ds4_ergo_graph *g, uint64_t seq, uint32_t T,
                               ds4_gpu_tensor *dst, ergo_tp_slot slot, bool bf16) {
    if (!g || !dst || !slot.out || !slot.in || seq == 0u || T == 0u) return false;
    if (!ds4_gpu_tp_big_gate_wait_seq(seq)) return false;
    const uint32_t elems = T * (uint32_t)DS4_N_EMBD;
    const ds4_gpu_tensor *first = g->tp_rank == 0u ? slot.out : slot.in;
    const ds4_gpu_tensor *second = g->tp_rank == 0u ? slot.in : slot.out;
    if (bf16) {
        if (g->tp_world == 2u) return ds4_gpu_add_bf16_tensor(dst, first, second, elems) != 0;
        return ds4_gpu_tensor_copy_high_half_f32(dst, 0, first, 0, elems) != 0;
    }
    if (g->tp_world == 2u) return ds4_gpu_add_tensor(dst, first, second, elems) != 0;
    return ds4_tp_slot_copy(dst, first, (uint64_t)elems * sizeof(float));
}

static bool ergo_tp_big_kick_dual(struct ds4_ergo_graph *g, uint32_t il, uint32_t gate, uint32_t T,
                                  const ds4_gpu_tensor *src_lo, const ds4_gpu_tensor *src_hi,
                                  ergo_tp_slot slot, bool bf16, uint64_t *seq_out) {
    if (!src_hi) return ergo_tp_big_kick(g, il, gate, T, src_lo, slot, bf16, seq_out);
    if (!g || !slot.out || !slot.in || !seq_out || T == 0u) return false;
    const uint64_t elems = (uint64_t)T * DS4_N_EMBD;
    const uint64_t half_bytes = elems * (bf16 ? sizeof(uint16_t) : sizeof(float));
    if (bf16) {
        if (!src_lo || !ds4_gpu_tensor_copy_f32_bf16_rne(slot.out, 0, src_lo, 0, elems) ||
            !ds4_gpu_tensor_copy_f32_bf16_rne(slot.out, half_bytes, src_hi, 0, elems))
            return false;
    }
    const uint32_t shape = DS4_TP_BIG_SHAPE_REDUCE | (bf16 ? DS4_TP_BIG_SHAPE_BF16 : 0u);
    *seq_out = ds4_gpu_tp_big_gate_publish_kind(il, gate, T, slot.out, 2ull * half_bytes,
                                                slot.in, 2ull * half_bytes, shape);
    return *seq_out != 0u;
}

static bool ergo_tp_big_finish_dual(struct ds4_ergo_graph *g, uint64_t seq, uint32_t T,
                                    ds4_gpu_tensor *dst_lo, ds4_gpu_tensor *dst_hi,
                                    ergo_tp_slot slot, bool bf16) {
    if (!dst_hi) return ergo_tp_big_finish(g, seq, T, dst_lo, slot, bf16);
    if (!g || !dst_lo || !slot.out || !slot.in || seq == 0u || T == 0u) return false;
    if (!ds4_gpu_tp_big_gate_wait_seq(seq)) return false;
    const uint32_t elems = T * (uint32_t)DS4_N_EMBD;
    const uint64_t half_bytes = (uint64_t)elems * (bf16 ? sizeof(uint16_t) : sizeof(float));
    ds4_gpu_tensor *mine_lo = ds4_gpu_tensor_view(slot.out, 0, half_bytes);
    ds4_gpu_tensor *theirs_lo = ds4_gpu_tensor_view(slot.in, 0, half_bytes);
    ds4_gpu_tensor *mine_hi = ds4_gpu_tensor_view(slot.out, half_bytes, half_bytes);
    ds4_gpu_tensor *theirs_hi = ds4_gpu_tensor_view(slot.in, half_bytes, half_bytes);
    bool ok = mine_lo != NULL && theirs_lo != NULL && mine_hi != NULL && theirs_hi != NULL;
    if (ok) {
        const ds4_gpu_tensor *lo_a = g->tp_rank == 0u ? mine_lo : theirs_lo;
        const ds4_gpu_tensor *lo_b = g->tp_rank == 0u ? theirs_lo : mine_lo;
        const ds4_gpu_tensor *hi_a = g->tp_rank == 0u ? mine_hi : theirs_hi;
        const ds4_gpu_tensor *hi_b = g->tp_rank == 0u ? theirs_hi : mine_hi;
        if (bf16) {
            if (g->tp_world == 2u) {
                ok = ds4_gpu_add_bf16_tensor(dst_lo, lo_a, lo_b, elems) != 0 &&
                     ds4_gpu_add_bf16_tensor(dst_hi, hi_a, hi_b, elems) != 0;
            } else {
                ok = ds4_gpu_tensor_copy_high_half_f32(dst_lo, 0, lo_a, 0, elems) != 0 &&
                     ds4_gpu_tensor_copy_high_half_f32(dst_hi, 0, hi_a, 0, elems) != 0;
            }
        } else if (g->tp_world == 2u) {
            ok = ds4_gpu_add_tensor(dst_lo, lo_a, lo_b, elems) != 0 &&
                 ds4_gpu_add_tensor(dst_hi, hi_a, hi_b, elems) != 0;
        } else {
            ok = ds4_tp_slot_copy(dst_lo, lo_a, half_bytes) &&
                 ds4_tp_slot_copy(dst_hi, hi_a, half_bytes);
        }
    }
    ds4_gpu_tensor_free(mine_lo);
    ds4_gpu_tensor_free(theirs_lo);
    ds4_gpu_tensor_free(mine_hi);
    ds4_gpu_tensor_free(theirs_hi);
    return ok;
}

static bool ergo_tp_f32_gate(struct ds4_ergo_graph *g, uint32_t il, uint32_t gate, uint32_t T,
                             ds4_gpu_tensor *dst) {
    const uint64_t bytes = (uint64_t)T * DS4_N_EMBD * sizeof(float);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (T == 1u) {
        if (!ds4_gpu_tp_gate_encode(il, gate)) return false;
        mine = g->tp_out[slot];
        theirs = g->tp_in[slot];
    } else if (ergo_tp_batch_rows(g, T)) {
        if (!ds4_gpu_tp_batch_gate_encode(il, gate, T)) return false;
        mine = g->tp_batch_out[slot];
        theirs = g->tp_batch_in[slot];
    } else {
        if (T > g->prefill_cap || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (!ds4_gpu_tp_big_gate_encode_kind(il, gate, T, g->tp_bounce_out, bytes,
                                             g->tp_bounce_in, bytes, DS4_TP_BIG_SHAPE_REDUCE))
            return false;
        mine = g->tp_bounce_out;
        theirs = g->tp_bounce_in;
    }
    if (g->tp_world == 2u) {
        return ds4_gpu_add_tensor(dst, g->tp_rank == 0u ? mine : theirs,
                                  g->tp_rank == 0u ? theirs : mine,
                                  T * (uint32_t)DS4_N_EMBD) != 0;
    }
    return ds4_tp_slot_copy(dst, g->tp_rank == 0u ? mine : theirs, bytes);
}

static bool ergo_tp_f32_gate_dual(struct ds4_ergo_graph *g, uint32_t il, uint32_t gate, uint32_t T,
                                  ds4_gpu_tensor *dst_lo, ds4_gpu_tensor *dst_hi) {
    if (!dst_hi && T > 1u && !ergo_tp_batch_rows(g, T))
        return ergo_tp_f32_gate(g, il, gate, T, dst_lo);
    const uint64_t half = (uint64_t)T * DS4_N_EMBD * sizeof(float);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (T == 1u) {
        if (!ds4_gpu_tp_gate_encode(il, gate)) return false;
        mine = g->tp_out[slot];
        theirs = g->tp_in[slot];
    } else if (ergo_tp_batch_rows(g, T)) {
        if (!ds4_gpu_tp_batch_gate_encode(il, gate, T)) return false;
        mine = g->tp_batch_out[slot];
        theirs = g->tp_batch_in[slot];
    } else {
        if (T > g->prefill_cap || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (!ds4_gpu_tp_big_gate_encode_kind(il, gate, T, g->tp_bounce_out, 2ull * half,
                                             g->tp_bounce_in, 2ull * half, DS4_TP_BIG_SHAPE_REDUCE))
            return false;
        mine = g->tp_bounce_out;
        theirs = g->tp_bounce_in;
    }
    ds4_gpu_tensor *mine_lo = ds4_gpu_tensor_view(mine, 0, half);
    ds4_gpu_tensor *theirs_lo = ds4_gpu_tensor_view(theirs, 0, half);
    ds4_gpu_tensor *mine_hi = dst_hi ? ds4_gpu_tensor_view(mine, half, half) : NULL;
    ds4_gpu_tensor *theirs_hi = dst_hi ? ds4_gpu_tensor_view(theirs, half, half) : NULL;
    bool ok = mine_lo != NULL && theirs_lo != NULL && (!dst_hi || (mine_hi != NULL && theirs_hi != NULL));
    if (ok) {
        if (g->tp_world == 2u) {
            ok = ds4_gpu_add_tensor(dst_lo, g->tp_rank == 0u ? mine_lo : theirs_lo,
                                    g->tp_rank == 0u ? theirs_lo : mine_lo,
                                    T * (uint32_t)DS4_N_EMBD) != 0;
            if (ok && dst_hi) {
                ok = ds4_gpu_add_tensor(dst_hi, g->tp_rank == 0u ? mine_hi : theirs_hi,
                                        g->tp_rank == 0u ? theirs_hi : mine_hi,
                                        T * (uint32_t)DS4_N_EMBD) != 0;
            }
        } else {
            ok = ds4_tp_slot_copy(dst_lo, g->tp_rank == 0u ? mine_lo : theirs_lo, half);
            if (ok && dst_hi)
                ok = ds4_tp_slot_copy(dst_hi, g->tp_rank == 0u ? mine_hi : theirs_hi, half);
        }
    }
    ds4_gpu_tensor_free(mine_lo);
    ds4_gpu_tensor_free(theirs_lo);
    ds4_gpu_tensor_free(mine_hi);
    ds4_gpu_tensor_free(theirs_hi);
    return ok;
}

static bool ergo_shared_ffn_partial(const struct ds4_ergo_graph *g, ds4_ergo_workspace *ws,
                                    const ds4_engine *e, uint32_t il, uint32_t b, bool moe,
                                    ds4_gpu_tensor *out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD;
    const ds4_tensor *up = moe ? lw->ffn_up_shexp : lw->ffn_up;
    const ds4_tensor *down = moe ? lw->ffn_down_shexp : lw->ffn_down;
    const uint32_t full = moe ? g_ds4_shape.n_ff_shared : DS4_N_FF_DENSE;
    const uint32_t c0 = moe ? g->tp_shared_c0 : g->tp_dense_c0;
    const uint32_t nc = moe ? g->tp_shared_nc : g->tp_dense_nc;
    const uint64_t up_off = up->abs_offset + (uint64_t)c0 * ergo_dense_row_bytes(up);
    const uint64_t up_bytes = (uint64_t)nc * ergo_dense_row_bytes(up);
    if (!ds4_gpu_ergo_project_map(ws->mid, mdl->map, mdl->size, up_off, up_bytes,
                                  ws->norm, up->type, d, nc, b) ||
        !ergo_rows_map_call(DS4_ERGO_RELU2, b, nc, ws->mid, NULL, ws->mid, NULL, NULL, NULL, NULL, NULL, 0u, 0u))
        return false;
    const ds4_ergo_tp_pack *pack = (const ds4_ergo_tp_pack *)e->tp.pack;
    if (pack && pack->ffn_split && pack->ffn_down[il]) {
        return ds4_gpu_ergo_project_tensor(out, pack->ffn_down[il], ws->mid, down->type, nc, d, b) != 0;
    }
    return ds4_gpu_ergo_project_slice_map(out, mdl->map, mdl->size, down->abs_offset, down->bytes,
                                          ws->mid, down->type, full, c0, nc, d, d, 0u, b) != 0;
}

static bool ergo_shared_ffn_into(ds4_ergo_workspace *ws, const ds4_model *mdl, const ds4_layer_weights *lw,
                                 uint32_t b, uint32_t width, bool moe, ds4_gpu_tensor *shared_out) {
    const uint32_t d = DS4_N_EMBD;
    const ds4_tensor *up = moe ? lw->ffn_up_shexp : lw->ffn_up;
    const ds4_tensor *down = moe ? lw->ffn_down_shexp : lw->ffn_down;
    if (!ds4_gpu_ergo_project_map(ws->mid, mdl->map, mdl->size, up->abs_offset, up->bytes,
                                  ws->norm, up->type, d, width, b) ||
        !ergo_rows_map_call(DS4_ERGO_RELU2, b, width, ws->mid, NULL, ws->mid, NULL, NULL, NULL, NULL, NULL, 0u, 0u) ||
        !ds4_gpu_ergo_project_map(ws->branch, mdl->map, mdl->size, down->abs_offset, down->bytes,
                                  ws->mid, down->type, width, d, b))
        return false;
    return !moe || ergo_rows_map_call(DS4_ERGO_NORM, b, d, shared_out, NULL, ws->branch,
                                      mdl, lw->ffn_shexp_norm, NULL, NULL, NULL, 0u, 1u);
}

static bool ergo_router(ds4_ergo_workspace *ws, const ds4_model *mdl, const ds4_layer_weights *lw,
                        uint32_t b, uint32_t exp_first, uint32_t exp_count, bool tp, uint32_t *offsets) {
    const uint32_t n = DS4_N_EXPERT, k = DS4_N_EXPERT_USED;
    const float *bias = (const float *)tensor_data(mdl, lw->ffn_exp_probs_b);
    int *ids = xmalloc((size_t)b * k * sizeof(*ids));
    memset(offsets, 0, (n + 1u) * sizeof(*offsets));
    for (uint32_t row = 0; row < b; row++) {
        float *score = ws->scores_host + (size_t)row * n;
        int *selected = ids + (size_t)row * k;
        for (uint32_t j = 0; j < k; j++) selected[j] = -1;
        for (uint32_t i = 0; i < n; i++) {
            score[i] = 1.0f / (1.0f + expf(-score[i]));
            const float v = score[i] + bias[i];
            uint32_t j = 0;
            while (j < k && selected[j] >= 0 && v <= score[selected[j]] + bias[selected[j]]) j++;
            if (j < k) {
                memmove(selected + j + 1u, selected + j, (k - 1u - j) * sizeof(*selected));
                selected[j] = (int)i;
            }
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            sum += score[selected[j]];
            offsets[selected[j] + 1u]++;
        }
        if (!(sum > 0.0f) || !isfinite(sum)) {
            free(ids);
            return false;
        }
        for (uint32_t j = 0; j < k; j++) {
            ws->prob_host[row * k + j] =
                ergo_bf_host(score[selected[j]] / (sum + 1e-20f) * DS4_EXPERT_WEIGHT_SCALE);
            if (tp) {
                const uint32_t e = (uint32_t)selected[j];
                ws->owned_host[row * k + j] = (e >= exp_first && e < exp_first + exp_count) ? 1 : 0;
            }
        }
    }
    for (uint32_t i = 0; i < n; i++) offsets[i + 1u] += offsets[i];
    uint32_t *cursor = xmalloc(n * sizeof(*cursor));
    memcpy(cursor, offsets, n * sizeof(*cursor));
    for (uint32_t r = 0; r < b * k; r++) {
        const uint32_t idx = cursor[ids[r]]++;
        ws->map_host[2u * idx] = (int)(r / k);
        ws->map_host[2u * idx + 1u] = (int)r;
    }
    free(ids);
    free(cursor);
    bool ok = ds4_gpu_tensor_write(ws->map, 0, ws->map_host, (uint64_t)b * k * 2u * sizeof(int32_t)) &&
              ds4_gpu_tensor_write(ws->prob, 0, ws->prob_host, (uint64_t)b * k * sizeof(float));
    if (ok && tp)
        ok = ds4_gpu_tensor_write(ws->owned_mask, 0, ws->owned_host, (uint64_t)b * k * sizeof(int32_t));
    return ok;
}

static bool ergo_run_expert_resident(ds4_ergo_workspace *ws, const ds4_model *mdl, const ds4_layer_weights *lw,
                                     uint32_t expert, uint32_t first, uint32_t rows) {
    const uint32_t d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    const uint64_t up_bytes = lw->ffn_up_exps->bytes / DS4_N_EXPERT;
    const uint64_t down_bytes = lw->ffn_down_exps->bytes / DS4_N_EXPERT;
    ds4_gpu_tensor *map = ds4_gpu_tensor_view(ws->map, (uint64_t)first * 8u, (uint64_t)rows * 8u);
    const bool ok = map &&
        ergo_rows_map_call(DS4_ERGO_GATHER, rows, d, ws->expert_x, NULL, ws->norm, NULL, NULL, NULL, NULL, map, 0u, 0u) &&
        ds4_gpu_ergo_project_map(ws->mid, mdl->map, mdl->size,
                                 lw->ffn_up_exps->abs_offset + (uint64_t)expert * up_bytes, up_bytes,
                                 ws->expert_x, lw->ffn_up_exps->type, d, inter, rows) &&
        ergo_rows_map_call(DS4_ERGO_RELU2, rows, inter, ws->mid, NULL, ws->mid, NULL, NULL, NULL, NULL, NULL, 0u, 0u) &&
        ds4_gpu_ergo_project_map(ws->expert_y, mdl->map, mdl->size,
                                 lw->ffn_down_exps->abs_offset + (uint64_t)expert * down_bytes, down_bytes,
                                 ws->mid, lw->ffn_down_exps->type, inter, d, rows) &&
        ergo_rows_map_call(DS4_ERGO_ROUTE, rows, d, ws->routes, NULL, ws->expert_y,
                           mdl, lw->ffn_exp_norm, NULL, ws->prob, map, expert, 0u);
    ds4_gpu_tensor_free(map);
    return ok;
}

static bool ergo_run_expert_streamed(ds4_ergo_workspace *ws, const ds4_model *mdl, const ds4_layer_weights *lw,
                                     uint32_t expert, uint32_t slot, uint32_t first, uint32_t rows) {
    const uint32_t d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    ds4_gpu_tensor *map = ds4_gpu_tensor_view(ws->map, (uint64_t)first * 8u, (uint64_t)rows * 8u);
    ergo_slot *weights = ws->io.slots + slot;
    const bool ok = map &&
        ergo_rows_map_call(DS4_ERGO_GATHER, rows, d, ws->expert_x, NULL, ws->norm, NULL, NULL, NULL, NULL, map, 0u, 0u) &&
        ds4_gpu_ergo_project_tensor(ws->mid, weights->up, ws->expert_x, lw->ffn_up_exps->type, d, inter, rows) &&
        ergo_rows_map_call(DS4_ERGO_RELU2, rows, inter, ws->mid, NULL, ws->mid, NULL, NULL, NULL, NULL, NULL, 0u, 0u) &&
        ds4_gpu_ergo_project_tensor(ws->expert_y, weights->down, ws->mid, lw->ffn_down_exps->type, inter, d, rows) &&
        ergo_rows_map_call(DS4_ERGO_ROUTE, rows, d, ws->routes, NULL, ws->expert_y,
                           mdl, lw->ffn_exp_norm, NULL, ws->prob, map, expert, 0u);
    ds4_gpu_tensor_free(map);
    return ok;
}

static bool ergo_fence(const ds4_engine *e) {
    return ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0 &&
           (!e || !e->tp.active || (!ds4_gpu_tp_failed() && !ds4_tp_failed(e->tp.ctx)));
}

static bool ergo_moe_shared_step(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                 uint32_t il, uint32_t b, ds4_gpu_tensor *shared_out,
                                 ds4_gpu_tensor *part, bool split_ffn, bool big, bool bf16) {
    if (!split_ffn)
        return ergo_shared_ffn_into(ws, &e->model, &e->weights.layer[il], b, g_ds4_shape.n_ff_shared, true, shared_out);
    if (big && bf16)
        return ergo_shared_ffn_partial(g, ws, e, il, b, true, ws->branch);
    const uint64_t half = (uint64_t)b * DS4_N_EMBD * sizeof(float);
    ds4_gpu_tensor *part_hi = ds4_gpu_tensor_view(part, half, half);
    const bool ok = part_hi && ergo_shared_ffn_partial(g, ws, e, il, b, true, part_hi);
    ds4_gpu_tensor_free(part_hi);
    return ok;
}

static bool ergo_moe_tp_reduce_kick(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                    uint32_t il, uint32_t b, ds4_gpu_tensor *shared_out,
                                    ds4_gpu_tensor *part, ergo_tp_slot tp_slot, bool big, bool bf16,
                                    uint32_t sum_expert, const ds4_gpu_tensor *sum_map,
                                    uint64_t *seq_out, bool *dual_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t k = DS4_N_EXPERT_USED, d = DS4_N_EMBD;
    const bool split_ffn = g->tp_ffn;
    const uint64_t half = (uint64_t)b * d * sizeof(float);
    if (split_ffn) {
        if (big) {
            if (bf16) {
                if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->expert_y, NULL, ws->routes,
                                        NULL, NULL, NULL, NULL, sum_map, sum_expert, k))
                    return false;
                *dual_out = true;
                return ergo_tp_big_kick_dual(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, ws->branch,
                                             tp_slot, true, seq_out);
            }
            ds4_gpu_tensor *part_lo = ds4_gpu_tensor_view(part, 0, half);
            const bool summed = part_lo && ergo_rows_map_call(DS4_ERGO_SUM, b, d, part_lo, NULL, ws->routes,
                                                              NULL, NULL, NULL, NULL, sum_map, sum_expert, k);
            ds4_gpu_tensor_free(part_lo);
            if (!summed) return false;
            *dual_out = true;
            return ergo_tp_big_kick_dual(g, il, DS4_TP_GATE_FFN, b, NULL, part, tp_slot, false, seq_out);
        }
        ds4_gpu_tensor *part_lo = ds4_gpu_tensor_view(part, 0, half);
        const bool summed = part_lo && ergo_rows_map_call(DS4_ERGO_SUM, b, d, part_lo, NULL, ws->routes,
                                                          NULL, NULL, NULL, NULL, sum_map, sum_expert, k);
        ds4_gpu_tensor_free(part_lo);
        if (!summed || !ergo_tp_f32_gate_dual(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, ws->branch))
            return false;
        if (!ergo_rows_map_call(DS4_ERGO_NORM, b, d, shared_out, NULL, ws->branch,
                                mdl, lw->ffn_shexp_norm, NULL, NULL, NULL, 0u, 1u))
            return false;
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                                  NULL, NULL, NULL, shared_out, NULL, 2u, k);
    }
    if (big) {
        if (bf16) {
            if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->expert_y, NULL, ws->routes,
                                    NULL, NULL, NULL, NULL, sum_map, sum_expert, k))
                return false;
            return ergo_tp_big_kick(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, tp_slot, true, seq_out);
        }
        if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, part, NULL, ws->routes,
                                NULL, NULL, NULL, NULL, sum_map, sum_expert, k))
            return false;
        return ergo_tp_big_kick(g, il, DS4_TP_GATE_FFN, b, part, tp_slot, false, seq_out);
    }
    if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, part, NULL, ws->routes,
                            NULL, NULL, NULL, NULL, sum_map, sum_expert, k))
        return false;
    if (!ergo_tp_f32_gate(g, il, DS4_TP_GATE_FFN, b, ws->expert_y)) return false;
    return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                              NULL, NULL, NULL, shared_out, NULL, 2u, k);
}

static bool ergo_moe_layer_resident_fast(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws,
                                         const ds4_engine *e, uint32_t il, uint32_t b,
                                         ds4_gpu_tensor *shared_out, ergo_tp_slot tp_slot,
                                         bool bf16, uint64_t *seq_out, bool *dual_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t n = DS4_N_EXPERT, k = DS4_N_EXPERT_USED, d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    const bool tp = g->tp_world >= 2u;
    const bool split_ffn = tp && g->tp_ffn;
    const bool big = tp && b > 1u && !ergo_tp_batch_rows(g, b);
    const uint32_t exp_first = tp ? g->tp_first : 0u;
    const uint32_t exp_count = tp ? g->tp_count : n;
    *seq_out = 0u;
    *dual_out = false;
    ds4_gpu_tensor *part = tp ? (big ? tp_slot.out : ergo_tp_partial(g, il, DS4_TP_GATE_FFN, b)) : NULL;
    if (tp && !part) return false;
    if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(ws->map, ws->prob, ws->scores,
                                                     mdl->map, mdl->size, lw->ffn_exp_probs_b->abs_offset,
                                                     b, n, k, 1e-20f))
        return false;
    if (!ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16))
        return false;
    const char *tiled_env = getenv("DS4_ERGO_MOE_TILED");
    const uint32_t tiled_min_b = 2u;
    const bool tiled = b >= 2u && b <= DS4_SESSION_BATCH_ROWS &&
        (uint64_t)b * k <= 256u &&
        (tiled_env ? ds4_env_flag("DS4_ERGO_MOE_TILED", true) : b >= tiled_min_b);
    if (!tiled ||
        !ds4_gpu_ergo_moe_tiled_map(ws->routes, ws->mid, mdl->map, mdl->size,
                                    lw->ffn_up_exps->abs_offset, lw->ffn_up_exps->bytes,
                                    lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->bytes,
                                    ws->norm, ws->map, lw->ffn_up_exps->type, lw->ffn_down_exps->type,
                                    d, inter, d, n, k, b, exp_first, exp_count)) {
        if (!ds4_gpu_ergo_moe_id_map(ws->mid, mdl->map, mdl->size,
                                     lw->ffn_up_exps->abs_offset, lw->ffn_up_exps->bytes,
                                     ws->norm, ws->map, lw->ffn_up_exps->type, d, inter, n, 1u, k, b,
                                     g->tp_rank, tp ? g->tp_world : 1u, exp_first, exp_count))
            return false;
        if (!ergo_rows_map_call(DS4_ERGO_RELU2, b * k, inter, ws->mid, NULL, ws->mid,
                                NULL, NULL, NULL, NULL, NULL, 0u, 0u))
            return false;
        if (!ds4_gpu_ergo_moe_id_map(ws->routes, mdl->map, mdl->size,
                                     lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->bytes,
                                     ws->mid, ws->map, lw->ffn_down_exps->type, inter, d, n, k, k, b,
                                     g->tp_rank, tp ? g->tp_world : 1u, exp_first, exp_count))
            return false;
    }
    const ds4_ergo_args rp = {
        .op = DS4_ERGO_ROUTE,
        .dim = d,
        .rows = b * k,
        .used = 1u,
        .kv0 = exp_first,
        .kv_stride = tp ? exp_count : 0u,
        .eps = DS4_RMS_EPS,
        .theta = DS4_EXPERT_WEIGHT_SCALE,
    };
    if (!ds4_gpu_ergo_rows_map(&rp, ws->routes, NULL, ws->routes, mdl->map, mdl->size,
                               lw->ffn_exp_norm->abs_offset, lw->ffn_exp_norm->bytes,
                               0u, 0u, ws->prob, ws->map))
        return false;
    if (!tp) {
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->routes,
                                  NULL, NULL, NULL, shared_out, NULL, 0u, k);
    }
    return ergo_moe_tp_reduce_kick(g, ws, e, il, b, shared_out, part, tp_slot, big, bf16,
                                   3u, NULL, seq_out, dual_out);
}

static bool ergo_moe_layer_resident_grouped_kick(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws,
                                                 const ds4_engine *e, uint32_t il, uint32_t b,
                                                 ds4_gpu_tensor *shared_out, ergo_tp_slot tp_slot,
                                                 bool bf16, uint64_t *seq_out, bool *dual_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t n = DS4_N_EXPERT, k = DS4_N_EXPERT_USED, d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    const bool tp = g->tp_world >= 2u;
    const bool split_ffn = tp && g->tp_ffn;
    const bool big = tp && b > 1u && !ergo_tp_batch_rows(g, b);
    const uint32_t exp_first = tp ? g->tp_first : 0u;
    const uint32_t exp_count = tp ? g->tp_count : n;
    *seq_out = 0u;
    *dual_out = false;
    ds4_gpu_tensor *part = tp ? (big ? tp_slot.out : ergo_tp_partial(g, il, DS4_TP_GATE_FFN, b)) : NULL;
    if (tp && !part) {
        ds4_gpu_core_mm_same_input(0);
        return false;
    }
    const bool shared_ok = ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16);
    ds4_gpu_core_mm_same_input(0);
    if (!shared_ok) return false;
    if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(ws->map, ws->prob, ws->scores,
                                                     mdl->map, mdl->size, lw->ffn_exp_probs_b->abs_offset,
                                                     b, n, k, 1e-20f))
        return false;
    if (!ds4_gpu_core_moe_mm_relu2_bf16_tensor(ws->routes, ws->norm, ws->map,
                                               tp ? ws->owned_mask : NULL,
                                               ws->routes, ws->mid,
                                               mdl->map, mdl->size,
                                               lw->ffn_up_exps->abs_offset, lw->ffn_down_exps->abs_offset,
                                               lw->ffn_up_exps->type, lw->ffn_down_exps->type,
                                               n, exp_first, exp_count, b, k, d, inter, d, 0.0f))
        return false;
    const ds4_ergo_args rp = {
        .op = DS4_ERGO_ROUTE,
        .dim = d,
        .rows = b * k,
        .used = tp ? 2u : 1u,
        .kv0 = exp_first,
        .kv_stride = tp ? exp_count : 0u,
        .eps = DS4_RMS_EPS,
        .theta = DS4_EXPERT_WEIGHT_SCALE,
    };
    if (!ds4_gpu_ergo_rows_map(&rp, ws->routes, NULL, ws->routes, mdl->map, mdl->size,
                               lw->ffn_exp_norm->abs_offset, lw->ffn_exp_norm->bytes,
                               0u, 0u, ws->prob, tp ? ws->owned_mask : ws->map))
        return false;
    if (!tp) {
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->routes,
                                  NULL, NULL, NULL, shared_out, NULL, 0u, k);
    }
    return ergo_moe_tp_reduce_kick(g, ws, e, il, b, shared_out, part, tp_slot, big, bf16,
                                   4u, ws->owned_mask, seq_out, dual_out);
}

static bool ergo_moe_layer(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                           uint32_t il, uint32_t b, bool staged, ds4_gpu_tensor *shared_out,
                           ergo_tp_slot tp_slot, bool bf16, uint64_t *seq_out, bool *dual_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t n = DS4_N_EXPERT, d = DS4_N_EMBD;
    const bool tp = g->tp_world >= 2u;
    const bool split_ffn = tp && g->tp_ffn;
    const bool big = tp && b > 1u && !ergo_tp_batch_rows(g, b);
    const uint32_t exp_first = tp ? g->tp_first : 0u;
    const uint32_t exp_count = tp ? g->tp_count : n;
    const uint64_t half = (uint64_t)b * d * sizeof(float);
    *seq_out = 0u;
    *dual_out = false;
    ds4_gpu_tensor *part = tp ? (big ? tp_slot.out : ergo_tp_partial(g, il, DS4_TP_GATE_FFN, b)) : NULL;
    if (tp && !part) return false;
    uint32_t offsets[DS4_MAX_EXPERT + 1], experts[DS4_MAX_EXPERT], ne = 0u;
    int slots[DS4_MAX_EXPERT];
    bool hit[DS4_MAX_EXPERT];

    if (!ds4_gpu_tensor_read(ws->scores, 0, ws->scores_host, (uint64_t)b * n * sizeof(float)) ||
        !ergo_router(ws, mdl, lw, b, exp_first, exp_count, tp, offsets))
        return false;
    for (uint32_t i = exp_first; i < exp_first + exp_count; i++)
        if (offsets[i + 1u] != offsets[i]) experts[ne++] = i;

    if (!ws->streaming) {
        if (!ds4_gpu_begin_commands() ||
            !ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16))
            return false;
        for (uint32_t j = 0; j < ne; j++) {
            const uint32_t ex = experts[j];
            if (!ergo_run_expert_resident(ws, mdl, lw, ex, offsets[ex], offsets[ex + 1u] - offsets[ex]))
                return false;
        }
    } else if (staged) {
        ws->staged_used += ne;
        if (!ds4_gpu_commands_active() && !ds4_gpu_begin_commands()) return false;
        if (ws->staged_layer != il &&
            !ergo_stage_layer(ws, lw, il, exp_first, exp_count)) return false;
        const double wait_t0 = now_sec();
        if (!ergo_wait_reads(&ws->io, ws->io.end, NULL)) return false;
        ergo_profile_note_staged(ws, now_sec() - wait_t0);
        if (!ergo_promote_staged(ws, il, exp_count)) return false;
        if (ergo_ssd_prefill_overlap_enabled() && il + 1u <= g->layer_end &&
            !ergo_stage_layer(ws, &e->weights.layer[il + 1u], il + 1u, exp_first, exp_count))
            return false;
        if ((!ds4_gpu_commands_active() && !ds4_gpu_begin_commands()) ||
            !ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16))
            return false;
        for (uint32_t j = 0; j < ne; j++) {
            const uint32_t ex = experts[j];
            const uint32_t slot = ws->nslots - 2u * exp_count + (il % 2u) * exp_count + (ex - exp_first);
            if (!ergo_run_expert_streamed(ws, mdl, lw, ex, slot, offsets[ex], offsets[ex + 1u] - offsets[ex]))
                return false;
        }
    } else if (ne == 0u) {
        if (!ds4_gpu_begin_commands() ||
            !ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16))
            return false;
    } else {
        const uint64_t hits0 = ws->hits, misses0 = ws->misses, bytes0 = ws->read_bytes;
        double wait_sec = 0.0;
        for (uint32_t base = 0u; base < ne;) {
            uint32_t count = ne - base;
            if (count > ws->main_cap) count = ws->main_cap;
            if (!ergo_reserve_slots(ws, lw, il, experts + base, count, slots, hit) || !ds4_gpu_begin_commands())
                return false;
            if (base == 0u &&
                !ergo_moe_shared_step(g, ws, e, il, b, shared_out, part, split_ffn, big, bf16))
                return false;
            for (uint32_t j = 0; j < count; j++) {
                if (hit[j]) {
                    const uint32_t ex = experts[base + j];
                    if (!ergo_run_expert_streamed(ws, mdl, lw, ex, (uint32_t)slots[j],
                                                  offsets[ex], offsets[ex + 1u] - offsets[ex]))
                        return false;
                }
            }
            if (!ds4_gpu_flush_commands()) return false;
            ergo_io *io = &ws->io;
            for (uint32_t done = 0u; done < io->end; done++) {
                uint32_t j = 0u;
                const double wait_t0 = now_sec();
                const bool ok = ergo_wait_reads(io, done + 1u, &j);
                wait_sec += now_sec() - wait_t0;
                const uint32_t ex = experts[base + j];
                if (!ok || !ergo_run_expert_streamed(ws, mdl, lw, ex, (uint32_t)slots[j],
                                                     offsets[ex], offsets[ex + 1u] - offsets[ex]))
                    return false;
                if (done + 1u < io->end && (done == 0u || (done & 3u) == 3u) && !ds4_gpu_flush_commands())
                    return false;
            }
            base += count;
            if (base < ne && !ergo_fence(e)) return false;
        }
        ds4_gpu_ssd_profile_add_native(ws->hits - hits0, ws->misses - misses0,
                                        ws->read_bytes - bytes0, wait_sec * 1000.0);
    }

    if (!tp) {
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->routes,
                                  NULL, NULL, NULL, shared_out, NULL, 0u, DS4_N_EXPERT_USED);
    }
    if (split_ffn) {
        if (big) {
            if (bf16) {
                if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->expert_y, NULL, ws->routes,
                                        NULL, NULL, NULL, NULL, ws->owned_mask, 1u, DS4_N_EXPERT_USED))
                    return false;
                *dual_out = true;
                return ergo_tp_big_kick_dual(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, ws->branch,
                                             tp_slot, true, seq_out);
            }
            ds4_gpu_tensor *part_lo = ds4_gpu_tensor_view(part, 0, half);
            const bool summed = part_lo && ergo_rows_map_call(DS4_ERGO_SUM, b, d, part_lo, NULL, ws->routes,
                                                              NULL, NULL, NULL, NULL, ws->owned_mask, 1u,
                                                              DS4_N_EXPERT_USED);
            ds4_gpu_tensor_free(part_lo);
            if (!summed) return false;
            *dual_out = true;
            return ergo_tp_big_kick_dual(g, il, DS4_TP_GATE_FFN, b, NULL, part, tp_slot, false, seq_out);
        }
        ds4_gpu_tensor *part_lo = ds4_gpu_tensor_view(part, 0, half);
        const bool summed = part_lo && ergo_rows_map_call(DS4_ERGO_SUM, b, d, part_lo, NULL, ws->routes,
                                                          NULL, NULL, NULL, NULL, ws->owned_mask, 1u,
                                                          DS4_N_EXPERT_USED);
        ds4_gpu_tensor_free(part_lo);
        if (!summed || !ergo_tp_f32_gate_dual(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, ws->branch))
            return false;
        if (!ergo_rows_map_call(DS4_ERGO_NORM, b, d, shared_out, NULL, ws->branch,
                                mdl, lw->ffn_shexp_norm, NULL, NULL, NULL, 0u, 1u))
            return false;
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                                  NULL, NULL, NULL, shared_out, NULL, 2u, DS4_N_EXPERT_USED);
    }
    if (big) {
        if (bf16) {
            if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->expert_y, NULL, ws->routes,
                                    NULL, NULL, NULL, NULL, ws->owned_mask, 1u, DS4_N_EXPERT_USED))
                return false;
            return ergo_tp_big_kick(g, il, DS4_TP_GATE_FFN, b, ws->expert_y, tp_slot, true, seq_out);
        }
        if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, part, NULL, ws->routes,
                                NULL, NULL, NULL, NULL, ws->owned_mask, 1u, DS4_N_EXPERT_USED))
            return false;
        return ergo_tp_big_kick(g, il, DS4_TP_GATE_FFN, b, part, tp_slot, false, seq_out);
    }
    if (!ergo_rows_map_call(DS4_ERGO_SUM, b, d, part, NULL, ws->routes,
                            NULL, NULL, NULL, NULL, ws->owned_mask, 1u, DS4_N_EXPERT_USED))
        return false;
    if (!ergo_tp_f32_gate(g, il, DS4_TP_GATE_FFN, b, ws->expert_y)) return false;
    return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                              NULL, NULL, NULL, shared_out, NULL, 2u, DS4_N_EXPERT_USED);
}

static void ergo_fill_rope(float *dst, const uint32_t *positions, uint32_t b, uint32_t hd) {
    for (uint32_t j = 0; j < hd; j += 2u) {
        const float inv = 1.0f / powf(DS4_ROPE_FREQ_BASE, (float)j / (float)hd);
        for (uint32_t t = 0; t < b; t++) {
            const double phase = (double)positions[t] * inv;
            dst[(size_t)t * hd + j] = (float)cos(phase);
            dst[(size_t)t * hd + j + 1u] = (float)sin(phase);
        }
    }
}

static bool ergo_steer(struct ds4_ergo_graph *g, ds4_gpu_tensor *x, uint32_t il, uint32_t T, bool attn) {
    return ds4_steering_apply(&g->steer, x, il, T, attn, false);
}

static bool ergo_output_head_rows(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, ds4_engine *e,
                                  ds4_gpu_tensor *last_state, float *logits_out) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t d = DS4_N_EMBD, V = DS4_N_VOCAB;
    if (!ergo_rows_map_call(DS4_ERGO_NORM, 1u, d, ws->norm, NULL, last_state,
                            mdl, w->output_norm, NULL, NULL, NULL, 0u, 0u))
        return false;
    if (g->tp_world >= 2u && g->tp_vocab_slice && g->tp_vocab_nv > 0u) {
        const uint64_t row_bytes = (uint64_t)d * 2u;
        const uint64_t off = w->output->abs_offset + (uint64_t)g->tp_vocab_v0 * row_bytes;
        const uint64_t bytes = (uint64_t)g->tp_vocab_nv * row_bytes;
        if (!g->tp_vocab_logits ||
            !ds4_gpu_ergo_project_map(g->tp_vocab_logits, mdl->map, mdl->size, off, bytes,
                                      ws->norm, DS4_TENSOR_BF16, d, g->tp_vocab_nv, 1u))
            return false;
        if (!ergo_fence(e)) return false;
        if (logits_out) {
            if (!ds4_gpu_tensor_read(g->tp_vocab_logits, 0, logits_out + g->tp_vocab_v0,
                                     (uint64_t)g->tp_vocab_nv * sizeof(float)))
                return false;
        }
        return true;
    }
    if (!ds4_gpu_ergo_project_map(g->head, mdl->map, mdl->size, w->output->abs_offset, w->output->bytes,
                                  ws->norm, DS4_TENSOR_BF16, d, V, 1u))
        return false;
    if (!ergo_fence(e)) return false;
    return !logits_out || ds4_gpu_tensor_read(g->head, 0, logits_out, (uint64_t)V * sizeof(float));
}

static bool ergo_grouped_resident_layer_ok(const struct ds4_ergo_graph *g, const ds4_ergo_workspace *ws,
                                           const ds4_layer_weights *lw, uint32_t b, uint32_t exp_count,
                                           const ds4_engine *e, bool staged) {
    const uint32_t up_align = lw->ffn_up_exps->type == DS4_TENSOR_MXFP4 ? 32u : 256u;
    const uint32_t dn_align = lw->ffn_down_exps->type == DS4_TENSOR_MXFP4 ? 32u : 256u;
    const bool stream_ok = !ws->streaming || (e && staged && !e->quality);
    const uint32_t min_grouped_b = ds4_env_flag("DS4_ERGO_OPT", true) ? 9u : 8u;
    return stream_ok && b >= min_grouped_b && DS4_N_EXPERT <= 256u &&
        ds4_gpu_core_moe_mm_relu2_bf16_available() &&
        (DS4_N_EMBD % 64u) == 0u && (DS4_N_EMBD % up_align) == 0u &&
        (DS4_N_FF_EXP % 64u) == 0u && (DS4_N_FF_EXP % dn_align) == 0u &&
        (lw->ffn_up_exps->type == DS4_TENSOR_IQ2_XXS ||
         lw->ffn_up_exps->type == DS4_TENSOR_Q2_K ||
         lw->ffn_up_exps->type == DS4_TENSOR_MXFP4) &&
        (lw->ffn_down_exps->type == DS4_TENSOR_IQ2_XXS ||
         lw->ffn_down_exps->type == DS4_TENSOR_Q2_K ||
         lw->ffn_down_exps->type == DS4_TENSOR_MXFP4) &&
        (g->tp_world < 2u || exp_count > 0u) &&
        ds4_env_flag("DS4_ERGO_MOE_GROUPED_NAX", true);
}

static bool ergo_qkv_fused_wanted(const ds4_engine *e, uint32_t d, uint32_t q_rows,
                                  uint32_t kv_rows, uint32_t b) {
    if (b < 2u || b > DS4_SESSION_BATCH_ROWS || !ds4_env_flag("DS4_ERGO_QKV_FUSED", true))
        return false;
    if (b <= 8u) return true;
    const bool nax_ok = (!e || !e->quality) && (d % 64u) == 0u &&
        (q_rows % 64u) == 0u && (kv_rows % 64u) == 0u &&
        ds4_env_flag("DS4_ERGO_BF16_STAGED", true);
    return !nax_ok;
}

static bool ergo_attn_stage_compute(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                    uint32_t il, uint32_t b, uint32_t pos, ds4_gpu_tensor *state_in,
                                    ds4_gpu_tensor *rope_in, ergo_tp_slot tp_slot, bool bf16,
                                    uint64_t *attn_seq_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM;
    const uint32_t H = DS4_N_HEAD, HK = DS4_N_HEAD_KV;
    const bool cut = g->tp_attn && g->tp_world >= 2u;
    const uint32_t HKr = cut ? g->tp_nkv : HK;
    const uint32_t Hr = HKr * (H / HK);
    const uint32_t kv0 = cut ? g->tp_kv0 : 0u;
    const uint32_t h0 = kv0 * (H / HK);
    const uint32_t kvs = cut && !g->cache_whole ? HKr : HK;
    const uint32_t kv_off_heads = cut && g->cache_whole ? kv0 : 0u;
    const uint32_t total_heads = Hr + 2u * HKr;
    const uint64_t qkv_row_bytes = ergo_dense_row_bytes(lw->attn_qkv);
    const uint32_t cap = ergo_layer_kv_cap(il, g->ctx, g->prefill_cap);
    const uint32_t win = ergo_layer_is_sliding(il) ? DS4_N_SWA : 0u;
    *attn_seq_out = 0u;
    ds4_ergo_args p = {
        .op = DS4_ERGO_PREP, .dim = d, .rows = b * total_heads,
        .heads = Hr, .kv_heads = HKr, .head_dim = hd,
        .pos = pos, .cap = cap, .window = win,
        .used = cut ? 1u : 0u,
        .kv0 = kv_off_heads, .kv_stride = kvs,
        .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
    };
    if (!ergo_rows_map_call(DS4_ERGO_NORM, b, d, ws->norm, NULL, state_in,
                            mdl, lw->attn_norm, NULL, NULL, NULL, 0u, 0u))
        return false;
    if (!cut) {
        if (!ds4_gpu_ergo_project_map(ws->qkv, mdl->map, mdl->size, lw->attn_qkv->abs_offset,
                                      lw->attn_qkv->bytes, ws->norm, lw->attn_qkv->type,
                                      d, total_heads * hd, b))
            return false;
    } else {
        const uint64_t q_off = lw->attn_qkv->abs_offset + (uint64_t)h0 * hd * qkv_row_bytes;
        const uint64_t k_off = lw->attn_qkv->abs_offset + (uint64_t)(H + kv0) * hd * qkv_row_bytes;
        const uint64_t v_off = lw->attn_qkv->abs_offset + (uint64_t)(H + HK + kv0) * hd * qkv_row_bytes;
        const bool fused_qkv = lw->attn_qkv->type == DS4_TENSOR_BF16 &&
            ergo_qkv_fused_wanted(e, d, Hr * hd, HKr * hd, b) &&
            ds4_gpu_ergo_project_qkv_map(ws->qkv, mdl->map, mdl->size, q_off, k_off, v_off,
                                         ws->norm, d, Hr * hd, HKr * hd, b) != 0;
        if (!fused_qkv) {
            const uint64_t q_out_bytes = (uint64_t)b * Hr * hd * sizeof(float);
            const uint64_t k_out_bytes = (uint64_t)b * HKr * hd * sizeof(float);
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(ws->qkv, 0u, q_out_bytes);
            ds4_gpu_tensor *kv = ds4_gpu_tensor_view(ws->qkv, q_out_bytes, k_out_bytes);
            ds4_gpu_tensor *vv = ds4_gpu_tensor_view(ws->qkv, q_out_bytes + k_out_bytes, k_out_bytes);
            if (b >= 9u) ds4_gpu_core_mm_same_input(1);
            const bool qkv_ok = qv && kv && vv &&
                ds4_gpu_ergo_project_map(qv, mdl->map, mdl->size, q_off,
                                         (uint64_t)Hr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                         d, Hr * hd, b) &&
                ds4_gpu_ergo_project_map(kv, mdl->map, mdl->size, k_off,
                                         (uint64_t)HKr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                         d, HKr * hd, b) &&
                ds4_gpu_ergo_project_map(vv, mdl->map, mdl->size, v_off,
                                         (uint64_t)HKr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                         d, HKr * hd, b);
            if (b >= 9u) ds4_gpu_core_mm_same_input(0);
            ds4_gpu_tensor_free(qv);
            ds4_gpu_tensor_free(kv);
            ds4_gpu_tensor_free(vv);
            if (!qkv_ok) return false;
        }
    }
    if (!ds4_gpu_ergo_rows_map(&p, ws->q, g->kv[il], ws->qkv, mdl->map, mdl->size,
                               lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                               lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes,
                               NULL, rope_in))
        return false;
    p.op = DS4_ERGO_ATTN;
    p.used = 0u;
    p.rows = b * Hr;
    if (!ds4_gpu_ergo_rows_map(&p, ws->attn, g->kv[il], ws->q, NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL))
        return false;
    if (!cut) {
        return ds4_gpu_ergo_project_map(ws->branch, mdl->map, mdl->size, lw->attn_output->abs_offset,
                                        lw->attn_output->bytes, ws->attn, lw->attn_output->type,
                                        H * hd, d, b) != 0;
    }
    const bool big = b > 1u && !ergo_tp_batch_rows(g, b);
    ds4_gpu_tensor *part = big ? (bf16 ? ws->branch : tp_slot.out) : ergo_tp_partial(g, il, DS4_TP_GATE_ATTN, b);
    const ds4_ergo_tp_pack *pack = (const ds4_ergo_tp_pack *)e->tp.pack;
    const bool proj_ok = part && (pack && pack->attn_split && pack->attn_output[il]
        ? ds4_gpu_ergo_project_tensor(part, pack->attn_output[il], ws->attn,
                                      lw->attn_output->type, Hr * hd, d, b) != 0
        : ds4_gpu_ergo_project_slice_map(part, mdl->map, mdl->size, lw->attn_output->abs_offset,
                                         lw->attn_output->bytes, ws->attn, lw->attn_output->type,
                                         H * hd, h0 * hd, Hr * hd, d, d, 0u, b) != 0);
    if (!proj_ok) return false;
    if (big) return ergo_tp_big_kick(g, il, DS4_TP_GATE_ATTN, b, part, tp_slot, bf16, attn_seq_out);
    return ergo_tp_f32_gate(g, il, DS4_TP_GATE_ATTN, b, ws->branch);
}

static bool ergo_attn_stage_finish(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                   uint32_t il, uint32_t b, ds4_gpu_tensor *state_inout,
                                   ergo_tp_slot tp_slot, bool bf16, uint64_t attn_seq) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD;
    if (attn_seq && !ergo_tp_big_finish(g, attn_seq, b, ws->branch, tp_slot, bf16)) return false;
    return ergo_steer(g, ws->branch, il, b, true) &&
        ergo_rows_map_call(DS4_ERGO_MIX, b, d, state_inout, state_inout, ws->branch,
                           mdl, lw->post_attention_norm, lw->attn_residual, NULL, NULL, 0u, 0u);
}

static bool ergo_ffn_stage_compute_ex(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                      uint32_t il, uint32_t b, bool staged, ds4_gpu_tensor *state_in,
                                      ds4_gpu_tensor *shared_out, ergo_tp_slot tp_slot, bool bf16,
                                      bool allow_fast16, bool allow_grouped, bool batch_stats,
                                      uint64_t *ffn_seq_out, bool *ffn_dual_out) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD;
    const uint32_t exp_count = g->tp_world >= 2u ? g->tp_count : DS4_N_EXPERT;
    const uint32_t exp_first = g->tp_world >= 2u ? g->tp_first : 0u;
    *ffn_seq_out = 0u;
    *ffn_dual_out = false;
    if (!ergo_rows_map_call(DS4_ERGO_NORM, b, d, ws->norm, NULL, state_in,
                            mdl, lw->ffn_norm, NULL, NULL, NULL, 0u, 0u))
        return false;
    if (il < DS4_N_LEADING_DENSE) {
        if (g->tp_world >= 2u && g->tp_ffn) {
            const bool big = b > 1u && !ergo_tp_batch_rows(g, b);
            if (big) {
                ds4_gpu_tensor *part = bf16 ? ws->branch : tp_slot.out;
                if (!part || !ergo_shared_ffn_partial(g, ws, e, il, b, false, part)) return false;
                return ergo_tp_big_kick(g, il, DS4_TP_GATE_FFN, b, part, tp_slot, bf16, ffn_seq_out);
            }
            ds4_gpu_tensor *part = ergo_tp_partial(g, il, DS4_TP_GATE_FFN, b);
            const uint64_t half = (uint64_t)b * d * sizeof(float);
            ds4_gpu_tensor *part_lo = part ? ds4_gpu_tensor_view(part, 0, half) : NULL;
            const bool dual = b == 1u || ergo_tp_batch_rows(g, b);
            ds4_gpu_tensor *part_hi = (part && dual) ? ds4_gpu_tensor_view(part, half, half) : NULL;
            const bool ok = part_lo && (!dual || (part_hi && ds4_gpu_tensor_fill_f32(part_hi, 0.0f, (uint64_t)b * d))) &&
                ergo_shared_ffn_partial(g, ws, e, il, b, false, part_lo);
            ds4_gpu_tensor_free(part_lo);
            ds4_gpu_tensor_free(part_hi);
            return ok && ergo_tp_f32_gate_dual(g, il, DS4_TP_GATE_FFN, b, ws->branch, NULL);
        }
        return ergo_shared_ffn_into(ws, mdl, lw, b, DS4_N_FF_DENSE, false, ws->branch);
    }
    uint64_t maxmid = DS4_N_FF_DENSE;
    if (g_ds4_shape.n_ff_shared > maxmid) maxmid = g_ds4_shape.n_ff_shared;
    if (DS4_N_FF_EXP > maxmid) maxmid = DS4_N_FF_EXP;
    const uint32_t up_align = lw->ffn_up_exps->type == DS4_TENSOR_MXFP4 ? 32u : 256u;
    const uint32_t dn_align = lw->ffn_down_exps->type == DS4_TENSOR_MXFP4 ? 32u : 256u;
    const uint32_t fast_cap = allow_fast16 ? DS4_TP_BATCH_MAX_ROWS : 8u;
    const bool fast_cap_ok = !ws->streaming && b <= fast_cap && DS4_N_EXPERT <= 256u &&
        (uint64_t)b * DS4_N_EXPERT_USED * DS4_N_FF_EXP <= (uint64_t)ws->prefill_cap * maxmid &&
        (DS4_N_EMBD % up_align) == 0u && (DS4_N_FF_EXP % dn_align) == 0u &&
        (g->tp_world < 2u || exp_count > 0u);
    const char *grouped_env = getenv("DS4_ERGO_MOE_GROUPED_NAX");
    const uint32_t max_tiled_b = ds4_env_flag("DS4_ERGO_OPT", true) ? 8u : 7u;
    const bool prefer_tiled = !grouped_env && fast_cap_ok && b <= max_tiled_b &&
        (uint64_t)b * DS4_N_EXPERT_USED <= 256u &&
        (uint64_t)b * DS4_N_EXPERT_USED < (uint64_t)DS4_N_EXPERT * 3u &&
        ds4_env_flag("DS4_ERGO_MOE_TILED", true);
    const bool grouped_resident = allow_grouped && !prefer_tiled &&
        ergo_grouped_resident_layer_ok(g, ws, lw, b, exp_count, e, staged);
    const bool fast_resident = !grouped_resident && fast_cap_ok;
    if (grouped_resident) ds4_gpu_core_mm_same_input(1);
    if (!ds4_gpu_ergo_project_map(ws->scores, mdl->map, mdl->size, lw->ffn_gate_inp->abs_offset,
                                  lw->ffn_gate_inp->bytes, ws->norm, DS4_TENSOR_BF16,
                                  d, DS4_N_EXPERT, b)) {
        if (grouped_resident) ds4_gpu_core_mm_same_input(0);
        return false;
    }
    if (grouped_resident) {
        if (batch_stats) g_ergo_batch_grouped_layers++;
        if (staged && !ergo_staged_grouped_prepare(g, ws, e, il, exp_first, exp_count))
            return false;
        bool views = false;
        if (ws->streaming) {
            if (!ergo_staged_views_add(mdl, ws, lw, il, exp_first, exp_count)) return false;
            views = true;
        }
        const bool ok = ergo_moe_layer_resident_grouped_kick(g, ws, e, il, b, shared_out, tp_slot,
                                                             bf16, ffn_seq_out, ffn_dual_out);
        bool flushed = true;
        if (ok && staged) flushed = ds4_gpu_flush_commands() != 0;
        if (views) ergo_staged_views_remove(mdl, ws, lw, il, exp_first, exp_count);
        return ok && flushed;
    }
    if (fast_resident) {
        if (batch_stats) g_ergo_batch_fast_layers++;
        return ergo_moe_layer_resident_fast(g, ws, e, il, b, shared_out, tp_slot,
                                            bf16, ffn_seq_out, ffn_dual_out);
    }
    if (batch_stats) g_ergo_batch_fence_layers++;
    return ergo_fence(e) && ergo_moe_layer(g, ws, e, il, b, staged, shared_out, tp_slot,
                                           bf16, ffn_seq_out, ffn_dual_out);
}

static bool ergo_ffn_stage_compute(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                   uint32_t il, uint32_t b, bool staged, ds4_gpu_tensor *state_in,
                                   ds4_gpu_tensor *shared_out, ergo_tp_slot tp_slot, bool bf16,
                                   uint64_t *ffn_seq_out, bool *ffn_dual_out) {
    return ergo_ffn_stage_compute_ex(g, ws, e, il, b, staged, state_in, shared_out, tp_slot, bf16,
                                     false, true, false, ffn_seq_out, ffn_dual_out);
}

static bool ergo_ffn_tp_finish(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                               uint32_t il, uint32_t b, ds4_gpu_tensor *shared_in,
                               ergo_tp_slot tp_slot, bool bf16, uint64_t ffn_seq, bool ffn_dual) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD;
    if (!ffn_seq) return true;
    if (ffn_dual) {
        if (!ergo_tp_big_finish_dual(g, ffn_seq, b, ws->expert_y, ws->branch, tp_slot, bf16))
            return false;
        if (!ergo_rows_map_call(DS4_ERGO_NORM, b, d, shared_in, NULL, ws->branch,
                                mdl, lw->ffn_shexp_norm, NULL, NULL, NULL, 0u, 1u))
            return false;
        return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                                  NULL, NULL, NULL, shared_in, NULL, 2u, DS4_N_EXPERT_USED);
    }
    if (il < DS4_N_LEADING_DENSE) {
        return ergo_tp_big_finish(g, ffn_seq, b, ws->branch, tp_slot, bf16);
    }
    if (!ergo_tp_big_finish(g, ffn_seq, b, ws->expert_y, tp_slot, bf16)) return false;
    return ergo_rows_map_call(DS4_ERGO_SUM, b, d, ws->branch, NULL, ws->expert_y,
                              NULL, NULL, NULL, shared_in, NULL, 2u, DS4_N_EXPERT_USED);
}

static bool ergo_ffn_stage_finish(struct ds4_ergo_graph *g, ds4_ergo_workspace *ws, const ds4_engine *e,
                                  uint32_t il, uint32_t b, ds4_gpu_tensor *state_inout,
                                  ds4_gpu_tensor *shared_in, uint32_t df_row0,
                                  ergo_tp_slot tp_slot, bool bf16, uint64_t ffn_seq, bool ffn_dual) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const uint32_t d = DS4_N_EMBD;
    if (!ergo_ffn_tp_finish(g, ws, e, il, b, shared_in, tp_slot, bf16, ffn_seq, ffn_dual))
        return false;
    if (!ergo_steer(g, ws->branch, il, b, false) ||
        !ergo_rows_map_call(DS4_ERGO_MIX, b, d, state_inout, state_inout, ws->branch,
                            mdl, lw->post_ffw_norm, lw->ffn_residual, NULL, NULL, 0u, 0u))
        return false;
    if (g->df.dw && (g->tp_world < 2u || g->tp_rank == 0u)) {
        if (!ds4_dflash_draft_capture(&g->df, il, state_inout, 1u, df_row0, b))
            return false;
    }
    return true;
}

static bool ergo_read_token_embd(const ds4_model *mdl, uint64_t off, uint64_t bytes, void *target) {
    if (mdl && mdl->map != NULL && off <= mdl->size && bytes <= mdl->size - off) {
        memcpy(target, (const uint8_t *)mdl->map + off, (size_t)bytes);
        return true;
    }
    return ergo_read(mdl ? mdl->fd : -1, off, bytes, target);
}

static bool ergo_keep_flush_in_cb(struct ds4_ergo_graph *g) {
    if (!g || !g->df_keep_pending) return true;
    const uint32_t pos = g->df_keep_pos, rows = g->df_keep_rows;
    g->df_keep_pending = false;
    g->df_keep_pos = 0u;
    g->df_keep_rows = 0u;
    if (!g->df.dw || rows == 0u) return true;
    return ds4_dflash_draft_commit(&g->df, pos, 0u, rows);
}

static bool ergo_keep_flush_sync(struct ds4_ergo_graph *g) {
    if (!g || !g->df_keep_pending) return true;
    const bool active = ds4_gpu_commands_active() != 0;
    if (!active && !ds4_gpu_begin_commands()) return false;
    const bool ok = ergo_keep_flush_in_cb(g);
    if (!active) {
        if (ok) return ds4_gpu_end_commands() != 0;
        (void)ds4_gpu_synchronize();
        return false;
    }
    return ok;
}

static bool ergo_forward_ex(ds4_session *session, struct ds4_ergo_graph *g, const int *ids, uint32_t b,
                            uint32_t pos, uint32_t layer_start, uint32_t layer_end,
                            const float *input_hc, float *output_hc,
                            uint32_t total_tokens, float *logits_out, float *verify_logits,
                            int32_t *verify_argmax, bool *interrupted) {
    ds4_engine *e = session->engine;
    const ds4_model *mdl = &e->model;
    ds4_ergo_workspace *ws = g->ws;
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM;
    ergo_halves_views hv;
    memset(&hv, 0, sizeof(hv));
    uint64_t last_kicked_seq = 0u;

    if (input_hc) {
        if (!ds4_gpu_tensor_write(ws->state, 0, input_hc, (uint64_t)b * d * sizeof(float)))
            return false;
    } else {
        for (uint32_t i = 0; i < b; i++) {
            if ((uint32_t)ids[i] >= DS4_N_VOCAB) return false;
            if (!ergo_read_token_embd(mdl, e->weights.token_embd->abs_offset + (uint64_t)(uint32_t)ids[i] * d * 4u,
                                      (uint64_t)d * 4u, ws->emb_host + (size_t)i * d)) {
                if (ws->streaming) {
                    pthread_mutex_lock(&ws->io.lock);
                    ws->io.error = true;
                    pthread_mutex_unlock(&ws->io.lock);
                }
                return false;
            }
        }
        if (!ds4_gpu_tensor_write(ws->state, 0, ws->emb_host, (uint64_t)b * d * sizeof(float)))
            return false;
    }

    uint32_t *positions = xmalloc((size_t)b * sizeof(*positions));
    for (uint32_t t = 0; t < b; t++) positions[t] = pos + t;
    ergo_fill_rope(ws->emb_host, positions, b, hd);
    free(positions);
    if (!ds4_gpu_tensor_write(ws->rope, 0, ws->emb_host, (uint64_t)b * hd * sizeof(float)))
        return false;
    const bool wanted = ergo_tp_window_wanted(g, b, layer_start, layer_end);
    bool window = wanted && ergo_tp_window_begin(g, b, layer_start, layer_end);
    if (wanted && !window) return false;
    if (!ds4_gpu_begin_commands()) goto fail;
    if (g->df_keep_pending && !ergo_keep_flush_in_cb(g)) goto fail;

    const uint32_t exp_first = g->tp_world >= 2u ? g->tp_first : 0u;
    const uint32_t exp_count = g->tp_world >= 2u ? g->tp_count : DS4_N_EXPERT;
    const uint32_t first_moe = layer_start > DS4_N_LEADING_DENSE ? layer_start : DS4_N_LEADING_DENSE;
    uint32_t moe_layers = 0u;
    for (uint32_t il = layer_start; il <= layer_end; il++)
        if (il >= DS4_N_LEADING_DENSE) moe_layers++;

    const uint32_t power = e->power_percent;
    uint32_t displayed = pos;
    const bool bf16_gates = g->tp_world >= 2u && ergo_tp_big_gate_bf16(e);
    const bool use_halves = g->tp_world >= 2u && !window && !g->df_verify &&
        b >= ergo_tp_prefill_half_min() && ergo_tp_prefill_halves_on() &&
        ergo_halves_views_init(&hv, g, ws, b);
    const bool staged = !use_halves && ws->streaming && moe_layers > 0u && exp_count > 0u &&
        ds4_gpu_ssd_prefill_prefetch_enabled() &&
        getenv("DS4_SSD_PREFILL_FORCE_FAIL") == NULL &&
        (uint64_t)b * DS4_N_EXPERT_USED >= 8u * exp_count &&
        ws->nslots >= 2u * exp_count + DS4_N_EXPERT_USED &&
        ws->nslots < (uint64_t)moe_layers * exp_count &&
        ergo_banks_init(ws, exp_count);
    if (staged) {
        ws->staged_layer = UINT32_MAX;
        if (ergo_ssd_prefill_overlap_enabled() && first_moe <= layer_end &&
            !ergo_stage_layer(ws, &e->weights.layer[first_moe], first_moe, exp_first, exp_count))
            goto fail;
    }

    if (g->tp_world >= 2u && b > 1u && !ergo_tp_batch_rows(g, b) && !g->tp_prefill_logged) {
        g->tp_prefill_logged = true;
        if (use_halves) {
            fprintf(stderr, "ds4-tp: rank %u Ergo prefill big gates (%u rows): %s, halves(%u+%u)\n",
                    g->tp_rank, b, bf16_gates ? "bf16" : "f32", hv.rows[0], hv.rows[1]);
        } else {
            fprintf(stderr, "ds4-tp: rank %u Ergo prefill big gates (%u rows): %s, whole\n",
                    g->tp_rank, b, bf16_gates ? "bf16" : "f32");
        }
    }

    if (use_halves) {
        uint64_t ffn_seq[2] = { 0u, 0u };
        bool ffn_dual[2] = { false, false };
        for (uint32_t il = layer_start; il <= layer_end; il++) {
            const double started = power < 100u ? now_sec() : 0.0;
            uint64_t attn_seq[2] = { 0u, 0u };
            for (int h = 0; h < 2; h++) {
                if (ffn_seq[h]) {
                    if (!ergo_ffn_stage_finish(g, ws, e, il - 1u, hv.rows[h], hv.state[h], hv.shared[h],
                                               g->df.capture_row + hv.row0[h], hv.slot[h], bf16_gates,
                                               ffn_seq[h], ffn_dual[h]))
                        goto fail;
                    ffn_seq[h] = 0u;
                    ffn_dual[h] = false;
                }
                if (!ergo_attn_stage_compute(g, ws, e, il, hv.rows[h], pos + hv.row0[h],
                                             hv.state[h], hv.rope[h], hv.slot[h], bf16_gates,
                                             &attn_seq[h]))
                    goto fail;
                if (attn_seq[h] > last_kicked_seq) last_kicked_seq = attn_seq[h];
                if (!attn_seq[h]) {
                    if (!ergo_attn_stage_finish(g, ws, e, il, hv.rows[h], hv.state[h],
                                                hv.slot[h], bf16_gates, 0u))
                        goto fail;
                } else if (h == 0 && !ffn_seq[1]) {
                    if (!ds4_gpu_flush_commands()) goto fail;
                }
            }
            for (int h = 0; h < 2; h++) {
                if (attn_seq[h]) {
                    if (!ergo_attn_stage_finish(g, ws, e, il, hv.rows[h], hv.state[h],
                                                hv.slot[h], bf16_gates, attn_seq[h]))
                        goto fail;
                }
                if (!ergo_ffn_stage_compute(g, ws, e, il, hv.rows[h], false, hv.state[h], hv.shared[h],
                                            hv.slot[h], bf16_gates, &ffn_seq[h], &ffn_dual[h]))
                    goto fail;
                if (ffn_seq[h] > last_kicked_seq) last_kicked_seq = ffn_seq[h];
                if (!ffn_seq[h]) {
                    if (!ergo_ffn_stage_finish(g, ws, e, il, hv.rows[h], hv.state[h], hv.shared[h],
                                               g->df.capture_row + hv.row0[h], hv.slot[h], bf16_gates,
                                               0u, false))
                        goto fail;
                } else if (h == 0 && !attn_seq[1]) {
                    if (!ds4_gpu_flush_commands()) goto fail;
                }
            }
            if (power < 100u) {
                if (!ergo_fence(e)) goto fail;
                power_sleep(now_sec() - started, power);
                if (!ds4_gpu_begin_commands()) goto fail;
            }
            if (b > 1u && session->display_progress && il < layer_end && total_tokens > 0u) {
                const uint32_t layers_done = il - layer_start + 1u;
                const uint32_t layers_span = layer_end - layer_start + 1u;
                const uint32_t current = pos + (uint32_t)((uint64_t)b * layers_done / layers_span);
                if (current > displayed) {
                    session->display_progress(session->display_progress_ud, "prefill_display",
                                              (int)current, (int)total_tokens);
                    displayed = current;
                }
            }
        }
        for (int h = 0; h < 2; h++) {
            if (ffn_seq[h]) {
                if (!ergo_ffn_stage_finish(g, ws, e, layer_end, hv.rows[h], hv.state[h], hv.shared[h],
                                           g->df.capture_row + hv.row0[h], hv.slot[h], bf16_gates,
                                           ffn_seq[h], ffn_dual[h]))
                    goto fail;
                ffn_seq[h] = 0u;
                ffn_dual[h] = false;
            }
        }
        ergo_halves_views_free(&hv);
    } else {
        const ergo_tp_slot whole_slot = { g->tp_bounce_out, g->tp_bounce_in };
        for (uint32_t il = layer_start; il <= layer_end; il++) {
            if (!window && g->tp_world < 2u && ds4_session_cancelled(session)) {
                if (interrupted) *interrupted = true;
                goto fail;
            }
            const double started = power < 100u ? now_sec() : 0.0;
            uint64_t attn_seq = 0u, ffn_seq = 0u;
            bool ffn_dual = false;
            if (!ergo_attn_stage_compute(g, ws, e, il, b, pos, ws->state, ws->rope,
                                         whole_slot, bf16_gates, &attn_seq))
                goto fail;
            if (attn_seq > last_kicked_seq) last_kicked_seq = attn_seq;
            if (!ergo_attn_stage_finish(g, ws, e, il, b, ws->state, whole_slot, bf16_gates, attn_seq) ||
                !ergo_ffn_stage_compute(g, ws, e, il, b, staged, ws->state, ws->shared, whole_slot,
                                        bf16_gates, &ffn_seq, &ffn_dual))
                goto fail;
            if (ffn_seq > last_kicked_seq) last_kicked_seq = ffn_seq;
            if (!ergo_ffn_stage_finish(g, ws, e, il, b, ws->state, ws->shared, g->df.capture_row,
                                       whole_slot, bf16_gates, ffn_seq, ffn_dual))
                goto fail;
            if (!ws->streaming && g->tp_world < 2u && !window && power >= 100u && b <= 16u &&
                il < layer_end &&
                (il == layer_start + 3u || ((il - layer_start + 1u) % 16u == 0u))) {
                if (!ds4_gpu_commit_point()) goto fail;
            }
            if (power < 100u) {
                if (!ergo_fence(e)) goto fail;
                power_sleep(now_sec() - started, power);
                if (!ds4_gpu_begin_commands()) goto fail;
            }
            if (b > 1u && session->display_progress && il < layer_end && total_tokens > 0u) {
                const uint32_t layers_done = il - layer_start + 1u;
                const uint32_t layers_span = layer_end - layer_start + 1u;
                const uint32_t current = pos + (uint32_t)((uint64_t)b * layers_done / layers_span);
                if (current > displayed) {
                    session->display_progress(session->display_progress_ud, "prefill_display",
                                              (int)current, (int)total_tokens);
                    displayed = current;
                }
            }
        }
    }

    const bool skip_draft_commit = total_tokens > 0u && g->df.ring_cap > 0u &&
        pos + b + g->df.ring_cap <= total_tokens;
    if (g->df.dw && g->tp_rank == 0u && !g->df_verify && !g->df.defer_commit &&
        layer_start == 0u && layer_end + 1u == DS4_N_LAYER && !skip_draft_commit) {
        if (!ds4_dflash_draft_commit(&g->df, pos, 0u, b)) goto fail;
    }

    if (output_hc) {
        if (!ergo_fence(e)) goto fail;
        if (window) {
            window = false;
            if (!ergo_tp_window_end()) goto fail;
        }
        if (!ds4_gpu_tensor_read(ws->state, 0, output_hc, (uint64_t)b * d * sizeof(float)))
            goto fail;
        if (verify_logits) {
            if (!g->win_logits || b > g->win_rows || !ds4_gpu_begin_commands() ||
                !ergo_rows_map_call(DS4_ERGO_NORM, b, d, ws->norm, NULL, ws->state,
                                    mdl, e->weights.output_norm, NULL, NULL, NULL, 0u, 0u) ||
                !ds4_gpu_ergo_project_map(g->win_logits, mdl->map, mdl->size,
                                          e->weights.output->abs_offset, e->weights.output->bytes,
                                          ws->norm, DS4_TENSOR_BF16, d, DS4_N_VOCAB, b) ||
                !ergo_fence(e) ||
                !ds4_gpu_tensor_read(g->win_logits, 0, verify_logits,
                                     (uint64_t)b * DS4_N_VOCAB * sizeof(float)))
                goto fail;
            return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);
        }
        if (logits_out) {
            if (!ds4_gpu_begin_commands()) goto fail;
            ds4_gpu_tensor *last = ds4_gpu_tensor_view(ws->state, (uint64_t)(b - 1u) * d * 4u, (uint64_t)d * 4u);
            const bool ok = last && ergo_output_head_rows(g, ws, e, last, logits_out);
            ds4_gpu_tensor_free(last);
            if (!ok) goto fail;
        }
        return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);
    }
    if (verify_argmax) {
        ds4_gpu_tensor *arg_view = ds4_gpu_tensor_bytes(ws->branch) >= (uint64_t)b * sizeof(int32_t)
            ? ds4_gpu_tensor_view(ws->branch, 0, (uint64_t)b * sizeof(int32_t)) : NULL;
        const bool ok = arg_view && g->win_logits && b <= g->win_rows &&
            ergo_rows_map_call(DS4_ERGO_NORM, b, d, ws->norm, NULL, ws->state,
                               mdl, e->weights.output_norm, NULL, NULL, NULL, 0u, 0u) &&
            ds4_gpu_ergo_project_map(g->win_logits, mdl->map, mdl->size,
                                     e->weights.output->abs_offset, e->weights.output->bytes,
                                     ws->norm, DS4_TENSOR_BF16, d, DS4_N_VOCAB, b) &&
            ds4_gpu_core_argmax_rows_tensor(arg_view, g->win_logits, DS4_N_VOCAB, b) &&
            ergo_fence(e);
        if (!ok) {
            ds4_gpu_tensor_free(arg_view);
            goto fail;
        }
        if (window) {
            window = false;
            if (!ergo_tp_window_end()) {
                ds4_gpu_tensor_free(arg_view);
                goto fail;
            }
        }
        const bool read_ok = ds4_gpu_tensor_read(arg_view, 0, verify_argmax,
                                                 (uint64_t)b * sizeof(int32_t)) != 0;
        ds4_gpu_tensor_free(arg_view);
        if (!read_ok) goto fail;
        g->win_logits_ready = true;
        return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);
    }
    if (verify_logits) {
        g->win_logits_ready = false;
        if (!g->win_logits || b > g->win_rows ||
            !ergo_rows_map_call(DS4_ERGO_NORM, b, d, ws->norm, NULL, ws->state,
                                mdl, e->weights.output_norm, NULL, NULL, NULL, 0u, 0u) ||
            !ds4_gpu_ergo_project_map(g->win_logits, mdl->map, mdl->size,
                                      e->weights.output->abs_offset, e->weights.output->bytes,
                                      ws->norm, DS4_TENSOR_BF16, d, DS4_N_VOCAB, b) ||
            !ergo_fence(e))
            goto fail;
        if (window) {
            window = false;
            if (!ergo_tp_window_end()) goto fail;
        }
        if (!ds4_gpu_tensor_read(g->win_logits, 0, verify_logits,
                                 (uint64_t)b * DS4_N_VOCAB * sizeof(float)))
            goto fail;
        return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);
    }
    if (logits_out) {
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(ws->state, (uint64_t)(b - 1u) * d * 4u, (uint64_t)d * 4u);
        const bool ok = last && ergo_output_head_rows(g, ws, e, last, logits_out);
        ds4_gpu_tensor_free(last);
        if (!ok) goto fail;
        if (window) {
            window = false;
            if (!ergo_tp_window_end()) goto fail;
        }
        return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);
    }
    if (!ergo_fence(e)) goto fail;
    if (window) {
        window = false;
        if (!ergo_tp_window_end()) goto fail;
    }
    return ergo_finish_staged_forward(ws, pos, b, total_tokens, staged);

fail:
    if (last_kicked_seq && (ds4_gpu_commands_active() || ds4_gpu_begin_commands()))
        (void)ds4_gpu_tp_big_gate_wait_seq(last_kicked_seq);
    if (ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
    (void)ds4_gpu_synchronize();
    ergo_halves_views_free(&hv);
    if (window) (void)ergo_tp_window_end();
    return false;
}

static bool ergo_forward(ds4_session *session, struct ds4_ergo_graph *g, const int *ids, uint32_t b,
                         uint32_t pos, uint32_t layer_start, uint32_t layer_end,
                         const float *input_hc, float *output_hc,
                         uint32_t total_tokens, float *logits_out, float *verify_logits,
                         bool *interrupted) {
    return ergo_forward_ex(session, g, ids, b, pos, layer_start, layer_end, input_hc, output_hc,
                           total_tokens, logits_out, verify_logits, NULL, interrupted);
}

static void ergo_recover_after_error(struct ds4_ergo_graph *g, bool interrupted, bool *reads_ok_out) {
    (void)ds4_gpu_end_commands();
    const bool gpu_ok = ds4_gpu_synchronize() != 0;
    bool reads_ok = true;
    if (g->ws->streaming) {
        reads_ok = ergo_wait_reads(&g->ws->io, g->ws->io.end, NULL);
        if (gpu_ok && !reads_ok) {
            for (uint32_t j = 0; j < g->ws->nslots; j++) {
                ergo_slot *slot = &g->ws->io.slots[j];
                if (j < g->ws->main_cap && slot->key >= 0 &&
                    g->ws->directory[slot->key] == (int)j)
                    g->ws->directory[slot->key] = -1;
                slot->key = -1;
                slot->age = 0;
            }
            pthread_mutex_lock(&g->ws->io.lock);
            g->ws->io.error = false;
            pthread_mutex_unlock(&g->ws->io.lock);
        }
    }
    if (reads_ok_out) *reads_ok_out = reads_ok;
    if (!gpu_ok || (reads_ok && !interrupted)) g->failed = true;
}

static bool ergo_engine_dspark_on(const ds4_engine *e) {
    return e && (e->dspark || e->dflash) && e->support_kind == DS4_SUPPORT_DFLASH &&
           e->dflash_weights.ready && e->dflash_weights.is_dspark && e->backend == DS4_BACKEND_METAL;
}

static bool ergo_streaming_drafter_weights_here(const ds4_engine *e) {
    return !e->tp.planned_worker && e->distributed.role != DS4_DISTRIBUTED_WORKER;
}

static bool ergo_engine_attaches_dspark(const ds4_engine *e) {
    if (!ergo_engine_dspark_on(e)) return false;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE) return e->distributed.layers.set;
    if (e->tp.active) return e->tp.rank == 0;
    return !e->tp.planned_worker;
}

static bool ergo_engine_drafts(const ds4_engine *e) {
    return ergo_engine_attaches_dspark(e) && e->distributed.role != DS4_DISTRIBUTED_WORKER &&
           (!e->tp.active || e->tp.rank == 0);
}

static uint32_t ergo_dspark_ring_cap(const ds4_dflash_weights *dw, uint32_t ctx) {
    const uint32_t win = dw->window ? dw->window : 4096u;
    return ctx < win ? ctx : win;
}

static uint32_t ergo_win_rows(uint32_t prefill_cap) {
    return prefill_cap < DS4_SPEC_WINDOW_CHUNK ? prefill_cap : DS4_SPEC_WINDOW_CHUNK;
}

static uint64_t ergo_dspark_session_bytes(const ds4_engine *e, uint32_t ctx, uint32_t cap,
                                          uint32_t ls, uint32_t le) {
    if (!ergo_engine_attaches_dspark(e)) return 0;
    const ds4_dflash_weights *dw = &e->dflash_weights;
    const uint32_t rows = ergo_win_rows(cap);
    if (e->distributed.role == DS4_DISTRIBUTED_WORKER) {
        uint64_t bytes = ds4_dflash_capture_slice_bytes(dw, cap, ls, le);
        if (e->distributed.layers.has_output && rows >= 2u)
            bytes += (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
        return bytes;
    }
    const uint32_t ring = ergo_dspark_ring_cap(dw, ctx);
    uint64_t bytes = ds4_dflash_draft_bytes_ring(dw, cap, ring) + (uint64_t)DS4_N_EMBD * sizeof(float);
    if (e->distributed.role == DS4_DISTRIBUTED_NONE && rows >= 2u)
        bytes += 2ull * rows * DS4_N_VOCAB * sizeof(float);
    else if (e->distributed.layers.has_output && rows >= 2u)
        bytes += (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
    return bytes;
}

static bool ergo_dspark_attach(struct ds4_ergo_graph *g, ds4_engine *e) {
    const ds4_dflash_weights *dw = &e->dflash_weights;
    const uint32_t rows = ergo_win_rows(g->prefill_cap);
    if (e->distributed.role == DS4_DISTRIBUTED_WORKER) {
        if (!ds4_dflash_capture_attach(&g->df, dw, g->prefill_cap, g->layer_start, g->layer_end))
            return false;
        g->win_rows = rows;
        g->allocation_bytes += (uint64_t)g->df.feat_cap * g->df.feat_width * sizeof(float);
        if (e->distributed.layers.has_output && rows >= 2u) {
            const uint64_t lb = (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
            g->win_logits = ds4_gpu_tensor_alloc(lb);
            if (!g->win_logits) {
                ds4_dflash_draft_free(&g->df);
                return false;
            }
            g->allocation_bytes += lb;
        }
        return true;
    }
    const uint32_t ring = ergo_dspark_ring_cap(dw, g->ctx);
    const char *failed = "draft buffers";
    uint64_t failed_bytes = 0;
    bool ok = true;
    if ((e->distributed.role == DS4_DISTRIBUTED_NONE || e->distributed.layers.has_output) && rows >= 2u) {
        const uint64_t lb = (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
        const bool need_host = e->distributed.role == DS4_DISTRIBUTED_NONE;
        failed = "verify logits";
        failed_bytes = need_host ? 2u * lb : lb;
        g->win_logits = ds4_gpu_tensor_alloc(lb);
        if (need_host) g->win_host = calloc((size_t)rows * DS4_N_VOCAB, sizeof(float));
        ok = g->win_logits != NULL && (!need_host || g->win_host != NULL);
    }
    if (ok) {
        failed = "mask embedding";
        failed_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
        g->mask_emb = malloc((size_t)failed_bytes);
        ok = g->mask_emb != NULL && e->weights.token_embd != NULL &&
             ergo_read_token_embd(&e->model,
                                  e->weights.token_embd->abs_offset + (uint64_t)dw->mask_token * DS4_N_EMBD * 4u,
                                  (uint64_t)DS4_N_EMBD * 4u, g->mask_emb);
    }
    if (ok) {
        ok = ds4_dflash_draft_attach_ring(&g->df, dw, &e->mtp_model, g->prefill_cap, ring,
                                          g->layer_start, g->layer_end, &failed, &failed_bytes);
    }
    if (!ok) {
        fprintf(stderr, "ds4: DSpark: this Ergo session decodes without the drafter: its %s (%.1f MiB) "
                        "could not be allocated\n", failed ? failed : "buffers", (double)failed_bytes / 1048576.0);
        ds4_gpu_tensor_free(g->win_logits);
        free(g->win_host);
        free(g->mask_emb);
        g->win_logits = NULL;
        g->win_host = NULL;
        g->mask_emb = NULL;
        return false;
    }
    g->win_rows = rows;
    g->allocation_bytes += ergo_dspark_session_bytes(e, g->ctx, g->prefill_cap, g->layer_start, g->layer_end);
    return true;
}

static void ergo_discard_draft_context(ds4_session *s) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (g) {
        g->df_keep_pending = false;
        g->df_keep_pos = 0u;
        g->df_keep_rows = 0u;
        g->win_logits_ready = false;
    }
    if (g && g->df.dw) {
        g->df.ctx_start = 0u;
        g->df.ctx_end = 0u;
        g->df.held = 0u;
        g->df.capture_row = 0u;
    }
    if (s) {
        s->spec_window.n = 0u;
        ds4_spec_window_shadow_drop(&s->spec_window);
    }
}

static int ergo_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    uint32_t layer_start = 0u, layer_end = DS4_N_LAYER - 1u;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) {
        if (!ds4_engine_layer_slice(e, DS4_N_LAYER, &layer_start, &layer_end, NULL, 0)) {
            free(s);
            return 1;
        }
    } else if (e->weights.bound_layer_end >= e->weights.bound_layer_start &&
               e->weights.bound_layer_end < DS4_N_LAYER) {
        layer_start = e->weights.bound_layer_start;
        layer_end = e->weights.bound_layer_end;
    }
    const uint32_t ctx = ctx_size > 0 ? (uint32_t)ctx_size : 1u;
    const uint32_t cap = ergo_prefill_cap_for(ctx, e->prefill_chunk);

    const bool tp_on = e->tp.active && e->tp.ctx != NULL;
    const uint32_t tp_world = tp_on ? ds4_tp_world(e->tp.ctx) : 0u;
    const uint32_t tp_rank = tp_on ? (uint32_t)e->tp.rank : 0u;
    uint32_t kv0 = 0u, nkv = DS4_N_HEAD_KV;
    uint32_t dense_c0 = 0u, dense_nc = DS4_N_FF_DENSE;
    uint32_t shared_c0 = 0u, shared_nc = g_ds4_shape.n_ff_shared;
    const bool tp_attn = tp_on && g_ergo_tp_attn_split && tp_world >= 2u && tp_world <= DS4_N_HEAD_KV;
    const bool tp_ffn = tp_on && g_ergo_tp_ffn_split && tp_world >= 2u &&
        DS4_N_FF_DENSE >= tp_world && g_ds4_shape.n_ff_shared >= tp_world;
    if (tp_attn) ds4_tp_dense_split_by_shares(tp_rank, tp_world, DS4_N_HEAD_KV, 1u, &kv0, &nkv);
    if (tp_ffn) {
        ds4_tp_dense_split_by_shares(tp_rank, tp_world, DS4_N_FF_DENSE,
                                     ergo_tp_ffn_align(DS4_N_FF_DENSE, tp_world), &dense_c0, &dense_nc);
        ds4_tp_dense_split_by_shares(tp_rank, tp_world, g_ds4_shape.n_ff_shared,
                                     ergo_tp_ffn_align(g_ds4_shape.n_ff_shared, tp_world), &shared_c0, &shared_nc);
    }
    const bool leader_whole = tp_on && tp_rank == 0u && ds4_tp_decode_leader() && !tp_ffn;
    const bool cache_whole = !tp_attn || leader_whole;
    const uint32_t kv_alloc_heads = cache_whole ? DS4_N_HEAD_KV : nkv;

    struct ds4_ergo_graph *g = calloc(1, sizeof(*g));
    if (!g) { free(s); return 1; }
    g->ctx = ctx;
    g->prefill_cap = cap;
    g->ring_cap = ergo_layer_kv_cap(0u, ctx, cap);
    g->layer_start = layer_start;
    g->layer_end = layer_end;
    g->valid = true;
    g->cache_whole = cache_whole;

    const bool share = ergo_engine_shares_workspace(e);
    ds4_ergo_workspace *held = e->session_workspace;
    char why[128] = "";
    if (held) snprintf(why, sizeof(why), "holds %u rows where this session needs %u", held->prefill_cap, cap);
    ds4_ergo_workspace *borrowed = share && held
        ? ds4_engine_session_workspace_lend(e, held->prefill_cap >= cap, "Ergo", why)
        : NULL;

    uint32_t exp_first = 0u, exp_count = DS4_N_EXPERT;
    if (tp_on) ds4_tp_expert_range(tp_rank, tp_world, DS4_N_EXPERT, &exp_first, &exp_count);

    uint64_t kv_bytes = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const uint64_t bytes = 2ull * kv_alloc_heads * DS4_N_HEAD_DIM *
            ergo_layer_kv_cap(il, ctx, cap) * sizeof(uint16_t);
        g->kv[il] = ds4_gpu_tensor_alloc(bytes);
        if (!g->kv[il]) {
            ergo_graph_free(g);
            free(s);
            return 1;
        }
        kv_bytes += bytes;
    }
    g->head = ds4_gpu_tensor_alloc((uint64_t)DS4_N_VOCAB * sizeof(float));
    if (!g->head) {
        ergo_graph_free(g);
        free(s);
        return 1;
    }
    g->allocation_bytes = kv_bytes + (uint64_t)DS4_N_VOCAB * sizeof(float);

    if (borrowed) {
        g->ws = borrowed;
        g->owns_ws = false;
    } else {
        g->ws = ergo_workspace_alloc(e, cap, layer_start, layer_end, exp_first, exp_count,
                                     g->allocation_bytes + ergo_shared_scratch_bytes(cap));
        if (!g->ws) {
            ergo_graph_free(g);
            free(s);
            return 1;
        }
        g->owns_ws = true;
        g->allocation_bytes += g->ws->scratch_bytes;
    }

    if (tp_on) {
        g->tp_world = tp_world;
        g->tp_rank = tp_rank;
        g->tp_first = exp_first;
        g->tp_count = exp_count;
        g->tp_attn = tp_attn;
        g->tp_ffn = tp_ffn;
        g->tp_kv0 = kv0;
        g->tp_nkv = nkv;
        g->tp_dense_c0 = dense_c0;
        g->tp_dense_nc = dense_nc;
        g->tp_shared_c0 = shared_c0;
        g->tp_shared_nc = shared_nc;
        g->tp_vocab_v0 = e->tp.vocab_first[tp_rank];
        g->tp_vocab_nv = e->tp.vocab_count[tp_rank];
        g->tp_out = e->tp.out_views;
        g->tp_in = e->tp.in_views;
        g->tp_batch_out = e->tp.batch_out_views;
        g->tp_batch_in = e->tp.batch_in_views;
        const uint64_t bounce_bytes = (tp_ffn ? 2ull : 1ull) * (uint64_t)cap * DS4_N_EMBD * sizeof(float);
        const uint64_t bounce_in_bytes = tp_world > 2u ? (uint64_t)(tp_world - 1u) * bounce_bytes : bounce_bytes;
        const uint64_t vocab_bytes = (g_ergo_tp_vocab_split && g->tp_vocab_nv > 0u)
            ? (uint64_t)g->tp_vocab_nv * sizeof(float) : 0u;
        g->tp_bounce_out = ds4_gpu_tensor_alloc(bounce_bytes);
        g->tp_bounce_in = ds4_gpu_tensor_alloc(bounce_in_bytes);
        if (vocab_bytes > 0u)
            g->tp_vocab_logits = ds4_gpu_tensor_alloc(vocab_bytes);
        if (!g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in ||
            (vocab_bytes > 0u && !g->tp_vocab_logits)) {
            ergo_graph_free(g);
            free(s);
            return 1;
        }
        g->allocation_bytes += bounce_bytes + bounce_in_bytes + vocab_bytes;
    }

    if (ds4_steering_load(&g->steer, e, "Ergo")) {
        ergo_graph_free(g);
        free(s);
        return 1;
    }

    if (ergo_engine_attaches_dspark(e)) (void)ergo_dspark_attach(g, e);

    if (share && !e->session_workspace && g->owns_ws) {
        e->session_workspace = g->ws;
        g_ergo_shared_bytes = g->ws->scratch_bytes;
        g->allocation_bytes -= g->ws->scratch_bytes;
        g->owns_ws = false;
    }
    if (!g->owns_ws) e->session_workspace_users++;

    s->ergo_graph = g;
    s->prefill_cap = g->prefill_cap;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    g_ergo_session_bytes += g->allocation_bytes;
    g_ergo_sessions++;
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static void ergo_family_release(ds4_session *s) {
    if (!s || !s->ergo_graph) return;
    if (s->spec_window.cycles || s->spec_window.plain)
        ds4_spec_window_print(&s->spec_window, "Ergo");
    struct ds4_ergo_graph *g = s->ergo_graph;
    g_ergo_session_bytes -= g->allocation_bytes;
    g_ergo_sessions--;
    if (!g->owns_ws) ds4_engine_session_workspace_leave(s->engine);
    ergo_graph_free(g);
    s->ergo_graph = NULL;
}

static int ergo_extend_tokens(ds4_session *s, const int *ids, uint32_t count, bool prefill,
                              char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !count || count > (uint32_t)(s->ctx_size - s->checkpoint.len) || g->failed) {
        if (errlen) snprintf(err, errlen, "Ergo session is unavailable or prompt exceeds context");
        return 1;
    }
    for (uint32_t j = 0; j < count; j++) {
        if ((uint32_t)ids[j] >= DS4_N_VOCAB) {
            if (errlen) snprintf(err, errlen, "invalid Ergo token ID");
            return 1;
        }
    }
    const uint32_t target = (uint32_t)s->checkpoint.len + count;
    if (prefill && count > 1u && s->display_progress)
        s->display_progress(s->display_progress_ud, "prefill_display", s->checkpoint.len, (int)target);
    uint32_t at = 0u;
    while (at < count) {
        if ((prefill || g->tp_world < 2u) && ds4_session_cancelled(s)) {
            if (errlen) snprintf(err, errlen, "interrupted");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        uint32_t b = count - at;
        if (b > g->prefill_cap) b = g->prefill_cap;
        const bool last = at + b == count;
        const bool worker_skip_head = g->tp_world >= 2u && g->tp_rank != 0u &&
            !g->tp_vocab_slice && (g_ergo_tp_vocab_split
                ? !ds4_env_flag("DS4_TP_WORKER_HEAD", false)
                : !ds4_engine_tp_head_read(s->engine));
        const bool want_logits = !worker_skip_head && (last || s->progress != NULL);
        const uint32_t pos0 = (uint32_t)s->checkpoint.len;
        const uint32_t forward_total = prefill ? target : 0u;
        ds4_helper_carried c;
        const bool carried = ds4_session_helper_take_carried(s, pos0, b, g->layer_start, g->layer_end, false, &c);
        bool interrupted = false;
        bool ok = false;
        if (carried) {
            ok = g_ds4_family->stage.import_lower(s, c.first, pos0, b, c.lower, err, errlen) == 0 &&
                 ergo_forward(s, g, ids + at, b, pos0, c.first, g->layer_end, c.rows, NULL,
                              forward_total, want_logits ? s->logits : NULL, NULL, &interrupted);
        } else {
            ok = ergo_forward(s, g, ids + at, b, pos0, g->layer_start, g->layer_end, NULL, NULL,
                              forward_total, want_logits ? s->logits : NULL, NULL, &interrupted);
        }
        if (!ok) {
            bool reads_ok = true;
            ergo_recover_after_error(g, interrupted, &reads_ok);
            s->checkpoint_valid = false;
            if (interrupted && !g->failed) {
                if (errlen) snprintf(err, errlen, "interrupted");
                return DS4_SESSION_SYNC_INTERRUPTED;
            }
            if (errlen) snprintf(err, errlen, reads_ok ? "Ergo GPU execution failed" : "Ergo SSD read failed");
            return 1;
        }
        for (uint32_t j = 0; j < b; j++) token_vec_push(&s->checkpoint, ids[at + j]);
        g->pos = (uint32_t)s->checkpoint.len;
        g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
        if (!g->tp_attn || g->cache_whole) g->full_pos = g->pos;
        g->valid = true;
        s->checkpoint_valid = last || want_logits;
        s->logits_behind = !want_logits && !worker_skip_head;
        if (want_logits && !g->tp_vocab_slice) ds4_session_discard_deferred_logits(s);
        at += b;
        if (prefill && count > 1u && s->progress) s->progress(s->progress_ud, "prefill_chunk", s->checkpoint.len, (int)target);
    }
    return 0;
}

static int ergo_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    (void)probe_mtp;
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || g->failed) {
        if (errlen) snprintf(err, errlen, "Ergo graph is unavailable");
        return 1;
    }
    if (!s->checkpoint_valid && s->checkpoint.len > 0) {
        ds4_tokens prev = s->checkpoint;
        memset(&s->checkpoint, 0, sizeof(s->checkpoint));
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        ergo_discard_draft_context(s);
        const int rc = ergo_extend_tokens(s, prev.v, (uint32_t)prev.len, false, err, errlen);
        if (rc != 0) {
            ds4_tokens_free(&s->checkpoint);
            s->checkpoint = prev;
            s->checkpoint_valid = false;
            return rc;
        }
        ds4_tokens_free(&prev);
    }
    if (g->pos != (uint32_t)s->checkpoint.len) {
        if (errlen) snprintf(err, errlen, "Ergo decode position mismatch");
        return 1;
    }
    return ergo_extend_tokens(s, &token, 1u, false, err, errlen);
}

static int ergo_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    if (ds4_session_is_cpu(s)) {
        if (errlen) snprintf(err, errlen, "Ergo sessions require Metal");
        return 1;
    }
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || g->failed) {
        if (errlen) snprintf(err, errlen, "Ergo graph is not initialized");
        return 1;
    }
    if (!prompt || prompt->len < 1 || prompt->len > s->ctx_size) {
        if (errlen) snprintf(err, errlen, "Ergo prompt exceeds context or is empty");
        return 1;
    }
    if (!s->checkpoint_valid || !g->valid || g->pos != (uint32_t)s->checkpoint.len ||
        !ds4_tokens_starts_with(prompt, &s->checkpoint) ||
        (s->logits_behind && prompt->len == s->checkpoint.len)) {
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        g->valid = true;
        ergo_discard_draft_context(s);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        s->logits_behind = false;
        ds4_session_discard_deferred_logits(s);
    }
    s->sync_start = s->checkpoint.len;
    if (s->checkpoint.len == prompt->len) return 0;
    return ergo_extend_tokens(s, prompt->v + s->checkpoint.len,
                              (uint32_t)(prompt->len - s->checkpoint.len), true, err, errlen);
}

static int ergo_family_prefill_frontier(ds4_session *s, int start, int end) {
    const struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !g->prefill_cap || start < 0 || end - start <= (int)g->prefill_cap) return 0;
    const int cap = (int)g->prefill_cap;
    return start + (end - start - 1) / cap * cap;
}

static int ergo_family_cold_store_len(ds4_session *s, int prompt_len, int store_len) {
    const struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !g->prefill_cap || store_len <= 0 || store_len >= prompt_len) return 0;
    const int cap = (int)g->prefill_cap;
    return store_len / cap * cap;
}

static bool ergo_family_can_rewind_to(const ds4_session *s, int pos) {
    const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || !g->valid || g->failed || pos <= 0 || g->pos != (uint32_t)s->checkpoint.len)
        return false;
    return ergo_ring_rewind_allowed(g->pos, g->ring_min_pos, DS4_N_SWA, (uint32_t)pos);
}

static bool ergo_family_rewind_state(ds4_session *s, int pos) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || !g->valid || g->failed || pos < 0 || (uint32_t)pos > g->pos) return false;
    if (pos == 0) {
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        ergo_discard_draft_context(s);
        s->logits_behind = false;
        return true;
    }
    if (!ergo_ring_rewind_allowed(g->pos, g->ring_min_pos, DS4_N_SWA, (uint32_t)pos)) return false;
    if (g->df_keep_pending && !ergo_keep_flush_sync(g)) return false;
    g->pos = (uint32_t)pos;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    if (g->df.dw) {
        if (g->df.ctx_end > (uint32_t)pos) g->df.ctx_end = (uint32_t)pos;
        if (g->df.ctx_start > g->df.ctx_end) g->df.ctx_start = g->df.ctx_end;
        g->df.held = 0u;
        g->df.capture_row = 0u;
    }
    s->spec_window.n = 0u;
    ds4_spec_window_shadow_drop(&s->spec_window);
    s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    return true;
}

static bool ergo_dspark_drafts(const ds4_session *s) {
    const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || !g->df.dw || !g->df.dw->is_dspark || !g->mask_emb || g->win_rows < 2u ||
        g->layer_start != 0u || g->tp_rank != 0u)
        return false;
    return s->distributed ? ds4_dist_session_dflash_supported(s->distributed, s)
                          : g->layer_end + 1u == DS4_N_LAYER;
}

static bool ergo_dspark_embed(void *ctx, ds4_gpu_tensor *x, const ds4_gpu_tensor *tokens, uint32_t n) {
    const ds4_session *s = ctx;
    const ds4_engine *e = s->engine;
    struct ds4_ergo_graph *g = s->ergo_graph;
    const ds4_dflash_weights *dw = g ? g->df.dw : NULL;
    if (!dw || !e->weights.token_embd || n == 0u || n > DS4_DFLASH_MAX_BLOCK) return false;
    int32_t ids[DS4_DFLASH_MAX_BLOCK];
    if (!ds4_gpu_tensor_read(tokens, 0, ids, (uint64_t)n * sizeof(int32_t))) return false;
    const uint64_t row_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
    for (uint32_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= DS4_N_VOCAB) return false;
        const float *src = g->mask_emb;
        if ((uint32_t)ids[i] != dw->mask_token || !src) {
            if (!ergo_read_token_embd(&e->model,
                                      e->weights.token_embd->abs_offset + (uint64_t)(uint32_t)ids[i] * row_bytes,
                                      row_bytes, g->ws->emb_host))
                return false;
            src = g->ws->emb_host;
        }
        if (!ds4_gpu_tensor_write(x, (uint64_t)i * row_bytes, src, row_bytes)) return false;
    }
    return true;
}

static ds4_gpu_tensor *ergo_dspark_head_q4(struct ds4_ergo_graph *g, const ds4_engine *e) {
    if (!g || !e) return NULL;
    if (g->dspark_head_q4_tried) return g->dspark_head_q4;
    g->dspark_head_q4_tried = true;
    const ds4_tensor *w = e->weights.output;
    if (e->ssd_streaming || !e->model.map || !w || w->type != DS4_TENSOR_BF16 ||
        e->distributed.role != DS4_DISTRIBUTED_NONE || e->tp.active ||
        DS4_N_VOCAB < 65536u || (DS4_N_EMBD % 32u) != 0u ||
        !ds4_env_flag("DS4_ERGO_DSPARK_HEAD_Q4", true))
        return NULL;
    const uint64_t q4_bytes = (uint64_t)DS4_N_VOCAB * (DS4_N_EMBD / 32u) * 18u;
    uint64_t budget = 0u;
    const char *src = NULL;
    if (!ergo_safe_memory_budget(&budget, &src)) return NULL;
    const uint64_t margin = UINT64_C(5) << 30;
    const uint64_t used = ds4_add_sat_u64(
        ds4_add_sat_u64(e->model.size, e->mtp_model.size),
        ds4_add_sat_u64(g->allocation_bytes + (g->owns_ws ? 0u : g_ergo_shared_bytes),
                        ds4_add_sat_u64(e->simulated_memory.bytes, margin)));
    if (budget <= ds4_add_sat_u64(used, q4_bytes)) return NULL;
    g->dspark_head_q4 = ds4_draft_head_q4(&e->model, w, "Ergo DSpark");
    return g->dspark_head_q4;
}

static bool ergo_dspark_head(void *ctx, ds4_gpu_tensor *logits, const ds4_gpu_tensor *rows, uint32_t n) {
    const ds4_session *s = ctx;
    const ds4_engine *e = s->engine;
    struct ds4_ergo_graph *g = s->ergo_graph;
    const ds4_tensor *w = e->weights.output;
    if (!w || n == 0u) return false;
    ds4_gpu_tensor *q4 = ergo_dspark_head_q4(g, e);
    if (q4 && ds4_gpu_core_matmul_q4_0_weights_tensor(logits, q4, DS4_N_EMBD, DS4_N_VOCAB, rows, n) != 0)
        return true;
    return ds4_gpu_ergo_project_map(logits, e->model.map, e->model.size,
                                    w->abs_offset, w->bytes, rows, DS4_TENSOR_BF16,
                                    DS4_N_EMBD, DS4_N_VOCAB, n) != 0;
}

typedef struct {
    ds4_session *s;
    uint32_t row0, n;
} ergo_window_ctx;

static bool ergo_window_plain(void *vctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    ergo_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || g->pos != pos) {
        if (errlen) snprintf(err, errlen, "Ergo verify: a plain step at position %u with the graph at %u",
                             pos, g ? g->pos : 0u);
        return false;
    }
    const bool routed = s->distributed || g->tp_world >= 2u;
    const int rc = routed ? ds4_session_eval(s, token, err, errlen) : ergo_family_decode(s, token, false, err, errlen);
    if (rc != 0) return false;
    *next = routed ? ds4_session_argmax(s) : sample_argmax(s->logits, DS4_N_VOCAB);
    if (*next < 0) {
        if (errlen) snprintf(err, errlen, "Ergo verify: plain-step argmax failed");
        return false;
    }
    c->row0 = 0u;
    c->n = 0u;
    return true;
}

static bool ergo_window_forward(void *vctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n,
                                int32_t *argmax) {
    ergo_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !g->win_logits || n == 0u || n > g->win_rows || g->pos != pos + row0 || (g->df.dw && row0 != 0u))
        return false;
    bool interrupted = false;
    g->df_verify = true;
    const bool ok = ergo_forward_ex(s, g, tokens, n, pos + row0, g->layer_start, g->layer_end,
                                    NULL, NULL, 0u, NULL, NULL, argmax, &interrupted);
    g->df_verify = false;
    if (!ok) {
        ergo_recover_after_error(g, interrupted, NULL);
        return false;
    }
    g->pos = pos + row0 + n;
    g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
    if (!g->tp_attn || g->cache_whole) g->full_pos = g->pos;
    c->row0 = row0;
    c->n = n;
    return true;
}

static bool ergo_window_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    ergo_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_ergo_graph *g = s->ergo_graph;
    (void)next;
    if (!g || kept == 0u || kept > ran || c->n == 0u || kept <= c->row0 || kept > c->row0 + c->n) return false;
    if (g->win_logits_ready && g->win_logits) {
        if (!ds4_gpu_tensor_read(g->win_logits,
                                 (uint64_t)(kept - 1u - c->row0) * DS4_N_VOCAB * sizeof(float),
                                 s->logits, (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0])))
            return false;
    } else {
        if (!g->win_host) return false;
        memcpy(s->logits, g->win_host + (size_t)(kept - 1u - c->row0) * DS4_N_VOCAB,
               (size_t)DS4_N_VOCAB * sizeof(s->logits[0]));
    }
    g->pos = pos + kept;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = false;
    s->checkpoint_valid = true;
    ds4_session_discard_deferred_logits(s);
    if (!g->df.dw) return true;
    if (!s->engine->ssd_streaming && s->engine->model.map != NULL) {
        g->df_keep_pending = true;
        g->df_keep_pos = pos;
        g->df_keep_rows = kept;
        return true;
    }
    const bool committed = (ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0) &&
                           ds4_dflash_draft_commit(&g->df, pos, 0u, kept);
    if (committed) return ds4_gpu_end_commands() != 0;
    (void)ds4_gpu_synchronize();
    return false;
}

static bool ergo_window_logits(void *vctx, uint32_t row, float *out) {
    const ergo_window_ctx *c = vctx;
    const struct ds4_ergo_graph *g = c->s->ergo_graph;
    if (!g || c->n == 0u || row < c->row0 || row >= c->row0 + c->n) return false;
    if (g->win_logits_ready && g->win_logits) {
        return ds4_gpu_tensor_read(g->win_logits,
                                   (uint64_t)(row - c->row0) * DS4_N_VOCAB * sizeof(float),
                                   out, (uint64_t)DS4_N_VOCAB * sizeof(out[0])) != 0;
    }
    if (!g->win_host) return false;
    memcpy(out, g->win_host + (size_t)(row - c->row0) * DS4_N_VOCAB, (size_t)DS4_N_VOCAB * sizeof(out[0]));
    return true;
}

static uint32_t ergo_dspark_draft_at(ds4_session *s, int parent, uint32_t at, int *drafts, uint32_t max) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    const ds4_dflash_weights *dw = g ? g->df.dw : NULL;
    if (!dw || !dw->is_dspark || max == 0u) return 0u;
    const uint32_t limit = dw->sample_from_anchor ? dw->block_size : dw->block_size - 1u;
    const uint32_t n_draft = max < limit ? max : limit;
    if (n_draft == 0u || ds4_session_dflash_settle(s) != 0) return 0u;
    const bool had_pending = g->df_keep_pending;
    if (had_pending) {
        if (!((ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0) &&
              ergo_keep_flush_in_cb(g))) {
            (void)ds4_gpu_synchronize();
            return 0u;
        }
    }
    if (g->df.ctx_end != at) {
        if (had_pending && ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
        return 0u;
    }
    const ds4_engine *e = s->engine;
    float conf_min = -FLT_MAX;
    uint32_t min_len = n_draft;
    if (e->dspark_confidence_threshold_set) {
        const float p = e->dspark_confidence_threshold;
        if (p <= 0.0f) {
            conf_min = -FLT_MAX;
            min_len = n_draft;
        } else if (p >= 1.0f) {
            conf_min = FLT_MAX;
            min_len = 0u;
        } else {
            conf_min = logf(p / (1.0f - p));
            min_len = 0u;
        }
    }
    const ds4_dflash_target target = { .ctx = s, .embed = ergo_dspark_embed, .head = ergo_dspark_head };
    uint32_t produced = 0u;
    if (!ds4_dspark_draft_pass(&g->df, &target, parent, at, n_draft, conf_min, min_len, drafts, &produced)) {
        static bool said;
        if (!said) fprintf(stderr, "ds4: Ergo's DSpark draft pass failed at position %u; the step runs plain\n", at);
        said = true;
        return 0u;
    }
    if (produced > 0u) ds4_dflash_dump_picks(at, drafts, produced);
    return produced;
}

static uint32_t ergo_window_draft(void *vctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts,
                                  uint32_t max) {
    const ergo_window_ctx *c = vctx;
    return n ? ergo_dspark_draft_at(c->s, next_tokens[n - 1u], pos + n, drafts, max) : 0u;
}

static int ergo_window_step(ds4_session *s, const ds4_spec_sampling *sp, int first_token, int *accepted,
                            int accepted_cap, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!ergo_dspark_drafts(s))
        return ds4_spec_window_step(s, NULL, NULL, 0, 0, 0, NULL, first_token, accepted, accepted_cap, err, errlen);
    ergo_window_ctx c = { .s = s };
    const ds4_spec_window_ops ops = {
        .chunk = g->win_rows,
        .steps_alone = true,
        .by_cost = true,
        .block_drafts = true,
        .pipeline = s->distributed != NULL,
        .guard = true,
        .ranks = g->tp_world >= 2u,
        .plain = ergo_window_plain,
        .forward = ergo_window_forward,
        .keep = ergo_window_keep,
        .draft = ergo_window_draft,
        .logits = ergo_window_logits,
    };
    const uint32_t max_rows = g->df.dw->sample_from_anchor ? g->df.dw->block_size + 1u : g->df.dw->block_size;
    const uint32_t rows = max_rows < g->win_rows ? max_rows : g->win_rows;
    return ds4_spec_window_step(s, &ops, &c, g->pos, g->ctx, rows, sp, first_token, accepted, accepted_cap,
                                err, errlen);
}

static int ergo_family_draft_tokens(ds4_engine *e) {
    if (!ergo_engine_drafts(e)) return 0;
    const ds4_dflash_weights *dw = &e->dflash_weights;
    const uint32_t n = dw->sample_from_anchor ? dw->block_size : dw->block_size - 1u;
    return (int)(n < DS4_SPEC_WINDOW_CHUNK - 1u ? n : DS4_SPEC_WINDOW_CHUNK - 1u);
}

static int ergo_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                    bool ignore_eos, ds4_think_mode think_mode, int *accepted,
                                    int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token; (void)ignore_eos; (void)think_mode;
    return ergo_window_step(s, NULL, first_token, accepted, accepted_cap, err, errlen);
}

static int ergo_family_verify(ds4_session *s, int first_token, int max_tokens, int eos_token,
                              float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token;
    const ds4_spec_sampling sp = {
        .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
    };
    return ergo_window_step(s, &sp, first_token, accepted, accepted_cap, err, errlen);
}

static ds4_dflash_draft *ergo_family_dflash(const ds4_session *s) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    return g && g->df.dw ? &g->df : NULL;
}

static int ergo_family_verify_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                                     char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !toks || keep < 1u || keep > rows || g->pos != pos + rows ||
        s->checkpoint.len != (int)(pos + rows)) {
        if (errlen) snprintf(err, errlen, "Ergo verify commit: %u of %u rows at %u is not the verify this stage ran",
                             keep, rows, pos);
        s->checkpoint_valid = false;
        return 1;
    }
    g->pos = pos + keep;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    return 0;
}

static int ergo_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                             uint32_t layer_start, uint32_t layer_end, const float *input_hc, float *output_hc,
                             bool output_logits, float *logits, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (n_tokens > g->win_rows || (output_logits && !logits)) {
        if (errlen) snprintf(err, errlen, "Ergo verify of %u rows: this stage verifies at most %u",
                             n_tokens, g->win_rows);
        return 1;
    }
    bool interrupted = false;
    g->df_verify = true;
    const bool ok = ergo_forward(s, g, tokens, n_tokens, pos0, layer_start, layer_end,
                                 input_hc, output_hc, 0u, NULL, output_logits ? logits : NULL,
                                 &interrupted);
    g->df_verify = false;
    if (!ok) {
        bool reads_ok = true;
        ergo_recover_after_error(g, interrupted, &reads_ok);
        g->valid = false;
        if (errlen) snprintf(err, errlen, interrupted ? "interrupted"
                             : reads_ok ? "Ergo verify failed" : "Ergo verify SSD read failed");
        return interrupted ? DS4_SESSION_SYNC_INTERRUPTED : 1;
    }
    g->pos = pos0 + n_tokens;
    g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
    g->full_pos = g->pos;
    g->valid = true;
    return 0;
}

static int ergo_family_set_power(ds4_session *s, int power_percent) {
    (void)s; (void)power_percent;
    return 0;
}

static ds4_steering *ergo_family_steering(ds4_session *s) {
    return s && s->ergo_graph ? &s->ergo_graph->steer : NULL;
}

static int ergo_family_stage_reset(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g) return 1;
    g->pos = 0u;
    g->full_pos = 0u;
    g->ring_min_pos = 0u;
    g->valid = true;
    ergo_discard_draft_context(s);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    s->logits_behind = false;
    return 0;
}

static int ergo_family_stage_set_position(ds4_session *s, uint32_t pos) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || pos > g->ctx) return 1;
    g->pos = pos;
    g->full_pos = pos;
    g->ring_min_pos = ergo_ring_min_for_restore(pos, DS4_N_SWA);
    g->valid = true;
    return 0;
}

static int ergo_family_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                   float *logits, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || !last_hc || !logits || hidden_dim != DS4_N_EMBD) {
        if (errlen) snprintf(err, errlen, "invalid Ergo output head request");
        return 1;
    }
    if (!ds4_gpu_tensor_write(g->ws->state, 0, last_hc, (uint64_t)DS4_N_EMBD * sizeof(float)) ||
        !ds4_gpu_begin_commands()) {
        if (errlen) snprintf(err, errlen, "failed to stage Ergo output head state");
        return 1;
    }
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->ws->state, 0, (uint64_t)DS4_N_EMBD * sizeof(float));
    const bool ok = row && ergo_output_head_rows(g, g->ws, s->engine, row, logits);
    ds4_gpu_tensor_free(row);
    if (!ok) {
        if (errlen) snprintf(err, errlen, "Ergo output head execution failed");
        return 1;
    }
    return 0;
}

static int ergo_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                                  uint32_t layer_start, uint32_t layer_end, const float *input_hc,
                                  float *output_hc, bool output_logits, float *logits,
                                  char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!g || g->failed || n_tokens == 0u || pos0 + n_tokens > g->ctx) {
        if (errlen) snprintf(err, errlen, "Ergo stage eval out of range");
        return 1;
    }
    if (layer_end == UINT32_MAX) layer_end = DS4_N_LAYER - 1u;
    if (layer_start < g->layer_start || layer_end > g->layer_end || layer_end < layer_start) {
        if (errlen) snprintf(err, errlen, "Ergo stage layer range %u:%u outside bound slice %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        return 1;
    }
    if (pos0 == 0u && !s->checkpoint_valid) {
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        g->valid = true;
        ergo_discard_draft_context(s);
    }
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen, "Ergo stage position mismatch: have %u want %u", g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (ds4_session_stage_verifies(s, n_tokens)) {
        return ds4_session_stage_verify(s, tokens, n_tokens, pos0, layer_start, layer_end,
                                        input_hc, output_hc, output_logits, logits, err, errlen);
    }
    uint32_t done = 0u;
    while (done < n_tokens) {
        uint32_t chunk = n_tokens - done;
        if (chunk > g->prefill_cap) chunk = g->prefill_cap;
        const bool last = done + chunk == n_tokens;
        const float *in_ptr = input_hc ? input_hc + (size_t)done * DS4_N_EMBD : NULL;
        float *out_ptr = output_hc ? output_hc + (size_t)done * DS4_N_EMBD : NULL;
        bool interrupted = false;
        if (!ergo_forward(s, g, tokens ? tokens + done : NULL, chunk, pos0 + done,
                          layer_start, layer_end, in_ptr, out_ptr, 0u,
                          (output_logits && last) ? logits : NULL, NULL, &interrupted)) {
            bool reads_ok = true;
            ergo_recover_after_error(g, interrupted, &reads_ok);
            s->checkpoint_valid = false;
            g->valid = false;
            if (errlen) snprintf(err, errlen, interrupted ? "interrupted"
                                 : reads_ok ? "Ergo stage eval GPU failed" : "Ergo stage eval SSD failed");
            return interrupted ? DS4_SESSION_SYNC_INTERRUPTED : 1;
        }
        done += chunk;
        g->pos = pos0 + done;
        g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
        g->full_pos = g->pos;
        g->valid = true;
    }
    if (tokens) ds4_session_slice_commit_timeline(s, tokens, n_tokens);
    return 0;
}

static bool ergo_owns_head(const struct ds4_ergo_graph *g, uint32_t h) {
    return !g->tp_attn || g->cache_whole || (h >= g->tp_kv0 && h - g->tp_kv0 < g->tp_nkv);
}

static uint32_t ergo_cache_head_index(const struct ds4_ergo_graph *g, uint32_t h) {
    return g->tp_attn && !g->cache_whole ? h - g->tp_kv0 : h;
}

static uint32_t ergo_cache_head_stride(const struct ds4_ergo_graph *g) {
    return g->tp_attn && !g->cache_whole ? g->tp_nkv : DS4_N_HEAD_KV;
}

static uint64_t ergo_payload_head_bytes(uint32_t il, uint32_t rows) {
    return (uint64_t)ergo_live_rows(il, rows) * DS4_N_HEAD_DIM * sizeof(uint16_t);
}

static int ergo_payload_head_io(FILE *fp, const struct ds4_ergo_graph *g, uint32_t il, uint32_t plane,
                                uint32_t rows, uint32_t h, bool write_out, uint8_t *buf,
                                uint64_t *remaining, char *err, size_t errlen) {
    const uint32_t cap = ergo_layer_kv_cap(il, g->ctx, g->prefill_cap);
    const uint32_t n = ergo_live_rows(il, rows);
    const uint32_t first = rows - n;
    const uint32_t slot = ergo_layer_is_sliding(il) ? first % cap : 0u;
    const uint32_t tail = slot + n <= cap ? n : cap - slot;
    const uint64_t row_bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t);
    const uint64_t head_base = ((uint64_t)plane * ergo_cache_head_stride(g) +
                                ergo_cache_head_index(g, h)) * cap * row_bytes;
    const uint64_t spans[2][2] = {
        { head_base + (uint64_t)slot * row_bytes, (uint64_t)tail * row_bytes },
        { head_base, (uint64_t)(n - tail) * row_bytes },
    };
    for (int k = 0; k < 2; k++) {
        if (!spans[k][1]) continue;
        const int rc = write_out
            ? payload_write_tensor_span(fp, g->kv[il], spans[k][0], spans[k][1], buf, DS4_SESSION_IO_CHUNK, err, errlen)
            : payload_read_tensor_span(fp, g->kv[il], spans[k][0], spans[k][1], buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc != 0) return rc;
    }
    return 0;
}

static uint64_t ergo_family_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                              uint32_t rows) {
    (void)pos0;
    const struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u || g->tp_world > 1u)
        return 0;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il < first; il++)
        total += 2ull * DS4_N_HEAD_KV * ergo_payload_head_bytes(il, rows);
    return total;
}

static uint64_t ergo_family_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return ergo_family_stage_range_bytes(s, 0u, first, pos0, rows);
}

static int ergo_stage_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                               uint8_t *buf, bool out, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u || g->tp_world > 1u) {
        if (err && errlen)
            snprintf(err, errlen, "Ergo layers %u:%u are not inside this session's state", layer_start, first - 1u);
        return 1;
    }
    if (pos0 > g->ctx || rows > g->ctx - pos0) {
        if (err && errlen) snprintf(err, errlen, "Ergo rows %u..%u are outside the session's %u-token context",
                                    pos0, pos0 + rows, g->ctx);
        return 1;
    }
    const uint64_t row_bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t);
    uint64_t at = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        const uint32_t cap = ergo_layer_kv_cap(il, g->ctx, g->prefill_cap);
        const uint32_t n = ergo_live_rows(il, rows);
        const uint32_t slot = ergo_layer_is_sliding(il) ? (pos0 + rows - n) % cap : pos0;
        const uint32_t tail = slot + n <= cap ? n : cap - slot;
        for (uint32_t plane = 0; plane < 2u; plane++) {
            for (uint32_t h = 0; h < DS4_N_HEAD_KV; h++) {
                const uint64_t head = ((uint64_t)plane * DS4_N_HEAD_KV + h) * cap * row_bytes;
                const uint64_t spans[2][2] = {
                    { head + (uint64_t)slot * row_bytes, (uint64_t)tail * row_bytes },
                    { head, (uint64_t)(n - tail) * row_bytes },
                };
                for (int k = 0; k < 2; k++) {
                    if (!spans[k][1]) continue;
                    if (!(out ? ds4_gpu_tensor_read(g->kv[il], spans[k][0], buf + at, spans[k][1])
                              : ds4_gpu_tensor_write(g->kv[il], spans[k][0], buf + at, spans[k][1]))) {
                        if (err && errlen)
                            snprintf(err, errlen, "Ergo layer %u rows %u..%u could not be %s",
                                     il, pos0, pos0 + rows, out ? "read" : "written");
                        return 1;
                    }
                    at += spans[k][1];
                }
            }
        }
    }
    if (!out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after Ergo lower layers");
        return 1;
    }
    return 0;
}

static int ergo_family_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return ergo_stage_range_io(s, layer_start, first, pos0, rows, out, true, err, errlen);
}

static int ergo_family_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return ergo_stage_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static int ergo_family_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          uint8_t *out, char *err, size_t errlen) {
    return ergo_stage_range_io(s, 0u, first, pos0, rows, out, true, err, errlen);
}

static int ergo_family_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          const uint8_t *in, char *err, size_t errlen) {
    return ergo_stage_range_io(s, 0u, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static uint64_t ergo_family_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s; (void)from; (void)pos0;
    return sizeof(uint32_t);
}

static int ergo_family_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out,
                                         char *err, size_t errlen) {
    (void)from;
    const struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !g->valid || g->pos != pos0) {
        payload_set_err(err, errlen, "Ergo session is not at the position it hands the helper");
        return 1;
    }
    const uint32_t guard = ERGO_SEAT_GUARD;
    memcpy(out, &guard, sizeof(guard));
    return 0;
}

static int ergo_family_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in,
                                  char *err, size_t errlen) {
    (void)from;
    struct ds4_ergo_graph *g = s->ergo_graph;
    uint32_t guard = 0;
    memcpy(&guard, in, sizeof(guard));
    if (!g || guard != ERGO_SEAT_GUARD || pos0 > g->ctx) {
        payload_set_err(err, errlen, "Ergo helper session is not at the position the main machine hands on from");
        return 1;
    }
    g->pos = pos0;
    g->full_pos = pos0;
    g->ring_min_pos = ergo_ring_min_for_restore(pos0, DS4_N_SWA);
    ergo_discard_draft_context(s);
    s->logits_behind = pos0 != 0u;
    g->valid = true;
    return 0;
}

static uint32_t ergo_family_stage_seat_ring(ds4_session *s) {
    const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    return g ? g->ring_cap : 0u;
}

typedef struct {
    uint32_t kv0, nkv;
    const uint8_t *at;
} ergo_kv_part;

static uint32_t ergo_rank_state_u32(const uint8_t *blob, uint32_t i) {
    uint32_t v = 0;
    memcpy(&v, blob + (size_t)i * sizeof(v), sizeof(v));
    return v;
}

static uint64_t ergo_rank_state_bytes(const struct ds4_ergo_graph *g, uint32_t nkv, uint32_t rows) {
    uint64_t bytes = (uint64_t)ERGO_RANK_STATE_U32 * sizeof(uint32_t);
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++)
        bytes += 2ull * nkv * ergo_payload_head_bytes(il, rows);
    return bytes;
}

static int ergo_peer_kv_parts(const ds4_session *s, const struct ds4_ergo_graph *g, uint32_t rows,
                              ergo_kv_part *parts, uint32_t *n_parts, char *err, size_t errlen) {
    *n_parts = 0;
    for (uint32_t r = 1u; r < g->tp_world; r++) {
        const uint8_t *blob = s->tp_peer_state[r];
        const uint64_t bytes = s->tp_peer_state_bytes[r];
        if (!blob || bytes < (uint64_t)ERGO_RANK_STATE_U32 * sizeof(uint32_t)) {
            payload_set_err(err, errlen, "a tensor worker did not send its Ergo KV heads for this checkpoint");
            return 1;
        }
        const uint32_t kv0 = ergo_rank_state_u32(blob, 0u);
        const uint32_t nkv = ergo_rank_state_u32(blob, 1u);
        const uint32_t peer_rows = ergo_rank_state_u32(blob, 2u);
        if (peer_rows != rows || nkv == 0u || kv0 >= DS4_N_HEAD_KV || nkv > DS4_N_HEAD_KV - kv0 ||
            bytes != ergo_rank_state_bytes(g, nkv, rows)) {
            payload_set_err(err, errlen, "a tensor worker's Ergo KV heads do not match this checkpoint");
            return 1;
        }
        parts[(*n_parts)++] = (ergo_kv_part){ kv0, nkv, blob + (uint64_t)ERGO_RANK_STATE_U32 * sizeof(uint32_t) };
    }
    return 0;
}

static int ergo_payload_write_whole(FILE *fp, struct ds4_ergo_graph *g, uint32_t ls, uint32_t le,
                                    uint32_t rows, ergo_kv_part *parts, uint32_t n_parts,
                                    char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        const uint64_t hb = ergo_payload_head_bytes(il, rows);
        for (uint32_t plane = 0; rc == 0 && plane < 2u; plane++) {
            for (uint32_t h = 0; rc == 0 && h < DS4_N_HEAD_KV; h++) {
                if (ergo_owns_head(g, h)) {
                    rc = ergo_payload_head_io(fp, g, il, plane, rows, h, true, buf, NULL, err, errlen);
                    continue;
                }
                uint32_t p = 0;
                while (p < n_parts && (h < parts[p].kv0 || h - parts[p].kv0 >= parts[p].nkv)) p++;
                if (p == n_parts) {
                    payload_set_err(err, errlen, "no rank holds one of Ergo's KV heads");
                    rc = 1;
                    break;
                }
                rc = payload_write_bytes(fp, parts[p].at + ((uint64_t)plane * parts[p].nkv + (h - parts[p].kv0)) * hb,
                                         hb, err, errlen);
            }
        }
        for (uint32_t p = 0; p < n_parts; p++) parts[p].at += 2ull * parts[p].nkv * hb;
    }
    free(buf);
    return rc;
}

static int ergo_payload_read_whole(FILE *fp, struct ds4_ergo_graph *g, uint32_t ls, uint32_t le,
                                   uint32_t rows, uint64_t *remaining, char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        for (uint32_t plane = 0; rc == 0 && plane < 2u; plane++) {
            for (uint32_t h = 0; rc == 0 && h < DS4_N_HEAD_KV; h++) {
                rc = ergo_owns_head(g, h)
                    ? ergo_payload_head_io(fp, g, il, plane, rows, h, false, buf, remaining, err, errlen)
                    : payload_skip_bytes(fp, ergo_payload_head_bytes(il, rows), buf, DS4_SESSION_IO_CHUNK,
                                         remaining, err, errlen);
            }
        }
    }
    free(buf);
    return rc;
}

static int ergo_family_tp_local_state(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || !g->tp_attn) return 0;
    if (!g->valid || g->pos == 0u) {
        payload_set_err(err, errlen, "this Ergo rank holds no KV to send");
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before this rank's KV heads");
        return 1;
    }
    int rc = payload_write_u32(fp, g->tp_kv0, err, errlen);
    if (rc == 0) rc = payload_write_u32(fp, g->tp_nkv, err, errlen);
    if (rc == 0) rc = payload_write_u32(fp, g->pos, err, errlen);
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    for (uint32_t il = g->layer_start; rc == 0 && il <= g->layer_end; il++)
        for (uint32_t plane = 0; rc == 0 && plane < 2u; plane++)
            for (uint32_t j = 0; rc == 0 && j < g->tp_nkv; j++)
                rc = ergo_payload_head_io(fp, g, il, plane, g->pos, g->tp_kv0 + j, true, buf, NULL, err, errlen);
    free(buf);
    return rc;
}

static bool ergo_payload_ready(const ds4_session *s) {
    const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    return g && g->valid && !g->failed && s->checkpoint_valid &&
           g->pos == (uint32_t)s->checkpoint.len && g->pos > 0u;
}

static uint64_t ergo_family_payload_bytes(ds4_session *s) {
    if (!ergo_payload_ready(s)) return 0;
    const struct ds4_ergo_graph *g = s->ergo_graph;
    uint64_t bytes = (uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    bytes += (uint64_t)g->pos * sizeof(uint32_t) + (uint64_t)DS4_N_VOCAB * sizeof(float);
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++)
        bytes += ds4_ergo_payload_layer_bytes(il, g->pos);
    return bytes;
}

static int ergo_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    if (!ergo_payload_ready(s)) {
        payload_set_err(err, errlen, "Ergo snapshot requires a valid checkpoint at the graph's position");
        return 1;
    }
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Ergo snapshot");
        return 1;
    }
    const uint32_t rows = g->pos;
    ergo_kv_part parts[DS4_TP_SHARE_SLOTS];
    uint32_t n_parts = 0;
    if (g->tp_attn && !g->cache_whole) {
        if (!ds4_session_tp_leader(s)) {
            payload_set_err(err, errlen, "only the tensor leader writes an Ergo checkpoint");
            return 1;
        }
        if (ergo_peer_kv_parts(s, g, rows, parts, &n_parts, err, errlen) != 0) return 1;
    }
    uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS];
    ds4_ergo_payload_header(header, (uint32_t)s->ctx_size, s->prefill_cap, g->ctx, DS4_N_HEAD_KV, rows, DS4_N_VOCAB);
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, header[i], err, errlen) != 0) return 1;
    for (int i = 0; i < s->checkpoint.len; i++)
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen) != 0) return 1;
    if (ds4_session_payload_write_logits(s, fp, err, errlen) != 0) return 1;
    return ergo_payload_write_whole(fp, g, g->layer_start, g->layer_end, rows, parts, n_parts, err, errlen);
}

static int ergo_load_checkpoint_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                        char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || g->failed) {
        payload_set_err(err, errlen, "Ergo graph is not ready for restore");
        return 1;
    }
    const uint32_t rows = h[7];
    if (!ds4_ergo_payload_header_ok(h, DS4_N_VOCAB, DS4_N_HEAD_KV)) {
        payload_set_err(err, errlen, "KV checkpoint was written by a different model family or shape");
        return 1;
    }
    if (rows == 0u || rows > g->ctx || rows > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "KV checkpoint is longer than this session's context");
        return 1;
    }
    token_vec new_checkpoint = {0};
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok = 0;
        if (payload_read_u32(fp, &tok, &remaining, err, errlen) != 0 || tok >= DS4_N_VOCAB) {
            token_vec_free(&new_checkpoint);
            if (tok >= DS4_N_VOCAB) payload_set_err(err, errlen, "KV checkpoint token id is outside the vocabulary");
            return 1;
        }
        token_vec_push(&new_checkpoint, (int)tok);
    }
    s->checkpoint_valid = false;
    ds4_session_discard_deferred_logits(s);
    int rc = ds4_session_payload_read_logits(s, fp, &remaining, err, errlen);
    if (rc == 0 && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Ergo restore");
        rc = 1;
    }
    if (rc == 0) rc = ergo_payload_read_whole(fp, g, g->layer_start, g->layer_end, rows, &remaining, err, errlen);
    if (rc == 0 && remaining != 0u) {
        payload_set_err(err, errlen, "Ergo KV checkpoint has trailing payload bytes");
        rc = 1;
    }
    if (rc != 0) {
        token_vec_free(&new_checkpoint);
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        ergo_discard_draft_context(s);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->full_pos = g->tp_attn && !g->cache_whole ? 0u : rows;
    g->ring_min_pos = ergo_ring_min_for_restore(rows, DS4_N_SWA);
    ergo_discard_draft_context(s);
    g->valid = true;
    s->logits_behind = false;
    token_vec_free(&s->checkpoint);
    s->checkpoint = new_checkpoint;
    s->checkpoint_valid = true;
    return 0;
}

static int ergo_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen) {
    return ergo_load_checkpoint_payload(s, fp, h, remaining, err, errlen);
}

static int ergo_family_tp_alone_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                             char *err, size_t errlen) {
    return ergo_load_checkpoint_payload(s, fp, h, remaining, err, errlen);
}

static bool ergo_stage_payload_ready(const ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    const struct ds4_ergo_graph *g = s->ergo_graph;
    return ergo_payload_ready(s) && layer_start == g->layer_start && layer_end == g->layer_end;
}

static uint64_t ergo_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    if (!ergo_stage_payload_ready(s, layer_start, layer_end)) return 0;
    const struct ds4_ergo_graph *g = s->ergo_graph;
    uint64_t bytes = (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    for (uint32_t il = layer_start; il <= layer_end; il++)
        bytes += ds4_ergo_payload_layer_bytes(il, g->pos);
    return bytes;
}

static int ergo_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                          char *err, size_t errlen) {
    if (!ergo_stage_payload_ready(s, layer_start, layer_end)) {
        payload_set_err(err, errlen, "Ergo stage has no complete frontier for this layer snapshot");
        return 1;
    }
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Ergo layer snapshot");
        return 1;
    }
    const ds4_stage_shard_header h = {
        .tag = DS4_ERGO_PAYLOAD_TAG, .ctx = (uint32_t)s->ctx_size, .prefill_cap = s->prefill_cap,
        .graph_ctx = g->ctx, .rows = g->pos, .layer_start = layer_start, .layer_end = layer_end,
    };
    if (ds4_stage_shard_write(fp, &h, err, errlen) != 0) return 1;
    return ergo_payload_write_whole(fp, g, layer_start, layer_end, g->pos, NULL, 0, err, errlen);
}

static int ergo_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                          const int *tokens, uint32_t n_tokens,
                                          uint32_t layer_start, uint32_t layer_end,
                                          bool *changed, char *err, size_t errlen) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || g->failed || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested Ergo KV shard does not match loaded slice");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    ds4_stage_shard_header h;
    if (ds4_stage_shard_read(fp, &h, &remaining, err, errlen) != 0) return 1;
    const uint32_t rows = h.rows;
    if (!ds4_stage_shard_matches(&h, DS4_ERGO_PAYLOAD_TAG, n_tokens, layer_start, layer_end) ||
        rows == 0u || rows > g->ctx || rows > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "Ergo KV shard does not match this stage or its context");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV shard token is outside vocabulary");
            return 1;
        }
    }
    *changed = true;
    s->checkpoint_valid = false;
    ds4_session_discard_deferred_logits(s);
    int rc = ds4_gpu_synchronize() == 0 ? 1 : 0;
    if (rc != 0) payload_set_err(err, errlen, "failed to synchronize accelerator before Ergo KV shard restore");
    if (rc == 0) rc = ergo_payload_read_whole(fp, g, layer_start, layer_end, rows, &remaining, err, errlen);
    if (rc == 0 && remaining != 0u) {
        payload_set_err(err, errlen, "Ergo KV shard has trailing payload bytes");
        rc = 1;
    }
    if (rc != 0) {
        g->pos = 0u;
        g->full_pos = 0u;
        g->ring_min_pos = 0u;
        ergo_discard_draft_context(s);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->full_pos = rows;
    g->ring_min_pos = ergo_ring_min_for_restore(rows, DS4_N_SWA);
    ergo_discard_draft_context(s);
    s->logits_behind = true;
    g->valid = true;
    token_vec_free(&s->checkpoint);
    memset(&s->checkpoint, 0, sizeof(s->checkpoint));
    for (uint32_t i = 0; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return 0;
}

static void ergo_span_add(ds4_model_map_span_vec *spans, uint64_t lo, uint64_t len, bool isolate) {
    if (!len) return;
    model_map_span_vec_append(spans, lo, lo + len, isolate);
    if (len > spans->max_tensor_bytes) spans->max_tensor_bytes = len;
}

static void ergo_span_tensor(ds4_model_map_span_vec *spans, const ds4_tensor *t) {
    if (t && t->bytes) ergo_span_add(spans, t->abs_offset, t->bytes, false);
}

static void ergo_tp_pack_free(ds4_engine *e) {
    if (!e || !e->tp.pack) return;
    ds4_ergo_tp_pack *pack = (ds4_ergo_tp_pack *)e->tp.pack;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(pack->attn_output[il]);
        ds4_gpu_tensor_free(pack->ffn_down[il]);
    }
    free(pack);
    e->tp.pack = NULL;
    e->tp.packed_bytes = 0u;
}

static uint64_t ergo_tp_packed_bytes(const ds4_engine *e, int rank, uint32_t world) {
    if (!e || e->ssd_streaming || world < 2u || world > 8u || rank < 0 || rank >= (int)world) return 0u;
    uint64_t total = 0u;
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, group = DS4_N_HEAD / DS4_N_HEAD_KV;
    uint32_t kv0 = 0u, nkv = 0u, dc0 = 0u, dnc = 0u, sc0 = 0u, snc = 0u;
    if (g_ergo_tp_attn_split)
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_HEAD_KV, 1u, &kv0, &nkv);
    if (g_ergo_tp_ffn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_FF_DENSE,
                                     ergo_tp_ffn_align(DS4_N_FF_DENSE, world), &dc0, &dnc);
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, g_ds4_shape.n_ff_shared,
                                     ergo_tp_ffn_align(g_ds4_shape.n_ff_shared, world), &sc0, &snc);
    }
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &e->weights.layer[il];
        const ds4_tensor *down = il < DS4_N_LEADING_DENSE ? l->ffn_down : l->ffn_down_shexp;
        if (g_ergo_tp_attn_split && l->attn_output)
            total += (uint64_t)d * ergo_dense_slice_bytes(l->attn_output, (uint64_t)nkv * group * hd);
        if (g_ergo_tp_ffn_split && down)
            total += (uint64_t)d * ergo_dense_slice_bytes(down, il < DS4_N_LEADING_DENSE ? dnc : snc);
    }
    return total;
}

static ds4_gpu_tensor *ergo_tp_pack_matrix(int fd, const ds4_tensor *t, uint32_t full_in, uint32_t rows,
                                           uint32_t k0, uint32_t kw, void *staging, size_t staging_cap) {
    if (!t || kw == 0u || rows == 0u || k0 > full_in || kw > full_in - k0) return NULL;
    const uint64_t full_row = ergo_dense_slice_bytes(t, full_in);
    const uint64_t part_row = ergo_dense_slice_bytes(t, kw);
    const uint64_t k_off = ergo_dense_slice_bytes(t, k0);
    const uint64_t dst_bytes = (uint64_t)rows * part_row;
    ds4_gpu_tensor *dst = ds4_gpu_tensor_alloc(dst_bytes);
    uint8_t *out = dst ? (uint8_t *)ds4_gpu_tensor_contents(dst) : NULL;
    if (!out) {
        ds4_gpu_tensor_free(dst);
        return NULL;
    }
    uint32_t chunk_rows = (uint32_t)(staging_cap / full_row);
    void *local_buf = NULL;
    if (chunk_rows == 0u) {
        chunk_rows = 1u;
        local_buf = malloc((size_t)full_row);
        if (!local_buf) {
            ds4_gpu_tensor_free(dst);
            return NULL;
        }
    }
    uint8_t *buf = local_buf ? (uint8_t *)local_buf : (uint8_t *)staging;
    for (uint32_t row = 0u; row < rows;) {
        const uint32_t take = rows - row < chunk_rows ? rows - row : chunk_rows;
        if (!ergo_read(fd, t->abs_offset + (uint64_t)row * full_row, (uint64_t)take * full_row, buf)) {
            free(local_buf);
            ds4_gpu_tensor_free(dst);
            return NULL;
        }
        for (uint32_t i = 0u; i < take; i++) {
            memcpy(out + (uint64_t)(row + i) * part_row,
                   buf + (uint64_t)i * full_row + k_off, (size_t)part_row);
        }
        row += take;
    }
    free(local_buf);
    return dst;
}

static bool ergo_tp_pack_build(ds4_engine *e, int rank, uint32_t world) {
    if (!e || e->ssd_streaming || world < 2u || world > 8u || rank < 0 || rank >= (int)world) return true;
    if (!g_ergo_tp_attn_split && !g_ergo_tp_ffn_split) return true;
    ds4_ergo_tp_pack *existing = (ds4_ergo_tp_pack *)e->tp.pack;
    if (existing && existing->rank == (uint32_t)rank && existing->world == world &&
        existing->attn_split == g_ergo_tp_attn_split && existing->ffn_split == g_ergo_tp_ffn_split)
        return true;
    ergo_tp_pack_free(e);
    ds4_ergo_tp_pack *pack = calloc(1, sizeof(*pack));
    void *staging = malloc(ERGO_FILE_BUFFER);
    if (!pack || !staging) {
        free(pack);
        free(staging);
        return false;
    }
    pack->rank = (uint32_t)rank;
    pack->world = world;
    pack->attn_split = g_ergo_tp_attn_split;
    pack->ffn_split = g_ergo_tp_ffn_split;
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, H = DS4_N_HEAD, HK = DS4_N_HEAD_KV;
    const uint32_t group = H / HK;
    if (pack->attn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, HK, 1u, &pack->kv0, &pack->nkv);
        pack->h0 = pack->kv0 * group;
        pack->hr = pack->nkv * group;
    }
    if (pack->ffn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_FF_DENSE,
                                     ergo_tp_ffn_align(DS4_N_FF_DENSE, world), &pack->dense_c0, &pack->dense_nc);
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, g_ds4_shape.n_ff_shared,
                                     ergo_tp_ffn_align(g_ds4_shape.n_ff_shared, world),
                                     &pack->shared_c0, &pack->shared_nc);
    }
    const double t0 = now_sec();
#ifdef F_NOCACHE
    const bool nocache = fcntl(e->model.fd, F_NOCACHE, 1) == 0;
#endif
    bool ok = true;
    for (uint32_t il = 0u; ok && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *lw = &e->weights.layer[il];
        if (pack->attn_split) {
            pack->attn_output[il] = ergo_tp_pack_matrix(e->model.fd, lw->attn_output, H * hd, d,
                                                        pack->h0 * hd, pack->hr * hd, staging, ERGO_FILE_BUFFER);
            if (!pack->attn_output[il]) ok = false;
            else pack->total_bytes += ds4_gpu_tensor_bytes(pack->attn_output[il]);
        }
        if (ok && pack->ffn_split) {
            const bool dense = il < DS4_N_LEADING_DENSE;
            const ds4_tensor *down = dense ? lw->ffn_down : lw->ffn_down_shexp;
            const uint32_t full = dense ? DS4_N_FF_DENSE : g_ds4_shape.n_ff_shared;
            const uint32_t c0 = dense ? pack->dense_c0 : pack->shared_c0;
            const uint32_t nc = dense ? pack->dense_nc : pack->shared_nc;
            pack->ffn_down[il] = ergo_tp_pack_matrix(e->model.fd, down, full, d, c0, nc, staging, ERGO_FILE_BUFFER);
            if (!pack->ffn_down[il]) ok = false;
            else pack->total_bytes += ds4_gpu_tensor_bytes(pack->ffn_down[il]);
        }
    }
#ifdef F_NOCACHE
    if (nocache) (void)fcntl(e->model.fd, F_NOCACHE, 0);
#endif
    free(staging);
    e->tp.pack = pack;
    e->tp.packed_bytes = pack->total_bytes;
    if (!ok) {
        ergo_tp_pack_free(e);
        return false;
    }
    fprintf(stderr, "ds4: Ergo TP rank %d packed %.2f GiB of column-sliced dense weights in %.2fs\n",
            rank, ds4_bytes_to_gib(pack->total_bytes), now_sec() - t0);
    return true;
}

static bool ergo_tp_shard_spans(const ds4_weights *w, const ds4_model *m, int rank, uint32_t world,
                                ds4_model_map_span_vec *spans) {
    if (!w || !m || !spans || world < 2u || world > 8u || rank < 0 || rank >= (int)world) return false;
    memset(spans, 0, sizeof(*spans));
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, H = DS4_N_HEAD, HK = DS4_N_HEAD_KV;
    const uint32_t group = H / HK;
    const uint64_t row_bf16 = (uint64_t)d * 2u;
    uint32_t kv0 = 0u, nkv = HK, h0 = 0u, hr = H;
    if (g_ergo_tp_attn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, HK, 1u, &kv0, &nkv);
        h0 = kv0 * group;
        hr = nkv * group;
    }
    uint32_t dense_c0 = 0u, dense_nc = DS4_N_FF_DENSE;
    uint32_t shared_c0 = 0u, shared_nc = g_ds4_shape.n_ff_shared;
    if (g_ergo_tp_ffn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_FF_DENSE,
                                     ergo_tp_ffn_align(DS4_N_FF_DENSE, world), &dense_c0, &dense_nc);
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, g_ds4_shape.n_ff_shared,
                                     ergo_tp_ffn_align(g_ds4_shape.n_ff_shared, world), &shared_c0, &shared_nc);
    }
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ergo_span_tensor(spans, l->attn_norm);
        ergo_span_tensor(spans, l->attn_q_norm);
        ergo_span_tensor(spans, l->attn_k_norm);
        ergo_span_tensor(spans, l->post_attention_norm);
        ergo_span_tensor(spans, l->attn_residual);
        ergo_span_tensor(spans, l->ffn_norm);
        ergo_span_tensor(spans, l->post_ffw_norm);
        ergo_span_tensor(spans, l->ffn_residual);
        if (g_ergo_tp_attn_split && l->attn_qkv) {
            const uint64_t qkv_row = ergo_dense_row_bytes(l->attn_qkv);
            ergo_span_add(spans, l->attn_qkv->abs_offset + (uint64_t)h0 * hd * qkv_row,
                          (uint64_t)hr * hd * qkv_row, false);
            ergo_span_add(spans, l->attn_qkv->abs_offset + (uint64_t)(H + kv0) * hd * qkv_row,
                          (uint64_t)nkv * hd * qkv_row, false);
            ergo_span_add(spans, l->attn_qkv->abs_offset + (uint64_t)(H + HK + kv0) * hd * qkv_row,
                          (uint64_t)nkv * hd * qkv_row, false);
        } else {
            ergo_span_tensor(spans, l->attn_qkv);
            ergo_span_tensor(spans, l->attn_output);
        }
        if (il < DS4_N_LEADING_DENSE) {
            if (g_ergo_tp_ffn_split && l->ffn_up) {
                ergo_span_add(spans, l->ffn_up->abs_offset + (uint64_t)dense_c0 * ergo_dense_row_bytes(l->ffn_up),
                              (uint64_t)dense_nc * ergo_dense_row_bytes(l->ffn_up), false);
            } else {
                ergo_span_tensor(spans, l->ffn_up);
                ergo_span_tensor(spans, l->ffn_down);
            }
            continue;
        }
        ergo_span_tensor(spans, l->ffn_gate_inp);
        ergo_span_tensor(spans, l->ffn_exp_probs_b);
        ergo_span_tensor(spans, l->ffn_exp_norm);
        ergo_span_tensor(spans, l->ffn_shexp_norm);
        if (g_ergo_tp_ffn_split && l->ffn_up_shexp) {
            ergo_span_add(spans, l->ffn_up_shexp->abs_offset +
                              (uint64_t)shared_c0 * ergo_dense_row_bytes(l->ffn_up_shexp),
                          (uint64_t)shared_nc * ergo_dense_row_bytes(l->ffn_up_shexp), false);
        } else {
            ergo_span_tensor(spans, l->ffn_up_shexp);
            ergo_span_tensor(spans, l->ffn_down_shexp);
        }
        const ds4_tensor *exps[2] = { l->ffn_up_exps, l->ffn_down_exps };
        for (int t = 0; t < 2; t++) {
            const ds4_tensor *x = exps[t];
            if (!x || x->ndim != 3 || x->dim[2] < 2) continue;
            uint64_t in_dim = 0u, out_dim = 0u, rbytes = 0u;
            (void)tensor_expert_bytes(m, x, 0, &in_dim, &out_dim, &rbytes);
            const uint64_t ebytes = out_dim * rbytes;
            uint32_t first32 = 0u, owned32 = 0u;
            ds4_tp_expert_map_range((uint32_t)rank, world, (uint32_t)x->dim[2], &first32, &owned32);
            ergo_span_add(spans, x->abs_offset + (uint64_t)first32 * ebytes, (uint64_t)owned32 * ebytes, true);
        }
    }
    ergo_span_tensor(spans, w->output_norm);
    if (w->output) {
        if (ergo_tp_rank_needs_full_output(rank)) {
            ergo_span_tensor(spans, w->output);
        } else if (g_ergo_tp_vocab_split) {
            uint32_t v0 = 0u, nv = 0u;
            ds4_tp_dense_split((uint32_t)rank, world, DS4_N_VOCAB, 32u, &v0, &nv);
            ergo_span_add(spans, w->output->abs_offset + (uint64_t)v0 * row_bf16, (uint64_t)nv * row_bf16, true);
        }
    }
    return model_map_span_vec_finish(spans);
}

static bool ergo_family_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard) {
    (void)e; (void)tp_shard;
    g_ergo_tp_plan_world = opt->tp.role == DS4_TP_NONE ? 0u
        : opt->tp.role == DS4_TP_WORKER ? (opt->tp.workers ? opt->tp.workers : 2u)
        : ds4_tp_world_size(&opt->tp);
    g_ergo_tp_attn_split = ds4_env_flag("DS4_ERGO_TP_ATTN_SPLIT", true) &&
        g_ergo_tp_plan_world >= 2u && g_ergo_tp_plan_world <= DS4_N_HEAD_KV;
    g_ergo_tp_ffn_split = ds4_env_flag("DS4_ERGO_TP_FFN_SPLIT", true) &&
        g_ergo_tp_plan_world >= 2u && DS4_N_FF_DENSE >= g_ergo_tp_plan_world &&
        g_ds4_shape.n_ff_shared >= g_ergo_tp_plan_world;
    g_ergo_tp_vocab_split = ds4_env_flag("DS4_ERGO_TP_VOCAB_SPLIT", false);
    return true;
}

static int ergo_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                               char *err, size_t errlen) {
    const uint32_t world = ds4_tp_world(tp), rank = (uint32_t)e->tp.rank;
    uint32_t first = 0u, count = 0u;
    ds4_tp_expert_map_range(rank, world, DS4_N_EXPERT, &first, &count);
    if (!e->ssd_streaming && !ergo_tp_pack_build(e, (int)rank, world)) {
        if (err && errlen) snprintf(err, errlen, "tp: failed to pack Ergo rank %u column-sliced weights", rank);
        return 0;
    }
    ds4_tp_splits_add(splits, splits_cap, "Ergo routed experts");
    if (g_ergo_tp_attn_split) ds4_tp_splits_add(splits, splits_cap, "attention by KV head");
    if (g_ergo_tp_ffn_split) ds4_tp_splits_add(splits, splits_cap, "dense and shared FFN");
    if (g_ergo_tp_vocab_split) {
        e->tp.vocab_reduced = true;
        ds4_tp_splits_add(splits, splits_cap, "vocabulary by rows");
    }
    return 1;
}

static bool ergo_family_tp_attention_cut(const ds4_engine *e, uint32_t rank, uint32_t world,
                                         uint32_t *head0, uint32_t *n_heads, uint32_t *total, uint32_t *block) {
    (void)e;
    if (!g_ergo_tp_attn_split || world < 2u || rank >= world) return false;
    uint32_t kv0 = 0u, nkv = 0u;
    ds4_tp_dense_split_by_shares(rank, world, DS4_N_HEAD_KV, 1u, &kv0, &nkv);
    const uint32_t group = DS4_N_HEAD / DS4_N_HEAD_KV;
    *head0 = kv0 * group;
    *n_heads = nkv * group;
    *total = DS4_N_HEAD;
    *block = group;
    return true;
}

static bool ergo_family_tp_vocab_split_now(const ds4_session *s) {
    return g_ergo_tp_vocab_split && s && s->tp_plain_eval && s->ergo_graph &&
           s->ergo_graph->tp_world >= 2u && s->ergo_graph->tp_vocab_nv != 0u;
}

static const char *ergo_tp_leader_alone_refused(const ds4_session *s) {
    const struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g || (g->tp_bound_world ? g->tp_bound_world : g->tp_world) < 2u) return "a world of one";
    const bool ffn = g->tp_bound_world ? g->tp_bound_ffn : g->tp_ffn;
    if (ffn) return "the leader holds only its own FFN columns";
    const bool attn = g->tp_bound_world ? g->tp_bound_attn : g->tp_attn;
    if (attn && !g->cache_whole) return "the leader's cache holds only its own KV heads";
    if (s->engine->ssd_streaming) return NULL;
    return ds4_tp_leader_expert_window_refused(g->tp_bound_world ? g->tp_bound_world : g->tp_world);
}

static bool ergo_family_tp_state_split(const ds4_session *s) {
    const struct ds4_ergo_graph *g = s->ergo_graph;
    return g && (g->tp_bound_world ? g->tp_bound_attn : g->tp_attn);
}

static bool ergo_family_tp_leader_alone(ds4_session *s, bool on) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    if (!g) return false;
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_attn = g->tp_attn;
        g->tp_bound_ffn = g->tp_ffn;
        g->tp_bound_vocab_slice = g->tp_vocab_slice;
        g->tp_world = 0u;
        g->tp_attn = false;
        g->tp_ffn = false;
        g->tp_vocab_slice = false;
        return true;
    }
    if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_attn = g->tp_bound_attn;
        g->tp_ffn = g->tp_bound_ffn;
        g->tp_vocab_slice = g->tp_bound_vocab_slice;
        g->tp_bound_world = 0u;
        return true;
    }
    return false;
}

static void ergo_family_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step, uint32_t *per_token,
                                         uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    uint32_t total = 0u;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (g_ergo_tp_attn_split) {
            const uint32_t a = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN;
            mask[a / 64u] |= UINT64_C(1) << (a % 64u);
            total++;
        }
        if (g_ergo_tp_ffn_split || il >= DS4_N_LEADING_DENSE) {
            const uint32_t f = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
            mask[f / 64u] |= UINT64_C(1) << (f % 64u);
            total++;
        }
    }
    *start = (g_ergo_tp_attn_split || g_ergo_tp_ffn_split) ? 0u : DS4_N_LEADING_DENSE;
    *step = 1u;
    *per_token = total;
}

static bool ergo_family_residual_hash(ds4_session *s, uint64_t *hash) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    return g && g->ws && ds4_session_tp_hash_tensor(g->ws->state, 0, (uint64_t)DS4_N_EMBD * sizeof(float), hash);
}

static int ergo_family_worker_cycle(ds4_session *s, int token, int limit, char *err, size_t errlen) {
    (void)s; (void)token; (void)limit; (void)err; (void)errlen;
    return -2;
}

static bool ergo_worker_run(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    bool interrupted = false;
    const bool ran = ergo_forward(s, g, tokens, n, pos, g->layer_start, g->layer_end,
                                  NULL, NULL, 0u, NULL, NULL, &interrupted);
    if (!ran) {
        ergo_recover_after_error(g, interrupted, NULL);
        return false;
    }
    g->pos = pos + n;
    g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
    if (!g->tp_attn || g->cache_whole) g->full_pos = g->pos;
    return true;
}

static bool ergo_worker_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran) {
    struct ds4_ergo_graph *g = s->ergo_graph;
    (void)ran;
    g->pos = pos + kept;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    return true;
}

static int ergo_family_worker_verify(ds4_session *s, const int *tokens, int n, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
    if (!e || !e->tp.active || e->tp.rank == 0 || !g) return -2;
    return ds4_spec_tp_worker_verify(s, tokens, n, g->pos, g->ctx, DS4_SPEC_WINDOW_CHUNK, "Ergo",
                                     ergo_worker_run, ergo_worker_keep, err, errlen);
}

static void ergo_batch_head_mode(const ds4_engine *e, const struct ds4_ergo_graph *og,
                                 bool *vocab_slice_out, bool *skip_head_out) {
    const bool tp = e->tp.active && og && og->tp_world >= 2u;
    const bool vocab_slice = tp && g_ergo_tp_vocab_split && og->tp_vocab_nv > 0u;
    const bool skip_head = tp && og->tp_rank != 0u && !vocab_slice &&
        (g_ergo_tp_vocab_split ? !ds4_env_flag("DS4_TP_WORKER_HEAD", false) : !ds4_engine_tp_head_read(e));
    if (vocab_slice_out) *vocab_slice_out = vocab_slice;
    if (skip_head_out) *skip_head_out = skip_head;
}

static bool ergo_batch_analyze_spans(const ds4_decode_item *items, int count,
                                     uint32_t *span_row0, uint32_t *span_len,
                                     uint32_t *n_spans_out, bool *has_repeats_out) {
    if (!items || count <= 0) return false;
    uint32_t n_spans = 0u;
    bool has_repeats = false;
    for (int i = 0; i < count; ) {
        ds4_session *s = items[i].session;
        for (int k = 0; k < i; k++) {
            if (items[k].session == s) return false;
        }
        int j = i + 1;
        while (j < count && items[j].session == s) j++;
        const uint32_t len = (uint32_t)(j - i);
        if (len > 1u) has_repeats = true;
        if (n_spans >= DS4_TP_BATCH_MAX_ROWS) return false;
        if (span_row0) span_row0[n_spans] = (uint32_t)i;
        if (span_len) span_len[n_spans] = len;
        n_spans++;
        i = j;
    }
    if (n_spans_out) *n_spans_out = n_spans;
    if (has_repeats_out) *has_repeats_out = has_repeats;
    return n_spans > 0u;
}

static struct ds4_ergo_graph *ergo_batch_owner_ex(ds4_decode_item *items, int count, const ds4_engine *e,
                                                  uint32_t need_rows, uint32_t logit_rows,
                                                  bool force_skip_head, bool want_argmax, const char **why) {
    const uint32_t rows = need_rows < DS4_TP_BATCH_MAX_ROWS ? need_rows : DS4_TP_BATCH_MAX_ROWS;
    struct ds4_ergo_graph *og = NULL;
    for (int i = 0; i < count && !og; i++) {
        struct ds4_ergo_graph *g = items[i].session->ergo_graph;
        if (!g || !g->ws || g->ws->prefill_cap < rows) continue;
        if (e->tp.active &&
            (g->prefill_cap < rows || !g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in))
            continue;
        og = g;
    }
    if (!og) {
        *why = "ergo: sessions take turns (batch workspace unavailable)";
        return NULL;
    }
    bool vocab_slice = false, skip_head = false;
    ergo_batch_head_mode(e, og, &vocab_slice, &skip_head);
    if (force_skip_head) {
        vocab_slice = false;
        skip_head = true;
    } else if (want_argmax) {
        vocab_slice = false;
        skip_head = false;
    }
    if (vocab_slice) {
        for (int i = 0; i < count; i++) {
            const struct ds4_ergo_graph *g = items[i].session->ergo_graph;
            if (!g || !g->tp_vocab_logits || g->tp_vocab_v0 != og->tp_vocab_v0 ||
                g->tp_vocab_nv != og->tp_vocab_nv ||
                g->tp_vocab_v0 > DS4_N_VOCAB || g->tp_vocab_nv > DS4_N_VOCAB - g->tp_vocab_v0) {
                *why = "ergo: sessions take turns (vocabulary slice buffer unavailable)";
                return NULL;
            }
        }
    }
    ds4_ergo_workspace *ws = og->ws;
    if (!skip_head) {
        uint32_t lrows = logit_rows < DS4_TP_BATCH_MAX_ROWS ? logit_rows : DS4_TP_BATCH_MAX_ROWS;
        if (ws->prefill_cap < lrows) lrows = ws->prefill_cap;
        const uint32_t vocab_rows = vocab_slice ? og->tp_vocab_nv : DS4_N_VOCAB;
        const uint64_t bytes = (uint64_t)lrows * vocab_rows * sizeof(float);
        if (!ws->batch_logits || ds4_gpu_tensor_bytes(ws->batch_logits) < bytes) {
            ds4_gpu_tensor_free(ws->batch_logits);
            ws->batch_logits = ds4_gpu_tensor_alloc(bytes);
        }
        if (!ws->batch_logits) {
            *why = "ergo: sessions take turns (batch logits buffer unavailable)";
            return NULL;
        }
    }
    if (want_argmax) {
        const uint64_t abytes = (uint64_t)DS4_TP_BATCH_MAX_ROWS * sizeof(int32_t);
        if (!ws->batch_argmax || ds4_gpu_tensor_bytes(ws->batch_argmax) < abytes) {
            ds4_gpu_tensor_free(ws->batch_argmax);
            ws->batch_argmax = ds4_gpu_tensor_alloc(abytes);
        }
        if (!ws->batch_argmax) {
            *why = "ergo: sessions take turns (batch argmax buffer unavailable)";
            return NULL;
        }
    }
    return og;
}

static struct ds4_ergo_graph *ergo_batch_owner(ds4_decode_item *items, int count, const ds4_engine *e,
                                               bool worker_verify, const char **why) {
    const uint32_t rows = worker_verify
        ? ((uint32_t)count < DS4_TP_BATCH_MAX_ROWS ? (uint32_t)count : DS4_TP_BATCH_MAX_ROWS)
        : ((uint32_t)count < DS4_SESSION_BATCH_ROWS ? (uint32_t)count : DS4_SESSION_BATCH_ROWS);
    return ergo_batch_owner_ex(items, count, e, rows, rows, worker_verify, false, why);
}

static bool ergo_family_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    const char *why = NULL;
    if (!ds4_env_flag("DS4_METAL_ERGO_BATCH_ROWS", true))
        why = "ergo: sessions take turns (DS4_METAL_ERGO_BATCH_ROWS=0)";
    else if (e->tp.active && !ds4_env_flag("DS4_ERGO_TP_BATCH", true))
        why = "ergo: sessions take turns (DS4_ERGO_TP_BATCH=0)";
    else if (e->distributed.role != DS4_DISTRIBUTED_NONE)
        why = "ergo: sessions take turns (a pipeline stage)";
    const struct ds4_ergo_graph *g0 = NULL;
    for (int i = 0; !why && i < count; i++) {
        ds4_session *s = items[i].session;
        const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid)
            why = "a session is distributed, on the CPU or without a valid checkpoint";
        else if (!g || !g->valid || g->failed || g->pos != (uint32_t)s->checkpoint.len ||
                 g->pos >= g->ctx || ((g->tp_world >= 2u) != e->tp.active) ||
                 g->layer_start != 0u || g->layer_end + 1u != DS4_N_LAYER)
            why = "ergo: sessions take turns (session state not eligible)";
        else if (e->tp.active) {
            if (!e->tp.ctx || g->tp_world != ds4_tp_world(e->tp.ctx) ||
                g->tp_rank != (uint32_t)e->tp.rank)
                why = "ergo: sessions take turns (tensor state mismatch)";
            else if (g0 && (g->tp_attn != g0->tp_attn || g->tp_ffn != g0->tp_ffn ||
                            g->tp_kv0 != g0->tp_kv0 || g->tp_nkv != g0->tp_nkv ||
                            g->tp_first != g0->tp_first || g->tp_count != g0->tp_count ||
                            g->tp_dense_c0 != g0->tp_dense_c0 || g->tp_dense_nc != g0->tp_dense_nc ||
                            g->tp_shared_c0 != g0->tp_shared_c0 || g->tp_shared_nc != g0->tp_shared_nc ||
                            g->tp_vocab_v0 != g0->tp_vocab_v0 || g->tp_vocab_nv != g0->tp_vocab_nv))
                why = "ergo: sessions take turns (tensor split mismatch)";
        }
        if (!g0) g0 = g;
    }
    uint32_t span_row0[DS4_TP_BATCH_MAX_ROWS], span_len[DS4_TP_BATCH_MAX_ROWS];
    uint32_t n_spans = 0u;
    bool has_repeats = false;
    if (!why) {
        if (!ergo_batch_analyze_spans(items, count, span_row0, span_len, &n_spans, &has_repeats) ||
            (has_repeats && (!e->tp.active || e->tp.rank <= 0))) {
            why = "ergo: sessions take turns (repeated session in batch)";
        } else if (has_repeats) {
            if (count > (int)DS4_TP_BATCH_MAX_ROWS) {
                why = "ergo: sessions take turns (verify batch exceeds transport row cap)";
            } else {
                for (uint32_t u = 0; !why && u < n_spans; u++) {
                    const struct ds4_ergo_graph *g = items[span_row0[u]].session->ergo_graph;
                    if (g->pos + span_len[u] > g->ctx)
                        why = "ergo: sessions take turns (verify span exceeds context)";
                }
            }
        }
    }
    if (!why) (void)ergo_batch_owner(items, count, e, has_repeats, &why);
    if (why) {
        ds4_session_batch_refused(why);
        return false;
    }
    return true;
}

static bool ergo_span_attend_rows(struct ds4_ergo_graph *const *g, const uint32_t *pos,
                                  const uint32_t *span_row0, const uint32_t *span_len, uint32_t n_spans,
                                  uint32_t n, ds4_ergo_workspace *ws, const ds4_model *mdl,
                                  const ds4_layer_weights *lw, uint32_t il, uint32_t d, uint32_t hd,
                                  uint32_t HK, uint32_t Hr, uint32_t HKr, uint32_t kv0, uint32_t total_heads,
                                  uint32_t win, bool cut) {
    for (uint32_t u = 0u; u < n_spans; u++) {
        const uint32_t r0 = span_row0[u], len = span_len[u];
        struct ds4_ergo_graph *gu = g[r0];
        const uint32_t cap = ergo_layer_kv_cap(il, gu->ctx, gu->prefill_cap);
        const uint32_t kvs = cut && !gu->cache_whole ? HKr : HK;
        const uint32_t kv_off_heads = cut && gu->cache_whole ? kv0 : 0u;
        const bool span_batch_ok = (!win || (cap >= win && len <= cap - win + 1u));
        if (!cut && span_batch_ok) {
            ds4_gpu_tensor *qkv_u = ds4_gpu_tensor_view(ws->qkv,
                (uint64_t)r0 * total_heads * hd * sizeof(float),
                (uint64_t)len * total_heads * hd * sizeof(float));
            ds4_gpu_tensor *q_u = ds4_gpu_tensor_view(ws->q,
                (uint64_t)r0 * Hr * hd * sizeof(float),
                (uint64_t)len * Hr * hd * sizeof(float));
            ds4_gpu_tensor *attn_u = ds4_gpu_tensor_view(ws->attn,
                (uint64_t)r0 * Hr * hd * sizeof(float),
                (uint64_t)len * Hr * hd * sizeof(float));
            ds4_gpu_tensor *rope_u = ds4_gpu_tensor_view(ws->rope,
                (uint64_t)r0 * hd * sizeof(float),
                (uint64_t)len * hd * sizeof(float));
            ds4_ergo_args p = {
                .op = DS4_ERGO_PREP, .dim = d, .rows = len * total_heads,
                .heads = Hr, .kv_heads = HKr, .head_dim = hd,
                .pos = pos[r0], .cap = cap, .window = win,
                .used = 0u, .expert = 0u,
                .kv0 = kv_off_heads, .kv_stride = kvs,
                .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
            };
            bool ok = qkv_u && q_u && attn_u && rope_u &&
                ds4_gpu_ergo_rows_map(&p, q_u, gu->kv[il], qkv_u, mdl->map, mdl->size,
                                      lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                                      lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes,
                                      NULL, rope_u) != 0;
            if (ok) {
                p.op = DS4_ERGO_ATTN;
                p.rows = len * Hr;
                ok = ds4_gpu_ergo_rows_map(&p, attn_u, gu->kv[il], q_u,
                                           NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL) != 0;
            }
            ds4_gpu_tensor_free(qkv_u);
            ds4_gpu_tensor_free(q_u);
            ds4_gpu_tensor_free(attn_u);
            ds4_gpu_tensor_free(rope_u);
            if (!ok) return false;
            continue;
        }
        if (cut && span_batch_ok) {
            bool ok = true;
            for (uint32_t j = 0u; ok && j < len; j++) {
                const uint32_t r = r0 + j;
                ds4_gpu_tensor *q_r = metal_graph_tensor_row_view(ws->q, r, (uint64_t)Hr * hd);
                ds4_gpu_tensor *rope_r = metal_graph_tensor_row_view(ws->rope, r, hd);
                ds4_ergo_args p = {
                    .op = DS4_ERGO_PREP, .dim = d, .rows = total_heads,
                    .heads = Hr, .kv_heads = HKr, .head_dim = hd,
                    .pos = pos[r], .cap = cap, .window = win,
                    .used = n, .expert = r,
                    .kv0 = kv_off_heads, .kv_stride = kvs,
                    .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
                };
                ok = q_r && rope_r &&
                    ds4_gpu_ergo_rows_map(&p, q_r, gu->kv[il], ws->qkv, mdl->map, mdl->size,
                                          lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                                          lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes,
                                          NULL, rope_r) != 0;
                ds4_gpu_tensor_free(q_r);
                ds4_gpu_tensor_free(rope_r);
            }
            if (!ok) return false;
            ds4_gpu_tensor *q_u = ds4_gpu_tensor_view(ws->q,
                (uint64_t)r0 * Hr * hd * sizeof(float),
                (uint64_t)len * Hr * hd * sizeof(float));
            ds4_gpu_tensor *attn_u = ds4_gpu_tensor_view(ws->attn,
                (uint64_t)r0 * Hr * hd * sizeof(float),
                (uint64_t)len * Hr * hd * sizeof(float));
            ds4_ergo_args ap = {
                .op = DS4_ERGO_ATTN, .dim = d, .rows = len * Hr,
                .heads = Hr, .kv_heads = HKr, .head_dim = hd,
                .pos = pos[r0], .cap = cap, .window = win,
                .used = 0u, .expert = 0u,
                .kv0 = kv_off_heads, .kv_stride = kvs,
                .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
            };
            ok = q_u && attn_u &&
                ds4_gpu_ergo_rows_map(&ap, attn_u, gu->kv[il], q_u,
                                      NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL) != 0;
            ds4_gpu_tensor_free(q_u);
            ds4_gpu_tensor_free(attn_u);
            if (!ok) return false;
            continue;
        }
        for (uint32_t j = 0u; j < len; j++) {
            const uint32_t r = r0 + j;
            ds4_gpu_tensor *qkv_r = cut ? NULL : metal_graph_tensor_row_view(ws->qkv, r, (uint64_t)total_heads * hd);
            ds4_gpu_tensor *q_r = metal_graph_tensor_row_view(ws->q, r, (uint64_t)Hr * hd);
            ds4_gpu_tensor *attn_r = metal_graph_tensor_row_view(ws->attn, r, (uint64_t)Hr * hd);
            ds4_gpu_tensor *rope_r = metal_graph_tensor_row_view(ws->rope, r, hd);
            ds4_ergo_args p = {
                .op = DS4_ERGO_PREP, .dim = d, .rows = total_heads,
                .heads = Hr, .kv_heads = HKr, .head_dim = hd,
                .pos = pos[r], .cap = cap, .window = win,
                .used = cut ? n : 0u, .expert = cut ? r : 0u,
                .kv0 = kv_off_heads, .kv_stride = kvs,
                .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
            };
            bool ok = (cut || qkv_r) && q_r && attn_r && rope_r &&
                ds4_gpu_ergo_rows_map(&p, q_r, gu->kv[il], cut ? ws->qkv : qkv_r, mdl->map, mdl->size,
                                      lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                                      lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes,
                                      NULL, rope_r) != 0;
            if (ok) {
                p.op = DS4_ERGO_ATTN;
                p.rows = Hr;
                p.used = 0u;
                p.expert = 0u;
                ok = ds4_gpu_ergo_rows_map(&p, attn_r, gu->kv[il], q_r,
                                           NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL) != 0;
            }
            ds4_gpu_tensor_free(qkv_r);
            ds4_gpu_tensor_free(q_r);
            ds4_gpu_tensor_free(attn_r);
            ds4_gpu_tensor_free(rope_r);
            if (!ok) return false;
        }
    }
    return true;
}

static bool ergo_batch_rows_step(ds4_decode_item *items, uint32_t n, ds4_engine *e,
                                 struct ds4_ergo_graph *og, ds4_ergo_workspace *ws,
                                 const uint32_t *span_row0, const uint32_t *span_len,
                                 const uint32_t *span_cap_off, uint32_t n_spans,
                                 bool force_skip_head, bool spec_mode, bool gpu_argmax) {
    if (n == 0u || n > DS4_TP_BATCH_MAX_ROWS || n > ws->prefill_cap) return false;
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, H = DS4_N_HEAD, HK = DS4_N_HEAD_KV;
    const uint32_t V = DS4_N_VOCAB;
    const bool tp = og->tp_world >= 2u;
    const bool cut = tp && og->tp_attn;
    const uint32_t HKr = cut ? og->tp_nkv : HK;
    const uint32_t Hr = HKr * (H / HK);
    const uint32_t kv0 = cut ? og->tp_kv0 : 0u;
    const uint32_t h0 = kv0 * (H / HK);
    const uint32_t total_heads = Hr + 2u * HKr;
    const bool bf16_gates = tp && ergo_tp_big_gate_bf16(e);
    const ergo_tp_slot whole_slot = { og->tp_bounce_out, og->tp_bounce_in };
    const bool attn_big = cut && n > 1u && !ergo_tp_batch_rows(og, n);
    const bool fast16 = ds4_env_flag("DS4_ERGO_BATCH_FAST16", true);
    const char *attn_batch_env = getenv("DS4_ERGO_ATTN_BATCH");
    const bool attn_batch_force = attn_batch_env && ds4_env_flag("DS4_ERGO_ATTN_BATCH", true);
    const bool attn_batch_allow = !attn_batch_env || attn_batch_force;
    const bool fused_qkv = ergo_qkv_fused_wanted(e, d, Hr * hd, HKr * hd, n);
    const bool batch_flush = !tp && ds4_env_flag("DS4_ERGO_BATCH_FLUSH", true);
    bool vocab_slice = false, skip_head = false;
    ergo_batch_head_mode(e, og, &vocab_slice, &skip_head);
    if (force_skip_head) {
        vocab_slice = false;
        skip_head = true;
    } else if (spec_mode) {
        vocab_slice = false;
        skip_head = false;
    }
    struct ds4_ergo_graph *g[DS4_TP_BATCH_MAX_ROWS];
    ds4_gpu_tensor *logits[DS4_TP_BATCH_MAX_ROWS];
    uint32_t pos[DS4_TP_BATCH_MAX_ROWS];
    uint32_t max_pos = 0u;
    if (span_row0) {
        for (uint32_t u = 0u; u < n_spans; u++) {
            const uint32_t r0 = span_row0[u], len = span_len[u];
            struct ds4_ergo_graph *gu = items[r0].session->ergo_graph;
            for (uint32_t j = 0u; j < len; j++) {
                const uint32_t r = r0 + j;
                g[r] = gu;
                pos[r] = gu->pos + (span_cap_off ? span_cap_off[u] : 0u) + j;
                if (pos[r] > max_pos) max_pos = pos[r];
                logits[r] = gu->head;
                if ((uint32_t)items[r].token >= V) return false;
                if (!ergo_read_token_embd(mdl, w->token_embd->abs_offset + (uint64_t)(uint32_t)items[r].token * d * 4u,
                                          (uint64_t)d * 4u, ws->emb_host + (size_t)r * d))
                    return false;
            }
        }
    } else {
        for (uint32_t r = 0; r < n; r++) {
            g[r] = items[r].session->ergo_graph;
            pos[r] = g[r]->pos;
            if (pos[r] > max_pos) max_pos = pos[r];
            logits[r] = g[r]->head;
            if ((uint32_t)items[r].token >= V) return false;
            if (!ergo_read_token_embd(mdl, w->token_embd->abs_offset + (uint64_t)(uint32_t)items[r].token * d * 4u,
                                      (uint64_t)d * 4u, ws->emb_host + (size_t)r * d))
                return false;
        }
    }
    if (!ds4_gpu_tensor_write(ws->state, 0, ws->emb_host, (uint64_t)n * d * sizeof(float))) return false;
    ergo_fill_rope(ws->emb_host, pos, n, hd);
    if (!ds4_gpu_tensor_write(ws->rope, 0, ws->emb_host, (uint64_t)n * hd * sizeof(float)))
        return false;
    for (uint32_t r = 0; r < n; r++) {
        if (g[r]->df_keep_pending && !ergo_keep_flush_in_cb(g[r]))
            return false;
    }

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *lw = &w->layer[il];
        const uint64_t qkv_row_bytes = ergo_dense_row_bytes(lw->attn_qkv);
        const uint32_t win = ergo_layer_is_sliding(il) ? DS4_N_SWA : 0u;
        if (!ergo_rows_map_call(DS4_ERGO_NORM, n, d, ws->norm, NULL, ws->state,
                                mdl, lw->attn_norm, NULL, NULL, NULL, 0u, 0u))
            return false;
        if (!cut) {
            if (!ds4_gpu_ergo_project_map(ws->qkv, mdl->map, mdl->size, lw->attn_qkv->abs_offset,
                                          lw->attn_qkv->bytes, ws->norm, lw->attn_qkv->type,
                                          d, total_heads * hd, n))
                return false;
        } else {
            const uint64_t q_off = lw->attn_qkv->abs_offset + (uint64_t)h0 * hd * qkv_row_bytes;
            const uint64_t k_off = lw->attn_qkv->abs_offset + (uint64_t)(H + kv0) * hd * qkv_row_bytes;
            const uint64_t v_off = lw->attn_qkv->abs_offset + (uint64_t)(H + HK + kv0) * hd * qkv_row_bytes;
            const bool qkv_fused_ok = lw->attn_qkv->type == DS4_TENSOR_BF16 && fused_qkv &&
                ds4_gpu_ergo_project_qkv_map(ws->qkv, mdl->map, mdl->size, q_off, k_off, v_off,
                                             ws->norm, d, Hr * hd, HKr * hd, n) != 0;
            if (!qkv_fused_ok) {
                const uint64_t q_out_bytes = (uint64_t)n * Hr * hd * sizeof(float);
                const uint64_t k_out_bytes = (uint64_t)n * HKr * hd * sizeof(float);
                ds4_gpu_tensor *qv = ds4_gpu_tensor_view(ws->qkv, 0u, q_out_bytes);
                ds4_gpu_tensor *kv = ds4_gpu_tensor_view(ws->qkv, q_out_bytes, k_out_bytes);
                ds4_gpu_tensor *vv = ds4_gpu_tensor_view(ws->qkv, q_out_bytes + k_out_bytes, k_out_bytes);
                if (n >= 9u) ds4_gpu_core_mm_same_input(1);
                const bool qkv_ok = qv && kv && vv &&
                    ds4_gpu_ergo_project_map(qv, mdl->map, mdl->size, q_off,
                                             (uint64_t)Hr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                             d, Hr * hd, n) &&
                    ds4_gpu_ergo_project_map(kv, mdl->map, mdl->size, k_off,
                                             (uint64_t)HKr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                             d, HKr * hd, n) &&
                    ds4_gpu_ergo_project_map(vv, mdl->map, mdl->size, v_off,
                                             (uint64_t)HKr * hd * qkv_row_bytes, ws->norm, lw->attn_qkv->type,
                                             d, HKr * hd, n);
                if (n >= 9u) ds4_gpu_core_mm_same_input(0);
                ds4_gpu_tensor_free(qv);
                ds4_gpu_tensor_free(kv);
                ds4_gpu_tensor_free(vv);
                if (!qkv_ok) return false;
            }
        }
        if (span_row0) {
            if (!ergo_span_attend_rows(g, pos, span_row0, span_len, n_spans, n, ws, mdl, lw,
                                       il, d, hd, HK, Hr, HKr, kv0, total_heads, win, cut))
                return false;
        } else {
            bool attn_done = false;
            if (n <= DS4_SESSION_BATCH_ROWS &&
                attn_batch_allow && (attn_batch_force || win != 0u || max_pos < 512u || n >= 12u)) {
                ds4_gpu_ergo_attn_row arows[DS4_SESSION_BATCH_ROWS];
                for (uint32_t r = 0u; r < n; r++) {
                    arows[r].kv = g[r]->kv[il];
                    arows[r].pos = pos[r];
                    arows[r].cap = ergo_layer_kv_cap(il, g[r]->ctx, g[r]->prefill_cap);
                    arows[r].kv0 = cut && g[r]->cache_whole ? kv0 : 0u;
                    arows[r].kv_stride = cut && !g[r]->cache_whole ? HKr : HK;
                }
                attn_done = ds4_gpu_ergo_attn_batch_map(
                    arows, n, Hr, HKr, hd, win, cut, DS4_RMS_EPS,
                    ws->q, ws->attn, ws->qkv, ws->rope,
                    mdl->map, mdl->size,
                    lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                    lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes) != 0;
            }
            if (!attn_done) {
                for (uint32_t r = 0; r < n; r++) {
                    const uint32_t cap = ergo_layer_kv_cap(il, g[r]->ctx, g[r]->prefill_cap);
                    const uint32_t kvs = cut && !g[r]->cache_whole ? HKr : HK;
                    const uint32_t kv_off_heads = cut && g[r]->cache_whole ? kv0 : 0u;
                    ds4_gpu_tensor *qkv_r = cut ? NULL : metal_graph_tensor_row_view(ws->qkv, r, (uint64_t)total_heads * hd);
                    ds4_gpu_tensor *q_r = metal_graph_tensor_row_view(ws->q, r, (uint64_t)Hr * hd);
                    ds4_gpu_tensor *attn_r = metal_graph_tensor_row_view(ws->attn, r, (uint64_t)Hr * hd);
                    ds4_gpu_tensor *rope_r = metal_graph_tensor_row_view(ws->rope, r, hd);
                    ds4_ergo_args p = {
                        .op = DS4_ERGO_PREP, .dim = d, .rows = total_heads,
                        .heads = Hr, .kv_heads = HKr, .head_dim = hd,
                        .pos = pos[r], .cap = cap, .window = win,
                        .used = cut ? n : 0u, .expert = cut ? r : 0u,
                        .kv0 = kv_off_heads, .kv_stride = kvs,
                        .eps = DS4_RMS_EPS, .theta = DS4_ROPE_FREQ_BASE,
                    };
                    bool ok = (cut || qkv_r) && q_r && attn_r && rope_r &&
                        ds4_gpu_ergo_rows_map(&p, q_r, g[r]->kv[il], cut ? ws->qkv : qkv_r, mdl->map, mdl->size,
                                              lw->attn_q_norm->abs_offset, lw->attn_q_norm->bytes,
                                              lw->attn_k_norm->abs_offset, lw->attn_k_norm->bytes,
                                              NULL, rope_r) != 0;
                    if (ok) {
                        p.op = DS4_ERGO_ATTN;
                        p.rows = Hr;
                        p.used = 0u;
                        p.expert = 0u;
                        ok = ds4_gpu_ergo_rows_map(&p, attn_r, g[r]->kv[il], q_r,
                                                   NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL) != 0;
                    }
                    ds4_gpu_tensor_free(qkv_r);
                    ds4_gpu_tensor_free(q_r);
                    ds4_gpu_tensor_free(attn_r);
                    ds4_gpu_tensor_free(rope_r);
                    if (!ok) return false;
                }
            }
        }
        if (!cut) {
            if (!ds4_gpu_ergo_project_map(ws->branch, mdl->map, mdl->size, lw->attn_output->abs_offset,
                                          lw->attn_output->bytes, ws->attn, lw->attn_output->type,
                                          H * hd, d, n))
                return false;
        } else {
            ds4_gpu_tensor *part = attn_big
                ? (bf16_gates ? ws->branch : whole_slot.out)
                : ergo_tp_partial(og, il, DS4_TP_GATE_ATTN, n);
            const ds4_ergo_tp_pack *pack = (const ds4_ergo_tp_pack *)e->tp.pack;
            const bool proj_ok = part && (pack && pack->attn_split && pack->attn_output[il]
                ? ds4_gpu_ergo_project_tensor(part, pack->attn_output[il], ws->attn,
                                              lw->attn_output->type, Hr * hd, d, n) != 0
                : ds4_gpu_ergo_project_slice_map(part, mdl->map, mdl->size, lw->attn_output->abs_offset,
                                                 lw->attn_output->bytes, ws->attn, lw->attn_output->type,
                                                 H * hd, h0 * hd, Hr * hd, d, d, 0u, n) != 0);
            if (!proj_ok) return false;
            if (attn_big) {
                uint64_t attn_seq = 0u;
                if (!ergo_tp_big_kick(og, il, DS4_TP_GATE_ATTN, n, part, whole_slot, bf16_gates, &attn_seq) ||
                    !ergo_tp_big_finish(og, attn_seq, n, ws->branch, whole_slot, bf16_gates))
                    return false;
            } else if (!ergo_tp_f32_gate(og, il, DS4_TP_GATE_ATTN, n, ws->branch)) {
                return false;
            }
        }
        for (uint32_t r = 0; r < n; r++) {
            if (!ds4_steering_on(&g[r]->steer, true)) continue;
            ds4_gpu_tensor *row = metal_graph_tensor_row_view(ws->branch, r, d);
            const bool ok = row && ds4_steering_apply(&g[r]->steer, row, il, 1u, true, false);
            ds4_gpu_tensor_free(row);
            if (!ok) return false;
        }
        if (!ergo_rows_map_call(DS4_ERGO_MIX, n, d, ws->state, ws->state, ws->branch,
                                mdl, lw->post_attention_norm, lw->attn_residual, NULL, NULL, 0u, 0u))
            return false;
        uint64_t ffn_seq = 0u;
        bool ffn_dual = false;
        if (!ergo_ffn_stage_compute_ex(og, ws, e, il, n, false, ws->state, ws->shared,
                                       whole_slot, bf16_gates, fast16, fast16, !spec_mode,
                                       &ffn_seq, &ffn_dual))
            return false;
        if (ffn_seq &&
            !ergo_ffn_tp_finish(og, ws, e, il, n, ws->shared, whole_slot, bf16_gates, ffn_seq, ffn_dual))
            return false;
        for (uint32_t r = 0; r < n; r++) {
            if (!ds4_steering_on(&g[r]->steer, false)) continue;
            ds4_gpu_tensor *row = metal_graph_tensor_row_view(ws->branch, r, d);
            const bool ok = row && ds4_steering_apply(&g[r]->steer, row, il, 1u, false, false);
            ds4_gpu_tensor_free(row);
            if (!ok) return false;
        }
        if (!ergo_rows_map_call(DS4_ERGO_MIX, n, d, ws->state, ws->state, ws->branch,
                                mdl, lw->post_ffw_norm, lw->ffn_residual, NULL, NULL, 0u, 0u))
            return false;
        if (span_row0) {
            if (spec_mode) {
                for (uint32_t u = 0u; u < n_spans; u++) {
                    struct ds4_ergo_graph *gu = g[span_row0[u]];
                    if (!gu->df.dw || (gu->tp_world >= 2u && gu->tp_rank != 0u)) continue;
                    ds4_gpu_tensor *srows = ds4_gpu_tensor_view(ws->state,
                        (uint64_t)span_row0[u] * d * sizeof(float),
                        (uint64_t)span_len[u] * d * sizeof(float));
                    const uint32_t coff = span_cap_off ? span_cap_off[u] : 0u;
                    const bool ok = srows && ds4_dflash_draft_capture(&gu->df, il, srows, 1u, coff, span_len[u]);
                    ds4_gpu_tensor_free(srows);
                    if (!ok) return false;
                }
            }
        } else {
            for (uint32_t r = 0; r < n; r++) {
                if (!g[r]->df.dw || (g[r]->tp_world >= 2u && g[r]->tp_rank != 0u)) continue;
                ds4_gpu_tensor *row = metal_graph_tensor_row_view(ws->state, r, d);
                const bool ok = row && ds4_dflash_draft_capture(&g[r]->df, il, row, 1u, 0u, 1u);
                ds4_gpu_tensor_free(row);
                if (!ok) return false;
            }
        }
        if (batch_flush && (il & 7u) == 7u && il + 1u < DS4_N_LAYER &&
            ds4_gpu_commands_active() && !ds4_gpu_flush_commands())
            return false;
    }

    if (!span_row0) {
        for (uint32_t r = 0; r < n; r++) {
            if (g[r]->df.dw && (g[r]->tp_world < 2u || g[r]->tp_rank == 0u) &&
                !ds4_dflash_draft_commit(&g[r]->df, pos[r], 0u, 1u))
                return false;
        }
    }

    if (!skip_head) {
        if (!ergo_rows_map_call(DS4_ERGO_NORM, n, d, ws->norm, NULL, ws->state,
                                mdl, w->output_norm, NULL, NULL, NULL, 0u, 0u))
            return false;
        if (vocab_slice) {
            const uint64_t row_bytes = (uint64_t)d * 2u;
            const uint64_t off = w->output->abs_offset + (uint64_t)og->tp_vocab_v0 * row_bytes;
            const uint64_t bytes = (uint64_t)og->tp_vocab_nv * row_bytes;
            const uint64_t slice_bytes = (uint64_t)og->tp_vocab_nv * sizeof(float);
            if (!ds4_gpu_ergo_project_map(ws->batch_logits, mdl->map, mdl->size, off, bytes,
                                          ws->norm, DS4_TENSOR_BF16, d, og->tp_vocab_nv, n))
                return false;
            for (uint32_t r = 0; r < n; r++) {
                if (!ds4_gpu_tensor_copy(g[r]->tp_vocab_logits, 0, ws->batch_logits,
                                         (uint64_t)r * slice_bytes, slice_bytes))
                    return false;
            }
        } else if (gpu_argmax) {
            if (!ds4_gpu_ergo_project_map(ws->batch_logits, mdl->map, mdl->size, w->output->abs_offset,
                                          w->output->bytes, ws->norm, DS4_TENSOR_BF16, d, V, n) ||
                !ds4_gpu_core_argmax_rows_tensor(ws->batch_argmax, ws->batch_logits, V, n))
                return false;
        } else {
            if (!ds4_gpu_ergo_project_map(ws->batch_logits, mdl->map, mdl->size, w->output->abs_offset,
                                          w->output->bytes, ws->norm, DS4_TENSOR_BF16, d, V, n) ||
                !ds4_rows_logits_copy(logits, ws->batch_logits, n))
                return false;
        }
    }
    if (tp && !spec_mode) g_ergo_batch_tp_steps++;
    return true;
}

static bool ergo_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                     const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
                                     ds4_batch_paths *paths) {
    (void)prefill_prompt; (void)prefill_rows;
    const char *why = NULL;
    uint32_t span_row0[DS4_TP_BATCH_MAX_ROWS], span_len[DS4_TP_BATCH_MAX_ROWS];
    uint32_t n_spans = 0u;
    bool has_repeats = false;
    const bool spans_ok = !prefill &&
        ergo_batch_analyze_spans(items, count, span_row0, span_len, &n_spans, &has_repeats);
    const bool worker_verify = spans_ok && has_repeats && e->tp.active && e->tp.rank > 0;
    struct ds4_ergo_graph *og = (!prefill && spans_ok && (!has_repeats || worker_verify))
        ? ergo_batch_owner(items, count, e, worker_verify, &why) : NULL;
    ds4_ergo_workspace *ws = og ? og->ws : NULL;
    bool ok = og != NULL && ws != NULL;
    bool vocab_slice = false, skip_head = false;
    if (ok) {
        ergo_batch_head_mode(e, og, &vocab_slice, &skip_head);
        if (worker_verify) {
            vocab_slice = false;
            skip_head = true;
        }
    }
    bool gpu_argmax = false;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (ok && !skip_head && !vocab_slice && !worker_verify &&
        count <= (int)DS4_SESSION_BATCH_ROWS && ds4_batch_gpu_argmax_wanted(items, count, e)) {
        const uint64_t abytes = (uint64_t)DS4_TP_BATCH_MAX_ROWS * sizeof(int32_t);
        if (!ws->batch_argmax || ds4_gpu_tensor_bytes(ws->batch_argmax) < abytes) {
            ds4_gpu_tensor_free(ws->batch_argmax);
            ws->batch_argmax = ds4_gpu_tensor_alloc(abytes);
        }
        gpu_argmax = ws->batch_argmax != NULL;
    }
#endif
    bool prev_ended = false;
    const int step_cap = worker_verify ? count : (int)DS4_SESSION_BATCH_ROWS;
    for (int off = 0; ok && off < count; off += step_cap) {
        if (off > 0 && !prev_ended && (!ergo_fence(e) || !ds4_gpu_begin_commands())) {
            ok = false;
            break;
        }
        const uint32_t m = (uint32_t)(count - off < step_cap ? count - off : step_cap);
        const bool tp_window = ergo_tp_window_wanted(og, m, 0u, DS4_N_LAYER - 1u);
        if (tp_window && !ergo_tp_window_begin(og, m, 0u, DS4_N_LAYER - 1u)) {
            ok = false;
            break;
        }
        ok = ergo_batch_rows_step(items + off, m, e, og, ws,
                                  worker_verify ? span_row0 : NULL, worker_verify ? span_len : NULL,
                                  NULL, worker_verify ? n_spans : 0u, worker_verify, false, gpu_argmax);
        prev_ended = false;
        if (tp_window) {
            if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            if (!ok) (void)ds4_gpu_synchronize();
            if (!ergo_tp_window_end()) ok = false;
            if (ok && off + (int)m < count && !ds4_gpu_synchronize()) ok = false;
            if (ok && !ds4_gpu_begin_commands()) ok = false;
            prev_ended = true;
        }
    }
    if (ok) {
        paths->decode_logits = skip_head ? DS4_BATCH_LOGITS_MISSING
            : (vocab_slice || gpu_argmax) ? DS4_BATCH_LOGITS_FAMILY : DS4_BATCH_LOGITS_HOST;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        paths->decode_gpu_argmax = gpu_argmax;
#endif
    }
    paths->native_rows = ok;
    return ok;
}

typedef struct {
    ergo_window_ctx ctx;
    ds4_spec_greedy_round round;
    int32_t argmax[DS4_SPEC_WINDOW_MAX];
    uint32_t done;
    uint64_t shared_rows;
    double target_s;
    bool via_eval_batch;
} ergo_wide_member;

typedef struct {
    ergo_wide_member *member;
    uint32_t rows;
} ergo_wide_span;

static bool ergo_wide_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    ergo_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_ergo_graph *g = s->ergo_graph;
    (void)next;
    if (!g || !g->win_logits || kept == 0u || kept > ran || ran > g->win_rows) return false;
    if (!ds4_gpu_tensor_read(g->win_logits, (uint64_t)(kept - 1u) * DS4_N_VOCAB * sizeof(float),
                             s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float)))
        return false;
    g->pos = pos + kept;
    g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
    if ((!g->tp_attn || g->cache_whole) && g->full_pos == pos) g->full_pos = g->pos;
    else if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = false;
    s->checkpoint_valid = true;
    ds4_session_discard_deferred_logits(s);
    if (s->engine && s->engine->tp.active && s->engine->tp.rank == 0 && kept < ran &&
        !ds4_tp_send_rewind(s->engine->tp.ctx, s->tp_session_id, (int)(pos + kept)))
        return false;
    if (!g->df.dw) return true;
    const bool committed = (ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0) &&
                           ds4_dflash_draft_commit(&g->df, pos, 0u, kept);
    if (committed) return ds4_gpu_end_commands() != 0;
    (void)ds4_gpu_synchronize();
    return false;
}

static bool ergo_wide_group(struct ds4_ergo_graph *og, ds4_ergo_workspace *ws, ds4_engine *e,
                            const ergo_wide_span *spans, uint32_t n_spans, uint32_t rows) {
    const uint32_t V = DS4_N_VOCAB;
    const bool tp = e->tp.active && og->tp_world >= 2u;
    if (n_spans == 0u || n_spans > DS4_SESSION_BATCH_ROWS || rows == 0u ||
        rows > DS4_TP_BATCH_MAX_ROWS || rows > ws->prefill_cap || (tp && rows > og->prefill_cap))
        return false;
    if (tp && rows <= n_spans) {
        ds4_decode_item one_items[DS4_SESSION_BATCH_ROWS];
        for (uint32_t u = 0u; u < n_spans; u++) {
            ergo_wide_member *m = spans[u].member;
            if (spans[u].rows != 1u || m->round.rows != 1u) return false;
            one_items[u] = (ds4_decode_item){ m->ctx.s, m->round.tokens[0] };
        }
        char berr[160] = "";
        if (ds4_sessions_eval_batch(one_items, (int)n_spans, berr, sizeof(berr)) != 0) return false;
        const uint64_t v_bytes = (uint64_t)V * sizeof(float);
        for (uint32_t u = 0u; u < n_spans; u++) {
            ergo_wide_member *m = spans[u].member;
            ds4_session *s = m->ctx.s;
            m->argmax[0] = ds4_session_argmax(s);
            if (m->argmax[0] < 0) return false;
            if (s->batch_argmax_valid) {
                if (!ws->batch_logits ||
                    !ds4_gpu_tensor_read(ws->batch_logits, (uint64_t)u * v_bytes, s->logits, v_bytes))
                    return false;
                ds4_session_publish_batch_host_logits(s);
            }
        }
        return true;
    }
    ds4_decode_item row_items[DS4_TP_BATCH_MAX_ROWS];
    ds4_tp_batch_item wire[DS4_TP_BATCH_MAX_ROWS];
    uint32_t span_row0[DS4_SESSION_BATCH_ROWS];
    uint32_t span_len[DS4_SESSION_BATCH_ROWS];
    uint32_t span_cap_off[DS4_SESSION_BATCH_ROWS];
    uint32_t row = 0u;
    for (uint32_t u = 0u; u < n_spans; u++) {
        ergo_wide_member *m = spans[u].member;
        span_row0[u] = row;
        span_len[u] = spans[u].rows;
        span_cap_off[u] = m->done;
        for (uint32_t j = 0u; j < spans[u].rows; j++) {
            const int tok = m->round.tokens[m->done + j];
            row_items[row] = (ds4_decode_item){ m->ctx.s, tok };
            wire[row] = (ds4_tp_batch_item){ .session_id = m->ctx.s->tp_session_id, .token = tok };
            row++;
        }
    }
    if (row != rows) return false;
    if (tp && !ds4_tp_send_eval_batch(e->tp.ctx, wire, rows)) return false;
#if defined(__APPLE__)
    const uint32_t tp_exec = tp ? ds4_tp_batch_rows_descriptor(NULL, (int)rows, e) : 0u;
    const bool session_batch_mode = tp &&
        !ds4_tp_batch_coherent_gates_wanted(NULL, (int)rows, e, NULL, tp_exec);
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(1);
#endif
    bool ok = ds4_gpu_wait_committed() != 0 && ds4_gpu_begin_commands() != 0;
    const bool tp_window = ok && ergo_tp_window_wanted(og, rows, 0u, DS4_N_LAYER - 1u);
    if (tp_window && !ergo_tp_window_begin(og, rows, 0u, DS4_N_LAYER - 1u)) ok = false;
    if (ok) {
        ok = ergo_batch_rows_step(row_items, rows, e, og, ws, span_row0, span_len, span_cap_off,
                                  n_spans, false, true, true);
    }
    const uint64_t v_bytes = (uint64_t)V * sizeof(float);
    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        const ergo_wide_member *m = spans[u].member;
        struct ds4_ergo_graph *mg = m->ctx.s->ergo_graph;
        ds4_gpu_tensor *dst = m->round.rows == 1u ? mg->head : mg->win_logits;
        ok = ds4_gpu_tensor_copy(dst, (uint64_t)m->done * v_bytes, ws->batch_logits,
                                 (uint64_t)span_row0[u] * v_bytes, (uint64_t)span_len[u] * v_bytes) != 0;
        if (ok && m->round.rows == 1u && mg->df.dw)
            ok = ds4_dflash_draft_commit(&mg->df, m->round.pos, 0u, 1u);
    }
    if (ok && ds4_gpu_commands_active()) ok = ds4_gpu_end_commands() != 0;
    if (!ok) (void)ds4_gpu_synchronize();
    if (tp_window && !ergo_tp_window_end()) ok = false;
#if defined(__APPLE__)
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(0);
#endif
    if (tp) {
        char ack_err[160] = "";
        if (!ds4_tp_leader_wait_command_ack(e->tp.ctx, 0, "spec wide batch", ack_err, sizeof(ack_err))) ok = false;
    }
    int32_t winners[DS4_TP_BATCH_MAX_ROWS];
    ok = ok && ds4_gpu_tensor_read(ws->batch_argmax, 0, winners, (uint64_t)rows * sizeof(int32_t)) != 0;
    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        ergo_wide_member *m = spans[u].member;
        ds4_session *s = m->ctx.s;
        memcpy(m->argmax + m->done, winners + span_row0[u], (size_t)span_len[u] * sizeof(int32_t));
        if (m->round.rows == 1u)
            ok = ds4_gpu_tensor_read(s->ergo_graph->head, 0, s->logits, v_bytes) != 0;
    }
    if (ok && tp) g_ergo_batch_tp_steps++;
    return ok;
}

static uint32_t ergo_wide_win_rows(const struct ds4_ergo_graph *g) {
    const uint32_t max_rows = g->df.dw->sample_from_anchor ? g->df.dw->block_size + 1u : g->df.dw->block_size;
    uint32_t win_rows = max_rows < g->win_rows ? max_rows : g->win_rows;
    if (g->df.feat_cap < win_rows) win_rows = g->df.feat_cap;
    if (DS4_SPEC_WINDOW_CHUNK < win_rows) win_rows = DS4_SPEC_WINDOW_CHUNK;
    return win_rows;
}

static int ergo_family_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                       ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                       char *err, size_t errlen) {
    const uint32_t want_world = e && e->tp.active && e->tp.ctx ? ds4_tp_world(e->tp.ctx) : 0u;
    if (!items || !e || !accepted || !n_accepted || count < 2 || count > (int)DS4_SESSION_BATCH_ROWS || stride < 1 ||
        e->backend != DS4_BACKEND_METAL || e->ssd_streaming ||
        (e->tp.active && (e->tp.rank != 0 || want_world < 2u || !ds4_env_flag("DS4_ERGO_TP_BATCH", true))) ||
        e->distributed.role != DS4_DISTRIBUTED_NONE ||
        !ds4_env_flag("DS4_ERGO_SPEC_WIDE", true) || !ds4_env_flag("DS4_METAL_ERGO_BATCH_ROWS", true) ||
        !ergo_engine_drafts(e))
        return DS4_BATCH_ROWS_REFUSED;
    const struct ds4_ergo_graph *g0 = items[0].session ? items[0].session->ergo_graph : NULL;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        const struct ds4_ergo_graph *g = s ? s->ergo_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid ||
            s->spec_sampling || s->spec_next_held || s->spec_held.cb ||
            !g || !g->valid || g->failed || g->pos != (uint32_t)s->checkpoint.len || g->pos >= g->ctx ||
            g->tp_world != want_world ||
            (want_world && (g->tp_rank != 0u || !g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in ||
                            !g0 || g->tp_attn != g0->tp_attn || g->tp_ffn != g0->tp_ffn ||
                            g->tp_kv0 != g0->tp_kv0 || g->tp_nkv != g0->tp_nkv ||
                            g->tp_first != g0->tp_first || g->tp_count != g0->tp_count ||
                            g->tp_dense_c0 != g0->tp_dense_c0 || g->tp_dense_nc != g0->tp_dense_nc ||
                            g->tp_shared_c0 != g0->tp_shared_c0 || g->tp_shared_nc != g0->tp_shared_nc)) ||
            g->layer_start != 0u || g->layer_end + 1u != DS4_N_LAYER ||
            !ergo_dspark_drafts(s) || !g->win_logits || g->win_rows < 2u || g->df.feat_cap < 2u)
            return DS4_BATCH_ROWS_REFUSED;
        for (int k = 0; k < i; k++)
            if (items[k].session == s) return DS4_BATCH_ROWS_REFUSED;
    }
    const char *why = NULL;
    struct ds4_ergo_graph *og = ergo_batch_owner_ex(items, count, e, 2u, DS4_TP_BATCH_MAX_ROWS, false, true, &why);
    if (!og || !og->ws) return DS4_BATCH_ROWS_REFUSED;
    ds4_ergo_workspace *ws = og->ws;
    uint32_t R = ws->prefill_cap < DS4_TP_BATCH_MAX_ROWS ? ws->prefill_cap : DS4_TP_BATCH_MAX_ROWS;
    if (want_world && og->prefill_cap < R) R = og->prefill_cap;
    if (R < 2u) return DS4_BATCH_ROWS_REFUSED;

    ergo_wide_member members[DS4_SESSION_BATCH_ROWS] = {0};
    uint32_t max_win_rows = 1u;
    const uint32_t fair_rows = (uint32_t)count > 0u && R >= 2u * (uint32_t)count
        ? R / (uint32_t)count : 2u;
    for (int i = 0; i < count; i++) {
        ergo_wide_member *m = &members[i];
        ds4_session *s = items[i].session;
        const struct ds4_ergo_graph *g = s->ergo_graph;
        m->ctx.s = s;
        uint32_t win_rows = ergo_wide_win_rows(g);
        if (fair_rows < win_rows) win_rows = fair_rows;
        if (want_world && R < win_rows) win_rows = R;
        if (win_rows > max_win_rows) max_win_rows = win_rows;
        const ds4_spec_window_ops ops = {
            .chunk = win_rows,
            .steps_alone = true,
            .by_cost = true,
            .block_drafts = true,
            .guard = true,
            .keep = ergo_wide_keep,
            .draft = ergo_window_draft,
        };
        ds4_spec_greedy_prepare(s, &ops, &m->ctx, items[i].token, g->pos, g->ctx, win_rows, stride, &m->round);
    }
    bool ok = true;
    uint32_t native_groups = 0u, native_proposals = 0u, remaining = 0u;
    for (int i = 0; i < count; i++) remaining += members[i].round.rows;
    if (want_world && remaining <= (uint32_t)count) return DS4_BATCH_ROWS_REFUSED;
    if (!ergo_batch_owner_ex(items, count, e, remaining < R ? remaining : R, remaining < R ? remaining : R,
                             false, true, &why))
        return DS4_BATCH_ROWS_REFUSED;

    for (int first = 0; ok && first < count;) {
        const uint32_t limit = (remaining == R + 1u && (!want_world || R > max_win_rows)) ? R - 1u : R;
        ergo_wide_span spans[DS4_SESSION_BATCH_ROWS];
        uint32_t rows = 0u, n = 0u, proposals = 0u;
        for (int i = first; i < count && rows < limit; i++) {
            ergo_wide_member *m = &members[i];
            uint32_t take = m->round.rows - m->done;
            if (!take) continue;
            if (want_world) {
                if (rows > 0u && rows + take > limit) break;
                if (remaining > limit && rows > n && take > 1u) {
                    const uint32_t rem_after = remaining - rows - take;
                    uint32_t rem_multi = 0u;
                    for (int k = i + 1; k < count; k++) {
                        if (members[k].round.rows - members[k].done > 1u) rem_multi++;
                    }
                    const uint32_t min_rem_groups = (rem_after + R - 1u) / R;
                    if (rem_after > 0u && rem_multi < min_rem_groups) break;
                }
            } else {
                uint32_t room = limit - rows;
                if (!rows && i + 1 < count && limit > 1u) {
                    const uint32_t next = members[i + 1].round.rows - members[i + 1].done;
                    const uint32_t reserve = next < limit / 2u ? next : limit / 2u;
                    room -= reserve;
                }
                if (take > room) take = room;
            }
            spans[n++] = (ergo_wide_span){ m, take };
            rows += take;
            if (m->round.rows > 1u) proposals += take - (m->done == 0u ? 1u : 0u);
        }
        if (n == 0u) { ok = false; break; }
        const bool via_eval_batch = want_world && rows <= n;
        const double started = now_sec();
        ok = ergo_wide_group(og, ws, e, spans, n, rows);
        const double elapsed = now_sec() - started;
        remaining -= rows;
        if (ok && n > 1u) {
            native_groups++;
            native_proposals += proposals;
        }
        for (uint32_t u = 0u; ok && u < n; u++) {
            ergo_wide_member *m = spans[u].member;
            if (n > 1u) m->shared_rows |= ((UINT64_C(1) << spans[u].rows) - 1u) << m->done;
            m->done += spans[u].rows;
            m->round.forwards++;
            m->target_s += elapsed;
            if (via_eval_batch) m->via_eval_batch = true;
        }
        while (ok && first < count && members[first].done == members[first].round.rows) first++;
    }
    uint32_t kept = 0u, native_kept = 0u;
    for (int i = 0; ok && i < count; i++) {
        ergo_wide_member *m = &members[i];
        ds4_session *s = m->ctx.s;
        struct ds4_ergo_graph *g = s->ergo_graph;
        const uint32_t win_rows = ergo_wide_win_rows(g);
        const ds4_spec_window_ops ops = {
            .chunk = win_rows,
            .steps_alone = true,
            .by_cost = true,
            .block_drafts = true,
            .guard = true,
            .keep = ergo_wide_keep,
            .draft = ergo_window_draft,
        };
        if (m->round.rows == 1u && !m->via_eval_batch) {
            g->pos += 1u;
            g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
            if (!g->tp_attn || g->cache_whole) g->full_pos = g->pos;
            token_vec_push(&s->checkpoint, m->round.tokens[0]);
            s->checkpoint_valid = true;
            s->mtp_draft_valid = false;
            s->logits_behind = false;
            ds4_session_discard_deferred_logits(s);
        }
        int *out = accepted + (size_t)i * (size_t)stride;
        m->round.started = now_sec() - m->target_s;
        const int got = ds4_spec_greedy_finish(s, &ops, &m->ctx, &m->round, m->argmax,
                                               masks ? &masks[i] : NULL, out, err, errlen);
        ok = got > 0;
        if (ok) {
            n_accepted[i] = got;
            kept += (uint32_t)(got - 1);
            if (got > 1)
                native_kept += (uint32_t)__builtin_popcountll(m->shared_rows & ((UINT64_C(1) << got) - 2u));
            for (int j = got; j < stride; j++) out[j] = -1;
        }
    }
    if (!ok) {
        (void)ds4_gpu_synchronize();
        for (int i = 0; i < count; i++) {
            ergo_discard_draft_context(items[i].session);
            items[i].session->checkpoint_valid = false;
        }
        if (err && errlen && !err[0]) snprintf(err, errlen, "Ergo DSpark packed verify failed");
        return 1;
    }
    if (getenv("DS4_METAL_SESSION_BATCH_LOG"))
        fprintf(stderr, "ds4: Ergo DSpark packed verify members=%d native_groups=%u native_proposals=%u "
                        "kept=%u native_kept=%u\n", count, native_groups, native_proposals, kept, native_kept);
    return 0;
}

static ds4_gpu_tensor *ergo_session_logits(const ds4_session *s) {
    return s->ergo_graph->head;
}

static bool ergo_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
                                          ds4_session *prefill, const ds4_batch_paths *paths) {
    (void)prefill; (void)paths;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (paths && paths->decode_gpu_argmax) {
        ds4_ergo_workspace *ws = NULL;
        for (int i = 0; i < count && !ws; i++) {
            const struct ds4_ergo_graph *g = items[i].session ? items[i].session->ergo_graph : NULL;
            if (!g || !g->ws || g->ws->prefill_cap < (uint32_t)count) continue;
            if (e->tp.active &&
                (g->prefill_cap < (uint32_t)count || !g->tp_out || !g->tp_in ||
                 !g->tp_bounce_out || !g->tp_bounce_in))
                continue;
            if (g->ws->batch_argmax && g->ws->batch_logits) ws = g->ws;
        }
        int32_t ids[DS4_SESSION_BATCH_ROWS];
        const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
        if (!ws || count <= 0 || count > (int)DS4_SESSION_BATCH_ROWS ||
            !ds4_gpu_tensor_read(ws->batch_argmax, 0, ids, (uint64_t)count * sizeof(int32_t)))
            return false;
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (ds4_session_publish_batch_argmax(s, ids[i])) continue;
            if (!ds4_gpu_tensor_read(ws->batch_logits, (uint64_t)i * row_bytes, s->logits, row_bytes))
                return false;
            ds4_session_publish_batch_host_logits(s);
        }
        return true;
    }
#endif
    const struct ds4_ergo_graph *og = count > 0 && items[0].session ? items[0].session->ergo_graph : NULL;
    bool vocab_slice = false, skip_head = false;
    ergo_batch_head_mode(e, og, &vocab_slice, &skip_head);
    if (skip_head) return true;
    if (vocab_slice) {
        const uint64_t slice_bytes = (uint64_t)og->tp_vocab_nv * sizeof(float);
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            struct ds4_ergo_graph *g = s->ergo_graph;
            char err[128] = "";
            if (!g || !g->tp_vocab_logits ||
                g->tp_vocab_v0 > DS4_N_VOCAB || g->tp_vocab_nv > DS4_N_VOCAB - g->tp_vocab_v0 ||
                !ds4_gpu_tensor_read(g->tp_vocab_logits, 0, s->logits + g->tp_vocab_v0, slice_bytes))
                return false;
            if (!ds4_session_tp_vocab_exchange(s, err, sizeof(err))) {
                fprintf(stderr, "ds4: %s\n", err);
                return false;
            }
        }
        return true;
    }
    return ds4_session_batch_read_logits(items, count, ergo_session_logits);
}

static bool ergo_family_batch_support_ok(const ds4_engine *e) {
    return e->support_kind == DS4_SUPPORT_DFLASH;
}

static void ergo_family_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated,
                                        const ds4_batch_paths *paths) {
    (void)pos; (void)dense_updated;
    struct ds4_ergo_graph *g = s->ergo_graph;
    g->pos += 1u;
    g->ring_min_pos = ergo_ring_min_after_write(g->ring_min_pos, g->ring_cap, g->pos);
    if (!g->tp_attn || g->cache_whole) g->full_pos = g->pos;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (!paths || !paths->decode_gpu_argmax)
#endif
        s->logits_behind = paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING;
    s->spec_window.n = 0u;
    ds4_spec_window_shadow_drop(&s->spec_window);
}

static ds4_context_memory ergo_family_graph_context(uint32_t ctx, uint32_t prefill_chunk, bool ssd_streaming) {
    (void)ssd_streaming;
    return ergo_layers_context(ctx, prefill_chunk, 0u, DS4_N_LAYER - 1u);
}

static bool ergo_family_slice_context(const ds4_engine *e, int ctx_size, ds4_context_memory *out) {
    uint32_t ls = 0u, le = 0u;
    if (e->distributed.role == DS4_DISTRIBUTED_NONE || !e->distributed.layers.set || ctx_size <= 0 ||
        !ds4_engine_layer_slice(e, DS4_N_LAYER, &ls, &le, NULL, 0))
        return false;
    *out = ergo_layers_context((uint32_t)ctx_size, e->prefill_chunk, ls, le);
    return true;
}

static void ergo_family_session_context(const ds4_engine *e, ds4_context_memory *mem) {
    uint32_t ls = 0u, le = DS4_N_LAYER - 1u;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) {
        if (!ds4_engine_layer_slice(e, DS4_N_LAYER, &ls, &le, NULL, 0)) return;
    } else if (e->weights.bound_layer_end >= e->weights.bound_layer_start &&
               e->weights.bound_layer_end < DS4_N_LAYER) {
        ls = e->weights.bound_layer_start;
        le = e->weights.bound_layer_end;
    }
    const uint32_t world = e->tp.active ? ds4_tp_world(e->tp.ctx) : e->tp.planned_world;
    if (world >= 2u && g_ergo_tp_attn_split && world <= DS4_N_HEAD_KV) {
        const uint32_t rank = e->tp.active ? (uint32_t)e->tp.rank
            : e->tp.preshard_world ? (uint32_t)e->tp.preshard_rank
            : (e->tp.planned_worker ? 1u : 0u);
        const bool leader_whole = rank == 0u && ds4_tp_decode_leader() && !g_ergo_tp_ffn_split;
        if (!leader_whole && rank < world) {
            uint32_t kv0 = 0u, nkv = DS4_N_HEAD_KV;
            ds4_tp_dense_split_by_shares(rank, world, DS4_N_HEAD_KV, 1u, &kv0, &nkv);
            const uint64_t scaled = mem->raw_bytes * nkv / DS4_N_HEAD_KV;
            mem->total_bytes = mem->total_bytes > mem->raw_bytes - scaled
                ? mem->total_bytes - (mem->raw_bytes - scaled) : 0u;
            mem->raw_bytes = scaled;
        }
    }
    if (world >= 2u) {
        const uint64_t bounce = (g_ergo_tp_ffn_split ? 2ull : 1ull) *
            (uint64_t)mem->prefill_cap * DS4_N_EMBD * sizeof(float);
        const uint64_t bounce_total = (world > 2u ? (uint64_t)world : 2ull) * bounce;
        ds4_context_memory_add_scratch(mem, bounce_total, 0);
    }
    const uint64_t bytes = ergo_dspark_session_bytes(e, mem->raw_cap, mem->prefill_cap, ls, le);
    if (bytes) ds4_context_memory_add_scratch(mem, bytes, 0);
}

static uint32_t ergo_streaming_min_cache_experts(const ds4_engine *e, const ds4_context_memory *mem) {
    (void)e; (void)mem;
    return 1u;
}

static bool ergo_family_gpu_admit(ds4_engine *e, const ds4_engine_options *opt) {
    if (!e->ssd_streaming || opt->inspect_only) return true;
    uint64_t budget = 0;
    const char *source = NULL;
    if (!ergo_safe_memory_budget(&budget, &source)) return true;
    const uint64_t gib = UINT64_C(1073741824);
    const uint64_t margin = 2u * gib;
    const uint32_t ctx = opt->context_size > 0 ? (uint32_t)opt->context_size : 4096u;
    const uint32_t ls = e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set
        ? e->distributed.layers.start : e->weights.bound_layer_start;
    const uint32_t le = e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set
        ? (e->distributed.layers.has_output ? DS4_N_LAYER - 1u : e->distributed.layers.end)
        : e->weights.bound_layer_end;
    const uint32_t cap = ergo_prefill_cap_for(ctx, e->prefill_chunk);
    const uint64_t pair_bytes = ergo_expert_pair_bytes(e, NULL, NULL);
    const uint64_t graph_bytes = ds4_add_sat_u64(
        ergo_graph_slice_bytes(ctx, e->prefill_chunk, ls, le, NULL, NULL),
        ergo_dspark_session_bytes(e, ctx, cap, ls, le));
    const uint64_t fixed = ds4_add_sat_u64(
        e->startup_model_span_bytes,
        ds4_add_sat_u64(e->ssd_drafter_static_bytes, e->ssd_drafter_weight_bytes));
    const uint64_t need = ds4_add_sat_u64(
        ds4_add_sat_u64(fixed, graph_bytes),
        ds4_add_sat_u64(pair_bytes, margin));
    if (need > budget) {
        fprintf(stderr, "ds4: Ergo streamed rank needs %.2f GiB (2.00 kept free); safe budget is %.2f GiB (%s)\n",
                ds4_bytes_to_gib(need), ds4_bytes_to_gib(budget), source);
        return false;
    }
    return true;
}

#endif

static uint32_t ergo_family_dflash_layers_all(void) {
    return DS4_N_LAYER;
}

const ds4_family_ops ds4_family_ergo = {
    .name = "Amazon Ergo",
    .load.validate_config = config_validate_ergo_model,
    .load.check = ergo_family_check,
    .load.ssd_static_decode_spans = true,
    .load.disk_token_embd = true,
    .streaming.drafter_kind = DS4_SUPPORT_DFLASH,
#ifndef DS4_NO_GPU
    .load.gpu_admit = ergo_family_gpu_admit,
    .streaming.drafter_weights_here = ergo_streaming_drafter_weights_here,
    .streaming.min_cache_experts = ergo_streaming_min_cache_experts,
#endif
    .spec.dflash_layers = ergo_family_dflash_layers_all,
    .spec.dflash_every_stage = true,
    .spec.dflash_capture_rows = true,
    .stage.payload_shape = &ergo_payload_shape,
    .stage.one_residual = true,
#ifndef DS4_NO_GPU
    .spec.shadow_draft = ergo_dspark_draft_at,
    .spec.draft_tokens = ergo_family_draft_tokens,
    .spec.argmax_cycle = ergo_family_argmax_cycle,
    .decode = ergo_family_decode,
    .prefill = ergo_family_prefill,
    .verify = ergo_family_verify,
    .release = ergo_family_release,
    .session.create = ergo_family_session_create,
    .session.draft_counts = ds4_spec_window_draft_counts,
    .session.set_power = ergo_family_set_power,
    .session.steering = ergo_family_steering,
    .session.steering_loaded = ds4_steering_session_loaded,
    .session.steering_ffn = ds4_steering_session_ffn,
    .session.set_steering_ffn = ds4_steering_session_set_ffn,
    .session.rewinds = true,
    .session.can_rewind_to = ergo_family_can_rewind_to,
    .session.rewind_state = ergo_family_rewind_state,
    .session.prefill_frontier = ergo_family_prefill_frontier,
    .session.cold_store_len = ergo_family_cold_store_len,
    .session.payload_bytes = ergo_family_payload_bytes,
    .session.save_payload = ergo_family_save_payload,
    .session.load_payload = ergo_family_load_payload,
    .session.tp_local_state = ergo_family_tp_local_state,
    .session.tp_alone_load_payload = ergo_family_tp_alone_load_payload,
    .session.tp_state_split = ergo_family_tp_state_split,
    .stage.reset = ergo_family_stage_reset,
    .stage.output_head = ergo_family_output_head,
    .stage.eval = ergo_family_stage_eval,
    .stage.set_position = ergo_family_stage_set_position,
    .stage.dflash = ergo_family_dflash,
    .stage.dflash_commit = ergo_family_verify_commit,
    .stage.verify = ergo_stage_verify,
    .stage.lower_bytes = ergo_family_stage_lower_bytes,
    .stage.export_lower = ergo_family_stage_export_lower,
    .stage.import_lower = ergo_family_stage_import_lower,
    .stage.range_bytes = ergo_family_stage_range_bytes,
    .stage.export_range = ergo_family_stage_export_range,
    .stage.import_range = ergo_family_stage_import_range,
    .stage.seat_bytes = ergo_family_stage_seat_bytes,
    .stage.export_seat = ergo_family_stage_export_seat,
    .stage.seat = ergo_family_stage_seat,
    .stage.carries = true,
    .stage.seat_ring = ergo_family_stage_seat_ring,
    .stage.payload_bytes = ergo_family_stage_payload_bytes,
    .stage.save_payload = ergo_family_stage_save_payload,
    .stage.load_payload = ergo_family_stage_load_payload,
    .memory.graph_context = ergo_family_graph_context,
    .memory.slice_context = ergo_family_slice_context,
    .memory.session_context = ergo_family_session_context,
    .memory.shares_workspace = ergo_engine_shares_workspace,
    .memory.free_workspace = ergo_workspace_free,
    .memory.streamed_workspace = ergo_streamed_workspace,
    .tp.open = ergo_family_tp_open,
    .tp.shard_spans = ergo_tp_shard_spans,
    .tp.packed_bytes = ergo_tp_packed_bytes,
    .tp.pack = ergo_tp_pack_build,
    .tp.free_pack = ergo_tp_pack_free,
    .tp.bind = ergo_family_tp_bind,
    .tp.gate_schedule = ergo_family_tp_gate_schedule,
    .tp.residual_hash = ergo_family_residual_hash,
    .tp.worker_cycle = ergo_family_worker_cycle,
    .tp.worker_verify = ergo_family_worker_verify,
    .tp.attention_cut = ergo_family_tp_attention_cut,
    .tp.worker_head_unread = true,
    .tp.vocab_split_now = ergo_family_tp_vocab_split_now,
    .tp.leader_alone = ergo_family_tp_leader_alone,
    .tp.leader_alone_refused = ergo_tp_leader_alone_refused,
    .tp.leader_alone_name = "Ergo",
    .tp.coherent_gates = true,
    .tp.expert_slots_unused = "Ergo ranks own whole experts by range",
    .tp.prefill_expert_shares_unused = "Ergo prefill chunks take decode expert shares",
    .tp.prefill_dense_shares_unused = "Ergo prefill attention takes decode heads",
    .batch.group_width = DS4_TP_BATCH_MAX_ROWS,
    .batch.checked_descriptor = ds4_tp_batch_rows_descriptor,
    .batch.support_ok = ergo_family_batch_support_ok,
    .batch.supported = ergo_family_batch_supported,
    .batch.encode = ergo_family_batch_encode,
    .batch.read_logits = ergo_family_batch_read_logits,
    .batch.committed = ergo_family_batch_committed,
    .batch.spec_wide = ergo_family_batch_spec_wide,
#else
    .prefill = ds4_no_gpu_family_prefill,
    .verify = ds4_no_gpu_family_verify,
#endif
    .weights.bind_output = weights_bind_norm_output,
    .weights.output_head = weights_norm_output_head,
    .weights.partial_output_head = weights_norm_partial_output_head,
    .weights.bind_layer = weights_bind_ergo_layer,
    .weights.layer_has_required = weights_ergo_layer_has_required,
    .weights.validate_layout = weights_validate_ergo_layout,
    .chat.tokenize = ergo_tokenize_text,
    .chat.markers = vocab_ergo_markers,
    .chat.think_prefix = ergo_chat_think_prefix,
    .chat.encode_prompt = ergo_encode_chat_prompt,
    .chat.append_message = ergo_chat_append_message,
    .chat.append_assistant_prefix = ergo_chat_assistant_prefix,
    .session.cpu_refusal = "ds4: Ergo sessions require Metal\n",
    .batch.log_family = "ergo",
    .tools.generate_by_session = true,
    .spec.argmax_by_eval = true,
};
