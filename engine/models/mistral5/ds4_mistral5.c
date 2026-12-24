#include "ds4_internal.h"
#include "models/mistral5/mistral5_text.h"

static uint8_t g_m5_mixer[DS4_MAX_LAYER];
static uint8_t g_m5_ffn[DS4_MAX_LAYER];
static bool g_m5_indexer[DS4_MAX_LAYER];
static uint32_t g_m5_main_blocks;
static uint32_t g_m5_mtp_layers;
static uint32_t g_m5_mtp_depth;

typedef struct {
    float *w1;
    float *w2;
    uint32_t *cnt1;
    uint32_t *cnt2;
    uint32_t layers;
    uint64_t routes;
} m5_imatrix_rec;

static m5_imatrix_rec *g_m5_imatrix;

static bool m5_prof_sync_on(void);
static double g_m5_probe_sum[8];
static uint64_t g_m5_probe_n[8];
static const char *const g_m5_probe_names[8] = {
    "gdp_mm", "gdp_conv", "gdp_gates", "gdp_scan", "gdp_ng", "gdp_wo", "mqa", "x"
};
static void m5_probe(int id, double dt) {
    if (id >= 0 && id < 8) { g_m5_probe_sum[id] += dt; g_m5_probe_n[id]++; }
}
#define M5_PROBE(id) do { \
    if (m5_prof_sync_on()) { \
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false; \
        m5_probe(id, now_sec() - __pt); \
        if (!ds4_gpu_begin_commands()) return false; \
        __pt = now_sec(); \
    } \
} while (0)

static uint32_t g_m5_wide_streams;
static float g_m5_max_forget;
static uint32_t g_m5_householder;
static uint32_t g_m5_qk_heads;
static uint32_t g_m5_v_heads;
static uint32_t g_m5_qk_dim;
static uint32_t g_m5_v_dim;
static uint32_t g_m5_conv;
static bool g_m5_decay_clamped;
static float g_m5_decay_lower_bound;
static bool g_m5_bias_logit;
static uint32_t g_m5_indexer_topk;
static bool g_m5_shortcut_pos1;

static uint32_t mistral5_main_blocks(void) {
    return g_m5_main_blocks;
}

static uint32_t mistral5_total_blocks(void) {
    return g_m5_main_blocks + g_m5_mtp_layers;
}

static uint32_t mistral5_ffn_kind(uint32_t il) {
    return il < DS4_MAX_LAYER ? g_m5_ffn[il] : 0u;
}

static uint32_t mistral5_mixer_kind(uint32_t il) {
    return il < DS4_MAX_LAYER ? g_m5_mixer[il] : 0u;
}

static void mistral5_shape_from_pattern(const ds4_model *m) {
    ds4_str pat = {0};
    if (!model_get_string(m, "mistral5.layer_pattern", &pat) || pat.len == 0)
        ds4_die("mistral5: layer_pattern metadata is missing");
    uint32_t blocks = 0;
    for (uint64_t i = 0; i < pat.len; i++) {
        const char c = pat.ptr[i];
        if (c == 'M' || c == '*') {
            if (blocks >= DS4_MAX_LAYER) ds4_die("mistral5: layer pattern exceeds the layer limit");
            g_m5_mixer[blocks] = c == 'M' ? 1u : 2u;
            g_m5_ffn[blocks] = 0u;
            g_m5_indexer[blocks] = c == '*';
            blocks++;
        } else if (c == '-' || c == 'E') {
            if (blocks == 0u || g_m5_ffn[blocks - 1u] != 0u)
                ds4_die("mistral5: layer pattern has a misplaced FFN marker");
            g_m5_ffn[blocks - 1u] = c == '-' ? 1u : 2u;
        } else {
            ds4_die("mistral5: layer pattern has an unknown character");
        }
    }
    if (blocks != required_u32(m, "mistral5.block_count"))
        ds4_die("mistral5: layer_pattern block count disagrees with block_count");
    g_m5_main_blocks = blocks;
    const uint32_t mtp = required_u32(m, "mistral5.mtp.layers");
    if (mtp > 1u) ds4_die("mistral5: more than one built-in MTP layer is not supported");
    if (blocks + mtp > DS4_MAX_LAYER) ds4_die("mistral5: total block count exceeds the layer limit");
    for (uint32_t i = 0; i < mtp; i++) {
        const uint32_t il = blocks + i;
        g_m5_mixer[il] = 2u;
        g_m5_ffn[il] = 2u;
        g_m5_indexer[il] = true;
    }
    g_m5_mtp_layers = mtp;
    g_m5_mtp_depth = 0;
    if (mtp != 0u) {
        if (!model_get_u32(m, "mistral5.mtp.depth", &g_m5_mtp_depth) || g_m5_mtp_depth == 0u)
            g_m5_mtp_depth = 1u;
        if (g_m5_mtp_depth > 4u) g_m5_mtp_depth = 4u;
    }
}

static void config_validate_mistral5_model(const ds4_model *m) {
    memset(g_m5_mixer, 0, sizeof(g_m5_mixer));
    memset(g_m5_ffn, 0, sizeof(g_m5_ffn));
    memset(g_m5_indexer, 0, sizeof(g_m5_indexer));
    mistral5_shape_from_pattern(m);

    ds4_shape s;
    memset(&s, 0, sizeof(s));
    s.name = "Mistral 5";
    s.family = DS4_MODEL_FAMILY_MISTRAL5;
    s.variant = DS4_VARIANT_MISTRAL5;
    _Static_assert(DS4_VARIANT_MISTRAL5 == 10, "keep ds4_tp.c Mistral 5 model_id in sync");
    s.n_layer = mistral5_total_blocks();
    s.n_embd = required_u32(m, "mistral5.embedding_length");
    s.n_head = required_u32(m, "mistral5.attention.head_count");
    s.n_head_kv = required_u32(m, "mistral5.attention.head_count_kv");
    s.n_head_dim = required_u32(m, "mistral5.attention.key_length");
    s.n_value_dim = required_u32(m, "mistral5.attention.value_length");
    s.n_rot = 0u;
    s.n_ff_dense = required_u32(m, "mistral5.feed_forward_length");
    s.n_ff_exp = required_u32(m, "mistral5.expert_feed_forward_length");
    s.n_ff_shared = required_u32(m, "mistral5.expert_shared_feed_forward_length");
    s.n_expert = required_u32(m, "mistral5.expert_count");
    s.n_expert_used = required_u32(m, "mistral5.expert_used_count");
    s.n_expert_shared = 1u;
    s.n_moe_latent = required_u32(m, "mistral5.expert_latent_dim");
    s.n_indexer_head = required_u32(m, "mistral5.attention.indexer.head_count");
    s.n_indexer_head_dim = required_u32(m, "mistral5.attention.indexer.key_length");
    s.n_indexer_top_k = required_u32(m, "mistral5.attention.indexer.top_k");
    s.n_nextn_predict = g_m5_mtp_layers;
    s.rms_eps = required_f32(m, "mistral5.attention.layer_norm_rms_epsilon");
    s.expert_weight_scale = required_f32(m, "mistral5.expert_weights_scale");
    s.rope_freq_base = 10000.0f;
    s.rope_scale_factor = 1.0f;

    g_m5_wide_streams = required_u32(m, "mistral5.residual.count");
    s.n_hc = g_m5_wide_streams;
    g_m5_max_forget = required_f32(m, "mistral5.residual.max_forget");
    g_m5_householder = required_u32(m, "mistral5.gdp.num_householder");
    g_m5_qk_heads = required_u32(m, "mistral5.gdp.n_qk_heads");
    g_m5_v_heads = required_u32(m, "mistral5.gdp.n_v_heads");
    g_m5_qk_dim = required_u32(m, "mistral5.gdp.qk_head_dim");
    g_m5_v_dim = required_u32(m, "mistral5.gdp.v_head_dim");
    g_m5_conv = required_u32(m, "mistral5.gdp.conv_kernel");
    {
        float bound = 0.0f;
        g_m5_decay_clamped = model_get_f32_compat(m, "mistral5.gdp.decay_lower_bound", &bound);
        g_m5_decay_lower_bound = bound;
    }
    {
        ds4_str space = {0};
        if (!model_get_string(m, "mistral5.expert_router_bias_space", &space) || space.len == 0)
            ds4_die("mistral5: expert_router_bias_space metadata is missing");
        if (space.len == 5 && !memcmp(space.ptr, "score", 5)) g_m5_bias_logit = false;
        else if (space.len == 5 && !memcmp(space.ptr, "logit", 5)) g_m5_bias_logit = true;
        else ds4_die("mistral5: expert_router_bias_space must be score or logit");
    }
    g_m5_indexer_topk = s.n_indexer_top_k;
    g_m5_shortcut_pos1 = required_bool(m, "mistral5.expert_shortcut_moe_pos1");

    if (s.n_head == 0u || s.n_head_kv != 1u || s.n_head_dim != 256u)
        ds4_die("mistral5: sparse MQA requires one KV head with key length 256");
    if (s.n_value_dim != s.n_head_dim)
        ds4_die("mistral5: sparse MQA value length must equal key length");
    if (s.n_embd == 0u || (s.n_embd & 31u) != 0u)
        ds4_die("mistral5: embedding length must be a multiple of 32");
    if (s.n_expert_used == 0u || s.n_expert_used > s.n_expert)
        ds4_die("mistral5: expert_used_count is not within expert_count");
    if (g_m5_wide_streams != 3u) ds4_die("mistral5: wide residual count must be 3");
    if (g_m5_householder != 3u) ds4_die("mistral5: GDP num_householder must be 3");
    if (g_m5_qk_heads != g_m5_v_heads) ds4_die("mistral5: GDP key and value head counts must match");
    if (g_m5_conv != 4u) ds4_die("mistral5: GDP conv kernel must be 4");
    if (g_m5_qk_dim == 0u || g_m5_v_dim == 0u) ds4_die("mistral5: GDP head dimensions must be positive");

    ds4_array_ref tokens;
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING)
        ds4_die("mistral5: token table is missing");
    s.n_vocab = (uint32_t)tokens.len;

    family_limit("Mistral 5", "layer count", s.n_layer, DS4_MAX_LAYER);
    family_limit("Mistral 5", "embedding width", s.n_embd, DS4_MAX_EMBD);
    family_limit("Mistral 5", "vocabulary size", s.n_vocab, DS4_MAX_VOCAB);
    family_limit("Mistral 5", "head count", s.n_head, DS4_MAX_HEAD);
    family_limit("Mistral 5", "KV head count", s.n_head_kv, DS4_MAX_HEAD_KV);
    family_limit("Mistral 5", "expert count", s.n_expert, DS4_MAX_EXPERT);
    family_limit("Mistral 5", "experts a token", s.n_expert_used, DS4_MAX_EXPERT_USED);
    family_limit("Mistral 5", "expert width", s.n_ff_exp, DS4_MAX_FF_EXP);
    family_limit("Mistral 5", "indexer heads", s.n_indexer_head, DS4_MAX_INDEXER_HEAD);
    family_limit("Mistral 5", "indexer head width", s.n_indexer_head_dim, DS4_MAX_INDEXER_HEAD_DIM);
    if (s.n_indexer_head > 4u && s.n_indexer_head_dim != 128u)
        ds4_die("mistral5: more than 4 indexer heads needs indexer head width 128");
    family_limit("Mistral 5", "indexer top-k", s.n_indexer_top_k, DS4_MAX_INDEXER_TOP_K);
    if (s.n_expert_shared > DS4_MAX_EXPERT_SHARED) ds4_die("mistral5: too many shared experts");

    g_ds4_shape = s;
}

static bool mistral5_family_check(ds4_engine *e, const ds4_engine_options *opt,
                                  const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    (void)e; (void)opt; (void)gpu_cfg; (void)load;
    if (DS4_N_HEAD_DIM != 256u || DS4_N_HEAD_KV != 1u) {
        fprintf(stderr, "ds4: Mistral 5 sparse MQA needs one KV head and head width 256\n");
        return false;
    }
    if (DS4_N_EMBD == 0u || g_m5_wide_streams != 3u) return false;
    return true;
}

static void weights_bind_mistral5_output(ds4_weights *w, const ds4_model *m, bool required, bool optional) {
    weights_bind_norm_output(w, m, required, optional);
    if (required) {
        w->m5_output_wide_read = required_tensor(m, "output_wide.read_logit");
        if (g_m5_mtp_layers) {
            w->m5_mtp_eh_proj = required_tensor(m, "mtp.eh_proj.weight");
            w->m5_mtp_enorm = required_tensor(m, "mtp.enorm.weight");
            w->m5_mtp_hnorm = required_tensor(m, "mtp.hnorm.weight");
            w->m5_mtp_norm = required_tensor(m, "mtp.norm.weight");
        }
    } else if (optional) {
        w->m5_output_wide_read = model_find_tensor(m, "output_wide.read_logit");
    }
}

static void weights_bind_mistral5_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    memset(l, 0, sizeof(*l));
    const bool is_mtp = il >= g_m5_main_blocks;
    l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", il);
    if (!is_mtp) {
        l->m5_attn_wide_read = required_tensorf(m, "blk.%u.attn_wide.read_logit", il);
        l->m5_attn_wide_write = required_tensorf(m, "blk.%u.attn_wide.write_logit", il);
        l->m5_attn_wide_retention = required_tensorf(m, "blk.%u.attn_wide.retention_logit", il);
    }
    if (mistral5_mixer_kind(il) == 1u) {
        l->m5_gdp_wq = required_tensorf(m, "blk.%u.gdp_wq.weight", il);
        l->m5_gdp_wk = required_tensorf(m, "blk.%u.gdp_wk.weight", il);
        l->m5_gdp_wv = required_tensorf(m, "blk.%u.gdp_wv.weight", il);
        l->m5_gdp_w_beta = required_tensorf(m, "blk.%u.gdp_w_beta.weight", il);
        l->m5_gdp_w_decay = required_tensorf(m, "blk.%u.gdp_w_decay.weight", il);
        l->m5_gdp_wo_gate = required_tensorf(m, "blk.%u.gdp_wo_gate.weight", il);
        l->m5_gdp_wo = required_tensorf(m, "blk.%u.gdp_wo.weight", il);
        l->m5_gdp_q_conv = required_tensorf(m, "blk.%u.gdp_q_conv.weight", il);
        l->m5_gdp_k_conv = required_tensorf(m, "blk.%u.gdp_k_conv.weight", il);
        l->m5_gdp_v_conv = required_tensorf(m, "blk.%u.gdp_v_conv.weight", il);
        l->m5_gdp_a_log = required_tensorf(m, "blk.%u.gdp_a_log", il);
        l->m5_gdp_dt_bias = required_tensorf(m, "blk.%u.gdp_dt_bias", il);
        l->m5_gdp_o_norm = required_tensorf(m, "blk.%u.gdp_o_norm.weight", il);
    } else {
        l->attn_q = required_tensorf(m, "blk.%u.attn_wq.weight", il);
        l->attn_k = required_tensorf(m, "blk.%u.attn_wk.weight", il);
        l->attn_v = required_tensorf(m, "blk.%u.attn_wv.weight", il);
        l->attn_output = required_tensorf(m, "blk.%u.attn_wo.weight", il);
        if (g_m5_indexer[il]) {
            l->m5_indexer_wq_b = required_tensorf(m, "blk.%u.indexer.wq_b.weight", il);
            l->m5_indexer_wk = required_tensorf(m, "blk.%u.indexer.wk.weight", il);
            l->m5_indexer_weights_proj = required_tensorf(m, "blk.%u.indexer.weights_proj.weight", il);
            l->m5_indexer_q_input_norm = required_tensorf(m, "blk.%u.indexer.q_input_norm.weight", il);
            l->m5_indexer_q_input_norm_b = required_tensorf(m, "blk.%u.indexer.q_input_norm.bias", il);
            l->indexer_k_norm = required_tensorf(m, "blk.%u.indexer.k_norm.weight", il);
            l->indexer_k_norm_b = required_tensorf(m, "blk.%u.indexer.k_norm.bias", il);
        }
    }
    if (mistral5_ffn_kind(il) != 0u) {
        l->ffn_norm = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
        if (!is_mtp) {
            l->m5_ffn_wide_read = required_tensorf(m, "blk.%u.ffn_wide.read_logit", il);
            l->m5_ffn_wide_write = required_tensorf(m, "blk.%u.ffn_wide.write_logit", il);
            l->m5_ffn_wide_retention = required_tensorf(m, "blk.%u.ffn_wide.retention_logit", il);
        }
    }
    if (mistral5_ffn_kind(il) == 1u) {
        l->m5_ffn_w1 = required_tensorf(m, "blk.%u.ffn_w1.weight", il);
        l->m5_ffn_w2 = required_tensorf(m, "blk.%u.ffn_w2.weight", il);
    } else if (mistral5_ffn_kind(il) == 2u) {
        l->ffn_gate_inp = required_tensorf(m, "blk.%u.moe_gate.weight", il);
        l->ffn_exp_probs_b = required_tensorf(m, "blk.%u.moe_router_biases", il);
        l->ffn_latent_down = required_tensorf(m, "blk.%u.moe_routed_down.weight", il);
        l->ffn_latent_up = required_tensorf(m, "blk.%u.moe_routed_up.weight", il);
        l->ffn_exp_norm = required_tensorf(m, "blk.%u.moe_routed_norm.weight", il);
        l->m5_moe_routed_norm = required_tensorf(m, "blk.%u.moe_routed_norm.weight", il);
        l->m5_moe_shortcut_norm = required_tensorf(m, "blk.%u.moe_shortcut_norm.weight", il);
        if (!is_mtp) l->m5_shortcut_read = required_tensorf(m, "blk.%u.moe_shortcut_read_logit", il);
        l->m5_moe_shared_w1 = required_tensorf(m, "blk.%u.moe_shared_w1.weight", il);
        l->m5_moe_shared_w2 = required_tensorf(m, "blk.%u.moe_shared_w2.weight", il);
        l->m5_moe_experts_w1 = required_tensorf(m, "blk.%u.moe_experts.w1.weight", il);
        l->m5_moe_experts_w2 = required_tensorf(m, "blk.%u.moe_experts.w2.weight", il);
        l->ffn_gate_exps = l->m5_moe_experts_w1;
        l->ffn_up_exps = l->m5_moe_experts_w1;
        l->ffn_down_exps = l->m5_moe_experts_w2;
    }
}

static bool weights_mistral5_layer_has_required(const ds4_layer_weights *l, uint32_t il) {
    if (!l || !l->attn_norm) return false;
    if (il < g_m5_main_blocks &&
        (!l->m5_attn_wide_read || !l->m5_attn_wide_write || !l->m5_attn_wide_retention))
        return false;
    if (mistral5_mixer_kind(il) == 1u) {
        if (!l->m5_gdp_wq || !l->m5_gdp_wk || !l->m5_gdp_wv || !l->m5_gdp_w_beta || !l->m5_gdp_w_decay ||
            !l->m5_gdp_wo_gate || !l->m5_gdp_wo || !l->m5_gdp_q_conv || !l->m5_gdp_k_conv ||
            !l->m5_gdp_v_conv || !l->m5_gdp_a_log || !l->m5_gdp_dt_bias || !l->m5_gdp_o_norm)
            return false;
    } else {
        if (!l->attn_q || !l->attn_k || !l->attn_v || !l->attn_output) return false;
        if (g_m5_indexer[il] && (!l->m5_indexer_wq_b || !l->m5_indexer_wk || !l->m5_indexer_weights_proj ||
                                 !l->m5_indexer_q_input_norm || !l->m5_indexer_q_input_norm_b ||
                                 !l->indexer_k_norm || !l->indexer_k_norm_b))
            return false;
    }
    if (mistral5_ffn_kind(il) != 0u) {
        if (!l->ffn_norm) return false;
        if (il < g_m5_main_blocks && (!l->m5_ffn_wide_read || !l->m5_ffn_wide_write || !l->m5_ffn_wide_retention))
            return false;
    }
    if (mistral5_ffn_kind(il) == 1u) return l->m5_ffn_w1 && l->m5_ffn_w2;
    if (mistral5_ffn_kind(il) == 2u) {
        if (il < g_m5_main_blocks && !l->m5_shortcut_read) return false;
        return l->ffn_gate_inp && l->ffn_exp_probs_b && l->ffn_latent_down && l->ffn_latent_up &&
               l->m5_moe_routed_norm && l->m5_moe_shortcut_norm && l->m5_moe_shared_w1 &&
               l->m5_moe_shared_w2 && l->m5_moe_experts_w1 && l->m5_moe_experts_w2;
    }
    return true;
}

static void mistral5_expect_dense(const ds4_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t) ds4_die("mistral5: missing dense tensor");
    if (!(tensor_type_is_dense_quant(t->type) || t->type == DS4_TENSOR_BF16 ||
          t->type == DS4_TENSOR_F16 || t->type == DS4_TENSOR_Q5_K || t->type == DS4_TENSOR_Q6_K)) {
        fprintf(stderr, "ds4: mistral5 tensor %.*s has unsupported dense type %u\n",
                (int)t->name.len, t->name.ptr, t->type);
        exit(1);
    }
    tensor_expect_layout(t, t->type, ndim, d0, d1, d2);
}

static void mistral5_expect_expert(const ds4_tensor *t, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t) ds4_die("mistral5: missing routed expert tensor");
    if (!tensor_is_routed_expert_type(t->type)) {
        fprintf(stderr, "ds4: mistral5 routed expert tensor %.*s has unsupported type %u\n",
                (int)t->name.len, t->name.ptr, t->type);
        exit(1);
    }
    tensor_expect_layout(t, t->type, 3, d0, d1, d2);
}

static void weights_validate_mistral5_layout(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end,
                                             bool require_token_embd, bool require_output) {
    if (require_token_embd) mistral5_expect_dense(w->token_embd, 2, DS4_N_EMBD, DS4_N_VOCAB, 0);
    if (require_output) {
        mistral5_expect_dense(w->output, 2, DS4_N_EMBD, DS4_N_VOCAB, 0);
        tensor_expect_layout(w->output_norm, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
        tensor_expect_layout(w->m5_output_wide_read, DS4_TENSOR_F32, 1, (uint64_t)g_m5_wide_streams, 0, 0);
    }
    if (g_m5_mtp_layers && w->m5_mtp_eh_proj) {
        mistral5_expect_dense(w->m5_mtp_eh_proj, 2, 2u * DS4_N_EMBD, DS4_N_EMBD, 0);
        tensor_expect_layout(w->m5_mtp_enorm, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
        tensor_expect_layout(w->m5_mtp_hnorm, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
        tensor_expect_layout(w->m5_mtp_norm, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
    }
    const uint64_t dim = DS4_N_EMBD;
    const uint64_t gq = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t gk = gq * g_m5_householder;
    const uint64_t gv = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t go = (uint64_t)g_m5_v_heads * g_m5_v_dim;
    const uint64_t qdim = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint32_t ilmax = layer_end < DS4_N_LAYER ? layer_end : DS4_N_LAYER - 1u;
    if (w->bound_nextn) ilmax = DS4_N_LAYER - 1u;
    for (uint32_t il = layer_start; il <= ilmax; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        tensor_expect_layout(l->attn_norm, DS4_TENSOR_F32, 1, dim, 0, 0);
        if (il < g_m5_main_blocks) {
            tensor_expect_layout(l->m5_attn_wide_read, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
            tensor_expect_layout(l->m5_attn_wide_write, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
            tensor_expect_layout(l->m5_attn_wide_retention, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
        }
        if (mistral5_mixer_kind(il) == 1u) {
            mistral5_expect_dense(l->m5_gdp_wq, 2, dim, gq, 0);
            mistral5_expect_dense(l->m5_gdp_wk, 2, dim, gk, 0);
            mistral5_expect_dense(l->m5_gdp_wv, 2, dim, gv, 0);
            mistral5_expect_dense(l->m5_gdp_w_beta, 2, dim, (uint64_t)g_m5_v_heads * g_m5_householder, 0);
            mistral5_expect_dense(l->m5_gdp_w_decay, 2, dim, g_m5_v_heads, 0);
            mistral5_expect_dense(l->m5_gdp_wo_gate, 2, dim, go, 0);
            mistral5_expect_dense(l->m5_gdp_wo, 2, go, dim, 0);
            tensor_expect_layout(l->m5_gdp_q_conv, DS4_TENSOR_F32, 2, g_m5_conv, gq, 0);
            tensor_expect_layout(l->m5_gdp_k_conv, DS4_TENSOR_F32, 2, g_m5_conv, gk, 0);
            tensor_expect_layout(l->m5_gdp_v_conv, DS4_TENSOR_F32, 2, g_m5_conv, gv, 0);
            tensor_expect_layout(l->m5_gdp_a_log, DS4_TENSOR_F32, 1, g_m5_v_heads, 0, 0);
            tensor_expect_layout(l->m5_gdp_dt_bias, DS4_TENSOR_F32, 1, g_m5_v_heads, 0, 0);
            tensor_expect_layout(l->m5_gdp_o_norm, DS4_TENSOR_F32, 1, go, 0, 0);
        } else {
            mistral5_expect_dense(l->attn_q, 2, dim, qdim, 0);
            mistral5_expect_dense(l->attn_k, 2, dim, kdim, 0);
            mistral5_expect_dense(l->attn_v, 2, dim, kdim, 0);
            mistral5_expect_dense(l->attn_output, 2, qdim, dim, 0);
            if (g_m5_indexer[il]) {
                mistral5_expect_dense(l->m5_indexer_wq_b, 2, dim,
                                      (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM, 0);
                mistral5_expect_dense(l->m5_indexer_wk, 2, dim, DS4_N_INDEXER_HEAD_DIM, 0);
                mistral5_expect_dense(l->m5_indexer_weights_proj, 2, dim, DS4_N_INDEXER_HEAD, 0);
                tensor_expect_layout(l->m5_indexer_q_input_norm, DS4_TENSOR_F32, 1, dim, 0, 0);
                tensor_expect_layout(l->m5_indexer_q_input_norm_b, DS4_TENSOR_F32, 1, dim, 0, 0);
                tensor_expect_layout(l->indexer_k_norm, DS4_TENSOR_F32, 1, DS4_N_INDEXER_HEAD_DIM, 0, 0);
                tensor_expect_layout(l->indexer_k_norm_b, DS4_TENSOR_F32, 1, DS4_N_INDEXER_HEAD_DIM, 0, 0);
            }
        }
        if (mistral5_ffn_kind(il) != 0u) {
            tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, dim, 0, 0);
            if (il < g_m5_main_blocks) {
                tensor_expect_layout(l->m5_ffn_wide_read, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
                tensor_expect_layout(l->m5_ffn_wide_write, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
                tensor_expect_layout(l->m5_ffn_wide_retention, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
            }
        }
        if (mistral5_ffn_kind(il) == 1u) {
            mistral5_expect_dense(l->m5_ffn_w1, 2, dim, DS4_N_FF_DENSE, 0);
            mistral5_expect_dense(l->m5_ffn_w2, 2, DS4_N_FF_DENSE, dim, 0);
        } else if (mistral5_ffn_kind(il) == 2u) {
            tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_F32, 2, dim, DS4_N_EXPERT, 0);
            tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, DS4_N_EXPERT, 0, 0);
            mistral5_expect_dense(l->ffn_latent_down, 2, dim, DS4_N_MOE_LATENT, 0);
            mistral5_expect_dense(l->ffn_latent_up, 2, DS4_N_MOE_LATENT, dim, 0);
            tensor_expect_layout(l->m5_moe_routed_norm, DS4_TENSOR_F32, 1, DS4_N_MOE_LATENT, 0, 0);
            tensor_expect_layout(l->m5_moe_shortcut_norm, DS4_TENSOR_F32, 1, dim, 0, 0);
            if (il < g_m5_main_blocks)
                tensor_expect_layout(l->m5_shortcut_read, DS4_TENSOR_F32, 1, g_m5_wide_streams, 0, 0);
            mistral5_expect_dense(l->m5_moe_shared_w1, 2, dim, g_ds4_shape.n_ff_shared, 0);
            mistral5_expect_dense(l->m5_moe_shared_w2, 2, g_ds4_shape.n_ff_shared, dim, 0);
            mistral5_expect_expert(l->m5_moe_experts_w1, DS4_N_MOE_LATENT, DS4_N_FF_EXP, DS4_N_EXPERT);
            mistral5_expect_expert(l->m5_moe_experts_w2, DS4_N_FF_EXP, DS4_N_MOE_LATENT, DS4_N_EXPERT);
        }
    }
}


static bool m5_tp_opt_env_on(void) {
    return ds4_env_flag("DS4_MISTRAL5_TP_OPT", true);
}

uint64_t ds4_m5_tp_ffn_row_bytes(uint32_t model_id, uint32_t n_embd, uint32_t world) {
    if (model_id != 10u || world < 2u || !m5_tp_opt_env_on()) return 0u;
    if (!ds4_env_flag("DS4_M5_TP_FFN_SPLIT", true))
        return (uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t);
    return (uint64_t)(DS4_N_MOE_LATENT + n_embd) * sizeof(int64_t);
}

#ifndef DS4_NO_GPU
#ifdef DS4_HAS_MISTRAL5_GPU
#include "ds4_mistral5_gpu.h"

static bool g_m5_ssd_streaming;
static bool g_m5_decode_static_map_ready;
static uint64_t g_m5_ssd_prefill_headroom_bytes;
static bool g_m5_prefill_stage_active;
static const ds4_weights *g_m5_stream_weights;
#define M5_SPEC_MAX_T 8u
#define M5_SPEC_MAX_SNAP (M5_SPEC_MAX_T - 1u)
#define M5_WIDE_MAX_ROWS 32u

typedef struct {
    const ds4_engine *engine;
    const void *map;
    uint64_t abs_offset;
    uint64_t bytes;
    ds4_gpu_tensor *q4;
} m5_shared_q4_entry;

static pthread_mutex_t g_m5_shared_q4_mu = PTHREAD_MUTEX_INITIALIZER;
static m5_shared_q4_entry g_m5_shared_q4[8];

static uint32_t g_m5_tp_window_first;
static uint32_t g_m5_tp_window_count;

static void mistral5_engine_free_shared(ds4_engine *e) {
    if (!e) return;
    if (e->tp.active) {
        g_m5_tp_window_first = 0u;
        g_m5_tp_window_count = 0u;
        ds4_gpu_core_moe_set_expert_window(0u, 0u);
    }
    pthread_mutex_lock(&g_m5_shared_q4_mu);
    for (size_t i = 0; i < sizeof(g_m5_shared_q4) / sizeof(g_m5_shared_q4[0]); i++) {
        if (g_m5_shared_q4[i].engine == e) {
            ds4_gpu_tensor_free(g_m5_shared_q4[i].q4);
            memset(&g_m5_shared_q4[i], 0, sizeof(g_m5_shared_q4[i]));
        }
    }
    pthread_mutex_unlock(&g_m5_shared_q4_mu);
}

typedef struct {
    bool active;
    const ds4_gpu_tensor *in0;
    const ds4_gpu_tensor *in1;
    uint64_t write_off;
    uint64_t ret_off;
} m5_pending_wide;
static bool m5_mtp_prime_gpu(struct ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                             uint32_t pos, const ds4_gpu_tensor *tok_ids, const ds4_gpu_tensor *h_src,
                             uint32_t n_prime);
static uint32_t m5_next_moe_layer(uint32_t from);
static bool m5_prefill_stage_submit(const ds4_model *m, const ds4_weights *w, uint32_t il);
static bool m5_prefill_stage_prepare(const ds4_model *m, const ds4_weights *w, uint32_t il);
static int m5_prefill_stage_overlap_on(void);
static void m5_prefill_stage_cleanup(void);

typedef struct ds4_m5_workspace {
    uint32_t ctx_cap;
    uint32_t cap_tokens;
    uint32_t idx_scores_rows;
    bool shared;
    ds4_session *active_owner;
    ds4_gpu_tensor *work;
    ds4_gpu_tensor *tok_ids;
    ds4_gpu_tensor *embed;
    ds4_gpu_tensor *streams;
    ds4_gpu_tensor *xn;
    ds4_gpu_tensor *upd;
    ds4_gpu_tensor *upd2;
    ds4_gpu_tensor *ffn_normed;
    ds4_gpu_tensor *shortcut_normed;
    ds4_gpu_tensor *gate_ones;
    ds4_gpu_tensor *attn_part;
    ds4_gpu_tensor *qraw;
    ds4_gpu_tensor *qconv;
    ds4_gpu_tensor *kraw;
    ds4_gpu_tensor *kconv;
    ds4_gpu_tensor *vraw;
    ds4_gpu_tensor *vconv;
    ds4_gpu_tensor *decay_logits;
    ds4_gpu_tensor *beta_logits;
    ds4_gpu_tensor *g_gate;
    ds4_gpu_tensor *beta_g;
    ds4_gpu_tensor *gate_proj;
    ds4_gpu_tensor *o_scan;
    ds4_gpu_tensor *o_normed;
    ds4_gpu_tensor *aq;
    ds4_gpu_tensor *ak;
    ds4_gpu_tensor *av;
    ds4_gpu_tensor *aout;
    ds4_gpu_tensor *iq_in;
    ds4_gpu_tensor *iq_b;
    ds4_gpu_tensor *ik_raw;
    ds4_gpu_tensor *ik_normed;
    ds4_gpu_tensor *iw;
    ds4_gpu_tensor *idx_scores;
    ds4_gpu_tensor *sel;
    ds4_gpu_tensor *n_sel;
    ds4_gpu_tensor *dense_mid;
    ds4_gpu_tensor *shared_mid;
    ds4_gpu_tensor *shared_out;
    ds4_gpu_tensor *routed_out;
    ds4_gpu_tensor *latent_in;
    ds4_gpu_tensor *latent_sum;
    ds4_gpu_tensor *latent_norm;
    ds4_gpu_tensor *expert_part;
    ds4_gpu_tensor *expert_mid;
    ds4_gpu_tensor *expert_mid_all;
    ds4_gpu_tensor *router_logits;
    ds4_gpu_tensor *router_sel;
    ds4_gpu_tensor *router_w;
    ds4_gpu_tensor *logits;
    ds4_gpu_tensor *moe_rowidx;
    ds4_gpu_tensor *moe_slots;
    ds4_gpu_tensor *moe_xbuf;
    ds4_gpu_tensor *moe_outbuf;
    ds4_gpu_tensor *mtp_h;
    ds4_gpu_tensor *mtp_cat;
    ds4_gpu_tensor *mtp_cat_lo;
    ds4_gpu_tensor *mtp_cat_hi;
    ds4_gpu_tensor *mtp_x0;
    ds4_gpu_tensor *mtp_r1;
    ds4_gpu_tensor *mtp_n;
    ds4_gpu_tensor *mtp_tok_ids;
    ds4_gpu_tensor *mtp_logits;
    ds4_gpu_tensor *verify_argmax;
    ds4_gpu_tensor *mtp_argmax_tmp;
    uint32_t *host_sel;
    uint32_t host_sel_cap;
} ds4_m5_workspace;

typedef struct ds4_mistral5_gpu_graph {
    ds4_engine *engine;
    ds4_m5_workspace *ws;
    bool ws_shared;
    uint32_t ctx_cap;
    uint32_t pos;
    uint32_t cap_tokens;
    ds4_gpu_tensor *tok_ids;
    ds4_gpu_tensor *embed;
    ds4_gpu_tensor *streams;
    ds4_gpu_tensor *xn;
    ds4_gpu_tensor *upd;
    ds4_gpu_tensor *upd2;
    ds4_gpu_tensor *ffn_normed;
    ds4_gpu_tensor *shortcut_normed;
    ds4_gpu_tensor *gate_ones;
    ds4_gpu_tensor *attn_part;
    ds4_gpu_tensor *qraw;
    ds4_gpu_tensor *qconv;
    ds4_gpu_tensor *kraw;
    ds4_gpu_tensor *kconv;
    ds4_gpu_tensor *vraw;
    ds4_gpu_tensor *vconv;
    ds4_gpu_tensor *decay_logits;
    ds4_gpu_tensor *beta_logits;
    ds4_gpu_tensor *g_gate;
    ds4_gpu_tensor *beta_g;
    ds4_gpu_tensor *gate_proj;
    ds4_gpu_tensor *o_scan;
    ds4_gpu_tensor *o_normed;
    ds4_gpu_tensor *aq;
    ds4_gpu_tensor *ak;
    ds4_gpu_tensor *av;
    ds4_gpu_tensor *aout;
    ds4_gpu_tensor *iq_in;
    ds4_gpu_tensor *iq_b;
    ds4_gpu_tensor *ik_raw;
    ds4_gpu_tensor *ik_normed;
    ds4_gpu_tensor *iw;
    ds4_gpu_tensor *idx_scores;
    ds4_gpu_tensor *sel;
    ds4_gpu_tensor *n_sel;
    ds4_gpu_tensor *dense_mid;
    ds4_gpu_tensor *shared_mid;
    ds4_gpu_tensor *shared_out;
    ds4_gpu_tensor *routed_out;
    ds4_gpu_tensor *latent_in;
    ds4_gpu_tensor *latent_sum;
    ds4_gpu_tensor *latent_norm;
    ds4_gpu_tensor *expert_part;
    ds4_gpu_tensor *expert_mid;
    ds4_gpu_tensor *expert_mid_all;
    ds4_gpu_tensor *router_logits;
    ds4_gpu_tensor *router_sel;
    ds4_gpu_tensor *router_w;
    ds4_gpu_tensor *logits;
    ds4_gpu_tensor *moe_rowidx;
    ds4_gpu_tensor *moe_slots;
    ds4_gpu_tensor *moe_xbuf;
    ds4_gpu_tensor *moe_outbuf;
    ds4_gpu_tensor *mtp_h;
    ds4_gpu_tensor *mtp_cat;
    ds4_gpu_tensor *mtp_cat_lo;
    ds4_gpu_tensor *mtp_cat_hi;
    ds4_gpu_tensor *mtp_x0;
    ds4_gpu_tensor *mtp_r1;
    ds4_gpu_tensor *mtp_n;
    ds4_gpu_tensor *mtp_last;
    ds4_gpu_tensor *mtp_tok_ids;
    ds4_gpu_tensor *mtp_logits;
    ds4_gpu_tensor *verify_argmax;
    ds4_gpu_tensor *held_tok_ids;
    ds4_gpu_tensor *mtp_draft_ids;
    ds4_gpu_tensor *mtp_probs;
    ds4_gpu_tensor *mtp_stop;
    ds4_gpu_tensor *mtp_argmax_tmp;
    ds4_gpu_tensor *session_work;
    ds4_gpu_tensor *draft_head_q4;
    ds4_draft_head draft_head;
    ds4_gpu_tensor *conv_snap[DS4_MAX_LAYER];
    ds4_gpu_tensor *ssm_snap[DS4_MAX_LAYER];
    ds4_gpu_tensor *conv_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *ssm_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *k_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *v_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *ik_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *work;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t n_gdp;
    uint32_t n_mqa;
    uint32_t mtp_primed_pos;
    uint32_t last_spec_pos0;
    uint32_t last_spec_snap_count;
    float clamp_scale;
    uint32_t *host_sel;
    uint32_t host_sel_cap;
    uint64_t draft_cycles;
    uint64_t draft_proposed;
    uint32_t adapt_hist[4];
    uint32_t adapt_at;
    uint32_t last_adapt_depth;
    int predraft_token;
    uint32_t predraft_pos;
    uint32_t predraft_depth;
    float predraft_conf_tau;
    float predraft_keep_tau;
    const ds4_draft_head *predraft_sub_head;
    const ds4_gpu_tensor *predraft_q4_head;
    bool predraft_use_conf;
    bool predraft_gpu_stop;
    bool predraft_valid;
    bool imatrix_active;
    bool mtp_enabled;
    bool mtp_last_valid;
    bool keep_pending;
    bool held_encode;
    bool draft_head_q4_tried;
    bool draft_head_q4_shared;
    uint32_t dist_verify_rows;
    uint32_t dist_verify_pos0;
    int32_t dist_verify_argmax[M5_SPEC_MAX_T];
    bool dist_verify_argmax_valid;
    bool has_mtp_layer;
    uint32_t tp_world;
    uint32_t tp_rank;
    uint32_t tp_first;
    uint32_t tp_count;
    uint32_t tp_gdp_h0;
    uint32_t tp_gdp_nh;
    uint32_t tp_q_h0;
    uint32_t tp_q_nh;
    uint32_t tp_dense_c0;
    uint32_t tp_dense_nc;
    uint32_t tp_shared_c0;
    uint32_t tp_shared_nc;
    uint32_t tp_vocab_v0;
    uint32_t tp_vocab_nv;
    uint32_t tp_bound_world;
    bool tp_gdp;
    bool tp_attn;
    bool tp_ffn;
    bool tp_vocab_slice;
    bool tp_bound_gdp;
    bool tp_bound_attn;
    bool tp_bound_ffn;
    bool tp_bound_vocab_slice;
    ds4_gpu_tensor *const *tp_out;
    ds4_gpu_tensor *const *tp_in;
    ds4_gpu_tensor *const *tp_batch_out;
    ds4_gpu_tensor *const *tp_batch_in;
    ds4_gpu_tensor *tp_bounce_out;
    ds4_gpu_tensor *tp_bounce_in;
    ds4_gpu_tensor *tp_sum;
    ds4_gpu_tensor *tp_vocab_logits;
    bool tp_opt;
    bool allocate_ok;
} ds4_mistral5_gpu_graph;

static uint32_t g_m5_tp_plan_world;
static bool g_m5_tp_gdp_split;
static bool g_m5_tp_attn_split;
static bool g_m5_tp_ffn_split;
static bool g_m5_tp_vocab_split;
static bool g_m5_tp_opt;
static bool g_m5_tp_prefill_bf16;

static uint64_t m5_tp_row_bytes(const ds4_tensor *t) {
    if (!t || t->dim[1] == 0u) return 0u;
    return t->bytes / t->dim[1];
}

static uint32_t m5_tp_k_align(uint32_t type) {
    switch (type) {
    case DS4_TENSOR_Q4_K:
    case DS4_TENSOR_Q5_K:
    case DS4_TENSOR_Q6_K:
    case DS4_TENSOR_Q2_K:
    case DS4_TENSOR_IQ2_XXS:
        return 256u;
    case DS4_TENSOR_F32:
    case DS4_TENSOR_F16:
    case DS4_TENSOR_BF16:
        return 1u;
    default:
        return 32u;
    }
}

static uint32_t m5_tp_gdp_head_align(const ds4_weights *w) {
    uint32_t align = 1u;
    const uint32_t trunk = mistral5_main_blocks();
    for (uint32_t il = 0u; w && il < trunk; il++) {
        if (mistral5_mixer_kind(il) != 1u || !w->layer[il].m5_gdp_wo) continue;
        const uint32_t ka = m5_tp_k_align(w->layer[il].m5_gdp_wo->type);
        const uint32_t ha = ka > g_m5_v_dim ? (ka + g_m5_v_dim - 1u) / g_m5_v_dim : 1u;
        if (ha > align) align = ha;
    }
    return align;
}

static uint32_t m5_tp_attn_head_align(const ds4_weights *w) {
    uint32_t align = 1u;
    const uint32_t trunk = mistral5_main_blocks();
    for (uint32_t il = 0u; w && il < trunk; il++) {
        if (mistral5_mixer_kind(il) != 2u || !w->layer[il].attn_output) continue;
        const uint32_t ka = m5_tp_k_align(w->layer[il].attn_output->type);
        const uint32_t ha = ka > DS4_N_HEAD_DIM ? (ka + DS4_N_HEAD_DIM - 1u) / DS4_N_HEAD_DIM : 1u;
        if (ha > align) align = ha;
    }
    return align;
}

static uint32_t m5_tp_ffn_align(const ds4_weights *w, uint32_t kind) {
    uint32_t align = 32u;
    const uint32_t trunk = mistral5_main_blocks();
    for (uint32_t il = 0u; w && il < trunk; il++) {
        if (mistral5_ffn_kind(il) != kind) continue;
        const ds4_tensor *w2 = kind == 1u ? w->layer[il].m5_ffn_w2 : w->layer[il].m5_moe_shared_w2;
        if (!w2) continue;
        const uint32_t ka = m5_tp_k_align(w2->type);
        if (ka > align) align = ka;
    }
    return align;
}

static bool m5_tp_batch_rows_ok(const ds4_mistral5_gpu_graph *g, uint32_t T) {
    return g && g->tp_world >= 2u && T > 1u &&
           g->tp_batch_out != NULL && g->tp_batch_in != NULL && ds4_tp_rows_take_flag_gate(T);
}

static uint32_t m5_tp_window_slots(const ds4_mistral5_gpu_graph *g, uint32_t layer_start,
                                   uint32_t layer_end, uint32_t *slots) {
    uint32_t n = 0u;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const uint32_t mix = mistral5_mixer_kind(il);
        const uint32_t ffn = mistral5_ffn_kind(il);
        if ((mix == 1u && g->tp_gdp) || (mix == 2u && g->tp_attn))
            slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_ATTN);
        if (ffn == 2u) {
            slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_FFN);
            if (g->tp_ffn && !g->tp_opt) slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_SELECT);
        } else if (ffn == 1u && g->tp_ffn) {
            slots[n++] = ds4_tp_batch_slot(il, DS4_TP_GATE_FFN);
        }
    }
    return n;
}

static bool m5_tp_window_begin(const ds4_mistral5_gpu_graph *g, uint32_t T,
                               uint32_t layer_start, uint32_t layer_end, bool *armed) {
    *armed = false;
    if (!m5_tp_batch_rows_ok(g, T) || !g_tp_block_ctx) return true;
    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    const uint32_t n = m5_tp_window_slots(g, layer_start, layer_end, slots);
    if (n == 0u) return true;
    if (!ds4_tp_batch_block_begin(g_tp_block_ctx, T, slots, n, DS4_TP_BLOCK_WHOLE_ROWS)) {
        fprintf(stderr, "ds4: Mistral 5 tensor verify window could not arm (%u rows)\n", T);
        return false;
    }
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4-tp: rank %u armed a verify window: %u rows, %u of %u gates\n",
                g->tp_rank, T, n, (unsigned)mistral5_main_blocks() * (unsigned)DS4_TP_GATES_PER_LAYER);
    }
    *armed = true;
    return true;
}

static bool m5_tp_window_end(bool armed) {
    if (!armed) return true;
    if (ds4_tp_batch_block_end(g_tp_block_ctx)) return true;
    fprintf(stderr, "ds4: Mistral 5 tensor verify window did not close\n");
    return false;
}

static ds4_gpu_tensor *m5_tp_partial(ds4_mistral5_gpu_graph *g, uint32_t il, uint32_t gate, uint32_t T) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    return T == 1u ? (g->tp_out ? g->tp_out[slot] : NULL)
         : m5_tp_batch_rows_ok(g, T) ? g->tp_batch_out[slot]
         : g->tp_bounce_out;
}

static bool m5_tp_ffn_i64_gate(ds4_mistral5_gpu_graph *g, uint32_t il, uint32_t T,
                               uint32_t n0, ds4_gpu_tensor *dst0,
                               uint32_t n1, ds4_gpu_tensor *dst1) {
    const uint32_t total_elems = T * (n0 + n1);
    const uint64_t bytes = (uint64_t)total_elems * sizeof(int64_t);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (T == 1u) {
        if (!g->tp_out || !g->tp_in || !g->tp_out[slot] || !g->tp_in[slot]) return false;
        if (!ds4_gpu_tp_gate_encode(il, DS4_TP_GATE_FFN)) return false;
        mine = g->tp_out[slot];
        theirs = g->tp_in[slot];
    } else if (m5_tp_batch_rows_ok(g, T)) {
        if (!g->tp_batch_out[slot] || !g->tp_batch_in[slot]) return false;
        if (!ds4_gpu_tp_batch_gate_encode(il, DS4_TP_GATE_FFN, T)) return false;
        mine = g->tp_batch_out[slot];
        theirs = g->tp_batch_in[slot];
    } else {
        if (T > g->cap_tokens || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (!ds4_gpu_tp_big_gate_encode_kind(il, DS4_TP_GATE_FFN, T, g->tp_bounce_out, bytes,
                                             g->tp_bounce_in, bytes,
                                             DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_I64))
            return false;
        mine = g->tp_bounce_out;
        theirs = g->tp_bounce_in;
    }
    ds4_gpu_tensor *sum_i64 = g->tp_rank == 0u ? mine : theirs;
    if (g->tp_world == 2u) {
        if (!g->tp_sum || !ds4_gpu_core_moe_exact_add_tensor(g->tp_sum, mine, theirs, total_elems))
            return false;
        sum_i64 = g->tp_sum;
    }
    bool ok = ds4_gpu_core_moe_exact_to_f32_tensor(dst0, sum_i64, T * n0) != 0;
    if (ok && n1 > 0u && dst1) {
        ds4_gpu_tensor *hi = ds4_gpu_tensor_view(sum_i64, (uint64_t)T * n0 * sizeof(int64_t),
                                                 (uint64_t)T * n1 * sizeof(int64_t));
        ok = hi && ds4_gpu_core_moe_exact_to_f32_tensor(dst1, hi, T * n1) != 0;
        ds4_gpu_tensor_free(hi);
    }
    return ok;
}

static bool m5_tp_use_bf16_big_gate(const ds4_mistral5_gpu_graph *g, uint32_t T, uint32_t latent) {
    return g && g->tp_world >= 2u && g_m5_tp_prefill_bf16 && T > 1u && !m5_tp_batch_rows_ok(g, T) &&
           (((uint64_t)T * latent * sizeof(uint16_t)) & 255ull) == 0ull;
}

static bool m5_tp_ffn_bf16_big_gate(ds4_mistral5_gpu_graph *g, uint32_t il, uint32_t T,
                                    uint32_t n0, ds4_gpu_tensor *dst0,
                                    uint32_t n1, ds4_gpu_tensor *dst1) {
    if (!g || !dst0 || T > g->cap_tokens || !g->tp_bounce_out || !g->tp_bounce_in) return false;
    const uint32_t e0 = T * n0, e1 = T * n1;
    const uint64_t b0 = (uint64_t)e0 * sizeof(uint16_t), b1 = (uint64_t)e1 * sizeof(uint16_t);
    if (ds4_gpu_tensor_copy_f32_bf16_rne(g->tp_bounce_out, 0, dst0, 0, e0) == 0) return false;
    if (e1 > 0u) {
        if (!dst1 || ds4_gpu_tensor_copy_f32_bf16_rne(g->tp_bounce_out, b0, dst1, 0, e1) == 0)
            return false;
    }
    if (!ds4_gpu_tp_big_gate_encode_kind(il, DS4_TP_GATE_FFN, T, g->tp_bounce_out, b0 + b1,
                                         g->tp_bounce_in, b0 + b1,
                                         DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_BF16))
        return false;
    ds4_gpu_tensor *mine = g->tp_bounce_out, *theirs = g->tp_bounce_in;
    const ds4_gpu_tensor *a0 = g->tp_rank == 0u ? mine : theirs;
    const ds4_gpu_tensor *b0_in = g->tp_rank == 0u ? theirs : mine;
    bool ok = g->tp_world == 2u
        ? ds4_gpu_add_bf16_tensor(dst0, a0, b0_in, e0) != 0
        : ds4_gpu_tensor_copy_high_half_f32(dst0, 0, a0, 0, e0) != 0;
    if (ok && e1 > 0u && dst1) {
        ds4_gpu_tensor *hi_m = ds4_gpu_tensor_view(mine, b0, b1);
        ds4_gpu_tensor *hi_t = ds4_gpu_tensor_view(theirs, b0, b1);
        const ds4_gpu_tensor *a1 = g->tp_rank == 0u ? hi_m : hi_t;
        const ds4_gpu_tensor *b1_in = g->tp_rank == 0u ? hi_t : hi_m;
        ok = hi_m && hi_t &&
             (g->tp_world == 2u
                  ? ds4_gpu_add_bf16_tensor(dst1, a1, b1_in, e1) != 0
                  : ds4_gpu_tensor_copy_high_half_f32(dst1, 0, a1, 0, e1) != 0);
        ds4_gpu_tensor_free(hi_m);
        ds4_gpu_tensor_free(hi_t);
    }
    return ok;
}

static bool m5_tp_reduce_tensor(ds4_mistral5_gpu_graph *g, uint32_t il, uint32_t gate,
                                uint32_t T, uint32_t width, ds4_gpu_tensor *buf) {
    if (!g || g->tp_world < 2u) return true;
    if (!buf || T == 0u || width == 0u || width > DS4_N_EMBD) return false;
    const uint64_t bytes = (uint64_t)T * (uint64_t)width * sizeof(float);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    ds4_gpu_tensor *mine = NULL, *theirs = NULL;
    if (T == 1u) {
        if (!g->tp_out || !g->tp_in || !g->tp_out[slot] || !g->tp_in[slot]) return false;
        if (ds4_gpu_tensor_copy(g->tp_out[slot], 0, buf, 0, bytes) == 0) return false;
        if (!ds4_gpu_tp_gate_encode(il, gate)) return false;
        mine = g->tp_out[slot];
        theirs = g->tp_in[slot];
    } else if (m5_tp_batch_rows_ok(g, T)) {
        if (!g->tp_batch_out[slot] || !g->tp_batch_in[slot]) return false;
        if (ds4_gpu_tensor_copy(g->tp_batch_out[slot], 0, buf, 0, bytes) == 0) return false;
        if (!ds4_gpu_tp_batch_gate_encode(il, gate, T)) return false;
        mine = g->tp_batch_out[slot];
        theirs = g->tp_batch_in[slot];
    } else if (g_m5_tp_prefill_bf16) {
        const uint32_t elems = T * width;
        const uint64_t bf16_bytes = (uint64_t)elems * sizeof(uint16_t);
        if (T > g->cap_tokens || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (ds4_gpu_tensor_copy_f32_bf16_rne(g->tp_bounce_out, 0, buf, 0, elems) == 0) return false;
        if (!ds4_gpu_tp_big_gate_encode_kind(il, gate, T, g->tp_bounce_out, bf16_bytes,
                                             g->tp_bounce_in, bf16_bytes,
                                             DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_BF16))
            return false;
        mine = g->tp_bounce_out;
        theirs = g->tp_bounce_in;
        if (g->tp_world == 2u) {
            return ds4_gpu_add_bf16_tensor(buf, g->tp_rank == 0u ? mine : theirs,
                                           g->tp_rank == 0u ? theirs : mine, elems) != 0;
        }
        return ds4_gpu_tensor_copy_high_half_f32(buf, 0, g->tp_rank == 0u ? mine : theirs, 0, elems) != 0;
    } else {
        if (T > g->cap_tokens || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (ds4_gpu_tensor_copy(g->tp_bounce_out, 0, buf, 0, bytes) == 0) return false;
        if (!ds4_gpu_tp_big_gate_encode_kind(il, gate, T, g->tp_bounce_out, bytes,
                                             g->tp_bounce_in, bytes, DS4_TP_BIG_SHAPE_REDUCE))
            return false;
        mine = g->tp_bounce_out;
        theirs = g->tp_bounce_in;
    }
    if (g->tp_world == 2u) {
        return ds4_gpu_add_tensor(buf, g->tp_rank == 0u ? mine : theirs,
                                  g->tp_rank == 0u ? theirs : mine, T * width) != 0;
    }
    return ds4_gpu_tensor_copy(buf, 0, g->tp_rank == 0u ? mine : theirs, 0, bytes) != 0;
}

static bool m5_flush_keep(ds4_mistral5_gpu_graph *g) {
    if (!g) return true;
    g->predraft_valid = false;
    if (!g->keep_pending) return true;
    g->keep_pending = false;
    bool ok = true;
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    if (ds4_gpu_wait_committed() == 0) ok = false;
    return ok;
}

static bool m5_flush_keep_session(ds4_session *s, ds4_mistral5_gpu_graph *g) {
    if (s) ds4_spec_held_drop(&s->spec_held);
    return m5_flush_keep(g);
}

static bool m5_ws_claim(ds4_m5_workspace *ws, ds4_session *owner) {
    if (!ws) return true;
    ds4_session *prev = ws->active_owner;
    if (prev && prev != owner) {
        if (prev->m5_graph) prev->m5_graph->last_spec_snap_count = 0u;
        if (!m5_flush_keep_session(prev, prev->m5_graph)) {
            prev->checkpoint_valid = false;
            ws->active_owner = NULL;
            return false;
        }
    }
    ws->active_owner = owner;
    return true;
}

static bool m5_engine_shares_workspace(const ds4_engine *e) {
    return e && e->backend == DS4_BACKEND_METAL && ds4_engine_session_workspace_allowed(e);
}

static ds4_gpu_tensor *m5_carve(ds4_gpu_tensor *base, uint64_t *at, uint64_t floats) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(base, *at * sizeof(float), floats * sizeof(float));
    *at += (floats + 63ull) & ~63ull;
    return v;
}

static uint64_t m5_workspace_floats(uint64_t T, uint64_t ctx_cap) {
    const uint64_t E = DS4_N_EMBD;
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t odim = (uint64_t)g_m5_v_heads * g_m5_v_dim;
    const uint64_t qdim_mqa = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kvdim_mqa = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_q = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_heads = DS4_N_INDEXER_HEAD;
    const uint64_t topk = (uint64_t)DS4_N_INDEXER_TOP_K;
    const uint64_t n_expert = DS4_N_EXPERT;
    const uint64_t n_used = DS4_N_EXPERT_USED;
    const uint64_t latent = DS4_N_MOE_LATENT;
    const uint64_t ff_exp = DS4_N_FF_EXP;
    const uint64_t ff_shared = (uint64_t)g_ds4_shape.n_ff_shared;
    const uint64_t ff_dense = DS4_N_FF_DENSE;
    const uint64_t idx_rows = T < 512ull ? (T < M5_WIDE_MAX_ROWS ? M5_WIDE_MAX_ROWS : T) : 512ull;
    uint64_t total = 0;
#define M5_COUNT(n_) do { total += ((uint64_t)(n_) + 63ull) & ~63ull; } while (0)
    M5_COUNT(T < M5_WIDE_MAX_ROWS ? M5_WIDE_MAX_ROWS : T);
    M5_COUNT(T * E);
    M5_COUNT(T * 3u * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * qdim_mqa);
    M5_COUNT(ds4_gpu_core_gqa_attn_part_floats(M5_SPEC_MAX_T, DS4_N_HEAD, DS4_N_HEAD_DIM));
    M5_COUNT(T * qdim);
    M5_COUNT(T * qdim);
    M5_COUNT(T * kdim);
    M5_COUNT(T * kdim);
    M5_COUNT(T * vdim);
    M5_COUNT(T * vdim);
    M5_COUNT(T * g_m5_v_heads);
    M5_COUNT(T * g_m5_v_heads * g_m5_householder);
    M5_COUNT(T * g_m5_v_heads);
    M5_COUNT(T * g_m5_v_heads * g_m5_householder);
    M5_COUNT(T * odim);
    M5_COUNT(T * odim);
    M5_COUNT(T * odim);
    M5_COUNT(T * qdim_mqa);
    M5_COUNT(T * kvdim_mqa);
    M5_COUNT(T * kvdim_mqa);
    M5_COUNT(T * qdim_mqa);
    M5_COUNT(T * E);
    M5_COUNT(T * idx_q);
    M5_COUNT(T * idx_dim);
    M5_COUNT(T * idx_dim);
    M5_COUNT(T * idx_heads);
    M5_COUNT(idx_rows * ctx_cap);
    M5_COUNT(T * topk);
    M5_COUNT(T);
    M5_COUNT(T * ff_dense);
    M5_COUNT(T * ff_shared);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * latent);
    M5_COUNT(T * latent);
    M5_COUNT(T * latent);
    M5_COUNT(T * n_used * latent);
    M5_COUNT(T * ff_exp);
    M5_COUNT(T * n_used * ff_exp);
    M5_COUNT(T * n_expert);
    M5_COUNT(T * n_used);
    M5_COUNT(T * n_used);
    M5_COUNT((uint64_t)M5_WIDE_MAX_ROWS * DS4_N_VOCAB);
    M5_COUNT(T * n_expert);
    M5_COUNT(T * n_expert);
    M5_COUNT(T * latent);
    M5_COUNT(T * latent);
    M5_COUNT(T * E);
    M5_COUNT(T * 2u * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T * E);
    M5_COUNT(T + (uint64_t)M5_SPEC_MAX_T * DS4_SESSION_BATCH_ROWS);
    M5_COUNT(DS4_N_VOCAB);
    M5_COUNT(M5_WIDE_MAX_ROWS);
    M5_COUNT(((DS4_N_VOCAB + 4095u) / 4096u) * 4u);
#undef M5_COUNT
    return total;
}

static void m5_workspace_free(void *ptr) {
    ds4_m5_workspace *ws = ptr;
    if (!ws) return;
    ds4_gpu_tensor_free(ws->tok_ids);
    ds4_gpu_tensor_free(ws->embed);
    ds4_gpu_tensor_free(ws->streams);
    ds4_gpu_tensor_free(ws->xn);
    ds4_gpu_tensor_free(ws->upd);
    ds4_gpu_tensor_free(ws->upd2);
    ds4_gpu_tensor_free(ws->ffn_normed);
    ds4_gpu_tensor_free(ws->shortcut_normed);
    ds4_gpu_tensor_free(ws->gate_ones);
    ds4_gpu_tensor_free(ws->attn_part);
    ds4_gpu_tensor_free(ws->qraw);
    ds4_gpu_tensor_free(ws->qconv);
    ds4_gpu_tensor_free(ws->kraw);
    ds4_gpu_tensor_free(ws->kconv);
    ds4_gpu_tensor_free(ws->vraw);
    ds4_gpu_tensor_free(ws->vconv);
    ds4_gpu_tensor_free(ws->decay_logits);
    ds4_gpu_tensor_free(ws->beta_logits);
    ds4_gpu_tensor_free(ws->g_gate);
    ds4_gpu_tensor_free(ws->beta_g);
    ds4_gpu_tensor_free(ws->gate_proj);
    ds4_gpu_tensor_free(ws->o_scan);
    ds4_gpu_tensor_free(ws->o_normed);
    ds4_gpu_tensor_free(ws->aq);
    ds4_gpu_tensor_free(ws->ak);
    ds4_gpu_tensor_free(ws->av);
    ds4_gpu_tensor_free(ws->aout);
    ds4_gpu_tensor_free(ws->iq_in);
    ds4_gpu_tensor_free(ws->iq_b);
    ds4_gpu_tensor_free(ws->ik_raw);
    ds4_gpu_tensor_free(ws->ik_normed);
    ds4_gpu_tensor_free(ws->iw);
    ds4_gpu_tensor_free(ws->idx_scores);
    ds4_gpu_tensor_free(ws->sel);
    ds4_gpu_tensor_free(ws->n_sel);
    ds4_gpu_tensor_free(ws->dense_mid);
    ds4_gpu_tensor_free(ws->shared_mid);
    ds4_gpu_tensor_free(ws->shared_out);
    ds4_gpu_tensor_free(ws->routed_out);
    ds4_gpu_tensor_free(ws->latent_in);
    ds4_gpu_tensor_free(ws->latent_sum);
    ds4_gpu_tensor_free(ws->latent_norm);
    ds4_gpu_tensor_free(ws->expert_part);
    ds4_gpu_tensor_free(ws->expert_mid);
    ds4_gpu_tensor_free(ws->expert_mid_all);
    ds4_gpu_tensor_free(ws->router_logits);
    ds4_gpu_tensor_free(ws->router_sel);
    ds4_gpu_tensor_free(ws->router_w);
    ds4_gpu_tensor_free(ws->logits);
    ds4_gpu_tensor_free(ws->moe_rowidx);
    ds4_gpu_tensor_free(ws->moe_slots);
    ds4_gpu_tensor_free(ws->moe_xbuf);
    ds4_gpu_tensor_free(ws->moe_outbuf);
    ds4_gpu_tensor_free(ws->mtp_h);
    ds4_gpu_tensor_free(ws->mtp_cat_lo);
    ds4_gpu_tensor_free(ws->mtp_cat_hi);
    ds4_gpu_tensor_free(ws->mtp_cat);
    ds4_gpu_tensor_free(ws->mtp_x0);
    ds4_gpu_tensor_free(ws->mtp_r1);
    ds4_gpu_tensor_free(ws->mtp_n);
    ds4_gpu_tensor_free(ws->mtp_tok_ids);
    ds4_gpu_tensor_free(ws->mtp_logits);
    ds4_gpu_tensor_free(ws->verify_argmax);
    ds4_gpu_tensor_free(ws->mtp_argmax_tmp);
    ds4_gpu_tensor_free(ws->work);
    free(ws->host_sel);
    free(ws);
}

static ds4_m5_workspace *m5_workspace_alloc(uint32_t ctx_cap, uint32_t cap_tokens) {
    ds4_m5_workspace *ws = calloc(1, sizeof(*ws));
    if (!ws) return NULL;
    ws->ctx_cap = ctx_cap;
    ws->cap_tokens = cap_tokens;
    const uint32_t E = DS4_N_EMBD;
    const uint64_t T = cap_tokens;
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t odim = (uint64_t)g_m5_v_heads * g_m5_v_dim;
    const uint64_t qdim_mqa = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kvdim_mqa = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_q = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_heads = DS4_N_INDEXER_HEAD;
    const uint64_t topk = (uint64_t)DS4_N_INDEXER_TOP_K;
    const uint64_t n_expert = DS4_N_EXPERT;
    const uint64_t n_used = DS4_N_EXPERT_USED;
    const uint64_t latent = DS4_N_MOE_LATENT;
    const uint64_t ff_exp = DS4_N_FF_EXP;
    const uint64_t ff_shared = (uint64_t)g_ds4_shape.n_ff_shared;
    const uint64_t ff_dense = DS4_N_FF_DENSE;
    const uint64_t idx_rows = T < 512ull ? (T < M5_WIDE_MAX_ROWS ? M5_WIDE_MAX_ROWS : T) : 512ull;
    ws->idx_scores_rows = (uint32_t)idx_rows;

    const uint64_t total = m5_workspace_floats(T, ctx_cap);
    ws->work = ds4_gpu_tensor_alloc(total * sizeof(float));
    if (!ws->work) { m5_workspace_free(ws); return NULL; }
    uint64_t at = 0;
    ws->tok_ids = m5_carve(ws->work, &at, T < M5_WIDE_MAX_ROWS ? M5_WIDE_MAX_ROWS : T);
    ws->embed = m5_carve(ws->work, &at, T * E);
    ws->streams = m5_carve(ws->work, &at, T * 3u * E);
    ws->xn = m5_carve(ws->work, &at, T * E);
    ws->upd = m5_carve(ws->work, &at, T * E);
    ws->upd2 = m5_carve(ws->work, &at, T * E);
    ws->ffn_normed = m5_carve(ws->work, &at, T * E);
    ws->shortcut_normed = m5_carve(ws->work, &at, T * E);
    ws->gate_ones = m5_carve(ws->work, &at, T * qdim_mqa);
    ws->attn_part = m5_carve(ws->work, &at, ds4_gpu_core_gqa_attn_part_floats(M5_SPEC_MAX_T, DS4_N_HEAD, DS4_N_HEAD_DIM));
    ws->qraw = m5_carve(ws->work, &at, T * qdim);
    ws->qconv = m5_carve(ws->work, &at, T * qdim);
    ws->kraw = m5_carve(ws->work, &at, T * kdim);
    ws->kconv = m5_carve(ws->work, &at, T * kdim);
    ws->vraw = m5_carve(ws->work, &at, T * vdim);
    ws->vconv = m5_carve(ws->work, &at, T * vdim);
    ws->decay_logits = m5_carve(ws->work, &at, T * g_m5_v_heads);
    ws->beta_logits = m5_carve(ws->work, &at, T * g_m5_v_heads * g_m5_householder);
    ws->g_gate = m5_carve(ws->work, &at, T * g_m5_v_heads);
    ws->beta_g = m5_carve(ws->work, &at, T * g_m5_v_heads * g_m5_householder);
    ws->gate_proj = m5_carve(ws->work, &at, T * odim);
    ws->o_scan = m5_carve(ws->work, &at, T * odim);
    ws->o_normed = m5_carve(ws->work, &at, T * odim);
    ws->aq = m5_carve(ws->work, &at, T * qdim_mqa);
    ws->ak = m5_carve(ws->work, &at, T * kvdim_mqa);
    ws->av = m5_carve(ws->work, &at, T * kvdim_mqa);
    ws->aout = m5_carve(ws->work, &at, T * qdim_mqa);
    ws->iq_in = m5_carve(ws->work, &at, T * E);
    ws->iq_b = m5_carve(ws->work, &at, T * idx_q);
    ws->ik_raw = m5_carve(ws->work, &at, T * idx_dim);
    ws->ik_normed = m5_carve(ws->work, &at, T * idx_dim);
    ws->iw = m5_carve(ws->work, &at, T * idx_heads);
    ws->idx_scores = m5_carve(ws->work, &at, idx_rows * ctx_cap);
    ws->sel = m5_carve(ws->work, &at, T * topk);
    ws->n_sel = m5_carve(ws->work, &at, T);
    ws->dense_mid = m5_carve(ws->work, &at, T * ff_dense);
    ws->shared_mid = m5_carve(ws->work, &at, T * ff_shared);
    ws->shared_out = m5_carve(ws->work, &at, T * E);
    ws->routed_out = m5_carve(ws->work, &at, T * E);
    ws->latent_in = m5_carve(ws->work, &at, T * latent);
    ws->latent_sum = m5_carve(ws->work, &at, T * latent);
    ws->latent_norm = m5_carve(ws->work, &at, T * latent);
    ws->expert_part = m5_carve(ws->work, &at, T * n_used * latent);
    ws->expert_mid = m5_carve(ws->work, &at, T * ff_exp);
    ws->expert_mid_all = m5_carve(ws->work, &at, T * n_used * ff_exp);
    ws->router_logits = m5_carve(ws->work, &at, T * n_expert);
    ws->router_sel = m5_carve(ws->work, &at, T * n_used);
    ws->router_w = m5_carve(ws->work, &at, T * n_used);
    ws->logits = m5_carve(ws->work, &at, (uint64_t)M5_WIDE_MAX_ROWS * DS4_N_VOCAB);
    ws->moe_rowidx = m5_carve(ws->work, &at, T * n_expert);
    ws->moe_slots = m5_carve(ws->work, &at, T * n_expert);
    ws->moe_xbuf = m5_carve(ws->work, &at, T * latent);
    ws->moe_outbuf = m5_carve(ws->work, &at, T * latent);
    ws->mtp_h = m5_carve(ws->work, &at, T * E);
    ws->mtp_cat = m5_carve(ws->work, &at, T * 2u * E);
    ws->mtp_x0 = m5_carve(ws->work, &at, T * E);
    ws->mtp_r1 = m5_carve(ws->work, &at, T * E);
    ws->mtp_n = m5_carve(ws->work, &at, T * E);
    ws->mtp_tok_ids = m5_carve(ws->work, &at, T + (uint64_t)M5_SPEC_MAX_T * DS4_SESSION_BATCH_ROWS);
    ws->mtp_logits = m5_carve(ws->work, &at, DS4_N_VOCAB);
    ws->verify_argmax = m5_carve(ws->work, &at, M5_WIDE_MAX_ROWS);
    ws->mtp_argmax_tmp = m5_carve(ws->work, &at, ((DS4_N_VOCAB + 4095u) / 4096u) * 4u);
    if (at > total) {
        fprintf(stderr, "m5: workspace carve %llu > %llu\n", (unsigned long long)at, (unsigned long long)total);
        m5_workspace_free(ws);
        return NULL;
    }
    ws->mtp_cat_lo = ds4_gpu_tensor_view(ws->mtp_cat, 0, (uint64_t)E * sizeof(float));
    ws->mtp_cat_hi = ds4_gpu_tensor_view(ws->mtp_cat, (uint64_t)E * sizeof(float), (uint64_t)E * sizeof(float));
    if (!ws->mtp_cat_lo || !ws->mtp_cat_hi ||
        ds4_gpu_tensor_fill_f32(ws->gate_ones, 100.0f, T * qdim_mqa) == 0) {
        m5_workspace_free(ws);
        return NULL;
    }
    ws->host_sel_cap = M5_WIDE_MAX_ROWS * (uint32_t)n_used;
    ws->host_sel = xmalloc((size_t)ws->host_sel_cap * sizeof(uint32_t));
    return ws;
}

static void m5_graph_bind_workspace(ds4_mistral5_gpu_graph *g, ds4_m5_workspace *ws) {
    g->ws = ws;
    g->work = ws->work;
    g->tok_ids = ws->tok_ids;
    g->embed = ws->embed;
    g->streams = ws->streams;
    g->xn = ws->xn;
    g->upd = ws->upd;
    g->upd2 = ws->upd2;
    g->ffn_normed = ws->ffn_normed;
    g->shortcut_normed = ws->shortcut_normed;
    g->gate_ones = ws->gate_ones;
    g->attn_part = ws->attn_part;
    g->qraw = ws->qraw;
    g->qconv = ws->qconv;
    g->kraw = ws->kraw;
    g->kconv = ws->kconv;
    g->vraw = ws->vraw;
    g->vconv = ws->vconv;
    g->decay_logits = ws->decay_logits;
    g->beta_logits = ws->beta_logits;
    g->g_gate = ws->g_gate;
    g->beta_g = ws->beta_g;
    g->gate_proj = ws->gate_proj;
    g->o_scan = ws->o_scan;
    g->o_normed = ws->o_normed;
    g->aq = ws->aq;
    g->ak = ws->ak;
    g->av = ws->av;
    g->aout = ws->aout;
    g->iq_in = ws->iq_in;
    g->iq_b = ws->iq_b;
    g->ik_raw = ws->ik_raw;
    g->ik_normed = ws->ik_normed;
    g->iw = ws->iw;
    g->idx_scores = ws->idx_scores;
    g->sel = ws->sel;
    g->n_sel = ws->n_sel;
    g->dense_mid = ws->dense_mid;
    g->shared_mid = ws->shared_mid;
    g->shared_out = ws->shared_out;
    g->routed_out = ws->routed_out;
    g->latent_in = ws->latent_in;
    g->latent_sum = ws->latent_sum;
    g->latent_norm = ws->latent_norm;
    g->expert_part = ws->expert_part;
    g->expert_mid = ws->expert_mid;
    g->expert_mid_all = ws->expert_mid_all;
    g->router_logits = ws->router_logits;
    g->router_sel = ws->router_sel;
    g->router_w = ws->router_w;
    g->logits = ws->logits;
    g->moe_rowidx = ws->moe_rowidx;
    g->moe_slots = ws->moe_slots;
    g->moe_xbuf = ws->moe_xbuf;
    g->moe_outbuf = ws->moe_outbuf;
    g->mtp_h = ws->mtp_h;
    g->mtp_cat = ws->mtp_cat;
    g->mtp_cat_lo = ws->mtp_cat_lo;
    g->mtp_cat_hi = ws->mtp_cat_hi;
    g->mtp_x0 = ws->mtp_x0;
    g->mtp_r1 = ws->mtp_r1;
    g->mtp_n = ws->mtp_n;
    g->mtp_tok_ids = ws->mtp_tok_ids;
    g->mtp_logits = ws->mtp_logits;
    g->verify_argmax = ws->verify_argmax;
    g->mtp_argmax_tmp = ws->mtp_argmax_tmp;
    g->host_sel = ws->host_sel;
    g->host_sel_cap = ws->host_sel_cap;
}

static bool m5_graph_alloc(ds4_mistral5_gpu_graph *g, ds4_engine *e, uint32_t ctx_cap, uint32_t cap_tokens,
                           uint32_t layer_start, uint32_t layer_end) {
    memset(g, 0, sizeof(*g));
    g->engine = e;
    g->ctx_cap = ctx_cap;
    g->cap_tokens = cap_tokens;
    g->clamp_scale = required_f32(&e->model, "mistral5.activation_tanh_clamp_scale");
    const uint32_t trunk = mistral5_main_blocks();
    if (layer_end >= trunk) layer_end = trunk - 1u;
    if (layer_start > layer_end) return false;
    const uint32_t E = DS4_N_EMBD;
    const bool tp_on = e->tp.active && e->tp.ctx != NULL;
    const uint32_t tp_world = tp_on ? ds4_tp_world(e->tp.ctx) : 0u;
    const uint32_t tp_rank = tp_on ? (uint32_t)e->tp.rank : 0u;
    const bool tp_gdp = tp_on && g_m5_tp_gdp_split && tp_world >= 2u && tp_world <= g_m5_v_heads;
    const bool tp_attn = tp_on && g_m5_tp_attn_split && tp_world >= 2u && tp_world <= DS4_N_HEAD;
    const bool tp_ffn = tp_on && g_m5_tp_ffn_split && tp_world >= 2u;
    uint32_t gdp_h0 = 0u, gdp_nh = g_m5_v_heads;
    uint32_t q_h0 = 0u, q_nh = DS4_N_HEAD;
    uint32_t dense_c0 = 0u, dense_nc = DS4_N_FF_DENSE;
    uint32_t shared_c0 = 0u, shared_nc = g_ds4_shape.n_ff_shared;
    uint32_t exp_first = 0u, exp_count = DS4_N_EXPERT;
    if (tp_on) {
        ds4_tp_expert_range(tp_rank, tp_world, DS4_N_EXPERT, &exp_first, &exp_count);
        if (tp_gdp)
            ds4_tp_dense_split_by_shares(tp_rank, tp_world, g_m5_v_heads,
                                         m5_tp_gdp_head_align(&e->weights), &gdp_h0, &gdp_nh);
        if (tp_attn)
            ds4_tp_dense_split_by_shares(tp_rank, tp_world, DS4_N_HEAD,
                                         m5_tp_attn_head_align(&e->weights), &q_h0, &q_nh);
        if (tp_ffn) {
            ds4_tp_dense_split_by_shares(tp_rank, tp_world, DS4_N_FF_DENSE,
                                         m5_tp_ffn_align(&e->weights, 1u), &dense_c0, &dense_nc);
            ds4_tp_dense_split_by_shares(tp_rank, tp_world, g_ds4_shape.n_ff_shared,
                                         m5_tp_ffn_align(&e->weights, 2u), &shared_c0, &shared_nc);
        }
    }
    const uint64_t qdim = (uint64_t)gdp_nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)gdp_nh * g_m5_v_dim * g_m5_householder;
    const uint64_t kvdim_mqa = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;

    const bool share = m5_engine_shares_workspace(e);
    ds4_m5_workspace *ws = NULL;
    if (share) {
        ds4_m5_workspace *held = e->session_workspace;
        char why[128] = "";
        if (held)
            snprintf(why, sizeof(why), "holds ctx %u / chunk %u where this session needs %u / %u",
                     held->ctx_cap, held->cap_tokens, ctx_cap, cap_tokens);
        ws = held
            ? ds4_engine_session_workspace_lend(e, held->ctx_cap >= ctx_cap && held->cap_tokens >= cap_tokens,
                                                "Mistral 5", why)
            : NULL;
        if (ws) {
            e->session_workspace_users++;
            g->ws_shared = true;
        } else if (!e->session_workspace) {
            ws = m5_workspace_alloc(ctx_cap, cap_tokens);
            if (!ws) return false;
            ws->shared = true;
            e->session_workspace = ws;
            e->session_workspace_users = 1u;
            g->ws_shared = true;
        }
    }
    if (!ws) {
        ws = m5_workspace_alloc(ctx_cap, cap_tokens);
        if (!ws) return false;
        g->ws_shared = false;
    }
    m5_graph_bind_workspace(g, ws);

    const uint64_t sw_floats = ((uint64_t)E + 63ull) + (M5_SPEC_MAX_T + 1u + 63ull) +
                               (M5_SPEC_MAX_T + 63ull) + (4u + 63ull);
    g->session_work = ds4_gpu_tensor_alloc(sw_floats * sizeof(float));
    if (!g->session_work) return false;
    uint64_t sat = 0;
    g->mtp_last = m5_carve(g->session_work, &sat, E);
    g->held_tok_ids = m5_carve(g->session_work, &sat, M5_SPEC_MAX_T + 1u);
    g->mtp_probs = m5_carve(g->session_work, &sat, M5_SPEC_MAX_T);
    g->mtp_stop = m5_carve(g->session_work, &sat, 4u);
    g->mtp_draft_ids = g->held_tok_ids
        ? ds4_gpu_tensor_view(g->held_tok_ids, sizeof(int32_t), (uint64_t)M5_SPEC_MAX_T * sizeof(int32_t))
        : NULL;
    if (!g->mtp_last || !g->held_tok_ids || !g->mtp_probs || !g->mtp_stop || !g->mtp_draft_ids)
        return false;

    bool ok = true;
    const uint64_t conv_dim = qdim + kdim + vdim;
    const bool alloc_mtp = g_m5_mtp_layers != 0u && layer_end + 1u == trunk &&
                           (!tp_on || tp_rank == 0u) &&
                           (e->weights.bound_nextn ||
                            (trunk < DS4_N_LAYER && e->weights.layer[trunk].attn_q != NULL));
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const bool in_trunk = il >= layer_start && il <= layer_end;
        const bool is_mtp = alloc_mtp && il >= trunk;
        if (!in_trunk && !is_mtp) continue;
        if (mistral5_mixer_kind(il) == 1u) {
            g->conv_state[il] = ds4_gpu_tensor_alloc((uint64_t)(g_m5_conv - 1u) * conv_dim * sizeof(float));
            g->ssm_state[il] = ds4_gpu_tensor_alloc((uint64_t)gdp_nh * g_m5_v_dim * g_m5_qk_dim * sizeof(float));
            if (!g->conv_state[il] || !g->ssm_state[il]) ok = false;
            if (g_m5_mtp_layers != 0u) {
                g->conv_snap[il] = ds4_gpu_tensor_alloc((uint64_t)M5_SPEC_MAX_SNAP * (g_m5_conv - 1u) * conv_dim * sizeof(float));
                g->ssm_snap[il] = ds4_gpu_tensor_alloc((uint64_t)M5_SPEC_MAX_SNAP * gdp_nh * g_m5_v_dim * g_m5_qk_dim * sizeof(float));
                if (!g->conv_snap[il] || !g->ssm_snap[il]) ok = false;
            }
            g->n_gdp++;
        } else if (mistral5_mixer_kind(il) == 2u) {
            g->k_cache[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * kvdim_mqa * 2u);
            g->v_cache[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * kvdim_mqa * 2u);
            g->ik_cache[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * idx_dim * sizeof(float));
            if (!g->k_cache[il] || !g->v_cache[il] || !g->ik_cache[il]) ok = false;
            g->n_mqa++;
        }
    }
    if (!ok) return false;
    g->layer_start = layer_start;
    g->layer_end = layer_end;
    g->has_mtp_layer = alloc_mtp;
    if (tp_on) {
        g->tp_world = tp_world;
        g->tp_rank = tp_rank;
        g->tp_first = exp_first;
        g->tp_count = exp_count;
        g->tp_gdp = tp_gdp;
        g->tp_attn = tp_attn;
        g->tp_ffn = tp_ffn;
        g->tp_gdp_h0 = gdp_h0;
        g->tp_gdp_nh = gdp_nh;
        g->tp_q_h0 = q_h0;
        g->tp_q_nh = q_nh;
        g->tp_dense_c0 = dense_c0;
        g->tp_dense_nc = dense_nc;
        g->tp_shared_c0 = shared_c0;
        g->tp_shared_nc = shared_nc;
        g->tp_vocab_v0 = e->tp.vocab_first[tp_rank];
        g->tp_vocab_nv = e->tp.vocab_count[tp_rank];
        g->tp_vocab_slice = false;
        g->tp_out = e->tp.out_views;
        g->tp_in = e->tp.in_views;
        g->tp_batch_out = e->tp.batch_out_views;
        g->tp_batch_in = e->tp.batch_in_views;
        g->tp_opt = g_m5_tp_opt;
        uint64_t row_max = (uint64_t)E * sizeof(float);
        const uint64_t ffn_rb = ds4_m5_tp_ffn_row_bytes(10u, E, tp_world);
        if (ffn_rb > row_max) row_max = ffn_rb;
        const uint64_t bounce_bytes = (uint64_t)cap_tokens * row_max;
        const uint64_t bounce_in_bytes = tp_world > 2u ? (uint64_t)(tp_world - 1u) * bounce_bytes : bounce_bytes;
        g->tp_bounce_out = ds4_gpu_tensor_alloc(bounce_bytes);
        g->tp_bounce_in = ds4_gpu_tensor_alloc(bounce_in_bytes);
        if (g->tp_opt) g->tp_sum = ds4_gpu_tensor_alloc(bounce_bytes);
        const bool alloc_vocab_slice = g_m5_tp_vocab_split && g->tp_vocab_nv > 0u;
        if (alloc_vocab_slice)
            g->tp_vocab_logits = ds4_gpu_tensor_alloc((uint64_t)g->tp_vocab_nv * sizeof(float));
        if (!g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in ||
            (g->tp_opt && !g->tp_sum) ||
            (alloc_vocab_slice && !g->tp_vocab_logits))
            return false;
    } else {
        g->tp_gdp_nh = g_m5_v_heads;
        g->tp_q_nh = DS4_N_HEAD;
        g->tp_dense_nc = DS4_N_FF_DENSE;
        g->tp_shared_nc = g_ds4_shape.n_ff_shared;
    }
    return true;
}

static void m5_graph_free(ds4_mistral5_gpu_graph *g) {
    if (!g) return;
    (void)m5_flush_keep(g);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        ds4_gpu_tensor_free(g->conv_state[il]);
        ds4_gpu_tensor_free(g->ssm_state[il]);
        ds4_gpu_tensor_free(g->conv_snap[il]);
        ds4_gpu_tensor_free(g->ssm_snap[il]);
        ds4_gpu_tensor_free(g->k_cache[il]);
        ds4_gpu_tensor_free(g->v_cache[il]);
        ds4_gpu_tensor_free(g->ik_cache[il]);
    }
    ds4_gpu_tensor_free(g->mtp_last);
    ds4_gpu_tensor_free(g->mtp_draft_ids);
    ds4_gpu_tensor_free(g->held_tok_ids);
    ds4_gpu_tensor_free(g->mtp_probs);
    ds4_gpu_tensor_free(g->mtp_stop);
    ds4_gpu_tensor_free(g->session_work);
    ds4_gpu_tensor_free(g->tp_bounce_out);
    ds4_gpu_tensor_free(g->tp_bounce_in);
    ds4_gpu_tensor_free(g->tp_sum);
    ds4_gpu_tensor_free(g->tp_vocab_logits);
    if (!g->draft_head_q4_shared) ds4_gpu_tensor_free(g->draft_head_q4);
    ds4_draft_head_free(&g->draft_head);
    if (g->ws) {
        if (g->ws_shared) ds4_engine_session_workspace_leave(g->engine);
        else m5_workspace_free(g->ws);
    }
    memset(g, 0, sizeof(*g));
}

static void m5_graph_reset(ds4_mistral5_gpu_graph *g) {
    if (!g) return;
    (void)m5_flush_keep(g);
    const uint32_t nh = g->tp_gdp_nh ? g->tp_gdp_nh : g_m5_v_heads;
    const uint64_t qdim = (uint64_t)nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)nh * g_m5_v_dim * g_m5_householder;
    const uint64_t conv_dim = qdim + kdim + vdim;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (g->conv_state[il])
            ds4_gpu_tensor_fill_f32(g->conv_state[il], 0.0f, (uint64_t)(g_m5_conv - 1u) * conv_dim);
        if (g->ssm_state[il])
            ds4_gpu_tensor_fill_f32(g->ssm_state[il], 0.0f,
                                    (uint64_t)nh * g_m5_v_dim * g_m5_qk_dim);
    }
    g->pos = 0;
    g->mtp_primed_pos = 0;
    g->last_spec_pos0 = 0;
    g->last_spec_snap_count = 0;
    memset(g->adapt_hist, 0, sizeof(g->adapt_hist));
    g->adapt_at = 0u;
    g->last_adapt_depth = 0u;
    g->mtp_last_valid = false;
    g->predraft_valid = false;
    g->held_encode = false;
    g->dist_verify_rows = 0u;
    g->dist_verify_pos0 = 0u;
    g->dist_verify_argmax_valid = false;
}

static bool m5_matmul_relu2(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                            const ds4_gpu_tensor *x, uint32_t T, uint64_t in_dim,
                            uint64_t out_dim, float clamp_scale);

static int m5_matmul_off(ds4_gpu_tensor *out, const ds4_model *m, uint64_t weight_off,
                         uint32_t weight_type, const ds4_gpu_tensor *x, uint32_t T,
                         uint64_t in_dim, uint64_t out_dim) {
    const bool exact = T > 1u && T <= ds4_gpu_verify_rows_exact();
    switch (weight_type) {
    case DS4_TENSOR_F32:
        if (exact)
            return ds4_gpu_matmul_rows_exact_tensor(out, m->map, m->size, weight_off, weight_type,
                                                    in_dim, out_dim, x, T, false);
        return ds4_gpu_matmul_f32_tensor(out, m->map, m->size, weight_off, in_dim, out_dim, x, T);
    case DS4_TENSOR_F16:
        return ds4_gpu_matmul_f16_tensor(out, m->map, m->size, weight_off, in_dim, out_dim, x, T);
    case DS4_TENSOR_Q8_0:
        if (exact)
            return ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, weight_off,
                                                         in_dim, out_dim, x, T);
        return ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, weight_off, in_dim, out_dim, x, T);
    default:
        if (exact && ds4_gpu_matmul_rows_exact_takes(weight_type, in_dim))
            return ds4_gpu_matmul_rows_exact_tensor(out, m->map, m->size, weight_off, weight_type,
                                                    in_dim, out_dim, x, T, false);
        return ds4_gpu_matmul_quant_tensor(out, m->map, m->size, weight_off, weight_type,
                                           in_dim, out_dim, x, T);
    }
}

static int m5_matmul(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                     const ds4_gpu_tensor *x, uint32_t T, uint64_t in_dim, uint64_t out_dim) {
    return m5_matmul_off(out, m, w->abs_offset, w->type, x, T, in_dim, out_dim);
}

static bool m5_matmul_relu2_off(ds4_gpu_tensor *out, const ds4_model *m, uint64_t weight_off,
                                uint32_t weight_type, const ds4_gpu_tensor *x, uint32_t T,
                                uint64_t in_dim, uint64_t out_dim, float clamp_scale) {
    if (T >= 1u && T <= 8u && (T == 1u || T <= ds4_gpu_verify_rows_exact()) &&
        weight_type == DS4_TENSOR_Q8_0 && in_dim <= UINT32_MAX && out_dim <= UINT32_MAX &&
        ds4_gpu_m5_q8_0_relu2_mv(out, m->map, m->size, weight_off,
                                 (uint32_t)in_dim, (uint32_t)out_dim, x, T, clamp_scale) != 0)
        return true;
    return m5_matmul_off(out, m, weight_off, weight_type, x, T, in_dim, out_dim) != 0 &&
           ds4_gpu_m5_clamped_relu2(out, out, T * (uint32_t)out_dim, clamp_scale) != 0;
}

static bool m5_matmul_relu2_in_cg(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                                  const ds4_gpu_tensor *x, uint32_t T, uint64_t in_dim,
                                  uint64_t out_dim, float clamp_scale, bool *need_relu2) {
    if (T >= 1u && T <= 8u && (T == 1u || T <= ds4_gpu_verify_rows_exact()) &&
        w->type == DS4_TENSOR_Q8_0 && in_dim <= UINT32_MAX && out_dim <= UINT32_MAX &&
        ds4_gpu_m5_q8_0_relu2_mv(out, m->map, m->size, w->abs_offset,
                                 (uint32_t)in_dim, (uint32_t)out_dim, x, T, clamp_scale) != 0) {
        if (need_relu2) *need_relu2 = false;
        return true;
    }
    if (need_relu2) *need_relu2 = true;
    return m5_matmul(out, m, w, x, T, in_dim, out_dim) != 0;
}

static bool m5_matmul_relu2(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                            const ds4_gpu_tensor *x, uint32_t T, uint64_t in_dim,
                            uint64_t out_dim, float clamp_scale) {
    return m5_matmul_relu2_off(out, m, w->abs_offset, w->type, x, T, in_dim, out_dim, clamp_scale);
}

static int m5_matmul_join_off(const ds4_model *m, uint32_t n, ds4_gpu_tensor *const *outs,
                              const uint64_t *w_offs, const uint32_t *w_types,
                              const uint64_t *out_dims, const ds4_gpu_tensor *x,
                              uint32_t T, uint64_t in_dim) {
    if (n >= 2u && n <= 4u && getenv("DS4_M5_NO_MATVEC_JOIN") == NULL) {
        ds4_gpu_matvec_join_item items[4];
        for (uint32_t i = 0u; i < n; i++) {
            items[i] = (ds4_gpu_matvec_join_item){
                .out = outs[i],
                .weight_offset = w_offs[i],
                .weight_type = w_types[i],
                .out_dim = out_dims[i],
                .x = x,
            };
        }
        if (T == 1u && ds4_gpu_matmul_join_decode_takes(items, (int)n, in_dim))
            return ds4_gpu_matmul_join_decode_tensor(items, (int)n, m->map, m->size, in_dim, x);
        if (T > 1u && T <= ds4_gpu_verify_rows_exact() &&
            ds4_gpu_matmul_join_rows_takes(items, (int)n, in_dim, T))
            return ds4_gpu_matmul_join_rows_tensor(items, (int)n, m->map, m->size, in_dim, x, T);
    }
    if (n >= 2u && n <= 6u && in_dim <= UINT32_MAX &&
        (T == 1u || (T <= 8u && T <= ds4_gpu_verify_rows_exact())) &&
        getenv("DS4_M5_NO_MATVEC_JOIN") == NULL) {
        bool all_q8 = true;
        for (uint32_t i = 0u; i < n; i++) {
            if (w_types[i] != DS4_TENSOR_Q8_0) { all_q8 = false; break; }
        }
        if (all_q8 && ds4_gpu_m5_join6_q8_mv(n, outs, w_offs, out_dims, x,
                                             m->map, m->size, T, (uint32_t)in_dim) != 0)
            return 1;
    }
    if (T > 1u) ds4_gpu_core_mm_same_input(1);
    const int cg = (T == 1u && n > 1u) ? ds4_gpu_concurrent_group_begin() : 0;
    int ok = 1;
    for (uint32_t i = 0u; ok && i < n; i++)
        ok = m5_matmul_off(outs[i], m, w_offs[i], w_types[i], x, T, in_dim, out_dims[i]);
    ds4_gpu_concurrent_group_end(cg);
    if (T > 1u) ds4_gpu_core_mm_same_input(0);
    return ok;
}

static int m5_matmul_join(const ds4_model *m, uint32_t n, ds4_gpu_tensor *const *outs,
                          const ds4_tensor *const *ws, const uint64_t *out_dims,
                          const ds4_gpu_tensor *x, uint32_t T, uint64_t in_dim) {
    uint64_t w_offs[6];
    uint32_t w_types[6];
    if (n > 6u) return 0;
    for (uint32_t i = 0u; i < n; i++) {
        w_offs[i] = ws[i]->abs_offset;
        w_types[i] = ws[i]->type;
    }
    return m5_matmul_join_off(m, n, outs, w_offs, w_types, out_dims, x, T, in_dim);
}

static bool m5_moe_gate_latent(ds4_mistral5_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l, const ds4_gpu_tensor *x,
                               uint32_t T, uint32_t E, uint32_t n_expert, uint32_t latent) {
    if (T >= 1u && T <= 8u && (E & 127u) == 0u &&
        l->ffn_gate_inp->type == DS4_TENSOR_F32 &&
        l->ffn_latent_down->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_m5_moe_gate_latent_mv(g->router_logits, g->latent_in, x,
                                      m->map, m->size,
                                      l->ffn_gate_inp->abs_offset, n_expert,
                                      l->ffn_latent_down->abs_offset, latent,
                                      T, E) != 0) {
        return true;
    }
    ds4_gpu_tensor *const mp_outs[2] = { g->router_logits, g->latent_in };
    const ds4_tensor *const mp_ws[2] = { l->ffn_gate_inp, l->ffn_latent_down };
    const uint64_t mp_dims[2] = { n_expert, latent };
    return m5_matmul_join(m, 2u, mp_outs, mp_ws, mp_dims, x, T, E) != 0;
}

static bool m5_enter_wide_mix1(ds4_mistral5_gpu_graph *g, const ds4_model *m, m5_pending_wide *pw,
                               ds4_gpu_tensor *out0, uint64_t read_off0, uint64_t norm_off0,
                               uint32_t T) {
    if (pw && pw->active) {
        const m5_pending_wide cur = *pw;
        *pw = (m5_pending_wide){0};
        return ds4_gpu_m5_wide_write_mix_norm_ex(out0, NULL, g->streams, cur.in0, cur.in1,
                                                 m->map, m->size, cur.write_off, cur.ret_off,
                                                 read_off0, norm_off0, 0u, 0u,
                                                 T, DS4_N_EMBD, 3u, DS4_RMS_EPS,
                                                 g_m5_max_forget) != 0;
    }
    return ds4_gpu_m5_wide_mix_norm(out0, g->streams, m->map, m->size,
                                    read_off0, norm_off0, T, DS4_N_EMBD, 3u, DS4_RMS_EPS) != 0;
}

static bool m5_enter_wide_mix2(ds4_mistral5_gpu_graph *g, const ds4_model *m, m5_pending_wide *pw,
                               const ds4_layer_weights *l, uint32_t T) {
    if (pw && pw->active) {
        const m5_pending_wide cur = *pw;
        *pw = (m5_pending_wide){0};
        return ds4_gpu_m5_wide_write_mix_norm_ex(g->shortcut_normed, g->xn, g->streams,
                                                 cur.in0, cur.in1, m->map, m->size,
                                                 cur.write_off, cur.ret_off,
                                                 l->m5_shortcut_read->abs_offset,
                                                 l->m5_moe_shortcut_norm->abs_offset,
                                                 l->m5_attn_wide_read->abs_offset,
                                                 l->attn_norm->abs_offset,
                                                 T, DS4_N_EMBD, 3u, DS4_RMS_EPS,
                                                 g_m5_max_forget) != 0;
    }
    return ds4_gpu_m5_wide_mix_norm2(g->shortcut_normed, g->xn, g->streams, m->map, m->size,
                                     l->m5_shortcut_read->abs_offset,
                                     l->m5_moe_shortcut_norm->abs_offset,
                                     l->m5_attn_wide_read->abs_offset,
                                     l->attn_norm->abs_offset,
                                     T, DS4_N_EMBD, 3u, DS4_RMS_EPS) != 0;
}

static bool m5_flush_pending_wide(ds4_mistral5_gpu_graph *g, const ds4_model *m,
                                  m5_pending_wide *pw, uint32_t T) {
    if (!pw || !pw->active) return true;
    const m5_pending_wide cur = *pw;
    *pw = (m5_pending_wide){0};
    if (cur.in1) {
        return ds4_gpu_m5_add_wide_write(g->streams, cur.in0, cur.in1, m->map, m->size,
                                         cur.write_off, cur.ret_off, T, DS4_N_EMBD, 3u,
                                         g_m5_max_forget) != 0;
    }
    return ds4_gpu_m5_wide_write(g->streams, cur.in0, m->map, m->size,
                                 cur.write_off, cur.ret_off, T, DS4_N_EMBD, 3u,
                                 g_m5_max_forget) != 0;
}

static uint64_t m5_expert_slice_bytes(const ds4_tensor *t) {
    if (!t || t->dim[2] == 0u) return 0;
    return t->bytes / t->dim[2];
}

static bool m5_weighted_sum_rms_norm(ds4_mistral5_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t T,
                                     uint32_t n_used, uint32_t latent, bool in_cg) {
    if (ds4_gpu_m5_weighted_sum_rms_norm(g->latent_norm, g->expert_part, g->router_w, m->map, m->size,
                                         l->m5_moe_routed_norm->abs_offset, T, n_used, latent,
                                         DS4_RMS_EPS) != 0) {
        return true;
    }
    if (in_cg) return false;
    return ds4_gpu_m5_weighted_sum(g->latent_sum, g->expert_part, g->router_w, T, n_used, latent) != 0 &&
           ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                               l->m5_moe_routed_norm->abs_offset, latent, T,
                                               DS4_RMS_EPS) != 0;
}

static bool m5_gdp_can_fuse_decode(uint32_t T, uint32_t snap_tokens) {
    return T == 1u && snap_tokens == 0u &&
           g_m5_qk_heads == g_m5_v_heads && g_m5_qk_dim == 128u && g_m5_v_dim == 64u &&
           g_m5_householder == 3u && g_m5_conv >= 2u && g_m5_conv <= 4u &&
           getenv("DS4_M5_DISABLE_GDP_FUSED") == NULL;
}

static bool m5_gdp_block(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                         uint32_t il, uint32_t T, uint32_t snap_tokens) {
    if (getenv("M5_SKIP_GDP")) return true;
    const uint32_t E = DS4_N_EMBD;
    const bool split = g->tp_world >= 2u && g->tp_gdp;
    const uint32_t h0 = split ? g->tp_gdp_h0 : 0u;
    const uint32_t nh = split ? g->tp_gdp_nh : g_m5_v_heads;
    const uint64_t qdim = (uint64_t)nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)nh * g_m5_v_dim * g_m5_householder;
    const uint64_t odim = (uint64_t)nh * g_m5_v_dim;
    double __pt = m5_prof_sync_on() ? now_sec() : 0;
    ds4_gpu_tensor *const gdp_outs[6] = {
        g->qraw, g->kraw, g->vraw, g->gate_proj, g->decay_logits, g->beta_logits
    };
    const uint64_t gdp_offs[6] = {
        l->m5_gdp_wq->abs_offset + (uint64_t)h0 * g_m5_qk_dim * m5_tp_row_bytes(l->m5_gdp_wq),
        l->m5_gdp_wk->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wk),
        l->m5_gdp_wv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wv),
        l->m5_gdp_wo_gate->abs_offset + (uint64_t)h0 * g_m5_v_dim * m5_tp_row_bytes(l->m5_gdp_wo_gate),
        l->m5_gdp_w_decay->abs_offset + (uint64_t)h0 * m5_tp_row_bytes(l->m5_gdp_w_decay),
        l->m5_gdp_w_beta->abs_offset + (uint64_t)h0 * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_w_beta),
    };
    const uint32_t gdp_types[6] = {
        l->m5_gdp_wq->type, l->m5_gdp_wk->type, l->m5_gdp_wv->type,
        l->m5_gdp_wo_gate->type, l->m5_gdp_w_decay->type, l->m5_gdp_w_beta->type,
    };
    const uint64_t gdp_dims[6] = {
        qdim, kdim, vdim, odim, nh, (uint64_t)nh * g_m5_householder
    };
    const uint64_t q_conv_off = l->m5_gdp_q_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_conv * sizeof(float);
    const uint64_t k_conv_off = l->m5_gdp_k_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t v_conv_off = l->m5_gdp_v_conv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t a_log_off = l->m5_gdp_a_log->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t dt_bias_off = l->m5_gdp_dt_bias->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t o_norm_off = l->m5_gdp_o_norm->abs_offset + (uint64_t)h0 * g_m5_v_dim * sizeof(float);
    if (!m5_matmul_join_off(m, 6u, gdp_outs, gdp_offs, gdp_types, gdp_dims, g->xn, T, E)) return false;
    M5_PROBE(0);
    if (!m5_prof_sync_on() && m5_gdp_can_fuse_decode(T, snap_tokens)) {
        if (ds4_gpu_m5_gdp_decode_fused(g->o_normed, g->conv_state[il], g->ssm_state[il],
                                        g->qraw, g->kraw, g->vraw, g->gate_proj,
                                        g->decay_logits, g->beta_logits, m->map, m->size,
                                        q_conv_off, k_conv_off, v_conv_off, a_log_off,
                                        dt_bias_off, o_norm_off,
                                        nh, g_m5_conv, g_m5_decay_clamped ? 1u : 0u,
                                        g_m5_decay_lower_bound, DS4_RMS_EPS) == 0)
            return false;
        const bool wo_ok = split
            ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                      l->m5_gdp_wo->abs_offset, l->m5_gdp_wo->type,
                                                      (uint64_t)g_m5_v_heads * g_m5_v_dim,
                                                      (uint64_t)h0 * g_m5_v_dim, odim, E,
                                                      g->o_normed, T) != 0
            : m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E) != 0;
        if (!wo_ok) return false;
        return !split || m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd);
    }
    {
        const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
        ds4_gpu_tensor *cs_q = ds4_gpu_tensor_view(g->conv_state[il], 0, (uint64_t)qdim * hist);
        ds4_gpu_tensor *cs_k = ds4_gpu_tensor_view(g->conv_state[il], (uint64_t)qdim * hist,
                                                   (uint64_t)kdim * hist);
        ds4_gpu_tensor *cs_v = ds4_gpu_tensor_view(g->conv_state[il], (uint64_t)(qdim + kdim) * hist,
                                                   (uint64_t)vdim * hist);
        const bool use_snap = snap_tokens != 0u && g->conv_snap[il] != NULL;
        const int cg_cg = (T <= 8u && !m5_prof_sync_on()) ? ds4_gpu_concurrent_group_begin() : 0;
        bool oc = cs_q && cs_k && cs_v &&
                  (use_snap
                       ? ds4_gpu_m5_gdp_conv3_silu_snap(g->qconv, cs_q, g->qraw, g->kconv, cs_k, g->kraw,
                                                        g->vconv, cs_v, g->vraw, g->conv_snap[il],
                                                        m->map, m->size,
                                                        q_conv_off, k_conv_off, v_conv_off,
                                                        T, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                                        g_m5_conv, snap_tokens) != 0
                       : ds4_gpu_m5_gdp_conv3_silu(g->qconv, cs_q, g->qraw, g->kconv, cs_k, g->kraw,
                                                   g->vconv, cs_v, g->vraw, m->map, m->size,
                                                   q_conv_off, k_conv_off, v_conv_off,
                                                   T, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                                   g_m5_conv) != 0);
        ds4_gpu_tensor_free(cs_q);
        ds4_gpu_tensor_free(cs_k);
        ds4_gpu_tensor_free(cs_v);
        if (oc) {
            if (!cg_cg) M5_PROBE(1);
            oc = ds4_gpu_m5_gdp_gates(g->g_gate, g->beta_g, g->decay_logits, g->beta_logits, m->map, m->size,
                                      a_log_off, dt_bias_off, T,
                                      nh, g_m5_householder, g_m5_decay_clamped ? 1u : 0u,
                                      g_m5_decay_lower_bound) != 0;
        }
        ds4_gpu_concurrent_group_end(cg_cg);
        if (!oc) return false;
    }
    M5_PROBE(2);
    if (snap_tokens != 0u && g->ssm_snap[il] != NULL) {
        if (!ds4_gpu_m5_gdp_scan_snap(g->o_scan, g->ssm_state[il], g->ssm_snap[il],
                                      g->qconv, g->kconv, g->vconv, g->g_gate, g->beta_g,
                                      T, nh, g_m5_householder,
                                      g_m5_qk_dim, g_m5_v_dim, snap_tokens)) return false;
    } else {
        if (!ds4_gpu_m5_gdp_scan(g->o_scan, g->ssm_state[il], g->qconv, g->kconv, g->vconv,
                                 g->g_gate, g->beta_g, T, nh, g_m5_householder,
                                 g_m5_qk_dim, g_m5_v_dim)) return false;
    }
    M5_PROBE(3);
    if (!ds4_gpu_m5_gdp_norm_gate(g->o_normed, g->o_scan, g->gate_proj, m->map, m->size,
                                  o_norm_off, T, nh, g_m5_v_dim,
                                  DS4_RMS_EPS)) return false;
    M5_PROBE(4);
    const bool wo_ok = split
        ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                  l->m5_gdp_wo->abs_offset, l->m5_gdp_wo->type,
                                                  (uint64_t)g_m5_v_heads * g_m5_v_dim,
                                                  (uint64_t)h0 * g_m5_v_dim, odim, E,
                                                  g->o_normed, T) != 0
        : m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E) != 0;
    if (!wo_ok) return false;
    if (split && !m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd)) return false;
    M5_PROBE(5);
    return true;
}

static bool m5_mqa_prime_kv(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                            uint32_t il, uint32_t T, const ds4_gpu_tensor *xn) {
    const uint32_t E = DS4_N_EMBD;
    const uint64_t kvdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint32_t pos = g->pos;
    ds4_gpu_tensor *const pkv_outs[3] = { g->ak, g->av, g->ik_raw };
    const ds4_tensor *const pkv_ws[3] = { l->attn_k, l->attn_v, l->m5_indexer_wk };
    const uint64_t pkv_dims[3] = { kvdim, kvdim, idx_dim };
    if (!m5_matmul_join(m, 3u, pkv_outs, pkv_ws, pkv_dims, xn, T, E)) return false;
    if (!ds4_gpu_m5_layernorm(g->ik_normed, g->ik_raw, m->map, m->size,
                              l->indexer_k_norm->abs_offset, l->indexer_k_norm_b->abs_offset,
                              T, (uint32_t)idx_dim, 1e-6f)) return false;
    if (ds4_gpu_tensor_copy(g->ik_cache[il], (uint64_t)pos * idx_dim * sizeof(float),
                            g->ik_normed, 0, (uint64_t)T * idx_dim * sizeof(float)) == 0) return false;
    return ds4_gpu_core_kv_store_tensor(g->k_cache[il], g->v_cache[il], g->ak, g->av, T, 1u,
                                        DS4_N_HEAD_DIM, g->ctx_cap, pos, false) != 0;
}

static bool m5_mqa_block(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                         uint32_t il, uint32_t T, const ds4_gpu_tensor *xn) {
    if (getenv("M5_SKIP_MQA")) return true;
    const bool mqaprof = getenv("M5_PROFILE_MQA") != NULL;
    double mqat = mqaprof ? now_sec() : 0;
#define MQA_PROBE(nm) do { if (mqaprof) { \
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false; \
        fprintf(stderr, "m5 mqa probe il=%u %s %.3f ms\n", il, nm, (now_sec() - mqat) * 1e3); \
        if (!ds4_gpu_begin_commands()) return false; \
        mqat = now_sec(); } } while (0)
    const uint32_t E = DS4_N_EMBD;
    const bool split = g->tp_world >= 2u && g->tp_attn && il < mistral5_main_blocks();
    const uint32_t q_h0 = split ? g->tp_q_h0 : 0u;
    const uint32_t q_nh = split ? g->tp_q_nh : DS4_N_HEAD;
    const uint64_t qdim = (uint64_t)q_nh * DS4_N_HEAD_DIM;
    const uint64_t kvdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_q = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint64_t topk = DS4_N_INDEXER_TOP_K;
    const uint32_t pos = g->pos;
    const uint32_t n_keys = pos + T;
    ds4_gpu_tensor *const mq_outs[5] = { g->aq, g->ak, g->av, g->ik_raw, g->iw };
    const uint64_t mq_offs[5] = {
        l->attn_q->abs_offset + (uint64_t)q_h0 * DS4_N_HEAD_DIM * m5_tp_row_bytes(l->attn_q),
        l->attn_k->abs_offset, l->attn_v->abs_offset,
        l->m5_indexer_wk->abs_offset, l->m5_indexer_weights_proj->abs_offset,
    };
    const uint32_t mq_types[5] = {
        l->attn_q->type, l->attn_k->type, l->attn_v->type,
        l->m5_indexer_wk->type, l->m5_indexer_weights_proj->type,
    };
    const uint64_t mq_dims[5] = { qdim, kvdim, kvdim, idx_dim, DS4_N_INDEXER_HEAD };
    const int cg_mq1 = (T == 1u && !mqaprof) ? ds4_gpu_concurrent_group_begin() : 0;
    const bool mq1_ok = m5_matmul_join_off(m, 5u, mq_outs, mq_offs, mq_types, mq_dims, xn, T, E) &&
                        ds4_gpu_m5_layernorm(g->iq_in, xn, m->map, m->size,
                                             l->m5_indexer_q_input_norm->abs_offset,
                                             l->m5_indexer_q_input_norm_b->abs_offset, T, E, 1e-6f);
    ds4_gpu_concurrent_group_end(cg_mq1);
    if (!mq1_ok) { fprintf(stderr, "m5 mqa: qkv/ik/iw/ln\n"); return false; }
    MQA_PROBE("qkv");
    const int cg_mq2 = (T == 1u && !mqaprof) ? ds4_gpu_concurrent_group_begin() : 0;
    const bool mq2_ok = m5_matmul(g->iq_b, m, l->m5_indexer_wq_b, g->iq_in, T, E, idx_q) &&
                        ds4_gpu_m5_layernorm(g->ik_normed, g->ik_raw, m->map, m->size,
                                             l->indexer_k_norm->abs_offset, l->indexer_k_norm_b->abs_offset,
                                             T, (uint32_t)idx_dim, 1e-6f) &&
                        ds4_gpu_core_kv_store_tensor(g->k_cache[il], g->v_cache[il], g->ak, g->av, T, 1u,
                                                     DS4_N_HEAD_DIM, g->ctx_cap, pos, false) != 0;
    ds4_gpu_concurrent_group_end(cg_mq2);
    if (!mq2_ok) { fprintf(stderr, "m5 mqa: iq_b/ln k/kv store\n"); return false; }
    if (ds4_gpu_tensor_copy(g->ik_cache[il], (uint64_t)pos * idx_dim * sizeof(float),
                            g->ik_normed, 0, (uint64_t)T * idx_dim * sizeof(float)) == 0) { fprintf(stderr, "m5 mqa: ik copy\n"); return false; }
    MQA_PROBE("idxprep");
    const float scale = 0.08838834764831845f;
    const float idx_scale = scale / sqrtf((float)DS4_N_INDEXER_HEAD);
    const bool debug_sel = getenv("M5_DEBUG_SEL") != NULL;
    if (n_keys < topk && !debug_sel) {
        if (ds4_gpu_m5_sel_identity(g->sel, T, pos, (uint32_t)topk) == 0) { fprintf(stderr, "m5 mqa: sel id\n"); return false; }
    } else if (T <= 512u) {
        const bool exact_idx = T > 1u && T <= ds4_gpu_verify_rows_exact();
        const int idx_ok = (T <= 8u && DS4_N_INDEXER_HEAD == 4u && DS4_N_INDEXER_HEAD_DIM == 128u &&
                            ds4_gpu_m5_idx_scores_rows(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                                       T, n_keys, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                                       pos, idx_scale) != 0)
            ? 1
            : T == 1u
            ? ds4_gpu_core_indexer_score_one_tensor(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                                    n_keys, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                                    idx_scale, DS4_GPU_INDEX_KEYS_F32)
            : (!exact_idx && DS4_N_INDEXER_HEAD <= 4u && DS4_N_INDEXER_HEAD_DIM <= 128u)
                ? ds4_gpu_m5_idx_scores_block(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il], T, n_keys,
                                              DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, pos, idx_scale)
                : ds4_gpu_core_indexer_scores_batch_tensor(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                                           n_keys, T, pos, 1u, DS4_N_INDEXER_HEAD,
                                                           DS4_N_INDEXER_HEAD_DIM, idx_scale,
                                                           DS4_GPU_INDEX_KEYS_F32);
        if (idx_ok == 0) { fprintf(stderr, "m5 mqa: idx scores\n"); return false; }
        MQA_PROBE("idxscores");
        if (n_keys >= topk) {
            if (ds4_gpu_core_indexer_topk_radix_tensor(g->sel, g->idx_scores, NULL, n_keys, T, (uint32_t)topk) == 0) { fprintf(stderr, "m5 mqa: topk\n"); return false; }
        } else {
            if (ds4_gpu_m5_sel_identity(g->sel, T, pos, (uint32_t)topk) == 0) { fprintf(stderr, "m5 mqa: sel id\n"); return false; }
        }
    } else {
        for (uint32_t off = 0u; off < T; off += 512u) {
            const uint32_t rows = (T - off) < 512u ? (T - off) : 512u;
            ds4_gpu_tensor *iq_v = ds4_gpu_tensor_view(g->iq_b, (uint64_t)off * idx_q * sizeof(float),
                                                       (uint64_t)rows * idx_q * sizeof(float));
            ds4_gpu_tensor *iw_v = ds4_gpu_tensor_view(g->iw, (uint64_t)off * DS4_N_INDEXER_HEAD * sizeof(float),
                                                       (uint64_t)rows * DS4_N_INDEXER_HEAD * sizeof(float));
            ds4_gpu_tensor *sel_v = ds4_gpu_tensor_view(g->sel, (uint64_t)off * topk * sizeof(int32_t),
                                                        (uint64_t)rows * topk * sizeof(int32_t));
            bool chunk_ok = iq_v != NULL && iw_v != NULL && sel_v != NULL;
            if (chunk_ok) {
                const int idx_ok = (DS4_N_INDEXER_HEAD <= 4u && DS4_N_INDEXER_HEAD_DIM <= 128u)
                    ? ds4_gpu_m5_idx_scores_block(g->idx_scores, iq_v, iw_v, g->ik_cache[il], rows, n_keys,
                                                  DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, pos + off, idx_scale)
                    : ds4_gpu_core_indexer_scores_batch_tensor(g->idx_scores, iq_v, iw_v, g->ik_cache[il],
                                                               n_keys, rows, pos + off, 1u, DS4_N_INDEXER_HEAD,
                                                               DS4_N_INDEXER_HEAD_DIM, idx_scale,
                                                               DS4_GPU_INDEX_KEYS_F32);
                chunk_ok = idx_ok != 0 &&
                           (n_keys >= topk
                                ? ds4_gpu_core_indexer_topk_radix_tensor(sel_v, g->idx_scores, NULL, n_keys, rows, (uint32_t)topk) != 0
                                : ds4_gpu_m5_sel_identity(sel_v, rows, pos + off, (uint32_t)topk) != 0);
            }
            ds4_gpu_tensor_free(iq_v);
            ds4_gpu_tensor_free(iw_v);
            ds4_gpu_tensor_free(sel_v);
            if (!chunk_ok) { fprintf(stderr, "m5 mqa: idx chunk\n"); return false; }
        }
    }
    MQA_PROBE("topk");
    if (ds4_gpu_m5_sel_counts(g->n_sel, T, pos, (uint32_t)topk) == 0) { fprintf(stderr, "m5 mqa: sel counts\n"); return false; }
    MQA_PROBE("selcounts");
    if (getenv("M5_DEBUG_SEL")) {
        int32_t dbg_sel[16]; uint32_t dbg_n[4] = {0}; float dbg_sc[16];
        const bool ended = ds4_gpu_commands_active() && ds4_gpu_end_commands();
        const bool ok_r = ended &&
                          ds4_gpu_tensor_read(g->sel, 0, dbg_sel, (uint64_t)T * topk * sizeof(int32_t)) &&
                          ds4_gpu_tensor_read(g->n_sel, 0, dbg_n, (uint64_t)T * sizeof(uint32_t)) &&
                          ds4_gpu_tensor_read(g->idx_scores, 0, dbg_sc, (uint64_t)T * n_keys * sizeof(float));
        ds4_gpu_begin_commands();
        if (ok_r)
            fprintf(stderr, "m5 sel L%u pos %u nsel %u sel %d %d %d %d scores %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    il, pos, dbg_n[0], dbg_sel[0], dbg_sel[1], dbg_sel[2], dbg_sel[3],
                    dbg_sc[0], dbg_sc[1], dbg_sc[2], dbg_sc[3], dbg_sc[4], dbg_sc[5], dbg_sc[6], dbg_sc[7]);
    }
    const bool attn_ok = ds4_gpu_core_gqa_attn_tensor(g->aout, g->aq, g->gate_ones, g->k_cache[il], g->v_cache[il],
                                                      g->sel, g->n_sel,
                                                      T <= M5_SPEC_MAX_T ? g->attn_part : NULL, T, q_nh, DS4_N_HEAD_KV,
                                                      DS4_N_HEAD_DIM, pos, true, (uint32_t)topk,
                                                      1.0f / sqrtf((float)DS4_N_HEAD_DIM), 0u, 0u) != 0;
    if (!attn_ok) {
        fprintf(stderr, "m5 mqa: gqa\n");
        return false;
    }
    MQA_PROBE("attn");
    const bool wo_ok = split
        ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                  l->attn_output->abs_offset, l->attn_output->type,
                                                  (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM,
                                                  (uint64_t)q_h0 * DS4_N_HEAD_DIM, qdim, E,
                                                  g->aout, T) != 0
        : m5_matmul(g->upd, m, l->attn_output, g->aout, T, qdim, E) != 0;
    if (!wo_ok) { fprintf(stderr, "m5 mqa: wo\n"); return false; }
    if (split && !m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd)) return false;
    MQA_PROBE("wo");
    return true;
}

static bool m5_prof_on(void);
static bool m5_moe_block(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                         uint32_t il, uint32_t T, int wide_mode, m5_pending_wide *pw) {
    if (getenv("M5_SKIP_MOE")) return true;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t latent = DS4_N_MOE_LATENT;
    const uint32_t ff_exp = DS4_N_FF_EXP;
    const uint32_t n_used = DS4_N_EXPERT_USED;
    const uint32_t n_expert = DS4_N_EXPERT;
    const uint32_t shared_ff = g_ds4_shape.n_ff_shared;
    const bool mprof = m5_prof_on();
    const double mt0 = mprof ? now_sec() : 0;
    if (!m5_moe_gate_latent(g, m, l, g->shortcut_normed, T, E, n_expert, latent)) { fprintf(stderr,"m5 moe fail router/latentdown\n"); return false; }
    if (getenv("M5_MOE_ROUTER_TWICE"))
        if (!m5_matmul(g->router_logits, m, l->ffn_gate_inp, g->shortcut_normed, T, E, n_expert)) return false;
    if (ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                               l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                               g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) == 0) { fprintf(stderr,"m5 moe fail topk\n"); return false; }
    if (getenv("M5_MOE_LATENTDOWN_TWICE"))
        if (!m5_matmul(g->latent_in, m, l->ffn_latent_down, g->shortcut_normed, T, E, latent)) return false;
    if (getenv("M5_MOE_PRE_TWICE")) {
        if (!m5_matmul(g->router_logits, m, l->ffn_gate_inp, g->shortcut_normed, T, E, n_expert)) return false;
        if (ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                                   l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                                   g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) == 0) return false;
        if (!m5_matmul(g->latent_in, m, l->ffn_latent_down, g->shortcut_normed, T, E, latent)) return false;
    }
    if (getenv("M5_MOE_TOPK_TWICE"))
        if (ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                                   l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                                   g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) == 0) return false;
    const uint64_t rows = (uint64_t)T * n_used;
    if (g->ws) {
        if (g->ws->host_sel_cap < rows) {
            g->ws->host_sel = xrealloc(g->ws->host_sel, (size_t)rows * sizeof(int32_t));
            g->ws->host_sel_cap = (uint32_t)rows;
        }
        g->host_sel = g->ws->host_sel;
        g->host_sel_cap = g->ws->host_sel_cap;
    } else if (g->host_sel_cap < rows) {
        g->host_sel = xrealloc(g->host_sel, (size_t)rows * sizeof(int32_t));
        g->host_sel_cap = (uint32_t)rows;
    }
    const bool tp_moe_layer = g->tp_world >= 2u && il < mistral5_main_blocks();
    const bool legacy_moe = !tp_moe_layer && getenv("M5_MOE_LEGACY") != NULL;
    const bool need_host_sel = g->imatrix_active || g_m5_ssd_streaming != 0 || legacy_moe;
    if (need_host_sel) {
        if (ds4_gpu_commands_active()) {
            if (!ds4_gpu_end_commands()) return false;
        }
        if (ds4_gpu_tensor_read(g->router_sel, 0, g->host_sel, rows * sizeof(int32_t)) == 0) return false;
    }
    const double mt1 = mprof ? now_sec() : 0;
    double loop_ms = 0;
    const uint64_t w1_exp = m5_expert_slice_bytes(l->m5_moe_experts_w1);
    const uint64_t w2_exp = m5_expert_slice_bytes(l->m5_moe_experts_w2);
    bool m5_streamed = false;
    ds4_gpu_stream_expert_table m5_table;
    int32_t m5_ids[DS4_MAX_EXPERT_USED];
    uint32_t m5_n_ids = 0;
    if (g_m5_ssd_streaming && T == 1u) {
        for (uint64_t r = 0; r < rows; r++) {
            const int32_t ex = (int32_t)g->host_sel[r];
            bool seen = false;
            for (uint32_t j = 0; j < m5_n_ids; j++) if (m5_ids[j] == ex) { seen = true; break; }
            if (!seen) m5_ids[m5_n_ids++] = ex;
        }
        if (m5_n_ids != 0u) {
            m5_table = graph_stream_expert_table_make(m, l, il, l->ffn_gate_exps->bytes / n_expert,
                                                      l->ffn_down_exps->bytes / n_expert);
            if (ds4_gpu_stream_expert_cache_seed_experts(&m5_table, m5_ids, NULL, m5_n_ids) == 0) return false;
            m5_streamed = true;
        }
    }
    if (!ds4_gpu_commands_active() && !ds4_gpu_begin_commands()) { fprintf(stderr,"m5 moe fail begin\n"); return false; }
    const bool sync_mv = getenv("M5_SYNC_MV") != NULL;
    if (sync_mv && ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
    const double mvt0 = sync_mv ? now_sec() : 0;
    if (sync_mv && !ds4_gpu_begin_commands()) return false;
    if (!g_m5_ssd_streaming && !g->imatrix_active && !legacy_moe) {
        const uint32_t own_first = tp_moe_layer ? g->tp_first : 0u;
        const uint32_t own_count = tp_moe_layer ? g->tp_count : n_expert;
        const bool restore_window = g->tp_world >= 2u && il >= mistral5_main_blocks() &&
                                    g_m5_tp_window_count != 0u;
        if (restore_window) ds4_gpu_core_moe_set_expert_window(0u, 0u);
        bool exp_ok = true;
        if (tp_moe_layer && ds4_gpu_core_moe_tp_owner_mask_tensor(g->router_sel, (uint32_t)rows,
                                                                  own_first, own_count) == 0)
            exp_ok = false;
        const char *mm_env = getenv("DS4_M5_MOE_MM_MIN_T");
        const uint32_t mm_min_t = (mm_env && mm_env[0]) ? (uint32_t)strtoul(mm_env, NULL, 10) : 16u;
        if (!exp_ok || getenv("M5_SKIP_MOE_MV")) {
        } else if (T >= mm_min_t && ds4_gpu_core_moe_mm_relu2_bf16_tensor(
                g->expert_part, g->latent_in, g->router_sel, NULL, NULL, NULL,
                m->map, m->size, l->m5_moe_experts_w1->abs_offset,
                l->m5_moe_experts_w2->abs_offset, l->m5_moe_experts_w1->type,
                l->m5_moe_experts_w2->type, n_expert, own_first, own_count, T, n_used,
                latent, ff_exp, latent, g->clamp_scale) != 0) {
        } else if (T >= 2u && T <= 16u &&
                   ds4_env_flag("DS4_M5_MOE_TILED", true) &&
                   ds4_gpu_core_moe_mv_tiled_enabled() &&
                   l->m5_moe_experts_w1->type == DS4_TENSOR_MXFP4 &&
                   l->m5_moe_experts_w2->type == DS4_TENSOR_MXFP4 &&
                   ds4_gpu_core_moe_mv_tiled_supported(39u, 39u, n_expert, T, n_used, latent, ff_exp) &&
                   ds4_gpu_core_moe_mv_tiles_plan_tensor(g->router_sel, n_expert, T, n_used, 39u, 39u,
                                                         ff_exp, latent, own_first, own_count)) {
            if (ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(g->expert_mid_all, g->latent_in,
                                                           m->map, m->size,
                                                           l->m5_moe_experts_w1->abs_offset,
                                                           l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                           latent, ff_exp, g->clamp_scale) == 0) {
                fprintf(stderr, "m5: moe relu2 mid tiled failed il=%u\n", il);
                exp_ok = false;
            }
            if (exp_ok && ds4_gpu_core_moe_mv_down_tiled_tensor(g->expert_part, g->expert_mid_all,
                                                                m->map, m->size,
                                                                l->m5_moe_experts_w2->abs_offset,
                                                                l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                                ff_exp, latent, 0u, UINT32_MAX) == 0) {
                fprintf(stderr, "m5: moe down tiled failed il=%u\n", il);
                exp_ok = false;
            }
        } else {
            if (ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                      m->map, m->size,
                                                      l->m5_moe_experts_w1->abs_offset,
                                                      l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                      latent, ff_exp, g->clamp_scale) == 0) {
                fprintf(stderr, "m5: moe relu2 mid failed il=%u\n", il);
                exp_ok = false;
            }
            if (exp_ok && ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                                          m->map, m->size,
                                                          l->m5_moe_experts_w2->abs_offset,
                                                          l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                          ff_exp, latent, 0u, UINT32_MAX) == 0) {
                fprintf(stderr, "m5: moe down failed il=%u\n", il);
                exp_ok = false;
            }
            if (exp_ok && getenv("M5_MV_TWICE") && T < 4u) {
                if (ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                          m->map, m->size,
                                                          l->m5_moe_experts_w1->abs_offset,
                                                          l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                          latent, ff_exp, g->clamp_scale) == 0) exp_ok = false;
                if (exp_ok && ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                                              m->map, m->size,
                                                              l->m5_moe_experts_w2->abs_offset,
                                                              l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                              ff_exp, latent, 0u, UINT32_MAX) == 0) exp_ok = false;
            }
        }
        if (restore_window) ds4_gpu_core_moe_set_expert_window(g_m5_tp_window_first, g_m5_tp_window_count);
        if (!exp_ok) return false;
    } else if (m5_streamed) {
        if (ds4_gpu_core_moe_mv_mid_streamed_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                          &m5_table, m5_ids, m5_n_ids,
                                                          l->ffn_gate_exps->type, 1u, n_used, latent,
                                                          ff_exp, g->clamp_scale) == 0) return false;
        if (ds4_gpu_core_moe_mv_down_streamed_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                                      &m5_table, m5_ids, m5_n_ids,
                                                      l->ffn_down_exps->type, 1u, n_used, ff_exp,
                                                      latent) == 0) return false;
    } else if (T > 1u && !getenv("M5_NO_GROUP")) {
        const uint64_t space = (uint64_t)n_expert * T;
        int32_t *all_rows = malloc(space * sizeof(int32_t));
        int32_t *all_slots = malloc(space * sizeof(int32_t));
        uint32_t *counts = calloc(n_expert, sizeof(uint32_t));
        bool ok = all_rows && all_slots && counts;
        for (uint64_t r = 0; ok && r < rows; r++) {
            const uint32_t e = (uint32_t)g->host_sel[r];
            if (e >= n_expert) { ok = false; break; }
            const uint32_t cnt = counts[e]++;
            all_rows[(uint64_t)e * T + cnt] = (int32_t)(r / n_used);
            all_slots[(uint64_t)e * T + cnt] = (int32_t)r;
        }
        ok = ok &&
             ds4_gpu_tensor_write(g->moe_rowidx, 0, all_rows, space * sizeof(int32_t)) != 0 &&
             ds4_gpu_tensor_write(g->moe_slots, 0, all_slots, space * sizeof(int32_t)) != 0;
        for (uint32_t e = 0; ok && e < n_expert; e++) {
            const uint32_t cnt = counts[e];
            if (cnt == 0u) continue;
            ds4_gpu_tensor *ridx = ds4_gpu_tensor_view(g->moe_rowidx, (uint64_t)e * T * 4u,
                                                       (uint64_t)cnt * 4u);
            ds4_gpu_tensor *sidx = ds4_gpu_tensor_view(g->moe_slots, (uint64_t)e * T * 4u,
                                                       (uint64_t)cnt * 4u);
            ok = ridx && sidx &&
                 ds4_gpu_m5_moe_gather(g->moe_xbuf, g->latent_in, ridx, cnt, latent) != 0 &&
                 ds4_gpu_matmul_quant_tensor(g->expert_mid, m->map, m->size,
                                             l->m5_moe_experts_w1->abs_offset + (uint64_t)e * w1_exp,
                                             l->m5_moe_experts_w1->type, latent, ff_exp,
                                             g->moe_xbuf, cnt) != 0 &&
                 ds4_gpu_m5_clamped_relu2(g->expert_mid, g->expert_mid, cnt * ff_exp, g->clamp_scale) != 0 &&
                 ds4_gpu_matmul_quant_tensor(g->moe_outbuf, m->map, m->size,
                                             l->m5_moe_experts_w2->abs_offset + (uint64_t)e * w2_exp,
                                             l->m5_moe_experts_w2->type, ff_exp, latent,
                                             g->expert_mid, cnt) != 0 &&
                 ds4_gpu_m5_moe_scatter(g->expert_part, g->moe_outbuf, sidx, cnt, latent) != 0;
            ds4_gpu_tensor_free(ridx);
            ds4_gpu_tensor_free(sidx);
        }
        free(all_rows);
        free(all_slots);
        free(counts);
        if (!ok) return false;
    } else
    for (uint64_t r = 0; r < rows; r++) {
        const double lt0 = mprof ? now_sec() : 0;
        const uint32_t t = (uint32_t)(r / n_used);
        const int32_t ex = (int32_t)g->host_sel[r];
        if (ex < 0 || (uint32_t)ex >= n_expert) return false;
        ds4_gpu_tensor *xrow = ds4_gpu_tensor_view(g->latent_in, (uint64_t)t * latent * sizeof(float),
                                                   (uint64_t)latent * sizeof(float));
        ds4_gpu_tensor *orow = ds4_gpu_tensor_view(g->expert_part, r * latent * sizeof(float),
                                                   (uint64_t)latent * sizeof(float));
        bool ok = xrow && orow &&
                  ds4_gpu_matmul_quant_tensor(g->expert_mid, m->map, m->size,
                                              l->m5_moe_experts_w1->abs_offset + (uint64_t)ex * w1_exp,
                                              l->m5_moe_experts_w1->type, latent, ff_exp, xrow, 1u) != 0 &&
                  ds4_gpu_m5_clamped_relu2(g->expert_mid, g->expert_mid, ff_exp, g->clamp_scale) != 0;
        if (ok && g->imatrix_active && g->expert_mid_all)
            ok = ds4_gpu_tensor_copy(g->expert_mid_all, r * ff_exp * sizeof(float),
                                     g->expert_mid, 0, (uint64_t)ff_exp * sizeof(float)) != 0;
        if (ok)
            ok = ds4_gpu_matmul_quant_tensor(orow, m->map, m->size,
                                             l->m5_moe_experts_w2->abs_offset + (uint64_t)ex * w2_exp,
                                             l->m5_moe_experts_w2->type, ff_exp, latent,
                                             g->expert_mid, 1u) != 0;
        ds4_gpu_tensor_free(xrow);
        ds4_gpu_tensor_free(orow);
        if (mprof) loop_ms += (now_sec() - lt0) * 1e3;
        if (!ok) return false;
    }
    if (getenv("M5_MOE_DUMP") && T == 1u && il == 2u) {
        const uint64_t nn = (uint64_t)n_used * latent;
        float *hb = xmalloc((size_t)nn * sizeof(float));
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
        if (hb && ds4_gpu_tensor_read(g->expert_part, 0, hb, nn * sizeof(float)) != 0) {
            double ss = 0; float mx = 0;
            for (uint64_t q = 0; q < nn; q++) { ss += hb[q]; if (hb[q] > mx) mx = hb[q]; }
            fprintf(stderr, "m5 moe dump il=%u part sum=%.6g max=%.6g first=%.6g %.6g %.6g\n",
                    il, ss, mx, hb[0], hb[1], hb[2]);
        }
        free(hb);
        if (!ds4_gpu_begin_commands()) return false;
    }
    if (sync_mv) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
        fprintf(stderr, "m5 sync mv il=%u %.3f ms\n", il, (now_sec() - mvt0) * 1e3);
        if (!ds4_gpu_begin_commands()) return false;
    }
    if (g->imatrix_active && T == 1u && g->expert_mid_all && g_m5_imatrix) {
        const bool was_active = ds4_gpu_commands_active();
        if (was_active && !ds4_gpu_end_commands()) return false;
        float *lat = xmalloc((size_t)latent * sizeof(float));
        float *mid = xmalloc((size_t)n_used * ff_exp * sizeof(float));
        int32_t *sel = xmalloc((size_t)n_used * sizeof(int32_t));
        bool okc = lat && mid && sel &&
                   ds4_gpu_tensor_read(g->latent_in, 0, lat, (uint64_t)latent * sizeof(float)) != 0 &&
                   ds4_gpu_tensor_read(g->expert_mid_all, 0, mid,
                                       (uint64_t)n_used * ff_exp * sizeof(float)) != 0 &&
                   ds4_gpu_tensor_read(g->router_sel, 0, sel,
                                       (uint64_t)n_used * sizeof(int32_t)) != 0;
        m5_imatrix_rec *im = g_m5_imatrix;
        if (okc) {
            for (uint32_t slot = 0; okc && slot < n_used; slot++) {
                const int ex = (int)sel[slot];
                if (ex < 0 || (uint32_t)ex >= n_expert) continue;
                float *a1 = im->w1 + ((size_t)il * n_expert + (size_t)ex) * latent;
                for (uint32_t i = 0; i < latent; i++) a1[i] += lat[i] * lat[i];
                im->cnt1[(size_t)il * n_expert + (size_t)ex]++;
                float *a2 = im->w2 + ((size_t)il * n_expert + (size_t)ex) * ff_exp;
                const float *m = mid + (size_t)slot * ff_exp;
                for (uint32_t i = 0; i < ff_exp; i++) a2[i] += m[i] * m[i];
                im->cnt2[(size_t)il * n_expert + (size_t)ex]++;
                im->routes++;
            }
        }
        free(lat); free(mid); free(sel);
        if (was_active && !ds4_gpu_begin_commands()) return false;
        if (!okc) return false;
    }
    const bool run_shared = !getenv("M5_SKIP_MOE_SHARED");
    const bool use_bf16_big = m5_tp_use_bf16_big_gate(g, T, latent);
    if (tp_moe_layer && g->tp_opt && use_bf16_big) {
        if (ds4_gpu_m5_weighted_sum_masked(g->latent_sum, g->expert_part, g->router_w,
                                           g->router_sel, T, n_used, latent) == 0)
            return false;
        const bool split_shared = run_shared && g->tp_ffn;
        if (run_shared) {
            if (split_shared) {
                const uint32_t c0 = g->tp_shared_c0, nc = g->tp_shared_nc;
                const uint64_t w1_off = l->m5_moe_shared_w1->abs_offset +
                                        (uint64_t)c0 * m5_tp_row_bytes(l->m5_moe_shared_w1);
                if (!m5_matmul_relu2_off(g->shared_mid, m, w1_off, l->m5_moe_shared_w1->type,
                                         g->ffn_normed, T, E, nc, g->clamp_scale) ||
                    ds4_gpu_matmul_quant_kslice_rows_tensor(g->shared_out, m->map, m->size,
                                                            l->m5_moe_shared_w2->abs_offset,
                                                            l->m5_moe_shared_w2->type,
                                                            shared_ff, c0, nc, E,
                                                            g->shared_mid, T) == 0)
                    return false;
            } else {
                if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                     T, E, shared_ff, g->clamp_scale) ||
                    !m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E))
                    return false;
            }
        } else if (g->tp_ffn) {
            if (ds4_gpu_tensor_fill_f32(g->shared_out, 0.0f, (uint64_t)T * E) == 0) return false;
        }
        if (!m5_tp_ffn_bf16_big_gate(g, il, T, latent, g->latent_sum,
                                     g->tp_ffn ? E : 0u, g->tp_ffn ? g->shared_out : NULL))
            return false;
        if (ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                                l->m5_moe_routed_norm->abs_offset, latent, T,
                                                DS4_RMS_EPS) == 0 ||
            !m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E))
            return false;
    } else if (tp_moe_layer && g->tp_opt) {
        ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
        const uint64_t lat_i64_bytes = (uint64_t)T * latent * sizeof(int64_t);
        ds4_gpu_tensor *part_lat = part ? ds4_gpu_tensor_view(part, 0, lat_i64_bytes) : NULL;
        bool ok = part_lat &&
                  ds4_gpu_m5_weighted_sum_masked_i64(part_lat, g->expert_part, g->router_w,
                                                     g->router_sel, T, n_used, latent) != 0;
        ds4_gpu_tensor_free(part_lat);
        if (!ok) return false;
        const bool split_shared = run_shared && g->tp_ffn;
        if (run_shared) {
            if (split_shared) {
                const uint32_t c0 = g->tp_shared_c0, nc = g->tp_shared_nc;
                const uint64_t w1_off = l->m5_moe_shared_w1->abs_offset +
                                        (uint64_t)c0 * m5_tp_row_bytes(l->m5_moe_shared_w1);
                if (!m5_matmul_relu2_off(g->shared_mid, m, w1_off, l->m5_moe_shared_w1->type,
                                         g->ffn_normed, T, E, nc, g->clamp_scale) ||
                    ds4_gpu_matmul_quant_kslice_rows_tensor(g->shared_out, m->map, m->size,
                                                            l->m5_moe_shared_w2->abs_offset,
                                                            l->m5_moe_shared_w2->type,
                                                            shared_ff, c0, nc, E,
                                                            g->shared_mid, T) == 0)
                    return false;
                ds4_gpu_tensor *part_sh = ds4_gpu_tensor_view(part, lat_i64_bytes,
                                                              (uint64_t)T * E * sizeof(int64_t));
                ok = part_sh && ds4_gpu_m5_f32_to_exact_i64(part_sh, g->shared_out, T * E) != 0;
                ds4_gpu_tensor_free(part_sh);
                if (!ok) return false;
            } else {
                if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                     T, E, shared_ff, g->clamp_scale) ||
                    !m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E))
                    return false;
            }
        } else if (g->tp_ffn) {
            ds4_gpu_tensor *part_sh = ds4_gpu_tensor_view(part, lat_i64_bytes,
                                                          (uint64_t)T * E * sizeof(int64_t));
            ok = part_sh && ds4_gpu_tensor_fill_f32(part_sh, 0.0f, (uint64_t)T * E * 2u) != 0;
            ds4_gpu_tensor_free(part_sh);
            if (!ok) return false;
        }
        if (!m5_tp_ffn_i64_gate(g, il, T, latent, g->latent_sum,
                                g->tp_ffn ? E : 0u, g->tp_ffn ? g->shared_out : NULL))
            return false;
        if (ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                                l->m5_moe_routed_norm->abs_offset, latent, T,
                                                DS4_RMS_EPS) == 0 ||
            !m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E))
            return false;
    } else if (tp_moe_layer) {
        if (ds4_gpu_m5_weighted_sum_masked(g->latent_sum, g->expert_part, g->router_w,
                                           g->router_sel, T, n_used, latent) == 0)
            return false;
        if (!m5_tp_reduce_tensor(g, il, DS4_TP_GATE_FFN, T, latent, g->latent_sum))
            return false;
        if (ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                                l->m5_moe_routed_norm->abs_offset, latent, T,
                                                DS4_RMS_EPS) == 0)
            return false;
        if (!m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E))
            return false;
        if (run_shared) {
            if (g->tp_ffn) {
                const uint32_t c0 = g->tp_shared_c0, nc = g->tp_shared_nc;
                const uint64_t w1_off = l->m5_moe_shared_w1->abs_offset +
                                        (uint64_t)c0 * m5_tp_row_bytes(l->m5_moe_shared_w1);
                if (!m5_matmul_relu2_off(g->shared_mid, m, w1_off, l->m5_moe_shared_w1->type,
                                         g->ffn_normed, T, E, nc, g->clamp_scale))
                    return false;
                if (ds4_gpu_matmul_quant_kslice_rows_tensor(g->shared_out, m->map, m->size,
                                                            l->m5_moe_shared_w2->abs_offset,
                                                            l->m5_moe_shared_w2->type,
                                                            shared_ff, c0, nc, E,
                                                            g->shared_mid, T) == 0)
                    return false;
                if (!m5_tp_reduce_tensor(g, il, DS4_TP_GATE_SELECT, T, E, g->shared_out))
                    return false;
            } else {
                if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                     T, E, shared_ff, g->clamp_scale))
                    return false;
                if (!m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E))
                    return false;
            }
        }
    } else if (T <= 8u && run_shared) {
        bool need_relu2 = false;
        const int cg1 = ds4_gpu_concurrent_group_begin();
        const bool ok1 = m5_weighted_sum_rms_norm(g, m, l, T, n_used, latent, cg1 != 0) &&
                         m5_matmul_relu2_in_cg(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                               T, E, shared_ff, g->clamp_scale, &need_relu2);
        ds4_gpu_concurrent_group_end(cg1);
        if (!ok1) { fprintf(stderr, "m5 moe fail wsum/shared_w1\n"); return false; }
        if (need_relu2 &&
            ds4_gpu_m5_clamped_relu2(g->shared_mid, g->shared_mid, T * shared_ff, g->clamp_scale) == 0)
            return false;
        const int cg3 = ds4_gpu_concurrent_group_begin();
        const bool ok3 = m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E) &&
                         m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E);
        ds4_gpu_concurrent_group_end(cg3);
        if (!ok3) return false;
    } else {
        if (!m5_weighted_sum_rms_norm(g, m, l, T, n_used, latent, false)) { fprintf(stderr,"m5 moe fail wsum\n"); return false; }
        if (!m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E)) return false;
        if (run_shared) {
            if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                 T, E, shared_ff, g->clamp_scale)) return false;
            if (!m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E)) return false;
        }
    }
    if (getenv("M5_MOE_POST_TWICE")) {
        if (ds4_gpu_m5_weighted_sum(g->latent_sum, g->expert_part, g->router_w, T, n_used, latent) == 0) return false;
        if (ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                                l->m5_moe_routed_norm->abs_offset, latent, T,
                                                DS4_RMS_EPS) == 0) return false;
        if (!m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E)) return false;
        if (!m5_matmul(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed, T, E, shared_ff)) return false;
        if (ds4_gpu_m5_clamped_relu2(g->shared_mid, g->shared_mid, T * shared_ff, g->clamp_scale) == 0) return false;
        if (!m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E)) return false;
    }
    bool mok = true;
    if (wide_mode == 2 && pw) {
        *pw = (m5_pending_wide){
            .active = true,
            .in0 = g->routed_out,
            .in1 = g->shared_out,
            .write_off = l->m5_ffn_wide_write->abs_offset,
            .ret_off = l->m5_ffn_wide_retention->abs_offset,
        };
    } else if (wide_mode == 1) {
        mok = ds4_gpu_m5_add_wide_write(g->streams, g->routed_out, g->shared_out, m->map, m->size,
                                        l->m5_ffn_wide_write->abs_offset,
                                        l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                        g_m5_max_forget) != 0;
    } else {
        mok = ds4_gpu_add_tensor(g->upd2, g->routed_out, g->shared_out, T * E) != 0;
    }
    if (mprof)
        fprintf(stderr, "m5 moe prof il=%u T=%u setup %.2f loop %.2f rest %.2f ms\n", il, T,
                (mt1 - mt0) * 1e3, loop_ms, (now_sec() - mt1) * 1e3 - loop_ms);
    return mok;
}

static bool m5_par_moe_tp_finish(ds4_mistral5_gpu_graph *g, const ds4_model *m,
                                 const ds4_layer_weights *l, uint32_t il, uint32_t T,
                                 m5_pending_wide *pw, bool defer_final_wide) {
    const uint32_t E = DS4_N_EMBD;
    const uint32_t latent = DS4_N_MOE_LATENT;
    const uint32_t shared_ff = g_ds4_shape.n_ff_shared;
    if (ds4_gpu_m5_wide_write_mix_norm(g->ffn_normed, g->streams, g->upd, m->map, m->size,
                                       l->m5_attn_wide_write->abs_offset,
                                       l->m5_attn_wide_retention->abs_offset,
                                       l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                       T, E, 3u, DS4_RMS_EPS, g_m5_max_forget) == 0)
        return false;
    ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
    const uint64_t lat_i64_bytes = (uint64_t)T * latent * sizeof(int64_t);
    if (g->tp_ffn) {
        const uint32_t c0 = g->tp_shared_c0, nc = g->tp_shared_nc;
        const uint64_t w1_off = l->m5_moe_shared_w1->abs_offset +
                                (uint64_t)c0 * m5_tp_row_bytes(l->m5_moe_shared_w1);
        if (!m5_matmul_relu2_off(g->shared_mid, m, w1_off, l->m5_moe_shared_w1->type,
                                 g->ffn_normed, T, E, nc, g->clamp_scale) ||
            ds4_gpu_matmul_quant_kslice_rows_tensor(g->shared_out, m->map, m->size,
                                                    l->m5_moe_shared_w2->abs_offset,
                                                    l->m5_moe_shared_w2->type,
                                                    shared_ff, c0, nc, E,
                                                    g->shared_mid, T) == 0)
            return false;
        ds4_gpu_tensor *part_sh = part
            ? ds4_gpu_tensor_view(part, lat_i64_bytes, (uint64_t)T * E * sizeof(int64_t))
            : NULL;
        const bool ok_sh = part_sh && ds4_gpu_m5_f32_to_exact_i64(part_sh, g->shared_out, T * E) != 0;
        ds4_gpu_tensor_free(part_sh);
        if (!ok_sh) return false;
    } else {
        if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                             T, E, shared_ff, g->clamp_scale) ||
            !m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E))
            return false;
    }
    if (!m5_tp_ffn_i64_gate(g, il, T, latent, g->latent_sum,
                            g->tp_ffn ? E : 0u, g->tp_ffn ? g->shared_out : NULL))
        return false;
    if (ds4_gpu_rms_norm_weight_rows_tensor(g->latent_norm, g->latent_sum, m->map, m->size,
                                            l->m5_moe_routed_norm->abs_offset, latent, T,
                                            DS4_RMS_EPS) == 0 ||
        !m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E))
        return false;
    if (defer_final_wide && pw) {
        *pw = (m5_pending_wide){
            .active = true,
            .in0 = g->routed_out,
            .in1 = g->shared_out,
            .write_off = l->m5_ffn_wide_write->abs_offset,
            .ret_off = l->m5_ffn_wide_retention->abs_offset,
        };
        return true;
    }
    return ds4_gpu_m5_add_wide_write(g->streams, g->routed_out, g->shared_out, m->map, m->size,
                                     l->m5_ffn_wide_write->abs_offset,
                                     l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                     g_m5_max_forget) != 0;
}

static bool m5_gdp_moe_parallel(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                uint32_t il, uint32_t T, uint32_t snap_tokens,
                                m5_pending_wide *pw, bool defer_final_wide) {
    const uint32_t E = DS4_N_EMBD;
    const bool tp_moe = g->tp_world >= 2u;
    const bool split_gdp = tp_moe && g->tp_gdp;
    const uint32_t h0 = split_gdp ? g->tp_gdp_h0 : 0u;
    const uint32_t nh = split_gdp ? g->tp_gdp_nh : g_m5_v_heads;
    const uint64_t qdim = (uint64_t)nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)nh * g_m5_v_dim * g_m5_householder;
    const uint64_t odim = (uint64_t)nh * g_m5_v_dim;
    const uint32_t latent = DS4_N_MOE_LATENT;
    const uint32_t ff_exp = DS4_N_FF_EXP;
    const uint32_t n_used = DS4_N_EXPERT_USED;
    const uint32_t n_expert = DS4_N_EXPERT;
    const uint32_t shared_ff = g_ds4_shape.n_ff_shared;
    if (!m5_enter_wide_mix2(g, m, pw, l, T)) return false;
    ds4_gpu_tensor *const gdp_outs[6] = {
        g->qraw, g->kraw, g->vraw, g->gate_proj, g->decay_logits, g->beta_logits
    };
    const uint64_t gdp_offs[6] = {
        l->m5_gdp_wq->abs_offset + (uint64_t)h0 * g_m5_qk_dim * m5_tp_row_bytes(l->m5_gdp_wq),
        l->m5_gdp_wk->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wk),
        l->m5_gdp_wv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wv),
        l->m5_gdp_wo_gate->abs_offset + (uint64_t)h0 * g_m5_v_dim * m5_tp_row_bytes(l->m5_gdp_wo_gate),
        l->m5_gdp_w_decay->abs_offset + (uint64_t)h0 * m5_tp_row_bytes(l->m5_gdp_w_decay),
        l->m5_gdp_w_beta->abs_offset + (uint64_t)h0 * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_w_beta),
    };
    const uint32_t gdp_types[6] = {
        l->m5_gdp_wq->type, l->m5_gdp_wk->type, l->m5_gdp_wv->type,
        l->m5_gdp_wo_gate->type, l->m5_gdp_w_decay->type, l->m5_gdp_w_beta->type,
    };
    const uint64_t gdp_dims[6] = {
        qdim, kdim, vdim, odim, nh, (uint64_t)nh * g_m5_householder
    };
    const uint64_t q_conv_off = l->m5_gdp_q_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_conv * sizeof(float);
    const uint64_t k_conv_off = l->m5_gdp_k_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t v_conv_off = l->m5_gdp_v_conv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t a_log_off = l->m5_gdp_a_log->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t dt_bias_off = l->m5_gdp_dt_bias->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t o_norm_off = l->m5_gdp_o_norm->abs_offset + (uint64_t)h0 * g_m5_v_dim * sizeof(float);
    const int cg1 = ds4_gpu_concurrent_group_begin();
    const bool ok1 = m5_matmul_join_off(m, 6u, gdp_outs, gdp_offs, gdp_types, gdp_dims, g->xn, T, E) &&
                     m5_moe_gate_latent(g, m, l, g->shortcut_normed, T, E, n_expert, latent);
    ds4_gpu_concurrent_group_end(cg1);
    if (!ok1) return false;
    if (m5_gdp_can_fuse_decode(T, snap_tokens)) {
        const int cg2 = ds4_gpu_concurrent_group_begin();
        const bool ok2 =
            ds4_gpu_m5_gdp_decode_fused(g->o_normed, g->conv_state[il], g->ssm_state[il],
                                        g->qraw, g->kraw, g->vraw, g->gate_proj,
                                        g->decay_logits, g->beta_logits, m->map, m->size,
                                        q_conv_off, k_conv_off, v_conv_off, a_log_off,
                                        dt_bias_off, o_norm_off,
                                        nh, g_m5_conv, g_m5_decay_clamped ? 1u : 0u,
                                        g_m5_decay_lower_bound, DS4_RMS_EPS) != 0 &&
            ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                                   l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                                   g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) != 0;
        ds4_gpu_concurrent_group_end(cg2);
        if (!ok2) return false;
        if (tp_moe) {
            if (ds4_gpu_core_moe_tp_owner_mask_tensor(g->router_sel, T * n_used,
                                                      g->tp_first, g->tp_count) == 0)
                return false;
            const int cg3 = ds4_gpu_concurrent_group_begin();
            const bool ok3 =
                (split_gdp
                     ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                               l->m5_gdp_wo->abs_offset, l->m5_gdp_wo->type,
                                                               (uint64_t)g_m5_v_heads * g_m5_v_dim,
                                                               (uint64_t)h0 * g_m5_v_dim, odim, E,
                                                               g->o_normed, T) != 0
                     : m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E)) &&
                ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                     m->map, m->size,
                                                     l->m5_moe_experts_w1->abs_offset,
                                                     l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                     latent, ff_exp, g->clamp_scale) != 0;
            ds4_gpu_concurrent_group_end(cg3);
            if (!ok3) return false;
            ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
            ds4_gpu_tensor *part_lat = part
                ? ds4_gpu_tensor_view(part, 0, (uint64_t)T * latent * sizeof(int64_t))
                : NULL;
            const bool ok4 = part_lat &&
                ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                                m->map, m->size,
                                                l->m5_moe_experts_w2->abs_offset,
                                                l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                ff_exp, latent, 0u, UINT32_MAX) != 0 &&
                ds4_gpu_m5_weighted_sum_masked_i64(part_lat, g->expert_part, g->router_w,
                                                   g->router_sel, T, n_used, latent) != 0;
            ds4_gpu_tensor_free(part_lat);
            if (!ok4) return false;
            if (split_gdp && !m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd))
                return false;
            return m5_par_moe_tp_finish(g, m, l, il, T, pw, defer_final_wide);
        }
        const int cg3 = ds4_gpu_concurrent_group_begin();
        const bool ok3 =
            m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E) &&
            ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                 m->map, m->size,
                                                 l->m5_moe_experts_w1->abs_offset,
                                                 l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                 latent, ff_exp, g->clamp_scale) != 0;
        ds4_gpu_concurrent_group_end(cg3);
        if (!ok3) return false;
        const int cg4 = ds4_gpu_concurrent_group_begin();
        const bool ok4 =
            ds4_gpu_m5_wide_write_mix_norm(g->ffn_normed, g->streams, g->upd, m->map, m->size,
                                           l->m5_attn_wide_write->abs_offset,
                                           l->m5_attn_wide_retention->abs_offset,
                                           l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                           T, E, 3u, DS4_RMS_EPS, g_m5_max_forget) != 0 &&
            ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                            m->map, m->size,
                                            l->m5_moe_experts_w2->abs_offset,
                                            l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                            ff_exp, latent, 0u, UINT32_MAX) != 0;
        ds4_gpu_concurrent_group_end(cg4);
        if (!ok4) return false;
        bool need_relu2 = false;
        const int cg5 = ds4_gpu_concurrent_group_begin();
        const bool ok5 =
            m5_weighted_sum_rms_norm(g, m, l, T, n_used, latent, cg5 != 0) &&
            m5_matmul_relu2_in_cg(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                                  T, E, shared_ff, g->clamp_scale, &need_relu2);
        ds4_gpu_concurrent_group_end(cg5);
        if (!ok5) return false;
        if (need_relu2 &&
            ds4_gpu_m5_clamped_relu2(g->shared_mid, g->shared_mid, T * shared_ff, g->clamp_scale) == 0)
            return false;
        const int cg6 = ds4_gpu_concurrent_group_begin();
        const bool ok6 =
            m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E) &&
            m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E);
        ds4_gpu_concurrent_group_end(cg6);
        if (!ok6) return false;
        if (defer_final_wide && pw) {
            *pw = (m5_pending_wide){
                .active = true,
                .in0 = g->routed_out,
                .in1 = g->shared_out,
                .write_off = l->m5_ffn_wide_write->abs_offset,
                .ret_off = l->m5_ffn_wide_retention->abs_offset,
            };
            return true;
        }
        return ds4_gpu_m5_add_wide_write(g->streams, g->routed_out, g->shared_out, m->map, m->size,
                                         l->m5_ffn_wide_write->abs_offset,
                                         l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                         g_m5_max_forget) != 0;
    }
    {
        const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
        ds4_gpu_tensor *cs_q = ds4_gpu_tensor_view(g->conv_state[il], 0, (uint64_t)qdim * hist);
        ds4_gpu_tensor *cs_k = ds4_gpu_tensor_view(g->conv_state[il], (uint64_t)qdim * hist,
                                                   (uint64_t)kdim * hist);
        ds4_gpu_tensor *cs_v = ds4_gpu_tensor_view(g->conv_state[il], (uint64_t)(qdim + kdim) * hist,
                                                   (uint64_t)vdim * hist);
        const bool use_snap = snap_tokens != 0u && g->conv_snap[il] != NULL;
        const int cg2 = ds4_gpu_concurrent_group_begin();
        const bool ok2 = cs_q && cs_k && cs_v &&
            (use_snap
                 ? ds4_gpu_m5_gdp_conv3_silu_snap(g->qconv, cs_q, g->qraw, g->kconv, cs_k, g->kraw,
                                                  g->vconv, cs_v, g->vraw, g->conv_snap[il],
                                                  m->map, m->size,
                                                  q_conv_off, k_conv_off, v_conv_off,
                                                  T, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                                  g_m5_conv, snap_tokens) != 0
                 : ds4_gpu_m5_gdp_conv3_silu(g->qconv, cs_q, g->qraw, g->kconv, cs_k, g->kraw,
                                             g->vconv, cs_v, g->vraw, m->map, m->size,
                                             q_conv_off, k_conv_off, v_conv_off,
                                             T, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                             g_m5_conv) != 0) &&
            ds4_gpu_m5_gdp_gates(g->g_gate, g->beta_g, g->decay_logits, g->beta_logits, m->map, m->size,
                                 a_log_off, dt_bias_off, T,
                                 nh, g_m5_householder, g_m5_decay_clamped ? 1u : 0u,
                                 g_m5_decay_lower_bound) != 0 &&
            ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                                   l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                                   g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) != 0;
        ds4_gpu_concurrent_group_end(cg2);
        ds4_gpu_tensor_free(cs_q);
        ds4_gpu_tensor_free(cs_k);
        ds4_gpu_tensor_free(cs_v);
        if (!ok2) return false;
    }
    if (tp_moe &&
        ds4_gpu_core_moe_tp_owner_mask_tensor(g->router_sel, T * n_used,
                                              g->tp_first, g->tp_count) == 0)
        return false;
    const uint32_t tile_first = tp_moe ? g->tp_first : 0u;
    const uint32_t tile_count = tp_moe ? g->tp_count : n_expert;
    const bool use_tiled = T >= 2u && T <= 16u &&
        ds4_env_flag("DS4_M5_MOE_TILED", true) &&
        ds4_gpu_core_moe_mv_tiled_enabled() &&
        l->m5_moe_experts_w1->type == DS4_TENSOR_MXFP4 &&
        l->m5_moe_experts_w2->type == DS4_TENSOR_MXFP4 &&
        ds4_gpu_core_moe_mv_tiled_supported(39u, 39u, n_expert, T, n_used, latent, ff_exp) &&
        ds4_gpu_core_moe_mv_tiles_plan_tensor(g->router_sel, n_expert, T, n_used, 39u, 39u,
                                              ff_exp, latent, tile_first, tile_count) != 0;
    const int cg3 = ds4_gpu_concurrent_group_begin();
    const bool ok3 =
        ((snap_tokens != 0u && g->ssm_snap[il] != NULL)
             ? ds4_gpu_m5_gdp_scan_snap(g->o_scan, g->ssm_state[il], g->ssm_snap[il],
                                        g->qconv, g->kconv, g->vconv, g->g_gate, g->beta_g,
                                        T, nh, g_m5_householder,
                                        g_m5_qk_dim, g_m5_v_dim, snap_tokens) != 0
             : ds4_gpu_m5_gdp_scan(g->o_scan, g->ssm_state[il], g->qconv, g->kconv, g->vconv,
                                   g->g_gate, g->beta_g, T, nh, g_m5_householder,
                                   g_m5_qk_dim, g_m5_v_dim) != 0) &&
        (use_tiled
             ? ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(g->expert_mid_all, g->latent_in,
                                                          m->map, m->size,
                                                          l->m5_moe_experts_w1->abs_offset,
                                                          l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                          latent, ff_exp, g->clamp_scale) != 0
             : ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                    m->map, m->size,
                                                    l->m5_moe_experts_w1->abs_offset,
                                                    l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                    latent, ff_exp, g->clamp_scale) != 0);
    ds4_gpu_concurrent_group_end(cg3);
    if (!ok3) return false;
    const int cg4 = ds4_gpu_concurrent_group_begin();
    const bool ok4 =
        ds4_gpu_m5_gdp_norm_gate(g->o_normed, g->o_scan, g->gate_proj, m->map, m->size,
                                 o_norm_off, T, nh, g_m5_v_dim,
                                 DS4_RMS_EPS) != 0 &&
        (use_tiled
             ? ds4_gpu_core_moe_mv_down_tiled_tensor(g->expert_part, g->expert_mid_all,
                                                     m->map, m->size,
                                                     l->m5_moe_experts_w2->abs_offset,
                                                     l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                     ff_exp, latent, 0u, UINT32_MAX) != 0
             : ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                               m->map, m->size,
                                               l->m5_moe_experts_w2->abs_offset,
                                               l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                               ff_exp, latent, 0u, UINT32_MAX) != 0);
    ds4_gpu_concurrent_group_end(cg4);
    if (!ok4) return false;
    if (tp_moe) {
        ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
        ds4_gpu_tensor *part_lat = part
            ? ds4_gpu_tensor_view(part, 0, (uint64_t)T * latent * sizeof(int64_t))
            : NULL;
        const int cg5 = ds4_gpu_concurrent_group_begin();
        const bool ok5 = part_lat &&
            (split_gdp
                 ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                           l->m5_gdp_wo->abs_offset, l->m5_gdp_wo->type,
                                                           (uint64_t)g_m5_v_heads * g_m5_v_dim,
                                                           (uint64_t)h0 * g_m5_v_dim, odim, E,
                                                           g->o_normed, T) != 0
                 : m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E)) &&
            ds4_gpu_m5_weighted_sum_masked_i64(part_lat, g->expert_part, g->router_w,
                                               g->router_sel, T, n_used, latent) != 0;
        ds4_gpu_concurrent_group_end(cg5);
        ds4_gpu_tensor_free(part_lat);
        if (!ok5) return false;
        if (split_gdp && !m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd))
            return false;
        return m5_par_moe_tp_finish(g, m, l, il, T, pw, defer_final_wide);
    }
    const int cg5 = ds4_gpu_concurrent_group_begin();
    const bool ok5 =
        m5_matmul(g->upd, m, l->m5_gdp_wo, g->o_normed, T, odim, E) &&
        m5_weighted_sum_rms_norm(g, m, l, T, n_used, latent, cg5 != 0);
    ds4_gpu_concurrent_group_end(cg5);
    if (!ok5) return false;
    const int cg6 = ds4_gpu_concurrent_group_begin();
    const bool ok6 =
        ds4_gpu_m5_wide_write_mix_norm(g->ffn_normed, g->streams, g->upd, m->map, m->size,
                                       l->m5_attn_wide_write->abs_offset,
                                       l->m5_attn_wide_retention->abs_offset,
                                       l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                       T, E, 3u, DS4_RMS_EPS, g_m5_max_forget) != 0 &&
        m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E);
    ds4_gpu_concurrent_group_end(cg6);
    if (!ok6) return false;
    if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                         T, E, shared_ff, g->clamp_scale)) return false;
    if (!m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E)) return false;
    if (defer_final_wide && pw) {
        *pw = (m5_pending_wide){
            .active = true,
            .in0 = g->routed_out,
            .in1 = g->shared_out,
            .write_off = l->m5_ffn_wide_write->abs_offset,
            .ret_off = l->m5_ffn_wide_retention->abs_offset,
        };
        return true;
    }
    return ds4_gpu_m5_add_wide_write(g->streams, g->routed_out, g->shared_out, m->map, m->size,
                                     l->m5_ffn_wide_write->abs_offset,
                                     l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                     g_m5_max_forget) != 0;
}

static bool m5_mqa_moe_parallel(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                uint32_t il, uint32_t T,
                                m5_pending_wide *pw, bool defer_final_wide) {
    const uint32_t E = DS4_N_EMBD;
    const bool tp_moe = g->tp_world >= 2u;
    const bool split_attn = tp_moe && g->tp_attn && il < mistral5_main_blocks();
    const uint32_t q_h0 = split_attn ? g->tp_q_h0 : 0u;
    const uint32_t q_nh = split_attn ? g->tp_q_nh : DS4_N_HEAD;
    const uint64_t qdim = (uint64_t)q_nh * DS4_N_HEAD_DIM;
    const uint64_t kvdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_q = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint64_t topk = DS4_N_INDEXER_TOP_K;
    const uint32_t pos = g->pos;
    const uint32_t n_keys = pos + T;
    const uint32_t latent = DS4_N_MOE_LATENT;
    const uint32_t ff_exp = DS4_N_FF_EXP;
    const uint32_t n_used = DS4_N_EXPERT_USED;
    const uint32_t n_expert = DS4_N_EXPERT;
    const uint32_t shared_ff = g_ds4_shape.n_ff_shared;
    if (!m5_enter_wide_mix2(g, m, pw, l, T)) return false;
    ds4_gpu_tensor *const mq_outs[5] = { g->aq, g->ak, g->av, g->ik_raw, g->iw };
    const uint64_t mq_offs[5] = {
        l->attn_q->abs_offset + (uint64_t)q_h0 * DS4_N_HEAD_DIM * m5_tp_row_bytes(l->attn_q),
        l->attn_k->abs_offset,
        l->attn_v->abs_offset,
        l->m5_indexer_wk->abs_offset,
        l->m5_indexer_weights_proj->abs_offset,
    };
    const uint32_t mq_types[5] = {
        l->attn_q->type, l->attn_k->type, l->attn_v->type,
        l->m5_indexer_wk->type, l->m5_indexer_weights_proj->type,
    };
    const uint64_t mq_dims[5] = { qdim, kvdim, kvdim, idx_dim, DS4_N_INDEXER_HEAD };
    const int cg1 = ds4_gpu_concurrent_group_begin();
    const bool ok1 = m5_matmul_join_off(m, 5u, mq_outs, mq_offs, mq_types, mq_dims, g->xn, T, E) &&
                     ds4_gpu_m5_layernorm(g->iq_in, g->xn, m->map, m->size,
                                          l->m5_indexer_q_input_norm->abs_offset,
                                          l->m5_indexer_q_input_norm_b->abs_offset, T, E, 1e-6f) != 0 &&
                     m5_moe_gate_latent(g, m, l, g->shortcut_normed, T, E, n_expert, latent);
    ds4_gpu_concurrent_group_end(cg1);
    if (!ok1) return false;
    const int cg2 = ds4_gpu_concurrent_group_begin();
    const bool ok2 = m5_matmul(g->iq_b, m, l->m5_indexer_wq_b, g->iq_in, T, E, idx_q) &&
                     ds4_gpu_m5_layernorm(g->ik_normed, g->ik_raw, m->map, m->size,
                                          l->indexer_k_norm->abs_offset, l->indexer_k_norm_b->abs_offset,
                                          T, (uint32_t)idx_dim, 1e-6f) != 0 &&
                     ds4_gpu_core_kv_store_tensor(g->k_cache[il], g->v_cache[il], g->ak, g->av, T, 1u,
                                                  DS4_N_HEAD_DIM, g->ctx_cap, pos, false) != 0 &&
                     ds4_gpu_m5_router_topk(g->router_sel, g->router_w, g->router_logits, m->map, m->size,
                                            l->ffn_exp_probs_b->abs_offset, T, n_expert, n_used,
                                            g_m5_bias_logit ? 1u : 0u, DS4_EXPERT_WEIGHT_SCALE) != 0;
    ds4_gpu_concurrent_group_end(cg2);
    if (!ok2) return false;
    if (ds4_gpu_tensor_copy(g->ik_cache[il], (uint64_t)pos * idx_dim * sizeof(float),
                            g->ik_normed, 0, (uint64_t)T * idx_dim * sizeof(float)) == 0) return false;
    if (tp_moe &&
        ds4_gpu_core_moe_tp_owner_mask_tensor(g->router_sel, T * n_used,
                                              g->tp_first, g->tp_count) == 0)
        return false;
    const uint32_t tile_first = tp_moe ? g->tp_first : 0u;
    const uint32_t tile_count = tp_moe ? g->tp_count : n_expert;
    const bool use_tiled = T >= 2u && T <= 16u &&
        ds4_env_flag("DS4_M5_MOE_TILED", true) &&
        ds4_gpu_core_moe_mv_tiled_enabled() &&
        l->m5_moe_experts_w1->type == DS4_TENSOR_MXFP4 &&
        l->m5_moe_experts_w2->type == DS4_TENSOR_MXFP4 &&
        ds4_gpu_core_moe_mv_tiled_supported(39u, 39u, n_expert, T, n_used, latent, ff_exp) &&
        ds4_gpu_core_moe_mv_tiles_plan_tensor(g->router_sel, n_expert, T, n_used, 39u, 39u,
                                              ff_exp, latent, tile_first, tile_count) != 0;
    const float scale = 0.08838834764831845f;
    const float idx_scale = scale / sqrtf((float)DS4_N_INDEXER_HEAD);
    const int cg3 = ds4_gpu_concurrent_group_begin();
    bool ok3 = true;
    if (n_keys < topk) {
        ok3 = ds4_gpu_m5_sel_identity(g->sel, T, pos, (uint32_t)topk) != 0;
    } else {
        const bool exact_idx = T > 1u && T <= ds4_gpu_verify_rows_exact();
        ok3 = ((T <= 8u && DS4_N_INDEXER_HEAD == 4u && DS4_N_INDEXER_HEAD_DIM == 128u &&
                ds4_gpu_m5_idx_scores_rows(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                           T, n_keys, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                           pos, idx_scale) != 0)
                   ? 1
                   : T == 1u
                   ? ds4_gpu_core_indexer_score_one_tensor(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                                           n_keys, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                                           idx_scale, DS4_GPU_INDEX_KEYS_F32)
                   : (!exact_idx && DS4_N_INDEXER_HEAD <= 4u && DS4_N_INDEXER_HEAD_DIM <= 128u)
                       ? ds4_gpu_m5_idx_scores_block(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il], T, n_keys,
                                                     DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, pos, idx_scale)
                       : ds4_gpu_core_indexer_scores_batch_tensor(g->idx_scores, g->iq_b, g->iw, g->ik_cache[il],
                                                                  n_keys, T, pos, 1u, DS4_N_INDEXER_HEAD,
                                                                  DS4_N_INDEXER_HEAD_DIM, idx_scale,
                                                                  DS4_GPU_INDEX_KEYS_F32)) != 0;
    }
    if (ok3) {
        ok3 = use_tiled
            ? ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(g->expert_mid_all, g->latent_in,
                                                         m->map, m->size,
                                                         l->m5_moe_experts_w1->abs_offset,
                                                         l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                         latent, ff_exp, g->clamp_scale) != 0
            : ds4_gpu_core_moe_mv_mid_relu2_tensor(g->expert_mid_all, g->latent_in, g->router_sel,
                                                   m->map, m->size,
                                                   l->m5_moe_experts_w1->abs_offset,
                                                   l->m5_moe_experts_w1->type, n_expert, T, n_used,
                                                   latent, ff_exp, g->clamp_scale) != 0;
    }
    ds4_gpu_concurrent_group_end(cg3);
    if (!ok3) return false;
    const int cg4 = ds4_gpu_concurrent_group_begin();
    const bool ok4 =
        (n_keys < topk ||
         ds4_gpu_core_indexer_topk_radix_tensor(g->sel, g->idx_scores, NULL, n_keys, T, (uint32_t)topk) != 0) &&
        (use_tiled
             ? ds4_gpu_core_moe_mv_down_tiled_tensor(g->expert_part, g->expert_mid_all,
                                                     m->map, m->size,
                                                     l->m5_moe_experts_w2->abs_offset,
                                                     l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                                     ff_exp, latent, 0u, UINT32_MAX) != 0
             : ds4_gpu_core_moe_mv_down_tensor(g->expert_part, g->expert_mid_all, g->router_sel,
                                               m->map, m->size,
                                               l->m5_moe_experts_w2->abs_offset,
                                               l->m5_moe_experts_w2->type, n_expert, T, n_used,
                                               ff_exp, latent, 0u, UINT32_MAX) != 0);
    ds4_gpu_concurrent_group_end(cg4);
    if (!ok4) return false;
    if (tp_moe) {
        ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
        ds4_gpu_tensor *part_lat = part
            ? ds4_gpu_tensor_view(part, 0, (uint64_t)T * latent * sizeof(int64_t))
            : NULL;
        const int cg5 = ds4_gpu_concurrent_group_begin();
        const bool ok5 = part_lat &&
            ds4_gpu_m5_sel_counts(g->n_sel, T, pos, (uint32_t)topk) != 0 &&
            ds4_gpu_m5_weighted_sum_masked_i64(part_lat, g->expert_part, g->router_w,
                                               g->router_sel, T, n_used, latent) != 0;
        ds4_gpu_concurrent_group_end(cg5);
        ds4_gpu_tensor_free(part_lat);
        if (!ok5) return false;
        if (ds4_gpu_core_gqa_attn_tensor(g->aout, g->aq, g->gate_ones, g->k_cache[il], g->v_cache[il],
                                         g->sel, g->n_sel,
                                         T <= M5_SPEC_MAX_T ? g->attn_part : NULL, T, q_nh, DS4_N_HEAD_KV,
                                         DS4_N_HEAD_DIM, pos, true, (uint32_t)topk,
                                         1.0f / sqrtf((float)DS4_N_HEAD_DIM), 0u, 0u) == 0)
            return false;
        const bool wo_ok = split_attn
            ? ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd, m->map, m->size,
                                                      l->attn_output->abs_offset, l->attn_output->type,
                                                      (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM,
                                                      (uint64_t)q_h0 * DS4_N_HEAD_DIM, qdim, E,
                                                      g->aout, T) != 0
            : m5_matmul(g->upd, m, l->attn_output, g->aout, T, qdim, E);
        if (!wo_ok) return false;
        if (split_attn && !m5_tp_reduce_tensor(g, il, DS4_TP_GATE_ATTN, T, E, g->upd))
            return false;
        return m5_par_moe_tp_finish(g, m, l, il, T, pw, defer_final_wide);
    }
    const int cg5 = ds4_gpu_concurrent_group_begin();
    const bool ok5 =
        ds4_gpu_m5_sel_counts(g->n_sel, T, pos, (uint32_t)topk) != 0 &&
        m5_weighted_sum_rms_norm(g, m, l, T, n_used, latent, cg5 != 0);
    ds4_gpu_concurrent_group_end(cg5);
    if (!ok5) return false;
    if (ds4_gpu_core_gqa_attn_tensor(g->aout, g->aq, g->gate_ones, g->k_cache[il], g->v_cache[il],
                                     g->sel, g->n_sel,
                                     T <= M5_SPEC_MAX_T ? g->attn_part : NULL, T, DS4_N_HEAD, DS4_N_HEAD_KV,
                                     DS4_N_HEAD_DIM, pos, true, (uint32_t)topk,
                                     1.0f / sqrtf((float)DS4_N_HEAD_DIM), 0u, 0u) == 0) return false;
    if (!m5_matmul(g->upd, m, l->attn_output, g->aout, T, qdim, E)) return false;
    const int cg7 = ds4_gpu_concurrent_group_begin();
    const bool ok7 =
        ds4_gpu_m5_wide_write_mix_norm(g->ffn_normed, g->streams, g->upd, m->map, m->size,
                                       l->m5_attn_wide_write->abs_offset,
                                       l->m5_attn_wide_retention->abs_offset,
                                       l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                       T, E, 3u, DS4_RMS_EPS, g_m5_max_forget) != 0 &&
        m5_matmul(g->routed_out, m, l->ffn_latent_up, g->latent_norm, T, latent, E);
    ds4_gpu_concurrent_group_end(cg7);
    if (!ok7) return false;
    if (!m5_matmul_relu2(g->shared_mid, m, l->m5_moe_shared_w1, g->ffn_normed,
                         T, E, shared_ff, g->clamp_scale)) return false;
    if (!m5_matmul(g->shared_out, m, l->m5_moe_shared_w2, g->shared_mid, T, shared_ff, E)) return false;
    if (defer_final_wide && pw) {
        *pw = (m5_pending_wide){
            .active = true,
            .in0 = g->routed_out,
            .in1 = g->shared_out,
            .write_off = l->m5_ffn_wide_write->abs_offset,
            .ret_off = l->m5_ffn_wide_retention->abs_offset,
        };
        return true;
    }
    return ds4_gpu_m5_add_wide_write(g->streams, g->routed_out, g->shared_out, m->map, m->size,
                                     l->m5_ffn_wide_write->abs_offset,
                                     l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                     g_m5_max_forget) != 0;
}

static bool m5_dense_block(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                           uint32_t il, uint32_t T) {
    if (g->tp_world >= 2u && g->tp_ffn) {
        const uint32_t c0 = g->tp_dense_c0, nc = g->tp_dense_nc;
        const uint64_t w1_off = l->m5_ffn_w1->abs_offset +
                                (uint64_t)c0 * m5_tp_row_bytes(l->m5_ffn_w1);
        if (!m5_matmul_relu2_off(g->dense_mid, m, w1_off, l->m5_ffn_w1->type,
                                 g->ffn_normed, T, DS4_N_EMBD, nc, g->clamp_scale))
            return false;
        if (ds4_gpu_matmul_quant_kslice_rows_tensor(g->upd2, m->map, m->size,
                                                    l->m5_ffn_w2->abs_offset, l->m5_ffn_w2->type,
                                                    DS4_N_FF_DENSE, c0, nc, DS4_N_EMBD,
                                                    g->dense_mid, T) == 0)
            return false;
        if (g->tp_opt) {
            ds4_gpu_tensor *part = m5_tp_partial(g, il, DS4_TP_GATE_FFN, T);
            return part &&
                   ds4_gpu_m5_f32_to_exact_i64(part, g->upd2, T * DS4_N_EMBD) != 0 &&
                   m5_tp_ffn_i64_gate(g, il, T, DS4_N_EMBD, g->upd2, 0u, NULL);
        }
        return m5_tp_reduce_tensor(g, il, DS4_TP_GATE_FFN, T, DS4_N_EMBD, g->upd2);
    }
    if (!m5_matmul_relu2(g->dense_mid, m, l->m5_ffn_w1, g->ffn_normed,
                         T, DS4_N_EMBD, DS4_N_FF_DENSE, g->clamp_scale)) return false;
    return m5_matmul(g->upd2, m, l->m5_ffn_w2, g->dense_mid, T, DS4_N_FF_DENSE, DS4_N_EMBD) != 0;
}

static bool m5_prof_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("M5_PROFILE") != NULL;
    return on;
}

static bool m5_prof_sync_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("M5_PROFILE_SYNC") != NULL;
    return on;
}

static bool m5_forward_slice_inner(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   uint32_t T, uint32_t layer_start, uint32_t layer_end,
                                   bool has_input_hc, float *output_hc,
                                   float *logits_out, int *argmax_out, int next_token,
                                   bool run_prime, bool want_out_norm, uint32_t snap_tokens,
                                   bool verify_multi_logits) {
    const uint32_t trunk = mistral5_main_blocks();
    if (!g || T == 0u || T > g->cap_tokens || g->pos + T > g->ctx_cap) return false;
    if (layer_end >= trunk) layer_end = trunk - 1u;
    if (layer_start > layer_end || layer_start < g->layer_start || layer_end > g->layer_end) return false;
    if (!has_input_hc && layer_start != 0u) return false;
    if (argmax_out) *argmax_out = -1;
    const uint32_t pos0 = g->pos;
    const bool is_last_stage = layer_end + 1u == trunk;
    const bool prof = m5_prof_on();
    double p_embed = 0, p_attn = 0, p_ffn = 0, p_prime = 0, p_head = 0, pt = 0, t_all = 0;
    if (prof) { t_all = now_sec(); pt = t_all; }
    if (!has_input_hc) {
        if (ds4_gpu_embed_tokens_quant_tensor(g->embed, g->tok_ids, m->map, m->size,
                                              w->token_embd->abs_offset, w->token_embd->type,
                                              DS4_N_VOCAB, T, DS4_N_EMBD) == 0) { fprintf(stderr, "m5: embed\n"); return false; }
        if (ds4_gpu_repeat_hc_rows_tensor(g->streams, g->embed, T, DS4_N_EMBD, 3u) == 0) { fprintf(stderr, "m5: repeat\n"); return false; }
    }
    if (prof) { p_embed = now_sec() - pt; pt = now_sec(); }
    const bool fuse_wide = !g_m5_ssd_streaming && !g->imatrix_active &&
                           !prof && !m5_prof_sync_on() &&
                           getenv("DS4_M5_DISABLE_WIDE_FUSE") == NULL &&
                           getenv("M5_SKIP_MOE") == NULL &&
                           getenv("M5_SKIP_GDP") == NULL &&
                           getenv("M5_SKIP_MQA") == NULL &&
                           getenv("M5_SKIP_MOE_SHARED") == NULL;
    m5_pending_wide pw = {0};
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const uint32_t ffn = mistral5_ffn_kind(il);
        if (T == 1u && g->tp_world >= 2u && g->tp_opt && !g_m5_ssd_streaming &&
            ds4_gpu_tp_gate_prefetch_on()) {
            const uint32_t mix = mistral5_mixer_kind(il);
            const bool has_attn_gate = (mix == 1u && g->tp_gdp) || (mix == 2u && g->tp_attn);
            const bool want_head = is_last_stage && (logits_out != NULL || verify_multi_logits) &&
                                   (g->tp_rank == 0u || g->tp_vocab_slice ||
                                    ds4_env_flag("DS4_TP_WORKER_HEAD", false));
            for (int gk = 0; gk < 2; gk++) {
                const bool is_attn = gk == 0;
                if (is_attn ? !has_attn_gate : !(ffn == 2u || (ffn == 1u && g->tp_ffn))) continue;
                ds4_gate_prefetch pf = {0};
                if (is_attn && ffn == 2u) {
                    ds4_gate_prefetch_rows(&pf, l->m5_moe_shared_w1,
                                           g->tp_ffn ? g->tp_shared_c0 : 0u,
                                           g->tp_ffn ? g->tp_shared_nc : g_ds4_shape.n_ff_shared);
                    ds4_gate_prefetch_tensor(&pf, l->m5_moe_shared_w2);
                } else if (is_attn && ffn == 1u) {
                    ds4_gate_prefetch_rows(&pf, l->m5_ffn_w1,
                                           g->tp_ffn ? g->tp_dense_c0 : 0u,
                                           g->tp_ffn ? g->tp_dense_nc : DS4_N_FF_DENSE);
                    ds4_gate_prefetch_tensor(&pf, l->m5_ffn_w2);
                } else {
                    if (!is_attn && ffn == 2u) ds4_gate_prefetch_tensor(&pf, l->ffn_latent_up);
                    if (il + 1u <= layer_end) {
                        const ds4_layer_weights *nx = &w->layer[il + 1u];
                        if (mistral5_mixer_kind(il + 1u) == 1u) {
                            const uint64_t nh0 = g->tp_gdp ? g->tp_gdp_h0 : 0u;
                            const uint64_t nnh = g->tp_gdp ? g->tp_gdp_nh : g_m5_v_heads;
                            ds4_gate_prefetch_rows(&pf, nx->m5_gdp_wq, nh0 * g_m5_qk_dim, nnh * g_m5_qk_dim);
                            ds4_gate_prefetch_rows(&pf, nx->m5_gdp_wk, nh0 * g_m5_qk_dim * g_m5_householder,
                                                   nnh * g_m5_qk_dim * g_m5_householder);
                            ds4_gate_prefetch_rows(&pf, nx->m5_gdp_wv, nh0 * g_m5_v_dim * g_m5_householder,
                                                   nnh * g_m5_v_dim * g_m5_householder);
                            ds4_gate_prefetch_rows(&pf, nx->m5_gdp_wo_gate, nh0 * g_m5_v_dim, nnh * g_m5_v_dim);
                        } else {
                            const uint64_t nh0 = g->tp_attn ? g->tp_q_h0 : 0u;
                            const uint64_t nnh = g->tp_attn ? g->tp_q_nh : DS4_N_HEAD;
                            ds4_gate_prefetch_rows(&pf, nx->attn_q, nh0 * DS4_N_HEAD_DIM, nnh * DS4_N_HEAD_DIM);
                            ds4_gate_prefetch_tensor(&pf, nx->attn_k);
                            ds4_gate_prefetch_tensor(&pf, nx->attn_v);
                            ds4_gate_prefetch_tensor(&pf, nx->m5_indexer_wq_b);
                        }
                        if (mistral5_ffn_kind(il + 1u) == 2u) {
                            ds4_gate_prefetch_tensor(&pf, nx->ffn_gate_inp);
                            ds4_gate_prefetch_tensor(&pf, nx->ffn_latent_down);
                        }
                    } else if (want_head && w->output) {
                        const bool slice = g->tp_vocab_slice && g->tp_vocab_nv != 0u;
                        ds4_gate_prefetch_rows(&pf, w->output, slice ? g->tp_vocab_v0 : 0u,
                                               slice ? g->tp_vocab_nv : DS4_N_VOCAB);
                    }
                }
                ds4_gate_prefetch_set(&pf, is_attn ? DS4_TP_GATE_ATTN : DS4_TP_GATE_FFN,
                                      m, "Mistral 5", false);
            }
        }
        if (g_m5_ssd_streaming && T > 1u) {
            if (g_m5_prefill_stage_active && ffn == 2u) {
                if (!m5_prefill_stage_prepare(m, w, il)) {
                    ds4_gpu_ssd_prefill_stage_release();
                    g_m5_prefill_stage_active = false;
                    if (!metal_graph_stream_map_layer(m, w, il)) return false;
                } else if (m5_prefill_stage_overlap_on()) {
                    const uint32_t nxt = m5_next_moe_layer(il + 1u);
                    if (nxt != UINT32_MAX && (nxt & 1u) != (il & 1u))
                        (void)m5_prefill_stage_submit(m, w, nxt);
                }
            } else if (!metal_graph_stream_map_layer(m, w, il)) {
                if (getenv("M5_STAGE_DEBUG")) fprintf(stderr, "m5: map layer failed il=%u\n", il);
                return false;
            }
        }
        const bool par_moe = ffn == 2u && (g->tp_world < 2u || g->tp_opt) &&
            !g_m5_ssd_streaming && !g->imatrix_active &&
            (T == 1u || (T <= ds4_gpu_verify_rows_exact() && T <= 7u)) &&
            !prof && !m5_prof_sync_on() &&
            getenv("DS4_M5_DISABLE_PARALLEL_MOE") == NULL &&
            getenv("M5_MOE_LEGACY") == NULL && getenv("M5_SKIP_GDP") == NULL &&
            getenv("M5_SKIP_MQA") == NULL && getenv("M5_SKIP_MOE") == NULL &&
            getenv("M5_SKIP_MOE_SHARED") == NULL && getenv("M5_SKIP_MOE_MV") == NULL &&
            getenv("M5_MOE_ROUTER_TWICE") == NULL && getenv("M5_MOE_LATENTDOWN_TWICE") == NULL &&
            getenv("M5_MOE_PRE_TWICE") == NULL && getenv("M5_MOE_TOPK_TWICE") == NULL &&
            getenv("M5_MV_TWICE") == NULL && getenv("M5_MOE_POST_TWICE") == NULL &&
            getenv("M5_MOE_DUMP") == NULL && getenv("M5_SYNC_MV") == NULL &&
            getenv("M5_PROFILE_MQA") == NULL && getenv("M5_DEBUG_SEL") == NULL;
        if (par_moe) {
            const bool pok = mistral5_mixer_kind(il) == 1u
                ? m5_gdp_moe_parallel(g, m, l, il, T, snap_tokens, &pw, fuse_wide)
                : m5_mqa_moe_parallel(g, m, l, il, T, &pw, fuse_wide);
            if (!pok) { fprintf(stderr, "m5: par layer %u\n", il); return false; }
            if (g->tp_world < 2u && T <= 8u && !g->held_encode && (il == 0u || il == 3u || il == 11u) &&
                !g_m5_ssd_streaming && !m5_prof_sync_on() &&
                ds4_gpu_commands_active() && ds4_gpu_commit_point() == 0)
                return false;
            continue;
        }
        if (ffn == 2u) {
            if (!m5_enter_wide_mix2(g, m, &pw, l, T)) { fprintf(stderr, "m5: shortcut/attn mix %u\n", il); return false; }
        } else if (!m5_enter_wide_mix1(g, m, &pw, g->xn, l->m5_attn_wide_read->abs_offset,
                                       l->attn_norm->abs_offset, T)) { fprintf(stderr, "m5: attn mix %u\n", il); return false; }
        if (mistral5_mixer_kind(il) == 1u) {
            if (!m5_gdp_block(g, m, l, il, T, snap_tokens)) { fprintf(stderr, "m5: gdp %u\n", il); return false; }
        } else {
            if (!m5_mqa_block(g, m, l, il, T, g->xn)) { fprintf(stderr, "m5: mqa %u\n", il); return false; }
        }
        if (ffn != 0u && !m5_prof_sync_on() && !prof) {
            if (ds4_gpu_m5_wide_write_mix_norm(g->ffn_normed, g->streams, g->upd, m->map, m->size,
                                               l->m5_attn_wide_write->abs_offset,
                                               l->m5_attn_wide_retention->abs_offset,
                                               l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                               T, DS4_N_EMBD, 3u, DS4_RMS_EPS, g_m5_max_forget) == 0) {
                fprintf(stderr, "m5: attn write/ffn mix %u\n", il);
                return false;
            }
            if (ffn == 1u) {
                if (!m5_dense_block(g, m, l, il, T)) { fprintf(stderr, "m5: dense %u\n", il); return false; }
                if (fuse_wide) {
                    pw = (m5_pending_wide){
                        .active = true,
                        .in0 = g->upd2,
                        .in1 = NULL,
                        .write_off = l->m5_ffn_wide_write->abs_offset,
                        .ret_off = l->m5_ffn_wide_retention->abs_offset,
                    };
                } else if (ds4_gpu_m5_wide_write(g->streams, g->upd2, m->map, m->size,
                                                 l->m5_ffn_wide_write->abs_offset,
                                                 l->m5_ffn_wide_retention->abs_offset, T, DS4_N_EMBD, 3u,
                                                 g_m5_max_forget) == 0) { fprintf(stderr, "m5: ffn write %u\n", il); return false; }
            } else {
                const bool skip_moe = getenv("M5_SKIP_MOE") != NULL;
                const int wide_mode = skip_moe ? 0 : (fuse_wide ? 2 : 1);
                if (!m5_moe_block(g, m, l, il, T, wide_mode, &pw)) { fprintf(stderr, "m5: moe %u\n", il); return false; }
                if (skip_moe && ds4_gpu_m5_wide_write(g->streams, g->upd2, m->map, m->size,
                                                      l->m5_ffn_wide_write->abs_offset,
                                                      l->m5_ffn_wide_retention->abs_offset, T,
                                                      DS4_N_EMBD, 3u, g_m5_max_forget) == 0) {
                    fprintf(stderr, "m5: ffn write %u\n", il);
                    return false;
                }
            }
        } else if (ffn == 0u && fuse_wide) {
            pw = (m5_pending_wide){
                .active = true,
                .in0 = g->upd,
                .in1 = NULL,
                .write_off = l->m5_attn_wide_write->abs_offset,
                .ret_off = l->m5_attn_wide_retention->abs_offset,
            };
        } else {
            if (ds4_gpu_m5_wide_write(g->streams, g->upd, m->map, m->size,
                                      l->m5_attn_wide_write->abs_offset,
                                      l->m5_attn_wide_retention->abs_offset, T, DS4_N_EMBD, 3u,
                                      g_m5_max_forget) == 0) { fprintf(stderr, "m5: attn write %u\n", il); return false; }
            if (prof) { const double tnow = now_sec(); p_attn += tnow - pt; pt = tnow; }
            if (m5_prof_sync_on()) {
                if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
                if (!ds4_gpu_begin_commands()) return false;
            }
            if (ffn != 0u) {
                if (!ds4_gpu_m5_wide_mix_norm(g->ffn_normed, g->streams, m->map, m->size,
                                              l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                              T, DS4_N_EMBD, 3u, DS4_RMS_EPS)) { fprintf(stderr, "m5: ffn mix %u\n", il); return false; }
                if (ffn == 1u) {
                    if (!m5_dense_block(g, m, l, il, T)) { fprintf(stderr, "m5: dense %u\n", il); return false; }
                } else {
                    if (!m5_moe_block(g, m, l, il, T, 0, NULL)) { fprintf(stderr, "m5: moe %u\n", il); return false; }
                }
                if (ds4_gpu_m5_wide_write(g->streams, g->upd2, m->map, m->size,
                                          l->m5_ffn_wide_write->abs_offset,
                                          l->m5_ffn_wide_retention->abs_offset, T, DS4_N_EMBD, 3u,
                                          g_m5_max_forget) == 0) { fprintf(stderr, "m5: ffn write %u\n", il); return false; }
            }
            if (prof) { const double tnow = now_sec(); p_ffn += tnow - pt; pt = tnow; }
            if (m5_prof_sync_on()) {
                if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
                if (!ds4_gpu_begin_commands()) return false;
            }
        }
        if (g->tp_world < 2u && T <= 8u && !g->held_encode && (il == 0u || il == 3u || il == 11u) &&
            !g_m5_ssd_streaming && !m5_prof_sync_on() &&
            ds4_gpu_commands_active() && ds4_gpu_commit_point() == 0)
            return false;
    }
    const bool do_prime = run_prime && is_last_stage && g->has_mtp_layer &&
                          g->mtp_enabled && !g_m5_ssd_streaming && !g->imatrix_active;
    if (output_hc != NULL && !m5_flush_pending_wide(g, m, &pw, T)) return false;
    bool out_normed = false;
    if (is_last_stage && (do_prime || want_out_norm || verify_multi_logits)) {
        if (!m5_enter_wide_mix1(g, m, &pw, g->xn, w->m5_output_wide_read->abs_offset,
                                w->output_norm->abs_offset, T)) { fprintf(stderr, "m5: out mix\n"); return false; }
        out_normed = true;
    }
    if (do_prime) {
        if (g->mtp_last_valid && pos0 > 0u && g->mtp_primed_pos == pos0 - 1u) {
            ds4_gpu_tensor *t0 = ds4_gpu_tensor_view(g->mtp_tok_ids, 0, sizeof(int32_t));
            const bool pok = t0 && m5_mtp_prime_gpu(g, m, w, pos0 - 1u, t0, g->mtp_last, 1u);
            ds4_gpu_tensor_free(t0);
            if (!pok) { fprintf(stderr, "m5: mtp gap prime\n"); return false; }
            g->mtp_primed_pos = pos0;
        }
        const uint32_t n_prime = next_token >= 0 ? T : (T - 1u);
        if (n_prime > 0u && g->mtp_primed_pos == pos0) {
            ds4_gpu_tensor *tp = ds4_gpu_tensor_view(g->mtp_tok_ids, sizeof(int32_t),
                                                     (uint64_t)n_prime * sizeof(int32_t));
            const bool pok = tp && m5_mtp_prime_gpu(g, m, w, pos0, tp, g->xn, n_prime);
            ds4_gpu_tensor_free(tp);
            if (!pok) { fprintf(stderr, "m5: mtp prime\n"); return false; }
            g->mtp_primed_pos = pos0 + n_prime;
        }
        if (ds4_gpu_tensor_copy(g->mtp_last, 0, g->xn, (uint64_t)(T - 1u) * DS4_N_EMBD * sizeof(float),
                                (uint64_t)DS4_N_EMBD * sizeof(float)) == 0) return false;
        g->mtp_last_valid = true;
    }
    if (prof) { const double tnow = now_sec(); p_prime += tnow - pt; pt = tnow; }
    const bool tp_worker_skip = g->tp_world >= 2u && g->tp_rank != 0u && !g->tp_vocab_slice &&
        (g_m5_tp_vocab_split ? !ds4_env_flag("DS4_TP_WORKER_HEAD", false)
                             : !ds4_engine_tp_head_read(g->engine));
    const bool tp_use_vocab_slice = g->tp_world >= 2u && g->tp_vocab_slice && g->tp_vocab_nv > 0u &&
                                    !verify_multi_logits;
    if (verify_multi_logits && is_last_stage && !tp_worker_skip) {
        if (T > M5_WIDE_MAX_ROWS) return false;
        if (!out_normed && !m5_enter_wide_mix1(g, m, &pw, g->xn, w->m5_output_wide_read->abs_offset,
                                               w->output_norm->abs_offset, T)) { fprintf(stderr, "m5: out mix\n"); return false; }
        out_normed = true;
        if (!m5_matmul(g->logits, m, w->output, g->xn, T, DS4_N_EMBD, DS4_N_VOCAB)) {
            fprintf(stderr, "m5: out mm verify\n");
            return false;
        }
        if (ds4_gpu_core_argmax_rows_tensor(g->verify_argmax, g->logits, DS4_N_VOCAB, T) == 0)
            return false;
    } else if (logits_out && is_last_stage && !tp_worker_skip) {
        if (g_m5_ssd_streaming && T > 1u && !metal_graph_stream_map_output(m, w)) return false;
        if (!out_normed && !m5_enter_wide_mix1(g, m, &pw, g->xn, w->m5_output_wide_read->abs_offset,
                                               w->output_norm->abs_offset, T)) { fprintf(stderr, "m5: out mix\n"); return false; }
        out_normed = true;
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->xn, (uint64_t)(T - 1u) * DS4_N_EMBD * sizeof(float),
                                                   DS4_N_EMBD * sizeof(float));
        if (tp_use_vocab_slice) {
            const uint64_t v_off = w->output->abs_offset +
                                   (uint64_t)g->tp_vocab_v0 * m5_tp_row_bytes(w->output);
            if (!last || !m5_matmul_off(g->tp_vocab_logits, m, v_off, w->output->type,
                                        last, 1u, DS4_N_EMBD, g->tp_vocab_nv)) {
                ds4_gpu_tensor_free(last);
                fprintf(stderr, "m5: out mm vocab slice\n");
                return false;
            }
        } else {
            if (!last || !m5_matmul(g->logits, m, w->output, last, 1u, DS4_N_EMBD, DS4_N_VOCAB)) {
                ds4_gpu_tensor_free(last);
                fprintf(stderr, "m5: out mm\n");
                return false;
            }
            if (argmax_out && ds4_gpu_core_argmax_rows_tensor(g->verify_argmax, g->logits, DS4_N_VOCAB, 1u) == 0) {
                ds4_gpu_tensor_free(last);
                return false;
            }
        }
        ds4_gpu_tensor_free(last);
    }
    if (!m5_flush_pending_wide(g, m, &pw, T)) return false;
    g->pos = pos0 + T;
    if (output_hc != NULL || ((logits_out || verify_multi_logits) && is_last_stage && !tp_worker_skip)) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) return false;
        if (output_hc != NULL &&
            ds4_gpu_tensor_read(g->streams, 0, output_hc,
                                (uint64_t)T * 3u * DS4_N_EMBD * sizeof(float)) == 0)
            return false;
        if (verify_multi_logits && is_last_stage && !tp_worker_skip) {
            if (T <= M5_SPEC_MAX_T) {
                if (ds4_gpu_tensor_read(g->verify_argmax, 0, g->dist_verify_argmax,
                                        (uint64_t)T * sizeof(int32_t)) == 0)
                    return false;
                g->dist_verify_argmax_valid = true;
            }
            if (logits_out != NULL &&
                ds4_gpu_tensor_read(g->logits, 0, logits_out,
                                    (uint64_t)T * DS4_N_VOCAB * sizeof(float)) == 0)
                return false;
        } else if (logits_out && is_last_stage && !tp_worker_skip) {
            if (tp_use_vocab_slice) {
                if (ds4_gpu_tensor_read(g->tp_vocab_logits, 0, logits_out + g->tp_vocab_v0,
                                        (uint64_t)g->tp_vocab_nv * sizeof(float)) == 0)
                    return false;
            } else {
                if (ds4_gpu_tensor_read(g->logits, 0, logits_out, (uint64_t)DS4_N_VOCAB * sizeof(float)) == 0)
                    return false;
                if (argmax_out) {
                    int32_t top_id = -1;
                    if (ds4_gpu_tensor_read(g->verify_argmax, 0, &top_id, sizeof(top_id)) == 0) return false;
                    *argmax_out = (int)top_id;
                }
            }
        }
    }
    if (prof)
        fprintf(stderr,
                "m5 profile T=%u: embed %.1f attn %.1f ffn %.1f prime %.1f head %.1f total %.1f ms\n",
                T, p_embed * 1e3, p_attn * 1e3, p_ffn * 1e3, p_prime * 1e3, p_head * 1e3,
                (now_sec() - t_all) * 1e3);
    if (prof) {
        fprintf(stderr, "m5 probes:");
        for (int i = 0; i < 8; i++) {
            if (g_m5_probe_n[i])
                fprintf(stderr, " %s=%.1f/%llu", g_m5_probe_names[i],
                        g_m5_probe_sum[i] * 1e3, (unsigned long long)g_m5_probe_n[i]);
        }
        fprintf(stderr, "\n");
        memset(g_m5_probe_sum, 0, sizeof(g_m5_probe_sum));
        memset(g_m5_probe_n, 0, sizeof(g_m5_probe_n));
    }
    return true;
}

static bool m5_forward_tokens_inner(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                    uint32_t T, float *logits_out, int *argmax_out, int next_token,
                                    bool run_prime, bool want_out_norm, uint32_t snap_tokens) {
    return m5_forward_slice_inner(g, m, w, T, 0u, mistral5_main_blocks() - 1u, false, NULL,
                                  logits_out, argmax_out, next_token, run_prime, want_out_norm,
                                  snap_tokens, false);
}

static bool m5_forward_slice_ex(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                const int *tokens, uint32_t T, uint32_t layer_start, uint32_t layer_end,
                                const float *input_hc, float *output_hc,
                                float *logits_out, int *argmax_out, int next_token,
                                bool run_prime, bool want_out_norm, uint32_t snap_tokens,
                                bool verify_multi_logits) {
    const uint32_t trunk = mistral5_main_blocks();
    if (!g || T == 0u || T > g->cap_tokens || g->pos + T > g->ctx_cap) return false;
    if (layer_end >= trunk) layer_end = trunk - 1u;
    if (layer_start > layer_end || layer_start < g->layer_start || layer_end > g->layer_end) return false;
    if (!input_hc && (!tokens || layer_start != 0u)) return false;
    if (!m5_flush_keep(g)) return false;
    g->last_spec_snap_count = 0u;
    if (tokens) {
        for (uint32_t t = 0; t < T; t++)
            if (tokens[t] < 0 || tokens[t] >= (int)DS4_N_VOCAB) return false;
    }
    if (next_token >= (int)DS4_N_VOCAB) return false;
    if (input_hc) {
        if (ds4_gpu_tensor_write(g->streams, 0, input_hc,
                                 (uint64_t)T * 3u * DS4_N_EMBD * sizeof(float)) == 0)
            return false;
    } else {
        if (ds4_gpu_tensor_write(g->tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) == 0)
            return false;
    }
    const bool is_last_stage = layer_end + 1u == trunk;
    if (run_prime && is_last_stage && g->has_mtp_layer && g->mtp_enabled &&
        !g_m5_ssd_streaming && !g->imatrix_active && tokens) {
        if (ds4_gpu_tensor_write(g->mtp_tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) == 0)
            return false;
        if (next_token >= 0) {
            const int32_t nt = (int32_t)next_token;
            if (ds4_gpu_tensor_write(g->mtp_tok_ids, (uint64_t)T * sizeof(int32_t), &nt, sizeof(nt)) == 0)
                return false;
        }
    }
    bool tp_window = false;
    if (!m5_tp_window_begin(g, T, layer_start, layer_end, &tp_window)) return false;
    if (!ds4_gpu_commands_active() && ds4_gpu_begin_commands() == 0) {
        (void)m5_tp_window_end(tp_window);
        return false;
    }
    bool ok = m5_forward_slice_inner(g, m, w, T, layer_start, layer_end, input_hc != NULL, output_hc,
                                     logits_out, argmax_out, next_token,
                                     run_prime && tokens != NULL, want_out_norm, snap_tokens,
                                     verify_multi_logits);
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    if (!m5_tp_window_end(tp_window)) ok = false;
    return ok;
}

static uint32_t m5_next_moe_layer(uint32_t from) {
    for (uint32_t il = from; il < mistral5_main_blocks(); il++)
        if (mistral5_ffn_kind(il) == 2u) return il;
    return UINT32_MAX;
}

static bool m5_prefill_stage_submit(const ds4_model *m, const ds4_weights *w, uint32_t il) {
    const bool dbg = getenv("M5_STAGE_DEBUG") != NULL;
    if (!w || il >= mistral5_main_blocks() || g_m5_ssd_prefill_headroom_bytes == 0) { if (dbg) fprintf(stderr, "m5: stage early1 il=%u\n", il); return false; }
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) { if (dbg) fprintf(stderr, "m5: stage early2\n"); return false; }
    const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
    const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
    const ds4_gpu_stream_expert_table table =
        graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
    if (!ds4_gpu_wait_committed()) { if (dbg) fprintf(stderr, "m5: stage early3\n"); return false; }
    if (!glm_graph_begin_commands_if_needed()) { if (dbg) fprintf(stderr, "m5: stage early4\n"); return false; }
    const int ok = ds4_gpu_ssd_prefill_stage_submit(&table, g_m5_ssd_prefill_headroom_bytes) != 0;
    if (getenv("M5_STAGE_DEBUG"))
        fprintf(stderr, "m5: stage submit layer %u -> %d (headroom %llu)\n", il, ok,
                (unsigned long long)g_m5_ssd_prefill_headroom_bytes);
    return ok != 0;
}

static bool m5_prefill_stage_prepare(const ds4_model *m, const ds4_weights *w, uint32_t il) {
    const bool dbg = getenv("M5_STAGE_DEBUG") != NULL;
    if (getenv("DS4_SSD_PREFILL_FORCE_FAIL")) return false;
    if (!ds4_gpu_ssd_prefill_stage_wait(il)) {
        if (dbg) fprintf(stderr, "m5: stage wait failed il=%u\n", il);
        if (!m5_prefill_stage_submit(m, w, il)) return false;
        if (!ds4_gpu_ssd_prefill_stage_wait(il)) return false;
    }
    if (!metal_graph_stream_map_layer_decode(m, w, il)) { if (dbg) fprintf(stderr, "m5: stage map decode failed il=%u\n", il); return false; }
    ds4_gpu_ssd_prefill_stage stage;
    if (!ds4_gpu_ssd_prefill_stage_get(il, &stage)) { if (dbg) fprintf(stderr, "m5: stage get failed il=%u\n", il); return false; }
    if (dbg) fprintf(stderr, "m5: stage prepared il=%u\n", il);
    return true;
}

static int m5_prefill_stage_overlap_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on;
}

static void m5_prefill_stage_cleanup(void) {
    if (g_m5_prefill_stage_active) {
        g_m5_prefill_stage_active = false;
        ds4_gpu_ssd_prefill_stage_release();
    }
}

static bool m5_forward_tokens_ex(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 const int *tokens, uint32_t T, float *logits_out, int *argmax_out,
                                 int next_token) {
    if (!g || T == 0u || T > g->cap_tokens || g->pos + T > g->ctx_cap) return false;
    if (!m5_flush_keep(g)) return false;
    g->last_spec_snap_count = 0u;
    for (uint32_t t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= (int)DS4_N_VOCAB) return false;
    if (next_token >= (int)DS4_N_VOCAB) return false;
    if (g_m5_ssd_streaming) {
        g_m5_stream_weights = w;
        if (T == 1u) {
            if (!g_m5_decode_static_map_ready) {
                if (!metal_graph_stream_map_decode_static_all(m, w)) return false;
                g_m5_decode_static_map_ready = true;
            }
        } else {
            g_m5_decode_static_map_ready = false;
            if (!metal_graph_stream_map_token(m, w)) return false;
            const uint32_t first_moe = m5_next_moe_layer(0u);
            if (first_moe != UINT32_MAX && g_m5_ssd_prefill_headroom_bytes != 0 &&
                ds4_gpu_ssd_prefill_prefetch_enabled() &&
                m5_prefill_stage_submit(m, w, first_moe))
                g_m5_prefill_stage_active = true;
            else
                ds4_gpu_ssd_prefill_stage_release();
        }
    }
    if (ds4_gpu_tensor_write(g->tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) == 0) {
        m5_prefill_stage_cleanup();
        return false;
    }
    if (g->mtp_enabled && !g_m5_ssd_streaming && !g->imatrix_active) {
        if (ds4_gpu_tensor_write(g->mtp_tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) == 0) {
            m5_prefill_stage_cleanup();
            return false;
        }
        if (next_token >= 0) {
            const int32_t nt = (int32_t)next_token;
            if (ds4_gpu_tensor_write(g->mtp_tok_ids, (uint64_t)T * sizeof(int32_t), &nt, sizeof(nt)) == 0) {
                m5_prefill_stage_cleanup();
                return false;
            }
        }
    }
    bool tp_window = false;
    if (!m5_tp_window_begin(g, T, 0u, mistral5_main_blocks() - 1u, &tp_window)) {
        m5_prefill_stage_cleanup();
        return false;
    }
    if (!ds4_gpu_commands_active() && ds4_gpu_begin_commands() == 0) {
        (void)m5_tp_window_end(tp_window);
        m5_prefill_stage_cleanup();
        return false;
    }
    bool ok = m5_forward_tokens_inner(g, m, w, T, logits_out, argmax_out, next_token, true, false, 0u);
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    if (!m5_tp_window_end(tp_window)) ok = false;
    m5_prefill_stage_cleanup();
    return ok;
}

static bool m5_forward_tokens(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                              const int *tokens, uint32_t T, float *logits_out, int next_token) {
    return m5_forward_tokens_ex(g, m, w, tokens, T, logits_out, NULL, next_token);
}

static uint32_t m5_draft_head_mode(void) {
    if (getenv("DS4_M5_MTP_Q8_DRAFT_HEAD")) return 0u;
    const char *v = getenv("DS4_M5_DRAFT_HEAD_Q4");
    if (!v || !v[0]) return 1u;
    if (strcmp(v, "0") == 0) return 0u;
    if (strcmp(v, "2") == 0) return 2u;
    return 1u;
}

static float m5_mtp_conf_tau(void) {
    const char *v = getenv("DS4_M5_MTP_CONF");
    if (!v || !v[0]) return 0.22f;
    const float tau = (float)atof(v);
    return isfinite(tau) && tau > 0.0f && tau <= 1.0f ? tau : 0.0f;
}

static float m5_mtp_conf_keep_tau(float tau) {
    const char *v = getenv("DS4_M5_MTP_CONF_KEEP");
    float keep = 0.12f;
    if (v && v[0]) {
        const float parsed = (float)atof(v);
        keep = isfinite(parsed) && parsed >= 0.0f ? parsed : 0.0f;
    }
    return keep < tau ? keep : tau;
}

static bool m5_mtp_gpu_stop_on(void) {
    const char *v = getenv("DS4_M5_MTP_GPU_STOP");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static const ds4_draft_head *m5_draft_head_sub(ds4_mistral5_gpu_graph *g, const ds4_engine *e) {
    if (!g || !e || !e->model.map || !e->weights.output || m5_draft_head_mode() != 2u) return NULL;
    return ds4_draft_head_load(&g->draft_head, &e->model, e->weights.output, &e->vocab, NULL, "Mistral 5 MTP", NULL)
        ? &g->draft_head : NULL;
}

static ds4_gpu_tensor *m5_draft_head_q4(ds4_mistral5_gpu_graph *g, const ds4_engine *e) {
    if (!g || !e || !e->model.map || !e->weights.output || m5_draft_head_mode() == 0u)
        return NULL;
    if (!g->draft_head_q4_tried) {
        g->draft_head_q4_tried = true;
        const ds4_tensor *w = e->weights.output;
        if (w->type == DS4_TENSOR_Q8_0 && w->ndim >= 2u && (w->dim[0] % 32u) == 0u) {
            pthread_mutex_lock(&g_m5_shared_q4_mu);
            for (size_t i = 0; i < sizeof(g_m5_shared_q4) / sizeof(g_m5_shared_q4[0]); i++) {
                if (g_m5_shared_q4[i].engine == e &&
                    g_m5_shared_q4[i].map == e->model.map &&
                    g_m5_shared_q4[i].abs_offset == w->abs_offset &&
                    g_m5_shared_q4[i].bytes == w->bytes &&
                    g_m5_shared_q4[i].q4 != NULL) {
                    g->draft_head_q4 = g_m5_shared_q4[i].q4;
                    g->draft_head_q4_shared = true;
                    pthread_mutex_unlock(&g_m5_shared_q4_mu);
                    return g->draft_head_q4;
                }
            }
            ds4_gpu_tensor *built = ds4_draft_head_q4(&e->model, w, "Mistral 5 MTP");
            if (built) {
                bool stored = false;
                for (size_t i = 0; i < sizeof(g_m5_shared_q4) / sizeof(g_m5_shared_q4[0]); i++) {
                    if (g_m5_shared_q4[i].q4 == NULL) {
                        g_m5_shared_q4[i] = (m5_shared_q4_entry){
                            .engine = e,
                            .map = e->model.map,
                            .abs_offset = w->abs_offset,
                            .bytes = w->bytes,
                            .q4 = built,
                        };
                        stored = true;
                        break;
                    }
                }
                g->draft_head_q4 = built;
                g->draft_head_q4_shared = stored;
            }
            pthread_mutex_unlock(&g_m5_shared_q4_mu);
        }
    }
    return g->draft_head_q4;
}

static bool m5_mtp_step_gpu(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                            uint32_t pos, const ds4_gpu_tensor *tok_id, const ds4_gpu_tensor *h_in,
                            ds4_gpu_tensor *draft_out, ds4_gpu_tensor *prob_out,
                            const ds4_draft_head *sub_head, const ds4_gpu_tensor *q4_head,
                            bool use_conf, bool gpu_stop, float conf_tau, float keep_tau,
                            const ds4_gpu_tensor *gate_stop) {
    if (!g || !w || !g->mtp_h || g_m5_mtp_layers == 0u || !w->m5_mtp_eh_proj) return false;
    if (pos + 1u > g->ctx_cap) return false;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t il = mistral5_main_blocks();
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->attn_norm || !l->attn_q || !l->ffn_norm || !l->ffn_gate_inp) return false;
    if (ds4_gpu_embed_tokens_quant_tensor(g->embed, tok_id, m->map, m->size,
                                          w->token_embd->abs_offset, w->token_embd->type,
                                          DS4_N_VOCAB, 1u, E) == 0) return false;
    const int cg_eh = ds4_gpu_concurrent_group_begin();
    const bool ok_eh =
        ds4_gpu_rms_norm_weight_tensor(g->mtp_cat_lo, g->embed, m->map, m->size,
                                       w->m5_mtp_enorm->abs_offset, E, DS4_RMS_EPS) != 0 &&
        ds4_gpu_rms_norm_weight_tensor(g->mtp_cat_hi, h_in, m->map, m->size,
                                       w->m5_mtp_hnorm->abs_offset, E, DS4_RMS_EPS) != 0;
    ds4_gpu_concurrent_group_end(cg_eh);
    if (!ok_eh) return false;
    if (!m5_matmul(g->mtp_x0, m, w->m5_mtp_eh_proj, g->mtp_cat, 1u, 2u * E, E)) return false;
    if (ds4_gpu_rms_norm_weight_tensor(g->mtp_n, g->mtp_x0, m->map, m->size,
                                       l->attn_norm->abs_offset, E, DS4_RMS_EPS) == 0) return false;
    g->pos = pos;
    if (!m5_mqa_block(g, m, l, il, 1u, g->mtp_n)) return false;
    const int cg_fn = ds4_gpu_concurrent_group_begin();
    const bool ok_fn =
        ds4_gpu_add_rms_norm_weight_tensor(g->ffn_normed, g->mtp_r1, g->mtp_x0, g->upd,
                                           m->map, m->size, l->ffn_norm->abs_offset, E,
                                           DS4_RMS_EPS) != 0 &&
        ds4_gpu_rms_norm_weight_tensor(g->shortcut_normed, g->mtp_x0, m->map, m->size,
                                       l->m5_moe_shortcut_norm->abs_offset, E, DS4_RMS_EPS) != 0;
    ds4_gpu_concurrent_group_end(cg_fn);
    if (!ok_fn) return false;
    if (!m5_moe_block(g, m, l, il, 1u, 0, NULL)) return false;
    if (ds4_gpu_add_rms_norm_weight_tensor(g->mtp_h, g->mtp_r1, g->mtp_r1, g->upd2,
                                           m->map, m->size, w->m5_mtp_norm->abs_offset, E,
                                           DS4_RMS_EPS) == 0) return false;
    if (draft_out) {
        ds4_gpu_tensor *ldst = g->mtp_logits;
        const bool ok = sub_head
            ? (use_conf
                ? ds4_draft_head_argmax_prob(sub_head, draft_out, prob_out, ldst, g->mtp_argmax_tmp,
                                             E, g->mtp_h, gate_stop)
                : ds4_draft_head_argmax(sub_head, draft_out, ldst, g->mtp_argmax_tmp, E, g->mtp_h))
            : ((q4_head
                ? ds4_gpu_core_matvec_q4_0_weights_gated_tensor(ldst, q4_head, E, DS4_N_VOCAB,
                                                                g->mtp_h, gate_stop) != 0
                : m5_matmul(ldst, m, w->output, g->mtp_h, 1u, E, DS4_N_VOCAB) != 0) &&
               (use_conf
                ? (gate_stop
                    ? ds4_gpu_core_argmax_prob_gated_tensor(draft_out, prob_out, g->mtp_argmax_tmp,
                                                            ldst, DS4_N_VOCAB, gate_stop) != 0
                    : ds4_gpu_core_argmax_prob_tensor(draft_out, prob_out, g->mtp_argmax_tmp,
                                                      ldst, DS4_N_VOCAB) != 0)
                : ds4_gpu_core_argmax_tensor(draft_out, g->mtp_argmax_tmp, ldst, DS4_N_VOCAB) != 0));
        if (!ok) return false;
        if (gpu_stop && ds4_gpu_core_conf_update_tensor(g->mtp_stop, prob_out, conf_tau, keep_tau) == 0)
            return false;
    }
    return true;
}

DS4_MAYBE_UNUSED static bool m5_mtp_step(ds4_mistral5_gpu_graph *g, const ds4_model *m,
                                         const ds4_weights *w, uint32_t pos, int token,
                                         const float *hidden, float *logits_out) {
    if (!g || !w || !g->mtp_h || g_m5_mtp_layers == 0u || !w->m5_mtp_eh_proj) return false;
    if (!m5_flush_keep(g)) return false;
    if (pos + 1u > g->ctx_cap || token < 0 || token >= (int)DS4_N_VOCAB) return false;
    const uint32_t E = DS4_N_EMBD;
    const int32_t tok = (int32_t)token;
    const bool was_active = ds4_gpu_commands_active();
    if (was_active && !ds4_gpu_end_commands()) return false;
    bool ok = ds4_gpu_tensor_write(g->tok_ids, 0, &tok, sizeof(tok)) != 0 &&
              ds4_gpu_tensor_write(g->mtp_h, 0, hidden, (uint64_t)E * sizeof(float)) != 0 &&
              ds4_gpu_begin_commands() != 0;
    ds4_gpu_tensor *tview = ok ? ds4_gpu_tensor_view(g->tok_ids, 0, sizeof(int32_t)) : NULL;
    ok = ok && tview && m5_mtp_step_gpu(g, m, w, pos, tview, g->mtp_h, NULL, NULL, NULL, NULL, false, false, 0.0f, 0.0f, NULL);
    ds4_gpu_tensor_free(tview);
    if (ok && logits_out)
        ok = m5_matmul(g->logits, m, w->output, g->mtp_h, 1u, E, DS4_N_VOCAB) != 0;
    g->pos = pos + 1u;
    if (logits_out) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        if (ok && ds4_gpu_tensor_read(g->logits, 0, logits_out, (uint64_t)DS4_N_VOCAB * sizeof(float)) == 0)
            ok = false;
    } else if (!was_active) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    }
    return ok;
}

static bool m5_mtp_prime_gpu(ds4_mistral5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                             uint32_t pos, const ds4_gpu_tensor *tok_ids, const ds4_gpu_tensor *h_src,
                             uint32_t n_prime) {
    if (g_m5_mtp_layers == 0u || n_prime == 0u) return true;
    if (!g || !w || !g->mtp_h || !w->m5_mtp_eh_proj || pos + n_prime > g->ctx_cap) return false;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t il = mistral5_main_blocks();
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->attn_norm || !l->attn_k || !l->attn_v || !l->m5_indexer_wk) return false;
    if (ds4_gpu_embed_tokens_quant_tensor(g->embed, tok_ids, m->map, m->size,
                                          w->token_embd->abs_offset, w->token_embd->type,
                                          DS4_N_VOCAB, n_prime, E) == 0) return false;
    if (n_prime == 1u) {
        const int cg_eh = ds4_gpu_concurrent_group_begin();
        const bool ok_eh =
            ds4_gpu_rms_norm_weight_tensor(g->mtp_cat_lo, g->embed, m->map, m->size,
                                           w->m5_mtp_enorm->abs_offset, E, DS4_RMS_EPS) != 0 &&
            ds4_gpu_rms_norm_weight_tensor(g->mtp_cat_hi, h_src, m->map, m->size,
                                           w->m5_mtp_hnorm->abs_offset, E, DS4_RMS_EPS) != 0;
        ds4_gpu_concurrent_group_end(cg_eh);
        if (!ok_eh) return false;
    } else {
        const int cg_eh = ds4_gpu_concurrent_group_begin();
        const bool ok_eh =
            ds4_gpu_rms_norm_weight_rows_tensor(g->mtp_n, g->embed, m->map, m->size,
                                                w->m5_mtp_enorm->abs_offset, E, n_prime, DS4_RMS_EPS) != 0 &&
            ds4_gpu_rms_norm_weight_rows_tensor(g->mtp_r1, h_src, m->map, m->size,
                                                w->m5_mtp_hnorm->abs_offset, E, n_prime, DS4_RMS_EPS) != 0;
        ds4_gpu_concurrent_group_end(cg_eh);
        if (!ok_eh) return false;
        if (ds4_gpu_m5_concat2(g->mtp_cat, g->mtp_n, g->mtp_r1, n_prime, E) == 0) return false;
    }
    if (!m5_matmul(g->mtp_x0, m, w->m5_mtp_eh_proj, g->mtp_cat, n_prime, 2u * E, E)) return false;
    if (ds4_gpu_rms_norm_weight_rows_tensor(g->mtp_n, g->mtp_x0, m->map, m->size,
                                            l->attn_norm->abs_offset, E, n_prime, DS4_RMS_EPS) == 0) return false;
    const uint32_t saved_pos = g->pos;
    g->pos = pos;
    const bool ok = m5_mqa_prime_kv(g, m, l, il, n_prime, g->mtp_n);
    g->pos = saved_pos;
    return ok;
}

static bool m5_spec_restore_snap(ds4_mistral5_gpu_graph *g, uint32_t snap_idx) {
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->conv_snap[il]) continue;
        const uint64_t conv_bytes = ds4_gpu_tensor_bytes(g->conv_state[il]);
        const uint64_t ssm_bytes = ds4_gpu_tensor_bytes(g->ssm_state[il]);
        if (ds4_gpu_tensor_copy(g->conv_state[il], 0, g->conv_snap[il],
                                (uint64_t)snap_idx * conv_bytes, conv_bytes) == 0) return false;
        if (ds4_gpu_tensor_copy(g->ssm_state[il], 0, g->ssm_snap[il],
                                (uint64_t)snap_idx * ssm_bytes, ssm_bytes) == 0) return false;
    }
    return true;
}

static bool m5_mtp_adapt_depth_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_M5_MTP_ADAPT_DEPTH", true);
    return on != 0;
}

static bool m5_spec_held_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_M5_SPEC_HELD", true);
    return on != 0;
}

static int m5_mtp_adapt_depth(const ds4_mistral5_gpu_graph *g, int ran_depth,
                              uint32_t kept_drafts, int max_depth) {
    if (max_depth <= 2) return max_depth;
    if (kept_drafts >= (uint32_t)ran_depth) {
        const int open_d = ran_depth >= 4 ? max_depth : ran_depth + 3;
        return open_d < max_depth ? open_d : max_depth;
    }
    const uint32_t cnt = g->adapt_at < 4u ? g->adapt_at : 4u;
    uint32_t max_k = kept_drafts;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (g->adapt_hist[i] > max_k) max_k = g->adapt_hist[i];
    }
    uint32_t cap = max_k + 1u;
    if (cap < 2u) cap = 2u;
    if (cap > (uint32_t)max_depth) cap = (uint32_t)max_depth;
    return (int)cap;
}

static bool m5_held_wanted(const ds4_session *s, uint32_t pos, uint32_t rows) {
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    return s && s->engine && !s->engine->tp.active &&
           g && g->tp_world < 2u && g->held_tok_ids && m5_spec_held_on() &&
           !g_m5_ssd_streaming && !g->imatrix_active &&
           !m5_prof_on() && !m5_prof_sync_on() &&
           rows >= 2u && rows <= M5_SPEC_MAX_T && rows <= g->cap_tokens &&
           pos + rows <= g->ctx_cap &&
           getenv("DS4_METAL_ENCODER_TIMELINE") == NULL &&
           getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS") == NULL &&
           getenv("M5_DEBUG_SEL") == NULL &&
           getenv("M5_PROFILE_MQA") == NULL &&
           getenv("M5_SYNC_MV") == NULL &&
           getenv("M5_MOE_DUMP") == NULL &&
           getenv("M5_MOE_LEGACY") == NULL;
}

static void m5_held_encode_next(ds4_session *s, uint32_t pos, uint32_t rows, int first_token) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    ds4_engine *e = s ? s->engine : NULL;
    if (!g || !e || !g->held_tok_ids) return;
    ds4_mistral5_gpu_graph *h = ds4_spec_held_begin(&s->spec_held, s, g, sizeof(*g));
    if (!h) return;
    h->keep_pending = false;
    h->predraft_valid = false;
    h->last_spec_snap_count = 0u;
    h->pos = pos;
    h->held_encode = true;
    h->tok_ids = g->held_tok_ids;
    ds4_gpu_set_verify_rows_exact(M5_SPEC_MAX_T);
    bool ok = m5_forward_tokens_inner(h, &e->model, &e->weights, rows, NULL, NULL, -1,
                                      false, true, rows - 1u);
    if (ok) ok = m5_matmul(h->logits, &e->model, e->weights.output, h->xn,
                           rows, DS4_N_EMBD, DS4_N_VOCAB) != 0;
    if (ok) ok = ds4_gpu_core_argmax_rows_tensor(h->verify_argmax, h->logits,
                                                 DS4_N_VOCAB, rows) != 0;
    ds4_gpu_set_verify_rows_exact(0u);
    h->tok_ids = g->tok_ids;
    h->held_encode = false;
    (void)ds4_spec_held_end(&s->spec_held, ok, pos, rows, first_token);
}

static int m5_spec_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                         bool ignore_eos, ds4_think_mode think_mode, bool sampled, float temperature,
                         int top_k, float top_p, float min_p, uint64_t *rng,
                         int *accepted, int accepted_cap, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!m5_ws_claim(g->ws, s)) {
        if (errlen) snprintf(err, errlen, "mistral5 mtp: workspace claim failed");
        s->checkpoint_valid = false;
        return -1;
    }
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t V = DS4_N_VOCAB, E = DS4_N_EMBD;
    const uint32_t pos = g->pos;
    int depth = e->mtp_draft_tokens > 1 ? e->mtp_draft_tokens : 6;
    const char *depth_env = getenv("M5_SPEC_DEPTH");
    const bool has_depth_env = depth_env && depth_env[0];
    if (has_depth_env) depth = atoi(depth_env);
    if (depth > (int)(M5_SPEC_MAX_T - 1u)) depth = (int)(M5_SPEC_MAX_T - 1u);
    if (depth > (int)g->cap_tokens - 1) depth = (int)g->cap_tokens - 1;
    if (depth > max_tokens - 1) depth = max_tokens - 1;
    if (depth > accepted_cap - 1) depth = accepted_cap - 1;
    if (depth > (int)(g->ctx_cap - pos) - 1) depth = (int)(g->ctx_cap - pos) - 1;
    if (!has_depth_env && m5_mtp_adapt_depth_on()) {
        if (g->predraft_valid && first_token == g->predraft_token && pos == g->predraft_pos &&
            g->predraft_depth >= 1u && (int)g->predraft_depth <= depth) {
            depth = (int)g->predraft_depth;
        } else if (g->last_adapt_depth >= 1u && (int)g->last_adapt_depth < depth) {
            depth = (int)g->last_adapt_depth;
        }
    }
    accepted[0] = first_token;
    if (depth < 1 || pos == 0u || !g->mtp_enabled || g_m5_ssd_streaming || g->imatrix_active ||
        !g->mtp_last_valid || g->mtp_primed_pos != pos - 1u) {
        if (!m5_flush_keep_session(s, g)) {
            if (errlen) snprintf(err, errlen, "mistral5 mtp: flush failed");
            s->checkpoint_valid = false;
            return -1;
        }
        if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
        return 1;
    }
    const double t0 = now_sec();
    const ds4_draft_head *sub_head = m5_draft_head_sub(g, e);
    ds4_gpu_tensor *q4_head = sub_head ? NULL : m5_draft_head_q4(g, e);
    const float conf_tau = m5_mtp_conf_tau();
    const float keep_tau = m5_mtp_conf_keep_tau(conf_tau);
    const bool use_conf = conf_tau > 0.0f && depth > 1;
    const bool gpu_stop = use_conf && m5_mtp_gpu_stop_on();
    typedef struct { float cum; uint32_t stopped; uint32_t produced; uint32_t pad; } m5_conf_state;
    const m5_conf_state init_stop = { 1.0f, 0u, 0u, 0u };
    const bool predraft_hit = g->predraft_valid &&
                              first_token == g->predraft_token &&
                              pos == g->predraft_pos &&
                              (uint32_t)depth == g->predraft_depth &&
                              use_conf == g->predraft_use_conf &&
                              gpu_stop == g->predraft_gpu_stop &&
                              conf_tau == g->predraft_conf_tau &&
                              keep_tau == g->predraft_keep_tau &&
                              sub_head == g->predraft_sub_head &&
                              q4_head == g->predraft_q4_head;
    if (predraft_hit) {
        bool wait_ok = true;
        if (g->keep_pending) {
            if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) wait_ok = false;
            if (ds4_gpu_wait_committed() == 0) wait_ok = false;
        }
        if (!wait_ok) {
            ds4_spec_held_drop(&s->spec_held);
            g->keep_pending = false;
            g->predraft_valid = false;
            if (errlen) snprintf(err, errlen, "mistral5 mtp: flush failed");
            s->checkpoint_valid = false;
            return -1;
        }
    } else {
        if (!m5_flush_keep_session(s, g)) {
            if (errlen) snprintf(err, errlen, "mistral5 mtp: flush failed");
            s->checkpoint_valid = false;
            return -1;
        }
        g->last_spec_snap_count = 0u;
    }
    bool ok = true;
    if (!predraft_hit) {
        ds4_gpu_tensor *stop_flag = gpu_stop ? ds4_gpu_tensor_view(g->mtp_stop, sizeof(float), sizeof(uint32_t)) : NULL;
        const int32_t tok0 = (int32_t)first_token;
        ok = (!gpu_stop || stop_flag) && ds4_gpu_tensor_write(g->tok_ids, 0, &tok0, sizeof(tok0)) != 0;
        if (ok && gpu_stop) ok = ds4_gpu_tensor_write(g->mtp_stop, 0, &init_stop, sizeof(init_stop)) != 0;
        if (ok && !ds4_gpu_commands_active()) ok = ds4_gpu_begin_commands() != 0;
        for (int i = 0; ok && i < depth; i++) {
            ds4_gpu_tensor *tview = i == 0
                ? ds4_gpu_tensor_view(g->tok_ids, 0, sizeof(int32_t))
                : ds4_gpu_tensor_view(g->mtp_draft_ids, (uint64_t)(i - 1) * sizeof(int32_t), sizeof(int32_t));
            ds4_gpu_tensor *dview = ds4_gpu_tensor_view(g->mtp_draft_ids, (uint64_t)i * sizeof(int32_t), sizeof(int32_t));
            ds4_gpu_tensor *pview = use_conf
                ? ds4_gpu_tensor_view(g->mtp_probs, (uint64_t)i * sizeof(float), sizeof(float))
                : NULL;
            const ds4_gpu_tensor *hin = i == 0 ? g->mtp_last : g->mtp_h;
            const ds4_gpu_tensor *gate_stop = gpu_stop && i > 0 ? stop_flag : NULL;
            ok = tview && dview && (!use_conf || pview) &&
                 m5_mtp_step_gpu(g, m, w, pos - 1u + (uint32_t)i, tview, hin, dview, pview,
                                 sub_head, q4_head, use_conf, gpu_stop, conf_tau, keep_tau, gate_stop);
            ds4_gpu_tensor_free(tview);
            ds4_gpu_tensor_free(dview);
            ds4_gpu_tensor_free(pview);
        }
        if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
        ds4_gpu_tensor_free(stop_flag);
    }
    int32_t drafts[M5_SPEC_MAX_T];
    float probs[M5_SPEC_MAX_T];
    m5_conf_state stop_out = { 0.0f, 0u, 0u, 0u };
    memset(drafts, 0, sizeof(drafts));
    if (ok) ok = ds4_gpu_tensor_read(g->mtp_draft_ids, 0, drafts, (uint64_t)depth * sizeof(int32_t)) != 0;
    if (ok && gpu_stop) ok = ds4_gpu_tensor_read(g->mtp_stop, 0, &stop_out, sizeof(stop_out)) != 0;
    if (ok && use_conf && !gpu_stop) ok = ds4_gpu_tensor_read(g->mtp_probs, 0, probs, (uint64_t)depth * sizeof(float)) != 0;
    if (!ok) {
        ds4_spec_held_drop(&s->spec_held);
        g->keep_pending = false;
        g->predraft_valid = false;
        g->pos = pos;
        if (errlen) snprintf(err, errlen, "mistral5 mtp: draft failed");
        s->checkpoint_valid = false;
        return -1;
    }
    const int lim = gpu_stop && (int)stop_out.produced < depth ? (int)stop_out.produced : depth;
    int nd = 0;
    float cum = 1.0f;
    for (int i = 0; i < lim; i++) {
        if (drafts[i] < 0 || (uint32_t)drafts[i] >= V) break;
        if (ignore_eos && ds4_token_is_stop_for_think_mode(e, drafts[i], think_mode)) break;
        if (use_conf && !gpu_stop) {
            const float p = isfinite(probs[i]) && probs[i] > 0.0f ? probs[i] : 0.0f;
            cum *= p;
            if (cum < keep_tau) break;
            nd = i + 1;
            if (drafts[i] == eos_token && !ignore_eos) break;
            if (cum < conf_tau) break;
        } else {
            nd = i + 1;
            if (drafts[i] == eos_token && !ignore_eos) break;
        }
    }
    if (nd < 1) {
        ds4_spec_held_drop(&s->spec_held);
        g->keep_pending = false;
        g->predraft_valid = false;
        g->last_spec_snap_count = 0u;
        g->pos = pos;
        if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
        return 1;
    }
    const uint32_t T = (uint32_t)(1 + nd);
    const double t_draft = now_sec();
    bool took_held = false;
    if (predraft_hit && !sampled && s->spec_held.cb &&
        ds4_spec_held_take(&s->spec_held, s, g, pos, T, first_token)) {
        took_held = true;
        ok = ds4_spec_held_commit(&s->spec_held) != 0 && ds4_gpu_wait_committed() != 0;
    } else {
        ds4_spec_held_drop(&s->spec_held);
        g->keep_pending = false;
        g->predraft_valid = false;
        g->last_spec_snap_count = 0u;
    }
    bool tp_verify_sent = false;
    if (!took_held) {
        int32_t toks[M5_SPEC_MAX_T];
        int vtoks[M5_SPEC_MAX_T];
        toks[0] = (int32_t)first_token;
        vtoks[0] = first_token;
        for (int i = 0; i < nd; i++) {
            toks[i + 1] = drafts[i];
            vtoks[i + 1] = (int)drafts[i];
        }
        const bool tp_leader = e->tp.active && e->tp.rank == 0 && e->tp.ctx != NULL;
        if (tp_leader) {
            if (ds4_tp_send_verify(e->tp.ctx, s->tp_session_id, vtoks, T) != 0) tp_verify_sent = true;
            else ok = false;
        }
        bool tp_window = false;
        if (ok) ok = m5_tp_window_begin(g, T, 0u, mistral5_main_blocks() - 1u, &tp_window);
        if (ok) ok = ds4_gpu_tensor_write(g->tok_ids, 0, toks, (uint64_t)T * sizeof(int32_t)) != 0;
        g->pos = pos;
        ds4_gpu_set_verify_rows_exact(M5_SPEC_MAX_T);
        if (ok) ok = ds4_gpu_begin_commands() != 0;
        if (ok) ok = m5_forward_tokens_inner(g, m, w, T, NULL, NULL, -1, false, true, T - 1u);
        if (ok) ok = m5_matmul(g->logits, m, w->output, g->xn, T, E, V) != 0;
        if (ok && !sampled) ok = ds4_gpu_core_argmax_rows_tensor(g->verify_argmax, g->logits, V, T) != 0;
        if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
        ds4_gpu_set_verify_rows_exact(0u);
        if (!m5_tp_window_end(tp_window)) ok = false;
    }
    if (!ok) {
        if (tp_verify_sent) ds4_tp_mark_failed(e->tp.ctx);
        g->pos = pos;
        if (errlen) snprintf(err, errlen, "mistral5 mtp: verify failed");
        s->checkpoint_valid = false;
        return -1;
    }
    const double t_verify = now_sec();
    int n = 1;
    int replacement = -1;
    int bonus = -1;
    if (!sampled) {
        int32_t target_argmax[M5_SPEC_MAX_T];
        if (ds4_gpu_tensor_read(g->verify_argmax, 0, target_argmax, (uint64_t)T * sizeof(int32_t)) == 0) {
            if (tp_verify_sent) ds4_tp_mark_failed(e->tp.ctx);
            g->pos = pos;
            if (errlen) snprintf(err, errlen, "mistral5 mtp: argmax read failed");
            s->checkpoint_valid = false;
            return -1;
        }
        for (int i = 0; i < nd; i++) {
            if (target_argmax[i] == drafts[i]) n++;
            else break;
        }
        bonus = (int)target_argmax[n - 1];
    } else {
        float *rows = xmalloc((size_t)T * (size_t)V * sizeof(float));
        if (!rows || ds4_gpu_tensor_read(g->logits, 0, rows, (uint64_t)T * V * sizeof(float)) == 0) {
            free(rows);
            if (tp_verify_sent) ds4_tp_mark_failed(e->tp.ctx);
            g->pos = pos;
            if (errlen) snprintf(err, errlen, "mistral5 mtp: sampled logits read failed");
            s->checkpoint_valid = false;
            return -1;
        }
        if (!s->sample_probs) s->sample_probs = xmalloc((size_t)V * sizeof(s->sample_probs[0]));
        for (int i = 0; i < nd; i++) {
            if (!rng || !sample_build_probabilities(rows + (size_t)i * V, V, temperature,
                                                    top_k, top_p, min_p, s->sample_probs)) {
                free(rows);
                if (tp_verify_sent) ds4_tp_mark_failed(e->tp.ctx);
                g->pos = pos;
                if (errlen) snprintf(err, errlen, "mistral5 mtp: target distribution failed");
                s->checkpoint_valid = false;
                return -1;
            }
            if (m5_tp_opt_env_on()) {
                uint64_t pos_rng = *rng ^ 0x9e3779b97f4a7c15ULL ^
                                   ((uint64_t)(pos + 1u + (uint32_t)i) * 0xbf58476d1ce4e5b9ULL);
                pos_rng = (pos_rng ^ (pos_rng >> 30)) * 0xbf58476d1ce4e5b9ULL;
                pos_rng = (pos_rng ^ (pos_rng >> 27)) * 0x94d049bb133111ebULL;
                pos_rng ^= pos_rng >> 31;
                if (pos_rng == 0u) pos_rng = 1u;
                (void)ds4_sample_uniform(rng);
                const float target_p = s->sample_probs[drafts[i]];
                const float u_acc = ds4_sample_uniform(&pos_rng);
                if (target_p > 0.0f && isfinite(target_p) && (target_p >= 1.0f || u_acc <= target_p)) {
                    n++;
                    continue;
                }
                replacement = speculative_point_replacement(s, drafts[i], &pos_rng);
            } else if (speculative_point_accept(s->sample_probs[drafts[i]], 1.0f, rng)) {
                n++;
                continue;
            } else {
                replacement = speculative_point_replacement(s, drafts[i], rng);
            }
            if (replacement < 0) {
                free(rows);
                if (tp_verify_sent) ds4_tp_mark_failed(e->tp.ctx);
                g->pos = pos;
                if (errlen) snprintf(err, errlen, "mistral5 mtp: replacement sampling failed");
                s->checkpoint_valid = false;
                return -1;
            }
            break;
        }
        memcpy(s->logits, rows + (size_t)(n - 1) * V, (size_t)V * sizeof(float));
        free(rows);
    }
    if (e->tp.active && e->tp.rank == 0 && e->tp.ctx != NULL &&
        !ds4_tp_send_verify_commit(e->tp.ctx,
                                   n == (int)T ? DS4_TP_VERIFY_COMMIT_FULL
                                               : DS4_TP_VERIFY_COMMIT_PREFIX,
                                   (int32_t)n)) {
        g->pos = pos;
        if (errlen) snprintf(err, errlen, "mistral5 mtp: tp verify commit failed");
        s->checkpoint_valid = false;
        return -1;
    }
    const uint32_t kept_drafts = (uint32_t)(n - 1);
    g->adapt_hist[g->adapt_at & 3u] = kept_drafts;
    g->adapt_at++;
    int full_max_depth = e->mtp_draft_tokens > 1 ? e->mtp_draft_tokens : 6;
    if (has_depth_env) full_max_depth = atoi(depth_env);
    if (full_max_depth > (int)(M5_SPEC_MAX_T - 1u)) full_max_depth = (int)(M5_SPEC_MAX_T - 1u);
    if (!has_depth_env && m5_mtp_adapt_depth_on()) {
        g->last_adapt_depth = (uint32_t)m5_mtp_adapt_depth(g, depth, kept_drafts, full_max_depth);
    } else {
        g->last_adapt_depth = (uint32_t)(full_max_depth > 0 ? full_max_depth : 1);
    }
    const double t_judge = now_sec();
    const uint32_t next_pos = pos + (uint32_t)n;
    int next_depth = 0;
    const bool allow_predraft = !sampled && bonus >= 0 && (uint32_t)bonus < V &&
                                getenv("DS4_M5_DISABLE_PREDRAFT") == NULL &&
                                !(!ignore_eos && (bonus == eos_token ||
                                                  ds4_token_is_stop_for_think_mode(e, bonus, think_mode)));
    if (allow_predraft) {
        next_depth = (int)g->last_adapt_depth;
        if (next_depth > (int)g->cap_tokens - 1) next_depth = (int)g->cap_tokens - 1;
        if (next_depth > (max_tokens - n) - 1) next_depth = (max_tokens - n) - 1;
        if (next_depth > accepted_cap - 1) next_depth = accepted_cap - 1;
        if (next_depth > (int)(g->ctx_cap - next_pos) - 1) next_depth = (int)(g->ctx_cap - next_pos) - 1;
        if (next_depth < 1) next_depth = 0;
    }
    const bool next_use_conf = conf_tau > 0.0f && next_depth > 1;
    const bool next_gpu_stop = next_use_conf && m5_mtp_gpu_stop_on();
    int32_t cb3_toks[M5_SPEC_MAX_T + 1u];
    uint32_t n_cb3_toks = 0u;
    for (int i = 0; i < n - 1; i++) cb3_toks[n_cb3_toks++] = drafts[i];
    const uint32_t bonus_slot = n_cb3_toks;
    if (next_depth >= 1) cb3_toks[n_cb3_toks++] = (int32_t)bonus;
    if (n_cb3_toks > 0u) {
        ok = ds4_gpu_tensor_write(g->mtp_tok_ids, 0, cb3_toks, (uint64_t)n_cb3_toks * sizeof(int32_t)) != 0;
    }
    if (ok && next_depth >= 1 && g->held_tok_ids) {
        const int32_t b0 = (int32_t)bonus;
        ok = ds4_gpu_tensor_write(g->held_tok_ids, 0, &b0, sizeof(b0)) != 0;
    }
    if (ok && next_depth >= 1 && next_gpu_stop) {
        ok = ds4_gpu_tensor_write(g->mtp_stop, 0, &init_stop, sizeof(init_stop)) != 0;
    }
    if (ok) ok = ds4_gpu_begin_commands() != 0;
    if (ok) ok = ds4_gpu_tensor_copy(g->mtp_last, 0, g->xn, (uint64_t)(n - 1) * E * sizeof(float),
                                     (uint64_t)E * sizeof(float)) != 0;
    if (ok && (uint32_t)n < T) ok = m5_spec_restore_snap(g, (uint32_t)(n - 1));
    if (ok && n >= 2) ok = m5_mtp_prime_gpu(g, m, w, pos, g->mtp_tok_ids, g->xn, (uint32_t)(n - 1));
    if (ok && next_depth >= 1) {
        ds4_gpu_tensor *next_stop_flag = next_gpu_stop
            ? ds4_gpu_tensor_view(g->mtp_stop, sizeof(float), sizeof(uint32_t))
            : NULL;
        if (next_gpu_stop && !next_stop_flag) ok = false;
        for (int i = 0; ok && i < next_depth; i++) {
            ds4_gpu_tensor *tview = i == 0
                ? ds4_gpu_tensor_view(g->mtp_tok_ids, (uint64_t)bonus_slot * sizeof(int32_t), sizeof(int32_t))
                : ds4_gpu_tensor_view(g->mtp_draft_ids, (uint64_t)(i - 1) * sizeof(int32_t), sizeof(int32_t));
            ds4_gpu_tensor *dview = ds4_gpu_tensor_view(g->mtp_draft_ids, (uint64_t)i * sizeof(int32_t), sizeof(int32_t));
            ds4_gpu_tensor *pview = next_use_conf
                ? ds4_gpu_tensor_view(g->mtp_probs, (uint64_t)i * sizeof(float), sizeof(float))
                : NULL;
            const ds4_gpu_tensor *hin = i == 0 ? g->mtp_last : g->mtp_h;
            const ds4_gpu_tensor *gate_stop = next_gpu_stop && i > 0 ? next_stop_flag : NULL;
            ok = tview && dview && (!next_use_conf || pview) &&
                 m5_mtp_step_gpu(g, m, w, next_pos - 1u + (uint32_t)i, tview, hin, dview, pview,
                                 sub_head, q4_head, next_use_conf, next_gpu_stop, conf_tau, keep_tau, gate_stop);
            ds4_gpu_tensor_free(tview);
            ds4_gpu_tensor_free(dview);
            ds4_gpu_tensor_free(pview);
        }
        ds4_gpu_tensor_free(next_stop_flag);
    }
    const bool async_cb3 = getenv("DS4_M5_SYNC_CB3") == NULL && getenv("M5_SPEC_LOG") == NULL;
    const bool want_held = ok && !e->tp.active && async_cb3 && next_depth >= 1 &&
                           m5_held_wanted(s, next_pos, 1u + (uint32_t)next_depth);
    if (ds4_gpu_commands_active()) {
        if (ok && want_held) {
            if (ds4_gpu_flush_commands() == 0) ok = false;
            else g->keep_pending = true;
        } else if (ok && async_cb3) {
            if (ds4_gpu_end_commands_overlapped() == 0) ok = false;
            else g->keep_pending = true;
        } else {
            if (ds4_gpu_end_commands() == 0) ok = false;
        }
    }
    if (ok && !sampled) {
        const uint64_t log_off = (uint64_t)(n - 1) * V * sizeof(float);
        const uint64_t log_bytes = (uint64_t)V * sizeof(float);
        const int r_ok = g->keep_pending
            ? ds4_gpu_m5_read_synced_tensor_unwaited(g->logits, log_off, s->logits, log_bytes)
            : ds4_gpu_tensor_read(g->logits, log_off, s->logits, log_bytes);
        if (r_ok == 0) ok = false;
    }
    if (!ok) {
        ds4_spec_held_drop(&s->spec_held);
        g->keep_pending = false;
        g->predraft_valid = false;
        if (ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
        (void)ds4_gpu_wait_committed();
        g->pos = pos;
        if (errlen) snprintf(err, errlen, "mistral5 mtp: rollback/prime failed");
        s->checkpoint_valid = false;
        return -1;
    }
    g->pos = next_pos;
    g->mtp_primed_pos = next_pos - 1u;
    g->last_spec_pos0 = pos;
    g->last_spec_snap_count = T - 1u;
    g->mtp_last_valid = true;
    if (next_depth >= 1) {
        g->predraft_valid = true;
        g->predraft_token = bonus;
        g->predraft_pos = next_pos;
        g->predraft_depth = (uint32_t)next_depth;
        g->predraft_conf_tau = conf_tau;
        g->predraft_keep_tau = keep_tau;
        g->predraft_sub_head = sub_head;
        g->predraft_q4_head = q4_head;
        g->predraft_use_conf = next_use_conf;
        g->predraft_gpu_stop = next_gpu_stop;
    } else {
        g->predraft_valid = false;
    }
    g->draft_cycles++;
    g->draft_proposed += (uint64_t)nd;
    if (want_held) {
        m5_held_encode_next(s, next_pos, 1u + (uint32_t)next_depth, bonus);
        if (!s->spec_held.cb && ds4_gpu_commands_active()) {
            if (ds4_gpu_end_commands_overlapped() == 0) (void)ds4_gpu_end_commands();
        }
    }
    for (int i = 0; i < n; i++) {
        const int at = i == 0 ? first_token : drafts[i - 1];
        accepted[i] = at;
        token_vec_push(&s->checkpoint, at);
    }
    s->checkpoint_valid = true;
    s->logits_behind = false;
    s->mtp_draft_valid = false;
    ds4_session_discard_deferred_logits(s);
    if (!sampled && bonus >= 0 && (uint32_t)bonus < V) {
        s->batch_argmax_valid = true;
        s->batch_argmax_token = bonus;
    }
    if (replacement >= 0) ds4_spec_hold_next(s, replacement);
    if (getenv("M5_SPEC_LOG")) {
        const double t_end = now_sec();
        fprintf(stderr, "ds4: m5 spec pos=%u drafted=%d accepted=%d draft=%.2f verify=%.2f judge=%.2f rb=%.2f total=%.2f ms\n",
                pos, nd, n, 1e3 * (t_draft - t0), 1e3 * (t_verify - t_draft),
                1e3 * (t_judge - t_verify), 1e3 * (t_end - t_judge), 1e3 * (t_end - t0));
    }
    return n;
}

static int m5_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    g_m5_ssd_streaming = e->ssd_streaming;
    g_m5_ssd_prefill_headroom_bytes = e->ssd_streaming_prefill_headroom_bytes;
    if (getenv("M5_STAGE_DEBUG"))
        fprintf(stderr, "m5: streaming %d headroom %llu cache_bytes %llu cache_experts %u\n",
                (int)e->ssd_streaming, (unsigned long long)e->ssd_streaming_prefill_headroom_bytes,
                (unsigned long long)e->ssd_streaming_cache_bytes, e->ssd_streaming_cache_experts);
    g_m5_decode_static_map_ready = false;
    g_m5_prefill_stage_active = false;
    if (e->backend != DS4_BACKEND_METAL || ctx_size <= 0) {
        fprintf(stderr, "ds4: Mistral 5 sessions require Metal\n");
        free(s);
        return 1;
    }
    uint32_t layer_start = 0u, layer_end = 0u;
    char why[160] = {0};
    if (!ds4_engine_layer_slice(e, mistral5_main_blocks(), &layer_start, &layer_end, why, sizeof(why))) {
        fprintf(stderr, "ds4: Mistral 5 slice failed: %s\n", why[0] ? why : "invalid layer slice");
        free(s);
        return 1;
    }
    uint32_t chunk = e->prefill_chunk;
    const char *chunk_env = getenv("DS4_MISTRAL5_PREFILL_CHUNK");
    const uint32_t default_chunk = g_m5_ssd_streaming ? 2048u : 4096u;
    if (chunk_env && chunk_env[0]) chunk = (uint32_t)strtoul(chunk_env, NULL, 10);
    if (chunk == 0u) chunk = default_chunk;
    if (chunk > (uint32_t)ctx_size) chunk = (uint32_t)ctx_size;
    ds4_mistral5_gpu_graph *g = xcalloc(1, sizeof(*g));
    if (!m5_graph_alloc(g, e, (uint32_t)ctx_size, chunk, layer_start, layer_end)) {
        m5_graph_free(g);
        free(g);
        free(s);
        return 1;
    }
    m5_graph_reset(g);
    s->m5_graph = g;
    g->mtp_enabled = e->glm_mtp && g_m5_mtp_layers != 0u && g->has_mtp_layer;
    if (g->mtp_enabled && !g_m5_ssd_streaming && e->weights.output && !m5_draft_head_sub(g, e))
        (void)m5_draft_head_q4(g, e);
    s->m5_graph_ready = true;
    s->prefill_cap = g->cap_tokens;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->logits[0]));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static void m5_family_release(ds4_session *s) {
    if (!s) return;
    ds4_spec_held_free(&s->spec_held);
    if (!s->m5_graph) return;
    if (s->m5_graph->ws && s->m5_graph->ws->active_owner == s)
        s->m5_graph->ws->active_owner = NULL;
    m5_graph_free(s->m5_graph);
    free(s->m5_graph);
    s->m5_graph = NULL;
    s->m5_graph_ready = false;
}

static uint64_t m5_payload_layers_bytes_range(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    const uint32_t trunk = mistral5_main_blocks();
    if (trunk == 0u || layer_start >= trunk) return 0;
    if (layer_end >= trunk) layer_end = trunk - 1u;
    if (layer_start > layer_end) return 0;
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (mistral5_mixer_kind(il) == 1u) {
            total += (uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float);
            total += (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float);
        } else {
            total += 2ull * rows * kv_dim * 2u;
            total += (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
        }
    }
    return total;
}

#define M5_SESSION_PAYLOAD_TAG 0x4d353502u
#define M5_MTP_TRAILER_MAGIC   0x4d354d54u
#define M5_SEAT_GUARD 0x4d355354u

static uint64_t m5_payload_mtp_bytes(uint32_t rows) {
    if (g_m5_mtp_layers == 0u) return 0u;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t per_row = 2ull * kv_dim * 2u +
                             (uint64_t)DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    return 3ull * sizeof(uint32_t) +
           (uint64_t)DS4_N_EMBD * sizeof(float) +
           (uint64_t)rows * per_row;
}

static uint64_t m5_payload_state_bytes(uint32_t rows) {
    return m5_payload_layers_bytes_range(0u, mistral5_main_blocks() - 1u, rows);
}

static uint64_t m5_session_payload_bytes_impl(ds4_session *s) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g) return 0;
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    return (uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) +
           (uint64_t)rows * sizeof(uint32_t) + (uint64_t)DS4_N_VOCAB * sizeof(float) +
           m5_payload_state_bytes(rows) + m5_payload_mtp_bytes(rows);
}

#define M5_RANK_STATE_U32 3u

typedef struct {
    uint32_t h0, nh;
    const uint8_t *at;
} m5_gdp_part;

static uint32_t m5_rank_state_u32(const uint8_t *blob, uint32_t i) {
    uint32_t v = 0;
    memcpy(&v, blob + (size_t)i * sizeof(v), sizeof(v));
    return v;
}

static uint64_t m5_rank_gdp_state_bytes(const ds4_mistral5_gpu_graph *g, uint32_t nh) {
    const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
    const uint64_t qh = (uint64_t)g_m5_qk_dim * hist;
    const uint64_t kh = (uint64_t)g_m5_qk_dim * g_m5_householder * hist;
    const uint64_t vh = (uint64_t)g_m5_v_dim * g_m5_householder * hist;
    const uint64_t sh = (uint64_t)g_m5_v_dim * g_m5_qk_dim * sizeof(float);
    uint64_t total = (uint64_t)M5_RANK_STATE_U32 * sizeof(uint32_t);
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++) {
        if (mistral5_mixer_kind(il) == 1u) total += (uint64_t)nh * (qh + kh + vh + sh);
    }
    return total;
}

static int m5_peer_gdp_parts(const ds4_session *s, const ds4_mistral5_gpu_graph *g, uint32_t rows,
                             m5_gdp_part *parts, uint32_t *n_parts, char *err, size_t errlen) {
    *n_parts = 0u;
    for (uint32_t r = 1u; r < g->tp_world; r++) {
        const uint8_t *blob = s->tp_peer_state[r];
        const uint64_t bytes = s->tp_peer_state_bytes[r];
        if (!blob || bytes < (uint64_t)M5_RANK_STATE_U32 * sizeof(uint32_t)) {
            payload_set_err(err, errlen, "a tensor worker did not send its Mistral 5 GDP state");
            return 1;
        }
        const uint32_t h0 = m5_rank_state_u32(blob, 0u);
        const uint32_t nh = m5_rank_state_u32(blob, 1u);
        const uint32_t peer_rows = m5_rank_state_u32(blob, 2u);
        if (peer_rows != rows || nh == 0u || h0 >= g_m5_v_heads || nh > g_m5_v_heads - h0 ||
            bytes != m5_rank_gdp_state_bytes(g, nh)) {
            payload_set_err(err, errlen, "a tensor worker's Mistral 5 GDP state does not match");
            return 1;
        }
        parts[(*n_parts)++] = (m5_gdp_part){ h0, nh, blob + (uint64_t)M5_RANK_STATE_U32 * sizeof(uint32_t) };
    }
    return 0;
}

static int m5_payload_write_layers(FILE *fp, const ds4_session *s, ds4_mistral5_gpu_graph *g,
                                   uint32_t ls, uint32_t le, uint32_t rows,
                                   char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
    const uint64_t qh = (uint64_t)g_m5_qk_dim * hist;
    const uint64_t kh = (uint64_t)g_m5_qk_dim * g_m5_householder * hist;
    const uint64_t vh = (uint64_t)g_m5_v_dim * g_m5_householder * hist;
    const uint64_t sh = (uint64_t)g_m5_v_dim * g_m5_qk_dim * sizeof(float);
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const bool split_gdp = g->tp_world >= 2u && g->tp_gdp;
    m5_gdp_part parts[8];
    uint32_t n_parts = 0u;
    if (split_gdp) {
        rc = m5_peer_gdp_parts(s, g, rows, parts, &n_parts, err, errlen);
    }
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        if (mistral5_mixer_kind(il) == 1u) {
            if (!split_gdp) {
                rc = payload_write_tensor_span(fp, g->conv_state[il], 0,
                        (uint64_t)g_m5_v_heads * (qh + kh + vh), buf, DS4_SESSION_IO_CHUNK, err, errlen);
                if (rc == 0)
                    rc = payload_write_tensor_span(fp, g->ssm_state[il], 0,
                        (uint64_t)g_m5_v_heads * sh, buf, DS4_SESSION_IO_CHUNK, err, errlen);
            } else {
                const uint64_t slab_w[4] = { qh, kh, vh, sh };
                const uint64_t my_nh = g->tp_gdp_nh;
                const uint64_t my_off[4] = { 0u, my_nh * qh, my_nh * (qh + kh), 0u };
                for (int sl = 0; rc == 0 && sl < 4; sl++) {
                    ds4_gpu_tensor *t = sl < 3 ? g->conv_state[il] : g->ssm_state[il];
                    for (uint32_t h = 0u; rc == 0 && h < g_m5_v_heads; h++) {
                        if (h >= g->tp_gdp_h0 && h - g->tp_gdp_h0 < g->tp_gdp_nh) {
                            rc = payload_write_tensor_span(fp, t, my_off[sl] + (uint64_t)(h - g->tp_gdp_h0) * slab_w[sl],
                                                           slab_w[sl], buf, DS4_SESSION_IO_CHUNK, err, errlen);
                            continue;
                        }
                        uint32_t p = 0u;
                        while (p < n_parts && (h < parts[p].h0 || h - parts[p].h0 >= parts[p].nh)) p++;
                        if (p == n_parts) {
                            payload_set_err(err, errlen, "no rank holds one of Mistral 5's GDP heads");
                            rc = 1;
                            break;
                        }
                        const uint64_t p_nh = parts[p].nh;
                        const uint64_t p_off[4] = { 0u, p_nh * qh, p_nh * (qh + kh), p_nh * (qh + kh + vh) };
                        rc = payload_write_bytes(fp, parts[p].at + p_off[sl] + (uint64_t)(h - parts[p].h0) * slab_w[sl],
                                                 slab_w[sl], err, errlen);
                    }
                }
                for (uint32_t p = 0u; p < n_parts; p++)
                    parts[p].at += (uint64_t)parts[p].nh * (qh + kh + vh + sh);
            }
        } else {
            rc = payload_write_tensor_span(fp, g->k_cache[il], 0, (uint64_t)rows * kv_dim * 2u,
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0)
                rc = payload_write_tensor_span(fp, g->v_cache[il], 0, (uint64_t)rows * kv_dim * 2u,
                                               buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0)
                rc = payload_write_tensor_span(fp, g->ik_cache[il], 0,
                    (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float),
                    buf, DS4_SESSION_IO_CHUNK, err, errlen);
        }
    }
    free(buf);
    return rc;
}

static int m5_payload_read_layers(FILE *fp, ds4_mistral5_gpu_graph *g, uint32_t ls, uint32_t le,
                                  uint32_t rows, uint64_t *remaining, char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
    const uint64_t qh = (uint64_t)g_m5_qk_dim * hist;
    const uint64_t kh = (uint64_t)g_m5_qk_dim * g_m5_householder * hist;
    const uint64_t vh = (uint64_t)g_m5_v_dim * g_m5_householder * hist;
    const uint64_t sh = (uint64_t)g_m5_v_dim * g_m5_qk_dim * sizeof(float);
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const bool split_gdp = g->tp_world >= 2u && g->tp_gdp;
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        if (mistral5_mixer_kind(il) == 1u) {
            if (!split_gdp) {
                rc = payload_read_tensor_span(fp, g->conv_state[il], 0,
                        (uint64_t)g_m5_v_heads * (qh + kh + vh), buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
                if (rc == 0)
                    rc = payload_read_tensor_span(fp, g->ssm_state[il], 0,
                        (uint64_t)g_m5_v_heads * sh, buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            } else {
                const uint64_t slab_w[4] = { qh, kh, vh, sh };
                const uint64_t my_nh = g->tp_gdp_nh;
                const uint64_t my_off[4] = { 0u, my_nh * qh, my_nh * (qh + kh), 0u };
                for (int sl = 0; rc == 0 && sl < 4; sl++) {
                    ds4_gpu_tensor *t = sl < 3 ? g->conv_state[il] : g->ssm_state[il];
                    for (uint32_t h = 0u; rc == 0 && h < g_m5_v_heads; h++) {
                        if (h >= g->tp_gdp_h0 && h - g->tp_gdp_h0 < g->tp_gdp_nh) {
                            rc = payload_read_tensor_span(fp, t, my_off[sl] + (uint64_t)(h - g->tp_gdp_h0) * slab_w[sl],
                                                          slab_w[sl], buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
                        } else {
                            rc = payload_skip_bytes(fp, slab_w[sl], buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
                        }
                    }
                }
            }
        } else {
            rc = payload_read_tensor_span(fp, g->k_cache[il], 0, (uint64_t)rows * kv_dim * 2u,
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0)
                rc = payload_read_tensor_span(fp, g->v_cache[il], 0, (uint64_t)rows * kv_dim * 2u,
                                              buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0)
                rc = payload_read_tensor_span(fp, g->ik_cache[il], 0,
                    (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float),
                    buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        }
    }
    free(buf);
    return rc;
}

static int m5_payload_write_zeroes(FILE *fp, uint64_t bytes, uint8_t *buf, size_t chunk,
                                   char *err, size_t errlen) {
    memset(buf, 0, chunk);
    while (bytes > 0u) {
        const size_t n = bytes > chunk ? chunk : (size_t)bytes;
        if (payload_write_bytes(fp, buf, n, err, errlen) != 0) return 1;
        bytes -= n;
    }
    return 0;
}

static int m5_payload_write_mtp(FILE *fp, ds4_mistral5_gpu_graph *g, uint32_t rows,
                                char *err, size_t errlen) {
    if (g_m5_mtp_layers == 0u) return 0;
    const uint32_t il = mistral5_main_blocks();
    const bool valid = g->has_mtp_layer && g->mtp_last != NULL &&
                       g->k_cache[il] != NULL && g->v_cache[il] != NULL && g->ik_cache[il] != NULL &&
                       g->mtp_last_valid && rows > 0u && g->mtp_primed_pos <= rows;
    const uint32_t hdr[3] = {
        M5_MTP_TRAILER_MAGIC,
        valid ? 1u : 0u,
        valid ? g->mtp_primed_pos : (rows == 0u ? 0u : UINT32_MAX),
    };
    for (uint32_t i = 0u; i < 3u; i++)
        if (payload_write_u32(fp, hdr[i], err, errlen) != 0) return 1;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    const uint64_t kv_bytes = (uint64_t)rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t ik_bytes = (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    const uint64_t last_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
    int rc = 0;
    if (!valid) {
        rc = m5_payload_write_zeroes(fp, last_bytes + 2ull * kv_bytes + ik_bytes,
                                     buf, DS4_SESSION_IO_CHUNK, err, errlen);
    } else {
        rc = payload_write_tensor_span(fp, g->mtp_last, 0, last_bytes,
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_write_tensor_span(fp, g->k_cache[il], 0, kv_bytes,
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_write_tensor_span(fp, g->v_cache[il], 0, kv_bytes,
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_write_tensor_span(fp, g->ik_cache[il], 0, ik_bytes,
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    free(buf);
    return rc;
}

static int m5_payload_read_mtp(FILE *fp, ds4_mistral5_gpu_graph *g, uint32_t rows,
                               uint64_t *remaining, char *err, size_t errlen) {
    if (g_m5_mtp_layers == 0u) return 0;
    uint32_t magic = 0u, valid = 0u, primed_pos = UINT32_MAX;
    if (payload_read_u32(fp, &magic, remaining, err, errlen) != 0 ||
        payload_read_u32(fp, &valid, remaining, err, errlen) != 0 ||
        payload_read_u32(fp, &primed_pos, remaining, err, errlen) != 0)
        return 1;
    if (magic != M5_MTP_TRAILER_MAGIC || valid > 1u || (valid == 1u && (rows == 0u || primed_pos > rows))) {
        payload_set_err(err, errlen, "checkpoint has an invalid mistral5 MTP trailer");
        return 1;
    }
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    const uint32_t il = mistral5_main_blocks();
    const uint64_t kv_bytes = (uint64_t)rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t ik_bytes = (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    const uint64_t last_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
    const bool load_here = valid == 1u && g->has_mtp_layer && g->mtp_last != NULL &&
                           g->k_cache[il] != NULL && g->v_cache[il] != NULL && g->ik_cache[il] != NULL;
    int rc = 0;
    if (!load_here) {
        rc = payload_skip_bytes(fp, last_bytes + 2ull * kv_bytes + ik_bytes,
                                buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        g->mtp_last_valid = false;
        g->mtp_primed_pos = rows == 0u ? 0u : UINT32_MAX;
    } else {
        rc = payload_read_tensor_span(fp, g->mtp_last, 0, last_bytes,
                                      buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_read_tensor_span(fp, g->k_cache[il], 0, kv_bytes,
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_read_tensor_span(fp, g->v_cache[il], 0, kv_bytes,
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0 && rows > 0u)
            rc = payload_read_tensor_span(fp, g->ik_cache[il], 0, ik_bytes,
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0) {
            g->mtp_last_valid = true;
            g->mtp_primed_pos = primed_pos;
        }
    }
    free(buf);
    return rc;
}

static int m5_family_tp_local_state(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !g->tp_gdp || g->tp_world < 2u) return 0;
    if (!s->m5_graph_ready || g->pos == 0u) {
        payload_set_err(err, errlen, "this Mistral 5 rank holds no GDP state to send");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g) || ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Mistral 5 GDP state");
        return 1;
    }
    const uint32_t hdr[M5_RANK_STATE_U32] = { g->tp_gdp_h0, g->tp_gdp_nh, g->pos };
    for (uint32_t i = 0u; i < M5_RANK_STATE_U32; i++)
        if (payload_write_u32(fp, hdr[i], err, errlen) != 0) return 1;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
    const uint64_t qh = (uint64_t)g_m5_qk_dim * hist;
    const uint64_t kh = (uint64_t)g_m5_qk_dim * g_m5_householder * hist;
    const uint64_t vh = (uint64_t)g_m5_v_dim * g_m5_householder * hist;
    const uint64_t sh = (uint64_t)g_m5_v_dim * g_m5_qk_dim * sizeof(float);
    for (uint32_t il = g->layer_start; rc == 0 && il <= g->layer_end; il++) {
        if (mistral5_mixer_kind(il) != 1u) continue;
        rc = payload_write_tensor_span(fp, g->conv_state[il], 0,
                                       (uint64_t)g->tp_gdp_nh * (qh + kh + vh),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0)
            rc = payload_write_tensor_span(fp, g->ssm_state[il], 0,
                                           (uint64_t)g->tp_gdp_nh * sh,
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    free(buf);
    return rc;
}

static bool m5_family_tp_state_split(const ds4_session *s) {
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    return g && (g->tp_bound_world ? g->tp_bound_gdp : (g->tp_world >= 2u && g->tp_gdp));
}

static int m5_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    if (!s->m5_graph_ready || !s->m5_graph) {
        payload_set_err(err, errlen, "mistral5 graph is not ready for a snapshot");
        return 1;
    }
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (g->pos != (uint32_t)s->checkpoint.len) {
        payload_set_err(err, errlen, "mistral5 snapshot requires sync or eval");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g) || ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before mistral5 snapshot");
        return 1;
    }
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, (uint32_t)s->ctx_size,
        s->prefill_cap, g->ctx_cap, g->ctx_cap, DS4_N_EMBD, rows, DS4_N_LAYER,
        DS4_N_HEAD_DIM, DS4_N_INDEXER_HEAD_DIM, DS4_N_VOCAB, M5_SESSION_PAYLOAD_TAG,
    };
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, header[i], err, errlen) != 0) return 1;
    for (int i = 0; i < s->checkpoint.len; i++)
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen) != 0) return 1;
    if (ds4_session_payload_write_logits(s, fp, err, errlen) != 0) return 1;
    if (m5_payload_write_layers(fp, s, g, 0u, mistral5_main_blocks() - 1u, rows, err, errlen) != 0)
        return 1;
    return m5_payload_write_mtp(fp, g, rows, err, errlen);
}

static int m5_session_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                   char *err, size_t errlen) {
    if (!s->m5_graph_ready || !s->m5_graph) {
        payload_set_err(err, errlen, "mistral5 graph is not ready for restore");
        return 1;
    }
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    const uint32_t rows = h[7];
    if (h[12] != M5_SESSION_PAYLOAD_TAG || h[6] != DS4_N_EMBD || h[8] != DS4_N_LAYER ||
        h[9] != DS4_N_HEAD_DIM || h[10] != DS4_N_INDEXER_HEAD_DIM || h[11] != DS4_N_VOCAB) {
        payload_set_err(err, errlen, "checkpoint was written by a different model family or shape");
        return 1;
    }
    if (rows > g->ctx_cap || rows > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "checkpoint is longer than this session's context");
        return 1;
    }
    const uint64_t expect = (uint64_t)rows * 4u + (uint64_t)DS4_N_VOCAB * 4u +
                            m5_payload_state_bytes(rows);
    const uint64_t mtp_bytes = m5_payload_mtp_bytes(rows);
    const bool has_mtp_trailer = mtp_bytes != 0u && remaining == expect + mtp_bytes;
    if (remaining != expect && !has_mtp_trailer) {
        payload_set_err(err, errlen, "checkpoint has an invalid mistral5 payload size");
        return 1;
    }
    token_vec new_checkpoint;
    memset(&new_checkpoint, 0, sizeof(new_checkpoint));
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok = 0;
        if (payload_read_u32(fp, &tok, &remaining, err, errlen) != 0) {
            token_vec_free(&new_checkpoint);
            return 1;
        }
        if (tok >= DS4_N_VOCAB) {
            token_vec_free(&new_checkpoint);
            payload_set_err(err, errlen, "checkpoint token id is outside the vocabulary");
            return 1;
        }
        token_vec_push(&new_checkpoint, (int)tok);
    }
    if (ds4_session_payload_read_logits(s, fp, &remaining, err, errlen) != 0) {
        token_vec_free(&new_checkpoint);
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g) || ds4_gpu_synchronize() == 0) {
        token_vec_free(&new_checkpoint);
        payload_set_err(err, errlen, "failed to synchronize accelerator before mistral5 restore");
        return 1;
    }
    m5_graph_reset(g);
    int rc = m5_payload_read_layers(fp, g, 0u, mistral5_main_blocks() - 1u, rows, &remaining, err, errlen);
    if (rc == 0) {
        if (has_mtp_trailer) {
            rc = m5_payload_read_mtp(fp, g, rows, &remaining, err, errlen);
        } else {
            g->mtp_last_valid = false;
            g->mtp_primed_pos = rows == 0u ? 0u : UINT32_MAX;
        }
    }
    if (rc == 0 && remaining != 0u) {
        payload_set_err(err, errlen, "checkpoint has trailing mistral5 payload bytes");
        rc = 1;
    }
    if (rc != 0) {
        token_vec_free(&new_checkpoint);
        m5_graph_reset(g);
        s->checkpoint_valid = false;
        return 1;
    }
    g->pos = rows;
    token_vec_free(&s->checkpoint);
    s->checkpoint = new_checkpoint;
    s->checkpoint_valid = true;
    s->logits_behind = false;
    s->mtp_draft_valid = false;
    ds4_session_discard_deferred_logits(s);
    s->batch_argmax_valid = false;
    return 0;
}

static void m5_family_draft_counts(const ds4_session *s, uint64_t *cycles, uint64_t *proposed) {
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (cycles) *cycles = g ? g->draft_cycles : 0u;
    if (proposed) *proposed = g ? g->draft_proposed : 0u;
}

static bool m5_family_rewind_state(ds4_session *s, int pos) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || g->layer_start != 0u || pos < 0 || pos > s->checkpoint.len) return false;
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) return false;
    s->batch_argmax_valid = false;
    memset(g->adapt_hist, 0, sizeof(g->adapt_hist));
    g->adapt_at = 0u;
    g->last_adapt_depth = 0u;
    const token_vec *cp = &s->checkpoint;
    const int keep = cp->len;
    if (pos == 0) {
        m5_graph_reset(g);
        ds4_session_discard_deferred_logits(s);
        return true;
    }
    if ((uint32_t)pos == g->pos && keep >= pos) return true;
    const bool have_head = g->tp_world < 2u || g->tp_rank == 0u ||
                           (!g->tp_vocab_slice && ds4_env_flag("DS4_TP_WORKER_HEAD", false));
    if ((g->tp_world < 2u || g->tp_opt) && pos > (int)g->last_spec_pos0 && pos < (int)g->pos) {
        const uint32_t snap_idx = (uint32_t)(pos - (int)g->last_spec_pos0 - 1);
        if (snap_idx < g->last_spec_snap_count) {
            bool ok = ds4_gpu_begin_commands() != 0;
            if (ok) ok = m5_spec_restore_snap(g, snap_idx);
            if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
            if (ok && have_head)
                ok = ds4_gpu_tensor_read(g->logits, (uint64_t)snap_idx * DS4_N_VOCAB * sizeof(float),
                                         s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
            if (ok) {
                g->pos = (uint32_t)pos;
                g->mtp_last_valid = false;
                g->mtp_primed_pos = UINT32_MAX;
                g->last_spec_snap_count = 0u;
                if (!have_head) s->logits_behind = true;
                ds4_session_discard_deferred_logits(s);
                return true;
            }
        }
    }
    m5_graph_reset(g);
    for (int i = 0; i < pos; ) {
        uint32_t n = (uint32_t)(pos - i);
        if (n > g->cap_tokens) n = g->cap_tokens;
        float *want_logits = (have_head && i + (int)n == pos) ? s->logits : NULL;
        if (!m5_forward_tokens(g, &s->engine->model, &s->engine->weights, &cp->v[i], n,
                               want_logits,
                               i + (int)n < pos ? cp->v[i + (int)n] : -1)) {
            m5_graph_reset(g);
            return false;
        }
        i += (int)n;
    }
    if (!have_head) s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    return true;
}

static int m5_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    (void)probe_mtp;
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!s->m5_graph_ready || !g) {
        if (errlen) snprintf(err, errlen, "mistral5 graph is not initialized");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 decode flush failed");
        s->checkpoint_valid = false;
        return 1;
    }
    if (g->pos >= g->ctx_cap) {
        if (errlen) snprintf(err, errlen, "context is full");
        return 1;
    }
    int top_tok = -1;
    if (!m5_forward_tokens_ex(g, &s->engine->model, &s->engine->weights, &token, 1u, s->logits, &top_tok, -1)) {
        if (errlen) snprintf(err, errlen, "mistral5 decode failed");
        s->checkpoint_valid = false;
        return 1;
    }
    token_vec_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    s->logits_behind = (g->tp_world >= 2u && g->tp_rank != 0u && !g->tp_vocab_slice &&
                        !ds4_engine_tp_head_read(s->engine));
    s->mtp_draft_valid = false;
    if (!g->tp_vocab_slice) ds4_session_discard_deferred_logits(s);
    if (top_tok >= 0 && (uint32_t)top_tok < DS4_N_VOCAB) {
        s->batch_argmax_valid = true;
        s->batch_argmax_token = top_tok;
    }
    return 0;
}

static int mistral5_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                       const uint8_t *in, char *err, size_t errlen);

static int m5_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!s->m5_graph_ready || !g) {
        if (errlen) snprintf(err, errlen, "mistral5 graph is not initialized");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 prefill flush failed");
        s->checkpoint_valid = false;
        return 1;
    }
    int start = 0;
    if (s->checkpoint_valid && g->pos == (uint32_t)s->checkpoint.len &&
        prompt->len >= s->checkpoint.len && ds4_tokens_starts_with(prompt, &s->checkpoint) &&
        !(s->logits_behind && prompt->len == s->checkpoint.len)) {
        start = s->checkpoint.len;
    } else {
        m5_graph_reset(g);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        s->logits_behind = false;
        ds4_session_discard_deferred_logits(s);
    }
    s->sync_start = start;
    for (int i = start; i < prompt->len; ) {
        uint32_t n = (uint32_t)(prompt->len - i);
        if (n > g->cap_tokens) n = g->cap_tokens;
        for (uint32_t k = 0; k < n; k++) {
            const int tok = prompt->v[i + (int)k];
            if (tok < 0 || tok >= (int)DS4_N_VOCAB) {
                snprintf(err, errlen, "token id %d at position %d is outside the vocabulary", tok, i);
                return 1;
            }
        }
        const bool is_last = i + (int)n == prompt->len;
        int top_tok = -1;
        ds4_helper_carried carried;
        bool ok = false;
        if (ds4_session_helper_take_carried(s, (uint32_t)i, n, g->layer_start, g->layer_end, false, &carried)) {
            if (mistral5_stage_import_lower(s, carried.first, (uint32_t)i, n, carried.lower, err, errlen) != 0) {
                s->checkpoint_valid = false;
                return 1;
            }
            ok = m5_forward_slice_ex(g, &s->engine->model, &s->engine->weights, &prompt->v[i], n,
                                     carried.first, g->layer_end, carried.rows, NULL,
                                     is_last ? s->logits : NULL, is_last ? &top_tok : NULL,
                                     !is_last ? prompt->v[i + (int)n] : -1, true, false, 0u, false);
        } else {
            ok = m5_forward_tokens_ex(g, &s->engine->model, &s->engine->weights, &prompt->v[i], n,
                                      is_last ? s->logits : NULL, is_last ? &top_tok : NULL,
                                      !is_last ? prompt->v[i + (int)n] : -1);
        }
        if (!ok) {
            snprintf(err, errlen, "mistral5 prefill failed");
            s->checkpoint_valid = false;
            return 1;
        }
        if (is_last && top_tok >= 0 && (uint32_t)top_tok < DS4_N_VOCAB) {
            s->batch_argmax_valid = true;
            s->batch_argmax_token = top_tok;
        }
        for (uint32_t k = 0; k < n; k++) token_vec_push(&s->checkpoint, prompt->v[i + (int)k]);
        i += (int)n;
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
    }
    s->checkpoint_valid = true;
    s->logits_behind = (g->tp_world >= 2u && g->tp_rank != 0u && !g->tp_vocab_slice &&
                        !ds4_engine_tp_head_read(s->engine));
    s->mtp_draft_valid = false;
    if (prompt->len > start && !g->tp_vocab_slice) ds4_session_discard_deferred_logits(s);
    return 0;
}
#endif
#endif

void ds4_mistral5_set_vocab_slice(ds4_session *s, bool on) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (s && s->m5_graph) s->m5_graph->tp_vocab_slice = on;
#else
    (void)s; (void)on;
#endif
}

static int mistral5_family_draft_tokens(ds4_engine *e) {
    return e && e->glm_mtp && !e->ssd_streaming && DS4_N_NEXTN_PREDICT != 0 && e->backend != DS4_BACKEND_CPU ? 6 : 0;
}

static int mistral5_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_family_decode(s, token, probe_mtp, err, errlen);
#else
    (void)s; (void)token; (void)probe_mtp;
    snprintf(err, errlen, "mistral5: decode requires Metal");
    return 1;
#endif
}

static int mistral5_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_family_prefill(s, prompt, err, errlen);
#else
    (void)s; (void)prompt;
    snprintf(err, errlen, "mistral5: prefill requires Metal");
    return 1;
#endif
}

static void mistral5_release(ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    m5_family_release(s);
#else
    (void)s;
#endif
}

static int mistral5_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_family_session_create(out, s, e, ctx_size);
#else
    (void)out; (void)s; (void)e; (void)ctx_size;
    return 1;
#endif
}

#ifdef DS4_HAS_MISTRAL5_GPU
static uint32_t m5_imatrix_min_samples(const m5_imatrix_rec *r, const ds4_weights *w) {
    uint32_t mn = UINT32_MAX;
    const uint32_t main_blocks = g_m5_main_blocks ? g_m5_main_blocks : r->layers;
    for (uint32_t il = 0; il < main_blocks; il++) {
        if (!w->layer[il].m5_moe_experts_w1) continue;
        for (uint32_t e = 0; e < DS4_N_EXPERT; e++) {
            const uint32_t c = r->cnt1[(size_t)il * DS4_N_EXPERT + e];
            if (c < mn) mn = c;
        }
    }
    return mn == UINT32_MAX ? 0 : mn;
}

static bool m5_imatrix_write_dat(const char *path, const m5_imatrix_rec *r,
                                 const ds4_weights *w) {
    if (!path || !r || !w) return false;
    uint32_t entries = 0;
    for (uint32_t il = 0; il < r->layers; il++) {
        if (!w->layer[il].m5_moe_experts_w1) continue;
        entries++;
        if (w->layer[il].m5_moe_experts_w2) entries++;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: cannot write imatrix %s\n", path);
        return false;
    }
    bool ok = fwrite(&entries, 4, 1, fp) == 1;
    const uint32_t ne = DS4_N_EXPERT;
    for (uint32_t il = 0; ok && il < r->layers; il++) {
        if (!w->layer[il].m5_moe_experts_w1) continue;
        for (int kind = 0; ok && kind < 2; kind++) {
            if (kind == 1 && !w->layer[il].m5_moe_experts_w2) continue;
            char name[64];
            snprintf(name, sizeof(name), "blk.%u.moe_experts.%s.weight", il,
                     kind == 0 ? "w1" : "w2");
            const int32_t name_len = (int32_t)strlen(name);
            const uint32_t width = kind == 0 ? DS4_N_MOE_LATENT : DS4_N_FF_EXP;
            const int32_t value_count = (int32_t)(ne * width);
            const uint32_t *cnt = kind == 0 ? r->cnt1 : r->cnt2;
            int32_t calls = 0;
            for (uint32_t e = 0; e < ne; e++) calls += (int32_t)cnt[(size_t)il * ne + e];
            const float *values = (kind == 0 ? r->w1 : r->w2) + (size_t)il * ne * width;
            ok = fwrite(&name_len, 4, 1, fp) == 1 &&
                 fwrite(name, 1, (size_t)name_len, fp) == (size_t)name_len &&
                 fwrite(&calls, 4, 1, fp) == 1 &&
                 fwrite(&value_count, 4, 1, fp) == 1 &&
                 fwrite(values, 4, (size_t)value_count, fp) == (size_t)value_count;
        }
    }
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static int mistral5_collect_imatrix(ds4_engine *e, char *dataset, size_t dataset_len,
                                    const char *dataset_path, const char *output_path,
                                    int ctx_size, int max_prompts, int max_tokens,
                                    int min_expert_samples) {
    (void)dataset_path;
    if (!e || !dataset || ctx_size <= 0) return 1;
    ds4_mistral5_gpu_graph *g = xcalloc(1, sizeof(*g));
    if (!g) return 1;
    if (!m5_graph_alloc(g, e, (uint32_t)ctx_size, 1u, 0u, mistral5_main_blocks() - 1u)) {
        fprintf(stderr, "ds4: failed to allocate Mistral 5 imatrix graph\n");
        m5_graph_free(g);
        free(g);
        return 1;
    }
    const uint32_t layers = mistral5_total_blocks();
    const size_t ne = DS4_N_EXPERT, latent = DS4_N_MOE_LATENT, ff = DS4_N_FF_EXP;
    m5_imatrix_rec rec = {0};
    rec.layers = layers;
    rec.w1 = calloc((size_t)layers * ne * latent, sizeof(float));
    rec.w2 = calloc((size_t)layers * ne * ff, sizeof(float));
    rec.cnt1 = calloc((size_t)layers * ne, sizeof(uint32_t));
    rec.cnt2 = calloc((size_t)layers * ne, sizeof(uint32_t));
    if (!rec.w1 || !rec.w2 || !rec.cnt1 || !rec.cnt2) {
        fprintf(stderr, "ds4: failed to allocate Mistral 5 imatrix accumulators\n");
        free(rec.w1); free(rec.w2); free(rec.cnt1); free(rec.cnt2);
        m5_graph_free(g);
        free(g);
        return 1;
    }
    g_m5_imatrix = &rec;
    g->imatrix_active = true;
    bool ok = true;
    int prompts_done = 0, tokens_done = 0;
    bool sample_target_reached = false;
    char *cursor = dataset;
    const char *marker_lit = "===== DS4_IMATRIX_PROMPT";
    while (ok && *cursor) {
        char *start = cursor;
        char *marker = strstr(cursor, marker_lit);
        if (marker) {
            char *nl = strchr(marker, '\n');
            if (!nl) break;
            start = nl + 1;
        } else if (prompts_done != 0) {
            break;
        }
        char *next = strstr(start, marker_lit);
        char *end = next ? next : dataset + dataset_len;
        char *text = start;
        while (text < end && isspace((unsigned char)*text)) text++;
        char *trim_end = end;
        while (trim_end > text && isspace((unsigned char)trim_end[-1])) trim_end--;
        const char saved = *trim_end;
        *trim_end = '\0';
        if (*text) {
            ds4_tokens prompt = {0};
            ds4_tokenize_rendered_chat(e, text, &prompt);
            if (prompt.len > ctx_size) prompt.len = ctx_size;
            if (max_tokens > 0 && prompt.len > max_tokens - tokens_done)
                prompt.len = max_tokens - tokens_done;
            if (prompt.len > 0) {
                m5_graph_reset(g);
                if (!m5_ws_claim(g->ws, NULL)) ok = false;
                for (int pos = 0; ok && pos < (int)prompt.len; pos++)
                    ok = m5_forward_tokens(g, &e->model, &e->weights, &prompt.v[pos], 1u, NULL, -1);
                if (!ok) {
                    fprintf(stderr, "ds4: Mistral 5 imatrix failed at prompt %d\n", prompts_done + 1);
                } else {
                    prompts_done++;
                    tokens_done += (int)prompt.len;
                    sample_target_reached = min_expert_samples > 0 &&
                        m5_imatrix_min_samples(&rec, &e->weights) >= (uint32_t)min_expert_samples;
                    fprintf(stderr, "ds4: Mistral 5 imatrix prompts=%d tokens=%d routes=%llu\r",
                            prompts_done, tokens_done, (unsigned long long)rec.routes);
                    fflush(stderr);
                }
            }
            ds4_tokens_free(&prompt);
        }
        *trim_end = saved;
        if (sample_target_reached) break;
        if (!next) break;
        cursor = next;
        if (max_prompts > 0 && prompts_done >= max_prompts) break;
        if (max_tokens > 0 && tokens_done >= max_tokens) break;
    }
    fputc('\n', stderr);
    g->imatrix_active = false;
    g_m5_imatrix = NULL;
    if (tokens_done == 0) {
        fprintf(stderr, "ds4: imatrix dataset contains no usable tokens\n");
        ok = false;
    }
    uint32_t covered = 0, possible = 0;
    for (uint32_t il = 0; ok && il < g_m5_main_blocks; il++) {
        if (!e->weights.layer[il].m5_moe_experts_w1) continue;
        possible += (uint32_t)ne;
        for (uint32_t ex = 0; ex < ne; ex++)
            if (rec.cnt1[(size_t)il * ne + ex] != 0) covered++;
    }
    if (ok) {
        fprintf(stderr, "ds4: Mistral 5 imatrix expert coverage %u/%u (%.2f%%)\n",
                covered, possible, possible ? 100.0 * (double)covered / (double)possible : 0.0);
        if (min_expert_samples > 0 && !sample_target_reached) {
            fprintf(stderr, "ds4: Mistral 5 imatrix minimum expert sample target %d was not reached\n",
                    min_expert_samples);
            ok = false;
        }
    }
    if (ok && !output_path) {
        fprintf(stderr, "ds4: Mistral 5 imatrix has no output path\n");
        ok = false;
    }
    if (ok) ok = m5_imatrix_write_dat(output_path, &rec, &e->weights);
    if (ok)
        fprintf(stderr, "ds4: wrote Mistral 5 imatrix %s from %d prompts, %d tokens, %llu routes\n",
                output_path, prompts_done, tokens_done, (unsigned long long)rec.routes);
    free(rec.w1); free(rec.w2); free(rec.cnt1); free(rec.cnt2);
    m5_graph_free(g);
    free(g);
    return ok ? 0 : 1;
}

#else
static int mistral5_collect_imatrix(ds4_engine *e, char *dataset, size_t dataset_len,
                                    const char *dataset_path, const char *output_path,
                                    int ctx_size, int max_prompts, int max_tokens,
                                    int min_expert_samples) {
    (void)e; (void)dataset; (void)dataset_len; (void)dataset_path; (void)output_path;
    (void)ctx_size; (void)max_prompts; (void)max_tokens; (void)min_expert_samples;
    return 1;
}
#endif

#ifdef DS4_HAS_MISTRAL5_GPU
static bool mistral5_stage_spec_ready(const ds4_session *s);

static int m5_pipeline_cycle(ds4_session *s, int first_token, int *accepted, int accepted_cap,
                             char *err, size_t errlen) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g) return -1;
    const uint32_t max_rows = M5_SPEC_MAX_T < DS4_SPEC_PIPE_MAX_DRAFTS + 1u
                                  ? M5_SPEC_MAX_T : DS4_SPEC_PIPE_MAX_DRAFTS + 1u;
    const int cap = accepted_cap > (int)max_rows ? (int)max_rows : accepted_cap;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const bool pending = s->spec_pipe.n && s->spec_pipe.parent == first_token && s->spec_pipe.pos == pos;
    uint32_t T = 1u + (pending ? s->spec_pipe.n : 0u);
    if ((int)T > cap) T = cap > 0 ? (uint32_t)cap : 1u;
    while (T > 1u && pos + T > g->ctx_cap) T--;
    if (T >= 2u) {
        int toks[M5_SPEC_MAX_T];
        toks[0] = first_token;
        for (uint32_t i = 1u; i < T; i++) toks[i] = s->spec_pipe.drafts[i - 1u];
        const uint32_t limit = ds4_spec_block_rows(s, toks, T);
        if (limit < T) T = limit > 0u ? limit : 1u;
    }
    const bool will_verify = T >= 2u && ds4_dist_session_mtp_supported(s->distributed, s);
    const int rc = ds4_spec_pipeline_cycle(s, first_token, g->ctx_cap, accepted, cap, err, errlen);
    if (rc > 0) {
        s->mtp_draft_valid = false;
        if (will_verify) {
            g->draft_cycles++;
            g->draft_proposed += T - 1u;
        }
    }
    return rc;
}
#endif

static int mistral5_verify(ds4_session *s, int first_token, int max_tokens, int eos_token,
                           float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                           int *accepted, int accepted_cap, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (s && s->engine && s->engine->glm_mtp && !s->engine->ssd_streaming &&
        DS4_N_NEXTN_PREDICT != 0 && s->m5_graph_ready) {
        if (s->distributed) {
            if (mistral5_stage_spec_ready(s)) {
                const ds4_spec_sampling sp = {
                    .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
                };
                if (s->engine->dspark_exact_sampling && rng && temperature > 0.0f) s->spec_sampling = &sp;
                const int rc = m5_pipeline_cycle(s, first_token, accepted, accepted_cap, err, errlen);
                s->spec_sampling = NULL;
                return rc;
            }
        } else {
            const bool sampled = s->engine->dspark_exact_sampling && rng && temperature > 0.0f;
            if (sampled || temperature <= 0.0f)
                return m5_spec_cycle(s, first_token, max_tokens, eos_token, false, DS4_THINK_NONE, sampled,
                                     temperature, top_k, top_p, min_p, rng,
                                     accepted, accepted_cap, err, errlen);
        }
    }
#else
    (void)max_tokens; (void)eos_token; (void)temperature; (void)top_k;
    (void)top_p; (void)min_p; (void)rng;
#endif
    if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
    if (accepted && accepted_cap > 0) accepted[0] = first_token;
    return 1;
}

static int mistral5_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                 bool ignore_eos, ds4_think_mode think_mode,
                                 int *accepted, int accepted_cap, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (s && s->engine && s->engine->glm_mtp && !s->engine->ssd_streaming &&
        DS4_N_NEXTN_PREDICT != 0 && s->m5_graph_ready) {
        if (s->distributed) {
            if (mistral5_stage_spec_ready(s))
                return m5_pipeline_cycle(s, first_token, accepted, accepted_cap, err, errlen);
        } else {
            return m5_spec_cycle(s, first_token, max_tokens, eos_token, ignore_eos, think_mode, false,
                                 0.0f, 0, 1.0f, 0.0f, NULL,
                                 accepted, accepted_cap, err, errlen);
        }
    }
#else
    (void)max_tokens; (void)eos_token; (void)ignore_eos; (void)think_mode;
#endif
    if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
    if (accepted && accepted_cap > 0) accepted[0] = first_token;
    return 1;
}

static bool mistral5_batch_support_ok(const ds4_engine *e) {
    return !e || e->support_kind == DS4_SUPPORT_NONE;
}

#ifdef DS4_HAS_MISTRAL5_GPU
static bool m5_batch_gdp_block(ds4_mistral5_gpu_graph *o, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t T,
                               ds4_mistral5_gpu_graph *const *gs, const uint32_t *span_row0,
                               const uint32_t *span_len, uint32_t n_spans, bool save_snaps) {
    const uint32_t E = DS4_N_EMBD;
    const bool split = o->tp_world >= 2u && o->tp_gdp;
    const uint32_t h0 = split ? o->tp_gdp_h0 : 0u;
    const uint32_t nh = split ? o->tp_gdp_nh : g_m5_v_heads;
    const uint64_t qdim = (uint64_t)nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)nh * g_m5_v_dim * g_m5_householder;
    const uint64_t odim = (uint64_t)nh * g_m5_v_dim;
    ds4_gpu_tensor *const gdp_outs[6] = {
        o->qraw, o->kraw, o->vraw, o->gate_proj, o->decay_logits, o->beta_logits
    };
    const uint64_t gdp_offs[6] = {
        l->m5_gdp_wq->abs_offset + (uint64_t)h0 * g_m5_qk_dim * m5_tp_row_bytes(l->m5_gdp_wq),
        l->m5_gdp_wk->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wk),
        l->m5_gdp_wv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_wv),
        l->m5_gdp_wo_gate->abs_offset + (uint64_t)h0 * g_m5_v_dim * m5_tp_row_bytes(l->m5_gdp_wo_gate),
        l->m5_gdp_w_decay->abs_offset + (uint64_t)h0 * m5_tp_row_bytes(l->m5_gdp_w_decay),
        l->m5_gdp_w_beta->abs_offset + (uint64_t)h0 * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_w_beta),
    };
    const uint32_t gdp_types[6] = {
        l->m5_gdp_wq->type, l->m5_gdp_wk->type, l->m5_gdp_wv->type,
        l->m5_gdp_wo_gate->type, l->m5_gdp_w_decay->type, l->m5_gdp_w_beta->type,
    };
    const uint64_t gdp_dims[6] = {
        qdim, kdim, vdim, odim, nh, (uint64_t)nh * g_m5_householder
    };
    const uint64_t q_conv_off = l->m5_gdp_q_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_conv * sizeof(float);
    const uint64_t k_conv_off = l->m5_gdp_k_conv->abs_offset + (uint64_t)h0 * g_m5_qk_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t v_conv_off = l->m5_gdp_v_conv->abs_offset + (uint64_t)h0 * g_m5_v_dim * g_m5_householder * g_m5_conv * sizeof(float);
    const uint64_t a_log_off = l->m5_gdp_a_log->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t dt_bias_off = l->m5_gdp_dt_bias->abs_offset + (uint64_t)h0 * sizeof(float);
    const uint64_t o_norm_off = l->m5_gdp_o_norm->abs_offset + (uint64_t)h0 * g_m5_v_dim * sizeof(float);
    if (!m5_matmul_join_off(m, 6u, gdp_outs, gdp_offs, gdp_types, gdp_dims, o->xn, T, E)) return false;

    bool all_len_one = true;
    for (uint32_t u = 0u; u < n_spans; u++) {
        if (span_len[u] != 1u) { all_len_one = false; break; }
    }
    if (all_len_one && !save_snaps && m5_gdp_can_fuse_decode(1u, 0u)) {
        const int cg = ds4_gpu_concurrent_group_begin();
        bool ok = true;
        for (uint32_t u = 0u; ok && u < n_spans; u++) {
            const uint32_t r0 = span_row0[u];
            ds4_mistral5_gpu_graph *gu = gs[u];
            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(o->qraw, (uint64_t)r0 * qdim * sizeof(float), qdim * sizeof(float));
            ds4_gpu_tensor *kr = ds4_gpu_tensor_view(o->kraw, (uint64_t)r0 * kdim * sizeof(float), kdim * sizeof(float));
            ds4_gpu_tensor *vr = ds4_gpu_tensor_view(o->vraw, (uint64_t)r0 * vdim * sizeof(float), vdim * sizeof(float));
            ds4_gpu_tensor *gp = ds4_gpu_tensor_view(o->gate_proj, (uint64_t)r0 * odim * sizeof(float), odim * sizeof(float));
            ds4_gpu_tensor *dl = ds4_gpu_tensor_view(o->decay_logits, (uint64_t)r0 * nh * sizeof(float),
                                                     (uint64_t)nh * sizeof(float));
            ds4_gpu_tensor *bl = ds4_gpu_tensor_view(o->beta_logits,
                                                     (uint64_t)r0 * nh * g_m5_householder * sizeof(float),
                                                     (uint64_t)nh * g_m5_householder * sizeof(float));
            ds4_gpu_tensor *on = ds4_gpu_tensor_view(o->o_normed, (uint64_t)r0 * odim * sizeof(float), odim * sizeof(float));
            ok = qr && kr && vr && gp && dl && bl && on &&
                 ds4_gpu_m5_gdp_decode_fused(on, gu->conv_state[il], gu->ssm_state[il],
                                             qr, kr, vr, gp, dl, bl, m->map, m->size,
                                             q_conv_off, k_conv_off, v_conv_off, a_log_off,
                                             dt_bias_off, o_norm_off,
                                             nh, g_m5_conv, g_m5_decay_clamped ? 1u : 0u,
                                             g_m5_decay_lower_bound, DS4_RMS_EPS) != 0;
            ds4_gpu_tensor_free(qr);
            ds4_gpu_tensor_free(kr);
            ds4_gpu_tensor_free(vr);
            ds4_gpu_tensor_free(gp);
            ds4_gpu_tensor_free(dl);
            ds4_gpu_tensor_free(bl);
            ds4_gpu_tensor_free(on);
        }
        ds4_gpu_concurrent_group_end(cg);
        if (!ok) return false;
    } else {
        const uint64_t hist = (uint64_t)(g_m5_conv - 1u) * sizeof(float);
        const int cg1 = ds4_gpu_concurrent_group_begin();
        bool ok = ds4_gpu_m5_gdp_gates(o->g_gate, o->beta_g, o->decay_logits, o->beta_logits,
                                       m->map, m->size, a_log_off,
                                       dt_bias_off, T, nh,
                                       g_m5_householder, g_m5_decay_clamped ? 1u : 0u,
                                       g_m5_decay_lower_bound) != 0;
        for (uint32_t u = 0u; ok && u < n_spans; u++) {
            const uint32_t r0 = span_row0[u], len = span_len[u];
            ds4_mistral5_gpu_graph *gu = gs[u];
            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(o->qraw, (uint64_t)r0 * qdim * sizeof(float), (uint64_t)len * qdim * sizeof(float));
            ds4_gpu_tensor *kr = ds4_gpu_tensor_view(o->kraw, (uint64_t)r0 * kdim * sizeof(float), (uint64_t)len * kdim * sizeof(float));
            ds4_gpu_tensor *vr = ds4_gpu_tensor_view(o->vraw, (uint64_t)r0 * vdim * sizeof(float), (uint64_t)len * vdim * sizeof(float));
            ds4_gpu_tensor *qc = ds4_gpu_tensor_view(o->qconv, (uint64_t)r0 * qdim * sizeof(float), (uint64_t)len * qdim * sizeof(float));
            ds4_gpu_tensor *kc = ds4_gpu_tensor_view(o->kconv, (uint64_t)r0 * kdim * sizeof(float), (uint64_t)len * kdim * sizeof(float));
            ds4_gpu_tensor *vc = ds4_gpu_tensor_view(o->vconv, (uint64_t)r0 * vdim * sizeof(float), (uint64_t)len * vdim * sizeof(float));
            ds4_gpu_tensor *cs_q = ds4_gpu_tensor_view(gu->conv_state[il], 0, qdim * hist);
            ds4_gpu_tensor *cs_k = ds4_gpu_tensor_view(gu->conv_state[il], qdim * hist, kdim * hist);
            ds4_gpu_tensor *cs_v = ds4_gpu_tensor_view(gu->conv_state[il], (qdim + kdim) * hist, vdim * hist);
            const bool use_snap = save_snaps && len > 1u && gu->conv_snap[il] != NULL;
            ok = qr && kr && vr && qc && kc && vc && cs_q && cs_k && cs_v &&
                 (use_snap
                      ? ds4_gpu_m5_gdp_conv3_silu_snap(qc, cs_q, qr, kc, cs_k, kr, vc, cs_v, vr,
                                                       gu->conv_snap[il], m->map, m->size,
                                                       q_conv_off, k_conv_off, v_conv_off,
                                                       len, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                                       g_m5_conv, len - 1u) != 0
                      : ds4_gpu_m5_gdp_conv3_silu(qc, cs_q, qr, kc, cs_k, kr, vc, cs_v, vr,
                                                  m->map, m->size,
                                                  q_conv_off, k_conv_off, v_conv_off,
                                                  len, (uint32_t)qdim, (uint32_t)kdim, (uint32_t)vdim,
                                                  g_m5_conv) != 0);
            ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(kr); ds4_gpu_tensor_free(vr);
            ds4_gpu_tensor_free(qc); ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc);
            ds4_gpu_tensor_free(cs_q); ds4_gpu_tensor_free(cs_k); ds4_gpu_tensor_free(cs_v);
        }
        ds4_gpu_concurrent_group_end(cg1);
        if (!ok) return false;

        const int cg2 = ds4_gpu_concurrent_group_begin();
        for (uint32_t u = 0u; ok && u < n_spans; u++) {
            const uint32_t r0 = span_row0[u], len = span_len[u];
            ds4_mistral5_gpu_graph *gu = gs[u];
            ds4_gpu_tensor *qc = ds4_gpu_tensor_view(o->qconv, (uint64_t)r0 * qdim * sizeof(float), (uint64_t)len * qdim * sizeof(float));
            ds4_gpu_tensor *kc = ds4_gpu_tensor_view(o->kconv, (uint64_t)r0 * kdim * sizeof(float), (uint64_t)len * kdim * sizeof(float));
            ds4_gpu_tensor *vc = ds4_gpu_tensor_view(o->vconv, (uint64_t)r0 * vdim * sizeof(float), (uint64_t)len * vdim * sizeof(float));
            ds4_gpu_tensor *gg = ds4_gpu_tensor_view(o->g_gate, (uint64_t)r0 * nh * sizeof(float),
                                                     (uint64_t)len * nh * sizeof(float));
            ds4_gpu_tensor *bg = ds4_gpu_tensor_view(o->beta_g,
                                                     (uint64_t)r0 * nh * g_m5_householder * sizeof(float),
                                                     (uint64_t)len * nh * g_m5_householder * sizeof(float));
            ds4_gpu_tensor *os = ds4_gpu_tensor_view(o->o_scan, (uint64_t)r0 * odim * sizeof(float), (uint64_t)len * odim * sizeof(float));
            const bool use_snap = save_snaps && len > 1u && gu->ssm_snap[il] != NULL;
            ok = qc && kc && vc && gg && bg && os &&
                 (use_snap
                      ? ds4_gpu_m5_gdp_scan_snap(os, gu->ssm_state[il], gu->ssm_snap[il],
                                                 qc, kc, vc, gg, bg, len, nh,
                                                 g_m5_householder, g_m5_qk_dim, g_m5_v_dim, len - 1u) != 0
                      : ds4_gpu_m5_gdp_scan(os, gu->ssm_state[il], qc, kc, vc, gg, bg, len,
                                            nh, g_m5_householder, g_m5_qk_dim, g_m5_v_dim) != 0);
            ds4_gpu_tensor_free(qc); ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc);
            ds4_gpu_tensor_free(gg); ds4_gpu_tensor_free(bg); ds4_gpu_tensor_free(os);
        }
        ds4_gpu_concurrent_group_end(cg2);
        if (!ok) return false;
        if (ds4_gpu_m5_gdp_norm_gate(o->o_normed, o->o_scan, o->gate_proj, m->map, m->size,
                                     o_norm_off, T, nh, g_m5_v_dim,
                                     DS4_RMS_EPS) == 0)
            return false;
    }
    const bool wo_ok = split
        ? ds4_gpu_matmul_quant_kslice_rows_tensor(o->upd, m->map, m->size,
                                                  l->m5_gdp_wo->abs_offset, l->m5_gdp_wo->type,
                                                  (uint64_t)g_m5_v_heads * g_m5_v_dim,
                                                  (uint64_t)h0 * g_m5_v_dim, odim, E,
                                                  o->o_normed, T) != 0
        : m5_matmul(o->upd, m, l->m5_gdp_wo, o->o_normed, T, odim, E) != 0;
    if (!wo_ok) return false;
    return !split || m5_tp_reduce_tensor(o, il, DS4_TP_GATE_ATTN, T, E, o->upd);
}

static bool m5_batch_mqa_block(ds4_mistral5_gpu_graph *o, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t T,
                               const ds4_gpu_tensor *xn, ds4_mistral5_gpu_graph *const *gs,
                               const uint32_t *pos_u, const uint32_t *span_row0,
                               const uint32_t *span_len, uint32_t n_spans) {
    const uint32_t E = DS4_N_EMBD;
    const bool split = o->tp_world >= 2u && o->tp_attn && il < mistral5_main_blocks();
    const uint32_t q_h0 = split ? o->tp_q_h0 : 0u;
    const uint32_t q_nh = split ? o->tp_q_nh : DS4_N_HEAD;
    const uint64_t qdim = (uint64_t)q_nh * DS4_N_HEAD_DIM;
    const uint64_t kvdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t idx_q = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint64_t topk = DS4_N_INDEXER_TOP_K;
    ds4_gpu_tensor *const mq_outs[5] = { o->aq, o->ak, o->av, o->ik_raw, o->iw };
    const uint64_t mq_offs[5] = {
        l->attn_q->abs_offset + (uint64_t)q_h0 * DS4_N_HEAD_DIM * m5_tp_row_bytes(l->attn_q),
        l->attn_k->abs_offset,
        l->attn_v->abs_offset,
        l->m5_indexer_wk->abs_offset,
        l->m5_indexer_weights_proj->abs_offset,
    };
    const uint32_t mq_types[5] = {
        l->attn_q->type, l->attn_k->type, l->attn_v->type,
        l->m5_indexer_wk->type, l->m5_indexer_weights_proj->type,
    };
    const uint64_t mq_dims[5] = { qdim, kvdim, kvdim, idx_dim, DS4_N_INDEXER_HEAD };
    if (!m5_matmul_join_off(m, 5u, mq_outs, mq_offs, mq_types, mq_dims, xn, T, E)) return false;
    if (ds4_gpu_m5_layernorm(o->iq_in, xn, m->map, m->size,
                             l->m5_indexer_q_input_norm->abs_offset,
                             l->m5_indexer_q_input_norm_b->abs_offset, T, E, 1e-6f) == 0)
        return false;
    if (!m5_matmul(o->iq_b, m, l->m5_indexer_wq_b, o->iq_in, T, E, idx_q)) return false;
    if (ds4_gpu_m5_layernorm(o->ik_normed, o->ik_raw, m->map, m->size,
                             l->indexer_k_norm->abs_offset, l->indexer_k_norm_b->abs_offset,
                             T, (uint32_t)idx_dim, 1e-6f) == 0)
        return false;

    const int cg_kv = ds4_gpu_concurrent_group_begin();
    bool ok = true;
    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        const uint32_t r0 = span_row0[u], len = span_len[u], pos = pos_u[u];
        ds4_mistral5_gpu_graph *gu = gs[u];
        ds4_gpu_tensor *ak_u = ds4_gpu_tensor_view(o->ak, (uint64_t)r0 * kvdim * sizeof(float), (uint64_t)len * kvdim * sizeof(float));
        ds4_gpu_tensor *av_u = ds4_gpu_tensor_view(o->av, (uint64_t)r0 * kvdim * sizeof(float), (uint64_t)len * kvdim * sizeof(float));
        ok = ak_u && av_u &&
             ds4_gpu_core_kv_store_tensor(gu->k_cache[il], gu->v_cache[il], ak_u, av_u, len, 1u,
                                          DS4_N_HEAD_DIM, gu->ctx_cap, pos, false) != 0 &&
             ds4_gpu_tensor_copy(gu->ik_cache[il], (uint64_t)pos * idx_dim * sizeof(float),
                                 o->ik_normed, (uint64_t)r0 * idx_dim * sizeof(float),
                                 (uint64_t)len * idx_dim * sizeof(float)) != 0;
        ds4_gpu_tensor_free(ak_u);
        ds4_gpu_tensor_free(av_u);
    }
    ds4_gpu_concurrent_group_end(cg_kv);
    if (!ok) return false;

    const float scale = 0.08838834764831845f;
    const float idx_scale = scale / sqrtf((float)DS4_N_INDEXER_HEAD);
    const uint64_t score_stride = o->ws ? (uint64_t)o->ws->ctx_cap : (uint64_t)o->ctx_cap;
    const int cg_sc = ds4_gpu_concurrent_group_begin();
    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        const uint32_t r0 = span_row0[u], len = span_len[u], pos = pos_u[u];
        const uint32_t n_keys = pos + len;
        ds4_mistral5_gpu_graph *gu = gs[u];
        if (n_keys < topk) {
            ds4_gpu_tensor *sel_u = ds4_gpu_tensor_view(o->sel, (uint64_t)r0 * topk * sizeof(int32_t),
                                                        (uint64_t)len * topk * sizeof(int32_t));
            ok = sel_u && ds4_gpu_m5_sel_identity(sel_u, len, pos, (uint32_t)topk) != 0;
            ds4_gpu_tensor_free(sel_u);
        } else {
            ds4_gpu_tensor *sc_u = ds4_gpu_tensor_view(o->idx_scores, (uint64_t)r0 * score_stride * sizeof(float),
                                                       (uint64_t)len * n_keys * sizeof(float));
            ds4_gpu_tensor *iq_u = ds4_gpu_tensor_view(o->iq_b, (uint64_t)r0 * idx_q * sizeof(float),
                                                       (uint64_t)len * idx_q * sizeof(float));
            ds4_gpu_tensor *iw_u = ds4_gpu_tensor_view(o->iw, (uint64_t)r0 * DS4_N_INDEXER_HEAD * sizeof(float),
                                                       (uint64_t)len * DS4_N_INDEXER_HEAD * sizeof(float));
            ok = sc_u && iq_u && iw_u &&
                 ((len <= 8u && DS4_N_INDEXER_HEAD == 4u && DS4_N_INDEXER_HEAD_DIM == 128u &&
                   ds4_gpu_m5_idx_scores_rows(sc_u, iq_u, iw_u, gu->ik_cache[il], len, n_keys,
                                              DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, pos, idx_scale) != 0)
                      ? 1
                      : len == 1u
                      ? ds4_gpu_core_indexer_score_one_tensor(sc_u, iq_u, iw_u, gu->ik_cache[il], n_keys,
                                                              DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                                              idx_scale, DS4_GPU_INDEX_KEYS_F32)
                      : ds4_gpu_core_indexer_scores_batch_tensor(sc_u, iq_u, iw_u, gu->ik_cache[il], n_keys,
                                                                 len, pos, 1u, DS4_N_INDEXER_HEAD,
                                                                 DS4_N_INDEXER_HEAD_DIM, idx_scale,
                                                                 DS4_GPU_INDEX_KEYS_F32)) != 0;
            ds4_gpu_tensor_free(sc_u);
            ds4_gpu_tensor_free(iq_u);
            ds4_gpu_tensor_free(iw_u);
        }
    }
    ds4_gpu_concurrent_group_end(cg_sc);
    if (!ok) return false;

    const int cg_tk = ds4_gpu_concurrent_group_begin();
    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        const uint32_t r0 = span_row0[u], len = span_len[u], pos = pos_u[u];
        const uint32_t n_keys = pos + len;
        ds4_gpu_tensor *nsel_u = ds4_gpu_tensor_view(o->n_sel, (uint64_t)r0 * sizeof(uint32_t),
                                                     (uint64_t)len * sizeof(uint32_t));
        ok = nsel_u && ds4_gpu_m5_sel_counts(nsel_u, len, pos, (uint32_t)topk) != 0;
        if (ok && n_keys >= topk) {
            ds4_gpu_tensor *sc_u = ds4_gpu_tensor_view(o->idx_scores, (uint64_t)r0 * score_stride * sizeof(float),
                                                       (uint64_t)len * n_keys * sizeof(float));
            ds4_gpu_tensor *sel_u = ds4_gpu_tensor_view(o->sel, (uint64_t)r0 * topk * sizeof(int32_t),
                                                        (uint64_t)len * topk * sizeof(int32_t));
            ok = sc_u && sel_u &&
                 ds4_gpu_core_indexer_topk_radix_tensor(sel_u, sc_u, NULL, n_keys, len, (uint32_t)topk) != 0;
            ds4_gpu_tensor_free(sc_u);
            ds4_gpu_tensor_free(sel_u);
        }
        ds4_gpu_tensor_free(nsel_u);
    }
    ds4_gpu_concurrent_group_end(cg_tk);
    if (!ok) return false;

    for (uint32_t u = 0u; ok && u < n_spans; u++) {
        const uint32_t r0 = span_row0[u], len = span_len[u], pos = pos_u[u];
        ds4_mistral5_gpu_graph *gu = gs[u];
        ds4_gpu_tensor *aq_u = ds4_gpu_tensor_view(o->aq, (uint64_t)r0 * qdim * sizeof(float), (uint64_t)len * qdim * sizeof(float));
        ds4_gpu_tensor *ao_u = ds4_gpu_tensor_view(o->aout, (uint64_t)r0 * qdim * sizeof(float), (uint64_t)len * qdim * sizeof(float));
        ds4_gpu_tensor *sel_u = ds4_gpu_tensor_view(o->sel, (uint64_t)r0 * topk * sizeof(int32_t), (uint64_t)len * topk * sizeof(int32_t));
        ds4_gpu_tensor *nsel_u = ds4_gpu_tensor_view(o->n_sel, (uint64_t)r0 * sizeof(uint32_t), (uint64_t)len * sizeof(uint32_t));
        ok = aq_u && ao_u && sel_u && nsel_u &&
             ds4_gpu_core_gqa_attn_tensor(ao_u, aq_u, o->gate_ones, gu->k_cache[il], gu->v_cache[il],
                                          sel_u, nsel_u, len <= M5_SPEC_MAX_T ? o->attn_part : NULL,
                                          len, q_nh, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, pos,
                                          true, (uint32_t)topk, 1.0f / sqrtf((float)DS4_N_HEAD_DIM),
                                          0u, 0u) != 0;
        ds4_gpu_tensor_free(aq_u);
        ds4_gpu_tensor_free(ao_u);
        ds4_gpu_tensor_free(sel_u);
        ds4_gpu_tensor_free(nsel_u);
    }
    if (!ok) return false;
    const bool wo_ok = split
        ? ds4_gpu_matmul_quant_kslice_rows_tensor(o->upd, m->map, m->size,
                                                  l->attn_output->abs_offset, l->attn_output->type,
                                                  (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM,
                                                  (uint64_t)q_h0 * DS4_N_HEAD_DIM, qdim, E,
                                                  o->aout, T) != 0
        : m5_matmul(o->upd, m, l->attn_output, o->aout, T, qdim, E) != 0;
    if (!wo_ok) return false;
    return !split || m5_tp_reduce_tensor(o, il, DS4_TP_GATE_ATTN, T, E, o->upd);
}

static bool m5_batch_rows_step(ds4_mistral5_gpu_graph *o, const ds4_engine *e, uint32_t T,
                               ds4_mistral5_gpu_graph *const *gs, const uint32_t *pos_u,
                               const uint32_t *span_row0, const uint32_t *span_len, uint32_t n_spans,
                               bool save_snaps, bool want_logits, bool gpu_argmax,
                               bool update_mtp_plain) {
    if (!o || !e || T == 0u || T > M5_WIDE_MAX_ROWS || T > o->cap_tokens || n_spans == 0u)
        return false;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t V = DS4_N_VOCAB;
    const uint32_t trunk = mistral5_main_blocks();

    if (ds4_gpu_embed_tokens_quant_tensor(o->embed, o->tok_ids, m->map, m->size,
                                          w->token_embd->abs_offset, w->token_embd->type,
                                          V, T, E) == 0)
        return false;
    if (ds4_gpu_repeat_hc_rows_tensor(o->streams, o->embed, T, E, 3u) == 0)
        return false;

    const bool fuse_wide = getenv("DS4_M5_DISABLE_WIDE_FUSE") == NULL;
    m5_pending_wide pw = {0};
    for (uint32_t il = 0u; il < trunk; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const uint32_t ffn = mistral5_ffn_kind(il);
        if (ffn == 2u) {
            if (!m5_enter_wide_mix2(o, m, &pw, l, T)) return false;
        } else if (!m5_enter_wide_mix1(o, m, &pw, o->xn, l->m5_attn_wide_read->abs_offset,
                                       l->attn_norm->abs_offset, T)) {
            return false;
        }
        if (mistral5_mixer_kind(il) == 1u) {
            if (!m5_batch_gdp_block(o, m, l, il, T, gs, span_row0, span_len, n_spans, save_snaps))
                return false;
        } else {
            if (!m5_batch_mqa_block(o, m, l, il, T, o->xn, gs, pos_u, span_row0, span_len, n_spans))
                return false;
        }
        if (ffn != 0u) {
            if (ds4_gpu_m5_wide_write_mix_norm(o->ffn_normed, o->streams, o->upd, m->map, m->size,
                                               l->m5_attn_wide_write->abs_offset,
                                               l->m5_attn_wide_retention->abs_offset,
                                               l->m5_ffn_wide_read->abs_offset, l->ffn_norm->abs_offset,
                                               T, E, 3u, DS4_RMS_EPS, g_m5_max_forget) == 0)
                return false;
            if (ffn == 1u) {
                if (!m5_dense_block(o, m, l, il, T)) return false;
                if (fuse_wide) {
                    pw = (m5_pending_wide){
                        .active = true, .in0 = o->upd2, .in1 = NULL,
                        .write_off = l->m5_ffn_wide_write->abs_offset,
                        .ret_off = l->m5_ffn_wide_retention->abs_offset,
                    };
                } else if (ds4_gpu_m5_wide_write(o->streams, o->upd2, m->map, m->size,
                                                 l->m5_ffn_wide_write->abs_offset,
                                                 l->m5_ffn_wide_retention->abs_offset, T, E, 3u,
                                                 g_m5_max_forget) == 0)
                    return false;
            } else {
                if (!m5_moe_block(o, m, l, il, T, fuse_wide ? 2 : 1, &pw)) return false;
            }
        } else if (fuse_wide) {
            pw = (m5_pending_wide){
                .active = true, .in0 = o->upd, .in1 = NULL,
                .write_off = l->m5_attn_wide_write->abs_offset,
                .ret_off = l->m5_attn_wide_retention->abs_offset,
            };
        } else if (ds4_gpu_m5_wide_write(o->streams, o->upd, m->map, m->size,
                                         l->m5_attn_wide_write->abs_offset,
                                         l->m5_attn_wide_retention->abs_offset, T, E, 3u,
                                         g_m5_max_forget) == 0) {
            return false;
        }
    }

    if (!m5_enter_wide_mix1(o, m, &pw, o->xn, w->m5_output_wide_read->abs_offset,
                            w->output_norm->abs_offset, T))
        return false;
    if (!m5_flush_pending_wide(o, m, &pw, T))
        return false;

    if (update_mtp_plain && o->has_mtp_layer && g_m5_mtp_layers != 0u && !g_m5_ssd_streaming) {
        const uint32_t il_mtp = mistral5_main_blocks();
        const ds4_layer_weights *lm = &w->layer[il_mtp];
        uint32_t p_rows[DS4_SESSION_BATCH_ROWS];
        ds4_mistral5_gpu_graph *p_gs[DS4_SESSION_BATCH_ROWS];
        uint32_t p_pos[DS4_SESSION_BATCH_ROWS];
        uint32_t n_p = 0u;
        for (uint32_t u = 0u; u < n_spans; u++) {
            ds4_mistral5_gpu_graph *gu = gs[u];
            if (!gu->mtp_enabled || !gu->mtp_last_valid || pos_u[u] == 0u ||
                gu->mtp_primed_pos != pos_u[u] - 1u || span_len[u] != 1u)
                continue;
            if (n_p < DS4_SESSION_BATCH_ROWS) {
                p_rows[n_p] = span_row0[u];
                p_gs[n_p] = gu;
                p_pos[n_p] = pos_u[u] - 1u;
                n_p++;
            }
        }
        if (n_p > 0u && lm->attn_norm && lm->attn_k && lm->attn_v && lm->m5_indexer_wk &&
            w->m5_mtp_eh_proj) {
            for (uint32_t k = 0u; k < n_p; k++) {
                if (ds4_gpu_tensor_copy(o->mtp_tok_ids, (uint64_t)k * sizeof(int32_t),
                                        o->tok_ids, (uint64_t)p_rows[k] * sizeof(int32_t),
                                        sizeof(int32_t)) == 0)
                    return false;
                if (ds4_gpu_tensor_copy(o->mtp_h, (uint64_t)k * E * sizeof(float),
                                        p_gs[k]->mtp_last, 0, (uint64_t)E * sizeof(float)) == 0)
                    return false;
            }
            if (ds4_gpu_embed_tokens_quant_tensor(o->embed, o->mtp_tok_ids, m->map, m->size,
                                                  w->token_embd->abs_offset, w->token_embd->type,
                                                  V, n_p, E) == 0)
                return false;
            const int cg_eh = ds4_gpu_concurrent_group_begin();
            const bool ok_eh =
                ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_n, o->embed, m->map, m->size,
                                                    w->m5_mtp_enorm->abs_offset, E, n_p, DS4_RMS_EPS) != 0 &&
                ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_r1, o->mtp_h, m->map, m->size,
                                                    w->m5_mtp_hnorm->abs_offset, E, n_p, DS4_RMS_EPS) != 0;
            ds4_gpu_concurrent_group_end(cg_eh);
            if (!ok_eh || ds4_gpu_m5_concat2(o->mtp_cat, o->mtp_n, o->mtp_r1, n_p, E) == 0)
                return false;
            if (!m5_matmul(o->mtp_x0, m, w->m5_mtp_eh_proj, o->mtp_cat, n_p, 2u * E, E))
                return false;
            if (ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_n, o->mtp_x0, m->map, m->size,
                                                    lm->attn_norm->abs_offset, E, n_p, DS4_RMS_EPS) == 0)
                return false;
            const uint64_t kvdim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
            const uint64_t idx_dim = DS4_N_INDEXER_HEAD_DIM;
            ds4_gpu_tensor *const pkv_outs[3] = { o->ak, o->av, o->ik_raw };
            const ds4_tensor *const pkv_ws[3] = { lm->attn_k, lm->attn_v, lm->m5_indexer_wk };
            const uint64_t pkv_dims[3] = { kvdim, kvdim, idx_dim };
            if (!m5_matmul_join(m, 3u, pkv_outs, pkv_ws, pkv_dims, o->mtp_n, n_p, E))
                return false;
            if (ds4_gpu_m5_layernorm(o->ik_normed, o->ik_raw, m->map, m->size,
                                     lm->indexer_k_norm->abs_offset, lm->indexer_k_norm_b->abs_offset,
                                     n_p, (uint32_t)idx_dim, 1e-6f) == 0)
                return false;
            const int cg_pkv = ds4_gpu_concurrent_group_begin();
            bool pok = true;
            for (uint32_t k = 0u; pok && k < n_p; k++) {
                ds4_gpu_tensor *ak_k = ds4_gpu_tensor_view(o->ak, (uint64_t)k * kvdim * sizeof(float), kvdim * sizeof(float));
                ds4_gpu_tensor *av_k = ds4_gpu_tensor_view(o->av, (uint64_t)k * kvdim * sizeof(float), kvdim * sizeof(float));
                pok = ak_k && av_k &&
                      ds4_gpu_core_kv_store_tensor(p_gs[k]->k_cache[il_mtp], p_gs[k]->v_cache[il_mtp],
                                                   ak_k, av_k, 1u, 1u, DS4_N_HEAD_DIM,
                                                   p_gs[k]->ctx_cap, p_pos[k], false) != 0 &&
                      ds4_gpu_tensor_copy(p_gs[k]->ik_cache[il_mtp],
                                          (uint64_t)p_pos[k] * idx_dim * sizeof(float),
                                          o->ik_normed, (uint64_t)k * idx_dim * sizeof(float),
                                          idx_dim * sizeof(float)) != 0;
                ds4_gpu_tensor_free(ak_k);
                ds4_gpu_tensor_free(av_k);
            }
            ds4_gpu_concurrent_group_end(cg_pkv);
            if (!pok) return false;
        }
        for (uint32_t u = 0u; u < n_spans; u++) {
            ds4_mistral5_gpu_graph *gu = gs[u];
            if (!gu->mtp_enabled || span_len[u] != 1u) continue;
            if (ds4_gpu_tensor_copy(gu->mtp_last, 0, o->xn,
                                    (uint64_t)span_row0[u] * E * sizeof(float),
                                    (uint64_t)E * sizeof(float)) == 0)
                return false;
        }
    }

    if (want_logits) {
        if (!m5_matmul(o->logits, m, w->output, o->xn, T, E, V)) return false;
        if (gpu_argmax && ds4_gpu_core_argmax_rows_tensor(o->verify_argmax, o->logits, V, T) == 0)
            return false;
    }
    return true;
}

static bool m5_mtp_step_batch_gpu(ds4_mistral5_gpu_graph *o, const ds4_model *m, const ds4_weights *w,
                                  ds4_mistral5_gpu_graph *const *gs, const uint32_t *pos_u,
                                  uint32_t count, const ds4_gpu_tensor *tok_ids,
                                  const ds4_gpu_tensor *h_in, const ds4_draft_head *sub_head,
                                  const ds4_gpu_tensor *q4_head, ds4_gpu_tensor *draft_out) {
    if (!o || !w || !o->mtp_h || g_m5_mtp_layers == 0u || !w->m5_mtp_eh_proj || count == 0u ||
        count > DS4_SESSION_BATCH_ROWS || count > o->cap_tokens)
        return false;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t V = DS4_N_VOCAB;
    const uint32_t il = mistral5_main_blocks();
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->attn_norm || !l->attn_q || !l->ffn_norm || !l->ffn_gate_inp) return false;
    if (ds4_gpu_embed_tokens_quant_tensor(o->embed, tok_ids, m->map, m->size,
                                          w->token_embd->abs_offset, w->token_embd->type,
                                          V, count, E) == 0)
        return false;
    const int cg_eh = ds4_gpu_concurrent_group_begin();
    const bool ok_eh =
        ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_n, o->embed, m->map, m->size,
                                            w->m5_mtp_enorm->abs_offset, E, count, DS4_RMS_EPS) != 0 &&
        ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_r1, h_in, m->map, m->size,
                                            w->m5_mtp_hnorm->abs_offset, E, count, DS4_RMS_EPS) != 0;
    ds4_gpu_concurrent_group_end(cg_eh);
    if (!ok_eh || ds4_gpu_m5_concat2(o->mtp_cat, o->mtp_n, o->mtp_r1, count, E) == 0)
        return false;
    if (!m5_matmul(o->mtp_x0, m, w->m5_mtp_eh_proj, o->mtp_cat, count, 2u * E, E)) return false;
    if (ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_n, o->mtp_x0, m->map, m->size,
                                            l->attn_norm->abs_offset, E, count, DS4_RMS_EPS) == 0)
        return false;
    uint32_t row0[DS4_SESSION_BATCH_ROWS], len1[DS4_SESSION_BATCH_ROWS];
    for (uint32_t u = 0u; u < count; u++) { row0[u] = u; len1[u] = 1u; }
    if (!m5_batch_mqa_block(o, m, l, il, count, o->mtp_n, gs, pos_u, row0, len1, count))
        return false;
    if (ds4_gpu_add_tensor(o->mtp_r1, o->mtp_x0, o->upd, count * E) == 0) return false;
    const int cg_fn = ds4_gpu_concurrent_group_begin();
    const bool ok_fn =
        ds4_gpu_rms_norm_weight_rows_tensor(o->ffn_normed, o->mtp_r1, m->map, m->size,
                                            l->ffn_norm->abs_offset, E, count, DS4_RMS_EPS) != 0 &&
        ds4_gpu_rms_norm_weight_rows_tensor(o->shortcut_normed, o->mtp_x0, m->map, m->size,
                                            l->m5_moe_shortcut_norm->abs_offset, E, count, DS4_RMS_EPS) != 0;
    ds4_gpu_concurrent_group_end(cg_fn);
    if (!ok_fn) return false;
    if (!m5_moe_block(o, m, l, il, count, 0, NULL)) return false;
    if (ds4_gpu_add_tensor(o->mtp_r1, o->mtp_r1, o->upd2, count * E) == 0) return false;
    if (ds4_gpu_rms_norm_weight_rows_tensor(o->mtp_h, o->mtp_r1, m->map, m->size,
                                            w->m5_mtp_norm->abs_offset, E, count, DS4_RMS_EPS) == 0)
        return false;
    if (sub_head) {
        for (uint32_t u = 0u; u < count; u++) {
            ds4_gpu_tensor *hu = ds4_gpu_tensor_view(o->mtp_h, (uint64_t)u * E * sizeof(float), (uint64_t)E * sizeof(float));
            ds4_gpu_tensor *du = ds4_gpu_tensor_view(draft_out, (uint64_t)u * sizeof(int32_t), sizeof(int32_t));
            const bool dok = hu && du &&
                ds4_draft_head_argmax(sub_head, du, o->mtp_logits, o->mtp_argmax_tmp, E, hu);
            ds4_gpu_tensor_free(hu);
            ds4_gpu_tensor_free(du);
            if (!dok) return false;
        }
        return true;
    }
    const bool head_ok = q4_head
        ? ds4_gpu_core_matmul_q4_0_weights_tensor(o->logits, q4_head, E, V, o->mtp_h, count) != 0
        : m5_matmul(o->logits, m, w->output, o->mtp_h, count, E, V) != 0;
    return head_ok && ds4_gpu_core_argmax_rows_tensor(draft_out, o->logits, V, count) != 0;
}

static bool mistral5_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    const char *why = NULL;
    if (!ds4_env_flag("DS4_METAL_MISTRAL5_BATCH_ROWS", true))
        why = "mistral5: sessions take turns (DS4_METAL_MISTRAL5_BATCH_ROWS=0)";
    else if (e->ssd_streaming)
        why = "mistral5: sessions take turns (experts streamed from disk)";
    else if (e->tp.active && !m5_tp_opt_env_on())
        why = "mistral5: sessions take turns (DS4_MISTRAL5_TP_OPT=0)";
    else if (e->distributed.role != DS4_DISTRIBUTED_NONE)
        why = "mistral5: sessions take turns (a pipeline stage)";
    else if (count < 2 || count > (int)DS4_SESSION_BATCH_ROWS ||
             (e->tp.active && count > (int)DS4_TP_BATCH_MAX_ROWS))
        why = "mistral5: sessions take turns (batch size outside 2..16)";
    else if (m5_prof_on() || m5_prof_sync_on())
        why = "mistral5: sessions take turns (profiling active)";

    const ds4_mistral5_gpu_graph *o = count > 0 && items[0].session ? items[0].session->m5_graph : NULL;
    if (!why && e->tp.active && (!o || !m5_tp_batch_rows_ok(o, (uint32_t)count)))
        why = "mistral5: sessions take turns (tensor batch slab not ready)";
    for (int i = 0; !why && i < count; i++) {
        ds4_session *s = items[i].session;
        const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid)
            why = "a session is distributed, on the CPU or without a valid checkpoint";
        else if (!s->m5_graph_ready || !g || !o || g->imatrix_active ||
                 g->pos != (uint32_t)s->checkpoint.len || g->pos >= g->ctx_cap ||
                 (uint32_t)count > o->cap_tokens ||
                 (o->ws && (uint32_t)count > o->ws->idx_scores_rows) ||
                 (o->ws && g->ctx_cap > o->ws->ctx_cap) ||
                 (!o->ws && g->ctx_cap > o->ctx_cap) ||
                 items[i].token < 0 || (uint32_t)items[i].token >= DS4_N_VOCAB)
            why = "mistral5: sessions take turns (session state not eligible)";
        else if (e->tp.active &&
                 (s->tp_alone_whole || s->tp_workers_behind ||
                  g->tp_world != o->tp_world || g->tp_rank != o->tp_rank ||
                  g->tp_opt != o->tp_opt ||
                  g->tp_gdp != o->tp_gdp || g->tp_attn != o->tp_attn || g->tp_ffn != o->tp_ffn ||
                  g->tp_gdp_h0 != o->tp_gdp_h0 || g->tp_gdp_nh != o->tp_gdp_nh ||
                  g->tp_q_h0 != o->tp_q_h0 || g->tp_q_nh != o->tp_q_nh ||
                  g->tp_first != o->tp_first || g->tp_count != o->tp_count))
            why = "mistral5: sessions take turns (tensor rank state mismatch)";
        else if (!e->tp.active && g->tp_world >= 2u)
            why = "mistral5: sessions take turns (tensor session outside active world)";
        for (int j = 0; !why && j < i; j++) {
            if (items[j].session == s)
                why = "mistral5: sessions take turns (repeated session in batch)";
        }
    }
    if (why) {
        ds4_session_batch_refused(why);
        return false;
    }
    return true;
}

static bool mistral5_batch_encode(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                  const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
                                  ds4_batch_paths *paths) {
    (void)prefill_prompt; (void)prefill_rows;
    if (prefill || !mistral5_batch_supported(items, count, e)) return false;
    ds4_mistral5_gpu_graph *o = items[0].session->m5_graph;
    const bool was_active = ds4_gpu_commands_active();
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!m5_ws_claim(s->m5_graph->ws, NULL) || !m5_flush_keep_session(s, s->m5_graph))
            return false;
        s->m5_graph->last_spec_snap_count = 0u;
    }
    if (was_active && !ds4_gpu_commands_active() && ds4_gpu_begin_commands() == 0)
        return false;
    int32_t ids[DS4_SESSION_BATCH_ROWS];
    ds4_mistral5_gpu_graph *gs[DS4_SESSION_BATCH_ROWS];
    uint32_t pos_u[DS4_SESSION_BATCH_ROWS], row0[DS4_SESSION_BATCH_ROWS], len1[DS4_SESSION_BATCH_ROWS];
    for (int i = 0; i < count; i++) {
        ids[i] = (int32_t)items[i].token;
        gs[i] = items[i].session->m5_graph;
        pos_u[i] = gs[i]->pos;
        row0[i] = (uint32_t)i;
        len1[i] = 1u;
    }
    if (ds4_gpu_tensor_write(o->tok_ids, 0, ids, (uint64_t)count * sizeof(int32_t)) == 0)
        return false;
    const bool skip_head = e->tp.active && e->tp.rank > 0 &&
                           !ds4_env_flag("DS4_TP_WORKER_HEAD", false);
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    const bool gpu_argmax = !skip_head && count > 0 && count <= (int)DS4_SESSION_BATCH_ROWS &&
                            ds4_batch_gpu_argmax_wanted(items, count, e);
#else
    const bool gpu_argmax = false;
#endif
    bool tp_window = false;
    if (e->tp.active &&
        !m5_tp_window_begin(o, (uint32_t)count, 0u, mistral5_main_blocks() - 1u, &tp_window))
        return false;
    const uint32_t prev_exact = ds4_gpu_verify_rows_exact();
    if ((uint32_t)count <= M5_SPEC_MAX_T && (uint32_t)count > prev_exact)
        ds4_gpu_set_verify_rows_exact((uint32_t)count);
    bool ok = m5_batch_rows_step(o, e, (uint32_t)count, gs, pos_u, row0, len1,
                                 (uint32_t)count, false, !skip_head, gpu_argmax,
                                 o->has_mtp_layer);
    ds4_gpu_set_verify_rows_exact(prev_exact);
    if (tp_window) {
        if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
        if (!ok) (void)ds4_gpu_synchronize();
        if (!m5_tp_window_end(tp_window)) ok = false;
        if (ok && ds4_gpu_begin_commands() == 0) ok = false;
    }
    paths->native_rows = ok;
    if (ok) {
        if (skip_head) {
            paths->decode_logits = DS4_BATCH_LOGITS_MISSING;
        }
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        else if (gpu_argmax) {
            paths->decode_gpu_argmax = true;
            paths->decode_logits = DS4_BATCH_LOGITS_FAMILY;
        }
#endif
        else {
            paths->decode_logits = DS4_BATCH_LOGITS_HOST;
        }
    }
    static bool said;
    if (ok)
        ds4_session_batch_say_once(&said,
            "ds4: Mistral 5's session batch runs %d sessions' rows in one step "
            "(DS4_METAL_MISTRAL5_BATCH_ROWS=0 takes them back to turns)\n", count);
    return ok;
}

static bool mistral5_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
                                       ds4_session *prefill, const ds4_batch_paths *paths) {
    (void)e; (void)prefill;
    if (paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING) return true;
    if (!items || count <= 0 || count > (int)DS4_SESSION_BATCH_ROWS || !items[0].session ||
        !items[0].session->m5_graph)
        return false;
    ds4_mistral5_gpu_graph *o = items[0].session->m5_graph;
    const uint64_t v_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (paths && paths->decode_gpu_argmax) {
        int32_t ids[DS4_SESSION_BATCH_ROWS];
        if (ds4_gpu_tensor_read(o->verify_argmax, 0, ids, (uint64_t)count * sizeof(int32_t)) == 0)
            return false;
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (ds4_session_publish_batch_argmax(s, ids[i])) continue;
            if (ds4_gpu_tensor_read(o->logits, (uint64_t)i * v_bytes, s->logits, v_bytes) == 0)
                return false;
            ds4_session_publish_batch_host_logits(s);
        }
        return true;
    }
#endif
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (ds4_gpu_tensor_read(o->logits, (uint64_t)i * v_bytes, s->logits, v_bytes) == 0)
            return false;
    }
    return true;
}

static void mistral5_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated,
                                     const ds4_batch_paths *paths) {
    (void)pos; (void)dense_updated;
    ds4_spec_held_drop(&s->spec_held);
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!g) return;
    g->keep_pending = false;
    g->predraft_valid = false;
    g->last_spec_snap_count = 0u;
    if (g->mtp_enabled) {
        if (g->pos == 0u || (g->mtp_last_valid && g->mtp_primed_pos == g->pos - 1u)) {
            g->mtp_primed_pos = g->pos;
            g->mtp_last_valid = true;
        }
    }
    g->pos += 1u;
    ds4_session_discard_deferred_logits(s);
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (!paths || !paths->decode_gpu_argmax)
#endif
        s->logits_behind = paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING;
}

static int mistral5_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                    ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                    char *err, size_t errlen) {
    if (!ds4_env_flag("DS4_METAL_MISTRAL5_BATCH_SPEC", true) ||
        !ds4_env_flag("DS4_METAL_MISTRAL5_BATCH_ROWS", true))
        return DS4_BATCH_ROWS_REFUSED;
    if (!items || count < 2 || count > (int)DS4_SESSION_BATCH_ROWS || !e || !accepted ||
        !n_accepted || stride < 2 || e->backend != DS4_BACKEND_METAL || !e->glm_mtp ||
        g_m5_mtp_layers == 0u || e->ssd_streaming || e->tp.active ||
        e->distributed.role != DS4_DISTRIBUTED_NONE || m5_prof_on() || m5_prof_sync_on())
        return DS4_BATCH_ROWS_REFUSED;

    ds4_mistral5_gpu_graph *o = items[0].session ? items[0].session->m5_graph : NULL;
    if (!o) return DS4_BATCH_ROWS_REFUSED;
    const uint32_t max_total_rows = o->cap_tokens < M5_WIDE_MAX_ROWS ? o->cap_tokens : M5_WIDE_MAX_ROWS;
    if (max_total_rows < (uint32_t)count * 2u) return DS4_BATCH_ROWS_REFUSED;

    int full_max_depth = e->mtp_draft_tokens > 1 ? e->mtp_draft_tokens : 6;
    const char *depth_env = getenv("M5_SPEC_DEPTH");
    const bool has_depth_env = depth_env && depth_env[0];
    if (has_depth_env) full_max_depth = atoi(depth_env);
    if (full_max_depth > (int)(M5_SPEC_MAX_T - 1u)) full_max_depth = (int)(M5_SPEC_MAX_T - 1u);
    if (full_max_depth < 1) return DS4_BATCH_ROWS_REFUSED;

    ds4_mistral5_gpu_graph *gs[DS4_SESSION_BATCH_ROWS];
    int depth_i[DS4_SESSION_BATCH_ROWS];
    bool sampled_i[DS4_SESSION_BATCH_ROWS];
    bool any_sampled = false;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid ||
            s->block_limit != NULL || !s->m5_graph_ready || !g || g->imatrix_active || !g->mtp_enabled ||
            g->pos != (uint32_t)s->checkpoint.len || g->pos == 0u || g->pos + 1u >= g->ctx_cap ||
            !g->mtp_last_valid || g->mtp_primed_pos != g->pos - 1u ||
            (o->ws && g->ctx_cap > o->ws->ctx_cap) || (!o->ws && g->ctx_cap > o->ctx_cap) ||
            items[i].token < 0 || (uint32_t)items[i].token >= DS4_N_VOCAB)
            return DS4_BATCH_ROWS_REFUSED;
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) return DS4_BATCH_ROWS_REFUSED;
        }
        const ds4_spec_sampling *sp = s->spec_sampling;
        sampled_i[i] = sp && sp->rng && sp->temperature > 0.0f && e->dspark_exact_sampling;
        if (sp && sp->temperature > 0.0f && !sampled_i[i]) return DS4_BATCH_ROWS_REFUSED;
        if (sampled_i[i]) any_sampled = true;
        int d = full_max_depth;
        if (!has_depth_env && m5_mtp_adapt_depth_on() && g->last_adapt_depth >= 1u &&
            (int)g->last_adapt_depth < d)
            d = (int)g->last_adapt_depth;
        const int room = (int)(g->ctx_cap - g->pos) - 1;
        if (d > stride - 1) d = stride - 1;
        if (d > room) d = room;
        if ((uint32_t)d > g->cap_tokens) d = (int)g->cap_tokens;
        if (d < 1) return DS4_BATCH_ROWS_REFUSED;
        gs[i] = g;
        depth_i[i] = d;
    }

    uint32_t sum_rows = 0u;
    for (int i = 0; i < count; i++) sum_rows += (uint32_t)(1 + depth_i[i]);
    while (sum_rows > max_total_rows) {
        int best = -1;
        for (int i = 0; i < count; i++) {
            if (depth_i[i] > 1 && (best < 0 || depth_i[i] > depth_i[best])) best = i;
        }
        if (best < 0) return DS4_BATCH_ROWS_REFUSED;
        depth_i[best]--;
        sum_rows--;
    }

    int max_d = 0;
    for (int i = 0; i < count; i++) if (depth_i[i] > max_d) max_d = depth_i[i];
    if ((uint64_t)(max_d + 1) * (uint64_t)count * sizeof(int32_t) > ds4_gpu_tensor_bytes(o->mtp_tok_ids))
        return DS4_BATCH_ROWS_REFUSED;

    for (int i = 0; i < count; i++) {
        if (!m5_ws_claim(gs[i]->ws, NULL) || !m5_flush_keep_session(items[i].session, gs[i])) {
            if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: flush failed");
            return 1;
        }
        gs[i]->last_spec_snap_count = 0u;
    }

    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD;
    const uint32_t V = DS4_N_VOCAB;
    const ds4_draft_head *sub_head = m5_draft_head_sub(o, e);
    ds4_gpu_tensor *q4_head = sub_head ? NULL : m5_draft_head_q4(o, e);

    int32_t init_toks[DS4_SESSION_BATCH_ROWS];
    for (int i = 0; i < count; i++) init_toks[i] = (int32_t)items[i].token;
    bool ok = ds4_gpu_tensor_write(o->mtp_tok_ids, 0, init_toks, (uint64_t)count * sizeof(int32_t)) != 0;
    if (ok && !ds4_gpu_commands_active()) ok = ds4_gpu_begin_commands() != 0;

    const uint32_t prev_exact = ds4_gpu_verify_rows_exact();
    if ((uint32_t)count <= M5_SPEC_MAX_T && (uint32_t)count > prev_exact)
        ds4_gpu_set_verify_rows_exact((uint32_t)count);

    for (int k = 0; ok && k < max_d; k++) {
        uint32_t p_u[DS4_SESSION_BATCH_ROWS];
        for (int i = 0; i < count; i++) {
            const uint32_t p = gs[i]->pos - 1u + (uint32_t)k;
            p_u[i] = p < gs[i]->ctx_cap ? p : gs[i]->ctx_cap - 1u;
        }
        if (k == 0) {
            for (int i = 0; ok && i < count; i++) {
                ok = ds4_gpu_tensor_copy(o->xn, (uint64_t)i * E * sizeof(float),
                                         gs[i]->mtp_last, 0, (uint64_t)E * sizeof(float)) != 0;
            }
        } else {
            ok = ds4_gpu_tensor_copy(o->xn, 0, o->mtp_h, 0, (uint64_t)count * E * sizeof(float)) != 0;
        }
        ds4_gpu_tensor *t_in = ok
            ? ds4_gpu_tensor_view(o->mtp_tok_ids, (uint64_t)k * (uint64_t)count * sizeof(int32_t),
                                  (uint64_t)count * sizeof(int32_t))
            : NULL;
        ds4_gpu_tensor *t_out = ok
            ? ds4_gpu_tensor_view(o->mtp_tok_ids, (uint64_t)(k + 1) * (uint64_t)count * sizeof(int32_t),
                                  (uint64_t)count * sizeof(int32_t))
            : NULL;
        ok = ok && t_in && t_out &&
             m5_mtp_step_batch_gpu(o, m, w, gs, p_u, (uint32_t)count, t_in, o->xn,
                                   sub_head, q4_head, t_out);
        ds4_gpu_tensor_free(t_in);
        ds4_gpu_tensor_free(t_out);
    }
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    ds4_gpu_set_verify_rows_exact(prev_exact);

    int32_t drafted_grid[M5_SPEC_MAX_T * DS4_SESSION_BATCH_ROWS];
    if (ok) {
        ok = ds4_gpu_tensor_read(o->mtp_tok_ids, (uint64_t)count * sizeof(int32_t), drafted_grid,
                                 (uint64_t)max_d * (uint64_t)count * sizeof(int32_t)) != 0;
    }
    if (!ok) {
        if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: draft failed");
        return 1;
    }

    int32_t drafts[DS4_SESSION_BATCH_ROWS][M5_SPEC_MAX_T];
    int nd[DS4_SESSION_BATCH_ROWS];
    uint32_t span_row0[DS4_SESSION_BATCH_ROWS], span_len[DS4_SESSION_BATCH_ROWS], pos_u[DS4_SESSION_BATCH_ROWS];
    int32_t verify_toks[M5_WIDE_MAX_ROWS];
    uint32_t total_rows = 0u;
    for (int i = 0; i < count; i++) {
        const ds4_decode_mask mask = masks ? masks[i] : (ds4_decode_mask){ .eos_token = -1 };
        int got = 0;
        for (int k = 0; k < depth_i[i]; k++) {
            const int32_t dt = drafted_grid[k * count + i];
            if (dt < 0 || (uint32_t)dt >= V) break;
            if (mask.exclude_stop && ds4_token_is_stop_for_think_mode(e, dt, mask.think_mode)) break;
            drafts[i][got++] = dt;
            if (!mask.exclude_stop && mask.eos_token >= 0 && dt == mask.eos_token) break;
        }
        nd[i] = got;
        span_row0[i] = total_rows;
        span_len[i] = (uint32_t)(1 + got);
        pos_u[i] = gs[i]->pos;
        verify_toks[total_rows++] = (int32_t)items[i].token;
        for (int k = 0; k < got; k++) verify_toks[total_rows++] = drafts[i][k];
    }

    ok = ds4_gpu_tensor_write(o->tok_ids, 0, verify_toks, (uint64_t)total_rows * sizeof(int32_t)) != 0;
    if (ok) ok = ds4_gpu_begin_commands() != 0;
    const uint32_t prev_exact2 = ds4_gpu_verify_rows_exact();
    if (total_rows <= M5_SPEC_MAX_T && total_rows > prev_exact2)
        ds4_gpu_set_verify_rows_exact(total_rows);
    if (ok) {
        ok = m5_batch_rows_step(o, e, total_rows, gs, pos_u, span_row0, span_len,
                                (uint32_t)count, true, true, !any_sampled, false);
    }
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    ds4_gpu_set_verify_rows_exact(prev_exact2);
    if (!ok) {
        if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: verify failed");
        return 1;
    }

    int32_t verify_am[M5_WIDE_MAX_ROWS];
    if (!any_sampled) {
        if (ds4_gpu_tensor_read(o->verify_argmax, 0, verify_am,
                                (uint64_t)total_rows * sizeof(int32_t)) == 0) {
            if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: argmax read failed");
            return 1;
        }
    }

    int n_acc[DS4_SESSION_BATCH_ROWS];
    int bonus_i[DS4_SESSION_BATCH_ROWS];
    int repl_i[DS4_SESSION_BATCH_ROWS];
    float *samp_buf = any_sampled ? xmalloc((size_t)M5_SPEC_MAX_T * (size_t)V * sizeof(float)) : NULL;
    const uint64_t v_bytes = (uint64_t)V * sizeof(float);
    for (int i = 0; ok && i < count; i++) {
        ds4_session *s = items[i].session;
        const uint32_t r0 = span_row0[i], len = span_len[i];
        int n = 1, bonus = -1, repl = -1;
        if (!sampled_i[i]) {
            if (any_sampled) {
                if (ds4_gpu_tensor_read(o->logits, (uint64_t)r0 * v_bytes, samp_buf,
                                        (uint64_t)len * v_bytes) == 0) {
                    ok = false;
                    break;
                }
                for (int k = 0; k < nd[i]; k++) {
                    const float *row = samp_buf + (size_t)k * V;
                    uint32_t am = 0u;
                    for (uint32_t v = 1u; v < V; v++) if (row[v] > row[am]) am = v;
                    if ((int32_t)am == drafts[i][k]) n++;
                    else break;
                }
                const float *last_row = samp_buf + (size_t)(n - 1) * V;
                uint32_t bam = 0u;
                for (uint32_t v = 1u; v < V; v++) if (last_row[v] > last_row[bam]) bam = v;
                bonus = (int)bam;
                memcpy(s->logits, last_row, (size_t)v_bytes);
            } else {
                for (int k = 0; k < nd[i]; k++) {
                    if (verify_am[r0 + (uint32_t)k] == drafts[i][k]) n++;
                    else break;
                }
                bonus = (int)verify_am[r0 + (uint32_t)(n - 1)];
                if (ds4_gpu_tensor_read(o->logits, (uint64_t)(r0 + (uint32_t)(n - 1)) * v_bytes,
                                        s->logits, v_bytes) == 0) {
                    ok = false;
                    break;
                }
            }
        } else {
            const ds4_spec_sampling *sp = s->spec_sampling;
            if (ds4_gpu_tensor_read(o->logits, (uint64_t)r0 * v_bytes, samp_buf,
                                    (uint64_t)len * v_bytes) == 0) {
                ok = false;
                break;
            }
            if (!s->sample_probs) s->sample_probs = xmalloc((size_t)V * sizeof(s->sample_probs[0]));
            for (int k = 0; k < nd[i]; k++) {
                if (!sample_build_probabilities(samp_buf + (size_t)k * V, V, sp->temperature,
                                                sp->top_k, sp->top_p, sp->min_p, s->sample_probs)) {
                    ok = false;
                    break;
                }
                if (speculative_point_accept(s->sample_probs[drafts[i][k]], 1.0f, sp->rng)) {
                    n++;
                } else {
                    repl = speculative_point_replacement(s, drafts[i][k], sp->rng);
                    if (repl < 0) ok = false;
                    break;
                }
            }
            if (!ok) break;
            memcpy(s->logits, samp_buf + (size_t)(n - 1) * V, (size_t)v_bytes);
        }
        n_acc[i] = n;
        bonus_i[i] = bonus;
        repl_i[i] = repl;
    }
    free(samp_buf);
    if (!ok) {
        if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: judge failed");
        return 1;
    }

    int32_t prime_toks[M5_WIDE_MAX_ROWS];
    uint32_t prime_off[DS4_SESSION_BATCH_ROWS];
    uint32_t n_prime_total = 0u;
    for (int i = 0; i < count; i++) {
        prime_off[i] = n_prime_total;
        for (int k = 0; k < n_acc[i] - 1; k++) prime_toks[n_prime_total++] = drafts[i][k];
    }
    if (n_prime_total > 0u) {
        ok = ds4_gpu_tensor_write(o->mtp_tok_ids, 0, prime_toks,
                                  (uint64_t)n_prime_total * sizeof(int32_t)) != 0;
    }
    if (ok) ok = ds4_gpu_begin_commands() != 0;
    for (int i = 0; ok && i < count; i++) {
        ds4_mistral5_gpu_graph *gu = gs[i];
        const uint32_t r0 = span_row0[i], len = span_len[i], n = (uint32_t)n_acc[i];
        ok = ds4_gpu_tensor_copy(gu->mtp_last, 0, o->xn,
                                 (uint64_t)(r0 + n - 1u) * E * sizeof(float),
                                 (uint64_t)E * sizeof(float)) != 0;
        if (ok && n < len) ok = m5_spec_restore_snap(gu, n - 1u);
        if (ok && n >= 2u) {
            ds4_gpu_tensor *pt = ds4_gpu_tensor_view(o->mtp_tok_ids,
                                                     (uint64_t)prime_off[i] * sizeof(int32_t),
                                                     (uint64_t)(n - 1u) * sizeof(int32_t));
            ds4_gpu_tensor *ph = ds4_gpu_tensor_view(o->xn, (uint64_t)r0 * E * sizeof(float),
                                                     (uint64_t)(n - 1u) * E * sizeof(float));
            ok = pt && ph && m5_mtp_prime_gpu(gu, m, w, pos_u[i], pt, ph, n - 1u);
            ds4_gpu_tensor_free(pt);
            ds4_gpu_tensor_free(ph);
        }
    }
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    if (!ok) {
        if (err && errlen) snprintf(err, errlen, "mistral5 batch spec: rollback/prime failed");
        return 1;
    }

    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        ds4_mistral5_gpu_graph *gu = gs[i];
        const int n = n_acc[i];
        const uint32_t kept = (uint32_t)(n - 1);
        gu->adapt_hist[gu->adapt_at & 3u] = kept;
        gu->adapt_at++;
        if (!has_depth_env && m5_mtp_adapt_depth_on()) {
            gu->last_adapt_depth = (uint32_t)m5_mtp_adapt_depth(gu, depth_i[i], kept, full_max_depth);
        } else {
            gu->last_adapt_depth = (uint32_t)full_max_depth;
        }
        gu->pos = pos_u[i] + (uint32_t)n;
        gu->mtp_primed_pos = gu->pos - 1u;
        gu->mtp_last_valid = true;
        gu->predraft_valid = false;
        gu->keep_pending = false;
        gu->last_spec_pos0 = pos_u[i];
        gu->last_spec_snap_count = 0u;
        gu->draft_cycles++;
        gu->draft_proposed += (uint64_t)nd[i];
        for (int k = 0; k < n; k++) {
            const int at = k == 0 ? items[i].token : drafts[i][k - 1];
            accepted[i * stride + k] = at;
            token_vec_push(&s->checkpoint, at);
        }
        for (int k = n; k < stride; k++) accepted[i * stride + k] = -1;
        n_accepted[i] = n;
        s->checkpoint_valid = true;
        s->logits_behind = false;
        s->mtp_draft_valid = false;
        ds4_session_discard_deferred_logits(s);
        if (!sampled_i[i] && bonus_i[i] >= 0 && (uint32_t)bonus_i[i] < V) {
            s->batch_argmax_valid = true;
            s->batch_argmax_token = bonus_i[i];
        }
        if (repl_i[i] >= 0) ds4_spec_hold_next(s, repl_i[i]);
    }
    return 0;
}

static int m5_family_set_power(ds4_session *s, int power_percent) {
    if (s && s->engine) s->engine->power_percent = power_percent;
    return 0;
}
#else
static bool mistral5_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    (void)items; (void)count; (void)e;
    return false;
}

static bool mistral5_batch_encode(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                  const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
                                  ds4_batch_paths *paths) {
    (void)items; (void)count; (void)e; (void)prefill; (void)prefill_prompt; (void)prefill_rows; (void)paths;
    return false;
}

static bool mistral5_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
                                       ds4_session *prefill, const ds4_batch_paths *paths) {
    (void)items; (void)count; (void)e; (void)prefill; (void)paths;
    return false;
}

static void mistral5_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated,
                                     const ds4_batch_paths *paths) {
    (void)s; (void)pos; (void)dense_updated; (void)paths;
}

static int mistral5_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                    ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                    char *err, size_t errlen) {
    (void)items; (void)masks; (void)count; (void)e; (void)accepted; (void)stride; (void)n_accepted;
    (void)err; (void)errlen;
    return DS4_BATCH_ROWS_REFUSED;
}
#endif

static void m5_span_add(ds4_model_map_span_vec *spans, uint64_t lo, uint64_t len, bool isolate) {
    if (!len) return;
    model_map_span_vec_append(spans, lo, lo + len, isolate);
    if (len > spans->max_tensor_bytes) spans->max_tensor_bytes = len;
}

static void m5_span_tensor(ds4_model_map_span_vec *spans, const ds4_tensor *t) {
    if (t && t->bytes) m5_span_add(spans, t->abs_offset, t->bytes, false);
}

static bool mistral5_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard) {
    (void)tp_shard;
#ifdef DS4_HAS_MISTRAL5_GPU
    g_m5_tp_plan_world = opt->tp.role == DS4_TP_NONE ? 0u
        : opt->tp.role == DS4_TP_WORKER ? (opt->tp.workers ? opt->tp.workers : 2u)
        : ds4_tp_world_size(&opt->tp);
    const uint32_t gdp_align = m5_tp_gdp_head_align(e ? &e->weights : NULL);
    const uint32_t attn_align = m5_tp_attn_head_align(e ? &e->weights : NULL);
    const uint32_t d_align = m5_tp_ffn_align(e ? &e->weights : NULL, 1u);
    const uint32_t s_align = m5_tp_ffn_align(e ? &e->weights : NULL, 2u);
    g_m5_tp_gdp_split = ds4_env_flag("DS4_M5_TP_GDP_SPLIT", true) &&
        g_m5_tp_plan_world >= 2u && g_m5_v_heads >= g_m5_tp_plan_world * gdp_align;
    g_m5_tp_attn_split = ds4_env_flag("DS4_M5_TP_ATTN_SPLIT", true) &&
        g_m5_tp_plan_world >= 2u && DS4_N_HEAD >= g_m5_tp_plan_world * attn_align;
    g_m5_tp_ffn_split = ds4_env_flag("DS4_M5_TP_FFN_SPLIT", true) &&
        g_m5_tp_plan_world >= 2u &&
        DS4_N_FF_DENSE >= g_m5_tp_plan_world * d_align &&
        g_ds4_shape.n_ff_shared >= g_m5_tp_plan_world * s_align;
    const ds4_tensor *out_w = e ? e->weights.output : NULL;
    const bool vocab_quant_ok = e && !e->ssd_streaming && e->backend == DS4_BACKEND_METAL &&
        out_w && out_w->dim[1] == DS4_N_VOCAB && out_w->bytes > 0u &&
        (out_w->bytes % out_w->dim[1]) == 0u;
    g_m5_tp_vocab_split = ds4_env_flag("DS4_M5_TP_VOCAB_SPLIT", true) &&
        vocab_quant_ok && g_m5_tp_plan_world >= 2u;
    g_m5_tp_opt = m5_tp_opt_env_on() && g_m5_tp_plan_world >= 2u;
    g_m5_tp_prefill_bf16 = ds4_env_flag("DS4_M5_TP_PREFILL_BF16", true) &&
        g_m5_tp_plan_world >= 2u;
#else
    (void)e; (void)opt;
#endif
    return true;
}

static bool mistral5_tp_shard_spans(const ds4_weights *w, const ds4_model *m, int rank, uint32_t world,
                                    ds4_model_map_span_vec *spans) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (!w || !m || !spans || world < 2u || world > 8u || rank < 0 || rank >= (int)world) return false;
    memset(spans, 0, sizeof(*spans));
    const uint32_t trunk = mistral5_main_blocks();
    uint32_t gdp_h0 = 0u, gdp_nh = g_m5_v_heads;
    uint32_t q_h0 = 0u, q_nh = DS4_N_HEAD;
    uint32_t dense_c0 = 0u, dense_nc = DS4_N_FF_DENSE;
    uint32_t shared_c0 = 0u, shared_nc = g_ds4_shape.n_ff_shared;
    if (g_m5_tp_gdp_split)
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, g_m5_v_heads, m5_tp_gdp_head_align(w),
                                     &gdp_h0, &gdp_nh);
    if (g_m5_tp_attn_split)
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_HEAD, m5_tp_attn_head_align(w),
                                     &q_h0, &q_nh);
    if (g_m5_tp_ffn_split) {
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, DS4_N_FF_DENSE, m5_tp_ffn_align(w, 1u),
                                     &dense_c0, &dense_nc);
        ds4_tp_dense_split_by_shares((uint32_t)rank, world, g_ds4_shape.n_ff_shared, m5_tp_ffn_align(w, 2u),
                                     &shared_c0, &shared_nc);
    }
    m5_span_tensor(spans, w->token_embd);
    for (uint32_t il = 0u; il < trunk; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        m5_span_tensor(spans, l->attn_norm);
        m5_span_tensor(spans, l->m5_attn_wide_read);
        m5_span_tensor(spans, l->m5_attn_wide_write);
        m5_span_tensor(spans, l->m5_attn_wide_retention);
        if (mistral5_mixer_kind(il) == 1u) {
            if (g_m5_tp_gdp_split) {
                const uint64_t qd = (uint64_t)g_m5_qk_dim, kd = qd * g_m5_householder;
                const uint64_t vd = (uint64_t)g_m5_v_dim * g_m5_householder, od = g_m5_v_dim;
                m5_span_add(spans, l->m5_gdp_wq->abs_offset + (uint64_t)gdp_h0 * qd * m5_tp_row_bytes(l->m5_gdp_wq),
                            (uint64_t)gdp_nh * qd * m5_tp_row_bytes(l->m5_gdp_wq), false);
                m5_span_add(spans, l->m5_gdp_wk->abs_offset + (uint64_t)gdp_h0 * kd * m5_tp_row_bytes(l->m5_gdp_wk),
                            (uint64_t)gdp_nh * kd * m5_tp_row_bytes(l->m5_gdp_wk), false);
                m5_span_add(spans, l->m5_gdp_wv->abs_offset + (uint64_t)gdp_h0 * vd * m5_tp_row_bytes(l->m5_gdp_wv),
                            (uint64_t)gdp_nh * vd * m5_tp_row_bytes(l->m5_gdp_wv), false);
                m5_span_add(spans, l->m5_gdp_wo_gate->abs_offset + (uint64_t)gdp_h0 * od * m5_tp_row_bytes(l->m5_gdp_wo_gate),
                            (uint64_t)gdp_nh * od * m5_tp_row_bytes(l->m5_gdp_wo_gate), false);
                m5_span_add(spans, l->m5_gdp_w_decay->abs_offset + (uint64_t)gdp_h0 * m5_tp_row_bytes(l->m5_gdp_w_decay),
                            (uint64_t)gdp_nh * m5_tp_row_bytes(l->m5_gdp_w_decay), false);
                m5_span_add(spans, l->m5_gdp_w_beta->abs_offset + (uint64_t)gdp_h0 * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_w_beta),
                            (uint64_t)gdp_nh * g_m5_householder * m5_tp_row_bytes(l->m5_gdp_w_beta), false);
            } else {
                m5_span_tensor(spans, l->m5_gdp_wq);
                m5_span_tensor(spans, l->m5_gdp_wk);
                m5_span_tensor(spans, l->m5_gdp_wv);
                m5_span_tensor(spans, l->m5_gdp_wo_gate);
                m5_span_tensor(spans, l->m5_gdp_w_decay);
                m5_span_tensor(spans, l->m5_gdp_w_beta);
            }
            m5_span_tensor(spans, l->m5_gdp_wo);
            m5_span_tensor(spans, l->m5_gdp_q_conv);
            m5_span_tensor(spans, l->m5_gdp_k_conv);
            m5_span_tensor(spans, l->m5_gdp_v_conv);
            m5_span_tensor(spans, l->m5_gdp_a_log);
            m5_span_tensor(spans, l->m5_gdp_dt_bias);
            m5_span_tensor(spans, l->m5_gdp_o_norm);
        } else {
            if (g_m5_tp_attn_split && l->attn_q) {
                const uint64_t qrb = m5_tp_row_bytes(l->attn_q);
                m5_span_add(spans, l->attn_q->abs_offset + (uint64_t)q_h0 * DS4_N_HEAD_DIM * qrb,
                            (uint64_t)q_nh * DS4_N_HEAD_DIM * qrb, false);
            } else {
                m5_span_tensor(spans, l->attn_q);
            }
            m5_span_tensor(spans, l->attn_k);
            m5_span_tensor(spans, l->attn_v);
            m5_span_tensor(spans, l->attn_output);
            m5_span_tensor(spans, l->m5_indexer_q_input_norm);
            m5_span_tensor(spans, l->m5_indexer_q_input_norm_b);
            m5_span_tensor(spans, l->m5_indexer_wq_b);
            m5_span_tensor(spans, l->m5_indexer_wk);
            m5_span_tensor(spans, l->indexer_k_norm);
            m5_span_tensor(spans, l->indexer_k_norm_b);
            m5_span_tensor(spans, l->m5_indexer_weights_proj);
        }
        const uint32_t ffn = mistral5_ffn_kind(il);
        if (ffn != 0u) {
            m5_span_tensor(spans, l->ffn_norm);
            m5_span_tensor(spans, l->m5_ffn_wide_read);
            m5_span_tensor(spans, l->m5_ffn_wide_write);
            m5_span_tensor(spans, l->m5_ffn_wide_retention);
        }
        if (ffn == 1u) {
            if (g_m5_tp_ffn_split && l->m5_ffn_w1) {
                const uint64_t rb = m5_tp_row_bytes(l->m5_ffn_w1);
                m5_span_add(spans, l->m5_ffn_w1->abs_offset + (uint64_t)dense_c0 * rb,
                            (uint64_t)dense_nc * rb, false);
            } else {
                m5_span_tensor(spans, l->m5_ffn_w1);
            }
            m5_span_tensor(spans, l->m5_ffn_w2);
        } else if (ffn == 2u) {
            m5_span_tensor(spans, l->m5_shortcut_read);
            m5_span_tensor(spans, l->m5_moe_shortcut_norm);
            m5_span_tensor(spans, l->ffn_gate_inp);
            m5_span_tensor(spans, l->ffn_exp_probs_b);
            m5_span_tensor(spans, l->ffn_latent_down);
            m5_span_tensor(spans, l->ffn_latent_up);
            m5_span_tensor(spans, l->m5_moe_routed_norm);
            if (g_m5_tp_ffn_split && l->m5_moe_shared_w1) {
                const uint64_t rb = m5_tp_row_bytes(l->m5_moe_shared_w1);
                m5_span_add(spans, l->m5_moe_shared_w1->abs_offset + (uint64_t)shared_c0 * rb,
                            (uint64_t)shared_nc * rb, false);
            } else {
                m5_span_tensor(spans, l->m5_moe_shared_w1);
            }
            m5_span_tensor(spans, l->m5_moe_shared_w2);
            const ds4_tensor *exps[2] = { l->m5_moe_experts_w1, l->m5_moe_experts_w2 };
            for (int t = 0; t < 2; t++) {
                const ds4_tensor *x = exps[t];
                if (!x || x->ndim != 3 || x->dim[2] < 2) continue;
                const uint64_t ebytes = m5_expert_slice_bytes(x);
                uint32_t first32 = 0u, owned32 = 0u;
                ds4_tp_expert_map_range((uint32_t)rank, world, (uint32_t)x->dim[2], &first32, &owned32);
                m5_span_add(spans, x->abs_offset + (uint64_t)first32 * ebytes,
                            (uint64_t)owned32 * ebytes, true);
            }
        }
    }
    m5_span_tensor(spans, w->output_norm);
    m5_span_tensor(spans, w->m5_output_wide_read);
    if (w->output) {
        if (rank == 0 || g_m5_tp_vocab_split || ds4_env_flag("DS4_TP_WORKER_HEAD", false)) {
            m5_span_tensor(spans, w->output);
        }
    }
    if (rank == 0 && g_m5_mtp_layers != 0u && trunk < DS4_N_LAYER) {
        m5_span_tensor(spans, w->m5_mtp_eh_proj);
        m5_span_tensor(spans, w->m5_mtp_enorm);
        m5_span_tensor(spans, w->m5_mtp_hnorm);
        m5_span_tensor(spans, w->m5_mtp_norm);
        for (uint32_t il = trunk; il < DS4_N_LAYER; il++) {
            const ds4_layer_weights *l = &w->layer[il];
            m5_span_tensor(spans, l->attn_norm);
            m5_span_tensor(spans, l->attn_q);
            m5_span_tensor(spans, l->attn_k);
            m5_span_tensor(spans, l->attn_v);
            m5_span_tensor(spans, l->attn_output);
            m5_span_tensor(spans, l->m5_indexer_q_input_norm);
            m5_span_tensor(spans, l->m5_indexer_q_input_norm_b);
            m5_span_tensor(spans, l->m5_indexer_wq_b);
            m5_span_tensor(spans, l->m5_indexer_wk);
            m5_span_tensor(spans, l->indexer_k_norm);
            m5_span_tensor(spans, l->indexer_k_norm_b);
            m5_span_tensor(spans, l->m5_indexer_weights_proj);
            m5_span_tensor(spans, l->ffn_norm);
            m5_span_tensor(spans, l->m5_moe_shortcut_norm);
            m5_span_tensor(spans, l->ffn_gate_inp);
            m5_span_tensor(spans, l->ffn_exp_probs_b);
            m5_span_tensor(spans, l->ffn_latent_down);
            m5_span_tensor(spans, l->ffn_latent_up);
            m5_span_tensor(spans, l->m5_moe_routed_norm);
            m5_span_tensor(spans, l->m5_moe_shared_w1);
            m5_span_tensor(spans, l->m5_moe_shared_w2);
            m5_span_tensor(spans, l->m5_moe_experts_w1);
            m5_span_tensor(spans, l->m5_moe_experts_w2);
        }
    }
    return model_map_span_vec_finish(spans);
#else
    (void)w; (void)m; (void)rank; (void)world; (void)spans;
    return false;
#endif
}

static int mistral5_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                            char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (!e || !tp) {
        if (err && errlen) snprintf(err, errlen, "mistral5: invalid tp bind context");
        return 0;
    }
    const uint32_t world = ds4_tp_world(tp);
    const uint32_t rank = (uint32_t)e->tp.rank;
    uint32_t first = 0u, count = 0u;
    ds4_tp_expert_map_range(rank, world, DS4_N_EXPERT, &first, &count);
    g_m5_tp_window_first = first;
    g_m5_tp_window_count = count;
    ds4_gpu_core_moe_set_expert_window(first, count);
    ds4_tp_splits_add(splits, splits_cap, "Mistral 5 routed experts");
    if (g_m5_tp_gdp_split) ds4_tp_splits_add(splits, splits_cap, "GDP heads");
    if (g_m5_tp_attn_split) ds4_tp_splits_add(splits, splits_cap, "MQA query heads");
    if (g_m5_tp_ffn_split) ds4_tp_splits_add(splits, splits_cap, "dense and shared FFN");
    if (g_m5_tp_opt) {
        ds4_tp_set_payload_i64(tp, 1u << DS4_TP_GATE_FFN);
        ds4_tp_splits_add(splits, splits_cap, "folded exact FFN gate");
    }
    if (g_m5_tp_vocab_split) {
        e->tp.vocab_reduced = true;
        ds4_tp_splits_add(splits, splits_cap, "vocabulary by rows");
    }
    if (g_m5_tp_prefill_bf16) ds4_tp_splits_add(splits, splits_cap, "BF16 prefill allreduce");
    return 1;
#else
    (void)e; (void)tp; (void)splits; (void)splits_cap;
    if (err && errlen) snprintf(err, errlen, "mistral5: tensor parallel requires Metal");
    return 0;
#endif
}

static void mistral5_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step, uint32_t *per_token,
                                      uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    uint32_t total = 0u;
    const uint32_t trunk = mistral5_main_blocks();
    for (uint32_t il = 0u; il < trunk; il++) {
        const uint32_t mix = mistral5_mixer_kind(il);
        const uint32_t ffn = mistral5_ffn_kind(il);
#ifdef DS4_HAS_MISTRAL5_GPU
        const bool mix_split = (mix == 1u && g_m5_tp_gdp_split) || (mix == 2u && g_m5_tp_attn_split);
        const bool ffn_split = g_m5_tp_ffn_split;
        const bool folded_opt = g_m5_tp_opt;
#else
        (void)mix;
        const bool mix_split = false;
        const bool ffn_split = false;
        const bool folded_opt = false;
#endif
        if (mix_split) {
            const uint32_t a = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN;
            mask[a / 64u] |= UINT64_C(1) << (a % 64u);
            total++;
        }
        if (ffn == 2u) {
            const uint32_t f = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
            mask[f / 64u] |= UINT64_C(1) << (f % 64u);
            total++;
            if (ffn_split && !folded_opt) {
                const uint32_t s = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_SELECT;
                mask[s / 64u] |= UINT64_C(1) << (s % 64u);
                total++;
            }
        } else if (ffn == 1u && ffn_split) {
            const uint32_t f = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
            mask[f / 64u] |= UINT64_C(1) << (f % 64u);
            total++;
        }
    }
    *start = 0u;
    *step = 1u;
    *per_token = total;
}

static bool mistral5_tp_attention_cut(const ds4_engine *e, uint32_t rank, uint32_t world,
                                      uint32_t *head0, uint32_t *n_heads, uint32_t *total, uint32_t *block) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (!g_m5_tp_attn_split || world < 2u || rank >= world) return false;
    const uint32_t align = m5_tp_attn_head_align(e ? &e->weights : NULL);
    ds4_tp_dense_split_by_shares(rank, world, DS4_N_HEAD, align, head0, n_heads);
    *total = DS4_N_HEAD;
    *block = align;
    return true;
#else
    (void)e; (void)rank; (void)world; (void)head0; (void)n_heads; (void)total; (void)block;
    return false;
#endif
}

static bool mistral5_tp_vocab_split_now(const ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return g_m5_tp_vocab_split && s && s->tp_plain_eval && s->m5_graph &&
           s->m5_graph->tp_world >= 2u && s->m5_graph->tp_vocab_nv != 0u;
#else
    (void)s;
    return false;
#endif
}

static const char *mistral5_tp_leader_alone_refused(const ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    const uint32_t w = g ? (g->tp_bound_world ? g->tp_bound_world : g->tp_world) : 0u;
    if (w < 2u) return "a world of one";
    if (g->tp_bound_world ? g->tp_bound_gdp : g->tp_gdp)
        return "the leader holds only its own GDP heads";
    if (g->tp_bound_world ? g->tp_bound_ffn : g->tp_ffn)
        return "the leader holds only its own FFN columns";
    if (g->tp_bound_world ? g->tp_bound_attn : g->tp_attn)
        return "the leader holds only its own MQA query heads";
    return ds4_tp_leader_expert_window_refused(w);
#else
    (void)s;
    return "mistral5 requires Metal";
#endif
}

static bool mistral5_tp_leader_alone(ds4_session *s, bool on) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g) return false;
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_gdp = g->tp_gdp;
        g->tp_bound_attn = g->tp_attn;
        g->tp_bound_ffn = g->tp_ffn;
        g->tp_bound_vocab_slice = g->tp_vocab_slice;
        g->tp_world = 0u;
        g->tp_gdp = false;
        g->tp_attn = false;
        g->tp_ffn = false;
        g->tp_vocab_slice = false;
        return true;
    }
    if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_gdp = g->tp_bound_gdp;
        g->tp_attn = g->tp_bound_attn;
        g->tp_ffn = g->tp_bound_ffn;
        g->tp_vocab_slice = g->tp_bound_vocab_slice;
        g->tp_bound_world = 0u;
        return true;
    }
    return false;
#else
    (void)s; (void)on;
    return false;
#endif
}

static uint32_t mistral5_tp_lockstep_min_rows(void) {
    return 2u;
}

static int mistral5_tp_worker_cycle(ds4_session *s, int token, int limit, char *err, size_t errlen) {
    (void)s; (void)token; (void)limit; (void)err; (void)errlen;
    return -2;
}

#ifdef DS4_HAS_MISTRAL5_GPU
static bool m5_tp_worker_run(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!g || !s->m5_graph_ready || n == 0u || n > M5_SPEC_MAX_T || pos + n > g->ctx_cap) return false;
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) return false;
    int32_t toks[M5_SPEC_MAX_T];
    for (uint32_t i = 0u; i < n; i++) toks[i] = (int32_t)tokens[i];
    g->pos = pos;
    g->last_spec_snap_count = 0u;
    bool tp_window = false;
    if (!m5_tp_window_begin(g, n, 0u, mistral5_main_blocks() - 1u, &tp_window)) return false;
    const uint32_t prev_exact = ds4_gpu_verify_rows_exact();
    if (M5_SPEC_MAX_T > prev_exact) ds4_gpu_set_verify_rows_exact(M5_SPEC_MAX_T);
    bool ok = ds4_gpu_tensor_write(g->tok_ids, 0, toks, (uint64_t)n * sizeof(int32_t)) != 0 &&
              ds4_gpu_begin_commands() != 0 &&
              m5_forward_tokens_inner(g, &s->engine->model, &s->engine->weights, n,
                                      NULL, NULL, -1, false, false, n - 1u);
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    ds4_gpu_set_verify_rows_exact(prev_exact);
    if (!m5_tp_window_end(tp_window)) ok = false;
    return ok;
}

static bool m5_tp_worker_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran) {
    ds4_mistral5_gpu_graph *g = s->m5_graph;
    if (!g) return false;
    bool ok = true;
    if (kept < ran) {
        ok = ds4_gpu_begin_commands() != 0 && m5_spec_restore_snap(g, kept - 1u);
        if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    }
    if (ok) {
        g->pos = pos + kept;
        g->last_spec_pos0 = pos;
        g->last_spec_snap_count = ran > 1u ? ran - 1u : 0u;
        s->logits_behind = true;
        ds4_session_discard_deferred_logits(s);
    }
    return ok;
}
#endif

static int mistral5_tp_worker_verify(ds4_session *s, const int *tokens, int n, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_engine *e = s ? s->engine : NULL;
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!e || !e->tp.active || e->tp.rank == 0 || !g) return -2;
    return ds4_spec_tp_worker_verify(s, tokens, n, g->pos, g->ctx_cap, M5_SPEC_MAX_T, "Mistral 5",
                                     m5_tp_worker_run, m5_tp_worker_keep, err, errlen);
#else
    (void)s; (void)tokens; (void)n; (void)err; (void)errlen;
    return -2;
#endif
}

static bool mistral5_tp_disk_tables(ds4_engine *e, ds4_disk_rows_server *server) {
    (void)e; (void)server;
    return false;
}

static bool mistral5_tp_residual_hash(ds4_session *s, uint64_t *hash) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    return g && g->streams &&
           ds4_session_tp_hash_tensor(g->streams, 0,
                                      (uint64_t)g_m5_wide_streams * DS4_N_EMBD * sizeof(float), hash);
#else
    (void)s; (void)hash;
    return false;
#endif
}

static uint64_t mistral5_streamed_workspace(const ds4_engine *e, int ctx_size, bool *borrow);

static ds4_context_memory mistral5_graph_context(uint32_t ctx, uint32_t prefill_chunk, bool ssd_streaming) {
    (void)ssd_streaming;
    ds4_context_memory mem;
    memset(&mem, 0, sizeof(mem));
    uint64_t T = prefill_chunk;
    if (T == 0u) {
        const char *env = getenv("DS4_MISTRAL5_PREFILL_CHUNK");
        const uint64_t def_t = ssd_streaming ? 2048u : 4096u;
        T = (env && env[0]) ? (uint64_t)strtoul(env, NULL, 10) : def_t;
        if (T == 0u) T = def_t;
        if (T > ctx) T = ctx;
    }
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    uint32_t n_gdp = 0u, n_mqa = 0u;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (mistral5_mixer_kind(il) == 1u) n_gdp++;
        else n_mqa++;
    }
    const uint64_t kv_row = 2u * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    mem.prefill_cap = (uint32_t)T;
    mem.raw_cap = ctx;
    mem.comp_cap = ctx;
    mem.raw_bytes = (uint64_t)n_mqa * ctx * kv_row;
    mem.compressed_bytes = (uint64_t)n_mqa * ctx * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
#ifdef DS4_HAS_MISTRAL5_GPU
    const uint64_t shared_scratch = m5_workspace_floats(T, ctx) * sizeof(float);
    const uint64_t sw_floats = ((uint64_t)DS4_N_EMBD + 63ull) + (M5_SPEC_MAX_T + 1u + 63ull) +
                               (M5_SPEC_MAX_T + 63ull) + (4u + 63ull);
    mem.shared_scratch_bytes = shared_scratch;
    mem.scratch_bytes = shared_scratch + sw_floats * sizeof(float);
#else
    mem.scratch_bytes = 0;
#endif
    const uint64_t gdp_mult = 1ull + (g_m5_mtp_layers != 0u ? 7ull : 0ull);
    mem.scratch_bytes +=
        (uint64_t)n_gdp * gdp_mult * ((uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float) +
                                      (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float));
    mem.total_bytes = mem.raw_bytes + mem.compressed_bytes + mem.scratch_bytes;
    return mem;
}

static size_t mistral5_layer_kv_bytes(uint32_t il, int ctx_size, uint32_t prefill_chunk) {
    (void)prefill_chunk;
    if (ctx_size <= 0 || il >= DS4_N_LAYER) return 0;
    if (mistral5_mixer_kind(il) == 1u) {
        const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
        const uint64_t kdim = qdim * g_m5_householder;
        const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
        const uint64_t mult = 1ull + (g_m5_mtp_layers != 0u ? 7ull : 0ull);
        return (size_t)(mult * ((uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float) +
                                (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float)));
    }
    const uint64_t kv_row = 2ull * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t idx_row = (uint64_t)DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    return (size_t)((uint64_t)ctx_size * (kv_row + idx_row));
}

static bool mistral5_slice_context(const ds4_engine *e, int ctx_size, ds4_context_memory *out) {
    if (!e || !out || ctx_size <= 0) return false;
    uint32_t ls = 0u, le = 0u;
    char why[128] = {0};
    const uint32_t trunk = mistral5_main_blocks();
    if (!ds4_engine_layer_slice(e, trunk, &ls, &le, why, sizeof(why))) return false;
    memset(out, 0, sizeof(*out));
    uint64_t T = e->prefill_chunk;
    if (T == 0u) {
        const char *env = getenv("DS4_MISTRAL5_PREFILL_CHUNK");
        const uint64_t def_t = e->ssd_streaming ? 2048u : 4096u;
        T = (env && env[0]) ? (uint64_t)strtoul(env, NULL, 10) : def_t;
        if (T == 0u) T = def_t;
        if (T > (uint64_t)ctx_size) T = (uint64_t)ctx_size;
    }
    const bool tp_on = e->tp.active && e->tp.ctx != NULL;
    const uint32_t tp_rank = tp_on ? (uint32_t)e->tp.rank : 0u;
    uint32_t gdp_nh = g_m5_v_heads;
#ifdef DS4_HAS_MISTRAL5_GPU
    const uint32_t tp_world = tp_on ? ds4_tp_world(e->tp.ctx) : 0u;
    if (tp_on && g_m5_tp_gdp_split && tp_world >= 2u && tp_world <= g_m5_v_heads) {
        uint32_t gdp_h0 = 0u;
        ds4_tp_dense_split_by_shares(tp_rank, tp_world, g_m5_v_heads,
                                     m5_tp_gdp_head_align(&e->weights), &gdp_h0, &gdp_nh);
    }
#endif
    const uint64_t qdim = (uint64_t)gdp_nh * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)gdp_nh * g_m5_v_dim * g_m5_householder;
    const bool has_mtp = g_m5_mtp_layers != 0u && le + 1u == trunk &&
                         (!tp_on || tp_rank == 0u) &&
                         (e->weights.bound_nextn ||
                          (trunk < DS4_N_LAYER && e->weights.layer[trunk].attn_q != NULL));
    uint32_t n_gdp = 0u, n_mqa = 0u;
    for (uint32_t il = ls; il <= le; il++) {
        if (mistral5_mixer_kind(il) == 1u) n_gdp++;
        else n_mqa++;
    }
    if (has_mtp) n_mqa += g_m5_mtp_layers;
    const uint64_t kv_row = 2u * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    out->prefill_cap = (uint32_t)T;
    out->raw_cap = (uint32_t)ctx_size;
    out->comp_cap = (uint32_t)ctx_size;
    out->raw_bytes = (uint64_t)n_mqa * (uint64_t)ctx_size * kv_row;
    out->compressed_bytes = (uint64_t)n_mqa * (uint64_t)ctx_size * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
#ifdef DS4_HAS_MISTRAL5_GPU
    const uint64_t shared_scratch = m5_workspace_floats(T, (uint64_t)ctx_size) * sizeof(float);
    const uint64_t sw_floats = ((uint64_t)DS4_N_EMBD + 63ull) + (M5_SPEC_MAX_T + 1u + 63ull) +
                               (M5_SPEC_MAX_T + 63ull) + (4u + 63ull);
    out->shared_scratch_bytes = shared_scratch;
    out->scratch_bytes = shared_scratch + sw_floats * sizeof(float);
    if (tp_on && tp_world >= 2u) {
        const uint64_t bounce_mult = tp_world > 2u ? (uint64_t)tp_world : 2ull;
        out->scratch_bytes += bounce_mult * T * DS4_N_EMBD * sizeof(float);
        if (g_m5_tp_vocab_split && e->tp.vocab_count[tp_rank] > 0u)
            out->scratch_bytes += (uint64_t)e->tp.vocab_count[tp_rank] * sizeof(float);
    }
#else
    out->scratch_bytes = 0;
#endif
    const uint64_t gdp_mult = 1ull + (g_m5_mtp_layers != 0u ? 7ull : 0ull);
    out->scratch_bytes +=
        (uint64_t)n_gdp * gdp_mult * ((uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float) +
                                      (uint64_t)gdp_nh * g_m5_v_dim * g_m5_qk_dim * sizeof(float));
    out->total_bytes = out->raw_bytes + out->compressed_bytes + out->scratch_bytes;
    return true;
}

static void mistral5_session_context(const ds4_engine *e, ds4_context_memory *mem) {
    if (!e || !mem) return;
    ds4_context_memory sliced;
    if (mistral5_slice_context(e, (int)mem->raw_cap, &sliced)) *mem = sliced;
}

static int mistral5_stage_reset(ds4_session *s, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g) {
        if (errlen) snprintf(err, errlen, "mistral5 stage reset: graph not initialized");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 stage reset: flush failed");
        return 1;
    }
    m5_graph_reset(g);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    s->logits_behind = false;
    s->mtp_draft_valid = false;
    s->batch_argmax_valid = false;
    ds4_session_discard_deferred_logits(s);
    return 0;
#else
    (void)s;
    if (errlen) snprintf(err, errlen, "mistral5: stage reset requires Metal");
    return 1;
#endif
}

static int mistral5_stage_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                      float *logits, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || !last_hc || !logits ||
        hidden_dim != (uint64_t)g_m5_wide_streams * DS4_N_EMBD) {
        if (errlen) snprintf(err, errlen, "invalid mistral5 output head request");
        return 1;
    }
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    if (!w->output || !w->output_norm || !w->m5_output_wide_read) {
        if (errlen) snprintf(err, errlen, "mistral5 output head weights are not loaded");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 output head flush failed");
        return 1;
    }
    bool ok = ds4_gpu_tensor_write(g->streams, 0, last_hc,
                                   (uint64_t)g_m5_wide_streams * DS4_N_EMBD * sizeof(float)) != 0 &&
              ds4_gpu_begin_commands() != 0;
    if (ok) {
        ok = ds4_gpu_m5_wide_mix_norm(g->xn, g->streams, m->map, m->size,
                                      w->m5_output_wide_read->abs_offset,
                                      w->output_norm->abs_offset, 1u, DS4_N_EMBD,
                                      g_m5_wide_streams, DS4_RMS_EPS) != 0 &&
             m5_matmul(g->logits, m, w->output, g->xn, 1u, DS4_N_EMBD, DS4_N_VOCAB);
    }
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    if (ok && ds4_gpu_tensor_read(g->logits, 0, logits, (uint64_t)DS4_N_VOCAB * sizeof(float)) == 0)
        ok = false;
    if (!ok) {
        if (errlen) snprintf(err, errlen, "mistral5 output head execution failed");
        return 1;
    }
    return 0;
#else
    (void)s; (void)last_hc; (void)hidden_dim; (void)logits;
    if (errlen) snprintf(err, errlen, "mistral5: output head requires Metal");
    return 1;
#endif
}

static int mistral5_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                                 uint32_t layer_start, uint32_t layer_end, const float *input_hc,
                                 float *output_hc, bool output_logits, float *logits, char *err,
                                 size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    const uint32_t trunk = mistral5_main_blocks();
    if (!g || !s->m5_graph_ready || n_tokens == 0u || n_tokens > M5_SPEC_MAX_T ||
        pos0 + n_tokens > g->ctx_cap) {
        if (errlen) snprintf(err, errlen, "mistral5 stage verify out of range");
        return 1;
    }
    if (layer_end == UINT32_MAX) layer_end = trunk - 1u;
    if (layer_start < g->layer_start || layer_end > g->layer_end || layer_end < layer_start) {
        if (errlen) snprintf(err, errlen, "mistral5 stage verify range %u:%u outside %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 stage verify flush failed");
        return 1;
    }
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen, "mistral5 stage verify position mismatch: have %u want %u",
                             g->pos, pos0);
        return 1;
    }
    g->dist_verify_rows = 0u;
    g->dist_verify_argmax_valid = false;
    const uint32_t prev_exact = ds4_gpu_verify_rows_exact();
    if (M5_SPEC_MAX_T > prev_exact) ds4_gpu_set_verify_rows_exact(M5_SPEC_MAX_T);
    const bool ok = m5_forward_slice_ex(g, &s->engine->model, &s->engine->weights,
                                        tokens, n_tokens, layer_start, layer_end,
                                        input_hc, output_hc,
                                        output_logits ? logits : NULL, NULL, -1,
                                        false, layer_end + 1u == trunk, n_tokens - 1u,
                                        output_logits);
    ds4_gpu_set_verify_rows_exact(prev_exact);
    if (!ok) {
        if (errlen) snprintf(err, errlen, "mistral5 stage verify GPU failed");
        s->checkpoint_valid = false;
        return 1;
    }
    g->dist_verify_rows = n_tokens;
    g->dist_verify_pos0 = pos0;
    return 0;
#else
    (void)s; (void)tokens; (void)n_tokens; (void)pos0; (void)layer_start; (void)layer_end;
    (void)input_hc; (void)output_hc; (void)output_logits; (void)logits;
    if (errlen) snprintf(err, errlen, "mistral5: stage verify requires Metal");
    return 1;
#endif
}

static int mistral5_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                               uint32_t layer_start, uint32_t layer_end, const float *input_hc,
                               float *output_hc, bool output_logits, float *logits, char *err,
                               size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    const uint32_t trunk = mistral5_main_blocks();
    if (!g || !s->m5_graph_ready || n_tokens == 0u || pos0 + n_tokens > g->ctx_cap) {
        if (errlen) snprintf(err, errlen, "mistral5 stage eval out of range");
        return 1;
    }
    if (layer_end == UINT32_MAX) layer_end = trunk - 1u;
    if (layer_start < g->layer_start || layer_end > g->layer_end || layer_end < layer_start) {
        if (errlen) snprintf(err, errlen, "mistral5 stage layer range %u:%u outside bound slice %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 stage eval flush failed");
        return 1;
    }
    if (pos0 == 0u && !s->checkpoint_valid) {
        m5_graph_reset(g);
    }
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen, "mistral5 stage position mismatch: have %u want %u",
                             g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (ds4_session_stage_verifies(s, n_tokens)) {
        return mistral5_stage_verify(s, tokens, n_tokens, pos0, layer_start, layer_end,
                                     input_hc, output_hc, output_logits, logits, err, errlen);
    }
    const size_t row_vals = (size_t)g_m5_wide_streams * DS4_N_EMBD;
    uint32_t done = 0u;
    while (done < n_tokens) {
        uint32_t chunk = n_tokens - done;
        if (chunk > g->cap_tokens) chunk = g->cap_tokens;
        const bool last = done + chunk == n_tokens;
        const float *in_ptr = input_hc ? input_hc + (size_t)done * row_vals : NULL;
        float *out_ptr = output_hc ? output_hc + (size_t)done * row_vals : NULL;
        const int next_tok = (tokens && !last) ? tokens[done + chunk]
                           : (last && s->slice_next_known ? s->slice_next_token : -1);
        if (!m5_forward_slice_ex(g, &s->engine->model, &s->engine->weights,
                                 tokens ? tokens + done : NULL, chunk, layer_start, layer_end,
                                 in_ptr, out_ptr,
                                 (output_logits && last) ? logits : NULL, NULL,
                                 next_tok, true, false, 0u, false)) {
            s->checkpoint_valid = false;
            if (errlen) snprintf(err, errlen, "mistral5 stage eval GPU failed");
            return 1;
        }
        done += chunk;
    }
    if (tokens) ds4_session_slice_commit_timeline(s, tokens, n_tokens);
    s->logits_behind = !output_logits;
    ds4_session_discard_deferred_logits(s);
    return 0;
#else
    (void)s; (void)tokens; (void)n_tokens; (void)pos0; (void)layer_start; (void)layer_end;
    (void)input_hc; (void)output_hc; (void)output_logits; (void)logits;
    if (errlen) snprintf(err, errlen, "mistral5: stage eval requires Metal");
    return 1;
#endif
}

static uint64_t mistral5_stage_payload_layers(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    const uint32_t trunk = mistral5_main_blocks();
    if (trunk == 0u || layer_start >= trunk) return 0;
    if (layer_end >= trunk) layer_end = trunk - 1u;
    if (layer_start > layer_end) return 0;
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (mistral5_mixer_kind(il) == 1u) {
            total += (uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float);
            total += (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float);
        } else {
            total += 2ull * rows * kv_dim * 2u;
            total += (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
        }
    }
    return total;
}

static void mistral5_stage_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap,
                                          uint32_t graph_ctx, uint32_t rows, uint32_t vocab) {
    if (!h) return;
    h[0] = DS4_SESSION_PAYLOAD_MAGIC;
    h[1] = DS4_SESSION_PAYLOAD_VERSION;
    h[2] = ctx;
    h[3] = prefill_cap;
    h[4] = graph_ctx;
    h[5] = graph_ctx;
    h[6] = DS4_N_EMBD;
    h[7] = rows;
    h[8] = DS4_N_LAYER;
    h[9] = DS4_N_HEAD_DIM;
    h[10] = DS4_N_INDEXER_HEAD_DIM;
    h[11] = vocab;
    h[12] = 0x4d353502u;
}

static bool mistral5_stage_payload_header_ok(const uint32_t *h, uint32_t vocab) {
    return h && h[0] == DS4_SESSION_PAYLOAD_MAGIC && h[1] == DS4_SESSION_PAYLOAD_VERSION &&
           h[12] == 0x4d353502u && h[6] == DS4_N_EMBD && h[8] == DS4_N_LAYER &&
           h[9] == DS4_N_HEAD_DIM && h[10] == DS4_N_INDEXER_HEAD_DIM && h[11] == vocab;
}

static const ds4_stage_payload_shape mistral5_payload_shape = {
    .tag = 0x4d353502u,
    .state_bytes = 0,
    .layers_bytes = mistral5_stage_payload_layers,
    .header = mistral5_stage_payload_header,
    .header_ok = mistral5_stage_payload_header_ok,
};

static uint64_t mistral5_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                           uint32_t rows) {
    if (!s || layer_start >= first || first > mistral5_main_blocks() || rows == 0u) return 0;
#ifdef DS4_HAS_MISTRAL5_GPU
    if (s->m5_graph && (s->m5_graph->layer_start > layer_start || first > s->m5_graph->layer_end + 1u ||
                        pos0 > s->m5_graph->ctx_cap || rows > s->m5_graph->ctx_cap - pos0))
        return 0;
#else
    (void)pos0;
#endif
    return mistral5_stage_payload_layers(layer_start, first - 1u, rows);
}

static uint64_t mistral5_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return mistral5_stage_range_bytes(s, 0u, first, pos0, rows);
}

#ifdef DS4_HAS_MISTRAL5_GPU
static int m5_stage_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                             uint8_t *buf, bool out, char *err, size_t errlen) {
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || !buf || layer_start >= first || g->layer_start > layer_start ||
        first > g->layer_end + 1u || first > mistral5_main_blocks() || rows == 0u ||
        pos0 > g->ctx_cap || rows > g->ctx_cap - pos0) {
        payload_set_err(err, errlen, "mistral5 lower layer transfer is out of range");
        return 1;
    }
    if (out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before mistral5 lower layers");
        return 1;
    }
    const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
    const uint64_t kdim = qdim * g_m5_householder;
    const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
    const uint64_t conv_bytes = (uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float);
    const uint64_t ssm_bytes = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float);
    const uint64_t kv_row = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t idx_row = (uint64_t)DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    uint64_t at = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        if (mistral5_mixer_kind(il) == 1u) {
            if (!g->conv_state[il] || !g->ssm_state[il] ||
                !(out ? ds4_gpu_tensor_read(g->conv_state[il], 0, buf + at, conv_bytes)
                      : ds4_gpu_tensor_write(g->conv_state[il], 0, buf + at, conv_bytes))) {
                payload_set_err(err, errlen, "mistral5 GDP conv state transfer failed");
                return 1;
            }
            at += conv_bytes;
            if (!(out ? ds4_gpu_tensor_read(g->ssm_state[il], 0, buf + at, ssm_bytes)
                      : ds4_gpu_tensor_write(g->ssm_state[il], 0, buf + at, ssm_bytes))) {
                payload_set_err(err, errlen, "mistral5 GDP ssm state transfer failed");
                return 1;
            }
            at += ssm_bytes;
        } else {
            const uint64_t k_off = (uint64_t)pos0 * kv_row;
            const uint64_t k_len = (uint64_t)rows * kv_row;
            const uint64_t i_off = (uint64_t)pos0 * idx_row;
            const uint64_t i_len = (uint64_t)rows * idx_row;
            if (!g->k_cache[il] || !g->v_cache[il] || !g->ik_cache[il] ||
                !(out ? ds4_gpu_tensor_read(g->k_cache[il], k_off, buf + at, k_len)
                      : ds4_gpu_tensor_write(g->k_cache[il], k_off, buf + at, k_len))) {
                payload_set_err(err, errlen, "mistral5 MQA K cache transfer failed");
                return 1;
            }
            at += k_len;
            if (!(out ? ds4_gpu_tensor_read(g->v_cache[il], k_off, buf + at, k_len)
                      : ds4_gpu_tensor_write(g->v_cache[il], k_off, buf + at, k_len))) {
                payload_set_err(err, errlen, "mistral5 MQA V cache transfer failed");
                return 1;
            }
            at += k_len;
            if (!(out ? ds4_gpu_tensor_read(g->ik_cache[il], i_off, buf + at, i_len)
                      : ds4_gpu_tensor_write(g->ik_cache[il], i_off, buf + at, i_len))) {
                payload_set_err(err, errlen, "mistral5 MQA indexer cache transfer failed");
                return 1;
            }
            at += i_len;
        }
    }
    if (!out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after mistral5 lower layers");
        return 1;
    }
    return 0;
}
#endif

static int mistral5_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                       uint32_t rows, uint8_t *out, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_stage_range_io(s, layer_start, first, pos0, rows, out, true, err, errlen);
#else
    (void)s; (void)layer_start; (void)first; (void)pos0; (void)rows; (void)out;
    payload_set_err(err, errlen, "mistral5: export lower requires Metal");
    return 1;
#endif
}

static int mistral5_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                       uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_stage_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, err, errlen);
#else
    (void)s; (void)layer_start; (void)first; (void)pos0; (void)rows; (void)in;
    payload_set_err(err, errlen, "mistral5: import lower requires Metal");
    return 1;
#endif
}

static int mistral5_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                       uint8_t *out, char *err, size_t errlen) {
    return mistral5_stage_export_range(s, 0u, first, pos0, rows, out, err, errlen);
}

static int mistral5_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                       const uint8_t *in, char *err, size_t errlen) {
    return mistral5_stage_import_range(s, 0u, first, pos0, rows, in, err, errlen);
}

static uint64_t mistral5_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s; (void)from; (void)pos0;
    return sizeof(uint32_t);
}

static int mistral5_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out,
                                      char *err, size_t errlen) {
    (void)from;
#ifdef DS4_HAS_MISTRAL5_GPU
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || g->pos != pos0) {
        payload_set_err(err, errlen, "mistral5 session is not at the position it hands the helper");
        return 1;
    }
    const uint32_t guard = M5_SEAT_GUARD;
    memcpy(out, &guard, sizeof(guard));
    return 0;
#else
    (void)s; (void)pos0; (void)out;
    payload_set_err(err, errlen, "mistral5: export seat requires Metal");
    return 1;
#endif
}

static int mistral5_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in,
                               char *err, size_t errlen) {
    (void)from;
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    uint32_t guard = 0;
    memcpy(&guard, in, sizeof(guard));
    if (!g || !s->m5_graph_ready || guard != M5_SEAT_GUARD || pos0 > g->ctx_cap) {
        payload_set_err(err, errlen, "mistral5 helper session seat is invalid");
        return 1;
    }
    g->pos = pos0;
    g->mtp_last_valid = false;
    g->mtp_primed_pos = UINT32_MAX;
    g->predraft_valid = false;
    g->last_spec_snap_count = 0u;
    s->logits_behind = pos0 != 0u;
    ds4_session_discard_deferred_logits(s);
    return 0;
#else
    (void)s; (void)pos0; (void)in;
    payload_set_err(err, errlen, "mistral5: seat requires Metal");
    return 1;
#endif
}

static uint32_t mistral5_stage_seat_ring(ds4_session *s) {
    (void)s;
    return 0u;
}

static bool mistral5_stage_spec_ready(const ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    const ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!s || !s->engine || !s->m5_graph_ready || !g || !s->engine->glm_mtp ||
        g_m5_mtp_layers == 0u || s->engine->ssd_streaming)
        return false;
    const uint32_t trunk = mistral5_main_blocks();
    if (g->layer_end + 1u == trunk && !g->has_mtp_layer) return false;
    return true;
#else
    (void)s;
    return false;
#endif
}

static bool mistral5_stage_spec_drafts(const ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return mistral5_stage_spec_ready(s) && s->m5_graph->has_mtp_layer && s->m5_graph->mtp_enabled;
#else
    (void)s;
    return false;
#endif
}

static int mistral5_stage_spec_judge(ds4_session *s, const int *toks, uint32_t rows, uint32_t *keep,
                                     int *parent, float *rows_buf, int vocab, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || !toks || !keep || !parent || !rows_buf ||
        rows < 2u || rows > M5_SPEC_MAX_T || vocab != (int)DS4_N_VOCAB ||
        !g->dist_verify_argmax_valid || g->dist_verify_rows != rows) {
        if (errlen) snprintf(err, errlen, "mistral5 verify judge: no argmax of %u rows to judge", rows);
        return 1;
    }
    uint32_t a = 0u;
    while (a + 1u < rows && toks[a + 1u] == g->dist_verify_argmax[a] &&
           !vocab_token_is_generation_stop(&s->engine->vocab, toks[a + 1u])) a++;
    *keep = a + 1u;
    *parent = g->dist_verify_argmax[a];
    if (*parent < 0 || *parent >= vocab) {
        if (errlen) snprintf(err, errlen, "mistral5 verify judge: invalid parent token %d", *parent);
        return 1;
    }
    if (ds4_gpu_tensor_read(g->logits, (uint64_t)a * (uint64_t)vocab * sizeof(float),
                            rows_buf + (size_t)a * (size_t)vocab,
                            (uint64_t)vocab * sizeof(float)) == 0) {
        if (errlen) snprintf(err, errlen, "mistral5 verify judge: failed reading kept row logits");
        return 1;
    }
    g->dist_verify_argmax_valid = false;
    return 0;
#else
    (void)s; (void)toks; (void)rows; (void)keep; (void)parent; (void)rows_buf; (void)vocab;
    if (errlen) snprintf(err, errlen, "mistral5: stage spec judge requires Metal");
    return 1;
#endif
}

static int mistral5_stage_spec_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                      uint32_t rows, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || !toks || keep < 1u || keep > rows ||
        rows != g->dist_verify_rows || pos != g->dist_verify_pos0 ||
        pos > (uint32_t)s->checkpoint.len) {
        if (errlen) snprintf(err, errlen, "mistral5 verify commit: invalid %u of %u rows", keep, rows);
        return 1;
    }
    g->dist_verify_rows = 0u;
    g->dist_verify_argmax_valid = false;
    const uint32_t trunk = mistral5_main_blocks();
    const bool is_last = g->layer_end + 1u == trunk && g->has_mtp_layer && g->mtp_enabled;
    const bool ws_ours = !g->ws || g->ws->active_owner == s;
    const bool need_restore = keep < rows;
    const bool need_mtp = is_last && ws_ours;
    const bool need_gap_prime = need_mtp && g->mtp_last_valid && pos > 0u && g->mtp_primed_pos == pos - 1u;
    const bool primed_ok = need_mtp && (pos == 0u || need_gap_prime || g->mtp_primed_pos == pos);
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 verify commit: flush failed");
        s->checkpoint_valid = false;
        return 1;
    }
    bool ok = true;
    if (primed_ok && (need_gap_prime || keep >= 2u)) {
        int32_t ptoks[M5_SPEC_MAX_T];
        for (uint32_t k = 0u; k < keep; k++) ptoks[k] = (int32_t)toks[k];
        ok = ds4_gpu_tensor_write(g->mtp_tok_ids, 0, ptoks, (uint64_t)keep * sizeof(int32_t)) != 0;
    }
    if (ok && (need_restore || primed_ok)) {
        ok = ds4_gpu_begin_commands() != 0;
        if (ok && need_restore) ok = m5_spec_restore_snap(g, keep - 1u);
        if (ok && primed_ok) {
            const uint32_t E = DS4_N_EMBD;
            if (need_gap_prime) {
                ds4_gpu_tensor *t0 = ds4_gpu_tensor_view(g->mtp_tok_ids, 0, sizeof(int32_t));
                ok = t0 && m5_mtp_prime_gpu(g, &s->engine->model, &s->engine->weights,
                                            pos - 1u, t0, g->mtp_last, 1u);
                ds4_gpu_tensor_free(t0);
            }
            if (ok) {
                ok = ds4_gpu_tensor_copy(g->mtp_last, 0, g->xn, (uint64_t)(keep - 1u) * E * sizeof(float),
                                         (uint64_t)E * sizeof(float)) != 0;
            }
            if (ok && keep >= 2u) {
                ds4_gpu_tensor *pt = ds4_gpu_tensor_view(g->mtp_tok_ids, sizeof(int32_t),
                                                         (uint64_t)(keep - 1u) * sizeof(int32_t));
                ds4_gpu_tensor *ph = ds4_gpu_tensor_view(g->xn, 0,
                                                         (uint64_t)(keep - 1u) * E * sizeof(float));
                ok = pt && ph && m5_mtp_prime_gpu(g, &s->engine->model, &s->engine->weights,
                                                  pos, pt, ph, keep - 1u);
                ds4_gpu_tensor_free(pt);
                ds4_gpu_tensor_free(ph);
            }
        }
        if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    }
    if (!ok) {
        if (errlen) snprintf(err, errlen, "mistral5 verify commit: rollback/prime failed");
        s->checkpoint_valid = false;
        return 1;
    }
    g->pos = pos + keep;
    if (is_last) {
        g->mtp_last_valid = primed_ok;
        g->mtp_primed_pos = primed_ok ? (g->pos - 1u) : UINT32_MAX;
        if (rows >= 2u && m5_tp_opt_env_on()) {
            const uint32_t kept_drafts = keep - 1u;
            const int offered = (int)(rows - 1u);
            g->adapt_hist[g->adapt_at & 3u] = kept_drafts;
            g->adapt_at++;
            const char *depth_env = getenv("M5_SPEC_DEPTH");
            const bool has_depth_env = depth_env && depth_env[0];
            int full_max = s->engine->mtp_draft_tokens > 1 ? s->engine->mtp_draft_tokens : 6;
            if (has_depth_env) full_max = atoi(depth_env);
            if (full_max > (int)DS4_SPEC_PIPE_MAX_DRAFTS) full_max = (int)DS4_SPEC_PIPE_MAX_DRAFTS;
            if (full_max > (int)(M5_SPEC_MAX_T - 1u)) full_max = (int)(M5_SPEC_MAX_T - 1u);
            if (!has_depth_env && m5_mtp_adapt_depth_on()) {
                g->last_adapt_depth = (uint32_t)m5_mtp_adapt_depth(g, offered, kept_drafts, full_max);
            } else {
                g->last_adapt_depth = (uint32_t)(full_max > 0 ? full_max : 1);
            }
        }
    }
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0u; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    ds4_session_discard_deferred_logits(s);
    return 0;
#else
    (void)s; (void)pos; (void)toks; (void)keep; (void)rows;
    if (errlen) snprintf(err, errlen, "mistral5: stage spec commit requires Metal");
    return 1;
#endif
}

static int mistral5_stage_spec_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                     int parent, int *drafts, uint32_t *n_drafts,
                                     char *err, size_t errlen) {
    (void)pos; (void)toks; (void)keep;
    if (n_drafts) *n_drafts = 0u;
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!mistral5_stage_spec_ready(s) || !g || !g->has_mtp_layer || !g->mtp_enabled ||
        parent < 0 || parent >= (int)DS4_N_VOCAB || !drafts || !n_drafts) {
        if (errlen) snprintf(err, errlen, "mistral5 stage draft: predictor is not ready");
        return 1;
    }
    if (!g->mtp_last_valid || g->pos == 0u || g->mtp_primed_pos != g->pos - 1u) return 0;
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g)) {
        if (errlen) snprintf(err, errlen, "mistral5 stage draft: flush failed");
        return 1;
    }
    const ds4_engine *e = s->engine;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    int depth = e->mtp_draft_tokens > 1 ? e->mtp_draft_tokens : 6;
    const char *depth_env = getenv("M5_SPEC_DEPTH");
    const bool has_depth_env = depth_env && depth_env[0];
    if (has_depth_env) depth = atoi(depth_env);
    if (depth > (int)DS4_SPEC_PIPE_MAX_DRAFTS) depth = (int)DS4_SPEC_PIPE_MAX_DRAFTS;
    if (depth > (int)(M5_SPEC_MAX_T - 1u)) depth = (int)(M5_SPEC_MAX_T - 1u);
    const bool adapt_on = m5_tp_opt_env_on();
    if (adapt_on && !has_depth_env && m5_mtp_adapt_depth_on() &&
        g->last_adapt_depth >= 1u && (int)g->last_adapt_depth < depth) {
        depth = (int)g->last_adapt_depth;
    }
    if (g->pos == 0u || g->pos + 1u >= g->ctx_cap) return 0;
    const int room = (int)(g->ctx_cap - g->pos) - 1;
    if (depth > room) depth = room;
    if (depth < 1) return 0;

    const ds4_draft_head *sub_head = m5_draft_head_sub(g, e);
    ds4_gpu_tensor *q4_head = sub_head ? NULL : m5_draft_head_q4(g, e);
    const float conf_tau = adapt_on ? m5_mtp_conf_tau() : 0.0f;
    const float keep_tau = m5_mtp_conf_keep_tau(conf_tau);
    const bool use_conf = adapt_on && conf_tau > 0.0f && depth > 1 && g->mtp_probs != NULL;
    const bool gpu_stop = use_conf && m5_mtp_gpu_stop_on() && g->mtp_stop != NULL;
    typedef struct { float cum; uint32_t stopped; uint32_t produced; uint32_t pad; } m5_stage_conf_state;
    const m5_stage_conf_state init_stop = { 1.0f, 0u, 0u, 0u };
    ds4_gpu_tensor *stop_flag = gpu_stop
        ? ds4_gpu_tensor_view(g->mtp_stop, sizeof(float), sizeof(uint32_t))
        : NULL;
    const int32_t p0 = (int32_t)parent;
    bool ok = (!gpu_stop || stop_flag != NULL) &&
              ds4_gpu_tensor_write(g->held_tok_ids, 0, &p0, sizeof(p0)) != 0 &&
              (!gpu_stop || ds4_gpu_tensor_write(g->mtp_stop, 0, &init_stop, sizeof(init_stop)) != 0) &&
              ds4_gpu_begin_commands() != 0;
    const uint32_t saved_pos = g->pos;
    for (int k = 0; ok && k < depth; k++) {
        ds4_gpu_tensor *t_in = ds4_gpu_tensor_view(g->held_tok_ids, (uint64_t)k * sizeof(int32_t),
                                                   sizeof(int32_t));
        ds4_gpu_tensor *t_out = ds4_gpu_tensor_view(g->held_tok_ids, (uint64_t)(k + 1) * sizeof(int32_t),
                                                    sizeof(int32_t));
        ds4_gpu_tensor *p_out = use_conf
            ? ds4_gpu_tensor_view(g->mtp_probs, (uint64_t)k * sizeof(float), sizeof(float))
            : NULL;
        const ds4_gpu_tensor *gate_stop = gpu_stop && k > 0 ? stop_flag : NULL;
        ok = t_in && t_out && (!use_conf || p_out) &&
             m5_mtp_step_gpu(g, m, w, saved_pos - 1u + (uint32_t)k, t_in,
                             k == 0 ? g->mtp_last : g->mtp_h, t_out, p_out,
                             sub_head, q4_head, use_conf, gpu_stop, conf_tau, keep_tau, gate_stop);
        ds4_gpu_tensor_free(t_in);
        ds4_gpu_tensor_free(t_out);
        ds4_gpu_tensor_free(p_out);
    }
    g->pos = saved_pos;
    if (ds4_gpu_commands_active() && ds4_gpu_end_commands() == 0) ok = false;
    ds4_gpu_tensor_free(stop_flag);
    int32_t raw[M5_SPEC_MAX_T];
    float probs[M5_SPEC_MAX_T];
    m5_stage_conf_state stop_out = { 0.0f, 0u, 0u, 0u };
    if (ok) {
        ok = ds4_gpu_tensor_read(g->held_tok_ids, sizeof(int32_t), raw,
                                 (uint64_t)depth * sizeof(int32_t)) != 0;
    }
    if (ok && gpu_stop) ok = ds4_gpu_tensor_read(g->mtp_stop, 0, &stop_out, sizeof(stop_out)) != 0;
    if (ok && use_conf && !gpu_stop)
        ok = ds4_gpu_tensor_read(g->mtp_probs, 0, probs, (uint64_t)depth * sizeof(float)) != 0;
    if (!ok) {
        if (errlen) snprintf(err, errlen, "mistral5 stage draft: GPU draft step failed");
        return 1;
    }
    const int lim = gpu_stop && (int)stop_out.produced < depth ? (int)stop_out.produced : depth;
    uint32_t got = 0u;
    float cum = 1.0f;
    for (int k = 0; k < lim; k++) {
        if (raw[k] < 0 || (uint32_t)raw[k] >= DS4_N_VOCAB) break;
        if (use_conf && !gpu_stop) {
            const float p = isfinite(probs[k]) && probs[k] > 0.0f ? probs[k] : 0.0f;
            cum *= p;
            if (cum < keep_tau) break;
            drafts[got++] = (int)raw[k];
            if (vocab_token_is_generation_stop(&e->vocab, (int)raw[k])) break;
            if (cum < conf_tau) break;
        } else {
            drafts[got++] = (int)raw[k];
            if (vocab_token_is_generation_stop(&e->vocab, (int)raw[k])) break;
        }
    }
    g->draft_cycles++;
    g->draft_proposed += got;
    *n_drafts = got;
    return 0;
#else
    (void)s; (void)parent; (void)drafts;
    if (errlen) snprintf(err, errlen, "mistral5: stage spec draft requires Metal");
    return 1;
#endif
}

static int mistral5_first_token_test(const ds4_model *model, const ds4_vocab *vocab,
                                     const ds4_weights *weights, const ds4_tokens *prompt, bool graph) {
    (void)model; (void)vocab; (void)weights; (void)prompt; (void)graph;
    fprintf(stderr, "ds4: Mistral 5 has no first-token test wired yet\n");
    return 1;
}

static int mistral5_generate(const ds4_model *model, const ds4_vocab *vocab, const ds4_weights *weights,
                             const token_vec *prompt, int n_predict, int ctx_size, bool quality,
                             bool ssd_streaming, bool ssd_streaming_cold,
                             uint32_t ssd_streaming_preload_experts, uint64_t ssd_streaming_cache_bytes,
                             uint64_t ssd_streaming_prefill_headroom_bytes, int power_percent,
                             uint32_t prefill_chunk, const char *directional_steering_file,
                             float directional_steering_attn, float directional_steering_ffn,
                             ds4_token_emit_fn emit, ds4_generation_done_fn done, void *emit_ud,
                             ds4_session_progress_fn progress, void *progress_ud) {
    (void)model; (void)vocab; (void)weights; (void)prompt; (void)n_predict; (void)ctx_size;
    (void)quality; (void)ssd_streaming; (void)ssd_streaming_cold; (void)ssd_streaming_preload_experts;
    (void)ssd_streaming_cache_bytes; (void)ssd_streaming_prefill_headroom_bytes; (void)power_percent;
    (void)prefill_chunk; (void)directional_steering_file; (void)directional_steering_attn;
    (void)directional_steering_ffn; (void)emit; (void)done; (void)emit_ud; (void)progress;
    (void)progress_ud;
    return 1;
}

static uint64_t mistral5_streamed_workspace(const ds4_engine *e, int ctx_size, bool *borrow) {
    (void)e; (void)ctx_size;
    if (borrow) *borrow = false;
    return 0;
}


static uint64_t mistral5_session_payload_bytes(ds4_session *s) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_session_payload_bytes_impl(s);
#else
    (void)s;
    return 0;
#endif
}

static int mistral5_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_session_save_payload(s, fp, err, errlen);
#else
    (void)s; (void)fp;
    snprintf(err, errlen, "mistral5: session payloads require Metal");
    return 1;
#endif
}

static int mistral5_session_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                         char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    return m5_session_load_payload(s, fp, h, remaining, err, errlen);
#else
    (void)s; (void)fp; (void)h; (void)remaining;
    snprintf(err, errlen, "mistral5: session payloads require Metal");
    return 1;
#endif
}

static uint64_t mistral5_stage_payload_bytes_session(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || layer_start != g->layer_start || layer_end != g->layer_end) return 0;
    return (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t) +
           mistral5_stage_payload_layers(layer_start, layer_end, g->pos);
#else
    (void)s; (void)layer_start; (void)layer_end;
    return 0;
#endif
}

static int mistral5_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                       char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "mistral5 stage is not ready for this layer snapshot");
        return 1;
    }
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g) || ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before mistral5 layer snapshot");
        return 1;
    }
    const ds4_stage_shard_header h = {
        .tag = M5_SESSION_PAYLOAD_TAG, .ctx = (uint32_t)s->ctx_size, .prefill_cap = s->prefill_cap,
        .graph_ctx = g->ctx_cap, .rows = g->pos, .layer_start = layer_start, .layer_end = layer_end,
    };
    if (ds4_stage_shard_write(fp, &h, err, errlen) != 0) return 1;
    return m5_payload_write_layers(fp, s, g, layer_start, layer_end, g->pos, err, errlen);
#else
    (void)s; (void)fp; (void)layer_start; (void)layer_end;
    snprintf(err, errlen, "mistral5: stage payloads require Metal");
    return 1;
#endif
}

static int mistral5_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes, const int *tokens,
                                       uint32_t n_tokens, uint32_t layer_start, uint32_t layer_end,
                                       bool *changed, char *err, size_t errlen) {
#ifdef DS4_HAS_MISTRAL5_GPU
    ds4_mistral5_gpu_graph *g = s ? s->m5_graph : NULL;
    if (!g || !s->m5_graph_ready || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested mistral5 stage shard does not match loaded slice");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    ds4_stage_shard_header h;
    if (ds4_stage_shard_read(fp, &h, &remaining, err, errlen) != 0) return 1;
    const uint32_t rows = h.rows;
    if (!ds4_stage_shard_matches(&h, M5_SESSION_PAYLOAD_TAG, n_tokens, layer_start, layer_end) ||
        rows == 0u || rows > g->ctx_cap || rows > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "mistral5 stage shard does not match this stage or context");
        return 1;
    }
    for (uint32_t i = 0u; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "stage shard token is outside vocabulary");
            return 1;
        }
    }
    *changed = true;
    s->checkpoint_valid = false;
    ds4_session_discard_deferred_logits(s);
    if (!m5_ws_claim(g->ws, s) || !m5_flush_keep_session(s, g) || ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before mistral5 shard restore");
        return 1;
    }
    m5_graph_reset(g);
    int rc = m5_payload_read_layers(fp, g, layer_start, layer_end, rows, &remaining, err, errlen);
    if (rc == 0 && remaining != 0u) {
        payload_set_err(err, errlen, "mistral5 stage shard has trailing payload bytes");
        rc = 1;
    }
    if (rc != 0) {
        m5_graph_reset(g);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->mtp_primed_pos = UINT32_MAX;
    s->logits_behind = true;
    token_vec_free(&s->checkpoint);
    memset(&s->checkpoint, 0, sizeof(s->checkpoint));
    for (uint32_t i = 0u; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return 0;
#else
    (void)s; (void)fp; (void)payload_bytes; (void)tokens; (void)n_tokens; (void)layer_start; (void)layer_end;
    (void)changed;
    snprintf(err, errlen, "mistral5: stage payloads require Metal");
    return 1;
#endif
}

static bool m5_stream_decode_experts(const ds4_weights *w, const ds4_layer_weights *l, uint32_t il) {
    (void)w; (void)l; (void)il;
#ifdef DS4_HAS_MISTRAL5_GPU
    return g_m5_ssd_streaming;
#else
    return false;
#endif
}

static uint64_t m5_stream_slot_bytes(uint64_t triplet_bytes) {
    return triplet_bytes;
}

static uint32_t m5_stream_min_cache_experts(const ds4_engine *e, const ds4_context_memory *mem) {
    (void)e;
    (void)mem;
    return 1u;
}

static bool m5_stream_static_map_supported(const ds4_weights *w) {
    (void)w;
#ifdef DS4_HAS_MISTRAL5_GPU
    return true;
#else
    return false;
#endif
}

const ds4_family_ops ds4_family_mistral5 = {
    .name = "Mistral 5",
    .load.validate_config = config_validate_mistral5_model,
    .load.check = mistral5_family_check,
    .load.ssd_static_decode_spans = true,
    .load.embedded_mtp = true,
    .weights.nextn_apart = true,
    .weights.nextn_on_last_stage = true,
    .weights.nextn_head_embeds = true,
    .weights.bind_output = weights_bind_mistral5_output,
    .weights.bind_layer = weights_bind_mistral5_layer,
    .weights.layer_has_required = weights_mistral5_layer_has_required,
    .weights.validate_layout = weights_validate_mistral5_layout,
    .weights.output_head = weights_norm_output_head,
    .weights.partial_output_head = weights_norm_partial_output_head,
    .chat.tokenize = mistral5_tokenize_text,
    .chat.tokenize_rendered = mistral5_tokenize_rendered,
    .chat.markers = mistral5_chat_markers,
    .chat.think_prefix = mistral5_chat_think_prefix,
    .chat.encode_prompt = mistral5_encode_chat_prompt,
    .chat.append_message = mistral5_chat_append_message,
    .chat.append_assistant_prefix = mistral5_chat_append_assistant_prefix,
    .chat.append_system_rendered = mistral5_chat_append_system_rendered,
    .load.vision_placeholders = false,
    .streaming.decode_experts_streamed = m5_stream_decode_experts,
    .streaming.static_map_supported = m5_stream_static_map_supported,
    .streaming.slot_bytes = m5_stream_slot_bytes,
    .streaming.min_cache_experts = m5_stream_min_cache_experts,
    .memory.graph_context = mistral5_graph_context,
    .memory.slice_context = mistral5_slice_context,
    .memory.session_context = mistral5_session_context,
    .memory.layer_kv_bytes = mistral5_layer_kv_bytes,
#ifdef DS4_HAS_MISTRAL5_GPU
    .memory.shares_workspace = m5_engine_shares_workspace,
    .memory.free_workspace = m5_workspace_free,
    .session.set_power = m5_family_set_power,
#endif
    .memory.streamed_workspace = mistral5_streamed_workspace,
    .session.create = mistral5_session_create,
    .stage.one_residual = false,
    .stage.payload_shape = &mistral5_payload_shape,
    .stage.reset = mistral5_stage_reset,
    .stage.output_head = mistral5_stage_output_head,
    .stage.eval = mistral5_stage_eval,
    .stage.verify = mistral5_stage_verify,
    .stage.payload_bytes = mistral5_stage_payload_bytes_session,
    .stage.save_payload = mistral5_stage_save_payload,
    .stage.load_payload = mistral5_stage_load_payload,
    .stage.lower_bytes = mistral5_stage_lower_bytes,
    .stage.export_lower = mistral5_stage_export_lower,
    .stage.import_lower = mistral5_stage_import_lower,
    .stage.range_bytes = mistral5_stage_range_bytes,
    .stage.export_range = mistral5_stage_export_range,
    .stage.import_range = mistral5_stage_import_range,
    .stage.seat_bytes = mistral5_stage_seat_bytes,
    .stage.export_seat = mistral5_stage_export_seat,
    .stage.seat = mistral5_stage_seat,
    .stage.seat_ring = mistral5_stage_seat_ring,
    .stage.carries = true,
    .stage.spec_ready = mistral5_stage_spec_ready,
    .stage.spec_drafts = mistral5_stage_spec_drafts,
    .stage.spec_judge = mistral5_stage_spec_judge,
    .stage.spec_commit = mistral5_stage_spec_commit,
    .stage.spec_draft = mistral5_stage_spec_draft,
    .session.payload_bytes = mistral5_session_payload_bytes,
    .session.save_payload = mistral5_session_save_payload,
    .session.load_payload = mistral5_session_load_payload,
    .decode = mistral5_decode,
    .prefill = mistral5_prefill,
    .release = mistral5_release,
    .verify = mistral5_verify,
    .spec.draft_tokens = mistral5_family_draft_tokens,
    .spec.argmax_cycle = mistral5_argmax_cycle,
    .spec.argmax_by_eval = true,
    .batch.group_width = DS4_SESSION_BATCH_ROWS,
#ifndef DS4_NO_GPU
    .batch.checked_descriptor = ds4_tp_batch_rows_descriptor,
#endif
    .batch.support_ok = mistral5_batch_support_ok,
    .batch.supported = mistral5_batch_supported,
    .batch.encode = mistral5_batch_encode,
    .batch.read_logits = mistral5_batch_read_logits,
    .batch.committed = mistral5_batch_committed,
    .batch.spec_wide = mistral5_batch_spec_wide,
    .batch.log_family = "mistral5",
    .tp.open = mistral5_tp_open,
    .tp.shard_spans = mistral5_tp_shard_spans,
    .tp.bind = mistral5_tp_bind,
    .tp.gate_schedule = mistral5_tp_gate_schedule,
    .tp.attention_cut = mistral5_tp_attention_cut,
    .tp.vocab_split_now = mistral5_tp_vocab_split_now,
    .tp.worker_head_unread = true,
    .tp.worker_cycle = mistral5_tp_worker_cycle,
    .tp.worker_verify = mistral5_tp_worker_verify,
    .tp.lockstep_min_rows = mistral5_tp_lockstep_min_rows,
    .tp.leader_alone = mistral5_tp_leader_alone,
    .tp.leader_alone_refused = mistral5_tp_leader_alone_refused,
    .tp.leader_alone_name = "Mistral 5",
    .tp.prefill_dense_shares_note = "; Mistral 5's GDP and query heads, the KV every rank's whole",
    .tp.prefill_dense_shares_unused = "Mistral 5 always uses its decode dense shares",
    .tp.prefill_expert_shares_unused = "Mistral 5 always uses its decode expert shares",
    .tp.expert_slots_unused = "Mistral 5 assigns experts by contiguous rank range",
#ifdef DS4_HAS_MISTRAL5_GPU
    .tp.free_pack = mistral5_engine_free_shared,
    .session.tp_local_state = m5_family_tp_local_state,
    .session.tp_state_split = m5_family_tp_state_split,
#endif
    .tp.disk_tables = mistral5_tp_disk_tables,
    .tp.residual_hash = mistral5_tp_residual_hash,
    .tp.coherent_gates = true,
    .tp.select_is_allreduce = true,
    .session.rewinds = true,
#ifdef DS4_HAS_MISTRAL5_GPU
    .session.draft_counts = m5_family_draft_counts,
    .session.rewind_state = m5_family_rewind_state,
#endif
    .session.cpu_refusal = "ds4: Mistral 5 sessions require Metal\n",
    .tools.collect_imatrix = mistral5_collect_imatrix,
    .tools.first_token_test = mistral5_first_token_test,
    .tools.generate = mistral5_generate,
    .tools.generate_by_session = true,
};
