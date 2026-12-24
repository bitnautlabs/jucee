#include "ds4_internal.h"
#include "models/muse/ds4_muse_unicode.inc"

#define MUSE_ARCH "muse-spark"
#define MUSE_KEY(name) MUSE_ARCH "." name
#define MUSE_MAX_EXPERT_USED 10u

static bool g_muse_ssd_prefill_stage_active;

static bool g_muse_sliding[DS4_MAX_LAYER];

bool ds4_muse_layer_is_sliding(uint32_t il) {
    return il < DS4_MAX_LAYER && g_muse_sliding[il];
}

static uint32_t muse_u32(const ds4_model *m, const char *key) {
    return required_u32(m, key);
}

static void config_validate_muse_model(const ds4_model *m) {
    ds4_shape s;
    memset(&s, 0, sizeof(s));
    s.name = "Muse Spark Open";
    s.family = DS4_MODEL_FAMILY_MUSE_SPARK;
    s.variant = DS4_VARIANT_MUSE_SPARK_OPEN;

    s.n_layer = muse_u32(m, MUSE_KEY("block_count"));
    s.n_embd = muse_u32(m, MUSE_KEY("embedding_length"));
    s.n_head = muse_u32(m, MUSE_KEY("attention.head_count"));
    s.n_head_kv = muse_u32(m, MUSE_KEY("attention.head_count_kv"));
    s.n_head_dim = muse_u32(m, MUSE_KEY("attention.key_length"));
    s.n_value_dim = muse_u32(m, MUSE_KEY("attention.value_length"));
    s.n_rot = s.n_head_dim;
    s.n_swa = muse_u32(m, MUSE_KEY("attention.sliding_window"));
    s.n_expert = muse_u32(m, MUSE_KEY("expert_count"));
    s.n_expert_used = muse_u32(m, MUSE_KEY("expert_used_count"));
    s.n_ff_exp = muse_u32(m, MUSE_KEY("expert_feed_forward_length"));
    s.n_moe_latent = muse_u32(m, MUSE_KEY("moe_latent_size"));
    s.n_hc = 1;
    s.rms_eps = required_f32(m, MUSE_KEY("attention.layer_norm_rms_epsilon"));
    s.post_norm_eps = required_f32(m, MUSE_KEY("post_norm_epsilon"));
    s.expert_weight_scale = required_f32(m, MUSE_KEY("expert_weights_scale"));
    s.logit_scale = required_f32(m, MUSE_KEY("logit_scale"));
    s.logit_softcap = required_f32(m, MUSE_KEY("final_logit_softcapping"));
    if (!model_get_f32_compat(m, MUSE_KEY("rope.freq_base_swa"), &s.rope_freq_base))
        s.rope_freq_base = required_f32(m, MUSE_KEY("rope.freq_base"));
    s.rope_scale_factor = 1.0f;

    config_expect_u32(MUSE_KEY("expert_gating_func"), muse_u32(m, MUSE_KEY("expert_gating_func")), 2);
    config_expect_bool(MUSE_KEY("expert_weights_norm"), required_bool(m, MUSE_KEY("expert_weights_norm")), true);
    if (s.n_value_dim != s.n_head_dim) ds4_die("Muse Spark's key and value lengths differ; the graph assumes one head width");
    if (s.n_head_kv == 0 || s.n_head % s.n_head_kv) ds4_die("Muse Spark's head_count is not a multiple of head_count_kv");
    if (s.n_expert_used == 0 || s.n_expert_used > s.n_expert) ds4_die("Muse Spark's expert_used_count is not within expert_count");

    ds4_array_ref tokens;
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING)
        ds4_die("Muse Spark's token table is missing");
    s.n_vocab = (uint32_t)tokens.len;

    family_limit("Muse Spark", "layer count", s.n_layer, DS4_MAX_LAYER);
    family_limit("Muse Spark", "head count", s.n_head, DS4_MAX_HEAD);
    family_limit("Muse Spark", "KV head count", s.n_head_kv, DS4_MAX_HEAD_KV);
    family_limit("Muse Spark", "head width", s.n_head_dim, DS4_MAX_HEAD_DIM);
    family_limit("Muse Spark", "expert count", s.n_expert, DS4_MAX_EXPERT);
    family_limit("Muse Spark", "experts a token", s.n_expert_used, MUSE_MAX_EXPERT_USED);
    family_limit("Muse Spark", "expert width", s.n_ff_exp, DS4_MAX_FF_EXP);
    family_limit("Muse Spark", "window", s.n_swa, DS4_MAX_SWA);

    ds4_array_ref pattern;
    if (!model_get_array(m, MUSE_KEY("attention.sliding_window_pattern"), &pattern) ||
        pattern.type != GGUF_VALUE_BOOL || pattern.len != s.n_layer) {
        fprintf(stderr, "ds4: Muse Spark's sliding_window_pattern is missing or does not name every layer\n");
        exit(1);
    }
    ds4_cursor c = cursor_at(m, pattern.data_pos);
    if (c.pos + pattern.len > c.size) ds4_die("Muse Spark's sliding_window_pattern runs past the header");
    memset(g_muse_sliding, 0, sizeof(g_muse_sliding));
    for (uint32_t il = 0; il < s.n_layer; il++) g_muse_sliding[il] = c.base[c.pos + il] != 0;

    g_ds4_shape = s;
}

static bool muse_family_check(ds4_engine *e, const ds4_engine_options *opt,
                              const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    (void)e; (void)gpu_cfg; (void)load; (void)opt;
    if (DS4_N_HEAD_DIM != 64u) {
        fprintf(stderr, "ds4: Muse Spark's attention kernels are instantiated at head dim 64; this file's is %u\n",
                DS4_N_HEAD_DIM);
        return false;
    }
    if (DS4_N_EXPERT > 256u || DS4_N_MOE_LATENT > 4096u) {
        fprintf(stderr, "ds4: Muse Spark's router takes up to 256 experts and its combine a 4096-wide latent; "
                        "this file has %u experts %u wide\n", DS4_N_EXPERT, DS4_N_MOE_LATENT);
        return false;
    }
    return true;
}

static const uint32_t muse_dense_types[] = {
    DS4_TENSOR_Q8_0, DS4_TENSOR_Q4_0, DS4_TENSOR_Q4_K, DS4_TENSOR_Q5_K, DS4_TENSOR_Q6_K,
    DS4_TENSOR_F16, DS4_TENSOR_BF16,
};
static const uint32_t muse_expert_types[] = {
    DS4_TENSOR_IQ2_XXS, DS4_TENSOR_Q2_K, DS4_TENSOR_Q4_K, DS4_TENSOR_Q5_K, DS4_TENSOR_Q6_K,
    DS4_TENSOR_Q8_0, DS4_TENSOR_MXFP4,
};

#define MUSE_NO_KERNEL "the engine has no kernel for that type"
#define MUSE_DENSE(t, d0, d1) \
    tensor_expect_types(t, 2, d0, d1, 0, muse_dense_types, sizeof(muse_dense_types) / sizeof(muse_dense_types[0]), \
                        MUSE_NO_KERNEL, "a dense projection")
#define MUSE_EXPERT(t, d0, d1, d2) \
    tensor_expect_types(t, 3, d0, d1, d2, muse_expert_types, sizeof(muse_expert_types) / sizeof(muse_expert_types[0]), \
                        MUSE_NO_KERNEL, "a routed expert")

static void weights_bind_muse_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    l->attn_norm         = required_tensorf(m, "blk.%u.attn_norm.weight", il);
    l->attn_q            = required_tensorf(m, "blk.%u.attn_q.weight", il);
    l->attn_k            = required_tensorf(m, "blk.%u.attn_k.weight", il);
    l->attn_v            = required_tensorf(m, "blk.%u.attn_v.weight", il);
    l->attn_gate         = required_tensorf(m, "blk.%u.attn_gate.weight", il);
    l->attn_output       = required_tensorf(m, "blk.%u.attn_output.weight", il);
    l->attn_q_norm       = required_tensorf(m, "blk.%u.attn_q_norm.weight", il);
    l->attn_k_norm       = required_tensorf(m, "blk.%u.attn_k_norm.weight", il);
    l->attn_resid_alpha  = required_tensorf(m, "blk.%u.attn_resid_alpha.weight", il);
    l->attn_resid_beta   = required_tensorf(m, "blk.%u.attn_resid_beta.weight", il);
    l->ffn_norm          = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
    l->ffn_gate_inp      = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
    l->ffn_exp_probs_b   = required_tensorf(m, "blk.%u.exp_probs_b.bias", il);
    l->ffn_latent_down   = required_tensorf(m, "blk.%u.ffn_latent_down.weight", il);
    l->ffn_pre_exp_norm  = required_tensorf(m, "blk.%u.ffn_pre_exp_norm.weight", il);
    l->ffn_gate_exps     = required_tensorf(m, "blk.%u.ffn_gate_exps.weight", il);
    l->ffn_up_exps       = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
    l->ffn_down_exps     = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
    l->ffn_post_exp_norm = required_tensorf(m, "blk.%u.ffn_post_exp_norm.weight", il);
    l->ffn_latent_up     = required_tensorf(m, "blk.%u.ffn_latent_up.weight", il);
    l->post_ffw_norm     = required_tensorf(m, "blk.%u.post_ffw_norm.weight", il);
    l->ffn_resid_alpha   = required_tensorf(m, "blk.%u.ffn_resid_alpha.weight", il);
    l->ffn_resid_beta    = required_tensorf(m, "blk.%u.ffn_resid_beta.weight", il);
}

static bool weights_muse_layer_has_required(const ds4_layer_weights *l, uint32_t il) {
    (void)il;
    return l->attn_norm && l->attn_q && l->attn_k && l->attn_v && l->attn_gate && l->attn_output &&
           l->attn_q_norm && l->attn_k_norm && l->attn_resid_alpha && l->attn_resid_beta &&
           l->ffn_norm && l->ffn_gate_inp && l->ffn_exp_probs_b && l->ffn_latent_down &&
           l->ffn_pre_exp_norm && l->ffn_gate_exps && l->ffn_up_exps && l->ffn_down_exps &&
           l->ffn_post_exp_norm && l->ffn_latent_up && l->post_ffw_norm &&
           l->ffn_resid_alpha && l->ffn_resid_beta;
}

static void weights_validate_muse_layout(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end,
                                         bool require_token_embd, bool require_output) {
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM, L = DS4_N_MOE_LATENT;
    const uint64_t QD = (uint64_t)DS4_N_HEAD * D, KD = (uint64_t)DS4_N_HEAD_KV * D;
    const uint64_t N = DS4_N_EXPERT, FF = DS4_N_FF_EXP;
    static const uint32_t embd_types[] = {
        DS4_TENSOR_Q4_0, DS4_TENSOR_Q4_K, DS4_TENSOR_Q8_0, DS4_TENSOR_F16, DS4_TENSOR_BF16, DS4_TENSOR_F32,
    };
    if (require_token_embd)
        tensor_expect_types(w->token_embd, 2, E, DS4_N_VOCAB, 0, embd_types,
                            sizeof(embd_types) / sizeof(embd_types[0]), MUSE_NO_KERNEL, "the token embedding");
    if (require_output) {
        tensor_expect_layout(w->output_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_types(w->output, 2, E, DS4_N_VOCAB, 0, muse_dense_types,
                            sizeof(muse_dense_types) / sizeof(muse_dense_types[0]), MUSE_NO_KERNEL, "the output head");
    }
    if (layer_end == UINT32_MAX) layer_end = DS4_N_LAYER - 1u;
    if (layer_start >= DS4_N_LAYER || layer_end >= DS4_N_LAYER || layer_end < layer_start)
        ds4_die("invalid layer range in Muse Spark weight layout validation");
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        tensor_expect_layout(l->attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        MUSE_DENSE(l->attn_q, E, QD);
        MUSE_DENSE(l->attn_k, E, KD);
        MUSE_DENSE(l->attn_v, E, KD);
        MUSE_DENSE(l->attn_gate, E, QD);
        MUSE_DENSE(l->attn_output, QD, E);
        tensor_expect_layout(l->attn_q_norm, DS4_TENSOR_F32, 1, D, 0, 0);
        tensor_expect_layout(l->attn_k_norm, DS4_TENSOR_F32, 1, D, 0, 0);
        tensor_expect_layout(l->attn_resid_alpha, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->attn_resid_beta, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_F32, 2, E, N, 0);
        tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, N, 0, 0);
        MUSE_DENSE(l->ffn_latent_down, E, L);
        tensor_expect_layout(l->ffn_pre_exp_norm, DS4_TENSOR_F32, 1, L, 0, 0);
        MUSE_EXPERT(l->ffn_gate_exps, L, FF, N);
        MUSE_EXPERT(l->ffn_up_exps, L, FF, N);
        MUSE_EXPERT(l->ffn_down_exps, FF, L, N);
        tensor_expect_layout(l->ffn_post_exp_norm, DS4_TENSOR_F32, 1, L, 0, 0);
        MUSE_DENSE(l->ffn_latent_up, L, E);
        tensor_expect_layout(l->post_ffw_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_resid_alpha, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->ffn_resid_beta, DS4_TENSOR_F32, 1, E, 0, 0);
    }
}

static bool muse_in_ranges(const ds4_muse_urange *ranges, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid].lo) hi = mid;
        else if (cp > ranges[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

#define MUSE_RANGES(name) ds4_muse_##name##_ranges, sizeof(ds4_muse_##name##_ranges) / sizeof(ds4_muse_##name##_ranges[0])

typedef struct {
    uint32_t cp;
    uint64_t next;
    bool valid, letter, mark, number, space, newline;
    bool upset;
    bool loset;
} muse_char;

static muse_char muse_char_at(const char *s, uint64_t len, uint64_t pos) {
    muse_char c;
    memset(&c, 0, sizeof(c));
    if (pos >= len) return c;
    c.cp = utf8_peek_one(s, len, pos, &c.next);
    c.valid = true;
    c.letter = muse_in_ranges(MUSE_RANGES(letter), c.cp);
    c.mark = muse_in_ranges(MUSE_RANGES(mark), c.cp);
    c.number = muse_in_ranges(MUSE_RANGES(number), c.cp);
    c.space = muse_in_ranges(MUSE_RANGES(space), c.cp);
    c.newline = c.cp == '\r' || c.cp == '\n';
    const bool upper = muse_in_ranges(MUSE_RANGES(upper), c.cp);
    const bool lower = muse_in_ranges(MUSE_RANGES(lower), c.cp);
    c.upset = (c.letter && !lower) || c.mark;
    c.loset = (c.letter && !upper) || c.mark;
    return c;
}

static uint64_t muse_contraction_end(const char *s, uint64_t len, uint64_t pos) {
    if (pos + 1 >= len || s[pos] != '\'') return pos;
    const char a = (char)tolower((unsigned char)s[pos + 1]);
    const char b = pos + 2 < len ? (char)tolower((unsigned char)s[pos + 2]) : 0;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return pos + 3;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return pos + 2;
    return pos;
}

static uint64_t muse_piece_end(const char *s, uint64_t len, uint64_t pos) {
    const muse_char c0 = muse_char_at(s, len, pos);
    if (!c0.valid) return next_utf8_char(s, len, pos);

    {
        uint64_t p = pos;
        if (!c0.letter && !c0.number && !c0.newline) p = c0.next;
        uint64_t q = p;
        uint32_t n_up = 0, n_lo = 0;
        for (;;) {
            const muse_char c = muse_char_at(s, len, q);
            if (!c.valid || !c.upset) break;
            q = c.next;
            n_up++;
        }
        uint64_t r = q;
        for (;;) {
            const muse_char c = muse_char_at(s, len, r);
            if (!c.valid || !c.loset) break;
            r = c.next;
            n_lo++;
        }
        if (n_up + n_lo > 0) return muse_contraction_end(s, len, r);
    }

    if (c0.number) {
        uint64_t p = c0.next;
        for (int n = 1; n < 3; n++) {
            const muse_char c = muse_char_at(s, len, p);
            if (!c.valid || !c.number) break;
            p = c.next;
        }
        return p;
    }

    {
        uint64_t p = pos;
        muse_char c = c0;
        if (c0.cp == ' ') {
            p = c0.next;
            c = muse_char_at(s, len, p);
        }
        if (c.valid && !c.space && !c.letter && !c.number) {
            for (;;) {
                c = muse_char_at(s, len, p);
                if (!c.valid || c.space || c.letter || c.number) break;
                p = c.next;
            }
            while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
            return p;
        }
    }

    if (c0.space) {
        uint64_t p = pos, last_newline_end = 0, last_start = pos;
        uint32_t n = 0;
        for (;;) {
            const muse_char c = muse_char_at(s, len, p);
            if (!c.valid || !c.space) break;
            last_start = p;
            if (c.newline) last_newline_end = c.next;
            p = c.next;
            n++;
        }
        if (last_newline_end) return last_newline_end;
        if (n > 1 && p < len) return last_start;
        return p;
    }

    return c0.next > pos ? c0.next : next_utf8_char(s, len, pos);
}

static void bpe_tokenize_text_o200k(const ds4_vocab *vocab, const char *text, uint64_t base, token_vec *out) {
    const uint64_t len = strlen(text);
    uint64_t pos = 0;
    while (pos < len) {
        uint64_t end = muse_piece_end(text, len, pos);
        if (end <= pos) end = next_utf8_char(text, len, pos);
        if (end <= pos) end = pos + 1;
        bpe_emit_piece(vocab, (ds4_str){ text + pos, end - pos }, base + pos, out);
        pos = end;
    }
}

static void vocab_muse_markers(ds4_vocab *vocab, const ds4_model *model) {
    if (!model_get_token_id(model, "tokenizer.ggml.bos_token_id", &vocab->bos_id))
        vocab->bos_id = vocab_lookup(vocab, "<|begin_of_text|>");
    vocab->start_id = vocab_lookup(vocab, "<|start|>");
    vocab->message_id = vocab_lookup(vocab, "<|message|>");
    vocab->eom_id = vocab_lookup(vocab, "<|eom|>");
    vocab->eot_id = vocab_lookup(vocab, "<|eot|>");
    vocab->eos_id = vocab->eot_id;
    vocab->endoftext_id = vocab_lookup(vocab, "<|end_of_text|>");
    vocab->system_id = -1;
    vocab->user_id = -1;
    vocab->assistant_id = -1;
    vocab->observation_id = -1;
    vocab->sop_id = -1;
    vocab->think_start_id = -1;
    vocab->think_end_id = -1;
    vocab->tool_call_start_id = -1;
    vocab->tool_call_end_id = -1;
    vocab->tool_response_start_id = -1;
    vocab->tool_response_end_id = -1;
    vocab->arg_key_start_id = -1;
    vocab->arg_key_end_id = -1;
    vocab->arg_value_start_id = -1;
    vocab->arg_value_end_id = -1;
    vocab->dsml_id = -1;
    vocab->im_start_id = -1;
    vocab->im_end_id = -1;
}

typedef struct { char *p; size_t len, cap; } muse_sb;

static void muse_sb_put(muse_sb *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 256;
        while (cap < b->len + n + 1) cap *= 2;
        b->p = xrealloc(b->p, cap);
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void muse_sb_cstr(muse_sb *b, const char *s) { muse_sb_put(b, s, strlen(s)); }

static char *muse_sb_take(muse_sb *b) {
    if (!b->p) {
        b->p = xmalloc(1);
        b->p[0] = '\0';
    }
    return b->p;
}

static void muse_sb_esc(muse_sb *b, const char *s) {
    static const struct { const char *from, *to; } reps[] = {
        {"<|", "< |"}, {"<image>", "< image>"}, {"<video>", "< video>"}, {"<audio>", "< audio>"},
    };
    while (*s) {
        bool replaced = false;
        for (size_t i = 0; i < sizeof(reps) / sizeof(reps[0]); i++) {
            const size_t n = strlen(reps[i].from);
            if (!strncmp(s, reps[i].from, n)) {
                muse_sb_cstr(b, reps[i].to);
                s += n;
                replaced = true;
                break;
            }
        }
        if (!replaced) muse_sb_put(b, s++, 1);
    }
}

char *ds4_muse_escape(const char *text) {
    muse_sb b = {0};
    muse_sb_esc(&b, text ? text : "");
    return muse_sb_take(&b);
}

static void muse_sb_esc_header(muse_sb *b, const char *s) {
    muse_sb tmp = {0};
    muse_sb_esc(&tmp, s);
    for (size_t i = 0; i < tmp.len; i++) {
        const char ch = tmp.p[i] == '\r' || tmp.p[i] == '\n' ? ' ' : tmp.p[i];
        muse_sb_put(b, &ch, 1);
    }
    free(tmp.p);
}

static void muse_replace_all(muse_sb *out, const char *s, const char *from, const char *to) {
    const size_t n = strlen(from);
    while (*s) {
        if (!strncmp(s, from, n)) {
            muse_sb_cstr(out, to);
            s += n;
        } else {
            muse_sb_put(out, s++, 1);
        }
    }
}

const char *ds4_muse_reasoning_strength(ds4_think_mode mode) {
    switch (mode) {
    case DS4_THINK_NONE:
    case DS4_THINK_LOW: return "8";
    case DS4_THINK_MEDIUM: return "32";
    case DS4_THINK_HIGH: return "256";
    case DS4_THINK_MAX: return "512";
    }
    return "512";
}

static const char *muse_current_date(char *buf, size_t cap) {
    const char *pinned = getenv("DS4_MUSE_CURRENT_DATE");
    if (pinned && pinned[0]) {
        snprintf(buf, cap, "%s", pinned);
        return buf;
    }
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(buf, cap, "%Y-%m-%d", &tm);
    return buf;
}

char *ds4_muse_system_text(const char *instructions, const char *tools_text,
                           const char *first_tool, ds4_think_mode mode) {
    muse_sb b = {0};
    char date[32];
    muse_sb_cstr(&b, "You are a helpful AI assistant.\n\nKnowledge cutoff: 2026-01-04.\n\nCurrent date: ");
    muse_sb_cstr(&b, muse_current_date(date, sizeof(date)));
    muse_sb_cstr(&b, ".");

    bool has_strength = false;
    if (instructions && instructions[0]) {
        muse_sb esc = {0}, r1 = {0}, r2 = {0}, r3 = {0}, r4 = {0};
        muse_sb_esc(&esc, instructions);
        muse_replace_all(&r1, muse_sb_take(&esc), "Reasoning effort", "Reasoning strength");
        muse_replace_all(&r2, muse_sb_take(&r1), "Reasoning Effort", "Reasoning Strength");
        muse_replace_all(&r3, muse_sb_take(&r2), "reasoning effort", "reasoning strength");
        muse_replace_all(&r4, muse_sb_take(&r3), "REASONING EFFORT", "REASONING STRENGTH");
        const char *text = muse_sb_take(&r4);
        if (text[0]) {
            muse_sb_cstr(&b, "\n\n");
            muse_sb_cstr(&b, text);
            char *lower = xmalloc(strlen(text) + 1);
            for (size_t i = 0; ; i++) {
                lower[i] = (char)tolower((unsigned char)text[i]);
                if (!text[i]) break;
            }
            has_strength = strstr(lower, "reasoning strength:") != NULL;
            free(lower);
        }
        free(esc.p); free(r1.p); free(r2.p); free(r3.p); free(r4.p);
    }
    if (tools_text && tools_text[0]) {
        muse_sb_cstr(&b, "\n\n");
        muse_sb_cstr(&b, tools_text);
    }
    if (!has_strength) {
        muse_sb_cstr(&b, "\n\nReasoning strength: ");
        muse_sb_cstr(&b, ds4_muse_reasoning_strength(mode));
        muse_sb_cstr(&b, ".");
    }
    muse_sb_cstr(&b, "\n\nUse the appropriate recipient for each message:\n\n"
                     "- \"self\": private reasoning and tool planning.\n"
                     "- \"commentary\": user-visible intermediate updates while the assistant will continue "
                     "working, including messages sent to the user before or between tool calls.\n");
    const bool tools = tools_text && tools_text[0];
    if (tools) muse_sb_cstr(&b, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    muse_sb_cstr(&b, "- \"user\": messages that end the assistant turn, such as a completed response or "
                     "clarification question that waits for the user's reply; do not use for pre-tool "
                     "updates or partial responses.\n\n"
                     "# Valid recipients: \"self\", \"commentary\"");
    if (tools && first_tool && first_tool[0]) {
        muse_sb_cstr(&b, ", \"[func_name] (e.g., ");
        muse_sb_esc_header(&b, first_tool);
        muse_sb_cstr(&b, ")\"");
    }
    muse_sb_cstr(&b, ", \"user\".");
    return muse_sb_take(&b);
}

static void muse_open(const ds4_vocab *vocab, const char *header, token_vec *out) {
    token_vec_push(out, vocab->start_id);
    bpe_tokenize_text(vocab, header, out);
    token_vec_push(out, vocab->message_id);
}

static void muse_text(const ds4_vocab *vocab, const char *text, token_vec *out) {
    if (text && text[0]) bpe_tokenize_text(vocab, text, out);
}

static void muse_escaped_text(const ds4_vocab *vocab, const char *text, token_vec *out) {
    if (!text || !text[0]) return;
    muse_sb b = {0};
    muse_sb_esc(&b, text);
    muse_text(vocab, muse_sb_take(&b), out);
    free(b.p);
}

static void muse_system_block(const ds4_vocab *vocab, const char *instructions,
                              ds4_think_mode mode, token_vec *out) {
    char *text = ds4_muse_system_text(instructions, NULL, NULL, mode);
    muse_open(vocab, "system", out);
    muse_text(vocab, text, out);
    token_vec_push(out, vocab->eot_id);
    free(text);
}

static void muse_chat_think_prefix(const ds4_vocab *vocab, ds4_think_mode mode, token_vec *out) {
    if (out->len == 1 && out->v[0] == vocab->bos_id) muse_system_block(vocab, NULL, mode, out);
}

static void muse_encode_chat_prompt(const ds4_vocab *vocab, const char *system, const char *prompt,
                                    ds4_think_mode mode, token_vec *out) {
    if (vocab->bos_id < 0 || vocab->start_id < 0 || vocab->message_id < 0 || vocab->eot_id < 0)
        ds4_die("this tokenizer does not provide the Muse Spark chat markers; use raw prompt tokenization");
    chat_push_bos_sequence(vocab, out);
    muse_system_block(vocab, system, mode, out);
    muse_open(vocab, "user", out);
    muse_escaped_text(vocab, prompt, out);
    token_vec_push(out, vocab->eot_id);
    muse_open(vocab, "assistant", out);
    out->len--;
}

static void muse_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                                     const char *content) {
    if (!strcmp(role, "system") || !strcmp(role, "developer")) {
        muse_open(vocab, role, tokens);
        muse_escaped_text(vocab, content, tokens);
        token_vec_push(tokens, vocab->eot_id);
    } else if (!strcmp(role, "assistant")) {
        const bool rendered = !strncmp(content, " to=", 4) || !strncmp(content, "<|start|>", 9);
        if (rendered) {
            if (content[0] == ' ') {
                token_vec_push(tokens, vocab->start_id);
                bpe_tokenize_text(vocab, "assistant", tokens);
            }
            tokenize_rendered_chat_vocab(vocab, content, tokens);
            const int last = tokens->len ? tokens->v[tokens->len - 1] : -1;
            if (last != vocab->eot_id && last != vocab->eom_id) token_vec_push(tokens, vocab->eot_id);
        } else {
            muse_open(vocab, "assistant to=user", tokens);
            muse_escaped_text(vocab, content, tokens);
            token_vec_push(tokens, vocab->eot_id);
        }
    } else if (!strcmp(role, "tool") || !strcmp(role, "function")) {
        muse_open(vocab, "tool", tokens);
        bpe_tokenize_text(vocab, "<tool_output>\n", tokens);
        muse_escaped_text(vocab, content, tokens);
        bpe_tokenize_text(vocab, "\n</tool_output>", tokens);
        token_vec_push(tokens, vocab->eot_id);
    } else {
        muse_open(vocab, "user", tokens);
        muse_escaped_text(vocab, content, tokens);
        token_vec_push(tokens, vocab->eot_id);
    }
}

static void muse_chat_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode mode, token_vec *out) {
    (void)mode;
    token_vec_push(out, vocab->start_id);
    bpe_tokenize_text(vocab, "assistant", out);
}

static uint64_t ds4_muse_payload_layer_bytes(uint32_t il, uint32_t rows) {
    const uint32_t ring = 2u * DS4_N_SWA;
    const uint32_t n = ds4_muse_layer_is_sliding(il) && rows > ring ? ring : rows;
    return 2u * (uint64_t)DS4_N_HEAD_KV * n * DS4_N_HEAD_DIM * sizeof(uint16_t);
}

static void ds4_muse_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx, uint32_t kv_heads,
                                    uint32_t rows, uint32_t vocab) {
    const uint32_t v[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, ctx, prefill_cap, graph_ctx, 2u * DS4_N_SWA,
        DS4_N_EMBD, rows, DS4_N_LAYER, DS4_N_HEAD_DIM, kv_heads, vocab, DS4_MUSE_PAYLOAD_TAG,
    };
    memcpy(h, v, sizeof(v));
}

static bool ds4_muse_payload_header_ok(const uint32_t *h, uint32_t vocab, uint32_t kv_heads) {
    return h[0] == DS4_SESSION_PAYLOAD_MAGIC && h[1] == DS4_SESSION_PAYLOAD_VERSION && h[12] == DS4_MUSE_PAYLOAD_TAG &&
           h[8] == DS4_N_LAYER && h[9] == DS4_N_HEAD_DIM && h[10] == kv_heads && h[11] == vocab &&
           h[6] == DS4_N_EMBD && h[5] == 2u * DS4_N_SWA;
}

static uint64_t muse_stage_payload_layers_bytes(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    uint64_t bytes = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++) bytes += ds4_muse_payload_layer_bytes(il, rows);
    return bytes;
}

static void muse_stage_payload_header(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx,
                                      uint32_t rows, uint32_t vocab) {
    ds4_muse_payload_header(h, ctx, prefill_cap, graph_ctx, DS4_N_HEAD_KV, rows, vocab);
}

static bool muse_stage_payload_header_ok(const uint32_t *h, uint32_t vocab) {
    return ds4_muse_payload_header_ok(h, vocab, DS4_N_HEAD_KV);
}

static const ds4_stage_payload_shape muse_payload_shape = {
    DS4_MUSE_PAYLOAD_TAG, 0, muse_stage_payload_layers_bytes, muse_stage_payload_header,
    muse_stage_payload_header_ok,
};

#ifndef DS4_NO_GPU

#define MUSE_PREFILL_CAP 2048u
#define MUSE_ROWS_ALIGN 32u
#define MUSE_ROWS_PART_MIN 544u

typedef struct {
    bool on;
    uint32_t pos0;
    uint32_t row0[DS4_ROWS_MAX_WORLD], rows[DS4_ROWS_MAX_WORLD];
} muse_rows_cut;

struct ds4_muse_graph {
    uint32_t ctx, pos, prefill_cap, ring_cap, layer_start, layer_end;
    bool valid;
    uint64_t allocation_bytes;
    uint32_t tp_world, tp_rank, tp_first, tp_count;
    bool tp_attn;
    uint32_t tp_kv0, tp_nkv;
    uint32_t tp_kv_first[DS4_ROWS_MAX_WORLD], tp_kv_count[DS4_ROWS_MAX_WORLD];
    bool tp_vocab_slice;
    uint32_t tp_vocab_v0, tp_vocab_nv;
    ds4_gpu_tensor **tp_out, **tp_in, **tp_batch_out, **tp_batch_in;
    ds4_gpu_tensor *tp_bounce_out, *tp_bounce_in;
    ds4_gpu_tensor *tp_sum;
    bool rows_cache;
    bool cache_whole;
    uint32_t tp_bound_world;
    bool tp_bound_attn, tp_bound_rows_cache, tp_bound_vocab_slice;
    uint32_t full_pos;
    muse_rows_cut rows;
    ds4_gpu_tensor *rows_kv_out, *rows_kv_in[DS4_MAX_LAYER], *rows_mix, *rows_part_out, *rows_part_in;
    int32_t *stream_sel, *stream_ids;
    uint32_t stream_n;
    const ds4_vision_span *vis_spans;
    size_t vis_span_count;
    ds4_gpu_tensor *k_cache[DS4_MAX_LAYER], *v_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *tokens, *x, *x2, *a, *q, *k, *v, *g, *qn, *kn, *heads, *o, *h, *f, *router,
                   *selected, *weights, *reduce_scale, *ld, *l, *mid, *part, *lists, *counts, *m, *u, *mask,
                   *xn, *logits, *batch_logits, *batch_argmax, *attn_part;
    ds4_gpu_tensor *win_xn, *win_logits, *held_tokens, *held_argmax;
    uint32_t win_rows;
    bool verify_head_submit;
    bool held_encode;
    bool win_logits_pending;
    uint32_t win_logits_row;
    float *win_host;
    ds4_dflash_draft df;
    float *df_sel;
    bool df_verify;
    bool df_lazy;
    uint32_t df_behind;
    bool df_keep_pending;
    uint32_t df_keep_pos, df_keep_rows;
    ds4_steering steer;
    bool owns_scratch;
};

#define MUSE_SHARED_SCRATCH(X) \
    X(tokens) X(x) X(x2) X(a) X(o) X(h) X(f) X(u) X(q) X(g) X(qn) X(heads) X(k) X(v) X(kn) X(router) \
    X(selected) X(weights) X(reduce_scale) X(ld) X(l) X(m) X(mid) X(part) X(lists) X(counts)

static uint64_t g_muse_session_bytes;
static uint64_t g_muse_shared_bytes;
static uint32_t g_muse_sessions;
static uint32_t g_muse_tp_plan_world;
static bool g_muse_tp_attn_split, g_muse_tp_vocab_split, g_muse_tp_rows;

static uint32_t muse_cache_rows(const struct ds4_muse_graph *g, uint32_t il) {
    return ds4_muse_layer_is_sliding(il) ? g->ring_cap : g->ctx;
}

static ds4_gpu_tensor *muse_cache_view(ds4_gpu_tensor *cache, const struct ds4_muse_graph *g, uint32_t il,
                                       uint32_t head0, uint32_t heads) {
    const uint64_t head_bytes = (uint64_t)muse_cache_rows(g, il) * DS4_N_HEAD_DIM * sizeof(uint16_t);
    return ds4_gpu_tensor_view(cache, (uint64_t)head0 * head_bytes, (uint64_t)heads * head_bytes);
}

static uint64_t muse_rows_in_bytes(void) {
    return (uint64_t)DS4_N_MOE_LATENT * sizeof(float) + (uint64_t)DS4_N_EXPERT_USED * (sizeof(int32_t) + sizeof(float));
}

static uint64_t muse_rows_kv_bytes(uint32_t rows) {
    return 2ull * rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float);
}

static uint64_t muse_rows_part_bytes(uint32_t rows) {
    return (uint64_t)rows * DS4_N_MOE_LATENT * sizeof(int64_t);
}

static uint64_t muse_rows_bytes(uint32_t world, uint32_t cap, uint32_t ls, uint32_t le) {
    if (world < 2u) return 0;
    const uint64_t W = world;
    return muse_rows_kv_bytes(cap) * (1u + (uint64_t)(le - ls + 1u) * (W - 1u)) + W * cap * muse_rows_in_bytes() +
           (2u * W - 1u) * muse_rows_part_bytes(cap);
}

static uint64_t muse_graph_bytes(uint32_t ctx, uint32_t cap, uint32_t ring, uint32_t ls, uint32_t le,
                                 uint64_t *cache_bytes, uint64_t *scratch_bytes) {
    const uint64_t E = DS4_N_EMBD, QD = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, KD = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t LAT = DS4_N_MOE_LATENT, FF = DS4_N_FF_EXP, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    uint64_t caches = 0;
    for (uint32_t il = ls; il <= le; il++)
        caches += 2u * KD * (ds4_muse_layer_is_sliding(il) ? ring : ctx) * sizeof(uint16_t);
    const uint64_t rows = cap;
    uint64_t scratch = rows * sizeof(int32_t);
    scratch += rows * E * sizeof(float) * 7u;
    scratch += rows * QD * sizeof(float) * 4u;
    scratch += rows * KD * sizeof(float) * 3u;
    scratch += rows * NE * sizeof(float);
    scratch += rows * K * (sizeof(int32_t) + 2u * sizeof(float));
    scratch += rows * LAT * sizeof(float) * 3u;
    scratch += rows * K * FF * sizeof(float);
    scratch += rows * K * LAT * sizeof(float);
    scratch += NE * rows * K * sizeof(int32_t) + NE * sizeof(int32_t);
    scratch += rows * ring * sizeof(uint16_t);
    scratch += E * sizeof(float) + (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (cache_bytes) *cache_bytes = caches;
    if (scratch_bytes) *scratch_bytes = scratch;
    return caches + scratch;
}

static uint64_t muse_session_scratch_bytes(uint32_t cap, uint32_t ring) {
    return (uint64_t)cap * ring * sizeof(uint16_t) + DS4_N_EMBD * sizeof(float) + (uint64_t)DS4_N_VOCAB * sizeof(float);
}

static uint32_t muse_win_rows(uint32_t cap) {
    return cap < DS4_SPEC_WINDOW_CHUNK ? cap : DS4_SPEC_WINDOW_CHUNK;
}

static uint64_t muse_draft_bytes(const ds4_dflash_weights *dw, uint32_t cap, bool streamed) {
    uint64_t bytes = ds4_dflash_draft_bytes(dw, cap) + (uint64_t)dw->block_size * dw->sel_rank * sizeof(float);
    if (!streamed)
        bytes += (uint64_t)muse_win_rows(cap) *
                 (((uint64_t)DS4_N_EMBD + 2u * DS4_N_VOCAB) * sizeof(float) + 2u * sizeof(int32_t));
    return bytes;
}

static uint32_t muse_prefill_cap(uint32_t ctx) {
    uint32_t cap = MUSE_PREFILL_CAP < DS4_N_SWA ? MUSE_PREFILL_CAP : DS4_N_SWA;
    return cap < ctx ? cap : ctx;
}

static uint64_t muse_graph_slice_bytes(uint32_t ctx, uint32_t ls, uint32_t le,
                                       uint64_t *cache_bytes, uint64_t *scratch_bytes) {
    return muse_graph_bytes(ctx, muse_prefill_cap(ctx), 2u * DS4_N_SWA, ls, le, cache_bytes, scratch_bytes);
}

static ds4_gpu_tensor *muse_alloc(struct ds4_muse_graph *g, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (t) g->allocation_bytes += bytes;
    return t;
}

static void muse_graph_free(struct ds4_muse_graph *g) {
    if (!g) return;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(g->k_cache[il]);
        ds4_gpu_tensor_free(g->v_cache[il]);
        ds4_gpu_tensor_free(g->rows_kv_in[il]);
    }
    if (g->owns_scratch) {
#define MUSE_SCRATCH_FREE(field) ds4_gpu_tensor_free(g->field);
        MUSE_SHARED_SCRATCH(MUSE_SCRATCH_FREE)
#undef MUSE_SCRATCH_FREE
    }
    ds4_gpu_tensor *own[] = { g->mask, g->xn, g->logits, g->batch_logits, g->batch_argmax, g->attn_part,
        g->tp_bounce_out, g->tp_bounce_in, g->tp_sum, g->steer.dirs, g->win_xn, g->win_logits,
        g->held_tokens, g->held_argmax, g->rows_kv_out, g->rows_mix, g->rows_part_out, g->rows_part_in };
    for (size_t i = 0; i < sizeof(own) / sizeof(own[0]); i++) ds4_gpu_tensor_free(own[i]);
    free(g->stream_sel);
    free(g->stream_ids);
    free(g->win_host);
    ds4_dflash_draft_free(&g->df);
    free(g->df_sel);
    free(g);
}

static uint64_t muse_scratch_bytes(const struct ds4_muse_graph *g) {
    uint64_t total = 0;
#define MUSE_SCRATCH_COUNT(field) total += ds4_gpu_tensor_bytes(g->field);
    MUSE_SHARED_SCRATCH(MUSE_SCRATCH_COUNT)
#undef MUSE_SCRATCH_COUNT
    return total;
}

static void muse_scratch_borrow(struct ds4_muse_graph *g, const struct ds4_muse_graph *shared) {
#define MUSE_SCRATCH_BORROW(field) g->field = shared->field;
    MUSE_SHARED_SCRATCH(MUSE_SCRATCH_BORROW)
#undef MUSE_SCRATCH_BORROW
    g->owns_scratch = false;
}

static struct ds4_muse_graph *muse_graph_alloc(uint32_t ctx, uint32_t ls, uint32_t le, uint32_t kv_heads,
                                               const struct ds4_muse_graph *shared) {
    struct ds4_muse_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->ctx = ctx;
    g->layer_start = ls;
    g->layer_end = le;
    g->ring_cap = 2u * DS4_N_SWA;
    g->prefill_cap = muse_prefill_cap(ctx);
    g->valid = true;
    g->stream_sel = calloc((size_t)g->prefill_cap * DS4_N_EXPERT_USED, sizeof(int32_t));
    g->stream_ids = calloc(DS4_N_EXPERT, sizeof(int32_t));
    const uint64_t E = DS4_N_EMBD, QD = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, KD = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t LAT = DS4_N_MOE_LATENT, FF = DS4_N_FF_EXP, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED, R = g->prefill_cap;
    bool ok = true;
    for (uint32_t il = ls; ok && il <= le; il++) {
        const uint64_t bytes = (uint64_t)kv_heads * DS4_N_HEAD_DIM * muse_cache_rows(g, il) * sizeof(uint16_t);
        ok = (g->k_cache[il] = muse_alloc(g, bytes)) && (g->v_cache[il] = muse_alloc(g, bytes));
    }
    if (shared) muse_scratch_borrow(g, shared);
    else g->owns_scratch = true;
    ok = ok && (shared || ((g->tokens = muse_alloc(g, R * sizeof(int32_t))) &&
         (g->x = muse_alloc(g, R * E * 4)) && (g->x2 = muse_alloc(g, R * E * 4)) && (g->a = muse_alloc(g, R * E * 4)) &&
         (g->o = muse_alloc(g, R * E * 4)) && (g->h = muse_alloc(g, R * E * 4)) && (g->f = muse_alloc(g, R * E * 4)) &&
         (g->u = muse_alloc(g, R * E * 4)) &&
         (g->q = muse_alloc(g, R * QD * 4)) && (g->g = muse_alloc(g, R * QD * 4)) && (g->qn = muse_alloc(g, R * QD * 4)) &&
         (g->heads = muse_alloc(g, R * QD * 4)) &&
         (g->k = muse_alloc(g, R * KD * 4)) && (g->v = muse_alloc(g, R * KD * 4)) && (g->kn = muse_alloc(g, R * KD * 4)) &&
         (g->router = muse_alloc(g, R * NE * 4)) && (g->selected = muse_alloc(g, R * K * 4)) &&
         (g->weights = muse_alloc(g, R * K * 4)) && (g->reduce_scale = muse_alloc(g, R * K * 4)) &&
         (g->ld = muse_alloc(g, R * LAT * 4)) && (g->l = muse_alloc(g, R * LAT * 4)) && (g->m = muse_alloc(g, R * LAT * 4)) &&
         (g->mid = muse_alloc(g, R * K * FF * 4)) && (g->part = muse_alloc(g, R * K * LAT * 4)) &&
         (g->lists = muse_alloc(g, NE * R * K * 4)) && (g->counts = muse_alloc(g, NE * 4)))) &&
         (g->mask = muse_alloc(g, R * g->ring_cap * 2)) && (g->xn = muse_alloc(g, E * 4)) &&
        (g->logits = muse_alloc(g, (uint64_t)DS4_N_VOCAB * 4));
    if (!ok) {
        fprintf(stderr, "ds4: Muse Spark could not allocate its graph for %u tokens of context\n", ctx);
        muse_graph_free(g);
        return NULL;
    }
    return g;
}

static bool muse_rows_alloc(struct ds4_muse_graph *g) {
    const uint32_t W = g->tp_world, cap = g->prefill_cap;
    bool ok = (g->rows_kv_out = muse_alloc(g, muse_rows_kv_bytes(cap))) &&
              (g->rows_mix = muse_alloc(g, (uint64_t)W * cap * muse_rows_in_bytes())) &&
              (g->rows_part_out = muse_alloc(g, (uint64_t)W * muse_rows_part_bytes(cap))) &&
              (g->rows_part_in = muse_alloc(g, (uint64_t)(W - 1u) * muse_rows_part_bytes(cap)));
    for (uint32_t il = g->layer_start; ok && il <= g->layer_end; il++)
        ok = (g->rows_kv_in[il] = muse_alloc(g, (uint64_t)(W - 1u) * muse_rows_kv_bytes(cap))) != NULL;
    return ok;
}

static bool muse_w10_enabled(void) {
    return ds4_env_flag("DS4_MUSE_W10", true);
}

static bool muse_win_logits_flush(ds4_session *s) {
    struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!g || !g->win_logits_pending) return true;
    const uint64_t v_bytes = (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0]);
    if (!g->win_logits || !s->logits || g->win_logits_row >= g->win_rows ||
        !ds4_gpu_tensor_read(g->win_logits, (uint64_t)g->win_logits_row * v_bytes, s->logits, v_bytes))
        return false;
    g->win_logits_pending = false;
    return true;
}

static bool muse_win_logits_flush_unwaited(ds4_session *s) {
    struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!g || !g->win_logits_pending) return true;
    const uint64_t v_bytes = (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0]);
    if (!g->win_logits || !s->logits || g->win_logits_row >= g->win_rows ||
        !ds4_gpu_muse_read_synced_tensor_unwaited(g->win_logits, (uint64_t)g->win_logits_row * v_bytes,
                                                  s->logits, v_bytes))
        return false;
    g->win_logits_pending = false;
    return true;
}

static void muse_discard_draft_context(ds4_session *s) {
    struct ds4_muse_graph *g = s->muse_graph;
    ds4_spec_held_drop(&s->spec_held);
    g->win_logits_pending = false;
    g->win_logits_row = 0;
    g->df.ctx_start = g->df.ctx_end = 0;
    g->df.held_pos = g->df.held = 0;
    g->df.capture_row = 0;
    g->df_behind = 0;
    g->df_keep_pending = false;
    g->df_keep_pos = g->df_keep_rows = 0;
    ds4_spec_window *win = &s->spec_window;
    win->n = win->block_n = win->block_offered = 0;
    win->copies = win->draw_drafts = false;
    win->pending_draft_ms = 0.0;
    ds4_spec_window_shadow_drop(win);
    s->spec_next_held = false;
}

static void muse_graph_reset(ds4_session *s) {
    struct ds4_muse_graph *g = s->muse_graph;
    g->pos = 0;
    g->full_pos = 0;
    g->valid = true;
    s->logits_behind = false;
    muse_discard_draft_context(s);
}

static bool muse_tp_batch_rows(const struct ds4_muse_graph *g, uint32_t T) {
    return T > 1u && g->tp_batch_out && g->tp_batch_in && ds4_tp_rows_take_flag_gate(T) &&
           (uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t) == (uint64_t)DS4_N_EMBD * sizeof(float);
}

static ds4_gpu_tensor *muse_tp_partial(struct ds4_muse_graph *g, uint32_t il, uint32_t gate, uint32_t T) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    return T == 1u ? g->tp_out[slot] : muse_tp_batch_rows(g, T) ? g->tp_batch_out[slot] : g->tp_bounce_out;
}

static uint32_t muse_tp_layer_gates(uint32_t il) {
    (void)il;
    return (1u << DS4_TP_GATE_FFN) | (g_muse_tp_attn_split ? 1u << DS4_TP_GATE_ATTN : 0u);
}

static bool muse_tp_window_wanted(const struct ds4_muse_graph *g, bool rows, uint32_t T) {
    return g->tp_world > 1u && !rows && g_tp_block_ctx && muse_tp_batch_rows(g, T);
}

static bool muse_tp_window_begin(const struct ds4_muse_graph *g, uint32_t T, uint32_t first) {
    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    const uint32_t n = ds4_tp_window_slots(first, g->layer_end - first + 1u, muse_tp_layer_gates, slots);
    if (ds4_tp_batch_block_begin(g_tp_block_ctx, T, slots, n, DS4_TP_BLOCK_WHOLE_ROWS)) return true;
    fprintf(stderr, "ds4: Muse Spark tensor window could not arm (%u rows)\n", T);
    return false;
}

static bool muse_tp_window_end(void) {
    if (ds4_tp_batch_block_end(g_tp_block_ctx)) return true;
    fprintf(stderr, "ds4: Muse Spark tensor window did not close\n");
    return false;
}

static bool muse_tp_ffn_gate(struct ds4_muse_graph *g, uint32_t il, uint32_t T, ds4_gpu_tensor *dst, uint32_t width) {
    const uint64_t bytes = (uint64_t)T * width * sizeof(int64_t);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
    ds4_gpu_tensor *mine, *theirs;
    if (T == 1u) {
        if (!ds4_gpu_tp_gate_encode(il, DS4_TP_GATE_FFN)) return false;
        mine = g->tp_out[slot]; theirs = g->tp_in[slot];
    } else if (muse_tp_batch_rows(g, T)) {
        if (!ds4_gpu_tp_batch_gate_encode(il, DS4_TP_GATE_FFN, T)) return false;
        mine = g->tp_batch_out[slot]; theirs = g->tp_batch_in[slot];
    } else {
        if (T > g->prefill_cap || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (!ds4_gpu_tp_big_gate_encode(il, T, g->tp_bounce_out, g->tp_bounce_in, bytes,
                                        DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_I64)) return false;
        mine = g->tp_bounce_out; theirs = g->tp_bounce_in;
    }
    bool ok;
    static int host_sum = -1;
    if (host_sum < 0) host_sum = getenv("DS4_MUSE_TP_HOST_SUM") != NULL;
    if (g->tp_world == 2u && host_sum) {
        const uint64_t n = (uint64_t)T * width;
        int64_t *a = malloc(n * sizeof(int64_t)), *b = malloc(n * sizeof(int64_t));
        ok = a && b && ds4_gpu_end_commands() != 0 &&
             ds4_gpu_tensor_read(mine, 0, a, n * sizeof(int64_t)) && ds4_gpu_tensor_read(theirs, 0, b, n * sizeof(int64_t));
        if (ok) {
            for (uint64_t i = 0; i < n; i++) a[i] += b[i];
            ok = ds4_gpu_tensor_write(g->tp_sum, 0, a, n * sizeof(int64_t)) && ds4_gpu_begin_commands() != 0;
        }
        free(a); free(b);
    } else if (g->tp_world == 2u)
        ok = ds4_gpu_core_moe_exact_add_tensor(g->tp_sum, g->tp_rank == 0u ? mine : theirs,
                                               g->tp_rank == 0u ? theirs : mine, T * width) != 0;
    else
        ok = ds4_tp_slot_copy(g->tp_sum, g->tp_rank == 0u ? mine : theirs, bytes);
    return ok && ds4_gpu_core_moe_exact_to_f32_tensor(dst, g->tp_sum, T * width) != 0;
}

static uint64_t muse_rows_kv_region(const struct ds4_muse_graph *g, uint32_t peer) {
    return (uint64_t)(peer < g->tp_rank ? peer : peer - 1u) * muse_rows_kv_bytes(g->prefill_cap);
}

static bool muse_rows_kv_post(struct ds4_muse_graph *g, uint32_t il, uint32_t T, uint64_t *seqs) {
    const uint32_t W = g->tp_world, me = g->tp_rank;
    const uint64_t kd = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float);
    if (!ds4_gpu_tensor_copy(g->rows_kv_out, 0, g->kn, 0, (uint64_t)T * kd) ||
        !ds4_gpu_tensor_copy(g->rows_kv_out, (uint64_t)T * kd, g->v, 0, (uint64_t)T * kd)) return false;
    for (uint32_t p = 0; p < W; p++) {
        if (p == me) continue;
        const uint64_t in_bytes = muse_rows_kv_bytes(g->rows.rows[p]);
        ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->rows_kv_in[il], muse_rows_kv_region(g, p), in_bytes);
        seqs[p] = in ? ds4_rows_peer_gate(il, p, 1u, g->rows_kv_out, muse_rows_kv_bytes(T), in, in_bytes) : 0;
        ds4_gpu_tensor_free(in);
        if (!seqs[p]) return false;
    }
    return true;
}

static bool muse_rows_kv_store(struct ds4_muse_graph *g, uint32_t il, uint32_t peer, uint64_t seq, uint32_t cap,
                               bool sliding) {
    const uint32_t n = g->rows.rows[peer];
    const uint64_t kd = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float), base = muse_rows_kv_region(g, peer);
    if (!ds4_gpu_tp_big_gate_wait_seq(seq)) return false;
    ds4_gpu_tensor *k = ds4_gpu_tensor_view(g->rows_kv_in[il], base, (uint64_t)n * kd);
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(g->rows_kv_in[il], base + (uint64_t)n * kd, (uint64_t)n * kd);
    const bool ok = k && v && ds4_gpu_core_kv_store_tensor(g->k_cache[il], g->v_cache[il], k, v, n, DS4_N_HEAD_KV,
                                                           DS4_N_HEAD_DIM, cap, g->rows.pos0 + g->rows.row0[peer], sliding);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(v);
    return ok;
}

static bool muse_rows_fill_copy(struct ds4_muse_graph *g, uint32_t il, uint32_t h0, uint32_t nh, uint32_t w0, uint32_t n,
                                ds4_gpu_tensor *buf, bool pack) {
    const uint32_t cap = muse_cache_rows(g, il);
    const uint64_t row = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t), head = (uint64_t)cap * row;
    const uint32_t first = ds4_muse_layer_is_sliding(il) ? w0 % cap : w0;
    const uint32_t tail = first + n <= cap ? n : cap - first;
    ds4_gpu_tensor *caches[2] = { g->k_cache[il], g->v_cache[il] };
    uint64_t off = 0;
    for (int c = 0; c < 2; c++) {
        for (uint32_t h = h0; h < h0 + nh; h++) {
            const uint64_t spans[2][2] = { { h * head + first * row, (uint64_t)tail * row },
                                           { h * head, (uint64_t)(n - tail) * row } };
            for (int k = 0; k < 2; k++) {
                if (!spans[k][1]) continue;
                const int ok = pack ? ds4_gpu_tensor_copy(buf, off, caches[c], spans[k][0], spans[k][1])
                                    : ds4_gpu_tensor_copy(caches[c], spans[k][0], buf, off, spans[k][1]);
                if (!ok) return false;
                off += spans[k][1];
            }
        }
    }
    return true;
}

static bool muse_rows_fill(struct ds4_muse_graph *g) {
    const uint32_t W = g->tp_world, me = g->tp_rank, pos = g->pos;
    const uint64_t row = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t);
    const uint32_t *h0 = g->tp_kv_first, *nh = g->tp_kv_count;
    const uint64_t region = ds4_gpu_tensor_bytes(g->tp_bounce_in) / (W - 1u);
    uint64_t moved = 0;
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++) {
        uint32_t a = g->full_pos;
        if (ds4_muse_layer_is_sliding(il) && pos > DS4_N_SWA && a < pos - DS4_N_SWA) a = pos - DS4_N_SWA;
        for (uint32_t w0 = a; w0 < pos; w0 += g->prefill_cap) {
            const uint32_t n = pos - w0 < g->prefill_cap ? pos - w0 : g->prefill_cap;
            uint64_t seqs[DS4_ROWS_MAX_WORLD] = {0};
            if (!muse_rows_fill_copy(g, il, h0[me], nh[me], w0, n, g->tp_bounce_out, true)) return false;
            for (uint32_t p = 0; p < W; p++) {
                if (p == me) continue;
                const uint64_t in_bytes = 2ull * nh[p] * n * row;
                ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->tp_bounce_in, (uint64_t)(p < me ? p : p - 1u) * region, in_bytes);
                seqs[p] = in ? ds4_rows_peer_gate(il, p, 1u, g->tp_bounce_out, 2ull * nh[me] * n * row, in, in_bytes) : 0;
                ds4_gpu_tensor_free(in);
                if (!seqs[p]) return false;
            }
            for (uint32_t p = 0; p < W; p++) {
                if (p == me) continue;
                if (!ds4_gpu_tp_big_gate_wait_seq(seqs[p])) return false;
                ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->tp_bounce_in, (uint64_t)(p < me ? p : p - 1u) * region,
                                                         2ull * nh[p] * n * row);
                const bool ok = in && muse_rows_fill_copy(g, il, h0[p], nh[p], w0, n, in, false);
                ds4_gpu_tensor_free(in);
                if (!ok) return false;
                moved += 2ull * nh[p] * n * row;
            }
        }
    }
    fprintf(stderr, "ds4: Muse Spark rank %u of %u took the other ranks' KV heads of positions %u..%u before a prompt "
                    "by rank (%.1f MiB)\n", me, W, g->full_pos, pos, (double)moved / 1048576.0);
    g->full_pos = pos;
    return true;
}

static bool muse_rows_take(struct ds4_muse_graph *g, const ds4_engine *e, uint32_t T, const float *input_hc,
                           const float *output_hc) {
    g->rows.on = false;
    if (!g->rows_cache || T == 1u) return false;
    const char *why = NULL;
    if (input_hc || output_hc) why = "a pipeline stage's rows";
    else if (e->ssd_streaming) why = "experts streamed from disk";
    else if (T < g->tp_world * MUSE_ROWS_PART_MIN) why = "too few rows for every rank's 544";
    for (size_t i = 0; !why && i < g->vis_span_count; i++) {
        const ds4_vision_span *sp = &g->vis_spans[i];
        if (sp->embedding.data && sp->token_start < g->pos + T && sp->token_start + sp->embedding.token_count > g->pos)
            why = "image rows in the chunk";
    }
    if (!why && !ds4_rows_table(g->tp_world, T, MUSE_ROWS_ALIGN, MUSE_ROWS_PART_MIN, g->rows.row0, g->rows.rows))
        why = "the rows table leaves a rank under 544 rows";
    static uint32_t said_not, said_by;
    if (why) {
        if (said_not++ < 8u) fprintf(stderr, "ds4: Muse Spark TP prefill chunk of %u rows not by rank: %s\n", T, why);
        return false;
    }
    const uint32_t me = g->tp_rank;
    g->rows.pos0 = g->pos;
    g->rows.on = true;
    if (said_by++ < 8u)
        fprintf(stderr, "ds4: Muse Spark TP prefill chunk of %u rows by rank: rows %u..%u on rank %u of %u\n", T,
                g->rows.row0[me], g->rows.row0[me] + g->rows.rows[me], me, g->tp_world);
    return true;
}

typedef struct {
    struct ds4_muse_graph *g;
    const ds4_model *mdl;
    const ds4_layer_weights *lw;
} muse_rows_ffn_ctx;

static void muse_rows_mix_offsets(uint32_t n, uint64_t *sel, uint64_t *w) {
    *sel = (uint64_t)n * DS4_N_MOE_LATENT * sizeof(float);
    *w = *sel + (uint64_t)n * DS4_N_EXPERT_USED * sizeof(int32_t);
}

static ds4_gpu_tensor *muse_rows_mix_view(const struct ds4_muse_graph *g, uint32_t r, uint64_t off, uint64_t bytes) {
    return ds4_gpu_tensor_view(g->rows_mix, (uint64_t)r * g->prefill_cap * muse_rows_in_bytes() + off, bytes);
}

static bool muse_rows_ffn_runs(void *ctx, uint32_t r) {
    const struct ds4_muse_graph *g = ((muse_rows_ffn_ctx *)ctx)->g;
    uint32_t first = 0, count = 0;
    ds4_tp_expert_range(r, g->tp_world, DS4_N_EXPERT, &first, &count);
    return count != 0;
}

static uint32_t muse_rows_ffn_rows(void *ctx, uint32_t r) {
    return ((muse_rows_ffn_ctx *)ctx)->g->rows.rows[r];
}

static uint32_t muse_rows_ffn_gate_rows(void *ctx, uint32_t p, bool partial) {
    const struct ds4_muse_graph *g = ((muse_rows_ffn_ctx *)ctx)->g;
    return !partial && p == (g->tp_rank == 0u ? 1u : 0u) ? g->rows.rows[g->tp_rank] : 1u;
}

static ds4_gpu_tensor *muse_rows_ffn_input(void *ctx, uint32_t r) {
    const struct ds4_muse_graph *g = ((muse_rows_ffn_ctx *)ctx)->g;
    return muse_rows_mix_view(g, r, 0, (uint64_t)g->rows.rows[r] * muse_rows_in_bytes());
}

static ds4_gpu_tensor *muse_rows_ffn_partial_out(void *ctx, uint32_t r) {
    const struct ds4_muse_graph *g = ((muse_rows_ffn_ctx *)ctx)->g;
    return ds4_gpu_tensor_view(g->rows_part_out, (uint64_t)r * muse_rows_part_bytes(g->prefill_cap),
                               muse_rows_part_bytes(g->rows.rows[r]));
}

static ds4_gpu_tensor *muse_rows_ffn_partial_in(void *ctx, uint32_t r) {
    const struct ds4_muse_graph *g = ((muse_rows_ffn_ctx *)ctx)->g;
    const uint32_t me = g->tp_rank;
    return ds4_gpu_tensor_view(g->rows_part_in, (uint64_t)(r < me ? r : r - 1u) * muse_rows_part_bytes(g->prefill_cap),
                               muse_rows_part_bytes(g->rows.rows[me]));
}

static bool muse_rows_ffn_add(void *ctx, ds4_gpu_tensor *dst, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                              uint32_t elems) {
    (void)ctx;
    return ds4_gpu_core_moe_exact_add_tensor(dst, a, b, elems) != 0;
}

static bool muse_rows_ffn_experts(void *ctx, uint32_t r) {
    const muse_rows_ffn_ctx *c = ctx;
    struct ds4_muse_graph *g = c->g;
    if (!g->tp_count) return true;
    const ds4_layer_weights *lw = c->lw;
    const void *map = c->mdl->map;
    const uint64_t size = c->mdl->size;
    const uint32_t n = g->rows.rows[r], K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT, LAT = DS4_N_MOE_LATENT;
    uint64_t sel_off = 0, w_off = 0;
    muse_rows_mix_offsets(n, &sel_off, &w_off);
    ds4_gpu_tensor *l = muse_rows_mix_view(g, r, 0, sel_off);
    ds4_gpu_tensor *sel = muse_rows_mix_view(g, r, sel_off, (uint64_t)n * K * sizeof(int32_t));
    ds4_gpu_tensor *w = muse_rows_mix_view(g, r, w_off, (uint64_t)n * K * sizeof(float));
    ds4_gpu_tensor *out = r == g->tp_rank ? NULL : muse_rows_ffn_partial_out(ctx, r);
    const uint32_t list_cap = n * K;
    const bool ok = l && sel && w && (r == g->tp_rank || out) &&
        ds4_gpu_tensor_copy(g->selected, 0, sel, 0, (uint64_t)n * K * sizeof(int32_t)) &&
        ds4_gpu_core_moe_tp_owner_mask_tensor(g->selected, n * K, g->tp_first, g->tp_count) &&
        ds4_gpu_core_moe_build_lists_tensor(g->lists, g->counts, g->selected, n, K, NE, list_cap) &&
        ds4_gpu_core_moe_mm_mid_sorted_tensor(g->mid, l, g->lists, g->counts, map, size, lw->ffn_gate_exps->abs_offset,
                                              lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, n, K, K, LAT,
                                              DS4_N_FF_EXP, list_cap) &&
        ds4_gpu_core_moe_mm_down_tensor(g->part, g->mid, g->lists, g->counts, map, size, lw->ffn_down_exps->abs_offset,
                                        lw->ffn_down_exps->type, NE, n, K, K, DS4_N_FF_EXP, LAT, list_cap) &&
        (muse_w10_enabled()
             ? ds4_gpu_muse_moe_reduce_norm_tensor(r == g->tp_rank ? g->tp_sum : out, g->reduce_scale, g->part, w,
                                                   g->selected, 1, map, size, lw->ffn_post_exp_norm->abs_offset,
                                                   n, K, K, LAT, g_ds4_shape.post_norm_eps)
             : ds4_gpu_core_moe_reduce_norm_tensor(r == g->tp_rank ? g->tp_sum : out, g->part, w, g->selected, 1,
                                                   map, size, lw->ffn_post_exp_norm->abs_offset, n, K, K, LAT,
                                                   g_ds4_shape.post_norm_eps));
    ds4_gpu_tensor_free(l);
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(w);
    ds4_gpu_tensor_free(out);
    if (!ok) fprintf(stderr, "ds4: Muse Spark's experts over rank %u's rows failed\n", r);
    return ok;
}

static bool muse_rows_ffn(struct ds4_muse_graph *g, const ds4_model *mdl, const ds4_layer_weights *lw, uint32_t il,
                          uint32_t T) {
    const void *map = mdl->map;
    const uint64_t size = mdl->size;
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED, LAT = DS4_N_MOE_LATENT, me = g->tp_rank;
    const bool w10 = muse_w10_enabled();
    uint64_t sel_off = 0, w_off = 0;
    muse_rows_mix_offsets(T, &sel_off, &w_off);
    ds4_gpu_tensor *l = muse_rows_mix_view(g, me, 0, sel_off);
    ds4_gpu_tensor *sel = muse_rows_mix_view(g, me, sel_off, (uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *w = muse_rows_mix_view(g, me, w_off, (uint64_t)T * K * sizeof(float));
    bool ok = l && sel && w;
    if (ok && w10) {
        const bool same_f = T > 1u;
        if (same_f) ds4_gpu_core_mm_same_input(1);
        ok = ds4_gpu_matmul_f32_tensor(g->router, map, size, lw->ffn_gate_inp->abs_offset, E, NE, g->f, T) &&
             ds4_gpu_matmul_quant_tensor(g->ld, map, size, lw->ffn_latent_down->abs_offset, lw->ffn_latent_down->type,
                                         E, LAT, g->f, T);
        if (same_f) ds4_gpu_core_mm_same_input(0);
        ok = ok && ds4_gpu_muse_router_pre_norm_tensor(sel, w, l, g->router, g->ld, map, size,
                                                       lw->ffn_exp_probs_b->abs_offset,
                                                       lw->ffn_pre_exp_norm->abs_offset,
                                                       T, NE, K, LAT, 6.103515625e-5f, DS4_RMS_EPS) != 0;
    } else if (ok) {
        ok = ds4_gpu_matmul_f32_tensor(g->router, map, size, lw->ffn_gate_inp->abs_offset, E, NE, g->f, T) &&
             ds4_gpu_core_moe_router_sigmoid_topk_tensor(sel, w, g->router, map, size, lw->ffn_exp_probs_b->abs_offset,
                                                         T, NE, K, 6.103515625e-5f) &&
             ds4_gpu_matmul_quant_tensor(g->ld, map, size, lw->ffn_latent_down->abs_offset, lw->ffn_latent_down->type,
                                         E, LAT, g->f, T) &&
             ds4_gpu_rms_norm_weight_rows_tensor(l, g->ld, map, size, lw->ffn_pre_exp_norm->abs_offset,
                                                 LAT, T, DS4_RMS_EPS);
    }
    ds4_gpu_tensor_free(l);
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(w);
    muse_rows_ffn_ctx c = { .g = g, .mdl = mdl, .lw = lw };
    const ds4_rows_ffn_ops o = {
        .ctx = &c, .world = g->tp_world, .me = me, .order = DS4_ROWS_FFN_PEERS_FIRST,
        .input_row_bytes = muse_rows_in_bytes(), .partial_row_bytes = (uint64_t)LAT * sizeof(int64_t),
        .partial_elem_bytes = sizeof(int64_t), .tail_min_rows = MUSE_ROWS_PART_MIN, .rank_min_rows = MUSE_ROWS_PART_MIN,
        .runs_experts = muse_rows_ffn_runs, .rows_of = muse_rows_ffn_rows, .gate_rows = muse_rows_ffn_gate_rows,
        .input_view = muse_rows_ffn_input, .experts = muse_rows_ffn_experts,
        .partial_out = muse_rows_ffn_partial_out, .partial_in = muse_rows_ffn_partial_in,
        .partial_add = muse_rows_ffn_add,
    };
    uint64_t part_seq[DS4_ROWS_MAX_WORLD] = {0};
    return ok && ds4_rows_ffn(il, &o, part_seq) && ds4_rows_ffn_sum(&o, g->tp_sum, T * LAT, part_seq) &&
           ds4_gpu_core_moe_exact_to_f32_tensor(g->m, g->tp_sum, T * LAT) != 0;
}

static bool muse_rows_last_row(struct ds4_muse_graph *g, uint32_t T) {
    const uint32_t W = g->tp_world, me = g->tp_rank, last = W - 1u;
    const uint64_t rb = (uint64_t)DS4_N_EMBD * sizeof(float);
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->x, me == last ? (uint64_t)(T - 1u) * rb : 0, rb);
    bool ok = row != NULL;
    for (uint32_t p = 0; ok && p < W; p++) {
        if (p == me || (me != last && p != last)) continue;
        const uint64_t seq = me == last ? ds4_rows_peer_gate(g->layer_end, p, 1u, row, rb, NULL, 0)
                                        : ds4_rows_peer_gate(g->layer_end, last, 1u, NULL, 0, row, rb);
        ok = seq != 0 && ds4_gpu_tp_big_gate_wait_seq(seq) != 0;
    }
    ds4_gpu_tensor_free(row);
    return ok;
}

static bool muse_stream_experts(struct ds4_muse_graph *g, ds4_engine *e, const ds4_layer_weights *lw, uint32_t il, uint32_t T,
                                ds4_gpu_stream_expert_table *table) {
    const uint32_t K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT;
    if (!g->stream_sel || !g->stream_ids || NE > 384u) return false;
    if (ds4_gpu_end_commands() == 0) return false;
    if (!ds4_gpu_tensor_read(g->selected, 0, g->stream_sel, (uint64_t)T * K * sizeof(int32_t))) return false;
    uint8_t seen[384] = { 0 };
    uint32_t n = 0;
    for (uint64_t i = 0; i < (uint64_t)T * K; i++) {
        const int32_t id = g->stream_sel[i];
        if (id >= 0 && (uint32_t)id < NE && !seen[id]) { seen[id] = 1; g->stream_ids[n++] = id; }
    }
    *table = (ds4_gpu_stream_expert_table){
        .model_map = e->model.map, .model_size = e->model.size, .layer = il, .n_total_expert = NE,
        .gate_offset = lw->ffn_gate_exps->abs_offset, .up_offset = lw->ffn_up_exps->abs_offset,
        .down_offset = lw->ffn_down_exps->abs_offset,
        .gate_expert_bytes = lw->ffn_gate_exps->bytes / NE, .down_expert_bytes = lw->ffn_down_exps->bytes / NE,
    };
    g->stream_n = n;
    if (n && ds4_gpu_stream_expert_cache_seed_experts(table, g->stream_ids, NULL, n) == 0) {
        fprintf(stderr, "ds4: Muse Spark could not stream %u experts of layer %u into the cache\n", n, il);
        return false;
    }
    return ds4_gpu_begin_commands() != 0;
}

static bool muse_tp_attn_gate(struct ds4_muse_graph *g, uint32_t il, uint32_t T, ds4_gpu_tensor *dst) {
    const uint64_t bytes = (uint64_t)T * DS4_N_EMBD * sizeof(float);
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN;
    ds4_gpu_tensor *mine, *theirs;
    if (T == 1u) {
        if (!ds4_gpu_tp_gate_encode(il, DS4_TP_GATE_ATTN)) return false;
        mine = g->tp_out[slot]; theirs = g->tp_in[slot];
    } else if (muse_tp_batch_rows(g, T)) {
        if (!ds4_gpu_tp_batch_gate_encode(il, DS4_TP_GATE_ATTN, T)) return false;
        mine = g->tp_batch_out[slot]; theirs = g->tp_batch_in[slot];
    } else {
        if (T > g->prefill_cap || !g->tp_bounce_out || !g->tp_bounce_in) return false;
        if (!ds4_gpu_tp_big_gate_encode(il, T, g->tp_bounce_out, g->tp_bounce_in, bytes, DS4_TP_BIG_SHAPE_REDUCE)) return false;
        mine = g->tp_bounce_out; theirs = g->tp_bounce_in;
    }
    if (g->tp_world == 2u) return ds4_gpu_add_tensor(dst, mine, theirs, T * (uint32_t)DS4_N_EMBD) != 0;
    return ds4_tp_slot_copy(dst, g->tp_rank == 0u ? mine : theirs, bytes);
}

static bool muse_note_overlap(const struct ds4_muse_graph *g, uint32_t T) {
    if (ds4_gpu_end_commands() == 0) return false;
    ds4_verify_expert_overlap_note(ds4_gpu_tensor_contents(g->selected), T, DS4_N_EXPERT_USED, "Muse Spark");
    return ds4_gpu_begin_commands() != 0;
}

static bool muse_debug_row(const char *name, ds4_gpu_tensor *t, uint32_t width, uint32_t T, uint32_t il) {
    if (!metal_graph_debug_wants(name, il, 0)) return true;
    if (ds4_gpu_end_commands() == 0) return false;
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(t, (uint64_t)(T - 1u) * width * sizeof(float), (uint64_t)width * sizeof(float));
    if (row) metal_graph_debug_dump_tensor(name, row, width, il, 0);
    if (row) ds4_gpu_tensor_free(row);
    return ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0;
}

static bool muse_kvg_one_dispatch(struct ds4_muse_graph *g, const ds4_layer_weights *lw, const void *map, uint64_t size,
                                  uint32_t T, uint64_t k_off, uint64_t v_off, uint64_t g_off, uint32_t E, uint32_t KDr,
                                  uint32_t QDr) {
    enum { ONE_ROW_NSG_OUT_MAX = 65536 };
    if (T != 1u || lw->attn_k->type != DS4_TENSOR_Q8_0 || lw->attn_v->type != DS4_TENSOR_Q8_0 ||
        lw->attn_gate->type != DS4_TENSOR_Q8_0 || KDr > ONE_ROW_NSG_OUT_MAX || QDr > ONE_ROW_NSG_OUT_MAX ||
        getenv("DS4_METAL_DISABLE_MUSE_KVG_ONE_DISPATCH") != NULL) return false;
    const ds4_gpu_q8_0_matvec_item items[3] = {
        { g->k, k_off, E, KDr, g->a }, { g->v, v_off, E, KDr, g->a }, { g->g, g_off, E, QDr, g->a },
    };
    if (!ds4_gpu_matmul_q8_0_multi_decode_tensor(items, 3, map, size)) return false;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: Muse Spark's k, v and gate projections in one dispatch (%u -> %u, %u, %u)\n", E, KDr, KDr, QDr);
    }
    return true;
}

static bool muse_qkvg_join_types(const ds4_layer_weights *lw) {
    const uint32_t q_type = lw->attn_q->type;
    return (q_type == DS4_TENSOR_Q8_0 || q_type == DS4_TENSOR_Q6_K) && lw->attn_k->type == DS4_TENSOR_Q8_0 &&
           lw->attn_v->type == DS4_TENSOR_Q8_0 && lw->attn_gate->type == DS4_TENSOR_Q8_0 &&
           getenv("DS4_METAL_DISABLE_MUSE_QKVG_ONE_DISPATCH") == NULL &&
           getenv("DS4_METAL_DISABLE_MUSE_KVG_ONE_DISPATCH") == NULL;
}

static bool muse_qkvg_one_dispatch(struct ds4_muse_graph *g, const ds4_layer_weights *lw, const void *map, uint64_t size,
                                   uint32_t T, uint64_t q_off, uint64_t k_off, uint64_t v_off, uint64_t g_off, uint32_t E,
                                   uint32_t KDr, uint32_t QDr) {
    const uint32_t q_type = lw->attn_q->type;
    if (T != 1u || !muse_qkvg_join_types(lw)) return false;
    const ds4_gpu_matvec_join_item items[4] = {
        { g->q, q_off, q_type, QDr, NULL }, { g->k, k_off, DS4_TENSOR_Q8_0, KDr, NULL },
        { g->v, v_off, DS4_TENSOR_Q8_0, KDr, NULL }, { g->g, g_off, DS4_TENSOR_Q8_0, QDr, NULL },
    };
    if (!ds4_gpu_matmul_join_decode_tensor(items, 4, map, size, E, g->a)) return false;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: Muse Spark's q, k, v and gate projections in one dispatch (%u -> %s %u, %u, %u, %u)\n", E,
                q_type == DS4_TENSOR_Q6_K ? "Q6_K" : "Q8_0", QDr, KDr, KDr, QDr);
    }
    return true;
}

static bool muse_steer(struct ds4_muse_graph *g, ds4_gpu_tensor *x, uint32_t il, uint32_t T, bool attn) {
    return ds4_steering_apply(&g->steer, x, il, T, attn, false);
}

static bool muse_rows_dense_ok(const ds4_tensor *t, uint64_t in_dim) {
    return t && (t->type == DS4_TENSOR_Q8_0 || t->type == DS4_TENSOR_Q6_K) &&
           ds4_gpu_matmul_rows_exact_takes(t->type, in_dim);
}

static bool muse_dense_rows_exact_ok(const ds4_model *m) {
    static const char *const dense[] = { "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_latent_down",
                                         "ffn_latent_up" };
    static const void *read_map;
    static uint64_t read_size;
    static bool read_ok;
    if (m->map && m->map == read_map && m->size == read_size) return read_ok;
    const uint64_t E = DS4_N_EMBD, QD = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, LAT = DS4_N_MOE_LATENT;
    bool ok = muse_rows_dense_ok(model_find_tensor(m, "output.weight"), E);
    char name[64];
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++)
        for (size_t i = 0; ok && i < sizeof(dense) / sizeof(dense[0]); i++) {
            snprintf(name, sizeof(name), "blk.%u.%s.weight", il, dense[i]);
            ok = muse_rows_dense_ok(model_find_tensor(m, name), i == 4 ? QD : i == 6 ? LAT : E);
        }
    read_map = m->map;
    read_size = m->size;
    read_ok = ok;
    return ok;
}

static bool muse_rows_joined_dims(const ds4_layer_weights *lw, uint32_t QDr, uint32_t KDr) {
    const ds4_gpu_matvec_join_item items[4] = {
        { NULL, 0, lw->attn_q->type, QDr, NULL }, { NULL, 0, DS4_TENSOR_Q8_0, KDr, NULL },
        { NULL, 0, DS4_TENSOR_Q8_0, KDr, NULL }, { NULL, 0, DS4_TENSOR_Q8_0, QDr, NULL },
    };
    return muse_qkvg_join_types(lw) && ds4_gpu_matmul_join_decode_takes(items, 4, DS4_N_EMBD);
}

static bool muse_rows_dense_at(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *t, uint64_t off, uint64_t in_dim,
                               uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n, bool joined) {
    if (n > 8u && t->type == DS4_TENSOR_Q8_0)
        return ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, off, in_dim, out_dim, x, n) != 0;
    if (t->type == DS4_TENSOR_Q6_K &&
        (n > 8u || (n >= 5u && ds4_env_flag("DS4_MUSE_Q6K_BATCH_ROWS", true))))
        return ds4_gpu_matmul_q6_K_batch_rows_tensor(out, m->map, m->size, off, in_dim, out_dim, x, n, joined) != 0;
    return ds4_gpu_matmul_rows_exact_tensor(out, m->map, m->size, off, t->type, in_dim, out_dim, x, n, joined) != 0;
}

static bool muse_rows_qkvg(ds4_gpu_tensor *q, ds4_gpu_tensor *k, ds4_gpu_tensor *v, ds4_gpu_tensor *g,
                           const ds4_model *m, const ds4_layer_weights *lw,
                           uint64_t q_off, uint64_t k_off, uint64_t v_off, uint64_t g_off,
                           uint32_t E, uint32_t QDr, uint32_t KDr, const ds4_gpu_tensor *a, uint32_t n) {
    const bool joined = muse_rows_joined_dims(lw, QDr, KDr);
    if (n >= 2u && n <= 8u && ds4_env_flag("DS4_MUSE_JOIN_QKVG_ROWS", true)) {
        const ds4_gpu_matvec_join_item all4[4] = {
            { q, q_off, lw->attn_q->type, QDr, NULL },
            { k, k_off, lw->attn_k->type, KDr, NULL },
            { v, v_off, lw->attn_v->type, KDr, NULL },
            { g, g_off, lw->attn_gate->type, QDr, NULL },
        };
        if (ds4_gpu_matmul_join_rows_takes(all4, 4, E, n))
            return ds4_gpu_matmul_join_rows_tensor(all4, 4, m->map, m->size, E, a, n) != 0;
        if (ds4_gpu_matmul_join_rows_takes(all4 + 1, 3, E, n))
            return muse_rows_dense_at(q, m, lw->attn_q, q_off, E, QDr, a, n, joined) &&
                   ds4_gpu_matmul_join_rows_tensor(all4 + 1, 3, m->map, m->size, E, a, n) != 0;
        if (ds4_gpu_matmul_join_rows_takes(all4 + 1, 2, E, n))
            return muse_rows_dense_at(q, m, lw->attn_q, q_off, E, QDr, a, n, joined) &&
                   ds4_gpu_matmul_join_rows_tensor(all4 + 1, 2, m->map, m->size, E, a, n) != 0 &&
                   muse_rows_dense_at(g, m, lw->attn_gate, g_off, E, QDr, a, n, joined);
    }
    return muse_rows_dense_at(q, m, lw->attn_q, q_off, E, QDr, a, n, joined) &&
           muse_rows_dense_at(k, m, lw->attn_k, k_off, E, KDr, a, n, joined) &&
           muse_rows_dense_at(v, m, lw->attn_v, v_off, E, KDr, a, n, joined) &&
           muse_rows_dense_at(g, m, lw->attn_gate, g_off, E, QDr, a, n, joined);
}

static bool muse_attn_fused_enabled(void) {
    return ds4_env_flag("DS4_MUSE_BATCH_ATTN_FUSE", true) && DS4_N_HEAD_DIM == 64u;
}

static uint32_t muse_attn_fused_max_k(void) {
    const char *v = getenv("DS4_MUSE_BATCH_ATTN_FUSE_MAX_K");
    if (!v || v[0] < '0' || v[0] > '9') return 4096u;
    char *end = NULL;
    const unsigned long n = strtoul(v, &end, 10);
    return end != v && *end == '\0' && n <= UINT32_MAX ? (uint32_t)n : 4096u;
}

static struct ds4_muse_graph *muse_batch_holder(const ds4_engine *e, struct ds4_muse_graph *o) {
    return e && e->session_workspace ? (struct ds4_muse_graph *)e->session_workspace : o;
}

static bool muse_rows_fused_attn_ok(struct ds4_muse_graph *const *g, const uint32_t *pos, uint32_t n,
                                    const uint32_t *span_row0, uint32_t n_spans, uint32_t il) {
    if (!muse_attn_fused_enabled() || n < 2u || n > DS4_TP_BATCH_MAX_ROWS || (span_row0 && n_spans < 2u))
        return false;
    const uint32_t max_k = muse_attn_fused_max_k();
    const bool sliding = ds4_muse_layer_is_sliding(il);
    if (sliding && DS4_N_SWA <= max_k) return true;
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t cap = muse_cache_rows(g[r], il);
        const uint32_t win = sliding && DS4_N_SWA < cap ? DS4_N_SWA : cap;
        const uint32_t k_len = pos[r] + 1u > win ? win : pos[r] + 1u;
        if (k_len > max_k) return false;
    }
    return true;
}

static bool muse_attn_part_ready(struct ds4_muse_graph *h, uint32_t n_rows, uint32_t Hr, uint32_t max_splits) {
    const uint64_t need = ds4_gpu_muse_attn_part_bytes(n_rows, Hr, max_splits);
    if (need == 0u) return true;
    if (h->attn_part && ds4_gpu_tensor_bytes(h->attn_part) >= need) return true;
    const bool active = ds4_gpu_commands_active() != 0;
    if (h->attn_part && active) {
        if (!ds4_gpu_commit_point() || !ds4_gpu_wait_committed() || !ds4_gpu_begin_commands())
            return false;
    }
    const uint32_t grow_rows = n_rows < DS4_TP_BATCH_MAX_ROWS ? DS4_TP_BATCH_MAX_ROWS : n_rows;
    const uint32_t grow_hr = Hr < DS4_N_HEAD ? DS4_N_HEAD : Hr;
    const uint32_t grow_splits = max_splits < 16u ? 16u : max_splits;
    const uint64_t alloc_bytes = ds4_gpu_muse_attn_part_bytes(grow_rows, grow_hr, grow_splits);
    ds4_gpu_tensor_free(h->attn_part);
    h->attn_part = ds4_gpu_tensor_alloc(alloc_bytes >= need ? alloc_bytes : need);
    return h->attn_part != NULL;
}

static bool muse_fused_attend_rows(struct ds4_muse_graph *o, struct ds4_muse_graph **g, const uint32_t *pos,
                                   uint32_t n, const uint32_t *span_row0, const uint32_t *span_len, uint32_t n_spans,
                                   const ds4_engine *e, uint32_t il, uint32_t Hr, uint32_t HKr,
                                   bool cut, uint32_t kv0) {
    if (n == 0u || n > DS4_TP_BATCH_MAX_ROWS || DS4_N_HEAD_DIM != 64u) return false;
    struct ds4_muse_graph *holder = muse_batch_holder(e, o);
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const int sliding = ds4_muse_layer_is_sliding(il) ? 1 : 0;
    const float eps = DS4_RMS_EPS;
    ds4_gpu_tensor *kv_views[DS4_TP_BATCH_MAX_ROWS * 2u] = {0};
    uint32_t n_views = 0u;
    ds4_muse_attn_row all_rows[DS4_TP_BATCH_MAX_ROWS];
    bool ok = true;
    uint32_t max_len = 1u;
    if (span_row0) {
        max_len = 0u;
        for (uint32_t u = 0; u < n_spans; u++)
            if (span_len[u] > max_len) max_len = span_len[u];
    }
    bool batch_prep = true;
    for (uint32_t r = 0; ok && r < n; r++) {
        ds4_gpu_tensor *kc = g[r]->k_cache[il], *vc = g[r]->v_cache[il];
        if (cut && g[r]->cache_whole) {
            kc = muse_cache_view(g[r]->k_cache[il], g[r], il, kv0, HKr);
            vc = muse_cache_view(g[r]->v_cache[il], g[r], il, kv0, HKr);
            if (!kc || !vc) {
                ds4_gpu_tensor_free(kc);
                ds4_gpu_tensor_free(vc);
                ok = false;
                break;
            }
            kv_views[n_views++] = kc;
            kv_views[n_views++] = vc;
        }
        const uint32_t cap = muse_cache_rows(g[r], il);
        const uint32_t win = sliding ? (DS4_N_SWA < cap ? DS4_N_SWA : cap) : cap;
        if (sliding && max_len > cap - win + 1u) batch_prep = false;
        all_rows[r] = (ds4_muse_attn_row){ kc, vc, pos[r], cap, r };
    }
    if (ok && batch_prep) {
        ok = ds4_gpu_muse_attn_prep_rows_tensor(o->qn, o->q, o->k, o->v, mdl->map, mdl->size,
                                                lw->attn_q_norm->abs_offset, lw->attn_k_norm->abs_offset,
                                                all_rows, n, Hr, HKr, 64u, sliding, eps, DS4_ROPE_FREQ_BASE) != 0;
    }
    for (uint32_t j = 0; ok && j < max_len; j++) {
        ds4_muse_attn_row step_rows[DS4_TP_BATCH_MAX_ROWS];
        uint32_t m = 0u;
        uint32_t max_splits = 1u;
        if (!span_row0) {
            for (uint32_t r = 0; r < n; r++) {
                step_rows[m++] = all_rows[r];
                const uint32_t rs = ds4_gpu_muse_attn_row_splits(all_rows[r].pos, all_rows[r].cap, DS4_N_SWA, sliding);
                if (rs > max_splits) max_splits = rs;
            }
        } else {
            for (uint32_t u = 0; u < n_spans; u++) {
                if (j >= span_len[u]) continue;
                const uint32_t r = span_row0[u] + j;
                step_rows[m++] = all_rows[r];
                const uint32_t rs = ds4_gpu_muse_attn_row_splits(all_rows[r].pos, all_rows[r].cap, DS4_N_SWA, sliding);
                if (rs > max_splits) max_splits = rs;
            }
        }
        if (m == 0u) continue;
        if (!batch_prep) {
            ok = ds4_gpu_muse_attn_prep_rows_tensor(o->qn, o->q, o->k, o->v, mdl->map, mdl->size,
                                                    lw->attn_q_norm->abs_offset, lw->attn_k_norm->abs_offset,
                                                    step_rows, m, Hr, HKr, 64u, sliding, eps, DS4_ROPE_FREQ_BASE) != 0;
        }
        if (ok) ok = muse_attn_part_ready(holder, m, Hr, max_splits);
        if (ok) {
            ok = ds4_gpu_muse_attn_decode_rows_tensor(o->heads, o->qn, o->g, holder->attn_part,
                                                      step_rows, m, Hr, HKr, 64u, DS4_N_SWA, sliding, eps) != 0;
        }
    }
    for (uint32_t i = 0; i < n_views; i++) ds4_gpu_tensor_free(kv_views[i]);
    return ok;
}

static uint32_t muse_moe_mm_min(void) {
    const char *v = getenv("DS4_MUSE_MOE_MM_MIN");
    if (!v || !v[0]) return 17u;
    char *end = NULL;
    const unsigned long n = strtoul(v, &end, 10);
    return end != v && *end == '\0' && n <= UINT32_MAX ? (uint32_t)n : 17u;
}

static bool muse_moe_mm_type_ok(uint32_t t) {
    return t == DS4_TENSOR_Q8_0 || t == DS4_TENSOR_MXFP4 || t == DS4_TENSOR_Q4_K ||
           t == DS4_TENSOR_Q2_K || t == DS4_TENSOR_IQ2_XXS || t == DS4_TENSOR_Q4_0;
}

static bool muse_moe_mm_ok(const ds4_layer_weights *lw, uint32_t n_tokens, uint32_t tp_world, uint32_t tp_count) {
    const uint32_t min_rows = muse_moe_mm_min();
    if (min_rows == 0u || n_tokens < min_rows) return false;
    if (tp_world && tp_count == 0u) return false;
    if ((DS4_N_MOE_LATENT % 64u) != 0u || (DS4_N_FF_EXP % 64u) != 0u || DS4_N_EXPERT > 512u) return false;
    if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps) return false;
    if (lw->ffn_gate_exps->type != lw->ffn_up_exps->type) return false;
    return muse_moe_mm_type_ok(lw->ffn_gate_exps->type) && muse_moe_mm_type_ok(lw->ffn_down_exps->type);
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool muse_ssd_prefill_stage_eligible(const ds4_engine *e, const struct ds4_muse_graph *g,
                                            const ds4_layer_weights *lw, uint32_t il,
                                            uint32_t T, bool rows, bool exact) {
    if (!e || !g || !lw) return false;
    if (!e->ssd_streaming || g->tp_world >= 2u || rows || exact) return false;
    if (T < muse_moe_mm_min() || e->ssd_streaming_prefill_headroom_bytes == 0) return false;
    if (!ds4_gpu_ssd_prefill_prefetch_enabled()) return false;
    if (!weights_streaming_layer_experts_uniform(&e->weights, il)) return false;
    if (!muse_moe_mm_ok(lw, T, g->tp_world, g->tp_count)) return false;
    if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps) return false;
    return lw->ffn_gate_exps->bytes == lw->ffn_up_exps->bytes;
}

static bool muse_ssd_prefill_stage_submit(ds4_engine *e, const ds4_layer_weights *lw, uint32_t il) {
    if (!e || !lw || il >= DS4_N_LAYER || !lw->ffn_gate_exps ||
        !lw->ffn_up_exps || !lw->ffn_down_exps) return false;
    const uint64_t gate_bytes = lw->ffn_gate_exps->bytes / DS4_N_EXPERT;
    const uint64_t down_bytes = lw->ffn_down_exps->bytes / DS4_N_EXPERT;
    const ds4_gpu_stream_expert_table table = {
        .model_map = e->model.map, .model_size = e->model.size, .layer = il,
        .n_total_expert = DS4_N_EXPERT,
        .gate_offset = lw->ffn_gate_exps->abs_offset,
        .up_offset = lw->ffn_up_exps->abs_offset,
        .down_offset = lw->ffn_down_exps->abs_offset,
        .gate_expert_bytes = gate_bytes, .down_expert_bytes = down_bytes,
    };
    if (!ds4_gpu_wait_committed()) return false;
    if (!glm_graph_begin_commands_if_needed()) return false;
    return ds4_gpu_ssd_prefill_stage_submit(&table, e->ssd_streaming_prefill_headroom_bytes) != 0;
}

static bool muse_ssd_prefill_stage_seed(struct ds4_muse_graph *g, ds4_engine *e,
                                         const ds4_layer_weights *lw, uint32_t il, uint32_t T) {
    const uint32_t K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT;
    if (!g->stream_sel || !g->stream_ids || NE > 384u) return false;
    if (ds4_gpu_end_commands() == 0) return false;
    if (!ds4_gpu_tensor_read(g->selected, 0, g->stream_sel,
                             (uint64_t)T * K * sizeof(int32_t))) return false;
    uint8_t seen[384] = { 0 };
    uint32_t n = 0;
    for (uint64_t i = 0; i < (uint64_t)T * K; i++) {
        const int32_t id = g->stream_sel[i];
        if (id >= 0 && (uint32_t)id < NE && !seen[id]) { seen[id] = 1; g->stream_ids[n++] = id; }
    }
    if (!glm_graph_begin_commands_if_needed()) return false;
    if (n) {
        const uint64_t gate_bytes = lw->ffn_gate_exps->bytes / NE;
        const uint64_t down_bytes = lw->ffn_down_exps->bytes / NE;
        const ds4_gpu_stream_expert_table table = {
            .model_map = e->model.map, .model_size = e->model.size, .layer = il,
            .n_total_expert = NE,
            .gate_offset = lw->ffn_gate_exps->abs_offset,
            .up_offset = lw->ffn_up_exps->abs_offset,
            .down_offset = lw->ffn_down_exps->abs_offset,
            .gate_expert_bytes = gate_bytes, .down_expert_bytes = down_bytes,
        };
        if (ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, g->stream_ids, NULL, n) == 0) {
            fprintf(stderr, "ds4: Muse Spark could not promote %u staged experts of layer %u into the cache\n", n, il);
            return false;
        }
    }
    g->stream_n = n;
    return true;
}

static int muse_ssd_prefill_stage_overlap_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on;
}

static void muse_ssd_prefill_stage_cleanup(int *active) {
    if (active && *active) ds4_gpu_ssd_prefill_stage_release();
    g_muse_ssd_prefill_stage_active = false;
}
#endif

static void muse_tp_kv_split(uint32_t rank, uint32_t world, uint32_t *kv0, uint32_t *nkv) {
    const uint32_t group_cols = ((uint32_t)DS4_N_HEAD / (uint32_t)DS4_N_HEAD_KV) * (uint32_t)DS4_N_HEAD_DIM;
    uint32_t align = 1u;
    if (group_cols > 0u && (group_cols % 256u) != 0u && (256u % group_cols) == 0u) {
        const uint32_t need = 256u / group_cols;
        if ((uint32_t)DS4_N_HEAD_KV >= world * need && ((uint32_t)DS4_N_HEAD_KV % need) == 0u)
            align = need;
    }
    ds4_tp_dense_split_by_shares(rank, world, DS4_N_HEAD_KV, align, kv0, nkv);
}

static bool muse_rows_dense(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *t, uint64_t in_dim,
                            uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n, bool joined) {
    return muse_rows_dense_at(out, m, t, t->abs_offset, in_dim, out_dim, x, n, joined);
}

static bool muse_kslice_each(ds4_gpu_tensor *part, const ds4_model *m, const ds4_tensor *t, uint64_t k_off, uint64_t k_cnt,
                             ds4_gpu_tensor *heads, uint32_t T);

static bool muse_rows_kslice(ds4_gpu_tensor *part, const ds4_model *m, const ds4_tensor *t, uint64_t full_in,
                             uint64_t k_off, uint64_t k_cnt, uint64_t out_dim, ds4_gpu_tensor *x, uint32_t n) {
    if (n == 1u)
        return ds4_gpu_matmul_quant_kslice_rows_tensor(part, m->map, m->size, t->abs_offset, t->type, full_in,
                                                       k_off, k_cnt, out_dim, x, 1) != 0;
    if (t->type == DS4_TENSOR_Q8_0 && (full_in & 31u) == 0 && (k_off & 31u) == 0 && (k_cnt & 31u) == 0) {
        for (uint32_t done = 0; done < n;) {
            const uint32_t rem = n - done;
            const uint32_t c = rem <= 8u ? rem : rem <= 16u ? (rem + 1u) / 2u : 8u;
            ds4_gpu_tensor *pv = done == 0u && c == n ? part
                : ds4_gpu_tensor_view(part, (uint64_t)done * out_dim * sizeof(float), (uint64_t)c * out_dim * sizeof(float));
            const bool ok = pv && ds4_gpu_matmul_q8_0_kslice_tok_tensor(pv, m->map, m->size, t->abs_offset,
                                                                        full_in, k_off, k_cnt, out_dim, x,
                                                                        (uint64_t)done * k_cnt, k_cnt, c) != 0;
            if (pv != part) ds4_gpu_tensor_free(pv);
            if (!ok) return false;
            done += c;
        }
        return true;
    }
    if (t->type == DS4_TENSOR_Q6_K && (k_off & 255u) == 0 && (k_cnt & 255u) == 0) {
        for (uint32_t done = 0; done < n;) {
            const uint32_t rem = n - done;
            const uint32_t c = rem <= 9u ? rem : rem <= 18u ? (rem + 1u) / 2u : 9u;
            ds4_gpu_tensor *pv = done == 0u && c == n ? part
                : ds4_gpu_tensor_view(part, (uint64_t)done * out_dim * sizeof(float), (uint64_t)c * out_dim * sizeof(float));
            ds4_gpu_tensor *xv = done == 0u && c == n ? x
                : ds4_gpu_tensor_view(x, (uint64_t)done * k_cnt * sizeof(float), (uint64_t)c * k_cnt * sizeof(float));
            const bool ok = pv && xv && ds4_gpu_matmul_quant_kslice_rows_tensor(pv, m->map, m->size, t->abs_offset,
                                                                                t->type, full_in, k_off, k_cnt,
                                                                                out_dim, xv, c) != 0;
            if (pv != part) ds4_gpu_tensor_free(pv);
            if (xv != x) ds4_gpu_tensor_free(xv);
            if (!ok) return false;
            done += c;
        }
        return true;
    }
    return muse_kslice_each(part, m, t, k_off, k_cnt, x, n);
}

static bool muse_attend_one(struct ds4_muse_graph *g, uint32_t il, uint32_t pos, ds4_gpu_tensor *qn, ds4_gpu_tensor *kn,
                            ds4_gpu_tensor *v, ds4_gpu_tensor *heads, ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, uint32_t Hr,
                            uint32_t HKr) {
    const uint32_t D = DS4_N_HEAD_DIM;
    const bool sliding = ds4_muse_layer_is_sliding(il);
    const uint32_t cap = muse_cache_rows(g, il), n_keys = sliding && pos + 1u > cap ? cap : pos + 1u;
    if (sliding &&
        (!ds4_gpu_rope_tail_tensor(qn, 1, Hr, D, D, pos, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
         !ds4_gpu_rope_tail_tensor(kn, 1, HKr, D, D, pos, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
        return false;
    if (!ds4_gpu_core_kv_store_tensor(kc, vc, kn, v, 1, HKr, D, cap, pos, sliding)) return false;
    if (sliding && ds4_gpu_core_attention_decode_window_ok(1, pos, n_keys, cap, DS4_N_SWA, Hr, HKr, D))
        return ds4_gpu_core_attention_decode_window_tensor(heads, qn, kc, vc, 1, pos, n_keys, cap, DS4_N_SWA, Hr, HKr, D) != 0;
    if (sliding && !ds4_gpu_core_window_mask_tensor(g->mask, 1, cap, DS4_N_SWA, pos, n_keys)) return false;
    return ds4_gpu_core_attention_tensor(heads, qn, kc, vc, sliding ? g->mask : NULL, 1, pos, n_keys, cap, Hr, HKr, D) != 0;
}

static bool muse_attend_each(struct ds4_muse_graph *g, uint32_t il, uint32_t pos0, uint32_t T, ds4_gpu_tensor *kc,
                             ds4_gpu_tensor *vc, uint32_t Hr, uint32_t HKr) {
    const uint64_t QDr = (uint64_t)Hr * DS4_N_HEAD_DIM, KDr = (uint64_t)HKr * DS4_N_HEAD_DIM;
    for (uint32_t r = 0; r < T; r++) {
        ds4_gpu_tensor *qn = metal_graph_tensor_row_view(g->qn, r, QDr), *kn = metal_graph_tensor_row_view(g->kn, r, KDr);
        ds4_gpu_tensor *v = metal_graph_tensor_row_view(g->v, r, KDr), *hd = metal_graph_tensor_row_view(g->heads, r, QDr);
        const bool ok = qn && kn && v && hd && muse_attend_one(g, il, pos0 + r, qn, kn, v, hd, kc, vc, Hr, HKr);
        ds4_gpu_tensor_free(qn);
        ds4_gpu_tensor_free(kn);
        ds4_gpu_tensor_free(v);
        ds4_gpu_tensor_free(hd);
        if (!ok) return false;
    }
    return true;
}

static bool muse_attend_rows(struct ds4_muse_graph *g, uint32_t il, uint32_t pos0, uint32_t T, ds4_gpu_tensor *kc,
                             ds4_gpu_tensor *vc, uint32_t Hr, uint32_t HKr) {
    const uint32_t D = DS4_N_HEAD_DIM;
    const bool sliding = ds4_muse_layer_is_sliding(il);
    const uint32_t cap = muse_cache_rows(g, il), n_keys = sliding && pos0 + T > cap ? cap : pos0 + T;
    if (sliding) {
        const uint32_t nk0 = pos0 + 1u > cap ? cap : pos0 + 1u;
        const uint32_t nk1 = pos0 + T > cap ? cap : pos0 + T;
        if (ds4_gpu_core_attention_decode_window_ok(1u, pos0, nk0, cap, DS4_N_SWA, Hr, HKr, D) !=
            ds4_gpu_core_attention_decode_window_ok(1u, pos0 + T - 1u, nk1, cap, DS4_N_SWA, Hr, HKr, D))
            return muse_attend_each(g, il, pos0, T, kc, vc, Hr, HKr);
    } else if (ds4_gpu_core_attention_decode_causal_ok(1u, pos0, Hr, HKr, D) !=
               ds4_gpu_core_attention_decode_causal_ok(1u, pos0 + T - 1u, Hr, HKr, D)) {
        return muse_attend_each(g, il, pos0, T, kc, vc, Hr, HKr);
    }
    const bool win_nax = sliding &&
        ds4_gpu_core_attention_decode_window_ok(T, pos0, n_keys, cap, DS4_N_SWA, Hr, HKr, D);
    if (sliding && !win_nax &&
        ds4_gpu_core_attention_decode_window_ok(1u, pos0, pos0 + 1u > cap ? cap : pos0 + 1u, cap, DS4_N_SWA, Hr, HKr, D))
        return muse_attend_each(g, il, pos0, T, kc, vc, Hr, HKr);
    const bool causal_nax = !sliding && ds4_gpu_core_attention_decode_causal_ok(T, pos0, Hr, HKr, D) != 0;
    if (!sliding && !causal_nax && ds4_gpu_core_attention_decode_causal_ok(1u, pos0, Hr, HKr, D) != 0)
        return muse_attend_each(g, il, pos0, T, kc, vc, Hr, HKr);
    const bool need_mask = !win_nax && (sliding || !causal_nax);
    if (need_mask && ds4_gpu_tensor_bytes(g->mask) < (uint64_t)T * n_keys * sizeof(uint16_t))
        return muse_attend_each(g, il, pos0, T, kc, vc, Hr, HKr);
    if (sliding &&
        (!ds4_gpu_rope_tail_tensor(g->qn, T, Hr, D, D, pos0, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
         !ds4_gpu_rope_tail_tensor(g->kn, T, HKr, D, D, pos0, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
        return false;
    if (!ds4_gpu_core_kv_store_tensor(kc, vc, g->kn, g->v, T, HKr, D, cap, pos0, sliding)) return false;
    if (win_nax)
        return ds4_gpu_core_attention_decode_window_tensor(g->heads, g->qn, kc, vc, T, pos0, n_keys, cap,
                                                           DS4_N_SWA, Hr, HKr, D) != 0;
    return (!need_mask || ds4_gpu_core_window_mask_tensor(g->mask, T, cap, sliding ? DS4_N_SWA : cap, pos0, n_keys)) &&
           ds4_gpu_core_attention_decode_rows_tensor(g->heads, g->qn, kc, vc, need_mask ? g->mask : NULL,
                                                     T, pos0, n_keys, cap, Hr, HKr, D);
}

static bool muse_steer_each(struct ds4_muse_graph *g, ds4_gpu_tensor *x, uint32_t il, uint32_t T, bool attn) {
    if (!g->steer.dirs) return true;
    for (uint32_t r = 0; r < T; r++) {
        ds4_gpu_tensor *row = metal_graph_tensor_row_view(x, r, DS4_N_EMBD);
        const bool ok = row && muse_steer(g, row, il, 1, attn);
        ds4_gpu_tensor_free(row);
        if (!ok) return false;
    }
    return true;
}

static bool muse_kslice_each(ds4_gpu_tensor *part, const ds4_model *m, const ds4_tensor *t, uint64_t k_off, uint64_t k_cnt,
                             ds4_gpu_tensor *heads, uint32_t T) {
    for (uint32_t r = 0; r < T; r++) {
        ds4_gpu_tensor *out = metal_graph_tensor_row_view(part, r, DS4_N_EMBD), *in = metal_graph_tensor_row_view(heads, r, k_cnt);
        const bool ok = out && in && ds4_gpu_matmul_quant_kslice_rows_tensor(out, m->map, m->size, t->abs_offset, t->type,
                                                                           (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, k_off,
                                                                           k_cnt, DS4_N_EMBD, in, 1) != 0;
        ds4_gpu_tensor_free(out);
        ds4_gpu_tensor_free(in);
        if (!ok) return false;
    }
    return true;
}

static bool muse_router_rows_exact(ds4_gpu_tensor *router, ds4_gpu_tensor *f, const ds4_model *m, uint64_t off,
                                   uint32_t T) {
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT;
    if (ds4_gpu_matmul_narrow_rows_exact_tensor(router, m->map, off, E, NE, f, T)) return true;
    const bool has_narrow = ds4_gpu_narrow_has(m->map, off) != 0;
    if (!has_narrow &&
        ds4_gpu_matmul_f32_rows_exact_tensor(router, m->map, m->size, off, E, NE, f, T))
        return true;
    if (T > 8u) {
        bool ok = true;
        for (uint32_t done = 0u; ok && done < T;) {
            const uint32_t rem = T - done;
            const uint32_t c = rem <= 8u ? rem : rem <= 16u ? (rem + 1u) / 2u : 8u;
            ds4_gpu_tensor *out = ds4_gpu_tensor_view(router, (uint64_t)done * NE * sizeof(float),
                                                      (uint64_t)c * NE * sizeof(float));
            ds4_gpu_tensor *in = ds4_gpu_tensor_view(f, (uint64_t)done * E * sizeof(float),
                                                     (uint64_t)c * E * sizeof(float));
            ok = out && in &&
                 (has_narrow
                     ? ds4_gpu_matmul_narrow_rows_exact_tensor(out, m->map, off, E, NE, in, c) != 0
                     : ds4_gpu_matmul_f32_rows_exact_tensor(out, m->map, m->size, off, E, NE, in, c) != 0);
            ds4_gpu_tensor_free(out);
            ds4_gpu_tensor_free(in);
            done += c;
        }
        if (ok) return true;
    }
    for (uint32_t r = 0; r < T; r++) {
        ds4_gpu_tensor *out = metal_graph_tensor_row_view(router, r, NE), *in = metal_graph_tensor_row_view(f, r, E);
        const bool ok = out && in && (ds4_gpu_matmul_narrow_tensor(out, m->map, off, E, NE, in) ||
                                      ds4_gpu_matmul_f32_tensor(out, m->map, m->size, off, E, NE, in, 1));
        ds4_gpu_tensor_free(out);
        ds4_gpu_tensor_free(in);
        if (!ok) return false;
    }
    return true;
}

static bool muse_mid_each(struct ds4_muse_graph *g, const ds4_model *m, const ds4_layer_weights *lw, uint32_t T) {
    const uint32_t K = DS4_N_EXPERT_USED, LAT = DS4_N_MOE_LATENT, FF = DS4_N_FF_EXP;
    for (uint32_t r = 0; r < T; r++) {
        ds4_gpu_tensor *mid = metal_graph_tensor_row_view(g->mid, r, (uint64_t)K * FF);
        ds4_gpu_tensor *l = metal_graph_tensor_row_view(g->l, r, LAT), *sel = metal_graph_tensor_row_view(g->selected, r, K);
        const bool ok = mid && l && sel &&
            ds4_gpu_core_moe_mv_mid_tensor(mid, l, sel, m->map, m->size, lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset,
                                           lw->ffn_gate_exps->type, DS4_N_EXPERT, 1, K, LAT, FF, 0, 0, UINT32_MAX) != 0;
        ds4_gpu_tensor_free(mid);
        ds4_gpu_tensor_free(l);
        ds4_gpu_tensor_free(sel);
        if (!ok) return false;
    }
    return true;
}

static uint32_t muse_attn_nax_ctx_max_splits(uint32_t ctx) {
    uint32_t s = 128u;
    const uint32_t hi = (uint32_t)(((uint64_t)ctx + DS4_SPEC_WINDOW_MAX + 1023u) / 1024u);
    return hi > s ? hi : s;
}

static bool muse_attn_nax_part_ready(struct ds4_muse_graph *h, const struct ds4_muse_graph *g,
                                     uint32_t n_rows, uint32_t Hr, uint32_t max_splits) {
    const uint64_t need = (uint64_t)n_rows * (uint64_t)Hr * (uint64_t)(max_splits ? max_splits : 1u) * 264ull;
    if (need == 0u) return true;
    if (h->attn_part && ds4_gpu_tensor_bytes(h->attn_part) >= need) return true;
    if (g && g->held_encode) return false;
    const bool active = ds4_gpu_commands_active() != 0;
    if (h->attn_part && active) {
        if (!ds4_gpu_commit_point() || !ds4_gpu_wait_committed() || !ds4_gpu_begin_commands())
            return false;
    }
    const uint32_t ctx = (g && g->ctx > h->ctx) ? g->ctx : h->ctx;
    const uint32_t ctx_splits = muse_attn_nax_ctx_max_splits(ctx);
    const uint32_t grow_rows = n_rows < DS4_SPEC_WINDOW_CHUNK ? DS4_SPEC_WINDOW_CHUNK : n_rows;
    const uint32_t grow_hr = Hr < DS4_N_HEAD ? DS4_N_HEAD : Hr;
    const uint32_t grow_splits = max_splits < ctx_splits ? ctx_splits : max_splits;
    const uint64_t alloc_bytes = (uint64_t)grow_rows * (uint64_t)grow_hr * (uint64_t)grow_splits * 264ull;
    ds4_gpu_tensor_free(h->attn_part);
    h->attn_part = ds4_gpu_tensor_alloc(alloc_bytes >= need ? alloc_bytes : need);
    return h->attn_part != NULL;
}

bool ds4_muse_test_attn_part_ready_contract(void) {
    if (muse_attn_nax_ctx_max_splits(32768u) != 128u ||
        muse_attn_nax_ctx_max_splits(65536u) != 128u ||
        muse_attn_nax_ctx_max_splits(262144u) < 257u)
        return false;
    const uint32_t saved_n_head = g_ds4_shape.n_head;
    g_ds4_shape.n_head = 128u;
    struct ds4_muse_graph h = { .ctx = 65536u, .attn_part = ds4_gpu_tensor_alloc(64u) };
    struct ds4_muse_graph h_held = { .ctx = 65536u, .attn_part = ds4_gpu_tensor_alloc(64u) };
    struct ds4_muse_graph g_held = { .ctx = 65536u, .held_encode = true };
    struct ds4_muse_graph h2 = { .ctx = 65536u, .attn_part = ds4_gpu_tensor_alloc(64u) };
    bool ok = h.attn_part && h_held.attn_part && h2.attn_part &&
              ds4_gpu_begin_commands() != 0 && ds4_gpu_commands_active() != 0;
    ok = ok && !muse_attn_nax_part_ready(&h_held, &g_held, 8u, 64u, 65u) &&
         ds4_gpu_commands_active() != 0;
    ok = ok && muse_attn_nax_part_ready(&h, NULL, 1u, 4u, 2u) &&
         ds4_gpu_commands_active() != 0 &&
         ds4_gpu_tensor_bytes(h.attn_part) >= (uint64_t)DS4_SPEC_WINDOW_CHUNK * 128u * 128u * 264ull &&
         muse_attn_nax_part_ready(&h, &g_held, 8u, 64u, 65u);
    ok = ok && muse_attn_part_ready(&h2, 2u, 4u, 2u) &&
         ds4_gpu_commands_active() != 0 &&
         ds4_gpu_tensor_bytes(h2.attn_part) >= ds4_gpu_muse_attn_part_bytes(DS4_TP_BATCH_MAX_ROWS, 128u, 16u);
    if (ds4_gpu_commands_active()) {
        if (!ds4_gpu_end_commands()) ok = false;
    }
    ds4_gpu_tensor_free(h2.attn_part);
    ds4_gpu_tensor_free(h_held.attn_part);
    ds4_gpu_tensor_free(h.attn_part);
    g_ds4_shape.n_head = saved_n_head;
    return ok;
}

static bool muse_nax_gate_can_all(uint32_t pos0, uint32_t T, uint32_t cap, int sliding, uint32_t Hr, uint32_t HKr) {
    if (T == 0u || Hr == 0u || HKr == 0u || (Hr % HKr) != 0u) return false;
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t p = pos0 + r;
        const uint32_t nk = sliding && p + 1u > cap ? cap : p + 1u;
        if (!ds4_gpu_muse_attn_decode_nax_ok(1u, p, nk, cap, DS4_N_SWA, sliding, Hr, HKr, DS4_N_HEAD_DIM))
            return false;
    }
    return true;
}

static bool muse_attend_nax_gate_rows(struct ds4_muse_graph *g, const ds4_engine *e, uint32_t pos0, uint32_t T,
                                      ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, uint32_t Hr, uint32_t HKr,
                                      int sliding, uint32_t cap, float eps) {
    struct ds4_muse_graph *holder = muse_batch_holder(e, g);
    const uint32_t D = DS4_N_HEAD_DIM;
    const uint32_t gqa = Hr / HKr;
    if (gqa == 0u || (16u % gqa) != 0u) return false;
    const uint32_t max_tok = 5u * (16u / gqa);
    for (uint32_t done = 0; done < T;) {
        uint32_t c = T - done;
        if (c > max_tok) c = max_tok;
        const uint32_t p0 = pos0 + done;
        const uint32_t nk0 = sliding && p0 + 1u > cap ? cap : p0 + 1u;
        const int b0 = ds4_gpu_muse_attn_decode_nax_ok(1u, p0, nk0, cap, DS4_N_SWA, sliding, Hr, HKr, D);
        if (!b0) return false;
        uint32_t take = 1u;
        while (take < c) {
            const uint32_t pt = p0 + take;
            const uint32_t nkt = sliding && pt + 1u > cap ? cap : pt + 1u;
            if (ds4_gpu_muse_attn_decode_nax_ok(1u, pt, nkt, cap, DS4_N_SWA, sliding, Hr, HKr, D) != b0) break;
            take++;
        }
        const uint32_t nk = sliding && p0 + take > cap ? cap : p0 + take;
        const uint32_t splits = ds4_gpu_muse_attn_decode_nax_splits(take, p0, nk, DS4_N_SWA, sliding);
        if (!muse_attn_nax_part_ready(holder, g, take, Hr, splits)) return false;
        const uint64_t row_bytes = (uint64_t)Hr * D * sizeof(float);
        ds4_gpu_tensor *qnv = (done == 0u && take == T) ? g->qn
            : ds4_gpu_tensor_view(g->qn, (uint64_t)done * row_bytes, (uint64_t)take * row_bytes);
        ds4_gpu_tensor *gv = (done == 0u && take == T) ? g->g
            : ds4_gpu_tensor_view(g->g, (uint64_t)done * row_bytes, (uint64_t)take * row_bytes);
        ds4_gpu_tensor *hv = (done == 0u && take == T) ? g->heads
            : ds4_gpu_tensor_view(g->heads, (uint64_t)done * row_bytes, (uint64_t)take * row_bytes);
        const bool ok = qnv && gv && hv &&
            ds4_gpu_muse_attn_decode_nax_gate_tensor(hv, qnv, gv, kc, vc, holder->attn_part,
                                                     take, p0, nk, cap, DS4_N_SWA, sliding, Hr, HKr, D, eps) != 0;
        if (qnv != g->qn) ds4_gpu_tensor_free(qnv);
        if (gv != g->g) ds4_gpu_tensor_free(gv);
        if (hv != g->heads) ds4_gpu_tensor_free(hv);
        if (!ok) return false;
        done += take;
    }
    return true;
}

static bool muse_layer(struct ds4_muse_graph *g, ds4_engine *e, uint32_t il, uint32_t T, bool attn_normed,
                       const ds4_layer_weights *next) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const void *map = mdl->map;
    const uint64_t size = mdl->size;
    const uint32_t E = DS4_N_EMBD, H = DS4_N_HEAD, HK = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM, QD = H * D, KD = HK * D;
    const uint32_t LAT = DS4_N_MOE_LATENT, FF = DS4_N_FF_EXP, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const float eps = DS4_RMS_EPS, eps_post = g_ds4_shape.post_norm_eps;
    const bool sliding = ds4_muse_layer_is_sliding(il);
    const bool rows = g->rows.on, cut = g->tp_attn && !rows, exact = !rows && T > 1u && T <= ds4_gpu_verify_rows_exact();
    const bool w10 = muse_w10_enabled();
    const uint32_t pos0 = rows ? g->rows.pos0 + g->rows.row0[g->tp_rank] : g->pos, cap = muse_cache_rows(g, il);
    const uint32_t n_keys = sliding && pos0 + T > cap ? cap : pos0 + T;
    const char *step = NULL;
    ds4_gpu_tensor *kc = g->k_cache[il], *vc = g->v_cache[il], *kv_view[2] = { NULL, NULL };
    uint64_t kv_seq[DS4_ROWS_MAX_WORLD] = {0};
#define MUSE_STEP(name, call) do { if (!(call)) { step = name; goto failed; } } while (0)
    MUSE_STEP("muse_x_in dump", muse_debug_row("muse_x_in", g->x, E, T, il));
    const uint32_t HKr = cut ? g->tp_nkv : HK, Hr = HKr * (H / HK), kv0 = cut ? g->tp_kv0 : 0u, h0 = kv0 * (H / HK);
    const uint32_t QDr = Hr * D, KDr = HKr * D;
    const uint64_t q_row = lw->attn_q->bytes / QD, k_row = lw->attn_k->bytes / KD, v_row = lw->attn_v->bytes / KD, g_row = lw->attn_gate->bytes / QD;
    if (!attn_normed)
        MUSE_STEP("attention norm", ds4_gpu_rms_norm_weight_rows_tensor(g->a, g->x, map, size, lw->attn_norm->abs_offset, E, T, eps));
    const uint64_t q_off = lw->attn_q->abs_offset + (uint64_t)h0 * D * q_row;
    const uint64_t k_off = lw->attn_k->abs_offset + (uint64_t)kv0 * D * k_row, v_off = lw->attn_v->abs_offset + (uint64_t)kv0 * D * v_row;
    const uint64_t g_off = lw->attn_gate->abs_offset + (uint64_t)h0 * D * g_row;
    if (exact) {
        MUSE_STEP("qkvg projection rows",
                  muse_rows_qkvg(g->q, g->k, g->v, g->g, mdl, lw, q_off, k_off, v_off, g_off, E, QDr, KDr, g->a, T));
    } else if (!muse_qkvg_one_dispatch(g, lw, map, size, T, q_off, k_off, v_off, g_off, E, KDr, QDr)) {
        const bool same_qkv = w10 && T > 1u;
        if (same_qkv) ds4_gpu_core_mm_same_input(1);
        const int cg_qkv = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        bool ok_qkv = ds4_gpu_matmul_quant_tensor(g->q, map, size, q_off, lw->attn_q->type, E, QDr, g->a, T) != 0;
        if (ok_qkv && !muse_kvg_one_dispatch(g, lw, map, size, T, k_off, v_off, g_off, E, KDr, QDr)) {
            ok_qkv = ds4_gpu_matmul_quant_tensor(g->k, map, size, k_off, lw->attn_k->type, E, KDr, g->a, T) != 0 &&
                     ds4_gpu_matmul_quant_tensor(g->v, map, size, v_off, lw->attn_v->type, E, KDr, g->a, T) != 0 &&
                     ds4_gpu_matmul_quant_tensor(g->g, map, size, g_off, lw->attn_gate->type, E, QDr, g->a, T) != 0;
        }
        ds4_gpu_concurrent_group_end(cg_qkv);
        if (same_qkv) ds4_gpu_core_mm_same_input(0);
        MUSE_STEP("qkvg projections", ok_qkv);
    }
    MUSE_STEP("muse_a dump", muse_debug_row("muse_a", g->a, E, T, il));
    MUSE_STEP("muse_q dump", muse_debug_row("muse_q", g->q, QDr, T, il));
    MUSE_STEP("muse_k dump", muse_debug_row("muse_k", g->k, KDr, T, il));
    MUSE_STEP("muse_v dump", muse_debug_row("muse_v", g->v, KDr, T, il));
    MUSE_STEP("muse_g dump", muse_debug_row("muse_g", g->g, QDr, T, il));
    if (cut && g->cache_whole) {
        kc = kv_view[0] = muse_cache_view(g->k_cache[il], g, il, kv0, HKr);
        vc = kv_view[1] = muse_cache_view(g->v_cache[il], g, il, kv0, HKr);
        MUSE_STEP("cache heads", kc && vc);
    }
    const bool debug_qkn = metal_graph_debug_wants("muse_qn", il, 0) || metal_graph_debug_wants("muse_kn", il, 0);
    const bool attn_fuse_ok = muse_attn_fused_enabled();
    const bool want_nax_gate = attn_fuse_ok && !rows && (T == 1u || exact) &&
        muse_nax_gate_can_all(pos0, T, cap, sliding ? 1 : 0, Hr, HKr);
    const bool qk_prep_fused = attn_fuse_ok && !debug_qkn && (!exact || want_nax_gate) &&
        ds4_gpu_muse_qk_norm_rope_kv_tensor(g->qn, rows ? g->kn : NULL, kc, vc, g->q, g->k, g->v,
                                            map, size, lw->attn_q_norm->abs_offset, lw->attn_k_norm->abs_offset,
                                            T, Hr, HKr, D, cap, pos0, sliding ? 1 : 0, eps, DS4_ROPE_FREQ_BASE) != 0;
    if (!qk_prep_fused) {
        const int cg_n = (T <= 8u && !exact) ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok_n = ds4_gpu_rms_norm_weight_rows_tensor(g->qn, g->q, map, size, lw->attn_q_norm->abs_offset, D, T * Hr, eps) != 0 &&
                          ds4_gpu_rms_norm_weight_rows_tensor(g->kn, g->k, map, size, lw->attn_k_norm->abs_offset, D, T * HKr, eps) != 0;
        ds4_gpu_concurrent_group_end(cg_n);
        MUSE_STEP("q/k norm", ok_n);
        if (sliding && !exact) {
            const int cg_r = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
            const bool ok_r = ds4_gpu_rope_tail_tensor(g->qn, T, Hr, D, D, pos0, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) != 0 &&
                              ds4_gpu_rope_tail_tensor(g->kn, T, HKr, D, D, pos0, 262144, false, DS4_ROPE_FREQ_BASE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) != 0;
            ds4_gpu_concurrent_group_end(cg_r);
            MUSE_STEP("q/k rope", ok_r);
        }
    }
    MUSE_STEP("muse_qn dump", muse_debug_row("muse_qn", g->qn, QDr, T, il));
    MUSE_STEP("muse_kn dump", muse_debug_row("muse_kn", g->kn, KDr, T, il));
    bool head_gated = false;
    if (want_nax_gate) {
        if (!qk_prep_fused)
            MUSE_STEP("kv store", ds4_gpu_core_kv_store_tensor(kc, vc, g->kn, g->v, T, HKr, D, cap, pos0, sliding));
        MUSE_STEP("nax decode attention and gate",
                  muse_attend_nax_gate_rows(g, e, pos0, T, kc, vc, Hr, HKr, sliding ? 1 : 0, cap, eps));
        head_gated = true;
    } else if (exact) {
        MUSE_STEP("the rows' rope, K/V store, window and attention as decode runs each", muse_attend_rows(g, il, pos0, T, kc, vc, Hr, HKr));
    } else {
        if (!qk_prep_fused)
            MUSE_STEP("kv store", ds4_gpu_core_kv_store_tensor(kc, vc, g->kn, g->v, T, HKr, D, cap, pos0, sliding));
        if (rows) {
            MUSE_STEP("K/V rows to every rank", muse_rows_kv_post(g, il, T, kv_seq));
            for (uint32_t p = 0; p < g->tp_rank; p++)
                MUSE_STEP("K/V rows of a rank before", muse_rows_kv_store(g, il, p, kv_seq[p], cap, sliding));
        }
        if (sliding && T == 1u && !rows &&
            ds4_gpu_core_attention_decode_window_ok(1u, pos0, n_keys, cap, DS4_N_SWA, Hr, HKr, D)) {
            MUSE_STEP("attention",
                      ds4_gpu_core_attention_decode_window_tensor(g->heads, g->qn, kc, vc, 1u, pos0, n_keys, cap,
                                                                  DS4_N_SWA, Hr, HKr, D));
        } else {
            if (sliding) MUSE_STEP("window mask", ds4_gpu_core_window_mask_tensor(g->mask, T, cap, DS4_N_SWA, pos0, n_keys));
            MUSE_STEP("attention", ds4_gpu_core_attention_tensor(g->heads, g->qn, kc, vc, sliding ? g->mask : NULL,
                                                                  T, pos0, n_keys, cap, Hr, HKr, D));
        }
    }
    if (rows)
        for (uint32_t p = g->tp_rank + 1u; p < g->tp_world; p++)
            MUSE_STEP("K/V rows of a rank after", muse_rows_kv_store(g, il, p, kv_seq[p], cap, sliding));
    if (!head_gated)
        MUSE_STEP("head norm and gate", ds4_gpu_core_rms_norm_gate_rows_tensor(g->heads, g->g, T * Hr, D, eps));
    if (!cut) {
        MUSE_STEP("output projection", exact ? muse_rows_dense(g->o, mdl, lw->attn_output, QD, E, g->heads, T, false)
                                             : ds4_gpu_matmul_quant_tensor(g->o, map, size, lw->attn_output->abs_offset,
                                                                           lw->attn_output->type, QD, E, g->heads, T));
    } else {
        ds4_gpu_tensor *part = muse_tp_partial(g, il, DS4_TP_GATE_ATTN, T);
        MUSE_STEP("output projection", exact ? muse_kslice_each(part, mdl, lw->attn_output, (uint64_t)h0 * D, QDr, g->heads, T)
                                             : ds4_gpu_matmul_quant_kslice_rows_tensor(part, map, size, lw->attn_output->abs_offset,
                                                                                       lw->attn_output->type, QD, (uint64_t)h0 * D,
                                                                                       QDr, E, g->heads, T));
        MUSE_STEP("attention gate", muse_tp_attn_gate(g, il, T, g->o));
    }
    MUSE_STEP("attention steering", exact ? muse_steer_each(g, g->o, il, T, true) : muse_steer(g, g->o, il, T, true));
    MUSE_STEP("attention residual and ffn norm",
              (w10 ? ds4_gpu_muse_rms_norm_residual_norm_tensor : ds4_gpu_core_rms_norm_residual_norm_tensor)(
                  g->h, g->f, g->x, g->o, map, size, UINT64_MAX,
                  lw->attn_resid_alpha->abs_offset, lw->attn_resid_beta->abs_offset,
                  lw->ffn_norm->abs_offset, E, T, eps_post, eps));
    MUSE_STEP("muse_attn_heads dump", muse_debug_row("muse_attn_heads", g->heads, QDr, T, il));
    MUSE_STEP("muse_attn_h dump", muse_debug_row("muse_attn_h", g->h, E, T, il));
    if (rows) {
        MUSE_STEP("experts by rows", muse_rows_ffn(g, mdl, lw, il, T));
        goto muse_ffn_done;
    }
    {
        const bool same_ffn = w10 && !exact && T > 1u;
        if (same_ffn) ds4_gpu_core_mm_same_input(1);
        const int cg_f1 = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok_f1 = (exact ? muse_router_rows_exact(g->router, g->f, mdl, lw->ffn_gate_inp->abs_offset, T)
                                  : ((T == 1 && ds4_gpu_matmul_narrow_tensor(g->router, map, lw->ffn_gate_inp->abs_offset, E, NE, g->f)) ||
                                     ds4_gpu_matmul_f32_tensor(g->router, map, size, lw->ffn_gate_inp->abs_offset, E, NE, g->f, T))) &&
                           (exact ? muse_rows_dense(g->ld, mdl, lw->ffn_latent_down, E, LAT, g->f, T, false)
                                  : ds4_gpu_matmul_quant_tensor(g->ld, map, size, lw->ffn_latent_down->abs_offset,
                                                                lw->ffn_latent_down->type, E, LAT, g->f, T) != 0);
        ds4_gpu_concurrent_group_end(cg_f1);
        if (same_ffn) ds4_gpu_core_mm_same_input(0);
        MUSE_STEP("router and latent down", ok_f1);
    }
    if (w10) {
        MUSE_STEP("router topk and pre-expert norm",
                  ds4_gpu_muse_router_pre_norm_tensor(g->selected, g->weights, g->l, g->router, g->ld,
                                                      map, size, lw->ffn_exp_probs_b->abs_offset,
                                                      lw->ffn_pre_exp_norm->abs_offset,
                                                      T, NE, K, LAT, 6.103515625e-5f, eps) != 0);
    } else {
        const int cg_f2 = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok_f2 = ds4_gpu_core_moe_router_sigmoid_topk_tensor(g->selected, g->weights, g->router, map, size,
                                                                       lw->ffn_exp_probs_b->abs_offset,
                                                                       T, NE, K, 6.103515625e-5f) != 0 &&
                           ds4_gpu_rms_norm_weight_rows_tensor(g->l, g->ld, map, size,
                                                               lw->ffn_pre_exp_norm->abs_offset, LAT, T, eps) != 0;
        ds4_gpu_concurrent_group_end(cg_f2);
        MUSE_STEP("router topk and pre-expert norm", ok_f2);
    }
    if (exact && ds4_verify_expert_overlap_on()) MUSE_STEP("expert overlap", muse_note_overlap(g, T));
    if (g->tp_world) MUSE_STEP("tp owner mask", ds4_gpu_core_moe_tp_owner_mask_tensor(g->selected, T * K, g->tp_first, g->tp_count));
    MUSE_STEP("muse_ffn_l dump", muse_debug_row("muse_ffn_l", g->l, LAT, T, il));
    if (e->ssd_streaming && weights_streaming_layer_experts_uniform(&e->weights, il) &&
        !g_muse_ssd_prefill_stage_active) {
        ds4_gpu_stream_expert_table table;
        MUSE_STEP("experts streamed in", muse_stream_experts(g, e, lw, il, T, &table));
        if (g->stream_n > 0) {
            MUSE_STEP("expert gate/up rows (streamed)", ds4_gpu_core_moe_mv_mid_streamed_tensor(g->mid, g->l, g->selected, &table,
                g->stream_ids, g->stream_n, lw->ffn_gate_exps->type, T, K, LAT, FF));
            MUSE_STEP("expert down rows (streamed)", ds4_gpu_core_moe_mv_down_streamed_tensor(g->part, g->mid, g->selected, &table,
                g->stream_ids, g->stream_n, lw->ffn_down_exps->type, T, K, FF, LAT));
        }
    } else if (!exact && muse_moe_mm_ok(lw, T, g->tp_world, g->tp_count)) {
        const uint32_t list_cap = T * K;
        const bool sorted_only = !metal_graph_debug_wants("muse_mid", il, 0);
        MUSE_STEP("expert lists", ds4_gpu_core_moe_build_lists_tensor(g->lists, g->counts, g->selected, T, K, NE, list_cap));
        MUSE_STEP("expert gate/up tiles",
                  (sorted_only ? ds4_gpu_core_moe_mm_mid_sorted_tensor : ds4_gpu_core_moe_mm_mid_tensor)(
                      g->mid, g->l, g->lists, g->counts, map, size,
                      lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type,
                      NE, T, K, K, LAT, FF, list_cap));
        MUSE_STEP("expert down tiles", ds4_gpu_core_moe_mm_down_tensor(g->part, g->mid, g->lists, g->counts, map, size,
            lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->type, NE, T, K, K, FF, LAT, list_cap));
    } else if (T >= 2u && T <= 16u &&
               ds4_env_flag("DS4_MUSE_MOE_TILED", true) &&
               ds4_gpu_core_moe_mv_tiled_enabled() &&
               (!exact || (lw->ffn_gate_exps->type == DS4_TENSOR_IQ2_XXS &&
                           lw->ffn_down_exps->type == DS4_TENSOR_IQ2_XXS)) &&
               ds4_gpu_core_moe_mv_tiled_supported(lw->ffn_gate_exps->type, lw->ffn_down_exps->type,
                                                   NE, T, K, LAT, FF) &&
               ds4_gpu_core_moe_mv_tiles_plan_tensor(g->selected, NE, T, K,
                                                     lw->ffn_gate_exps->type, lw->ffn_down_exps->type,
                                                     FF, LAT, g->tp_world ? g->tp_first : 0u,
                                                     g->tp_world ? g->tp_count : NE)) {
        MUSE_STEP("expert gate/up tiled", ds4_gpu_core_moe_mv_mid_tiled_tensor(
            g->mid, g->l, map, size, lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset,
            lw->ffn_gate_exps->type, NE, T, K, LAT, FF, 0.0f, 0, 0, UINT32_MAX));
        MUSE_STEP("expert down tiled", ds4_gpu_core_moe_mv_down_tiled_tensor(
            g->part, g->mid, map, size, lw->ffn_down_exps->abs_offset,
            lw->ffn_down_exps->type, NE, T, K, FF, LAT, 0, UINT32_MAX));
    } else {
        MUSE_STEP("expert gate/up rows", exact && lw->ffn_gate_exps->type == DS4_TENSOR_Q4_K ? muse_mid_each(g, mdl, lw, T)
            : ds4_gpu_core_moe_mv_mid_tensor(g->mid, g->l, g->selected, map, size, lw->ffn_gate_exps->abs_offset,
                                             lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, T, K, LAT, FF, 0, 0, UINT32_MAX));
        MUSE_STEP("expert down rows", ds4_gpu_core_moe_mv_down_tensor(g->part, g->mid, g->selected, map, size,
            lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->type, NE, T, K, FF, LAT, 0, UINT32_MAX));
    }
    MUSE_STEP("muse_mid dump", muse_debug_row("muse_mid", g->mid, K * FF, T, il));
    if (metal_graph_debug_wants("muse_part", il, 0)) {
        MUSE_STEP("moe_part dump", ds4_gpu_end_commands() != 0);
        ds4_gpu_tensor *rows = ds4_gpu_tensor_view(g->part, (uint64_t)(T - 1u) * K * LAT * sizeof(float), (uint64_t)K * LAT * sizeof(float));
        ds4_gpu_tensor *wts = ds4_gpu_tensor_view(g->weights, (uint64_t)(T - 1u) * K * sizeof(float), (uint64_t)K * sizeof(float));
        if (rows) metal_graph_debug_dump_tensor("muse_part", rows, (uint64_t)K * LAT, il, 0);
        if (wts) metal_graph_debug_dump_tensor("muse_part_w", wts, K, il, 0);
        if (rows) ds4_gpu_tensor_free(rows);
        if (wts) ds4_gpu_tensor_free(wts);
        MUSE_STEP("moe_part dump", ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0);
    }
    ds4_gpu_tensor *combined = !g->tp_world ? g->m : muse_tp_partial(g, il, DS4_TP_GATE_FFN, T);
    MUSE_STEP("expert combine",
              w10 ? ds4_gpu_muse_moe_reduce_norm_tensor(combined, g->reduce_scale, g->part, g->weights,
                                                        g->tp_world ? g->selected : NULL, g->tp_world != 0,
                                                        map, size, lw->ffn_post_exp_norm->abs_offset,
                                                        T, K, K, LAT, eps_post)
                  : ds4_gpu_core_moe_reduce_norm_tensor(combined, g->part, g->weights,
                                                        g->tp_world ? g->selected : NULL, g->tp_world != 0,
                                                        map, size, lw->ffn_post_exp_norm->abs_offset,
                                                        T, K, K, LAT, eps_post));
    if (g->tp_world) MUSE_STEP("ffn gate", muse_tp_ffn_gate(g, il, T, g->m, LAT));
muse_ffn_done:
    if (metal_graph_debug_wants("muse_moe_out", il, 0)) {
        MUSE_STEP("moe_out dump", ds4_gpu_end_commands() != 0);
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->m, (uint64_t)(T - 1u) * LAT * sizeof(float), (uint64_t)LAT * sizeof(float));
        if (row) metal_graph_debug_dump_tensor("muse_moe_out", row, LAT, il, 0);
        if (row) ds4_gpu_tensor_free(row);
        MUSE_STEP("moe_out dump", ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0);
    }
    MUSE_STEP("latent up", exact ? muse_rows_dense(g->u, mdl, lw->ffn_latent_up, LAT, E, g->m, T, false)
                                 : ds4_gpu_matmul_quant_tensor(g->u, map, size, lw->ffn_latent_up->abs_offset,
                                                               lw->ffn_latent_up->type, LAT, E, g->m, T));
    MUSE_STEP("ffn steering", exact ? muse_steer_each(g, g->u, il, T, false) : muse_steer(g, g->u, il, T, false));
    if (next)
        MUSE_STEP("ffn residual and the next attention norm",
                  (w10 ? ds4_gpu_muse_rms_norm_residual_norm_tensor : ds4_gpu_core_rms_norm_residual_norm_tensor)(
                      g->x2, g->a, g->h, g->u, map, size, lw->post_ffw_norm->abs_offset,
                      lw->ffn_resid_alpha->abs_offset, lw->ffn_resid_beta->abs_offset,
                      next->attn_norm->abs_offset, E, T, eps_post, eps));
    else
        MUSE_STEP("ffn residual", ds4_gpu_core_rms_norm_residual_tensor(g->x2, g->h, g->u, map, size, lw->post_ffw_norm->abs_offset,
                                                                    lw->ffn_resid_alpha->abs_offset, lw->ffn_resid_beta->abs_offset, E, T, eps_post));
#undef MUSE_STEP
    {
        ds4_gpu_tensor *t = g->x;
        g->x = g->x2;
        g->x2 = t;
    }
    ds4_gpu_tensor_free(kv_view[0]);
    ds4_gpu_tensor_free(kv_view[1]);
    return true;
failed:
    ds4_gpu_tensor_free(kv_view[0]);
    ds4_gpu_tensor_free(kv_view[1]);
    fprintf(stderr, "ds4: Muse Spark layer %u failed at its %s (%u rows at position %u)\n", il, step, T, pos0);
    return false;
}


#define MUSE_VISION_WINDOW_SPARSE 4u

static void muse_family_vision_bind(ds4_engine *e) {
#ifndef DS4_NO_GPU
    const ds4_model *m = &e->vision_model;
    ds4_gpu_core_vit_weights *w = &e->muse_vision_weights;
    memset(w, 0, sizeof(*w));
    w->map = m->map;
    w->size = m->size;
    uint32_t patch = 14, n_out = 0;
    if (!model_get_u32(m, "clip.vision.block_count", &w->n_layer) ||
        !model_get_u32(m, "clip.vision.embedding_length", &w->n_embd) ||
        !model_get_u32(m, "clip.vision.feed_forward_length", &w->n_ff) ||
        !model_get_u32(m, "clip.vision.attention.head_count", &w->n_head) ||
        !model_get_u32(m, "clip.vision.projection_dim", &n_out))
        ds4_die("Muse Spark vision encoder: the file lacks clip.vision.* shape keys");
    (void)model_get_u32(m, "clip.vision.patch_size", &patch);
    w->merge = 2;
    (void)model_get_u32(m, "clip.vision.spatial_merge_size", &w->merge);
    float eps = 1e-5f;
    (void)model_get_f32_compat(m, "clip.vision.attention.layer_norm_epsilon", &eps);
    w->eps = eps;
    w->rope_theta = 10000.0f;
    w->head_dim = w->n_head ? w->n_embd / w->n_head : 0;
    if (w->n_layer == 0 || w->n_layer > DS4_CORE_VIT_MAX_LAYERS || w->head_dim * w->n_head != w->n_embd ||
        w->head_dim != 96u || !w->n_ff || n_out != DS4_N_EMBD ||
        !patch || (uint64_t)patch * patch > UINT32_MAX / 3u ||
        !w->merge || (uint64_t)w->merge * w->merge > UINT32_MAX / w->n_embd) {
        char msg[200];
        snprintf(msg, sizeof(msg), "Muse Spark vision encoder: %u layers of %u heads of %u into %u is not the Perception Encoder",
                 w->n_layer, w->n_head, w->head_dim, n_out);
        ds4_die(msg);
    }
    w->in_patch = 3u * patch * patch;
    w->n_out = n_out;
    const uint32_t E = w->n_embd, ME = E * w->merge * w->merge;
    w->patch_w = ds4_vision_bind_tensor(required_tensor(m, "v.patch_embd.weight"), w->in_patch, E, NULL);
    w->pre_ln_w = ds4_vision_bind_tensor(required_tensor(m, "v.pre_ln.weight"), E, 0, NULL);
    w->pre_ln_b = ds4_vision_bind_tensor(required_tensor(m, "v.pre_ln.bias"), E, 0, NULL);
    w->post_ln_w = ds4_vision_bind_tensor(required_tensor(m, "v.post_ln.weight"), E, 0, NULL);
    w->post_ln_b = ds4_vision_bind_tensor(required_tensor(m, "v.post_ln.bias"), E, 0, NULL);
    const ds4_tensor *mm0 = required_tensor(m, "mm.0.weight"), *mm1 = required_tensor(m, "mm.1.weight");
    const ds4_tensor *mm2 = required_tensor(m, "mm.2.weight");
    if (mm0->ndim != 2 || mm1->ndim != 2 || mm2->ndim != 2 ||
        !mm0->dim[1] || mm0->dim[1] > UINT32_MAX || !mm1->dim[1] || mm1->dim[1] > UINT32_MAX)
        ds4_die("Muse Spark vision encoder: the projector's shapes do not chain");
    w->mm0_out = (uint32_t)mm0->dim[1];
    w->mm1_out = (uint32_t)mm1->dim[1];
    w->mm0_w = ds4_vision_bind_tensor(mm0, ME, w->mm0_out, &w->mm0_type);
    w->mm1_w = ds4_vision_bind_tensor(mm1, w->mm0_out, w->mm1_out, &w->mm1_type);
    w->mm2_w = ds4_vision_bind_tensor(mm2, w->mm1_out, n_out, &w->mm2_type);
    const ds4_tensor *pos = required_tensor(m, "v.position_embd.weight");
    if (pos->dim[1] == 0 || pos->dim[1] > UINT32_MAX / 4u)
        ds4_die("Muse Spark vision encoder: its position table size is out of range");
    const uint32_t side = (uint32_t)sqrt((double)pos->dim[1]);
    const uint32_t positions = side * side;
    tensor_expect_shape(pos, 2, E, positions, 0);
    w->pos_w = ds4_vision_bind_tensor(pos, E, positions, NULL);
    w->pos_side = side;
    for (uint32_t il = 0; il < w->n_layer; il++) {
        ds4_gpu_core_vit_layer *l = &w->layer[il];
        ds4_vision_bind_vit_layer(m, il, l, E, w->n_ff);
        l->global = il + 1u == w->n_layer || ((il + 1u) % MUSE_VISION_WINDOW_SPARSE) == 0u;
    }
    e->vision_kind = DS4_VISION_MUSE;
    fprintf(stderr, "ds4: Muse Spark vision encoder: %u layers, %u heads of %u, patches of %u, %u merged rows of %u a window side\n",
            w->n_layer, w->n_head, w->head_dim, patch, n_out, 32u);
#else
    (void)e;
#endif
}

static int muse_family_vision_encode_image(ds4_engine *e, const ds4_image *image, float **embedding, uint32_t *token_count,
                                           uint32_t *content_w, uint32_t *content_h, uint32_t *grid_w, uint32_t *grid_h,
                                           char *error, size_t error_cap) {
#ifndef DS4_NO_GPU
    const ds4_gpu_core_vit_weights *w = &e->muse_vision_weights;
    const uint32_t side = w->pos_side;
    ds4_image_patches patches = {0};
    const uint32_t patch = (uint32_t)sqrt((double)(w->in_patch / 3u));
    if (!ds4_image_preprocess_muse(&patches, image, patch, w->merge, side * side * 4u, error, error_cap)) return 0;
    const uint32_t rows = patches.patch_count, gh = patches.grid_height, gw = patches.grid_width;
    int32_t *perm = malloc((size_t)rows * sizeof(int32_t)), *inv = malloc((size_t)rows * sizeof(int32_t));
    int32_t *pos_wh = malloc((size_t)rows * 2u * sizeof(int32_t));
    uint32_t *seg_end = malloc((size_t)rows * sizeof(uint32_t));
    float *pos = malloc((size_t)rows * w->n_embd * sizeof(float));
    float *emb = malloc((size_t)patches.image_token_count * w->n_out * sizeof(float));
    int ok = perm && inv && pos_wh && seg_end && pos && emb;
    if (ok) {
        uint32_t n_seg = 0;
        ds4_gpu_core_vit_window_order(gh, gw, side, perm, inv, pos_wh, seg_end, &n_seg);
        ds4_gpu_core_vit_pos_embed((const float *)((const char *)w->map + w->pos_w), side, w->n_embd, gh, gw, pos);
        ok = ds4_gpu_core_vit_encode(w, patches.patches, rows, gh, gw, pos, perm, inv, pos_wh, seg_end, n_seg, emb);
    }
    free(perm); free(inv); free(pos_wh); free(seg_end); free(pos);
    if (!ok) {
        free(emb);
        ds4_image_patches_free(&patches);
        if (error && error_cap) snprintf(error, error_cap, "Muse Spark vision inference failed");
        return 0;
    }
    {
        const char *dump = getenv("DS4_MUSE_VISION_DUMP");
        FILE *f = dump && dump[0] ? fopen(dump, "wb") : NULL;
        if (f) {
            const int32_t hdr[2] = { (int32_t)patches.image_token_count, (int32_t)w->n_out };
            fwrite(hdr, sizeof hdr, 1, f);
            fwrite(emb, sizeof(float), (size_t)patches.image_token_count * w->n_out, f);
            fclose(f);
        }
    }
    *embedding = emb;
    *token_count = patches.image_token_count;
    *content_w = patches.content_width;
    *content_h = patches.content_height;
    *grid_w = gw / w->merge;
    *grid_h = gh / w->merge;
    ds4_image_patches_free(&patches);
    return 1;
#else
    (void)e; (void)image; (void)embedding; (void)token_count; (void)content_w; (void)content_h; (void)grid_w; (void)grid_h;
    if (error && error_cap) snprintf(error, error_cap, "this build has no GPU vision backend");
    return 0;
#endif
}

static bool muse_head(struct ds4_muse_graph *g, ds4_engine *e, const ds4_gpu_tensor *row, float *logits) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    if (!w->output || !w->output_norm) {
        fprintf(stderr, "ds4: Muse Spark's head is not bound on this slice\n");
        return false;
    }
    const bool slice = g->tp_vocab_slice && g->tp_vocab_nv != 0;
    const uint32_t v0 = slice ? g->tp_vocab_v0 : 0u, nv = slice ? g->tp_vocab_nv : V;
    const uint64_t out_row = w->output->bytes / V;
    ds4_gpu_tensor *rows = slice ? ds4_gpu_tensor_view(g->logits, (uint64_t)v0 * sizeof(float), (uint64_t)nv * sizeof(float)) : g->logits;
    bool ok = rows && (ds4_gpu_commands_active() != 0 || ds4_gpu_begin_commands() != 0);
    if (ok) ok = ds4_gpu_rms_norm_weight_rows_tensor(g->xn, row, mdl->map, mdl->size, w->output_norm->abs_offset, E, 1, DS4_RMS_EPS) &&
                 ds4_gpu_matmul_quant_tensor(rows, mdl->map, mdl->size, w->output->abs_offset + (uint64_t)v0 * out_row, w->output->type, E, nv, g->xn, 1) &&
                 ds4_gpu_muse_logit_softcap_tensor(rows, nv, g_ds4_shape.logit_scale, g_ds4_shape.logit_softcap);
    if (slice && rows) ds4_gpu_tensor_free(rows);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else (void)ds4_gpu_synchronize();
    if (ok) ok = ds4_gpu_tensor_read(g->logits, (uint64_t)v0 * sizeof(float), logits + v0, (uint64_t)nv * sizeof(float)) != 0;
    if (!ok) {
        fprintf(stderr, "ds4: Muse Spark's head failed\n");
        return false;
    }
    return true;
}

static bool muse_head_rows(struct ds4_muse_graph *g, ds4_engine *e, uint32_t T, float *logits, bool submit_layers) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    if (!w->output || !w->output_norm || !g->win_xn || !g->win_logits ||
        T == 0u || T > g->win_rows || (g->tp_vocab_slice && g->tp_vocab_nv != 0)) {
        if (submit_layers) (void)ds4_gpu_synchronize();
        return false;
    }
    bool ok = submit_layers ? ds4_gpu_flush_commands() != 0
                            : ds4_gpu_commands_active() != 0 || ds4_gpu_begin_commands() != 0;
    if (ok) ok = ds4_gpu_rms_norm_weight_rows_tensor(g->win_xn, g->x, mdl->map, mdl->size,
                                                     w->output_norm->abs_offset, E, T, DS4_RMS_EPS) &&
                 muse_rows_dense(g->win_logits, mdl, w->output, E, V, g->win_xn, T, false) &&
                 ds4_gpu_muse_logit_softcap_tensor(g->win_logits, (uint64_t)V * T,
                                                   g_ds4_shape.logit_scale, g_ds4_shape.logit_softcap);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else if (!submit_layers || ds4_gpu_commands_active()) (void)ds4_gpu_synchronize();
    if (ok) ok = ds4_gpu_tensor_read(g->win_logits, 0, logits, (uint64_t)V * T * sizeof(float)) != 0;
    if (!ok) fprintf(stderr, "ds4: Muse Spark's head over %u rows failed\n", T);
    return ok;
}

static bool muse_head_rows_argmax_encode(struct ds4_muse_graph *g, ds4_engine *e, uint32_t T,
                                         ds4_gpu_tensor *arg_out) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    return w->output && w->output_norm && g->win_xn && g->win_logits && arg_out &&
           T > 0u && T <= g->win_rows && ds4_gpu_tensor_bytes(arg_out) >= (uint64_t)T * sizeof(int32_t) &&
           !(g->tp_vocab_slice && g->tp_vocab_nv != 0) &&
           ds4_gpu_rms_norm_weight_rows_tensor(g->win_xn, g->x, mdl->map, mdl->size,
                                               w->output_norm->abs_offset, E, T, DS4_RMS_EPS) &&
           muse_rows_dense(g->win_logits, mdl, w->output, E, V, g->win_xn, T, false) &&
           ds4_gpu_muse_logit_softcap_tensor(g->win_logits, (uint64_t)V * T,
                                             g_ds4_shape.logit_scale, g_ds4_shape.logit_softcap) &&
           ds4_gpu_rows_argmax_tensor(arg_out, g->win_logits, V, T) != 0;
}

static bool muse_head_rows_argmax(struct ds4_muse_graph *g, ds4_engine *e, uint32_t T, int32_t *argmax,
                                  bool submit_layers) {
    const ds4_weights *w = &e->weights;
    if (!w->output || !w->output_norm || !g->win_xn || !g->win_logits || !g->tokens ||
        T == 0u || T > g->win_rows || ds4_gpu_tensor_bytes(g->tokens) < (uint64_t)T * sizeof(int32_t) ||
        (g->tp_vocab_slice && g->tp_vocab_nv != 0)) {
        if (submit_layers) (void)ds4_gpu_synchronize();
        return false;
    }
    ds4_gpu_tensor *arg_view = ds4_gpu_tensor_view(g->tokens, 0, (uint64_t)T * sizeof(int32_t));
    if (!arg_view) {
        if (submit_layers) (void)ds4_gpu_synchronize();
        return false;
    }
    bool ok = submit_layers ? ds4_gpu_flush_commands() != 0
                            : ds4_gpu_commands_active() != 0 || ds4_gpu_begin_commands() != 0;
    if (ok) ok = muse_head_rows_argmax_encode(g, e, T, arg_view);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else if (!submit_layers || ds4_gpu_commands_active()) (void)ds4_gpu_synchronize();
    if (ok) ok = ds4_gpu_tensor_read(arg_view, 0, argmax, (uint64_t)T * sizeof(int32_t)) != 0;
    ds4_gpu_tensor_free(arg_view);
    if (!ok) fprintf(stderr, "ds4: Muse Spark's verify head argmax over %u rows failed\n", T);
    return ok;
}

static bool muse_keep_flush_in_cb(struct ds4_muse_graph *g) {
    if (!g || !g->df_keep_pending) return true;
    const uint32_t pos = g->df_keep_pos, rows = g->df_keep_rows;
    g->df_keep_pending = false;
    g->df_keep_pos = g->df_keep_rows = 0;
    return !g->df.dw || ds4_dflash_draft_commit(&g->df, pos, 0, rows);
}

static bool muse_keep_flush_sync(struct ds4_muse_graph *g) {
    if (!g || !g->df_keep_pending) return true;
    if (!g->df.dw) {
        g->df_keep_pending = false;
        g->df_keep_pos = g->df_keep_rows = 0;
        return true;
    }
    const bool active = ds4_gpu_commands_active() != 0;
    bool ok = (active || ds4_gpu_begin_commands() != 0) && muse_keep_flush_in_cb(g);
    if (ok && !active) ok = ds4_gpu_end_commands() != 0;
    else if (!ok) (void)ds4_gpu_synchronize();
    return ok;
}

static bool muse_debug_layer_out(struct ds4_muse_graph *g, uint32_t il, uint32_t T, uint32_t pos0) {
    const char *prefix = metal_graph_debug_prefix_for("ffn_out", il, 0);
    if (!prefix) return true;
    if (ds4_gpu_end_commands() == 0) return false;
    const uint64_t E = DS4_N_EMBD;
    if (metal_graph_debug_hash_mode()) {
        const uint64_t n = (uint64_t)T * E;
        float *all = xmalloc((size_t)n * sizeof(float));
        const bool read = ds4_gpu_tensor_read(g->x, 0, all, n * sizeof(float)) != 0;
        if (read) metal_graph_debug_hash_line(prefix, "ffn_out", all, n, T, il, pos0);
        free(all);
        if (!read) return false;
    } else {
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->x, (uint64_t)(T - 1u) * E * sizeof(float), E * sizeof(float));
        if (row) metal_graph_debug_dump_tensor("ffn_out", row, E, il, 0);
        if (row) ds4_gpu_tensor_free(row);
    }
    return ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0;
}

static void muse_gate_prefetch_plans(const struct ds4_muse_graph *g, const ds4_engine *e, uint32_t il, bool head) {
#ifndef __APPLE__
    (void)g; (void)e; (void)il; (void)head;
    return;
#else
    if (g->tp_world <= 1u || e->ssd_streaming || !ds4_gpu_tp_gate_prefetch_on()) return;
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    if (g->tp_attn) {
        ds4_gate_prefetch attn = {0};
        if (!ds4_gpu_narrow_has(mdl->map, lw->ffn_gate_inp->abs_offset))
            ds4_gate_prefetch_tensor(&attn, lw->ffn_gate_inp);
        ds4_gate_prefetch_tensor(&attn, lw->ffn_latent_down);
        ds4_gate_prefetch_set(&attn, DS4_TP_GATE_ATTN, mdl, "Muse Spark", false);
    }
    ds4_gate_prefetch ffn = {0};
    ds4_gate_prefetch_tensor(&ffn, lw->ffn_latent_up);
    if (il < g->layer_end) {
        const ds4_layer_weights *next = &e->weights.layer[il + 1u];
        const uint64_t D = DS4_N_HEAD_DIM, q_per_kv = DS4_N_HEAD / DS4_N_HEAD_KV;
        const uint64_t kv0 = g->tp_attn ? g->tp_kv0 : 0u, nkv = g->tp_attn ? g->tp_nkv : DS4_N_HEAD_KV;
        ds4_gate_prefetch_rows(&ffn, next->attn_q, kv0 * q_per_kv * D, nkv * q_per_kv * D);
        ds4_gate_prefetch_rows(&ffn, next->attn_k, kv0 * D, nkv * D);
        ds4_gate_prefetch_rows(&ffn, next->attn_v, kv0 * D, nkv * D);
        ds4_gate_prefetch_rows(&ffn, next->attn_gate, kv0 * q_per_kv * D, nkv * q_per_kv * D);
    } else if (head && e->weights.output) {
        const bool slice = g->tp_vocab_slice && g->tp_vocab_nv != 0;
        ds4_gate_prefetch_rows(&ffn, e->weights.output, slice ? g->tp_vocab_v0 : 0u,
                               slice ? g->tp_vocab_nv : DS4_N_VOCAB);
    }
    ds4_gate_prefetch_set(&ffn, DS4_TP_GATE_FFN, mdl, "Muse Spark", false);
#endif
}

static bool muse_dflash_skips_target(const struct ds4_muse_graph *g, uint32_t first) {
    for (uint32_t t = 0; g->df.dw && t < g->df.dw->n_target; t++)
        if (g->df.dw->target_layers[t] >= g->layer_start && g->df.dw->target_layers[t] < first) return true;
    return false;
}

typedef struct {
    uint32_t flush, row;
    bool defer;
} muse_ring_plan;

static muse_ring_plan muse_ring_plan_for(uint32_t behind, uint32_t cap, bool lazy, uint32_t T, uint32_t row0) {
    const bool defer = lazy && T <= cap;
    const bool fits = defer && behind <= cap - T;
    return (muse_ring_plan){ .flush = fits ? 0u : behind, .row = fits ? behind : row0, .defer = defer };
}

static bool muse_ring_catch_up(struct ds4_muse_graph *g) {
    const uint32_t rows = g->df_behind;
    g->df_behind = 0;
    return rows == 0u || ds4_dflash_draft_commit(&g->df, g->pos - rows, 0, rows);
}

static bool muse_forward_ex(struct ds4_muse_graph *g, ds4_engine *e, const int *tokens, uint32_t T, uint32_t first,
                            const float *input_hc, float *output_hc, float *logits, float *submit_verify_logits,
                            int32_t *verify_argmax) {
    const ds4_model *mdl = &e->model;
    const uint32_t E = DS4_N_EMBD;
    if (T == 0 || T > g->prefill_cap || g->pos > g->ctx || T > g->ctx - g->pos) {
        fprintf(stderr, "ds4: Muse Spark cannot take %u rows at position %u in a context of %u\n", T, g->pos, g->ctx);
        return false;
    }
    const bool rows = muse_rows_take(g, e, T, input_hc, output_hc);
    const bool w10 = muse_w10_enabled();
    const uint32_t me = g->tp_rank, O0 = rows ? g->rows.row0[me] : 0u, Tl = rows ? g->rows.rows[me] : T;
    if (input_hc) {
        if (g->held_encode) return false;
        if (!ds4_gpu_tensor_write(g->x, 0, input_hc, (uint64_t)T * E * sizeof(float))) return false;
    } else {
        if (!e->weights.token_embd) {
            fprintf(stderr, "ds4: Muse Spark's embedding is not bound on this slice\n");
            return false;
        }
        if (g->held_encode) {
            if (!g->held_tokens || !g->held_argmax ||
                ds4_gpu_tensor_bytes(g->held_tokens) < (uint64_t)Tl * sizeof(int32_t) ||
                ds4_gpu_tensor_bytes(g->held_argmax) < (uint64_t)Tl * sizeof(int32_t))
                return false;
        } else {
            int32_t *ids = malloc((size_t)Tl * sizeof(int32_t));
            if (!ids) return false;
            for (uint32_t t = 0; t < Tl; t++) ids[t] = tokens[O0 + t];
            const bool written = ds4_gpu_tensor_write(g->tokens, 0, ids, (uint64_t)Tl * sizeof(int32_t));
            free(ids);
            if (!written) return false;
        }
    }
    const bool commits = g->df.dw && g->tp_rank == 0u && !g->df_verify && !g->df.defer_commit &&
                         g->layer_start == 0u && !muse_dflash_skips_target(g, first);
    const muse_ring_plan ring = muse_ring_plan_for(g->df_behind, g->df.feat_cap,
                                                   commits && g->df_lazy && T == 1u && !rows && !g->df_keep_pending, T, O0);
    bool ok = g->held_encode ? ds4_gpu_commands_active() != 0 : ds4_gpu_begin_commands() != 0;
    if (ok && g->df_keep_pending) ok = muse_keep_flush_in_cb(g);
    if (ok && ring.flush) ok = muse_ring_catch_up(g);
    if (ok && rows && g->full_pos < g->pos) ok = muse_rows_fill(g);
    if (ok && !input_hc) {
        ds4_gpu_tensor *tok_src = g->held_encode ? g->held_tokens : g->tokens;
        ok = ds4_gpu_embed_tokens_quant_tensor(g->a, tok_src, mdl->map, mdl->size, e->weights.token_embd->abs_offset,
                                               e->weights.token_embd->type, DS4_N_VOCAB, Tl, E) &&
             ds4_gpu_rms_norm_plain_rows_tensor(g->x, g->a, E, Tl, DS4_RMS_EPS);
        if (!ok) fprintf(stderr, "ds4: Muse Spark's embedding failed\n");
        if (ok && !rows) ok = ds4_vision_place_rows(g->vis_spans, g->vis_span_count, g->pos, T, E, true, g->x, "Muse Spark");
    }
    const uint32_t pos0 = g->pos + O0;
    const bool wanted = ok && muse_tp_window_wanted(g, rows, Tl);
    const bool window = wanted && muse_tp_window_begin(g, Tl, first);
    if (wanted && !window) ok = false;
    g_muse_ssd_prefill_stage_active = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    int muse_ssd_prefill_stage __attribute__((cleanup(muse_ssd_prefill_stage_cleanup))) = 0;
    uint32_t muse_prefetched = UINT32_MAX;
    const bool muse_prefill_exact = !rows && Tl > 1u && Tl <= ds4_gpu_verify_rows_exact();
    bool muse_stage_on = e->ssd_streaming && g->tp_world < 2u && !rows && !muse_prefill_exact &&
        e->ssd_streaming_prefill_headroom_bytes != 0 && ds4_gpu_ssd_prefill_prefetch_enabled() &&
        getenv("DS4_SSD_PREFILL_FORCE_FAIL") == NULL;
#endif
    for (uint32_t il = first; ok && il <= g->layer_end; il++) {
        const ds4_layer_weights *next = il < g->layer_end ? &e->weights.layer[il + 1u] : NULL;
        if (Tl == 1u && !rows) muse_gate_prefetch_plans(g, e, il, logits != NULL);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        bool muse_staged_here = false;
        if (muse_stage_on && muse_ssd_prefill_stage_eligible(e, g, &e->weights.layer[il], il, Tl, rows, muse_prefill_exact)) {
            if (muse_prefetched != il) {
                if (muse_ssd_prefill_stage_submit(e, &e->weights.layer[il], il)) {
                    muse_prefetched = il;
                } else {
                    ds4_gpu_ssd_prefill_stage_release();
                    muse_stage_on = false;
                }
            }
            if (muse_stage_on && muse_prefetched == il) {
                ds4_gpu_ssd_prefill_stage stage;
                if (ds4_gpu_ssd_prefill_stage_wait(il) && ds4_gpu_ssd_prefill_stage_get(il, &stage)) {
                    g_muse_ssd_prefill_stage_active = true;
                    muse_ssd_prefill_stage = 1;
                    muse_staged_here = true;
                } else {
                    ds4_gpu_ssd_prefill_stage_release();
                    muse_stage_on = false;
                }
            }
            muse_prefetched = UINT32_MAX;
            if (!muse_staged_here) g_muse_ssd_prefill_stage_active = false;
            if (muse_stage_on && muse_staged_here && il < g->layer_end &&
                muse_ssd_prefill_stage_overlap_on() &&
                muse_ssd_prefill_stage_eligible(e, g, &e->weights.layer[il + 1u], il + 1u, Tl, rows, muse_prefill_exact) &&
                muse_ssd_prefill_stage_submit(e, &e->weights.layer[il + 1u], il + 1u)) {
                muse_prefetched = il + 1u;
            }
        } else {
            muse_prefetched = UINT32_MAX;
            g_muse_ssd_prefill_stage_active = false;
        }
#else
        const bool muse_staged_here = false;
#endif
        ok = ok && muse_layer(g, e, il, Tl, il != first, next);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        if (ok && muse_staged_here) {
            ok = muse_ssd_prefill_stage_seed(g, e, &e->weights.layer[il], il, Tl) &&
                 ds4_gpu_wait_committed() && glm_graph_begin_commands_if_needed();
        }
#endif
        if (ok) ok = muse_debug_layer_out(g, il, Tl, pos0);
        if (ok && g->df.dw && (rows || g->tp_rank == 0u))
            ok = ds4_dflash_draft_capture(&g->df, il, g->x, 1u, ring.row + g->df.capture_row, Tl);
        if (ok && !g->held_encode && Tl <= 8u &&
            (w10 ? (il == first + 1u) : (il == first + 1u || il == first + 5u)) &&
            il < g->layer_end && !window &&
            !e->ssd_streaming && !muse_staged_here && ds4_gpu_commands_active())
            ok = ds4_gpu_commit_point() != 0;
    }
    if (ok && g->df.dw && rows)
        ok = ds4_rows_gather(g->layer_end, g->tp_world, me, 0u, g->rows.row0, g->rows.rows, g->df.feat,
                             (uint64_t)g->df.feat_width * sizeof(float));
    if (ok && commits && ring.defer) g->df_behind += T;
    else if (ok && commits) ok = ds4_dflash_draft_commit(&g->df, g->pos, 0, T);
    if (ok && rows && logits) ok = muse_rows_last_row(g, Tl);
    g->rows.on = false;
    if (g->held_encode) {
        if (ok) ok = muse_head_rows_argmax_encode(g, e, T, g->held_argmax);
        if (!ok) return false;
        if (!g->tp_attn && g->full_pos == g->pos) g->full_pos = g->pos + T;
        g->pos += T;
        return true;
    }
    if (ok && (output_hc || (!logits && !submit_verify_logits && !verify_argmax) || window)) ok = ds4_gpu_end_commands() != 0;
    if (!ok) (void)ds4_gpu_synchronize();
    if (window && !muse_tp_window_end()) ok = false;
    if (!ok) return false;
    if (output_hc && !ds4_gpu_tensor_read(g->x, 0, output_hc, (uint64_t)T * E * sizeof(float))) return false;
    if (submit_verify_logits &&
        !muse_head_rows(g, e, T, submit_verify_logits, !output_hc && !window)) return false;
    if (verify_argmax &&
        !muse_head_rows_argmax(g, e, T, verify_argmax, w10 ? false : (!output_hc && !window))) return false;
    if (logits) {
        const uint32_t last = rows ? (me + 1u == g->tp_world ? Tl - 1u : 0u) : T - 1u;
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->x, (uint64_t)last * E * sizeof(float), (uint64_t)E * sizeof(float));
        ok = row && muse_head(g, e, row, logits);
        if (row) ds4_gpu_tensor_free(row);
        if (!ok) return false;
    }
    if (rows || (!g->tp_attn && g->full_pos == g->pos)) g->full_pos = g->pos + T;
    g->pos += T;
    return true;
}

static bool muse_forward(struct ds4_muse_graph *g, ds4_engine *e, const int *tokens, uint32_t T, uint32_t first,
                         const float *input_hc, float *output_hc, float *logits, float *submit_verify_logits) {
    return muse_forward_ex(g, e, tokens, T, first, input_hc, output_hc, logits, submit_verify_logits, NULL);
}

static bool muse_safe_memory_budget(uint64_t *budget_out, const char **source_out) {
    const uint64_t host = glm_graph_host_memory_bytes();
    const uint64_t recommended = ds4_gpu_recommended_working_set_size();
    const uint64_t wired = glm_graph_wired_limit_bytes();
    if (!host || (!wired && !recommended)) {
        fprintf(stderr, "ds4: cannot determine a safe Muse Spark memory budget\n");
        return false;
    }
    uint64_t budget = host / 8u * 7u;
    const char *source = "7/8 of RAM";
    if (budget > recommended && recommended) { budget = recommended; source = "Metal's recommended working set"; }
    if (wired) { budget = wired < host ? wired : host; source = "iogpu.wired_limit_mb"; }
    *budget_out = budget;
    *source_out = source;
    return true;
}

static bool muse_streaming_has_nonuniform(const ds4_weights *w, uint32_t ls, uint32_t le) {
    if (!w || ls > le) return false;
    for (uint32_t il = ls; il <= le && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) continue;
        if (!weights_streaming_layer_experts_uniform(w, il)) return true;
    }
    return false;
}

static bool muse_streaming_runtime_spans(const ds4_engine *e, uint32_t ls, ds4_model_map_span_vec *spans) {
    const bool load_slice = (e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) ||
        e->weights.bound_layer_start != 0 || e->weights.bound_layer_end + 1u < DS4_N_LAYER;
    const bool map_token = !load_slice || ls == 0 || e->weights.map_token_embd;
    const bool map_output = !load_slice || e->distributed.layers.has_output || weights_have_output_head(&e->weights);
    return weights_model_map_decode_runtime_spans(&e->weights, map_token, map_output, spans);
}

static bool muse_streaming_install_runtime_spans(const ds4_engine *e, uint32_t ls, uint32_t le) {
    if (!e->ssd_streaming || g_muse_sessions > 0 || !e->model.map || !e->model.size ||
        !muse_streaming_has_nonuniform(&e->weights, ls, le))
        return true;
    ds4_model_map_span_vec spans;
    if (!muse_streaming_runtime_spans(e, ls, &spans)) {
        fprintf(stderr, "ds4: Muse Spark could not build resident spans for mixed-precision layers\n");
        return false;
    }
    uint64_t *offsets = malloc((size_t)spans.len * sizeof(offsets[0]));
    uint64_t *sizes = malloc((size_t)spans.len * sizeof(sizes[0]));
    if (!offsets || !sizes) {
        free(offsets);
        free(sizes);
        free(spans.v);
        return false;
    }
    for (uint32_t i = 0; i < spans.len; i++) {
        offsets[i] = spans.v[i].off;
        sizes[i] = spans.v[i].end - spans.v[i].off;
    }
    const bool ok = ds4_gpu_set_model_map_spans(e->model.map, e->model.size, offsets, sizes,
                                                spans.len, spans.max_tensor_bytes) != 0;
    free(offsets);
    free(sizes);
    free(spans.v);
    if (!ok) fprintf(stderr, "ds4: Muse Spark could not map resident spans for mixed-precision layers\n");
    return ok;
}

static bool muse_memory_admit(ds4_engine *e, uint64_t graph_bytes) {
    const uint64_t gib = UINT64_C(1073741824);
    uint64_t budget = 0;
    const char *source = NULL;
    if (!muse_safe_memory_budget(&budget, &source)) return false;
    uint64_t weights = g_tp_shard_model_bytes ? g_tp_shard_model_bytes : e->model.size;
    if (e->ssd_drafter_budget_bytes) {
        weights = e->ssd_drafter_static_bytes + e->ssd_drafter_weight_bytes +
            e->ssd_streaming_cache_bytes + e->ssd_streaming_prefill_headroom_bytes;
    } else if (e->ssd_streaming) {
        uint64_t exps = 0, one = 0;
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            const ds4_layer_weights *l = &e->weights.layer[il];
            if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps ||
                !weights_streaming_layer_experts_uniform(&e->weights, il)) continue;
            const uint64_t b = l->ffn_gate_exps->bytes + l->ffn_up_exps->bytes + l->ffn_down_exps->bytes;
            exps += b;
            if (!one) one = b / DS4_N_EXPERT;
        }
        const uint64_t cache = e->ssd_streaming_cache_bytes ? e->ssd_streaming_cache_bytes
                             : (uint64_t)e->ssd_streaming_cache_experts * one;
        weights = (e->model.size > exps ? e->model.size - exps : 0u) + cache +
            e->ssd_streaming_prefill_headroom_bytes;
    }
    const bool stage = e->distributed.role != DS4_DISTRIBUTED_NONE ||
        e->weights.bound_layer_start != 0 || e->weights.bound_layer_end + 1u != DS4_N_LAYER;
    if (stage && !e->ssd_drafter_budget_bytes) {
        ds4_model_map_span_vec spans;
        if (weights_model_map_spans(&e->weights, e->weights.bound_layer_start, e->weights.bound_layer_end,
                                    weights_have_output_head(&e->weights), &spans)) {
            weights = model_map_span_vec_total_bytes(&spans);
            free(spans.v);
        }
    }
    const uint64_t held = ds4_add_sat_u64(g_muse_session_bytes, g_muse_shared_bytes);
    const uint64_t need = ds4_add_sat_u64(weights, ds4_add_sat_u64(held, ds4_add_sat_u64(graph_bytes, 2u * gib)));
    if (need >= budget) {
        char open[96] = "";
        if (g_muse_sessions)
            snprintf(open, sizeof(open), ", %.2f for the %u session%s already open", ds4_bytes_to_gib(held),
                     g_muse_sessions, g_muse_sessions == 1u ? "" : "s");
        fprintf(stderr, "ds4: Muse Spark needs %.2f GiB (%.2f of weights%s, %.2f of this session's caches and scratch%s, "
                        "2.00 kept free); the safe budget is %.2f GiB (%s). Use a smaller context%s.\n",
                ds4_bytes_to_gib(need), ds4_bytes_to_gib(weights),
                g_tp_shard_model_bytes ? " on this rank" : stage ? " on this stage" : "",
                ds4_bytes_to_gib(graph_bytes), open, ds4_bytes_to_gib(budget), source,
                g_muse_sessions ? " or fewer sessions" : "");
        return false;
    }
    return true;
}

static void muse_workspace_free(void *workspace) {
    muse_graph_free(workspace);
    g_muse_shared_bytes = 0;
}

static bool muse_engine_shares_workspace(const ds4_engine *e) {
    return ds4_engine_session_workspace_allowed(e);
}

static uint64_t muse_streamed_workspace(const ds4_engine *e, int ctx, bool *borrow) {
    const struct ds4_muse_graph *held = e ? e->session_workspace : NULL;
    *borrow = muse_engine_shares_workspace(e) && held &&
        held->prefill_cap >= muse_prefill_cap((uint32_t)ctx);
    return *borrow || (e && e->session_workspace_users) ? g_muse_shared_bytes : 0;
}

static uint64_t muse_streamed_private_bytes(const ds4_engine *e, uint32_t cap) {
    const uint64_t E = DS4_N_EMBD, L = DS4_N_MOE_LATENT;
    const uint64_t row = L * sizeof(int64_t) > E * sizeof(float) ? L * sizeof(int64_t) : E * sizeof(float);
    const uint64_t world = e->tp.active ? ds4_tp_world(e->tp.ctx) : g_muse_tp_plan_world;
    uint64_t bytes = (uint64_t)2u * DS4_N_VOCAB * sizeof(float) +
         ((uint64_t)cap * DS4_N_EXPERT_USED + DS4_N_EXPERT) * sizeof(int32_t);
    if (world > 1u) bytes += (world + 1u) * row * cap;
    if (e->directional_steering_file) bytes += (uint64_t)DS4_N_LAYER * E * sizeof(float);
    const uint64_t slots = (uint64_t)cap * DS4_N_EXPERT_USED;
    const uint64_t xs_rows = slots + 64u * (uint64_t)DS4_N_EXPERT;
    bytes += (uint64_t)cap * DS4_N_MOE_LATENT * sizeof(uint16_t) +
             slots * DS4_N_FF_EXP * sizeof(uint16_t) +
             xs_rows * DS4_N_MOE_LATENT * sizeof(uint16_t) +
             xs_rows * DS4_N_FF_EXP * sizeof(uint16_t) +
             8192u + (uint64_t)DS4_N_EXPERT * sizeof(uint32_t);
    return bytes;
}

static bool muse_engine_dflash_on(const ds4_engine *e) {
    return e && e->dflash && e->support_kind == DS4_SUPPORT_DFLASH && e->dflash_weights.ready &&
           e->backend == DS4_BACKEND_METAL;
}

static bool muse_engine_dflash_fits(const ds4_engine *e) {
    const uint32_t width = e->dflash_weights.n_embd;
    const bool dense = e->ssd_streaming || muse_dense_rows_exact_ok(&e->model);
    if (width == DS4_N_EMBD && dense) return true;
    static bool said;
    if (!said) {
        said = true;
        if (width != DS4_N_EMBD)
            fprintf(stderr, "ds4: DFlash: Muse Spark decodes without the drafter: its width %u is not the target "
                            "embedding's %u\n", width, (unsigned)DS4_N_EMBD);
        else
            fprintf(stderr, "ds4: DFlash: Muse Spark decodes without the drafter: a dense weight of the file is "
                            "neither Q8_0 nor Q6_K on whole 256-blocks, which the exact verify rows take\n");
    }
    return false;
}

static bool muse_streaming_drafter_weights_here(const ds4_engine *e) {
    return !e->tp.planned_worker && e->distributed.role != DS4_DISTRIBUTED_WORKER;
}

static bool muse_engine_attaches(const ds4_engine *e) {
    if (!muse_engine_dflash_on(e) || !muse_engine_dflash_fits(e)) return false;
    if (e->ssd_streaming) return !e->tp.planned_worker;
    if (e->distributed.role != DS4_DISTRIBUTED_NONE) return e->distributed.layers.set;
    return !e->tp.active || e->tp.rank == 0 || g_muse_tp_rows;
}

static bool muse_engine_drafts(const ds4_engine *e) {
    return muse_engine_attaches(e) && e->distributed.role != DS4_DISTRIBUTED_WORKER &&
           (!e->tp.active || e->tp.rank == 0);
}

static uint64_t muse_drafter_session_bytes(const ds4_engine *e, uint32_t cap) {
    if (!muse_engine_attaches(e)) return 0;
    if (e->ssd_streaming && !muse_streaming_drafter_weights_here(e))
        return ds4_dflash_capture_slice_bytes(&e->dflash_weights, cap, e->weights.bound_layer_start,
                                               e->weights.bound_layer_end);
    return muse_draft_bytes(&e->dflash_weights, cap, e->ssd_streaming);
}

static pthread_mutex_t muse_draft_init_lock = PTHREAD_MUTEX_INITIALIZER;

static const ds4_draft_head *muse_draft_head_sub(ds4_engine *e) {
    const char *env = getenv("DS4_MUSE_DFLASH_DRAFT_HEAD_Q4");
    if (!env || strcmp(env, "1") != 0) return NULL;
    if (!e || !e->model.map || !e->weights.output || e->ssd_streaming) return NULL;
    if (!atomic_load_explicit(&e->muse_draft_head_ready, memory_order_acquire)) {
        pthread_mutex_lock(&muse_draft_init_lock);
        if (!atomic_load_explicit(&e->muse_draft_head_ready, memory_order_relaxed)) {
            (void)ds4_draft_head_load(&e->muse_draft_head, &e->model, e->weights.output,
                                      &e->vocab, NULL, "Muse Spark DFlash", NULL);
            atomic_store_explicit(&e->muse_draft_head_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&muse_draft_init_lock);
    }
    return e->muse_draft_head.rows ? &e->muse_draft_head : NULL;
}

static bool muse_dflash_attach(struct ds4_muse_graph *g, ds4_engine *e) {
    const ds4_dflash_weights *dw = &e->dflash_weights;
    const uint32_t rows = muse_win_rows(g->prefill_cap);
    if (e->ssd_streaming && !muse_streaming_drafter_weights_here(e)) {
        const bool ok = ds4_dflash_capture_attach(&g->df, dw, g->prefill_cap, g->layer_start, g->layer_end);
        if (ok) g->allocation_bytes += (uint64_t)g->df.feat_cap * g->df.feat_width * sizeof(float);
        return ok;
    }
    const char *failed = "draft selector or verify rows";
    uint64_t failed_bytes = (uint64_t)dw->block_size * dw->sel_rank * sizeof(float);
    bool ok = (g->df_sel = malloc(failed_bytes)) != NULL;
    if (ok && !e->ssd_streaming) {
        failed_bytes += (uint64_t)rows *
                        (((uint64_t)DS4_N_EMBD + 2u * DS4_N_VOCAB) * sizeof(float) + 2u * sizeof(int32_t));
        ok = rows >= 2u &&
             (g->win_xn = ds4_gpu_tensor_alloc((uint64_t)rows * DS4_N_EMBD * sizeof(float))) &&
             (g->win_logits = ds4_gpu_tensor_alloc((uint64_t)rows * DS4_N_VOCAB * sizeof(float))) &&
             (g->held_tokens = ds4_gpu_tensor_alloc((uint64_t)rows * sizeof(int32_t))) &&
             (g->held_argmax = ds4_gpu_tensor_alloc((uint64_t)rows * sizeof(int32_t))) &&
             (g->win_host = calloc((size_t)rows * DS4_N_VOCAB, sizeof(g->win_host[0])));
    }
    if (ok) ok = ds4_dflash_draft_attach(&g->df, dw, &e->mtp_model, g->prefill_cap, g->layer_start, g->layer_end,
                                         &failed, &failed_bytes);
    if (!ok) {
        fprintf(stderr, "ds4: DFlash: this Muse Spark session decodes without the drafter: its %s (%.1f MiB) "
                        "could not be allocated\n", failed ? failed : "buffers", (double)failed_bytes / 1048576.0);
        ds4_gpu_tensor_free(g->win_xn);
        ds4_gpu_tensor_free(g->win_logits);
        ds4_gpu_tensor_free(g->held_tokens);
        ds4_gpu_tensor_free(g->held_argmax);
        free(g->win_host);
        free(g->df_sel);
        g->win_xn = g->win_logits = g->held_tokens = g->held_argmax = NULL;
        g->win_host = NULL;
        g->df_sel = NULL;
        return false;
    }
    g->win_rows = rows;
    g->allocation_bytes += muse_draft_bytes(dw, g->prefill_cap, e->ssd_streaming);
    if (g->layer_end + 1u == DS4_N_LAYER) (void)muse_draft_head_sub(e);
    return true;
}

static int muse_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    uint32_t layer_start = 0, layer_end = 0;
    char why[160];
    if (!ds4_engine_layer_slice(e, DS4_N_LAYER, &layer_start, &layer_end, why, sizeof(why))) {
        fprintf(stderr, "ds4: %s\n", why);
        free(s);
        return 1;
    }
    if (ctx_size <= 0 || ctx_size > 1048576) {
        fprintf(stderr, "ds4: Muse Spark takes a context of 1 to 1048576 tokens, not %d\n", ctx_size);
        free(s);
        return 1;
    }
    const bool rows_cache = e->tp.active && g_muse_tp_rows && !e->ssd_streaming;
    const uint32_t cap = muse_prefill_cap((uint32_t)ctx_size);
    const bool share = muse_engine_shares_workspace(e);
    const struct ds4_muse_graph *held = e->session_workspace;
    why[0] = '\0';
    if (held) snprintf(why, sizeof(why), "holds %u rows where this session needs %u", held->prefill_cap, cap);
    const struct ds4_muse_graph *shared = share && held ?
        ds4_engine_session_workspace_lend(e, held->prefill_cap >= cap, "Muse Spark", why) : NULL;
    uint64_t scratch_bytes = 0;
    const uint64_t slice_bytes = muse_graph_slice_bytes((uint32_t)ctx_size, layer_start, layer_end, NULL, &scratch_bytes);
    const uint64_t draft_bytes = muse_drafter_session_bytes(e, cap);
    const uint64_t graph_bytes = slice_bytes -
        (shared ? scratch_bytes - muse_session_scratch_bytes(cap, 2u * DS4_N_SWA) : 0u) +
        (rows_cache ? muse_rows_bytes(ds4_tp_world(e->tp.ctx), cap, layer_start, layer_end) : 0u) + draft_bytes +
        (e->ssd_streaming ? muse_streamed_private_bytes(e, cap) : 0u);
    if (!muse_memory_admit(e, graph_bytes) ||
        !muse_streaming_install_runtime_spans(e, layer_start, layer_end)) {
        free(s);
        return 1;
    }
    uint32_t kv_heads = DS4_N_HEAD_KV, kv0 = 0;
    if (e->tp.active && g_muse_tp_attn_split) {
        muse_tp_kv_split((uint32_t)e->tp.rank, ds4_tp_world(e->tp.ctx), &kv0, &kv_heads);
        if (kv_heads == 0) {
            fprintf(stderr, "ds4: Muse Spark's attention cut leaves rank %d of %u no KV head\n", e->tp.rank, ds4_tp_world(e->tp.ctx));
            free(s);
            return 1;
        }
    }
    const bool leader_whole = e->tp.active && e->tp.rank == 0 && ds4_tp_decode_leader();
    s->muse_graph = muse_graph_alloc((uint32_t)ctx_size, layer_start, layer_end,
                                     rows_cache || leader_whole ? DS4_N_HEAD_KV : kv_heads, shared);
    if (!s->muse_graph) {
        free(s);
        return 1;
    }
    if (e->tp.active) {
        struct ds4_muse_graph *g = s->muse_graph;
        g->tp_world = ds4_tp_world(e->tp.ctx);
        g->tp_rank = (uint32_t)e->tp.rank;
        ds4_tp_expert_range(g->tp_rank, g->tp_world, DS4_N_EXPERT, &g->tp_first, &g->tp_count);
        g->tp_out = e->tp.out_views;
        g->tp_in = e->tp.in_views;
        g->tp_batch_out = e->tp.batch_out_views;
        g->tp_batch_in = e->tp.batch_in_views;
        g->tp_attn = g_muse_tp_attn_split;
        g->tp_kv0 = kv0;
        g->tp_nkv = kv_heads;
        for (uint32_t r = 0; r < g->tp_world && r < DS4_ROWS_MAX_WORLD; r++) {
            g->tp_kv_first[r] = 0;
            g->tp_kv_count[r] = DS4_N_HEAD_KV;
            if (g_muse_tp_attn_split)
                muse_tp_kv_split(r, g->tp_world, &g->tp_kv_first[r], &g->tp_kv_count[r]);
        }
        g->tp_vocab_v0 = e->tp.vocab_first[g->tp_rank];
        g->tp_vocab_nv = e->tp.vocab_count[g->tp_rank];
        const uint64_t row_bytes = (uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t) > (uint64_t)DS4_N_EMBD * sizeof(float)
                                 ? (uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t) : (uint64_t)DS4_N_EMBD * sizeof(float);
        const uint64_t bytes = (uint64_t)g->prefill_cap * row_bytes;
        g->tp_bounce_out = muse_alloc(g, bytes);
        g->tp_bounce_in = muse_alloc(g, g->tp_world > 2u ? (uint64_t)(g->tp_world - 1u) * bytes : bytes);
        g->tp_sum = muse_alloc(g, bytes);
        g->rows_cache = rows_cache;
        g->cache_whole = rows_cache || leader_whole;
        if (g->tp_world < 2u || !g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in || !g->tp_sum ||
            (rows_cache && !muse_rows_alloc(g)) ||
            (uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t) > (uint64_t)DS4_N_EMBD * sizeof(float)) {
            fprintf(stderr, "ds4: Muse Spark could not take its place in the tensor world (rank %u of %u)\n", g->tp_rank, g->tp_world);
            muse_graph_free(g);
            s->muse_graph = NULL;
            free(s);
            return 1;
        }
        if (g->tp_attn)
            fprintf(stderr, "ds4: Muse Spark rank %u of %u owns experts %u-%u, their combine summed in the latent space, and KV heads %u-%u of %u, its output projection's slice summed at the ATTN gate; the router and the latent projections run whole on every rank\n",
                    g->tp_rank, g->tp_world, g->tp_first, g->tp_first + g->tp_count - 1u, g->tp_kv0, g->tp_kv0 + g->tp_nkv - 1u, (unsigned)DS4_N_HEAD_KV);
        else
            fprintf(stderr, "ds4: Muse Spark rank %u of %u owns experts %u-%u, their combine summed in the latent space; attention, the router, the latent projections and the head run whole on every rank\n",
                    g->tp_rank, g->tp_world, g->tp_first, g->tp_first + g->tp_count - 1u);
        if (g_muse_tp_vocab_split)
            fprintf(stderr, "ds4: Muse Spark rank %u takes rows %u-%u of the head's %u on plain evals\n",
                    g->tp_rank, g->tp_vocab_v0, g->tp_vocab_v0 + g->tp_vocab_nv - 1u, (unsigned)DS4_N_VOCAB);
        if (g->rows_cache)
            fprintf(stderr, "ds4: Muse Spark rank %u of %u keeps all %u KV heads, so a prompt's chunk runs by rank "
                            "(DS4_MUSE_TP_ROW_SPLIT) when every rank's share of it is %u rows or more%s\n",
                    g->tp_rank, g->tp_world, (unsigned)DS4_N_HEAD_KV, MUSE_ROWS_PART_MIN,
                    g->tp_attn ? "; decode keeps its own heads' cut" : "");
        if (leader_whole && g->tp_attn && !g->rows_cache)
            fprintf(stderr, "ds4: Muse Spark's leader keeps all %u KV heads, so decode and short prefills can run "
                            "on it alone (DS4_TP_DECODE_LEADER)\n", (unsigned)DS4_N_HEAD_KV);
    }
    if (ds4_steering_load(&s->muse_graph->steer, e, "Muse Spark")) {
        muse_graph_free(s->muse_graph);
        s->muse_graph = NULL;
        free(s);
        return 1;
    }
    const bool attach_drafter = e->ssd_streaming ? muse_engine_attaches(e) : draft_bytes != 0;
    const bool drafter = attach_drafter && muse_dflash_attach(s->muse_graph, e);
    if (attach_drafter && !drafter && (e->ssd_streaming || (e->tp.active && g_muse_tp_rows))) {
        fprintf(stderr, "ds4: DFlash: this rank could not allocate the selected drafter's state\n");
        muse_graph_free(s->muse_graph);
        free(s);
        return 1;
    }
    s->muse_graph->verify_head_submit = drafter && e->distributed.role == DS4_DISTRIBUTED_WORKER &&
        e->distributed.layers.has_output && !e->tp.active && !e->ssd_streaming &&
        ds4_env_flag("DS4_MUSE_VERIFY_HEAD_SUBMIT", false) && !getenv("DS4_METAL_MODEL_UNTRACKED") &&
        !getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS");
    if (share && !e->session_workspace) {
        struct ds4_muse_graph *holder = calloc(1, sizeof(*holder));
        if (holder) {
            struct ds4_muse_graph *g = s->muse_graph;
            muse_scratch_borrow(holder, g);
            holder->owns_scratch = true;
            holder->prefill_cap = g->prefill_cap;
            g->owns_scratch = false;
            g_muse_shared_bytes = muse_scratch_bytes(holder);
            g->allocation_bytes -= g_muse_shared_bytes;
            e->session_workspace = holder;
            fprintf(stderr, "ds4: shared Muse Spark session prefill workspace: %u rows, %.2f GiB once; each further "
                            "session costs its caches, its window mask and its logits\n",
                    holder->prefill_cap, ds4_bytes_to_gib(g_muse_shared_bytes));
        }
    }
    s->prefill_cap = s->muse_graph->prefill_cap;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    g_muse_session_bytes += s->muse_graph->allocation_bytes;
    g_muse_sessions++;
    if (!s->muse_graph->owns_scratch) e->session_workspace_users++;
    s->ssd_drafter_workspace_borrowed = !s->muse_graph->owns_scratch;
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static pthread_mutex_t g_muse_held_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_session *g_muse_held_owner;

static void muse_held_claim_owner(ds4_session *s, bool release_match) {
    pthread_mutex_lock(&g_muse_held_mu);
    if (release_match) {
        if (g_muse_held_owner == s) g_muse_held_owner = NULL;
    } else {
        if (g_muse_held_owner && g_muse_held_owner != s) {
            ds4_spec_held_drop(&g_muse_held_owner->spec_held);
        }
        g_muse_held_owner = s;
    }
    pthread_mutex_unlock(&g_muse_held_mu);
}

static void muse_family_release(ds4_session *s) {
    ds4_spec_held_print(&s->spec_held, "Muse Spark");
    muse_held_claim_owner(s, true);
    ds4_spec_held_free(&s->spec_held);
    if (s->spec_window.cycles || s->spec_window.plain)
        ds4_spec_window_print(&s->spec_window, "Muse Spark");
    if (s->muse_graph) {
        g_muse_session_bytes -= s->muse_graph->allocation_bytes;
        g_muse_sessions--;
        if (!s->muse_graph->owns_scratch) ds4_engine_session_workspace_leave(s->engine);
        muse_graph_free(s->muse_graph);
        s->muse_graph = NULL;
    }
}

static int muse_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    (void)probe_mtp;
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (g) g->win_logits_pending = false;
    if (!g || (!s->checkpoint_valid && s->checkpoint.len != 0) || g->pos != (uint32_t)s->checkpoint.len ||
        !muse_forward(g, s->engine, &token, 1, g->layer_start, NULL, NULL, s->logits, NULL)) {
        s->checkpoint_valid = false;
        if (errlen) snprintf(err, errlen, "Muse Spark decode failed at position %d", s->checkpoint.len);
        return 1;
    }
    token_vec_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    s->logits_behind = false;
    return 0;
}

static const char *muse_rows_weights_why(const ds4_engine *e) {
    const ds4_weights *w = &e->weights;
    if (!w->token_embd || !w->output || !w->output_norm || w->bound_layer_start != 0 ||
        w->bound_layer_end + 1u != DS4_N_LAYER)
        return "muse spark: sessions take turns (a pipeline stage's slice)";
    return muse_dense_rows_exact_ok(&e->model)
        ? NULL : "muse spark: sessions take turns (a dense weight neither Q8_0 nor Q6_K on whole 256-blocks, "
                 "which the session rows' exact forms take)";
}

static bool muse_family_can_rewind_to(const ds4_session *s, int pos) {
    const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!g || !g->valid || pos <= 0 || pos >= s->checkpoint.len || (uint32_t)pos >= g->pos) return false;
    if (g->ring_cap > (uint32_t)DS4_N_SWA &&
        g->pos - (uint32_t)pos > g->ring_cap - (uint32_t)DS4_N_SWA)
        return false;
    return true;
}

static bool muse_family_rewind_state(ds4_session *s, int pos) {
    if (s) {
        ds4_spec_held_drop(&s->spec_held);
        if (s->muse_graph) s->muse_graph->win_logits_pending = false;
    }
    const struct ds4_muse_graph *cg = s ? s->muse_graph : NULL;
    if (cg && cg->valid && pos > 0 && (uint32_t)pos == cg->pos) return true;
    if (!muse_family_can_rewind_to(s, pos)) return false;
    struct ds4_muse_graph *g = s->muse_graph;
    if ((uint32_t)pos == g->pos) return true;
    if (g->df_keep_pending && !muse_keep_flush_sync(g)) {
        muse_discard_draft_context(s);
    }
    g->pos = (uint32_t)pos;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    if (g->df.ctx_start <= g->pos && g->df.ctx_end >= g->pos && g->df_behind == 0u) {
        g->df.ctx_end = g->pos;
        g->df.held_pos = g->df.held = 0;
        g->df.capture_row = 0;
        ds4_spec_window *win = &s->spec_window;
        win->n = win->block_n = win->block_offered = 0;
        win->copies = win->draw_drafts = false;
        ds4_spec_window_shadow_drop(win);
    } else {
        muse_discard_draft_context(s);
    }
    s->mtp_draft_valid = false;
    s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    return true;
}

static bool muse_batch_analyze_spans(const ds4_decode_item *items, int count,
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

static struct ds4_muse_graph *muse_rows_owner_for(ds4_decode_item *items, int count, const ds4_engine *e,
                                                  uint32_t need_cap, uint32_t logit_rows, bool want_argmax,
                                                  const char **why) {
    struct ds4_muse_graph *o = NULL;
    for (int i = 0; i < count; i++) {
        struct ds4_muse_graph *g = items[i].session->muse_graph;
        if (g->prefill_cap < need_cap) continue;
        if (!o || g->prefill_cap > o->prefill_cap ||
            (g->prefill_cap == o->prefill_cap &&
             ds4_gpu_tensor_bytes(g->batch_logits) > ds4_gpu_tensor_bytes(o->batch_logits))) {
            o = g;
        }
    }
    struct ds4_muse_graph *holder = o ? muse_batch_holder(e, o) : NULL;
    uint32_t rows = logit_rows < DS4_TP_BATCH_MAX_ROWS ? logit_rows : DS4_TP_BATCH_MAX_ROWS;
    if (o && o->prefill_cap < rows) rows = o->prefill_cap;
    const uint64_t bytes = (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
    if (holder && bytes > 0u && (!holder->batch_logits || ds4_gpu_tensor_bytes(holder->batch_logits) < bytes)) {
        ds4_gpu_tensor_free(holder->batch_logits);
        holder->batch_logits = ds4_gpu_tensor_alloc(bytes);
    }
    const uint64_t argmax_bytes = (uint64_t)DS4_TP_BATCH_MAX_ROWS * sizeof(int32_t);
    if (holder && want_argmax && (!holder->batch_argmax || ds4_gpu_tensor_bytes(holder->batch_argmax) < argmax_bytes)) {
        ds4_gpu_tensor_free(holder->batch_argmax);
        holder->batch_argmax = ds4_gpu_tensor_alloc(argmax_bytes);
    }
    if (!o || !holder || (bytes > 0u && !holder->batch_logits) || (want_argmax && !holder->batch_argmax)) {
        *why = "muse spark: sessions take turns (the session rows' buffers did not fit)";
        return NULL;
    }
    return o;
}

static struct ds4_muse_graph *muse_rows_owner(ds4_decode_item *items, int count, const ds4_engine *e,
                                              bool skip_head, const char **why) {
    const uint32_t n = count > 0 ? (uint32_t)count : 0u;
    const uint32_t cap = n <= DS4_SESSION_BATCH_ROWS ? n : (e && e->tp.active ? n : DS4_SESSION_BATCH_ROWS);
    return muse_rows_owner_for(items, count, e, cap, skip_head ? 0u : cap, false, why);
}

static bool muse_family_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    const char *why = NULL;
    if (!ds4_env_flag("DS4_METAL_MUSE_BATCH_ROWS", true))
        why = "muse spark: sessions take turns (DS4_METAL_MUSE_BATCH_ROWS=0)";
    else if (e->tp.active && !ds4_env_flag("DS4_MUSE_TP_BATCH", true))
        why = "muse spark: sessions take turns (DS4_MUSE_TP_BATCH=0)";
    else if (e->tp.active && (!e->tp.ctx || ds4_tp_world(e->tp.ctx) < 2u))
        why = "muse spark: sessions take turns (a tensor world is not ready)";
    else if (e->ssd_streaming)
        why = "muse spark: sessions take turns (experts streamed from disk)";
    else if (e->distributed.role != DS4_DISTRIBUTED_NONE)
        why = "muse spark: sessions take turns (a pipeline stage)";
    else if (metal_graph_debug_any())
        why = "muse spark: sessions take turns (a graph debug dump)";
    else
        why = muse_rows_weights_why(e);
    const uint32_t want_world = e->tp.active && e->tp.ctx ? ds4_tp_world(e->tp.ctx) : 0u;
    const struct ds4_muse_graph *g0 = count > 0 && items[0].session ? items[0].session->muse_graph : NULL;
    for (int i = 0; !why && i < count; i++) {
        ds4_session *s = items[i].session;
        const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid)
            why = "a session is distributed, on the CPU or without a valid checkpoint";
        else if (!g || g->pos != (uint32_t)s->checkpoint.len || g->pos >= g->ctx ||
                 g->tp_world != want_world ||
                 (want_world && (!g->tp_out || !g->tp_in || !g->tp_bounce_out || !g->tp_bounce_in || !g->tp_sum ||
                                 !g0 || g->tp_rank != g0->tp_rank || g->tp_attn != g0->tp_attn ||
                                 g->tp_kv0 != g0->tp_kv0 || g->tp_nkv != g0->tp_nkv ||
                                 g->tp_first != g0->tp_first || g->tp_count != g0->tp_count ||
                                 g->tp_vocab_v0 != g0->tp_vocab_v0 || g->tp_vocab_nv != g0->tp_vocab_nv)) ||
                 g->layer_start != 0 || g->layer_end + 1u != DS4_N_LAYER)
            why = "muse spark: sessions take turns (a session's graph the session rows do not take)";
    }
    uint32_t span_row0[DS4_TP_BATCH_MAX_ROWS], span_len[DS4_TP_BATCH_MAX_ROWS];
    uint32_t n_spans = 0u;
    bool has_repeats = false;
    if (!why) {
        if (!muse_batch_analyze_spans(items, count, span_row0, span_len, &n_spans, &has_repeats) ||
            (has_repeats && (!e->tp.active || e->tp.rank <= 0))) {
            why = "muse spark: sessions take turns (repeated session in batch)";
        } else if (has_repeats) {
            if (count > (int)DS4_TP_BATCH_MAX_ROWS) {
                why = "muse spark: sessions take turns (verify batch exceeds transport row cap)";
            } else {
                for (uint32_t u = 0; !why && u < n_spans; u++) {
                    const struct ds4_muse_graph *g = items[span_row0[u]].session->muse_graph;
                    if (g->pos + span_len[u] > g->ctx)
                        why = "muse spark: sessions take turns (verify span exceeds context)";
                }
            }
        }
    }
    if (!why) (void)muse_rows_owner(items, count, e, has_repeats, &why);
    if (why) {
        ds4_session_batch_refused(why);
        return false;
    }
    return true;
}

typedef struct {
    ds4_gpu_tensor *qn, *kn, *v, *heads, *o, *u, *f, *router, *l, *mid, *selected, *x, *x2;
} muse_row_views;

enum { MUSE_ROW_VIEWS = 13 };

static void muse_row_view_slots(muse_row_views *rv, ds4_gpu_tensor **slots[MUSE_ROW_VIEWS]) {
    ds4_gpu_tensor **s[MUSE_ROW_VIEWS] = {&rv->qn, &rv->kn, &rv->v, &rv->heads, &rv->o, &rv->u, &rv->f, &rv->router,
                                          &rv->l, &rv->mid, &rv->selected, &rv->x, &rv->x2};
    memcpy(slots, s, sizeof(s));
}

static void muse_row_views_free(muse_row_views *rv) {
    ds4_gpu_tensor **slots[MUSE_ROW_VIEWS];
    muse_row_view_slots(rv, slots);
    ds4_rows_views_free(slots, MUSE_ROW_VIEWS);
}

static bool muse_row_views_make(muse_row_views *rv, struct ds4_muse_graph *o, uint32_t r) {
    const uint64_t E = DS4_N_EMBD;
    const uint32_t HKr = o->tp_attn ? o->tp_nkv : DS4_N_HEAD_KV;
    const uint32_t Hr = HKr * (DS4_N_HEAD / DS4_N_HEAD_KV);
    const uint64_t QDr = (uint64_t)Hr * DS4_N_HEAD_DIM, KDr = (uint64_t)HKr * DS4_N_HEAD_DIM;
    const uint64_t K = DS4_N_EXPERT_USED;
    ds4_gpu_tensor *const bases[MUSE_ROW_VIEWS] = {o->qn, o->kn, o->v, o->heads, o->o, o->u, o->f, o->router, o->l,
                                                   o->mid, o->selected, o->x, o->x2};
    const uint64_t widths[MUSE_ROW_VIEWS] = {QDr, KDr, KDr, QDr, E, E, E, DS4_N_EXPERT, DS4_N_MOE_LATENT,
                                             K * DS4_N_FF_EXP, K, E, E};
    ds4_gpu_tensor **slots[MUSE_ROW_VIEWS];
    muse_row_view_slots(rv, slots);
    return ds4_rows_views_make(slots, bases, widths, MUSE_ROW_VIEWS, r);
}

static bool muse_rows_attend(struct ds4_muse_graph *g, uint32_t il, uint32_t pos0, const muse_row_views *rv) {
    const bool cut = g->tp_attn;
    const uint32_t HKr = cut ? g->tp_nkv : DS4_N_HEAD_KV;
    const uint32_t Hr = HKr * (DS4_N_HEAD / DS4_N_HEAD_KV);
    ds4_gpu_tensor *kc = g->k_cache[il], *vc = g->v_cache[il], *kv_view[2] = {NULL, NULL};
    if (cut && g->cache_whole) {
        kc = kv_view[0] = muse_cache_view(g->k_cache[il], g, il, g->tp_kv0, HKr);
        vc = kv_view[1] = muse_cache_view(g->v_cache[il], g, il, g->tp_kv0, HKr);
        if (!kc || !vc) {
            ds4_gpu_tensor_free(kv_view[0]);
            ds4_gpu_tensor_free(kv_view[1]);
            return false;
        }
    }
    const bool ok = muse_attend_one(g, il, pos0, rv->qn, rv->kn, rv->v, rv->heads, kc, vc, Hr, HKr);
    ds4_gpu_tensor_free(kv_view[0]);
    ds4_gpu_tensor_free(kv_view[1]);
    return ok;
}

typedef struct {
    struct ds4_muse_graph **g;
    const uint32_t *pos;
    const muse_row_views *rv;
    const uint32_t *span_row0;
    const uint32_t *span_len;
    uint32_t il;
} muse_rows_attend_ctx;

static bool muse_rows_attend_unit(void *ctx, uint32_t u) {
    const muse_rows_attend_ctx *c = ctx;
    if (!c->span_row0) return muse_rows_attend(c->g[u], c->il, c->pos[u], &c->rv[u]);
    const uint32_t r0 = c->span_row0[u], len = c->span_len[u];
    for (uint32_t j = 0; j < len; j++)
        if (!muse_rows_attend(c->g[r0 + j], c->il, c->pos[r0 + j], &c->rv[r0 + j])) return false;
    return true;
}

static bool muse_rows_attend_all(struct ds4_muse_graph **g, const uint32_t *pos, const muse_row_views *rv, uint32_t n,
                                 const uint32_t *span_row0, const uint32_t *span_len, uint32_t n_spans, uint32_t il) {
    const uint32_t units = span_row0 ? n_spans : n;
    muse_rows_attend_ctx c = { g, pos, rv, span_row0, span_len, il };
    const ds4_rows_taped_result taped = ds4_rows_taped(units, muse_rows_attend_unit, &c);
    if (taped != DS4_ROWS_TAPED_UNRECORDED) return taped == DS4_ROWS_TAPED_REPLAYED;
    for (uint32_t u = 0; u < units; u++)
        if (!muse_rows_attend_unit(&c, u)) return false;
    return true;
}

static bool muse_rows_layer(struct ds4_muse_graph *o, struct ds4_muse_graph **g, const uint32_t *pos,
                            const muse_row_views *rv, uint32_t n, const uint32_t *span_row0, const uint32_t *span_len,
                            uint32_t n_spans, const ds4_engine *e, uint32_t il,
                            ds4_gpu_tensor *x, ds4_gpu_tensor *x2) {
    const ds4_model *mdl = &e->model;
    const ds4_layer_weights *lw = &e->weights.layer[il];
    const ds4_layer_weights *next = il + 1u < DS4_N_LAYER ? &e->weights.layer[il + 1u] : NULL;
    const void *map = mdl->map;
    const uint64_t size = mdl->size;
    const uint32_t E = DS4_N_EMBD, H = DS4_N_HEAD, HK = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM, QD = H * D, KD = HK * D;
    const uint32_t LAT = DS4_N_MOE_LATENT, FF = DS4_N_FF_EXP, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const float eps = DS4_RMS_EPS, eps_post = g_ds4_shape.post_norm_eps;
    const bool cut = o->tp_attn;
    const bool w10 = muse_w10_enabled();
    const uint32_t HKr = cut ? o->tp_nkv : HK, Hr = HKr * (H / HK);
    const uint32_t kv0 = cut ? o->tp_kv0 : 0u, h0 = kv0 * (H / HK);
    const uint32_t QDr = Hr * D, KDr = HKr * D;
    const uint64_t q_row = lw->attn_q->bytes / QD, k_row = lw->attn_k->bytes / KD;
    const uint64_t v_row = lw->attn_v->bytes / KD, g_row = lw->attn_gate->bytes / QD;
    const uint64_t q_off = lw->attn_q->abs_offset + (uint64_t)h0 * D * q_row;
    const uint64_t k_off = lw->attn_k->abs_offset + (uint64_t)kv0 * D * k_row;
    const uint64_t v_off = lw->attn_v->abs_offset + (uint64_t)kv0 * D * v_row;
    const uint64_t g_off = lw->attn_gate->abs_offset + (uint64_t)h0 * D * g_row;
    const char *step = NULL;
#define MUSE_ROWS_STEP(name, call) do { if (!(call)) { step = name; goto failed; } } while (0)
    if (il == 0)
        MUSE_ROWS_STEP("attention norm", ds4_gpu_rms_norm_weight_rows_tensor(o->a, x, map, size, lw->attn_norm->abs_offset, E, n, eps));
    MUSE_ROWS_STEP("qkvg projection rows",
                   muse_rows_qkvg(o->q, o->k, o->v, o->g, mdl, lw, q_off, k_off, v_off, g_off, E, QDr, KDr, o->a, n));
    if (muse_rows_fused_attn_ok(g, pos, n, span_row0, n_spans, il)) {
        MUSE_ROWS_STEP("fused batched attention",
                       muse_fused_attend_rows(o, g, pos, n, span_row0, span_len, n_spans, e, il, Hr, HKr, cut, kv0));
    } else {
        MUSE_ROWS_STEP("q norm", ds4_gpu_rms_norm_weight_rows_tensor(o->qn, o->q, map, size, lw->attn_q_norm->abs_offset, D, n * Hr, eps));
        MUSE_ROWS_STEP("k norm", ds4_gpu_rms_norm_weight_rows_tensor(o->kn, o->k, map, size, lw->attn_k_norm->abs_offset, D, n * HKr, eps));
        MUSE_ROWS_STEP("each session's rope, K/V store, window and attention",
                       muse_rows_attend_all(g, pos, rv, n, span_row0, span_len, n_spans, il));
        MUSE_ROWS_STEP("head norm and gate", ds4_gpu_core_rms_norm_gate_rows_tensor(o->heads, o->g, n * Hr, D, eps));
    }
    if (!cut) {
        MUSE_ROWS_STEP("output projection", muse_rows_dense(o->o, mdl, lw->attn_output, QD, E, o->heads, n, false));
    } else {
        ds4_gpu_tensor *part = muse_tp_partial(o, il, DS4_TP_GATE_ATTN, n);
        MUSE_ROWS_STEP("output projection",
                       muse_rows_kslice(part, mdl, lw->attn_output, QD, (uint64_t)h0 * D, QDr, E, o->heads, n));
        MUSE_ROWS_STEP("attention gate", muse_tp_attn_gate(o, il, n, o->o));
    }
    for (uint32_t r = 0; r < n; r++) MUSE_ROWS_STEP("attention steering", muse_steer(g[r], rv[r].o, il, 1, true));
    MUSE_ROWS_STEP("attention residual and ffn norm",
                   (w10 ? ds4_gpu_muse_rms_norm_residual_norm_tensor : ds4_gpu_core_rms_norm_residual_norm_tensor)(
                       o->h, o->f, x, o->o, map, size, UINT64_MAX,
                       lw->attn_resid_alpha->abs_offset, lw->attn_resid_beta->abs_offset,
                       lw->ffn_norm->abs_offset, E, n, eps_post, eps));
    if (w10) {
        MUSE_ROWS_STEP("router projection", muse_router_rows_exact(o->router, o->f, mdl, lw->ffn_gate_inp->abs_offset, n));
        MUSE_ROWS_STEP("latent down", muse_rows_dense(o->ld, mdl, lw->ffn_latent_down, E, LAT, o->f, n, false));
        MUSE_ROWS_STEP("router and pre-expert norm",
                       ds4_gpu_muse_router_pre_norm_tensor(o->selected, o->weights, o->l, o->router, o->ld,
                                                           map, size, lw->ffn_exp_probs_b->abs_offset,
                                                           lw->ffn_pre_exp_norm->abs_offset,
                                                           n, NE, K, LAT, 6.103515625e-5f, eps));
        if (o->tp_world)
            MUSE_ROWS_STEP("tp owner mask", ds4_gpu_core_moe_tp_owner_mask_tensor(o->selected, n * K, o->tp_first, o->tp_count));
    } else {
        MUSE_ROWS_STEP("router projection", muse_router_rows_exact(o->router, o->f, mdl, lw->ffn_gate_inp->abs_offset, n));
        MUSE_ROWS_STEP("router", ds4_gpu_core_moe_router_sigmoid_topk_tensor(o->selected, o->weights, o->router, map, size,
                                                                             lw->ffn_exp_probs_b->abs_offset, n, NE, K, 6.103515625e-5f));
        if (o->tp_world)
            MUSE_ROWS_STEP("tp owner mask", ds4_gpu_core_moe_tp_owner_mask_tensor(o->selected, n * K, o->tp_first, o->tp_count));
        MUSE_ROWS_STEP("latent down", muse_rows_dense(o->ld, mdl, lw->ffn_latent_down, E, LAT, o->f, n, false));
        MUSE_ROWS_STEP("pre-expert norm", ds4_gpu_rms_norm_weight_rows_tensor(o->l, o->ld, map, size, lw->ffn_pre_exp_norm->abs_offset, LAT, n, eps));
    }
    const bool moe_mm = muse_attn_fused_enabled() && muse_moe_mm_ok(lw, n, o->tp_world, o->tp_count);
    const bool moe_tiled = !moe_mm && n >= 2u && ds4_gpu_core_moe_mv_tiled_enabled() &&
        lw->ffn_gate_exps->type == lw->ffn_up_exps->type &&
        ds4_gpu_core_moe_mv_tiled_supported(lw->ffn_gate_exps->type, lw->ffn_down_exps->type, NE, n, K, LAT, FF);
    if (moe_mm) {
        const uint32_t list_cap = n * K;
        MUSE_ROWS_STEP("expert lists", ds4_gpu_core_moe_build_lists_tensor(o->lists, o->counts, o->selected, n, K, NE, list_cap));
        MUSE_ROWS_STEP("expert gate/up tiles", ds4_gpu_core_moe_mm_mid_sorted_tensor(o->mid, o->l, o->lists, o->counts, map, size,
            lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, n, K, K, LAT, FF, list_cap));
        MUSE_ROWS_STEP("expert down tiles", ds4_gpu_core_moe_mm_down_tensor(o->part, o->mid, o->lists, o->counts, map, size,
            lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->type, NE, n, K, K, FF, LAT, list_cap));
    } else if (moe_tiled) {
        MUSE_ROWS_STEP("expert tile plan", ds4_gpu_core_moe_mv_tiles_plan_tensor(o->selected, NE, n, K,
            lw->ffn_gate_exps->type, lw->ffn_down_exps->type, FF, LAT,
            o->tp_world ? o->tp_first : 0u, o->tp_world ? o->tp_count : NE));
        MUSE_ROWS_STEP("expert gate/up tiled", ds4_gpu_core_moe_mv_mid_tiled_tensor(o->mid, o->l, map, size,
            lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, n, K, LAT, FF,
            0.0f, 0, 0, UINT32_MAX));
        MUSE_ROWS_STEP("expert down tiled", ds4_gpu_core_moe_mv_down_tiled_tensor(o->part, o->mid, map, size,
            lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->type, NE, n, K, FF, LAT, 0, UINT32_MAX));
    } else {
        if (lw->ffn_gate_exps->type == DS4_TENSOR_Q4_K) {
            for (uint32_t r = 0; r < n; r++)
                MUSE_ROWS_STEP("expert gate/up row", ds4_gpu_core_moe_mv_mid_tensor(rv[r].mid, rv[r].l, rv[r].selected, map, size,
                    lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, 1, K, LAT, FF, 0, 0, UINT32_MAX));
        } else {
            MUSE_ROWS_STEP("expert gate/up rows", ds4_gpu_core_moe_mv_mid_tensor(o->mid, o->l, o->selected, map, size,
                lw->ffn_gate_exps->abs_offset, lw->ffn_up_exps->abs_offset, lw->ffn_gate_exps->type, NE, n, K, LAT, FF, 0, 0, UINT32_MAX));
        }
        MUSE_ROWS_STEP("expert down rows", ds4_gpu_core_moe_mv_down_tensor(o->part, o->mid, o->selected, map, size,
            lw->ffn_down_exps->abs_offset, lw->ffn_down_exps->type, NE, n, K, FF, LAT, 0, UINT32_MAX));
    }
    ds4_gpu_tensor *combined = !o->tp_world ? o->m : muse_tp_partial(o, il, DS4_TP_GATE_FFN, n);
    MUSE_ROWS_STEP("expert combine",
                   w10 ? ds4_gpu_muse_moe_reduce_norm_tensor(combined, o->reduce_scale, o->part, o->weights,
                                                             o->tp_world ? o->selected : NULL,
                                                             o->tp_world != 0, map, size,
                                                             lw->ffn_post_exp_norm->abs_offset,
                                                             n, K, K, LAT, eps_post)
                       : ds4_gpu_core_moe_reduce_norm_tensor(combined, o->part, o->weights,
                                                             o->tp_world ? o->selected : NULL,
                                                             o->tp_world != 0, map, size,
                                                             lw->ffn_post_exp_norm->abs_offset,
                                                             n, K, K, LAT, eps_post));
    if (o->tp_world) MUSE_ROWS_STEP("ffn gate", muse_tp_ffn_gate(o, il, n, o->m, LAT));
    MUSE_ROWS_STEP("latent up", muse_rows_dense(o->u, mdl, lw->ffn_latent_up, LAT, E, o->m, n, false));
    for (uint32_t r = 0; r < n; r++) MUSE_ROWS_STEP("ffn steering", muse_steer(g[r], rv[r].u, il, 1, false));
    if (next)
        MUSE_ROWS_STEP("ffn residual and the next attention norm",
                       (w10 ? ds4_gpu_muse_rms_norm_residual_norm_tensor : ds4_gpu_core_rms_norm_residual_norm_tensor)(
                           x2, o->a, o->h, o->u, map, size, lw->post_ffw_norm->abs_offset,
                           lw->ffn_resid_alpha->abs_offset, lw->ffn_resid_beta->abs_offset,
                           next->attn_norm->abs_offset, E, n, eps_post, eps));
    else
        MUSE_ROWS_STEP("ffn residual", ds4_gpu_core_rms_norm_residual_tensor(x2, o->h, o->u, map, size, lw->post_ffw_norm->abs_offset,
                                                                         lw->ffn_resid_alpha->abs_offset, lw->ffn_resid_beta->abs_offset,
                                                                         E, n, eps_post));
#undef MUSE_ROWS_STEP
    return true;
failed:
    fprintf(stderr, "ds4: Muse Spark's session rows failed at layer %u's %s (%u rows)\n", il, step, n);
    return false;
}

static uint32_t muse_rows_flush_every(void) {
    static int every = -1;
    if (every >= 0) return (uint32_t)every;
    const char *v = getenv("DS4_METAL_MUSE_ROWS_FLUSH");
    every = v && v[0] ? atoi(v) : 0;
    if (every < 0) every = 0;
    if (every && getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS")) {
        fprintf(stderr, "ds4: Muse Spark's session batch keeps one commit a step: with "
                        "DS4_METAL_UNRETAINED_COMMAND_BUFFERS a committed part would not hold the scratch the "
                        "rest of the step replaces (DS4_METAL_MUSE_ROWS_FLUSH=%d ignored)\n", every);
        every = 0;
    } else if (every) {
        fprintf(stderr, "ds4: Muse Spark's session batch commits every %d layers\n", every);
    }
    return (uint32_t)every;
}

static bool muse_rows_step(ds4_decode_item *items, uint32_t n, const ds4_engine *e, struct ds4_muse_graph *o,
                           uint32_t tok_off, const uint32_t *span_row0, const uint32_t *span_len, uint32_t n_spans,
                           bool skip_head, bool gpu_argmax) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    struct ds4_muse_graph *holder = muse_batch_holder(e, o);
    struct ds4_muse_graph *g[DS4_TP_BATCH_MAX_ROWS];
    ds4_gpu_tensor *logits[DS4_TP_BATCH_MAX_ROWS];
    uint32_t pos[DS4_TP_BATCH_MAX_ROWS];
    muse_row_views rv[DS4_TP_BATCH_MAX_ROWS];
    memset(rv, 0, sizeof(rv));
    ds4_gpu_tensor *tokens = ds4_gpu_tensor_view(o->tokens, (uint64_t)tok_off * sizeof(int32_t), (uint64_t)n * sizeof(int32_t));
    bool ok = n != 0 && n <= DS4_TP_BATCH_MAX_ROWS && n <= o->prefill_cap && tokens;
    if (span_row0) {
        for (uint32_t u = 0; ok && u < n_spans; u++) {
            const uint32_t r0 = span_row0[u], len = span_len[u];
            struct ds4_muse_graph *mg = items[r0].session->muse_graph;
            for (uint32_t j = 0; ok && j < len; j++) {
                const uint32_t r = r0 + j;
                g[r] = mg;
                pos[r] = mg->pos + j;
                logits[r] = mg->logits;
                ok = muse_row_views_make(&rv[r], o, r);
            }
        }
    } else {
        for (uint32_t r = 0; ok && r < n; r++) {
            g[r] = items[r].session->muse_graph;
            pos[r] = g[r]->pos;
            logits[r] = g[r]->logits;
            ok = muse_row_views_make(&rv[r], o, r);
        }
    }
    uint32_t cap_row[DS4_TP_BATCH_MAX_ROWS] = {0};
    bool df_defer[DS4_TP_BATCH_MAX_ROWS] = {0};
    for (uint32_t r = 0; ok && !span_row0 && r < n; r++) {
        if (g[r]->df_keep_pending) ok = muse_keep_flush_in_cb(g[r]);
        const bool commits = ok && g[r]->df.dw && g[r]->tp_rank == 0u && !g[r]->df.defer_commit;
        const muse_ring_plan ring = muse_ring_plan_for(g[r]->df_behind, g[r]->df.feat_cap,
                                                       commits && g[r]->df_lazy, 1u, 0u);
        if (ok && ring.flush) ok = muse_ring_catch_up(g[r]);
        cap_row[r] = ring.row;
        df_defer[r] = commits && ring.defer;
    }
    ok = ok && ds4_gpu_embed_tokens_quant_tensor(o->a, tokens, mdl->map, mdl->size, w->token_embd->abs_offset,
                                                 w->token_embd->type, V, n, E) &&
         ds4_gpu_rms_norm_plain_rows_tensor(o->x, o->a, E, n, DS4_RMS_EPS);
    ds4_gpu_tensor *x = o->x, *x2 = o->x2;
    const uint32_t flush_every = o->tp_world ? 0u : muse_rows_flush_every();
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        ok = muse_rows_layer(o, g, pos, rv, n, span_row0, span_len, n_spans, e, il, x, x2);
        ds4_gpu_tensor *t = x;
        x = x2;
        x2 = t;
        for (uint32_t r = 0; ok && !span_row0 && r < n; r++)
            if (g[r]->df.dw && g[r]->tp_rank == 0u)
                ok = ds4_dflash_draft_capture(&g[r]->df, il, x == o->x ? rv[r].x : rv[r].x2, 1u, cap_row[r], 1u);
        if (ok && il + 1u < DS4_N_LAYER && ds4_core_commit_after(il, 0u, flush_every))
            ok = ds4_gpu_commit_point() != 0;
    }
    const bool vocab_slice = !skip_head && o->tp_world >= 2u && e->tp.vocab_split && o->tp_vocab_nv != 0 &&
                             o->tp_vocab_v0 <= V && o->tp_vocab_nv <= V - o->tp_vocab_v0;
    const bool need_head = !skip_head && (!o->tp_world || o->tp_rank == 0u || vocab_slice);
    const uint32_t v0 = vocab_slice ? o->tp_vocab_v0 : 0u;
    const uint32_t nv = vocab_slice ? o->tp_vocab_nv : V;
    const uint64_t out_row = w->output->bytes / V;
    if (ok && need_head) {
        ok = ds4_gpu_rms_norm_weight_rows_tensor(o->a, x, mdl->map, mdl->size, w->output_norm->abs_offset, E, n, DS4_RMS_EPS) &&
             muse_rows_dense_at(holder->batch_logits, mdl, w->output, w->output->abs_offset + (uint64_t)v0 * out_row, E, nv, o->a, n, false) &&
             ds4_gpu_muse_logit_softcap_tensor(holder->batch_logits, (uint64_t)n * nv, g_ds4_shape.logit_scale, g_ds4_shape.logit_softcap);
        if (ok && gpu_argmax && !vocab_slice) {
            ok = ds4_gpu_rows_argmax_tensor(holder->batch_argmax, holder->batch_logits, V, n) != 0;
        } else if (ok && !vocab_slice) {
            ok = ds4_rows_logits_copy(logits, holder->batch_logits, n);
        } else if (ok) {
            const uint64_t slice_bytes = (uint64_t)nv * sizeof(float);
            const uint64_t dst_off = (uint64_t)v0 * sizeof(float);
            for (uint32_t r = 0; ok && r < n; r++)
                ok = ds4_gpu_tensor_copy(logits[r], dst_off, holder->batch_logits, (uint64_t)r * slice_bytes, slice_bytes) != 0;
        }
    }
    for (uint32_t r = 0; ok && !span_row0 && r < n; r++) {
        if (!g[r]->df.dw || g[r]->tp_rank != 0u || g[r]->df.defer_commit) continue;
        if (df_defer[r]) g[r]->df_behind += 1u;
        else ok = ds4_dflash_draft_commit(&g[r]->df, pos[r], 0, 1);
    }
    for (uint32_t r = 0; r < n; r++) muse_row_views_free(&rv[r]);
    ds4_gpu_tensor_free(tokens);
    return ok;
}

static uint32_t muse_family_batch_checked_descriptor(ds4_decode_item *items, int count, const ds4_engine *e) {
    if (count <= 0 || !e) return DS4_TP_BATCH_EXEC_MEMBERS;
    const struct ds4_muse_graph *o = items && items[0].session ? items[0].session->muse_graph
        : (const struct ds4_muse_graph *)e->session_workspace;
    if (o && (uint32_t)count > o->prefill_cap) return DS4_TP_BATCH_EXEC_BIG_ROWS;
    if ((uint64_t)DS4_N_MOE_LATENT * sizeof(int64_t) != (uint64_t)DS4_N_EMBD * sizeof(float))
        return DS4_TP_BATCH_EXEC_BIG_ROWS;
    return ds4_tp_batch_rows_descriptor(items, count, e);
}

static bool muse_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                     const ds4_tokens *prefill_prompt, uint32_t prefill_rows, ds4_batch_paths *paths) {
    (void)prefill_prompt; (void)prefill_rows;
    muse_held_claim_owner(NULL, false);
    for (int i = 0; items && i < count; i++) {
        ds4_session *s = items[i].session;
        if (!s) continue;
        ds4_spec_held_drop(&s->spec_held);
        if (!muse_win_logits_flush(s)) return false;
    }
    if (prefill) {
        ds4_spec_held_drop(&prefill->spec_held);
        if (!muse_win_logits_flush(prefill)) return false;
    }
    const char *why = NULL;
    uint32_t span_row0[DS4_TP_BATCH_MAX_ROWS], span_len[DS4_TP_BATCH_MAX_ROWS];
    uint32_t n_spans = 0u;
    bool has_repeats = false;
    const bool spans_ok = !prefill &&
        muse_batch_analyze_spans(items, count, span_row0, span_len, &n_spans, &has_repeats);
    const bool worker_verify = spans_ok && has_repeats && e->tp.active && e->tp.rank > 0;
    struct ds4_muse_graph *o = (!prefill && spans_ok && (!has_repeats || worker_verify))
        ? muse_rows_owner(items, count, e, worker_verify, &why) : NULL;
    struct ds4_muse_graph *holder = o ? muse_batch_holder(e, o) : NULL;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    bool gpu_argmax = o && holder && !e->tp.active && !worker_verify &&
                      count > 0 && count <= (int)DS4_SESSION_BATCH_ROWS &&
                      ds4_batch_gpu_argmax_wanted(items, count, e);
    if (gpu_argmax && (!holder->batch_argmax ||
                       ds4_gpu_tensor_bytes(holder->batch_argmax) < (uint64_t)DS4_TP_BATCH_MAX_ROWS * sizeof(int32_t))) {
        ds4_gpu_tensor_free(holder->batch_argmax);
        holder->batch_argmax = ds4_gpu_tensor_alloc((uint64_t)DS4_TP_BATCH_MAX_ROWS * sizeof(int32_t));
        if (!holder->batch_argmax) gpu_argmax = false;
    }
#else
    const bool gpu_argmax = false;
#endif
    int32_t *ids = o ? malloc((size_t)count * sizeof(int32_t)) : NULL;
    bool ok = ids != NULL;
    for (int i = 0; ok && i < count; i++) ids[i] = items[i].token;
    ok = ok && ds4_gpu_tensor_write(o->tokens, 0, ids, (uint64_t)count * sizeof(int32_t));
    free(ids);
    const uint32_t prev_verify_exact = ds4_gpu_verify_rows_exact();
    if (!muse_attn_fused_enabled() && (uint32_t)count > prev_verify_exact)
        ds4_gpu_set_verify_rows_exact((uint32_t)count);
    ds4_gpu_set_verify_concurrent(1);
    const bool tp_flag_chunks = o && o->tp_world > 1u && muse_tp_batch_rows(o, 2u);
    for (int off = 0; ok && off < count; ) {
        const int rem = count - off;
        const int m = worker_verify ? rem
            : tp_flag_chunks
            ? (rem <= (int)DS4_TP_BATCH_MAX_ROWS ? rem
               : rem <= 2 * (int)DS4_TP_BATCH_MAX_ROWS ? (rem + 1) / 2
               : (int)DS4_TP_BATCH_MAX_ROWS)
            : (rem < (int)DS4_SESSION_BATCH_ROWS ? rem : (int)DS4_SESSION_BATCH_ROWS);
        const bool tp_window = muse_tp_window_wanted(o, false, (uint32_t)m);
        if (tp_window && !muse_tp_window_begin(o, (uint32_t)m, 0u)) {
            ok = false;
            break;
        }
        ok = muse_rows_step(items + off, (uint32_t)m, e, o, (uint32_t)off,
                            worker_verify ? span_row0 : NULL, worker_verify ? span_len : NULL,
                            worker_verify ? n_spans : 0u, worker_verify, gpu_argmax);
        if (tp_window) {
            if (ok && ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            if (!ok) (void)ds4_gpu_synchronize();
            if (!muse_tp_window_end()) ok = false;
            if (ok && !ds4_gpu_begin_commands()) ok = false;
        }
        off += m;
    }
    ds4_gpu_set_verify_concurrent(0);
    ds4_gpu_set_verify_rows_exact(prev_verify_exact);
    paths->native_rows = ok;
    if (ok) {
        const bool tp_no_head = worker_verify || (o && o->tp_world >= 2u && o->tp_rank != 0u &&
            !(e->tp.vocab_split && o->tp_vocab_nv != 0 &&
              o->tp_vocab_v0 <= DS4_N_VOCAB && o->tp_vocab_nv <= DS4_N_VOCAB - o->tp_vocab_v0));
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        if (gpu_argmax) {
            paths->decode_gpu_argmax = true;
            paths->decode_logits = DS4_BATCH_LOGITS_FAMILY;
        } else
#endif
        {
            paths->decode_logits = tp_no_head ? DS4_BATCH_LOGITS_MISSING : DS4_BATCH_LOGITS_HOST;
        }
    }
    static bool said;
    if (ok)
        ds4_session_batch_say_once(&said, "ds4: Muse Spark's session batch runs %d sessions' rows in one step, each row "
                                          "on its one-row kernels' code; each session's rope, K/V store, window and "
                                          "attention on its own tape (DS4_METAL_MUSE_BATCH_ROWS=0 takes them back to "
                                          "turns)\n", count);
    return ok;
}

static ds4_gpu_tensor *muse_session_logits(const ds4_session *s) {
    return s->muse_graph->logits;
}

static bool muse_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                                          const ds4_batch_paths *paths) {
    (void)prefill;
    if (paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING) return true;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (paths && paths->decode_gpu_argmax) {
        const char *why = NULL;
        struct ds4_muse_graph *o = muse_rows_owner(items, count, e, false, &why);
        struct ds4_muse_graph *holder = o ? muse_batch_holder(e, o) : NULL;
        if (!holder || !holder->batch_argmax || !holder->batch_logits ||
            count <= 0 || count > (int)DS4_SESSION_BATCH_ROWS)
            return false;
        int32_t ids[DS4_SESSION_BATCH_ROWS];
        if (!ds4_gpu_tensor_read(holder->batch_argmax, 0, ids, (uint64_t)count * sizeof(int32_t))) return false;
        const uint64_t v_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (ds4_session_publish_batch_argmax(s, ids[i])) continue;
            if (!ds4_gpu_tensor_read(holder->batch_logits, (uint64_t)i * v_bytes, s->logits, v_bytes)) return false;
            ds4_session_publish_batch_host_logits(s);
        }
        return true;
    }
#endif
    if (e && e->tp.active && e->tp.vocab_split) {
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            const struct ds4_muse_graph *g = s->muse_graph;
            const bool slice = g->tp_vocab_nv != 0 && g->tp_vocab_v0 <= DS4_N_VOCAB &&
                               g->tp_vocab_nv <= DS4_N_VOCAB - g->tp_vocab_v0;
            const uint32_t v0 = slice ? g->tp_vocab_v0 : 0u;
            const uint32_t nv = slice ? g->tp_vocab_nv : (uint32_t)DS4_N_VOCAB;
            if (!ds4_gpu_tensor_read(g->logits, (uint64_t)v0 * sizeof(float), s->logits + v0,
                                     (uint64_t)nv * sizeof(float)))
                return false;
        }
        return true;
    }
    return ds4_session_batch_read_logits(items, count, muse_session_logits);
}

static bool muse_family_batch_support_ok(const ds4_engine *e) {
    return e->support_kind == DS4_SUPPORT_DFLASH;
}

static void muse_family_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated, const ds4_batch_paths *paths) {
    (void)pos; (void)dense_updated;
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    g->win_logits_pending = false;
    if (!g->tp_attn && g->full_pos == g->pos) g->full_pos = g->pos + 1u;
    g->pos += 1u;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (!paths || !paths->decode_gpu_argmax)
#else
    if (!paths || paths->decode_logits != DS4_BATCH_LOGITS_FAMILY)
#endif
        s->logits_behind = paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING;
    s->spec_window.n = 0;
    ds4_spec_window_shadow_drop(&s->spec_window);
}

static int muse_family_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          const uint8_t *in, char *err, size_t errlen);

static int muse_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    if (ds4_session_is_cpu(s)) {
        snprintf(err, errlen, "Muse Spark sessions require Metal");
        return 1;
    }
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g) {
        snprintf(err, errlen, "Muse Spark graph is not initialized");
        return 1;
    }
    g->win_logits_pending = false;
    if (!s->checkpoint_valid || !g->valid || g->pos != (uint32_t)s->checkpoint.len ||
        !ds4_tokens_starts_with(prompt, &s->checkpoint) ||
        (s->logits_behind && prompt->len == s->checkpoint.len)) {
        muse_graph_reset(s);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
    }
    s->sync_start = s->checkpoint.len;
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    for (int i = s->checkpoint.len; i < prompt->len;) {
        if (ds4_session_cancelled(s)) {
            s->checkpoint_valid = g->valid && s->checkpoint.len > 0 && g->pos == (uint32_t)s->checkpoint.len;
            g->vis_spans = NULL; g->vis_span_count = 0;
            snprintf(err, errlen, "interrupted");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        const uint32_t remaining = (uint32_t)(prompt->len - i);
        const uint32_t count = remaining < g->prefill_cap ? remaining : g->prefill_cap;
        const bool last = count == remaining;
        ds4_helper_carried c;
        const bool carried = ds4_session_helper_take_carried(s, (uint32_t)i, count, g->layer_start, g->layer_end,
                                                             false, &c);
        const uint32_t chunk_first = carried ? c.first : g->layer_start;
        const bool chunk_ok = carried
            ? muse_family_stage_import_lower(s, c.first, (uint32_t)i, count, c.lower, err, errlen) == 0 &&
              muse_forward(g, s->engine, prompt->v + i, count, chunk_first, c.rows, NULL, last ? s->logits : NULL, NULL)
            : muse_forward(g, s->engine, prompt->v + i, count, chunk_first, NULL, NULL, last ? s->logits : NULL, NULL);
        if (!chunk_ok) {
            s->checkpoint_valid = false;
            g->valid = false;
            g->vis_spans = NULL; g->vis_span_count = 0;
            snprintf(err, errlen, "Muse Spark prefill failed at position %d", i);
            return 1;
        }
        for (uint32_t t = 0; t < count; t++) token_vec_push(&s->checkpoint, prompt->v[i + (int)t]);
        i += (int)count;
        s->checkpoint_valid = true;
        s->logits_behind = !last;
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
    }
    g->vis_spans = NULL; g->vis_span_count = 0;
    return 0;
}

static int muse_family_prefill_frontier(ds4_session *s, int start, int end) {
    const struct ds4_muse_graph *g = s->muse_graph;
    if (!g || !g->prefill_cap || start < 0 || end - start <= (int)g->prefill_cap) return 0;
    const int cap = (int)g->prefill_cap;
    return start + (end - start - 1) / cap * cap;
}

static bool muse_dflash_drafts(const ds4_session *s) {
    const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!g || !g->df.dw || !g->df_sel || g->win_rows < 2u || g->layer_start != 0u || g->tp_rank != 0u) return false;
    return s->distributed ? ds4_dist_session_dflash_supported(s->distributed, s) : g->layer_end + 1u == DS4_N_LAYER;
}

static bool muse_dflash_embed(void *ctx, ds4_gpu_tensor *x, const ds4_gpu_tensor *tokens, uint32_t n) {
    const ds4_engine *e = ctx;
    const ds4_tensor *t = e->weights.token_embd;
    return t && ds4_gpu_embed_tokens_quant_tensor(x, tokens, e->model.map, e->model.size, t->abs_offset, t->type,
                                                  DS4_N_VOCAB, n, DS4_N_EMBD) != 0;
}

static bool muse_dflash_head(void *ctx, ds4_gpu_tensor *logits, const ds4_gpu_tensor *rows, uint32_t n) {
    const ds4_engine *e = ctx;
    const ds4_tensor *t = e->weights.output;
    if (!t || n == 0u) return false;
    if (muse_rows_dense_ok(t, DS4_N_EMBD))
        return muse_rows_dense(logits, &e->model, t, DS4_N_EMBD, DS4_N_VOCAB, rows, n, false);
    return ds4_gpu_matmul_quant_tensor(logits, e->model.map, e->model.size, t->abs_offset, t->type,
                                       DS4_N_EMBD, DS4_N_VOCAB, rows, n) != 0;
}

typedef struct {
    ds4_session *s;
    uint32_t row0, n;
} muse_window_ctx;

static __thread const ds4_session *g_muse_held_arm_session;

static bool muse_w10_held_wanted(const ds4_session *s, uint32_t at, uint32_t n) {
    const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    const ds4_engine *e = s ? s->engine : NULL;
    return s && g_muse_held_arm_session == s && muse_w10_enabled() &&
           ds4_env_flag("DS4_MUSE_HELD", true) && !s->spec_sampling && !s->distributed &&
           g && g->valid && e && e->distributed.role == DS4_DISTRIBUTED_NONE &&
           !e->tp.active && g->tp_world == 0u && !e->ssd_streaming && !e->quality &&
           g->layer_start == 0u && g->layer_end + 1u == DS4_N_LAYER &&
           g->df.dw != NULL && g->win_rows >= 2u && g->held_tokens && g->held_argmax &&
           !g->steer.dirs && g->vis_span_count == 0u && !metal_graph_debug_any() &&
           !getenv("DS4_METAL_ENCODER_TIMELINE") && !getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS") &&
           !getenv("DS4_DFLASH_DUMP") && !getenv("DS4_SPEC_WINDOW_SPARE") &&
           n >= 2u && n <= g->win_rows && at + n <= g->ctx &&
           !(n == 2u && at + 2u < g->ctx);
}

static void muse_held_encode_next(ds4_session *s, uint32_t pos, uint32_t n, int first_token) {
    struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!g || g->pos != pos) return;
    muse_held_claim_owner(s, false);
    struct ds4_muse_graph *h = ds4_spec_held_begin(&s->spec_held, s, g, sizeof(*g));
    if (!h) return;
    const uint32_t prev_exact = ds4_gpu_verify_rows_exact();
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    h->df_verify = true;
    h->held_encode = true;
    const bool ok = muse_forward_ex(h, s->engine, NULL, n, h->layer_start, NULL, NULL, NULL, NULL, NULL);
    h->held_encode = false;
    h->df_verify = false;
    ds4_gpu_set_verify_rows_exact(prev_exact);
    (void)ds4_spec_held_end(&s->spec_held,
                            ok && h->held_tokens == g->held_tokens && h->held_argmax == g->held_argmax,
                            pos, n, first_token);
}

static bool muse_held_take(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    if (!s || !s->spec_held.cb || !tokens || n < 2u) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            ds4_spec_held_drop(&s->spec_held);
            return false;
        }
    }
    return ds4_spec_held_take(&s->spec_held, s, s->muse_graph, pos, n, tokens[0]);
}

static bool muse_held_stage(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n, int32_t *argmax) {
    struct ds4_muse_graph *g = s->muse_graph;
    int32_t ids[DS4_SPEC_WINDOW_MAX];
    if (!g || !g->held_tokens || !g->held_argmax || n > DS4_SPEC_WINDOW_MAX ||
        ds4_gpu_tensor_bytes(g->held_tokens) < (uint64_t)n * sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(g->held_argmax) < (uint64_t)n * sizeof(int32_t)) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    for (uint32_t i = 0; i < n; i++) ids[i] = tokens[i];
    bool ok = ds4_gpu_tensor_write(g->held_tokens, 0, ids, (uint64_t)n * sizeof(int32_t)) != 0;
    if (ok) ok = ds4_spec_held_commit(&s->spec_held);
    else ds4_spec_held_drop(&s->spec_held);
    ok = ok && ds4_gpu_synchronize() != 0 &&
         ds4_gpu_tensor_read(g->held_argmax, 0, argmax, (uint64_t)n * sizeof(int32_t)) != 0;
    for (uint32_t i = 0; ok && i < n; i++)
        if (argmax[i] < 0 || (uint32_t)argmax[i] >= DS4_N_VOCAB) ok = false;
    if (!ok) {
        g->pos = pos;
        if (g->full_pos > pos) g->full_pos = pos;
        g->valid = false;
        return false;
    }
    return true;
}

static bool muse_window_plain(void *vctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    muse_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_muse_graph *g = s->muse_graph;
    ds4_spec_held_drop(&s->spec_held);
    if (g) g->win_logits_pending = false;
    if (!g || g->pos != pos) {
        if (errlen) snprintf(err, errlen, "Muse Spark verify: a plain step at position %u with the graph at %u",
                             pos, g ? g->pos : 0u);
        return false;
    }
    const bool routed = s->distributed || g->tp_world >= 2u;
    g->df_lazy = !routed;
    const int rc = routed ? ds4_session_eval(s, token, err, errlen) : muse_family_decode(s, token, false, err, errlen);
    g->df_lazy = false;
    if (rc != 0) return false;
    *next = sample_argmax(s->logits, DS4_N_VOCAB);
    c->row0 = 0u;
    c->n = 0u;
    return true;
}

static bool muse_window_forward(void *vctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n,
                                int32_t *argmax) {
    muse_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_muse_graph *g = s->muse_graph;
    if (!muse_win_logits_flush(s)) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    if (!g || n == 0u || n > g->win_rows || g->pos != pos + row0 || (g->df.dw && row0 != 0u)) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    if (muse_w10_enabled() && muse_held_take(s, tokens, pos, n)) {
        if (!muse_held_stage(s, tokens, pos, n, argmax)) return false;
        c->row0 = row0;
        c->n = n;
        return true;
    }
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    g->df_verify = true;
    const bool ok = muse_forward_ex(g, s->engine, tokens, n, g->layer_start, NULL, NULL, NULL, NULL, argmax);
    g->df_verify = false;
    ds4_gpu_set_verify_rows_exact(0u);
    if (!ok) return false;
    c->row0 = row0;
    c->n = n;
    return true;
}

static bool muse_window_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    muse_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_muse_graph *g = s->muse_graph;
    (void)next;
    if (!g || !g->win_logits || kept == 0u || kept > ran || c->n == 0u || kept <= c->row0 || kept > c->row0 + c->n)
        return false;
    const uint32_t lrow = kept - 1u - c->row0;
    const bool defer_logits = g_muse_held_arm_session == s && muse_w10_enabled() && !s->spec_sampling &&
                              !s->distributed && s->engine && s->engine->distributed.role == DS4_DISTRIBUTED_NONE &&
                              g->tp_world == 0u && !s->engine->ssd_streaming && g->df.dw != NULL;
    if (defer_logits) {
        g->win_logits_pending = true;
        g->win_logits_row = lrow;
    } else {
        g->win_logits_pending = false;
        if (!ds4_gpu_tensor_read(g->win_logits, (uint64_t)lrow * DS4_N_VOCAB * sizeof(float),
                                 s->logits, (uint64_t)DS4_N_VOCAB * sizeof(s->logits[0])))
            return false;
    }
    g->pos = pos + kept;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = false;
    s->checkpoint_valid = true;
    if (!g->df.dw) return true;
    g->df_keep_pending = true;
    g->df_keep_pos = pos;
    g->df_keep_rows = kept;
    return true;
}

static bool muse_worker_run(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    struct ds4_muse_graph *g = s->muse_graph;
    (void)pos;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    const bool ran = muse_forward(g, s->engine, tokens, n, g->layer_start, NULL, NULL, NULL, NULL);
    ds4_gpu_set_verify_rows_exact(0u);
    return ran;
}

static bool muse_worker_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran) {
    struct ds4_muse_graph *g = s->muse_graph;
    (void)ran;
    g->pos = pos + kept;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = true;
    ds4_session_discard_deferred_logits(s);
    return true;
}

static int muse_family_worker_verify(ds4_session *s, const int *tokens, int n, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    if (!e || !e->tp.active || e->tp.rank == 0 || !g) return -2;
    return ds4_spec_tp_worker_verify(s, tokens, n, g->pos, g->ctx, DS4_SPEC_WINDOW_CHUNK, "Muse Spark",
                                     muse_worker_run, muse_worker_keep, err, errlen);
}

static bool muse_window_logits(void *vctx, uint32_t row, float *out) {
    muse_window_ctx *c = vctx;
    const struct ds4_muse_graph *g = c->s->muse_graph;
    if (!g || !g->win_logits || c->n == 0u || row < c->row0 || row >= c->row0 + c->n) return false;
    return ds4_gpu_tensor_read(g->win_logits, (uint64_t)(row - c->row0) * DS4_N_VOCAB * sizeof(float),
                               out, (uint64_t)DS4_N_VOCAB * sizeof(out[0])) != 0;
}

static bool muse_dflash_matmul_rows(ds4_gpu_tensor *out, const ds4_model *model, const ds4_tensor *weight,
                                    uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t n_rows) {
    if (!out || !model || !weight || !x || n_rows == 0u ||
        (weight->type != DS4_TENSOR_BF16 && weight->type != DS4_TENSOR_Q8_0))
        return false;
    if (weight->type == DS4_TENSOR_BF16)
        return ds4_gpu_core_matmul_bf16(out, model->map, model->size, weight->abs_offset,
                                        in_dim, out_dim, x, n_rows) != 0;
    return ds4_gpu_matmul_quant_tensor(out, model->map, model->size, weight->abs_offset,
                                       weight->type, in_dim, out_dim, x, n_rows) != 0;
}

static void muse_dflash_head_transform(const ds4_dflash_weights *dw, float *topv, uint32_t count) {
    if (dw->out_scale == 1.0f && dw->out_softcap == 0.0f) return;
    for (uint32_t i = 0; i < count; i++) {
        float v = topv[i] * dw->out_scale;
        if (dw->out_softcap > 0.0f) v = tanhf(v / dw->out_softcap) * dw->out_softcap;
        topv[i] = v;
    }
}

static bool muse_dflash_draft_pass_w10(ds4_session *s, const ds4_dflash_target *target, int first_token,
                                       uint32_t pos, uint32_t n, bool want_held, bool has_logits,
                                       float *topv, int32_t *topi, float *sel) {
    struct ds4_muse_graph *g = s->muse_graph;
    ds4_dflash_draft *d = &g->df;
    const ds4_dflash_weights *dw = d->dw;
    const ds4_model *dm = d->dm;
    const uint32_t E = dw->n_embd, kv = dw->n_head_kv * dw->head_dim, F = dw->n_ff;
    const uint32_t A = dw->n_head * dw->head_dim;
    const uint32_t groups = dw->has_conv && dw->conv_group ? E / dw->conv_group : 0u;
    if (n < 2u || n > dw->block_size || d->ctx_end != pos) return false;
    const uint32_t ctx_lo = ds4_dflash_context_start(d, pos);
    const uint32_t n_ctx = pos - ctx_lo;
    int32_t toks[DS4_DFLASH_MAX_BLOCK];
    toks[0] = first_token;
    for (uint32_t i = 1; i < n; i++) toks[i] = (int32_t)dw->mask_token;
    ds4_gpu_tensor *x = ds4_dflash_rows(d->x, 0, n, E);
    ds4_gpu_tensor *xn = ds4_dflash_rows(d->xn, 0, n, E);
    ds4_gpu_tensor *xc = ds4_dflash_rows(d->xc, 0, n, E);
    ds4_gpu_tensor *dyn = ds4_dflash_rows(d->dyn, 0, n, 4u * groups);
    ds4_gpu_tensor *q = ds4_dflash_rows(d->q, 0, n, A);
    ds4_gpu_tensor *bk = ds4_dflash_rows(d->bk, 0, n, kv);
    ds4_gpu_tensor *bv = ds4_dflash_rows(d->bv, 0, n, kv);
    ds4_gpu_tensor *attn = ds4_dflash_rows(d->attn, 0, n, A);
    ds4_gpu_tensor *sub = ds4_dflash_rows(d->sub, 0, n, E);
    ds4_gpu_tensor *gate = ds4_dflash_rows(d->gate, 0, n, F);
    ds4_gpu_tensor *up = ds4_dflash_rows(d->up, 0, n, F);
    ds4_gpu_tensor *mid = ds4_dflash_rows(d->mid, 0, n, F);
    ds4_gpu_tensor *tail = ds4_dflash_rows(d->x, 1, n - 1u, E);
    ds4_gpu_tensor *tail_n = ds4_dflash_rows(d->xn, 0, n - 1u, E);
    ds4_gpu_tensor *logits = ds4_dflash_rows(d->logits, 0, n - 1u, dw->vocab);
    ds4_gpu_tensor *selr = ds4_dflash_rows(d->sel, 0, n - 1u, dw->sel_rank);
    bool ok = x && xn && xc && dyn && q && bk && bv && attn && sub && gate && up && mid &&
              tail && tail_n && logits && selr &&
              (ds4_gpu_commands_active() != 0 || ds4_gpu_begin_commands() != 0) &&
              ds4_gpu_tensor_write(d->tokens, 0, toks, (uint64_t)n * sizeof(int32_t)) != 0;
    if (ok) ok = target->embed(target->ctx, x, d->tokens, n);
    for (uint32_t il = 0; ok && il < dw->n_layer; il++) {
        const ds4_dflash_layer_weights *l = &dw->layer[il];
        ok = ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->attn_norm->abs_offset, E, n, dw->eps) != 0 &&
             muse_dflash_matmul_rows(dyn, dm, l->attn_conv_proj, E, 4u * groups, xn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, xn, dyn, dm->map, dm->size,
                                        l->attn_conv_base->abs_offset, E, dw->conv_group, n, 0) != 0;
        if (ok) {
            if (n > 1u) ds4_gpu_core_mm_same_input(1);
            ok = muse_dflash_matmul_rows(q, dm, l->q, E, A, xc, n) &&
                 muse_dflash_matmul_rows(bk, dm, l->k, E, kv, xc, n) &&
                 muse_dflash_matmul_rows(bv, dm, l->v, E, kv, xc, n);
            if (n > 1u) ds4_gpu_core_mm_same_input(0);
        }
        ok = ok &&
             ds4_gpu_dflash_head_norm_rope_tensor(q, dm->map, dm->size,
                                                  l->q_norm->abs_offset, n, dw->n_head,
                                                  dw->head_dim, pos, dw->rope_theta, dw->eps, true) != 0 &&
             ds4_gpu_dflash_head_norm_rope_tensor(bk, dm->map, dm->size,
                                                  l->k_norm->abs_offset, n, dw->n_head_kv,
                                                  dw->head_dim, pos, dw->rope_theta, dw->eps, true) != 0 &&
             (d->use_flash
                  ? ds4_gpu_dflash_attention_flash_tensor(attn, q, bk, bv,
                                                          d->ring_k[il], d->ring_v[il],
                                                          n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                          d->ring_cap, pos, ctx_lo, n_ctx,
                                                          dw->window, false, d->kv_bf16)
                  : ds4_gpu_dflash_attention_tensor(attn, d->scores, q, bk, bv,
                                                    d->ring_k[il], d->ring_v[il],
                                                    n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                    d->ring_cap, pos, ctx_lo, n_ctx, dw->window)) != 0 &&
             muse_dflash_matmul_rows(sub, dm, l->o, A, E, attn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, sub, dyn, dm->map, dm->size,
                                        l->attn_conv_base->abs_offset, E, dw->conv_group, n, 1) != 0 &&
             ds4_gpu_add_tensor(x, x, xc, n * E) != 0;
        ok = ok &&
             ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->ffn_norm->abs_offset, E, n, dw->eps) != 0 &&
             muse_dflash_matmul_rows(dyn, dm, l->ffn_conv_proj, E, 4u * groups, xn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, xn, dyn, dm->map, dm->size,
                                        l->ffn_conv_base->abs_offset, E, dw->conv_group, n, 0) != 0;
        if (ok) {
            if (n > 1u) ds4_gpu_core_mm_same_input(1);
            ok = muse_dflash_matmul_rows(gate, dm, l->gate, E, F, xc, n) &&
                 muse_dflash_matmul_rows(up, dm, l->up, E, F, xc, n);
            if (n > 1u) ds4_gpu_core_mm_same_input(0);
        }
        ok = ok &&
             ds4_gpu_swiglu_tensor(mid, gate, up, n * F, 0.0f, 1.0f) != 0 &&
             muse_dflash_matmul_rows(sub, dm, l->down, F, E, mid, n) &&
             ds4_gpu_dflash_conv_tensor(xc, sub, dyn, dm->map, dm->size,
                                        l->ffn_conv_base->abs_offset, E, dw->conv_group, n, 1) != 0 &&
             ds4_gpu_add_tensor(x, x, xc, n * E) != 0;
    }
    const ds4_draft_head *dh = target->draft_head && target->draft_head->rows &&
        target->draft_head->q4 && target->draft_head->ids &&
        target->draft_head->n_rows >= dw->sel_top_k &&
        target->draft_head->n_rows <= dw->vocab ? target->draft_head : NULL;
    ds4_gpu_tensor *sub_logits = dh ? ds4_dflash_rows(d->logits, 0, n - 1u, dh->n_rows) : NULL;
    ok = ok &&
         ds4_gpu_rms_norm_weight_rows_tensor(tail_n, tail, dm->map, dm->size,
                                             dw->output_norm->abs_offset, E, n - 1u, dw->eps) != 0 &&
         (dh
              ? (sub_logits != NULL &&
                 ds4_gpu_core_matmul_q4_0_weights_tensor(sub_logits, dh->rows, E, dh->n_rows, tail_n, n - 1u) != 0 &&
                 ds4_gpu_dflash_topk_tensor(d->topv, d->topi, sub_logits, dh->n_rows,
                                            n - 1u, dw->sel_top_k) != 0)
              : (target->head(target->ctx, logits, tail_n, n - 1u) &&
                 ds4_gpu_dflash_topk_tensor(d->topv, d->topi, logits, dw->vocab,
                                            n - 1u, dw->sel_top_k) != 0)) &&
         muse_dflash_matmul_rows(selr, dm, dw->sel_hidden, E, dw->sel_rank, tail_n, n - 1u);
    ds4_gpu_tensor_free(sub_logits);
    ds4_gpu_tensor *views[] = { x, xn, xc, dyn, q, bk, bv, attn, sub, gate, up, mid,
                                tail, tail_n, logits, selr };
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) ds4_gpu_tensor_free(views[i]);

    if (ok && want_held) {
        ok = ds4_gpu_flush_commands() != 0;
        bool logits_ok = true;
        if (ok && has_logits) logits_ok = muse_win_logits_flush_unwaited(s);
        if (ok && logits_ok) muse_held_encode_next(s, pos, n, first_token);
        if (ok) {
            if (!s->spec_held.cb && ds4_gpu_commands_active()) {
                if (ds4_gpu_end_commands() == 0) ok = false;
            } else {
                if (ds4_gpu_wait_committed() == 0) ok = false;
            }
        }
        if (!logits_ok) ok = false;
        if (!ok) {
            ds4_spec_held_drop(&s->spec_held);
            (void)ds4_gpu_synchronize();
            (void)muse_win_logits_flush(s);
        }
    } else if (ok && has_logits) {
        ok = ds4_gpu_end_commands_overlapped() != 0;
        const bool logits_ok = ok && muse_win_logits_flush_unwaited(s);
        if (ds4_gpu_wait_committed() == 0) ok = false;
        if (!logits_ok) ok = false;
        if (!ok) {
            (void)ds4_gpu_synchronize();
            (void)muse_win_logits_flush(s);
        }
    } else if (ok) {
        ok = ds4_gpu_end_commands() != 0;
    } else {
        (void)ds4_gpu_synchronize();
        (void)muse_win_logits_flush(s);
    }

    if (ok) {
        const uint64_t k = dw->sel_top_k;
        ok = ds4_gpu_tensor_read(d->topv, 0, topv, (n - 1u) * k * sizeof(float)) != 0 &&
             ds4_gpu_tensor_read(d->topi, 0, topi, (n - 1u) * k * sizeof(int32_t)) != 0 &&
             ds4_gpu_tensor_read(d->sel, 0, sel,
                                 (uint64_t)(n - 1u) * dw->sel_rank * sizeof(float)) != 0;
        if (ok && dh) {
            const uint64_t total = (uint64_t)(n - 1u) * k;
            for (uint64_t j = 0; j < total; j++) {
                const int32_t idx = topi[j];
                if (idx >= 0 && (uint32_t)idx < dh->n_rows) topi[j] = dh->ids[idx];
            }
        }
    }
    if (!ok) ds4_spec_held_drop(&s->spec_held);
    if (ok) muse_dflash_head_transform(dw, topv, (n - 1u) * dw->sel_top_k);
    return ok;
}

static uint32_t muse_dflash_draft_at(ds4_session *s, int parent, uint32_t at, int *drafts, uint32_t max) {
    struct ds4_muse_graph *g = s->muse_graph;
    const ds4_dflash_weights *dw = g ? g->df.dw : NULL;
    if (!dw) {
        (void)muse_win_logits_flush(s);
        return 0;
    }
    const uint32_t block = max + 1u < dw->block_size ? max + 1u : dw->block_size;
    if (max == 0u || block < 2u || ds4_session_dflash_settle(s) != 0) {
        (void)muse_win_logits_flush(s);
        return 0;
    }
    const bool behind = g->df_behind != 0u || g->df_keep_pending;
    if (behind) {
        if (!((ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0) &&
              muse_keep_flush_in_cb(g) && muse_ring_catch_up(g))) {
            (void)ds4_gpu_synchronize();
            (void)muse_win_logits_flush(s);
            return 0;
        }
    }
    if (g->df.ctx_end != at) {
        if (behind && ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
        (void)muse_win_logits_flush(s);
        return 0;
    }
    float topv[DS4_DFLASH_MAX_BLOCK * DS4_DFLASH_MAX_TOPK];
    int32_t topi[DS4_DFLASH_MAX_BLOCK * DS4_DFLASH_MAX_TOPK];
    const ds4_dflash_target target = {
        .ctx = s->engine,
        .embed = muse_dflash_embed,
        .head = muse_dflash_head,
        .draft_head = muse_draft_head_sub(s->engine),
    };
    const bool want_held = muse_w10_held_wanted(s, at, block);
    const bool has_logits = g->win_logits_pending;
    const bool pass_ok = (muse_w10_enabled() && (want_held || has_logits) && !getenv("DS4_DFLASH_DUMP"))
        ? muse_dflash_draft_pass_w10(s, &target, parent, at, block, want_held, has_logits, topv, topi, g->df_sel)
        : (muse_win_logits_flush(s) &&
           ds4_dflash_draft_pass(&g->df, &target, parent, at, block, topv, topi, g->df_sel));
    if (!pass_ok) {
        static bool said;
        if (!said) fprintf(stderr, "ds4: Muse Spark's DFlash draft pass failed at position %u; the step runs plain\n", at);
        said = true;
        return 0;
    }
    ds4_dflash_draft_select(&g->df, parent, block - 1u, topv, topi, g->df_sel, drafts, NULL);
    ds4_dflash_dump_picks(at, drafts, block - 1u);
    return block - 1u;
}

static uint32_t muse_window_draft(void *vctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts,
                                  uint32_t max) {
    const muse_window_ctx *c = vctx;
    return n ? muse_dflash_draft_at(c->s, next_tokens[n - 1u], pos + n, drafts, max) : 0u;
}

static int muse_window_step(ds4_session *s, const ds4_spec_sampling *sp, int first_token, int *accepted,
                            int accepted_cap, char *err, size_t errlen) {
    struct ds4_muse_graph *g = s->muse_graph;
    if (sp || !muse_w10_enabled() || !muse_dflash_drafts(s) || s->engine->ssd_streaming)
        ds4_spec_held_drop(&s->spec_held);
    if (!muse_dflash_drafts(s)) {
        if (!muse_win_logits_flush(s)) return -1;
        return ds4_spec_window_step(s, NULL, NULL, 0, 0, 0, NULL, first_token, accepted, accepted_cap, err, errlen);
    }
    if (s->engine->ssd_streaming) {
        if (!muse_win_logits_flush(s)) return -1;
        int toks[DS4_DFLASH_MAX_BLOCK] = {first_token};
        const uint32_t pos = (uint32_t)s->checkpoint.len;
        const uint32_t remain = pos < g->ctx ? g->ctx - pos : 0;
        const uint32_t cap = (uint32_t)accepted_cap < remain ? (uint32_t)accepted_cap : remain;
        const double started = now_sec();
        const uint32_t proposals = cap > 1u ?
            muse_dflash_draft_at(s, first_token, pos, toks + 1, cap - 1u) : 0;
        const uint32_t limit = ds4_spec_block_rows(s, toks, 1u + proposals);
        const uint32_t rows = limit ? limit : 1u;
        const double checking = now_sec();
        const int keep = ds4_spec_check_steps(s, toks, rows, accepted, err, errlen);
        if (keep > 0 && rows > 1u) {
            s->spec_window.cycles++;
            s->spec_window.drafted += rows - 1u;
            s->spec_window.kept += (uint32_t)keep - 1u;
            s->spec_window.draft_s += checking - started;
            s->spec_window.verify_s += now_sec() - checking;
        } else if (keep > 0) {
            s->spec_window.plain++;
        }
        return keep;
    }
    muse_window_ctx c = { .s = s };
    const bool ranks = g->tp_world >= 2u;
    const ds4_spec_window_ops ops = {
        .chunk = g->win_rows,
        .steps_alone = true,
        .by_cost = true,
        .block_drafts = true,
        .pipeline = s->distributed != NULL,
        .guard = true,
        .ranks = ranks,
        .plain = muse_window_plain,
        .forward = muse_window_forward,
        .keep = muse_window_keep,
        .draft = muse_window_draft,
        .logits = muse_window_logits,
    };
    const uint32_t rows = g->df.dw->block_size < g->win_rows ? g->df.dw->block_size : g->win_rows;
    const ds4_session *prev_arm = g_muse_held_arm_session;
    g_muse_held_arm_session = (sp == NULL && muse_w10_enabled()) ? s : NULL;
    const int rc = ds4_spec_window_step(s, &ops, &c, g->pos, g->ctx, rows, sp, first_token, accepted, accepted_cap,
                                        err, errlen);
    g_muse_held_arm_session = prev_arm;
    if (!muse_win_logits_flush(s)) {
        if (rc >= 0 && errlen) snprintf(err, errlen, "Muse Spark verify: flushing deferred logits failed");
        s->checkpoint_valid = false;
        return -1;
    }
    return rc;
}

typedef struct {
    muse_window_ctx ctx;
    ds4_spec_greedy_round round;
    int32_t argmax[DS4_SPEC_WINDOW_MAX];
    uint32_t done;
    uint64_t shared_rows;
    double target_s;
    bool via_eval_batch;
} muse_wide_member;

typedef struct {
    muse_wide_member *member;
    uint32_t rows;
} muse_wide_span;

static bool muse_wide_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    muse_window_ctx *c = vctx;
    ds4_session *s = c->s;
    struct ds4_muse_graph *g = s->muse_graph;
    (void)next;
    if (!g || !g->win_logits || kept == 0u || kept > ran || ran > g->win_rows) return false;
    if (!ds4_gpu_tensor_read(g->win_logits, (uint64_t)(kept - 1u) * DS4_N_VOCAB * sizeof(float),
                             s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float)))
        return false;
    if (!g->tp_attn && g->full_pos == pos) g->full_pos = pos + kept;
    else if (g->full_pos > pos + kept) g->full_pos = pos + kept;
    g->pos = pos + kept;
    s->logits_behind = false;
    s->checkpoint_valid = true;
    if (s->engine && s->engine->tp.active && s->engine->tp.rank == 0 && kept < ran &&
        !ds4_tp_send_rewind(s->engine->tp.ctx, s->tp_session_id, (int)(pos + kept)))
        return false;
    if (!g->df.dw) return true;
    const bool committed = (ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0) &&
                           ds4_dflash_draft_commit(&g->df, pos, 0, kept);
    if (committed) return ds4_gpu_end_commands() != 0;
    (void)ds4_gpu_synchronize();
    return false;
}

static bool muse_wide_group(struct ds4_muse_graph *o, ds4_engine *e, const muse_wide_span *spans,
                            uint32_t n_spans, uint32_t rows) {
    const ds4_model *mdl = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    const bool tp = e->tp.active && o->tp_world >= 2u;
    struct ds4_muse_graph *holder = muse_batch_holder(e, o);
    struct ds4_muse_graph *g[DS4_TP_BATCH_MAX_ROWS];
    uint32_t pos[DS4_TP_BATCH_MAX_ROWS];
    uint32_t cap_row[DS4_TP_BATCH_MAX_ROWS];
    int32_t ids[DS4_TP_BATCH_MAX_ROWS];
    ds4_tp_batch_item wire[DS4_TP_BATCH_MAX_ROWS];
    uint32_t span_row0[DS4_SESSION_BATCH_ROWS];
    uint32_t span_len[DS4_SESSION_BATCH_ROWS];
    muse_row_views rv[DS4_TP_BATCH_MAX_ROWS];
    memset(rv, 0, sizeof(rv));
    if (n_spans == 0u || n_spans > DS4_SESSION_BATCH_ROWS || rows == 0u ||
        rows > DS4_TP_BATCH_MAX_ROWS || rows > o->prefill_cap)
        return false;
    if (tp && rows <= n_spans) {
        ds4_decode_item one_items[DS4_SESSION_BATCH_ROWS];
        for (uint32_t u = 0; u < n_spans; u++) {
            muse_wide_member *m = spans[u].member;
            if (spans[u].rows != 1u || m->round.rows != 1u) return false;
            one_items[u] = (ds4_decode_item){ m->ctx.s, m->round.tokens[0] };
        }
        char berr[160] = "";
        if (ds4_sessions_eval_batch(one_items, (int)n_spans, berr, sizeof(berr)) != 0) return false;
        const uint64_t v_bytes = (uint64_t)V * sizeof(float);
        for (uint32_t u = 0; u < n_spans; u++) {
            muse_wide_member *m = spans[u].member;
            ds4_session *s = m->ctx.s;
            m->argmax[0] = ds4_session_argmax(s);
            if (m->argmax[0] < 0) return false;
            if (s->batch_argmax_valid) {
                if (!holder || !holder->batch_logits ||
                    !ds4_gpu_tensor_read(holder->batch_logits, (uint64_t)u * v_bytes, s->logits, v_bytes))
                    return false;
                ds4_session_publish_batch_host_logits(s);
            }
        }
        return true;
    }
    uint32_t row = 0;
    for (uint32_t u = 0; u < n_spans; u++) {
        muse_wide_member *m = spans[u].member;
        struct ds4_muse_graph *mg = m->ctx.s->muse_graph;
        span_row0[u] = row;
        span_len[u] = spans[u].rows;
        for (uint32_t j = 0; j < spans[u].rows; j++) {
            g[row] = mg;
            pos[row] = m->round.pos + m->done + j;
            cap_row[row] = m->done + j;
            ids[row] = m->round.tokens[m->done + j];
            wire[row] = (ds4_tp_batch_item){ .session_id = m->ctx.s->tp_session_id, .token = ids[row] };
            row++;
        }
    }
    if (tp && !ds4_tp_send_eval_batch(e->tp.ctx, wire, rows)) return false;
    ds4_gpu_tensor *tokens = ds4_gpu_tensor_view(o->tokens, 0, (uint64_t)rows * sizeof(int32_t));
    bool ok = row == rows && tokens && ds4_gpu_tensor_write(o->tokens, 0, ids, (uint64_t)rows * sizeof(int32_t)) != 0;
    for (uint32_t r = 0; ok && r < rows; r++) ok = muse_row_views_make(&rv[r], o, r);
    const uint32_t prev_verify_exact = ds4_gpu_verify_rows_exact();
    if (!muse_attn_fused_enabled() && rows > prev_verify_exact) ds4_gpu_set_verify_rows_exact(rows);
    ds4_gpu_set_verify_concurrent(1);
#if defined(__APPLE__)
    const uint32_t tp_exec = tp ? muse_family_batch_checked_descriptor(NULL, (int)rows, e) : 0u;
    const bool session_batch_mode = tp &&
        !ds4_tp_batch_coherent_gates_wanted(NULL, (int)rows, e, NULL, tp_exec);
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(1);
#endif
    ok = ok && ds4_gpu_wait_committed() != 0 && ds4_gpu_begin_commands() != 0;
    for (uint32_t u = 0; ok && u < n_spans; u++) {
        muse_wide_member *m = spans[u].member;
        struct ds4_muse_graph *mg = m->ctx.s->muse_graph;
        if (m->done == 0u && mg->df_keep_pending) ok = muse_keep_flush_in_cb(mg);
        if (ok && m->done == 0u && mg->df_behind != 0u) ok = muse_ring_catch_up(mg);
    }
    const bool tp_window = ok && muse_tp_window_wanted(o, false, rows);
    if (tp_window && !muse_tp_window_begin(o, rows, 0u)) ok = false;
    ok = ok && ds4_gpu_embed_tokens_quant_tensor(o->a, tokens, mdl->map, mdl->size, w->token_embd->abs_offset,
                                                 w->token_embd->type, V, rows, E) &&
         ds4_gpu_rms_norm_plain_rows_tensor(o->x, o->a, E, rows, DS4_RMS_EPS);
    ds4_gpu_tensor *x = o->x, *x2 = o->x2;
    const uint32_t flush_every = o->tp_world ? 0u : muse_rows_flush_every();
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        ok = muse_rows_layer(o, g, pos, rv, rows, span_row0, span_len, n_spans, e, il, x, x2);
        ds4_gpu_tensor *t = x;
        x = x2;
        x2 = t;
        for (uint32_t r = 0; ok && r < rows; r++)
            if (g[r]->df.dw && g[r]->tp_rank == 0u)
                ok = ds4_dflash_draft_capture(&g[r]->df, il, x == o->x ? rv[r].x : rv[r].x2, 1u, cap_row[r], 1u);
        if (ok && il + 1u < DS4_N_LAYER && ds4_core_commit_after(il, 0u, flush_every))
            ok = ds4_gpu_commit_point() != 0;
    }
    ok = ok && ds4_gpu_rms_norm_weight_rows_tensor(o->a, x, mdl->map, mdl->size, w->output_norm->abs_offset,
                                                   E, rows, DS4_RMS_EPS) &&
         muse_rows_dense(holder->batch_logits, mdl, w->output, E, V, o->a, rows, false) &&
         ds4_gpu_muse_logit_softcap_tensor(holder->batch_logits, (uint64_t)rows * V,
                                           g_ds4_shape.logit_scale, g_ds4_shape.logit_softcap) &&
         ds4_gpu_rows_argmax_tensor(holder->batch_argmax, holder->batch_logits, V, rows);
    const uint64_t v_bytes = (uint64_t)V * sizeof(float);
    for (uint32_t u = 0; ok && u < n_spans; u++) {
        const muse_wide_member *m = spans[u].member;
        struct ds4_muse_graph *mg = m->ctx.s->muse_graph;
        ds4_gpu_tensor *dst = m->round.rows == 1u ? mg->logits : mg->win_logits;
        ok = ds4_gpu_tensor_copy(dst, (uint64_t)m->done * v_bytes, holder->batch_logits,
                                 (uint64_t)span_row0[u] * v_bytes, (uint64_t)span_len[u] * v_bytes) != 0;
        if (ok && m->round.rows == 1u && mg->df.dw && !mg->df.defer_commit)
            ok = ds4_dflash_draft_commit(&mg->df, m->round.pos, 0, 1);
    }
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else (void)ds4_gpu_synchronize();
    if (tp_window && !muse_tp_window_end()) ok = false;
#if defined(__APPLE__)
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(0);
#endif
    ds4_gpu_set_verify_concurrent(0);
    ds4_gpu_set_verify_rows_exact(prev_verify_exact);
    if (tp) {
        char ack_err[160] = "";
        if (!ds4_tp_leader_wait_command_ack(e->tp.ctx, 0, "spec wide batch", ack_err, sizeof(ack_err))) ok = false;
    }
    int32_t winners[DS4_TP_BATCH_MAX_ROWS];
    ok = ok && ds4_gpu_tensor_read(holder->batch_argmax, 0, winners, (uint64_t)rows * sizeof(int32_t)) != 0;
    for (uint32_t u = 0; ok && u < n_spans; u++) {
        muse_wide_member *m = spans[u].member;
        ds4_session *s = m->ctx.s;
        memcpy(m->argmax + m->done, winners + span_row0[u], (size_t)span_len[u] * sizeof(int32_t));
        if (m->round.rows == 1u)
            ok = ds4_gpu_tensor_read(s->muse_graph->logits, 0, s->logits, v_bytes) != 0;
    }
    for (uint32_t r = 0; r < rows; r++) muse_row_views_free(&rv[r]);
    ds4_gpu_tensor_free(tokens);
    return ok;
}

static int muse_family_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                       ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                       char *err, size_t errlen) {
    muse_held_claim_owner(NULL, false);
    if (items && count >= 2 && count <= (int)DS4_SESSION_BATCH_ROWS) {
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (!s) continue;
            if (s->spec_held.cb) ds4_spec_held_drop(&s->spec_held);
            if (!muse_win_logits_flush(s)) return 1;
        }
    }
    const uint32_t want_world = e && e->tp.active && e->tp.ctx ? ds4_tp_world(e->tp.ctx) : 0u;
    if (!items || !e || !accepted || !n_accepted || count < 2 || count > (int)DS4_SESSION_BATCH_ROWS || stride < 1 ||
        e->backend != DS4_BACKEND_METAL || e->ssd_streaming ||
        (e->tp.active && (e->tp.rank != 0 || want_world < 2u || !ds4_env_flag("DS4_MUSE_TP_BATCH", true))) ||
        e->distributed.role != DS4_DISTRIBUTED_NONE || metal_graph_debug_any() ||
        !ds4_env_flag("DS4_MUSE_SPEC_WIDE", true) || !ds4_env_flag("DS4_METAL_MUSE_BATCH_ROWS", true) ||
        !muse_engine_drafts(e) || muse_rows_weights_why(e) != NULL)
        return DS4_BATCH_ROWS_REFUSED;
    const struct ds4_muse_graph *g0 = items[0].session ? items[0].session->muse_graph : NULL;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
        if (!s || s->engine != e || s->distributed || ds4_session_is_cpu(s) || !s->checkpoint_valid ||
            s->spec_sampling || s->spec_next_held || s->spec_held.cb ||
            !g || !g->valid || g->pos != (uint32_t)s->checkpoint.len || g->pos >= g->ctx ||
            g->tp_world != want_world ||
            (want_world && (g->tp_rank != 0u || !g->tp_out || !g->tp_in || !g->tp_bounce_out ||
                            !g->tp_bounce_in || !g->tp_sum || !g0 || g->tp_attn != g0->tp_attn ||
                            g->tp_kv0 != g0->tp_kv0 || g->tp_nkv != g0->tp_nkv ||
                            g->tp_first != g0->tp_first || g->tp_count != g0->tp_count)) ||
            g->layer_start != 0u || g->layer_end + 1u != DS4_N_LAYER ||
            !muse_dflash_drafts(s) || !g->win_logits || g->win_rows < 2u || g->df.feat_cap < 2u)
            return DS4_BATCH_ROWS_REFUSED;
        for (int k = 0; k < i; k++)
            if (items[k].session == s) return DS4_BATCH_ROWS_REFUSED;
    }
    const char *why = NULL;
    struct ds4_muse_graph *o = muse_rows_owner_for(items, count, e, 2u, DS4_TP_BATCH_MAX_ROWS, true, &why);
    if (!o) return DS4_BATCH_ROWS_REFUSED;
    const uint32_t R = o->prefill_cap < DS4_TP_BATCH_MAX_ROWS ? o->prefill_cap : DS4_TP_BATCH_MAX_ROWS;
    muse_wide_member members[DS4_SESSION_BATCH_ROWS] = {0};
    uint32_t max_win_rows = 1u;
    const uint32_t fair_rows = (uint32_t)count > 0u && R >= 2u * (uint32_t)count
        ? R / (uint32_t)count : 2u;
    for (int i = 0; i < count; i++) {
        muse_wide_member *m = &members[i];
        ds4_session *s = items[i].session;
        const struct ds4_muse_graph *g = s->muse_graph;
        m->ctx.s = s;
        uint32_t win_rows = g->df.dw->block_size < g->win_rows ? g->df.dw->block_size : g->win_rows;
        if (g->df.feat_cap < win_rows) win_rows = g->df.feat_cap;
        if (DS4_SPEC_WINDOW_CHUNK < win_rows) win_rows = DS4_SPEC_WINDOW_CHUNK;
        if (fair_rows < win_rows) win_rows = fair_rows;
        if (want_world && R < win_rows) win_rows = R;
        if (win_rows > max_win_rows) max_win_rows = win_rows;
        const ds4_spec_window_ops ops = {
            .chunk = win_rows,
            .steps_alone = true,
            .by_cost = true,
            .block_drafts = true,
            .guard = true,
            .keep = muse_wide_keep,
            .draft = muse_window_draft,
        };
        ds4_spec_greedy_prepare(s, &ops, &m->ctx, items[i].token, g->pos, g->ctx, win_rows, stride, &m->round);
    }
    bool ok = true;
    uint32_t native_groups = 0, native_proposals = 0, remaining = 0;
    for (int i = 0; i < count; i++) remaining += members[i].round.rows;
    if (want_world && remaining <= (uint32_t)count) return DS4_BATCH_ROWS_REFUSED;
    for (int first = 0; ok && first < count;) {
        const uint32_t limit = (remaining == R + 1u && (!want_world || R > max_win_rows)) ? R - 1u : R;
        muse_wide_span spans[DS4_SESSION_BATCH_ROWS];
        uint32_t rows = 0, n = 0, proposals = 0;
        for (int i = first; i < count && rows < limit; i++) {
            muse_wide_member *m = &members[i];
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
            spans[n++] = (muse_wide_span){ m, take };
            rows += take;
            if (m->round.rows > 1u) proposals += take - (m->done == 0u ? 1u : 0u);
        }
        if (n == 0u) { ok = false; break; }
        const bool via_eval_batch = want_world && rows <= n;
        const double started = now_sec();
        ok = muse_wide_group(o, e, spans, n, rows);
        const double elapsed = now_sec() - started;
        remaining -= rows;
        if (ok && n > 1u) {
            native_groups++;
            native_proposals += proposals;
        }
        for (uint32_t u = 0; ok && u < n; u++) {
            muse_wide_member *m = spans[u].member;
            if (n > 1u) m->shared_rows |= ((UINT64_C(1) << spans[u].rows) - 1u) << m->done;
            m->done += spans[u].rows;
            m->round.forwards++;
            m->target_s += elapsed;
            if (via_eval_batch) m->via_eval_batch = true;
        }
        while (ok && first < count && members[first].done == members[first].round.rows) first++;
    }
    uint32_t kept = 0, native_kept = 0;
    for (int i = 0; ok && i < count; i++) {
        muse_wide_member *m = &members[i];
        ds4_session *s = m->ctx.s;
        struct ds4_muse_graph *g = s->muse_graph;
        uint32_t win_rows = g->df.dw->block_size < g->win_rows ? g->df.dw->block_size : g->win_rows;
        if (g->df.feat_cap < win_rows) win_rows = g->df.feat_cap;
        if (DS4_SPEC_WINDOW_CHUNK < win_rows) win_rows = DS4_SPEC_WINDOW_CHUNK;
        const ds4_spec_window_ops ops = {
            .chunk = win_rows,
            .steps_alone = true,
            .by_cost = true,
            .block_drafts = true,
            .guard = true,
            .keep = muse_wide_keep,
            .draft = muse_window_draft,
        };
        if (m->round.rows == 1u && !m->via_eval_batch) {
            if (!g->tp_attn && g->full_pos == g->pos) g->full_pos = g->pos + 1u;
            g->pos += 1u;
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
            muse_discard_draft_context(items[i].session);
            items[i].session->checkpoint_valid = false;
        }
        if (err && errlen && !err[0]) snprintf(err, errlen, "Muse Spark DFlash packed verify failed");
        return 1;
    }
    if (getenv("DS4_METAL_SESSION_BATCH_LOG"))
        fprintf(stderr, "ds4: Muse Spark DFlash packed verify members=%d native_groups=%u native_proposals=%u "
                        "kept=%u native_kept=%u\n", count, native_groups, native_proposals, kept, native_kept);
    return 0;
}

static int muse_family_draft_tokens(ds4_engine *e) {
    return muse_engine_drafts(e) ? (int)e->dflash_weights.block_size - 1 : 0;
}

static int muse_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                    bool ignore_eos, ds4_think_mode think_mode, int *accepted,
                                    int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token; (void)ignore_eos; (void)think_mode;
    return muse_window_step(s, NULL, first_token, accepted, accepted_cap, err, errlen);
}

static int muse_family_verify(ds4_session *s, int first_token, int max_tokens, int eos_token,
                              float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token;
    const ds4_spec_sampling sp = {
        .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
    };
    return muse_window_step(s, &sp, first_token, accepted, accepted_cap, err, errlen);
}

static ds4_steering *muse_family_steering(ds4_session *s) {
    return s->muse_graph ? &s->muse_graph->steer : NULL;
}

static int muse_family_set_power(ds4_session *s, int power_percent) {
    (void)s;
    if (power_percent == 100) return 0;
    fprintf(stderr, "ds4: session power throttling is not supported for Muse Spark\n");
    return 1;
}

static int muse_family_stage_set_position(ds4_session *s, uint32_t pos) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (g) g->win_logits_pending = false;
    if (!g || !g->valid || pos > g->ctx || (pos + 1u != g->pos && pos != g->pos + 1u)) return 1;
    g->pos = pos;
    if (g->full_pos > pos) g->full_pos = pos;
    return 0;
}

static ds4_dflash_draft *muse_family_dflash(const ds4_session *s) {
    struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    return g && g->df.dw ? &g->df : NULL;
}

static int muse_family_verify_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                                     char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (g) g->win_logits_pending = false;
    if (!g || !toks || keep < 1u || keep > rows || g->pos != pos + rows ||
        s->checkpoint.len != (int)(pos + rows)) {
        if (errlen) snprintf(err, errlen, "Muse Spark verify commit: %u of %u rows at %u is not the verify this "
                                          "stage ran", keep, rows, pos);
        s->checkpoint_valid = false;
        return 1;
    }
    g->pos = pos + keep;
    if (g->full_pos > g->pos) g->full_pos = g->pos;
    s->logits_behind = true;
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    return 0;
}

static int muse_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                             uint32_t layer_start, uint32_t layer_end, const float *input_hc, float *output_hc,
                             bool output_logits, float *logits, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (g) g->win_logits_pending = false;
    (void)pos0;
    if (n_tokens > g->win_rows || (output_logits && !logits)) {
        if (errlen) snprintf(err, errlen, "Muse Spark verify of %u rows: this stage verifies at most %u", n_tokens,
                             g->win_rows);
        return 1;
    }
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    const bool submit_head = g->verify_head_submit && output_logits && input_hc && !output_hc &&
                             !ds4_gpu_commands_active();
    const bool ok = muse_forward(g, s->engine, tokens, n_tokens, layer_start, input_hc, output_hc,
                                 NULL, submit_head ? logits : NULL) &&
                    (!output_logits || submit_head || muse_head_rows(g, s->engine, n_tokens, logits, false));
    ds4_gpu_set_verify_rows_exact(0u);
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    if (!ok) {
        if (errlen) snprintf(err, errlen, "Muse Spark verify of %u rows failed at layers %u:%u", n_tokens,
                             layer_start, layer_end);
        g->valid = false;
        return 1;
    }
    return 0;
}

static int muse_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g) {
        if (errlen) snprintf(err, errlen, "Muse Spark graph is not initialized");
        return 1;
    }
    g->win_logits_pending = false;
    const bool upper = input_hc && layer_start > g->layer_start && layer_start <= g->layer_end &&
                       layer_end == g->layer_end;
    if ((layer_start != g->layer_start && !upper) || layer_end != g->layer_end) {
        if (errlen) snprintf(err, errlen, "requested Muse Spark layer slice %u:%u does not match loaded slice %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        s->checkpoint_valid = false;
        return 1;
    }
    if (pos0 == 0u && !s->checkpoint_valid) muse_graph_reset(s);
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen, "Muse Spark layer-slice position mismatch: have %u want %u", g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (n_tokens == 0) {
        if (errlen) snprintf(err, errlen, "Muse Spark layer-slice chunk is empty");
        return 1;
    }
    if (ds4_session_stage_verifies(s, n_tokens))
        return ds4_session_stage_verify(s, tokens, n_tokens, pos0, layer_start, layer_end, input_hc, output_hc,
                                        output_logits, logits, err, errlen);
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    const uint64_t E = DS4_N_EMBD;
    bool ok = true;
    for (uint32_t done = 0; ok && done < n_tokens;) {
        const uint32_t count = n_tokens - done < g->prefill_cap ? n_tokens - done : g->prefill_cap;
        const bool last = done + count == n_tokens;
        ok = muse_forward(g, s->engine, tokens + done, count, layer_start,
                          input_hc ? input_hc + (uint64_t)done * E : NULL,
                          output_hc ? output_hc + (uint64_t)done * E : NULL,
                          last && output_logits ? logits : NULL, NULL);
        done += count;
    }
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    if (!ok) {
        if (errlen) snprintf(err, errlen, "Muse Spark layer-slice forward failed at layers %u:%u", layer_start, layer_end);
        s->checkpoint_valid = false;
        g->valid = false;
        return 1;
    }
    ds4_session_slice_commit_timeline(s, tokens, n_tokens);
    return 0;
}

static int muse_family_stage_reset(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
    if (s->muse_graph) muse_graph_reset(s);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    return 0;
}

static int muse_family_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                   float *logits, char *err, size_t errlen) {
    struct ds4_muse_graph *g = s->muse_graph;
    const uint64_t E = DS4_N_EMBD;
    if (!g || hidden_dim != E) {
        if (errlen) snprintf(err, errlen, "Muse Spark output head: %s", g ? "the stream row is not n_embd wide" : "no graph");
        return 1;
    }
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->x, 0, E * sizeof(float));
    const bool ok = row && ds4_gpu_tensor_write(g->x, 0, last_hc, E * sizeof(float)) && muse_head(g, s->engine, row, logits);
    if (row) ds4_gpu_tensor_free(row);
    if (!ok) {
        if (errlen) snprintf(err, errlen, "Muse Spark output-head evaluation failed");
        return 1;
    }
    return 0;
}

static uint32_t muse_payload_layer_rows(const struct ds4_muse_graph *g, uint32_t il, uint32_t rows) {
    return ds4_muse_layer_is_sliding(il) && rows > g->ring_cap ? g->ring_cap : rows;
}

static uint64_t muse_payload_head_bytes(const struct ds4_muse_graph *g, uint32_t il, uint32_t rows) {
    return (uint64_t)muse_payload_layer_rows(g, il, rows) * DS4_N_HEAD_DIM * sizeof(uint16_t);
}

static bool muse_owns_head(const struct ds4_muse_graph *g, uint32_t h) {
    return !g->tp_attn || (h >= g->tp_kv0 && h - g->tp_kv0 < g->tp_nkv);
}

static uint32_t muse_cache_index(const struct ds4_muse_graph *g, uint32_t h) {
    return g->tp_attn && !g->cache_whole ? h - g->tp_kv0 : h;
}

static int muse_payload_head_io(FILE *fp, ds4_gpu_tensor *cache, const struct ds4_muse_graph *g, uint32_t il,
                                uint32_t rows, uint32_t h, bool write, uint8_t *buf, uint64_t *remaining,
                                char *err, size_t errlen) {
    const uint64_t row_bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t);
    const uint32_t cap = muse_cache_rows(g, il), n = muse_payload_layer_rows(g, il, rows);
    const uint32_t first = ds4_muse_layer_is_sliding(il) ? (rows - n) % cap : 0u;
    const uint64_t head_off = (uint64_t)muse_cache_index(g, h) * cap * row_bytes;
    const uint32_t tail = first + n <= cap ? n : cap - first;
    const uint64_t spans[2][2] = { { head_off + (uint64_t)first * row_bytes, (uint64_t)tail * row_bytes },
                                   { head_off, (uint64_t)(n - tail) * row_bytes } };
    for (int k = 0; k < 2; k++) {
        if (spans[k][1] == 0) continue;
        const int rc = write
            ? payload_write_tensor_span(fp, cache, spans[k][0], spans[k][1], buf, DS4_SESSION_IO_CHUNK, err, errlen)
            : payload_read_tensor_span(fp, cache, spans[k][0], spans[k][1], buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc != 0) return rc;
    }
    return 0;
}

static uint64_t muse_family_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                              uint32_t rows) {
    (void)pos0;
    const struct ds4_muse_graph *g = s->muse_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u || g->tp_world > 1u)
        return 0;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il < first; il++) total += 2ull * DS4_N_HEAD_KV * muse_payload_head_bytes(g, il, rows);
    return total;
}

static uint64_t muse_family_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return muse_family_stage_range_bytes(s, 0u, first, pos0, rows);
}

static int muse_stage_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                               uint8_t *buf, bool out, char *err, size_t errlen) {
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g || layer_start >= first || g->layer_start > layer_start || first > g->layer_end + 1u || g->tp_world > 1u) {
        if (err && errlen)
            snprintf(err, errlen, "Muse Spark layers %u:%u are not inside this session's state", layer_start, first - 1u);
        return 1;
    }
    if (pos0 > g->ctx || rows > g->ctx - pos0) {
        if (err && errlen) snprintf(err, errlen, "Muse Spark rows %u..%u are outside the session's %u-token context",
                                    pos0, pos0 + rows, g->ctx);
        return 1;
    }
    const uint64_t row_bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(uint16_t);
    uint64_t at = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        const uint32_t cap = muse_cache_rows(g, il), n = muse_payload_layer_rows(g, il, rows);
        const uint32_t slot = ds4_muse_layer_is_sliding(il) ? (pos0 + rows - n) % cap : pos0;
        const uint32_t tail = slot + n <= cap ? n : cap - slot;
        ds4_gpu_tensor *cache[2] = { g->k_cache[il], g->v_cache[il] };
        for (int c = 0; c < 2; c++) {
            for (uint32_t h = 0; h < DS4_N_HEAD_KV; h++) {
                const uint64_t head = (uint64_t)muse_cache_index(g, h) * cap * row_bytes;
                const uint64_t spans[2][2] = { { head + (uint64_t)slot * row_bytes, (uint64_t)tail * row_bytes },
                                               { head, (uint64_t)(n - tail) * row_bytes } };
                for (int k = 0; k < 2; k++) {
                    if (spans[k][1] == 0) continue;
                    if (!(out ? ds4_gpu_tensor_read(cache[c], spans[k][0], buf + at, spans[k][1])
                              : ds4_gpu_tensor_write(cache[c], spans[k][0], buf + at, spans[k][1]))) {
                        if (err && errlen)
                            snprintf(err, errlen, "Muse Spark layer %u's rows %u..%u could not be %s", il, pos0,
                                     pos0 + rows, out ? "read" : "written");
                        return 1;
                    }
                    at += spans[k][1];
                }
            }
        }
    }
    if (!out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after Muse Spark lower layers' rows");
        return 1;
    }
    return 0;
}

static int muse_family_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return muse_stage_range_io(s, layer_start, first, pos0, rows, out, true, err, errlen);
}

static int muse_family_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return muse_stage_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static int muse_family_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          uint8_t *out, char *err, size_t errlen) {
    return muse_stage_range_io(s, 0u, first, pos0, rows, out, true, err, errlen);
}

static int muse_family_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          const uint8_t *in, char *err, size_t errlen) {
    return muse_stage_range_io(s, 0u, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

#define MUSE_SEAT_GUARD 0x4d757365u

static uint64_t muse_family_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s; (void)from; (void)pos0;
    return sizeof(uint32_t);
}

static int muse_family_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err,
                                         size_t errlen) {
    (void)from;
    const struct ds4_muse_graph *g = s->muse_graph;
    if (!g || !g->valid || g->pos != pos0) {
        payload_set_err(err, errlen, "Muse Spark session is not at the position it hands the helper");
        return 1;
    }
    const uint32_t guard = MUSE_SEAT_GUARD;
    memcpy(out, &guard, sizeof(guard));
    return 0;
}

static int muse_family_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in, char *err,
                                  size_t errlen) {
    (void)from;
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (g) g->win_logits_pending = false;
    uint32_t guard = 0;
    memcpy(&guard, in, sizeof(guard));
    if (!g || guard != MUSE_SEAT_GUARD || pos0 > g->ctx) {
        payload_set_err(err, errlen, "Muse Spark helper session is not at the position the main machine hands on from");
        return 1;
    }
    g->pos = pos0;
    g->df_behind = 0;
    g->full_pos = pos0;
    s->logits_behind = pos0 != 0u;
    g->valid = true;
    return 0;
}

static uint32_t muse_family_stage_seat_ring(ds4_session *s) {
    const struct ds4_muse_graph *g = s ? s->muse_graph : NULL;
    return g ? g->ring_cap : 0u;
}

#define MUSE_RANK_STATE_U32 3u

typedef struct {
    uint32_t kv0, nkv;
    const uint8_t *at;
} muse_kv_part;

static uint32_t muse_rank_state_u32(const uint8_t *blob, uint32_t i) {
    const uint8_t *p = blob + 4u * i;
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t muse_rank_state_bytes(const struct ds4_muse_graph *g, uint32_t nkv, uint32_t rows) {
    uint64_t bytes = MUSE_RANK_STATE_U32 * sizeof(uint32_t);
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++)
        bytes += 2u * (uint64_t)nkv * muse_payload_head_bytes(g, il, rows);
    return bytes;
}

static int muse_peer_kv_parts(const ds4_session *s, const struct ds4_muse_graph *g, uint32_t rows,
                              muse_kv_part *parts, uint32_t *n_parts, char *err, size_t errlen) {
    const uint32_t world = s->engine->tp.ctx ? ds4_tp_world(s->engine->tp.ctx) : 1u;
    const uint64_t framing = MUSE_RANK_STATE_U32 * sizeof(uint32_t);
    uint32_t covered = 0, n = 0;
    for (uint32_t h = 0; h < DS4_N_HEAD_KV; h++)
        if (muse_owns_head(g, h)) covered |= 1u << h;
    for (uint32_t r = 1; r < world && r < DS4_TP_SHARE_SLOTS; r++) {
        const uint8_t *blob = s->tp_peer_state[r];
        const uint64_t bytes = s->tp_peer_state_bytes[r];
        const bool framed = blob && bytes >= framing;
        const uint32_t kv0 = framed ? muse_rank_state_u32(blob, 0) : 0u;
        const uint32_t nkv = framed ? muse_rank_state_u32(blob, 1) : 0u;
        const uint32_t pos = framed ? muse_rank_state_u32(blob, 2) : 0u;
        if (!framed || nkv == 0 || kv0 >= DS4_N_HEAD_KV || nkv > DS4_N_HEAD_KV - kv0 || pos != rows ||
            bytes != muse_rank_state_bytes(g, nkv, rows)) {
            if (errlen) snprintf(err, errlen, "rank %u sent no Muse Spark KV heads at position %u", r, rows);
            return 1;
        }
        for (uint32_t h = kv0; h < kv0 + nkv; h++) {
            if (covered >> h & 1u) {
                if (errlen) snprintf(err, errlen, "rank %u's KV heads %u..%u overlap another rank's", r, kv0,
                                     kv0 + nkv - 1u);
                return 1;
            }
            covered |= 1u << h;
        }
        parts[n++] = (muse_kv_part){ kv0, nkv, blob + framing };
    }
    if (covered != (1u << DS4_N_HEAD_KV) - 1u) {
        payload_set_err(err, errlen, "the ranks' Muse Spark KV heads do not cover every head");
        return 1;
    }
    *n_parts = n;
    return 0;
}

static int muse_payload_write_whole(FILE *fp, struct ds4_muse_graph *g, uint32_t ls, uint32_t le, uint32_t rows,
                                    muse_kv_part *parts, uint32_t n_parts, char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        const uint64_t hb = muse_payload_head_bytes(g, il, rows);
        for (uint32_t c = 0; rc == 0 && c < 2u; c++) {
            ds4_gpu_tensor *cache = c ? g->v_cache[il] : g->k_cache[il];
            for (uint32_t h = 0; rc == 0 && h < DS4_N_HEAD_KV; h++) {
                if (muse_owns_head(g, h)) {
                    rc = muse_payload_head_io(fp, cache, g, il, rows, h, true, buf, NULL, err, errlen);
                    continue;
                }
                uint32_t p = 0;
                while (p < n_parts && (h < parts[p].kv0 || h - parts[p].kv0 >= parts[p].nkv)) p++;
                if (p == n_parts) {
                    payload_set_err(err, errlen, "no rank holds one of Muse Spark's KV heads");
                    rc = 1;
                    break;
                }
                rc = payload_write_bytes(fp, parts[p].at + ((uint64_t)c * parts[p].nkv + (h - parts[p].kv0)) * hb,
                                         hb, err, errlen);
            }
        }
        for (uint32_t p = 0; p < n_parts; p++) parts[p].at += 2u * (uint64_t)parts[p].nkv * hb;
    }
    free(buf);
    return rc;
}

static int muse_payload_read_whole(FILE *fp, struct ds4_muse_graph *g, uint32_t ls, uint32_t le, uint32_t rows,
                                   uint64_t *remaining, char *err, size_t errlen) {
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = ls; rc == 0 && il <= le; il++) {
        for (uint32_t c = 0; rc == 0 && c < 2u; c++) {
            ds4_gpu_tensor *cache = c ? g->v_cache[il] : g->k_cache[il];
            for (uint32_t h = 0; rc == 0 && h < DS4_N_HEAD_KV; h++) {
                rc = muse_owns_head(g, h) || g->cache_whole
                    ? muse_payload_head_io(fp, cache, g, il, rows, h, false, buf, remaining, err, errlen)
                    : payload_skip_bytes(fp, muse_payload_head_bytes(g, il, rows), buf, DS4_SESSION_IO_CHUNK,
                                         remaining, err, errlen);
            }
        }
    }
    free(buf);
    return rc;
}

static int muse_family_tp_local_state(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g || !g->tp_attn) return 0;
    if (!g->valid || g->pos == 0) {
        payload_set_err(err, errlen, "this Muse Spark rank holds no KV to send");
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
        for (uint32_t c = 0; rc == 0 && c < 2u; c++)
            for (uint32_t j = 0; rc == 0 && j < g->tp_nkv; j++)
                rc = muse_payload_head_io(fp, c ? g->v_cache[il] : g->k_cache[il], g, il, g->pos, g->tp_kv0 + j,
                                          true, buf, NULL, err, errlen);
    free(buf);
    return rc;
}

static bool muse_payload_ready(const ds4_session *s) {
    const struct ds4_muse_graph *g = s->muse_graph;
    return g && g->valid && s->checkpoint_valid && g->pos == (uint32_t)s->checkpoint.len && g->pos > 0;
}

static uint64_t muse_family_payload_bytes(ds4_session *s) {
    if (!muse_payload_ready(s)) return 0;
    const struct ds4_muse_graph *g = s->muse_graph;
    uint64_t bytes = (uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    bytes += (uint64_t)g->pos * sizeof(uint32_t) + (uint64_t)DS4_N_VOCAB * sizeof(float);
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++) bytes += ds4_muse_payload_layer_bytes(il, g->pos);
    return bytes;
}

static int muse_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    if (!muse_payload_ready(s)) {
        payload_set_err(err, errlen, "Muse Spark snapshot requires a valid checkpoint at the graph's position");
        return 1;
    }
    struct ds4_muse_graph *g = s->muse_graph;
    if (ds4_gpu_synchronize() == 0 || !muse_win_logits_flush(s)) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Muse Spark snapshot");
        return 1;
    }
    const uint32_t rows = g->pos;
    muse_kv_part parts[DS4_TP_SHARE_SLOTS];
    uint32_t n_parts = 0;
    if (g->tp_attn) {
        if (!ds4_session_tp_leader(s)) {
            payload_set_err(err, errlen, "only the tensor leader writes a Muse Spark checkpoint");
            return 1;
        }
        if (muse_peer_kv_parts(s, g, rows, parts, &n_parts, err, errlen) != 0) return 1;
    }
    uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS];
    ds4_muse_payload_header(header, (uint32_t)s->ctx_size, s->prefill_cap, g->ctx, DS4_N_HEAD_KV, rows, DS4_N_VOCAB);
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, header[i], err, errlen) != 0) return 1;
    for (int i = 0; i < s->checkpoint.len; i++)
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen) != 0) return 1;
    if (ds4_session_payload_write_logits(s, fp, err, errlen) != 0) return 1;
    return muse_payload_write_whole(fp, g, g->layer_start, g->layer_end, rows, parts, n_parts, err, errlen);
}

static int muse_load_checkpoint_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                         bool same_session, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g) {
        payload_set_err(err, errlen, "Muse Spark graph is not ready for restore");
        return 1;
    }
    g->win_logits_pending = false;
    const uint32_t rows = h[7];
    if (!ds4_muse_payload_header_ok(h, DS4_N_VOCAB, DS4_N_HEAD_KV) || h[5] != g->ring_cap) {
        payload_set_err(err, errlen, "KV checkpoint was written by a different model family or shape");
        return 1;
    }
    if (rows == 0 || rows > g->ctx || rows >= (uint32_t)s->ctx_size) {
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
        payload_set_err(err, errlen, "failed to synchronize accelerator before Muse Spark restore");
        rc = 1;
    }
    if (rc == 0) rc = muse_payload_read_whole(fp, g, g->layer_start, g->layer_end, rows, &remaining, err, errlen);
    if (rc != 0) {
        token_vec_free(&new_checkpoint);
        muse_graph_reset(s);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    if (!same_session) muse_discard_draft_context(s);
    g->full_pos = g->tp_attn && !g->cache_whole ? 0u : rows;
    g->valid = true;
    token_vec_free(&s->checkpoint);
    s->checkpoint = new_checkpoint;
    s->checkpoint_valid = true;
    return 0;
}

static int muse_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen) {
    return muse_load_checkpoint_payload(s, fp, h, remaining, false, err, errlen);
}

static int muse_family_tp_alone_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                             char *err, size_t errlen) {
    return muse_load_checkpoint_payload(s, fp, h, remaining, true, err, errlen);
}

static bool muse_stage_payload_ready(const ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    const struct ds4_muse_graph *g = s->muse_graph;
    return muse_payload_ready(s) && layer_start == g->layer_start && layer_end == g->layer_end;
}

static uint64_t muse_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    if (!muse_stage_payload_ready(s, layer_start, layer_end)) return 0;
    const struct ds4_muse_graph *g = s->muse_graph;
    uint64_t bytes = (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    for (uint32_t il = layer_start; il <= layer_end; il++) bytes += ds4_muse_payload_layer_bytes(il, g->pos);
    return bytes;
}

static int muse_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                          char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    if (!muse_win_logits_flush(s)) {
        payload_set_err(err, errlen, "failed to flush deferred Muse Spark logits before layer snapshot");
        return 1;
    }
    if (!muse_stage_payload_ready(s, layer_start, layer_end)) {
        const struct ds4_muse_graph *g = s->muse_graph;
        if (errlen)
            snprintf(err, errlen, "Muse Spark stage has no complete frontier for this layer snapshot "
                     "(graph %s, valid %d, at %u of %d tokens, slice %u:%u asked %u:%u)",
                     g ? "ready" : "missing", s->checkpoint_valid, g ? g->pos : 0u, s->checkpoint.len,
                     g ? g->layer_start : 0u, g ? g->layer_end : 0u, layer_start, layer_end);
        return 1;
    }
    struct ds4_muse_graph *g = s->muse_graph;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Muse Spark layer snapshot");
        return 1;
    }
    const ds4_stage_shard_header h = {
        .tag = DS4_MUSE_PAYLOAD_TAG, .ctx = (uint32_t)s->ctx_size, .prefill_cap = s->prefill_cap,
        .graph_ctx = g->ctx, .rows = g->pos, .layer_start = layer_start, .layer_end = layer_end,
    };
    if (ds4_stage_shard_write(fp, &h, err, errlen) != 0) return 1;
    return muse_payload_write_whole(fp, g, layer_start, layer_end, g->pos, NULL, 0, err, errlen);
}

static int muse_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes, const int *tokens,
                                          uint32_t n_tokens, uint32_t layer_start, uint32_t layer_end,
                                          bool *changed, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested Muse Spark KV shard does not match loaded slice");
        return 1;
    }
    g->win_logits_pending = false;
    uint64_t remaining = payload_bytes;
    ds4_stage_shard_header h;
    if (ds4_stage_shard_read(fp, &h, &remaining, err, errlen) != 0) return 1;
    const uint32_t rows = h.rows;
    if (!ds4_stage_shard_matches(&h, DS4_MUSE_PAYLOAD_TAG, n_tokens, layer_start, layer_end) ||
        rows == 0 || rows > g->ctx || rows >= (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "Muse Spark KV shard does not match this stage or its context");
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
    if (rc != 0) payload_set_err(err, errlen, "failed to synchronize accelerator before Muse Spark KV shard restore");
    if (rc == 0) rc = muse_payload_read_whole(fp, g, layer_start, layer_end, rows, &remaining, err, errlen);
    if (rc == 0 && remaining != 0) {
        payload_set_err(err, errlen, "KV shard has trailing payload bytes");
        rc = 1;
    }
    if (rc != 0) {
        muse_graph_reset(s);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    muse_discard_draft_context(s);
    g->full_pos = rows;
    s->logits_behind = true;
    g->valid = true;
    token_vec_free(&s->checkpoint);
    memset(&s->checkpoint, 0, sizeof(s->checkpoint));
    for (uint32_t i = 0; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return 0;
}

static bool muse_family_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard) {
    (void)tp_shard;
    g_muse_tp_plan_world = opt->tp.role == DS4_TP_NONE ? 0u
        : opt->tp.role == DS4_TP_WORKER ? (opt->tp.workers ? opt->tp.workers : 2u)
        : ds4_tp_world_size(&opt->tp);
    g_muse_tp_attn_split = ds4_env_flag("DS4_MUSE_TP_ATTN_SPLIT", true) &&
        g_muse_tp_plan_world >= 2u && g_muse_tp_plan_world <= (uint32_t)DS4_N_HEAD_KV;
    g_muse_tp_vocab_split = ds4_env_flag("DS4_MUSE_TP_VOCAB_SPLIT", true);
    g_muse_tp_rows = !e->ssd_streaming &&
        ds4_env_flag("DS4_MUSE_TP_ROW_SPLIT", ds4_env_flag("DS4_MUSE_TP_OPT", true)) &&
        g_muse_tp_plan_world >= 2u && g_muse_tp_plan_world <= (uint32_t)DS4_ROWS_MAX_WORLD;
    return true;
}

static int muse_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                               char *err, size_t errlen) {
    (void)err; (void)errlen;
    const uint32_t world = ds4_tp_world(tp), rank = (uint32_t)e->tp.rank;
    uint32_t first = 0, count = 0;
    ds4_tp_expert_map_range(rank, world, DS4_N_EXPERT, &first, &count);
    ds4_gpu_core_moe_set_expert_window(first, count);
    ds4_tp_set_payload_i64(tp, 1u << DS4_TP_GATE_FFN);
    ds4_tp_splits_add(splits, splits_cap, "Muse Spark exact combine");
    if (g_muse_tp_attn_split) ds4_tp_splits_add(splits, splits_cap, "attention by KV head");
    if (g_muse_tp_vocab_split) {
        e->tp.vocab_reduced = true;
        ds4_tp_splits_add(splits, splits_cap, "vocabulary by rows");
    }
    if (g_muse_tp_rows) ds4_tp_splits_add(splits, splits_cap, "prompt rows by rank");
    return 1;
}

static bool muse_family_tp_attention_cut(const ds4_engine *e, uint32_t rank, uint32_t world,
                                         uint32_t *head0, uint32_t *n_heads, uint32_t *total, uint32_t *block) {
    (void)e;
    if (!g_muse_tp_attn_split || world < 2u || rank >= world) return false;
    uint32_t kv0 = 0, nkv = 0;
    muse_tp_kv_split(rank, world, &kv0, &nkv);
    const uint32_t group = (uint32_t)DS4_N_HEAD / (uint32_t)DS4_N_HEAD_KV;
    *head0 = kv0 * group;
    *n_heads = nkv * group;
    *total = (uint32_t)DS4_N_HEAD;
    *block = group;
    return true;
}

static bool muse_family_tp_vocab_split_now(const ds4_session *s) {
    return g_muse_tp_vocab_split && s && s->tp_plain_eval && s->muse_graph && s->muse_graph->tp_world >= 2u &&
           s->muse_graph->tp_vocab_nv != 0;
}

static const char *muse_tp_leader_alone_refused(const ds4_session *s) {
    const struct ds4_muse_graph *g = s->muse_graph;
    if (!g || (g->tp_bound_world ? g->tp_bound_world : g->tp_world) < 2u) return "a world of one";
    const bool attn = g->tp_bound_world ? g->tp_bound_attn : g->tp_attn;
    if (attn && !g->cache_whole) return "the leader's cache holds only its own KV heads";
    if (s->engine->ssd_streaming) return NULL;
    return ds4_tp_leader_expert_window_refused(g->tp_bound_world ? g->tp_bound_world : g->tp_world);
}

static void muse_graph_tp_world_alone(struct ds4_muse_graph *g, bool on) {
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_attn = g->tp_attn;
        g->tp_bound_rows_cache = g->rows_cache;
        g->tp_bound_vocab_slice = g->tp_vocab_slice;
        g->tp_world = 0u;
        g->tp_attn = false;
        g->rows_cache = false;
        g->tp_vocab_slice = false;
    } else if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_attn = g->tp_bound_attn;
        g->rows_cache = g->tp_bound_rows_cache;
        g->tp_vocab_slice = g->tp_bound_vocab_slice;
        g->tp_bound_world = 0u;
    }
}

static bool muse_family_tp_state_split(const ds4_session *s) {
    const struct ds4_muse_graph *g = s->muse_graph;
    return g && (g->tp_bound_world ? g->tp_bound_attn : g->tp_attn);
}

static bool muse_family_tp_leader_alone(ds4_session *s, bool on) {
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g) return false;
    if (on && g->tp_world < 2u) return false;
    muse_graph_tp_world_alone(g, on);
    return true;
}

static uint32_t muse_family_tp_lockstep_min_rows(void) {
    return 2u * MUSE_ROWS_PART_MIN;
}

void ds4_muse_set_vocab_slice(ds4_session *s, bool on) {
    if (s && s->muse_graph) s->muse_graph->tp_vocab_slice = on;
}

static void muse_family_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step, uint32_t *per_token,
                                         uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
        mask[slot / 64u] |= UINT64_C(1) << (slot % 64u);
        if (g_muse_tp_attn_split) {
            const uint32_t a = il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN;
            mask[a / 64u] |= UINT64_C(1) << (a % 64u);
        }
    }
    *start = 0;
    *step = 1;
    *per_token = DS4_N_LAYER * (g_muse_tp_attn_split ? 2u : 1u);
}

static bool muse_family_residual_hash(ds4_session *s, uint64_t *hash) {
    struct ds4_muse_graph *g = s->muse_graph;
    return g && ds4_session_tp_hash_tensor(g->x, 0, (uint64_t)DS4_N_EMBD * sizeof(float), hash);
}

static int muse_family_worker_cycle(ds4_session *s, int token, int limit, char *err, size_t errlen) {
    (void)s; (void)token; (void)limit; (void)err; (void)errlen;
    return -2;
}

static ds4_context_memory muse_layers_context(uint32_t ctx, uint32_t ls, uint32_t le) {
    ds4_context_memory mem;
    memset(&mem, 0, sizeof(mem));
    uint64_t caches = 0, scratch = 0;
    mem.total_bytes = muse_graph_slice_bytes(ctx, ls, le, &caches, &scratch);
    mem.raw_bytes = caches;
    mem.scratch_bytes = scratch;
    mem.prefill_cap = muse_prefill_cap(ctx);
    mem.shared_scratch_bytes = scratch - muse_session_scratch_bytes(mem.prefill_cap, 2u * DS4_N_SWA);
    mem.raw_cap = ctx;
    return mem;
}

static ds4_context_memory muse_family_graph_context(uint32_t ctx, uint32_t prefill_chunk, bool ssd_streaming) {
    (void)prefill_chunk; (void)ssd_streaming;
    return muse_layers_context(ctx, 0, DS4_N_LAYER - 1u);
}

static bool muse_family_slice_context(const ds4_engine *e, int ctx_size, ds4_context_memory *out) {
    uint32_t ls = 0, le = 0;
    if (e->distributed.role == DS4_DISTRIBUTED_NONE || !e->distributed.layers.set || ctx_size <= 0 ||
        !ds4_engine_layer_slice(e, DS4_N_LAYER, &ls, &le, NULL, 0))
        return false;
    *out = muse_layers_context((uint32_t)ctx_size, ls, le);
    return true;
}

static void muse_family_session_context(const ds4_engine *e, ds4_context_memory *mem) {
    uint64_t bytes = muse_drafter_session_bytes(e, mem->prefill_cap);
    if (e->ssd_streaming) bytes += muse_streamed_private_bytes(e, mem->prefill_cap);
    ds4_context_memory_add_scratch(mem, bytes, 0);
}

static uint32_t muse_streaming_min_cache_experts(const ds4_engine *e, const ds4_context_memory *mem) {
    const uint64_t active = (uint64_t)mem->prefill_cap * DS4_N_EXPERT_USED;
    uint32_t owned = DS4_N_EXPERT;
    if (e->tp.planned_world > 1u &&
        (e->tp.planned_worker || !ds4_tp_decode_leader())) {
        const uint32_t world = e->tp.planned_world;
        if (!e->tp.planned_worker || e->tp.preshard_world == world) {
            uint32_t first = 0, count = 0;
            const uint32_t rank = e->tp.planned_worker ? (uint32_t)e->tp.preshard_rank : 0u;
            ds4_tp_expert_range(rank, world, DS4_N_EXPERT, &first, &count);
            if (count > 0 && count < owned) owned = count;
        } else {
            uint32_t worst = 0;
            for (uint32_t r = 1u; r < world; r++) {
                uint32_t first = 0, count = 0;
                ds4_tp_expert_range(r, world, DS4_N_EXPERT, &first, &count);
                if (count > worst) worst = count;
            }
            if (worst > 0 && worst < owned) owned = worst;
        }
    }
    return active < owned ? (uint32_t)active : owned;
}

#endif

static bool muse_family_vision_supported(void) { return true; }

static uint32_t muse_family_dflash_layers(void) { return DS4_N_LAYER; }

#ifndef DS4_NO_GPU
static void muse_family_narrow_each(const ds4_engine *e, void (*fn)(const ds4_tensor *t, void *ud), void *ud) {
    for (uint32_t il = e->weights.bound_layer_start; il <= e->weights.bound_layer_end && il < DS4_N_LAYER; il++) {
        const ds4_tensor *t = e->weights.layer[il].ffn_gate_inp;
        if (t && t->type == DS4_TENSOR_F32) fn(t, ud);
    }
}

static bool muse_family_gpu_admit(ds4_engine *e, const ds4_engine_options *opt) {
    if (!e->ssd_streaming || opt->inspect_only) return true;
    uint64_t budget = 0;
    const char *source = NULL;
    if (!muse_safe_memory_budget(&budget, &source)) return false;
    const uint64_t stream_cap = ds4_gpu_streaming_memory_limit();
    if (stream_cap != 0 && stream_cap < budget) {
        budget = stream_cap;
        source = "streaming memory ceiling";
    }
    const uint64_t gib = UINT64_C(1073741824);
    const uint64_t room = budget > 2u * gib + 1u ? budget - 2u * gib - 1u : 0u;
    const uint32_t ctx = opt->context_size > 0 ? (uint32_t)opt->context_size : 4096u;
    const uint32_t sessions = e->placement_session_count_hint > 1
        ? (uint32_t)e->placement_session_count_hint : 1u;
    const uint32_t ls = e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set
        ? e->distributed.layers.start : e->weights.bound_layer_start;
    const uint32_t le = e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set
        ? (e->distributed.layers.has_output ? DS4_N_LAYER - 1u : e->distributed.layers.end)
        : e->weights.bound_layer_end;
    const ds4_context_memory mem = muse_layers_context(ctx, ls, le);
    const uint32_t minimum = muse_streaming_min_cache_experts(e, &mem);
    uint64_t expert_bytes = 0;
    const uint32_t before = e->ssd_streaming_cache_experts;
    if ((before || minimum) && !ds4_streaming_routed_expert_bytes(&e->weights, &expert_bytes)) return false;
    const uint64_t page = (uint64_t)getpagesize();
    if (expert_bytes % page) expert_bytes = ds4_add_sat_u64(expert_bytes, page - expert_bytes % page);
    uint64_t scratch = 0;
    const uint64_t slice = muse_graph_slice_bytes(ctx, ls, le, NULL, &scratch);
    const uint64_t shared = muse_engine_shares_workspace(e)
        ? scratch - muse_session_scratch_bytes(mem.prefill_cap, 2u * DS4_N_SWA) : 0u;
    const uint64_t extra = ds4_add_sat_u64(muse_drafter_session_bytes(e, mem.prefill_cap),
                                           muse_streamed_private_bytes(e, mem.prefill_cap));
    const uint64_t first = ds4_add_sat_u64(slice, extra);
    const uint64_t more = sessions > 1u ? ds4_mul_sat_u64(first - shared, sessions - 1u) : 0u;
    const uint64_t session_bytes = ds4_add_sat_u64(first, more);
    uint64_t static_bytes = e->ssd_drafter_static_bytes;
    if (muse_streaming_has_nonuniform(&e->weights, ls, le)) {
        ds4_model_map_span_vec spans;
        if (!muse_streaming_runtime_spans(e, ls, &spans)) return false;
        const uint64_t runtime_static = model_map_span_vec_page_bytes(&spans);
        free(spans.v);
        if (runtime_static > static_bytes) static_bytes = runtime_static;
    }
    uint64_t fixed = ds4_add_sat_u64(
        ds4_add_sat_u64(static_bytes, e->ssd_drafter_weight_bytes),
        e->ssd_streaming_prefill_headroom_bytes);
    if (e->tp.planned_world > 1u) {
        const bool mesh_or_leader = !e->tp.planned_worker ||
            (e->tp.planned_world > 2u && e->tp.planned_world <= 8u);
        const uint64_t tp_slab = ds4_add_sat_u64(
            ds4_tp_slab_bytes((uint32_t)DS4_N_LAYER, (uint32_t)DS4_N_EMBD,
                              e->tp.planned_world, mesh_or_leader),
            (uint64_t)DS4_N_EMBD * sizeof(float));
        fixed = ds4_add_sat_u64(fixed, tp_slab);
    }
    uint32_t experts = before;
    const bool ok = fixed <= room && session_bytes <= room - fixed;
    if (ok && expert_bytes) {
        const uint64_t fit = (room - fixed - session_bytes) / expert_bytes;
        if (experts > fit) experts = (uint32_t)fit;
    }
    if (!ok || experts < minimum) {
        const uint64_t need = ds4_add_sat_u64(
            ds4_add_sat_u64(fixed, session_bytes),
            ds4_add_sat_u64(ds4_mul_sat_u64(minimum, expert_bytes), 2u * gib));
        fprintf(stderr, "ds4: Muse Spark streamed rank needs %.2f GiB for %u session%s and a %u-slot minimum "
                        "expert cache (2.00 kept free); the safe budget is %.2f GiB (%s)\n",
                ds4_bytes_to_gib(need), sessions, sessions == 1u ? "" : "s", minimum,
                ds4_bytes_to_gib(budget), source);
        return false;
    }
    e->ssd_drafter_static_bytes = static_bytes;
    if (experts < before) {
        fprintf(stderr, "ds4: Muse Spark SSD expert cache fitted from %u to %u experts for safe budget (%s)\n",
                before, experts, source);
        e->ssd_streaming_cache_experts = experts;
        e->ssd_streaming_cache_bytes = (uint64_t)experts * expert_bytes;
    }
    return true;
}
#endif

const ds4_family_ops ds4_family_muse = {
    .name = "Muse Spark Open",
    .load.validate_config = config_validate_muse_model,
#ifndef DS4_NO_GPU
    .load.narrow_each = muse_family_narrow_each,
    .load.gpu_admit = muse_family_gpu_admit,
#endif
    .load.check = muse_family_check,
    .load.ssd_static_decode_spans = true,
    .streaming.drafter_kind = DS4_SUPPORT_DFLASH,
#ifndef DS4_NO_GPU
    .streaming.drafter_weights_here = muse_streaming_drafter_weights_here,
    .streaming.min_cache_experts = muse_streaming_min_cache_experts,
    .streaming.drafter_compatible = muse_engine_dflash_fits,
#endif
    .load.vision_supported = muse_family_vision_supported,
#ifndef DS4_NO_GPU
    .load.vision_bind = muse_family_vision_bind,
    .load.vision_encode_image = muse_family_vision_encode_image,
#endif
    .load.vision_placeholders = true,
    .spec.dflash_layers = muse_family_dflash_layers,
    .spec.dflash_every_stage = true,
    .spec.dflash_capture_rows = true,
    .stage.payload_shape = &muse_payload_shape,
#ifndef DS4_NO_GPU
    .spec.shadow_draft = muse_dflash_draft_at,
    .decode = muse_family_decode,
    .prefill = muse_family_prefill,
    .session.prefill_frontier = muse_family_prefill_frontier,
    .verify = muse_family_verify,
    .spec.draft_tokens = muse_family_draft_tokens,
    .spec.argmax_cycle = muse_family_argmax_cycle,
    .release = muse_family_release,
    .session.create = muse_family_session_create,
    .session.draft_counts = ds4_spec_window_draft_counts,
    .session.set_power = muse_family_set_power,
    .session.steering = muse_family_steering,
    .session.steering_loaded = ds4_steering_session_loaded,
    .session.steering_ffn = ds4_steering_session_ffn,
    .session.set_steering_ffn = ds4_steering_session_set_ffn,
    .session.payload_bytes = muse_family_payload_bytes,
    .session.save_payload = muse_family_save_payload,
    .session.load_payload = muse_family_load_payload,
    .session.rewinds = true,
    .session.can_rewind_to = muse_family_can_rewind_to,
    .session.rewind_state = muse_family_rewind_state,
    .session.tp_local_state = muse_family_tp_local_state,
    .session.tp_alone_load_payload = muse_family_tp_alone_load_payload,
    .session.tp_state_split = muse_family_tp_state_split,
    .stage.reset = muse_family_stage_reset,
    .stage.output_head = muse_family_output_head,
    .stage.eval = muse_family_stage_eval,
    .stage.lower_bytes = muse_family_stage_lower_bytes,
    .stage.export_lower = muse_family_stage_export_lower,
    .stage.import_lower = muse_family_stage_import_lower,
    .stage.range_bytes = muse_family_stage_range_bytes,
    .stage.export_range = muse_family_stage_export_range,
    .stage.import_range = muse_family_stage_import_range,
    .stage.seat_bytes = muse_family_stage_seat_bytes,
    .stage.export_seat = muse_family_stage_export_seat,
    .stage.seat = muse_family_stage_seat,
    .stage.carries = true,
    .stage.seat_ring = muse_family_stage_seat_ring,
    .stage.set_position = muse_family_stage_set_position,
    .stage.dflash = muse_family_dflash,
    .stage.dflash_commit = muse_family_verify_commit,
    .stage.verify = muse_stage_verify,
    .stage.payload_bytes = muse_family_stage_payload_bytes,
    .stage.save_payload = muse_family_stage_save_payload,
    .stage.load_payload = muse_family_stage_load_payload,
    .memory.graph_context = muse_family_graph_context,
    .memory.slice_context = muse_family_slice_context,
    .memory.session_context = muse_family_session_context,
    .memory.shares_workspace = muse_engine_shares_workspace,
    .memory.free_workspace = muse_workspace_free,
    .memory.streamed_workspace = muse_streamed_workspace,
    .tp.open = muse_family_tp_open,
    .tp.bind = muse_family_tp_bind,
    .tp.gate_schedule = muse_family_tp_gate_schedule,
    .tp.residual_hash = muse_family_residual_hash,
    .tp.worker_cycle = muse_family_worker_cycle,
    .tp.worker_verify = muse_family_worker_verify,
    .tp.attention_cut = muse_family_tp_attention_cut,
    .tp.vocab_split = true,
    .tp.vocab_split_now = muse_family_tp_vocab_split_now,
    .tp.leader_alone = muse_family_tp_leader_alone,
    .tp.leader_alone_refused = muse_tp_leader_alone_refused,
    .tp.leader_alone_name = "Muse Spark",
    .tp.lockstep_min_rows = muse_family_tp_lockstep_min_rows,
    .tp.coherent_gates = true,
    .tp.expert_slots_unused = "Muse Spark's ranks own whole experts by range and map only them",
    .tp.prefill_expert_shares_unused = "Muse Spark's prefill chunks take decode's expert shares",
    .tp.prefill_dense_shares_unused = "Muse Spark's prefill attention takes decode's heads",
    .tp.prefill_rows_switch = "DS4_MUSE_TP_ROW_SPLIT",
    .tp.prefill_rows_default = true,
#else
    .prefill = ds4_no_gpu_family_prefill,
    .verify = ds4_no_gpu_family_verify,
#endif
    .weights.bind_output = weights_bind_norm_output,
    .weights.output_head = weights_norm_output_head,
    .weights.partial_output_head = weights_norm_partial_output_head,
    .weights.bind_layer = weights_bind_muse_layer,
    .weights.layer_has_required = weights_muse_layer_has_required,
    .weights.validate_layout = weights_validate_muse_layout,
    .chat.tokenize = bpe_tokenize_text_o200k,
    .chat.markers = vocab_muse_markers,
    .chat.think_prefix = muse_chat_think_prefix,
    .chat.encode_prompt = muse_encode_chat_prompt,
    .chat.append_message = muse_chat_append_message,
    .chat.append_assistant_prefix = muse_chat_assistant_prefix,
    .stage.one_residual = true,
    .session.cpu_refusal = "ds4: Muse Spark sessions require Metal\n",
#ifndef DS4_NO_GPU
    .batch.group_width = DS4_TP_BATCH_MAX_ROWS,
    .batch.checked_descriptor = muse_family_batch_checked_descriptor,
    .batch.support_ok = muse_family_batch_support_ok,
    .batch.supported = muse_family_batch_supported,
    .batch.encode = muse_family_batch_encode,
    .batch.read_logits = muse_family_batch_read_logits,
    .batch.committed = muse_family_batch_committed,
    .batch.spec_wide = muse_family_batch_spec_wide,
#endif
    .batch.log_family = "muse",
};
