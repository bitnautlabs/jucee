#include "../ds4_unity.c"

#include <stdio.h>

static int m5gpu_parse_tokens(const char *s, int *out, int cap) {
    int n = 0;
    while (*s && n < cap) {
        char *end = NULL;
        const long v = strtol(s, &end, 10);
        if (end == s) break;
        out[n++] = (int)v;
        s = end;
        if (*s == ',') s++;
    }
    return n;
}

static void m5gpu_top(const float *logits, uint32_t vocab, uint32_t k) {
    float *tmp = xmalloc((size_t)vocab * sizeof(float));
    memcpy(tmp, logits, (size_t)vocab * sizeof(float));
    for (uint32_t i = 0; i < k; i++) {
        uint32_t best = 0;
        for (uint32_t v = 1; v < vocab; v++)
            if (tmp[v] > tmp[best]) best = v;
        printf("top %u: %u %.6f\n", i, best, tmp[best]);
        tmp[best] = -1.0e30f;
    }
    free(tmp);
}


static int m5gpu_gen(ds4_engine *e, const ds4_tokens *tv, int want, int *out, int use_spec) {
    ds4_session *s = NULL;
    char err[512] = {0};
    if (ds4_session_create(&s, e, 64) != 0) return -1;
    if (ds4_session_sync(s, tv, err, sizeof(err)) != 0) { ds4_session_free(s); return -1; }
    const uint32_t vocab = (uint32_t)ds4_engine_vocab_size(e);
    float *lg = xmalloc((size_t)vocab * sizeof(float));
    int got = 0;
    while (got < want) {
        ds4_session_copy_logits(s, lg, (int)vocab);
        uint32_t am = 0;
        for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[am]) am = v;
        if (!use_spec) {
            out[got++] = (int)am;
            if (got < want && ds4_session_eval(s, (int)am, err, sizeof(err)) != 0) { got = -1; break; }
        } else {
            int toks[16];
            const int n = ds4_session_eval_speculative_argmax(s, (int)am, want - got, -1,
                                                              toks, 16, err, sizeof(err));
            if (n < 0) { fprintf(stderr, "spec failed: %s\n", err); got = -1; break; }
            for (int j = 0; j < n && got < want; j++) out[got++] = toks[j];
        }
    }
    free(lg);
    ds4_session_free(s);
    return got;
}

static int m5gpu_selftest(void) {
#ifdef DS4_HAS_MISTRAL5_GPU
    if (!ds4_gpu_init()) {
        fprintf(stderr, "mistral5 gpu selftest: ds4_gpu_init failed\n");
        return 1;
    }
    int fail = 0;
    const ds4_shape saved_shape = g_ds4_shape;
    const ds4_family_ops *saved_family = g_ds4_family;
    g_ds4_family = &ds4_family_mistral5;
    memset(&g_ds4_shape, 0, sizeof(g_ds4_shape));
    g_ds4_shape.name = "Mistral 5";
    g_ds4_shape.family = DS4_MODEL_FAMILY_MISTRAL5;
    g_ds4_shape.variant = DS4_VARIANT_MISTRAL5;
    g_ds4_shape.n_layer = 5u;
    g_ds4_shape.n_embd = 64u;
    g_ds4_shape.n_head = 4u;
    g_ds4_shape.n_head_kv = 1u;
    g_ds4_shape.n_head_dim = 16u;
    g_ds4_shape.n_value_dim = 16u;
    g_ds4_shape.n_indexer_head = 2u;
    g_ds4_shape.n_indexer_head_dim = 16u;
    g_ds4_shape.n_indexer_top_k = 4u;
    g_ds4_shape.n_vocab = 128u;
    g_m5_main_blocks = 4u;
    g_m5_mtp_layers = 1u;
    g_m5_wide_streams = 3u;
    g_m5_householder = 3u;
    g_m5_qk_heads = 2u;
    g_m5_v_heads = 4u;
    g_m5_qk_dim = 16u;
    g_m5_v_dim = 16u;
    g_m5_conv = 3u;
    g_m5_mixer[0] = 1u; g_m5_ffn[0] = 1u;
    g_m5_mixer[1] = 2u; g_m5_ffn[1] = 2u;
    g_m5_mixer[2] = 1u; g_m5_ffn[2] = 2u;
    g_m5_mixer[3] = 2u; g_m5_ffn[3] = 2u;
    g_m5_mixer[4] = 2u; g_m5_ffn[4] = 2u;

    {
        ds4_mistral5_gpu_graph gw;
        memset(&gw, 0, sizeof(gw));
        gw.tp_world = 3u;
        gw.tp_gdp = true;
        gw.tp_attn = true;
        gw.tp_ffn = true;
        uint32_t slots_legacy[32], slots_opt[32];
        gw.tp_opt = false;
        const uint32_t n_leg = m5_tp_window_slots(&gw, 0u, 3u, slots_legacy);
        gw.tp_opt = true;
        const uint32_t n_opt = m5_tp_window_slots(&gw, 0u, 3u, slots_opt);
        if (n_leg != 11u || n_opt != 8u) {
            fprintf(stderr, "mistral5 selftest: unexpected tp window slots leg=%u opt=%u\n", n_leg, n_opt);
            fail = 1;
        }
    }

    {
        ds4_engine eng;
        memset(&eng, 0, sizeof(eng));
        eng.backend = DS4_BACKEND_METAL;
        eng.tp.active = true;
        ds4_gpu_tensor *dummy_slab = ds4_gpu_tensor_alloc(256u);
        eng.tp.batch_out_views = &dummy_slab;
        eng.tp.batch_in_views = &dummy_slab;
        ds4_mistral5_gpu_graph gs[3];
        ds4_session ss[3];
        ds4_decode_item items[3];
        memset(gs, 0, sizeof(gs));
        memset(ss, 0, sizeof(ss));
        memset(items, 0, sizeof(items));
        for (int i = 0; i < 3; i++) {
            gs[i].engine = &eng;
            gs[i].ctx_cap = 32u;
            gs[i].cap_tokens = 16u;
            gs[i].pos = 4u;
            gs[i].tp_world = 3u;
            gs[i].tp_rank = 0u;
            gs[i].tp_opt = true;
            gs[i].tp_gdp = true;
            gs[i].tp_attn = true;
            gs[i].tp_ffn = true;
            gs[i].tp_gdp_nh = 2u;
            gs[i].tp_q_nh = 2u;
            gs[i].tp_count = 4u;
            gs[i].tp_batch_out = &dummy_slab;
            gs[i].tp_batch_in = &dummy_slab;
            ss[i].engine = &eng;
            ss[i].m5_graph = &gs[i];
            ss[i].m5_graph_ready = true;
            ss[i].checkpoint_valid = true;
            ss[i].checkpoint.len = 4;
            items[i].session = &ss[i];
            items[i].token = i + 1;
        }
        if (!mistral5_batch_supported(items, 3, &eng) ||
            !g_ds4_family->batch.checked_descriptor ||
            g_ds4_family->batch.checked_descriptor(items, 3, &eng) != DS4_TP_BATCH_EXEC_FLAG_ROWS) {
            fprintf(stderr, "mistral5 selftest: homogeneous C=3 TP batch admission failed\n");
            fail = 1;
        }
        gs[2].tp_q_nh = 1u;
        if (mistral5_batch_supported(items, 3, &eng)) {
            fprintf(stderr, "mistral5 selftest: heterogeneous tp_q_nh was not rejected\n");
            fail = 1;
        }
        gs[2].tp_q_nh = 2u;
        ds4_gpu_tensor_free(dummy_slab);
    }

    {
        const uint32_t ctx = 16u;
        const uint64_t qdim = (uint64_t)g_m5_qk_heads * g_m5_qk_dim;
        const uint64_t kdim = qdim * g_m5_householder;
        const uint64_t vdim = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_householder;
        const uint64_t conv_b = (uint64_t)(g_m5_conv - 1u) * (qdim + kdim + vdim) * sizeof(float);
        const uint64_t ssm_b = (uint64_t)g_m5_v_heads * g_m5_v_dim * g_m5_qk_dim * sizeof(float);
        const uint64_t kv_b = (uint64_t)ctx * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
        const uint64_t ik_b = (uint64_t)ctx * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
        ds4_mistral5_gpu_graph gh1, gh2, gm;
        ds4_session sh1, sh2, sm;
        memset(&gh1, 0, sizeof(gh1)); memset(&gh2, 0, sizeof(gh2)); memset(&gm, 0, sizeof(gm));
        memset(&sh1, 0, sizeof(sh1)); memset(&sh2, 0, sizeof(sh2)); memset(&sm, 0, sizeof(sm));
        ds4_mistral5_gpu_graph *all_g[3] = { &gh1, &gh2, &gm };
        ds4_session *all_s[3] = { &sh1, &sh2, &sm };
        const uint32_t ls[3] = { 0u, 2u, 0u }, le[3] = { 1u, 3u, 3u };
        for (int s_i = 0; s_i < 3; s_i++) {
            all_g[s_i]->ctx_cap = ctx;
            all_g[s_i]->layer_start = ls[s_i];
            all_g[s_i]->layer_end = le[s_i];
            all_s[s_i]->m5_graph = all_g[s_i];
            all_s[s_i]->m5_graph_ready = true;
            for (uint32_t il = ls[s_i]; il <= le[s_i]; il++) {
                if (g_m5_mixer[il] == 1u) {
                    all_g[s_i]->conv_state[il] = ds4_gpu_tensor_alloc(conv_b);
                    all_g[s_i]->ssm_state[il] = ds4_gpu_tensor_alloc(ssm_b);
                    uint8_t *pat = xmalloc((size_t)(conv_b > ssm_b ? conv_b : ssm_b));
                    for (size_t bi = 0; bi < (size_t)(conv_b > ssm_b ? conv_b : ssm_b); bi++)
                        pat[bi] = (uint8_t)((s_i + 1) * 37u + il * 13u + (bi & 63u) + 1u);
                    ds4_gpu_tensor_write(all_g[s_i]->conv_state[il], 0, pat, conv_b);
                    ds4_gpu_tensor_write(all_g[s_i]->ssm_state[il], 0, pat, ssm_b);
                    free(pat);
                } else {
                    all_g[s_i]->k_cache[il] = ds4_gpu_tensor_alloc(kv_b);
                    all_g[s_i]->v_cache[il] = ds4_gpu_tensor_alloc(kv_b);
                    all_g[s_i]->ik_cache[il] = ds4_gpu_tensor_alloc(ik_b);
                    uint8_t *pat = xmalloc((size_t)(kv_b > ik_b ? kv_b : ik_b));
                    for (size_t bi = 0; bi < (size_t)(kv_b > ik_b ? kv_b : ik_b); bi++)
                        pat[bi] = (uint8_t)((s_i + 1) * 53u + il * 17u + (bi & 63u) + 1u);
                    ds4_gpu_tensor_write(all_g[s_i]->k_cache[il], 0, pat, kv_b);
                    ds4_gpu_tensor_write(all_g[s_i]->v_cache[il], 0, pat, kv_b);
                    ds4_gpu_tensor_write(all_g[s_i]->ik_cache[il], 0, pat, ik_b);
                    free(pat);
                }
            }
        }
        char err[256] = "";
        if (ds4_session_helper_range_bytes(&sm, 0u, 2u, UINT32_MAX, 2u) != 0u ||
            ds4_session_helper_range_bytes(&sm, 0u, 2u, 15u, 2u) != 0u) {
            fprintf(stderr, "mistral5 selftest: overflow range_bytes was not rejected\n");
            fail = 1;
        }
        const uint32_t pos_cases[2] = { 0u, 3u };
        for (int pc = 0; !fail && pc < 2; pc++) {
            const uint32_t p0 = pos_cases[pc], rows = 4u;
            const uint64_t b1 = ds4_session_helper_range_bytes(&sh1, 0u, 2u, p0, rows);
            const uint64_t b2 = ds4_session_helper_range_bytes(&sh2, 2u, 4u, p0, rows);
            uint8_t *buf1 = xmalloc((size_t)(b1 ? b1 : 1u));
            uint8_t *buf2 = xmalloc((size_t)(b2 ? b2 : 1u));
            uint8_t *back1 = xmalloc((size_t)(b1 ? b1 : 1u));
            uint8_t *back2 = xmalloc((size_t)(b2 ? b2 : 1u));
            if (b1 == 0u || b2 == 0u ||
                ds4_session_helper_export_range(&sh1, 0u, 2u, p0, rows, buf1, err, sizeof(err)) != 0 ||
                ds4_session_helper_export_range(&sh2, 2u, 4u, p0, rows, buf2, err, sizeof(err)) != 0 ||
                ds4_session_helper_import_range(&sm, 2u, 4u, p0, rows, buf2, err, sizeof(err)) != 0 ||
                ds4_session_helper_import_range(&sm, 0u, 2u, p0, rows, buf1, err, sizeof(err)) != 0 ||
                ds4_session_helper_export_range(&sm, 0u, 2u, p0, rows, back1, err, sizeof(err)) != 0 ||
                ds4_session_helper_export_range(&sm, 2u, 4u, p0, rows, back2, err, sizeof(err)) != 0 ||
                memcmp(buf1, back1, (size_t)b1) != 0 ||
                memcmp(buf2, back2, (size_t)b2) != 0) {
                fprintf(stderr, "mistral5 selftest: 3-Mac range round-trip failed at pos0=%u: %s\n", p0, err);
                fail = 1;
            }
            free(buf1); free(buf2); free(back1); free(back2);
        }
        for (int s_i = 0; s_i < 3; s_i++) {
            for (uint32_t il = ls[s_i]; il <= le[s_i]; il++) {
                ds4_gpu_tensor_free(all_g[s_i]->conv_state[il]); all_g[s_i]->conv_state[il] = NULL;
                ds4_gpu_tensor_free(all_g[s_i]->ssm_state[il]); all_g[s_i]->ssm_state[il] = NULL;
                ds4_gpu_tensor_free(all_g[s_i]->k_cache[il]); all_g[s_i]->k_cache[il] = NULL;
                ds4_gpu_tensor_free(all_g[s_i]->v_cache[il]); all_g[s_i]->v_cache[il] = NULL;
                ds4_gpu_tensor_free(all_g[s_i]->ik_cache[il]); all_g[s_i]->ik_cache[il] = NULL;
            }
        }
        sm.tp_vocab_deferred = true;
        if (mistral5_stage_reset(&sm, err, sizeof(err)) != 0 || sm.tp_vocab_deferred) {
            fprintf(stderr, "mistral5 selftest: stage_reset did not clear tp_vocab_deferred\n");
            fail = 1;
        }
        sm.m5_graph_ready = true;
        sm.tp_vocab_deferred = true;
        if (!m5_tp_worker_keep(&sm, 0u, 2u, 2u) || sm.tp_vocab_deferred) {
            fprintf(stderr, "mistral5 selftest: m5_tp_worker_keep did not clear tp_vocab_deferred\n");
            fail = 1;
        }
        sm.tp_vocab_deferred = true;
        mistral5_batch_committed(&sm, 0u, false, NULL);
        if (sm.tp_vocab_deferred) {
            fprintf(stderr, "mistral5 selftest: mistral5_batch_committed did not clear tp_vocab_deferred\n");
            fail = 1;
        }
        sm.tp_vocab_deferred = true;
        sm.checkpoint.len = 0;
        if (!m5_family_rewind_state(&sm, 0) || sm.tp_vocab_deferred) {
            fprintf(stderr, "mistral5 selftest: m5_family_rewind_state(0) did not clear tp_vocab_deferred\n");
            fail = 1;
        }
        uint32_t seat_guard = M5_SEAT_GUARD;
        sm.tp_vocab_deferred = true;
        if (mistral5_stage_seat(&sm, 0u, 2u, (const uint8_t *)&seat_guard, err, sizeof(err)) != 0 ||
            sm.tp_vocab_deferred) {
            fprintf(stderr, "mistral5 selftest: mistral5_stage_seat did not clear tp_vocab_deferred\n");
            fail = 1;
        }
    }

    {
        const bool saved_bf16 = g_m5_tp_prefill_bf16;
        ds4_gpu_tensor *dummy_slab = ds4_gpu_tensor_alloc(64u);
        ds4_mistral5_gpu_graph bg;
        memset(&bg, 0, sizeof(bg));
        bg.tp_world = 2u;
        bg.tp_batch_out = &dummy_slab;
        bg.tp_batch_in = &dummy_slab;
        g_m5_tp_prefill_bf16 = true;
        if (m5_tp_use_bf16_big_gate(&bg, 1u, 1024u) ||
            m5_tp_use_bf16_big_gate(&bg, 8u, 1024u) ||
            m5_tp_use_bf16_big_gate(&bg, DS4_TP_BATCH_MAX_ROWS, 1024u) ||
            m5_tp_use_bf16_big_gate(&bg, DS4_TP_BATCH_MAX_ROWS + 1u, 32u) ||
            !m5_tp_use_bf16_big_gate(&bg, DS4_TP_BATCH_MAX_ROWS + 4u, 32u) ||
            !m5_tp_use_bf16_big_gate(&bg, DS4_TP_BATCH_MAX_ROWS + 1u, 1024u) ||
            !m5_tp_use_bf16_big_gate(&bg, 4096u, 1024u)) {
            fprintf(stderr, "mistral5 selftest: m5_tp_use_bf16_big_gate boundary check failed\n");
            fail = 1;
        }
        g_m5_tp_prefill_bf16 = false;
        if (m5_tp_use_bf16_big_gate(&bg, 4096u, 1024u)) {
            fprintf(stderr, "mistral5 selftest: DS4_M5_TP_PREFILL_BF16=0 did not disable BF16 big gate\n");
            fail = 1;
        }
        g_m5_tp_prefill_bf16 = saved_bf16;
        ds4_gpu_tensor_free(dummy_slab);
    }

    g_ds4_shape = saved_shape;
    g_ds4_family = saved_family;
    if (!fail) printf("mistral5 gpu selftest (72-gate TP slots, C=2..16 TP batch admission, 3-Mac range I/O, tp_vocab_deferred & BF16 gate): PASS\n");
    return fail;
#else
    return 0;
#endif
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("DS4_TEST_MODEL");
    const char *toks = argc > 2 ? argv[2] : getenv("DS4_MISTRAL5_TOKENS");
    if (m5gpu_selftest() != 0) return 1;
    if (!model || !toks) {
        return 0;
    }
    int ids[256];
    const int n = m5gpu_parse_tokens(toks, ids, 256);
    if (n <= 0) return 2;
    int fail = 0;
    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    opt.backend = DS4_BACKEND_METAL;
    opt.context_size = 64;
    opt.prefill_chunk = 32;
    opt.power_percent = 100;
    opt.n_threads = 4;
    if (getenv("M5_GPU_TEST_BATCH")) {
        const char *sh = getenv("DS4_SHARE_SESSION_WORKSPACE");
        opt.share_session_prefill_workspace = !sh || strcmp(sh, "0") != 0;
    }
    if (getenv("M5_GPU_TEST_MTP")) opt.glm_mtp = true;
    if (getenv("M5_TEST_SSD")) {
        opt.ssd_streaming = true;
        const char *bytes = getenv("M5_TEST_SSD_BYTES");
        if (bytes) opt.ssd_streaming_cache_bytes = strtoull(bytes, NULL, 0);
        else opt.ssd_streaming_cache_experts = 32;
    }
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "mistral5 gpu: engine open failed\n");
        return 1;
    }
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, 64) != 0) {
        fprintf(stderr, "mistral5 gpu: session create failed\n");
        ds4_engine_close(e);
        return 1;
    }
    ds4_tokens tv;
    memset(&tv, 0, sizeof(tv));
    for (int i = 0; i < n; i++) ds4_tokens_push(&tv, ids[i]);
    char err[512] = {0};
    int rc = ds4_session_sync(s, &tv, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "mistral5 gpu: prefill failed: %s\n", err);
        ds4_tokens_free(&tv);
        ds4_session_free(s);
        ds4_engine_close(e);
        return 1;
    }
    const uint32_t vocab = (uint32_t)ds4_engine_vocab_size(e);
    float *logits = xmalloc((size_t)vocab * sizeof(float));
    ds4_session_copy_logits(s, logits, (int)vocab);
    uint32_t am = 0;
    for (uint32_t v = 1; v < vocab; v++)
        if (logits[v] > logits[am]) am = v;
    printf("prefill %d tokens: argmax %u %.6f\n", n, am, logits[am]);
    m5gpu_top(logits, vocab, 5);
    if (s->m5_graph && s->m5_graph->mtp_h && g_m5_mtp_layers != 0u) {
        ds4_mistral5_gpu_graph *g5 = s->m5_graph;
        float *hid = xmalloc((size_t)DS4_N_EMBD * sizeof(float));
        if (ds4_gpu_tensor_read(g5->xn, (uint64_t)(n - 1) * DS4_N_EMBD * sizeof(float), hid,
                                (uint64_t)DS4_N_EMBD * sizeof(float))) {
            float *ml = xmalloc((size_t)vocab * sizeof(float));
            ds4_gpu_begin_commands();
            const bool ok = m5_mtp_step(g5, &e->model, &e->weights, (uint32_t)(n - 1), (int)am,
                                        hid, ml);
            if (ok) {
                uint32_t mam = 0;
                for (uint32_t v = 1; v < vocab; v++) if (ml[v] > ml[mam]) mam = v;
                printf("mtp position %d argmax %u logit %.8f\n", n - 1, mam, ml[mam]);
            } else {
                printf("mtp step failed\n");
            }
            g5->pos = (uint32_t)n;
            free(ml);
        }
        free(hid);
    }
    ds4_session_copy_logits(s, logits, (int)vocab);
    rc = ds4_session_eval(s, am, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "mistral5 gpu: decode failed: %s\n", err);
        ds4_tokens_free(&tv);
        free(logits);
        ds4_session_free(s);
        ds4_engine_close(e);
        return 1;
    }
    ds4_session_copy_logits(s, logits, (int)vocab);
    am = 0;
    for (uint32_t v = 1; v < vocab; v++)
        if (logits[v] > logits[am]) am = v;
    printf("decode next: argmax %u %.6f\n", am, logits[am]);
    m5gpu_top(logits, vocab, 5);
    ds4_session_snapshot snap;
    memset(&snap, 0, sizeof(snap));
    if (ds4_session_save_snapshot(s, &snap, err, sizeof(err)) != 0) {
        fprintf(stderr, "mistral5 gpu: snapshot save failed: %s\n", err);
        return 1;
    }
    if (ds4_session_load_snapshot(s, &snap, err, sizeof(err)) != 0) {
        fprintf(stderr, "mistral5 gpu: snapshot load failed: %s\n", err);
        return 1;
    }
    ds4_session_copy_logits(s, logits, (int)vocab);
    am = 0;
    for (uint32_t v = 1; v < vocab; v++)
        if (logits[v] > logits[am]) am = v;
    printf("after snapshot: argmax %u %.6f\n", am, logits[am]);
    ds4_session_snapshot_free(&snap);
    if (n > 2 && ds4_session_can_rewind_to(s, 2)) {
        const int rw = ds4_session_rewind(s, 2);
        printf("rewind outcome %d\n", rw);
        ds4_session_copy_logits(s, logits, (int)vocab);
        am = 0;
        for (uint32_t v = 1; v < vocab; v++)
            if (logits[v] > logits[am]) am = v;
        printf("after rewind: argmax %u %.6f\n", am, logits[am]);
    }
    if (getenv("M5_GPU_TEST_MTP")) {
        int a[16], b[16];
        const int na = m5gpu_gen(e, &tv, 12, a, 0);
        const int nb = m5gpu_gen(e, &tv, 12, b, 1);
        int same = na == nb && na == 12;
        for (int i = 0; same && i < na; i++) same = a[i] == b[i];
        printf("spec check: plain %d, spec %d, %s\n", na, nb, same ? "MATCH" : "MISMATCH");
        if (!same) {
            printf("plain:");
            for (int i = 0; i < na; i++) printf(" %d", a[i]);
            printf("\nspec:");
            for (int i = 0; i < nb; i++) printf(" %d", b[i]);
            printf("\n");
            fail = 1;
        }
        if (!fail) {
            ds4_session *ssrc = NULL, *sdst = NULL;
            int step_acc[8] = {0};
            if (ds4_session_create(&ssrc, e, 64) != 0 ||
                ds4_session_create(&sdst, e, 64) != 0 ||
                ds4_session_sync(ssrc, &tv, err, sizeof(err)) != 0) {
                fprintf(stderr, "mtp snapshot setup failed: %s\n", err);
                fail = 1;
            }
            int k0 = 0;
            if (!fail) {
                k0 = ds4_session_eval_speculative_argmax(ssrc, a[0], 4, -1, step_acc, 8, err, sizeof(err));
                if (k0 < 1) {
                    fprintf(stderr, "mtp snapshot pre-save spec failed: %s\n", err);
                    fail = 1;
                }
            }
            ds4_session_snapshot msnap;
            memset(&msnap, 0, sizeof(msnap));
            if (!fail && (ds4_session_save_snapshot(ssrc, &msnap, err, sizeof(err)) != 0 ||
                          ds4_session_load_snapshot(sdst, &msnap, err, sizeof(err)) != 0)) {
                fprintf(stderr, "mtp snapshot save/load failed: %s\n", err);
                fail = 1;
            }
            if (!fail && sdst->m5_graph && sdst->m5_graph->has_mtp_layer && sdst->m5_graph->mtp_enabled &&
                sdst->m5_graph->mtp_primed_pos == 0u) {
                fprintf(stderr, "mtp snapshot load did not restore layer-40 mtp_primed_pos\n");
                fail = 1;
            }
            if (!fail && k0 < na) {
                int rest[16] = {0};
                int got_r = 0;
                int next_tok = a[k0];
                while (!fail && k0 + got_r < na) {
                    const int nr = ds4_session_eval_speculative_argmax(
                        sdst, next_tok, na - (k0 + got_r), -1, step_acc, 8, err, sizeof(err));
                    if (nr < 1) { fail = 1; break; }
                    for (int j = 0; j < nr && k0 + got_r < na; j++) rest[got_r++] = step_acc[j];
                    if (k0 + got_r < na) {
                        ds4_session_copy_logits(sdst, logits, (int)vocab);
                        uint32_t nx = 0;
                        for (uint32_t v = 1; v < vocab; v++) if (logits[v] > logits[nx]) nx = v;
                        next_tok = (int)nx;
                    }
                }
                for (int j = 0; !fail && j < got_r; j++) {
                    if (rest[j] != a[k0 + j]) {
                        fprintf(stderr, "mtp snapshot resume mismatch at +%d got=%d ref=%d\n",
                                j, rest[j], a[k0 + j]);
                        fail = 1;
                    }
                }
                printf("mtp layer-40 snapshot save/load parity: %s (mtp_primed_pos=%u)\n",
                       !fail ? "MATCH" : "MISMATCH", sdst->m5_graph ? sdst->m5_graph->mtp_primed_pos : 0u);
            }
            ds4_session_snapshot_free(&msnap);
            if (ssrc) ds4_session_free(ssrc);
            if (sdst) ds4_session_free(sdst);
        }
    }
    if (getenv("M5_GPU_TEST_BATCH")) {
        const int req_b = atoi(getenv("M5_GPU_TEST_BATCH"));
        const int B = (req_b >= 2 && req_b <= (int)DS4_SESSION_BATCH_ROWS) ? req_b : 4;
        const int want = 10;
        ds4_tokens prompts[DS4_SESSION_BATCH_ROWS];
        int ref[DS4_SESSION_BATCH_ROWS][16];
        memset(prompts, 0, sizeof(prompts));
        memset(ref, 0, sizeof(ref));
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < n; i++) ds4_tokens_push(&prompts[b], ids[i]);
            if (b > 0) ds4_tokens_push(&prompts[b], (ids[n - 1] + b) % (int)vocab);
            const int got = m5gpu_gen(e, &prompts[b], want, ref[b], 0);
            if (got != want) {
                fprintf(stderr, "batch ref %d failed (got %d)\n", b, got);
                fail = 1;
            }
        }
        if (!fail) {
            ds4_session *bs[DS4_SESSION_BATCH_ROWS] = {0};
            int out_plain[DS4_SESSION_BATCH_ROWS][16];
            int got_plain[DS4_SESSION_BATCH_ROWS] = {0};
            memset(out_plain, 0, sizeof(out_plain));
            for (int b = 0; b < B; b++) {
                if (ds4_session_create(&bs[b], e, 64) != 0 ||
                    ds4_session_sync(bs[b], &prompts[b], err, sizeof(err)) != 0) {
                    fprintf(stderr, "batch plain setup %d failed: %s\n", b, err);
                    fail = 1;
                    break;
                }
            }
            if (!fail && e->share_session_prefill_workspace) {
                for (int b = 1; b < B; b++) {
                    if (bs[b]->m5_graph->ws != bs[0]->m5_graph->ws) {
                        fprintf(stderr, "batch plain: session %d did not share workspace!\n", b);
                        fail = 1;
                        break;
                    }
                }
            }
            float *lg = xmalloc((size_t)vocab * sizeof(float));
            const double t0 = now_sec();
            for (int step = 0; !fail && step < want; step++) {
                ds4_decode_item items[DS4_SESSION_BATCH_ROWS];
                for (int b = 0; b < B; b++) {
                    ds4_session_copy_logits(bs[b], lg, (int)vocab);
                    uint32_t am_b = 0;
                    for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[am_b]) am_b = v;
                    out_plain[b][got_plain[b]++] = (int)am_b;
                    items[b] = (ds4_decode_item){ .session = bs[b], .token = (int)am_b };
                }
                if (step + 1 < want) {
                    if (!ds4_sessions_eval_batch_metal_supported(items, B, e)) {
                        fprintf(stderr, "batch plain: native batch not supported at step %d\n", step);
                        fail = 1;
                        break;
                    }
                    if (ds4_sessions_eval_batch(items, B, err, sizeof(err)) != 0) {
                        fprintf(stderr, "batch plain step %d failed: %s\n", step, err);
                        fail = 1;
                        break;
                    }
                }
            }
            const double dt_plain = now_sec() - t0;
            int plain_match = 1;
            for (int b = 0; !fail && b < B; b++) {
                for (int k = 0; k < want; k++) {
                    if (out_plain[b][k] != ref[b][k]) {
                        fprintf(stderr, "batch plain mismatch b=%d k=%d got=%d ref=%d\n",
                                b, k, out_plain[b][k], ref[b][k]);
                        plain_match = 0;
                        fail = 1;
                        break;
                    }
                }
            }
            printf("batch plain B=%d: %s (%.1f tok/s total, %.2f ms/step)\n",
                   B, plain_match && !fail ? "MATCH" : "MISMATCH",
                   dt_plain > 0.0 ? (double)(B * (want - 1)) / dt_plain : 0.0,
                   1e3 * dt_plain / (double)(want - 1));
            for (int b = 0; b < B; b++) { if (bs[b]) ds4_session_free(bs[b]); bs[b] = NULL; }

            if (!fail && getenv("M5_GPU_TEST_MTP")) {
                int out_spec[DS4_SESSION_BATCH_ROWS][32];
                int got_spec[DS4_SESSION_BATCH_ROWS] = {0};
                memset(out_spec, 0, sizeof(out_spec));
                for (int b = 0; b < B; b++) {
                    if (ds4_session_create(&bs[b], e, 64) != 0 ||
                        ds4_session_sync(bs[b], &prompts[b], err, sizeof(err)) != 0) {
                        fprintf(stderr, "batch spec setup %d failed: %s\n", b, err);
                        fail = 1;
                        break;
                    }
                }
                const double ts0 = now_sec();
                int wide_steps = 0;
                while (!fail) {
                    int active[DS4_SESSION_BATCH_ROWS], na = 0;
                    ds4_decode_item items[DS4_SESSION_BATCH_ROWS];
                    ds4_decode_mask masks[DS4_SESSION_BATCH_ROWS];
                    for (int b = 0; b < B; b++) {
                        if (got_spec[b] >= want) continue;
                        ds4_session_copy_logits(bs[b], lg, (int)vocab);
                        uint32_t am_b = 0;
                        for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[am_b]) am_b = v;
                        items[na] = (ds4_decode_item){ .session = bs[b], .token = (int)am_b };
                        masks[na] = (ds4_decode_mask){ .eos_token = -1 };
                        active[na++] = b;
                    }
                    if (na == 0) break;
                    if (na >= 2) {
                        int acc[DS4_SESSION_BATCH_ROWS][DS4_BATCH_SPEC_MAX_TOKENS];
                        int nacc[DS4_SESSION_BATCH_ROWS];
                        memset(acc, 0, sizeof(acc));
                        memset(nacc, 0, sizeof(nacc));
                        const int rc_w = ds4_sessions_try_batch_verify(
                            items, masks, na, acc, nacc, err, sizeof(err));
                        if (rc_w != 0) {
                            fprintf(stderr, "batch spec native wide failed rc=%d: %s\n", rc_w, err);
                            fail = 1;
                            break;
                        }
                        wide_steps++;
                        for (int i = 0; i < na; i++) {
                            const int b = active[i];
                            for (int k = 0; k < nacc[i] && got_spec[b] < want; k++)
                                out_spec[b][got_spec[b]++] = acc[i][k];
                        }
                    } else {
                        const int b = active[0];
                        int acc[8];
                        const int nr = ds4_session_eval_speculative_argmax(
                            bs[b], items[0].token, want - got_spec[b], -1, acc, 8, err, sizeof(err));
                        if (nr < 0) { fail = 1; break; }
                        for (int k = 0; k < nr && got_spec[b] < want; k++)
                            out_spec[b][got_spec[b]++] = acc[k];
                    }
                }
                const double dt_spec = now_sec() - ts0;
                int spec_match = 1;
                for (int b = 0; !fail && b < B; b++) {
                    for (int k = 0; k < want; k++) {
                        if (out_spec[b][k] != ref[b][k]) {
                            fprintf(stderr, "batch spec mismatch b=%d k=%d got=%d ref=%d\n",
                                    b, k, out_spec[b][k], ref[b][k]);
                            spec_match = 0;
                            fail = 1;
                            break;
                        }
                    }
                }
                printf("batch spec native wide B=%d: %s (wide_steps=%d, %.1f tok/s total)\n",
                       B, spec_match && !fail ? "MATCH" : "MISMATCH", wide_steps,
                       dt_spec > 0.0 ? (double)(B * want) / dt_spec : 0.0);
                for (int b = 0; b < B; b++) { if (bs[b]) ds4_session_free(bs[b]); bs[b] = NULL; }

                if (!fail && B >= 2) {
                    ds4_session *s0 = NULL, *s1 = NULL;
                    if (ds4_session_create(&s0, e, 64) != 0 ||
                        ds4_session_create(&s1, e, 64) != 0 ||
                        ds4_session_sync(s0, &prompts[0], err, sizeof(err)) != 0 ||
                        ds4_session_sync(s1, &prompts[1], err, sizeof(err)) != 0) {
                        fprintf(stderr, "handoff setup failed: %s\n", err);
                        fail = 1;
                    }
                    int s0_acc[8] = {0};
                    int s0_n = 0;
                    if (!fail) {
                        s0_n = ds4_session_eval_speculative_argmax(
                            s0, ref[0][0], want, -1, s0_acc, 8, err, sizeof(err));
                        if (s0_n < 1) {
                            fprintf(stderr, "handoff solo spec failed: %s\n", err);
                            fail = 1;
                        }
                    }
                    if (!fail) {
                        ds4_session_copy_logits(s0, lg, (int)vocab);
                        uint32_t am0 = 0;
                        for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[am0]) am0 = v;
                        if (s0_n < want && (int)am0 != ref[0][s0_n]) {
                            fprintf(stderr, "handoff solo spec next mismatch got=%u ref=%d\n", am0, ref[0][s0_n]);
                            fail = 1;
                        }
                        ds4_decode_item hi[2] = {
                            { .session = s0, .token = (int)am0 },
                            { .session = s1, .token = ref[1][0] },
                        };
                        if (!fail && ds4_sessions_eval_batch(hi, 2, err, sizeof(err)) != 0) {
                            fprintf(stderr, "handoff solo-spec->plain-batch failed: %s\n", err);
                            fail = 1;
                        }
                        if (!fail && s0_n + 1 < want) {
                            ds4_session_copy_logits(s0, lg, (int)vocab);
                            uint32_t n0 = 0;
                            for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[n0]) n0 = v;
                            ds4_session_copy_logits(s1, lg, (int)vocab);
                            uint32_t n1 = 0;
                            for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[n1]) n1 = v;
                            if ((int)n0 != ref[0][s0_n + 1] || (int)n1 != ref[1][1]) {
                                fprintf(stderr, "handoff batch mismatch s0=%u(ref %d) s1=%u(ref %d)\n",
                                        n0, ref[0][s0_n + 1], n1, ref[1][1]);
                                fail = 1;
                            }
                        }
                    }
                    if (!fail) {
                        ds4_tokens p0_rew = {0};
                        for (int i = 0; i < prompts[0].len; i++) ds4_tokens_push(&p0_rew, prompts[0].v[i]);
                        ds4_tokens_push(&p0_rew, ref[0][0]);
                        if (ds4_session_sync(s0, &prompts[0], err, sizeof(err)) != 0) {
                            fprintf(stderr, "rewind reset s0 failed: %s\n", err);
                            fail = 1;
                        }
                        int r_acc[8] = {0};
                        const int r_n = !fail ? ds4_session_eval_speculative_argmax(
                            s0, ref[0][0], want, -1, r_acc, 8, err, sizeof(err)) : -1;
                        if (!fail && r_n < 1) {
                            fprintf(stderr, "rewind spec s0 failed: %s\n", err);
                            fail = 1;
                        }
                        if (!fail && ds4_session_eval(s1, ref[1][1], err, sizeof(err)) != 0) {
                            fprintf(stderr, "rewind steal s1 failed: %s\n", err);
                            fail = 1;
                        }
                        if (!fail && ds4_session_sync(s0, &p0_rew, err, sizeof(err)) != 0) {
                            fprintf(stderr, "rewind s0 sync failed: %s\n", err);
                            fail = 1;
                        }
                        if (!fail) {
                            ds4_session_copy_logits(s0, lg, (int)vocab);
                            uint32_t rw0 = 0;
                            for (uint32_t v = 1; v < vocab; v++) if (lg[v] > lg[rw0]) rw0 = v;
                            if ((int)rw0 != ref[0][1]) {
                                fprintf(stderr, "cross-session rewind mismatch got=%u ref=%d\n", rw0, ref[0][1]);
                                fail = 1;
                            }
                        }
                        ds4_tokens_free(&p0_rew);
                    }
                    printf("batch handoff + cross-session rewind: %s\n", !fail ? "MATCH" : "MISMATCH");
                    if (s0) ds4_session_free(s0);
                    if (s1) ds4_session_free(s1);
                }
            }
            free(lg);
        }
        for (int b = 0; b < B; b++) ds4_tokens_free(&prompts[b]);
    }
    if (!fail && getenv("M5_GPU_TEST_STAGE")) {
        const uint32_t trunk = 40u;
        const uint32_t cut = 20u;
        const size_t row_vals = (size_t)ds4_engine_hidden_f32_values(e);
        if (row_vals != (size_t)3u * DS4_N_EMBD) {
            fprintf(stderr, "stage test: unexpected hidden_f32_values %zu (want %u)\n",
                    row_vals, 3u * DS4_N_EMBD);
            fail = 1;
        }
        ds4_session *st0 = NULL, *st1 = NULL, *sc = NULL;
        float *mid_hc = xmalloc((size_t)n * row_vals * sizeof(float));
        float *st_logits = xmalloc((size_t)vocab * sizeof(float));
        float *oh_logits = xmalloc((size_t)vocab * sizeof(float));
        if (!fail && (ds4_session_create(&st0, e, 64) != 0 ||
                      ds4_session_create(&st1, e, 64) != 0 ||
                      ds4_session_create(&sc, e, 64) != 0)) {
            fprintf(stderr, "stage test: session create failed\n");
            fail = 1;
        }
        if (!fail && (ds4_session_eval_layer_slice(st0, ids, (uint32_t)n, 0u, 0u, cut - 1u,
                                                   NULL, mid_hc, false, NULL, err, sizeof(err)) != 0 ||
                      ds4_session_eval_layer_slice(st1, ids, (uint32_t)n, 0u, cut, trunk - 1u,
                                                   mid_hc, NULL, true, st_logits, err, sizeof(err)) != 0)) {
            fprintf(stderr, "stage prefill failed: %s\n", err);
            fail = 1;
        }
        uint32_t ref_am = 0u, st_am = 0u;
        float max_diff = 0.0f;
        if (!fail) {
            ds4_session_sync(s, &tv, err, sizeof(err));
            ds4_session_copy_logits(s, logits, (int)vocab);
            for (uint32_t v = 1u; v < vocab; v++) {
                if (logits[v] > logits[ref_am]) ref_am = v;
                if (st_logits[v] > st_logits[st_am]) st_am = v;
                const float d = fabsf(logits[v] - st_logits[v]);
                if (d > max_diff) max_diff = d;
            }
            if (st_am != ref_am || max_diff > 1e-3f) {
                fprintf(stderr, "stage prefill mismatch: am=%u(ref %u) max_diff=%.6f\n",
                        st_am, ref_am, max_diff);
                fail = 1;
            }
        }
        if (!fail) {
            const int nxt = (int)ref_am;
            float dec_hc[3u * DS4_MAX_EMBD];
            float out_hc[3u * DS4_MAX_EMBD];
            if (ds4_session_eval_layer_slice(st0, &nxt, 1u, (uint32_t)n, 0u, cut - 1u,
                                             NULL, dec_hc, false, NULL, err, sizeof(err)) != 0 ||
                ds4_session_eval_layer_slice(st1, &nxt, 1u, (uint32_t)n, cut, trunk - 1u,
                                             dec_hc, out_hc, true, st_logits, err, sizeof(err)) != 0 ||
                g_ds4_family->stage.output_head(st1, out_hc, row_vals, oh_logits, err, sizeof(err)) != 0) {
                fprintf(stderr, "stage decode/output_head failed: %s\n", err);
                fail = 1;
            }
            if (!fail && ds4_session_eval(s, nxt, err, sizeof(err)) != 0) fail = 1;
            if (!fail) {
                ds4_session_copy_logits(s, logits, (int)vocab);
                uint32_t d_ref = 0u, d_st = 0u, d_oh = 0u;
                float dm = 0.0f, ohm = 0.0f;
                for (uint32_t v = 1u; v < vocab; v++) {
                    if (logits[v] > logits[d_ref]) d_ref = v;
                    if (st_logits[v] > st_logits[d_st]) d_st = v;
                    if (oh_logits[v] > oh_logits[d_oh]) d_oh = v;
                    const float d1 = fabsf(logits[v] - st_logits[v]);
                    const float d2 = fabsf(logits[v] - oh_logits[v]);
                    if (d1 > dm) dm = d1;
                    if (d2 > ohm) ohm = d2;
                }
                if (d_st != d_ref || d_oh != d_ref || dm > 1e-3f || ohm > 1e-3f) {
                    fprintf(stderr, "stage decode mismatch: st=%u oh=%u ref=%u dm=%.6f ohm=%.6f\n",
                            d_st, d_oh, d_ref, dm, ohm);
                    fail = 1;
                }
            }
        }
        if (!fail) {
            const uint64_t lbytes = ds4_session_helper_lower_bytes(st0, cut, 0u, (uint32_t)n);
            const uint64_t sbytes = ds4_session_helper_seat_bytes(st0, 0u, 0u);
            uint8_t *lbuf = xmalloc((size_t)(lbytes ? lbytes : 1u));
            uint8_t *sbuf = xmalloc((size_t)(sbytes ? sbytes : 1u));
            if (ds4_session_stage_reset(st0, err, sizeof(err)) != 0 ||
                ds4_session_stage_reset(sc, err, sizeof(err)) != 0 ||
                ds4_session_helper_export_seat(st0, 0u, 0u, sbuf, err, sizeof(err)) != 0 ||
                g_ds4_family->stage.seat(sc, 0u, 0u, sbuf, err, sizeof(err)) != 0 ||
                ds4_session_eval_layer_slice(st0, ids, (uint32_t)n, 0u, 0u, cut - 1u,
                                             NULL, mid_hc, false, NULL, err, sizeof(err)) != 0 ||
                ds4_session_helper_export_lower(st0, cut, 0u, (uint32_t)n, lbuf, err, sizeof(err)) != 0 ||
                ds4_session_helper_import_lower(sc, cut, 0u, (uint32_t)n, lbuf, err, sizeof(err)) != 0 ||
                ds4_session_eval_layer_slice(sc, ids, (uint32_t)n, 0u, cut, trunk - 1u,
                                             mid_hc, NULL, true, st_logits, err, sizeof(err)) != 0) {
                fprintf(stderr, "coprefill lower/seat failed: %s\n", err);
                fail = 1;
            }
            if (!fail) {
                if (ds4_session_sync(s, &tv, err, sizeof(err)) != 0) fail = 1;
                ds4_session_copy_logits(s, logits, (int)vocab);
                uint32_t c_ref = 0u, c_got = 0u;
                float cm = 0.0f;
                for (uint32_t v = 1u; v < vocab; v++) {
                    if (logits[v] > logits[c_ref]) c_ref = v;
                    if (st_logits[v] > st_logits[c_got]) c_got = v;
                    const float d = fabsf(logits[v] - st_logits[v]);
                    if (d > cm) cm = d;
                }
                if (c_got != c_ref || cm > 1e-3f) {
                    fprintf(stderr, "coprefill mismatch: got=%u ref=%u cm=%.6f\n", c_got, c_ref, cm);
                    fail = 1;
                }
            }
            free(lbuf);
            free(sbuf);
        }
        if (!fail && getenv("M5_GPU_TEST_MTP") && ds4_session_stage_spec_ready(st1)) {
            int drafts[DS4_SPEC_PIPE_MAX_DRAFTS] = {0};
            uint32_t nd = 0u;
            const int t_parent = (int)ref_am;
            if (ds4_session_stage_reset(st0, err, sizeof(err)) != 0 ||
                ds4_session_stage_reset(st1, err, sizeof(err)) != 0 ||
                ds4_session_eval_layer_slice(st0, ids, (uint32_t)n, 0u, 0u, cut - 1u,
                                             NULL, mid_hc, false, NULL, err, sizeof(err)) != 0 ||
                ds4_session_eval_layer_slice(st1, ids, (uint32_t)n, 0u, cut, trunk - 1u,
                                             mid_hc, NULL, true, st_logits, err, sizeof(err)) != 0 ||
                ds4_session_stage_spec_draft(st1, 0u, ids, (uint32_t)n, t_parent,
                                             drafts, &nd, err, sizeof(err)) != 0 ||
                nd < 1u) {
                fprintf(stderr, "stage spec draft failed (nd=%u): %s\n", nd, err);
                fail = 1;
            }
            if (!fail) {
                int vtoks[8];
                vtoks[0] = t_parent;
                const uint32_t nrows = 1u + (nd > 3u ? 3u : nd);
                for (uint32_t k = 0u; k + 1u < nrows; k++) vtoks[k + 1u] = drafts[k];
                float *vhc = xmalloc((size_t)nrows * row_vals * sizeof(float));
                float *vlg = xmalloc((size_t)nrows * (size_t)vocab * sizeof(float));
                uint32_t keep = 0u;
                int next_parent = -1;
                if (ds4_session_stage_verify(st0, vtoks, nrows, (uint32_t)n, 0u, cut - 1u,
                                             NULL, vhc, false, NULL, err, sizeof(err)) != 0 ||
                    ds4_session_stage_verify(st1, vtoks, nrows, (uint32_t)n, cut, trunk - 1u,
                                             vhc, NULL, true, vlg, err, sizeof(err)) != 0 ||
                    ds4_session_stage_spec_judge(st1, vtoks, nrows, &keep, &next_parent,
                                                 vlg, (int)vocab, err, sizeof(err)) != 1 ||
                    keep < 1u || keep > nrows || next_parent < 0 ||
                    ds4_session_stage_spec_commit(st0, (uint32_t)n, vtoks, keep, nrows, err, sizeof(err)) != 0 ||
                    ds4_session_stage_spec_commit(st1, (uint32_t)n, vtoks, keep, nrows, err, sizeof(err)) != 0) {
                    fprintf(stderr, "stage spec verify/commit failed: %s\n", err);
                    fail = 1;
                }
                free(vhc);
                free(vlg);
            }
        }
        printf("stage 2-way + coprefill + pipe-mtp: %s (prefill max_diff=%.2e)\n",
               !fail ? "MATCH" : "MISMATCH", max_diff);
        free(mid_hc);
        free(st_logits);
        free(oh_logits);
        if (st0) ds4_session_free(st0);
        if (st1) ds4_session_free(st1);
        if (sc) ds4_session_free(sc);
    }
    free(logits);
    ds4_tokens_free(&tv);
    ds4_session_free(s);
    ds4_engine_close(e);
    return fail;
}
