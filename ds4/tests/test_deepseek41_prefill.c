#include "../ds4_unity.c"
#include <assert.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); goto done; \
} } while (0)

static int check_dispatch(void) {
    int rc = 1;
    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    ds4_weights weights = {0};
    ds4_tensor gate = {.type = DS4_TENSOR_IQ2_XXS}, down = {.type = DS4_TENSOR_Q2_K};
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        weights.layer[il].ffn_gate_exps = weights.layer[il].ffn_up_exps = &gate;
        weights.layer[il].ffn_down_exps = &down;
    }
    ds41_gpu_graph g = {.ctx = 131072, .prefill_cap = 8192,
        .carry_cap = 32768, .streaming = true, .tp_world = 1};
    const uint32_t half = DS4_N_LAYER * DS4_N_EXPERT / 2u;
    const uint32_t saved = ds4_gpu_stream_expert_cache_configured_count();
    ds4_gpu_set_ssd_streaming(true);
    const uint32_t remaining[] = {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 255, 256, 257, 511, 512, 513, 1023, 1024,
        2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
        16383, 16384, 16385, 32767, 32768, 32769, 65536};
    const uint32_t cold[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 256, 257, 511, 512, 513, 1023, 1024,
        2047, 2048, 2048, 4095, 4096, 4096, 8191, 8192, 8192,
        14336, 16384, 16384, 30720, 32768, 32768, 32768};
    _Static_assert(sizeof(remaining) == sizeof(cold), "prefill dispatch table sizes");
    for (uint32_t cache = half - 1; cache <= half; cache++) {
        ds4_gpu_set_streaming_expert_cache_budget(cache);
        for (uint32_t warm = 0; warm < 2; warm++) {
            g.pos = warm;
            for (size_t i = 0; i < sizeof(remaining) / sizeof(*remaining); i++) {
                uint32_t expected = cold[i];
#ifdef __APPLE__
                if (warm && cache == half && remaining[i] < 1024) expected = 1;
#elif !defined(DS4_ROCM_BUILD)
                if (remaining[i] > 2048 && remaining[i] < 8192 && remaining[i] % 2048 >= 256)
                    expected = remaining[i];
#endif
                if (ds41_prefill_count(&g, remaining[i]) != expected)
                    fprintf(stderr, "dispatch cache=%u configured=%u warm=%u remaining=%u expected=%u actual=%u\n",
                        cache, ds4_gpu_stream_expert_cache_configured_count(), warm,
                        remaining[i], expected, ds41_prefill_count(&g, remaining[i]));
                CHECK(ds41_prefill_count(&g, remaining[i]) == expected);
                uint32_t small = 0;
#ifndef __APPLE__
                if (remaining[i] >= 2 && remaining[i] < 256)
                    small = remaining[i] < 8 ? remaining[i] : 8;
#endif
                CHECK(ds41_short_prefill_count(&g, &weights, remaining[i]) == small);
            }
        }
    }
    g.pos = 0;
    CHECK(ds41_prefill_count(&g, 2304) == 2048);
    CHECK(ds41_prefill_count(&g, 3071) == 2048);
    g.tp_world = 2;
    g.streaming = false;
    for (size_t i = 0; i < sizeof(remaining) / sizeof(*remaining); i++) {
        uint32_t expected = cold[i], small = 0;
        switch (remaining[i]) {
        case 8193: expected = 4097; break;
        case 16383: case 16384: case 32767: case 32768: case 65536: expected = 8192; break;
        case 16385: expected = 5462; break;
        case 32769: expected = 6554; break;
        default: break;
        }
#ifdef __APPLE__
        if (remaining[i] >= 32 && remaining[i] < 256) expected = remaining[i];
#else
        if (remaining[i] >= 2 && remaining[i] < 256)
            small = remaining[i] < 8 ? remaining[i] : 8;
#endif
        CHECK(ds41_prefill_count(&g, remaining[i]) == expected);
        CHECK(ds41_short_prefill_count(&g, &weights, remaining[i]) == small);
    }
    CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", "40,24", 1) == 0);
    CHECK(setenv("DS4_V41_TP_ROWS_SPLIT_SUFFIX", "0", 1) == 0);
    g.layer_end = DS4_N_LAYER - 1u;
    g.pos = 6144;
    CHECK(ds41_rows_take(&g, 6161));
    CHECK(ds41_prefill_count(&g, 6161) == 6161);
    g.pos = 8192;
    CHECK(!ds41_rows_take(&g, 4113));
    CHECK(ds41_prefill_count(&g, 4113) == 4096);
    g.pos = 0;
    ds4_session *cold_session = ds4_session_new_test_checkpoint(NULL, 0);
    ds4_engine *cold_engine = ds4_engine_new_test_dummy();
    CHECK(cold_session && cold_engine);
    cold_engine->weights = weights;
    ds4_session_test_set_engine(cold_session, cold_engine);
    cold_session->ds41_graph = g;
    cold_session->ds41_graph_ready = true;
    CHECK(ds41_family_cold_store_len(cold_session, 12305, 10240) == 6144);
    CHECK(ds41_family_cold_store_len(cold_session, 4113, 2048) == 0);
    CHECK(setenv("DS4_V41_TP_ROWS_SPLIT_SUFFIX", "1", 1) == 0);
    CHECK(ds41_family_cold_store_len(cold_session, 12305, 10240) == 10240);
    CHECK(ds41_family_cold_store_len(cold_session, 4113, 2048) == 2048);
    ds4_session_free_test_checkpoint(cold_session);
    free(cold_engine);
    g.pos = 8192;
    CHECK(ds41_rows_take(&g, 4113) && ds41_prefill_count(&g, 4113) == 4113);
    CHECK(ds41_rows_take(&g, 342) && !ds41_rows_take(&g, 341));
    g.prefill_cap = 4096;
    CHECK(!ds41_prefill_pass_at(&g, &weights, 5080, false).defer_decoder);
    CHECK(ds41_prefill_pass_at(&g, &weights, 5082, false).defer_decoder);
    g.prefill_cap = 8192;
    const char *launches[] = {"40,24", "13,7", "24,40", "65,18,17", "17,18,65", "4,2,1,1"};
    for (size_t s = 0; s < 2u * sizeof(launches) / sizeof(*launches); s++) {
        const char *shares = launches[s / 2u];
        ds4_rows_plan even = {.epoch = 1};
        CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", shares, 1) == 0);
        g.tp_world = 1;
        for (const char *c = shares; *c; c++) g.tp_world += *c == ',';
        for (uint32_t r = 0; r < g.tp_world; r++)
            even.weight[r] = (uint8_t)(DS4_ROWS_PLAN_WEIGHTS / g.tp_world +
                                       (r ? 0u : DS4_ROWS_PLAN_WEIGHTS % g.tp_world));
        for (uint32_t T = 256; T <= 8192; T += 37) {
            for (g.pos = 8192; g.pos < 8194; g.pos++) {
                const char *why = NULL;
                if (!ds41_rows_table(&g, T, s % 2u ? &even : NULL, &why)) continue;
                for (uint32_t il = 1; il < DS4_N_LAYER; il++) {
                    uint32_t main_rows = 0;
                    for (uint32_t r = 0; r < g.tp_world; r++) {
                        uint32_t a0 = 0, was = 0, w0 = 0, qa0 = 0, qw0 = 0, q = r;
                        const uint32_t an = ds41_rows_active(&g, il, r, &a0);
                        const uint32_t had = ds41_rows_active(&g, il - 1u, r, &was);
                        const uint32_t wn = ds41_rows_warm_rows(&g, il, r, &w0);
                        const uint32_t R0 = g.rows_row0[r], got = ds41_rows_raw_rows(&g, il, r);
                        const uint32_t need = a0 - (a0 < 127u ? a0 : 127u);
                        main_rows += an;
                        CHECK(!wn || (w0 >= was && w0 + wn <= was + had));
                        if (!an) continue;
                        CHECK(!wn || w0 + wn == a0);
                        CHECK(got ? R0 - got == need && (wn ? w0 : a0) == R0 : (wn ? w0 : a0) == need);
                        for (uint32_t p = 0; p < g.tp_world; p++)
                            if (R0 && g.rows_row0[p] + g.rows_n[p] == R0) q = p;
                        if (!got) continue;
                        const uint32_t qn = ds41_rows_active(&g, il, q, &qa0);
                        const uint32_t qwn = ds41_rows_warm_rows(&g, il, q, &qw0);
                        CHECK(q != r && R0 - got >= (qwn ? qw0 : qn ? qa0 : R0));
                        CHECK(qn || qw0 + qwn == R0);
                    }
                    CHECK(main_rows == T - ds41_rows_first(&g, il));
                }
            }
        }
    }
    CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", "40,24", 1) == 0);
    g.tp_world = 2;
    g.pos = 8192;
    const ds4_rows_plan moved = {.epoch = 1, .weight = {44, 20}}, turned = {.epoch = 2, .weight = {24, 40}};
    const ds4_rows_plan starving = {.epoch = 3, .weight = {63, 1}};
    const char *cut_why = NULL;
    CHECK(ds41_rows_table(&g, 8192, NULL, &cut_why) && !cut_why && g.rows_tail == 0 &&
          g.rows_row0[1] == 0 && g.rows_n[1] == 3072 && g.rows_row0[0] == 3072 && g.rows_n[0] == 5120);
    CHECK(ds41_rows_table(&g, 8192, &moved, &cut_why) && !cut_why && g.rows_tail == 0 &&
          g.rows_row0[1] == 0 && g.rows_n[1] == 2560 && g.rows_row0[0] == 2560 && g.rows_n[0] == 5632);
    CHECK(ds41_rows_table(&g, 8192, &turned, &cut_why) && !cut_why && g.rows_tail == 0 &&
          g.rows_row0[1] == 0 && g.rows_n[1] == 5120 && g.rows_row0[0] == 5120 && g.rows_n[0] == 3072);
    CHECK(ds41_rows_table(&g, 4096, &starving, &cut_why) && !cut_why && g.rows_tail == 0 &&
          g.rows_n[1] == 1536 && g.rows_n[0] == 2560);
    CHECK(ds41_rows_take(&g, 4096));
    g.pos = 8194;
    CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", "24,40", 1) == 0);
    g.tp_world = 2;
    ds41_dfly_state dfly = {0};
    g.dfly = &dfly;
    const char *why = NULL;
    CHECK(ds41_rows_table(&g, 4096, NULL, &why) && g.rows_tail == 0 && g.rows_row0[0] + g.rows_n[0] == 4096);
    {
        ds41_gpu_graph peer = g;
        peer.dfly = NULL;
        const char *peer_why = NULL;
        CHECK(ds41_rows_table(&peer, 4096, NULL, &peer_why) && peer.rows_tail == g.rows_tail &&
              !memcmp(peer.rows_row0, g.rows_row0, sizeof(g.rows_row0)) &&
              !memcmp(peer.rows_n, g.rows_n, sizeof(g.rows_n)));
        CHECK(unsetenv("DS4_TP_PREFILL_ROWS_SHARES") == 0);
        g.pos = 0;
        peer = g;
        peer.dfly = NULL;
        why = peer_why = NULL;
        CHECK(ds41_rows_table(&g, 1267, NULL, &why) && ds41_rows_table(&peer, 1267, NULL, &peer_why) &&
              g.rows_tail == 0 && peer.rows_tail == g.rows_tail &&
              !memcmp(peer.rows_row0, g.rows_row0, sizeof(g.rows_row0)) &&
              !memcmp(peer.rows_n, g.rows_n, sizeof(g.rows_n)));
        CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", "17,18,65", 1) == 0);
        g.tp_world = 3;
        peer = g;
        peer.dfly = NULL;
        why = peer_why = NULL;
        CHECK(ds41_rows_table(&g, 4096, NULL, &why) && ds41_rows_table(&peer, 4096, NULL, &peer_why) &&
              g.rows_tail == 0 && peer.rows_tail == g.rows_tail &&
              !memcmp(peer.rows_row0, g.rows_row0, sizeof(g.rows_row0)) &&
              !memcmp(peer.rows_n, g.rows_n, sizeof(g.rows_n)));
        CHECK(setenv("DS4_V41_TP_ROWS_SPLIT_SUFFIX", "0", 1) == 0);
        g.tp_world = 2;
        CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", "24,40", 1) == 0);
        peer = g;
        peer.dfly = NULL;
        why = peer_why = NULL;
        CHECK(ds41_rows_table(&g, 8192, NULL, &why) && ds41_rows_table(&peer, 8192, NULL, &peer_why) &&
              g.rows_tail == 1 && peer.rows_tail == g.rows_tail &&
              !memcmp(peer.rows_row0, g.rows_row0, sizeof(g.rows_row0)) &&
              !memcmp(peer.rows_n, g.rows_n, sizeof(g.rows_n)));
    }
    g.dfly = NULL;
    g.pos = 0;
    CHECK(unsetenv("DS4_V41_TP_ROWS_SPLIT_SUFFIX") == 0);
    CHECK(unsetenv("DS4_TP_PREFILL_ROWS_SHARES") == 0);
    CHECK(setenv("DS4_METAL_DISABLE_V41_TP_SMALL_PREFILL", "1", 1) == 0);
    CHECK(ds41_prefill_count(&g, 255) == 1);
    CHECK(ds41_short_prefill_count(&g, &weights, 255) == 0);
    CHECK(unsetenv("DS4_METAL_DISABLE_V41_TP_SMALL_PREFILL") == 0);
    const char *ablations[] = {"DS4_METAL_DISABLE_V41_BATCH_ATTN",
        "DS4_METAL_DISABLE_V41_BATCH_CORE", "DS4_METAL_DISABLE_V41_BATCH_MOE",
        "DS4_METAL_DISABLE_V41_BATCH_HC", "DS4_METAL_DISABLE_V41_LAYER_PREFILL"};
    for (size_t i = 0; i < sizeof(ablations) / sizeof(*ablations); i++) {
        CHECK(setenv(ablations[i], "1", 1) == 0);
        CHECK(ds41_prefill_count(&g, 65536) == 1);
        CHECK(unsetenv(ablations[i]) == 0);
    }
    g.tp_world = 1;
    CHECK(ds41_prefill_count(&g, 7) == 1);
    CHECK(ds41_prefill_count(&g, 8) == 8);
    for (size_t i = 0; i < sizeof(remaining) / sizeof(*remaining); i++)
        CHECK(ds41_prefill_count(&g, remaining[i]) ==
            (remaining[i] >= 8 && remaining[i] < 256 ? remaining[i] : cold[i]));
    ds4_imatrix_collector imatrix = {0};
    g.imatrix = &imatrix;
    CHECK(ds41_prefill_count(&g, 65536) == 1);
    g.imatrix = NULL;
    g.carry_cap = 0;
    CHECK(ds41_prefill_count(&g, 65536) == 2048);
    g.prefill_cap = 1024;
    CHECK(ds41_prefill_count(&g, 4096) == 1024);
    g.prefill_cap = 8192;
    CHECK(ds41_encoder_chunk_cap(&g, 8191) == 4096);
    CHECK(ds41_encoder_chunk_cap(&g, 8192) == 4096);
    CHECK(ds41_encoder_chunk_cap(&g, 16383) == 4096);
    CHECK(ds41_encoder_chunk_cap(&g, 16384) == 8192);
    puts("V4.1 cold/warm and TP prefill dispatch, tile boundaries and debug/imatrix fallbacks: PASS");
    rc = 0;
done:
    ds4_gpu_set_streaming_expert_cache_budget(saved);
    ds4_gpu_set_ssd_streaming(false);
    return rc;
}

typedef struct {
    ds4_session *session;
    int target, current, frontier;
    unsigned callbacks, scalar, batches, short_batches, deferred, displays;
    bool partial_checked, final_checked;
    double begin, first_display;
} prefill_progress;

static void progress_note(void *ud, const char *event, int current, int total) {
    prefill_progress *p = ud;
    ds4_session *s = p->session;
    assert(total == p->target && current >= p->current && current <= total);
    p->current = current;
    p->callbacks++;
    if (!strcmp(event, "prefill_display")) {
        if (!p->displays++) p->first_display = now_sec() - p->begin;
        assert(!s->ds41_graph.valid);
        if (!p->partial_checked) {
            ds4_session_snapshot snap = {0};
            char err[256];
            assert(ds4_session_save_snapshot(s, &snap, err, sizeof(err)) != 0);
            ds4_session_snapshot_free(&snap);
            p->partial_checked = true;
        }
    } else {
        assert(!strcmp(event, "prefill_chunk"));
        if (current != p->frontier) {
            const int count = current - p->frontier;
            ds41_gpu_graph before = s->ds41_graph;
            before.pos = (uint32_t)p->frontier;
            const uint32_t small = ds41_short_prefill_count(&before, &s->engine->weights,
                (uint32_t)(total - p->frontier));
            assert((uint32_t)count == (small ? small : ds41_prefill_count(&before,
                (uint32_t)(total - p->frontier))));
            if (count == 1) p->scalar++;
            else if (small) p->short_batches++;
            else p->batches++;
            if (!s->ds41_graph.valid) p->deferred++;
            p->frontier = current;
        }
        if (s->checkpoint_valid) {
            assert(current == total && s->ds41_graph.valid);
            p->final_checked = true;
        }
    }
}

static bool cancel_after_display(void *ud) {
    return ((prefill_progress *)ud)->displays >= 2;
}

static bool state_equal(ds4_session *a, ds4_session *b) {
    if (!a->checkpoint_valid || !b->checkpoint_valid ||
        !a->ds41_graph.valid || !b->ds41_graph.valid ||
        ds4_session_pos(a) != ds4_session_pos(b) ||
        memcmp(&a->ds41_graph.history, &b->ds41_graph.history,
            sizeof(a->ds41_graph.history))) return false;
    ds41_state_span sa[64], sb[64];
    uint32_t n = ds41_state_spans(&a->ds41_graph, a->ds41_graph.pos, sa);
    if (n != ds41_state_spans(&b->ds41_graph, b->ds41_graph.pos, sb)) return false;
    for (uint32_t i = 0; i < n; i++) {
        const size_t bytes = (size_t)sa[i].bytes;
        void *left = malloc(bytes), *right = malloc(bytes);
        const bool readable = left && right && sa[i].bytes == sb[i].bytes &&
            ds4_gpu_tensor_read(sa[i].tensor, 0, left, bytes) &&
            ds4_gpu_tensor_read(sb[i].tensor, 0, right, bytes);
        const bool equal = readable && memcmp(left, right, bytes) == 0;
        if (!equal) {
            fprintf(stderr, "frontier=%d cache span=%u differs (%llu bytes)\n",
                ds4_session_pos(a), i, (unsigned long long)sa[i].bytes);
            if (readable) {
                unsigned different = 0;
                float worst = 0;
                const float *x = left, *y = right;
                for (size_t j = 0; j < bytes / sizeof(float); j++) {
                    if (x[j] == y[j]) continue;
                    if (different++ < 4) fprintf(stderr, "  cache[%zu] %.9g != %.9g\n", j, x[j], y[j]);
                    const float gap = fabsf(x[j] - y[j]);
                    if (!isfinite(gap) || gap > worst) worst = gap;
                }
                fprintf(stderr, "  differing=%u worst=%g\n", different, worst);
            }
            free(left); free(right);
            return false;
        }
        free(left); free(right);
    }
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(a->logits[i]) || a->logits[i] != b->logits[i]) {
            fprintf(stderr, "frontier=%d logit=%u control=%.9g mixed=%.9g\n",
                ds4_session_pos(a), i, a->logits[i], b->logits[i]);
            return false;
        }
    }
    return true;
}

typedef enum {
    PREFILL_METAL, PREFILL_CUDA, PREFILL_CUDA_LONG,
    PREFILL_CUDA_DEFERRED, PREFILL_CUDA_SMALL
} prefill_test_mode;

static int check_mixed(const char *model, const char *prompt_path,
                       const ds4_tp_options *tp_opt, bool resident, prefill_test_mode mode) {
    const bool cuda = mode != PREFILL_METAL;
    const bool cuda_long = mode == PREFILL_CUDA_LONG || mode == PREFILL_CUDA_DEFERRED;
    const bool deferred_only = mode == PREFILL_CUDA_DEFERRED;
    const bool cuda_small = mode == PREFILL_CUDA_SMALL;
    ds4_engine *engine = NULL;
    ds4_tp *tp = NULL;
    ds4_session *control = NULL, *mixed = NULL;
    ds4_session_snapshot snap = {0};
    ds4_tokens tokens = {0};
    char *prompt = NULL, err[256] = {0};
    size_t bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = model,
        .backend = cuda ? DS4_BACKEND_CUDA : DS4_BACKEND_METAL,
        .context_size = cuda ? (cuda_long ? 65536 : 16384) : 131072, .power_percent = 100,
        .ssd_streaming = !tp_opt && !resident,
        .ssd_streaming_cache_bytes = tp_opt || resident ? 0 : UINT64_C(64) << 30};
    if (tp_opt) opt.tp = *tp_opt;
    CHECK(imatrix_read_text_file(prompt_path, &prompt, &bytes));
    CHECK(ds4_engine_open(&engine, &opt) == 0);
    if (tp_opt) {
        ds4_tp_identity id = {
            .gguf_bytes = ds4_engine_model_bytes(engine),
            .model_id = (uint32_t)ds4_engine_model_id(engine),
            .n_layer = (uint32_t)ds4_engine_tp_layer_count(engine),
            .n_embd = (uint32_t)ds4_engine_embd_dim(engine),
            .n_vocab = (uint32_t)ds4_engine_vocab_size(engine),
            .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(engine),
            .ctx_size = (uint32_t)opt.context_size,
        };
        ds4_engine_tp_gate_schedule(engine, &id.gate_slot_start,
            &id.gate_slot_step, &id.gates_per_token, id.gate_slot_mask);
        CHECK(ds4_tp_create(&tp, tp_opt, &id, err, sizeof(err)));
        CHECK(ds4_engine_tp_bind(engine, tp, err, sizeof(err)));
    }
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    CHECK(tokens.len > (cuda ? opt.context_size : resident ? 131072 : 120000));
    CHECK(ds4_session_create(&control, engine, opt.context_size) == 0);
    CHECK(ds4_session_create(&mixed, engine, opt.context_size) == 0);
    const int ordinary_appends[] = {127, 1, 255, 256, 257, 1023, 1024, 4095, 4096,
        8191, 8192, 16383, 16384, 49153, 129, 4096, 16383};
    const int small_appends[] = {7, 1, 8, 9, 15, 16, 17, 31, 1, 32, 63, 64, 65, 127, 128, 129,
        255, 256, 257, 511, 512, 513, 1023, 1024};
    const int *appends = cuda_small ? small_appends : ordinary_appends;
    const size_t n_appends = cuda_small ? sizeof(small_appends) / sizeof(*small_appends) :
        cuda ? (cuda_long ? 14u : 9u) :
        sizeof(ordinary_appends) / sizeof(*ordinary_appends) - (resident ? 0u : 1u);
    unsigned scalar = 0, batches = 0, deferred = 0;
    for (size_t i = deferred_only ? 13u : 0u; i < n_appends; i++) {
        if (cuda_long && i == 13) {
            ds4_session_invalidate(control);
            ds4_session_invalidate(mixed);
        }
        const int start = ds4_session_pos(mixed);
        tokens.len = start + appends[i];
        const char *ablation = tp ? "DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE" :
            "DS4_METAL_DISABLE_V41_DEFER_DECODER";
        CHECK(setenv(ablation, "1", 1) == 0);
        if (cuda && !tp) {
            CHECK(setenv("DS4_CUDA_SESSION_BATCH_MOE", "0", 1) == 0);
            CHECK(setenv("DS4_CUDA_DISABLE_SSD_PREFETCH", "1", 1) == 0);
        }
        if (cuda && tp && appends[i] < 256) {
            ds4_tokens prefix = tokens;
            for (prefix.len = start + 1; prefix.len <= tokens.len; prefix.len++)
                CHECK(ds4_session_sync(control, &prefix, err, sizeof(err)) == 0);
        } else {
            CHECK(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        }
        if (cuda && !tp) {
            CHECK(unsetenv("DS4_CUDA_SESSION_BATCH_MOE") == 0);
            CHECK(unsetenv("DS4_CUDA_DISABLE_SSD_PREFETCH") == 0);
        }
        CHECK(unsetenv(ablation) == 0);
        prefill_progress p = {.session = mixed, .frontier = start,
            .current = start, .target = tokens.len, .begin = now_sec()};
        ds4_session_set_progress(mixed, progress_note, &p);
        CHECK(ds4_session_sync(mixed, &tokens, err, sizeof(err)) == 0);
        const double seconds = now_sec() - p.begin;
        CHECK(p.current == tokens.len && p.final_checked);
        CHECK(!p.batches || (p.displays && p.partial_checked));
        scalar += p.scalar; batches += p.batches + p.short_batches; deferred += p.deferred;
        CHECK(state_equal(control, mixed));
        const unsigned callbacks = p.callbacks;
        CHECK(ds4_session_sync(mixed, &tokens, err, sizeof(err)) == 0);
        CHECK(callbacks == p.callbacks && state_equal(control, mixed));
        ds4_session_set_progress(mixed, NULL, NULL);
        CHECK(ds4_session_save_snapshot(mixed, &snap, err, sizeof(err)) == 0);
        const int token = tokens.v[tokens.len];
        CHECK(setenv("DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE", "1", 1) == 0);
        CHECK(ds4_session_eval(control, token, err, sizeof(err)) == 0);
        CHECK(unsetenv("DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE") == 0);
        CHECK(ds4_session_eval(mixed, token, err, sizeof(err)) == 0);
        CHECK(state_equal(control, mixed));
        if (!tp) {
            CHECK(ds4_session_load_snapshot(mixed, &snap, err, sizeof(err)) == 0);
            CHECK(ds4_session_eval(mixed, token, err, sizeof(err)) == 0);
            CHECK(state_equal(control, mixed));
        } else if (i + 1 == n_appends) {
            ds4_session_invalidate(control);
            CHECK(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
            CHECK(ds4_session_load_snapshot(mixed, &snap, err, sizeof(err)) == 0);
            CHECK(state_equal(control, mixed));
            CHECK(ds4_session_eval(control, token, err, sizeof(err)) == 0);
            CHECK(ds4_session_eval(mixed, token, err, sizeof(err)) == 0);
            CHECK(state_equal(control, mixed));
            puts("TP snapshot rebuild, both-rank replay and next decode: PASS");
        }
        ds4_session_snapshot_free(&snap);
        fprintf(stderr, "mixed start=%d append=%d scalar=%u batches=%u short_batches=%u deferred=%u "
            "display=%u first_display=%.3fs time=%.3fs rate=%.2f: exact state/decode PASS\n",
            start, appends[i], p.scalar, p.batches, p.short_batches, p.deferred, p.displays,
            p.first_display, seconds, appends[i] / seconds);
        if (cuda && i == 3) {
            CHECK(ds4_session_save_snapshot(mixed, &snap, err, sizeof(err)) == 0);
            const int frontier = ds4_session_pos(mixed);
            tokens.len = frontier + 1024;
            prefill_progress cancelled = {.session = mixed, .frontier = frontier,
                .current = frontier, .target = tokens.len, .begin = now_sec()};
            ds4_session_set_progress(mixed, progress_note, &cancelled);
            ds4_session_set_cancel(mixed, cancel_after_display, &cancelled);
            CHECK(ds4_session_sync(mixed, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
            CHECK(cancelled.partial_checked && !mixed->checkpoint_valid);
            CHECK(tp ? (mixed->ds41_graph.valid && mixed->ds41_graph.pos == 0 &&
                         mixed->checkpoint.len == 0) : !mixed->ds41_graph.valid);
            ds4_session_set_cancel(mixed, NULL, NULL);
            ds4_session_set_progress(mixed, NULL, NULL);
            if (tp) {
                ds4_session_invalidate(control);
                tokens.len = frontier;
                CHECK(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
            }
            CHECK(ds4_session_load_snapshot(mixed, &snap, err, sizeof(err)) == 0);
            CHECK(state_equal(control, mixed));
            CHECK(ds4_session_eval(control, tokens.v[frontier], err, sizeof(err)) == 0);
            CHECK(ds4_session_eval(mixed, tokens.v[frontier], err, sizeof(err)) == 0);
            CHECK(state_equal(control, mixed));
            ds4_session_snapshot_free(&snap);
            puts("V4.1 cancelled layer prefill, restore and next decode: exact PASS");
        }
    }
    CHECK(scalar && batches && ((cuda && !cuda_long) || deferred));
    puts(deferred_only ? "V4.1 deferred decoder, progress and restore: PASS" :
        "V4.1 mixed small/large continued prefill, dispatch, progress and restore: PASS");
    rc = 0;
done:
    if (cuda) unsetenv("DS4_CUDA_SESSION_BATCH_MOE");
    unsetenv("DS4_METAL_DISABLE_V41_DEFER_DECODER");
    unsetenv("DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE");
    if (rc) fprintf(stderr, "mixed prefill failure: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens); free(prompt);
    ds4_session_free(mixed); ds4_session_free(control);
    if (tp) ds4_tp_send_stop(tp);
    ds4_engine_close(engine); ds4_tp_free(tp);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--dispatch")) return check_dispatch();
    if (argc == 3) return check_mixed(argv[1], argv[2], NULL, false, PREFILL_METAL);
    if (argc == 4 && !strcmp(argv[1], "--resident"))
        return check_mixed(argv[2], argv[3], NULL, true, PREFILL_METAL);
    if (argc == 4 && !strcmp(argv[1], "--cuda"))
        return check_mixed(argv[2], argv[3], NULL, false, PREFILL_CUDA);
    if (argc == 4 && !strcmp(argv[1], "--cuda-small"))
        return check_mixed(argv[2], argv[3], NULL, false, PREFILL_CUDA_SMALL);
    if (argc == 4 && !strcmp(argv[1], "--cuda-long"))
        return check_mixed(argv[2], argv[3], NULL, false, PREFILL_CUDA_LONG);
    if (argc == 4 && !strcmp(argv[1], "--cuda-deferred"))
        return check_mixed(argv[2], argv[3], NULL, false, PREFILL_CUDA_DEFERRED);
    if (argc == 8 && (!strcmp(argv[1], "--tensor-parallel") ||
                     !strcmp(argv[1], "--tensor-parallel-cuda") ||
                     !strcmp(argv[1], "--tensor-parallel-cuda-small"))) {
        ds4_tp_options tp = {.role = DS4_TP_LEADER, .requested = true,
            .listen_host = argv[4], .listen_port = atoi(argv[5]),
            .transport = DS4_TP_TRANSPORT_RDMA, .rdma_device = argv[6],
            .rdma_gid_index = atoi(argv[7]), .rdma_gid_index_set = true};
        return check_mixed(argv[2], argv[3], &tp, false,
            !strcmp(argv[1], "--tensor-parallel-cuda-small") ? PREFILL_CUDA_SMALL :
            !strcmp(argv[1], "--tensor-parallel-cuda") ? PREFILL_CUDA : PREFILL_METAL);
    }
    fprintf(stderr, "usage: %s --dispatch | MODEL LONG_PROMPT_FILE | "
        "--resident MODEL LONG_PROMPT_FILE | --cuda[-small|-long|-deferred] MODEL LONG_PROMPT_FILE | "
        "--tensor-parallel[-cuda[-small]] MODEL LONG_PROMPT_FILE LISTEN_HOST PORT RDMA_DEVICE GID\n", argv[0]);
    return 2;
}
