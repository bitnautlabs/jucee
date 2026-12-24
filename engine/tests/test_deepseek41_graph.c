#ifndef DS4_TEST_HOOKS
#define DS4_TEST_HOOKS
#endif
#include "../ds4_unity.c"
#include <assert.h>
#include <sys/wait.h>
#include "coprefill_slice.h"

#define REQUIRE(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); goto done; \
} } while (0)

static int check_batch_admission(void) {
    int rc = 1;
    enum { SOLO_MAX = DS41_SESSION_MAX_ROWS, TP_MAX = DS4_TP_BATCH_MAX_ROWS,
           CAP = (SOLO_MAX > TP_MAX ? SOLO_MAX : TP_MAX) + 1 };
    ds4_engine engine = {.backend = DS4_BACKEND_METAL};
    ds4_session *sessions = calloc(CAP, sizeof(*sessions));
    ds4_decode_item items[CAP] = {0};
    REQUIRE(sessions);
    REQUIRE(setenv("DS4_METAL_V41_SESSION_BATCH", "1", 1) == 0);
    for (int i = 0; i < CAP; i++) {
        sessions[i].engine = &engine;
        sessions[i].ds41_graph_ready = sessions[i].checkpoint_valid = true;
        sessions[i].ds41_graph.valid = true;
        sessions[i].ds41_graph.prefill_cap = 1;
        sessions[i].checkpoint.len = sessions[i].ds41_graph.pos = 1;
        items[i].session = &sessions[i];
    }
    REQUIRE(!ds41_sessions_batch_supported(NULL, 2, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, 1, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, SOLO_MAX + 1, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    sessions[1].ds41_graph.prefill_cap = 2;
    REQUIRE(ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, 2, NULL));
    sessions[1].engine = NULL;
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    sessions[1].engine = &engine;
    engine.backend = DS4_BACKEND_CPU;
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    engine.backend = DS4_BACKEND_METAL;
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    sessions[7].ds41_graph.prefill_cap = 8;
    REQUIRE(ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, SOLO_MAX, &engine));
    sessions[SOLO_MAX - 1].ds41_graph.prefill_cap = SOLO_MAX;
    REQUIRE(ds41_sessions_batch_supported(items, SOLO_MAX, &engine));
    sessions[SOLO_MAX].ds41_graph.prefill_cap = SOLO_MAX + 1;
    REQUIRE(!ds41_sessions_batch_supported(items, SOLO_MAX + 1, &engine));
    sessions[1].ds41_graph.tp_world = 2;
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    sessions[0].ds41_graph.tp_world = 2;
    REQUIRE(ds41_sessions_batch_supported(items, 2, &engine));
    sessions[2].ds41_graph.tp_world = 2;
    sessions[1].ds41_graph.prefill_cap = 3;
    REQUIRE(ds41_sessions_batch_supported(items, 3, &engine));
    sessions[0].ds41_graph.tp_world = sessions[1].ds41_graph.tp_world = sessions[2].ds41_graph.tp_world = 1;
    sessions[3].ds41_graph.streaming = true;
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    sessions[3].ds41_graph.streaming = false;
    sessions[3].ds41_graph.image_count = 1;
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    sessions[3].ds41_graph.image_count = 0;
    sessions[3].ds41_graph.quality = true;
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    sessions[3].ds41_graph.quality = false;
    sessions[3].ds41_graph.pos++;
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    sessions[3].ds41_graph.pos--;
    REQUIRE(setenv("DS4_METAL_DISABLE_V41_SESSION_BATCH", "1", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(unsetenv("DS4_METAL_DISABLE_V41_SESSION_BATCH") == 0);
    REQUIRE(ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(unsetenv("DS4_METAL_V41_SESSION_BATCH") == 0);
    REQUIRE(ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(ds41_sessions_batch_supported(items, 3, &engine));
    REQUIRE(ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(setenv("DS4_METAL_V41_SESSION_TURNS", "1", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(unsetenv("DS4_METAL_V41_SESSION_TURNS") == 0);
    REQUIRE(setenv("DS4_METAL_DISABLE_V41_SESSION_ROWS", "1", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(unsetenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") == 0);
    items[1].session = &sessions[0];
    REQUIRE(!ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(setenv("DS4_METAL_V41_SESSION_BATCH", "1", 1) == 0);
    REQUIRE(ds41_sessions_batch_supported(items, 8, &engine));
    REQUIRE(unsetenv("DS4_METAL_V41_SESSION_BATCH") == 0);
    items[1].session = &sessions[1];
    unsetenv("DS4_V41_TP_SESSION_ROWS");
    for (int i = 0; i < CAP; i++) {
        sessions[i].ds41_graph.tp_world = 2;
        sessions[i].ds41_graph.tp_rank = 0;
        sessions[i].ds41_graph.tp_head0 = 0;
        sessions[i].ds41_graph.tp_heads = 32;
        sessions[i].ds41_graph.tp_head_unread = false;
        sessions[i].ds41_graph.tp_logits_half = NULL;
    }
    sessions[TP_MAX - 1].ds41_graph.prefill_cap = TP_MAX;
    sessions[TP_MAX].ds41_graph.prefill_cap = TP_MAX + 1;
    REQUIRE(ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(ds41_sessions_batch_supported(items, 3, &engine));
    REQUIRE(ds41_sessions_batch_supported(items, TP_MAX, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, TP_MAX + 1, &engine));
    REQUIRE(setenv("DS4_METAL_V41_SESSION_BATCH", "0", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, 3, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, TP_MAX, &engine));
    for (int i = 0; i < 3; i++) sessions[i].ds41_graph.tp_world = 1;
    REQUIRE(ds41_sessions_batch_supported(items, 3, &engine));
    for (int i = 0; i < 3; i++) sessions[i].ds41_graph.tp_world = 2;
    REQUIRE(unsetenv("DS4_METAL_V41_SESSION_BATCH") == 0);
    REQUIRE(setenv("DS4_METAL_V41_SESSION_TURNS", "1", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 3, &engine));
    REQUIRE(unsetenv("DS4_METAL_V41_SESSION_TURNS") == 0);
    engine.support_kind = DS4_SUPPORT_DFLASH;
    REQUIRE(ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(ds41_sessions_batch_supported(items, TP_MAX, &engine));
    REQUIRE(!ds41_sessions_batch_supported(items, TP_MAX + 1, &engine));
    REQUIRE(setenv("DS4_V41_TP_SESSION_ROWS", "0", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(unsetenv("DS4_V41_TP_SESSION_ROWS") == 0);
    REQUIRE(setenv("DS4_METAL_DISABLE_V41_SESSION_ROWS", "1", 1) == 0);
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    REQUIRE(unsetenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") == 0);
    items[1].session = &sessions[0];
    REQUIRE(!ds41_sessions_batch_supported(items, 2, &engine));
    items[1].session = &sessions[1];
    engine.support_kind = DS4_SUPPORT_NONE;

    ds41_gpu_graph *tp_graphs[4] = {
        &sessions[0].ds41_graph, &sessions[1].ds41_graph, &sessions[2].ds41_graph, &sessions[3].ds41_graph
    };
    ds41_gpu_graph *same_tp[4] = {
        &sessions[0].ds41_graph, &sessions[0].ds41_graph, &sessions[0].ds41_graph, &sessions[0].ds41_graph
    };
    REQUIRE(ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    REQUIRE(ds41_step_batch_uses_session_rows(tp_graphs, 4, 1u, false));
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 2u, false));
    REQUIRE(ds41_step_batch_uses_session_rows(same_tp, 4, 4u, true));
    REQUIRE(setenv("DS4_V41_TP_SESSION_ROWS", "0", 1) == 0);
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 1u, false));
    REQUIRE(ds41_step_batch_uses_session_rows(same_tp, 4, 4u, true));
    REQUIRE(unsetenv("DS4_V41_TP_SESSION_ROWS") == 0);
    REQUIRE(setenv("DS4_METAL_DISABLE_V41_SESSION_ROWS", "1", 1) == 0);
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    REQUIRE(!ds41_step_batch_uses_session_rows(same_tp, 4, 4u, true));
    REQUIRE(unsetenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") == 0);
    sessions[2].ds41_graph.tp_heads = 16;
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    sessions[2].ds41_graph.tp_heads = 32;
    sessions[2].ds41_graph.tp_head_unread = true;
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    for (int i = 0; i < 4; i++) sessions[i].ds41_graph.tp_head_unread = true;
    REQUIRE(ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    {
        const ds4_batch_paths worker_paths = {.decode_logits = DS4_BATCH_LOGITS_MISSING};
        REQUIRE(ds41_family_batch_read_logits(items, 2, &engine, NULL, &worker_paths));
    }
    for (int i = 0; i < 4; i++) sessions[i].ds41_graph.tp_head_unread = false;
    sessions[1].ds41_graph.tp_logits_half = (ds4_gpu_tensor *)(uintptr_t)1;
    REQUIRE(!ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    sessions[1].ds41_graph.tp_logits_half = NULL;
    for (int i = 0; i < CAP; i++) sessions[i].ds41_graph.tp_world = 1;
    REQUIRE(setenv("DS4_V41_TP_SESSION_ROWS", "0", 1) == 0);
    REQUIRE(ds41_step_batch_uses_session_rows(tp_graphs, 4, 0u, false));
    REQUIRE(unsetenv("DS4_V41_TP_SESSION_ROWS") == 0);

    REQUIRE(setenv("DS4_METAL_V41_SESSION_BATCH", "1", 1) == 0);
    ds41_gpu_graph *graphs[] = {&sessions[0].ds41_graph, &sessions[1].ds41_graph};
    graphs[0]->prefill_cap = graphs[1]->prefill_cap = 8192;
    graphs[0]->ctx = 65536;
    graphs[1]->ctx = 98304;
    REQUIRE(ds41_batch_workspace(graphs, 2) == graphs[1]);
    graphs[0]->ctx = 131072;
    REQUIRE(ds41_batch_workspace(graphs, 2) == graphs[0]);
    graphs[0]->prefill_cap = 1;
    REQUIRE(!ds41_batch_workspace(graphs, 2));
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    {
        const uint32_t infos3[3] = {
            0x800u | (1u << 4) | (1u << 2) | 1u,
            0x800u | (0u << 4) | (0u << 2) | 0u,
            0x800u | (1u << 4) | (2u << 2) | 2u,
        };
        uint32_t pf0 = 9u, mt0 = 9u, pf1 = 9u, mt1 = 9u, pf2 = 9u, mt2 = 9u;
        ds41_engram_tp_assign_plan(infos3, 3u, true, 0u, &pf0, &mt0);
        ds41_engram_tp_assign_plan(infos3, 3u, true, 1u, &pf1, &mt1);
        ds41_engram_tp_assign_plan(infos3, 3u, true, 2u, &pf2, &mt2);
        REQUIRE(pf0 == 0u && mt0 == 1u);
        REQUIRE(mt1 == 0u);
        REQUIRE(pf2 == 1u && mt2 == 1u);
        const uint32_t infos_zero[3] = {
            0x800u | (0u << 4) | (1u << 2) | 0u,
            0x800u | (0u << 4) | (0u << 2) | 0u,
            0x800u | (0u << 4) | (2u << 2) | 0u,
        };
        ds41_engram_tp_assign_plan(infos_zero, 3u, true, 0u, &pf0, &mt0);
        ds41_engram_tp_assign_plan(infos_zero, 3u, true, 1u, &pf1, &mt1);
        ds41_engram_tp_assign_plan(infos_zero, 3u, true, 2u, &pf2, &mt2);
        REQUIRE(pf0 == 0u && mt0 == 1u);
        REQUIRE(mt1 == 0u);
        REQUIRE(pf2 == 1u && mt2 == 1u);
    }
#endif
    puts("V4.1 native batch admission and bounded-workspace fallback: PASS");
    rc = 0;
done:
    unsetenv("DS4_V41_TP_SESSION_ROWS");
    unsetenv("DS4_METAL_DISABLE_V41_SESSION_BATCH");
    unsetenv("DS4_METAL_V41_SESSION_BATCH");
    unsetenv("DS4_METAL_V41_SESSION_TURNS");
    unsetenv("DS4_METAL_DISABLE_V41_SESSION_ROWS");
    free(sessions);
    return rc;
}

static int check_batch_head(const char *path) {
    ds4_model model = {.fd = -1};
    ds4_weights weights = {0};
    ds4_gpu_tensor *input = NULL, *output = NULL, *scalar = NULL, *row = NULL;
    int rc = 1;
    model_open(&model, path, true, false);
    config_validate_model(&model);
    REQUIRE(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    weights_bind(&weights, &model, false, 0, UINT32_MAX, true, false);
    const ds4_tensor *head = weights.output;
    REQUIRE(head->type == DS4_TENSOR_Q8_0);
    ds4_gpu_model_residency_skip(1);
    REQUIRE(ds4_gpu_init());
    REQUIRE(ds4_gpu_set_model_map_range(model.map, model.size, head->abs_offset,
                                        head->bytes, head->bytes));
    input = ds4_gpu_tensor_alloc(8u * DS4_N_EMBD * sizeof(float));
    output = ds4_gpu_tensor_alloc(8u * DS4_N_VOCAB * sizeof(float));
    scalar = ds4_gpu_tensor_alloc(DS4_N_VOCAB * sizeof(float));
    REQUIRE(input && output && scalar);
    float *x = ds4_gpu_tensor_contents(input);
    float *batch = ds4_gpu_tensor_contents(output);
    float *single = ds4_gpu_tensor_contents(scalar);
    REQUIRE(x && batch && single);
    const uint32_t counts[] = {2, 3, 4, 8};
    for (unsigned fixture = 0; fixture < 3; fixture++) {
        for (uint32_t i = 0; i < 8u * DS4_N_EMBD; i++)
            x[i] = fixture == 0 ? 0 :
                (float)((int)((i * (fixture == 1 ? 37u : 97u) + 13u) % 257u) - 128) /
                (fixture == 1 ? 64.0f : 4096.0f);
        for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
            const uint32_t count = counts[c];
            REQUIRE(ds41_matmul_batch(output, &model, head, input, count, false));
            double worst = 0, norm = 0, squared = 0;
            for (uint32_t r = 0; r < count; r++) {
                row = ds4_gpu_tensor_view(input, (uint64_t)r * DS4_N_EMBD * sizeof(float),
                                           DS4_N_EMBD * sizeof(float));
                REQUIRE(row && ds41_matmul(scalar, &model, head, row, false));
                ds4_gpu_tensor_free(row); row = NULL;
                for (uint32_t v = 0; v < DS4_N_VOCAB; v++) {
                    const float y = batch[(uint64_t)r * DS4_N_VOCAB + v];
                    REQUIRE(isfinite(y) && isfinite(single[v]));
                    const double d = (double)y - single[v];
                    worst = fmax(worst, fabs(d)); squared += d * d;
                    norm += (double)single[v] * single[v];
                }
                const uint32_t columns[] = {0, 517, DS4_N_VOCAB / 2, DS4_N_VOCAB - 1};
                for (unsigned j = 0; j < sizeof(columns) / sizeof(*columns); j++) {
                    const uint32_t v = columns[j];
                    const uint8_t *w = model.map + head->abs_offset +
                        (uint64_t)v * (DS4_N_EMBD / 32u) * 34u;
                    double sum = 0;
                    for (uint32_t k = 0; k < DS4_N_EMBD; k++) {
                        uint16_t scale;
                        memcpy(&scale, w + (k / 32u) * 34u, sizeof(scale));
                        const int8_t q = (int8_t)w[(k / 32u) * 34u + 2u + k % 32u];
                        sum += (double)f16_to_f32(scale) * q * x[r * DS4_N_EMBD + k];
                    }
                    REQUIRE(fabs(batch[(uint64_t)r * DS4_N_VOCAB + v] - sum) < 0.0002);
                }
            }
            const double relative = norm ? sqrt(squared / norm) : sqrt(squared);
            fprintf(stderr, "head fixture=%u rows=%u max=%.7g relative=%.7g\n",
                    fixture, count, worst, relative);
            REQUIRE(worst < 0.0002 && relative < 0.000002);
        }
    }
    puts("V4.1 batch head: scalar full logits and independent double reference PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tensor_free(row); ds4_gpu_tensor_free(scalar);
    ds4_gpu_tensor_free(output); ds4_gpu_tensor_free(input);
    ds4_gpu_cleanup(); model_close(&model);
    return rc;
}

static int check_attention_layouts(const char *path) {
    ds4_model model = {.fd = -1};
    ds4_weights weights = {0};
    model_open(&model, path, true, false);
    config_validate_model(&model);
    assert(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    weights_bind(&weights, &model, false, 0, UINT32_MAX, true, false);
    const uint32_t layers[] = {0, 39};
    const uint32_t types[] = {DS4_TENSOR_Q4_0, DS4_TENSOR_Q4_K};
    for (unsigned i = 0; i < 2; i++) {
        for (unsigned projection = 0; projection < 2; projection++) {
            for (unsigned type = 0; type < 2; type++) {
                const pid_t child = fork();
                assert(child >= 0);
                if (!child) {
                    ds4_layer_weights *l = &weights.layer[layers[i]];
                    ds4_tensor *w = projection ? l->attn_output_b : l->attn_output_a;
                    w->type = types[type];
                    weights_validate_layout(&weights, layers[i], layers[i], false, false);
                    _exit(0);
                }
                int status;
                pid_t done;
                do { done = waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
                assert(done == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
            }
        }
    }
    model_close(&model);
    puts("V4.1 Q8 attention admitted, unsupported Q4 output layouts rejected before GPU allocation: PASS");
    return 0;
}

static int check_rope_reference(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 1;
    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    for (uint32_t i = 0; i < DS4_N_LAYER; i++)
        g_ds4_compress_ratios[i] = ds4_expected_layer_compress_ratio(i);
    uint32_t count;
    int rc = 1;
    ds4_gpu_tensor *x = NULL;
    REQUIRE(fread(&count, sizeof(count), 1, fp) == 1 && count <= 10000);
    REQUIRE(ds4_gpu_init());
    x = ds4_gpu_tensor_alloc(4 * 512 * sizeof(float));
    REQUIRE(x);
    bool good = true;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t args[3];
        float input[4 * 512], expected[4 * 512], actual[4 * 512];
        REQUIRE(fread(args, sizeof(args), 1, fp) == 1 && args[0] < 40 && args[2] <= 1);
        REQUIRE(fread(input, sizeof(input), 1, fp) == 1);
        REQUIRE(fread(expected, sizeof(expected), 1, fp) == 1);
        REQUIRE(ds4_gpu_tensor_write(x, 0, input, sizeof(input)));
        REQUIRE(ds4_gpu_begin_commands());
        REQUIRE(ds41_rope(x, 4, 512, args[0], args[1], args[2] != 0));
        REQUIRE(ds4_gpu_end_commands());
        REQUIRE(ds4_gpu_tensor_read(x, 0, actual, sizeof(actual)));
        double error = 0, norm = 0, worst = 0;
        for (uint32_t h = 0; h < 4; h++) for (uint32_t j = 0; j < 512; j++) {
            const uint32_t k = h * 512 + j;
            REQUIRE(isfinite(actual[k]));
            if (j < 448) REQUIRE(actual[k] == expected[k]);
            else {
                double d = actual[k] - expected[k];
                error += d * d; norm += (double)expected[k] * expected[k];
                worst = fmax(worst, fabs(d));
            }
        }
        const double relative = sqrt(error / norm);
        fprintf(stderr, "RoPE layer=%u pos=%u inverse=%u: relative RMS %.7g max %.7g\n",
                args[0], args[1], args[2], relative, worst);
        if (relative > 0.00001) good = false;
    }
    REQUIRE(good);
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    fclose(fp);
    return rc;
}

typedef struct {
    int progress, current, cancel_at;
    ds4_session *snapshot_session;
    bool snapshot_checked, snapshot_ready, expect_encoder;
} session_progress;

static void note_progress(void *ud, const char *event, int current, int total) {
    session_progress *p = ud;
    const bool display = strcmp(event, "prefill_display") == 0;
    assert((display || strcmp(event, "prefill_chunk") == 0) && current > 0 && current <= total);
    p->progress++;
    p->current = current;
    if (p->snapshot_session && !p->snapshot_checked) {
        ds4_session_snapshot snap = {0};
        char err[256];
        assert(!p->snapshot_session->ds41_graph.valid);
        assert(!p->expect_encoder || p->snapshot_session->ds41_graph.encoder_resident);
        assert(ds4_session_save_snapshot(p->snapshot_session, &snap, err, sizeof(err)) != 0);
        ds4_session_snapshot_free(&snap);
        p->snapshot_checked = true;
    }
    if (p->snapshot_session && !display && p->snapshot_session->checkpoint_valid) {
        ds4_session_snapshot snap = {0};
        char err[256];
        assert(p->snapshot_session->ds41_graph.valid);
        assert(ds4_session_pos(p->snapshot_session) == current);
        assert(ds4_session_save_snapshot(p->snapshot_session, &snap, err, sizeof(err)) == 0);
        ds4_session_snapshot_free(&snap);
        p->snapshot_ready = true;
    }
}

static bool cancel_progress(void *ud) {
    session_progress *p = ud;
    return p->cancel_at > 0 && p->progress >= p->cancel_at;
}

static int check_imatrix_inputs(void) {
    ds4_imatrix_collector c = {0};
    ds4_gpu_tensor *x = NULL, *mid = NULL, *selected = NULL;
    int rc = 1;
    REQUIRE(imatrix_collector_init(&c, 1, "synthetic"));
    x = ds4_gpu_tensor_alloc(DS4_N_EMBD * 4u);
    mid = ds4_gpu_tensor_alloc(DS4_N_EXPERT_USED * DS4_N_FF_EXP * 4u);
    selected = ds4_gpu_tensor_alloc(DS4_N_EXPERT_USED * 4u);
    REQUIRE(x && mid && selected);
    float *xp = ds4_gpu_tensor_contents(x), *mp = ds4_gpu_tensor_contents(mid);
    int *sp = ds4_gpu_tensor_contents(selected);
    for (uint32_t i = 0; i < DS4_N_EMBD; i++) xp[i] = (float)(i % 11u) - 5;
    for (uint32_t s = 0; s < DS4_N_EXPERT_USED; s++) {
        sp[s] = (int)(DS4_N_EXPERT - 1 - s * 17);
        for (uint32_t i = 0; i < DS4_N_FF_EXP; i++)
            mp[s * DS4_N_FF_EXP + i] = (float)(s + 1) * ((float)(i % 7u) - 3) / 8;
    }
    for (int i = 0; i < 2; i++)
        REQUIRE(imatrix_collect_tensor_batch(&c, x, mid, selected, false, 3, 1));
    for (uint32_t s = 0; s < DS4_N_EXPERT_USED; s++) {
        const uint32_t expert = (uint32_t)sp[s];
        REQUIRE(c.gate_up_count[3][expert] == 2 && c.down_count[3][expert] == 2);
        for (uint32_t i = 0; i < DS4_N_EMBD; i++)
            REQUIRE(imatrix_gate_up_ptr(&c, 3, expert)[i] == 2 * xp[i] * xp[i]);
        for (uint32_t i = 0; i < DS4_N_FF_EXP; i++) {
            const float value = mp[s * DS4_N_FF_EXP + i];
            REQUIRE(imatrix_down_ptr(&c, 3, expert)[i] == 2 * value * value);
        }
    }
    REQUIRE(c.gate_up_count[3][0] == 0 && c.observed_routes == 2 * DS4_N_EXPERT_USED);
    puts("V4.1 imatrix normalized inputs, weighted down rows and expert IDs: PASS");
    rc = 0;
done:
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(selected);
    imatrix_collector_free(&c);
    return rc;
}

static int check_sessions(const char *path) {
    int cwd_fd = open(".", O_RDONLY);
    ds4_engine *engine = NULL;
    ds4_session *s = NULL, *restored = NULL, *too_large = NULL;
    ds4_session_snapshot snap = {0};
    ds4_tokens tokens = {0};
    session_progress progress = {0};
    char err[256] = {0};
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 256, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_experts = 512};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    REQUIRE(cwd_fd >= 0 && chdir("/") == 0);
    REQUIRE(ds4_session_create(&s, engine, 256) == 0);
    REQUIRE(ds4_session_create(&restored, engine, 256) == 0);
    REQUIRE(fchdir(cwd_fd) == 0);
    REQUIRE(check_imatrix_inputs() == 0);
    ds4_session_set_progress(s, note_progress, &progress);
    for (int i = 0; i < 129; i++) ds4_tokens_push(&tokens, 100 + i);
    REQUIRE(ds4_session_set_power(s, 50) != 0 && ds4_session_power(s) == 100);
    REQUIRE(ds4_session_set_power(s, 100) == 0);
    REQUIRE(ds4_engine_head_test(engine, &tokens) != 0);
    REQUIRE(ds4_engine_first_token_test(engine, &tokens) != 0);
    REQUIRE(ds4_engine_metal_graph_test(engine, &tokens) != 0);
    REQUIRE(ds4_engine_metal_graph_full_test(engine, &tokens) != 0);
    REQUIRE(ds4_engine_metal_graph_prompt_test(engine, &tokens, 256) != 0);
    const int positions[] = {1, 2, 3, 127, 128, 129};
    for (size_t i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        tokens.len = positions[i];
        REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_pos(s) == tokens.len && progress.current == tokens.len);
        const int callbacks = progress.progress;
        REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0);
        REQUIRE(progress.progress == callbacks);
        REQUIRE(ds4_session_save_snapshot(s, &snap, err, sizeof(err)) == 0);
        REQUIRE(snap.len == ds4_session_payload_bytes(s));
        REQUIRE(ds4_session_load_snapshot(restored, &snap, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_pos(restored) == tokens.len);
        REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
        REQUIRE(memcmp(&s->ds41_graph.history, &restored->ds41_graph.history,
                        sizeof(s->ds41_graph.history)) == 0);
        REQUIRE(ds4_session_eval(s, 987, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_eval(restored, 987, err, sizeof(err)) == 0);
        REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
        REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) == 0);
        fprintf(stderr, "V4.1 session/snapshot parity at %d: PASS\n", tokens.len);
    }
    ds4_session_invalidate(restored);
    tokens.len = 1;
    REQUIRE(ds4_session_sync(restored, &tokens, err, sizeof(err)) == 0);
    tokens.len = s->checkpoint.len;
    for (int i = 1; i < tokens.len; i++)
        REQUIRE(ds4_session_eval(restored, tokens.v[i], err, sizeof(err)) == 0);
    REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
    REQUIRE(memcmp(&s->ds41_graph.history, &restored->ds41_graph.history,
                    sizeof(s->ds41_graph.history)) == 0);
    puts("V4.1 final-head prefill versus every-token head: PASS");
    ds41_state_span spans[54];
    uint32_t span_count = ds41_state_spans(&s->ds41_graph, 129, spans);
    for (uint32_t i = 0; i < span_count; i++) {
        float *data = ds4_gpu_tensor_contents(spans[i].tensor);
        REQUIRE(data);
        for (uint64_t j = 0; j < spans[i].bytes / 4u; j++)
            data[j] = (float)(i + 1u) + (float)(j % 256u) / 256.0f;
    }
    REQUIRE(ds4_session_save_snapshot(s, &snap, err, sizeof(err)) == 0);
    for (uint32_t i = 0; i < span_count; i++)
        memset(ds4_gpu_tensor_contents(spans[i].tensor), 0, (size_t)spans[i].bytes);
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) == 0);
    for (uint32_t i = 0; i < span_count; i++) {
        const float *data = ds4_gpu_tensor_contents(spans[i].tensor);
        for (uint64_t j = 0; j < spans[i].bytes / 4u; j++)
            REQUIRE(data[j] == (float)(i + 1u) + (float)(j % 256u) / 256.0f);
    }
    snap.ptr[48] ^= 1u;
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) != 0);
    snap.ptr[48] ^= 1u;
    snap.len--;
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) != 0);
    snap.len++;
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) == 0);
    ds4_session_rewind(s, 2);
    tokens.len = 5;
    progress = (session_progress){.cancel_at = 2};
    ds4_session_set_cancel(s, cancel_progress, &progress);
    REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(ds4_session_pos(s) == 2 && s->checkpoint_valid);
    REQUIRE(ds4_session_save_snapshot(s, &snap, err, sizeof(err)) == 0);
    ds4_session_invalidate(restored);
    tokens.len = 2;
    REQUIRE(ds4_session_sync(restored, &tokens, err, sizeof(err)) == 0);
    REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
    REQUIRE(ds4_session_load_snapshot(restored, &snap, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_eval(s, 987, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_eval(restored, 987, err, sizeof(err)) == 0);
    REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) == 0);
    tokens.len = 5;
    ds4_session_set_cancel(s, NULL, NULL);
    REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0 && progress.current == 5);
    REQUIRE(ds4_session_eval(s, -1, err, sizeof(err)) != 0);
    REQUIRE(!s->checkpoint_valid);
    REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_create(&too_large, engine, 1048577) != 0 && too_large == NULL);
    puts("V4.1 public sessions, prefix reuse, snapshots, cancellation and bounds: PASS");
    rc = 0;
done:
    if (rc) fprintf(stderr, "session error: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens);
    ds4_session_free(restored);
    ds4_session_free(too_large);
    ds4_session_free(s);
    ds4_engine_close(engine);
    if (cwd_fd >= 0) { fchdir(cwd_fd); close(cwd_fd); }
    return rc;
}

static int check_long_sessions(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *s = NULL, *restored = NULL;
    ds4_session_snapshot snap = {0};
    ds4_tokens tokens = {0};
    session_progress progress = {0};
    char *prompt = NULL, err[256] = {0};
    size_t prompt_bytes = 0;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 32768, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(64) * 1024 * 1024 * 1024};
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &prompt_bytes));
    REQUIRE(prompt_bytes > 0 && ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    const int total = tokens.len;
    REQUIRE(total >= 16385 && total < 32768);
    REQUIRE(ds4_session_create(&s, engine, 32768) == 0);
    REQUIRE(ds4_session_create(&restored, engine, 32768) == 0);
    ds4_session_set_progress(s, note_progress, &progress);
    const int positions[] = {127, 128, 129, 511, 512, 513,
                            1023, 1024, 1025, 16383, 16384, 16385};
    const double start = now_sec();
    for (size_t i = 0; i < sizeof(positions) / sizeof(*positions); i++) {
        tokens.len = positions[i];
        REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_pos(s) == tokens.len);
        REQUIRE(progress.current == tokens.len);
        const int callbacks = progress.progress;
        REQUIRE(ds4_session_sync(s, &tokens, err, sizeof(err)) == 0);
        REQUIRE(progress.progress == callbacks);
        REQUIRE(ds4_session_save_snapshot(s, &snap, err, sizeof(err)) == 0);
        REQUIRE(snap.len == ds4_session_payload_bytes(s));
        ds4_session_invalidate(restored);
        REQUIRE(ds4_session_load_snapshot(restored, &snap, err, sizeof(err)) == 0);
        REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
        REQUIRE(memcmp(&s->ds41_graph.history, &restored->ds41_graph.history,
                       sizeof(s->ds41_graph.history)) == 0);
        const int token = tokens.len < total ? tokens.v[tokens.len] :
                          sample_argmax(s->logits, DS4_N_VOCAB);
        REQUIRE(ds4_session_eval(s, token, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_eval(restored, token, err, sizeof(err)) == 0);
        REQUIRE(memcmp(s->logits, restored->logits, DS4_N_VOCAB * sizeof(float)) == 0);
        REQUIRE(ds4_session_load_snapshot(s, &snap, err, sizeof(err)) == 0);
        fprintf(stderr, "V4.1 long sync/restore at %d: PASS (%.1fs, %.2f MiB snapshot)\n",
                tokens.len, now_sec() - start, (double)snap.len / 1048576.0);
    }
    puts("V4.1 continued prefill and restored logits through 16385 tokens: PASS");
    rc = 0;
done:
    if (rc) fprintf(stderr, "long session error: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(restored);
    ds4_session_free(s);
    ds4_engine_close(engine);
    return rc;
}

static int check_prefill(const char *path, const char *prompt_path,
                         bool encoder, bool cancel_only) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_session_snapshot snap = {0};
    ds4_tokens tokens = {0};
    char *prompt = NULL, err[256] = {0};
    size_t prompt_bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = encoder ? 17408 : 4096, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = (encoder ? UINT64_C(80) : UINT64_C(32)) << 30};
    const char *disable = encoder ? "DS4_METAL_DISABLE_V41_ENCODER_RESIDENCY" :
                                   "DS4_METAL_DISABLE_V41_LAYER_PREFILL";
    if (encoder) setenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL", "1", 1);
    REQUIRE(!getenv("DS4_METAL_DISABLE_V41_LAYER_PREFILL"));
    REQUIRE(!getenv(disable));
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &prompt_bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len >= (encoder ? 16903 : 3588));
    REQUIRE(ds4_session_create(&control, engine, opt.context_size) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, opt.context_size) == 0);
    const int short_frontiers[] = {257, 513, 1025, 1537, 3585};
    const int long_frontiers[] = {16385, 16900};
    const int *frontiers = encoder ? long_frontiers : short_frontiers;
    const size_t nfrontiers = encoder ? sizeof(long_frontiers) / sizeof(*long_frontiers) :
                                       sizeof(short_frontiers) / sizeof(*short_frontiers);
    for (size_t i = 0; i < nfrontiers && !cancel_only; i++) {
        tokens.len = frontiers[i];
        REQUIRE(setenv(disable, "1", 1) == 0);
        double start = now_sec();
        REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        const double serial = now_sec() - start;
        REQUIRE(unsetenv(disable) == 0);
        const bool check_live = i == (encoder ? 0u : 2u);
        session_progress live = {.snapshot_session = check_live ? candidate : NULL,
                                 .expect_encoder = encoder};
        ds4_session_set_progress(candidate, note_progress, &live);
        start = now_sec();
        REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
        const double batch = now_sec() - start;
        ds4_session_set_progress(candidate, NULL, NULL);
        REQUIRE(!check_live || (live.snapshot_checked && live.snapshot_ready));
        REQUIRE(memcmp(control->logits, candidate->logits, DS4_N_VOCAB * 4u) == 0);
        ds41_state_span a[54], b[54];
        const uint32_t count = ds41_state_spans(&control->ds41_graph, tokens.len, a);
        REQUIRE(ds41_state_spans(&candidate->ds41_graph, tokens.len, b) == count);
        for (uint32_t j = 0; j < count; j++) {
            REQUIRE(a[j].bytes == b[j].bytes);
            REQUIRE(memcmp(ds4_gpu_tensor_contents(a[j].tensor),
                           ds4_gpu_tensor_contents(b[j].tensor), (size_t)a[j].bytes) == 0);
        }
        REQUIRE(ds4_session_save_snapshot(candidate, &snap, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_load_snapshot(candidate, &snap, err, sizeof(err)) == 0);
        for (int j = 0; j < 3; j++) {
            const int token = tokens.v[tokens.len++];
            REQUIRE(ds4_session_eval(control, token, err, sizeof(err)) == 0);
            REQUIRE(ds4_session_eval(candidate, token, err, sizeof(err)) == 0);
            REQUIRE(memcmp(control->logits, candidate->logits, DS4_N_VOCAB * 4u) == 0);
        }
        fprintf(stderr, "V4.1 prefill frontier %d: exact logits/cache/continued decode, %.3fs %s / %.3fs default\n",
                frontiers[i], serial, encoder ? "two-layer" : "serial", batch);
    }
    ds4_session_invalidate(candidate);
    const uint32_t cache_budget = ds4_gpu_stream_expert_cache_configured_count();
    session_progress progress = {.cancel_at = 20, .snapshot_session = candidate,
                                 .expect_encoder = encoder};
    ds4_session_set_progress(candidate, note_progress, &progress);
    ds4_session_set_cancel(candidate, cancel_progress, &progress);
    tokens.len = encoder ? 16385 : 257;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(!candidate->checkpoint_valid && !candidate->ds41_graph.valid);
    REQUIRE(!candidate->ds41_graph.encoder_resident);
    REQUIRE(ds4_gpu_stream_expert_cache_configured_count() == cache_budget);
    REQUIRE(ds4_session_save_snapshot(candidate, &snap, err, sizeof(err)) != 0);
    ds4_session_set_cancel(candidate, NULL, NULL);
    ds4_session_set_progress(candidate, NULL, NULL);
    ds4_session_invalidate(control);
    tokens.len = 129;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
    REQUIRE(memcmp(control->logits, candidate->logits, DS4_N_VOCAB * 4u) == 0);
    puts("V4.1 layer-major cancellation refuses partial state and rebuilds correctly: PASS");
    rc = 0;
done:
    unsetenv(disable);
    if (encoder) unsetenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL");
    if (rc) fprintf(stderr, "prefill error: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control);
    ds4_engine_close(engine);
    return rc;
}

typedef struct {
    const char *model, *prompt;
    bool sessions;
    int result;
} prefill_thread_args;

static void *prefill_thread(void *ud) {
    prefill_thread_args *args = ud;
    args->result = args->sessions ? check_long_sessions(args->model, args->prompt) :
        check_prefill(args->model, args->prompt, false, false);
    return NULL;
}

static int check_thread_prefill(const char *model, const char *prompt, bool sessions) {
    pthread_attr_t attr;
    pthread_t thread;
    prefill_thread_args args = {model, prompt, sessions, 1};
    assert(pthread_attr_init(&attr) == 0);
    assert(pthread_attr_setstacksize(&attr, 512u * 1024u) == 0);
    const int rc = pthread_create(&thread, &attr, prefill_thread, &args);
    pthread_attr_destroy(&attr);
    assert(rc == 0);
    assert(pthread_join(thread, NULL) == 0);
    return args.result;
}

static bool cancel_encoder_load(void *ud) {
    unsigned *calls = ud;
    return ++*calls == 3;
}

static int check_encoder(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    ds41_encoder_residency residency = {0};
    char *prompt = NULL, err[256] = {0};
    size_t prompt_bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 4096, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(80) << 30};
    setenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL", "1", 1);
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &prompt_bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > 1025);
    REQUIRE(ds4_session_create(&control, engine, 4096) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, 4096) == 0);
    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_count();
    REQUIRE(budget >= 20u * DS4_N_EXPERT);
    ds41_encoder_acquire(&candidate->ds41_graph, &engine->model, &engine->weights,
                         16383, &residency, NULL, NULL);
    REQUIRE(!candidate->ds41_graph.encoder_resident && !residency.cache_budget);
    REQUIRE(ds4_gpu_stream_expert_cache_configured_count() == budget);
    ds4_gpu_set_streaming_expert_cache_budget(1);
    ds41_encoder_acquire(&candidate->ds41_graph, &engine->model, &engine->weights,
                         16384, &residency, NULL, NULL);
    REQUIRE(!candidate->ds41_graph.encoder_resident && !residency.cache_budget);
    REQUIRE(ds4_gpu_stream_expert_cache_configured_count() == 1);
    ds4_gpu_set_streaming_expert_cache_budget(budget);
    tokens.len = 1025;
    REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
    tokens.len = 257;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    unsigned calls = 0;
    ds4_gpu_print_memory_report("before encoder residency");
    ds41_encoder_acquire(&candidate->ds41_graph, &engine->model, &engine->weights,
                         16384, &residency, cancel_encoder_load, &calls);
    REQUIRE(calls == 3 && !candidate->ds41_graph.encoder_resident);
    REQUIRE(!residency.cache_budget && ds4_gpu_stream_expert_cache_configured_count() == budget);
    for (unsigned i = 0; i < 60; i++) REQUIRE(!residency.span[i].locked);
    ds4_gpu_print_memory_report("after cancelled encoder load");
    const double start = now_sec();
    ds41_encoder_acquire(&candidate->ds41_graph, &engine->model, &engine->weights,
                         16384, &residency, NULL, NULL);
    REQUIRE(candidate->ds41_graph.encoder_resident);
    REQUIRE(ds4_gpu_stream_expert_cache_configured_count() == 0);
    fprintf(stderr, "V4.1 encoder load: %.3fs\n", now_sec() - start);
    ds4_gpu_print_memory_report("encoder resident");
    REQUIRE(ds41_graph_prefill(&candidate->ds41_graph, &engine->model, &engine->weights,
                              tokens.v + 257, 768, NULL, NULL, 1025, NULL, NULL));
    REQUIRE(ds41_graph_logits(&candidate->ds41_graph, &engine->model,
                             &engine->weights, candidate->logits));
    REQUIRE(memcmp(control->logits, candidate->logits, DS4_N_VOCAB * 4u) == 0);
    ds41_state_span a[54], b[54];
    const uint32_t count = ds41_state_spans(&control->ds41_graph, 1025, a);
    REQUIRE(ds41_state_spans(&candidate->ds41_graph, 1025, b) == count);
    for (uint32_t j = 0; j < count; j++) {
        REQUIRE(a[j].bytes == b[j].bytes);
        REQUIRE(memcmp(ds4_gpu_tensor_contents(a[j].tensor),
                       ds4_gpu_tensor_contents(b[j].tensor), (size_t)a[j].bytes) == 0);
    }
    ds41_encoder_release(&candidate->ds41_graph, &engine->model, &residency);
    REQUIRE(!candidate->ds41_graph.encoder_resident);
    REQUIRE(ds4_gpu_stream_expert_cache_configured_count() == budget);
    ds4_gpu_print_memory_report("encoder released");
    REQUIRE(ds41_graph_step(&candidate->ds41_graph, &engine->model,
                           &engine->weights, tokens.v[1025], candidate->logits));
    REQUIRE(ds4_session_eval(control, tokens.v[1025], err, sizeof(err)) == 0);
    REQUIRE(memcmp(control->logits, candidate->logits, DS4_N_VOCAB * 4u) == 0);
    puts("V4.1 resident encoder: exact logits/cache/decode and bounded cancellation/release: PASS");
    rc = 0;
done:
    if (candidate && engine)
        ds41_encoder_release(&candidate->ds41_graph, &engine->model, &residency);
    unsetenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL");
    if (rc) fprintf(stderr, "encoder error: %s\n", err);
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control);
    ds4_engine_close(engine);
    return rc;
}

static int check_chat(const char *path, const char *level, const char *system, const char *prompt) {
    ds4_model model = {.fd = -1};
    ds4_engine engine = {0};
    ds4_tokens direct = {0}, incremental = {0};
    ds4_think_mode mode;
    int rc = 1;
    if (!strcmp(level, "high")) mode = DS4_THINK_HIGH;
    else if (!strcmp(level, "max")) mode = DS4_THINK_MAX;
    else if (!ds4_think_mode_parse_level(level, &mode)) return 2;
    model_open(&model, path, true, false);
    config_validate_model(&model);
    vocab_load(&engine.vocab, &model);
    REQUIRE(ds4_engine_is_deepseek41(&engine));
    REQUIRE(ds4_think_mode_for_context(mode, 256) == mode);
    ds4_encode_chat_prompt(&engine, system, prompt, mode, &direct);
    ds4_chat_begin(&engine, &incremental);
    ds4_chat_append_think_prefix(&engine, &incremental, mode);
    if (system[0]) ds4_chat_append_message(&engine, &incremental, "system", system);
    ds4_chat_append_message(&engine, &incremental, "user", prompt);
    ds4_chat_append_assistant_prefix(&engine, &incremental, mode);
    REQUIRE(direct.len == incremental.len && ds4_tokens_starts_with(&direct, &incremental));
    dump_tokens_fp(stdout, &engine.vocab, &direct);
    const int previous = incremental.len;
    ds4_chat_append_message(&engine, &incremental, "system", "A later instruction");
    REQUIRE(incremental.v[previous] == engine.vocab.system_id);
    const char *invalid[] = {"", "-1", "+1", "101", "1.5", "1e2", " 25", "25 ", "99999999999999999"};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); i++)
        REQUIRE(!ds4_think_mode_parse_level(invalid[i], &mode));
    REQUIRE(ds4_think_mode_level((ds4_think_mode)INT_MIN) == -1);
    rc = 0;
done:
    ds4_tokens_free(&direct); ds4_tokens_free(&incremental);
    vocab_free(&engine.vocab); model_close(&model);
    return rc;
}

static bool partition_close(const char *name, uint32_t layer,
                            const float *expected, const float *actual, uint32_t count) {
    double error = 0, norm = 0, worst = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!isfinite(expected[i]) || !isfinite(actual[i])) return false;
        const double d = (double)actual[i] - expected[i];
        error += d * d;
        norm += (double)expected[i] * expected[i];
        worst = fmax(worst, fabs(d));
    }
    const double relative = sqrt(error / fmax(norm, 1e-30));
    fprintf(stderr, "V4.1 %s layer %u: relative RMS %.9g max %.9g\n",
            name, layer, relative, worst);
    return relative < 1e-4;
}

static bool grouped_row_advanced(const ds4_decode_item *item, const ds4_tokens *prefix,
                                 const ds4_engram_history *history) {
    ds4_session *s = item->session;
    const ds4_tokens *tokens = ds4_session_tokens(s);
    return ds4_session_checkpoint_valid(s) && tokens->len == prefix->len + 1 &&
           s->ds41_graph.valid && s->ds41_graph.pos == (uint32_t)tokens->len &&
           !memcmp(tokens->v, prefix->v, (size_t)prefix->len * sizeof(int)) &&
           tokens->v[prefix->len] == item->token &&
           !memcmp(&s->ds41_graph.history, history, sizeof(*history));
}

static bool grouped_row_create(ds4_decode_item *item, ds4_engine *engine, int ctx,
                               const ds4_session_snapshot *start, char *err, size_t errlen) {
    if (ds4_session_create(&item->session, engine, ctx) != 0) return false;
    ds41_gpu_graph *g = &item->session->ds41_graph;
    const ds41_gpu_graph *shared = engine->ds41_shared_workspace;
    return shared && g->workspace_borrowed && g->batch.residual == shared->batch.residual &&
           g->batch.mid == shared->batch.mid && g->engram_prefetch == shared->engram_prefetch &&
           ds4_session_load_snapshot(item->session, start, err, errlen) == 0;
}

static int check_grouped_session_rows(const char *path) {
    enum { max_rows = 2 * DS4_TP_BATCH_MAX_ROWS, single_rows = DS41_SESSION_MAX_ROWS, max_ctx = 128 };
    ds4_engine *engine = NULL;
    ds4_session *single = NULL;
    ds4_decode_item items[max_rows] = {0};
    int prefix_ids[max_rows][3];
    ds4_tokens prefixes[max_rows];
    ds4_engram_history initial[max_rows], advanced[max_rows], native_history[max_rows];
    ds4_session_snapshot start[max_rows] = {0}, native[max_rows] = {0}, current = {0};
    float *solo = NULL, *first_group_logits = NULL;
    int rc = 1;
    char err[256] = {0};
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = max_ctx, .power_percent = 100, .placement_ctx_hint = max_ctx,
        .placement_session_count_hint = max_rows, .share_session_prefill_workspace = true};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    REQUIRE(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    const size_t logit_bytes = (size_t)DS4_N_VOCAB * sizeof(float);
    solo = malloc(max_rows * logit_bytes);
    first_group_logits = malloc(logit_bytes);
    REQUIRE(solo && first_group_logits);
    REQUIRE(unsetenv("DS4_METAL_DISABLE_V41_BATCH_HEAD") == 0);
    const struct { int count, ctx; } shapes[] = {
        {DS4_TP_BATCH_MAX_ROWS + 1, DS4_TP_BATCH_MAX_ROWS},
        {max_rows, DS4_TP_BATCH_MAX_ROWS},
        {single_rows, max_ctx},
    };
    for (size_t w = 0; w < sizeof(shapes) / sizeof(shapes[0]); w++) {
        const int count = shapes[w].count, ctx = shapes[w].ctx;
        const bool single_pass = count <= single_rows && ctx >= count;
        REQUIRE(ds4_session_create(&single, engine, ctx) == 0);
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < 3; j++) prefix_ids[i][j] = 100 + 3 * i + j;
            prefixes[i] = (ds4_tokens){.v = prefix_ids[i], .len = 1 + i % 3, .cap = 3};
            items[i].token = 200 + i;
            ds4_session_invalidate(single);
            REQUIRE(ds4_session_sync(single, &prefixes[i], err, sizeof(err)) == 0);
            initial[i] = single->ds41_graph.history;
            REQUIRE(ds4_session_save_snapshot(single, &start[i], err, sizeof(err)) == 0);
            REQUIRE(ds4_session_load_snapshot(single, &start[i], err, sizeof(err)) == 0);
            REQUIRE(ds4_session_eval(single, items[i].token, err, sizeof(err)) == 0);
            advanced[i] = single->ds41_graph.history;
            memcpy(solo + (size_t)i * DS4_N_VOCAB, single->logits, logit_bytes);
        }
        ds4_session_free(single);
        single = NULL;

        fprintf(stderr, "V4.1 plain session batch: testing %d logical rows at ctx %d\n", count, ctx);
        REQUIRE(unsetenv("DS4_METAL_SESSION_BATCH_GROUPS") == 0);
        for (int i = 0; i < count; i++)
            REQUIRE(grouped_row_create(&items[i], engine, ctx, &start[i], err, sizeof(err)));
        const uint64_t legacy_before = ds4_test_ds41_batch_count();
        const int split = (count + 1) / 2;
        REQUIRE(ds4_sessions_eval_batch_rows(items, split, err, sizeof(err)) == 0);
        REQUIRE(ds4_test_ds41_batch_count() == legacy_before + 1);
        REQUIRE(ds4_sessions_eval_batch_rows(items + split, count - split, err, sizeof(err)) == 0);
        const uint64_t native_before = ds4_test_ds41_batch_count();
        REQUIRE(native_before == legacy_before + 2);
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            REQUIRE(grouped_row_advanced(&items[i], &prefixes[i], &advanced[i]));
            native_history[i] = s->ds41_graph.history;
            REQUIRE(ds4_session_save_snapshot(s, &native[i], err, sizeof(err)) == 0);
            REQUIRE(ds4_session_load_snapshot(s, &start[i], err, sizeof(err)) == 0);
        }
        if (!single_pass) {
            REQUIRE(ds4_sessions_eval_batch_rows(items, count, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
            err[0] = '\0';
            REQUIRE(ds4_sessions_eval_batch(items, count, err, sizeof(err)) == 0);
            REQUIRE(ds4_test_ds41_batch_count() == native_before);
            for (int i = 0; i < count; i++) {
                REQUIRE(grouped_row_advanced(&items[i], &prefixes[i], &advanced[i]));
                REQUIRE(!memcmp(items[i].session->logits, solo + (size_t)i * DS4_N_VOCAB, logit_bytes));
                ds4_session_free(items[i].session);
                items[i].session = NULL;
            }
            for (int i = 0; i < count; i++)
                REQUIRE(grouped_row_create(&items[i], engine, ctx, &start[i], err, sizeof(err)));
            REQUIRE(setenv("DS4_METAL_SESSION_BATCH_GROUPS", "1", 1) == 0);
        } else {
            REQUIRE(ds41_batch_logits_storage(engine->ds41_shared_workspace,
                                              (size_t)split * logit_bytes) != NULL);
        }

        ds41_gpu_graph *last = &items[count - 1].session->ds41_graph;
        REQUIRE(!last->quality);
        last->quality = true;
        const int refused = ds4_sessions_eval_batch_rows(items, count, err, sizeof(err));
        last->quality = false;
        REQUIRE(refused == DS4_BATCH_ROWS_REFUSED);
        REQUIRE(ds4_test_ds41_batch_count() == native_before);
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            REQUIRE(!memcmp(&s->ds41_graph.history, &initial[i], sizeof(initial[i])));
            REQUIRE(ds4_session_save_snapshot(s, &current, err, sizeof(err)) == 0);
            REQUIRE(current.len == start[i].len && !memcmp(current.ptr, start[i].ptr, (size_t)current.len));
        }

        err[0] = '\0';
        REQUIRE(ds4_sessions_eval_batch_rows(items, count, err, sizeof(err)) == 0);
        REQUIRE(ds4_test_ds41_batch_count() == native_before + (single_pass ? 1u : 2u));
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            REQUIRE(grouped_row_advanced(&items[i], &prefixes[i], &native_history[i]));
            REQUIRE(ds4_session_save_snapshot(s, &current, err, sizeof(err)) == 0);
            REQUIRE(current.len == native[i].len && !memcmp(current.ptr, native[i].ptr, (size_t)current.len));
            REQUIRE(partition_close("grouped logits row", (uint32_t)i,
                solo + (size_t)i * DS4_N_VOCAB, s->logits, DS4_N_VOCAB));
        }
        if (single_pass) {
            for (int i = 0; i < count; i++)
                REQUIRE(ds4_session_load_snapshot(items[i].session, &start[i], err, sizeof(err)) == 0);
            err[0] = '\0';
            REQUIRE(ds4_sessions_eval_batch(items, count, err, sizeof(err)) == 0);
            REQUIRE(ds4_test_ds41_batch_count() == native_before + 2u);
            for (int i = 0; i < count; i++) {
                ds4_session *s = items[i].session;
                REQUIRE(grouped_row_advanced(&items[i], &prefixes[i], &native_history[i]));
                REQUIRE(ds4_session_save_snapshot(s, &current, err, sizeof(err)) == 0);
                REQUIRE(current.len == native[i].len && !memcmp(current.ptr, native[i].ptr, (size_t)current.len));
                REQUIRE(partition_close("single-pass ordered logits row", (uint32_t)i,
                    solo + (size_t)i * DS4_N_VOCAB, s->logits, DS4_N_VOCAB));
            }
        }
        if (count == max_rows || single_pass) {
            memcpy(first_group_logits, items[0].session->logits, logit_bytes);
            float *tail_logits = solo;
            for (int ordered = 0; ordered < 2; ordered++) {
                for (int i = 0; i < count; i++) {
                    ds4_session *s = items[i].session;
                    REQUIRE(ds4_session_load_snapshot(s, &start[i], err, sizeof(err)) == 0);
                    if (i >= split)
                        memcpy(tail_logits + (size_t)i * DS4_N_VOCAB, s->logits, logit_bytes);
                }
                ds4_engram_table *table = &items[count - 1].session->ds41_graph.table[0];
                const int fd = table->fd;
                REQUIRE(fd >= 0 && !table->remote);
                const uint64_t before = ds4_test_ds41_batch_count();
                err[0] = '\0';
                table->fd = -1;
                const int failed = ordered ? ds4_sessions_eval_batch(items, count, err, sizeof(err)) :
                                             ds4_sessions_eval_batch_rows(items, count, err, sizeof(err));
                table->fd = fd;
                REQUIRE(failed != 0 && failed != DS4_BATCH_ROWS_REFUSED && err[0]);
                REQUIRE(ds4_test_ds41_batch_count() == before + (single_pass ? 0u : 1u));
                for (int i = 0; i < count; i++) {
                    ds4_session *s = items[i].session;
                    REQUIRE(!ds4_session_checkpoint_valid(s) && ds4_session_pos(s) == 0 && s->ds41_graph.pos == 0);
                    if (!single_pass && i >= split)
                        REQUIRE(!memcmp(s->logits, tail_logits + (size_t)i * DS4_N_VOCAB, logit_bytes));
                }
                if (!single_pass) REQUIRE(!memcmp(items[0].session->logits, first_group_logits, logit_bytes));
            }
        }
        for (int i = 0; i < count; i++) {
            ds4_session_free(items[i].session);
            items[i].session = NULL;
        }
    }
    printf("V4.1 plain decode: grouped %d/%d-row and single-pass %d-row parity, nonmutating refusal and late failure PASS\n",
           DS4_TP_BATCH_MAX_ROWS + 1, max_rows, single_rows);
    rc = 0;
done:
    if (rc && err[0]) fprintf(stderr, "V4.1 plain batch error: %s\n", err);
    unsetenv("DS4_METAL_SESSION_BATCH_GROUPS");
    ds4_session_snapshot_free(&current);
    for (int i = 0; i < max_rows; i++) {
        ds4_session_snapshot_free(&start[i]);
        ds4_session_snapshot_free(&native[i]);
        ds4_session_free(items[i].session);
    }
    free(first_group_logits);
    free(solo);
    ds4_session_free(single);
    ds4_engine_close(engine);
    return rc;
}

enum { dspark_join_before, dspark_join_target, dspark_join_resume, dspark_join_verify,
       dspark_join_follow, dspark_join_stages, dspark_join_max_rows = 16,
       dspark_join_ring = 128, dspark_join_ctx = 160 };
enum { dspark_manual, dspark_grouped, dspark_ordered };

typedef struct {
    ds4_session_snapshot state;
    float *logits;
    float *intermediate_logits;
    void *features;
    ds4_engram_history history;
    uint32_t pos, proposed;
    uint64_t cycles, drafted, kept;
    int parent, proposals[DS4_SPEC_WINDOW_MAX];
    ds4_decode_mask mask;
    int accepted, tokens[DS41_DSPARK_VERIFY_MAX];
} grouped_dspark_row;

typedef struct {
    int keep, offered;
} grouped_dspark_limit;

static int grouped_dspark_stop(void *ud, const int *tokens, int count) {
    (void)tokens;
    grouped_dspark_limit *limit = ud;
    if (count > limit->offered) limit->offered = count;
    return count < limit->keep ? count : limit->keep;
}

static bool grouped_dspark_state(ds4_session *s, grouped_dspark_row *ref, bool compare,
                                 ds4_session_snapshot *scratch, void *features,
                                 char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    ds41_dfly_state *df = g->dfly;
    const ds4_spec_window *win = &s->spec_window;
    if (!ds4_session_checkpoint_valid(s) || !g->valid || !g->pos ||
        g->pos != (uint32_t)ds4_session_pos(s) || !ds || !df || !df->dw) return false;
    const uint32_t pos = g->pos - 1u;
    const size_t bytes = (size_t)DS4_N_EMBD * sizeof(float);
    if (!df->hid_rows || pos < df->hid_pos0 || pos >= df->hid_pos0 + df->hid_rows) {
        snprintf(err, errlen, "DFly2 prev_hidden missing position %u (have %u+%u)", pos, df->hid_pos0, df->hid_rows);
        return false;
    }
    const uint32_t hslot = pos - df->hid_pos0;
    if (!ds4_gpu_tensor_read(df->prev_hidden, (uint64_t)hslot * bytes, features, bytes)) return false;
    if (compare) {
        if (ds4_session_save_snapshot(s, scratch, err, errlen) != 0) return false;
        if (scratch->len != ref->state.len || memcmp(scratch->ptr, ref->state.ptr, (size_t)scratch->len) ||
            memcmp(features, ref->features, bytes) || memcmp(&g->history, &ref->history, sizeof(g->history)) ||
            ds->cycles != ref->cycles || ds->drafted != ref->drafted || ds->kept != ref->kept ||
            win->n != ref->proposed ||
            (win->n && (win->parent != ref->parent ||
                        memcmp(win->drafts, ref->proposals, win->n * sizeof(int))))) {
            snprintf(err, errlen, "DFly2 state differs from the manual native groups at position %u", pos);
            return false;
        }
        return true;
    }
    ref->features = malloc(bytes);
    if (!ref->features || ds4_session_save_snapshot(s, &ref->state, err, errlen) != 0) return false;
    memcpy(ref->features, features, bytes);
    ref->history = g->history;
    ref->pos = g->pos;
    ref->cycles = ds->cycles;
    ref->drafted = ds->drafted;
    ref->kept = ds->kept;
    ref->proposed = win->n;
    ref->parent = win->parent;
    memcpy(ref->proposals, win->drafts, win->n * sizeof(int));
    return true;
}

static void grouped_dspark_row_free(grouped_dspark_row *row) {
    ds4_session_snapshot_free(&row->state);
    free(row->features);
    free(row->logits);
    free(row->intermediate_logits);
    *row = (grouped_dspark_row){0};
}

static bool grouped_dspark_save_logits(ds4_session *s, grouped_dspark_row *ref) {
    const size_t bytes = DS4_N_VOCAB * sizeof(float);
    ref->logits = malloc(bytes);
    if (!ref->logits) return false;
    memcpy(ref->logits, s->logits, bytes);
    return true;
}

static int grouped_dspark_parent(ds4_session *s, const ds4_decode_mask *mask) {
    const int raw = ds4_session_argmax(s);
    if (!mask->exclude_stop || (raw != mask->eos_token &&
        !ds4_token_is_stop_for_think_mode(s->engine, raw, mask->think_mode))) return raw;
    int best = -1;
    float score = -INFINITY;
    for (int t = 0; t < ds4_engine_vocab_size(s->engine); t++) {
        if (s->logits[t] > score && t != mask->eos_token &&
            !ds4_token_is_stop_for_think_mode(s->engine, t, mask->think_mode)) {
            best = t;
            score = s->logits[t];
        }
    }
    return best;
}

static bool grouped_dspark_scalar_replay(const ds4_decode_item *item,
                                         grouped_dspark_row stages[][dspark_join_max_rows], int row, bool packed,
                                         char *err, size_t errlen) {
    ds4_session *s = item->session;
    if (ds4_session_load_snapshot(s, &stages[dspark_join_before][row].state, err, errlen) != 0)
        return false;
    for (int i = dspark_join_target; i < dspark_join_stages; i++) {
        const grouped_dspark_row *ref = &stages[i][row];
        const int first = packed ? grouped_dspark_parent(s, &ref->mask) : ds4_session_argmax(s);
        if (packed && ref->parent != first) return false;
        for (int j = 0; j < ref->accepted; j++) {
            const int token = ref->tokens[j], greedy = j ? ds4_session_argmax(s) : first;
            if (token != greedy) {
                snprintf(err, errlen, "scalar stage %d position %d: expected token %d, got %d",
                         i, ds4_session_pos(s), greedy, token);
                return false;
            }
            if (ds4_session_eval(s, token, err, errlen) != 0) return false;
            if (packed) {
                const bool more = (uint32_t)j < ref->proposed &&
                    !vocab_token_is_generation_stop(&s->engine->vocab, ref->proposals[j]) &&
                    (!ref->mask.exclude_stop || (ref->proposals[j] != ref->mask.eos_token &&
                     !ds4_token_is_stop_for_think_mode(s->engine, ref->proposals[j], ref->mask.think_mode))) &&
                    ref->proposals[j] == ds4_session_argmax(s);
                if (more != (j + 1 < ref->accepted) ||
                    (more && ref->tokens[j + 1] != ref->proposals[j])) {
                    snprintf(err, errlen, "packed keep differs from scalar at stage %d, member %d, proposal %d", i, row, j);
                    return false;
                }
                const float *logits = more ? ref->intermediate_logits + (size_t)j * DS4_N_VOCAB : ref->logits;
                if (memcmp(s->logits, logits, DS4_N_VOCAB * sizeof(float))) {
                    snprintf(err, errlen, "packed target logits differ at stage %d, member %d, row %d", i, row, j);
                    return false;
                }
            }
        }
        if (ds4_session_argmax(s) != sample_argmax(ref->logits, DS4_N_VOCAB)) {
            snprintf(err, errlen, "scalar stage %d next token differed at position %d", i, ds4_session_pos(s));
            return false;
        }
        if (memcmp(&s->ds41_graph.history, &ref->history, sizeof(ref->history))) {
            snprintf(err, errlen, "scalar stage %d Engram history differed at position %d", i, ds4_session_pos(s));
            return false;
        }
        if (!partition_close("DSpark scalar logits at position", (uint32_t)ds4_session_pos(s),
                             s->logits, ref->logits, DS4_N_VOCAB)) {
            snprintf(err, errlen, "scalar stage %d full logits differed at position %d", i, ds4_session_pos(s));
            return false;
        }
    }
    return true;
}

static int check_grouped_dspark_width(ds4_engine *engine, const ds4_tokens *prompt, const int count) {
    ds4_decode_item items[dspark_join_max_rows] = {0};
    grouped_dspark_row expected[dspark_join_stages][dspark_join_max_rows] = {0};
    ds4_session_snapshot scratch = {0};
    void *features = malloc(DS41_DSPARK_TARGETS * (size_t)DS4_N_EMBD * sizeof(float));
    const int eos = ds4_token_eos(engine);
    const int first = count <= 8 ? count : (count + 1) / 2;
    const uint64_t manual_groups = first < count ? 2u : 1u;
    int rc = 1, row = -1, stage = dspark_join_before, pass = dspark_manual;
    const char *const arms[] = {"manual native rows", "single-pass native rows", "ordered native batch"};
    char err[256] = {0};
    REQUIRE(features && eos >= 0 && vocab_token_is_generation_stop(&engine->vocab, eos));
    const int last_pass = count == 9 ? dspark_ordered : dspark_grouped;
    for (; pass <= last_pass; pass++) {
        const bool grouped = pass == dspark_grouped;
        bool kept_before[dspark_join_max_rows] = {0}, kept_across_join = false;
        REQUIRE(unsetenv("DS4_METAL_SESSION_BATCH_GROUPS") == 0);
        stage = dspark_join_before;
        for (int member = 0; member < count; member++) {
            row = count - 1 - member;
            ds4_tokens prefix = *prompt;
            prefix.len = member == 0 ? dspark_join_ring - 4 :
                         member == 1 ? dspark_join_ring + 1 : 9 + member;
            REQUIRE(ds4_session_create(&items[row].session, engine, dspark_join_ctx) == 0);
            ds4_session *s = items[row].session;
            REQUIRE(s->ds41_graph.workspace_borrowed);
            REQUIRE(ds4_session_sync(s, &prefix, err, sizeof(err)) == 0);
            int primed[DS41_DSPARK_VERIFY_MAX];
            REQUIRE(ds4_session_eval_speculative_argmax(s, ds4_session_argmax(s),
                        DS41_DSPARK_VERIFY_MAX, eos, primed, DS41_DSPARK_VERIFY_MAX, err, sizeof(err)) == 1);
            REQUIRE(ds4_session_pos(s) == prefix.len + 1 && s->spec_window.n >= 2u);
            ds41_dspark_state *ds = s->ds41_graph.dspark;
            REQUIRE(ds && s->ds41_graph.dfly);
            if (member > 1) {
                for (int attempt = 0; attempt < 4 && !ds->kept; attempt++) {
                    const uint64_t drafts = ds->drafted;
                    const int pos = ds4_session_pos(s);
                    const int token = ds4_session_argmax(s);
                    const int n = ds4_session_eval_speculative_argmax(s, token, DS41_DSPARK_VERIFY_MAX,
                                  eos, primed, DS41_DSPARK_VERIFY_MAX, err, sizeof(err));
                    REQUIRE(n > 0 && ds4_session_pos(s) == pos + n && primed[0] == token);
                    REQUIRE(ds->drafted > drafts && s->spec_window.n >= 2u);
                    REQUIRE(ds->kept == (uint64_t)(n - 1));
                }
                kept_before[row] = ds->kept != 0u;
            }
            items[row].token = ds4_session_argmax(s);
            REQUIRE(grouped_dspark_state(s, &expected[stage][row], pass != dspark_manual,
                                         &scratch, features, err, sizeof(err)));
        }

        fprintf(stderr, "V4.1 DSpark grouped target: %d members, %s (%d+%d)\n",
                count, arms[pass], first, count - first);
        const uint64_t before = ds4_test_ds41_batch_count();
        if (pass != dspark_manual) {
            if (grouped) {
                ds41_gpu_graph *last = &items[count - 1].session->ds41_graph;
                last->quality = true;
                const int refused = ds4_sessions_eval_batch_rows(items, count, err, sizeof(err));
                last->quality = false;
                REQUIRE(refused == DS4_BATCH_ROWS_REFUSED && ds4_test_ds41_batch_count() == before);
            }
            for (row = 0; row < count; row++)
                REQUIRE(grouped_dspark_state(items[row].session, &expected[stage][row], true,
                                             &scratch, features, err, sizeof(err)));
            err[0] = '\0';
            if (grouped) REQUIRE(ds4_sessions_eval_batch_rows(items, count, err, sizeof(err)) == 0);
            else REQUIRE(ds4_sessions_eval_batch(items, count, err, sizeof(err)) == 0);
        } else {
            REQUIRE(ds4_sessions_eval_batch_rows(items, first, err, sizeof(err)) == 0);
            REQUIRE(ds4_test_ds41_batch_count() == before + 1u);
            if (first < count)
                REQUIRE(ds4_sessions_eval_batch_rows(items + first, count - first, err, sizeof(err)) == 0);
        }
        REQUIRE(ds4_test_ds41_batch_count() == before + (pass == dspark_manual ? manual_groups : 1u));

        stage = dspark_join_target;
        for (row = 0; row < count; row++) {
            ds4_session *s = items[row].session;
            grouped_dspark_row *ref = &expected[stage][row];
            const ds4_tokens *tokens = ds4_session_tokens(s);
            REQUIRE(tokens->len == (int)expected[dspark_join_before][row].pos + 1);
            REQUIRE(tokens->v[tokens->len - 1] == items[row].token);
            REQUIRE(grouped_dspark_state(s, ref, grouped, &scratch, features, err, sizeof(err)));
            if (!grouped) {
                ref->accepted = 1;
                ref->tokens[0] = items[row].token;
                REQUIRE(grouped_dspark_save_logits(s, ref));
            }
        }
        for (row = 0; row < count; row++) {
            ds4_session *s = items[row].session;
            ds41_dspark_state *ds = s->ds41_graph.dspark;
            const bool wrap = row == count - 1;
            const bool stop = row == count - 2;
            const bool budget = row == count - 3;
            const uint64_t cycles = ds->cycles, drafted = ds->drafted;
            for (stage = dspark_join_resume; stage < dspark_join_stages; stage++) {
                grouped_dspark_row *ref = &expected[stage][row];
                grouped_dspark_limit limit = {.keep = 1};
                const bool at_verify = stage == dspark_join_verify;
                const bool limited = (wrap && stage == dspark_join_resume) || (stop && at_verify);
                const int cap = budget && at_verify ? 2 : DS41_DSPARK_VERIFY_MAX;
                const int pos = ds4_session_pos(s), token = ds4_session_argmax(s);
                const uint64_t proposed = ds->drafted, kept = ds->kept;
                if (wrap && at_verify) {
                    REQUIRE(pos == dspark_join_ring - 1 && s->spec_window.n >= 2u && s->spec_window.parent == token);
                    s->spec_window.drafts[0] = eos;
                }
                int accepted[DS41_DSPARK_VERIFY_MAX];
                if (limited) ds4_session_set_block_limit(s, grouped_dspark_stop, &limit);
                const int n = ds4_session_eval_speculative_argmax(s, token, cap, eos, accepted,
                                            DS41_DSPARK_VERIFY_MAX, err, sizeof(err));
                if (limited) ds4_session_set_block_limit(s, NULL, NULL);
                REQUIRE(n > 0 && n <= cap && ds4_session_pos(s) == pos + n && accepted[0] == token);
                REQUIRE(ds->kept - kept == (uint64_t)(n - 1));
                REQUIRE(s->spec_window.n > 0u);
                if (!wrap && kept_before[row] && ds->kept > kept) {
                    REQUIRE(n > 1);
                    kept_across_join = true;
                }
                if (limited) REQUIRE(n == 1 && ds->drafted == proposed);
                if (stop && at_verify) REQUIRE(limit.offered > limit.keep);
                if (budget && at_verify) REQUIRE(ds->drafted == proposed + 1u);
                if (wrap && at_verify) {
                    REQUIRE(n == 1 && ds->drafted > proposed && ds->kept == kept);
                }
                if (wrap && stage == dspark_join_follow) REQUIRE(ds->drafted > proposed);
                if (grouped) {
                    REQUIRE(n == ref->accepted && !memcmp(accepted, ref->tokens, (size_t)n * sizeof(int)));
                } else {
                    ref->accepted = n;
                    memcpy(ref->tokens, accepted, (size_t)n * sizeof(int));
                    REQUIRE(grouped_dspark_save_logits(s, ref));
                }
                REQUIRE(grouped_dspark_state(s, ref, grouped, &scratch, features, err, sizeof(err)));
            }
            REQUIRE(ds->cycles > cycles && ds->drafted > drafted);
            if (pass != dspark_manual)
                REQUIRE(grouped_dspark_scalar_replay(&items[row], expected, row, false, err, sizeof(err)));
        }
        REQUIRE(kept_across_join);
        for (row = 0; row < count; row++) {
            ds4_session_free(items[row].session);
            items[row].session = NULL;
            if (grouped && pass < last_pass)
                for (int j = dspark_join_target; j < dspark_join_stages; j++)
                    grouped_dspark_row_free(&expected[j][row]);
        }
    }
    printf("V4.1 DSpark target: %d members, single-pass native batch (vs %llu manual groups), capture, scalar "
           "full-logit parity, real draft acceptance, stop/budget and ring rollback%s PASS\n", count,
           (unsigned long long)manual_groups, count == 9 ? ", ordered native batch" : "");
    rc = 0;
done:
    if (rc) fprintf(stderr, "V4.1 DSpark grouped target: %d members, %s, row %d, stage %d: %s\n",
                    count, arms[pass], row, stage, err);
    unsetenv("DS4_METAL_SESSION_BATCH_GROUPS");
    for (int i = 0; i < count; i++) {
        ds4_session_free(items[i].session);
        for (int j = 0; j < dspark_join_stages; j++) grouped_dspark_row_free(&expected[j][i]);
    }
    ds4_session_snapshot_free(&scratch);
    free(features);
    return rc;
}

static int check_packed_dspark_width(ds4_engine *engine, const ds4_tokens *prompt, int count) {
    ds4_decode_item items[dspark_join_max_rows] = {0};
    grouped_dspark_row expected[dspark_join_stages][dspark_join_max_rows] = {0};
    ds4_session_snapshot scratch = {0};
    void *features = malloc(DS41_DSPARK_TARGETS * (size_t)DS4_N_EMBD * sizeof(float));
    int accepted[dspark_join_max_rows][DS4_BATCH_SPEC_MAX_TOKENS];
    int n_accepted[dspark_join_max_rows];
    ds4_decode_mask masks[dspark_join_max_rows] = {0};
    const int eos = ds4_token_eos(engine);
    int rc = 1, row = 0, stage = dspark_join_before;
    bool diverged = false;
    char err[256] = {0};
    REQUIRE(features && eos >= 0 && vocab_token_is_generation_stop(&engine->vocab, eos));
    for (; row < count; row++) {
        ds4_tokens prefix = *prompt;
        prefix.len = row < 2 ? dspark_join_ring - 2 + row : 9 + row;
        REQUIRE(ds4_session_create(&items[row].session, engine, dspark_join_ctx) == 0);
        ds4_session *s = items[row].session;
        REQUIRE(s->ds41_graph.workspace_borrowed && ds4_session_sync(s, &prefix, err, sizeof(err)) == 0);
        items[row].token = ds4_session_argmax(s);
        REQUIRE(!s->spec_window.n);
        REQUIRE(grouped_dspark_state(s, &expected[stage][row], false, &scratch, features, err, sizeof(err)));
    }
    const uint64_t native_before = g_ds41_wide_native_groups;
    REQUIRE(ds4_sessions_try_batch_verify(items, NULL, 1, accepted, n_accepted, err, sizeof(err)) ==
            DS4_BATCH_ROWS_REFUSED);
    REQUIRE(setenv("DS4_V41_SPEC_WIDE_SMALL", "0", 1) == 0);
    REQUIRE(ds4_sessions_try_batch_verify(items, NULL, 8, accepted, n_accepted, err, sizeof(err)) ==
            DS4_BATCH_ROWS_REFUSED);
    REQUIRE(unsetenv("DS4_V41_SPEC_WIDE_SMALL") == 0);
    masks[count - 1].exclude_stop = true;
    masks[count - 1].eos_token = items[count - 1].token;
    REQUIRE(ds4_sessions_try_batch_verify(items, masks, count, accepted, n_accepted, err, sizeof(err)) ==
            DS4_BATCH_ROWS_REFUSED);
    masks[count - 1] = (ds4_decode_mask){0};
    ds41_gpu_graph *last = &items[count - 1].session->ds41_graph;
    last->quality = true;
    const int refused = ds4_sessions_try_batch_verify(items, NULL, count, accepted, n_accepted, err, sizeof(err));
    last->quality = false;
    REQUIRE(refused == DS4_BATCH_ROWS_REFUSED && g_ds41_wide_native_groups == native_before);
    for (row = 0; row < count; row++)
        REQUIRE(grouped_dspark_state(items[row].session, &expected[stage][row], true,
                                     &scratch, features, err, sizeof(err)));

    for (stage = dspark_join_target; stage < dspark_join_stages; stage++) {
        grouped_dspark_limit limits[dspark_join_max_rows] = {0};
        uint32_t positions[dspark_join_max_rows];
        uint64_t drafted[dspark_join_max_rows], kept[dspark_join_max_rows];
        const bool cold = stage == dspark_join_target, wrap = stage == dspark_join_resume;
        const uint64_t groups = g_ds41_wide_native_groups, proposals = g_ds41_wide_native_proposals;
        const uint64_t native_kept = g_ds41_wide_native_kept;
        uint64_t forwards_before[dspark_join_max_rows];
        for (row = 0; row < count; row++) {
            ds4_session *s = items[row].session;
            ds41_dspark_state *ds = s->ds41_graph.dspark;
            forwards_before[row] = s->spec_window.forwards;
            positions[row] = s->ds41_graph.pos;
            drafted[row] = ds->drafted;
            kept[row] = ds->kept;
            const int raw = ds4_session_argmax(s);
            masks[row] = (ds4_decode_mask){.exclude_stop = row == 0 || row == 4, .eos_token = eos,
                                           .think_mode = DS4_THINK_HIGH};
            if (row == 4 && cold) masks[row].eos_token = raw;
            if (row == 4 && !cold && s->spec_window.drafts[0] != raw)
                masks[row].eos_token = s->spec_window.drafts[0];
            const int token = grouped_dspark_parent(s, &masks[row]);
            REQUIRE(token >= 0 && (!cold || row != 4 || token != raw));
            REQUIRE(!vocab_token_is_generation_stop(&engine->vocab, token));
            items[row].token = token;
            if (!cold) {
                REQUIRE(s->spec_window.n >= 2u && s->spec_window.parent == token);
                if (row < 2) s->spec_window.drafts[0] = eos;
            }
            if (wrap && row < 3) limits[row].keep = row < 2 ? 3 : 1;
            if (stage == dspark_join_verify && row == 3) limits[row].keep = 2;
            if (limits[row].keep) ds4_session_set_block_limit(s, grouped_dspark_stop, &limits[row]);
            grouped_dspark_row *ref = &expected[stage][row];
            ref->parent = token;
            ref->mask = masks[row];
            ref->proposed = s->spec_window.n;
            REQUIRE(!s->spec_window.draw_drafts && ref->proposed <= s->ds41_graph.dfly->block - 1u &&
                    positions[row] < s->ds41_graph.ctx);
            const uint32_t room = s->ds41_graph.ctx - positions[row] - 1u;
            if (ref->proposed > room) ref->proposed = room;
            if (limits[row].keep && ref->proposed >= (uint32_t)limits[row].keep)
                ref->proposed = (uint32_t)limits[row].keep - 1u;
            memcpy(ref->proposals, s->spec_window.drafts, ref->proposed * sizeof(*ref->proposals));
        }
        err[0] = '\0';
        const int result = ds4_sessions_try_batch_verify(items, masks, count, accepted, n_accepted, err, sizeof(err));
        for (row = 0; row < count; row++)
            if (limits[row].keep) ds4_session_set_block_limit(items[row].session, NULL, NULL);
        const uint64_t min_groups = cold && count <= DS4_TP_BATCH_MAX_ROWS ? 1u : 2u;
        REQUIRE(result == 0 && g_ds41_wide_native_groups >= groups + min_groups);
        if (cold) REQUIRE(g_ds41_wide_native_proposals == proposals && g_ds41_wide_native_groups == groups + min_groups);
        else REQUIRE(g_ds41_wide_native_proposals > proposals);
        if (wrap) {
            bool saw_split = false;
            for (row = 0; row < count; row++) {
                if (items[row].session->spec_window.forwards == forwards_before[row] + 2u) saw_split = true;
            }
            REQUIRE(saw_split);
        }
        for (row = 0; row < count; row++) {
            ds4_session *s = items[row].session;
            const ds41_gpu_graph *g = &s->ds41_graph;
            const ds41_dspark_state *ds = g->dspark;
            const int n = n_accepted[row];
            REQUIRE(n >= 1 && n <= (int)DS41_DSPARK_VERIFY_MAX && accepted[row][0] == items[row].token);
            REQUIRE(g->valid && ds4_session_checkpoint_valid(s) && g->pos == positions[row] + (uint32_t)n &&
                    ds4_session_pos(s) == (int)g->pos && !ds->verifying);
            REQUIRE(ds->kept - kept[row] == (uint64_t)(n - 1));
            for (int j = 0; j < n; j++) {
                REQUIRE(!vocab_token_is_generation_stop(&engine->vocab, accepted[row][j]));
            }
            for (int j = n; j < DS4_BATCH_SPEC_MAX_TOKENS; j++) REQUIRE(accepted[row][j] == -1);
            if (cold || (wrap && row == 2)) REQUIRE(n == 1 && ds->drafted == drafted[row]);
            if (wrap && row == 2) REQUIRE(limits[row].offered > 1);
            if (stage == dspark_join_verify && row == 3)
                REQUIRE(n <= 2 && limits[row].offered > 2 && ds->drafted == drafted[row] + 1u);
            if (!cold && row < 2) {
                REQUIRE(n == 1 && ds->drafted > drafted[row]);
                if (wrap) REQUIRE(positions[row] == dspark_join_ring - 1u + (uint32_t)row &&
                                  ds->drafted == drafted[row] + 2u);
            }
            grouped_dspark_row *ref = &expected[stage][row];
            ref->accepted = n;
            ref->history = g->history;
            memcpy(ref->tokens, accepted[row], (size_t)n * sizeof(int));
            REQUIRE(grouped_dspark_save_logits(s, ref));
            if (n > 1) {
                const size_t bytes = (size_t)(n - 1) * DS4_N_VOCAB * sizeof(float);
                ref->intermediate_logits = malloc(bytes);
                REQUIRE(ref->intermediate_logits &&
                        ds4_gpu_tensor_read(ds->verify_logits, 0, ref->intermediate_logits, bytes));
            }
        }
        diverged = diverged || (!cold && g_ds41_wide_native_kept > native_kept);
    }
    REQUIRE(diverged);
    if (count == 9) {
        const uint64_t before_failure = g_ds41_wide_native_groups;
        for (row = 0; row < count; row++) {
            items[row].token = ds4_session_argmax(items[row].session);
            REQUIRE(items[row].session->spec_window.n > 0);
        }
        ds4_engram_table *table = &items[count - 1].session->ds41_graph.table[0];
        const int fd = table->fd;
        REQUIRE(fd >= 0 && !table->remote);
        table->fd = -1;
        const int failed = ds4_sessions_try_batch_verify(items, NULL, count, accepted, n_accepted, err, sizeof(err));
        table->fd = fd;
        REQUIRE(failed != 0 && failed != DS4_BATCH_ROWS_REFUSED && err[0]);
        REQUIRE(g_ds41_wide_native_groups > before_failure);
        for (row = 0; row < count; row++) {
            ds4_session *s = items[row].session;
            REQUIRE(!s->checkpoint_valid && !s->ds41_graph.dspark->verifying &&
                    !s->ds41_graph.dspark->save_rows && !s->ds41_graph.pos);
            ds4_tokens prefix = *prompt;
            prefix.len = 9 + row;
            err[0] = '\0';
            REQUIRE(ds4_session_sync(s, &prefix, err, sizeof(err)) == 0);
            items[row].token = ds4_session_argmax(s);
        }
        REQUIRE(ds4_sessions_eval_batch_rows(items, 2, err, sizeof(err)) == 0);
        for (int cycle = 0; cycle < 2; cycle++) {
            const uint64_t proposals = g_ds41_wide_native_proposals;
            for (row = 0; row < count; row++) items[row].token = ds4_session_argmax(items[row].session);
            REQUIRE(ds4_sessions_try_batch_verify(items, NULL, count, accepted, n_accepted, err, sizeof(err)) == 0);
            if (cycle) REQUIRE(g_ds41_wide_native_proposals > proposals);
        }
    }
    for (row = 0; row < count; row++)
        REQUIRE(grouped_dspark_scalar_replay(&items[row], expected, row, true, err, sizeof(err)));
    printf("V4.1 DSpark packed verify: %d members, native accept/reject, split forwards, independent ring rewind, "
           "stop/budget and scalar full-logit replay PASS\n", count);
    rc = 0;
done:
    unsetenv("DS4_V41_SPEC_WIDE_SMALL");
    if (rc) fprintf(stderr, "V4.1 DSpark packed verify: %d members, row %d, stage %d: %s\n", count, row, stage, err);
    for (int i = 0; i < count; i++) {
        ds4_session_free(items[i].session);
        for (int j = 0; j < dspark_join_stages; j++) grouped_dspark_row_free(&expected[j][i]);
    }
    ds4_session_snapshot_free(&scratch);
    free(features);
    return rc;
}

static int check_grouped_dspark(const char *path, const char *support) {
    ds4_engine *engine = NULL;
    ds4_tokens prompt = {0};
    char *text = NULL;
    size_t text_bytes = 0;
    int rc = 1;
    struct stat st;
    if (stat(support, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "V4.1 DSpark grouped target: missing support GGUF: %s\n", support);
        return 1;
    }
    REQUIRE(setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1) == 0);
    REQUIRE(setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1) == 0);
    REQUIRE(setenv("DS4_SPEC_WINDOW_COPY", "0", 1) == 0);
    REQUIRE(setenv("DS4_V41_DFLY_CONF", "0", 1) == 0);
    REQUIRE(setenv("DS4_V41_DFLY_HELD", "0", 1) == 0);
    REQUIRE(setenv("DS4_METAL_SESSION_BATCH_LOG", "1", 1) == 0);
    ds4_engine_options opt = {.model_path = path, .mtp_path = support, .backend = DS4_BACKEND_METAL,
        .context_size = dspark_join_ctx, .placement_ctx_hint = dspark_join_ctx, .power_percent = 100,
        .placement_session_count_hint = dspark_join_max_rows, .share_session_prefill_workspace = true,
        .dflash = true, .dspark_exact_sampling = true};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    REQUIRE(ds4_engine_is_deepseek41(engine) && engine->support_kind == DS4_SUPPORT_DFLASH &&
            ds41_alone_draft_tokens(engine) > 1);
    REQUIRE(engine->placement_session_count_hint == dspark_join_max_rows);
    const uint64_t graph_bytes = ds41_engine_sessions_bytes(engine, dspark_join_ctx, dspark_join_max_rows);
    REQUIRE(ds41_memory_admit(engine, graph_bytes, false));
    REQUIRE(imatrix_read_text_file("tests/ring_wrap_story_prompt.txt", &text, &text_bytes));
    ds4_tokenize_rendered_chat(engine, text, &prompt);
    REQUIRE(prompt.len > dspark_join_ring + 1);
    const int widths[] = {8, 9, 15, dspark_join_max_rows};
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++) {
        REQUIRE(check_grouped_dspark_width(engine, &prompt, widths[i]) == 0);
        if (widths[i] > 8) REQUIRE(check_packed_dspark_width(engine, &prompt, widths[i]) == 0);
    }
    rc = 0;
done:
    free(text);
    ds4_tokens_free(&prompt);
    ds4_engine_close(engine);
    return rc;
}

static bool publish_engram_test_rows(ds4_rows_ahead *ahead, void *job) {
    float *out = job;
    for (uint32_t i = 0; i < ahead->count; i++) {
        out[i] = (float)i + 1;
        ds4_rows_ahead_publish(ahead, i + 1u);
        if (i % 7u == 0) sched_yield();
    }
    return true;
}

static bool cancel_engram_wait(void *unused) {
    (void)unused;
    return true;
}

static int check_engram_prefetch_ready(void) {
    int rc = 1;
    float values[32];
    ds4_rows_ahead a = {0};
    ds41_engram_prefetch p = {0};
    for (uint32_t trial = 0; trial < 1000; trial++) {
        memset(values, 0, sizeof(values));
        REQUIRE(ds4_rows_ahead_start(&a, 32, publish_engram_test_rows, values));
        for (uint32_t i = 1; i <= a.count; i++) {
            REQUIRE(ds4_rows_ahead_wait(&a, i, NULL, NULL));
            REQUIRE(values[i - 1u] == (float)i);
        }
        REQUIRE(!ds4_rows_ahead_wait(&a, 33, NULL, NULL));
        REQUIRE(ds4_rows_ahead_join(&a, false));
    }
    ds4_rows_ahead stopped = {.active = true, .count = 32, .ready = 16, .done = true};
    REQUIRE(ds4_rows_ahead_wait(&stopped, 16, NULL, NULL));
    REQUIRE(!ds4_rows_ahead_wait(&stopped, 17, NULL, NULL));
    stopped.done = false;
    REQUIRE(!ds4_rows_ahead_wait(&stopped, 17, cancel_engram_wait, NULL));
    const ds4_engram_table bad = {.fd = -1, .rows = 1};
    const uint32_t ids[DS4_ENGRAM_COLS * 2] = {0};
    p = (ds41_engram_prefetch){.table = &bad, .ids = ids, .out = values};
    REQUIRE(ds4_rows_ahead_start(&p.ahead, 1, ds41_engram_prefetch_read, &p));
    REQUIRE(!ds4_rows_ahead_wait(&p.ahead, 1, NULL, NULL));
    REQUIRE(!ds4_rows_ahead_join(&p.ahead, false));
    puts("V4.1 Engram prefix publication, completion race, read failure and cancellation: PASS");
    rc = 0;
done:
    ds4_rows_ahead_join(&a, true);
    ds4_rows_ahead_join(&p.ahead, true);
    return rc;
}

static bool engram_reader_run(ds41_engram_prefetch *p, const ds4_engram_table *table,
                              uint32_t (*ids)[2][DS4_ENGRAM_COLS], uint32_t count, uint32_t piece, bool dedup,
                              bool cancel, float *out, uint32_t *inv, uint32_t *row_base) {
    memset(row_base, 0, (count / piece + 2u) * sizeof(*row_base));
    *p = (ds41_engram_prefetch){.ahead = {.count = count, .cancel = cancel}, .table = table, .ids = ids[0][0],
        .out = out, .inv = inv, .row_base = row_base, .piece = piece, .dedup = dedup};
    return ds41_engram_prefetch_read(&p->ahead, p);
}

static int check_engram_dedup_reader(void) {
    enum { TABLE_ROWS = 4099, PIECE = 2048, MAX = 2 * PIECE + 1, ROW = DS4_ENGRAM_COLS * DS4_ENGRAM_DIM };
    const uint32_t counts[] = {1, 5, 8, 9, 31, 33, PIECE, PIECE + 777, MAX};
    int rc = 1, fd = -1;
    char path[] = "tests/engram-dedup-rows-XXXXXX";
    uint8_t *raw = malloc((size_t)TABLE_ROWS * DS4_ENGRAM_ROW_BYTES);
    uint32_t (*ids)[2][DS4_ENGRAM_COLS] = malloc((size_t)MAX * sizeof(*ids));
    float *plain = malloc((size_t)MAX * ROW * sizeof(float)), *packed = malloc((size_t)MAX * ROW * sizeof(float));
    uint32_t *inv = malloc((size_t)MAX * sizeof(uint32_t)), *plain_inv = malloc((size_t)MAX * sizeof(uint32_t));
    uint32_t *row_base = malloc((MAX / PIECE + 2u) * sizeof(uint32_t));
    uint32_t *plain_base = malloc((MAX / PIECE + 2u) * sizeof(uint32_t));
    ds4_engram_table table = {.fd = -1};
    ds41_engram_prefetch p = {0};
    uint64_t rng = 0x2545f4914f6cdd1dull;
    uint32_t packed_pieces = 0;
    REQUIRE(raw && ids && plain && packed && inv && plain_inv && row_base && plain_base);
    setenv("DS4_CORE_MM_STAGED_SMALL", "0", 1); setenv("DS4_CORE_MM_SPLITK", "0", 1);
    for (size_t i = 0; i < (size_t)TABLE_ROWS * DS4_ENGRAM_ROW_BYTES; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        const size_t j = i % DS4_ENGRAM_ROW_BYTES;
        raw[i] = j < DS4_ENGRAM_DIM ? (uint8_t)(rng & 0xf7u) : (uint8_t)(120u + rng % 15u);
    }
    fd = mkstemp(path);
    REQUIRE(fd >= 0);
    REQUIRE(write(fd, raw, (size_t)TABLE_ROWS * DS4_ENGRAM_ROW_BYTES) == (ssize_t)TABLE_ROWS * DS4_ENGRAM_ROW_BYTES);
    REQUIRE(ds4_engram_table_open(&table, path, 0, TABLE_ROWS));
    for (uint32_t shape = 0; shape < 3; shape++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
            const uint32_t count = counts[ci], distinct = shape == 0 ? count : shape == 1 ? count / 3u + 1u : 4u;
            for (uint32_t t = 0; t < count; t++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                const uint32_t tuple = shape == 0 ? t : (uint32_t)(rng % distinct);
                for (uint32_t c = 0; c < DS4_ENGRAM_COLS; c++) {
                    ids[t][0][c] = (uint32_t)(((uint64_t)tuple * 2654435761u + c * 97u) % TABLE_ROWS);
                    ids[t][1][c] = UINT32_MAX;
                }
            }
            for (size_t i = 0; i < (size_t)count * ROW; i++) { plain[i] = NAN; packed[i] = NAN; }
            REQUIRE(engram_reader_run(&p, &table, ids, count, PIECE, false, false, plain, plain_inv, plain_base));
            REQUIRE(engram_reader_run(&p, &table, ids, count, PIECE, true, false, packed, inv, row_base));
            REQUIRE(p.ahead.ready == count);
            for (uint32_t off = 0, k = 0; off < count; off += PIECE, k++) {
                const uint32_t n = count - off < PIECE ? count - off : PIECE;
                const uint32_t unique = row_base[k + 1u] - row_base[k];
                REQUIRE(plain_base[k] == off && plain_base[k + 1u] == off + n);
                REQUIRE(unique >= 1u && unique <= n);
                REQUIRE(n > 8u || unique == n);
                REQUIRE(shape != 0 || unique == n);
                if (shape == 2 && n > 8u) REQUIRE(unique <= 4u);
                packed_pieces += unique < n;
                for (uint32_t t = off; t < off + n; t++) {
                    REQUIRE(plain_inv[t] == t);
                    REQUIRE(inv[t] >= row_base[k] && inv[t] < row_base[k + 1u]);
                    REQUIRE(!memcmp(packed + (size_t)inv[t] * ROW, plain + (size_t)t * ROW, ROW * sizeof(float)));
                }
                for (uint32_t r = row_base[k]; r < row_base[k + 1u]; r++) {
                    bool used = false;
                    for (uint32_t t = off; !used && t < off + n; t++) used = inv[t] == r;
                    REQUIRE(used);
                }
            }
            for (size_t i = (size_t)row_base[(count + PIECE - 1u) / PIECE] * ROW; i < (size_t)count * ROW; i++)
                REQUIRE(isnan(packed[i]));
        }
    }
    REQUIRE(packed_pieces > 0);
    setenv("DS4_CORE_MM_TAIL", "0", 1);
    REQUIRE(engram_reader_run(&p, &table, ids, PIECE, PIECE, true, false, packed, inv, row_base));
    unsetenv("DS4_CORE_MM_TAIL");
    REQUIRE(row_base[1] == PIECE);
    unsetenv("DS4_CORE_MM_STAGED_SMALL"); unsetenv("DS4_CORE_MM_SPLITK");
    REQUIRE(engram_reader_run(&p, &table, ids, PIECE, PIECE, true, false, packed, inv, row_base));
    REQUIRE(row_base[1] == PIECE);
    REQUIRE(!engram_reader_run(&p, &table, ids, PIECE, PIECE, true, true, packed, inv, row_base));
    REQUIRE(p.ahead.ready == 0);
    puts("V4.1 Engram tuple dedup in the reader: unique rows packed per piece, every token's rows equal to the plain read, "
         "no dedup at 8 rows or fewer or when the matmul cannot keep the class, cancellation PASS");
    rc = 0;
done:
    ds4_rows_ahead_join(&p.ahead, true);
    ds4_engram_table_close(&table);
    if (fd >= 0) { close(fd); unlink(path); }
    free(raw); free(ids); free(plain); free(packed); free(inv); free(plain_inv); free(row_base); free(plain_base);
    return rc;
}

static int check_window_rows(void) {
    enum { WINDOW = 128, MAX_ROWS = 2048 };
    int rc = 1;
    g_ds4_shape = DS4_SHAPE_FLASH41;
    const uint64_t row_bytes = DS4_N_HEAD_DIM * sizeof(float);
    const uint64_t window_bytes = WINDOW * row_bytes + sizeof(float);
    const uint32_t positions[] = {0, 1, 100, 126, 127, 128, 255, 2047, 5000, 7686, 7813};
    const uint32_t counts[] = {1, 2, 5, 31, 64, 126, 127, 128, 129, 200, 255, 256, 1669, MAX_ROWS};
    uint32_t *rows = malloc(MAX_ROWS * row_bytes), *start = malloc(window_bytes);
    uint32_t *want = malloc(window_bytes), *got = malloc(window_bytes);
    ds4_gpu_tensor *src = NULL, *old = NULL, *now = NULL;
    REQUIRE(rows && start && want && got && ds4_gpu_init());
    uint32_t h = 2166136261u;
    for (uint64_t i = 0; i < MAX_ROWS * row_bytes / 4u; i++) { h ^= (uint32_t)i; h *= 16777619u; rows[i] = h; }
    for (uint64_t i = 0; i < window_bytes / 4u; i++) start[i] = 0x7fc0dead ^ (uint32_t)i;
    src = ds4_gpu_tensor_alloc(MAX_ROWS * row_bytes);
    old = ds4_gpu_tensor_alloc(window_bytes);
    now = ds4_gpu_tensor_alloc(window_bytes);
    REQUIRE(src && old && now && ds4_gpu_tensor_write(src, 0, rows, MAX_ROWS * row_bytes));
    uint32_t cases = 0;
    for (uint32_t p = 0; p < sizeof(positions) / sizeof(*positions); p++) {
        for (uint32_t c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
            const uint32_t pos = positions[p], count = counts[c];
            REQUIRE(ds4_gpu_tensor_write(old, 0, start, window_bytes) && ds4_gpu_tensor_write(now, 0, start, window_bytes));
            REQUIRE(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < count; t++)
                REQUIRE(ds4_gpu_tensor_copy(old, (uint64_t)((pos + t) % WINDOW) * row_bytes, src,
                                            (uint64_t)t * row_bytes, row_bytes));
            REQUIRE(ds41_window_store(now, src, pos, count));
            REQUIRE(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            REQUIRE(ds4_gpu_tensor_read(old, 0, want, window_bytes) && ds4_gpu_tensor_read(now, 0, got, window_bytes));
            if (memcmp(want, got, window_bytes)) {
                fprintf(stderr, "FAIL V4.1 window rows at position %u, %u rows: the ring differs from a row at a time\n",
                        pos, count);
                goto done;
            }
            cases++;
        }
    }
    printf("V4.1 window rows: %u position and row-count cases store the ring a row at a time does, byte for byte, "
           "the guard untouched: PASS\n", cases);
    rc = 0;
done:
    ds4_gpu_tensor_free(now); ds4_gpu_tensor_free(old); ds4_gpu_tensor_free(src);
    free(got); free(want); free(start); free(rows);
    return rc;
}

static int check_wide_prefill(const char *path, const char *prompt_path,
                              bool cancel_only, bool decoder_cancel, const char *control_env) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    char *prompt = NULL;
    size_t prompt_bytes;
    int rc = 1;
    const bool engram_overlap = control_env &&
        (!strcmp(control_env, "DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH") ||
         !strcmp(control_env, "DS4_METAL_DISABLE_V41_ENGRAM_PIPELINE") ||
         !strcmp(control_env, "DS4_METAL_DISABLE_V41_ENGRAM_DEDUP"));
    const bool chunk_partition = control_env && !strcmp(control_env, "DS4_METAL_DISABLE_V41_WIDE_CHUNK");
    const bool compact_carry = control_env && !strcmp(control_env, "DS4_METAL_DISABLE_V41_COMPACT_CARRY");
    const bool prefill_alias = control_env && !strcmp(control_env, "DS4_METAL_DISABLE_V41_PREFILL_ALIAS");
    const bool packed_wide = control_env && !strcmp(control_env, "DS4_METAL_DISABLE_V41_PACKED_M32N128");
    const bool wide_case = chunk_partition || packed_wide || prefill_alias;
    const bool resident = control_env && !strcmp(control_env, "DS4_METAL_DISABLE_V41_PREFILL_PIPELINE");
    const char *label = engram_overlap ? "Engram overlap" : control_env ? control_env : "wide";
    const uint32_t context = wide_case ? 34816u : 24576u;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = context, .power_percent = 100, .ssd_streaming = !resident,
        .ssd_streaming_cache_bytes = resident ? 0 : UINT64_C(64) << 30};
    if (!decoder_cancel && !control_env) setenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX", "1", 1);
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &prompt_bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > (wide_case ? 26624 : 18433));
    if (chunk_partition || compact_carry || prefill_alias) setenv(control_env, "1", 1);
    REQUIRE(ds4_session_create(&control, engine, context) == 0);
    if (chunk_partition || compact_carry || prefill_alias) unsetenv(control_env);
    REQUIRE(ds4_session_create(&candidate, engine, context) == 0);
    ds41_gpu_graph *a = &control->ds41_graph, *b = &candidate->ds41_graph;
    REQUIRE(!chunk_partition || (a->prefill_cap == 2048u && b->prefill_cap == 8192u));
    REQUIRE(!packed_wide || (a->prefill_cap == 8192u && b->prefill_cap == 8192u));
    REQUIRE(!compact_carry || (!a->compact_carry && b->compact_carry));
    if (prefill_alias) {
        REQUIRE(!a->prefill_alias && b->prefill_alias);
        const uint64_t saved = (uint64_t)b->prefill_cap *
            ((2u * DS4_N_HC + 3u + DS4_N_EXPERT_USED) * DS4_N_EMBD +
             (2u * DS4_N_EXPERT_USED + 3u) * DS4_N_FF_EXP) * sizeof(float);
        REQUIRE(a->allocation_bytes == b->allocation_bytes + saved);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.flat_norm) == ds4_gpu_tensor_contents(b->batch.q));
        REQUIRE(ds4_gpu_tensor_contents(b->batch.experts) == ds4_gpu_tensor_contents(b->batch.q));
        REQUIRE(ds4_gpu_tensor_contents(b->batch.engram_kv) == ds4_gpu_tensor_contents(b->batch.q));
        const uint64_t cap = b->prefill_cap;
        const float *heads = ds4_gpu_tensor_contents(b->batch.heads);
        const float *low = ds4_gpu_tensor_contents(b->batch.low);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.gate) == heads);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.up) == heads + cap * DS4_N_EXPERT_USED * DS4_N_FF_EXP);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.shared_gate) == low);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.shared_up) == low + cap * DS4_N_FF_EXP);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.shared_mid) == low + cap * 2u * DS4_N_FF_EXP);
        REQUIRE(ds4_gpu_tensor_contents(b->batch.shared) == ds4_gpu_tensor_contents(b->batch.x));
        REQUIRE(ds4_gpu_tensor_contents(b->batch.routed) == ds4_gpu_tensor_contents(b->batch.block));
        REQUIRE(ds4_gpu_tensor_contents(a->batch.flat_norm) != ds4_gpu_tensor_contents(a->batch.q));
        REQUIRE(ds4_gpu_tensor_contents(a->batch.experts) != ds4_gpu_tensor_contents(a->batch.q));
        REQUIRE(ds4_gpu_tensor_contents(a->batch.engram_kv) != ds4_gpu_tensor_contents(a->batch.q));
    }
    const uint32_t counts[] = {4096, 6144, wide_case ? 16384u : 8192u};
    for (size_t i = 0; !cancel_only && i < sizeof(counts) / sizeof(*counts); i++) {
        const uint32_t start = a->pos, count = counts[i];
        double t0 = now_sec();
        if (control_env) {
            setenv(control_env, "1", 1);
            REQUIRE(ds41_graph_prefill(a, &engine->model, &engine->weights, tokens.v + start,
                count, NULL, NULL, (int)(start + count), NULL, NULL));
            unsetenv(control_env);
        } else {
            for (uint32_t off = 0; off < count; off += a->prefill_cap) {
                const uint32_t rows = count - off < a->prefill_cap ? count - off : a->prefill_cap;
                REQUIRE(ds41_graph_prefill(a, &engine->model, &engine->weights,
                    tokens.v + start + off, rows, NULL, NULL,
                (int)(start + count), NULL, NULL));
            }
        }
        const double reference_seconds = now_sec() - t0;
        session_progress progress = {0};
        t0 = now_sec();
        REQUIRE(ds41_graph_prefill(b, &engine->model, &engine->weights,
            tokens.v + start, count, note_progress, &progress, (int)(start + count), NULL, NULL));
        const double candidate_seconds = now_sec() - t0;
        REQUIRE(progress.current == (int)(start + count));
        const uint32_t chunk = ds41_encoder_chunk_cap(b, count);
        const uint32_t encoder_chunks = (count + chunk - 1u) / chunk;
        const uint32_t decoder_chunk = count > chunk && chunk > 2048u ? 2048u : chunk;
        const uint32_t decoder_chunks = (count + decoder_chunk - 1u) / decoder_chunk;
        REQUIRE(control_env || progress.progress == (int)(20u * (encoder_chunks + decoder_chunks)));
        REQUIRE(a->pos == b->pos && !memcmp(&a->history, &b->history, sizeof(a->history)));
        ds41_state_span sa[64], sb[64];
        const uint32_t n = ds41_state_spans(a, a->pos, sa);
        REQUIRE(n == ds41_state_spans(b, b->pos, sb));
        for (uint32_t j = 0; j < n; j++) {
            REQUIRE(sa[j].bytes == sb[j].bytes);
            if (memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                       ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes)) {
                fprintf(stderr, "wide prefill mismatch: frontier %u state span %u\n", a->pos, j);
                goto done;
            }
        }
        REQUIRE(ds41_graph_logits(a, &engine->model, &engine->weights, control->logits));
        REQUIRE(ds41_graph_logits(b, &engine->model, &engine->weights, candidate->logits));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        fprintf(stderr, "V4.1 %s prefill start=%u count=%u: exact state/logits, %.2f -> %.2f t/s\n",
                label, start, count,
                count / reference_seconds, count / candidate_seconds);
    }
    if (!cancel_only) {
        REQUIRE(ds41_graph_step(a, &engine->model, &engine->weights, tokens.v[a->pos], control->logits));
        REQUIRE(ds41_graph_step(b, &engine->model, &engine->weights, tokens.v[b->pos], candidate->logits));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    }
    if (chunk_partition) {
        REQUIRE(tokens.len >= 32768);
        ds4_session_invalidate(control);
        ds4_session_invalidate(candidate);
        tokens.len = 32768;
        char err[256];
        REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
        REQUIRE(a->carry_cap == b->carry_cap && a->pos == 32768u && b->pos == a->pos);
        ds41_state_span sa[64], sb[64];
        const uint32_t n = ds41_state_spans(a, a->pos, sa);
        REQUIRE(n == ds41_state_spans(b, b->pos, sb));
        for (uint32_t j = 0; j < n; j++) {
            REQUIRE(sa[j].bytes == sb[j].bytes);
            REQUIRE(!memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                            ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes));
        }
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        puts("V4.1 32k automatic prefill partition: exact state/logits PASS");
    }
    ds4_session_invalidate(candidate);
    ds4_session_invalidate(control);
    const uint32_t cancel_chunk = ds41_encoder_chunk_cap(b, 8192u);
    session_progress cancelled = {.cancel_at = decoder_cancel ?
        (int)(20u * ((8192u + cancel_chunk - 1u) / cancel_chunk) + 1u) : engram_overlap ? 1 : 7,
                                   .snapshot_session = candidate};
    ds4_session_set_progress(candidate, note_progress, &cancelled);
    ds4_session_set_cancel(candidate, cancel_progress, &cancelled);
    tokens.len = 8192;
    char err[256];
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(cancelled.snapshot_checked && !b->valid && !candidate->checkpoint_valid);
    REQUIRE(!decoder_cancel || cancelled.current > 4096);
    ds4_session_set_progress(candidate, NULL, NULL);
    ds4_session_set_cancel(candidate, NULL, NULL);
    if (engram_overlap) {
        for (uint32_t table = 0; table < 2; table++) {
            ds4_session_invalidate(candidate);
            const int saved = b->table[table].fd;
            b->table[table].fd = -1;
            const bool failed = !ds41_graph_prefill(b, &engine->model, &engine->weights,
                tokens.v, 4096, NULL, NULL, 4096, NULL, NULL);
            b->table[table].fd = saved;
            REQUIRE(failed && !b->valid);
        }
    }
    tokens.len = 129;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
    REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    puts(engram_overlap ? "V4.1 Engram overlap: exact state/logits, cancellation, read errors and rebuild PASS" :
        control_env ? "V4.1 batched prefill: exact state/logits, cancellation and rebuild PASS" :
        decoder_cancel ? "V4.1 decoder suffix cancellation and exact rebuild: PASS" :
        "V4.1 wide initial/continued prefill and following decode are byte-identical: PASS");
    rc = 0;
done:
    if (control_env) unsetenv(control_env);
    unsetenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX");
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

static int check_prefill_alias_fallback(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    char *prompt = NULL;
    size_t bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 1024, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(64) << 30};
    const char *flags[] = {"DS4_METAL_DISABLE_V41_BATCH_ATTN",
        "DS4_METAL_DISABLE_V41_BATCH_MOE", "DS4_METAL_DISABLE_V41_BATCH_HC"};
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > 50);
    setenv("DS4_METAL_DISABLE_V41_PREFILL_ALIAS", "1", 1);
    REQUIRE(ds4_session_create(&control, engine, 1024) == 0);
    unsetenv("DS4_METAL_DISABLE_V41_PREFILL_ALIAS");
    REQUIRE(ds4_session_create(&candidate, engine, 1024) == 0);
    ds41_gpu_graph *a = &control->ds41_graph, *b = &candidate->ds41_graph;
    REQUIRE(!a->prefill_alias && b->prefill_alias);
    for (uint32_t mode = 0; mode < 8; mode++) {
        for (uint32_t j = 0; j < 3; j++) {
            if (mode & (1u << j)) setenv(flags[j], "1", 1);
            else unsetenv(flags[j]);
        }
        ds41_graph_reset(a); ds41_graph_reset(b);
        for (uint32_t pass = 0; pass < 2; pass++) {
            const uint32_t start = a->pos, count = pass ? 29 : 19;
            REQUIRE(ds41_graph_prefill(a, &engine->model, &engine->weights,
                tokens.v + start, count, NULL, NULL, (int)(start + count), NULL, NULL));
            REQUIRE(ds41_graph_prefill(b, &engine->model, &engine->weights,
                tokens.v + start, count, NULL, NULL, (int)(start + count), NULL, NULL));
            ds41_state_span sa[64], sb[64];
            const uint32_t n = ds41_state_spans(a, a->pos, sa);
            REQUIRE(a->pos == b->pos && n == ds41_state_spans(b, b->pos, sb));
            REQUIRE(!memcmp(&a->history, &b->history, sizeof(a->history)));
            for (uint32_t j = 0; j < n; j++) {
                REQUIRE(sa[j].bytes == sb[j].bytes);
                REQUIRE(!memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                    ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes));
            }
            REQUIRE(ds41_graph_logits(a, &engine->model, &engine->weights, control->logits));
            REQUIRE(ds41_graph_logits(b, &engine->model, &engine->weights, candidate->logits));
            REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
            fprintf(stderr, "V4.1 prefill storage aliases mode=%u count=%u: exact state/logits PASS\n",
                mode, count);
        }
        REQUIRE(ds41_graph_step(a, &engine->model, &engine->weights, tokens.v[a->pos], control->logits));
        REQUIRE(ds41_graph_step(b, &engine->model, &engine->weights, tokens.v[b->pos], candidate->logits));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    }
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    unsetenv("DS4_METAL_DISABLE_V41_PREFILL_ALIAS");
    for (uint32_t j = 0; j < 3; j++) unsetenv(flags[j]);
    ds4_tokens_free(&tokens); free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

static void note_deferred_progress(void *ud, const char *event, int current, int total) {
    session_progress *p = ud;
    assert(current >= p->current);
    note_progress(ud, event, current, total);
    if (p->cancel_at == -1 && !strcmp(event, "prefill_chunk") &&
        !p->snapshot_session->ds41_graph.valid) p->cancel_at = p->progress;
}

static int check_deferred_decoder(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    ds4_session_snapshot snap = {0};
    char *prompt = NULL, err[256] = {0};
    size_t bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 57344, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(48) << 30};
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len >= 49157);
    REQUIRE(ds4_session_create(&control, engine, opt.context_size) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, opt.context_size) == 0);
    ds41_gpu_graph *a = &control->ds41_graph, *b = &candidate->ds41_graph;
    REQUIRE(a->carry_cap >= 16384u && b->carry_cap >= 16384u);
    a->carry_cap = b->carry_cap = 16384u;
    session_progress short_tail = {.snapshot_session = candidate, .cancel_at = -1};
    ds4_session_set_progress(candidate, note_deferred_progress, &short_tail);
    ds4_session_set_cancel(candidate, cancel_progress, &short_tail);
    tokens.len = 16385;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    REQUIRE(short_tail.cancel_at == -1 && b->valid && candidate->checkpoint_valid);
    ds4_session_set_cancel(candidate, NULL, NULL);
    ds4_session_set_progress(candidate, NULL, NULL);
    ds4_session_invalidate(candidate);
    const int frontiers[] = {24577, 49155};
    for (size_t i = 0; i < sizeof(frontiers) / sizeof(*frontiers); i++) {
        tokens.len = frontiers[i];
        const int count = tokens.len - control->checkpoint.len;
        setenv("DS4_METAL_DISABLE_V41_DEFER_DECODER", "1", 1);
        double start = now_sec();
        REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        const double before = now_sec() - start;
        unsetenv("DS4_METAL_DISABLE_V41_DEFER_DECODER");
        session_progress progress = {.snapshot_session = candidate};
        ds4_session_set_progress(candidate, note_deferred_progress, &progress);
        start = now_sec();
        REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
        const double after = now_sec() - start;
        ds4_session_set_progress(candidate, NULL, NULL);
        REQUIRE(progress.current == tokens.len && progress.snapshot_checked && progress.snapshot_ready);
        REQUIRE(a->valid && b->valid && a->pos == b->pos);
        REQUIRE(!memcmp(&a->history, &b->history, sizeof(a->history)));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        ds41_state_span sa[64], sb[64];
        const uint32_t spans = ds41_state_spans(a, a->pos, sa);
        REQUIRE(spans == ds41_state_spans(b, b->pos, sb));
        for (uint32_t j = 0; j < spans; j++) {
            REQUIRE(sa[j].bytes == sb[j].bytes);
            REQUIRE(!memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes));
        }
        REQUIRE(ds4_session_save_snapshot(candidate, &snap, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_load_snapshot(candidate, &snap, err, sizeof(err)) == 0);
        ds4_session_snapshot_free(&snap);
        const int token = tokens.v[tokens.len++];
        REQUIRE(ds4_session_eval(control, token, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_eval(candidate, token, err, sizeof(err)) == 0);
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        fprintf(stderr, "V4.1 deferred decoder frontier=%d: exact state/logits/snapshot/nextdecode, %.2f -> %.2f t/s\n",
            frontiers[i], count / before, count / after);
    }
    ds4_session_invalidate(candidate);
    session_progress cancelled = {.snapshot_session = candidate, .cancel_at = -1};
    ds4_session_set_progress(candidate, note_deferred_progress, &cancelled);
    ds4_session_set_cancel(candidate, cancel_progress, &cancelled);
    tokens.len = 24577;
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(cancelled.current == 16384 && cancelled.snapshot_checked && !cancelled.snapshot_ready);
    REQUIRE(!b->valid && !candidate->checkpoint_valid);
    REQUIRE(ds4_session_save_snapshot(candidate, &snap, err, sizeof(err)) != 0);
    ds4_session_set_cancel(candidate, NULL, NULL);
    ds4_session_set_progress(candidate, NULL, NULL);
    ds4_session_invalidate(control);
    tokens.len = 129;
    REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    puts("V4.1 deferred decoder: exact initial/continued state and interruption recovery PASS");
    rc = 0;
done:
    unsetenv("DS4_METAL_DISABLE_V41_DEFER_DECODER");
    if (rc) fprintf(stderr, "deferred decoder failure: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens); free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

typedef struct {
    ds41_gpu_graph *graph;
    int fault_at, cancel_past, saved_fd, current;
    bool swapped;
} carry_fault;

static void carry_fault_progress(void *ud, const char *event, int current, int total) {
    carry_fault *f = ud;
    (void)event; (void)total;
    f->current = current;
    if (!f->swapped && f->fault_at > 0 && current >= f->fault_at) {
        f->saved_fd = f->graph->table[0].fd;
        f->graph->table[0].fd = -1;
        f->swapped = true;
    }
}

static bool carry_fault_cancel(void *ud) {
    const carry_fault *f = ud;
    return f->cancel_past > 0 && f->current > f->cancel_past;
}

static bool carry_states_equal(ds41_gpu_graph *a, ds41_gpu_graph *b, const float *la, const float *lb) {
    ds41_state_span sa[64], sb[64];
    if (a->pos != b->pos || memcmp(&a->history, &b->history, sizeof(a->history))) return false;
    const uint32_t n = ds41_state_spans(a, a->pos, sa);
    if (n != ds41_state_spans(b, b->pos, sb)) return false;
    for (uint32_t j = 0; j < n; j++) {
        if (sa[j].bytes != sb[j].bytes ||
            memcmp(ds4_gpu_tensor_contents(sa[j].tensor), ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes)) {
            fprintf(stderr, "Engram carry mismatch: frontier %u state span %u\n", a->pos, j);
            return false;
        }
    }
    return !memcmp(la, lb, DS4_N_VOCAB * sizeof(float));
}

static int check_engram_carry(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    char *prompt = NULL, err[256] = {0};
    size_t bytes;
    int rc = 1, *wrong = NULL;
    carry_fault fault = {0};
    ds41_gpu_graph *a = NULL, *b = NULL;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 53248, .power_percent = 100};
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > 49152);
    REQUIRE(ds4_session_create(&control, engine, opt.context_size) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, opt.context_size) == 0);
    a = &control->ds41_graph;
    b = &candidate->ds41_graph;
    REQUIRE(!a->streaming && !b->streaming && !b->image_count);
    REQUIRE(a->carry_cap >= 8192 && b->carry_cap >= 8192);
    a->carry_cap = b->carry_cap = 8192;
    const uint32_t frontiers[] = {24576, 49152};
    for (uint32_t i = 0; i < 2; i++) {
        tokens.len = (int)frontiers[i];
        setenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY", "1", 1);
        REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY");
        const uint32_t before = b->engram_carries;
        REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
        REQUIRE(a->engram_carries == 0 && b->engram_carries > before && !b->engram_read.ahead.active);
        REQUIRE(carry_states_equal(a, b, control->logits, candidate->logits));
        fprintf(stderr, "V4.1 Engram carry at %u: %u passes took table 0 from the carry, exact state/logits PASS\n",
                b->pos, b->engram_carries - before);
    }
    for (uint32_t i = 0; i < 4; i++) {
        const int token = sample_argmax(control->logits, DS4_N_VOCAB);
        REQUIRE(ds4_session_eval(control, token, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_eval(candidate, token, err, sizeof(err)) == 0);
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    }

    ds4_session_invalidate(control);
    ds4_session_invalidate(candidate);
    ds41_graph_reset(a);
    ds41_graph_reset(b);
    wrong = malloc(8192u * sizeof(int));
    REQUIRE(wrong);
    memcpy(wrong, tokens.v + 8192, 8192u * sizeof(int));
    for (int j = 0; j < tokens.len; j++)
        if (b->token_map[tokens.v[j]] != b->token_map[wrong[4000]]) { wrong[4000] = tokens.v[j]; break; }
    REQUIRE(wrong[4000] != tokens.v[8192 + 4000]);
    const struct { const int *next; uint32_t next_count; bool adopt; } sweeps[] = {
        {wrong, 8192, false}, {NULL, 0, false}, {tokens.v + 24576, 6144, false},
        {NULL, 0, false}, {tokens.v + 40960, 8192, false}, {NULL, 0, true},
    };
    for (uint32_t i = 0; i < 6; i++) {
        const int *t = tokens.v + 8192u * i;
        const uint32_t before = b->engram_carries;
        REQUIRE(ds41_graph_prefill(a, &engine->model, &engine->weights, t, 8192, NULL, NULL,
                                   (int)(8192u * (i + 1u)), NULL, NULL));
        b->engram_next = sweeps[i].next;
        b->engram_next_count = sweeps[i].next_count;
        REQUIRE(ds41_graph_prefill(b, &engine->model, &engine->weights, t, 8192, NULL, NULL,
                                   (int)(8192u * (i + 1u)), NULL, NULL));
        REQUIRE(b->engram_carries == before + (sweeps[i].adopt ? 1u : 0u));
        REQUIRE(b->engram_read.ahead.active == (sweeps[i].next != NULL));
        REQUIRE(!sweeps[i].next || b->engram_carry_count == sweeps[i].next_count);
    }
    REQUIRE(ds41_graph_logits(a, &engine->model, &engine->weights, control->logits));
    REQUIRE(ds41_graph_logits(b, &engine->model, &engine->weights, candidate->logits));
    REQUIRE(carry_states_equal(a, b, control->logits, candidate->logits));
    puts("V4.1 Engram carry for other ids or another count refused, the matching one taken: exact PASS");

    ds4_session_invalidate(control);
    ds4_session_invalidate(candidate);
    tokens.len = 24576;
    setenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY", "1", 1);
    REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
    unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY");
    fault = (carry_fault){.graph = b, .cancel_past = 8192 + 3400};
    ds4_session_set_progress(candidate, carry_fault_progress, &fault);
    ds4_session_set_cancel(candidate, carry_fault_cancel, &fault);
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(!b->engram_read.ahead.active && !b->engram_carry_count);
    ds4_session_set_cancel(candidate, NULL, NULL);
    fault = (carry_fault){.graph = b, .fault_at = 1000};
    ds4_session_invalidate(candidate);
    const int failed = ds4_session_sync(candidate, &tokens, err, sizeof(err));
    if (fault.swapped) b->table[0].fd = fault.saved_fd;
    REQUIRE(fault.swapped && failed != 0 && failed != DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(!b->engram_read.ahead.active);
    ds4_session_set_progress(candidate, NULL, NULL);
    ds4_session_invalidate(candidate);
    REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
    REQUIRE(carry_states_equal(a, b, control->logits, candidate->logits));
    ds4_session_invalidate(candidate);
    ds41_graph_reset(b);
    b->engram_next = tokens.v + 8192;
    b->engram_next_count = 8192;
    REQUIRE(ds41_graph_prefill(b, &engine->model, &engine->weights, tokens.v, 8192, NULL, NULL, 8192, NULL, NULL));
    REQUIRE(b->engram_read.ahead.active);
    ds41_graph_reset(b);
    REQUIRE(!b->engram_read.ahead.active && !b->engram_carry_count);
    puts("V4.1 Engram carry: cancellation and a table-0 read error during the carry, reset with a carry running, "
         "exact rebuild PASS");
    rc = 0;
done:
    if (fault.swapped && b && b->table[0].fd < 0) b->table[0].fd = fault.saved_fd;
    unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY");
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    free(wrong);
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

static int check_sweep_partitions(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    char *prompt = NULL, err[256] = {0};
    size_t bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 53248, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(56) << 30};
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > 49152);
    REQUIRE(ds4_session_create(&control, engine, opt.context_size) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, opt.context_size) == 0);
    ds41_gpu_graph *a = &control->ds41_graph, *b = &candidate->ds41_graph;
    REQUIRE(a->carry_cap >= 24576 && b->carry_cap >= 24576);
    a->carry_cap = 8192;
    const uint32_t frontiers[] = {24576, 49152};
    for (uint32_t i = 0; i < 2; i++) {
        tokens.len = (int)frontiers[i];
        REQUIRE(ds4_session_sync(control, &tokens, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_sync(candidate, &tokens, err, sizeof(err)) == 0);
        ds41_state_span sa[64], sb[64];
        const uint32_t n = ds41_state_spans(a, a->pos, sa);
        REQUIRE(a->pos == b->pos && a->pos == frontiers[i]);
        REQUIRE(!memcmp(&a->history, &b->history, sizeof(a->history)));
        REQUIRE(n == ds41_state_spans(b, b->pos, sb));
        for (uint32_t j = 0; j < n; j++) {
            REQUIRE(sa[j].bytes == sb[j].bytes);
            REQUIRE(!memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes));
        }
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        fprintf(stderr, "V4.1 sweep partitions at %u: exact state/logits PASS\n", a->pos);
    }
    for (uint32_t i = 0; i < 8; i++) {
        const int token = sample_argmax(control->logits, DS4_N_VOCAB);
        REQUIRE(ds4_session_eval(control, token, err, sizeof(err)) == 0);
        REQUIRE(ds4_session_eval(candidate, token, err, sizeof(err)) == 0);
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    }
    puts("V4.1 sweep partitions: initial/continued prefill and following decode exact PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

static int check_decoder_suffix(const char *path, const char *prompt_path) {
    ds4_engine *engine = NULL;
    ds4_session *control = NULL, *candidate = NULL;
    ds4_tokens tokens = {0};
    char *prompt = NULL;
    size_t prompt_bytes;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 18432, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(64) << 30};
    setenv("DS4_METAL_DISABLE_V41_BATCH_MOE", "1", 1);
    setenv("DS4_METAL_DISABLE_V41_BATCH_ATTN", "1", 1);
    REQUIRE(imatrix_read_text_file(prompt_path, &prompt, &prompt_bytes));
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    ds4_encode_chat_prompt(engine, NULL, prompt, DS4_THINK_NONE, &tokens);
    REQUIRE(tokens.len > 16386);
    REQUIRE(ds4_session_create(&control, engine, 18432) == 0);
    REQUIRE(ds4_session_create(&candidate, engine, 18432) == 0);
    ds41_gpu_graph *a = &control->ds41_graph, *b = &candidate->ds41_graph;
    for (uint32_t pass = 0; pass < 2; pass++) {
        const uint32_t start = a->pos, count = 8192;
        setenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX", "1", 1);
        double t0 = now_sec();
        REQUIRE(ds41_graph_prefill(a, &engine->model, &engine->weights,
            tokens.v + start, count, NULL, NULL, (int)(start + count), NULL, NULL));
        const double reference = now_sec() - t0;
        unsetenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX");
        t0 = now_sec();
        REQUIRE(ds41_graph_prefill(b, &engine->model, &engine->weights,
            tokens.v + start, count, NULL, NULL, (int)(start + count), NULL, NULL));
        const double candidate_time = now_sec() - t0;
        ds41_state_span sa[64], sb[64];
        const uint32_t n = ds41_state_spans(a, a->pos, sa);
        REQUIRE(a->pos == b->pos && n == ds41_state_spans(b, b->pos, sb));
        for (uint32_t j = 0; j < n; j++) {
            REQUIRE(sa[j].bytes == sb[j].bytes);
            if (memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                       ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes)) {
                fprintf(stderr, "decoder suffix mismatch: frontier %u span %u\n", a->pos, j);
                goto done;
            }
        }
        REQUIRE(!memcmp(&a->history, &b->history, sizeof(a->history)));
        REQUIRE(ds41_graph_logits(a, &engine->model, &engine->weights, control->logits));
        REQUIRE(ds41_graph_logits(b, &engine->model, &engine->weights, candidate->logits));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
        fprintf(stderr, "V4.1 decoder suffix start=%u count=%u: exact state/logits, %.2f -> %.2f t/s\n",
                start, count, count / reference, count / candidate_time);
        REQUIRE(ds41_graph_step(a, &engine->model, &engine->weights, tokens.v[a->pos], control->logits));
        REQUIRE(ds41_graph_step(b, &engine->model, &engine->weights, tokens.v[b->pos], candidate->logits));
        REQUIRE(!memcmp(control->logits, candidate->logits, DS4_N_VOCAB * sizeof(float)));
    }
    puts("V4.1 exact decoder dependency suffix: initial/continued prefill and decode PASS");
    rc = 0;
done:
    unsetenv("DS4_METAL_DISABLE_V41_BATCH_MOE");
    unsetenv("DS4_METAL_DISABLE_V41_BATCH_ATTN");
    unsetenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX");
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_tokens_free(&tokens);
    free(prompt);
    ds4_session_free(candidate); ds4_session_free(control); ds4_engine_close(engine);
    return rc;
}

static int check_decoder_publication(const char *path, bool encoder) {
    ds4_engine *engine = NULL;
    ds4_session *a = NULL, *b = NULL;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 19000, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(32) << 30};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    REQUIRE(ds4_session_create(&a, engine, 19000) == 0);
    REQUIRE(ds4_session_create(&b, engine, 19000) == 0);
    ds41_gpu_graph *old = &a->ds41_graph, *fast = &b->ds41_graph;
    const struct { uint32_t start, count; } shapes[] = {
        {0, 1}, {0, 2}, {127, 1}, {127, 31}, {128, 129}, {129, 513}, {8191, 4096}, {16383, 2048}};
    const uint32_t layers[] = {20, 2, 8, 14};
    for (uint32_t li = 0; li < (encoder ? 4u : 1u); li++) {
    const uint32_t il = layers[li], ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0 : il < 14 ? 1 : il < 20 ? 2 : 3;
    for (size_t shape = 0; shape < sizeof(shapes) / sizeof(*shapes); shape++) {
        const uint32_t start = shapes[shape].start, count = shapes[shape].count;
        if (count > fast->prefill_cap) continue;
        float *norm = ds4_gpu_tensor_contents(old->batch.norm);
        REQUIRE(norm);
        uint32_t rng = 41;
        for (uint64_t i = 0; i < (uint64_t)count * DS4_N_EMBD; i++) {
            rng = rng * 1664525u + 1013904223u;
            norm[i] = (float)((int)(rng >> 16) - 32768) / 16384.0f;
        }
        memcpy(ds4_gpu_tensor_contents(fast->batch.norm), norm,
               (size_t)count * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *expected[] = {old->compressed[owner], old->index_cache[owner]};
        ds4_gpu_tensor *actual[] = {fast->compressed[owner], fast->index_cache[owner]};
        const uint32_t widths[] = {DS4_N_HEAD_DIM, DS4_N_INDEXER_HEAD_DIM};
        for (uint32_t j = 0; j < 2; j++) {
            memset(ds4_gpu_tensor_contents(expected[j]), 0x3f, ds4_gpu_tensor_bytes(expected[j]));
            memset(ds4_gpu_tensor_contents(actual[j]), 0x3f, ds4_gpu_tensor_bytes(actual[j]));
        }
        for (uint32_t j = 0; j < DS4_N_HEAD_DIM; j++) {
            const float value = (float)((int)(j % 41u) - 20) / 32.0f;
            ((float *)ds4_gpu_tensor_contents(old->previous_kv[owner]))[j] = value;
            ((float *)ds4_gpu_tensor_contents(fast->previous_kv[owner]))[j] = value;
            ((float *)ds4_gpu_tensor_contents(old->previous_score[owner]))[j] = value;
            ((float *)ds4_gpu_tensor_contents(fast->previous_score[owner]))[j] = value;
        }
        ds41_gpu_graph row = *old;
        REQUIRE(ds4_gpu_begin_commands());
        for (uint32_t t = 0; t < count; t++) {
            row.pos = start + t;
            row.norm = old->rows_view[t].norm;
            REQUIRE(ds41_attention_publish(&row, &engine->model, &engine->weights.layer[il], il));
        }
        REQUIRE(ds4_gpu_end_commands());
        REQUIRE(ds4_gpu_begin_commands());
        REQUIRE(ds41_attention_publish_batch(fast, &fast->batch, &engine->model,
                                             &engine->weights.layer[il], il, start, count));
        REQUIRE(ds4_gpu_end_commands());
        for (uint32_t j = 0; j < 2; j++) {
            const float *x = ds4_gpu_tensor_contents(expected[j]);
            const float *y = ds4_gpu_tensor_contents(actual[j]);
            const uint64_t begin = (uint64_t)(start / ratio) * widths[j];
            const uint64_t end = (uint64_t)((start + count) / ratio) * widths[j];
            REQUIRE(!memcmp(x, y, (size_t)begin * sizeof(float)));
            REQUIRE(!memcmp(x + end, y + end,
                (size_t)ds4_gpu_tensor_bytes(expected[j]) - end * sizeof(float)));
            double error = 0, scale = 0;
            uint64_t changed = 0;
            for (uint64_t i = begin; i < end; i++) {
                REQUIRE(isfinite(x[i]) && isfinite(y[i]));
                const double d = (double)y[i] - x[i];
                error += d * d;
                scale += (double)x[i] * x[i];
                changed += x[i] != y[i];
            }
            const double relative = sqrt(error / fmax(scale, 1e-30));
            fprintf(stderr, "V4.1 publication layer=%u start=%u count=%u cache=%u RMS=%.9g changed=%llu/%llu\n",
                il, start, count, j, relative, (unsigned long long)changed,
                (unsigned long long)(end - begin));
            REQUIRE(changed == 0);
        }
        if (ratio == 2u) {
            ds4_gpu_tensor *previous[] = {old->previous_kv[owner], old->previous_score[owner]};
            ds4_gpu_tensor *current[] = {fast->previous_kv[owner], fast->previous_score[owner]};
            for (uint32_t j = 0; j < 2u; j++) {
                const float *x = ds4_gpu_tensor_contents(previous[j]);
                const float *y = ds4_gpu_tensor_contents(current[j]);
                double error = 0, scale = 0;
                for (uint32_t d = 0; d < DS4_N_HEAD_DIM; d++) {
                    REQUIRE(isfinite(x[d]) && isfinite(y[d]));
                    error += ((double)y[d] - x[d]) * ((double)y[d] - x[d]);
                    scale += (double)x[d] * x[d];
                }
                REQUIRE(sqrt(error / fmax(scale, 1e-30)) < 0.002);
                REQUIRE(!memcmp(x, y, DS4_N_HEAD_DIM * sizeof(float)));
            }
        }
    }
    }
    puts("V4.1 batched publication: byte-identical caches and intact guards PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_session_free(b); ds4_session_free(a); ds4_engine_close(engine);
    return rc;
}

static int check_attention_batches(const char *path, bool batch_index) {
    ds4_engine *engine = NULL;
    ds4_session *a = NULL, *b = NULL;
    int rc = 1;
    setenv("DS4_METAL_DISABLE_V41_BATCH_COMPRESS", "1", 1);
    if (!batch_index) setenv("DS4_METAL_DISABLE_V41_BATCH_INDEX", "1", 1);
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 19000, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(32) * 1024 * 1024 * 1024};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    REQUIRE(ds4_session_create(&a, engine, 19000) == 0);
    REQUIRE(ds4_session_create(&b, engine, 19000) == 0);
    ds41_gpu_graph *old = &a->ds41_graph, *fast = &b->ds41_graph;
    const struct { uint32_t start, count; } shapes[] = {
        {0, 31}, {127, 129}, {129, 513}, {16383, 1025}};
    const uint32_t layers[] = {0, 2, 3, 20, 24, 39};
    for (size_t shape = 0; shape < sizeof(shapes) / sizeof(*shapes); shape++) {
        const uint32_t start = shapes[shape].start, count = shapes[shape].count;
        for (size_t li = 0; li < sizeof(layers) / sizeof(*layers); li++) {
            const uint32_t il = layers[li], ratio = ds4_layer_compress_ratio(il);
            old->pos = fast->pos = start;
            ds41_state_span sa[64], sb[64];
            const uint32_t spans = ds41_state_spans(old, start + count, sa);
            REQUIRE(spans == ds41_state_spans(fast, start + count, sb));
            for (uint32_t j = 0; j < spans; j++) {
                REQUIRE(sa[j].bytes == sb[j].bytes);
                float *x = ds4_gpu_tensor_contents(sa[j].tensor);
                REQUIRE(x);
                for (uint64_t i = 0; i < sa[j].bytes / sizeof(float); i++)
                    x[i] = (float)((int)((i * 13u + j * 7u) % 101u) - 50) / 128.0f;
                memcpy(ds4_gpu_tensor_contents(sb[j].tensor), x, (size_t)sa[j].bytes);
            }
            ds4_gpu_tensor *inputs[] = {old->batch.norm, old->batch.qr, old->batch.q, old->batch.kv};
            ds4_gpu_tensor *copies[] = {fast->batch.norm, fast->batch.qr, fast->batch.q, fast->batch.kv};
            const uint32_t widths[] = {DS4_N_EMBD, DS4_N_LORA_Q,
                                       DS4_N_HEAD * DS4_N_HEAD_DIM, DS4_N_HEAD_DIM};
            for (size_t j = 0; j < sizeof(inputs) / sizeof(*inputs); j++) {
                float *x = ds4_gpu_tensor_contents(inputs[j]);
                REQUIRE(x);
                for (uint64_t i = 0; i < (uint64_t)count * widths[j]; i++)
                    x[i] = (float)((int)((i * 17u + j * 11u) % 97u) - 48) / 64.0f;
                memcpy(ds4_gpu_tensor_contents(copies[j]), x, (size_t)count * widths[j] * sizeof(float));
            }
            int32_t *ids = ds4_gpu_tensor_contents(old->batch.selected_comp);
            REQUIRE(ids);
            for (uint32_t t = 0; t < count; t++) {
                const uint32_t n = ratio ? (start + t + 1u) / ratio : 0;
                const uint32_t k = n < DS4_N_INDEXER_TOP_K ? n : DS4_N_INDEXER_TOP_K;
                for (uint32_t j = 0; j < DS4_N_INDEXER_TOP_K; j++)
                    ids[t * DS4_N_INDEXER_TOP_K + j] = j < k ? (int32_t)(k - 1u - j) : -1;
            }
            memcpy(ds4_gpu_tensor_contents(fast->batch.selected_comp), ids,
                   (size_t)count * DS4_N_INDEXER_TOP_K * sizeof(*ids));
            memset(ds4_gpu_tensor_contents(old->batch.block_mask), 0,
                   (size_t)ds4_gpu_tensor_bytes(old->batch.block_mask));
            memset(ds4_gpu_tensor_contents(fast->batch.block_mask), 0,
                   (size_t)ds4_gpu_tensor_bytes(fast->batch.block_mask));
            ds41_gpu_graph row = *old;
            REQUIRE(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < count; t++) {
                row.pos = start + t;
                row.norm = old->rows_view[t].norm;
                row.qr = old->rows_view[t].qr;
                row.q = old->rows_view[t].q;
                row.kv = old->rows_view[t].kv;
                row.heads = old->rows_view[t].heads;
                row.selected_comp = old->rows_view[t].selected_comp;
                row.block_mask = old->rows_view[t].block_mask;
                REQUIRE(ds41_attention(&row, &engine->model, &engine->weights.layer[il], il, true));
            }
            REQUIRE(ds4_gpu_end_commands());
            REQUIRE(ds4_gpu_begin_commands());
            REQUIRE(ds41_attention_batch(fast, &engine->model, &engine->weights.layer[il], il, count));
            REQUIRE(ds4_gpu_end_commands());
            for (uint32_t j = 0; j < spans; j++) {
                REQUIRE(memcmp(ds4_gpu_tensor_contents(sa[j].tensor),
                    ds4_gpu_tensor_contents(sb[j].tensor), (size_t)sa[j].bytes) == 0);
            }
            REQUIRE(memcmp(ds4_gpu_tensor_contents(old->batch.selected_comp),
                ds4_gpu_tensor_contents(fast->batch.selected_comp),
                (size_t)count * DS4_N_INDEXER_TOP_K * sizeof(int32_t)) == 0);
            const float *expected = ds4_gpu_tensor_contents(old->batch.heads);
            const float *actual = ds4_gpu_tensor_contents(fast->batch.heads);
            double error = 0, norm = 0, worst = 0;
            for (uint64_t i = 0; i < (uint64_t)count * DS4_N_HEAD * DS4_N_HEAD_DIM; i++) {
                REQUIRE(isfinite(actual[i]) && isfinite(expected[i]));
                const double d = (double)actual[i] - expected[i];
                error += d * d; norm += (double)expected[i] * expected[i];
                worst = fmax(worst, fabs(d));
            }
            const double relative = sqrt(error / fmax(norm, 1e-30));
            fprintf(stderr, "V4.1 batched attention layer=%u start=%u count=%u RMS=%.9g max=%.9g\n",
                    il, start, count, relative, worst);
            REQUIRE(relative < 0.002);
        }
    }
    puts("V4.1 batched causal attention: bounded output error and exact KV/index state: PASS");
    rc = 0;
done:
    unsetenv("DS4_METAL_DISABLE_V41_BATCH_INDEX");
    unsetenv("DS4_METAL_DISABLE_V41_BATCH_COMPRESS");
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_session_free(b); ds4_session_free(a); ds4_engine_close(engine);
    return rc;
}

static int check_partitions(const char *path) {
    ds4_model model = {.fd = -1};
    ds4_weights weights = {0};
    ds41_gpu_graph g = {.table = {{.fd = -1}, {.fd = -1}}};
    ds4_model_map_span_vec spans = {0};
    uint64_t *offsets = NULL, *sizes = NULL;
    float *expected = NULL, *actual = NULL, *first = NULL;
    int rc = 1;
    model_open(&model, path, true, false);
    config_validate_model(&model);
    REQUIRE(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    weights_bind(&weights, &model, false, 0, UINT32_MAX, true, false);
    ds4_gpu_model_residency_skip(1);
    REQUIRE(ds4_gpu_init());
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget(16);
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    REQUIRE(ds4_gpu_set_model_fd(model.fd));
    REQUIRE(ds41_graph_alloc(&g, &model, &weights, path, 1, true, 0, DS4_N_LAYER - 1u));
    const size_t bytes = DS4_N_EMBD * sizeof(float);
    const size_t head_bytes = DS4_N_HEAD * DS4_N_HEAD_DIM * sizeof(float);
    expected = malloc(head_bytes); actual = malloc(head_bytes); first = malloc(head_bytes);
    REQUIRE(expected && actual && first);
    float *x = ds4_gpu_tensor_contents(g.norm), *low = ds4_gpu_tensor_contents(g.low);
    REQUIRE(x && low);
    for (uint32_t i = 0; i < DS4_N_EMBD; i++) x[i] = (float)((int)(i * 37u % 257u) - 128) / 64;
    for (uint32_t i = 0; i < 8192; i++) low[i] = (float)((int)(i * 53u % 251u) - 125) / 64;
    REQUIRE(ds41_bf16(g.norm, DS4_N_EMBD) && ds41_bf16(g.low, 8192));
    float *qr = ds4_gpu_tensor_contents(g.qr), *heads = ds4_gpu_tensor_contents(g.heads);
    REQUIRE(qr && heads);
    for (uint32_t i = 0; i < DS4_N_LORA_Q; i++) qr[i] = x[i];
    for (uint32_t i = 0; i < DS4_N_HEAD * DS4_N_HEAD_DIM; i++) heads[i] = x[i % DS4_N_EMBD];
    const uint32_t layers[] = {0, 1, 14, 20, 39};
    const int32_t routes[][6] = {{0, 1, 63, 125, 190, 191},
        {192, 193, 255, 300, 382, 383}, {0, 383, 191, 192, 73, 267}};
    const float route_weights[] = {0.1f, 0.15f, 0.2f, 0.25f, 0.35f, 0.45f};
    REQUIRE(ds4_gpu_tensor_write(g.route_weights, 0, route_weights, sizeof(route_weights)));
    for (size_t i = 0; i < sizeof(layers) / sizeof(*layers); i++) {
        const uint32_t il = layers[i];
        const ds4_layer_weights *l = &weights.layer[il];
        free(spans.v); spans = (ds4_model_map_span_vec){0};
        model_map_span_vec_include_one(&spans, l->attn_output_b);
        model_map_span_vec_include_one(&spans, l->attn_output_a);
        model_map_span_vec_include_one(&spans, l->attn_q_b);
        model_map_span_vec_include_one(&spans, l->ffn_gate_exps);
        model_map_span_vec_include_one(&spans, l->ffn_up_exps);
        model_map_span_vec_include_one(&spans, l->ffn_down_exps);
        offsets = realloc(offsets, spans.len * sizeof(*offsets));
        sizes = realloc(sizes, spans.len * sizeof(*sizes));
        REQUIRE(offsets && sizes);
        for (uint32_t j = 0; j < spans.len; j++) {
            offsets[j] = spans.v[j].off;
            sizes[j] = spans.v[j].end - spans.v[j].off;
            REQUIRE(spans.v[j].end <= model.size);
        }
        REQUIRE(ds4_gpu_set_model_map_spans(model.map, model.size, offsets, sizes,
                                           spans.len, spans.max_tensor_bytes));
        REQUIRE(ds41_matmul(g.block, &model, l->attn_output_b, g.low, false));
        REQUIRE(ds4_gpu_tensor_read(g.block, 0, expected, bytes));
        for (uint32_t rank = 0; rank < 2; rank++) {
            REQUIRE(metal_graph_matmul_dense_quant_kslice(g.block, &model,
                l->attn_output_b, 8192, rank * 4096u, 4096, DS4_N_EMBD,
                g.low, rank * 4096u));
            REQUIRE(ds4_gpu_tensor_read(g.block, 0, rank ? actual : first, bytes));
        }
        for (uint32_t j = 0; j < DS4_N_EMBD; j++) actual[j] += first[j];
        REQUIRE(partition_close("attention K split", il, expected, actual, DS4_N_EMBD));
        REQUIRE(ds41_matmul(g.q, &model, l->attn_q_b, g.qr, true));
        REQUIRE(ds4_gpu_tensor_read(g.q, 0, expected, head_bytes));
        for (uint32_t rank = 0; rank < 2; rank++) {
            REQUIRE(ds41_matmul_rows(g.q, &model, l->attn_q_b, g.qr, rank * 16384u, 16384));
            REQUIRE(ds4_gpu_tensor_read(g.q, 0, actual + rank * 16384u, head_bytes / 2));
        }
        REQUIRE(partition_close("query row split", il, expected, actual, 32768));
        REQUIRE(ds4_gpu_attention_output_low_q8_tensor(g.low, model.map, model.size,
            l->attn_output_a->abs_offset, 4096, 1024, 8, g.heads));
        REQUIRE(ds4_gpu_tensor_read(g.low, 0, expected, 8192u * sizeof(float)));
        for (uint32_t rank = 0; rank < 2; rank++) {
            ds4_gpu_tensor *half = ds4_gpu_tensor_view(g.heads, rank * head_bytes / 2, head_bytes / 2);
            uint64_t row;
            REQUIRE(half && tensor_nbytes(l->attn_output_a->type, 4096, &row));
            const bool ok = ds4_gpu_attention_output_low_q8_tensor(g.low, model.map, model.size,
                l->attn_output_a->abs_offset + rank * 4096u * row, 4096, 1024, 4, half);
            ds4_gpu_tensor_free(half);
            REQUIRE(ok && ds4_gpu_tensor_read(g.low, 0, actual + rank * 4096u, 4096u * sizeof(float)));
        }
        REQUIRE(partition_close("output group split", il, expected, actual, 8192));
        for (uint32_t j = 0; j < 8192; j++) low[j] = (float)((int)(j * 53u % 251u) - 125) / 64;
        REQUIRE(ds41_bf16(g.low, 8192));
        uint64_t gate_row, down_row;
        REQUIRE(tensor_nbytes(l->ffn_gate_exps->type, DS4_N_EMBD, &gate_row));
        REQUIRE(tensor_nbytes(l->ffn_down_exps->type, DS4_N_FF_EXP, &down_row));
        ds4_gpu_set_streaming_expert_cache_expert_bytes(
            2 * gate_row * DS4_N_FF_EXP + down_row * DS4_N_EMBD);
        for (size_t r = 0; r < sizeof(routes) / sizeof(*routes); r++) {
            REQUIRE(ds4_gpu_tensor_write(g.selected, 0, routes[r], sizeof(routes[r])));
            for (int mode = 0; mode < 5; mode++) {
                if (mode >= 3) REQUIRE(ds4_gpu_tp_init(mode - 3, 2, NULL, 0, 0, 0, NULL, NULL));
                REQUIRE(ds4_gpu_begin_commands());
                REQUIRE(ds4_gpu_routed_moe_one_tensor(g.routed, g.gate, g.up, g.mid, g.experts,
                    model.map, model.size, l->ffn_gate_exps->abs_offset,
                    l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                    l->ffn_gate_exps->type, l->ffn_down_exps->type,
                    gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
                    DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, g.selected, g.route_weights,
                    DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP,
                    g.norm, NULL, il, mode == 0 || mode >= 3));
                REQUIRE(ds4_gpu_end_commands());
                REQUIRE(ds4_gpu_tensor_read(g.routed, 0,
                    mode == 0 ? expected : mode == 3 ? first : actual, bytes));
                if (mode >= 3) ds4_gpu_tp_shutdown();
                if (mode == 4) {
                    for (uint32_t j = 0; j < DS4_N_EMBD; j++) actual[j] += first[j];
                    REQUIRE(partition_close("expert split", il, expected, actual, DS4_N_EMBD));
                } else if (mode == 1 || mode == 2) {
                    REQUIRE(partition_close("SSD/resident", il, expected, actual, DS4_N_EMBD));
                }
            }
        }
    }
    puts("V4.1 real-weight attention and expert partitions: PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tp_shutdown();
    ds41_graph_free(&g); ds4_gpu_cleanup(); model_close(&model);
    free(spans.v); free(offsets); free(sizes);
    free(expected); free(actual); free(first);
    return rc;
}

static int check_session_accounting(const char *path) {
    ds4_engine *engine = NULL;
    ds4_session *small = NULL, *wide = NULL;
    int rc = 1;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = 16384, .power_percent = 100, .ssd_streaming = true,
        .ssd_streaming_cache_bytes = UINT64_C(16) << 30};
    REQUIRE(ds4_engine_open(&engine, &opt) == 0);
    setenv("DS4_METAL_DISABLE_V41_WIDE_CHUNK", "1", 1);
    REQUIRE(ds4_session_create(&small, engine, opt.context_size) == 0);
    const uint64_t first = engine->ds41_session_bytes;
    REQUIRE(first);
    unsetenv("DS4_METAL_DISABLE_V41_WIDE_CHUNK");
    REQUIRE(ds4_session_create(&wide, engine, opt.context_size) == 0);
    const uint64_t second = engine->ds41_session_bytes - first;
    REQUIRE(second > first);
    small->ds41_graph.carry_cap = 8192;
    ds4_session_free(small); small = NULL;
    REQUIRE(engine->ds41_session_bytes == second);
    setenv("DS4_METAL_DISABLE_V41_WIDE_CHUNK", "1", 1);
    ds4_session_free(wide); wide = NULL;
    REQUIRE(engine->ds41_session_bytes == 0);
    REQUIRE(ds4_session_create(&small, engine, opt.context_size) == 0);
    REQUIRE(engine->ds41_session_bytes == first);
    ds4_session_free(small); small = NULL;
    REQUIRE(engine->ds41_session_bytes == 0);
    puts("V4.1 session accounting retains allocation sizes across debug settings: PASS");
    rc = 0;
done:
    unsetenv("DS4_METAL_DISABLE_V41_WIDE_CHUNK");
    ds4_session_free(small); ds4_session_free(wide); ds4_engine_close(engine);
    return rc;
}

static int check_memory_plan(const char *path) {
    const uint64_t gib = UINT64_C(1073741824);
    ds4_engine e = {.model = {.fd = -1}};
    const uint64_t saved_shard = g_tp_shard_model_bytes;
    int rc = 1;
    model_open(&e.model, path, true, false);
    config_validate_model(&e.model);
    REQUIRE(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    REQUIRE(ds41_prefill_limit(8191) == 2048u);
    REQUIRE(ds41_prefill_limit(8192) == 4096u);
    REQUIRE(ds41_prefill_limit(16383) == 4096u);
    REQUIRE(ds41_prefill_limit(16384) == 8192u);
    ds4_engine_options opt = {0};
    REQUIRE(!engine_warm_full_model(&opt));
    opt.warm_weights = true;
    REQUIRE(engine_warm_full_model(&opt));
    opt.inspect_only = true;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.inspect_only = false;
    opt.ssd_streaming = true;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.ssd_streaming = false;
    opt.cuda_tensor_parallel = true;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.cuda_tensor_parallel = false;
    opt.tp.role = DS4_TP_LEADER;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.tp.role = DS4_TP_WORKER;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.tp.role = DS4_TP_NONE;
    opt.distributed.role = DS4_DISTRIBUTED_WORKER;
    REQUIRE(!engine_warm_full_model(&opt));
    opt.distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    REQUIRE(!engine_warm_full_model(&opt));
    weights_bind(&e.weights, &e.model, false, 0, UINT32_MAX, true, false);
    REQUIRE(e.model.size < e.model.file_size);
    const bool q4 = e.weights.layer[0].ffn_gate_exps->type == DS4_TENSOR_Q4_K;
    REQUIRE(q4 || e.weights.layer[0].ffn_gate_exps->type == DS4_TENSOR_IQ2_XXS);
    g_tp_shard_model_bytes = 0;
    uint64_t graph = ds41_graph_bytes(1048576);
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 128 * gib, 110 * gib, 0));
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 256 * gib, 224 * gib, 0) == !q4);
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 512 * gib, 448 * gib, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 512 * gib, 110 * gib, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 0, 224 * gib, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 256 * gib, 0, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, UINT64_MAX, true, 512 * gib, 448 * gib, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 512 * gib, 448 * gib, 110 * gib));
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 512 * gib, 110 * gib, 448 * gib));
    g_tp_shard_model_bytes = (q4 ? 153 : 81) * gib;
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 128 * gib, 110 * gib, 0) == !q4);
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 256 * gib, 224 * gib, 0));
    g_tp_shard_model_bytes = 0;
    e.ssd_streaming = true;
    e.ssd_streaming_prefill_headroom_bytes = (q4 ? 16 : 8) * gib;
    e.ssd_streaming_cache_experts = DS4_N_LAYER * DS4_N_EXPERT;
    uint64_t expert = 0, fixed = 0;
    REQUIRE(ds4_streaming_routed_expert_bytes(&e.weights, &expert) && expert);
    REQUIRE(weights_streaming_non_routed_bytes(&e.weights, &fixed));
    REQUIRE(ds41_memory_admit_for_host(&e, graph, true, 128 * gib, 110 * gib, 0));
    REQUIRE(e.ssd_streaming_cache_bytes == (uint64_t)e.ssd_streaming_cache_experts * expert);
    REQUIRE(ds4_engine_dynamic_expert_cache_bytes(&e) == e.ssd_streaming_cache_bytes);
    uint64_t planned = fixed + graph + 2 * gib +
        ds4_engine_dynamic_expert_cache_bytes(&e) + e.ssd_streaming_prefill_headroom_bytes;
    REQUIRE(e.ssd_streaming_cache_experts > 0 && planned <= 110 * gib);
    REQUIRE(planned + expert > 110 * gib);
    const uint32_t fitted = e.ssd_streaming_cache_experts;
    REQUIRE(ds41_memory_admit_for_host(&e, graph, false, 128 * gib, 110 * gib, 0));
    REQUIRE(!ds41_memory_admit_for_host(&e, graph + expert, false, 128 * gib, 110 * gib, 0));
    REQUIRE(e.ssd_streaming_cache_experts == fitted);
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 8 * gib, 6 * gib, 0));
    e.ssd_streaming = false;
    e.ssd_streaming_prefill_headroom_bytes = 0;
    e.ssd_streaming_cache_experts = 0;
    e.ssd_streaming_cache_bytes = 0;
    e.backend = DS4_BACKEND_METAL;
    ds4_gpu_set_memory_ceiling(110 * gib);
    REQUIRE(!ds41_memory_admit_for_host(&e, graph, true, 512 * gib, 448 * gib, 448 * gib));
    ds4_gpu_set_memory_ceiling(0);
    {
        ds41_memory_law base_law, q4_law;
        REQUIRE(ds41_memory_law_for_host(&e, 512 * gib, 448 * gib, 448 * gib, &base_law));
        e.dflash = true;
        e.support_kind = DS4_SUPPORT_DFLASH;
        e.ds41_dfly.ready = true;
        e.ds41_dfly.block_size = 6u;
        const uint64_t q4_want = ds41_dfly_q4_bytes(&e);
        REQUIRE(q4_want > 0u);
        REQUIRE(ds41_memory_law_for_host(&e, 512 * gib, 448 * gib, 448 * gib, &q4_law));
        REQUIRE(q4_law.fixed == base_law.fixed + q4_want);
        e.dflash = false;
        e.support_kind = DS4_SUPPORT_NONE;
        e.ds41_dfly.ready = false;
    }
    puts("V4.1 disk-only Engram, 128/256/512 GiB residency, TP and SSD admission: PASS");
    rc = 0;
done:
    ds4_gpu_set_memory_ceiling(0);
    g_tp_shard_model_bytes = saved_shard;
    model_close(&e.model);
    return rc;
}

static int check_vision_routing(void) {
    enum { ROWS = 33, EXPERTS = 384, USED = 6 };
    ds41_gpu_graph *g = calloc(1, sizeof(*g));
    float *bias = NULL, *logits = NULL;
    int rc = 1;
    REQUIRE(g);
    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    g->pos = 100;
    ds4_vision_span spans[] = {
        {.token_start = 98, .embedding.token_count = 5},
        {.token_start = 109, .embedding.token_count = 9},
        {.token_start = 130, .embedding.token_count = 8}
    };
    g->images = spans;
    g->image_count = sizeof(spans) / sizeof(*spans);
    for (uint32_t start = 90; start < 141; start++) {
        uint8_t mask[ROWS];
        ds41_text_mask(g, start, ROWS, mask);
        for (uint32_t i = 0; i < ROWS; i++) {
            const uint32_t pos = start + i;
            const bool image = (pos >= 98 && pos < 103) ||
                (pos >= 109 && pos < 118) || (pos >= 130 && pos < 138);
            REQUIRE(mask[i] == !image);
            REQUIRE((ds4_vision_span_at(g->images, g->image_count, pos) != NULL) == image);
        }
    }
    REQUIRE(posix_memalign((void **)&bias, 16384, 16384) == 0);
    memset(bias, 0, 16384);
    logits = calloc(ROWS * EXPERTS, sizeof(float));
    REQUIRE(logits);
    for (int i = 0; i < EXPERTS; i++) {
        bias[i] = i >= 5 && i < 11 ? 10.0f : 0.0f;
        bias[EXPERTS + i] = i >= 310 && i < 316 ? 10.0f : 0.0f;
        for (int row = 0; row < ROWS; row++)
            logits[row * EXPERTS + i] = (float)i / 1000.0f + (float)row / 100.0f;
    }
    ds4_model model = {.map = (const uint8_t *)bias, .size = 16384};
    ds4_tensor text_bias = {.abs_offset = 0}, image_bias = {.abs_offset = EXPERTS * 4};
    ds4_layer_weights layer = {.ffn_exp_probs_b = &text_bias, .ffn_exp_probs_vl = &image_bias};
    REQUIRE(ds4_gpu_init() && ds4_gpu_set_model_map_range(bias, 16384, 0, 16384, 16384));
    g->prefill_tokens = ds4_gpu_tensor_alloc(ROWS * 4u);
    g->batch.route_logits = ds4_gpu_tensor_alloc(ROWS * EXPERTS * 4u);
    g->batch.route_probs = ds4_gpu_tensor_alloc(ROWS * EXPERTS * 4u);
    g->batch.route_weights = ds4_gpu_tensor_alloc(ROWS * USED * 4u);
    g->batch.selected = ds4_gpu_tensor_alloc(ROWS * USED * 4u);
    REQUIRE(g->prefill_tokens && g->batch.route_logits && g->batch.route_probs &&
            g->batch.route_weights && g->batch.selected);
    int tokens[ROWS] = {0};
    REQUIRE(ds4_gpu_tensor_write(g->prefill_tokens, 0, tokens, sizeof(tokens)));
    REQUIRE(ds4_gpu_tensor_write(g->batch.route_logits, 0, logits, ROWS * EXPERTS * 4u));
    const uint32_t counts[] = {1, 2, 3, 9, 17, 32, ROWS};
    for (unsigned mode = 0; mode < 2; mode++) {
        g->image_count = mode ? 0 : sizeof(spans) / sizeof(*spans);
        for (unsigned shape = 0; shape < sizeof(counts) / sizeof(*counts); shape++) {
            const uint32_t count = counts[shape];
            REQUIRE(ds4_gpu_begin_commands());
            REQUIRE(ds41_route_batch(g, &model, &layer, count));
            REQUIRE(ds4_gpu_end_commands());
            const int32_t *selected = ds4_gpu_tensor_contents(g->batch.selected);
            const float *weights = ds4_gpu_tensor_contents(g->batch.route_weights);
            REQUIRE(selected && weights);
            for (uint32_t row = 0; row < count; row++) {
                const int last = ds4_vision_span_at(g->images, g->image_count, g->pos + row) ? 315 : 10;
                double sum = 0;
                for (int k = 0; k < USED; k++)
                    sum += sqrt(log1p(exp((double)logits[row * EXPERTS + last - k])));
                for (int k = 0; k < USED; k++) {
                    const int id = last - k;
                    REQUIRE(selected[row * USED + k] == id);
                    const double expected = DS4_EXPERT_WEIGHT_SCALE *
                        sqrt(log1p(exp((double)logits[row * EXPERTS + id]))) / sum;
                    REQUIRE(fabs(weights[row * USED + k] - expected) < 2e-6);
                }
            }
        }
    }
    puts("V4.1 image masks and 384-expert text/visual routing against double reference: PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
    if (g) {
        ds4_gpu_tensor_free(g->batch.selected);
        ds4_gpu_tensor_free(g->batch.route_weights);
        ds4_gpu_tensor_free(g->batch.route_probs);
        ds4_gpu_tensor_free(g->batch.route_logits);
        ds4_gpu_tensor_free(g->prefill_tokens);
    }
    ds4_gpu_cleanup();
    free(logits);
    free(bias);
    free(g);
    return rc;
}

static int check_vision_encoder(const char *path, const char *image, const char *output) {
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return 1;
    e->vision_model.fd = -1;
    e->backend = DS4_BACKEND_METAL;
    e->vision_kind = DS4_VISION_DEEPSEEK4;
    e->vision_ready = true;
    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    model_open(&e->vision_model, path, true, false);
    deepseek4_vision_weights_bind_for(&e->deepseek4_vision_weights, &e->vision_model, NULL);
    ds4_vision_embedding first = {0}, second = {0};
    FILE *fp = NULL;
    char error[256] = {0};
    int rc = 1;
    REQUIRE(ds4_engine_vision_encode_file(e, image, &first, error, sizeof(error)));
    REQUIRE(ds4_engine_vision_encode_file(e, image, &second, error, sizeof(error)));
    REQUIRE(first.token_count > 0 && first.token_count == second.token_count);
    const size_t count = (size_t)first.token_count * DS4_N_EMBD;
    for (size_t i = 0; i < count; i++) REQUIRE(isfinite(first.data[i]));
    REQUIRE(!memcmp(first.data, second.data, count * sizeof(float)));
    fp = fopen(output, "wb");
    REQUIRE(fp && fwrite(first.data, sizeof(float), count, fp) == count);
    const int closed = fclose(fp);
    fp = NULL;
    REQUIRE(closed == 0);
    printf("V4.1 vision: %ux%u grid, %u rows of %u, finite and repeatable\n",
           first.grid_width, first.grid_height, first.token_count, DS4_N_EMBD);
    rc = 0;
done:
    if (rc && error[0]) fprintf(stderr, "%s\n", error);
    if (fp) fclose(fp);
    ds4_vision_embedding_free(&first);
    ds4_vision_embedding_free(&second);
    ds4_gpu_cleanup();
    model_close(&e->vision_model);
    free(e);
    return rc;
}

static void ds41_slice_lists(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard) {
    ds41_gpu_graph *g = &s->ds41_graph;
    for (uint32_t il = 0; il <= k && il < DS4_N_LAYER; il++)
        slice_add(il < k ? handed : guard, g->window[il], "window %u", il);
    for (uint32_t o = 0; o < 4u; o++) {
        slice_list *l = o < 3u && ds41_slice_uses_owner(0, k - 1u, o) ? handed : guard;
        slice_add(l, g->compressed[o], "compressed rows %u", o);
        slice_add(l, g->index_cache[o], "indexer rows %u", o);
        slice_add(l, g->previous_kv[o], "pooled pair %u", o);
        slice_add(l, g->previous_score[o], "pooled score %u", o);
    }
    slice_add(ds41_selection_source(k) ? handed : guard, g->batch.selected_comp, "indexer selection");
    slice_add(guard, g->carry.residual, "carried residual");
    slice_add(guard, g->carry.pre, "carried pre");
    slice_add(guard, g->carry.ffn_split, "carried split");
    slice_add(guard, g->carry.selected_comp, "carried selection");
    slice_add(guard, g->carry.block_mask, "carried block mask");
    slice_add(guard, g->batch.block_mask, "block mask");
}

static uint64_t ds41_slice_bound(ds4_session *s, uint32_t k, uint32_t pos0, uint32_t rows, uint64_t lower) {
    (void)s;
    if (!ds41_kv_packed()) return lower;
    const uint32_t end = pos0 + rows, wn = end - ds41_lower_window_start(end);
    return lower + (uint64_t)k * wn * (512u * sizeof(float) - ds41_lower_window_row_bytes());
}

static void ds41_slice_place(ds4_session *s, uint32_t pos0) {
    ds41_gpu_graph *g = &s->ds41_graph;
    g->pos = pos0;
    g->valid = true;
    g->decoder_owed = false;
    g->plan_rows = g->carry_mask_cols = 0;
}

static bool ds41_slice_whole(ds4_session *s, uint32_t pos, char *why, size_t len) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    if (g->valid && g->pos == pos && !g->plan_rows && !g->carry_mask_cols && !g->decoder_owed &&
        !s->helper_carried.rows)
        return true;
    snprintf(why, len, "at %u the graph is %s at %u with %u plan rows, %u carried mask columns%s%s", pos,
             g->valid ? "marked whole" : "not marked whole", g->pos, g->plan_rows, g->carry_mask_cols,
             g->decoder_owed ? ", its decoder owed" : "", s->helper_carried.rows ? ", a carried piece left" : "");
    return false;
}

static bool ds41_slice_made(ds4_session *s, char *why, size_t len) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    const uint32_t width = g->layer_end >= 20u ? (g->ctx + 7u) / 8u : 1u;
    const uint64_t want = (uint64_t)g->prefill_cap * width * sizeof(float);
    const uint64_t have = g->batch.block_mask ? ds4_gpu_tensor_bytes(g->batch.block_mask) : 0;
    if (have != want) {
        snprintf(why, len, "layers %u:%u's block mask holds %llu bytes, %u rows of %u columns are %llu",
                 g->layer_start, g->layer_end, (unsigned long long)have, g->prefill_cap, width,
                 (unsigned long long)want);
        return false;
    }
    uint64_t changed, first;
    if (!slice_scan(g->batch.block_mask, 0, &changed, &first)) {
        snprintf(why, len, "layers %u:%u's block mask could not be read", g->layer_start, g->layer_end);
        return false;
    }
    if (changed) {
        snprintf(why, len, "layers %u:%u's block-mask fill left %llu of its %llu bytes unset (first at byte %llu)",
                 g->layer_start, g->layer_end, (unsigned long long)changed, (unsigned long long)have,
                 (unsigned long long)first);
        return false;
    }
    return true;
}

static bool ds41_slice_mask(ds4_session *s, uint32_t positions, char *why, size_t len) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    const uint32_t width = g->layer_end >= 20u ? (g->ctx + 7u) / 8u : 1u;
    const uint32_t cols = g->carry_mask_cols && g->carry_mask_cols < width ? g->carry_mask_cols : width;
    const uint32_t need = (positions + 7u) / 8u;
    if (!g->carry_cap || !g->carry.block_mask) {
        snprintf(why, len, "the graph at ctx %u carries no block mask", g->ctx);
        return false;
    }
    const uint64_t words = ds4_gpu_tensor_bytes(g->carry.block_mask) / sizeof(float) / g->carry_cap;
    const uint64_t used = ds41_carry_words(cols, DS4_V41_CARRY_MASK, g->compact_carry);
    if (cols < need || used > words) {
        snprintf(why, len, "the carried mask copies %u columns (%llu words a row) for %u positions, which need %u "
                 "columns, into rows of %llu words", cols, (unsigned long long)used, positions, need,
                 (unsigned long long)words);
        return false;
    }
    return true;
}

static bool ds41_slice_fill(ds4_session *helper, uint32_t k, uint32_t seed) {
    ds41_gpu_graph *g = &helper->ds41_graph;
    if (ds41_selection_source(k)) {
        const uint64_t n = (uint64_t)g->prefill_cap * DS4_N_INDEXER_TOP_K;
        int32_t *ids = malloc((size_t)n * sizeof(*ids));
        if (!ids) return false;
        for (uint64_t i = 0; i < n; i++) ids[i] = i % DS4_N_INDEXER_TOP_K ? -1 : 0;
        const bool ok = ds4_gpu_tensor_write(g->batch.selected_comp, 0, ids, n * sizeof(*ids)) != 0;
        free(ids);
        if (!ok) return false;
    }
    if (!ds41_kv_packed()) return true;
    const uint64_t packed = ds41_lower_window_row_bytes(), block = 33u;
    uint8_t row[1024];
    float *rows = malloc(128u * 512u * sizeof(float));
    if (!rows || packed > sizeof(row) || packed % block) {
        free(rows);
        return false;
    }
    bool ok = true;
    for (uint32_t il = 0; ok && il < k; il++) {
        for (uint32_t r = 0; r < 128u; r++) {
            for (uint64_t b = 0; b < packed; b += block) {
                row[b] = (uint8_t)(127u - 12u - ((seed + il + r) & 3u));
                for (uint64_t i = 1; i < block; i++) {
                    const uint32_t code = (uint32_t)((seed * 7u + il * 131u + r * 17u + b * 3u + i * 29u) % 127u);
                    row[b + i] = (uint8_t)((i == 1 ? 0x7eu : code) | ((i + r) & 1u ? 0x80u : 0u));
                }
            }
            ds4_kvpack_unpack_row(DS4_GPU_ACT_FP8_E8M0, row, 512u, rows + (uint64_t)r * 512u);
        }
        ok = ds4_gpu_tensor_write(helper->ds41_graph.window[il], 0, rows, 128u * 512u * sizeof(float)) != 0;
    }
    free(rows);
    return ok;
}

static uint64_t ds41_slice_carried_tail(uint32_t k, uint32_t rows) {
    return ds41_selection_source(k) ? ds41_selection_bytes(rows) : 0u;
}

static uint32_t ds41_slice_cut_tag(uint32_t k) {
    return (ds41_kv_owner(k - 1u) << 8) | (ds41_kv_owner(k) << 4) |
           (ds41_selection_source(k) ? 1u : 0u) |
           (ds41_engram_layer(k - 1u) ? 2u : 0u) |
           (ds41_engram_layer(k) ? 4u : 0u);
}

static int check_helped_checkpoint(ds4_engine *e, char *err, size_t len) {
    int rc = 1;
    const uint32_t first = 20u, last = ds4_model_normal_layer_count() - 1u;
    const int vocab = ds4_engine_vocab_size(e);
    int tokens[] = {17, 23, 31, 43, 53};
    const ds4_tokens old = {.v = tokens, .len = 2}, frontier = {.v = tokens, .len = 4},
                     longer = {.v = tokens, .len = 5};
    ds4_session *s = NULL, *helper = slice_helper(e, first);
    ds4_session_snapshot snap = {0};
    ds4_session_payload_file staged = {0};
    FILE *payload = tmpfile();
    float *hidden = malloc(2u * ds4_engine_hidden_f32_values(e) * sizeof(float));
    float *want = malloc((size_t)vocab * sizeof(float)), *got = malloc((size_t)vocab * sizeof(float));
    uint8_t *lower = NULL;
    REQUIRE(helper && payload && hidden && want && got && ds4_session_create(&s, e, SLICE_CTX) == 0);
    REQUIRE(ds4_session_sync(s, &frontier, err, len) == 0 && ds4_session_copy_logits(s, want, vocab) == vocab);
    ds4_session_invalidate(s);
    REQUIRE(ds4_session_sync(s, &old, err, len) == 0 && s->ds41_graph.valid);
    const uint64_t old_bytes = ds4_session_payload_bytes(s);
    const ds4_vision_span image = {.embedding.token_count = 1};
    ds4_session_set_test_images(s, &image, 1);
    REQUIRE(old_bytes > 0 && ds4_session_payload_bytes(s) > old_bytes);
    REQUIRE(ds4_session_eval_layer_slice(helper, tokens, 2, 0, 0, first - 1u, NULL, NULL, false, NULL,
                                         err, len) == 0);
    uint32_t piece;
    bool wide, suffix;
    ds4_session_helper_shape(s, 2, 2, &piece, &wide, &suffix);
    ds4_session_helper_shape_set(helper, 2, piece, wide, suffix);
    ds4_session_helper_shape_set(s, 2, piece, wide, suffix);
    ds4_session_helper_carry_mask(helper, 4);
    ds4_session_helper_carry_mask(s, 4);
    REQUIRE(ds4_session_eval_layer_slice(helper, tokens + 2, 2, 2, 0, first - 1u, NULL, hidden, false, NULL,
                                         err, len) == 0);
    const uint64_t bytes = ds4_session_helper_lower_bytes(helper, first, 2, 2);
    REQUIRE(bytes && bytes <= SIZE_MAX && (lower = malloc((size_t)bytes)));
    REQUIRE(ds4_session_helper_export_lower(helper, first, 2, 2, lower, err, len) == 0);
    REQUIRE(ds4_session_helper_import_lower(s, first, 2, 2, lower, err, len) == 0);
    REQUIRE(ds4_session_pos(s) == old.len && ds4_session_payload_bytes(s) == 0);
    ds4_session_set_test_images(s, NULL, 0);
    REQUIRE(ds4_session_eval_layer_slice(s, tokens + 2, 2, 2, first, last, hidden, NULL, false, NULL,
                                         err, len) == 0);
    REQUIRE(ds4_session_payload_bytes(s) == 0 && ds4_session_save_snapshot(s, &snap, err, len) != 0);
    REQUIRE(ds4_session_save_payload(s, payload, err, len) != 0);
    REQUIRE(ds4_session_layer_payload_bytes(s, 0, last) == 0 &&
            ds4_session_save_layer_payload(s, payload, 0, last, err, len) != 0);
    REQUIRE(ds4_session_stage_payload_within(s, &staged, UINT64_MAX, NULL, err, len) != 0);
    err[0] = '\0';
    REQUIRE(ds4_session_helper_pass_end(s, 2, 2, err, len) == 0);
    REQUIRE(ds4_session_pos(s) == frontier.len && ds4_session_copy_logits(s, got, vocab) == 0);
    REQUIRE(ds4_session_payload_bytes(s) > 0 && ds4_session_layer_payload_bytes(s, 0, last) > 0);
    REQUIRE(ds4_session_save_snapshot(s, &snap, err, len) == 0);
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, len) == 0 && ds4_session_copy_logits(s, got, vocab) == 0);
    REQUIRE(ds4_session_sync(s, &frontier, err, len) == 0 && ds4_session_sync_start(s) == 0);
    REQUIRE(ds4_session_copy_logits(s, got, vocab) == vocab && !memcmp(want, got, (size_t)vocab * sizeof(float)));
    REQUIRE(ds4_session_load_snapshot(s, &snap, err, len) == 0);
    REQUIRE(ds4_session_sync(s, &longer, err, len) == 0 && ds4_session_sync_start(s) == frontier.len);
    REQUIRE(ds4_session_copy_logits(s, got, vocab) == vocab);
    rc = 0;
done:
    ds4_session_snapshot_free(&snap);
    ds4_session_payload_file_free(&staged);
    if (payload) fclose(payload);
    ds4_session_free(helper);
    ds4_session_free(s);
    free(lower);
    free(hidden);
    free(want);
    free(got);
    return rc;
}

static int check_slice(const char *path) {
    ds4_engine *e = slice_engine(path);
    if (!e) {
        printf("FAIL V4.1 slice: %s could not be opened\n", path);
        return 1;
    }
    if (DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_DEEPSEEK41) {
        printf("FAIL V4.1 slice: %s is not a V4.1 model\n", path);
        ds4_engine_close(e);
        return 1;
    }
    char why[512] = "";
    if (!slice_images_helped(e, false, why, sizeof(why))) {
        printf("FAIL V4.1 Co-Prefill image routing: %s\n", why);
        ds4_engine_close(e);
        return 1;
    }
    printf("V4.1 Co-Prefill image routing: a text prompt reaches the helper, an image prompt runs with no helper: "
           "PASS\n");
    if (!slice_carried_dropped(e, why, sizeof(why))) {
        printf("FAIL V4.1 Co-Prefill carried rows: %s\n", why);
        ds4_engine_close(e);
        return 1;
    }
    printf("V4.1 Co-Prefill carried rows: a prefill that fails before its carried chunk and a graph reset leave "
           "none: PASS\n");
    if (check_helped_checkpoint(e, why, sizeof(why)) != 0) {
        printf("FAIL V4.1 Co-Prefill checkpoint logits: %s\n", why);
        ds4_engine_close(e);
        return 1;
    }
    puts("V4.1 Co-Prefill checkpoint logits: incomplete passes cannot save; complete passes replay or extend: PASS");
    static const slice_family f = {.name = "V4.1", .lists = ds41_slice_lists, .bound = ds41_slice_bound,
        .place = ds41_slice_place, .whole = ds41_slice_whole, .made = ds41_slice_made, .mask = ds41_slice_mask,
        .fill = ds41_slice_fill, .carried_tail = ds41_slice_carried_tail, .cut_tag = ds41_slice_cut_tag};
    const int rc = slice_family_run(&f, e, 2u, 20u);
    ds4_engine_close(e);
    return rc;
}

static uint64_t dfly2_test_align(uint64_t off, uint64_t a) {
    return (off + a - 1u) / a * a;
}

static ds4_tensor *dfly2_test_tensor(ds4_tensor *pool, size_t *used, uint32_t type,
                                     uint64_t d0, uint64_t d1, uint64_t d2, uint64_t abs_offset) {
    ds4_tensor *t = &pool[(*used)++];
    memset(t, 0, sizeof(*t));
    t->type = type;
    t->ndim = d2 ? 3u : d1 ? 2u : 1u;
    t->dim[0] = d0;
    t->dim[1] = d1;
    t->dim[2] = d2;
    t->abs_offset = abs_offset;
    return t;
}

static void dfly2_fill_q8_unit(uint8_t *dst, uint64_t rows, uint64_t cols, uint32_t salt) {
    const uint64_t blocks = cols / 32u;
    for (uint64_t r = 0; r < rows; r++) {
        uint8_t *row = dst + r * blocks * 34u;
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = row + b * 34u;
            const uint16_t d = 0x2400u;
            blk[0] = (uint8_t)(d & 0xffu);
            blk[1] = (uint8_t)(d >> 8);
            const uint32_t h = (uint32_t)((r * 131u + b * 17u + salt) & 31u);
            blk[2u + h] = (uint8_t)(int8_t)((((r + b + salt) & 1u) ? 3 : -3));
        }
    }
}

static int check_dfly2_draft(void) {
#if !defined(__APPLE__)
    return 0;
#else
    int rc = 1;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM, NH = DS4_N_HEAD, V = DS4_N_VOCAB;
    const uint64_t Q = DS4_N_LORA_Q, LO = (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O;
    const uint64_t G = (uint64_t)NH * D / DS4_N_OUT_GROUP, HC = DS4_N_HC, MIX = 24u;
    const uint64_t NX = 128u, FF = DS4_N_FF_EXP, SLOTS = DS41_DFLY_MAX_SLOTS;
    float *prev_h = NULL;
    int32_t *sel_ids = NULL;
    ds4_engine engine;
    ds4_session session;
    memset(&engine, 0, sizeof(engine));
    memset(&session, 0, sizeof(session));
    uint8_t *target_map = MAP_FAILED;
    uint8_t *draft_map = MAP_FAILED;
    const uint64_t embd_bytes = dfly2_test_align(V * E * 2u, page);
    const uint64_t out_bytes = dfly2_test_align(V * (E / 32u) * 34u, page);
    const uint64_t target_bytes = embd_bytes + out_bytes;
    uint64_t draft_bytes = 0;
    target_map = mmap(NULL, (size_t)target_bytes, PROT_READ | PROT_WRITE,
                      MAP_ANON | MAP_PRIVATE, -1, 0);
    REQUIRE(target_map != MAP_FAILED);
    const uint32_t hot_tokens[] = { 42u, 100u, 777u, 1234u, 5555u, 128799u };
    for (size_t i = 0; i < sizeof(hot_tokens) / sizeof(hot_tokens[0]); i++) {
        uint16_t *row = (uint16_t *)(target_map + (uint64_t)hot_tokens[i] * E * 2u);
        for (uint64_t c = 0; c < E; c++) {
            const float val = 0.05f * (float)(((i + 1u) * 7u + c) % 11u) - 0.25f;
            uint32_t bits;
            memcpy(&bits, &val, 4);
            row[c] = (uint16_t)(bits >> 16);
        }
        dfly2_fill_q8_unit(target_map + embd_bytes + (uint64_t)hot_tokens[i] * (E / 32u) * 34u,
                           1u, E, (uint32_t)(100u + i));
    }
    uint64_t off = 0;
    const uint64_t off_ones_e = off; off = dfly2_test_align(off + E * 4u, 64u);
    const uint64_t off_ones_q = off; off = dfly2_test_align(off + Q * 4u, 64u);
    const uint64_t off_ones_d = off; off = dfly2_test_align(off + D * 4u, 64u);
    const uint64_t off_hc_scale = off; off = dfly2_test_align(off + 3u * 4u, 64u);
    const uint64_t off_hc_base = off; off = dfly2_test_align(off + MIX * 4u, 64u);
    const uint64_t off_sinks = off; off = dfly2_test_align(off + NH * 4u, 64u);
    const uint64_t off_rel = off; off = dfly2_test_align(off + NH * SLOTS * 4u, 64u);
    const uint64_t off_rbias = off; off = dfly2_test_align(off + NX * 4u, 64u);
    const uint64_t off_router = off; off = dfly2_test_align(off + NX * E * 4u, 64u);
    const uint64_t off_hc_fn = off; off = dfly2_test_align(off + MIX * HC * E * 2u, 64u);
    const uint64_t off_q_a = off; off = dfly2_test_align(off + Q * (E / 32u) * 34u, 64u);
    const uint64_t off_q_b = off; off = dfly2_test_align(off + NH * D * (Q / 32u) * 34u, 64u);
    const uint64_t off_kv = off; off = dfly2_test_align(off + D * (E / 32u) * 34u, 64u);
    const uint64_t off_oa = off; off = dfly2_test_align(off + LO * (G / 32u) * 34u, 64u);
    const uint64_t off_ob = off; off = dfly2_test_align(off + E * (LO / 32u) * 34u, 64u);
    const uint64_t off_sh_g = off; off = dfly2_test_align(off + FF * (E / 32u) * 34u, 64u);
    const uint64_t off_sh_d = off; off = dfly2_test_align(off + E * (FF / 32u) * 34u, 64u);
    const uint64_t off_2e_e = off; off = dfly2_test_align(off + E * (2u * E / 32u) * 34u, 64u);
    const uint64_t off_e_e = off; off = dfly2_test_align(off + E * (E / 32u) * 34u, 64u);
    const uint64_t off_2e_q = off; off = dfly2_test_align(off + Q * (2u * E / 32u) * 34u, 64u);
    const uint64_t off_2e_d = off; off = dfly2_test_align(off + D * (2u * E / 32u) * 34u, 64u);
    const uint64_t off_2e_nh = off; off = dfly2_test_align(off + NH * (2u * E / 32u) * 34u, 64u);
    const uint64_t exp_bytes = NX * FF * (E / 32u) * 17u;
    const uint64_t off_exp = dfly2_test_align(off, page);
    draft_bytes = dfly2_test_align(off_exp + exp_bytes, page);
    draft_map = mmap(NULL, (size_t)draft_bytes, PROT_READ | PROT_WRITE,
                     MAP_ANON | MAP_PRIVATE, -1, 0);
    REQUIRE(draft_map != MAP_FAILED);
    float *fe = (float *)(draft_map + off_ones_e);
    float *fq = (float *)(draft_map + off_ones_q);
    float *fd = (float *)(draft_map + off_ones_d);
    for (uint64_t i = 0; i < E; i++) fe[i] = 1.0f;
    for (uint64_t i = 0; i < Q; i++) fq[i] = 1.0f;
    for (uint64_t i = 0; i < D; i++) fd[i] = 1.0f;
    float *hs = (float *)(draft_map + off_hc_scale);
    hs[0] = hs[1] = hs[2] = 0.01f;
    float *hb = (float *)(draft_map + off_hc_base);
    for (uint64_t i = 0; i < 4u; i++) { hb[i] = 0.25f; hb[4u + i] = 0.25f; hb[8u + i * 4u + i] = 1.0f; }
    float *rb = (float *)(draft_map + off_rbias);
    for (uint64_t i = 0; i < NX; i++) rb[i] = 0.01f * (float)(i % 7u);
    dfly2_fill_q8_unit(draft_map + off_q_a, Q, E, 1u);
    dfly2_fill_q8_unit(draft_map + off_q_b, NH * D, Q, 2u);
    dfly2_fill_q8_unit(draft_map + off_kv, D, E, 3u);
    dfly2_fill_q8_unit(draft_map + off_oa, LO, G, 4u);
    dfly2_fill_q8_unit(draft_map + off_ob, E, LO, 5u);
    dfly2_fill_q8_unit(draft_map + off_sh_g, FF, E, 6u);
    dfly2_fill_q8_unit(draft_map + off_sh_d, E, FF, 7u);
    dfly2_fill_q8_unit(draft_map + off_2e_e, E, 2u * E, 8u);
    dfly2_fill_q8_unit(draft_map + off_e_e, E, E, 9u);
    dfly2_fill_q8_unit(draft_map + off_2e_q, Q, 2u * E, 10u);
    dfly2_fill_q8_unit(draft_map + off_2e_d, D, 2u * E, 11u);
    dfly2_fill_q8_unit(draft_map + off_2e_nh, NH, 2u * E, 12u);

    REQUIRE(ds4_gpu_init());
    REQUIRE(ds4_gpu_set_model_map_range(target_map, target_bytes, 0, target_bytes, target_bytes));
    REQUIRE(ds4_gpu_set_model_map_range(draft_map, draft_bytes, 0, draft_bytes, draft_bytes));

    ds4_tensor pool[128];
    size_t used = 0;
    engine.backend = DS4_BACKEND_METAL;
    engine.model.map = target_map;
    engine.model.size = target_bytes;
    engine.mtp_model.map = draft_map;
    engine.mtp_model.size = draft_bytes;
    atomic_init(&engine.ds41_draft_q4_ready, false);
    atomic_init(&engine.ds41_draft_head_ready, false);
    atomic_init(&engine.ds41_dfly_ac_q4_ready, false);
    engine.weights.token_embd = dfly2_test_tensor(pool, &used, DS4_TENSOR_BF16, E, V, 0, 0);
    engine.weights.output = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, V, 0, embd_bytes);

    ds41_dfly_weights *dw = &engine.ds41_dfly;
    dw->ready = true;
    dw->n_block = DS41_DFLY_LAYERS;
    dw->block_size = 6u;
    dw->n_expert = (uint32_t)NX;
    dw->n_expert_used = 3u;
    dw->mask_token = 128799u;
    dw->topk = DS4_N_INDEXER_TOP_K;
    dw->max_slots = DS41_DFLY_MAX_SLOTS;
    dw->target_layers[0] = 28u; dw->target_layers[1] = 32u; dw->target_layers[2] = 36u;
    dw->expert_scale = 1.5f;
    dw->clamp = 10.0f;
    for (uint32_t b = 0; b < DS41_DFLY_LAYERS; b++) {
        ds4_layer_weights *l = &dw->block[b];
        l->hc_attn_fn = dfly2_test_tensor(pool, &used, DS4_TENSOR_F16, HC * E, MIX, 0, off_hc_fn);
        l->hc_attn_scale = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, 3, 0, 0, off_hc_scale);
        l->hc_attn_base = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, MIX, 0, 0, off_hc_base);
        l->attn_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
        l->attn_q_a = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, Q, 0, off_q_a);
        l->attn_q_a_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, Q, 0, 0, off_ones_q);
        l->attn_q_b = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, Q, NH * D, 0, off_q_b);
        l->attn_kv = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, D, 0, off_kv);
        l->attn_kv_a_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, D, 0, 0, off_ones_d);
        l->attn_sinks = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, NH, 0, 0, off_sinks);
        l->attn_output_a = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, G, LO, 0, off_oa);
        l->attn_output_b = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, LO, E, 0, off_ob);
        l->hc_ffn_fn = dfly2_test_tensor(pool, &used, DS4_TENSOR_F16, HC * E, MIX, 0, off_hc_fn);
        l->hc_ffn_scale = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, 3, 0, 0, off_hc_scale);
        l->hc_ffn_base = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, MIX, 0, 0, off_hc_base);
        l->ffn_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
        l->ffn_gate_inp = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, NX, 0, off_router);
        l->ffn_exp_probs_b = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, NX, 0, 0, off_rbias);
        l->ffn_gate_exps = dfly2_test_tensor(pool, &used, DS4_TENSOR_MXFP4, E, FF, NX, off_exp);
        l->ffn_up_exps = dfly2_test_tensor(pool, &used, DS4_TENSOR_MXFP4, E, FF, NX, off_exp);
        l->ffn_down_exps = dfly2_test_tensor(pool, &used, DS4_TENSOR_MXFP4, FF, E, NX, off_exp);
        l->ffn_gate_shexp = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, FF, 0, off_sh_g);
        l->ffn_up_shexp = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, FF, 0, off_sh_g);
        l->ffn_down_shexp = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, FF, E, 0, off_sh_d);
    }
    dw->output_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
    dw->fuse_enorm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
    dw->fuse_hnorm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
    dw->fuse_eh_proj = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, E, 0, off_2e_e);
    dw->fix_hnorm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
    dw->fix_enorm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, E, 0, 0, off_ones_e);
    dw->fix_gate = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, E, 0, off_2e_e);
    dw->fix_up = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, E, 0, off_2e_e);
    dw->fix_down = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, E, E, 0, off_e_e);
    dw->ac_q_in = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, Q, 0, off_2e_q);
    dw->ac_q_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, Q, 0, 0, off_ones_q);
    dw->ac_q_b = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, Q, NH * D, 0, off_q_b);
    dw->ac_sinks = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, NH, 0, 0, off_sinks);
    dw->ac_out_a = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, G, LO, 0, off_oa);
    dw->ac_out_b = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, LO, E, 0, off_ob);
    dw->ac_kv_in = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, D, 0, off_2e_d);
    dw->ac_kv_norm = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, D, 0, 0, off_ones_d);
    dw->ac_block_sink = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, NH, 0, 0, off_sinks);
    dw->ac_block_rel_bias = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, SLOTS, NH, 0, off_rel);
    dw->ac_block_gate = dfly2_test_tensor(pool, &used, DS4_TENSOR_Q8_0, 2u * E, NH, 0, off_2e_nh);
    dw->ac_block_gate_bias = dfly2_test_tensor(pool, &used, DS4_TENSOR_F32, SLOTS, NH, 0, off_rel);

    session.engine = &engine;
    ds41_gpu_graph *g = &session.ds41_graph;
    g->ctx = 1024u;
    g->layer_start = 0u;
    g->layer_end = DS4_N_LAYER - 1u;
    g->prefill_cap = 8u;
    g->tp_world = 1u;
    g->tp_heads = DS4_N_HEAD;
    g->prefill_tokens = ds4_gpu_tensor_alloc(g->prefill_cap * sizeof(int32_t));
    REQUIRE(g->prefill_tokens);
    g->rows_view = calloc(g->prefill_cap, sizeof(*g->rows_view));
    REQUIRE(g->rows_view);
#define DFLY2_T_BATCH(name, width) \
    REQUIRE((g->batch.name = ds4_gpu_tensor_alloc((uint64_t)g->prefill_cap * (width) * sizeof(float))) != NULL); \
    for (uint32_t i = 0; i < g->prefill_cap; i++) \
        REQUIRE((g->rows_view[i].name = ds4_gpu_tensor_view(g->batch.name, \
            (uint64_t)i * (width) * sizeof(float), (uint64_t)(width) * sizeof(float))) != NULL);
    DS41_PREFILL_ROWS(DFLY2_T_BATCH)
#undef DFLY2_T_BATCH
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
        g->window[dw->target_layers[k]] = ds4_gpu_tensor_alloc(128u * D * sizeof(float));
        REQUIRE(g->window[dw->target_layers[k]]);
    }
    const uint64_t comp_row = ds41_comp_format() == DS4_GPU_COMP_KV_FP4_E4M3 ? 320u : D * sizeof(float);
    g->compressed[3] = ds4_gpu_tensor_alloc(g->ctx * comp_row);
    REQUIRE(g->compressed[3]);
    g->dfly = ds41_dfly_alloc(dw, &engine.mtp_model);
    REQUIRE(g->dfly && ds41_dfly_prepare_rows(g));
    ds41_dfly_state *df = g->dfly;
    prev_h = malloc((size_t)DS4_N_EMBD * sizeof(float));
    sel_ids = malloc((size_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t));
    REQUIRE(prev_h && sel_ids);
    for (uint32_t i = 0; i < DS4_N_EMBD; i++) prev_h[i] = 0.1f * (float)((i % 9u) - 4);
    REQUIRE(ds4_gpu_tensor_write(df->prev_hidden, 0, prev_h, (uint64_t)DS4_N_EMBD * sizeof(float)));
    for (uint32_t i = 0; i < DS4_N_INDEXER_TOP_K; i++) sel_ids[i] = (int32_t)i;
    const uint32_t positions[] = { 10u, 200u, 600u };
    int first_drafts[8] = {0};
    ds4_gpu_tensor *q4_ptr = NULL;
    REQUIRE(setenv("DS4_V41_DFLY_CONF", "0", 1) == 0);
    REQUIRE(setenv("DS4_V41_DFLY_AC_Q4", "0", 1) == 0);
    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        const uint32_t P = positions[pi];
        const uint32_t top = P < DS4_N_INDEXER_TOP_K ? P : DS4_N_INDEXER_TOP_K;
        df->hid_pos0 = P - 1u;
        df->hid_rows = 1u;
        for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
            REQUIRE(ds4_gpu_tensor_write(df->sel[k], 0, sel_ids, (uint64_t)top * sizeof(int32_t)));
            df->sel_pos0[k] = P - 1u;
            df->sel_rows[k] = 1u;
            df->sel_top[k] = top;
        }
        for (uint32_t max = 1u; max <= 5u; max++) {
            int drafts[8] = {0};
            const uint32_t got = ds41_dfly_draft(&session, 42, P, drafts, max, false);
            REQUIRE(got == max);
            for (uint32_t i = 0; i < got; i++) REQUIRE(drafts[i] >= 0 && (uint32_t)drafts[i] < DS4_N_VOCAB);
            if (pi == 1 && max == 5u) {
                memcpy(first_drafts, drafts, sizeof(first_drafts));
                q4_ptr = engine.ds41_draft_q4;
                REQUIRE(q4_ptr != NULL && atomic_load(&engine.ds41_draft_q4_ready));
            }
        }
    }
    df->hid_pos0 = 199u; df->hid_rows = 1u;
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
        df->sel_pos0[k] = 199u; df->sel_rows[k] = 1u; df->sel_top[k] = 200u;
    }
    for (int rep = 0; rep < 8; rep++) {
        int drafts[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts, 5u, false) == 5u);
        REQUIRE(engine.ds41_draft_q4 == q4_ptr);
        REQUIRE(memcmp(drafts, first_drafts, 5u * sizeof(int)) == 0);
    }
    REQUIRE(setenv("DS4_V41_DFLY_FUSE", "0", 1) == 0);
    {
        int drafts[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts, 5u, false) == 5u);
        REQUIRE(memcmp(drafts, first_drafts, 5u * sizeof(int)) == 0);
    }
    REQUIRE(unsetenv("DS4_V41_DFLY_FUSE") == 0);
    g->tp_world = 2u;
    {
        int drafts[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts, 5u, false) == 5u);
        REQUIRE(engine.ds41_draft_q4 == q4_ptr);
        REQUIRE(memcmp(drafts, first_drafts, 5u * sizeof(int)) == 0);
    }
    g->tp_world = 1u;
    REQUIRE(setenv("DS4_V41_DRAFT_HEAD_Q4", "0", 1) == 0);
    {
        int drafts[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts, 5u, false) == 5u);
    }
    REQUIRE(setenv("DS4_V41_DRAFT_HEAD_Q4", "2", 1) == 0);
    {
        int drafts[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts, 5u, false) == 5u);
        REQUIRE(engine.ds41_draft_head.rows != NULL && atomic_load(&engine.ds41_draft_head_ready));
        for (uint32_t i = 0; i < 5u; i++) REQUIRE(drafts[i] >= 0 && drafts[i] < 65536);
    }
    REQUIRE(unsetenv("DS4_V41_DRAFT_HEAD_Q4") == 0);
    REQUIRE(setenv("DS4_V41_DFLY_AC_Q4", "1", 1) == 0);
    {
        int drafts_f[8] = {0}, drafts_u[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts_f, 5u, false) == 5u);
        ds4_gpu_tensor *ac0 = engine.ds41_dfly_ac_q4[0];
        ds4_gpu_tensor *ac7 = engine.ds41_dfly_ac_q4[7];
        REQUIRE(ac0 != NULL && ac7 != NULL && atomic_load(&engine.ds41_dfly_ac_q4_ready));
        REQUIRE(setenv("DS4_V41_DFLY_FUSE", "0", 1) == 0);
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, drafts_u, 5u, false) == 5u);
        REQUIRE(unsetenv("DS4_V41_DFLY_FUSE") == 0);
        REQUIRE(engine.ds41_dfly_ac_q4[0] == ac0 && engine.ds41_dfly_ac_q4[7] == ac7);
        REQUIRE(memcmp(drafts_f, drafts_u, 5u * sizeof(int)) == 0);
    }
    REQUIRE(unsetenv("DS4_V41_DFLY_AC_Q4") == 0);
    REQUIRE(setenv("DS4_V41_DFLY_CONF", "1e-30", 1) == 0);
    REQUIRE(setenv("DS4_V41_DFLY_GPU_STOP", "0", 1) == 0);
    {
        int d0[8] = {0}, d1[8] = {0};
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, d0, 5u, false) == 5u);
        REQUIRE(setenv("DS4_V41_DFLY_GPU_STOP", "1", 1) == 0);
        REQUIRE(ds41_dfly_draft(&session, 42, 200u, d1, 5u, false) == 5u);
        REQUIRE(memcmp(d0, d1, 5u * sizeof(int)) == 0);
    }
    REQUIRE(setenv("DS4_V41_DFLY_CONF", "0.5", 1) == 0);
    {
        int drafts0[8] = {0}, drafts1[8] = {0};
        REQUIRE(setenv("DS4_V41_DFLY_GPU_STOP", "0", 1) == 0);
        const uint32_t p0 = ds41_dfly_draft(&session, 42, 200u, drafts0, 5u, false);
        REQUIRE(setenv("DS4_V41_DFLY_GPU_STOP", "1", 1) == 0);
        const uint32_t p1 = ds41_dfly_draft(&session, 42, 200u, drafts1, 5u, false);
        REQUIRE(p0 < 5u && p1 == p0 && (p0 == 0u || memcmp(drafts0, drafts1, (size_t)p0 * sizeof(int)) == 0));
    }
    REQUIRE(unsetenv("DS4_V41_DFLY_GPU_STOP") == 0);
    REQUIRE(unsetenv("DS4_V41_DFLY_CONF") == 0);
    fprintf(stderr, "V4.1 DFly2 end-to-end draft (P=10/200/600, max=1..5, fused/unfused, Q4 head/subhead/AC-Q4, conf prune): PASS\n");
    rc = 0;
done:
    free(prev_h);
    free(sel_ids);
    ds4_gpu_tensor_free(engine.ds41_draft_q4);
    ds4_draft_head_free(&engine.ds41_draft_head);
    for (size_t i = 0; i < sizeof(engine.ds41_dfly_ac_q4) / sizeof(engine.ds41_dfly_ac_q4[0]); i++)
        ds4_gpu_tensor_free(engine.ds41_dfly_ac_q4[i]);
    ds41_graph_free(&session.ds41_graph);
    ds4_gpu_cleanup();
    if (draft_map != MAP_FAILED) munmap(draft_map, (size_t)draft_bytes);
    if (target_map != MAP_FAILED) munmap(target_map, (size_t)target_bytes);
    return rc;
#endif
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static void engram_u32(FILE *f, uint32_t v) { assert(fwrite(&v, 4, 1, f) == 1); }
static void engram_u64(FILE *f, uint64_t v) { assert(fwrite(&v, 8, 1, f) == 1); }
static void engram_str(FILE *f, const char *s) {
    engram_u64(f, strlen(s));
    assert(fwrite(s, strlen(s), 1, f) == 1);
}

static int check_engram_batch_overlap_tables(void) {
    char p1[256] = {0}, p2[256] = {0};
    int fd1 = -1, fd2 = -1, rc = 1;
    enum { T0_ROWS = 16, T1_ROWS = 24, COLS = DS4_ENGRAM_COLS, DIM = DS4_ENGRAM_DIM, ROW_B = DS4_ENGRAM_ROW_BYTES };
    const uint64_t t0_off = 4096u, t1_off = t0_off + (uint64_t)T0_ROWS * ROW_B;
    const uint64_t fbytes = t1_off + (uint64_t)T1_ROWS * ROW_B;
    uint8_t *buf = calloc(1, (size_t)fbytes);
    ds41_gpu_graph g0 = {0}, g1 = {0};
    g0.table[0].fd = g0.table[1].fd = g1.table[0].fd = g1.table[1].fd = -1;
    ds4_engram_reader *reader = NULL;
    float *got0 = NULL, *got1 = NULL, *want0 = NULL, *want1 = NULL;
    REQUIRE(buf);
    for (uint32_t r = 0; r < T0_ROWS + T1_ROWS; r++) {
        uint8_t *dst = buf + t0_off + (uint64_t)r * ROW_B;
        for (uint32_t j = 0; j < DIM; j++) dst[j] = (uint8_t)((r * 13u + j * 5u) & 0x7eu);
        for (uint32_t b = 0; b < DIM / 32u; b++) dst[DIM + b] = (uint8_t)(124u + ((r + b) & 3u));
    }
    const char *tmp = getenv("TMPDIR");
    const char *dir = tmp && tmp[0] ? tmp : "/tmp";
    snprintf(p1, sizeof(p1), "%s/ds4-v41-engram-ov1-XXXXXX", dir);
    snprintf(p2, sizeof(p2), "%s/ds4-v41-engram-ov2-XXXXXX", dir);
    fd1 = mkstemp(p1);
    fd2 = mkstemp(p2);
    REQUIRE(fd1 >= 0 && fd2 >= 0);
    REQUIRE(pwrite(fd1, buf, (size_t)fbytes, 0) == (ssize_t)fbytes);
    REQUIRE(pwrite(fd2, buf, (size_t)fbytes, 0) == (ssize_t)fbytes);
    close(fd1); fd1 = -1;
    close(fd2); fd2 = -1;

    REQUIRE(ds4_engram_table_open(&g0.table[0], p1, t0_off, T0_ROWS));
    REQUIRE(ds4_engram_table_open(&g0.table[1], p1, t1_off, T1_ROWS));
    REQUIRE(ds4_engram_table_open(&g1.table[0], p1, t0_off, T0_ROWS));
    REQUIRE(ds4_engram_table_open(&g1.table[1], p1, t1_off, T1_ROWS));
    REQUIRE(g0.table[0].fd != g1.table[0].fd && g0.table[1].fd != g1.table[1].fd);

    ds41_gpu_graph *pair[2] = {&g0, &g1};
    bool same_gpu[2] = {false, false}, same_cpu[2] = {false, false};
    unsetenv("DS4_V41_ENGRAM_BATCH_OVERLAP");
    ds41_engram_batch_tables_match(pair, 2, same_gpu, same_cpu);
    REQUIRE(same_gpu[0] && same_gpu[1] && same_cpu[0] && same_cpu[1]);

    setenv("DS4_V41_ENGRAM_BATCH_OVERLAP", "0", 1);
    ds41_engram_batch_tables_match(pair, 2, same_gpu, same_cpu);
    REQUIRE(same_gpu[0] && same_gpu[1] && !same_cpu[0] && !same_cpu[1]);
    ds41_gpu_graph *self_pair[2] = {&g0, &g0};
    ds41_engram_batch_tables_match(self_pair, 2, same_gpu, same_cpu);
    REQUIRE(same_gpu[0] && same_gpu[1] && same_cpu[0] && same_cpu[1]);
    unsetenv("DS4_V41_ENGRAM_BATCH_OVERLAP");

    ds4_engram_table_close(&g1.table[1]);
    REQUIRE(ds4_engram_table_open(&g1.table[1], p2, t1_off, T1_ROWS));
    ds41_engram_batch_tables_match(pair, 2, same_gpu, same_cpu);
    REQUIRE(same_gpu[0] && !same_gpu[1] && same_cpu[0] && !same_cpu[1]);

    ds4_engram_table_close(&g1.table[1]);
    REQUIRE(ds4_engram_table_open(&g1.table[1], p1, t1_off, T1_ROWS));
    reader = ds4_engram_reader_create();
    const size_t row_floats = (size_t)COLS * DIM;
    got0 = calloc(2u * row_floats, sizeof(float));
    got1 = calloc(2u * row_floats, sizeof(float));
    want0 = calloc(2u * row_floats, sizeof(float));
    want1 = calloc(2u * row_floats, sizeof(float));
    REQUIRE(reader && got0 && got1 && want0 && want1);
    uint32_t ids0[2 * COLS], ids1[2 * COLS];
    for (uint32_t i = 0; i < 2u * COLS; i++) {
        ids0[i] = (i * 5u + 1u) % T0_ROWS;
        ids1[i] = (i * 7u + 3u) % T1_ROWS;
    }
    const bool owned[2] = {true, true};
    const uint32_t *const idp[2] = {ids0, ids1};
    float *const outp[2] = {got0, got1};
    REQUIRE(ds4_engram_reader_start(reader, g0.table, owned, idp, 2u, outp));
    REQUIRE(ds4_engram_reader_wait(reader, 0u));
    REQUIRE(ds4_engram_reader_wait(reader, 1u));
    REQUIRE(ds4_engram_reader_join(reader));
    REQUIRE(ds4_engram_read_batch(&g0.table[0], ids0, 1u, COLS, want0));
    REQUIRE(ds4_engram_read_batch(&g1.table[0], ids0 + COLS, 1u, COLS, want0 + row_floats));
    REQUIRE(ds4_engram_read_batch(&g0.table[1], ids1, 1u, COLS, want1));
    REQUIRE(ds4_engram_read_batch(&g1.table[1], ids1 + COLS, 1u, COLS, want1 + row_floats));
    REQUIRE(!memcmp(got0, want0, 2u * row_floats * sizeof(float)));
    REQUIRE(!memcmp(got1, want1, 2u * row_floats * sizeof(float)));

    ds4_engram_table_close(&g0.table[0]);
    ds4_engram_table_close(&g1.table[0]);
    ds4_disk_rows_client *fake_remote = (ds4_disk_rows_client *)(uintptr_t)0x1234u;
    REQUIRE(ds4_engram_table_open_remote(&g0.table[0], fake_remote, 0u, T0_ROWS));
    REQUIRE(ds4_engram_table_open_remote(&g1.table[0], fake_remote, 0u, T0_ROWS));
    ds41_engram_batch_tables_match(pair, 2, same_gpu, same_cpu);
    REQUIRE(!same_gpu[0] && same_gpu[1] && same_cpu[0] && same_cpu[1]);

    puts("V4.1 multi-session CPU Engram batch overlap table identity and async parity: PASS");
    rc = 0;
done:
    unsetenv("DS4_V41_ENGRAM_BATCH_OVERLAP");
    ds4_engram_reader_free(reader);
    ds4_engram_table_close(&g0.table[0]);
    ds4_engram_table_close(&g0.table[1]);
    ds4_engram_table_close(&g1.table[0]);
    ds4_engram_table_close(&g1.table[1]);
    if (fd1 >= 0) close(fd1);
    if (fd2 >= 0) close(fd2);
    if (p1[0]) unlink(p1);
    if (p2[0]) unlink(p2);
    free(buf); free(got0); free(got1); free(want0); free(want1);
    return rc;
}

static int check_engram_gpu_residency(void) {
    enum { T0_ROWS = 64, T1_ROWS = 48, ROW_B = DS4_ENGRAM_ROW_BYTES, COLS = DS4_ENGRAM_COLS, DIM = DS4_ENGRAM_DIM };
    int rc = 1;
    const uint64_t page = (uint64_t)getpagesize();
    char path[256] = {0};
    ds4_model model = {.fd = -1};
    ds41_gpu_graph g = {.table = {{.fd = -1}, {.fd = -1}}};
    ds4_gpu_tensor *out0 = NULL, *out1 = NULL;
    float *host_want = NULL, *gpu_got = NULL;
    uint8_t *t0_raw = NULL, *t1_raw = NULL;
    uint64_t t0_abs = 0, t1_abs = 0;

    {
        const uint64_t gib = UINT64_C(1073741824);
        const uint64_t t94 = (uint64_t)(94.4 * (double)gib);
        const uint64_t both[2] = {t94, t94};
        uint64_t budget = 0;
        REQUIRE(ds41_engram_gpu_admit_tables(both, 167u * gib, 400u * gib, &budget) == 3u);
        REQUIRE(budget == 2u * t94);
        REQUIRE(ds41_engram_gpu_admit_tables(both, 265u * gib, 400u * gib, &budget) == 1u);
        REQUIRE(budget == t94);
        REQUIRE(ds41_engram_gpu_admit_tables(both, 167u * gib, 220u * gib, &budget) == 0u);
        REQUIRE(budget == 0u);
        REQUIRE(ds41_engram_gpu_admit_tables(both, 91u * gib, 220u * gib, &budget) == 1u);
        REQUIRE(budget == t94);
        const uint64_t t1_only[2] = {0u, t94};
        REQUIRE(ds41_engram_gpu_admit_tables(t1_only, 105u * gib, 220u * gib, &budget) == 2u);
        REQUIRE(budget == t94);
        const uint64_t exact[2] = {100u, 200u};
        REQUIRE(ds41_engram_gpu_admit_tables(exact, 50u, 150u, &budget) == 1u && budget == 100u);
        REQUIRE(ds41_engram_gpu_admit_tables(exact, 50u, 149u, &budget) == 0u && budget == 0u);
        REQUIRE(ds41_engram_gpu_admit_tables(exact, 50u, 350u, &budget) == 3u && budget == 300u);
        REQUIRE(ds41_engram_gpu_admit_tables(exact, 50u, 349u, &budget) == 1u && budget == 100u);
        REQUIRE(ds41_engram_gpu_admit_tables(exact, 50u, 0u, &budget) == 0u && budget == 0u);
        REQUIRE(ds41_engram_gpu_admit_tables(exact, UINT64_MAX - 10u, UINT64_MAX, &budget) == 0u && budget == 0u);
        REQUIRE(ds41_engram_gpu_admit_tables_ordered(both, 89u * gib, 232u * gib, 0u, &budget) == 1u && budget == t94);
        REQUIRE(ds41_engram_gpu_admit_tables_ordered(both, 89u * gib, 232u * gib, 1u, &budget) == 2u && budget == t94);
        REQUIRE(ds41_engram_gpu_admit_tables_ordered(both, 167u * gib, 400u * gib, 1u, &budget) == 3u && budget == 2u * t94);
        const uint64_t ws243 = 243u * gib;
        const uint64_t cap_dist = ds41_engram_gpu_residency_cap(232u * gib, ws243, 1);
        const uint64_t cap_solo = ds41_engram_gpu_residency_cap(232u * gib, ws243, 0);
        REQUIRE(cap_dist == (ws243 / 5u) * 4u - 1u);
        REQUIRE(cap_solo == (ws243 / 25u) * 21u - 1u);
        REQUIRE(ds41_engram_gpu_residency_cap(150u * gib, ws243, 1) == 150u * gib);
        REQUIRE(ds41_engram_gpu_residency_cap(232u * gib, 0u, 1) == 232u * gib);
        REQUIRE(ds41_engram_gpu_admit_tables_ordered(both, 121u * gib, cap_dist, 0u, &budget) == 0u && budget == 0u);
        REQUIRE(ds41_engram_gpu_admit_tables_ordered(both, 88u * gib, cap_dist, 0u, &budget) == 1u && budget == t94);
    }

    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof(path), "%s/ds4-v41-engram-res-XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
    int fd = mkstemp(path);
    REQUIRE(fd >= 0);
    close(fd);

    t0_raw = malloc((size_t)T0_ROWS * ROW_B);
    t1_raw = malloc((size_t)T1_ROWS * ROW_B);
    REQUIRE(t0_raw && t1_raw);
    uint64_t rng = UINT64_C(0xbb67ae8584caa73b);
    for (uint32_t r = 0; r < T0_ROWS; r++) {
        uint8_t *row = t0_raw + (size_t)r * ROW_B;
        for (uint32_t b = 0; b < 8u; b++) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; row[DIM + b] = (uint8_t)(80u + rng % 90u); }
        for (uint32_t j = 0; j < DIM; j++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            uint8_t c = (uint8_t)(rng & 0xffu);
            if ((c & 0x7fu) == 0x7fu) c ^= 1u;
            row[j] = c;
        }
    }
    for (uint32_t r = 0; r < T1_ROWS; r++) {
        uint8_t *row = t1_raw + (size_t)r * ROW_B;
        for (uint32_t b = 0; b < 8u; b++) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; row[DIM + b] = (uint8_t)(40u + rng % 150u); }
        for (uint32_t j = 0; j < DIM; j++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            uint8_t c = (uint8_t)(rng & 0xffu);
            if ((c & 0x7fu) == 0x7fu) c ^= 1u;
            row[j] = c;
        }
    }

    {
        FILE *f = fopen(path, "wb");
        REQUIRE(f);
        REQUIRE(fwrite("GGUF", 4, 1, f) == 1);
        engram_u32(f, 3);
        engram_u64(f, 3);
        engram_u64(f, 2);
        engram_str(f, "general.architecture"); engram_u32(f, 8); engram_str(f, "deepseek41");
        engram_str(f, "deepseek41.engram.encoding"); engram_u32(f, 8); engram_str(f, "e4m3_e8m0_32_row264");
        engram_str(f, "token_embd.weight"); engram_u32(f, 2); engram_u64(f, 16); engram_u64(f, 1); engram_u32(f, 0); engram_u64(f, 0);
        engram_str(f, "blk.1.engram_embd.weight"); engram_u32(f, 2); engram_u64(f, ROW_B); engram_u64(f, T0_ROWS); engram_u32(f, 24);
        const long t0_off_pos = ftell(f);
        engram_u64(f, 0);
        engram_str(f, "blk.14.engram_embd.weight"); engram_u32(f, 2); engram_u64(f, ROW_B); engram_u64(f, T1_ROWS); engram_u32(f, 24);
        const long t1_off_pos = ftell(f);
        engram_u64(f, 0);
        const uint64_t data_pos = ((uint64_t)ftell(f) + 31u) & ~UINT64_C(31);
        t0_abs = page + 96u;
        t1_abs = ((t0_abs + (uint64_t)T0_ROWS * ROW_B + page - 1u) & ~(page - 1u)) + 160u;
        REQUIRE(t0_abs >= data_pos + 64u);
        REQUIRE(fseek(f, t0_off_pos, SEEK_SET) == 0);
        engram_u64(f, t0_abs - data_pos);
        REQUIRE(fseek(f, t1_off_pos, SEEK_SET) == 0);
        engram_u64(f, t1_abs - data_pos);
        REQUIRE(fseek(f, (long)data_pos, SEEK_SET) == 0);
        const float one = 1.0f;
        for (int i = 0; i < 16; i++) REQUIRE(fwrite(&one, 4, 1, f) == 1);
        REQUIRE(fseek(f, (long)t0_abs, SEEK_SET) == 0);
        REQUIRE(fwrite(t0_raw, 1, (size_t)T0_ROWS * ROW_B, f) == (size_t)T0_ROWS * ROW_B);
        REQUIRE(fseek(f, (long)t1_abs, SEEK_SET) == 0);
        REQUIRE(fwrite(t1_raw, 1, (size_t)T1_ROWS * ROW_B, f) == (size_t)T1_ROWS * ROW_B);
        REQUIRE(fclose(f) == 0);
    }

    ds41_engram_gpu_reset();
    unsetenv("DS4_V41_ENGRAM_GPU");
    g_ds41_engram_gpu_switch = -1;
    model_open(&model, path, false, false);
    REQUIRE(model.size == t0_abs);
    REQUIRE(ds4_engram_table_open(&g.table[0], path, t0_abs, T0_ROWS));
    REQUIRE(ds4_engram_table_open(&g.table[1], path, t1_abs, T1_ROWS));
    g.layer_start = 0u;
    g.layer_end = 39u;

    ds4_gpu_model_residency_skip(0);
    ds4_gpu_set_memory_ceiling(0);
    REQUIRE(ds4_gpu_init());
    REQUIRE(ds4_gpu_set_model_map_range(model.map, model.size, model.tensor_data_pos,
                                        model.size - model.tensor_data_pos, model.max_tensor_bytes));

    const uint64_t m0 = ds41_engram_map_bytes(t0_abs, T0_ROWS);
    const uint64_t m1 = ds41_engram_map_bytes(t1_abs, T1_ROWS);
    REQUIRE(m0 > 0u && m1 > 0u && (m0 % page) == 0u && (m1 % page) == 0u);

    ds4_engine eng;
    memset(&eng, 0, sizeof(eng));
    eng.backend = DS4_BACKEND_METAL;
    eng.model = model;
    eng.startup_model_span_bytes = model.size - model.tensor_data_pos;
    eng.launch_session_bytes = page * 16u;
    eng.weights.bound_layer_start = 0u;
    eng.weights.bound_layer_end = 39u;

    if (ds4_gpu_model_residency_planned()) {
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == m0 + m1);
        eng.weights.bound_layer_end = 13u;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == m0);
        eng.weights.bound_layer_start = 14u;
        eng.weights.bound_layer_end = 39u;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == m1);
        eng.weights.bound_layer_start = 0u;
        eng.gpu_table_refused = true;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        eng.gpu_table_refused = false;
        eng.ssd_streaming = true;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        eng.ssd_streaming = false;
        eng.backend = DS4_BACKEND_CPU;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        eng.backend = DS4_BACKEND_METAL;
        setenv("DS4_V41_ENGRAM_GPU", "0", 1);
        g_ds41_engram_gpu_switch = -1;
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        unsetenv("DS4_V41_ENGRAM_GPU");
        g_ds41_engram_gpu_switch = -1;
        setenv("DS4_DISK_TABLE_CACHE", "touched", 1);
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        setenv("DS4_DISK_TABLE_CACHE", "0", 1);
        REQUIRE(ds41_family_gpu_table_bytes(&eng) == 0u);
        unsetenv("DS4_DISK_TABLE_CACHE");

        REQUIRE(!ds41_engram_gpu_ready_for(&model, &g.table[0], 0u));
        REQUIRE(!ds41_engram_gpu_ready_for(&model, &g.table[1], 1u));
        REQUIRE(ds41_engram_gpu_for(&model, &g.table[0], 0u, 0u, false) == NULL);
        REQUIRE(ds41_engram_gpu_for(&model, &g.table[1], 1u, 0u, false) == NULL);

        ds41_engram_gpu_prepare_model(&eng);
        REQUIRE(ds41_engram_gpu_ready_for(&model, &g.table[0], 0u));
        REQUIRE(ds41_engram_gpu_ready_for(&model, &g.table[1], 1u));
        const uint8_t *rmap0 = ds41_engram_resident_map(&model, 0u, t0_abs, T0_ROWS);
        const uint8_t *rmap1 = ds41_engram_resident_map(&model, 1u, t1_abs, T1_ROWS);
        REQUIRE(rmap0 != NULL && rmap1 != NULL);
        ds4_engram_table mapped0 = {.fd = -1};
        REQUIRE(ds4_engram_table_open_mapped(&mapped0, path, t0_abs, T0_ROWS, rmap0, "test v41 mapped"));
        REQUIRE(mapped0.map == rmap0);
        uint32_t check_ids[COLS];
        for (uint32_t i = 0; i < COLS; i++) check_ids[i] = (i * 5u) % T0_ROWS;
        float map_out[COLS * DIM], fd_out[COLS * DIM];
        REQUIRE(ds4_engram_read_batch(&mapped0, check_ids, 1u, COLS, map_out));
        REQUIRE(ds4_engram_read_batch(&g.table[0], check_ids, 1u, COLS, fd_out));
        REQUIRE(!memcmp(map_out, fd_out, sizeof(map_out)));
        ds4_engram_table_close(&mapped0);
        ds4_disk_rows_server srv = {0};
        REQUIRE(ds41_family_disk_tables(&eng, &srv));
        REQUIRE(srv.count == 2u && srv.map[0] == rmap0 && srv.map[1] == rmap1);
        ds4_gpu_cleanup();
        ds41_engram_gpu_reset();
        REQUIRE(ds4_gpu_init());
        REQUIRE(ds4_gpu_set_model_map_range(model.map, model.size, model.tensor_data_pos,
                                            model.size - model.tensor_data_pos, model.max_tensor_bytes));

        eng.model_path = path;
        ds4_gpu_set_memory_ceiling(page);
        ds4_disk_table_note_planned(0u, 0u);
        ds4_disk_table_note_ceiling(page, (uint64_t)1u << 30);
        uint32_t fits_mask = 0u;
        REQUIRE(ds41_engram_rank_caps(&eng, &fits_mask) == 2u && fits_mask == 3u);
        uint32_t ram_mask = 0u;
        ds41_engram_prepare_model_for(&eng, 1u, 2u, &ram_mask);
        REQUIRE(ram_mask == 3u);
        REQUIRE(!ds41_engram_gpu_ready_for(&model, &g.table[0], 0u));
        REQUIRE(ds41_engram_resident_map(&model, 0u, t0_abs, T0_ROWS) != NULL);
        REQUIRE(ds41_engram_resident_map(&model, 1u, t1_abs, T1_ROWS) != NULL);
        g_ds41_engram_tp_own_mask = 3u;
        REQUIRE(ds41_family_tp_auto_leader_tables(&eng, false));
        REQUIRE(!ds41_family_tp_auto_leader_tables(&eng, true));
        g_ds41_engram_tp_own_mask = 1u;
        REQUIRE(!ds41_family_tp_auto_leader_tables(&eng, false));
        REQUIRE(ds41_family_tp_auto_leader_tables(&eng, true));
        ds41_family_tp_unbind();
        REQUIRE(g_ds41_engram_tp_own_mask == 0u);
        ds4_session dummy_s;
        memset(&dummy_s, 0, sizeof(dummy_s));
        dummy_s.ds41_graph.tp_world = 2u;
        dummy_s.ds41_graph.table[1].remote = (ds4_disk_rows_client *)(uintptr_t)0x1234;
        REQUIRE(ds41_tp_leader_alone_refused(&dummy_s) != NULL);
        ds41_engram_gpu_reset();
        setenv("DS4_DISK_TABLE_CACHE", "1", 1);
        ds4_disk_table_note_planned(0u, 0u);
        ds4_disk_table_note_ceiling(page, page);
        fits_mask = 0u;
        REQUIRE(ds41_engram_rank_caps(&eng, &fits_mask) == 0u && fits_mask == 0u);
        ram_mask = 0u;
        ds41_engram_prepare_model_for(&eng, 1u, 1u, &ram_mask);
        REQUIRE(ram_mask == 2u);
        REQUIRE(ds41_engram_resident_map(&model, 0u, t0_abs, T0_ROWS) == NULL);
        REQUIRE(ds41_engram_resident_map(&model, 1u, t1_abs, T1_ROWS) != NULL);
        ds4_disk_rows_server fallback_srv = {0};
        REQUIRE(ds41_family_disk_tables(&eng, &fallback_srv));
        REQUIRE(fallback_srv.count == 2u && fallback_srv.map[0] != NULL && fallback_srv.map[1] != NULL);
        unsetenv("DS4_DISK_TABLE_CACHE");
        ds4_disk_table_warm_discard();
        ds41_engram_gpu_reset();
        REQUIRE(g_ds41_engram_ram[0].fd < 0 && g_ds41_engram_ram[0].owned_map == NULL);
        REQUIRE(g_ds41_engram_ram[1].fd < 0 && g_ds41_engram_ram[1].owned_map == NULL);
        ds4_gpu_set_memory_ceiling(0);
        ds4_disk_table_note_resident(0);

        ds41_engram_gpu_prepare_engine(&eng, &g);
        REQUIRE(ds41_engram_gpu_ready_for(&model, &g.table[0], 0u));
        REQUIRE(ds41_engram_gpu_ready_for(&model, &g.table[1], 1u));
        const ds41_engram_gpu_table *slot0 = ds41_engram_gpu_for(&model, &g.table[0], 0u, 0u, false);
        const ds41_engram_gpu_table *slot1 = ds41_engram_gpu_for(&model, &g.table[1], 1u, 0u, false);
        REQUIRE(slot0 && slot1 && slot0->delta == (t0_abs % page) && slot1->delta == (t1_abs % page));
        REQUIRE(slot0->delta != 0u && slot1->delta != 0u);

        g.engram_kv = ds4_gpu_tensor_alloc(2u * (uint64_t)DS41_ENGRAM_IDS_SLOT_BYTES);
        g.engram_inv = ds4_gpu_tensor_alloc_managed(sizeof(uint32_t));
        const uint64_t max_bytes = (uint64_t)DS41_SESSION_MAX_ROWS * COLS * DIM * sizeof(float);
        out0 = ds4_gpu_tensor_alloc(max_bytes);
        out1 = ds4_gpu_tensor_alloc(max_bytes);
        host_want = malloc((size_t)max_bytes);
        gpu_got = malloc((size_t)max_bytes);
        REQUIRE(g.engram_kv && g.engram_inv && out0 && out1 && host_want && gpu_got);
        REQUIRE(ds41_engram_gpu_scratch_ok(&g));

        const uint64_t calls0_before = g_ds41_engram_gpu_calls[0];
        const uint64_t calls1_before = g_ds41_engram_gpu_calls[1];
        const uint32_t widths[2] = {1u, DS41_SESSION_MAX_ROWS};
        for (size_t wi = 0; wi < 2u; wi++) {
            const uint32_t R = widths[wi];
            uint32_t ids0[DS41_SESSION_MAX_ROWS * COLS], ids1[DS41_SESSION_MAX_ROWS * COLS];
            for (uint32_t i = 0; i < R * COLS; i++) {
                ids0[i] = (i * 7u + wi * 3u) % T0_ROWS;
                ids1[i] = (i * 11u + wi * 5u) % T1_ROWS;
            }
            ids0[R * COLS - 1u] = T0_ROWS - 1u;
            ids1[R * COLS - 1u] = T1_ROWS - 1u;
            const uint32_t zero = 0u;
            REQUIRE(ds4_gpu_tensor_write(g.engram_inv, 0, &zero, sizeof(zero)));
            REQUIRE(ds4_gpu_tensor_write(g.engram_kv, 0, ids0, (uint64_t)R * COLS * sizeof(uint32_t)));
            REQUIRE(ds4_gpu_tensor_write(g.engram_kv, DS41_ENGRAM_IDS_SLOT_BYTES,
                                         ids1, (uint64_t)R * COLS * sizeof(uint32_t)));
            REQUIRE(ds4_gpu_begin_commands());
            REQUIRE(ds41_engram_gpu_dispatch(out0, g.engram_inv, g.engram_kv, 0u, slot0, R));
            REQUIRE(ds41_engram_gpu_dispatch(out1, g.engram_inv, g.engram_kv, 1u, slot1, R));
            REQUIRE(ds4_gpu_end_commands());
            REQUIRE(ds41_engram_gpu_bad_ok(&g));

            const uint64_t row_bytes = (uint64_t)R * COLS * DIM * sizeof(float);
            REQUIRE(ds4_engram_read_batch(&g.table[0], ids0, R, COLS, host_want));
            REQUIRE(ds4_gpu_tensor_read(out0, 0, gpu_got, row_bytes));
            REQUIRE(!memcmp(host_want, gpu_got, (size_t)row_bytes));

            REQUIRE(ds4_engram_read_batch(&g.table[1], ids1, R, COLS, host_want));
            REQUIRE(ds4_gpu_tensor_read(out1, 0, gpu_got, row_bytes));
            REQUIRE(!memcmp(host_want, gpu_got, (size_t)row_bytes));
        }
        REQUIRE(g_ds41_engram_gpu_calls[0] == calls0_before + 2u);
        REQUIRE(g_ds41_engram_gpu_calls[1] == calls1_before + 2u);

        {
            const uint32_t victim = 5u;
            const off_t scale_off = (off_t)(t1_abs + (uint64_t)victim * ROW_B + DIM);
            const uint8_t orig_scale = t1_raw[(size_t)victim * ROW_B + DIM];
            const uint8_t bad_scale = 255u;
            int wfd = open(path, O_WRONLY);
            REQUIRE(wfd >= 0);
            REQUIRE(pwrite(wfd, &bad_scale, 1, scale_off) == 1);
            uint32_t ids1[COLS];
            for (uint32_t i = 0; i < COLS; i++) ids1[i] = victim;
            const uint32_t zero = 0u;
            REQUIRE(ds4_gpu_tensor_write(g.engram_inv, 0, &zero, sizeof(zero)));
            REQUIRE(ds4_gpu_tensor_write(g.engram_kv, DS41_ENGRAM_IDS_SLOT_BYTES, ids1, sizeof(ids1)));
            REQUIRE(ds4_gpu_begin_commands());
            REQUIRE(ds41_engram_gpu_dispatch(out1, g.engram_inv, g.engram_kv, 1u, slot1, 1u));
            REQUIRE(ds4_gpu_end_commands());
            REQUIRE(!ds41_engram_gpu_bad_ok(&g));
            REQUIRE(pwrite(wfd, &orig_scale, 1, scale_off) == 1);
            close(wfd);
            REQUIRE(ds4_gpu_tensor_write(g.engram_inv, 0, &zero, sizeof(zero)));
            REQUIRE(ds4_gpu_begin_commands());
            REQUIRE(ds41_engram_gpu_dispatch(out1, g.engram_inv, g.engram_kv, 1u, slot1, 1u));
            REQUIRE(ds4_gpu_end_commands());
            REQUIRE(ds41_engram_gpu_bad_ok(&g));
        }

        setenv("DS4_V41_ENGRAM_GPU", "0", 1);
        g_ds41_engram_gpu_switch = -1;
        REQUIRE(ds41_engram_gpu_for(&model, &g.table[0], 0u, 0u, true) == NULL);
        unsetenv("DS4_V41_ENGRAM_GPU");
        g_ds41_engram_gpu_switch = -1;
        ds4_engram_table remote_tbl = {.fd = -1, .rows = T0_ROWS, .remote = (ds4_disk_rows_client *)(uintptr_t)1};
        REQUIRE(ds41_engram_gpu_for(&model, &remote_tbl, 0u, 0u, true) == NULL);

        ds4_gpu_tensor_free(out0); out0 = NULL;
        ds4_gpu_tensor_free(out1); out1 = NULL;
        ds4_gpu_tensor_free(g.engram_kv); g.engram_kv = NULL;
        ds4_gpu_tensor_free(g.engram_inv); g.engram_inv = NULL;
        ds4_gpu_cleanup();
        ds41_engram_gpu_reset();
        ds4_gpu_set_memory_ceiling(page);
        REQUIRE(ds4_gpu_init());
        REQUIRE(ds4_gpu_set_model_map_range(model.map, model.size, model.tensor_data_pos,
                                            model.size - model.tensor_data_pos, model.max_tensor_bytes));
        REQUIRE(ds41_engram_gpu_for(&model, &g.table[0], 0u, 0u, true) == NULL);
        REQUIRE(!ds41_engram_gpu_ready_for(&model, &g.table[0], 0u));
        REQUIRE(g_ds41_engram_gpu[0].tried && !g_ds41_engram_gpu[0].resident && g_ds41_engram_gpu[0].map == NULL);
        ds4_gpu_set_memory_ceiling(0);
    }

    puts("V4.1 Engram GPU residency admission, pin/gather parity, bad-flag, and refusal fallback: PASS");
    rc = 0;
done:
    ds4_gpu_set_memory_ceiling(0);
    ds4_gpu_tensor_free(out0);
    ds4_gpu_tensor_free(out1);
    ds4_gpu_tensor_free(g.engram_kv);
    ds4_gpu_tensor_free(g.engram_inv);
    ds4_engram_table_close(&g.table[0]);
    ds4_engram_table_close(&g.table[1]);
    ds4_gpu_cleanup();
    ds41_engram_gpu_reset();
    model_close(&model);
    if (path[0]) unlink(path);
    free(host_want);
    free(gpu_got);
    free(t0_raw);
    free(t1_raw);
    unsetenv("DS4_V41_ENGRAM_GPU");
    g_ds41_engram_gpu_switch = -1;
    return rc;
}
#else
static int check_engram_batch_overlap_tables(void) { return 0; }
static int check_engram_gpu_residency(void) { return 0; }
#endif

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static int check_spec_wide_admission(void) {
    int rc = 1;
    enum { N = DS41_WIDE_MEMBERS, R = DS4_TP_BATCH_MAX_ROWS };
    ds4_session *sessions = NULL;
    ds41_dspark_state *dspark = NULL;
    ds41_dfly_state *dfly = NULL;
    ds4_gpu_tensor *mid = NULL;
    ds4_decode_item items[N + 1] = {0};

    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    ds4_gpu_model_residency_skip(1);
    REQUIRE(ds4_gpu_init());
    const uint64_t logits_bytes = (uint64_t)R * (uint64_t)DS4_N_VOCAB * sizeof(float);
    mid = ds4_gpu_tensor_alloc(logits_bytes);
    sessions = calloc(N, sizeof(*sessions));
    dspark = calloc(N, sizeof(*dspark));
    dfly = calloc(N, sizeof(*dfly));
    REQUIRE(mid && sessions && dspark && dfly);

    ds4_engine engine = {0};
    engine.backend = DS4_BACKEND_METAL;
    engine.support_kind = DS4_SUPPORT_DFLASH;
    engine.dflash = true;
    engine.ds41_dfly.ready = true;
    engine.ds41_dfly.block_size = 6u;
    for (int i = 0; i < N; i++) {
        ds4_session *s = &sessions[i];
        ds41_gpu_graph *g = &s->ds41_graph;
        s->engine = &engine;
        s->ds41_graph_ready = s->checkpoint_valid = true;
        s->checkpoint.len = 4;
        g->valid = true;
        g->pos = 4;
        g->ctx = 64;
        g->prefill_cap = R;
        g->layer_start = 0u;
        g->layer_end = DS4_N_LAYER - 1u;
        g->tp_world = 1u;
        g->tp_heads = DS4_N_HEAD;
        g->dspark = &dspark[i];
        g->dfly = &dfly[i];
        dfly[i].block = 6u;
        g->batch.mid = mid;
        items[i].session = s;
        items[i].token = 10 + i;
    }
    items[N] = items[0];

    unsetenv("DS4_V41_SPEC_WIDE");
    unsetenv("DS4_V41_SPEC_WIDE_SMALL");
    unsetenv("DS4_V41_DFLY_HELD");
    unsetenv("DS4_METAL_DISABLE_V41_SESSION_BATCH");
    unsetenv("DS4_METAL_DISABLE_V41_SESSION_ROWS");
    unsetenv("DS4_METAL_DISABLE_V41_BATCH_HEAD");
    unsetenv("DS4_METAL_V41_SESSION_TURNS");
    unsetenv("DS4_METAL_V41_SESSION_BATCH");

    ds4_gpu_tensor *got_base = NULL;
    REQUIRE(!ds41_spec_wide_admit(items, 1, &engine, &got_base));
    const int ok_counts[] = {2, 3, 4, 5, 7, 8, 9, 12, 15, R, R + 1, N};
    for (size_t k = 0; k < sizeof(ok_counts) / sizeof(ok_counts[0]); k++) {
        got_base = NULL;
        REQUIRE(ds41_spec_wide_admit(items, ok_counts[k], &engine, &got_base) && got_base == mid);
    }
    REQUIRE(!ds41_spec_wide_admit(items, N + 1, &engine, &got_base));

    REQUIRE(setenv("DS4_V41_SPEC_WIDE_SMALL", "0", 1) == 0);
    for (int c = 2; c <= R; c++) REQUIRE(!ds41_spec_wide_admit(items, c, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, R + 1, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, N, &engine, &got_base));
    REQUIRE(unsetenv("DS4_V41_SPEC_WIDE_SMALL") == 0);

    REQUIRE(setenv("DS4_V41_SPEC_WIDE", "0", 1) == 0);
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
    REQUIRE(!ds41_spec_wide_admit(items, R + 1, &engine, &got_base));
    REQUIRE(unsetenv("DS4_V41_SPEC_WIDE") == 0);

    items[R].session = items[0].session;
    REQUIRE(!ds41_spec_wide_admit(items, R + 1, &engine, &got_base));
    items[R].session = &sessions[R];

    uint32_t got_limit = 0u;
    sessions[0].ds41_graph.prefill_cap = 5u;
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
    sessions[0].ds41_graph.prefill_cap = 16u;
    REQUIRE(ds41_spec_wide_admit_ex(items, 2, &engine, &got_base, &got_limit) &&
            got_base == mid && got_limit == 16u);
    sessions[0].ds41_graph.prefill_cap = R - 1u;
    REQUIRE(ds41_spec_wide_admit_ex(items, 2, &engine, &got_base, &got_limit) &&
            got_base == mid && got_limit == R - 1u);
    sessions[0].ds41_graph.prefill_cap = R;

    ds4_spec_sampling sp = {.temperature = 0.7f};
    sessions[1].spec_sampling = &sp;
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
    sessions[1].spec_sampling = NULL;

    REQUIRE(setenv("DS4_V41_DFLY_HELD", "1", 1) == 0);
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
    REQUIRE(unsetenv("DS4_V41_DFLY_HELD") == 0);

    engine.tp.bound = true;
    engine.tp.active = true;
    engine.tp.planned_world = 2;
    engine.tp.rank = 0;
    for (int i = 0; i < N; i++) {
        sessions[i].ds41_graph.tp_world = 2u;
        sessions[i].ds41_graph.tp_rank = 0u;
        sessions[i].ds41_graph.tp_head0 = 0u;
        sessions[i].ds41_graph.tp_heads = DS4_N_HEAD / 2u;
    }
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
    REQUIRE(!ds41_spec_wide_admit(items, R + 1, &engine, &got_base));
    {
        ds4_tp *const saved_block_ctx = g_tp_block_ctx;
        static uint64_t dummy_tp_mem[2048];
        memset(dummy_tp_mem, 0, sizeof(dummy_tp_mem));
        ds4_tp *dummy_tp = (ds4_tp *)(void *)dummy_tp_mem;
        ds4_gpu_tensor *dummy_views[1] = { mid };
        engine.tp.ctx = dummy_tp;
        g_tp_block_ctx = dummy_tp;
        for (int i = 0; i < N; i++) {
            sessions[i].tp_session_id = (uint64_t)(i + 1);
            sessions[i].ds41_graph.tp_batch_out = dummy_views;
            sessions[i].ds41_graph.tp_batch_in = dummy_views;
        }
        REQUIRE(ds41_spec_wide_admit_ex(items, 2, &engine, &got_base, &got_limit) &&
                got_base == mid && got_limit == R);
        REQUIRE(ds41_spec_wide_admit(items, 8, &engine, &got_base));
        REQUIRE(ds41_spec_wide_admit(items, 16, &engine, &got_base));
        REQUIRE(ds41_spec_wide_admit(items, R, &engine, &got_base));
        sessions[0].tp_workers_behind = true;
        REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
        sessions[0].tp_workers_behind = false;
        engine.tp.vocab_split = true;
        REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));
        engine.tp.vocab_split = false;

        engine.tp.rank = 1;
        for (int i = 0; i < 4; i++) sessions[i].ds41_graph.tp_rank = 1u;
        ds4_decode_item worker_spans[5] = {
            { &sessions[0], 11 }, { &sessions[0], 12 }, { &sessions[0], 13 },
            { &sessions[1], 21 }, { &sessions[1], 22 },
        };
        ds4_decode_item non_contig[3] = {
            { &sessions[0], 11 }, { &sessions[1], 21 }, { &sessions[0], 12 },
        };
        REQUIRE(ds41_sessions_batch_supported(worker_spans, 5, &engine));
        REQUIRE(!ds41_sessions_batch_supported(non_contig, 3, &engine));
        engine.tp.rank = 0;
        for (int i = 0; i < 4; i++) sessions[i].ds41_graph.tp_rank = 0u;
        REQUIRE(!ds41_sessions_batch_supported(worker_spans, 5, &engine));

        for (int i = 0; i < N; i++) {
            sessions[i].tp_session_id = 0;
            sessions[i].ds41_graph.tp_batch_out = NULL;
            sessions[i].ds41_graph.tp_batch_in = NULL;
        }
        engine.tp.ctx = NULL;
        g_tp_block_ctx = saved_block_ctx;
    }
    for (int i = 0; i < N; i++) REQUIRE(ds41_family_tp_leader_alone(&sessions[i], true));
    engine.tp.active = false;
    REQUIRE(ds41_spec_wide_admit(items, 2, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, 4, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, 8, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, R, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, R + 1, &engine, &got_base));
    REQUIRE(ds41_spec_wide_admit(items, N, &engine, &got_base));
    engine.tp.active = true;
    for (int i = 0; i < N; i++) {
        REQUIRE(ds41_family_tp_leader_alone(&sessions[i], false));
        REQUIRE(sessions[i].ds41_graph.tp_world == 2u && sessions[i].ds41_graph.tp_heads == DS4_N_HEAD / 2u &&
                sessions[i].ds41_graph.tp_bound_world == 0u);
    }
    REQUIRE(!ds41_spec_wide_admit(items, 2, &engine, &got_base));

    const uint32_t patterns[][16] = {
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8},
        {8, 1, 1, 8, 1, 8, 1, 1, 8, 1, 8, 1, 1, 8, 1, 8},
        {1, 8, 8, 1, 7, 2, 6, 3, 5, 4, 8, 1, 1, 7, 2, 8},
        {7, 2, 8, 1, 6, 3, 5, 4, 2, 7, 1, 8, 4, 5, 3, 6},
    };
    for (size_t p = 0; p < sizeof(patterns) / sizeof(patterns[0]); p++) {
        for (int c = 2; c <= N; c++) {
            ds41_wide_member members[N] = {0};
            uint32_t remaining = 0, total = 0;
            for (int i = 0; i < c; i++) {
                const uint32_t w = patterns[p][i % 16];
                members[i].round.rows = w;
                remaining += w;
            }
            uint32_t groups = 0;
            for (int first = 0; first < c;) {
                ds41_wide_span spans[R];
                uint32_t n = 0;
                const uint32_t rows = ds41_wide_pack_group(members, first, c, remaining, spans, &n, NULL);
                REQUIRE(n >= 1u && n <= R && rows >= 2u && rows <= R && rows <= remaining);
                for (uint32_t j = 0; j < n; j++) {
                    REQUIRE(spans[j].rows >= 1u && spans[j].member->done + spans[j].rows <= spans[j].member->round.rows);
                    spans[j].member->done += spans[j].rows;
                }
                remaining -= rows;
                total += rows;
                groups++;
                while (first < c && members[first].done == members[first].round.rows) first++;
            }
            REQUIRE(remaining == 0u && groups >= 1u);
            uint32_t expect = 0;
            for (int i = 0; i < c; i++) {
                REQUIRE(members[i].done == members[i].round.rows);
                expect += members[i].round.rows;
            }
            REQUIRE(total == expect);
        }
    }
    for (size_t p = 0; p < sizeof(patterns) / sizeof(patterns[0]); p++) {
        for (int c = 2; c <= N; c++) {
            ds41_wide_member members[N] = {0};
            uint32_t remaining = 0, total = 0;
            for (int i = 0; i < c; i++) {
                const uint32_t w = patterns[p][i % 16];
                members[i].round.rows = w;
                remaining += w;
            }
            uint32_t groups = 0;
            for (int first = 0; first < c;) {
                ds41_wide_span spans[R];
                uint32_t n = 0;
                const uint32_t rows = ds41_wide_pack_group_ex(members, first, c, remaining, R, true, spans, &n, NULL);
                REQUIRE(n >= 1u && n <= R && rows >= 2u && rows <= R && rows <= remaining);
                for (uint32_t j = 0; j < n; j++) {
                    REQUIRE(spans[j].rows == spans[j].member->round.rows && spans[j].member->done == 0u);
                    spans[j].member->done += spans[j].rows;
                }
                remaining -= rows;
                total += rows;
                groups++;
                while (first < c && members[first].done == members[first].round.rows) first++;
            }
            REQUIRE(remaining == 0u && groups >= 1u);
            uint32_t expect = 0;
            for (int i = 0; i < c; i++) expect += members[i].round.rows;
            REQUIRE(total == expect);
        }
    }

    printf("V4.1 spec_wide C=2..%d admission, decodeLeader tp_alone, rollback, and group packing: PASS\n", N);
    rc = 0;
done:
    unsetenv("DS4_V41_SPEC_WIDE");
    unsetenv("DS4_V41_SPEC_WIDE_SMALL");
    unsetenv("DS4_V41_DFLY_HELD");
    ds4_gpu_tensor_free(mid);
    ds4_gpu_cleanup();
    free(sessions);
    free(dspark);
    free(dfly);
    return rc;
}
#else
static int check_spec_wide_admission(void) { return 0; }
#endif

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--engram-gpu"))
        return check_engram_gpu_residency();
    if (argc == 2 && !strcmp(argv[1], "--spec-wide-admission"))
        return check_spec_wide_admission();
    if (argc == 2 && !strcmp(argv[1], "--dfly2-draft"))
        return check_dfly2_draft();
    if (argc == 2 && !strcmp(argv[1], "--batch-admission"))
        return check_batch_admission() || check_spec_wide_admission() ||
            check_dfly2_draft() || check_engram_batch_overlap_tables() || check_engram_gpu_residency();
    if (argc == 3 && !strcmp(argv[2], "--batch-admission"))
        return check_grouped_session_rows(argv[1]);
    if (argc == 4 && !strcmp(argv[2], "--batch-admission"))
        return check_grouped_dspark(argv[1], argv[3]);
    if (argc == 3 && !strcmp(argv[2], "--batch-head"))
        return check_batch_head(argv[1]);
    if (argc == 2 && !strcmp(argv[1], "--vision-routing"))
        return check_vision_routing();
    if (argc == 5 && !strcmp(argv[1], "--vision-encoder"))
        return check_vision_encoder(argv[2], argv[3], argv[4]);
    if (argc == 2 && !strcmp(argv[1], "--window-rows"))
        return check_window_rows();
    if (argc == 3 && !strcmp(argv[1], "--slice"))
        return check_slice(argv[2]);
    if (argc == 2 && !strcmp(argv[1], "--engram-ready"))
        return check_engram_prefetch_ready() ? 1 : check_engram_dedup_reader();
    if (argc == 4 && (!strcmp(argv[2], "--thread-prefill") ||
        !strcmp(argv[2], "--encoder-parity") || !strcmp(argv[2], "--prefill-parity") ||
        !strcmp(argv[2], "--encoder-long-parity"))) {
        assert(setenv("DS4_METAL_DISABLE_V41_BATCH_MOE", "1", 1) == 0);
        assert(setenv("DS4_METAL_DISABLE_V41_BATCH_ATTN", "1", 1) == 0);
    }
    if (argc == 4 && !strcmp(argv[2], "--thread-sessions"))
        return check_thread_prefill(argv[1], argv[3], true);
    if (argc == 4 && !strcmp(argv[2], "--thread-prefill"))
        return check_thread_prefill(argv[1], argv[3], false);
    if (argc == 4 && !strcmp(argv[2], "--encoder-parity"))
        return check_encoder(argv[1], argv[3]);
    if (argc == 4 && !strcmp(argv[2], "--prefill-parity"))
        return check_prefill(argv[1], argv[3], false, false);
    if (argc == 4 && !strcmp(argv[2], "--encoder-long-parity"))
        return check_prefill(argv[1], argv[3], true, false);
    if (argc == 4 && !strcmp(argv[2], "--encoder-cancel"))
        return check_prefill(argv[1], argv[3], true, true);
    if (argc == 4 && !strcmp(argv[2], "--long-sessions"))
        return check_long_sessions(argv[1], argv[3]);
    if (argc == 3 && !strcmp(argv[2], "--session-accounting"))
        return check_session_accounting(argv[1]);
    if (argc == 3 && !strcmp(argv[2], "--memory-plan"))
        return check_memory_plan(argv[1]);
    if (argc == 3 && !strcmp(argv[2], "--partitions"))
        return check_partitions(argv[1]);
    if (argc == 3 && !strcmp(argv[2], "--attention-layouts"))
        return check_attention_layouts(argv[1]);
    if (argc == 3 && !strcmp(argv[2], "--attention-batch"))
        return check_attention_batches(argv[1], false);
    if (argc == 3 && !strcmp(argv[2], "--attention-index-batch"))
        return check_attention_batches(argv[1], true);
    if (argc == 3 && !strcmp(argv[2], "--decoder-publication"))
        return check_decoder_publication(argv[1], false);
    if (argc == 3 && !strcmp(argv[2], "--compressor-batch"))
        return check_decoder_publication(argv[1], true);
    if (argc == 4 && !strcmp(argv[2], "--wide-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, NULL);
    if (argc == 4 && !strcmp(argv[2], "--wide-cancel"))
        return check_wide_prefill(argv[1], argv[3], true, false, NULL);
    if (argc == 4 && !strcmp(argv[2], "--decoder-cancel"))
        return check_wide_prefill(argv[1], argv[3], true, true, NULL);
    if (argc == 4 && !strcmp(argv[2], "--engram-prefetch"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH");
    if (argc == 4 && !strcmp(argv[2], "--engram-pipeline"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_ENGRAM_PIPELINE");
    if (argc == 4 && !strcmp(argv[2], "--engram-dedup"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_ENGRAM_DEDUP");
    if (argc == 4 && !strcmp(argv[2], "--engram-carry"))
        return check_engram_carry(argv[1], argv[3]);
    if (argc == 4 && !strcmp(argv[2], "--compressor-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_BATCH_COMPRESS");
    if (argc == 4 && !strcmp(argv[2], "--packed-index-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_PACKED_INDEX");
    if (argc == 4 && !strcmp(argv[2], "--compact-carry-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_COMPACT_CARRY");
    if (argc == 4 && !strcmp(argv[2], "--bf16-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_LINEAR_BF16");
    if (argc == 4 && !strcmp(argv[2], "--bf16-store-fold-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_BF16_STORE_FOLD");
    if (argc == 4 && !strcmp(argv[2], "--pipeline-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_PREFILL_PIPELINE");
    if (argc == 4 && !strcmp(argv[2], "--hc-scaled-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_HC_RMS_SCALE_PROJ");
    if (argc == 4 && !strcmp(argv[2], "--topk-prefix-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_TOPK_PREFIX");
    if (argc == 4 && !strcmp(argv[2], "--prefill-alias"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_PREFILL_ALIAS");
    if (argc == 4 && !strcmp(argv[2], "--wide-expert-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_PACKED_M32N128");
    if (argc == 4 && !strcmp(argv[2], "--prefill-alias-fallback"))
        return check_prefill_alias_fallback(argv[1], argv[3]);
    if (argc == 4 && !strcmp(argv[2], "--chunk-prefill"))
        return check_wide_prefill(argv[1], argv[3], false, false, "DS4_METAL_DISABLE_V41_WIDE_CHUNK");
    if (argc == 4 && !strcmp(argv[2], "--decoder-suffix"))
        return check_decoder_suffix(argv[1], argv[3]);
    if (argc == 4 && !strcmp(argv[2], "--sweep-partitions"))
        return check_sweep_partitions(argv[1], argv[3]);
    if (argc == 4 && !strcmp(argv[2], "--deferred-decoder"))
        return check_deferred_decoder(argv[1], argv[3]);
    if (argc == 6 && !strcmp(argv[1], "--chat-fixture"))
        return check_chat(argv[2], argv[3], argv[4], argv[5]);
    if (argc == 3 && strcmp(argv[1], "--rope-reference") == 0)
        return check_rope_reference(argv[2]);
    if (argc == 3 && strcmp(argv[2], "--session-fixture") == 0)
        return check_sessions(argv[1]);
    if (argc < 3 || argc > 4 ||
        (!strncmp(argv[2], "--", 2) && strcmp(argv[2], "--zero-fixture"))) {
        fprintf(stderr, "usage: %s MODEL (--zero-fixture | --session-fixture | "
                        "--batch-admission [DSPARK_SUPPORT] | "
                        "--long-sessions PROMPT_FILE | --prefill-parity PROMPT_FILE | "
                        "--thread-prefill PROMPT_FILE | --thread-sessions PROMPT_FILE | "
                        "--encoder-parity PROMPT_FILE | --encoder-long-parity PROMPT_FILE | "
                        "--encoder-cancel PROMPT_FILE | "
                        "--partitions | --attention-layouts | --attention-batch | --attention-index-batch | "
                        "--decoder-publication | --wide-prefill PROMPT_FILE | "
                        "--wide-cancel PROMPT_FILE | --decoder-cancel PROMPT_FILE | "
                        "--engram-prefetch PROMPT_FILE | --compressor-prefill PROMPT_FILE | "
                        "--engram-pipeline PROMPT_FILE | --engram-dedup PROMPT_FILE | "
                        "--engram-carry PROMPT_FILE | "
                        "--packed-index-prefill PROMPT_FILE | "
                        "--compact-carry-prefill PROMPT_FILE | "
                        "--bf16-prefill PROMPT_FILE | "
                        "--hc-scaled-prefill PROMPT_FILE | "
                        "--topk-prefix-prefill PROMPT_FILE | "
                        "--prefill-alias PROMPT_FILE | "
                        "--wide-expert-prefill PROMPT_FILE | "
                        "--prefill-alias-fallback PROMPT_FILE | "
                        "--sweep-partitions PROMPT_FILE | "
                        "--deferred-decoder PROMPT_FILE | "
                        "--decoder-suffix PROMPT_FILE | --session-accounting | --memory-plan | "
                        "RENDERED_PROMPT [GENERATE])\n", argv[0]);
        return 2;
    }
    int rc = 1;
    const bool zero = strcmp(argv[2], "--zero-fixture") == 0;
    int generate = argc == 4 ? atoi(argv[3]) : 32;
    if (generate < 0 || generate > 512) return 2;
    ds4_model model = {.fd = -1};
    ds4_weights weights = {0};
    ds4_vocab vocab = {0};
    ds41_gpu_graph graph = {.table = {{.fd = -1}, {.fd = -1}}};
    token_vec prompt = {0};
    float *logits = NULL;
    ds4_model_map_span_vec spans = {0};
    uint64_t *offsets = NULL, *sizes = NULL;
    model_open(&model, argv[1], true, false);
    config_validate_model(&model);
    REQUIRE(DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41);
    weights_bind(&weights, &model, false, 0, UINT32_MAX, true, false);
    vocab_load(&vocab, &model);
    if (zero) {
        for (int i = 0; i < 4; i++) token_vec_push(&prompt, 100 + i);
    } else {
        tokenize_rendered_chat_vocab(&vocab, argv[2], &prompt);
    }
    REQUIRE(prompt.len > 0 && prompt.len + generate <= 4096);
    ds4_gpu_model_residency_skip(1);
    REQUIRE(ds4_gpu_init());
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget(512);
    uint64_t gate_row = 0, down_row = 0;
    REQUIRE(tensor_nbytes(weights.layer[0].ffn_gate_exps->type, DS4_N_EMBD, &gate_row));
    REQUIRE(tensor_nbytes(weights.layer[0].ffn_down_exps->type, DS4_N_FF_EXP, &down_row));
    ds4_gpu_set_streaming_expert_cache_expert_bytes(
        2u * gate_row * DS4_N_FF_EXP + down_row * DS4_N_EMBD);
    REQUIRE(ds4_gpu_set_model_fd(model.fd));
    model_map_span_vec_include_one(&spans, weights.token_embd);
    model_map_span_vec_include_output(&spans, &weights);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        model_map_span_vec_include_layer_decode_static(&spans, &weights.layer[il]);
    offsets = malloc(spans.len * sizeof(*offsets));
    sizes = malloc(spans.len * sizeof(*sizes));
    REQUIRE(offsets && sizes);
    for (uint32_t i = 0; i < spans.len; i++) {
        offsets[i] = spans.v[i].off;
        sizes[i] = spans.v[i].end - spans.v[i].off;
        REQUIRE(spans.v[i].end <= model.size);
    }
    REQUIRE(ds4_gpu_set_model_map_spans(model.map, model.size, offsets, sizes,
                                       spans.len, spans.max_tensor_bytes));
    REQUIRE(ds41_graph_alloc(&graph, &model, &weights, argv[1], zero ? 20000 : 4096, true, 0, DS4_N_LAYER - 1u));
    logits = malloc((size_t)DS4_N_VOCAB * sizeof(float));
    REQUIRE(logits);
    const double start = now_sec();
    for (int i = 0; i < prompt.len; i++) {
        REQUIRE(ds41_graph_step(&graph, &model, &weights, prompt.v[i], logits));
        for (uint32_t j = 0; j < DS4_N_VOCAB; j++)
            REQUIRE(isfinite(logits[j]) && (!zero || logits[j] == 0));
        fprintf(stderr, "V4.1 token %d/%d: %.3fs elapsed, argmax %d\n",
                i + 1, prompt.len, now_sec() - start, sample_argmax(logits, DS4_N_VOCAB));
    }
    if (zero) {
        ds41_graph_reset(&graph);
        REQUIRE(ds41_graph_step(&graph, &model, &weights, prompt.v[0], logits));
        for (uint32_t j = 0; j < DS4_N_VOCAB; j++) REQUIRE(logits[j] == 0);
        graph.pos = 17017;
        ds41_state_span cache[54];
        const uint32_t count = ds41_state_spans(&graph, graph.pos, cache);
        for (uint32_t i = 0; i < count; i++)
            memset(ds4_gpu_tensor_contents(cache[i].tensor), 0, (size_t)cache[i].bytes);
        REQUIRE(ds41_graph_step(&graph, &model, &weights, prompt.v[0], logits));
        REQUIRE(ds41_graph_step(&graph, &model, &weights, prompt.v[1], logits));
        for (uint32_t j = 0; j < DS4_N_VOCAB; j++) REQUIRE(logits[j] == 0);
        puts("V4.1 zero-weight SSD graph and reset: PASS");
    } else {
        ds4_engine output = {.vocab = vocab};
        for (int i = 0; i < generate; i++) {
            const int token = sample_argmax(logits, DS4_N_VOCAB);
            size_t len = 0;
            char *piece = ds4_token_text(&output, token, &len);
            REQUIRE(piece);
            fwrite(piece, 1, len, stdout);
            fflush(stdout);
            free(piece);
            if (vocab_token_is_generation_stop(&vocab, token)) break;
            REQUIRE(ds41_graph_step(&graph, &model, &weights, token, logits));
            for (uint32_t j = 0; j < DS4_N_VOCAB; j++) REQUIRE(isfinite(logits[j]));
        }
        putchar('\n');
    }
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds41_graph_free(&graph);
    ds4_gpu_cleanup();
    vocab_free(&vocab);
    token_vec_free(&prompt);
    model_close(&model);
    free(logits); free(spans.v); free(offsets); free(sizes);
    return rc;
}
