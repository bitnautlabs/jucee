#include "../ds4_unity.c"
#include "../ds4_coprefill.c"
#include "coprefill_slice.h"
#include <poll.h>
#include <sys/wait.h>

static bool hy4_hello_child_ok(pid_t child) {
    if (child < 0) return false;
    int status;
    pid_t done;
    do { done = waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
    return done == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool hy4_hello_set_env(const char *name, const char *value) {
    return (value ? setenv(name, value, 1) : unsetenv(name)) == 0;
}

typedef struct {
    const char *main_f32, *helper_f32, *main_token, *helper_token, *mismatch;
    uint32_t retired_tag;
    bool auth_fail;
} hy4_hello_settings;

static bool hy4_hello_case(const hy4_hello_settings *cfg) {
    g_ds4_family = &ds4_family_hy4;
    g_ds4_shape = (ds4_shape){.family = DS4_MODEL_FAMILY_HY4, .variant = DS4_VARIANT_HY4,
        .n_layer = 43, .n_nextn_predict = 1, .n_embd = HY4_N_EMBD, .n_hc = HY4_N_HC};
    ds4_engine *e = xcalloc(1, sizeof(*e));
    const ds4_helper_options opt = {.first = 1u, .ctx_size = SLICE_CTX};
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
        free(e);
        return false;
    }
    const pid_t helper = fork();
    if (helper == 0) {
        close(fd[0]);
        if (!hy4_hello_set_env("DS4_HY4_KV_F32", cfg->helper_f32) ||
            !hy4_hello_set_env("DS4_TP_TOKEN", cfg->helper_token))
            _exit(1);
        ds4_status_attach(-1, DS4_STATUS_KIND_HELPER);
        if (!ds4_status_move(DS4_STATUS_LISTENING)) _exit(1);
        ds4_session *hs = xcalloc(1, sizeof(*hs));
        helper_serve_one(e, hs, fd[1], &opt);
        close(fd[1]);
        const ds4_status_state want = (cfg->mismatch || cfg->auth_fail) ? DS4_STATUS_LISTENING : DS4_STATUS_SEATED;
        _exit(ds4_status_current() == want && ds4_status_move(DS4_STATUS_LISTENING) ? 0 : 1);
    }
    close(fd[1]);
    const struct timeval timeout = {.tv_sec = 5};
    char err[512] = "";
    bool ok = false;
    if (helper > 0 && hy4_hello_set_env("DS4_HY4_KV_F32", cfg->main_f32) &&
        hy4_hello_set_env("DS4_TP_TOKEN", cfg->main_token) &&
        setsockopt(fd[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0) {
        uint32_t hashes[32] = {0}, fingerprint[4] = {0};
        const uint32_t nenv = ds4_engine_helper_env(e, hashes, 32u);
        if (cfg->retired_tag) hashes[0] = cfg->retired_tag;
        ds4_engine_helper_fingerprint(e, fingerprint, 4u);
        const uint32_t hello[DS4_HELPER_HELLO_WORDS] = {
            DS4_HELPER_VERSION, opt.first, (uint32_t)ds4_engine_layer_count(e),
            (uint32_t)ds4_engine_hidden_f32_values(e), (uint32_t)opt.ctx_size, nenv, 0u,
            fingerprint[0], fingerprint[1], fingerprint[2], fingerprint[3],
        };
        uint32_t status = 1u;
        bool peer_error = false;
        if (helper_write_frame(fd[0], DS4_DIST_MSG_HELPER_HELLO, hello, DS4_HELPER_HELLO_WORDS,
                               (const int *)hashes, nenv) == 0) {
            const int auth = helper_auth_exchange(fd[0], 0u, 1u, err, sizeof(err));
            if (cfg->auth_fail) {
                ok = auth != 0 && ds4_link_auth_error(err);
            } else if (auth == 0) {
                const int rc = helper_read_frame(fd[0], DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS,
                                                 NULL, NULL, err, sizeof(err), &peer_error);
                ok = cfg->mismatch ? rc != 0 && peer_error && strstr(err, cfg->mismatch) : rc == 0 && status == 0u;
            }
        }
    }
    close(fd[0]);
    ok = hy4_hello_child_ok(helper) && ok;
    free(e);
    if (!ok && err[0]) fprintf(stderr, "%s\n", err);
    return ok;
}

static bool ds41_sync_range_selftest(void) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    const ds4_family_ops *saved_family = g_ds4_family;
    g_ds4_family = &ds4_family_deepseek41;
    ds4_session *s = xcalloc(1, sizeof(*s));
    s->ds41_graph_ready = true;
    s->ds41_graph.layer_start = 0u;
    s->ds41_graph.layer_end = 39u;
    s->ds41_graph.ctx = 16384u;
    s->ds41_graph.prefill_cap = 8192u;
    s->ds41_graph.batch.selected_comp = (ds4_gpu_tensor *)(uintptr_t)1;

    const uint64_t piece_ok = ds4_session_helper_range_bytes(s, 0u, 10u, 0u, 4096u);
    const uint64_t sync_ok = ds4_session_helper_sync_range_bytes(s, 0u, 10u, 0u, 4096u);
    const uint64_t piece_over = ds4_session_helper_range_bytes(s, 0u, 10u, 0u, 12288u);
    const uint64_t sync_over = ds4_session_helper_sync_range_bytes(s, 0u, 10u, 0u, 12288u);
    uint8_t dummy[16] = {0};
    char err[256] = "";
    const int export_rc = ds4_session_helper_export_range(s, 0u, 10u, 0u, 12288u, dummy, err, sizeof(err));
    bool has_wide = false, has_8k = false;
    for (size_t i = 0; i < sizeof(ds41_helper_env_names) / sizeof(ds41_helper_env_names[0]); i++) {
        if (!strcmp(ds41_helper_env_names[i], "DS4_METAL_DISABLE_V41_WIDE_CHUNK")) has_wide = true;
        if (!strcmp(ds41_helper_env_names[i], "DS4_METAL_DISABLE_V41_8K_CHUNK")) has_8k = true;
    }
    const bool ok = piece_ok > sync_ok &&
                    piece_ok - sync_ok == ds41_selection_bytes(4096u) &&
                    sync_ok > 0u &&
                    sync_over > 0u &&
                    piece_over == 0u &&
                    export_rc != 0 &&
                    strstr(err, "exceeds prefill capacity") != NULL &&
                    has_wide && has_8k;
    s->ds41_graph.batch.selected_comp = NULL;
    free(s);
    g_ds4_family = saved_family;
    if (!ok) {
        fprintf(stderr, "FAIL V4.1 Co-Prefill sync_range selftest (piece_ok=%llu sync_ok=%llu piece_over=%llu sync_over=%llu rc=%d err=%s wide=%d 8k=%d)\n",
                (unsigned long long)piece_ok, (unsigned long long)sync_ok, (unsigned long long)piece_over,
                (unsigned long long)sync_over, export_rc, err, (int)has_wide, (int)has_8k);
        return false;
    }
    puts("V4.1 Co-Prefill sync_range: historical sync skips selected_comp (>prefill_cap ok), piece transfer refuses >prefill_cap: PASS");
#endif
    return true;
}

static bool routed_quant_bits_dense_slice_selftest(void) {
    ds4_engine *e = xcalloc(1, sizeof(*e));
    static const char q4_name[] = "blk.3.ffn_gate_exps.weight";
    static const char iq2_name[] = "blk.1.ffn_up_exps.weight";
    static const char m5_name[] = "blk.3.moe_experts.w1.weight";
    static const char mtp_name[] = "mtp.0.ffn_gate_exps.weight";
    ds4_tensor q4_tensors[2] = {
        {.name = {mtp_name, sizeof(mtp_name) - 1u}, .type = DS4_TENSOR_IQ2_XXS},
        {.name = {q4_name, sizeof(q4_name) - 1u}, .type = DS4_TENSOR_Q4_K},
    };
    e->model.tensors = q4_tensors;
    e->model.n_tensors = 2u;
    const int q4_bits = ds4_engine_routed_quant_bits(e);
    ds4_tensor iq2_tensor = {.name = {iq2_name, sizeof(iq2_name) - 1u}, .type = DS4_TENSOR_IQ2_XXS};
    e->model.tensors = &iq2_tensor;
    e->model.n_tensors = 1u;
    const int iq2_bits = ds4_engine_routed_quant_bits(e);
    ds4_tensor m5_tensor = {.name = {m5_name, sizeof(m5_name) - 1u}, .type = DS4_TENSOR_MXFP4};
    e->model.tensors = &m5_tensor;
    e->model.n_tensors = 1u;
    const int m5_bits = ds4_engine_routed_quant_bits(e);
    e->model.tensors = NULL;
    e->model.n_tensors = 0u;
    const int empty_bits = ds4_engine_routed_quant_bits(e);
    free(e);
    if (q4_bits != 4 || iq2_bits != 2 || m5_bits != 4 || empty_bits != 0) {
        fprintf(stderr, "FAIL routed_quant_bits dense-slice selftest (q4=%d iq2=%d m5=%d empty=%d)\n",
                q4_bits, iq2_bits, m5_bits, empty_bits);
        return false;
    }
    puts("Pipeline dense-only coordinator routed_quant_bits: GGUF header fallback returns 4/2 and ignores mtp: PASS");
    return true;
}

static bool hy4_hello_formats(void) {
    char why[512] = "";
    if (!slice_host_selftest(why, sizeof(why))) {
        fprintf(stderr, "FAIL slice host selftest: %s\n", why);
        return false;
    }
    if (!ds41_sync_range_selftest()) return false;
    if (!routed_quant_bits_dense_slice_selftest()) return false;
    const char *ta = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *tb = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    const hy4_hello_settings cases[] = {
        {NULL, "0", NULL, NULL, NULL, 0u, false},
        {"", NULL, NULL, NULL, NULL, 0u, false},
        {"1", "2", NULL, NULL, NULL, 0u, false},
        {NULL, NULL, ta, ta, NULL, 0u, false},
        {NULL, NULL, NULL, ta, NULL, 0u, true},
        {NULL, NULL, ta, tb, NULL, 0u, true},
        {NULL, "1", NULL, NULL, "DS4_HY4_KV_F32", 0u, false},
        {"1", NULL, NULL, NULL, "DS4_HY4_KV_F32", 0u, false},
        {NULL, NULL, NULL, NULL, "DS4_HY4_KV_F32", 0x48593432u, false},
        {"1", "1", NULL, NULL, "DS4_HY4_KV_F32", 0x48593422u, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        const pid_t child = fork();
        if (child == 0) _exit(hy4_hello_case(&cases[i]) ? 0 : 1);
        if (!hy4_hello_child_ok(child)) {
            fprintf(stderr, "FAIL HY4-Flash Co-Prefill HELLO case %zu (expected %s)\n",
                    i, cases[i].mismatch ? cases[i].mismatch : "match");
            return false;
        }
    }
    puts("HY4-Flash Co-Prefill HELLO: matching KV formats join; incompatible tags are refused: PASS");
    return true;
}

typedef struct {
    ds4_helper_link link;
    ds4_session *hs;
    uint64_t width;
    uint8_t *blob;
    uint64_t blob_cap;
    ds4_vision_span *images;
    uint32_t n_images;
    int rc;
    char err[256];
} frame_helper;

static void *frame_helper_run(void *arg) {
    frame_helper *f = arg;
    uint32_t type = 0, bytes = 0;
    f->rc = -1;
    if (dist_read_frame_header(f->link.fd, &type, &bytes, f->err, sizeof(f->err)) <= 0) return NULL;
    if (type != DS4_DIST_MSG_HELPER_IMAGES) {
        snprintf(f->err, sizeof(f->err), "frame %u came, not IMAGES", type);
        return NULL;
    }
    f->rc = helper_take_images(&f->link, f->hs, bytes, f->width, SLICE_CTX, &f->blob, &f->blob_cap, &f->images,
                               &f->n_images, f->err, sizeof(f->err));
    return NULL;
}

static bool frame_images_send(ds4_helper *h, ds4_session *m, frame_helper *f, uint32_t pos0, char *why, size_t len) {
    pthread_t t;
    if (pthread_create(&t, NULL, frame_helper_run, f) != 0) {
        snprintf(why, len, "the helper side could not start");
        return false;
    }
    char err[256] = "";
    const int rc = helper_images(h, m, pos0, err, sizeof(err));
    pthread_join(t, NULL);
    if (rc != 0 || f->rc != 0) {
        snprintf(why, len, "the IMAGES frame from %u did not cross: %s%s%s", pos0, err, err[0] ? "; " : "", f->err);
        return false;
    }
    return true;
}

static bool frame_images_match(const ds4_session *hs, const ds4_vision_span *spans, uint32_t first, uint32_t count,
                               uint64_t width, char *why, size_t len) {
    if (hs->sync_image_count != count) {
        snprintf(why, len, "the helper holds %zu images, not %u", hs->sync_image_count, count);
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        const ds4_vision_span *a = &spans[first + i], *b = &hs->sync_images[i];
        const uint64_t data = (uint64_t)a->embedding.token_count * width * sizeof(float);
        if (a->token_start != b->token_start || a->embedding.token_count != b->embedding.token_count ||
            a->embedding.layout != b->embedding.layout || a->embedding.grid_width != b->embedding.grid_width ||
            a->embedding.grid_height != b->embedding.grid_height || a->embedding.width != b->embedding.width ||
            a->embedding.height != b->embedding.height ||
            a->embedding.content_width != b->embedding.content_width ||
            a->embedding.content_height != b->embedding.content_height ||
            memcmp(a->embedding.fingerprint, b->embedding.fingerprint, sizeof(a->embedding.fingerprint)) ||
            a->embedding.data == b->embedding.data || memcmp(a->embedding.data, b->embedding.data, (size_t)data)) {
            snprintf(why, len, "the helper's image %u is not the main machine's image %u", i, first + i);
            return false;
        }
    }
    return true;
}

static bool frame_images(ds4_engine *e, char *why, size_t len) {
    const uint64_t width = (uint64_t)ds4_engine_embd_dim(e);
    ds4_session *m = calloc(1, sizeof(*m)), *hs = calloc(1, sizeof(*hs));
    ds4_vision_span spans[3] = {{.token_start = 10}, {.token_start = 40}, {.token_start = 100}};
    const uint32_t counts[3] = {4u, 6u, 2u};
    int sv[2] = {-1, -1};
    bool ok = m && hs && socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0;
    for (uint32_t i = 0; ok && i < 3u; i++) {
        spans[i].embedding = (ds4_vision_embedding){ malloc((size_t)(counts[i] * width) * sizeof(float)), counts[i],
                                                     1u + i, 2u, counts[i] / 2u, 32u + i, 48u + i, 30u + i, 40u + i,
                                                     {0} };
        ok = spans[i].embedding.data != NULL;
        for (uint64_t v = 0; ok && v < counts[i] * width; v++)
            spans[i].embedding.data[v] = (float)(i * 1000003u + v) * 0.001f;
        for (uint32_t b = 0; b < 32u; b++) spans[i].embedding.fingerprint[b] = (uint8_t)(i * 31u + b);
    }
    ds4_helper h = {.link = {sv[0], NULL}, .image_width = width};
    frame_helper f = {.link = {sv[1], NULL}, .hs = hs, .width = width};
    if (!ok) snprintf(why, len, "the frame test could not be set up");
    if (ok) ds4_session_sync_images_bind(m, spans, 3);
    ok = ok && frame_images_send(&h, m, &f, 20u, why, len) && frame_images_match(hs, spans, 1u, 2u, width, why, len);
    if (ok) {
        struct timeval wait = {.tv_sec = 1, .tv_usec = 0};
        setsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
        setsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof(wait));
        char err[256] = "";
        struct pollfd p = {.fd = sv[1], .events = POLLIN};
        if (helper_images(&h, m, 30u, err, sizeof(err)) != 0 || poll(&p, 1, 0) != 0) {
            snprintf(why, len, "the same images were sent again (%s)", err[0] ? err : "a frame is waiting");
            ok = false;
        }
    }
    ok = ok && frame_images_send(&h, m, &f, 200u, why, len) && frame_images_match(hs, spans, 3u, 0u, width, why, len);
    if (m) ds4_session_sync_images_bind(m, NULL, 0);
    if (hs) ds4_session_sync_images_bind(hs, NULL, 0);
    ds4_vision_spans_free(f.images, f.n_images);
    free(f.blob);
    free(h.blob);
    free(h.images_sent);
    for (uint32_t i = 0; i < 3u; i++) free(spans[i].embedding.data);
    if (sv[0] >= 0) close(sv[0]);
    if (sv[1] >= 0) close(sv[1]);
    free(m);
    free(hs);
    return ok;
}

static bool image_helped_run(ds4_session *m, ds4_session *helper, uint32_t k, const ds4_tokens *prompt,
                             uint32_t chunk, float *hidden, char *why, size_t len) {
    const uint32_t last = ds4_model_normal_layer_count() - 1u, rest = (uint32_t)prompt->len - chunk;
    char err[256] = "";
    uint8_t *lower[2] = {NULL, NULL};
    bool ok = ds4_session_layer_slice_reset(m, err, sizeof(err)) == 0 &&
              ds4_session_layer_slice_reset(helper, err, sizeof(err)) == 0;
    const uint32_t at[2] = {0u, chunk}, rows[2] = {chunk, rest};
    for (int c = 0; ok && c < 2; c++) {
        const uint64_t bytes = ds4_session_helper_lower_bytes(helper, k, at[c], rows[c]);
        lower[c] = bytes ? malloc((size_t)bytes) : NULL;
        ok = lower[c] &&
             ds4_session_eval_layer_slice(helper, prompt->v + at[c], rows[c], at[c], 0u, k - 1u, NULL, hidden, false,
                                          NULL, err, sizeof(err)) == 0 &&
             ds4_session_helper_export_lower(helper, k, at[c], rows[c], lower[c], err, sizeof(err)) == 0;
        if (ok && c == 0)
            ok = ds4_session_helper_import_lower(m, k, 0u, chunk, lower[0], err, sizeof(err)) == 0 &&
                 ds4_session_eval_layer_slice(m, prompt->v, chunk, 0u, k, last, hidden, NULL, false, NULL, err,
                                              sizeof(err)) == 0;
        if (ok && c == 1) {
            ds4_session_helper_carry(m, chunk, rest, k, hidden, false, lower[1]);
            ok = g_ds4_family->prefill(m, prompt, err, sizeof(err)) == 0;
        }
    }
    if (!ok) snprintf(why, len, "the helped image prompt failed at K=%u: %s", k, err);
    free(lower[0]);
    free(lower[1]);
    return ok;
}

static bool image_helped_matches(ds4_engine *e, char *why, size_t len) {
    const uint32_t layers = ds4_model_normal_layer_count(), k = layers / 2u, rest = 300u, embd = (uint32_t)DS4_N_EMBD;
    ds4_session *alone = NULL, *m = NULL, *helper = k ? slice_helper(e, k) : NULL;
    if (!helper || ds4_session_create(&alone, e, (int)SLICE_CTX) != 0 ||
        ds4_session_create(&m, e, (int)SLICE_CTX) != 0) {
        snprintf(why, len, "the alone, main and helper sessions could not be made");
        ds4_session_free(helper);
        ds4_session_free(alone);
        ds4_session_free(m);
        return false;
    }
    const uint32_t chunk = (uint32_t)ds4_session_prefill_chunk(m), n = chunk + rest;
    ds4_vision_span span = {.token_start = chunk - 8u};
    span.embedding = (ds4_vision_embedding){ malloc((size_t)16u * embd * sizeof(float)), 16u, 0u, 8u, 8u, 128u, 128u,
                                             128u, 128u, {0} };
    int *toks = malloc((size_t)n * sizeof(int));
    const uint32_t most = chunk > rest ? chunk : rest;
    float *hidden = malloc((size_t)most * ds4_engine_hidden_f32_values(e) * sizeof(float));
    float *want = malloc((size_t)DS4_N_VOCAB * sizeof(float));
    bool ok = span.embedding.data && toks && hidden && want && chunk > 8u && n <= SLICE_CTX;
    for (uint32_t i = 0; ok && i < n; i++)
        toks[i] = i - span.token_start < 16u && e->vision_image_token >= 0 ? e->vision_image_token :
                  1000 + (int)((i * 2654435761u) % (uint32_t)(DS4_N_VOCAB / 2));
    for (uint64_t v = 0; ok && v < (uint64_t)16u * embd; v++)
        span.embedding.data[v] = ((float)((v * 40503u) % 2001u) / 1000.0f - 1.0f) * 0.02f;
    const ds4_tokens prompt = {.v = toks, .len = (int)n};
    char err[256] = "";
    if (ok) {
        ds4_session_sync_images_bind(alone, &span, 1);
        ok = g_ds4_family->prefill(alone, &prompt, err, sizeof(err)) == 0;
        ds4_session_sync_images_bind(alone, NULL, 0);
        if (!ok) snprintf(why, len, "the image prompt alone failed: %s", err);
        else memcpy(want, alone->logits, (size_t)DS4_N_VOCAB * sizeof(float));
    }
    if (ok) {
        ds4_session_sync_images_bind(m, &span, 1);
        ds4_session_sync_images_bind(helper, &span, 1);
        ok = image_helped_run(m, helper, k, &prompt, chunk, hidden, why, len);
        ds4_session_sync_images_bind(m, NULL, 0);
        ds4_session_sync_images_bind(helper, NULL, 0);
    }
    for (uint32_t i = 0; ok && i < DS4_N_VOCAB; i++) {
        if (!memcmp(&want[i], &m->logits[i], sizeof(float))) continue;
        snprintf(why, len, "helped at K=%u, logit %u of the image prompt is %.9g where alone it is %.9g", k, i,
                 m->logits[i], want[i]);
        ok = false;
    }
    free(span.embedding.data);
    free(toks);
    free(hidden);
    free(want);
    ds4_session_free(helper);
    ds4_session_free(alone);
    ds4_session_free(m);
    return ok;
}

static uint64_t slice_lower_bound(ds4_session *s, uint32_t k, uint32_t pos0, uint32_t rows, uint64_t lower) {
    (void)s; (void)k; (void)pos0; (void)rows;
    return lower;
}

static void qwen4_slice_lists(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    for (uint32_t il = 0; il <= k && il < ds4_model_normal_layer_count(); il++) {
        slice_list *l = il < k ? handed : guard;
        slice_add(l, g->layer_lin_state[il], "layer %u linear state", il);
        slice_add(l, g->layer_lin_hist[il], "layer %u linear history", il);
        slice_add(l, g->layer_k_cache[il], "layer %u keys", il);
        slice_add(l, g->layer_v_cache[il], "layer %u values", il);
        slice_add(l, g->layer_ik_cache[il], "layer %u indexer keys", il);
        slice_add(l, g->layer_block_key[il], "layer %u block keys", il);
    }
    slice_add(DS4_N_PLE_LAYER < k ? handed : guard, g->ple_hist, "n-gram layer history");
}

static void qwen4_slice_place(ds4_session *s, uint32_t pos0) {
    s->qwen4_graph.pos = pos0;
    s->qwen4_rewound = false;
}

static bool qwen4_slice_whole(ds4_session *s, uint32_t pos, char *why, size_t len) {
    if (s->qwen4_graph.pos == pos) return true;
    snprintf(why, len, "at %u the Qwen3.8 graph stands at %u", pos, s->qwen4_graph.pos);
    return false;
}

static void glm_slice_lists(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard) {
    ds4_glm_gpu_graph *g = &s->glm_graph;
    for (uint32_t il = 0; il <= k && il < ds4_model_normal_layer_count(); il++) {
        slice_list *l = il < k ? handed : guard;
        slice_add(l, g->layer_kda_conv_state[il], "layer %u KDA convolution", il);
        slice_add(l, g->layer_kda_recurrent_state[il], "layer %u KDA state", il);
        slice_add(l, g->layer_kv_lora_cache[il], "layer %u latent keys", il);
        slice_add(l, g->layer_k_rope_cache[il], "layer %u rope keys", il);
        slice_add(l, g->layer_indexer_key_cache[il], "layer %u indexer keys", il);
        slice_add(l, g->layer_indexer_tail_k[il], "layer %u indexer tail", il);
    }
}

static void glm_slice_place(ds4_session *s, uint32_t pos0) {
    (void)s; (void)pos0;
}

static bool glm_slice_whole(ds4_session *s, uint32_t pos, char *why, size_t len) {
    if (s->glm_graph_ready) return true;
    snprintf(why, len, "at %u the GLM graph is no longer ready", pos);
    return false;
}

static void muse_slice_lists(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard) {
    struct ds4_muse_graph *g = s->muse_graph;
    if (!g) return;
    for (uint32_t il = 0; il <= k && il < ds4_model_normal_layer_count(); il++) {
        slice_list *l = il < k ? handed : guard;
        slice_add(l, g->k_cache[il], "layer %u keys", il);
        slice_add(l, g->v_cache[il], "layer %u values", il);
    }
}

static void muse_slice_place(ds4_session *s, uint32_t pos0) {
    s->muse_graph->pos = pos0;
    s->muse_graph->full_pos = pos0;
    s->muse_graph->valid = true;
}

static bool muse_slice_whole(ds4_session *s, uint32_t pos, char *why, size_t len) {
    const struct ds4_muse_graph *g = s->muse_graph;
    if (g && g->valid && g->pos == pos) return true;
    snprintf(why, len, "at %u the Muse Spark graph is %s at %u", pos, g && g->valid ? "valid" : "not valid",
             g ? g->pos : 0u);
    return false;
}

static void hy4_slice_lists(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard) {
    struct ds4_hy4_graph *g = s->hy4_graph;
    if (!g) return;
    for (uint32_t il = 0; il <= k && il < ds4_model_normal_layer_count(); il++) {
        slice_list *l = il < k ? handed : guard;
        slice_add(l, g->layer[il].ring_latent, "layer %u latent keys", il);
        slice_add(l, g->layer[il].ring_rot, "layer %u rope keys", il);
        slice_add(l, g->layer[il].pool, "layer %u key pool", il);
        slice_add(l, g->layer[il].pool_carry, "layer %u open pool group", il);
    }
}

static void hy4_slice_place(ds4_session *s, uint32_t pos0) {
    s->hy4_graph->pos = pos0;
    s->hy4_graph->valid = true;
}

static bool hy4_slice_whole(ds4_session *s, uint32_t pos, char *why, size_t len) {
    const struct ds4_hy4_graph *g = s->hy4_graph;
    if (g && g->valid && g->pos == pos) return true;
    snprintf(why, len, "at %u the HY4-Flash graph is %s at %u", pos, g && g->valid ? "valid" : "not valid",
             g ? g->pos : 0u);
    return false;
}

static bool hy4_slice_read_ahead(ds4_session *m, char *why, size_t len) {
    struct ds4_hy4_graph *g = m->hy4_graph;
    enum { ROWS = 64 };
    int toks[2 * ROWS];
    for (uint32_t i = 0; i < 2u * ROWS; i++) toks[i] = 2000 + (int)((i * 7919u) % (uint32_t)(DS4_N_VOCAB / 2));
    const uint32_t pos0 = g->pos, last = ds4_model_normal_layer_count() - 1u;
    if (hy4_engram_gpu_wanted(m->engine, g)) {
        ds4_session_helper_read_ahead(m, pos0, toks, ROWS, ROWS);
        for (unsigned j = 0; g->eng_ahead && j < 2u; j++) {
            if (g->eng_ahead->pair.live[j]) {
                snprintf(why, len, "GPU-resident Engram still started host read-ahead at %u", pos0 + ROWS);
                return false;
            }
        }
    }
    const int saved_eng_gpu = g_hy4_engram_gpu;
    g_hy4_engram_gpu = 0;
    ds4_session_helper_read_ahead(m, pos0, toks, ROWS, ROWS);
    char err[256] = "";
    const int step_rc = ds4_session_eval_layer_slice(m, toks, ROWS, pos0, 0u, last, NULL, NULL, false, NULL, err, sizeof(err));
    g_hy4_engram_gpu = saved_eng_gpu;
    if (step_rc != 0) {
        snprintf(why, len, "the step over rows %u..%u failed: %s", pos0, pos0 + ROWS, err);
        return false;
    }
    bool live = false;
    for (unsigned j = 0; g->eng_ahead && j < 2u; j++)
        live = live || (g->eng_ahead->pair.live[j] && g->eng_ahead->pair.pos[j] == pos0 + ROWS);
    if (!live) {
        snprintf(why, len, "the Engram rows read ahead for rows %u..%u did not outlive the step over rows %u..%u",
                 pos0 + ROWS, pos0 + 2u * ROWS, pos0, pos0 + ROWS);
        return false;
    }
    uint32_t mods[HY4_N_ENGRAM_TABLES];
    const uint32_t n_mod = hy4_engram_owned(g, mods);
    const uint64_t per = (uint64_t)ROWS * HY4_N_PLE_COLS;
    uint32_t *ids = malloc((size_t)(n_mod * per) * sizeof(uint32_t));
    float *want = malloc((size_t)(n_mod * per * HY4_N_PLE_HEAD_DIM) * sizeof(float));
    ds4_disk_rows_source src;
    g->vis_spans = m->sync_images;
    g->vis_span_count = m->sync_image_count;
    int32_t tail[HY4_N_PLE_NGRAM - 1];
    memcpy(tail, g->eng_tail, sizeof(tail));
    bool ok = ids && want && hy4_engram_ids_build(g, toks + ROWS, pos0 + ROWS, ROWS, 0, tail) &&
              hy4_engram_source(g, &m->engine->model, &src);
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    if (ok) hy4_engram_gather(mods, n_mod, ROWS, ids);
    ok = ok && ds4_disk_rows_read(&src, ids, (size_t)(n_mod * per), want, 16, 8);
    const float *got = ok ? hy4_engram_ahead_take(g, pos0 + ROWS, ids, (size_t)(n_mod * per)) : NULL;
    if (!ok || !got || memcmp(got, want, (size_t)(n_mod * per * HY4_N_PLE_HEAD_DIM) * sizeof(float))) {
        snprintf(why, len, "the Engram rows read ahead for rows %u..%u are not the rows the next step reads (%s)",
                 pos0 + ROWS, pos0 + 2u * ROWS, !ok ? "the step's own read failed" :
                 !got ? "the read-ahead's ids differ" : "the rows differ");
        ok = false;
    }
    free(ids);
    free(want);
    return ok;
}

static bool hy4_slice_set_position(ds4_session *m, char *why, size_t len) {
    struct ds4_hy4_graph *g = m->hy4_graph;
    const uint32_t pos = g->pos, last = ds4_model_normal_layer_count() - 1u;
    const int tok = 3001;
    uint32_t before[HY4_PAYLOAD_STATE_WORDS], after[HY4_PAYLOAD_STATE_WORDS], now[HY4_PAYLOAD_STATE_WORDS];
    hy4_state_pack(g, before);
    char err[256] = "";
    if (ds4_session_eval_layer_slice(m, &tok, 1, pos, 0u, last, NULL, NULL, false, NULL, err, sizeof(err)) != 0) {
        snprintf(why, len, "the one-row step at %u failed: %s", pos, err);
        return false;
    }
    hy4_state_pack(g, after);
    if (!memcmp(before, after, sizeof(before))) {
        snprintf(why, len, "the one-row step at %u left HY4-Flash's state words as they were", pos);
        return false;
    }
    if (ds4_session_slice_unwind_one(m) != 0 || g->pos != pos || m->checkpoint.len != (int)pos) {
        snprintf(why, len, "the step at %u could not be unwound (graph at %u, %d tokens held)", pos, g->pos,
                 m->checkpoint.len);
        return false;
    }
    hy4_state_pack(g, now);
    if (memcmp(now, before, sizeof(now))) {
        snprintf(why, len, "unwinding the step at %u did not restore the state before it", pos);
        return false;
    }
    if (ds4_session_slice_rewind_token(m, tok) != 0 || g->pos != pos + 1u || m->checkpoint.len != (int)pos + 1) {
        snprintf(why, len, "the step at %u could not be taken again (graph at %u)", pos, g->pos);
        return false;
    }
    hy4_state_pack(g, now);
    if (memcmp(now, after, sizeof(now))) {
        snprintf(why, len, "taking the step at %u again did not restore the state after it", pos);
        return false;
    }
    if (hy4_family_stage_set_position(m, pos - 1u) == 0) {
        snprintf(why, len, "HY4-Flash moved two rows back from %u without the state of either", pos + 1u);
        return false;
    }
    return true;
}

static bool hy4_slice_same_bytes(ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint64_t off, uint64_t n) {
    if (!n) return true;
    uint8_t *x = malloc((size_t)n), *y = malloc((size_t)n);
    const bool same = x && y && ds4_gpu_tensor_read(a, off, x, n) && ds4_gpu_tensor_read(b, off, y, n) &&
                      !memcmp(x, y, (size_t)n);
    free(x);
    free(y);
    return same;
}

static bool hy4_slice_reseat(ds4_session *m, ds4_session *helper, uint32_t k, char *why, size_t len) {
    struct ds4_hy4_graph *g = m->hy4_graph, *h = helper->hy4_graph;
    const uint32_t pos = g->pos;
    const uint64_t pool_row = (uint64_t)HY4_N_INDEXER_HEAD_DIM * sizeof(float);
    uint64_t want_bytes = 0;
    for (uint32_t il = 0; il < k; il++) {
        const uint64_t rows = ds4_hy4_layer_is_sparse(il) || pos < HY4_N_SWA ? pos : HY4_N_SWA;
        want_bytes += rows * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem();
        if (ds4_hy4_layer_is_sparse(il))
            want_bytes += (uint64_t)(pos / HY4_POOL_RATIO) * pool_row + HY4_POOL_CARRY_BYTES;
    }
    const uint64_t bytes = ds4_session_helper_lower_bytes(m, k, 0, pos);
    if (bytes != want_bytes) {
        snprintf(why, len, "a re-seat of rows 0..%u sizes %llu bytes; its window rows and closed pools hold %llu", pos,
                 (unsigned long long)bytes, (unsigned long long)want_bytes);
        return false;
    }
    uint8_t *buf = malloc((size_t)bytes);
    char err[256] = "";
    bool ok = buf && ds4_session_helper_export_lower(m, k, 0, pos, buf, err, sizeof(err)) == 0 &&
              ds4_session_helper_import_lower(helper, k, 0, pos, buf, err, sizeof(err)) == 0;
    free(buf);
    if (!ok) {
        snprintf(why, len, "a re-seat of rows 0..%u did not cross: %s", pos, err);
        return false;
    }
    const uint64_t row_bytes[2] = {(uint64_t)HY4_N_KV_LORA * hy4_kv_elem(), (uint64_t)HY4_N_ROT * hy4_kv_elem()};
    for (uint32_t il = 0; ok && il < k; il++) {
        const ds4_hy4_layer_cache *a = &g->layer[il], *b = &h->layer[il];
        ds4_gpu_tensor *ta[2] = {a->ring_latent, a->ring_rot}, *tb[2] = {b->ring_latent, b->ring_rot};
        const uint32_t n = ds4_hy4_layer_is_sparse(il) || pos < HY4_N_SWA ? pos : HY4_N_SWA;
        const uint32_t slot = (pos - n) % a->ring_rows, tail = slot + n <= a->ring_rows ? n : a->ring_rows - slot;
        for (int t = 0; ok && t < 2; t++)
            ok = hy4_slice_same_bytes(ta[t], tb[t], (uint64_t)slot * row_bytes[t], (uint64_t)tail * row_bytes[t]) &&
                 hy4_slice_same_bytes(ta[t], tb[t], 0, (uint64_t)(n - tail) * row_bytes[t]);
        if (ok && ds4_hy4_layer_is_sparse(il))
            ok = hy4_slice_same_bytes(a->pool, b->pool, 0, (uint64_t)(pos / HY4_POOL_RATIO) * pool_row) &&
                 hy4_slice_same_bytes(a->pool_carry, b->pool_carry, 0, HY4_POOL_CARRY_BYTES);
        if (!ok) snprintf(why, len, "after a re-seat of rows 0..%u the helper's layer %u differs from the main "
                          "session's", pos, il);
    }
    return ok;
}

static bool hy4_slice_seat_check(ds4_session *m, ds4_session *helper, uint32_t k, bool poison, char *why,
                                 size_t len) {
    struct ds4_hy4_graph *h = helper->hy4_graph;
    if (poison) {
        for (uint32_t i = 0; i < HY4_N_PLE_NGRAM - 1u; i++) h->eng_tail[i] = 0x5a5a5a + (int32_t)i;
        h->pos_delta = -77;
        for (uint32_t i = 0; i < 3u; i++) h->open_pos3[i] = 0xa5a5a5u + i;
        h->mrope = true;
        return true;
    }
    uint32_t want[HY4_PAYLOAD_STATE_WORDS], got[HY4_PAYLOAD_STATE_WORDS];
    hy4_state_pack(m->hy4_graph, want);
    hy4_state_pack(h, got);
    for (uint32_t i = 0; i < HY4_PAYLOAD_STATE_WORDS; i++) {
        if (want[i] == got[i]) continue;
        snprintf(why, len, "the seated helper's state word %u is %08x, the main session's %08x", i, got[i], want[i]);
        return false;
    }
    if (!h->valid || h->pos != m->hy4_graph->pos) {
        snprintf(why, len, "the seated helper is %s at %u, the main session at %u", h->valid ? "valid" : "not valid",
                 h->pos, m->hy4_graph->pos);
        return false;
    }
    if (h->layer_start != 0u || h->layer_end + 1u != k || h->layer[k].ring_latent) {
        snprintf(why, len, "the helper's session holds layers %u:%u, not the slice 0:%u", h->layer_start, h->layer_end,
                 k - 1u);
        return false;
    }
    return hy4_slice_reseat(m, helper, k, why, len) && hy4_slice_read_ahead(m, why, len) &&
           hy4_slice_set_position(m, why, len);
}

static bool muse_slice_checkpoint_logits(ds4_engine *e, char *why, size_t len) {
    const uint32_t last = ds4_model_normal_layer_count() - 1u, vocab = (uint32_t)DS4_N_VOCAB;
    const size_t bytes = (size_t)vocab * sizeof(float);
    int tokens[] = {17, 23};
    const ds4_tokens prompt = {.v = tokens, .len = 1}, longer = {.v = tokens, .len = 2};
    ds4_session *s = NULL;
    float *want = malloc(2u * bytes), *external = malloc(bytes);
    FILE *snapshot = tmpfile();
    bool ok = want && external && snapshot && ds4_session_create(&s, e, 256) == 0 &&
              ds4_session_sync(s, &prompt, why, len) == 0;
    if (ok) {
        memcpy(want, s->logits, bytes);
        ok = ds4_session_sync(s, &longer, why, len) == 0;
        if (ok) memcpy(want + vocab, s->logits, bytes);
    }
    for (int mode = 0; ok && mode < 3; mode++) {
        ds4_session_invalidate(s);
        s->logits[0] = FLT_MAX;
        s->logits[vocab - 1u] = FLT_MAX;
        float *out = mode == 2 ? s->logits : mode == 1 ? external : NULL;
        ok = ds4_session_eval_layer_slice(s, tokens, 1, 0, 0, last, NULL, NULL, out != NULL, out, why, len) == 0 &&
             (!out || memcmp(out, want, bytes) == 0);
        if (ok && mode == 0) {
            const uint64_t size = ds4_session_payload_bytes(s);
            ok = size && ds4_session_save_payload(s, snapshot, why, len) == 0;
            for (int extend = 1; ok && extend >= 0; extend--) {
                ok = fseek(snapshot, 0, SEEK_SET) == 0 && ds4_session_load_payload(s, snapshot, size, why, len) == 0 &&
                     ds4_session_pos(s) == prompt.len && s->logits_behind;
                if (ok && extend)
                    ok = ds4_session_sync(s, &longer, why, len) == 0 && ds4_session_sync_start(s) == prompt.len &&
                         memcmp(s->logits, want + vocab, bytes) == 0;
            }
        }
        ok = ok && ds4_session_sync(s, &prompt, why, len) == 0 &&
             ds4_session_sync_start(s) == (mode == 2 ? prompt.len : 0) && memcmp(s->logits, want, bytes) == 0;
        if (!ok && !why[0])
            snprintf(why, len, "stage %s did not preserve its output and exact-prefix logits",
                     mode == 2 ? "session output" : mode == 1 ? "external output" : "checkpoint with no head");
    }
    if (snapshot) fclose(snapshot);
    free(external);
    free(want);
    ds4_session_free(s);
    if (!ok && !why[0]) snprintf(why, len, "the checkpoint logits test could not be set up");
    return ok;
}

static bool slice_checkpoint_logits(ds4_engine *e, char *why, size_t len) {
    const uint32_t last = ds4_model_normal_layer_count() - 1u;
    const int vocab = ds4_engine_vocab_size(e);
    const size_t bytes = (size_t)vocab * sizeof(float);
    int tokens[] = {17, 23};
    const ds4_tokens prefix = {.v = tokens, .len = 1}, prompt = {.v = tokens, .len = 2};
    ds4_session *s = NULL;
    float *want = malloc(2u * bytes), *got = malloc(bytes);
    FILE *snapshot = tmpfile();
    bool ok = want && got && snapshot && ds4_session_create(&s, e, 256) == 0 &&
        ds4_session_sync(s, &prefix, why, len) == 0 && ds4_session_copy_logits(s, want, vocab) == vocab;
    if (ok) {
        ds4_session_invalidate(s);
        ok = ds4_session_eval_layer_slice(s, tokens, 1, 0, 0, last, NULL, NULL,
                                          true, s->logits, why, len) == 0 &&
            ds4_session_sync(s, &prefix, why, len) == 0 && ds4_session_sync_start(s) == prefix.len &&
            ds4_session_sync(s, &prompt, why, len) == 0 && ds4_session_copy_logits(s, want + vocab, vocab) == vocab;
    }
    if (ok) {
        ds4_session_invalidate(s);
        memcpy(s->logits, want + vocab, bytes);
        ok = ds4_session_eval_layer_slice(s, tokens, 1, 0, 0, last, NULL, NULL,
                                          false, NULL, why, len) == 0 &&
            ds4_session_copy_logits(s, got, vocab) == 0;
    }
    const uint64_t size = ok ? ds4_session_payload_bytes(s) : 0;
    ok = ok && size && ds4_session_save_payload(s, snapshot, why, len) == 0;
    for (int format = 0; ok && format < 2; format++) {
        const long offset = (long)((DS4_SESSION_PAYLOAD_U32_FIELDS + (uint32_t)prefix.len) * sizeof(uint32_t));
        uint32_t bits = 0;
        ok = fseek(snapshot, offset, SEEK_SET) == 0;
        if (ok && format == 0) ok = fread(&bits, sizeof(bits), 1, snapshot) == 1 && bits == 0x7fc00000u;
        if (ok && format == 1) {
            uint32_t legacy[256];
            for (size_t i = 0; i < sizeof(legacy) / sizeof(*legacy); i++) legacy[i] = 0xff7fffffu;
            for (int left = vocab; ok && left > 0;) {
                const int n = left < 256 ? left : 256;
                ok = fwrite(legacy, sizeof(*legacy), (size_t)n, snapshot) == (size_t)n;
                left -= n;
            }
        }
        for (int extend = 0; ok && extend < 2; extend++) {
            ok = fseek(snapshot, 0, SEEK_SET) == 0 &&
                ds4_session_load_payload(s, snapshot, size, why, len) == 0 &&
                ds4_session_pos(s) == prefix.len && ds4_session_copy_logits(s, got, vocab) == 0 &&
                ds4_session_sync(s, extend ? &prompt : &prefix, why, len) == 0 &&
                ds4_session_sync_start(s) == (extend ? prefix.len : 0) &&
                ds4_session_copy_logits(s, got, vocab) == vocab && !memcmp(got, want + extend * vocab, bytes);
            if (!ok && !why[0])
                snprintf(why, len, "%s checkpoint did not %s", format ? "legacy" : "new",
                         extend ? "reuse its prefix for a suffix" : "rebuild an exact prompt");
        }
    }
    if (snapshot) fclose(snapshot);
    free(want);
    free(got);
    ds4_session_free(s);
    if (!ok && !why[0]) snprintf(why, len, "could not save a no-head checkpoint and read its marker");
    return ok;
}

static bool slice_checkpoint_batch_logits(ds4_engine *e, char *why, size_t len) {
    const uint32_t last = ds4_model_normal_layer_count() - 1u;
    const int vocab = ds4_engine_vocab_size(e);
    const size_t bytes = (size_t)vocab * sizeof(float);
    const bool qwen = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_QWEN4_EXP;
    const bool shared = e->share_session_prefill_workspace;
    int tokens[2][3] = {{17, 23}, {31, 37, 41}};
    ds4_decode_item items[2] = {{.token = 23}, {.token = 41}};
    float *want = malloc(2u * bytes), *got = malloc(bytes);
    int tops[2];
    if (qwen) e->share_session_prefill_workspace = true;
    bool ok = want && got;
    for (int i = 0; ok && i < 2; i++)
        ok = ds4_session_create(&items[i].session, e, 256) == 0;
    for (int head = 1; ok && head >= 0; head--) {
        for (int i = 0; ok && i < 2; i++) {
            ds4_session *s = items[i].session;
            ds4_session_invalidate(s);
            ok = ds4_session_eval_layer_slice(s, tokens[i], (uint32_t)i + 1u, 0, 0, last, NULL, NULL,
                                              head != 0, head ? s->logits : NULL, why, len) == 0 &&
                 ds4_session_pos(s) == i + 1 &&
                 ds4_session_copy_logits(s, got, vocab) == (head ? vocab : 0);
            if (!head) memset(s->logits, 0, bytes);
            if (!ok && !why[0]) snprintf(why, len, "slot %d did not reach the %s checkpoint", i,
                                          head ? "scored" : "headless");
        }
        if (ok && !qwen && !glm53_graph_native_session_batch_supported(items, 2)) {
            snprintf(why, len, "GLM would use per-slot encoding, not native rows");
            ok = false;
        }
        if (ok && ds4_sessions_eval_batch_rows(items, 2, why, len) != 0) {
            if (!why[0]) snprintf(why, len, "native decode rows were refused");
            ok = false;
        }
        for (int i = 0; ok && i < 2; i++) {
            ds4_session *s = items[i].session;
            float *row = want + (size_t)i * vocab;
            const int top = ds4_session_argmax(s);
            ok = ds4_session_pos(s) == i + 2 && s->checkpoint.v[i + 1] == items[i].token &&
                 ds4_session_copy_logits(s, head ? row : got, vocab) == vocab && top >= 0;
            if (head) tops[i] = top;
            else ok = ok && top == tops[i] && memcmp(got, row, bytes) == 0;
            if (!ok) snprintf(why, len, "slot %d did not publish the expected scores after the %s decode", i,
                              head ? "scored" : "headless");
        }
    }
    if (ok && memcmp(want, want + vocab, bytes) == 0) {
        snprintf(why, len, "both slots produced the same reference scores");
        ok = false;
    }
    for (int i = 0; i < 2; i++) ds4_session_free(items[i].session);
    e->share_session_prefill_workspace = shared;
    free(want);
    free(got);
    if (!ok && !why[0]) snprintf(why, len, "the two checkpoint batch slots could not be created");
    return ok;
}

static bool glm53_pipeline_mtp_split(ds4_engine *e, const uint32_t *starts, const uint32_t *ends,
                                     uint32_t stages, const int *prompt, uint32_t n_prompt,
                                     const int *ref_toks, const float *ref_logits, uint32_t n_gen,
                                     char *why, size_t len) {
    const bool saved_mtp = e->glm_mtp;
    const ds4_distributed_options saved_dist = e->distributed;
    const int vocab = ds4_engine_vocab_size(e);
    const uint64_t hc_vals = ds4_engine_hidden_f32_values(e);
    ds4_session *s[3] = {0};
    float *h[2] = {0};
    float *rows_logits = malloc((size_t)(DS4_GLM_MTP_CHAIN_MAX + 1u) * (size_t)vocab * sizeof(float));
    bool ok = stages >= 2u && stages <= 3u && rows_logits != NULL;
    e->glm_mtp = true;
    for (uint32_t i = 0; ok && i < stages; i++) {
        e->distributed = (ds4_distributed_options){
            .role = DS4_DISTRIBUTED_WORKER,
            .layers = { .start = starts[i], .end = ends[i], .has_output = i + 1u == stages, .set = true },
        };
        ok = ds4_session_create(&s[i], e, 256) == 0;
        if (!ok) snprintf(why, len, "stage %u (%u:%u) could not be created", i, starts[i], ends[i]);
    }
    e->distributed = saved_dist;
    for (uint32_t i = 0; ok && i < stages; i++) {
        const bool want_drafts = i + 1u == stages;
        if (!ds4_session_stage_spec_ready(s[i]) || ds4_session_stage_spec_drafts(s[i]) != want_drafts) {
            snprintf(why, len, "stage %u (%u:%u) ready=%d drafts=%d (expected 1/%d)",
                     i, starts[i], ends[i], ds4_session_stage_spec_ready(s[i]) ? 1 : 0,
                     ds4_session_stage_spec_drafts(s[i]) ? 1 : 0, want_drafts ? 1 : 0);
            ok = false;
        }
    }
    const uint32_t max_rows = n_prompt > (DS4_GLM_MTP_CHAIN_MAX + 1u) ? n_prompt : (DS4_GLM_MTP_CHAIN_MAX + 1u);
    for (uint32_t i = 0; ok && i + 1u < stages; i++) {
        h[i] = malloc((size_t)max_rows * (size_t)hc_vals * sizeof(float));
        if (!h[i]) ok = false;
    }
    for (uint32_t i = 0; ok && i < stages; i++) {
        const bool last = i + 1u == stages;
        if (ds4_session_eval_layer_slice(s[i], prompt, n_prompt, 0, starts[i], ends[i],
                                         i ? h[i - 1u] : NULL, last ? NULL : h[i],
                                         last, last ? rows_logits : NULL, why, len) != 0) {
            ok = false;
        }
    }
    int cur = -1;
    if (ok) {
        int best = 0;
        for (int v = 1; v < vocab; v++) if (rows_logits[v] > rows_logits[best]) best = v;
        cur = best;
        if (cur != ref_toks[0]) {
            snprintf(why, len, "N=%u prefill argmax %d != ref %d", stages, cur, ref_toks[0]);
            ok = false;
        }
    }
    int drafts[DS4_SPEC_PIPE_MAX_DRAFTS] = {0};
    uint32_t n_drafts = 0;
    uint32_t pos = n_prompt;
    uint32_t produced = 0;
    bool saw_verify = false, saw_rollback = false, injected_bad = false;
    while (ok && produced < n_gen) {
        const uint32_t left = n_gen - produced;
        uint32_t T = 1u + n_drafts;
        if (T > left) T = left;
        int toks[DS4_GLM_MTP_CHAIN_MAX + 1u];
        toks[0] = cur;
        for (uint32_t r = 1; r < T; r++) toks[r] = drafts[r - 1u];
        if (T >= 2u && !injected_bad && produced >= 2u) {
            toks[1] = (toks[1] + 1) % vocab;
            injected_bad = true;
        }
        uint32_t keep = 1u;
        int parent = -1;
        if (T == 1u) {
            for (uint32_t i = 0; ok && i < stages; i++) {
                const bool last = i + 1u == stages;
                if (ds4_session_eval_layer_slice(s[i], toks, 1u, pos, starts[i], ends[i],
                                                 i ? h[i - 1u] : NULL, last ? NULL : h[i],
                                                 last, last ? rows_logits : NULL, why, len) != 0) {
                    ok = false;
                }
            }
            if (ok) {
                int best = 0;
                for (int v = 1; v < vocab; v++) if (rows_logits[v] > rows_logits[best]) best = v;
                parent = best;
                n_drafts = 0;
                if (ds4_session_stage_spec_draft(s[stages - 1u], pos, toks, 1u, parent,
                                                 drafts, &n_drafts, why, len) != 0 || n_drafts == 0u) {
                    if (!why[0]) snprintf(why, len, "N=%u plain step drafted 0 tokens", stages);
                    ok = false;
                }
            }
        } else {
            saw_verify = true;
            for (uint32_t i = 0; ok && i < stages; i++) {
                const bool last = i + 1u == stages;
                ds4_session_set_dist_verify_rows(s[i], T);
                const int rc = ds4_session_eval_layer_slice(s[i], toks, T, pos, starts[i], ends[i],
                                                            i ? h[i - 1u] : NULL, last ? NULL : h[i],
                                                            last, last ? rows_logits : NULL, why, len);
                ds4_session_set_dist_verify_rows(s[i], 0);
                if (rc != 0) ok = false;
            }
            if (ok) {
                uint32_t a = 0;
                while (a + 1u < T) {
                    const float *row = rows_logits + (size_t)a * (size_t)vocab;
                    int best = 0;
                    for (int v = 1; v < vocab; v++) if (row[v] > row[best]) best = v;
                    if (toks[a + 1u] != best) break;
                    a++;
                }
                keep = a + 1u;
                if (keep < T) saw_rollback = true;
                const float *kept_row = rows_logits + (size_t)a * (size_t)vocab;
                int best = 0;
                for (int v = 1; v < vocab; v++) if (kept_row[v] > kept_row[best]) best = v;
                parent = best;
                for (uint32_t i = 0; ok && i < stages; i++) {
                    if (ds4_session_stage_spec_commit(s[i], pos, toks, keep, T, why, len) != 0) ok = false;
                }
                if (ok) {
                    n_drafts = 0;
                    if (ds4_session_stage_spec_draft(s[stages - 1u], pos, toks, keep, parent,
                                                     drafts, &n_drafts, why, len) != 0 || n_drafts == 0u) {
                        if (!why[0]) snprintf(why, len, "N=%u verify step drafted 0 tokens", stages);
                        ok = false;
                    }
                }
            }
        }
        for (uint32_t r = 0; ok && r < keep; r++) {
            if (toks[r] != ref_toks[produced + r]) {
                snprintf(why, len, "N=%u token %u was %d, ref %d", stages, produced + r,
                         toks[r], ref_toks[produced + r]);
                ok = false;
            }
        }
        if (ok && produced + keep == n_gen) {
            const float *last_row = T == 1u ? rows_logits : rows_logits + (size_t)(keep - 1u) * (size_t)vocab;
            if (memcmp(last_row, ref_logits, (size_t)vocab * sizeof(float)) != 0) {
                snprintf(why, len, "N=%u final logits diverged from whole-model reference", stages);
                ok = false;
            }
        }
        pos += keep;
        produced += keep;
        cur = parent;
    }
    if (ok && (!saw_verify || !saw_rollback)) {
        snprintf(why, len, "N=%u did not cover both verify (%d) and rollback (%d)",
                 stages, saw_verify ? 1 : 0, saw_rollback ? 1 : 0);
        ok = false;
    }
    for (uint32_t i = 0; i < stages; i++) ds4_session_free(s[i]);
    for (uint32_t i = 0; i + 1u < stages; i++) free(h[i]);
    free(rows_logits);
    e->glm_mtp = saved_mtp;
    return ok;
}

static bool glm53_pipeline_mtp_check(ds4_engine *e, char *why, size_t len) {
    const uint32_t n_prompt = 24u, n_gen = 12u;
    const int vocab = ds4_engine_vocab_size(e);
    int prompt[24];
    for (uint32_t i = 0; i < n_prompt; i++)
        prompt[i] = 1000 + (int)((i * 2654435761u) % (uint32_t)(vocab / 2));
    ds4_session *ref = NULL;
    float *ref_logits = malloc((size_t)vocab * sizeof(float));
    int ref_toks[12] = {0};
    bool ok = ref_logits != NULL && ds4_session_create(&ref, e, 256) == 0;
    const ds4_tokens p = { .v = prompt, .len = (int)n_prompt };
    if (ok && ds4_session_sync(ref, &p, why, len) != 0) ok = false;
    int cur = ok ? ds4_session_argmax(ref) : -1;
    for (uint32_t g = 0; ok && g < n_gen; g++) {
        ref_toks[g] = cur;
        if (ds4_session_eval(ref, cur, why, len) != 0) ok = false;
        else cur = ds4_session_argmax(ref);
    }
    if (ok) memcpy(ref_logits, ref->logits, (size_t)vocab * sizeof(float));
    ds4_session_free(ref);
    const uint32_t last = ds4_model_normal_layer_count() - 1u;
    const uint32_t mid = last / 2u;
    const uint32_t t1 = last / 3u, t2 = (2u * last) / 3u;
    const uint32_t s2[2] = { 0u, mid + 1u }, e2[2] = { mid, last };
    const uint32_t s3[3] = { 0u, t1 + 1u, t2 + 1u }, e3[3] = { t1, t2, last };
    if (ok) ok = glm53_pipeline_mtp_split(e, s2, e2, 2u, prompt, n_prompt, ref_toks, ref_logits, n_gen, why, len);
    if (ok) ok = glm53_pipeline_mtp_split(e, s3, e3, 3u, prompt, n_prompt, ref_toks, ref_logits, n_gen, why, len);
    free(ref_logits);
    return ok;
}

static bool glm53_sliced_open_mtp_check(const char *path, uint32_t last, char *why, size_t len) {
    for (int want = 0; want < 2; want++) {
        ds4_engine_options opt = {
            .model_path = path,
            .backend = DS4_BACKEND_METAL,
            .context_size = 256,
            .power_percent = 100,
            .glm_mtp = want != 0,
            .distributed = {
                .role = DS4_DISTRIBUTED_WORKER,
                .layers = { .start = last, .end = last, .has_output = true, .set = true },
            },
        };
        ds4_engine *he = NULL;
        if (ds4_engine_open(&he, &opt) != 0 || !he) {
            snprintf(why, len, "sliced head open (mtp=%d) failed", want);
            return false;
        }
        const bool bound = he->weights.bound_nextn;
        const bool mapped = he->weights.map_token_embd;
        ds4_session *hs = NULL;
        bool ok = bound == (want != 0) && mapped == (want != 0) && ds4_session_create(&hs, he, 256) == 0 &&
                  ds4_session_stage_spec_ready(hs) == (want != 0) &&
                  ds4_session_stage_spec_drafts(hs) == (want != 0);
        if (!ok) {
            snprintf(why, len, "sliced head mtp=%d bound_nextn=%d map_token_embd=%d ready=%d drafts=%d",
                     want, bound ? 1 : 0, mapped ? 1 : 0,
                     hs && ds4_session_stage_spec_ready(hs) ? 1 : 0,
                     hs && ds4_session_stage_spec_drafts(hs) ? 1 : 0);
        }
        ds4_session_free(hs);
        ds4_engine_close(he);
        if (!ok) return false;
    }
    return true;
}

static uint32_t qwen4_slice_layer_tag(uint32_t il) {
    return (ds4_qwen4_layer_is_linear(il) ? 1u : 0u) |
           (ds4_qwen4_layer_is_ple(il) ? 2u : 0u) |
           (il < DS4_N_LEADING_DENSE ? 4u : 0u);
}

static uint32_t qwen4_slice_cut_tag(uint32_t k) {
    return (qwen4_slice_layer_tag(k - 1u) << 4) | qwen4_slice_layer_tag(k);
}

static uint32_t glm_slice_layer_tag(uint32_t il) {
    return (ds4_glm53_layer_is_kda(il) ? 1u : 0u) |
           (il < DS4_N_LEADING_DENSE ? 2u : 0u);
}

static uint32_t glm_slice_cut_tag(uint32_t k) {
    return (glm_slice_layer_tag(k - 1u) << 4) | glm_slice_layer_tag(k);
}

static uint32_t muse_slice_layer_tag(uint32_t il) {
    return ds4_muse_layer_is_sliding(il) ? 1u : 0u;
}

static uint32_t muse_slice_cut_tag(uint32_t k) {
    return (muse_slice_layer_tag(k - 1u) << 4) | muse_slice_layer_tag(k);
}

static uint32_t hy4_slice_layer_tag(uint32_t il) {
    return (ds4_hy4_layer_is_sparse(il) ? 1u : 0u) |
           (ds4_hy4_layer_has_engram(il) ? 2u : 0u) |
           (il < HY4_N_LEADING_DENSE ? 4u : 0u);
}

static uint32_t hy4_slice_cut_tag(uint32_t k) {
    return (hy4_slice_layer_tag(k - 1u) << 4) | hy4_slice_layer_tag(k);
}

static const struct {
    const char *arg;
    ds4_model_family family;
    slice_family f;
} slice_families[] = {
    {"qwen4", DS4_MODEL_FAMILY_QWEN4_EXP, {.name = "Qwen3.8", .lists = qwen4_slice_lists,
        .bound = slice_lower_bound, .place = qwen4_slice_place, .whole = qwen4_slice_whole,
        .cut_tag = qwen4_slice_cut_tag}},
    {"glm53", DS4_MODEL_FAMILY_GLM_DSA, {.name = "GLM-5.3 Flash", .lists = glm_slice_lists,
        .bound = slice_lower_bound, .place = glm_slice_place, .whole = glm_slice_whole,
        .cut_tag = glm_slice_cut_tag}},
    {"muse", DS4_MODEL_FAMILY_MUSE_SPARK, {.name = "Muse Spark", .lists = muse_slice_lists,
        .bound = slice_lower_bound, .place = muse_slice_place, .whole = muse_slice_whole,
        .cut_tag = muse_slice_cut_tag}},
    {"hy4", DS4_MODEL_FAMILY_HY4, {.name = "HY4-Flash", .lists = hy4_slice_lists,
        .bound = slice_lower_bound, .place = hy4_slice_place, .whole = hy4_slice_whole,
        .seat_check = hy4_slice_seat_check, .cut_tag = hy4_slice_cut_tag}},
};

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "hy4-hello")) return hy4_hello_formats() ? 0 : 1;
    size_t which = sizeof(slice_families) / sizeof(*slice_families);
    for (size_t i = 0; argc == 3 && i < sizeof(slice_families) / sizeof(*slice_families); i++)
        if (!strcmp(argv[1], slice_families[i].arg)) which = i;
    if (which == sizeof(slice_families) / sizeof(*slice_families)) {
        fprintf(stderr, "usage: %s qwen4|glm53|muse|hy4 MODEL\n       %s hy4-hello\n", argv[0], argv[0]);
        return 2;
    }
    ds4_engine *e = slice_engine(argv[2]);
    if (!e) {
        printf("FAIL %s slice: %s could not be opened\n", slice_families[which].f.name, argv[2]);
        return 1;
    }
    if (DS4_MODEL_FAMILY != slice_families[which].family) {
        printf("FAIL %s slice: %s is another family's model\n", slice_families[which].f.name, argv[2]);
        ds4_engine_close(e);
        return 1;
    }
    const uint32_t layers = ds4_model_normal_layer_count();
    char why[512] = "";
    if (!frame_images(e, why, sizeof(why))) {
        printf("FAIL %s Co-Prefill IMAGES frame: %s\n", slice_families[which].f.name, why);
        ds4_engine_close(e);
        return 1;
    }
    printf("%s Co-Prefill IMAGES frame: two of three images crossed with their rows, the same set was not resent, "
           "an empty table cleared the helper: PASS\n", slice_families[which].f.name);
    const bool hy4 = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_HY4;
    if (!slice_images_helped(e, hy4, why, sizeof(why))) {
        printf("FAIL %s Co-Prefill image routing: %s\n", slice_families[which].f.name, why);
        ds4_engine_close(e);
        return 1;
    }
    printf("%s Co-Prefill image routing: a text prompt reaches the helper, an image prompt %s: PASS\n",
           slice_families[which].f.name, hy4 ? "does too" : "runs with no helper");
    if (!slice_carried_dropped(e, why, sizeof(why))) {
        printf("FAIL %s Co-Prefill carried rows: %s\n", slice_families[which].f.name, why);
        ds4_engine_close(e);
        return 1;
    }
    printf("%s Co-Prefill carried rows: a prefill that fails before its carried chunk and a graph reset leave none: "
           "PASS\n", slice_families[which].f.name);
    if (DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_MUSE_SPARK) {
        if (!muse_slice_checkpoint_logits(e, why, sizeof(why))) {
            printf("FAIL Muse Spark Co-Prefill checkpoint logits: %s\n", why);
            ds4_engine_close(e);
            return 1;
        }
        puts("Muse Spark Co-Prefill checkpoint logits: no-head, external and session-owned stage outputs: PASS");
    }
    const bool checkpoint_batches = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_QWEN4_EXP ||
                                    DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA;
    if (checkpoint_batches) {
        if (!slice_checkpoint_logits(e, why, sizeof(why))) {
            printf("FAIL %s Co-Prefill checkpoint logits: %s\n", slice_families[which].f.name, why);
            ds4_engine_close(e);
            return 1;
        }
        printf("%s Co-Prefill checkpoint logits: new and legacy markers, exact replay and suffix reuse: PASS\n",
               slice_families[which].f.name);
    }
    if (hy4 && !image_helped_matches(e, why, sizeof(why))) {
        printf("FAIL %s Co-Prefill image prompt: %s\n", slice_families[which].f.name, why);
        ds4_engine_close(e);
        return 1;
    }
    if (hy4)
        printf("%s Co-Prefill image prompt: helped, an image across the chunk boundary gives the same logits bit for "
               "bit as alone: PASS\n", slice_families[which].f.name);
    const int rc = layers < 2u ? 1 : slice_family_run(&slice_families[which].f, e, 1u, layers - 1u);
    if (layers < 2u) printf("FAIL %s slice: the model has %u layers\n", slice_families[which].f.name, layers);
    if (rc == 0 && checkpoint_batches) {
        if (!slice_checkpoint_batch_logits(e, why, sizeof(why))) {
            printf("FAIL %s Co-Prefill checkpoint batch logits: %s\n", slice_families[which].f.name, why);
            ds4_engine_close(e);
            return 1;
        }
        printf("%s Co-Prefill checkpoint batch logits: two headless slots publish their native decode scores: PASS\n",
               slice_families[which].f.name);
    }
    const bool check_glm53_sliced = rc == 0 && DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA && ds4_model_is_glm53();
    if (check_glm53_sliced) {
        if (!glm53_pipeline_mtp_check(e, why, sizeof(why))) {
            printf("FAIL GLM-5.3 Flash pipeline MTP: %s\n", why);
            ds4_engine_close(e);
            return 1;
        }
        puts("GLM-5.3 Flash pipeline MTP: 2-stage and 3-stage verify, rollback and logits match whole model bit for bit: PASS");
    }
    ds4_engine_close(e);
    if (check_glm53_sliced) {
        if (!glm53_sliced_open_mtp_check(argv[2], layers - 1u, why, sizeof(why))) {
            printf("FAIL GLM-5.3 Flash sliced head MTP open: %s\n", why);
            return 1;
        }
        puts("GLM-5.3 Flash sliced head MTP open: nextn and token_embd bind and map only when MTP is on: PASS");
    }
    return rc;
}
