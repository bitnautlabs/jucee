#include "../ds4_unity.c"
#include "model_header.h"
#include <math.h>

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_sym(uint32_t *state, float scale) {
    return ((float)(xorshift32(state) & 0xffffu) / 32767.5f - 1.0f) * scale;
}

static int check_acorr_kernel(void) {
    const uint32_t H = 64, D = 512, STRIDE = 16;
    const float scale = 1.0f / sqrtf(256.0f);
    uint32_t rng = 0x53d1f201u;

    const size_t hd_n = (size_t)H * D;
    const size_t blk_n = (size_t)GLM_DFLY_BLOCK * D;
    const size_t bias_n = (size_t)H * STRIDE;
    float *ctx_init = calloc(hd_n, sizeof(float));
    float *q_abs = calloc(hd_n, sizeof(float));
    float *blks = calloc(blk_n, sizeof(float));
    float *glog = calloc(H, sizeof(float));
    float *weights = calloc(2u * bias_n + H, sizeof(float));
    float *got = calloc(hd_n, sizeof(float));
    float *ref = calloc(hd_n, sizeof(float));
    if (!ctx_init || !q_abs || !blks || !glog || !weights || !got || !ref) return 1;

    float *gbias = weights;
    float *rbias = weights + bias_n;
    float *sink = weights + 2u * bias_n;
    for (size_t i = 0; i < hd_n; i++) {
        ctx_init[i] = rand_sym(&rng, 0.5f);
        q_abs[i] = rand_sym(&rng, 0.4f);
    }
    for (size_t i = 0; i < blk_n; i++) blks[i] = rand_sym(&rng, 0.4f);
    for (uint32_t h = 0; h < H; h++) {
        glog[h] = rand_sym(&rng, 1.5f);
        sink[h] = rand_sym(&rng, 2.0f);
        for (uint32_t s = 0; s < STRIDE; s++) {
            gbias[h * STRIDE + s] = rand_sym(&rng, 0.8f);
            rbias[h * STRIDE + s] = rand_sym(&rng, 1.2f);
        }
    }

    const uint64_t w_bytes = (uint64_t)(2u * bias_n + H) * sizeof(float);
    const uint64_t gb_off = 0;
    const uint64_t rb_off = (uint64_t)bias_n * sizeof(float);
    const uint64_t sk_off = (uint64_t)(2u * bias_n) * sizeof(float);

    ds4_gpu_tensor *t_ctx = ds4_gpu_tensor_alloc(hd_n * sizeof(float));
    ds4_gpu_tensor *t_q = ds4_gpu_tensor_alloc(hd_n * sizeof(float));
    ds4_gpu_tensor *t_blk = ds4_gpu_tensor_alloc(blk_n * sizeof(float));
    ds4_gpu_tensor *t_gl = ds4_gpu_tensor_alloc(H * sizeof(float));
    if (!t_ctx || !t_q || !t_blk || !t_gl) return 1;
    if (!ds4_gpu_tensor_write(t_q, 0, q_abs, hd_n * sizeof(float)) ||
        !ds4_gpu_tensor_write(t_blk, 0, blks, blk_n * sizeof(float)) ||
        !ds4_gpu_tensor_write(t_gl, 0, glog, H * sizeof(float)))
        return 1;

    int failures = 0;
    float max_err = 0.0f;
    for (uint32_t slot = 1u; slot < GLM_DFLY_BLOCK; slot++) {
        if (!ds4_gpu_tensor_fill_f32(t_ctx, NAN, (uint32_t)hd_n) ||
            !ds4_gpu_tensor_write(t_ctx, 0, ctx_init, hd_n * sizeof(float))) {
            fprintf(stderr, "FAIL acorr slot %u: poison/write failed\n", slot);
            return 1;
        }
        if (!ds4_gpu_glm53_dfly_acorr_block_add_tensor(
                t_ctx, t_q, t_blk, t_gl, weights, w_bytes, gb_off, rb_off, sk_off,
                H, D, slot, STRIDE, scale)) {
            fprintf(stderr, "FAIL acorr slot %u: kernel launch failed\n", slot);
            return 1;
        }
        if (!ds4_gpu_tensor_read(t_ctx, 0, got, hd_n * sizeof(float))) {
            fprintf(stderr, "FAIL acorr slot %u: readback failed\n", slot);
            return 1;
        }
        for (uint32_t h = 0; h < H; h++) {
            double logits[16];
            double m = (double)sink[h];
            for (uint32_t k = 0; k <= slot; k++) {
                double dot = 0.0;
                for (uint32_t j = 0; j < D; j++)
                    dot += (double)q_abs[h * D + j] * (double)blks[k * D + j];
                logits[k] = dot * (double)scale + (double)rbias[h * STRIDE + (slot - k)];
                if (logits[k] > m) m = logits[k];
            }
            double denom = exp((double)sink[h] - m);
            double w[16];
            for (uint32_t k = 0; k <= slot; k++) {
                w[k] = exp(logits[k] - m);
                denom += w[k];
            }
            const double g = tanh((double)glog[h] + (double)gbias[h * STRIDE + slot]);
            for (uint32_t j = 0; j < D; j++) {
                double acc = 0.0;
                for (uint32_t k = 0; k <= slot; k++) acc += (w[k] / denom) * (double)blks[k * D + j];
                ref[h * D + j] = (float)((double)ctx_init[h * D + j] + g * acc);
            }
        }
        for (size_t i = 0; i < hd_n; i++) {
            const float err = fabsf(got[i] - ref[i]);
            if (!isfinite(got[i]) || err > 1e-5f) {
                fprintf(stderr, "FAIL acorr slot %u idx %zu: got=%g ref=%g err=%g\n",
                        slot, i, got[i], ref[i], err);
                failures++;
                break;
            }
            if (err > max_err) max_err = err;
        }
    }
    ds4_gpu_tensor_free(t_gl);
    ds4_gpu_tensor_free(t_blk);
    ds4_gpu_tensor_free(t_q);
    ds4_gpu_tensor_free(t_ctx);
    free(ref);
    free(got);
    free(weights);
    free(glog);
    free(blks);
    free(q_abs);
    free(ctx_init);
    printf("{\"acorr_kernel_max_err\":%.3e,\"failures\":%d}\n", (double)max_err, failures);
    return failures ? 1 : 0;
}

static int check_pipe_cost_pick(void) {
    struct glm_dfly_state df;
    memset(&df, 0, sizeof(df));
    if (glm_dfly_pipe_cost_pick(&df, 5u) != 2u) {
        fprintf(stderr, "FAIL pipe_cost_pick: cold probe with most=5 should start at d=2\n");
        return 1;
    }
    memset(&df, 0, sizeof(df));
    if (glm_dfly_pipe_cost_pick(&df, 1u) != 1u) {
        fprintf(stderr, "FAIL pipe_cost_pick: cold probe with most=1 should start at d=1\n");
        return 1;
    }
    memset(&df, 0, sizeof(df));
    glm_dfly_pipe_cost_init(&df);
    for (uint32_t j = 0; j < GLM_DFLY_MAX_BLOCK; j++) df.pipe_p[j] = 0.5;
    df.pipe_ms[2] = 10.0;
    df.pipe_ms[3] = 20.0;
    for (uint32_t c = 1u; c <= 16u; c++) {
        const uint32_t got = glm_dfly_pipe_cost_pick(&df, 5u);
        const uint32_t want = (c % 8u == 0u) ? 3u : 2u;
        if (got != want) {
            fprintf(stderr, "FAIL pipe_cost_pick: cycle %u best_d=2 got=%u want=%u\n", c, got, want);
            return 1;
        }
    }
    memset(&df, 0, sizeof(df));
    glm_dfly_pipe_cost_init(&df);
    for (uint32_t j = 0; j < GLM_DFLY_MAX_BLOCK; j++) df.pipe_p[j] = 0.8;
    df.pipe_ms[2] = 10.0;
    df.pipe_ms[3] = 11.0;
    df.pipe_ms[4] = 30.0;
    for (uint32_t c = 1u; c <= 16u; c++) {
        const uint32_t got = glm_dfly_pipe_cost_pick(&df, 5u);
        const uint32_t want = (c % 8u == 0u) ? 4u : (c % 8u == 4u) ? 2u : 3u;
        if (got != want) {
            fprintf(stderr, "FAIL pipe_cost_pick: cycle %u best_d=3 got=%u want=%u\n", c, got, want);
            return 1;
        }
    }
    printf("{\"pipe_cost_pick\":\"ok\"}\n");
    return 0;
}

static int check_dfly_switches(void) {
    const char *vars[] = {
        "DS4_GLM_DFLY_CONF", "DS4_GLM_DFLY_CONF_KEEP", "DS4_GLM_DFLY_GPU_STOP",
        "DS4_GLM_DFLY_ADAPT_ROWS", "DS4_GLM_DFLY_FULL_DEPTH",
        "DS4_GLM_DFLY2_HELD", "DS4_GLM_DFLY2_DRAFT_HEAD_Q4",
    };
    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) unsetenv(vars[i]);

    int fail = 0;
    if (fabsf(glm_dfly_conf_tau() - 0.55f) > 1e-6f) { fprintf(stderr, "FAIL default conf_tau\n"); fail++; }
    if (fabsf(glm_dfly_conf_keep_tau(0.55f) - 0.30f) > 1e-6f) { fprintf(stderr, "FAIL default keep_tau\n"); fail++; }
    if (fabsf(glm_dfly_conf_keep_tau(0.20f) - 0.20f) > 1e-6f) { fprintf(stderr, "FAIL clamped keep_tau\n"); fail++; }
    if (!glm_dfly_full_depth_on()) { fprintf(stderr, "FAIL default full_depth\n"); fail++; }
    if (!glm_dfly_held_on()) { fprintf(stderr, "FAIL default held=1\n"); fail++; }
    if (glm_dfly_draft_head_mode() != 1u) { fprintf(stderr, "FAIL default draft_head_mode\n"); fail++; }
    if (!glm_dfly_gpu_stop_on() || !glm_dfly_adapt_rows_on()) { fprintf(stderr, "FAIL default gpu_stop/adapt\n"); fail++; }

    setenv("DS4_GLM_DFLY2_HELD", "0", 1);
    if (glm_dfly_held_on()) { fprintf(stderr, "FAIL explicit held=0\n"); fail++; }
    unsetenv("DS4_GLM_DFLY2_HELD");

    setenv("DS4_GLM_DFLY_CONF", "0", 1);
    if (glm_dfly_conf_tau() != 0.0f) { fprintf(stderr, "FAIL conf_tau=0\n"); fail++; }
    if (!glm_dfly_held_on()) { fprintf(stderr, "FAIL conf=0 keeps held\n"); fail++; }
    if (glm_dfly_full_depth_on()) { fprintf(stderr, "FAIL conf=0 restores full_depth=0\n"); fail++; }
    setenv("DS4_GLM_DFLY_FULL_DEPTH", "1", 1);
    if (!glm_dfly_full_depth_on()) { fprintf(stderr, "FAIL explicit full_depth=1 with conf=0\n"); fail++; }
    unsetenv("DS4_GLM_DFLY_FULL_DEPTH");
    unsetenv("DS4_GLM_DFLY_CONF");

    setenv("DS4_GLM_DFLY_CONF_KEEP", "0.15", 1);
    setenv("DS4_GLM_DFLY2_HELD", "1", 1);
    setenv("DS4_GLM_DFLY_GPU_STOP", "0", 1);
    setenv("DS4_GLM_DFLY_ADAPT_ROWS", "0", 1);
    setenv("DS4_GLM_DFLY_FULL_DEPTH", "0", 1);
    setenv("DS4_GLM_DFLY2_DRAFT_HEAD_Q4", "2", 1);
    if (fabsf(glm_dfly_conf_keep_tau(0.55f) - 0.15f) > 1e-6f) { fprintf(stderr, "FAIL keep_tau=0.15\n"); fail++; }
    if (!glm_dfly_held_on()) { fprintf(stderr, "FAIL explicit held=1\n"); fail++; }
    if (glm_dfly_gpu_stop_on() || glm_dfly_adapt_rows_on()) { fprintf(stderr, "FAIL gpu_stop=0/adapt=0\n"); fail++; }
    if (glm_dfly_full_depth_on()) { fprintf(stderr, "FAIL explicit full_depth=0\n"); fail++; }
    if (glm_dfly_draft_head_mode() != 2u) { fprintf(stderr, "FAIL draft_head_mode=2\n"); fail++; }

    setenv("DS4_GLM_DFLY2_DRAFT_HEAD_Q4", "0", 1);
    if (glm_dfly_draft_head_mode() != 0u) { fprintf(stderr, "FAIL draft_head_mode=0\n"); fail++; }

    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) unsetenv(vars[i]);
    printf("{\"dfly_switches\":\"%s\"}\n", fail ? "fail" : "ok");
    return fail ? 1 : 0;
}

static int check_sh_join_q4k(void) {
    const uint32_t E = 512u, FE = 256u, MAX_N = 6u;
    const uint64_t row_b = (E / 256u) * 144u;
    const uint64_t mat_b = (uint64_t)FE * row_b;
    const uint64_t w_total = ((2u * mat_b) + 16383u) / 16384u * 16384u;
    uint8_t *w_buf = mmap(NULL, w_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    float *x_host = calloc((size_t)MAX_N * E, sizeof(float));
    float *g_ref = calloc((size_t)MAX_N * FE, sizeof(float));
    float *u_ref = calloc((size_t)MAX_N * FE, sizeof(float));
    float *g_got = calloc((size_t)MAX_N * FE, sizeof(float));
    float *u_got = calloc((size_t)MAX_N * FE, sizeof(float));
    if (w_buf == MAP_FAILED || !x_host || !g_ref || !u_ref || !g_got || !u_got) return 1;
    uint32_t rng = 0x53c50001u;
    for (uint64_t i = 0; i < 2u * mat_b; i++) w_buf[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
    const uint16_t fp16_quarter = 0x3400u;
    const uint16_t fp16_eighth = 0x3000u;
    for (uint64_t b = 0; b < (2u * mat_b) / 144u; b++) {
        uint16_t *h = (uint16_t *)(w_buf + b * 144u);
        h[0] = fp16_quarter;
        h[1] = fp16_eighth;
    }
    for (size_t i = 0; i < (size_t)MAX_N * E; i++) x_host[i] = rand_sym(&rng, 0.5f);
    if (!ds4_gpu_set_model_map(w_buf, w_total)) {
        fprintf(stderr, "FAIL sh_join_q4k: ds4_gpu_set_model_map failed\n");
        munmap(w_buf, w_total);
        return 1;
    }

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)MAX_N * E * sizeof(float));
    ds4_gpu_tensor *tg = ds4_gpu_tensor_alloc((uint64_t)MAX_N * FE * sizeof(float));
    ds4_gpu_tensor *tu = ds4_gpu_tensor_alloc((uint64_t)MAX_N * FE * sizeof(float));
    if (!tx || !tg || !tu || !ds4_gpu_tensor_write(tx, 0, x_host, (uint64_t)MAX_N * E * sizeof(float))) return 1;

    const uint32_t ns[] = { 1u, 2u, 3u, 5u, 6u };
    int failures = 0;
    float max_err = 0.0f;
    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ni++) {
        const uint32_t n = ns[ni];
        const ds4_gpu_matvec_join_item sh_in[2] = {
            { tg, 0u, DS4_TENSOR_Q4_K, FE, NULL },
            { tu, mat_b, DS4_TENSOR_Q4_K, FE, NULL },
        };
        const bool ok_ref =
            ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(tg, w_buf, w_total, 0u, E, FE, tx, n) != 0 &&
            ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(tu, w_buf, w_total, mat_b, E, FE, tx, n) != 0;
        if (!ok_ref ||
            !ds4_gpu_tensor_read(tg, 0, g_ref, (uint64_t)n * FE * sizeof(float)) ||
            !ds4_gpu_tensor_read(tu, 0, u_ref, (uint64_t)n * FE * sizeof(float))) {
            fprintf(stderr, "FAIL sh_join_q4k n=%u: ref failed\n", n);
            failures++;
            break;
        }
        const bool takes = n == 1u
            ? ds4_gpu_matmul_join_decode_takes(sh_in, 2, E)
            : ds4_gpu_matmul_join_rows_takes(sh_in, 2, E, n);
        const bool ok_join = takes && (n == 1u
            ? ds4_gpu_matmul_join_decode_tensor(sh_in, 2, w_buf, w_total, E, tx) != 0
            : ds4_gpu_matmul_join_rows_tensor(sh_in, 2, w_buf, w_total, E, tx, n) != 0);
        if (!ok_join ||
            !ds4_gpu_tensor_read(tg, 0, g_got, (uint64_t)n * FE * sizeof(float)) ||
            !ds4_gpu_tensor_read(tu, 0, u_got, (uint64_t)n * FE * sizeof(float))) {
            fprintf(stderr, "FAIL sh_join_q4k n=%u: join failed (takes=%d)\n", n, (int)takes);
            failures++;
            break;
        }
        for (size_t i = 0; i < (size_t)n * FE; i++) {
            const float eg = fabsf(g_got[i] - g_ref[i]);
            const float eu = fabsf(u_got[i] - u_ref[i]);
            if (eg > max_err) max_err = eg;
            if (eu > max_err) max_err = eu;
            if (eg != 0.0f || eu != 0.0f) {
                fprintf(stderr, "FAIL sh_join_q4k n=%u idx=%zu: g=(%g,%g) u=(%g,%g)\n",
                        n, i, g_got[i], g_ref[i], u_got[i], u_ref[i]);
                failures++;
                break;
            }
        }
    }
    ds4_gpu_tensor_free(tu);
    ds4_gpu_tensor_free(tg);
    ds4_gpu_tensor_free(tx);
    ds4_gpu_set_model_map(NULL, 0);
    free(u_got);
    free(g_got);
    free(u_ref);
    free(g_ref);
    free(x_host);
    munmap(w_buf, w_total);
    printf("{\"sh_join_q4k_max_err\":%.3e,\"failures\":%d}\n", (double)max_err, failures);
    return failures ? 1 : 0;
}

static int check_wave6_prefill_fusions(void) {
#if !defined(__APPLE__) || defined(DS4_NO_GPU)
    return 0;
#else
    uint32_t rng = 0x6a09e667u;
    const uint32_t counts[] = { 3u, 17u, 256u, 4099u };
    const uint32_t max_c = 4099u;
    float *g_h = calloc(max_c, sizeof(float));
    float *u_h = calloc(max_c, sizeof(float));
    float *ref_f = calloc(max_c, sizeof(float));
    float *got_f = calloc(max_c, sizeof(float));
    uint16_t *got_h = calloc(max_c, sizeof(uint16_t));
    if (!g_h || !u_h || !ref_f || !got_f || !got_h) return 1;

    for (uint32_t i = 0; i < max_c; i++) {
        g_h[i] = rand_sym(&rng, 10.0f);
        u_h[i] = rand_sym(&rng, 10.0f);
    }
    ds4_gpu_tensor *tg = ds4_gpu_tensor_alloc((uint64_t)max_c * sizeof(float));
    ds4_gpu_tensor *tu = ds4_gpu_tensor_alloc((uint64_t)max_c * sizeof(float));
    ds4_gpu_tensor *tm_ref = ds4_gpu_tensor_alloc((uint64_t)max_c * sizeof(float));
    ds4_gpu_tensor *tm_got = ds4_gpu_tensor_alloc((uint64_t)max_c * sizeof(float));
    ds4_gpu_tensor *tm_half = ds4_gpu_tensor_alloc((uint64_t)max_c * sizeof(uint16_t));
    if (!tg || !tu || !tm_ref || !tm_got || !tm_half ||
        !ds4_gpu_tensor_write(tg, 0, g_h, (uint64_t)max_c * sizeof(float)) ||
        !ds4_gpu_tensor_write(tu, 0, u_h, (uint64_t)max_c * sizeof(float))) {
        return 1;
    }

    int failures = 0;
    ds4_gpu_tensor *overlap_m = ds4_gpu_tensor_view(tm_got, 0, (uint64_t)max_c * sizeof(uint16_t));
    ds4_gpu_tensor *overlap_g = ds4_gpu_tensor_view(tg, 0, (uint64_t)max_c * sizeof(uint16_t));
    if (!overlap_m || !overlap_g ||
        ds4_gpu_glm53_swiglu_f16_tensor(tm_got, overlap_m, tg, tu, 256u, 7.0f, 1.0f) != 0 ||
        ds4_gpu_glm53_swiglu_f16_tensor(tm_got, overlap_g, tg, tu, 256u, 7.0f, 1.0f) != 0) {
        fprintf(stderr, "FAIL swiglu_f16: overlap guard did not reject aliasing buffers\n");
        failures++;
    }
    ds4_gpu_tensor_free(overlap_m);
    ds4_gpu_tensor_free(overlap_g);

    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t c = counts[ci];
        const float lim = (ci & 1u) ? 7.0f : 100.0f;
        const float alpha = (ci & 1u) ? 1.702f : 1.0f;
        if (!ds4_gpu_tensor_fill_f32(tm_ref, NAN, c) ||
            !ds4_gpu_tensor_fill_f32(tm_got, NAN, c) ||
            !ds4_gpu_swiglu_tensor(tm_ref, tg, tu, c, lim, alpha) ||
            !ds4_gpu_glm53_swiglu_f16_tensor(tm_got, tm_half, tg, tu, c, lim, alpha) ||
            !ds4_gpu_tensor_read(tm_ref, 0, ref_f, (uint64_t)c * sizeof(float)) ||
            !ds4_gpu_tensor_read(tm_got, 0, got_f, (uint64_t)c * sizeof(float)) ||
            !ds4_gpu_tensor_read(tm_half, 0, got_h, (uint64_t)c * sizeof(uint16_t))) {
            fprintf(stderr, "FAIL swiglu_f16 c=%u: dispatch or readback failed\n", c);
            failures++;
            break;
        }
        if (memcmp(ref_f, got_f, (size_t)c * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL swiglu_f16 c=%u: F32 output not 0-ULP vs ds4_gpu_swiglu_tensor\n", c);
            failures++;
            break;
        }
        for (uint32_t i = 0; i < c; i++) {
            _Float16 want_h = (_Float16)ref_f[i];
            uint16_t want_bits = 0;
            memcpy(&want_bits, &want_h, sizeof(uint16_t));
            if (got_h[i] != want_bits) {
                fprintf(stderr, "FAIL swiglu_f16 c=%u idx=%u: half bits 0x%04x != 0x%04x\n",
                        c, i, (unsigned)got_h[i], (unsigned)want_bits);
                failures++;
                break;
            }
        }
    }

    ds4_gpu_tensor_free(tm_half);
    ds4_gpu_tensor_free(tm_got);
    ds4_gpu_tensor_free(tm_ref);
    ds4_gpu_tensor_free(tu);
    ds4_gpu_tensor_free(tg);
    free(got_h);
    free(got_f);
    free(ref_f);
    free(u_h);
    free(g_h);

    const uint32_t E = 256u, HC = 4u, MIX = 2u * HC + HC * HC, MAX_T = 64u;
    const uint32_t ts[] = { 1u, 7u, 16u, 64u };
    float *b_h = calloc((size_t)MAX_T * E, sizeof(float));
    float *a_h = calloc((size_t)MAX_T * E, sizeof(float));
    float *r_f = calloc((size_t)MAX_T * HC * E, sizeof(float));
    uint16_t *r_bf = calloc((size_t)MAX_T * HC * E, sizeof(uint16_t));
    float *sp_h = calloc((size_t)MAX_T * MIX, sizeof(float));
    uint8_t *ref_hc = calloc((size_t)MAX_T * HC * E, sizeof(float));
    uint8_t *got_hc = calloc((size_t)MAX_T * HC * E, sizeof(float));
    if (!b_h || !a_h || !r_f || !r_bf || !sp_h || !ref_hc || !got_hc) return 1;
    for (size_t i = 0; i < (size_t)MAX_T * E; i++) {
        b_h[i] = rand_sym(&rng, 1.5f);
        a_h[i] = rand_sym(&rng, 1.5f);
    }
    for (size_t i = 0; i < (size_t)MAX_T * HC * E; i++) {
        r_f[i] = rand_sym(&rng, 2.0f);
        uint32_t bits = 0;
        memcpy(&bits, &r_f[i], sizeof(uint32_t));
        r_bf[i] = (uint16_t)(bits >> 16);
    }
    for (size_t i = 0; i < (size_t)MAX_T * MIX; i++) sp_h[i] = rand_sym(&rng, 0.75f);

    for (int sbf = 0; sbf < 2 && !failures; sbf++) {
        for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]) && !failures; ti++) {
            const uint32_t T = ts[ti];
            const uint64_t ss = sbf ? sizeof(uint16_t) : sizeof(float);
            const uint64_t blk_b = (uint64_t)T * E * sizeof(float);
            const uint64_t hc_b = (uint64_t)T * HC * E * ss;
            const uint64_t sp_b = (uint64_t)T * MIX * sizeof(float);
            ds4_gpu_tensor *tb = ds4_gpu_tensor_alloc(blk_b);
            ds4_gpu_tensor *ta = ds4_gpu_tensor_alloc(blk_b);
            ds4_gpu_tensor *tsum = ds4_gpu_tensor_alloc(blk_b);
            ds4_gpu_tensor *tr = ds4_gpu_tensor_alloc(hc_b);
            ds4_gpu_tensor *tsp = ds4_gpu_tensor_alloc(sp_b);
            ds4_gpu_tensor *to_ref = ds4_gpu_tensor_alloc(hc_b);
            ds4_gpu_tensor *to_got = ds4_gpu_tensor_alloc(hc_b);
            if (!tb || !ta || !tsum || !tr || !tsp || !to_ref || !to_got) return 1;
            if (sbf) {
                ds4_gpu_tensor_set_stream_bf16(tr, 1);
                ds4_gpu_tensor_set_stream_bf16(to_ref, 1);
                ds4_gpu_tensor_set_stream_bf16(to_got, 1);
            }
            const void *r_src = sbf ? (const void *)r_bf : (const void *)r_f;
            if (!ds4_gpu_tensor_write(tb, 0, b_h, blk_b) ||
                !ds4_gpu_tensor_write(ta, 0, a_h, blk_b) ||
                !ds4_gpu_tensor_write(tr, 0, r_src, hc_b) ||
                !ds4_gpu_tensor_write(tsp, 0, sp_h, sp_b)) {
                return 1;
            }
            if (!ds4_gpu_add_tensor(tsum, tb, ta, T * E) ||
                !ds4_gpu_hc_expand_split_tensor(to_ref, tsum, tr, tsp, E, HC) ||
                !ds4_gpu_glm53_hc_expand_add_split_tensor(to_got, tb, ta, tr, tsp, E, HC) ||
                !ds4_gpu_tensor_read(to_ref, 0, ref_hc, hc_b) ||
                !ds4_gpu_tensor_read(to_got, 0, got_hc, hc_b)) {
                fprintf(stderr, "FAIL hc_expand_add sbf=%d T=%u: dispatch failed\n", sbf, T);
                failures++;
            } else if (memcmp(ref_hc, got_hc, (size_t)hc_b) != 0) {
                fprintf(stderr, "FAIL hc_expand_add sbf=%d T=%u: not 0-ULP vs add+hc_expand\n", sbf, T);
                failures++;
            }
            ds4_gpu_tensor_free(to_got);
            ds4_gpu_tensor_free(to_ref);
            ds4_gpu_tensor_free(tsp);
            ds4_gpu_tensor_free(tr);
            ds4_gpu_tensor_free(tsum);
            ds4_gpu_tensor_free(ta);
            ds4_gpu_tensor_free(tb);
        }
    }
    free(got_hc);
    free(ref_hc);
    free(sp_h);
    free(r_bf);
    free(r_f);
    free(a_h);
    free(b_h);
    printf("{\"wave6_prefill_fusions\":\"%s\",\"failures\":%d}\n", failures ? "fail" : "ok", failures);
    return failures ? 1 : 0;
#endif
}

static int same_dims(const ds4_tensor *a, const ds4_tensor *b) {
    if (a->ndim != b->ndim) return 0;
    for (uint32_t i = 0; i < a->ndim; i++)
        if (a->dim[i] != b->dim[i]) return 0;
    return 1;
}

static int check_like_target(const ds4_model *target, uint32_t il, const char *suffix, const ds4_tensor *draft) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    const ds4_tensor *t = model_find_tensor(target, name);
    if (t && same_dims(t, draft)) return 0;
    fprintf(stderr, "FAIL %s: drafter tensor shape differs from target layer %u's %s\n",
            suffix, il, t ? "tensor" : "missing tensor");
    return 1;
}

int main(int argc, char **argv) {
    if (check_acorr_kernel()) return 1;
    if (check_pipe_cost_pick()) return 1;
    if (check_dfly_switches()) return 1;
    if (check_sh_join_q4k()) return 1;
    if (check_wave6_prefill_fusions()) return 1;
    if (argc == 1) return 0;
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s [GLM53_MODEL DFLY2_GGUF [ORIGINAL_MODEL_BYTES]]\n", argv[0]);
        return 2;
    }
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return 1;
    model_open_header(&e->model, argv[1], argc == 4 ? strtoull(argv[3], NULL, 10) : 0);
    config_validate_model(&e->model);
    if (g_ds4_family != &ds4_family_glm53) {
        fprintf(stderr, "FAIL target: %s is not a GLM-5.3 model\n", argv[1]);
        return 1;
    }
    model_open_header(&e->mtp_model, argv[2], 0);
    e->backend = DS4_BACKEND_METAL;
    e->dflash = true;
    char what[256] = "";
    if (!g_ds4_family->drafter.bind(e, what, sizeof(what))) {
        fprintf(stderr, "FAIL bind: %s\n", what);
        return 1;
    }
    const glm_dfly_weights *w = &g_glm_dfly;
    const ds4_tensor *bound[GLM_DFLY_LAYERS * 24u + 21u];
    uint32_t n = 0, failures = 0;
    for (uint32_t i = 0; i < GLM_DFLY_LAYERS; i++) {
        const glm_dfly_layer *l = &w->layer[i];
        const ds4_tensor *layer[] = {
            l->hc_attn_fn, l->hc_attn_scale, l->hc_attn_base,
            l->hc_ffn_fn, l->hc_ffn_scale, l->hc_ffn_base,
            l->attn_norm, l->attn_q_a, l->attn_q_a_norm, l->attn_q_b,
            l->attn_kv_a_mqa, l->attn_kv_a_norm, l->attn_k_b, l->attn_v_b, l->attn_output,
            l->ffn_norm, l->ffn_gate_inp, l->ffn_exp_probs_b,
            l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps,
            l->ffn_gate_shexp, l->ffn_up_shexp, l->ffn_down_shexp,
        };
        for (size_t k = 0; k < sizeof(layer) / sizeof(layer[0]); k++) bound[n++] = layer[k];
        const uint32_t il = w->kv_layer[i];
        failures += check_like_target(&e->model, il, "hc_attn_fn.weight", l->hc_attn_fn);
        failures += check_like_target(&e->model, il, "hc_attn_base.weight", l->hc_attn_base);
        failures += check_like_target(&e->model, il, "attn_q_a.weight", l->attn_q_a);
        failures += check_like_target(&e->model, il, "attn_v_b.weight", l->attn_v_b);
        failures += check_like_target(&e->model, il, "attn_output.weight", l->attn_output);
        failures += check_like_target(&e->model, il, "ffn_gate_shexp.weight", l->ffn_gate_shexp);
        if (l->ffn_gate_inp->dim[0] != DS4_N_EMBD || l->ffn_gate_inp->dim[1] != GLM_DFLY_EXPERTS ||
            l->ffn_gate_exps->dim[0] != DS4_N_EMBD || l->ffn_gate_exps->dim[1] != GLM_DFLY_FF_EXP ||
            l->ffn_gate_exps->dim[2] != GLM_DFLY_EXPERTS) {
            fprintf(stderr, "FAIL moe shape at draft layer %u\n", i);
            failures++;
        }
    }
    const ds4_tensor *globals[] = {
        w->output_norm, w->fuse_enorm, w->fuse_hnorm, w->fuse_eh_proj,
        w->hc_hnorm, w->hc_enorm, w->hc_gate, w->hc_up, w->hc_down,
        w->ac_q_in, w->ac_q_a_norm, w->ac_q_b,
        w->ac_kv_in, w->ac_kv_a_norm, w->ac_k_b, w->ac_v_b, w->ac_o_proj,
        w->ac_block_gate, w->ac_block_gate_bias, w->ac_block_rel_bias, w->ac_block_sink,
    };
    for (size_t k = 0; k < sizeof(globals) / sizeof(globals[0]); k++) bound[n++] = globals[k];
    for (uint32_t a = 0; a < n; a++)
        for (uint32_t b = a + 1u; b < n; b++)
            if (bound[a] == bound[b]) {
                fprintf(stderr, "FAIL bind: %.*s is bound twice\n", (int)bound[a]->name.len, bound[a]->name.ptr);
                failures++;
            }
    for (uint64_t t = 0; t < e->mtp_model.n_tensors; t++) {
        const ds4_tensor *x = &e->mtp_model.tensors[t];
        bool read = false;
        for (uint32_t k = 0; k < n && !read; k++) read = bound[k] == x;
        if (!read) {
            fprintf(stderr, "FAIL file: %.*s is not bound\n", (int)x->name.len, x->name.ptr);
            failures++;
        }
    }
    if (e->mtp_model.n_tensors != (uint64_t)n) {
        fprintf(stderr, "FAIL file: %llu tensors, engine binds %u\n",
                (unsigned long long)e->mtp_model.n_tensors, n);
        failures++;
    }
    printf("{\"drafter\":\"%s\",\"bound\":%u,\"tensors\":%llu,\"block\":%u,\"mask\":%u,"
           "\"index_layers\":[%u,%u,%u],\"failures\":%u}\n",
           what, n, (unsigned long long)e->mtp_model.n_tensors, w->block, w->mask,
           w->index_layer[0], w->index_layer[1], w->index_layer[2], failures);
    return failures ? 1 : 0;
}
