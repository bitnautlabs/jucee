#include "../ds4_unity.c"

#define CHECK(x) do { if (!(x)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); \
} } while (0)

enum { RMAX = 48, IL = 5, OUTS = 8 };

static uint32_t seed = 7919;
static uint32_t next_u32(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}
static float random_value(void) {
    return (float)(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

static ds4_tensor plan(uint64_t *at, uint32_t type, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    const gguf_type_info *info = tensor_type(type);
    CHECK(info && info->block_elems && d0 % info->block_elems == 0);
    const uint64_t rows = d1 * d2;
    const uint64_t bytes = rows * (d0 / info->block_elems) * info->block_bytes;
    const ds4_tensor t = {.ndim = ndim, .dim = {d0, d1, d2}, .type = type, .abs_offset = *at,
                          .elements = d0 * rows, .bytes = bytes};
    *at = (*at + bytes + 16383u) & ~(uint64_t)16383u;
    return t;
}

static void fill_quant(uint8_t *map, const ds4_tensor *t) {
    const uint64_t block = tensor_type(t->type)->block_bytes;
    const uint64_t d_at = t->type == DS4_TENSOR_Q2_K ? 80u : 0u;
    const bool two_scales = t->type == DS4_TENSOR_Q4_K || t->type == DS4_TENSOR_Q2_K;
    uint8_t *p = map + t->abs_offset;
    for (uint64_t b = 0; b < t->bytes / block; b++, p += block) {
        for (uint64_t i = 0; i < block; i += 2) {
            const uint32_t r = next_u32();
            p[i] = (uint8_t)(r >> 24);
            p[i + 1] = (uint8_t)(r >> 16);
        }
        _Float16 *d = (_Float16 *)(p + d_at);
        d[0] = (_Float16)(0.002f + 0.004f * (random_value() + 1.0f));
        if (two_scales) d[1] = (_Float16)(0.001f + 0.002f * (random_value() + 1.0f));
    }
}

static void fill_f32(uint8_t *map, const ds4_tensor *t, float amp, bool bf16_exact) {
    uint32_t *w = (uint32_t *)(map + t->abs_offset);
    for (uint64_t i = 0; i < t->elements; i++) {
        const float v = random_value() * amp;
        memcpy(&w[i], &v, sizeof(v));
        if (bf16_exact) w[i] &= 0xffff0000u;
    }
}

static ds4_gpu_tensor *alloc_floats(uint64_t floats) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(floats * sizeof(float));
    CHECK(t != NULL);
    return t;
}

static ds4_gpu_tensor *row_view(ds4_gpu_tensor *t, uint32_t row, uint64_t floats) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(t, (uint64_t)row * floats * sizeof(float), floats * sizeof(float));
    CHECK(v != NULL);
    return v;
}

static uint32_t *words(ds4_gpu_tensor *t, uint64_t floats) {
    uint32_t *h = malloc(floats * sizeof(uint32_t));
    CHECK(h && ds4_gpu_tensor_read(t, 0, h, floats * sizeof(uint32_t)));
    return h;
}

static const char *const out_name[OUTS] = {
    "router logits", "router probs", "selected experts", "expert weights",
    "shared expert mid", "routed experts out", "shared expert down", "FFN out",
};

typedef struct { ds4_gpu_tensor *t[OUTS]; } ffn_out;

typedef struct {
    ds4_model m;
    ds4_layer_weights l;
    ds4_weights *weights;
    ds4_glm_gpu_graph *one, *batch;
    ds4_gpu_tensor *x, *gate, *up, *mid, *tmp, *batch_gate, *batch_up, *batch_mid;
    ffn_out alone, rows;
    uint64_t width[OUTS];
} ffn_state;

static void alloc_out(ffn_state *s, ffn_out *o) {
    for (int k = 0; k < OUTS; k++) o->t[k] = alloc_floats((uint64_t)RMAX * s->width[k]);
}

static void poison_out(ffn_state *s, ffn_out *o) {
    for (int k = 0; k < OUTS; k++) CHECK(ds4_gpu_tensor_fill_f32(o->t[k], NAN, (uint64_t)RMAX * s->width[k]));
}

static void alone_step(ffn_state *s, uint32_t i) {
    ds4_gpu_tensor *v[OUTS];
    for (int k = 0; k < OUTS; k++) v[k] = row_view(s->alone.t[k], i, s->width[k]);
    ds4_gpu_tensor *x = row_view(s->x, i, DS4_N_EMBD);
    s->one->router_logits = v[0];
    s->one->router_probs = v[1];
    s->one->router_selected = v[2];
    s->one->router_weights = v[3];
    s->one->shared_mid = v[4];
    CHECK(glm_graph_encode_sparse_ffn_one(s->one, &s->m, &s->l, IL, 0, x, x, v[7], s->gate, s->up, s->mid, v[5],
                                          v[6], s->tmp, false, false, NULL));
    ds4_gpu_tensor_free(x);
    for (int k = 0; k < OUTS; k++) ds4_gpu_tensor_free(v[k]);
}

enum { OLD_BATCH, SESSION_ROWS, VERIFY_ROWS, VERIFY_OLD };

static void batch_step(ffn_state *s, uint32_t rows, int mode) {
    ds4_glm_gpu_graph *g = s->batch;
    g->batch_ffn_norm = s->x;
    g->batch_router_logits = s->rows.t[0];
    g->batch_router_probs = s->rows.t[1];
    g->batch_router_selected = s->rows.t[2];
    g->batch_router_weights = s->rows.t[3];
    g->batch_shared_mid = s->rows.t[4];
    g->batch_ffn_out = s->rows.t[5];
    g->batch_attn_out = s->rows.t[6];
    g->batch_ffn_gate = s->batch_gate;
    g->batch_ffn_up = s->batch_up;
    g->batch_ffn_mid = s->batch_mid;
    g->session_batch_rows = mode == SESSION_ROWS ? 1 : 0;
    g->dflash_verify = mode == VERIFY_ROWS || mode == VERIFY_OLD ? 1 : 0;
    if (mode == VERIFY_ROWS) CHECK(setenv("DS4_METAL_GLM_VERIFY_FUSED", "1", 1) == 0);
    CHECK(glm_graph_encode_ffn_batch(g, &s->m, s->weights, &s->l, IL, 0, s->x, s->rows.t[7], rows, false, false,
                                     false, NULL, NULL));
    if (mode == VERIFY_ROWS) CHECK(unsetenv("DS4_METAL_GLM_VERIFY_FUSED") == 0);
    g->session_batch_rows = 0;
    g->dflash_verify = 0;
}

static uint64_t compare(ffn_state *s, int k, uint32_t rows, bool must_match) {
    const uint64_t w = s->width[k], n = (uint64_t)RMAX * w;
    uint32_t *got = words(s->rows.t[k], n), *want = words(s->alone.t[k], n);
    uint64_t differ = 0;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t row = (uint32_t)(i / w);
        const bool poison = (got[i] & 0x7fc00000u) == 0x7fc00000u;
        if (row >= rows) {
            if (!poison) {
                printf("FAIL %s, %u sessions batched: row %u past the batch was written (0x%08x)\n",
                       out_name[k], rows, row, got[i]);
                exit(1);
            }
            continue;
        }
        if (got[i] == want[i] && !poison) continue;
        if (must_match) {
            printf("FAIL %s, %u sessions batched, row %u, word %llu: batched 0x%08x alone 0x%08x\n",
                   out_name[k], rows, row, (unsigned long long)(i % w), got[i], want[i]);
            exit(1);
        }
        differ++;
    }
    free(got);
    free(want);
    return differ;
}

static void fill_x(ffn_state *s) {
    float *x = malloc((size_t)RMAX * DS4_N_EMBD * sizeof(float));
    CHECK(x != NULL);
    for (uint64_t i = 0; i < (uint64_t)RMAX * DS4_N_EMBD; i++) x[i] = random_value();
    CHECK(ds4_gpu_tensor_write(s->x, 0, x, (uint64_t)RMAX * DS4_N_EMBD * sizeof(float)));
    free(x);
}

static void run_arms(ffn_state *s, uint32_t rows, int mode) {
    poison_out(s, &s->alone);
    poison_out(s, &s->rows);
    CHECK(ds4_gpu_begin_commands());
    for (uint32_t i = 0; i < rows; i++) alone_step(s, i);
    batch_step(s, rows, mode);
    CHECK(ds4_gpu_end_commands());
}

static void print_differences(ffn_state *s, uint32_t rows, const char *what) {
    printf("GLM-5.3 FFN, %u rows, %s against each row alone:", rows, what);
    for (int k = 0; k < OUTS; k++) {
        const uint64_t d = compare(s, k, rows, false);
        printf("%s %s %llu of %llu words differ", k ? "," : "", out_name[k], (unsigned long long)d,
               (unsigned long long)rows * s->width[k]);
    }
    printf("\n");
}

static void compare_rel(ffn_state *s, int k, uint32_t rows, double tol) {
    const uint64_t w = s->width[k], n = (uint64_t)RMAX * w;
    uint32_t *got_w = words(s->rows.t[k], n), *want_w = words(s->alone.t[k], n);
    double max_abs = 0.0, max_ref = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t row = (uint32_t)(i / w);
        const bool poison = (got_w[i] & 0x7fc00000u) == 0x7fc00000u;
        if (row >= rows) {
            if (!poison) {
                printf("FAIL %s, %u sessions batched (tiled): row %u past the batch was written (0x%08x)\n",
                       out_name[k], rows, row, got_w[i]);
                exit(1);
            }
            continue;
        }
        float gf = 0.0f, wf = 0.0f;
        memcpy(&gf, &got_w[i], sizeof(gf));
        memcpy(&wf, &want_w[i], sizeof(wf));
        if (!isfinite(gf) || !isfinite(wf)) {
            printf("FAIL %s, %u sessions batched (tiled), row %u, word %llu: non-finite\n",
                   out_name[k], rows, row, (unsigned long long)(i % w));
            exit(1);
        }
        const double d = fabs((double)gf - (double)wf);
        const double r = fabs((double)wf);
        if (d > max_abs) max_abs = d;
        if (r > max_ref) max_ref = r;
    }
    const double rel = max_abs / (max_ref > 1e-6 ? max_ref : 1.0);
    if (!(rel <= tol)) {
        printf("FAIL %s, %u sessions batched (tiled): rel_err=%.4g > tol=%.4g (max_abs=%.4g, max_ref=%.4g)\n",
               out_name[k], rows, rel, tol, max_abs, max_ref);
        exit(1);
    }
    free(got_w);
    free(want_w);
}

static void check_tiled_moe_direct(ffn_state *s, const char *label, bool expect_bit_exact) {
#if defined(__APPLE__)
    const uint32_t mid_stride = (uint32_t)s->batch->ffn_mid_elems;
    CHECK(!glm53_routed_moe_tiled_allowed(s->batch, &s->l, 1u, mid_stride));
    CHECK(glm53_routed_moe_tiled_allowed(s->batch, &s->l, 2u, mid_stride));
    CHECK(glm53_routed_moe_tiled_allowed(s->batch, &s->l, 16u, mid_stride));
    CHECK(!glm53_routed_moe_tiled_allowed(s->batch, &s->l, 17u, mid_stride));
    s->batch->quality = true;
    CHECK(!glm53_routed_moe_tiled_allowed(s->batch, &s->l, 4u, mid_stride));
    s->batch->quality = false;
    s->batch->ssd_streaming = true;
    CHECK(!glm53_routed_moe_tiled_allowed(s->batch, &s->l, 4u, mid_stride));
    s->batch->ssd_streaming = false;
    CHECK(setenv("DS4_GLM53_MOE_TILED", "0", 1) == 0);
    CHECK(!glm53_routed_moe_tiled_allowed(s->batch, &s->l, 4u, mid_stride));
    CHECK(unsetenv("DS4_GLM53_MOE_TILED") == 0);

    const bool had_disable_nax = getenv("DS4_METAL_DISABLE_GLM_MOE_NAX") != NULL;
    if (!had_disable_nax) CHECK(setenv("DS4_METAL_DISABLE_GLM_MOE_NAX", "1", 1) == 0);
    static const uint32_t counts[] = {2, 3, 4, 5, 7, 8, 9, 12, 16};
    ds4_gpu_tensor *direct = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t rows = counts[ci];
        fill_x(s);
        run_arms(s, rows, SESSION_ROWS);
        const bool check_shared_mid = s->l.ffn_gate_exps->type != DS4_TENSOR_IQ2_XXS ||
                                      glm53_shared_mid_concurrent(s->batch, &s->m, &s->l);
        for (int k = 0; k < OUTS; k++) {
            if (k == 4 && !check_shared_mid) continue;
            if (expect_bit_exact || (k != 5 && k != 7)) {
                (void)compare(s, k, rows, true);
            } else {
                compare_rel(s, k, rows, 1e-5);
            }
        }
        CHECK(ds4_gpu_tensor_fill_f32(direct, NAN, (uint64_t)RMAX * DS4_N_EMBD));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_moe_tiled_tensor(direct, s->batch_mid, s->m.map, s->m.size,
                                            s->l.ffn_gate_exps->abs_offset,
                                            s->l.ffn_up_exps->abs_offset,
                                            s->l.ffn_down_exps->abs_offset,
                                            s->l.ffn_gate_exps->type,
                                            s->l.ffn_up_exps->type,
                                            s->l.ffn_down_exps->type,
                                            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD,
                                            s->rows.t[2], s->rows.t[3],
                                            DS4_N_EXPERT, DS4_N_EXPERT_USED,
                                            DS4_SWIGLU_CLAMP_EXP, IL, s->x,
                                            rows, DS4_GPU_MOE_SUM_F32) != 0);
        CHECK(ds4_gpu_end_commands());
        uint32_t *got = words(s->rows.t[5], (uint64_t)rows * DS4_N_EMBD);
        uint32_t *ref = words(direct, (uint64_t)rows * DS4_N_EMBD);
        for (uint64_t i = 0; i < (uint64_t)rows * DS4_N_EMBD; i++) {
            if (got[i] != ref[i]) {
                printf("FAIL tiled MoE %s (%u rows): word %llu dispatched 0x%08x != direct tiled 0x%08x\n",
                       label, rows, (unsigned long long)i, got[i], ref[i]);
                exit(1);
            }
        }
        free(got);
        free(ref);
    }
    if (!had_disable_nax) CHECK(unsetenv("DS4_METAL_DISABLE_GLM_MOE_NAX") == 0);

    if (!had_disable_nax) {
        uint64_t nax_gin = 0, nax_gout = 0, nax_grow = 0, nax_uin = 0, nax_uout = 0, nax_urow = 0;
        uint64_t nax_din = 0, nax_dout = 0, nax_drow = 0;
        CHECK(tensor_expert_bytes(&s->m, s->l.ffn_gate_exps, 0, &nax_gin, &nax_gout, &nax_grow) != NULL);
        CHECK(tensor_expert_bytes(&s->m, s->l.ffn_up_exps, 0, &nax_uin, &nax_uout, &nax_urow) != NULL);
        CHECK(tensor_expert_bytes(&s->m, s->l.ffn_down_exps, 0, &nax_din, &nax_dout, &nax_drow) != NULL);
        static const uint32_t nax_counts[] = {8, 16, 32, 48};
        for (size_t ci = 0; ci < sizeof(nax_counts) / sizeof(nax_counts[0]); ci++) {
            const uint32_t rows = nax_counts[ci];
            for (int m = 0; m < 2; m++) {
                fill_x(s);
                run_arms(s, rows, m == 0 ? SESSION_ROWS : OLD_BATCH);
                compare_rel(s, 5, rows, 2e-2);
                compare_rel(s, 7, rows, 2e-2);
                CHECK(ds4_gpu_tensor_fill_f32(direct, NAN, (uint64_t)RMAX * DS4_N_EMBD));
                CHECK(ds4_gpu_begin_commands());
                const int nax_ran = ds4_gpu_core_moe_mm_tensor(
                    direct, s->m.map, s->m.size,
                    s->l.ffn_gate_exps->abs_offset,
                    s->l.ffn_up_exps->abs_offset,
                    s->l.ffn_down_exps->abs_offset,
                    s->l.ffn_gate_exps->type,
                    s->l.ffn_up_exps->type,
                    s->l.ffn_down_exps->type,
                    nax_gout * nax_grow, nax_grow, nax_uout * nax_urow,
                    nax_dout * nax_drow, nax_drow,
                    DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD,
                    s->rows.t[2], s->rows.t[3],
                    DS4_N_EXPERT, DS4_N_EXPERT_USED,
                    DS4_SWIGLU_CLAMP_EXP, s->x, rows);
                CHECK(ds4_gpu_end_commands());
                if (nax_ran && rows >= 17u) {
                    uint32_t *got = words(s->rows.t[5], (uint64_t)rows * DS4_N_EMBD);
                    uint32_t *ref = words(direct, (uint64_t)rows * DS4_N_EMBD);
                    for (uint64_t i = 0; i < (uint64_t)rows * DS4_N_EMBD; i++) {
                        if (got[i] != ref[i]) {
                            printf("FAIL NAX MoE %s (%u rows, mode=%d): word %llu dispatched 0x%08x != direct NAX 0x%08x\n",
                                   label, rows, m, (unsigned long long)i, got[i], ref[i]);
                            exit(1);
                        }
                    }
                    free(got);
                    free(ref);
                }
            }
        }
    }

    const uint32_t tp_rows = 4u;
    fill_x(s);
    run_arms(s, tp_rows, SESSION_ROWS);
    uint64_t gate_in = 0, gate_out = 0, gate_row = 0, up_in = 0, up_out = 0, up_row = 0;
    uint64_t down_in = 0, down_out = 0, down_row = 0;
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_gate_exps, 0, &gate_in, &gate_out, &gate_row) != NULL);
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_up_exps, 0, &up_in, &up_out, &up_row) != NULL);
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_down_exps, 0, &down_in, &down_out, &down_row) != NULL);
    ds4_gpu_tensor *p0 = alloc_floats((uint64_t)tp_rows * DS4_N_EMBD);
    ds4_gpu_tensor *p1 = alloc_floats((uint64_t)tp_rows * DS4_N_EMBD);
    const uint32_t tp_pairs = tp_rows * DS4_N_EXPERT_USED;
    int32_t *sel_full = malloc((size_t)tp_pairs * sizeof(int32_t));
    int32_t *sel_part = malloc((size_t)tp_pairs * sizeof(int32_t));
    ds4_gpu_tensor *sel_rank = alloc_floats(tp_pairs);
    CHECK(sel_full && sel_part &&
          ds4_gpu_tensor_read(s->rows.t[2], 0, sel_full, (uint64_t)tp_pairs * sizeof(int32_t)));
    const uint32_t half_exp = DS4_N_EXPERT / 2u;
    s->batch->session_batch_rows = 1;
    for (int rank = 0; rank < 2; rank++) {
        const uint32_t own0 = rank == 0 ? 0u : half_exp;
        const uint32_t own_n = rank == 0 ? half_exp : DS4_N_EXPERT - half_exp;
        for (uint32_t p = 0; p < tp_pairs; p++) {
            const int32_t e = sel_full[p];
            sel_part[p] = (e >= (int32_t)own0 && e < (int32_t)(own0 + own_n)) ? e : -1;
        }
        CHECK(ds4_gpu_tensor_write(sel_rank, 0, sel_part, (uint64_t)tp_pairs * sizeof(int32_t)));
        ds4_gpu_core_moe_set_expert_window(own0, own_n);
        CHECK(ds4_gpu_begin_commands());
        CHECK(glm_graph_routed_moe_batch_dispatch(s->batch, &s->m, &s->l, IL,
                                                  rank == 0 ? p0 : p1, s->batch_mid,
                                                  gate_out * gate_row, gate_row,
                                                  up_out * up_row, up_row,
                                                  down_out * down_row, down_row,
                                                  sel_rank, s->rows.t[3], s->x,
                                                  tp_rows, mid_stride, false, false) != 0);
        CHECK(ds4_gpu_end_commands());
    }
    ds4_gpu_core_moe_set_expert_window(0u, 0u);
    s->batch->session_batch_rows = 0;
    ds4_gpu_tensor_free(sel_rank);
    free(sel_part);
    free(sel_full);
    float *h0 = malloc((size_t)tp_rows * DS4_N_EMBD * sizeof(float));
    float *h1 = malloc((size_t)tp_rows * DS4_N_EMBD * sizeof(float));
    float *hf = malloc((size_t)tp_rows * DS4_N_EMBD * sizeof(float));
    CHECK(h0 && h1 && hf &&
          ds4_gpu_tensor_read(p0, 0, h0, (uint64_t)tp_rows * DS4_N_EMBD * sizeof(float)) &&
          ds4_gpu_tensor_read(p1, 0, h1, (uint64_t)tp_rows * DS4_N_EMBD * sizeof(float)) &&
          ds4_gpu_tensor_read(s->rows.t[5], 0, hf, (uint64_t)tp_rows * DS4_N_EMBD * sizeof(float)));
    double max_abs = 0.0, max_ref = 0.0;
    for (uint64_t i = 0; i < (uint64_t)tp_rows * DS4_N_EMBD; i++) {
        const double d = fabs((double)(h0[i] + h1[i]) - (double)hf[i]);
        const double r = fabs((double)hf[i]);
        if (d > max_abs) max_abs = d;
        if (r > max_ref) max_ref = r;
    }
    const double tp_rel = max_abs / (max_ref > 1e-6 ? max_ref : 1.0);
    if (!(tp_rel <= 1e-5)) {
        printf("FAIL tiled MoE %s TP split sum: rel_err=%.4g\n", label, tp_rel);
        exit(1);
    }
    free(h0);
    free(h1);
    free(hf);
    ds4_gpu_tensor_free(p0);
    ds4_gpu_tensor_free(p1);
    ds4_gpu_tensor_free(direct);
    printf("GLM-5.3 tiled MoE (%s): B=2..16 direct tiled match, guard rows, rollback, and 2-rank TP sum: PASS\n",
           label);
#else
    (void)s; (void)label; (void)expect_bit_exact;
#endif
}

static void check_shared_weight_once_and_dense(ffn_state *s) {
    CHECK(glm53_shared_weight_once_enabled());
    CHECK(setenv("DS4_GLM53_SHARED_WEIGHT_ONCE", "0", 1) == 0);
    CHECK(!glm53_shared_weight_once_enabled());
    CHECK(setenv("DS4_GLM53_MOE_TILED", "0", 1) == 0);
    static const uint32_t rb_counts[] = {2, 8, 9, 16};
    for (size_t ci = 0; ci < sizeof(rb_counts) / sizeof(rb_counts[0]); ci++) {
        const uint32_t rows = rb_counts[ci];
        fill_x(s);
        run_arms(s, rows, SESSION_ROWS);
        for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
    }
    CHECK(unsetenv("DS4_GLM53_SHARED_WEIGHT_ONCE") == 0);
    CHECK(setenv("DS4_GLM53_PROJ_WEIGHT_ONCE", "0", 1) == 0);
    for (size_t ci = 0; ci < sizeof(rb_counts) / sizeof(rb_counts[0]); ci++) {
        const uint32_t rows = rb_counts[ci];
        fill_x(s);
        run_arms(s, rows, SESSION_ROWS);
        for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
    }
    CHECK(unsetenv("DS4_GLM53_PROJ_WEIGHT_ONCE") == 0);
    CHECK(unsetenv("DS4_GLM53_MOE_TILED") == 0);

    static const uint32_t f32_router_counts[] = {9, 16};
    for (size_t ci = 0; ci < sizeof(f32_router_counts) / sizeof(f32_router_counts[0]); ci++) {
        const uint32_t rows = f32_router_counts[ci];
        fill_x(s);
        poison_out(s, &s->alone);
        poison_out(s, &s->rows);
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t i = 0; i < rows; i++) {
            ds4_gpu_tensor *xi = row_view(s->x, i, DS4_N_EMBD);
            ds4_gpu_tensor *oi = row_view(s->alone.t[0], i, DS4_N_EXPERT);
            CHECK(ds4_gpu_matmul_f32_tensor(oi, s->m.map, s->m.size, s->l.ffn_gate_inp->abs_offset,
                                            DS4_N_EMBD, DS4_N_EXPERT, xi, 1) != 0);
            ds4_gpu_tensor_free(oi);
            ds4_gpu_tensor_free(xi);
        }
        s->batch->batch_ffn_norm = s->x;
        s->batch->batch_router_logits = s->rows.t[0];
        CHECK(glm53_router_logits_session_rows(s->batch, &s->m, &s->l, IL + 1u, rows));
        CHECK(ds4_gpu_end_commands());
        (void)compare(s, 0, rows, true);
    }

    ds4_layer_weights dl = {
        .ffn_gate = s->l.ffn_gate_shexp,
        .ffn_up = s->l.ffn_up_shexp,
        .ffn_down = s->l.ffn_down_shexp,
    };
    static const uint32_t dense_counts[] = {2, 4, 8, 9, 12, 16};
    ds4_gpu_tensor *dense_one = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    ds4_gpu_tensor *dense_got = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    for (int mode = 0; mode < 2; mode++) {
        if (mode == 1) CHECK(setenv("DS4_GLM53_SHARED_WEIGHT_ONCE", "0", 1) == 0);
        else CHECK(unsetenv("DS4_GLM53_SHARED_WEIGHT_ONCE") == 0);
        for (size_t ci = 0; ci < sizeof(dense_counts) / sizeof(dense_counts[0]); ci++) {
            const uint32_t rows = dense_counts[ci];
            fill_x(s);
            CHECK(ds4_gpu_tensor_fill_f32(dense_one, NAN, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_tensor_fill_f32(dense_got, NAN, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_gpu_tensor *xi = row_view(s->x, i, DS4_N_EMBD);
                ds4_gpu_tensor *oi = row_view(dense_one, i, DS4_N_EMBD);
                s->batch->batch_ffn_norm = xi;
                s->batch->batch_ffn_gate = s->batch_gate;
                s->batch->batch_ffn_up = s->batch_up;
                s->batch->batch_ffn_mid = s->batch_mid;
                s->batch->batch_ffn_out = s->rows.t[5];
                s->batch->session_batch_rows = 1;
                CHECK(glm_graph_encode_ffn_batch(s->batch, &s->m, s->weights, &dl, 0u, 0u, xi, oi, 1u,
                                                 false, false, false, NULL, NULL));
                ds4_gpu_tensor_free(oi);
                ds4_gpu_tensor_free(xi);
            }
            s->batch->batch_ffn_norm = s->x;
            s->batch->batch_ffn_gate = s->batch_gate;
            s->batch->batch_ffn_up = s->batch_up;
            s->batch->batch_ffn_mid = s->batch_mid;
            s->batch->batch_ffn_out = s->rows.t[5];
            s->batch->session_batch_rows = 1;
            CHECK(glm_graph_encode_ffn_batch(s->batch, &s->m, s->weights, &dl, 0u, 0u, s->x, dense_got, rows,
                                             false, false, false, NULL, NULL));
            s->batch->session_batch_rows = 0;
            CHECK(ds4_gpu_end_commands());
            const uint64_t n = (uint64_t)RMAX * DS4_N_EMBD;
            uint32_t *got = words(dense_got, n);
            uint32_t *want = words(dense_one, n);
            for (uint64_t i = 0; i < n; i++) {
                const uint32_t row = (uint32_t)(i / DS4_N_EMBD);
                const bool poison = (got[i] & 0x7fc00000u) == 0x7fc00000u;
                if (row >= rows) {
                    CHECK(poison);
                    continue;
                }
                if (got[i] != want[i] || poison) {
                    printf("FAIL dense FFN weight-once (mode=%d, %u rows) row %u word %llu: got 0x%08x want 0x%08x\n",
                           mode, rows, row, (unsigned long long)(i % DS4_N_EMBD), got[i], want[i]);
                    exit(1);
                }
            }
            free(got);
            free(want);
        }
    }
    CHECK(unsetenv("DS4_GLM53_SHARED_WEIGHT_ONCE") == 0);

    ds4_gpu_tensor *tp_p0 = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    ds4_gpu_tensor *tp_p1 = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    ds4_gpu_tensor *tp_dummy_slot = alloc_floats(4u);
    ds4_gpu_tensor *tp_dummy_arr[1] = { tp_dummy_slot };
    const bool saved_dense_split = g_glm53_tp_split_dense;
    g_glm53_tp_split_dense = true;
    s->batch->tp_world = 2;
    s->batch->tp_out = tp_dummy_arr;
    s->batch->tp_in = tp_dummy_arr;
    s->batch->rows_partial_only = 1;
    static const uint32_t tp_dense_counts[] = {9, 16};
    for (size_t ci = 0; ci < sizeof(tp_dense_counts) / sizeof(tp_dense_counts[0]); ci++) {
        const uint32_t rows = tp_dense_counts[ci];
        fill_x(s);
        CHECK(ds4_gpu_begin_commands());
        s->batch->tp_world = 0;
        s->batch->rows_partial_only = 0;
        s->batch->batch_ffn_norm = s->x;
        s->batch->batch_ffn_gate = s->batch_gate;
        s->batch->batch_ffn_up = s->batch_up;
        s->batch->batch_ffn_mid = s->batch_mid;
        s->batch->batch_ffn_out = s->rows.t[5];
        s->batch->session_batch_rows = 1;
        CHECK(glm_graph_encode_ffn_batch(s->batch, &s->m, s->weights, &dl, 0u, 0u, s->x, dense_one, rows,
                                         false, false, false, NULL, NULL));
        s->batch->tp_world = 2;
        s->batch->rows_partial_only = 1;
        for (int rank = 0; rank < 2; rank++) {
            s->batch->tp_rank = rank;
            s->batch->tp_bounce_out = rank == 0 ? tp_p0 : tp_p1;
            CHECK(glm_graph_encode_ffn_batch(s->batch, &s->m, s->weights, &dl, 0u, 0u, s->x, dense_got, rows,
                                             false, false, false, NULL, NULL));
        }
        s->batch->session_batch_rows = 0;
        CHECK(ds4_gpu_end_commands());
        const uint64_t n = (uint64_t)rows * DS4_N_EMBD;
        float *h0 = malloc((size_t)n * sizeof(float));
        float *h1 = malloc((size_t)n * sizeof(float));
        float *hf = malloc((size_t)n * sizeof(float));
        CHECK(h0 && h1 && hf &&
              ds4_gpu_tensor_read(tp_p0, 0, h0, n * sizeof(float)) &&
              ds4_gpu_tensor_read(tp_p1, 0, h1, n * sizeof(float)) &&
              ds4_gpu_tensor_read(dense_one, 0, hf, n * sizeof(float)));
        double max_abs = 0.0, max_ref = 0.0;
        for (uint64_t i = 0; i < n; i++) {
            const double d = fabs((double)(h0[i] + h1[i]) - (double)hf[i]);
            const double r = fabs((double)hf[i]);
            if (d > max_abs) max_abs = d;
            if (r > max_ref) max_ref = r;
        }
        CHECK(max_abs / (max_ref > 1e-6 ? max_ref : 1.0) <= 1e-5);
        free(hf);
        free(h1);
        free(h0);
    }

    s->batch->rows_partial_only = 0;
    s->batch->batch_ffn_gate = s->batch_gate;
    s->batch->batch_ffn_up = s->batch_up;
    s->batch->batch_shared_mid = s->rows.t[4];
    s->batch->batch_attn_out = NULL;
    s->batch->tp_rank = 0;
    CHECK(!glm_tp_shared_slice_rows(s->batch, &s->m, &s->l, s->x, tp_p0, 16u));
    s->batch->batch_attn_out = s->rows.t[6];
    static const uint32_t sh_counts[] = {16u, 32u, 48u};
    const uint32_t saved_share_world = g_tp_dense_share_world;
    uint32_t saved_shares[DS4_TP_SHARE_SLOTS];
    memcpy(saved_shares, g_tp_dense_shares, sizeof(saved_shares));
    for (int prop = 0; prop < 2; prop++) {
        if (prop == 1) {
            g_tp_dense_share_world = 2u;
            g_tp_dense_shares[0] = 2u;
            g_tp_dense_shares[1] = 1u;
            uint32_t k0 = 0, kn0 = 0, k1 = 0, kn1 = 0;
            s->batch->tp_rank = 0;
            CHECK(glm_tp_shared_slice_range(s->batch, &s->l, &k0, &kn0) && k0 == 0u && kn0 == 1344u);
            s->batch->tp_rank = 1;
            CHECK(glm_tp_shared_slice_range(s->batch, &s->l, &k1, &kn1) && k1 == 1344u && kn1 == 704u);
        }
        for (size_t ci = 0; ci < sizeof(sh_counts) / sizeof(sh_counts[0]); ci++) {
            const uint32_t nr = sh_counts[ci];
            fill_x(s);
            CHECK(ds4_gpu_tensor_fill_f32(tp_p0, 0.0f, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_tensor_fill_f32(tp_p1, 0.0f, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm53_shared_gate_up_swiglu_q8_0_weight_once(
                      s->batch_gate, s->batch_up, s->rows.t[4], &s->m,
                      s->l.ffn_gate_shexp->abs_offset, s->l.ffn_up_shexp->abs_offset,
                      DS4_N_EMBD, DS4_N_FF_EXP, s->x, nr, DS4_SWIGLU_CLAMP_EXP));
            CHECK(glm53_graph_matmul_decode_rows(dense_one, &s->m, s->l.ffn_down_shexp,
                                                 DS4_N_FF_EXP, DS4_N_EMBD, s->rows.t[4], nr));
            for (int rank = 0; rank < 2; rank++) {
                s->batch->tp_rank = rank;
                CHECK(glm_tp_shared_slice_rows(s->batch, &s->m, &s->l, s->x, rank == 0 ? tp_p0 : tp_p1, nr));
            }
            CHECK(ds4_gpu_end_commands());
            const uint64_t n = (uint64_t)nr * DS4_N_EMBD;
            float *h0 = malloc((size_t)n * sizeof(float));
            float *h1 = malloc((size_t)n * sizeof(float));
            float *hf = malloc((size_t)n * sizeof(float));
            CHECK(h0 && h1 && hf &&
                  ds4_gpu_tensor_read(tp_p0, 0, h0, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(tp_p1, 0, h1, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(dense_one, 0, hf, n * sizeof(float)));
            double max_abs = 0.0, max_ref = 0.0;
            for (uint64_t i = 0; i < n; i++) {
                const double d = fabs((double)(h0[i] + h1[i]) - (double)hf[i]);
                const double r = fabs((double)hf[i]);
                if (d > max_abs) max_abs = d;
                if (r > max_ref) max_ref = r;
            }
            CHECK(max_abs / (max_ref > 1e-6 ? max_ref : 1.0) <= 1e-5);
            free(hf);
            free(h1);
            free(h0);
        }
    }
    if (s->m.n_tensors >= 12) {
        ds4_tensor *saved_down = s->l.ffn_down_shexp;
        s->l.ffn_down_shexp = &s->m.tensors[11];
        s->batch->tp_rank = 0;
        CHECK(glm_tp_shared_in_gate(s->batch, &s->m, &s->l));
        uint32_t q4_k0 = 0, q4_kn0 = 0, q4_k1 = 0, q4_kn1 = 0;
        CHECK(glm_tp_shared_slice_range(s->batch, &s->l, &q4_k0, &q4_kn0) && q4_k0 == 0u && q4_kn0 == 1280u);
        s->batch->tp_rank = 1;
        CHECK(glm_tp_shared_slice_range(s->batch, &s->l, &q4_k1, &q4_kn1) && q4_k1 == 1280u && q4_kn1 == 768u);
        CHECK(setenv("DS4_GLM_TP_SHARED_ROWS_Q4K", "0", 1) == 0);
        CHECK(!glm_tp_shared_in_gate(s->batch, &s->m, &s->l));
        CHECK(unsetenv("DS4_GLM_TP_SHARED_ROWS_Q4K") == 0);
        for (size_t ci = 0; ci < sizeof(sh_counts) / sizeof(sh_counts[0]); ci++) {
            const uint32_t nr = sh_counts[ci];
            fill_x(s);
            CHECK(ds4_gpu_tensor_fill_f32(tp_p0, 0.0f, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_tensor_fill_f32(tp_p1, 0.0f, (uint64_t)RMAX * DS4_N_EMBD));
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm53_shared_gate_up_swiglu_q8_0_weight_once(
                      s->batch_gate, s->batch_up, s->rows.t[4], &s->m,
                      s->l.ffn_gate_shexp->abs_offset, s->l.ffn_up_shexp->abs_offset,
                      DS4_N_EMBD, DS4_N_FF_EXP, s->x, nr, DS4_SWIGLU_CLAMP_EXP));
            CHECK(glm53_graph_matmul_decode_rows(dense_one, &s->m, s->l.ffn_down_shexp,
                                                 DS4_N_FF_EXP, DS4_N_EMBD, s->rows.t[4], nr));
            for (int rank = 0; rank < 2; rank++) {
                s->batch->tp_rank = rank;
                CHECK(glm_tp_shared_slice_rows(s->batch, &s->m, &s->l, s->x, rank == 0 ? tp_p0 : tp_p1, nr));
            }
            CHECK(ds4_gpu_end_commands());
            const uint64_t n = (uint64_t)nr * DS4_N_EMBD;
            float *h0 = malloc((size_t)n * sizeof(float));
            float *h1 = malloc((size_t)n * sizeof(float));
            float *hf = malloc((size_t)n * sizeof(float));
            CHECK(h0 && h1 && hf &&
                  ds4_gpu_tensor_read(tp_p0, 0, h0, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(tp_p1, 0, h1, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(dense_one, 0, hf, n * sizeof(float)));
            double max_abs = 0.0, max_ref = 0.0;
            for (uint64_t i = 0; i < n; i++) {
                const double d = fabs((double)(h0[i] + h1[i]) - (double)hf[i]);
                const double r = fabs((double)hf[i]);
                if (d > max_abs) max_abs = d;
                if (r > max_ref) max_ref = r;
            }
            CHECK(max_abs / (max_ref > 1e-6 ? max_ref : 1.0) <= 1e-5);
            free(hf);
            free(h1);
            free(h0);
        }
        s->l.ffn_down_shexp = saved_down;
    }
    g_tp_dense_share_world = saved_share_world;
    memcpy(g_tp_dense_shares, saved_shares, sizeof(saved_shares));
    g_glm53_tp_split_dense = saved_dense_split;
    s->batch->tp_world = 0;
    s->batch->tp_rank = 0;
    s->batch->tp_out = NULL;
    s->batch->tp_in = NULL;
    s->batch->tp_bounce_out = NULL;
    ds4_gpu_tensor_free(tp_dummy_slot);
    ds4_gpu_tensor_free(tp_p1);
    ds4_gpu_tensor_free(tp_p0);
    ds4_gpu_tensor_free(dense_got);
    ds4_gpu_tensor_free(dense_one);
    printf("GLM-5.3 shared/router weight-once + leading dense solo/TP + TP shared slice (rows 2..16 + rollbacks): PASS\n");
}

static void check_rows(ffn_state *s) {
    static const uint32_t counts[] = {2, 3, 4, 5, 6, 7, 8};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 3; pass++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            fill_x(s);
            CHECK(setenv("DS4_GLM53_MOE_TILED", "0", 1) == 0);
            run_arms(s, rows, SESSION_ROWS);
            CHECK(unsetenv("DS4_GLM53_MOE_TILED") == 0);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
            run_arms(s, rows, VERIFY_ROWS);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
            run_arms(s, rows, OLD_BATCH);
            print_differences(s, rows, "the session batch's old kernels");
            run_arms(s, rows, VERIFY_OLD);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
            print_differences(s, rows, "a verify block's old kernels");
            if (pass == 0) {
                struct glm_dfly_state dfly_on = {.drafts = true};
                s->batch->dfly = &dfly_on;
                s->batch->has_output_head = true;
                s->batch->layer_end = DS4_N_LAYER - DS4_N_NEXTN_PREDICT - 1u;
                s->batch->layer_start = 1u;
                run_arms(s, rows, VERIFY_OLD);
                for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
                s->batch->layer_start = 0u;
                run_arms(s, rows, VERIFY_OLD);
                for (int k = 0; k < OUTS; k++) {
                    if (k == 5 || k == 7) compare_rel(s, k, rows, 1e-5);
                    else (void)compare(s, k, rows, true);
                }
                s->batch->layer_end = 0u;
                s->batch->has_output_head = false;
                s->batch->dfly = NULL;
            }
            cases++;
        }
    }
    printf("GLM-5.3 batch and verify FFN, Q4_K experts: router logits, probs, selection, weights, shared mid, routed "
           "out, shared down and FFN out of 2 to 8 rows, untiled rollback and a verify block's rows, equal each row's "
           "one-row FFN, word for word, %u cases each: PASS\n", cases);
    check_tiled_moe_direct(s, "Q4_K", false);
}

static int q2_rows_form_takes(ffn_state *s) {
    uint64_t gate_in = 0, gate_out = 0, gate_row = 0, down_in = 0, down_out = 0, down_row = 0;
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_gate_exps, 0, &gate_in, &gate_out, &gate_row) != NULL);
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_down_exps, 0, &down_in, &down_out, &down_row) != NULL);
    ds4_glm_gpu_graph *g = s->batch;
    fill_x(s);
    run_arms(s, 2, SESSION_ROWS);
    CHECK(ds4_gpu_begin_commands());
    const int took = ds4_gpu_routed_moe_rows_tensor(s->alone.t[5], g->batch_routed_gate, g->batch_routed_up,
                                                    s->batch_mid, g->batch_routed_down, s->m.map, s->m.size,
                                                    s->l.ffn_gate_exps->abs_offset, s->l.ffn_up_exps->abs_offset,
                                                    s->l.ffn_down_exps->abs_offset, s->l.ffn_gate_exps->type,
                                                    s->l.ffn_down_exps->type, gate_out * gate_row, gate_row,
                                                    down_out * down_row, down_row, DS4_N_EMBD, DS4_N_FF_EXP,
                                                    DS4_N_EMBD, s->rows.t[2], s->rows.t[3], DS4_N_EXPERT,
                                                    DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, s->x, NULL, IL, false,
                                                    2);
    CHECK(ds4_gpu_end_commands());
    return took != 0;
}

static void check_rows_iq2(ffn_state *s, bool quality) {
    const char *slot_sum = getenv("DS4_METAL_Q2_SLOT_SUM");
    const bool unfused = quality || getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") != NULL;
    const bool rows_form_meant = !(slot_sum && strcmp(slot_sum, "0") == 0) && !unfused;
    const bool concurrent_meant = getenv("DS4_METAL_DISABLE_GLM_PARALLEL_FFN") == NULL && !unfused;
    const bool rows_form = q2_rows_form_takes(s);
    const bool concurrent = glm53_shared_mid_concurrent(s->batch, &s->m, &s->l);
    if (rows_form != rows_form_meant || concurrent != concurrent_meant) {
        printf("FAIL the Q2 arm would test another path than this run's switches ask for: the generic routed rows "
               "form %s (meant %s), decode's concurrent shared expert %s (meant %s)\n", rows_form ? "takes" : "refuses",
               rows_form_meant ? "takes" : "refuses", concurrent ? "on" : "off", concurrent_meant ? "on" : "off");
        exit(1);
    }
    const bool had_disable_nax = getenv("DS4_METAL_DISABLE_GLM_MOE_NAX") != NULL;
    if (!had_disable_nax) CHECK(setenv("DS4_METAL_DISABLE_GLM_MOE_NAX", "1", 1) == 0);
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 3; pass++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            fill_x(s);
            run_arms(s, rows, SESSION_ROWS);
            for (int k = 0; k < OUTS; k++) if (k != 4 || concurrent) (void)compare(s, k, rows, true);
            if (rows >= 2u) {
                run_arms(s, rows, OLD_BATCH);
                print_differences(s, rows, "IQ2_XXS/Q2_K experts, the session batch's old kernels");
            }
            cases++;
        }
    }
    if (!had_disable_nax) CHECK(unsetenv("DS4_METAL_DISABLE_GLM_MOE_NAX") == 0);
    printf("GLM-5.3 batch FFN, IQ2_XXS gate/up and Q2_K down experts (the Q2 file): router logits, probs, selection, "
           "weights, %srouted out, shared down and FFN out of 1 to 16 batched sessions equal each row's "
           "one-row FFN, word for word, %u cases: PASS (routed experts %s, shared gate/up/SwiGLU %s)\n",
           concurrent ? "shared mid, " : "", cases,
           rows_form ? "on the generic rows form" : "a row at a time on the one-row call",
           concurrent ? "on the concurrent FFN's rows form" : "a row at a time on decode's serial call");
    if (rows_form_meant && concurrent_meant) {
        check_tiled_moe_direct(s, "IQ2_XXS/Q2_K", true);
        CHECK(setenv("DS4_GLM53_MOE_TILED", "0", 1) == 0);
        for (uint32_t r = 2; r <= 8; r += 6) {
            fill_x(s);
            run_arms(s, r, SESSION_ROWS);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, r, true);
        }
        CHECK(unsetenv("DS4_GLM53_MOE_TILED") == 0);
    }
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void time_rows(ffn_state *s) {
    static const uint32_t counts[] = {1, 2, 3, 4, 8};
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t rows = counts[ci];
        fill_x(s);
        double best[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
        for (int rep = 0; rep < 5; rep++) {
            for (int arm = 0; arm < 5; arm++) {
                if (rows == 1u && arm != 1) continue;
                const double t0 = seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 10; call++) {
                    if (arm == 1) for (uint32_t i = 0; i < rows; i++) alone_step(s, i);
                    else batch_step(s, rows, arm == 0 ? OLD_BATCH : arm == 2 ? SESSION_ROWS :
                                             arm == 3 ? VERIFY_OLD : VERIFY_ROWS);
                }
                CHECK(ds4_gpu_end_commands());
                const double us = (seconds() - t0) * 1e6 / 10;
                if (us < best[arm]) best[arm] = us;
            }
        }
        if (rows == 1u) {
            printf("GLM-5.3 FFN, 1 row: the one-row FFN %.1f us a layer\n", best[1]);
            continue;
        }
        printf("GLM-5.3 FFN, %u rows: each row's one-row FFN %.1f us; batched sessions: old kernels %.1f us, fused "
               "rows %.1f us; a verify block: old kernels %.1f us, fused rows %.1f us a layer\n", rows, best[1],
               best[0], best[2], best[3], best[4]);
    }
}

enum { CALLS = 10, PATTERNS = 3, RANDOM_EXPERTS = 2 };

static const char *const pattern_name[PATTERNS] = {"same", "disjoint", "random"};

typedef struct {
    ds4_gpu_tensor *sel, *wts, *out, *out0, *x0;
    ds4_gpu_tensor *rows_sel[CALLS], *rows_wts[CALLS], *one_sel[CALLS], *one_wts[CALLS];
    uint64_t gate_exp, gate_row, up_exp, up_row, down_exp, down_row;
} routed_bench;

static void routed_call(ffn_state *s, const routed_bench *b, uint32_t c, uint32_t rows, bool one_row) {
    if (one_row) {
        CHECK(glm_graph_routed_moe_one_dispatch(s->one, &s->m, &s->l, IL, b->out0, s->mid, b->gate_exp, b->gate_row,
                                                b->up_exp, b->up_row, b->down_exp, b->down_row, b->one_sel[c],
                                                b->one_wts[c], b->x0, false));
        return;
    }
    s->batch->session_batch_rows = 1;
    CHECK(glm_graph_routed_moe_batch_dispatch(s->batch, &s->m, &s->l, IL, b->out, s->batch_mid, b->gate_exp,
                                              b->gate_row, b->up_exp, b->up_row, b->down_exp, b->down_row,
                                              b->rows_sel[c], b->rows_wts[c], s->x, rows,
                                              (uint32_t)s->batch->ffn_mid_elems, false, false));
    s->batch->session_batch_rows = 0;
}

static double routed_best_us(ffn_state *s, const routed_bench *b, uint32_t rows, bool one_row) {
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        const double t0 = seconds();
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t c = 0; c < CALLS; c++) routed_call(s, b, c, rows, one_row);
        CHECK(ds4_gpu_end_commands());
        const double us = (seconds() - t0) * 1e6 / CALLS;
        if (us < best) best = us;
    }
    return best;
}

static uint32_t distinct_experts(const uint32_t *ids, uint32_t n, uint32_t nexp) {
    bool *seen = calloc(nexp, sizeof(bool));
    CHECK(seen != NULL);
    uint32_t distinct = 0;
    for (uint32_t i = 0; i < n; i++) {
        CHECK(ids[i] < nexp);
        distinct += !seen[ids[i]];
        seen[ids[i]] = true;
    }
    free(seen);
    return distinct;
}

static void time_routed(ffn_state *s) {
    static const uint32_t counts[] = {1, 2, 4, 8, 16};
    const uint32_t used = DS4_N_EXPERT_USED, nexp = DS4_N_EXPERT, slots = RMAX * DS4_N_EXPERT_USED;
    routed_bench b = {0};
    uint64_t in = 0, out = 0;
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_gate_exps, 0, &in, &out, &b.gate_row) != NULL);
    b.gate_exp = out * b.gate_row;
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_up_exps, 0, &in, &out, &b.up_row) != NULL);
    b.up_exp = out * b.up_row;
    CHECK(tensor_expert_bytes(&s->m, s->l.ffn_down_exps, 0, &in, &out, &b.down_row) != NULL);
    b.down_exp = out * b.down_row;
    fill_x(s);
    CHECK(ds4_gpu_begin_commands());
    for (uint32_t i = 0; i < RMAX; i++) alone_step(s, i);
    CHECK(ds4_gpu_end_commands());
    uint32_t *draw = words(s->alone.t[2], slots), *draw_w = words(s->alone.t[3], slots);
    uint32_t *ids = malloc((size_t)CALLS * slots * sizeof(uint32_t));
    uint32_t *w = malloc((size_t)CALLS * slots * sizeof(uint32_t));
    CHECK(ids && w);
    for (uint32_t c = 0; c < CALLS; c++) memcpy(w + (size_t)c * slots, draw_w, (size_t)slots * sizeof(uint32_t));
    b.sel = alloc_floats((uint64_t)CALLS * slots);
    b.wts = alloc_floats((uint64_t)CALLS * slots);
    b.out = alloc_floats((uint64_t)RMAX * DS4_N_EMBD);
    b.out0 = row_view(b.out, 0, DS4_N_EMBD);
    b.x0 = row_view(s->x, 0, DS4_N_EMBD);
    for (uint32_t c = 0; c < CALLS; c++) {
        b.rows_sel[c] = row_view(b.sel, c, slots);
        b.rows_wts[c] = row_view(b.wts, c, slots);
        b.one_sel[c] = row_view(b.sel, c * RMAX, used);
        b.one_wts[c] = row_view(b.wts, c * RMAX, used);
    }
    CHECK(ds4_gpu_tensor_write(b.wts, 0, w, (uint64_t)CALLS * slots * sizeof(uint32_t)));
    printf("GLM-5.3 routed experts (Q4_K gate/up/down): one row's %u selected experts occupy %llu bytes (gate %llu, "
           "up %llu, down %llu an expert; %u experts of %u x %u, the shipped file's shapes, synthetic weights)\n",
           used, (unsigned long long)(used * (b.gate_exp + b.up_exp + b.down_exp)), (unsigned long long)b.gate_exp,
           (unsigned long long)b.up_exp, (unsigned long long)b.down_exp, nexp, (unsigned)DS4_N_EMBD,
           (unsigned)DS4_N_FF_EXP);
    for (int p = 0; p < PATTERNS; p++) {
        for (uint32_t c = 0; c < CALLS; c++)
            for (uint32_t r = 0; r < RMAX; r++)
                for (uint32_t j = 0; j < used; j++) {
                    const uint32_t base = p == 0 ? draw[j] : p == 1 ? r * used + j : draw[r * used + j];
                    ids[(size_t)c * slots + r * used + j] = (base + c * (nexp / CALLS)) % nexp;
                }
        CHECK(ds4_gpu_tensor_write(b.sel, 0, ids, (uint64_t)CALLS * slots * sizeof(uint32_t)));
        const double one = routed_best_us(s, &b, 1, true);
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            const double us = routed_best_us(s, &b, rows, false);
            printf("GLM-5.3 routed experts (Q4_K gate/up/down), %u %s, %s experts", rows, rows == 1u ? "row" : "rows",
                   pattern_name[p]);
            if (p == RANDOM_EXPERTS)
                printf(" (%u distinct of %u)", distinct_experts(draw, rows * used, nexp), rows * used);
            printf(": %.1f us a layer (one row %.1f)\n", us, one);
        }
    }
    for (uint32_t c = 0; c < CALLS; c++) {
        ds4_gpu_tensor_free(b.rows_sel[c]);
        ds4_gpu_tensor_free(b.rows_wts[c]);
        ds4_gpu_tensor_free(b.one_sel[c]);
        ds4_gpu_tensor_free(b.one_wts[c]);
    }
    ds4_gpu_tensor *all[] = {b.x0, b.out0, b.out, b.wts, b.sel};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(draw);
    free(draw_w);
    free(ids);
    free(w);
}

int main(int argc, char **argv) {
    g_ds4_shape = DS4_SHAPE_GLM53;
    const bool quality = argc == 2 && strcmp(argv[1], "--quality") == 0;
    CHECK(argc == 1 || quality);
    const uint64_t embd = DS4_N_EMBD, ff = DS4_N_FF_EXP, nexp = DS4_N_EXPERT;
    uint64_t at = 0;
    ds4_tensor t[12];
    t[0] = plan(&at, DS4_TENSOR_F32, 2, embd, nexp, 1);
    t[1] = plan(&at, DS4_TENSOR_F32, 1, nexp, 1, 1);
    t[2] = plan(&at, DS4_TENSOR_Q4_K, 3, embd, ff, nexp);
    t[3] = plan(&at, DS4_TENSOR_Q4_K, 3, embd, ff, nexp);
    t[4] = plan(&at, DS4_TENSOR_Q4_K, 3, ff, embd, nexp);
    t[5] = plan(&at, DS4_TENSOR_Q8_0, 2, embd, ff, 1);
    t[6] = plan(&at, DS4_TENSOR_Q8_0, 2, embd, ff, 1);
    t[7] = plan(&at, DS4_TENSOR_Q8_0, 2, ff, embd, 1);
    t[8] = plan(&at, DS4_TENSOR_IQ2_XXS, 3, embd, ff, nexp);
    t[9] = plan(&at, DS4_TENSOR_IQ2_XXS, 3, embd, ff, nexp);
    t[10] = plan(&at, DS4_TENSOR_Q2_K, 3, ff, embd, nexp);
    t[11] = plan(&at, DS4_TENSOR_Q4_K, 2, ff, embd, 1);
    uint8_t *map = NULL;
    CHECK(posix_memalign((void **)&map, 16384, at) == 0);
    fill_f32(map, &t[0], 0.05f, true);
    fill_f32(map, &t[1], 0.5f, false);
    for (int i = 2; i < 12; i++) fill_quant(map, &t[i]);
    CHECK(ds4_gpu_set_model_map(map, at));

    ffn_state s = {0};
    s.m = (ds4_model){.map = map, .size = at, .tensors = t, .n_tensors = 12};
    s.l = (ds4_layer_weights){.ffn_gate_inp = &t[0], .ffn_exp_probs_b = &t[1], .ffn_gate_exps = &t[2],
                              .ffn_up_exps = &t[3], .ffn_down_exps = &t[4], .ffn_gate_shexp = &t[5],
                              .ffn_up_shexp = &t[6], .ffn_down_shexp = &t[7]};
    s.weights = calloc(1, sizeof(*s.weights));
    s.one = calloc(1, sizeof(*s.one));
    s.batch = calloc(1, sizeof(*s.batch));
    CHECK(s.weights && s.one && s.batch);
    const uint64_t mid_elems = (uint64_t)DS4_N_EXPERT_USED * ff;
    s.one->glm53 = true;
    s.batch->glm53 = true;
    s.one->quality = quality;
    s.batch->quality = quality;
    ds4_gpu_set_quality(quality);
    s.batch->ffn_mid_elems = mid_elems;
    s.batch->dense_hidden_max = ff;
    const uint64_t width[OUTS] = {nexp, nexp, DS4_N_EXPERT_USED, DS4_N_EXPERT_USED, ff, embd, embd, embd};
    memcpy(s.width, width, sizeof(width));
    s.x = alloc_floats((uint64_t)RMAX * embd);
    s.gate = alloc_floats(ff);
    s.up = alloc_floats(ff);
    s.mid = alloc_floats(mid_elems);
    s.tmp = alloc_floats(embd);
    s.batch_gate = alloc_floats((uint64_t)RMAX * ff);
    s.batch_up = alloc_floats((uint64_t)RMAX * ff);
    s.batch_mid = alloc_floats((uint64_t)RMAX * mid_elems);
    alloc_out(&s, &s.alone);
    alloc_out(&s, &s.rows);

    CHECK(ds4_gpu_glm53_router_weights_bf16_prepare(IL, map, at, t[0].abs_offset, (uint32_t)embd, (uint32_t)nexp));
    if (!quality) {
        fill_x(&s);
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_glm53_router_shared_mid_select_rows_prepared(s.rows.t[2], s.rows.t[3], s.rows.t[1],
                  s.rows.t[0], s.rows.t[4], map, at, IL, t[1].abs_offset, t[5].abs_offset, t[6].abs_offset,
                  (uint32_t)embd, (uint32_t)nexp, DS4_N_EXPERT_USED, (uint32_t)ff, s.x, DS4_SWIGLU_CLAMP_EXP,
                  DS4_EXPERT_WEIGHT_SCALE, 2) == 1);
        CHECK(ds4_gpu_end_commands());
        check_rows(&s);
        check_shared_weight_once_and_dense(&s);
        time_rows(&s);
        time_routed(&s);
    }
    ffn_state q2 = s;
    q2.l.ffn_gate_exps = &t[8];
    q2.l.ffn_up_exps = &t[9];
    q2.l.ffn_down_exps = &t[10];
    q2.one->routed_gate = alloc_floats(mid_elems);
    q2.one->routed_up = alloc_floats(mid_elems);
    q2.one->routed_down = alloc_floats((uint64_t)DS4_N_EXPERT_USED * embd);
    q2.batch->batch_routed_gate = alloc_floats((uint64_t)RMAX * mid_elems);
    q2.batch->batch_routed_up = alloc_floats((uint64_t)RMAX * mid_elems);
    q2.batch->batch_routed_down = alloc_floats((uint64_t)RMAX * DS4_N_EXPERT_USED * embd);
    CHECK(glm_graph_layer_uses_generic_routed_moe(&q2.l));
    check_rows_iq2(&q2, quality);
    printf("ok: GLM-5.3's session batch FFN runs router, select and shared mid of every row in one dispatch and "
           "keeps each session's one-row bits\n");
    return 0;
}
