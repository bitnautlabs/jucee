#include "../ds4_unity.c"

#define CHECK(x) do { if (!(x)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); \
} } while (0)

enum { RMAX = 16, IL = 5, OUTS = 8 };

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

static void check_rows(ffn_state *s) {
    static const uint32_t counts[] = {2, 3, 4, 5, 6, 7, 8};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 3; pass++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            fill_x(s);
            run_arms(s, rows, SESSION_ROWS);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
            run_arms(s, rows, VERIFY_ROWS);
            for (int k = 0; k < OUTS; k++) (void)compare(s, k, rows, true);
            run_arms(s, rows, OLD_BATCH);
            print_differences(s, rows, "the session batch's old kernels");
            run_arms(s, rows, VERIFY_OLD);
            print_differences(s, rows, "a verify block's old kernels");
            cases++;
        }
    }
    printf("GLM-5.3 batch and verify FFN, Q4_K experts: router logits, probs, selection, weights, shared mid, routed "
           "out, shared down and FFN out of 2 to 8 rows, batched sessions and a verify block's rows, equal each row's "
           "one-row FFN, word for word, %u cases each: PASS\n", cases);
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
    printf("GLM-5.3 batch FFN, IQ2_XXS gate/up and Q2_K down experts (the Q2 file): router logits, probs, selection, "
           "weights, %srouted out, shared down and FFN out of 1 to 16 batched sessions equal each row's "
           "one-row FFN, word for word, %u cases: PASS (routed experts %s, shared gate/up/SwiGLU %s)\n",
           concurrent ? "shared mid, " : "", cases,
           rows_form ? "on the generic rows form" : "a row at a time on the one-row call",
           concurrent ? "on the concurrent FFN's rows form" : "a row at a time on decode's serial call");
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
    ds4_tensor t[11];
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
    uint8_t *map = NULL;
    CHECK(posix_memalign((void **)&map, 16384, at) == 0);
    fill_f32(map, &t[0], 0.05f, true);
    fill_f32(map, &t[1], 0.5f, false);
    for (int i = 2; i < 11; i++) fill_quant(map, &t[i]);
    CHECK(ds4_gpu_set_model_map(map, at));

    ffn_state s = {0};
    s.m = (ds4_model){.map = map, .size = at, .tensors = t, .n_tensors = 11};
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
