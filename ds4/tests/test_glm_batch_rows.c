#include "../ds4_unity.c"

#define CHECK(x) do { if (!(x)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); \
} } while (0)

enum { RMAX = 16, CAP = 2304, ROPE_BYTES = 64, ICAP = 65600, IL = 3, ISEL = 4096 };

static uint32_t seed = 104729;
static uint32_t next_u32(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}
static float random_value(void) {
    return (float)(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

static uint64_t row_bytes_of(uint32_t type, uint64_t cols) {
    if (type == DS4_TENSOR_BF16) return cols * 2u;
    if (type == DS4_TENSOR_F32) return cols * 4u;
    return type == DS4_TENSOR_Q8_0 ? cols / 32u * 34u : cols / 256u * 144u;
}

static ds4_tensor plan(uint64_t *at, uint32_t type, uint64_t cols, uint64_t rows) {
    const uint64_t bytes = rows * row_bytes_of(type, cols);
    const ds4_tensor t = {.ndim = 2, .dim = {cols, rows}, .type = type, .abs_offset = *at,
                          .elements = cols * rows, .bytes = bytes};
    *at = (*at + bytes + 16383u) & ~(uint64_t)16383u;
    return t;
}

static void fill_quant(uint8_t *map, const ds4_tensor *t) {
    uint8_t *p = map + t->abs_offset;
    const uint64_t block = t->type == DS4_TENSOR_Q8_0 ? 34u : 144u;
    for (uint64_t b = 0; b < t->bytes / block; b++, p += block) {
        _Float16 *d = (_Float16 *)p;
        d[0] = (_Float16)(0.002f + 0.004f * (random_value() + 1.0f));
        if (t->type == DS4_TENSOR_Q4_K) d[1] = (_Float16)(0.001f + 0.002f * (random_value() + 1.0f));
        for (uint64_t i = t->type == DS4_TENSOR_Q8_0 ? 2u : 4u; i < block; i++) p[i] = (uint8_t)(next_u32() >> 24);
    }
}

static void fill_float(uint8_t *map, const ds4_tensor *t, float base, float amp) {
    for (uint64_t i = 0; i < t->elements; i++) {
        const float v = base + amp * random_value();
        if (t->type == DS4_TENSOR_F32) {
            memcpy(map + t->abs_offset + i * 4u, &v, 4);
        } else {
            uint32_t bits;
            memcpy(&bits, &v, 4);
            const uint16_t h = (uint16_t)(bits >> 16);
            memcpy(map + t->abs_offset + i * 2u, &h, 2);
        }
    }
}

static ds4_gpu_tensor *alloc_bytes(uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    CHECK(t != NULL);
    return t;
}

static void poison(ds4_gpu_tensor *t, uint64_t floats) {
    CHECK(ds4_gpu_tensor_fill_f32(t, NAN, floats));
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

typedef struct {
    ds4_gpu_tensor *kv[RMAX], *rope[RMAX], *selected[RMAX], *partial_lora[RMAX], *partial_ms[RMAX];
    ds4_gpu_tensor *batch_partial_lora[RMAX], *batch_partial_ms[RMAX];
    ds4_gpu_tensor *q, *qk_alone, *qk_batch, *heads_alone, *heads_batch, *lora;
    uint64_t split_blocks;
    bool rows_valid[RMAX];
} rows_state;

static const uint32_t q_row = 64u * 256u, lora_row = 64u * 512u, heads_row = 64u * 256u;

static void alone_step(rows_state *s, const ds4_model *m, const ds4_layer_weights *l, uint32_t i, uint32_t visible) {
    ds4_gpu_tensor *q = row_view(s->q, i, q_row), *low = row_view(s->qk_alone, i, lora_row);
    ds4_gpu_tensor *heads = row_view(s->heads_alone, i, heads_row);
    const uint32_t nope = (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT);
    CHECK(ds4_gpu_glm_qk_lowrank_typed_tensor(low, q, m->map, m->size, l->attn_k_b->abs_offset,
                                              l->attn_k_b->type, DS4_N_HEAD, DS4_N_KV_LORA, nope,
                                              DS4_N_KEY_MLA));
    if (glm_graph_indexed_decode_split_group8_available(visible)) {
        const uint32_t block_rows = glm_graph_indexed_decode_split_block_rows_for(visible);
        CHECK(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                heads, s->partial_lora[i], s->partial_ms[i], q, low, s->kv[i], s->rope[i],
                m->map, m->size, l->attn_v_b->abs_offset, l->attn_v_b->type, s->selected[i], visible,
                s->rows_valid[i], CAP, true, DS4_N_HEAD, DS4_N_KV_LORA, nope, DS4_N_ROT, DS4_N_VALUE_MLA, 0,
                block_rows, (visible + block_rows - 1u) / block_rows, 10000.0f, 1.0f, 0.0f, 1.0f,
                DS4_ROPE_YARN_BETA_FAST, DS4_ROPE_YARN_BETA_SLOW));
    } else {
        CHECK(ds4_gpu_glm_attention_indexed_decode_typed_tensor(
                heads, q, low, s->kv[i], s->rope[i], m->map, m->size, l->attn_v_b->abs_offset,
                l->attn_v_b->type, s->selected[i], visible, CAP, true, DS4_N_HEAD, DS4_N_KV_LORA, nope,
                DS4_N_ROT, DS4_N_VALUE_MLA, 0, 10000.0f, 1.0f, 0.0f, 1.0f,
                DS4_ROPE_YARN_BETA_FAST, DS4_ROPE_YARN_BETA_SLOW));
    }
    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(low);
    ds4_gpu_tensor_free(q);
}

static void old_batch_step(rows_state *s, const ds4_model *m, const ds4_layer_weights *l, uint32_t i,
                           uint32_t visible) {
    ds4_gpu_tensor *q = row_view(s->q, i, q_row), *low = row_view(s->qk_alone, i, lora_row);
    ds4_gpu_tensor *heads = row_view(s->heads_alone, i, heads_row);
    const uint32_t nope = (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT);
    CHECK(ds4_gpu_glm_qk_lowrank_typed_tensor(low, q, m->map, m->size, l->attn_k_b->abs_offset,
                                              l->attn_k_b->type, DS4_N_HEAD, DS4_N_KV_LORA, nope,
                                              DS4_N_KEY_MLA));
    CHECK(ds4_gpu_glm_attention_indexed_decode_typed_tensor(
            heads, q, low, s->kv[i], s->rope[i], m->map, m->size, l->attn_v_b->abs_offset,
            l->attn_v_b->type, s->selected[i], visible, CAP, true, DS4_N_HEAD, DS4_N_KV_LORA, nope,
            DS4_N_ROT, DS4_N_VALUE_MLA, 0, 10000.0f, 1.0f, 0.0f, 1.0f,
            DS4_ROPE_YARN_BETA_FAST, DS4_ROPE_YARN_BETA_SLOW));
    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(low);
    ds4_gpu_tensor_free(q);
}

static void core_as_meant(uint32_t rows, uint32_t as_rows) {
    if (as_rows == (glm53_graph_rows_core_enabled() ? rows : 0u)) return;
    printf("FAIL the attention core, %u sessions: %u rows ran as the rows form (switch %s)\n", rows, as_rows,
           glm53_graph_rows_core_enabled() ? "on" : "off");
    exit(1);
}

static void batch_step(rows_state *s, const ds4_model *m, const ds4_layer_weights *l, const uint32_t *visible,
                       uint32_t rows) {
    glm53_attention_row r[RMAX];
    for (uint32_t i = 0; i < rows; i++)
        r[i] = (glm53_attention_row){s->kv[i], s->rope[i], s->selected[i], s->batch_partial_lora[i],
                                     s->batch_partial_ms[i], visible[i], s->rows_valid[i]};
    uint32_t as_rows = 0;
    CHECK(glm53_attention_session_rows(s->heads_batch, s->lora, s->q, s->qk_batch, r, rows, m, l, CAP,
                                       10000.0f, 1.0f, true, &as_rows));
    core_as_meant(rows, as_rows);
}

static void same_words(const char *what, const char *types, uint32_t rows, const uint32_t *visible,
                       ds4_gpu_tensor *got, ds4_gpu_tensor *want, uint32_t row_floats) {
    uint32_t *g = words(got, (uint64_t)RMAX * row_floats), *w = words(want, (uint64_t)RMAX * row_floats);
    for (uint64_t i = 0; i < (uint64_t)RMAX * row_floats; i++) {
        const uint32_t row = (uint32_t)(i / row_floats);
        if (row >= rows) {
            if ((g[i] & 0x7fc00000u) != 0x7fc00000u) {
                printf("FAIL %s (%s), %u sessions batched: row %u past the batch was written (0x%08x)\n",
                       what, types, rows, row, g[i]);
                exit(1);
            }
            continue;
        }
        if (g[i] == w[i] && (g[i] & 0x7fc00000u) != 0x7fc00000u) continue;
        printf("FAIL %s (%s), %u sessions batched, row %u (visible %u), word %llu: batched 0x%08x alone 0x%08x\n",
               what, types, rows, row, visible[row], (unsigned long long)(i % row_floats), g[i], w[i]);
        exit(1);
    }
    free(g);
    free(w);
}

static void fill_row_inputs(rows_state *s, const uint32_t *visible, uint32_t rows) {
    float *q = malloc((size_t)RMAX * q_row * sizeof(float));
    CHECK(q != NULL);
    for (uint64_t i = 0; i < (uint64_t)RMAX * q_row; i++) q[i] = random_value();
    CHECK(ds4_gpu_tensor_write(s->q, 0, q, (uint64_t)RMAX * q_row * sizeof(float)));
    free(q);
    _Float16 *kv = malloc((size_t)CAP * 512u * sizeof(_Float16));
    CHECK(kv != NULL);
    for (uint32_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < (uint64_t)CAP * 512u; j++) kv[j] = (_Float16)(0.5f * random_value());
        CHECK(ds4_gpu_tensor_write(s->kv[i], 0, kv, (uint64_t)CAP * 512u * sizeof(_Float16)));
        CHECK(ds4_gpu_glm_fill_selected_range_tensor(s->selected[i], 0, visible[i]));
    }
    free(kv);
}

static void poison_outputs(rows_state *s) {
    poison(s->qk_alone, (uint64_t)RMAX * lora_row);
    poison(s->qk_batch, (uint64_t)RMAX * lora_row);
    poison(s->lora, (uint64_t)RMAX * lora_row);
    poison(s->heads_alone, (uint64_t)RMAX * heads_row);
    poison(s->heads_batch, (uint64_t)RMAX * heads_row);
    for (uint32_t i = 0; i < RMAX; i++) {
        poison(s->partial_lora[i], s->split_blocks * lora_row);
        poison(s->partial_ms[i], s->split_blocks * DS4_N_HEAD * 2u);
        poison(s->batch_partial_lora[i], s->split_blocks * lora_row);
        poison(s->batch_partial_ms[i], s->split_blocks * DS4_N_HEAD * 2u);
    }
}

static void check_types(rows_state *s, const ds4_model *m, const ds4_layer_weights *l, const char *types) {
    static const uint32_t visible_set[] = {2, 300, 512, 513, 1024, 1025, 2048, 2050};
    static const uint32_t counts[] = {2, 3, 4, 8, 9, 12, 16};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t visible[RMAX];
            for (uint32_t i = 0; i < rows; i++) {
                visible[i] = visible_set[(i * 3u + ci * 5u + pass * 7u) % 8u];
                s->rows_valid[i] = (i + pass) % 2u == 0u;
            }
            fill_row_inputs(s, visible, rows);
            poison_outputs(s);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) alone_step(s, m, l, i, visible[i]);
            batch_step(s, m, l, visible, rows);
            CHECK(ds4_gpu_end_commands());
            same_words("qk_low", types, rows, visible, s->qk_batch, s->qk_alone, lora_row);
            same_words("heads", types, rows, visible, s->heads_batch, s->heads_alone, heads_row);
            cases++;
        }
    }
    printf("GLM-5.3 session batch rows (%s, the attention core %s): qk_low and heads of 2, 3, 4, 8, 9, 12 and 16 "
           "sessions batched, unsplit, split by 32 and 128 rows, the sixteen-block reduce, selections taken valid "
           "and not, each arm its own partial sums, all poisoned first, equal each session alone, word for word, "
           "%u cases: PASS\n", types,
           glm53_graph_rows_core_enabled() ? "one dispatch a kernel its rows take" : "on each row's tape", cases);
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void time_rows(rows_state *s, const ds4_model *m, const ds4_layer_weights *l) {
    static const uint32_t counts[] = {2, 4, 8};
    static const uint32_t contexts[] = {400, 1500};
    for (size_t vi = 0; vi < sizeof(contexts) / sizeof(contexts[0]); vi++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t visible[RMAX];
            for (uint32_t i = 0; i < rows; i++) visible[i] = contexts[vi];
            fill_row_inputs(s, visible, rows);
            double best[3] = {1e30, 1e30, 1e30};
            for (int rep = 0; rep < 5; rep++) {
                for (int arm = 0; arm < 3; arm++) {
                    const double t0 = seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < 10; call++) {
                        if (arm == 2) batch_step(s, m, l, visible, rows);
                        else for (uint32_t i = 0; i < rows; i++)
                            (arm == 0 ? old_batch_step : alone_step)(s, m, l, i, visible[i]);
                    }
                    CHECK(ds4_gpu_end_commands());
                    const double us = (seconds() - t0) * 1e6 / 10;
                    if (us < best[arm]) best[arm] = us;
                }
            }
            printf("GLM-5.3 attention, %u sessions at %u visible rows: a row at a time %.1f us "
                   "(the batch's old kernels), %.1f us (each session's one-row kernels), rows %.1f us a layer\n",
                   rows, contexts[vi], best[0], best[1], best[2]);
        }
    }
}

enum { PROJ_ROOM = RMAX + 1, PROJ_HEAD = 64 };

static const uint32_t proj_canary = 0x7f7e5a5a;

typedef struct {
    const char *name;
    const ds4_tensor *w[3];
    int n;
    ds4_gpu_tensor *x, *x_backing, *alone[3], *rows[3], *rows_backing[3];
} proj_state;

typedef void (*proj_encode_fn)(proj_state *, const ds4_model *, uint32_t);

static void proj_alone(proj_state *p, const ds4_model *m, uint32_t rows) {
    for (uint32_t i = 0; i < rows; i++) {
        ds4_gpu_q8_0_matvec_item it[3];
        ds4_gpu_tensor *x = row_view(p->x, i, DS4_N_EMBD);
        for (int k = 0; k < p->n; k++)
            it[k] = (ds4_gpu_q8_0_matvec_item){row_view(p->alone[k], i, p->w[k]->dim[1]), p->w[k]->abs_offset,
                                               DS4_N_EMBD, p->w[k]->dim[1], x};
        CHECK(ds4_gpu_matmul_q8_0_multi_decode_tensor(it, p->n, m->map, m->size));
        for (int k = 0; k < p->n; k++) ds4_gpu_tensor_free(it[k].out);
        ds4_gpu_tensor_free(x);
    }
}

static void proj_items(const proj_state *p, ds4_gpu_q8_0_matvec_item it[3]) {
    for (int k = 0; k < p->n; k++)
        it[k] = (ds4_gpu_q8_0_matvec_item){p->rows[k], p->w[k]->abs_offset, DS4_N_EMBD, p->w[k]->dim[1], p->x};
}

static void proj_rows(proj_state *p, const ds4_model *m, uint32_t rows) {
    ds4_gpu_q8_0_matvec_item it[3];
    proj_items(p, it);
    CHECK(ds4_gpu_matmul_q8_0_multi_rows_tensor(it, p->n, rows, m->map, m->size));
}

static void proj_split(proj_state *p, const ds4_model *m, uint32_t rows) {
    ds4_gpu_q8_0_matvec_item it[3];
    CHECK(p->n == 3);
    proj_items(p, it);
    CHECK(glm53_graph_batch_kda_qkv_split(it, m, rows));
}

static void proj_split_taped(proj_state *p, const ds4_model *m, uint32_t rows) {
    CHECK(ds4_gpu_tape_begin());
    proj_split(p, m, rows);
    void *tape = ds4_gpu_tape_end();
    CHECK(tape && ds4_gpu_tape_steps(tape) == 6);
    CHECK(ds4_gpu_tapes_replay(&tape, 1));
    ds4_gpu_tape_free(tape);
}

static uint64_t proj_output_head(int k) {
    return (uint64_t)(k + 1) * PROJ_HEAD;
}

static ds4_gpu_tensor *proj_offset_view(ds4_gpu_tensor *parent, uint64_t head, uint64_t floats) {
    ds4_gpu_tensor *view = ds4_gpu_tensor_view(parent, head * sizeof(float), floats * sizeof(float));
    CHECK(view != NULL);
    return view;
}

static void proj_old(proj_state *p, const ds4_model *m, uint32_t rows) {
    for (int k = 0; k < p->n; k++)
        CHECK(glm53_graph_matmul_rows(p->rows[k], m, p->w[k], DS4_N_EMBD, (uint32_t)p->w[k]->dim[1], p->x, rows));
}

static void proj_run(proj_state *p, const ds4_model *m, uint32_t rows, proj_encode_fn encode) {
    float canary;
    memcpy(&canary, &proj_canary, sizeof(canary));
    for (int k = 0; k < p->n; k++) {
        const uint64_t room = (uint64_t)PROJ_ROOM * p->w[k]->dim[1];
        poison(p->alone[k], room);
        CHECK(ds4_gpu_tensor_fill_f32(p->rows_backing[k], canary, proj_output_head(k) + room));
    }
    CHECK(ds4_gpu_begin_commands());
    proj_alone(p, m, rows);
    encode(p, m, rows);
    CHECK(ds4_gpu_end_commands());
}

static uint64_t proj_compare(proj_state *p, int k, uint32_t rows, bool must_match) {
    const uint64_t head = proj_output_head(k), w = p->w[k]->dim[1];
    const uint64_t live = (uint64_t)rows * w, room = (uint64_t)PROJ_ROOM * w;
    uint32_t *got = words(p->rows_backing[k], head + room), *want = words(p->alone[k], live);
    for (uint64_t i = 0; i < head + room; i++) {
        if (i >= head && i < head + live) continue;
        if (got[i] == proj_canary) continue;
        printf("FAIL %s output %d, %u sessions: guard word %llu was written (0x%08x)\n",
               p->name, k, rows, (unsigned long long)i, got[i]);
        exit(1);
    }
    uint64_t differ = 0;
    for (uint64_t i = 0; i < live; i++) {
        const uint32_t row = (uint32_t)(i / w);
        const uint32_t value = got[head + i];
        if (value == want[i] && (value & 0x7fc00000u) != 0x7fc00000u) continue;
        if (must_match) {
            printf("FAIL %s output %d, %u sessions batched, row %u, word %llu: batched 0x%08x alone 0x%08x\n",
                   p->name, k, rows, row, (unsigned long long)(i % w), value, want[i]);
            exit(1);
        }
        differ++;
    }
    free(got);
    free(want);
    return differ;
}

static void fill_x(proj_state *p, uint32_t rows) {
    const uint64_t live = (uint64_t)rows * DS4_N_EMBD;
    const uint64_t room = PROJ_HEAD + (uint64_t)PROJ_ROOM * DS4_N_EMBD;
    float *h = malloc(room * sizeof(float));
    CHECK(h != NULL);
    for (uint64_t i = 0; i < room; i++)
        h[i] = i >= PROJ_HEAD && i < PROJ_HEAD + live ? random_value() : NAN;
    CHECK(ds4_gpu_tensor_write(p->x_backing, 0, h, room * sizeof(float)));
    free(h);
}

static void check_projections(proj_state *p, const ds4_model *m) {
    const bool split = p->n == 3 && ds4_gpu_matmul_q8_0_rows_read_weights_once(8);
    if (split) {
        ds4_gpu_q8_0_matvec_item it[3];
        proj_items(p, it);
        CHECK(!glm53_graph_batch_kda_qkv_split(it, m, 8));
        CHECK(!glm53_graph_batch_kda_qkv_split(it, m, PROJ_ROOM));
    }
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t rows = 1; rows <= RMAX; rows++) {
            fill_x(p, rows);
            proj_run(p, m, rows, proj_rows);
            for (int k = 0; k < p->n; k++) (void)proj_compare(p, k, rows, true);
            cases++;
            if (split && rows > 8u) {
                proj_run(p, m, rows, proj_split);
                for (int k = 0; k < p->n; k++) (void)proj_compare(p, k, rows, true);
                if (rows == 9u || rows == RMAX) {
                    proj_run(p, m, rows, proj_split_taped);
                    for (int k = 0; k < p->n; k++) (void)proj_compare(p, k, rows, true);
                }
            }
            if (rows > 8u) continue;
            proj_run(p, m, rows, proj_old);
            const bool once = ds4_gpu_matmul_q8_0_rows_read_weights_once(rows) != 0;
            uint64_t differ = 0, total = 0;
            for (int k = 0; k < p->n; k++) {
                differ += proj_compare(p, k, rows, once);
                total += (uint64_t)rows * p->w[k]->dim[1];
            }
            printf("%s, %u rows: the matvecs that read the weights once differ from each row alone in %llu of %llu "
                   "words\n", p->name, rows, (unsigned long long)differ, (unsigned long long)total);
        }
    }
    printf("%s in one rows dispatch: 1 to 16 rows (batched sessions, or a verify block's rows) equal "
           "each row's one-row fused matvec, word for word, and so do the matvecs that read the weights once at the "
           "counts a session batch takes them (2 to 8), %u cases: PASS\n", p->name, cases);
    if (split) printf("%s split after row eight: 9 through 16 rows equal each row alone; guards untouched: PASS\n",
                      p->name);
}

static void time_projections(proj_state *p, const ds4_model *m) {
    static const uint32_t counts[] = {1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const bool split = p->n == 3 && ds4_gpu_matmul_q8_0_rows_read_weights_once(8);
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t rows = counts[ci];
        const bool wide = rows > 8u;
        if (wide && !split) break;
        fill_x(p, rows);
        const proj_encode_fn arms[] = {wide ? proj_rows : proj_old, wide ? proj_split : proj_alone, proj_rows};
        const int n_arms = wide ? 2 : 3;
        double best[3] = {1e30, 1e30, 1e30};
        for (int rep = 0; rep < 6; rep++) {
            for (int i = 0; i < n_arms; i++) {
                const int arm = (i + rep) % n_arms;
                const double t0 = seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 10; call++) arms[arm](p, m, rows);
                CHECK(ds4_gpu_end_commands());
                const double us = (seconds() - t0) * 1e6 / 10;
                if (us < best[arm]) best[arm] = us;
            }
        }
        if (wide) {
            printf("%s, %u rows, same input and weights: fused rows %.1f us, split rows %.1f us a layer\n",
                   p->name, rows, best[0], best[1]);
        } else {
            printf("%s, %u rows: the plain rows matvecs %.1f us, each row's one-row fused matvec %.1f us, one rows "
                   "dispatch %.1f us a layer\n", p->name, rows, best[0], best[1], best[2]);
        }
    }
}

typedef struct {
    ds4_session *s[2][RMAX];
    ds4_glm_gpu_graph *g[2][RMAX], *batch;
    ds4_gpu_tensor *kv[RMAX], *rope[RMAX], *keys0[RMAX], *tail_k0[RMAX], *tail_gate0[RMAX];
    ds4_gpu_tensor *q, *q_rank_norm, *attn_norm, *k_rows, *gate_rows, *lora, *qk[2], *heads[2];
    uint64_t key_bytes, tail_bytes, split_blocks;
} pos_state;

static const uint32_t positions[] = {1, 300, 512, 700, 1023, 1027, 2047, 2049,
                                     2050, 2051, 4095, 4097, 32766, 32771, 65532, 65539};

static ds4_glm_gpu_graph *pos_graph(pos_state *p, int a, uint32_t i) {
    p->s[a][i] = calloc(1, sizeof(*p->s[a][i]));
    CHECK(p->s[a][i] != NULL);
    ds4_glm_gpu_graph *g = &p->s[a][i]->glm_graph;
    const uint64_t dim = DS4_N_INDEXER_HEAD_DIM;
    g->glm53 = true;
    g->compact_cache_cap = ICAP;
    g->indexer_k = alloc_bytes(dim * sizeof(float));
    g->indexer_gate = alloc_bytes(dim * sizeof(float));
    g->indexer_q = alloc_bytes((uint64_t)DS4_N_INDEXER_HEAD * dim * sizeof(float));
    g->indexer_weights = alloc_bytes((uint64_t)DS4_N_INDEXER_HEAD * sizeof(float));
    g->indexer_scores = alloc_bytes((uint64_t)(ICAP + 3u) / 4u * sizeof(float));
    g->indexer_pool_selected = alloc_bytes(1024u * sizeof(uint32_t));
    g->indexer_selected = alloc_bytes((uint64_t)ISEL * sizeof(uint32_t));
    g->attn_partial_lora = alloc_bytes(p->split_blocks * lora_row * sizeof(float));
    g->attn_partial_ms = alloc_bytes(p->split_blocks * DS4_N_HEAD * 2u * sizeof(float));
    g->layer_indexer_key_cache[IL] = alloc_bytes(p->key_bytes);
    g->layer_indexer_tail_k[IL] = alloc_bytes(p->tail_bytes);
    g->layer_indexer_tail_gate[IL] = alloc_bytes(p->tail_bytes);
    g->layer_kv_lora_cache[IL] = p->kv[i];
    g->layer_k_rope_cache[IL] = p->rope[i];
    return g;
}

static void write_random(ds4_gpu_tensor *t, uint64_t n, float amp, bool half) {
    void *h = malloc(n * (half ? sizeof(_Float16) : sizeof(float)));
    CHECK(h != NULL);
    for (uint64_t i = 0; i < n; i++) {
        if (half) ((_Float16 *)h)[i] = (_Float16)(amp * random_value());
        else ((float *)h)[i] = amp * random_value();
    }
    CHECK(ds4_gpu_tensor_write(t, 0, h, n * (half ? sizeof(_Float16) : sizeof(float))));
    free(h);
}

static void pos_setup(pos_state *p) {
    const bool f16 = glm_graph_compact_cache_is_f16() != 0;
    const uint64_t dim = DS4_N_INDEXER_HEAD_DIM;
    p->split_blocks = glm_graph_indexed_decode_split_blocks();
    p->key_bytes = (uint64_t)(ICAP + 3u) / 4u * dim * (f16 ? sizeof(uint16_t) : sizeof(float));
    p->tail_bytes = (uint64_t)DS4_GLM53_INDEX_POOL_SIZE * dim * sizeof(float);
    for (uint32_t i = 0; i < RMAX; i++) {
        p->kv[i] = alloc_bytes((uint64_t)ICAP * DS4_N_KV_LORA * sizeof(_Float16));
        write_random(p->kv[i], (uint64_t)ICAP * DS4_N_KV_LORA, 0.5f, true);
        p->rope[i] = alloc_bytes(ROPE_BYTES);
        p->keys0[i] = alloc_bytes(p->key_bytes);
        write_random(p->keys0[i], p->key_bytes / (f16 ? sizeof(uint16_t) : sizeof(float)), 0.5f, f16);
        p->tail_k0[i] = alloc_bytes(p->tail_bytes);
        write_random(p->tail_k0[i], p->tail_bytes / sizeof(float), 0.5f, false);
        p->tail_gate0[i] = alloc_bytes(p->tail_bytes);
        write_random(p->tail_gate0[i], p->tail_bytes / sizeof(float), 0.5f, false);
        for (int a = 0; a < 2; a++) p->g[a][i] = pos_graph(p, a, i);
    }
    p->batch = calloc(1, sizeof(*p->batch));
    CHECK(p->batch != NULL);
    p->batch->glm53 = true;
    p->batch->batch_indexer_q = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    p->batch->batch_indexer_weights = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * sizeof(float));
    p->q = alloc_bytes((uint64_t)RMAX * q_row * sizeof(float));
    p->q_rank_norm = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
    p->attn_norm = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
    p->k_rows = alloc_bytes((uint64_t)RMAX * dim * sizeof(float));
    p->gate_rows = alloc_bytes((uint64_t)RMAX * dim * sizeof(float));
    p->lora = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
    for (int a = 0; a < 2; a++) {
        p->qk[a] = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
        p->heads[a] = alloc_bytes((uint64_t)RMAX * heads_row * sizeof(float));
    }
}

static void pos_reset(pos_state *p) {
    const uint64_t dim = DS4_N_INDEXER_HEAD_DIM;
    CHECK(ds4_gpu_begin_commands());
    for (int a = 0; a < 2; a++) {
        for (uint32_t i = 0; i < RMAX; i++) {
            ds4_glm_gpu_graph *g = p->g[a][i];
            CHECK(ds4_gpu_tensor_copy(g->layer_indexer_key_cache[IL], 0, p->keys0[i], 0, p->key_bytes));
            CHECK(ds4_gpu_tensor_copy(g->layer_indexer_tail_k[IL], 0, p->tail_k0[i], 0, p->tail_bytes));
            CHECK(ds4_gpu_tensor_copy(g->layer_indexer_tail_gate[IL], 0, p->tail_gate0[i], 0, p->tail_bytes));
        }
    }
    CHECK(ds4_gpu_end_commands());
    for (int a = 0; a < 2; a++) {
        for (uint32_t i = 0; i < RMAX; i++) {
            ds4_glm_gpu_graph *g = p->g[a][i];
            poison(g->indexer_k, dim);
            poison(g->indexer_gate, dim);
            poison(g->indexer_q, (uint64_t)DS4_N_INDEXER_HEAD * dim);
            poison(g->indexer_weights, DS4_N_INDEXER_HEAD);
            poison(g->indexer_scores, (uint64_t)(ICAP + 3u) / 4u);
            poison(g->indexer_pool_selected, 1024u);
            poison(g->indexer_selected, ISEL);
            poison(g->attn_partial_lora, p->split_blocks * lora_row);
            poison(g->attn_partial_ms, p->split_blocks * DS4_N_HEAD * 2u);
        }
        poison(p->qk[a], (uint64_t)RMAX * lora_row);
        poison(p->heads[a], (uint64_t)RMAX * heads_row);
    }
    poison(p->k_rows, (uint64_t)RMAX * dim);
    poison(p->batch->batch_indexer_q, (uint64_t)RMAX * DS4_N_INDEXER_HEAD * dim);
    poison(p->batch->batch_indexer_weights, (uint64_t)RMAX * DS4_N_INDEXER_HEAD);
    poison(p->gate_rows, (uint64_t)RMAX * dim);
    poison(p->lora, (uint64_t)RMAX * lora_row);
}

static void pos_pool_update(const ds4_model *m, const ds4_layer_weights *l, ds4_glm_gpu_graph *g,
                            ds4_gpu_tensor *k, ds4_gpu_tensor *gate, uint32_t pos) {
    CHECK(ds4_gpu_glm53_indexer_pool_update_tensor(
            g->layer_indexer_key_cache[IL], g->layer_indexer_tail_k[IL], g->layer_indexer_tail_gate[IL], k, gate,
            m->map, m->size, l->indexer_k_norm->abs_offset, l->indexer_k_norm_b->abs_offset,
            l->indexer_compressor_ape->abs_offset, pos, 1, ICAP, DS4_N_INDEXER_HEAD_DIM,
            DS4_GLM53_INDEX_POOL_SIZE, 1.0e-6f, glm_graph_compact_cache_is_f16()));
}

static void pos_alone(pos_state *p, const ds4_model *m, const ds4_layer_weights *l, uint32_t i, uint32_t pos) {
    ds4_glm_gpu_graph *g = p->g[0][i];
    ds4_gpu_tensor *x = row_view(p->attn_norm, i, DS4_N_EMBD), *qr = row_view(p->q_rank_norm, i, DS4_N_LORA_Q);
    ds4_gpu_tensor *q = row_view(p->q, i, q_row), *low = row_view(p->qk[0], i, lora_row);
    ds4_gpu_tensor *heads = row_view(p->heads[0], i, heads_row);
    const uint32_t nope = (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT);
    const bool f16 = glm_graph_compact_cache_is_f16() != 0;
    const ds4_gpu_matvec_item kg[2] = {
        {g->indexer_k, l->indexer_attn_k->abs_offset, DS4_N_EMBD, DS4_N_INDEXER_HEAD_DIM, x},
        {g->indexer_gate, l->indexer_compressor_gate->abs_offset, DS4_N_EMBD, DS4_N_INDEXER_HEAD_DIM, x},
    };
    if (!ds4_gpu_core_matmul_bf16_multi_decode_tensor(kg, 2, m->map, m->size)) {
        CHECK(glm53_graph_matmul_rows(g->indexer_k, m, l->indexer_attn_k, DS4_N_EMBD, DS4_N_INDEXER_HEAD_DIM, x, 1));
        CHECK(glm53_graph_matmul_rows(g->indexer_gate, m, l->indexer_compressor_gate, DS4_N_EMBD,
                                      DS4_N_INDEXER_HEAD_DIM, x, 1));
    }
    pos_pool_update(m, l, g, g->indexer_k, g->indexer_gate, pos);
    const uint32_t visible = pos + 1u;
    uint32_t count = visible, prefix = 0;
    if (visible <= glm_graph_dense_compact_attention_limit(g))
        CHECK(ds4_gpu_glm_fill_selected_range_tensor(g->indexer_selected, 0, visible));
    else
        CHECK(glm_graph_indexer_select_one(g, m, l, IL, pos, qr, x, false, NULL, &count, &prefix));
    CHECK(ds4_gpu_glm_qk_lowrank_typed_tensor(low, q, m->map, m->size, l->attn_k_b->abs_offset, l->attn_k_b->type,
                                              DS4_N_HEAD, DS4_N_KV_LORA, nope, DS4_N_KEY_MLA));
    if (glm_graph_indexed_decode_split_group8_available(count)) {
        const uint32_t block_rows = glm_graph_indexed_decode_split_block_rows_for(count);
        CHECK(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                heads, g->attn_partial_lora, g->attn_partial_ms, q, low, g->layer_kv_lora_cache[IL],
                g->layer_k_rope_cache[IL], m->map, m->size, l->attn_v_b->abs_offset, l->attn_v_b->type,
                g->indexer_selected, count, prefix == 0u, ICAP, f16, DS4_N_HEAD, DS4_N_KV_LORA, nope, DS4_N_ROT,
                DS4_N_VALUE_MLA, 0, block_rows, (count + block_rows - 1u) / block_rows, 10000.0f, 1.0f, 0.0f,
                1.0f, DS4_ROPE_YARN_BETA_FAST, DS4_ROPE_YARN_BETA_SLOW));
    } else {
        CHECK(ds4_gpu_glm_attention_indexed_decode_typed_tensor(
                heads, q, low, g->layer_kv_lora_cache[IL], g->layer_k_rope_cache[IL], m->map, m->size,
                l->attn_v_b->abs_offset, l->attn_v_b->type, g->indexer_selected, count, ICAP, f16, DS4_N_HEAD,
                DS4_N_KV_LORA, nope, DS4_N_ROT, DS4_N_VALUE_MLA, 0, 10000.0f, 1.0f, 0.0f, 1.0f,
                DS4_ROPE_YARN_BETA_FAST, DS4_ROPE_YARN_BETA_SLOW));
    }
    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(low);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(qr);
    ds4_gpu_tensor_free(x);
}

static void taped_as_meant(const char *stage, uint32_t rows, ds4_rows_taped_result taped) {
    const ds4_rows_taped_result want = rows >= 2u && rows <= DS4_ROWS_TAPED_MAX && glm53_graph_batch_tapes_enabled() ?
        DS4_ROWS_TAPED_REPLAYED : DS4_ROWS_TAPED_UNRECORDED;
    if (taped == want) return;
    printf("FAIL %s, %u sessions: %s (glm53_rows_taped returned %d, tapes %s)\n", stage, rows,
           want == DS4_ROWS_TAPED_REPLAYED ? "the rows did not replay from tapes" :
                                             "the rows did not run a row at a time",
           (int)taped, glm53_graph_batch_tapes_enabled() ? "on" : "off");
    exit(1);
}

static void pos_batch(pos_state *p, const ds4_model *m, const ds4_layer_weights *l, const uint32_t *pos,
                      uint32_t rows) {
    CHECK(glm53_indexer_kg_session_rows(p->k_rows, p->gate_rows, m, l, p->attn_norm, rows));
    ds4_decode_item items[RMAX];
    for (uint32_t i = 0; i < rows; i++) {
        p->s[1][i]->checkpoint.len = (int)pos[i];
        items[i] = (ds4_decode_item){.session = p->s[1][i]};
    }
    p->batch->batch_indexer_k = p->k_rows;
    p->batch->batch_indexer_gate = p->gate_rows;
    p->batch->batch_q_rank_norm = p->q_rank_norm;
    p->batch->batch_attn_norm = p->attn_norm;
    bool any_indexed = false;
    for (uint32_t i = 0; i < rows; i++)
        if (pos[i] + 1u > glm_graph_dense_compact_attention_limit(p->g[1][i])) any_indexed = true;
    const bool q_rows = any_indexed && glm53_indexer_q_session_rows(p->batch, m, l, rows);
    if (q_rows != (any_indexed && glm53_graph_rows_indexer_q_enabled())) {
        printf("FAIL the indexer's query and weight projections %s as rows, %u sessions (switch %s)\n",
               q_rows ? "ran" : "did not run", rows, glm53_graph_rows_indexer_q_enabled() ? "on" : "off");
        exit(1);
    }
    glm53_attention_row r[RMAX];
    bool done[RMAX] = {0};
    const int pooled = glm53_dsa_pool_fill_session_rows(items, p->batch, m, l, IL, true, r, done, rows);
    if (pooled != (glm53_graph_rows_pool_enabled() ? 1 : 0)) {
        printf("FAIL the pooled-key update and fill, %u sessions: the rows form %s (switch %s)\n", rows,
               pooled > 0 ? "ran" : pooled < 0 ? "failed" : "did not run",
               glm53_graph_rows_pool_enabled() ? "on" : "off");
        exit(1);
    }
    uint32_t on_tape = 0, indexed = 0;
    for (uint32_t i = 0; i < rows; i++) indexed += pos[i] + 1u > glm_graph_dense_compact_attention_limit(p->g[1][i]);
    glm53_dsa_select_rows select = {items, p->batch, m, l, IL, true, r, q_rows, pooled > 0, NULL};
    const ds4_rows_taped_result taped = glm53_dsa_select_taped(&select, rows, pooled > 0 ? done : NULL, &on_tape);
    if (on_tape != (pooled > 0 ? indexed : rows)) {
        printf("FAIL the selection, %u sessions, %u past 2,051 positions: %u rows stayed on the tape\n", rows,
               indexed, on_tape);
        exit(1);
    }
    taped_as_meant("the pooled-key update and selection", on_tape, taped);
    uint32_t as_rows = 0;
    CHECK(glm53_attention_session_rows(p->heads[1], p->lora, p->q, p->qk[1], r, rows, m, l, ICAP, 10000.0f, 1.0f,
                                       true, &as_rows));
    core_as_meant(rows, as_rows);
}

static void same_buffer(const char *what, uint32_t row, uint32_t pos, ds4_gpu_tensor *got, ds4_gpu_tensor *want,
                        uint64_t bytes) {
    uint32_t *g = words(got, bytes / 4u), *w = words(want, bytes / 4u);
    for (uint64_t k = 0; k < bytes / 4u; k++) {
        if (g[k] == w[k]) continue;
        printf("FAIL %s, row %u at position %u, word %llu: batched 0x%08x alone 0x%08x\n", what, row, pos,
               (unsigned long long)k, g[k], w[k]);
        exit(1);
    }
    free(g);
    free(w);
}

static void fill_pos_inputs(pos_state *p) {
    write_random(p->q, (uint64_t)RMAX * q_row, 1.0f, false);
    write_random(p->q_rank_norm, (uint64_t)RMAX * DS4_N_LORA_Q, 1.0f, false);
    write_random(p->attn_norm, (uint64_t)RMAX * DS4_N_EMBD, 1.0f, false);
}

static void check_positions(pos_state *p, const ds4_model *m, const ds4_layer_weights *l) {
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16};
    const uint32_t n_pos = (uint32_t)(sizeof(positions) / sizeof(positions[0]));
    uint32_t cases = 0, indexed = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t pos[RMAX], visible[RMAX];
            for (uint32_t i = 0; i < rows; i++) {
                pos[i] = positions[(i * 5u + ci * 3u + pass * 7u) % n_pos];
                visible[i] = pos[i] + 1u;
                if (visible[i] > glm_graph_dense_compact_attention_limit(p->g[0][0])) indexed++;
            }
            fill_pos_inputs(p);
            pos_reset(p);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) pos_alone(p, m, l, i, pos[i]);
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_begin_commands());
            pos_batch(p, m, l, pos, rows);
            CHECK(ds4_gpu_end_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *a = p->g[0][i], *b = p->g[1][i];
                same_buffer("pooled indexer keys", i, pos[i], b->layer_indexer_key_cache[IL],
                            a->layer_indexer_key_cache[IL], p->key_bytes);
                same_buffer("indexer tail keys", i, pos[i], b->layer_indexer_tail_k[IL],
                            a->layer_indexer_tail_k[IL], p->tail_bytes);
                same_buffer("indexer tail gates", i, pos[i], b->layer_indexer_tail_gate[IL],
                            a->layer_indexer_tail_gate[IL], p->tail_bytes);
                same_buffer("selected rows", i, pos[i], b->indexer_selected, a->indexer_selected,
                            (uint64_t)ISEL * sizeof(uint32_t));
            }
            same_words("qk_low", "positions to 65,539", rows, visible, p->qk[1], p->qk[0], lora_row);
            same_words("heads", "positions to 65,539", rows, visible, p->heads[1], p->heads[0], heads_row);
            cases++;
        }
    }
    printf("GLM-5.3 session batch at any position: pooled indexer keys, selected rows, qk_low and heads of 1 to 8, "
           "9, 12 and 16 sessions at positions from 1 to 65,539 (unsplit, split by 32 and by 128 rows, exactly 2,048 "
           "rows) equal each session's one-row step, word for word, %u cases, %u "
           "rows on their own indexer top-k, the pooled-key update and fill %s: PASS\n", cases, indexed,
           glm53_graph_rows_pool_enabled() ? "one dispatch each for every session" : "on each row's tape");
}

static void time_positions(pos_state *p, const ds4_model *m, const ds4_layer_weights *l) {
    static const uint32_t counts[] = {2, 4, 8};
    static const uint32_t at[] = {4097, 32771, 65539};
    for (size_t ai = 0; ai < sizeof(at) / sizeof(at[0]); ai++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t pos[RMAX];
            for (uint32_t i = 0; i < rows; i++) pos[i] = at[ai];
            fill_pos_inputs(p);
            double best[2] = {1e30, 1e30};
            for (int rep = 0; rep < 5; rep++) {
                for (int arm = 0; arm < 2; arm++) {
                    const double t0 = seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < 10; call++) {
                        if (arm == 0) for (uint32_t i = 0; i < rows; i++) pos_alone(p, m, l, i, pos[i]);
                        else pos_batch(p, m, l, pos, rows);
                    }
                    CHECK(ds4_gpu_end_commands());
                    const double us = (seconds() - t0) * 1e6 / 10;
                    if (us < best[arm]) best[arm] = us;
                }
            }
            printf("GLM-5.3 attention with its indexer, %u sessions at position %u: taking turns on each "
                   "session's one-row step %.1f us, the batch %.1f us a layer\n", rows, at[ai], best[0], best[1]);
        }
    }
}

static void norm_store_rows(const ds4_model *m, const ds4_tensor *qn, const ds4_tensor *kvn, ds4_gpu_tensor *qout,
                            ds4_gpu_tensor *q, ds4_gpu_tensor *cache, ds4_gpu_tensor *rope, ds4_gpu_tensor *kvr,
                            uint32_t pos0, uint32_t n, uint32_t cap) {
    CHECK(ds4_gpu_glm_qkv_norm_store_compact_kv_tensor(qout, q, m->map, m->size, qn->abs_offset, DS4_N_LORA_Q, cache,
                                                       rope, kvr, kvn->abs_offset, pos0, n, cap,
                                                       DS4_N_KV_LORA + DS4_N_ROT, DS4_N_KV_LORA, DS4_N_ROT,
                                                       glm_graph_compact_cache_is_f16(), DS4_RMS_EPS));
}

static void norm_store_alone(const ds4_model *m, const ds4_tensor *qn, const ds4_tensor *kvn, ds4_gpu_tensor *qout,
                             ds4_gpu_tensor *q, ds4_gpu_tensor *cache, ds4_gpu_tensor *rope, ds4_gpu_tensor *kvr,
                             uint32_t pos0, uint32_t n, uint32_t cap) {
    for (uint32_t t = 0; t < n; t++) {
        ds4_gpu_tensor *oi = row_view(qout, t, DS4_N_LORA_Q), *qi = row_view(q, t, DS4_N_LORA_Q);
        ds4_gpu_tensor *ki = row_view(kvr, t, DS4_N_KV_LORA + DS4_N_ROT);
        norm_store_rows(m, qn, kvn, oi, qi, cache, rope, ki, pos0 + t, 1, cap);
        ds4_gpu_tensor_free(ki);
        ds4_gpu_tensor_free(qi);
        ds4_gpu_tensor_free(oi);
    }
}

static void check_norm_store(const ds4_model *m, const ds4_tensor *qn, const ds4_tensor *kvn) {
    static const uint32_t counts[] = {1, 2, 3, 4, 8};
    static const uint32_t starts[] = {100, 2047, 4093, 32766};
    const uint32_t cap = 32776u, q_n = DS4_N_LORA_Q, raw = DS4_N_KV_LORA + DS4_N_ROT;
    const uint64_t cache_words =
        (uint64_t)cap * DS4_N_KV_LORA * (glm_graph_compact_cache_is_f16() ? 2u : 4u) / 4u;
    ds4_gpu_tensor *cache[2], *rope[2], *qout[2];
    for (int a = 0; a < 2; a++) {
        cache[a] = alloc_bytes(cache_words * 4u);
        rope[a] = alloc_bytes(ROPE_BYTES + (uint64_t)cap * DS4_N_ROT * sizeof(float));
        qout[a] = alloc_bytes((uint64_t)RMAX * q_n * sizeof(float));
    }
    ds4_gpu_tensor *q = alloc_bytes((uint64_t)RMAX * q_n * sizeof(float));
    ds4_gpu_tensor *kvr = alloc_bytes((uint64_t)RMAX * raw * sizeof(float));
    ds4_gpu_tensor *qold = alloc_bytes((uint64_t)RMAX * q_n * sizeof(float));
    uint32_t cases = 0;
    uint64_t old_differ = 0, old_total = 0;
    for (size_t si = 0; si < sizeof(starts) / sizeof(starts[0]); si++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t n = counts[ci], pos0 = starts[si];
            write_random(q, (uint64_t)RMAX * q_n, 1.0f, false);
            write_random(kvr, (uint64_t)RMAX * raw, 1.0f, false);
            for (int a = 0; a < 2; a++) {
                poison(qout[a], (uint64_t)RMAX * q_n);
                poison(cache[a], cache_words);
            }
            poison(qold, (uint64_t)RMAX * q_n);
            CHECK(ds4_gpu_begin_commands());
            norm_store_rows(m, qn, kvn, qout[1], q, cache[1], rope[1], kvr, pos0, n, cap);
            norm_store_alone(m, qn, kvn, qout[0], q, cache[0], rope[0], kvr, pos0, n, cap);
            CHECK(ds4_gpu_rms_norm_weight_rows_tensor(qold, q, m->map, m->size, qn->abs_offset, q_n, n,
                                                      DS4_RMS_EPS));
            CHECK(ds4_gpu_end_commands());
            uint32_t visible[RMAX];
            for (uint32_t t = 0; t < n; t++) visible[t] = pos0 + t + 1u;
            same_words("q/kv norm and store, q rows", "one session, consecutive positions", n, visible, qout[1],
                       qout[0], q_n);
            same_buffer("q/kv norm and store, the cache", 0, pos0, cache[1], cache[0], cache_words * 4u);
            uint32_t *o = words(qold, (uint64_t)n * q_n), *w = words(qout[0], (uint64_t)n * q_n);
            for (uint64_t i = 0; i < (uint64_t)n * q_n; i++) old_differ += o[i] != w[i];
            old_total += (uint64_t)n * q_n;
            free(o);
            free(w);
            cases++;
        }
    }
    printf("GLM-5.3 q/kv norms and cache store over a verify block's rows (one session, consecutive positions from "
           "100 to 32,773): 1, 2, 3, 4 and 8 rows in one call equal one call a row, word for word, q rows and the "
           "whole cache, %u cases: PASS; the plain rows norm a verify block's q_b read differs from it in %llu of "
           "%llu words\n", cases, (unsigned long long)old_differ, (unsigned long long)old_total);
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t n = counts[ci];
        double best[3] = {1e30, 1e30, 1e30};
        for (int rep = 0; rep < 5; rep++) {
            for (int arm = 0; arm < 3; arm++) {
                const double t0 = seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 10; call++) {
                    if (arm == 0) {
                        CHECK(ds4_gpu_rms_norm_weight_rows_tensor(qold, q, m->map, m->size, qn->abs_offset, q_n, n,
                                                                  DS4_RMS_EPS));
                        norm_store_rows(m, qn, kvn, qout[1], q, cache[1], rope[1], kvr, 4093u, n, cap);
                    } else if (arm == 1) {
                        norm_store_alone(m, qn, kvn, qout[0], q, cache[0], rope[0], kvr, 4093u, n, cap);
                    } else {
                        norm_store_rows(m, qn, kvn, qout[1], q, cache[1], rope[1], kvr, 4093u, n, cap);
                    }
                }
                CHECK(ds4_gpu_end_commands());
                const double us = (seconds() - t0) * 1e6 / 10;
                if (us < best[arm]) best[arm] = us;
            }
        }
        printf("GLM-5.3 q/kv norms and store, %u rows: a verify block's old plain norm then the store %.1f us, one "
               "call a row %.1f us, one call for the rows %.1f us a layer\n", n, best[0], best[1], best[2]);
    }
}

static ds4_session *tape_session(void) {
    ds4_session *t = calloc(1, sizeof(*t));
    CHECK(t != NULL);
    t->glm_graph.glm53 = true;
    return t;
}

static void check_norm_store_sessions(const ds4_model *m, ds4_tensor *qn, ds4_tensor *kvn) {
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16};
    static const uint32_t starts[] = {100, 2047, 2050, 4093, 7, 3001, 1027, 4100};
    const uint32_t cap = 4104u, q_n = DS4_N_LORA_Q, raw = DS4_N_KV_LORA + DS4_N_ROT;
    const uint64_t cache_words =
        (uint64_t)cap * DS4_N_KV_LORA * (glm_graph_compact_cache_is_f16() ? 2u : 4u) / 4u;
    const uint64_t rope_words = (ROPE_BYTES + (uint64_t)cap * DS4_N_ROT * sizeof(float)) / 4u;
    ds4_session *sess[2][RMAX];
    for (int a = 0; a < 2; a++) {
        for (uint32_t i = 0; i < RMAX; i++) {
            sess[a][i] = tape_session();
            ds4_glm_gpu_graph *g = &sess[a][i]->glm_graph;
            g->compact_cache_cap = cap;
            g->layer_kv_lora_cache[IL] = alloc_bytes(cache_words * 4u);
            g->layer_k_rope_cache[IL] = alloc_bytes(rope_words * 4u);
        }
    }
    ds4_gpu_tensor *qout[2] = {alloc_bytes((uint64_t)RMAX * q_n * sizeof(float)),
                               alloc_bytes((uint64_t)RMAX * q_n * sizeof(float))};
    ds4_gpu_tensor *q = alloc_bytes((uint64_t)RMAX * q_n * sizeof(float));
    ds4_gpu_tensor *kvr = alloc_bytes((uint64_t)RMAX * raw * sizeof(float));
    ds4_glm_gpu_graph *batch = &tape_session()->glm_graph;
    batch->batch_q_rank = q;
    batch->batch_q_rank_norm = qout[1];
    batch->batch_kv_raw = kvr;
    batch->kv_raw_dim = raw;
    const ds4_layer_weights l = {.attn_q_a_norm = qn, .attn_kv_a_norm = kvn};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t pos[RMAX], visible[RMAX];
            ds4_decode_item items[RMAX];
            write_random(q, (uint64_t)RMAX * q_n, 1.0f, false);
            write_random(kvr, (uint64_t)RMAX * raw, 1.0f, false);
            for (int a = 0; a < 2; a++) {
                poison(qout[a], (uint64_t)RMAX * q_n);
                for (uint32_t i = 0; i < RMAX; i++) {
                    poison(sess[a][i]->glm_graph.layer_kv_lora_cache[IL], cache_words);
                    poison(sess[a][i]->glm_graph.layer_k_rope_cache[IL], rope_words);
                }
            }
            for (uint32_t i = 0; i < rows; i++) {
                pos[i] = starts[(i * 3u + ci + pass * 5u) % 8u];
                visible[i] = pos[i] + 1u;
                sess[1][i]->checkpoint.len = (int)pos[i];
                items[i] = (ds4_decode_item){.session = sess[1][i]};
            }
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *g = &sess[0][i]->glm_graph;
                ds4_gpu_tensor *oi = row_view(qout[0], i, q_n), *qi = row_view(q, i, q_n), *ki = row_view(kvr, i, raw);
                norm_store_rows(m, qn, kvn, oi, qi, g->layer_kv_lora_cache[IL], g->layer_k_rope_cache[IL], ki, pos[i],
                                1, cap);
                ds4_gpu_tensor_free(ki);
                ds4_gpu_tensor_free(qi);
                ds4_gpu_tensor_free(oi);
            }
            const int sessions = glm53_dsa_norm_store_session_rows(items, batch, m, &l, IL, raw, rows);
            if (sessions != (glm53_graph_rows_store_enabled() ? 1 : 0)) {
                printf("FAIL the q/kv norms and cache store, %u sessions: the rows form %s (switch %s)\n", rows,
                       sessions > 0 ? "ran" : sessions < 0 ? "failed" : "did not run",
                       glm53_graph_rows_store_enabled() ? "on" : "off");
                exit(1);
            }
            glm53_dsa_store_rows store = {items, batch, m, &l, IL, raw};
            if (sessions == 0)
                taped_as_meant("the q/kv norms and cache store", rows,
                               glm53_rows_taped(rows, glm53_dsa_norm_store_row, &store));
            CHECK(ds4_gpu_end_commands());
            same_words("q/kv norm and store, q rows", "sessions at unrelated positions", rows, visible, qout[1],
                       qout[0], q_n);
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *b = &sess[1][i]->glm_graph, *a = &sess[0][i]->glm_graph;
                same_buffer("q/kv norm and store, the session's latent cache", i, pos[i],
                            b->layer_kv_lora_cache[IL], a->layer_kv_lora_cache[IL], cache_words * 4u);
                same_buffer("q/kv norm and store, the session's rope cache", i, pos[i],
                            b->layer_k_rope_cache[IL], a->layer_k_rope_cache[IL], rope_words * 4u);
            }
            cases++;
        }
    }
    printf("GLM-5.3 session batch q/kv norms and cache store (%s): 1 to 8, 9, 12 and 16 sessions at unrelated "
           "positions, below and past 2,051 and at every residue mod 4, equal each session's one-row call, q rows "
           "and both caches word for word, %u cases: PASS\n",
           glm53_graph_rows_store_enabled() ? "one dispatch, each row its session's caches" :
           glm53_graph_batch_tapes_enabled() ? "replayed side by side" : "a row at a time", cases);
}

static void check_kda_sessions(const ds4_model *m, const ds4_layer_weights *l) {
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16};
    const uint64_t proj = (uint64_t)DS4_N_KDA_HEAD * DS4_N_KDA_HEAD_DIM;
    const uint64_t conv_words = 3u * (DS4_N_KDA_CONV - 1u) * proj, rec_words = proj * DS4_N_KDA_HEAD_DIM;
    ds4_session *sess[2][RMAX];
    ds4_gpu_tensor *conv0[RMAX], *rec0[RMAX];
    for (uint32_t i = 0; i < RMAX; i++) {
        conv0[i] = alloc_bytes(conv_words * sizeof(float));
        write_random(conv0[i], conv_words, 0.5f, false);
        rec0[i] = alloc_bytes(rec_words * sizeof(float));
        write_random(rec0[i], rec_words, 0.05f, false);
        for (int a = 0; a < 2; a++) {
            sess[a][i] = tape_session();
            ds4_glm_gpu_graph *g = &sess[a][i]->glm_graph;
            g->kda_h0 = 0;
            g->kda_nh = (uint32_t)DS4_N_KDA_HEAD;
            g->layer_kda_conv_state[IL] = alloc_bytes(conv_words * sizeof(float));
            g->layer_kda_recurrent_state[IL] = alloc_bytes(rec_words * sizeof(float));
        }
    }
    ds4_glm_gpu_graph *batch = &tape_session()->glm_graph;
    ds4_gpu_tensor **in[6] = {&batch->batch_kda_q, &batch->batch_kda_k, &batch->batch_kda_v,
                              &batch->batch_kda_raw_gate, &batch->batch_kda_raw_beta, &batch->batch_kda_output_gate};
    const uint64_t width[6] = {proj, proj, proj, proj, DS4_N_KDA_HEAD, proj};
    for (int k = 0; k < 6; k++) *in[k] = alloc_bytes((uint64_t)RMAX * width[k] * sizeof(float));
    batch->batch_kda_out = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
    ds4_gpu_tensor *alone = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            uint32_t visible[RMAX];
            ds4_decode_item items[RMAX];
            for (int k = 0; k < 6; k++) write_random(*in[k], (uint64_t)RMAX * width[k], 1.0f, false);
            poison(alone, (uint64_t)RMAX * proj);
            poison(batch->batch_kda_out, (uint64_t)RMAX * proj);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < RMAX; i++) {
                for (int a = 0; a < 2; a++) {
                    ds4_glm_gpu_graph *g = &sess[a][i]->glm_graph;
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_conv_state[IL], 0, conv0[i], 0, conv_words * 4u));
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_recurrent_state[IL], 0, rec0[i], 0, rec_words * 4u));
                }
            }
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *g = &sess[0][i]->glm_graph;
                const glm53_kda_kernel_weights kw = glm53_kda_weights(g, l);
                ds4_gpu_tensor *v[6], *out = row_view(alone, i, proj);
                for (int k = 0; k < 6; k++) v[k] = row_view(*in[k], i, width[k]);
                CHECK(ds4_gpu_glm53_kda_decode(out, g->layer_kda_conv_state[IL], g->layer_kda_recurrent_state[IL],
                                               v[0], v[1], v[2], v[3], v[4], v[5], m->map, m->size, kw.q_conv,
                                               kw.k_conv, kw.v_conv, kw.a_log, kw.dt_bias, l->kda_o_norm->abs_offset,
                                               kw.heads, 1, DS4_KDA_GATE_LOWER_BOUND, DS4_RMS_EPS));
                for (int k = 0; k < 6; k++) ds4_gpu_tensor_free(v[k]);
                ds4_gpu_tensor_free(out);
                visible[i] = 1u;
                items[i] = (ds4_decode_item){.session = sess[1][i]};
            }
            glm53_kda_rows kda = {items, batch, m, l, IL, proj};
            const int sessions = glm53_kda_recurrence_session_rows(items, batch, m, l, IL, rows);
            if (sessions != (glm53_graph_rows_kda_enabled() ? 1 : 0)) {
                printf("FAIL the KDA recurrence, %u sessions: the rows form %s (switch %s)\n", rows,
                       sessions > 0 ? "ran" : sessions < 0 ? "failed" : "did not run",
                       glm53_graph_rows_kda_enabled() ? "on" : "off");
                exit(1);
            }
            if (sessions == 0)
                taped_as_meant("the KDA recurrence", rows, glm53_rows_taped(rows, glm53_kda_recurrence_row, &kda));
            CHECK(ds4_gpu_end_commands());
            same_words("KDA recurrence out", "sessions with their own states", rows, visible, batch->batch_kda_out,
                       alone, (uint32_t)proj);
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *b = &sess[1][i]->glm_graph, *a = &sess[0][i]->glm_graph;
                same_buffer("KDA conv state", i, 0, b->layer_kda_conv_state[IL], a->layer_kda_conv_state[IL],
                            conv_words * 4u);
                same_buffer("KDA recurrent state", i, 0, b->layer_kda_recurrent_state[IL],
                            a->layer_kda_recurrent_state[IL], rec_words * 4u);
            }
            cases++;
        }
    }
    printf("GLM-5.3 session batch KDA recurrence (%s): 1 to 8, 9, 12 and 16 sessions "
           "equal each session's one-row ds4_gpu_glm53_kda_decode, output and both states word for word, %u cases: "
           "PASS\n", glm53_graph_rows_kda_enabled() ? "one dispatch, each row its session's state" :
           glm53_graph_batch_tapes_enabled() ? "replayed side by side" : "a row at a time", cases);
}

enum { BF16_MULTI, BF16_DECODE, BF16_QKV };

typedef struct {
    const char *name;
    int kind, n;
    const ds4_tensor *w[3];
    ds4_gpu_tensor *x[3], *alone[3], *rows[3];
} bf16_case;

static uint32_t bf16_in(const bf16_case *c, int k) { return (uint32_t)c->w[k]->dim[0]; }
static uint32_t bf16_out(const bf16_case *c, int k) { return (uint32_t)c->w[k]->dim[1]; }

static void bf16_setup(bf16_case *c) {
    for (int k = 0; k < c->n; k++) {
        c->x[k] = alloc_bytes((uint64_t)RMAX * bf16_in(c, k) * sizeof(float));
        c->alone[k] = alloc_bytes((uint64_t)RMAX * bf16_out(c, k) * sizeof(float));
        c->rows[k] = alloc_bytes((uint64_t)RMAX * bf16_out(c, k) * sizeof(float));
    }
}

static bool bf16_alone(bf16_case *c, const ds4_model *m, uint32_t rows) {
    bool ok = true;
    for (uint32_t i = 0; ok && i < rows; i++) {
        ds4_gpu_tensor *xv[3] = {0}, *ov[3] = {0};
        ds4_gpu_q8_0_matvec_item it[3];
        for (int k = 0; k < c->n; k++) {
            xv[k] = row_view(c->x[c->kind == BF16_QKV ? 0 : k], i, bf16_in(c, k));
            ov[k] = row_view(c->alone[k], i, bf16_out(c, k));
            it[k] = (ds4_gpu_q8_0_matvec_item){ov[k], c->w[k]->abs_offset, bf16_in(c, k), bf16_out(c, k), xv[k]};
        }
        ok = c->kind == BF16_MULTI ?
                 ds4_gpu_core_matmul_bf16_multi_decode_tensor(it, c->n, m->map, m->size) != 0 :
             c->kind == BF16_DECODE ?
                 ds4_gpu_core_matmul_bf16(ov[0], m->map, m->size, c->w[0]->abs_offset, bf16_in(c, 0),
                                          bf16_out(c, 0), xv[0], 1) != 0 :
                 ds4_gpu_core_matmul_bf16_qkv(ov[0], ov[1], ov[2], m->map, m->size, c->w[0]->abs_offset,
                                              c->w[1]->abs_offset, c->w[2]->abs_offset, bf16_in(c, 0),
                                              bf16_out(c, 0), xv[0]) != 0;
        for (int k = 0; k < c->n; k++) {
            ds4_gpu_tensor_free(ov[k]);
            ds4_gpu_tensor_free(xv[k]);
        }
    }
    return ok;
}

static bool bf16_rows(bf16_case *c, const ds4_model *m, uint32_t rows) {
    ds4_gpu_q8_0_matvec_item it[3];
    for (int k = 0; k < c->n; k++)
        it[k] = (ds4_gpu_q8_0_matvec_item){c->rows[k], c->w[k]->abs_offset, bf16_in(c, k), bf16_out(c, k), c->x[k]};
    if (c->kind == BF16_MULTI) return ds4_gpu_core_matmul_bf16_multi_rows_tensor(it, c->n, rows, m->map, m->size) != 0;
    if (c->kind == BF16_DECODE)
        return ds4_gpu_core_matmul_bf16_decode_rows_tensor(c->rows[0], m->map, m->size, c->w[0]->abs_offset,
                                                           bf16_in(c, 0), bf16_out(c, 0), c->x[0], rows) != 0;
    return ds4_gpu_core_matmul_bf16_qkv_rows(c->rows[0], c->rows[1], c->rows[2], m->map, m->size,
                                             c->w[0]->abs_offset, c->w[1]->abs_offset, c->w[2]->abs_offset,
                                             bf16_in(c, 0), bf16_out(c, 0), c->x[0], rows) != 0;
}

static void bf16_compare(bf16_case *c, int k, uint32_t rows) {
    const uint64_t w = bf16_out(c, k), n = (uint64_t)RMAX * w;
    uint32_t *got = words(c->rows[k], n), *want = words(c->alone[k], n);
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t row = (uint32_t)(i / w);
        const bool poisoned = (got[i] & 0x7fc00000u) == 0x7fc00000u;
        if (row >= rows) {
            if (!poisoned) {
                printf("FAIL %s output %d, %u rows: row %u past the rows was written (0x%08x)\n", c->name, k, rows,
                       row, got[i]);
                exit(1);
            }
            continue;
        }
        if (got[i] == want[i] && !poisoned) continue;
        printf("FAIL %s output %d, %u rows, row %u, word %llu: rows 0x%08x one row 0x%08x\n", c->name, k, rows, row,
               (unsigned long long)(i % w), got[i], want[i]);
        exit(1);
    }
    free(got);
    free(want);
}

static bool check_bf16_case(bf16_case *c, const ds4_model *m) {
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint32_t cases = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t rows = counts[ci];
            for (int k = 0; k < c->n; k++) {
                write_random(c->x[k], (uint64_t)RMAX * bf16_in(c, k), 1.0f, false);
                poison(c->alone[k], (uint64_t)RMAX * bf16_out(c, k));
                poison(c->rows[k], (uint64_t)RMAX * bf16_out(c, k));
            }
            CHECK(ds4_gpu_begin_commands());
            const bool alone = bf16_alone(c, m, rows);
            const bool batched = bf16_rows(c, m, rows);
            CHECK(ds4_gpu_end_commands());
            if (!alone) {
                CHECK(!batched);
                printf("%s: the one-row form does not run on this GPU, and its rows form refuses too\n", c->name);
                return false;
            }
            CHECK(batched);
            for (int k = 0; k < c->n; k++) bf16_compare(c, k, rows);
            cases++;
        }
    }
    printf("%s: the rows form equals the one-row call on each row at 1 to 8 rows, word for word, %u "
           "cases: PASS\n", c->name, cases);
    return true;
}

static void check_bf16_rows(const ds4_model *m, bf16_case *cases, int n_cases) {
    for (int i = 0; i < n_cases; i++) {
        bf16_setup(&cases[i]);
        (void)check_bf16_case(&cases[i], m);
    }
    bf16_case *narrow = &cases[0];
    CHECK(setenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK", "1", 1) == 0);
    bf16_case wide_instead = {.name = "GLM-5.3 indexer key, split-K off (the wide kernel)", .kind = BF16_DECODE, .n = 1, .w = {narrow->w[0]}};
    bf16_setup(&wide_instead);
    (void)check_bf16_case(&wide_instead, m);
    CHECK(unsetenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") == 0);
    CHECK(setenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE", "1", 1) == 0);
    bf16_case row_instead = {.name = "GLM-5.3 indexer key, wide off (the plain row kernel)", .kind = BF16_DECODE, .n = 1, .w = {narrow->w[0]}};
    bf16_setup(&row_instead);
    (void)check_bf16_case(&row_instead, m);
    CHECK(unsetenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") == 0);
}

static ds4_glm_gpu_graph *gate_graph(void) {
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    CHECK(g != NULL);
    g->glm53 = true;
    g->compact_cache_cap = ICAP;
    ds4_gpu_tensor *t = alloc_bytes(16);
    g->indexer_q = g->indexer_weights = g->indexer_scores = g->indexer_pool_selected = g->indexer_selected = t;
    g->batch_attn_lora = t;
    return g;
}

static int check_indexed_opt_out(void) {
    ds4_glm_gpu_graph *g = gate_graph();
    CHECK(!glm53_graph_batch_indexed_enabled());
    CHECK(glm53_graph_batch_position_ok(g, g, 2050));
    CHECK(!glm53_graph_batch_position_ok(g, g, 2051));
    CHECK(!glm53_graph_batch_position_ok(g, g, 65539));
    printf("DS4_METAL_DISABLE_GLM_BATCH_INDEXED=1: sessions at 2,051 positions and past take turns again: PASS\n");
    return 0;
}

static void check_verify_query_refused(rows_state *s, const ds4_model *m, const ds4_layer_weights *l) {
    CHECK(ds4_gpu_glm_qk_lowrank_rows_typed_tensor(s->qk_batch, s->q, m->map, m->size, l->attn_k_b->abs_offset,
                                                   l->attn_k_b->type, DS4_N_HEAD, DS4_N_KV_LORA,
                                                   (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT), DS4_N_KEY_MLA, 2) == 0);
    printf("a verify block's query product refuses GLM-5.3 Flash's 256-wide query in one dispatch, as before the "
           "session batch's rows form: PASS\n");
}

static int check_opt_out(rows_state *s, const ds4_model *m, const ds4_layer_weights *l) {
    CHECK(!glm53_graph_batch_rows_enabled());
    check_verify_query_refused(s, m, l);
    ds4_glm_gpu_graph *g = gate_graph();
    CHECK(glm53_graph_batch_position_ok(g, g, 2050));
    CHECK(!glm53_graph_batch_position_ok(g, g, 4095));
    printf("DS4_METAL_DISABLE_GLM_BATCH_ROWS=1: sessions past 2,051 positions take turns: PASS\n");
    return 0;
}

enum { MTP_ORACLE_BOUNDARIES = 6, MTP_ORACLE_SEED_TOKENS = 7 };

typedef struct {
    int pos, next;
    float *logits;
    uint32_t cache_start;
    int drafts[2], offered[2];
    uint8_t *kv;
    bool has_drafts, reseeded, cut, masked_second;
} mtp_oracle_boundary;

typedef struct {
    ds4_tokens prompt, checkpoint;
    mtp_oracle_boundary boundaries[MTP_ORACLE_BOUNDARIES];
    int seed[MTP_ORACLE_SEED_TOKENS];
    int n;
} mtp_oracle;

static void check_mtp_frontier(ds4_session *s) {
    CHECK(s->checkpoint_valid && s->glm_mtp_have && s->glm_mtp_chain_n == 2);
    CHECK(s->glm_mtp_min_pos == s->glm_graph.mtp_cache_start);
    CHECK((uint32_t)s->checkpoint.len == s->glm_graph.mtp_cache_end);
    CHECK(s->glm_mtp_parent == ds4_session_argmax(s));
}

static void note_mtp_boundary(ds4_session *s, mtp_oracle *oracle) {
    CHECK(oracle->n < MTP_ORACLE_BOUNDARIES);
    mtp_oracle_boundary *b = &oracle->boundaries[oracle->n++];
    const int vocab = ds4_engine_vocab_size(s->engine);
    b->pos = ds4_session_pos(s);
    b->has_drafts = s->glm_mtp_have != 0;
    if (b->has_drafts) {
        const ds4_glm_gpu_graph *g = &s->glm_graph;
        b->cache_start = g->mtp_cache_start;
        memcpy(b->drafts, s->glm_mtp_chain, sizeof(b->drafts));
        const uint64_t row = (uint64_t)DS4_N_KV_LORA * glm_graph_compact_cache_elem_bytes();
        CHECK((uint32_t)b->pos == g->mtp_cache_end && b->cache_start < g->mtp_cache_end && DS4_N_ROT == 0);
        const uint64_t bytes = (g->mtp_cache_end - b->cache_start) * row;
        b->kv = xmalloc(bytes);
        CHECK(ds4_gpu_tensor_read(g->mtp_kv_lora_cache, b->cache_start * row, b->kv, bytes));
    }
    b->next = ds4_session_argmax(s);
    b->logits = xmalloc((size_t)vocab * sizeof(float));
    CHECK(ds4_session_copy_logits(s, b->logits, vocab) == vocab);
}

static float mtp_compare_logits(ds4_session *ref, const mtp_oracle_boundary *b, float *actual,
                                int lane, float tolerance) {
    const int vocab = ds4_engine_vocab_size(ref->engine);
    CHECK(ds4_session_copy_logits(ref, actual, vocab) == vocab);
    float max_abs = 0.0f;
    int worst = 0;
    for (int i = 0; i < vocab; i++) {
        uint32_t words[2];
        memcpy(&words[0], &actual[i], sizeof(words[0]));
        memcpy(&words[1], &b->logits[i], sizeof(words[1]));
        CHECK((words[0] & 0x7f800000u) != 0x7f800000u && (words[1] & 0x7f800000u) != 0x7f800000u);
        const float delta = fabsf(actual[i] - b->logits[i]);
        if (delta > max_abs) {
            max_abs = delta;
            worst = i;
        }
    }
    const int next = ds4_session_argmax(ref);
    if (max_abs > tolerance || b->next != next) {
        fprintf(stderr, "GLM MTP lane %d at checkpoint %d: batch next=%d scalar next=%d, "
                        "max_abs=%g at token %d (batch=%g scalar=%g tolerance=%g)\n",
                lane, b->pos, b->next, next, max_abs, worst, b->logits[worst], actual[worst], tolerance);
        exit(1);
    }
    return max_abs;
}

static void mtp_seed_proposals(ds4_session *s, const mtp_oracle *oracle, int keep) {
    check_mtp_frontier(s);
    const int at = s->checkpoint.len - oracle->prompt.len;
    CHECK(at >= 0 && at + 2 < MTP_ORACLE_SEED_TOKENS);
    CHECK(s->glm_mtp_parent == oracle->seed[at]);
    s->glm_mtp_chain[0] = oracle->seed[at + 1];
    s->glm_mtp_chain[1] = oracle->seed[at + 2];
    if (keep == 2) {
        int wrong = 0;
        while (wrong == s->glm_mtp_chain[1] || ds4_token_is_stop(s->engine, wrong)) wrong++;
        s->glm_mtp_chain[1] = wrong;
    }
}

static int mtp_one_row(void *ud, const int *tokens, int n) {
    (void)ud; (void)tokens;
    return n > 1 ? 1 : n;
}

static void compare_mtp_frontier(ds4_session *ref, const mtp_oracle_boundary *b,
                                 int lane, uint8_t *kv, float tolerance, float *max_delta) {
    CHECK((ref->glm_mtp_have != 0) == b->has_drafts);
    if (!b->has_drafts) return;
    check_mtp_frontier(ref);
    const ds4_glm_gpu_graph *g = &ref->glm_graph;
    CHECK(g->mtp_cache_start == b->cache_start);
    for (uint32_t i = 0; i < 2; i++) {
        if (ref->glm_mtp_chain[i] != b->drafts[i]) {
            fprintf(stderr, "GLM MTP lane %d checkpoint %d draft %u: batch=%d legacy=%d\n",
                    lane, b->pos, i, b->drafts[i], ref->glm_mtp_chain[i]);
            exit(1);
        }
    }
    const uint64_t elem = glm_graph_compact_cache_elem_bytes();
    const uint64_t row = (uint64_t)DS4_N_KV_LORA * elem;
    const uint64_t bytes = ((uint32_t)b->pos - b->cache_start) * row;
    CHECK(ds4_gpu_tensor_read(g->mtp_kv_lora_cache, b->cache_start * row, kv, bytes));
    const bool half = glm_graph_compact_cache_is_f16();
    CHECK(elem == (half ? sizeof(uint16_t) : sizeof(float)));
    float max_abs = 0.0f;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < bytes / elem; i++) {
        const float actual = half ? f16_to_f32(((uint16_t *)kv)[i]) : ((float *)kv)[i];
        const float expected = half ? f16_to_f32(((uint16_t *)b->kv)[i]) : ((float *)b->kv)[i];
        CHECK(isfinite(actual) && isfinite(expected));
        const float delta = fabsf(actual - expected);
        if (delta > max_abs) {
            max_abs = delta;
            worst = i;
        }
    }
    if (max_abs > tolerance) {
        fprintf(stderr, "GLM MTP lane %d checkpoint %d: committed KV max_abs=%g at pos %llu dim %llu "
                        "(tolerance %g)\n", lane, b->pos, max_abs,
                (unsigned long long)(b->cache_start + worst / DS4_N_KV_LORA),
                (unsigned long long)(worst % DS4_N_KV_LORA), tolerance);
        exit(1);
    }
    if (max_abs > *max_delta) *max_delta = max_abs;
}

static void replay_mtp_frontiers(ds4_session *ref, const mtp_oracle *o, int lane, int eos,
                                 char *err, size_t errlen, float tolerance, float *max_delta) {
    const size_t bytes = (size_t)ref->ctx_size * DS4_N_KV_LORA * glm_graph_compact_cache_elem_bytes();
    uint8_t *kv = xmalloc(bytes);
    for (int j = 0; j < o->n; j++) {
        const mtp_oracle_boundary *b = &o->boundaries[j];
        const int at = ds4_session_pos(ref);
        const int next = ds4_session_argmax(ref);
        if (at != b->pos) {
            CHECK(at < b->pos && !ds4_token_is_stop(ref->engine, next));
            if (b->has_drafts) {
                if (b->reseeded) {
                    CHECK(ref->glm_mtp_have);
                    memcpy(ref->glm_mtp_chain, b->offered, sizeof(b->offered));
                    if (b->masked_second) ref->glm_mtp_chain[1] = eos;
                }
                if (b->cut) ds4_session_set_block_limit(ref, mtp_one_row, NULL);
                int accepted[3];
                const int n = ds4_session_eval_speculative_argmax(ref, next, 3, eos,
                                                                 accepted, 3, err, errlen);
                ds4_session_set_block_limit(ref, NULL, NULL);
                CHECK(n == b->pos - at);
                CHECK(memcmp(accepted, o->checkpoint.v + at, (size_t)n * sizeof(accepted[0])) == 0);
            } else {
                CHECK(b->pos == at + 1 && next == o->checkpoint.v[at]);
                CHECK(ds4_session_eval(ref, next, err, errlen) == 0);
            }
        }
        CHECK(ds4_session_pos(ref) == b->pos);
        compare_mtp_frontier(ref, b, lane, kv, tolerance, max_delta);
    }
    CHECK(ref->checkpoint.len == o->checkpoint.len);
    CHECK(memcmp(ref->checkpoint.v, o->checkpoint.v, (size_t)o->checkpoint.len * sizeof(int)) == 0);
    free(kv);
}

static void mtp_native_oracle(ds4_engine *e, ds4_decode_item *items, mtp_oracle *oracle,
                              const int *expected, int width, int eos, char *err, size_t errlen) {
    int out[RMAX][DS4_BATCH_SPEC_MAX_TOKENS], got[RMAX];
    int offered[RMAX][2];
    ds4_decode_mask masks[RMAX] = {{.exclude_stop = true, .think_mode = DS4_THINK_HIGH, .eos_token = eos}};
    for (int i = 0; i < width; i++) {
        ds4_session *s = items[i].session;
        items[i].token = ds4_session_argmax(s);
        memcpy(offered[i], s->glm_mtp_chain, sizeof(offered[i]));
    }
    if (width == RMAX) {
        masks[4] = (ds4_decode_mask){.exclude_stop = true, .think_mode = DS4_THINK_HIGH,
                                    .eos_token = offered[4][1]};
        CHECK(items[4].token != offered[4][1] && offered[4][0] != offered[4][1]);
    }
    const int rc = ds4_sessions_try_batch_verify(items, masks, width, out, got, err, errlen);
    if (rc) fprintf(stderr, "GLM MTP width %d: %s (rc=%d)\n", width, err, rc);
    CHECK(rc == 0);
    for (int i = 0; i < width; i++) {
        ds4_session *s = items[i].session;
        const int start = oracle[i].boundaries[oracle[i].n - 1].pos;
        CHECK(got[i] >= 1 && got[i] <= 3);
        if (expected[i] && got[i] != expected[i]) {
            fprintf(stderr, "GLM MTP width %d lane %d kept %d rows, expected %d\n", width, i, got[i], expected[i]);
            exit(1);
        }
        CHECK(s->checkpoint.len == start + got[i] && out[i][0] == items[i].token);
        for (int j = 0; j < got[i]; j++) {
            CHECK(s->checkpoint.v[start + j] == out[i][j]);
            CHECK(out[i][j] != eos && !ds4_token_is_stop(e, out[i][j]));
        }
        for (int j = got[i]; j < DS4_BATCH_SPEC_MAX_TOKENS; j++) CHECK(out[i][j] == -1);
        const bool plain = (width == 9 && i == 0) || (width == RMAX && i == 1);
        CHECK(s->glm_chain_tail_pos == (plain ? UINT32_MAX : (uint32_t)s->checkpoint.len));
        if (s->glm_chain_tail_pos != UINT32_MAX) {
            const uint64_t bytes = (uint64_t)DS4_N_HC * DS4_N_EMBD * sizeof(float);
            same_buffer("terminal hidden state for serial redraft", (uint32_t)i, (uint32_t)s->checkpoint.len,
                        s->glm_graph.dflash_hc_rows, s->glm_graph.hc_cur, bytes);
        }
        check_mtp_frontier(s);
        note_mtp_boundary(s, &oracle[i]);
        mtp_oracle_boundary *b = &oracle[i].boundaries[oracle[i].n - 1];
        b->masked_second = width == RMAX && i == 4;
        b->reseeded = i == 2 || i == 3 || (i == 0 && width == RMAX) || b->masked_second;
        if (b->reseeded) memcpy(b->offered, offered[i], sizeof(b->offered));
        b->cut = s->block_limit != NULL;
    }
}

static void mtp_oracle_refused(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                               char *err, size_t errlen) {
    int rejected[RMAX][DS4_BATCH_SPEC_MAX_TOKENS], counts[RMAX];
    for (int i = 0; i < count; i++) counts[i] = -1;
    CHECK(ds4_sessions_try_batch_verify(items, masks, count, rejected, counts, err, errlen) ==
          DS4_BATCH_ROWS_REFUSED);
    for (int i = 0; i < count; i++) CHECK(counts[i] == -1);
}

static int check_live_mtp(const char *model) {
    CHECK(setenv("DS4_GLM_MTP_DEPTH", "2", 1) == 0);
    CHECK(unsetenv("DS4_GLM_MTP_FORCE_KEEP") == 0);
    CHECK(unsetenv("DS4_SPEC_WINDOW") == 0);
    float tolerance = 0.0f;
    const char *value = getenv("DS4_TEST_LOGIT_TOLERANCE");
    if (value && value[0]) {
        char *end = NULL;
        tolerance = strtof(value, &end);
        CHECK(end != value && *end == '\0' && isfinite(tolerance) && tolerance >= 0.0f);
    }
    const ds4_engine_options opt = {
        .model_path = model, .backend = DS4_BACKEND_METAL,
        .context_size = 4096, .placement_ctx_hint = 4096, .placement_session_count_hint = RMAX,
        .glm_mtp = true, .share_session_prefill_workspace = true,
    };
    ds4_engine *e = NULL;
    CHECK(ds4_engine_open(&e, &opt) == 0);
    CHECK(ds4_engine_is_glm53(e));
    const int eos = ds4_token_eos(e);
    ds4_decode_item items[RMAX] = {0};
    mtp_oracle oracle[RMAX] = {0};
    char err[256] = {0};
    for (int i = 0; i < RMAX; i++) {
        char text[140];
        snprintf(text, sizeof(text), "Session %d: Write a Python function that parses INI files, with a docstring.", i);
        ds4_encode_chat_prompt(e, NULL, text, DS4_THINK_NONE, &oracle[i].prompt);
        ds4_tokens *p = &oracle[i].prompt;
        if (i == 8) {
            const uint32_t limit = glm53_graph_indexer_selected_limit();
            ds4_tokens padded = {0}, filler = {0};
            ds4_tokenize_text(e, " Keep a table of section names and their values.", &filler);
            CHECK(filler.len > 0);
            const int pad = (int)limit - p->len - 2;
            CHECK(pad > 0);
            ds4_tokens_push(&padded, p->v[0]);
            for (int j = 0; j < pad; j++) ds4_tokens_push(&padded, filler.v[j % filler.len]);
            for (int j = 1; j < p->len; j++) ds4_tokens_push(&padded, p->v[j]);
            ds4_tokens_free(&filler);
            ds4_tokens_free(p);
            *p = padded;
        }
    }

    for (int i = 2; i <= 4; i++) {
        ds4_session *seed = NULL;
        CHECK(ds4_session_create(&seed, e, 4096) == 0);
        CHECK(ds4_session_sync(seed, &oracle[i].prompt, err, sizeof(err)) == 0);
        for (int j = 0; j < MTP_ORACLE_SEED_TOKENS; j++) {
            const int token = ds4_session_argmax(seed);
            CHECK(!ds4_token_is_stop(e, token));
            oracle[i].seed[j] = token;
            if (j + 1 < MTP_ORACLE_SEED_TOKENS) CHECK(ds4_session_eval(seed, token, err, sizeof(err)) == 0);
        }
        if (i == 4) {
            int *tokens = oracle[i].seed;
            while (tokens[3] == tokens[1] || tokens[3] == tokens[2] ||
                   ds4_token_is_stop_for_think_mode(e, tokens[1], DS4_THINK_HIGH) ||
                   ds4_token_is_stop_for_think_mode(e, tokens[2], DS4_THINK_HIGH) ||
                   ds4_token_is_stop_for_think_mode(e, tokens[3], DS4_THINK_HIGH)) {
                CHECK(ds4_session_pos(seed) < 4095);
                CHECK(ds4_session_eval(seed, tokens[MTP_ORACLE_SEED_TOKENS - 1], err, sizeof(err)) == 0);
                ds4_tokens_push(&oracle[i].prompt, tokens[0]);
                memmove(tokens, tokens + 1, (MTP_ORACLE_SEED_TOKENS - 1) * sizeof(*tokens));
                tokens[MTP_ORACLE_SEED_TOKENS - 1] = ds4_session_argmax(seed);
                CHECK(!ds4_token_is_stop(e, tokens[MTP_ORACLE_SEED_TOKENS - 1]));
            }
        }
        ds4_session_free(seed);
    }

    for (int i = 0; i < RMAX; i++) {
        ds4_session *s = NULL;
        CHECK(ds4_session_create(&s, e, 4096) == 0);
        CHECK(ds4_session_sync(s, &oracle[i].prompt, err, sizeof(err)) == 0);
        const int first = ds4_session_argmax(s);
        if (i == 1) {
            CHECK(!s->glm_mtp_have);
        } else {
            int seed_tokens[3];
            CHECK(ds4_session_eval_speculative_argmax(s, first, 3, eos, seed_tokens, 3, err, sizeof(err)) == 1);
            CHECK(seed_tokens[0] == first);
            check_mtp_frontier(s);
        }
        note_mtp_boundary(s, &oracle[i]);
        items[i] = (ds4_decode_item){.session = s, .token = oracle[i].boundaries[0].next};
    }
    const int expected16[RMAX] = {1, 1, 2, 3, 2};
    const int expected9[9] = {1, 0, 3, 2};
    items[0].session->glm_mtp_chain[0] = eos;
    for (int i = 2; i <= 3; i++) mtp_seed_proposals(items[i].session, &oracle[i], expected16[i]);
    mtp_seed_proposals(items[4].session, &oracle[4], 3);
    ds4_decode_mask masks[RMAX] = {0};
    masks[RMAX - 1] = (ds4_decode_mask){.exclude_stop = true, .eos_token = items[RMAX - 1].token};
    int proposed[RMAX][2];
    for (int i = 0; i < RMAX; i++) {
        const ds4_session *s = items[i].session;
        memcpy(proposed[i], s->glm_mtp_chain, sizeof(proposed[i]));
    }
    mtp_oracle_refused(items, masks, RMAX, err, sizeof(err));
    CHECK(setenv("DS4_METAL_DECODE_STAGE_PROFILE", "1", 1) == 0);
    mtp_oracle_refused(items, NULL, RMAX, err, sizeof(err));
    CHECK(unsetenv("DS4_METAL_DECODE_STAGE_PROFILE") == 0);
    CHECK(setenv("DS4_GLM_MTP_PROBE", "1", 1) == 0);
    mtp_oracle_refused(items, NULL, RMAX, err, sizeof(err));
    CHECK(unsetenv("DS4_GLM_MTP_PROBE") == 0);
    CHECK(!e->tp.bound);
    e->tp.bound = true;
    mtp_oracle_refused(items, NULL, RMAX, err, sizeof(err));
    e->tp.bound = false;
    for (int i = 0; i < RMAX; i++) {
        ds4_session *s = items[i].session;
        const mtp_oracle_boundary *b = &oracle[i].boundaries[0];
        CHECK(s->checkpoint_valid && s->checkpoint.len == b->pos && ds4_session_argmax(s) == b->next);
        CHECK(memcmp(s->logits, b->logits, DS4_N_VOCAB * sizeof(float)) == 0);
        CHECK((s->glm_mtp_have != 0) == (i != 1));
        if (i != 1) {
            check_mtp_frontier(s);
            CHECK(memcmp(proposed[i], s->glm_mtp_chain, sizeof(proposed[i])) == 0);
        }
    }
    mtp_native_oracle(e, items, oracle, expected16, RMAX, eos, err, sizeof(err));
    for (int i = 2; i <= 3; i++) mtp_seed_proposals(items[i].session, &oracle[i], expected9[i]);
    ds4_session_set_block_limit(items[0].session, mtp_one_row, NULL);
    mtp_native_oracle(e, items, oracle, expected9, 9, eos, err, sizeof(err));
    ds4_session_set_block_limit(items[0].session, NULL, NULL);

    for (int i = 0; i < RMAX; i++) {
        ds4_session *s = items[i].session;
        const int pos = s->checkpoint.len;
        const uint64_t cycles = s->glm_chain_cycles;
        int tail[3];
        const int n = ds4_session_eval_speculative_argmax(s, ds4_session_argmax(s), 3, eos,
                                                         tail, 3, err, sizeof(err));
        CHECK(n >= 1 && s->checkpoint.len == pos + n && s->glm_chain_cycles == cycles + 1);
        check_mtp_frontier(s);
        note_mtp_boundary(s, &oracle[i]);
        for (int j = 0; j < 2; j++) {
            const int next = ds4_session_argmax(s);
            CHECK(!ds4_token_is_stop(e, next));
            CHECK(ds4_session_eval(s, next, err, sizeof(err)) == 0);
            note_mtp_boundary(s, &oracle[i]);
        }
        ds4_tokens_copy(&oracle[i].checkpoint, &s->checkpoint);
        ds4_session_free(s);
    }

    float *actual = xmalloc((size_t)ds4_engine_vocab_size(e) * sizeof(float));
    float max_abs = 0.0f;
    float max_kv_delta = 0.0f;
    for (int i = 0; i < RMAX; i++) {
        mtp_oracle *o = &oracle[i];
        ds4_session *ref = NULL;
        CHECK(ds4_session_create(&ref, e, 4096) == 0);
        CHECK(ds4_session_sync(ref, &o->prompt, err, sizeof(err)) == 0);
        int at = 0;
        for (int j = o->prompt.len; j <= o->checkpoint.len; j++) {
            const int top = ds4_session_argmax(ref);
            if (at < o->n && j == o->boundaries[at].pos) {
                mtp_oracle_boundary *b = &o->boundaries[at++];
                const float delta = mtp_compare_logits(ref, b, actual, i, tolerance);
                if (delta > max_abs) max_abs = delta;
                free(b->logits);
            }
            if (j == o->checkpoint.len) break;
            CHECK(!ds4_token_is_stop(e, top));
            CHECK(ds4_session_eval(ref, top, err, sizeof(err)) == 0);
            CHECK(top == o->checkpoint.v[j]);
        }
        CHECK(at == o->n && ds4_session_pos(ref) == o->checkpoint.len);
        CHECK(memcmp(ref->checkpoint.v, o->checkpoint.v, (size_t)o->checkpoint.len * sizeof(int)) == 0);
        ds4_session_free(ref);
        CHECK(ds4_session_create(&ref, e, 4096) == 0);
        CHECK(ds4_session_sync(ref, &o->prompt, err, sizeof(err)) == 0);
        replay_mtp_frontiers(ref, o, i, eos, err, sizeof(err), tolerance, &max_kv_delta);
        ds4_session_free(ref);
        for (int j = 0; j < o->n; j++) free(o->boundaries[j].kv);
        ds4_tokens_free(&o->prompt);
        ds4_tokens_free(&o->checkpoint);
    }
    free(actual);
    ds4_engine_close(e);
    printf("GLM-5.3 MTP wavefront: 16 and 9 sessions, mixed keeps, refusal, EOS, caller cap and serial "
           "continuation, logits max_abs=%g, legacy MTP drafts equal, committed KV max_abs=%g "
           "(tolerance %g): PASS\n", max_abs, max_kv_delta, tolerance);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--mtp")) return check_live_mtp(argv[2]);
    g_ds4_shape = DS4_SHAPE_GLM53;
    const bool opt_out = argc == 2 && !strcmp(argv[1], "--opt-out");
    const bool indexed_opt_out = argc == 2 && !strcmp(argv[1], "--indexed-opt-out");
    CHECK(argc == 1 || opt_out || indexed_opt_out);
    CHECK(opt_out == !glm53_graph_batch_rows_enabled());
    CHECK(indexed_opt_out == !glm53_graph_batch_indexed_enabled());
    CHECK(glm53_graph_batch_tapes_enabled() == (!opt_out && getenv("DS4_METAL_DISABLE_GLM_BATCH_TAPES") == NULL));
    if (indexed_opt_out) return check_indexed_opt_out();
    const uint32_t nope = (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT);
    uint64_t at = 0;
    ds4_tensor kb8 = plan(&at, DS4_TENSOR_Q8_0, nope, (uint64_t)DS4_N_HEAD * DS4_N_KV_LORA);
    ds4_tensor vb8 = plan(&at, DS4_TENSOR_Q8_0, DS4_N_KV_LORA, (uint64_t)DS4_N_HEAD * DS4_N_VALUE_MLA);
    ds4_tensor kb4 = plan(&at, DS4_TENSOR_Q4_K, nope, (uint64_t)DS4_N_HEAD * DS4_N_KV_LORA);
    ds4_tensor vb4 = plan(&at, DS4_TENSOR_Q4_K, DS4_N_KV_LORA, (uint64_t)DS4_N_HEAD * DS4_N_VALUE_MLA);
    const uint64_t kda_dim = (uint64_t)DS4_N_KDA_HEAD * DS4_N_KDA_HEAD_DIM;
    ds4_tensor kda_q = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, kda_dim);
    ds4_tensor kda_k = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, kda_dim);
    ds4_tensor kda_v = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, kda_dim);
    ds4_tensor q_a = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, DS4_N_LORA_Q);
    ds4_tensor kv_a = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, DS4_N_KV_LORA);
    const uint64_t idim = DS4_N_INDEXER_HEAD_DIM;
    ds4_tensor iq = plan(&at, DS4_TENSOR_BF16, DS4_N_LORA_Q, (uint64_t)DS4_N_INDEXER_HEAD * idim);
    ds4_tensor iw = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, DS4_N_INDEXER_HEAD);
    ds4_tensor ik = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, idim);
    ds4_tensor ig = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, idim);
    ds4_tensor inw = plan(&at, DS4_TENSOR_F32, idim, 1);
    ds4_tensor inb = plan(&at, DS4_TENSOR_F32, idim, 1);
    ds4_tensor ape = plan(&at, DS4_TENSOR_BF16, idim, DS4_GLM53_INDEX_POOL_SIZE);
    ds4_tensor qnorm = plan(&at, DS4_TENSOR_F32, DS4_N_LORA_Q, 1);
    ds4_tensor kvnorm = plan(&at, DS4_TENSOR_F32, DS4_N_KV_LORA, 1);
    const uint64_t kda_hd = DS4_N_KDA_HEAD_DIM;
    ds4_tensor bq = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, kda_dim);
    ds4_tensor bk = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, kda_dim);
    ds4_tensor bv = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, kda_dim);
    ds4_tensor bo = plan(&at, DS4_TENSOR_BF16, kda_dim, DS4_N_EMBD);
    ds4_tensor bfa = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, kda_hd);
    ds4_tensor bga = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, kda_hd);
    ds4_tensor bbeta = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, DS4_N_KDA_HEAD);
    ds4_tensor bfb = plan(&at, DS4_TENSOR_BF16, kda_hd, kda_dim);
    ds4_tensor bgb = plan(&at, DS4_TENSOR_BF16, kda_hd, kda_dim);
    ds4_tensor bhead = plan(&at, DS4_TENSOR_BF16, DS4_N_EMBD, DS4_N_VOCAB);
    ds4_tensor qconv = plan(&at, DS4_TENSOR_F32, DS4_N_KDA_CONV, kda_dim);
    ds4_tensor kconv = plan(&at, DS4_TENSOR_F32, DS4_N_KDA_CONV, kda_dim);
    ds4_tensor vconv = plan(&at, DS4_TENSOR_F32, DS4_N_KDA_CONV, kda_dim);
    ds4_tensor alog = plan(&at, DS4_TENSOR_F32, DS4_N_KDA_HEAD, 1);
    ds4_tensor dtb = plan(&at, DS4_TENSOR_F32, kda_dim, 1);
    ds4_tensor onorm = plan(&at, DS4_TENSOR_F32, kda_hd, 1);
    uint8_t *map = NULL;
    CHECK(posix_memalign((void **)&map, 16384, at) == 0);
    fill_quant(map, &kb8);
    fill_quant(map, &vb8);
    fill_quant(map, &kb4);
    fill_quant(map, &vb4);
    fill_quant(map, &kda_q);
    fill_quant(map, &kda_k);
    fill_quant(map, &kda_v);
    fill_quant(map, &q_a);
    fill_quant(map, &kv_a);
    fill_float(map, &iq, 0.0f, 0.05f);
    fill_float(map, &iw, 0.0f, 0.05f);
    fill_float(map, &ik, 0.0f, 0.05f);
    fill_float(map, &ig, 0.0f, 0.5f);
    fill_float(map, &inw, 1.0f, 0.1f);
    fill_float(map, &inb, 0.0f, 0.05f);
    fill_float(map, &ape, 0.0f, 0.1f);
    fill_float(map, &qnorm, 1.0f, 0.1f);
    fill_float(map, &kvnorm, 1.0f, 0.1f);
    const ds4_tensor *bf16_weights[] = {&bq, &bk, &bv, &bo, &bfa, &bga, &bbeta, &bfb, &bgb, &bhead};
    for (size_t i = 0; i < sizeof(bf16_weights) / sizeof(bf16_weights[0]); i++)
        fill_float(map, bf16_weights[i], 0.0f, 0.05f);
    fill_float(map, &qconv, 0.0f, 0.3f);
    fill_float(map, &kconv, 0.0f, 0.3f);
    fill_float(map, &vconv, 0.0f, 0.3f);
    fill_float(map, &alog, 0.0f, 0.5f);
    fill_float(map, &dtb, 0.0f, 0.5f);
    fill_float(map, &onorm, 1.0f, 0.1f);
    CHECK(ds4_gpu_set_model_map(map, at));
    const ds4_model m = {.map = map, .size = at};

    rows_state s = {0};
    s.split_blocks = glm_graph_indexed_decode_split_blocks();
    for (uint32_t i = 0; i < RMAX; i++) {
        s.kv[i] = alloc_bytes((uint64_t)CAP * DS4_N_KV_LORA * sizeof(_Float16));
        s.rope[i] = alloc_bytes(ROPE_BYTES);
        s.selected[i] = alloc_bytes((uint64_t)CAP * sizeof(uint32_t));
        s.partial_lora[i] = alloc_bytes(s.split_blocks * lora_row * sizeof(float));
        s.partial_ms[i] = alloc_bytes(s.split_blocks * DS4_N_HEAD * 2u * sizeof(float));
        s.batch_partial_lora[i] = alloc_bytes(s.split_blocks * lora_row * sizeof(float));
        s.batch_partial_ms[i] = alloc_bytes(s.split_blocks * DS4_N_HEAD * 2u * sizeof(float));
    }
    s.q = alloc_bytes((uint64_t)RMAX * q_row * sizeof(float));
    s.qk_alone = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
    s.qk_batch = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
    s.lora = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
    s.heads_alone = alloc_bytes((uint64_t)RMAX * heads_row * sizeof(float));
    s.heads_batch = alloc_bytes((uint64_t)RMAX * heads_row * sizeof(float));

    const ds4_layer_weights q8 = {.attn_k_b = &kb8, .attn_v_b = &vb8};
    if (opt_out) return check_opt_out(&s, &m, &q8);
    const ds4_layer_weights q4 = {.attn_k_b = &kb4, .attn_v_b = &vb4};
    check_types(&s, &m, &q8, "attn_k_b and attn_v_b Q8_0, the Flash file's");
    check_verify_query_refused(&s, &m, &q8);
    check_types(&s, &m, &q4, "attn_k_b and attn_v_b Q4_K");
    time_rows(&s, &m, &q8);
    proj_state kda = {.name = "GLM-5.3 KDA q, k and v", .w = {&kda_q, &kda_k, &kda_v}, .n = 3};
    proj_state dsa = {.name = "GLM-5.3 DSA q_a and kv_a", .w = {&q_a, &kv_a}, .n = 2};
    proj_state *proj[2] = {&kda, &dsa};
    for (int p = 0; p < 2; p++) {
        const uint64_t x_room = (uint64_t)PROJ_ROOM * DS4_N_EMBD;
        proj[p]->x_backing = alloc_bytes((PROJ_HEAD + x_room) * sizeof(float));
        proj[p]->x = proj_offset_view(proj[p]->x_backing, PROJ_HEAD, x_room);
        for (int k = 0; k < proj[p]->n; k++) {
            const uint64_t room = (uint64_t)PROJ_ROOM * proj[p]->w[k]->dim[1], head = proj_output_head(k);
            proj[p]->alone[k] = alloc_bytes(room * sizeof(float));
            proj[p]->rows_backing[k] = alloc_bytes((head + room) * sizeof(float));
            proj[p]->rows[k] = proj_offset_view(proj[p]->rows_backing[k], head, room);
        }
        check_projections(proj[p], &m);
        time_projections(proj[p], &m);
        for (int k = 0; k < proj[p]->n; k++) {
            ds4_gpu_tensor_free(proj[p]->alone[k]);
            ds4_gpu_tensor_free(proj[p]->rows[k]);
            ds4_gpu_tensor_free(proj[p]->rows_backing[k]);
        }
        ds4_gpu_tensor_free(proj[p]->x);
        ds4_gpu_tensor_free(proj[p]->x_backing);
    }
    check_norm_store(&m, &qnorm, &kvnorm);
    check_norm_store_sessions(&m, &qnorm, &kvnorm);
    const ds4_layer_weights lk = {.kda_q_conv = &qconv, .kda_k_conv = &kconv, .kda_v_conv = &vconv,
                                  .kda_a_log = &alog, .kda_dt_bias = &dtb, .kda_o_norm = &onorm};
    check_kda_sessions(&m, &lk);
    bf16_case bcases[] = {
        {.name = "GLM-5.3 indexer key (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&ik}},
        {.name = "GLM-5.3 indexer key and gate (BF16, the core's one-row multi-matvec)", .kind = BF16_MULTI, .n = 2, .w = {&ik, &ig}},
        {.name = "GLM-5.3 KDA f_a, g_a and beta (BF16, the core's one-row multi-matvec)", .kind = BF16_MULTI, .n = 3, .w = {&bfa, &bga, &bbeta}},
        {.name = "GLM-5.3 KDA f_b and g_b (BF16, the core's one-row multi-matvec)", .kind = BF16_MULTI, .n = 2, .w = {&bfb, &bgb}},
        {.name = "GLM-5.3 KDA f_a (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&bfa}},
        {.name = "GLM-5.3 KDA f_b (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&bfb}},
        {.name = "GLM-5.3 KDA q (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&bq}},
        {.name = "GLM-5.3 KDA output (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&bo}},
        {.name = "GLM-5.3 output head (BF16, the core's one-row matvec)", .kind = BF16_DECODE, .n = 1, .w = {&bhead}},
        {.name = "GLM-5.3 KDA q, k and v (BF16, the core's one-row q/k/v matvec)", .kind = BF16_QKV, .n = 3, .w = {&bq, &bk, &bv}},
    };
    check_bf16_rows(&m, bcases, (int)(sizeof(bcases) / sizeof(bcases[0])));
    ds4_glm_gpu_graph *gate = gate_graph();
    CHECK(glm53_graph_batch_position_ok(gate, gate, 65539));
    CHECK(!glm53_graph_batch_position_ok(gate, gate, ICAP));
    gate->batch_attn_lora = NULL;
    CHECK(!glm53_graph_batch_position_ok(gate, gate, 65539));
    const ds4_layer_weights li = {.attn_k_b = &kb8, .attn_v_b = &vb8, .indexer_attn_q_b = &iq, .indexer_proj = &iw,
                                  .indexer_attn_k = &ik, .indexer_compressor_gate = &ig, .indexer_k_norm = &inw,
                                  .indexer_k_norm_b = &inb, .indexer_compressor_ape = &ape};
    pos_state ps = {0};
    pos_setup(&ps);
    check_positions(&ps, &m, &li);
    time_positions(&ps, &m, &li);
    printf("ok: GLM-5.3's session batch keeps each session's one-row bits at 1 to 16 sessions in its attention "
           "(qk_low, core, heads), q/kv norm store, pooled keys and selection at any position, and KDA recurrence, "
           "each stage as rows or on its tape as its switch says; KDA q/k/v and DSA q_a/kv_a in one rows dispatch "
           "equal decode's one-row call at 1 to 16 rows%s\n",
           ds4_gpu_matmul_q8_0_rows_read_weights_once(2) ?
               ", and so do the matvecs that read the weights once at 2 to 8" : "");
    return 0;
}
