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
    const bool pin_untiled = tolerance == 0.0f && getenv("DS4_GLM53_MOE_TILED") == NULL;
    if (pin_untiled) CHECK(setenv("DS4_GLM53_MOE_TILED", "0", 1) == 0);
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
    CHECK(!e->tp.bound && !e->tp.active);
    e->tp.bound = true;
    e->tp.active = true;
    mtp_oracle_refused(items, NULL, RMAX, err, sizeof(err));
    e->tp.active = false;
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
    if (pin_untiled) CHECK(unsetenv("DS4_GLM53_MOE_TILED") == 0);
    printf("GLM-5.3 MTP wavefront: 16 and 9 sessions, mixed keeps, refusal, EOS, caller cap and serial "
           "continuation, logits max_abs=%g, legacy MTP drafts equal, committed KV max_abs=%g "
           "(tolerance %g): PASS\n", max_abs, max_kv_delta, tolerance);
    return 0;
}

static void check_tp_batch_parity(
        const ds4_model *m,
        const ds4_layer_weights *lk,
        const ds4_layer_weights *li,
        ds4_tensor *qn,
        ds4_tensor *kvn,
        const ds4_tensor *kda_out_w,
        const ds4_tensor *dsa_out_w,
        const ds4_tensor *q4k_kslice_w) {
    const bool saved_kda_split = g_glm53_tp_split_kda;
    const bool saved_dense_split = g_glm53_tp_split_dense;
    g_glm53_tp_split_kda = true;
    g_glm53_tp_split_dense = false;

    ds4_gpu_tensor *dummy = alloc_bytes(64);
    ds4_session *s0 = tape_session();
    ds4_session *s1 = tape_session();
    ds4_session *ss[2] = {s0, s1};
    for (int i = 0; i < 2; i++) {
        ds4_glm_gpu_graph *g = &ss[i]->glm_graph;
        g->glm53 = true;
        g->has_token_embd = true;
        g->has_output_head = true;
        g->compact_cache_cap = ICAP;
        g->ctx_cap = 16;
        g->layer_start = 0;
        g->layer_end = 7;
        g->tp_world = 2;
        g->tp_rank = 1;
        g->kda_h0 = 32;
        g->kda_nh = 32;
        g->batch_qk_low = dummy;
        g->batch_attn_lora = dummy;
        g->indexer_q = g->indexer_weights = g->indexer_scores = g->indexer_pool_selected = g->indexer_selected = dummy;
    }
    s0->checkpoint.len = 12;
    s1->checkpoint.len = 65539;
    ds4_decode_item pair[2] = {{.session = s0, .token = 1}, {.session = s1, .token = 2}};
    CHECK(glm53_graph_batch_position_ok(&s0->glm_graph, &s1->glm_graph, 65539));
    CHECK(glm53_graph_native_session_batch_supported(pair, 2));

    CHECK(setenv("DS4_GLM53_TP_BATCH_KDA_SPLIT", "0", 1) == 0);
    CHECK(!glm53_graph_native_session_batch_supported(pair, 2));
    CHECK(unsetenv("DS4_GLM53_TP_BATCH_KDA_SPLIT") == 0);
    CHECK(glm53_graph_native_session_batch_supported(pair, 2));

    s1->glm_graph.kda_h0 = 0;
    CHECK(!glm53_graph_native_session_batch_supported(pair, 2));
    s1->glm_graph.kda_h0 = 32;
    s0->glm_graph.kda_h0 = 40;
    s1->glm_graph.kda_h0 = 40;
    CHECK(!glm53_graph_native_session_batch_supported(pair, 2));
    s0->glm_graph.kda_h0 = 32;
    s1->glm_graph.kda_h0 = 32;

    ds4_tensor exp_iq2 = {.ndim = 3, .dim = {DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EXPERT}, .type = DS4_TENSOR_IQ2_XXS};
    ds4_tensor exp_q2k = {.ndim = 3, .dim = {DS4_N_FF_EXP, DS4_N_EMBD, DS4_N_EXPERT}, .type = DS4_TENSOR_Q2_K};
    ds4_tensor sh_q8 = {.ndim = 2, .dim = {DS4_N_EMBD, DS4_N_FF_EXP}, .type = DS4_TENSOR_Q8_0,
                        .abs_offset = kda_out_w->abs_offset, .bytes = kda_out_w->bytes};
    ds4_model m_conc = *m;
    m_conc.tensors = &sh_q8;
    m_conc.n_tensors = 1;
    ds4_layer_weights l_conc = {
        .ffn_gate_exps = &exp_iq2,
        .ffn_up_exps = &exp_iq2,
        .ffn_down_exps = &exp_q2k,
        .ffn_gate_shexp = &sh_q8,
        .ffn_up_shexp = &sh_q8,
        .ffn_down_shexp = &sh_q8,
    };
    const bool conc_tp2 = glm53_shared_mid_concurrent(&s0->glm_graph, &m_conc, &l_conc);
    s0->glm_graph.tp_world = 1;
    const bool conc_tp1 = glm53_shared_mid_concurrent(&s0->glm_graph, &m_conc, &l_conc);
    s0->glm_graph.tp_world = 2;
    CHECK(conc_tp2 == conc_tp1);
    if (getenv("DS4_METAL_DISABLE_GLM_PARALLEL_FFN") == NULL && getenv("DS4_METAL_Q8_MV_NSG") == NULL) {
        CHECK(conc_tp2);
    }

    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    static const uint32_t expect_counts[4] = {7u, 13u, 10u, 16u};
    s0->glm_graph.tp_out = &dummy;
    s0->glm_graph.tp_in = &dummy;
    for (int mask = 0; mask < 4; mask++) {
        g_glm53_tp_split_kda = (mask & 1) != 0;
        g_glm53_tp_split_dense = (mask & 2) != 0;
        s0->glm_graph.kda_nh = (mask & 1) ? 32u : (uint32_t)DS4_N_KDA_HEAD;
        s0->glm_graph.kda_h0 = (mask & 1) ? 32u : 0u;
        const uint32_t n = glm53_tp_session_batch_window_slots(&s0->glm_graph, slots);
        CHECK(n == expect_counts[mask]);
        bool saw_3_attn = false, saw_3_ffn = false;
        for (uint32_t k = 0; k < n; k++) {
            if (slots[k] == ds4_tp_batch_slot(3u, DS4_TP_GATE_ATTN)) saw_3_attn = true;
            if (slots[k] == ds4_tp_batch_slot(3u, DS4_TP_GATE_FFN)) saw_3_ffn = true;
        }
        CHECK(saw_3_attn && saw_3_ffn);
    }
    s0->glm_graph.tp_out = NULL;
    s0->glm_graph.tp_in = NULL;
    s0->glm_graph.kda_h0 = 32u;
    s0->glm_graph.kda_nh = 32u;
    CHECK(setenv("DS4_GLM53_TP_BATCH_WINDOW", "0", 1) == 0);
    CHECK(!glm53_tp_batch_window_enabled());
    CHECK(!glm53_tp_session_batch_window_begin(&s0->glm_graph, 4u));
    CHECK(unsetenv("DS4_GLM53_TP_BATCH_WINDOW") == 0);
    CHECK(glm53_tp_batch_window_enabled());

    {
        ds4_gpu_tensor *batch_out[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
        ds4_gpu_tensor *batch_in[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
        for (uint32_t k = 0; k < DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER; k++) {
            batch_out[k] = dummy;
            batch_in[k] = dummy;
        }
        s0->glm_graph.tp_out = &dummy;
        s0->glm_graph.tp_in = &dummy;
        s0->glm_graph.tp_batch_out = batch_out;
        s0->glm_graph.tp_batch_in = batch_in;
        static const uint32_t expect_full[4] = {5u, 11u, 8u, 14u};
        for (int mask = 0; mask < 4; mask++) {
            g_glm53_tp_split_kda = (mask & 1) != 0;
            g_glm53_tp_split_dense = (mask & 2) != 0;
            s0->glm_graph.kda_nh = (mask & 1) ? 32u : (uint32_t)DS4_N_KDA_HEAD;
            s0->glm_graph.kda_h0 = (mask & 1) ? 32u : 0u;
            const uint32_t n_idx = glm_tp_prefill_window_slots(
                &s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS, true, false, true, true, slots);
            CHECK(n_idx == expect_counts[mask]);
            CHECK(slots[0] == ((mask & 1) ? ds4_tp_batch_slot(0u, DS4_TP_GATE_ATTN)
                             : (mask & 2) ? ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN)
                                          : ds4_tp_batch_slot(3u, DS4_TP_GATE_ATTN)));
            const uint32_t n_full = glm_tp_prefill_window_slots(
                &s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS, false, false, true, true, slots);
            CHECK(n_full == expect_full[mask]);
        }
        g_glm53_tp_split_kda = true;
        g_glm53_tp_split_dense = true;
        s0->glm_graph.kda_nh = 32u;
        s0->glm_graph.kda_h0 = 32u;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 4u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true, slots) == 8u);
        CHECK(slots[0] == ds4_tp_batch_slot(4u, DS4_TP_GATE_ATTN));
        g_glm53_tp_split_kda = false;
        g_glm53_tp_split_dense = false;
        s0->glm_graph.kda_nh = (uint32_t)DS4_N_KDA_HEAD;
        s0->glm_graph.kda_h0 = 0u;
        s0->glm_graph.ssd_streaming = true;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true, slots) == 5u);
        s0->glm_graph.ssd_streaming = false;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, false, false, slots) == 2u);
        s0->glm_graph.glm53 = false;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true, slots) == 10u);
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, true, true, true, slots) == 13u);
        s0->glm_graph.glm53 = true;
        batch_out[ds4_tp_batch_slot(3u, DS4_TP_GATE_ATTN)] = NULL;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true, slots) == 6u);
        batch_out[ds4_tp_batch_slot(3u, DS4_TP_GATE_ATTN)] = dummy;
        CHECK(glm_tp_prefill_window_slots(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS + 1u,
                                          true, false, true, true, slots) == 0u);
        CHECK(glm_tp_prefill_window_begin(&s0->glm_graph, 0u, 7u, 1u, true, false, true, true) == 0);
        CHECK(glm_tp_prefill_window_begin(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS + 1u,
                                          true, false, true, true) == 0);
        CHECK(glm_tp_prefill_window_begin(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true) == 0);
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
        ds4_tp *const saved_ctx = g_tp_block_ctx;
        g_tp_block_ctx = (ds4_tp *)dummy;
        g_glm_tp_verify_window_armed = true;
        CHECK(glm_tp_prefill_window_begin(&s0->glm_graph, 0u, 7u, DS4_TP_BATCH_MAX_ROWS,
                                          true, false, true, true) == 0);
        CHECK(!glm_tp_verify_window_begin(&s0->glm_graph, 2u));
        CHECK(!glm53_tp_session_batch_window_begin(&s0->glm_graph, 2u));
        CHECK(glm_tp_verify_window_end(false));
        CHECK(g_glm_tp_verify_window_armed);
        g_tp_block_ctx = NULL;
        CHECK(!glm_tp_verify_window_end(true));
        CHECK(!g_glm_tp_verify_window_armed);
        g_tp_block_ctx = saved_ctx;
#endif
        s0->glm_graph.tp_batch_out = NULL;
        s0->glm_graph.tp_batch_in = NULL;
        s0->glm_graph.tp_out = NULL;
        s0->glm_graph.tp_in = NULL;
        s0->glm_graph.kda_h0 = 32u;
        s0->glm_graph.kda_nh = 32u;
        g_glm53_tp_split_kda = true;
        g_glm53_tp_split_dense = true;
    }

    static const uint32_t kda_counts[] = {2, 4, 8, 16};
    const uint32_t half_nh = (uint32_t)DS4_N_KDA_HEAD / 2u;
    const uint64_t half_proj = (uint64_t)half_nh * DS4_N_KDA_HEAD_DIM;
    const uint64_t conv_words = 3u * (DS4_N_KDA_CONV - 1u) * half_proj;
    const uint64_t rec_words = half_proj * DS4_N_KDA_HEAD_DIM;
    ds4_session *ksess[2][RMAX];
    ds4_gpu_tensor *kconv0[RMAX], *krec0[RMAX];
    for (uint32_t i = 0; i < RMAX; i++) {
        kconv0[i] = alloc_bytes(conv_words * sizeof(float));
        krec0[i] = alloc_bytes(rec_words * sizeof(float));
        write_random(kconv0[i], conv_words, 0.5f, false);
        write_random(krec0[i], rec_words, 0.05f, false);
        for (int a = 0; a < 2; a++) {
            ksess[a][i] = tape_session();
            ds4_glm_gpu_graph *g = &ksess[a][i]->glm_graph;
            g->tp_world = 2;
            g->layer_kda_conv_state[IL] = alloc_bytes(conv_words * sizeof(float));
            g->layer_kda_recurrent_state[IL] = alloc_bytes(rec_words * sizeof(float));
        }
    }
    ds4_session *kbatch_s = tape_session();
    ds4_glm_gpu_graph *kbatch = &kbatch_s->glm_graph;
    kbatch->tp_world = 2;
    ds4_gpu_tensor **kin[6] = {&kbatch->batch_kda_q, &kbatch->batch_kda_k, &kbatch->batch_kda_v,
                               &kbatch->batch_kda_raw_gate, &kbatch->batch_kda_raw_beta,
                               &kbatch->batch_kda_output_gate};
    const uint64_t kwidth[6] = {half_proj, half_proj, half_proj, half_proj, half_nh, half_proj};
    for (int k = 0; k < 6; k++) *kin[k] = alloc_bytes((uint64_t)RMAX * kwidth[k] * sizeof(float));
    kbatch->batch_kda_out = alloc_bytes((uint64_t)RMAX * half_proj * sizeof(float));
    ds4_gpu_tensor *kalone = alloc_bytes((uint64_t)RMAX * half_proj * sizeof(float));
    uint32_t kda_cases = 0;
    for (uint32_t rank = 0; rank < 2u; rank++) {
        const uint32_t h0 = rank * half_nh;
        kbatch->tp_rank = rank;
        kbatch->kda_h0 = h0;
        kbatch->kda_nh = half_nh;
        for (uint32_t i = 0; i < RMAX; i++) {
            for (int a = 0; a < 2; a++) {
                ksess[a][i]->glm_graph.tp_rank = rank;
                ksess[a][i]->glm_graph.kda_h0 = h0;
                ksess[a][i]->glm_graph.kda_nh = half_nh;
            }
        }
        for (size_t ci = 0; ci < sizeof(kda_counts) / sizeof(kda_counts[0]); ci++) {
            const uint32_t rows = kda_counts[ci];
            uint32_t visible[RMAX];
            ds4_decode_item items[RMAX];
            for (int k = 0; k < 6; k++) write_random(*kin[k], (uint64_t)RMAX * kwidth[k], 1.0f, false);
            poison(kalone, (uint64_t)RMAX * half_proj);
            poison(kbatch->batch_kda_out, (uint64_t)RMAX * half_proj);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                for (int a = 0; a < 2; a++) {
                    ds4_glm_gpu_graph *g = &ksess[a][i]->glm_graph;
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_conv_state[IL], 0, kconv0[i], 0, conv_words * 4u));
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_recurrent_state[IL], 0, krec0[i], 0, rec_words * 4u));
                }
            }
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *g = &ksess[0][i]->glm_graph;
                const glm53_kda_kernel_weights kw = glm53_kda_weights(g, lk);
                ds4_gpu_tensor *v[6], *out = row_view(kalone, i, half_proj);
                for (int k = 0; k < 6; k++) v[k] = row_view(*kin[k], i, kwidth[k]);
                CHECK(ds4_gpu_glm53_kda_decode(out, g->layer_kda_conv_state[IL], g->layer_kda_recurrent_state[IL],
                                               v[0], v[1], v[2], v[3], v[4], v[5], m->map, m->size, kw.q_conv,
                                               kw.k_conv, kw.v_conv, kw.a_log, kw.dt_bias, lk->kda_o_norm->abs_offset,
                                               kw.heads, 1, DS4_KDA_GATE_LOWER_BOUND, DS4_RMS_EPS));
                for (int k = 0; k < 6; k++) ds4_gpu_tensor_free(v[k]);
                ds4_gpu_tensor_free(out);
                visible[i] = 1u;
                items[i] = (ds4_decode_item){.session = ksess[1][i]};
            }
            const int ran = glm53_kda_recurrence_session_rows(items, kbatch, m, lk, IL, rows);
            CHECK(ran == (glm53_graph_rows_kda_enabled() ? 1 : 0));
            if (ran == 0) {
                glm53_kda_rows ctx = {items, kbatch, m, lk, IL, half_proj};
                for (uint32_t i = 0; i < rows; i++) CHECK(glm53_kda_recurrence_row(&ctx, i));
            }
            CHECK(ds4_gpu_end_commands());
            same_words("TP split KDA recurrence out", rank ? "rank 1 (h0=32)" : "rank 0 (h0=0)",
                       rows, visible, kbatch->batch_kda_out, kalone, (uint32_t)half_proj);
            for (uint32_t i = 0; i < rows; i++) {
                ds4_glm_gpu_graph *b = &ksess[1][i]->glm_graph, *a = &ksess[0][i]->glm_graph;
                same_buffer("TP split KDA conv state", i, rank, b->layer_kda_conv_state[IL],
                            a->layer_kda_conv_state[IL], conv_words * 4u);
                same_buffer("TP split KDA recurrent state", i, rank, b->layer_kda_recurrent_state[IL],
                            a->layer_kda_recurrent_state[IL], rec_words * 4u);
            }
            kda_cases++;
        }
    }
    for (uint32_t i = 0; i < RMAX; i++) {
        ds4_gpu_tensor_free(kconv0[i]);
        ds4_gpu_tensor_free(krec0[i]);
        for (int a = 0; a < 2; a++) {
            ds4_gpu_tensor_free(ksess[a][i]->glm_graph.layer_kda_conv_state[IL]);
            ds4_gpu_tensor_free(ksess[a][i]->glm_graph.layer_kda_recurrent_state[IL]);
            free(ksess[a][i]);
        }
    }
    for (int k = 0; k < 6; k++) ds4_gpu_tensor_free(*kin[k]);
    ds4_gpu_tensor_free(kbatch->batch_kda_out);
    ds4_gpu_tensor_free(kalone);
    free(kbatch_s);

    static const uint32_t ks_counts[] = {2, 3, 4, 5, 8, 9, 12, 16};
    const uint64_t out_dim = DS4_N_EMBD;
    ds4_gpu_tensor *x_full = alloc_bytes((uint64_t)RMAX * 16384u * sizeof(float));
    ds4_gpu_tensor *x_compact = alloc_bytes((uint64_t)RMAX * 4096u * sizeof(float));
    ds4_gpu_tensor *out_bat = alloc_bytes((uint64_t)RMAX * out_dim * sizeof(float));
    ds4_gpu_tensor *out_ref = alloc_bytes((uint64_t)RMAX * out_dim * sizeof(float));
    ds4_gpu_tensor *out_r0 = alloc_bytes((uint64_t)RMAX * out_dim * sizeof(float));
    ds4_gpu_tensor *out_r1 = alloc_bytes((uint64_t)RMAX * out_dim * sizeof(float));
    ds4_gpu_tensor *out_sum = alloc_bytes((uint64_t)RMAX * out_dim * sizeof(float));
    uint32_t kslice_cases = 0;

    poison(out_bat, (uint64_t)RMAX * out_dim);
    CHECK(ds4_gpu_begin_commands());
    CHECK(glm53_tp_kslice_rows(out_bat, m, dsa_out_w, 16384u, 0u, 0u, out_dim, x_full, 0u, 16384u, 4u));
    CHECK(ds4_gpu_end_commands());
    {
        uint32_t *got = words(out_bat, (uint64_t)RMAX * out_dim);
        for (uint64_t i = 0; i < 4u * out_dim; i++) CHECK(got[i] == 0u);
        for (uint64_t i = 4u * out_dim; i < (uint64_t)RMAX * out_dim; i++) CHECK((got[i] & 0x7fc00000u) == 0x7fc00000u);
        free(got);
    }

    for (size_t ci = 0; ci < sizeof(ks_counts) / sizeof(ks_counts[0]); ci++) {
        const uint32_t rows = ks_counts[ci];
        uint32_t visible[RMAX];
        for (uint32_t i = 0; i < RMAX; i++) visible[i] = 1u;
        write_random(x_full, (uint64_t)RMAX * 16384u, 0.5f, false);

        for (uint32_t rank = 0; rank < 2u; rank++) {
            const uint64_t k_off = (uint64_t)rank * 8192u;
            poison(out_bat, (uint64_t)RMAX * out_dim);
            poison(out_ref, (uint64_t)RMAX * out_dim);
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm53_tp_kslice_rows(out_bat, m, dsa_out_w, 16384u, k_off, 8192u, out_dim,
                                       x_full, k_off, 16384u, rows));
            CHECK(setenv("DS4_GLM53_TP_BATCH_KSLICE", "0", 1) == 0);
            CHECK(glm53_tp_kslice_rows(out_ref, m, dsa_out_w, 16384u, k_off, 8192u, out_dim,
                                       x_full, k_off, 16384u, rows));
            CHECK(unsetenv("DS4_GLM53_TP_BATCH_KSLICE") == 0);
            if (rank == 0) CHECK(ds4_gpu_tensor_copy(out_r0, 0, out_bat, 0, (uint64_t)rows * out_dim * sizeof(float)));
            else CHECK(ds4_gpu_tensor_copy(out_r1, 0, out_bat, 0, (uint64_t)rows * out_dim * sizeof(float)));
            CHECK(ds4_gpu_end_commands());
            same_words("TP DSA Q8_0 kslice", rank ? "rank 1" : "rank 0", rows, visible, out_bat, out_ref, (uint32_t)out_dim);
            kslice_cases++;
        }
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_add_tensor(out_sum, out_r0, out_r1, (uint64_t)rows * out_dim));
        CHECK(ds4_gpu_matmul_q8_0_batch_rows_tensor(out_ref, m->map, m->size, dsa_out_w->abs_offset,
                                                    16384u, out_dim, x_full, rows));
        CHECK(ds4_gpu_end_commands());
        {
            const uint64_t n = (uint64_t)rows * out_dim;
            float *s_got = malloc(n * sizeof(float)), *s_want = malloc(n * sizeof(float));
            CHECK(s_got && s_want &&
                  ds4_gpu_tensor_read(out_sum, 0, s_got, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(out_ref, 0, s_want, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                CHECK(isfinite(s_got[i]) && isfinite(s_want[i]));
                const float tol = 1e-4f + 1e-4f * fabsf(s_want[i]);
                CHECK(fabsf(s_got[i] - s_want[i]) <= tol);
            }
            free(s_got);
            free(s_want);
        }

        write_random(x_compact, (uint64_t)RMAX * 4096u, 0.5f, false);
        for (uint32_t rank = 0; rank < 2u; rank++) {
            const uint64_t k_off = (uint64_t)rank * 4096u;
            poison(out_bat, (uint64_t)RMAX * out_dim);
            poison(out_ref, (uint64_t)RMAX * out_dim);
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm53_tp_kslice_rows(out_bat, m, kda_out_w, 8192u, k_off, 4096u, out_dim,
                                       x_compact, 0u, 4096u, rows));
            CHECK(setenv("DS4_GLM53_TP_BATCH_KSLICE", "0", 1) == 0);
            CHECK(glm53_tp_kslice_rows(out_ref, m, kda_out_w, 8192u, k_off, 4096u, out_dim,
                                       x_compact, 0u, 4096u, rows));
            CHECK(unsetenv("DS4_GLM53_TP_BATCH_KSLICE") == 0);
            CHECK(ds4_gpu_end_commands());
            same_words("TP KDA Q8_0 kslice", rank ? "rank 1" : "rank 0", rows, visible, out_bat, out_ref, (uint32_t)out_dim);
            kslice_cases++;
        }

        poison(out_bat, (uint64_t)RMAX * out_dim);
        poison(out_ref, (uint64_t)RMAX * out_dim);
        CHECK(ds4_gpu_begin_commands());
        CHECK(glm53_tp_kslice_rows(out_bat, m, q4k_kslice_w, 1024u, 512u, 512u, out_dim,
                                   x_compact, 0u, 512u, rows));
        CHECK(setenv("DS4_GLM53_TP_BATCH_KSLICE", "0", 1) == 0);
        CHECK(glm53_tp_kslice_rows(out_ref, m, q4k_kslice_w, 1024u, 512u, 512u, out_dim,
                                   x_compact, 0u, 512u, rows));
        CHECK(unsetenv("DS4_GLM53_TP_BATCH_KSLICE") == 0);
        CHECK(ds4_gpu_end_commands());
        {
            const uint64_t n = (uint64_t)RMAX * out_dim;
            uint32_t *gb = words(out_bat, n);
            float *fg = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
            CHECK(fg && fw &&
                  ds4_gpu_tensor_read(out_bat, 0, fg, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(out_ref, 0, fw, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                if (i / out_dim >= rows) {
                    CHECK((gb[i] & 0x7fc00000u) == 0x7fc00000u);
                    continue;
                }
                CHECK(isfinite(fg[i]) && isfinite(fw[i]));
                const float tol = 1e-4f + 1e-4f * fabsf(fw[i]);
                if (fabsf(fg[i] - fw[i]) > tol) {
                    printf("FAIL Q4_K kslice row=%llu col=%llu got=%g want=%g tol=%g\n",
                           (unsigned long long)(i / out_dim),
                           (unsigned long long)(i % out_dim), fg[i], fw[i], tol);
                    exit(1);
                }
            }
            free(gb);
            free(fg);
            free(fw);
        }
        kslice_cases++;
    }
    ds4_gpu_tensor_free(x_full);
    ds4_gpu_tensor_free(x_compact);
    ds4_gpu_tensor_free(out_bat);
    ds4_gpu_tensor_free(out_ref);
    ds4_gpu_tensor_free(out_r0);
    ds4_gpu_tensor_free(out_r1);
    ds4_gpu_tensor_free(out_sum);

    {
        const uint32_t rows = 4u, cap = 64u, q_n = DS4_N_LORA_Q, raw = DS4_N_KV_LORA + DS4_N_ROT;
        const uint32_t idim = DS4_N_INDEXER_HEAD_DIM;
        const uint64_t cache_bytes = (uint64_t)cap * DS4_N_KV_LORA * glm_graph_compact_cache_elem_bytes();
        const uint64_t rope_bytes = ROPE_BYTES + (uint64_t)cap * DS4_N_ROT * sizeof(float);
        const uint64_t pool_cap = (cap + DS4_GLM53_INDEX_POOL_SIZE - 1u) / DS4_GLM53_INDEX_POOL_SIZE;
        const uint64_t pool_bytes = pool_cap * idim * glm_graph_compact_cache_elem_bytes();
        const uint64_t tail_bytes = (uint64_t)DS4_GLM53_INDEX_POOL_SIZE * idim * sizeof(float);
        ds4_session *ts[4];
        ds4_decode_item titems[4];
        for (uint32_t i = 0; i < rows; i++) {
            ts[i] = tape_session();
            ds4_glm_gpu_graph *g = &ts[i]->glm_graph;
            g->tp_world = 2;
            g->tp_rank = 1;
            g->compact_cache_cap = cap;
            g->layer_kv_lora_cache[IL] = alloc_bytes(cache_bytes);
            g->layer_k_rope_cache[IL] = alloc_bytes(rope_bytes);
            g->layer_indexer_key_cache[IL] = alloc_bytes(pool_bytes);
            g->layer_indexer_tail_k[IL] = alloc_bytes(tail_bytes);
            g->layer_indexer_tail_gate[IL] = alloc_bytes(tail_bytes);
            write_random(g->layer_indexer_tail_k[IL], tail_bytes / 4u, 0.25f, false);
            write_random(g->layer_indexer_tail_gate[IL], tail_bytes / 4u, 0.25f, false);
            g->indexer_selected = alloc_bytes(cap * sizeof(uint32_t));
            g->attn_partial_lora = dummy;
            g->attn_partial_ms = dummy;
            ts[i]->checkpoint.len = (int)(3u + i * 7u);
            titems[i] = (ds4_decode_item){.session = ts[i]};
        }
        ds4_session *tbatch_s = tape_session();
        ds4_glm_gpu_graph *tb = &tbatch_s->glm_graph;
        tb->tp_world = 2;
        tb->tp_rank = 1;
        tb->compact_cache_cap = cap;
        tb->kv_raw_dim = raw;
        tb->batch_q_rank = alloc_bytes((uint64_t)rows * q_n * sizeof(float));
        tb->batch_q_rank_norm = alloc_bytes((uint64_t)rows * q_n * sizeof(float));
        tb->batch_kv_raw = alloc_bytes((uint64_t)rows * raw * sizeof(float));
        tb->batch_indexer_k = alloc_bytes((uint64_t)rows * idim * sizeof(float));
        tb->batch_indexer_gate = alloc_bytes((uint64_t)rows * idim * sizeof(float));
        write_random(tb->batch_q_rank, (uint64_t)rows * q_n, 1.0f, false);
        write_random(tb->batch_kv_raw, (uint64_t)rows * raw, 1.0f, false);
        write_random(tb->batch_indexer_k, (uint64_t)rows * idim, 1.0f, false);
        write_random(tb->batch_indexer_gate, (uint64_t)rows * idim, 1.0f, false);
        const ds4_layer_weights ln = {.attn_q_a_norm = qn, .attn_kv_a_norm = kvn};
        glm53_attention_row arows[4];
        bool done[4] = {0};
        CHECK(ds4_gpu_begin_commands());
        const int store_r = glm53_dsa_norm_store_session_rows(titems, tb, m, &ln, IL, raw, rows);
        const int pool_r = glm53_dsa_pool_fill_session_rows(titems, tb, m, li, IL, true, arows, done, rows);
        CHECK(ds4_gpu_end_commands());
        CHECK(store_r == (glm53_graph_rows_store_enabled() ? 1 : 0));
        CHECK(pool_r == (glm53_graph_rows_pool_enabled() ? 1 : 0));
        if (pool_r > 0) {
            for (uint32_t i = 0; i < rows; i++) CHECK(done[i] && arows[i].n_selected == (uint32_t)ts[i]->checkpoint.len + 1u);
        }
        ds4_gpu_tensor_free(tb->batch_q_rank);
        ds4_gpu_tensor_free(tb->batch_q_rank_norm);
        ds4_gpu_tensor_free(tb->batch_kv_raw);
        ds4_gpu_tensor_free(tb->batch_indexer_k);
        ds4_gpu_tensor_free(tb->batch_indexer_gate);
        free(tbatch_s);
        for (uint32_t i = 0; i < rows; i++) {
            ds4_gpu_tensor_free(ts[i]->glm_graph.layer_kv_lora_cache[IL]);
            ds4_gpu_tensor_free(ts[i]->glm_graph.layer_k_rope_cache[IL]);
            ds4_gpu_tensor_free(ts[i]->glm_graph.layer_indexer_key_cache[IL]);
            ds4_gpu_tensor_free(ts[i]->glm_graph.layer_indexer_tail_k[IL]);
            ds4_gpu_tensor_free(ts[i]->glm_graph.layer_indexer_tail_gate[IL]);
            ds4_gpu_tensor_free(ts[i]->glm_graph.indexer_selected);
            free(ts[i]);
        }
    }

    ds4_gpu_tensor_free(dummy);
    free(s0);
    free(s1);
    g_glm53_tp_split_kda = saved_kda_split;
    g_glm53_tp_split_dense = saved_dense_split;
    printf("GLM-5.3 TP session batch parity: kda_split admission + 4 RDMA window schedules + split KDA recurrence "
           "(%u cases) + Q8_0/Q4_K batched kslice (%u cases) + DSA norm/store/pool at tp_world=2: PASS\n",
           kda_cases, kslice_cases);
}

static void check_spec_batch_and_sampled_parity(
        const ds4_model *m,
        const ds4_layer_weights *lk_full,
        const ds4_layer_weights *ld_full) {
    CHECK(glm_dflash_sampled());
    CHECK(setenv("DS4_GLM_DFLASH_SAMPLED", "0", 1) == 0);
    CHECK(!glm_dflash_sampled());
    CHECK(unsetenv("DS4_GLM_DFLASH_SAMPLED") == 0);
    CHECK(glm_dflash_sampled());

    CHECK(glm53_batch_mtp_enabled());
    CHECK(setenv("DS4_GLM53_BATCH_MTP", "0", 1) == 0);
    CHECK(!glm53_batch_mtp_enabled());
    CHECK(unsetenv("DS4_GLM53_BATCH_MTP") == 0);
    CHECK(glm53_batch_mtp_enabled());

    CHECK(glm53_batch_spec_wide_enabled());
    CHECK(setenv("DS4_GLM53_BATCH_SPEC_WIDE", "0", 1) == 0);
    CHECK(!glm53_batch_spec_wide_enabled());
    CHECK(unsetenv("DS4_GLM53_BATCH_SPEC_WIDE") == 0);
    CHECK(glm53_batch_spec_wide_enabled());

    CHECK(glm53_batch_spec_sampled_enabled());
    CHECK(setenv("DS4_BATCH_SPEC_SAMPLED", "0", 1) == 0);
    CHECK(!glm53_batch_spec_sampled_enabled());
    CHECK(unsetenv("DS4_BATCH_SPEC_SAMPLED") == 0);
    CHECK(glm53_batch_spec_sampled_enabled());

    ds4_engine *eng = calloc(1, sizeof(*eng));
    CHECK(eng != NULL);
    eng->dspark_exact_sampling = true;
    eng->vocab.n_vocab = (int)DS4_N_VOCAB;
    eng->vocab.eos_id = 2;
    ds4_session *s_judge = tape_session();
    s_judge->engine = eng;
    uint64_t rng_valid = 0x123456789abcdef0ULL;
    ds4_spec_sampling sp_ok = {.temperature = 0.8f, .top_k = 40, .top_p = 0.95f, .min_p = 0.05f, .rng = &rng_valid};
    CHECK(glm53_spec_sampling_valid(s_judge, eng));
    s_judge->spec_sampling = &sp_ok;
    CHECK(glm53_spec_sampling_valid(s_judge, eng));
    eng->dspark_exact_sampling = false;
    CHECK(!glm53_spec_sampling_valid(s_judge, eng));
    eng->dspark_exact_sampling = true;
    CHECK(setenv("DS4_BATCH_SPEC_SAMPLED", "0", 1) == 0);
    CHECK(!glm53_spec_sampling_valid(s_judge, eng));
    CHECK(unsetenv("DS4_BATCH_SPEC_SAMPLED") == 0);
    ds4_spec_sampling sp_bad_temp = sp_ok;
    sp_bad_temp.temperature = 0.0f;
    s_judge->spec_sampling = &sp_bad_temp;
    CHECK(!glm53_spec_sampling_valid(s_judge, eng));
    ds4_spec_sampling sp_bad_rng = sp_ok;
    sp_bad_rng.rng = NULL;
    s_judge->spec_sampling = &sp_bad_rng;
    CHECK(!glm53_spec_sampling_valid(s_judge, eng));
    s_judge->spec_sampling = NULL;

    struct glm_dfly_state df_keep = {0};
    df_keep.drafts = true;
    df_keep.snap.hid_pos0 = 42u;
    df_keep.snap.hid_rows = 1u;
    df_keep.win_pos_valid = true;
    df_keep.held_eligible = true;
    s_judge->glm_graph_ready = true;
    s_judge->glm_graph.dfly = &df_keep;
    ds4_batch_paths p_glm53 = {.native_rows = true};
    glm_family_batch_committed(s_judge, 42u, false, &p_glm53);
    CHECK(df_keep.snap.hid_rows == 1u && df_keep.snap.hid_pos0 == 42u);
    CHECK(!df_keep.win_pos_valid && !df_keep.held_eligible);
    ds4_batch_paths p_other = {.native_rows = false};
    glm_family_batch_committed(s_judge, 42u, false, &p_other);
    CHECK(df_keep.snap.hid_rows == 0u);
    s_judge->glm_graph.dfly = NULL;

    {
        ds4_session *m0 = tape_session(), *m1 = tape_session();
        m0->engine = eng;
        m1->engine = eng;
        ds4_decode_item two[2] = {{.session = m0, .token = 5}, {.session = m1, .token = 6}};
        int acc[8] = {0}, nacc[2] = {0};
        char err[128] = {0};
        eng->glm_mtp = true;
        eng->tp.bound = true;
        eng->tp.active = false;
        CHECK(glm53_family_batch_mtp(two, NULL, 1, eng, acc, 4, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
        CHECK(setenv("DS4_GLM53_BATCH_MTP", "0", 1) == 0);
        CHECK(glm53_family_batch_mtp(two, NULL, 2, eng, acc, 4, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
        CHECK(unsetenv("DS4_GLM53_BATCH_MTP") == 0);
        CHECK(setenv("DS4_GLM53_BATCH_SPEC_WIDE", "0", 1) == 0);
        CHECK(glm53_family_batch_dfly_dflash_wide(two, NULL, 2, eng, acc, 4, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
        CHECK(unsetenv("DS4_GLM53_BATCH_SPEC_WIDE") == 0);
        CHECK(glm53_family_batch_spec_wide(two, NULL, 2, eng, acc, 4, nacc, err, sizeof(err)) == DS4_BATCH_ROWS_REFUSED);
        eng->tp.bound = false;
        free(m0);
        free(m1);
    }

    {
        const uint32_t V = DS4_N_VOCAB;
        const uint32_t max_rows = 5u;
        float *logits_rows = calloc((size_t)max_rows * V, sizeof(float));
        float *ref_probs = malloc((size_t)V * sizeof(float));
        CHECK(logits_rows && ref_probs);
        static const struct { float temp; int top_k; float top_p; float min_p; } cfgs[8] = {
            {0.6f, 0, 1.0f, 0.0f},
            {1.0f, 0, 1.0f, 0.0f},
            {0.8f, 16, 1.0f, 0.0f},
            {0.9f, 32, 0.9f, 0.0f},
            {0.7f, 0, 0.95f, 0.05f},
            {1.2f, 20, 0.85f, 0.02f},
            {0.5f, 8, 0.9f, 0.1f},
            {1.0f, 40, 0.98f, 0.01f},
        };
        const uint32_t active_vocab = 64u;
        for (uint32_t trial = 0; trial < 512u; trial++) {
            const uint32_t ci = trial % 8u;
            const uint32_t n = 2u + (trial % 5u);
            for (uint32_t r = 0; r < n - 1u; r++) {
                float *row = logits_rows + (size_t)r * V;
                for (uint32_t v = 0; v < active_vocab; v++) row[v] = 2.0f * random_value();
                for (uint32_t v = active_vocab; v < 256u; v++) row[v] = -30.0f;
                for (uint32_t v = 256u; v < V; v++) row[v] = -100.0f;
            }
            int toks[6];
            toks[0] = 10;
            for (uint32_t j = 1; j < n; j++) {
                toks[j] = (trial % 17u == 0u && j == n - 1u) ? eng->vocab.eos_id : (int)(3u + (next_u32() % 60u));
            }
            uint64_t rng_a = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)trial * 0xbf58476d1ce4e5b9ULL);
            uint64_t rng_b = rng_a;
            uint64_t rng_c = rng_a;
            ds4_spec_sampling sp_a = {cfgs[ci].temp, cfgs[ci].top_k, cfgs[ci].top_p, cfgs[ci].min_p, &rng_a};
            ds4_spec_sampling sp_b = {cfgs[ci].temp, cfgs[ci].top_k, cfgs[ci].top_p, cfgs[ci].min_p, &rng_b};
            ds4_spec_sampling sp_c = {cfgs[ci].temp, cfgs[ci].top_k, cfgs[ci].top_p, cfgs[ci].min_p, &rng_c};
            uint32_t kept_a = 0, kept_b = 0, kept_c = n;
            int repl_a = -2, repl_b = -2, repl_c = -1;
            char err[128] = {0};

            s_judge->spec_sampling = &sp_a;
            CHECK(glm53_spec_judge_sampled_member(s_judge, NULL, logits_rows, V, toks, n,
                                                  &kept_a, &repl_a, err, sizeof(err)) == 0);
            s_judge->spec_sampling = &sp_b;
            CHECK(ds4_spec_judge_rows(s_judge, logits_rows, V, toks, n,
                                      &kept_b, &repl_b, err, sizeof(err)) == 0);
            CHECK(kept_a == kept_b && repl_a == repl_b && rng_a == rng_b);

            ds4_spec_draws draws;
            ds4_spec_draws_fill(&draws, &sp_c, n - 1u);
            for (uint32_t j = 1; j < n; j++) {
                if (toks[j] == eng->vocab.eos_id) {
                    kept_c = j;
                    break;
                }
                CHECK(sample_build_probabilities(logits_rows + (size_t)(j - 1u) * V, V,
                                                 cfgs[ci].temp, cfgs[ci].top_k, cfgs[ci].top_p, cfgs[ci].min_p,
                                                 ref_probs));
                const float p = ref_probs[toks[j]];
                if (p > 0.0f && draws.u[j - 1u] < p) continue;
                ref_probs[toks[j]] = 0.0f;
                double sum = 0.0;
                for (uint32_t v = 0; v < V; v++) sum += ref_probs[v];
                CHECK(sum > 0.0);
                double rem = (double)draws.u[draws.n] * sum;
                int picked = -1;
                for (uint32_t v = 0; v < V; v++) {
                    if (ref_probs[v] <= 0.0f) continue;
                    picked = (int)v;
                    rem -= ref_probs[v];
                    if (rem <= 0.0) break;
                }
                kept_c = j;
                repl_c = picked;
                break;
            }
            CHECK(kept_a == kept_c && repl_a == repl_c && rng_a == rng_c);
        }

        {
            uint64_t rng_m = 0xdeadbeefcafebabeULL;
            ds4_spec_sampling sp_m = {0.8f, 0, 1.0f, 0.0f, &rng_m};
            s_judge->spec_sampling = &sp_m;
            float *row0 = logits_rows;
            for (uint32_t v = 0; v < active_vocab; v++) row0[v] = -10.0f;
            for (uint32_t v = active_vocab; v < V; v++) row0[v] = -100.0f;
            row0[11] = 1.5f;
            row0[12] = 0.5f;
            row0[13] = 0.0f;
            int toks_m[3] = {10, 11, 12};
            ds4_decode_mask mask = {.exclude_stop = true, .eos_token = 11, .think_mode = DS4_THINK_NONE};
            uint32_t km = 0;
            int rm = -2;
            char err[128] = {0};
            CHECK(glm53_spec_judge_sampled_member(s_judge, &mask, logits_rows, V, toks_m, 3u,
                                                  &km, &rm, err, sizeof(err)) == 0);
            CHECK(km == 1u && rm == -1);
        }

        {
            float *row0 = logits_rows;
            for (uint32_t v = 0; v < active_vocab; v++) row0[v] = -1.5f + 0.05f * (float)(v % 16u);
            for (uint32_t v = active_vocab; v < V; v++) row0[v] = -100.0f;
            row0[7] = 1.2f;
            row0[9] = 0.8f;
            row0[15] = 0.3f;
            CHECK(sample_build_probabilities(row0, V, 0.8f, 0, 1.0f, 0.0f, ref_probs));
            uint32_t hist[64] = {0};
            const uint32_t draws_n = 4000u;
            uint64_t rng_d = 0x55aa33cc77ee1122ULL;
            ds4_spec_sampling sp_d = {0.8f, 0, 1.0f, 0.0f, &rng_d};
            s_judge->spec_sampling = &sp_d;
            int toks_d[2] = {10, 7};
            char err[128] = {0};
            for (uint32_t t = 0; t < draws_n; t++) {
                uint32_t kd = 0;
                int rd = -1;
                CHECK(glm53_spec_judge_sampled_member(s_judge, NULL, row0, V, toks_d, 2u,
                                                      &kd, &rd, err, sizeof(err)) == 0);
                const int out_tok = kd == 2u ? toks_d[1] : rd;
                CHECK(out_tok >= 0 && (uint32_t)out_tok < active_vocab);
                hist[out_tok]++;
            }
            float max_diff = 0.0f;
            for (uint32_t v = 0; v < active_vocab; v++) {
                const float emp = (float)hist[v] / (float)draws_n;
                const float diff = fabsf(emp - ref_probs[v]);
                if (diff > max_diff) max_diff = diff;
            }
            CHECK(max_diff < 0.025f);
        }
        s_judge->spec_sampling = NULL;
        free(s_judge->sample_probs);
        s_judge->sample_probs = NULL;
        free(ref_probs);
        free(logits_rows);
    }

    {
        const uint32_t kda_il = 0u;
        const uint64_t proj = (uint64_t)DS4_N_KDA_HEAD * DS4_N_KDA_HEAD_DIM;
        const uint64_t conv_words = 3u * (DS4_N_KDA_CONV - 1u) * proj;
        const uint64_t rec_words = proj * DS4_N_KDA_HEAD_DIM;
        const uint32_t spans_n[3] = {1u, 3u, 5u};
        const uint32_t keeps_n[3] = {1u, 2u, 3u};
        const uint32_t total_r = 9u;
        ds4_session *p_sess[3], *r_sess[3];
        ds4_gpu_tensor *conv0[3], *rec0[3];
        for (uint32_t s = 0; s < 3u; s++) {
            conv0[s] = alloc_bytes(conv_words * sizeof(float));
            rec0[s] = alloc_bytes(rec_words * sizeof(float));
            write_random(conv0[s], conv_words, 0.4f, false);
            write_random(rec0[s], rec_words, 0.04f, false);
            p_sess[s] = tape_session();
            r_sess[s] = tape_session();
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? p_sess[s] : r_sess[s])->glm_graph;
                g->layer_start = kda_il;
                g->layer_end = kda_il;
                g->kda_h0 = 0;
                g->kda_nh = (uint32_t)DS4_N_KDA_HEAD;
                g->layer_kda_conv_state[kda_il] = alloc_bytes(conv_words * sizeof(float));
                g->layer_kda_recurrent_state[kda_il] = alloc_bytes(rec_words * sizeof(float));
                if (w == 0) {
                    g->dflash_kda_spare_conv[kda_il] = alloc_bytes(conv_words * sizeof(float));
                    g->dflash_kda_spare_state[kda_il] = alloc_bytes(rec_words * sizeof(float));
                    g->dflash_stash[kda_il] = alloc_bytes(glm_dflash_stash_bytes(kda_il, spans_n[s]));
                    g->dflash_state_backup = alloc_bytes(glm53_graph_spec_state_bytes(g));
                }
            }
        }
        ds4_session *pb_s = tape_session();
        ds4_glm_gpu_graph *pb = &pb_s->glm_graph;
        pb->kda_h0 = 0;
        pb->kda_nh = (uint32_t)DS4_N_KDA_HEAD;
        pb->batch_attn_norm = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        pb->batch_kda_q = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_kda_k = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_kda_v = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_kda_lowrank = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD_DIM * sizeof(float));
        pb->batch_kda_lowrank2 = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD_DIM * sizeof(float));
        pb->kda_lowrank2 = pb->batch_kda_lowrank2;
        pb->batch_kda_raw_gate = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_kda_raw_beta = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD * sizeof(float));
        pb->batch_kda_output_gate = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_kda_out = alloc_bytes((uint64_t)RMAX * proj * sizeof(float));
        pb->batch_attn_out = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *ref_attn_out = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        for (uint32_t s = 0; s < 3u; s++) {
            ds4_glm_gpu_graph *g = &p_sess[s]->glm_graph;
            g->batch_kda_q = pb->batch_kda_q;
            g->batch_kda_k = pb->batch_kda_k;
            g->batch_kda_v = pb->batch_kda_v;
            g->batch_kda_raw_gate = pb->batch_kda_raw_gate;
            g->batch_kda_raw_beta = pb->batch_kda_raw_beta;
            g->batch_kda_output_gate = pb->batch_kda_output_gate;
            g->batch_kda_out = pb->batch_kda_out;
        }
        ds4_weights w_kda = {0};
        w_kda.layer[kda_il] = *lk_full;

        for (int swap_mode = 0; swap_mode < 2; swap_mode++) {
            write_random(pb->batch_attn_norm, (uint64_t)RMAX * DS4_N_EMBD, 0.5f, false);
            poison(pb->batch_attn_out, (uint64_t)RMAX * DS4_N_EMBD);
            poison(ref_attn_out, (uint64_t)RMAX * DS4_N_EMBD);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < 3u; s++) {
                for (int w = 0; w < 2; w++) {
                    ds4_glm_gpu_graph *g = &(w == 0 ? p_sess[s] : r_sess[s])->glm_graph;
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_conv_state[kda_il], 0, conv0[s], 0, conv_words * 4u));
                    CHECK(ds4_gpu_tensor_copy(g->layer_kda_recurrent_state[kda_il], 0, rec0[s], 0, rec_words * 4u));
                }
            }
            CHECK(ds4_gpu_end_commands());

            glm53_packed_span sp[3];
            uint32_t r0 = 0;
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < 3u; s++) {
                ds4_glm_gpu_graph *g = &p_sess[s]->glm_graph;
                g->dflash_swap = swap_mode ? GLM_DFLASH_SWAP_ARMED : GLM_DFLASH_SWAP_DECLINED;
                const bool use_swap = spans_n[s] > 1u && swap_mode != 0;
                if (spans_n[s] > 1u) {
                    CHECK(glm53_graph_copy_spec_state_layers(g, g->dflash_state_backup, true, false, !use_swap));
                    g->dflash_verify = 1;
                    g->dflash_swapped = use_swap;
                    g->dflash_stash_rows = spans_n[s];
                } else {
                    g->dflash_verify = 0;
                    g->dflash_swapped = false;
                    g->dflash_stash_rows = 0;
                }
                sp[s] = (glm53_packed_span){
                    .g = g, .pos0 = 10u + s * 20u, .span = spans_n[s], .row0 = r0,
                    .swapped = use_swap, .saved = spans_n[s] > 1u,
                };
                r0 += spans_n[s];
            }
            CHECK(glm53_graph_encode_kda_packed_spans(pb, sp, 3u, total_r, m, lk_full, kda_il));
            CHECK(ds4_gpu_end_commands());
            for (uint32_t s = 0; s < 3u; s++) p_sess[s]->glm_graph.dflash_verify = 0;

            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < 3u; s++) {
                ds4_glm_gpu_graph *gr = &r_sess[s]->glm_graph;
                ds4_gpu_tensor *an_s = glm53_rows_view(pb->batch_attn_norm, sp[s].row0, spans_n[s], DS4_N_EMBD);
                ds4_gpu_tensor *out_s = glm53_rows_view(ref_attn_out, sp[s].row0, spans_n[s], DS4_N_EMBD);
                ds4_gpu_tensor *saved_an = pb->batch_attn_norm;
                pb->batch_attn_norm = an_s;
                CHECK(glm53_graph_encode_kda_projections(pb, m, lk_full, spans_n[s], false));
                pb->batch_attn_norm = saved_an;
                const glm53_kda_kernel_weights kw = glm53_kda_weights(gr, lk_full);
                CHECK(ds4_gpu_glm53_kda_prefill(
                        pb->batch_kda_out, NULL, gr->layer_kda_conv_state[kda_il],
                        gr->layer_kda_recurrent_state[kda_il],
                        pb->batch_kda_q, pb->batch_kda_k, pb->batch_kda_v,
                        pb->batch_kda_raw_gate, pb->batch_kda_raw_beta, pb->batch_kda_output_gate,
                        m->map, m->size, kw.q_conv, kw.k_conv, kw.v_conv, kw.a_log, kw.dt_bias,
                        lk_full->kda_o_norm->abs_offset, kw.heads, spans_n[s],
                        DS4_KDA_GATE_LOWER_BOUND, DS4_RMS_EPS));
                CHECK(glm53_graph_matmul_decode_rows_at(out_s, m, lk_full->kda_output, (uint32_t)proj, 0u,
                                                        DS4_N_EMBD, pb->batch_kda_out, spans_n[s]));
                ds4_gpu_tensor_free(out_s);
                ds4_gpu_tensor_free(an_s);
            }
            CHECK(ds4_gpu_end_commands());
            {
                const uint64_t n = (uint64_t)RMAX * DS4_N_EMBD;
                uint32_t *gb = words(pb->batch_attn_out, n);
                float *fg = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
                CHECK(fg && fw &&
                      ds4_gpu_tensor_read(pb->batch_attn_out, 0, fg, n * sizeof(float)) &&
                      ds4_gpu_tensor_read(ref_attn_out, 0, fw, n * sizeof(float)));
                for (uint64_t i = 0; i < n; i++) {
                    if (i / DS4_N_EMBD >= total_r) {
                        CHECK((gb[i] & 0x7fc00000u) == 0x7fc00000u);
                        continue;
                    }
                    CHECK(isfinite(fg[i]) && isfinite(fw[i]));
                    const float tol = 1e-4f + 1e-4f * fabsf(fw[i]);
                    if (fabsf(fg[i] - fw[i]) > tol) {
                        printf("FAIL packed KDA swap=%d row=%llu col=%llu got=%g want=%g tol=%g\n",
                               swap_mode, (unsigned long long)(i / DS4_N_EMBD),
                               (unsigned long long)(i % DS4_N_EMBD), fg[i], fw[i], tol);
                        exit(1);
                    }
                }
                free(gb);
                free(fg);
                free(fw);
            }

            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < 3u; s++) {
                if (spans_n[s] > 1u) CHECK(glm_dflash_keep(&p_sess[s]->glm_graph, m, &w_kda, sp[s].pos0, keeps_n[s]));
            }
            for (uint32_t s = 0; s < 3u; s++) {
                ds4_glm_gpu_graph *gr = &r_sess[s]->glm_graph;
                CHECK(ds4_gpu_tensor_copy(gr->layer_kda_conv_state[kda_il], 0, conv0[s], 0, conv_words * 4u));
                CHECK(ds4_gpu_tensor_copy(gr->layer_kda_recurrent_state[kda_il], 0, rec0[s], 0, rec_words * 4u));
                ds4_gpu_tensor *an_s = glm53_rows_view(pb->batch_attn_norm, sp[s].row0, keeps_n[s], DS4_N_EMBD);
                ds4_gpu_tensor *saved_an = pb->batch_attn_norm;
                pb->batch_attn_norm = an_s;
                CHECK(glm53_graph_encode_kda_projections(pb, m, lk_full, keeps_n[s], false));
                pb->batch_attn_norm = saved_an;
                const glm53_kda_kernel_weights kw = glm53_kda_weights(gr, lk_full);
                CHECK(ds4_gpu_glm53_kda_prefill(
                        pb->batch_kda_out, NULL, gr->layer_kda_conv_state[kda_il],
                        gr->layer_kda_recurrent_state[kda_il],
                        pb->batch_kda_q, pb->batch_kda_k, pb->batch_kda_v,
                        pb->batch_kda_raw_gate, pb->batch_kda_raw_beta, pb->batch_kda_output_gate,
                        m->map, m->size, kw.q_conv, kw.k_conv, kw.v_conv, kw.a_log, kw.dt_bias,
                        lk_full->kda_o_norm->abs_offset, kw.heads, keeps_n[s],
                        DS4_KDA_GATE_LOWER_BOUND, DS4_RMS_EPS));
                ds4_gpu_tensor_free(an_s);
            }
            CHECK(ds4_gpu_end_commands());
            for (uint32_t s = 0; s < 3u; s++) {
                ds4_glm_gpu_graph *gp = &p_sess[s]->glm_graph, *gr = &r_sess[s]->glm_graph;
                float *cp = malloc(conv_words * sizeof(float)), *cr = malloc(conv_words * sizeof(float));
                float *rp = malloc(rec_words * sizeof(float)), *rr = malloc(rec_words * sizeof(float));
                CHECK(cp && cr && rp && rr &&
                      ds4_gpu_tensor_read(gp->layer_kda_conv_state[kda_il], 0, cp, conv_words * 4u) &&
                      ds4_gpu_tensor_read(gr->layer_kda_conv_state[kda_il], 0, cr, conv_words * 4u) &&
                      ds4_gpu_tensor_read(gp->layer_kda_recurrent_state[kda_il], 0, rp, rec_words * 4u) &&
                      ds4_gpu_tensor_read(gr->layer_kda_recurrent_state[kda_il], 0, rr, rec_words * 4u));
                for (uint64_t i = 0; i < conv_words; i++) CHECK(fabsf(cp[i] - cr[i]) <= 1e-4f + 1e-4f * fabsf(cr[i]));
                for (uint64_t i = 0; i < rec_words; i++) CHECK(fabsf(rp[i] - rr[i]) <= 1e-4f + 1e-4f * fabsf(rr[i]));
                free(cp); free(cr); free(rp); free(rr);
            }
        }
        for (uint32_t s = 0; s < 3u; s++) {
            ds4_gpu_tensor_free(conv0[s]);
            ds4_gpu_tensor_free(rec0[s]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.layer_kda_conv_state[kda_il]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.dflash_kda_spare_conv[kda_il]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.dflash_kda_spare_state[kda_il]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.dflash_stash[kda_il]);
            ds4_gpu_tensor_free(p_sess[s]->glm_graph.dflash_state_backup);
            ds4_gpu_tensor_free(r_sess[s]->glm_graph.layer_kda_conv_state[kda_il]);
            ds4_gpu_tensor_free(r_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il]);
            free(p_sess[s]);
            free(r_sess[s]);
        }
        ds4_gpu_tensor_free(pb->batch_attn_norm);
        ds4_gpu_tensor_free(pb->batch_kda_q);
        ds4_gpu_tensor_free(pb->batch_kda_k);
        ds4_gpu_tensor_free(pb->batch_kda_v);
        ds4_gpu_tensor_free(pb->batch_kda_lowrank);
        ds4_gpu_tensor_free(pb->batch_kda_lowrank2);
        ds4_gpu_tensor_free(pb->batch_kda_raw_gate);
        ds4_gpu_tensor_free(pb->batch_kda_raw_beta);
        ds4_gpu_tensor_free(pb->batch_kda_output_gate);
        ds4_gpu_tensor_free(pb->batch_kda_out);
        ds4_gpu_tensor_free(pb->batch_attn_out);
        ds4_gpu_tensor_free(ref_attn_out);
        free(pb_s);
    }

    {
        const uint32_t dsa_il = IL;
        const uint32_t cap = 2304u;
        const uint32_t spans_n[3] = {2u, 4u, 3u};
        const uint32_t pos0_n[3] = {15u, 2049u, 2100u};
        const uint32_t keeps_n[3] = {2u, 2u, 1u};
        const uint32_t total_r = 9u;
        const uint32_t idim = DS4_N_INDEXER_HEAD_DIM;
        const uint64_t kv_bytes = (uint64_t)cap * DS4_N_KV_LORA * glm_graph_compact_cache_elem_bytes();
        const uint64_t rope_bytes = ROPE_BYTES + (uint64_t)cap * DS4_N_ROT * sizeof(float);
        const uint64_t pool_cap = (cap + DS4_GLM53_INDEX_POOL_SIZE - 1u) / DS4_GLM53_INDEX_POOL_SIZE;
        const uint64_t pool_bytes = pool_cap * idim * glm_graph_compact_cache_elem_bytes();
        const uint64_t tail_bytes = (uint64_t)DS4_GLM53_INDEX_POOL_SIZE * idim * sizeof(float);
        const uint32_t sel_w = glm53_graph_indexer_selected_limit();
        const uint32_t sblocks = glm_graph_indexed_decode_split_blocks();

        const glm_dfly_weights saved_dfly = g_glm_dfly;
        g_glm_dfly.ready = true;
        g_glm_dfly.index_layer[0] = dsa_il;
        g_glm_dfly.index_layer[1] = 99u;
        g_glm_dfly.index_layer[2] = 100u;

        ds4_session *p_sess[3], *r_sess[3];
        struct glm_dfly_state df_p[3] = {0};
        ds4_gpu_tensor *kv0[3], *pool0[3], *tk0[3], *tg0[3];
        const bool cache_f16 = glm_graph_compact_cache_is_f16() != 0;
        const uint64_t kv_elems = (uint64_t)cap * DS4_N_KV_LORA;
        const uint64_t pool_elems = pool_cap * idim;
        _Float16 *kv_h = cache_f16 ? malloc(kv_elems * sizeof(_Float16)) : NULL;
        _Float16 *pool_h = cache_f16 ? malloc(pool_elems * sizeof(_Float16)) : NULL;
        CHECK(!cache_f16 || (kv_h && pool_h));
        for (uint32_t s = 0; s < 3u; s++) {
            kv0[s] = alloc_bytes(kv_bytes);
            pool0[s] = alloc_bytes(pool_bytes);
            tk0[s] = alloc_bytes(tail_bytes);
            tg0[s] = alloc_bytes(tail_bytes);
            if (cache_f16) {
                for (uint64_t j = 0; j < kv_elems; j++) kv_h[j] = (_Float16)(0.25f * random_value());
                for (uint64_t j = 0; j < pool_elems; j++) pool_h[j] = (_Float16)(0.25f * random_value());
                CHECK(ds4_gpu_tensor_write(kv0[s], 0, kv_h, kv_bytes));
                CHECK(ds4_gpu_tensor_write(pool0[s], 0, pool_h, pool_bytes));
            } else {
                write_random(kv0[s], kv_elems, 0.25f, false);
                write_random(pool0[s], pool_elems, 0.25f, false);
            }
            write_random(tk0[s], tail_bytes / 4u, 0.25f, false);
            write_random(tg0[s], tail_bytes / 4u, 0.25f, false);
            p_sess[s] = tape_session();
            r_sess[s] = tape_session();
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? p_sess[s] : r_sess[s])->glm_graph;
                g->layer_start = dsa_il;
                g->layer_end = dsa_il;
                g->compact_cache_cap = cap;
                g->q_dim = q_row;
                g->heads_dim = heads_row;
                g->q_nope = DS4_N_KEY_MLA - DS4_N_ROT;
                g->kv_raw_dim = DS4_N_KV_LORA + DS4_N_ROT;
                g->layer_kv_lora_cache[dsa_il] = alloc_bytes(kv_bytes);
                g->layer_k_rope_cache[dsa_il] = alloc_bytes(rope_bytes);
                g->layer_indexer_key_cache[dsa_il] = alloc_bytes(pool_bytes);
                g->layer_indexer_tail_k[dsa_il] = alloc_bytes(2u * tail_bytes);
                g->layer_indexer_tail_gate[dsa_il] = ds4_gpu_tensor_view(
                        g->layer_indexer_tail_k[dsa_il], tail_bytes, tail_bytes);
                CHECK(g->layer_indexer_tail_gate[dsa_il] != NULL);
                g->indexer_q = alloc_bytes((uint64_t)DS4_N_INDEXER_HEAD * idim * sizeof(float));
                g->indexer_weights = alloc_bytes((uint64_t)DS4_N_INDEXER_HEAD * sizeof(float));
                g->indexer_scores = alloc_bytes((uint64_t)cap * sizeof(float));
                g->indexer_pool_selected = alloc_bytes((uint64_t)cap * sizeof(uint32_t));
                g->indexer_selected = alloc_bytes((uint64_t)cap * sizeof(uint32_t));
                g->attn_partial_lora = alloc_bytes((uint64_t)sblocks * lora_row * sizeof(float));
                g->attn_partial_ms = alloc_bytes((uint64_t)sblocks * DS4_N_HEAD * 2u * sizeof(float));
                if (w == 0) {
                    g->dflash_stash[dsa_il] = alloc_bytes(glm_dflash_stash_bytes(dsa_il, spans_n[s]));
                    g->dflash_state_backup = alloc_bytes(glm53_graph_spec_state_bytes(g));
                    df_p[s].drafts = true;
                    df_p[s].block = GLM_DFLY_BLOCK;
                    df_p[s].sel_width = sel_w;
                    df_p[s].sel[0] = alloc_bytes((uint64_t)GLM_DFLY_BLOCK * sel_w * sizeof(uint32_t));
                    g->dfly = &df_p[s];
                }
            }
        }
        ds4_session *pb_s = tape_session();
        ds4_glm_gpu_graph *pb = &pb_s->glm_graph;
        pb->compact_cache_cap = cap;
        pb->q_dim = q_row;
        pb->heads_dim = heads_row;
        pb->q_nope = DS4_N_KEY_MLA - DS4_N_ROT;
        pb->kv_raw_dim = DS4_N_KV_LORA + DS4_N_ROT;
        pb->batch_attn_norm = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        pb->batch_q_rank = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
        pb->batch_q_rank_norm = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
        pb->batch_kv_raw = alloc_bytes((uint64_t)RMAX * pb->kv_raw_dim * sizeof(float));
        pb->batch_q = alloc_bytes((uint64_t)RMAX * q_row * sizeof(float));
        pb->batch_qk_low = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
        pb->batch_attn_lora = alloc_bytes((uint64_t)RMAX * lora_row * sizeof(float));
        pb->batch_heads = alloc_bytes((uint64_t)RMAX * heads_row * sizeof(float));
        pb->batch_attn_out = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        pb->batch_indexer_k = alloc_bytes((uint64_t)RMAX * idim * sizeof(float));
        pb->batch_indexer_gate = alloc_bytes((uint64_t)RMAX * idim * sizeof(float));
        pb->batch_indexer_q = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * idim * sizeof(float));
        pb->batch_indexer_weights = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * sizeof(float));
        ds4_gpu_tensor *ref_out = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *ref_sel_b1 = alloc_bytes((uint64_t)sel_w * sizeof(uint32_t));
        for (uint32_t s = 0; s < 3u; s++) {
            p_sess[s]->glm_graph.batch_indexer_k = pb->batch_indexer_k;
            p_sess[s]->glm_graph.batch_indexer_gate = pb->batch_indexer_gate;
        }
        write_random(pb->batch_attn_norm, (uint64_t)RMAX * DS4_N_EMBD, 0.4f, false);
        poison(pb->batch_attn_out, (uint64_t)RMAX * DS4_N_EMBD);
        poison(ref_out, (uint64_t)RMAX * DS4_N_EMBD);

        CHECK(ds4_gpu_begin_commands());
        for (uint32_t s = 0; s < 3u; s++) {
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? p_sess[s] : r_sess[s])->glm_graph;
                CHECK(ds4_gpu_tensor_copy(g->layer_kv_lora_cache[dsa_il], 0, kv0[s], 0, kv_bytes));
                CHECK(ds4_gpu_tensor_copy(g->layer_indexer_key_cache[dsa_il], 0, pool0[s], 0, pool_bytes));
                CHECK(ds4_gpu_tensor_copy(g->layer_indexer_tail_k[dsa_il], 0, tk0[s], 0, tail_bytes));
                CHECK(ds4_gpu_tensor_copy(g->layer_indexer_tail_gate[dsa_il], 0, tg0[s], 0, tail_bytes));
            }
        }
        CHECK(ds4_gpu_end_commands());

        glm53_packed_span sp[3];
        uint32_t r0 = 0;
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t s = 0; s < 3u; s++) {
            ds4_glm_gpu_graph *g = &p_sess[s]->glm_graph;
            CHECK(glm53_graph_copy_spec_state_layers(g, g->dflash_state_backup, true, false, false));
            g->dflash_verify = 1;
            g->dflash_swapped = false;
            g->dflash_stash_rows = spans_n[s];
            sp[s] = (glm53_packed_span){
                .g = g, .pos0 = pos0_n[s], .span = spans_n[s], .row0 = r0, .saved = true,
            };
            r0 += spans_n[s];
        }
        CHECK(glm53_graph_encode_dsa_packed_spans(pb, sp, 3u, total_r, m, ld_full, dsa_il));
        CHECK(ds4_gpu_end_commands());
        for (uint32_t s = 0; s < 3u; s++) p_sess[s]->glm_graph.dflash_verify = 0;

        CHECK(df_p[0].snap.sel_pos0[0] == 15u && df_p[0].snap.sel_rows[0] == 2u && df_p[0].snap.sel_dense[0]);
        CHECK(df_p[1].snap.sel_pos0[0] == 2049u && df_p[1].snap.sel_rows[0] == 4u && !df_p[1].snap.sel_dense[0]);
        CHECK(df_p[2].snap.sel_pos0[0] == 2100u && df_p[2].snap.sel_rows[0] == 3u && !df_p[2].snap.sel_dense[0]);

        CHECK(ds4_gpu_begin_commands());
        for (uint32_t s = 0; s < 3u; s++) {
            glm53_packed_span one = {
                .g = &r_sess[s]->glm_graph, .pos0 = pos0_n[s], .span = spans_n[s], .row0 = 0u,
            };
            ds4_gpu_tensor *an_s = glm53_rows_view(pb->batch_attn_norm, sp[s].row0, spans_n[s], DS4_N_EMBD);
            ds4_gpu_tensor *out_s = glm53_rows_view(ref_out, sp[s].row0, spans_n[s], DS4_N_EMBD);
            ds4_gpu_tensor *saved_an = pb->batch_attn_norm, *saved_out = pb->batch_attn_out;
            pb->batch_attn_norm = an_s;
            pb->batch_attn_out = out_s;
            CHECK(glm53_graph_encode_dsa_packed_spans(pb, &one, 1u, spans_n[s], m, ld_full, dsa_il));
            if (s == 1u) {
                CHECK(ds4_gpu_tensor_copy(ref_sel_b1, 0, r_sess[1]->glm_graph.indexer_selected, 0,
                                          (uint64_t)sel_w * sizeof(uint32_t)));
            }
            pb->batch_attn_norm = saved_an;
            pb->batch_attn_out = saved_out;
            ds4_gpu_tensor_free(out_s);
            ds4_gpu_tensor_free(an_s);
        }
        CHECK(ds4_gpu_end_commands());

        {
            const uint64_t n = (uint64_t)RMAX * DS4_N_EMBD;
            uint32_t *gb = words(pb->batch_attn_out, n);
            float *fg = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
            CHECK(fg && fw &&
                  ds4_gpu_tensor_read(pb->batch_attn_out, 0, fg, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(ref_out, 0, fw, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                if (i / DS4_N_EMBD >= total_r) {
                    CHECK((gb[i] & 0x7fc00000u) == 0x7fc00000u);
                    continue;
                }
                CHECK(isfinite(fg[i]) && isfinite(fw[i]));
                const float tol = 1e-4f + 1e-4f * fabsf(fw[i]);
                if (fabsf(fg[i] - fw[i]) > tol) {
                    printf("FAIL packed DSA row=%llu col=%llu got=%g want=%g tol=%g\n",
                           (unsigned long long)(i / DS4_N_EMBD),
                           (unsigned long long)(i % DS4_N_EMBD), fg[i], fw[i], tol);
                    exit(1);
                }
            }
            free(gb);
            free(fg);
            free(fw);
        }
        {
            uint32_t *got_sel = malloc((size_t)sel_w * sizeof(uint32_t));
            uint32_t *want_sel = malloc((size_t)sel_w * sizeof(uint32_t));
            CHECK(got_sel && want_sel &&
                  ds4_gpu_tensor_read(df_p[1].sel[0], (uint64_t)3u * sel_w * sizeof(uint32_t),
                                      got_sel, (uint64_t)sel_w * sizeof(uint32_t)) &&
                  ds4_gpu_tensor_read(ref_sel_b1, 0, want_sel, (uint64_t)sel_w * sizeof(uint32_t)));
            CHECK(memcmp(got_sel, want_sel, (size_t)sel_w * sizeof(uint32_t)) == 0);
            free(got_sel);
            free(want_sel);
        }

        ds4_weights w_dsa = {0};
        w_dsa.layer[dsa_il] = *ld_full;
        CHECK(ds4_gpu_begin_commands());
        CHECK(glm_dflash_keep(&p_sess[1]->glm_graph, m, &w_dsa, pos0_n[1], keeps_n[1]));
        {
            ds4_glm_gpu_graph *gr = &r_sess[1]->glm_graph;
            CHECK(ds4_gpu_tensor_copy(gr->layer_indexer_key_cache[dsa_il], 0, pool0[1], 0, pool_bytes));
            CHECK(ds4_gpu_tensor_copy(gr->layer_indexer_tail_k[dsa_il], 0, tk0[1], 0, tail_bytes));
            CHECK(ds4_gpu_tensor_copy(gr->layer_indexer_tail_gate[dsa_il], 0, tg0[1], 0, tail_bytes));
            ds4_gpu_tensor *an_k = glm53_rows_view(pb->batch_attn_norm, sp[1].row0, keeps_n[1], DS4_N_EMBD);
            CHECK(glm53_indexer_kg_session_rows(pb->batch_indexer_k, pb->batch_indexer_gate, m, ld_full,
                                                an_k, keeps_n[1]));
            CHECK(ds4_gpu_glm53_indexer_pool_update_tensor(
                    gr->layer_indexer_key_cache[dsa_il], gr->layer_indexer_tail_k[dsa_il],
                    gr->layer_indexer_tail_gate[dsa_il], pb->batch_indexer_k, pb->batch_indexer_gate,
                    m->map, m->size, ld_full->indexer_k_norm->abs_offset,
                    ld_full->indexer_k_norm_b->abs_offset, ld_full->indexer_compressor_ape->abs_offset,
                    pos0_n[1], keeps_n[1], cap, idim, DS4_GLM53_INDEX_POOL_SIZE, 1.0e-6f,
                    glm_graph_compact_cache_is_f16()));
            ds4_gpu_tensor_free(an_k);
        }
        CHECK(ds4_gpu_end_commands());
        const uint64_t committed_pools = (uint64_t)(pos0_n[1] + keeps_n[1]) / DS4_GLM53_INDEX_POOL_SIZE;
        const uint64_t committed_pool_bytes = committed_pools * idim * glm_graph_compact_cache_elem_bytes();
        same_buffer("packed DSA rollback indexer pool", 1, pos0_n[1],
                    p_sess[1]->glm_graph.layer_indexer_key_cache[dsa_il],
                    r_sess[1]->glm_graph.layer_indexer_key_cache[dsa_il], committed_pool_bytes);
        same_buffer("packed DSA rollback indexer tail_k", 1, pos0_n[1],
                    p_sess[1]->glm_graph.layer_indexer_tail_k[dsa_il],
                    r_sess[1]->glm_graph.layer_indexer_tail_k[dsa_il], tail_bytes);
        same_buffer("packed DSA rollback indexer tail_gate", 1, pos0_n[1],
                    p_sess[1]->glm_graph.layer_indexer_tail_gate[dsa_il],
                    r_sess[1]->glm_graph.layer_indexer_tail_gate[dsa_il], tail_bytes);

        g_glm_dfly = saved_dfly;
        free(kv_h);
        free(pool_h);
        for (uint32_t s = 0; s < 3u; s++) {
            ds4_gpu_tensor_free(kv0[s]);
            ds4_gpu_tensor_free(pool0[s]);
            ds4_gpu_tensor_free(tk0[s]);
            ds4_gpu_tensor_free(tg0[s]);
            ds4_gpu_tensor_free(df_p[s].sel[0]);
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? p_sess[s] : r_sess[s])->glm_graph;
                ds4_gpu_tensor_free(g->layer_kv_lora_cache[dsa_il]);
                ds4_gpu_tensor_free(g->layer_k_rope_cache[dsa_il]);
                ds4_gpu_tensor_free(g->layer_indexer_key_cache[dsa_il]);
                ds4_gpu_tensor_free(g->layer_indexer_tail_k[dsa_il]);
                ds4_gpu_tensor_free(g->layer_indexer_tail_gate[dsa_il]);
                ds4_gpu_tensor_free(g->indexer_q);
                ds4_gpu_tensor_free(g->indexer_weights);
                ds4_gpu_tensor_free(g->indexer_scores);
                ds4_gpu_tensor_free(g->indexer_pool_selected);
                ds4_gpu_tensor_free(g->indexer_selected);
                ds4_gpu_tensor_free(g->attn_partial_lora);
                ds4_gpu_tensor_free(g->attn_partial_ms);
                if (w == 0) {
                    ds4_gpu_tensor_free(g->dflash_stash[dsa_il]);
                    ds4_gpu_tensor_free(g->dflash_state_backup);
                }
                free(w == 0 ? p_sess[s] : r_sess[s]);
            }
        }
        ds4_gpu_tensor_free(pb->batch_attn_norm);
        ds4_gpu_tensor_free(pb->batch_q_rank);
        ds4_gpu_tensor_free(pb->batch_q_rank_norm);
        ds4_gpu_tensor_free(pb->batch_kv_raw);
        ds4_gpu_tensor_free(pb->batch_q);
        ds4_gpu_tensor_free(pb->batch_qk_low);
        ds4_gpu_tensor_free(pb->batch_attn_lora);
        ds4_gpu_tensor_free(pb->batch_heads);
        ds4_gpu_tensor_free(pb->batch_attn_out);
        ds4_gpu_tensor_free(pb->batch_indexer_k);
        ds4_gpu_tensor_free(pb->batch_indexer_gate);
        ds4_gpu_tensor_free(pb->batch_indexer_q);
        ds4_gpu_tensor_free(pb->batch_indexer_weights);
        ds4_gpu_tensor_free(ref_out);
        ds4_gpu_tensor_free(ref_sel_b1);
        free(pb_s);
    }

    free(s_judge);
    free(eng);
    printf("GLM-5.3 batched spec + sampled DFlash2 + packed DFly2/DFlash2 parity: 512 exact rejection-sampling "
           "trials + 4,000-draw marginal + all rollback switches + ragged KDA (swap/stash/rollback) + ragged DSA "
           "(dense/boundary/indexed + DFly2 sel snap + indexer rollback): PASS\n");
}

static void check_phase2_bw_switches_and_rollbacks(
        rows_state *s,
        const ds4_model *m,
        const ds4_layer_weights *q8,
        const ds4_layer_weights *q4,
        const ds4_layer_weights *lk,
        const ds4_layer_weights *ld,
        const ds4_tensor *bhead) {
    CHECK(glm53_graph_batch_flush_every() == 0u);
    CHECK(setenv("DS4_METAL_GLM_ROWS_FLUSH", "4", 1) == 0);
    CHECK(glm53_graph_batch_flush_every() == 4u);
    CHECK(unsetenv("DS4_METAL_GLM_ROWS_FLUSH") == 0);
    CHECK(glm53_graph_batch_flush_every() == 0u);

    CHECK(glm53_graph_rows_indexer_q_enabled());
    CHECK(setenv("DS4_METAL_GLM_ROWS_INDEXER_Q", "0", 1) == 0);
    CHECK(!glm53_graph_rows_indexer_q_enabled());
    CHECK(unsetenv("DS4_METAL_GLM_ROWS_INDEXER_Q") == 0);
    CHECK(glm53_graph_rows_indexer_q_enabled());

    CHECK(glm53_proj_weight_once_enabled());
    CHECK(setenv("DS4_GLM53_PROJ_WEIGHT_ONCE", "0", 1) == 0);
    CHECK(!glm53_proj_weight_once_enabled());
    CHECK(unsetenv("DS4_GLM53_PROJ_WEIGHT_ONCE") == 0);
    CHECK(glm53_proj_weight_once_enabled());

    static const uint32_t mix_vis[RMAX] = {
        300, 1500, 400, 2048, 250, 1025, 512, 1600, 128, 1200, 500, 2050, 200, 900, 350, 1800
    };
    for (uint32_t i = 0; i < RMAX; i++) s->rows_valid[i] = (i % 2u) == 0u;
    const ds4_layer_weights *attn_l[2] = {q8, q4};
    const char *attn_tag[2] = {"Q8_0 attn rollback", "Q4_K attn rollback"};
    CHECK(setenv("DS4_GLM53_ATTN_WEIGHT_ONCE", "0", 1) == 0);
    static const uint32_t attn_rb_counts[] = {4u, 16u};
    for (size_t ci = 0; ci < sizeof(attn_rb_counts) / sizeof(attn_rb_counts[0]); ci++) {
        const uint32_t rows = attn_rb_counts[ci];
        for (int t = 0; t < 2; t++) {
            fill_row_inputs(s, mix_vis, rows);
            poison_outputs(s);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) alone_step(s, m, attn_l[t], i, mix_vis[i]);
            batch_step(s, m, attn_l[t], mix_vis, rows);
            CHECK(ds4_gpu_end_commands());
            same_words("qk_low", attn_tag[t], rows, mix_vis, s->qk_batch, s->qk_alone, lora_row);
            same_words("heads", attn_tag[t], rows, mix_vis, s->heads_batch, s->heads_alone, heads_row);
        }
    }
    CHECK(unsetenv("DS4_GLM53_ATTN_WEIGHT_ONCE") == 0);
    static const uint32_t attn_wo_counts[] = {9u, 12u, 16u};
    for (size_t ci = 0; ci < sizeof(attn_wo_counts) / sizeof(attn_wo_counts[0]); ci++) {
        const uint32_t rows = attn_wo_counts[ci];
        for (int t = 0; t < 2; t++) {
            fill_row_inputs(s, mix_vis, rows);
            poison_outputs(s);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) alone_step(s, m, attn_l[t], i, mix_vis[i]);
            batch_step(s, m, attn_l[t], mix_vis, rows);
            CHECK(ds4_gpu_end_commands());
            same_words("qk_low", "mixed 9/12/16-row weight-once", rows, mix_vis, s->qk_batch, s->qk_alone, lora_row);
            same_words("heads", "mixed 9/12/16-row weight-once", rows, mix_vis, s->heads_batch, s->heads_alone, heads_row);
        }
    }
    static const uint32_t qk_batch_counts[] = {2u, 3u, 8u, 9u, 16u};
    for (int rb = 0; rb < 2; rb++) {
        if (rb) CHECK(setenv("DS4_GLM53_ATTN_WEIGHT_ONCE", "0", 1) == 0);
        else CHECK(unsetenv("DS4_GLM53_ATTN_WEIGHT_ONCE") == 0);
        const char *tag = rb ? "verify qk_low typed_batch rollback" : "verify qk_low typed_batch";
        for (size_t ci = 0; ci < sizeof(qk_batch_counts) / sizeof(qk_batch_counts[0]); ci++) {
            const uint32_t rows = qk_batch_counts[ci];
            fill_row_inputs(s, mix_vis, rows);
            poison_outputs(s);
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < rows; i++) {
                ds4_gpu_tensor *qi = row_view(s->q, i, q_row);
                ds4_gpu_tensor *oi = row_view(s->qk_alone, i, lora_row);
                CHECK(ds4_gpu_glm_qk_lowrank_typed_tensor(oi, qi, m->map, m->size, q8->attn_k_b->abs_offset,
                                                          q8->attn_k_b->type, DS4_N_HEAD, DS4_N_KV_LORA,
                                                          (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT), DS4_N_KEY_MLA) != 0);
                ds4_gpu_tensor_free(oi);
                ds4_gpu_tensor_free(qi);
            }
            CHECK(ds4_gpu_glm_qk_lowrank_typed_batch_tensor(s->qk_batch, s->q, m->map, m->size,
                                                            q8->attn_k_b->abs_offset, q8->attn_k_b->type, rows,
                                                            DS4_N_HEAD, DS4_N_KV_LORA,
                                                            (uint32_t)(DS4_N_KEY_MLA - DS4_N_ROT), DS4_N_KEY_MLA) != 0);
            CHECK(ds4_gpu_end_commands());
            same_words("qk_low", tag, rows, mix_vis, s->qk_batch, s->qk_alone, lora_row);
        }
    }
    CHECK(unsetenv("DS4_GLM53_ATTN_WEIGHT_ONCE") == 0);

    const uint64_t kda_proj = (uint64_t)DS4_N_KDA_HEAD * DS4_N_KDA_HEAD_DIM;
    const uint64_t iq_dim = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint32_t kv_raw_dim = (uint32_t)ld->attn_kv_a_mqa->dim[1];
    ds4_glm_gpu_graph *bg = calloc(1, sizeof(*bg));
    CHECK(bg != NULL);
    bg->glm53 = true;
    bg->kda_lowrank2 = alloc_bytes(DS4_N_KDA_HEAD_DIM * sizeof(float));
    bg->batch_attn_norm = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
    bg->batch_q_rank = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
    bg->batch_kv_raw = alloc_bytes((uint64_t)RMAX * kv_raw_dim * sizeof(float));
    bg->batch_q_rank_norm = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
    bg->batch_kda_q = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    bg->batch_kda_k = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    bg->batch_kda_v = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    bg->batch_kda_lowrank = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD_DIM * sizeof(float));
    bg->batch_kda_lowrank2 = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD_DIM * sizeof(float));
    bg->batch_kda_raw_beta = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD * sizeof(float));
    bg->batch_kda_raw_gate = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    bg->batch_kda_output_gate = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    bg->batch_indexer_k = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    bg->batch_indexer_gate = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    bg->batch_indexer_q = alloc_bytes((uint64_t)RMAX * iq_dim * sizeof(float));
    bg->batch_indexer_weights = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * sizeof(float));

    ds4_gpu_tensor *ref_qa = alloc_bytes((uint64_t)RMAX * DS4_N_LORA_Q * sizeof(float));
    ds4_gpu_tensor *ref_kva = alloc_bytes((uint64_t)RMAX * kv_raw_dim * sizeof(float));
    ds4_gpu_tensor *ref_beta = alloc_bytes((uint64_t)RMAX * DS4_N_KDA_HEAD * sizeof(float));
    ds4_gpu_tensor *ref_gate = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    ds4_gpu_tensor *ref_ogate = alloc_bytes((uint64_t)RMAX * kda_proj * sizeof(float));
    ds4_gpu_tensor *ref_ik = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    ds4_gpu_tensor *ref_ig = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    ds4_gpu_tensor *ref_iq = alloc_bytes((uint64_t)RMAX * iq_dim * sizeof(float));
    ds4_gpu_tensor *ref_iw = alloc_bytes((uint64_t)RMAX * DS4_N_INDEXER_HEAD * sizeof(float));

    static const uint32_t proj_counts[] = {2, 8, 9, 16};
    for (int mode = 0; mode < 2; mode++) {
        if (mode == 1) CHECK(setenv("DS4_GLM53_PROJ_WEIGHT_ONCE", "0", 1) == 0);
        else CHECK(unsetenv("DS4_GLM53_PROJ_WEIGHT_ONCE") == 0);
        for (size_t ci = 0; ci < sizeof(proj_counts) / sizeof(proj_counts[0]); ci++) {
            const uint32_t rows = proj_counts[ci];
            write_random(bg->batch_attn_norm, (uint64_t)RMAX * DS4_N_EMBD, 1.0f, false);
            write_random(bg->batch_q_rank_norm, (uint64_t)RMAX * DS4_N_LORA_Q, 1.0f, false);
            poison(bg->batch_q_rank, (uint64_t)RMAX * DS4_N_LORA_Q);
            poison(bg->batch_kv_raw, (uint64_t)RMAX * kv_raw_dim);
            poison(bg->batch_kda_raw_beta, (uint64_t)RMAX * DS4_N_KDA_HEAD);
            poison(bg->batch_kda_raw_gate, (uint64_t)RMAX * kda_proj);
            poison(bg->batch_kda_output_gate, (uint64_t)RMAX * kda_proj);
            poison(bg->batch_indexer_k, (uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM);
            poison(bg->batch_indexer_gate, (uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM);
            poison(bg->batch_indexer_q, (uint64_t)RMAX * iq_dim);
            poison(bg->batch_indexer_weights, (uint64_t)RMAX * DS4_N_INDEXER_HEAD);
            poison(ref_qa, (uint64_t)RMAX * DS4_N_LORA_Q);
            poison(ref_kva, (uint64_t)RMAX * kv_raw_dim);
            poison(ref_beta, (uint64_t)RMAX * DS4_N_KDA_HEAD);
            poison(ref_gate, (uint64_t)RMAX * kda_proj);
            poison(ref_ogate, (uint64_t)RMAX * kda_proj);
            poison(ref_ik, (uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM);
            poison(ref_ig, (uint64_t)RMAX * DS4_N_INDEXER_HEAD_DIM);
            poison(ref_iq, (uint64_t)RMAX * iq_dim);
            poison(ref_iw, (uint64_t)RMAX * DS4_N_INDEXER_HEAD);

            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < rows; r++) {
                ds4_glm_gpu_graph one = *bg;
                one.batch_attn_norm = row_view(bg->batch_attn_norm, r, DS4_N_EMBD);
                one.batch_q_rank = row_view(ref_qa, r, DS4_N_LORA_Q);
                one.batch_kv_raw = row_view(ref_kva, r, kv_raw_dim);
                one.batch_q_rank_norm = row_view(bg->batch_q_rank_norm, r, DS4_N_LORA_Q);
                one.batch_kda_q = row_view(bg->batch_kda_q, r, kda_proj);
                one.batch_kda_k = row_view(bg->batch_kda_k, r, kda_proj);
                one.batch_kda_v = row_view(bg->batch_kda_v, r, kda_proj);
                one.batch_kda_lowrank = row_view(bg->batch_kda_lowrank, r, DS4_N_KDA_HEAD_DIM);
                one.batch_kda_lowrank2 = row_view(bg->batch_kda_lowrank2, r, DS4_N_KDA_HEAD_DIM);
                one.batch_kda_raw_beta = row_view(ref_beta, r, DS4_N_KDA_HEAD);
                one.batch_kda_raw_gate = row_view(ref_gate, r, kda_proj);
                one.batch_kda_output_gate = row_view(ref_ogate, r, kda_proj);
                one.batch_indexer_k = row_view(ref_ik, r, DS4_N_INDEXER_HEAD_DIM);
                one.batch_indexer_gate = row_view(ref_ig, r, DS4_N_INDEXER_HEAD_DIM);
                one.batch_indexer_q = row_view(ref_iq, r, iq_dim);
                one.batch_indexer_weights = row_view(ref_iw, r, DS4_N_INDEXER_HEAD);
                CHECK(glm53_dsa_q_kv_a_session_rows(&one, m, ld, kv_raw_dim, 1u, true));
                CHECK(glm53_graph_encode_kda_projections(&one, m, lk, 1u, true));
                CHECK(glm53_indexer_kg_session_rows(one.batch_indexer_k, one.batch_indexer_gate,
                                                    m, ld, one.batch_attn_norm, 1u));
                CHECK(glm53_indexer_q_session_rows(&one, m, ld, 1u));
                ds4_gpu_tensor_free(one.batch_attn_norm);
                ds4_gpu_tensor_free(one.batch_q_rank);
                ds4_gpu_tensor_free(one.batch_kv_raw);
                ds4_gpu_tensor_free(one.batch_q_rank_norm);
                ds4_gpu_tensor_free(one.batch_kda_q);
                ds4_gpu_tensor_free(one.batch_kda_k);
                ds4_gpu_tensor_free(one.batch_kda_v);
                ds4_gpu_tensor_free(one.batch_kda_lowrank);
                ds4_gpu_tensor_free(one.batch_kda_lowrank2);
                ds4_gpu_tensor_free(one.batch_kda_raw_beta);
                ds4_gpu_tensor_free(one.batch_kda_raw_gate);
                ds4_gpu_tensor_free(one.batch_kda_output_gate);
                ds4_gpu_tensor_free(one.batch_indexer_k);
                ds4_gpu_tensor_free(one.batch_indexer_gate);
                ds4_gpu_tensor_free(one.batch_indexer_q);
                ds4_gpu_tensor_free(one.batch_indexer_weights);
            }
            CHECK(glm53_dsa_q_kv_a_session_rows(bg, m, ld, kv_raw_dim, rows, true));
            CHECK(glm53_graph_encode_kda_projections(bg, m, lk, rows, true));
            CHECK(glm53_indexer_kg_session_rows(bg->batch_indexer_k, bg->batch_indexer_gate,
                                                m, ld, bg->batch_attn_norm, rows));
            CHECK(glm53_indexer_q_session_rows(bg, m, ld, rows));
            CHECK(ds4_gpu_end_commands());

            const char *tag = mode == 0 ? "proj weight-once" : "proj rollback";
            same_words("DSA q_a", tag, rows, mix_vis, bg->batch_q_rank, ref_qa, DS4_N_LORA_Q);
            same_words("DSA kv_a", tag, rows, mix_vis, bg->batch_kv_raw, ref_kva, kv_raw_dim);
            same_words("KDA beta", tag, rows, mix_vis, bg->batch_kda_raw_beta, ref_beta, DS4_N_KDA_HEAD);
            same_words("KDA raw_gate", tag, rows, mix_vis, bg->batch_kda_raw_gate, ref_gate, (uint32_t)kda_proj);
            same_words("KDA output_gate", tag, rows, mix_vis, bg->batch_kda_output_gate, ref_ogate, (uint32_t)kda_proj);
            same_words("indexer_k", tag, rows, mix_vis, bg->batch_indexer_k, ref_ik, DS4_N_INDEXER_HEAD_DIM);
            same_words("indexer_gate", tag, rows, mix_vis, bg->batch_indexer_gate, ref_ig, DS4_N_INDEXER_HEAD_DIM);
            same_words("indexer_q", tag, rows, mix_vis, bg->batch_indexer_q, ref_iq, (uint32_t)iq_dim);
            same_words("indexer_weights", tag, rows, mix_vis, bg->batch_indexer_weights, ref_iw, DS4_N_INDEXER_HEAD);
        }
    }
    CHECK(unsetenv("DS4_GLM53_PROJ_WEIGHT_ONCE") == 0);

    ds4_gpu_tensor *ks_got = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
    ds4_gpu_tensor *ks_ref = alloc_bytes((uint64_t)RMAX * DS4_N_EMBD * sizeof(float));
    const uint64_t kda_half = kda_proj / 2u;
    static const uint32_t ks_counts[] = {9u, 16u};
    for (size_t ci = 0; ci < sizeof(ks_counts) / sizeof(ks_counts[0]); ci++) {
        const uint32_t rows = ks_counts[ci];
        write_random(bg->batch_kda_q, (uint64_t)RMAX * kda_half, 1.0f, false);
        poison(ks_got, (uint64_t)RMAX * DS4_N_EMBD);
        poison(ks_ref, (uint64_t)RMAX * DS4_N_EMBD);
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *ro = row_view(ks_ref, r, DS4_N_EMBD);
            CHECK(metal_graph_matmul_dense_quant_kslice(
                      ro, m, lk->kda_output, kda_proj, kda_half, kda_half, DS4_N_EMBD,
                      bg->batch_kda_q, (uint64_t)r * kda_half));
            ds4_gpu_tensor_free(ro);
        }
        CHECK(glm53_tp_kslice_rows(ks_got, m, lk->kda_output, kda_proj, kda_half, kda_half,
                                   DS4_N_EMBD, bg->batch_kda_q, 0u, kda_half, rows));
        CHECK(ds4_gpu_end_commands());
        same_words("TP kslice Q8_0", "9/16-row balanced split", rows, mix_vis, ks_got, ks_ref, DS4_N_EMBD);
    }
    ds4_gpu_tensor_free(ks_ref);
    ds4_gpu_tensor_free(ks_got);

    ds4_session *tp_s[RMAX];
    ds4_decode_item tp_items[RMAX];
    ds4_gpu_tensor *dummy_slice = alloc_bytes(64);
    for (int i = 0; i < RMAX; i++) {
        tp_s[i] = calloc(1, sizeof(ds4_session));
        CHECK(tp_s[i] != NULL);
        tp_items[i] = (ds4_decode_item){.session = tp_s[i]};
        ds4_glm_gpu_graph *gi = &tp_s[i]->glm_graph;
        gi->glm53 = true;
        gi->has_token_embd = true;
        gi->has_output_head = true;
        gi->full_kv_cache = false;
        gi->compact_cache_cap = 64u;
        gi->ctx_cap = 64u;
        gi->batch_cap = 16u;
        gi->batch_qk_low = dummy_slice;
        tp_s[i]->checkpoint.len = 4;
    }
    CHECK(glm53_graph_native_session_batch_supported(tp_items, 16));
    tp_s[0]->glm_graph.batch_cap = 8u;
    CHECK(!glm53_graph_native_session_batch_supported(tp_items, 16));
    tp_s[0]->glm_graph.batch_cap = 16u;

    uint32_t v0 = 0, nv = 0;
    CHECK(!glm53_graph_native_batch_tp_vocab_slice(tp_items, 16, &v0, &nv));
    for (int i = 0; i < RMAX; i++) {
        tp_s[i]->glm_graph.tp_vocab_slice = true;
        tp_s[i]->glm_graph.tp_logits_slice = dummy_slice;
        tp_s[i]->glm_graph.tp_vocab_v0 = 512u;
        tp_s[i]->glm_graph.tp_vocab_nv = 1024u;
    }
    CHECK(glm53_graph_native_batch_tp_vocab_slice(tp_items, 16, &v0, &nv) && v0 == 512u && nv == 1024u);
    tp_s[15]->glm_graph.tp_vocab_nv = 512u;
    CHECK(!glm53_graph_native_batch_tp_vocab_slice(tp_items, 16, &v0, &nv));
    tp_s[15]->glm_graph.tp_vocab_nv = 1024u;
    for (int i = 0; i < RMAX; i++) tp_s[i]->glm_graph.tp_vocab_v0 = (uint32_t)DS4_N_VOCAB - 512u;
    CHECK(!glm53_graph_native_batch_tp_vocab_slice(tp_items, 16, &v0, &nv));
    ds4_gpu_tensor_free(dummy_slice);
    for (int i = 0; i < RMAX; i++) free(tp_s[i]);

    const uint32_t slice_rows = 16u, slice_v0 = 512u, slice_nv = 1024u;
    ds4_gpu_tensor *full_logits = alloc_bytes((uint64_t)slice_rows * DS4_N_VOCAB * sizeof(float));
    ds4_gpu_tensor *slice_logits = alloc_bytes((uint64_t)slice_rows * slice_nv * sizeof(float));
    ds4_gpu_tensor *argmax_ids = alloc_bytes((uint64_t)slice_rows * sizeof(int32_t));
    write_random(bg->batch_attn_norm, (uint64_t)slice_rows * DS4_N_EMBD, 1.0f, false);
    CHECK(ds4_gpu_begin_commands());
    CHECK(glm53_graph_matmul_decode_rows(full_logits, m, bhead, DS4_N_EMBD, DS4_N_VOCAB,
                                         bg->batch_attn_norm, slice_rows));
    CHECK(glm53_graph_matmul_decode_rows_at(slice_logits, m, bhead, DS4_N_EMBD, slice_v0, slice_nv,
                                            bg->batch_attn_norm, slice_rows));
    CHECK(ds4_gpu_core_argmax_rows_tensor(argmax_ids, full_logits, DS4_N_VOCAB, slice_rows) != 0);
    CHECK(ds4_gpu_end_commands());
    uint32_t *fw = words(full_logits, (uint64_t)slice_rows * DS4_N_VOCAB);
    uint32_t *sw = words(slice_logits, (uint64_t)slice_rows * slice_nv);
    int32_t gpu_ids[16] = {0};
    CHECK(ds4_gpu_tensor_read(argmax_ids, 0, gpu_ids, sizeof(gpu_ids)) != 0);
    for (uint32_t r = 0; r < slice_rows; r++) {
        for (uint32_t j = 0; j < slice_nv; j++) {
            const uint32_t got = sw[(uint64_t)r * slice_nv + j];
            const uint32_t want = fw[(uint64_t)r * DS4_N_VOCAB + slice_v0 + j];
            if (got != want) {
                printf("FAIL TP vocab slice row %u col %u: slice 0x%08x full 0x%08x\n", r, j, got, want);
                exit(1);
            }
        }
        int32_t best_j = 0;
        float best_v = -INFINITY;
        for (uint32_t j = 0; j < DS4_N_VOCAB; j++) {
            float v = 0.0f;
            memcpy(&v, &fw[(uint64_t)r * DS4_N_VOCAB + j], sizeof(v));
            if (v > best_v) {
                best_v = v;
                best_j = (int32_t)j;
            }
        }
        if (gpu_ids[r] != best_j) {
            printf("FAIL GPU argmax B=16 row %u: gpu=%d host=%d\n", r, gpu_ids[r], best_j);
            exit(1);
        }
    }
    free(sw);
    free(fw);
    ds4_gpu_tensor_free(argmax_ids);
    ds4_gpu_tensor_free(slice_logits);
    ds4_gpu_tensor_free(full_logits);
    ds4_gpu_tensor_free(ref_iw);
    ds4_gpu_tensor_free(ref_iq);
    ds4_gpu_tensor_free(ref_ig);
    ds4_gpu_tensor_free(ref_ik);
    ds4_gpu_tensor_free(ref_ogate);
    ds4_gpu_tensor_free(ref_gate);
    ds4_gpu_tensor_free(ref_beta);
    ds4_gpu_tensor_free(ref_kva);
    ds4_gpu_tensor_free(ref_qa);
    ds4_gpu_tensor_free(bg->batch_indexer_weights);
    ds4_gpu_tensor_free(bg->batch_indexer_q);
    ds4_gpu_tensor_free(bg->batch_indexer_gate);
    ds4_gpu_tensor_free(bg->batch_indexer_k);
    ds4_gpu_tensor_free(bg->batch_kda_output_gate);
    ds4_gpu_tensor_free(bg->batch_kda_raw_gate);
    ds4_gpu_tensor_free(bg->batch_kda_raw_beta);
    ds4_gpu_tensor_free(bg->batch_kda_lowrank2);
    ds4_gpu_tensor_free(bg->batch_kda_lowrank);
    ds4_gpu_tensor_free(bg->batch_kda_v);
    ds4_gpu_tensor_free(bg->batch_kda_k);
    ds4_gpu_tensor_free(bg->batch_kda_q);
    ds4_gpu_tensor_free(bg->batch_q_rank_norm);
    ds4_gpu_tensor_free(bg->batch_kv_raw);
    ds4_gpu_tensor_free(bg->batch_q_rank);
    ds4_gpu_tensor_free(bg->batch_attn_norm);
    ds4_gpu_tensor_free(bg->kda_lowrank2);
    free(bg);
    printf("GLM-5.3 B=2..16 BW switches + rollbacks (flush=0/4, indexer_q on/off, attn/proj/DSA/kslice weight-once + "
           "rollbacks, 9/12/16-row mixed split/unsplit, batch_cap bound, B=16 TP vocab slice + GPU argmax): PASS\n");
}

static void check_packed_48_and_tp_worker_spec_wide(
        const ds4_model *m,
        const ds4_layer_weights *lk_full,
        const ds4_layer_weights *ld_full,
        const ds4_tensor *bhead) {
    CHECK(GLM53_PACKED_MAX_ROWS == 48);

    {
        ds4_glm_gpu_graph owner = {.glm53 = true, .owns_prefill_workspace = true};
        ds4_glm_gpu_graph borrower = {.glm53 = true, .owns_prefill_workspace = false, .prefill_workspace_holder = &owner};
        CHECK(glm53_graph_prefill_workspace_ensure(&borrower, 48u));
        CHECK(owner.glm53_prefill_cap == 48u && borrower.glm53_prefill_cap == 48u);
        CHECK(borrower.batch_hc_cur == owner.batch_hc_cur && borrower.batch_kda_q == owner.batch_kda_q);
        CHECK(glm53_graph_session_batch_logits_ensure(&borrower, 48u));
        CHECK(owner.session_batch_logits != NULL && owner.session_batch_logits_cap == 48u);
        CHECK(borrower.session_batch_logits == NULL && borrower.session_batch_logits_cap == 0u);
        CHECK(glm53_graph_session_batch_logits_tensor(&borrower, 48u) == owner.session_batch_logits);
        glm_graph_free_prefill_workspace(&borrower);
        CHECK(owner.session_batch_logits != NULL && owner.batch_hc_cur != NULL);
        glm_graph_free_prefill_workspace(&owner);
        CHECK(owner.session_batch_logits == NULL && owner.batch_hc_cur == NULL);
    }

    {
        const uint32_t hc_dim = DS4_N_HC * DS4_N_EMBD;
        const uint32_t hc_mix = DS4_N_HC * (DS4_N_HC + 2u);
        uint64_t at = 0;
        ds4_tensor t_fn = plan(&at, DS4_TENSOR_BF16, hc_dim, hc_mix);
        ds4_tensor t_sc = plan(&at, DS4_TENSOR_F32, 3u, 1u);
        ds4_tensor t_bs = plan(&at, DS4_TENSOR_F32, hc_mix, 1u);
        ds4_tensor t_nm = plan(&at, DS4_TENSOR_F32, DS4_N_EMBD, 1u);
        uint8_t *hc_map = NULL;
        CHECK(posix_memalign((void **)&hc_map, 16384, at) == 0);
        fill_float(hc_map, &t_fn, 0.0f, 0.02f);
        fill_float(hc_map, &t_sc, 0.1f, 0.02f);
        fill_float(hc_map, &t_bs, 0.0f, 0.05f);
        fill_float(hc_map, &t_nm, 1.0f, 0.1f);
        CHECK(ds4_gpu_set_model_map(hc_map, at));
        const ds4_model hm = {.map = hc_map, .size = at};

        ds4_glm_gpu_graph hg = {.glm53 = true, .owns_prefill_workspace = true};
        CHECK(glm53_graph_prefill_workspace_ensure(&hg, 48u));
        ds4_gpu_tensor *blk = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *prev = alloc_bytes(48ull * hc_dim * sizeof(float));
        ds4_gpu_tensor *sp_in = alloc_bytes(48ull * hc_mix * sizeof(float));
        ds4_gpu_tensor *ro_f = alloc_bytes(48ull * hc_dim * sizeof(float));
        ds4_gpu_tensor *ro_u = alloc_bytes(48ull * hc_dim * sizeof(float));
        ds4_gpu_tensor *co_f = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *co_u = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *no_f = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *no_u = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *sp_f = alloc_bytes(48ull * hc_mix * sizeof(float));
        ds4_gpu_tensor *sp_u = alloc_bytes(48ull * hc_mix * sizeof(float));
        write_random(blk, 48ull * DS4_N_EMBD, 0.4f, false);
        write_random(prev, 48ull * hc_dim, 0.4f, false);
        write_random(sp_in, 48ull * hc_mix, 0.2f, false);

        static const uint32_t hc_rows[] = {17u, 32u, 48u};
        for (size_t ci = 0; ci < sizeof(hc_rows) / sizeof(hc_rows[0]); ci++) {
            const uint32_t r = hc_rows[ci];
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm53_graph_hc_expand_pre_rows(&hg, &hm, &t_fn, &t_sc, &t_bs, &t_nm,
                                                 blk, prev, ro_f, co_f, no_f, sp_f, sp_in, r));
            CHECK(setenv("DS4_GLM53_HC_FUSED", "0", 1) == 0);
            CHECK(glm53_graph_hc_expand_pre_rows(&hg, &hm, &t_fn, &t_sc, &t_bs, &t_nm,
                                                 blk, prev, ro_u, co_u, no_u, sp_u, sp_in, r));
            CHECK(unsetenv("DS4_GLM53_HC_FUSED") == 0);
            CHECK(ds4_gpu_end_commands());
            const uint64_t n = (uint64_t)r * DS4_N_EMBD;
            float *gf = malloc(n * sizeof(float)), *gu = malloc(n * sizeof(float));
            CHECK(gf && gu &&
                  ds4_gpu_tensor_read(no_f, 0, gf, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(no_u, 0, gu, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                CHECK(isfinite(gf[i]) && isfinite(gu[i]));
                CHECK(fabsf(gf[i] - gu[i]) <= 2e-3f + 2e-3f * fabsf(gu[i]));
            }
            free(gf);
            free(gu);
        }
        ds4_gpu_tensor *hall[] = {blk, prev, sp_in, ro_f, ro_u, co_f, co_u, no_f, no_u, sp_f, sp_u};
        for (size_t i = 0; i < sizeof(hall) / sizeof(hall[0]); i++) ds4_gpu_tensor_free(hall[i]);
        glm_graph_free_prefill_workspace(&hg);
        free(hc_map);
        CHECK(ds4_gpu_set_model_map(m->map, m->size));
    }

    {
        const uint32_t kda_il = 0u;
        const uint32_t n_members = 12u, span_each = 4u, total_r = 48u;
        const uint64_t full_proj = (uint64_t)DS4_N_KDA_HEAD * DS4_N_KDA_HEAD_DIM;
        const uint64_t conv_words = 3u * (DS4_N_KDA_CONV - 1u) * full_proj;
        const uint64_t rec_words = full_proj * DS4_N_KDA_HEAD_DIM;
        ds4_session *ps[12], *rs[12];
        ds4_gpu_tensor *c0[12], *r0_st[12];
        for (uint32_t s = 0; s < n_members; s++) {
            c0[s] = alloc_bytes(conv_words * sizeof(float));
            r0_st[s] = alloc_bytes(rec_words * sizeof(float));
            write_random(c0[s], conv_words, 0.3f, false);
            write_random(r0_st[s], rec_words, 0.04f, false);
            ps[s] = tape_session();
            rs[s] = tape_session();
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? ps[s] : rs[s])->glm_graph;
                g->layer_start = kda_il;
                g->layer_end = kda_il;
                g->kda_nh = DS4_N_KDA_HEAD;
                g->layer_kda_conv_state[kda_il] = alloc_bytes(conv_words * sizeof(float));
                g->layer_kda_recurrent_state[kda_il] = alloc_bytes(rec_words * sizeof(float));
                if (w == 0) {
                    g->dflash_kda_spare_conv[kda_il] = alloc_bytes(conv_words * sizeof(float));
                    g->dflash_kda_spare_state[kda_il] = alloc_bytes(rec_words * sizeof(float));
                    g->dflash_stash[kda_il] = alloc_bytes(glm_dflash_stash_bytes(kda_il, span_each));
                    g->dflash_state_backup = alloc_bytes(glm53_graph_spec_state_bytes(g));
                }
            }
        }
        ds4_glm_gpu_graph pb = {.glm53 = true, .owns_prefill_workspace = true, .kda_nh = DS4_N_KDA_HEAD};
        CHECK(glm53_graph_prefill_workspace_ensure(&pb, total_r));
        pb.batch_attn_norm = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        pb.batch_attn_out = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *ref_out = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        write_random(pb.batch_attn_norm, (uint64_t)total_r * DS4_N_EMBD, 0.4f, false);

        glm53_packed_span sp[12];
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t s = 0; s < n_members; s++) {
            CHECK(ds4_gpu_tensor_copy(ps[s]->glm_graph.layer_kda_conv_state[kda_il], 0, c0[s], 0, conv_words * 4u));
            CHECK(ds4_gpu_tensor_copy(ps[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, r0_st[s], 0, rec_words * 4u));
            CHECK(ds4_gpu_tensor_copy(rs[s]->glm_graph.layer_kda_conv_state[kda_il], 0, c0[s], 0, conv_words * 4u));
            CHECK(ds4_gpu_tensor_copy(rs[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, r0_st[s], 0, rec_words * 4u));
            ds4_glm_gpu_graph *g = &ps[s]->glm_graph;
            g->dflash_swap = GLM_DFLASH_SWAP_ARMED;
            g->dflash_verify = 1;
            g->dflash_swapped = true;
            g->dflash_stash_rows = span_each;
            sp[s] = (glm53_packed_span){
                .g = g, .pos0 = 10u + s * 8u, .span = span_each, .row0 = s * span_each,
                .swapped = true, .saved = true,
            };
        }
        CHECK(glm53_graph_encode_kda_packed_spans(&pb, sp, n_members, total_r, m, lk_full, kda_il));
        for (uint32_t s = 0; s < n_members; s++) {
            ps[s]->glm_graph.dflash_verify = 0;
            ds4_glm_gpu_graph *gr = &rs[s]->glm_graph;
            ds4_gpu_tensor *an_s = glm53_rows_view(pb.batch_attn_norm, s * span_each, span_each, DS4_N_EMBD);
            ds4_gpu_tensor *out_s = glm53_rows_view(ref_out, s * span_each, span_each, DS4_N_EMBD);
            ds4_gpu_tensor *saved_an = pb.batch_attn_norm;
            pb.batch_attn_norm = an_s;
            CHECK(glm53_graph_encode_kda_projections(&pb, m, lk_full, span_each, false));
            pb.batch_attn_norm = saved_an;
            const glm53_kda_kernel_weights kw = glm53_kda_weights(gr, lk_full);
            CHECK(ds4_gpu_glm53_kda_prefill(
                pb.batch_kda_out, NULL, gr->layer_kda_conv_state[kda_il], gr->layer_kda_recurrent_state[kda_il],
                pb.batch_kda_q, pb.batch_kda_k, pb.batch_kda_v,
                pb.batch_kda_raw_gate, pb.batch_kda_raw_beta, pb.batch_kda_output_gate,
                m->map, m->size, kw.q_conv, kw.k_conv, kw.v_conv, kw.a_log, kw.dt_bias,
                lk_full->kda_o_norm->abs_offset, kw.heads, span_each, DS4_KDA_GATE_LOWER_BOUND, DS4_RMS_EPS));
            CHECK(glm53_graph_matmul_decode_rows_at(out_s, m, lk_full->kda_output, (uint32_t)full_proj, 0u,
                                                    DS4_N_EMBD, pb.batch_kda_out, span_each));
            ds4_gpu_tensor_free(out_s);
            ds4_gpu_tensor_free(an_s);
        }
        CHECK(ds4_gpu_end_commands());
        {
            const uint64_t n = (uint64_t)total_r * DS4_N_EMBD;
            float *fg = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
            CHECK(fg && fw &&
                  ds4_gpu_tensor_read(pb.batch_attn_out, 0, fg, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(ref_out, 0, fw, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                CHECK(isfinite(fg[i]) && isfinite(fw[i]));
                CHECK(fabsf(fg[i] - fw[i]) <= 1e-4f + 1e-4f * fabsf(fw[i]));
            }
            free(fg);
            free(fw);
        }

        const uint32_t r_h0[2] = {0u, 40u}, r_nh[2] = {40u, 24u};
        ds4_gpu_tensor *tp_part[2] = {
            alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float)),
            alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float)),
        };
        CHECK(setenv("DS4_GLM_ABLATE_COMBINE", "1", 1) == 0);
        for (int rank = 0; rank < 2; rank++) {
            pb.tp_world = 2u;
            pb.tp_rank = (uint32_t)rank;
            pb.kda_h0 = r_h0[rank];
            pb.kda_nh = r_nh[rank];
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < n_members; s++) {
                ds4_glm_gpu_graph *g = &ps[s]->glm_graph;
                glm_dflash_settle(g);
                g->tp_world = 2u;
                g->tp_rank = (uint32_t)rank;
                g->kda_h0 = r_h0[rank];
                g->kda_nh = r_nh[rank];
                CHECK(glm_tp_rows_kda_copy(
                    g->layer_kda_conv_state[kda_il], g->layer_kda_recurrent_state[kda_il],
                    r_h0[rank], r_nh[rank], c0[s], r0_st[s], r_h0[rank], r_nh[rank], false));
                g->dflash_swap = GLM_DFLASH_SWAP_ARMED;
                g->dflash_verify = 1;
                g->dflash_swapped = true;
                g->dflash_stash_rows = span_each;
                sp[s].swapped = true;
                sp[s].saved = true;
            }
            CHECK(glm53_graph_encode_kda_packed_spans(&pb, sp, n_members, total_r, m, lk_full, kda_il));
            CHECK(ds4_gpu_tensor_copy(tp_part[rank], 0, pb.tp_bounce_out, 0,
                                      (uint64_t)total_r * DS4_N_EMBD * sizeof(float)));
            CHECK(ds4_gpu_end_commands());
            for (uint32_t s = 0; s < n_members; s++) ps[s]->glm_graph.dflash_verify = 0;
        }
        CHECK(unsetenv("DS4_GLM_ABLATE_COMBINE") == 0);
        {
            const uint64_t n = (uint64_t)total_r * DS4_N_EMBD;
            float *p0 = malloc(n * sizeof(float)), *p1 = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
            CHECK(p0 && p1 && fw &&
                  ds4_gpu_tensor_read(tp_part[0], 0, p0, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(tp_part[1], 0, p1, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(ref_out, 0, fw, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                const float sum = p0[i] + p1[i];
                CHECK(isfinite(sum) && isfinite(fw[i]));
                CHECK(fabsf(sum - fw[i]) <= 2e-4f + 2e-4f * fabsf(fw[i]));
            }
            free(p0); free(p1); free(fw);
        }
        ds4_gpu_tensor_free(tp_part[0]);
        ds4_gpu_tensor_free(tp_part[1]);
        ds4_gpu_tensor_free(pb.tp_bounce_out);
        ds4_gpu_tensor_free(pb.tp_bounce_in);
        ds4_gpu_tensor_free(ref_out);
        glm_graph_free_prefill_workspace(&pb);
        for (uint32_t s = 0; s < n_members; s++) {
            ds4_gpu_tensor_free(c0[s]);
            ds4_gpu_tensor_free(r0_st[s]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.layer_kda_conv_state[kda_il]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.layer_kda_recurrent_state[kda_il]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.dflash_kda_spare_conv[kda_il]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.dflash_kda_spare_state[kda_il]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.dflash_stash[kda_il]);
            ds4_gpu_tensor_free(ps[s]->glm_graph.dflash_state_backup);
            ds4_gpu_tensor_free(rs[s]->glm_graph.layer_kda_conv_state[kda_il]);
            ds4_gpu_tensor_free(rs[s]->glm_graph.layer_kda_recurrent_state[kda_il]);
            free(ps[s]);
            free(rs[s]);
        }
    }

    {
        const uint32_t dsa_il = IL;
        const uint32_t cap = 64u, total_r = 48u;
        const uint32_t idim = DS4_N_INDEXER_HEAD_DIM;
        const uint64_t kv_bytes = (uint64_t)cap * DS4_N_KV_LORA * glm_graph_compact_cache_elem_bytes();
        const uint64_t rope_bytes = ROPE_BYTES + (uint64_t)cap * DS4_N_ROT * sizeof(float);
        const uint64_t pool_cap = (cap + DS4_GLM53_INDEX_POOL_SIZE - 1u) / DS4_GLM53_INDEX_POOL_SIZE;
        const uint64_t pool_bytes = pool_cap * idim * glm_graph_compact_cache_elem_bytes();
        const uint64_t tail_bytes = (uint64_t)DS4_GLM53_INDEX_POOL_SIZE * idim * sizeof(float);
        const uint32_t sblocks = glm_graph_indexed_decode_split_blocks();
        ds4_session *ds[16];
        glm53_packed_span dsp[16];
        for (uint32_t s = 0; s < 16u; s++) {
            ds[s] = tape_session();
            ds4_glm_gpu_graph *g = &ds[s]->glm_graph;
            g->layer_start = dsa_il;
            g->layer_end = dsa_il;
            g->compact_cache_cap = cap;
            g->q_dim = q_row;
            g->heads_dim = heads_row;
            g->q_nope = DS4_N_KEY_MLA - DS4_N_ROT;
            g->kv_raw_dim = DS4_N_KV_LORA + DS4_N_ROT;
            g->layer_kv_lora_cache[dsa_il] = alloc_bytes(kv_bytes);
            g->layer_k_rope_cache[dsa_il] = alloc_bytes(rope_bytes);
            g->layer_indexer_key_cache[dsa_il] = alloc_bytes(pool_bytes);
            g->layer_indexer_tail_k[dsa_il] = alloc_bytes(2u * tail_bytes);
            g->layer_indexer_tail_gate[dsa_il] = ds4_gpu_tensor_view(g->layer_indexer_tail_k[dsa_il], tail_bytes, tail_bytes);
            g->indexer_selected = alloc_bytes((uint64_t)cap * sizeof(uint32_t));
            g->attn_partial_lora = alloc_bytes((uint64_t)sblocks * lora_row * sizeof(float));
            g->attn_partial_ms = alloc_bytes((uint64_t)sblocks * DS4_N_HEAD * 2u * sizeof(float));
            CHECK(ds4_gpu_tensor_fill_f32(g->layer_kv_lora_cache[dsa_il], 0.0f, kv_bytes / 4u));
            CHECK(ds4_gpu_tensor_fill_f32(g->layer_indexer_key_cache[dsa_il], 0.0f, pool_bytes / 4u));
            CHECK(ds4_gpu_tensor_fill_f32(g->layer_indexer_tail_k[dsa_il], 0.0f, 2u * tail_bytes / 4u));
            dsp[s] = (glm53_packed_span){.g = g, .pos0 = 4u, .span = 3u, .row0 = s * 3u};
        }
        ds4_glm_gpu_graph dpb = {
            .compact_cache_cap = cap, .q_dim = q_row, .heads_dim = heads_row,
            .q_nope = DS4_N_KEY_MLA - DS4_N_ROT, .kv_raw_dim = DS4_N_KV_LORA + DS4_N_ROT,
        };
        dpb.batch_attn_norm = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        dpb.batch_q_rank = alloc_bytes((uint64_t)total_r * DS4_N_LORA_Q * sizeof(float));
        dpb.batch_q_rank_norm = alloc_bytes((uint64_t)total_r * DS4_N_LORA_Q * sizeof(float));
        dpb.batch_kv_raw = alloc_bytes((uint64_t)total_r * dpb.kv_raw_dim * sizeof(float));
        dpb.batch_q = alloc_bytes((uint64_t)total_r * q_row * sizeof(float));
        dpb.batch_qk_low = alloc_bytes((uint64_t)total_r * lora_row * sizeof(float));
        dpb.batch_attn_lora = alloc_bytes((uint64_t)total_r * lora_row * sizeof(float));
        dpb.batch_heads = alloc_bytes((uint64_t)total_r * heads_row * sizeof(float));
        dpb.batch_attn_out = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        dpb.batch_indexer_k = alloc_bytes((uint64_t)total_r * idim * sizeof(float));
        dpb.batch_indexer_gate = alloc_bytes((uint64_t)total_r * idim * sizeof(float));
        ds4_gpu_tensor *dsa_solo = alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *dsa_tp[2] = {
            alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float)),
            alloc_bytes((uint64_t)total_r * DS4_N_EMBD * sizeof(float)),
        };
        write_random(dpb.batch_attn_norm, (uint64_t)total_r * DS4_N_EMBD, 0.3f, false);
        CHECK(ds4_gpu_begin_commands());
        CHECK(glm53_graph_encode_dsa_packed_spans(&dpb, dsp, 16u, total_r, m, ld_full, dsa_il));
        CHECK(ds4_gpu_tensor_copy(dsa_solo, 0, dpb.batch_attn_out, 0, (uint64_t)total_r * DS4_N_EMBD * sizeof(float)));
        CHECK(ds4_gpu_end_commands());

        const uint32_t saved_sw = g_tp_dense_share_world;
        uint32_t saved_sh[DS4_TP_SHARE_SLOTS];
        memcpy(saved_sh, g_tp_dense_shares, sizeof(saved_sh));
        g_tp_dense_share_world = 2u;
        g_tp_dense_shares[0] = 5u;
        g_tp_dense_shares[1] = 3u;
        CHECK(setenv("DS4_GLM_ABLATE_COMBINE", "1", 1) == 0);
        for (int rank = 0; rank < 2; rank++) {
            dpb.tp_world = 2u;
            dpb.tp_rank = (uint32_t)rank;
            uint32_t h0 = 0, nh = 0;
            glm_tp_attn_out_heads(&dpb, &h0, &nh);
            CHECK(rank == 0 ? (h0 == 0u && nh == 40u) : (h0 == 40u && nh == 24u));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t s = 0; s < 16u; s++) {
                CHECK(ds4_gpu_tensor_fill_f32(ds[s]->glm_graph.layer_kv_lora_cache[dsa_il], 0.0f, kv_bytes / 4u));
                CHECK(ds4_gpu_tensor_fill_f32(ds[s]->glm_graph.layer_indexer_key_cache[dsa_il], 0.0f, pool_bytes / 4u));
                CHECK(ds4_gpu_tensor_fill_f32(ds[s]->glm_graph.layer_indexer_tail_k[dsa_il], 0.0f, 2u * tail_bytes / 4u));
            }
            CHECK(glm53_graph_encode_dsa_packed_spans(&dpb, dsp, 16u, total_r, m, ld_full, dsa_il));
            CHECK(ds4_gpu_tensor_copy(dsa_tp[rank], 0, dpb.tp_bounce_out, 0, (uint64_t)total_r * DS4_N_EMBD * sizeof(float)));
            CHECK(ds4_gpu_end_commands());
        }
        CHECK(unsetenv("DS4_GLM_ABLATE_COMBINE") == 0);
        g_tp_dense_share_world = saved_sw;
        memcpy(g_tp_dense_shares, saved_sh, sizeof(saved_sh));
        {
            const uint64_t n = (uint64_t)total_r * DS4_N_EMBD;
            float *p0 = malloc(n * sizeof(float)), *p1 = malloc(n * sizeof(float)), *fw = malloc(n * sizeof(float));
            CHECK(p0 && p1 && fw &&
                  ds4_gpu_tensor_read(dsa_tp[0], 0, p0, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(dsa_tp[1], 0, p1, n * sizeof(float)) &&
                  ds4_gpu_tensor_read(dsa_solo, 0, fw, n * sizeof(float)));
            for (uint64_t i = 0; i < n; i++) {
                const float sum = p0[i] + p1[i];
                CHECK(isfinite(sum) && isfinite(fw[i]));
                CHECK(fabsf(sum - fw[i]) <= 2e-4f + 2e-4f * fabsf(fw[i]));
            }
            free(p0); free(p1); free(fw);
        }
        for (uint32_t s = 0; s < 16u; s++) {
            ds4_glm_gpu_graph *g = &ds[s]->glm_graph;
            ds4_gpu_tensor_free(g->layer_kv_lora_cache[dsa_il]);
            ds4_gpu_tensor_free(g->layer_k_rope_cache[dsa_il]);
            ds4_gpu_tensor_free(g->layer_indexer_key_cache[dsa_il]);
            ds4_gpu_tensor_free(g->layer_indexer_tail_gate[dsa_il]);
            ds4_gpu_tensor_free(g->layer_indexer_tail_k[dsa_il]);
            ds4_gpu_tensor_free(g->indexer_selected);
            ds4_gpu_tensor_free(g->attn_partial_lora);
            ds4_gpu_tensor_free(g->attn_partial_ms);
            free(ds[s]);
        }
        ds4_gpu_tensor *dall[] = {
            dpb.batch_attn_norm, dpb.batch_q_rank, dpb.batch_q_rank_norm, dpb.batch_kv_raw,
            dpb.batch_q, dpb.batch_qk_low, dpb.batch_attn_lora, dpb.batch_heads, dpb.batch_attn_out,
            dpb.batch_indexer_k, dpb.batch_indexer_gate, dpb.tp_bounce_out, dpb.tp_bounce_in,
            dsa_solo, dsa_tp[0], dsa_tp[1],
        };
        for (size_t i = 0; i < sizeof(dall) / sizeof(dall[0]); i++) ds4_gpu_tensor_free(dall[i]);
    }

    {
        const uint32_t kda_il = 0u;
        const uint32_t worker_nh = 24u, worker_h0 = 40u;
        const uint64_t w_proj = (uint64_t)worker_nh * DS4_N_KDA_HEAD_DIM;
        const uint64_t conv_b = 3ull * (DS4_N_KDA_CONV - 1u) * w_proj * sizeof(float);
        const uint64_t rec_b = w_proj * DS4_N_KDA_HEAD_DIM * sizeof(float);
        const uint32_t hc_dim = DS4_N_HC * DS4_N_EMBD;
        const uint32_t hc_mix = DS4_N_HC * (DS4_N_HC + 2u);

        uint64_t at = 0;
        ds4_tensor t_hfn = plan(&at, DS4_TENSOR_BF16, hc_dim, hc_mix);
        ds4_tensor t_hsc = plan(&at, DS4_TENSOR_F32, 3u, 1u);
        ds4_tensor t_hbs = plan(&at, DS4_TENSOR_F32, hc_mix, 1u);
        ds4_tensor t_anm = plan(&at, DS4_TENSOR_F32, DS4_N_EMBD, 1u);
        ds4_tensor t_fnm = plan(&at, DS4_TENSOR_F32, DS4_N_EMBD, 1u);
        ds4_tensor t_fg = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, 64u);
        ds4_tensor t_fu = plan(&at, DS4_TENSOR_Q8_0, DS4_N_EMBD, 64u);
        ds4_tensor t_fd = plan(&at, DS4_TENSOR_Q8_0, 64u, DS4_N_EMBD);
        uint8_t *w_map = NULL;
        CHECK(posix_memalign((void **)&w_map, 16384, m->size + at) == 0);
        memcpy(w_map, m->map, m->size);
        t_hfn.abs_offset += m->size;
        t_hsc.abs_offset += m->size;
        t_hbs.abs_offset += m->size;
        t_anm.abs_offset += m->size;
        t_fnm.abs_offset += m->size;
        t_fg.abs_offset += m->size;
        t_fu.abs_offset += m->size;
        t_fd.abs_offset += m->size;
        fill_float(w_map, &t_hfn, 0.0f, 0.02f);
        fill_float(w_map, &t_hsc, 0.1f, 0.02f);
        fill_float(w_map, &t_hbs, 0.0f, 0.05f);
        fill_float(w_map, &t_anm, 1.0f, 0.1f);
        fill_float(w_map, &t_fnm, 1.0f, 0.1f);
        fill_quant(w_map, &t_fg);
        fill_quant(w_map, &t_fu);
        fill_quant(w_map, &t_fd);
        CHECK(ds4_gpu_set_model_map(w_map, m->size + at));

        ds4_engine *eng = calloc(1, sizeof(*eng));
        CHECK(eng != NULL);
        eng->backend = DS4_BACKEND_METAL;
        eng->tp.active = true;
        eng->tp.rank = 1;
        eng->model = (ds4_model){.map = w_map, .size = m->size + at};
        eng->weights.token_embd = (ds4_tensor *)bhead;
        eng->weights.layer[kda_il] = *lk_full;
        eng->weights.layer[kda_il].hc_attn_fn = &t_hfn;
        eng->weights.layer[kda_il].hc_attn_scale = &t_hsc;
        eng->weights.layer[kda_il].hc_attn_base = &t_hbs;
        eng->weights.layer[kda_il].attn_norm = &t_anm;
        eng->weights.layer[kda_il].hc_ffn_fn = &t_hfn;
        eng->weights.layer[kda_il].hc_ffn_scale = &t_hsc;
        eng->weights.layer[kda_il].hc_ffn_base = &t_hbs;
        eng->weights.layer[kda_il].ffn_norm = &t_fnm;
        eng->weights.layer[kda_il].ffn_gate = &t_fg;
        eng->weights.layer[kda_il].ffn_up = &t_fu;
        eng->weights.layer[kda_il].ffn_down = &t_fd;

        ds4_glm_gpu_graph ws = {.glm53 = true, .owns_prefill_workspace = true, .batch_cap = 48u};
        CHECK(glm53_graph_prefill_workspace_ensure(&ws, 48u));
        ws.prefill_tokens = alloc_bytes(48ull * sizeof(int32_t));
        ws.batch_cur = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_next = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_after_attn = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_attn_norm = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_attn_out = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_ffn_norm = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_ffn_gate = alloc_bytes(48ull * 64ull * sizeof(float));
        ws.batch_ffn_up = alloc_bytes(48ull * 64ull * sizeof(float));
        ws.batch_ffn_mid = alloc_bytes(48ull * 64ull * sizeof(float));
        ws.batch_ffn_out = alloc_bytes(48ull * DS4_N_EMBD * sizeof(float));
        ws.batch_qk_low = alloc_bytes(16ull);
        ws.batch_attn_lora = alloc_bytes(16ull);

        ds4_session *ws_sess[2], *ref_sess[2];
        ds4_gpu_tensor *c_init[2], *r_init[2];
        for (int s = 0; s < 2; s++) {
            c_init[s] = alloc_bytes(conv_b);
            r_init[s] = alloc_bytes(rec_b);
            write_random(c_init[s], conv_b / 4u, 0.3f, false);
            write_random(r_init[s], rec_b / 4u, 0.04f, false);
            ws_sess[s] = tape_session();
            ref_sess[s] = tape_session();
            for (int w = 0; w < 2; w++) {
                ds4_session *ss = w == 0 ? ws_sess[s] : ref_sess[s];
                ss->engine = eng;
                ss->glm_graph_ready = true;
                ss->checkpoint_valid = true;
                ss->ctx_size = 2048;
                ds4_glm_gpu_graph *g = &ss->glm_graph;
                glm_graph_borrow_prefill_workspace(g, &ws);
                g->prefill_tokens = ws.prefill_tokens;
                g->glm53 = true;
                g->has_token_embd = true;
                g->has_output_head = true;
                g->ctx_size = 2048u;
                g->ctx_cap = 2048u;
                g->compact_cache_cap = 2048u;
                g->batch_cap = 48u;
                g->layer_start = kda_il;
                g->layer_end = kda_il;
                g->tp_world = 2u;
                g->tp_rank = 1u;
                g->kda_h0 = worker_h0;
                g->kda_nh = worker_nh;
                g->dense_hidden_max = 64u;
                g->layer_kda_conv_state[kda_il] = alloc_bytes(conv_b);
                g->layer_kda_recurrent_state[kda_il] = alloc_bytes(rec_b);
                g->dflash_kda_spare_conv[kda_il] = alloc_bytes(conv_b);
                g->dflash_kda_spare_state[kda_il] = alloc_bytes(rec_b);
                g->dflash_stash[kda_il] = alloc_bytes(glm_dflash_stash_bytes(kda_il, 4u));
                g->dflash_state_backup = alloc_bytes(glm53_graph_spec_state_bytes(g));
            }
        }

        ws_sess[0]->checkpoint.len = 10;
        ws_sess[1]->checkpoint.len = 20;
        ds4_decode_item bad_noncontig[3] = {
            {.session = ws_sess[0], .token = 1},
            {.session = ws_sess[1], .token = 2},
            {.session = ws_sess[0], .token = 3},
        };
        CHECK(!glm53_tp_worker_packed_spans_parse(bad_noncontig, 3, eng, NULL, NULL, NULL));

        ds4_decode_item contig[7] = {
            {.session = ws_sess[0], .token = 2},
            {.session = ws_sess[0], .token = 3},
            {.session = ws_sess[0], .token = 4},
            {.session = ws_sess[0], .token = 5},
            {.session = ws_sess[1], .token = 7},
            {.session = ws_sess[1], .token = 8},
            {.session = ws_sess[1], .token = 9},
        };
        CHECK(glm53_family_batch_supported(contig, 7, eng));
        eng->tp.rank = 0;
        CHECK(!glm53_tp_worker_packed_spans_parse(contig, 7, eng, NULL, NULL, NULL));
        eng->tp.rank = 1;

        const bool saved_dense = g_glm53_tp_split_dense;
        g_glm53_tp_split_dense = false;
        CHECK(setenv("DS4_GLM_ABLATE_COMBINE", "1", 1) == 0);
        for (int swap_mode = 0; swap_mode < 2; swap_mode++) {
            ws_sess[0]->glm_graph.dflash_swap = swap_mode ? GLM_DFLASH_SWAP_UNDECIDED : GLM_DFLASH_SWAP_DECLINED;
            ws_sess[1]->glm_graph.dflash_swap = swap_mode ? GLM_DFLASH_SWAP_UNDECIDED : GLM_DFLASH_SWAP_DECLINED;
            ref_sess[0]->glm_graph.dflash_swap = GLM_DFLASH_SWAP_DECLINED;
            ref_sess[1]->glm_graph.dflash_swap = GLM_DFLASH_SWAP_DECLINED;

            ws_sess[0]->checkpoint.len = 10;
            ws_sess[1]->checkpoint.len = 20;
            ref_sess[0]->checkpoint.len = 10;
            ref_sess[1]->checkpoint.len = 20;
            CHECK(ds4_gpu_begin_commands());
            for (int s = 0; s < 2; s++) {
                CHECK(ds4_gpu_tensor_copy(ws_sess[s]->glm_graph.layer_kda_conv_state[kda_il], 0, c_init[s], 0, conv_b));
                CHECK(ds4_gpu_tensor_copy(ws_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, r_init[s], 0, rec_b));
                CHECK(ds4_gpu_tensor_copy(ref_sess[s]->glm_graph.layer_kda_conv_state[kda_il], 0, c_init[s], 0, conv_b));
                CHECK(ds4_gpu_tensor_copy(ref_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, r_init[s], 0, rec_b));
            }
            ds4_batch_paths paths = {0};
            CHECK(glm_family_batch_encode(contig, 7, eng, NULL, NULL, 0, &paths));
            CHECK(ds4_gpu_end_commands());
            CHECK(ws_sess[0]->glm_graph.dflash_swap == (swap_mode ? GLM_DFLASH_SWAP_ARMED : GLM_DFLASH_SWAP_DECLINED));
            CHECK(ws_sess[1]->glm_graph.dflash_swap == (swap_mode ? GLM_DFLASH_SWAP_ARMED : GLM_DFLASH_SWAP_DECLINED));
            CHECK(paths.native_rows && paths.decode_logits == DS4_BATCH_LOGITS_MISSING);
            CHECK(glm_family_batch_read_logits(contig, 7, eng, NULL, &paths));

            ws_sess[0]->checkpoint.len = 14;
            ws_sess[1]->checkpoint.len = 23;
            CHECK(glm_family_rewind_state(ws_sess[0], 12));
            ws_sess[0]->checkpoint.len = 12;

            ds4_decode_item ref_items[5] = {
                {.session = ref_sess[0], .token = 2},
                {.session = ref_sess[0], .token = 3},
                {.session = ref_sess[1], .token = 7},
                {.session = ref_sess[1], .token = 8},
                {.session = ref_sess[1], .token = 9},
            };
            ds4_batch_paths ref_paths = {0};
            CHECK(ds4_gpu_begin_commands());
            CHECK(glm_family_batch_encode(ref_items, 5, eng, NULL, NULL, 0, &ref_paths));
            CHECK(ds4_gpu_end_commands());

            for (int s = 0; s < 2; s++) {
                float *cg = malloc(conv_b), *cw = malloc(conv_b);
                float *rg = malloc(rec_b), *rw = malloc(rec_b);
                CHECK(cg && cw && rg && rw &&
                      ds4_gpu_tensor_read(ws_sess[s]->glm_graph.layer_kda_conv_state[kda_il], 0, cg, conv_b) &&
                      ds4_gpu_tensor_read(ref_sess[s]->glm_graph.layer_kda_conv_state[kda_il], 0, cw, conv_b) &&
                      ds4_gpu_tensor_read(ws_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, rg, rec_b) &&
                      ds4_gpu_tensor_read(ref_sess[s]->glm_graph.layer_kda_recurrent_state[kda_il], 0, rw, rec_b));
                for (uint64_t i = 0; i < conv_b / 4u; i++) CHECK(fabsf(cg[i] - cw[i]) <= 1e-4f + 1e-4f * fabsf(cw[i]));
                for (uint64_t i = 0; i < rec_b / 4u; i++) CHECK(fabsf(rg[i] - rw[i]) <= 1e-4f + 1e-4f * fabsf(rw[i]));
                free(cg); free(cw); free(rg); free(rw);
            }
        }
        CHECK(unsetenv("DS4_GLM_ABLATE_COMBINE") == 0);
        g_glm53_tp_split_dense = saved_dense;

        for (int s = 0; s < 2; s++) {
            ds4_gpu_tensor_free(c_init[s]);
            ds4_gpu_tensor_free(r_init[s]);
            for (int w = 0; w < 2; w++) {
                ds4_glm_gpu_graph *g = &(w == 0 ? ws_sess[s] : ref_sess[s])->glm_graph;
                glm53_tp_wide_clear(g);
                ds4_gpu_tensor_free(g->tp_bounce_out);
                ds4_gpu_tensor_free(g->tp_bounce_in);
                ds4_gpu_tensor_free(g->layer_kda_conv_state[kda_il]);
                ds4_gpu_tensor_free(g->layer_kda_recurrent_state[kda_il]);
                ds4_gpu_tensor_free(g->dflash_kda_spare_conv[kda_il]);
                ds4_gpu_tensor_free(g->dflash_kda_spare_state[kda_il]);
                ds4_gpu_tensor_free(g->dflash_stash[kda_il]);
                ds4_gpu_tensor_free(g->dflash_state_backup);
            }
            free(ws_sess[s]);
            free(ref_sess[s]);
        }
        ds4_gpu_tensor_free(ws.prefill_tokens);
        glm_graph_free_prefill_workspace(&ws);
        free(eng);
        free(w_map);
        CHECK(ds4_gpu_set_model_map(m->map, m->size));
    }
    printf("GLM-5.3 48-row packed spec_wide, fused mHC 17..48 chunking, shared workspace owner routing, and 2-Mac TP "
           "proportional KDA + worker contiguous-span rewind parity: PASS\n");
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
    ds4_tensor kda_out_w = plan(&at, DS4_TENSOR_Q8_0, kda_dim, DS4_N_EMBD);
    ds4_tensor dsa_out_w = plan(&at, DS4_TENSOR_Q8_0, heads_row, DS4_N_EMBD);
    ds4_tensor q4k_kslice_w = plan(&at, DS4_TENSOR_Q4_K, 1024u, DS4_N_EMBD);
    ds4_tensor q_b = plan(&at, DS4_TENSOR_Q8_0, DS4_N_LORA_Q, q_row);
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
    fill_quant(map, &kda_out_w);
    fill_quant(map, &dsa_out_w);
    fill_quant(map, &q4k_kslice_w);
    fill_quant(map, &q_b);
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
    check_tp_batch_parity(&m, &lk, &li, &qnorm, &kvnorm, &kda_out_w, &dsa_out_w, &q4k_kslice_w);
    const ds4_layer_weights lk_full = {
        .kda_q = &kda_q, .kda_k = &kda_k, .kda_v = &kda_v, .kda_f_a = &bfa, .kda_g_a = &bga,
        .kda_beta = &bbeta, .kda_f_b = &bfb, .kda_g_b = &bgb, .kda_output = &kda_out_w,
        .kda_q_conv = &qconv, .kda_k_conv = &kconv, .kda_v_conv = &vconv,
        .kda_a_log = &alog, .kda_dt_bias = &dtb, .kda_o_norm = &onorm,
    };
    const ds4_layer_weights ld_full = {
        .attn_q_a = &q_a, .attn_kv_a_mqa = &kv_a, .attn_q_a_norm = &qnorm, .attn_kv_a_norm = &kvnorm,
        .attn_q_b = &q_b, .attn_k_b = &kb8, .attn_v_b = &vb8, .attn_output = &dsa_out_w,
        .indexer_attn_q_b = &iq, .indexer_proj = &iw, .indexer_attn_k = &ik,
        .indexer_compressor_gate = &ig, .indexer_k_norm = &inw, .indexer_k_norm_b = &inb,
        .indexer_compressor_ape = &ape,
    };
    check_spec_batch_and_sampled_parity(&m, &lk_full, &ld_full);
    check_phase2_bw_switches_and_rollbacks(&s, &m, &q8, &q4, &lk_full, &ld_full, &bhead);
    check_packed_48_and_tp_worker_spec_wide(&m, &lk_full, &ld_full, &bhead);
    printf("ok: GLM-5.3's session batch keeps each session's one-row bits at 1 to 16 sessions in its attention "
           "(qk_low, core, heads), q/kv norm store, pooled keys and selection at any position, and KDA recurrence, "
           "each stage as rows or on its tape as its switch says; KDA q/k/v and DSA q_a/kv_a in one rows dispatch "
           "equal decode's one-row call at 1 to 16 rows%s\n",
           ds4_gpu_matmul_q8_0_rows_read_weights_once(2) ?
               ", and so do the matvecs that read the weights once at 2 to 8" : "");
    return 0;
}
