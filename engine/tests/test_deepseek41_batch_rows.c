#include "../ds4_unity.c"

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); \
} } while (0)

enum { RMAX = 8, CTX = 32768, POS0 = 20001, POS_STEP = 997, HC_N = 4 * 5120, Q_N = 64 * 512, WINDOW_N = 128 * 512 };

static uint32_t seed = 7919;
static float random_value(void) {
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

static ds4_tensor plan(uint64_t *at, uint32_t type, uint64_t in, uint64_t out) {
    const uint64_t bytes = in * out * (type == DS4_TENSOR_F16 ? 2u : 4u);
    const ds4_tensor t = {.ndim = 2, .dim = {in, out}, .type = type, .abs_offset = *at,
                          .elements = in * out, .bytes = bytes};
    *at = (*at + bytes + 4095u) & ~(uint64_t)4095u;
    return t;
}

static void fill(uint8_t *map, const ds4_tensor *t, float base, float scale) {
    if (t->type == DS4_TENSOR_F16) {
        _Float16 *w = (_Float16 *)(map + t->abs_offset);
        for (uint64_t i = 0; i < t->elements; i++) w[i] = (_Float16)(base + random_value() * scale);
        return;
    }
    float *w = (float *)(map + t->abs_offset);
    for (uint64_t i = 0; i < t->elements; i++) w[i] = base + random_value() * scale;
}

static void fill_e4m3(uint8_t *map, const ds4_tensor *t) {
    _Float16 *w = (_Float16 *)(map + t->abs_offset);
    const uint64_t cols = t->dim[0], rows = t->dim[1];
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c = 0; c < cols; c++) {
            const int k = -8 + (int)(((r / 32u) * 7u + (c / 32u) * 3u) % 4u);
            seed = seed * 1664525u + 1013904223u;
            const int e = 2 + (int)((seed >> 8) % 8u), mant = (int)((seed >> 16) & 7u);
            const float v = ldexpf(1.0f + (float)mant / 8.0f, e - 7 + k);
            w[r * cols + c] = (_Float16)((seed >> 24) & 1u ? -v : v);
        }
}

static ds4_gpu_tensor *alloc_floats(uint64_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * 4u);
    CHECK(t && ds4_gpu_tensor_fill_f32(t, NAN, n));
    return t;
}

static ds4_gpu_tensor *row_of(ds4_gpu_tensor *t, uint32_t row, uint64_t width) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(t, (uint64_t)row * width * 4u, width * 4u);
    CHECK(v);
    return v;
}

static void upload_random(ds4_gpu_tensor *t, uint64_t n, float base, float scale) {
    float *h = malloc(n * 4u);
    CHECK(h);
    for (uint64_t i = 0; i < n; i++) h[i] = base + random_value() * scale;
    CHECK(ds4_gpu_tensor_write(t, 0, h, n * 4u));
    free(h);
}

static uint32_t *words_of(ds4_gpu_tensor *t, uint64_t bytes) {
    uint32_t *h = malloc(bytes);
    CHECK(h && ds4_gpu_tensor_read(t, 0, h, bytes));
    return h;
}

static void same(const char *what, uint32_t il, uint32_t rows, uint32_t row,
                 ds4_gpu_tensor *got, ds4_gpu_tensor *want, uint64_t bytes) {
    uint32_t *g = words_of(got, bytes), *w = words_of(want, bytes);
    for (uint64_t i = 0; i < bytes / 4u; i++) {
        if (g[i] == w[i]) continue;
        fprintf(stderr, "FAIL %s, layer %u, %u sessions batched, row %u, word %llu: got 0x%08x want 0x%08x\n",
                what, il, rows, row, (unsigned long long)i, g[i], w[i]);
        exit(1);
    }
    free(g); free(w);
}

static void check_embed_rows(const ds4_model *m, const ds4_tensor *embd) {
    const uint32_t vocab = (uint32_t)embd->dim[1], embd_n = (uint32_t)embd->dim[0];
    ds4_gpu_tensor *alone = alloc_floats((uint64_t)RMAX * HC_N), *batched = alloc_floats((uint64_t)RMAX * HC_N);
    ds4_gpu_tensor *tokens = ds4_gpu_tensor_alloc(RMAX * sizeof(int32_t));
    CHECK(tokens);
    for (uint32_t rows = 1; rows <= RMAX; rows++) {
        int32_t tok[RMAX];
        for (uint32_t r = 0; r < rows; r++) tok[r] = (int32_t)((r * 37u + rows * 11u) % vocab);
        CHECK(ds4_gpu_tensor_write(tokens, 0, tok, rows * sizeof(int32_t)));
        CHECK(ds4_gpu_tensor_fill_f32(alone, NAN, (uint64_t)RMAX * HC_N) &&
              ds4_gpu_tensor_fill_f32(batched, NAN, (uint64_t)RMAX * HC_N));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *ov = row_of(alone, r, HC_N);
            CHECK(ds4_gpu_embed_token_hc_tensor(ov, m->map, m->size, embd->abs_offset, vocab, (uint32_t)tok[r],
                                                embd_n, 4));
            ds4_gpu_tensor_free(ov);
        }
        CHECK(ds4_gpu_embed_tokens_hc_tensor(batched, tokens, m->map, m->size, embd->abs_offset, vocab, rows,
                                             embd_n, 4));
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < RMAX; r++) {
            ds4_gpu_tensor *got = row_of(batched, r, HC_N), *want = row_of(alone, r, HC_N);
            same("token embedding", 0, rows, r, got, want, HC_N * 4u);
            ds4_gpu_tensor_free(got);
            ds4_gpu_tensor_free(want);
        }
    }
    fprintf(stderr, "V4.1 session batch rows: the tokens' embedding in one dispatch equals one row at a time, "
                    "1-%u rows\n", RMAX);
    ds4_gpu_tensor_free(alone);
    ds4_gpu_tensor_free(batched);
    ds4_gpu_tensor_free(tokens);
}

static void check_rows_matvec(const char *what, const ds4_model *m, uint64_t offset, uint32_t il,
                              uint32_t in, uint32_t out) {
    ds4_gpu_tensor *x = alloc_floats((uint64_t)RMAX * in);
    ds4_gpu_tensor *alone = alloc_floats((uint64_t)RMAX * out), *batched = alloc_floats((uint64_t)RMAX * out);
    for (uint32_t rows = 1; rows <= RMAX; rows++) {
        upload_random(x, (uint64_t)rows * in, 0.0f, 1.0f);
        CHECK(ds4_gpu_tensor_fill_f32(alone, NAN, (uint64_t)RMAX * out) &&
              ds4_gpu_tensor_fill_f32(batched, NAN, (uint64_t)RMAX * out));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in), *ov = row_of(alone, r, out);
            CHECK(ds4_gpu_matmul_narrow_tensor(ov, m->map, offset, in, out, xv));
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        CHECK(ds4_gpu_matmul_narrow_rows_tensor(batched, m->map, offset, in, out, x, rows));
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < RMAX; r++) {
            ds4_gpu_tensor *got = row_of(batched, r, out), *want = row_of(alone, r, out);
            same(what, il, rows, r, got, want, (uint64_t)out * 4u);
            ds4_gpu_tensor_free(got);
            ds4_gpu_tensor_free(want);
        }
    }
    fprintf(stderr, "V4.1 session batch rows: %s (%u -> %u) equal one row at a time, 1-%u rows\n",
            what, in, out, RMAX);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(alone);
    ds4_gpu_tensor_free(batched);
}

typedef struct {
    ds4_gpu_tensor *residual, *engram_in, *ffn_split, *pre, *engram_kv, *mix, *x, *norm, *attn_split;
} engram_arm;

static engram_arm engram_arm_alloc(void) {
    return (engram_arm){alloc_floats(RMAX * HC_N), alloc_floats(RMAX * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM),
                        alloc_floats(RMAX * 24), alloc_floats(RMAX * 4), alloc_floats(RMAX * 5u * 5120),
                        alloc_floats(RMAX * 24), alloc_floats(RMAX * 5120), alloc_floats(RMAX * 5120),
                        alloc_floats(RMAX * 24)};
}

static void engram_row_graph(ds41_gpu_graph *r, const engram_arm *a, uint32_t row, ds4_gpu_tensor *const *qn,
                             ds4_gpu_tensor *const *kn) {
    memset(r, 0, sizeof(*r));
    r->pos = POS0 + row * POS_STEP;
    r->layer_end = DS4_N_LAYER - 1u;
    r->tp_world = 1;
    r->tp_heads = DS4_N_HEAD;
    r->residual = row_of(a->residual, row, HC_N);
    r->engram_rows = row_of(a->engram_in, row, DS4_ENGRAM_COLS * DS4_ENGRAM_DIM);
    r->engram_in = r->engram_rows;
    r->ffn_split = row_of(a->ffn_split, row, 24);
    r->pre_in = r->ffn_split;
    r->pre = row_of(a->pre, row, 4);
    r->engram_kv = row_of(a->engram_kv, row, 5u * 5120);
    r->mix = row_of(a->mix, row, 24);
    r->x = row_of(a->x, row, 5120);
    r->norm = row_of(a->norm, row, 5120);
    r->attn_split = row_of(a->attn_split, row, 24);
    CHECK(ds4_gpu_begin_commands());
    for (int t = 0; t < 2; t++) {
        r->engram_q_norm[t] = alloc_floats(HC_N);
        r->engram_k_norm[t] = alloc_floats(HC_N);
        CHECK(ds4_gpu_tensor_copy(r->engram_q_norm[t], 0, qn[t], 0, HC_N * 4u) &&
              ds4_gpu_tensor_copy(r->engram_k_norm[t], 0, kn[t], 0, HC_N * 4u));
    }
    CHECK(ds4_gpu_end_commands());
}

static void engram_row_free(ds41_gpu_graph *r) {
    ds4_gpu_tensor *v[] = {r->residual, r->engram_rows, r->ffn_split, r->pre, r->engram_kv, r->mix, r->x,
                           r->norm, r->attn_split, r->engram_q_norm[0], r->engram_q_norm[1],
                           r->engram_k_norm[0], r->engram_k_norm[1]};
    for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
}

static void check_engram(const ds4_model *m, const ds4_layer_weights *l, ds4_gpu_tensor *const *qn,
                         ds4_gpu_tensor *const *kn, uint32_t rows, uint32_t il) {
    engram_arm a = engram_arm_alloc(), b = engram_arm_alloc();
    upload_random(a.residual, rows * HC_N, 0.0f, 0.5f);
    upload_random(a.engram_in, rows * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM, 0.0f, 2.0f);
    upload_random(a.ffn_split, rows * 24, 0.3f, 0.2f);
    const uint64_t in_bytes[] = {rows * HC_N * 4u, rows * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * 4u, rows * 24u * 4u};
    ds4_gpu_tensor *from[] = {a.residual, a.engram_in, a.ffn_split}, *to[] = {b.residual, b.engram_in, b.ffn_split};
    CHECK(ds4_gpu_begin_commands());
    for (int k = 0; k < 3; k++) CHECK(ds4_gpu_tensor_copy(to[k], 0, from[k], 0, in_bytes[k]));
    CHECK(ds4_gpu_end_commands());
    ds41_gpu_graph alone[RMAX], batched[RMAX];
    for (uint32_t r = 0; r < rows; r++) {
        engram_row_graph(&alone[r], &a, r, qn, kn);
        engram_row_graph(&batched[r], &b, r, qn, kn);
    }
    ds41_prefill_row rb = {.residual = b.residual, .engram_rows = b.engram_in, .engram_kv = b.engram_kv,
                           .ffn_split = b.ffn_split, .pre = b.pre, .mix = b.mix, .x = b.x, .norm = b.norm,
                           .attn_split = b.attn_split};
    ds4_gpu_tensor *engram_row_in[RMAX];
    for (uint32_t r = 0; r < rows; r++) engram_row_in[r] = batched[r].engram_rows;
    CHECK(ds41_batch_rows() && !ds41_engram_q8_enabled() && ds41_fuse(&batched[0], "seam") &&
          ds4_gpu_narrow_has(m->map, l->engram_kv->abs_offset));
    CHECK(ds4_gpu_begin_commands());
    for (uint32_t r = 0; r < rows; r++) CHECK(ds41_graph_before_attention(&alone[r], m, l, il));
    CHECK(ds41_before_attention_rows(batched, &rb, b.engram_in, engram_row_in, m, l, il, rows));
    CHECK(ds4_gpu_end_commands());
    for (uint32_t r = 0; r < rows; r++)
        same("Engram projection", il, rows, r, batched[r].engram_kv, alone[r].engram_kv, 5u * 5120 * 4u);
    for (uint32_t r = 0; r < rows; r++) {
        same("Engram residual", il, rows, r, batched[r].residual, alone[r].residual, HC_N * 4u);
        same("seam mix", il, rows, r, batched[r].mix, alone[r].mix, 24u * 4u);
        same("seam x", il, rows, r, batched[r].x, alone[r].x, 5120u * 4u);
        same("seam norm", il, rows, r, batched[r].norm, alone[r].norm, 5120u * 4u);
        same("seam split", il, rows, r, batched[r].attn_split, alone[r].attn_split, 24u * 4u);
        engram_row_free(&alone[r]);
        engram_row_free(&batched[r]);
    }
    ds4_gpu_tensor *all[] = {a.residual, a.engram_in, a.ffn_split, a.pre, a.engram_kv, a.mix, a.x, a.norm,
                             a.attn_split, b.residual, b.engram_in, b.ffn_split, b.pre, b.engram_kv, b.mix, b.x,
                             b.norm, b.attn_split};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
}

static const uint32_t g_owners[2] = {0, 3};
static const uint32_t g_attn_ils[] = {0, 2, 3, 20, 21, 24};
enum { N_ATTN = sizeof(g_attn_ils) / sizeof(g_attn_ils[0]) };

typedef struct {
    ds4_gpu_tensor *norm, *qr, *index_q, *index_weights, *pool_kv, *pool_score, *latent, *q, *kv, *heads;
    ds4_gpu_tensor *index_k[RMAX], *selected_comp[RMAX], *index_scores[RMAX], *selected_kv[RMAX];
    ds4_gpu_tensor *block_scores[RMAX], *block_selected[RMAX], *block_mask[RMAX];
    ds4_gpu_tensor *previous_kv[RMAX], *previous_score[RMAX], *compressed[RMAX][2], *index_cache[RMAX][2];
    ds4_gpu_tensor *window[RMAX][N_ATTN];
} select_arm;

typedef struct {
    ds4_gpu_tensor *keys, *latents;
} published_rows;

static uint64_t cache_bytes(bool keys) {
    return ((uint64_t)CTX * (keys ? ds41_key_row_bytes() : ds41_comp_row_bytes()) + 3u) & ~(uint64_t)3u;
}

static void select_arm_alloc(select_arm *a) {
    a->norm = alloc_floats(RMAX * 5120);
    a->qr = alloc_floats(RMAX * DS4_N_LORA_Q);
    a->index_q = alloc_floats(RMAX * 4096);
    a->index_weights = alloc_floats(RMAX * 32);
    a->pool_kv = alloc_floats(RMAX * 512);
    a->pool_score = alloc_floats(RMAX * 512);
    a->latent = alloc_floats(RMAX * 512);
    a->q = alloc_floats((uint64_t)RMAX * Q_N);
    a->kv = alloc_floats(RMAX * 512);
    a->heads = alloc_floats((uint64_t)RMAX * Q_N);
    for (uint32_t r = 0; r < RMAX; r++) {
        a->index_k[r] = alloc_floats(128);
        a->selected_comp[r] = alloc_floats(DS4_N_INDEXER_TOP_K);
        a->index_scores[r] = alloc_floats((uint64_t)DS41_INDEX_BATCH * CTX);
        a->selected_kv[r] = alloc_floats((uint64_t)DS4_N_INDEXER_TOP_K * 512);
        a->block_scores[r] = alloc_floats((uint64_t)DS41_INDEX_BATCH * ((CTX + 7u) / 8u));
        a->block_selected[r] = alloc_floats((uint64_t)DS41_INDEX_BATCH * 2048u);
        a->block_mask[r] = alloc_floats((CTX + 7u) / 8u);
        a->previous_kv[r] = alloc_floats(512);
        a->previous_score[r] = alloc_floats(512);
        for (int o = 0; o < 2; o++) {
            a->compressed[r][o] = alloc_floats(cache_bytes(false) / 4u);
            a->index_cache[r][o] = alloc_floats(cache_bytes(true) / 4u);
        }
        for (int w = 0; w < N_ATTN; w++) a->window[r][w] = alloc_floats(WINDOW_N);
    }
}

static uint32_t g_first_token_rows;
static bool g_long_rows;

static uint32_t select_pos(uint32_t row) {
    if (g_first_token_rows & (1u << row)) return 0u;
    if (g_long_rows) return POS0 + row * POS_STEP;
    return row == 0 ? 100u : row == 1 ? 900u : row == 3 ? 500u : row == 5 ? 499u : POS0 + row * POS_STEP;
}

static void select_row_graph(ds41_gpu_graph *g, select_arm *a, uint32_t row) {
    memset(g, 0, sizeof(*g));
    g->pos = select_pos(row);
    g->ctx = CTX;
    g->layer_end = DS4_N_LAYER - 1u;
    g->tp_world = 1;
    g->tp_heads = DS4_N_HEAD;
    g->norm = row_of(a->norm, row, 5120);
    g->qr = row_of(a->qr, row, DS4_N_LORA_Q);
    g->index_q = row_of(a->index_q, row, 4096);
    g->index_weights = row_of(a->index_weights, row, 32);
    g->pool_kv = row_of(a->pool_kv, row, 512);
    g->pool_score = row_of(a->pool_score, row, 512);
    g->latent = row_of(a->latent, row, 512);
    g->q = row_of(a->q, row, Q_N);
    g->kv = row_of(a->kv, row, 512);
    g->heads = row_of(a->heads, row, Q_N);
    g->index_k = a->index_k[row];
    g->selected_comp = a->selected_comp[row];
    g->index_scores = a->index_scores[row];
    g->selected_kv = a->selected_kv[row];
    g->block_scores = a->block_scores[row];
    g->block_selected = a->block_selected[row];
    g->block_mask = a->block_mask[row];
    g->previous_kv[0] = a->previous_kv[row];
    g->previous_score[0] = a->previous_score[row];
    for (int o = 0; o < 2; o++) {
        g->compressed[g_owners[o]] = a->compressed[row][o];
        g->index_cache[g_owners[o]] = a->index_cache[row][o];
    }
    for (int w = 0; w < N_ATTN; w++) g->window[g_attn_ils[w]] = a->window[row][w];
}

static void select_row_free(ds41_gpu_graph *g) {
    ds4_gpu_tensor *v[] = {g->norm, g->qr, g->index_q, g->index_weights, g->pool_kv, g->pool_score, g->latent,
                           g->q, g->kv, g->heads};
    for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
}

static void select_reset(select_arm *a, select_arm *b, uint32_t rows, const published_rows *p) {
    const uint64_t per_row[] = {(uint64_t)DS41_INDEX_BATCH * CTX, (uint64_t)DS41_INDEX_BATCH * ((CTX + 7u) / 8u),
                                (uint64_t)DS41_INDEX_BATCH * 2048u, DS4_N_INDEXER_TOP_K, 128,
                                (uint64_t)DS4_N_INDEXER_TOP_K * 512};
    select_arm *arms[] = {a, b};
    for (int s = 0; s < 2; s++) {
        select_arm *x = arms[s];
        ds4_gpu_tensor *rows_out[] = {x->index_q, x->index_weights, x->pool_kv, x->pool_score, x->latent, x->q,
                                      x->kv, x->heads};
        const uint64_t widths[] = {4096, 32, 512, 512, 512, Q_N, 512, Q_N};
        for (int k = 0; k < 8; k++) CHECK(ds4_gpu_tensor_fill_f32(rows_out[k], NAN, RMAX * widths[k]));
        for (uint32_t r = 0; r < RMAX; r++) {
            ds4_gpu_tensor *scratch[] = {x->index_scores[r], x->block_scores[r], x->block_selected[r],
                                         x->selected_comp[r], x->index_k[r], x->selected_kv[r]};
            for (int k = 0; k < 6; k++) CHECK(ds4_gpu_tensor_fill_f32(scratch[k], NAN, per_row[k]));
            CHECK(ds4_gpu_tensor_fill_f32(x->block_mask[r], 0.0f, (CTX + 7u) / 8u));
        }
    }
    upload_random(a->norm, rows * 5120, 0.0f, 1.0f);
    upload_random(a->qr, rows * DS4_N_LORA_Q, 0.0f, 1.0f);
    for (uint32_t r = 0; r < rows; r++)
        for (int w = 0; w < N_ATTN; w++) upload_random(a->window[r][w], WINDOW_N, 0.0f, 1.0f);
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_tensor_copy(b->norm, 0, a->norm, 0, rows * 5120u * 4u) &&
          ds4_gpu_tensor_copy(b->qr, 0, a->qr, 0, rows * DS4_N_LORA_Q * 4u));
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t pos = select_pos(r);
        upload_random(a->previous_kv[r], 512, 0.0f, 1.0f);
        upload_random(a->previous_score[r], 512, 0.0f, 1.0f);
        for (int o = 0; o < 2; o++) {
            CHECK(ds4_gpu_tensor_fill_f32(a->compressed[r][o], NAN, cache_bytes(false) / 4u) &&
                  ds4_gpu_tensor_fill_f32(a->index_cache[r][o], NAN, cache_bytes(true) / 4u));
            const uint32_t published = g_owners[o] < 3 ? pos / 2u : pos;
            if (!published) continue;
            ds4_gpu_tensor *keys = ds4_gpu_tensor_view(p->keys, (uint64_t)r * 13u * 128u * 4u,
                                                       (uint64_t)published * 128u * 4u);
            ds4_gpu_tensor *latents = ds4_gpu_tensor_view(p->latents, (uint64_t)r * 13u * 512u * 4u,
                                                          (uint64_t)published * 512u * 4u);
            CHECK(keys && latents &&
                  ds41_store_rows(keys, 128, published, DS4_GPU_ACT_FP4_E8M0, a->index_cache[r][o], 0) &&
                  ds41_store_rows(latents, 512, published, DS4_GPU_ACT_FP4_E4M3, a->compressed[r][o], 0));
            ds4_gpu_tensor_free(keys);
            ds4_gpu_tensor_free(latents);
        }
    }
    CHECK(ds4_gpu_end_commands());
    CHECK(ds4_gpu_begin_commands());
    for (uint32_t r = 0; r < rows; r++) {
        CHECK(ds4_gpu_tensor_copy(b->previous_kv[r], 0, a->previous_kv[r], 0, 512u * 4u) &&
              ds4_gpu_tensor_copy(b->previous_score[r], 0, a->previous_score[r], 0, 512u * 4u));
        for (int o = 0; o < 2; o++)
            CHECK(ds4_gpu_tensor_copy(b->compressed[r][o], 0, a->compressed[r][o], 0, cache_bytes(false)) &&
                  ds4_gpu_tensor_copy(b->index_cache[r][o], 0, a->index_cache[r][o], 0, cache_bytes(true)));
        for (int w = 0; w < N_ATTN; w++)
            CHECK(ds4_gpu_tensor_copy(b->window[r][w], 0, a->window[r][w], 0, WINDOW_N * 4u));
    }
    CHECK(ds4_gpu_end_commands());
}

static void check_select(const ds4_model *m, const ds4_layer_weights *layers, const uint32_t *ils, int n_ils,
                         select_arm *a, select_arm *b, const published_rows *p, uint32_t rows) {
    select_reset(a, b, rows, p);
    ds41_gpu_graph alone[RMAX], batched[RMAX];
    for (uint32_t r = 0; r < rows; r++) {
        select_row_graph(&alone[r], a, r);
        select_row_graph(&batched[r], b, r);
    }
    for (int k = 0; k < n_ils; k++) {
        const uint32_t il = ils[k];
        const ds4_layer_weights *l = &layers[k];
        ds41_prefill_row rb = {.norm = b->norm, .qr = b->qr, .index_q = b->index_q,
                               .index_weights = b->index_weights, .pool_kv = b->pool_kv,
                               .pool_score = b->pool_score, .latent = b->latent};
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < rows; r++) CHECK(ds41_attention_select(&alone[r], m, l, il));
        bool ok = true;
        CHECK(ds41_select_rows(&rb, m, l, il, batched, rows, &ok) && ok);
        for (uint32_t r = 0; r < rows; r++) {
            batched[r].rows_projected = true;
            CHECK(ds41_attention_select(&batched[r], m, l, il));
            batched[r].rows_projected = false;
        }
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < rows; r++) {
            const ds41_gpu_graph *x = &batched[r], *y = &alone[r];
            same("index query", il, rows, r, x->index_q, y->index_q, 4096u * 4u);
            same("index weights", il, rows, r, x->index_weights, y->index_weights, 32u * 4u);
            same("compressor kv", il, rows, r, x->pool_kv, y->pool_kv, 512u * 4u);
            same("compressor score", il, rows, r, x->pool_score, y->pool_score, 512u * 4u);
            same("latent", il, rows, r, x->latent, y->latent, 512u * 4u);
            same("index key", il, rows, r, x->index_k, y->index_k, 128u * 4u);
            same("index scores", il, rows, r, x->index_scores, y->index_scores, (uint64_t)DS41_INDEX_BATCH * CTX * 4u);
            same("block scores", il, rows, r, x->block_scores, y->block_scores,
                 (uint64_t)DS41_INDEX_BATCH * ((CTX + 7u) / 8u) * 4u);
            same("block picks", il, rows, r, x->block_selected, y->block_selected, (uint64_t)DS41_INDEX_BATCH * 2048u * 4u);
            same("block mask", il, rows, r, x->block_mask, y->block_mask, (CTX + 7u) / 8u * 4u);
            same("selected rows", il, rows, r, x->selected_comp, y->selected_comp, DS4_N_INDEXER_TOP_K * 4u);
            same("pool kv state", il, rows, r, x->previous_kv[0], y->previous_kv[0], 512u * 4u);
            same("pool score state", il, rows, r, x->previous_score[0], y->previous_score[0], 512u * 4u);
            for (int o = 0; o < 2; o++) {
                same("compressed cache", il, rows, r, x->compressed[g_owners[o]], y->compressed[g_owners[o]],
                     cache_bytes(false));
                same("index cache", il, rows, r, x->index_cache[g_owners[o]], y->index_cache[g_owners[o]],
                     cache_bytes(true));
            }
        }
    }
    for (uint32_t r = 0; r < rows; r++) { select_row_free(&alone[r]); select_row_free(&batched[r]); }
}

static void same_caches(const ds41_gpu_graph *x, const ds41_gpu_graph *y, uint32_t il, uint32_t rows, uint32_t r) {
    same("pool kv state", il, rows, r, x->previous_kv[0], y->previous_kv[0], 512u * 4u);
    same("pool score state", il, rows, r, x->previous_score[0], y->previous_score[0], 512u * 4u);
    for (int o = 0; o < 2; o++) {
        same("compressed cache", il, rows, r, x->compressed[g_owners[o]], y->compressed[g_owners[o]],
             cache_bytes(false));
        same("index cache", il, rows, r, x->index_cache[g_owners[o]], y->index_cache[g_owners[o]],
             cache_bytes(true));
    }
}

static void check_attention(const ds4_model *m, const ds4_layer_weights *layers, select_arm *a, select_arm *b,
                            const published_rows *p, uint32_t rows) {
    select_reset(a, b, rows, p);
    ds41_gpu_graph alone[RMAX], taped[RMAX];
    for (uint32_t r = 0; r < rows; r++) {
        select_row_graph(&alone[r], a, r);
        select_row_graph(&taped[r], b, r);
    }
    uint32_t most_groups = 0;
    for (uint32_t step = 0; step < 2; step++) {
        for (int k = 0; k < N_ATTN; k++) {
            const uint32_t il = g_attn_ils[k];
            const ds4_layer_weights *l = &layers[k];
            upload_random(a->q, (uint64_t)rows * Q_N, 0.0f, 1.0f);
            upload_random(a->kv, rows * 512u, 0.0f, 1.0f);
            upload_random(a->norm, rows * 5120u, 0.0f, 1.0f);
            upload_random(a->qr, rows * DS4_N_LORA_Q, 0.0f, 1.0f);
            CHECK(ds4_gpu_tensor_fill_f32(a->heads, NAN, (uint64_t)RMAX * Q_N) &&
                  ds4_gpu_tensor_fill_f32(b->heads, NAN, (uint64_t)RMAX * Q_N));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_tensor_copy(b->q, 0, a->q, 0, (uint64_t)rows * Q_N * 4u) &&
                  ds4_gpu_tensor_copy(b->kv, 0, a->kv, 0, rows * 512u * 4u) &&
                  ds4_gpu_tensor_copy(b->norm, 0, a->norm, 0, rows * 5120u * 4u) &&
                  ds4_gpu_tensor_copy(b->qr, 0, a->qr, 0, rows * DS4_N_LORA_Q * 4u));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < rows; r++) CHECK(ds41_attention(&alone[r], m, l, il, true));
            CHECK(ds4_gpu_end_commands());
            ds41_prefill_row rb = {.norm = b->norm, .qr = b->qr, .index_q = b->index_q,
                                   .index_weights = b->index_weights, .pool_kv = b->pool_kv,
                                   .pool_score = b->pool_score, .latent = b->latent};
            bool ok = true;
            CHECK(ds4_gpu_begin_commands());
            const uint32_t ratio = ds4_layer_compress_ratio(il);
            bool every_row_selects = ratio != 0u;
            for (uint32_t r = 0; r < rows; r++) every_row_selects = every_row_selects && (taped[r].pos + 1u) / ratio;
            const bool projected = ds41_index_source(il) && ds41_select_rows(&rb, m, l, il, taped, rows, &ok);
            CHECK(ok && projected == (ds41_index_source(il) && every_row_selects));
            rb.q = b->q;
            rb.kv = b->kv;
            rb.heads = b->heads;
            CHECK(ds41_front_rows(taped, &rb, il, rows, &ok) == ds41_rows_step(DS41_ROWS_FRONT) && ok);
            CHECK(ds41_publish_rows(taped, &rb, m, l, il, rows, projected, &ok) ==
                      (ds41_rows_step(DS41_ROWS_PUBLISH) && ds41_kv_source(il) && projected) &&
                  ok);
            const uint32_t heads_taken = ds41_heads_rows_take(taped, il, rows);
            uint32_t heads_due = 0;
            for (uint32_t r = 0; r < rows; r++) heads_due += ratio && (taped[r].pos + 1u) / ratio != 0u;
            CHECK(heads_taken == (ds41_rows_step(DS41_ROWS_HEADS) ? heads_due : 0u));
            const bool replayed = ds41_attention_taped(taped, m, l, il, rows, projected);
            CHECK(replayed == (!ds41_index_source(il) || projected));
            for (uint32_t r = 0; !replayed && r < rows; r++) {
                taped[r].rows_projected = projected;
                CHECK(ds41_attention(&taped[r], m, l, il, true));
                taped[r].rows_projected = false;
            }
            uint32_t groups = 0;
            CHECK(!heads_taken || (ds41_heads_rows(taped, &rb, m, l, il, rows, &groups) && groups > 0));
            if (groups > most_groups) most_groups = groups;
            for (uint32_t r = 0; r < rows; r++)
                taped[r].front_done = taped[r].heads_rows = taped[r].publish_done = false;
            CHECK(ds4_gpu_end_commands());
            for (uint32_t r = 0; r < rows; r++) {
                const ds41_gpu_graph *x = &taped[r], *y = &alone[r];
                same("roped query", il, rows, r, x->q, y->q, Q_N * 4u);
                same("roped kv", il, rows, r, x->kv, y->kv, 512u * 4u);
                same("window", il, rows, r, x->window[il], y->window[il], WINDOW_N * 4u);
                same("heads", il, rows, r, x->heads, y->heads, Q_N * 4u);
                same("selected rows", il, rows, r, x->selected_comp, y->selected_comp, DS4_N_INDEXER_TOP_K * 4u);
                if (ds41_index_source(il)) {
                    same("index query", il, rows, r, x->index_q, y->index_q, 4096u * 4u);
                    same("index weights", il, rows, r, x->index_weights, y->index_weights, 32u * 4u);
                    same("index scores", il, rows, r, x->index_scores, y->index_scores,
                         (uint64_t)DS41_INDEX_BATCH * CTX * 4u);
                    same("block scores", il, rows, r, x->block_scores, y->block_scores,
                         (uint64_t)DS41_INDEX_BATCH * ((CTX + 7u) / 8u) * 4u);
                    same("block picks", il, rows, r, x->block_selected, y->block_selected,
                         (uint64_t)DS41_INDEX_BATCH * 2048u * 4u);
                    same("block mask", il, rows, r, x->block_mask, y->block_mask, (CTX + 7u) / 8u * 4u);
                }
                if (ds41_kv_source(il)) {
                    same("compressor kv", il, rows, r, x->pool_kv, y->pool_kv, 512u * 4u);
                    same("compressor score", il, rows, r, x->pool_score, y->pool_score, 512u * 4u);
                    same("latent", il, rows, r, x->latent, y->latent, 512u * 4u);
                    same("index key", il, rows, r, x->index_k, y->index_k, 128u * 4u);
                    same_caches(x, y, il, rows, r);
                }
            }
        }
        for (uint32_t r = 0; r < rows; r++) {
            same_caches(&taped[r], &alone[r], g_attn_ils[N_ATTN - 1], rows, r);
            alone[r].pos++;
            taped[r].pos++;
        }
    }
    for (uint32_t r = 0; r < rows; r++) { select_row_free(&alone[r]); select_row_free(&taped[r]); }
    if (ds41_rows_step(DS41_ROWS_HEADS))
        fprintf(stderr, "V4.1 session batch rows: %u sessions' heads in one stage, one reduce and at most %u flash "
                        "dispatches (one a key count)\n", rows, most_groups);
    else
        fprintf(stderr, "V4.1 session batch rows: %u sessions' heads each on its own tape\n", rows);
}

static void engram_arm_free(engram_arm *a) {
    ds4_gpu_tensor *all[] = {a->residual, a->engram_in, a->ffn_split, a->pre, a->engram_kv, a->mix, a->x, a->norm,
                             a->attn_split};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
}

static bool engram_rows_taken(const ds4_model *m, const ds4_layer_weights *l, ds4_gpu_tensor *const *qn,
                              ds4_gpu_tensor *const *kn, uint32_t il, bool one_session) {
    enum { ROWS = 2 };
    engram_arm b = engram_arm_alloc();
    upload_random(b.residual, ROWS * HC_N, 0.0f, 0.5f);
    upload_random(b.engram_in, ROWS * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM, 0.0f, 2.0f);
    ds41_gpu_graph rowg[ROWS];
    for (uint32_t r = 0; r < ROWS; r++) engram_row_graph(&rowg[r], &b, r, qn, kn);
    for (uint32_t r = 1; one_session && r < ROWS; r++)
        for (int t = 0; t < 2; t++) {
            ds4_gpu_tensor_free(rowg[r].engram_q_norm[t]);
            ds4_gpu_tensor_free(rowg[r].engram_k_norm[t]);
            rowg[r].engram_q_norm[t] = rowg[0].engram_q_norm[t];
            rowg[r].engram_k_norm[t] = rowg[0].engram_k_norm[t];
        }
    ds41_prefill_row rb = {.residual = b.residual, .engram_kv = b.engram_kv};
    bool ok = true;
    CHECK(ds4_gpu_begin_commands());
    const bool taken = ds41_engram_rows(rowg, &rb, b.engram_in, m, l, il, ROWS, &ok);
    CHECK(ds4_gpu_end_commands());
    CHECK(ok);
    for (uint32_t r = 0; r < ROWS; r++) {
        for (int t = 0; one_session && r && t < 2; t++) rowg[r].engram_q_norm[t] = rowg[r].engram_k_norm[t] = NULL;
        engram_row_free(&rowg[r]);
    }
    engram_arm_free(&b);
    return taken;
}

static bool tapes_taken(const ds4_model *m, const ds4_layer_weights *layers, select_arm *a, select_arm *b,
                        const published_rows *p) {
    enum { ROWS = 2 };
    select_reset(a, b, ROWS, p);
    ds41_gpu_graph rowg[ROWS];
    for (uint32_t r = 0; r < ROWS; r++) select_row_graph(&rowg[r], b, r);
    upload_random(b->q, (uint64_t)ROWS * Q_N, 0.0f, 1.0f);
    upload_random(b->kv, ROWS * 512u, 0.0f, 1.0f);
    CHECK(ds4_gpu_begin_commands());
    const bool taken = ds41_attention_taped(rowg, m, &layers[0], g_attn_ils[0], ROWS, false);
    CHECK(ds4_gpu_end_commands());
    for (uint32_t r = 0; r < ROWS; r++) select_row_free(&rowg[r]);
    return taken;
}

static bool select_takes_one_session(const ds4_model *m, const ds4_layer_weights *l, uint32_t il, select_arm *b) {
    enum { ROWS = 2 };
    ds41_gpu_graph rowg[ROWS];
    for (uint32_t r = 0; r < ROWS; r++) select_row_graph(&rowg[r], b, r);
    for (int w = 0; w < N_ATTN; w++) rowg[1].window[g_attn_ils[w]] = rowg[0].window[g_attn_ils[w]];
    ds41_prefill_row rb = {.norm = b->norm, .qr = b->qr, .index_q = b->index_q, .index_weights = b->index_weights,
                           .pool_kv = b->pool_kv, .pool_score = b->pool_score, .latent = b->latent};
    bool ok = true;
    CHECK(ds4_gpu_begin_commands());
    const bool taken = ds41_select_rows(&rb, m, l, il, rowg, ROWS, &ok);
    CHECK(ds4_gpu_end_commands());
    CHECK(ok);
    for (uint32_t r = 0; r < ROWS; r++) select_row_free(&rowg[r]);
    return taken;
}

static void check_switches(const ds4_model *m, const ds4_layer_weights *engram_layer,
                           const ds4_layer_weights *attn_layers, ds4_gpu_tensor *const *qn,
                           ds4_gpu_tensor *const *kn, select_arm *a, select_arm *b, const published_rows *p,
                           bool rows_on, bool tapes_on) {
    CHECK(ds41_batch_rows() == rows_on && ds41_batch_tapes() == tapes_on);
    static const uint32_t engram_ils[] = {1, 14};
    for (int k = 0; k < 2; k++) {
        CHECK(engram_rows_taken(m, engram_layer, qn, kn, engram_ils[k], false) == rows_on);
        CHECK(engram_rows_taken(m, engram_layer, qn, kn, engram_ils[k], true));
    }
    CHECK(tapes_taken(m, attn_layers, a, b, p) == tapes_on);
    CHECK(!select_takes_one_session(m, &attn_layers[1], g_attn_ils[1], b));
    fprintf(stderr, "V4.1 session batch rows: a batch of sessions' Engram rows %s and its tapes %s; one session's "
                    "Engram rows taken and its selection a row at a time\n", rows_on ? "taken" : "refused", tapes_on ? "replayed" : "refused");
}

static void check_tp_select_and_argmax(const ds4_model *m, const ds4_layer_weights *layers, const uint32_t *ils,
                                       int n_ils, select_arm *a, select_arm *b, const published_rows *p) {
    const uint32_t rows = 4u;
    select_reset(a, b, rows, p);
    ds41_gpu_graph alone[RMAX], batched[RMAX];
    for (uint32_t r = 0; r < rows; r++) {
        select_row_graph(&alone[r], a, r);
        select_row_graph(&batched[r], b, r);
        alone[r].tp_world = batched[r].tp_world = 2u;
        alone[r].tp_rank = batched[r].tp_rank = 1u;
        alone[r].tp_head0 = batched[r].tp_head0 = 32u;
        alone[r].tp_heads = batched[r].tp_heads = 32u;
    }
    for (int k = 0; k < n_ils; k++) {
        const uint32_t il = ils[k];
        const ds4_layer_weights *l = &layers[k];
        ds41_prefill_row rb = {.norm = b->norm, .qr = b->qr, .index_q = b->index_q,
                               .index_weights = b->index_weights, .pool_kv = b->pool_kv,
                               .pool_score = b->pool_score, .latent = b->latent};
        setenv("DS4_V41_TP_SELECT_ROWS", "0", 1);
        bool ok = true;
        CHECK(!ds41_select_rows(&rb, m, l, il, batched, rows, &ok));
        unsetenv("DS4_V41_TP_SELECT_ROWS");
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < rows; r++) CHECK(ds41_attention_select(&alone[r], m, l, il));
        CHECK(ds41_select_rows(&rb, m, l, il, batched, rows, &ok) && ok);
        for (uint32_t r = 0; r < rows; r++) {
            batched[r].rows_projected = true;
            CHECK(ds41_attention_select(&batched[r], m, l, il));
            batched[r].rows_projected = false;
        }
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < rows; r++) {
            same("tp index query", il, rows, r, batched[r].index_q, alone[r].index_q, 4096u * 4u);
            same("tp index weights", il, rows, r, batched[r].index_weights, alone[r].index_weights, 32u * 4u);
            same("tp selected rows", il, rows, r, batched[r].selected_comp, alone[r].selected_comp,
                 DS4_N_INDEXER_TOP_K * 4u);
            if (ds41_kv_source(il)) {
                same("tp pool kv", il, rows, r, batched[r].pool_kv, alone[r].pool_kv, 512u * 4u);
                same("tp latent", il, rows, r, batched[r].latent, alone[r].latent, 512u * 4u);
            }
        }
    }
    for (uint32_t r = 0; r < rows; r++) { select_row_free(&alone[r]); select_row_free(&batched[r]); }

    const uint32_t vocab = DS4_N_VOCAB;
    ds4_gpu_tensor *logits = alloc_floats((uint64_t)RMAX * vocab);
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc((uint64_t)RMAX * sizeof(int32_t));
    float *h = malloc((size_t)RMAX * vocab * sizeof(float));
    CHECK(logits && ids && h);
    for (uint32_t r = 0; r < RMAX; r++) {
        for (uint32_t v = 0; v < vocab; v++) h[(size_t)r * vocab + v] = -5.0f + random_value() * 2.0f;
        const uint32_t peak = (r * 17123u + 19u) % vocab;
        h[(size_t)r * vocab + peak] = r == 1u ? -0.25f : 3.5f + (float)r * 0.25f;
        if (r == 2u && peak + 7u < vocab) h[(size_t)r * vocab + peak + 7u] = h[(size_t)r * vocab + peak];
    }
    CHECK(ds4_gpu_tensor_write(logits, 0, h, (uint64_t)RMAX * vocab * sizeof(float)));
    for (uint32_t n = 2u; n <= RMAX; n++) {
        int32_t got[RMAX];
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_rows_argmax_tensor(ids, logits, vocab, n));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(ids, 0, got, (uint64_t)n * sizeof(int32_t)));
        for (uint32_t r = 0; r < n; r++) {
            const int want = sample_argmax(h + (size_t)r * vocab, vocab);
            CHECK(got[r] == want);
        }
    }
    free(h);
    ds4_gpu_tensor_free(logits);
    ds4_gpu_tensor_free(ids);
    fprintf(stderr, "V4.1 session batch rows: TP select_rows bit-exact and rows_argmax_tensor exact over 2-%u rows\n",
            RMAX);
}

static void check_b16_helpers(void) {
    enum { MAX16 = DS41_SESSION_MAX_ROWS, GROUPS = 4, GROUP0 = 4, QDIM = 32 * 512 };
    const uint32_t low_c = GROUPS * DS4_N_LORA_O;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_blk;
    const uint64_t oa_bytes = (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O * (4096u / 32u) * sizeof(q8_blk);
    const uint64_t ob_bytes = (uint64_t)DS4_N_EMBD * ((uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O / 32u) * sizeof(q8_blk);
    const uint64_t f32_bytes = (uint64_t)256u * 384u * sizeof(float);
    const uint64_t page = 16384u;
    const uint64_t off_oa = 0u;
    const uint64_t off_ob = (oa_bytes + page - 1u) & ~(page - 1u);
    const uint64_t off_f32 = (off_ob + ob_bytes + page - 1u) & ~(page - 1u);
    const uint64_t total = (off_f32 + f32_bytes + page - 1u) & ~(page - 1u);
    uint8_t *wmap = NULL;
    CHECK(posix_memalign((void **)&wmap, page, total) == 0);
    static const uint16_t scs[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_blk *qb = (q8_blk *)(wmap + off_oa);
    for (uint64_t i = 0; i < oa_bytes / sizeof(q8_blk); i++) {
        qb[i].d = scs[i % 4u];
        for (int j = 0; j < 32; j++) qb[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    qb = (q8_blk *)(wmap + off_ob);
    for (uint64_t i = 0; i < ob_bytes / sizeof(q8_blk); i++) {
        qb[i].d = scs[i % 4u];
        for (int j = 0; j < 32; j++) qb[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *fw = (float *)(wmap + off_f32);
    for (uint64_t i = 0; i < 256u * 384u; i++) fw[i] = random_value() * 0.25f;
    CHECK(ds4_gpu_set_model_map(wmap, total));
    const ds4_model wm = {.map = wmap, .size = total};
    ds4_tensor t_oa = {.ndim = 2, .dim = {4096, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O},
                       .type = DS4_TENSOR_Q8_0, .abs_offset = off_oa, .bytes = oa_bytes};
    ds4_tensor t_ob = {.ndim = 2, .dim = {(uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O, DS4_N_EMBD},
                       .type = DS4_TENSOR_Q8_0, .abs_offset = off_ob, .bytes = ob_bytes};
    const ds4_tensor t_f32 = {.ndim = 2, .dim = {256, 384}, .type = DS4_TENSOR_F32,
                              .abs_offset = off_f32, .bytes = f32_bytes};
    const ds4_layer_weights lw = {.attn_output_a = &t_oa, .attn_output_b = &t_ob};

    ds4_gpu_tensor *heads = alloc_floats((uint64_t)MAX16 * QDIM);
    ds4_gpu_tensor *low_a = alloc_floats((uint64_t)MAX16 * low_c);
    ds4_gpu_tensor *low_b = alloc_floats((uint64_t)MAX16 * low_c);
    ds4_gpu_tensor *blk_a = alloc_floats((uint64_t)MAX16 * DS4_N_EMBD);
    ds4_gpu_tensor *blk_b = alloc_floats((uint64_t)MAX16 * DS4_N_EMBD);
    ds4_gpu_tensor *fx = alloc_floats((uint64_t)MAX16 * 256u);
    ds4_gpu_tensor *fy_a = alloc_floats((uint64_t)MAX16 * 384u);
    ds4_gpu_tensor *fy_b = alloc_floats((uint64_t)MAX16 * 384u);
    upload_random(heads, (uint64_t)MAX16 * QDIM, 0.0f, 0.3f);
    upload_random(fx, (uint64_t)MAX16 * 256u, 0.0f, 0.4f);

    static const uint32_t big_rows[] = {9u, 12u, 16u, 32u, 48u};
    for (size_t ci = 0; ci < sizeof(big_rows) / sizeof(big_rows[0]); ci++) {
        const uint32_t n = big_rows[ci];
        if (n > MAX16) continue;
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < n; r++) {
            ds41_gpu_graph g1 = {.tp_world = 2, .tp_rank = 1, .tp_head0 = 32, .tp_heads = 32,
                                 .heads = row_of(heads, r, QDIM), .low = row_of(low_a, r, low_c),
                                 .block = row_of(blk_a, r, DS4_N_EMBD)};
            CHECK(ds41_attention_output(&g1, &wm, &lw));
            ds4_gpu_tensor_free(g1.heads); ds4_gpu_tensor_free(g1.low); ds4_gpu_tensor_free(g1.block);
        }
        CHECK(ds41_tp_attn_out_rows(low_b, blk_b, &wm, &lw, heads, GROUP0, GROUPS, QDIM, n));
        g_ds41_session_batch_rows = true;
        for (uint32_t r = 0; r < n; r++) {
            ds4_gpu_tensor *xv = row_of(fx, r, 256u), *yv = row_of(fy_a, r, 384u);
            CHECK(ds41_matmul(yv, &wm, &t_f32, xv, false));
            ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(yv);
        }
        CHECK(ds41_matmul_batch(fy_b, &wm, &t_f32, fx, n, false));
        g_ds41_session_batch_rows = false;
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < n; r++) {
            ds4_gpu_tensor *ga = row_of(blk_a, r, DS4_N_EMBD), *gb = row_of(blk_b, r, DS4_N_EMBD);
            same("B16 TP attn_out", 0, n, r, gb, ga, (uint64_t)DS4_N_EMBD * 4u);
            ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gb);
            ds4_gpu_tensor *fa = row_of(fy_a, r, 384u), *fb = row_of(fy_b, r, 384u);
            same("B16 F32 matmul_batch", 0, n, r, fb, fa, 384u * 4u);
            ds4_gpu_tensor_free(fa); ds4_gpu_tensor_free(fb);
        }
    }

    const uint64_t log8_bytes = (uint64_t)8u * DS4_N_VOCAB * sizeof(float);
    const uint64_t log_max_bytes = (uint64_t)MAX16 * DS4_N_VOCAB * sizeof(float);
    ds41_gpu_graph lg = {0};
    lg.batch.mid = ds4_gpu_tensor_alloc((uint64_t)128u * DS4_N_EXPERT_USED * DS4_N_FF_EXP * sizeof(float));
    lg.batch.q = ds4_gpu_tensor_alloc((uint64_t)256u * DS4_N_HEAD * DS4_N_HEAD_DIM * sizeof(float));
    CHECK(lg.batch.mid && lg.batch.q);
    CHECK(ds4_gpu_tensor_bytes(lg.batch.mid) >= log8_bytes && ds4_gpu_tensor_bytes(lg.batch.mid) < log_max_bytes);
    CHECK(ds41_batch_logits_storage(&lg, log8_bytes) == lg.batch.mid);
    CHECK(ds41_batch_logits_storage(&lg, log_max_bytes) == lg.batch.q);
    ds4_gpu_tensor *ids16 = ds4_gpu_tensor_alloc((uint64_t)MAX16 * sizeof(int32_t));
    float *lh = malloc((size_t)log_max_bytes);
    CHECK(ids16 && lh);
    for (uint32_t r = 0; r < MAX16; r++) {
        for (uint32_t v = 0; v < DS4_N_VOCAB; v++) lh[(size_t)r * DS4_N_VOCAB + v] = -4.0f + random_value();
        lh[(size_t)r * DS4_N_VOCAB + ((r * 7919u + 31u) % DS4_N_VOCAB)] = 4.0f + (float)r * 0.1f;
    }
    CHECK(ds4_gpu_tensor_write(lg.batch.q, 0, lh, log_max_bytes));
    for (size_t ci = 0; ci < sizeof(big_rows) / sizeof(big_rows[0]); ci++) {
        const uint32_t n = big_rows[ci];
        if (n > MAX16) continue;
        int32_t got[MAX16];
        CHECK(ds4_gpu_begin_commands() &&
              ds4_gpu_rows_argmax_tensor(ids16, lg.batch.q, DS4_N_VOCAB, n) &&
              ds4_gpu_end_commands() &&
              ds4_gpu_tensor_read(ids16, 0, got, (uint64_t)n * sizeof(int32_t)));
        for (uint32_t r = 0; r < n; r++)
            CHECK(got[r] == sample_argmax(lh + (size_t)r * DS4_N_VOCAB, DS4_N_VOCAB));
    }
    ds41_dspark_state *ds = ds41_dspark_alloc(true);
    CHECK(ds && ds->verify_argmax &&
          ds4_gpu_tensor_bytes(ds->verify_argmax) >= (uint64_t)MAX16 * sizeof(int32_t));
    ds41_dspark_free(ds);
    free(lh);
    ds4_gpu_tensor_free(ids16);
    ds4_gpu_tensor_free(lg.batch.mid);
    ds4_gpu_tensor_free(lg.batch.q);
    ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(low_a); ds4_gpu_tensor_free(low_b);
    ds4_gpu_tensor_free(blk_a); ds4_gpu_tensor_free(blk_b);
    ds4_gpu_tensor_free(fx); ds4_gpu_tensor_free(fy_a); ds4_gpu_tensor_free(fy_b);
    free(wmap);
    fprintf(stderr, "V4.1 session batch rows: B=9..%u TP attn_out, F32 matmul_batch, batch.q logits argmax, and "
                    "verify_argmax sizing: PASS\n", (unsigned)MAX16);
}

int main(int argc, char **argv) {
    g_ds4_shape = DS4_SHAPE_FLASH41;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) g_ds4_compress_ratios[il] = ds4_expected_layer_compress_ratio(il);
    const bool opt_out = argc == 2 && !strcmp(argv[1], "--opt-out");
    const bool tapes_off = argc == 2 && !strcmp(argv[1], "--tapes-off");
    const bool rows_off = argc == 2 && !strcmp(argv[1], "--rows-off");
    if (rows_off) {
        for (int k = 0; k < DS41_ROWS_STEPS; k++) CHECK(!ds41_rows_step(k));
        int windows[2];
        ds41_gpu_graph off[2] = {{.pos = POS0, .tp_world = 1, .tp_heads = DS4_N_HEAD},
                                 {.pos = POS0 + POS_STEP, .tp_world = 1, .tp_heads = DS4_N_HEAD}};
        for (int r = 0; r < 2; r++) off[r].window[3] = (ds4_gpu_tensor *)&windows[r];
        CHECK(ds41_heads_rows_take(off, 3, 2) == 0 && !off[0].heads_rows && !off[1].heads_rows);
        bool ok = true;
        CHECK(!ds41_publish_rows(off, NULL, NULL, NULL, 2, 2, true, &ok) && !off[0].publish_done);
        fprintf(stderr, "V4.1 session batch rows: without DS4_METAL_V41_ROWS_<STEP>=1 every step runs a dispatch "
                        "a row; the checks below hold that shipped path to each session alone\n");
    }
    CHECK(argc == 1 || opt_out || tapes_off || rows_off);
    for (int k = 0; k < DS41_ROWS_STEPS; k++) CHECK(ds41_rows_step(k) == !rows_off);
    const uint32_t E = 5120, ENGRAM_IN = DS4_ENGRAM_COLS * DS4_ENGRAM_DIM, ENGRAM_OUT = 5u * E;
    static const uint32_t ils[] = {2, 20, 24};
    enum { N_ILS = sizeof(ils) / sizeof(ils[0]) };
    uint64_t at = 0;
    ds4_tensor token_embd = plan(&at, DS4_TENSOR_F16, E, 97);
    ds4_tensor engram_kv = plan(&at, DS4_TENSOR_F16, ENGRAM_IN, ENGRAM_OUT);
    ds4_tensor hc_fn = plan(&at, DS4_TENSOR_F16, HC_N, 24);
    ds4_tensor hc_scale = plan(&at, DS4_TENSOR_F32, 3, 1), hc_base = plan(&at, DS4_TENSOR_F32, 24, 1);
    ds4_tensor attn_norm = plan(&at, DS4_TENSOR_F32, E, 1);
    ds4_tensor router = plan(&at, DS4_TENSOR_F32, E, DS4_N_EXPERT);
    ds4_tensor sinks = plan(&at, DS4_TENSOR_F32, DS4_N_HEAD, 1);
    ds4_tensor comp_kv[N_ILS], comp_gate[N_ILS], comp_norm[N_ILS], index_k[N_ILS], index_k_norm[N_ILS];
    ds4_tensor index_qb[N_ILS], index_proj[N_ILS];
    for (int k = 0; k < N_ILS; k++) {
        comp_kv[k] = plan(&at, DS4_TENSOR_F16, E, 512);
        comp_gate[k] = plan(&at, DS4_TENSOR_F16, E, 512);
        comp_norm[k] = plan(&at, DS4_TENSOR_F32, 512, 1);
        index_k[k] = plan(&at, DS4_TENSOR_F16, 512, 128);
        index_k_norm[k] = plan(&at, DS4_TENSOR_F32, 128, 1);
        index_qb[k] = plan(&at, DS4_TENSOR_F16, DS4_N_LORA_Q, 4096);
        index_proj[k] = plan(&at, DS4_TENSOR_F16, E, 32);
    }
    at = (at + 16383u) & ~(uint64_t)16383u;
    uint8_t *map = NULL;
    CHECK(posix_memalign((void **)&map, 16384, at) == 0);
    fill(map, &token_embd, 0.0f, 1.0f);
    fill_e4m3(map, &engram_kv);
    fill(map, &hc_fn, 0.0f, 0.01f);
    float *scale = (float *)(map + hc_scale.abs_offset);
    scale[0] = 0.9f; scale[1] = 1.1f; scale[2] = 0.7f;
    fill(map, &hc_base, 0.0f, 0.1f);
    fill(map, &attn_norm, 1.0f, 0.05f);
    fill(map, &router, 0.0f, 0.05f);
    fill(map, &sinks, 0.0f, 1.0f);
    uint32_t *router_bits = (uint32_t *)(map + router.abs_offset);
    for (uint64_t i = 0; i < router.elements; i++) router_bits[i] &= 0xffff0000u;
    for (int k = 0; k < N_ILS; k++) {
        fill(map, &comp_kv[k], 0.0f, 0.02f);
        fill(map, &comp_gate[k], 0.0f, 0.02f);
        fill(map, &comp_norm[k], 1.0f, 0.05f);
        fill(map, &index_k[k], 0.0f, 0.05f);
        fill(map, &index_k_norm[k], 1.0f, 0.05f);
        fill_e4m3(map, &index_qb[k]);
        fill(map, &index_proj[k], 0.0f, 0.02f);
    }
    CHECK(ds4_gpu_set_model_map(map, at));
    const ds4_model m = {.map = map, .size = at};
    uint64_t file_bytes = 0;
    CHECK(ds4_gpu_narrow_build(map, at, engram_kv.abs_offset, 0, ENGRAM_IN, ENGRAM_OUT, &file_bytes) == 1);
    for (int k = 0; k < N_ILS; k++)
        CHECK(ds4_gpu_narrow_build(map, at, index_qb[k].abs_offset, 0, DS4_N_LORA_Q, 4096, &file_bytes) == 1);
    CHECK(ds4_gpu_narrow_build(map, at, router.abs_offset, 1, E, DS4_N_EXPERT, &file_bytes) == 1 &&
          ds4_gpu_narrow_w16(map, router.abs_offset));
    const ds4_layer_weights engram_layer = {.engram_kv = &engram_kv, .hc_attn_fn = &hc_fn,
                                            .hc_attn_scale = &hc_scale, .hc_attn_base = &hc_base,
                                            .attn_norm = &attn_norm};
    ds4_layer_weights select_layers[N_ILS];
    for (int k = 0; k < N_ILS; k++)
        select_layers[k] = (ds4_layer_weights){.attn_compressor_kv = &comp_kv[k],
            .attn_compressor_gate = &comp_gate[k], .attn_compressor_norm = &comp_norm[k],
            .indexer_attn_k = &index_k[k], .indexer_k_norm = &index_k_norm[k],
            .indexer_attn_q_b = &index_qb[k], .indexer_proj = &index_proj[k]};
    ds4_layer_weights attn_layers[N_ATTN];
    for (int k = 0; k < N_ATTN; k++) {
        attn_layers[k] = (ds4_layer_weights){0};
        for (int s = 0; s < N_ILS; s++)
            if (ils[s] == g_attn_ils[k]) attn_layers[k] = select_layers[s];
        attn_layers[k].attn_sinks = &sinks;
    }
    ds4_gpu_tensor *qn[2], *kn[2];
    for (int t = 0; t < 2; t++) {
        qn[t] = alloc_floats(HC_N);
        kn[t] = alloc_floats(HC_N);
        upload_random(qn[t], HC_N, 1.0f, 0.05f);
        upload_random(kn[t], HC_N, 1.0f, 0.05f);
    }
    const uint64_t key_rows = (uint64_t)CTX + RMAX * 13u;
    ds4_gpu_tensor *keys = alloc_floats(key_rows * 128u), *latents = alloc_floats(key_rows * 512u);
    upload_random(keys, key_rows * 128u, 0.0f, 1.0f);
    upload_random(latents, key_rows * 512u, 0.0f, 1.0f);
    const published_rows published = {keys, latents};
    select_arm *a = calloc(1, sizeof(*a)), *b = calloc(1, sizeof(*b));
    CHECK(a && b);
    select_arm_alloc(a);
    select_arm_alloc(b);
    check_switches(&m, &engram_layer, attn_layers, qn, kn, a, b, &published, !opt_out, !opt_out && !tapes_off);
    if (opt_out || tapes_off) return 0;
    check_embed_rows(&m, &token_embd);
    check_rows_matvec("Engram E4M3 rows", &m, engram_kv.abs_offset, 1, ENGRAM_IN, ENGRAM_OUT);
    check_rows_matvec("indexer q_b E4M3 rows", &m, index_qb[0].abs_offset, 2, DS4_N_LORA_Q, 4096);
    check_rows_matvec("router BF16 rows", &m, router.abs_offset, 2, E, DS4_N_EXPERT);
    static const uint32_t counts[] = {2, 3, 4, 5, 6, 7, 8};
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        const uint32_t rows = counts[c];
        check_engram(&m, &engram_layer, qn, kn, rows, 1);
        check_engram(&m, &engram_layer, qn, kn, rows, 14);
        check_select(&m, select_layers, ils, N_ILS, a, b, &published, rows);
        check_attention(&m, attn_layers, a, b, &published, rows);
        fprintf(stderr, "V4.1 session batch rows: %u sessions batched equal each alone, bit for bit "
                        "(Engram layers 1 and 14 and their seams; compressor and indexer selection at layers 2, "
                        "20, 24; each session's attention replayed from its own tape at layers 0, 2, 3, 20, 21 "
                        "and 24 over two steps, its front, publish and heads %s)\n", rows,
                rows_off ? "on that tape" : "one dispatch a stage for every session");
    }
    static const struct { uint32_t rows, first_token_rows; bool long_rows; } maps[] = {
        {2, 1u << 1, false}, {6, (1u << 1) | (1u << 3) | (1u << 4), false}, {4, 1u << 2, true}};
    for (size_t c = 0; c < sizeof(maps) / sizeof(maps[0]); c++) {
        g_first_token_rows = maps[c].first_token_rows;
        g_long_rows = maps[c].long_rows;
        check_attention(&m, attn_layers, a, b, &published, maps[c].rows);
        fprintf(stderr, "V4.1 session batch rows: %u sessions, those in mask 0x%x at their first token%s, equal "
                        "each alone through the heads' %s with the rest of the map\n", maps[c].rows,
                maps[c].first_token_rows, maps[c].long_rows ? " beside sessions past 20,000" : "",
                ds41_rows_step(DS41_ROWS_HEADS) ? "rows form" : "tapes");
    }
    g_first_token_rows = 0;
    g_long_rows = false;
    check_tp_select_and_argmax(&m, select_layers, ils, N_ILS, a, b, &published);
    check_b16_helpers();
#ifdef __APPLE__
    {
        const uint32_t vrows = 6u;
        static const uint32_t vpos_cases[] = {10u, 200u};
        for (size_t pi = 0; pi < 2; pi++) {
            const uint32_t p0 = vpos_cases[pi];
            select_reset(a, b, vrows, &published);
            ds41_gpu_graph alone[RMAX], ver[RMAX];
            for (uint32_t r = 0; r < vrows; r++) {
                select_row_graph(&alone[r], a, r);
                select_row_graph(&ver[r], b, r);
                alone[r].pos = ver[r].pos = p0 + r;
                alone[r].window[0] = a->window[0][0];
                ver[r].window[0] = b->window[0][0];
                alone[r].compressed[0] = a->compressed[0][0];
                ver[r].compressed[0] = b->compressed[0][0];
            }
            upload_random(a->q, (uint64_t)vrows * Q_N, 0.0f, 1.0f);
            upload_random(a->kv, vrows * 512u, 0.0f, 1.0f);
            CHECK(ds4_gpu_tensor_fill_f32(a->heads, NAN, (uint64_t)RMAX * Q_N) &&
                  ds4_gpu_tensor_fill_f32(b->heads, NAN, (uint64_t)RMAX * Q_N));
            CHECK(ds4_gpu_begin_commands() &&
                  ds4_gpu_tensor_copy(b->q, 0, a->q, 0, (uint64_t)vrows * Q_N * 4u) &&
                  ds4_gpu_tensor_copy(b->kv, 0, a->kv, 0, vrows * 512u * 4u) &&
                  ds4_gpu_tensor_copy(b->window[0][0], 0, a->window[0][0], 0, WINDOW_N * 4u) &&
                  ds4_gpu_end_commands());

            ds41_prefill_row rb = {.q = b->q, .kv = b->kv, .heads = b->heads};
            setenv("DS4_DSV41_W10", "0", 1);
            bool attn_ok = true;
            CHECK(!ds41_attention_rows(&ver[0], ver, &rb, &m, &attn_layers[0], 0u, vrows, &attn_ok));
            unsetenv("DS4_DSV41_W10");

            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < vrows; r++) CHECK(ds41_attention(&alone[r], &m, &attn_layers[0], 0u, true));
            if (ds41_attn_nax_on(&ver[0])) {
                CHECK(ds41_attention_rows(&ver[0], ver, &rb, &m, &attn_layers[0], 0u, vrows, &attn_ok) && attn_ok);
            } else {
                for (uint32_t r = 0; r < vrows; r++) CHECK(ds41_attention(&ver[r], &m, &attn_layers[0], 0u, true));
            }
            CHECK(ds4_gpu_end_commands());
            for (uint32_t r = 0; r < vrows; r++) {
                same("W10 ratio=0 verify q", 0, vrows, r, ver[r].q, alone[r].q, Q_N * 4u);
                same("W10 ratio=0 verify kv", 0, vrows, r, ver[r].kv, alone[r].kv, 512u * 4u);
                same("W10 ratio=0 verify heads", 0, vrows, r, ver[r].heads, alone[r].heads, Q_N * 4u);
            }
            same("W10 ratio=0 verify window", 0, vrows, 0, b->window[0][0], a->window[0][0], WINDOW_N * 4u);
            for (uint32_t r = 0; r < vrows; r++) { select_row_free(&alone[r]); select_row_free(&ver[r]); }
        }
        setenv("DS4_DSV41_W10", "0", 1);
        check_engram(&m, &engram_layer, qn, kn, 6u, 1u);
        unsetenv("DS4_DSV41_W10");
        fprintf(stderr, "V4.1 W10 ratio=0 verify NAX MLA rows (pos0=10,200, T=6) and DS4_DSV41_W10=0 fallback: PASS\n");
    }
#endif
    fprintf(stderr, "PASS V4.1 session batch rows at 2 to 16 sessions\n");
    return 0;
}
