#include "ds4_internal.h"

static uint32_t ds4_dflash_kv_dim(const ds4_dflash_weights *dw) {
    return dw->n_head_kv * dw->head_dim;
}

static uint32_t ds4_dflash_attn_dim(const ds4_dflash_weights *dw) {
    return dw->n_head * dw->head_dim;
}

static uint32_t ds4_dflash_groups(const ds4_dflash_weights *dw) {
    return dw->has_conv && dw->conv_group ? dw->n_embd / dw->conv_group : 0u;
}

ds4_gpu_tensor *ds4_dflash_rows(ds4_gpu_tensor *t, uint64_t row0, uint64_t rows, uint64_t width) {
    return ds4_gpu_tensor_view(t, row0 * width * sizeof(float), rows * width * sizeof(float));
}

static bool dflash_begin_commands(void) {
    return ds4_gpu_commands_active() || ds4_gpu_begin_commands() != 0;
}

static bool dflash_matmul_rows(ds4_gpu_tensor *out, const ds4_model *model, const ds4_tensor *weight,
                               uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t n_rows) {
    if (!out || !model || !weight || !x || n_rows == 0 ||
        (weight->type != DS4_TENSOR_BF16 && weight->type != DS4_TENSOR_Q8_0)) {
        return false;
    }
    if (weight->type == DS4_TENSOR_BF16) {
        return ds4_gpu_core_matmul_bf16(out, model->map, model->size, weight->abs_offset,
                                         in_dim, out_dim, x, n_rows) != 0;
    }
    return ds4_gpu_matmul_quant_tensor(out, model->map, model->size, weight->abs_offset,
                                       weight->type, in_dim, out_dim, x, n_rows) != 0;
}

uint64_t ds4_dflash_capture_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap) {
    return (uint64_t)feat_cap * dw->n_target * dw->target_embd * sizeof(float);
}

static uint32_t dflash_capture_targets(const ds4_dflash_weights *dw, uint32_t layer_start,
                                       uint32_t layer_end, uint32_t *first_target) {
    uint32_t first = 0;
    while (first < dw->n_target && dw->target_layers[first] < layer_start) first++;
    uint32_t end = first;
    while (end < dw->n_target && dw->target_layers[end] <= layer_end) end++;
    *first_target = first;
    return end - first;
}

uint64_t ds4_dflash_capture_slice_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap,
                                        uint32_t layer_start, uint32_t layer_end) {
    uint32_t first;
    const uint32_t count = dflash_capture_targets(dw, layer_start, layer_end, &first);
    return (uint64_t)feat_cap * count * dw->target_embd * sizeof(float);
}

bool ds4_dflash_capture_attach(ds4_dflash_draft *d, const ds4_dflash_weights *dw,
                               uint32_t feat_cap, uint32_t layer_start, uint32_t layer_end) {
    uint32_t first;
    const uint32_t count = dflash_capture_targets(dw, layer_start, layer_end, &first);
    const uint32_t width = count * dw->target_embd;
    if (width) {
        d->feat = ds4_gpu_tensor_alloc((uint64_t)feat_cap * width * sizeof(float));
        if (!d->feat) return false;
    }
    d->feat_cap = feat_cap;
    d->first_target = first;
    d->n_target = count;
    d->feat_width = width;
    d->layer_start = layer_start;
    d->layer_end = layer_end;
    d->dw = dw;
    d->defer_commit = 1;
    return true;
}

static bool dflash_env_disabled(const char *name) {
    const char *v = getenv(name);
    return v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 ||
                 strcmp(v, "no") == 0 || strcmp(v, "off") == 0);
}

static bool dflash_use_flash(const ds4_dflash_weights *dw) {
    return (dw->head_dim == 64u || dw->head_dim == 128u) &&
           !dflash_env_disabled("DS4_DFLASH_ATTN_FLASH");
}

static bool dflash_use_kv_bf16(const ds4_dflash_weights *dw) {
    return dw->is_dspark && dflash_use_flash(dw) &&
           !dflash_env_disabled("DS4_DFLASH_KV_BF16");
}

uint64_t ds4_dflash_draft_bytes_ring(const ds4_dflash_weights *dw, uint32_t feat_cap, uint32_t ring_cap) {
    const uint64_t f = sizeof(float), E = dw->n_embd, B = dw->block_size, F = dw->n_ff;
    const uint64_t kv = ds4_dflash_kv_dim(dw), groups = ds4_dflash_groups(dw);
    const uint64_t cap = feat_cap, ring = ring_cap ? ring_cap : (dw->window ? dw->window : 4096u), V = dw->vocab;
    const uint64_t ring_elem = dflash_use_kv_bf16(dw) ? sizeof(uint16_t) : f;
    const bool need_scores = !(dw->is_dspark && dflash_use_flash(dw));
    uint64_t bytes = ds4_dflash_capture_bytes(dw, feat_cap) + 2u * dw->n_layer * ring * kv * ring_elem;
    bytes += 2u * cap * E * f + 2u * cap * kv * f + B * sizeof(int32_t) + 2u * B * E * f;
    if (dw->has_conv) bytes += B * E * f + B * 4u * groups * f;
    bytes += 2u * B * ds4_dflash_attn_dim(dw) * f + 2u * B * kv * f + B * E * f + 3u * B * F * f;
    if (need_scores) bytes += B * dw->n_head * (ring + B) * f;
    bytes += B * V * f;
    if (dw->is_dspark) {
        bytes += 4096u + (uint64_t)ds4_gpu_dspark_draft_bf16_partials(dw->vocab) * 2u * f;
    } else {
        bytes += B * DS4_DFLASH_MAX_TOPK * (f + sizeof(int32_t)) + B * dw->sel_rank * f;
    }
    return bytes;
}

uint64_t ds4_dflash_draft_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap) {
    return ds4_dflash_draft_bytes_ring(dw, feat_cap, 0u);
}

void ds4_dflash_draft_free(ds4_dflash_draft *d) {
    if (!d) return;
    ds4_gpu_tensor **all[] = {
        &d->feat,
        &d->ctx_h, &d->ctx_hn, &d->ctx_k, &d->ctx_v,
        &d->tokens, &d->x, &d->xn, &d->xc, &d->dyn,
        &d->q, &d->bk, &d->bv, &d->attn, &d->sub,
        &d->gate, &d->up, &d->mid, &d->scores,
        &d->logits, &d->topv, &d->topi, &d->sel,
        &d->dspark_state, &d->dspark_partials,
    };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        ds4_gpu_tensor_free(*all[i]);
        *all[i] = NULL;
    }
    for (uint32_t i = 0; i < DS4_DFLASH_MAX_LAYERS; i++) {
        ds4_gpu_tensor_free(d->ring_k[i]);
        ds4_gpu_tensor_free(d->ring_v[i]);
        d->ring_k[i] = NULL;
        d->ring_v[i] = NULL;
    }
    d->dw = NULL;
    d->dm = NULL;
    d->use_flash = false;
    d->kv_bf16 = false;
    d->ctx_start = d->ctx_end = 0;
    d->capture_row = 0;
    d->held = 0;
}

bool ds4_dflash_draft_attach_ring(ds4_dflash_draft *d, const ds4_dflash_weights *dw, const ds4_model *dm,
                                  uint32_t feat_cap, uint32_t ring_cap,
                                  uint32_t layer_start, uint32_t layer_end,
                                  const char **failed, uint64_t *failed_bytes) {
    const uint64_t f = sizeof(float);
    const uint64_t E = dw->n_embd, B = dw->block_size, F = dw->n_ff;
    const uint64_t kv = ds4_dflash_kv_dim(dw), groups = ds4_dflash_groups(dw);
    d->feat_cap = feat_cap;
    d->first_target = 0;
    d->n_target = dw->n_target;
    d->feat_width = dw->n_target * dw->target_embd;
    d->ring_cap = ring_cap ? ring_cap : (dw->window ? dw->window : 4096u);
    const uint64_t cap = d->feat_cap, ring = d->ring_cap;
    const bool use_flash = dflash_use_flash(dw);
    const bool kv_bf16 = dflash_use_kv_bf16(dw);
    const uint64_t ring_elem = kv_bf16 ? sizeof(uint16_t) : f;
    const bool need_scores = !(dw->is_dspark && use_flash);
    bool ok = true;
    *failed = NULL;
    *failed_bytes = 0;
#define DFLASH_ALLOC(dst, bytes) do { \
        const uint64_t want_ = (bytes); \
        (dst) = ds4_gpu_tensor_alloc(want_); \
        if (ok && (dst) == NULL) { *failed = #dst; *failed_bytes = want_; } \
        ok = ok && (dst) != NULL; \
    } while (0)
    DFLASH_ALLOC(d->feat, cap * d->feat_width * f);
    for (uint32_t il = 0; ok && il < dw->n_layer; il++) {
        DFLASH_ALLOC(d->ring_k[il], ring * kv * ring_elem);
        DFLASH_ALLOC(d->ring_v[il], ring * kv * ring_elem);
    }
    DFLASH_ALLOC(d->ctx_h, cap * E * f);
    DFLASH_ALLOC(d->ctx_hn, cap * E * f);
    DFLASH_ALLOC(d->ctx_k, cap * kv * f);
    DFLASH_ALLOC(d->ctx_v, cap * kv * f);
    DFLASH_ALLOC(d->tokens, B * sizeof(int32_t));
    DFLASH_ALLOC(d->x, B * E * f);
    DFLASH_ALLOC(d->xn, B * E * f);
    if (dw->has_conv) {
        DFLASH_ALLOC(d->xc, B * E * f);
        DFLASH_ALLOC(d->dyn, B * 4u * groups * f);
    }
    DFLASH_ALLOC(d->q, B * ds4_dflash_attn_dim(dw) * f);
    DFLASH_ALLOC(d->bk, B * kv * f);
    DFLASH_ALLOC(d->bv, B * kv * f);
    DFLASH_ALLOC(d->attn, B * ds4_dflash_attn_dim(dw) * f);
    DFLASH_ALLOC(d->sub, B * E * f);
    DFLASH_ALLOC(d->gate, B * F * f);
    DFLASH_ALLOC(d->up, B * F * f);
    DFLASH_ALLOC(d->mid, B * F * f);
    if (need_scores) DFLASH_ALLOC(d->scores, B * dw->n_head * (ring + B) * f);
    DFLASH_ALLOC(d->logits, B * dw->vocab * f);
    if (dw->is_dspark) {
        DFLASH_ALLOC(d->dspark_state, 4096u);
        DFLASH_ALLOC(d->dspark_partials, (uint64_t)ds4_gpu_dspark_draft_bf16_partials(dw->vocab) * 2u * f);
    } else {
        DFLASH_ALLOC(d->topv, B * DS4_DFLASH_MAX_TOPK * f);
        DFLASH_ALLOC(d->topi, B * DS4_DFLASH_MAX_TOPK * sizeof(int32_t));
        DFLASH_ALLOC(d->sel, B * dw->sel_rank * f);
    }
#undef DFLASH_ALLOC
    if (!ok) {
        ds4_dflash_draft_free(d);
        return false;
    }
    d->dw = dw;
    d->dm = dm;
    d->use_flash = use_flash;
    d->kv_bf16 = kv_bf16;
    d->ctx_start = d->ctx_end = 0;
    d->capture_row = 0;
    d->held = 0;
    d->layer_start = layer_start;
    d->layer_end = layer_end;
    return true;
}

bool ds4_dflash_draft_attach(ds4_dflash_draft *d, const ds4_dflash_weights *dw, const ds4_model *dm,
                             uint32_t feat_cap, uint32_t layer_start, uint32_t layer_end,
                             const char **failed, uint64_t *failed_bytes) {
    return ds4_dflash_draft_attach_ring(d, dw, dm, feat_cap, 0u, layer_start, layer_end, failed, failed_bytes);
}

bool ds4_dflash_draft_capture(ds4_dflash_draft *d, uint32_t il, const ds4_gpu_tensor *hidden,
                              uint32_t streams, uint32_t row0, uint32_t rows) {
    const ds4_dflash_weights *dw = d->dw;
    if (!dw) return true;
    for (uint32_t t = 0; t < d->n_target; t++) {
        if (dw->target_layers[d->first_target + t] != il) continue;
        if (row0 > d->feat_cap || rows > d->feat_cap - row0) return false;
        ds4_gpu_tensor *f = row0 ? ds4_dflash_rows(d->feat, row0, rows, d->feat_width) : d->feat;
        const bool ok = f && ds4_gpu_dflash_hc_capture_tensor(f, hidden, dw->target_embd, streams, rows,
                                                              d->feat_width, t * dw->target_embd) != 0;
        if (row0) ds4_gpu_tensor_free(f);
        return ok;
    }
    return true;
}

static const char *ds4_dflash_dump_dir(void) {
    const char *d = getenv("DS4_DFLASH_DUMP");
    return d && d[0] ? d : NULL;
}

static bool dflash_dump_tensor(FILE *f, ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    void *buf = malloc(bytes ? bytes : 1);
    bool ok = buf && ds4_gpu_tensor_read(t, offset, buf, bytes) != 0 &&
              fwrite(buf, 1, bytes, f) == bytes;
    free(buf);
    return ok;
}

static uint32_t g_dflash_dump_commits;

static void dflash_dump_commit(ds4_dflash_draft *d, uint32_t pos, uint32_t row0, uint32_t rows) {
    const char *dir = ds4_dflash_dump_dir();
    if (!dir) return;
    g_dflash_dump_commits++;
    char path[1024];
    snprintf(path, sizeof(path), "%s/commit.bin", dir);
    const bool was_active = ds4_gpu_commands_active();
    if (was_active && ds4_gpu_end_commands() == 0) return;
    FILE *f = fopen(path, "ab");
    if (f) {
        const uint32_t hdr[3] = { pos, rows, d->feat_width };
        fwrite(hdr, sizeof(hdr), 1, f);
        (void)dflash_dump_tensor(f, d->feat,
                                 (uint64_t)row0 * d->feat_width * sizeof(float),
                                 (uint64_t)rows * d->feat_width * sizeof(float));
        fclose(f);
    }
    if (was_active) (void)ds4_gpu_begin_commands();
}

static void dflash_dump_draft(ds4_dflash_draft *d, uint32_t pos, uint32_t n, uint32_t ctx_lo,
                              int first_token, const float *topv, const int32_t *topi, const float *sel) {
    static int dumped = 0;
    const char *dir = ds4_dflash_dump_dir();
    const char *lim = getenv("DS4_DFLASH_DUMP_CYCLES");
    if (!dir || dumped >= (lim && lim[0] ? atoi(lim) : 3)) return;
    const ds4_dflash_weights *dw = d->dw;
    char path[1024];
    snprintf(path, sizeof(path), "%s/draft_%d.bin", dir, dumped++);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    const uint32_t hdr[8] = { pos, n, ctx_lo, (uint32_t)first_token, dw->n_embd,
                              dw->sel_top_k, dw->sel_rank, g_dflash_dump_commits };
    fwrite(hdr, sizeof(hdr), 1, f);
    (void)dflash_dump_tensor(f, d->xn, 0, (uint64_t)(n - 1u) * dw->n_embd * sizeof(float));
    fwrite(topv, sizeof(float), (size_t)(n - 1u) * dw->sel_top_k, f);
    fwrite(topi, sizeof(int32_t), (size_t)(n - 1u) * dw->sel_top_k, f);
    fwrite(sel, sizeof(float), (size_t)(n - 1u) * dw->sel_rank, f);
    fclose(f);
}

void ds4_dflash_dump_picks(uint32_t pos, const int *drafts, uint32_t n) {
    const char *dir = ds4_dflash_dump_dir();
    if (!dir) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/picks.bin", dir);
    FILE *f = fopen(path, "ab");
    if (!f) return;
    const int32_t hdr[2] = { (int32_t)pos, (int32_t)n };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(drafts, sizeof(int), n, f);
    fclose(f);
}

bool ds4_dflash_draft_commit(ds4_dflash_draft *d, uint32_t pos0, uint32_t row0, uint32_t rows) {
    const ds4_dflash_weights *dw = d->dw;
    if (!dw || rows == 0) return true;
    if (row0 + rows > d->feat_cap) return false;
    if (rows > d->ring_cap) {
        row0 += rows - d->ring_cap;
        rows = d->ring_cap;
    }
    const uint32_t pos = pos0 + row0;
    const ds4_model *dm = d->dm;
    const uint32_t E = dw->n_embd;
    const uint32_t kv = ds4_dflash_kv_dim(dw);
    if (ds4_dflash_dump_dir()) dflash_dump_commit(d, pos, row0, rows);
    const uint32_t step_cap = d->feat_width > E ? 512u : rows;
    bool ok = true;
    for (uint32_t off = 0u; ok && off < rows; ) {
        const uint32_t step = rows - off > step_cap ? step_cap : rows - off;
        const uint32_t p = pos + off;
        ds4_gpu_tensor *x = ds4_dflash_rows(d->feat, row0 + off, step, d->feat_width);
        ds4_gpu_tensor *h = ds4_dflash_rows(d->ctx_h, 0, step, E);
        ds4_gpu_tensor *hn = ds4_dflash_rows(d->ctx_hn, 0, step, E);
        ds4_gpu_tensor *k = ds4_dflash_rows(d->ctx_k, 0, step, kv);
        ds4_gpu_tensor *v = ds4_dflash_rows(d->ctx_v, 0, step, kv);
        ok = x && h && hn && k && v &&
             dflash_matmul_rows(h, dm, dw->fc, d->feat_width, E, x, step) &&
             ds4_gpu_rms_norm_weight_rows_tensor(hn, h, dm->map, dm->size,
                                                 dw->hidden_norm->abs_offset,
                                                 E, step, dw->eps) != 0;
        if (ok && step >= 32u) ds4_gpu_core_mm_same_input(1);
        for (uint32_t il = 0; ok && il < dw->n_layer; il++) {
            const ds4_dflash_layer_weights *l = &dw->layer[il];
            ok = dflash_matmul_rows(k, dm, l->k, E, kv, hn, step) &&
                 dflash_matmul_rows(v, dm, l->v, E, kv, hn, step) &&
                 ds4_gpu_dflash_head_norm_rope_tensor(k, dm->map, dm->size,
                                                      l->k_norm->abs_offset, step,
                                                      dw->n_head_kv, dw->head_dim, p,
                                                      dw->rope_theta, dw->eps, true) != 0 &&
                 (d->kv_bf16
                      ? ds4_gpu_dflash_store_kv_bf16_tensor(d->ring_k[il], d->ring_v[il],
                                                            k, v, step, dw->n_head_kv, dw->head_dim,
                                                            p, d->ring_cap)
                      : ds4_gpu_dflash_store_kv_tensor(d->ring_k[il], d->ring_v[il],
                                                       k, v, step, kv, p, d->ring_cap)) != 0;
        }
        if (step >= 32u) ds4_gpu_core_mm_same_input(0);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(h);
        ds4_gpu_tensor_free(hn);
        ds4_gpu_tensor_free(k);
        ds4_gpu_tensor_free(v);
        off += step;
    }
    if (!ok) {
        d->ctx_start = d->ctx_end = 0;
        return false;
    }
    if (pos > d->ctx_end || pos < d->ctx_start) d->ctx_start = pos;
    d->ctx_end = pos + rows;
    if (d->ctx_end - d->ctx_start > d->ring_cap)
        d->ctx_start = d->ctx_end - d->ring_cap;
    return true;
}

uint32_t ds4_dflash_draft_row(const ds4_dflash_draft *d, uint32_t pos) {
    return d->feat_cap ? pos % d->feat_cap : 0u;
}

bool ds4_dflash_draft_holds(const ds4_dflash_draft *d, uint32_t row0, uint32_t rows) {
    if (d->held == 0u || rows == 0u) return false;
    const uint32_t first = ds4_dflash_draft_row(d, d->held_pos), end = row0 + rows;
    const uint32_t tail = first + d->held < d->feat_cap ? first + d->held : d->feat_cap;
    const uint32_t wrap = first + d->held - tail;
    return (row0 < tail && first < end) || (wrap && row0 < wrap);
}

bool ds4_dflash_draft_hold(ds4_dflash_draft *d, uint32_t pos) {
    if (d->held && (d->held >= d->feat_cap || pos != d->held_pos + d->held)) return false;
    if (d->held == 0u) d->held_pos = pos;
    d->held++;
    return true;
}

bool ds4_dflash_draft_settle(ds4_dflash_draft *d) {
    const uint32_t rows = d->held, pos = d->held_pos, row = ds4_dflash_draft_row(d, pos);
    d->held = 0;
    if (rows == 0u) return true;
    const uint32_t first = rows < d->feat_cap - row ? rows : d->feat_cap - row;
    return ds4_dflash_draft_commit(d, pos - row, row, first) &&
           (first == rows || ds4_dflash_draft_commit(d, pos + first, 0u, rows - first));
}

static void dflash_head_transform(const ds4_dflash_weights *dw, float *topv, uint32_t count) {
    if (dw->out_scale == 1.0f && dw->out_softcap == 0.0f) return;
    for (uint32_t i = 0; i < count; i++) {
        float v = topv[i] * dw->out_scale;
        if (dw->out_softcap > 0.0f) v = tanhf(v / dw->out_softcap) * dw->out_softcap;
        topv[i] = v;
    }
}

bool ds4_dflash_draft_pass(ds4_dflash_draft *d, const ds4_dflash_target *target, int first_token,
                           uint32_t pos, uint32_t n, float *topv, int32_t *topi, float *sel) {
    const ds4_dflash_weights *dw = d->dw;
    const ds4_model *dm = d->dm;
    const uint32_t E = dw->n_embd, kv = ds4_dflash_kv_dim(dw), F = dw->n_ff;
    const uint32_t A = ds4_dflash_attn_dim(dw);
    const uint32_t groups = ds4_dflash_groups(dw);
    if (n < 2 || n > dw->block_size || d->ctx_end != pos) return false;
    const uint32_t ctx_lo = ds4_dflash_context_start(d, pos);
    const uint32_t n_ctx = pos - ctx_lo;
    int32_t toks[DS4_DFLASH_MAX_BLOCK];
    toks[0] = first_token;
    for (uint32_t i = 1; i < n; i++) toks[i] = (int32_t)dw->mask_token;
    ds4_gpu_tensor *x = ds4_dflash_rows(d->x, 0, n, E);
    ds4_gpu_tensor *xn = ds4_dflash_rows(d->xn, 0, n, E);
    ds4_gpu_tensor *xc = ds4_dflash_rows(d->xc, 0, n, E);
    ds4_gpu_tensor *dyn = ds4_dflash_rows(d->dyn, 0, n, 4u * groups);
    ds4_gpu_tensor *q = ds4_dflash_rows(d->q, 0, n, A);
    ds4_gpu_tensor *bk = ds4_dflash_rows(d->bk, 0, n, kv);
    ds4_gpu_tensor *bv = ds4_dflash_rows(d->bv, 0, n, kv);
    ds4_gpu_tensor *attn = ds4_dflash_rows(d->attn, 0, n, A);
    ds4_gpu_tensor *sub = ds4_dflash_rows(d->sub, 0, n, E);
    ds4_gpu_tensor *gate = ds4_dflash_rows(d->gate, 0, n, F);
    ds4_gpu_tensor *up = ds4_dflash_rows(d->up, 0, n, F);
    ds4_gpu_tensor *mid = ds4_dflash_rows(d->mid, 0, n, F);
    ds4_gpu_tensor *tail = ds4_dflash_rows(d->x, 1, n - 1u, E);
    ds4_gpu_tensor *tail_n = ds4_dflash_rows(d->xn, 0, n - 1u, E);
    ds4_gpu_tensor *logits = ds4_dflash_rows(d->logits, 0, n - 1u, dw->vocab);
    ds4_gpu_tensor *selr = ds4_dflash_rows(d->sel, 0, n - 1u, dw->sel_rank);
    bool ok = x && xn && xc && dyn && q && bk && bv && attn && sub && gate && up && mid &&
              tail && tail_n && logits && selr &&
              dflash_begin_commands() &&
              ds4_gpu_tensor_write(d->tokens, 0, toks, (uint64_t)n * sizeof(int32_t)) != 0;
    if (ok) ok = target->embed(target->ctx, x, d->tokens, n);
    for (uint32_t il = 0; ok && il < dw->n_layer; il++) {
        const ds4_dflash_layer_weights *l = &dw->layer[il];
        ok = ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->attn_norm->abs_offset, E, n,
                                                 dw->eps) != 0 &&
             dflash_matmul_rows(dyn, dm, l->attn_conv_proj, E, 4u * groups, xn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, xn, dyn, dm->map, dm->size,
                                        l->attn_conv_base->abs_offset, E,
                                        dw->conv_group, n, 0) != 0;
        if (ok) {
            if (n > 1u) ds4_gpu_core_mm_same_input(1);
            ok = dflash_matmul_rows(q, dm, l->q, E, A, xc, n) &&
                 dflash_matmul_rows(bk, dm, l->k, E, kv, xc, n) &&
                 dflash_matmul_rows(bv, dm, l->v, E, kv, xc, n);
            if (n > 1u) ds4_gpu_core_mm_same_input(0);
        }
        ok = ok &&
             ds4_gpu_dflash_head_norm_rope_tensor(q, dm->map, dm->size,
                                                  l->q_norm->abs_offset, n, dw->n_head,
                                                  dw->head_dim, pos, dw->rope_theta,
                                                  dw->eps, true) != 0 &&
             ds4_gpu_dflash_head_norm_rope_tensor(bk, dm->map, dm->size,
                                                  l->k_norm->abs_offset, n, dw->n_head_kv,
                                                  dw->head_dim, pos, dw->rope_theta,
                                                  dw->eps, true) != 0 &&
             (d->use_flash
                  ? ds4_gpu_dflash_attention_flash_tensor(attn, q, bk, bv,
                                                          d->ring_k[il], d->ring_v[il],
                                                          n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                          d->ring_cap, pos, ctx_lo, n_ctx,
                                                          dw->window, false, d->kv_bf16)
                  : ds4_gpu_dflash_attention_tensor(attn, d->scores, q, bk, bv,
                                                    d->ring_k[il], d->ring_v[il],
                                                    n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                    d->ring_cap, pos, ctx_lo, n_ctx,
                                                    dw->window)) != 0 &&
             dflash_matmul_rows(sub, dm, l->o, A, E, attn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, sub, dyn, dm->map, dm->size,
                                        l->attn_conv_base->abs_offset, E,
                                        dw->conv_group, n, 1) != 0 &&
             ds4_gpu_add_tensor(x, x, xc, n * E) != 0;
        ok = ok &&
             ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->ffn_norm->abs_offset, E, n,
                                                 dw->eps) != 0 &&
             dflash_matmul_rows(dyn, dm, l->ffn_conv_proj, E, 4u * groups, xn, n) &&
             ds4_gpu_dflash_conv_tensor(xc, xn, dyn, dm->map, dm->size,
                                        l->ffn_conv_base->abs_offset, E,
                                        dw->conv_group, n, 0) != 0;
        if (ok) {
            if (n > 1u) ds4_gpu_core_mm_same_input(1);
            ok = dflash_matmul_rows(gate, dm, l->gate, E, F, xc, n) &&
                 dflash_matmul_rows(up, dm, l->up, E, F, xc, n);
            if (n > 1u) ds4_gpu_core_mm_same_input(0);
        }
        ok = ok &&
             ds4_gpu_swiglu_tensor(mid, gate, up, n * F, 0.0f, 1.0f) != 0 &&
             dflash_matmul_rows(sub, dm, l->down, F, E, mid, n) &&
             ds4_gpu_dflash_conv_tensor(xc, sub, dyn, dm->map, dm->size,
                                        l->ffn_conv_base->abs_offset, E,
                                        dw->conv_group, n, 1) != 0 &&
             ds4_gpu_add_tensor(x, x, xc, n * E) != 0;
    }
    const ds4_draft_head *dh = target->draft_head && target->draft_head->rows &&
        target->draft_head->q4 && target->draft_head->ids &&
        target->draft_head->n_rows >= dw->sel_top_k &&
        target->draft_head->n_rows <= dw->vocab ? target->draft_head : NULL;
    ds4_gpu_tensor *sub_logits = dh ? ds4_dflash_rows(d->logits, 0, n - 1u, dh->n_rows) : NULL;
    ok = ok &&
         ds4_gpu_rms_norm_weight_rows_tensor(tail_n, tail, dm->map, dm->size,
                                             dw->output_norm->abs_offset, E, n - 1u,
                                             dw->eps) != 0 &&
         (dh
              ? (sub_logits != NULL &&
                 ds4_gpu_core_matmul_q4_0_weights_tensor(sub_logits, dh->rows, E, dh->n_rows, tail_n, n - 1u) != 0 &&
                 ds4_gpu_dflash_topk_tensor(d->topv, d->topi, sub_logits, dh->n_rows,
                                            n - 1u, dw->sel_top_k) != 0)
              : (target->head(target->ctx, logits, tail_n, n - 1u) &&
                 ds4_gpu_dflash_topk_tensor(d->topv, d->topi, logits, dw->vocab,
                                            n - 1u, dw->sel_top_k) != 0)) &&
         dflash_matmul_rows(selr, dm, dw->sel_hidden, E, dw->sel_rank, tail_n, n - 1u);
    ds4_gpu_tensor_free(sub_logits);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else (void)ds4_gpu_synchronize();
    if (ok) {
        const uint64_t k = dw->sel_top_k;
        ok = ds4_gpu_tensor_read(d->topv, 0, topv, (n - 1u) * k * sizeof(float)) != 0 &&
             ds4_gpu_tensor_read(d->topi, 0, topi, (n - 1u) * k * sizeof(int32_t)) != 0 &&
             ds4_gpu_tensor_read(d->sel, 0, sel,
                                 (uint64_t)(n - 1u) * dw->sel_rank * sizeof(float)) != 0;
        if (ok && dh) {
            const uint64_t total = (uint64_t)(n - 1u) * k;
            for (uint64_t j = 0; j < total; j++) {
                const int32_t idx = topi[j];
                if (idx >= 0 && (uint32_t)idx < dh->n_rows) topi[j] = dh->ids[idx];
            }
        }
    }
    if (ok) dflash_head_transform(dw, topv, (n - 1u) * dw->sel_top_k);
    if (ok && ds4_dflash_dump_dir())
        dflash_dump_draft(d, pos, n, ctx_lo, first_token, topv, topi, sel);
    ds4_gpu_tensor *views[] = { x, xn, xc, dyn, q, bk, bv, attn, sub, gate, up, mid,
                                tail, tail_n, logits, selr };
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) ds4_gpu_tensor_free(views[i]);
    return ok;
}

static float dflash_bf16(uint16_t v) {
    union { uint32_t u; float f; } c = { .u = (uint32_t)v << 16 };
    return c.f;
}

void ds4_dflash_draft_select(const ds4_dflash_draft *d, int first_token, uint32_t positions,
                             const float *topv, const int32_t *topi, const float *sel,
                             int *out, float *conf) {
    const ds4_dflash_weights *dw = d->dw;
    const uint16_t *pred = tensor_data(d->dm, dw->sel_pred);
    const uint16_t *succ = tensor_data(d->dm, dw->sel_succ);
    const uint32_t R = dw->sel_rank, K = dw->sel_top_k;
    int prev = first_token;
    float gated[1024];
    for (uint32_t p = 0; p < positions; p++) {
        const uint16_t *a = pred + (uint64_t)prev * R;
        const float *h = sel + (uint64_t)p * R;
        for (uint32_t r = 0; r < R && r < 1024u; r++) gated[r] = dflash_bf16(a[r]) * h[r];
        float best = -FLT_MAX;
        int pick = topi[(uint64_t)p * K];
        float scores[DS4_DFLASH_MAX_TOPK];
        for (uint32_t c = 0; c < K; c++) {
            const int cand = topi[(uint64_t)p * K + c];
            scores[c] = -FLT_MAX;
            if (cand < 0 || (uint32_t)cand >= dw->vocab) continue;
            const uint16_t *b = succ + (uint64_t)cand * R;
            float edge = 0.0f;
            for (uint32_t r = 0; r < R && r < 1024u; r++) edge += gated[r] * dflash_bf16(b[r]);
            const float score = topv[(uint64_t)p * K + c] + edge;
            scores[c] = score;
            if (score > best) {
                best = score;
                pick = cand;
            }
        }
        if (conf) {
            float sum = 0.0f;
            for (uint32_t c = 0; c < K; c++)
                if (scores[c] > -FLT_MAX) sum += expf(scores[c] - best);
            conf[p] = sum > 0.0f ? 1.0f / sum : 0.0f;
        }
        out[p] = pick;
        prev = pick;
    }
}

bool ds4_dspark_draft_pass(ds4_dflash_draft *d, const ds4_dflash_target *target, int first_token,
                           uint32_t pos, uint32_t n_draft, float conf_min, uint32_t min_len,
                           int *out_tokens, uint32_t *out_n) {
    if (out_n) *out_n = 0u;
    const ds4_dflash_weights *dw = d ? d->dw : NULL;
    const ds4_model *dm = d ? d->dm : NULL;
    if (!dw || !dm || !dw->is_dspark || !target || !target->embed || !target->head ||
        !out_tokens || !out_n || n_draft == 0u || d->ctx_end != pos ||
        first_token < 0 || (uint32_t)first_token >= dw->vocab) {
        return false;
    }
    const uint32_t n = dw->sample_from_anchor ? n_draft : n_draft + 1u;
    if (n == 0u || n > dw->block_size || n > DS4_DFLASH_MAX_BLOCK || n_draft > 15u) return false;
    const uint32_t E = dw->n_embd, kv = ds4_dflash_kv_dim(dw), F = dw->n_ff;
    const uint32_t A = ds4_dflash_attn_dim(dw);
    const uint32_t ctx_lo = ds4_dflash_context_start(d, pos);
    const uint32_t n_ctx = pos - ctx_lo;
    int32_t toks[DS4_DFLASH_MAX_BLOCK];
    toks[0] = first_token;
    for (uint32_t i = 1; i < n; i++) toks[i] = (int32_t)dw->mask_token;
    ds4_gpu_tensor *x = ds4_dflash_rows(d->x, 0, n, E);
    ds4_gpu_tensor *xn = ds4_dflash_rows(d->xn, 0, n, E);
    ds4_gpu_tensor *q = ds4_dflash_rows(d->q, 0, n, A);
    ds4_gpu_tensor *bk = ds4_dflash_rows(d->bk, 0, n, kv);
    ds4_gpu_tensor *bv = ds4_dflash_rows(d->bv, 0, n, kv);
    ds4_gpu_tensor *attn = ds4_dflash_rows(d->attn, 0, n, A);
    ds4_gpu_tensor *sub = ds4_dflash_rows(d->sub, 0, n, E);
    ds4_gpu_tensor *gate = ds4_dflash_rows(d->gate, 0, n, F);
    ds4_gpu_tensor *up = ds4_dflash_rows(d->up, 0, n, F);
    ds4_gpu_tensor *mid = ds4_dflash_rows(d->mid, 0, n, F);
    ds4_gpu_tensor *tail = ds4_dflash_rows(d->x, dw->sample_from_anchor ? 0u : 1u, n_draft, E);
    ds4_gpu_tensor *tail_n = ds4_dflash_rows(d->xn, 0, n_draft, E);
    ds4_gpu_tensor *logits = ds4_dflash_rows(d->logits, 0, n_draft, dw->vocab);
    bool ok = x && xn && q && bk && bv && attn && sub && gate && up && mid &&
              tail && tail_n && logits &&
              dflash_begin_commands() &&
              ds4_gpu_tensor_write(d->tokens, 0, toks, (uint64_t)n * sizeof(int32_t)) != 0;
    if (ok) ok = target->embed(target->ctx, x, d->tokens, n);
    for (uint32_t il = 0; ok && il < dw->n_layer; il++) {
        const ds4_dflash_layer_weights *l = &dw->layer[il];
        ok = ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->attn_norm->abs_offset, E, n,
                                                 dw->eps) != 0 &&
             dflash_matmul_rows(q, dm, l->q, E, A, xn, n) &&
             dflash_matmul_rows(bk, dm, l->k, E, kv, xn, n) &&
             dflash_matmul_rows(bv, dm, l->v, E, kv, xn, n) &&
             ds4_gpu_dflash_head_norm_rope_tensor(q, dm->map, dm->size,
                                                  l->q_norm->abs_offset, n, dw->n_head,
                                                  dw->head_dim, pos, dw->rope_theta,
                                                  dw->eps, true) != 0 &&
             ds4_gpu_dflash_head_norm_rope_tensor(bk, dm->map, dm->size,
                                                  l->k_norm->abs_offset, n, dw->n_head_kv,
                                                  dw->head_dim, pos, dw->rope_theta,
                                                  dw->eps, true) != 0 &&
             (d->use_flash
                  ? ds4_gpu_dflash_attention_flash_tensor(attn, q, bk, bv,
                                                          d->ring_k[il], d->ring_v[il],
                                                          n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                          d->ring_cap, pos, ctx_lo, n_ctx,
                                                          dw->window, dw->causal, d->kv_bf16)
                  : ds4_gpu_dflash_attention_causal_tensor(attn, d->scores, q, bk, bv,
                                                           d->ring_k[il], d->ring_v[il],
                                                           n, dw->n_head, dw->n_head_kv, dw->head_dim,
                                                           d->ring_cap, pos, ctx_lo, n_ctx,
                                                           dw->window, dw->causal)) != 0 &&
             dflash_matmul_rows(sub, dm, l->o, A, E, attn, n) &&
             ds4_gpu_add_tensor(x, x, sub, n * E) != 0;
        ok = ok &&
             ds4_gpu_rms_norm_weight_rows_tensor(xn, x, dm->map, dm->size,
                                                 l->ffn_norm->abs_offset, E, n,
                                                 dw->eps) != 0 &&
             dflash_matmul_rows(gate, dm, l->gate, E, F, xn, n) &&
             dflash_matmul_rows(up, dm, l->up, E, F, xn, n) &&
             ds4_gpu_swiglu_tensor(mid, gate, up, n * F, 0.0f, 1.0f) != 0 &&
             dflash_matmul_rows(sub, dm, l->down, F, E, mid, n) &&
             ds4_gpu_add_tensor(x, x, sub, n * E) != 0;
    }
    ok = ok &&
         ds4_gpu_rms_norm_weight_rows_tensor(tail_n, tail, dm->map, dm->size,
                                             dw->output_norm->abs_offset, E, n_draft,
                                             dw->eps) != 0 &&
         target->head(target->ctx, logits, tail_n, n_draft);
    if (ok) {
        ds4_gpu_dspark_draft_set_rule(0.0f, 0.0f, 0.0f);
        ds4_gpu_dspark_draft_set_bias(dw->conf_bias_val);
        ok = ds4_gpu_dspark_draft_markov_bf16_tensor(
                 d->dspark_state, d->dspark_partials, tail_n, logits,
                 dm->map, dm->size,
                 dw->markov_w1->abs_offset, dw->markov_w2->abs_offset,
                 dw->conf_proj->abs_offset,
                 E, dw->markov_rank, dw->vocab, n_draft,
                 first_token, conf_min, min_len, conf_min) != 0;
        ds4_gpu_dspark_draft_set_bias(0.0f);
    }
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else (void)ds4_gpu_synchronize();
    if (ok) {
        ds4_dspark_draft_state_head head;
        ok = ds4_gpu_tensor_read(d->dspark_state, 0, &head, sizeof(head)) != 0;
        if (ok) {
            uint32_t produced = head.produced;
            if (produced > n_draft) produced = n_draft;
            for (uint32_t i = 0; i < produced; i++) out_tokens[i] = head.tokens[i];
            *out_n = produced;
        }
    }
    ds4_gpu_tensor *views[] = { x, xn, q, bk, bv, attn, sub, gate, up, mid, tail, tail_n, logits };
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) ds4_gpu_tensor_free(views[i]);
    return ok;
}
