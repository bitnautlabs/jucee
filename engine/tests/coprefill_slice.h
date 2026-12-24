#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdarg.h>
#include <sys/socket.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define SLICE_POISON 0xa5u
#define SLICE_POS0 129u
#define SLICE_CTX 65536u
#define SLICE_CARRY_MIN 256u
#define SLICE_MAX_TENSORS 512u
#define SLICE_MAX_ROWS 8193u
#define SLICE_TILE_BYTES 4096u
#define SLICE_SLAB_BYTES (UINT64_C(4) << 20)

static const uint32_t slice_piece_rows[] = {1u, 8191u, 8192u, SLICE_MAX_ROWS};

typedef struct {
    ds4_gpu_tensor *t[SLICE_MAX_TENSORS];
    char name[SLICE_MAX_TENSORS][40];
    uint32_t n;
} slice_list;

typedef struct {
    const char *name;
    void (*lists)(ds4_session *s, uint32_t k, slice_list *handed, slice_list *guard);
    uint64_t (*bound)(ds4_session *s, uint32_t k, uint32_t pos0, uint32_t rows, uint64_t lower);
    void (*place)(ds4_session *s, uint32_t pos0);
    bool (*whole)(ds4_session *s, uint32_t pos, char *why, size_t len);
    bool (*made)(ds4_session *s, char *why, size_t len);
    bool (*mask)(ds4_session *s, uint32_t positions, char *why, size_t len);
    bool (*fill)(ds4_session *helper, uint32_t k, uint32_t seed);
    bool (*seat_check)(ds4_session *main, ds4_session *helper, uint32_t k, bool poison, char *why, size_t len);
    uint64_t (*carried_tail)(uint32_t k, uint32_t rows);
    uint32_t (*cut_tag)(uint32_t k);
} slice_family;

typedef struct {
    ds4_engine *e;
    const slice_family *f;
    ds4_session *m;
    int *tokens;
    float *hidden;
    uint64_t width;
    uint8_t *blob, *back, *carried;
    uint64_t blob_cap, back_cap, carried_cap;
    slice_list hh, hg, mh, mg;
    uint32_t pieces, carried_pieces, pass_ends, carried_at, carried_rows;
    uint64_t carried_bytes;
    char err[512], why[512];
} slice_run;

static void slice_add(slice_list *l, ds4_gpu_tensor *t, const char *fmt, ...) {
    if (!t || l->n >= SLICE_MAX_TENSORS) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(l->name[l->n], sizeof(l->name[l->n]), fmt, ap);
    va_end(ap);
    l->t[l->n++] = t;
}

static bool slice_grow(uint8_t **buf, uint64_t *cap, uint64_t bytes) {
    if (bytes <= *cap) return true;
    uint8_t *p = realloc(*buf, (size_t)bytes);
    if (!p) return false;
    *buf = p;
    *cap = bytes;
    return true;
}

typedef struct {
    uint8_t *ptr;
    uint64_t off;
    uint64_t bytes;
    uint32_t tensor;
    uint32_t seed;
    uint64_t changed;
    uint64_t first;
} slice_slab;

typedef struct {
    slice_slab *slabs;
    uint8_t keep;
    bool poison;
} slice_slab_job;

static void slice_fill_span(uint8_t *dst, uint64_t bytes, uint32_t seed, bool poison) {
    if (!bytes) return;
    if (poison) {
        memset(dst, SLICE_POISON, (size_t)bytes);
        return;
    }
    uint8_t tile[SLICE_TILE_BYTES];
    for (uint32_t i = 0; i < 32u; i++) tile[i] = (uint8_t)(0x20u + ((i * 37u + seed) & 0x1fu));
    for (uint32_t n = 32u; n < SLICE_TILE_BYTES; n <<= 1) memcpy(tile + n, tile, n);
    uint64_t at = 0;
    while (bytes - at >= SLICE_TILE_BYTES) {
        memcpy(dst + at, tile, SLICE_TILE_BYTES);
        at += SLICE_TILE_BYTES;
    }
    if (at < bytes) memcpy(dst + at, tile, (size_t)(bytes - at));
}

static void slice_scan_span(const uint8_t *src, uint64_t bytes, uint8_t keep, uint64_t *changed, uint64_t *first) {
    *changed = 0;
    *first = UINT64_MAX;
    const uint64_t keep8 = (uint64_t)keep * UINT64_C(0x0101010101010101);
    uint64_t i = 0;
    for (; i + 32u <= bytes; i += 32u) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, src + i, 8);
        memcpy(&w1, src + i + 8, 8);
        memcpy(&w2, src + i + 16, 8);
        memcpy(&w3, src + i + 24, 8);
        if (((w0 ^ keep8) | (w1 ^ keep8) | (w2 ^ keep8) | (w3 ^ keep8)) == 0) continue;
        for (uint64_t j = 0; j < 32u; j++) {
            if (src[i + j] == keep) continue;
            if (*first == UINT64_MAX) *first = i + j;
            (*changed)++;
        }
    }
    for (; i < bytes; i++) {
        if (src[i] == keep) continue;
        if (*first == UINT64_MAX) *first = i;
        (*changed)++;
    }
}

static void slice_fill_worker(void *ctx, size_t idx) {
    slice_slab_job *job = ctx;
    slice_slab *s = &job->slabs[idx];
    slice_fill_span(s->ptr, s->bytes, s->seed, job->poison);
}

static void slice_scan_worker(void *ctx, size_t idx) {
    slice_slab_job *job = ctx;
    slice_slab *s = &job->slabs[idx];
    slice_scan_span(s->ptr, s->bytes, job->keep, &s->changed, &s->first);
}

static bool slice_build_slabs(const slice_list *l, uint32_t seed, slice_slab **out, size_t *out_n) {
    *out = NULL;
    *out_n = 0;
    if (!l->n) return true;
    if (l->n > SLICE_MAX_TENSORS) return false;
    uint8_t *ptrs[SLICE_MAX_TENSORS];
    uint64_t sizes[SLICE_MAX_TENSORS];
    size_t total = 0;
    for (uint32_t i = 0; i < l->n; i++) {
        sizes[i] = ds4_gpu_tensor_bytes(l->t[i]);
        ptrs[i] = sizes[i] ? (uint8_t *)ds4_gpu_tensor_contents(l->t[i]) : NULL;
        if (sizes[i] && !ptrs[i]) return false;
        if (sizes[i]) total += (size_t)((sizes[i] + SLICE_SLAB_BYTES - 1u) / SLICE_SLAB_BYTES);
    }
    if (!total) return true;
    slice_slab *slabs = malloc(total * sizeof(*slabs));
    if (!slabs) return false;
    size_t at = 0;
    for (uint32_t i = 0; i < l->n; i++) {
        for (uint64_t off = 0; off < sizes[i]; off += SLICE_SLAB_BYTES) {
            const uint64_t n = sizes[i] - off < SLICE_SLAB_BYTES ? sizes[i] - off : SLICE_SLAB_BYTES;
            slabs[at++] = (slice_slab){
                .ptr = ptrs[i] + off, .off = off, .bytes = n, .tensor = i,
                .seed = seed + i * 7u, .changed = 0, .first = UINT64_MAX
            };
        }
    }
    *out = slabs;
    *out_n = total;
    return true;
}

static bool slice_fill_list(const slice_list *l, uint32_t seed, bool poison) {
    if (!ds4_gpu_wait_committed()) return false;
    slice_slab *slabs = NULL;
    size_t n = 0;
    if (!slice_build_slabs(l, seed, &slabs, &n)) return false;
    slice_slab_job job = {.slabs = slabs, .poison = poison};
#ifdef __APPLE__
    if (n > 1u) dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, slice_fill_worker);
    else for (size_t i = 0; i < n; i++) slice_fill_worker(&job, i);
#else
    for (size_t i = 0; i < n; i++) slice_fill_worker(&job, i);
#endif
    free(slabs);
    return true;
}

static bool slice_scan_list(const slice_list *l, uint8_t keep, uint64_t *changed, uint64_t *first) {
    if (!ds4_gpu_wait_committed()) return false;
    for (uint32_t i = 0; i < l->n; i++) {
        changed[i] = 0;
        first[i] = UINT64_MAX;
    }
    slice_slab *slabs = NULL;
    size_t n = 0;
    if (!slice_build_slabs(l, 0, &slabs, &n)) return false;
    slice_slab_job job = {.slabs = slabs, .keep = keep};
#ifdef __APPLE__
    if (n > 1u) dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, slice_scan_worker);
    else for (size_t i = 0; i < n; i++) slice_scan_worker(&job, i);
#else
    for (size_t i = 0; i < n; i++) slice_scan_worker(&job, i);
#endif
    for (size_t i = 0; i < n; i++) {
        const uint32_t t = slabs[i].tensor;
        changed[t] += slabs[i].changed;
        if (slabs[i].first != UINT64_MAX) {
            const uint64_t abs_first = slabs[i].off + slabs[i].first;
            if (abs_first < first[t]) first[t] = abs_first;
        }
    }
    free(slabs);
    return true;
}

static bool slice_scan(ds4_gpu_tensor *t, uint8_t keep, uint64_t *changed, uint64_t *first) {
    slice_list one = {.t = {t}, .n = 1u};
    return slice_scan_list(&one, keep, changed, first);
}

static void slice_select_gpu_cuts(const slice_family *f, uint32_t k_first, uint32_t k_last, bool full_gpu,
                                  bool *selected) {
    const uint32_t count = k_last - k_first + 1u;
    if (full_gpu || !f || !f->cut_tag) {
        for (uint32_t i = 0; i < count; i++) selected[i] = true;
        return;
    }
    for (uint32_t i = 0; i < count; i++) selected[i] = false;
    selected[0] = true;
    selected[count - 1u] = true;
    selected[(k_last - k_first) / 2u] = true;
    uint32_t seen[256];
    uint32_t n_seen = 0;
    for (uint32_t k = k_first; k <= k_last; k++) {
        const uint32_t tag = f->cut_tag(k);
        bool found = false;
        for (uint32_t j = 0; j < n_seen; j++) {
            if (seen[j] == tag) {
                found = true;
                break;
            }
        }
        if (!found) {
            selected[k - k_first] = true;
            if (n_seen < 256u) seen[n_seen++] = tag;
        }
    }
}

static uint32_t slice_selftest_tag(uint32_t k) {
    const uint32_t a = (k - 1u) % 4u == 3u ? 1u : 0u;
    const uint32_t b = k % 4u == 3u ? 1u : 0u;
    return (a << 1) | b;
}

static bool slice_host_selftest(char *why, size_t len) {
    enum { N = 9001 };
    uint8_t *buf = malloc(N);
    if (!buf) {
        snprintf(why, len, "out of memory in slice host selftest");
        return false;
    }
    bool ok = true;
    slice_fill_span(buf, N, 73u, false);
    for (uint64_t i = 0; ok && i < N; i++) {
        const uint8_t want = (uint8_t)(0x20u + ((i * 37u + 73u) & 0x1fu));
        if (buf[i] != want) {
            snprintf(why, len, "tiled fill mismatch at byte %llu: got %u want %u",
                     (unsigned long long)i, buf[i], want);
            ok = false;
        }
    }
    if (ok) {
        slice_fill_span(buf, N, 0u, true);
        uint64_t changed = 1, first = 0;
        slice_scan_span(buf, N, SLICE_POISON, &changed, &first);
        if (changed != 0 || first != UINT64_MAX) {
            snprintf(why, len, "clean poison scan reported %llu changes at %llu",
                     (unsigned long long)changed, (unsigned long long)first);
            ok = false;
        }
    }
    const uint64_t probes[] = {0u, 31u, 32u, 4095u, 4096u, N - 1u};
    for (size_t p = 0; ok && p < sizeof(probes) / sizeof(*probes); p++) {
        const uint64_t pos = probes[p];
        buf[pos] = 0x5au;
        uint64_t changed = 0, first = UINT64_MAX;
        slice_scan_span(buf, N, SLICE_POISON, &changed, &first);
        buf[pos] = SLICE_POISON;
        if (changed != 1u || first != pos) {
            snprintf(why, len, "single-byte scan at %llu reported %llu changes at %llu",
                     (unsigned long long)pos, (unsigned long long)changed, (unsigned long long)first);
            ok = false;
        }
    }
    if (ok) {
        buf[33] = 0x11u;
        buf[N - 2] = 0x22u;
        uint64_t changed = 0, first = UINT64_MAX;
        slice_scan_span(buf, N, SLICE_POISON, &changed, &first);
        if (changed != 2u || first != 33u) {
            snprintf(why, len, "multi-byte scan reported %llu changes at %llu",
                     (unsigned long long)changed, (unsigned long long)first);
            ok = false;
        }
    }
    free(buf);
    if (ok) {
        const slice_family dummy = {.cut_tag = slice_selftest_tag};
        bool sel[16];
        slice_select_gpu_cuts(&dummy, 1u, 16u, false, sel);
        const uint32_t want_on[] = {1u, 3u, 4u, 8u, 16u};
        for (size_t i = 0; ok && i < sizeof(want_on) / sizeof(*want_on); i++) {
            if (!sel[want_on[i] - 1u]) {
                snprintf(why, len, "cut selector missed structural K=%u", want_on[i]);
                ok = false;
            }
        }
        uint32_t picked = 0;
        for (uint32_t i = 0; i < 16u; i++) picked += sel[i] ? 1u : 0u;
        if (ok && picked != 5u) {
            snprintf(why, len, "cut selector picked %u cuts for 1..16, expected 5", picked);
            ok = false;
        }
        slice_select_gpu_cuts(&dummy, 1u, 16u, true, sel);
        for (uint32_t i = 0; ok && i < 16u; i++) {
            if (!sel[i]) {
                snprintf(why, len, "full GPU cut selector missed K=%u", i + 1u);
                ok = false;
            }
        }
    }
    return ok;
}

static float slice_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static void slice_hidden(float *rows, uint64_t count, uint64_t width) {
    const uint64_t mixer = width == (uint64_t)DS4_N_HC * DS4_N_EMBD + DS4_N_HC ? DS4_N_HC : 0u;
    uint32_t h = 2166136261u;
    for (uint64_t t = 0; t < count; t++) {
        float *row = rows + t * width;
        for (uint64_t i = 0; i < width - mixer; i++) {
            h ^= (uint32_t)(t * 131u + i);
            h *= 16777619u;
            row[i] = slice_bf16(((float)(h % 20001u) / 10000.0f - 1.0f) * 0.05f);
        }
        float sum = 0;
        for (uint64_t j = 0; j < mixer; j++) sum += row[width - mixer + j] = 0.1f + (float)((t + j * 7u) % 10u) / 10.0f;
        for (uint64_t j = 0; j < mixer; j++) row[width - mixer + j] /= sum;
    }
}

static ds4_session *slice_helper_range(ds4_engine *e, uint32_t start, uint32_t first) {
    e->distributed.role = DS4_DISTRIBUTED_WORKER;
    e->distributed.layers = (ds4_distributed_layers){.start = start, .end = first - 1u, .has_output = false, .set = true};
    ds4_session *s = NULL;
    const int rc = ds4_session_create(&s, e, (int)SLICE_CTX);
    e->distributed.role = DS4_DISTRIBUTED_NONE;
    e->distributed.layers = (ds4_distributed_layers){0};
    return rc == 0 ? s : NULL;
}

static ds4_session *slice_helper(ds4_engine *e, uint32_t k) {
    return slice_helper_range(e, 0u, k);
}

static bool slice_place(slice_run *r, uint32_t pos0) {
    ds4_session *s = r->m;
    if (ds4_session_layer_slice_reset(s, r->err, sizeof(r->err)) != 0) return false;
    ds4_session_helper_shape_clear(s);
    ds4_session_helper_carry(s, 0, 0, 0, NULL, false, NULL);
    r->f->place(s, pos0);
    s->checkpoint.len = 0;
    for (uint32_t i = 0; i < pos0; i++) token_vec_push(&s->checkpoint, r->tokens[i]);
    s->checkpoint_valid = true;
    return true;
}

static bool slice_export(slice_run *r, ds4_session *helper, uint32_t k, uint32_t pos0, uint32_t rows,
                         uint8_t **buf, uint64_t *cap, uint64_t *bytes) {
    *bytes = ds4_session_helper_lower_bytes(helper, k, pos0, rows);
    if (!*bytes) {
        snprintf(r->why, sizeof(r->why), "the helper sizes no hand-back for rows %u..%u", pos0, pos0 + rows);
        return false;
    }
    if (!slice_grow(buf, cap, *bytes)) {
        snprintf(r->why, sizeof(r->why), "out of memory for a %llu-byte hand-back", (unsigned long long)*bytes);
        return false;
    }
    if (ds4_session_helper_export_lower(helper, k, pos0, rows, *buf, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the helper's export of rows %u..%u failed: %s", pos0, pos0 + rows, r->err);
        return false;
    }
    return true;
}

static bool slice_at_boundary(slice_run *r, uint32_t pos) {
    ds4_session *s = r->m;
    if (!s->checkpoint_valid || (uint32_t)s->checkpoint.len != pos) {
        snprintf(r->why, sizeof(r->why), "the session's checkpoint is %s at %d tokens, not %u",
                 s->checkpoint_valid ? "valid" : "not valid", s->checkpoint.len, pos);
        return false;
    }
    return r->f->whole(s, pos, r->why, sizeof(r->why));
}

static bool slice_probe(slice_run *r, ds4_session *helper, uint32_t k, uint32_t rows) {
    const uint32_t pos0 = SLICE_POS0;
    ds4_session *m = r->m;
    uint64_t lower = 0, back = 0;
    if (!slice_export(r, helper, k, pos0, rows, &r->blob, &r->blob_cap, &lower)) return false;
    if (ds4_session_helper_lower_bytes(m, k, pos0, rows) != lower) {
        snprintf(r->why, sizeof(r->why), "the main session sizes the hand-back at %llu bytes, the helper at %llu",
                 (unsigned long long)ds4_session_helper_lower_bytes(m, k, pos0, rows), (unsigned long long)lower);
        return false;
    }
    if (ds4_session_helper_import_lower(m, k, pos0, rows, r->blob, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the import failed: %s", r->err);
        return false;
    }
    uint64_t changed[SLICE_MAX_TENSORS], first[SLICE_MAX_TENSORS];
    if (!slice_scan_list(&r->mg, SLICE_POISON, changed, first)) {
        snprintf(r->why, sizeof(r->why), "guard state could not be read");
        return false;
    }
    for (uint32_t i = 0; i < r->mg.n; i++) {
        if (changed[i]) {
            snprintf(r->why, sizeof(r->why), "the import wrote %llu bytes into %s, which it does not hand back "
                     "(first at byte %llu)", (unsigned long long)changed[i], r->mg.name[i],
                     (unsigned long long)first[i]);
            return false;
        }
    }
    if (!slice_scan_list(&r->mh, SLICE_POISON, changed, first)) {
        snprintf(r->why, sizeof(r->why), "handed state could not be read");
        return false;
    }
    uint64_t written = 0;
    for (uint32_t i = 0; i < r->mh.n; i++) written += changed[i];
    const uint64_t bound = r->f->bound(m, k, pos0, rows, lower);
    if (!written || written > bound) {
        snprintf(r->why, sizeof(r->why), "the import changed %llu bytes of layers 0:%u's state; its %llu-byte "
                 "hand-back may change at most %llu", (unsigned long long)written, k - 1u,
                 (unsigned long long)lower, (unsigned long long)bound);
        return false;
    }
    if (!slice_grow(&r->back, &r->back_cap, lower) ||
        ds4_session_helper_export_lower(m, k, pos0, rows, r->back, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the main session's state could not be read back: %s", r->err);
        return false;
    }
    back = lower;
    if (memcmp(r->blob, r->back, (size_t)back) != 0) {
        for (uint64_t i = 0; i < back; i++) {
            if (r->blob[i] != r->back[i]) {
                snprintf(r->why, sizeof(r->why), "the main session reads back byte %llu of %llu differently from what "
                         "it imported", (unsigned long long)i, (unsigned long long)back);
                return false;
            }
        }
    }
    return true;
}

static bool slice_mask(slice_run *r, uint32_t positions) {
    ds4_session_helper_carry_mask(r->m, positions);
    return !r->f->mask || r->f->mask(r->m, positions, r->why, sizeof(r->why));
}

static bool slice_pieces(slice_run *r, ds4_session *helper, uint32_t k, uint32_t upto) {
    ds4_session *m = r->m;
    const uint32_t last = ds4_model_normal_layer_count() - 1u;
    uint32_t done = SLICE_POS0, pass_pos = 0, pass_rows = 0, piece = 0, off = 0;
    bool wide = false, suffix = false;
    while (done < upto) {
        if (!pass_rows) {
            pass_pos = done;
            pass_rows = ds4_session_helper_rows(m, done, upto);
            if (!pass_rows) break;
            ds4_session_helper_shape(m, done, pass_rows, &piece, &wide, &suffix);
            if (!piece || piece > pass_rows) piece = pass_rows;
            off = 0;
        }
        const uint32_t rows = pass_rows - off < piece ? pass_rows - off : piece;
        uint64_t lower = 0;
        if (done + rows == upto) {
            if (!off && !slice_at_boundary(r, done)) return false;
            if (!slice_export(r, helper, k, done, rows, &r->carried, &r->carried_cap, &lower)) return false;
            r->carried_at = done;
            r->carried_rows = rows;
            r->carried_bytes = lower;
            ds4_session_helper_carry(m, done, rows, k, r->hidden, false, r->carried);
            ds4_session_helper_shape_set(m, pass_pos, piece, wide, suffix);
            if (!slice_mask(r, pass_pos + pass_rows)) return false;
            ds4_session_helper_carry_pass(m, pass_pos, pass_rows, piece);
            r->carried_pieces++;
            return true;
        }
        if (!slice_export(r, helper, k, done, rows, &r->blob, &r->blob_cap, &lower)) return false;
        if (ds4_session_helper_import_lower(m, k, done, rows, r->blob, r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "the import of rows %u..%u failed: %s", done, done + rows, r->err);
            return false;
        }
        ds4_session_helper_shape_set(m, pass_pos, piece, wide, suffix);
        if (!slice_mask(r, pass_pos + pass_rows)) return false;
        ds4_session_slice_rows_halves(m, false, false);
        ds4_session_slice_next_token(m, done + rows < upto ? r->tokens[done + rows] : -1);
        if (ds4_session_eval_layer_slice(m, r->tokens + done, rows, done, k, last, r->hidden, NULL, false, NULL,
                                         r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "layers %u:%u over rows %u..%u failed: %s", k, last, done, done + rows,
                     r->err);
            return false;
        }
        r->pieces++;
        done += rows;
        off += rows;
        if (off == pass_rows) {
            if (ds4_session_helper_pass_end(m, pass_pos, pass_rows, r->err, sizeof(r->err)) != 0) {
                snprintf(r->why, sizeof(r->why), "the pass of rows %u..%u did not end: %s", pass_pos,
                         pass_pos + pass_rows, r->err);
                return false;
            }
            r->pass_ends++;
            if (!slice_at_boundary(r, done)) return false;
            pass_rows = 0;
            off = 0;
        }
    }
    return true;
}

static uint32_t slice_chunk_rows(uint32_t at, uint32_t upto, uint32_t chunk, bool carry) {
    if (at + chunk < upto) return chunk;
    const uint32_t rows = upto > at ? upto - at : 0u;
    return carry && rows >= SLICE_CARRY_MIN ? rows : 0u;
}

static bool slice_chunks(slice_run *r, ds4_session *helper, uint32_t k, uint32_t upto) {
    ds4_session *m = r->m;
    const uint32_t last = ds4_model_normal_layer_count() - 1u;
    const uint32_t chunk = (uint32_t)ds4_session_prefill_chunk(m);
    const bool carry = ds4_session_helper_can_carry(m);
    uint32_t done = SLICE_POS0;
    for (uint32_t rows = slice_chunk_rows(done, upto, chunk, carry); rows;
         rows = slice_chunk_rows(done, upto, chunk, carry)) {
        uint64_t lower = 0;
        if (done + rows == upto) {
            if (!slice_export(r, helper, k, done, rows, &r->carried, &r->carried_cap, &lower)) return false;
            ds4_session_helper_carry(m, done, rows, k, r->hidden, false, r->carried);
            r->carried_at = done;
            r->carried_rows = rows;
            r->carried_bytes = lower;
            r->carried_pieces++;
            return true;
        }
        if (!slice_export(r, helper, k, done, rows, &r->blob, &r->blob_cap, &lower)) return false;
        if (ds4_session_helper_import_lower(m, k, done, rows, r->blob, r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "the import of rows %u..%u failed: %s", done, done + rows, r->err);
            return false;
        }
        ds4_session_slice_rows_halves(m, false, false);
        ds4_session_slice_next_token(m, done + rows < upto ? r->tokens[done + rows] : -1);
        if (ds4_session_eval_layer_slice(m, r->tokens + done, rows, done, k, last, r->hidden, NULL, false, NULL,
                                         r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "layers %u:%u over rows %u..%u failed: %s", k, last, done, done + rows,
                     r->err);
            return false;
        }
        r->pieces++;
        done += rows;
        if (!slice_at_boundary(r, done)) return false;
    }
    return true;
}

static bool slice_seat(slice_run *r, ds4_session *helper, uint32_t k, uint32_t pos) {
    const uint64_t tail = ds4_session_helper_seat_bytes(r->m, pos, pos);
    if (!tail || !slice_grow(&r->back, &r->back_cap, tail) ||
        ds4_session_helper_export_seat(r->m, pos, pos, r->back, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the main session's seat at %u could not be exported (%llu bytes): %s", pos,
                 (unsigned long long)tail, r->err);
        return false;
    }
    r->f->place(helper, pos);
    helper->checkpoint.len = 0;
    for (uint32_t i = 0; i < pos; i++) token_vec_push(&helper->checkpoint, r->tokens[i]);
    helper->checkpoint_valid = true;
    if (!r->f->seat_check(r->m, helper, k, true, r->why, sizeof(r->why))) return false;
    if (ds4_session_helper_seat(helper, r->tokens, k, pos, pos, NULL, r->back, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the helper did not take the main session's seat at %u: %s", pos, r->err);
        return false;
    }
    if (!helper->checkpoint_valid || (uint32_t)helper->checkpoint.len != pos) {
        snprintf(r->why, sizeof(r->why), "the seated helper holds %d tokens, not %u", helper->checkpoint.len, pos);
        return false;
    }
    return r->f->seat_check(r->m, helper, k, false, r->why, sizeof(r->why));
}

static bool slice_prepare_lists(slice_run *r, ds4_session *helper, uint32_t k) {
    r->hh.n = r->hg.n = r->mh.n = r->mg.n = 0;
    r->f->lists(helper, k, &r->hh, &r->hg);
    r->f->lists(r->m, k, &r->mh, &r->mg);
    if (!r->hh.n || !r->mh.n) {
        snprintf(r->why, sizeof(r->why), "no state of layers 0:%u to hand back (helper %u tensors, main %u)",
                 k - 1u, r->hh.n, r->mh.n);
        return false;
    }
    return true;
}

static bool slice_fill_helper(slice_run *r, ds4_session *helper, uint32_t k, uint32_t rows) {
    if (!ds4_gpu_wait_committed() || !slice_fill_list(&r->hh, k * 131u + rows, false) ||
        (r->f->fill && !r->f->fill(helper, k, k * 131u + rows))) {
        snprintf(r->why, sizeof(r->why), "the helper's state could not be written");
        return false;
    }
    return true;
}

static bool slice_case(slice_run *r, ds4_session *helper, uint32_t k, uint32_t rows, bool do_probe, bool do_gpu) {
    const uint32_t upto = SLICE_POS0 + rows;
    const uint32_t cap = (uint32_t)ds4_session_prefill_chunk(r->m);
    const uint32_t piece = rows < cap ? rows : cap;
    bool filled = false;
    if (do_probe) {
        if (!slice_fill_helper(r, helper, k, rows)) return false;
        filled = true;
        if (!slice_place(r, SLICE_POS0)) {
            snprintf(r->why, sizeof(r->why), "the main session could not be reset: %s", r->err);
            return false;
        }
        if (!slice_fill_list(&r->mh, 0, true) || !slice_fill_list(&r->mg, 0, true)) {
            snprintf(r->why, sizeof(r->why), "the main session's state could not be poisoned");
            return false;
        }
        if (!slice_probe(r, helper, k, piece)) return false;
    }
    if (r->f->mask) {
        if (!do_probe && !slice_place(r, SLICE_POS0)) {
            snprintf(r->why, sizeof(r->why), "the main session could not be reset: %s", r->err);
            return false;
        }
        ds4_session_helper_shape_set(r->m, SLICE_POS0, piece, false, false);
        if (!slice_mask(r, upto)) return false;
    }
    if (!do_gpu) return true;
    if (!filled && !slice_fill_helper(r, helper, k, rows)) return false;
    if (!slice_place(r, SLICE_POS0)) {
        snprintf(r->why, sizeof(r->why), "the main session could not be reset: %s", r->err);
        return false;
    }
    r->carried_rows = 0;
    const bool chunked = !ds4_session_helper_pieces(r->m);
    const bool ok = chunked ? slice_chunks(r, helper, k, upto) : slice_pieces(r, helper, k, upto);
    if (!ok) return false;
    ds4_tokens prompt = {.v = r->tokens, .len = (int)upto};
    if (g_ds4_family->prefill(r->m, &prompt, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the prefill that takes the carried piece and the rest failed: %s", r->err);
        return false;
    }
    if (r->carried_rows) {
        if (!slice_grow(&r->back, &r->back_cap, r->carried_bytes) ||
            ds4_session_helper_export_lower(r->m, k, r->carried_at, r->carried_rows, r->back, r->err,
                                            sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "the carried rows %u..%u could not be read back: %s", r->carried_at,
                     r->carried_at + r->carried_rows, r->err);
            return false;
        }
        const uint64_t tail = r->f->carried_tail ? r->f->carried_tail(k, r->carried_rows) : 0u;
        if (tail > r->carried_bytes || memcmp(r->back, r->carried, (size_t)(r->carried_bytes - tail))) {
            snprintf(r->why, sizeof(r->why), "the prefill did not take the carried rows %u..%u: layers 0:%u hold "
                     "other state there than the helper handed back", r->carried_at,
                     r->carried_at + r->carried_rows, k - 1u);
            return false;
        }
    }
    if (!slice_at_boundary(r, upto)) return false;
    return !r->f->seat_check || slice_seat(r, helper, k, upto);
}

static bool slice_restart_matches(slice_run *r, ds4_session *helper, uint32_t k) {
    const uint32_t rows = 2;
    const int *tokens = r->tokens, *old = tokens + 2u * rows;
    float *got = r->hidden, *want = got + rows * r->width;
    if (ds4_session_helper_restart(helper, r->err, sizeof(r->err)) != 0 ||
        ds4_session_eval_layer_slice(helper, tokens, rows, 0, 0, k - 1u, NULL, got, false, NULL,
                                     r->err, sizeof(r->err)) != 0 ||
        ds4_session_eval_layer_slice(helper, tokens + rows, rows, rows, 0, k - 1u, NULL, want, false, NULL,
                                     r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the fresh helper failed: %s", r->err);
        return false;
    }
    const char *const cases[] = {"valid helper", "invalid direct with tokens", "invalid direct with no tokens",
                                 "invalid helper with no tokens"};
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        if (ds4_session_helper_restart(helper, r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "could not prepare the old prompt: %s", r->err);
            return false;
        }
        ds4_session_helper_read_ahead(helper, 0, old, rows, rows);
        if (ds4_session_eval_layer_slice(helper, old, rows, 0, 0, k - 1u, NULL, got, false, NULL,
                                         r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "the old prompt failed: %s", r->err);
            return false;
        }
        if (i == 1) {
            if (ds4_session_eval_layer_slice(helper, old + rows, rows, rows, 0, k, NULL, got, false, NULL,
                                             r->err, sizeof(r->err)) == 0 ||
                ds4_session_checkpoint_valid(helper) || ds4_session_pos(helper) != (int)rows) {
                snprintf(r->why, sizeof(r->why), "a wrong layer range did not invalidate the live helper cursor");
                return false;
            }
        } else if (i >= 2) {
            ds4_session_invalidate(helper);
            if (ds4_session_checkpoint_valid(helper) || ds4_session_pos(helper) != 0) {
                snprintf(r->why, sizeof(r->why), "invalidation did not clear the helper cursor");
                return false;
            }
        }
        const uint32_t refused_at = i == 0 ? 0u : rows;
        if (ds4_session_eval_layer_slice(helper, tokens, rows, refused_at, 0, k - 1u, NULL, got, false, NULL,
                                         r->err, sizeof(r->err)) == 0) {
            snprintf(r->why, sizeof(r->why), "%s accepted an unexpected position %u", cases[i], refused_at);
            return false;
        }
        r->err[0] = '\0';
        if ((i == 0 || i == 3) && ds4_session_helper_restart(helper, r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "%s could not restart: %s", cases[i], r->err);
            return false;
        }
        if (ds4_session_eval_layer_slice(helper, tokens, rows, 0, 0, k - 1u, NULL, got, false, NULL,
                                         r->err, sizeof(r->err)) != 0 ||
            ds4_session_eval_layer_slice(helper, tokens + rows, rows, rows, 0, k - 1u, NULL, got, false, NULL,
                                         r->err, sizeof(r->err)) != 0) {
            snprintf(r->why, sizeof(r->why), "%s failed while restarting or continuing: %s", cases[i], r->err);
            return false;
        }
        if (helper->checkpoint.len != (int)(2u * rows) ||
            memcmp(helper->checkpoint.v, tokens, 2u * rows * sizeof(*tokens)) ||
            memcmp(got, want, (size_t)(rows * r->width * sizeof(*got)))) {
            snprintf(r->why, sizeof(r->why), "%s continued with a different timeline or hidden rows", cases[i]);
            return false;
        }
    }
    slice_hidden(r->hidden, 2u * rows, r->width);
    if (ds4_session_helper_restart(helper, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the helper could not be reset for the hand-back cases: %s", r->err);
        return false;
    }
    return true;
}

typedef struct {
    slice_run *run;
    ds4_session *helper;
    uint32_t first;
    bool evaluated;
} slice_restart_leader_probe;

static int slice_restart_leader_advance(void *ud, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                                        char *err, size_t errlen) {
    slice_restart_leader_probe *p = ud;
    slice_run *r = p->run;
    ds4_session *helper = p->helper;
    const uint32_t rows = 2u, first = p->first, last = ds4_model_normal_layer_count() - 1u;
    uint64_t bytes;
    if (chunk < rows || upto <= rows) return 1;
    if (ds4_session_helper_pieces(s)) {
        uint32_t piece;
        bool wide, suffix;
        ds4_session_helper_shape(s, 0, rows, &piece, &wide, &suffix);
        ds4_session_helper_shape_set(helper, 0, piece, wide, suffix);
        ds4_session_helper_shape_set(s, 0, piece, wide, suffix);
    }
    if (ds4_session_eval_layer_slice(helper, tokens, rows, 0, 0, first - 1u, NULL, r->hidden, false, NULL,
                                     err, errlen) != 0) {
        snprintf(r->why, sizeof(r->why), "the new prompt's lower slice failed: %s", err);
        return 1;
    }
    if (!slice_export(r, helper, first, 0, rows, &r->blob, &r->blob_cap, &bytes)) return 1;
    ds4_session_helper_carry_mask(s, rows);
    if (ds4_session_helper_import_lower(s, first, 0, rows, r->blob, err, errlen) != 0 ||
        ds4_session_eval_layer_slice(s, tokens, rows, 0, first, last, r->hidden, NULL, false, NULL, err, errlen) != 0) {
        snprintf(r->why, sizeof(r->why), "the reused leader could not run the new prompt's first upper slice: %s", err);
        return 1;
    }
    p->evaluated = true;
    return 0;
}

static bool slice_restart_leader(slice_run *r, ds4_session *helper, uint32_t k) {
    const int chunk = ds4_session_prefill_chunk(r->m);
    if (chunk < 2 || (uint32_t)chunk >= SLICE_POS0 + SLICE_MAX_ROWS) {
        snprintf(r->why, sizeof(r->why), "prefill chunk %d cannot use the assisted-restart prompt", chunk);
        return false;
    }
    const ds4_tokens old = {.v = r->tokens + 4, .len = 2};
    if (ds4_session_sync(r->m, &old, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the reused leader's old prompt failed: %s", r->err);
        return false;
    }
    ds4_session_invalidate(r->m);
    const ds4_tokens prompt = {.v = r->tokens, .len = chunk + 1};
    slice_restart_leader_probe p = {.run = r, .helper = helper, .first = k};
    ds4_engine_set_prefill_helper(r->e, slice_restart_leader_advance, &p);
    ds4_session_sync_helped(r->m, &prompt);
    ds4_engine_set_prefill_helper(r->e, NULL, NULL);
    if (!p.evaluated || !ds4_session_checkpoint_valid(r->m) || ds4_session_pos(r->m) != 2 ||
        memcmp(ds4_session_tokens(r->m)->v, prompt.v, 2u * sizeof(*prompt.v))) {
        if (!r->why[0]) snprintf(r->why, sizeof(r->why), "the reused leader did not take the new prompt's first piece");
        return false;
    }
    ds4_session_helper_shape_clear(helper);
    slice_hidden(r->hidden, 2u, r->width);
    if (ds4_session_helper_restart(helper, r->err, sizeof(r->err)) != 0) {
        snprintf(r->why, sizeof(r->why), "the helper could not be reset for the hand-back cases: %s", r->err);
        return false;
    }
    return true;
}

static bool slice_chain_sync_check(slice_run *r, uint32_t k1, uint32_t k2);

static int slice_family_run(const slice_family *f, ds4_engine *e, uint32_t k_first, uint32_t k_last) {
    slice_run *r = calloc(1, sizeof(*r));
    bool *gpu_cut = NULL;
    int rc = 1;
    if (!r) return 1;
    if (!slice_host_selftest(r->why, sizeof(r->why))) {
        printf("FAIL %s slice selftest: %s\n", f->name, r->why);
        goto done;
    }
    r->e = e;
    r->f = f;
    r->width = ds4_engine_hidden_f32_values(e);
    r->tokens = malloc((SLICE_POS0 + SLICE_MAX_ROWS) * sizeof(int));
    r->hidden = malloc((size_t)(SLICE_MAX_ROWS * r->width * sizeof(float)));
    gpu_cut = k_last >= k_first ? calloc((size_t)(k_last - k_first + 1u), sizeof(bool)) : NULL;
    if (!r->tokens || !r->hidden || !gpu_cut) {
        printf("FAIL %s slice: out of memory for the prompt and its hidden rows\n", f->name);
        goto done;
    }
    const char *full_env = getenv("DS4_SLICE_FULL_GPU");
    const bool full_gpu = full_env && full_env[0] && strcmp(full_env, "0") != 0;
    slice_select_gpu_cuts(f, k_first, k_last, full_gpu, gpu_cut);
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < SLICE_POS0 + SLICE_MAX_ROWS; i++) {
        h ^= i;
        h *= 16777619u;
        r->tokens[i] = 1000 + (int)(h % (uint32_t)(DS4_N_VOCAB / 2));
    }
    slice_hidden(r->hidden, SLICE_MAX_ROWS, r->width);
    if (ds4_session_create(&r->m, e, (int)SLICE_CTX) != 0) {
        printf("FAIL %s slice: the main session at ctx %u could not be made\n", f->name, SLICE_CTX);
        goto done;
    }
    if (f->made && !f->made(r->m, r->why, sizeof(r->why))) {
        printf("FAIL %s slice: main session: %s\n", f->name, r->why);
        goto done;
    }
    const uint32_t cap = (uint32_t)ds4_session_prefill_chunk(r->m);
    uint32_t probe_cases = 0, gpu_cases = 0, gpu_cuts = 0;
    for (uint32_t k = k_first; k <= k_last; k++) {
        ds4_session *helper = slice_helper(e, k);
        if (!helper) {
            printf("FAIL %s slice K=%u: the helper's session of layers 0:%u could not be made at ctx %u\n",
                   f->name, k, k - 1u, SLICE_CTX);
            goto done;
        }
        if (f->made && !f->made(helper, r->why, sizeof(r->why))) {
            printf("FAIL %s slice K=%u: helper session: %s\n", f->name, k, r->why);
            ds4_session_free(helper);
            goto done;
        }
        if (k == k_first && (!slice_restart_matches(r, helper, k) || !slice_restart_leader(r, helper, k))) {
            printf("FAIL %s slice restart K=%u: %s\n", f->name, k, r->why);
            ds4_session_free(helper);
            goto done;
        }
        if (!slice_prepare_lists(r, helper, k)) {
            printf("FAIL %s slice K=%u: %s\n", f->name, k, r->why);
            ds4_session_free(helper);
            goto done;
        }
        const bool run_gpu = gpu_cut[k - k_first];
        r->pieces = r->carried_pieces = r->pass_ends = 0;
        uint32_t probed_pieces = 0, prev_piece = 0;
        for (size_t i = 0; i < sizeof(slice_piece_rows) / sizeof(*slice_piece_rows); i++) {
            const uint32_t rows = slice_piece_rows[i];
            const uint32_t piece = rows < cap ? rows : cap;
            const bool do_probe = piece != prev_piece;
            if (!slice_case(r, helper, k, rows, do_probe, run_gpu)) {
                printf("FAIL %s slice K=%u rows=%u at position %u: %s\n", f->name, k, rows, SLICE_POS0, r->why);
                ds4_session_free(helper);
                goto done;
            }
            if (do_probe) {
                prev_piece = piece;
                probed_pieces++;
                probe_cases++;
            }
            if (run_gpu) gpu_cases++;
        }
        ds4_session_free(helper);
        if (run_gpu) {
            gpu_cuts++;
            printf("%s slice K=%u: %u distinct probe pieces (at most %d a piece) imported on poisoned state with "
                   "every guard byte intact; passes to 1, 8191, 8192 and 8193 rows: %u pieces run, %u carried, "
                   "%u pass ends, the graph whole after each: PASS\n",
                   f->name, k, probed_pieces, (int)cap, r->pieces, r->carried_pieces, r->pass_ends);
        } else {
            printf("%s slice K=%u: %u distinct probe pieces (at most %d a piece) imported on poisoned state with "
                   "every guard byte intact: PASS\n", f->name, k, probed_pieces, (int)cap);
        }
        fflush(stdout);
    }
    printf("%s Co-Prefill slices: K %u..%u, %u probe cases, %u GPU cases (%u GPU cuts) at ctx %u: PASS\n",
           f->name, k_first, k_last, probe_cases, gpu_cases, gpu_cuts, SLICE_CTX);
    {
        uint32_t k1 = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41 ? 2u : k_first;
        uint32_t k2 = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41 ? 8u : (k1 + 1u <= k_last ? k1 + 1u : 0u);
        if (k2 > k1 && k2 <= k_last) {
            ds4_session *h1 = slice_helper_range(e, 0u, k1);
            ds4_session *h2 = slice_helper_range(e, k1, k2);
            const uint32_t rows = 32u < cap ? 32u : cap;
            const uint32_t upper_last = ds4_model_normal_layer_count() - 1u;
            if (!h1 || !h2 || (f->made && (!f->made(h1, r->why, sizeof(r->why)) || !f->made(h2, r->why, sizeof(r->why))))) {
                printf("FAIL %s 3-Mac Co-Prefill range helpers [0:%u, %u:%u]: %s\n",
                       f->name, k1 - 1u, k1, k2 - 1u, r->why[0] ? r->why : "helper creation failed");
                ds4_session_free(h1);
                ds4_session_free(h2);
                goto done;
            }
            float *mid1 = malloc((size_t)rows * r->width * sizeof(float));
            float *mid2 = malloc((size_t)rows * r->width * sizeof(float));
            bool ok_range = mid1 != NULL && mid2 != NULL &&
                ds4_session_stage_reset(r->m, r->err, sizeof(r->err)) == 0 &&
                ds4_session_stage_reset(h1, r->err, sizeof(r->err)) == 0 &&
                ds4_session_stage_reset(h2, r->err, sizeof(r->err)) == 0;
            for (uint32_t step = 0u; ok_range && step < 2u; step++) {
                const uint32_t p0 = step * rows;
                if (ds4_session_helper_pieces(r->m)) {
                    uint32_t piece = rows;
                    bool wide = false, suffix = false;
                    ds4_session_helper_shape(r->m, 2u * rows, rows, &piece, &wide, &suffix);
                    ds4_session_helper_shape_set(h1, p0, piece, wide, suffix);
                    ds4_session_helper_shape_set(h2, p0, piece, wide, suffix);
                    ds4_session_helper_shape_set(r->m, p0, piece, wide, suffix);
                }
                const uint64_t b1 = ds4_session_helper_range_bytes(h1, 0u, k1, p0, rows);
                const uint64_t b2 = ds4_session_helper_range_bytes(h2, k1, k2, p0, rows);
                const uint64_t bm1 = ds4_session_helper_range_bytes(r->m, 0u, k1, p0, rows);
                const uint64_t bm2 = ds4_session_helper_range_bytes(r->m, k1, k2, p0, rows);
                uint8_t *buf1 = b1 ? malloc((size_t)b1) : NULL;
                uint8_t *buf2 = b2 ? malloc((size_t)b2) : NULL;
                uint8_t *back1 = b1 ? malloc((size_t)b1) : NULL;
                uint8_t *back2 = b2 ? malloc((size_t)b2) : NULL;
                ok_range = b1 > 0u && b2 > 0u && b1 == bm1 && b2 == bm2 &&
                    buf1 && buf2 && back1 && back2 &&
                    ds4_session_eval_layer_slice(h1, r->tokens + p0, rows, p0, 0u, k1 - 1u,
                                                 NULL, mid1, false, NULL, r->err, sizeof(r->err)) == 0 &&
                    ds4_session_eval_layer_slice(h2, r->tokens + p0, rows, p0, k1, k2 - 1u,
                                                 mid1, mid2, false, NULL, r->err, sizeof(r->err)) == 0 &&
                    ds4_session_helper_export_range(h1, 0u, k1, p0, rows, buf1, r->err, sizeof(r->err)) == 0 &&
                    ds4_session_helper_export_range(h2, k1, k2, p0, rows, buf2, r->err, sizeof(r->err)) == 0;
                bool nz1 = false, nz2 = false;
                for (uint64_t bi = 0; ok_range && bi < b1; bi++) if (buf1[bi] != 0u) { nz1 = true; break; }
                for (uint64_t bi = 0; ok_range && bi < b2; bi++) if (buf2[bi] != 0u) { nz2 = true; break; }
                if (ok_range && (!nz1 || !nz2)) {
                    snprintf(r->err, sizeof(r->err), "exported helper range state at pos0=%u was all zero", p0);
                    ok_range = false;
                }
                if (ok_range) {
                    memset(back1, 0xa5, (size_t)b1);
                    memset(back2, 0x5a, (size_t)b2);
                    ds4_session_helper_carry_mask(r->m, rows);
                    ok_range =
                        ds4_session_helper_import_range(r->m, k1, k2, p0, rows, buf2, r->err, sizeof(r->err)) == 0 &&
                        ds4_session_helper_import_range(r->m, 0u, k1, p0, rows, buf1, r->err, sizeof(r->err)) == 0 &&
                        ds4_session_eval_layer_slice(r->m, r->tokens + p0, rows, p0, k2, upper_last,
                                                     mid2, NULL, false, NULL, r->err, sizeof(r->err)) == 0 &&
                        ds4_session_helper_export_range(r->m, 0u, k1, p0, rows, back1, r->err, sizeof(r->err)) == 0 &&
                        ds4_session_helper_export_range(r->m, k1, k2, p0, rows, back2, r->err, sizeof(r->err)) == 0 &&
                        memcmp(buf1, back1, (size_t)b1) == 0 &&
                        memcmp(buf2, back2, (size_t)b2) == 0;
                }
                free(buf1);
                free(buf2);
                free(back1);
                free(back2);
            }
            ds4_session_helper_shape_clear(r->m);
            ds4_session_helper_shape_clear(h1);
            ds4_session_helper_shape_clear(h2);
            free(mid1);
            free(mid2);
            ds4_session_free(h1);
            ds4_session_free(h2);
            if (!ok_range) {
                printf("FAIL %s 3-Mac Co-Prefill range hand-back [0:%u, %u:%u]: %s\n",
                       f->name, k1 - 1u, k1, k2 - 1u, r->err);
                goto done;
            }
            printf("%s 3-Mac Co-Prefill range hand-back [0:%u, %u:%u] (pos0=0 & %u, non-zero forward): PASS\n",
                   f->name, k1 - 1u, k1, k2 - 1u, rows);
            const uint32_t ck2 = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_DEEPSEEK41 ? 15u : k2;
            if (!slice_chain_sync_check(r, k1, ck2)) {
                printf("FAIL %s 3-Mac Co-Prefill chain sync [0:%u, %u:%u]: %s\n",
                       f->name, k1 - 1u, k1, ck2 - 1u, r->err);
                goto done;
            }
            printf("%s 3-Mac Co-Prefill chain sync [0:%u, %u:%u] (end-to-end logits & seat): PASS\n",
                   f->name, k1 - 1u, k1, ck2 - 1u);
        }
    }
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_session_free(r->m);
    free(gpu_cut);
    free(r->tokens);
    free(r->hidden);
    free(r->blob);
    free(r->back);
    free(r->carried);
    free(r);
    return rc;
}

typedef struct {
    ds4_engine *e;
    ds4_session *hs;
    ds4_helper_options opt;
    int lfd;
} slice_chain_srv;

static void *slice_chain_srv_main(void *arg) {
    slice_chain_srv *srv = arg;
    int cfd = -1;
    do { cfd = accept(srv->lfd, NULL, NULL); } while (cfd < 0 && errno == EINTR);
    if (cfd >= 0) {
        ds4_helper_serve_connection(srv->e, srv->hs, cfd, &srv->opt);
        close(cfd);
    }
    return NULL;
}

static int slice_chain_listen_local(int *port_out) {
    const int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    socklen_t slen = sizeof(sin);
    if (bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) != 0 ||
        listen(lfd, 2) != 0 ||
        getsockname(lfd, (struct sockaddr *)&sin, &slen) != 0) {
        close(lfd);
        return -1;
    }
    *port_out = (int)ntohs(sin.sin_port);
    return lfd;
}

static int slice_chain_prefill_cb(void *ud, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                                  char *err, size_t errlen) {
    return ds4_helper_chain_advance(ud, s, tokens, upto, chunk, err, errlen);
}

static bool slice_chain_sync_check(slice_run *r, uint32_t k1, uint32_t k2) {
    ds4_engine *e = r->e;
    const int vocab = ds4_engine_vocab_size(e);
    const size_t vbytes = (size_t)vocab * sizeof(float);
    const bool pieces = ds4_session_helper_pieces(r->m);
    const uint32_t n1 = pieces ? 68u : 600u;
    const uint32_t n2 = pieces ? 140u : 0u;
    float *want1 = malloc(vbytes), *want2 = n2 ? malloc(vbytes) : NULL, *got = malloc(vbytes);
    int top1 = -1, top2 = -1;
    bool ok = vocab > 0 && want1 && (!n2 || want2) && got;
    if (!ok) {
        snprintf(r->err, sizeof(r->err), "out of memory for 3-Mac Co-Prefill logits check");
        free(want1);
        free(want2);
        free(got);
        return false;
    }
    if (pieces) {
        ds4_session *alone = NULL;
        ds4_engine_set_prefill_helper(e, NULL, NULL);
        const ds4_tokens p1 = { .v = r->tokens, .len = (int)n1 };
        ok = ds4_session_create(&alone, e, (int)SLICE_CTX) == 0 &&
             ds4_session_sync(alone, &p1, r->err, sizeof(r->err)) == 0 &&
             ds4_session_copy_logits(alone, want1, vocab) == vocab &&
             (top1 = ds4_session_argmax(alone)) >= 0;
        if (ok && n2) {
            r->tokens[n1] = top1;
            const ds4_tokens p2 = { .v = r->tokens, .len = (int)n2 };
            ok = ds4_session_eval(alone, top1, r->err, sizeof(r->err)) == 0 &&
                 ds4_session_sync(alone, &p2, r->err, sizeof(r->err)) == 0 &&
                 ds4_session_copy_logits(alone, want2, vocab) == vocab &&
                 (top2 = ds4_session_argmax(alone)) >= 0;
        }
        ds4_session_free(alone);
        if (!ok) {
            if (!r->err[0]) snprintf(r->err, sizeof(r->err), "solo reference sync failed");
            free(want1);
            free(want2);
            free(got);
            return false;
        }
    }
    ds4_session *h1 = slice_helper_range(e, 0u, k1);
    ds4_session *h2 = slice_helper_range(e, k1, k2);
    int port1 = 0, port2 = 0;
    const int lfd1 = h1 && h2 ? slice_chain_listen_local(&port1) : -1;
    const int lfd2 = lfd1 >= 0 ? slice_chain_listen_local(&port2) : -1;
    if (!h1 || !h2 || lfd1 < 0 || lfd2 < 0) {
        snprintf(r->err, sizeof(r->err), "helper sessions or loopback listeners failed");
        if (lfd1 >= 0) close(lfd1);
        if (lfd2 >= 0) close(lfd2);
        ds4_session_free(h1);
        ds4_session_free(h2);
        free(want1);
        free(want2);
        free(got);
        return false;
    }
    const ds4_helper_options opts[2] = {
        { .host = "127.0.0.1", .port = port1, .layer_start = 0u, .first = k1,
          .transport = DS4_TP_TRANSPORT_TCP, .ctx_size = (int)SLICE_CTX },
        { .host = "127.0.0.1", .port = port2, .layer_start = k1, .first = k2,
          .transport = DS4_TP_TRANSPORT_TCP, .ctx_size = (int)SLICE_CTX },
    };
    slice_chain_srv srv1 = { .e = e, .hs = h1, .opt = opts[0], .lfd = lfd1 };
    slice_chain_srv srv2 = { .e = e, .hs = h2, .opt = opts[1], .lfd = lfd2 };
    pthread_t th1, th2;
    const bool t1_ok = pthread_create(&th1, NULL, slice_chain_srv_main, &srv1) == 0;
    const bool t2_ok = t1_ok && pthread_create(&th2, NULL, slice_chain_srv_main, &srv2) == 0;
    ds4_helper_chain *chain = NULL;
    ok = t2_ok && ds4_helper_chain_connect(&chain, e, opts, 2u, r->err, sizeof(r->err)) == 0 &&
         ds4_helper_chain_health_check(chain);
    if (ok && pieces) {
        const ds4_tokens p1 = { .v = r->tokens, .len = (int)n1 };
        const ds4_tokens p2 = { .v = r->tokens, .len = (int)n2 };
        ds4_session_invalidate(r->m);
        ds4_engine_set_prefill_helper(e, slice_chain_prefill_cb, chain);
        ok = ds4_session_sync(r->m, &p1, r->err, sizeof(r->err)) == 0 &&
             !r->m->logits_behind &&
             ds4_session_copy_logits(r->m, got, vocab) == vocab &&
             ds4_session_argmax(r->m) == top1 &&
             memcmp(got, want1, vbytes) == 0;
        if (!ok && !r->err[0])
            snprintf(r->err, sizeof(r->err), "turn-1 2-helper sync missed logits or diverged from solo");
        if (ok && n2) {
            ok = ds4_session_eval(r->m, top1, r->err, sizeof(r->err)) == 0 &&
                 ds4_session_sync(r->m, &p2, r->err, sizeof(r->err)) == 0 &&
                 !r->m->logits_behind &&
                 ds4_session_copy_logits(r->m, got, vocab) == vocab &&
                 ds4_session_argmax(r->m) == top2 &&
                 memcmp(got, want2, vbytes) == 0;
            if (!ok && !r->err[0])
                snprintf(r->err, sizeof(r->err), "turn-2 2-helper sync after seat missed logits or diverged from solo");
        }
        ds4_engine_set_prefill_helper(e, NULL, NULL);
    } else if (ok) {
        const ds4_tokens p1 = { .v = r->tokens, .len = (int)n1 };
        ds4_session_invalidate(r->m);
        ok = ds4_session_layer_slice_reset(r->m, r->err, sizeof(r->err)) == 0 &&
             ds4_helper_chain_advance(chain, r->m, p1.v, n1, 512u, r->err, sizeof(r->err)) == 0 &&
             ds4_session_pos(r->m) == 512 &&
             g_ds4_family->prefill(r->m, &p1, r->err, sizeof(r->err)) == 0 &&
             ds4_session_pos(r->m) == (int)n1 &&
             !r->m->logits_behind &&
             ds4_session_copy_logits(r->m, got, vocab) == vocab &&
             ds4_session_argmax(r->m) >= 0;
        if (!ok && !r->err[0])
            snprintf(r->err, sizeof(r->err), "2-helper chunked chain sync did not publish final logits");
    }
    ds4_helper_chain_free(chain);
    close(lfd1);
    close(lfd2);
    if (t1_ok) pthread_join(th1, NULL);
    if (t2_ok) pthread_join(th2, NULL);
    ds4_session_free(h1);
    ds4_session_free(h2);
    free(want1);
    free(want2);
    free(got);
    return ok;
}

static ds4_engine *slice_engine(const char *path) {
    ds4_engine *e = NULL;
    ds4_engine_options opt = {.model_path = path, .backend = DS4_BACKEND_METAL,
        .context_size = (int)SLICE_CTX, .power_percent = 100};
    return ds4_engine_open(&e, &opt) == 0 ? e : NULL;
}

typedef struct {
    int calls;
    bool carried;
    uint32_t first;
} slice_helper_probe;

static float slice_probe_hidden[1];
static uint8_t slice_probe_lower[1];

static int slice_probe_helper(void *ud, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk, char *err,
                              size_t errlen) {
    (void)tokens; (void)upto; (void)chunk; (void)err; (void)errlen;
    slice_helper_probe *p = ud;
    p->calls++;
    if (p->first) {
        ds4_session_helper_carry(s, 4u, 1u, p->first, slice_probe_hidden, false, slice_probe_lower);
        p->carried = s->helper_carried.rows != NULL;
    }
    return 0;
}

static bool slice_images_helped(ds4_engine *e, bool helped, char *why, size_t len) {
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, (int)SLICE_CTX) != 0) {
        snprintf(why, len, "the session could not be made");
        return false;
    }
    const uint32_t n = (uint32_t)ds4_session_prefill_chunk(s) + 64u;
    int *toks = malloc((size_t)n * sizeof(int));
    ds4_vision_span span = {.token_start = 8u};
    span.embedding = (ds4_vision_embedding){ calloc((size_t)16u * DS4_N_EMBD, sizeof(float)), 16u, 0u, 8u, 8u, 128u,
                                             128u, 128u, 128u, {0} };
    bool ok = toks && span.embedding.data && n <= SLICE_CTX;
    for (uint32_t i = 0; ok && i < n; i++)
        toks[i] = i - span.token_start < 16u && e->vision_image_token >= 0 ? e->vision_image_token : 1000 + (int)i;
    const ds4_tokens prompt = {.v = toks, .len = (int)n};
    slice_helper_probe text = {0}, image = {0};
    if (ok) {
        ds4_engine_set_prefill_helper(e, slice_probe_helper, &text);
        ds4_session_sync_helped(s, &prompt);
        ds4_session_sync_images_bind(s, &span, 1);
        ds4_engine_set_prefill_helper(e, slice_probe_helper, &image);
        ds4_session_sync_helped(s, &prompt);
        ds4_session_sync_images_bind(s, NULL, 0);
        ds4_engine_set_prefill_helper(e, NULL, NULL);
    }
    if (ok && text.calls != 1) {
        snprintf(why, len, "a text prompt of %u tokens reached the helper %d times, not once", n, text.calls);
        ok = false;
    }
    if (ok && image.calls != (helped ? 1 : 0)) {
        snprintf(why, len, helped ? "an image prompt did not reach the helper"
                                  : "an image prompt was handed to the helper; only HY4-Flash takes image prompts");
        ok = false;
    }
    free(span.embedding.data);
    free(toks);
    ds4_session_free(s);
    return ok;
}

static bool slice_carried_dropped(ds4_engine *e, char *why, size_t len) {
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, (int)SLICE_CTX) != 0) {
        snprintf(why, len, "the session could not be made");
        return false;
    }
    int *toks = malloc((size_t)SLICE_CTX * sizeof(int));
    slice_helper_probe p = {.first = ds4_model_normal_layer_count() / 2u};
    bool ok = toks && p.first > 0u;
    for (uint32_t i = 0; ok && i < SLICE_CTX; i++) toks[i] = 1000 + (int)(i % 997u);
    const ds4_tokens prompt = {.v = toks, .len = (int)SLICE_CTX};
    char err[256] = "";
    if (ok) {
        ds4_engine_set_prefill_helper(e, slice_probe_helper, &p);
        const int rc = ds4_session_sync(s, &prompt, err, sizeof(err));
        ds4_engine_set_prefill_helper(e, NULL, NULL);
        if (rc == 0 || p.calls != 1 || !p.carried) {
            snprintf(why, len, "a prompt as long as the context did not carry rows and then fail (rc %d, %d helper calls, "
                     "carried %d)", rc, p.calls, (int)p.carried);
            ok = false;
        } else if (s->helper_carried.rows || s->helper_carried.lower) {
            snprintf(why, len, "a prefill that failed before its carried chunk (%s) left the helper's rows carried", err);
            ok = false;
        }
    }
    if (ok) {
        ds4_session_helper_carry(s, 4u, 1u, p.first, slice_probe_hidden, false, slice_probe_lower);
        if (!s->helper_carried.rows) {
            snprintf(why, len, "rows could not be carried at layer %u", p.first);
            ok = false;
        } else {
            ds4_session_invalidate(s);
            if (s->helper_carried.rows || s->helper_carried.lower) {
                snprintf(why, len, "a graph reset left the helper's rows carried");
                ok = false;
            }
        }
    }
    free(toks);
    ds4_session_free(s);
    return ok;
}
