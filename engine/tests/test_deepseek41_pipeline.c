#include <unistd.h>
#include "../ds4_unity.c"

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t next_u32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 11);
}

static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static void fill_input(float *rows, uint32_t count) {
    const uint64_t residual = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    for (uint32_t t = 0; t < count; t++) {
        float *row = rows + (uint64_t)t * DS41_HIDDEN_FLOATS;
        for (uint64_t i = 0; i < residual; i++) {
            const float u = (float)(next_u32() % 20001u) / 10000.0f - 1.0f;
            row[i] = bf16_round(u * 0.05f);
        }
        float sum = 0;
        for (uint32_t h = 0; h < DS4_N_HC; h++) {
            row[residual + h] = 0.1f + (float)(next_u32() % 1000u) / 1000.0f;
            sum += row[residual + h];
        }
        for (uint32_t h = 0; h < DS4_N_HC; h++) row[residual + h] /= sum;
    }
}

static ds4_session *stage_session(ds4_engine *e, uint32_t start, uint32_t end, int ctx) {
    e->distributed.role = DS4_DISTRIBUTED_WORKER;
    e->distributed.layers = (ds4_distributed_layers){
        .start = start, .end = end, .has_output = false, .set = true};
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, ctx) != 0) return NULL;
    return s;
}

static ds4_session *restored_stage(ds4_engine *e, ds4_session *live, uint32_t start,
                                   uint32_t end, int ctx, const int *tokens, uint32_t pos,
                                   uint64_t *shard_bytes) {
    char err[512] = "";
    FILE *fp = tmpfile();
    ds4_session *s = NULL;
    if (!fp) return NULL;
    if (ds4_session_save_layer_payload(live, fp, start, end, err, sizeof(err)) != 0) {
        fprintf(stderr, "save of stage %u:%u failed: %s\n", start, end, err);
        goto out;
    }
    const long bytes = ftell(fp);
    *shard_bytes = bytes > 0 ? (uint64_t)bytes : 0;
    if (bytes <= 0 || (uint64_t)bytes != ds4_session_layer_payload_bytes(live, start, end)) {
        fprintf(stderr, "stage %u:%u wrote %ld bytes, its own count says %llu\n", start, end,
                bytes, (unsigned long long)ds4_session_layer_payload_bytes(live, start, end));
        goto out;
    }
    rewind(fp);
    s = stage_session(e, start, end, ctx);
    if (!s || ds4_session_load_layer_payload(s, fp, (uint64_t)bytes, tokens, pos,
                                             start, end, err, sizeof(err)) != 0) {
        fprintf(stderr, "load of stage %u:%u failed: %s\n", start, end, err);
        ds4_session_free(s);
        s = NULL;
    }
out:
    fclose(fp);
    return s;
}

typedef struct {
    double max_abs;
    uint64_t differing;
    uint64_t compared;
} diff_stat;

static diff_stat compare_floats(const float *a, const float *b, uint64_t n) {
    diff_stat d = {0};
    for (uint64_t i = 0; i < n; i++) {
        d.compared++;
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            d.differing++;
            const double x = fabs((double)a[i] - (double)b[i]);
            if (x > d.max_abs || x != x) d.max_abs = x;
        }
    }
    return d;
}

static int run_phase(const char *label, ds4_session *whole, ds4_session *first,
                     ds4_session *second, uint32_t start, uint32_t cut, uint32_t end,
                     const int *tokens, uint32_t count, uint32_t pos0, FILE *report) {
    char err[512] = "";
    const bool head = end + 1u == DS4_N_LAYER;
    const uint64_t floats = (uint64_t)count * DS41_HIDDEN_FLOATS;
    const uint64_t out_floats = head ? (uint64_t)DS4_N_VOCAB : floats;
    float *input = start ? malloc(floats * sizeof(float)) : NULL;
    float *mid = malloc(floats * sizeof(float));
    float *out_whole = malloc(out_floats * sizeof(float));
    float *out_split = malloc(out_floats * sizeof(float));
    int rc = 1;
    if ((start && !input) || !mid || !out_whole || !out_split) {
        fprintf(stderr, "%s: out of memory\n", label);
        goto done;
    }
    if (input) fill_input(input, count);
    const double t0 = now_sec();
    if (ds4_session_eval_layer_slice(whole, tokens, count, pos0, start, end, input,
                                     head ? NULL : out_whole, head, head ? out_whole : NULL,
                                     err, sizeof(err)) != 0) {
        fprintf(stderr, "%s: whole range %u:%u failed: %s\n", label, start, end, err);
        goto done;
    }
    const double t1 = now_sec();
    if (ds4_session_eval_layer_slice(first, tokens, count, pos0, start, cut - 1u,
                                     input, mid, false, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "%s: first stage %u:%u failed: %s\n", label, start, cut - 1u, err);
        goto done;
    }
    if (ds4_session_eval_layer_slice(second, tokens, count, pos0, cut, end, mid,
                                     head ? NULL : out_split, head, head ? out_split : NULL,
                                     err, sizeof(err)) != 0) {
        fprintf(stderr, "%s: second stage %u:%u failed: %s\n", label, cut, end, err);
        goto done;
    }
    const double t2 = now_sec();
    const diff_stat d = compare_floats(out_whole, out_split, out_floats);
    uint64_t not_finite = 0;
    for (uint64_t i = 0; i < out_floats; i++) not_finite += !isfinite(out_whole[i]);
    const bool same = d.differing == 0 && not_finite == 0;
    char line[512];
    snprintf(line, sizeof(line),
             "%-22s rows=%-5u pos=%-5u whole=%.3fs split=%.3fs %s differing=%llu/%llu not finite=%llu "
             "max_abs=%g %s",
             label, count, pos0, t1 - t0, t2 - t1, head ? "logits" : "hidden rows",
             (unsigned long long)d.differing, (unsigned long long)d.compared,
             (unsigned long long)not_finite, d.max_abs,
             same ? "SAME" : "DIFFERENT");
    puts(line);
    if (report) fprintf(report, "%s\n", line);
    rc = same ? 0 : 1;
done:
    free(input);
    free(mid);
    free(out_whole);
    free(out_split);
    return rc;
}
typedef struct {
    uint64_t bytes, compared, differing;
    double max_abs;
} tensor_diff;

static char g_hash_path[512];

static bool poison_tensor(ds4_gpu_tensor *t) {
    if (!t) return true;
    const uint64_t bytes = ds4_gpu_tensor_bytes(t);
    const uint64_t chunk = 1u << 20;
    uint8_t *buf = malloc(chunk);
    if (!buf) return false;
    memset(buf, 0xa5, chunk);
    bool ok = true;
    for (uint64_t at = 0; ok && at < bytes; at += chunk) {
        const uint64_t n = bytes - at < chunk ? bytes - at : chunk;
        ok = ds4_gpu_tensor_write(t, at, buf, n) != 0;
    }
    free(buf);
    return ok;
}

static bool poison_graph(ds41_gpu_graph *g) {
    bool ok = true;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        ok = poison_tensor(g->window[il]) && ok;
    for (uint32_t o = 0; o < 4u; o++) {
        ok = poison_tensor(g->compressed[o]) && ok;
        ok = poison_tensor(g->index_cache[o]) && ok;
        ok = poison_tensor(g->previous_kv[o]) && ok;
        ok = poison_tensor(g->previous_score[o]) && ok;
    }
    ok = poison_tensor(g->batch.selected_comp) && ok;
    ok = poison_tensor(g->carry.selected_comp) && ok;
    ok = poison_tensor(g->carry.residual) && ok;
    ok = poison_tensor(g->carry.pre) && ok;
    ok = poison_tensor(g->carry.ffn_split) && ok;
    ok = poison_tensor(g->carry.block_mask) && ok;
    ok = poison_tensor(g->selected_comp) && ok;
    return ok;
}

static tensor_diff compare_tensor_bytes(const ds4_gpu_tensor *a, const ds4_gpu_tensor *b) {
    tensor_diff d = {0};
    if (!a || !b || ds4_gpu_tensor_bytes(a) != ds4_gpu_tensor_bytes(b)) {
        d.differing = 1;
        return d;
    }
    d.bytes = ds4_gpu_tensor_bytes(a);
    const uint64_t chunk = 1u << 20;
    uint8_t *ha = malloc(chunk), *hb = malloc(chunk);
    if (!ha || !hb) {
        free(ha);
        free(hb);
        d.differing = 1;
        return d;
    }
    for (uint64_t at = 0; at < d.bytes; at += chunk) {
        const uint64_t n = d.bytes - at < chunk ? d.bytes - at : chunk;
        if (!ds4_gpu_tensor_read(a, at, ha, n) || !ds4_gpu_tensor_read(b, at, hb, n)) {
            d.differing = 1;
            break;
        }
        d.compared += n;
        for (uint64_t i = 0; i < n; i++)
            if (ha[i] != hb[i]) d.differing++;
    }
    free(ha);
    free(hb);
    return d;
}

static int compare_host_floats(const char *label, const float *a, const float *b, uint64_t n,
                               FILE *report) {
    uint64_t differing = 0;
    double max_abs = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            differing++;
            const double x = fabs((double)a[i] - (double)b[i]);
            if (x > max_abs || x != x) max_abs = x;
        }
    }
    char line[512];
    snprintf(line, sizeof(line), "%-28s values=%-10llu differing=%-10llu max_abs=%g %s",
             label, (unsigned long long)n, (unsigned long long)differing, max_abs,
             differing ? "DIFFERENT" : "SAME");
    puts(line);
    if (report) fprintf(report, "%s\n", line);
    return differing ? 1 : 0;
}

static int compare_tensor(const char *label, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                          FILE *report) {
    const tensor_diff d = compare_tensor_bytes(a, b);
    const bool same = d.differing == 0;
    char line[512];
    snprintf(line, sizeof(line), "%-28s bytes=%-12llu differing=%-10llu %s",
             label, (unsigned long long)d.bytes, (unsigned long long)d.differing,
             same ? "SAME" : "DIFFERENT");
    puts(line);
    if (report) fprintf(report, "%s\n", line);
    return same ? 0 : 1;
}

static int compare_graph_state(const char *tag, ds41_gpu_graph *a, ds41_gpu_graph *b,
                               bool selection_and_carry, bool carried_pre, bool carried_mask, FILE *report) {
    int bad = 0;
    char label[96];
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!a->window[il] || !b->window[il]) continue;
        snprintf(label, sizeof(label), "%s window %u", tag, il);
        bad |= compare_tensor(label, a->window[il], b->window[il], report);
    }
    for (uint32_t o = 0; o < 4u; o++) {
        if (a->compressed[o] && b->compressed[o]) {
            snprintf(label, sizeof(label), "%s compressed %u", tag, o);
            bad |= compare_tensor(label, a->compressed[o], b->compressed[o], report);
        }
        if (a->index_cache[o] && b->index_cache[o]) {
            snprintf(label, sizeof(label), "%s index %u", tag, o);
            bad |= compare_tensor(label, a->index_cache[o], b->index_cache[o], report);
        }
        if (a->previous_kv[o] && b->previous_kv[o]) {
            snprintf(label, sizeof(label), "%s pair kv %u", tag, o);
            bad |= compare_tensor(label, a->previous_kv[o], b->previous_kv[o], report);
        }
        if (a->previous_score[o] && b->previous_score[o]) {
            snprintf(label, sizeof(label), "%s pair score %u", tag, o);
            bad |= compare_tensor(label, a->previous_score[o], b->previous_score[o], report);
        }
    }
    if (selection_and_carry) {
        if (a->batch.selected_comp && b->batch.selected_comp) {
            snprintf(label, sizeof(label), "%s selection batch", tag);
            bad |= compare_tensor(label, a->batch.selected_comp, b->batch.selected_comp, report);
        }
        if (a->carry.selected_comp && b->carry.selected_comp) {
            snprintf(label, sizeof(label), "%s selection carry", tag);
            bad |= compare_tensor(label, a->carry.selected_comp, b->carry.selected_comp, report);
        }
        if (a->selected_comp && b->selected_comp) {
            snprintf(label, sizeof(label), "%s selection scratch", tag);
            bad |= compare_tensor(label, a->selected_comp, b->selected_comp, report);
        }
        if (a->carry.residual && b->carry.residual) {
            snprintf(label, sizeof(label), "%s carry residual", tag);
            bad |= compare_tensor(label, a->carry.residual, b->carry.residual, report);
        }
        if (carried_pre && a->carry.pre && b->carry.pre) {
            snprintf(label, sizeof(label), "%s carry pre", tag);
            bad |= compare_tensor(label, a->carry.pre, b->carry.pre, report);
        }
        if (a->carry.ffn_split && b->carry.ffn_split) {
            snprintf(label, sizeof(label), "%s carry split", tag);
            bad |= compare_tensor(label, a->carry.ffn_split, b->carry.ffn_split, report);
        }
        if (carried_mask && a->carry.block_mask && b->carry.block_mask) {
            snprintf(label, sizeof(label), "%s carry mask", tag);
            bad |= compare_tensor(label, a->carry.block_mask, b->carry.block_mask, report);
        }
    }
    return bad;
}

static bool run_prefill(ds4_session *s, const int *tokens, uint32_t count, uint32_t first,
                        uint32_t piece_rows, const float *input, float *output) {
    ds41_gpu_graph *g = &s->ds41_graph;
    return ds41_graph_prefill_sweep_io(g, &s->engine->model, &s->engine->weights, tokens, count,
        NULL, NULL, 0, NULL, NULL, false, false, first, piece_rows, input, output);
}

static bool session_logits(ds4_session *s, float *logits) {
    return ds41_graph_logits(&s->ds41_graph, &s->engine->model, &s->engine->weights, logits);
}

typedef struct {
    uint32_t layer, pos, rows;
    uint64_t hash;
} layer_hash;

static long path_bytes(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long)st.st_size : 0;
}

static size_t read_hashes(const char *path, long from, long to, layer_hash **out) {
    *out = NULL;
    if (to <= from) return 0;
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    if (fseek(fp, from, SEEK_SET) != 0) {
        fclose(fp);
        return 0;
    }
    size_t n = 0, cap = 64;
    layer_hash *lines = malloc(cap * sizeof(*lines));
    if (!lines) {
        fclose(fp);
        return 0;
    }
    char buf[512];
    while (ftell(fp) < to && fgets(buf, sizeof(buf), fp)) {
        unsigned layer = 0, pos = 0, rows = 0;
        unsigned long long values = 0, hash = 0;
        if (sscanf(buf, "ffn_out layer %u pos %u rows %u values %llu hash %llx",
                   &layer, &pos, &rows, &values, &hash) == 5) {
            if (n == cap) {
                cap *= 2;
                layer_hash *grown = realloc(lines, cap * sizeof(*lines));
                if (!grown) {
                    free(lines);
                    fclose(fp);
                    return 0;
                }
                lines = grown;
            }
            lines[n++] = (layer_hash){layer, pos, rows, (uint64_t)hash};
        }
    }
    fclose(fp);
    *out = lines;
    return n;
}

static int hash_order(const void *a, const void *b) {
    const layer_hash *x = a, *y = b;
    if (x->layer != y->layer) return x->layer < y->layer ? -1 : 1;
    if (x->pos != y->pos) return x->pos < y->pos ? -1 : 1;
    if (x->rows != y->rows) return x->rows < y->rows ? -1 : 1;
    return 0;
}

static int compare_hash_sets(const char *label, layer_hash *a, size_t na, layer_hash *b,
                             size_t nb, FILE *report) {
    if (na > 1) qsort(a, na, sizeof(*a), hash_order);
    if (nb > 1) qsort(b, nb, sizeof(*b), hash_order);
    uint64_t differing = 0;
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        const int c = hash_order(&a[i], &b[j]);
        if (c == 0) {
            if (a[i].hash != b[j].hash) differing++;
            i++;
            j++;
        } else if (c < 0) {
            differing++;
            i++;
        } else {
            differing++;
            j++;
        }
    }
    differing += (uint64_t)(na - i) + (uint64_t)(nb - j);
    char line[512];
    snprintf(line, sizeof(line), "%-28s lines=%-6llu/%-6llu differing=%-6llu %s",
             label, (unsigned long long)na, (unsigned long long)nb,
             (unsigned long long)differing, differing ? "DIFFERENT" : "SAME");
    puts(line);
    if (report) fprintf(report, "%s\n", line);
    return differing ? 1 : 0;
}

static int compare_hash_ranges(const char *label, const char *path, long a0, long a1,
                               long b0, long b1, FILE *report) {
    layer_hash *a = NULL, *b = NULL;
    const size_t na = read_hashes(path, a0, a1, &a);
    const size_t nb = read_hashes(path, b0, b1, &b);
    const int rc = compare_hash_sets(label, a, na, b, nb, report);
    free(a);
    free(b);
    return rc;
}

static int run_coprefill_phase(ds4_engine *e, FILE *report) {
    const uint32_t ctx = 65536u, rows = 32768u, piece = 8192u, k = 6u;
    int *tokens = malloc((size_t)rows * sizeof(int));
    float *logits_a = malloc((size_t)DS4_N_VOCAB * sizeof(float));
    float *logits_b = malloc((size_t)DS4_N_VOCAB * sizeof(float));
    float *rows_out = NULL;
    ds4_session *whole = NULL, *piece_s = NULL, *helper = NULL;
    int rc = 1;
    if (!tokens || !logits_a || !logits_b) {
        fprintf(stderr, "co-prefill: out of memory\n");
        goto out;
    }
    for (uint32_t i = 0; i < rows; i++) tokens[i] = 1000 + (int)(next_u32() % 100000u);
    whole = stage_session(e, 0, DS4_N_LAYER - 1u, (int)ctx);
    piece_s = stage_session(e, 0, DS4_N_LAYER - 1u, (int)ctx);
    helper = stage_session(e, 0, k - 1u, (int)ctx);
    if (!whole || !piece_s || !helper) {
        fprintf(stderr, "co-prefill: session create failed\n");
        goto out;
    }
    printf("V4.1 co-prefill: rows=%u ctx=%u piece=%u K=%u\n", rows, ctx, piece, k);
    if (report) fprintf(report, "co-prefill rows=%u ctx=%u piece=%u K=%u\n", rows, ctx, piece, k);
    const long h0 = path_bytes(g_hash_path);
    if (!poison_graph(&whole->ds41_graph)) {
        fprintf(stderr, "co-prefill: poison of the whole graph failed\n");
        goto out;
    }
    if (!run_prefill(whole, tokens, rows, 0, 0, NULL, NULL)) {
        fprintf(stderr, "co-prefill: the whole pass failed\n");
        goto out;
    }
    const long h1 = path_bytes(g_hash_path);
    if (!poison_graph(&piece_s->ds41_graph)) {
        fprintf(stderr, "co-prefill: poison of the piece graph failed\n");
        goto out;
    }
    if (!run_prefill(piece_s, tokens, rows, 0, piece, NULL, NULL)) {
        fprintf(stderr, "co-prefill: the piece pass failed\n");
        goto out;
    }
    const long h2 = path_bytes(g_hash_path);
    int bad = 0;
    bad |= compare_graph_state("whole/piece", &whole->ds41_graph, &piece_s->ds41_graph, true, true, true, report);
    if (!session_logits(whole, logits_a) || !session_logits(piece_s, logits_b)) {
        fprintf(stderr, "co-prefill: logits of the whole and piece passes failed\n");
        goto out;
    }
    bad |= compare_host_floats("whole/piece logits", logits_a, logits_b, DS4_N_VOCAB, report);
    bad |= compare_hash_ranges("whole/piece layers", g_hash_path, h0, h1, h1, h2, report);
    ds41_graph_reset(&piece_s->ds41_graph);
    piece_s->ds41_graph.decoder_owed = false;
    piece_s->ds41_graph.engram_next = NULL;
    piece_s->ds41_graph.engram_next_count = 0;
    ds41_graph_reset(&helper->ds41_graph);
    helper->ds41_graph.decoder_owed = false;
    helper->ds41_graph.engram_next = NULL;
    helper->ds41_graph.engram_next_count = 0;
    if (!poison_graph(&piece_s->ds41_graph) || !poison_graph(&helper->ds41_graph)) {
        fprintf(stderr, "co-prefill: poison of the split graphs failed\n");
        goto out;
    }
    rows_out = malloc((size_t)rows * DS41_HIDDEN_FLOATS * sizeof(float));
    if (!rows_out) {
        fprintf(stderr, "co-prefill: out of memory for the helper rows\n");
        goto out;
    }
    const long h3 = path_bytes(g_hash_path);
    char err[512] = "";
    ds4_session_helper_shape_set(helper, 0u, piece, true, false);
    ds4_session_helper_shape_set(piece_s, 0u, piece, true, false);
    for (uint32_t off = 0; off < rows; off += piece) {
        const uint32_t count = rows - off < piece ? rows - off : piece;
        helper->ds41_graph.pos = off;
        if (ds4_session_eval_layer_slice(helper, tokens + off, count, off, 0u, k - 1u, NULL,
                                         rows_out + (uint64_t)off * DS41_HIDDEN_FLOATS, false,
                                         NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "co-prefill: helper pass at %u failed: %s\n", off, err);
            goto out;
        }
        helper->ds41_graph.pos = off + count;
        const uint64_t lower_bytes = ds4_session_helper_lower_bytes(helper, k, off, count);
        uint8_t *lower = malloc(lower_bytes ? (size_t)lower_bytes : 1u);
        if (!lower ||
            ds4_session_helper_export_lower(helper, k, off, count, lower, err, sizeof(err)) != 0 ||
            ds4_session_helper_import_lower(piece_s, k, off, count, lower, err, sizeof(err)) != 0) {
            fprintf(stderr, "co-prefill: lower hand-back at %u failed: %s\n", off, err);
            free(lower);
            goto out;
        }
        free(lower);
        ds4_session_helper_carry_mask(piece_s, rows);
        piece_s->ds41_graph.pos = off;
        if (ds4_session_eval_layer_slice(piece_s, tokens + off, count, off, k, DS4_N_LAYER - 1u,
                                         rows_out + (uint64_t)off * DS41_HIDDEN_FLOATS, NULL, false,
                                         NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "co-prefill: main upper pass at %u failed: %s\n", off, err);
            goto out;
        }
        piece_s->ds41_graph.pos = off + count;
    }
    piece_s->ds41_graph.pos = rows;
    piece_s->ds41_graph.valid = true;
    if (ds4_session_helper_pass_end(piece_s, 0u, rows, err, sizeof(err)) != 0) {
        fprintf(stderr, "co-prefill: the main decoder failed: %s\n", err);
        goto out;
    }
    const long h5 = path_bytes(g_hash_path);
    const bool batched_hc = !getenv("DS4_METAL_DISABLE_V41_BATCH_HC") &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_ATTN") && !getenv("DS4_METAL_DISABLE_V41_BATCH_MOE");
    bad |= compare_graph_state("whole/main", &whole->ds41_graph, &piece_s->ds41_graph, true, !batched_hc, false, report);
    bad |= compare_graph_state("whole/helper", &whole->ds41_graph, &helper->ds41_graph, false, false, false, report);
    if (!session_logits(piece_s, logits_b)) {
        fprintf(stderr, "co-prefill: logits of the split pass failed\n");
        goto out;
    }
    bad |= compare_host_floats("whole/main logits", logits_a, logits_b, DS4_N_VOCAB, report);
    bad |= compare_hash_ranges("whole/split layers", g_hash_path, h0, h1, h3, h5, report);
    rc = bad ? 1 : 0;
out:
    free(rows_out);
    ds4_session_free(helper);
    ds4_session_free(piece_s);
    ds4_session_free(whole);
    free(logits_b);
    free(logits_a);
    free(tokens);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: %s MODEL START CUT END [REPORT]\n", argv[0]);
        return 2;
    }
    const uint32_t start = (uint32_t)atoi(argv[2]);
    const uint32_t cut = (uint32_t)atoi(argv[3]);
    const uint32_t end = (uint32_t)atoi(argv[4]);
    FILE *report = argc == 6 ? fopen(argv[5], "w") : NULL;
    if (argc == 6 && !report) {
        fprintf(stderr, "cannot write %s\n", argv[5]);
        return 2;
    }
    if (cut <= start || cut > end) {
        fprintf(stderr, "the cut must fall inside the range: %u < %u <= %u\n", start, cut, end);
        return 2;
    }
    char hash_prefix[256];
    snprintf(hash_prefix, sizeof(hash_prefix), "/tmp/ds41_coprefill_%d", (int)getpid());
    snprintf(g_hash_path, sizeof(g_hash_path), "%s.hashes", hash_prefix);
    unlink(g_hash_path);
    setenv("DS4_METAL_GRAPH_HASH", "1", 1);
    setenv("DS4_METAL_GRAPH_DUMP_PREFIX", hash_prefix, 1);
    ds4_engine_options opt = {
        .model_path = argv[1], .backend = DS4_BACKEND_METAL,
        .load_slice = true, .load_layer_start = start, .load_layer_end = end,
        .load_output = true,
    };
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0 || !e) {
        fprintf(stderr, "engine open failed for layers %u:%u\n", start, end);
        return 1;
    }
    if (DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_DEEPSEEK41) {
        fprintf(stderr, "%s is not a V4.1 model\n", argv[1]);
        ds4_engine_close(e);
        return 2;
    }
    const int ctx = 8192;
    ds4_session *whole = stage_session(e, start, end, ctx);
    ds4_session *first = stage_session(e, start, cut - 1u, ctx);
    ds4_session *second = stage_session(e, cut, end, ctx);
    ds4_session *first_r = NULL, *second_r = NULL;
    int rc = 1;
    if (!whole || !first || !second) {
        fprintf(stderr, "session create failed\n");
        goto done;
    }
    if (report) fprintf(report, "model=%s whole=%u:%u stages=%u:%u,%u:%u ctx=%d\n",
                        argv[1], start, end, start, cut - 1u, cut, end, ctx);
    printf("V4.1 layers %u:%u as one stage, and as %u:%u then %u:%u\n",
           start, end, start, cut - 1u, cut, end);

    enum { TOTAL = 38 + 4101 + 6 };
    int *tokens = malloc(TOTAL * sizeof(int));
    if (!tokens) goto done;
    for (uint32_t i = 0; i < TOTAL; i++) tokens[i] = 1000 + (int)(next_u32() % 100000u);

    uint32_t pos = 0;
    int bad = 0;
    bad |= run_phase("narrow prefill", whole, first, second, start, cut, end,
                     tokens + pos, 38, pos, report);
    pos += 38;
    if (!bad) bad |= run_phase("wide prefill", whole, first, second, start, cut, end,
                               tokens + pos, 4101, pos, report);
    pos += 4101;
    if (!bad) {
        uint64_t first_bytes = 0, second_bytes = 0;
        first_r = restored_stage(e, first, start, cut - 1u, ctx, tokens, pos, &first_bytes);
        second_r = restored_stage(e, second, cut, end, ctx, tokens, pos, &second_bytes);
        char line[256];
        snprintf(line, sizeof(line), "%-22s pos=%-5u first=%llu bytes second=%llu bytes %s",
                 "saved and restored", pos, (unsigned long long)first_bytes,
                 (unsigned long long)second_bytes, first_r && second_r ? "OK" : "FAILED");
        puts(line);
        if (report) fprintf(report, "%s\n", line);
        if (!first_r || !second_r) bad = 1;
    }
    for (uint32_t i = 0; !bad && i < 6; i++, pos++) {
        char label[32];
        snprintf(label, sizeof(label), "decode %u (restored)", i + 1);
        bad |= run_phase(label, whole, first_r, second_r, start, cut, end,
                         tokens + pos, 1, pos, report);
    }
    if (!bad && start == 0u && end == DS4_N_LAYER - 1u) {
        ds4_session_free(second_r);
        ds4_session_free(first_r);
        ds4_session_free(second);
        ds4_session_free(first);
        ds4_session_free(whole);
        second_r = first_r = second = first = whole = NULL;
        bad |= run_coprefill_phase(e, report);
    }
    free(tokens);
    rc = bad;
    printf("V4.1 pipeline parity %u:%u split at %u: %s\n", start, end, cut, rc ? "FAIL" : "PASS");
    if (start == 0u && end == DS4_N_LAYER - 1u) {
        printf("V4.1 co-prefill piece order and K=%u split: %s\n", 6u, bad ? "FAIL" : "PASS");
        if (report) fprintf(report, "co-prefill verdict=%s\n", bad ? "FAIL" : "PASS");
    }
    if (report) fprintf(report, "verdict=%s\n", rc ? "FAIL" : "PASS");
done:
    if (report) fclose(report);
    ds4_session_free(second_r);
    ds4_session_free(first_r);
    ds4_session_free(second);
    ds4_session_free(first);
    ds4_session_free(whole);
    ds4_engine_close(e);
    return rc;
}
