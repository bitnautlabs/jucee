#define ds4_gpu_tensor_alloc hy4_counted_alloc
#define ds4_gpu_tensor_free hy4_counted_free
#define ds4_gpu_tensor_write hy4_counted_write
#define ds4_gpu_tensor_view hy4_counted_view
#define ds4_tp_world hy4_counted_tp_world
#include "../ds4_unity.c"
#undef ds4_gpu_tensor_alloc
#undef ds4_gpu_tensor_free
#undef ds4_gpu_tensor_write
#undef ds4_gpu_tensor_view
#undef ds4_tp_world
ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes);
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor);
int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
uint32_t ds4_tp_world(const ds4_tp *tp);
#include "model_header.h"

#include <pthread.h>
#include <sys/socket.h>
#include <sys/wait.h>

enum { HY4_COUNTED_MAX = 1024 };

static struct {
    bool on;
    uint32_t n, live, double_frees;
    uint64_t bytes;
    uint64_t size[HY4_COUNTED_MAX];
    bool freed[HY4_COUNTED_MAX];
    uint8_t *data[HY4_COUNTED_MAX];
} g_counted;
static uint8_t g_counted_slots[HY4_COUNTED_MAX];
static uint8_t g_counted_tp_tag;
static uint32_t g_counted_tp_world;

uint32_t hy4_counted_tp_world(const ds4_tp *tp) {
    return tp == (const ds4_tp *)(const void *)&g_counted_tp_tag ? g_counted_tp_world : ds4_tp_world(tp);
}

static int hy4_counted_slot(const ds4_gpu_tensor *t) {
    const uint8_t *p = (const uint8_t *)(const void *)t;
    if (p < g_counted_slots || p >= g_counted_slots + g_counted.n) return -1;
    return (int)(p - g_counted_slots);
}

static void hy4_counted_begin(void) {
    for (uint32_t i = 0; i < g_counted.n; i++) free(g_counted.data[i]);
    memset(&g_counted, 0, sizeof(g_counted));
    g_counted.on = true;
}

ds4_gpu_tensor *hy4_counted_alloc(uint64_t bytes) {
    if (!g_counted.on) return ds4_gpu_tensor_alloc(bytes);
    if (g_counted.n == HY4_COUNTED_MAX) return NULL;
    const uint32_t i = g_counted.n++;
    g_counted.size[i] = bytes;
    g_counted.bytes += bytes;
    g_counted.live++;
    return (ds4_gpu_tensor *)(void *)&g_counted_slots[i];
}
ds4_gpu_tensor *hy4_counted_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    const int i = hy4_counted_slot(base);
    if (i < 0) return ds4_gpu_tensor_view(base, offset, bytes);
    if (g_counted.freed[i] || offset > g_counted.size[i] || bytes > g_counted.size[i] - offset) return NULL;
    return hy4_counted_alloc(0);
}


void hy4_counted_free(ds4_gpu_tensor *t) {
    const int i = hy4_counted_slot(t);
    if (i < 0) {
        ds4_gpu_tensor_free(t);
        return;
    }
    if (g_counted.freed[i]) {
        g_counted.double_frees++;
        return;
    }
    g_counted.freed[i] = true;
    g_counted.live--;
}

int hy4_counted_write(ds4_gpu_tensor *t, uint64_t offset, const void *data, uint64_t bytes) {
    const int i = hy4_counted_slot(t);
    if (i < 0) return ds4_gpu_tensor_write(t, offset, data, bytes);
    if (g_counted.freed[i] || offset > g_counted.size[i] || bytes > g_counted.size[i] - offset) return 0;
    if (!g_counted.data[i] && !(g_counted.data[i] = calloc(1, (size_t)g_counted.size[i]))) return 0;
    memcpy(g_counted.data[i] + offset, data, (size_t)bytes);
    return 1;
}

static uint64_t hy4_counted_size(const ds4_gpu_tensor *t) {
    const int i = hy4_counted_slot(t);
    return i < 0 ? 0 : g_counted.size[i];
}

static const float *hy4_counted_floats(const ds4_gpu_tensor *t) {
    const int i = hy4_counted_slot(t);
    return i < 0 ? NULL : (const float *)(const void *)g_counted.data[i];
}

static uint64_t hy4_graph_cache_bytes(const struct ds4_hy4_graph *g) {
    uint64_t bytes = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_hy4_layer_cache *c = &g->layer[il];
        bytes += hy4_counted_size(c->ring_latent) + hy4_counted_size(c->ring_rot) +
                 hy4_counted_size(c->pool) + hy4_counted_size(c->pool_carry);
    }
    return bytes;
}

typedef struct {
    uint64_t total, caches, borrowing;
} hy4_graph_count;

static bool hy4_graph_counted(uint32_t ctx, uint32_t ls, uint32_t le, ds4_engine *e, uint64_t slab_bytes,
                              hy4_graph_count *out) {
    hy4_counted_begin();
    ds4_gpu_tensor *slab = NULL, *zero = NULL;
    ds4_gpu_tensor *gates[DS4_MAX_LAYER * DS4_TP_GATES_PER_LAYER];
    if (e) {
        slab = hy4_counted_alloc(slab_bytes);
        zero = hy4_counted_alloc((uint64_t)DS4_N_EMBD * sizeof(float));
        for (size_t i = 0; i < sizeof(gates) / sizeof(gates[0]); i++) gates[i] = slab;
        e->tp.out_views = e->tp.in_views = gates;
    }
    struct ds4_hy4_graph *first = (!e || (slab && zero)) ? hy4_graph_alloc(ctx, ls, le, e, NULL) : NULL;
    const uint64_t exact_bytes = first ? hy4_counted_size(first->moe_exact) : 0;
    const uint64_t expected_exact_bytes = first && !first->tp_experts_only ? (uint64_t)first->cap * HY4_N_FF_EXP * 9u : 0;
    out->total = g_counted.bytes;
    out->caches = first ? hy4_graph_cache_bytes(first) : 0;
    struct ds4_hy4_graph *second = first ? hy4_graph_alloc(ctx, ls, le, e, first) : NULL;
    const bool allocated = first && second;
    out->borrowing = g_counted.bytes - out->total;
    hy4_graph_free(second);
    hy4_graph_free(first);
    if (e) {
        if (slab) hy4_counted_free(slab);
        if (zero) hy4_counted_free(zero);
        e->tp.out_views = e->tp.in_views = NULL;
    }
    const bool clean = g_counted.live == 0 && g_counted.double_frees == 0;
    if (!clean)
        fprintf(stderr, "hy4 graph bytes: ctx %u layers %u:%u leave %u buffers allocated and free %u twice\n",
                ctx, ls, le, g_counted.live, g_counted.double_frees);
    if (exact_bytes != expected_exact_bytes)
        fprintf(stderr, "hy4 graph bytes: routed exact-sum scratch has %llu bytes, expected %llu\n",
                (unsigned long long)exact_bytes, (unsigned long long)expected_exact_bytes);
    g_counted.on = false;
    return allocated && clean && exact_bytes == expected_exact_bytes;
}

enum { HY4_ENG_ROWS = 4, HY4_ENG_READS = 3, HY4_ENG_OFFSET = 4096 };

static uint32_t hy4_engram_test_id(uint32_t e, uint32_t r, uint32_t c) {
    return (e + r * 5u + c * 3u) % HY4_ENG_ROWS;
}

static struct ds4_hy4_graph *hy4_engram_graph(void) {
    hy4_counted_begin();
    struct ds4_hy4_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    const uint64_t slots = (uint64_t)HY4_ENG_READS * HY4_N_PLE_COLS;
    for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
        g->eng_ids[e] = hy4_counted_alloc(slots * sizeof(uint32_t));
        g->eng_valid[e] = hy4_counted_alloc(slots * sizeof(float));
        g->eng_val[e] = hy4_counted_alloc(slots * HY4_N_PLE_HEAD_DIM * sizeof(float));
        g->eng_any[e] = hy4_counted_alloc((uint64_t)HY4_ENG_READS * sizeof(float));
        for (uint32_t r = 0; r < HY4_ENG_READS; r++)
            for (uint32_t c = 0; c < HY4_N_PLE_COLS; c++)
                g_hy4_eng_ids[((size_t)e * 4096u + r) * HY4_N_PLE_COLS + c] = hy4_engram_test_id(e, r, c);
    }
    g->eng_table_offset = HY4_ENG_OFFSET;
    g->eng_table_rows = HY4_ENG_ROWS;
    return g;
}

static bool hy4_engram_read(struct ds4_hy4_graph *g, int fd, bool early) {
    for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
        const int i = hy4_counted_slot(g->eng_val[e]);
        if (i >= 0 && g_counted.data[i]) memset(g_counted.data[i], 0xA5, (size_t)g_counted.size[i]);
    }
    ds4_model m;
    memset(&m, 0, sizeof(m));
    m.fd = -1;
    m.ngram_fd = fd;
    errno = 0;
    if (early) {
        bool ok = hy4_engram_early_start(g, &m, HY4_ENG_READS);
        for (uint32_t e = 0; ok && e < HY4_N_ENGRAM_TABLES; e++)
            ok = hy4_engram_early_take(g, &m, e, HY4_ENG_READS);
        const int saved = errno;
        hy4_engram_early_drop(g->eng_early);
        errno = saved;
        return ok;
    }
    return hy4_engram_stage(g, &m, 0, HY4_ENG_READS);
}

static int hy4_engram_compare(const struct ds4_hy4_graph *g, const uint8_t *table, const char *path) {
    int bad = 0, checked = 0;
    for (uint32_t e = 0; e < HY4_N_ENGRAM_TABLES; e++) {
        const float *got = hy4_counted_floats(g->eng_val[e]);
        if (!got) {
            fprintf(stderr, "hy4 engram decode, %s: module %u's rows never reached the GPU\n", path, e);
            return 1;
        }
        for (uint32_t r = 0; r < HY4_ENG_READS; r++)
            for (uint32_t c = 0; c < HY4_N_PLE_COLS; c++) {
                const uint8_t *row = table + (size_t)hy4_engram_test_id(e, r, c) * HY4_N_PLE_HEAD_DIM;
                const float *out = got + ((size_t)r * HY4_N_PLE_COLS + c) * HY4_N_PLE_HEAD_DIM;
                for (uint32_t i = 0; i < HY4_N_PLE_HEAD_DIM; i++) {
                    const int code = row[i], exponent = (code >> 3) & 15;
                    double v = exponent ? (1 + (code & 7) / 8.) * pow(2., exponent - 7) : (code & 7) / 512.;
                    if (code & 128) v = -v;
                    const bool ok = out[i] == (float)v && (v != 0.0 || !!signbit(out[i]) == !!(code & 128));
                    checked++;
                    if (!ok && bad++ < 4)
                        fprintf(stderr, "hy4 engram decode, %s: module %u read %u column %u value %u: code 0x%02x "
                                        "gives %.9g, want %.9g\n", path, e, r, c, i, code, (double)out[i], v);
                }
            }
    }
    if (bad) {
        fprintf(stderr, "hy4 engram decode, %s: %d of %d values wrong\n", path, bad, checked);
        return 1;
    }
    printf("hy4 engram decode, %s: all %d values match the E4M3 table\n", path, checked);
    return 0;
}

typedef struct {
    int fd;
    ds4_disk_rows_server *server;
} hy4_serve_job;

static void *hy4_serve_main(void *ud) {
    hy4_serve_job *job = ud;
    ds4_disk_rows_serve(job->fd, job->server);
    return NULL;
}

static int hy4_engram_paths(struct ds4_hy4_graph *g, int fd, int sparse_fd, ds4_disk_rows_client *client,
                            const uint8_t *table, int nan_code) {
    static const char *const name[] = {"file", "leader", "leader read-ahead"};
    int failures = 0;
    for (size_t path = 0; path < sizeof(name) / sizeof(name[0]); path++) {
        ds4_disk_rows_set_worker(path != 0);
        ds4_disk_rows_use_leader(path ? client : NULL);
        const bool read = hy4_engram_read(g, path ? sparse_fd : fd, path == 2);
        const int err = errno;
        if (nan_code < 0) {
            if (!read) {
                fprintf(stderr, "hy4 engram decode, %s: the engine's reader refused a finite table: %s\n",
                        name[path], strerror(err));
                failures++;
            } else {
                failures += hy4_engram_compare(g, table, name[path]);
            }
        } else if (read || err != EDOM) {
            fprintf(stderr, "hy4 engram decode, %s: a row holding code 0x%02x was %s, want refused with EDOM\n",
                    name[path], nan_code, read ? "read" : strerror(err));
            failures++;
        } else {
            printf("hy4 engram decode, %s: a row holding code 0x%02x is refused with EDOM\n", name[path], nan_code);
        }
    }
    return failures;
}

static int hy4_engram_decode_check(void) {
    uint8_t table[HY4_ENG_ROWS * HY4_N_PLE_HEAD_DIM];
    for (uint32_t i = 0; i < sizeof(table); i++) {
        const uint32_t c = i % 254u;
        table[i] = (uint8_t)(c >= 0x7Fu ? c + 1u : c);
    }
    char path[] = "tests/hy4_engram_rows.XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        fprintf(stderr, "hy4 engram decode: no table file: %s\n", strerror(errno));
        return 1;
    }
    unlink(path);
    uint8_t lead[HY4_ENG_OFFSET];
    memset(lead, 0x7F, sizeof(lead));
    struct ds4_hy4_graph *g = NULL;
    ds4_engine *leader = calloc(1, sizeof(*leader));
    ds4_engine *worker = calloc(1, sizeof(*worker));
    ds4_disk_rows_server server;
    memset(&server, 0, sizeof(server));
    ds4_tensor t;
    memset(&t, 0, sizeof(t));
    t.abs_offset = HY4_ENG_OFFSET;
    t.dim[0] = HY4_N_PLE_HEAD_DIM;
    t.dim[1] = HY4_ENG_ROWS;
    t.bytes = sizeof(table);
    int sv[2] = {-1, -1}, failures = 0;
    pthread_t tid;
    ds4_disk_rows_client *client = NULL;
    FILE *sparse = tmpfile();
    const int sparse_fd = sparse ? fileno(sparse) : -1;
    const uint64_t end = HY4_ENG_OFFSET + sizeof(table);
    if (sparse_fd < 0 || ftruncate(sparse_fd, (off_t)end) != 0 ||
        pwrite(fd, lead, sizeof(lead), 0) != (ssize_t)sizeof(lead) ||
        pwrite(fd, table, sizeof(table), HY4_ENG_OFFSET) != (ssize_t)sizeof(table) ||
        !(g = hy4_engram_graph()) || !leader || !worker || socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        fprintf(stderr, "hy4 engram decode: no table, graph or leader link\n");
        failures++;
    } else {
        leader->model.ngram_tensor = &t;
        leader->model.ngram_fd = fd;
        hy4_serve_job job = {sv[0], &server};
        if (!ds4_family_hy4.tp.disk_tables || !ds4_family_hy4.tp.disk_tables(leader, &server) || server.count != 1 ||
            !(client = ds4_disk_rows_client_open(sv[1])) || pthread_create(&tid, NULL, hy4_serve_main, &job) != 0) {
            fprintf(stderr, "hy4 engram decode: the leader did not serve its table\n");
            failures++;
        } else {
            const int client_fd = sv[1];
            worker->tp.disk_rows_leader = client;
            sv[1] = -1;
            if (setenv("DS4_TP_TABLES_FROM_LEADER", "1", 1) != 0) failures++;
            failures += hy4_engram_paths(g, fd, sparse_fd, client, table, -1);
            const struct { uint32_t row, at; uint8_t code; } nans[] = {{2, 10, 0x7F}, {1, 50, 0xFF}};
            for (size_t k = 0; k < sizeof(nans) / sizeof(nans[0]); k++) {
                const off_t at = HY4_ENG_OFFSET + (off_t)nans[k].row * HY4_N_PLE_HEAD_DIM + nans[k].at;
                if (pwrite(fd, &nans[k].code, 1, at) != 1) failures++;
                failures += hy4_engram_paths(g, fd, sparse_fd, client, table, nans[k].code);
                if (pwrite(fd, table + (at - HY4_ENG_OFFSET), 1, at) != 1) failures++;
            }
            ds4_engine_tp_unbind(worker);
            errno = 0;
            if (ds4_disk_rows_leader() || fcntl(client_fd, F_GETFD) != -1 || errno != EBADF) {
                fprintf(stderr, "hy4 engram decode: TP unbind left the leader connection installed or open\n");
                shutdown(sv[0], SHUT_RDWR);
                failures++;
            } else {
                if (hy4_engram_read(g, sparse_fd, false) || errno != EINVAL) {
                    fprintf(stderr, "hy4 engram decode: a worker without its leader accepted sparse local rows\n");
                    failures++;
                }
                ds4_disk_rows_set_worker(false);
                if (!hy4_engram_read(g, fd, false)) failures++;
                else failures += hy4_engram_compare(g, table, "local after TP unbind");
            }
            pthread_join(tid, NULL);
        }
    }
    if (sv[0] >= 0) close(sv[0]);
    if (sv[1] >= 0) close(sv[1]);
    free(leader);
    free(worker);
    if (g) hy4_graph_free(g);
    g_counted.on = false;
    if (sparse) fclose(sparse);
    close(fd);
    return failures ? 1 : 0;
}

static int hy4_positions_check(void) {
    static const uint32_t chunks[][3] = {{0, 7, 4}, {7, 1, 4}, {8, 3, 8}, {11, 1, 8}, {12, 2, 12}};
    struct ds4_hy4_graph *g = calloc(1, sizeof(*g));
    if (!g) return 1;
    g->cap = 8;
    int failures = 0;
    for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); i++) {
        const uint32_t pos0 = chunks[i][0], rows = chunks[i][1], want = chunks[i][2];
        if (!hy4_positions(g, g, 0, pos0, rows) || g->open_pos3[0] != want ||
            g->open_pos3[1] != want || g->open_pos3[2] != want) {
            fprintf(stderr, "hy4 positions: text rows %u..%u leave the open pool at (%u,%u,%u), not %u\n", pos0,
                    pos0 + rows, g->open_pos3[0], g->open_pos3[1], g->open_pos3[2], want);
            failures++;
        }
    }
    if (hy4_positions(g, g, g->cap - 1u, 0, 2) || hy4_positions(g, g, UINT32_MAX, 0, 2) ||
        hy4_positions(g, g, 0, UINT32_MAX - 1u, 2)) {
        fprintf(stderr, "hy4 positions: accepted a row span outside the destination or position range\n");
        failures++;
    }
    free(g);
    if (!failures) printf("hy4 positions: text chunks record the open pool's start\n");
    return failures != 0;
}

static bool hy4_fixture_layout(ds4_tensor *t, uint32_t type, uint32_t axis, uint64_t dim) {
    t->type = type;
    t->dim[axis] = dim;
    t->elements = 1;
    for (uint32_t d = 0; d < t->ndim; d++) t->elements *= t->dim[d];
    return tensor_nbytes(t->type, t->elements, &t->bytes);
}

static bool hy4_fixture_exits(pid_t child, int expected) {
    if (child < 0) return false;
    int status = 0;
    pid_t done;
    do { done = waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
    return done == child && WIFEXITED(status) && WEXITSTATUS(status) == expected;
}

static int hy4_vision_header_check(ds4_engine *e) {
    hy4_family_vision_bind(e);
    if (e->hy4_vision_weights.head_dim != 72u) {
        fprintf(stderr, "hy4 vision header: expected the shipped 72-wide attention heads\n");
        return 1;
    }
    const struct { const char *name; uint32_t type, axis; uint64_t dim; } bad[] = {
        { "v.image_newline", DS4_TENSOR_F16, 0, HY4_N_VISION_OUT },
        { "mm.2.bias", DS4_TENSOR_F32, 0, HY4_N_VISION_OUT - 1 },
        { "v.position_embd.weight", DS4_TENSOR_F32, 1, HY4_N_VISION_POS * HY4_N_VISION_POS + 1 },
        { "v.patch_embd.weight", DS4_TENSOR_F32, 0, HY4_N_VISION_PATCH - 1 },
        { "mm.0.weight", DS4_TENSOR_Q8_0, 0, HY4_N_VISION_MERGE },
    };
    const size_t n_bad_tensors = sizeof(bad) / sizeof(bad[0]);
    for (size_t i = 0; i <= n_bad_tensors; i++) {
        const bool bad_heads = i == n_bad_tensors;
        const char *name = bad_heads ? "clip.vision.attention.head_count" : bad[i].name;
        const pid_t child = fork();
        if (child == 0) {
            if (bad_heads) {
                ds4_kv *kv = model_find_kv(&e->vision_model, name);
                if (!kv || kv->type != GGUF_VALUE_UINT32) _exit(2);
                const uint8_t heads[4] = { 8, 0, 0, 0 };
                memcpy((uint8_t *)e->vision_model.map + kv->value_pos, heads, sizeof(heads));
            } else {
                ds4_tensor *t = required_tensor(&e->vision_model, name);
                if (!hy4_fixture_layout(t, bad[i].type, bad[i].axis, bad[i].dim)) _exit(2);
            }
            hy4_family_vision_bind(e);
            _exit(0);
        }
        if (!hy4_fixture_exits(child, 1)) {
            fprintf(stderr, "hy4 vision header: expected rejection for malformed %s\n", name);
            return 1;
        }
    }
    ds4_tensor *mm0 = required_tensor(&e->vision_model, "mm.0.weight");
    ds4_tensor *mm0_b = required_tensor(&e->vision_model, "mm.0.bias");
    ds4_tensor *mm2 = required_tensor(&e->vision_model, "mm.2.weight");
    const uint32_t types[] = { DS4_TENSOR_BF16, DS4_TENSOR_F16, DS4_TENSOR_F32 };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        const uint32_t hidden = 3073;
        if (!hy4_fixture_layout(mm0, mm0->type, 3, hidden) ||
            !hy4_fixture_layout(mm0_b, mm0_b->type, 0, hidden) ||
            !hy4_fixture_layout(mm2, types[i], mm2->ndim == 4 ? 2 : 0, hidden)) return 1;
        hy4_family_vision_bind(e);
        if (e->hy4_vision_weights.mm0_out != hidden || e->hy4_vision_weights.mm2_type != types[i]) return 1;
    }
    return 0;
}

static int hy4_engram_header_check(const ds4_model *m) {
    ds4_model header = *m;
    const char name[] = "per_layer_token_embd.weight";
    ds4_tensor table = { .name = { name, sizeof(name) - 1 }, .ndim = 2,
                         .dim = { HY4_N_PLE_HEAD_DIM }, .type = DS4_TENSOR_F8_E4M3 };
    uint64_t rows = 0;
    for (size_t i = 0; i < HY4_N_ENGRAM_TABLES * HY4_N_PLE_COLS; i++) {
        const uint64_t end = (uint64_t)g_hy4_offs[i] + g_hy4_primes[i];
        if (end > rows) rows = end;
    }
    header.tensors = &table;
    header.n_tensors = 1;
    header.ngram_fd = -1;
    for (uint64_t padding = 0; padding < 2 && rows + padding <= UINT32_MAX; padding++) {
        header.ngram_tensor = padding ? &table : NULL;
        table.dim[1] = rows + padding;
        table.elements = table.bytes = table.dim[0] * table.dim[1];
        config_validate_model(&header);
    }
    table.dim[1] = rows - 1;
    table.elements = table.bytes = table.dim[0] * table.dim[1];
    const pid_t child = fork();
    if (child == 0) {
        config_validate_model(&header);
        _exit(0);
    }
    if (!hy4_fixture_exits(child, 1)) {
        fprintf(stderr, "hy4 graph bytes: expected rejection for an Engram table one row short\n");
        return 1;
    }
    header.ngram_tensor = NULL;
    header.n_tensors = 0;
    config_validate_model(&header);
    return 0;
}

static bool hy4_engram_alias_load(const char *path, int fd, size_t page, const char *arch) {
    const size_t bytes = 2 * page;
    uint8_t *map = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return false;
    const uint64_t arch_len = strlen(arch);
    memcpy(map, &arch_len, sizeof(arch_len));
    memcpy(map + sizeof(arch_len), arch, (size_t)arch_len);
    const char key[] = "general.architecture", name[] = "per_layer_token_embd.weight";
    ds4_kv kv = { .key = { key, sizeof(key) - 1 }, .type = GGUF_VALUE_STRING, .value_pos = 0 };
    ds4_tensor table = { .name = { name, sizeof(name) - 1 }, .ndim = 2,
                         .dim = { HY4_N_PLE_HEAD_DIM, 1 }, .type = DS4_TENSOR_F8_E4M3,
                         .abs_offset = page, .bytes = HY4_N_PLE_HEAD_DIM };
    ds4_model m = { .map = map, .size = bytes, .file_size = bytes, .fd = fd, .ngram_fd = -1,
                    .kv = &kv, .n_kv = 1, .tensors = &table, .n_tensors = 1 };
    model_unmap_disk_table(&m, path, false);
    const bool ok = ds4_family_for_architecture(&m) == &ds4_family_hy4 &&
                    m.ngram_tensor == &table && m.ngram_fd >= 0 && m.size == page;
    if (m.ngram_map) munmap((void *)m.ngram_map, (size_t)m.ngram_map_bytes);
    if (m.ngram_fd >= 0) close(m.ngram_fd);
    munmap(map, (size_t)m.size);
    return ok;
}

static bool hy4_engram_alias_check(void) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return false;
    char path[] = "tests/hy4_engram_alias.XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return false;
    const bool ready = ftruncate(fd, (off_t)page * 2) == 0;
    const pid_t child = ready ? fork() : -1;
    if (child == 0)
        _exit(hy4_engram_alias_load(path, fd, (size_t)page, HY4_ARCH) &&
              hy4_engram_alias_load(path, fd, (size_t)page, HY4_ARCH_ALT) ? 0 : 2);
    close(fd);
    const bool ok = hy4_fixture_exits(child, 0);
    unlink(path);
    if (!ok) fprintf(stderr, "hy4 graph bytes: both HY4 architecture names must open the disk-only Engram table\n");
    return ok;
}

static bool hy4_bind_header_check(const ds4_model *m) {
    char gate[96], value[96];
    uint32_t sparse = 1;
    while (sparse < HY4_N_TRUNK && !ds4_hy4_layer_is_sparse(sparse)) sparse++;
    if (sparse == HY4_N_TRUNK) return false;
    snprintf(gate, sizeof(gate), "blk.%u.indexer_compressor_gate.weight", sparse);
    snprintf(value, sizeof(value), "blk.%u.indexer_compressor_value.weight", sparse);
    const struct { const char *name; uint32_t type, axis; uint64_t dim; } bad[] = {
        { "token_embd.weight", DS4_TENSOR_F16, 0, HY4_N_EMBD },
        { "token_embd.weight", DS4_TENSOR_Q6_K, 0, HY4_N_EMBD },
        { gate, DS4_TENSOR_Q4_K, 0, HY4_N_INDEXER_HEAD_DIM },
        { value, DS4_TENSOR_Q5_K, 0, HY4_N_INDEXER_HEAD_DIM },
        { value, DS4_TENSOR_Q6_K, 0, HY4_N_INDEXER_HEAD_DIM },
        { "output_hc_fn.weight", DS4_TENSOR_F32, 1, HY4_N_HC * 2 },
        { "output_hc_base.weight", DS4_TENSOR_F16, 0, HY4_N_HC },
        { "output_hc_scale.weight", DS4_TENSOR_F32, 0, 2 },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        const pid_t child = fork();
        if (child == 0) {
            ds4_tensor *t = required_tensor(m, bad[i].name);
            if (!hy4_fixture_layout(t, bad[i].type, bad[i].axis, bad[i].dim)) _exit(2);
            ds4_weights w;
            weights_bind(&w, m, false, 0, UINT32_MAX, true, false);
            _exit(0);
        }
        if (!hy4_fixture_exits(child, 1)) {
            fprintf(stderr, "hy4 graph bytes: bound malformed %s\n", bad[i].name);
            return false;
        }
    }
    const char *const head[] = {
        "output_norm.weight", "output.weight", "output_hc_fn.weight",
        "output_hc_base.weight", "output_hc_scale.weight",
    };
    for (size_t i = 0; i < sizeof(head) / sizeof(head[0]); i++) {
        for (unsigned optional = 0; optional < 2; optional++) {
            const pid_t child = fork();
            if (child == 0) {
                for (size_t j = 0; j < sizeof(head) / sizeof(head[0]); j++)
                    if (optional ? j != i : j == i) required_tensor(m, head[j])->name.len = 0;
                ds4_weights w;
                weights_bind(&w, m, true, sparse, sparse, !optional, optional);
                _exit(0);
            }
            if (!hy4_fixture_exits(child, 1)) {
                fprintf(stderr, "hy4 graph bytes: accepted an incomplete %s head around %s\n",
                        optional ? "optional" : "required", head[i]);
                return false;
            }
        }
    }
    const pid_t child = fork();
    if (child == 0) {
        ds4_weights w;
        ds4_engine *e = calloc(1, sizeof(*e));
        if (!e) _exit(2);
        e->model = *m;
        ds4_tensor *token = required_tensor(m, "token_embd.weight");
        const uint32_t types[] = { DS4_TENSOR_Q4_0, DS4_TENSOR_Q4_K, DS4_TENSOR_Q8_0 };
        for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
            if (!hy4_fixture_layout(token, types[i], 0, HY4_N_EMBD)) _exit(2);
            if (!g_ds4_family->load.check(e, NULL, NULL, NULL)) _exit(2);
            weights_bind(&w, m, true, 0, 0, false, true);
            if (!weights_have_output_head(&w)) _exit(2);
        }
        ds4_tensor *projection = required_tensor(m, "output.weight");
        if (!hy4_fixture_layout(projection, DS4_TENSOR_Q4_0, 0, HY4_N_EMBD) ||
            g_ds4_family->load.check(e, NULL, NULL, NULL)) _exit(2);
        free(e);
        token->name.len = 0;
        for (size_t i = 0; i < sizeof(head) / sizeof(head[0]); i++) required_tensor(m, head[i])->name.len = 0;
        for (unsigned optional = 0; optional < 2; optional++) {
            weights_bind(&w, m, true, sparse, sparse, false, optional);
            if (w.token_embd || weights_have_output_head(&w) || weights_have_partial_output_head(&w)) _exit(2);
        }
        _exit(0);
    }
    const bool ok = hy4_fixture_exits(child, 0);
    if (!ok) fprintf(stderr, "hy4 graph bytes: refused a supported gather type or a headless slice\n");
    return ok;
}

static bool hy4_startup_sharing_check(ds4_engine *e, uint32_t ctx) {
    const uint32_t cap = hy4_prefill_cap(ctx);
    bool ok = hy4_tile_scratch_bytes(95u, HY4_N_TRUNK - 1u, false) == 0 &&
              hy4_tile_scratch_bytes(95u, HY4_N_TRUNK - 1u, true) == 0;
    if (hy4_moe_tiles() && !hy4_moe_per_row())
        ok = ok && hy4_tile_scratch_bytes(96u, HY4_N_TRUNK - 1u, false) != 0;
    for (unsigned mode = 0; ok && mode < 4; mode++) {
        const uint32_t world = mode == 0 ? 0u : 3u;
        const bool experts_only = mode == 2;
        g_hy4_tp_world = world;
        g_hy4_tp_worker = mode >= 2;
        g_hy4_tp_arm = mode == 3 ? HY4_TP_HEADS : HY4_TP_EXPERTS;
        ds4_context_memory base;
        if (!hy4_family_slice_context(e, (int)ctx, &base)) {
            ok = false;
            break;
        }
        if (experts_only) {
            ds4_context_memory streamed;
            e->ssd_streaming = true;
            ok = hy4_family_slice_context(e, (int)ctx, &streamed) &&
                 streamed.process_scratch_bytes == base.process_scratch_bytes &&
                 streamed.total_bytes == base.total_bytes;
            e->ssd_streaming = false;
        }
        const uint64_t link = world == 0 ? 0 :
            ds4_tp_slab_layout_bytes(DS4_N_LAYER, DS4_N_EMBD, 13824u, world - 1u) + DS4_N_EMBD * sizeof(float);
        const uint64_t exchange = experts_only ? 0 : hy4_tp_scratch_bytes(cap, world);
        const uint64_t first = base.total_bytes + link + exchange;
        for (unsigned share = 0; ok && share < 2; share++) {
            const uint64_t workspace = share ? base.shared_scratch_bytes + exchange : 0;
            const uint64_t process = base.process_scratch_bytes + link;
            const uint64_t extra = first - process - workspace;
            e->share_session_prefill_workspace = share != 0;
            e->placement_session_count_hint = 1;
            ds4_startup_memory cold, two;
            ds4_engine_startup_memory(e, ctx, &cold);
            e->placement_session_count_hint = 2;
            ds4_engine_startup_memory(e, ctx, &two);
            ok = cold.mem.total_bytes == first && cold.mem.process_scratch_bytes == process &&
                 cold.shared_bytes == process + workspace &&
                 two.total == cold.total + extra && two.further_session_bytes == extra;
        }
    }
    g_hy4_tp_world = 0;
    g_hy4_tp_worker = false;
    g_hy4_tp_arm = HY4_TP_EXPERTS;
    return ok;
}

static bool hy4_prefill_half_check(const ds4_model *m) {
    uint32_t window = 0;
    while (window < HY4_N_TRUNK && ds4_hy4_layer_n_head(window) != 64u) window++;
    if (window == HY4_N_TRUNK) return false;
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return false;
    e->backend = DS4_BACKEND_METAL;
    e->ssd_streaming = true;
    e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    e->distributed.layers.set = true;
    e->distributed.layers.start = e->distributed.layers.end = window;
    weights_bind(&e->weights, m, true, window, window, false, false);
    ds4_layer_weights *l = &e->weights.layer[window];
    ds4_tensor out = *l->attn_output_a, k = *l->attn_k_b, v = *l->attn_v_b;
    out.type = k.type = v.type = DS4_TENSOR_Q8_0;
    l->attn_output_a = &out;
    l->attn_k_b = &k;
    l->attn_v_b = &v;
    const char *kernel = getenv("DS4_CORE_MM_KERNEL");
    const bool ragged = (!kernel || strcmp(kernel, "staged") == 0) && ds4_env_flag("DS4_CORE_MM_STAGED_SMALL", true);
    ds4_context_memory small, capacity, head, key, resident, no_units;
    const uint64_t extra = hy4_tile_scratch_bytes(96, window, false);
    bool ok = hy4_family_slice_context(e, 64, &small) &&
              small.process_scratch_bytes == 2ull * 64u * 64u * 256u &&
              hy4_family_slice_context(e, 65, &capacity) &&
              capacity.process_scratch_bytes == 2ull * (ragged ? 65u : 64u) * 64u * 256u &&
              hy4_family_slice_context(e, 96, &head) &&
              head.process_scratch_bytes == 2ull * 96u * 64u * (hy4_rowdot_mm() ? 512u : 256u) + extra;
    if (hy4_rowdot_mm()) {
        out.type = v.type = DS4_TENSOR_F32;
        ok = ok && hy4_family_slice_context(e, 96, &key) &&
             key.process_scratch_bytes == 2ull * (96u * 64u * 256u - 64u) + extra;
        out.type = v.type = DS4_TENSOR_Q8_0;
    }
    e->ssd_streaming = false;
    if (ok) {
        ok = hy4_family_slice_context(e, 96, &resident) &&
             resident.process_scratch_bytes == head.process_scratch_bytes &&
             resident.total_bytes == head.total_bytes &&
             resident.shared_scratch_bytes == head.shared_scratch_bytes;
    }
    e->ssd_streaming = true;
    e->quality = true;
    ok = ok && hy4_family_slice_context(e, 96, &no_units) && no_units.process_scratch_bytes == 0;
    free(e);
    if (!ok) fprintf(stderr, "hy4 graph bytes: shared half activation or routed tile admission differs\n");
    return ok;
}

static uint64_t hy4_fixture_topk_bytes(uint32_t ctx, uint32_t rows, uint32_t ls, uint32_t le) {
    uint32_t sparse = 0;
    for (uint32_t il = ls; il <= le; il++) sparse += ds4_hy4_layer_is_sparse(il);
    const uint32_t pools = (ctx + 3u) / 4u;
    const bool rank_check = getenv("DS4_METAL_TOPK_RANK_CHECK") && !getenv("DS4_METAL_DISABLE_TOPK_RANK");
    return ds4_hy4_topk_process_bytes(pools, pools < 511u ? pools : 511u, rows, sparse, rank_check);
}

static bool hy4_mm_admission_at(ds4_engine *e, uint32_t ctx, uint32_t chunk, uint64_t expected) {
    hy4_set_prefill_chunk(chunk);
    ds4_context_memory m;
    if (!hy4_family_slice_context(e, (int)ctx, &m)) return false;
    const uint32_t rows = ctx < m.prefill_cap ? ctx : m.prefill_cap;
    if (!e->quality)
        expected += hy4_tile_scratch_bytes(rows, e->distributed.layers.end, false);
    expected += hy4_fixture_topk_bytes(ctx, rows, e->distributed.layers.start, e->distributed.layers.end);
    if (m.process_scratch_bytes == expected) return true;
    fprintf(stderr, "hy4 graph bytes: ctx %u chunk %u layer %u needs %llu process bytes, got %llu\n",
            ctx, chunk, e->distributed.layers.start, (unsigned long long)expected,
            (unsigned long long)m.process_scratch_bytes);
    return false;
}

static bool hy4_mm_fallback_check(const ds4_model *m) {
    const pid_t child = fork();
    if (child != 0) {
        int status = 0;
        pid_t done;
        do { done = child > 0 ? waitpid(child, &status, 0) : -1; } while (done < 0 && errno == EINTR);
        return done > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    uint32_t window = 0;
    while (window < HY4_N_TRUNK && ds4_hy4_layer_n_head(window) != 64u) window++;
    if (window == HY4_N_TRUNK) _exit(1);
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) _exit(1);
    e->backend = DS4_BACKEND_METAL;
    e->ssd_streaming = true;
    e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    e->distributed.layers.set = true;
    e->distributed.layers.start = e->distributed.layers.end = window;
    weights_bind(&e->weights, m, true, window, window, false, false);
    ds4_layer_weights *l = &e->weights.layer[window];
    ds4_tensor out = *l->attn_output_a, q = *l->attn_q_b;
    out.type = q.type = DS4_TENSOR_Q8_0;
    *l = (ds4_layer_weights){.attn_norm = l->attn_norm, .attn_output_a = &out};
    const uint64_t prefix = 192ull * 16384u * 2u;
    bool ok = setenv("DS4_CORE_MM_KERNEL", "rhs", 1) == 0 &&
              setenv("DS4_CORE_MM_TAIL", "1", 1) == 0 &&
              setenv("DS4_METAL_Q8_MV_EXT_MAX_TOKENS", "16", 1) == 0 &&
              hy4_mm_admission_at(e, 1024, 192, prefix) &&
              hy4_mm_admission_at(e, 1024, 193, prefix + 3538944u);
    l->attn_q_b = &q;
    ok = ok && hy4_mm_admission_at(e, 1024, 193, prefix + 5242880u) &&
         hy4_mm_admission_at(e, 1024, 224, 224ull * 16384u * 2u + 5242880u) &&
         setenv("DS4_CORE_MM_TAIL", "0", 1) == 0 &&
         hy4_mm_admission_at(e, 1024, 193, prefix) &&
         setenv("DS4_CORE_MM_TAIL", "1", 1) == 0 &&
         setenv("DS4_CORE_MM_KERNEL", "staged", 1) == 0 &&
         hy4_mm_admission_at(e, 1024, 193, 193ull * 16384u * 2u) &&
         unsetenv("DS4_CORE_MM_KERNEL") == 0 &&
         hy4_mm_admission_at(e, 1024, 193, 193ull * 16384u * 2u + 5242880u);

    e->distributed.layers.start = e->distributed.layers.end = 0;
    weights_bind(&e->weights, m, true, 0, 0, false, false);
    l = &e->weights.layer[0];
    out = *l->attn_output_a;
    out.type = DS4_TENSOR_Q8_0;
    ds4_tensor down = *l->ffn_down;
    down.type = DS4_TENSOR_BF16;
    *l = (ds4_layer_weights){.attn_norm = l->attn_norm, .attn_output_a = &out, .ffn_down = &down};
    const char wide[] = "DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE";
    const char multi[] = "DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI";
    const char splitk[] = "DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK";
    const char limit[] = "DS4_METAL_GLM53_BF16_SPLITK_MAX_ROWS";
    const uint64_t q8 = 1048576u, bf16 = 1769472u, tail = 3047424u;
    ok = ok && setenv("DS4_CORE_MM_KERNEL", "rhs", 1) == 0 &&
         setenv("DS4_CORE_MM_TAIL", "0", 1) == 0 &&
         setenv("DS4_GLM53_BF16_CORE", "1", 1) == 0 &&
         setenv("DS4_GLM53_BF16_NARROW_CORE", "1", 1) == 0 &&
         unsetenv(wide) == 0 && unsetenv(multi) == 0 && unsetenv(splitk) == 0 &&
         hy4_mm_admission_at(e, 64, 0, q8) &&
         setenv(wide, "1", 1) == 0 && hy4_mm_admission_at(e, 64, 0, bf16) &&
         unsetenv(wide) == 0 &&
         setenv(multi, "1", 1) == 0 && hy4_mm_admission_at(e, 64, 0, bf16) &&
         unsetenv(multi) == 0 && setenv(splitk, "1", 1) == 0 &&
         setenv(limit, "3072", 1) == 0 && hy4_mm_admission_at(e, 64, 0, q8) &&
         setenv(limit, "3073", 1) == 0 && hy4_mm_admission_at(e, 64, 0, bf16) &&
         setenv("DS4_CORE_MM_TAIL", "1", 1) == 0 &&
         hy4_mm_admission_at(e, 64, 64, bf16 + tail) &&
         hy4_mm_admission_at(e, 32, 0, bf16 / 2u) &&
         hy4_mm_admission_at(e, 33, 0, bf16 / 2u + tail) &&
         setenv("DS4_CORE_MM_KERNEL", "staged", 1) == 0 &&
         hy4_mm_admission_at(e, 33, 0, 33ull * 13824u * 2u) &&
         setenv("DS4_CORE_MM_KERNEL", "rhs", 1) == 0 &&
         setenv("DS4_GLM53_BF16_NARROW_CORE", "0", 1) == 0 &&
         hy4_mm_admission_at(e, 33, 0, bf16 / 2u) &&
         setenv("DS4_GLM53_BF16_CORE", "0", 1) == 0 && hy4_mm_admission_at(e, 64, 0, q8);
    e->quality = true;
    ok = ok && hy4_mm_admission_at(e, 1024, 224, 0);
    free(e);
    _exit(ok ? 0 : 1);
}

static bool hy4_streaming_headroom_check(const ds4_model *m) {
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return false;
    e->backend = DS4_BACKEND_METAL;
    e->prefill_chunk = g_hy4_chunk;
    weights_bind(&e->weights, m, true, 0, UINT32_MAX, true, false);
    uint64_t triplet = 0;
    bool ok = ds4_streaming_routed_expert_bytes(&e->weights, &triplet) && triplet != 0;
    const uint64_t expected = 2u * HY4_N_EXPERT * triplet;
    ok = ok && hy4_streaming_prefill_headroom_bytes(e) == expected &&
         e->ssd_streaming_prefill_headroom_bytes == 0;
    e->ssd_streaming = true;
    e->ssd_streaming_cache_bytes = (uint64_t)16 << 30;
    ok = ok && ds4_engine_configure_streaming_cache_budget(e) &&
         e->ssd_streaming_prefill_headroom_bytes == expected &&
         e->ssd_streaming_cache_bytes != 0 && e->ssd_streaming_cache_experts != 0;
    if (ok) {
        const uint64_t cache = e->ssd_streaming_cache_bytes;
        const uint64_t peak = hy4_streaming_expert_peak_bytes(e, 65536, cache);
        const uint64_t overhead = peak > cache ? peak - cache : 0;
        ok = ds4_engine_streaming_expert_reserve_bytes(e, 65536, cache) ==
             ds4_add_sat_u64(overhead, expected);
    }
    e->ssd_streaming_cache_bytes = 1u << 20;
    e->ssd_streaming_cache_experts = 0;
    ok = ok && ds4_engine_configure_streaming_cache_budget(e) &&
         e->ssd_streaming_prefill_headroom_bytes == 0;
    weights_bind(&e->weights, m, true, 1, 1, false, false);
    uint64_t one_triplet = 0;
    ok = ok && ds4_streaming_routed_expert_bytes(&e->weights, &one_triplet);
    e->ssd_streaming_cache_bytes = (uint64_t)16 << 30;
    e->ssd_streaming_cache_experts = 0;
    ok = ok && ds4_engine_configure_streaming_cache_budget(e) &&
         one_triplet != 0 &&
         e->ssd_streaming_prefill_headroom_bytes == 2u * HY4_N_EXPERT * one_triplet;
    free(e);
    if (!ok) fprintf(stderr, "hy4 graph bytes: streaming prefill headroom is not two largest-layer slots\n");
    return ok;
}

static bool hy4_startup_check(const ds4_model *m) {
    const uint32_t ctx = 262144u;
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return false;
    const int saved_compare = g_hy4_moe_per_row;
    g_hy4_moe_per_row = 0;
    e->backend = DS4_BACKEND_METAL;
    e->prefill_chunk = g_hy4_chunk;
    ds4_context_memory unbound;
    bool ok = !hy4_family_slice_context(e, ctx, &unbound) &&
              !streaming_dense_slice(&e->weights);
    weights_bind(&e->weights, m, true, 0, 0, false, false);
    const ds4_map_plan plan = {.kind = DS4_MAP_SLICE, .layer_start = 0, .layer_end = 0};
    ds4_model_map_span_vec spans = {0};
    ok = map_plan_spans(&plan, &e->weights, m, &spans) && ok;
    for (uint32_t i = 0; i < spans.len; i++)
        e->startup_model_span_bytes += spans.v[i].end - spans.v[i].off;
    free(spans.v);

    const uint32_t cap = hy4_prefill_cap(ctx);
    const uint64_t slice_process = hy4_prefill_mm_scratch_bytes(cap, 0, 0, &e->weights, false);
    const uint64_t slice = hy4_layers_context(ctx, cap, 0, 0, slice_process).total_bytes;
    const uint64_t fitting = e->startup_model_span_bytes + slice;
    const ds4_distributed_role roles[] = {DS4_DISTRIBUTED_NONE, DS4_DISTRIBUTED_COORDINATOR};
    for (size_t i = 0; ok && i < sizeof(roles) / sizeof(roles[0]); i++) {
        e->distributed.role = roles[i];
        e->distributed.layers.set = roles[i] != DS4_DISTRIBUTED_NONE;
        e->ssd_streaming = false;
        ok = ds4_engine_memory_admit(e, ctx, NULL, fitting) &&
             e->launch_session_bytes == slice &&
             !ds4_engine_memory_admit(e, ctx, NULL, fitting - 1u);
        e->ssd_streaming = true;
        for (unsigned mode = 0; ok && mode < 3; mode++) {
            e->ssd_streaming_cache_bytes = mode == 1 ? UINT64_C(8) << 30 : 0;
            e->ssd_streaming_cache_experts = mode == 2 ? 17u : 0;
            ok = ds4_engine_configure_streaming_auto_cache(e, ctx) &&
                 ds4_engine_configure_streaming_cache_budget(e) &&
                 e->ssd_streaming && e->ssd_streaming_cache_bytes == 0 &&
                 e->ssd_streaming_cache_experts == 0 && e->ssd_streaming_prefill_headroom_bytes == 0 &&
                 ds4_engine_streaming_expert_reserve_bytes(e, ctx, 0) == 0;
        }
    }
    if (ok) {
        weights_bind(&e->weights, m, true, 1, 1, false, false);
        e->distributed.layers.start = e->distributed.layers.end = 1;
        e->ssd_streaming_cache_experts = 1;
        ok = ds4_engine_configure_streaming_cache_budget(e) && e->ssd_streaming_cache_experts == 1;
        uint64_t triplet = 0;
        ok = ok && ds4_streaming_routed_expert_bytes(&e->weights, &triplet);
        if (ok) {
            const uint64_t page = (uint64_t)getpagesize();
            const uint64_t cold = (triplet + 6u * (page - 1u)) / page * page +
                                  (13824u + page - 1u) / page * page;
            const uint64_t slot = hy4_streaming_slot_bytes(triplet);
            const uint64_t target_cache = HY4_N_EXPERT_USED * slot;
            e->ssd_streaming_cache_bytes = slot - 1u;
            ok = ds4_engine_configure_streaming_cache_budget(e) &&
                 e->ssd_streaming_cache_experts == 0 && e->ssd_streaming_cache_bytes == 0 &&
                 ds4_engine_streaming_expert_reserve_bytes(e, ctx, 0) == cold;
            e->ssd_streaming_cache_bytes = target_cache;
            ok = ok && ds4_engine_configure_streaming_cache_budget(e) &&
                 e->ssd_streaming_cache_experts == HY4_N_EXPERT_USED &&
                 e->ssd_streaming_cache_bytes == target_cache &&
                 e->ssd_streaming_prefill_headroom_bytes == 0;
            const uint64_t cached = target_cache + 3u * HY4_N_EXPERT * sizeof(uint64_t) +
                                    (uint64_t)cap * HY4_N_EXPERT_USED * sizeof(int32_t);
            const uint64_t reserve = ds4_engine_streaming_expert_reserve_bytes(e, ctx, target_cache);
            ok = ok && ds4_engine_dynamic_expert_cache_bytes(e) + reserve == (cached > cold ? cached : cold);
            const uint64_t packed = HY4_N_EXPERT_USED * (triplet + sizeof(int32_t));
            const uint64_t compare = (packed + page - 1u) / page * page + 3u * HY4_N_EXPERT_USED * 48u;
            g_hy4_moe_per_row = 1;
            for (unsigned mode = 0; ok && mode < 3; mode++) {
                e->ssd_streaming_cache_experts = mode == 1 ? HY4_N_EXPERT_USED : 0;
                e->ssd_streaming_cache_bytes = mode == 2 ? 8ull << 30 : 0;
                ok = ds4_engine_configure_streaming_auto_cache(e, ctx) &&
                     ds4_engine_configure_streaming_cache_budget(e) &&
                     e->ssd_streaming_cache_experts == 0 && e->ssd_streaming_cache_bytes == 0 &&
                     ds4_engine_streaming_expert_reserve_bytes(e, ctx, 0) == compare;
            }
            g_hy4_moe_per_row = 0;
        }
        e->ssd_streaming_cache_experts = 1;
        e->ssd_streaming_cache_bytes = 0;
        e->weights.layer[1].ffn_gate_exps = NULL;
        ok = ok && !ds4_engine_configure_streaming_cache_budget(e);
    }
    if (ok) {
        weights_bind(&e->weights, m, false, 0, UINT32_MAX, true, false);
        e->distributed.role = DS4_DISTRIBUTED_NONE;
        e->ssd_streaming_cache_experts = 1;
        uint64_t experts = 0;
        uint32_t layers = 0;
        ok = ds4_engine_configure_streaming_cache_budget(e) && e->ssd_streaming_cache_experts == 1 &&
             ds4_streaming_cacheable_expert_count(&e->weights, &experts, &layers) &&
             layers == HY4_N_TRUNK - HY4_N_LEADING_DENSE &&
             experts == (uint64_t)layers * HY4_N_EXPERT;
        e->ssd_streaming = false;
        const uint32_t last = HY4_N_TRUNK - 1u;
        const uint64_t whole_process = hy4_tile_scratch_bytes(cap, last, false) +
            hy4_prefill_mm_scratch_bytes(cap, 0, last, &e->weights, false);
        const uint64_t whole = hy4_layers_context(ctx, cap, 0, last, whole_process).total_bytes;
        ok = ok && !ds4_engine_memory_admit(e, ctx, NULL, fitting) && e->launch_session_bytes == whole;
        ok = ok && hy4_startup_sharing_check(e, 1048576u) && hy4_prefill_half_check(m) && hy4_mm_fallback_check(m);
    }
    g_hy4_moe_per_row = saved_compare;
    free(e);
    if (!ok) fprintf(stderr, "hy4 graph bytes: startup slice admission or streaming cache policy differs\n");
    return ok;
}

static bool hy4_topk_admission_check(const ds4_model *m) {
    const uint32_t ctxs[] = {262140u, 262144u, 262145u, 1048576u};
    const uint64_t sort[] = {33538048u, 33538048u, 67092480u, 134201344u};
    for (unsigned radix = 0; radix < 2; radix++) {
        const pid_t child = fork();
        if (child != 0) {
            if (hy4_fixture_exits(child, 0)) continue;
            fprintf(stderr, "hy4 graph bytes: sparse top-k admission differs with radix %s\n", radix ? "on" : "off");
            return false;
        }
        if (setenv("DS4_HY4_TOPK_RADIX", radix ? "1" : "0", 1) || unsetenv("DS4_METAL_TOPK_RANK_CHECK")) _exit(2);
        ds4_engine *e = calloc(1, sizeof(*e));
        if (!e) _exit(2);
        e->backend = DS4_BACKEND_METAL;
        e->quality = e->ssd_streaming = true;
        e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
        e->distributed.layers.set = true;
        bool ok = true;
        for (unsigned kind = 0; ok && kind < 2; kind++) {
            uint32_t layer = 0;
            while (layer < HY4_N_TRUNK && ds4_hy4_layer_is_sparse(layer) != (kind != 0)) layer++;
            if (layer == HY4_N_TRUNK) _exit(2);
            e->distributed.layers.start = e->distributed.layers.end = layer;
            weights_bind(&e->weights, m, true, layer, layer, false, false);
            for (uint32_t chunk = 128u; ok && chunk <= 4096u; chunk *= 32u) {
                hy4_set_prefill_chunk(chunk);
                for (size_t i = 0; ok && i < sizeof(ctxs) / sizeof(*ctxs); i++) {
                    ds4_context_memory bytes;
                    const uint64_t expected = kind ? sort[i] : 0u;
                    ok = hy4_family_slice_context(e, (int)ctxs[i], &bytes) &&
                         bytes.prefill_cap == chunk && bytes.process_scratch_bytes == expected;
                    if (!ok)
                        fprintf(stderr, "hy4 graph bytes: ctx %u layer %u chunk %u did not reserve %llu top-k bytes\n",
                                ctxs[i], layer, chunk, (unsigned long long)expected);
                }
            }
        }
        free(e);
        _exit(ok ? 0 : 1);
    }
    return true;
}

static bool hy4_topk_chunk_check(void) {
    enum { MAX_ROWS = 69, MAX_POOLS = 65537, TOP = 511, RATIO = 4, WIDTH = (TOP + 1) * RATIO };
    const uint64_t score_bytes = (uint64_t)MAX_ROWS * MAX_POOLS * sizeof(float);
    const uint64_t expanded_bytes = (uint64_t)MAX_ROWS * WIDTH * sizeof(uint32_t);
    float *scores = malloc(score_bytes);
    uint32_t *got = malloc(expanded_bytes), *ref = malloc(expanded_bytes);
    uint32_t expected[MAX_ROWS][TOP];
    ds4_gpu_tensor *src = ds4_gpu_tensor_alloc(score_bytes);
    ds4_gpu_tensor *picked = ds4_gpu_tensor_alloc((uint64_t)MAX_ROWS * TOP * sizeof(uint32_t));
    ds4_gpu_tensor *expanded = ds4_gpu_tensor_alloc(expanded_bytes);
    bool ok = scores && got && ref && src && picked && expanded;
    const bool radix = ds4_gpu_hy4_topk_expand_takes(TOP, TOP);
    ok = ok && ds4_gpu_hy4_topk_expand_takes(TOP, 65535u) == radix &&
         ds4_gpu_hy4_topk_expand_takes(TOP, 65536u) == radix &&
         !ds4_gpu_hy4_topk_expand_takes(TOP, 65537u);
    if (!ok) fprintf(stderr, "hy4 graph bytes: bounded top-k setup or radix boundary differs\n");
    static const struct { uint32_t rows, pools; } cases[] = {
        {31, 65535}, {32, 65536}, {33, 65537}, {69, 65537}, {33, 2053}, {33, 511},
    };
    for (size_t i = 0; ok && i < sizeof(cases) / sizeof(*cases); i++) {
        const uint32_t rows = cases[i].rows, pools = cases[i].pools;
        const uint32_t pos0 = (pools - 1u) * RATIO + 1u - (rows - 1u);
        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t live = (pos0 + r) / RATIO;
            float *row = scores + (uint64_t)r * pools;
            for (uint32_t p = 0; p < pools; p++) row[p] = p < live ? (float)p : -FLT_MAX;
            if (pools >= 65535u) {
                for (uint32_t k = 0; k <= TOP; k++) {
                    const uint32_t pair = k / 2u, shift = (53u * pair + 37u * r) % 256u;
                    const uint32_t p = k % 2u ? live - 1u - pair : shift;
                    row[p] = (float)(pools + TOP - pair);
                    if (k < TOP) expected[r][k] = p;
                }
            } else {
                for (uint32_t k = 0; k < TOP; k++)
                    expected[r][k] = k < live ? live - 1u - k : UINT32_MAX;
            }
        }
        const uint64_t selected = (uint64_t)rows * WIDTH * sizeof(uint32_t);
        ok = ds4_gpu_tensor_write(src, 0, scores, (uint64_t)rows * pools * sizeof(float));
        for (unsigned arm = 0; ok && arm < 2; arm++) {
            const bool chunked = arm == 0;
            uint32_t *const out = chunked ? got : ref;
            const uint64_t pick_bytes = (uint64_t)rows * TOP * sizeof(uint32_t);
            memset(out, 0xff, pick_bytes);
            if (!ds4_gpu_tensor_write(picked, 0, out, pick_bytes)) {
                ok = false;
                break;
            }
            memset(out, 0xa5, selected);
            ok = ds4_gpu_tensor_write(expanded, 0, out, selected) && ds4_gpu_begin_commands();
            if (!ok) break;
            ok = chunked ? ds4_gpu_indexer_topk_chunked_tensor(picked, src, pools, rows, TOP, HY4_TOPK_SORT_ROWS)
                         : ds4_gpu_indexer_topk_tensor(picked, src, pools, rows, TOP);
            ok = ok && ds4_gpu_hy4_pool_expand_tensor(expanded, picked, TOP, pools, pos0, rows, RATIO);
            ok = ds4_gpu_end_commands() && ok && ds4_gpu_tensor_read(expanded, 0, out, selected);
        }
        ok = ok && memcmp(got, ref, selected) == 0;
        for (uint32_t r = 0; ok && r < rows; r++) {
            const uint32_t tail = (pos0 + r) / RATIO;
            for (uint32_t k = 0; ok && k <= TOP; k++) {
                const uint32_t pool = k == TOP ? tail : expected[r][k];
                for (uint32_t j = 0; ok && j < RATIO; j++)
                    ok = got[(uint64_t)r * WIDTH + k * RATIO + j] ==
                         (pool == UINT32_MAX ? UINT32_MAX : pool * RATIO + j);
            }
        }
        if (!ok) fprintf(stderr, "hy4 graph bytes: bounded top-k differs at %u pools and %u rows\n", pools, rows);
    }
    ds4_gpu_tensor_free(expanded);
    ds4_gpu_tensor_free(picked);
    ds4_gpu_tensor_free(src);
    free(ref);
    free(got);
    free(scores);
    return ok;
}

static bool hy4_tensor_fixture_write(const ds4_weights *weights) {
    const uint32_t ctx = 262144u;
    const struct {
        uint32_t chunk, world, kv_elem;
        bool heads;
    } cases[] = {{0, 2, 2, false}, {0, 3, 2, false}, {0, 2, 2, true},
                 {0, 2, 4, false}, {4096, 2, 2, false}};
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return false;
    e->backend = DS4_BACKEND_METAL;
    e->weights = *weights;
    e->share_session_prefill_workspace = true;
    const uint32_t saved_chunk = g_hy4_chunk;
    const int saved_kv = g_hy4_kv_half;
    const int saved_compare = g_hy4_moe_per_row;
    g_hy4_moe_per_row = 0;
    bool ok = true;
    printf(",\"tensor\":[");
    for (size_t i = 0; ok && i < sizeof(cases) / sizeof(cases[0]); i++) {
        const uint32_t world = cases[i].world;
        hy4_set_prefill_chunk(cases[i].chunk);
        e->prefill_chunk = g_hy4_chunk;
        g_hy4_kv_half = cases[i].kv_elem == 2;
        g_hy4_tp_world = g_counted_tp_world = world;
        g_hy4_tp_arm = cases[i].heads ? HY4_TP_HEADS : HY4_TP_EXPERTS;
        const uint32_t cap = hy4_prefill_cap(ctx), last = HY4_N_TRUNK - 1u;
        const uint64_t tiles = hy4_tile_scratch_bytes(cap, last, true);
        const uint64_t slab = ds4_tp_slab_layout_bytes(DS4_N_LAYER, DS4_N_EMBD, 13824u, world - 1u);
        uint64_t held[2], further[2];
        for (unsigned worker = 0; ok && worker < 2; worker++) {
            g_hy4_tp_worker = worker != 0;
            e->tp.rank = worker ? (int)(world - 1u) : 0;
            ds4_startup_memory startup;
            ds4_engine_startup_memory(e, ctx, &startup);
            e->tp.ctx = (ds4_tp *)(void *)&g_counted_tp_tag;
            e->tp.active = true;
            hy4_graph_count n;
            ok = hy4_graph_counted(ctx, 0, last, e, slab, &n);
            e->tp.ctx = NULL;
            e->tp.active = false;
            const uint64_t process = tiles + (worker && !cases[i].heads ? 0 :
                hy4_prefill_mm_scratch_bytes(cap, 0, last, &e->weights, worker && cases[i].heads) +
                hy4_fixture_topk_bytes(ctx, cap, 0, last));
            held[worker] = n.total + process;
            further[worker] = n.borrowing;
            ok = ok && startup.mem.total_bytes == held[worker] && startup.further_session_bytes == further[worker] &&
                 startup.mem.process_scratch_bytes == process + slab + (uint64_t)DS4_N_EMBD * sizeof(float);
            if (!ok)
                fprintf(stderr, "hy4 graph bytes: tensor admission differs from counted %s allocations "
                                "(%u ranks, %u rows, %u-byte KV, %s split)\n",
                        worker ? "worker" : "leader", world, cap, cases[i].kv_elem,
                        cases[i].heads ? "head" : "expert");
        }
        if (ok)
            printf("%s[%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu]", i ? "," : "", ctx, cap, world,
                   cases[i].kv_elem, cases[i].heads ? 1u : 0u, (unsigned long long)held[1],
                   (unsigned long long)held[0], (unsigned long long)further[1], (unsigned long long)further[0]);
    }
    printf("]");
    hy4_set_prefill_chunk(saved_chunk);
    g_hy4_kv_half = saved_kv;
    g_hy4_moe_per_row = saved_compare;
    g_hy4_tp_world = g_counted_tp_world = 0;
    g_hy4_tp_worker = false;
    g_hy4_tp_arm = HY4_TP_EXPERTS;
    free(e);
    return ok;
}

static bool hy4_vocab_header_check(const ds4_model *m, bool verbose) {
    ds4_vocab v;
    vocab_load(&v, m);
    const ds4_hy4_tags *tk = ds4_hy4_active_tags();
    const int img_start = vocab_lookup_optional(&v, tk->image_start);
    const int img_pad = vocab_lookup_optional(&v, tk->image_pad);
    const int img_end = vocab_lookup_optional(&v, tk->image_end);
    const bool vision_ok = img_start >= 0 && img_pad >= 0 && img_end >= 0;
    token_vec prompt = {0};
    hy4_encode_prompt(&v, "You are concise.", "Hi", DS4_THINK_HIGH, &prompt);
    const bool ok = vision_ok && prompt.len > 6 &&
                    prompt.v[0] == v.start_id &&
                    prompt.v[prompt.len - 1] == v.think_start_id;
    if (verbose)
        printf("{\"start\":\"%s\",\"start_id\":%d,\"middle_id\":%d,\"end_id\":%d,"
               "\"think_start_id\":%d,\"think_end_id\":%d,\"tool_call_start_id\":%d,"
               "\"image_ids\":[%d,%d,%d],\"extra_specials\":%d,\"prompt_tokens\":%d,\"ok\":%s}\n",
               tk->start, v.start_id, v.message_id, v.eot_id,
               v.think_start_id, v.think_end_id, v.tool_call_start_id,
               img_start, img_pad, img_end, v.n_extra_special, prompt.len, ok ? "true" : "false");
    token_vec_free(&prompt);
    vocab_free(&v);
    ds4_hy4_set_opensource_tags(false);
    if (!ok) fprintf(stderr, "hy4 graph bytes: tokenizer marker or vision token check failed\n");
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--engram-decode") == 0) return hy4_engram_decode_check();
    if (argc == 2 && strcmp(argv[1], "--positions") == 0) return hy4_positions_check();
    const bool check_header = argc > 2 && strcmp(argv[argc - 1], "--check-header-contracts") == 0;
    if (check_header) argc--;
    const bool check_vocab = argc == 3 && strcmp(argv[2], "--vocab") == 0;
    const bool chunked = argc == 5 && strcmp(argv[3], "--prefill-chunk") == 0;
    if (argc < 2 || (argc > 4 && !chunked)) {
        fprintf(stderr, "usage: %s --engram-decode | --positions | MODEL_OR_HEADER_COPY [ORIGINAL_FILE_BYTES] [--check-header-contracts] | "
                        "MODEL_OR_HEADER_COPY ORIGINAL_FILE_BYTES --prefill-chunk ROWS | MODEL --vision MMPROJ | MODEL --vocab\n",
                argv[0]);
        return 2;
    }
    const bool vision = argc == 4 && strcmp(argv[2], "--vision") == 0;
    if (chunked) hy4_set_prefill_chunk((uint32_t)strtoul(argv[4], NULL, 10));
    ds4_model m;
    model_open_header(&m, argv[1], (argc == 3 && !check_vocab) || chunked ? strtoull(argv[2], NULL, 10) : 0);
    config_validate_model(&m);
    ds4_weights w;
    weights_bind(&w, &m, false, 0, UINT32_MAX, true, false);
    if (!weights_layers_bound(&w, 0, UINT32_MAX) || !weights_have_output_head(&w)) {
        fprintf(stderr, "hy4 graph bytes: the header's weights do not bind every layer\n");
        return 1;
    }
    weights_validate_layout(&w, 0, UINT32_MAX, true, true);
    if (check_vocab) return hy4_vocab_header_check(&m, true) ? 0 : 1;
    if (check_header && (hy4_engram_header_check(&m) || !hy4_engram_alias_check() ||
                         !hy4_bind_header_check(&m) || !hy4_topk_admission_check(&m) ||
                         !hy4_startup_check(&m) || !hy4_streaming_headroom_check(&m) ||
                         !hy4_vocab_header_check(&m, false) || !hy4_topk_chunk_check())) return 1;
    if (vision) {
        ds4_engine *e = calloc(1, sizeof(*e));
        if (!e) return 1;
        model_open_header(&e->vision_model, argv[3], 0);
        const int result = hy4_vision_header_check(e);
        model_close(&e->vision_model);
        free(e);
        return result;
    }
    printf("{");
    print_shape(&m);
    printf(",\"dims\":{\"EMBD\":%u,\"HEAD\":%u,\"HEAD_SWA\":%u,\"HEAD_DIM\":%u,\"LATENT\":%u,"
           "\"FF_EXP\":%u,\"EXPERT\":%u,\"USED\":%u,\"VOCAB\":%u,\"LAYERS\":%u,\"TRUNK\":%u,"
           "\"WINDOW\":%u,\"POOL\":%u,\"HC\":%u,\"PREFILL_CAP\":%u,\"SPARSE\":[",
           (unsigned)DS4_N_EMBD, (unsigned)DS4_N_HEAD, (unsigned)HY4_N_HEAD_SWA,
           (unsigned)DS4_N_HEAD_DIM, (unsigned)DS4_N_MOE_LATENT, (unsigned)DS4_N_FF_EXP,
           (unsigned)DS4_N_EXPERT, (unsigned)DS4_N_EXPERT_USED, (unsigned)DS4_N_VOCAB,
           (unsigned)DS4_N_LAYER, (unsigned)HY4_N_TRUNK, (unsigned)DS4_N_SWA,
           (unsigned)DS4_N_INDEXER_TOP_K, (unsigned)DS4_N_HC, (unsigned)hy4_prefill_cap(1048576u));
    for (uint32_t il = 0; il < HY4_N_TRUNK; il++)
        printf("%s%d", il ? "," : "", ds4_hy4_layer_is_sparse(il) ? 1 : 0);
    printf("]},\"grid\":[");
    const uint32_t ctxs[] = {31, 32, 64, 65, 95, 96, 256, 511, 512, 513, 1024, 2048, 4096, 8192, 16384, 65536, 131072,
                             262140, 262144, 262145, 1048576};
    const uint32_t ranges[][2] = {{0,41},{0,0},{1,1},{0,2},{1,2},{2,41},{0,20},{21,41},
                                  {40,41},{41,41},{0,1},{1,11},{12,41},{2,4},{5,5}};
    int first = 1, off = 0;
    for (size_t c = 0; c < sizeof(ctxs) / sizeof(*ctxs); c++)
        for (size_t r = 0; r < sizeof(ranges) / sizeof(*ranges); r++) {
            const uint32_t ctx = ctxs[c], ls = ranges[r][0], le = ranges[r][1];
            hy4_graph_count n;
            if (!hy4_graph_counted(ctx, ls, le, NULL, 0, &n)) {
                fprintf(stderr, "hy4 graph bytes: ctx %u layers %u:%u could not be allocated and freed once\n",
                        ctx, ls, le);
                return 1;
            }
            const uint32_t cap = hy4_prefill_cap(ctx);
            const uint32_t rows = ctx < cap ? ctx : cap;
            const uint64_t base_process = hy4_tile_scratch_bytes(rows, le, false) +
                hy4_prefill_mm_scratch_bytes(rows, ls, le, NULL, false);
            const ds4_context_memory mem = hy4_layers_context(ctx, cap, ls, le, base_process);
            const uint64_t process = base_process + hy4_fixture_topk_bytes(ctx, rows, ls, le);
            const uint64_t total = n.total + process, shared = n.total - n.borrowing + process;
            if (mem.total_bytes != total || mem.raw_bytes != n.caches || mem.scratch_bytes != total - n.caches ||
                mem.process_scratch_bytes != process || mem.shared_scratch_bytes != n.total - n.borrowing) {
                if (off < 8)
                    fprintf(stderr, "hy4 graph bytes: ctx %u layers %u:%u: the engine sizes total %llu, caches %llu, "
                                    "scratch %llu, shared %llu; the graph allocates total %llu, caches %llu, "
                                    "scratch %llu, the process work %llu, and a second session "
                                    "borrows %llu of it\n",
                            ctx, ls, le, (unsigned long long)mem.total_bytes, (unsigned long long)mem.raw_bytes,
                            (unsigned long long)mem.scratch_bytes,
                            (unsigned long long)(mem.shared_scratch_bytes + mem.process_scratch_bytes),
                            (unsigned long long)n.total, (unsigned long long)n.caches,
                            (unsigned long long)(n.total - n.caches), (unsigned long long)process,
                            (unsigned long long)shared);
                off++;
            }
            printf("%s[%u,%u,%u,%llu,%llu,%llu]", first ? "" : ",", ctx, ls, le,
                   (unsigned long long)total, (unsigned long long)shared, (unsigned long long)process);
            first = 0;
        }
    printf("]");
    const bool tensor_ok = hy4_tensor_fixture_write(&w);
    printf("}\n");
    if (off) {
        fprintf(stderr, "hy4 graph bytes: %d grid points where the engine's sizing is not the graph it allocates\n", off);
        return 1;
    }
    return tensor_ok ? 0 : 1;
}
