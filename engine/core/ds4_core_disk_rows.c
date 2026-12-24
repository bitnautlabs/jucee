#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include "ds4_engram.h"
#include "ds4_tp.h"

#define DS4_DISK_ROWS_MAGIC 0x57525344u
#define DS4_DISK_ROWS_MAX 65536u

float ds4_e4m3fn_value(uint8_t code) {
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    const float v = e ? ldexpf(1.0f + (float)m / 8.0f, (int)e - 7) : ldexpf((float)m / 8.0f, -6);
    return code & 128u ? -v : v;
}

typedef struct {
    double seconds;
    unsigned depth;
    struct timespec started;
} disk_rows_wait;

static __thread disk_rows_wait g_disk_rows_wait;

static void disk_rows_wait_begin(void) {
    if (g_disk_rows_wait.depth++) return;
    clock_gettime(CLOCK_MONOTONIC, &g_disk_rows_wait.started);
}

static void disk_rows_wait_end(void) {
    if (--g_disk_rows_wait.depth) return;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    g_disk_rows_wait.seconds += (double)(now.tv_sec - g_disk_rows_wait.started.tv_sec) +
                                (double)(now.tv_nsec - g_disk_rows_wait.started.tv_nsec) / 1e9;
}

double ds4_disk_rows_waited_seconds(void) { return g_disk_rows_wait.seconds; }
void ds4_disk_rows_wait_begin(void) { disk_rows_wait_begin(); }
void ds4_disk_rows_wait_end(void) { disk_rows_wait_end(); }

typedef struct {
    uint32_t magic, table_or_status, count, row_bytes;
} ds4_disk_rows_header;

static bool read_raw_row(const ds4_disk_rows_table *t, uint32_t row, uint8_t *out) {
    size_t done = 0;
    const uint64_t at = t->offset + (uint64_t)row * t->row_bytes;
    while (done < t->row_bytes) {
        const ssize_t n = pread(t->fd, out + done, t->row_bytes - done, (off_t)(at + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n == 0) errno = EIO;
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

typedef struct {
    const ds4_disk_rows_table *table;
    const uint32_t *ids;
    uint8_t *out;
    size_t count, parts;
    int error[16];
} serve_batch;

static void serve_part(void *context, size_t part) {
    serve_batch *b = context;
    for (size_t i = b->count * part / b->parts; i < b->count * (part + 1) / b->parts; i++) {
        if (!read_raw_row(b->table, b->ids[i], b->out + i * b->table->row_bytes)) {
            b->error[part] = errno ? errno : EIO;
            return;
        }
    }
}

static int serve_rows(const ds4_disk_rows_table *t, const uint8_t *map, const uint32_t *ids, size_t count,
                      uint8_t *out) {
    if (map) {
        const size_t rb = t->row_bytes;
        for (size_t i = 0; i < count; i++)
            memcpy(out + i * rb, map + (uint64_t)ids[i] * rb, rb);
        return 0;
    }
    serve_batch b = {.table = t, .ids = ids, .out = out, .count = count,
                     .parts = count < 16 ? (count ? count : 1) : 16};
#ifdef __APPLE__
    dispatch_apply_f(b.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &b, serve_part);
#else
    for (size_t part = 0; part < b.parts; part++) serve_part(&b, part);
#endif
    for (size_t i = 0; i < b.parts; i++) if (b.error[i]) return b.error[i];
    return 0;
}

void ds4_disk_rows_serve(int fd, void *context) {
    const ds4_disk_rows_server *server = context;
    uint32_t *ids = NULL;
    uint8_t *rows = NULL;
    size_t ids_cap = 0, rows_cap = 0;
    for (;;) {
        ds4_disk_rows_header h;
        if (!ds4_tp_side_read(fd, &h, sizeof(h)) || h.magic != DS4_DISK_ROWS_MAGIC ||
            h.count > DS4_DISK_ROWS_MAX) break;
        if (h.count > ids_cap) {
            free(ids);
            ids = malloc((size_t)h.count * sizeof(*ids));
            ids_cap = ids ? h.count : 0;
        }
        if ((h.count && !ids) || !ds4_tp_side_read(fd, ids, (size_t)h.count * sizeof(*ids))) break;
        const ds4_disk_rows_table *t = h.table_or_status < server->count ? &server->table[h.table_or_status] : NULL;
        const uint8_t *map = h.table_or_status < server->count ? server->map[h.table_or_status] : NULL;
        int status = !t || (t->fd < 0 && !map) || h.row_bytes != t->row_bytes ? EINVAL : 0;
        for (uint32_t i = 0; !status && i < h.count; i++) if (ids[i] >= t->rows) status = EINVAL;
        const size_t bytes = status ? 0 : (size_t)h.count * h.row_bytes;
        if (bytes > rows_cap) {
            free(rows);
            rows = malloc(bytes);
            rows_cap = rows ? bytes : 0;
            if (!rows) status = ENOMEM;
        }
        if (!status && h.count) status = serve_rows(t, map, ids, h.count, rows);
        const ds4_disk_rows_header reply = {DS4_DISK_ROWS_MAGIC, (uint32_t)status, h.count, h.row_bytes};
        if (!ds4_tp_side_write(fd, &reply, sizeof(reply)) ||
            (!status && h.count && !ds4_tp_side_write(fd, rows, (size_t)h.count * h.row_bytes))) break;
    }
    free(ids);
    free(rows);
}

typedef struct {
    uint32_t row, output;
} rows_request;

static int rows_request_order(const void *a, const void *b) {
    const rows_request *x = a, *y = b;
    return (x->row > y->row) - (x->row < y->row);
}

enum { ROWS_READERS_MAX = 64, ROWS_ADVISED_BYTES_MAX = 1 << 20 };

typedef struct {
    size_t readers;
    bool advise;
} rows_switches;

static rows_switches g_rows_switches;
static pthread_once_t g_rows_switches_once = PTHREAD_ONCE_INIT;
static bool g_rows_advice_refused;

static void rows_switches_read(void) {
    const char *readers = getenv("DS4_DISK_ROWS_READERS");
    if (readers && readers[0]) {
        char *end = NULL;
        const unsigned long n = strtoul(readers, &end, 10);
        if (*end || n < 1 || n > ROWS_READERS_MAX) {
            fprintf(stderr, "ds4: DS4_DISK_ROWS_READERS=%s is not 1..%d: disk row batches keep their own reader counts\n",
                    readers, (int)ROWS_READERS_MAX);
        } else {
            g_rows_switches.readers = n;
            fprintf(stderr, "ds4: disk row batches that read in parallel use %lu readers, each a thread of its own "
                            "blocked in pread (DS4_DISK_ROWS_READERS=%lu)\n", n, n);
        }
    }
#ifdef __APPLE__
    const char *advise = getenv("DS4_DISK_ROWS_ADVISE");
    if (advise && advise[0] && strcmp(advise, "0") != 0) {
        g_rows_switches.advise = true;
        fprintf(stderr, "ds4: disk row batches read from a file tell the kernel their page ranges with F_RDADVISE "
                        "before their reads start (DS4_DISK_ROWS_ADVISE=%s, %d-byte pages)\n", advise, getpagesize());
    }
#endif
}

static const rows_switches *rows_switches_now(void) {
    pthread_once(&g_rows_switches_once, rows_switches_read);
    return &g_rows_switches;
}

typedef struct {
    const ds4_disk_rows_source *source;
    const rows_request *request;
    float *out;
    size_t count, readers;
    int error[ROWS_READERS_MAX];
} rows_batch;

static bool rows_read_one(const ds4_disk_rows_source *src, uint32_t row, uint8_t *buf, const uint8_t **raw) {
    if (src->map) {
        *raw = src->map + (uint64_t)row * src->table.row_bytes;
        return true;
    }
    *raw = buf;
    return read_raw_row(&src->table, row, buf);
}

static void rows_part(void *context, size_t part) {
    rows_batch *b = context;
    const ds4_disk_rows_source *src = b->source;
    uint8_t buf[512];
    const float *previous = NULL;
    for (size_t i = b->count * part / b->readers; i < b->count * (part + 1) / b->readers; i++) {
        float *dst = b->out + (size_t)b->request[i].output * src->out_width;
        const uint8_t *raw;
        if (previous && b->request[i].row == b->request[i - 1].row) {
            memcpy(dst, previous, src->out_width * sizeof(*dst));
        } else if (!rows_read_one(src, b->request[i].row, buf, &raw) || !src->decode(raw, dst, src->decode_ctx)) {
            b->error[part] = errno ? errno : EIO;
            return;
        }
        previous = dst;
    }
}

#ifdef __APPLE__
static void rows_advise_part(void *context, size_t part) {
    rows_batch *b = context;
    const ds4_disk_rows_table *t = &b->source->table;
    const uint64_t page = (uint64_t)getpagesize();
    const size_t end = b->count * (part + 1) / b->readers;
    const int saved = errno;
    size_t i = b->count * part / b->readers;
    while (i < end && !__atomic_load_n(&g_rows_advice_refused, __ATOMIC_RELAXED)) {
        const uint64_t first = t->offset + (uint64_t)b->request[i].row * t->row_bytes;
        const uint64_t from = first - first % page;
        uint64_t to = first + t->row_bytes;
        for (i++; i < end; i++) {
            const uint64_t at = t->offset + (uint64_t)b->request[i].row * t->row_bytes;
            if (at / page > (to - 1) / page + 1 || at + t->row_bytes - from > ROWS_ADVISED_BYTES_MAX) break;
            to = at + t->row_bytes;
        }
        struct radvisory range = {.ra_offset = (off_t)from, .ra_count = (int)(to - from)};
        if (fcntl(t->fd, F_RDADVISE, &range) == -1 &&
            !__atomic_exchange_n(&g_rows_advice_refused, true, __ATOMIC_RELAXED))
            fprintf(stderr, "ds4: the kernel refused a disk row read advisory (F_RDADVISE of %d bytes at %lld: %s): "
                            "batches are read without it from here\n",
                    range.ra_count, (long long)range.ra_offset, strerror(errno));
    }
    errno = saved;
}
#endif

typedef struct {
    pthread_t thread;
    rows_batch *batch;
    void (*work)(void *, size_t);
    size_t part;
    bool started;
} rows_reader;

static void *rows_reader_main(void *arg) {
    rows_reader *r = arg;
    r->work(r->batch, r->part);
    return NULL;
}

static void rows_run_on_own_threads(rows_batch *b, void (*work)(void *, size_t)) {
    rows_reader reader[ROWS_READERS_MAX];
    pthread_attr_t attr;
    const bool attributed = !pthread_attr_init(&attr);
#ifdef __APPLE__
    if (attributed) pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    for (size_t part = 1; part < b->readers; part++) {
        reader[part] = (rows_reader){.batch = b, .work = work, .part = part};
        reader[part].started = attributed &&
            !pthread_create(&reader[part].thread, &attr, rows_reader_main, &reader[part]);
    }
    if (attributed) pthread_attr_destroy(&attr);
    work(b, 0);
    for (size_t part = 1; part < b->readers; part++) {
        if (!reader[part].started) {
            work(b, part);
        } else if (pthread_join(reader[part].thread, NULL)) {
            fprintf(stderr, "ds4: cannot join a disk row reader safely\n");
            abort();
        }
    }
}

static void rows_run(rows_batch *b, void (*work)(void *, size_t)) {
    if (b->readers > 1 && rows_switches_now()->readers) {
        rows_run_on_own_threads(b, work);
        return;
    }
#ifdef __APPLE__
    if (b->readers > 1) {
        dispatch_apply_f(b->readers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), b, work);
        return;
    }
#endif
    for (size_t part = 0; part < b->readers; part++) work(b, part);
}

static bool rows_remote(const ds4_disk_rows_source *src, const rows_request *request, size_t count, float *out) {
    uint32_t *distinct = malloc((count ? count : 1) * sizeof(*distinct));
    uint8_t *raw = NULL;
    size_t n = 0;
    bool ok = distinct != NULL;
    for (size_t i = 0; ok && i < count; i++)
        if (!n || distinct[n - 1] != request[i].row) distinct[n++] = request[i].row;
    if (ok) ok = (raw = malloc((n ? n : 1) * (size_t)src->table.row_bytes)) != NULL;
    if (ok) ok = ds4_disk_rows_fetch(src->remote, src->remote_table, distinct, n, src->table.row_bytes, raw);
    for (size_t i = 0, d = 0; ok && i < count; i++) {
        float *dst = out + (size_t)request[i].output * src->out_width;
        if (i && request[i].row == request[i - 1].row) {
            memcpy(dst, out + (size_t)request[i - 1].output * src->out_width, src->out_width * sizeof(*dst));
            continue;
        }
        if (i) d++;
        ok = src->decode(raw + d * src->table.row_bytes, dst, src->decode_ctx);
    }
    const int saved = errno;
    free(distinct);
    free(raw);
    errno = saved;
    return ok;
}

bool ds4_disk_rows_read(const ds4_disk_rows_source *src, const uint32_t *ids, size_t count, float *out,
                        size_t readers, size_t parallel_min) {
    if (!src || !src->decode || !src->out_width || !src->table.row_bytes || src->table.row_bytes > 512 ||
        (!src->remote && !src->map && src->table.fd < 0) || (count && (!ids || !out)) ||
        readers > ROWS_READERS_MAX || count > SIZE_MAX / (src->out_width * sizeof(*out))) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (ids[i] >= src->table.rows) {
            errno = EINVAL;
            return false;
        }
    }
    enum { CHUNK = 49152 };
    rows_request *request = count ? malloc((count < CHUNK ? count : CHUNK) * sizeof(*request)) : NULL;
    if (count && !request) return false;
    bool ok = true;
    disk_rows_wait_begin();
    for (size_t start = 0; ok && start < count; start += CHUNK) {
        const size_t n = count - start < CHUNK ? count - start : CHUNK;
        for (size_t i = 0; i < n; i++) request[i] = (rows_request){ids[start + i], (uint32_t)i};
        qsort(request, n, sizeof(*request), rows_request_order);
        float *dst = out + start * src->out_width;
        if (src->remote) {
            ok = rows_remote(src, request, n, dst);
            continue;
        }
        const size_t wanted = readers > 1 && rows_switches_now()->readers ? rows_switches_now()->readers : readers;
        rows_batch b = {.source = src, .request = request, .out = dst, .count = n,
                        .readers = n >= parallel_min && wanted > 1 ? (n < wanted ? n : wanted) : 1};
#ifdef __APPLE__
        if (rows_switches_now()->advise && !src->map && !__atomic_load_n(&g_rows_advice_refused, __ATOMIC_RELAXED))
            rows_run(&b, rows_advise_part);
#endif
        rows_run(&b, rows_part);
        for (size_t i = 0; i < b.readers; i++) {
            if (b.error[i]) {
                errno = b.error[i];
                ok = false;
                break;
            }
        }
    }
    disk_rows_wait_end();
    const int saved = errno;
    free(request);
    errno = saved;
    return ok;
}

struct ds4_disk_rows_client {
    int fd;
    pthread_mutex_t mu;
};

ds4_disk_rows_client *ds4_disk_rows_client_open(int fd) {
    if (fd < 0) return NULL;
    ds4_disk_rows_client *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->fd = fd;
    pthread_mutex_init(&c->mu, NULL);
    return c;
}

void ds4_disk_rows_client_close(ds4_disk_rows_client *c) {
    if (!c) return;
    close(c->fd);
    pthread_mutex_destroy(&c->mu);
    free(c);
}

bool ds4_disk_rows_fetch(ds4_disk_rows_client *c, uint32_t table, const uint32_t *ids, size_t count,
                         uint32_t row_bytes, uint8_t *out) {
    if (!c || !row_bytes || (count && (!ids || !out))) {
        errno = EINVAL;
        return false;
    }
    bool ok = true;
    disk_rows_wait_begin();
    pthread_mutex_lock(&c->mu);
    for (size_t start = 0; ok && start < count; start += DS4_DISK_ROWS_MAX) {
        const uint32_t n = (uint32_t)(count - start < DS4_DISK_ROWS_MAX ? count - start : DS4_DISK_ROWS_MAX);
        const ds4_disk_rows_header h = {DS4_DISK_ROWS_MAGIC, table, n, row_bytes};
        ds4_disk_rows_header reply;
        ok = ds4_tp_side_write(c->fd, &h, sizeof(h)) &&
             ds4_tp_side_write(c->fd, ids + start, (size_t)n * sizeof(*ids)) &&
             ds4_tp_side_read(c->fd, &reply, sizeof(reply));
        if (!ok) { errno = EIO; break; }
        if (reply.magic != DS4_DISK_ROWS_MAGIC || reply.count != n || reply.row_bytes != row_bytes) {
            errno = EPROTO;
            ok = false;
        } else if (reply.table_or_status) {
            errno = (int)reply.table_or_status;
            ok = false;
        } else if (!ds4_tp_side_read(c->fd, out + start * row_bytes, (size_t)n * row_bytes)) {
            errno = EIO;
            ok = false;
        }
    }
    pthread_mutex_unlock(&c->mu);
    disk_rows_wait_end();
    return ok;
}

static ds4_disk_rows_client *g_leader_rows;
static ds4_disk_rows_client *g_peer_rows[DS4_DISK_ROWS_TABLES];
static bool g_peer_rows_from_leader[DS4_DISK_ROWS_TABLES];

void ds4_disk_rows_use_leader(ds4_disk_rows_client *c) { g_leader_rows = c; }
ds4_disk_rows_client *ds4_disk_rows_leader(void) { return g_leader_rows; }

void ds4_disk_rows_use_peer_table(uint32_t table, ds4_disk_rows_client *c, bool from_leader) {
    if (table >= DS4_DISK_ROWS_TABLES) return;
    g_peer_rows[table] = c;
    g_peer_rows_from_leader[table] = c ? from_leader : false;
}

void ds4_disk_rows_use_peer(ds4_disk_rows_client *c, uint32_t table_mask, bool from_leader) {
    for (uint32_t t = 0; t < DS4_DISK_ROWS_TABLES; t++) {
        if (!c || (table_mask & (1u << t)) == 0u) {
            g_peer_rows[t] = NULL;
            g_peer_rows_from_leader[t] = false;
        } else {
            g_peer_rows[t] = c;
            g_peer_rows_from_leader[t] = from_leader;
        }
    }
}

ds4_disk_rows_client *ds4_disk_rows_remote_for(uint32_t table, bool *from_leader_out) {
    if (g_leader_rows) {
        if (from_leader_out) *from_leader_out = true;
        return g_leader_rows;
    }
    if (table < DS4_DISK_ROWS_TABLES && g_peer_rows[table]) {
        if (from_leader_out) *from_leader_out = g_peer_rows_from_leader[table];
        return g_peer_rows[table];
    }
    if (from_leader_out) *from_leader_out = false;
    return NULL;
}

bool ds4_disk_rows_from_leader_wanted(void) {
    const char *e = getenv("DS4_TP_TABLES_FROM_LEADER");
    return e && e[0] && strcmp(e, "0") != 0;
}

static bool g_tables_remote;

void ds4_disk_rows_set_worker(bool tensor_worker) {
    g_tables_remote = tensor_worker && ds4_disk_rows_from_leader_wanted();
}

bool ds4_disk_rows_tables_remote(void) { return g_tables_remote; }

static void *rows_ahead_thread(void *arg) {
    ds4_rows_ahead *ahead = arg;
    ahead->ok = ahead->read(ahead, ahead->job);
    __atomic_store_n(&ahead->done, true, __ATOMIC_RELEASE);
    return NULL;
}

bool ds4_rows_ahead_start(ds4_rows_ahead *ahead, uint32_t count, ds4_rows_ahead_read_fn read, void *job) {
    *ahead = (ds4_rows_ahead){.read = read, .job = job, .count = count};
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return false;
#ifdef __APPLE__
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    const int failed = pthread_create(&ahead->thread, &attr, rows_ahead_thread, ahead);
    pthread_attr_destroy(&attr);
    if (failed) return false;
    ahead->active = true;
    return true;
}

void ds4_rows_ahead_publish(ds4_rows_ahead *ahead, uint32_t ready) {
    __atomic_store_n(&ahead->ready, ready, __ATOMIC_RELEASE);
}

bool ds4_rows_ahead_cancelled(ds4_rows_ahead *ahead) {
    return __atomic_load_n(&ahead->cancel, __ATOMIC_RELAXED);
}

bool ds4_rows_ahead_wait(ds4_rows_ahead *ahead, uint32_t ready, bool (*cancel)(void *), void *cancel_ud) {
    if (!ahead->active || ready > ahead->count) return false;
    disk_rows_wait_begin();
    bool ok = true;
    while (__atomic_load_n(&ahead->ready, __ATOMIC_ACQUIRE) < ready) {
        if (__atomic_load_n(&ahead->done, __ATOMIC_ACQUIRE)) {
            ok = __atomic_load_n(&ahead->ready, __ATOMIC_ACQUIRE) >= ready;
            break;
        }
        if (cancel && cancel(cancel_ud)) {
            ok = false;
            break;
        }
        const struct timespec pause = {.tv_nsec = 1000000};
        nanosleep(&pause, NULL);
    }
    disk_rows_wait_end();
    return ok;
}

bool ds4_rows_ahead_join(ds4_rows_ahead *ahead, bool cancel) {
    if (!ahead->active) return true;
    if (cancel) __atomic_store_n(&ahead->cancel, true, __ATOMIC_RELAXED);
    else disk_rows_wait_begin();
    if (pthread_join(ahead->thread, NULL)) {
        fprintf(stderr, "ds4: cannot join a table reader safely\n");
        abort();
    }
    if (!cancel) disk_rows_wait_end();
    ahead->active = false;
    return ahead->ok;
}

void ds4_rows_ahead_pair_bind(ds4_rows_ahead_pair *pair, ds4_rows_ahead *first, ds4_rows_ahead *second) {
    *pair = (ds4_rows_ahead_pair){.ahead = {first, second}};
}

unsigned ds4_rows_ahead_pair_claim(ds4_rows_ahead_pair *pair, uint32_t pos0) {
    const unsigned j = pair->live[0] && pair->pos[0] == pos0 ? 1u : 0u;
    ds4_rows_ahead_join(pair->ahead[j], true);
    pair->live[j] = false;
    return j;
}

void ds4_rows_ahead_pair_arm(ds4_rows_ahead_pair *pair, unsigned slot, uint32_t pos, bool live) {
    pair->pos[slot] = pos;
    pair->live[slot] = live;
}

unsigned ds4_rows_ahead_pair_take(ds4_rows_ahead_pair *pair, uint32_t pos0) {
    unsigned taken = 0;
    for (unsigned j = 0; j < 2; j++) {
        if (!pair->live[j] || pair->pos[j] != pos0) continue;
        pair->live[j] = false;
        taken |= 1u << j;
    }
    return taken;
}

void ds4_rows_ahead_pair_join(ds4_rows_ahead_pair *pair) {
    for (unsigned j = 0; j < 2; j++)
        if (pair->ahead[j]) ds4_rows_ahead_join(pair->ahead[j], true);
}
