#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ds4_engram.h"
#include "ds4_status.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <pthread/qos.h>
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <pthread.h>
#endif

bool ds4_engram_layout_valid(const ds4_engram_layout *l) {
    if (!l || !l->token_map || !l->vocab_size ||
        !l->compressed_vocab_size || l->compressed_vocab_size > INT32_MAX ||
        l->pad_id >= l->compressed_vocab_size) return false;
    for (uint32_t i = 0; i < l->vocab_size; i++)
        if (l->token_map[i] >= l->compressed_vocab_size) return false;
    for (int layer = 0; layer < DS4_ENGRAM_LAYERS; layer++) {
        for (int i = 0; i < DS4_ENGRAM_NGRAM; i++) {
            uint64_t m = l->multipliers[layer][i];
            if (!(m & 1) || m > (uint64_t)INT64_MAX / l->compressed_vocab_size)
                return false;
        }
        uint64_t total = 0;
        for (int i = 0; i < DS4_ENGRAM_COLS; i++) {
            if (l->primes[layer][i] < 2) return false;
            total += l->primes[layer][i];
        }
        if (total != l->rows[layer]) return false;
    }
    return true;
}

void ds4_engram_history_reset(ds4_engram_history *h) {
    for (int i = 0; i < DS4_ENGRAM_NGRAM - 1; i++) h->tail[i] = DS4_ENGRAM_DEAD;
}

ds4_engram_shape ds4_engram_layout_shape(const ds4_engram_layout *l) {
    return (ds4_engram_shape){
        .token_map = l->token_map, .vocab_size = l->vocab_size,
        .compressed_vocab_size = l->compressed_vocab_size, .pad_id = l->pad_id,
        .dead = DS4_ENGRAM_DEAD, .cut = true,
        .layers = DS4_ENGRAM_LAYERS, .ngram = DS4_ENGRAM_NGRAM, .heads = DS4_ENGRAM_HEADS,
        .multipliers = &l->multipliers[0][0], .primes = &l->primes[0][0],
        .token_stride = DS4_ENGRAM_LAYERS * DS4_ENGRAM_COLS, .layer_stride = DS4_ENGRAM_COLS,
    };
}

bool ds4_engram_hash(const ds4_engram_shape *s, int32_t *tail, uint32_t tail_len,
                     const int *tokens, const uint8_t *mask, size_t count,
                     uint32_t *rows) {
    if (!s || !tail || s->ngram < 2 || s->ngram > DS4_ENGRAM_NGRAM_MAX || tail_len + 1u < s->ngram ||
        !s->token_stride || (count && (!tokens || !rows)) ||
        count > SIZE_MAX / (s->token_stride * sizeof(*rows)))
        return false;
    for (uint32_t i = 0; i < tail_len; i++) {
        if (tail[i] != s->dead &&
            (tail[i] < 0 || (uint32_t)tail[i] >= s->compressed_vocab_size))
            return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (mask && !mask[i]) continue;
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= s->vocab_size) return false;
    }
    const uint32_t cols = (s->ngram - 1u) * s->heads;
    for (size_t i = 0; i < count; i++) {
        const bool masked = mask && !mask[i];
        int32_t current = masked ? s->dead :
                          (int32_t)(s->token_map ? s->token_map[tokens[i]] : (uint32_t)tokens[i]);
        uint32_t ids[DS4_ENGRAM_NGRAM_MAX];
        bool blocked = masked;
        ids[0] = blocked ? s->pad_id : (uint32_t)current;
        for (uint32_t j = 1; j < s->ngram; j++) {
            const int32_t id = tail[j - 1];
            blocked = (s->cut && blocked) || id == s->dead;
            ids[j] = blocked ? s->pad_id : (uint32_t)id;
        }
        uint32_t *out = rows + i * s->token_stride;
        for (uint32_t layer = 0; layer < s->layers; layer++) {
            const uint64_t *mult = s->multipliers + (size_t)layer * s->ngram;
            const uint32_t *primes = s->primes + (size_t)layer * cols;
            const uint32_t *offsets = s->offsets ? s->offsets + (size_t)layer * cols : NULL;
            uint32_t *dst = out + (size_t)layer * s->layer_stride;
            uint64_t hash = (uint64_t)ids[0] * mult[0];
            uint32_t offset = 0;
            for (uint32_t j = 1; j < s->ngram; j++) {
                hash ^= (uint64_t)ids[j] * mult[j];
                for (uint32_t head = 0; head < s->heads; head++) {
                    const uint32_t col = (j - 1u) * s->heads + head;
                    const uint32_t prime = primes[col];
                    dst[col] = (uint32_t)(hash % prime) + (offsets ? offsets[col] : offset);
                    offset += prime;
                }
            }
        }
        for (uint32_t j = tail_len - 1u; j > 0; j--) tail[j] = tail[j - 1];
        tail[0] = current;
    }
    return true;
}

static uint64_t g_disk_table_resident_bytes, g_disk_table_planned_bytes, g_disk_table_cached_bytes;
static uint64_t g_disk_table_gpu_ceiling, g_disk_table_ram_ceiling;
enum { DISK_TABLE_SPANS_CAP = 8 };
typedef struct {
    dev_t dev;
    ino_t ino;
    uint64_t offset, bytes;
    ds4_disk_table_mode mode;
    bool opened;
    bool emitted;
} disk_table_span;
static disk_table_span g_disk_table_spans[DISK_TABLE_SPANS_CAP];
static size_t g_disk_table_span_count;
static pthread_mutex_t g_disk_table_mutex = PTHREAD_MUTEX_INITIALIZER;

static void disk_table_emit_json(const char *what, uint64_t table_bytes, const char *read) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    char event[384];
    ds4_json j;
    ds4_json_init(&j, event, sizeof event, "table", NULL);
    ds4_json_text(&j, "what", what);
    ds4_json_double(&j, "gib", (double)table_bytes / gib);
    ds4_json_text(&j, "read", read);
    ds4_json_send(&j);
}

void ds4_disk_table_emit_status(const char *what, uint64_t bytes, const char *read) {
    if (!what || !what[0] || !read || !read[0] || !bytes) return;
    disk_table_emit_json(what, bytes, read);
}

static void disk_table_add_cached_locked(uint64_t bytes) {
    g_disk_table_cached_bytes = g_disk_table_cached_bytes > UINT64_MAX - bytes
        ? UINT64_MAX : g_disk_table_cached_bytes + bytes;
}

static disk_table_span *disk_table_span_find_locked(dev_t dev, ino_t ino, uint64_t offset, uint64_t bytes) {
    for (size_t i = 0; i < g_disk_table_span_count; i++) {
        if (g_disk_table_spans[i].dev == dev && g_disk_table_spans[i].ino == ino &&
            g_disk_table_spans[i].offset == offset && g_disk_table_spans[i].bytes == bytes)
            return &g_disk_table_spans[i];
    }
    return NULL;
}

static disk_table_span *disk_table_span_record_locked(dev_t dev, ino_t ino, uint64_t offset, uint64_t bytes,
                                                      ds4_disk_table_mode mode, bool opened, bool emitted) {
    disk_table_span *s = disk_table_span_find_locked(dev, ino, offset, bytes);
    if (s) {
        s->mode = mode;
        if (opened) s->opened = true;
        if (emitted) s->emitted = true;
        return s;
    }
    if (g_disk_table_span_count < DISK_TABLE_SPANS_CAP) {
        s = &g_disk_table_spans[g_disk_table_span_count++];
        *s = (disk_table_span){dev, ino, offset, bytes, mode, opened, emitted};
        return s;
    }
    return NULL;
}

#ifdef __APPLE__
static void engram_table_mmap_warmed(ds4_engram_table *t, int fd, uint64_t offset, uint64_t bytes,
                                     const char *what) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || fd < 0 || !bytes) return;
    const uint64_t floor = offset / (uint64_t)page * (uint64_t)page;
    const uint64_t delta = offset - floor;
    if (bytes > UINT64_MAX - delta || bytes + delta > UINT64_MAX - ((uint64_t)page - 1u)) return;
    const uint64_t map_bytes = (bytes + delta + (uint64_t)page - 1u) / (uint64_t)page * (uint64_t)page;
    void *rows = mmap(NULL, (size_t)map_bytes, PROT_READ, MAP_SHARED, fd, (off_t)floor);
    if (rows != MAP_FAILED) {
        t->owned_map = rows;
        t->owned_map_bytes = map_bytes;
        t->map = (const uint8_t *)rows + delta;
    } else {
        fprintf(stderr, "ds4: %s not mapped (%s); its rows are read with pread\n",
                what ? what : "V4.1 Engram table", strerror(errno));
    }
}
#endif

static bool engram_table_open_internal(ds4_engram_table *t, const char *path,
                                       uint64_t offset, uint32_t rows, bool map_warmed) {
    if (!t) return false;
    *t = (ds4_engram_table){.fd = -1};
    uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
    if (!path || !rows || offset > INT64_MAX || bytes > INT64_MAX - offset) {
        errno = EINVAL;
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) goto fail;
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || offset + bytes > (uint64_t)st.st_size) {
        errno = EINVAL;
        goto fail;
    }
    ds4_disk_table_mode mode = DS4_DISK_TABLE_TOUCHED;
#ifdef __APPLE__
    if (fcntl(fd, F_RDAHEAD, 0) != 0) goto fail;
    bool seen = false, accounted = false;
    pthread_mutex_lock(&g_disk_table_mutex);
    disk_table_span *sp = disk_table_span_find_locked(st.st_dev, st.st_ino, offset, bytes);
    if (sp) {
        mode = sp->mode;
        if (sp->opened) seen = true;
        else accounted = true;
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
    if (!seen) {
        if (accounted) {
            if (mode == DS4_DISK_TABLE_UNCACHED && fcntl(fd, F_NOCACHE, 1) != 0) goto fail;
            disk_table_emit_json("V4.1 Engram table", bytes,
                                 mode == DS4_DISK_TABLE_WARMED ? "memory"
                                 : mode == DS4_DISK_TABLE_TOUCHED ? "ssd" : "ssd uncached");
            pthread_mutex_lock(&g_disk_table_mutex);
            disk_table_span_record_locked(st.st_dev, st.st_ino, offset, bytes, mode, true, true);
            pthread_mutex_unlock(&g_disk_table_mutex);
        } else {
            mode = ds4_disk_table_mode_for(bytes, "V4.1 Engram table");
            if (mode == DS4_DISK_TABLE_UNCACHED && fcntl(fd, F_NOCACHE, 1) != 0) goto fail;
            pthread_mutex_lock(&g_disk_table_mutex);
            disk_table_span_record_locked(st.st_dev, st.st_ino, offset, bytes, mode, true, true);
            pthread_mutex_unlock(&g_disk_table_mutex);
        }
    } else if (mode == DS4_DISK_TABLE_UNCACHED && fcntl(fd, F_NOCACHE, 1) != 0) {
        goto fail;
    }
    if (mode == DS4_DISK_TABLE_WARMED && !seen && !accounted)
        ds4_disk_table_warm(path, offset, bytes, "V4.1 Engram table");
#endif
    *t = (ds4_engram_table){.fd = fd, .offset = offset, .rows = rows};
#ifdef __APPLE__
    if (map_warmed && mode == DS4_DISK_TABLE_WARMED)
        engram_table_mmap_warmed(t, fd, offset, bytes, "V4.1 Engram table");
#else
    (void)map_warmed;
#endif
    return true;
fail: {
        int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
}

bool ds4_engram_table_open(ds4_engram_table *t, const char *path,
                           uint64_t offset, uint32_t rows) {
    return engram_table_open_internal(t, path, offset, rows, false);
}

bool ds4_engram_table_open_ram(ds4_engram_table *t, const char *path,
                               uint64_t offset, uint32_t rows) {
    return engram_table_open_internal(t, path, offset, rows, true);
}

bool ds4_engram_table_open_mapped(ds4_engram_table *t, const char *path,
                                  uint64_t offset, uint32_t rows,
                                  const uint8_t *map, const char *what) {
    if (!t || !map) {
        errno = EINVAL;
        return false;
    }
    *t = (ds4_engram_table){.fd = -1};
    const uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
    if (!path || !rows || offset > INT64_MAX || bytes > INT64_MAX - offset) {
        errno = EINVAL;
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        const int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || offset + bytes > (uint64_t)st.st_size) {
        close(fd);
        errno = EINVAL;
        return false;
    }
#ifdef __APPLE__
    if (fcntl(fd, F_RDAHEAD, 0) != 0) {
        const int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
#endif
    bool emit = false;
    pthread_mutex_lock(&g_disk_table_mutex);
    disk_table_span *sp = disk_table_span_find_locked(st.st_dev, st.st_ino, offset, bytes);
    if (!sp) {
        disk_table_add_cached_locked(bytes);
        disk_table_span_record_locked(st.st_dev, st.st_ino, offset, bytes, DS4_DISK_TABLE_WARMED, true, true);
        emit = true;
    } else if (!sp->emitted) {
        sp->mode = DS4_DISK_TABLE_WARMED;
        sp->opened = true;
        sp->emitted = true;
        emit = true;
    } else {
        sp->opened = true;
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
    if (emit) {
        const char *label = what && what[0] ? what : "V4.1 Engram table";
        disk_table_emit_json(label, bytes, "memory");
    }
    *t = (ds4_engram_table){.fd = fd, .offset = offset, .rows = rows, .map = map};
    return true;
}

void ds4_disk_table_note_mapped(int fd, uint64_t offset, uint64_t bytes) {
    if (!bytes) return;
    dev_t dev = 0;
    ino_t ino = 0;
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0) {
        dev = st.st_dev;
        ino = st.st_ino;
    }
    pthread_mutex_lock(&g_disk_table_mutex);
    if (!disk_table_span_find_locked(dev, ino, offset, bytes)) {
        disk_table_add_cached_locked(bytes);
        disk_table_span_record_locked(dev, ino, offset, bytes, DS4_DISK_TABLE_WARMED, false, false);
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
}

void ds4_disk_table_note_resident(uint64_t bytes) {
    pthread_mutex_lock(&g_disk_table_mutex);
    g_disk_table_resident_bytes = bytes;
    g_disk_table_planned_bytes = 0;
    g_disk_table_cached_bytes = 0;
    g_disk_table_span_count = 0;
    if (bytes == 0) {
        g_disk_table_gpu_ceiling = 0;
        g_disk_table_ram_ceiling = 0;
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
}

void ds4_disk_table_note_planned(uint64_t mapped_weights, uint64_t planned_total) {
    pthread_mutex_lock(&g_disk_table_mutex);
    if (mapped_weights) g_disk_table_resident_bytes = mapped_weights;
    g_disk_table_planned_bytes = planned_total;
    g_disk_table_cached_bytes = 0;
    g_disk_table_span_count = 0;
    pthread_mutex_unlock(&g_disk_table_mutex);
}

void ds4_disk_table_note_ceiling(uint64_t gpu_ceiling, uint64_t ram_ceiling) {
    pthread_mutex_lock(&g_disk_table_mutex);
    g_disk_table_gpu_ceiling = gpu_ceiling;
    g_disk_table_ram_ceiling = ram_ceiling;
    pthread_mutex_unlock(&g_disk_table_mutex);
}

uint64_t ds4_disk_table_ram_ceiling(void) {
    pthread_mutex_lock(&g_disk_table_mutex);
    const uint64_t ceiling = g_disk_table_ram_ceiling ? g_disk_table_ram_ceiling : g_disk_table_gpu_ceiling;
    pthread_mutex_unlock(&g_disk_table_mutex);
    return ceiling;
}

static uint64_t disk_table_physical_bytes(void) {
#ifdef __APPLE__
    uint64_t bytes = 0;
    size_t len = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &len, NULL, 0) == 0) return bytes;
#endif
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? (uint64_t)pages * (uint64_t)page : 0;
}

static bool disk_table_fits_ram_locked(uint64_t extra_bytes) {
    const uint64_t physical = disk_table_physical_bytes();
    const uint64_t min_headroom = UINT64_C(16) << 30;
    const uint64_t ceiling = g_disk_table_ram_ceiling ? g_disk_table_ram_ceiling : g_disk_table_gpu_ceiling;
    const uint64_t planned = g_disk_table_planned_bytes ? g_disk_table_planned_bytes : g_disk_table_resident_bytes;
    if (ceiling) {
        if (planned >= ceiling) return false;
        const uint64_t used = planned > UINT64_MAX - g_disk_table_cached_bytes
            ? UINT64_MAX : planned + g_disk_table_cached_bytes;
        return used <= ceiling && extra_bytes <= ceiling - used;
    }
    if (physical) {
        const uint64_t used = g_disk_table_resident_bytes > UINT64_MAX - g_disk_table_cached_bytes
            ? UINT64_MAX : g_disk_table_resident_bytes + g_disk_table_cached_bytes;
        const uint64_t need = used > UINT64_MAX - extra_bytes ? UINT64_MAX : used + extra_bytes;
        const bool tight = (double)planned > 0.80 * (double)physical ||
            physical <= planned || physical - planned < min_headroom;
        return !tight && (double)need <= 0.70 * (double)physical;
    }
    return false;
}

bool ds4_disk_table_fits_ram_strict(uint64_t table_bytes) {
    const char *force = getenv("DS4_DISK_TABLE_CACHE");
    if (force && (!strcmp(force, "0") || !strcmp(force, "touched"))) return false;
    pthread_mutex_lock(&g_disk_table_mutex);
    const bool fits = disk_table_fits_ram_locked(table_bytes);
    pthread_mutex_unlock(&g_disk_table_mutex);
    return fits;
}

bool ds4_disk_table_fits_ram(uint64_t table_bytes) {
    const char *force = getenv("DS4_DISK_TABLE_CACHE");
    if (force && force[0]) return strcmp(force, "0") != 0 && strcmp(force, "touched") != 0;
    return ds4_disk_table_fits_ram_strict(table_bytes);
}

uint32_t ds4_disk_table_ram_capacity(uint64_t table0_bytes, uint64_t table1_bytes) {
    const char *force = getenv("DS4_DISK_TABLE_CACHE");
    if (force && (!strcmp(force, "0") || !strcmp(force, "touched"))) return 0u;
    pthread_mutex_lock(&g_disk_table_mutex);
    uint32_t cap = 0u;
    uint64_t sum = 0u;
    const uint64_t sizes[2] = {table0_bytes, table1_bytes};
    for (uint32_t i = 0; i < 2u; i++) {
        if (!sizes[i] || sum > UINT64_MAX - sizes[i]) continue;
        if (disk_table_fits_ram_locked(sum + sizes[i])) {
            sum += sizes[i];
            cap++;
        }
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
    return cap;
}

ds4_disk_table_mode ds4_disk_table_mode_for(uint64_t table_bytes, const char *what) {
    const char *force = getenv("DS4_DISK_TABLE_CACHE");
    const bool forced = force && force[0];
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const uint64_t physical = disk_table_physical_bytes();
    const uint64_t min_headroom = UINT64_C(16) << 30;
    pthread_mutex_lock(&g_disk_table_mutex);
    const uint64_t ceiling = g_disk_table_ram_ceiling ? g_disk_table_ram_ceiling : g_disk_table_gpu_ceiling;
    const uint64_t planned = g_disk_table_planned_bytes ? g_disk_table_planned_bytes : g_disk_table_resident_bytes;
    uint64_t need = 0;
    bool tight = false, fits = false;
    if (ceiling) {
        const uint64_t used = planned > UINT64_MAX - g_disk_table_cached_bytes
            ? UINT64_MAX : planned + g_disk_table_cached_bytes;
        need = used > UINT64_MAX - table_bytes ? UINT64_MAX : used + table_bytes;
        tight = planned >= ceiling;
        fits = !tight && used <= ceiling && table_bytes <= ceiling - used;
    } else {
        const uint64_t used = g_disk_table_resident_bytes > UINT64_MAX - g_disk_table_cached_bytes
            ? UINT64_MAX : g_disk_table_resident_bytes + g_disk_table_cached_bytes;
        need = used > UINT64_MAX - table_bytes ? UINT64_MAX : used + table_bytes;
        tight = physical &&
            ((double)planned > 0.80 * (double)physical ||
             physical <= planned ||
             physical - planned < min_headroom);
        fits = !tight && physical && (double)need <= 0.70 * (double)physical;
    }
    ds4_disk_table_mode mode = fits ? DS4_DISK_TABLE_WARMED
                             : tight ? DS4_DISK_TABLE_UNCACHED : DS4_DISK_TABLE_TOUCHED;
    if (forced) mode = !strcmp(force, "0") ? DS4_DISK_TABLE_UNCACHED
                     : !strcmp(force, "touched") ? DS4_DISK_TABLE_TOUCHED : DS4_DISK_TABLE_WARMED;
    if (mode == DS4_DISK_TABLE_WARMED) disk_table_add_cached_locked(table_bytes);
    pthread_mutex_unlock(&g_disk_table_mutex);
    const char *why = forced ? " (DS4_DISK_TABLE_CACHE)" : "";
    char budget[128];
    if (ceiling) {
        if (fits) snprintf(budget, sizeof(budget), "within %.1f GiB memory ceiling", ceiling / gib);
        else if (tight) snprintf(budget, sizeof(budget), "%.1f GiB planned at %.1f GiB memory ceiling", planned / gib, ceiling / gib);
        else snprintf(budget, sizeof(budget), "over %.1f GiB memory ceiling", ceiling / gib);
    } else {
        if (fits) snprintf(budget, sizeof(budget), "70%% of %.0f GiB is %.1f", physical / gib, 0.70 * physical / gib);
        else if (tight) snprintf(budget, sizeof(budget), "%.1f GiB planned of %.0f GiB", planned / gib, physical / gib);
        else snprintf(budget, sizeof(budget), "over 70%% of %.0f GiB", physical / gib);
    }
    const char *how = mode == DS4_DISK_TABLE_WARMED ? "through the page cache, warming in the background"
                    : mode == DS4_DISK_TABLE_TOUCHED ? "through the page cache, only the rows prompts touch"
                    : "read from the SSD uncached";
    fprintf(stderr, "ds4: %s: %.1f GiB %s (%.1f GiB with the %s, %s)%s\n",
            what, table_bytes / gib, how, need / gib, ceiling ? "planned launch" : "resident weights", budget, why);
    disk_table_emit_json(what, table_bytes,
                         mode == DS4_DISK_TABLE_WARMED ? "memory"
                         : mode == DS4_DISK_TABLE_TOUCHED ? "ssd" : "ssd uncached");
    return mode;
}

typedef struct {
    char *path;
    uint64_t offset, bytes;
    const char *what;
    bool background;
} disk_table_warm_job;

enum { DISK_TABLE_WARM_CAP = 8 };
static bool g_disk_table_warm_defer;
static disk_table_warm_job g_disk_table_warm_jobs[DISK_TABLE_WARM_CAP];
static size_t g_disk_table_warm_pending;

static bool disk_table_warm_early(void) {
    const char *env = getenv("DS4_DISK_TABLE_WARM_EARLY");
    return env && env[0] && strcmp(env, "0") != 0;
}

static void disk_table_warm_run(const disk_table_warm_job *job) {
#ifdef __APPLE__
    if (job->background) pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
    const double gib = 1024.0 * 1024.0 * 1024.0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    enum { CHUNK = 8u << 20 };
    uint8_t *buf = malloc(CHUNK);
    int fd = open(job->path, O_RDONLY | O_CLOEXEC);
    uint64_t done = 0;
    if (buf && fd >= 0) {
        while (done < job->bytes) {
            const size_t n = job->bytes - done > CHUNK ? CHUNK : (size_t)(job->bytes - done);
            const ssize_t got = pread(fd, buf, n, (off_t)(job->offset + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) break;
            done += (uint64_t)got;
        }
    }
    if (fd >= 0) close(fd);
    free(buf);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "ds4: %s warm: %.1f of %.1f GiB in the page cache in %.1f s\n", job->what,
            done / gib, job->bytes / gib, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9);
}

static void *disk_table_warm_thread(void *arg) {
    disk_table_warm_job *job = arg;
    disk_table_warm_run(job);
    free(job->path);
    free(job);
    return NULL;
}

static void *disk_table_warm_join_thread(void *arg) {
    disk_table_warm_run(arg);
    return NULL;
}

static void disk_table_warm_spawn_detached(char *path, uint64_t offset, uint64_t bytes, const char *what) {
    disk_table_warm_job *job = malloc(sizeof(*job));
    if (!job) {
        free(path);
        return;
    }
    *job = (disk_table_warm_job){.path = path, .offset = offset, .bytes = bytes, .what = what, .background = true};
    pthread_t thread;
    if (!job->path || pthread_create(&thread, NULL, disk_table_warm_thread, job) != 0) {
        free(job->path);
        free(job);
        return;
    }
    pthread_detach(thread);
}

bool ds4_disk_table_warm_defer_enter(void) {
    if (disk_table_warm_early()) return false;
    pthread_mutex_lock(&g_disk_table_mutex);
    const bool entered = !g_disk_table_warm_defer;
    if (entered) g_disk_table_warm_defer = true;
    pthread_mutex_unlock(&g_disk_table_mutex);
    return entered;
}

size_t ds4_disk_table_warm_pending_count(void) {
    pthread_mutex_lock(&g_disk_table_mutex);
    const size_t n = g_disk_table_warm_pending;
    pthread_mutex_unlock(&g_disk_table_mutex);
    return n;
}

void ds4_disk_table_warm_discard(void) {
    pthread_mutex_lock(&g_disk_table_mutex);
    g_disk_table_warm_defer = false;
    for (size_t i = 0; i < g_disk_table_warm_pending; i++) free(g_disk_table_warm_jobs[i].path);
    g_disk_table_warm_pending = 0;
    pthread_mutex_unlock(&g_disk_table_mutex);
}

void ds4_disk_table_warm_flush(bool wait) {
    disk_table_warm_job jobs[DISK_TABLE_WARM_CAP];
    size_t n = 0;
    pthread_mutex_lock(&g_disk_table_mutex);
    g_disk_table_warm_defer = false;
    n = g_disk_table_warm_pending;
    if (n) memcpy(jobs, g_disk_table_warm_jobs, n * sizeof(jobs[0]));
    g_disk_table_warm_pending = 0;
    pthread_mutex_unlock(&g_disk_table_mutex);
    if (!n) return;
    if (!wait) {
        for (size_t i = 0; i < n; i++)
            disk_table_warm_spawn_detached(jobs[i].path, jobs[i].offset, jobs[i].bytes, jobs[i].what);
        return;
    }
    pthread_t threads[DISK_TABLE_WARM_CAP];
    bool spawned[DISK_TABLE_WARM_CAP] = {0};
    for (size_t i = 1; i < n; i++) {
        jobs[i].background = false;
        if (pthread_create(&threads[i], NULL, disk_table_warm_join_thread, &jobs[i]) == 0) spawned[i] = true;
    }
    jobs[0].background = false;
    disk_table_warm_run(&jobs[0]);
    for (size_t i = 1; i < n; i++) {
        if (spawned[i]) pthread_join(threads[i], NULL);
        else disk_table_warm_run(&jobs[i]);
    }
    for (size_t i = 0; i < n; i++) free(jobs[i].path);
}

void ds4_disk_table_warm(const char *path, uint64_t offset, uint64_t bytes, const char *what) {
    if (!path || !bytes) return;
    pthread_mutex_lock(&g_disk_table_mutex);
    if (g_disk_table_warm_defer) {
        for (size_t i = 0; i < g_disk_table_warm_pending; i++) {
            const disk_table_warm_job *p = &g_disk_table_warm_jobs[i];
            if (p->offset == offset && p->bytes == bytes && strcmp(p->path, path) == 0) {
                pthread_mutex_unlock(&g_disk_table_mutex);
                return;
            }
        }
        if (g_disk_table_warm_pending < DISK_TABLE_WARM_CAP) {
            char *dup = strdup(path);
            if (dup) {
                g_disk_table_warm_jobs[g_disk_table_warm_pending++] = (disk_table_warm_job){
                    .path = dup, .offset = offset, .bytes = bytes, .what = what, .background = false,
                };
                pthread_mutex_unlock(&g_disk_table_mutex);
                return;
            }
        }
    }
    pthread_mutex_unlock(&g_disk_table_mutex);
    char *dup = strdup(path);
    if (!dup) return;
    disk_table_warm_spawn_detached(dup, offset, bytes, what);
}

void ds4_engram_table_close(ds4_engram_table *t) {
    if (!t) return;
    if (t->owned_map && t->owned_map_bytes) munmap(t->owned_map, (size_t)t->owned_map_bytes);
    if (t->fd >= 0) close(t->fd);
    *t = (ds4_engram_table){.fd = -1};
}

bool ds4_engram_table_open_remote(ds4_engram_table *t, ds4_disk_rows_client *client,
                                  uint32_t remote_table, uint32_t rows) {
    if (!t || !client || !rows) {
        errno = EINVAL;
        return false;
    }
    *t = (ds4_engram_table){.fd = -1, .rows = rows, .remote = client, .remote_table = remote_table};
    return true;
}

enum { ENGRAM_BF16_INVALID = UINT16_MAX };

static uint16_t g_engram_bf16[256][256];
static pthread_once_t g_engram_bf16_once = PTHREAD_ONCE_INIT;

static uint16_t engram_bf16(unsigned scale, unsigned code) {
    if ((code & 127u) == 127u || scale == 255u) return ENGRAM_BF16_INVALID;
    float value = ldexpf(ds4_e4m3fn_value((uint8_t)code), (int)scale - 127);
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&value, &bits, sizeof(value));
    return isfinite(value) ? (uint16_t)(bits >> 16) : ENGRAM_BF16_INVALID;
}

static void init_engram_bf16(void) {
    for (unsigned scale = 0; scale < 256; scale++)
        for (unsigned code = 0; code < 256; code++) g_engram_bf16[scale][code] = engram_bf16(scale, code);
}

static bool decode_row(const uint8_t raw[DS4_ENGRAM_ROW_BYTES], float *out) {
    pthread_once(&g_engram_bf16_once, init_engram_bf16);
    for (int j = 0; j < DS4_ENGRAM_DIM; j++) {
        const uint16_t value = g_engram_bf16[raw[DS4_ENGRAM_DIM + j / 32]][raw[j]];
        if (value == ENGRAM_BF16_INVALID) {
            errno = EDOM;
            return false;
        }
        const uint32_t bits = (uint32_t)value << 16;
        memcpy(out + j, &bits, sizeof(bits));
    }
    return true;
}

static bool decode_engram_row(const uint8_t *raw, float *out, const void *ctx) {
    (void)ctx;
    return decode_row(raw, out);
}

enum { ENGRAM_READERS = 16, ENGRAM_PARALLEL_MIN_ROWS = 8 };

static ds4_disk_rows_source engram_source(const ds4_engram_table *t) {
    return (ds4_disk_rows_source){
        .table = {t->fd, t->offset, t->rows, DS4_ENGRAM_ROW_BYTES},
        .map = t->remote ? NULL : t->map,
        .remote = t->remote, .remote_table = t->remote_table,
        .out_width = DS4_ENGRAM_DIM, .decode = decode_engram_row,
    };
}

bool ds4_engram_read(const ds4_engram_table *t, const uint32_t *rows,
                     size_t count, float *out) {
    if (!t || (t->fd < 0 && !t->map && !t->remote)) {
        errno = EINVAL;
        return false;
    }
    const ds4_disk_rows_source src = engram_source(t);
    return ds4_disk_rows_read(&src, rows, count, out, 1, SIZE_MAX);
}

bool ds4_engram_read_batch(const ds4_engram_table *t, const uint32_t *rows,
                           size_t tokens, size_t stride, float *out) {
    if (!t || (t->fd < 0 && !t->map && !t->remote) || (tokens && (!rows || !out || stride < DS4_ENGRAM_COLS)) ||
        tokens > SIZE_MAX / (DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(*out)) ||
        (tokens && tokens - 1 > (SIZE_MAX / sizeof(*rows) - DS4_ENGRAM_COLS) / stride)) {
        errno = EINVAL;
        return false;
    }
    if (!tokens) return true;
    enum { BATCH_TOKENS = 2048 };
    uint32_t *ids = malloc((tokens < BATCH_TOKENS ? tokens : BATCH_TOKENS) * DS4_ENGRAM_COLS * sizeof(*ids));
    if (!ids) return false;
    const ds4_disk_rows_source src = engram_source(t);
    bool ok = true;
    for (size_t start = 0; ok && start < tokens; start += BATCH_TOKENS) {
        const size_t n = tokens - start < BATCH_TOKENS ? tokens - start : BATCH_TOKENS;
        for (size_t i = 0; i < n * DS4_ENGRAM_COLS; i++)
            ids[i] = rows[(start + i / DS4_ENGRAM_COLS) * stride + i % DS4_ENGRAM_COLS];
        ok = ds4_disk_rows_read(&src, ids, n * DS4_ENGRAM_COLS, out + start * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM,
                                ENGRAM_READERS, ENGRAM_PARALLEL_MIN_ROWS);
    }
    const int saved = errno;
    free(ids);
    errno = saved;
    return ok;
}

struct ds4_engram_reader {
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ds4_engram_table table[2];
    uint32_t *ids[2];
    size_t tokens, capacity;
    float *out[2];
    bool owned[2], read[2], ok[2], active, stop;
    int error[2];
    uint64_t job, taken;
};

static void *engram_reader_loop(void *arg) {
    ds4_engram_reader *r = arg;
    pthread_mutex_lock(&r->mu);
    while (!r->stop) {
        if (r->taken == r->job) {
            pthread_cond_wait(&r->cv, &r->mu);
            continue;
        }
        r->taken = r->job;
        for (unsigned i = 0; i < 2; i++) {
            bool ok = true;
            int error = 0;
            if (r->owned[i]) {
                pthread_mutex_unlock(&r->mu);
                ok = ds4_engram_read_batch(&r->table[i], r->ids[i], r->tokens, DS4_ENGRAM_COLS, r->out[i]);
                error = ok ? 0 : errno;
                pthread_mutex_lock(&r->mu);
            }
            r->ok[i] = ok;
            r->error[i] = error;
            r->read[i] = true;
            pthread_cond_broadcast(&r->cv);
        }
    }
    pthread_mutex_unlock(&r->mu);
    return NULL;
}

ds4_engram_reader *ds4_engram_reader_create(void) {
    ds4_engram_reader *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    if (pthread_mutex_init(&r->mu, NULL) != 0) {
        free(r);
        return NULL;
    }
    if (pthread_cond_init(&r->cv, NULL) != 0) {
        pthread_mutex_destroy(&r->mu);
        free(r);
        return NULL;
    }
    if (pthread_create(&r->thread, NULL, engram_reader_loop, r) != 0) {
        pthread_cond_destroy(&r->cv);
        pthread_mutex_destroy(&r->mu);
        free(r);
        return NULL;
    }
    return r;
}

static bool engram_reader_reserve(ds4_engram_reader *r, size_t tokens) {
    if (tokens <= r->capacity) return true;
    if (tokens > SIZE_MAX / (DS4_ENGRAM_COLS * sizeof(uint32_t))) {
        errno = EINVAL;
        return false;
    }
    for (int i = 0; i < 2; i++) {
        uint32_t *grown = realloc(r->ids[i], tokens * DS4_ENGRAM_COLS * sizeof(uint32_t));
        if (!grown) return false;
        r->ids[i] = grown;
    }
    r->capacity = tokens;
    return true;
}

bool ds4_engram_reader_start(ds4_engram_reader *r, const ds4_engram_table *tables, const bool *owned,
                             const uint32_t *const *ids, size_t tokens, float *const *out) {
    if (!r || !tables || !owned || !ids || !out || !tokens ||
        (owned[0] && (!ids[0] || !out[0])) || (owned[1] && (!ids[1] || !out[1]))) {
        errno = EINVAL;
        return false;
    }
    pthread_mutex_lock(&r->mu);
    if (r->active) {
        pthread_mutex_unlock(&r->mu);
        errno = EBUSY;
        return false;
    }
    if (!engram_reader_reserve(r, tokens)) {
        const int saved = errno;
        pthread_mutex_unlock(&r->mu);
        errno = saved;
        return false;
    }
    memcpy(r->table, tables, sizeof(r->table));
    for (int i = 0; i < 2; i++) {
        r->owned[i] = owned[i];
        r->out[i] = owned[i] ? out[i] : NULL;
        if (owned[i]) memcpy(r->ids[i], ids[i], tokens * DS4_ENGRAM_COLS * sizeof(uint32_t));
    }
    r->tokens = tokens;
    r->read[0] = r->read[1] = false;
    r->active = true;
    r->job++;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return true;
}

bool ds4_engram_reader_wait(ds4_engram_reader *r, unsigned table) {
    if (!r || table > 1) {
        errno = EINVAL;
        return false;
    }
    pthread_mutex_lock(&r->mu);
    if (!r->active) {
        pthread_mutex_unlock(&r->mu);
        errno = EINVAL;
        return false;
    }
    ds4_disk_rows_wait_begin();
    while (!r->read[table]) pthread_cond_wait(&r->cv, &r->mu);
    ds4_disk_rows_wait_end();
    const bool ok = r->ok[table];
    const int error = r->error[table];
    pthread_mutex_unlock(&r->mu);
    if (!ok) errno = error;
    return ok;
}

bool ds4_engram_reader_join(ds4_engram_reader *r) {
    if (!r) return true;
    pthread_mutex_lock(&r->mu);
    if (!r->active) {
        pthread_mutex_unlock(&r->mu);
        return true;
    }
    ds4_disk_rows_wait_begin();
    while (!r->read[0] || !r->read[1]) pthread_cond_wait(&r->cv, &r->mu);
    ds4_disk_rows_wait_end();
    const bool ok = r->ok[0] && r->ok[1];
    const int error = r->ok[0] ? r->error[1] : r->error[0];
    r->active = false;
    pthread_mutex_unlock(&r->mu);
    if (!ok) errno = error;
    return ok;
}

void ds4_engram_reader_free(ds4_engram_reader *r) {
    if (!r) return;
    ds4_engram_reader_join(r);
    pthread_mutex_lock(&r->mu);
    r->stop = true;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    pthread_join(r->thread, NULL);
    pthread_cond_destroy(&r->cv);
    pthread_mutex_destroy(&r->mu);
    free(r->ids[0]);
    free(r->ids[1]);
    free(r);
}
