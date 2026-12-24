#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L
#include "ds4_ssd.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static const uint64_t DS4_GIB = 1024ull * 1024ull * 1024ull;

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes) {
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !bytes || !isdigit((unsigned char)s[0])) return false;

    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || v == 0 || v > UINT64_MAX / DS4_GIB) return false;

    if (*end != '\0') {
        if (*end != 'g' && *end != 'G') return false;
        const char *p = end + 1;
        if (*p == 'i' || *p == 'I') p++;
        if (*p == 'b' || *p == 'B') p++;
        if (*p != '\0') return false;
    }

    *bytes = (uint64_t)v * DS4_GIB;
    return true;
}

bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes) {
    if (experts) *experts = 0;
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !experts || !bytes || !isdigit((unsigned char)s[0])) return false;

    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || v == 0) return false;

    if (*end == '\0') {
        if (v > UINT32_MAX) return false;
        *experts = (uint32_t)v;
        return true;
    }

    const char u = (char)toupper((unsigned char)*end);
    const unsigned shift =
        u == 'K' ? 10u :
        u == 'M' ? 20u :
        u == 'G' ? 30u :
        u == 'T' ? 40u : 0u;
    if (!shift) return false;

    const char *p = end + 1;
    if (*p == 'i' || *p == 'I') p++;
    if (*p == 'b' || *p == 'B') p++;
    if (*p != '\0' || v > (UINT64_MAX >> shift)) return false;

    *bytes = (uint64_t)v << shift;
    return true;
}

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes) {
    if (bytes == 0 || per_expert_bytes == 0) return 0;
    const uint64_t experts = bytes / per_expert_bytes;
    if (experts == 0 || experts > UINT32_MAX) return 0;
    return (uint32_t)experts;
}

static uint64_t ds4_ssd_auto_cache_percent(uint32_t default_percent) {
    const char *env = getenv("DS4_SSD_AUTO_CACHE_PCT");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && errno == 0 &&
            v >= 50 && v <= 95) {
            return (uint64_t)v;
        }
        fprintf(stderr,
                "ds4: invalid DS4_SSD_AUTO_CACHE_PCT=%s (want 50..95); "
                "using default\n",
                env);
    }
    return default_percent;
}

bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (recommended_bytes == 0 || per_expert_bytes == 0 ||
        default_percent < 50 || default_percent > 95) return false;

    const uint64_t pct = ds4_ssd_auto_cache_percent(default_percent);
    out->model_target_bytes =
        recommended_bytes > UINT64_MAX / pct ?
            UINT64_MAX : (recommended_bytes * pct) / 100ull;
    if (model_limit_bytes != 0 && out->model_target_bytes > model_limit_bytes)
        out->model_target_bytes = model_limit_bytes;
    if (out->model_target_bytes > non_routed_bytes) {
        out->cache_bytes = out->model_target_bytes - non_routed_bytes;
    }

    uint64_t cache_experts = out->cache_bytes / per_expert_bytes;
    if (cache_experts == 0) cache_experts = 1;
    if (max_model_experts != 0 && cache_experts > max_model_experts) {
        cache_experts = max_model_experts;
    }
    if (cache_experts > UINT32_MAX) cache_experts = UINT32_MAX;

    out->cache_experts = (uint32_t)cache_experts;
    out->effective_cache_bytes = cache_experts * per_expert_bytes;
    return out->cache_experts != 0;
}

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes) {
    if (!lock) return false;
    lock->ptr = NULL;
    lock->bytes = 0;
    if (bytes == 0) return true;
    if (bytes > (uint64_t)SIZE_MAX) {
        fprintf(stderr,
                "ds4: --simulate-used-memory is too large for this process\n");
        return false;
    }

    void *ptr = mmap(NULL,
                     (size_t)bytes,
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1,
                     0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr,
                "ds4: --simulate-used-memory mmap %.2f GiB failed: %s\n",
                (double)bytes / (double)DS4_GIB,
                strerror(errno));
        return false;
    }

    const long page_long = sysconf(_SC_PAGESIZE);
    const uint64_t page = page_long > 0 ? (uint64_t)page_long : 4096ull;
    const uint64_t chunk_bytes = 256ull * 1024ull * 1024ull;
    volatile unsigned char *p = (volatile unsigned char *)ptr;

    uint64_t locked = 0;
    for (uint64_t off = 0; off < bytes; off += chunk_bytes) {
        uint64_t len = bytes - off;
        if (len > chunk_bytes) len = chunk_bytes;

        for (uint64_t pos = off; pos < off + len; pos += page) {
            p[pos] = (unsigned char)(pos / page);
        }
        if (len != 0) p[off + len - 1u] = 1;

        if (mlock((void *)(p + off), (size_t)len) != 0) {
            fprintf(stderr,
                    "ds4: --simulate-used-memory mlock failed after %.2f/%.2f GiB: %s\n",
                    (double)locked / (double)DS4_GIB,
                    (double)bytes / (double)DS4_GIB,
                    strerror(errno));
            if (locked != 0) munlock(ptr, (size_t)locked);
            munmap(ptr, (size_t)bytes);
            return false;
        }
        locked += len;
    }

    lock->ptr = ptr;
    lock->bytes = bytes;
    fprintf(stderr,
            "ds4: simulated used memory: locked %.2f GiB before model load\n",
            (double)bytes / (double)DS4_GIB);
    return true;
}

void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock) {
    if (!lock || !lock->ptr || lock->bytes == 0) return;
    munlock(lock->ptr, (size_t)lock->bytes);
    munmap(lock->ptr, (size_t)lock->bytes);
    lock->ptr = NULL;
    lock->bytes = 0;
}

typedef struct ds4_ssd_io_chunk {
    uint64_t offset;
    uint64_t len;
    uint8_t *dst;
    struct ds4_ssd_io_job *job;
    struct ds4_ssd_io_chunk *prev;
    struct ds4_ssd_io_chunk *next;
    int queued;
    int queue_priority;
    int finished;
    int ok;
} ds4_ssd_io_chunk;

struct ds4_ssd_io_job {
    ds4_ssd_io *io;
    uint32_t layer;
    int32_t expert;
    int priority;
    int cancelled;
    int failed;
    int done;
    int refs;
    uint32_t n_chunks;
    uint32_t queued_chunks;
    uint32_t inflight_chunks;
    uint32_t finished_chunks;
    ds4_ssd_io_chunk *chunks;
    uint64_t bytes_read;
    double created_ms;
    struct ds4_ssd_io_job *next;
};

struct ds4_ssd_io {
    int fd;
    uint32_t threads;
    uint64_t chunk_bytes;
    int nocache;
    pthread_t *workers;
    pthread_mutex_t mu;
    pthread_cond_t work_cond;
    pthread_cond_t done_cond;
    ds4_ssd_io_chunk *head[2];
    ds4_ssd_io_chunk *tail[2];
    ds4_ssd_io_job *jobs;
    int stopping;
    int started;
    double created_ms;
    ds4_ssd_io_stats stats;
};

static double ds4_ssd_io_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static int ds4_ssd_io_pread_all(int fd, uint64_t offset, uint64_t len,
                                uint8_t *dst) {
    uint64_t pos = 0;
    while (pos < len) {
        const uint64_t rem = len - pos;
        const size_t want = rem > (uint64_t)SSIZE_MAX ?
            (size_t)SSIZE_MAX : (size_t)rem;
        ssize_t nread = pread(fd, dst + pos, want,
                              (off_t)(offset + pos));
        if (nread < 0 && errno == EINTR) continue;
        if (nread <= 0) return 0;
        pos += (uint64_t)nread;
    }
    return 1;
}

static void ds4_ssd_io_push_locked(ds4_ssd_io *io,
                                   ds4_ssd_io_chunk *chunk,
                                   int priority) {
    chunk->queue_priority = priority;
    chunk->prev = io->tail[priority];
    chunk->next = NULL;
    if (io->tail[priority]) io->tail[priority]->next = chunk;
    else io->head[priority] = chunk;
    io->tail[priority] = chunk;
    chunk->queued = 1;
}

static void ds4_ssd_io_unlink_locked(ds4_ssd_io *io,
                                     ds4_ssd_io_chunk *chunk) {
    const int priority = chunk->queue_priority;
    if (chunk->prev) chunk->prev->next = chunk->next;
    else io->head[priority] = chunk->next;
    if (chunk->next) chunk->next->prev = chunk->prev;
    else io->tail[priority] = chunk->prev;
    chunk->prev = NULL;
    chunk->next = NULL;
    chunk->queued = 0;
    chunk->queue_priority = -1;
}

static void ds4_ssd_io_drop_queued_locked(ds4_ssd_io *io,
                                          ds4_ssd_io_job *job) {
    if (!job || !job->chunks) return;
    for (uint32_t i = 0; i < job->n_chunks; i++) {
        ds4_ssd_io_chunk *chunk = &job->chunks[i];
        if (!chunk->queued) continue;
        ds4_ssd_io_unlink_locked(io, chunk);
        if (job->queued_chunks > 0) job->queued_chunks--;
    }
}

static int ds4_ssd_io_job_complete_locked(const ds4_ssd_io_job *job) {
    if (job->done) return 1;
    if ((job->cancelled || job->failed) && job->inflight_chunks == 0)
        return 1;
    return job->finished_chunks >= job->n_chunks;
}

static void ds4_ssd_io_free_job_locked(ds4_ssd_io *io,
                                       ds4_ssd_io_job *job) {
    ds4_ssd_io_job **link = &io->jobs;
    while (*link && *link != job) link = &(*link)->next;
    if (*link == job) *link = job->next;
    free(job->chunks);
    free(job);
}

static void *ds4_ssd_io_worker(void *arg) {
    ds4_ssd_io *io = (ds4_ssd_io *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stopping &&
               io->head[DS4_SSD_IO_DEMAND] == NULL &&
               io->head[DS4_SSD_IO_PREFETCH] == NULL) {
            pthread_cond_wait(&io->work_cond, &io->mu);
        }
        if (io->stopping) {
            pthread_mutex_unlock(&io->mu);
            break;
        }
        const int priority = io->head[DS4_SSD_IO_DEMAND] ?
            DS4_SSD_IO_DEMAND : DS4_SSD_IO_PREFETCH;
        ds4_ssd_io_chunk *chunk = io->head[priority];
        io->head[priority] = chunk->next;
        if (chunk->next) chunk->next->prev = NULL;
        else io->tail[priority] = NULL;
        chunk->prev = NULL;
        chunk->next = NULL;
        chunk->queued = 0;
        chunk->queue_priority = -1;
        ds4_ssd_io_job *job = chunk->job;
        if (job->queued_chunks > 0) job->queued_chunks--;
        job->inflight_chunks++;
        job->refs++;
        pthread_mutex_unlock(&io->mu);

        const double t0 = ds4_ssd_io_now_ms();
        const int ok = ds4_ssd_io_pread_all(io->fd, chunk->offset, chunk->len,
                                            chunk->dst);
        const double elapsed_ms = ds4_ssd_io_now_ms() - t0;

        pthread_mutex_lock(&io->mu);
        io->stats.busy_ms += elapsed_ms;
        chunk->finished = 1;
        chunk->ok = ok;
        job->inflight_chunks--;
        job->finished_chunks++;
        if (!ok) {
            job->failed = 1;
            if (!job->cancelled) {
                ds4_ssd_io_drop_queued_locked(io, job);
            }
        } else if (!job->cancelled && !job->failed) {
            job->bytes_read += chunk->len;
            if (job->priority == DS4_SSD_IO_DEMAND) {
                io->stats.demand_chunks++;
                io->stats.demand_bytes += chunk->len;
            } else {
                io->stats.prefetch_chunks++;
                io->stats.prefetch_bytes += chunk->len;
            }
        }
        if (ds4_ssd_io_job_complete_locked(job)) {
            job->done = 1;
            pthread_cond_broadcast(&io->done_cond);
        }
        job->refs--;
        if (job->refs == 0) ds4_ssd_io_free_job_locked(io, job);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

uint32_t ds4_ssd_io_default_threads(void) {
    unsigned long value = 4;
    const char *env = getenv("DS4_SSD_IO_THREADS");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        unsigned long v = strtoul(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' &&
            v >= 1 && v <= 16) {
            value = v;
        }
    }
    return (uint32_t)value;
}

uint64_t ds4_ssd_io_default_chunk_bytes(void) {
    uint64_t value = 2ull * 1024ull * 1024ull;
    const char *env = getenv("DS4_SSD_IO_CHUNK_BYTES");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        unsigned long long v = strtoull(env, &end, 10);
        uint64_t mul = 1;
        if (errno == 0 && end != env) {
            if (*end == 'k' || *end == 'K') { mul = 1024ull; end++; }
            else if (*end == 'm' || *end == 'M') { mul = 1024ull * 1024ull; end++; }
            else if (*end == 'g' || *end == 'G') { mul = 1024ull * 1024ull * 1024ull; end++; }
            if (*end == 'i' || *end == 'I') end++;
            if (*end == 'b' || *end == 'B') end++;
            if (*end == '\0' && v > 0 &&
                (uint64_t)v <= UINT64_MAX / mul) {
                const uint64_t bytes = (uint64_t)v * mul;
                if (bytes >= 64ull * 1024ull &&
                    bytes <= 64ull * 1024ull * 1024ull) {
                    value = bytes;
                }
            }
        }
    }
    return value;
}

int ds4_ssd_io_default_nocache(void) {
    const char *env = getenv("DS4_SSD_IO_NOCACHE");
    return env && env[0] && strcmp(env, "0") != 0;
}

ds4_ssd_io *ds4_ssd_io_create(int fd,
                              uint32_t threads,
                              uint64_t chunk_bytes,
                              int nocache) {
    if (fd < 0) return NULL;
    if (threads == 0) threads = ds4_ssd_io_default_threads();
    if (threads > 16) threads = 16;
    if (chunk_bytes == 0) chunk_bytes = ds4_ssd_io_default_chunk_bytes();
    ds4_ssd_io *io = calloc(1, sizeof(*io));
    if (!io) return NULL;
    io->fd = fd;
    io->threads = threads;
    io->chunk_bytes = chunk_bytes;
    io->nocache = nocache != 0;
    io->workers = calloc(threads, sizeof(io->workers[0]));
    if (!io->workers) {
        free(io);
        return NULL;
    }
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->work_cond, NULL);
    pthread_cond_init(&io->done_cond, NULL);
    io->created_ms = ds4_ssd_io_now_ms();
    if (io->nocache) {
#if defined(F_NOCACHE)
        (void)fcntl(io->fd, F_NOCACHE, 1);
#endif
    }
    for (uint32_t i = 0; i < threads; i++) {
        if (pthread_create(&io->workers[i], NULL,
                           ds4_ssd_io_worker, io) != 0) {
            pthread_mutex_lock(&io->mu);
            io->stopping = 1;
            pthread_cond_broadcast(&io->work_cond);
            pthread_mutex_unlock(&io->mu);
            for (uint32_t j = 0; j < i; j++)
                (void)pthread_join(io->workers[j], NULL);
            pthread_mutex_destroy(&io->mu);
            pthread_cond_destroy(&io->work_cond);
            pthread_cond_destroy(&io->done_cond);
            free(io->workers);
            free(io);
            return NULL;
        }
        io->started++;
    }
    return io;
}

void ds4_ssd_io_destroy(ds4_ssd_io *io) {
    if (!io) return;
    pthread_mutex_lock(&io->mu);
    io->stopping = 1;
    for (ds4_ssd_io_job *job = io->jobs; job; job = job->next) {
        if (job->done) continue;
        job->cancelled = 1;
        ds4_ssd_io_drop_queued_locked(io, job);
        if (job->inflight_chunks == 0) job->done = 1;
    }
    pthread_cond_broadcast(&io->work_cond);
    pthread_cond_broadcast(&io->done_cond);
    pthread_mutex_unlock(&io->mu);
    for (int i = 0; i < io->started; i++)
        (void)pthread_join(io->workers[i], NULL);
    if (io->nocache) {
#if defined(F_NOCACHE)
        (void)fcntl(io->fd, F_NOCACHE, 0);
#endif
    }
    pthread_mutex_destroy(&io->mu);
    pthread_cond_destroy(&io->work_cond);
    pthread_cond_destroy(&io->done_cond);
    free(io->workers);
    free(io);
}

ds4_ssd_io_job *ds4_ssd_io_submit(ds4_ssd_io        *io,
                                  const ds4_ssd_io_span *spans,
                                  uint32_t           n_spans,
                                  uint32_t           layer,
                                  int32_t            expert,
                                  int                priority) {
    if (!io || !spans || n_spans == 0) return NULL;
    if (priority != DS4_SSD_IO_DEMAND &&
        priority != DS4_SSD_IO_PREFETCH) {
        return NULL;
    }
    uint64_t total_chunks = 0;
    for (uint32_t i = 0; i < n_spans; i++) {
        if (spans[i].len == 0 || !spans[i].dst) continue;
        if (spans[i].offset > (uint64_t)LLONG_MAX ||
            spans[i].len > (uint64_t)LLONG_MAX - spans[i].offset) {
            return NULL;
        }
        const uint64_t chunks =
            (spans[i].len + io->chunk_bytes - 1) / io->chunk_bytes;
        if (chunks > UINT32_MAX - total_chunks) return NULL;
        total_chunks += chunks;
    }
    ds4_ssd_io_job *job = calloc(1, sizeof(*job));
    if (!job) return NULL;
    job->io = io;
    job->layer = layer;
    job->expert = expert;
    job->priority = priority;
    job->refs = 1;
    job->created_ms = ds4_ssd_io_now_ms();
    job->n_chunks = (uint32_t)total_chunks;
    if (total_chunks != 0) {
        job->chunks = calloc((size_t)total_chunks, sizeof(job->chunks[0]));
        if (!job->chunks) {
            free(job);
            return NULL;
        }
    }
    uint32_t at = 0;
    for (uint32_t i = 0; i < n_spans; i++) {
        if (spans[i].len == 0 || !spans[i].dst) continue;
        uint64_t offset = spans[i].offset;
        uint64_t remaining = spans[i].len;
        uint8_t *dst = (uint8_t *)spans[i].dst;
        while (remaining > 0) {
            const uint64_t len = remaining < io->chunk_bytes ?
                remaining : io->chunk_bytes;
            ds4_ssd_io_chunk *chunk = &job->chunks[at++];
            chunk->offset = offset;
            chunk->len = len;
            chunk->dst = dst;
            chunk->job = job;
            chunk->queue_priority = -1;
            offset += len;
            dst += len;
            remaining -= len;
        }
    }
    pthread_mutex_lock(&io->mu);
    for (uint32_t i = 0; i < job->n_chunks; i++) {
        ds4_ssd_io_push_locked(io, &job->chunks[i], priority);
        job->queued_chunks++;
    }
    job->next = io->jobs;
    io->jobs = job;
    if (priority == DS4_SSD_IO_DEMAND) io->stats.demand_jobs++;
    else io->stats.prefetch_jobs++;
    if (job->n_chunks == 0) job->done = 1;
    pthread_cond_broadcast(&io->work_cond);
    pthread_mutex_unlock(&io->mu);
    return job;
}

int ds4_ssd_io_wait(ds4_ssd_io_job *job) {
    if (!job) return DS4_SSD_IO_FAILED;
    ds4_ssd_io *io = job->io;
    pthread_mutex_lock(&io->mu);
    while (!job->done) pthread_cond_wait(&io->done_cond, &io->mu);
    const int status = job->failed ? DS4_SSD_IO_FAILED :
                       job->cancelled ? DS4_SSD_IO_CANCELLED :
                       DS4_SSD_IO_OK;
    pthread_mutex_unlock(&io->mu);
    return status;
}

int ds4_ssd_io_status(const ds4_ssd_io_job *job) {
    if (!job) return DS4_SSD_IO_FAILED;
    ds4_ssd_io *io = job->io;
    pthread_mutex_lock(&io->mu);
    const int status = job->failed ? DS4_SSD_IO_FAILED :
                       job->cancelled ? DS4_SSD_IO_CANCELLED :
                       job->done ? DS4_SSD_IO_OK : -1;
    pthread_mutex_unlock(&io->mu);
    return status;
}

int ds4_ssd_io_promote(ds4_ssd_io_job *job) {
    if (!job) return 0;
    ds4_ssd_io *io = job->io;
    pthread_mutex_lock(&io->mu);
    if (job->done || job->cancelled || job->failed) {
        const int ok = job->done && !job->failed && !job->cancelled;
        pthread_mutex_unlock(&io->mu);
        return ok;
    }
    if (job->priority != DS4_SSD_IO_DEMAND) {
        job->priority = DS4_SSD_IO_DEMAND;
        io->stats.promoted_jobs++;
        for (uint32_t i = 0; i < job->n_chunks; i++) {
            ds4_ssd_io_chunk *chunk = &job->chunks[i];
            if (!chunk->queued) continue;
            ds4_ssd_io_unlink_locked(io, chunk);
            ds4_ssd_io_push_locked(io, chunk, DS4_SSD_IO_DEMAND);
        }
        pthread_cond_broadcast(&io->work_cond);
    }
    pthread_mutex_unlock(&io->mu);
    return 1;
}

int ds4_ssd_io_cancel(ds4_ssd_io_job *job) {
    if (!job) return DS4_SSD_IO_FAILED;
    ds4_ssd_io *io = job->io;
    pthread_mutex_lock(&io->mu);
    if (job->done) {
        const int status = job->failed ? DS4_SSD_IO_FAILED :
                           job->cancelled ? DS4_SSD_IO_CANCELLED :
                           DS4_SSD_IO_OK;
        pthread_mutex_unlock(&io->mu);
        return status;
    }
    if (!job->cancelled) {
        job->cancelled = 1;
        io->stats.cancelled_jobs++;
        io->stats.cancelled_inflight_chunks += job->inflight_chunks;
    }
    ds4_ssd_io_drop_queued_locked(io, job);
    if (job->inflight_chunks == 0) {
        job->done = 1;
        pthread_cond_broadcast(&io->done_cond);
    }
    while (!job->done) pthread_cond_wait(&io->done_cond, &io->mu);
    const int status = job->failed ? DS4_SSD_IO_FAILED : DS4_SSD_IO_CANCELLED;
    pthread_mutex_unlock(&io->mu);
    return status;
}

void ds4_ssd_io_release(ds4_ssd_io_job *job) {
    if (!job) return;
    ds4_ssd_io *io = job->io;
    pthread_mutex_lock(&io->mu);
    if (--job->refs == 0) ds4_ssd_io_free_job_locked(io, job);
    pthread_mutex_unlock(&io->mu);
}

void ds4_ssd_io_get_stats(ds4_ssd_io *io, ds4_ssd_io_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!io) return;
    pthread_mutex_lock(&io->mu);
    *out = io->stats;
    out->elapsed_ms = ds4_ssd_io_now_ms() - io->created_ms;
    pthread_mutex_unlock(&io->mu);
}

void ds4_ssd_io_get_pending(ds4_ssd_io *io,
                            uint32_t *live_jobs,
                            uint32_t *queued_chunks,
                            uint32_t *inflight_chunks) {
    uint32_t jobs = 0, queued = 0, inflight = 0;
    if (io) {
        pthread_mutex_lock(&io->mu);
        for (ds4_ssd_io_job *job = io->jobs; job; job = job->next) {
            if (job->done) continue;
            jobs++;
            queued += job->queued_chunks;
            inflight += job->inflight_chunks;
        }
        pthread_mutex_unlock(&io->mu);
    }
    if (live_jobs) *live_jobs = jobs;
    if (queued_chunks) *queued_chunks = queued;
    if (inflight_chunks) *inflight_chunks = inflight;
}

uint32_t ds4_ssd_io_job_layer(const ds4_ssd_io_job *job) {
    return job ? job->layer : 0;
}

int32_t ds4_ssd_io_job_expert(const ds4_ssd_io_job *job) {
    return job ? job->expert : -1;
}
