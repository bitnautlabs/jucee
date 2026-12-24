#ifndef DS4_SSD_H
#define DS4_SSD_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    void *ptr;
    uint64_t bytes;
} ds4_ssd_memory_lock;

typedef struct {
    uint64_t model_target_bytes;
    uint64_t cache_bytes;
    uint64_t effective_cache_bytes;
    uint32_t cache_experts;
} ds4_ssd_cache_plan;

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes);
bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes);

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes);
bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out);

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes);
void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock);

typedef struct ds4_ssd_io ds4_ssd_io;
typedef struct ds4_ssd_io_job ds4_ssd_io_job;

typedef struct {
    uint64_t offset;
    uint64_t len;
    void    *dst;
} ds4_ssd_io_span;

enum {
    DS4_SSD_IO_DEMAND = 0,
    DS4_SSD_IO_PREFETCH = 1,
};

enum {
    DS4_SSD_IO_OK = 0,
    DS4_SSD_IO_FAILED = 1,
    DS4_SSD_IO_CANCELLED = 2,
};

typedef struct {
    uint64_t demand_jobs;
    uint64_t prefetch_jobs;
    uint64_t promoted_jobs;
    uint64_t cancelled_jobs;
    uint64_t cancelled_inflight_chunks;
    uint64_t demand_chunks;
    uint64_t prefetch_chunks;
    uint64_t demand_bytes;
    uint64_t prefetch_bytes;
    double busy_ms;
    double elapsed_ms;
} ds4_ssd_io_stats;

uint32_t ds4_ssd_io_default_threads(void);
uint64_t ds4_ssd_io_default_chunk_bytes(void);
int ds4_ssd_io_default_nocache(void);
ds4_ssd_io *ds4_ssd_io_create(int fd,
                              uint32_t threads,
                              uint64_t chunk_bytes,
                              int nocache);
void ds4_ssd_io_destroy(ds4_ssd_io *io);
ds4_ssd_io_job *ds4_ssd_io_submit(ds4_ssd_io        *io,
                                  const ds4_ssd_io_span *spans,
                                  uint32_t           n_spans,
                                  uint32_t           layer,
                                  int32_t            expert,
                                  int                priority);
int ds4_ssd_io_wait(ds4_ssd_io_job *job);
int ds4_ssd_io_status(const ds4_ssd_io_job *job);
int ds4_ssd_io_promote(ds4_ssd_io_job *job);
int ds4_ssd_io_cancel(ds4_ssd_io_job *job);
void ds4_ssd_io_release(ds4_ssd_io_job *job);
void ds4_ssd_io_get_stats(ds4_ssd_io *io, ds4_ssd_io_stats *out);
void ds4_ssd_io_get_pending(ds4_ssd_io *io,
                            uint32_t *live_jobs,
                            uint32_t *queued_chunks,
                            uint32_t *inflight_chunks);
uint32_t ds4_ssd_io_job_layer(const ds4_ssd_io_job *job);
int32_t ds4_ssd_io_job_expert(const ds4_ssd_io_job *job);

#endif
