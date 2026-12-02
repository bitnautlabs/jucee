#ifndef DS4_REQUEST_STATS_H
#define DS4_REQUEST_STATS_H

#include <stdbool.h>
#include <stddef.h>

typedef struct {
    const char *kind;
    char id[96];
    double started_at;
    struct { long long raw, cached, evaluated; } prompt;
    double ttft_s;
    struct { long long tokens; double seconds; double tps; } prefill;
    struct { long long tokens; double seconds; double tps; double step_ms; } decode;
    struct { const char *kind; long long steps, proposed, accepted, cycles; } drafts;
    struct { const char *scope; long long tokens; double seconds; double tps; } spec_prefill;
    double disk_rows_wait_s;
    struct { long long count; double seconds; } gate_waits;
    struct { const char *result; long long tokens; } checkpoint;
    struct { long long rows, count; const char *path; } batch;
    struct { long long layers; double ms_per_chunk; long long leader_layers; double leader_ms; } helper;
    const char *finish;
} ds4_request_stats;

void ds4_request_stats_begin(ds4_request_stats *st, const char *kind, const char *id);
void ds4_request_stats_send(const ds4_request_stats *st, const char *phase);
void ds4_request_stats_json(const ds4_request_stats *st, char *out, size_t cap);

#endif
