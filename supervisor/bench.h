#ifndef SUP_BENCH_H

#define SUP_BENCH_H

#include "shared.h"

void bench_data_dir(char *out, size_t cap);
void bench_results_dir(char *out, size_t cap);
int bench_sets_read(bench_set *out, int max);
int bench_sets_known(bench_set *out, int max);
bool bench_corpus_here(void);
int bench_http_ex(const char *method, const char *host, int port, const char *path,
                         const char *body, buf *out, int timeout_s, bool tracked,
                         bool (*stalled)(void *), void *stalled_ud);
bool bench_id_ok(const char *id);
void bench_record_builds(const char *record, buf *out);
void bench_record_link(const char *record, char *out, size_t cap);
void bench_route(int fd, const char *method, const char *path, const char *query,
                        const char *body);

#endif
