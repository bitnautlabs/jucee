#ifndef SUP_CONSOLE_H

#define SUP_CONSOLE_H

#include "shared.h"

extern sup_g_account g_account;
extern sup_g_release g_release;

void payload_supervisor(buf *b);
void payload_partials(buf *b);
void payload_peer_links(buf *b);
void payload_download(buf *b);
void payload_pull(buf *b);
void payload_state_fallback(buf *b);
void relay_or_own_page(int cfd, const char *method, const char *path,
                              int no_model_status);
void payload_slices(buf *b);
void payload_release_fields(buf *b);
void serve_static(int fd, const char *rel);
void payload_bench_sets(buf *b);
void payload_bench_results(buf *b, bool all, int limit);

#endif
