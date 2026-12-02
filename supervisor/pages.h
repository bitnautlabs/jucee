#ifndef SUP_PAGES_H

#define SUP_PAGES_H

#include "shared.h"

void disk_table_note(const engine_line *ev);
void payload_engine_directories(buf *b, const char *query);
void payload_engine_space(buf *b, const char *query);
long long read_part_total(const char *sidecar);
long long disk_free_bytes(const char *path);
int fetch_to_file(const char *host, int port, unsigned ifindex, const char *url_path,
                         const char *dest, long long from, const char *sidecar,
                         long long *have, long long *total, volatile bool *cancel);

#endif
