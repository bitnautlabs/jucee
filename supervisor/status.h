#ifndef SUP_STATUS_H

#define SUP_STATUS_H

#include "shared.h"

extern pthread_mutex_t g_inventory_mu;
extern engine_status g_engine_status[1 + EXTRA_RANK_MAX];
extern pthread_mutex_t g_engine_status_mu;
extern pthread_mutex_t g_sync_mu;
extern sup_g_answers g_answers;
extern sup_g_sends g_sends;

double engine_last_heard(void);
void instance_json(buf *b);
void payload_node(buf *b);
void payload_interfaces_cached(buf *b);
int engine_status_attach(int slot);
void engine_status_frames(int fd, void (*note)(void *, const char *), void *ctx);
void engine_status_json(buf *b, int slot);
void engine_status_mark_stopped(int slot);
bool engine_status_leader_finished(int slot);
bool engine_status_says(const char *state);
void gguf_json(buf *b, const gguf_header *g);
void registry_auto_register(void);
int default_context_for_gguf(const gguf_header *g);
void registry_default_drafts(void);
void payload_models(buf *b);
void payload_scan(buf *b);
void payload_catalog(buf *b);
void payload_logs(buf *b, bool all, long asked_from, const char *asked_gen);
bool sync_key_local(const char *key);
void rev_now(char *out, size_t cap);
void registry_sync_text(buf *b);
void registry_sync_section(buf *b, const char *id);
void registry_digest(char *out, size_t cap);
void conflicts_drop(const char *id);
void tombstone_put(const char *id, const char *rev);
void tombstone_put_file(const char *id, const char *rev, const char *file);
void tombstone_drop_file(const char *file);
void registry_stamped(const char *id);
int registry_merge(const char *text, const char *node, const char *name, bool ask);
int registry_keep(const char *id, const char *node);
void registry_here_json(buf *b);
void sliced_here_json(buf *b);
void here_digest(char *out, size_t cap);
bool peers_hold_model_whole(const char *id);
bool here_header(const char *id, gguf_header *g, uint64_t *file_bytes);
void registry_pull(peer *p);
void payload_peers(buf *b);
int answers_in_flight(void);
int sends_in_flight(void);
void known_runs_json(buf *b);
void known_runs_load(void);
void known_run_ready(void);
bool known_run_find(const char *asked, known_run *out);
int v1_rows(v1_row *rows, int cap);

#endif
