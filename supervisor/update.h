#ifndef SUP_UPDATE_H

#define SUP_UPDATE_H

#include "shared.h"

extern char g_app_version[64];
extern char g_app_token[65];
extern __thread char t_fetch_build_sig[256];

time_t update_hold_until(void);
void update_hold_load(void);
void read_app_version(void);
void app_token_write(void);
bool json_download_override(const char *body);
void pull_staged_follow_disk(void);
void *autoupdate_loop(void *arg);
long long download_bytes_written(pid_t pid, long long *cache_out);
bool download_is_paused(pid_t pid);
void *download_queue_worker(void *unused);
void adopt_running_download(void);
int start_download(const char *id, bool override, char *why, size_t why_cap);
int start_download_body(const char *id, const char *req_body, char *why, size_t why_cap);
unsigned long long models_disk_free_here(bool *synthetic);
unsigned long long models_disk_floor_here(bool synthetic);
int models_switch_update(const char *id, const char *target_id, bool remove_old,
                         buf *out, char *why, size_t why_cap);
int replaced_file_delete_local(const char *filename, long long *freed_out,
                               char *why, size_t why_cap);
int replaced_file_delete_peer(const char *filename, const char *skip_id,
                              long long *freed_out, char *why, size_t why_cap);
void replaced_file_cleanup_peers(const char *filename);
void replaced_file_cleanup_peers_for(const char *filename, const char *for_id);
bool split_target_can_split(const char *id, unsigned long long *whole_need_out);
bool split_slice_incomplete(const char *path);
bool split_handoff_payload(buf *b);
int split_handoff_pause(bool pause, char *why, size_t why_cap);
bool split_handoff_cancel(void);
int split_partial_remove(const char *name, char *why, size_t why_cap);
int split_topup_range(const char *host, int port, const char *file, const char *identity,
                      int out_fd, unsigned long long off, unsigned long long want_end,
                      unsigned long long *covered_end, long long *have, char *err, size_t err_cap);
void serve_split_spans(int fd, const char *body);
void serve_split_fetch(int fd, const char *body);
void serve_split_finish(int fd, const char *body);
void split_topup_authorize(const char *file, const char *identity, int ttl_sec);
void serve_split_topup(int fd, const char *body);
int slices_delete_identity(const char *model, const char *layers, const char *identity, char *why, size_t why_cap);
void cancel_download(void);
void stop_transfer(void);
bool pull_route(const char *host, int port, const char *body,
                       const peer_route *skip, peer_route *out);
void *pull_worker(void *arg);
int start_app_pull(const char *host, int port, const char *build, char *why, size_t why_cap);
int update_hold_put(const char *body, time_t *until, char *why, size_t why_cap);
int update_hold_clear(char *why, size_t why_cap);
enum { COMPANION_TICKET_SIZE = 17, COMPANION_WAIT_SECONDS = 7200 };
int pull_companion(const char *body, const char *expected_model, const char *expected_attachment, const char *source_identity,
                   char ticket[COMPANION_TICKET_SIZE], struct stat *confirmed, char *why, size_t why_cap);
int companion_transfer_status(const char *ticket, struct stat *confirmed, char *why, size_t why_cap);
bool cancel_active_pull(const char *ticket, bool only_owned);
int pull_preflight_disk(const char *dest, const char *file, const char *body, bool slice,
                        char *why, size_t why_cap);
int start_pull(const char *host, int port, const char *file, const char *id,
                      const char *settings, bool slice, char *why, size_t why_cap);
int slices_delete(const char *model, const char *layers, char *why, size_t why_cap);
void app_archive_path(char *path, size_t cap);
void serve_app_bundle(int cfd);
void *release_loop(void *arg);
void *notice_loop(void *arg);
void payload_notice_fields(buf *b);
int release_check_now(char *why, size_t cap);
int release_stage(char *why, size_t cap);

#endif
