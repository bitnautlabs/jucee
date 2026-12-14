#ifndef SUP_UTIL_H

#define SUP_UTIL_H

#include "shared.h"

extern pthread_mutex_t g_log_mu;
extern volatile int g_log_fd;
extern volatile long g_log_utc_offset;
extern long g_run_offset;

void buf_reserve(buf *b, size_t extra);
void buf_puts(buf *b, const char *s);
void buf_append(buf *b, const char *s, size_t n);
void buf_printf(buf *b, const char *fmt, ...);
void buf_putc_write(buf *b, char c);
void json_escape(buf *b, const char *s);
void buf_free(buf *b);
void buf_clear(buf *b);
bool tmp_path_for(const char *path, char *tmp, size_t cap);
bool write_file_atomic_mode(const char *path, const char *text, size_t len, mode_t mode);
bool write_file_atomic(const char *path, const char *text, size_t len);
void close_extra_fds_except(int keep);
void close_extra_fds(void);
FILE *spawn_reader(char *const *argv, pid_t *pid_out);
void reader_close(FILE *p, pid_t pid);
bool log_rotated_path(char *out, size_t cap);
void log_line(const char *fmt, ...);
const char *home_dir(void);
void path_join(char *out, size_t cap, const char *a, const char *b);
void state_dir(char *out, size_t cap);
void state_updates_dir(char *out, size_t cap);
void state_file(const char *dir, const char *name, char *out, size_t cap);
void state_dir_ensure(void);
bool role_is_slice(const char *role);
bool placement_can_slice(const placement *pl);
bool placement_can_stream_slice(const placement *pl);
double now_sec(void);
int json_bool(const char *body, const char *key);
const char *json_next_true(const char *from, const char *key);
void json_field(const char *body, const char *key, char *out, size_t cap);
void json_top_field(const char *body, const char *key, char *out, size_t cap);
int json_top_bool(const char *body, const char *key);
unsigned jv_uint(const jv *o, const char *key);
double jv_real(const jv *o, const char *key);
void jv_text(const jv *o, const char *key, char *out, size_t cap);
bool file_value_escapes(const char *path);
void buf_put_travelling_settings(buf *b, const reg_entry *e);
bool path_under(const char *file, const char *dir);
int name_cmp(const void *a, const void *b);
bool log_offset_value(const char *query, long *out);
bool log_gen_value(const char *query, char *out, size_t cap);
void log_file_open(log_file *lf, const char *path);
void log_file_close(log_file *lf);
void log_keep_whole_lines(buf *text, size_t window);
bool http_get_within(const char *host, int port, const char *path,
                            char *out, size_t cap, int answer_ms);
bool http_get_direct(const char *host, int port, unsigned ifindex, const char *path,
                            char *out, size_t cap, int answer_ms);
bool http_get_body(const char *host, int port, const char *path,
                          char *out, size_t cap);
const char *base_name(const char *path);
void removed_path(char *out, size_t cap);
int str_ptr_cmp(const void *a, const void *b);
int entry_ptr_cmp(const void *a, const void *b);
bool json_object_whole(const char *s);
long long human_bytes(const char *text);
long long open_file_bytes(pid_t pid, long long *cache_out);
bool file_sha256(const char *path, char *out, size_t cap);
int free_port(int *held_fd);
const char *json_value_end(const char *p);
const char *json_top_value(const char *body, const char *key, const char **name_at);
char *json_top_raw(const char *body, const char *key);
char *json_without(const char *body, const char *key);
void respond_cookie(int fd, int status, const char *cookie, const char *json);
void port_file(char *out, size_t cap);
void port_holder(int port, char *out, size_t cap);
bool port_held_elsewhere(int port, char *holder, size_t cap);
bool port_free_here(int port, char *holder, size_t cap);
void *port_restart_main(void *arg);
bool local_addr_for(const char *host, int port, char *out, size_t cap);
bool file_lock_held(int fd);
bool state_serving(const char *state);
bool state_has_engine(const char *state);
bool json_top_has(const char *body, size_t blen, const char *key);
void query_value(const char *query, const char *key, char *out, size_t cap);
void query_decode(const char *in, char *out, size_t cap);
bool file_wanted(const char *want, const char *name);
void url_escape_name(buf *b, const char *s);
int json_strings(const char *body, const char *key, char out[][64], int max);
bool file_has_gguf(const char *path);
jv *json_object_with(const char *text, const char *key, const char *value, char **held);
bool bytes_of_hex(const char *h, uint8_t *out, size_t n);
void console_version(char *out, size_t cap);
bool read_file(const char *path, buf *out);
size_t send_all(int fd, const void *data, size_t len);
bool http_response_proven(const char *nonce, const char *headers, const char *separator, size_t body_len);
void respond_with(int fd, int status, const char *ctype, const void *body, size_t len,
                         const char *extra);
void respond(int fd, int status, const char *ctype, const void *body, size_t len);
void respond_json(int fd, int status, buf *b);
void respond_json_proven(int fd, int status, buf *b);
void respond_error(int fd, int status, const char *type, const char *message);
void respond_held(int fd, const char *message);
void free_request_body(char **p);
const char *bench_self_ip(void);

#endif
