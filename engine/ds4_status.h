#ifndef DS4_STATUS_H
#define DS4_STATUS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    DS4_STATUS_KIND_SINGLE,
    DS4_STATUS_KIND_COORDINATOR,
    DS4_STATUS_KIND_WORKER,
    DS4_STATUS_KIND_STAGE,
    DS4_STATUS_KIND_TP_LEADER,
    DS4_STATUS_KIND_TP_WORKER,
    DS4_STATUS_KIND_TP_RANK,
    DS4_STATUS_KIND_HELPER_LEADER,
    DS4_STATUS_KIND_HELPER,
    DS4_STATUS_KIND_COUNT
} ds4_status_kind;

typedef enum {
    DS4_STATUS_LOADING,
    DS4_STATUS_ROUTING,
    DS4_STATUS_CONNECTING,
    DS4_STATUS_AUTHENTICATING,
    DS4_STATUS_AWAITING_RANKS,
    DS4_STATUS_BINDING,
    DS4_STATUS_DIALING,
    DS4_STATUS_LINKED,
    DS4_STATUS_BOUND,
    DS4_STATUS_LISTENING,
    DS4_STATUS_SEATED,
    DS4_STATUS_SERVING,
    DS4_STATUS_SERVING_ALONE,
    DS4_STATUS_LEADER_FINISHED,
    DS4_STATUS_STOPPING,
    DS4_STATUS_EXITED,
    DS4_STATUS_FAILED,
    DS4_STATUS_COUNT
} ds4_status_state;

typedef struct {
    uint64_t work;
    uint64_t prefill_rows;
    uint64_t decode_tokens;
} ds4_status_counts;

typedef struct {
    char *out;
    size_t cap;
    size_t used;
} ds4_json;

void ds4_json_init(ds4_json *j, char *out, size_t cap, const char *type, const char *shape);
void ds4_json_uint(ds4_json *j, const char *key, unsigned long long v);
void ds4_json_double(ds4_json *j, const char *key, double v);
void ds4_json_triple(ds4_json *j, const char *key, unsigned long long a, unsigned long long b, double c);
void ds4_json_text(ds4_json *j, const char *key, const char *v);
void ds4_json_send(ds4_json *j);

void ds4_status_open(ds4_status_kind kind);
void ds4_status_attach(int fd, ds4_status_kind kind);
void ds4_status_close(void);
void ds4_status_hold_serving(bool hold);
bool ds4_status_move(ds4_status_state to);
bool ds4_status_peer(const char *name, ds4_status_state to);
void ds4_status_progress(uint64_t work, uint64_t prefill_rows, uint64_t decode_tokens);
bool ds4_status_failed(const char *code, const char *said);
bool ds4_status_refused(const char *code, double needs_gib, double allows_gib);
bool ds4_status_attached(void);
void ds4_status_coordinator(const char *addr);
void ds4_status_pipeline_link(bool rdma, unsigned cables);
void ds4_status_decode_leader(void);
void ds4_status_poll(void);
void ds4_status_event(const char *json);
ds4_status_kind ds4_status_kind_of(void);
ds4_status_state ds4_status_current(void);
const char *ds4_status_kind_name(ds4_status_kind kind);
const char *ds4_status_state_name(ds4_status_state state);

#endif
