#ifndef DS4_DISTRIBUTED_H
#define DS4_DISTRIBUTED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ds4.h"

typedef ds4_distributed_options ds4_dist_options;
typedef struct ds4_dist_session ds4_dist_session;

typedef struct {
    const char *prompt;
    const char *system;
    const char *dump_logits_path;
    const char *dump_logprobs_path;
    int dump_logprobs_top_k;
    int n_predict;
    int ctx_size;
    float temperature;
    float top_p;
    float min_p;
    uint64_t seed;
    ds4_think_mode think_mode;
} ds4_dist_generation_options;

typedef enum {
    DS4_DIST_CLI_ERROR = -1,
    DS4_DIST_CLI_NOT_MATCHED = 0,
    DS4_DIST_CLI_MATCHED = 1,
} ds4_dist_cli_parse_result;

bool ds4_dist_enabled(const ds4_dist_options *opt);

void ds4_dist_profile_add(const char *group, const char *phase, double ms);
void ds4_dist_profile_tick(const char *group);

int ds4_net_subnet_interfaces(uint32_t dst_be, unsigned *out, int cap);
#ifdef __APPLE__
bool ds4_net_resolved_interface_once(uint32_t dst_be, unsigned *ifindex);
#endif
ds4_dist_options *ds4_dist_options_create(void);
void ds4_dist_options_free(ds4_dist_options *opt);
void ds4_dist_usage(FILE *fp);
ds4_dist_cli_parse_result ds4_dist_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_dist_options *opt,
        char *err,
        size_t errlen);

int ds4_dist_prepare_engine_options(
        const ds4_dist_options *opt,
        ds4_engine_options *engine,
        char *err,
        size_t errlen);

int ds4_dist_session_create(
        ds4_dist_session **out,
        ds4_engine *engine,
        const ds4_dist_options *opt,
        ds4_session *owner,
        int ctx_size,
        char *err,
        size_t errlen);
void ds4_dist_session_free(ds4_dist_session *d);

int ds4_dist_session_route_ready(ds4_dist_session *d, char *err, size_t errlen);
void ds4_dist_session_restore_route(const ds4_dist_session *d, ds4_restore_route_snapshot *out);

int ds4_dist_session_sync(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        const ds4_tokens *prompt,
        float *logits,
        int *reused_rows,
        char *err,
        size_t errlen);

int ds4_dist_session_eval(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        int token,
        float *logits,
        char *err,
        size_t errlen);

#define DS4_DIST_SESSIONS_TURNS (-2)
int ds4_dist_sessions_eval(
        ds4_dist_session *const *d,
        ds4_session *const *owners,
        const int *tokens,
        float *const *logits,
        int count,
        char *err,
        size_t errlen);

bool ds4_dist_session_dflash_supported(const ds4_dist_session *d, const ds4_session *owner);
int ds4_dist_session_verify(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        const int *toks,
        uint32_t n,
        uint32_t *keep,
        float *logits,
        char *err,
        size_t errlen);
bool ds4_dist_session_mtp_supported(const ds4_dist_session *d, const ds4_session *owner);
int ds4_dist_session_eval_drafting(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        int token,
        float *logits,
        int *drafts,
        uint32_t *n_drafts,
        char *err,
        size_t errlen);
int ds4_dist_session_recv_drafts(ds4_dist_session *d, int *drafts, uint32_t *n_drafts,
                                 char *err, size_t errlen);
int ds4_dist_session_verify_mtp(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        const int *toks,
        uint32_t n,
        uint32_t *keep,
        float *logits,
        int *drafts,
        uint32_t *n_drafts,
        int *replacement,
        char *err,
        size_t errlen);
int ds4_dist_session_save_payload(
        ds4_dist_session *d,
        ds4_session *owner,
        FILE *fp,
        char *err,
        size_t errlen);
typedef struct ds4_dist_save_parts ds4_dist_save_parts;
ds4_dist_save_parts *ds4_dist_session_save_begin(ds4_dist_session *d, ds4_session *owner,
                                                 char *err, size_t errlen);
int ds4_dist_session_save_finish(ds4_dist_session *d, ds4_dist_save_parts *parts, FILE *fp,
                                 uint64_t max_bytes, uint64_t *at_least, char *err, size_t errlen);
void ds4_dist_save_parts_free(ds4_dist_save_parts *parts);
uint64_t ds4_dist_save_parts_token_hash(const ds4_dist_save_parts *parts);
void ds4_dist_session_set_keep_frontiers(ds4_dist_session *d, uint32_t step, uint32_t after);
uint32_t ds4_dist_session_prefill_span(ds4_dist_session *d, ds4_session *owner);
bool ds4_dist_session_keeps_at(const ds4_dist_session *d, uint32_t tokens);
int ds4_dist_session_save_payload_within(
        ds4_dist_session *d,
        ds4_session *owner,
        FILE *fp,
        uint64_t max_bytes,
        uint64_t *at_least,
        char *err,
        size_t errlen);
int ds4_dist_session_load_payload(
        ds4_dist_session *d,
        ds4_session *owner,
        FILE *fp,
        uint64_t payload_bytes,
        char *err,
        size_t errlen);

int ds4_dist_run(ds4_engine *engine, const ds4_dist_options *opt, const ds4_dist_generation_options *gen);

typedef struct {
    uint32_t token_start;
    uint32_t token_count;
    uint32_t data_width;
    uint32_t layout;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t width;
    uint32_t height;
    uint32_t content_width;
    uint32_t content_height;
    uint8_t fingerprint[32];
} ds4_tp_vision_wire;

static inline ds4_tp_vision_wire ds4_tp_vision_wire_encode(const ds4_vision_span *span, uint32_t data_width) {
    const ds4_vision_embedding *e = &span->embedding;
    ds4_tp_vision_wire w = { span->token_start, e->token_count, data_width, e->layout, e->grid_width,
                             e->grid_height, e->width, e->height, e->content_width, e->content_height, {0} };
    memcpy(w.fingerprint, e->fingerprint, sizeof(w.fingerprint));
    return w;
}

static inline bool ds4_vision_grid_fits(uint32_t count, uint32_t width, uint32_t height) {
    return width <= count && height <= count;
}

static inline bool ds4_tp_vision_wire_decode(ds4_vision_span *span, const ds4_tp_vision_wire *w, uint32_t data_width,
                                             uint64_t *previous_end, uint64_t ctx) {
    const uint64_t end = (uint64_t)w->token_start + w->token_count;
    if (w->token_count == 0 || w->data_width != data_width || w->width == 0 || w->token_start < *previous_end ||
        end > ctx || !ds4_vision_grid_fits(w->token_count, w->grid_width, w->grid_height))
        return false;
    *previous_end = end;
    span->token_start = w->token_start;
    span->embedding = (ds4_vision_embedding){ NULL, w->token_count, w->layout, w->grid_width, w->grid_height,
                                              w->width, w->height, w->content_width, w->content_height, {0} };
    memcpy(span->embedding.fingerprint, w->fingerprint, sizeof(span->embedding.fingerprint));
    return true;
}

#define DS4_HELPER_CHAIN_MAX 7u

typedef struct ds4_helper ds4_helper;
typedef struct ds4_helper_chain ds4_helper_chain;
typedef struct {
    const char *host;
    int port;
    uint32_t layer_start;
    uint32_t first;
    ds4_tp_transport transport;
    const char *rdma_device;
    int rdma_gid_index;
    bool rdma_gid_index_set;
    int ctx_size;
} ds4_helper_options;

int ds4_helper_connect(ds4_helper **out, ds4_engine *e, const ds4_helper_options *opt, char *err, size_t errlen);
int ds4_helper_advance(ds4_helper *h, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                       char *err, size_t errlen);
void ds4_helper_free(ds4_helper *h);
bool ds4_helper_health_check(ds4_helper *h);
int ds4_helper_chain_connect(ds4_helper_chain **out, ds4_engine *e, const ds4_helper_options *opts, uint32_t count,
                             char *err, size_t errlen);
int ds4_helper_chain_advance(ds4_helper_chain *c, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                             char *err, size_t errlen);
void ds4_helper_chain_free(ds4_helper_chain *c);
bool ds4_helper_chain_health_check(ds4_helper_chain *c);
int ds4_helper_serve(ds4_engine *e, const ds4_helper_options *opt, int ctx_size, char *err, size_t errlen);
void ds4_helper_serve_connection(ds4_engine *e, ds4_session *hs, int fd, const ds4_helper_options *opt);

#ifdef DS4_TEST_HOOKS
int ds4_dist_test_frontend_replay(
    ds4_session *(*create)(ds4_engine *, int, ds4_vision_span *, size_t, void *),
    void *ud, char *err, size_t errlen);
#endif

#endif
