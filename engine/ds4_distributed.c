#include "ds4_link_auth.h"
#include "ds4_distributed.h"
#include "ds4_gpu.h"
#include "ds4_peer_socket.h"
#include "ds4_internal.h"
#include "ds4_status.h"
#include "ds4_dflash_proof.h"

#include <arpa/inet.h>
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <ifaddrs.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <netdb.h>
#include <net/if.h>
#ifdef __APPLE__
#include <net/route.h>
#include <net/if_dl.h>
#endif
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define DS4_DIST_MAX_MODEL_NAME 127u
#define DS4_DIST_WORK_F_INPUT_HC 0x00000001u
#define DS4_DIST_WORK_F_OUTPUT_LOGITS 0x00000002u
#define DS4_DIST_WORK_F_RESET_SESSION 0x00000004u
#define DS4_DIST_WORK_F_ACK_ONLY 0x00000008u
#define DS4_DIST_WORK_F_CAPTURES 0x00000010u
#define DS4_DIST_WORK_F_VERIFY 0x00000020u
#define DS4_DIST_WORK_F_DRAFT 0x00000040u
#define DS4_DIST_WORK_F_KEEP_SHARD 0x00000080u
#define DS4_DIST_WORK_F_SAMPLED 0x00000100u
#define DS4_DIST_WORK_F_HIDDEN_BULK 0x00000200u
#define DS4_DIST_WORK_F_IMAGES 0x00000400u
#define DS4_DIST_WORK_F_VALID_MASK \
    (DS4_DIST_WORK_F_INPUT_HC | DS4_DIST_WORK_F_OUTPUT_LOGITS | \
     DS4_DIST_WORK_F_RESET_SESSION | DS4_DIST_WORK_F_ACK_ONLY | \
     DS4_DIST_WORK_F_CAPTURES | DS4_DIST_WORK_F_VERIFY | DS4_DIST_WORK_F_DRAFT | \
     DS4_DIST_WORK_F_KEEP_SHARD | DS4_DIST_WORK_F_SAMPLED | DS4_DIST_WORK_F_HIDDEN_BULK | \
     DS4_DIST_WORK_F_IMAGES)
#define DS4_DIST_IMAGE_WORDS 5u

#define DS4_DIST_BULK_N_LAYER 48u
#define DS4_DIST_BULK_N_EMBD 2560u
#define DS4_DIST_BULK_CONNECT_SEC 20u
#define DS4_DIST_BULK_MIN_BYTES (16u * 1024u)
#define DS4_DIST_BULK_LEGACY_MIN_BYTES (8u * 1024u * 1024u)

static bool dist_pipe_rdma_opt_on(void) {
    const char *v = getenv("DS4_DIST_PIPE_RDMA_OPT");
    return !(v && v[0] && strcmp(v, "0") == 0);
}

static uint32_t dist_bulk_min_bytes(void) {
    const char *v = getenv("DS4_DIST_BULK_MIN_BYTES");
    if (v && v[0] >= '0' && v[0] <= '9') {
        char *end = NULL;
        const unsigned long n = strtoul(v, &end, 10);
        if (end && *end == '\0' && n <= (128ul << 20)) return (uint32_t)n;
    }
    return dist_pipe_rdma_opt_on() ? DS4_DIST_BULK_MIN_BYTES : DS4_DIST_BULK_LEGACY_MIN_BYTES;
}

static pthread_mutex_t g_dist_bulk_mu = PTHREAD_MUTEX_INITIALIZER;

static ds4_dist_bulk *dist_bulk_ref(ds4_dist_bulk *bulk) {
    if (!bulk) return NULL;
    pthread_mutex_lock(&g_dist_bulk_mu);
    bulk->refs++;
    pthread_mutex_unlock(&g_dist_bulk_mu);
    return bulk;
}

void dist_bulk_unref(ds4_dist_bulk *bulk) {
    if (!bulk) return;
    pthread_mutex_lock(&g_dist_bulk_mu);
    const bool last = --bulk->refs == 0;
    pthread_mutex_unlock(&g_dist_bulk_mu);
    if (!last) return;
    ds4_tp_free(bulk->tp);
    pthread_mutex_destroy(&bulk->mu);
    free(bulk->slab);
    free(bulk->wire);
    free(bulk);
}

static uint32_t dist_verdict_word(uint32_t keep, int replacement) {
    return (keep & 0xffu) | ((uint32_t)(replacement + 1) << 8);
}
static uint32_t dist_verdict_keep(uint32_t word) { return word & 0xffu; }
static int dist_verdict_replacement(uint32_t word) { return (int)(word >> 8) - 1; }
#define DS4_DIST_RESULT_ACK 0u
#define DS4_DIST_RESULT_HIDDEN_STATE 1u
#define DS4_DIST_RESULT_LOGITS 2u
#define DS4_DIST_RESULT_VERDICT 3u
#define DS4_DIST_RESULT_DRAFTS 4u
#define DS4_DIST_ACTIVATION_BITS_DEFAULT 32u
#define DS4_DIST_ROUTE_F_OUTPUT_LOGITS 0x00000001u
#define DS4_DIST_ROUTE_RETURN_UPSTREAM 1u
#define DS4_DIST_RECV_TRANSPORT_ERROR 1
#define DS4_DIST_RECV_REMOTE_ERROR 2
#define DS4_DIST_LOCAL_EVAL_ERROR 3
#define DS4_DIST_PREFILL_INTERRUPTED 4
#define DS4_DIST_SNAPSHOT_CHUNK_BYTES (8u * 1024u * 1024u)
#define DS4_DIST_LEGACY_SNAPSHOT_ID (UINT64_C(1) << 63)
#define DS4_DIST_MSG_SNAPSHOT_ORDERED_PROBE 17u

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t bytes;
} ds4_dist_frame_header;

typedef struct {
    uint32_t model_id;
    uint32_t quant_bits;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t has_output;
    uint32_t has_hidden;
    uint32_t ctx_size;
    uint32_t n_layers;
    uint32_t listen_port;
    uint32_t model_name_len;
    uint32_t token_set;
    uint8_t  nonce[DS4_LINK_NONCE];
    uint32_t kv_bits;
} ds4_dist_hello_fixed;

typedef struct {
    uint32_t token_set;
    uint8_t  nonce[DS4_LINK_NONCE];
} ds4_dist_hello_answer;

typedef struct {
    uint32_t model_id;
    uint32_t session_hi;
    uint32_t session_lo;
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t prefix_hash_hi;
    uint32_t prefix_hash_lo;
    uint32_t result_hash_hi;
    uint32_t result_hash_lo;
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t flags;
    uint32_t token_bytes;
    uint32_t input_hc_bytes;
    uint32_t input_hc_bits;
    uint32_t route_count;
    uint32_t route_index;
    uint32_t route_bytes;
} ds4_dist_work_fixed;

typedef struct {
    const ds4_vision_span *span;
    size_t count;
} ds4_dist_images;

typedef struct {
    uint32_t host_len;
    uint32_t port;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t flags;
} ds4_dist_route_fixed;

typedef struct {
    uint32_t kind;
    uint32_t host_len;
    uint32_t port;
} ds4_dist_route_return_fixed;

typedef struct {
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t result_hash_hi;
    uint32_t result_hash_lo;
    uint32_t status;
    uint32_t result_kind;
    uint32_t telemetry_count;
    uint32_t telemetry_bytes;
    uint32_t payload_bytes;
    uint32_t payload_bits;
} ds4_dist_result_fixed;

typedef struct {
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t route_index;
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t eval_usec;
    uint32_t downstream_wait_usec;
    uint32_t forward_send_usec;
    uint32_t input_bytes;
    uint32_t output_bytes;
} ds4_dist_telemetry_fixed;

typedef struct {
    uint32_t model_id;
    uint32_t session_hi;
    uint32_t session_lo;
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t token_hash_hi;
    uint32_t token_hash_lo;
    uint32_t token_count;
    uint32_t layer_start;
    uint32_t layer_end;
} ds4_dist_snapshot_req_fixed;

typedef struct {
    uint32_t model_id;
    uint32_t session_hi;
    uint32_t session_lo;
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t token_hash_hi;
    uint32_t token_hash_lo;
    uint32_t token_count;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t payload_hi;
    uint32_t payload_lo;
    uint32_t status;
    uint32_t token_bytes;
    uint32_t message_bytes;
} ds4_dist_snapshot_begin_fixed;

typedef struct {
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t chunk_bytes;
} ds4_dist_snapshot_chunk_fixed;

typedef struct {
    uint32_t request_hi;
    uint32_t request_lo;
    uint32_t status;
    uint32_t message_bytes;
} ds4_dist_snapshot_done_fixed;

typedef struct ds4_dist_worker_entry {
    int fd;
    uint64_t registration;
    uint8_t registration_nonce[DS4_LINK_NONCE];
    char peer_host[NI_MAXHOST];
    char hop_hosts[NI_MAXHOST];
    char peer_port[NI_MAXSERV];
    char model_name[DS4_DIST_MAX_MODEL_NAME + 1u];
    uint32_t model_id;
    uint32_t quant_bits;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t has_output;
    uint32_t has_hidden;
    uint32_t ctx_size;
    uint32_t n_layers;
    uint32_t listen_port;
    struct ds4_dist_worker_entry *next;
    ds4_dist_bulk *bulk;
} ds4_dist_worker_entry;

#define DIST_RATE_STAGES 16u

typedef struct {
    ds4_engine *engine;
    uint32_t model_id;
    uint32_t n_layers;
    uint32_t local_start;
    uint32_t local_end;
    uint32_t ctx_size;
    bool local_has_output;
    bool local_can_output_head;
    bool replay_check;
    bool debug;
    bool use_control_for_work;
    uint32_t prefill_chunk;
    uint32_t prefill_window;
    uint32_t activation_bits;
    uint64_t generation;
    pthread_mutex_t mu;
    pthread_cond_t route_changed;
    ds4_dist_worker_entry *workers;
    bool shutting_down;
    void (*overlap_fn)(void *ud);
    void *overlap_ud;
    bool spec_valid;
    uint32_t spec_pos;
    int spec_token;
    float *spec_hidden;
    uint32_t spec_hidden_cap;
    uint64_t spec_guessed, spec_kept, spec_tokens;
    uint32_t hop_count, hop_start[DIST_RATE_STAGES], hop_eval_usec[DIST_RATE_STAGES];
    double rate_local_ms, rate_remote_ms[DIST_RATE_STAGES], rate_rows;
    uint32_t rate_spans;
    uint32_t keep_step, keep_after;
    bool prefilling;
    ds4_tp_transport transport;
    const char *rdma_device;
    int rdma_gid_index;
    bool rdma_gid_index_set;
} ds4_dist_coordinator_state;

#ifdef DS4_TEST_HOOKS
static int (*dist_test_prefill_eval)(ds4_session *, const int *, uint32_t, uint32_t,
                                    float *, char *, size_t);
static void (*dist_test_before_frontier_wait)(ds4_session *);
static void (*dist_test_reconnect_wait)(ds4_dist_coordinator_state *);
static uint32_t dist_test_capture_ring;
static int (*dist_test_commit_captures)(ds4_session *, uint32_t, uint32_t, const float *);
static int (*dist_test_save_local_shard)(ds4_session *, FILE *, uint32_t, uint32_t, char *, size_t);
#endif

typedef struct {
    ds4_dist_coordinator_state *state;
    int fd;
    char peer_host[NI_MAXHOST];
    char peer_port[NI_MAXSERV];
} ds4_dist_client_ctx;

typedef struct {
    ds4_dist_coordinator_state *state;
    int listen_fd;
} ds4_dist_accept_ctx;

typedef struct ds4_dist_worker_session {
    uint64_t session_id;
    uint64_t last_request_id;
    uint64_t last_legacy_load_id;
    uint64_t token_hash;
    bool token_hash_valid;
    ds4_session *session;
    struct { FILE *fp; uint64_t bytes, hash; uint32_t tokens; } kept[2];
    struct ds4_dist_worker_session *next;
} ds4_dist_worker_session;

typedef struct {
    ds4_engine *engine;
    uint32_t model_id;
    uint32_t layer_start;
    uint32_t layer_end;
    bool has_output;
    int ctx_size;
    int listen_fd;
    pthread_mutex_t mu;
    uint8_t registration_nonce[DS4_LINK_NONCE];
    bool registered;
    ds4_dist_worker_session *sessions;
    uint32_t session_count;
    uint64_t session_bytes;
    ds4_tp_transport transport;
    const char *rdma_device;
    int rdma_gid_index;
    bool rdma_gid_index_set;
#ifdef DS4_TEST_HOOKS
    bool test_timeline_only;
    bool test_prefetch;
#endif
} ds4_dist_worker_state;

typedef struct ds4_dist_worker_upstream ds4_dist_worker_upstream;

typedef struct {
    bool set, draft;
    uint64_t session_id, prefix_hash;
    uint32_t pos0, n_tokens;
    int *tokens;
    uint32_t capture_values;
    float *captures;
} ds4_dist_pending_verify;

static void dist_pending_verify_free(ds4_dist_pending_verify *v) {
    free(v->tokens);
    free(v->captures);
    v->tokens = NULL;
    v->captures = NULL;
}

typedef struct ds4_dist_pending_request {
    uint64_t request_id;
    double downstream_t0;
    ds4_dist_telemetry_fixed telemetry;
    ds4_dist_pending_verify verify;
    struct ds4_dist_pending_request *next;
} ds4_dist_pending_request;

typedef struct ds4_dist_worker_forwarder {
    ds4_dist_worker_upstream *upstream;
    char host[NI_MAXHOST];
    uint32_t port;
    int fd;
    pthread_t tid;
    bool thread_started;
    pthread_mutex_t send_mu;
    pthread_mutex_t queue_mu;
    pthread_cond_t queue_not_full;
    ds4_dist_pending_request *pending_head;
    ds4_dist_pending_request *pending_tail;
    uint32_t pending_count;
    uint32_t pending_depth;
    bool closing;
    struct ds4_dist_worker_forwarder *next;
    ds4_dist_bulk *bulk;
} ds4_dist_worker_forwarder;

struct ds4_dist_worker_upstream {
    ds4_dist_worker_state *state;
    int fd;
    pthread_mutex_t write_mu;
    pthread_mutex_t forward_mu;
    ds4_dist_worker_forwarder *forwarders;
    ds4_dist_bulk *bulk;
    uint8_t restore_nonce[DS4_LINK_NONCE];
    bool ordered_restore;
};

typedef struct ds4_dist_worker_job {
    void *payload;
    uint32_t bytes;
    struct ds4_dist_worker_job *next;
} ds4_dist_worker_job;

typedef struct {
    ds4_dist_worker_state *state;
    ds4_dist_worker_upstream *upstream;
    pthread_mutex_t mu;
    pthread_cond_t not_empty;
    pthread_cond_t not_full;
    ds4_dist_worker_job *head;
    ds4_dist_worker_job *tail;
    uint32_t queued;
    uint32_t depth;
    bool closed;
    bool canceled;
    int rc;
} ds4_dist_worker_job_queue;

typedef struct {
    ds4_dist_worker_state *state;
    int fd;
    char peer_host[NI_MAXHOST];
    char peer_port[NI_MAXSERV];
} ds4_dist_data_client_ctx;

typedef struct {
    char host[NI_MAXHOST];
    uint32_t port;
    uint32_t kind;
} ds4_dist_route_return;

typedef struct {
    char host[NI_MAXHOST];
    uint32_t port;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t flags;
    int fd;
    uint64_t registration;
    uint8_t registration_nonce[DS4_LINK_NONCE];
    ds4_dist_bulk *bulk;
} ds4_dist_route_entry;

typedef struct {
    ds4_dist_route_entry *entry;
    uint32_t count;
    void *blob;
    uint32_t blob_bytes;
} ds4_dist_route_plan;

typedef struct {
    uint32_t ctx;
    uint32_t prefill_cap;
    uint32_t raw_cap;
    uint32_t raw_window;
    uint32_t comp_cap;
    uint32_t token_count;
    uint32_t n_layers;
    uint32_t head_dim;
    uint32_t indexer_head_dim;
    uint32_t vocab;
    uint32_t raw_live;
    uint32_t packed;
} ds4_dist_kv_layout;

typedef struct {
    FILE *fp;
    uint64_t bytes;
    uint32_t layer_start;
    uint32_t layer_end;
    uint64_t tensor_offset;
    uint64_t tensor_bytes;
} ds4_dist_kv_shard_file;

typedef struct ds4_dist_route {
    ds4_engine *engine;
    int refs;
    int listen_fd;
    pthread_t accept_tid;
    bool accept_started;
    ds4_dist_accept_ctx accept_ctx;
    ds4_dist_coordinator_state state;
    uint64_t request_id;
    uint64_t snapshot_request_id;
    ds4_dist_session *turn;
    struct ds4_dist_route *next;
} ds4_dist_route;

struct ds4_dist_session {
    ds4_dist_route *route;
    int drafts_fd;
    uint64_t drafts_request_id;
    bool drafts_follow;
    ds4_dist_route_plan plan;
    bool plan_ready;
    bool plan_produces_checkpoint;
    uint64_t plan_generation;
    uint64_t session_id;
    uint64_t timeline;
    uint32_t keep_step, keep_after;
};

static pthread_mutex_t g_dist_routes_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_dist_route *g_dist_routes;

static void dist_session_turn(ds4_dist_session *d) {
    if (!d || d->route->turn == d) return;
    d->route->state.spec_valid = false;
    d->route->state.keep_step = d->keep_step;
    d->route->state.keep_after = d->keep_after;
    d->route->turn = d;
}

static ds4_dist_session *dist_session_with_plan(ds4_session *owner, const ds4_dist_route_plan *plan) {
    ds4_dist_session *d = owner->distributed;
    return d && &d->plan == plan ? d : NULL;
}

static void dist_session_abandon_checkpoint(ds4_dist_session *d, ds4_session *owner) {
    d->plan_ready = false;
    d->plan_generation = 0;
    d->plan_produces_checkpoint = false;
    d->drafts_follow = false;
    if (d->route->turn == d) d->route->state.spec_valid = false;
    ds4_session_invalidate(owner);
}

static void dist_prefill_begin_chunk(ds4_dist_session *d, uint32_t pos, bool *mutated) {
    if (!*mutated && d && d->route->turn == d) d->route->state.spec_valid = false;
    *mutated = true;
    if (d && pos == 0) {
        d->timeline++;
        d->plan_produces_checkpoint = false;
    }
}

static void dist_prefill_publish(ds4_dist_session *d) {
    if (d) d->plan_produces_checkpoint = true;
}

typedef struct {
    int id;
    float logit;
    float logprob;
} ds4_dist_logprob;

typedef struct {
    ds4_dist_coordinator_state *state;
    int fd;
    ds4_session *progress_session;
    uint64_t first_request_id;
    uint64_t *expected_hashes;
    uint32_t count;
    uint32_t total_tokens;
    uint32_t chunk_cap;
    uint32_t progress_base;
    uint32_t progress_total;
    uint32_t progress_completed;
    bool started;
    bool progress_done;
    uint64_t hc_values;
    bool allow_hidden;
    bool need_final_output;
    uint32_t final_kind;
    void *final_payload;
    uint32_t final_payload_bytes;
    int rc;
    char err[256];
    pthread_mutex_t progress_mu;
    pthread_cond_t progress_cv;
} ds4_dist_prefill_result_reader;

typedef struct {
    uint32_t pos;
    uint32_t n_tokens;
    uint32_t hidden_bytes;
    uint64_t request_id;
    uint64_t prefix_hash;
    uint64_t result_hash;
    bool reset_session;
    bool ack_only;
    float *hidden;
} ds4_dist_prefill_send_slot;

typedef struct {
    ds4_dist_coordinator_state *state;
    const ds4_dist_route_plan *plan;
    const ds4_tokens *prompt;
    ds4_dist_images images;
    uint64_t session_id;
    int fd;
    ds4_dist_prefill_send_slot *slots;
    uint32_t slot_count;
    uint32_t head;
    uint32_t tail;
    uint32_t queued;
    bool producer_done;
    bool stop;
    int rc;
    double send_sec;
    uint64_t send_bytes;
    char err[256];
    pthread_mutex_t mu;
    pthread_cond_t can_enqueue;
    pthread_cond_t can_dequeue;
} ds4_dist_prefill_sender;

static uint32_t dist_prefill_send_depth(uint32_t chunk_count) {
    uint32_t depth = 2;
    const char *env = getenv("DS4_DIST_PREFILL_SEND_DEPTH");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' && v >= 1 && v <= 8) {
            depth = (uint32_t)v;
        }
    }
    if (chunk_count != 0 && depth > chunk_count) depth = chunk_count;
    return depth ? depth : 1;
}

static int dist_send_work_frame(
        int fd,
        ds4_dist_bulk *bulk,
        const ds4_dist_work_fixed *work,
        const int *tokens,
        const float *input_hc,
        const void *route_blob,
        ds4_dist_images images);
static int dist_send_snapshot_file_chunks(
        int fd,
        uint64_t request_id,
        FILE *fp,
        uint64_t bytes);
static int dist_send_snapshot_done(int fd, uint64_t request_id, uint32_t status, const char *msg);

static int dist_worker_handle_work(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes);
static int dist_worker_handle_snapshot_save(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes);
static int dist_worker_handle_snapshot_load(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes);
static void dist_worker_upstream_init(
        ds4_dist_worker_upstream *upstream,
        ds4_dist_worker_state *state,
        int fd);
static void dist_worker_upstream_destroy(ds4_dist_worker_upstream *upstream);
static int dist_worker_upstream_send_work_error(
        ds4_dist_worker_upstream *upstream,
        uint64_t request_id,
        const char *msg);
static bool dist_token_in_vocabulary(ds4_engine *engine, uint32_t token) {
    return token <= (uint32_t)INT_MAX &&
           (token < (uint32_t)ds4_engine_vocab_size(engine) ||
            ds4_engine_vision_typed_token(engine, (int)token));
}
static int dist_coordinator_prefill_prompt(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        ds4_dist_route_plan *plan,
        const ds4_tokens *prompt,
        uint64_t session_id,
        uint64_t *request_id,
        float *logits,
        char *err,
        size_t errlen);
static bool dist_prefill_cancelled(ds4_session *session, char *err, size_t errlen);
static bool dist_route_registrations_live_locked(const ds4_dist_coordinator_state *state,
                                                 const ds4_dist_route_plan *plan);
static int dist_validate_options(const ds4_dist_options *opt, char *err, size_t errlen);

static bool dist_keep_frontier_at(uint32_t step, uint32_t after, uint32_t span_end) {
    return step && span_end > after && span_end % step == 0u;
}

static bool dist_keep_frontier(const ds4_dist_coordinator_state *state, uint32_t span_end) {
    return dist_keep_frontier_at(state->keep_step, state->keep_after, span_end);
}

static uint32_t dist_resolved_layer_end(const ds4_dist_options *opt, uint32_t n_layers) {
    if (opt->layers.has_output) return n_layers - 1u;
    return opt->layers.end;
}

static const char *dist_role_name(ds4_distributed_role role) {
    switch (role) {
    case DS4_DISTRIBUTED_NONE:        return "none";
    case DS4_DISTRIBUTED_COORDINATOR: return "coordinator";
    case DS4_DISTRIBUTED_WORKER:      return "worker";
    }
    return "unknown";
}

static void dist_sleep_reconnect(void) {
    sleep(1);
}

double dist_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

#define DS4_DIST_SNAPSHOT_CATCH_UP_SEC 300.0
#define DS4_DIST_RECONNECT_WAIT_SEC 5

static int dist_payload_write_bytes(FILE *fp, const void *ptr, uint64_t bytes, char *err, size_t errlen) {
    const uint8_t *p = ptr;
    while (bytes != 0) {
        const size_t n = bytes > (uint64_t)SIZE_MAX ? SIZE_MAX : (size_t)bytes;
        if (fwrite(p, 1, n, fp) != n) {
            if (errlen) snprintf(err, errlen, "failed to write distributed payload");
            return 1;
        }
        p += n;
        bytes -= n;
    }
    return 0;
}

static int dist_payload_read_bytes(FILE *fp, void *ptr, uint64_t bytes, uint64_t *remaining, char *err, size_t errlen) {
    if (remaining && *remaining < bytes) {
        if (errlen) snprintf(err, errlen, "truncated distributed payload");
        return 1;
    }
    uint8_t *p = ptr;
    uint64_t original = bytes;
    while (bytes != 0) {
        const size_t n = bytes > (uint64_t)SIZE_MAX ? SIZE_MAX : (size_t)bytes;
        if (fread(p, 1, n, fp) != n) {
            if (errlen) snprintf(err, errlen, "failed to read distributed payload");
            return 1;
        }
        p += n;
        bytes -= n;
    }
    if (remaining) *remaining -= original;
    return 0;
}

static int dist_payload_write_u32(FILE *fp, uint32_t v, char *err, size_t errlen) {
    uint8_t b[4] = {
        (uint8_t)v,
        (uint8_t)(v >> 8),
        (uint8_t)(v >> 16),
        (uint8_t)(v >> 24),
    };
    return dist_payload_write_bytes(fp, b, sizeof(b), err, errlen);
}

static int dist_payload_read_u32(FILE *fp, uint32_t *v, uint64_t *remaining, char *err, size_t errlen) {
    uint8_t b[4];
    if (dist_payload_read_bytes(fp, b, sizeof(b), remaining, err, errlen) != 0) return 1;
    *v = (uint32_t)b[0] |
         ((uint32_t)b[1] << 8) |
         ((uint32_t)b[2] << 16) |
         ((uint32_t)b[3] << 24);
    return 0;
}

static int dist_payload_copy_bytes(
        FILE *src,
        FILE *dst,
        uint64_t bytes,
        uint64_t *remaining,
        char *err,
        size_t errlen) {
    if (remaining && *remaining < bytes) {
        if (errlen) snprintf(err, errlen, "truncated distributed payload");
        return 1;
    }
    uint8_t *buf = malloc(DS4_DIST_SNAPSHOT_CHUNK_BYTES);
    if (!buf) {
        if (errlen) snprintf(err, errlen, "out of memory copying distributed payload");
        return 1;
    }
    int rc = 0;
    uint64_t left = bytes;
    while (left != 0) {
        const size_t n = left > DS4_DIST_SNAPSHOT_CHUNK_BYTES ?
            DS4_DIST_SNAPSHOT_CHUNK_BYTES : (size_t)left;
        if (fread(buf, 1, n, src) != n) {
            if (errlen) snprintf(err, errlen, "failed to read distributed payload");
            rc = 1;
            break;
        }
        if (fwrite(buf, 1, n, dst) != n) {
            if (errlen) snprintf(err, errlen, "failed to write distributed payload");
            rc = 1;
            break;
        }
        left -= n;
    }
    free(buf);
    if (rc == 0 && remaining) *remaining -= bytes;
    return rc;
}

static int dist_copy_file_range(
        FILE *src,
        uint64_t offset,
        uint64_t bytes,
        FILE *dst,
        char *err,
        size_t errlen) {
    if (offset > (uint64_t)LLONG_MAX || fseeko(src, (off_t)offset, SEEK_SET) != 0) {
        if (errlen) snprintf(err, errlen, "failed to seek distributed KV shard");
        return 1;
    }
    return dist_payload_copy_bytes(src, dst, bytes, NULL, err, errlen);
}

static int dist_rewind_file(FILE *fp, const char *what, char *err, size_t errlen) {
    if (fflush(fp) != 0 || fseeko(fp, 0, SEEK_SET) != 0) {
        if (errlen) snprintf(err, errlen, "failed to rewind %s", what);
        return 1;
    }
    return 0;
}

static int dist_measure_file(FILE *fp, uint64_t *bytes, const char *what, char *err, size_t errlen) {
    if (!bytes) return 1;
    if (fflush(fp) != 0) {
        if (errlen) snprintf(err, errlen, "failed to flush %s", what);
        return 1;
    }
    off_t pos = ftello(fp);
    if (pos < 0) {
        if (errlen) snprintf(err, errlen, "failed to measure %s", what);
        return 1;
    }
    *bytes = (uint64_t)pos;
    return 0;
}

static FILE *dist_tmpfile_or_err(const char *what, char *err, size_t errlen) {
    FILE *fp = ds4_restore_diag_owned_launch() ? ds4_restore_diag_stage_open() : tmpfile();
    if (!fp && errlen) snprintf(err, errlen, "failed to create %s temp file: %s",
                                what, strerror(errno));
    return fp;
}

static bool dist_u64_add(uint64_t *acc, uint64_t add) {
    if (!acc || *acc > UINT64_MAX - add) return false;
    *acc += add;
    return true;
}

static bool dist_u64_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return false;
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static int dist_socket_buffer_bytes(void) {
    int mb = 128;
    const char *env = getenv("DS4_DIST_SOCKET_BUFFER_MB");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' && v >= 0 && v <= 512) {
            mb = (int)v;
        }
    }
    return mb > 0 ? mb * 1024 * 1024 : 0;
}

static uint32_t dist_worker_prefetch_depth(void) {
    uint32_t depth = 2;
    const char *env = getenv("DS4_DIST_WORKER_PREFETCH_DEPTH");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' && v >= 1 && v <= 8) {
            depth = (uint32_t)v;
        }
    }
    return depth;
}

static uint32_t dist_worker_forward_window(void) {
    uint32_t depth = 4;
    const char *env = getenv("DS4_DIST_WORKER_FORWARD_WINDOW");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' && v >= 1 && v <= 64) {
            depth = (uint32_t)v;
        }
    }
    return depth;
}

static bool dist_decode_profile_enabled(void) {
    return getenv("DS4_DIST_DECODE_PROFILE") != NULL;
}

#define DIST_PROFILE_SUMMARY_EVERY 64u
#define DIST_PROFILE_GROUP_MAX 4
#define DIST_PROFILE_PHASE_MAX 10

typedef struct {
    char name[16];
    uint32_t n;
    double sum;
    double min;
    double max;
} dist_profile_stat;

typedef struct {
    char name[16];
    uint32_t tokens;
    dist_profile_stat phase[DIST_PROFILE_PHASE_MAX];
} dist_profile_group;

static dist_profile_group dist_profile_groups[DIST_PROFILE_GROUP_MAX] = {
    { "coordinator", 0, { { 0 }, } },
    { "worker", 0, { { 0 }, } },
    { "genloop", 0, { { 0 }, } },
};

static dist_profile_group *dist_profile_group_find(const char *group) {
    for (uint32_t i = 0; i < DIST_PROFILE_GROUP_MAX; i++) {
        dist_profile_group *g = &dist_profile_groups[i];
        if (g->name[0] && strcmp(g->name, group) == 0) return g;
    }
    return NULL;
}

static dist_profile_stat *dist_profile_phase_find(dist_profile_group *g,
                                                  const char *phase) {
    for (uint32_t i = 0; i < DIST_PROFILE_PHASE_MAX; i++) {
        dist_profile_stat *st = &g->phase[i];
        if (st->name[0] && strcmp(st->name, phase) == 0) return st;
        if (!st->name[0]) {
            snprintf(st->name, sizeof(st->name), "%s", phase);
            return st;
        }
    }
    return NULL;
}

void ds4_dist_profile_add(const char *group, const char *phase, double ms) {
    if (!dist_decode_profile_enabled() || ms < 0.0) return;
    dist_profile_group *g = dist_profile_group_find(group);
    dist_profile_stat *st = g ? dist_profile_phase_find(g, phase) : NULL;
    if (!st) return;
    if (st->n == 0) {
        st->min = ms;
        st->max = ms;
    }
    st->n++;
    st->sum += ms;
    if (ms < st->min) st->min = ms;
    if (ms > st->max) st->max = ms;
}

void ds4_dist_profile_tick(const char *group) {
    if (!dist_decode_profile_enabled()) return;
    dist_profile_group *g = dist_profile_group_find(group);
    if (!g) return;
    if (++g->tokens % DIST_PROFILE_SUMMARY_EVERY != 0) return;
    fprintf(stderr, "ds4: dist decode profile: %s summary n=%u", group,
            DIST_PROFILE_SUMMARY_EVERY);
    for (uint32_t i = 0; i < DIST_PROFILE_PHASE_MAX; i++) {
        const dist_profile_stat *st = &g->phase[i];
        if (st->n == 0) continue;
        fprintf(stderr, " %s=%.3f/%.3f/%.3fms", st->name,
                st->sum / (double)st->n, st->min, st->max);
    }
    fputc('\n', stderr);
    fflush(stderr);
    memset(g->phase, 0, sizeof(g->phase));
}

static bool dist_parse_positive_u32(
        const char *s,
        const char *name,
        uint32_t *out,
        char *err,
        size_t errlen) {
    if (!s || !out) {
        if (errlen) snprintf(err, errlen, "%s requires a positive integer", name);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || s[0] == '\0' || *end != '\0' || v == 0 || v > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "invalid value for %s: %s", name, s);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static uint32_t dist_activation_bits_or_default(uint32_t bits) {
    return bits ? bits : DS4_DIST_ACTIVATION_BITS_DEFAULT;
}

static bool dist_activation_bits_valid(uint32_t bits) {
    bits = dist_activation_bits_or_default(bits);
    return bits == 32u || bits == 16u || bits == 8u;
}

static bool dist_activation_wire_bytes(uint32_t bits, uint64_t values, uint32_t *out) {
    bits = dist_activation_bits_or_default(bits);
    if (!dist_activation_bits_valid(bits) || (bits % 8u) != 0) return false;
    const uint64_t bytes = values * (uint64_t)(bits / 8u);
    if (bytes > UINT32_MAX) return false;
    if (out) *out = (uint32_t)bytes;
    return true;
}

static bool dist_activation_values_from_wire_bytes(uint32_t bits, uint32_t bytes, uint64_t *out) {
    bits = dist_activation_bits_or_default(bits);
    if (!dist_activation_bits_valid(bits) || (bits % 8u) != 0) return false;
    const uint32_t bytes_per_value = bits / 8u;
    if (bytes_per_value == 0 || (bytes % bytes_per_value) != 0) return false;
    if (out) *out = bytes / bytes_per_value;
    return true;
}

static bool dist_activation_wire_bytes_from_f32_bytes(uint32_t bits, uint32_t f32_bytes, uint32_t *out) {
    if ((f32_bytes % (uint32_t)sizeof(float)) != 0) return false;
    return dist_activation_wire_bytes(bits, f32_bytes / (uint32_t)sizeof(float), out);
}

static uint16_t dist_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant++;
        return (uint16_t)(sign | half_mant);
    }

    if (exp >= 31) {
        if (((bits >> 23) & 0xffu) == 0xffu && mant != 0) {
            return (uint16_t)(sign | 0x7e00u);
        }
        return (uint16_t)(sign | 0x7c00u);
    }

    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    const uint32_t round = mant & 0x1fffu;
    if (round > 0x1000u || (round == 0x1000u && (half & 1u))) half++;
    return (uint16_t)half;
}

static float dist_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1fu);
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((uint32_t)(exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 127 - 15) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint8_t dist_f32_to_f8_e4m3(float f) {
    const uint8_t sign = signbit(f) ? 0x80u : 0u;
    float a = fabsf(f);
    if (a == 0.0f) return sign;
    if (!isfinite(a) || a >= 240.0f) return (uint8_t)(sign | 0x77u);

    if (a < 0.001953125f) {
        int mant = (int)floorf(a * 512.0f + 0.5f);
        if (mant <= 0) return sign;
        if (mant > 7) mant = 7;
        return (uint8_t)(sign | (uint8_t)mant);
    }

    int exp2 = 0;
    (void)frexpf(a, &exp2);
    int exp = exp2 - 1 + 7;
    if (exp <= 0) {
        int mant = (int)floorf(a * 512.0f + 0.5f);
        if (mant <= 0) return sign;
        if (mant > 7) mant = 7;
        return (uint8_t)(sign | (uint8_t)mant);
    }

    float base = ldexpf(1.0f, exp2 - 1);
    int mant = (int)floorf(((a / base) - 1.0f) * 8.0f + 0.5f);
    if (mant >= 8) {
        mant = 0;
        exp++;
    }
    if (exp >= 15) return (uint8_t)(sign | 0x77u);
    return (uint8_t)(sign | (uint8_t)(exp << 3) | (uint8_t)mant);
}

static float dist_f8_e4m3_to_f32(uint8_t h) {
    const float sign = (h & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (h >> 3) & 0x0fu;
    const uint32_t mant = h & 0x07u;
    if (exp == 0) {
        return sign * (float)mant * 0.001953125f;
    }
    if (exp >= 15u) {
        return sign * 240.0f;
    }
    return sign * ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
}

static int dist_write_activation_payload(
        int fd,
        const float *src,
        uint64_t values,
        uint32_t bits) {
    bits = dist_activation_bits_or_default(bits);
    if (!dist_activation_bits_valid(bits)) return -1;
    if (values == 0) return 0;
    if (!src) return -1;
    if (bits == 32u) {
        uint32_t bytes = 0;
        if (!dist_activation_wire_bytes(bits, values, &bytes)) return -1;
        return dist_write_full(fd, src, bytes);
    }

    const uint64_t max_values = 1024u * 1024u;
    uint64_t cap = values < max_values ? values : max_values;
    void *buf = malloc((size_t)cap * (size_t)(bits / 8u));
    if (!buf) return -1;
    uint64_t done = 0;
    int rc = 0;
    while (done < values) {
        uint64_t n = values - done;
        if (n > cap) n = cap;
        if (bits == 16u) {
            uint16_t *dst = buf;
            for (uint64_t i = 0; i < n; i++) dst[i] = dist_f32_to_f16(src[done + i]);
        } else {
            uint8_t *dst = buf;
            for (uint64_t i = 0; i < n; i++) dst[i] = dist_f32_to_f8_e4m3(src[done + i]);
        }
        if (dist_write_full(fd, buf, (size_t)n * (size_t)(bits / 8u)) != 0) {
            rc = -1;
            break;
        }
        done += n;
    }
    free(buf);
    return rc;
}

static int dist_decode_activation_payload(
        const void *wire,
        uint32_t bits,
        uint32_t wire_bytes,
        float **out,
        uint32_t *out_f32_bytes,
        bool *out_uses_wire,
        char *err,
        size_t errlen) {
    if (out) *out = NULL;
    if (out_f32_bytes) *out_f32_bytes = 0;
    if (out_uses_wire) *out_uses_wire = false;
    bits = dist_activation_bits_or_default(bits);
    if (!dist_activation_bits_valid(bits)) {
        if (errlen) snprintf(err, errlen, "invalid distributed activation width: %u bits", bits);
        return 1;
    }
    if (wire_bytes != 0 && !wire) {
        if (errlen) snprintf(err, errlen, "missing distributed activation payload");
        return 1;
    }

    uint64_t values = 0;
    if (!dist_activation_values_from_wire_bytes(bits, wire_bytes, &values)) {
        if (errlen) snprintf(err, errlen, "invalid distributed activation payload size");
        return 1;
    }
    const uint64_t f32_bytes64 = values * sizeof(float);
    if (f32_bytes64 > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "distributed activation payload is too large");
        return 1;
    }
    const uint32_t f32_bytes = (uint32_t)f32_bytes64;
    if (bits == 32u) {
        if (out) *out = (float *)(void *)wire;
        if (out_f32_bytes) *out_f32_bytes = f32_bytes;
        if (out_uses_wire) *out_uses_wire = true;
        return 0;
    }

    float *dst = f32_bytes ? malloc(f32_bytes) : NULL;
    if (f32_bytes && !dst) {
        if (errlen) snprintf(err, errlen, "out of memory decoding distributed activations");
        return 1;
    }
    if (bits == 16u) {
        const uint16_t *src = wire;
        for (uint64_t i = 0; i < values; i++) dst[i] = dist_f16_to_f32(src[i]);
    } else {
        const uint8_t *src = wire;
        for (uint64_t i = 0; i < values; i++) dst[i] = dist_f8_e4m3_to_f32(src[i]);
    }
    if (out) *out = dst;
    if (out_f32_bytes) *out_f32_bytes = f32_bytes;
    return 0;
}

static int dist_set_socket_low_latency(int fd) {
    int one = 1;
    int rc = 0;
    int buffer_bytes = dist_socket_buffer_bytes();
    int send_timeout_sec = 60;
    const char *timeout_env = getenv("DS4_DIST_SOCKET_TIMEOUT_SEC");
    if (timeout_env && timeout_env[0]) {
        char *end = NULL;
        long v = strtol(timeout_env, &end, 10);
        if (end != timeout_env && *end == '\0' && v > 0 && v <= 3600)
            send_timeout_sec = (int)v;
    }
    struct timeval send_tv = {
        .tv_sec = send_timeout_sec,
        .tv_usec = 0,
    };
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) rc = -1;
    if (ds4_peer_socket_watch(fd) != 0) rc = -1;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_tv, sizeof(send_tv)) != 0) rc = -1;
    const char *recv_timeout_env = getenv("DS4_DIST_SOCKET_RECV_TIMEOUT_SEC");
    if (recv_timeout_env && recv_timeout_env[0]) {
        char *end = NULL;
        long v = strtol(recv_timeout_env, &end, 10);
        if (end != recv_timeout_env && *end == '\0' && v > 0 && v <= 3600) {
            struct timeval recv_tv = {
                .tv_sec = (int)v,
                .tv_usec = 0,
            };
            if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO,
                           &recv_tv, sizeof(recv_tv)) != 0) rc = -1;
        }
    }
    if (buffer_bytes > 0 &&
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buffer_bytes, sizeof(buffer_bytes)) != 0) rc = -1;
    if (buffer_bytes > 0 &&
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buffer_bytes, sizeof(buffer_bytes)) != 0) rc = -1;
#ifdef SO_NOSIGPIPE
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) rc = -1;
#endif
    return rc;
}

#ifdef DS4_DIST_TRACE
#define DIST_DEBUG(...) do { \
    fprintf(stderr, "ds4: distributed debug: " __VA_ARGS__); \
    fputc('\n', stderr); \
} while (0)
#else
#define DIST_DEBUG(...) ((void)0)
#endif

int dist_write_full(int fd, const void *buf, size_t len) {
    const unsigned char *p = buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

int dist_read_full(int fd, void *buf, size_t len) {
    unsigned char *p = buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return 0;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 1;
}

static bool dist_connect_trace_enabled(void) {
    return getenv("DS4_DIST_CONNECT_TRACE") != NULL;
}

static void dist_sockaddr_string(const struct sockaddr *sa, socklen_t salen, char *buf, size_t buflen) {
    if (buflen) buf[0] = '\0';
    if (!sa || !buf || buflen == 0) return;
    char host[NI_MAXHOST];
    char service[NI_MAXSERV];
    if (getnameinfo(sa, salen,
                    host, sizeof(host),
                    service, sizeof(service),
                    NI_NUMERICHOST | NI_NUMERICSERV) == 0) {
        snprintf(buf, buflen, "%s:%s", host, service);
        return;
    }
    snprintf(buf, buflen, "unknown");
}

int dist_write_frame_header(int fd, uint32_t type, uint32_t bytes) {
    ds4_dist_frame_header h = {
        htonl(DS4_DIST_MAGIC),
        htonl(type),
        htonl(bytes)
    };
    return dist_write_full(fd, &h, sizeof(h));
}

int dist_read_frame_header(int fd, uint32_t *type, uint32_t *bytes, char *err, size_t errlen) {
    ds4_dist_frame_header h;
    int rc = dist_read_full(fd, &h, sizeof(h));
    if (rc < 0 && errlen) snprintf(err, errlen, "failed to read frame header: %s", strerror(errno));
    if (rc <= 0) return rc;

    uint32_t magic = ntohl(h.magic);
    if (magic != DS4_DIST_MAGIC) {
        if (errlen) snprintf(err, errlen, "bad frame magic 0x%08x", magic);
        return -1;
    }

    *type = ntohl(h.type);
    *bytes = ntohl(h.bytes);
    return 1;
}

static int dist_discard_bytes(int fd, uint32_t bytes) {
    unsigned char buf[4096];
    while (bytes > 0) {
        size_t n = bytes < sizeof(buf) ? bytes : sizeof(buf);
        int rc = dist_read_full(fd, buf, n);
        if (rc <= 0) return rc == 0 ? 0 : -1;
        bytes -= (uint32_t)n;
    }
    return 1;
}

int dist_send_error(int fd, const char *msg) {
    if (!msg) msg = "distributed protocol error";
    size_t len = strlen(msg);
    if (len > UINT32_MAX) len = UINT32_MAX;
    if (dist_write_frame_header(fd, DS4_DIST_MSG_ERROR, (uint32_t)len) != 0) return -1;
    return dist_write_full(fd, msg, len);
}

static void dist_peer_name(int fd, char *host, size_t hostlen, char *port, size_t portlen) {
    if (hostlen) host[0] = '\0';
    if (portlen) port[0] = '\0';

    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) == 0) {
        if (getnameinfo((struct sockaddr *)&ss, slen,
                        host, (socklen_t)hostlen,
                        port, (socklen_t)portlen,
                        NI_NUMERICHOST | NI_NUMERICSERV) == 0) {
            return;
        }
    }
    if (hostlen) snprintf(host, hostlen, "unknown");
    if (portlen) snprintf(port, portlen, "0");
}

static ds4_tp_identity dist_bulk_identity(void) {
    ds4_tp_identity id;
    memset(&id, 0, sizeof(id));
    id.gguf_bytes = 1;
    id.n_layer = DS4_DIST_BULK_N_LAYER;
    id.n_embd = DS4_DIST_BULK_N_EMBD;
    id.n_vocab = 16;
    id.ctx_size = 8192;
    id.gate_slot_step = 1;
    id.gates_per_token = 120;
    return id;
}

static void dist_bulk_log(uint32_t up_start, uint32_t up_end,
                          uint32_t down_start, uint32_t down_end,
                          bool rdma, uint32_t cables, const char *reason) {
    ds4_status_pipeline_link(rdma, cables);
    if (rdma)
        fprintf(stderr, "ds4: pipeline link from layers %u:%u to layers %u:%u: rdma, %u cable(s)\n",
                up_start, up_end, down_start, down_end, cables);
    else
        fprintf(stderr, "ds4: pipeline link from layers %u:%u to layers %u:%u: tcp (%s)\n",
                up_start, up_end, down_start, down_end, reason);
}

static const char *dist_bulk_reason(const ds4_tp *tp) {
    if (ds4_tp_shares_machine(tp)) return "both stages on this machine";
    if (!ds4_tp_peer_rdma_ok(tp)) return "the other stage has no RDMA device";
    return "no RDMA device here";
}

int dist_bulk_listen(int fd, char *host, size_t hostlen, int *listener, char *err, size_t errlen) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    *listener = -1;
    if (getsockname(fd, (struct sockaddr *)&ss, &len) != 0 ||
        getnameinfo((struct sockaddr *)&ss, len, host, (socklen_t)hostlen,
                    NULL, 0, NI_NUMERICHOST) != 0) {
        if (errlen) snprintf(err, errlen, "pipeline link cannot name its local address: %s",
                             strerror(errno));
        return -1;
    }
    if (ss.ss_family == AF_INET) ((struct sockaddr_in *)&ss)->sin_port = 0;
    else if (ss.ss_family == AF_INET6) ((struct sockaddr_in6 *)&ss)->sin6_port = 0;
    else {
        if (errlen) snprintf(err, errlen, "pipeline link has no IPv4 or IPv6 local address");
        return -1;
    }
    const int bound = socket(ss.ss_family, SOCK_STREAM, 0);
    if (bound < 0 || bind(bound, (struct sockaddr *)&ss, len) != 0 || listen(bound, 2) != 0 ||
        getsockname(bound, (struct sockaddr *)&ss, &len) != 0) {
        if (errlen) snprintf(err, errlen, "pipeline link cannot listen on a port of its own: %s",
                             strerror(errno));
        if (bound >= 0) close(bound);
        return -1;
    }
    const int port = ss.ss_family == AF_INET ? ntohs(((struct sockaddr_in *)&ss)->sin_port)
                                             : ntohs(((struct sockaddr_in6 *)&ss)->sin6_port);
    *listener = bound;
    return port;
}

ds4_dist_bulk *dist_bulk_create(ds4_tp_role role, const char *host, int port, int listener,
                                       ds4_tp_transport transport,
                                       const char *rdma_device, int gid_index, bool gid_set,
                                       char *err, size_t errlen) {
    ds4_tp_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.role = role;
    opt.transport = transport;
    opt.rdma_device = rdma_device;
    opt.rdma_gid_index = gid_index;
    opt.rdma_gid_index_set = gid_set;
    opt.said_as = "ds4: pipeline link";
    opt.timeout_sec = DS4_DIST_BULK_CONNECT_SEC;
    if (role == DS4_TP_LEADER) {
        opt.listen_host = host;
        opt.listen_port = port;
        opt.listen_ready = true;
        opt.listen_fd = listener;
        opt.leader_host = host;
        opt.leader_port = port;
    } else {
        opt.leader_host = host;
        opt.leader_port = port;
    }
    ds4_tp_identity id = dist_bulk_identity();
    ds4_tp *tp = NULL;
    if (!ds4_tp_create(&tp, &opt, &id, err, errlen)) return NULL;
    void *slab = calloc(1, ds4_tp_slab_bytes(DS4_DIST_BULK_N_LAYER, DS4_DIST_BULK_N_EMBD, 2u,
                                             role == DS4_TP_LEADER));
    if (!slab) {
        ds4_tp_free(tp);
        if (errlen) snprintf(err, errlen, "out of memory allocating the pipeline link slab");
        return NULL;
    }
    if (!ds4_tp_attach_slab(tp, slab, err, errlen)) {
        free(slab);
        ds4_tp_free(tp);
        return NULL;
    }
    ds4_dist_bulk *bulk = calloc(1, sizeof(*bulk));
    if (!bulk) {
        free(slab);
        ds4_tp_free(tp);
        if (errlen) snprintf(err, errlen, "out of memory creating the pipeline link");
        return NULL;
    }
    bulk->tp = tp;
    bulk->slab = slab;
    bulk->refs = 1;
    pthread_mutex_init(&bulk->mu, NULL);
    bulk->rdma = ds4_tp_is_rdma(tp);
    bulk->cables = ds4_tp_cables(tp);
    return bulk;
}

int dist_bulk_write_words(int fd, uint32_t type, const uint32_t *words, uint32_t n) {
    uint32_t wire[4];
    if (n > 4u) return -1;
    for (uint32_t i = 0; i < n; i++) wire[i] = htonl(words[i]);
    if (dist_write_frame_header(fd, type, n * (uint32_t)sizeof(wire[0])) != 0) return -1;
    return dist_write_full(fd, wire, (size_t)n * sizeof(wire[0]));
}

int dist_bulk_read_words(int fd, uint32_t want, uint32_t *words, uint32_t n, char *err, size_t errlen) {
    uint32_t type = 0, bytes = 0, wire[4];
    if (errlen) err[0] = '\0';
    if (n > 4u || dist_read_frame_header(fd, &type, &bytes, err, errlen) <= 0) {
        if (errlen && !err[0]) snprintf(err, errlen, "the pipeline link's peer closed the connection");
        return -1;
    }
    if (type != want || bytes != n * sizeof(wire[0])) {
        if (errlen) snprintf(err, errlen, "expected pipeline link frame %u, got frame %u of %u bytes",
                             want, type, bytes);
        return -1;
    }
    if (dist_read_full(fd, wire, bytes) <= 0) {
        if (errlen) snprintf(err, errlen, "the pipeline link's frame %u was cut short", want);
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) words[i] = ntohl(wire[i]);
    return 0;
}

int dist_bulk_settle(ds4_dist_bulk *bulk, uint32_t mine, uint32_t theirs, const char *why,
                            ds4_tp_transport transport,
                            uint32_t up_start, uint32_t up_end,
                            uint32_t down_start, uint32_t down_end,
                            ds4_dist_bulk **out, char *err, size_t errlen) {
    *out = NULL;
    if (bulk && mine == 1u && theirs == 1u) {
        dist_bulk_log(up_start, up_end, down_start, down_end, true, bulk->cables, NULL);
        *out = bulk;
        return 0;
    }
    char reason[320];
    snprintf(reason, sizeof(reason), "%s",
             !bulk ? (why && why[0] ? why : "the link did not come up")
                   : mine == 1u ? "the other stage's end did not come up"
                                : dist_bulk_reason(bulk->tp));
    dist_bulk_unref(bulk);
    if (mine == 2u || theirs == 2u || ds4_link_auth_error(reason)) {
        if (errlen) snprintf(err, errlen,
                             "the pipeline link from layers %u:%u to layers %u:%u failed cluster authentication (%s)",
                             up_start, up_end, down_start, down_end, reason);
        return -1;
    }
    if (transport == DS4_TP_TRANSPORT_RDMA) {
        if (errlen) snprintf(err, errlen,
                             "the pipeline link from layers %u:%u to layers %u:%u has no RDMA path (%s) "
                             "and --transport rdma forbids tcp",
                             up_start, up_end, down_start, down_end, reason);
        return -1;
    }
    dist_bulk_log(up_start, up_end, down_start, down_end, false, 0u, reason);
    return 0;
}

int dist_bulk_dial(int fd, ds4_tp_transport transport,
                          const char *rdma_device, int gid_index, bool gid_set,
                          uint32_t up_start, uint32_t up_end,
                          uint32_t down_start, uint32_t down_end,
                          ds4_dist_bulk **out, char *err, size_t errlen) {
    *out = NULL;
    if (transport == DS4_TP_TRANSPORT_TCP) {
        dist_bulk_log(up_start, up_end, down_start, down_end, false, 0u, "--transport tcp");
        return 0;
    }
    const uint32_t ask[2] = {up_start, up_end};
    uint32_t port = 0;
    if (dist_bulk_write_words(fd, DS4_DIST_MSG_BULK_ASK, ask, 2u) != 0) {
        if (errlen) snprintf(err, errlen, "failed to ask the next stage for a pipeline link: %s", strerror(errno));
        return -1;
    }
    if (dist_bulk_read_words(fd, DS4_DIST_MSG_BULK_OFFER, &port, 1u, err, errlen) != 0) return -1;
    if (port == 0u) {
        if (transport == DS4_TP_TRANSPORT_RDMA) {
            if (errlen) snprintf(err, errlen,
                                 "the stage at layers %u:%u offers no pipeline link and --transport rdma forbids tcp",
                                 down_start, down_end);
            return -1;
        }
        dist_bulk_log(up_start, up_end, down_start, down_end, false, 0u, "the other stage offers no link");
        return 0;
    }
    if (port > 65535u) {
        if (errlen) snprintf(err, errlen, "invalid pipeline link port %u", port);
        return -1;
    }
    char host[NI_MAXHOST], serv[NI_MAXSERV], why[256] = "";
    dist_peer_name(fd, host, sizeof(host), serv, sizeof(serv));
    ds4_dist_bulk *bulk = dist_bulk_create(DS4_TP_WORKER, host, (int)port, -1, transport,
                                           rdma_device, gid_index, gid_set, why, sizeof(why));
    const uint32_t mine = bulk && bulk->rdma ? 1u : (!bulk && ds4_link_auth_error(why)) ? 2u : 0u;
    uint32_t theirs = 0;
    if (dist_bulk_write_words(fd, DS4_DIST_MSG_BULK_STATE, &mine, 1u) != 0) {
        dist_bulk_unref(bulk);
        if (errlen) snprintf(err, errlen, "failed to tell the next stage the pipeline link's state: %s",
                             strerror(errno));
        return -1;
    }
    if (dist_bulk_read_words(fd, DS4_DIST_MSG_BULK_STATE, &theirs, 1u, err, errlen) != 0) {
        dist_bulk_unref(bulk);
        return -1;
    }
    return dist_bulk_settle(bulk, mine, theirs, why, transport, up_start, up_end, down_start, down_end,
                            out, err, errlen);
}

static int dist_bulk_send_hidden(ds4_dist_bulk *bulk, const float *src, uint64_t values, uint32_t bits,
                                 uint32_t wire_bytes) {
    const uint32_t before = ds4_tp_cables(bulk->tp);
    bits = dist_activation_bits_or_default(bits);
    int rc;
    if (bits == 32u) {
        rc = ds4_tp_big_gate_exchange_sizes(bulk->tp, 0u, ++bulk->seq, src, wire_bytes, NULL, 0) ? 0 : -1;
    } else {
        if (bulk->wire_cap < wire_bytes) {
            void *grown = realloc(bulk->wire, wire_bytes);
            if (!grown) return -1;
            bulk->wire = grown;
            bulk->wire_cap = wire_bytes;
        }
        void *buf = bulk->wire;
        if (bits == 16u) {
            uint16_t *dst = buf;
            for (uint64_t i = 0; i < values; i++) dst[i] = dist_f32_to_f16(src[i]);
        } else {
            uint8_t *dst = buf;
            for (uint64_t i = 0; i < values; i++) dst[i] = dist_f32_to_f8_e4m3(src[i]);
        }
        rc = ds4_tp_big_gate_exchange_sizes(bulk->tp, 0u, ++bulk->seq, buf, wire_bytes, NULL, 0) ? 0 : -1;
    }
    const uint32_t after = ds4_tp_cables(bulk->tp);
    if (rc == 0 && after != before) ds4_status_pipeline_link(ds4_tp_is_rdma(bulk->tp), after);
    return rc;
}

static bool dist_host_is_loopback(const char *host) {
    return strncmp(host, "127.", 4) == 0 || strcmp(host, "::1") == 0 || strncmp(host, "::ffff:127.", 11) == 0;
}

static bool dist_host_is_link_local(const char *host) {
    return host && (strncmp(host, "169.254.", 8) == 0 || strncmp(host, "::ffff:169.254.", 15) == 0 ||
                    strncasecmp(host, "fe80:", 5) == 0);
}

static void dist_append_host_unique(char *list, size_t cap, const char *host) {
    if (!list || !cap || !host || !host[0] || strchr(host, ',')) return;
    const size_t hlen = strlen(host);
    const char *p = list;
    while (*p) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == hlen && memcmp(p, host, hlen) == 0) return;
        if (!comma) break;
        p = comma + 1;
    }
    const size_t used = strlen(list);
    const size_t need = (used ? 1u : 0u) + hlen + 1u;
    if (used + need > cap) return;
    if (used) list[used] = ',';
    memcpy(list + used + (used ? 1u : 0u), host, hlen + 1u);
}

static void dist_collect_local_hop_hosts(char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = '\0';
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return;
    char addrs[32][INET_ADDRSTRLEN];
    unsigned long long rates[32];
    bool link_local[32];
    int count = 0;
    for (struct ifaddrs *ifa = ifs; ifa && count < 32; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (!(ifa->ifa_flags & IFF_UP) || (ifa->ifa_flags & (IFF_LOOPBACK | IFF_POINTOPOINT))) continue;
        if ((strncmp(ifa->ifa_name, "bridge", 6) == 0 && atoi(ifa->ifa_name + 6) >= 100) ||
            strncmp(ifa->ifa_name, "anpi", 4) == 0) continue;
        const struct sockaddr_in *sin = (const struct sockaddr_in *)ifa->ifa_addr;
        char ip[INET_ADDRSTRLEN];
        if (!inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof(ip))) continue;
        if (dist_host_is_loopback(ip)) continue;
        bool dup = false;
        for (int i = 0; i < count && !dup; i++) dup = strcmp(addrs[i], ip) == 0;
        if (dup) continue;
        unsigned long long rate = 0;
        for (struct ifaddrs *l = ifs; l; l = l->ifa_next) {
            if (l->ifa_addr && l->ifa_addr->sa_family == AF_LINK && l->ifa_data &&
                strcmp(l->ifa_name, ifa->ifa_name) == 0) {
                rate = ((const struct if_data *)l->ifa_data)->ifi_baudrate;
                break;
            }
        }
        const bool ll = dist_host_is_link_local(ip);
        int at = count++;
        while (at > 0 && ((ll && !link_local[at - 1]) ||
                          (ll == link_local[at - 1] && rates[at - 1] < rate))) {
            snprintf(addrs[at], sizeof(addrs[at]), "%s", addrs[at - 1]);
            rates[at] = rates[at - 1];
            link_local[at] = link_local[at - 1];
            at--;
        }
        snprintf(addrs[at], sizeof(addrs[at]), "%s", ip);
        rates[at] = rate;
        link_local[at] = ll;
    }
    freeifaddrs(ifs);
    for (int i = 0; i < count; i++) dist_append_host_unique(out, cap, addrs[i]);
}

static void dist_route_hop_host(ds4_dist_worker_entry *const *path, uint32_t i, char *host, size_t hostlen) {
    if (i > 0 && path[i]->hop_hosts[0]) {
        snprintf(host, hostlen, "%s", path[i]->hop_hosts);
        return;
    }
    snprintf(host, hostlen, "%s", path[i]->peer_host);
    if (i == 0 || !dist_host_is_loopback(path[i]->peer_host) || dist_host_is_loopback(path[i - 1u]->peer_host)) return;
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    char local[NI_MAXHOST], port[NI_MAXSERV];
    if (getsockname(path[i - 1u]->fd, (struct sockaddr *)&ss, &slen) == 0 &&
        getnameinfo((struct sockaddr *)&ss, slen, local, sizeof(local), port, sizeof(port),
                    NI_NUMERICHOST | NI_NUMERICSERV) == 0)
        snprintf(host, hostlen, "%s", local);
}

int dist_open_listener(const char *host, int port, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    const char *host_display = host ? host : "*";

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    hints.ai_flags = AI_PASSIVE;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, portbuf, &hints, &res);
    if (gai != 0) {
        if (errlen) snprintf(err, errlen, "getaddrinfo(%s:%s): %s", host_display, portbuf, gai_strerror(gai));
        return -1;
    }

    int listen_fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;

        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        dist_set_socket_low_latency(fd);

        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 &&
            listen(fd, 64) == 0) {
            listen_fd = fd;
            break;
        }

        close(fd);
    }

    freeaddrinfo(res);
    if (listen_fd < 0 && errlen) {
        snprintf(err, errlen, "unable to listen on %s:%d: %s", host_display, port, strerror(errno));
    }
    return listen_fd;
}

static int dist_listener_port(int fd) {
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    if (getsockname(fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
    char service[NI_MAXSERV];
    if (getnameinfo((struct sockaddr *)&ss, slen,
                    NULL, 0,
                    service, sizeof(service),
                    NI_NUMERICSERV) != 0) {
        return 0;
    }
    char *end = NULL;
    unsigned long v = strtoul(service, &end, 10);
    if (end == service || *end != '\0' || v > 65535ul) return 0;
    return (int)v;
}

#define DS4_DIST_DIAL_ADDRESS_MS 3000

static bool dist_connect_within(int fd, const struct sockaddr *addr, socklen_t len,
                                int timeout_ms) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
        return connect(fd, addr, len) == 0;
    bool ok = connect(fd, addr, len) == 0;
    if (!ok && errno == EINPROGRESS) {
        struct pollfd p = { .fd = fd, .events = POLLOUT };
        int rc;
        do rc = poll(&p, 1, timeout_ms); while (rc < 0 && errno == EINTR);
        if (rc == 1) {
            int soerr = 0;
            socklen_t slen = sizeof(soerr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) == 0 && soerr == 0)
                ok = true;
            else
                errno = soerr ? soerr : ECONNREFUSED;
        } else if (rc == 0) {
            errno = ETIMEDOUT;
        }
    }
    const int saved = errno;
    fcntl(fd, F_SETFL, flags);
    errno = saved;
    return ok;
}

bool dist_connect_errno_retryable(int e) {
    return e == ECONNREFUSED ||
           e == ECONNRESET ||
           e == EHOSTUNREACH ||
           e == ENETUNREACH ||
           e == ETIMEDOUT ||
           e == EADDRNOTAVAIL;
}

static int dist_bind_connect_source(int fd, int family, const char *host, int *bind_errno) {
    if (bind_errno) *bind_errno = 0;
    if (!host || !host[0]) return 0;

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = family;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, "0", &hints, &res);
    if (gai != 0) {
        if (bind_errno) *bind_errno = EINVAL;
        return -1;
    }

    int rc = -1;
    int saved_errno = EADDRNOTAVAIL;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            rc = 0;
            saved_errno = 0;
            break;
        }
        saved_errno = errno;
    }
    freeaddrinfo(res);

    if (bind_errno) *bind_errno = saved_errno;
    return rc;
}

#ifdef __APPLE__
bool ds4_net_resolved_interface_once(uint32_t dst_be, unsigned *ifindex) {
    const int s = socket(PF_ROUTE, SOCK_RAW, AF_INET);
    if (s < 0) return false;
    struct {
        struct rt_msghdr hdr;
        struct sockaddr_in dst;
    } m;
    memset(&m, 0, sizeof(m));
    m.hdr.rtm_msglen = sizeof(m);
    m.hdr.rtm_version = RTM_VERSION;
    m.hdr.rtm_type = RTM_GET;
    m.hdr.rtm_addrs = RTA_DST;
    m.hdr.rtm_pid = getpid();
    static int seq = 0;
    m.hdr.rtm_seq = __sync_add_and_fetch(&seq, 1);
    m.dst.sin_len = sizeof(m.dst);
    m.dst.sin_family = AF_INET;
    m.dst.sin_addr.s_addr = dst_be;
    struct timeval wait = {0, 200 * 1000};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
    bool found = false;
    if (write(s, &m, sizeof(m)) == (ssize_t)sizeof(m)) {
        char reply[2048];
        for (int i = 0; i < 64; i++) {
            const ssize_t n = read(s, reply, sizeof(reply));
            if (n < (ssize_t)sizeof(struct rt_msghdr)) break;
            const struct rt_msghdr *r = (const struct rt_msghdr *)reply;
            if (r->rtm_type != RTM_GET || r->rtm_pid != m.hdr.rtm_pid || r->rtm_seq != m.hdr.rtm_seq)
                continue;
            bool resolved = false;
            if ((r->rtm_addrs & RTA_DST) && (r->rtm_addrs & RTA_GATEWAY)) {
                const char *at = (const char *)(r + 1);
                const struct sockaddr *dst = (const struct sockaddr *)at;
                const size_t step = dst->sa_len ? (1 + (((size_t)dst->sa_len - 1) | 3)) : 4;
                const struct sockaddr_dl *gw = (const struct sockaddr_dl *)(at + step);
                resolved = (const char *)gw + sizeof(*gw) <= (const char *)r + n &&
                           gw->sdl_family == AF_LINK && gw->sdl_alen > 0;
            }
            if (resolved && r->rtm_errno == 0 && r->rtm_index != 0 &&
                (r->rtm_flags & RTF_HOST) && (r->rtm_flags & RTF_LLINFO)) {
                *ifindex = r->rtm_index;
                found = true;
            }
            break;
        }
    }
    close(s);
    return found;
}

static bool net_resolved_interface(uint32_t dst_be, unsigned *ifindex) {
    if (ds4_net_resolved_interface_once(dst_be, ifindex)) return true;
    const int sd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sd >= 0) {
        struct sockaddr_in to;
        memset(&to, 0, sizeof(to));
        to.sin_len = sizeof(to);
        to.sin_family = AF_INET;
        to.sin_port = htons(9);
        to.sin_addr.s_addr = dst_be;
        const char byte = 0;
        (void)sendto(sd, &byte, 1, 0, (const struct sockaddr *)&to, sizeof(to));
        close(sd);
    }
    for (int i = 0; i < 15; i++) {
        usleep(20 * 1000);
        if (ds4_net_resolved_interface_once(dst_be, ifindex)) return true;
    }
    return false;
}
#endif

static int ds4_net_subnet_interfaces_impl(uint32_t dst_be, unsigned *out, int cap, bool allow_probe) {
    struct ifaddrs *ifs = NULL;
    if (!out || cap <= 0 || getifaddrs(&ifs) != 0) return 0;
    unsigned long long rate[64];
    int n = 0;
    for (struct ifaddrs *ifa = ifs; ifa && n < cap && n < 64; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (!ifa->ifa_netmask || !(ifa->ifa_flags & IFF_UP) ||
            (ifa->ifa_flags & IFF_LOOPBACK)) continue;
        const uint32_t own = ((const struct sockaddr_in *)ifa->ifa_addr)->sin_addr.s_addr;
        const uint32_t mask = ((const struct sockaddr_in *)ifa->ifa_netmask)->sin_addr.s_addr;
        if (!mask || (own & mask) != (dst_be & mask)) continue;
        const unsigned idx = if_nametoindex(ifa->ifa_name);
        bool dup = idx == 0;
        for (int i = 0; i < n && !dup; i++) dup = out[i] == idx;
        if (dup) continue;
        unsigned long long r = 0;
        for (struct ifaddrs *l = ifs; l; l = l->ifa_next) {
            if (l->ifa_addr && l->ifa_addr->sa_family == AF_LINK && l->ifa_data &&
                strcmp(l->ifa_name, ifa->ifa_name) == 0) {
                r = ((const struct if_data *)l->ifa_data)->ifi_baudrate;
                break;
            }
        }
        int at = n++;
        while (at > 0 && rate[at - 1] < r) {
            out[at] = out[at - 1];
            rate[at] = rate[at - 1];
            at--;
        }
        out[at] = idx;
        rate[at] = r;
    }
    freeifaddrs(ifs);
#ifdef __APPLE__
    unsigned routed = 0;
    if (n > 1 && (allow_probe ? net_resolved_interface(dst_be, &routed)
                              : ds4_net_resolved_interface_once(dst_be, &routed))) {
        for (int i = 0; i < n; i++) {
            if (out[i] == routed) {
                out[0] = routed;
                return 1;
            }
        }
    }
#else
    (void)allow_probe;
#endif
    return n;
}

int ds4_net_subnet_interfaces(uint32_t dst_be, unsigned *out, int cap) {
    return ds4_net_subnet_interfaces_impl(dst_be, out, cap, true);
}

static int dist_bind_connect_interface(int fd, int family, const char *ifname, int *bind_errno) {
    (void)fd;
    if (bind_errno) *bind_errno = 0;
    if (!ifname || !ifname[0]) return 0;

    unsigned int ifindex = if_nametoindex(ifname);
    if (ifindex == 0) {
        if (bind_errno) *bind_errno = errno ? errno : ENODEV;
        return -1;
    }

    int rc = 0;
    if (family == AF_INET) {
#ifdef IP_BOUND_IF
        rc = setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &ifindex, sizeof(ifindex));
#else
        errno = ENOTSUP;
        rc = -1;
#endif
    } else if (family == AF_INET6) {
#ifdef IPV6_BOUND_IF
        rc = setsockopt(fd, IPPROTO_IPV6, IPV6_BOUND_IF, &ifindex, sizeof(ifindex));
#else
        errno = ENOTSUP;
        rc = -1;
#endif
    }

    if (rc != 0) {
        if (bind_errno) *bind_errno = errno ? errno : EIO;
        return -1;
    }
    return 0;
}

int dist_connect_endpoint_once(const char *host, int port, int *last_errno, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    if (last_errno) *last_errno = 0;
    const char *bind_host = getenv("DS4_DIST_CONNECT_BIND_HOST");
    if (bind_host && bind_host[0] == '\0') bind_host = NULL;
    const char *bind_if = getenv("DS4_DIST_CONNECT_BIND_IF");
    if (bind_if && bind_if[0] == '\0') bind_if = NULL;
    const bool trace = dist_connect_trace_enabled();

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, portbuf, &hints, &res);
    if (gai != 0) {
        if (errlen) snprintf(err, errlen, "getaddrinfo(%s:%s): %s", host, portbuf, gai_strerror(gai));
        if (last_errno) *last_errno = EINVAL;
        return -1;
    }

    int fd = -1;
    int saved_errno = 0;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        if (!bind_if && !bind_host && ai->ai_family == AF_INET) {
            unsigned idx[16];
            const int n_if = ds4_net_subnet_interfaces(
                    ((const struct sockaddr_in *)ai->ai_addr)->sin_addr.s_addr, idx, 16);
            bool refused = false;
            for (int k = 0; k < n_if && fd < 0; k++) {
                int bfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (bfd < 0) continue;
                dist_set_socket_low_latency(bfd);
#ifdef IP_BOUND_IF
                if (setsockopt(bfd, IPPROTO_IP, IP_BOUND_IF, &idx[k], sizeof(idx[k])) == 0 &&
                    dist_connect_within(bfd, ai->ai_addr, ai->ai_addrlen,
                                        DS4_DIST_DIAL_ADDRESS_MS)) {
                    fd = bfd;
                    break;
                }
#endif
                saved_errno = errno;
                close(bfd);
                if (saved_errno == ECONNREFUSED) {
                    refused = true;
                    break;
                }
            }
            if (fd >= 0) break;
            if (refused) continue;
        }
        char dst_desc[NI_MAXHOST + NI_MAXSERV + 8];
        if (trace) {
            dist_sockaddr_string(ai->ai_addr, ai->ai_addrlen, dst_desc, sizeof(dst_desc));
            fprintf(stderr, "ds4: distributed connect trace: candidate dst=%s family=%d bind=%s if=%s\n",
                    dst_desc, ai->ai_family, bind_host ? bind_host : "(none)",
                    bind_if ? bind_if : "(none)");
        }
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            saved_errno = errno;
            if (trace) {
                fprintf(stderr, "ds4: distributed connect trace: socket failed: %s\n",
                        strerror(saved_errno));
            }
            continue;
        }
        dist_set_socket_low_latency(fd);
        if (bind_if) {
            int bind_errno = 0;
            if (dist_bind_connect_interface(fd, ai->ai_family, bind_if, &bind_errno) != 0) {
                saved_errno = bind_errno ? bind_errno : ENODEV;
                if (trace) {
                    fprintf(stderr, "ds4: distributed connect trace: bind interface %s failed: %s\n",
                            bind_if, strerror(saved_errno));
                }
                close(fd);
                fd = -1;
                continue;
            }
            if (trace) {
                fprintf(stderr, "ds4: distributed connect trace: bound interface=%s\n", bind_if);
            }
        }
        if (bind_host) {
            int bind_errno = 0;
            if (dist_bind_connect_source(fd, ai->ai_family, bind_host, &bind_errno) != 0) {
                saved_errno = bind_errno ? bind_errno : EADDRNOTAVAIL;
                if (trace) {
                    fprintf(stderr, "ds4: distributed connect trace: bind source %s failed: %s\n",
                            bind_host, strerror(saved_errno));
                }
                close(fd);
                fd = -1;
                continue;
            }
            if (trace) {
                struct sockaddr_storage local_ss;
                socklen_t local_len = sizeof(local_ss);
                char local_desc[NI_MAXHOST + NI_MAXSERV + 8];
                if (getsockname(fd, (struct sockaddr *)&local_ss, &local_len) == 0) {
                    dist_sockaddr_string((const struct sockaddr *)&local_ss, local_len,
                                         local_desc, sizeof(local_desc));
                    fprintf(stderr, "ds4: distributed connect trace: bound source=%s\n",
                            local_desc);
                }
            }
        }
        if (dist_connect_within(fd, ai->ai_addr, ai->ai_addrlen, DS4_DIST_DIAL_ADDRESS_MS)) {
            if (trace) {
                struct sockaddr_storage local_ss;
                socklen_t local_len = sizeof(local_ss);
                char local_desc[NI_MAXHOST + NI_MAXSERV + 8];
                if (getsockname(fd, (struct sockaddr *)&local_ss, &local_len) == 0) {
                    dist_sockaddr_string((const struct sockaddr *)&local_ss, local_len,
                                         local_desc, sizeof(local_desc));
                    fprintf(stderr, "ds4: distributed connect trace: connected source=%s dst=%s\n",
                            local_desc, dst_desc);
                }
            }
            break;
        }
        saved_errno = errno;
        if (trace) {
            fprintf(stderr, "ds4: distributed connect trace: connect to %s failed: %s\n",
                    dst_desc, strerror(saved_errno));
        }
        close(fd);
        fd = -1;
    }

    freeaddrinfo(res);
    if (fd < 0 && errlen) {
        if (saved_errno == 0) saved_errno = EIO;
        snprintf(err, errlen, "unable to connect to %s:%d: %s", host, port, strerror(saved_errno));
    }
    if (fd < 0 && last_errno) *last_errno = saved_errno ? saved_errno : EIO;
    return fd;
}

static int dist_connect_endpoint(const char *host, int port, char *err, size_t errlen) {
    int last_errno = 0;
    for (int attempt = 0; attempt < 200; attempt++) {
        int fd = dist_connect_endpoint_once(host, port, &last_errno, err, errlen);
        if (fd >= 0) return fd;
        if (!dist_connect_errno_retryable(last_errno)) break;
        struct timespec ts = {0, 25 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    return -1;
}

int dist_connect_host_list(const char *hosts, int port, bool try_after_refused,
                           int *last_errno, char *err, size_t errlen) {
    if (!hosts || !strchr(hosts, ','))
        return dist_connect_endpoint_once(hosts, port, last_errno, err, errlen);
    char list[NI_MAXHOST];
    snprintf(list, sizeof(list), "%s", hosts);
    char *save = NULL;
    const char *refused[16];
    int n_refused = 0;
    int saved_errno = ECONNREFUSED;
    for (char *host = strtok_r(list, ",", &save); host; host = strtok_r(NULL, ",", &save)) {
        while (*host == ' ') host++;
        if (!*host) continue;
        int e = 0;
        const int fd = dist_connect_endpoint_once(host, port, &e, err, errlen);
        if (fd >= 0) {
            for (int i = 0; i < n_refused; i++) {
                int re = 0;
                const int rfd = dist_connect_endpoint_once(refused[i], port, &re, NULL, 0);
                if (rfd >= 0) {
                    close(fd);
                    return rfd;
                }
            }
            return fd;
        }
        if (e == ECONNREFUSED) {
            if (n_refused < 16) refused[n_refused++] = host;
            saved_errno = e;
            if (!try_after_refused) break;
        } else if (e && !n_refused) {
            saved_errno = e;
        }
    }
    if (last_errno) *last_errno = saved_errno;
    return -1;
}

static int dist_connect_parallel_hosts(const char *const *hosts, int count, int port,
                                       bool link_local_phase, int timeout_ms, int *last_errno) {
    struct pollfd pfds[128];
    int saved_flags[128];
    int n = 0;
    int err = 0;
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);

    for (int i = 0; i < count && n < 128; i++) {
        struct in_addr v4;
        if (inet_pton(AF_INET, hosts[i], &v4) == 1) {
            struct sockaddr_in sin;
            memset(&sin, 0, sizeof(sin));
#ifdef __APPLE__
            sin.sin_len = sizeof(sin);
#endif
            sin.sin_family = AF_INET;
            sin.sin_port = htons((uint16_t)port);
            sin.sin_addr = v4;
            unsigned idx[16];
            int n_if = 0;
#ifdef IP_BOUND_IF
            if (link_local_phase) {
                n_if = ds4_net_subnet_interfaces_impl(v4.s_addr, idx, 16, false);
                if (n_if <= 0) {
                    if (!err) err = ENETUNREACH;
                    continue;
                }
            }
            const int tries = link_local_phase ? n_if : 1;
#else
            (void)idx;
            (void)n_if;
            const int tries = 1;
#endif
            for (int k = 0; k < tries && n < 128; k++) {
                const int fd = socket(AF_INET, SOCK_STREAM, 0);
                if (fd < 0) {
                    if (!err) err = errno;
                    continue;
                }
                dist_set_socket_low_latency(fd);
#ifdef IP_BOUND_IF
                if (link_local_phase &&
                    setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &idx[k], sizeof(idx[k])) != 0) {
                    if (!err) err = errno;
                    close(fd);
                    continue;
                }
#endif
                const int flags = fcntl(fd, F_GETFL, 0);
                if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                    if (!err) err = errno;
                    close(fd);
                    continue;
                }
                const int rc = connect(fd, (const struct sockaddr *)&sin, sizeof(sin));
                if (rc == 0) {
                    fcntl(fd, F_SETFL, flags);
                    for (int j = 0; j < n; j++) close(pfds[j].fd);
                    return fd;
                }
                if (errno == EINPROGRESS) {
                    pfds[n].fd = fd;
                    pfds[n].events = POLLOUT;
                    pfds[n].revents = 0;
                    saved_flags[n] = flags;
                    n++;
                } else {
                    if (errno == ECONNREFUSED || !err) err = errno;
                    close(fd);
                }
            }
            continue;
        }
        if (link_local_phase) continue;
        struct addrinfo hints;
        memset(&hints, 0, sizeof(hints));
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_family = AF_UNSPEC;
        struct addrinfo *res = NULL;
        if (getaddrinfo(hosts[i], portbuf, &hints, &res) != 0) {
            if (!err) err = EINVAL;
            continue;
        }
        for (struct addrinfo *ai = res; ai && n < 128; ai = ai->ai_next) {
            const int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) {
                if (!err) err = errno;
                continue;
            }
            dist_set_socket_low_latency(fd);
            const int flags = fcntl(fd, F_GETFL, 0);
            if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                if (!err) err = errno;
                close(fd);
                continue;
            }
            const int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
            if (rc == 0) {
                fcntl(fd, F_SETFL, flags);
                freeaddrinfo(res);
                for (int j = 0; j < n; j++) close(pfds[j].fd);
                return fd;
            }
            if (errno == EINPROGRESS) {
                pfds[n].fd = fd;
                pfds[n].events = POLLOUT;
                pfds[n].revents = 0;
                saved_flags[n] = flags;
                n++;
            } else {
                if (errno == ECONNREFUSED || !err) err = errno;
                close(fd);
            }
        }
        freeaddrinfo(res);
    }

    int live = n;
    const double deadline = dist_now_sec() + (double)timeout_ms / 1000.0;
    while (live > 0) {
        const double left = deadline - dist_now_sec();
        if (left <= 0.0) {
            if (!err) err = ETIMEDOUT;
            break;
        }
        int wait_ms = (int)(left * 1000.0 + 0.5);
        if (wait_ms < 1) wait_ms = 1;
        int rc;
        do rc = poll(pfds, (nfds_t)n, wait_ms); while (rc < 0 && errno == EINTR);
        if (rc < 0) {
            err = errno ? errno : EIO;
            break;
        }
        if (rc == 0) {
            if (!err) err = ETIMEDOUT;
            break;
        }
        for (int i = 0; i < n; i++) {
            if (pfds[i].fd < 0 || pfds[i].revents == 0) continue;
            int soerr = 0;
            socklen_t slen = sizeof(soerr);
            if ((pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) == 0 &&
                (pfds[i].revents & POLLOUT) != 0 &&
                getsockopt(pfds[i].fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) == 0 && soerr == 0) {
                const int won = pfds[i].fd;
                fcntl(won, F_SETFL, saved_flags[i]);
                pfds[i].fd = -1;
                for (int j = 0; j < n; j++)
                    if (pfds[j].fd >= 0) close(pfds[j].fd);
                return won;
            }
            const int e = soerr ? soerr : ECONNREFUSED;
            if (e == ECONNREFUSED || !err) err = e;
            close(pfds[i].fd);
            pfds[i].fd = -1;
            live--;
        }
    }
    for (int i = 0; i < n; i++)
        if (pfds[i].fd >= 0) close(pfds[i].fd);
    if (last_errno) *last_errno = err ? err : ETIMEDOUT;
    return -1;
}

static int dist_connect_hop_hosts(const char *hosts, int port, char *err, size_t errlen) {
    if (!hosts || !strchr(hosts, ',')) return dist_connect_endpoint(hosts, port, err, errlen);
    const char *bind_host = getenv("DS4_DIST_CONNECT_BIND_HOST");
    const char *bind_if = getenv("DS4_DIST_CONNECT_BIND_IF");
    if ((bind_host && bind_host[0]) || (bind_if && bind_if[0])) {
        const double deadline = dist_now_sec() + 15.0;
        int last_errno = EIO;
        while (dist_now_sec() < deadline) {
            const int fd = dist_connect_host_list(hosts, port, true, &last_errno, err, errlen);
            if (fd >= 0) return fd;
            if (!dist_connect_errno_retryable(last_errno)) break;
            struct timespec ts = {0, 50 * 1000 * 1000};
            nanosleep(&ts, NULL);
        }
        return -1;
    }

    char copy[NI_MAXHOST];
    snprintf(copy, sizeof(copy), "%s", hosts);
    const char *ll_hosts[32];
    const char *lan_hosts[32];
    int n_ll = 0, n_lan = 0;
    char *save = NULL;
    for (char *tok = strtok_r(copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        while (*tok == ' ') tok++;
        if (!*tok) continue;
        if (strncmp(tok, "::ffff:169.254.", 15) == 0) tok += 7;
        if (strncmp(tok, "169.254.", 8) == 0) {
            if (n_ll < 32) ll_hosts[n_ll++] = tok;
        } else {
            if (n_lan < 32) lan_hosts[n_lan++] = tok;
        }
    }
    if (n_ll == 0 && n_lan == 0) {
        if (errlen) snprintf(err, errlen, "empty hop host list");
        return -1;
    }

    const double deadline = dist_now_sec() + 15.0;
    int saved_errno = ETIMEDOUT;
    for (int attempt = 0; ; attempt++) {
        int ll_err = 0, lan_err = 0;
        if (n_ll > 0) {
            const int ll_timeout = dist_pipe_rdma_opt_on() ? (attempt == 0 ? 1200 : 800) : 400;
            int fd = dist_connect_parallel_hosts(ll_hosts, n_ll, port, true, ll_timeout, &ll_err);
            if (fd < 0 && attempt == 0 && n_lan > 0 && dist_pipe_rdma_opt_on() &&
                ll_err == ECONNREFUSED && dist_now_sec() < deadline) {
                struct timespec ts_ll = {0, 50 * 1000 * 1000};
                nanosleep(&ts_ll, NULL);
                fd = dist_connect_parallel_hosts(ll_hosts, n_ll, port, true, 600, &ll_err);
            }
            if (fd >= 0) return fd;
            saved_errno = ll_err;
        }
        if (n_lan > 0) {
            const int fd = dist_connect_parallel_hosts(lan_hosts, n_lan, port, false, 2000, &lan_err);
            if (fd >= 0) return fd;
            if (lan_err) saved_errno = lan_err;
        }
        const bool retryable = (n_ll > 0 && dist_connect_errno_retryable(ll_err)) ||
                               (n_lan > 0 && dist_connect_errno_retryable(lan_err));
        if (!retryable || dist_now_sec() >= deadline) break;
        struct timespec ts = {0, (attempt < 5 ? 50 : 200) * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    if (errlen) snprintf(err, errlen, "unable to connect to %s:%d: %s", hosts, port, strerror(saved_errno));
    return -1;
}

static int dist_connect_coordinator(const char *hosts, int port, bool try_after_refused, char *err, size_t errlen) {
    if (!hosts || !strchr(hosts, ',')) return dist_connect_endpoint(hosts, port, err, errlen);
    return dist_connect_host_list(hosts, port, try_after_refused, NULL, err, errlen);
}

static void dist_hello_to_wire(ds4_dist_hello_fixed *h) {
    h->model_id = htonl(h->model_id);
    h->quant_bits = htonl(h->quant_bits);
    h->layer_start = htonl(h->layer_start);
    h->layer_end = htonl(h->layer_end);
    h->has_output = htonl(h->has_output);
    h->has_hidden = htonl(h->has_hidden);
    h->ctx_size = htonl(h->ctx_size);
    h->n_layers = htonl(h->n_layers);
    h->listen_port = htonl(h->listen_port);
    h->model_name_len = htonl(h->model_name_len);
    h->token_set = htonl(h->token_set);
}

static void dist_hello_from_wire(ds4_dist_hello_fixed *h) {
    h->model_id = ntohl(h->model_id);
    h->quant_bits = ntohl(h->quant_bits);
    h->layer_start = ntohl(h->layer_start);
    h->layer_end = ntohl(h->layer_end);
    h->has_output = ntohl(h->has_output);
    h->has_hidden = ntohl(h->has_hidden);
    h->ctx_size = ntohl(h->ctx_size);
    h->n_layers = ntohl(h->n_layers);
    h->listen_port = ntohl(h->listen_port);
    h->model_name_len = ntohl(h->model_name_len);
    h->token_set = ntohl(h->token_set);
}

static uint64_t dist_u64_from_halves(uint32_t hi, uint32_t lo) {
    return ((uint64_t)hi << 32) | lo;
}

#define DS4_DIST_TOKEN_HASH_INIT 1469598103934665603ull
#define DS4_DIST_TOKEN_HASH_PRIME 1099511628211ull

static uint64_t dist_token_hash_update(uint64_t h, int token) {
    uint32_t t = (uint32_t)token;
    for (int i = 0; i < 4; i++) {
        h ^= (uint64_t)((t >> (i * 8)) & 0xffu);
        h *= DS4_DIST_TOKEN_HASH_PRIME;
    }
    return h;
}

static uint64_t dist_token_hash_update_span(uint64_t h, const int *tokens, uint32_t n_tokens) {
    for (uint32_t i = 0; i < n_tokens; i++) h = dist_token_hash_update(h, tokens[i]);
    return h;
}

static uint64_t dist_token_hash_prefix(const int *tokens, uint32_t n_tokens) {
    return dist_token_hash_update_span(DS4_DIST_TOKEN_HASH_INIT, tokens, n_tokens);
}

static int dist_session_token_hash_prefix(
        ds4_session *session,
        uint32_t n_tokens,
        uint64_t *hash,
        char *err,
        size_t errlen) {
    const ds4_tokens *checkpoint = ds4_session_tokens(session);
    if (!hash || !checkpoint || checkpoint->len < 0 || (uint32_t)checkpoint->len < n_tokens) {
        if (errlen) snprintf(err, errlen, "distributed session has no %u-token prefix", n_tokens);
        return 1;
    }
    *hash = dist_token_hash_prefix(checkpoint->v, n_tokens);
    return 0;
}

static bool dist_bytes_have_nul(const void *p, uint32_t len) {
    return len != 0 && memchr(p, '\0', len) != NULL;
}

static void dist_u64_to_halves(uint64_t v, uint32_t *hi, uint32_t *lo) {
    *hi = (uint32_t)(v >> 32);
    *lo = (uint32_t)v;
}

static void dist_work_from_wire(ds4_dist_work_fixed *w) {
    w->model_id = ntohl(w->model_id);
    w->session_hi = ntohl(w->session_hi);
    w->session_lo = ntohl(w->session_lo);
    w->request_hi = ntohl(w->request_hi);
    w->request_lo = ntohl(w->request_lo);
    w->prefix_hash_hi = ntohl(w->prefix_hash_hi);
    w->prefix_hash_lo = ntohl(w->prefix_hash_lo);
    w->result_hash_hi = ntohl(w->result_hash_hi);
    w->result_hash_lo = ntohl(w->result_hash_lo);
    w->pos0 = ntohl(w->pos0);
    w->n_tokens = ntohl(w->n_tokens);
    w->layer_start = ntohl(w->layer_start);
    w->layer_end = ntohl(w->layer_end);
    w->flags = ntohl(w->flags);
    w->token_bytes = ntohl(w->token_bytes);
    w->input_hc_bytes = ntohl(w->input_hc_bytes);
    w->input_hc_bits = ntohl(w->input_hc_bits);
    w->route_count = ntohl(w->route_count);
    w->route_index = ntohl(w->route_index);
    w->route_bytes = ntohl(w->route_bytes);
}

static uint64_t dist_images_wire_bytes(size_t count) {
    if (count == 0) return 0;
    if (count > (UINT32_MAX / sizeof(uint32_t) - 1u) / DS4_DIST_IMAGE_WORDS) return UINT64_MAX;
    return (1u + (uint64_t)count * DS4_DIST_IMAGE_WORDS) * sizeof(uint32_t);
}

static int dist_write_images(int fd, ds4_dist_images images) {
    const uint64_t bytes = dist_images_wire_bytes(images.count);
    uint32_t *words = malloc((size_t)bytes);
    if (!words) return -1;
    words[0] = htonl((uint32_t)images.count);
    for (size_t i = 0; i < images.count; i++) {
        const ds4_vision_span *span = &images.span[i];
        uint32_t *w = words + 1u + i * DS4_DIST_IMAGE_WORDS;
        w[0] = htonl(span->token_start);
        w[1] = htonl(span->embedding.token_count);
        w[2] = htonl(span->embedding.layout);
        w[3] = htonl(span->embedding.grid_width);
        w[4] = htonl(span->embedding.grid_height);
    }
    const int rc = dist_write_full(fd, words, (size_t)bytes);
    free(words);
    return rc;
}

static int dist_images_decode(const uint8_t *p, uint64_t bytes, uint32_t ctx,
                              ds4_vision_span **out, uint32_t *count, char *err, size_t errlen) {
    *out = NULL;
    *count = 0;
    uint32_t n = 0;
    if (bytes >= sizeof(n)) {
        memcpy(&n, p, sizeof(n));
        n = ntohl(n);
    }
    if (n == 0 || dist_images_wire_bytes(n) != bytes) {
        if (errlen) snprintf(err, errlen, "malformed image span table in a WORK frame");
        return 1;
    }
    ds4_vision_span *spans = calloc(n, sizeof(spans[0]));
    if (!spans) {
        if (errlen) snprintf(err, errlen, "out of memory reading a WORK frame's image spans");
        return 1;
    }
    uint64_t previous_end = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t w[DS4_DIST_IMAGE_WORDS];
        memcpy(w, p + sizeof(n) + (uint64_t)i * sizeof(w), sizeof(w));
        ds4_vision_span *span = &spans[i];
        span->token_start = ntohl(w[0]);
        span->embedding.token_count = ntohl(w[1]);
        span->embedding.layout = ntohl(w[2]);
        span->embedding.grid_width = ntohl(w[3]);
        span->embedding.grid_height = ntohl(w[4]);
        const uint64_t end = (uint64_t)span->token_start + span->embedding.token_count;
        if (span->embedding.token_count == 0 || span->token_start < previous_end || end > ctx) {
            free(spans);
            if (errlen) snprintf(err, errlen, "a WORK frame's image spans overlap or leave the context");
            return 1;
        }
        if (!ds4_vision_grid_fits(span->embedding.token_count,
                                  span->embedding.grid_width, span->embedding.grid_height)) {
            free(spans);
            if (errlen) snprintf(err, errlen, "a WORK frame's image grid exceeds its token count");
            return 1;
        }
        previous_end = end;
    }
    *out = spans;
    *count = n;
    return 0;
}

static int dist_work_images_split(const void *payload, uint32_t bytes, uint32_t ctx, ds4_dist_work_fixed *work,
                                  uint32_t *body, ds4_vision_span **spans, uint32_t *count,
                                  char *err, size_t errlen) {
    *body = bytes;
    *spans = NULL;
    *count = 0;
    memset(work, 0, sizeof(*work));
    if (bytes < sizeof(*work)) return 0;
    memcpy(work, payload, sizeof(*work));
    dist_work_from_wire(work);
    if ((work->flags & DS4_DIST_WORK_F_IMAGES) == 0) return 0;
    const uint64_t head = sizeof(*work) + (uint64_t)work->token_bytes + work->input_hc_bytes + work->route_bytes;
    if (head > bytes) {
        if (errlen) snprintf(err, errlen, "invalid distributed WORK payload sizes");
        return 1;
    }
    if (dist_images_decode((const uint8_t *)payload + head, bytes - head, ctx, spans, count, err, errlen) != 0)
        return 1;
    *body = (uint32_t)head;
    return 0;
}

static ds4_dist_images dist_stage_images(const ds4_session *owner) {
    ds4_dist_images images = {0};
    images.count = ds4_session_stage_images(owner, &images.span);
    return images;
}

static void dist_work_to_wire(ds4_dist_work_fixed *w) {
    w->model_id = htonl(w->model_id);
    w->session_hi = htonl(w->session_hi);
    w->session_lo = htonl(w->session_lo);
    w->request_hi = htonl(w->request_hi);
    w->request_lo = htonl(w->request_lo);
    w->prefix_hash_hi = htonl(w->prefix_hash_hi);
    w->prefix_hash_lo = htonl(w->prefix_hash_lo);
    w->result_hash_hi = htonl(w->result_hash_hi);
    w->result_hash_lo = htonl(w->result_hash_lo);
    w->pos0 = htonl(w->pos0);
    w->n_tokens = htonl(w->n_tokens);
    w->layer_start = htonl(w->layer_start);
    w->layer_end = htonl(w->layer_end);
    w->flags = htonl(w->flags);
    w->token_bytes = htonl(w->token_bytes);
    w->input_hc_bytes = htonl(w->input_hc_bytes);
    w->input_hc_bits = htonl(w->input_hc_bits);
    w->route_count = htonl(w->route_count);
    w->route_index = htonl(w->route_index);
    w->route_bytes = htonl(w->route_bytes);
}

static void dist_route_from_wire(ds4_dist_route_fixed *r) {
    r->host_len = ntohl(r->host_len);
    r->port = ntohl(r->port);
    r->layer_start = ntohl(r->layer_start);
    r->layer_end = ntohl(r->layer_end);
    r->flags = ntohl(r->flags);
}

static void dist_route_to_wire(ds4_dist_route_fixed *r) {
    r->host_len = htonl(r->host_len);
    r->port = htonl(r->port);
    r->layer_start = htonl(r->layer_start);
    r->layer_end = htonl(r->layer_end);
    r->flags = htonl(r->flags);
}

static void dist_route_return_from_wire(ds4_dist_route_return_fixed *r) {
    r->kind = ntohl(r->kind);
    r->host_len = ntohl(r->host_len);
    r->port = ntohl(r->port);
}

static void dist_route_return_to_wire(ds4_dist_route_return_fixed *r) {
    r->kind = htonl(r->kind);
    r->host_len = htonl(r->host_len);
    r->port = htonl(r->port);
}

static void dist_result_to_wire(ds4_dist_result_fixed *r) {
    r->request_hi = htonl(r->request_hi);
    r->request_lo = htonl(r->request_lo);
    r->result_hash_hi = htonl(r->result_hash_hi);
    r->result_hash_lo = htonl(r->result_hash_lo);
    r->status = htonl(r->status);
    r->result_kind = htonl(r->result_kind);
    r->telemetry_count = htonl(r->telemetry_count);
    r->telemetry_bytes = htonl(r->telemetry_bytes);
    r->payload_bytes = htonl(r->payload_bytes);
    r->payload_bits = htonl(r->payload_bits);
}

static void dist_result_from_wire(ds4_dist_result_fixed *r) {
    r->request_hi = ntohl(r->request_hi);
    r->request_lo = ntohl(r->request_lo);
    r->result_hash_hi = ntohl(r->result_hash_hi);
    r->result_hash_lo = ntohl(r->result_hash_lo);
    r->status = ntohl(r->status);
    r->result_kind = ntohl(r->result_kind);
    r->telemetry_count = ntohl(r->telemetry_count);
    r->telemetry_bytes = ntohl(r->telemetry_bytes);
    r->payload_bytes = ntohl(r->payload_bytes);
    r->payload_bits = ntohl(r->payload_bits);
}

static void dist_snapshot_req_to_wire(ds4_dist_snapshot_req_fixed *s) {
    s->model_id = htonl(s->model_id);
    s->session_hi = htonl(s->session_hi);
    s->session_lo = htonl(s->session_lo);
    s->request_hi = htonl(s->request_hi);
    s->request_lo = htonl(s->request_lo);
    s->token_hash_hi = htonl(s->token_hash_hi);
    s->token_hash_lo = htonl(s->token_hash_lo);
    s->token_count = htonl(s->token_count);
    s->layer_start = htonl(s->layer_start);
    s->layer_end = htonl(s->layer_end);
}

static void dist_snapshot_req_from_wire(ds4_dist_snapshot_req_fixed *s) {
    s->model_id = ntohl(s->model_id);
    s->session_hi = ntohl(s->session_hi);
    s->session_lo = ntohl(s->session_lo);
    s->request_hi = ntohl(s->request_hi);
    s->request_lo = ntohl(s->request_lo);
    s->token_hash_hi = ntohl(s->token_hash_hi);
    s->token_hash_lo = ntohl(s->token_hash_lo);
    s->token_count = ntohl(s->token_count);
    s->layer_start = ntohl(s->layer_start);
    s->layer_end = ntohl(s->layer_end);
}

static void dist_snapshot_begin_to_wire(ds4_dist_snapshot_begin_fixed *s) {
    s->model_id = htonl(s->model_id);
    s->session_hi = htonl(s->session_hi);
    s->session_lo = htonl(s->session_lo);
    s->request_hi = htonl(s->request_hi);
    s->request_lo = htonl(s->request_lo);
    s->token_hash_hi = htonl(s->token_hash_hi);
    s->token_hash_lo = htonl(s->token_hash_lo);
    s->token_count = htonl(s->token_count);
    s->layer_start = htonl(s->layer_start);
    s->layer_end = htonl(s->layer_end);
    s->payload_hi = htonl(s->payload_hi);
    s->payload_lo = htonl(s->payload_lo);
    s->status = htonl(s->status);
    s->token_bytes = htonl(s->token_bytes);
    s->message_bytes = htonl(s->message_bytes);
}

static void dist_snapshot_begin_from_wire(ds4_dist_snapshot_begin_fixed *s) {
    s->model_id = ntohl(s->model_id);
    s->session_hi = ntohl(s->session_hi);
    s->session_lo = ntohl(s->session_lo);
    s->request_hi = ntohl(s->request_hi);
    s->request_lo = ntohl(s->request_lo);
    s->token_hash_hi = ntohl(s->token_hash_hi);
    s->token_hash_lo = ntohl(s->token_hash_lo);
    s->token_count = ntohl(s->token_count);
    s->layer_start = ntohl(s->layer_start);
    s->layer_end = ntohl(s->layer_end);
    s->payload_hi = ntohl(s->payload_hi);
    s->payload_lo = ntohl(s->payload_lo);
    s->status = ntohl(s->status);
    s->token_bytes = ntohl(s->token_bytes);
    s->message_bytes = ntohl(s->message_bytes);
}

static void dist_snapshot_chunk_to_wire(ds4_dist_snapshot_chunk_fixed *s) {
    s->request_hi = htonl(s->request_hi);
    s->request_lo = htonl(s->request_lo);
    s->chunk_bytes = htonl(s->chunk_bytes);
}

static void dist_snapshot_chunk_from_wire(ds4_dist_snapshot_chunk_fixed *s) {
    s->request_hi = ntohl(s->request_hi);
    s->request_lo = ntohl(s->request_lo);
    s->chunk_bytes = ntohl(s->chunk_bytes);
}

static void dist_snapshot_done_to_wire(ds4_dist_snapshot_done_fixed *s) {
    s->request_hi = htonl(s->request_hi);
    s->request_lo = htonl(s->request_lo);
    s->status = htonl(s->status);
    s->message_bytes = htonl(s->message_bytes);
}

static void dist_snapshot_done_from_wire(ds4_dist_snapshot_done_fixed *s) {
    s->request_hi = ntohl(s->request_hi);
    s->request_lo = ntohl(s->request_lo);
    s->status = ntohl(s->status);
    s->message_bytes = ntohl(s->message_bytes);
}

static void dist_telemetry_to_wire(ds4_dist_telemetry_fixed *t) {
    t->layer_start = htonl(t->layer_start);
    t->layer_end = htonl(t->layer_end);
    t->route_index = htonl(t->route_index);
    t->pos0 = htonl(t->pos0);
    t->n_tokens = htonl(t->n_tokens);
    t->eval_usec = htonl(t->eval_usec);
    t->downstream_wait_usec = htonl(t->downstream_wait_usec);
    t->forward_send_usec = htonl(t->forward_send_usec);
    t->input_bytes = htonl(t->input_bytes);
    t->output_bytes = htonl(t->output_bytes);
}

static void dist_telemetry_from_wire(ds4_dist_telemetry_fixed *t) {
    t->layer_start = ntohl(t->layer_start);
    t->layer_end = ntohl(t->layer_end);
    t->route_index = ntohl(t->route_index);
    t->pos0 = ntohl(t->pos0);
    t->n_tokens = ntohl(t->n_tokens);
    t->eval_usec = ntohl(t->eval_usec);
    t->downstream_wait_usec = ntohl(t->downstream_wait_usec);
    t->forward_send_usec = ntohl(t->forward_send_usec);
    t->input_bytes = ntohl(t->input_bytes);
    t->output_bytes = ntohl(t->output_bytes);
}

static uint32_t dist_usec_since(double t0, double t1) {
    if (t1 <= t0) return 0;
    const double usec = (t1 - t0) * 1000000.0;
    if (usec >= (double)UINT32_MAX) return UINT32_MAX;
    return (uint32_t)(usec + 0.5);
}

static int dist_write_hello(int fd, ds4_dist_hello_fixed wire, const char *model_name) {
    const uint32_t fixed = offsetof(ds4_dist_hello_fixed, kv_bits) + (wire.kv_bits ? sizeof(uint32_t) : 0u);
    const uint32_t type = wire.kv_bits ? DS4_DIST_MSG_HY4_HELLO_V2 : DS4_DIST_MSG_HELLO;
    const uint32_t name_bytes = wire.model_name_len;
    dist_hello_to_wire(&wire);
    wire.kv_bits = htonl(wire.kv_bits);
    if (dist_write_frame_header(fd, type, fixed + name_bytes) != 0 ||
        dist_write_full(fd, &wire, fixed) != 0) return -1;
    return name_bytes ? dist_write_full(fd, model_name, name_bytes) : 0;
}

static int dist_send_hello(ds4_engine *engine, const ds4_dist_options *opt, int ctx_size, uint32_t listen_port, int fd,
                           uint32_t token_set, const uint8_t nonce[DS4_LINK_NONCE], uint32_t kv_bits) {
    uint32_t n_layers = (uint32_t)ds4_engine_layer_count(engine);
    const char *model_name = ds4_engine_model_name(engine);
    if (!model_name) model_name = "unknown";
    size_t model_name_len = strlen(model_name);
    if (model_name_len > DS4_DIST_MAX_MODEL_NAME) model_name_len = DS4_DIST_MAX_MODEL_NAME;

    ds4_dist_hello_fixed h = {
        (uint32_t)ds4_engine_model_id(engine),
        (uint32_t)ds4_engine_routed_quant_bits(engine),
        opt->layers.start,
        dist_resolved_layer_end(opt, n_layers),
        opt->layers.has_output ? 1u : 0u,
        1u,
        ctx_size > 0 ? (uint32_t)ctx_size : 0u,
        n_layers,
        listen_port,
        (uint32_t)model_name_len,
        token_set,
        { 0 },
        kv_bits,
    };
    memcpy(h.nonce, nonce, DS4_LINK_NONCE);
    return dist_write_hello(fd, h, model_name);
}

static int dist_recv_hello(int fd, ds4_dist_hello_fixed *hello, char *model_name, size_t model_name_cap, char *err, size_t errlen) {
    uint32_t type = 0, bytes = 0;
    int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
    if (rc <= 0) return rc;
    const bool hy4 = type == DS4_DIST_MSG_HY4_HELLO_V2;
    if (type != DS4_DIST_MSG_HELLO && !hy4) {
        if (errlen) snprintf(err, errlen, "expected HELLO frame, got type %u", type);
        dist_discard_bytes(fd, bytes);
        return -1;
    }
    const uint32_t fixed = offsetof(ds4_dist_hello_fixed, kv_bits) + (hy4 ? sizeof(uint32_t) : 0u);
    if (bytes < fixed || bytes > fixed + DS4_DIST_MAX_MODEL_NAME) {
        if (errlen) snprintf(err, errlen, "invalid HELLO payload length %u", bytes);
        dist_discard_bytes(fd, bytes);
        return -1;
    }

    ds4_dist_hello_fixed wire = {0};
    rc = dist_read_full(fd, &wire, fixed);
    if (rc <= 0) return rc == 0 ? 0 : -1;
    dist_hello_from_wire(&wire);
    wire.kv_bits = ntohl(wire.kv_bits);
    if (hy4 && wire.kv_bits != 16u && wire.kv_bits != 32u) {
        if (errlen) snprintf(err, errlen, "invalid HY4-Flash HELLO KV precision %u", wire.kv_bits);
        return -1;
    }

    uint32_t remaining = bytes - fixed;
    if (wire.model_name_len != remaining || wire.model_name_len > DS4_DIST_MAX_MODEL_NAME) {
        if (errlen) snprintf(err, errlen, "invalid HELLO model name length %u", wire.model_name_len);
        dist_discard_bytes(fd, remaining);
        return -1;
    }

    if (model_name_cap) model_name[0] = '\0';
    if (wire.model_name_len) {
        char tmp[DS4_DIST_MAX_MODEL_NAME + 1u];
        rc = dist_read_full(fd, tmp, wire.model_name_len);
        if (rc <= 0) return rc == 0 ? 0 : -1;
        if (dist_bytes_have_nul(tmp, wire.model_name_len)) {
            if (errlen) snprintf(err, errlen, "HELLO model family contains NUL bytes");
            return -1;
        }
        tmp[wire.model_name_len] = '\0';
        if (model_name_cap) {
            snprintf(model_name, model_name_cap, "%s", tmp);
        }
    }

    *hello = wire;
    return 1;
}

static bool dist_hello_kv_match(uint32_t mine, uint32_t peer, char *err, size_t errlen) {
    if (mine == peer) return true;
    if (errlen) snprintf(err, errlen, !mine || !peer ? "HY4-Flash requires pipeline HELLO v2"
                                                   : "HY4-Flash KV precision differs (DS4_HY4_KV_F32)");
    return false;
}

static bool dist_accept_hello_kv(int fd, uint32_t mine, uint32_t peer, char *err, size_t errlen) {
    if (mine && peer) {
        const uint32_t wire = htonl(mine);
        if (dist_write_full(fd, &wire, sizeof(wire)) != 0) {
            if (errlen) snprintf(err, errlen, "could not send the HY4-Flash HELLO KV precision");
            return false;
        }
    }
    return dist_hello_kv_match(mine, peer, err, errlen);
}

static bool dist_recv_hello_kv(int fd, uint32_t mine, char *err, size_t errlen) {
    uint32_t wire = 0;
    return dist_hello_kv_match(mine, dist_read_full(fd, &wire, sizeof(wire)) > 0 ? ntohl(wire) : 0u, err, errlen);
}

static void dist_coordinator_report_plan(ds4_dist_coordinator_state *state);

static bool dist_coordinator_debug_enabled(const ds4_dist_coordinator_state *state) {
    return state && state->debug;
}

#define DIST_COORD_DEBUG(state, ...) do { \
    if (dist_coordinator_debug_enabled(state)) fprintf(stderr, __VA_ARGS__); \
} while (0)

static int dist_coordinator_query_worker_addrs(int fd, const char *peer_host, char *out, size_t cap,
                                               char *err, size_t errlen) {
    if (errlen) err[0] = '\0';
    if (!out || !cap) return -1;
    out[0] = '\0';
    if (dist_write_frame_header(fd, DS4_DIST_MSG_ADDRS_ASK, 0u) != 0) {
        if (errlen) snprintf(err, errlen, "failed to request worker hop addresses");
        return -1;
    }
    uint32_t type = 0, bytes = 0;
    const int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
    if (rc <= 0) {
        if (errlen && !err[0]) snprintf(err, errlen, "worker closed connection while sending hop addresses");
        return -1;
    }
    if (type == DS4_DIST_MSG_ERROR) {
        dist_discard_bytes(fd, bytes);
        if (errlen) snprintf(err, errlen, "stage 2+ worker build does not support hop address exchange; update it to match the coordinator");
        return -1;
    }
    if (type != DS4_DIST_MSG_ADDRS_OFFER || bytes >= cap) {
        dist_discard_bytes(fd, bytes);
        if (errlen) snprintf(err, errlen, "invalid worker hop address reply (type=%u bytes=%u)", type, bytes);
        return -1;
    }
    if (bytes > 0) {
        if (dist_read_full(fd, out, bytes) <= 0) {
            if (errlen) snprintf(err, errlen, "truncated worker hop addresses");
            return -1;
        }
        if (dist_bytes_have_nul(out, bytes)) {
            out[0] = '\0';
            if (errlen) snprintf(err, errlen, "worker hop addresses contain NUL bytes");
            return -1;
        }
        out[bytes] = '\0';
    }
    if (peer_host && peer_host[0] && !dist_host_is_link_local(peer_host))
        dist_append_host_unique(out, cap, peer_host);
    if (!out[0] && peer_host && peer_host[0])
        snprintf(out, cap, "%s", peer_host);
    return 0;
}

static void dist_coordinator_add_worker_hops(
        ds4_dist_coordinator_state *state,
        int fd,
        const char *peer_host,
        const char *hop_hosts,
        const char *peer_port,
        const ds4_dist_hello_fixed *hello,
        const char *model_name,
        ds4_dist_bulk *bulk) {
    ds4_dist_worker_entry *entry = calloc(1, sizeof(*entry));
    if (!entry) {
        dist_bulk_unref(bulk);
        DIST_COORD_DEBUG(state, "ds4: distributed coordinator: out of memory while registering worker\n");
        return;
    }

    entry->fd = fd;
    snprintf(entry->peer_host, sizeof(entry->peer_host), "%s", peer_host);
    if (hop_hosts && hop_hosts[0]) snprintf(entry->hop_hosts, sizeof(entry->hop_hosts), "%s", hop_hosts);
    snprintf(entry->peer_port, sizeof(entry->peer_port), "%s", peer_port);
    snprintf(entry->model_name, sizeof(entry->model_name), "%s", model_name ? model_name : "unknown");
    entry->model_id = hello->model_id;
    entry->quant_bits = hello->quant_bits;
    entry->layer_start = hello->layer_start;
    entry->layer_end = hello->layer_end;
    entry->has_output = hello->has_output;
    entry->has_hidden = hello->has_hidden;
    entry->ctx_size = hello->ctx_size;
    entry->n_layers = hello->n_layers;
    entry->listen_port = hello->listen_port;
    memcpy(entry->registration_nonce, hello->nonce, sizeof(entry->registration_nonce));
    entry->bulk = bulk;

    pthread_mutex_lock(&state->mu);
    if (state->shutting_down) {
        pthread_mutex_unlock(&state->mu);
        dist_bulk_unref(bulk);
        free(entry);
        return;
    }
    ds4_dist_worker_entry **link = &state->workers;
    while (*link) {
        ds4_dist_worker_entry *old = *link;
        if (strcmp(old->peer_host, peer_host) == 0 &&
            old->model_id == hello->model_id &&
            old->layer_start == hello->layer_start &&
            old->layer_end == hello->layer_end &&
            old->has_output == hello->has_output)
        {
            *link = old->next;
            DIST_COORD_DEBUG(state,
                             "ds4: distributed coordinator: dropped stale worker %s:%s layers=%u:%u%s\n",
                             old->peer_host,
                             old->peer_port,
                             old->layer_start,
                             old->layer_end,
                             old->has_output ? "+output" : "");
            dist_bulk_unref(old->bulk);
            free(old);
            continue;
        }
        link = &old->next;
    }
    entry->next = state->workers;
    state->workers = entry;
    entry->registration = ++state->generation;
    pthread_cond_broadcast(&state->route_changed);
    pthread_mutex_unlock(&state->mu);

    char layer_end[32];
    if (hello->has_output) snprintf(layer_end, sizeof(layer_end), "output");
    else snprintf(layer_end, sizeof(layer_end), "%u", hello->layer_end);
    DIST_COORD_DEBUG(state,
                     "ds4: distributed coordinator: registered worker %s:%s data_port=%u model_id=%u quant=Q%u layers=%u:%s hidden=%u ctx=%u\n",
                     peer_host,
                     peer_port,
                     hello->listen_port,
                     hello->model_id,
                     hello->quant_bits,
                     hello->layer_start,
                     layer_end,
                     hello->has_hidden,
                     hello->ctx_size);
    dist_coordinator_report_plan(state);
}

#ifdef DS4_TEST_HOOKS
static void dist_coordinator_add_worker(
        ds4_dist_coordinator_state *state,
        int fd,
        const char *peer_host,
        const char *peer_port,
        const ds4_dist_hello_fixed *hello,
        const char *model_name,
        ds4_dist_bulk *bulk) {
    dist_coordinator_add_worker_hops(state, fd, peer_host, NULL, peer_port, hello, model_name, bulk);
}
#endif

static int dist_worker_route_cmp(const void *a, const void *b) {
    const ds4_dist_worker_entry *ea = *(const ds4_dist_worker_entry * const *)a;
    const ds4_dist_worker_entry *eb = *(const ds4_dist_worker_entry * const *)b;
    if (ea->layer_start < eb->layer_start) return -1;
    if (ea->layer_start > eb->layer_start) return 1;
    if (ea->has_output != eb->has_output) return ea->has_output ? -1 : 1;
    if (ea->layer_end > eb->layer_end) return -1;
    if (ea->layer_end < eb->layer_end) return 1;
    return 0;
}

static bool dist_worker_route_candidate_ok(
        const ds4_dist_coordinator_state *state,
        const ds4_dist_worker_entry *w,
        uint32_t last) {
    const bool needs_hidden = w->layer_end < last || !w->has_output;
    if (needs_hidden && !w->has_hidden) return false;
    if (w->layer_end >= last && !w->has_output && !state->local_can_output_head) return false;
    return true;
}

static bool dist_route_search_workers(
        const ds4_dist_coordinator_state *state,
        ds4_dist_worker_entry **workers,
        uint32_t n,
        uint32_t next,
        uint32_t last,
        ds4_dist_worker_entry **path,
        uint32_t *path_len,
        uint32_t *missing_layer) {
    bool saw_start = false;
    for (uint32_t i = 0; i < n; i++) {
        ds4_dist_worker_entry *w = workers[i];
        if (w->layer_start < next) continue;
        if (w->layer_start > next) break;
        saw_start = true;
        if (!dist_worker_route_candidate_ok(state, w, last)) continue;

        path[(*path_len)++] = w;
        if (w->layer_end >= last) return true;
        uint32_t child_missing = w->layer_end + 1u;
        if (dist_route_search_workers(state,
                                      workers,
                                      n,
                                      child_missing,
                                      last,
                                      path,
                                      path_len,
                                      &child_missing)) {
            return true;
        }
        if (child_missing > *missing_layer) *missing_layer = child_missing;
        (*path_len)--;
    }
    if (!saw_start && next > *missing_layer) *missing_layer = next;
    return false;
}

#ifdef DS4_TEST_HOOKS
typedef struct {
    uint32_t layer_start;
    uint32_t layer_end;
    int has_output;
} ds4_dist_test_worker;

int ds4_dist_test_plan_route(
        const ds4_dist_test_worker *workers, uint32_t n,
        uint32_t local_start, uint32_t local_end, uint32_t n_layers,
        uint32_t *path, uint32_t *path_len, uint32_t *missing) {
    if (!workers || !path || !path_len || !missing || n == 0 ||
        n_layers < 2u || local_start != 0u) return 0;
    ds4_dist_coordinator_state state;
    memset(&state, 0, sizeof(state));
    state.n_layers = n_layers;
    state.local_start = local_start;
    state.local_end = local_end;
    state.local_can_output_head = true;
    pthread_mutex_init(&state.mu, NULL);

    ds4_dist_worker_entry **arr = calloc(n, sizeof(*arr));
    ds4_dist_worker_entry **pathw = calloc(n, sizeof(*pathw));
    if (!arr || !pathw) {
        free(arr); free(pathw);
        pthread_mutex_destroy(&state.mu);
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        arr[i] = calloc(1, sizeof(*arr[i]));
        if (!arr[i]) {
            for (uint32_t j = 0; j < i; j++) free(arr[j]);
            free(arr); free(pathw);
            pthread_mutex_destroy(&state.mu);
            return 0;
        }
        arr[i]->layer_start = workers[i].layer_start;
        arr[i]->layer_end = workers[i].layer_end;
        arr[i]->has_output = workers[i].has_output;
        arr[i]->has_hidden = 1;
        arr[i]->fd = (int)i;
    }
    qsort(arr, n, sizeof(*arr), dist_worker_route_cmp);

    const uint32_t last = n_layers - 1u;
    uint32_t next = local_end + 1u;
    if (local_end >= last) next = n_layers;
    uint32_t plen = 0;
    uint32_t miss = next;
    bool complete = false;
    if (local_end == last && state.local_can_output_head) {
        complete = true;
    } else {
        complete = dist_route_search_workers(&state, arr, n, next, last,
                                             pathw, &plen, &miss);
    }
    for (uint32_t i = 0; i < plen; i++) path[i] = (uint32_t)pathw[i]->fd;
    *path_len = plen;
    *missing = miss;
    for (uint32_t i = 0; i < n; i++) free(arr[i]);
    free(arr); free(pathw);
    pthread_mutex_destroy(&state.mu);
    return complete ? 1 : 0;
}
#endif

static void dist_coordinator_report_plan(ds4_dist_coordinator_state *state) {
    pthread_mutex_lock(&state->mu);
    uint32_t n = 0;
    for (ds4_dist_worker_entry *it = state->workers; it; it = it->next) n++;
    ds4_dist_worker_entry **workers = n ? calloc(n, sizeof(workers[0])) : NULL;
    ds4_dist_worker_entry **path = n ? calloc(n, sizeof(path[0])) : NULL;
    if ((n && !workers) || (n && !path)) {
        free(workers);
        free(path);
        pthread_mutex_unlock(&state->mu);
        fprintf(stderr, "ds4: distributed coordinator: out of memory building route plan\n");
        return;
    }
    uint32_t i = 0;
    for (ds4_dist_worker_entry *it = state->workers; it; it = it->next) workers[i++] = it;
    if (n > 1u) qsort(workers, n, sizeof(workers[0]), dist_worker_route_cmp);

    const uint32_t last = state->n_layers - 1u;
    bool complete = state->local_start == 0;
    bool has_output = state->local_end == last &&
                      (state->local_has_output || state->local_can_output_head);
    uint32_t next = state->local_end + 1u;
    if (state->local_end >= last) next = state->n_layers;
    uint32_t path_len = 0;
    uint32_t missing = next;
    if (complete && !has_output) {
        complete = dist_route_search_workers(state,
                                             workers,
                                             n,
                                             next,
                                             last,
                                             path,
                                             &path_len,
                                             &missing);
        if (complete && path_len != 0) {
            ds4_dist_worker_entry *final = path[path_len - 1u];
            has_output = final->has_output || state->local_can_output_head;
            next = state->n_layers;
        }
    }

    char plan[1024];
    size_t used = 0;
    char local_end[32];
    if (state->local_has_output) snprintf(local_end, sizeof(local_end), "output");
    else snprintf(local_end, sizeof(local_end), "%u", state->local_end);
    used += (size_t)snprintf(plan + used, used < sizeof(plan) ? sizeof(plan) - used : 0,
                             "local %u:%s",
                             state->local_start,
                             local_end);
    for (i = 0; i < path_len; i++) {
        ds4_dist_worker_entry *w = path[i];
        if (used < sizeof(plan)) {
            char end[32], host[NI_MAXHOST];
            if (w->has_output) snprintf(end, sizeof(end), "output");
            else snprintf(end, sizeof(end), "%u", w->layer_end);
            dist_route_hop_host(path, i, host, sizeof(host));
            used += (size_t)snprintf(plan + used, sizeof(plan) - used,
                                     " -> %s:%u Q%u %u:%s",
                                     host,
                                     w->listen_port,
                                     w->quant_bits,
                                     w->layer_start,
                                     end);
        }
    }
    if (complete && path_len != 0 &&
        !path[path_len - 1u]->has_output && state->local_can_output_head &&
        used < sizeof(plan)) {
        used += (size_t)snprintf(plan + used, sizeof(plan) - used,
                                 " -> local output");
    }
    if (complete && path_len == 0 &&
        state->local_end == last && !state->local_has_output &&
        state->local_can_output_head && used < sizeof(plan)) {
        used += (size_t)snprintf(plan + used, sizeof(plan) - used,
                                 " -> local output");
    }
    complete = complete && has_output && next == state->n_layers;
    pthread_mutex_unlock(&state->mu);

    if (complete) {
        fprintf(stderr, "ds4: distributed coordinator: complete route ready: %s\n", plan);
        ds4_status_move(DS4_STATUS_SERVING);
    } else {
        fprintf(stderr, "ds4: distributed coordinator: route incomplete; next needed layer %u\n", missing);
        ds4_status_move(DS4_STATUS_ROUTING);
    }
    free(path);
    free(workers);
}

static void dist_route_plan_free(ds4_dist_route_plan *plan) {
    if (!plan) return;
    for (uint32_t i = 0; i < plan->count; i++) {
        if (plan->entry[i].fd >= 0) close(plan->entry[i].fd);
        dist_bulk_unref(plan->entry[i].bulk);
    }
    free(plan->entry);
    free(plan->blob);
    memset(plan, 0, sizeof(*plan));
}

static void dist_coordinator_retire_worker(ds4_dist_coordinator_state *state, uint64_t registration) {
    pthread_mutex_lock(&state->mu);
    ds4_dist_worker_entry **link = &state->workers;
    while (*link && (*link)->registration != registration) link = &(*link)->next;
    ds4_dist_worker_entry *worker = *link;
    if (worker) {
        *link = worker->next;
        shutdown(worker->fd, SHUT_RDWR);
        state->generation++;
        pthread_cond_broadcast(&state->route_changed);
    }
    pthread_mutex_unlock(&state->mu);
    if (!worker) return;

    fprintf(stderr, "ds4: distributed coordinator: worker %s:%s layers %u:%u%s left the route: "
                    "its part of the route failed\n",
            worker->peer_host, worker->peer_port, worker->layer_start, worker->layer_end,
            worker->has_output ? "+output" : "");
    dist_bulk_unref(worker->bulk);
    free(worker);
    dist_coordinator_report_plan(state);
}

static bool dist_route_plan_append_blob(
        ds4_dist_route_plan *plan,
        const ds4_dist_route_entry *entry,
        char *err,
        size_t errlen) {
    const size_t host_len = strlen(entry->host);
    if (host_len == 0 || host_len >= NI_MAXHOST) {
        if (errlen) snprintf(err, errlen, "invalid route host");
        return false;
    }
    const uint64_t add = sizeof(ds4_dist_route_fixed) + host_len;
    if (add > UINT32_MAX || plan->blob_bytes > UINT32_MAX - (uint32_t)add) {
        if (errlen) snprintf(err, errlen, "route payload is too large");
        return false;
    }
    uint32_t old_bytes = plan->blob_bytes;
    uint32_t new_bytes = old_bytes + (uint32_t)add;
    void *new_blob = realloc(plan->blob, new_bytes);
    if (!new_blob) {
        if (errlen) snprintf(err, errlen, "out of memory building route payload");
        return false;
    }
    plan->blob = new_blob;
    uint8_t *p = (uint8_t *)plan->blob + old_bytes;
    ds4_dist_route_fixed fixed = {
        (uint32_t)host_len,
        entry->port,
        entry->layer_start,
        entry->layer_end,
        entry->flags,
    };
    dist_route_to_wire(&fixed);
    memcpy(p, &fixed, sizeof(fixed));
    memcpy(p + sizeof(fixed), entry->host, host_len);
    plan->blob_bytes = new_bytes;
    return true;
}

static bool dist_route_plan_append_return_upstream(
        ds4_dist_route_plan *plan,
        char *err,
        size_t errlen) {
    const uint64_t add = sizeof(ds4_dist_route_return_fixed);
    if (plan->blob_bytes > UINT32_MAX - (uint32_t)add) {
        if (errlen) snprintf(err, errlen, "route payload is too large");
        return false;
    }
    const uint32_t old_bytes = plan->blob_bytes;
    const uint32_t new_bytes = old_bytes + (uint32_t)add;
    void *new_blob = realloc(plan->blob, new_bytes);
    if (!new_blob) {
        if (errlen) snprintf(err, errlen, "out of memory building route payload");
        return false;
    }
    plan->blob = new_blob;
    ds4_dist_route_return_fixed fixed = {
        DS4_DIST_ROUTE_RETURN_UPSTREAM,
        0,
        0,
    };
    dist_route_return_to_wire(&fixed);
    memcpy((uint8_t *)plan->blob + old_bytes, &fixed, sizeof(fixed));
    plan->blob_bytes = new_bytes;
    return true;
}

static bool dist_coordinator_select_route_locked(
        const ds4_dist_coordinator_state *state,
        ds4_dist_worker_entry ***selected,
        uint32_t *count,
        bool *incomplete,
        char *err,
        size_t errlen) {
    *selected = NULL;
    *count = 0;
    *incomplete = false;
    if (state->shutting_down) {
        if (errlen) snprintf(err, errlen, "distributed coordinator is shutting down");
        return false;
    }
    const uint32_t last = state->n_layers - 1u;
    if (state->local_start != 0) {
        if (errlen) snprintf(err, errlen, "coordinator route does not start at layer 0");
        return false;
    }
    if (state->local_end == last &&
        (state->local_has_output || state->local_can_output_head)) return true;

    uint32_t n = 0;
    for (ds4_dist_worker_entry *it = state->workers; it; it = it->next) n++;
    ds4_dist_worker_entry **workers = n ? calloc(n, sizeof(workers[0])) : NULL;
    ds4_dist_worker_entry **path = n ? calloc(n, sizeof(path[0])) : NULL;
    if ((n && !workers) || (n && !path)) {
        free(workers);
        free(path);
        if (errlen) snprintf(err, errlen, "out of memory building route");
        return false;
    }
    uint32_t i = 0;
    for (ds4_dist_worker_entry *it = state->workers; it; it = it->next) workers[i++] = it;
    if (n > 1u) qsort(workers, n, sizeof(workers[0]), dist_worker_route_cmp);
    const uint32_t next = state->local_end + 1u;
    uint32_t missing = next;
    const bool complete = dist_route_search_workers(state, workers, n, next, last, path, count, &missing);
    free(workers);
    if (!complete) {
        free(path);
        *incomplete = true;
        if (errlen) snprintf(err, errlen, "distributed route incomplete: missing layer %u", missing);
        return false;
    }
    *selected = path;
    return true;
}

static bool dist_coordinator_build_route_plan(
        ds4_dist_coordinator_state *state,
        ds4_dist_route_plan *plan,
        uint64_t *generation,
        bool *incomplete,
        char *err,
        size_t errlen) {
    memset(plan, 0, sizeof(*plan));
    if (generation) *generation = 0;
    if (incomplete) *incomplete = false;

    ds4_dist_worker_entry **path;
    uint32_t path_len;
    bool missing;
    pthread_mutex_lock(&state->mu);
    if (!dist_coordinator_select_route_locked(state, &path, &path_len, &missing, err, errlen)) {
        if (incomplete) *incomplete = missing;
        if (generation && missing) *generation = state->generation;
        pthread_mutex_unlock(&state->mu);
        return false;
    }

    for (uint32_t i = 0; i < path_len; i++) {
        ds4_dist_worker_entry *w = path[i];
        ds4_dist_route_entry entry;
        memset(&entry, 0, sizeof(entry));
        entry.fd = -1;
        dist_route_hop_host(path, i, entry.host, sizeof(entry.host));
        entry.registration = w->registration;
        memcpy(entry.registration_nonce, w->registration_nonce, sizeof(entry.registration_nonce));
        entry.port = w->listen_port;
        entry.layer_start = w->layer_start;
        entry.layer_end = w->layer_end;
        entry.flags = w->has_output ? DS4_DIST_ROUTE_F_OUTPUT_LOGITS : 0u;
        if (state->use_control_for_work && plan->count == 0) {
            entry.fd = dup(w->fd);
            if (entry.fd < 0) {
                pthread_mutex_unlock(&state->mu);
                free(path);
                dist_route_plan_free(plan);
                if (errlen) snprintf(err, errlen, "failed to duplicate first-hop worker connection: %s", strerror(errno));
                return false;
            }
            dist_set_socket_low_latency(entry.fd);
            entry.bulk = dist_bulk_ref(w->bulk);
        }

        ds4_dist_route_entry *new_entries = realloc(plan->entry, (size_t)(plan->count + 1u) * sizeof(plan->entry[0]));
        if (!new_entries) {
            pthread_mutex_unlock(&state->mu);
            free(path);
            if (entry.fd >= 0) close(entry.fd);
            dist_bulk_unref(entry.bulk);
            dist_route_plan_free(plan);
            if (errlen) snprintf(err, errlen, "out of memory building route entries");
            return false;
        }
        plan->entry = new_entries;
        plan->entry[plan->count++] = entry;
        if (!dist_route_plan_append_blob(plan, &entry, err, errlen)) {
            pthread_mutex_unlock(&state->mu);
            free(path);
            dist_route_plan_free(plan);
            return false;
        }
    }
    if (generation) *generation = state->generation;
    pthread_mutex_unlock(&state->mu);
    free(path);
    if (plan->count != 0 && !dist_route_plan_append_return_upstream(plan, err, errlen)) {
        dist_route_plan_free(plan);
        return false;
    }
    return true;
}

static int dist_logits_argmax(const float *logits, int n_vocab) {
    int best = 0;
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static bool dist_coordinator_ensure_route(
        ds4_dist_coordinator_state *state,
        ds4_dist_route_plan *plan,
        uint64_t *generation,
        char *err,
        size_t errlen) {
    return dist_coordinator_build_route_plan(state, plan, generation, NULL, err, errlen);
}

static bool dist_coordinator_wait_for_route(
        ds4_dist_coordinator_state *state, ds4_dist_route_plan *plan, uint64_t *generation,
        char *err, size_t errlen) {
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += DS4_DIST_RECONNECT_WAIT_SEC;
    for (;;) {
        bool incomplete;
        if (dist_coordinator_build_route_plan(state, plan, generation, &incomplete, err, errlen)) return true;
        if (!incomplete) return false;
#ifdef DS4_TEST_HOOKS
        if (dist_test_reconnect_wait) dist_test_reconnect_wait(state);
#endif
        pthread_mutex_lock(&state->mu);
        int wait_rc = 0;
        while (!state->shutting_down && state->generation == *generation && wait_rc == 0)
            wait_rc = pthread_cond_timedwait(&state->route_changed, &state->mu, &deadline);
        const bool shutting_down = state->shutting_down;
        pthread_mutex_unlock(&state->mu);
        if (shutting_down) {
            if (errlen) snprintf(err, errlen, "distributed coordinator is shutting down");
            return false;
        }
        if (wait_rc != 0) return false;
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        if (now.tv_sec > deadline.tv_sec ||
            (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) return false;
    }
}

static int dist_recv_result_frame(
        int fd,
        const ds4_dist_coordinator_state *state,
        ds4_dist_coordinator_state *hops_into,
        const uint64_t *want,
        uint64_t *answered,
        uint32_t *kind,
        uint64_t *result_hash,
        void **payload,
        uint32_t *payload_bytes,
        char *err,
        size_t errlen) {
    *payload = NULL;
    *payload_bytes = 0;
    *kind = 0;
    if (result_hash) *result_hash = 0;

    uint32_t type = 0, bytes = 0;
    int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
    if (rc <= 0) {
        if (rc == 0 && errlen) snprintf(err, errlen, "distributed worker closed connection");
        return 1;
    }
    if (type != DS4_DIST_MSG_RESULT || bytes < sizeof(ds4_dist_result_fixed)) {
        dist_discard_bytes(fd, bytes);
        if (errlen) snprintf(err, errlen, "distributed worker returned invalid frame");
        return 1;
    }

    ds4_dist_result_fixed result;
    rc = dist_read_full(fd, &result, sizeof(result));
    if (rc <= 0) {
        if (errlen) snprintf(err, errlen, "failed to read distributed result");
        return 1;
    }
    dist_result_from_wire(&result);
    const uint64_t got_request = dist_u64_from_halves(result.request_hi, result.request_lo);
    const uint64_t got_hash = dist_u64_from_halves(result.result_hash_hi,
                                                  result.result_hash_lo);
    const uint32_t body_bytes = bytes - (uint32_t)sizeof(result);
    if (result.telemetry_bytes % (uint32_t)sizeof(ds4_dist_telemetry_fixed) != 0 ||
        result.telemetry_count != result.telemetry_bytes / (uint32_t)sizeof(ds4_dist_telemetry_fixed) ||
        result.telemetry_bytes > body_bytes ||
        result.payload_bytes != body_bytes - result.telemetry_bytes) {
        dist_discard_bytes(fd, body_bytes);
        if (errlen) snprintf(err, errlen, "distributed result telemetry metadata mismatch");
        return 1;
    }
    if (answered) *answered = got_request;
    if (want && got_request != *want) {
        dist_discard_bytes(fd, bytes - (uint32_t)sizeof(result));
        if (errlen) snprintf(err, errlen, "distributed result metadata mismatch");
        return 1;
    }

    if (result.telemetry_bytes != 0) {
        if (dist_coordinator_debug_enabled(state) || hops_into) {
            ds4_dist_telemetry_fixed *telemetry = malloc(result.telemetry_bytes);
            if (!telemetry) {
                dist_discard_bytes(fd, result.telemetry_bytes);
                if (errlen) snprintf(err, errlen, "out of memory reading distributed telemetry");
                return 1;
            }
            rc = dist_read_full(fd, telemetry, result.telemetry_bytes);
            if (rc <= 0) {
                free(telemetry);
                if (errlen) snprintf(err, errlen, "failed to read distributed result telemetry");
                return 1;
            }
            if (hops_into) hops_into->hop_count = 0;
            for (uint32_t i = 0; i < result.telemetry_count; i++) {
                dist_telemetry_from_wire(&telemetry[i]);
                if (hops_into && hops_into->hop_count < DIST_RATE_STAGES) {
                    hops_into->hop_start[hops_into->hop_count] = telemetry[i].layer_start;
                    hops_into->hop_eval_usec[hops_into->hop_count++] = telemetry[i].eval_usec;
                }
                DIST_COORD_DEBUG(state,
                                 "ds4: distributed telemetry: request=%llu hop=%u layers=%u:%u route=%u pos=%u tokens=%u eval=%.3fms downstream_wait=%.3fms forward_send=%.3fms input=%.2fMiB output=%.2fMiB\n",
                                 (unsigned long long)got_request,
                                 i,
                                 telemetry[i].layer_start,
                                 telemetry[i].layer_end,
                                 telemetry[i].route_index,
                                 telemetry[i].pos0,
                                 telemetry[i].n_tokens,
                                 (double)telemetry[i].eval_usec / 1000.0,
                                 (double)telemetry[i].downstream_wait_usec / 1000.0,
                                 (double)telemetry[i].forward_send_usec / 1000.0,
                                 (double)telemetry[i].input_bytes / (1024.0 * 1024.0),
                                 (double)telemetry[i].output_bytes / (1024.0 * 1024.0));
            }
            free(telemetry);
        } else if (dist_discard_bytes(fd, result.telemetry_bytes) <= 0) {
            if (errlen) snprintf(err, errlen, "failed to read distributed result telemetry");
            return 1;
        }
    }

    void *buf = NULL;
    if (result.payload_bytes != 0) {
        buf = malloc(result.payload_bytes);
        if (!buf) {
            dist_discard_bytes(fd, result.payload_bytes);
            if (errlen) snprintf(err, errlen, "out of memory reading distributed result");
            return 1;
        }
        rc = dist_read_full(fd, buf, result.payload_bytes);
        if (rc <= 0) {
            free(buf);
            if (errlen) snprintf(err, errlen, "failed to read distributed result payload");
            return 1;
        }
    }

    if (result.status != 0) {
        if (errlen) {
            if (buf && result.payload_bytes) {
                size_t n = result.payload_bytes < errlen - 1 ? result.payload_bytes : errlen - 1;
                memcpy(err, buf, n);
                err[n] = '\0';
            } else {
                snprintf(err, errlen, "distributed worker returned an error");
            }
        }
        free(buf);
        return DS4_DIST_RECV_REMOTE_ERROR;
    }

    if (result.result_kind == DS4_DIST_RESULT_HIDDEN_STATE && result.payload_bytes != 0) {
        float *decoded = NULL;
        uint32_t decoded_bytes = 0;
        bool uses_wire = false;
        if (dist_decode_activation_payload(buf,
                                           result.payload_bits,
                                           result.payload_bytes,
                                           &decoded,
                                           &decoded_bytes,
                                           &uses_wire,
                                           err,
                                           errlen) != 0) {
            free(buf);
            return 1;
        }
        if (!uses_wire) {
            free(buf);
            buf = decoded;
        }
        result.payload_bytes = decoded_bytes;
    }

    *kind = result.result_kind;
    if (result_hash) *result_hash = got_hash;
    *payload = buf;
    *payload_bytes = result.payload_bytes;
    return 0;
}

static int dist_recv_result_alloc(
        int fd,
        const ds4_dist_coordinator_state *state,
        ds4_dist_coordinator_state *hops_into,
        uint64_t request_id,
        uint32_t *kind,
        uint64_t *result_hash,
        void **payload,
        uint32_t *payload_bytes,
        char *err,
        size_t errlen) {
    return dist_recv_result_frame(fd, state, hops_into, &request_id, NULL, kind, result_hash, payload,
                                  payload_bytes, err, errlen);
}

static bool dist_span_head_last(const ds4_dist_route_plan *plan) {
    return plan && plan->count >= 1u &&
           (plan->entry[plan->count - 1u].flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0;
}

static bool dist_span_wants_captures(
        const ds4_dist_coordinator_state *state,
        const ds4_dist_route_plan *plan,
        const ds4_session *session) {
    (void)state;
#ifdef DS4_TEST_HOOKS
    if (dist_test_capture_ring) return dist_span_head_last(plan);
#endif
    return dist_span_head_last(plan) && ds4_session_dflash_ready(session) &&
           (plan->count == 1u || ds4_session_dflash_every_stage(session));
}

static bool dist_span_wants_drafts(
        const ds4_dist_coordinator_state *state,
        const ds4_dist_route_plan *plan,
        const ds4_session *session) {
    (void)state;
    return dist_span_head_last(plan) && ds4_session_stage_spec_ready(session);
}

static int64_t dist_drafts_tail_parse(const void *payload, uint64_t payload_bytes, uint64_t off,
                                      int *drafts, uint32_t *n_drafts) {
    if (n_drafts) *n_drafts = 0;
    if (off + sizeof(uint32_t) > payload_bytes) return -1;
    uint32_t n_wire = 0;
    memcpy(&n_wire, (const char *)payload + off, sizeof(n_wire));
    const uint32_t n = ntohl(n_wire);
    if (n > DS4_SPEC_PIPE_MAX_DRAFTS ||
        off + sizeof(uint32_t) + (uint64_t)n * sizeof(uint32_t) > payload_bytes) return -1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = 0;
        memcpy(&v, (const char *)payload + off + sizeof(uint32_t) + (uint64_t)i * sizeof(uint32_t), sizeof(v));
        if (drafts) drafts[i] = (int)ntohl(v);
    }
    if (n_drafts) *n_drafts = n;
    return (int64_t)(sizeof(uint32_t) + (uint64_t)n * sizeof(uint32_t));
}

static int dist_coordinator_send_remote_work_on_fd(
        ds4_dist_coordinator_state *state,
        const ds4_dist_route_plan *plan,
        int fd,
        const int *tokens,
        uint32_t n_tokens,
        uint32_t pos0,
        uint64_t session_id,
        uint64_t request_id,
        uint64_t prefix_hash,
        uint64_t result_hash,
        bool reset_session,
        bool ack_only,
        uint32_t extra_flags,
        const float *hidden_hc,
        uint32_t hidden_hc_bytes,
        const int *draws_words,
        uint32_t n_draws_words,
        ds4_dist_images images,
        char *err,
        size_t errlen) {
    if (request_id == 0 || request_id >= DS4_DIST_LEGACY_SNAPSHOT_ID) {
        if (errlen) snprintf(err, errlen, "distributed WORK request ID is out of range");
        return 1;
    }
    if (plan->count == 0) {
        if (errlen) snprintf(err, errlen, "distributed route has no remote worker");
        return 1;
    }
    const ds4_dist_route_entry *first = &plan->entry[0];

    ds4_dist_work_fixed work;
    memset(&work, 0, sizeof(work));
    work.model_id = state->model_id;
    dist_u64_to_halves(session_id, &work.session_hi, &work.session_lo);
    dist_u64_to_halves(request_id, &work.request_hi, &work.request_lo);
    dist_u64_to_halves(prefix_hash, &work.prefix_hash_hi, &work.prefix_hash_lo);
    dist_u64_to_halves(result_hash, &work.result_hash_hi, &work.result_hash_lo);
    work.pos0 = pos0;
    work.n_tokens = n_tokens;
    work.layer_start = first->layer_start;
    work.layer_end = first->layer_end;
    work.flags = DS4_DIST_WORK_F_INPUT_HC | extra_flags;
    if (reset_session) work.flags |= DS4_DIST_WORK_F_RESET_SESSION;
    if (ack_only) work.flags |= DS4_DIST_WORK_F_ACK_ONLY;
    if ((state->prefilling || n_tokens > 1u) && dist_keep_frontier(state, pos0 + n_tokens))
        work.flags |= DS4_DIST_WORK_F_KEEP_SHARD;
    if ((first->flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0) {
        work.flags |= DS4_DIST_WORK_F_OUTPUT_LOGITS;
    }
    uint32_t wire_hidden_hc_bytes = 0;
    if (!dist_activation_wire_bytes_from_f32_bytes(state->activation_bits,
                                                   hidden_hc_bytes,
                                                   &wire_hidden_hc_bytes)) {
        if (errlen) snprintf(err, errlen, "invalid distributed hidden-state size");
        return 1;
    }
    work.token_bytes = (n_tokens + n_draws_words) * sizeof(uint32_t);
    int words[DS4_SPEC_PIPE_MAX_DRAFTS + 1u + DS4_SPEC_DRAWS_WORDS_MAX];
    const int *send_tokens = tokens;
    if (n_draws_words) {
        if (n_tokens > DS4_SPEC_PIPE_MAX_DRAFTS + 1u || n_draws_words > DS4_SPEC_DRAWS_WORDS_MAX) {
            if (errlen) snprintf(err, errlen, "a sampled verify of %u rows is too long", n_tokens);
            return 1;
        }
        memcpy(words, tokens, (size_t)n_tokens * sizeof(words[0]));
        memcpy(words + n_tokens, draws_words, (size_t)n_draws_words * sizeof(words[0]));
        send_tokens = words;
        work.flags |= DS4_DIST_WORK_F_SAMPLED;
    }
    work.input_hc_bytes = wire_hidden_hc_bytes;
    work.input_hc_bits = state->activation_bits;
    work.route_count = plan->count;
    work.route_index = 0;
    work.route_bytes = plan->blob_bytes;

    if (dist_send_work_frame(fd, fd == first->fd ? first->bulk : NULL, &work, send_tokens, hidden_hc,
                             plan->blob, images) != 0) {
        if (errlen) snprintf(err, errlen, "failed to send distributed work");
        return 1;
    }
    return 0;
}

static uint64_t dist_remote_capture_row_bytes(ds4_session *session) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_capture_ring) return sizeof(float);
#endif
    return (uint64_t)ds4_session_dflash_capture_row_values(session, false) * sizeof(float);
}

static int dist_commit_span_captures(ds4_session *session, uint32_t pos, uint32_t rows,
                                     const float *remote, uint64_t remote_bytes) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_commit_captures) return dist_test_commit_captures(session, pos, rows, remote);
#endif
    const bool hold = rows == 1u && ds4_session_dflash_rows_move(session);
    const uint32_t row0 = hold ? ds4_session_dflash_row(session, pos) : 0u;
    if (remote_bytes && ds4_session_dflash_remote_captures_apply(session, row0, rows, remote) != 0)
        return 1;
    const int rc = hold ? ds4_session_dflash_hold(session, pos, row0)
                        : ds4_session_dflash_ring_commit(session, pos, rows);
    if (rc == 0 && ds4_restore_diag_request_active())
        ds4_session_dflash_diag_capture(session, pos, row0, rows);
    return rc;
}

static int dist_coordinator_plain_result(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        uint32_t n_tokens,
        uint32_t pos0,
        uint64_t request_id,
        uint64_t expected_result_hash,
        bool captures,
        bool draft,
        int *drafts,
        uint32_t *n_drafts,
        uint32_t hidden_hc_bytes,
        uint32_t kind,
        uint64_t result_hash,
        void *payload,
        uint32_t payload_bytes,
        bool profile,
        bool plain,
        double total_t0,
        float *logits,
        char *err,
        size_t errlen) {
    const uint32_t logits_bytes = (uint32_t)((uint64_t)ds4_engine_vocab_size(state->engine) * sizeof(float));
    const uint64_t capture_row_bytes = captures ? dist_remote_capture_row_bytes(session) : 0u;
    if (result_hash != expected_result_hash) {
        free(payload);
        if (errlen) snprintf(err, errlen, "distributed result prefix hash mismatch");
        return 1;
    }

    const uint64_t captures_bytes = (uint64_t)n_tokens * capture_row_bytes;
    const int64_t tail = draft && kind == DS4_DIST_RESULT_LOGITS
        ? dist_drafts_tail_parse(payload, payload_bytes, logits_bytes + captures_bytes, drafts, n_drafts)
        : 0;
    if (kind == DS4_DIST_RESULT_LOGITS && tail >= 0 &&
        payload_bytes == logits_bytes + captures_bytes + (uint64_t)tail) {
        const double copy_t0 = profile ? dist_now_sec() : 0.0;
        memcpy(logits, payload, logits_bytes);
        if (captures && dist_commit_span_captures(session, pos0, n_tokens,
                (const float *)((const char *)payload + logits_bytes), captures_bytes) != 0) {
            free(payload);
            if (errlen) snprintf(err, errlen, "committing the span's DFlash captures failed");
            return DS4_DIST_LOCAL_EVAL_ERROR;
        }
        free(payload);
        if (profile) {
            const double copy_t1 = dist_now_sec();
            fprintf(stderr,
                    "ds4: dist decode profile: remote request=%llu copy_logits=%.3fms total=%.3fms\n",
                    (unsigned long long)request_id,
                    (copy_t1 - copy_t0) * 1000.0,
                    (copy_t1 - total_t0) * 1000.0);
        }
        if (plain)
            ds4_dist_profile_add("coordinator", "head", (dist_now_sec() - copy_t0) * 1000.0);
        return 0;
    }
    if (kind == DS4_DIST_RESULT_HIDDEN_STATE && !captures) {
        if (payload_bytes != hidden_hc_bytes) {
            free(payload);
            if (errlen) snprintf(err, errlen, "distributed route returned invalid hidden-state size");
            return 1;
        }
        const double head_t0 = profile ? dist_now_sec() : 0.0;
        int head_rc = ds4_session_eval_output_head_from_hc(session,
                                                           payload,
                                                           n_tokens,
                                                           logits,
                                                           err,
                                                           errlen);
        free(payload);
        if (profile) {
            const double head_t1 = dist_now_sec();
            fprintf(stderr,
                    "ds4: dist decode profile: remote request=%llu output_head=%.3fms total=%.3fms rc=%d\n",
                    (unsigned long long)request_id,
                    (head_t1 - head_t0) * 1000.0,
                    (head_t1 - total_t0) * 1000.0,
                    head_rc);
        }
        if (plain)
            ds4_dist_profile_add("coordinator", "head", (dist_now_sec() - head_t0) * 1000.0);
        return head_rc;
    }
    free(payload);
    if (errlen) snprintf(err, errlen, "%s",
                         captures ? "distributed capture span did not return valid logits and captures"
                                  : "distributed route did not return logits or hidden-state");
    return 1;
}

static int dist_coordinator_eval_remote_on_fd(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        const ds4_dist_route_plan *plan,
        int fd,
        const int *tokens,
        uint32_t n_tokens,
        uint32_t pos0,
        uint64_t session_id,
        uint64_t request_id,
        uint64_t prefix_hash,
        uint64_t expected_result_hash,
        bool reset_session,
        bool captures,
        bool verify,
        uint32_t *keep_out,
        bool draft,
        int *drafts,
        uint32_t *n_drafts,
        bool *drafts_follow,
        const float *hidden_hc,
        uint32_t hidden_hc_bytes,
        const int *draws_words,
        uint32_t n_draws_words,
        int *replacement_out,
        float *logits,
        char *err,
        size_t errlen) {
    if (replacement_out) *replacement_out = -1;
    const bool profile = dist_decode_profile_enabled() && (n_tokens == 1 || verify);
    const bool plain = profile && n_tokens == 1 && !verify;
    if (drafts_follow) *drafts_follow = false;
    const double total_t0 = profile ? dist_now_sec() : 0.0;
    const double send_t0 = profile ? dist_now_sec() : 0.0;
    if (n_drafts) *n_drafts = 0;
    const uint32_t extra_flags = (captures ? DS4_DIST_WORK_F_CAPTURES : 0u) |
                                 (verify ? DS4_DIST_WORK_F_VERIFY : 0u) |
                                 (draft ? DS4_DIST_WORK_F_DRAFT : 0u);
    int rc = dist_coordinator_send_remote_work_on_fd(state,
                                                     plan,
                                                     fd,
                                                     tokens,
                                                     n_tokens,
                                                     pos0,
                                                     session_id,
                                                     request_id,
                                                     prefix_hash,
                                                     expected_result_hash,
                                                     reset_session,
                                                     false,
                                                     extra_flags,
                                                     hidden_hc,
                                                     hidden_hc_bytes,
                                                     verify ? draws_words : NULL,
                                                     verify ? n_draws_words : 0u,
                                                     dist_stage_images(session),
                                                     err,
                                                     errlen);
    const double send_t1 = profile ? dist_now_sec() : 0.0;
    uint32_t kind = 0, payload_bytes = 0;
    uint64_t result_hash = 0;
    void *payload = NULL;
    const bool settled = rc != 0 || ds4_session_dflash_room(session, pos0 + n_tokens) == 0;
    if (rc == 0 && settled && n_tokens == 1u && !verify && ds4_session_spec_shadow_due(session)) {
        state->overlap_fn = NULL;
        ds4_session_spec_shadow(session, tokens[0], pos0);
    }
    if (rc == 0 && state->overlap_fn) {
        void (*fn)(void *) = state->overlap_fn;
        state->overlap_fn = NULL;
        fn(state->overlap_ud);
    }
    if (rc == 0) {
        const double recv_t0 = profile ? dist_now_sec() : 0.0;
        ds4_gpu_pipeline_keepalive_idle(1);
        state->hop_count = 0;
        rc = dist_recv_result_alloc(fd,
                                    state,
                                    state,
                                    request_id,
                                    &kind,
                                    &result_hash,
                                    &payload,
                                    &payload_bytes,
                                    err,
                                    errlen);
        ds4_gpu_pipeline_keepalive_idle(0);
        const double recv_t1 = profile ? dist_now_sec() : 0.0;
        if (profile) {
            fprintf(stderr,
                    "ds4: dist decode profile: remote request=%llu pos=%u send=%.3fms wait_result=%.3fms kind=%u payload=%.2fMiB\n",
                    (unsigned long long)request_id,
                    pos0,
                    (send_t1 - send_t0) * 1000.0,
                    (recv_t1 - recv_t0) * 1000.0,
                    kind,
                    (double)payload_bytes / (1024.0 * 1024.0));
        }
        if (plain) {
            ds4_dist_profile_add("coordinator", "send", (send_t1 - send_t0) * 1000.0);
            ds4_dist_profile_add("coordinator", "wait", (recv_t1 - recv_t0) * 1000.0);
        }
    }
    if (rc == 0 && !settled) {
        free(payload);
        if (errlen) snprintf(err, errlen, "committing the held DFlash rows failed");
        return 1;
    }
    if (rc != 0) return rc;
    const uint32_t logits_bytes = (uint32_t)((uint64_t)ds4_engine_vocab_size(state->engine) * sizeof(float));
    const uint64_t capture_row_bytes =
        captures ? (uint64_t)ds4_session_dflash_capture_row_values(session, false) * sizeof(float) : 0u;
    if (verify) {
        if (kind != DS4_DIST_RESULT_VERDICT || payload_bytes < sizeof(uint32_t) + logits_bytes) {
            free(payload);
            if (errlen) snprintf(err, errlen, "distributed verify did not return a verdict");
            return 1;
        }
        uint32_t keep_wire = 0;
        memcpy(&keep_wire, payload, sizeof(keep_wire));
        const uint32_t keep = dist_verdict_keep(ntohl(keep_wire));
        if (replacement_out && n_draws_words) *replacement_out = dist_verdict_replacement(ntohl(keep_wire));
        const uint64_t verdict_bytes = sizeof(uint32_t) + logits_bytes + (uint64_t)keep * capture_row_bytes;
        const bool follow = draft && payload_bytes == verdict_bytes;
        if (drafts_follow) *drafts_follow = follow;
        const int64_t tail = draft && !follow ? dist_drafts_tail_parse(payload, payload_bytes, verdict_bytes,
                                                                       drafts, n_drafts) : 0;
        if (keep < 1u || keep > n_tokens || tail < 0 ||
            payload_bytes != verdict_bytes + (uint64_t)tail) {
            free(payload);
            if (errlen) snprintf(err, errlen, "distributed verdict kept %u of %u rows with %u bytes", keep, n_tokens, payload_bytes);
            return 1;
        }
        if (result_hash != dist_token_hash_update_span(prefix_hash, tokens, keep)) {
            free(payload);
            if (errlen) snprintf(err, errlen, "distributed verdict prefix hash mismatch");
            return 1;
        }
        memcpy(logits, (const char *)payload + sizeof(uint32_t), logits_bytes);
        if (capture_row_bytes != 0 &&
            ds4_session_dflash_remote_captures_apply(session, 0u, keep,
                (const float *)((const char *)payload + sizeof(uint32_t) + logits_bytes)) != 0) {
            free(payload);
            if (errlen) snprintf(err, errlen, "applying the stage's DFlash captures failed");
            return 1;
        }
        free(payload);
        if (keep_out) *keep_out = keep;
        if (ds4_restore_diag_request_active())
            ds4_restore_diag_note("\"kind\":\"verifyWire\",\"session\":\"%016llx\",\"transfer\":\"%016llx\","
                                  "\"pos\":%u,\"rows\":%u,\"kept\":%u,\"hash\":\"%016llx\"",
                                  (unsigned long long)session_id, (unsigned long long)request_id,
                                  pos0, n_tokens, keep, (unsigned long long)result_hash);
        return 0;
    }
    return dist_coordinator_plain_result(state, session, n_tokens, pos0, request_id, expected_result_hash,
                                         captures, draft, drafts, n_drafts, hidden_hc_bytes, kind, result_hash,
                                         payload, payload_bytes, profile, plain, total_t0, logits, err, errlen);
}

#define DIST_OVERLAP_NGRAM_MAX 4
#define DIST_OVERLAP_SCAN 65536

static void dist_stage_rate_note(ds4_dist_coordinator_state *state, const ds4_dist_route_plan *plan,
                                 double local_ms, uint32_t rows) {
    if (!plan || plan->count == 0u || plan->count > DIST_RATE_STAGES || !(local_ms > 0.0)) return;
    double remote[DIST_RATE_STAGES];
    for (uint32_t i = 0; i < plan->count; i++) {
        remote[i] = 0.0;
        for (uint32_t h = 0; h < state->hop_count; h++)
            if (state->hop_start[h] == plan->entry[i].layer_start) remote[i] = (double)state->hop_eval_usec[h] / 1000.0;
        if (!(remote[i] > 0.0)) return;
    }
    state->rate_local_ms += local_ms;
    for (uint32_t i = 0; i < plan->count; i++) state->rate_remote_ms[i] += remote[i];
    state->rate_rows += rows;
    if (++state->rate_spans < 64u) return;
    char line[1600];
    size_t at = (size_t)snprintf(line, sizeof(line), "ds4: pipeline stages: layers %u:%u %.4f ms a layer",
                                 state->local_start, state->local_end,
                                 state->rate_local_ms / state->rate_spans / (double)(state->local_end - state->local_start + 1u));
    for (uint32_t i = 0; i < plan->count && at < sizeof(line); i++) {
        const ds4_dist_route_entry *r = &plan->entry[i];
        char rend[16];
        if (r->flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) snprintf(rend, sizeof(rend), "output");
        else snprintf(rend, sizeof(rend), "%u", r->layer_end);
        at += (size_t)snprintf(line + at, sizeof(line) - at, ", layers %u:%s %.4f ms a layer", r->layer_start, rend,
                               state->rate_remote_ms[i] / state->rate_spans / (double)(r->layer_end - r->layer_start + 1u));
    }
    if (at < sizeof(line))
        snprintf(line + at, sizeof(line) - at, ", %u spans of %.1f rows\n", state->rate_spans, state->rate_rows / state->rate_spans);
    fputs(line, stderr);
    {
        char event[768];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "stageRates", NULL);
        ds4_json_uint(&j, "count", plan->count + 1u);
        ds4_json_uint(&j, "spans", state->rate_spans);
        ds4_json_double(&j, "rows", state->rate_rows / state->rate_spans);
        ds4_json_triple(&j, "s0", state->local_start, state->local_end,
                        state->rate_local_ms / state->rate_spans /
                            (double)(state->local_end - state->local_start + 1u));
        for (uint32_t i = 0; i < plan->count && i < 15u; i++) {
            const ds4_dist_route_entry *r = &plan->entry[i];
            char key[8];
            snprintf(key, sizeof key, "s%u", i + 1u);
            ds4_json_triple(&j, key, r->layer_start, r->layer_end,
                            state->rate_remote_ms[i] / state->rate_spans /
                                (double)(r->layer_end - r->layer_start + 1u));
        }
        ds4_json_send(&j);
    }
    state->rate_local_ms = state->rate_rows = 0.0;
    memset(state->rate_remote_ms, 0, sizeof(state->rate_remote_ms));
    state->rate_spans = 0;
}

static int dist_overlap_guess(const ds4_tokens *t) {
    if (!t || t->len < 2) return -1;
    const int len = t->len;
    const int lo = len > DIST_OVERLAP_SCAN ? len - DIST_OVERLAP_SCAN : 0;
    for (int n = DIST_OVERLAP_NGRAM_MAX; n >= 1; n--) {
        if (len <= n) continue;
        const int *suf = t->v + len - n;
        for (int i = len - n - 1; i >= lo; i--) {
            if (memcmp(t->v + i, suf, (size_t)n * sizeof(int)) == 0 && i + n < len) return t->v[i + n];
        }
    }
    return -1;
}

static bool dist_overlap_enabled(void) {
    const char *v = getenv("DS4_DIST_DECODE_OVERLAP");
    return !(v && v[0] == '0');
}

typedef struct {
    ds4_dist_coordinator_state *state;
    ds4_session *session;
    uint32_t pos;
    int rc;
} dist_overlap_job;

static void dist_overlap_run(void *ud) {
    dist_overlap_job *job = ud;
    ds4_dist_coordinator_state *state = job->state;
    ds4_session *session = job->session;
    const int guess = dist_overlap_guess(ds4_session_tokens(session));
    if (guess < 0) return;
    char err[256] = "";
    ds4_session_dflash_capture_at(session, ds4_session_dflash_row(session, job->pos));
    int rc = ds4_session_eval_layer_slice(session, &guess, 1, job->pos, state->local_start, state->local_end,
                                          NULL, state->spec_hidden, false, NULL, err, sizeof(err));
    ds4_session_dflash_capture_at(session, 0u);
    if (rc == 0) rc = ds4_session_slice_unwind_one(session);
    if (rc != 0) {
        job->rc = rc;
        fprintf(stderr, "ds4: distributed decode overlap: the guessed row at %u failed%s%s\n",
                job->pos, err[0] ? ": " : "", err);
        return;
    }
    state->spec_valid = true;
    state->spec_pos = job->pos;
    state->spec_token = guess;
    state->spec_guessed++;
}

static int dist_coordinator_eval_local(
        const ds4_dist_coordinator_state *state, ds4_session *session,
        const int *tokens, uint32_t rows, uint32_t pos, float *hidden,
        bool output_logits, float *logits, char *err, size_t errlen) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_prefill_eval)
        return dist_test_prefill_eval(session, tokens, rows, pos, hidden, err, errlen);
#endif
    return ds4_session_eval_layer_slice(session, tokens, rows, pos,
                                        state->local_start, state->local_end, NULL,
                                        hidden, output_logits, logits, err, errlen);
}

static int dist_coordinator_eval_span(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        const ds4_dist_route_plan *plan,
        const int *tokens,
        uint32_t n_tokens,
        uint32_t pos0,
        uint64_t session_id,
        uint64_t request_id,
        bool reset_session,
        bool draft,
        int *drafts,
        uint32_t *n_drafts,
        float *logits,
        bool *prefill_mutated,
        char *err,
        size_t errlen) {
    if (n_drafts) *n_drafts = 0;
    const bool profile = dist_decode_profile_enabled() && n_tokens == 1;
    const double span_t0 = profile ? dist_now_sec() : 0.0;
    const uint64_t hc_values = ds4_engine_hidden_f32_values(state->engine);
    const uint64_t hidden_bytes64 = (uint64_t)n_tokens * hc_values * sizeof(float);
    if (hidden_bytes64 > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "distributed coordinator hidden-state chunk is too large");
        return 1;
    }
    uint64_t prefix_hash = DS4_DIST_TOKEN_HASH_INIT;
    if (reset_session) {
        if (pos0 != 0) {
            if (errlen) snprintf(err, errlen, "distributed reset span must start at position 0");
            return 1;
        }
    } else if (dist_session_token_hash_prefix(session,
                                              pos0,
                                              &prefix_hash,
                                              err,
                                              errlen) != 0) {
        return 1;
    }
    const uint64_t result_hash = dist_token_hash_update_span(prefix_hash, tokens, n_tokens);
    const uint32_t hidden_bytes = (uint32_t)hidden_bytes64;
    float *hidden = NULL;
    if (plan->count != 0) {
        hidden = malloc(hidden_bytes);
        if (!hidden) {
            if (errlen) snprintf(err, errlen, "out of memory allocating coordinator hidden-state");
            return 1;
        }
    }
    if (prefill_mutated) {
        if (dist_prefill_cancelled(session, err, errlen)) {
            free(hidden);
            return DS4_DIST_PREFILL_INTERRUPTED;
        }
        dist_prefill_begin_chunk(dist_session_with_plan(session, plan), pos0, prefill_mutated);
    }
    if (reset_session &&
        ds4_session_layer_slice_reset(session, err, errlen) != 0) {
        free(hidden);
        return 1;
    }

    const bool local_logits = plan->count == 0;
    int remote_fd = -1;
    if (plan->count != 0) {
        const ds4_dist_route_entry *first = &plan->entry[0];
        remote_fd = first->fd;
        if (remote_fd < 0) {
            if (errlen) snprintf(err, errlen, "distributed route has no live first-hop connection");
            free(hidden);
            return 1;
        }
    }

    const bool captures = dist_span_wants_captures(state, plan, session);
    const bool drafting = draft && dist_span_wants_drafts(state, plan, session);
    const bool held_rows = captures && n_tokens == 1u && ds4_session_dflash_rows_move(session);
    ds4_session_set_dflash_defer_commit(session, captures);
    const bool overlap = n_tokens == 1 && !reset_session && (!captures || held_rows) && !drafting && !draft &&
                         plan->count >= 1u &&
                         (plan->entry[plan->count - 1u].flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0 &&
                         state->local_start == 0 &&
                         dist_overlap_enabled() && ds4_session_slice_can_reposition(session) &&
                         pos0 + 2u <= (uint32_t)ds4_session_ctx(session);
    bool kept = false;
    if (overlap && state->spec_valid && state->spec_pos == pos0 && state->spec_token == tokens[0] &&
        state->spec_hidden_cap >= hidden_bytes) {
        kept = ds4_session_slice_rewind_token(session, tokens[0]) == 0;
        if (kept) {
            memcpy(hidden, state->spec_hidden, hidden_bytes);
            state->spec_kept++;
        }
    }
    state->spec_valid = false;
    if (overlap) {
        state->spec_tokens++;
        if (state->spec_hidden_cap < hidden_bytes) {
            free(state->spec_hidden);
            state->spec_hidden = malloc(hidden_bytes);
            state->spec_hidden_cap = state->spec_hidden ? hidden_bytes : 0u;
        }
        if ((state->spec_tokens % 32u) == 0u)
            fprintf(stderr, "ds4: distributed decode overlap: %llu tokens, %llu guessed, %llu kept\n",
                    (unsigned long long)state->spec_tokens, (unsigned long long)state->spec_guessed,
                    (unsigned long long)state->spec_kept);
        const char *dump = getenv("DS4_DIST_OVERLAP_DUMP");
        if (dump && dump[0] && (state->spec_tokens % 32u) == 0u) {
            FILE *f = fopen(dump, "w");
            const ds4_tokens *t = ds4_session_tokens(session);
            if (f && t) for (int i = 0; i < t->len; i++) fprintf(f, "%d\n", t->v[i]);
            if (f) fclose(f);
        }
    }
    dist_overlap_job overlap_job = { state, session, pos0 + 1u, 0 };
    if (overlap && state->spec_hidden) {
        state->overlap_fn = dist_overlap_run;
        state->overlap_ud = &overlap_job;
    }
    const double local_t0 = dist_now_sec();
    session->logits_behind = true;
    ds4_session_dflash_capture_at(session, held_rows ? ds4_session_dflash_row(session, pos0) : 0u);
    int rc = kept ? 0 : dist_coordinator_eval_local(state, session, tokens, n_tokens, pos0,
                                                    local_logits ? NULL : hidden, local_logits,
                                                    local_logits ? logits : NULL, err, errlen);
    ds4_session_dflash_capture_at(session, 0u);
    const double local_t1 = dist_now_sec();
    if (rc != 0) rc = DS4_DIST_LOCAL_EVAL_ERROR;
    double remote_t0 = 0.0, remote_t1 = 0.0;
    if (rc == 0 && plan->count != 0) {
        remote_t0 = profile ? dist_now_sec() : 0.0;
        rc = dist_coordinator_eval_remote_on_fd(state,
                                                session,
                                                plan,
                                                remote_fd,
                                                tokens,
                                                n_tokens,
                                                pos0,
                                                session_id,
                                                request_id,
                                                prefix_hash,
                                                result_hash,
                                                reset_session,
                                                captures,
                                                false,
                                                NULL,
                                                drafting,
                                                drafts,
                                                n_drafts,
                                                NULL,
                                                hidden,
                                                hidden_bytes,
                                                NULL,
                                                0u,
                                                NULL,
                                                logits,
                                                err,
                                                errlen);
        remote_t1 = profile ? dist_now_sec() : 0.0;
    }
    if (rc == 0 && !overlap && plan->count != 0 && n_tokens == 1u)
        dist_stage_rate_note(state, plan, (local_t1 - local_t0) * 1000.0, n_tokens);
    state->overlap_fn = NULL;
    state->overlap_ud = NULL;
    if (rc != 0) state->spec_valid = false;
    if (rc == 0 && overlap_job.rc != 0) {
        state->spec_valid = false;
        if (errlen) snprintf(err, errlen, "distributed decode overlap could not put the first stage back at %u", pos0 + 1u);
        rc = DS4_DIST_LOCAL_EVAL_ERROR;
    }
    if (profile) {
        const double span_t1 = dist_now_sec();
        fprintf(stderr,
                "ds4: dist decode profile: span request=%llu pos=%u layers=%u:%u local=%.3fms remote=%.3fms total=%.3fms hidden=%.2fMiB rc=%d\n",
                (unsigned long long)request_id,
                pos0,
                state->local_start,
                state->local_end,
                (local_t1 - local_t0) * 1000.0,
                (remote_t1 - remote_t0) * 1000.0,
                (span_t1 - span_t0) * 1000.0,
                (double)hidden_bytes / (1024.0 * 1024.0),
                rc);
        ds4_dist_profile_add("coordinator", "local", (local_t1 - local_t0) * 1000.0);
        ds4_dist_profile_add("coordinator", "total", (span_t1 - span_t0) * 1000.0);
        ds4_dist_profile_tick("coordinator");
    }
    free(hidden);
    if (rc == 0 && logits == session->logits) session->logits_behind = false;
    return rc;
}

static int dist_coordinator_verify_span(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        const ds4_dist_route_plan *plan,
        const int *tokens,
        uint32_t n_tokens,
        uint32_t pos0,
        uint64_t session_id,
        uint64_t request_id,
        uint32_t *keep,
        bool draft,
        int *drafts,
        uint32_t *n_drafts,
        bool *drafts_follow,
        const int *draws_words,
        uint32_t n_draws_words,
        int *replacement,
        float *logits,
        char *err,
        size_t errlen) {
    if (n_drafts) *n_drafts = 0;
    if (drafts_follow) *drafts_follow = false;
    if (replacement) *replacement = -1;
    const bool captures = dist_span_wants_captures(state, plan, session);
    const bool drafting = draft && dist_span_wants_drafts(state, plan, session);
    if (!captures && !drafting) {
        if (errlen) snprintf(err, errlen, "a verify needs the head on the route's last stage, and a drafter");
        return 1;
    }
    const uint64_t hc_values = ds4_engine_hidden_f32_values(state->engine);
    const uint64_t hidden_bytes64 = (uint64_t)n_tokens * hc_values * sizeof(float);
    if (hidden_bytes64 > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "distributed coordinator hidden-state chunk is too large");
        return 1;
    }
    uint64_t prefix_hash = DS4_DIST_TOKEN_HASH_INIT;
    if (dist_session_token_hash_prefix(session, pos0, &prefix_hash, err, errlen) != 0) return 1;
    const uint64_t result_hash = dist_token_hash_update_span(prefix_hash, tokens, n_tokens);
    const int remote_fd = plan->entry[0].fd;
    if (remote_fd < 0) {
        if (errlen) snprintf(err, errlen, "distributed route has no live first-hop connection");
        return 1;
    }
    float *hidden = malloc((size_t)hidden_bytes64);
    if (!hidden) {
        if (errlen) snprintf(err, errlen, "out of memory allocating coordinator hidden-state");
        return 1;
    }
    const bool profile = dist_decode_profile_enabled();
    const double local_t0 = dist_now_sec();
    ds4_session_set_dflash_defer_commit(session, true);
    ds4_session_set_dist_verify_rows(session, n_tokens);
    session->logits_behind = true;
    int rc = ds4_session_eval_layer_slice(session,
                                          tokens,
                                          n_tokens,
                                          pos0,
                                          state->local_start,
                                          state->local_end,
                                          NULL,
                                          hidden,
                                          false,
                                          NULL,
                                          err,
                                          errlen);
    ds4_session_set_dist_verify_rows(session, 0);
    const double local_t1 = dist_now_sec();
    if (rc != 0) rc = DS4_DIST_LOCAL_EVAL_ERROR;
    if (rc == 0) {
        rc = dist_coordinator_eval_remote_on_fd(state,
                                                session,
                                                plan,
                                                remote_fd,
                                                tokens,
                                                n_tokens,
                                                pos0,
                                                session_id,
                                                request_id,
                                                prefix_hash,
                                                result_hash,
                                                false,
                                                captures,
                                                true,
                                                keep,
                                                drafting,
                                                drafts,
                                                n_drafts,
                                                drafts_follow,
                                                hidden,
                                                (uint32_t)hidden_bytes64,
                                                draws_words,
                                                n_draws_words,
                                                replacement,
                                                logits,
                                                err,
                                                errlen);
    }
    if (rc == 0) dist_stage_rate_note(state, plan, (local_t1 - local_t0) * 1000.0, n_tokens);
    if (profile) {
        const double t2 = dist_now_sec();
        fprintf(stderr,
                "ds4: dist decode profile: verify request=%llu pos=%u rows=%u local=%.3fms remote=%.3fms at=%.3f\n",
                (unsigned long long)request_id, pos0, n_tokens,
                (local_t1 - local_t0) * 1000.0, (t2 - local_t1) * 1000.0, t2);
    }
    free(hidden);
    return rc;
}

static bool dist_prompt_is_rendered_chat(const char *prompt) {
    const char *bos = "<｜begin▁of▁sentence｜>";
    return prompt && strncmp(prompt, bos, strlen(bos)) == 0;
}

static bool dist_json_utf8_valid(const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        int need = 0;
        if ((c & 0xe0) == 0xc0) need = 2;
        else if ((c & 0xf0) == 0xe0) need = 3;
        else if ((c & 0xf8) == 0xf0) need = 4;
        else return false;
        if (i + (size_t)need > n) return false;
        unsigned char c1 = (unsigned char)s[i + 1u];
        if ((c1 & 0xc0) != 0x80) return false;
        if (need == 2 && c < 0xc2) return false;
        if (need == 3 && c == 0xe0 && c1 < 0xa0) return false;
        if (need == 3 && c == 0xed && c1 >= 0xa0) return false;
        if (need == 4 && c == 0xf0 && c1 < 0x90) return false;
        if (need == 4 && c == 0xf4 && c1 >= 0x90) return false;
        for (int j = 2; j < need; j++) {
            if ((((unsigned char)s[i + (size_t)j]) & 0xc0) != 0x80) return false;
        }
        i += (size_t)need;
    }
    return true;
}

static void dist_json_write_string(FILE *fp, const char *s, size_t n) {
    const bool valid_utf8 = dist_json_utf8_valid(s, n);
    fputc('"', fp);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            fputc('\\', fp);
            fputc((char)c, fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else if (!valid_utf8 && c >= 0x80) {
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else {
            fputc((char)c, fp);
        }
    }
    fputc('"', fp);
}

static void dist_json_write_token(FILE *fp, ds4_engine *engine, int token) {
    size_t n = 0;
    char *text = ds4_token_text(engine, token, &n);
    fprintf(fp, "{\"id\":%d,\"text\":", token);
    dist_json_write_string(fp, text ? text : "", text ? n : 0);
    fputs(",\"bytes\":[", fp);
    if (text) {
        for (size_t i = 0; i < n; i++) {
            if (i) fputc(',', fp);
            fprintf(fp, "%u", (unsigned)(unsigned char)text[i]);
        }
    }
    fputc(']', fp);
    fputc('}', fp);
    free(text);
}

static int dist_write_logits_dump(
        ds4_dist_coordinator_state *state,
        const ds4_dist_generation_options *gen,
        const ds4_tokens *prompt,
        const ds4_dist_route_plan *plan,
        const float *logits) {
    FILE *fp = fopen(gen->dump_logits_path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: failed to open distributed --dump-logits file: %s\n",
                gen->dump_logits_path);
        return 1;
    }

    const int vocab = ds4_engine_vocab_size(state->engine);
    const int argmax = dist_logits_argmax(logits, vocab);
    fprintf(fp,
            "{\n"
            "  \"source\":\"ds4-distributed\",\n"
            "  \"quant_bits\":%d,\n"
            "  \"prompt_tokens\":%d,\n"
            "  \"ctx\":%d,\n"
            "  \"vocab\":%d,\n"
            "  \"route_count\":%u,\n"
            "  \"argmax_token\":",
            ds4_engine_routed_quant_bits(state->engine),
            prompt->len,
            gen->ctx_size,
            vocab,
            plan->count);
    dist_json_write_token(fp, state->engine, argmax);
    fprintf(fp, ",\n  \"argmax_logit\":%.9g,\n  \"logits\":[", logits[argmax]);
    for (int i = 0; i < vocab; i++) {
        if (i) fputc(',', fp);
        if ((i % 8) == 0) fputs("\n    ", fp);
        if (isfinite(logits[i])) fprintf(fp, "%.9g", logits[i]);
        else fputs("null", fp);
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "ds4: failed to close distributed --dump-logits file: %s\n",
                gen->dump_logits_path);
        return 1;
    }
    return 0;
}

static int dist_logits_top_logprobs(const float *logits, int vocab, ds4_dist_logprob *scores, int k) {
    if (k <= 0) return 0;
    for (int i = 0; i < k; i++) {
        scores[i].id = -1;
        scores[i].logit = -FLT_MAX;
        scores[i].logprob = -FLT_MAX;
    }

    float max_logit = -FLT_MAX;
    for (int i = 0; i < vocab; i++) {
        if (isfinite(logits[i]) && logits[i] > max_logit) max_logit = logits[i];
    }
    if (!isfinite(max_logit)) return 0;

    double sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        if (isfinite(logits[i])) sum += exp((double)logits[i] - (double)max_logit);
    }
    const double logsum = (double)max_logit + log(sum);

    int n = 0;
    for (int i = 0; i < vocab; i++) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (n == k && v <= scores[k - 1].logit) continue;
        int pos = n < k ? n++ : k - 1;
        while (pos > 0 && v > scores[pos - 1].logit) {
            scores[pos] = scores[pos - 1];
            pos--;
        }
        scores[pos].id = i;
        scores[pos].logit = v;
        scores[pos].logprob = (float)((double)v - logsum);
    }
    return n;
}

static bool dist_rc_route_lost(int rc) {
    return rc != DS4_DIST_RECV_REMOTE_ERROR && rc != DS4_DIST_LOCAL_EVAL_ERROR;
}

typedef struct {
    ds4_dist_coordinator_state *state;
    ds4_dist_route_plan *plan;
    uint64_t session_id;
    uint64_t *request_id;
    float *logits;
} dist_replay_prefill;

typedef int (*dist_replay_prefill_fn)(void *ud, ds4_session *session, const ds4_tokens *transcript,
                                      char *err, size_t errlen);

static int dist_replay_prefill_route(void *ud, ds4_session *session, const ds4_tokens *transcript,
                                     char *err, size_t errlen) {
    const dist_replay_prefill *p = ud;
    return dist_coordinator_prefill_prompt(p->state, session, p->plan, transcript, p->session_id,
                                           p->request_id, p->logits, err, errlen);
}

static int dist_replay_with_images(ds4_session *session, const ds4_tokens *transcript,
                                   dist_replay_prefill_fn prefill, void *ud, char *err, size_t errlen) {
    ds4_vision_span *images = NULL;
    size_t image_count = 0;
    if (ds4_session_replay_images_bind(session, transcript->len, &images, &image_count, err, errlen) != 0) return 1;
    const int rc = prefill(ud, session, transcript, err, errlen);
    if (!ds4_session_replay_images_unbind(session, images, image_count, rc == 0)) {
        if (errlen) snprintf(err, errlen, "could not keep the replayed image identities");
        return 1;
    }
    return rc != 0 ? 1 : 0;
}

static int dist_coordinator_rebuild_from_transcript(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        ds4_dist_route_plan *plan,
        const ds4_tokens *transcript,
        uint32_t replayed_checkpoint_tokens,
        uint64_t session_id,
        uint64_t *request_id,
        float *logits,
        uint64_t *plan_generation,
        bool forget_route,
        char *err,
        size_t errlen) {
    pthread_mutex_lock(&state->mu);
    const bool live = dist_route_registrations_live_locked(state, plan);
    pthread_mutex_unlock(&state->mu);
    const bool replace_route = forget_route || !live;
    fprintf(stderr,
            "ds4: distributed coordinator: replaying %d tokens after distributed %s: %s\n",
            transcript->len,
            replace_route ? "route failure" : "stage error",
            err && err[0] ? err : "no reason given");
    if (replace_route || plan->count == 0) {
        ds4_dist_session *d = dist_session_with_plan(session, plan);
        if (d) {
            d->plan_ready = false;
            d->plan_produces_checkpoint = false;
        }
        if (forget_route && plan->count && plan->entry[0].fd >= 0)
            dist_coordinator_retire_worker(state, plan->entry[0].registration);
        dist_route_plan_free(plan);
        if (dist_prefill_cancelled(session, err, errlen)) return DS4_DIST_PREFILL_INTERRUPTED;
        uint64_t generation = 0;
        const bool ready = replace_route
            ? dist_coordinator_wait_for_route(state, plan, &generation, err, errlen)
            : dist_coordinator_ensure_route(state, plan, &generation, err, errlen);
        if (!ready) return 1;
        if (plan_generation) *plan_generation = generation;
        if (d) d->plan_ready = true;
    }
    if (replayed_checkpoint_tokens &&
        ds4_session_vision_replay_needs_rows(session, replayed_checkpoint_tokens)) {
        if (dist_prefill_cancelled(session, err, errlen)) return DS4_DIST_PREFILL_INTERRUPTED;
        if (errlen) snprintf(err, errlen, "distributed checkpoint replay needs the original image rows");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    dist_replay_prefill route = {state, plan, session_id, request_id, logits};
    return dist_replay_with_images(session, transcript, dist_replay_prefill_route, &route, err, errlen);
}

static int dist_write_logprobs_dump(
        ds4_dist_coordinator_state *state,
        const ds4_dist_generation_options *gen,
        const ds4_tokens *prompt,
        ds4_dist_route_plan *plan,
        ds4_session *session,
        uint64_t session_id,
        uint64_t *request_id,
        float *logits) {
    FILE *fp = fopen(gen->dump_logprobs_path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: failed to open distributed --dump-logprobs file: %s\n",
                gen->dump_logprobs_path);
        return 1;
    }

    int k = gen->dump_logprobs_top_k > 0 ? gen->dump_logprobs_top_k : 20;
    if (k > 128) k = 128;
    ds4_dist_logprob *scores = calloc((size_t)k, sizeof(scores[0]));
    if (!scores) {
        fclose(fp);
        return 1;
    }

    ds4_tokens transcript = {0};
    ds4_tokens_copy(&transcript, prompt);

    int max_tokens = gen->n_predict;
    int room = gen->ctx_size - prompt->len;
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;

    fprintf(fp,
            "{\n"
            "  \"source\":\"ds4-distributed\",\n"
            "  \"prompt_tokens\":%d,\n"
            "  \"ctx\":%d,\n"
            "  \"top_k\":%d,\n"
            "  \"route_count\":%u,\n"
            "  \"steps\":[\n",
            prompt->len,
            gen->ctx_size,
            k,
            plan->count);

    char err[256];
    int rc = 0;
    const int eos = ds4_token_eos(state->engine);
    for (int generated = 0; generated < max_tokens; generated++) {
        const int n = dist_logits_top_logprobs(logits, ds4_engine_vocab_size(state->engine), scores, k);
        const int token = dist_logits_argmax(logits, ds4_engine_vocab_size(state->engine));
        if (generated) fputs(",\n", fp);
        fprintf(fp, "    {\"step\":%d,\"selected\":", generated);
        dist_json_write_token(fp, state->engine, token);
        fputs(",\"top_logprobs\":[", fp);
        for (int i = 0; i < n; i++) {
            if (i) fputc(',', fp);
            fputs("{\"token\":", fp);
            dist_json_write_token(fp, state->engine, scores[i].id);
            fprintf(fp, ",\"logit\":%.9g,\"logprob\":%.9g}", scores[i].logit, scores[i].logprob);
        }
        fputs("]}", fp);

        if (token == eos) break;
        const uint32_t token_pos = (uint32_t)prompt->len + (uint32_t)generated;
        ds4_tokens_push(&transcript, token);
        if (dist_coordinator_eval_span(state, session, plan,
                                       &token, 1, token_pos,
                                       session_id, (*request_id)++,
                                       false, false, NULL, NULL,
                                       logits, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4: distributed decode failed while dumping logprobs: %s\n",
                    err);
            if (dist_coordinator_rebuild_from_transcript(state,
                                                         session,
                                                         plan,
                                                         &transcript,
                                                         0,
                                                         session_id,
                                                         request_id,
                                                         logits,
                                                         NULL,
                                                         true,
                                                         err,
                                                         sizeof(err)) != 0) {
                fprintf(stderr,
                        "ds4: distributed recovery failed while dumping logprobs: %s\n",
                        err);
                rc = 1;
                break;
            }
        }
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "ds4: failed to close distributed --dump-logprobs file: %s\n",
                gen->dump_logprobs_path);
        rc = 1;
    }
    ds4_tokens_free(&transcript);
    free(scores);
    return rc;
}

static int dist_prefill_sender_init(
        ds4_dist_prefill_sender *sender,
        ds4_dist_coordinator_state *state,
        const ds4_dist_route_plan *plan,
        const ds4_tokens *prompt,
        uint64_t session_id,
        int fd,
        uint32_t chunk_count,
        uint32_t max_hidden_bytes,
        char *err,
        size_t errlen) {
    memset(sender, 0, sizeof(*sender));
    sender->state = state;
    sender->plan = plan;
    sender->prompt = prompt;
    sender->session_id = session_id;
    sender->fd = fd;
    sender->slot_count = dist_prefill_send_depth(chunk_count);
    pthread_mutex_init(&sender->mu, NULL);
    pthread_cond_init(&sender->can_enqueue, NULL);
    pthread_cond_init(&sender->can_dequeue, NULL);

    sender->slots = calloc(sender->slot_count, sizeof(sender->slots[0]));
    if (!sender->slots) {
        if (errlen) snprintf(err, errlen, "out of memory allocating prefill sender slots");
        return 1;
    }
    for (uint32_t i = 0; i < sender->slot_count; i++) {
        sender->slots[i].hidden = malloc(max_hidden_bytes);
        if (!sender->slots[i].hidden) {
            if (errlen) snprintf(err, errlen, "out of memory allocating prefill sender hidden-state buffers");
            return 1;
        }
    }
    return 0;
}

static void dist_prefill_sender_destroy(ds4_dist_prefill_sender *sender) {
    if (!sender) return;
    if (sender->slots) {
        for (uint32_t i = 0; i < sender->slot_count; i++) {
            free(sender->slots[i].hidden);
        }
        free(sender->slots);
    }
    pthread_cond_destroy(&sender->can_dequeue);
    pthread_cond_destroy(&sender->can_enqueue);
    pthread_mutex_destroy(&sender->mu);
}

static ds4_dist_prefill_send_slot *dist_prefill_sender_acquire_slot(
        ds4_dist_prefill_sender *sender,
        char *err,
        size_t errlen) {
    pthread_mutex_lock(&sender->mu);
    while (!sender->stop && sender->queued == sender->slot_count) {
        pthread_cond_wait(&sender->can_enqueue, &sender->mu);
    }
    if (sender->stop || sender->rc != 0) {
        if (errlen) snprintf(err, errlen, "%s",
                             sender->err[0] ? sender->err : "distributed prefill sender stopped");
        pthread_mutex_unlock(&sender->mu);
        return NULL;
    }
    ds4_dist_prefill_send_slot *slot = &sender->slots[sender->tail];
    pthread_mutex_unlock(&sender->mu);
    return slot;
}

static int dist_prefill_sender_enqueue_slot(
        ds4_dist_prefill_sender *sender,
        char *err,
        size_t errlen) {
    pthread_mutex_lock(&sender->mu);
    if (sender->stop || sender->rc != 0) {
        if (errlen) snprintf(err, errlen, "%s",
                             sender->err[0] ? sender->err : "distributed prefill sender stopped");
        pthread_mutex_unlock(&sender->mu);
        return 1;
    }
    sender->tail = (sender->tail + 1u) % sender->slot_count;
    sender->queued++;
    pthread_cond_signal(&sender->can_dequeue);
    pthread_mutex_unlock(&sender->mu);
    return 0;
}

static void dist_prefill_sender_finish(ds4_dist_prefill_sender *sender) {
    pthread_mutex_lock(&sender->mu);
    sender->producer_done = true;
    pthread_cond_signal(&sender->can_dequeue);
    pthread_mutex_unlock(&sender->mu);
}

static void dist_prefill_sender_cancel(ds4_dist_prefill_sender *sender) {
    pthread_mutex_lock(&sender->mu);
    sender->producer_done = true;
    sender->stop = true;
    pthread_cond_broadcast(&sender->can_enqueue);
    pthread_cond_broadcast(&sender->can_dequeue);
    pthread_mutex_unlock(&sender->mu);
    shutdown(sender->fd, SHUT_RDWR);
}

static void *dist_prefill_sender_main(void *arg) {
    ds4_dist_prefill_sender *sender = arg;
    for (;;) {
        pthread_mutex_lock(&sender->mu);
        while (!sender->stop && sender->queued == 0 && !sender->producer_done) {
            pthread_cond_wait(&sender->can_dequeue, &sender->mu);
        }
        if (sender->stop || (sender->queued == 0 && sender->producer_done)) {
            pthread_mutex_unlock(&sender->mu);
            break;
        }
        ds4_dist_prefill_send_slot *slot = &sender->slots[sender->head];
        pthread_mutex_unlock(&sender->mu);

        char send_err[256];
        const double send_t0 = dist_now_sec();
        int rc = dist_coordinator_send_remote_work_on_fd(sender->state,
                                                         sender->plan,
                                                         sender->fd,
                                                         sender->prompt->v + slot->pos,
                                                         slot->n_tokens,
                                                         slot->pos,
                                                         sender->session_id,
                                                         slot->request_id,
                                                         slot->prefix_hash,
                                                         slot->result_hash,
                                                         slot->reset_session,
                                                         slot->ack_only,
                                                         0u,
                                                         slot->hidden,
                                                         slot->hidden_bytes,
                                                         NULL,
                                                         0u,
                                                         sender->images,
                                                         send_err,
                                                         sizeof(send_err));
        const double send_t1 = dist_now_sec();

        pthread_mutex_lock(&sender->mu);
        uint32_t slot_hidden_wire_bytes = slot->hidden_bytes;
        (void)dist_activation_wire_bytes_from_f32_bytes(sender->state->activation_bits,
                                                        slot->hidden_bytes,
                                                        &slot_hidden_wire_bytes);
        sender->send_sec += send_t1 - send_t0;
        sender->send_bytes += (uint64_t)sizeof(ds4_dist_work_fixed) +
                              (uint64_t)slot->n_tokens * sizeof(uint32_t) +
                              (uint64_t)slot_hidden_wire_bytes +
                              sender->plan->blob_bytes +
                              dist_images_wire_bytes(sender->images.count);
        if (rc != 0) {
            sender->rc = 1;
            snprintf(sender->err, sizeof(sender->err), "%s", send_err);
            sender->stop = true;
            pthread_cond_broadcast(&sender->can_enqueue);
            pthread_cond_broadcast(&sender->can_dequeue);
            pthread_mutex_unlock(&sender->mu);
            shutdown(sender->fd, SHUT_RDWR);
            break;
        }
        sender->head = (sender->head + 1u) % sender->slot_count;
        sender->queued--;
        pthread_cond_signal(&sender->can_enqueue);
        pthread_mutex_unlock(&sender->mu);
    }
    return NULL;
}

static void dist_prefill_reader_start(ds4_dist_prefill_result_reader *reader) {
    pthread_mutex_lock(&reader->progress_mu);
    reader->started = true;
    pthread_cond_signal(&reader->progress_cv);
    pthread_mutex_unlock(&reader->progress_mu);
}

static void dist_prefill_reader_signal_progress(
        ds4_dist_prefill_result_reader *reader,
        uint32_t completed,
        bool done) {
    pthread_mutex_lock(&reader->progress_mu);
    if (completed > reader->progress_completed) reader->progress_completed = completed;
    if (done) reader->progress_done = true;
    pthread_cond_broadcast(&reader->progress_cv);
    pthread_mutex_unlock(&reader->progress_mu);
}

static void dist_prefill_reader_report(
        ds4_dist_prefill_result_reader *reader,
        uint32_t chunks) {
    uint64_t rel = (uint64_t)chunks * reader->chunk_cap;
    if (rel > reader->total_tokens) rel = reader->total_tokens;
    uint64_t current = (uint64_t)reader->progress_base + rel;
    if (current > reader->progress_total) current = reader->progress_total;
    ds4_session_report_progress(reader->progress_session,
                                "prefill_chunk",
                                (int)current,
                                (int)reader->progress_total);
}

static void dist_prefill_reader_emit_progress(
        ds4_dist_prefill_result_reader *reader,
        uint32_t *reported) {
    if (!reader || !reported || !reader->progress_session) return;

    pthread_mutex_lock(&reader->progress_mu);
    uint32_t completed = reader->progress_completed;
    pthread_mutex_unlock(&reader->progress_mu);

    if (*reported >= completed) return;
    *reported = completed;
    dist_prefill_reader_report(reader, *reported);
}

static void dist_prefill_reader_touch_progress(
        ds4_dist_prefill_result_reader *reader,
        uint32_t reported) {
    if (!reader || reported == 0 || !reader->progress_session) return;
    dist_prefill_reader_report(reader, reported);
}

static bool dist_prefill_reader_wait_emit_progress(
        ds4_dist_prefill_result_reader *reader,
        uint32_t *reported) {
    if (!reader || !reported) return true;

    pthread_mutex_lock(&reader->progress_mu);
    while (reader->progress_completed <= *reported && !reader->progress_done) {
        pthread_cond_wait(&reader->progress_cv, &reader->progress_mu);
    }
    const bool done = reader->progress_done;
    pthread_mutex_unlock(&reader->progress_mu);

    dist_prefill_reader_emit_progress(reader, reported);
    pthread_mutex_lock(&reader->progress_mu);
    const bool finished = done && *reported >= reader->progress_completed;
    pthread_mutex_unlock(&reader->progress_mu);
    return finished;
}

static bool dist_prefill_reader_wait_frontier(
        ds4_dist_prefill_result_reader *reader, uint32_t submitted) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_before_frontier_wait)
        dist_test_before_frontier_wait(reader->progress_session);
#endif
    pthread_mutex_lock(&reader->progress_mu);
    while (reader->progress_completed < submitted && !reader->progress_done)
        pthread_cond_wait(&reader->progress_cv, &reader->progress_mu);
    const bool reached = reader->progress_completed == submitted;
    pthread_mutex_unlock(&reader->progress_mu);
    return reached;
}

static bool dist_prefill_reader_wait_flow_window(
        ds4_dist_prefill_result_reader *reader,
        uint32_t submitted,
        uint32_t window,
        uint32_t *reported) {
    if (!reader || window == 0) return true;

    for (;;) {
        pthread_mutex_lock(&reader->progress_mu);
        const uint32_t completed = reader->progress_completed;
        const bool done = reader->progress_done;
        const bool has_room = submitted < completed + window;
        if (done || has_room) {
            pthread_mutex_unlock(&reader->progress_mu);
            dist_prefill_reader_emit_progress(reader, reported);
            return !done && has_room;
        }
        pthread_cond_wait(&reader->progress_cv, &reader->progress_mu);
        pthread_mutex_unlock(&reader->progress_mu);
        dist_prefill_reader_emit_progress(reader, reported);
    }
}

static void *dist_prefill_result_reader_main(void *arg) {
    ds4_dist_prefill_result_reader *reader = arg;
    reader->rc = 0;
    reader->err[0] = '\0';
    reader->final_kind = 0;
    reader->final_payload = NULL;
    reader->final_payload_bytes = 0;

    pthread_mutex_lock(&reader->progress_mu);
    while (!reader->started && !reader->progress_done)
        pthread_cond_wait(&reader->progress_cv, &reader->progress_mu);
    const bool started = reader->started;
    pthread_mutex_unlock(&reader->progress_mu);
    if (!started) return NULL;

    const uint32_t logits_bytes =
        (uint32_t)((uint64_t)ds4_engine_vocab_size(reader->state->engine) * sizeof(float));
    for (uint32_t i = 0; i < reader->count; i++) {
        const uint64_t request_id = reader->first_request_id + (uint64_t)i;
        uint32_t kind = 0;
        uint32_t payload_bytes = 0;
        uint64_t result_hash = 0;
        void *payload = NULL;
        int recv_rc = dist_recv_result_alloc(reader->fd,
                                             reader->state,
                                             NULL,
                                             request_id,
                                             &kind,
                                             &result_hash,
                                             &payload,
                                             &payload_bytes,
                                             reader->err,
                                             sizeof(reader->err));
        if (recv_rc != 0) {
            reader->rc = recv_rc;
            free(payload);
            shutdown(reader->fd, SHUT_RDWR);
            dist_prefill_reader_signal_progress(reader, i, true);
            return NULL;
        }
        if (reader->expected_hashes && result_hash != reader->expected_hashes[i]) {
            snprintf(reader->err,
                     sizeof(reader->err),
                     "distributed pipelined prefill prefix hash mismatch");
            reader->rc = 1;
            free(payload);
            shutdown(reader->fd, SHUT_RDWR);
            dist_prefill_reader_signal_progress(reader, i, true);
            return NULL;
        }
        const uint32_t pos0 = i * reader->chunk_cap;
        const uint32_t remaining = reader->total_tokens - pos0;
        const uint32_t chunk = remaining < reader->chunk_cap ? remaining : reader->chunk_cap;
        const uint64_t hidden_bytes64 = (uint64_t)chunk * reader->hc_values * sizeof(float);
        const bool final_chunk = i + 1u == reader->count;
        const bool need_output = final_chunk && reader->need_final_output;
        const bool valid_ack = !need_output && kind == DS4_DIST_RESULT_ACK && payload_bytes == 0;
        const bool valid_logits = kind == DS4_DIST_RESULT_LOGITS && payload_bytes == logits_bytes;
        const bool valid_hidden = reader->allow_hidden &&
                                  hidden_bytes64 <= UINT32_MAX &&
                                  kind == DS4_DIST_RESULT_HIDDEN_STATE &&
                                  payload_bytes == (uint32_t)hidden_bytes64;
        if (!valid_ack && !valid_logits && !valid_hidden) {
            snprintf(reader->err,
                     sizeof(reader->err),
                     "distributed pipelined prefill returned invalid result");
            reader->rc = 1;
            free(payload);
            shutdown(reader->fd, SHUT_RDWR);
            dist_prefill_reader_signal_progress(reader, i, true);
            return NULL;
        }
        if (need_output) {
            reader->final_kind = kind;
            reader->final_payload = payload;
            reader->final_payload_bytes = payload_bytes;
            payload = NULL;
        }
        free(payload);
        dist_prefill_reader_signal_progress(reader, i + 1u, final_chunk);
    }
    dist_prefill_reader_signal_progress(reader, reader->count, true);
    return NULL;
}

static uint32_t dist_capture_prefill_rows(uint32_t rows, uint32_t chunk, uint32_t ring) {
    const char *enable = getenv("DS4_DIST_ENABLE_CAPTURE_PREFILL_PIPELINE");
    if (!enable || strcmp(enable, "1") != 0 || getenv("DS4_DIST_DISABLE_PREFILL_PIPELINE") ||
        !chunk || !ring || rows <= ring)
        return 0;
    const uint32_t chunks = (rows - ring) / chunk;
    return chunks >= 2u ? chunks * chunk : 0u;
}

static uint32_t dist_prefill_capture_ring(const ds4_session *session) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_capture_ring) return dist_test_capture_ring;
#endif
    return ds4_session_dflash_ring(session);
}

static uint32_t dist_coordinator_prefill_piped_rows(
        const ds4_dist_coordinator_state *state, const ds4_dist_route_plan *plan,
        ds4_session *session, uint32_t start, uint32_t rows, uint32_t chunk, bool captures) {
    if (rows <= chunk || plan->count == 0 || plan->entry[0].fd < 0)
        return 0;
    const ds4_dist_route_entry *final = &plan->entry[plan->count - 1u];
    if (!(final->flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) &&
        !(final->layer_end + 1u == state->n_layers && state->local_can_output_head))
        return 0;
    if (!captures) return getenv("DS4_DIST_DISABLE_PREFILL_PIPELINE") ? 0u : rows;
    const uint32_t ring = dist_prefill_capture_ring(session);
    const uint32_t piped = dist_capture_prefill_rows(rows, chunk, ring);
    if (piped == 0u || !ds4_session_vision_range_overlaps(session, start, piped)) return piped;
    for (uint32_t pos = 0; pos < piped; pos += chunk) {
        if (ds4_session_vision_range_overlaps(session, start + pos, chunk))
            return pos / chunk >= 2u ? pos : 0u;
    }
    return piped;
}

static void dist_prefill_drop_first_hop(ds4_dist_coordinator_state *state,
                                        ds4_dist_route_plan *plan) {
    ds4_dist_route_entry *first = &plan->entry[0];
    dist_coordinator_retire_worker(state, first->registration);
    close(first->fd);
    first->fd = -1;
}

static int dist_coordinator_prefill_chunk_cap(
        const ds4_dist_coordinator_state *state,
        ds4_session *session,
        uint32_t *chunk_cap,
        char *err,
        size_t errlen) {
    if (!chunk_cap) return 1;
    const int prefill_cap_i = ds4_session_prefill_cap(session);
    if (prefill_cap_i <= 0) {
        if (errlen) snprintf(err, errlen, "distributed coordinator has no prefill capacity");
        return 1;
    }
    uint32_t prefill_cap = (uint32_t)prefill_cap_i;
    const uint32_t capture_cap = ds4_session_dflash_capture_cap(session);
    if (capture_cap != 0 && prefill_cap > capture_cap) prefill_cap = capture_cap;
    uint32_t requested = state ? state->prefill_chunk : 0u;
    const char *env = getenv("DS4_DIST_PREFILL_CHUNK");
    if (requested == 0 && env && env[0]) {
        if (!dist_parse_positive_u32(env, "DS4_DIST_PREFILL_CHUNK", &requested, err, errlen)) {
            return 1;
        }
    }
    if (requested == 0) requested = prefill_cap;
    if (requested > prefill_cap) {
        if (errlen) {
            snprintf(err,
                     errlen,
                     "distributed prefill chunk %u exceeds session prefill cap %u",
                     requested,
                     prefill_cap);
        }
        return 1;
    }
    *chunk_cap = requested;
    return 0;
}

static int dist_coordinator_prefill_window(
        const ds4_dist_coordinator_state *state,
        const ds4_dist_route_plan *plan,
        uint32_t chunk_count,
        uint32_t *window,
        char *err,
        size_t errlen) {
    if (!window) return 1;
    uint32_t requested = state ? state->prefill_window : 0u;
    const char *env = getenv("DS4_DIST_PREFILL_WINDOW");
    if (requested == 0 && env && env[0]) {
        if (!dist_parse_positive_u32(env, "DS4_DIST_PREFILL_WINDOW", &requested, err, errlen)) {
            return 1;
        }
    }
    if (requested > 64u) {
        if (errlen) snprintf(err, errlen, "distributed prefill window %u exceeds limit 64", requested);
        return 1;
    }
    if (requested == 0) {
        const uint32_t remote_stages = plan ? plan->count : 0u;
        requested = remote_stages + 2u;
        if (requested < 2u) requested = 2u;
        if (requested > 8u) requested = 8u;
    }
    if (chunk_count != 0 && requested > chunk_count) requested = chunk_count;
    *window = requested ? requested : 1u;
    return 0;
}

static void dist_report_prefill_progress(ds4_session *session, uint32_t current, uint32_t total) {
    if (!session) return;
    if (current > (uint32_t)INT_MAX) current = (uint32_t)INT_MAX;
    if (total > (uint32_t)INT_MAX) total = (uint32_t)INT_MAX;
    ds4_session_report_progress(session, "prefill_chunk", (int)current, (int)total);
}

static bool dist_prefill_cancelled(ds4_session *session, char *err, size_t errlen) {
    if (!ds4_session_cancelled(session)) return false;
    if (errlen) snprintf(err, errlen, "interrupted");
    return true;
}

static int dist_coordinator_prefill_prompt_pipelined(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        ds4_dist_route_plan *plan,
        const ds4_tokens *prompt,
        uint32_t span_start,
        uint32_t n_tokens,
        bool defer_captures,
        bool *mutated,
        uint32_t chunk_cap,
        uint64_t session_id,
        uint64_t *request_id,
        float *logits,
        char *err,
        size_t errlen) {
    const uint32_t total = n_tokens;
    if (!prompt ||
        span_start > (uint32_t)prompt->len ||
        n_tokens == 0 ||
        n_tokens > (uint32_t)prompt->len - span_start) {
        if (errlen) snprintf(err, errlen, "invalid distributed pipelined prefill span");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    const uint32_t span_end = span_start + n_tokens;
    const uint32_t chunk_count = (total + chunk_cap - 1u) / chunk_cap;
    const uint64_t hc_values = ds4_engine_hidden_f32_values(state->engine);
    const uint64_t max_hidden_bytes64 = (uint64_t)chunk_cap * hc_values * sizeof(float);
    if (max_hidden_bytes64 > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "distributed coordinator hidden-state chunk is too large");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    const uint32_t max_hidden_bytes = (uint32_t)max_hidden_bytes64;
    uint32_t flow_window = 0;
    if (dist_coordinator_prefill_window(state,
                                        plan,
                                        chunk_count,
                                        &flow_window,
                                        err,
                                        errlen) != 0) {
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }

    ds4_dist_prefill_sender sender;
    if (dist_prefill_sender_init(&sender,
                                 state,
                                 plan,
                                 prompt,
                                 session_id,
                                 plan->entry[0].fd,
                                 chunk_count,
                                 max_hidden_bytes,
                                 err,
                                 errlen) != 0) {
        dist_prefill_sender_destroy(&sender);
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    sender.images = dist_stage_images(session);

    ds4_dist_prefill_result_reader reader;
    memset(&reader, 0, sizeof(reader));
    reader.state = state;
    reader.fd = plan->entry[0].fd;
    reader.progress_session = session;
    reader.first_request_id = *request_id;
    reader.count = chunk_count;
    reader.total_tokens = total;
    reader.chunk_cap = chunk_cap;
    reader.progress_base = span_start;
    reader.progress_total = (uint32_t)prompt->len;
    reader.need_final_output = span_end == reader.progress_total;
    reader.hc_values = hc_values;
    reader.allow_hidden =
        (plan->entry[plan->count - 1u].flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) == 0;
    pthread_mutex_init(&reader.progress_mu, NULL);
    pthread_cond_init(&reader.progress_cv, NULL);
    reader.expected_hashes = calloc(chunk_count, sizeof(reader.expected_hashes[0]));
    if (!reader.expected_hashes) {
        pthread_cond_destroy(&reader.progress_cv);
        pthread_mutex_destroy(&reader.progress_mu);
        dist_prefill_sender_destroy(&sender);
        if (errlen) snprintf(err, errlen, "out of memory allocating distributed prefill hashes");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    const uint64_t first_prefix_hash = dist_token_hash_prefix(prompt->v, span_start);
    uint64_t chunk_prefix_hash = first_prefix_hash;
    for (uint32_t i = 0, hash_pos = span_start; i < chunk_count; i++) {
        const uint32_t remaining = span_end - hash_pos;
        const uint32_t chunk = remaining < chunk_cap ? remaining : chunk_cap;
        chunk_prefix_hash = dist_token_hash_update_span(chunk_prefix_hash,
                                                        prompt->v + hash_pos,
                                                        chunk);
        reader.expected_hashes[i] = chunk_prefix_hash;
        hash_pos += chunk;
    }

    pthread_t reader_tid;
    if (pthread_create(&reader_tid, NULL, dist_prefill_result_reader_main, &reader) != 0) {
        free(reader.expected_hashes);
        pthread_cond_destroy(&reader.progress_cv);
        pthread_mutex_destroy(&reader.progress_mu);
        dist_prefill_sender_destroy(&sender);
        if (errlen) snprintf(err, errlen, "failed to start distributed prefill result reader");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    pthread_t sender_tid;
    if (pthread_create(&sender_tid, NULL, dist_prefill_sender_main, &sender) != 0) {
        dist_prefill_reader_signal_progress(&reader, 0, true);
        pthread_join(reader_tid, NULL);
        free(reader.expected_hashes);
        pthread_cond_destroy(&reader.progress_cv);
        pthread_mutex_destroy(&reader.progress_mu);
        dist_prefill_sender_destroy(&sender);
        if (errlen) snprintf(err, errlen, "failed to start distributed prefill sender");
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }

    DIST_COORD_DEBUG(state,
                     "ds4: distributed coordinator: pipelined prefill %u chunks of up to %u tokens through %u worker%s, first hop %s:%u, send depth %u, flow window %u\n",
                     chunk_count,
                     chunk_cap,
                     plan->count,
                     plan->count == 1u ? "" : "s",
                     plan->entry[0].host,
                     plan->entry[0].port,
                     sender.slot_count,
                     flow_window);

    int rc = 0;
    ds4_dist_session *d = dist_session_with_plan(session, plan);
    double local_eval_sec = 0.0;
    const double pipeline_t0 = dist_now_sec();
    uint32_t pos = span_start;
    uint64_t next_prefix_hash = first_prefix_hash;
    uint32_t reported_chunks = 0;
    uint32_t submitted_chunks = 0;
    const bool ack_only = !getenv("DS4_DIST_DISABLE_PREFILL_ACK_ONLY");
    ds4_session_set_dflash_defer_commit(session, defer_captures);
    while (pos < span_end) {
        if (!dist_prefill_reader_wait_flow_window(&reader,
                                                  submitted_chunks,
                                                  flow_window,
                                                  &reported_chunks)) {
            if (errlen) snprintf(err, errlen, "distributed prefill result reader stopped");
            rc = 1;
            break;
        }
        if (dist_prefill_cancelled(session, err, errlen)) {
            rc = DS4_DIST_PREFILL_INTERRUPTED;
            break;
        }
        const uint32_t remaining = span_end - pos;
        const uint32_t chunk = remaining < chunk_cap ? remaining : chunk_cap;
        const uint64_t hidden_bytes64 = (uint64_t)chunk * hc_values * sizeof(float);
        const uint32_t hidden_bytes = (uint32_t)hidden_bytes64;
        ds4_dist_prefill_send_slot *slot =
            dist_prefill_sender_acquire_slot(&sender, err, errlen);
        if (!slot) {
            rc = 1;
            break;
        }
        dist_prefill_begin_chunk(d, pos, mutated);
        if (pos == 0 && ds4_session_layer_slice_reset(session, err, errlen) != 0) {
            rc = DS4_DIST_LOCAL_EVAL_ERROR;
            break;
        }
        const double local_t0 = dist_now_sec();
        rc = dist_coordinator_eval_local(state, session, prompt->v + pos, chunk, pos,
                                         slot->hidden, false, NULL, err, errlen);
        const double local_t1 = dist_now_sec();
        local_eval_sec += local_t1 - local_t0;
        if (rc != 0) {
            rc = DS4_DIST_LOCAL_EVAL_ERROR;
            break;
        }

        slot->pos = pos;
        slot->n_tokens = chunk;
        slot->hidden_bytes = hidden_bytes;
        slot->request_id = *request_id;
        slot->prefix_hash = next_prefix_hash;
        next_prefix_hash = reader.expected_hashes[submitted_chunks];
        slot->result_hash = next_prefix_hash;
        slot->reset_session = pos == 0;
        slot->ack_only = ack_only && pos + chunk < reader.progress_total;
        rc = dist_prefill_sender_enqueue_slot(&sender, err, errlen);
        if (rc != 0) break;

        (*request_id)++;
        submitted_chunks++;
        if (submitted_chunks == 1u) dist_prefill_reader_start(&reader);
        pos += chunk;
        if (dist_keep_frontier(state, pos)) {
            if (!dist_prefill_reader_wait_frontier(&reader, submitted_chunks)) {
                rc = DS4_DIST_RECV_TRANSPORT_ERROR;
                break;
            }
            dist_prefill_publish(d);
            reported_chunks = submitted_chunks;
            dist_prefill_reader_report(&reader, reported_chunks);
        } else {
            const uint32_t reported_before = reported_chunks;
            dist_prefill_reader_emit_progress(&reader, &reported_chunks);
            if (reported_chunks == reported_before)
                dist_prefill_reader_touch_progress(&reader, reported_chunks);
        }
    }

    if (rc == 0 || submitted_chunks == 0) dist_prefill_sender_finish(&sender);
    else dist_prefill_sender_cancel(&sender);
    if (submitted_chunks == 0) dist_prefill_reader_signal_progress(&reader, 0, true);
    pthread_join(sender_tid, NULL);
    if (rc == 0 && sender.rc != 0) {
        if (errlen) snprintf(err, errlen, "%s",
                             sender.err[0] ? sender.err : "distributed prefill sender failed");
        rc = 1;
    }
    if (rc == 0) {
        while (!dist_prefill_reader_wait_emit_progress(&reader, &reported_chunks)) {
            ;
        }
    }
    pthread_join(reader_tid, NULL);
    if (defer_captures) ds4_session_set_dflash_defer_commit(session, false);
    const double pipeline_t1 = dist_now_sec();
    if (rc == 0 && reader.rc == 0) {
        const double total_sec = pipeline_t1 - pipeline_t0;
        const double sent_mib = (double)sender.send_bytes / (1024.0 * 1024.0);
        fprintf(stderr,
                "ds4: distributed coordinator: handed %u tokens in %u chunks from layers %u:%u to layers %u:%u: "
                "%.2f MiB in %.1f ms (%.2f MiB/s), %s; the prefill took %.3f s, %.3f s of it in this stage's layers\n",
                total,
                chunk_count,
                state->local_start,
                state->local_end,
                plan->entry[0].layer_start,
                plan->entry[0].layer_end,
                sent_mib,
                sender.send_sec * 1e3,
                sender.send_sec > 0.0 ? sent_mib / sender.send_sec : 0.0,
                plan->entry[0].bulk ? "rdma" : "tcp",
                total_sec,
                local_eval_sec);
    }
    if (reader.rc != 0 && rc != DS4_DIST_PREFILL_INTERRUPTED &&
        (rc != DS4_DIST_LOCAL_EVAL_ERROR || reader.rc == DS4_DIST_RECV_REMOTE_ERROR)) {
        if (errlen) snprintf(err, errlen, "%s", reader.err[0] ? reader.err : "distributed pipelined prefill failed");
        rc = reader.rc;
    }
    dist_prefill_sender_destroy(&sender);
    free(reader.expected_hashes);
    pthread_cond_destroy(&reader.progress_cv);
    pthread_mutex_destroy(&reader.progress_mu);
    if (rc != 0) {
        free(reader.final_payload);
        if (submitted_chunks != 0) dist_prefill_drop_first_hop(state, plan);
        return rc;
    }
    if (!reader.need_final_output) return 0;
    const uint32_t logits_bytes =
        (uint32_t)((uint64_t)ds4_engine_vocab_size(state->engine) * sizeof(float));
    if (reader.final_kind == DS4_DIST_RESULT_LOGITS &&
        reader.final_payload_bytes == logits_bytes) {
        memcpy(logits, reader.final_payload, logits_bytes);
        if (logits == session->logits) session->logits_behind = false;
        free(reader.final_payload);
        return 0;
    }
    if (reader.final_kind == DS4_DIST_RESULT_HIDDEN_STATE &&
        reader.final_payload) {
        const uint32_t last_pos = (chunk_count - 1u) * chunk_cap;
        const uint32_t last_tokens = total - last_pos;
        int head_rc = ds4_session_eval_output_head_from_hc(session,
                                                           reader.final_payload,
                                                           last_tokens,
                                                           logits,
                                                           err,
                                                           errlen);
        free(reader.final_payload);
        if (head_rc == 0 && logits == session->logits) session->logits_behind = false;
        return head_rc == 0 ? 0 : DS4_DIST_LOCAL_EVAL_ERROR;
    }
    free(reader.final_payload);
    if (errlen) snprintf(err, errlen, "distributed pipelined prefill did not return a final result");
    return 1;
}

static int dist_coordinator_prefill_prompt_body(
        ds4_dist_coordinator_state *state,
        ds4_session *session,
        ds4_dist_route_plan *plan,
        const ds4_tokens *prompt,
        uint32_t pos,
        uint64_t session_id,
        uint64_t *request_id,
        float *logits,
        bool *mutated,
        char *err,
        size_t errlen) {
    if (dist_prefill_cancelled(session, err, errlen)) return DS4_DIST_PREFILL_INTERRUPTED;
    uint32_t chunk_cap = 0;
    if (dist_coordinator_prefill_chunk_cap(state, session, &chunk_cap, err, errlen) != 0) {
        return DS4_DIST_LOCAL_EVAL_ERROR;
    }
    ds4_dist_session *d = dist_session_with_plan(session, plan);
    const uint32_t prompt_len = (uint32_t)prompt->len;
    const bool captures = dist_span_wants_captures(state, plan, session);
    const uint32_t rows = prompt_len - pos;
    const uint32_t piped = dist_coordinator_prefill_piped_rows(state, plan, session, pos,
                                                              rows, chunk_cap, captures);
    if (piped) {
        const int rc = dist_coordinator_prefill_prompt_pipelined(
            state, session, plan, prompt, pos, piped, captures, mutated, chunk_cap, session_id,
            request_id, logits, err, errlen);
        if (rc != 0) return rc;
        dist_prefill_publish(d);
        if (piped == rows) return 0;
        fprintf(stderr, "ds4: distributed coordinator: %u tokens pipelined; the last %u run span by span, carrying the "
                        "drafter's captures (its window %u)\n", piped, rows - piped, dist_prefill_capture_ring(session));
        pos += piped;
    }
    while (pos < prompt_len) {
        uint32_t remaining = prompt_len - pos;
        uint32_t chunk = remaining < chunk_cap ? remaining : chunk_cap;
        int eval_rc = dist_coordinator_eval_span(state, session, plan,
                                                 prompt->v + pos, chunk, pos,
                                                 session_id, (*request_id)++,
                                                 pos == 0, false, NULL, NULL,
                                                 logits, mutated, err, errlen);
        if (eval_rc != 0) {
            return eval_rc;
        }
        dist_prefill_publish(d);
        pos += chunk;
        dist_report_prefill_progress(session, pos, prompt_len);
    }
    return 0;
}

static int dist_coordinator_prefill_prompt_from(
        ds4_dist_coordinator_state *state, ds4_session *session, ds4_dist_route_plan *plan,
        const ds4_tokens *prompt, uint32_t pos, uint64_t session_id, uint64_t *request_id,
        float *logits, bool *mutated, char *err, size_t errlen) {
    const bool was_prefilling = state->prefilling;
    state->prefilling = true;
    const int rc = dist_coordinator_prefill_prompt_body(state, session, plan, prompt, pos,
                                                       session_id, request_id, logits, mutated,
                                                       err, errlen);
    state->prefilling = was_prefilling;
    return rc;
}

static int dist_coordinator_prefill_prompt(
        ds4_dist_coordinator_state *state, ds4_session *session, ds4_dist_route_plan *plan,
        const ds4_tokens *prompt, uint64_t session_id, uint64_t *request_id,
        float *logits, char *err, size_t errlen) {
    bool mutated = false;
    return dist_coordinator_prefill_prompt_from(state, session, plan, prompt, 0, session_id,
                                                request_id, logits, &mutated, err, errlen);
}

static int dist_replay_check_logits(
        ds4_dist_coordinator_state *state,
        const float *before,
        const float *after) {
    const int vocab = ds4_engine_vocab_size(state->engine);
    float max_abs = 0.0f;
    int max_i = 0;
    uint32_t mismatches = 0;
    for (int i = 0; i < vocab; i++) {
        if (before[i] != after[i]) {
            const float d = fabsf(before[i] - after[i]);
            if (d > max_abs) {
                max_abs = d;
                max_i = i;
            }
            mismatches++;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr,
                "ds4: distributed replay check failed: mismatches=%u max_abs=%g token=%d before=%g after=%g\n",
                mismatches,
                max_abs,
                max_i,
                before[max_i],
                after[max_i]);
        return 1;
    }
    fprintf(stderr, "ds4: distributed replay check passed: logits exact match across reset/replay\n");
    return 0;
}

static int dist_run_coordinator_generation(
        ds4_dist_coordinator_state *state,
        const ds4_dist_generation_options *gen) {
    char err[256];
    ds4_dist_route_plan plan;
    uint64_t plan_generation = 0;
    if (!dist_coordinator_ensure_route(state, &plan, &plan_generation, err, sizeof(err))) {
        fprintf(stderr, "ds4: distributed coordinator: %s\n", err);
        return 1;
    }

    ds4_session *session = NULL;
    if (ds4_session_create(&session, state->engine, gen->ctx_size) != 0) {
        fprintf(stderr, "ds4: distributed coordinator: failed to create local session\n");
        dist_route_plan_free(&plan);
        return 1;
    }

    ds4_tokens prompt = {0};
    if (dist_prompt_is_rendered_chat(gen->prompt)) {
        ds4_tokenize_rendered_chat(state->engine, gen->prompt, &prompt);
    } else {
        ds4_encode_chat_prompt(state->engine, gen->system, gen->prompt, gen->think_mode, &prompt);
    }
    if (prompt.len <= 0) {
        fprintf(stderr, "ds4: distributed coordinator: empty prompt\n");
        ds4_session_free(session);
        dist_route_plan_free(&plan);
        return 1;
    }

    const uint64_t session_id = ((uint64_t)(uint32_t)time(NULL) << 32) ^ (uint64_t)getpid();
    uint64_t request_id = 1;
    float *logits = malloc((size_t)ds4_engine_vocab_size(state->engine) * sizeof(float));
    if (!logits) {
        fprintf(stderr, "ds4: distributed coordinator: out of memory allocating logits\n");
        ds4_tokens_free(&prompt);
        ds4_session_free(session);
        dist_route_plan_free(&plan);
        return 1;
    }

    int prefill_rc = dist_coordinator_prefill_prompt(state,
                                                     session,
                                                     &plan,
                                                     &prompt,
                                                     session_id,
                                                     &request_id,
                                                     logits,
                                                     err,
                                                     sizeof(err));
    if (prefill_rc != 0) {
        fprintf(stderr,
                "ds4: distributed prompt processing failed: %s\n",
                err);
        if (dist_coordinator_rebuild_from_transcript(state,
                                                     session,
                                                     &plan,
                                                     &prompt,
                                                     0,
                                                     session_id,
                                                     &request_id,
                                                     logits,
                                                     NULL,
                                                     dist_rc_route_lost(prefill_rc),
                                                     err,
                                                     sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4: distributed prompt recovery failed: %s\n",
                    err);
            free(logits);
            ds4_tokens_free(&prompt);
            ds4_session_free(session);
            dist_route_plan_free(&plan);
            return 1;
        }
    }

    if (state->replay_check) {
        const size_t logits_bytes = (size_t)ds4_engine_vocab_size(state->engine) * sizeof(logits[0]);
        float *before = malloc(logits_bytes);
        if (!before) {
            fprintf(stderr, "ds4: distributed replay check: out of memory allocating logits copy\n");
            free(logits);
            ds4_tokens_free(&prompt);
            ds4_session_free(session);
            dist_route_plan_free(&plan);
            return 1;
        }
        memcpy(before, logits, logits_bytes);
        int replay_prefill_rc = dist_coordinator_prefill_prompt(state,
                                                                session,
                                                                &plan,
                                                                &prompt,
                                                                session_id,
                                                                &request_id,
                                                                logits,
                                                                err,
                                                                sizeof(err));
        if (replay_prefill_rc != 0) {
            fprintf(stderr,
                    "ds4: distributed replay prompt processing failed: %s\n",
                    err);
            if (dist_coordinator_rebuild_from_transcript(state,
                                                         session,
                                                         &plan,
                                                         &prompt,
                                                         0,
                                                         session_id,
                                                         &request_id,
                                                         logits,
                                                         NULL,
                                                         dist_rc_route_lost(replay_prefill_rc),
                                                         err,
                                                         sizeof(err)) != 0) {
                fprintf(stderr,
                        "ds4: distributed replay recovery failed: %s\n",
                        err);
                free(before);
                free(logits);
                ds4_tokens_free(&prompt);
                ds4_session_free(session);
                dist_route_plan_free(&plan);
                return 1;
            }
        }
        int replay_rc = dist_replay_check_logits(state, before, logits);
        free(before);
        if (replay_rc != 0) {
            free(logits);
            ds4_tokens_free(&prompt);
            ds4_session_free(session);
            dist_route_plan_free(&plan);
            return 1;
        }
    }

    if (gen->dump_logits_path) {
        int rc = dist_write_logits_dump(state, gen, &prompt, &plan, logits);
        free(logits);
        ds4_tokens_free(&prompt);
        ds4_session_free(session);
        dist_route_plan_free(&plan);
        return rc;
    }
    if (gen->dump_logprobs_path) {
        int rc = dist_write_logprobs_dump(state,
                                          gen,
                                          &prompt,
                                          &plan,
                                          session,
                                          session_id,
                                          &request_id,
                                          logits);
        free(logits);
        ds4_tokens_free(&prompt);
        ds4_session_free(session);
        dist_route_plan_free(&plan);
        return rc;
    }

    int generated = 0;
    int max_tokens = gen->n_predict > 0 ? gen->n_predict : 1;
    int room = gen->ctx_size - prompt.len;
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;
    uint64_t rng = gen->seed ? gen->seed :
        ((uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock());
    const int eos = ds4_token_eos(state->engine);
    ds4_tokens transcript = {0};
    ds4_tokens_copy(&transcript, &prompt);
    while (generated < max_tokens) {
        int token = ds4_sample_logits(logits,
                                      ds4_engine_vocab_size(state->engine),
                                      gen->temperature,
                                      0,
                                      gen->top_p,
                                      gen->min_p,
                                      &rng);
        if (token == eos) break;

        size_t len = 0;
        char *text = ds4_token_text(state->engine, token, &len);
        if (len) fwrite(text, 1, len, stdout);
        fflush(stdout);
        free(text);

        uint32_t token_pos = (uint32_t)prompt.len + (uint32_t)generated;
        generated++;
        ds4_tokens_push(&transcript, token);
        if (generated >= max_tokens) break;

        int decode_rc = dist_coordinator_eval_span(state, session, &plan,
                                                   &token, 1, token_pos,
                                                   session_id, request_id++,
                                                   false, false, NULL, NULL,
                                                   logits, NULL, err, sizeof(err));
        if (decode_rc != 0) {
            fprintf(stderr, "\nds4: distributed decode failed: %s\n", err);
            if (dist_coordinator_rebuild_from_transcript(state,
                                                         session,
                                                         &plan,
                                                         &transcript,
                                                         0,
                                                         session_id,
                                                         &request_id,
                                                         logits,
                                                         NULL,
                                                         dist_rc_route_lost(decode_rc),
                                                         err,
                                                         sizeof(err)) != 0) {
                fprintf(stderr, "ds4: distributed decode recovery failed: %s\n", err);
                ds4_tokens_free(&transcript);
                free(logits);
                ds4_tokens_free(&prompt);
                ds4_session_free(session);
                dist_route_plan_free(&plan);
                return 1;
            }
        }
    }
    fputc('\n', stdout);

    ds4_tokens_free(&transcript);
    free(logits);
    ds4_tokens_free(&prompt);
    ds4_session_free(session);
    dist_route_plan_free(&plan);
    return 0;
}

static void dist_coordinator_remove_worker(ds4_dist_coordinator_state *state, int fd) {
    pthread_mutex_lock(&state->mu);
    ds4_dist_worker_entry **link = &state->workers;
    while (*link) {
        ds4_dist_worker_entry *entry = *link;
        if (entry->fd == fd) {
            *link = entry->next;
            state->generation++;
            pthread_cond_broadcast(&state->route_changed);
            fprintf(stderr,
                    "ds4: distributed coordinator: worker %s:%s layers %u:%u%s left the route\n",
                    entry->peer_host,
                    entry->peer_port,
                    entry->layer_start,
                    entry->layer_end,
                    entry->has_output ? "+output" : "");
            pthread_mutex_unlock(&state->mu);
            dist_bulk_unref(entry->bulk);
            free(entry);
            dist_coordinator_report_plan(state);
            return;
        }
        link = &entry->next;
    }
    pthread_mutex_unlock(&state->mu);
}

static void dist_coordinator_monitor_worker_fd(
        ds4_dist_coordinator_state *state,
        int fd,
        const char *peer_host,
        const char *peer_port) {
    for (;;) {
        struct pollfd pfd = {
            .fd = fd,
            .events = 0,
            .revents = 0,
        };
        int rc = poll(&pfd, 1, 1000);
        if (rc < 0) {
            if (errno == EINTR) continue;
            DIST_COORD_DEBUG(state,
                             "ds4: distributed coordinator: worker %s:%s poll failed: %s\n",
                             peer_host,
                             peer_port,
                             strerror(errno));
            break;
        }
        if (rc == 0) continue;
        if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) break;
    }
}

static void *dist_coordinator_client_main(void *arg) {
    ds4_dist_client_ctx *ctx = arg;
    int fd = ctx->fd;
    ds4_dist_coordinator_state *state = ctx->state;
    char peer_host[NI_MAXHOST];
    char peer_port[NI_MAXSERV];
    snprintf(peer_host, sizeof(peer_host), "%s", ctx->peer_host);
    snprintf(peer_port, sizeof(peer_port), "%s", ctx->peer_port);
    free(ctx);

    ds4_dist_hello_fixed hello;
    char model_name[DS4_DIST_MAX_MODEL_NAME + 1u];
    char err[256] = "";
    int rc = dist_recv_hello(fd, &hello, model_name, sizeof(model_name), err, sizeof(err));
    if (rc <= 0) {
        if (rc < 0) fprintf(stderr, "ds4: distributed coordinator: bad HELLO from %s:%s: %s\n", peer_host, peer_port, err);
        close(fd);
        return NULL;
    }
    {
        uint8_t tok[32];
        const int token = ds4_link_token(tok);
        memset(tok, 0, sizeof(tok));
        ds4_dist_hello_answer answer = { htonl(token == 1 ? 1u : 0u), { 0 } };
        ds4_link_nonce(answer.nonce);
        if (token < 0) {
            fprintf(stderr, "ds4: distributed coordinator: DS4_TP_TOKEN is not 64 hex digits\n");
            close(fd);
            return NULL;
        }
        if (dist_write_full(fd, &answer, sizeof(answer)) != 0 ||
            !ds4_link_prove(fd, "ds4 dist v1", "pipeline hello", token == 1 ? 1u : 0u, hello.token_set,
                            0u, 1u, answer.nonce, hello.nonce, err, sizeof(err))) {
            fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port,
                    err[0] ? err : "the HELLO's answer was not sent");
            close(fd);
            return NULL;
        }
    }

    if (hello.model_id != state->model_id) {
        snprintf(err, sizeof(err), "model id mismatch: worker=%u coordinator=%u", hello.model_id, state->model_id);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    const uint32_t kv_bits = ds4_hy4_kv_bits(state->model_id);
    if (!dist_accept_hello_kv(fd, kv_bits, hello.kv_bits, err, sizeof(err))) {
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        if (!hello.kv_bits) dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    const char *expected_model_name = ds4_engine_model_name(state->engine);
    if (!expected_model_name) expected_model_name = "unknown";
    if (strcmp(model_name, expected_model_name) != 0) {
        snprintf(err,
                 sizeof(err),
                 "model family mismatch: worker=%s coordinator=%s",
                 model_name,
                 expected_model_name);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.n_layers != state->n_layers) {
        snprintf(err, sizeof(err), "layer count mismatch: worker=%u coordinator=%u", hello.n_layers, state->n_layers);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.quant_bits != 2u && hello.quant_bits != 4u) {
        snprintf(err, sizeof(err), "unsupported worker quant profile Q%u", hello.quant_bits);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.has_output > 1u) {
        snprintf(err, sizeof(err), "invalid worker output-head flag %u", hello.has_output);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.has_hidden > 1u) {
        snprintf(err, sizeof(err), "invalid worker hidden-state flag %u", hello.has_hidden);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.layer_start >= hello.n_layers || hello.layer_end >= hello.n_layers || hello.layer_end < hello.layer_start) {
        snprintf(err, sizeof(err), "invalid worker layer range %u:%u for %u layers", hello.layer_start, hello.layer_end, hello.n_layers);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.has_output && hello.layer_end + 1u != hello.n_layers) {
        snprintf(err,
                 sizeof(err),
                 "worker output head requires final layer: range=%u:%u layers=%u",
                 hello.layer_start,
                 hello.layer_end,
                 hello.n_layers);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (state->ctx_size != 0 && hello.ctx_size < state->ctx_size) {
        snprintf(err,
                 sizeof(err),
                 "worker context too small: worker=%u coordinator=%u",
                 hello.ctx_size,
                 state->ctx_size);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    if (hello.listen_port == 0 || hello.listen_port > 65535u) {
        snprintf(err, sizeof(err), "invalid worker data listen port %u", hello.listen_port);
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }

    ds4_dist_bulk *bulk = NULL;
    if (state->use_control_for_work && hello.layer_start == state->local_end + 1u &&
        dist_bulk_dial(fd, state->transport, state->rdma_device, state->rdma_gid_index,
                       state->rdma_gid_index_set, state->local_start, state->local_end,
                       hello.layer_start, hello.layer_end, &bulk, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    char hop_hosts[NI_MAXHOST];
    hop_hosts[0] = '\0';
    if (hello.layer_start > state->local_end + 1u && !dist_host_is_loopback(peer_host) &&
        dist_coordinator_query_worker_addrs(fd, peer_host, hop_hosts, sizeof(hop_hosts),
                                            err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: distributed coordinator: rejecting %s:%s: %s\n", peer_host, peer_port, err);
        dist_send_error(fd, err);
        close(fd);
        return NULL;
    }
    dist_coordinator_add_worker_hops(state, fd, peer_host, hop_hosts, peer_port, &hello, model_name, bulk);

    if (state->use_control_for_work) {
        dist_coordinator_monitor_worker_fd(state, fd, peer_host, peer_port);
    } else {
        for (;;) {
            uint32_t type = 0, bytes = 0;
            rc = dist_read_frame_header(fd, &type, &bytes, err, sizeof(err));
            if (rc == 0) break;
            if (rc < 0) {
                fprintf(stderr, "ds4: distributed coordinator: worker %s:%s protocol error: %s\n", peer_host, peer_port, err);
                break;
            }
            if (type == DS4_DIST_MSG_HELLO || type == DS4_DIST_MSG_HY4_HELLO_V2) {
                fprintf(stderr, "ds4: distributed coordinator: worker %s:%s sent duplicate HELLO\n", peer_host, peer_port);
                dist_discard_bytes(fd, bytes);
                break;
            }
            rc = dist_discard_bytes(fd, bytes);
            if (rc <= 0) break;
        }
    }

    dist_coordinator_remove_worker(state, fd);
    close(fd);
    return NULL;
}

static void *dist_coordinator_accept_main(void *arg) {
    ds4_dist_accept_ctx *accept_ctx = arg;
    int listen_fd = accept_ctx->listen_fd;
    ds4_dist_coordinator_state *state = accept_ctx->state;

    for (;;) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof(ss);
        int fd = accept(listen_fd, (struct sockaddr *)&ss, &slen);
        if (fd < 0) {
            if (errno == EINTR) continue;
            if (errno == EBADF || errno == EINVAL) break;
            fprintf(stderr, "ds4: distributed coordinator: accept failed: %s\n", strerror(errno));
            continue;
        }
        dist_set_socket_low_latency(fd);

        ds4_dist_client_ctx *ctx = calloc(1, sizeof(*ctx));
        if (!ctx) {
            fprintf(stderr, "ds4: distributed coordinator: out of memory accepting worker\n");
            close(fd);
            continue;
        }
        ctx->state = state;
        ctx->fd = fd;
        if (getnameinfo((struct sockaddr *)&ss, slen,
                        ctx->peer_host, sizeof(ctx->peer_host),
                        ctx->peer_port, sizeof(ctx->peer_port),
                        NI_NUMERICHOST | NI_NUMERICSERV) != 0) {
            snprintf(ctx->peer_host, sizeof(ctx->peer_host), "unknown");
            snprintf(ctx->peer_port, sizeof(ctx->peer_port), "0");
        }

        pthread_t tid;
        if (pthread_create(&tid, NULL, dist_coordinator_client_main, ctx) != 0) {
            fprintf(stderr, "ds4: distributed coordinator: pthread_create failed\n");
            close(fd);
            free(ctx);
            continue;
        }
        pthread_detach(tid);
    }
    return NULL;
}

static uint64_t dist_make_session_id(const void *ptr) {
    uint64_t id = ((uint64_t)(uint32_t)time(NULL) << 32) ^ (uint64_t)getpid();
    id ^= ((uint64_t)(uintptr_t)ptr << 17) ^ (uint64_t)(uintptr_t)ptr;
    id ^= (uint64_t)clock();
    return id ? id : 1u;
}

static bool dist_route_registrations_live_locked(const ds4_dist_coordinator_state *state,
                                                 const ds4_dist_route_plan *plan) {
    if (state->shutting_down || (plan->count && state->use_control_for_work && plan->entry[0].fd < 0))
        return false;
    for (uint32_t i = 0; i < plan->count; i++) {
        const ds4_dist_worker_entry *worker = state->workers;
        while (worker && worker->registration != plan->entry[i].registration) worker = worker->next;
        if (!worker) return false;
    }
    return true;
}

static bool dist_session_keeps_route_locked(const ds4_dist_session *d,
                                            const ds4_dist_coordinator_state *state) {
    return d->plan_ready && !state->shutting_down &&
        (!d->plan.count || !state->use_control_for_work || d->plan.entry[0].fd >= 0) &&
        (d->plan_generation == state->generation ||
         (d->plan_produces_checkpoint && dist_route_registrations_live_locked(state, &d->plan)));
}

static int dist_session_ensure_route(ds4_dist_session *d, char *err, size_t errlen) {
    if (!d) {
        if (errlen) snprintf(err, errlen, "missing distributed session");
        return 1;
    }
    ds4_dist_coordinator_state *state = &d->route->state;
    pthread_mutex_lock(&state->mu);
    uint64_t generation = state->generation;
    const bool keep = dist_session_keeps_route_locked(d, state);
    pthread_mutex_unlock(&state->mu);
    if (keep) {
        d->plan_generation = generation;
        return 0;
    }
    d->plan_produces_checkpoint = false;
    dist_route_plan_free(&d->plan);
    if (!dist_coordinator_ensure_route(state, &d->plan, &generation, err, errlen)) {
        d->plan_ready = false;
        d->plan_generation = 0;
        return 1;
    }
    d->plan_ready = true;
    d->plan_generation = generation;
    return 0;
}

static int dist_write_snapshot_load_begin(
        int fd,
        const ds4_dist_snapshot_begin_fixed *begin,
        const int *tokens) {
    uint64_t token_bytes64 = (uint64_t)begin->token_count * sizeof(uint32_t);
    if (token_bytes64 > UINT32_MAX ||
        begin->token_bytes != (uint32_t)token_bytes64 ||
        begin->message_bytes != 0)
        return -1;
    uint64_t frame_bytes64 = sizeof(*begin) + token_bytes64;
    if (frame_bytes64 > UINT32_MAX) return -1;
    ds4_dist_snapshot_begin_fixed wire = *begin;
    dist_snapshot_begin_to_wire(&wire);
    if (dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_LOAD_BEGIN,
                                (uint32_t)frame_bytes64) != 0)
        return -1;
    if (dist_write_full(fd, &wire, sizeof(wire)) != 0) return -1;
    for (uint32_t i = 0; i < begin->token_count; i++) {
        uint32_t t = htonl((uint32_t)tokens[i]);
        if (dist_write_full(fd, &t, sizeof(t)) != 0) return -1;
    }
    return 1;
}

static int dist_read_snapshot_begin_frame(
        int fd,
        ds4_dist_snapshot_begin_fixed *begin,
        char *msg,
        size_t msg_cap,
        char *err,
        size_t errlen) {
    if (msg_cap) msg[0] = '\0';
    uint32_t type = 0, bytes = 0;
    int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
    if (rc <= 0) {
        if (rc == 0 && errlen) snprintf(err, errlen, "distributed worker closed snapshot connection");
        return 1;
    }
    if (type != DS4_DIST_MSG_SNAPSHOT_BEGIN ||
        bytes < sizeof(ds4_dist_snapshot_begin_fixed)) {
        dist_discard_bytes(fd, bytes);
        if (errlen) snprintf(err, errlen, "distributed worker returned invalid snapshot frame");
        return 1;
    }
    rc = dist_read_full(fd, begin, sizeof(*begin));
    if (rc <= 0) {
        if (errlen) snprintf(err, errlen, "failed to read distributed snapshot header");
        return 1;
    }
    dist_snapshot_begin_from_wire(begin);
    uint32_t body = bytes - (uint32_t)sizeof(*begin);
    uint64_t expected_token_bytes = (uint64_t)begin->token_count * sizeof(uint32_t);
    if (expected_token_bytes > UINT32_MAX ||
        begin->token_bytes != (uint32_t)expected_token_bytes ||
        begin->token_bytes > body ||
        begin->message_bytes > body - begin->token_bytes) {
        dist_discard_bytes(fd, body);
        if (errlen) snprintf(err, errlen, "invalid distributed snapshot response header");
        return 1;
    }
    if (begin->token_bytes != 0) {
        rc = dist_discard_bytes(fd, begin->token_bytes);
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to discard distributed snapshot response tokens");
            return 1;
        }
        body -= begin->token_bytes;
    }
    if (begin->message_bytes != 0) {
        uint32_t n = begin->message_bytes;
        uint32_t copy = msg_cap && n < msg_cap ? n : (msg_cap ? (uint32_t)msg_cap - 1u : 0u);
        if (copy != 0) {
            rc = dist_read_full(fd, msg, copy);
            if (rc <= 0) {
                if (errlen) snprintf(err, errlen, "failed to read distributed snapshot response message");
                return 1;
            }
            msg[copy] = '\0';
        }
        if (n > copy) {
            rc = dist_discard_bytes(fd, n - copy);
            if (rc <= 0) {
                if (errlen) snprintf(err, errlen, "failed to discard distributed snapshot response message");
                return 1;
            }
        }
        body -= n;
    }
    if (body != 0) {
        rc = dist_discard_bytes(fd, body);
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to discard trailing distributed snapshot response bytes");
            return 1;
        }
    }
    return 0;
}

static int dist_read_snapshot_done_frame(
        int fd,
        uint64_t request_id,
        bool *acknowledged,
        char *err,
        size_t errlen) {
    if (acknowledged) *acknowledged = false;
    uint32_t type = 0, bytes = 0;
    int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
    if (rc <= 0) {
        if (rc == 0 && errlen) snprintf(err, errlen, "distributed worker closed before snapshot completion");
        return 1;
    }
    if (type != DS4_DIST_MSG_SNAPSHOT_DONE ||
        bytes < sizeof(ds4_dist_snapshot_done_fixed)) {
        dist_discard_bytes(fd, bytes);
        if (errlen) snprintf(err, errlen, "distributed worker returned invalid snapshot completion frame");
        return 1;
    }
    ds4_dist_snapshot_done_fixed done;
    rc = dist_read_full(fd, &done, sizeof(done));
    if (rc <= 0) {
        if (errlen) snprintf(err, errlen, "failed to read distributed snapshot completion");
        return 1;
    }
    dist_snapshot_done_from_wire(&done);
    uint32_t body = bytes - (uint32_t)sizeof(done);
    char msg[256];
    msg[0] = '\0';
    if (done.message_bytes > body) {
        dist_discard_bytes(fd, body);
        if (errlen) snprintf(err, errlen, "invalid distributed snapshot completion message");
        return 1;
    }
    if (done.message_bytes != 0) {
        uint32_t copy = done.message_bytes < sizeof(msg) ?
            done.message_bytes : (uint32_t)sizeof(msg) - 1u;
        rc = dist_read_full(fd, msg, copy);
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to read distributed snapshot completion message");
            return 1;
        }
        msg[copy] = '\0';
        if (done.message_bytes > copy) {
            rc = dist_discard_bytes(fd, done.message_bytes - copy);
            if (rc <= 0) {
                if (errlen) snprintf(err, errlen, "failed to discard distributed snapshot completion message");
                return 1;
            }
        }
        body -= done.message_bytes;
    }
    if (body != 0) {
        rc = dist_discard_bytes(fd, body);
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to discard trailing distributed snapshot completion bytes");
            return 1;
        }
    }
    uint64_t got_request = dist_u64_from_halves(done.request_hi, done.request_lo);
    if (got_request != request_id) {
        if (errlen) snprintf(err, errlen, "distributed snapshot completion request mismatch");
        return 1;
    }
    if (acknowledged) *acknowledged = true;
    if (done.status != 0) {
        if (errlen) snprintf(err, errlen, "%s",
                             msg[0] ? msg : "distributed worker failed snapshot request");
        return 1;
    }
    return 0;
}

static int dist_receive_snapshot_chunks_to_file(
        int fd,
        uint64_t request_id,
        FILE *fp,
        uint64_t payload_bytes,
        char *err,
        size_t errlen) {
    uint8_t *buf = malloc(DS4_DIST_SNAPSHOT_CHUNK_BYTES);
    if (!buf) {
        if (errlen) snprintf(err, errlen, "out of memory receiving distributed KV shard");
        return 1;
    }
    uint64_t received = 0;
    int fail = 0;
    while (!fail && received < payload_bytes) {
        uint32_t type = 0, bytes = 0;
        int rc = dist_read_frame_header(fd, &type, &bytes, err, errlen);
        if (rc <= 0) {
            if (rc == 0 && errlen) snprintf(err, errlen, "distributed worker closed while sending KV shard");
            fail = 1;
            break;
        }
        if (type != DS4_DIST_MSG_SNAPSHOT_CHUNK ||
            bytes < sizeof(ds4_dist_snapshot_chunk_fixed)) {
            dist_discard_bytes(fd, bytes);
            if (errlen) snprintf(err, errlen, "expected distributed KV shard chunk");
            fail = 1;
            break;
        }
        ds4_dist_snapshot_chunk_fixed chunk;
        rc = dist_read_full(fd, &chunk, sizeof(chunk));
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to read distributed KV shard chunk header");
            fail = 1;
            break;
        }
        dist_snapshot_chunk_from_wire(&chunk);
        uint64_t got_request = dist_u64_from_halves(chunk.request_hi,
                                                    chunk.request_lo);
        uint32_t chunk_bytes = bytes - (uint32_t)sizeof(chunk);
        if (got_request != request_id ||
            chunk.chunk_bytes != chunk_bytes ||
            chunk_bytes > DS4_DIST_SNAPSHOT_CHUNK_BYTES ||
            chunk_bytes > payload_bytes - received) {
            dist_discard_bytes(fd, chunk_bytes);
            if (errlen) snprintf(err, errlen, "invalid distributed KV shard chunk");
            fail = 1;
            break;
        }
        rc = dist_read_full(fd, buf, chunk_bytes);
        if (rc <= 0) {
            if (errlen) snprintf(err, errlen, "failed to read distributed KV shard chunk");
            fail = 1;
            break;
        }
        if (fwrite(buf, 1, chunk_bytes, fp) != chunk_bytes) {
            if (errlen) snprintf(err, errlen, "failed to write distributed KV shard");
            fail = 1;
            break;
        }
        received += chunk_bytes;
    }
    free(buf);
    return fail;
}

static uint64_t dist_kv_state_bytes(uint32_t ratio, uint32_t head_dim, bool *ok) {
    const uint32_t coff = ratio == 4u ? 2u : 1u;
    uint64_t bytes = 0;
    uint64_t tmp = 0;
    if (!dist_u64_mul(coff, head_dim, &tmp) ||
        !dist_u64_mul(tmp, coff, &tmp) ||
        !dist_u64_mul(tmp, ratio, &tmp) ||
        !dist_u64_mul(tmp, sizeof(float), &bytes)) {
        if (ok) *ok = false;
        return 0;
    }
    return bytes;
}

static bool dist_kv_layer_tensor_bytes(
        ds4_engine *engine,
        const ds4_dist_kv_layout *layout,
        uint32_t layer,
        uint32_t n_comp,
        uint32_t n_index_comp,
        uint64_t *out) {
    if (!layout || !out) return false;
    if (ds4_engine_is_glm_dsa(engine)) {
        return ds4_engine_glm_layer_payload_bytes(engine,
                                                  layer,
                                                  layout->raw_live,
                                                  layout->head_dim,
                                                  layout->indexer_head_dim,
                                                  n_comp,
                                                  n_index_comp,
                                                  layout->packed != 0,
                                                  out);
    }
    if (ds4_engine_is_deepseek41(engine)) {
        return ds4_engine_ds41_layer_payload_bytes(engine, layer, layout->raw_live,
                                                   n_comp, n_index_comp, layout->packed != 0, out);
    }
    uint64_t bytes = 0;
    uint64_t tmp = 0;
    const uint64_t kv_row = layout->packed ? ds4_engine_v4_kv_row_bytes(true)
                                           : (uint64_t)layout->head_dim * sizeof(float);
    const uint64_t index_row = layout->packed ? ds4_engine_v4_index_row_bytes(true)
                                              : (uint64_t)layout->indexer_head_dim * sizeof(float);
    if (!dist_u64_mul(layout->raw_live, kv_row, &tmp) ||
        !dist_u64_add(&bytes, tmp))
        return false;

    const uint32_t ratio = ds4_engine_layer_compress_ratio(engine, layer);
    if (ratio != 0) {
        if (!dist_u64_mul(n_comp, kv_row, &tmp) ||
            !dist_u64_add(&bytes, tmp))
            return false;
        bool ok = true;
        const uint64_t attn_state = dist_kv_state_bytes(ratio, layout->head_dim, &ok);
        if (!ok ||
            !dist_u64_add(&bytes, attn_state) ||
            !dist_u64_add(&bytes, attn_state))
            return false;
        if (ratio == 4u) {
            if (!dist_u64_mul(n_index_comp, index_row, &tmp) ||
                !dist_u64_add(&bytes, tmp))
                return false;
            const uint64_t index_state =
                dist_kv_state_bytes(ratio, layout->indexer_head_dim, &ok);
            if (!ok ||
                !dist_u64_add(&bytes, index_state) ||
                !dist_u64_add(&bytes, index_state))
                return false;
        }
    }

    *out = bytes;
    return true;
}

static bool dist_kv_layout_matches(
        const ds4_dist_kv_layout *a,
        const ds4_dist_kv_layout *b) {
    return a->ctx == b->ctx &&
           a->prefill_cap == b->prefill_cap &&
           a->raw_cap == b->raw_cap &&
           a->raw_window == b->raw_window &&
           a->comp_cap == b->comp_cap &&
           a->token_count == b->token_count &&
           a->n_layers == b->n_layers &&
           a->head_dim == b->head_dim &&
           a->indexer_head_dim == b->indexer_head_dim &&
           a->raw_live == b->raw_live &&
           a->packed == b->packed;
}

static bool dist_kv_raw_live_valid(ds4_engine *engine, const ds4_dist_kv_layout *layout) {
    if (!layout || layout->raw_window == 0 || layout->raw_cap == 0) return false;
    const uint32_t max_live =
        layout->token_count < layout->raw_window ? layout->token_count : layout->raw_window;
    if (ds4_engine_is_glm_dsa(engine)) {
        return layout->raw_live <= max_live &&
               layout->raw_live <= layout->raw_cap;
    }
    return layout->raw_live == max_live && layout->raw_live <= layout->raw_cap;
}

static int dist_kv_parse_layer_payload(
        ds4_engine *engine,
        FILE *fp,
        uint64_t bytes,
        uint32_t expected_start,
        uint32_t expected_end,
        ds4_dist_kv_layout *layout,
        bool *layout_set,
        uint32_t *n_comp,
        uint32_t *n_index_comp,
        ds4_dist_kv_shard_file *shard,
        char *err,
        size_t errlen) {
    if (dist_rewind_file(fp, "distributed KV shard", err, errlen) != 0)
        return 1;
    uint64_t remaining = bytes;
    uint32_t h[DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS; i++) {
        if (dist_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0)
            return 1;
    }
    if (h[0] != DS4_SESSION_LAYER_PAYLOAD_MAGIC ||
        (h[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION && h[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED) ||
        (h[1] == DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED && !ds4_engine_packs_records(engine))) {
        if (errlen) snprintf(err, errlen, "unsupported distributed KV layer payload");
        return 1;
    }
    ds4_dist_kv_layout got = {
        .ctx = h[2],
        .prefill_cap = h[3],
        .raw_cap = h[4],
        .raw_window = h[5],
        .comp_cap = h[6],
        .token_count = h[7],
        .n_layers = h[8],
        .head_dim = h[9],
        .indexer_head_dim = h[10],
        .vocab = layout ? layout->vocab : 0,
        .raw_live = h[13],
        .packed = h[1] == DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED,
    };
    const uint32_t layer_start = h[11];
    const uint32_t layer_end = h[12];
    if (layer_start != expected_start ||
        layer_end != expected_end ||
        layer_start > layer_end ||
        layer_end >= got.n_layers) {
        if (errlen) snprintf(err, errlen, "distributed KV shard range mismatch");
        return 1;
    }
    if (got.n_layers != (uint32_t)ds4_engine_layer_count(engine) ||
        !dist_kv_raw_live_valid(engine, &got)) {
        if (errlen) snprintf(err, errlen, "distributed KV shard layout is invalid");
        return 1;
    }
    if (layout_set && *layout_set) {
        if (!dist_kv_layout_matches(layout, &got)) {
            if (errlen) snprintf(err, errlen, "distributed KV shards use different layouts");
            return 1;
        }
    } else if (layout && layout_set) {
        const uint32_t vocab = layout->vocab;
        *layout = got;
        layout->vocab = vocab;
        *layout_set = true;
    }

    const uint32_t slice_layers = layer_end - layer_start + 1u;
    for (uint32_t i = 0; i < slice_layers; i++) {
        const uint32_t il = layer_start + i;
        if (dist_payload_read_u32(fp, &n_comp[il], &remaining, err, errlen) != 0)
            return 1;
        if (n_comp[il] > got.comp_cap) {
            if (errlen) snprintf(err, errlen, "distributed KV shard has invalid compressed row count");
            return 1;
        }
    }
    for (uint32_t i = 0; i < slice_layers; i++) {
        const uint32_t il = layer_start + i;
        if (dist_payload_read_u32(fp, &n_index_comp[il], &remaining, err, errlen) != 0)
            return 1;
        if (n_index_comp[il] > got.comp_cap) {
            if (errlen) snprintf(err, errlen, "distributed KV shard has invalid indexer row count");
            return 1;
        }
    }

    off_t tensor_pos = ftello(fp);
    if (tensor_pos < 0) {
        if (errlen) snprintf(err, errlen, "failed to locate distributed KV shard tensors");
        return 1;
    }
    uint64_t expected_tensor_bytes = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        uint64_t layer_bytes = 0;
        if (!dist_kv_layer_tensor_bytes(engine, &got, il,
                                        n_comp[il], n_index_comp[il],
                                        &layer_bytes) ||
            !dist_u64_add(&expected_tensor_bytes, layer_bytes)) {
            if (errlen) snprintf(err, errlen, "distributed KV shard tensor size overflow");
            return 1;
        }
    }
    if (remaining != expected_tensor_bytes) {
        if (errlen) snprintf(err, errlen, "distributed KV shard tensor byte count mismatch");
        return 1;
    }
    if (shard) {
        shard->layer_start = layer_start;
        shard->layer_end = layer_end;
        shard->tensor_offset = (uint64_t)tensor_pos;
        shard->tensor_bytes = remaining;
    }
    return 0;
}

static int dist_kv_write_session_header(
        FILE *fp,
        const ds4_dist_kv_layout *layout,
        char *err,
        size_t errlen) {
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC,
        layout->packed ? DS4_SESSION_PAYLOAD_VERSION_PACKED : DS4_SESSION_PAYLOAD_VERSION,
        layout->ctx,
        layout->prefill_cap,
        layout->raw_cap,
        layout->raw_window,
        layout->comp_cap,
        layout->token_count,
        layout->n_layers,
        layout->head_dim,
        layout->indexer_head_dim,
        layout->vocab,
        layout->raw_live,
    };
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (dist_payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    }
    return 0;
}

static int dist_kv_write_layer_header(
        FILE *fp,
        const ds4_dist_kv_layout *layout,
        uint32_t layer_start,
        uint32_t layer_end,
        const uint32_t *n_comp,
        const uint32_t *n_index_comp,
        char *err,
        size_t errlen) {
    const uint32_t h[DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_LAYER_PAYLOAD_MAGIC,
        layout->packed ? DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED : DS4_SESSION_LAYER_PAYLOAD_VERSION,
        layout->ctx,
        layout->prefill_cap,
        layout->raw_cap,
        layout->raw_window,
        layout->comp_cap,
        layout->token_count,
        layout->n_layers,
        layout->head_dim,
        layout->indexer_head_dim,
        layer_start,
        layer_end,
        layout->raw_live,
    };
    for (uint32_t i = 0; i < DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS; i++) {
        if (dist_payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    }
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (dist_payload_write_u32(fp, n_comp[il], err, errlen) != 0) return 1;
    }
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (dist_payload_write_u32(fp, n_index_comp[il], err, errlen) != 0) return 1;
    }
    return 0;
}

static uint32_t dist_kv_route_shard_count(const ds4_dist_session *d) {
    return d ? 1u + d->plan.count : 0u;
}

static void dist_kv_route_shard(
        const ds4_dist_session *d,
        uint32_t shard,
        uint32_t *layer_start,
        uint32_t *layer_end,
        const ds4_dist_route_entry **entry) {
    if (entry) *entry = NULL;
    if (shard == 0) {
        if (layer_start) *layer_start = d->route->state.local_start;
        if (layer_end) *layer_end = d->route->state.local_end;
        return;
    }
    const ds4_dist_route_entry *e = &d->plan.entry[shard - 1u];
    if (layer_start) *layer_start = e->layer_start;
    if (layer_end) *layer_end = e->layer_end;
    if (entry) *entry = e;
}

static int dist_kv_route_validate(
        const ds4_dist_session *d,
        char *err,
        size_t errlen) {
    if (!d || d->route->state.n_layers == 0 ||
        d->route->state.local_start != 0 ||
        d->route->state.local_end >= d->route->state.n_layers) {
        if (errlen) snprintf(err, errlen, "distributed KV route does not start at layer 0");
        return 1;
    }
    uint32_t prev = d->route->state.local_end;
    for (uint32_t i = 0; i < d->plan.count; i++) {
        const ds4_dist_route_entry *e = &d->plan.entry[i];
        if (prev == UINT32_MAX ||
            e->layer_start != prev + 1u ||
            e->layer_end < e->layer_start ||
            e->layer_end >= d->route->state.n_layers) {
            if (errlen) snprintf(err, errlen, "distributed KV route is not contiguous");
            return 1;
        }
        prev = e->layer_end;
    }
    if (prev + 1u != d->route->state.n_layers) {
        if (errlen) snprintf(err, errlen, "distributed KV route does not cover all layers");
        return 1;
    }
    return 0;
}

static void dist_kv_shards_close(ds4_dist_kv_shard_file *shards, uint32_t count) {
    if (!shards) return;
    for (uint32_t i = 0; i < count; i++) {
        if (shards[i].fp) fclose(shards[i].fp);
    }
}

static int dist_save_remote_shard_to_file(
        ds4_dist_session *d,
        const ds4_dist_route_entry *entry,
        const ds4_tokens *tokens,
        uint64_t token_hash,
        FILE *fp,
        uint64_t *payload_bytes_out,
        uint64_t max_bytes,
        uint64_t proven,
        uint64_t *at_least,
        char *err,
        size_t errlen) {
    if (payload_bytes_out) *payload_bytes_out = 0;
    uint64_t request_id = d->route->snapshot_request_id++;
    int fd = dist_connect_hop_hosts(entry->host, (int)entry->port, err, errlen);
    if (fd < 0) return 1;

    ds4_dist_snapshot_req_fixed req;
    memset(&req, 0, sizeof(req));
    req.model_id = d->route->state.model_id;
    dist_u64_to_halves(d->session_id, &req.session_hi, &req.session_lo);
    dist_u64_to_halves(request_id, &req.request_hi, &req.request_lo);
    dist_u64_to_halves(token_hash, &req.token_hash_hi, &req.token_hash_lo);
    req.token_count = (uint32_t)tokens->len;
    req.layer_start = entry->layer_start;
    req.layer_end = entry->layer_end;
    ds4_dist_snapshot_req_fixed wire = req;
    dist_snapshot_req_to_wire(&wire);
    int rc = 1;
    if (dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_SAVE_REQ,
                                (uint32_t)sizeof(wire)) != 0 ||
        dist_write_full(fd, &wire, sizeof(wire)) != 0) {
        if (errlen) snprintf(err, errlen, "failed to request distributed KV shard");
        goto cleanup;
    }

    ds4_dist_snapshot_begin_fixed begin;
    char msg[256];
    if (dist_read_snapshot_begin_frame(fd, &begin, msg, sizeof(msg),
                                       err, errlen) != 0)
        goto cleanup;
    if (begin.status != 0) {
        if (errlen) snprintf(err, errlen, "%s",
                             msg[0] ? msg : "distributed worker refused KV snapshot");
        goto cleanup;
    }
    const uint64_t payload_bytes = dist_u64_from_halves(begin.payload_hi,
                                                        begin.payload_lo);
    uint64_t got_session = dist_u64_from_halves(begin.session_hi, begin.session_lo);
    uint64_t got_request = dist_u64_from_halves(begin.request_hi, begin.request_lo);
    uint64_t got_hash = dist_u64_from_halves(begin.token_hash_hi, begin.token_hash_lo);
    if (begin.model_id != d->route->state.model_id ||
        got_session != d->session_id ||
        got_request != request_id ||
        got_hash != token_hash ||
        (begin.token_count != 0 && begin.token_count != (uint32_t)tokens->len) ||
        begin.layer_start != entry->layer_start ||
        begin.layer_end != entry->layer_end) {
        if (errlen) snprintf(err, errlen, "distributed KV shard metadata mismatch");
        goto cleanup;
    }
    if (max_bytes) {
        const uint64_t shard_layers =
            (uint64_t)entry->layer_end - (uint64_t)entry->layer_start + 1u;
        const uint64_t shard_header =
            ((uint64_t)DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS + 2u * shard_layers) *
            sizeof(uint32_t);
        const uint64_t shard_tensor =
            payload_bytes > shard_header ? payload_bytes - shard_header : 0;
        if (proven + shard_tensor > max_bytes) {
            if (at_least) *at_least = proven + shard_tensor;
            if (errlen)
                snprintf(err, errlen,
                         "distributed KV payload is at least %.2f MiB, over the %.2f MiB allowed",
                         (double)(proven + shard_tensor) / (1024.0 * 1024.0),
                         (double)max_bytes / (1024.0 * 1024.0));
            rc = 2;
            goto cleanup;
        }
    }
    if (dist_receive_snapshot_chunks_to_file(fd, request_id, fp,
                                             payload_bytes, err, errlen) != 0)
        goto cleanup;
    if (dist_read_snapshot_done_frame(fd, request_id, NULL, err, errlen) != 0)
        goto cleanup;
    if (payload_bytes_out) *payload_bytes_out = payload_bytes;
    rc = 0;

cleanup:
    close(fd);
    return rc;
}

static int dist_prepare_shard_from_session_payload(
        ds4_dist_session *d,
        FILE *src,
        uint64_t *remaining,
        const ds4_dist_kv_layout *layout,
        const uint32_t *n_comp,
        const uint32_t *n_index_comp,
        uint32_t layer_start,
        uint32_t layer_end,
        FILE **tmp_out,
        uint64_t *payload_bytes_out,
        char *err,
        size_t errlen) {
    if (tmp_out) *tmp_out = NULL;
    if (payload_bytes_out) *payload_bytes_out = 0;
    FILE *tmp = dist_tmpfile_or_err("distributed KV shard", err, errlen);
    if (!tmp) return 1;

    int rc = 1;
    if (dist_kv_write_layer_header(tmp, layout, layer_start, layer_end,
                                   n_comp, n_index_comp, err, errlen) != 0)
        goto cleanup;
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        uint64_t layer_bytes = 0;
        if (!dist_kv_layer_tensor_bytes(d->route->state.engine, layout, il,
                                        n_comp[il], n_index_comp[il],
                                        &layer_bytes)) {
            if (errlen) snprintf(err, errlen, "distributed KV layer byte count overflow");
            goto cleanup;
        }
        if (dist_payload_copy_bytes(src, tmp, layer_bytes, remaining, err, errlen) != 0)
            goto cleanup;
    }
    uint64_t bytes = 0;
    if (dist_measure_file(tmp, &bytes, "distributed KV shard", err, errlen) != 0 ||
        dist_rewind_file(tmp, "distributed KV shard", err, errlen) != 0)
        goto cleanup;
    *tmp_out = tmp;
    if (payload_bytes_out) *payload_bytes_out = bytes;
    rc = 0;

cleanup:
    if (rc != 0) fclose(tmp);
    return rc;
}

static int dist_probe_ordered_restore(int fd, const uint8_t nonce[DS4_LINK_NONCE],
                                      unsigned timeout_ms, char *err, size_t errlen) {
    struct timeval previous, timeout = {
        .tv_sec = timeout_ms / 1000u, .tv_usec = (timeout_ms % 1000u) * 1000u,
    };
    socklen_t len = sizeof(previous);
    if (getsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &previous, &len) != 0 ||
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0) {
        if (errlen) snprintf(err, errlen, "failed to set distributed KV restore probe timeout");
        return 1;
    }
    const bool accepted =
        dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_ORDERED_PROBE, DS4_LINK_NONCE) == 0 &&
        dist_write_full(fd, nonce, DS4_LINK_NONCE) == 0 &&
        dist_read_snapshot_done_frame(fd, 0, NULL, err, errlen) == 0;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &previous, sizeof(previous)) != 0 || !accepted) {
        if (errlen) snprintf(err, errlen, "worker did not acknowledge ordered distributed KV restore");
        return 1;
    }
    return 0;
}

typedef struct {
    FILE *source;
    uint64_t remaining;
    CC_SHA256_CTX sha;
} dist_shard_digest;

static int dist_shard_digest_read(void *cookie, char *buffer, int size) {
    dist_shard_digest *d = cookie;
    const size_t want = d->remaining < (uint64_t)size ? (size_t)d->remaining : (size_t)size;
    if (!want) return 0;
    const size_t got = fread(buffer, 1, want, d->source);
    if (ferror(d->source)) return -1;
    if (got != 0 && !CC_SHA256_Update(&d->sha, buffer, (CC_LONG)got)) {
        errno = EIO;
        return -1;
    }
    d->remaining -= got;
    return (int)got;
}

static FILE *dist_shard_digest_open(dist_shard_digest *d, FILE *source, uint64_t bytes, char *sha256) {
    sha256[0] = '\0';
    d->source = source;
    d->remaining = bytes;
    if (!CC_SHA256_Init(&d->sha)) return NULL;
    FILE *fp = funopen(d, dist_shard_digest_read, NULL, NULL, NULL);
    if (fp && setvbuf(fp, NULL, _IONBF, 0) != 0) {
        fclose(fp);
        return NULL;
    }
    return fp;
}

static bool dist_shard_digest_finish(dist_shard_digest *d, FILE *fp, bool complete, char *sha256) {
    const bool valid = complete && !ferror(fp) && d->remaining == 0;
    if (fclose(fp) != 0 || !valid) return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    if (!CC_SHA256_Final(digest, &d->sha)) return false;
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(digest); i++) {
        sha256[2 * i] = hex[digest[i] >> 4];
        sha256[2 * i + 1] = hex[digest[i] & 15];
    }
    sha256[sizeof(digest) * 2] = '\0';
    return true;
}

int ds4_dist_restore_layer_payload(ds4_session *s, FILE *fp, uint64_t bytes,
                                  const int *tokens, uint32_t rows, uint32_t first, uint32_t last,
                                  bool *changed, char *sha256, char *err, size_t errlen) {
    if (!sha256) return ds4_session_restore_layer_payload(s, fp, bytes, tokens, rows, first, last, changed, err, errlen);
    dist_shard_digest d;
    FILE *reader = dist_shard_digest_open(&d, fp, bytes, sha256);
    if (!reader) {
        *changed = false;
        payload_set_err(err, errlen, "failed to open Muse shard proof reader");
        return 1;
    }
    const int rc = ds4_session_restore_layer_payload(s, reader, bytes, tokens, rows, first, last, changed, err, errlen);
    if (!dist_shard_digest_finish(&d, reader, rc == 0, sha256) && rc == 0) {
        payload_set_err(err, errlen, "Muse shard proof did not cover the complete restored payload");
        return 1;
    }
    return rc;
}

static int dist_load_remote_shard_from_payload(
        ds4_dist_session *d,
        int fd,
        const ds4_dist_route_entry *entry,
        uint64_t restore_diag,
        const int *tokens,
        uint32_t token_count,
        uint64_t token_hash,
        FILE *fp,
        uint64_t payload_bytes,
        char *err,
        size_t errlen) {
    if (d->route->request_id == 0 || d->route->request_id >= DS4_DIST_LEGACY_SNAPSHOT_ID) {
        if (errlen) snprintf(err, errlen, "distributed snapshot load request ID is out of range");
        return 1;
    }
    const uint64_t request_id = d->route->request_id++;

    ds4_dist_snapshot_begin_fixed begin;
    memset(&begin, 0, sizeof(begin));
    begin.model_id = d->route->state.model_id;
    dist_u64_to_halves(d->session_id, &begin.session_hi, &begin.session_lo);
    dist_u64_to_halves(request_id, &begin.request_hi, &begin.request_lo);
    dist_u64_to_halves(token_hash, &begin.token_hash_hi, &begin.token_hash_lo);
    begin.token_count = token_count;
    begin.layer_start = entry->layer_start;
    begin.layer_end = entry->layer_end;
    dist_u64_to_halves(payload_bytes, &begin.payload_hi, &begin.payload_lo);
    begin.token_bytes = token_count * sizeof(uint32_t);

    if (dist_write_snapshot_load_begin(fd, &begin, tokens) <= 0) {
        if (errlen) snprintf(err, errlen, "failed to send distributed KV shard restore request");
        return 1;
    }
    char sha256[DS4_SHARD_SHA256_HEX_SIZE];
    int sent;
    if (restore_diag) {
        dist_shard_digest d;
        FILE *reader = dist_shard_digest_open(&d, fp, payload_bytes, sha256);
        if (!reader) {
            payload_set_err(err, errlen, "failed to open Muse shard proof reader");
            return 1;
        }
        sent = dist_send_snapshot_file_chunks(fd, request_id, reader, payload_bytes);
        if (!dist_shard_digest_finish(&d, reader, sent > 0, sha256)) sent = -1;
    } else {
        sent = dist_send_snapshot_file_chunks(fd, request_id, fp, payload_bytes);
    }
    if (sent <= 0) {
        if (errlen) snprintf(err, errlen, "failed to send distributed KV shard restore payload");
        return 1;
    }
    const int rc = dist_read_snapshot_done_frame(fd, request_id, NULL, err, errlen);
    if (rc == 0 && restore_diag && ds4_restore_diag_admit())
        ds4_restore_diag_emit("\"kind\":\"workerAck\",\"session\":\"%016llx\",\"restore\":\"%016llx\","
                              "\"transfer\":\"%016llx\",\"registration\":\"%016llx\",\"registrationTag\":\"%016llx\","
                              "\"firstLayer\":%u,\"lastLayer\":%u,\"rows\":%u,\"hash\":\"%016llx\","
                              "\"bytes\":%llu,\"payloadSha256\":\"%s\"",
                              (unsigned long long)d->session_id, (unsigned long long)restore_diag,
                              (unsigned long long)request_id, (unsigned long long)entry->registration,
                              (unsigned long long)ds4_restore_diag_hash(entry->registration_nonce, DS4_LINK_NONCE),
                              entry->layer_start, entry->layer_end, token_count, (unsigned long long)token_hash,
                              (unsigned long long)payload_bytes, sha256);
    return rc;
}

static uint64_t dist_qwen4_layers_bytes(uint32_t layer_start, uint32_t layer_end, uint32_t nextn,
                                        uint32_t rows, uint32_t mtp_rows) {
    uint64_t bytes = 0;
    for (uint32_t il = layer_start; il <= layer_end; il++)
        bytes += ds4_qwen4_payload_layer_bytes(il, rows, 0);
    for (uint32_t k = 0; k < nextn; k++)
        bytes += ds4_qwen4_payload_layer_bytes(layer_end + 1u + k, rows, mtp_rows);
    return bytes;
}

static int dist_qwen4_save_parts(ds4_dist_session *d, ds4_dist_save_parts *parts, FILE *fp,
                                 uint64_t max_bytes, uint64_t *at_least, char *err, size_t errlen);
struct ds4_dist_save_parts {
    ds4_tokens tokens;
    uint64_t token_hash;
    uint64_t session_id;
    uint64_t timeline;
    uint32_t vocab;
    float *logits;
    bool logits_unknown;
    ds4_session *owner;
    int ctx;
    uint32_t shard_count;
    ds4_dist_kv_shard_file *shards;
    uint64_t registrations[];
};

static void dist_save_parts_bind_route(const ds4_dist_session *d, ds4_dist_save_parts *parts) {
    parts->session_id = d->session_id;
    parts->timeline = d->timeline;
    for (uint32_t i = 0; i < d->plan.count; i++)
        parts->registrations[i] = d->plan.entry[i].registration;
}

static bool dist_save_parts_matches_route(const ds4_dist_session *d, const ds4_dist_save_parts *parts) {
    if (!d->plan_ready || !d->plan_produces_checkpoint ||
        parts->session_id != d->session_id || parts->timeline != d->timeline ||
        parts->shard_count != dist_kv_route_shard_count(d)) return false;
    for (uint32_t i = 0; i < d->plan.count; i++)
        if (parts->registrations[i] != d->plan.entry[i].registration) return false;
    ds4_dist_coordinator_state *state = &d->route->state;
    pthread_mutex_lock(&state->mu);
    const bool matches = dist_route_registrations_live_locked(state, &d->plan);
    pthread_mutex_unlock(&state->mu);
    return matches;
}

uint64_t ds4_dist_save_parts_token_hash(const ds4_dist_save_parts *parts) {
    return parts ? parts->token_hash : 0;
}

void ds4_dist_save_parts_free(ds4_dist_save_parts *parts) {
    if (!parts) return;
    if (parts->shards) dist_kv_shards_close(parts->shards, parts->shard_count);
    free(parts->shards);
    free(parts->logits);
    ds4_tokens_free(&parts->tokens);
    free(parts);
}

static int dist_save_local_shard(ds4_session *owner, FILE *fp, uint32_t start, uint32_t end,
                                 char *err, size_t errlen) {
#ifdef DS4_TEST_HOOKS
    if (dist_test_save_local_shard)
        return dist_test_save_local_shard(owner, fp, start, end, err, errlen);
#endif
    return ds4_session_save_layer_payload(owner, fp, start, end, err, errlen);
}

static ds4_dist_save_parts *dist_save_parts_begin(ds4_dist_session *d, ds4_session *owner,
                                                  char *err, size_t errlen) {
    if (!d->plan_ready || !d->plan_produces_checkpoint) {
        if (errlen) snprintf(err, errlen, "distributed checkpoint has no producing route");
        return NULL;
    }
    if (dist_kv_route_validate(d, err, errlen) != 0) return NULL;
    const ds4_tokens *tokens = ds4_session_tokens(owner);
    if (!tokens || tokens->len < 0 || (uint64_t)tokens->len > UINT32_MAX) {
        if (errlen) snprintf(err, errlen, "distributed session has no valid token timeline");
        return NULL;
    }
    ds4_dist_save_parts *parts = calloc(1, sizeof(*parts) + d->plan.count * sizeof(parts->registrations[0]));
    if (!parts) {
        if (errlen) snprintf(err, errlen, "out of memory saving distributed KV payload");
        return NULL;
    }
    parts->shard_count = dist_kv_route_shard_count(d);
    dist_save_parts_bind_route(d, parts);
    if (!dist_save_parts_matches_route(d, parts)) {
        ds4_dist_save_parts_free(parts);
        if (errlen) snprintf(err, errlen, "distributed checkpoint's producing route is no longer available");
        return NULL;
    }
    ds4_tokens_copy(&parts->tokens, tokens);
    parts->token_hash = dist_token_hash_prefix(tokens->v, (uint32_t)tokens->len);
    parts->owner = owner;
    parts->logits_unknown = d->route->state.prefilling;
    parts->vocab = (uint32_t)ds4_engine_vocab_size(d->route->state.engine);
    parts->ctx = ds4_session_ctx(owner);
    parts->logits = malloc((size_t)parts->vocab * sizeof(parts->logits[0]));
    parts->shards = calloc(parts->shard_count, sizeof(parts->shards[0]));
    if (!parts->logits || !parts->shards || parts->tokens.len != tokens->len) {
        if (errlen) snprintf(err, errlen, "out of memory saving distributed KV payload");
        ds4_dist_save_parts_free(parts);
        return NULL;
    }
    if (parts->logits_unknown || owner->logits_behind) {
        ds4_payload_mark_missing_logits(parts->logits, parts->vocab);
    } else if (ds4_session_copy_logits(owner, parts->logits, (int)parts->vocab) != (int)parts->vocab) {
        if (errlen) snprintf(err, errlen, "failed to copy distributed logits");
        ds4_dist_save_parts_free(parts);
        return NULL;
    }
    uint32_t layer_start = 0, layer_end = 0;
    const ds4_dist_route_entry *entry = NULL;
    dist_kv_route_shard(d, 0, &layer_start, &layer_end, &entry);
    parts->shards[0].fp = dist_tmpfile_or_err("distributed KV shard", err, errlen);
    if (!parts->shards[0].fp ||
        dist_save_local_shard(owner, parts->shards[0].fp, layer_start, layer_end, err, errlen) != 0 ||
        dist_measure_file(parts->shards[0].fp, &parts->shards[0].bytes, "distributed local KV shard",
                          err, errlen) != 0) {
        ds4_dist_save_parts_free(parts);
        return NULL;
    }
    return parts;
}

static int dist_save_parts_shard(ds4_dist_session *d, ds4_dist_save_parts *parts, uint32_t shard,
                                 const ds4_dist_route_entry *entry, uint64_t max_bytes, uint64_t proven,
                                 uint64_t *at_least, char *err, size_t errlen) {
    if (shard == 0 || parts->shards[shard].fp) return 0;
    parts->shards[shard].fp = dist_tmpfile_or_err("distributed KV shard", err, errlen);
    if (!parts->shards[shard].fp) return 1;
    return dist_save_remote_shard_to_file(d, entry, &parts->tokens, parts->token_hash, parts->shards[shard].fp,
                                          &parts->shards[shard].bytes, max_bytes, proven, at_least,
                                          err, errlen);
}

static int dist_qwen4_save_parts(ds4_dist_session *d, ds4_dist_save_parts *parts, FILE *fp,
                                 uint64_t max_bytes, uint64_t *at_least,
                                 char *err, size_t errlen) {
    const ds4_tokens *tokens = &parts->tokens;
    if (tokens->len <= 0) {
        if (errlen) snprintf(err, errlen, "distributed session has no valid token timeline");
        return 1;
    }
    const uint32_t rows = (uint32_t)tokens->len;
    const uint32_t vocab = parts->vocab;
    const uint32_t shard_count = parts->shard_count;
    const uint64_t header_bytes = (uint64_t)DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    const uint64_t ple_bytes = ds4_qwen4_payload_ple_bytes();
    const float *logits = parts->logits;
    ds4_dist_kv_shard_file *shards = parts->shards;
    uint32_t (*hs)[DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS] = calloc(shard_count, sizeof(hs[0]));
    int rc = 1;
    if (!hs) {
        if (errlen) snprintf(err, errlen, "out of memory saving distributed KV payload");
        goto cleanup;
    }
    uint64_t proven = (uint64_t)rows * sizeof(uint32_t) + (uint64_t)vocab * sizeof(float);
    const uint32_t head_nextn = ds4_qwen4_layer_count() - d->route->state.n_layers;
    uint64_t frontier_bytes = 0;
    int head = -1, ple = -1;
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        uint32_t layer_start = 0, layer_end = 0;
        const ds4_dist_route_entry *entry = NULL;
        dist_kv_route_shard(d, shard, &layer_start, &layer_end, &entry);
        const int got = dist_save_parts_shard(d, parts, shard, entry, max_bytes, proven, at_least, err, errlen);
        if (got != 0) {
            rc = got;
            goto cleanup;
        }
        uint64_t left = shards[shard].bytes;
        if (dist_rewind_file(shards[shard].fp, "distributed KV shard", err, errlen) != 0) goto cleanup;
        for (uint32_t i = 0; i < DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS; i++)
            if (dist_payload_read_u32(shards[shard].fp, &hs[shard][i], &left, err, errlen) != 0) goto cleanup;
        const uint32_t *h = hs[shard];
        if (h[0] != DS4_SESSION_LAYER_PAYLOAD_MAGIC || h[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION ||
            h[2] != DS4_QWEN4_PAYLOAD_TAG || h[6] != rows || h[7] > rows ||
            h[8] != layer_start || h[9] != layer_end ||
            (h[10] ? h[10] != head_nextn || layer_end + 1u != d->route->state.n_layers : h[7] != 0)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 KV shard metadata mismatch");
            goto cleanup;
        }
        const uint64_t layers = dist_qwen4_layers_bytes(layer_start, layer_end, h[10], rows, h[7]);
        const uint64_t body = header_bytes + layers + ple_bytes + ds4_qwen4_payload_pos_bytes(rows);
        const uint64_t frontier = h[10] ? ds4_qwen4_payload_frontier_bytes(rows, h[7]) : 0;
        if (shards[shard].bytes != body && (!frontier || shards[shard].bytes != body + frontier)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 KV shard size does not match its layers");
            goto cleanup;
        }
        const uint64_t extra = shards[shard].bytes - body;
        shards[shard].layer_start = layer_start;
        shards[shard].layer_end = layer_end;
        shards[shard].tensor_offset = header_bytes;
        shards[shard].tensor_bytes = layers;
        if (h[10]) {
            head = (int)shard;
            frontier_bytes = extra;
        }
        if (h[11]) ple = (int)shard;
        proven += layers + extra;
        if (max_bytes && proven > max_bytes) {
            if (at_least) *at_least = proven;
            if (errlen)
                snprintf(err, errlen,
                         "distributed KV payload is at least %.2f MiB, over the %.2f MiB allowed",
                         (double)proven / (1024.0 * 1024.0), (double)max_bytes / (1024.0 * 1024.0));
            rc = 2;
            goto cleanup;
        }
    }
    if (ple < 0) ple = 0;
    const uint32_t mtp_rows = head >= 0 ? hs[head][7] : 0u;
    uint32_t sh[DS4_SESSION_PAYLOAD_U32_FIELDS];
    ds4_qwen4_payload_header(sh, (uint32_t)parts->ctx, hs[0][4], hs[0][5], rows, vocab);
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (dist_payload_write_u32(fp, sh[i], err, errlen) != 0) goto cleanup;
    for (uint32_t i = 0; i < rows; i++)
        if (dist_payload_write_u32(fp, (uint32_t)tokens->v[i], err, errlen) != 0) goto cleanup;
    if (dist_payload_write_bytes(fp, logits, (uint64_t)vocab * sizeof(logits[0]), err, errlen) != 0 ||
        dist_payload_write_u32(fp, mtp_rows, err, errlen) != 0)
        goto cleanup;
    for (uint32_t shard = 0; shard < shard_count; shard++)
        if (dist_copy_file_range(shards[shard].fp, shards[shard].tensor_offset,
                                 shards[shard].tensor_bytes, fp, err, errlen) != 0)
            goto cleanup;
    if (dist_copy_file_range(shards[ple].fp, shards[ple].tensor_offset + shards[ple].tensor_bytes,
                             ple_bytes, fp, err, errlen) != 0 ||
        dist_copy_file_range(shards[0].fp, shards[0].tensor_offset + shards[0].tensor_bytes + ple_bytes,
                             ds4_qwen4_payload_pos_bytes(rows), fp, err, errlen) != 0)
        goto cleanup;
    if (frontier_bytes &&
        dist_copy_file_range(shards[head].fp, shards[head].bytes - frontier_bytes,
                             frontier_bytes, fp, err, errlen) != 0)
        goto cleanup;
    rc = 0;

cleanup:
    free(hs);
    return rc;
}

static int dist_qwen4_load_payload(ds4_dist_session *d, ds4_session *owner, FILE *fp,
                                  const int *restore_fds, uint64_t payload_bytes, bool *changed,
                                  char *err, size_t errlen) {
    uint64_t remaining = payload_bytes;
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (dist_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    const uint32_t vocab = (uint32_t)ds4_engine_vocab_size(d->route->state.engine);
    const uint32_t rows = h[7];
    if (!ds4_qwen4_payload_header_ok(h, vocab) || rows == 0 || rows >= (uint32_t)ds4_session_ctx(owner)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 KV payload does not match the current distributed runtime");
        return 1;
    }
    const uint32_t shard_count = dist_kv_route_shard_count(d);
    const uint64_t side_bytes = ds4_qwen4_payload_ple_bytes() + ds4_qwen4_payload_pos_bytes(rows);
    const uint64_t frontier_cap = ds4_qwen4_payload_frontier_bytes(rows, rows - 1u);
    int *tokens = malloc((size_t)rows * sizeof(tokens[0]));
    float *logits = malloc((size_t)vocab * sizeof(logits[0]));
    ds4_dist_kv_shard_file *shards = calloc(shard_count, sizeof(shards[0]));
    uint8_t *side = malloc((size_t)(side_bytes > frontier_cap ? side_bytes : frontier_cap));
    int rc = 1;
    if (!tokens || !logits || !shards || !side) {
        if (errlen) snprintf(err, errlen, "out of memory loading distributed KV payload");
        goto cleanup;
    }
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok = 0;
        if (dist_payload_read_u32(fp, &tok, &remaining, err, errlen) != 0) goto cleanup;
        if (tok >= vocab) {
            if (errlen) snprintf(err, errlen, "distributed KV payload token is outside vocabulary");
            goto cleanup;
        }
        tokens[i] = (int)tok;
    }
    const uint64_t token_hash = dist_token_hash_prefix(tokens, rows);
    uint32_t mtp_rows = 0;
    if (dist_payload_read_bytes(fp, logits, (uint64_t)vocab * sizeof(logits[0]), &remaining, err, errlen) != 0 ||
        dist_payload_read_u32(fp, &mtp_rows, &remaining, err, errlen) != 0)
        goto cleanup;
    if (mtp_rows > rows) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 KV payload MTP rows exceed the token count");
        goto cleanup;
    }
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        uint32_t layer_start = 0, layer_end = 0;
        dist_kv_route_shard(d, shard, &layer_start, &layer_end, NULL);
        const uint32_t nextn = layer_end + 1u == d->route->state.n_layers ?
            ds4_qwen4_layer_count() - d->route->state.n_layers : 0u;
        const uint32_t sh[DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS] = {
            DS4_SESSION_LAYER_PAYLOAD_MAGIC, DS4_SESSION_LAYER_PAYLOAD_VERSION, DS4_QWEN4_PAYLOAD_TAG,
            (uint32_t)ds4_session_ctx(owner), h[3], h[4], rows, nextn ? mtp_rows : 0u,
            layer_start, layer_end, nextn,
            layer_start <= ds4_qwen4_ple_layer() && ds4_qwen4_ple_layer() <= layer_end,
        };
        shards[shard].layer_start = layer_start;
        shards[shard].layer_end = layer_end;
        shards[shard].fp = dist_tmpfile_or_err("distributed KV shard", err, errlen);
        if (!shards[shard].fp) goto cleanup;
        for (uint32_t i = 0; i < DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS; i++)
            if (dist_payload_write_u32(shards[shard].fp, sh[i], err, errlen) != 0) goto cleanup;
        if (dist_payload_copy_bytes(fp, shards[shard].fp,
                                    dist_qwen4_layers_bytes(layer_start, layer_end, nextn, rows, mtp_rows),
                                    &remaining, err, errlen) != 0)
            goto cleanup;
    }
    if (dist_payload_read_bytes(fp, side, side_bytes, &remaining, err, errlen) != 0) goto cleanup;
    const uint64_t frontier_bytes = remaining;
    if (frontier_bytes && frontier_bytes != ds4_qwen4_payload_frontier_bytes(rows, mtp_rows)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 KV payload has an invalid predictor frontier size");
        goto cleanup;
    }
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        if (dist_payload_write_bytes(shards[shard].fp, side, side_bytes, err, errlen) != 0 ||
            (frontier_bytes && shard + 1u == shard_count &&
             (dist_payload_read_bytes(fp, side, frontier_bytes, &remaining, err, errlen) != 0 ||
              dist_payload_write_bytes(shards[shard].fp, side, frontier_bytes, err, errlen) != 0)) ||
            dist_measure_file(shards[shard].fp, &shards[shard].bytes, "distributed KV shard", err, errlen) != 0 ||
            dist_rewind_file(shards[shard].fp, "distributed KV shard", err, errlen) != 0)
            goto cleanup;
    }
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        const ds4_dist_route_entry *entry = NULL;
        dist_kv_route_shard(d, shard, NULL, NULL, &entry);
        if (shard == 0) {
            if (ds4_session_restore_layer_payload(owner, shards[shard].fp, shards[shard].bytes,
                                                   tokens, rows, shards[shard].layer_start,
                                                   shards[shard].layer_end, changed, err, errlen) != 0)
                goto cleanup;
        } else if (dist_load_remote_shard_from_payload(d, restore_fds[shard - 1], entry, 0,
                                                       tokens, rows, token_hash,
                                                       shards[shard].fp, shards[shard].bytes,
                                                       err, errlen) != 0) {
            goto cleanup;
        }
    }
    if (ds4_session_set_logits(owner, logits, (int)vocab) != 0) {
        if (errlen) snprintf(err, errlen, "failed to restore distributed logits");
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (shards) dist_kv_shards_close(shards, shard_count);
    free(shards);
    free(side);
    free(tokens);
    free(logits);
    return rc;
}

static int dist_stage_write_layers(const ds4_dist_kv_shard_file *shards, uint32_t shard_count, uint64_t state_bytes,
                                   FILE *fp, char *err, size_t errlen) {
    if (state_bytes &&
        dist_copy_file_range(shards[0].fp, shards[0].tensor_offset, state_bytes, fp, err, errlen) != 0)
        return 1;
    for (uint32_t shard = 0; shard < shard_count; shard++)
        if (dist_copy_file_range(shards[shard].fp, shards[shard].tensor_offset + state_bytes,
                                 shards[shard].tensor_bytes - state_bytes, fp, err, errlen) != 0)
            return 1;
    return 0;
}

static int dist_stage_split_layers(FILE *fp, uint64_t *remaining, const ds4_stage_payload_shape *shape,
                                   uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx, uint32_t rows,
                                   ds4_dist_kv_shard_file *shards, uint32_t shard_count,
                                   char *err, size_t errlen) {
    uint8_t *state = shape->state_bytes ? malloc((size_t)shape->state_bytes) : NULL;
    if (shape->state_bytes && !state) {
        if (errlen) snprintf(err, errlen, "out of memory loading distributed KV payload");
        return 1;
    }
    int rc = 1;
    if (dist_payload_read_bytes(fp, state, shape->state_bytes, remaining, err, errlen) != 0) goto cleanup;
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        const ds4_stage_shard_header sh = {
            .tag = shape->tag, .ctx = ctx, .prefill_cap = prefill_cap, .graph_ctx = graph_ctx,
            .rows = rows, .layer_start = shards[shard].layer_start, .layer_end = shards[shard].layer_end,
        };
        const uint64_t layers = shape->layers_bytes(shards[shard].layer_start, shards[shard].layer_end, rows);
        shards[shard].fp = dist_tmpfile_or_err("distributed KV shard", err, errlen);
        if (!shards[shard].fp) goto cleanup;
        if (ds4_stage_shard_write(shards[shard].fp, &sh, err, errlen) != 0) goto cleanup;
        if (dist_payload_write_bytes(shards[shard].fp, state, shape->state_bytes, err, errlen) != 0 ||
            dist_payload_copy_bytes(fp, shards[shard].fp, layers - shape->state_bytes, remaining, err, errlen) != 0)
            goto cleanup;
        if (dist_measure_file(shards[shard].fp, &shards[shard].bytes, "distributed KV shard", err, errlen) != 0 ||
            dist_rewind_file(shards[shard].fp, "distributed KV shard", err, errlen) != 0)
            goto cleanup;
    }
    if (*remaining != 0) {
        if (errlen) snprintf(err, errlen, "%s KV payload has trailing bytes", g_ds4_family->name);
        goto cleanup;
    }
    rc = 0;

cleanup:
    free(state);
    return rc;
}

static int dist_stage_save_parts(ds4_dist_session *d, ds4_dist_save_parts *parts, FILE *fp,
                                uint64_t max_bytes, uint64_t *at_least,
                                char *err, size_t errlen, const ds4_stage_payload_shape *shape) {
    const ds4_tokens *tokens = &parts->tokens;
    if (tokens->len <= 0) {
        if (errlen) snprintf(err, errlen, "distributed session has no valid token timeline");
        return 1;
    }
    const uint32_t rows = (uint32_t)tokens->len;
    const uint32_t vocab = parts->vocab;
    const uint32_t shard_count = parts->shard_count;
    const uint64_t header_bytes = (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    const float *logits = parts->logits;
    ds4_dist_kv_shard_file *shards = parts->shards;
    uint32_t prefill_cap = 0, graph_ctx = 0;
    int rc = 1;
    uint64_t proven = (uint64_t)rows * sizeof(uint32_t) + (uint64_t)vocab * sizeof(float) + shape->state_bytes;
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        uint32_t layer_start = 0, layer_end = 0;
        const ds4_dist_route_entry *entry = NULL;
        dist_kv_route_shard(d, shard, &layer_start, &layer_end, &entry);
        const int got = dist_save_parts_shard(d, parts, shard, entry, max_bytes, proven, at_least, err, errlen);
        if (got != 0) {
            rc = got;
            goto cleanup;
        }
        uint64_t left = shards[shard].bytes;
        if (dist_rewind_file(shards[shard].fp, "distributed KV shard", err, errlen) != 0) goto cleanup;
        ds4_stage_shard_header h;
        if (ds4_stage_shard_read(shards[shard].fp, &h, &left, err, errlen) != 0) goto cleanup;
        if (!ds4_stage_shard_matches(&h, shape->tag, rows, layer_start, layer_end)) {
            if (errlen) snprintf(err, errlen, "%s KV shard metadata mismatch", g_ds4_family->name);
            goto cleanup;
        }
        if (shard == 0) {
            prefill_cap = h.prefill_cap;
            graph_ctx = h.graph_ctx;
        }
        const uint64_t layers = shape->layers_bytes(layer_start, layer_end, rows);
        if (layers < shape->state_bytes || shards[shard].bytes != header_bytes + layers) {
            if (errlen) snprintf(err, errlen, "%s KV shard size does not match its layers", g_ds4_family->name);
            goto cleanup;
        }
        shards[shard].layer_start = layer_start;
        shards[shard].layer_end = layer_end;
        shards[shard].tensor_offset = header_bytes;
        shards[shard].tensor_bytes = layers;
        proven += layers - shape->state_bytes;
        if (max_bytes && proven > max_bytes) {
            if (at_least) *at_least = proven;
            if (errlen)
                snprintf(err, errlen,
                         "distributed KV payload is at least %.2f MiB, over the %.2f MiB allowed",
                         (double)proven / (1024.0 * 1024.0), (double)max_bytes / (1024.0 * 1024.0));
            rc = 2;
            goto cleanup;
        }
    }
    uint32_t sh[DS4_SESSION_PAYLOAD_U32_FIELDS];
    shape->header(sh, (uint32_t)parts->ctx, prefill_cap, graph_ctx, rows, vocab);
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (dist_payload_write_u32(fp, sh[i], err, errlen) != 0) goto cleanup;
    for (uint32_t i = 0; i < rows; i++)
        if (dist_payload_write_u32(fp, (uint32_t)tokens->v[i], err, errlen) != 0) goto cleanup;
    if (dist_payload_write_bytes(fp, logits, (uint64_t)vocab * sizeof(logits[0]), err, errlen) != 0) goto cleanup;
    if (dist_stage_write_layers(shards, shard_count, shape->state_bytes, fp, err, errlen) != 0) goto cleanup;
    rc = 0;

cleanup:
    return rc;
}

static int dist_stage_load_payload(ds4_dist_session *d, ds4_session *owner, FILE *fp,
                                  const int *restore_fds, uint64_t restore_diag, uint64_t payload_bytes,
                                  bool *changed, char *err, size_t errlen,
                                  const ds4_stage_payload_shape *shape) {
    uint64_t remaining = payload_bytes;
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (dist_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    const uint32_t vocab = (uint32_t)ds4_engine_vocab_size(d->route->state.engine);
    const uint32_t rows = h[7];
    if (!shape->header_ok(h, vocab) || rows == 0 || rows >= (uint32_t)ds4_session_ctx(owner)) {
        if (errlen)
            snprintf(err, errlen, "%s KV payload does not match the current distributed runtime", g_ds4_family->name);
        return 1;
    }
    const uint32_t shard_count = dist_kv_route_shard_count(d);
    int *tokens = malloc((size_t)rows * sizeof(tokens[0]));
    float *logits = malloc((size_t)vocab * sizeof(logits[0]));
    ds4_dist_kv_shard_file *shards = calloc(shard_count, sizeof(shards[0]));
    int rc = 1;
    if (!tokens || !logits || !shards) {
        if (errlen) snprintf(err, errlen, "out of memory loading distributed KV payload");
        goto cleanup;
    }
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok = 0;
        if (dist_payload_read_u32(fp, &tok, &remaining, err, errlen) != 0) goto cleanup;
        if (tok >= vocab) {
            if (errlen) snprintf(err, errlen, "distributed KV payload token is outside vocabulary");
            goto cleanup;
        }
        tokens[i] = (int)tok;
    }
    const uint64_t token_hash = dist_token_hash_prefix(tokens, rows);
    if (dist_payload_read_bytes(fp, logits, (uint64_t)vocab * sizeof(logits[0]), &remaining, err, errlen) != 0)
        goto cleanup;
    for (uint32_t shard = 0; shard < shard_count; shard++)
        dist_kv_route_shard(d, shard, &shards[shard].layer_start, &shards[shard].layer_end, NULL);
    if (dist_stage_split_layers(fp, &remaining, shape, (uint32_t)ds4_session_ctx(owner), h[3], h[4], rows, shards,
                                shard_count, err, errlen) != 0)
        goto cleanup;
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        const ds4_dist_route_entry *entry = NULL;
        dist_kv_route_shard(d, shard, NULL, NULL, &entry);
        if (shard == 0) {
            char sha256[DS4_SHARD_SHA256_HEX_SIZE];
            if (ds4_dist_restore_layer_payload(owner, shards[shard].fp, shards[shard].bytes,
                                               tokens, rows, shards[shard].layer_start,
                                               shards[shard].layer_end, changed, restore_diag ? sha256 : NULL,
                                               err, errlen) != 0)
                goto cleanup;
            if (restore_diag)
                ds4_restore_diag_note("\"kind\":\"localShard\",\"session\":\"%016llx\",\"restore\":\"%016llx\","
                                      "\"firstLayer\":%u,\"lastLayer\":%u,\"rows\":%u,\"hash\":\"%016llx\","
                                      "\"bytes\":%llu,\"payloadSha256\":\"%s\",\"changed\":%s",
                                      (unsigned long long)d->session_id, (unsigned long long)restore_diag,
                                      shards[shard].layer_start, shards[shard].layer_end, rows,
                                      (unsigned long long)token_hash, (unsigned long long)shards[shard].bytes,
                                      sha256, *changed ? "true" : "false");
        } else if (dist_load_remote_shard_from_payload(d, restore_fds[shard - 1], entry, restore_diag,
                                                       tokens, rows, token_hash,
                                                       shards[shard].fp, shards[shard].bytes,
                                                       err, errlen) != 0) {
            goto cleanup;
        }
    }
    if (ds4_session_set_logits(owner, logits, (int)vocab) != 0) {
        if (errlen) snprintf(err, errlen, "failed to restore distributed logits");
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (shards) dist_kv_shards_close(shards, shard_count);
    free(shards);
    free(tokens);
    free(logits);
    return rc;
}

int ds4_dist_session_save_payload(
        ds4_dist_session *d,
        ds4_session *owner,
        FILE *fp,
        char *err,
        size_t errlen) {
    return ds4_dist_session_save_payload_within(d, owner, fp, 0, NULL, err, errlen);
}

static int dist_kv_save_parts(
        ds4_dist_session *d,
        ds4_dist_save_parts *parts,
        FILE *fp,
        uint64_t max_bytes,
        uint64_t *at_least,
        char *err,
        size_t errlen) {
    const ds4_tokens *tokens = &parts->tokens;
    const uint32_t token_count = (uint32_t)tokens->len;
    const uint32_t vocab = parts->vocab;
    const float *logits = parts->logits;
    const uint32_t shard_count = parts->shard_count;
    ds4_dist_kv_shard_file *shards = parts->shards;
    uint32_t *n_comp = calloc(d->route->state.n_layers, sizeof(n_comp[0]));
    uint32_t *n_index_comp = calloc(d->route->state.n_layers, sizeof(n_index_comp[0]));
    if (!n_comp || !n_index_comp) {
        free(n_comp);
        free(n_index_comp);
        if (errlen) snprintf(err, errlen, "out of memory saving distributed KV payload");
        return 1;
    }

    int rc = 1;
    ds4_dist_kv_layout layout = {.vocab = vocab};
    bool layout_set = false;
    uint64_t proven = (uint64_t)token_count * sizeof(uint32_t) +
                      (uint64_t)vocab * sizeof(float) +
                      2u * (uint64_t)d->route->state.n_layers * sizeof(uint32_t);

    for (uint32_t shard = 0; shard < shard_count; shard++) {
        uint32_t layer_start = 0, layer_end = 0;
        const ds4_dist_route_entry *entry = NULL;
        dist_kv_route_shard(d, shard, &layer_start, &layer_end, &entry);
        const int got = dist_save_parts_shard(d, parts, shard, entry, max_bytes, proven, at_least, err, errlen);
        if (got != 0) {
            rc = got;
            goto cleanup;
        }
        if (shards[shard].bytes == 0) {
            if (errlen) snprintf(err, errlen, "distributed KV shard is empty");
            goto cleanup;
        }
        if (dist_kv_parse_layer_payload(d->route->state.engine,
                                        shards[shard].fp,
                                        shards[shard].bytes,
                                        layer_start,
                                        layer_end,
                                        &layout,
                                        &layout_set,
                                        n_comp,
                                        n_index_comp,
                                        &shards[shard],
                                        err,
                                        errlen) != 0)
            goto cleanup;
        proven += shards[shard].tensor_bytes;
        if (max_bytes && proven > max_bytes) {
            if (at_least) *at_least = proven;
            if (errlen)
                snprintf(err, errlen,
                         "distributed KV payload is at least %.2f MiB, over the %.2f MiB allowed",
                         (double)proven / (1024.0 * 1024.0),
                         (double)max_bytes / (1024.0 * 1024.0));
            rc = 2;
            goto cleanup;
        }
    }
    if (!layout_set || layout.token_count != token_count ||
        layout.n_layers != d->route->state.n_layers ||
        layout.vocab != vocab) {
        if (errlen) snprintf(err, errlen, "distributed KV shard metadata mismatch");
        goto cleanup;
    }

    if (dist_kv_write_session_header(fp, &layout, err, errlen) != 0)
        goto cleanup;
    for (uint32_t i = 0; i < token_count; i++) {
        if (dist_payload_write_u32(fp, (uint32_t)tokens->v[i], err, errlen) != 0)
            goto cleanup;
    }
    if (dist_payload_write_bytes(fp, logits,
                                 (uint64_t)vocab * sizeof(logits[0]),
                                 err, errlen) != 0)
        goto cleanup;
    for (uint32_t il = 0; il < layout.n_layers; il++) {
        if (dist_payload_write_u32(fp, n_comp[il], err, errlen) != 0)
            goto cleanup;
    }
    for (uint32_t il = 0; il < layout.n_layers; il++) {
        if (dist_payload_write_u32(fp, n_index_comp[il], err, errlen) != 0)
            goto cleanup;
    }
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        if (dist_copy_file_range(shards[shard].fp,
                                 shards[shard].tensor_offset,
                                 shards[shard].tensor_bytes,
                                 fp,
                                 err,
                                 errlen) != 0)
            goto cleanup;
    }
    rc = 0;

cleanup:
    free(n_comp);
    free(n_index_comp);
    return rc;
}

void ds4_dist_session_set_keep_frontiers(ds4_dist_session *d, uint32_t step, uint32_t after) {
    if (!d) return;
    d->keep_step = step;
    d->keep_after = after;
    if (d->route->turn == d) {
        d->route->state.keep_step = step;
        d->route->state.keep_after = after;
    }
}

uint32_t ds4_dist_session_prefill_span(ds4_dist_session *d, ds4_session *owner) {
    if (!d || !owner) return 0;
    uint32_t span = 0;
    char err[160];
    return dist_coordinator_prefill_chunk_cap(&d->route->state, owner, &span, err, sizeof(err)) == 0 ? span : 0u;
}

bool ds4_dist_session_keeps_at(const ds4_dist_session *d, uint32_t tokens) {
    return d && dist_keep_frontier_at(d->keep_step, d->keep_after, tokens);
}

static void dist_save_parts_settle_logits(const ds4_dist_session *d, ds4_dist_save_parts *parts) {
    if (!parts->logits_unknown) return;
    const ds4_tokens *now = parts->owner ? ds4_session_tokens(parts->owner) : NULL;
    const bool ended_here = now && parts->owner->checkpoint_valid && !d->route->state.prefilling &&
        now->len == parts->tokens.len &&
        ds4_tokens_starts_with(now, &parts->tokens) &&
        ds4_session_copy_logits(parts->owner, parts->logits, (int)parts->vocab) == (int)parts->vocab;
    if (!ended_here) ds4_payload_mark_missing_logits(parts->logits, parts->vocab);
    parts->logits_unknown = false;
}

int ds4_dist_session_save_finish(ds4_dist_session *d, ds4_dist_save_parts *parts, FILE *fp,
                                 uint64_t max_bytes, uint64_t *at_least, char *err, size_t errlen) {
    if (at_least) *at_least = 0;
    if (!d || !parts || !fp) {
        ds4_dist_save_parts_free(parts);
        if (errlen) snprintf(err, errlen, "invalid distributed payload save");
        return 1;
    }
    if (!dist_save_parts_matches_route(d, parts)) {
        ds4_dist_save_parts_free(parts);
        if (errlen) snprintf(err, errlen, "distributed route changed before checkpoint save finished");
        return 1;
    }
    dist_save_parts_settle_logits(d, parts);
    const ds4_stage_payload_shape *shape = g_ds4_family->stage.payload_shape;
    int rc = ds4_engine_is_qwen4(d->route->state.engine) ? dist_qwen4_save_parts(d, parts, fp, max_bytes, at_least, err, errlen) :
             shape ? dist_stage_save_parts(d, parts, fp, max_bytes, at_least, err, errlen, shape) :
                   dist_kv_save_parts(d, parts, fp, max_bytes, at_least, err, errlen);
    if (rc == 0 && !dist_save_parts_matches_route(d, parts)) {
        if (errlen) snprintf(err, errlen, "distributed route changed while checkpoint shards were read");
        rc = 1;
    }
    ds4_dist_save_parts_free(parts);
    return rc;
}

ds4_dist_save_parts *ds4_dist_session_save_begin(ds4_dist_session *d, ds4_session *owner,
                                                 char *err, size_t errlen) {
    if (!d || !owner) {
        if (errlen) snprintf(err, errlen, "invalid distributed payload save");
        return NULL;
    }
    return dist_save_parts_begin(d, owner, err, errlen);
}

int ds4_dist_session_save_payload_within(
        ds4_dist_session *d,
        ds4_session *owner,
        FILE *fp,
        uint64_t max_bytes,
        uint64_t *at_least,
        char *err,
        size_t errlen) {
    if (at_least) *at_least = 0;
    if (!d || !owner || !fp) {
        if (errlen) snprintf(err, errlen, "invalid distributed payload save");
        return 1;
    }
    ds4_dist_save_parts *parts = dist_save_parts_begin(d, owner, err, errlen);
    if (!parts) return 1;
    return ds4_dist_session_save_finish(d, parts, fp, max_bytes, at_least, err, errlen);
}

static int dist_generic_load_payload(ds4_dist_session *d, ds4_session *owner, FILE *fp,
                                    const int *restore_fds, uint64_t payload_bytes, bool *changed,
                                    char *err, size_t errlen) {

    uint64_t remaining = payload_bytes;
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (dist_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0)
            return 1;
    }
    if (h[0] != DS4_SESSION_PAYLOAD_MAGIC ||
        (h[1] != DS4_SESSION_PAYLOAD_VERSION && h[1] != DS4_SESSION_PAYLOAD_VERSION_PACKED) ||
        (h[1] == DS4_SESSION_PAYLOAD_VERSION_PACKED && !ds4_engine_packs_records(d->route->state.engine))) {
        if (errlen) snprintf(err, errlen, "unsupported DS4 KV payload version");
        return 1;
    }
    ds4_dist_kv_layout layout = {
        .ctx = h[2],
        .prefill_cap = h[3],
        .raw_cap = h[4],
        .raw_window = h[5],
        .comp_cap = h[6],
        .token_count = h[7],
        .n_layers = h[8],
        .head_dim = h[9],
        .indexer_head_dim = h[10],
        .vocab = h[11],
        .raw_live = h[12],
        .packed = h[1] == DS4_SESSION_PAYLOAD_VERSION_PACKED,
    };
    if (layout.n_layers != d->route->state.n_layers ||
        layout.ctx > (uint32_t)ds4_session_ctx(owner) ||
        layout.token_count >= (uint32_t)ds4_session_ctx(owner) ||
        layout.vocab != (uint32_t)ds4_engine_vocab_size(d->route->state.engine) ||
        !dist_kv_raw_live_valid(d->route->state.engine, &layout)) {
        if (errlen) snprintf(err, errlen, "DS4 KV payload does not match current distributed runtime");
        return 1;
    }

    int *tokens = layout.token_count ?
        malloc((size_t)layout.token_count * sizeof(tokens[0])) : NULL;
    float *logits = malloc((size_t)layout.vocab * sizeof(logits[0]));
    uint32_t *n_comp = calloc(layout.n_layers, sizeof(n_comp[0]));
    uint32_t *n_index_comp = calloc(layout.n_layers, sizeof(n_index_comp[0]));
    if ((layout.token_count && !tokens) || !logits || !n_comp || !n_index_comp) {
        free(tokens);
        free(logits);
        free(n_comp);
        free(n_index_comp);
        if (errlen) snprintf(err, errlen, "out of memory loading distributed KV payload");
        return 1;
    }
    for (uint32_t i = 0; i < layout.token_count; i++) {
        uint32_t tok = 0;
        if (dist_payload_read_u32(fp, &tok, &remaining, err, errlen) != 0) {
            free(tokens);
            free(logits);
            free(n_comp);
            free(n_index_comp);
            return 1;
        }
        if (!dist_token_in_vocabulary(d->route->state.engine, tok)) {
            free(tokens);
            free(logits);
            free(n_comp);
            free(n_index_comp);
            if (errlen) snprintf(err, errlen, "distributed KV payload token is outside vocabulary");
            return 1;
        }
        tokens[i] = (int)tok;
    }
    int empty_token_sentinel = 0;
    int *tokens_arg = layout.token_count ? tokens : &empty_token_sentinel;
    const uint64_t token_hash = dist_token_hash_prefix(tokens_arg, layout.token_count);
    if (dist_payload_read_bytes(fp, logits,
                                (uint64_t)layout.vocab * sizeof(logits[0]),
                                &remaining, err, errlen) != 0) {
        free(tokens);
        free(logits);
        free(n_comp);
        free(n_index_comp);
        return 1;
    }
    int rc = 1;
    for (uint32_t il = 0; il < layout.n_layers; il++) {
        if (dist_payload_read_u32(fp, &n_comp[il], &remaining, err, errlen) != 0)
            goto cleanup;
        if (n_comp[il] > layout.comp_cap) {
            if (errlen) snprintf(err, errlen, "DS4 KV payload has invalid compressed row count");
            goto cleanup;
        }
    }
    for (uint32_t il = 0; il < layout.n_layers; il++) {
        if (dist_payload_read_u32(fp, &n_index_comp[il], &remaining, err, errlen) != 0)
            goto cleanup;
        if (n_index_comp[il] > layout.comp_cap) {
            if (errlen) snprintf(err, errlen, "DS4 KV payload has invalid indexer row count");
            goto cleanup;
        }
    }

    const uint32_t shard_count = dist_kv_route_shard_count(d);
    for (uint32_t shard = 0; shard < shard_count; shard++) {
        uint32_t layer_start = 0, layer_end = 0;
        const ds4_dist_route_entry *entry = NULL;
        FILE *tmp = NULL;
        uint64_t shard_bytes = 0;
        dist_kv_route_shard(d, shard, &layer_start, &layer_end, &entry);
        if (dist_prepare_shard_from_session_payload(d,
                                                    fp,
                                                    &remaining,
                                                    &layout,
                                                    n_comp,
                                                    n_index_comp,
                                                    layer_start,
                                                    layer_end,
                                                    &tmp,
                                                    &shard_bytes,
                                                    err,
                                                    errlen) != 0)
            goto cleanup;
        if (shard == 0) {
            if (ds4_session_restore_layer_payload(owner, tmp, shard_bytes, tokens_arg,
                                                   layout.token_count, layer_start, layer_end,
                                                   changed, err, errlen) != 0) {
                fclose(tmp);
                goto cleanup;
            }
        } else {
            if (dist_load_remote_shard_from_payload(d, restore_fds[shard - 1], entry, 0,
                                                    tokens_arg, layout.token_count,
                                                    token_hash,
                                                    tmp, shard_bytes,
                                                    err, errlen) != 0) {
                fclose(tmp);
                goto cleanup;
            }
        }
        fclose(tmp);
    }
    if (remaining != 0) {
        if (errlen) snprintf(err, errlen, "DS4 KV payload has trailing bytes");
        goto cleanup;
    }
    if (ds4_session_set_logits(owner, logits, (int)layout.vocab) != 0) {
        if (errlen) snprintf(err, errlen, "failed to restore distributed logits");
        goto cleanup;
    }
    rc = 0;

cleanup:
    free(tokens);
    free(logits);
    free(n_comp);
    free(n_index_comp);
    return rc;
}

int ds4_dist_session_load_payload(
        ds4_dist_session *d, ds4_session *owner, FILE *fp, uint64_t payload_bytes,
        char *err, size_t errlen) {
    if (!d || !owner || !fp) {
        if (errlen) snprintf(err, errlen, "invalid distributed payload load");
        return 1;
    }
    if (dist_session_ensure_route(d, err, errlen) != 0 || dist_kv_route_validate(d, err, errlen) != 0)
        return 1;

    ds4_dist_coordinator_state *state = &d->route->state;
    int restore_fds[DS4_MAX_LAYER];
    uint32_t connected = 0;
    int rc = 1;
    for (uint32_t i = 0; i < d->plan.count; i++) {
        const ds4_dist_route_entry *entry = &d->plan.entry[i];
        const int fd = dist_connect_hop_hosts(entry->host, (int)entry->port, err, errlen);
        if (fd < 0) goto cleanup;
        restore_fds[connected++] = fd;
        if (dist_probe_ordered_restore(fd, entry->registration_nonce, DS4_DIST_RECONNECT_WAIT_SEC * 1000u,
                                       err, errlen) != 0) goto cleanup;
    }
    pthread_mutex_lock(&state->mu);
    const bool live = dist_route_registrations_live_locked(state, &d->plan);
    pthread_mutex_unlock(&state->mu);
    if (!live) {
        if (errlen) snprintf(err, errlen, "distributed route changed before restoring checkpoint shards");
        goto cleanup;
    }

    bool changed = false;
    const bool muse = ds4_engine_is_muse(state->engine);
    const uint64_t restore_diag = muse && ds4_restore_diag_request_active() ? d->route->request_id : 0;
    const ds4_stage_payload_shape *shape = g_ds4_family->stage.payload_shape;
    rc = ds4_engine_is_qwen4(state->engine)
        ? dist_qwen4_load_payload(d, owner, fp, restore_fds, payload_bytes, &changed, err, errlen)
        : shape
          ? dist_stage_load_payload(d, owner, fp, restore_fds, restore_diag, payload_bytes, &changed, err, errlen, shape)
          : dist_generic_load_payload(d, owner, fp, restore_fds, payload_bytes, &changed, err, errlen);
    if (rc == 0) {
        pthread_mutex_lock(&state->mu);
        const bool live = dist_route_registrations_live_locked(state, &d->plan);
        pthread_mutex_unlock(&state->mu);
        if (!live) {
            if (errlen) snprintf(err, errlen, "distributed route changed while restoring checkpoint shards");
            rc = 1;
        }
    }
    if (rc == 0) {
        d->timeline++;
        d->plan_produces_checkpoint = true;
        if (d->route->turn == d) state->spec_valid = false;
        if (restore_diag) ds4_restore_diag_restore_id = restore_diag;
    } else if (changed) {
        dist_session_abandon_checkpoint(d, owner);
    }

cleanup:
    while (connected) close(restore_fds[--connected]);
    return rc;
}

static ds4_dist_route *dist_route_open(ds4_engine *engine, const ds4_dist_options *opt, int ctx_size,
                                       char *err, size_t errlen) {
    int listen_fd = dist_open_listener(opt->listen_host, opt->listen_port, err, errlen);
    if (listen_fd < 0) return NULL;

    ds4_dist_route *r = calloc(1, sizeof(*r));
    if (!r) {
        close(listen_fd);
        if (errlen) snprintf(err, errlen, "out of memory creating distributed route");
        return NULL;
    }

    r->engine = engine;
    r->listen_fd = listen_fd;
    r->state.engine = engine;
    r->state.model_id = (uint32_t)ds4_engine_model_id(engine);
    r->state.n_layers = (uint32_t)ds4_engine_layer_count(engine);
    r->state.local_start = opt->layers.start;
    r->state.local_end = dist_resolved_layer_end(opt, r->state.n_layers);
    r->state.ctx_size = ctx_size > 0 ? (uint32_t)ctx_size : 0u;
    r->state.local_has_output = opt->layers.has_output;
    r->state.local_can_output_head = ds4_engine_has_output_head(engine);
    r->state.replay_check = opt->replay_check;
    r->state.debug = opt->debug;
    r->state.use_control_for_work = true;
    r->state.prefill_chunk = opt->prefill_chunk;
    r->state.prefill_window = opt->prefill_window;
    r->state.activation_bits = dist_activation_bits_or_default(opt->activation_bits);
    r->state.transport = opt->transport;
    r->state.rdma_device = opt->rdma_device;
    r->state.rdma_gid_index = opt->rdma_gid_index;
    r->state.rdma_gid_index_set = opt->rdma_gid_index_set;
    pthread_mutex_init(&r->state.mu, NULL);
    pthread_cond_init(&r->state.route_changed, NULL);
    r->request_id = 1;
    r->snapshot_request_id = DS4_DIST_LEGACY_SNAPSHOT_ID;

    char local_end[32];
    if (opt->layers.has_output) snprintf(local_end, sizeof(local_end), "output");
    else snprintf(local_end, sizeof(local_end), "%u", opt->layers.end);
    DIST_COORD_DEBUG(&r->state,
                     "ds4: distributed coordinator API: listening on %s:%d model_id=%u layers=%u local=%u:%s activation_bits=%u\n",
                     opt->listen_host,
                     opt->listen_port,
                     r->state.model_id,
                     r->state.n_layers,
                     opt->layers.start,
                     local_end,
                     r->state.activation_bits);

    r->accept_ctx.state = &r->state;
    r->accept_ctx.listen_fd = listen_fd;
    dist_coordinator_report_plan(&r->state);
    if (pthread_create(&r->accept_tid, NULL, dist_coordinator_accept_main, &r->accept_ctx) != 0) {
        close(listen_fd);
        pthread_cond_destroy(&r->state.route_changed);
        pthread_mutex_destroy(&r->state.mu);
        free(r);
        if (errlen) snprintf(err, errlen, "failed to start distributed coordinator accept loop");
        return NULL;
    }
    pthread_detach(r->accept_tid);
    r->accept_started = true;
    ds4_gpu_pipeline_keepalive_start();
    return r;
}

int ds4_dist_session_create(
        ds4_dist_session **out,
        ds4_engine *engine,
        const ds4_dist_options *opt,
        ds4_session *owner,
        int ctx_size,
        char *err,
        size_t errlen) {
    (void)owner;
    if (!out || !engine || !opt) {
        if (errlen) snprintf(err, errlen, "missing distributed session parameters");
        return 1;
    }
    *out = NULL;
    if (opt->role != DS4_DISTRIBUTED_COORDINATOR) {
        if (errlen) snprintf(err, errlen, "distributed session requires coordinator role");
        return 1;
    }
    if (dist_validate_options(opt, err, errlen) != 0) return 1;

    ds4_dist_session *d = calloc(1, sizeof(*d));
    if (!d) {
        if (errlen) snprintf(err, errlen, "out of memory creating distributed session");
        return 1;
    }
    pthread_mutex_lock(&g_dist_routes_mu);
    ds4_dist_route *r = g_dist_routes;
    while (r && r->engine != engine) r = r->next;
    if (r && r->state.ctx_size != (ctx_size > 0 ? (uint32_t)ctx_size : 0u)) {
        pthread_mutex_unlock(&g_dist_routes_mu);
        free(d);
        if (errlen) snprintf(err, errlen, "a route's sessions share one context size: %u, not %d",
                             r->state.ctx_size, ctx_size);
        return 1;
    }
    if (!r) {
        r = dist_route_open(engine, opt, ctx_size, err, errlen);
        if (!r) {
            pthread_mutex_unlock(&g_dist_routes_mu);
            free(d);
            return 1;
        }
        r->next = g_dist_routes;
        g_dist_routes = r;
    }
    r->refs++;
    pthread_mutex_unlock(&g_dist_routes_mu);
    d->route = r;
    d->session_id = dist_make_session_id(d);
    *out = d;
    return 0;
}

void ds4_dist_session_free(ds4_dist_session *d) {
    if (!d) return;
    ds4_dist_route *r = d->route;
    if (r->turn == d) {
        r->turn = NULL;
        r->state.spec_valid = false;
    }
    dist_route_plan_free(&d->plan);
    pthread_mutex_lock(&g_dist_routes_mu);
    const bool last = --r->refs == 0;
    bool no_routes = false;
    if (last) {
        for (ds4_dist_route **at = &g_dist_routes; *at; at = &(*at)->next) {
            if (*at == r) { *at = r->next; break; }
        }
        no_routes = (g_dist_routes == NULL);
    }
    pthread_mutex_unlock(&g_dist_routes_mu);
    if (!last) return;
    if (no_routes) ds4_gpu_pipeline_keepalive_stop();
    if (r->listen_fd >= 0) {
        shutdown(r->listen_fd, SHUT_RDWR);
        close(r->listen_fd);
        r->listen_fd = -1;
    }
    free(r->state.spec_hidden);
    r->state.spec_hidden = NULL;
    r->state.spec_hidden_cap = 0;
    pthread_mutex_lock(&r->state.mu);
    r->state.shutting_down = true;
    pthread_cond_broadcast(&r->state.route_changed);
    for (ds4_dist_worker_entry *it = r->state.workers; it; it = it->next) {
        if (it->fd >= 0) shutdown(it->fd, SHUT_RDWR);
    }
    pthread_mutex_unlock(&r->state.mu);
}

int ds4_dist_session_route_ready(ds4_dist_session *d, char *err, size_t errlen) {
    if (!d) {
        if (errlen) snprintf(err, errlen, "missing distributed session");
        return -1;
    }

    ds4_dist_route_plan probe = {0};
    if (!dist_coordinator_build_route_plan(&d->route->state, &probe, NULL, NULL, err, errlen)) {
        return 0;
    }
    dist_route_plan_free(&probe);
    if (errlen) err[0] = '\0';
    return 1;
}

void ds4_dist_session_restore_route(const ds4_dist_session *d, ds4_restore_route_snapshot *out) {
    *out = (ds4_restore_route_snapshot){0};
    if (!d) return;
    ds4_dist_coordinator_state *state = &d->route->state;
    if (state->local_start != 0 || state->local_end != 59 || state->n_layers != 62) return;
    if (pthread_mutex_trylock(&state->mu) != 0) {
        out->busy = true;
        return;
    }
    out->generation = state->generation;
    uint32_t count = 0;
    if (dist_session_keeps_route_locked(d, state)) {
        count = d->plan.count;
        for (uint32_t i = 0; i < count && i < 2; i++) {
            const ds4_dist_route_entry *r = &d->plan.entry[i];
            out->ranks[i] = (ds4_restore_route_rank){
                .first_layer = r->layer_start,
                .last_layer = r->layer_end,
                .has_output = (r->flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0,
                .registration_tag = ds4_restore_diag_hash(r->registration_nonce, DS4_LINK_NONCE),
            };
        }
    } else {
        ds4_dist_worker_entry **path;
        bool incomplete;
        if (dist_coordinator_select_route_locked(state, &path, &count, &incomplete, NULL, 0)) {
            for (uint32_t i = 0; i < count && i < 2; i++) {
                const ds4_dist_worker_entry *w = path[i];
                out->ranks[i] = (ds4_restore_route_rank){
                    .first_layer = w->layer_start,
                    .last_layer = w->layer_end,
                    .has_output = w->has_output,
                    .registration_tag = ds4_restore_diag_hash(w->registration_nonce, DS4_LINK_NONCE),
                };
            }
            free(path);
        }
    }
    pthread_mutex_unlock(&state->mu);

    const ds4_restore_route_rank *r = out->ranks;
    if ((count == 1 && r[0].first_layer == 60 && r[0].last_layer == 61 && r[0].has_output) ||
        (count == 2 && r[0].first_layer == 60 && r[0].last_layer == 60 && !r[0].has_output &&
         r[1].first_layer == 61 && r[1].last_layer == 61 && r[1].has_output))
        out->count = count;
}

static int dist_session_sync_body(ds4_dist_session *d, ds4_session *owner, const ds4_tokens *checkpoint,
                                  const ds4_tokens *prompt, float *logits, int *reused_rows,
                                  char *err, size_t errlen);

static void dist_restore_diag_route(const ds4_dist_session *d) {
    const ds4_dist_coordinator_state *state = &d->route->state;
    const unsigned long long session = (unsigned long long)d->session_id;
    const unsigned long long restore = (unsigned long long)ds4_restore_diag_restore_id;
    ds4_restore_diag_note("\"kind\":\"rank\",\"role\":\"coordinator\",\"session\":\"%016llx\","
                          "\"restore\":\"%016llx\",\"firstLayer\":%u,\"lastLayer\":%u",
                          session, restore, state->local_start, state->local_end);
    for (uint32_t i = 0; i < d->plan.count && ds4_restore_diag_admit(); i++) {
        const ds4_dist_route_entry *entry = &d->plan.entry[i];
        ds4_restore_diag_emit("\"kind\":\"rank\",\"role\":\"worker\",\"session\":\"%016llx\",\"restore\":\"%016llx\","
                              "\"registration\":\"%016llx\",\"registrationTag\":\"%016llx\",\"firstLayer\":%u,\"lastLayer\":%u",
                              session, restore, (unsigned long long)entry->registration,
                              (unsigned long long)ds4_restore_diag_hash(entry->registration_nonce, DS4_LINK_NONCE),
                              entry->layer_start, entry->layer_end);
    }
}

int ds4_dist_session_sync(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        const ds4_tokens *prompt,
        float *logits,
        int *reused_rows,
        char *err,
        size_t errlen) {
    if (dist_prefill_cancelled(owner, err, errlen)) return DS4_SESSION_SYNC_INTERRUPTED;
    dist_session_turn(d);
    const int rc = dist_session_sync_body(d, owner, checkpoint, prompt, logits, reused_rows, err, errlen);
    if (rc == 0 && ds4_restore_diag_request_active()) dist_restore_diag_route(d);
    return rc;
}

static int dist_session_sync_body(ds4_dist_session *d, ds4_session *owner, const ds4_tokens *checkpoint,
                                  const ds4_tokens *prompt, float *logits, int *reused_rows,
                                  char *err, size_t errlen) {
    if (!d || !owner || !prompt || prompt->len <= 0 || !logits) {
        if (errlen) snprintf(err, errlen, "invalid distributed sync request");
        return 1;
    }
    if (dist_session_ensure_route(d, err, errlen) != 0) return 1;

    uint32_t pos = 0;
    if (d->plan_produces_checkpoint && checkpoint && checkpoint->len > 0 &&
        checkpoint->len <= prompt->len && ds4_tokens_starts_with(prompt, checkpoint)) {
        if (checkpoint->len == prompt->len) {
            *reused_rows = checkpoint->len;
            return 0;
        }
        pos = (uint32_t)checkpoint->len;
    } else if (!checkpoint || checkpoint->len <= 0) {
        fprintf(stderr, "ds4: distributed coordinator: prefilling %d tokens from position 0: "
                        "the session has no checkpoint\n", prompt->len);
    } else if (!d->plan_produces_checkpoint) {
        fprintf(stderr, "ds4: distributed coordinator: prefilling %d tokens from position 0: "
                        "the checkpoint's producing route is no longer available\n", prompt->len);
    } else {
        fprintf(stderr, "ds4: distributed coordinator: prefilling %d tokens from position 0: "
                        "the checkpoint of %d tokens is not the prompt's prefix\n",
                prompt->len, checkpoint->len);
    }
    owner->logits_behind = true;
    bool mutated = false;
    const uint64_t before = d->timeline;
    int rc = dist_coordinator_prefill_prompt_from(
        &d->route->state, owner, &d->plan, prompt, pos, d->session_id,
        &d->route->request_id, logits, &mutated, err, errlen);
    if (rc == 0) {
        d->plan_produces_checkpoint = true;
        *reused_rows = (int)pos;
        return 0;
    }
    if (rc != DS4_DIST_PREFILL_INTERRUPTED && !dist_prefill_cancelled(owner, err, errlen)) {
        rc = dist_coordinator_rebuild_from_transcript(
            &d->route->state, owner, &d->plan, prompt, 0, d->session_id, &d->route->request_id,
            logits, &d->plan_generation, dist_rc_route_lost(rc), err, errlen);
        if (rc == 0) {
            d->plan_ready = true;
            d->plan_produces_checkpoint = true;
            *reused_rows = 0;
            return 0;
        }
    }
    if (mutated || d->timeline != before) dist_session_abandon_checkpoint(d, owner);
    return rc == DS4_DIST_PREFILL_INTERRUPTED || dist_prefill_cancelled(owner, err, errlen)
        ? DS4_SESSION_SYNC_INTERRUPTED : 1;
}

#ifdef DS4_TEST_HOOKS
static uint64_t dist_coordinator_generation(ds4_dist_coordinator_state *state) {
    if (!state) return 0;
    pthread_mutex_lock(&state->mu);
    uint64_t generation = state->generation;
    pthread_mutex_unlock(&state->mu);
    return generation;
}

uint32_t ds4_dist_test_capture_prefill_rows(uint32_t rows, uint32_t chunk, uint32_t ring) {
    return dist_capture_prefill_rows(rows, chunk, ring);
}

typedef struct {
    ds4_dist_coordinator_state *state;
    const ds4_dist_hello_fixed *hello;
    int fd;
    pthread_t tid;
    bool started;
} dist_test_prefill_reconnect;

static dist_test_prefill_reconnect *dist_test_reconnect;

static void *dist_test_register_replacement_main(void *arg) {
    dist_test_prefill_reconnect *reconnect = arg;
    usleep(20 * 1000);
    dist_coordinator_add_worker(reconnect->state, reconnect->fd, "127.0.0.1", "9003",
                                reconnect->hello, NULL, NULL);
    return NULL;
}

static void dist_test_register_replacement(ds4_dist_coordinator_state *state) {
    dist_test_prefill_reconnect *reconnect = dist_test_reconnect;
    dist_test_reconnect_wait = NULL;
    if (reconnect->state == state)
        reconnect->started = pthread_create(&reconnect->tid, NULL, dist_test_register_replacement_main, reconnect) == 0;
}

static void dist_test_clear_coordinator(ds4_dist_coordinator_state *state) {
    while (state->workers) {
        ds4_dist_worker_entry *entry = state->workers;
        state->workers = entry->next;
        free(entry);
    }
    pthread_cond_destroy(&state->route_changed);
    pthread_mutex_destroy(&state->mu);
}

void ds4_dist_test_restore_routes(bool pp3, bool output_first, ds4_restore_route_snapshot snapshots[5]) {
    ds4_dist_route route = { .state = {.n_layers = 62, .local_start = 0, .local_end = 59,
                                      .use_control_for_work = true, .mu = PTHREAD_MUTEX_INITIALIZER,
                                      .route_changed = PTHREAD_COND_INITIALIZER} };
    ds4_dist_session session = {.route = &route};
    ds4_dist_hello_fixed middle = {.layer_start = 60, .layer_end = 60, .has_hidden = 1,
                                   .listen_port = 9913, .nonce = {1}};
    ds4_dist_hello_fixed head = {.layer_start = pp3 ? 61 : 60, .layer_end = 61, .has_output = 1,
                                .listen_port = 9915, .nonce = {2}};
    ds4_dist_session_restore_route(&session, &snapshots[0]);
    if (!pp3 || output_first)
        dist_coordinator_add_worker(&route.state, -20, "127.0.0.1", "9915", &head, NULL, NULL);
    else
        dist_coordinator_add_worker(&route.state, -21, "127.0.0.1", "9913", &middle, NULL, NULL);
    ds4_dist_session_restore_route(&session, &snapshots[1]);
    if (pp3 && output_first)
        dist_coordinator_add_worker(&route.state, -21, "127.0.0.1", "9913", &middle, NULL, NULL);
    else if (pp3)
        dist_coordinator_add_worker(&route.state, -20, "127.0.0.1", "9915", &head, NULL, NULL);
    ds4_dist_session_restore_route(&session, &snapshots[2]);
    dist_coordinator_remove_worker(&route.state, -20);
    ds4_dist_session_restore_route(&session, &snapshots[3]);
    head.nonce[0] = 3;
    dist_coordinator_add_worker(&route.state, -22, "127.0.0.1", "9915", &head, NULL, NULL);
    ds4_dist_session_restore_route(&session, &snapshots[4]);
    dist_test_clear_coordinator(&route.state);
}

bool ds4_dist_test_pinned_restore_route(ds4_restore_route_snapshot snapshots[7]) {
    ds4_dist_route route = { .state = {.n_layers = 62, .local_start = 0, .local_end = 59,
                                      .mu = PTHREAD_MUTEX_INITIALIZER, .route_changed = PTHREAD_COND_INITIALIZER} };
    ds4_dist_session pinned = {.route = &route}, fresh = {.route = &route};
    ds4_dist_hello_fixed middle = {.layer_start = 60, .layer_end = 60, .has_hidden = 1,
                                  .listen_port = 9913, .nonce = {1}};
    ds4_dist_hello_fixed head = {.layer_start = 61, .layer_end = 61, .has_output = 1,
                                .listen_port = 9915, .nonce = {2}};
    ds4_dist_hello_fixed competing = {.layer_start = 60, .layer_end = 61, .has_output = 1,
                                     .listen_port = 9916, .nonce = {3}};
    dist_coordinator_add_worker(&route.state, -21, "127.0.0.1", "9913", &middle, NULL, NULL);
    dist_coordinator_add_worker(&route.state, -20, "127.0.0.1", "9915", &head, NULL, NULL);
    bool ok = dist_session_ensure_route(&pinned, NULL, 0) == 0 && pinned.plan.count == 2;
    if (ok) {
        dist_prefill_publish(&pinned);
        uint64_t old_generation = pinned.plan_generation;
        ds4_dist_session_restore_route(&pinned, &snapshots[0]);
        dist_coordinator_add_worker(&route.state, -22, "127.0.0.1", "9916", &competing, NULL, NULL);
        ds4_dist_session_restore_route(&pinned, &snapshots[1]);
        ds4_dist_session_restore_route(&fresh, &snapshots[2]);
        ok = pinned.plan_generation == old_generation &&
             dist_session_ensure_route(&pinned, NULL, 0) == 0 &&
             pinned.plan_produces_checkpoint && pinned.plan.count == 2;
        dist_coordinator_remove_worker(&route.state, -20);
        ds4_dist_session_restore_route(&pinned, &snapshots[3]);
        dist_coordinator_remove_worker(&route.state, -22);
        ds4_dist_session_restore_route(&pinned, &snapshots[4]);
        head.nonce[0] = 4;
        dist_coordinator_add_worker(&route.state, -23, "127.0.0.1", "9915", &head, NULL, NULL);
        pthread_mutex_lock(&route.state.mu);
        ds4_dist_session_restore_route(&pinned, &snapshots[5]);
        pthread_mutex_unlock(&route.state.mu);
        ds4_dist_session_restore_route(&pinned, &snapshots[6]);
    }
    dist_route_plan_free(&pinned.plan);
    dist_test_clear_coordinator(&route.state);
    return ok;
}

bool ds4_dist_test_http_restore_route(void (*observe)(ds4_session *, const uint64_t *, void *), void *ctx) {
    ds4_dist_route route = { .state = {.n_layers = 62, .local_start = 0, .local_end = 59,
                                      .mu = PTHREAD_MUTEX_INITIALIZER, .route_changed = PTHREAD_COND_INITIALIZER} };
    ds4_dist_session pinned = {.route = &route};
    ds4_dist_hello_fixed middle = {.layer_start = 60, .layer_end = 60, .has_hidden = 1,
                                  .listen_port = 9913, .nonce = {1}};
    ds4_dist_hello_fixed head = {.layer_start = 61, .layer_end = 61, .has_output = 1,
                                .listen_port = 9915, .nonce = {2}};
    dist_coordinator_add_worker(&route.state, -21, "127.0.0.1", "9913", &middle, NULL, NULL);
    dist_coordinator_add_worker(&route.state, -20, "127.0.0.1", "9915", &head, NULL, NULL);
    const bool ok = dist_session_ensure_route(&pinned, NULL, 0) == 0 && pinned.plan.count == 2;
    if (ok) {
        dist_prefill_publish(&pinned);
        const uint64_t tags[] = {ds4_restore_diag_hash(middle.nonce, sizeof(middle.nonce)),
                                 ds4_restore_diag_hash(head.nonce, sizeof(head.nonce))};
        head.layer_start = 60;
        head.nonce[0] = 3;
        dist_coordinator_add_worker(&route.state, -22, "127.0.0.1", "9916", &head, NULL, NULL);
        ds4_session *owner = ds4_session_new_test_checkpoint(NULL, 0);
        owner->distributed = &pinned;
        observe(owner, tags, ctx);
        owner->distributed = NULL;
        ds4_session_free_test_checkpoint(owner);
    }
    dist_route_plan_free(&pinned.plan);
    dist_test_clear_coordinator(&route.state);
    return ok;
}

bool ds4_dist_test_pending_route(bool unrelated_registration, bool replace_rank, bool new_timeline) {
    ds4_dist_route route = { .state = {.n_layers = 2} };
    pthread_mutex_init(&route.state.mu, NULL);
    pthread_cond_init(&route.state.route_changed, NULL);
    ds4_dist_session d = { .route = &route };
    ds4_dist_hello_fixed worker = { .layer_start = 1, .layer_end = 1, .has_output = 1, .listen_port = 9001 };
    dist_coordinator_add_worker(&route.state, -1, "127.0.0.1", "9001", &worker, NULL, NULL);
    bool matches = false;
    if (dist_session_ensure_route(&d, NULL, 0) == 0) {
        d.plan_produces_checkpoint = true;
        ds4_dist_save_parts *parts = calloc(1, sizeof(*parts) + sizeof(parts->registrations[0]));
        if (parts) {
            parts->shard_count = dist_kv_route_shard_count(&d);
            dist_save_parts_bind_route(&d, parts);
            if (unrelated_registration) {
                ds4_dist_hello_fixed unrelated = {
                    .layer_start = 0, .layer_end = 0, .has_hidden = 1, .listen_port = 9002,
                };
                dist_coordinator_add_worker(&route.state, -1, "127.0.0.2", "9002", &unrelated, NULL, NULL);
                dist_session_ensure_route(&d, NULL, 0);
            }
            if (replace_rank)
                dist_coordinator_add_worker(&route.state, -1, "127.0.0.1", "9003", &worker, NULL, NULL);
            if (new_timeline) d.timeline++;
            matches = dist_save_parts_matches_route(&d, parts);
            ds4_dist_save_parts_free(parts);
        }
    }
    dist_route_plan_free(&d.plan);
    dist_test_clear_coordinator(&route.state);
    return matches;
}

int ds4_dist_test_prefill(
        ds4_session *owner, const ds4_tokens *checkpoint, const ds4_tokens *prompt,
        uint32_t chunk, uint32_t keep_step, uint32_t keep_after,
        uint32_t stages, const int *fds,
        int (*eval)(ds4_session *, const int *, uint32_t, uint32_t, float *, char *, size_t),
        void (*before_frontier_wait)(ds4_session *), uint32_t capture_ring,
        int (*commit_captures)(ds4_session *, uint32_t, uint32_t, const float *),
        int (*save_local_shard)(ds4_session *, FILE *, uint32_t, uint32_t, char *, size_t),
        bool delayed_reconnect, int decode_token, float *logits, char *err, size_t errlen) {
    int primary = dup(fds[0]);
    if (primary < 0) return 1;
    int spare = fds[1] >= 0 ? dup(fds[1]) : -1;
    if (fds[1] >= 0 && spare < 0) {
        close(primary);
        return 1;
    }

    ds4_dist_route route = { .state = {
        .engine = owner->engine, .n_layers = stages, .use_control_for_work = true,
        .activation_bits = DS4_DIST_ACTIVATION_BITS_DEFAULT, .prefill_chunk = chunk, .prefill_window = 2,
    }, .request_id = 1 };
    pthread_mutex_init(&route.state.mu, NULL);
    pthread_cond_init(&route.state.route_changed, NULL);
    ds4_dist_session d = { .route = &route, .session_id = 1, .keep_step = keep_step, .keep_after = keep_after };
    ds4_dist_hello_fixed first = {
        .layer_start = 1, .layer_end = 1, .has_hidden = 1, .has_output = stages == 2u, .listen_port = 9001,
    };
    dist_coordinator_add_worker(&route.state, primary, "127.0.0.1", "9001", &first, NULL, NULL);
    for (uint32_t rank = 2; rank < stages; rank++) {
        ds4_dist_hello_fixed hello = {
            .layer_start = rank, .layer_end = rank, .has_hidden = 1,
            .has_output = rank + 1u == stages, .listen_port = 9000u + rank,
        };
        dist_coordinator_add_worker(&route.state, -1, "127.0.0.1", "9002", &hello, NULL, NULL);
    }
    dist_test_prefill_reconnect reconnect = { .state = &route.state, .hello = &first, .fd = spare };
    ds4_dist_session *saved = owner->distributed;
    int rc = dist_session_ensure_route(&d, err, errlen);
    if (rc == 0) {
        d.plan_produces_checkpoint = checkpoint && checkpoint->len > 0;
        owner->distributed = &d;
        if (d.plan_produces_checkpoint && decode_token < 0) {
            rc = ds4_session_sync(owner, checkpoint, err, errlen);
            if (rc == 0 && ds4_session_sync_start(owner) != checkpoint->len) {
                if (errlen) snprintf(err, errlen, "exact checkpoint did not report all rows reused");
                rc = 1;
            }
        }
    }
    if (rc == 0) {
        if (spare >= 0 && delayed_reconnect) {
            dist_test_reconnect = &reconnect;
            dist_test_reconnect_wait = dist_test_register_replacement;
        } else if (spare >= 0) {
            dist_coordinator_add_worker(&route.state, spare, "127.0.0.1", "9003", &first, NULL, NULL);
            if (decode_token >= 0)
                dist_coordinator_retire_worker(&route.state, d.plan.entry[0].registration);
            else
                d.plan_generation = dist_coordinator_generation(&route.state);
        }
        dist_test_prefill_eval = eval;
        dist_test_before_frontier_wait = before_frontier_wait;
        dist_test_capture_ring = capture_ring;
        dist_test_commit_captures = commit_captures;
        dist_test_save_local_shard = save_local_shard;
        rc = decode_token >= 0
            ? ds4_dist_session_eval(&d, owner, ds4_session_tokens(owner), decode_token, logits, err, errlen)
            : ds4_session_sync(owner, prompt, err, errlen);
        dist_test_save_local_shard = NULL;
        dist_test_commit_captures = NULL;
        dist_test_capture_ring = 0;
        dist_test_reconnect_wait = NULL;
        dist_test_reconnect = NULL;
        if (reconnect.started) pthread_join(reconnect.tid, NULL);
        dist_test_before_frontier_wait = NULL;
        dist_test_prefill_eval = NULL;
    }
    owner->distributed = saved;
    dist_route_plan_free(&d.plan);
    dist_test_clear_coordinator(&route.state);
    close(primary);
    if (spare >= 0) close(spare);
    return rc;
}
#endif

static void dist_step_transcript(ds4_tokens *transcript, const ds4_tokens *checkpoint, uint32_t pos0, int token) {
    ds4_tokens_copy(transcript, checkpoint);
    if (transcript->len > (int)pos0) transcript->len = (int)pos0;
    ds4_tokens_push(transcript, token);
}

static int dist_session_eval_step(
        ds4_dist_session *d, ds4_session *owner, const ds4_tokens *checkpoint,
        int token, float *logits, bool draft, int *drafts, uint32_t *n_drafts,
        char *err, size_t errlen) {
    dist_session_turn(d);
    if (dist_session_ensure_route(d, err, errlen) != 0) return 1;
    const uint32_t pos = (uint32_t)checkpoint->len;
    const bool reuse = d->plan_produces_checkpoint;
    int rc = 0;
    if (reuse) {
        rc = dist_coordinator_eval_span(&d->route->state, owner, &d->plan, &token, 1, pos,
                                       d->session_id, d->route->request_id++, false,
                                       draft, drafts, n_drafts, logits, NULL, err, errlen);
        if (rc == 0) return 0;
        DIST_DEBUG("decode eval span failed rc=%d err=%s", rc, err ? err : "(none)");
        if (n_drafts) *n_drafts = 0;
    } else if (errlen) {
        snprintf(err, errlen, "the checkpoint's producing route is no longer available");
    }

    ds4_tokens transcript = {0};
    dist_step_transcript(&transcript, checkpoint, pos, token);
    const uint64_t before = d->timeline;
    rc = dist_coordinator_rebuild_from_transcript(
        &d->route->state, owner, &d->plan, &transcript, pos, d->session_id, &d->route->request_id,
        logits, &d->plan_generation, reuse && dist_rc_route_lost(rc), err, errlen);
    ds4_tokens_free(&transcript);
    if (rc != 0 && (reuse || d->timeline != before)) dist_session_abandon_checkpoint(d, owner);
    return rc == 0 ? 0 : 1;
}

int ds4_dist_session_eval(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        int token,
        float *logits,
        char *err,
        size_t errlen) {
    if (!d || !owner || !checkpoint || checkpoint->len < 0 || !logits) {
        if (errlen) snprintf(err, errlen, "invalid distributed decode request");
        return 1;
    }
    return dist_session_eval_step(d, owner, checkpoint, token, logits, false, NULL, NULL, err, errlen);
}

typedef struct {
    uint64_t request_id;
    uint64_t result_hash;
    uint32_t pos0;
    double local_ms;
    int rc;
    bool captures;
    bool tried;
    bool sent;
    bool answered;
    bool done;
    bool settled;
    bool room_failed;
} dist_step_row;

enum { DIST_SESSION_STEP_IN_FLIGHT = 4 };

static int dist_step_row_awaiting(const dist_step_row *rows, int count, uint64_t request_id) {
    for (int i = 0; i < count; i++)
        if (rows[i].sent && !rows[i].answered && rows[i].request_id == request_id) return i;
    return -1;
}

static bool dist_session_overlap_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_DIST_SESSION_OVERLAP");
        on = env && strcmp(env, "1") == 0;
    }
    return on != 0;
}

int ds4_dist_sessions_eval(
        ds4_dist_session *const *d,
        ds4_session *const *owners,
        const int *tokens,
        float *const *logits,
        int count,
        char *err,
        size_t errlen) {
    if (!d || !owners || !tokens || !logits || count < 2 || !dist_session_overlap_enabled())
        return DS4_DIST_SESSIONS_TURNS;
    for (int i = 0; i < count; i++) {
        if (!d[i] || !owners[i] || !logits[i] || d[i]->route != d[0]->route) return DS4_DIST_SESSIONS_TURNS;
        const ds4_tokens *checkpoint = ds4_session_tokens(owners[i]);
        if (!checkpoint || checkpoint->len < 0) return DS4_DIST_SESSIONS_TURNS;
        for (int j = 0; j < i; j++)
            if (d[j] == d[i]) return DS4_DIST_SESSIONS_TURNS;
    }
    ds4_dist_coordinator_state *state = &d[0]->route->state;
    if (!state->use_control_for_work) return DS4_DIST_SESSIONS_TURNS;
    const uint64_t hidden_bytes64 = ds4_engine_hidden_f32_values(state->engine) * sizeof(float);
    if (hidden_bytes64 > UINT32_MAX) return DS4_DIST_SESSIONS_TURNS;
    const uint32_t hidden_bytes = (uint32_t)hidden_bytes64;
    for (int i = 0; i < count; i++) {
        if (dist_session_ensure_route(d[i], err, errlen) != 0) return 1;
        if (!d[i]->plan_produces_checkpoint || !d[i]->plan.count || d[i]->plan.entry[0].fd < 0)
            return DS4_DIST_SESSIONS_TURNS;
    }
    for (int i = 1; i < count; i++) {
        if (d[i]->plan.count != d[0]->plan.count) return DS4_DIST_SESSIONS_TURNS;
        for (uint32_t rank = 0; rank < d[0]->plan.count; rank++)
            if (d[i]->plan.entry[rank].registration != d[0]->plan.entry[rank].registration)
                return DS4_DIST_SESSIONS_TURNS;
    }
    dist_step_row *rows = calloc((size_t)count, sizeof(*rows));
    float *hidden = malloc(hidden_bytes);
    if (!rows || !hidden) {
        free(rows);
        free(hidden);
        if (errlen) snprintf(err, errlen, "out of memory for a pipeline step of %d sessions", count);
        return 1;
    }
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: pipeline sessions overlap across the stages: each session's row goes out while the "
                        "stages still work on the one before (%d sessions in this step)\n", count);
    }
    const bool profile = dist_decode_profile_enabled();
    const double step_t0 = dist_now_sec();
    const int work_fd = d[0]->plan.entry[0].fd;
    double wait_ms = 0.0;
    int rc = 0, next = 0, in_flight = 0;
    bool wire_whole = true;
    while (wire_whole && (in_flight > 0 || (rc == 0 && next < count))) {
        if (rc == 0 && next < count && in_flight < DIST_SESSION_STEP_IN_FLIGHT) {
            const int i = next++;
            dist_step_row *row = &rows[i];
            row->tried = true;
            row->pos0 = (uint32_t)ds4_session_tokens(owners[i])->len;
            uint64_t prefix_hash = DS4_DIST_TOKEN_HASH_INIT;
            if (dist_session_token_hash_prefix(owners[i], row->pos0, &prefix_hash, err, errlen) != 0) {
                row->rc = rc = DS4_DIST_LOCAL_EVAL_ERROR;
                continue;
            }
            row->result_hash = dist_token_hash_update_span(prefix_hash, &tokens[i], 1u);
            dist_session_turn(d[i]);
            state->spec_valid = false;
            row->captures = dist_span_wants_captures(state, &d[i]->plan, owners[i]);
            ds4_session_set_dflash_defer_commit(owners[i], row->captures);
            owners[i]->logits_behind = true;
            const double local_t0 = dist_now_sec();
            ds4_session_dflash_capture_at(owners[i], row->captures && ds4_session_dflash_rows_move(owners[i])
                                                         ? ds4_session_dflash_row(owners[i], row->pos0) : 0u);
            const int local_rc = ds4_session_eval_layer_slice(owners[i], &tokens[i], 1u, row->pos0,
                                                              state->local_start, state->local_end, NULL, hidden,
                                                              false, NULL, err, errlen);
            ds4_session_dflash_capture_at(owners[i], 0u);
            if (local_rc != 0) {
                row->rc = rc = DS4_DIST_LOCAL_EVAL_ERROR;
                continue;
            }
            row->local_ms = (dist_now_sec() - local_t0) * 1000.0;
            row->request_id = d[i]->route->request_id++;
            row->rc = rc = dist_coordinator_send_remote_work_on_fd(
                state, &d[i]->plan, work_fd, &tokens[i], 1u, row->pos0, d[i]->session_id,
                row->request_id, prefix_hash, row->result_hash, false, false,
                row->captures ? DS4_DIST_WORK_F_CAPTURES : 0u, hidden, hidden_bytes, NULL, 0u,
                dist_stage_images(owners[i]), err, errlen);
            row->sent = rc == 0;
            if (row->sent) in_flight++;
            row->room_failed = row->sent && ds4_session_dflash_room(owners[i], row->pos0 + 1u) != 0;
            continue;
        }
        uint32_t kind = 0, payload_bytes = 0;
        uint64_t answered = 0, result_hash = 0;
        void *payload = NULL;
        char row_err[256] = "";
        state->hop_count = 0;
        const double wait_t0 = dist_now_sec();
        ds4_gpu_pipeline_keepalive_idle(1);
        const int recv_rc = dist_recv_result_frame(work_fd, state, state, NULL, &answered, &kind, &result_hash,
                                                   &payload, &payload_bytes, row_err, sizeof(row_err));
        ds4_gpu_pipeline_keepalive_idle(0);
        wait_ms += (dist_now_sec() - wait_t0) * 1000.0;
        const int i = recv_rc == 0 || recv_rc == DS4_DIST_RECV_REMOTE_ERROR
                          ? dist_step_row_awaiting(rows, count, answered) : -1;
        if (i < 0) {
            if (recv_rc == 0) free(payload);
            wire_whole = false;
            if (rc == 0) {
                rc = 1;
                if (errlen)
                    snprintf(err, errlen, "%s",
                             row_err[0] ? row_err : "a pipeline result answers no request of this step");
            }
            continue;
        }
        dist_step_row *row = &rows[i];
        in_flight--;
        row->answered = true;
        row->rc = recv_rc;
        if (recv_rc == 0)
            row->rc = dist_coordinator_plain_result(state, owners[i], 1u, row->pos0, row->request_id,
                                                    row->result_hash, row->captures, false, NULL, NULL,
                                                    hidden_bytes, kind, result_hash, payload, payload_bytes,
                                                    false, false, 0.0, logits[i], row_err, sizeof(row_err));
        if (row->rc == 0 && row->room_failed) {
            row->rc = 1;
            snprintf(row_err, sizeof(row_err), "committing the held DFlash rows failed");
        }
        row->done = row->rc == 0;
        if (row->done) {
            if (logits[i] == owners[i]->logits) owners[i]->logits_behind = false;
            dist_stage_rate_note(state, &d[i]->plan, row->local_ms, 1u);
        } else if (rc == 0) {
            rc = row->rc;
            if (errlen) snprintf(err, errlen, "%s", row_err);
        }
    }
    free(hidden);
    if (!wire_whole) {
        shutdown(work_fd, SHUT_RDWR);
        dist_coordinator_retire_worker(state, d[0]->plan.entry[0].registration);
    }

    int replayed = 0, failed = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < count; i++) {
            dist_step_row *row = &rows[i];
            if (row->done || row->settled) continue;
            const bool lost = row->tried &&
                              ((row->sent && !row->answered) || (row->rc != 0 && dist_rc_route_lost(row->rc)));
            if (pass == 0 && !lost) continue;
            row->settled = true;
            int row_rc;
            if (!row->tried) {
                row_rc = ds4_dist_session_eval(d[i], owners[i], ds4_session_tokens(owners[i]), tokens[i],
                                               logits[i], err, errlen);
            } else {
                ds4_tokens transcript = {0};
                dist_step_transcript(&transcript, ds4_session_tokens(owners[i]), row->pos0, tokens[i]);
                dist_session_turn(d[i]);
                row_rc = dist_coordinator_rebuild_from_transcript(state, owners[i], &d[i]->plan,
                    &transcript, row->pos0, d[i]->session_id, &d[i]->route->request_id, logits[i],
                    &d[i]->plan_generation, lost, err, errlen);
                if (row_rc != 0) dist_session_abandon_checkpoint(d[i], owners[i]);
                ds4_tokens_free(&transcript);
                replayed++;
            }
            if (row_rc != 0) failed++;
        }
    }
    if (profile) {
        double local_ms = 0.0;
        for (int i = 0; i < count; i++) local_ms += rows[i].local_ms;
        fprintf(stderr,
                "ds4: dist decode profile: overlapped step sessions=%d local=%.3fms wait=%.3fms total=%.3fms replayed=%d failed=%d\n",
                count, local_ms, wait_ms, (dist_now_sec() - step_t0) * 1000.0, replayed, failed);
    }
    free(rows);
    return failed ? 1 : 0;
}

bool ds4_dist_session_dflash_supported(const ds4_dist_session *d, const ds4_session *owner) {
    return d && owner && d->plan_ready && dist_span_wants_captures(&d->route->state, &d->plan, owner);
}

bool ds4_dist_session_mtp_supported(const ds4_dist_session *d, const ds4_session *owner) {
    return d && owner && d->plan_ready && dist_span_wants_drafts(&d->route->state, &d->plan, owner);
}

int ds4_dist_session_eval_drafting(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        int token,
        float *logits,
        int *drafts,
        uint32_t *n_drafts,
        char *err,
        size_t errlen) {
    if (n_drafts) *n_drafts = 0;
    if (!d || !owner || !checkpoint || checkpoint->len < 0 || !logits || !drafts || !n_drafts) {
        if (errlen) snprintf(err, errlen, "invalid distributed decode request");
        return 1;
    }
    d->route->state.spec_valid = false;
    return dist_session_eval_step(d, owner, checkpoint, token, logits, true, drafts, n_drafts, err, errlen);
}

int ds4_dist_session_recv_drafts(ds4_dist_session *d, int *drafts, uint32_t *n_drafts,
                                 char *err, size_t errlen) {
    if (n_drafts) *n_drafts = 0;
    if (!d || !drafts || !n_drafts) return 1;
    if (!d->drafts_follow) return 0;
    d->drafts_follow = false;
    if (d->route->turn != d) {
        if (errlen) snprintf(err, errlen, "another session's span came between a verdict and its drafts");
        return 1;
    }
    uint32_t kind = 0, payload_bytes = 0;
    uint64_t hash = 0;
    void *payload = NULL;
    int rc = dist_recv_result_alloc(d->drafts_fd, &d->route->state, NULL, d->drafts_request_id,
                                    &kind, &hash, &payload, &payload_bytes, err, errlen);
    if (rc != 0) {
        DIST_DEBUG("drafts frame failed rc=%d err=%s", rc, err ? err : "(none)");
        return 1;
    }
    const int64_t tail = kind == DS4_DIST_RESULT_DRAFTS
        ? dist_drafts_tail_parse(payload, payload_bytes, 0, drafts, n_drafts) : -1;
    free(payload);
    if (tail < 0 || (uint64_t)tail != payload_bytes) {
        *n_drafts = 0;
        if (errlen) snprintf(err, errlen, "distributed drafts frame is not whole (kind %u, %u bytes)", kind, payload_bytes);
        return 1;
    }
    return 0;
}

int ds4_dist_session_verify(
        ds4_dist_session *d,
        ds4_session *owner,
        const ds4_tokens *checkpoint,
        const int *toks,
        uint32_t n,
        uint32_t *keep,
        float *logits,
        char *err,
        size_t errlen) {
    dist_session_turn(d);
    if (d) d->route->state.spec_valid = false;
    return ds4_dist_session_verify_mtp(d, owner, checkpoint, toks, n, keep, logits,
                                       NULL, NULL, NULL, err, errlen);
}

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
        size_t errlen) {
    dist_session_turn(d);
    if (d) d->route->state.spec_valid = false;
    if (n_drafts) *n_drafts = 0;
    if (replacement) *replacement = -1;
    if (!d || !owner || !checkpoint || checkpoint->len < 0 || !toks || n < 2u || !keep || !logits) {
        if (errlen) snprintf(err, errlen, "invalid distributed verify request");
        return 1;
    }
    if (dist_session_ensure_route(d, err, errlen) != 0) return 1;
    if (!d->plan_produces_checkpoint) {
        if (errlen) snprintf(err, errlen, "distributed verify needs to resynchronize its checkpoint");
        return 1;
    }
    *keep = 0;
    d->drafts_follow = false;
    int draws_words[DS4_SPEC_DRAWS_WORDS_MAX];
    const uint32_t n_draws_words = replacement ? ds4_session_spec_draws_words(owner, n - 1u, draws_words) : 0u;
    const uint64_t request_id = d->route->request_id++;
    int rc = dist_coordinator_verify_span(&d->route->state,
                                          owner,
                                          &d->plan,
                                          toks,
                                          n,
                                          (uint32_t)checkpoint->len,
                                          d->session_id,
                                          request_id,
                                          keep,
                                          drafts != NULL && n_drafts != NULL,
                                          drafts,
                                          n_drafts,
                                          &d->drafts_follow,
                                          n_draws_words ? draws_words : NULL,
                                          n_draws_words,
                                          replacement,
                                          logits,
                                          err,
                                          errlen);
    if (rc == 0 && d->drafts_follow) {
        d->drafts_fd = d->plan.entry[0].fd;
        d->drafts_request_id = request_id;
    }
    if (rc != 0) {
        DIST_DEBUG("verify span failed rc=%d err=%s", rc, err ? err : "(none)");
        d->plan_ready = false;
        d->plan_generation = 0;
        return 1;
    }
    return 0;
}

static int dist_run_coordinator(ds4_engine *engine, const ds4_dist_options *opt, const ds4_dist_generation_options *gen) {
    char err[256];
    ds4_gpu_pipeline_keepalive_start();
    int listen_fd = dist_open_listener(opt->listen_host, opt->listen_port, err, sizeof(err));
    if (listen_fd < 0) {
        ds4_gpu_pipeline_keepalive_stop();
        fprintf(stderr, "ds4: distributed coordinator: %s\n", err);
        return 1;
    }

    ds4_dist_coordinator_state state;
    memset(&state, 0, sizeof(state));
    state.engine = engine;
    state.model_id = (uint32_t)ds4_engine_model_id(engine);
    state.n_layers = (uint32_t)ds4_engine_layer_count(engine);
    state.local_start = opt->layers.start;
    state.local_end = dist_resolved_layer_end(opt, state.n_layers);
    state.ctx_size = gen && gen->ctx_size > 0 ? (uint32_t)gen->ctx_size : 0u;
    state.local_has_output = opt->layers.has_output;
    state.local_can_output_head = ds4_engine_has_output_head(engine);
    state.replay_check = opt->replay_check;
    state.debug = opt->debug;
    state.use_control_for_work = gen && gen->prompt;
    state.prefill_chunk = opt->prefill_chunk;
    state.prefill_window = opt->prefill_window;
    state.activation_bits = dist_activation_bits_or_default(opt->activation_bits);
    state.transport = opt->transport;
    state.rdma_device = opt->rdma_device;
    state.rdma_gid_index = opt->rdma_gid_index;
    state.rdma_gid_index_set = opt->rdma_gid_index_set;
    pthread_mutex_init(&state.mu, NULL);
    pthread_cond_init(&state.route_changed, NULL);

    char local_end[32];
    if (opt->layers.has_output) snprintf(local_end, sizeof(local_end), "output");
    else snprintf(local_end, sizeof(local_end), "%u", opt->layers.end);
    DIST_COORD_DEBUG(&state,
                     "ds4: distributed coordinator: listening on %s:%d model_id=%u layers=%u local=%u:%s activation_bits=%u\n",
                     opt->listen_host,
                     opt->listen_port,
                     state.model_id,
                     state.n_layers,
                     opt->layers.start,
                     local_end,
                     state.activation_bits);

    ds4_dist_accept_ctx accept_ctx = {
        .state = &state,
        .listen_fd = listen_fd,
    };
    if (!gen || !gen->prompt) {
        dist_coordinator_accept_main(&accept_ctx);
        ds4_gpu_pipeline_keepalive_stop();
        return 0;
    }

    pthread_t accept_tid;
    if (pthread_create(&accept_tid, NULL, dist_coordinator_accept_main, &accept_ctx) != 0) {
        fprintf(stderr, "ds4: distributed coordinator: pthread_create failed for accept loop\n");
        close(listen_fd);
        ds4_gpu_pipeline_keepalive_stop();
        return 1;
    }
    pthread_detach(accept_tid);

    int rc = dist_run_coordinator_generation(&state, gen);
    ds4_gpu_pipeline_keepalive_stop();
    return rc;
}

static int dist_bulk_answer(ds4_dist_worker_state *state, ds4_dist_worker_upstream *upstream, uint32_t bytes) {
    uint32_t wire[2];
    char err[256] = "", why[256] = "";
    if (bytes != sizeof(wire) || upstream->bulk) {
        fprintf(stderr, "ds4: distributed worker: a pipeline link was asked for %s\n",
                upstream->bulk ? "twice on one connection" : "with a malformed frame");
        return -1;
    }
    const int got = dist_read_full(upstream->fd, wire, sizeof(wire));
    if (got <= 0) return got == 0 ? 0 : -1;
    const uint32_t up_start = ntohl(wire[0]), up_end = ntohl(wire[1]);
    char host[NI_MAXHOST];
    uint32_t port = 0;
    int listener = -1;
    if (state->transport != DS4_TP_TRANSPORT_TCP) {
        const int picked = dist_bulk_listen(upstream->fd, host, sizeof(host), &listener, why, sizeof(why));
        if (picked > 0) port = (uint32_t)picked;
    }
    pthread_mutex_lock(&upstream->write_mu);
    int sent = dist_bulk_write_words(upstream->fd, DS4_DIST_MSG_BULK_OFFER, &port, 1u);
    pthread_mutex_unlock(&upstream->write_mu);
    if (sent != 0) {
        if (listener >= 0) close(listener);
        return -1;
    }
    if (port == 0u) {
        if (state->transport == DS4_TP_TRANSPORT_RDMA) {
            fprintf(stderr, "ds4: distributed worker: the pipeline link from layers %u:%u has no port here (%s) "
                            "and --transport rdma forbids tcp\n", up_start, up_end, why);
            return -1;
        }
        dist_bulk_log(up_start, up_end, state->layer_start, state->layer_end, false, 0u,
                      state->transport == DS4_TP_TRANSPORT_TCP ? "--transport tcp" : why);
        return 1;
    }
    ds4_dist_bulk *bulk = dist_bulk_create(DS4_TP_LEADER, host, (int)port, listener, state->transport,
                                           state->rdma_device, state->rdma_gid_index,
                                           state->rdma_gid_index_set, why, sizeof(why));
    const uint32_t mine = bulk && bulk->rdma ? 1u : (!bulk && ds4_link_auth_error(why)) ? 2u : 0u;
    uint32_t theirs = 0;
    if (dist_bulk_read_words(upstream->fd, DS4_DIST_MSG_BULK_STATE, &theirs, 1u, err, sizeof(err)) != 0) {
        dist_bulk_unref(bulk);
        fprintf(stderr, "ds4: distributed worker: %s\n", err);
        return -1;
    }
    pthread_mutex_lock(&upstream->write_mu);
    sent = dist_bulk_write_words(upstream->fd, DS4_DIST_MSG_BULK_STATE, &mine, 1u);
    pthread_mutex_unlock(&upstream->write_mu);
    if (sent != 0) {
        dist_bulk_unref(bulk);
        return -1;
    }
    if (dist_bulk_settle(bulk, mine, theirs, why, state->transport, up_start, up_end,
                         state->layer_start, state->layer_end, &upstream->bulk, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: distributed worker: %s\n", err);
        return -1;
    }
    return 1;
}

static int dist_bulk_take_hidden(ds4_dist_worker_upstream *upstream, void **payload, uint32_t *bytes) {
    if (*bytes < sizeof(ds4_dist_work_fixed)) return 1;
    ds4_dist_work_fixed *fixed = *payload;
    const uint32_t flags = ntohl(fixed->flags);
    if (!(flags & DS4_DIST_WORK_F_HIDDEN_BULK)) return 1;
    const uint32_t token_bytes = ntohl(fixed->token_bytes), hidden_bytes = ntohl(fixed->input_hc_bytes);
    const uint64_t head = (uint64_t)sizeof(*fixed) + token_bytes;
    if (!upstream->bulk || !hidden_bytes || head > *bytes || (uint64_t)*bytes + hidden_bytes > UINT32_MAX) {
        fprintf(stderr, "ds4: distributed worker: a WORK frame names hidden rows on a pipeline link %s\n",
                upstream->bulk ? "with sizes that do not fit" : "this connection does not have");
        return -1;
    }
    uint8_t *grown = realloc(*payload, (size_t)*bytes + hidden_bytes);
    if (!grown) {
        fprintf(stderr, "ds4: distributed worker: out of memory for %u bytes of hidden rows\n", hidden_bytes);
        return -1;
    }
    *payload = grown;
    memmove(grown + head + hidden_bytes, grown + head, (size_t)(*bytes - head));
    ds4_dist_bulk *bulk = upstream->bulk;
    const uint32_t before = ds4_tp_cables(bulk->tp);
    if (!ds4_tp_big_gate_exchange_sizes(bulk->tp, 0u, ++bulk->seq, NULL, 0, grown + head, hidden_bytes)) {
        fprintf(stderr, "ds4: distributed worker: the pipeline link lost a chunk of %u bytes\n", hidden_bytes);
        return -1;
    }
    const uint32_t after = ds4_tp_cables(bulk->tp);
    if (after != before) ds4_status_pipeline_link(ds4_tp_is_rdma(bulk->tp), after);
    ((ds4_dist_work_fixed *)grown)->flags = htonl(flags & ~DS4_DIST_WORK_F_HIDDEN_BULK);
    *bytes += hidden_bytes;
    return 1;
}

static int dist_worker_handle_ordered_restore_probe(ds4_dist_worker_upstream *upstream, uint32_t bytes) {
    if (bytes != sizeof(upstream->restore_nonce)) return -1;
    int rc = dist_read_full(upstream->fd, upstream->restore_nonce, sizeof(upstream->restore_nonce));
    if (rc <= 0) return rc;
    ds4_dist_worker_state *state = upstream->state;
    pthread_mutex_lock(&state->mu);
    upstream->ordered_restore = state->registered &&
        memcmp(upstream->restore_nonce, state->registration_nonce, sizeof(upstream->restore_nonce)) == 0;
    pthread_mutex_unlock(&state->mu);
    pthread_mutex_lock(&upstream->write_mu);
    rc = dist_send_snapshot_done(upstream->fd, 0, upstream->ordered_restore ? 0u : 1u,
                                 upstream->ordered_restore ? NULL : "stale distributed worker registration");
    pthread_mutex_unlock(&upstream->write_mu);
    return rc;
}

static int dist_worker_handle_addrs_ask(ds4_dist_worker_upstream *upstream, uint32_t bytes) {
    if (bytes != 0 && dist_discard_bytes(upstream->fd, bytes) <= 0) return -1;
    char addrs[NI_MAXHOST];
    dist_collect_local_hop_hosts(addrs, sizeof(addrs));
    const uint32_t len = (uint32_t)strlen(addrs);
    pthread_mutex_lock(&upstream->write_mu);
    const int rc = dist_write_frame_header(upstream->fd, DS4_DIST_MSG_ADDRS_OFFER, len) != 0 ||
                   (len > 0 && dist_write_full(upstream->fd, addrs, len) != 0) ? -1 : 1;
    pthread_mutex_unlock(&upstream->write_mu);
    return rc;
}

static int dist_worker_read_loop(ds4_dist_worker_state *state, int fd) {
    ds4_dist_worker_upstream upstream;
    dist_worker_upstream_init(&upstream, state, fd);
    int loop_rc = 0;

    for (;;) {
        uint32_t type = 0, bytes = 0;
        char err[256];
        int rc = dist_read_frame_header(fd, &type, &bytes, err, sizeof(err));
        if (rc == 0) break;
        if (rc < 0) {
            fprintf(stderr, "ds4: distributed worker: protocol error: %s\n", err);
            loop_rc = 1;
            break;
        }
        if (type == DS4_DIST_MSG_ERROR) {
            char msg[512];
            uint32_t n = bytes < sizeof(msg) - 1u ? bytes : (uint32_t)sizeof(msg) - 1u;
            rc = dist_read_full(fd, msg, n);
            if (rc <= 0) {
                loop_rc = 1;
                break;
            }
            msg[n] = '\0';
            if (bytes > n) dist_discard_bytes(fd, bytes - n);
            fprintf(stderr, "ds4: distributed worker: coordinator error: %s\n", msg);
            loop_rc = 1;
            break;
        }
        if (type == DS4_DIST_MSG_WORK) {
            rc = dist_worker_handle_work(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_BULK_ASK) {
            rc = dist_bulk_answer(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_ADDRS_ASK) {
            rc = dist_worker_handle_addrs_ask(&upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_SAVE_REQ) {
            rc = dist_worker_handle_snapshot_save(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_ORDERED_PROBE) {
            rc = dist_worker_handle_ordered_restore_probe(&upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_LOAD_BEGIN) {
            rc = dist_worker_handle_snapshot_load(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        rc = dist_discard_bytes(fd, bytes);
        if (rc <= 0) {
            loop_rc = rc == 0 ? 0 : 1;
            break;
        }
        pthread_mutex_lock(&upstream.write_mu);
        dist_send_error(fd, "unsupported distributed worker frame");
        pthread_mutex_unlock(&upstream.write_mu);
        fprintf(stderr, "ds4: distributed worker: rejected unsupported frame type %u\n", type);
        loop_rc = 1;
        break;
    }

    dist_worker_upstream_destroy(&upstream);
    return loop_rc;
}

static int dist_send_work_result(
        int fd,
        uint64_t request_id,
        uint64_t result_hash,
        uint32_t status,
        uint32_t result_kind,
        uint32_t payload_bits,
        const ds4_dist_telemetry_fixed *telemetry,
        uint32_t telemetry_count,
        const void *payload,
        uint32_t payload_bytes) {
    if (payload_bytes != 0 && !payload) return -1;
    if (telemetry_count != 0 && !telemetry) return -1;
    uint32_t wire_payload_bytes = payload_bytes;
    uint64_t hidden_values = 0;
    if (status == 0 && result_kind == DS4_DIST_RESULT_HIDDEN_STATE) {
        payload_bits = dist_activation_bits_or_default(payload_bits);
        if (!dist_activation_bits_valid(payload_bits) ||
            (payload_bytes % (uint32_t)sizeof(float)) != 0)
            return -1;
        hidden_values = payload_bytes / (uint32_t)sizeof(float);
        if (!dist_activation_wire_bytes(payload_bits, hidden_values, &wire_payload_bytes))
            return -1;
    } else if (status == 0 && result_kind == DS4_DIST_RESULT_LOGITS) {
        payload_bits = 32u;
    } else {
        payload_bits = 0;
    }
    const uint64_t telemetry_bytes64 =
        (uint64_t)telemetry_count * sizeof(ds4_dist_telemetry_fixed);
    if (telemetry_bytes64 > UINT32_MAX) return -1;
    const uint32_t telemetry_bytes = (uint32_t)telemetry_bytes64;
    const uint64_t frame_bytes = sizeof(ds4_dist_result_fixed) +
                                 telemetry_bytes64 +
                                 (uint64_t)wire_payload_bytes;
    if (frame_bytes > UINT32_MAX) return -1;

    ds4_dist_result_fixed r;
    dist_u64_to_halves(request_id, &r.request_hi, &r.request_lo);
    dist_u64_to_halves(status == 0 ? result_hash : 0,
                       &r.result_hash_hi,
                       &r.result_hash_lo);
    r.status = status;
    r.result_kind = result_kind;
    r.telemetry_count = telemetry_count;
    r.telemetry_bytes = telemetry_bytes;
    r.payload_bytes = wire_payload_bytes;
    r.payload_bits = payload_bits;

    ds4_dist_result_fixed wire = r;
    dist_result_to_wire(&wire);
    if (dist_write_frame_header(fd, DS4_DIST_MSG_RESULT, (uint32_t)frame_bytes) != 0) return -1;
    if (dist_write_full(fd, &wire, sizeof(wire)) != 0) return -1;
    for (uint32_t i = 0; i < telemetry_count; i++) {
        ds4_dist_telemetry_fixed tw = telemetry[i];
        dist_telemetry_to_wire(&tw);
        if (dist_write_full(fd, &tw, sizeof(tw)) != 0) return -1;
    }
    if (status == 0 && result_kind == DS4_DIST_RESULT_HIDDEN_STATE && wire_payload_bytes != 0) {
        if (dist_write_activation_payload(fd, payload, hidden_values, payload_bits) != 0) return -1;
    } else if (payload_bytes && payload && dist_write_full(fd, payload, payload_bytes) != 0) {
        return -1;
    }
    return 1;
}

static int dist_send_work_error(int fd, uint64_t request_id, const char *msg) {
    if (!msg) msg = "distributed work failed";
    size_t len = strlen(msg);
    if (len > UINT32_MAX) len = UINT32_MAX;
    return dist_send_work_result(fd, request_id, 0, 1, 0, 0, NULL, 0, msg, (uint32_t)len);
}

#ifdef DS4_TEST_HOOKS
int ds4_dist_test_recv_work(int fd, uint32_t *pos, uint32_t *rows, uint32_t *flags,
                            uint64_t *request, uint64_t *hash) {
    uint32_t type, bytes;
    ds4_dist_work_fixed work;
    if (dist_read_frame_header(fd, &type, &bytes, NULL, 0) <= 0 ||
        type != DS4_DIST_MSG_WORK || bytes < sizeof(work) ||
        dist_read_full(fd, &work, sizeof(work)) <= 0 ||
        dist_discard_bytes(fd, bytes - (uint32_t)sizeof(work)) <= 0)
        return 1;
    dist_work_from_wire(&work);
    *pos = work.pos0;
    *rows = work.n_tokens;
    *flags = work.flags;
    *request = dist_u64_from_halves(work.request_hi, work.request_lo);
    *hash = dist_u64_from_halves(work.result_hash_hi, work.result_hash_lo);
    return 0;
}

int ds4_dist_test_reply_work(int fd, uint32_t flags, uint32_t rows, uint64_t request, uint64_t hash,
                             bool missing_prefix, float logit) {
    if (missing_prefix)
        return dist_send_work_error(fd, request, "worker needs the prefix replayed") <= 0;
    if (flags & DS4_DIST_WORK_F_ACK_ONLY)
        return dist_send_work_result(fd, request, hash, 0, DS4_DIST_RESULT_ACK, 0,
                                     NULL, 0, NULL, 0) <= 0;
    const uint32_t values = DS4_N_VOCAB + ((flags & DS4_DIST_WORK_F_CAPTURES) ? rows : 0u);
    float *payload = malloc((size_t)values * sizeof(float));
    if (!payload) return 1;
    for (uint32_t i = 0; i < values; i++) payload[i] = logit;
    const int rc = dist_send_work_result(fd, request, hash, 0, DS4_DIST_RESULT_LOGITS, 0,
                                         NULL, 0, payload, values * sizeof(float));
    free(payload);
    return rc <= 0;
}

typedef struct {
    int first;
    int replacement;
} dist_test_usage_workers;

static void *dist_test_usage_work(void *ud) {
    const dist_test_usage_workers *workers = ud;
    const uint32_t positions[] = {0, 1, 2, 3, 0, 0};
    const uint32_t lengths[] = {1, 1, 1, 1, 4, 4};
    for (size_t i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        const int fd = i == 5 ? workers->replacement : workers->first;
        uint32_t pos, rows, flags;
        uint64_t request, hash;
        if (ds4_dist_test_recv_work(fd, &pos, &rows, &flags, &request, &hash) != 0 ||
            pos != positions[i] || rows != lengths[i] ||
            !!(flags & DS4_DIST_WORK_F_RESET_SESSION) != (pos == 0) ||
            ds4_dist_test_reply_work(fd, flags, rows, request, hash, i == 3, 0.0f) != 0)
            return ud;
    }
    return NULL;
}

static int dist_test_usage_eval(ds4_session *owner, const int *tokens, uint32_t rows,
                                uint32_t pos, float *hidden, char *err, size_t errlen) {
    if (ds4_session_pos(owner) != (int)pos) {
        if (errlen) snprintf(err, errlen, "test prefill cursor does not match the work");
        return 1;
    }
    if (hidden)
        memset(hidden, 0, (size_t)rows * ds4_engine_hidden_f32_values(owner->engine) * sizeof(*hidden));
    else if (pos != 0 && (pos != 4 || rows != 1))
        return 1;
    ds4_session_slice_commit_timeline(owner, tokens, rows);
    return 0;
}

static int dist_test_usage_help(void *ud, ds4_session *owner, const int *tokens,
                                 uint32_t upto, uint32_t chunk, char *err, size_t errlen) {
    bool *advanced = ud;
    const int pos = ds4_session_pos(owner);
    if (*advanced || pos != 2 || chunk != 2 || upto != 5) {
        if (errlen) snprintf(err, errlen, "unexpected co-prefill range");
        return 1;
    }
    ds4_session_slice_commit_timeline(owner, tokens + pos, chunk);
    *advanced = true;
    return 0;
}

bool ds4_dist_test_http_prefill_usage(
        void (*observe)(ds4_engine *, ds4_session *, unsigned, void *), void *ctx) {
    int fds[2][2] = {{-1, -1}, {-1, -1}};
    bool ok = false;
    const struct timeval timeout = {.tv_sec = 5};
    for (size_t i = 0; i < 2; i++) {
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds[i]) != 0) goto close_fds;
        for (size_t j = 0; j < 2; j++) {
            const int fd = fds[i][j];
#ifdef SO_NOSIGPIPE
            const int one = 1;
            if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) goto close_fds;
#endif
            if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
                setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0) goto close_fds;
        }
    }
    dist_test_usage_workers workers = {fds[0][1], fds[1][1]};
    pthread_t worker;
    if (pthread_create(&worker, NULL, dist_test_usage_work, &workers) != 0) goto close_fds;

    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape.n_embd = g_ds4_shape.n_hc = g_ds4_shape.n_vocab = 1;
    g_ds4_shape.n_head_dim = g_ds4_shape.n_indexer_head_dim = 1;
    ds4_engine *engine = ds4_engine_new_test_dummy();
    engine->backend = DS4_BACKEND_CPU;
    engine->vocab.n_vocab = 1;
    ds4_dist_route route = {.state = {
        .engine = engine, .n_layers = 2, .use_control_for_work = true,
        .activation_bits = DS4_DIST_ACTIVATION_BITS_DEFAULT, .prefill_chunk = 8,
        .mu = PTHREAD_MUTEX_INITIALIZER, .route_changed = PTHREAD_COND_INITIALIZER,
    }, .request_id = 1};
    ds4_dist_session session = {.route = &route, .session_id = 1};
    ds4_session *owner = ds4_session_new_test_checkpoint(NULL, 0);
    float logits = 0.0f;
    owner->engine = engine;
    owner->distributed = &session;
    owner->ctx_size = owner->prefill_cap = 8;
    owner->logits = &logits;
    ds4_dist_hello_fixed head = {.layer_start = 1, .layer_end = 1, .has_output = 1,
                                .has_hidden = 1, .listen_port = 9001};
    dist_coordinator_add_worker(&route.state, fds[0][0], "127.0.0.1", "9001", &head, NULL, NULL);
    dist_test_prefill_eval = dist_test_usage_eval;
    observe(engine, owner, 0, ctx);
    ds4_dist_hello_fixed unrelated = {.has_hidden = 1, .listen_port = 9002};
    dist_coordinator_add_worker(&route.state, -1, "127.0.0.2", "9002", &unrelated, NULL, NULL);
    for (unsigned step = 1; step <= 3; step++) observe(engine, owner, step, ctx);
    head.nonce[0] = 1;
    dist_coordinator_add_worker(&route.state, fds[1][0], "127.0.0.1", "9001", &head, NULL, NULL);
    observe(engine, owner, 4, ctx);
    observe(engine, owner, 5, ctx);
    shutdown(fds[0][0], SHUT_RDWR);
    shutdown(fds[1][0], SHUT_RDWR);
    void *result = NULL;
    ok = pthread_join(worker, &result) == 0 && result == NULL;
    if (ok) {
        ds4_session_invalidate(owner);
        session.plan_ready = false;
        route.state.local_end = 1;
        route.state.local_has_output = true;
        route.state.prefill_chunk = owner->prefill_cap = 2;
        observe(engine, owner, 6, ctx);
        bool advanced = false;
        ds4_engine_set_prefill_helper(engine, dist_test_usage_help, &advanced);
        observe(engine, owner, 7, ctx);
        ds4_engine_set_prefill_helper(engine, NULL, NULL);
        ok = advanced;
    }
    dist_test_prefill_eval = NULL;
    dist_route_plan_free(&session.plan);
    dist_test_clear_coordinator(&route.state);
    kv_cache_free(&owner->cpu_cache);
    ds4_session_free_test_checkpoint(owner);
    free(engine);
    g_ds4_shape = saved_shape;
close_fds:
    for (size_t i = 0; i < 2; i++)
        for (size_t j = 0; j < 2; j++)
            if (fds[i][j] >= 0) close(fds[i][j]);
    return ok;
}
#endif

static int dist_send_snapshot_begin(
        int fd,
        const ds4_dist_snapshot_begin_fixed *begin,
        const int *tokens,
        const char *msg) {
    uint64_t token_bytes64 = (uint64_t)begin->token_count * sizeof(uint32_t);
    if (token_bytes64 > UINT32_MAX || begin->token_bytes != (uint32_t)token_bytes64) return -1;
    uint32_t msg_len = msg ? (uint32_t)strlen(msg) : 0u;
    if (msg_len != begin->message_bytes) return -1;
    uint64_t frame_bytes64 = sizeof(*begin) + token_bytes64 + msg_len;
    if (frame_bytes64 > UINT32_MAX) return -1;
    ds4_dist_snapshot_begin_fixed wire = *begin;
    dist_snapshot_begin_to_wire(&wire);
    if (dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_BEGIN, (uint32_t)frame_bytes64) != 0) return -1;
    if (dist_write_full(fd, &wire, sizeof(wire)) != 0) return -1;
    for (uint32_t i = 0; i < begin->token_count; i++) {
        uint32_t t = htonl((uint32_t)tokens[i]);
        if (dist_write_full(fd, &t, sizeof(t)) != 0) return -1;
    }
    if (msg_len && dist_write_full(fd, msg, msg_len) != 0) return -1;
    return 1;
}

static int dist_send_snapshot_error(
        int fd,
        uint64_t request_id,
        uint64_t session_id,
        uint32_t model_id,
        uint32_t layer_start,
        uint32_t layer_end,
        const char *msg) {
    if (!msg) msg = "distributed snapshot failed";
    size_t len = strlen(msg);
    if (len > UINT32_MAX) len = UINT32_MAX;
    ds4_dist_snapshot_begin_fixed begin;
    memset(&begin, 0, sizeof(begin));
    begin.model_id = model_id;
    dist_u64_to_halves(session_id, &begin.session_hi, &begin.session_lo);
    dist_u64_to_halves(request_id, &begin.request_hi, &begin.request_lo);
    begin.layer_start = layer_start;
    begin.layer_end = layer_end;
    begin.status = 1;
    begin.message_bytes = (uint32_t)len;
    return dist_send_snapshot_begin(fd, &begin, NULL, msg);
}

static int dist_send_snapshot_done(int fd, uint64_t request_id, uint32_t status, const char *msg) {
    if (!msg) msg = "";
    size_t len = strlen(msg);
    if (len > UINT32_MAX) len = UINT32_MAX;
    ds4_dist_snapshot_done_fixed done;
    memset(&done, 0, sizeof(done));
    dist_u64_to_halves(request_id, &done.request_hi, &done.request_lo);
    done.status = status;
    done.message_bytes = (uint32_t)len;
    uint64_t frame_bytes64 = sizeof(done) + len;
    if (frame_bytes64 > UINT32_MAX) return -1;
    ds4_dist_snapshot_done_fixed wire = done;
    dist_snapshot_done_to_wire(&wire);
    if (dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_DONE, (uint32_t)frame_bytes64) != 0) return -1;
    if (dist_write_full(fd, &wire, sizeof(wire)) != 0) return -1;
    if (len && dist_write_full(fd, msg, len) != 0) return -1;
    return 1;
}

static int dist_send_snapshot_file_chunks(int fd, uint64_t request_id, FILE *fp, uint64_t bytes) {
    uint8_t *buf = malloc(DS4_DIST_SNAPSHOT_CHUNK_BYTES);
    if (!buf) return -1;
    int rc = 1;
    while (bytes != 0) {
        const uint32_t n = bytes > DS4_DIST_SNAPSHOT_CHUNK_BYTES ?
            DS4_DIST_SNAPSHOT_CHUNK_BYTES : (uint32_t)bytes;
        if (fread(buf, 1, n, fp) != n) {
            rc = -1;
            break;
        }
        ds4_dist_snapshot_chunk_fixed chunk;
        dist_u64_to_halves(request_id, &chunk.request_hi, &chunk.request_lo);
        chunk.chunk_bytes = n;
        ds4_dist_snapshot_chunk_fixed wire = chunk;
        dist_snapshot_chunk_to_wire(&wire);
        const uint32_t frame_bytes = (uint32_t)sizeof(wire) + n;
        if (dist_write_frame_header(fd, DS4_DIST_MSG_SNAPSHOT_CHUNK, frame_bytes) != 0 ||
            dist_write_full(fd, &wire, sizeof(wire)) != 0 ||
            dist_write_full(fd, buf, n) != 0) {
            rc = -1;
            break;
        }
        bytes -= n;
    }
    free(buf);
    return rc;
}

static bool dist_route_get_entry(
        const void *route_blob,
        uint32_t route_bytes,
        uint32_t route_count,
        uint32_t target_index,
        ds4_dist_route_entry *out,
        char *err,
        size_t errlen) {
    if (!route_blob || !out || target_index >= route_count) {
        if (errlen) snprintf(err, errlen, "invalid route entry index");
        return false;
    }
    const uint8_t *p = route_blob;
    uint32_t remaining = route_bytes;
    for (uint32_t i = 0; i < route_count; i++) {
        if (remaining < sizeof(ds4_dist_route_fixed)) {
            if (errlen) snprintf(err, errlen, "truncated route entry");
            return false;
        }
        ds4_dist_route_fixed fixed;
        memcpy(&fixed, p, sizeof(fixed));
        dist_route_from_wire(&fixed);
        p += sizeof(fixed);
        remaining -= (uint32_t)sizeof(fixed);
        if (fixed.host_len == 0 || fixed.host_len >= NI_MAXHOST || fixed.host_len > remaining) {
            if (errlen) snprintf(err, errlen, "invalid route host length");
            return false;
        }
        if (dist_bytes_have_nul(p, fixed.host_len)) {
            if (errlen) snprintf(err, errlen, "route host contains NUL bytes");
            return false;
        }
        if (i == target_index) {
            memcpy(out->host, p, fixed.host_len);
            out->host[fixed.host_len] = '\0';
            out->port = fixed.port;
            out->layer_start = fixed.layer_start;
            out->layer_end = fixed.layer_end;
            out->flags = fixed.flags;
            out->fd = -1;
            return true;
        }
        p += fixed.host_len;
        remaining -= fixed.host_len;
    }
    if (remaining != 0) {
        if (errlen) snprintf(err, errlen, "route payload has trailing bytes");
        return false;
    }
    if (errlen) snprintf(err, errlen, "route entry not found");
    return false;
}

static bool dist_route_get_return_target(
        const void *route_blob,
        uint32_t route_bytes,
        uint32_t route_count,
        ds4_dist_route_return *out,
        char *err,
        size_t errlen) {
    if (!route_blob || !out || route_count == 0) {
        if (errlen) snprintf(err, errlen, "invalid route final destination");
        return false;
    }
    const uint8_t *p = route_blob;
    uint32_t remaining = route_bytes;
    for (uint32_t i = 0; i < route_count; i++) {
        if (remaining < sizeof(ds4_dist_route_fixed)) {
            if (errlen) snprintf(err, errlen, "truncated route entry");
            return false;
        }
        ds4_dist_route_fixed fixed;
        memcpy(&fixed, p, sizeof(fixed));
        dist_route_from_wire(&fixed);
        p += sizeof(fixed);
        remaining -= (uint32_t)sizeof(fixed);
        if (fixed.host_len > remaining) {
            if (errlen) snprintf(err, errlen, "invalid route host length");
            return false;
        }
        if (dist_bytes_have_nul(p, fixed.host_len)) {
            if (errlen) snprintf(err, errlen, "route host contains NUL bytes");
            return false;
        }
        p += fixed.host_len;
        remaining -= fixed.host_len;
    }
    if (remaining < sizeof(ds4_dist_route_return_fixed)) {
        if (errlen) snprintf(err, errlen, "route payload missing final destination");
        return false;
    }
    ds4_dist_route_return_fixed fixed;
    memcpy(&fixed, p, sizeof(fixed));
    dist_route_return_from_wire(&fixed);
    p += sizeof(fixed);
    remaining -= (uint32_t)sizeof(fixed);
    if (fixed.host_len >= NI_MAXHOST || fixed.host_len > remaining) {
        if (errlen) snprintf(err, errlen, "invalid route final destination host length");
        return false;
    }
    if (dist_bytes_have_nul(p, fixed.host_len)) {
        if (errlen) snprintf(err, errlen, "route final destination host contains NUL bytes");
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->kind = fixed.kind;
    out->port = fixed.port;
    if (fixed.host_len) {
        memcpy(out->host, p, fixed.host_len);
        out->host[fixed.host_len] = '\0';
    }
    p += fixed.host_len;
    remaining -= fixed.host_len;
    if (remaining != 0) {
        if (errlen) snprintf(err, errlen, "route payload has trailing bytes");
        return false;
    }
    return true;
}

static bool dist_route_validate_blob(
        const void *route_blob,
        uint32_t route_bytes,
        uint32_t route_count,
        uint32_t n_layers,
        char *err,
        size_t errlen) {
    if (route_count == 0) {
        if (route_bytes == 0) return true;
        if (errlen) snprintf(err, errlen, "route payload has entries without a route count");
        return false;
    }
    if (!route_blob) {
        if (errlen) snprintf(err, errlen, "route payload is missing");
        return false;
    }

    const uint8_t *p = route_blob;
    uint32_t remaining = route_bytes;
    uint32_t prev_end = UINT32_MAX;
    for (uint32_t i = 0; i < route_count; i++) {
        if (remaining < sizeof(ds4_dist_route_fixed)) {
            if (errlen) snprintf(err, errlen, "truncated route entry");
            return false;
        }
        ds4_dist_route_fixed fixed;
        memcpy(&fixed, p, sizeof(fixed));
        dist_route_from_wire(&fixed);
        p += sizeof(fixed);
        remaining -= (uint32_t)sizeof(fixed);

        if (fixed.host_len == 0 || fixed.host_len >= NI_MAXHOST || fixed.host_len > remaining) {
            if (errlen) snprintf(err, errlen, "invalid route host length");
            return false;
        }
        if (dist_bytes_have_nul(p, fixed.host_len)) {
            if (errlen) snprintf(err, errlen, "route host contains NUL bytes");
            return false;
        }
        if (fixed.port == 0 || fixed.port > 65535u) {
            if (errlen) snprintf(err, errlen, "invalid route port");
            return false;
        }
        if (fixed.layer_start >= n_layers || fixed.layer_end >= n_layers ||
            fixed.layer_end < fixed.layer_start) {
            if (errlen) snprintf(err, errlen, "invalid route layer range");
            return false;
        }
        if ((fixed.flags & ~DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0) {
            if (errlen) snprintf(err, errlen, "invalid route flags");
            return false;
        }
        if ((fixed.flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0 &&
            fixed.layer_end + 1u != n_layers) {
            if (errlen) snprintf(err, errlen, "route logits require final layer");
            return false;
        }
        if (i != 0 && fixed.layer_start != prev_end + 1u) {
            if (errlen) snprintf(err, errlen, "route layer ranges are not contiguous");
            return false;
        }

        p += fixed.host_len;
        remaining -= fixed.host_len;
        prev_end = fixed.layer_end;
    }
    if (remaining < sizeof(ds4_dist_route_return_fixed)) {
        if (errlen) snprintf(err, errlen, "route payload missing final destination");
        return false;
    }
    ds4_dist_route_return_fixed ret;
    memcpy(&ret, p, sizeof(ret));
    dist_route_return_from_wire(&ret);
    p += sizeof(ret);
    remaining -= (uint32_t)sizeof(ret);
    if (ret.host_len >= NI_MAXHOST || ret.host_len > remaining) {
        if (errlen) snprintf(err, errlen, "invalid route final destination host length");
        return false;
    }
    if (dist_bytes_have_nul(p, ret.host_len)) {
        if (errlen) snprintf(err, errlen, "route final destination host contains NUL bytes");
        return false;
    }
    if (ret.kind != DS4_DIST_ROUTE_RETURN_UPSTREAM) {
        if (errlen) snprintf(err, errlen, "unsupported route final destination");
        return false;
    }
    if (ret.host_len != 0 || ret.port != 0) {
        if (errlen) snprintf(err, errlen, "invalid upstream route final destination");
        return false;
    }
    p += ret.host_len;
    remaining -= ret.host_len;
    if (remaining != 0) {
        if (errlen) snprintf(err, errlen, "route payload has trailing bytes");
        return false;
    }
    return true;
}

static int dist_send_work_frame(
        int fd,
        ds4_dist_bulk *bulk,
        const ds4_dist_work_fixed *work,
        const int *tokens,
        const float *input_hc,
        const void *route_blob,
        ds4_dist_images images) {
    if (!work || !tokens || work->n_tokens == 0) return -1;
    const uint64_t token_bytes = (uint64_t)work->n_tokens * sizeof(uint32_t);
    const bool sampled = (work->flags & DS4_DIST_WORK_F_SAMPLED) != 0;
    if (token_bytes > UINT32_MAX || (work->token_bytes & 3u) != 0 ||
        (sampled ? work->token_bytes < token_bytes + 6u * sizeof(uint32_t) ||
                   work->token_bytes > token_bytes + DS4_SPEC_DRAWS_WORDS_MAX * sizeof(uint32_t)
                 : work->token_bytes != (uint32_t)token_bytes)) return -1;
    if (work->input_hc_bytes != 0 && !input_hc) return -1;
    if (work->route_bytes != 0 && !route_blob) return -1;
    const uint64_t image_bytes = dist_images_wire_bytes(images.count);
    if ((images.count && !images.span) || image_bytes > UINT32_MAX) return -1;
    uint64_t input_hc_values = 0;
    if (work->input_hc_bytes != 0 &&
        !dist_activation_values_from_wire_bytes(work->input_hc_bits,
                                                work->input_hc_bytes,
                                                &input_hc_values))
        return -1;
    const uint32_t min_bulk = dist_bulk_min_bytes();
    const bool by_link = bulk &&
        (dist_pipe_rdma_opt_on() ? work->n_tokens >= 1u : work->n_tokens > 1u) &&
        work->input_hc_bytes >= min_bulk;
    const uint64_t frame_bytes = sizeof(ds4_dist_work_fixed) +
                                 (uint64_t)work->token_bytes +
                                 (by_link ? 0u : work->input_hc_bytes) +
                                 work->route_bytes +
                                 image_bytes;
    if (frame_bytes > UINT32_MAX) return -1;

    ds4_dist_work_fixed wire = *work;
    if (by_link) wire.flags |= DS4_DIST_WORK_F_HIDDEN_BULK;
    wire.flags = images.count ? wire.flags | DS4_DIST_WORK_F_IMAGES : wire.flags & ~DS4_DIST_WORK_F_IMAGES;
    dist_work_to_wire(&wire);
    if (by_link) pthread_mutex_lock(&bulk->mu);
    int rc = dist_write_frame_header(fd, DS4_DIST_MSG_WORK, (uint32_t)frame_bytes) != 0 ||
             dist_write_full(fd, &wire, sizeof(wire)) != 0 ? -1 : 0;
    for (uint32_t i = 0; rc == 0 && i < work->token_bytes / sizeof(uint32_t); i++) {
        uint32_t t = htonl((uint32_t)tokens[i]);
        if (dist_write_full(fd, &t, sizeof(t)) != 0) rc = -1;
    }
    if (rc == 0 && !by_link && work->input_hc_bytes &&
        dist_write_activation_payload(fd,
                                      input_hc,
                                      input_hc_values,
                                      work->input_hc_bits) != 0)
        rc = -1;
    if (rc == 0 && work->route_bytes && dist_write_full(fd, route_blob, work->route_bytes) != 0) rc = -1;
    if (rc == 0 && images.count && dist_write_images(fd, images) != 0) rc = -1;
    if (rc == 0 && by_link)
        rc = dist_bulk_send_hidden(bulk, input_hc, input_hc_values, work->input_hc_bits, work->input_hc_bytes);
    if (by_link) pthread_mutex_unlock(&bulk->mu);
    return rc;
}

static int dist_worker_upstream_send_work_result(
        ds4_dist_worker_upstream *upstream,
        uint64_t request_id,
        uint64_t result_hash,
        uint32_t status,
        uint32_t result_kind,
        uint32_t payload_bits,
        const ds4_dist_telemetry_fixed *telemetry,
        uint32_t telemetry_count,
        const void *payload,
        uint32_t payload_bytes) {
    pthread_mutex_lock(&upstream->write_mu);
    int rc = dist_send_work_result(upstream->fd,
                                   request_id,
                                   result_hash,
                                   status,
                                   result_kind,
                                   payload_bits,
                                   telemetry,
                                   telemetry_count,
                                   payload,
                                   payload_bytes);
    pthread_mutex_unlock(&upstream->write_mu);
    return rc;
}

static int dist_worker_upstream_send_work_error(
        ds4_dist_worker_upstream *upstream,
        uint64_t request_id,
        const char *msg) {
    pthread_mutex_lock(&upstream->write_mu);
    int rc = dist_send_work_error(upstream->fd, request_id, msg);
    pthread_mutex_unlock(&upstream->write_mu);
    return rc;
}

static void dist_worker_upstream_init(
        ds4_dist_worker_upstream *upstream,
        ds4_dist_worker_state *state,
        int fd) {
    memset(upstream, 0, sizeof(*upstream));
    upstream->state = state;
    upstream->fd = fd;
    pthread_mutex_init(&upstream->write_mu, NULL);
    pthread_mutex_init(&upstream->forward_mu, NULL);
}

static bool dist_worker_forwarder_enqueue_request(
        ds4_dist_worker_forwarder *forwarder,
        uint64_t request_id,
        const ds4_dist_telemetry_fixed *telemetry,
        double downstream_t0,
        ds4_dist_pending_verify *verify,
        bool front) {
    ds4_dist_pending_verify moved = {0};
    if (verify) {
        moved = *verify;
        verify->tokens = NULL;
        verify->captures = NULL;
    }
    pthread_mutex_lock(&forwarder->queue_mu);
    while (!front && !forwarder->closing &&
           forwarder->pending_depth != 0 &&
           forwarder->pending_count >= forwarder->pending_depth) {
        pthread_cond_wait(&forwarder->queue_not_full, &forwarder->queue_mu);
    }
    if (forwarder->closing) {
        pthread_mutex_unlock(&forwarder->queue_mu);
        dist_pending_verify_free(&moved);
        return false;
    }
    ds4_dist_pending_request *node = calloc(1, sizeof(*node));
    if (!node) {
        pthread_mutex_unlock(&forwarder->queue_mu);
        dist_pending_verify_free(&moved);
        return false;
    }
    node->request_id = request_id;
    node->downstream_t0 = downstream_t0;
    if (telemetry) node->telemetry = *telemetry;
    node->verify = moved;
    if (front) {
        node->next = forwarder->pending_head;
        forwarder->pending_head = node;
        if (!forwarder->pending_tail) forwarder->pending_tail = node;
    } else {
        if (forwarder->pending_tail) forwarder->pending_tail->next = node;
        else forwarder->pending_head = node;
        forwarder->pending_tail = node;
    }
    forwarder->pending_count++;
    pthread_mutex_unlock(&forwarder->queue_mu);
    return true;
}

static bool dist_worker_forwarder_pop_request(
        ds4_dist_worker_forwarder *forwarder,
        uint64_t *request_id,
        ds4_dist_telemetry_fixed *telemetry,
        double *downstream_t0,
        ds4_dist_pending_verify *verify) {
    pthread_mutex_lock(&forwarder->queue_mu);
    ds4_dist_pending_request *node = forwarder->pending_head;
    if (!node) {
        pthread_mutex_unlock(&forwarder->queue_mu);
        return false;
    }
    forwarder->pending_head = node->next;
    if (!forwarder->pending_head) forwarder->pending_tail = NULL;
    if (forwarder->pending_count != 0) forwarder->pending_count--;
    pthread_cond_signal(&forwarder->queue_not_full);
    pthread_mutex_unlock(&forwarder->queue_mu);

    if (request_id) *request_id = node->request_id;
    if (telemetry) *telemetry = node->telemetry;
    if (downstream_t0) *downstream_t0 = node->downstream_t0;
    if (verify) *verify = node->verify;
    else dist_pending_verify_free(&node->verify);
    free(node);
    return true;
}

static bool dist_worker_forwarder_remove_request(
        ds4_dist_worker_forwarder *forwarder,
        uint64_t request_id) {
    pthread_mutex_lock(&forwarder->queue_mu);
    ds4_dist_pending_request **link = &forwarder->pending_head;
    ds4_dist_pending_request *prev = NULL;
    while (*link) {
        ds4_dist_pending_request *node = *link;
        if (node->request_id == request_id) {
            *link = node->next;
            if (forwarder->pending_tail == node) forwarder->pending_tail = prev;
            if (forwarder->pending_count != 0) forwarder->pending_count--;
            pthread_cond_signal(&forwarder->queue_not_full);
            pthread_mutex_unlock(&forwarder->queue_mu);
            dist_pending_verify_free(&node->verify);
            free(node);
            return true;
        }
        prev = node;
        link = &node->next;
    }
    pthread_mutex_unlock(&forwarder->queue_mu);
    return false;
}

static void dist_worker_forwarder_note_send_done(
        ds4_dist_worker_forwarder *forwarder,
        uint64_t request_id,
        uint32_t forward_send_usec,
        double downstream_t0) {
    pthread_mutex_lock(&forwarder->queue_mu);
    for (ds4_dist_pending_request *node = forwarder->pending_head; node; node = node->next) {
        if (node->request_id == request_id) {
            node->telemetry.forward_send_usec = forward_send_usec;
            node->downstream_t0 = downstream_t0;
            break;
        }
    }
    pthread_mutex_unlock(&forwarder->queue_mu);
}

static void dist_worker_forwarder_clear_requests(ds4_dist_worker_forwarder *forwarder) {
    pthread_mutex_lock(&forwarder->queue_mu);
    ds4_dist_pending_request *it = forwarder->pending_head;
    forwarder->pending_head = NULL;
    forwarder->pending_tail = NULL;
    forwarder->pending_count = 0;
    pthread_cond_broadcast(&forwarder->queue_not_full);
    pthread_mutex_unlock(&forwarder->queue_mu);

    while (it) {
        ds4_dist_pending_request *next = it->next;
        dist_pending_verify_free(&it->verify);
        free(it);
        it = next;
    }
}

static void dist_worker_forwarder_close_queue(ds4_dist_worker_forwarder *forwarder) {
    pthread_mutex_lock(&forwarder->queue_mu);
    forwarder->closing = true;
    pthread_cond_broadcast(&forwarder->queue_not_full);
    pthread_mutex_unlock(&forwarder->queue_mu);
}

static bool dist_relay_merge_captures(uint8_t **held, uint32_t telemetry_bytes, uint32_t *payload_bytes,
                                      uint64_t main_bytes, const ds4_dist_pending_verify *v, uint32_t rows,
                                      char *err, size_t errlen) {
    const uint64_t local = (uint64_t)v->capture_values * sizeof(float);
    if (rows < 1u || rows > v->n_tokens || *payload_bytes < main_bytes ||
        (*payload_bytes - main_bytes) % ((uint64_t)rows * sizeof(float)) != 0) {
        if (errlen) snprintf(err, errlen, "the next stage's DFlash captures do not fill %u rows", rows);
        return false;
    }
    const uint64_t down = (*payload_bytes - main_bytes) / rows;
    const uint64_t merged = main_bytes + (uint64_t)rows * (local + down);
    uint8_t *out = telemetry_bytes + merged <= UINT32_MAX ? malloc((size_t)(telemetry_bytes + merged)) : NULL;
    if (!out) {
        if (errlen) snprintf(err, errlen, "no room for %u rows of this stage's DFlash captures", rows);
        return false;
    }
    const uint8_t *src = *held + telemetry_bytes + main_bytes;
    uint8_t *dst = out + telemetry_bytes + main_bytes;
    memcpy(out, *held, (size_t)(telemetry_bytes + main_bytes));
    for (uint32_t r = 0; r < rows; r++) {
        memcpy(dst, (const uint8_t *)v->captures + (uint64_t)r * local, (size_t)local);
        memcpy(dst + local, src + (uint64_t)r * down, (size_t)down);
        dst += local + down;
    }
    free(*held);
    *held = out;
    *payload_bytes = (uint32_t)merged;
    return true;
}

static int dist_worker_relay_commit(ds4_dist_worker_state *state, const ds4_dist_pending_verify *verify,
                                    uint64_t request_id, uint32_t keep, char *err, size_t errlen);

static void *dist_worker_forwarder_relay_main(void *arg) {
    ds4_dist_worker_forwarder *forwarder = arg;
    ds4_dist_worker_upstream *upstream = forwarder->upstream;
    int fd = forwarder->fd;
    uint8_t *buf = malloc(1024 * 1024);
    if (!buf) {
        shutdown(upstream->fd, SHUT_RDWR);
        return NULL;
    }
    DIST_DEBUG("relay start downstream=%s:%u fd=%d upstream_fd=%d",
               forwarder->host,
               forwarder->port,
               fd,
               upstream->fd);

    for (;;) {
        uint32_t type = 0, bytes = 0;
        char err[256];
        int rc = dist_read_frame_header(fd, &type, &bytes, err, sizeof(err));
        if (rc <= 0) {
            uint64_t pending_request = 0;
            if (dist_worker_forwarder_pop_request(forwarder, &pending_request, NULL, NULL, NULL)) {
                dist_worker_upstream_send_work_error(upstream,
                                                     pending_request,
                                                     "next worker closed connection");
            }
            DIST_DEBUG("relay read header end downstream=%s:%u rc=%d err=%s",
                       forwarder->host,
                       forwarder->port,
                       rc,
                       err);
            break;
        }
        DIST_DEBUG("relay got frame downstream=%s:%u type=%u bytes=%u",
                   forwarder->host,
                   forwarder->port,
                   type,
                   bytes);
        uint64_t expected_request = 0;
        if (type != DS4_DIST_MSG_RESULT || bytes < sizeof(ds4_dist_result_fixed)) {
            dist_discard_bytes(fd, bytes);
            if (dist_worker_forwarder_pop_request(forwarder, &expected_request, NULL, NULL, NULL)) {
                dist_worker_upstream_send_work_error(upstream,
                                                     expected_request,
                                                     "next worker did not return valid RESULT");
            }
            DIST_DEBUG("relay invalid frame downstream=%s:%u", forwarder->host, forwarder->port);
            break;
        }

        ds4_dist_result_fixed wire_result;
        rc = dist_read_full(fd, &wire_result, sizeof(wire_result));
        if (rc <= 0) {
            if (dist_worker_forwarder_pop_request(forwarder, &expected_request, NULL, NULL, NULL)) {
                dist_worker_upstream_send_work_error(upstream,
                                                     expected_request,
                                                     "next worker closed while returning RESULT");
            }
            DIST_DEBUG("relay read result fixed failed downstream=%s:%u rc=%d",
                       forwarder->host,
                       forwarder->port,
                       rc);
            break;
        }

        ds4_dist_result_fixed result = wire_result;
        dist_result_from_wire(&result);
        const uint64_t got_request = dist_u64_from_halves(result.request_hi, result.request_lo);
        const uint32_t body_bytes = bytes - (uint32_t)sizeof(wire_result);
        if (result.telemetry_bytes % (uint32_t)sizeof(ds4_dist_telemetry_fixed) != 0 ||
            result.telemetry_count != result.telemetry_bytes / (uint32_t)sizeof(ds4_dist_telemetry_fixed) ||
            result.telemetry_bytes > body_bytes ||
            result.payload_bytes != body_bytes - result.telemetry_bytes) {
            dist_discard_bytes(fd, body_bytes);
            if (dist_worker_forwarder_pop_request(forwarder, &expected_request, NULL, NULL, NULL)) {
                dist_worker_upstream_send_work_error(upstream,
                                                     expected_request,
                                                     "next worker RESULT metadata mismatch");
            }
            DIST_DEBUG("relay result metadata mismatch downstream=%s:%u telemetry=%u payload=%u frame=%u",
                       forwarder->host,
                       forwarder->port,
                       result.telemetry_bytes,
                       result.payload_bytes,
                       body_bytes);
            break;
        }
        ds4_dist_telemetry_fixed local_telemetry;
        double downstream_t0 = 0.0;
        ds4_dist_pending_verify verify = {0};
        if (!dist_worker_forwarder_pop_request(forwarder, &expected_request, &local_telemetry, &downstream_t0,
                                               &verify)) {
            dist_discard_bytes(fd, body_bytes);
            DIST_DEBUG("relay got unexpected result request=%llu with no pending request",
                       (unsigned long long)got_request);
            break;
        }
        if (got_request != expected_request) {
            dist_pending_verify_free(&verify);
            dist_discard_bytes(fd, body_bytes);
            dist_worker_upstream_send_work_error(upstream,
                                                 expected_request,
                                                 "next worker RESULT metadata mismatch");
            DIST_DEBUG("relay request mismatch expected=%llu got=%llu",
                       (unsigned long long)expected_request,
                       (unsigned long long)got_request);
            break;
        }
        local_telemetry.downstream_wait_usec = dist_usec_since(downstream_t0, dist_now_sec());
        const uint64_t out_telemetry_bytes64 =
            (uint64_t)result.telemetry_bytes + sizeof(ds4_dist_telemetry_fixed);
        const uint32_t out_telemetry_count = result.telemetry_count + 1u;
        if (out_telemetry_bytes64 > UINT32_MAX || out_telemetry_count == 0) {
            dist_pending_verify_free(&verify);
            dist_discard_bytes(fd, body_bytes);
            dist_worker_upstream_send_work_error(upstream,
                                                 expected_request,
                                                 "distributed telemetry chain is too large");
            break;
        }
        const uint32_t out_telemetry_bytes = (uint32_t)out_telemetry_bytes64;
        uint64_t out_frame_bytes64 = sizeof(ds4_dist_result_fixed) +
                                           out_telemetry_bytes64 +
                                           (uint64_t)result.payload_bytes;
        if (out_frame_bytes64 > UINT32_MAX) {
            dist_pending_verify_free(&verify);
            dist_discard_bytes(fd, body_bytes);
            dist_worker_upstream_send_work_error(upstream,
                                                 expected_request,
                                                 "distributed RESULT frame is too large");
            break;
        }
        const uint32_t in_telemetry_bytes = result.telemetry_bytes;
        uint8_t *held = NULL;
        const bool verdict = result.status == 0 && result.result_kind == DS4_DIST_RESULT_VERDICT;
        const bool merge = verify.captures && result.status == 0 &&
                           (verdict || result.result_kind == DS4_DIST_RESULT_LOGITS);
        if ((verify.set && verdict) || merge) {
            uint32_t keep_wire = 0;
            const uint64_t vocab_bytes = (uint64_t)ds4_engine_vocab_size(upstream->state->engine) * sizeof(float);
            const uint64_t verdict_bytes = sizeof(uint32_t) + vocab_bytes;
            held = malloc(body_bytes ? body_bytes : 1u);
            bool ok = held && result.payload_bytes >= sizeof(keep_wire) && dist_read_full(fd, held, body_bytes) > 0;
            if (ok && verdict) memcpy(&keep_wire, held + in_telemetry_bytes, sizeof(keep_wire));
            const uint32_t rows = verdict ? dist_verdict_keep(ntohl(keep_wire)) : verify.n_tokens;
            err[0] = '\0';
            if (ok && verify.set && verdict)
                ok = dist_worker_relay_commit(upstream->state, &verify, expected_request, rows, err, sizeof(err)) == 0;
            if (ok && verify.set && verdict && verify.draft && result.payload_bytes == verdict_bytes)
                ok = dist_worker_forwarder_enqueue_request(forwarder, expected_request, &local_telemetry,
                                                           dist_now_sec(), NULL, true);
            if (ok && merge)
                ok = dist_relay_merge_captures(&held, in_telemetry_bytes, &result.payload_bytes,
                                               verdict ? verdict_bytes : vocab_bytes, &verify, rows,
                                               err, sizeof(err));
            out_frame_bytes64 = sizeof(ds4_dist_result_fixed) + out_telemetry_bytes64 + (uint64_t)result.payload_bytes;
            if (ok && out_frame_bytes64 > UINT32_MAX) {
                snprintf(err, sizeof(err), "distributed RESULT frame is too large");
                ok = false;
            }
            if (!ok) {
                free(held);
                dist_pending_verify_free(&verify);
                dist_worker_upstream_send_work_error(upstream, expected_request,
                    err[0] ? err : "this stage could not keep the verdict's rows");
                DIST_DEBUG("relay verify commit failed request=%llu err=%s",
                           (unsigned long long)expected_request, err);
                break;
            }
        }
        dist_pending_verify_free(&verify);
        DIST_DEBUG("relay result request=%llu status=%u kind=%u telemetry=%u payload=%u",
                   (unsigned long long)got_request,
                   result.status,
                   result.result_kind,
                   out_telemetry_count,
                   result.payload_bytes);

        pthread_mutex_lock(&upstream->write_mu);
        result.telemetry_count = out_telemetry_count;
        result.telemetry_bytes = out_telemetry_bytes;
        ds4_dist_result_fixed out_wire_result = result;
        dist_result_to_wire(&out_wire_result);
        int write_rc = dist_write_frame_header(upstream->fd,
                                               DS4_DIST_MSG_RESULT,
                                               (uint32_t)out_frame_bytes64);
        if (write_rc == 0) write_rc = dist_write_full(upstream->fd, &out_wire_result, sizeof(out_wire_result));

        uint32_t remaining = result.telemetry_bytes - (uint32_t)sizeof(ds4_dist_telemetry_fixed);
        if (held && write_rc == 0) {
            write_rc = dist_write_full(upstream->fd, held, remaining) != 0 ? -1 : 0;
            remaining = 0;
        }
        while (write_rc == 0 && remaining > 0) {
            uint32_t n = remaining < 1024u * 1024u ? remaining : 1024u * 1024u;
            rc = dist_read_full(fd, buf, n);
            if (rc <= 0) {
                write_rc = -1;
                break;
            }
            if (dist_write_full(upstream->fd, buf, n) != 0) {
                write_rc = -1;
                break;
            }
            remaining -= n;
        }
        if (write_rc == 0) {
            ds4_dist_telemetry_fixed local_wire = local_telemetry;
            dist_telemetry_to_wire(&local_wire);
            if (dist_write_full(upstream->fd, &local_wire, sizeof(local_wire)) != 0) {
                write_rc = -1;
            }
        }

        remaining = result.payload_bytes;
        if (held && write_rc == 0) {
            write_rc = dist_write_full(upstream->fd, held + in_telemetry_bytes, remaining) != 0 ? -1 : 0;
            remaining = 0;
        }
        free(held);
        while (write_rc == 0 && remaining > 0) {
            uint32_t n = remaining < 1024u * 1024u ? remaining : 1024u * 1024u;
            rc = dist_read_full(fd, buf, n);
            if (rc <= 0) {
                write_rc = -1;
                break;
            }
            if (dist_write_full(upstream->fd, buf, n) != 0) {
                write_rc = -1;
                break;
            }
            remaining -= n;
        }
        pthread_mutex_unlock(&upstream->write_mu);

        DIST_DEBUG("relay wrote result request=%llu write_rc=%d remaining=%u",
                   (unsigned long long)got_request,
                   write_rc,
                   remaining);
        if (write_rc != 0) break;
        if (remaining != 0) break;
    }

    DIST_DEBUG("relay closing upstream_fd=%d", upstream->fd);
    dist_worker_forwarder_close_queue(forwarder);
    shutdown(upstream->fd, SHUT_RDWR);
    free(buf);
    return NULL;
}

static ds4_dist_worker_forwarder *dist_worker_get_forwarder(
        ds4_dist_worker_upstream *upstream,
        const char *host,
        uint32_t port,
        uint32_t next_start,
        uint32_t next_end,
        char *err,
        size_t errlen) {
    pthread_mutex_lock(&upstream->forward_mu);
    for (ds4_dist_worker_forwarder *it = upstream->forwarders; it; it = it->next) {
        if (it->port == port && !strcmp(it->host, host)) {
            pthread_mutex_unlock(&upstream->forward_mu);
            return it;
        }
    }

    int fd = dist_connect_hop_hosts(host, (int)port, err, errlen);
    if (fd < 0) {
        pthread_mutex_unlock(&upstream->forward_mu);
        return NULL;
    }
    char connected_host[NI_MAXHOST], connected_port[NI_MAXSERV];
    dist_peer_name(fd, connected_host, sizeof(connected_host), connected_port, sizeof(connected_port));

    ds4_dist_bulk *bulk = NULL;
    const ds4_dist_worker_state *state = upstream->state;
    if (dist_bulk_dial(fd, state->transport, state->rdma_device, state->rdma_gid_index,
                       state->rdma_gid_index_set, state->layer_start, state->layer_end,
                       next_start, next_end, &bulk, err, errlen) != 0) {
        close(fd);
        pthread_mutex_unlock(&upstream->forward_mu);
        return NULL;
    }

    ds4_dist_worker_forwarder *forwarder = calloc(1, sizeof(*forwarder));
    if (!forwarder) {
        dist_bulk_unref(bulk);
        close(fd);
        pthread_mutex_unlock(&upstream->forward_mu);
        if (errlen) snprintf(err, errlen, "out of memory creating worker-to-worker forwarder");
        return NULL;
    }
    forwarder->bulk = bulk;
    forwarder->upstream = upstream;
    snprintf(forwarder->host, sizeof(forwarder->host), "%s", host);
    forwarder->port = port;
    forwarder->fd = fd;
    forwarder->pending_depth = dist_worker_forward_window();
    pthread_mutex_init(&forwarder->send_mu, NULL);
    pthread_mutex_init(&forwarder->queue_mu, NULL);
    pthread_cond_init(&forwarder->queue_not_full, NULL);
    if (pthread_create(&forwarder->tid, NULL, dist_worker_forwarder_relay_main, forwarder) != 0) {
        pthread_cond_destroy(&forwarder->queue_not_full);
        pthread_mutex_destroy(&forwarder->queue_mu);
        pthread_mutex_destroy(&forwarder->send_mu);
        close(fd);
        dist_bulk_unref(bulk);
        free(forwarder);
        pthread_mutex_unlock(&upstream->forward_mu);
        if (errlen) snprintf(err, errlen, "failed to start worker-to-worker relay thread");
        return NULL;
    }
    forwarder->thread_started = true;
    forwarder->next = upstream->forwarders;
    upstream->forwarders = forwarder;
    pthread_mutex_unlock(&upstream->forward_mu);

    fprintf(stderr,
            "ds4: distributed worker: opened pipelined worker-to-worker connection to %s:%u (window %u)\n",
            connected_host[0] ? connected_host : host,
            port,
            forwarder->pending_depth);
    return forwarder;
}

static void dist_worker_upstream_destroy(ds4_dist_worker_upstream *upstream) {
    pthread_mutex_lock(&upstream->forward_mu);
    ds4_dist_worker_forwarder *forwarders = upstream->forwarders;
    upstream->forwarders = NULL;
    pthread_mutex_unlock(&upstream->forward_mu);

    for (ds4_dist_worker_forwarder *it = forwarders; it; it = it->next) {
        dist_worker_forwarder_close_queue(it);
        if (it->fd >= 0) shutdown(it->fd, SHUT_RDWR);
    }
    while (forwarders) {
        ds4_dist_worker_forwarder *next = forwarders->next;
        if (forwarders->thread_started) pthread_join(forwarders->tid, NULL);
        if (forwarders->fd >= 0) close(forwarders->fd);
        dist_bulk_unref(forwarders->bulk);
        dist_worker_forwarder_clear_requests(forwarders);
        pthread_cond_destroy(&forwarders->queue_not_full);
        pthread_mutex_destroy(&forwarders->queue_mu);
        pthread_mutex_destroy(&forwarders->send_mu);
        free(forwarders);
        forwarders = next;
    }

    dist_bulk_unref(upstream->bulk);
    upstream->bulk = NULL;
    pthread_mutex_destroy(&upstream->forward_mu);
    pthread_mutex_destroy(&upstream->write_mu);
}

static int dist_forward_work_to_next(
        ds4_dist_worker_upstream *upstream,
        const ds4_dist_route_entry *next,
        const ds4_dist_work_fixed *work,
        const int *tokens,
        const float *hidden_hc,
        uint32_t hidden_hc_bytes,
        const ds4_dist_telemetry_fixed *telemetry,
        const void *route_blob,
        ds4_dist_pending_verify *verify,
        ds4_dist_images images) {
    char err[256];
    ds4_dist_worker_forwarder *forwarder =
        dist_worker_get_forwarder(upstream, next->host, next->port, next->layer_start, next->layer_end,
                                  err, sizeof(err));
    const uint64_t request_id = dist_u64_from_halves(work->request_hi, work->request_lo);
    if (!forwarder) {
        if (verify) dist_pending_verify_free(verify);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }

    ds4_dist_work_fixed forwarded = *work;
    forwarded.layer_start = next->layer_start;
    forwarded.layer_end = next->layer_end;
    forwarded.route_index = work->route_index + 1u;
    forwarded.flags |= DS4_DIST_WORK_F_INPUT_HC;
    forwarded.input_hc_bits = dist_activation_bits_or_default(work->input_hc_bits);
    if (!dist_activation_wire_bytes_from_f32_bytes(forwarded.input_hc_bits,
                                                   hidden_hc_bytes,
                                                   &forwarded.input_hc_bytes)) {
        if (verify) dist_pending_verify_free(verify);
        return dist_worker_upstream_send_work_error(upstream,
                                                    request_id,
                                                    "invalid forwarded hidden-state size");
    }
    if ((next->flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0) {
        forwarded.flags |= DS4_DIST_WORK_F_OUTPUT_LOGITS;
    } else {
        forwarded.flags &= ~DS4_DIST_WORK_F_OUTPUT_LOGITS;
    }

    pthread_mutex_lock(&forwarder->send_mu);
    const double send_t0 = dist_now_sec();
    if (!dist_worker_forwarder_enqueue_request(forwarder, request_id, telemetry, send_t0, verify, false)) {
        pthread_mutex_unlock(&forwarder->send_mu);
        return dist_worker_upstream_send_work_error(upstream,
                                                    request_id,
                                                    "out of memory tracking forwarded request");
    }
    DIST_DEBUG("forward send request=%llu to %s:%u route_index=%u tokens=%u pos=%u bytes=%u",
               (unsigned long long)request_id,
               next->host,
               next->port,
               forwarded.route_index,
               forwarded.n_tokens,
               forwarded.pos0,
               forwarded.input_hc_bytes);
    int rc = dist_send_work_frame(forwarder->fd, forwarder->bulk, &forwarded, tokens, hidden_hc, route_blob,
                                  images);
    const double send_t1 = dist_now_sec();
    if (rc == 0 && forwarded.n_tokens > 1u)
        fprintf(stderr,
                "ds4: distributed worker: handed %u tokens from layers %u:%u to layers %u:%u: %.2f MiB in %.1f ms "
                "(%.2f MiB/s), %s\n",
                forwarded.n_tokens, upstream->state->layer_start, upstream->state->layer_end,
                next->layer_start, next->layer_end,
                (double)forwarded.input_hc_bytes / (1024.0 * 1024.0), (send_t1 - send_t0) * 1e3,
                send_t1 > send_t0 ? (double)forwarded.input_hc_bytes / (1024.0 * 1024.0) / (send_t1 - send_t0) : 0.0,
                forwarder->bulk &&
                    (dist_pipe_rdma_opt_on() ? forwarded.n_tokens >= 1u : forwarded.n_tokens > 1u) &&
                    forwarded.input_hc_bytes >= dist_bulk_min_bytes() ? "rdma" : "tcp");
    dist_worker_forwarder_note_send_done(forwarder,
                                         request_id,
                                         dist_usec_since(send_t0, send_t1),
                                         send_t1);
    pthread_mutex_unlock(&forwarder->send_mu);
    if (rc != 0) {
        DIST_DEBUG("forward send failed request=%llu to %s:%u",
                   (unsigned long long)request_id,
                   next->host,
                   next->port);
        dist_worker_forwarder_remove_request(forwarder, request_id);
        shutdown(forwarder->fd, SHUT_RDWR);
        int err_rc = dist_worker_upstream_send_work_error(upstream,
                                                          request_id,
                                                          "failed to forward distributed work");
        shutdown(upstream->fd, SHUT_RDWR);
        return err_rc;
    }
    DIST_DEBUG("forward send ok request=%llu", (unsigned long long)request_id);
    return 1;
}

static ds4_dist_worker_session *dist_worker_get_session_locked(
        ds4_dist_worker_state *state,
        uint64_t session_id,
        char *err,
        size_t errlen) {
    for (ds4_dist_worker_session *it = state->sessions; it; it = it->next) {
        if (it->session_id == session_id) return it;
    }

    if (!ds4_session_room(state->session_count,
                          ds4_session_admit_bytes(state->engine, state->ctx_size, state->session_count,
                                                  state->session_bytes),
                          "stage", err, errlen)) return NULL;
    ds4_dist_worker_session *entry = calloc(1, sizeof(*entry));
    if (!entry) {
        if (errlen) snprintf(err, errlen, "out of memory creating distributed session");
        return NULL;
    }
    const uint64_t before = ds4_gpu_current_allocated_size();
    if (ds4_session_create(&entry->session, state->engine, state->ctx_size) != 0) {
        free(entry);
        if (errlen) snprintf(err, errlen, "failed to create distributed worker session");
        return NULL;
    }
    if (state->session_count < 2u) {
        const uint64_t after = ds4_gpu_current_allocated_size();
        state->session_bytes = after > before ? after - before : 0;
    }
    state->session_count++;
    ds4_session_set_dflash_defer_commit(entry->session, true);
    entry->session_id = session_id;
    entry->next = state->sessions;
    state->sessions = entry;
    return entry;
}

static ds4_dist_worker_session *dist_worker_find_session_locked(
        ds4_dist_worker_state *state,
        uint64_t session_id) {
    for (ds4_dist_worker_session *it = state->sessions; it; it = it->next) {
        if (it->session_id == session_id) return it;
    }
    return NULL;
}

static void dist_worker_diag_verified_locked(const ds4_dist_worker_state *state,
                                             uint64_t session, uint64_t request, uint32_t pos,
                                             uint32_t rows, uint32_t keep, uint64_t hash) {
    if (!state->registered || !ds4_engine_is_muse(state->engine) || !ds4_restore_diag_admit()) return;
    ds4_restore_diag_emit("\"kind\":\"workerVerified\",\"session\":\"%016llx\",\"transfer\":\"%016llx\","
                          "\"registrationTag\":\"%016llx\",\"firstLayer\":%u,\"lastLayer\":%u,\"pos\":%u,"
                          "\"rows\":%u,\"kept\":%u,\"hash\":\"%016llx\"",
                          (unsigned long long)session, (unsigned long long)request,
                          (unsigned long long)ds4_restore_diag_hash(state->registration_nonce, DS4_LINK_NONCE),
                          state->layer_start, state->layer_end, pos, rows, keep, (unsigned long long)hash);
    (void)ds4_restore_diag_seal();
}

static int dist_worker_relay_commit(ds4_dist_worker_state *state, const ds4_dist_pending_verify *verify,
                                    uint64_t request_id, uint32_t keep, char *err, size_t errlen) {
    pthread_mutex_lock(&state->mu);
    ds4_dist_worker_session *session = dist_worker_find_session_locked(state, verify->session_id);
    int rc = 1;
    const bool current = session && session->last_request_id == request_id;
    if (!current) {
        if (errlen) snprintf(err, errlen, "the verify no longer owns the worker's session state");
    } else if (keep < 1u || keep > verify->n_tokens) {
        if (errlen) snprintf(err, errlen, "the verdict kept %u of %u rows", keep, verify->n_tokens);
    } else {
        ds4_gpu_pipeline_keepalive_idle(0);
        rc = ds4_session_dflash_ready(session->session)
            ? ds4_session_dflash_stage_commit(session->session, verify->pos0, verify->tokens, keep,
                                              verify->n_tokens, err, errlen)
            : ds4_session_stage_spec_commit(session->session, verify->pos0, verify->tokens, keep,
                                            verify->n_tokens, err, errlen);
        ds4_gpu_pipeline_keepalive_idle(1);
    }
    if (current) {
        session->token_hash = dist_token_hash_update_span(verify->prefix_hash, verify->tokens, keep);
        session->token_hash_valid = rc == 0;
        if (rc == 0 && keep > 1u && ds4_restore_diag_enabled())
            dist_worker_diag_verified_locked(state, verify->session_id, request_id,
                                             verify->pos0, verify->n_tokens, keep, session->token_hash);
    }
    pthread_mutex_unlock(&state->mu);
    return rc;
}

static void dist_worker_clear_kept_after(ds4_dist_worker_session *session, uint32_t tokens) {
    for (size_t i = 0; i < sizeof(session->kept) / sizeof(session->kept[0]); i++) {
        if (session->kept[i].fp && session->kept[i].tokens > tokens) {
            fclose(session->kept[i].fp);
            session->kept[i].fp = NULL;
        }
    }
}

static bool dist_worker_accept_request(ds4_dist_worker_session *session, uint64_t request) {
    if (request <= session->last_request_id) return false;
    session->last_request_id = request;
    return true;
}

static void dist_worker_replace_timeline(ds4_dist_worker_session *session) {
    dist_worker_clear_kept_after(session, 0);
    session->token_hash_valid = false;
}

static void dist_worker_publish_kept(ds4_dist_worker_session *session, FILE *fp, uint64_t bytes,
                                    uint32_t tokens, uint64_t hash) {
    if (session->kept[1].fp) fclose(session->kept[1].fp);
    session->kept[1] = session->kept[0];
    session->kept[0].fp = fp;
    session->kept[0].bytes = bytes;
    session->kept[0].tokens = tokens;
    session->kept[0].hash = hash;
}

static FILE *dist_worker_take_kept(ds4_dist_worker_session *session, uint32_t tokens,
                                   uint64_t hash, uint64_t *bytes) {
    for (size_t i = 0; i < sizeof(session->kept) / sizeof(session->kept[0]); i++) {
        if (session->kept[i].fp && session->kept[i].tokens == tokens && session->kept[i].hash == hash) {
            FILE *fp = session->kept[i].fp;
            *bytes = session->kept[i].bytes;
            session->kept[i].fp = NULL;
            return fp;
        }
    }
    return NULL;
}

#ifdef DS4_TEST_HOOKS
int ds4_dist_test_retained_shard(bool reset, bool restore, bool publish_b) {
    ds4_dist_worker_session session = {0};
    FILE *fp = tmpfile();
    if (!fp) return -1;
    if (fputc('A', fp) == EOF || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    dist_worker_accept_request(&session, 1);
    dist_worker_publish_kept(&session, fp, 1, 6144, 42);
    if (reset || restore) {
        dist_worker_accept_request(&session, 3);
        dist_worker_replace_timeline(&session);
        if (dist_worker_accept_request(&session, 2)) {
            dist_worker_clear_kept_after(&session, 0);
            return -1;
        }
    }
    if (publish_b) {
        fp = tmpfile();
        if (!fp || fputc('B', fp) == EOF || fseek(fp, 0, SEEK_SET) != 0) {
            if (fp) fclose(fp);
            dist_worker_clear_kept_after(&session, 0);
            return -1;
        }
        dist_worker_publish_kept(&session, fp, 1, 6144, 42);
    }
    uint64_t bytes = 0;
    fp = dist_worker_take_kept(&session, 6144, 42, &bytes);
    const int marker = fp ? fgetc(fp) : 0;
    if (fp) fclose(fp);
    dist_worker_clear_kept_after(&session, 0);
    return marker;
}
#endif

static void dist_worker_keep_shard_locked(ds4_dist_worker_state *state,
                                          ds4_dist_worker_session *session, uint32_t token_count) {
    char err[256] = {0};
    FILE *tmp = NULL;
    uint64_t bytes = 0;
    const double t0 = dist_now_sec();
    const ds4_tokens *timeline = ds4_session_tokens(session->session);
    if (!timeline || timeline->len < 0 || (uint32_t)timeline->len != token_count) {
        snprintf(err, sizeof(err), "the session is not at the frontier");
    } else if ((tmp = dist_tmpfile_or_err("kept worker KV shard", err, sizeof(err))) != NULL) {
        ds4_gpu_pipeline_keepalive_idle(0);
        const int rc = ds4_session_save_layer_payload(session->session, tmp, state->layer_start,
                                                      state->layer_end, err, sizeof(err));
        ds4_gpu_pipeline_keepalive_idle(1);
        off_t pos = rc == 0 && fflush(tmp) == 0 ? ftello(tmp) : -1;
        if (pos <= 0 || fseeko(tmp, 0, SEEK_SET) != 0) {
            if (!err[0]) snprintf(err, sizeof(err), "the shard could not be written");
        } else {
            bytes = (uint64_t)pos;
            dist_worker_publish_kept(session, tmp, bytes, token_count, session->token_hash);
            tmp = NULL;
        }
    }
    if (tmp) fclose(tmp);
    if (err[0]) fprintf(stderr, "ds4: distributed worker kept no shard at %u: %s\n", token_count, err);
    else fprintf(stderr, "ds4: distributed worker kept its shard at %u tokens (%.2f MiB, %.0f ms)\n",
                 token_count, (double)bytes / (1024.0 * 1024.0), (dist_now_sec() - t0) * 1000.0);
}

static uint32_t dist_worker_clear_sessions(ds4_dist_worker_state *state) {
    uint32_t n = 0;
    pthread_mutex_lock(&state->mu);
    ds4_dist_worker_session *it = state->sessions;
    state->sessions = NULL;
    state->session_count = 0;
    state->session_bytes = 0;
    state->registered = false;
    pthread_mutex_unlock(&state->mu);

    while (it) {
        ds4_dist_worker_session *next = it->next;
        dist_worker_clear_kept_after(it, 0);
        ds4_session_free(it->session);
        free(it);
        it = next;
        n++;
    }
    return n;
}

typedef struct {
    const uint8_t *p;
    uint32_t remaining;
} ds4_dist_mem_reader;

static int dist_mem_read(ds4_dist_mem_reader *r, void *dst, uint32_t len) {
    if (!r || len > r->remaining) return -1;
    if (len != 0) memcpy(dst, r->p, len);
    r->p += len;
    r->remaining -= len;
    return 1;
}

static int dist_worker_handle_snapshot_save(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes) {
    ds4_dist_snapshot_req_fixed req;
    uint64_t request_id = 0;
    uint64_t session_id = 0;
    if (bytes != sizeof(req)) {
        dist_discard_bytes(upstream->fd, bytes);
        pthread_mutex_lock(&upstream->write_mu);
        int rc = dist_send_snapshot_error(upstream->fd, 0, 0, state->model_id,
                                          state->layer_start, state->layer_end,
                                          "invalid distributed snapshot save request");
        pthread_mutex_unlock(&upstream->write_mu);
        return rc;
    }
    int rc = dist_read_full(upstream->fd, &req, sizeof(req));
    if (rc <= 0) return rc == 0 ? 0 : -1;
    dist_snapshot_req_from_wire(&req);
    request_id = dist_u64_from_halves(req.request_hi, req.request_lo);
    session_id = dist_u64_from_halves(req.session_hi, req.session_lo);
    const uint64_t token_hash = dist_u64_from_halves(req.token_hash_hi, req.token_hash_lo);

    char err[256] = {0};
    FILE *tmp = NULL;
    uint64_t payload_bytes = 0;

    if (req.model_id != state->model_id ||
        req.layer_start != state->layer_start ||
        req.layer_end != state->layer_end ||
        req.token_count > (uint32_t)state->ctx_size) {
        snprintf(err, sizeof(err), "snapshot save request does not match worker state");
    } else {
        pthread_mutex_lock(&state->mu);
        ds4_dist_worker_session *session = dist_worker_find_session_locked(state, session_id);
        const double catch_up_until = dist_now_sec() + DS4_DIST_SNAPSHOT_CATCH_UP_SEC;
        while (session) {
            tmp = dist_worker_take_kept(session, req.token_count, token_hash, &payload_bytes);
            if (tmp) break;
            const ds4_tokens *timeline = ds4_session_tokens(session->session);
            if (!timeline || timeline->len < 0 ||
                (uint32_t)timeline->len >= req.token_count ||
                dist_now_sec() >= catch_up_until)
                break;
            pthread_mutex_unlock(&state->mu);
            usleep(2000);
            pthread_mutex_lock(&state->mu);
            session = dist_worker_find_session_locked(state, session_id);
        }
        if (!tmp && !session) {
            snprintf(err, sizeof(err), "worker has no distributed session to snapshot");
        } else if (!tmp) {
            const ds4_tokens *timeline = ds4_session_tokens(session->session);
            uint64_t live_hash = 0;
            if (!timeline || timeline->len < 0 || (uint32_t)timeline->len != req.token_count) {
                snprintf(err, sizeof(err), "worker snapshot token count mismatch");
            } else {
                live_hash = dist_token_hash_prefix(timeline->v, (uint32_t)timeline->len);
                if (live_hash != token_hash) {
                    snprintf(err, sizeof(err), "worker snapshot token hash mismatch");
                }
            }
            if (!err[0]) tmp = dist_tmpfile_or_err("worker KV snapshot", err, sizeof(err));
            if (tmp &&
                ds4_session_save_layer_payload(session->session,
                                               tmp,
                                               state->layer_start,
                                               state->layer_end,
                                               err,
                                               sizeof(err)) != 0) {
                if (!err[0]) snprintf(err, sizeof(err), "failed to save worker KV shard");
            }
            if (!err[0] && fflush(tmp) != 0) {
                snprintf(err, sizeof(err), "failed to flush worker KV shard");
            }
            if (!err[0]) {
                off_t pos = ftello(tmp);
                if (pos < 0) snprintf(err, sizeof(err), "failed to measure worker KV shard");
                else payload_bytes = (uint64_t)pos;
            }
            if (!err[0] && fseeko(tmp, 0, SEEK_SET) != 0) {
                snprintf(err, sizeof(err), "failed to rewind worker KV shard");
            }
        }
        pthread_mutex_unlock(&state->mu);
    }

    pthread_mutex_lock(&upstream->write_mu);
    if (err[0]) {
        rc = dist_send_snapshot_error(upstream->fd,
                                      request_id,
                                      session_id,
                                      state->model_id,
                                      state->layer_start,
                                      state->layer_end,
                                      err);
    } else {
        ds4_dist_snapshot_begin_fixed begin;
        memset(&begin, 0, sizeof(begin));
        begin.model_id = state->model_id;
        dist_u64_to_halves(session_id, &begin.session_hi, &begin.session_lo);
        dist_u64_to_halves(request_id, &begin.request_hi, &begin.request_lo);
        dist_u64_to_halves(token_hash, &begin.token_hash_hi, &begin.token_hash_lo);
        begin.layer_start = state->layer_start;
        begin.layer_end = state->layer_end;
        dist_u64_to_halves(payload_bytes, &begin.payload_hi, &begin.payload_lo);
        rc = dist_send_snapshot_begin(upstream->fd, &begin, NULL, NULL);
        if (rc > 0) rc = dist_send_snapshot_file_chunks(upstream->fd, request_id, tmp, payload_bytes);
        if (rc > 0) rc = dist_send_snapshot_done(upstream->fd, request_id, 0, NULL);
    }
    pthread_mutex_unlock(&upstream->write_mu);

    if (tmp) fclose(tmp);
    return rc;
}

static int dist_worker_handle_snapshot_load(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes) {
    ds4_dist_snapshot_begin_fixed begin;
    uint64_t request_id = 0;
    uint64_t session_id = 0;
    char err[256] = {0};
    if (bytes < sizeof(begin)) {
        dist_discard_bytes(upstream->fd, bytes);
        return -1;
    }
    int rc = dist_read_full(upstream->fd, &begin, sizeof(begin));
    if (rc <= 0) return rc == 0 ? 0 : -1;
    dist_snapshot_begin_from_wire(&begin);
    request_id = dist_u64_from_halves(begin.request_hi, begin.request_lo);
    session_id = dist_u64_from_halves(begin.session_hi, begin.session_lo);
    const uint64_t token_hash = dist_u64_from_halves(begin.token_hash_hi,
                                                     begin.token_hash_lo);
    const uint64_t payload_bytes = dist_u64_from_halves(begin.payload_hi,
                                                        begin.payload_lo);
    const uint32_t body_bytes = bytes - (uint32_t)sizeof(begin);
    uint64_t expected_token_bytes = (uint64_t)begin.token_count * sizeof(uint32_t);
    if (expected_token_bytes > UINT32_MAX ||
        begin.token_bytes != (uint32_t)expected_token_bytes ||
        begin.message_bytes != 0 ||
        body_bytes != begin.token_bytes) {
        dist_discard_bytes(upstream->fd, body_bytes);
        snprintf(err, sizeof(err), "invalid distributed snapshot load header");
    }

    if (!err[0] && begin.token_count > (uint32_t)state->ctx_size) {
        dist_discard_bytes(upstream->fd, body_bytes);
        snprintf(err, sizeof(err), "snapshot token count exceeds worker context size");
    }

    int *tokens = NULL;
    if (!err[0]) {
        tokens = malloc((size_t)begin.token_count * sizeof(tokens[0]));
        if (!tokens && begin.token_count != 0) {
            dist_discard_bytes(upstream->fd, begin.token_bytes);
            snprintf(err, sizeof(err), "out of memory reading snapshot tokens");
        }
    }
    for (uint32_t i = 0; !err[0] && i < begin.token_count; i++) {
        uint32_t wire_token = 0;
        rc = dist_read_full(upstream->fd, &wire_token, sizeof(wire_token));
        if (rc <= 0) {
            free(tokens);
            return rc == 0 ? 0 : -1;
        }
        uint32_t token = ntohl(wire_token);
        if (!dist_token_in_vocabulary(state->engine, token)) {
            snprintf(err, sizeof(err), "snapshot token id is outside the model vocabulary");
            tokens[i] = 0;
        } else {
            tokens[i] = (int)token;
        }
    }
    if (!err[0] &&
        dist_token_hash_prefix(tokens, begin.token_count) != token_hash) {
        snprintf(err, sizeof(err), "snapshot load token hash mismatch");
    }
    if (!err[0] &&
        (begin.model_id != state->model_id ||
         begin.layer_start != state->layer_start ||
         begin.layer_end != state->layer_end ||
         begin.token_count > (uint32_t)state->ctx_size)) {
        snprintf(err, sizeof(err), "snapshot load request does not match worker state");
    }

    FILE *tmp = !err[0] ? dist_tmpfile_or_err("worker KV restore", err, sizeof(err)) : NULL;

    uint8_t *buf = NULL;
    if (!err[0]) {
        buf = malloc(DS4_DIST_SNAPSHOT_CHUNK_BYTES);
        if (!buf) snprintf(err, sizeof(err), "out of memory restoring worker KV shard");
    }
    uint64_t received = 0;
    while (!err[0] && received < payload_bytes) {
        uint32_t type = 0, chunk_frame_bytes = 0;
        rc = dist_read_frame_header(upstream->fd, &type, &chunk_frame_bytes, err, sizeof(err));
        if (rc <= 0) {
            free(buf);
            free(tokens);
            if (tmp) fclose(tmp);
            return rc == 0 ? 0 : -1;
        }
        if (type != DS4_DIST_MSG_SNAPSHOT_CHUNK ||
            chunk_frame_bytes < sizeof(ds4_dist_snapshot_chunk_fixed)) {
            dist_discard_bytes(upstream->fd, chunk_frame_bytes);
            snprintf(err, sizeof(err), "expected distributed snapshot chunk");
            break;
        }
        ds4_dist_snapshot_chunk_fixed chunk;
        rc = dist_read_full(upstream->fd, &chunk, sizeof(chunk));
        if (rc <= 0) {
            free(buf);
            free(tokens);
            if (tmp) fclose(tmp);
            return rc == 0 ? 0 : -1;
        }
        dist_snapshot_chunk_from_wire(&chunk);
        uint64_t got_request = dist_u64_from_halves(chunk.request_hi, chunk.request_lo);
        uint32_t chunk_bytes = chunk_frame_bytes - (uint32_t)sizeof(chunk);
        if (got_request != request_id ||
            chunk.chunk_bytes != chunk_bytes ||
            chunk_bytes > DS4_DIST_SNAPSHOT_CHUNK_BYTES ||
            chunk_bytes > payload_bytes - received) {
            dist_discard_bytes(upstream->fd, chunk_bytes);
            snprintf(err, sizeof(err), "invalid distributed snapshot chunk");
            break;
        }
        rc = dist_read_full(upstream->fd, buf, chunk_bytes);
        if (rc <= 0) {
            free(buf);
            free(tokens);
            if (tmp) fclose(tmp);
            return rc == 0 ? 0 : -1;
        }
        if (fwrite(buf, 1, chunk_bytes, tmp) != chunk_bytes) {
            snprintf(err, sizeof(err), "failed to write worker KV shard temp file");
            break;
        }
        received += chunk_bytes;
    }
    free(buf);

    if (!err[0] && fflush(tmp) != 0) {
        snprintf(err, sizeof(err), "failed to flush worker KV shard restore file");
    }
    if (!err[0] && fseeko(tmp, 0, SEEK_SET) != 0) {
        snprintf(err, sizeof(err), "failed to rewind worker KV shard restore file");
    }
    int proof_old_pos = 0;
    uint64_t proof_old_hash = 0, proof_registration = 0;
    bool proof_changed = false, prove = false;
    char sha256[DS4_SHARD_SHA256_HEX_SIZE];
    if (!err[0]) {
        pthread_mutex_lock(&state->mu);
        const bool legacy = request_id >= DS4_DIST_LEGACY_SNAPSHOT_ID;
        ds4_dist_worker_session *session = dist_worker_find_session_locked(state, session_id);
        if (request_id == 0) {
            snprintf(err, sizeof(err), "invalid distributed snapshot load request ID");
        } else if (!legacy && (!upstream->ordered_restore || !state->registered ||
                   memcmp(upstream->restore_nonce, state->registration_nonce, sizeof(upstream->restore_nonce)) != 0)) {
            snprintf(err, sizeof(err), "distributed snapshot restore is not bound to the worker's registration");
        } else if (session && legacy && session->last_request_id != 0) {
            snprintf(err, sizeof(err), "legacy distributed snapshot restore cannot replace ordered worker state");
        } else if (session && request_id <=
                              (legacy ? session->last_legacy_load_id : session->last_request_id)) {
            snprintf(err, sizeof(err), "distributed snapshot restore is older than the worker's session state");
        }
        if (!err[0] && !session)
            session = dist_worker_get_session_locked(state, session_id, err, sizeof(err));
        if (!err[0] && session) {
            bool changed;
            prove = !legacy && ds4_restore_diag_enabled() && ds4_engine_is_muse(state->engine);
            if (prove) {
                proof_old_pos = ds4_session_pos(session->session);
                proof_old_hash = session->token_hash_valid ? session->token_hash : 0;
            }
            const int load_rc = ds4_dist_restore_layer_payload(
                session->session, tmp, payload_bytes, tokens, begin.token_count,
                state->layer_start, state->layer_end, &changed, prove ? sha256 : NULL, err, sizeof(err));
            if (changed) {
                if (legacy) session->last_legacy_load_id = request_id;
                else session->last_request_id = request_id;
                dist_worker_replace_timeline(session);
            }
            if (load_rc == 0) {
                session->token_hash = token_hash;
                session->token_hash_valid = true;
                if (prove) {
                    proof_changed = changed;
                    proof_registration = ds4_restore_diag_hash(state->registration_nonce, DS4_LINK_NONCE);
                }
            } else if (!err[0]) {
                snprintf(err, sizeof(err), "failed to restore worker KV shard");
            }
        } else if (!err[0]) {
            snprintf(err, sizeof(err), "failed to restore worker KV shard");
        }
        pthread_mutex_unlock(&state->mu);
    }

    if (tmp) fclose(tmp);
    free(tokens);

    if (!err[0] && prove) {
        ds4_restore_diag_note("\"kind\":\"workerShard\",\"session\":\"%016llx\",\"transfer\":\"%016llx\","
                              "\"registrationTag\":\"%016llx\",\"firstLayer\":%u,\"lastLayer\":%u,\"rows\":%u,"
                              "\"hash\":\"%016llx\",\"bytes\":%llu,\"payloadSha256\":\"%s\","
                              "\"changed\":%s,\"oldPos\":%d,\"oldHash\":\"%016llx\"",
                              (unsigned long long)session_id, (unsigned long long)request_id,
                              (unsigned long long)proof_registration, state->layer_start, state->layer_end,
                              begin.token_count, (unsigned long long)token_hash, (unsigned long long)payload_bytes,
                              sha256, proof_changed ? "true" : "false", proof_old_pos, (unsigned long long)proof_old_hash);
        (void)ds4_restore_diag_seal();
    }
    pthread_mutex_lock(&upstream->write_mu);
    rc = dist_send_snapshot_done(upstream->fd, request_id, err[0] ? 1u : 0u,
                                 err[0] ? err : NULL);
    pthread_mutex_unlock(&upstream->write_mu);
    if (err[0] && received < payload_bytes) return -1;
    return rc;
}

static int dist_worker_eval_work_payload(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        const void *payload,
        uint32_t bytes,
        ds4_dist_images images);

static int dist_worker_process_work_payload(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        const void *payload,
        uint32_t bytes) {
    ds4_dist_work_fixed work;
    uint32_t body = bytes, count = 0;
    ds4_vision_span *spans = NULL;
    char err[256];
    const int split_rc = dist_work_images_split(payload, bytes, (uint32_t)state->ctx_size, &work, &body,
                                                &spans, &count, err, sizeof(err));
    const uint64_t request_id = dist_u64_from_halves(work.request_hi, work.request_lo);
    if (split_rc != 0) return dist_worker_upstream_send_work_error(upstream, request_id, err);
    const char *refusal = count == 0 ? NULL :
        !ds4_stage_takes_images() ? "this model's pipeline stages take no image spans" :
        work.layer_start == 0 ? "image rows stay on the coordinator, the stage that holds layer 0" : NULL;
    const int rc = refusal ? dist_worker_upstream_send_work_error(upstream, request_id, refusal) :
        dist_worker_eval_work_payload(state, upstream, payload, body, (ds4_dist_images){spans, count});
    free(spans);
    return rc;
}

static int dist_worker_eval_work_payload(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        const void *payload,
        uint32_t bytes,
        ds4_dist_images images) {
    uint64_t request_id = 0;
    char err[256] = {0};
    if (bytes < sizeof(ds4_dist_work_fixed)) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "truncated distributed WORK frame");
    }

    ds4_dist_mem_reader reader = {
        .p = payload,
        .remaining = bytes,
    };
    ds4_dist_work_fixed work;
    int rc = dist_mem_read(&reader, &work, (uint32_t)sizeof(work));
    if (rc <= 0) return -1;
    dist_work_from_wire(&work);
    const uint64_t session_id = dist_u64_from_halves(work.session_hi, work.session_lo);
    request_id = dist_u64_from_halves(work.request_hi, work.request_lo);
    if (request_id == 0 || request_id >= DS4_DIST_LEGACY_SNAPSHOT_ID)
        return dist_worker_upstream_send_work_error(upstream, request_id, "distributed WORK request ID is out of range");
    const uint64_t work_prefix_hash = dist_u64_from_halves(work.prefix_hash_hi,
                                                           work.prefix_hash_lo);
    const uint64_t work_result_hash = dist_u64_from_halves(work.result_hash_hi,
                                                           work.result_hash_lo);
    const bool profile = dist_decode_profile_enabled() &&
                         (work.n_tokens == 1 || (work.flags & DS4_DIST_WORK_F_VERIFY) != 0);
    const bool plain = profile && work.n_tokens == 1 &&
                       (work.flags & (DS4_DIST_WORK_F_VERIFY | DS4_DIST_WORK_F_CAPTURES |
                                      DS4_DIST_WORK_F_DRAFT)) == 0;
    const double total_t0 = profile ? dist_now_sec() : 0.0;
    {
        static uint64_t last_request = 0;
        static uint32_t decode_steps = 0;
        if (work.n_tokens > 1) {
            decode_steps = 0;
            last_request = request_id;
            fprintf(stderr, "ds4: distributed worker: request %llu prefill %u tokens "
                            "at pos %u (layers %u:%u)\n",
                    (unsigned long long)request_id, work.n_tokens, work.pos0,
                    work.layer_start, work.layer_end);
            fflush(stderr);
        } else if (request_id != last_request || (decode_steps % 32u) == 0) {
            last_request = request_id;
            fprintf(stderr, "ds4: distributed worker: request %llu decode step %u "
                            "at pos %u (layers %u:%u)\n",
                    (unsigned long long)request_id, decode_steps, work.pos0,
                    work.layer_start, work.layer_end);
            fflush(stderr);
        }
        decode_steps++;
    }
    DIST_DEBUG("worker work request=%llu layers=%u:%u tokens=%u pos=%u flags=0x%x token_bytes=%u input_hc=%u/%ub route_count=%u route_index=%u route_bytes=%u",
               (unsigned long long)request_id,
               work.layer_start,
               work.layer_end,
               work.n_tokens,
               work.pos0,
               work.flags,
               work.token_bytes,
               work.input_hc_bytes,
               work.input_hc_bits,
               work.route_count,
               work.route_index,
               work.route_bytes);

    const uint32_t remaining = bytes - (uint32_t)sizeof(work);
    const uint64_t token_bytes_expected = (uint64_t)work.n_tokens * sizeof(uint32_t);
    const uint64_t payload_bytes_expected =
        (uint64_t)work.token_bytes + work.input_hc_bytes + work.route_bytes;
    const bool sampled_work = (work.flags & DS4_DIST_WORK_F_SAMPLED) != 0;
    const uint32_t draws_words_n = sampled_work && (uint64_t)work.token_bytes > token_bytes_expected ?
        (uint32_t)(((uint64_t)work.token_bytes - token_bytes_expected) / sizeof(uint32_t)) : 0u;
    if ((sampled_work ? (work.token_bytes & 3u) != 0 || draws_words_n < 6u ||
                        draws_words_n > DS4_SPEC_DRAWS_WORDS_MAX ||
                        (work.flags & DS4_DIST_WORK_F_VERIFY) == 0
                      : (uint64_t)work.token_bytes != token_bytes_expected) ||
        payload_bytes_expected != remaining) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "invalid distributed WORK payload sizes");
    }
    if (work.route_count == 0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK frame is missing distributed route");
    }
    if (work.route_index >= work.route_count) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "invalid distributed WORK route metadata");
    }
    if (work.model_id != state->model_id) {
        snprintf(err, sizeof(err), "model id mismatch: work=%u worker=%u", work.model_id, state->model_id);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }
    if (work.layer_start != state->layer_start || work.layer_end != state->layer_end) {
        snprintf(err, sizeof(err), "worker is assigned layers %u:%u but request asked for %u:%u",
                 state->layer_start, state->layer_end, work.layer_start, work.layer_end);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }
    if ((work.flags & ~DS4_DIST_WORK_F_VALID_MASK) != 0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "invalid distributed WORK flags");
    }
    if (work.n_tokens == 0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK frame has no tokens");
    }
    if (work.pos0 > (uint32_t)state->ctx_size ||
        work.n_tokens > (uint32_t)state->ctx_size - work.pos0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK token span exceeds worker context");
    }

    const bool output_logits = (work.flags & DS4_DIST_WORK_F_OUTPUT_LOGITS) != 0;
    const bool input_hc_present = (work.flags & DS4_DIST_WORK_F_INPUT_HC) != 0;
    const bool ack_only = (work.flags & DS4_DIST_WORK_F_ACK_ONLY) != 0;
    const bool captures = (work.flags & DS4_DIST_WORK_F_CAPTURES) != 0;
    const bool verify = (work.flags & DS4_DIST_WORK_F_VERIFY) != 0;
    const bool draft = (work.flags & DS4_DIST_WORK_F_DRAFT) != 0;
    if (verify && (ack_only || work.n_tokens < 2u)) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "DFlash verify WORK needs two rows or more and a result");
    }
    if (draft && (ack_only || (!verify && work.n_tokens != 1u))) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "drafts are the head stage's, after one row or a verify");
    }
    if (input_hc_present && work.layer_start == 0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "layer 0 WORK must not provide input hidden-state");
    }
    if (!input_hc_present && work.layer_start != 0) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "nonzero layer WORK requires input hidden-state");
    }
    if (output_logits && !state->has_output) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "worker was not assigned the output head");
    }
    const uint32_t n_layers = (uint32_t)ds4_engine_layer_count(state->engine);
    if (output_logits && work.layer_end + 1u != n_layers) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK logits require final transformer layer");
    }

    int *tokens = malloc(((size_t)work.n_tokens + draws_words_n) * sizeof(tokens[0]));
    if (!tokens) {
        return dist_worker_upstream_send_work_error(upstream, request_id, "out of memory reading WORK tokens");
    }
    for (uint32_t i = 0; i < work.n_tokens; i++) {
        uint32_t wire_token = 0;
        rc = dist_mem_read(&reader, &wire_token, (uint32_t)sizeof(wire_token));
        if (rc <= 0) {
            free(tokens);
            return -1;
        }
        uint32_t token = ntohl(wire_token);
        if (!dist_token_in_vocabulary(state->engine, token)) {
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "WORK token id is outside the model vocabulary");
        }
        tokens[i] = (int)token;
    }
    for (uint32_t i = 0; i < draws_words_n; i++) {
        uint32_t wire_word = 0;
        rc = dist_mem_read(&reader, &wire_word, (uint32_t)sizeof(wire_word));
        if (rc <= 0) {
            free(tokens);
            return -1;
        }
        tokens[work.n_tokens + i] = (int)ntohl(wire_word);
    }
    if (dist_token_hash_update_span(work_prefix_hash, tokens, work.n_tokens) !=
        work_result_hash) {
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK token prefix hash metadata mismatch");
    }

    const uint64_t hc_values = ds4_engine_hidden_f32_values(state->engine);
    const uint64_t expected_hc_values = (uint64_t)work.n_tokens * hc_values;
    const uint64_t expected_hc_bytes64 = expected_hc_values * sizeof(float);
    if (expected_hc_bytes64 > UINT32_MAX) {
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "distributed hidden-state payload is too large");
    }
    const uint32_t expected_hc_bytes = (uint32_t)expected_hc_bytes64;
    const uint32_t input_hc_bits = dist_activation_bits_or_default(work.input_hc_bits);

    float *input_hc = NULL;
    const void *input_hc_wire = NULL;
    if (input_hc_present) {
        uint32_t expected_hc_wire_bytes = 0;
        if (!dist_activation_bits_valid(input_hc_bits) ||
            !dist_activation_wire_bytes(input_hc_bits,
                                        expected_hc_values,
                                        &expected_hc_wire_bytes)) {
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "invalid distributed activation width");
        }
        if (work.input_hc_bytes != expected_hc_wire_bytes) {
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "input hidden-state size does not match token span");
        }
        if (work.input_hc_bytes > reader.remaining) {
            DIST_DEBUG("worker input hidden read failed request=%llu rc=%d bytes=%u",
                       (unsigned long long)request_id,
                       -1,
                       work.input_hc_bytes);
            free(tokens);
            return -1;
        }
        input_hc_wire = reader.p;
        reader.p += work.input_hc_bytes;
        reader.remaining -= work.input_hc_bytes;
        DIST_DEBUG("worker input hidden read ok request=%llu bytes=%u bits=%u",
                   (unsigned long long)request_id,
                   work.input_hc_bytes,
                   input_hc_bits);
    } else if (work.input_hc_bytes != 0) {
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "WORK frame has hidden bytes without input flag");
    }
    void *route_blob = NULL;
    if (work.route_bytes != 0) {
        route_blob = malloc(work.route_bytes);
        if (!route_blob) {
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "out of memory reading distributed route");
        }
        rc = dist_mem_read(&reader, route_blob, work.route_bytes);
        if (rc <= 0) {
            DIST_DEBUG("worker route read failed request=%llu rc=%d bytes=%u",
                       (unsigned long long)request_id,
                       rc,
                       work.route_bytes);
            free(route_blob);
            free(tokens);
            return -1;
        }
        DIST_DEBUG("worker route read ok request=%llu bytes=%u",
                   (unsigned long long)request_id,
                   work.route_bytes);
    }

    ds4_dist_route_entry current_route;
    ds4_dist_route_entry next_route;
    const bool has_route = work.route_count != 0;
    const bool has_next = has_route && work.route_index + 1u < work.route_count;
    if (has_route) {
        if (!dist_route_validate_blob(route_blob, work.route_bytes, work.route_count,
                                      n_layers,
                                      err, sizeof(err))) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, err);
        }
        if (!dist_route_get_entry(route_blob, work.route_bytes, work.route_count,
                                  work.route_index, &current_route, err, sizeof(err))) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, err);
        }
        if (current_route.layer_start != work.layer_start ||
            current_route.layer_end != work.layer_end) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "WORK layer range does not match route entry");
        }
        const bool route_output_logits = (current_route.flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS) != 0;
        if (route_output_logits != output_logits) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "WORK logits flag does not match route entry");
        }
        if (has_next &&
            !dist_route_get_entry(route_blob, work.route_bytes, work.route_count,
                                  work.route_index + 1u, &next_route, err, sizeof(err))) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, err);
        }
    }
    if (has_next && output_logits) {
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "non-final route entry requested logits");
    }
    if ((verify || draft) && !has_next && !output_logits) {
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "a verify or a draft ends on the stage with the head");
    }
    if (has_route && !has_next) {
        ds4_dist_route_return ret;
        if (!dist_route_get_return_target(route_blob, work.route_bytes, work.route_count,
                                          &ret, err, sizeof(err))) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, err);
        }
        if (ret.kind != DS4_DIST_ROUTE_RETURN_UPSTREAM) {
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "unsupported final result destination");
        }
    }

    const bool final_ack_only = ack_only && !has_next;
    const bool local_output_logits = output_logits && !has_next && !final_ack_only;
    const bool produce_hidden = !local_output_logits && !final_ack_only;
    const uint32_t vocab_bytes = (uint32_t)((uint64_t)ds4_engine_vocab_size(state->engine) * sizeof(float));
    const uint32_t result_kind = final_ack_only
        ? DS4_DIST_RESULT_ACK
        : (local_output_logits ? (verify ? DS4_DIST_RESULT_VERDICT : DS4_DIST_RESULT_LOGITS)
                               : DS4_DIST_RESULT_HIDDEN_STATE);
    const uint32_t result_bytes = final_ack_only
        ? 0u
        : (local_output_logits ? (verify ? work.n_tokens * vocab_bytes : vocab_bytes)
                               : expected_hc_bytes);
    float *result = result_bytes ? malloc(result_bytes) : NULL;
    if (result_bytes && !result) {
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "out of memory allocating distributed result");
    }

    const double decode_t0 = profile ? dist_now_sec() : 0.0;
    bool input_hc_uses_wire = false;
    uint32_t input_hc_decoded_bytes = 0;
    if (input_hc_present &&
        dist_decode_activation_payload(input_hc_wire,
                                       input_hc_bits,
                                       work.input_hc_bytes,
                                       &input_hc,
                                       &input_hc_decoded_bytes,
                                       &input_hc_uses_wire,
                                       err,
                                       sizeof(err)) != 0) {
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }
    if (input_hc_present && input_hc_decoded_bytes != expected_hc_bytes) {
        if (!input_hc_uses_wire) free(input_hc);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "decoded input hidden-state size does not match token span");
    }
    const double decode_t1 = profile ? dist_now_sec() : 0.0;

    const double lock_t0 = profile ? dist_now_sec() : 0.0;
    pthread_mutex_lock(&state->mu);
    const double lock_t1 = profile ? dist_now_sec() : 0.0;
    ds4_dist_worker_session *session = dist_worker_get_session_locked(state, session_id, err, sizeof(err));
    if (!session) {
        pthread_mutex_unlock(&state->mu);
        if (!input_hc_uses_wire) free(input_hc);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }
    const bool reset_session = (work.flags & DS4_DIST_WORK_F_RESET_SESSION) != 0;
    if (!dist_worker_accept_request(session, request_id)) {
        snprintf(err, sizeof(err), "distributed WORK is older than the worker's session state");
    } else if (reset_session) {
        dist_worker_replace_timeline(session);
        if (ds4_session_layer_slice_reset(session->session, err, sizeof(err)) == 0) {
            session->token_hash = DS4_DIST_TOKEN_HASH_INIT;
            session->token_hash_valid = true;
        } else if (!err[0]) {
            snprintf(err, sizeof(err), "distributed worker could not reset its session");
        }
    }
    if (err[0]) {
        pthread_mutex_unlock(&state->mu);
        if (!input_hc_uses_wire) free(input_hc);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }
    if (!session->token_hash_valid) {
        const ds4_tokens *timeline = ds4_session_tokens(session->session);
        if (!timeline || timeline->len < 0) {
            pthread_mutex_unlock(&state->mu);
            if (!input_hc_uses_wire) free(input_hc);
            free(result);
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "worker session has no token timeline");
        }
        session->token_hash = dist_token_hash_prefix(timeline->v, (uint32_t)timeline->len);
        session->token_hash_valid = true;
    }
    if (session->token_hash != work_prefix_hash) {
        const ds4_tokens *timeline = ds4_session_tokens(session->session);
        static int rewind_on = -1;
        if (rewind_on < 0) rewind_on = getenv("DS4_DIST_WORKER_REWIND") && strcmp(getenv("DS4_DIST_WORKER_REWIND"), "1") == 0;
        if (rewind_on && timeline && work.pos0 > 0 && (int64_t)work.pos0 < (int64_t)timeline->len &&
            ds4_session_rewind_supported(session->session) &&
            dist_token_hash_prefix(timeline->v, work.pos0) == work_prefix_hash) {
            const int from = timeline->len;
            ds4_session_rewind(session->session, (int)work.pos0);
            dist_worker_clear_kept_after(session, work.pos0);
            session->token_hash = work_prefix_hash;
            session->token_hash_valid = true;
            fprintf(stderr, "ds4: distributed worker rewound its stage from %d to %u, the leader's prefix\n",
                    from, work.pos0);
        } else {
            pthread_mutex_unlock(&state->mu);
            if (!input_hc_uses_wire) free(input_hc);
            free(result);
            free(route_blob);
            free(tokens);
            return dist_worker_upstream_send_work_error(upstream, request_id, "worker KV prefix hash mismatch");
        }
    }
    const bool dflash_here = ds4_session_dflash_ready(session->session);
    const bool mtp_here = ds4_session_stage_spec_ready(session->session);
    if ((captures || verify || draft) && !dflash_here && !mtp_here) {
        pthread_mutex_unlock(&state->mu);
        if (!input_hc_uses_wire) free(input_hc);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id,
            draft ? "this stage has no predictor: launch it with the model's drafter"
                  : "this stage has no DFlash drafter: launch it with --dflash --mtp-model <drafter>");
    }
    if (verify) {
        ds4_session_set_dist_verify_rows(session->session, work.n_tokens);
        ds4_session_set_dist_verify_sampled(session->session, sampled_work);
    }
    const double eval_t0 = dist_now_sec();
    const bool qwen_judge = verify && mtp_here && !dflash_here;
    if (images.count) ds4_session_sync_images_bind(session->session, images.span, images.count);
    int eval_rc;
#ifdef DS4_TEST_HOOKS
    if (state->test_timeline_only) {
        eval_rc = ds4_session_pos(session->session) != (int)work.pos0;
        if (eval_rc == 0) ds4_session_slice_commit_timeline(session->session, tokens, work.n_tokens);
    } else
#endif
    eval_rc = ds4_session_eval_layer_slice(session->session, tokens, work.n_tokens, work.pos0,
                                          work.layer_start, work.layer_end, input_hc,
                                          produce_hidden ? result : NULL, local_output_logits,
                                          local_output_logits ? result : NULL, err, sizeof(err));
    if (images.count) ds4_session_sync_images_bind(session->session, NULL, 0);
    const double eval_t1 = dist_now_sec();
    if (verify) {
        ds4_session_set_dist_verify_rows(session->session, 0);
        ds4_session_set_dist_verify_sampled(session->session, false);
    }
    uint32_t keep = work.n_tokens;
    int parent = -1;
    int verdict_replacement = -1;
    if (eval_rc == 0 && verify && local_output_logits) {
        const int vocab = ds4_engine_vocab_size(state->engine);
        uint32_t a = 0;
        const int judged = sampled_work ?
            (ds4_session_stage_judge_sampled(session->session, tokens, work.n_tokens, result,
                                             tokens + work.n_tokens, draws_words_n, &keep,
                                             &verdict_replacement) == 0 ? 1 : -1) :
            qwen_judge ?
            ds4_session_stage_spec_judge(session->session, tokens, work.n_tokens, &keep,
                                         &parent, result, vocab, err, sizeof(err)) : 0;
        if (judged < 0) {
            eval_rc = 1;
            if (sampled_work) snprintf(err, sizeof(err), "exact sampling: the head stage could not judge the rows");
        }
        if (judged > 0 && sampled_work) {
            a = keep - 1u;
            parent = verdict_replacement >= 0 ? verdict_replacement
                                              : dist_logits_argmax(result + (size_t)a * (size_t)vocab, vocab);
        } else if (judged != 0) {
            a = keep - 1u;
        } else {
            while (a + 1u < work.n_tokens &&
                   tokens[a + 1u] == dist_logits_argmax(result + (size_t)a * (size_t)vocab, vocab) &&
                   !ds4_token_is_stop(state->engine, tokens[a + 1u]))
                a++;
            const char *force_keep = getenv("DS4_DFLASH_FORCE_KEEP");
            if (force_keep && atoi(force_keep) >= 1 && a + 1u > (uint32_t)atoi(force_keep))
                a = (uint32_t)atoi(force_keep) - 1u;
            keep = a + 1u;
            parent = dist_logits_argmax(result + (size_t)a * (size_t)vocab, vocab);
        }
        const int commit_rc = eval_rc != 0 ? 1 : dflash_here
            ? ds4_session_dflash_stage_commit(session->session, work.pos0, tokens, keep,
                                              work.n_tokens, err, sizeof(err))
            : ds4_session_stage_spec_commit(session->session, work.pos0, tokens, keep,
                                            work.n_tokens, err, sizeof(err));
        if (commit_rc != 0) eval_rc = 1;
    }
    int drafts[DS4_SPEC_PIPE_MAX_DRAFTS] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    uint32_t n_drafts = 0;
    const double judge_t1 = dist_now_sec();
    const bool two_phase = verify && draft && mtp_here && local_output_logits;
    if (eval_rc == 0 && draft && mtp_here && local_output_logits && !two_phase) {
        const uint32_t kept = work.n_tokens;
        const int vocab = ds4_engine_vocab_size(state->engine);
        if (parent < 0) parent = dist_logits_argmax(result + (size_t)(kept - 1u) * (size_t)vocab, vocab);
        if (ds4_session_stage_spec_draft(session->session, work.pos0, tokens, kept, parent,
                                          drafts, &n_drafts, err, sizeof(err)) != 0) {
            static bool said;
            if (!said) fprintf(stderr, "ds4: this stage answers without drafts: %s\n", err);
            said = true;
            n_drafts = 0;
        }
    }
    if (profile && (verify || draft)) {
        fprintf(stderr,
                "ds4: dist decode profile: stage request=%llu rows=%u keep=%u eval=%.3fms judge=%.3fms draft=%.3fms (%u drafts)\n",
                (unsigned long long)request_id, work.n_tokens, keep,
                (eval_t1 - eval_t0) * 1000.0, (judge_t1 - eval_t1) * 1000.0,
                (dist_now_sec() - judge_t1) * 1000.0, n_drafts);
    }
    void *final = result;
    uint32_t final_bytes = result_bytes;
    if (eval_rc == 0 && local_output_logits && (verify || captures || draft)) {
        const uint32_t rows_out = verify ? keep : work.n_tokens;
        const uint32_t row_values = captures ? ds4_session_dflash_capture_row_values(session->session, true) : 0u;
        const uint64_t captures64 = (uint64_t)rows_out * row_values * sizeof(float);
        const uint64_t drafts64 = draft && !two_phase ? sizeof(uint32_t) + (uint64_t)n_drafts * sizeof(uint32_t) : 0u;
        const uint64_t tail64 = captures64 + drafts64;
        const uint64_t main64 = verify ? (uint64_t)sizeof(uint32_t) + vocab_bytes : (uint64_t)result_bytes;
        if (main64 + tail64 > UINT32_MAX) {
            snprintf(err, sizeof(err), "distributed DFlash result is too large");
            eval_rc = 1;
        } else {
            final = malloc(main64 + tail64 ? (size_t)(main64 + tail64) : 1u);
            if (!final) {
                snprintf(err, sizeof(err), "out of memory building the distributed DFlash result");
                eval_rc = 1;
            } else {
                if (verify) {
                    const uint32_t keep_wire = htonl(dist_verdict_word(keep, verdict_replacement));
                    memcpy(final, &keep_wire, sizeof(keep_wire));
                    memcpy((char *)final + sizeof(keep_wire),
                           result + (size_t)(keep - 1u) * (size_t)ds4_engine_vocab_size(state->engine),
                           vocab_bytes);
                } else if (result_bytes) {
                    memcpy(final, result, result_bytes);
                }
                if (captures64 != 0 &&
                    ds4_session_dflash_local_captures_read(session->session, rows_out,
                                                           (float *)((char *)final + main64)) != 0) {
                    snprintf(err, sizeof(err), "reading this stage's DFlash captures failed");
                    eval_rc = 1;
                }
                if (drafts64 != 0) {
                    char *tail = (char *)final + main64 + captures64;
                    const uint32_t n_wire = htonl(n_drafts);
                    memcpy(tail, &n_wire, sizeof(n_wire));
                    for (uint32_t i = 0; i < n_drafts; i++) {
                        const uint32_t v = htonl((uint32_t)drafts[i]);
                        memcpy(tail + sizeof(uint32_t) + (size_t)i * sizeof(uint32_t), &v, sizeof(v));
                    }
                }
                final_bytes = (uint32_t)(main64 + tail64);
            }
        }
    }
    float *pass_captures = NULL;
    uint32_t pass_values = 0;
    if (eval_rc == 0 && has_next && captures && dflash_here) {
        pass_values = ds4_session_dflash_capture_row_values(session->session, true);
        pass_captures = pass_values ? malloc((size_t)work.n_tokens * pass_values * sizeof(float)) : NULL;
        if (pass_values && (!pass_captures ||
                            ds4_session_dflash_local_captures_read(session->session, work.n_tokens,
                                                                   pass_captures) != 0)) {
            snprintf(err, sizeof(err), "reading this stage's DFlash captures failed");
            eval_rc = 1;
        }
    }
    uint64_t sent_hash = work_result_hash;
    if (eval_rc == 0) {
        session->token_hash = verify ? dist_token_hash_update_span(work_prefix_hash, tokens, keep)
                                     : work_result_hash;
        session->token_hash_valid = !(verify && has_next);
        sent_hash = session->token_hash;
        if (verify && local_output_logits && keep > 1u && ds4_restore_diag_enabled())
            dist_worker_diag_verified_locked(state, session_id, request_id, work.pos0, work.n_tokens, keep, sent_hash);
        if (!verify && (work.flags & DS4_DIST_WORK_F_KEEP_SHARD) != 0)
            dist_worker_keep_shard_locked(state, session, work.pos0 + work.n_tokens);
    } else {
        session->token_hash_valid = false;
    }
    bool hold_mu = eval_rc == 0 && two_phase && !has_next;
    if (!hold_mu) pthread_mutex_unlock(&state->mu);
    DIST_DEBUG("worker eval request=%llu layers=%u:%u tokens=%u pos=%u has_next=%d output=%d rc=%d",
               (unsigned long long)request_id,
               work.layer_start,
               work.layer_end,
               work.n_tokens,
               work.pos0,
               has_next ? 1 : 0,
               local_output_logits ? 1 : 0,
               eval_rc);

    if (eval_rc != 0) {
        if (!input_hc_uses_wire) free(input_hc);
        if (final != result) free(final);
        free(pass_captures);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, err);
    }

    uint32_t result_wire_bytes = final_bytes;
    if (result_kind == DS4_DIST_RESULT_HIDDEN_STATE &&
        !dist_activation_wire_bytes_from_f32_bytes(input_hc_bits,
                                                   result_bytes,
                                                   &result_wire_bytes)) {
        if (hold_mu) pthread_mutex_unlock(&state->mu);
        if (!input_hc_uses_wire) free(input_hc);
        if (final != result) free(final);
        free(pass_captures);
        free(result);
        free(route_blob);
        free(tokens);
        return dist_worker_upstream_send_work_error(upstream, request_id, "invalid output hidden-state size");
    }

    ds4_dist_telemetry_fixed telemetry = {
        .layer_start = work.layer_start,
        .layer_end = work.layer_end,
        .route_index = work.route_index,
        .pos0 = work.pos0,
        .n_tokens = work.n_tokens,
        .eval_usec = dist_usec_since(eval_t0, eval_t1),
        .downstream_wait_usec = 0,
        .forward_send_usec = 0,
        .input_bytes = work.token_bytes + work.input_hc_bytes,
        .output_bytes = result_wire_bytes,
    };

    const double send_t0 = profile ? dist_now_sec() : 0.0;
    int send_rc;
    if (has_next) {
        ds4_dist_pending_verify pass_on = {0};
        if (verify || pass_captures) {
            pass_on = (ds4_dist_pending_verify){
                .set = verify, .draft = draft, .session_id = session_id, .prefix_hash = work_prefix_hash,
                .pos0 = work.pos0, .n_tokens = work.n_tokens,
                .tokens = verify ? malloc((size_t)work.n_tokens * sizeof(int)) : NULL,
                .capture_values = pass_values, .captures = pass_captures,
            };
            pass_captures = NULL;
            if (pass_on.tokens) memcpy(pass_on.tokens, tokens, (size_t)work.n_tokens * sizeof(int));
        }
        if (verify && !pass_on.tokens) {
            dist_pending_verify_free(&pass_on);
            send_rc = dist_worker_upstream_send_work_error(upstream, request_id, "out of memory passing a verify on");
        } else {
            send_rc = dist_forward_work_to_next(upstream,
                                                &next_route,
                                                &work,
                                                tokens,
                                                result,
                                                result_bytes,
                                                &telemetry,
                                                route_blob,
                                                pass_on.set || pass_on.captures ? &pass_on : NULL,
                                                images);
        }
    } else {
        send_rc = dist_worker_upstream_send_work_result(upstream,
                                                        request_id,
                                                        sent_hash,
                                                        0,
                                                        result_kind,
                                                        result_kind == DS4_DIST_RESULT_HIDDEN_STATE ? input_hc_bits : 32u,
                                                        &telemetry,
                                                        1,
                                                        final,
                                                        final_bytes);
    }
    if (two_phase && send_rc > 0 && !has_next) {
        const double draft_t0 = profile ? dist_now_sec() : 0.0;
        uint32_t n = 0;
        if (ds4_session_stage_spec_draft(session->session, work.pos0, tokens, keep, parent,
                                          drafts, &n, err, sizeof(err)) != 0) {
            n = 0;
        }
        if (hold_mu) {
            pthread_mutex_unlock(&state->mu);
            hold_mu = false;
        }
        uint32_t tail[1u + DS4_SPEC_PIPE_MAX_DRAFTS];
        tail[0] = htonl(n);
        for (uint32_t i = 0; i < n; i++) tail[1u + i] = htonl((uint32_t)drafts[i]);
        send_rc = dist_worker_upstream_send_work_result(upstream,
                                                        request_id,
                                                        sent_hash,
                                                        0,
                                                        DS4_DIST_RESULT_DRAFTS,
                                                        32u,
                                                        &telemetry,
                                                        1,
                                                        tail,
                                                        (uint32_t)((1u + n) * sizeof(uint32_t)));
        if (profile)
            fprintf(stderr, "ds4: dist decode profile: stage request=%llu drafted %u after the verdict in %.3fms\n",
                    (unsigned long long)request_id, n, (dist_now_sec() - draft_t0) * 1000.0);
    }
    if (hold_mu) pthread_mutex_unlock(&state->mu);
    const double send_t1 = profile ? dist_now_sec() : 0.0;
    if (profile) {
        fprintf(stderr,
                "ds4: dist decode profile: worker request=%llu pos=%u layers=%u:%u input_decode=%.3fms lock_wait=%.3fms eval=%.3fms send=%.3fms total=%.3fms input=%.2fMiB output=%.2fMiB rc=%d\n",
                (unsigned long long)request_id,
                work.pos0,
                work.layer_start,
                work.layer_end,
                (decode_t1 - decode_t0) * 1000.0,
                (lock_t1 - lock_t0) * 1000.0,
                (eval_t1 - eval_t0) * 1000.0,
                (send_t1 - send_t0) * 1000.0,
                (send_t1 - total_t0) * 1000.0,
                (double)(work.token_bytes + work.input_hc_bytes) / (1024.0 * 1024.0),
                (double)result_wire_bytes / (1024.0 * 1024.0),
                send_rc);
        if (plain) {
            ds4_dist_profile_add("worker", "input", (decode_t1 - decode_t0) * 1000.0);
            ds4_dist_profile_add("worker", "lock", (lock_t1 - lock_t0) * 1000.0);
            ds4_dist_profile_add("worker", "eval", (eval_t1 - eval_t0) * 1000.0);
            ds4_dist_profile_add("worker", "send", (send_t1 - send_t0) * 1000.0);
            ds4_dist_profile_add("worker", "total", (send_t1 - total_t0) * 1000.0);
            ds4_dist_profile_tick("worker");
        }
    }
    DIST_DEBUG("worker send complete request=%llu has_next=%d send_rc=%d",
               (unsigned long long)request_id,
               has_next ? 1 : 0,
               send_rc);
    if (!input_hc_uses_wire) free(input_hc);
    if (final != result) free(final);
    free(result);
    free(route_blob);
    free(tokens);
    return send_rc;
}

static int dist_worker_handle_work_inner(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes);
static int dist_worker_handle_work(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes) {
    ds4_gpu_pipeline_keepalive_idle(0);
    const int rc = dist_worker_handle_work_inner(state, upstream, bytes);
    ds4_gpu_pipeline_keepalive_idle(1);
    return rc;
}

static int dist_worker_handle_work_inner(
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream,
        uint32_t bytes) {
    void *payload = malloc(bytes);
    if (!payload) {
        dist_discard_bytes(upstream->fd, bytes);
        return dist_worker_upstream_send_work_error(upstream, 0, "out of memory reading distributed WORK frame");
    }
    int rc = dist_read_full(upstream->fd, payload, bytes);
    if (rc <= 0) {
        free(payload);
        return rc == 0 ? 0 : -1;
    }
    if (dist_bulk_take_hidden(upstream, &payload, &bytes) < 0) {
        free(payload);
        return -1;
    }
    rc = dist_worker_process_work_payload(state, upstream, payload, bytes);
    free(payload);
    return rc;
}

#ifdef DS4_TEST_HOOKS
static int dist_worker_read_loop_prefetch(ds4_dist_worker_state *state, int fd);

typedef struct {
    ds4_dist_worker_state *state;
    int fd;
    bool silent_probe, unsupported_probe;
    int rc;
} dist_test_restore_peer;

static void *dist_test_restore_peer_main(void *arg) {
    dist_test_restore_peer *peer = arg;
    if (peer->silent_probe || peer->unsupported_probe) {
        uint32_t type, bytes;
        if (dist_read_frame_header(peer->fd, &type, &bytes, NULL, 0) <= 0 ||
            type != DS4_DIST_MSG_SNAPSHOT_ORDERED_PROBE || bytes != DS4_LINK_NONCE ||
            dist_discard_bytes(peer->fd, bytes) <= 0)
            return NULL;
        if (peer->unsupported_probe &&
            (dist_send_error(peer->fd, "unsupported distributed worker frame") != 0 ||
             shutdown(peer->fd, SHUT_WR) != 0))
            return NULL;
        peer->rc = dist_read_frame_header(peer->fd, &type, &bytes, NULL, 0) == 0 ? 0 : 1;
    } else {
        peer->rc = peer->state->test_prefetch ? dist_worker_read_loop_prefetch(peer->state, peer->fd)
                                             : dist_worker_read_loop(peer->state, peer->fd);
    }
    return NULL;
}

void ds4_dist_test_worker_session(ds4_engine *engine, ds4_session *owner, bool prefetch,
                                  void (*exercise)(void *, ds4_session *)) {
    ds4_dist_worker_session session = { .session_id = 1u, .session = owner };
    ds4_dist_worker_state state = {
        .engine = engine, .ctx_size = ds4_session_ctx(owner), .layer_start = 1u, .layer_end = 1u,
        .mu = PTHREAD_MUTEX_INITIALIZER, .sessions = &session, .test_timeline_only = true,
        .test_prefetch = prefetch,
        .registered = true, .registration_nonce = {1u},
    };
    exercise(&state, owner);
    pthread_mutex_destroy(&state.mu);
}

int ds4_dist_test_worker_load(void *fixture, const int fds[2], uint64_t request, int token,
                              bool ordered, bool silent_probe, bool unsupported_probe,
                              bool interrupt, void (*before_payload)(void *, ds4_session *)) {
    ds4_dist_worker_state *state = fixture;
    const uint64_t hash = dist_token_hash_prefix(&token, 1);
    ds4_dist_snapshot_begin_fixed begin = {
        .session_lo = 1u, .layer_start = state->layer_start, .layer_end = state->layer_end,
        .token_count = 1u, .token_bytes = sizeof(uint32_t), .payload_lo = interrupt ? 2u : 1u,
    };
    dist_u64_to_halves(request, &begin.request_hi, &begin.request_lo);
    dist_u64_to_halves(hash, &begin.token_hash_hi, &begin.token_hash_lo);
    FILE *shard = tmpfile();
    if (!shard) return -1;
    dist_test_restore_peer peer = {
        .state = state, .fd = fds[1], .silent_probe = silent_probe,
        .unsupported_probe = unsupported_probe, .rc = 1,
    };
    pthread_t tid;
    if (pthread_create(&tid, NULL, dist_test_restore_peer_main, &peer) != 0) {
        fclose(shard);
        return -1;
    }
    int rc = -1;
    bool acknowledged = false;
    const unsigned probe_timeout_ms = silent_probe ? 50u : DS4_DIST_RECONNECT_WAIT_SEC * 1000u;
    if (ordered && dist_probe_ordered_restore(fds[0], state->registration_nonce, probe_timeout_ms, NULL, 0) != 0) {
        rc = 1;
    } else if (fputc(token, shard) != EOF && fseeko(shard, 0, SEEK_SET) == 0 &&
               dist_write_snapshot_load_begin(fds[0], &begin, &token) > 0) {
        if (before_payload) before_payload(fixture, state->sessions->session);
        if (dist_send_snapshot_file_chunks(fds[0], request, shard, 1u) > 0) {
            if (interrupt) rc = 2;
            else {
                const int done = dist_read_snapshot_done_frame(fds[0], request, &acknowledged, NULL, 0);
                if (acknowledged) rc = done;
            }
        }
    }
    fclose(shard);
    const int shut = shutdown(fds[0], SHUT_WR);
    const int join = pthread_join(tid, NULL);
    if (join == 0 && rc == 2) {
        unsigned char unexpected;
        const ssize_t n = recv(fds[0], &unexpected, sizeof(unexpected), MSG_DONTWAIT);
        if (n > 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return -1;
    }
    return shut == 0 && join == 0 && (peer.rc == 0 || (acknowledged && rc == 1)) ? rc : -1;
}

int ds4_dist_test_worker_work(void *fixture, const int fds[2], uint64_t request,
                              const int *prefix, uint32_t pos, int token, bool reset) {
    ds4_dist_worker_state *state = fixture;
    const uint64_t prefix_hash = dist_token_hash_prefix(prefix, pos);
    const uint64_t result_hash = dist_token_hash_update(prefix_hash, token);
    ds4_dist_work_fixed work = {
        .session_lo = 1u, .n_tokens = 1u, .token_bytes = sizeof(uint32_t), .pos0 = pos,
        .layer_start = state->layer_start, .layer_end = state->layer_end, .route_count = 1u,
        .flags = DS4_DIST_WORK_F_ACK_ONLY | DS4_DIST_WORK_F_INPUT_HC |
                 (reset ? DS4_DIST_WORK_F_RESET_SESSION : 0u),
        .input_hc_bytes = sizeof(float), .input_hc_bits = 32u,
    };
    dist_u64_to_halves(request, &work.request_hi, &work.request_lo);
    dist_u64_to_halves(prefix_hash, &work.prefix_hash_hi, &work.prefix_hash_lo);
    dist_u64_to_halves(result_hash, &work.result_hash_hi, &work.result_hash_lo);
    const ds4_dist_route_entry entry = { .host = "worker", .port = 9001u,
        .layer_start = work.layer_start, .layer_end = work.layer_end };
    ds4_dist_route_plan plan = {0};
    const float hc = 0.0f;
    const bool built = dist_route_plan_append_blob(&plan, &entry, NULL, 0) &&
                       dist_route_plan_append_return_upstream(&plan, NULL, 0);
    work.route_bytes = plan.blob_bytes;
    const bool sent = built && dist_send_work_frame(fds[0], NULL, &work, &token, &hc, plan.blob, (ds4_dist_images){0}) == 0;
    free(plan.blob);
    if (!sent || shutdown(fds[0], SHUT_WR) != 0) return -1;

    const int loop_rc = state->test_prefetch ? dist_worker_read_loop_prefetch(state, fds[1])
                                             : dist_worker_read_loop(state, fds[1]);
    if (loop_rc != 0) return -1;
    const ds4_dist_coordinator_state coordinator = {0};
    uint32_t kind, bytes;
    uint64_t hash;
    void *payload = NULL;
    const int rc = dist_recv_result_alloc(fds[0], &coordinator, NULL, request,
                                          &kind, &hash, &payload, &bytes, NULL, 0);
    free(payload);
    if (rc == DS4_DIST_RECV_REMOTE_ERROR) return 1;
    return rc == 0 && kind == DS4_DIST_RESULT_ACK && bytes == 0 && hash == result_hash ? 0 : -1;
}
#endif

static void dist_worker_job_free(ds4_dist_worker_job *job) {
    if (!job) return;
    free(job->payload);
    free(job);
}

static void dist_worker_job_queue_init(
        ds4_dist_worker_job_queue *q,
        ds4_dist_worker_state *state,
        ds4_dist_worker_upstream *upstream) {
    memset(q, 0, sizeof(*q));
    q->state = state;
    q->upstream = upstream;
    q->depth = dist_worker_prefetch_depth();
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->not_empty, NULL);
    pthread_cond_init(&q->not_full, NULL);
}

static void dist_worker_job_queue_clear_locked(ds4_dist_worker_job_queue *q) {
    ds4_dist_worker_job *it = q->head;
    q->head = NULL;
    q->tail = NULL;
    q->queued = 0;
    while (it) {
        ds4_dist_worker_job *next = it->next;
        dist_worker_job_free(it);
        it = next;
    }
}

static void dist_worker_job_queue_destroy(ds4_dist_worker_job_queue *q) {
    pthread_mutex_lock(&q->mu);
    dist_worker_job_queue_clear_locked(q);
    pthread_mutex_unlock(&q->mu);
    pthread_cond_destroy(&q->not_full);
    pthread_cond_destroy(&q->not_empty);
    pthread_mutex_destroy(&q->mu);
}

static void dist_worker_job_queue_finish(ds4_dist_worker_job_queue *q) {
    pthread_mutex_lock(&q->mu);
    q->closed = true;
    pthread_cond_broadcast(&q->not_empty);
    pthread_cond_broadcast(&q->not_full);
    pthread_mutex_unlock(&q->mu);
}

static void dist_worker_job_queue_cancel(ds4_dist_worker_job_queue *q) {
    pthread_mutex_lock(&q->mu);
    q->closed = true;
    q->canceled = true;
    dist_worker_job_queue_clear_locked(q);
    pthread_cond_broadcast(&q->not_empty);
    pthread_cond_broadcast(&q->not_full);
    pthread_mutex_unlock(&q->mu);
}

static bool dist_worker_job_queue_enqueue(
        ds4_dist_worker_job_queue *q,
        ds4_dist_worker_job *job) {
    pthread_mutex_lock(&q->mu);
    while (!q->closed && !q->canceled && q->queued >= q->depth) {
        pthread_cond_wait(&q->not_full, &q->mu);
    }
    if (q->closed || q->canceled) {
        pthread_mutex_unlock(&q->mu);
        return false;
    }
    if (q->tail) q->tail->next = job;
    else q->head = job;
    q->tail = job;
    q->queued++;
    pthread_cond_signal(&q->not_empty);
    pthread_mutex_unlock(&q->mu);
    return true;
}

static ds4_dist_worker_job *dist_worker_job_queue_pop(ds4_dist_worker_job_queue *q) {
    pthread_mutex_lock(&q->mu);
    while (!q->head && !q->closed && !q->canceled) {
        pthread_cond_wait(&q->not_empty, &q->mu);
    }
    if (q->canceled || !q->head) {
        pthread_mutex_unlock(&q->mu);
        return NULL;
    }
    ds4_dist_worker_job *job = q->head;
    q->head = job->next;
    if (!q->head) q->tail = NULL;
    q->queued--;
    job->next = NULL;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->mu);
    return job;
}

static void *dist_worker_prefetch_eval_main(void *arg) {
    ds4_dist_worker_job_queue *q = arg;
    for (;;) {
        ds4_dist_worker_job *job = dist_worker_job_queue_pop(q);
        if (!job) break;
        int rc = dist_worker_process_work_payload(q->state,
                                                  q->upstream,
                                                  job->payload,
                                                  job->bytes);
        dist_worker_job_free(job);
        if (rc <= 0) {
            pthread_mutex_lock(&q->mu);
            q->rc = rc == 0 ? 0 : 1;
            pthread_mutex_unlock(&q->mu);
            dist_worker_job_queue_cancel(q);
            shutdown(q->upstream->fd, SHUT_RDWR);
            break;
        }
    }
    return NULL;
}

static int dist_worker_read_loop_prefetch(ds4_dist_worker_state *state, int fd) {
    ds4_dist_worker_upstream upstream;
    dist_worker_upstream_init(&upstream, state, fd);

    ds4_dist_worker_job_queue queue;
    dist_worker_job_queue_init(&queue, state, &upstream);

    pthread_t eval_tid;
    if (pthread_create(&eval_tid, NULL, dist_worker_prefetch_eval_main, &queue) != 0) {
        dist_worker_job_queue_destroy(&queue);
        dist_worker_upstream_destroy(&upstream);
        return 1;
    }

    int loop_rc = 0;
    fprintf(stderr,
            "ds4: distributed worker: receive prefetch depth %u enabled\n",
            queue.depth);

    for (;;) {
        uint32_t type = 0, bytes = 0;
        char err[256];
        int rc = dist_read_frame_header(fd, &type, &bytes, err, sizeof(err));
        if (rc == 0) break;
        if (rc < 0) {
            fprintf(stderr, "ds4: distributed worker: protocol error: %s\n", err);
            loop_rc = 1;
            break;
        }
        if (type == DS4_DIST_MSG_ERROR) {
            char msg[512];
            uint32_t n = bytes < sizeof(msg) - 1u ? bytes : (uint32_t)sizeof(msg) - 1u;
            rc = dist_read_full(fd, msg, n);
            if (rc <= 0) {
                loop_rc = 1;
                break;
            }
            msg[n] = '\0';
            if (bytes > n) dist_discard_bytes(fd, bytes - n);
            fprintf(stderr, "ds4: distributed worker: coordinator error: %s\n", msg);
            loop_rc = 1;
            break;
        }
        if (type == DS4_DIST_MSG_WORK) {
            ds4_dist_worker_job *job = calloc(1, sizeof(*job));
            if (!job) {
                dist_discard_bytes(fd, bytes);
                dist_worker_upstream_send_work_error(&upstream, 0, "out of memory queueing distributed WORK");
                loop_rc = 1;
                break;
            }
            job->payload = malloc(bytes);
            job->bytes = bytes;
            if (!job->payload) {
                dist_worker_job_free(job);
                dist_discard_bytes(fd, bytes);
                dist_worker_upstream_send_work_error(&upstream, 0, "out of memory reading distributed WORK frame");
                loop_rc = 1;
                break;
            }
            rc = dist_read_full(fd, job->payload, bytes);
            if (rc <= 0) {
                dist_worker_job_free(job);
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            void *taken = job->payload;
            uint32_t taken_bytes = bytes;
            const int took = dist_bulk_take_hidden(&upstream, &taken, &taken_bytes);
            job->payload = taken;
            job->bytes = taken_bytes;
            if (took < 0) {
                dist_worker_job_free(job);
                loop_rc = 1;
                break;
            }
            if (!dist_worker_job_queue_enqueue(&queue, job)) {
                dist_worker_job_free(job);
                loop_rc = 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_BULK_ASK) {
            rc = dist_bulk_answer(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_ADDRS_ASK) {
            rc = dist_worker_handle_addrs_ask(&upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_SAVE_REQ) {
            rc = dist_worker_handle_snapshot_save(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_ORDERED_PROBE) {
            rc = dist_worker_handle_ordered_restore_probe(&upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        if (type == DS4_DIST_MSG_SNAPSHOT_LOAD_BEGIN) {
            rc = dist_worker_handle_snapshot_load(state, &upstream, bytes);
            if (rc <= 0) {
                loop_rc = rc == 0 ? 0 : 1;
                break;
            }
            continue;
        }
        rc = dist_discard_bytes(fd, bytes);
        if (rc <= 0) {
            loop_rc = rc == 0 ? 0 : 1;
            break;
        }
        pthread_mutex_lock(&upstream.write_mu);
        dist_send_error(fd, "unsupported distributed worker frame");
        pthread_mutex_unlock(&upstream.write_mu);
        fprintf(stderr, "ds4: distributed worker: rejected unsupported frame type %u\n", type);
        loop_rc = 1;
        break;
    }

    if (loop_rc == 0) dist_worker_job_queue_finish(&queue);
    else dist_worker_job_queue_cancel(&queue);
    pthread_join(eval_tid, NULL);
    if (loop_rc == 0 && queue.rc != 0) loop_rc = 1;
    dist_worker_job_queue_destroy(&queue);
    dist_worker_upstream_destroy(&upstream);
    return loop_rc;
}

static void *dist_worker_data_client_main(void *arg) {
    ds4_dist_data_client_ctx *ctx = arg;
    ds4_dist_worker_state *state = ctx->state;
    int fd = ctx->fd;
    char peer_host[NI_MAXHOST];
    char peer_port[NI_MAXSERV];
    snprintf(peer_host, sizeof(peer_host), "%s", ctx->peer_host);
    snprintf(peer_port, sizeof(peer_port), "%s", ctx->peer_port);
    free(ctx);

    int rc = getenv("DS4_DIST_DISABLE_WORKER_PREFETCH")
        ? dist_worker_read_loop(state, fd)
        : dist_worker_read_loop_prefetch(state, fd);
    if (rc != 0) {
        fprintf(stderr,
                "ds4: distributed worker: data connection %s:%s closed after error\n",
                peer_host,
                peer_port);
    }

    close(fd);
    return NULL;
}

static void *dist_worker_data_listener_main(void *arg) {
    ds4_dist_worker_state *state = arg;
    int listen_fd = state->listen_fd;
    for (;;) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof(ss);
        int fd = accept(listen_fd, (struct sockaddr *)&ss, &slen);
        if (fd < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "ds4: distributed worker: data accept failed: %s\n", strerror(errno));
            continue;
        }
        dist_set_socket_low_latency(fd);

        ds4_dist_data_client_ctx *ctx = calloc(1, sizeof(*ctx));
        if (!ctx) {
            fprintf(stderr, "ds4: distributed worker: out of memory accepting data connection\n");
            close(fd);
            continue;
        }
        ctx->state = state;
        ctx->fd = fd;
        if (getnameinfo((struct sockaddr *)&ss, slen,
                        ctx->peer_host, sizeof(ctx->peer_host),
                        ctx->peer_port, sizeof(ctx->peer_port),
                        NI_NUMERICHOST | NI_NUMERICSERV) != 0) {
            snprintf(ctx->peer_host, sizeof(ctx->peer_host), "unknown");
            snprintf(ctx->peer_port, sizeof(ctx->peer_port), "0");
        }

        pthread_t tid;
        if (pthread_create(&tid, NULL, dist_worker_data_client_main, ctx) != 0) {
            fprintf(stderr, "ds4: distributed worker: pthread_create failed for data connection\n");
            close(fd);
            free(ctx);
            continue;
        }
        pthread_detach(tid);
    }
    return NULL;
}

static int dist_run_worker(ds4_engine *engine, const ds4_dist_options *opt, int ctx_size) {
    char layer_end[32];
    if (opt->layers.has_output) snprintf(layer_end, sizeof(layer_end), "output");
    else snprintf(layer_end, sizeof(layer_end), "%u", opt->layers.end);

    ds4_gpu_pipeline_keepalive_start();
    char err[256];
    const char *listen_host = opt->listen_host;
    int requested_port = opt->listen_port > 0 ? opt->listen_port : 0;
    int listen_fd = dist_open_listener(listen_host, requested_port, err, sizeof(err));
    if (listen_fd < 0) {
        fprintf(stderr, "ds4: distributed worker: %s\n", err);
        return 1;
    }
    int listen_port_i = dist_listener_port(listen_fd);
    if (listen_port_i <= 0) {
        fprintf(stderr, "ds4: distributed worker: could not determine data listener port\n");
        close(listen_fd);
        return 1;
    }
    const uint32_t listen_port = (uint32_t)listen_port_i;

    ds4_dist_worker_state state;
    memset(&state, 0, sizeof(state));
    state.engine = engine;
    state.model_id = (uint32_t)ds4_engine_model_id(engine);
    state.layer_start = opt->layers.start;
    state.layer_end = dist_resolved_layer_end(opt, (uint32_t)ds4_engine_layer_count(engine));
    state.has_output = opt->layers.has_output;
    state.ctx_size = ctx_size;
    state.listen_fd = listen_fd;
    state.transport = opt->transport;
    state.rdma_device = opt->rdma_device;
    state.rdma_gid_index = opt->rdma_gid_index;
    state.rdma_gid_index_set = opt->rdma_gid_index_set;
    pthread_mutex_init(&state.mu, NULL);

    pthread_t data_tid;
    if (pthread_create(&data_tid, NULL, dist_worker_data_listener_main, &state) != 0) {
        fprintf(stderr, "ds4: distributed worker: pthread_create failed for data listener\n");
        close(listen_fd);
        return 1;
    }
    pthread_detach(data_tid);

    fprintf(stderr,
            "ds4: distributed worker: layers %u:%s model_id=%d data_listen=%s:%u connecting to coordinator %s:%d\n",
            opt->layers.start,
            layer_end,
            ds4_engine_model_id(engine),
            listen_host ? listen_host : "*",
            listen_port,
            opt->coordinator_host,
            opt->coordinator_port);

    ds4_status_move(DS4_STATUS_CONNECTING);
    const uint32_t kv_bits = ds4_hy4_kv_bits(state.model_id);
    uint32_t connect_attempt = 0;
    for (;;) {
        int fd = dist_connect_coordinator(opt->coordinator_host, opt->coordinator_port,
                                          (connect_attempt % 5u) == 4u, err, sizeof(err));
        if (fd < 0) {
            connect_attempt++;
            fprintf(stderr, "ds4: distributed worker: %s; retrying\n", err);
            dist_sleep_reconnect();
            continue;
        }
        connect_attempt = 0;

        char peer_host[NI_MAXHOST], peer_port[NI_MAXSERV];
        dist_peer_name(fd, peer_host, sizeof(peer_host), peer_port, sizeof(peer_port));
        {
            char addr[64];
            snprintf(addr, sizeof addr, "%s:%s", peer_host, peer_port);
            ds4_status_coordinator(addr);
        }
        fprintf(stderr, "ds4: distributed worker: connected to coordinator %s:%s\n", peer_host, peer_port);
        ds4_status_move(DS4_STATUS_AUTHENTICATING);

        uint8_t tok[32], nonce[DS4_LINK_NONCE];
        const int token = ds4_link_token(tok);
        memset(tok, 0, sizeof(tok));
        if (token < 0) {
            fprintf(stderr, "ds4: distributed worker: DS4_TP_TOKEN is not 64 hex digits\n");
            close(fd);
            return 1;
        }
        ds4_link_nonce(nonce);
        pthread_mutex_lock(&state.mu);
        memcpy(state.registration_nonce, nonce, sizeof(state.registration_nonce));
        state.registered = true;
        pthread_mutex_unlock(&state.mu);
        if (dist_send_hello(engine, opt, ctx_size, listen_port, fd, token == 1 ? 1u : 0u, nonce, kv_bits) != 0) {
            fprintf(stderr, "ds4: distributed worker: failed to send HELLO: %s\n", strerror(errno));
            close(fd);
            ds4_status_move(DS4_STATUS_CONNECTING);
            dist_sleep_reconnect();
            continue;
        }
        ds4_dist_hello_answer answer;
        err[0] = '\0';
        if (dist_read_full(fd, &answer, sizeof(answer)) <= 0 ||
            !ds4_link_prove(fd, "ds4 dist v1", "pipeline hello", token == 1 ? 1u : 0u, ntohl(answer.token_set),
                            1u, 0u, nonce, answer.nonce, err, sizeof(err))) {
            fprintf(stderr, "ds4: distributed worker: the coordinator %s:%s: %s; retrying\n", peer_host, peer_port,
                    err[0] ? err : "it did not answer the HELLO");
            close(fd);
            ds4_status_move(DS4_STATUS_CONNECTING);
            dist_sleep_reconnect();
            continue;
        }
        if (kv_bits && !dist_recv_hello_kv(fd, kv_bits, err, sizeof(err))) {
            fprintf(stderr, "ds4: distributed worker: the coordinator %s:%s: %s; retrying\n", peer_host, peer_port, err);
            close(fd);
            ds4_status_move(DS4_STATUS_CONNECTING);
            dist_sleep_reconnect();
            continue;
        }
        if (ds4_restore_diag_enabled() && ds4_engine_is_muse(engine) && ds4_restore_diag_admit())
            ds4_restore_diag_emit("\"kind\":\"workerRegister\",\"registrationTag\":\"%016llx\","
                                  "\"firstLayer\":%u,\"lastLayer\":%u",
                                  (unsigned long long)ds4_restore_diag_hash(nonce, sizeof(nonce)),
                                  state.layer_start, state.layer_end);
        ds4_status_move(DS4_STATUS_SERVING);

        int rc = getenv("DS4_DIST_DISABLE_WORKER_PREFETCH")
            ? dist_worker_read_loop(&state, fd)
            : dist_worker_read_loop_prefetch(&state, fd);
        close(fd);
        uint32_t dropped_sessions = dist_worker_clear_sessions(&state);
        if (dropped_sessions) {
            fprintf(stderr,
                    "ds4: distributed worker: cleared %u sessions after coordinator disconnect\n",
                    dropped_sessions);
        }
        fprintf(stderr, "ds4: distributed worker: coordinator disconnected%s; reconnecting\n",
                rc ? " after error" : "");
        ds4_status_move(DS4_STATUS_CONNECTING);
        dist_sleep_reconnect();
    }
}

static bool dist_parse_role(const char *s, ds4_distributed_role *out) {
    if (!s || !out) return false;
    if (!strcmp(s, "none")) {
        *out = DS4_DISTRIBUTED_NONE;
        return true;
    }
    if (!strcmp(s, "coordinator")) {
        *out = DS4_DISTRIBUTED_COORDINATOR;
        return true;
    }
    if (!strcmp(s, "worker")) {
        *out = DS4_DISTRIBUTED_WORKER;
        return true;
    }
    return false;
}

static bool dist_parse_u32_component(const char *p, size_t len, uint32_t *out) {
    if (!p || len == 0 || !out) return false;
    char buf[32];
    if (len >= sizeof(buf)) return false;
    memcpy(buf, p, len);
    buf[len] = '\0';

    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(buf, &end, 10);
    if (errno != 0 || end == buf || *end != '\0' || v > UINT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static bool dist_parse_layers(const char *s, ds4_distributed_layers *out, char *err, size_t errlen) {
    if (!s || !out) {
        if (errlen) snprintf(err, errlen, "missing layer range");
        return false;
    }

    const char *colon = strchr(s, ':');
    if (!colon || colon == s || colon[1] == '\0') {
        if (errlen) snprintf(err, errlen, "expected A:B or A:output");
        return false;
    }
    if (strchr(colon + 1, ':')) {
        if (errlen) snprintf(err, errlen, "layer range has too many ':' separators");
        return false;
    }

    ds4_distributed_layers parsed = {0};
    if (!dist_parse_u32_component(s, (size_t)(colon - s), &parsed.start)) {
        if (errlen) snprintf(err, errlen, "invalid start layer in %s", s);
        return false;
    }

    const char *end = colon + 1;
    if (!strcmp(end, "output")) {
        parsed.end = UINT32_MAX;
        parsed.has_output = true;
    } else {
        if (!dist_parse_u32_component(end, strlen(end), &parsed.end)) {
            if (errlen) snprintf(err, errlen, "invalid end layer in %s", s);
            return false;
        }
        if (parsed.end < parsed.start) {
            if (errlen) snprintf(err, errlen, "layer range end precedes start in %s", s);
            return false;
        }
    }

    parsed.set = true;
    *out = parsed;
    return true;
}

static const char *dist_cli_need_arg(
        int *index,
        int argc,
        char **argv,
        const char *arg,
        char *err,
        size_t errlen) {
    if (!index || !argv || *index + 1 >= argc) {
        if (errlen) snprintf(err, errlen, "%s requires an argument", arg);
        return NULL;
    }
    return argv[++*index];
}

static bool dist_cli_parse_port(const char *s, const char *arg, int *out, char *err, size_t errlen) {
    if (!s || !out) {
        if (errlen) snprintf(err, errlen, "%s requires a TCP port", arg);
        return false;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || s[0] == '\0' || *end != '\0' || v <= 0 || v > 65535) {
        if (errlen) snprintf(err, errlen, "invalid value for %s: %s", arg, s);
        return false;
    }
    *out = (int)v;
    return true;
}

bool ds4_dist_enabled(const ds4_dist_options *opt) {
    return opt && opt->role != DS4_DISTRIBUTED_NONE;
}

ds4_dist_options *ds4_dist_options_create(void) {
    return calloc(1, sizeof(ds4_dist_options));
}

void ds4_dist_options_free(ds4_dist_options *opt) {
    free(opt);
}

void ds4_dist_usage(FILE *fp) {
    fprintf(fp,
        "  --role ROLE\n"
        "      Distributed role: coordinator or worker.\n"
        "  --layers A:B\n"
        "      Inclusive distributed layer slice, e.g. 10:20 or 21:output.\n"
        "  --listen HOST PORT\n"
        "      Coordinator TCP listen address. Workers may later use it to force their data listener.\n"
        "  --coordinator HOST PORT\n"
        "      Coordinator TCP address for --role worker.\n"
        "  --dist-prefill-chunk N\n"
        "      Coordinator prefill pipeline chunk size. Default: session cap, normally 4096.\n"
        "      Non-default values are experimental and can change logits unless validated.\n"
        "  --dist-prefill-window N\n"
        "      Coordinator max end-to-end prefill chunks in flight. Default: workers+2, capped at 8.\n"
        "  --dist-activation-bits N\n"
        "      Coordinator hidden-state transport width: 32, 16, or 8. Default: 32.\n"
        "  --dist-replay-check\n"
        "      Coordinator diagnostic: reset and replay the prompt, then compare logits.\n"
        "  --dist-decode-profile\n"
        "      Per-token distributed decode timings on both sides, with a summary\n"
        "      every 64 tokens: the coordinator's slice, the wire, the stage's eval,\n"
        "      the head, and the server's loop between tokens.\n"
        "  --debug\n"
        "      Print coordinator route/debug logs. Workers keep their normal logs without this.\n"
    );
}

ds4_dist_cli_parse_result ds4_dist_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_dist_options *opt,
        char *err,
        size_t errlen) {
    if (!arg) return DS4_DIST_CLI_NOT_MATCHED;
    if (!strcmp(arg, "--role")) {
        const char *role = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!role) return DS4_DIST_CLI_ERROR;
        if (!opt || !dist_parse_role(role, &opt->role)) {
            if (errlen) snprintf(err, errlen,
                                 "invalid distributed role: %s (valid roles: none, coordinator, worker)",
                                 role);
            return DS4_DIST_CLI_ERROR;
        }
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--layers")) {
        const char *layers = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!layers) return DS4_DIST_CLI_ERROR;
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        if (!dist_parse_layers(layers, &opt->layers, err, errlen)) {
            char detail[160];
            if (errlen && err[0] != '\0') {
                snprintf(detail, sizeof(detail), "%s", err);
                snprintf(err, errlen, "invalid --layers %s: %s", layers, detail);
            }
            return DS4_DIST_CLI_ERROR;
        }
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--listen")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        if (opt->listen_host || opt->listen_port) {
            if (errlen) snprintf(err, errlen, "specify --listen only once");
            return DS4_DIST_CLI_ERROR;
        }
        const char *host = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!host) return DS4_DIST_CLI_ERROR;
        const char *port = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!port) return DS4_DIST_CLI_ERROR;
        if (!dist_cli_parse_port(port, arg, &opt->listen_port, err, errlen)) return DS4_DIST_CLI_ERROR;
        opt->listen_host = host;
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--coordinator")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        if (opt->coordinator_host || opt->coordinator_port) {
            if (errlen) snprintf(err, errlen, "specify --coordinator only once");
            return DS4_DIST_CLI_ERROR;
        }
        const char *host = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!host) return DS4_DIST_CLI_ERROR;
        const char *port = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!port) return DS4_DIST_CLI_ERROR;
        if (!dist_cli_parse_port(port, arg, &opt->coordinator_port, err, errlen)) return DS4_DIST_CLI_ERROR;
        opt->coordinator_host = host;
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--dist-prefill-chunk")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        const char *value = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_DIST_CLI_ERROR;
        if (!dist_parse_positive_u32(value, arg, &opt->prefill_chunk, err, errlen)) {
            return DS4_DIST_CLI_ERROR;
        }
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--dist-prefill-window")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        const char *value = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_DIST_CLI_ERROR;
        if (!dist_parse_positive_u32(value, arg, &opt->prefill_window, err, errlen)) {
            return DS4_DIST_CLI_ERROR;
        }
        if (opt->prefill_window > 64u) {
            if (errlen) snprintf(err, errlen, "%s must be <= 64", arg);
            return DS4_DIST_CLI_ERROR;
        }
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--dist-activation-bits")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        const char *value = dist_cli_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_DIST_CLI_ERROR;
        uint32_t bits = 0;
        if (!dist_parse_positive_u32(value, arg, &bits, err, errlen)) {
            return DS4_DIST_CLI_ERROR;
        }
        if (!dist_activation_bits_valid(bits)) {
            if (errlen) snprintf(err, errlen, "%s must be 32, 16, or 8", arg);
            return DS4_DIST_CLI_ERROR;
        }
        opt->activation_bits = bits;
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--dist-replay-check")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        opt->replay_check = true;
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--dist-decode-profile")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        opt->decode_profile = true;
        setenv("DS4_DIST_DECODE_PROFILE", "1", 1);
        return DS4_DIST_CLI_MATCHED;
    }
    if (!strcmp(arg, "--debug")) {
        if (!opt) {
            if (errlen) snprintf(err, errlen, "missing distributed options");
            return DS4_DIST_CLI_ERROR;
        }
        opt->debug = true;
        return DS4_DIST_CLI_MATCHED;
    }
    return DS4_DIST_CLI_NOT_MATCHED;
}

static int dist_validate_options(const ds4_dist_options *opt, char *err, size_t errlen) {
    if (!opt) {
        if (errlen) snprintf(err, errlen, "missing distributed options");
        return 1;
    }

    if (opt->role == DS4_DISTRIBUTED_NONE) {
        if (opt->layers.set || opt->listen_host || opt->listen_port ||
            opt->coordinator_host || opt->coordinator_port ||
            opt->prefill_chunk != 0 || opt->prefill_window != 0 ||
            opt->activation_bits != 0) {
            if (errlen) snprintf(err, errlen, "distributed options require --role coordinator or --role worker");
            return 1;
        }
        return 0;
    }

    if (!opt->layers.set) {
        if (errlen) snprintf(err, errlen, "--role %s requires --layers", dist_role_name(opt->role));
        return 1;
    }
    if (opt->prefill_window > 64u) {
        if (errlen) snprintf(err, errlen, "--dist-prefill-window must be <= 64");
        return 1;
    }
    if (opt->activation_bits != 0 && !dist_activation_bits_valid(opt->activation_bits)) {
        if (errlen) snprintf(err, errlen, "--dist-activation-bits must be 32, 16, or 8");
        return 1;
    }

    if (opt->role == DS4_DISTRIBUTED_COORDINATOR) {
        if (!opt->listen_host || opt->listen_port <= 0) {
            if (errlen) snprintf(err, errlen, "--role coordinator requires --listen HOST PORT");
            return 1;
        }
        if (opt->coordinator_host || opt->coordinator_port) {
            if (errlen) snprintf(err, errlen, "--role coordinator must not use --coordinator");
            return 1;
        }
        return 0;
    }

    if (opt->role == DS4_DISTRIBUTED_WORKER) {
        if (!opt->coordinator_host || opt->coordinator_port <= 0) {
            if (errlen) snprintf(err, errlen, "--role worker requires --coordinator HOST PORT");
            return 1;
        }
        if (opt->prefill_chunk != 0) {
            if (errlen) snprintf(err, errlen, "--dist-prefill-chunk requires --role coordinator");
            return 1;
        }
        if (opt->prefill_window != 0) {
            if (errlen) snprintf(err, errlen, "--dist-prefill-window requires --role coordinator");
            return 1;
        }
        if (opt->activation_bits != 0) {
            if (errlen) snprintf(err, errlen, "--dist-activation-bits requires --role coordinator");
            return 1;
        }
        return 0;
    }

    if (errlen) snprintf(err, errlen, "invalid distributed role");
    return 1;
}

int ds4_dist_prepare_engine_options(
        const ds4_dist_options *opt,
        ds4_engine_options *engine,
        char *err,
        size_t errlen) {
    if (dist_validate_options(opt, err, errlen) != 0) return 1;
    if (opt && opt->replay_check && opt->role != DS4_DISTRIBUTED_COORDINATOR) {
        if (errlen) snprintf(err, errlen, "--dist-replay-check requires --role coordinator");
        return 1;
    }
    if (engine && opt) {
        engine->distributed = *opt;
        if (ds4_dist_enabled(opt)) {
            engine->load_slice = true;
            engine->load_layer_start = opt->layers.start;
            engine->load_layer_end = opt->layers.has_output ? UINT32_MAX : opt->layers.end;
            engine->load_output = opt->layers.has_output;
        }
    }
    return 0;
}

static int dist_validate_layers_for_model(const ds4_dist_options *opt, uint32_t n_layers, char *err, size_t errlen) {
    if (!opt || opt->role == DS4_DISTRIBUTED_NONE || !opt->layers.set) return 0;
    if (n_layers == 0) {
        if (errlen) snprintf(err, errlen, "model reports no layers");
        return 1;
    }

    const uint32_t last = n_layers - 1u;
    if (opt->layers.start > last) {
        if (errlen) snprintf(err, errlen, "layer range starts past final model layer %u", last);
        return 1;
    }
    if (!opt->layers.has_output && opt->layers.end > last) {
        if (errlen) snprintf(err, errlen, "layer range ends past final model layer %u", last);
        return 1;
    }
    if (opt->role == DS4_DISTRIBUTED_COORDINATOR && opt->layers.start != 0) {
        if (errlen) snprintf(err, errlen, "coordinator layer range must start at layer 0");
        return 1;
    }
    return 0;
}

int ds4_dist_run(ds4_engine *engine, const ds4_dist_options *opt, const ds4_dist_generation_options *gen) {
    if (!engine || !opt) {
        fprintf(stderr, "ds4: distributed runtime requires an open engine and options\n");
        return 1;
    }
    char err[256];
    if (dist_validate_options(opt, err, sizeof(err)) != 0 ||
        dist_validate_layers_for_model(opt, (uint32_t)ds4_engine_layer_count(engine), err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: %s\n", err);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);

    if (opt->role == DS4_DISTRIBUTED_COORDINATOR) {
        return dist_run_coordinator(engine, opt, gen);
    }
    if (opt->role == DS4_DISTRIBUTED_WORKER) {
        return dist_run_worker(engine, opt, gen ? gen->ctx_size : 0);
    }

    fprintf(stderr, "ds4: distributed runtime requested without a distributed role\n");
    return 1;
}

#ifdef DS4_TEST_HOOKS
typedef struct {
    int fd;
    uint8_t *frame;
    uint32_t bytes;
} dist_test_reader;

static void *dist_test_read_main(void *arg) {
    dist_test_reader *r = arg;
    uint32_t type = 0;
    char err[96];
    if (dist_read_frame_header(r->fd, &type, &r->bytes, err, sizeof(err)) <= 0) return NULL;
    r->frame = malloc(r->bytes ? r->bytes : 1u);
    if (r->frame && r->bytes && dist_read_full(r->fd, r->frame, r->bytes) <= 0) {
        free(r->frame);
        r->frame = NULL;
    }
    return NULL;
}

typedef struct {
    ds4_dist_work_fixed work;
    float *hidden;
    uint32_t hidden_bytes;
    ds4_dist_route_plan plan;
} dist_test_work;

static bool dist_test_route_entry(ds4_dist_route_plan *plan, const char *host, uint32_t port,
                                  uint32_t layer_start, uint32_t layer_end) {
    ds4_dist_route_entry entry;
    memset(&entry, 0, sizeof(entry));
    snprintf(entry.host, sizeof(entry.host), "%s", host);
    entry.port = port;
    entry.layer_start = layer_start;
    entry.layer_end = layer_end;
    char err[64];
    plan->count++;
    return dist_route_plan_append_blob(plan, &entry, err, sizeof(err));
}

static bool dist_test_work_make(dist_test_work *t, uint32_t layer_start, uint32_t layer_end, uint32_t next_end,
                                const int *tokens, uint32_t n_tokens) {
    memset(t, 0, sizeof(*t));
    ds4_dist_work_fixed *w = &t->work;
    w->model_id = 7;
    dist_u64_to_halves(1, &w->session_hi, &w->session_lo);
    dist_u64_to_halves(9, &w->request_hi, &w->request_lo);
    dist_u64_to_halves(DS4_DIST_TOKEN_HASH_INIT, &w->prefix_hash_hi, &w->prefix_hash_lo);
    dist_u64_to_halves(dist_token_hash_update_span(DS4_DIST_TOKEN_HASH_INIT, tokens, n_tokens),
                       &w->result_hash_hi, &w->result_hash_lo);
    w->n_tokens = n_tokens;
    w->layer_start = layer_start;
    w->layer_end = layer_end;
    w->token_bytes = n_tokens * (uint32_t)sizeof(uint32_t);
    if (layer_start > 0) {
        const uint64_t values = (uint64_t)n_tokens * ds4_engine_hidden_f32_values(NULL);
        t->hidden_bytes = (uint32_t)(values * sizeof(float));
        t->hidden = malloc(t->hidden_bytes);
        if (!t->hidden) return false;
        for (uint64_t i = 0; i < values; i++) t->hidden[i] = (float)(i % 251u) * 0.125f;
        w->flags = DS4_DIST_WORK_F_INPUT_HC;
        w->input_hc_bits = 32u;
        w->input_hc_bytes = t->hidden_bytes;
    }
    char err[64];
    if (!dist_test_route_entry(&t->plan, "stage-a", 1, layer_start, layer_end) ||
        (next_end > layer_end && !dist_test_route_entry(&t->plan, "stage-b", 2, layer_end + 1u, next_end)) ||
        !dist_route_plan_append_return_upstream(&t->plan, err, sizeof(err)))
        return false;
    w->route_count = t->plan.count;
    w->route_bytes = t->plan.blob_bytes;
    return true;
}

static void dist_test_work_free(dist_test_work *t) {
    free(t->hidden);
    free(t->plan.blob);
}

static const ds4_family_ops *dist_test_family(bool image_spans) {
    static ds4_family_ops family;
    const ds4_family_ops *was = g_ds4_family;
    family = *was;
    family.stage.image_spans = image_spans;
    g_ds4_family = &family;
    return was;
}

uint8_t *ds4_dist_test_work_frame(uint32_t layer_start, uint32_t layer_end, uint32_t next_end,
                                  const int *tokens, uint32_t n_tokens,
                                  const ds4_vision_span *images, size_t image_count, uint32_t *bytes) {
    dist_test_work t;
    int fd[2];
    if (!dist_test_work_make(&t, layer_start, layer_end, next_end, tokens, n_tokens) ||
        socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
        dist_test_work_free(&t);
        return NULL;
    }
    dist_test_reader reader = {fd[1], NULL, 0};
    pthread_t tid;
    if (pthread_create(&tid, NULL, dist_test_read_main, &reader) == 0) {
        if (dist_send_work_frame(fd[0], NULL, &t.work, tokens, t.hidden, t.plan.blob,
                                 (ds4_dist_images){images, image_count}) != 0)
            shutdown(fd[0], SHUT_RDWR);
        pthread_join(tid, NULL);
    }
    close(fd[0]);
    close(fd[1]);
    dist_test_work_free(&t);
    *bytes = reader.bytes;
    return reader.frame;
}

int ds4_dist_test_split_images(const void *payload, uint32_t bytes, uint32_t ctx, uint32_t *body,
                               ds4_vision_span **spans, uint32_t *count, char *err, size_t errlen) {
    ds4_dist_work_fixed work;
    return dist_work_images_split(payload, bytes, ctx, &work, body, spans, count, err, errlen);
}

size_t ds4_dist_test_stage_images(bool family_spans, const ds4_vision_span *images, size_t image_count) {
    const ds4_family_ops *was = dist_test_family(family_spans);
    ds4_session *s = ds4_session_new_test_checkpoint(NULL, 0);
    ds4_session_sync_images_bind(s, images, image_count);
    const size_t sent = dist_stage_images(s).count;
    ds4_session_sync_images_bind(s, NULL, 0);
    ds4_session_free_test_checkpoint(s);
    g_ds4_family = was;
    return sent;
}

int ds4_dist_test_run_worker(const uint8_t *frame, uint32_t bytes, bool family_spans,
                         uint32_t layer_start, uint32_t layer_end,
                         char *msg, size_t msglen, size_t *bound_after) {
    const ds4_family_ops *was = dist_test_family(family_spans);
    ds4_engine *engine = ds4_engine_new_test_dummy();
    engine->vocab.n_vocab = 1000;
    ds4_dist_worker_state state;
    memset(&state, 0, sizeof(state));
    state.engine = engine;
    state.model_id = 7;
    state.layer_start = layer_start;
    state.layer_end = layer_end;
    state.ctx_size = 4096;
    state.listen_fd = -1;
    pthread_mutex_init(&state.mu, NULL);
    ds4_dist_worker_session entry;
    memset(&entry, 0, sizeof(entry));
    entry.session_id = 1;
    entry.session = ds4_session_new_test_checkpoint(NULL, 0);
    ds4_session_test_set_engine(entry.session, engine);
    state.sessions = &entry;
    state.session_count = 1;
    int status = -1;
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0) {
        ds4_dist_worker_upstream upstream;
        dist_worker_upstream_init(&upstream, &state, fd[0]);
        dist_test_reader reader = {fd[1], NULL, 0};
        if (dist_worker_process_work_payload(&state, &upstream, frame, bytes) > 0) dist_test_read_main(&reader);
        ds4_dist_result_fixed result;
        if (reader.frame && reader.bytes >= sizeof(result)) {
            memcpy(&result, reader.frame, sizeof(result));
            dist_result_from_wire(&result);
            const uint64_t at = sizeof(result) + (uint64_t)result.telemetry_bytes;
            const uint64_t n = at + result.payload_bytes <= reader.bytes ? result.payload_bytes : 0u;
            snprintf(msg, msglen, "%.*s", (int)(n < msglen ? n : msglen - 1u), (const char *)reader.frame + at);
            status = (int)result.status;
        }
        free(reader.frame);
        dist_worker_upstream_destroy(&upstream);
        close(fd[0]);
        close(fd[1]);
    }
    *bound_after = ds4_session_vision_identity_count(entry.session);
    ds4_session_free_test_checkpoint(entry.session);
    free(engine);
    pthread_mutex_destroy(&state.mu);
    g_ds4_family = was;
    return status;
}

uint8_t *ds4_dist_test_forward(const int *tokens, uint32_t n_tokens,
                               const ds4_vision_span *images, size_t image_count, uint32_t *bytes) {
    dist_test_work t;
    int fd[2];
    if (!dist_test_work_make(&t, 10, 20, 30, tokens, n_tokens) ||
        socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
        dist_test_work_free(&t);
        return NULL;
    }
    ds4_dist_worker_state state;
    memset(&state, 0, sizeof(state));
    state.layer_start = 10;
    state.layer_end = 20;
    ds4_dist_worker_upstream upstream;
    dist_worker_upstream_init(&upstream, &state, -1);
    ds4_dist_worker_forwarder *forwarder = calloc(1, sizeof(*forwarder));
    dist_test_reader reader = {fd[1], NULL, 0};
    if (forwarder) {
        forwarder->upstream = &upstream;
        snprintf(forwarder->host, sizeof(forwarder->host), "stage-b");
        forwarder->port = 2;
        forwarder->fd = fd[0];
        forwarder->pending_depth = 4;
        pthread_mutex_init(&forwarder->send_mu, NULL);
        pthread_mutex_init(&forwarder->queue_mu, NULL);
        pthread_cond_init(&forwarder->queue_not_full, NULL);
        upstream.forwarders = forwarder;
        ds4_dist_route_entry next;
        memset(&next, 0, sizeof(next));
        snprintf(next.host, sizeof(next.host), "stage-b");
        next.port = 2;
        next.layer_start = 21;
        next.layer_end = 30;
        const ds4_dist_telemetry_fixed telemetry = {0};
        pthread_t tid;
        if (pthread_create(&tid, NULL, dist_test_read_main, &reader) == 0) {
            if (dist_forward_work_to_next(&upstream, &next, &t.work, tokens, t.hidden, t.hidden_bytes, &telemetry,
                                          t.plan.blob, NULL, (ds4_dist_images){images, image_count}) != 1)
                shutdown(fd[0], SHUT_RDWR);
            pthread_join(tid, NULL);
        }
    } else {
        close(fd[0]);
    }
    dist_worker_upstream_destroy(&upstream);
    close(fd[1]);
    dist_test_work_free(&t);
    *bytes = reader.bytes;
    return reader.frame;
}

enum { DIST_TEST_STAGE_TAG = 0x7e57u, DIST_TEST_STAGE_STATE_BYTES = 40u };

static uint64_t dist_test_stage_layers_bytes(uint32_t layer_start, uint32_t layer_end, uint32_t rows) {
    return DIST_TEST_STAGE_STATE_BYTES + (uint64_t)(layer_end - layer_start + 1u) * rows * sizeof(uint32_t);
}

static const ds4_stage_payload_shape dist_test_stage_shape = {
    DIST_TEST_STAGE_TAG, DIST_TEST_STAGE_STATE_BYTES, dist_test_stage_layers_bytes, NULL, NULL,
};

static void dist_test_stage_ranges(ds4_dist_kv_shard_file *shards, const uint32_t *ends, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        shards[i].layer_start = i ? ends[i - 1] + 1u : 0;
        shards[i].layer_end = ends[i];
    }
}

int ds4_dist_test_stage_join(FILE **shard_fps, const uint32_t *ends, uint32_t count, uint32_t rows, FILE *out,
                             char *err, size_t errlen) {
    ds4_dist_kv_shard_file *shards = calloc(count, sizeof(shards[0]));
    if (!shards) return 1;
    dist_test_stage_ranges(shards, ends, count);
    for (uint32_t i = 0; i < count; i++) {
        shards[i].fp = shard_fps[i];
        shards[i].tensor_offset = (uint64_t)DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
        shards[i].tensor_bytes = dist_test_stage_layers_bytes(shards[i].layer_start, shards[i].layer_end, rows);
    }
    const int rc = dist_stage_write_layers(shards, count, dist_test_stage_shape.state_bytes, out, err, errlen);
    free(shards);
    return rc;
}

int ds4_dist_test_stage_split(FILE *in, uint64_t bytes, const uint32_t *ends, uint32_t count, uint32_t rows,
                              FILE **shard_fps, char *err, size_t errlen) {
    ds4_dist_kv_shard_file *shards = calloc(count, sizeof(shards[0]));
    if (!shards) return 1;
    dist_test_stage_ranges(shards, ends, count);
    const int rc = dist_stage_split_layers(in, &bytes, &dist_test_stage_shape, 0, 0, 0, rows, shards, count, err,
                                           errlen);
    for (uint32_t i = 0; i < count; i++) shard_fps[i] = shards[i].fp;
    free(shards);
    return rc;
}

void ds4_dist_test_settle_logits(float *logits, uint32_t vocab, bool unknown) {
    ds4_dist_save_parts parts = {.vocab = vocab, .logits = logits, .logits_unknown = unknown};
    dist_save_parts_settle_logits(NULL, &parts);
}

int ds4_dist_test_coordinator_session(int listen_port, uint32_t layer_end, uint32_t *local_start,
                                      uint32_t *local_end) {
    const ds4_distributed_options opt = {
        .role = DS4_DISTRIBUTED_COORDINATOR,
        .layers = {.start = 0, .end = layer_end, .set = true},
        .listen_host = "127.0.0.1",
        .listen_port = listen_port,
    };
    ds4_engine *engine = NULL;
    ds4_dist_session *d = ds4_session_test_hy4_coordinator(&opt, &engine);
    const int rc = d ? 0 : 1;
    if (d) {
        *local_start = d->route->state.local_start;
        *local_end = d->route->state.local_end;
    }
    ds4_dist_session_free(d);
    free(engine);
    return rc;
}

int ds4_dist_test_hello_kv(uint32_t model_id, uint32_t worker_bits, bool *accepted, bool *joined,
                            char *err, size_t errlen) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
    const ds4_dist_hello_fixed offer = {.model_id = model_id, .kv_bits = worker_bits};
    ds4_dist_hello_fixed received;
    int rc = 1;
    if (dist_write_hello(fds[1], offer, NULL) == 0 &&
        dist_recv_hello(fds[0], &received, NULL, 0, err, errlen) == 1 && received.model_id == model_id) {
        const uint32_t bits = ds4_hy4_kv_bits(model_id);
        *accepted = dist_accept_hello_kv(fds[0], bits, received.kv_bits, err, errlen);
        shutdown(fds[0], SHUT_WR);
        *joined = !worker_bits || dist_recv_hello_kv(fds[1], worker_bits, err, errlen);
        rc = 0;
    }
    close(fds[0]);
    close(fds[1]);
    return rc;
}

static ds4_vision_identity g_dist_test_bound[8];
static size_t g_dist_test_bound_count;
static size_t g_dist_test_bound_last;

static void dist_test_note_images(ds4_session *s, const ds4_vision_span *images, size_t count) {
    (void)s;
    g_dist_test_bound_last = count;
    if (!count) return;
    g_dist_test_bound_count = count;
    for (size_t i = 0; i < count && i < 8; i++) {
        g_dist_test_bound[i].token_start = images[i].token_start;
        g_dist_test_bound[i].token_count = images[i].embedding.token_count;
        memcpy(g_dist_test_bound[i].fingerprint, images[i].embedding.fingerprint,
               sizeof(g_dist_test_bound[i].fingerprint));
    }
}

static const ds4_family_ops *dist_test_replay_family(void) {
    static ds4_family_ops family;
    const ds4_family_ops *was = g_ds4_family;
    family = *was;
    family.stage.image_spans = true;
    family.session.sync_images = dist_test_note_images;
    g_ds4_family = &family;
    g_dist_test_bound_count = 0;
    g_dist_test_bound_last = 0;
    memset(g_dist_test_bound, 0, sizeof(g_dist_test_bound));
    return was;
}

static void dist_test_replay_report(ds4_session *s, ds4_vision_identity *bound, size_t *bound_count,
                                    size_t *bound_after, size_t *held_after) {
    *bound_count = g_dist_test_bound_count;
    memcpy(bound, g_dist_test_bound, (g_dist_test_bound_count < 8 ? g_dist_test_bound_count : 8) * sizeof(*bound));
    const ds4_vision_span *spans = NULL;
    *bound_after = ds4_session_stage_images(s, &spans) + g_dist_test_bound_last;
    *held_after = ds4_session_vision_identity_count(s);
}

typedef struct {
    const ds4_family_ops *was;
    ds4_engine *engine;
    ds4_session *session;
    ds4_tokens transcript;
} dist_test_replay;

static dist_test_replay dist_test_replay_begin(const int *tokens, int n_tokens, int next_token,
                                               const ds4_vision_span *held, size_t held_count,
                                               ds4_vision_replay_fn source, void *ud) {
    dist_test_replay t = {.was = dist_test_replay_family(), .engine = ds4_engine_new_test_dummy()};
    t.session = ds4_session_new_test_checkpoint(tokens, n_tokens);
    ds4_session_test_set_engine(t.session, t.engine);
    ds4_session_set_test_images(t.session, held, held_count);
    ds4_session_set_vision_replay(t.session, source, ud);
    dist_step_transcript(&t.transcript, ds4_session_tokens(t.session), (uint32_t)n_tokens, next_token);
    return t;
}

static void dist_test_replay_end(dist_test_replay *t) {
    ds4_tokens_free(&t->transcript);
    ds4_session_free_test_checkpoint(t->session);
    free(t->engine);
    g_ds4_family = t->was;
}

int ds4_dist_test_replay_images(const int *tokens, int n_tokens, int next_token, bool checkpoint_valid,
                                const ds4_vision_span *held, size_t held_count,
                                ds4_vision_replay_fn source, void *ud,
                                ds4_vision_identity *bound, size_t *bound_count, size_t *bound_after,
                                size_t *held_after, char *err, size_t errlen) {
    dist_test_replay t = dist_test_replay_begin(tokens, n_tokens, next_token, held, held_count, source, ud);
    ds4_session_test_set_checkpoint_valid(t.session, checkpoint_valid);
    ds4_dist_coordinator_state state;
    memset(&state, 0, sizeof(state));
    pthread_mutex_init(&state.mu, NULL);
    state.engine = t.engine;
    ds4_dist_worker_entry worker;
    memset(&worker, 0, sizeof(worker));
    worker.registration = 1;
    state.workers = &worker;
    ds4_dist_route_entry entry;
    memset(&entry, 0, sizeof(entry));
    entry.registration = 1;
    entry.fd = -1;
    ds4_dist_route_plan plan;
    memset(&plan, 0, sizeof(plan));
    plan.entry = &entry;
    plan.count = 1;
    uint64_t request_id = 1;
    float logits[1];
    err[0] = '\0';
    const int rc = dist_coordinator_rebuild_from_transcript(&state, t.session, &plan, &t.transcript, 0, 1, &request_id,
                                                            logits, NULL, false, err, errlen);
    pthread_mutex_destroy(&state.mu);
    dist_test_replay_report(t.session, bound, bound_count, bound_after, held_after);
    dist_test_replay_end(&t);
    return rc;
}

typedef struct {
    size_t bound_during;
} dist_test_reset_prefill;

static int dist_test_prefill_resets(void *ud, ds4_session *session, const ds4_tokens *transcript,
                                    char *err, size_t errlen) {
    (void)transcript;
    (void)err;
    (void)errlen;
    dist_test_reset_prefill *p = ud;
    const ds4_vision_span *spans = NULL;
    p->bound_during = ds4_session_stage_images(session, &spans);
    ds4_session_set_test_images(session, NULL, 0);
    ds4_session_test_set_checkpoint_valid(session, true);
    return 0;
}

int ds4_dist_test_replay_restores(const int *tokens, int n_tokens, int next_token,
                                  const ds4_vision_span *held, size_t held_count,
                                  ds4_vision_replay_fn source, void *ud,
                                  size_t *bound_during, ds4_vision_identity *restored, size_t *held_after,
                                  size_t *bound_after, char *err, size_t errlen) {
    dist_test_replay t = dist_test_replay_begin(tokens, n_tokens, next_token, held, held_count, source, ud);
    dist_test_reset_prefill prefill = {0};
    err[0] = '\0';
    const int rc = dist_replay_with_images(t.session, &t.transcript, dist_test_prefill_resets, &prefill, err, errlen);
    *bound_during = prefill.bound_during;
    size_t bound_count = 0;
    ds4_vision_identity bound[8];
    dist_test_replay_report(t.session, bound, &bound_count, bound_after, held_after);
    for (size_t i = 0; i < *held_after && i < 8; i++) ds4_session_vision_identity_at(t.session, i, &restored[i]);
    dist_test_replay_end(&t);
    return rc;
}

enum { DIST_TEST_FRONTEND_CTX = 64, DIST_TEST_FRONTEND_PROMPT = 8 };
static const ds4_vision_span *dist_test_frontend_held;

static bool dist_test_frontend_layer_bound(const ds4_layer_weights *layer, uint32_t il) {
    (void)layer;
    return il == 0;
}

static int dist_test_frontend_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx) {
    (void)e;
    s->prefill_cap = (uint32_t)ctx;
    s->logits = calloc(1, sizeof(*s->logits));
    if (!s->logits) { free(s); return 1; }
    *out = s;
    return 0;
}

static int dist_test_frontend_reset(ds4_session *s, char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    return 0;
}

static void dist_test_frontend_release(ds4_session *s) {
    (void)s;
}

static int dist_test_frontend_stage(ds4_session *s, const int *tokens, uint32_t rows, uint32_t pos,
                                    uint32_t lo, uint32_t hi, const float *in, float *out,
                                    bool has_logits, float *logits, char *err, size_t errlen) {
    (void)lo; (void)hi; (void)in; (void)has_logits; (void)logits;
    const ds4_vision_span *bound = NULL;
    const size_t count = ds4_session_stage_images(s, &bound);
    if (count != (pos == 0 ? 2u : 0u)) {
        snprintf(err, errlen, "unexpected image span count at stage position %u", pos);
        return 1;
    }
    for (size_t i = 0; i < count; i++) {
        const ds4_vision_span *held = &dist_test_frontend_held[i];
        const ds4_vision_embedding *a = &bound[i].embedding, *b = &held->embedding;
        const size_t bytes = (size_t)b->token_count * (size_t)ds4_engine_embd_dim(s->engine) * sizeof(float);
        if (bound[i].token_start != held->token_start || a->token_count != b->token_count ||
            a->width != b->width || a->height != b->height || a->layout != b->layout ||
            a->grid_width != b->grid_width || a->grid_height != b->grid_height ||
            memcmp(a->fingerprint, b->fingerprint, sizeof(a->fingerprint)) || !a->data ||
            (a->data == b->data) != (rows == DIST_TEST_FRONTEND_PROMPT) ||
            memcmp(a->data, b->data, bytes)) {
            snprintf(err, errlen, "image %zu had incorrect rows or ownership at prefill", i + 1);
            return 1;
        }
    }
    memset(out, 0, rows * ds4_engine_hidden_f32_values(s->engine) * sizeof(*out));
    ds4_session_slice_commit_timeline(s, tokens, rows);
    return 0;
}

static bool dist_test_frontend_work(int fd, uint32_t pos, uint32_t rows, float score, bool reply) {
    dist_test_reader reader = {.fd = fd};
    dist_test_read_main(&reader);
    if (!reader.frame) return false;
    ds4_dist_work_fixed work;
    ds4_vision_span *images = NULL;
    uint32_t body = 0, count = 0;
    char why[160];
    bool ok = reader.bytes >= sizeof(work) &&
        dist_work_images_split(reader.frame, reader.bytes, DIST_TEST_FRONTEND_CTX, &work,
                               &body, &images, &count, why, sizeof(why)) == 0 &&
        work.pos0 == pos && work.n_tokens == rows &&
        ((work.flags & DS4_DIST_WORK_F_RESET_SESSION) != 0) == (pos == 0) &&
        count == (pos == 0 ? 2u : 0u);
    for (uint32_t i = 0; ok && i < count; i++) {
        const ds4_vision_span *held = &dist_test_frontend_held[i];
        ok = images[i].token_start == held->token_start &&
             images[i].embedding.token_count == held->embedding.token_count &&
             images[i].embedding.grid_width == held->embedding.grid_width &&
             images[i].embedding.grid_height == held->embedding.grid_height;
    }
    free(images);
    free(reader.frame);
    if (!ok || !reply) return ok;
    return dist_send_work_result(fd, dist_u64_from_halves(work.request_hi, work.request_lo),
                                 dist_u64_from_halves(work.result_hash_hi, work.result_hash_lo),
                                 0, DS4_DIST_RESULT_LOGITS, 32u, NULL, 0, &score, sizeof(score)) == 1;
}

typedef struct {
    int primary, replacement;
    bool dropped_decode, replayed;
} dist_test_frontend_peer;

static void *dist_test_frontend_peer_main(void *ud) {
    dist_test_frontend_peer *p = ud;
    p->dropped_decode = dist_test_frontend_work(p->primary, 0, DIST_TEST_FRONTEND_PROMPT, 1, true) &&
                        dist_test_frontend_work(p->primary, DIST_TEST_FRONTEND_PROMPT, 1, 2, true) &&
                        dist_test_frontend_work(p->primary, DIST_TEST_FRONTEND_PROMPT + 1, 1, 0, false);
    shutdown(p->primary, SHUT_RDWR);
    p->replayed = p->dropped_decode &&
        dist_test_frontend_work(p->replacement, 0, DIST_TEST_FRONTEND_PROMPT + 2, 3, true);
    shutdown(p->replacement, SHUT_RDWR);
    return NULL;
}

static ds4_dist_worker_entry *dist_test_frontend_worker(int fd, uint32_t last, uint32_t port) {
    ds4_dist_worker_entry *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->fd = fd;
    w->layer_start = 1;
    w->layer_end = last;
    w->has_output = 1;
    w->listen_port = port;
    snprintf(w->peer_host, sizeof(w->peer_host), "127.0.0.1");
    return w;
}

int ds4_dist_test_frontend_replay(
    ds4_session *(*create)(ds4_engine *, int, ds4_vision_span *, size_t, void *),
    void *ud, char *err, size_t errlen) {
    const ds4_family_ops *was = g_ds4_family;
    ds4_family_ops family = *was;
    family.weights.layer_has_required = dist_test_frontend_layer_bound;
    family.session.create = dist_test_frontend_create;
    family.session.sync_images = NULL;
    family.stage.image_spans = true;
    family.stage.set_position = NULL;
    family.stage.reset = dist_test_frontend_reset;
    family.stage.eval = dist_test_frontend_stage;
    family.release = dist_test_frontend_release;
    g_ds4_family = &family;

    ds4_engine *engine = ds4_engine_new_test_dummy();
    ds4_tensor token_embd = {0};
    engine->backend = DS4_BACKEND_METAL;
    engine->metal_ready = true;
    engine->weights.token_embd = &token_embd;
    engine->vocab.n_vocab = 1;
    engine->vision_ready = true;
    engine->vision_image_token = 9;
    engine->distributed = (ds4_dist_options){.role = DS4_DISTRIBUTED_COORDINATOR,
        .layers = {.set = true}, .listen_host = "127.0.0.1", .listen_port = 1};

    ds4_dist_route route = {.engine = engine, .refs = 1, .listen_fd = -1, .request_id = 1,
        .state = {.engine = engine, .n_layers = (uint32_t)ds4_engine_layer_count(engine),
                  .ctx_size = DIST_TEST_FRONTEND_CTX, .prefill_chunk = DIST_TEST_FRONTEND_CTX,
                  .use_control_for_work = true, .activation_bits = 32u}};
    pthread_mutex_init(&route.state.mu, NULL);
    route.next = g_dist_routes;
    g_dist_routes = &route;
    int primary[2] = {-1, -1}, replacement[2] = {-1, -1};
    ds4_vision_span staged[] = {
        {.token_start = 1, .embedding = {.token_count = 2, .width = 32, .height = 16,
            .grid_width = 2, .grid_height = 1, .fingerprint = {0x5a}}},
        {.token_start = 4, .embedding = {.token_count = 3, .width = 16, .height = 48,
            .grid_width = 1, .grid_height = 3, .fingerprint = {0x6b}}},
    };
    ds4_vision_span held[2];
    ds4_session *s = NULL;
    int rc = 1;
    snprintf(err, errlen, "could not prepare the pipeline replay fixture");
    for (size_t i = 0; i < 2; i++) {
        const size_t n = (size_t)staged[i].embedding.token_count * (size_t)ds4_engine_embd_dim(engine);
        staged[i].embedding.data = malloc(n * sizeof(float));
        if (!staged[i].embedding.data) goto done;
        for (size_t j = 0; j < n; j++) staged[i].embedding.data[j] = (float)(j + 1 + i * n);
    }
    memcpy(held, staged, sizeof(held));
    dist_test_frontend_held = held;
    s = create(engine, DIST_TEST_FRONTEND_CTX, staged, 2, ud);
    if (!s || staged[0].embedding.data || staged[1].embedding.data) goto done;
    if (ds4_session_distributed_route_ready(s, err, errlen) != 0) goto done;

    if (socketpair(AF_UNIX, SOCK_STREAM, 0, primary) != 0 ||
        socketpair(AF_UNIX, SOCK_STREAM, 0, replacement) != 0) goto done;
    const struct timeval timeout = {.tv_sec = 5};
    if (setsockopt(primary[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
        setsockopt(replacement[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0) goto done;
    route.state.workers = dist_test_frontend_worker(primary[0], route.state.n_layers - 1u, 1);
    if (!route.state.workers) goto done;

    dist_test_frontend_peer peer = {.primary = primary[1], .replacement = replacement[1]};
    pthread_t thread;
    if (pthread_create(&thread, NULL, dist_test_frontend_peer_main, &peer) != 0) goto done;
    int tokens[] = {5, 9, 9, 6, 9, 9, 9, 7};
    ds4_tokens prompt = {.v = tokens, .len = DIST_TEST_FRONTEND_PROMPT};
    err[0] = '\0';
    if (ds4_session_sync_multimodal(s, &prompt, held, 2, err, errlen) == 0 && s->logits[0] == 1 &&
        ds4_session_eval(s, 10, err, errlen) == 0 && s->logits[0] == 2) {
        route.state.workers->next = dist_test_frontend_worker(replacement[0], route.state.n_layers - 1u, 2);
        if (route.state.workers->next && ds4_session_eval(s, 11, err, errlen) == 0 && s->logits[0] == 3 &&
            s->checkpoint.len == DIST_TEST_FRONTEND_PROMPT + 2 && s->checkpoint.v[s->checkpoint.len - 1] == 11 &&
            s->sync_image_count == 0 && ds4_session_vision_state_matches(s, held, 2)) rc = 0;
    }
    shutdown(primary[0], SHUT_RDWR);
    shutdown(replacement[0], SHUT_RDWR);
    pthread_join(thread, NULL);
    if (!peer.dropped_decode || !peer.replayed) rc = 1;
    if (rc && !err[0]) snprintf(err, errlen, "pipeline replay did not restore the post-decode image state");

done:
    ds4_session_free(s);
    for (size_t i = 0; i < 2; i++) ds4_vision_embedding_free(&staged[i].embedding);
    while (route.state.workers) {
        ds4_dist_worker_entry *w = route.state.workers;
        route.state.workers = w->next;
        free(w);
    }
    for (size_t i = 0; i < 2; i++) {
        if (primary[i] >= 0) close(primary[i]);
        if (replacement[i] >= 0) close(replacement[i]);
    }
    g_dist_routes = route.next;
    pthread_mutex_destroy(&route.state.mu);
    free(engine);
    dist_test_frontend_held = NULL;
    g_ds4_family = was;
    return rc;
}

void ds4_dist_test_route_hop_host(const char *w0_peer, const char *w0_hop_hosts,
                                  const char *w1_peer, const char *w1_hop_hosts,
                                  uint32_t hop_index, char *out, size_t outlen) {
    ds4_dist_worker_entry w0, w1;
    memset(&w0, 0, sizeof(w0));
    memset(&w1, 0, sizeof(w1));
    w0.fd = -1;
    w1.fd = -1;
    if (w0_peer) snprintf(w0.peer_host, sizeof(w0.peer_host), "%s", w0_peer);
    if (w0_hop_hosts) snprintf(w0.hop_hosts, sizeof(w0.hop_hosts), "%s", w0_hop_hosts);
    if (w1_peer) snprintf(w1.peer_host, sizeof(w1.peer_host), "%s", w1_peer);
    if (w1_hop_hosts) snprintf(w1.hop_hosts, sizeof(w1.hop_hosts), "%s", w1_hop_hosts);
    ds4_dist_worker_entry *path[2] = { &w0, &w1 };
    dist_route_hop_host(path, hop_index < 2u ? hop_index : 1u, out, outlen);
}

void ds4_dist_test_collect_local_hop_hosts(char *out, size_t outlen) {
    dist_collect_local_hop_hosts(out, outlen);
}

int ds4_dist_test_connect_hop_hosts(const char *hosts, int port, char *err, size_t errlen) {
    return dist_connect_hop_hosts(hosts, port, err, errlen);
}

typedef struct {
    int fd;
    int rc;
} dist_test_addrs_worker_ctx;

static void *dist_test_addrs_worker_main(void *arg) {
    dist_test_addrs_worker_ctx *ctx = arg;
    ds4_dist_worker_upstream upstream;
    memset(&upstream, 0, sizeof(upstream));
    upstream.fd = ctx->fd;
    pthread_mutex_init(&upstream.write_mu, NULL);
    uint32_t type = 0, bytes = 0;
    if (dist_read_frame_header(ctx->fd, &type, &bytes, NULL, 0) > 0 && type == DS4_DIST_MSG_ADDRS_ASK)
        ctx->rc = dist_worker_handle_addrs_ask(&upstream, bytes) > 0 ? 0 : -1;
    else
        ctx->rc = -1;
    pthread_mutex_destroy(&upstream.write_mu);
    return NULL;
}

int ds4_dist_test_addrs_exchange(const char *peer_host, char *out, size_t outlen, char *err, size_t errlen) {
    int fds[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1;
    dist_test_addrs_worker_ctx wctx = { .fd = fds[1], .rc = -1 };
    pthread_t tid;
    if (pthread_create(&tid, NULL, dist_test_addrs_worker_main, &wctx) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    const int rc = dist_coordinator_query_worker_addrs(fds[0], peer_host, out, outlen, err, errlen);
    pthread_join(tid, NULL);
    close(fds[0]);
    close(fds[1]);
    return (rc == 0 && wctx.rc == 0) ? 0 : -1;
}
#endif
