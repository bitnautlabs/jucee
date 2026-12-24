#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <net/if.h>
#include <ifaddrs.h>
#include <net/if_dl.h>
#include <net/route.h>
#include <stdarg.h>
#include <sys/uio.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "ds4_link_auth.h"
#include "ds4_tp.h"
#include "ds4_distributed.h"
#include "ds4_status.h"
#include "ds4_peer_socket.h"
#include "ds4_gpu.h"
#include "core/ds4_core_decode_follow.h"
#include "core/ds4_core_moe_exact.h"

#if (defined(__APPLE__) || defined(__linux__)) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>) && !defined(DS4_TP_NO_VERBS)
#include <infiniband/verbs.h>
#include <dlfcn.h>
#define DS4_TP_HAVE_VERBS 1
#endif
#endif

#define DS4_TP_MAGIC UINT32_C(0x44533454)
#define DS4_TP_MAX_CABLES 4u
#define DS4_TP_RDMA_MAX_MSG 16384
#define DS4_TP_BATCH_MAGIC UINT32_C(0x44533442)
#define DS4_TP_PROTOCOL_VERSION 67u
#define DS4_TP_HY4_PROTOCOL_VERSION 68u
#define DS4_TP_HY4_KV_F32 (UINT64_C(1) << 63)

#define DS4_TP_DEFAULT_TIMEOUT_SEC 300
#define DS4_TP_DEFAULT_GATE_TIMEOUT_MS 750
#define DS4_TP_BIG_GATE_GRACE_MS 8000u
#define DS4_TP_CHECKPOINT_WAIT_MS 10000u
#define DS4_TP_STATE_WAIT_MS 60000u

static double tp_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int ds4_tp_profile_enabled(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_TP_GATE_PROFILE") != NULL;
    return on;
}

void ds4_tp_profile_note(int kind, double ms) {
    static const char *const names[DS4_TP_PROF_KINDS] = {
        "leader release->eval send", "leader release->cycle send",
        "leader cycle ack wait", "worker release->eval read",
        "worker release->cycle read", "worker release->verify read",
        "worker command wait", "worker commit wait", "barrier decode re-arm",
        "barrier verify block", "barrier prefill window", "logits merge",
        "control ping", "qwen n-gram read", "worker verify snapshot",
        "block gate post recv", "block gate post send", "block gate peer wait",
    };
    static uint64_t count[DS4_TP_PROF_KINDS];
    static double sum[DS4_TP_PROF_KINDS], max[DS4_TP_PROF_KINDS];
    if (kind < 0 || kind >= DS4_TP_PROF_KINDS) return;
    count[kind]++;
    sum[kind] += ms;
    if (ms > max[kind]) max[kind] = ms;
    const uint64_t every = kind == DS4_TP_PROF_PING ? 16u : 64u;
    if (count[kind] % every == 0) {
        fprintf(stderr, "ds4-tp: tcp profile: %s: %llu, avg %.1f us, max %.1f us\n",
                names[kind], (unsigned long long)count[kind],
                sum[kind] * 1000.0 / (double)count[kind], max[kind] * 1000.0);
    }
}

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t bytes;
} ds4_tp_frame_header;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t role;
    uint32_t rdma_ok;
    uint64_t gguf_bytes;
    uint32_t model_id;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t quant_bits;
    uint32_t ctx_size;
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    uint32_t world;
    uint32_t rank;
    uint32_t debug_hash;
    uint64_t gate_slot_mask[DS4_TP_GATE_MASK_WORDS];
    uint32_t expert_shares[DS4_TP_SHARE_SLOTS];
    uint32_t prefill_expert_shares[DS4_TP_SHARE_SLOTS];
    uint32_t expert_slots[DS4_TP_SHARE_SLOTS];
    uint32_t dense_shares[DS4_TP_SHARE_SLOTS];
    uint32_t prefill_dense_shares[DS4_TP_SHARE_SLOTS];
    uint32_t prefill_rows_shares[DS4_TP_SHARE_SLOTS];
    uint64_t split_flags;
    uint32_t rdma_addr;
    uint32_t n_ports;
    uint32_t cable_cap;
    uint32_t ports[8];
    uint32_t bulk_msg;
    uint32_t gate_msg;
    uint32_t side_port;
    uint32_t token_set;
    uint32_t kernel_class;
    uint8_t  nonce[DS4_LINK_NONCE];
    uint32_t prefill_chunk;
} ds4_tp_hello_fixed;

typedef struct {
    uint32_t prefill_chunk;
    uint32_t kv_bits;
    uint64_t split_flags;
} ds4_tp_hello_schedule;


typedef struct {
    uint64_t slab_base;
    uint32_t rkey;
    uint32_t qpn;
    uint32_t psn;
    uint32_t mtu;
    uint16_t lid;
    uint8_t gid[16];
    uint8_t link_layer;
    uint8_t reliable;
} ds4_tp_rdma_info;

typedef struct {
    uint32_t magic;
    uint16_t layer;
    uint16_t gate;
    uint64_t seq;
} ds4_tp_gate_header;

#ifdef DS4_TP_HAVE_VERBS
typedef struct {
    void *handle;
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    int (*query_device)(struct ibv_context *, struct ibv_device_attr *);
    int (*query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
    int (*query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);
#ifdef __linux__
    int (*query_gid_ex)(struct ibv_context *, uint32_t, uint32_t,
                        struct ibv_gid_entry *, uint32_t, size_t);
#endif
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    int (*dereg_mr)(struct ibv_mr *);
    struct ibv_cq *(*create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
    int (*destroy_cq)(struct ibv_cq *);
    struct ibv_qp *(*create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
    int (*destroy_qp)(struct ibv_qp *);
    int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
    int (*query_qp)(struct ibv_qp *, struct ibv_qp_attr *, int, struct ibv_qp_init_attr *);
} ds4_tp_verbs_api;

#define DS4_TP_STRIPE_MIN_BYTES (40u * 1024u)
#define DS4_TP_RDMA_RECV_WINDOW 16
#define DS4_TP_RDMA_BULK_SLOTS 64
#define DS4_TP_RDMA_BULK_WR_TAG (UINT64_C(1) << 63)
#define DS4_TP_RDMA_BLOCK_WR_TAG (UINT64_C(1) << 61)

typedef struct {
    ds4_tp_verbs_api api;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    struct ibv_port_attr port;
    union ibv_gid gid;
    int gid_index;
    uint32_t max_inline;
    ds4_tp_rdma_info peer;
    uint32_t send_outstanding;
    uint64_t recv_done;
    uint64_t last_gate_seq;
    bool recv_window_active;
    int warm_failed;
    uint32_t setup_attempt;
    pthread_mutex_t post_lock;
    bool post_lock_ready;
    uint32_t recv_depth;
    uint32_t send_depth;
    struct ibv_sge *win_sge;
    struct ibv_recv_wr *win_rwr;
    struct ibv_send_wr *win_swr;
    bool block_active;
    bool block_rolling;
    bool block_persist;
    bool block_idle;
    uint32_t block_epoch;
    uint32_t block_cables;
    uint32_t block_rows;
    uint32_t block_rows_form;
    uint32_t block_last_messages;
    uint64_t block_posted_messages;
    uint64_t block_current_base;
    uint32_t *block_slots;
    uint32_t block_slots_cap;
    uint32_t *block_slot_rows;
    uint32_t block_slot_rows_cap;
    bool block_has_slot_rows;
    uint32_t block_current_rows;
    uint32_t block_layers;
    uint32_t block_posted;
    uint32_t block_current;
    uint64_t block_recv_done;
    uint64_t block_want_recv;
    uint32_t block_range_sent;
    uint32_t block_sent;
    uint8_t *batch_stage;
    uint64_t batch_stage_bytes;
    uint64_t batch_stage_stride;
    struct ibv_mr *batch_stage_mr;
    uint64_t block_rolling_bytes;
    uint64_t block_rolling_msg;
    uint32_t block_rolling_msgs;
    uint32_t block_rolling_epoch;
    uint32_t block_rolling_slot;
    uint32_t block_rolling_cur_slot;
} ds4_tp_rdma;
#endif

typedef struct {
    ds4_tp_batch_item items[2 * DS4_TP_BATCH_MAX_ROWS];
    ds4_tp_batch_item *wide_items;
    uint32_t wide_cap;
    uint32_t count;
    uint32_t first_count;
    uint32_t first_exec;
    uint32_t second_exec;
    uint32_t at;
    bool cached_step;
} ds4_tp_native_batch;

typedef struct {
    uint64_t session_ids[2 * DS4_TP_BATCH_MAX_ROWS];
    uint64_t *wide_ids;
    uint32_t wide_cap;
    uint32_t count;
    uint32_t first_count;
    uint32_t first_exec;
    uint32_t second_exec;
    uint32_t split_epoch;
    bool staged;
    bool valid;
} ds4_tp_native_cache;

struct ds4_tp {
    ds4_tp_options opt;
    int rank;
    uint32_t debug_hash;
    uint32_t payload_i64;
    uint32_t compact_dim;
    uint64_t ffn_bytes;
    int control_fd;
    int data_fd;
    int side_lfd;
    int reconnect_lfd;
    uint32_t reconnect_epoch;
    int pending_reconnect_ctrl[8];
    int pending_reconnect_data[8];
    struct ds4_tp *root;
    int stop_requested;
    uint32_t side_port;
    bool side_serving;
    struct tp_side_hub *side_hub;
    bool rdma_active;
    bool mesh;
    bool shares_machine;
    int mesh_fd[8];
    bool mesh_owned[8];
    struct ds4_tp *mesh_link[8];
    int self_rank;
    int peer_rank;
    bool peer_rdma_ok;
    uint32_t link_index;
    char rdma_device_name[64];
    int sched_kind;
    ds4_tp_sched sched;
    uint8_t *sched_buf;
    uint64_t sched_buf_bytes;
    uint32_t peer_ctx;
    struct {
        char iface[IF_NAMESIZE];
        uint32_t addr;
    } rdma_ports[8];
    int n_rdma_ports;
    char rdma_ifaces[128];
    uint32_t rdma_addr;
    uint32_t peer_rdma_addr;
    uint32_t world;
    uint32_t n_peers;
    struct ds4_tp **peers;
    uint32_t peer_region;
    uint32_t n_layer;
    uint32_t n_embd;
    uint64_t vec_bytes;
    uint32_t n_slots;
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    uint64_t gate_slot_mask[DS4_TP_GATE_MASK_WORDS];
    bool has_select;
    bool select_is_allreduce;
    uint8_t *slab;
    uint64_t slab_bytes;
    uint64_t out_off;
    uint64_t in_off;
    uint64_t in_flags_off;
    uint64_t token_off;
    uint64_t out_flags_off;
    uint64_t gpu_flags_off;
    uint64_t batch_out_off;
    uint64_t batch_in_off;
    uint64_t timeout_sec;
    uint64_t gate_timeout_ms;
    atomic_bool failed;
    atomic_bool batch_decode_active;
    uint64_t sync_checkpoint_seq;
    bool checkpoint_ahead;
    struct { uint64_t seq; uint32_t point; int32_t current, total; uint32_t cancelled; } checkpoint_peer;
    atomic_uint split_epoch;
    ds4_tp_before_pass_fn before_pass;
    void *before_pass_ud;
    ds4_tp_native_batch native_batch;
    ds4_tp_native_cache native_cache;
    uint32_t peer_ports[8];
    uint32_t n_peer_ports;
    uint32_t cable_cap;
    uint32_t bulk_msg;
    uint32_t gate_msg;
    struct { uint32_t mine, peer; } cable_pair[DS4_TP_MAX_CABLES];
    uint32_t n_cable_pairs;
    uint64_t cable_bytes[DS4_TP_MAX_CABLES];
    uint64_t link_seq;
#ifdef DS4_TP_HAVE_VERBS
    ds4_tp_rdma rdma;
    ds4_tp_rdma cable[DS4_TP_MAX_CABLES - 1u];
    uint32_t n_cables;
    uint32_t cable_peer_addr[DS4_TP_MAX_CABLES];
    uint32_t cable_orig_idx[DS4_TP_MAX_CABLES];
#endif
};

#define TP_SAY(prefix, ...) \
    do { fprintf(stderr, "%s: ", (prefix) ? (prefix) : "ds4-tp"); \
         fprintf(stderr, __VA_ARGS__); } while (0)

static uint32_t tp_bulk_msg_wanted(void) {
    const char *v = getenv("DS4_TP_RDMA_BULK_MSG");
    long n = v && v[0] ? strtol(v, NULL, 10) : 262144;
    if (n <= 0) return 0;
    if (n < 16384) n = 16384;
    if (n > 4194304) n = 4194304;
    return (uint32_t)(n / 4096 * 4096);
}

static uint32_t tp_gate_msg_wanted(void) {
    const char *v = getenv("DS4_TP_RDMA_GATE_MSG");
    long n = v && v[0] ? strtol(v, NULL, 10) : 262144;
    if (n <= 0) return 0;
    if (n < 16384) n = 16384;
    if (n > 262144) n = 262144;
    return (uint32_t)(n / 4096 * 4096);
}

static uint32_t tp_msg_agreed(uint32_t mine, uint32_t theirs) {
    return mine && theirs ? (mine < theirs ? mine : theirs) : DS4_TP_RDMA_MAX_MSG;
}

#ifdef DS4_TP_HAVE_VERBS
static uint32_t tp_rdma_queue_frames(void) {
    const char *v = getenv("DS4_TP_RDMA_QUEUE_FRAMES");
    const long n = v && v[0] ? strtol(v, NULL, 10) : 4095;
    return n >= 64 && n <= 4095 ? (uint32_t)n : 4095u;
}
#endif

static uint32_t tp_cable_cap(void) {
    const char *v = getenv("DS4_TP_CABLES");
    const long n = v && v[0] ? strtol(v, NULL, 10) : 0;
    return n > 0 && n <= (long)DS4_TP_MAX_CABLES ? (uint32_t)n : 0u;
}

static double tp_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint64_t tp_big_gate_wait_ms(const ds4_tp *tp);
static ds4_tp *tp_leader_link(ds4_tp *tp, uint32_t k);

static void tp_set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static int tp_write_full(int fd, const void *buf, size_t len) {
    const char *p = buf;
    while (len) {
#ifdef MSG_NOSIGNAL
        ssize_t w = send(fd, p, len, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, p, len, 0);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        p += w;
        len -= (size_t)w;
    }
    return 1;
}

static int tp_read_full(int fd, void *buf, size_t len) {
    char *p = buf;
    while (len) {
        ssize_t r = read(fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        p += r;
        len -= (size_t)r;
    }
    return 1;
}

#define TP_STATE_PIECE ((uint64_t)1 << 30)
static int tp_write_state_bytes(int fd, const uint8_t *p, uint64_t n) {
    while (n) {
        const size_t k = (size_t)(n < TP_STATE_PIECE ? n : TP_STATE_PIECE);
        if (!tp_write_full(fd, p, k)) return 0;
        p += k;
        n -= k;
    }
    return 1;
}

static int tp_read_state_bytes(int fd, uint8_t *p, uint64_t n) {
    while (n) {
        const size_t k = (size_t)(n < TP_STATE_PIECE ? n : TP_STATE_PIECE);
        if (!tp_read_full(fd, p, k)) return 0;
        p += k;
        n -= k;
    }
    return 1;
}

static int tp_skip_state_bytes(int fd, uint64_t n) {
    uint8_t buf[65536];
    while (n) {
        const size_t k = (size_t)(n < sizeof(buf) ? n : sizeof(buf));
        if (!tp_read_full(fd, buf, k)) return 0;
        n -= k;
    }
    return 1;
}

static void tp_socket_tune(int fd) {
    int one = 1;
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ds4_peer_socket_watch(fd);
    int sz = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));
}

static int tp_connect_within(int fd, const struct sockaddr *addr, socklen_t len, int timeout_ms);

static int tp_side_listen(int control_fd) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    if (control_fd < 0 || getsockname(control_fd, (struct sockaddr *)&ss, &len) != 0) return -1;
    if (ss.ss_family == AF_INET) ((struct sockaddr_in *)&ss)->sin_port = 0;
    else if (ss.ss_family == AF_INET6) ((struct sockaddr_in6 *)&ss)->sin6_port = 0;
    else return -1;
    const int fd = socket(ss.ss_family, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (bind(fd, (struct sockaddr *)&ss, len) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return -1;
    }
    const int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    return fd;
}

static uint32_t tp_bound_port(int fd) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    if (getsockname(fd, (struct sockaddr *)&ss, &len) != 0) return 0;
    if (ss.ss_family == AF_INET) return ntohs(((struct sockaddr_in *)&ss)->sin_port);
    if (ss.ss_family == AF_INET6) return ntohs(((struct sockaddr_in6 *)&ss)->sin6_port);
    return 0;
}

enum { TP_SIDE_CONNS_CAP = 16 };

typedef struct tp_side_hub {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int active;
    int conns[TP_SIDE_CONNS_CAP];
    size_t n_conns;
    bool stopping;
} tp_side_hub;

typedef struct {
    int fd;
    ds4_tp_side_fn fn;
    void *ctx;
    tp_side_hub *hub;
} tp_side_job;

static void tp_side_hub_remove_conn_locked(tp_side_hub *hub, int fd) {
    for (size_t i = 0; i < hub->n_conns; i++) {
        if (hub->conns[i] == fd) {
            hub->conns[i] = hub->conns[--hub->n_conns];
            return;
        }
    }
}

static void tp_side_hub_thread_done(tp_side_hub *hub) {
    if (!hub) return;
    pthread_mutex_lock(&hub->mu);
    hub->active--;
    pthread_cond_broadcast(&hub->cv);
    pthread_mutex_unlock(&hub->mu);
}

static void *tp_side_conn_thread(void *arg) {
    tp_side_job job = *(tp_side_job *)arg;
    free(arg);
    tp_socket_tune(job.fd);
    if (ds4_link_side_challenge(job.fd))
        job.fn(job.fd, job.ctx);
    if (job.hub) {
        pthread_mutex_lock(&job.hub->mu);
        tp_side_hub_remove_conn_locked(job.hub, job.fd);
        pthread_mutex_unlock(&job.hub->mu);
    }
    close(job.fd);
    tp_side_hub_thread_done(job.hub);
    return NULL;
}

static void *tp_side_accept_thread(void *arg) {
    tp_side_job listener = *(tp_side_job *)arg;
    free(arg);
    tp_side_hub *hub = listener.hub;
    for (;;) {
        if (hub) {
            pthread_mutex_lock(&hub->mu);
            const bool stop = hub->stopping;
            pthread_mutex_unlock(&hub->mu);
            if (stop) break;
        }
        struct pollfd pfd = {.fd = listener.fd, .events = POLLIN};
        const int pr = poll(&pfd, 1, 50);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfd.revents & (POLLERR | POLLNVAL | POLLHUP)) break;
        const int fd = accept(listener.fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR || errno == ECONNABORTED || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            break;
        }
        const int cfl = fcntl(fd, F_GETFL, 0);
        if (cfl >= 0 && (cfl & O_NONBLOCK)) (void)fcntl(fd, F_SETFL, cfl & ~O_NONBLOCK);
        tp_side_job *job = malloc(sizeof(*job));
        pthread_t t;
        if (!job) { close(fd); continue; }
        bool accepted = true;
        if (hub) {
            pthread_mutex_lock(&hub->mu);
            if (hub->stopping || hub->n_conns >= TP_SIDE_CONNS_CAP) {
                accepted = false;
            } else {
                hub->active++;
                hub->conns[hub->n_conns++] = fd;
            }
            pthread_mutex_unlock(&hub->mu);
        }
        if (!accepted) {
            free(job);
            close(fd);
            if (hub) {
                pthread_mutex_lock(&hub->mu);
                const bool stop = hub->stopping;
                pthread_mutex_unlock(&hub->mu);
                if (stop) break;
            }
            continue;
        }
        *job = (tp_side_job){fd, listener.fn, listener.ctx, hub};
        if (pthread_create(&t, NULL, tp_side_conn_thread, job) != 0) {
            if (hub) {
                pthread_mutex_lock(&hub->mu);
                tp_side_hub_remove_conn_locked(hub, fd);
                hub->active--;
                pthread_cond_broadcast(&hub->cv);
                pthread_mutex_unlock(&hub->mu);
            }
            free(job);
            close(fd);
            continue;
        }
        pthread_detach(t);
    }
    tp_side_hub_thread_done(hub);
    return NULL;
}

static void tp_side_stop_link(ds4_tp *link) {
    if (!link) return;
    tp_side_hub *hub = link->side_hub;
    if (hub) {
        pthread_mutex_lock(&hub->mu);
        hub->stopping = true;
        if (link->side_lfd >= 0) (void)shutdown(link->side_lfd, SHUT_RDWR);
        for (size_t i = 0; i < hub->n_conns; i++)
            (void)shutdown(hub->conns[i], SHUT_RDWR);
        while (hub->active > 0)
            pthread_cond_wait(&hub->cv, &hub->mu);
        pthread_mutex_unlock(&hub->mu);
        pthread_cond_destroy(&hub->cv);
        pthread_mutex_destroy(&hub->mu);
        free(hub);
        link->side_hub = NULL;
    }
    link->side_serving = false;
    if (link->side_lfd >= 0) {
        close(link->side_lfd);
        link->side_lfd = -1;
    }
}

void ds4_tp_side_stop(ds4_tp *tp) {
    if (!tp) return;
    for (uint32_t i = 0; i <= tp->n_peers; i++) {
        ds4_tp *link = i ? tp->peers[i - 1u] : tp;
        tp_side_stop_link(link);
    }
    for (uint32_t r = 1; r < 8u; r++) {
        if (tp->mesh_link[r]) tp_side_stop_link(tp->mesh_link[r]);
    }
}

static int tp_side_serve_link(ds4_tp *tp, ds4_tp *link, ds4_tp_side_fn fn, void *ctx) {
    if (!link || link->side_serving) return 1;
    if (link->side_lfd < 0) { ds4_tp_side_stop(tp); return 0; }
    tp_side_hub *hub = calloc(1, sizeof(*hub));
    tp_side_job *job = malloc(sizeof(*job));
    pthread_t t;
    if (!hub || !job) { free(hub); free(job); ds4_tp_side_stop(tp); return 0; }
    pthread_mutex_init(&hub->mu, NULL);
    pthread_cond_init(&hub->cv, NULL);
    hub->active = 1;
    *job = (tp_side_job){link->side_lfd, fn, ctx, hub};
    if (pthread_create(&t, NULL, tp_side_accept_thread, job) != 0) {
        pthread_cond_destroy(&hub->cv);
        pthread_mutex_destroy(&hub->mu);
        free(hub);
        free(job);
        ds4_tp_side_stop(tp);
        return 0;
    }
    pthread_detach(t);
    link->side_hub = hub;
    link->side_serving = true;
    return 1;
}

int ds4_tp_side_serve(ds4_tp *tp, ds4_tp_side_fn fn, void *ctx) {
    if (!tp || !fn) return 0;
    unsigned served = 0;
    for (uint32_t i = 0; i <= tp->n_peers; i++) {
        ds4_tp *link = i ? tp->peers[i - 1u] : tp;
        if (!link || (i == 0 && link->control_fd < 0 && link->side_lfd < 0)) continue;
        if (!tp_side_serve_link(tp, link, fn, ctx)) return 0;
        served++;
    }
    for (uint32_t r = 1; r < 8u; r++) {
        if (!tp->mesh_link[r]) continue;
        if (!tp_side_serve_link(tp, tp->mesh_link[r], fn, ctx)) return 0;
        served++;
    }
    return served > 0 ? 1 : 0;
}

static int tp_side_connect_link(ds4_tp *link, const char *who, char *err, size_t errlen) {
    if (!link || !link->side_port) {
        tp_set_err(err, errlen, "tp side channel: %s named no side port (protocol %u)",
                   who, DS4_TP_PROTOCOL_VERSION);
        return -1;
    }
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    if (getpeername(link->control_fd, (struct sockaddr *)&ss, &len) != 0) {
        tp_set_err(err, errlen, "tp side channel: the control socket's peer: %s", strerror(errno));
        return -1;
    }
    if (ss.ss_family == AF_INET) ((struct sockaddr_in *)&ss)->sin_port = htons((uint16_t)link->side_port);
    else if (ss.ss_family == AF_INET6) ((struct sockaddr_in6 *)&ss)->sin6_port = htons((uint16_t)link->side_port);
    struct sockaddr_storage local_ss;
    socklen_t local_len = sizeof(local_ss);
    unsigned bound_if = 0u;
    const bool have_local = getsockname(link->control_fd, (struct sockaddr *)&local_ss, &local_len) == 0;
    if (have_local && local_ss.ss_family == AF_INET) {
        const uint32_t local_ip = ((const struct sockaddr_in *)&local_ss)->sin_addr.s_addr;
        if (local_ip != 0u && (ntohl(local_ip) >> 24) != 127u) {
            struct ifaddrs *ifs = NULL;
            if (getifaddrs(&ifs) == 0) {
                for (const struct ifaddrs *ifa = ifs; ifa && !bound_if; ifa = ifa->ifa_next) {
                    if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET || !ifa->ifa_name) continue;
                    if (((const struct sockaddr_in *)ifa->ifa_addr)->sin_addr.s_addr == local_ip)
                        bound_if = if_nametoindex(ifa->ifa_name);
                }
                freeifaddrs(ifs);
            }
        }
    }
    const int fd = socket(ss.ss_family, SOCK_STREAM, 0);
    if (fd >= 0) {
#ifdef IP_BOUND_IF
        if (bound_if != 0u && ss.ss_family == AF_INET)
            (void)setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &bound_if, sizeof(bound_if));
#endif
        if (have_local && local_ss.ss_family == AF_INET && ss.ss_family == AF_INET) {
            const uint32_t local_ip = ((const struct sockaddr_in *)&local_ss)->sin_addr.s_addr;
            if (local_ip != 0u && (ntohl(local_ip) >> 24) != 127u) {
                ((struct sockaddr_in *)&local_ss)->sin_port = 0;
                (void)bind(fd, (const struct sockaddr *)&local_ss, local_len);
            }
        }
    }
    if (fd < 0 || !tp_connect_within(fd, (struct sockaddr *)&ss, len, 5000)) {
        tp_set_err(err, errlen, "tp side channel: dialling %s's port %u: %s", who, link->side_port,
                   strerror(errno));
        if (fd >= 0) close(fd);
        return -1;
    }
    tp_socket_tune(fd);
    if (!ds4_link_side_answer(fd)) {
        tp_set_err(err, errlen, "tp side channel: %s's nonce was not answered with this run's token", who);
        close(fd);
        return -1;
    }
    return fd;
}

int ds4_tp_side_connect(ds4_tp *tp, char *err, size_t errlen) {
    if (!tp || tp->opt.role != DS4_TP_WORKER) {
        tp_set_err(err, errlen, "tp side channel: the leader named no side port (protocol %u)",
                   DS4_TP_PROTOCOL_VERSION);
        return -1;
    }
    return tp_side_connect_link(tp, "the leader", err, errlen);
}

int ds4_tp_side_connect_peer(ds4_tp *tp, uint32_t peer_rank, char *err, size_t errlen) {
    if (!tp) {
        tp_set_err(err, errlen, "tp side channel: no tensor-parallel context");
        return -1;
    }
    if (peer_rank == (uint32_t)tp->rank) {
        tp_set_err(err, errlen, "tp side channel: rank %u cannot dial itself", peer_rank);
        return -1;
    }
    if (peer_rank == 0u) return ds4_tp_side_connect(tp, err, errlen);
    if (tp->opt.role == DS4_TP_WORKER) {
        ds4_tp *mlink = peer_rank < 8u ? tp->mesh_link[peer_rank] : NULL;
        if (!mlink) {
            tp_set_err(err, errlen, "tp side channel: worker rank %d has no mesh link to rank %u",
                       tp->rank, peer_rank);
            return -1;
        }
        return tp_side_connect_link(mlink, "the peer", err, errlen);
    }
    ds4_tp *link = peer_rank == 1u ? tp
                 : (peer_rank - 2u < tp->n_peers ? tp->peers[peer_rank - 2u] : NULL);
    return tp_side_connect_link(link, "the peer", err, errlen);
}

int ds4_tp_side_write(int fd, const void *buf, size_t len) { return tp_write_full(fd, buf, len); }
int ds4_tp_side_read(int fd, void *buf, size_t len) { return tp_read_full(fd, buf, len); }

static int tp_socket_set_gate_timeout(int fd, uint64_t timeout_ms) {
    struct timeval tv = {
        .tv_sec = (time_t)(timeout_ms / 1000u),
        .tv_usec = (suseconds_t)((timeout_ms % 1000u) * 1000u),
    };
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0)
        return 0;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0)
        return 0;
    return 1;
}

static void tp_iov_advance(struct msghdr *msg, size_t bytes) {
    while (msg->msg_iovlen && bytes >= msg->msg_iov->iov_len) {
        bytes -= msg->msg_iov->iov_len;
        msg->msg_iov++;
        msg->msg_iovlen--;
    }
    if (bytes) {
        msg->msg_iov->iov_base = (char *)msg->msg_iov->iov_base + bytes;
        msg->msg_iov->iov_len -= bytes;
    }
}

static int tp_tcp_exchange_io(ds4_tp *tp, ds4_tp_gate_header *header,
                              ds4_tp_gate_header *peer_header,
                              const void *out, void *in, size_t bytes,
                              size_t in_bytes) {
    struct iovec tx[] = {{header, sizeof(*header)}, {(void *)out, bytes}};
    struct iovec rx[] = {{peer_header, sizeof(*peer_header)}, {in, in_bytes}};
    struct msghdr send_msg = {.msg_iov = tx + !header, .msg_iovlen = header ? 2 : 1};
    struct msghdr recv_msg = {.msg_iov = rx + !header, .msg_iovlen = header ? 2 : 1};
    if (bytes == 0) send_msg.msg_iovlen = header ? 1 : 0;
    if (in_bytes == 0) recv_msg.msg_iovlen = header ? 1 : 0;
    const double timeout = tp->gate_timeout_ms / 1000.0;
    double deadline = tp_now_sec() + timeout;
    while (send_msg.msg_iovlen || recv_msg.msg_iovlen) {
        int progress = 0;
        if (send_msg.msg_iovlen) {
            int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            ssize_t n = sendmsg(tp->data_fd, &send_msg, flags);
            if (n > 0) { tp_iov_advance(&send_msg, (size_t)n); progress = 1; }
            else if (n == 0) { errno = EPIPE; return 0; }
            else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 0;
        }
        if (recv_msg.msg_iovlen) {
            ssize_t n = recvmsg(tp->data_fd, &recv_msg, MSG_DONTWAIT);
            if (n > 0) { tp_iov_advance(&recv_msg, (size_t)n); progress = 1; }
            else if (n == 0) { errno = ECONNRESET; return 0; }
            else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 0;
        }
        if (progress) { deadline = tp_now_sec() + timeout; continue; }
        const double remaining_ms = (deadline - tp_now_sec()) * 1000.0;
        if (remaining_ms <= 0.0) { errno = ETIMEDOUT; return 0; }
        struct pollfd pfd = {.fd = tp->data_fd,
            .events = (send_msg.msg_iovlen ? POLLOUT : 0) |
                      (recv_msg.msg_iovlen ? POLLIN : 0)};
        int wait_ms = remaining_ms >= INT_MAX ? INT_MAX : (int)remaining_ms + 1;
        if (poll(&pfd, 1, wait_ms) < 0 && errno != EINTR) return 0;
        if (pfd.revents & POLLNVAL) { errno = EBADF; return 0; }
    }
    return 1;
}

static int tp_tcp_exchange_sizes(ds4_tp *tp, ds4_tp_gate_header *header,
                                 ds4_tp_gate_header *peer_header,
                                 const void *out, size_t bytes, void *in, size_t in_bytes);

static int tp_tcp_exchange(ds4_tp *tp, ds4_tp_gate_header *header,
                           ds4_tp_gate_header *peer_header,
                           const void *out, void *in, size_t bytes) {
    return tp_tcp_exchange_sizes(tp, header, peer_header, out, bytes, in, bytes);
}

static int tp_tcp_exchange_sizes(ds4_tp *tp, ds4_tp_gate_header *header,
                                 ds4_tp_gate_header *peer_header,
                                 const void *out, size_t bytes, void *in, size_t in_bytes) {
#ifdef __APPLE__
    const int flags = fcntl(tp->data_fd, F_GETFL);
    if (flags < 0) return 0;
    const bool changed = !(flags & O_NONBLOCK);
    if (changed && fcntl(tp->data_fd, F_SETFL, flags | O_NONBLOCK) < 0) return 0;
#endif
    const int ok = tp_tcp_exchange_io(tp, header, peer_header, out, in, bytes, in_bytes);
#ifdef __APPLE__
    const int saved_errno = errno;
    if (changed && fcntl(tp->data_fd, F_SETFL, flags) < 0) return 0;
    errno = saved_errno;
#endif
    return ok;
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_peer_closed(const ds4_tp *tp) {
    char byte;
    const ssize_t n = recv(tp->control_fd, &byte, 1,
                           MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return 1;
    if (n > 0) return 0;
    return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

static int tp_peer_closed_eof(const ds4_tp *tp) {
    if (!tp || tp->control_fd < 0) return 0;
    char byte;
    return recv(tp->control_fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
}
#endif

static int tp_listen(const char *host, int port, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    int rc = getaddrinfo(host && host[0] ? host : NULL, portbuf, &hints, &res);
    if (rc != 0) {
        tp_set_err(err, errlen, "tp listen resolve %s:%d: %s", host, port, gai_strerror(rc));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 2) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) tp_set_err(err, errlen, "tp listen %s:%d: %s", host, port, strerror(errno));
    return fd;
}

static int tp_accept_within_ms(int listener, int timeout_ms) {
    if (timeout_ms > 0) {
        struct pollfd pfd = { .fd = listener, .events = POLLIN };
        const int ready = poll(&pfd, 1, timeout_ms);
        if (ready <= 0) {
            if (ready == 0) errno = ETIMEDOUT;
            return -1;
        }
    }
    return accept(listener, NULL, NULL);
}

static int tp_accept_within(int listener, uint32_t timeout_sec) {
    return tp_accept_within_ms(listener, timeout_sec ? (int)(timeout_sec * 1000u) : 0);
}

static bool tp_stop_requested(const ds4_tp *tp) {
    if (!tp) return false;
    if (__atomic_load_n(&tp->stop_requested, __ATOMIC_ACQUIRE) != 0) return true;
    return tp->root && __atomic_load_n(&tp->root->stop_requested, __ATOMIC_ACQUIRE) != 0;
}

void ds4_tp_request_stop(ds4_tp *tp) {
    if (!tp) return;
    __atomic_store_n(&tp->stop_requested, 1, __ATOMIC_RELEASE);
    for (uint32_t i = 0; i < tp->n_peers; i++) {
        if (tp->peers && tp->peers[i])
            __atomic_store_n(&tp->peers[i]->stop_requested, 1, __ATOMIC_RELEASE);
    }
    for (uint32_t r = 1; r < 8u; r++) {
        if (tp->mesh_link[r])
            __atomic_store_n(&tp->mesh_link[r]->stop_requested, 1, __ATOMIC_RELEASE);
    }
}

#define DS4_TP_DIAL_ADDRESS_MS 3000

static bool tp_name_listed(const char *list, const char *name) {
    if (!list || !name) return false;
    const size_t n = strlen(name);
    for (const char *p = list; *p; ) {
        const char *end = strchr(p, ',');
        const size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len == n && !strncmp(p, name, n)) return true;
        if (!end) break;
        p = end + 1;
    }
    return false;
}

#if defined(__APPLE__) && defined(DS4_TP_HAVE_VERBS)
static bool tp_route_iface_once(uint32_t addr_be, unsigned *ifindex) {
    return ds4_net_resolved_interface_once(addr_be, ifindex);
}

static bool tp_route_iface(const ds4_tp *tp, uint32_t addr_be, char *iface, size_t len) {
    bool poked = false;
    for (int tries = 0; tries < 100; tries++) {
        unsigned ifindex = 0;
        if (tp_route_iface_once(addr_be, &ifindex) && if_indextoname(ifindex, iface)) {
            for (int i = 0; i < tp->n_rdma_ports; i++)
                if (!strcmp(tp->rdma_ports[i].iface, iface)) return true;
        } else {
            iface[0] = '\0';
        }
        if (!poked) {
            const int sd = socket(AF_INET, SOCK_DGRAM, 0);
            if (sd >= 0) {
                struct sockaddr_in to;
                memset(&to, 0, sizeof(to));
                to.sin_len = sizeof(to);
                to.sin_family = AF_INET;
                to.sin_port = htons(9);
                to.sin_addr.s_addr = addr_be;
                const char byte = 0;
                (void)sendto(sd, &byte, 1, 0, (const struct sockaddr *)&to, sizeof(to));
                close(sd);
            }
            poked = true;
        }
        usleep(20 * 1000);
    }
    (void)len;
    {
        char a[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &addr_be, a, sizeof(a));
        fprintf(stderr, "ds4-tp: no usable Thunderbolt port routes %s after 2 s (%s)\n", a,
                iface[0] ? iface : "no route");
    }
    return false;
}
#endif

static int tp_connect_within(int fd, const struct sockaddr *addr, socklen_t len,
                             int timeout_ms) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
        return connect(fd, addr, len) == 0;
    int ok = connect(fd, addr, len) == 0;
    if (!ok && errno == EINPROGRESS) {
        struct pollfd p = { .fd = fd, .events = POLLOUT };
        int rc;
        do rc = poll(&p, 1, timeout_ms); while (rc < 0 && errno == EINTR);
        if (rc == 1) {
            int soerr = 0;
            socklen_t slen = sizeof(soerr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) == 0 && soerr == 0)
                ok = 1;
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

static void tp_dial_log(const char *said_as, const char *host, unsigned if_idx, sa_family_t family) {
    if (if_idx != 0u && family == AF_INET) {
        char name[IF_NAMESIZE] = "";
        TP_SAY(said_as, "control channel to the leader at %s from %s\n",
               host, if_indextoname(if_idx, name) ? name : "?");
    } else {
        TP_SAY(said_as, "control channel to the leader at %s\n", host);
    }
}

static int tp_dial_one(const struct sockaddr *addr, socklen_t len, unsigned if_idx,
                       int timeout_ms, int *err_out) {
    int fd = socket(addr->sa_family, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err_out) *err_out = errno;
        return -1;
    }
#ifdef IP_BOUND_IF
    if (if_idx != 0u && addr->sa_family == AF_INET) {
        if (setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &if_idx, sizeof(if_idx)) != 0) {
            if (err_out) *err_out = errno;
            close(fd);
            return -1;
        }
    }
#else
    (void)if_idx;
#endif
    if (tp_connect_within(fd, addr, len, timeout_ms)) return fd;
    if (err_out) *err_out = errno;
    close(fd);
    return -1;
}

static bool tp_dial_same_target(const struct sockaddr_storage *a, socklen_t alen, unsigned aif,
                                const struct sockaddr *b, socklen_t blen, unsigned bif) {
    return aif == bif && alen == blen && memcmp(a, b, (size_t)alen) == 0;
}

static int tp_dial(const char *hosts, int port, double timeout_sec, const char *prefer,
                   const char *said_as, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    char list[512];
    snprintf(list, sizeof(list), "%s", hosts ? hosts : "");
    double deadline = tp_now_sec() + timeout_sec;
    int last_errno = 0;
    uint32_t attempts = 0;
    bool has_refused = false;
    bool refused_is_prefer = false;
    struct sockaddr_storage refused_addr;
    memset(&refused_addr, 0, sizeof(refused_addr));
    socklen_t refused_len = 0;
    unsigned refused_if = 0;
    char refused_host[128] = "";
    do {
        int gai = EAI_NONAME;
        bool resolved = has_refused;
        const bool allow_fallback = refused_is_prefer
            ? (tp_now_sec() + 10.0 >= deadline)
            : ((attempts % 10u) == 9u);
        bool probed_refused = false;
        if (has_refused) {
            int rerr = 0;
            int rfd = tp_dial_one((const struct sockaddr *)&refused_addr, refused_len,
                                  refused_if, DS4_TP_DIAL_ADDRESS_MS, &rerr);
            if (rfd >= 0) {
                tp_dial_log(said_as, refused_host, refused_if, refused_addr.ss_family);
                return rfd;
            }
            last_errno = rerr;
            probed_refused = true;
            if (rerr != ECONNREFUSED) {
                has_refused = false;
                refused_is_prefer = false;
            } else if (!allow_fallback) {
                goto next_attempt;
            }
        }
        {
            char pass[512];
            memcpy(pass, list, sizeof(pass));
            char *save = NULL;
            bool short_circuit = false;
            for (char *host = strtok_r(pass, ",", &save); host && !short_circuit;
                 host = strtok_r(NULL, ",", &save)) {
                while (*host == ' ') host++;
                if (!*host) continue;
                if (has_refused && !probed_refused) {
                    int rerr = 0;
                    int rfd = tp_dial_one((const struct sockaddr *)&refused_addr, refused_len,
                                          refused_if, 500, &rerr);
                    if (rfd >= 0) {
                        tp_dial_log(said_as, refused_host, refused_if, refused_addr.ss_family);
                        return rfd;
                    }
                    if (rerr != ECONNREFUSED) {
                        has_refused = false;
                        refused_is_prefer = false;
                    }
                    probed_refused = true;
                }
                struct addrinfo hints = {0}, *res = NULL;
                hints.ai_family = AF_UNSPEC;
                hints.ai_socktype = SOCK_STREAM;
                gai = getaddrinfo(host, portbuf, &hints, &res);
                if (gai != 0) continue;
                resolved = true;
                for (int v4 = 1; v4 >= 0 && !short_circuit; v4--) {
                    for (struct addrinfo *ai = res; ai && !short_circuit; ai = ai->ai_next) {
                        if ((ai->ai_family == AF_INET) != (v4 == 1)) continue;
                        bool ai_refused = false;
                        if (ai->ai_family == AF_INET) {
                            unsigned idx[16];
                            const int n_if = ds4_net_subnet_interfaces(
                                    ((const struct sockaddr_in *)ai->ai_addr)->sin_addr.s_addr,
                                    idx, 16);
                            if (prefer && prefer[0]) {
                                unsigned ordered[16];
                                int m = 0;
                                for (int p = 0; p < 2; p++) {
                                    for (int k = 0; k < n_if; k++) {
                                        char name[IF_NAMESIZE] = "";
                                        const bool listed = if_indextoname(idx[k], name) &&
                                                            tp_name_listed(prefer, name);
                                        if (listed == (p == 0)) ordered[m++] = idx[k];
                                    }
                                }
                                memcpy(idx, ordered, (size_t)m * sizeof(idx[0]));
                            }
                            for (int k = 0; k < n_if; k++) {
                                if (has_refused && probed_refused &&
                                    tp_dial_same_target(&refused_addr, refused_len, refused_if,
                                                        ai->ai_addr, ai->ai_addrlen, idx[k])) {
                                    ai_refused = true;
                                    break;
                                }
                                int bfd = tp_dial_one(ai->ai_addr, ai->ai_addrlen, idx[k],
                                                      DS4_TP_DIAL_ADDRESS_MS, &last_errno);
                                probed_refused = false;
                                if (bfd >= 0) {
                                    freeaddrinfo(res);
                                    tp_dial_log(said_as, host, idx[k], AF_INET);
                                    return bfd;
                                }
                                if (last_errno == ECONNREFUSED) {
                                    ai_refused = true;
                                    if (!has_refused && ai->ai_addrlen <= sizeof(refused_addr)) {
                                        char rname[IF_NAMESIZE] = "";
                                        memcpy(&refused_addr, ai->ai_addr, ai->ai_addrlen);
                                        refused_len = ai->ai_addrlen;
                                        refused_if = idx[k];
                                        snprintf(refused_host, sizeof(refused_host), "%s", host);
                                        has_refused = true;
                                        refused_is_prefer = prefer && prefer[0] &&
                                                            if_indextoname(idx[k], rname) &&
                                                            tp_name_listed(prefer, rname);
                                        probed_refused = true;
                                        if (!allow_fallback || (refused_is_prefer && tp_now_sec() + 10.0 < deadline))
                                            short_circuit = true;
                                    }
                                    break;
                                }
                            }
                        }
                        if (ai_refused || short_circuit) continue;
                        if (has_refused && probed_refused &&
                            tp_dial_same_target(&refused_addr, refused_len, refused_if,
                                                ai->ai_addr, ai->ai_addrlen, 0u)) {
                            continue;
                        }
                        int fd = tp_dial_one(ai->ai_addr, ai->ai_addrlen, 0u,
                                             DS4_TP_DIAL_ADDRESS_MS, &last_errno);
                        probed_refused = false;
                        if (fd >= 0) {
                            freeaddrinfo(res);
                            tp_dial_log(said_as, host, 0u, ai->ai_family);
                            return fd;
                        }
                        if (last_errno == ECONNREFUSED && !has_refused &&
                            ai->ai_addrlen <= sizeof(refused_addr)) {
                            memcpy(&refused_addr, ai->ai_addr, ai->ai_addrlen);
                            refused_len = ai->ai_addrlen;
                            refused_if = 0u;
                            snprintf(refused_host, sizeof(refused_host), "%s", host);
                            has_refused = true;
                            refused_is_prefer = false;
                            probed_refused = true;
                            if (!allow_fallback) short_circuit = true;
                        }
                    }
                }
                freeaddrinfo(res);
            }
        }
next_attempt:
        if (attempts++ % 50 == 0) {
            TP_SAY(said_as, "connecting to %s:%d ... (%s)\n", list, port,
                   !resolved ? gai_strerror(gai) :
                   last_errno ? strerror(last_errno) : "no address worked");
        }
        usleep(200 * 1000);
    } while (tp_now_sec() < deadline);
    tp_set_err(err, errlen, "tp connect %s:%d: %s", list, port,
               last_errno ? strerror(last_errno) : "unreachable");
    return -1;
}

static int tp_send_frame(int fd, uint32_t type, const void *payload, uint32_t bytes) {
    ds4_tp_frame_header h = { DS4_TP_MAGIC, type, bytes };
    if (!tp_write_full(fd, &h, sizeof(h))) return 0;
    if (bytes && !tp_write_full(fd, payload, bytes)) return 0;
    return 1;
}

static int tp_send_frame2(int fd, uint32_t type, const void *a, uint32_t a_bytes,
                          const void *b, uint32_t b_bytes) {
    if ((uint64_t)a_bytes + b_bytes > UINT32_MAX) return 0;
    ds4_tp_frame_header h = { DS4_TP_MAGIC, type, a_bytes + b_bytes };
    if (!tp_write_full(fd, &h, sizeof(h))) return 0;
    if (a_bytes && !tp_write_full(fd, a, a_bytes)) return 0;
    if (b_bytes && !tp_write_full(fd, b, b_bytes)) return 0;
    return 1;
}

static pthread_mutex_t g_tp_decode_figures_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_tp_decode_figure g_tp_decode_figures[DS4_TP_SHARE_SLOTS];

static int tp_stash_decode_figure(int fd, uint32_t bytes) {
    ds4_tp_decode_figure figure;
    if (bytes != sizeof(figure) || !tp_read_full(fd, &figure, sizeof(figure)) || figure.rank == 0u ||
        figure.rank >= DS4_TP_SHARE_SLOTS) return 0;
    pthread_mutex_lock(&g_tp_decode_figures_mu);
    g_tp_decode_figures[figure.rank] = figure;
    pthread_mutex_unlock(&g_tp_decode_figures_mu);
    return 1;
}

static int tp_read_frame_header(int fd, uint32_t *type, uint32_t *bytes) {
    for (;;) {
        ds4_tp_frame_header h;
        if (!tp_read_full(fd, &h, sizeof(h))) return 0;
        if (h.magic != DS4_TP_MAGIC) return 0;
        if (h.type == DS4_TP_FRAME_DECODE_FIGURE) {
            if (!tp_stash_decode_figure(fd, h.bytes)) return 0;
            continue;
        }
        *type = h.type;
        *bytes = h.bytes;
        return 1;
    }
}

bool ds4_tp_enabled(const ds4_tp_options *opt) {
    return opt && opt->role != DS4_TP_NONE;
}

uint32_t ds4_tp_world_size(const ds4_tp_options *opt) {
    return opt && opt->workers ? opt->workers : 2u;
}

static int tp_parse_shares(const char *s, uint32_t shares[DS4_TP_SHARE_SLOTS], bool zero_ok);

static const char *const tp_split_switches[] = {
    "DS4_GLM_TP_KDA_SPLIT",
    "DS4_QWEN4_TP_ATTN_SPLIT",
    "DS4_QWEN4_TP_SHARED_SPLIT",
    "DS4_QWEN4_TP_DELTA_SPLIT",
    "DS4_QWEN4_TP_ROW_SPLIT",
    "DS4_QWEN4_TP_ROWS_SKEW",
    "DS4_MUSE_TP_ATTN_SPLIT",
    "DS4_MUSE_TP_VOCAB_SPLIT",
    "DS4_MUSE_TP_ROW_SPLIT",
    "DS4_TP_SCHEDULE_HEADS",
    "DS4_TP_SCHEDULE_CUBE",
    "DS4_TP_SCHEDULE_RING",
    "DS4_GLM_TP_DENSE_SPLIT=0",
    "DS4_GLM_TP_VOCAB_SPLIT=0",
    "DS4_QWEN4_TP_VOCAB_SPLIT=0",
    "DS4_V4_TP_REDUCED_MERGE=0",
    "DS4_DSPARK_METAL_EXACT_ROWS=0",
    "DS4_V4_TP_TABLE_HEADS=0",
    "DS4_V4_TP_PART_GROUP_HEADS",
    "DS4_GLM_TP_LEADER_DRAFTS=0",
    "DS4_DSPARK_TP_STEPS",
    "DS4_DSPARK_TP_ROWS=0",
    "DS4_TP_SHARED_SPLIT_TABLE",
    "DS4_GLM_TP_KDA_SPLIT=0",
    "DS4_V4_TP_HEAD_BLOCK=1",
    "DS4_V4_TP_HEAD_BLOCK=2",
    "DS4_V4_TP_HEAD_BLOCK=4",
    "DS4_TP_PREFILL_FOLLOW",
    "DS4_TP_DECODE_FOLLOW",
    "DS4_TP_PREFILL_ROWS_HOME",
    "DS4_TP_DECODE_LEADER",
    "DS4_TP_PREFILL_DROP",
    "DS4_TP_PREFILL_DROP_AT",
    "DS4_HY4_TP_ATTN_SPLIT",
    "DS4_HY4_ROWDOT_MM=0",
    "DS4_HY4_ATTN_NAX=0",
    "DS4_HY4_SELECT_NAX=0",
    "DS4_HY4_ATTN_NAX_ROWS=0",
    "DS4_HY4_HC_FUSED=0",
    "DS4_HY4_DECODE_FOLD=0",
    "DS4_HY4_SEAM_FOLD=0",
    "DS4_HY4_ATTN_DEC_WIDE=0",
    "DS4_HY4_RIDE=0",
    "DS4_HY4_MOE_TAIL=0",
    "DS4_HY4_SEAM_READ=0",
    "DS4_HY4_GATE_RIDE=0",
    "DS4_HY4_TOPK_RADIX=0",
    [47] = NULL,
    "DS4_ERGO_TP_ATTN_SPLIT=0",
    "DS4_ERGO_TP_FFN_SPLIT=0",
    "DS4_ERGO_TP_VOCAB_SPLIT",
    "DS4_ERGO_TP_BIG_GATE_BF16=0",
    "DS4_ERGO_TP_PREFILL_HALVES=0",
    "DS4_ERGO_TP_PREFILL_HALVES_SMALL",
    "DS4_TP_RDMA_BATCH_BLOCK=0",
    "DS4_TP_RDMA_PERSIST_BLOCK=0",
    "DS4_TP_RDMA_BATCH_STRIPE=0",
    "DS4_TP_NATIVE_BATCH_CACHE=0",
    "DS4_QWEN4_TP_ATTN_SPLIT=0",
    "DS4_QWEN4_TP_SHARED_SPLIT=0",
    "DS4_QWEN4_TP_DELTA_SPLIT=0",
    "DS4_MUSE_TP_ROW_SPLIT=0",
};

_Static_assert(sizeof(tp_split_switches) / sizeof(*tp_split_switches) <= 62,
               "tp split switches must leave room for a reserved bit and HY4 KV precision");

static uint64_t tp_split_flags(bool hy4) {
    uint64_t flags = 0;
    for (uint32_t i = 0; i < sizeof(tp_split_switches) / sizeof(*tp_split_switches); i++) {
        if (!tp_split_switches[i]) continue;
        if (!hy4 && strncmp(tp_split_switches[i], "DS4_HY4_", 8) == 0) continue;
        const char *eq = strchr(tp_split_switches[i], '=');
        if (eq) {
            char name[64];
            const size_t n = (size_t)(eq - tp_split_switches[i]);
            if (n >= sizeof(name)) continue;
            memcpy(name, tp_split_switches[i], n);
            name[n] = '\0';
            const char *v = getenv(name);
            if (v && strcmp(v, eq + 1) == 0) flags |= UINT64_C(1) << i;
            continue;
        }
        const char *v = getenv(tp_split_switches[i]);
        if (v && v[0] && strcmp(v, "0") != 0) flags |= UINT64_C(1) << i;
    }
    return flags;
}

static const char *const m5_tp_split_switches[6] = {
    "DS4_M5_TP_GDP_SPLIT=0",
    "DS4_M5_TP_ATTN_SPLIT=0",
    "DS4_M5_TP_FFN_SPLIT=0",
    "DS4_M5_TP_VOCAB_SPLIT=0",
    "DS4_MISTRAL5_TP_OPT=0",
    "DS4_M5_TP_PREFILL_BF16=0",
};

static const char *tp_split_switch_name(uint32_t model_id, uint32_t bit) {
    if (model_id == 10u && bit >= 33u && bit < 39u) return m5_tp_split_switches[bit - 33u];
    if (bit < sizeof(tp_split_switches) / sizeof(*tp_split_switches) && tp_split_switches[bit])
        return tp_split_switches[bit];
    return "a split switch";
}

static uint64_t tp_split_flags_for_model(uint32_t model_id, bool hy4) {
    uint64_t flags = tp_split_flags(hy4);
    if (model_id == 10u && !hy4) {
        for (uint32_t j = 0; j < 6u; j++) {
            const uint32_t bit = 33u + j;
            const char *eq = strchr(m5_tp_split_switches[j], '=');
            if (eq) {
                char name[64];
                const size_t n = (size_t)(eq - m5_tp_split_switches[j]);
                if (n >= sizeof(name)) continue;
                memcpy(name, m5_tp_split_switches[j], n);
                name[n] = '\0';
                const char *v = getenv(name);
                if (v && strcmp(v, eq + 1) == 0) flags |= UINT64_C(1) << bit;
            } else {
                const char *v = getenv(m5_tp_split_switches[j]);
                if (v && v[0] && strcmp(v, "0") != 0) flags |= UINT64_C(1) << bit;
            }
        }
    }
    return flags;
}

static ds4_tp_hello_schedule tp_hello_schedule_for_model(uint32_t model_id) {
    const uint32_t prefill_chunk = ds4_hy4_tp_prefill_chunk(model_id);
    return (ds4_tp_hello_schedule){
        .prefill_chunk = prefill_chunk,
        .kv_bits = ds4_hy4_kv_bits(model_id),
        .split_flags = tp_split_flags_for_model(model_id, prefill_chunk != 0),
    };
}

static uint32_t tp_protocol_version(uint32_t model_id) {
    return ds4_hy4_tp_exact_dim(model_id) ? DS4_TP_HY4_PROTOCOL_VERSION : DS4_TP_PROTOCOL_VERSION;
}

int ds4_tp_expert_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_shares(getenv("DS4_TP_EXPERT_SHARES"), shares, false);
}

int ds4_tp_prefill_expert_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_shares(getenv("DS4_TP_PREFILL_EXPERT_SHARES"), shares, true);
}

static int tp_parse_slots(const char *s, uint32_t slots[DS4_TP_SHARE_SLOTS]) {
    memset(slots, 0, sizeof(uint32_t) * DS4_TP_SHARE_SLOTS);
    if (!s || !*s) return 0;
    int n = 0;
    uint32_t sum = 0;
    while (*s) {
        char *end = NULL;
        errno = 0;
        const unsigned long v = strtoul(s, &end, 10);
        if (end == s || errno || v > 64ul || n == (int)DS4_TP_SHARE_SLOTS) return -1;
        slots[n++] = (uint32_t)v;
        sum += (uint32_t)v;
        s = end;
        if (*s == ',') {
            if (!*++s) return -1;
        } else if (*s) {
            return -1;
        }
    }
    return sum ? n : -1;
}

int ds4_tp_expert_slots(uint32_t slots[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_slots(getenv("DS4_TP_EXPERT_SLOTS"), slots);
}

static void tp_format_slots(const uint32_t slots[DS4_TP_SHARE_SLOTS], char *out, size_t cap) {
    int last = -1;
    for (int i = 0; i < (int)DS4_TP_SHARE_SLOTS; i++)
        if (slots[i]) last = i;
    size_t len = 0;
    out[0] = '\0';
    for (int i = 0; i <= last; i++)
        len += (size_t)snprintf(out + len, len < cap ? cap - len : 0, "%s%u", i ? "," : "", slots[i]);
    if (!out[0]) snprintf(out, cap, "by id");
}

int ds4_tp_dense_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_shares(getenv("DS4_TP_DENSE_SHARES"), shares, false);
}

int ds4_tp_prefill_dense_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_shares(getenv("DS4_TP_PREFILL_DENSE_SHARES"), shares, false);
}

int ds4_tp_prefill_rows_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]) {
    return tp_parse_shares(getenv("DS4_TP_PREFILL_ROWS_SHARES"), shares, false);
}

void ds4_tp_dense_range(const uint32_t shares[DS4_TP_SHARE_SLOTS], uint32_t rank,
                        uint32_t world, uint32_t units, uint32_t align,
                        uint32_t *first, uint32_t *count) {
    ds4_tp_dense_range_inline(shares, rank, world, units, align, first, count);
}

static uint32_t g_tp_active_shares[DS4_TP_SHARE_SLOTS];
static uint32_t g_tp_active_share_world;

void ds4_tp_set_active_shares(const uint32_t *shares, uint32_t world) {
    memset(g_tp_active_shares, 0, sizeof(g_tp_active_shares));
    g_tp_active_share_world = 0;
    if (!shares || world == 0 || world > DS4_TP_SHARE_SLOTS) return;
    uint64_t total = 0;
    for (uint32_t r = 0; r < world; r++) total += shares[r];
    if (total == 0) return;
    for (uint32_t r = 0; r < world; r++) g_tp_active_shares[r] = shares[r];
    g_tp_active_share_world = world;
}

bool ds4_tp_decode_unit_range(uint32_t rank, uint32_t world, uint32_t total_units,
                              uint32_t align, uint32_t *first_out, uint32_t *count_out) {
    if (first_out) *first_out = 0;
    if (count_out) *count_out = 0;
    if (!first_out || !count_out) return false;
    if (align == 0) align = 1u;
    if (world == 0 || world > DS4_TP_SHARE_SLOTS || rank >= world || total_units == 0) return false;
    if (world == 1u) {
        *first_out = 0;
        *count_out = total_units;
        return total_units >= align;
    }
    uint32_t env_shares[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t *shares = NULL;
    if (g_tp_active_share_world == world) {
        shares = g_tp_active_shares;
    } else if (ds4_tp_dense_shares(env_shares) == (int)world) {
        shares = env_shares;
    } else if (ds4_tp_expert_shares(env_shares) == (int)world) {
        shares = env_shares;
    }
    if (total_units / align < world) {
        if (align == 1u) {
            *first_out = rank < total_units ? rank : total_units;
            *count_out = rank < total_units ? 1u : 0u;
        } else {
            ds4_tp_dense_range_inline(shares, rank, world, total_units, align, first_out, count_out);
        }
        return false;
    }
    ds4_tp_dense_split_every_inline(shares, rank, world, total_units, align, first_out, count_out);
    return *count_out > 0;
}

bool ds4_tp_proportional_split(uint32_t rank, uint32_t world, uint32_t total_units,
                               uint32_t *first_out, uint32_t *count_out) {
    return ds4_tp_decode_unit_range(rank, world, total_units, 1u, first_out, count_out);
}

static int tp_parse_shares(const char *s, uint32_t shares[DS4_TP_SHARE_SLOTS], bool zero_ok) {
    memset(shares, 0, sizeof(uint32_t) * DS4_TP_SHARE_SLOTS);
    if (!s || !*s) return 0;
    int n = 0;
    while (*s) {
        char *end = NULL;
        errno = 0;
        const unsigned long v = strtoul(s, &end, 10);
        if (end == s || errno || (v == 0 && !zero_ok) || v > 65536ul || n == (int)DS4_TP_SHARE_SLOTS) return -1;
        shares[n++] = (uint32_t)v;
        s = end;
        if (*s == ',') {
            if (!*++s) return -1;
        } else if (*s) {
            return -1;
        }
    }
    return n;
}

static void tp_format_shares(const uint32_t shares[DS4_TP_SHARE_SLOTS], char *out, size_t cap) {
    size_t len = 0;
    out[0] = '\0';
    for (uint32_t i = 0; i < DS4_TP_SHARE_SLOTS && shares[i]; i++)
        len += (size_t)snprintf(out + len, len < cap ? cap - len : 0, "%s%u", i ? "," : "", shares[i]);
    if (!out[0]) snprintf(out, cap, "even");
}

uint64_t ds4_tp_gate_timeout(const ds4_tp *tp) {
    return tp ? tp->gate_timeout_ms : 0;
}

void ds4_tp_set_gate_timeout(ds4_tp *tp, uint64_t ms) {
    if (tp && ms > 0) tp->gate_timeout_ms = ms;
}

uint32_t ds4_tp_debug_hash(const ds4_tp *tp) {
    return tp ? tp->debug_hash : 0u;
}

uint32_t ds4_tp_world(const ds4_tp *tp) {
    return tp && tp->world ? tp->world : 2u;
}

void ds4_tp_usage(FILE *fp) {
    fprintf(fp,
        "Tensor parallelism (one leader, W-1 workers; W from --tp-workers):\n"
        "  --tensor-parallel           Use --role/--listen/--coordinator for tensor-parallel\n"
        "                              worlds of any size 2..8 (leader + W-1 workers; each\n"
        "                              rank owns a contiguous expert shard).\n"
        "  --tp-workers <n>            Tensor-parallel world size (2..8; the leader sets it,\n"
        "                              workers adopt it from the hello).\n"
        "  --tp-expert-shares <a,b,..> Routed experts per rank, in rank order (the same\n"
        "                              table on every rank; the hello refuses a mismatch).\n"
        "  --tp-expert-windows <f+n,..> Routed experts each rank maps, in rank order, as\n"
        "                              first+count (the same list on every rank); a window\n"
        "                              holds its rank's decode and prefill ranges. Without it\n"
        "                              a rank maps the union of those two ranges.\n"
        "  --tp-prefill-expert-shares <a,b,..> Routed experts per rank for a prompt's\n"
        "                              prefill chunks, when they differ from decode's: each\n"
        "                              rank maps both ranges (the same table on every rank).\n"
        "  --tp-prefill-dense-shares <a,b,..> Dense weight per rank for a prompt's prefill\n"
        "                              chunks' stateless splits (GLM-5.3's attention heads\n"
        "                              of its full-attention layers, its dense rows and its\n"
        "                              shared expert), when they differ from decode's.\n"
        "  --tp-prefill-rows-shares <a,b,..> Weight per rank of a prefill chunk's rows\n"
        "                              when the family cuts the chunk by rows (each rank\n"
        "                              runs its rows through the whole layer); without it\n"
        "                              the rows follow the prefill dense table.\n"
        "  --tp-dense-shares <a,b,..>  Dense weight per rank, in rank order: heads and rows\n"
        "                              of the dense splits are cut by it (the same table on\n"
        "                              every rank; the hello refuses a mismatch).\n"
        "  --tp-rank <r>               A worker's rank (1..W-1, with --tp-workers W): it maps\n"
        "                              only that rank's share at startup and the leader seats\n"
        "                              it there. Without it the leader seats workers in the\n"
        "                              order they connect.\n"
        "  --transport <auto|rdma|tcp> Gate transport (default auto).\n"
        "  --rdma-device <name>        Select a verbs device such as rdma_en1; a leader\n"
        "                              of three or more takes a comma list, one per\n"
        "                              worker rank in order.\n"
        "  --rdma-gid-index <n>        Select the local verbs GID index.\n"
        "  --tensor-parallel-token-prefill\n"
        "                              GLM diagnostic: prefill one token at a time.\n"
        "  --debug-hash <n>            Cross-check hidden state every n tokens.\n");
}

int ds4_tp_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_tp_options *opt,
        char *err,
        size_t errlen)
{
    int i = *index;
    if (!strcmp(arg, "--tensor-parallel")) {
        opt->requested = true;
    } else if (!strcmp(arg, "--tp-workers")) {
        if (i + 1 >= argc) goto missing;
        const char *v = argv[++i];
        char *end = NULL;
        errno = 0;
        long value = strtol(v, &end, 10);
        if (errno != 0 || !end || *end != '\0' || value < 2 || value > 8) {
            tp_set_err(err, errlen, "invalid --tp-workers %s (expected 2..8)", v);
            return DS4_TP_CLI_ERROR;
        }
        opt->workers = (uint32_t)value;
    } else if (!strcmp(arg, "--tp-expert-shares")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_EXPERT_SHARES", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-expert-windows")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_EXPERT_WINDOWS", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-expert-slots")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_EXPERT_SLOTS", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-prefill-expert-shares")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_PREFILL_EXPERT_SHARES", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-prefill-dense-shares")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_PREFILL_DENSE_SHARES", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-prefill-rows-shares")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_PREFILL_ROWS_SHARES", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-dense-shares")) {
        if (i + 1 >= argc) goto missing;
        setenv("DS4_TP_DENSE_SHARES", argv[++i], 1);
    } else if (!strcmp(arg, "--tp-rank")) {
        if (i + 1 >= argc) goto missing;
        const char *v = argv[++i];
        char *end = NULL;
        errno = 0;
        long value = strtol(v, &end, 10);
        if (errno != 0 || !end || *end != '\0' || value < 1 || value > 7) {
            tp_set_err(err, errlen, "invalid --tp-rank %s (expected 1..7)", v);
            return DS4_TP_CLI_ERROR;
        }
        opt->rank = (uint32_t)value;
    } else if (!strcmp(arg, "--transport")) {
        if (i + 1 >= argc) goto missing;
        const char *v = argv[++i];
        if (!strcmp(v, "auto")) opt->transport = DS4_TP_TRANSPORT_AUTO;
        else if (!strcmp(v, "rdma")) opt->transport = DS4_TP_TRANSPORT_RDMA;
        else if (!strcmp(v, "tcp")) opt->transport = DS4_TP_TRANSPORT_TCP;
        else {
            tp_set_err(err, errlen, "invalid %s value: %s", arg, v);
            return DS4_TP_CLI_ERROR;
        }
    } else if (!strcmp(arg, "--rdma-device")) {
        if (i + 1 >= argc) goto missing;
        opt->rdma_device = argv[++i];
    } else if (!strcmp(arg, "--rdma-gid-index")) {
        if (i + 1 >= argc) goto missing;
        char *end = NULL;
        errno = 0;
        long value = strtol(argv[++i], &end, 10);
        if (errno != 0 || !end || *end != '\0' || value < 0 || value > INT_MAX) {
            tp_set_err(err, errlen, "invalid --rdma-gid-index %s", argv[i]);
            return DS4_TP_CLI_ERROR;
        }
        opt->rdma_gid_index = (int)value;
        opt->rdma_gid_index_set = true;
    } else if (!strcmp(arg, "--tensor-parallel-token-prefill")) {
        opt->glm_token_prefill = true;
    } else if (!strcmp(arg, "--debug-hash")) {
        if (i + 1 >= argc) goto missing;
        opt->debug_hash = atoi(argv[++i]);
    } else {
        return DS4_TP_CLI_NOT_MATCHED;
    }
    *index = i;
    return DS4_TP_CLI_MATCHED;
missing:
    tp_set_err(err, errlen, "%s requires an argument", arg);
    return DS4_TP_CLI_ERROR;
}

int ds4_tp_adopt_distributed_options(
        ds4_tp_options *tp,
        ds4_distributed_options *dist,
        char *err,
        size_t errlen)
{
    if (!tp || !dist) return 1;
    if (!tp->requested) {
        if (dist->role != DS4_DISTRIBUTED_NONE) {
            if (dist->transport == DS4_TP_TRANSPORT_AUTO) dist->transport = tp->transport;
            if (!dist->rdma_device) dist->rdma_device = tp->rdma_device;
            if (!dist->rdma_gid_index_set) {
                dist->rdma_gid_index = tp->rdma_gid_index;
                dist->rdma_gid_index_set = tp->rdma_gid_index_set;
            }
        }
        return 1;
    }
    if (tp->role != DS4_TP_NONE) {
        tp_set_err(err, errlen,
                   "--tensor-parallel selects its role through --role");
        return 0;
    }
    if (dist->role == DS4_DISTRIBUTED_NONE) {
        tp_set_err(err, errlen,
                   "--tensor-parallel requires --role coordinator or --role worker");
        return 0;
    }
    if (dist->layers.set) {
        tp_set_err(err, errlen,
                   "tensor parallelism splits layers by world (--tp-workers); omit --layers");
        return 0;
    }
    if (dist->prefill_chunk || dist->prefill_window || dist->activation_bits ||
        dist->replay_check || dist->debug) {
        tp_set_err(err, errlen,
                   "--dist-* and distributed debug options cannot be used with --tensor-parallel");
        return 0;
    }

    if (dist->role == DS4_DISTRIBUTED_COORDINATOR) {
        if (!dist->listen_host || dist->listen_port <= 0) {
            tp_set_err(err, errlen,
                       "--role coordinator --tensor-parallel requires --listen HOST PORT");
            return 0;
        }
        if (dist->coordinator_host || dist->coordinator_port) {
            tp_set_err(err, errlen,
                       "--role coordinator must not use --coordinator");
            return 0;
        }
        if (tp->rank) {
            tp_set_err(err, errlen, "--tp-rank is a worker's; the leader is rank 0");
            return 0;
        }
        tp->role = DS4_TP_LEADER;
        tp->listen_host = dist->listen_host;
        tp->listen_port = dist->listen_port;
    } else if (dist->role == DS4_DISTRIBUTED_WORKER) {
        if (!dist->coordinator_host || dist->coordinator_port <= 0) {
            tp_set_err(err, errlen,
                       "--role worker --tensor-parallel requires --coordinator HOST PORT");
            return 0;
        }
        if (dist->listen_host || dist->listen_port) {
            tp_set_err(err, errlen,
                       "--role worker --tensor-parallel must not use --listen");
            return 0;
        }
        if (tp->rank && tp->rank >= ds4_tp_world_size(tp)) {
            tp_set_err(err, errlen,
                       "--tp-rank %u is outside a world of %u (--tp-workers)",
                       tp->rank, ds4_tp_world_size(tp));
            return 0;
        }
        tp->role = DS4_TP_WORKER;
        tp->leader_host = dist->coordinator_host;
        tp->leader_port = dist->coordinator_port;
    } else {
        tp_set_err(err, errlen, "invalid tensor-parallel role");
        return 0;
    }

    memset(dist, 0, sizeof(*dist));
    return 1;
}

int ds4_tp_validate_engine_options(
        const ds4_engine_options *opt,
        char *err,
        size_t errlen)
{
    if (!ds4_tp_enabled(&opt->tp)) {
        const bool dist_stage = opt->distributed.role != DS4_DISTRIBUTED_NONE &&
                                opt->distributed.layers.set;
        if (opt->tp.requested || opt->tp.workers || opt->tp.rank ||
            opt->tp.glm_token_prefill || opt->tp.debug_hash != 0 ||
            (!dist_stage && (opt->tp.transport != DS4_TP_TRANSPORT_AUTO ||
                             opt->tp.rdma_device || opt->tp.rdma_gid_index_set))) {
            tp_set_err(err, errlen,
                       "tensor-parallel options require --tensor-parallel and --role");
            return 0;
        }
        return 1;
    }
    bool supported_backend = opt->backend == DS4_BACKEND_METAL;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
    supported_backend |= opt->backend == DS4_BACKEND_CUDA;
#endif
    if (!supported_backend) {
        tp_set_err(err, errlen, "network tensor parallelism requires Metal or supported CUDA models");
        return 0;
    }
    if (opt->backend == DS4_BACKEND_CUDA && (opt->cuda_tensor_parallel || opt->ssd_streaming)) {
        tp_set_err(err, errlen, "network CUDA TP requires one GPU per rank and resident expert shards");
        return 0;
    }
    if (opt->ssd_streaming && opt->backend != DS4_BACKEND_METAL) {
        tp_set_err(err, errlen, "--ssd-streaming with tensor parallelism requires the Metal backend");
        return 0;
    }
    if (opt->distributed.role != DS4_DISTRIBUTED_NONE) {
        tp_set_err(err, errlen, "tensor parallelism and --role distributed modes are exclusive");
        return 0;
    }
    if (opt->load_slice) {
        tp_set_err(err, errlen, "tensor parallelism does not use distributed layer slices");
        return 0;
    }
    return 1;
}

uint64_t ds4_tp_slab_bytes(uint32_t n_layer, uint32_t n_embd,
                           uint32_t world, bool leader) {
    const uint32_t w = world ? world : 2u;
    return ds4_tp_slab_layout_bytes(n_layer, n_embd, 0, leader ? w - 1u : 1u);
}

uint64_t ds4_tp_slab_bytes_for_link(const ds4_tp *tp) {
    return tp->slab_bytes;
}

uint64_t ds4_tp_gate_row_bytes(const ds4_tp *tp, uint32_t slot) {
    return ds4_tp_layout_row_bytes(tp->vec_bytes, tp->ffn_bytes, slot);
}

static uint64_t tp_data_slot_offset(const ds4_tp *tp, uint32_t slot) {
    return ds4_tp_layout_slot_offset(tp->vec_bytes, tp->ffn_bytes, slot);
}

static uint64_t tp_data_region_bytes(const ds4_tp *tp) {
    return tp_data_slot_offset(tp, tp->n_slots);
}

static uint64_t tp_batch_region_bytes(const ds4_tp *tp) {
    return DS4_TP_BATCH_MAX_ROWS * tp_data_region_bytes(tp);
}

#ifdef DS4_TP_HAVE_VERBS
static uint64_t tp_gate_max_bytes(const ds4_tp *tp) {
    return tp->ffn_bytes > tp->vec_bytes ? tp->ffn_bytes : tp->vec_bytes;
}
#endif

static bool tp_layout_has_select(const ds4_tp *tp);

static void tp_slab_layout(ds4_tp *tp) {
    const uint64_t region = tp_data_region_bytes(tp);
    const uint32_t slots = tp->n_slots;
    const uint32_t world = tp->world ? tp->world : 2u;
    const uint32_t in_regions = tp->rank == 0 || tp->mesh ? world - 1u : 1u;
    tp->out_off = 0;
    tp->in_off = region;
    tp->in_flags_off = tp->in_off + in_regions * region;
    tp->token_off = tp->in_flags_off + in_regions * slots * 8;
    tp->out_flags_off = tp->token_off + 16;
    tp->gpu_flags_off = tp->out_flags_off + slots * 8;
    tp->batch_out_off = ds4_tp_layout_batch_base(region, tp->ffn_bytes, slots, in_regions);
    tp->batch_in_off = tp->batch_out_off + DS4_TP_BATCH_MAX_ROWS * region;
    tp->slab_bytes = tp->batch_in_off + in_regions * DS4_TP_BATCH_MAX_ROWS * region;
    tp->in_off += (uint64_t)tp->peer_region * region;
    tp->in_flags_off += (uint64_t)tp->peer_region * slots * 8;
    tp->batch_in_off += (uint64_t)tp->peer_region * DS4_TP_BATCH_MAX_ROWS * region;
    tp->has_select = tp_layout_has_select(tp);
}

uint64_t ds4_tp_slab_gpu_flags_offset(const ds4_tp *tp) {
    return tp->gpu_flags_off;
}

static uint32_t tp_slot(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    (void)tp;
    return layer * DS4_TP_GATES_PER_LAYER + gate;
}

uint64_t ds4_tp_slab_out_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    return tp->out_off + tp_data_slot_offset(tp, tp_slot(tp, layer, gate));
}

uint64_t ds4_tp_slab_in_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    return tp->in_off + tp_data_slot_offset(tp, tp_slot(tp, layer, gate));
}

static uint64_t tp_in_region_offset(const ds4_tp *tp, uint32_t region,
                                    uint32_t layer, uint32_t gate);

uint64_t ds4_tp_slab_in_region_offset(const ds4_tp *tp, uint32_t region,
                                      uint32_t layer, uint32_t gate) {
    return tp_in_region_offset(tp, region, layer, gate);
}

static uint64_t tp_in_region_offset(const ds4_tp *tp, uint32_t region,
                                    uint32_t layer, uint32_t gate) {
    return tp->in_off + region * tp_data_region_bytes(tp) +
           tp_data_slot_offset(tp, tp_slot(tp, layer, gate));
}

uint64_t ds4_tp_slab_batch_out_offset(const ds4_tp *tp, uint32_t bslot) {
    return tp->batch_out_off + DS4_TP_BATCH_MAX_ROWS * tp_data_slot_offset(tp, bslot);
}

static uint64_t tp_batch_in_region_offset(const ds4_tp *tp, uint32_t region,
                                          uint32_t bslot) {
    return tp->batch_in_off + region * tp_batch_region_bytes(tp) +
           DS4_TP_BATCH_MAX_ROWS * tp_data_slot_offset(tp, bslot);
}

uint64_t ds4_tp_slab_batch_in_offset(const ds4_tp *tp, uint32_t layer) {
    return tp_batch_in_region_offset(tp, 0u, layer);
}

uint64_t ds4_tp_slab_batch_in_region_offset(const ds4_tp *tp, uint32_t region,
                                            uint32_t layer) {
    return tp_batch_in_region_offset(tp, region, layer);
}

static uint32_t tp_gate_mask_count(
        const uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < DS4_TP_GATE_MASK_WORDS; i++)
        count += (uint32_t)__builtin_popcountll(mask[i]);
    return count;
}

static int tp_gate_mask_fits(
        const uint64_t mask[DS4_TP_GATE_MASK_WORDS],
        uint32_t n_slots) {
    for (uint32_t word = 0; word < DS4_TP_GATE_MASK_WORDS; word++) {
        uint64_t bits = mask[word];
        while (bits) {
            const uint32_t slot =
                word * 64u + (uint32_t)__builtin_ctzll(bits);
            if (slot >= n_slots) return 0;
            bits &= bits - 1u;
        }
    }
    return 1;
}

#ifdef DS4_TP_HAVE_VERBS

static int tp_rdma_load_api(ds4_tp_verbs_api *api) {
    if (api->handle) return 1;
#ifdef __APPLE__
    void *h = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("librdma.dylib", RTLD_NOW | RTLD_LOCAL);
#else
    void *h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!h) return 0;
#define TP_SYM(field, name) \
    do { \
        api->field = (__typeof__(api->field))dlsym(h, name); \
        if (!api->field) { dlclose(h); return 0; } \
    } while (0)
    TP_SYM(get_device_list, "ibv_get_device_list");
    TP_SYM(free_device_list, "ibv_free_device_list");
    TP_SYM(get_device_name, "ibv_get_device_name");
    TP_SYM(open_device, "ibv_open_device");
    TP_SYM(close_device, "ibv_close_device");
    TP_SYM(query_device, "ibv_query_device");
    TP_SYM(query_port, "ibv_query_port");
    TP_SYM(query_gid, "ibv_query_gid");
#ifdef __linux__
    TP_SYM(query_gid_ex, "_ibv_query_gid_ex");
#endif
    TP_SYM(alloc_pd, "ibv_alloc_pd");
    TP_SYM(dealloc_pd, "ibv_dealloc_pd");
    TP_SYM(reg_mr, "ibv_reg_mr");
    TP_SYM(dereg_mr, "ibv_dereg_mr");
    TP_SYM(create_cq, "ibv_create_cq");
    TP_SYM(destroy_cq, "ibv_destroy_cq");
    TP_SYM(create_qp, "ibv_create_qp");
    TP_SYM(destroy_qp, "ibv_destroy_qp");
    TP_SYM(modify_qp, "ibv_modify_qp");
    TP_SYM(query_qp, "ibv_query_qp");
#undef TP_SYM
    api->handle = h;
    return 1;
}

static int tp_rdma_probe(ds4_tp_verbs_api *api) {
    if (!tp_rdma_load_api(api)) return 0;
    int num = 0;
    struct ibv_device **devs = api->get_device_list(&num);
    if (!devs) return 0;
    api->free_device_list(devs);
    return num > 0;
}

#ifndef __linux__
static bool tp_rdma_device_listed(const char *list, const char *name) {
    if (!list) return true;
    const size_t n = strlen(name);
    for (const char *p = list; *p; ) {
        const char *end = strchr(p, ',');
        const size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len == n && !strncmp(p, name, n)) return true;
        if (!end) break;
        p = end + 1;
    }
    return false;
}

static void tp_rdma_ports_list(ds4_tp *tp) {
    static const uint8_t v4_prefix[12] = { 0,0,0,0, 0,0,0,0, 0,0, 0xff,0xff };
    ds4_tp_verbs_api *api = &tp->rdma.api;
    int num = 0;
    tp->n_rdma_ports = 0;
    tp->rdma_ifaces[0] = '\0';
    struct ibv_device **devs = api->get_device_list(&num);
    if (!devs) return;
    for (int i = 0; i < num; i++) {
        const char *name = api->get_device_name(devs[i]);
        if (!tp_rdma_device_listed(tp->opt.rdma_device, name)) continue;
        struct ibv_context *ctx = api->open_device(devs[i]);
        if (!ctx) continue;
        struct ibv_port_attr pa = {0};
        uint32_t addr = 0;
        if (api->query_port(ctx, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE) {
            for (int g = 0; g < pa.gid_tbl_len && !addr; g++) {
                union ibv_gid tmp;
                if (api->query_gid(ctx, 1, g, &tmp) != 0) continue;
                if (!memcmp(tmp.raw, v4_prefix, sizeof(v4_prefix))) memcpy(&addr, tmp.raw + 12, 4);
            }
        }
        api->close_device(ctx);
        if (!addr) continue;
        const char *iface = !strncmp(name, "rdma_", 5) ? name + 5 : name;
        const int n = tp->n_rdma_ports;
        if (n == (int)(sizeof(tp->rdma_ports) / sizeof(tp->rdma_ports[0]))) break;
        snprintf(tp->rdma_ports[n].iface, sizeof(tp->rdma_ports[n].iface), "%s", iface);
        tp->rdma_ports[n].addr = addr;
        tp->n_rdma_ports = n + 1;
        const size_t off = strlen(tp->rdma_ifaces);
        if (off + strlen(iface) + 2 < sizeof(tp->rdma_ifaces))
            snprintf(tp->rdma_ifaces + off, sizeof(tp->rdma_ifaces) - off, "%s%s",
                     off ? "," : "", iface);
    }
    api->free_device_list(devs);
}

static uint32_t tp_rdma_worker_port_addr(const ds4_tp *tp) {
    if (tp->n_rdma_ports == 0) return 0;
    struct sockaddr_storage ss = {0};
    socklen_t len = sizeof(ss);
    char iface[IF_NAMESIZE] = "";
    if (tp->control_fd >= 0 && getpeername(tp->control_fd, (struct sockaddr *)&ss, &len) == 0 &&
        ss.ss_family == AF_INET &&
        tp_route_iface(tp, ((const struct sockaddr_in *)&ss)->sin_addr.s_addr, iface, sizeof(iface))) {
        for (int i = 0; i < tp->n_rdma_ports; i++)
            if (!strcmp(tp->rdma_ports[i].iface, iface)) return tp->rdma_ports[i].addr;
    }
    len = sizeof(ss);
    if (tp->control_fd >= 0 && getsockname(tp->control_fd, (struct sockaddr *)&ss, &len) == 0 &&
        ss.ss_family == AF_INET) {
        const uint32_t a = ((const struct sockaddr_in *)&ss)->sin_addr.s_addr;
        for (int i = 0; i < tp->n_rdma_ports; i++)
            if (tp->rdma_ports[i].addr == a) return a;
    }
    return tp->rdma_ports[0].addr;
}

static int tp_rdma_usable(ds4_tp_verbs_api *api, const ds4_tp_options *opt,
                          char *why, size_t whylen) {
    int num = 0;
    struct ibv_device **devs = api->get_device_list(&num);
    if (!devs) {
        snprintf(why, whylen, "no verbs devices");
        return 0;
    }
    int active = 0, usable = 0;
    char active_name[64] = "";
    for (int i = 0; i < num && !usable; i++) {
        const char *name = api->get_device_name(devs[i]);
        if (!tp_rdma_device_listed(opt->rdma_device, name)) continue;
        struct ibv_context *ctx = api->open_device(devs[i]);
        if (!ctx) continue;
        struct ibv_port_attr pa = {0};
        if (api->query_port(ctx, 1, &pa) == 0 &&
            (pa.state == IBV_PORT_ACTIVE || opt->rdma_device)) {
            active++;
            snprintf(active_name, sizeof(active_name), "%s", name);
            if (opt->rdma_gid_index_set) {
                usable = 1;
            } else {
                for (int g = 0; g < pa.gid_tbl_len && !usable; g++) {
                    union ibv_gid tmp;
                    if (api->query_gid(ctx, 1, g, &tmp) != 0) continue;
                    static const uint8_t v4_prefix[12] =
                        { 0,0,0,0, 0,0,0,0, 0,0, 0xff,0xff };
                    if (!memcmp(tmp.raw, v4_prefix, sizeof(v4_prefix))) usable = 1;
                }
            }
        }
        api->close_device(ctx);
    }
    api->free_device_list(devs);
    if (usable) return 1;
    if (!active)
        snprintf(why, whylen, "no Thunderbolt port is active");
    else
        snprintf(why, whylen,
                 "%s has no IPv4 of its own, so no IPv4-mapped GID; give the "
                 "Thunderbolt interface an address (a self-assigned 169.254 one "
                 "is enough) and take it out of the Thunderbolt Bridge",
                 active_name);
    return 0;
}
#endif

#ifdef __linux__
static int tp_rdma_linux_gid(ds4_tp *tp, struct ibv_context *ctx,
                              const struct ibv_port_attr *port,
                              union ibv_gid *gid, int *index) {
    struct sockaddr_storage local = {0};
    socklen_t len = sizeof(local);
    union ibv_gid address = {0};
    bool have_address = getsockname(tp->control_fd, (struct sockaddr *)&local, &len) == 0;
    if (have_address && local.ss_family == AF_INET) {
        address.raw[10] = address.raw[11] = 0xff;
        memcpy(address.raw + 12, &((struct sockaddr_in *)&local)->sin_addr, 4);
    } else if (have_address && local.ss_family == AF_INET6) {
        memcpy(address.raw, &((struct sockaddr_in6 *)&local)->sin6_addr, 16);
    } else {
        have_address = false;
    }
    int best = 0;
    const int first = tp->opt.rdma_gid_index_set ? tp->opt.rdma_gid_index : 0;
    if (first < 0 || first >= port->gid_tbl_len || first > UINT8_MAX) return 0;
    const int end = tp->opt.rdma_gid_index_set ? first + 1 : port->gid_tbl_len;
    for (int i = first; i < end && i <= UINT8_MAX; i++) {
        struct ibv_gid_entry entry = {0};
        if (tp->rdma.api.query_gid_ex(ctx, 1, (uint32_t)i, &entry, 0, sizeof(entry)) ||
            entry.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
        const union ibv_gid zero = {0};
        if (!memcmp(entry.gid.raw, zero.raw, sizeof(zero.raw))) continue;
        const int score = have_address && !memcmp(entry.gid.raw, address.raw, 16) ? 2 : 1;
        if (score > best) {
            *gid = entry.gid;
            *index = i;
            best = score;
        }
    }
    return best;
}
#endif

static enum ibv_qp_type tp_rdma_qp_type(void) {
#ifdef __APPLE__
    return IBV_QPT_UC;
#else
    return IBV_QPT_RC;
#endif
}

#ifndef __linux__
static void tp_rdma_log_link(const ds4_tp_rdma *r, const char *said_as) {
    static const struct { uint8_t code; uint32_t lanes; } widths[] = {
        {1, 1}, {2, 4}, {4, 8}, {8, 12}, {16, 2},
    };
    static const struct { uint8_t code; double gbps; } speeds[] = {
        {1, 2.5}, {2, 5.0}, {4, 10.0}, {8, 10.0}, {16, 14.0}, {32, 25.0},
        {64, 50.0}, {128, 100.0},
    };
    uint32_t lanes = 0;
    double gbps = 0.0;
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
        if (widths[i].code == r->port.active_width) lanes = widths[i].lanes;
    for (size_t i = 0; i < sizeof(speeds) / sizeof(speeds[0]); i++)
        if (speeds[i].code == r->port.active_speed) gbps = speeds[i].gbps;
    if (!lanes || gbps <= 0.0) return;
    const char *layer = r->port.link_layer == IBV_LINK_LAYER_THUNDERBOLT ? "Thunderbolt" :
                        r->port.link_layer == IBV_LINK_LAYER_ETHERNET ? "Ethernet" :
                        r->port.link_layer == IBV_LINK_LAYER_INFINIBAND ? "InfiniBand" : "unknown";
    TP_SAY(said_as, "rdma link %s: %s, %u lanes at %g Gb/s (%g Gb/s)\n",
           r->api.get_device_name(r->ctx->device), layer, lanes, gbps, lanes * gbps);
    {
        char event[256];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "link", "device");
        ds4_json_text(&j, "device", r->api.get_device_name(r->ctx->device));
        ds4_json_text(&j, "layer", layer);
        ds4_json_uint(&j, "lanes", lanes);
        ds4_json_double(&j, "gbps", lanes * gbps);
        ds4_json_send(&j);
    }
}
#endif

static void tp_rdma_emit_cable(const ds4_tp *tp, uint32_t cable_idx,
                               const ds4_tp_rdma *r, uint32_t peer_addr) {
    const char *dev = (r && r->ctx && r->ctx->device && r->api.get_device_name)
        ? r->api.get_device_name(r->ctx->device) : NULL;
    if (!dev || !dev[0]) return;
    const uint8_t *g = r->gid.raw;
    char event[384], mine[INET_ADDRSTRLEN], pa_text[INET_ADDRSTRLEN] = "";
    if (peer_addr) inet_ntop(AF_INET, &peer_addr, pa_text, sizeof pa_text);
    snprintf(mine, sizeof mine, "%u.%u.%u.%u", g[12], g[13], g[14], g[15]);
    ds4_json j;
    ds4_json_init(&j, event, sizeof event, "link", "cable");
    ds4_json_uint(&j, "rank", tp->self_rank);
    ds4_json_uint(&j, "peerRank", tp->peer_rank);
    ds4_json_uint(&j, "cable", cable_idx);
    ds4_json_text(&j, "device", dev);
    ds4_json_text(&j, "mine", mine);
    ds4_json_text(&j, "peer", pa_text);
    ds4_json_send(&j);
}

static int tp_rdma_setup_queues(ds4_tp_rdma *r, const char *said_as, char *err, size_t errlen) {
    r->pd = r->api.alloc_pd(r->ctx);
    if (!r->pd) {
        tp_set_err(err, errlen, "tp rdma: alloc_pd failed");
        return 0;
    }
    {
        struct ibv_device_attr da;
        memset(&da, 0, sizeof(da));
        if (r->api.query_device && r->api.query_device(r->ctx, &da) == 0) {
            TP_SAY(said_as, "rdma device limits: max_qp_wr %d, max_sge %d, max_cqe %d, max_mr_size %llu\n",
                   da.max_qp_wr, da.max_sge, da.max_cqe, (unsigned long long)da.max_mr_size);
        }
    }
    r->cq = r->api.create_cq(r->ctx, 512, NULL, NULL, 0);
    if (!r->cq) {
        tp_set_err(err, errlen, "tp rdma: create_cq failed");
        return 0;
    }
    struct ibv_qp_init_attr qia = {0};
    qia.send_cq = r->cq;
    qia.recv_cq = r->cq;
    qia.qp_type = tp_rdma_qp_type();
    qia.cap.max_send_wr = tp_rdma_queue_frames();
    qia.cap.max_recv_wr = tp_rdma_queue_frames();
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 0;
    r->qp = r->api.create_qp(r->pd, &qia);
    if (!r->qp) {
        qia.cap.max_send_wr = 256;
        qia.cap.max_recv_wr = 64;
        r->qp = r->api.create_qp(r->pd, &qia);
    }
    if (!r->qp) {
        tp_set_err(err, errlen, "tp rdma: create_qp: %s", strerror(errno));
        return 0;
    }
    r->max_inline = qia.cap.max_inline_data;
    r->recv_depth = qia.cap.max_recv_wr ? qia.cap.max_recv_wr : 64u;
    r->send_depth = qia.cap.max_send_wr ? qia.cap.max_send_wr : 256u;
    if (r->recv_depth > 4096u) r->recv_depth = 4096u;
    if (r->send_depth > 4096u) r->send_depth = 4096u;

    const int mutex_error = pthread_mutex_init(&r->post_lock, NULL);
    if (mutex_error) {
        tp_set_err(err, errlen, "tp rdma: post mutex: %s", strerror(mutex_error));
        return 0;
    }
    r->post_lock_ready = true;
    return 1;
}

#ifndef __linux__
static int tp_rdma_open_cables(ds4_tp *tp, char *err, size_t errlen) {
    static const uint8_t v4_prefix[12] = { 0,0,0,0, 0,0,0,0, 0,0, 0xff,0xff };
    ds4_tp_rdma *r0 = &tp->rdma;
    uint32_t my0 = 0;
    memcpy(&my0, r0->gid.raw + 12, 4);
    struct { uint32_t mine, peer; uint64_t key; } pair[8];
    uint32_t n = 0;
    if (tp->n_cable_pairs > 0) {
        for (uint32_t i = 1; i < tp->n_cable_pairs; i++) {
            pair[n].mine = tp->cable_pair[i].mine;
            pair[n].peer = tp->cable_pair[i].peer;
            pair[n].key = n;
            n++;
        }
    }
    for (uint32_t i = 0; tp->n_cable_pairs == 0 && i < tp->n_peer_ports && n < 8u; i++) {
        const uint32_t a = tp->peer_ports[i];
        if (!a || a == tp->peer_rdma_addr) continue;
        char iface[IF_NAMESIZE] = "";
        if (!tp_route_iface(tp, a, iface, sizeof(iface))) continue;
        uint32_t mine = 0;
        for (int k = 0; k < tp->n_rdma_ports && !mine; k++)
            if (!strcmp(tp->rdma_ports[k].iface, iface)) mine = tp->rdma_ports[k].addr;
        if (!mine || mine == my0) continue;
        bool dup = false;
        for (uint32_t j = 0; j < n; j++) if (pair[j].mine == mine || pair[j].peer == a) dup = true;
        if (dup) continue;
        pair[n].mine = mine;
        pair[n].peer = a;
        const uint32_t lo = ntohl(mine) < ntohl(a) ? ntohl(mine) : ntohl(a);
        const uint32_t hi = ntohl(mine) < ntohl(a) ? ntohl(a) : ntohl(mine);
        pair[n].key = ((uint64_t)lo << 32) | hi;
        n++;
    }
    for (uint32_t i = 1; tp->n_cable_pairs == 0 && i < n; i++)
        for (uint32_t j = i; j > 0 && pair[j - 1u].key > pair[j].key; j--) {
            __typeof__(pair[0]) t = pair[j]; pair[j] = pair[j - 1u]; pair[j - 1u] = t;
        }
    const uint32_t cap = tp->cable_cap ? tp->cable_cap : DS4_TP_MAX_CABLES;
    for (uint32_t i = 0; i < n && tp->n_cables < cap && tp->n_cables < DS4_TP_MAX_CABLES; i++) {
        ds4_tp_rdma *r = &tp->cable[tp->n_cables - 1u];
        memset(r, 0, sizeof(*r));
        r->api = r0->api;
        int num = 0;
        struct ibv_device **devs = r->api.get_device_list(&num);
        if (!devs) break;
        for (int d = 0; d < num && !r->ctx; d++) {
            struct ibv_context *ctx = r->api.open_device(devs[d]);
            if (!ctx) continue;
            struct ibv_port_attr pa = {0};
            int gi = -1;
            union ibv_gid gid;
            memset(&gid, 0, sizeof(gid));
            if (r->api.query_port(ctx, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE) {
                for (int g = 0; g < pa.gid_tbl_len && gi < 0; g++) {
                    union ibv_gid tmp;
                    if (r->api.query_gid(ctx, 1, g, &tmp) != 0) continue;
                    if (memcmp(tmp.raw, v4_prefix, sizeof(v4_prefix)) != 0) continue;
                    uint32_t a;
                    memcpy(&a, tmp.raw + 12, 4);
                    if (a == pair[i].mine) { gi = g; gid = tmp; }
                }
            }
            if (gi < 0) { r->api.close_device(ctx); continue; }
            r->ctx = ctx;
            r->port = pa;
            r->gid = gid;
            r->gid_index = gi;
        }
        r->api.free_device_list(devs);
        if (!r->ctx) {
            char a[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &pair[i].mine, a, sizeof(a));
            TP_SAY(tp->opt.said_as, "cable %u of the link rank %d -> rank %d: port %s has no open device; "
                   "the link keeps %u cable%s\n", tp->n_cables, tp->self_rank, tp->peer_rank,
                   a, tp->n_cables, tp->n_cables == 1 ? "" : "s");
            {
                char event[320];
                ds4_json j;
                ds4_json_init(&j, event, sizeof event, "link", "unused");
                ds4_json_uint(&j, "rank", tp->self_rank);
                ds4_json_uint(&j, "peerRank", tp->peer_rank);
                ds4_json_uint(&j, "cable", tp->n_cables);
                ds4_json_text(&j, "mine", a);
                ds4_json_uint(&j, "found", 0);
                ds4_json_send(&j);
            }
            break;
        }
        if (!tp_rdma_setup_queues(r, tp->opt.said_as, err, errlen)) return 0;
        tp->cable_peer_addr[tp->n_cables] = pair[i].peer;
        tp->cable_orig_idx[tp->n_cables] = tp->n_cables;
        tp_rdma_log_link(r, tp->opt.said_as);
        {
            const uint8_t *g = r->gid.raw;
            char pa_text[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &pair[i].peer, pa_text, sizeof(pa_text));
            TP_SAY(tp->opt.said_as, "rdma link rank %d -> rank %d, cable %u: device %s, GID %d "
                   "(%u.%u.%u.%u) to the peer's %s\n",
                   tp->self_rank, tp->peer_rank, tp->n_cables,
                   r->api.get_device_name(r->ctx->device), r->gid_index,
                   g[12], g[13], g[14], g[15], pa_text);
            tp_rdma_emit_cable(tp, tp->n_cables, r, pair[i].peer);
        }
        tp->n_cables++;
    }
    if (n + 1u > tp->n_cables && tp->n_cables == cap) {
        TP_SAY(tp->opt.said_as, "rdma link rank %d -> rank %d: %u cable%s by DS4_TP_CABLES, %u found\n",
               tp->self_rank, tp->peer_rank, tp->n_cables, tp->n_cables == 1 ? "" : "s", n + 1u);
        char event[320];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "link", "unused");
        ds4_json_uint(&j, "rank", tp->self_rank);
        ds4_json_uint(&j, "peerRank", tp->peer_rank);
        ds4_json_uint(&j, "cable", tp->n_cables);
        ds4_json_uint(&j, "found", n + 1u);
        ds4_json_send(&j);
    }
    return 1;
}
#endif

#if defined(DS4_TP_HAVE_VERBS) && !defined(__linux__)
static int tp_rdma_cables_agree(ds4_tp *tp, char *err, size_t errlen) {
    struct { uint32_t n; struct { uint32_t mine, peer; } p[8]; } mine, theirs;
    memset(&mine, 0, sizeof(mine));
    memset(&theirs, 0, sizeof(theirs));
    for (uint32_t i = 0; i < tp->n_peer_ports && mine.n < 8u; i++) {
        const uint32_t a = tp->peer_ports[i];
        if (!a) continue;
        char iface[IF_NAMESIZE] = "";
        if (!tp_route_iface(tp, a, iface, sizeof(iface))) continue;
        uint32_t my = 0;
        for (int k = 0; k < tp->n_rdma_ports && !my; k++)
            if (!strcmp(tp->rdma_ports[k].iface, iface)) my = tp->rdma_ports[k].addr;
        if (!my) continue;
        bool dup = false;
        for (uint32_t j = 0; j < mine.n; j++) if (mine.p[j].mine == my || mine.p[j].peer == a) dup = true;
        if (dup) continue;
        mine.p[mine.n].mine = my;
        mine.p[mine.n].peer = a;
        mine.n++;
    }
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_CABLES, &mine, sizeof(mine))) {
        tp_set_err(err, errlen, "tp rdma: cables send failed");
        return 0;
    }
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) || type != DS4_TP_FRAME_CABLES ||
        bytes != sizeof(theirs) || !tp_read_full(tp->control_fd, &theirs, sizeof(theirs))) {
        tp_set_err(err, errlen, "tp rdma: cables recv failed");
        return 0;
    }
    struct { uint32_t mine, peer; uint64_t key; } agreed[8];
    uint32_t n = 0;
    for (uint32_t i = 0; i < mine.n && i < 8u; i++) {
        bool both = false;
        for (uint32_t j = 0; j < theirs.n && j < 8u; j++)
            if (theirs.p[j].mine == mine.p[i].peer && theirs.p[j].peer == mine.p[i].mine) both = true;
        if (!both) continue;
        agreed[n].mine = mine.p[i].mine;
        agreed[n].peer = mine.p[i].peer;
        const uint32_t lo = ntohl(agreed[n].mine) < ntohl(agreed[n].peer) ? ntohl(agreed[n].mine) : ntohl(agreed[n].peer);
        const uint32_t hi = ntohl(agreed[n].mine) < ntohl(agreed[n].peer) ? ntohl(agreed[n].peer) : ntohl(agreed[n].mine);
        agreed[n].key = ((uint64_t)lo << 32) | hi;
        n++;
    }
    for (uint32_t i = 1; i < n; i++)
        for (uint32_t j = i; j > 0 && agreed[j - 1u].key > agreed[j].key; j--) {
            __typeof__(agreed[0]) t = agreed[j]; agreed[j] = agreed[j - 1u]; agreed[j - 1u] = t;
        }
    const uint32_t cap = tp->cable_cap ? tp->cable_cap : DS4_TP_MAX_CABLES;
    tp->n_cable_pairs = 0;
    for (uint32_t i = 0; i < n && tp->n_cable_pairs < cap; i++) {
        tp->cable_pair[tp->n_cable_pairs].mine = agreed[i].mine;
        tp->cable_pair[tp->n_cable_pairs].peer = agreed[i].peer;
        tp->n_cable_pairs++;
    }
    if (tp->n_cable_pairs == 0) {
        TP_SAY(tp->opt.said_as, "link rank %d -> rank %d: the ends found no cable in common (%u here, %u there); "
               "the link takes the older rule\n", tp->self_rank, tp->peer_rank, mine.n, theirs.n);
        return 1;
    }
    char text[256] = "";
    for (uint32_t i = 0; i < tp->n_cable_pairs; i++) {
        char a[INET_ADDRSTRLEN] = "?", b[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &tp->cable_pair[i].mine, a, sizeof(a));
        inet_ntop(AF_INET, &tp->cable_pair[i].peer, b, sizeof(b));
        const size_t off = strlen(text);
        snprintf(text + off, sizeof(text) - off, "%s%s-%s", i ? ", " : "", a, b);
    }
    TP_SAY(tp->opt.said_as, "link rank %d -> rank %d: %u cable%s agreed (%s)%s\n", tp->self_rank,
           tp->peer_rank, tp->n_cable_pairs, tp->n_cable_pairs == 1 ? "" : "s", text,
           n > tp->n_cable_pairs ? ", capped" : "");
    return 1;
}
#endif

static int tp_rdma_open(ds4_tp *tp, char *err, size_t errlen) {
    ds4_tp_rdma *r = &tp->rdma;
    int num = 0;
    struct ibv_device **devs = r->api.get_device_list(&num);
    if (!devs || num == 0) {
        tp_set_err(err, errlen, "tp rdma: no verbs devices");
        if (devs) r->api.free_device_list(devs);
        return 0;
    }
    const char *want_name = tp->opt.rdma_device;
    char states[256] = "";
#ifdef __linux__
    int best = 0, candidates = 0;
    for (int i = 0; i < num; i++) {
        const char *name = r->api.get_device_name(devs[i]);
        if (want_name && strcmp(want_name, name)) continue;
        struct ibv_context *ctx = r->api.open_device(devs[i]);
        if (!ctx) continue;
        struct ibv_port_attr pa = {0};
        union ibv_gid gid;
        int index = -1;
        const int score = !r->api.query_port(ctx, 1, &pa) && pa.state == IBV_PORT_ACTIVE &&
            pa.link_layer == IBV_LINK_LAYER_ETHERNET ? tp_rdma_linux_gid(tp, ctx, &pa, &gid, &index) : 0;
        if (score) candidates++;
        if (score > best) {
            if (r->ctx) r->api.close_device(r->ctx);
            r->ctx = ctx;
            r->port = pa;
            r->gid = gid;
            r->gid_index = index;
            best = score;
            snprintf(states, sizeof(states), "%s", name);
        } else {
            r->api.close_device(ctx);
        }
    }
    r->api.free_device_list(devs);
    if (!best || (!want_name && best == 1 && candidates > 1)) {
        tp_set_err(err, errlen,
            "tp rdma: %s; use the direct RoCE address for --coordinator, or select --rdma-device and --rdma-gid-index",
            best ? "multiple active ports, none matches the control address" : "no active RoCEv2 GID for the requested device/index");
        return 0;
    }
    TP_SAY(tp->opt.said_as, "rdma device %s, RoCEv2 GID %d, RC\n", states, r->gid_index);
#else
    char link_name[64] = "";
    if (want_name && strchr(want_name, ',')) {
        const char *p = want_name;
        for (uint32_t k = 0; k < tp->link_index && p; k++) {
            p = strchr(p, ',');
            if (p) p++;
        }
        const size_t len = p ? strcspn(p, ",") : 0;
        if (!p || len == 0 || len >= sizeof(link_name)) {
            tp_set_err(err, errlen, "tp rdma: --rdma-device %s names no device for "
                       "the link from rank %d to rank %d", want_name, tp->self_rank,
                       tp->peer_rank);
            r->api.free_device_list(devs);
            return 0;
        }
        memcpy(link_name, p, len);
        link_name[len] = '\0';
        want_name = link_name;
    }
    union ibv_gid control = {0};
    bool have_control = false;
    char control_addr[INET_ADDRSTRLEN] = "";
    {
        struct sockaddr_storage local = {0};
        socklen_t len = sizeof(local);
        if (tp->control_fd >= 0 &&
            getsockname(tp->control_fd, (struct sockaddr *)&local, &len) == 0 &&
            local.ss_family == AF_INET) {
            const struct in_addr a = ((struct sockaddr_in *)&local)->sin_addr;
            control.raw[10] = control.raw[11] = 0xff;
            memcpy(control.raw + 12, &a, 4);
            inet_ntop(AF_INET, &a, control_addr, sizeof(control_addr));
            have_control = true;
        }
    }
    static const uint8_t v4_prefix[12] = { 0,0,0,0, 0,0,0,0, 0,0, 0xff,0xff };
    int active = 0, usable = 0;
    char usable_names[256] = "";
    struct {
        struct ibv_context *ctx;
        struct ibv_port_attr port;
        union ibv_gid gid;
        int gid_index;
        bool match;
        char name[64];
    } cand[8];
    int n_cand = 0, chosen = -1;
    for (int i = 0; i < num; i++) {
        const char *name = r->api.get_device_name(devs[i]);
        if (want_name && strcmp(want_name, name) != 0) continue;
        struct ibv_context *ctx = r->api.open_device(devs[i]);
        if (!ctx) continue;
        struct ibv_port_attr pa = {0};
        if (r->api.query_port(ctx, 1, &pa) != 0 ||
            !(pa.state == IBV_PORT_ACTIVE || want_name)) {
            size_t off = strlen(states);
            snprintf(states + off, sizeof(states) - off, "%s%s=%d",
                     off ? ", " : "", name, (int)pa.state);
            r->api.close_device(ctx);
            continue;
        }
        active++;
        int v4_index = -1, match_index = -1;
        union ibv_gid v4_gid = {0}, match_gid = {0};
        if (!tp->opt.rdma_gid_index_set) {
            for (int g = 0; g < pa.gid_tbl_len && match_index < 0; g++) {
                union ibv_gid tmp;
                if (r->api.query_gid(ctx, 1, g, &tmp) != 0) continue;
                if (memcmp(tmp.raw, v4_prefix, sizeof(v4_prefix)) != 0) continue;
                if (v4_index < 0) {
                    v4_index = g;
                    v4_gid = tmp;
                }
                if (have_control && !memcmp(tmp.raw, control.raw, sizeof(tmp.raw))) {
                    match_index = g;
                    match_gid = tmp;
                }
            }
            if (v4_index < 0) {
                r->api.close_device(ctx);
                continue;
            }
        }
        usable++;
        size_t off = strlen(usable_names);
        snprintf(usable_names + off, sizeof(usable_names) - off, "%s%s",
                 off ? ", " : "", name);
        if (n_cand == (int)(sizeof(cand) / sizeof(cand[0]))) {
            r->api.close_device(ctx);
            continue;
        }
        cand[n_cand].ctx = ctx;
        cand[n_cand].port = pa;
        cand[n_cand].gid = match_index >= 0 ? match_gid : v4_gid;
        cand[n_cand].gid_index = match_index >= 0 ? match_index : v4_index;
        cand[n_cand].match = match_index >= 0;
        snprintf(cand[n_cand].name, sizeof(cand[n_cand].name), "%s", name);
        if (match_index >= 0 && chosen < 0) chosen = n_cand;
        n_cand++;
    }
    r->api.free_device_list(devs);
    if (n_cand == 0 && active) {
        tp_set_err(err, errlen,
                   "tp rdma: no IPv4-mapped GID on the active port; give the "
                   "Thunderbolt interface its own IPv4 (e.g. sudo ifconfig en1 "
                   "inet 10.99.0.2/30 alias) on both machines");
        return 0;
    }
    if (n_cand == 0) {
        tp_set_err(err, errlen,
                   "tp rdma: no device with an active port (%s); is the peer up "
                   "and rdma_ctl enabled on both machines?", states);
        return 0;
    }
    bool matched = chosen >= 0;
    if (tp->n_cable_pairs > 0 && !want_name && !tp->opt.rdma_gid_index_set) {
        int pick = -1;
        for (int c = 0; c < n_cand && pick < 0; c++) {
            uint32_t a;
            memcpy(&a, cand[c].gid.raw + 12, 4);
            if (a == tp->cable_pair[0].mine) pick = c;
        }
        if (pick >= 0) {
            chosen = pick;
            matched = true;
            tp->peer_rdma_addr = tp->cable_pair[0].peer;
        } else {
            TP_SAY(tp->opt.said_as, "the agreed cable 0 names a port this side did not open; "
                   "the link takes the older rule\n");
        }
    }
    const bool agreed0 = tp->n_cable_pairs > 0 && matched && chosen >= 0 &&
        !want_name && !tp->opt.rdma_gid_index_set;
    if (n_cand > 1 && !want_name && !tp->opt.rdma_gid_index_set && !agreed0) {
        int pick = -1;
        char why[160] = "";
        if (tp->opt.role == DS4_TP_WORKER) {
            for (int c = 0; c < n_cand && pick < 0; c++) {
                uint32_t a;
                memcpy(&a, cand[c].gid.raw + 12, 4);
                if (tp->rdma_addr && a == tp->rdma_addr) pick = c;
            }
            if (pick < 0) pick = chosen >= 0 ? chosen : 0;
        } else if (tp->peer_rdma_addr) {
            char iface[IF_NAMESIZE] = "";
            char peer_text[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &tp->peer_rdma_addr, peer_text, sizeof(peer_text));
            if (!tp_route_iface(tp, tp->peer_rdma_addr, iface, sizeof(iface))) {
                if (chosen >= 0) {
                    TP_SAY(tp->opt.said_as, "the worker's port %s routes through %s here, not a "
                           "usable Thunderbolt port; the link takes the control "
                           "address's %s\n",
                           peer_text, iface[0] ? iface : "no interface", cand[chosen].name);
                    pick = chosen;
                } else {
                    snprintf(why, sizeof(why), "the worker's port %s routes through %s here, "
                             "not a usable Thunderbolt port", peer_text,
                             iface[0] ? iface : "no interface");
                }
            } else {
                for (int c = 0; c < n_cand && pick < 0; c++) {
                    const char *ci = !strncmp(cand[c].name, "rdma_", 5) ? cand[c].name + 5 : cand[c].name;
                    if (!strcmp(ci, iface)) pick = c;
                }
                if (pick < 0)
                    snprintf(why, sizeof(why), "the worker's port %s routes through %s here, "
                             "which is not among them", peer_text, iface);
                else if (pick != chosen)
                    TP_SAY(tp->opt.said_as, "rdma link follows the worker's port %s, routed "
                           "through %s here%s%s\n",
                           peer_text, iface, chosen >= 0 ? ", not the control address's " : "",
                           chosen >= 0 ? cand[chosen].name : "");
            }
        }
        if (pick < 0 && why[0]) {
            for (int c = 0; c < n_cand; c++) r->api.close_device(cand[c].ctx);
            tp_set_err(err, errlen, "tp rdma: %d Thunderbolt ports are active (%s) and %s; "
                       "is the cable that joins the two machines up, and its port free of "
                       "the Thunderbolt Bridge?", usable, usable_names, why);
            return 0;
        }
        if (pick >= 0) {
            chosen = pick;
            matched = true;
        }
    }
    if (!matched && n_cand > 1 && !want_name && !tp->opt.rdma_gid_index_set && !agreed0) {
        for (int c = 0; c < n_cand; c++) r->api.close_device(cand[c].ctx);
        tp_set_err(err, errlen,
                   "tp rdma: %d Thunderbolt ports are active (%s) and none carries "
                   "this link's control address%s%s; dial the peer at the address of "
                   "the cable that joins the two machines, or name the port with "
                   "--rdma-device", usable, usable_names,
                   have_control ? " " : "", control_addr);
        return 0;
    }
    if (chosen < 0) chosen = 0;
    for (int c = 0; c < n_cand; c++)
        if (c != chosen) r->api.close_device(cand[c].ctx);
    r->ctx = cand[chosen].ctx;
    r->port = cand[chosen].port;
    r->gid = cand[chosen].gid;
    r->gid_index = cand[chosen].gid_index;
    TP_SAY(tp->opt.said_as, "rdma device %s (port state %d)\n",
           r->api.get_device_name(r->ctx->device), (int)r->port.state);
    if (tp->opt.rdma_gid_index_set) {
        r->gid_index = tp->opt.rdma_gid_index;
        if (r->api.query_gid(r->ctx, 1, r->gid_index, &r->gid) != 0) {
            tp_set_err(err, errlen, "tp rdma: query_gid(%d): %s",
                       r->gid_index, strerror(errno));
            return 0;
        }
    }
    tp_rdma_log_link(r, tp->opt.said_as);
#endif
    {
        const uint8_t *g = r->gid.raw;
        const int peer = tp->peer_rank;
        const int self = tp->self_rank;
        char pa_text[INET_ADDRSTRLEN] = "";
        if (tp->peer_rdma_addr) inet_ntop(AF_INET, &tp->peer_rdma_addr, pa_text, sizeof(pa_text));
        TP_SAY(tp->opt.said_as, "rdma link rank %d -> rank %d: device %s, GID %d "
               "(%u.%u.%u.%u)%s%s\n",
               self, peer, r->api.get_device_name(r->ctx->device), r->gid_index,
               g[12], g[13], g[14], g[15], pa_text[0] ? " to the peer's " : "", pa_text);
    }
    if (!tp_rdma_setup_queues(r, tp->opt.said_as, err, errlen)) return 0;
    tp->n_cables = 1;
    tp->cable_peer_addr[0] = tp->peer_rdma_addr;
    tp->cable_orig_idx[0] = 0;
    tp_rdma_emit_cable(tp, 0u, r, tp->peer_rdma_addr);
#ifndef __linux__
    return tp_rdma_open_cables(tp, err, errlen);
#else
    return 1;
#endif
}

#define DS4_TP_RDMA_WARM_WR_TAG (UINT64_C(1) << 62)

static const char *tp_wc_status_str(int status);

static int tp_rdma_posted_barrier(ds4_tp *tp, uint32_t tag) {
    uint32_t t = 0, b = 0, theirs = 0;
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_POSTED, &tag, sizeof(tag))) return 0;
    if (!tp_read_frame_header(tp->control_fd, &t, &b) ||
        t != DS4_TP_FRAME_RDMA_POSTED || b != sizeof(theirs) ||
        !tp_read_full(tp->control_fd, &theirs, sizeof(theirs)) || theirs != tag) {
        return 0;
    }
    return 1;
}

static int tp_rdma_warm_up(ds4_tp *tp, ds4_tp_rdma *r, char *err, size_t errlen) {
    uint8_t *wsend = tp->slab + tp->batch_out_off;
    uint8_t *wrecv = tp->slab + tp->batch_in_off;
    const uint32_t bytes = DS4_TP_RDMA_MAX_MSG;
    memset(wsend, 0x5A, bytes);
    memset(wrecv, 0, bytes);
    struct ibv_sge rsge = {
        .addr = (uintptr_t)wrecv, .length = bytes, .lkey = r->mr->lkey,
    };
    struct ibv_recv_wr rwr;
    memset(&rwr, 0, sizeof(rwr));
    rwr.wr_id = DS4_TP_RDMA_WARM_WR_TAG;
    rwr.sg_list = &rsge;
    rwr.num_sge = 1;
    struct ibv_recv_wr *bad_r = NULL;
    if (ibv_post_recv(r->qp, &rwr, &bad_r) != 0) {
        tp_set_err(err, errlen, "tp rdma: warm-up post_recv: %s", strerror(errno));
        return 0;
    }
    if (!tp_rdma_posted_barrier(tp, 0xfeedu)) {
        tp_set_err(err, errlen, "tp rdma: warm-up posted barrier failed");
        return 0;
    }
    int got_recv = 0, peer_got = 0, attempts = 0;
    bool warm_send_done = false;
    const bool reliable = tp_rdma_qp_type() == IBV_QPT_RC;
    for (int attempt = 0; attempt < (reliable ? 1 : 20) && !(got_recv && peer_got); attempt++) {
        attempts = attempt + 1;
        int send_done = peer_got;
        if (!peer_got) {
            struct ibv_sge ssge = {
                .addr = (uintptr_t)wsend, .length = bytes, .lkey = r->mr->lkey,
            };
            struct ibv_send_wr swr;
            memset(&swr, 0, sizeof(swr));
            swr.wr_id = DS4_TP_RDMA_WARM_WR_TAG;
            swr.sg_list = &ssge;
            swr.num_sge = 1;
            swr.opcode = IBV_WR_SEND;
            swr.send_flags = IBV_SEND_SIGNALED;
            struct ibv_send_wr *bad_s = NULL;
            if (ibv_post_send(r->qp, &swr, &bad_s) != 0) {
                tp_set_err(err, errlen, "tp rdma: warm-up post_send: %s", strerror(errno));
                return 0;
            }
        }
        const double deadline = tp_now_sec() + (reliable ? tp->gate_timeout_ms / 1000.0 : 0.1);
        while (tp_now_sec() < deadline && !(send_done && got_recv)) {
            struct ibv_wc wc[8];
            int n = ibv_poll_cq(r->cq, 8, wc);
            if (n < 0) {
                tp_set_err(err, errlen, "tp rdma: warm-up poll_cq failed");
                return 0;
            }
            for (int i = 0; i < n; i++) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    tp_set_err(err, errlen, "tp rdma: warm-up completion error: %s",
                               tp_wc_status_str(wc[i].status));
                    return 0;
                }
                if (wc[i].wr_id != DS4_TP_RDMA_WARM_WR_TAG) continue;
                if (wc[i].opcode & IBV_WC_RECV) got_recv = 1;
                else send_done = 1;
            }
        }
        warm_send_done = send_done != 0;
        uint32_t mine = (uint32_t)got_recv, theirs = 0, t = 0, b = 0;
        if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_WARM, &mine, sizeof(mine)) ||
            !tp_read_frame_header(tp->control_fd, &t, &b) ||
            t != DS4_TP_FRAME_RDMA_WARM || b != sizeof(theirs) ||
            !tp_read_full(tp->control_fd, &theirs, sizeof(theirs))) {
            tp_set_err(err, errlen, "tp rdma: warm-up status exchange failed");
            return 0;
        }
        peer_got = theirs != 0;
    }
    if (!(got_recv && peer_got) || (reliable && !warm_send_done)) {
        tp_set_err(err, errlen, "tp rdma: warm-up failed after %d attempts (recv %d, peer %d)",
                   attempts, got_recv, peer_got);
        r->warm_failed = !reliable;
        return 0;
    }
    if (attempts > 1 && !reliable) {
        tp_set_err(err, errlen,
                   "tp rdma: warm-up took %d attempts; a late message of the first could still arrive",
                   attempts);
        r->warm_failed = 1;
        return 0;
    }
    TP_SAY(tp->opt.said_as, "rdma warm-up ok (%d attempt%s), queue depth recv %u send %u\n",
           attempts, attempts == 1 ? "" : "s", r->recv_depth, r->send_depth);
    return 1;
}

static int tp_rdma_post_gate_recv(ds4_tp *tp, uint64_t seq);

static int tp_rdma_recreate_qp(ds4_tp *tp, ds4_tp_rdma *r, char *err, size_t errlen) {
    (void)tp;
    if (r->qp) { r->api.destroy_qp(r->qp); r->qp = NULL; }
    if (r->cq) { r->api.destroy_cq(r->cq); r->cq = NULL; }
    r->cq = r->api.create_cq(r->ctx, 512, NULL, NULL, 0);
    if (!r->cq) {
        tp_set_err(err, errlen, "tp rdma: create_cq (retry) failed");
        return 0;
    }
    struct ibv_qp_init_attr qia = {0};
    qia.send_cq = r->cq;
    qia.recv_cq = r->cq;
    qia.qp_type = tp_rdma_qp_type();
    qia.cap.max_send_wr = tp_rdma_queue_frames();
    qia.cap.max_recv_wr = tp_rdma_queue_frames();
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 0;
    r->qp = r->api.create_qp(r->pd, &qia);
    if (!r->qp) {
        qia.cap.max_send_wr = 256;
        qia.cap.max_recv_wr = 64;
        r->qp = r->api.create_qp(r->pd, &qia);
    }
    if (!r->qp) {
        tp_set_err(err, errlen, "tp rdma: create_qp (retry): %s", strerror(errno));
        return 0;
    }
    r->max_inline = qia.cap.max_inline_data;
    r->recv_depth = qia.cap.max_recv_wr ? qia.cap.max_recv_wr : 64u;
    r->send_depth = qia.cap.max_send_wr ? qia.cap.max_send_wr : 256u;
    if (r->recv_depth > 4096u) r->recv_depth = 4096u;
    if (r->send_depth > 4096u) r->send_depth = 4096u;
    r->send_outstanding = 0;
    r->recv_done = 0;
    return 1;
}

static int tp_rdma_register_and_exchange(ds4_tp *tp, ds4_tp_rdma *r, char *err, size_t errlen) {
    if (!r->mr) {
        r->mr = r->api.reg_mr(r->pd, tp->slab, tp->slab_bytes,
                              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                              IBV_ACCESS_REMOTE_WRITE);
    }
    if (!r->mr) {
        tp_set_err(err, errlen, "tp rdma: reg_mr(%llu bytes): %s",
                   (unsigned long long)tp->slab_bytes, strerror(errno));
        return 0;
    }
    ds4_tp_rdma_info mine = {0};
    mine.slab_base = (uint64_t)(uintptr_t)tp->slab;
    mine.rkey = r->mr->rkey;
    mine.qpn = r->qp->qp_num;
    mine.psn = ((uint32_t)(getpid() ^ (uintptr_t)tp) + r->setup_attempt * 0x1000u) & 0xffffff;
    mine.mtu = (uint32_t)r->port.active_mtu;
    mine.lid = r->port.lid;
    memcpy(mine.gid, r->gid.raw, 16);
    mine.link_layer = r->port.link_layer;
    mine.reliable = tp_rdma_qp_type() == IBV_QPT_RC;
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_INFO, &mine, sizeof(mine))) {
        tp_set_err(err, errlen, "tp rdma: info send failed");
        return 0;
    }
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_RDMA_INFO || bytes != sizeof(r->peer) ||
        !tp_read_full(tp->control_fd, &r->peer, sizeof(r->peer))) {
        tp_set_err(err, errlen, "tp rdma: info recv failed");
        return 0;
    }

    if (r->peer.reliable != mine.reliable || r->peer.link_layer != mine.link_layer) {
        tp_set_err(err, errlen, "tp rdma: incompatible queue-pair transport");
        return 0;
    }
    struct ibv_qp_attr a = {0};
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = 1;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                        IBV_ACCESS_REMOTE_WRITE;
    if (r->api.modify_qp(r->qp, &a,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        tp_set_err(err, errlen, "tp rdma: modify INIT: %s", strerror(errno));
        return 0;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = IBV_MTU_1024;
    int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    if (mine.reliable) {
        if (r->peer.mtu < IBV_MTU_256 || r->peer.mtu > IBV_MTU_4096) {
            tp_set_err(err, errlen, "tp rdma: invalid peer MTU");
            return 0;
        }
        a.path_mtu = (enum ibv_mtu)(mine.mtu < r->peer.mtu ? mine.mtu : r->peer.mtu);
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 12;
        rtr_mask |= IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    }
    a.dest_qp_num = r->peer.qpn;
    a.rq_psn = r->peer.psn;
    a.ah_attr.dlid = (uint16_t)r->peer.lid;
    a.ah_attr.port_num = 1;
    a.ah_attr.is_global = 1;
    memcpy(a.ah_attr.grh.dgid.raw, r->peer.gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)r->gid_index;
    a.ah_attr.grh.hop_limit = 1;
    if (r->api.modify_qp(r->qp, &a, rtr_mask) != 0) {
        tp_set_err(err, errlen, "tp rdma: modify RTR: %s", strerror(errno));
        return 0;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = mine.psn;
    int rts_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
    if (mine.reliable) {
        a.timeout = 14;
        a.retry_cnt = 3;
        a.rnr_retry = 3;
        a.max_rd_atomic = 1;
        rts_mask |= IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
    }
    if (r->api.modify_qp(r->qp, &a, rts_mask) != 0) {
        tp_set_err(err, errlen, "tp rdma: modify RTS: %s", strerror(errno));
        return 0;
    }
    if (tp_gate_max_bytes(tp) > 4ull * DS4_TP_RDMA_MAX_MSG) {
        tp_set_err(err, errlen,
                   "tp rdma: gate vector %llu bytes exceeds four times the driver's "
                   "%u message limit",
                   (unsigned long long)tp_gate_max_bytes(tp), DS4_TP_RDMA_MAX_MSG);
        return 0;
    }
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_READY, NULL, 0)) {
        tp_set_err(err, errlen, "tp rdma: ready send failed");
        return 0;
    }
    uint32_t rtype = 0, rbytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &rtype, &rbytes) ||
        rtype != DS4_TP_FRAME_RDMA_READY || rbytes != 0) {
        tp_set_err(err, errlen, "tp rdma: ready barrier failed");
        return 0;
    }
    if (getenv("DS4_TP_DISABLE_RDMA_WARMUP") == NULL &&
        !tp_rdma_warm_up(tp, r, err, errlen)) return 0;
    return 1;
}

static const char *tp_wc_status_str(int status) {
    static char buf[32];
    snprintf(buf, sizeof(buf), "wc status %d", status);
    return buf;
}
#endif

static uint32_t tp_gate_slot(const ds4_tp *tp, uint64_t seq) {
    const uint32_t per = tp->gates_per_token ? tp->gates_per_token : tp->n_slots;
    uint32_t ordinal = per ? (uint32_t)((seq - 1) % per) : 0u;
    bool masked = false;
    for (uint32_t word = 0; word < DS4_TP_GATE_MASK_WORDS; word++)
        if (tp->gate_slot_mask[word]) masked = true;
    if (masked) {
        for (uint32_t word = 0; word < DS4_TP_GATE_MASK_WORDS; word++) {
            uint64_t bits = tp->gate_slot_mask[word];
            const uint32_t count = (uint32_t)__builtin_popcountll(bits);
            if (ordinal >= count) {
                ordinal -= count;
                continue;
            }
            while (ordinal > 0) {
                bits &= bits - 1u;
                ordinal--;
            }
            return word * 64u + (uint32_t)__builtin_ctzll(bits);
        }
        return tp->n_slots;
    }
    if (tp->gates_per_token == 0)
        return (uint32_t)((seq - 1) % tp->n_slots);
    return tp->gate_slot_start +
           (uint32_t)((seq - 1) % tp->gates_per_token) * tp->gate_slot_step;
}

static bool tp_layout_has_select(const ds4_tp *tp) {
    if (tp->select_is_allreduce || tp->gates_per_token == 0) return false;
    for (uint32_t k = 1; k <= tp->gates_per_token; k++)
        if (tp_gate_slot(tp, k) % DS4_TP_GATES_PER_LAYER == DS4_TP_GATE_SELECT) return true;
    return false;
}

#ifdef DS4_TP_HAVE_VERBS
static bool tp_slot_in_decode_schedule(const ds4_tp *tp, uint32_t slot) {
    if (slot >= tp->n_slots) return false;
    bool masked = false;
    for (uint32_t word = 0; word < DS4_TP_GATE_MASK_WORDS; word++)
        if (tp->gate_slot_mask[word]) masked = true;
    if (masked) {
        const uint32_t word = slot / 64u;
        return word < DS4_TP_GATE_MASK_WORDS &&
               ((tp->gate_slot_mask[word] >> (slot % 64u)) & 1ull) != 0ull;
    }
    if (tp->gates_per_token == 0) return true;
    if (tp->gate_slot_step == 0) return slot == tp->gate_slot_start;
    if (slot < tp->gate_slot_start) return false;
    const uint32_t delta = slot - tp->gate_slot_start;
    return (delta % tp->gate_slot_step) == 0u &&
           (delta / tp->gate_slot_step) < tp->gates_per_token;
}

static bool tp_link_carries(const ds4_tp *link, uint32_t gate) {
    if (gate != DS4_TP_GATE_SELECT || link->select_is_allreduce) return true;
    return link->self_rank == 0 || link->peer_rank == 0;
}

static uint64_t tp_next_carried(const ds4_tp *link, uint64_t seq) {
    if (!link->has_select) return seq;
    for (uint32_t guard = 0; guard < 4096u; guard++, seq++) {
        const uint32_t slot = tp_gate_slot(link, seq);
        if (slot >= link->n_slots) return seq;
        if (tp_link_carries(link, slot % DS4_TP_GATES_PER_LAYER)) return seq;
    }
    return seq;
}

static ds4_tp_rdma *tp_rdma_cable_ptr(ds4_tp *tp, uint32_t idx) {
    return idx == 0u ? &tp->rdma : &tp->cable[idx - 1u];
}

static const ds4_tp_rdma *tp_rdma_cable_cptr(const ds4_tp *tp, uint32_t idx) {
    return idx == 0u ? &tp->rdma : &tp->cable[idx - 1u];
}

static int tp_rdma_drain_cable_cq(ds4_tp_rdma *r) {
    if (!r || !r->cq) return 0;
    struct ibv_wc wc[16];
    int n = ibv_poll_cq(r->cq, 16, wc);
    if (n < 0) return 0;
    static __thread uint32_t empty_polls;
    if (n == 0) {
        if ((++empty_polls & 255u) == 0u) sched_yield();
        return 1;
    }
    empty_polls = 0;
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            fprintf(stderr, "ds4-tp: rdma completion error: %s (wr_id %llu)\n",
                    tp_wc_status_str(wc[i].status),
                    (unsigned long long)wc[i].wr_id);
            return 0;
        }
        if (wc[i].opcode & IBV_WC_RECV) {
            if (wc[i].wr_id & DS4_TP_RDMA_BLOCK_WR_TAG) {
                if (wc[i].byte_len == 0) {
                    fprintf(stderr, "ds4-tp: rdma verify-block receive of 0 bytes\n");
                    return 0;
                }
                r->block_recv_done++;
            } else if (wc[i].wr_id > r->recv_done) {
                r->recv_done = wc[i].wr_id;
            }
        } else if (r->send_outstanding > 0) {
            r->send_outstanding--;
        }
    }
    return 1;
}

static int tp_rdma_drain_cq(ds4_tp *tp) {
    return tp_rdma_drain_cable_cq(&tp->rdma);
}

static int tp_rdma_ensure_work_requests(ds4_tp_rdma *r) {
    if (r->win_sge && r->win_rwr && r->win_swr) return 1;
    free(r->win_sge); free(r->win_rwr); free(r->win_swr);
    const uint32_t recv = r->recv_depth ? r->recv_depth : 64u;
    const uint32_t send = r->send_depth ? r->send_depth : 256u;
    const uint32_t cap = recv > send ? recv : send;
    r->win_sge = calloc(2u * cap, sizeof(*r->win_sge));
    r->win_rwr = calloc(cap, sizeof(*r->win_rwr));
    r->win_swr = calloc(cap, sizeof(*r->win_swr));
    if (!r->win_sge || !r->win_rwr || !r->win_swr) {
        fprintf(stderr, "ds4-tp: work-request allocation failed\n");
        return 0;
    }
    return 1;
}

static uint64_t tp_gate_msg(const ds4_tp *tp) {
    return tp->gate_msg ? tp->gate_msg : DS4_TP_RDMA_MAX_MSG;
}

static uint32_t tp_rdma_frames(uint64_t bytes) {
    return (uint32_t)((bytes + 4095u) / 4096u);
}

static bool tp_rdma_persist_block_enabled(void) {
    if (getenv("DS4_TP_DISABLE_VERIFY_WINDOW")) return false;
    const char *env = getenv("DS4_TP_RDMA_PERSIST_BLOCK");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static bool tp_rdma_batch_stripe_enabled(void) {
    const char *env = getenv("DS4_TP_RDMA_BATCH_STRIPE");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static uint32_t tp_rdma_batch_stripe_cables(const ds4_tp *tp) {
    if (!tp || tp->n_cables <= 1u || tp->n_cables > DS4_TP_MAX_CABLES ||
        !tp_rdma_batch_stripe_enabled()) {
        return 1u;
    }
    for (uint32_t k = 0; k < tp->n_cables; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        if (!rk || !rk->qp || !rk->cq || !rk->mr) return 1u;
    }
    return tp->n_cables;
}

static void tp_rdma_stripe_slice(uint64_t bytes, uint32_t nc, uint32_t k,
                                 uint64_t *off_out, uint64_t *len_out) {
    if (nc <= 1u || bytes < DS4_TP_STRIPE_MIN_BYTES) {
        *off_out = k == 0u ? 0u : bytes;
        *len_out = k == 0u ? bytes : 0u;
        return;
    }
    const uint64_t unit = bytes >= (uint64_t)nc * 4096u ? 4096u : 64u;
    const uint64_t blocks = (bytes + unit - 1u) / unit;
    const uint64_t per = (blocks + nc - 1u) / nc;
    const uint64_t s = (uint64_t)k * per * unit;
    const uint64_t e = (uint64_t)(k + 1u) * per * unit;
    const uint64_t off = s < bytes ? s : bytes;
    const uint64_t end = e < bytes ? e : bytes;
    *off_out = off;
    *len_out = end - off;
}

static uint64_t tp_rdma_chunk_frames(uint64_t bytes, uint64_t msg) {
    uint64_t frames = 0;
    for (uint64_t at = 0; at < bytes; ) {
        const uint64_t len = bytes - at > msg ? msg : bytes - at;
        frames += tp_rdma_frames(len);
        at += len;
    }
    return frames;
}

static void tp_rdma_reset_block_cable(ds4_tp_rdma *r) {
    r->block_active = false;
    r->block_rolling = false;
    r->block_persist = false;
    r->block_idle = false;
    r->block_epoch = 0;
    r->block_cables = 0;
    r->block_rolling_bytes = 0;
    r->block_rolling_msg = 0;
    r->block_rolling_msgs = 0;
    r->block_rolling_epoch = 0;
    r->block_rolling_slot = 0;
    r->block_rolling_cur_slot = 0;
    r->block_last_messages = 0;
    r->block_posted_messages = 0;
    r->block_recv_done = 0;
    r->block_want_recv = 0;
    r->block_current_base = 0;
    r->block_sent = 0;
    r->block_posted = 0;
    r->block_current = 0;
    r->block_current_rows = 0;
    r->block_range_sent = 0;
}

static void tp_rdma_reset_block_all(ds4_tp *tp) {
    const uint32_t nc = tp->rdma.block_cables > 1u && tp->rdma.block_cables <= DS4_TP_MAX_CABLES
        ? tp->rdma.block_cables : 1u;
    for (uint32_t k = 0; k < nc; k++)
        tp_rdma_reset_block_cable(tp_rdma_cable_ptr(tp, k));
}

static void tp_rdma_lock_cables(ds4_tp *tp, uint32_t nc) {
    for (uint32_t k = 0; k < nc; k++)
        pthread_mutex_lock(&tp_rdma_cable_ptr(tp, k)->post_lock);
}

static void tp_rdma_unlock_cables(ds4_tp *tp, uint32_t nc) {
    for (uint32_t k = nc; k > 0u; k--)
        pthread_mutex_unlock(&tp_rdma_cable_ptr(tp, k - 1u)->post_lock);
}

typedef struct {
    uint64_t row, unit, msg;
} tp_block_wire;

static uint32_t tp_rdma_block_rows_at(const ds4_tp_rdma *r, uint32_t index) {
    return r->block_has_slot_rows ? r->block_slot_rows[index] : r->block_rows;
}

static tp_block_wire tp_rdma_block_wire_for(const ds4_tp *tp, uint32_t slot, uint32_t slot_rows) {
    const uint64_t row = ds4_tp_gate_row_bytes(tp, slot);
    const uint64_t whole = slot_rows * row;
    const uint64_t gm = tp_gate_msg(tp);
    if (tp->rdma.block_rows_form == DS4_TP_BLOCK_WHOLE_ROWS) {
        if (whole <= gm) return (tp_block_wire){row, whole, whole};
        if (gm > DS4_TP_RDMA_MAX_MSG) return (tp_block_wire){row, whole, gm};
    }
    return (tp_block_wire){row, row, DS4_TP_RDMA_MAX_MSG};
}

static tp_block_wire __attribute__((unused)) tp_rdma_block_wire(const ds4_tp *tp, uint32_t slot) {
    return tp_rdma_block_wire_for(tp, slot, tp->rdma.block_rows);
}

static uint32_t tp_rdma_block_messages(tp_block_wire wire, uint32_t rows) {
    return (uint32_t)(rows * wire.row / wire.unit * ((wire.unit + wire.msg - 1u) / wire.msg));
}

static uint32_t tp_rdma_block_frames(tp_block_wire wire, uint32_t rows) {
    return (uint32_t)(rows * wire.row / wire.unit) * (uint32_t)tp_rdma_chunk_frames(wire.unit, wire.msg);
}

static int tp_rdma_block_is_next(ds4_tp *tp, uint32_t bslot) {
    ds4_tp_rdma *r = &tp->rdma;
    if (r->block_posted == 0 || r->block_posted > r->block_layers ||
        r->block_slots[r->block_posted - 1u] != bslot) return 0;
    r->block_current = r->block_posted - 1u;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    for (uint32_t k = 0; k < nc; k++) {
        ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
        rk->block_current_base = rk->block_posted_messages - rk->block_last_messages;
    }
    return 1;
}

static int tp_rdma_block_post_index(ds4_tp *tp, uint32_t index) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t layer = r->block_slots[index];
    const uint32_t srows = tp_rdma_block_rows_at(r, index);
    const tp_block_wire wire = tp_rdma_block_wire_for(tp, layer, srows);
    const uint64_t bytes = srows * wire.row;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    const uintptr_t slab_base =
        (uintptr_t)(tp->slab + ds4_tp_slab_batch_in_offset(tp, layer));
    if (nc > 1u) {
        const uint64_t gm = tp_gate_msg(tp);
        uint64_t off[DS4_TP_MAX_CABLES], len[DS4_TP_MAX_CABLES];
        uint32_t msgs[DS4_TP_MAX_CABLES];
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            tp_rdma_stripe_slice(bytes, nc, k, &off[k], &len[k]);
            if (len[k] == 0) { msgs[k] = 0u; continue; }
            const uint64_t n64 = (len[k] + gm - 1u) / gm;
            const uint64_t f64 = tp_rdma_chunk_frames(len[k], gm);
            if (n64 == 0 || n64 > rk->recv_depth / 2u || f64 > rk->recv_depth ||
                !tp_rdma_ensure_work_requests(rk)) {
                return 0;
            }
            msgs[k] = (uint32_t)n64;
        }
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (len[k] == 0) {
                rk->block_last_messages = 0u;
                continue;
            }
            const uint32_t n = msgs[k];
            struct ibv_sge *sge = rk->win_sge;
            struct ibv_recv_wr *wr = rk->win_rwr;
            memset(wr, 0, (size_t)n * sizeof(*wr));
            const uintptr_t base = slab_base + off[k];
            uint32_t wi = 0;
            for (uint64_t at = 0; at < len[k]; wi++) {
                const uint64_t chunk = len[k] - at > gm ? gm : len[k] - at;
                sge[wi].addr = base + at;
                sge[wi].length = (uint32_t)chunk;
                sge[wi].lkey = rk->mr->lkey;
                wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | (rk->block_posted_messages + wi + 1u);
                wr[wi].sg_list = &sge[wi];
                wr[wi].num_sge = 1;
                if (wi != 0) wr[wi - 1u].next = &wr[wi];
                at += chunk;
            }
            struct ibv_recv_wr *bad = NULL;
            if (ibv_post_recv(rk->qp, wr, &bad) != 0) {
                fprintf(stderr, "ds4-tp: rdma verify-block post_recv(slot %u cable %u): %s\n",
                        layer, k, strerror(errno));
                return 0;
            }
            rk->block_last_messages = n;
            rk->block_posted_messages += n;
        }
        r->block_posted = index + 1u;
        return 1;
    }
    const uint32_t n = tp_rdma_block_messages(wire, srows);
    if (n == 0 || n > r->recv_depth / 2u || tp_rdma_block_frames(wire, srows) > r->recv_depth ||
        !tp_rdma_ensure_work_requests(r)) return 0;
    struct ibv_sge *sge = r->win_sge;
    struct ibv_recv_wr *wr = r->win_rwr;
    memset(wr, 0, (size_t)n * sizeof(*wr));
    uint32_t wi = 0;
    for (uint64_t at = 0; at < bytes; wi++) {
        const uint64_t left = wire.unit - at % wire.unit;
        const uint64_t len = left > wire.msg ? wire.msg : left;
        sge[wi].addr = slab_base + at;
        sge[wi].length = (uint32_t)len;
        sge[wi].lkey = r->mr->lkey;
        wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | (r->block_posted_messages + wi + 1u);
        wr[wi].sg_list = &sge[wi];
        wr[wi].num_sge = 1;
        if (wi != 0) wr[wi - 1u].next = &wr[wi];
        at += len;
    }
    struct ibv_recv_wr *bad = NULL;
    if (ibv_post_recv(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma verify-block post_recv(slot %u): %s\n",
                layer, strerror(errno));
        return 0;
    }
    r->block_posted = index + 1u;
    r->block_last_messages = n;
    r->block_posted_messages += n;
    return 1;
}

#define TP_SLOT_WAIT_MAX 256u
static double g_tp_slot_wait_ms[TP_SLOT_WAIT_MAX];
static uint64_t g_tp_slot_wait_ends, g_tp_slot_stalls;
static double g_tp_slot_stall_ms;
static void tp_slot_wait_note(uint32_t slot, uint32_t index, uint32_t n_slots, uint32_t links,
                              double ms) {
    if (ms >= 2.0) { g_tp_slot_stalls++; g_tp_slot_stall_ms += ms; }
    else if (slot < TP_SLOT_WAIT_MAX) g_tp_slot_wait_ms[slot] += ms;
    if (index + 1u != n_slots || links == 0u) return;
    if (++g_tp_slot_wait_ends % (64u * links) != 0u) return;
    const uint64_t blocks = g_tp_slot_wait_ends / links;
    char line[TP_SLOT_WAIT_MAX * 8u + 160u];
    int at = snprintf(line, sizeof(line), "ds4-tp: block gate waits by slot over %llu blocks "
                      "(us a block; %llu stalls of 2 ms or more, %.1f ms):",
                      (unsigned long long)blocks, (unsigned long long)g_tp_slot_stalls,
                      g_tp_slot_stall_ms);
    for (uint32_t i = 0; i < TP_SLOT_WAIT_MAX && at > 0 && (size_t)at < sizeof(line) - 12u; i++) {
        if (g_tp_slot_wait_ms[i] <= 0.0) continue;
        at += snprintf(line + at, sizeof(line) - (size_t)at, " %u:%.0f", i,
                       g_tp_slot_wait_ms[i] * 1000.0 / (double)blocks);
    }
    fprintf(stderr, "%s\n", line);
}

static int tp_rdma_link_batch_send_range(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                         uint32_t rows) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active || r->block_idle) return 0;
    const bool first = row0 == 0;
    uint32_t target_rows = r->block_current_rows;
    bool in_order = false;
    if (rows != 0) {
        if (first) {
            if (r->block_range_sent == r->block_current_rows &&
                r->block_posted != 0 && r->block_posted <= r->block_layers &&
                r->block_slots[r->block_posted - 1u] == layer) {
                target_rows = tp_rdma_block_rows_at(r, r->block_posted - 1u);
                in_order = row0 + rows <= target_rows;
            }
        } else {
            in_order = r->block_posted != 0 && r->block_slots[r->block_current] == layer &&
                       r->block_range_sent == row0 && row0 + rows <= target_rows;
        }
    }
    if (!in_order) {
        fprintf(stderr, "ds4-tp: verify-block gate out of order (slot %u rows %u..%u, posted %u/%u rows %u, sent %u)\n",
                layer, row0, row0 + rows, r->block_posted, r->block_layers, target_rows ? target_rows : r->block_rows,
                r->block_range_sent);
        return 0;
    }
    const tp_block_wire wire = tp_rdma_block_wire_for(tp, layer, target_rows);
    if (rows * wire.row % wire.unit != 0) {
        fprintf(stderr, "ds4-tp: verify-block gate carries rows %u..%u of slot %u in a window armed "
                        "for whole rows (%u a gate): a block that sends row ranges says so where it begins\n",
                row0, row0 + rows, layer, target_rows);
        return 0;
    }
    if (first) {
        (void)tp_rdma_block_is_next(tp, layer);
        r->block_current_rows = target_rows;
        r->block_range_sent = 0;
    }
    const uint32_t index = r->block_current;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    const bool last_prepost = first && index + 1u == r->block_layers &&
        r->block_persist && r->block_layers > 1u && r->block_slots[0] != layer;
    const bool prof = ds4_tp_profile_enabled() != 0;
    const double tp0 = prof ? tp_now_ms() : 0.0;
    tp_rdma_lock_cables(tp, nc);
    int ok = 1;
    if (first && index + 1u < r->block_layers) ok = tp_rdma_block_post_index(tp, index + 1u);
    else if (last_prepost) ok = tp_rdma_block_post_index(tp, 0u);
    const double tp1 = prof ? tp_now_ms() : 0.0;
    if (ok && nc > 1u) {
        if (rows != target_rows) {
            fprintf(stderr, "ds4-tp: striped verify-block gate requires whole slot rows (%u..%u of %u)\n",
                    row0, row0 + rows, target_rows);
            ok = 0;
        }
        const uint64_t bytes = rows * wire.row;
        const uint64_t gm = tp_gate_msg(tp);
        const uintptr_t slab_base =
            (uintptr_t)(tp->slab + ds4_tp_slab_batch_out_offset(tp, layer)) +
            (uintptr_t)row0 * wire.row;
        uint64_t off[DS4_TP_MAX_CABLES], len[DS4_TP_MAX_CABLES];
        uint32_t msgs[DS4_TP_MAX_CABLES];
        for (uint32_t k = 0; ok && k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            tp_rdma_stripe_slice(bytes, nc, k, &off[k], &len[k]);
            if (len[k] == 0) { msgs[k] = 0u; rk->block_want_recv = rk->block_current_base; continue; }
            const uint64_t n64 = (len[k] + gm - 1u) / gm;
            const uint64_t f64 = tp_rdma_chunk_frames(len[k], gm);
            if (n64 == 0 || n64 > rk->recv_depth / 2u || f64 > rk->send_depth ||
                !tp_rdma_ensure_work_requests(rk)) {
                ok = 0;
            } else {
                msgs[k] = (uint32_t)n64;
                rk->block_want_recv = rk->block_current_base + n64;
            }
        }
        for (uint32_t k = 0; ok && k < nc; k++) {
            if (len[k] == 0) continue;
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            const uint32_t n = msgs[k];
            struct ibv_sge *sge = rk->win_sge + rk->recv_depth / 2u;
            struct ibv_send_wr *wr = rk->win_swr;
            memset(wr, 0, (size_t)n * sizeof(*wr));
            const uintptr_t base = slab_base + off[k];
            uint32_t wi = 0;
            for (uint64_t at = 0; at < len[k]; wi++) {
                const uint64_t chunk = len[k] - at > gm ? gm : len[k] - at;
                sge[wi].addr = base + at;
                sge[wi].length = (uint32_t)chunk;
                sge[wi].lkey = rk->mr->lkey;
                wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
                wr[wi].sg_list = &sge[wi];
                wr[wi].num_sge = 1;
                wr[wi].opcode = IBV_WR_SEND;
                wr[wi].send_flags = IBV_SEND_SIGNALED;
                if (wi != 0) wr[wi - 1u].next = &wr[wi];
                at += chunk;
            }
            struct ibv_send_wr *bad = NULL;
            if (ibv_post_send(rk->qp, wr, &bad) != 0) {
                fprintf(stderr, "ds4-tp: rdma verify-block post_send(layer %u cable %u): %s\n",
                        layer, k, strerror(errno));
                ok = 0;
            } else {
                rk->send_outstanding += n;
                tp->cable_bytes[k] += 2u * len[k];
            }
        }
    } else if (ok) {
        const uint32_t n = tp_rdma_block_messages(wire, rows);
        struct ibv_sge *sge = r->win_sge + r->recv_depth / 2u;
        struct ibv_send_wr *wr = r->win_swr;
        if (n > r->recv_depth / 2u || tp_rdma_block_frames(wire, rows) > r->send_depth) ok = 0;
        if (ok) {
            memset(wr, 0, (size_t)n * sizeof(*wr));
            const uintptr_t base =
                (uintptr_t)(tp->slab + ds4_tp_slab_batch_out_offset(tp, layer)) +
                (uintptr_t)row0 * wire.row;
            const uint64_t bytes = rows * wire.row;
            uint32_t wi = 0;
            for (uint64_t at = 0; at < bytes; wi++) {
                const uint64_t left = wire.unit - at % wire.unit;
                const uint64_t len = left > wire.msg ? wire.msg : left;
                sge[wi].addr = base + at;
                sge[wi].length = (uint32_t)len;
                sge[wi].lkey = r->mr->lkey;
                wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
                wr[wi].sg_list = &sge[wi];
                wr[wi].num_sge = 1;
                wr[wi].opcode = IBV_WR_SEND;
                wr[wi].send_flags = IBV_SEND_SIGNALED;
                if (wi != 0) wr[wi - 1u].next = &wr[wi];
                at += len;
            }
            struct ibv_send_wr *bad = NULL;
            if (ibv_post_send(r->qp, wr, &bad) != 0) {
                fprintf(stderr, "ds4-tp: rdma verify-block post_send(layer %u): %s\n",
                        layer, strerror(errno));
                ok = 0;
            } else {
                r->send_outstanding += n;
            }
        }
        r->block_want_recv = r->block_current_base + tp_rdma_block_messages(wire, row0 + rows);
    }
    if (ok) r->block_range_sent = row0 + rows;
    if (ok && row0 + rows == r->block_current_rows) r->block_sent++;
    if (!ok) tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    if (prof && ok) {
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_POST_RECV, tp1 - tp0);
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_POST_SEND, tp_now_ms() - tp1);
    }
    return ok;
}

static int tp_rdma_link_batch_wait_range(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                         uint32_t rows) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active || r->block_idle || r->block_current >= r->block_layers ||
        r->block_slots[r->block_current] != layer) return 0;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    const double tw0 = ds4_tp_profile_enabled() ? tp_now_ms() : 0.0;
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    int ok = 1;
    while (ok) {
        bool done = true;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (rk->block_recv_done < rk->block_want_recv || rk->send_outstanding > 0) {
                done = false;
                if (ds4_tp_failed(tp) || !tp_rdma_drain_cable_cq(rk)) { ok = 0; break; }
            }
        }
        if (!ok || done) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected during verify-block gate\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout waiting verify-block gate layer %u rows %u..%u (%llu/%llu messages, %u sends pending, waited %llu ms)\n",
                        layer, row0, row0 + rows, (unsigned long long)r->block_recv_done,
                        (unsigned long long)r->block_want_recv, r->send_outstanding, (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    if (!ok) {
        tp_rdma_lock_cables(tp, nc);
        tp_rdma_reset_block_all(tp);
        tp_rdma_unlock_cables(tp, nc);
        return 0;
    }
    if (tw0 > 0.0) {
        const double wait = tp_now_ms() - tw0;
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_PEER_WAIT, wait);
        if (row0 + rows == r->block_current_rows)
            tp_slot_wait_note(layer, r->block_current, r->block_layers,
                              tp->mesh && tp->world > 1u ? tp->world - 1u : 1u, wait);
    }
    return 1;
}

static int __attribute__((unused)) tp_rdma_link_batch_send_rows(ds4_tp *tp, uint32_t layer, uint32_t rows) {
    return tp_rdma_link_batch_send_range(tp, layer, 0u, rows);
}

static int __attribute__((unused)) tp_rdma_link_batch_wait_rows(ds4_tp *tp, uint32_t layer, uint32_t rows) {
    return tp_rdma_link_batch_wait_range(tp, layer, 0u, rows);
}

static int tp_rdma_block_gate_exchange_rows(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                            uint32_t rows) {
    return tp_rdma_link_batch_send_range(tp, layer, row0, rows) &&
           tp_rdma_link_batch_wait_range(tp, layer, row0, rows);
}

static int tp_rdma_post_gate_recv(ds4_tp *tp, uint64_t seq) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t slot = tp_gate_slot(tp, seq);
    const uint64_t bytes = ds4_tp_gate_row_bytes(tp, slot);
    const uintptr_t base = (uintptr_t)(tp->slab + tp->in_off + tp_data_slot_offset(tp, slot));
    struct ibv_sge sge[4];
    struct ibv_recv_wr wr[4];
    memset(wr, 0, sizeof(wr));
    const uint64_t msg = tp_gate_msg(tp);
    uint32_t count = 0;
    for (uint64_t off = 0; off < bytes && count < 4u; count++) {
        const uint64_t len = bytes - off > msg ? msg : bytes - off;
        const int last = off + len == bytes;
        sge[count].addr = base + off;
        sge[count].length = (uint32_t)len;
        sge[count].lkey = r->mr->lkey;
        wr[count].wr_id = last ? seq : 0;
        wr[count].sg_list = &sge[count];
        wr[count].num_sge = 1;
        if (count != 0) wr[count - 1u].next = &wr[count];
        off += len;
    }
    if (count == 0u || (uint64_t)count * msg < bytes) {
        fprintf(stderr, "ds4-tp: rdma post_recv(seq %llu): gate %llu exceeds 4 messages of %llu\n",
                (unsigned long long)seq, (unsigned long long)bytes, (unsigned long long)msg);
        return 0;
    }
    struct ibv_recv_wr *bad = NULL;
    if (ibv_post_recv(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma post_recv(seq %llu): %s\n",
                (unsigned long long)seq, strerror(errno));
        return 0;
    }
    return 1;
}

static double g_rdma_stat_post_us[2];
static double g_rdma_stat_wait_us[2];
static double g_rdma_stat_rearm_us[2];
static uint64_t g_rdma_stat_count[2];
static int g_rdma_stat_enabled = -1;

static int tp_rdma_decode_window_barrier(ds4_tp *tp);
static int tp_rdma_drain_batch_windows(ds4_tp *tp);

static int tp_rdma_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t slot = layer * DS4_TP_GATES_PER_LAYER + gate;
    if (g_rdma_stat_enabled < 0) g_rdma_stat_enabled = getenv("DS4_TP_GATE_PROFILE") != NULL;
    const double st0 = g_rdma_stat_enabled ? tp_now_sec() : 0.0;
    double st1 = 0.0;
    if (getenv("DS4_TP_GATE_TRACE")) {
        fprintf(stderr, "ds4-tp: gate trace l=%u g=%u seq=%llu want_slot=%u\n",
                layer, gate, (unsigned long long)seq, tp_gate_slot(tp, seq));
    }
    if (slot != tp_gate_slot(tp, seq)) {
        fprintf(stderr, "ds4-tp: gate order broke: layer %u gate %u vs seq %llu\n",
                layer, gate, (unsigned long long)seq);
        return 0;
    }
    if (r->block_active && (r->block_rolling || r->block_idle) && !tp_rdma_drain_batch_windows(tp))
        return 0;
    const uint64_t bytes = ds4_tp_gate_row_bytes(tp, slot);
    const uintptr_t send_base = (uintptr_t)(tp->slab + tp->out_off + tp_data_slot_offset(tp, slot));
    pthread_mutex_lock(&r->post_lock);
    int ok = 1;
    if (!r->recv_window_active) {
        uint64_t s = seq;
        for (uint32_t k = 0; ok && k < DS4_TP_RDMA_RECV_WINDOW; k++) {
            s = tp_next_carried(tp, s);
            ok = tp_rdma_post_gate_recv(tp, s);
            s++;
        }
        if (ok) ok = tp_rdma_decode_window_barrier(tp);
        if (ok) r->recv_window_active = true;
    }
    struct ibv_sge send_sge[4];
    struct ibv_send_wr send_wr[4];
    memset(send_wr, 0, sizeof(send_wr));
    const uint64_t msg = tp_gate_msg(tp);
    uint32_t send_count = 0;
    for (uint64_t off = 0; ok && off < bytes && send_count < 4u; send_count++) {
        const uint64_t len = bytes - off > msg ? msg : bytes - off;
        send_sge[send_count].addr = send_base + off;
        send_sge[send_count].length = (uint32_t)len;
        send_sge[send_count].lkey = r->mr->lkey;
        send_wr[send_count].wr_id = seq;
        send_wr[send_count].sg_list = &send_sge[send_count];
        send_wr[send_count].num_sge = 1;
        send_wr[send_count].opcode = IBV_WR_SEND;
        send_wr[send_count].send_flags = IBV_SEND_SIGNALED;
        if (send_count != 0) send_wr[send_count - 1u].next = &send_wr[send_count];
        off += len;
    }
    if (ok && (send_count == 0u || (uint64_t)send_count * msg < bytes)) ok = 0;
    if (ok) {
        struct ibv_send_wr *bad = NULL;
        ok = ibv_post_send(r->qp, send_wr, &bad) == 0;
        if (!ok) {
            fprintf(stderr, "ds4-tp: rdma post_send: %s\n", strerror(errno));
        } else {
            r->send_outstanding += send_count;
        }
    }
    if (g_rdma_stat_enabled) st1 = tp_now_sec();
    double rearm_us = 0.0;

    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (ok && (r->recv_done < seq || r->send_outstanding > 0)) {
        if (ds4_tp_failed(tp)) { ok = 0; break; }
        ok = tp_rdma_drain_cq(tp);
        if (!ok || (r->recv_done >= seq && r->send_outstanding == 0)) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected during RDMA gate\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout waiting gate seq %llu (recv_done %llu, %u sends pending, waited %llu ms)\n",
                        (unsigned long long)seq, (unsigned long long)r->recv_done, r->send_outstanding,
                        (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    const double st2 = g_rdma_stat_enabled ? tp_now_sec() : 0.0;
    if (ok) {
        uint64_t next = seq;
        for (uint32_t k = 0; k < DS4_TP_RDMA_RECV_WINDOW; k++)
            next = tp_next_carried(tp, next + 1u);
        ok = tp_rdma_post_gate_recv(tp, next);
        if (g_rdma_stat_enabled) rearm_us = (tp_now_sec() - st2) * 1e6;
    }
    if (g_rdma_stat_enabled && ok && gate < 2u) {
        g_rdma_stat_post_us[gate] += (st1 - st0) * 1e6;
        g_rdma_stat_wait_us[gate] += (st2 - st1) * 1e6;
        g_rdma_stat_rearm_us[gate] += rearm_us;
        if (++g_rdma_stat_count[gate] % 430 == 0) {
            fprintf(stderr, "ds4-tp: rdma gate %u: post %.1f us, peer wait %.1f us, "
                            "re-arm %.1f us (n=%llu)\n",
                    gate, g_rdma_stat_post_us[gate] / (double)g_rdma_stat_count[gate],
                    g_rdma_stat_wait_us[gate] / (double)g_rdma_stat_count[gate],
                    g_rdma_stat_rearm_us[gate] / (double)g_rdma_stat_count[gate],
                    (unsigned long long)g_rdma_stat_count[gate]);
        }
    }
    if (ok) r->last_gate_seq = seq;
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

static int tp_rdma_link_arm_window(ds4_tp *p, uint64_t seq) {
    ds4_tp_rdma *r = &p->rdma;
    if (r->recv_window_active) return 1;
    if (r->block_active && (r->block_rolling || r->block_idle) && !tp_rdma_drain_batch_windows(p))
        return 0;
    pthread_mutex_lock(&r->post_lock);
    int ok = 1;
    uint64_t s = seq;
    for (uint32_t k = 0; ok && k < DS4_TP_RDMA_RECV_WINDOW; k++) {
        s = tp_next_carried(p, s);
        ok = tp_rdma_post_gate_recv(p, s);
        s++;
    }
    if (ok) ok = tp_rdma_decode_window_barrier(p);
    if (ok) r->recv_window_active = true;
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

static int tp_rdma_link_send_vec(ds4_tp *p, uint32_t layer, uint32_t gate, uint64_t seq) {
    ds4_tp_rdma *r = &p->rdma;
    const uint32_t slot = layer * DS4_TP_GATES_PER_LAYER + gate;
    if (slot != tp_gate_slot(p, seq)) {
        fprintf(stderr, "ds4-tp: gate order broke: layer %u gate %u vs seq %llu\n",
                layer, gate, (unsigned long long)seq);
        return 0;
    }
    const uint64_t bytes = ds4_tp_gate_row_bytes(p, slot);
    const uintptr_t send_base = (uintptr_t)(p->slab + p->out_off + tp_data_slot_offset(p, slot));
    pthread_mutex_lock(&r->post_lock);
    struct ibv_sge send_sge[4];
    struct ibv_send_wr send_wr[4];
    memset(send_wr, 0, sizeof(send_wr));
    const uint64_t msg = tp_gate_msg(p);
    uint32_t send_count = 0;
    int ok = 1;
    for (uint64_t off = 0; off < bytes && send_count < 4u; send_count++) {
        const uint64_t len = bytes - off > msg ? msg : bytes - off;
        send_sge[send_count].addr = send_base + off;
        send_sge[send_count].length = (uint32_t)len;
        send_sge[send_count].lkey = r->mr->lkey;
        send_wr[send_count].wr_id = seq;
        send_wr[send_count].sg_list = &send_sge[send_count];
        send_wr[send_count].num_sge = 1;
        send_wr[send_count].opcode = IBV_WR_SEND;
        send_wr[send_count].send_flags = IBV_SEND_SIGNALED;
        if (send_count != 0) send_wr[send_count - 1u].next = &send_wr[send_count];
        off += len;
    }
    if (send_count == 0u || (uint64_t)send_count * msg < bytes) ok = 0;
    if (ok) {
        struct ibv_send_wr *bad = NULL;
        ok = ibv_post_send(r->qp, send_wr, &bad) == 0;
        if (!ok) fprintf(stderr, "ds4-tp: rdma link post_send: %s\n", strerror(errno));
        else r->send_outstanding += send_count;
    }
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

static int tp_rdma_link_wait_gate(ds4_tp *p, uint64_t seq) {
    ds4_tp_rdma *r = &p->rdma;
    const uint64_t wait_ms = tp_big_gate_wait_ms(p);
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (r->recv_done < seq || r->send_outstanding > 0) {
        if (ds4_tp_failed(p)) return 0;
        if (!tp_rdma_drain_cq(p)) return 0;
        if (r->recv_done >= seq && r->send_outstanding == 0) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(p)) {
            fprintf(stderr, "ds4-tp: link disconnected during an RDMA gate\n");
            return 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout waiting gate seq %llu (recv_done %llu, %u sends pending, waited %llu ms)\n",
                        (unsigned long long)seq, (unsigned long long)r->recv_done, r->send_outstanding,
                        (unsigned long long)wait_ms);
                return 0;
            }
        }
    }
    return 1;
}

static int tp_rdma_link_gate_send(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    if (!tp_rdma_link_arm_window(tp, seq)) return 0;
    return tp_rdma_link_send_vec(tp, layer, gate, seq);
}

static int tp_rdma_link_gate_wait(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    (void)layer; (void)gate;
    ds4_tp_rdma *r = &tp->rdma;
    if (!tp_rdma_link_wait_gate(tp, seq)) return 0;
    pthread_mutex_lock(&r->post_lock);
    uint64_t next = seq;
    for (uint32_t k = 0; k < DS4_TP_RDMA_RECV_WINDOW; k++)
        next = tp_next_carried(tp, next + 1u);
    int ok = tp_rdma_post_gate_recv(tp, next);
    if (ok) r->last_gate_seq = seq;
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

static int tp_rdma_big_gate_capable(const ds4_tp *tp) {
    const uint64_t stage_bytes =
        (uint64_t)DS4_TP_RDMA_BULK_SLOTS * DS4_TP_RDMA_MAX_MSG;
    return tp->rdma.qp && tp->rdma.mr && tp_batch_region_bytes(tp) >= stage_bytes;
}

static int tp_rdma_drain_decode_window(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->recv_window_active) return 1;

    const uint64_t msg = tp_gate_msg(tp);
    struct ibv_sge sge[DS4_TP_RDMA_RECV_WINDOW * 4u];
    struct ibv_send_wr wr[DS4_TP_RDMA_RECV_WINDOW * 4u];
    memset(wr, 0, sizeof(wr));
    uint8_t *scratch = tp->slab + tp->batch_out_off;
    uint32_t wi = 0;
    uint64_t seq = r->last_gate_seq;
    for (uint32_t gate = 0; gate < DS4_TP_RDMA_RECV_WINDOW; gate++) {
        uint64_t bytes = tp->vec_bytes;
        if (tp->ffn_bytes) {
            seq = tp_next_carried(tp, seq + 1u);
            bytes = ds4_tp_gate_row_bytes(tp, tp_gate_slot(tp, seq));
        }
        for (uint64_t off = 0; off < bytes; ) {
            if (wi >= DS4_TP_RDMA_RECV_WINDOW * 4u) return 0;
            const uint64_t len = bytes - off > msg ? msg : bytes - off;
            sge[wi] = (struct ibv_sge) {
                .addr = (uintptr_t)(scratch + off),
                .length = (uint32_t)len,
                .lkey = r->mr->lkey,
            };
            wr[wi].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)wi + 1u);
            wr[wi].sg_list = &sge[wi];
            wr[wi].num_sge = 1;
            wr[wi].opcode = IBV_WR_SEND;
            wr[wi].send_flags = IBV_SEND_SIGNALED;
            if (wi > 0) wr[wi - 1u].next = &wr[wi];
            wi++;
            off += len;
        }
    }
    const uint32_t nwr = wi;

    pthread_mutex_lock(&r->post_lock);
    struct ibv_send_wr *bad = NULL;
    if (ibv_post_send(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma receive-window drain post failed: %s\n",
                strerror(errno));
        pthread_mutex_unlock(&r->post_lock);
        return 0;
    }

    uint32_t recv_done = 0;
    uint32_t send_done = 0;
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    const double deadline = tp_now_sec() + (double)wait_ms / 1000.0;
    uint32_t peer_poll = 0;
    while (recv_done < nwr || send_done < nwr || r->send_outstanding) {
        struct ibv_wc wc[DS4_TP_RDMA_RECV_WINDOW * 4u + 1u];
        int n = ibv_poll_cq(r->cq,
                           (int)(DS4_TP_RDMA_RECV_WINDOW * 4u + 1u), wc);
        if (n < 0) {
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "ds4-tp: rdma receive-window drain: %s\n",
                        tp_wc_status_str(wc[i].status));
                pthread_mutex_unlock(&r->post_lock);
                return 0;
            }
            if (wc[i].opcode & IBV_WC_RECV) {
                recv_done++;
            } else if (wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) {
                send_done++;
            } else if (r->send_outstanding > 0) {
                r->send_outstanding--;
            }
        }
        if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer disconnected while draining RDMA receives\n");
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        if (tp_now_sec() > deadline) {
            fprintf(stderr,
                    "ds4-tp: timeout draining RDMA receive window (%u/%u)\n",
                    recv_done, nwr);
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
    }
    r->recv_done = r->last_gate_seq;
    r->recv_window_active = false;
    pthread_mutex_unlock(&r->post_lock);
    return 1;
}
#endif

static unsigned g_window_count;
static unsigned g_bulk_count;

enum { TP_WINDOW_BARRIER_PAYLOAD_MAX = sizeof(uint32_t) + DS4_TP_AGREE_CARRY_MAX };

static uint64_t tp_big_gate_wait_ms(const ds4_tp *tp) {
    const uint64_t with_grace = tp->gate_timeout_ms + DS4_TP_BIG_GATE_GRACE_MS;
    return with_grace > DS4_TP_PREFILL_GATE_WAIT_MS ? with_grace : DS4_TP_PREFILL_GATE_WAIT_MS;
}

static int tp_link_barrier(ds4_tp *tp, int fd, uint8_t tag, const void *mine, void *theirs,
                           size_t len) {
    uint8_t out[1 + TP_WINDOW_BARRIER_PAYLOAD_MAX], in[1 + TP_WINDOW_BARRIER_PAYLOAD_MAX];
    if (fd < 0 || len > TP_WINDOW_BARRIER_PAYLOAD_MAX) return 0;
    out[0] = tag;
    if (len) memcpy(out + 1, mine, len);
    const unsigned windows = __atomic_add_fetch(&g_window_count, 1u, __ATOMIC_RELAXED);
    const unsigned bulk = tag == 0xD1u || tag == 0xB5u || tag == 0xB6u
        ? __atomic_load_n(&g_bulk_count, __ATOMIC_RELAXED)
        : __atomic_add_fetch(&g_bulk_count, 1u, __ATOMIC_RELAXED);
    const double t0 = ds4_tp_profile_enabled() ? tp_now_ms() : 0.0;
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    if (!tp_socket_set_gate_timeout(fd, wait_ms)) return 0;
    const bool crossed = tp_write_full(fd, out, 1 + len) && tp_read_full(fd, in, 1 + len);
    if (!tp_socket_set_gate_timeout(fd, tp->gate_timeout_ms)) return 0;
    if (!crossed) {
        fprintf(stderr, "ds4-tp: the barrier with the peer failed: the 0x%02x byte did not "
                        "cross in %llu ms\n", tag, (unsigned long long)wait_ms);
        return 0;
    }
    if (t0 > 0.0) {
        ds4_tp_profile_note(tag == 0xD1u ? DS4_TP_PROF_BARRIER_DECODE :
                            tag == 0xB5u || tag == 0xB6u ? DS4_TP_PROF_BARRIER_VERIFY :
                                           DS4_TP_PROF_BARRIER_BULK,
                            tp_now_ms() - t0);
    }
    if (in[0] != tag) {
        fprintf(stderr, "ds4-tp: the barrier met the wrong window: this rank sent 0x%02x, "
                        "the peer sent 0x%02x (this rank's window %u, of which %u bulk)\n",
                tag, in[0], windows, bulk);
        return 0;
    }
    if (len) memcpy(theirs, in + 1, len);
    return 1;
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_rdma_window_barrier_with(ds4_tp *tp, uint8_t tag, const void *mine, void *theirs,
                                       size_t len) {
    return tp_link_barrier(tp, tp->data_fd, tag, mine, theirs, len);
}

static int tp_rdma_window_barrier(ds4_tp *tp, uint8_t tag) {
    return tp_rdma_window_barrier_with(tp, tag, NULL, NULL, 0);
}

static int tp_split_epochs_agree(ds4_tp *tp, uint32_t mine, uint32_t theirs, const char *window) {
    if (mine == theirs) return 1;
    fprintf(stderr, "ds4-tp: the ranks hold different decode splits: this rank is at epoch %u and its peer at "
                    "epoch %u at a %s window's barrier: the world stops\n", mine, theirs, window);
    ds4_tp_mark_failed(tp);
    return 0;
}

static int tp_rdma_decode_window_barrier(ds4_tp *tp) {
    const uint32_t mine = ds4_tp_split_epoch(tp);
    uint32_t theirs = 0;
    return tp_rdma_window_barrier_with(tp, 0xD1u, &mine, &theirs, sizeof(mine)) &&
        tp_split_epochs_agree(tp, mine, theirs, "decode");
}
#endif

int ds4_tp_agree_min_u32_carry(ds4_tp *tp, uint32_t *value, const void *mine, void *by_rank, size_t len) {
    if (!tp || !value || tp->world <= 1u) return 1;
    if (len > DS4_TP_AGREE_CARRY_MAX || (len && (!mine || !by_rank))) return 0;
    uint8_t out[sizeof(uint32_t) + DS4_TP_AGREE_CARRY_MAX], in[sizeof(uint32_t) + DS4_TP_AGREE_CARRY_MAX];
    memcpy(out, value, sizeof(uint32_t));
    if (len) {
        memcpy(out + sizeof(uint32_t), mine, len);
        memcpy((uint8_t *)by_rank + (size_t)tp->rank * len, mine, len);
    }
    for (uint32_t r = 0; r < tp->world && r < 8u; r++) {
        if ((int)r == tp->rank) continue;
        if (!tp_link_barrier(tp, tp->mesh ? tp->mesh_fd[r] : tp->data_fd, 0xC1u, out, in, sizeof(uint32_t) + len)) {
            if (tp->mesh) fprintf(stderr, "ds4-tp: the ranks could not agree a prefill chunk with rank %u\n", r);
            else fprintf(stderr, "ds4-tp: the ranks could not agree a prefill chunk\n");
            return 0;
        }
        uint32_t theirs = 0;
        memcpy(&theirs, in, sizeof(theirs));
        if (theirs < *value) *value = theirs;
        if (len) memcpy((uint8_t *)by_rank + (size_t)r * len, in + sizeof(uint32_t), len);
        if (!tp->mesh) break;
    }
    return 1;
}

int ds4_tp_agree_min_u32(ds4_tp *tp, uint32_t *value) {
    return ds4_tp_agree_min_u32_carry(tp, value, NULL, NULL, 0);
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_rdma_verify_window_barrier(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                         uint32_t n_slots) {
    const ds4_tp_rdma *r = &tp->rdma;
    const uint32_t srows0 = tp_rdma_block_rows_at(r, 0);
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    uint32_t framing = tp_rdma_block_messages(tp_rdma_block_wire_for(tp, slots[0], srows0), srows0);
    if (tp->ffn_bytes || r->block_has_slot_rows || nc > 1u || r->block_persist) {
        if (nc > 1u) framing = (framing ^ nc) * UINT32_C(16777619);
        if (r->block_persist) framing = (framing ^ UINT32_C(0x50455253)) * UINT32_C(16777619);
        for (uint32_t i = 0; i < n_slots; i++) {
            const uint32_t sr = tp_rdma_block_rows_at(r, i);
            const tp_block_wire wire = tp_rdma_block_wire_for(tp, slots[i], sr);
            framing = (framing ^ slots[i]) * UINT32_C(16777619);
            if (r->block_has_slot_rows)
                framing = (framing ^ sr) * UINT32_C(16777619);
            framing = (framing ^ (uint32_t)wire.unit) * UINT32_C(16777619);
            framing = (framing ^ (uint32_t)wire.msg) * UINT32_C(16777619);
        }
    }
    const uint32_t mine[6] = { rows, n_slots, slots[0], slots[n_slots - 1u],
                               framing, ds4_tp_split_epoch(tp) };
    uint32_t theirs[6] = { 0 };
    if (!tp_rdma_window_barrier_with(tp, 0xB5u, mine, theirs, sizeof(mine))) return 0;
    if (!memcmp(mine, theirs, 5u * sizeof(mine[0]))) return tp_split_epochs_agree(tp, mine[5], theirs[5], "verify");
    fprintf(stderr, "ds4-tp: the ranks disagree on a verify window: this rank %u rows x %u gates "
                    "(slots %u..%u, framing %u), the peer %u rows x %u gates "
                    "(slots %u..%u, framing %u)\n",
            mine[0], mine[1], mine[2], mine[3], mine[4],
            theirs[0], theirs[1], theirs[2], theirs[3], theirs[4]);
    return 0;
}

static bool tp_rdma_batch_block_enabled(void) {
    if (getenv("DS4_TP_DISABLE_VERIFY_WINDOW")) return false;
    const char *env = getenv("DS4_TP_RDMA_BATCH_BLOCK");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static void tp_rdma_reset_rolling_state(ds4_tp_rdma *r) {
    tp_rdma_reset_block_cable(r);
}

static int tp_rdma_drain_persist_block_window(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active || r->block_rolling || !r->block_idle) return 1;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    tp_rdma_lock_cables(tp, nc);
    int ok = r->block_layers > 0u && r->block_slots != NULL && tp->slab != NULL;
    if (ok) {
        const uint32_t slot0 = r->block_slots[0];
        const uint32_t srows0 = tp_rdma_block_rows_at(r, 0u);
        const tp_block_wire wire = tp_rdma_block_wire_for(tp, slot0, srows0);
        const uint64_t bytes = srows0 * wire.row;
        const uintptr_t slab_base =
            (uintptr_t)(tp->slab + ds4_tp_slab_batch_out_offset(tp, slot0));
        if (nc > 1u) {
            const uint64_t gm = tp_gate_msg(tp);
            for (uint32_t k = 0; ok && k < nc; k++) {
                ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
                uint64_t off_k = 0, len_k = 0;
                tp_rdma_stripe_slice(bytes, nc, k, &off_k, &len_k);
                if (len_k == 0) continue;
                const uint64_t n64 = (len_k + gm - 1u) / gm;
                const uint64_t f64 = tp_rdma_chunk_frames(len_k, gm);
                if (n64 == 0 || n64 > rk->recv_depth / 2u || f64 > rk->send_depth ||
                    !tp_rdma_ensure_work_requests(rk)) {
                    ok = 0;
                    break;
                }
                const uint32_t n = (uint32_t)n64;
                struct ibv_sge *sge = rk->win_sge + rk->recv_depth / 2u;
                struct ibv_send_wr *wr = rk->win_swr;
                memset(wr, 0, (size_t)n * sizeof(*wr));
                uint32_t wi = 0;
                for (uint64_t at = 0; at < len_k; wi++) {
                    const uint64_t chunk = len_k - at > gm ? gm : len_k - at;
                    sge[wi].addr = slab_base + off_k + at;
                    sge[wi].length = (uint32_t)chunk;
                    sge[wi].lkey = rk->mr->lkey;
                    wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
                    wr[wi].sg_list = &sge[wi];
                    wr[wi].num_sge = 1;
                    wr[wi].opcode = IBV_WR_SEND;
                    wr[wi].send_flags = IBV_SEND_SIGNALED;
                    if (wi != 0) wr[wi - 1u].next = &wr[wi];
                    at += chunk;
                }
                struct ibv_send_wr *bad = NULL;
                if (ibv_post_send(rk->qp, wr, &bad) != 0) {
                    fprintf(stderr, "ds4-tp: rdma persist-block drain post_send(cable %u): %s\n",
                            k, strerror(errno));
                    ok = 0;
                } else {
                    rk->send_outstanding += n;
                }
            }
        } else {
            const uint32_t n = tp_rdma_block_messages(wire, srows0);
            if (n == 0 || n > r->recv_depth / 2u || tp_rdma_block_frames(wire, srows0) > r->send_depth ||
                !tp_rdma_ensure_work_requests(r)) {
                ok = 0;
            } else {
                struct ibv_sge *sge = r->win_sge + r->recv_depth / 2u;
                struct ibv_send_wr *wr = r->win_swr;
                memset(wr, 0, (size_t)n * sizeof(*wr));
                uint32_t wi = 0;
                for (uint64_t at = 0; at < bytes; wi++) {
                    const uint64_t left = wire.unit - at % wire.unit;
                    const uint64_t len = left > wire.msg ? wire.msg : left;
                    sge[wi].addr = slab_base + at;
                    sge[wi].length = (uint32_t)len;
                    sge[wi].lkey = r->mr->lkey;
                    wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
                    wr[wi].sg_list = &sge[wi];
                    wr[wi].num_sge = 1;
                    wr[wi].opcode = IBV_WR_SEND;
                    wr[wi].send_flags = IBV_SEND_SIGNALED;
                    if (wi != 0) wr[wi - 1u].next = &wr[wi];
                    at += len;
                }
                struct ibv_send_wr *bad = NULL;
                if (ibv_post_send(r->qp, wr, &bad) != 0) {
                    fprintf(stderr, "ds4-tp: rdma persist-block drain post_send(slot %u): %s\n",
                            slot0, strerror(errno));
                    ok = 0;
                } else {
                    r->send_outstanding += n;
                }
            }
        }
    }
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (ok) {
        bool done = true;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (rk->block_recv_done < rk->block_posted_messages || rk->send_outstanding > 0) {
                done = false;
                if (ds4_tp_failed(tp) || !tp_rdma_drain_cable_cq(rk)) { ok = 0; break; }
            }
        }
        if (!ok || done) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected while draining persistent batch RDMA window\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout draining persistent batch RDMA window (%llu/%llu messages, %u sends pending, waited %llu ms)\n",
                        (unsigned long long)r->block_recv_done,
                        (unsigned long long)r->block_posted_messages,
                        r->send_outstanding, (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    return ok;
}

static int tp_rdma_rolling_stage_ensure_cable(ds4_tp *tp, ds4_tp_rdma *r, uint64_t need_bytes) {
    if (need_bytes == 0) return 0;
    const uint64_t max_row = tp->ffn_bytes > tp->vec_bytes ? tp->ffn_bytes : tp->vec_bytes;
    uint64_t stride = (uint64_t)DS4_TP_BATCH_MAX_ROWS * max_row;
    if (stride < need_bytes) stride = need_bytes;
    if (stride > UINT64_MAX - 127u) return 0;
    stride = (stride + 127u) & ~UINT64_C(127);
    if (r->batch_stage && r->batch_stage_mr && r->batch_stage_stride >= stride &&
        r->batch_stage_bytes >= 2u * stride) {
        return 1;
    }
    if (!r->pd || !r->api.reg_mr) return 0;
    if (r->batch_stage_mr && r->api.dereg_mr) r->api.dereg_mr(r->batch_stage_mr);
    r->batch_stage_mr = NULL;
    free(r->batch_stage);
    r->batch_stage = NULL;
    r->batch_stage_bytes = 0;
    r->batch_stage_stride = 0;
    const long p = sysconf(_SC_PAGESIZE);
    const size_t page = p >= 4096 ? (size_t)p : 4096u;
    if (stride > SIZE_MAX / 2u) return 0;
    const size_t raw = (size_t)(2u * stride);
    if (raw > SIZE_MAX - page) return 0;
    const size_t alloc_bytes = (raw + page - 1u) & ~(page - 1u);
    void *buf = NULL;
    if (posix_memalign(&buf, page, alloc_bytes) != 0 || !buf) return 0;
    memset(buf, 0, alloc_bytes);
    struct ibv_mr *mr = r->api.reg_mr(r->pd, buf, alloc_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!mr) {
        fprintf(stderr, "ds4-tp: batch RDMA window reg_mr(%zu bytes): %s\n",
                alloc_bytes, strerror(errno));
        free(buf);
        return 0;
    }
    r->batch_stage = buf;
    r->batch_stage_bytes = alloc_bytes;
    r->batch_stage_stride = stride;
    r->batch_stage_mr = mr;
    return 1;
}

static int tp_rdma_rolling_post_recv_cable(ds4_tp_rdma *r, uint32_t slot_idx) {
    const uint64_t bytes = r->block_rolling_bytes;
    const uint64_t msg = r->block_rolling_msg;
    const uint32_t n = r->block_rolling_msgs;
    if (bytes == 0 || n == 0) {
        r->block_rolling_slot = slot_idx;
        return 1;
    }
    if (slot_idx > 1u || !r->batch_stage || !r->batch_stage_mr ||
        bytes > r->batch_stage_stride || !tp_rdma_ensure_work_requests(r) ||
        n > r->recv_depth / 2u) {
        return 0;
    }
    struct ibv_sge *sge = r->win_sge;
    struct ibv_recv_wr *wr = r->win_rwr;
    memset(wr, 0, (size_t)n * sizeof(*wr));
    const uintptr_t base =
        (uintptr_t)(r->batch_stage + (uint64_t)slot_idx * r->batch_stage_stride);
    uint32_t wi = 0;
    for (uint64_t at = 0; at < bytes && wi < n; wi++) {
        const uint64_t len = bytes - at > msg ? msg : bytes - at;
        sge[wi].addr = base + at;
        sge[wi].length = (uint32_t)len;
        sge[wi].lkey = r->batch_stage_mr->lkey;
        wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | (r->block_posted_messages + wi + 1u);
        wr[wi].sg_list = &sge[wi];
        wr[wi].num_sge = 1;
        if (wi != 0) wr[wi - 1u].next = &wr[wi];
        at += len;
    }
    if (wi != n) return 0;
    struct ibv_recv_wr *bad = NULL;
    if (ibv_post_recv(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma batch-block post_recv(%llu bytes): %s\n",
                (unsigned long long)bytes, strerror(errno));
        return 0;
    }
    r->block_posted_messages += n;
    r->block_rolling_slot = slot_idx;
    return 1;
}

static int tp_rdma_rolling_batch_barrier(ds4_tp *tp, uint64_t bytes, uint64_t msg, uint32_t nc) {
    const uint32_t msg_word = (uint32_t)msg | (nc > 1u ? (nc << 24) : 0u);
    const uint32_t mine[4] = {
        (uint32_t)bytes,
        (uint32_t)(bytes >> 32),
        msg_word,
        ds4_tp_split_epoch(tp),
    };
    uint32_t theirs[4] = { 0 };
    if (!tp_rdma_window_barrier_with(tp, 0xB6u, mine, theirs, sizeof(mine))) return 0;
    if (memcmp(mine, theirs, 3u * sizeof(mine[0])) != 0) {
        fprintf(stderr, "ds4-tp: the ranks disagree on a batch RDMA window: this rank %llu bytes "
                        "(msg %u), the peer %llu bytes (msg %u)\n",
                (unsigned long long)bytes, mine[2],
                (unsigned long long)((uint64_t)theirs[0] | ((uint64_t)theirs[1] << 32)),
                theirs[2]);
        return 0;
    }
    return tp_split_epochs_agree(tp, mine[3], theirs[3], "batch");
}

static int tp_rdma_drain_rolling_batch_window(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active || !r->block_rolling) return 1;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    tp_rdma_lock_cables(tp, nc);
    int ok = 1;
    for (uint32_t k = 0; ok && k < nc; k++) {
        ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
        const uint64_t bytes = rk->block_rolling_bytes;
        const uint64_t msg = rk->block_rolling_msg;
        const uint32_t n = rk->block_rolling_msgs;
        if (bytes == 0 || n == 0) continue;
        if (!rk->batch_stage || !rk->batch_stage_mr ||
            bytes > rk->batch_stage_stride || !tp_rdma_ensure_work_requests(rk) ||
            n > rk->recv_depth / 2u || n > rk->send_depth) {
            ok = 0;
            break;
        }
        struct ibv_sge *sge = rk->win_sge + rk->recv_depth / 2u;
        struct ibv_send_wr *wr = rk->win_swr;
        memset(wr, 0, (size_t)n * sizeof(*wr));
        const uint32_t send_slot = rk->block_rolling_slot ^ 1u;
        const uintptr_t base =
            (uintptr_t)(rk->batch_stage + (uint64_t)send_slot * rk->batch_stage_stride);
        uint32_t wi = 0;
        for (uint64_t at = 0; at < bytes && wi < n; wi++) {
            const uint64_t len = bytes - at > msg ? msg : bytes - at;
            sge[wi].addr = base + at;
            sge[wi].length = (uint32_t)len;
            sge[wi].lkey = rk->batch_stage_mr->lkey;
            wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
            wr[wi].sg_list = &sge[wi];
            wr[wi].num_sge = 1;
            wr[wi].opcode = IBV_WR_SEND;
            wr[wi].send_flags = IBV_SEND_SIGNALED;
            if (wi != 0) wr[wi - 1u].next = &wr[wi];
            at += len;
        }
        if (wi != n) {
            ok = 0;
        } else {
            struct ibv_send_wr *bad = NULL;
            if (ibv_post_send(rk->qp, wr, &bad) != 0) {
                fprintf(stderr, "ds4-tp: rdma batch-block drain post_send(%llu bytes): %s\n",
                        (unsigned long long)bytes, strerror(errno));
                ok = 0;
            } else {
                rk->send_outstanding += n;
            }
        }
    }
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (ok) {
        bool done = true;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (rk->block_recv_done < rk->block_posted_messages || rk->send_outstanding > 0) {
                done = false;
                if (ds4_tp_failed(tp) || !tp_rdma_drain_cable_cq(rk)) { ok = 0; break; }
            }
        }
        if (!ok || done) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected while draining batch RDMA window\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout draining batch RDMA window (%llu/%llu messages, %u sends pending, waited %llu ms)\n",
                        (unsigned long long)r->block_recv_done,
                        (unsigned long long)r->block_posted_messages,
                        r->send_outstanding, (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    return ok;
}

static int tp_rdma_drain_batch_windows(ds4_tp *tp) {
    if (!tp_rdma_drain_rolling_batch_window(tp)) return 0;
    return tp_rdma_drain_persist_block_window(tp);
}

static bool tp_rdma_rolling_batch_wanted(const ds4_tp *tp, uint32_t rows, uint64_t bytes) {
    if (!tp || !tp->slab || !tp->rdma_active || !tp_rdma_big_gate_capable(tp)) return false;
    if (!tp_rdma_batch_block_enabled() || rows <= 1u || bytes == 0) return false;
    if (!atomic_load_explicit(&tp->batch_decode_active, memory_order_acquire)) return false;
    const ds4_tp_rdma *r = &tp->rdma;
    if (r->block_active && !r->block_rolling && !r->block_idle) return false;
    return r->batch_stage_mr != NULL || (r->pd != NULL && r->api.reg_mr != NULL);
}

static uint32_t tp_rdma_rolling_cables_for(const ds4_tp *tp, uint64_t bytes) {
    if (bytes < DS4_TP_STRIPE_MIN_BYTES) return 1u;
    const uint32_t nc = tp_rdma_batch_stripe_cables(tp);
    if (nc <= 1u) return 1u;
    for (uint32_t k = 0; k < nc; k++) {
        uint64_t off_k = 0, len_k = 0;
        tp_rdma_stripe_slice(bytes, nc, k, &off_k, &len_k);
        if (len_k == 0) continue;
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        if (!rk->batch_stage_mr && (!rk->pd || !rk->api.reg_mr)) return 1u;
    }
    return nc;
}

static int tp_rdma_rolling_batch_arm(ds4_tp *tp, uint64_t bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    if (r->block_active && !r->block_rolling && !r->block_idle) return 0;
    const uint64_t gate_msg = tp_gate_msg(tp);
    const uint32_t nc = tp_rdma_rolling_cables_for(tp, bytes);
    const uint64_t msg0 = bytes <= gate_msg ? bytes : gate_msg;
    const uint32_t epoch = ds4_tp_split_epoch(tp);
    uint64_t off[DS4_TP_MAX_CABLES], len[DS4_TP_MAX_CABLES], msg_k[DS4_TP_MAX_CABLES];
    uint32_t msgs_k[DS4_TP_MAX_CABLES];
    for (uint32_t k = 0; k < nc; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        tp_rdma_stripe_slice(bytes, nc, k, &off[k], &len[k]);
        if (len[k] == 0) { msg_k[k] = 0; msgs_k[k] = 0; continue; }
        msg_k[k] = len[k] <= gate_msg ? len[k] : gate_msg;
        const uint64_t m64 = msg_k[k] ? (len[k] + msg_k[k] - 1u) / msg_k[k] : 0u;
        const uint64_t f64 = msg_k[k] ? tp_rdma_chunk_frames(len[k], msg_k[k]) : 0u;
        if (m64 == 0 || m64 > rk->recv_depth / 2u || m64 > rk->send_depth ||
            f64 == 0 || f64 > rk->recv_depth / 2u || f64 > rk->send_depth) {
            fprintf(stderr, "ds4-tp: batch RDMA window cannot arm: %llu bytes (%llu msgs, %llu frames) "
                            "exceeds queue depth recv %u send %u\n",
                    (unsigned long long)len[k], (unsigned long long)m64,
                    (unsigned long long)f64, rk->recv_depth, rk->send_depth);
            return 0;
        }
        msgs_k[k] = (uint32_t)m64;
    }
    if (r->block_active && r->block_rolling) {
        const uint32_t armed_nc = r->block_cables > 1u ? r->block_cables : 1u;
        if (r->block_rolling_bytes == len[0] && r->block_rolling_msg == msg_k[0] &&
            r->block_rolling_epoch == epoch && armed_nc == nc &&
            r->block_rows == (uint32_t)(bytes & UINT32_MAX) &&
            r->block_rows_form == (uint32_t)(bytes >> 32)) {
            return 1;
        }
        if (!tp_rdma_drain_rolling_batch_window(tp)) return 0;
    }
    if (!tp_rdma_drain_persist_block_window(tp)) return 0;
    if (!tp_rdma_drain_decode_window(tp)) return 0;
    for (uint32_t k = 0; k < nc; k++) {
        if (len[k] == 0) continue;
        if (!tp_rdma_rolling_stage_ensure_cable(tp, tp_rdma_cable_ptr(tp, k), len[k])) return 0;
    }
    tp_rdma_lock_cables(tp, nc);
    for (uint32_t k = 0; k < nc; k++) tp_rdma_reset_block_cable(tp_rdma_cable_ptr(tp, k));
    r->block_active = true;
    r->block_rolling = true;
    r->block_cables = nc;
    r->block_rows = (uint32_t)(bytes & UINT32_MAX);
    r->block_rows_form = (uint32_t)(bytes >> 32);
    r->block_layers = 0;
    int ok = 1;
    for (uint32_t k = 0; ok && k < nc; k++) {
        ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
        rk->block_rolling_bytes = len[k];
        rk->block_rolling_msg = msg_k[k];
        rk->block_rolling_msgs = msgs_k[k];
        rk->block_rolling_epoch = epoch;
        ok = tp_rdma_rolling_post_recv_cable(rk, 0u);
    }
    if (!ok) tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    if (!ok) {
        fprintf(stderr, "ds4-tp: batch RDMA window cannot arm: initial receive post failed (%llu bytes)\n",
                (unsigned long long)bytes);
        return 0;
    }
    if (!tp_rdma_rolling_batch_barrier(tp, bytes, nc > 1u ? gate_msg : msg0, nc)) {
        fprintf(stderr, "ds4-tp: batch RDMA window cannot arm: peer barrier failed (%llu bytes)\n",
                (unsigned long long)bytes);
        tp_rdma_lock_cables(tp, nc);
        tp_rdma_reset_block_all(tp);
        tp_rdma_unlock_cables(tp, nc);
        return 0;
    }
    if (getenv("DS4_TP_BIG_GATE_DEBUG")) {
        fprintf(stderr, "ds4-tp: batch RDMA window armed: %llu bytes (%u msg%s, %u cable%s)\n",
                (unsigned long long)bytes, msgs_k[0], msgs_k[0] == 1u ? "" : "s",
                nc, nc == 1u ? "" : "s");
    }
    {
        static int said;
        if (__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED) == 0) {
            fprintf(stderr, "ds4-tp: rank %d armed a batch RDMA window (%llu bytes, %u msg%s%s)\n",
                    tp->rank, (unsigned long long)bytes, msgs_k[0], msgs_k[0] == 1u ? "" : "s",
                    nc > 1u ? ", striped" : "");
        }
    }
    return 1;
}

static int tp_rdma_rolling_batch_send(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                      uint32_t rows, const void *src, uint64_t bytes) {
    if (!src || !tp_rdma_rolling_batch_arm(tp, bytes)) return 0;
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    const bool prof = ds4_tp_profile_enabled() != 0;
    const double tp0 = prof ? tp_now_ms() : 0.0;
    tp_rdma_lock_cables(tp, nc);
    int ok = 1;
    uint64_t off[DS4_TP_MAX_CABLES], len[DS4_TP_MAX_CABLES];
    for (uint32_t k = 0; ok && k < nc; k++) {
        ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
        tp_rdma_stripe_slice(bytes, nc, k, &off[k], &len[k]);
        const uint32_t cur_slot = rk->block_rolling_slot;
        rk->block_rolling_cur_slot = cur_slot;
        rk->block_current_base = rk->block_posted_messages - rk->block_rolling_msgs;
        ok = tp_rdma_rolling_post_recv_cable(rk, cur_slot ^ 1u);
    }
    const double tp1 = prof ? tp_now_ms() : 0.0;
    for (uint32_t k = 0; ok && k < nc; k++) {
        ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
        const uint64_t kbytes = rk->block_rolling_bytes;
        const uint64_t msg = rk->block_rolling_msg;
        const uint32_t n = rk->block_rolling_msgs;
        if (kbytes == 0 || n == 0) continue;
        struct ibv_sge *sge = rk->win_sge + rk->recv_depth / 2u;
        struct ibv_send_wr *wr = rk->win_swr;
        memset(wr, 0, (size_t)n * sizeof(*wr));
        const uintptr_t base = (uintptr_t)((const uint8_t *)src + off[k]);
        uint32_t wi = 0;
        for (uint64_t at = 0; at < kbytes && wi < n; wi++) {
            const uint64_t chunk = kbytes - at > msg ? msg : kbytes - at;
            sge[wi].addr = base + at;
            sge[wi].length = (uint32_t)chunk;
            sge[wi].lkey = rk->mr->lkey;
            wr[wi].wr_id = DS4_TP_RDMA_BLOCK_WR_TAG | 1u;
            wr[wi].sg_list = &sge[wi];
            wr[wi].num_sge = 1;
            wr[wi].opcode = IBV_WR_SEND;
            wr[wi].send_flags = IBV_SEND_SIGNALED;
            if (wi != 0) wr[wi - 1u].next = &wr[wi];
            at += chunk;
        }
        if (wi != n) {
            ok = 0;
        } else {
            struct ibv_send_wr *bad = NULL;
            if (ibv_post_send(rk->qp, wr, &bad) != 0) {
                fprintf(stderr, "ds4-tp: rdma batch-block post_send(slot %u rows %u..%u): %s\n",
                        layer, row0, row0 + rows, strerror(errno));
                ok = 0;
            } else {
                rk->send_outstanding += n;
                if (nc > 1u) tp->cable_bytes[k] += 2u * kbytes;
            }
        }
    }
    if (!ok) tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    if (prof && ok) {
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_POST_RECV, tp1 - tp0);
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_POST_SEND, tp_now_ms() - tp1);
    }
    return ok;
}

static int tp_rdma_rolling_batch_wait(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                      uint32_t rows, void *dst, uint64_t bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint64_t armed_bytes = (uint64_t)r->block_rows | ((uint64_t)r->block_rows_form << 32);
    if (!dst || !r->block_active || !r->block_rolling || bytes != armed_bytes) return 0;
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    uint64_t want[DS4_TP_MAX_CABLES] = {0};
    for (uint32_t k = 0; k < nc; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        want[k] = rk->block_current_base + rk->block_rolling_msgs;
    }
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    const double tw0 = ds4_tp_profile_enabled() ? tp_now_ms() : 0.0;
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    int ok = 1;
    while (ok) {
        bool done = true;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (rk->block_recv_done < want[k] || rk->send_outstanding > 0) {
                done = false;
                if (ds4_tp_failed(tp) || !tp_rdma_drain_cable_cq(rk)) { ok = 0; break; }
            }
        }
        if (!ok || done) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected during batch-block gate\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: timeout waiting batch-block gate slot %u rows %u..%u "
                                "(%llu/%llu messages, %u sends pending, waited %llu ms)\n",
                        layer, row0, row0 + rows, (unsigned long long)r->block_recv_done,
                        (unsigned long long)want[0], r->send_outstanding, (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    if (!ok) {
        tp_rdma_lock_cables(tp, nc);
        tp_rdma_reset_block_all(tp);
        tp_rdma_unlock_cables(tp, nc);
        return 0;
    }
    atomic_thread_fence(memory_order_acquire);
    for (uint32_t k = 0; k < nc; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        uint64_t off_k = 0, len_k = 0;
        tp_rdma_stripe_slice(bytes, nc, k, &off_k, &len_k);
        if (len_k == 0) continue;
        memcpy((uint8_t *)dst + off_k,
               rk->batch_stage + (uint64_t)rk->block_rolling_cur_slot * rk->batch_stage_stride,
               (size_t)len_k);
    }
    if (tw0 > 0.0) {
        ds4_tp_profile_note(DS4_TP_PROF_BLOCK_PEER_WAIT, tp_now_ms() - tw0);
    }
    return 1;
}

static int tp_rdma_big_gate_exchange_sizes(ds4_tp *tp, const void *out, uint64_t bytes,
                                           void *in, uint64_t in_bytes);

static int tp_rdma_big_gate_exchange(ds4_tp *tp,
                                     const void *out,
                                     void *in,
                                     uint64_t bytes) {
    return tp_rdma_big_gate_exchange_sizes(tp, out, bytes, in, bytes);
}

static struct {
    uint32_t windows;
    double prep, copy, post, barrier, wire, out;
} tp_window_phases;

enum { TP_BIG_GATE_COPY_CHUNKS = 4 };

static uint32_t tp_big_gate_chunk_len(uint64_t idx, uint32_t chunks, uint64_t win_bytes, uint64_t msg) {
    return idx + 1u < chunks || win_bytes % msg == 0u ? (uint32_t)msg : (uint32_t)(win_bytes % msg);
}

static int tp_rdma_big_gate_exchange_striped(ds4_tp *tp, const void *out, uint64_t bytes,
                                             void *in, uint64_t in_bytes) {
    static int phases = -1;
    if (phases < 0) {
        const char *env = getenv("DS4_TP_BIG_GATE_DEBUG");
        phases = env && env[0] == '2';
    }
    const uint32_t nc = tp->n_cables;
    const uint64_t MSG = tp->bulk_msg ? tp->bulk_msg : DS4_TP_RDMA_MAX_MSG;
    struct {
        ds4_tp_rdma *r;
        const uint8_t *src; uint8_t *dst;
        uint64_t bytes, in_bytes, off, in_off;
        uint8_t *stage_send, *stage_recv;
        uint32_t depth, chunks_out, chunks_in, sent, send_done, recv_done, copied;
        uint64_t win_bytes, win_in_bytes;
        uint64_t recv_seen[4], send_seen[4];
    } c[DS4_TP_MAX_CABLES];
    memset(c, 0, sizeof(c));
    const uintptr_t slab_lo = (uintptr_t)tp->slab;
    const uintptr_t slab_hi = slab_lo + tp->slab_bytes;
    const bool in_slab =
        (uintptr_t)out >= slab_lo && (uintptr_t)out <= slab_hi && bytes <= slab_hi - (uintptr_t)out &&
        (uintptr_t)in >= slab_lo && (uintptr_t)in <= slab_hi && in_bytes <= slab_hi - (uintptr_t)in;
    static int no_copy = -1;
    if (no_copy < 0) {
        const char *env = getenv("DS4_TP_BIG_GATE_NO_COPY");
        no_copy = env && env[0] && strcmp(env, "0") != 0;
    }
    const bool direct = in_slab;
    const bool copy = !direct && !no_copy;
    const uint32_t post_cap = copy ? (uint32_t)TP_BIG_GATE_COPY_CHUNKS : 64u;
    const uint64_t stage_bytes = tp_batch_region_bytes(tp);
    const uint64_t stage_part = stage_bytes / nc / MSG * MSG;
    const uint32_t chunks_total_out = (uint32_t)((bytes + MSG - 1u) / MSG);
    const uint32_t chunks_total_in = (uint32_t)((in_bytes + MSG - 1u) / MSG);
    const uint32_t q_out = (chunks_total_out + nc - 1u) / nc, q_in = (chunks_total_in + nc - 1u) / nc;
    for (uint32_t k = 0; k < nc; k++) {
        c[k].r = k == 0 ? &tp->rdma : &tp->cable[k - 1u];
        if (!c[k].r->qp || !c[k].r->mr) {
            fprintf(stderr, "ds4-tp: striped big gate: cable %u is not open\n", k);
            return 0;
        }
        const uint64_t o0 = (uint64_t)k * q_out * MSG;
        const uint64_t o1 = (uint64_t)(k + 1u) * q_out * MSG;
        const uint64_t i0 = (uint64_t)k * q_in * MSG;
        const uint64_t i1 = (uint64_t)(k + 1u) * q_in * MSG;
        c[k].src = (const uint8_t *)out + (o0 < bytes ? o0 : bytes);
        c[k].bytes = o1 < bytes ? o1 - (o0 < bytes ? o0 : bytes) : (o0 < bytes ? bytes - o0 : 0u);
        c[k].dst = (uint8_t *)in + (i0 < in_bytes ? i0 : in_bytes);
        c[k].in_bytes = i1 < in_bytes ? i1 - (i0 < in_bytes ? i0 : in_bytes) : (i0 < in_bytes ? in_bytes - i0 : 0u);
        c[k].stage_send = tp->slab + tp->batch_out_off + (uint64_t)k * stage_part;
        c[k].stage_recv = tp->slab + tp->batch_in_off + (uint64_t)k * stage_part;
        uint32_t depth = c[k].r->recv_depth ? c[k].r->recv_depth : 64u;
        if (depth > 256u) depth = 256u;
        {
            const uint32_t frames = (uint32_t)(MSG / 4096u);
            const uint32_t by_frames = frames ? (c[k].r->recv_depth ? c[k].r->recv_depth : 64u) / frames : depth;
            if (depth > by_frames) depth = by_frames;
            if (depth == 0u) depth = 1u;
        }
        if (!direct) {
            const uint32_t stage_slots = (uint32_t)(stage_part / MSG);
            if (depth > stage_slots) depth = stage_slots;
            if (depth == 0u) return 0;
        }
        c[k].depth = depth;
        if (!tp_rdma_ensure_work_requests(c[k].r)) return 0;
    }
    uint8_t tag = 1;
    for (;;) {
        bool left = false;
        for (uint32_t k = 0; k < nc; k++)
            if (c[k].off < c[k].bytes || c[k].in_off < c[k].in_bytes) left = true;
        if (!left) break;
        const double w0 = phases ? tp_now_sec() : 0.0;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *r = c[k].r;
            const uint64_t remaining = c[k].bytes - c[k].off, in_remaining = c[k].in_bytes - c[k].in_off;
            c[k].chunks_out = (uint32_t)((remaining + MSG - 1u) / MSG);
            c[k].chunks_in = (uint32_t)((in_remaining + MSG - 1u) / MSG);
            if (c[k].chunks_out > c[k].depth) c[k].chunks_out = c[k].depth;
            if (c[k].chunks_in > c[k].depth) c[k].chunks_in = c[k].depth;
            c[k].win_bytes = c[k].win_in_bytes = 0;
            c[k].sent = c[k].send_done = c[k].recv_done = c[k].copied = 0;
            memset(c[k].recv_seen, 0, sizeof(c[k].recv_seen));
            memset(c[k].send_seen, 0, sizeof(c[k].send_seen));
            for (uint32_t i = 0; i < c[k].chunks_in; i++) {
                const uint64_t rest = in_remaining - c[k].win_in_bytes;
                const uint32_t len = (uint32_t)(rest > MSG ? MSG : rest);
                r->win_sge[i] = (struct ibv_sge) {
                    .addr = direct ? (uintptr_t)(c[k].dst + c[k].in_off + c[k].win_in_bytes)
                                   : (uintptr_t)(c[k].stage_recv + c[k].win_in_bytes),
                    .length = len,
                    .lkey = r->mr->lkey,
                };
                memset(&r->win_rwr[i], 0, sizeof(r->win_rwr[i]));
                r->win_rwr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
                r->win_rwr[i].sg_list = &r->win_sge[i];
                r->win_rwr[i].num_sge = 1;
                r->win_rwr[i].next = i + 1u < c[k].chunks_in ? &r->win_rwr[i + 1u] : NULL;
                c[k].win_in_bytes += len;
            }
            for (uint32_t i = 0; i < c[k].chunks_out; i++) {
                const uint64_t rest = remaining - c[k].win_bytes;
                const uint32_t len = (uint32_t)(rest > MSG ? MSG : rest);
                r->win_sge[c[k].depth + i] = (struct ibv_sge) {
                    .addr = direct ? (uintptr_t)(c[k].src + c[k].off + c[k].win_bytes)
                                   : (uintptr_t)(c[k].stage_send + c[k].win_bytes),
                    .length = len,
                    .lkey = r->mr->lkey,
                };
                c[k].win_bytes += len;
            }
            const double p0 = phases ? tp_now_sec() : 0.0;
            for (uint32_t c0 = 0; c0 < c[k].chunks_in; c0 += 64u) {
                const uint32_t c1 = c0 + 64u < c[k].chunks_in ? c0 + 64u : c[k].chunks_in;
                r->win_rwr[c1 - 1u].next = NULL;
                struct ibv_recv_wr *bad_recv = NULL;
                if (ibv_post_recv(r->qp, &r->win_rwr[c0], &bad_recv) != 0) {
                    fprintf(stderr, "ds4-tp: striped big gate post_recv(cable %u, %u of %u): %s\n",
                            k, c0, c[k].chunks_in, strerror(errno));
                    return 0;
                }
            }
            if (phases) tp_window_phases.post += tp_now_sec() - p0;
        }
        atomic_thread_fence(memory_order_release);
        const double w1 = phases ? tp_now_sec() : 0.0;
        if (!tp_rdma_window_barrier(tp, tag)) {
            fprintf(stderr, "ds4-tp: striped big gate window barrier failed\n");
            return 0;
        }
        tag++;
        const double w2 = phases ? tp_now_sec() : 0.0;
        const double deadline = tp_now_sec() + (double)tp_big_gate_wait_ms(tp) / 1000.0;
        uint32_t peer_poll = 0;
        double in_wire = 0.0;
        for (;;) {
            bool pending = false;
            int polled = 0;
            for (uint32_t k = 0; k < nc; k++) {
                ds4_tp_rdma *r = c[k].r;
                const uint32_t send_depth = r->send_depth ? r->send_depth : 256u;
                if (c[k].recv_done >= c[k].chunks_in && c[k].send_done >= c[k].chunks_out) continue;
                pending = true;
                if (c[k].sent < c[k].chunks_out && c[k].sent - c[k].send_done < send_depth) {
                    uint32_t n = c[k].chunks_out - c[k].sent;
                    if (n > post_cap) n = post_cap;
                    if (n > send_depth - (c[k].sent - c[k].send_done))
                        n = send_depth - (c[k].sent - c[k].send_done);
                    if (copy) {
                        const double m0 = phases ? tp_now_sec() : 0.0;
                        for (uint32_t i = 0; i < n; i++) {
                            const uint64_t at = (uint64_t)(c[k].sent + i) * MSG;
                            memcpy(c[k].stage_send + at, c[k].src + c[k].off + at,
                                   r->win_sge[c[k].depth + c[k].sent + i].length);
                        }
                        if (phases) {
                            const double dt = tp_now_sec() - m0;
                            tp_window_phases.copy += dt;
                            in_wire += dt;
                        }
                    }
                    for (uint32_t i = 0; i < n; i++) {
                        struct ibv_send_wr *w = &r->win_swr[i];
                        memset(w, 0, sizeof(*w));
                        w->wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)(c[k].sent + i) + 1u);
                        w->sg_list = &r->win_sge[c[k].depth + c[k].sent + i];
                        w->num_sge = 1;
                        w->opcode = IBV_WR_SEND;
                        w->send_flags = IBV_SEND_SIGNALED;
                        w->next = i + 1u < n ? &r->win_swr[i + 1u] : NULL;
                    }
                    struct ibv_send_wr *bad_send = NULL;
                    if (ibv_post_send(r->qp, r->win_swr, &bad_send) != 0) {
                        fprintf(stderr, "ds4-tp: striped big gate post_send(cable %u, %u): %s\n", k, n, strerror(errno));
                        return 0;
                    }
                    c[k].sent += n;
                }
                struct ibv_wc wc[64];
                int nwc = ibv_poll_cq(r->cq, 64, wc);
                if (nwc < 0) {
                    fprintf(stderr, "ds4-tp: striped big gate poll_cq failed on cable %u: %s\n", k, strerror(errno));
                    return 0;
                }
                polled += nwc;
                for (int i = 0; i < nwc; i++) {
                    if (wc[i].status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "ds4-tp: striped big gate completion error on cable %u: %s\n",
                                k, tp_wc_status_str(wc[i].status));
                        return 0;
                    }
                    if ((wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) == 0) {
                        if (wc[i].opcode & IBV_WC_RECV) {
                            if (wc[i].wr_id > r->recv_done) r->recv_done = wc[i].wr_id;
                        } else if (r->send_outstanding > 0) {
                            r->send_outstanding--;
                        }
                        continue;
                    }
                    const uint64_t idx = (wc[i].wr_id & ~DS4_TP_RDMA_BULK_WR_TAG) - 1u;
                    const bool received = (wc[i].opcode & IBV_WC_RECV) != 0;
                    uint64_t *seen = received ? c[k].recv_seen : c[k].send_seen;
                    if (idx >= (received ? c[k].chunks_in : c[k].sent) ||
                        (seen[idx / 64u] & (UINT64_C(1) << (idx % 64u)))) {
                        fprintf(stderr, "ds4-tp: duplicate or invalid striped big gate completion %llu on cable %u\n",
                                (unsigned long long)wc[i].wr_id, k);
                        return 0;
                    }
                    seen[idx / 64u] |= UINT64_C(1) << (idx % 64u);
                    if (received) {
                        const uint32_t want = tp_big_gate_chunk_len(idx, c[k].chunks_in, c[k].win_in_bytes, MSG);
                        if (wc[i].byte_len != want) {
                            fprintf(stderr, "ds4-tp: striped big gate chunk %llu on cable %u received %u bytes, expected %u\n",
                                    (unsigned long long)idx, k, wc[i].byte_len, want);
                            return 0;
                        }
                        c[k].recv_done++;
                    } else {
                        c[k].send_done++;
                    }
                }
                if (copy && c[k].copied < c[k].recv_done) {
                    const double m0 = phases ? tp_now_sec() : 0.0;
                    atomic_thread_fence(memory_order_acquire);
                    for (uint32_t m = 0; m < post_cap && c[k].copied < c[k].chunks_in &&
                         ((c[k].recv_seen[c[k].copied / 64u] >> (c[k].copied % 64u)) & 1u); m++, c[k].copied++) {
                        const uint64_t at = (uint64_t)c[k].copied * MSG;
                        memcpy(c[k].dst + c[k].in_off + at, c[k].stage_recv + at,
                               tp_big_gate_chunk_len(c[k].copied, c[k].chunks_in, c[k].win_in_bytes, MSG));
                    }
                    if (phases) {
                        const double dt = tp_now_sec() - m0;
                        tp_window_phases.out += dt;
                        in_wire += dt;
                    }
                }
            }
            if (!pending) break;
            if (polled == 0 && (peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
                fprintf(stderr, "ds4-tp: peer disconnected during a striped big gate\n");
                return 0;
            }
            if (polled == 0 && tp_now_sec() > deadline) {
                for (uint32_t k = 0; k < nc; k++)
                    fprintf(stderr, "ds4-tp: timeout in a striped big gate window: cable %u %u/%u recvs, %u/%u sends\n",
                            k, c[k].recv_done, c[k].chunks_in, c[k].send_done, c[k].chunks_out);
                return 0;
            }
        }
        atomic_thread_fence(memory_order_acquire);
        const double w3 = phases ? tp_now_sec() : 0.0;
        for (uint32_t k = 0; k < nc; k++) {
            for (; copy && c[k].copied < c[k].chunks_in; c[k].copied++) {
                const uint64_t at = (uint64_t)c[k].copied * MSG;
                memcpy(c[k].dst + c[k].in_off + at, c[k].stage_recv + at,
                       tp_big_gate_chunk_len(c[k].copied, c[k].chunks_in, c[k].win_in_bytes, MSG));
            }
            c[k].off += c[k].win_bytes;
            c[k].in_off += c[k].win_in_bytes;
            tp->cable_bytes[k] += c[k].win_bytes + c[k].win_in_bytes;
        }
        if (phases) {
            const double w4 = tp_now_sec();
            tp_window_phases.windows++;
            tp_window_phases.prep += w1 - w0;
            tp_window_phases.barrier += w2 - w1;
            tp_window_phases.wire += w3 - w2 - in_wire;
            tp_window_phases.out += w4 - w3;
        }
    }
    return 1;
}

static int tp_rdma_big_gate_exchange_sizes(ds4_tp *tp, const void *out, uint64_t bytes,
                                           void *in, uint64_t in_bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    memset(&tp_window_phases, 0, sizeof(tp_window_phases));
    static int phases = -1;
    if (phases < 0) {
        const char *env = getenv("DS4_TP_BIG_GATE_DEBUG");
        phases = env && env[0] == '2';
    }
    const uint64_t MSG = tp->bulk_msg ? tp->bulk_msg : DS4_TP_RDMA_MAX_MSG;
    if (!tp_rdma_big_gate_capable(tp) || r->recv_window_active || r->block_active) {
        fprintf(stderr, "ds4-tp: big gate unavailable or RDMA window still active\n");
        return 0;
    }
    if (tp->n_cables > 1u && (bytes >= DS4_TP_STRIPE_MIN_BYTES || in_bytes >= DS4_TP_STRIPE_MIN_BYTES))
        return tp_rdma_big_gate_exchange_striped(tp, out, bytes, in, in_bytes);
    const uintptr_t slab_lo = (uintptr_t)tp->slab;
    const uintptr_t slab_hi = slab_lo + tp->slab_bytes;
    const uintptr_t out_lo = (uintptr_t)out;
    const uintptr_t in_lo = (uintptr_t)in;
    const bool in_slab =
        out_lo >= slab_lo && out_lo <= slab_hi && bytes <= slab_hi - out_lo &&
        in_lo >= slab_lo && in_lo <= slab_hi && in_bytes <= slab_hi - in_lo;
    struct ibv_mr *out_mr = r->mr;
    struct ibv_mr *in_mr = r->mr;
    static int no_copy = -1;
    if (no_copy < 0) {
        const char *env = getenv("DS4_TP_BIG_GATE_NO_COPY");
        no_copy = env && env[0] && strcmp(env, "0") != 0;
    }
    const bool direct = in_slab;
    const bool copy = !direct && !no_copy;
    const uint32_t post_cap = copy ? (uint32_t)TP_BIG_GATE_COPY_CHUNKS : 64u;
    uint8_t *stage_send = tp->slab + tp->batch_out_off;
    uint8_t *stage_recv = tp->slab + tp->batch_in_off;
    const uint64_t stage_bytes = tp_batch_region_bytes(tp);
    uint32_t depth = r->recv_depth ? r->recv_depth : 64u;
    if (depth > 256u) depth = 256u;
    {
        const uint32_t frames = (uint32_t)(MSG / 4096u);
        const uint32_t by_frames = frames ? (r->recv_depth ? r->recv_depth : 64u) / frames : depth;
        if (depth > by_frames) depth = by_frames;
        if (depth == 0u) depth = 1u;
    }
    if (!direct) {
        const uint32_t stage_slots = (uint32_t)(stage_bytes / MSG);
        if (depth > stage_slots) depth = stage_slots;
        if (depth == 0u) return 0;
        out_mr = in_mr = r->mr;
    }
    if (!tp_rdma_ensure_work_requests(r)) return 0;
    const uint32_t send_depth = r->send_depth ? r->send_depth : 256u;
    uint64_t off = 0, in_off = 0;
    uint8_t tag = 1;
    while (off < bytes || in_off < in_bytes) {
        const double w0 = phases ? tp_now_sec() : 0.0;
        const uint64_t remaining = bytes - off, in_remaining = in_bytes - in_off;
        uint32_t chunks_out = (uint32_t)((remaining + MSG - 1u) / MSG);
        uint32_t chunks_in = (uint32_t)((in_remaining + MSG - 1u) / MSG);
        if (chunks_out > depth) chunks_out = depth;
        if (chunks_in > depth) chunks_in = depth;
        uint64_t win_bytes = 0, win_in_bytes = 0;
        for (uint32_t i = 0; i < chunks_in; i++) {
            const uint64_t left = in_remaining - win_in_bytes;
            const uint32_t len = (uint32_t)(left > MSG ? MSG : left);
            r->win_sge[i] = (struct ibv_sge) {
                .addr = direct ? in_lo + in_off + win_in_bytes : (uintptr_t)(stage_recv + win_in_bytes),
                .length = len,
                .lkey = in_mr->lkey,
            };
            memset(&r->win_rwr[i], 0, sizeof(r->win_rwr[i]));
            r->win_rwr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
            r->win_rwr[i].sg_list = &r->win_sge[i];
            r->win_rwr[i].num_sge = 1;
            r->win_rwr[i].next = i + 1u < chunks_in ? &r->win_rwr[i + 1u] : NULL;
            win_in_bytes += len;
        }
        for (uint32_t i = 0; i < chunks_out; i++) {
            const uint64_t left = remaining - win_bytes;
            const uint32_t len = (uint32_t)(left > MSG ? MSG : left);
            r->win_sge[depth + i] = (struct ibv_sge) {
                .addr = direct ? out_lo + off + win_bytes : (uintptr_t)(stage_send + win_bytes),
                .length = len,
                .lkey = out_mr->lkey,
            };
            win_bytes += len;
        }
        const uint32_t chunks = chunks_in;
        for (uint32_t c0 = 0; c0 < chunks; c0 += 64u) {
            const uint32_t c1 = c0 + 64u < chunks ? c0 + 64u : chunks;
            r->win_rwr[c1 - 1u].next = NULL;
            struct ibv_recv_wr *bad_recv = NULL;
            if (chunks && ibv_post_recv(r->qp, &r->win_rwr[c0], &bad_recv) != 0) {
                fprintf(stderr, "ds4-tp: big gate post_recv(%u of %u): %s\n", c0, chunks, strerror(errno));
                return 0;
            }
        }
        atomic_thread_fence(memory_order_release);
        const double w1 = phases ? tp_now_sec() : 0.0;
        if (!tp_rdma_window_barrier(tp, tag)) {
            fprintf(stderr, "ds4-tp: big gate window barrier failed\n");
            return 0;
        }
        tag++;
        const double w2 = phases ? tp_now_sec() : 0.0;
        uint32_t sent = 0, send_done = 0, recv_done = 0, copied = 0;
        uint64_t recv_seen[4] = {0}, send_seen[4] = {0};
        const double deadline = tp_now_sec() + (double)tp_big_gate_wait_ms(tp) / 1000.0;
        uint32_t peer_poll = 0;
        double in_wire = 0.0;
        while (recv_done < chunks || send_done < chunks_out) {
            if (sent < chunks_out && sent - send_done < send_depth) {
                uint32_t n = chunks_out - sent;
                if (n > post_cap) n = post_cap;
                if (n > send_depth - (sent - send_done))
                    n = send_depth - (sent - send_done);
                for (uint32_t i = 0; copy && i < n; i++) {
                    const uint64_t at = (uint64_t)(sent + i) * MSG;
                    memcpy(stage_send + at, (const uint8_t *)out + off + at, r->win_sge[depth + sent + i].length);
                }
                for (uint32_t i = 0; i < n; i++) {
                    struct ibv_send_wr *w = &r->win_swr[i];
                    memset(w, 0, sizeof(*w));
                    w->wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)(sent + i) + 1u);
                    w->sg_list = &r->win_sge[depth + sent + i];
                    w->num_sge = 1;
                    w->opcode = IBV_WR_SEND;
                    w->send_flags = IBV_SEND_SIGNALED;
                    w->next = i + 1u < n ? &r->win_swr[i + 1u] : NULL;
                }
                struct ibv_send_wr *bad_send = NULL;
                if (ibv_post_send(r->qp, r->win_swr, &bad_send) != 0) {
                    fprintf(stderr, "ds4-tp: big gate post_send(%u): %s\n", n, strerror(errno));
                    return 0;
                }
                sent += n;
            }
            struct ibv_wc wc[64];
            int nwc = ibv_poll_cq(r->cq, 64, wc);
            if (nwc < 0) {
                fprintf(stderr, "ds4-tp: big gate poll_cq failed at %llu/%llu bytes: %s\n",
                    (unsigned long long)off, (unsigned long long)bytes, strerror(errno));
                return 0;
            }
            for (int i = 0; i < nwc; i++) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "ds4-tp: big gate completion error: %s\n",
                            tp_wc_status_str(wc[i].status));
                    return 0;
                }
                if ((wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) == 0) {
                    if (wc[i].opcode & IBV_WC_RECV) {
                        if (wc[i].wr_id > r->recv_done) r->recv_done = wc[i].wr_id;
                    } else if (r->send_outstanding > 0) {
                        r->send_outstanding--;
                    }
                    continue;
                }
                const uint64_t idx = (wc[i].wr_id & ~DS4_TP_RDMA_BULK_WR_TAG) - 1u;
                const bool received = (wc[i].opcode & IBV_WC_RECV) != 0;
                uint64_t *seen = received ? recv_seen : send_seen;
                if (idx >= (received ? chunks : sent) ||
                    (seen[idx / 64u] & (UINT64_C(1) << (idx % 64u)))) {
                    fprintf(stderr, "ds4-tp: duplicate or invalid big gate completion %llu\n",
                        (unsigned long long)wc[i].wr_id);
                    return 0;
                }
                seen[idx / 64u] |= UINT64_C(1) << (idx % 64u);
                if (received) {
                    const uint32_t want = tp_big_gate_chunk_len(idx, chunks, win_in_bytes, MSG);
                    if (wc[i].byte_len != want) {
                        fprintf(stderr, "ds4-tp: big gate chunk %llu received %u bytes, expected %u\n",
                                (unsigned long long)idx, wc[i].byte_len, want);
                        return 0;
                    }
                    recv_done++;
                } else {
                    send_done++;
                }
            }
            if (copy && copied < recv_done) {
                const double m0 = phases ? tp_now_sec() : 0.0;
                atomic_thread_fence(memory_order_acquire);
                for (uint32_t m = 0; m < post_cap && copied < chunks &&
                     ((recv_seen[copied / 64u] >> (copied % 64u)) & 1u); m++, copied++)
                    memcpy((uint8_t *)in + in_off + (uint64_t)copied * MSG, stage_recv + (uint64_t)copied * MSG,
                           tp_big_gate_chunk_len(copied, chunks, win_in_bytes, MSG));
                if (phases) {
                    const double dt = tp_now_sec() - m0;
                    tp_window_phases.out += dt;
                    in_wire += dt;
                }
            }
            if (nwc == 0 && (peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
                fprintf(stderr, "ds4-tp: peer disconnected during big gate\n");
                return 0;
            }
            if (nwc == 0 && tp_now_sec() > deadline) {
                fprintf(stderr, "ds4-tp: timeout in big gate window (%u/%u recvs, %u/%u sends, %u sent)\n",
                        recv_done, chunks, send_done, chunks_out, sent);
                return 0;
            }
        }
        atomic_thread_fence(memory_order_acquire);
        const double w3 = phases ? tp_now_sec() : 0.0;
        for (; copy && copied < chunks; copied++)
            memcpy((uint8_t *)in + in_off + (uint64_t)copied * MSG, stage_recv + (uint64_t)copied * MSG,
                   tp_big_gate_chunk_len(copied, chunks, win_in_bytes, MSG));
        off += win_bytes;
        in_off += win_in_bytes;
        tp->cable_bytes[0] += win_bytes + win_in_bytes;
        if (phases) {
            const double w4 = tp_now_sec();
            tp_window_phases.windows++;
            tp_window_phases.prep += w1 - w0;
            tp_window_phases.barrier += w2 - w1;
            tp_window_phases.wire += w3 - w2 - in_wire;
            tp_window_phases.out += w4 - w3;
        }
    }
    return 1;
}

static void tp_rdma_close_cable(ds4_tp_rdma *r) {
    free(r->win_sge); free(r->win_rwr); free(r->win_swr);
    r->win_sge = NULL; r->win_rwr = NULL; r->win_swr = NULL;
    free(r->block_slots);
    r->block_slots = NULL;
    r->block_slots_cap = 0;
    free(r->block_slot_rows);
    r->block_slot_rows = NULL;
    r->block_slot_rows_cap = 0;
    r->block_has_slot_rows = false;
    if (r->qp) r->api.destroy_qp(r->qp);
    if (r->batch_stage_mr && r->api.dereg_mr) r->api.dereg_mr(r->batch_stage_mr);
    if (r->mr) r->api.dereg_mr(r->mr);
    if (r->cq) r->api.destroy_cq(r->cq);
    if (r->pd) r->api.dealloc_pd(r->pd);
    if (r->ctx) r->api.close_device(r->ctx);
    r->batch_stage_mr = NULL;
    free(r->batch_stage);
    r->batch_stage = NULL;
    r->batch_stage_bytes = 0;
    r->batch_stage_stride = 0;
    tp_rdma_reset_rolling_state(r);
    if (r->post_lock_ready) pthread_mutex_destroy(&r->post_lock);
    r->post_lock_ready = false;
    r->qp = NULL; r->mr = NULL; r->cq = NULL; r->pd = NULL; r->ctx = NULL;
}

static void tp_rdma_close(ds4_tp *tp) {
    if (tp->n_cables > 1u || tp->cable_bytes[0]) {
        fprintf(stderr, "ds4-tp: rdma link rank %d -> rank %d carried, bulk, both ways:",
                tp->self_rank, tp->peer_rank);
        for (uint32_t c = 0; c < (tp->n_cables ? tp->n_cables : 1u); c++)
            fprintf(stderr, "%s cable %u %.1f MiB", c ? "," : "", c,
                    (double)tp->cable_bytes[c] / 1048576.0);
        fprintf(stderr, "\n");
        memset(tp->cable_bytes, 0, sizeof(tp->cable_bytes));
    }
    for (uint32_t c = 1; c < DS4_TP_MAX_CABLES; c++) {
        if (c < tp->n_cables) tp_rdma_close_cable(&tp->cable[c - 1u]);
        tp->cable[c - 1u].api.handle = NULL;
    }
    tp->n_cables = 0;
    ds4_tp_rdma *r = &tp->rdma;
    tp_rdma_close_cable(r);
    if (r->api.handle) dlclose(r->api.handle);
    r->api.handle = NULL;
}

#endif

static bool tp_peer_addr_is_local(int fd);

static uint32_t g_tp_kernel_class;

void ds4_tp_set_kernel_class(uint32_t bits) {
    g_tp_kernel_class = bits;
}

static void tp_class_words(uint32_t bits, char *out, size_t cap) {
    snprintf(out, cap, "tensor units %s, hc fold %s",
             bits & DS4_GPU_CLASS_TENSOR_UNITS ? "on" : "off",
             bits & DS4_GPU_CLASS_HC_FOLD ? "on" : "off");
}

static void tp_say_arithmetic(const ds4_tp *tp, uint32_t mine, uint32_t theirs, bool hy4) {
    const int me = tp->opt.role == DS4_TP_WORKER ? tp->rank : 0;
    const int peer = tp->opt.role == DS4_TP_WORKER ? 0 : tp->rank == 0 ? 1 : tp->rank;
    char a[64], b[64];
    tp_class_words(mine, a, sizeof(a));
    tp_class_words(theirs, b, sizeof(b));
    TP_SAY(tp->opt.said_as, "arithmetic: rank %d %s; rank %d %s\n", me, a, peer, b);
    if (mine != theirs && !hy4)
        TP_SAY(tp->opt.said_as, "ranks %d and %d round differently (%s against %s): the world's output "
               "combines both roundings\n", me, peer, a, b);
}

static int tp_hello_exchange(ds4_tp *tp, const ds4_tp_identity *id,
                             ds4_tp_hello_schedule schedule, int rdma_ok,
                             char *err, size_t errlen) {
    ds4_tp_hello_fixed mine = {
        .magic = DS4_TP_MAGIC,
        .version = tp_protocol_version(id->model_id),
        .role = (uint32_t)tp->opt.role,
        .rdma_ok = (uint32_t)rdma_ok,
        .gguf_bytes = id->gguf_bytes,
        .model_id = id->model_id,
        .n_layer = id->n_layer,
        .n_embd = id->n_embd,
        .n_vocab = id->n_vocab,
        .quant_bits = id->quant_bits,
        .ctx_size = id->ctx_size,
        .world = tp->world,
        .rank = tp->opt.role == DS4_TP_WORKER ? tp->opt.rank :
                tp->rank == 0 ? 1u : (tp->rank >= 2 ? (uint32_t)tp->rank : 0u),
        .gate_slot_start = id->gate_slot_start,
        .gate_slot_step = id->gate_slot_step,
        .gates_per_token = id->gates_per_token,
        .debug_hash = tp->opt.debug_hash > 0 ? (uint32_t)tp->opt.debug_hash : 0u,
        .kernel_class = g_tp_kernel_class,
        .prefill_chunk = schedule.prefill_chunk,
        .split_flags = schedule.split_flags | (schedule.kv_bits == 32u ? DS4_TP_HY4_KV_F32 : 0u),
    };
    memcpy(mine.gate_slot_mask, id->gate_slot_mask,
           sizeof(mine.gate_slot_mask));
    if (ds4_tp_expert_shares(mine.expert_shares) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_EXPERT_SHARES is not a list of expert counts");
        return 0;
    }
    if (ds4_tp_prefill_expert_shares(mine.prefill_expert_shares) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_PREFILL_EXPERT_SHARES is not a list of expert counts");
        return 0;
    }
    if (ds4_tp_expert_slots(mine.expert_slots) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_EXPERT_SLOTS is not a list of slot counts");
        return 0;
    }
    if (ds4_tp_dense_shares(mine.dense_shares) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_DENSE_SHARES is not a list of weights");
        return 0;
    }
    if (ds4_tp_prefill_dense_shares(mine.prefill_dense_shares) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_PREFILL_DENSE_SHARES is not a list of weights");
        return 0;
    }
    if (ds4_tp_prefill_rows_shares(mine.prefill_rows_shares) < 0) {
        tp_set_err(err, errlen, "tp hello: DS4_TP_PREFILL_ROWS_SHARES is not a list of weights");
        return 0;
    }
#if defined(DS4_TP_HAVE_VERBS) && !defined(__linux__)
    if (tp->opt.role == DS4_TP_WORKER && rdma_ok) tp->rdma_addr = tp_rdma_worker_port_addr(tp);
#endif
    mine.rdma_addr = tp->rdma_addr;
    mine.n_ports = (uint32_t)(tp->n_rdma_ports < 8 ? tp->n_rdma_ports : 8);
    for (uint32_t i = 0; i < mine.n_ports; i++) mine.ports[i] = tp->rdma_ports[i].addr;
    mine.cable_cap = tp_cable_cap();
    mine.bulk_msg = tp_bulk_msg_wanted();
    mine.gate_msg = tp_gate_msg_wanted();
    if (tp->side_lfd < 0) tp->side_lfd = tp_side_listen(tp->control_fd);
    mine.side_port = tp->side_lfd >= 0 ? tp_bound_port(tp->side_lfd) : 0u;
    {
        uint8_t tok[32];
        const int token = ds4_link_token(tok);
        memset(tok, 0, sizeof(tok));
        if (token < 0) {
            tp_set_err(err, errlen, "tp hello: DS4_TP_TOKEN is not 64 hex digits");
            return 0;
        }
        mine.token_set = token == 1 ? 1u : 0u;
        ds4_link_nonce(mine.nonce);
    }
    ds4_tp_hello_fixed theirs;
    uint8_t *wire = (uint8_t *)&theirs;
    const size_t prefix = offsetof(ds4_tp_hello_fixed, role);
    if (!tp_write_full(tp->control_fd, &mine, sizeof(mine)) ||
        !tp_read_full(tp->control_fd, wire, prefix)) {
        tp_set_err(err, errlen, "tp hello exchange failed");
        return 0;
    }
    if (theirs.magic != DS4_TP_MAGIC) {
        tp_set_err(err, errlen, "tp hello: bad magic (mixed byte order or wrong peer?)");
        return 0;
    }
    if (theirs.version != mine.version) {
        tp_set_err(err, errlen, "tp hello: protocol version %u != %u",
                   theirs.version, mine.version);
        return 0;
    }
    if (!tp_read_full(tp->control_fd, wire + prefix, sizeof(theirs) - prefix)) {
        tp_set_err(err, errlen, "tp hello exchange failed");
        return 0;
    }
    if (theirs.role == mine.role) {
        tp_set_err(err, errlen, "tp hello: both sides claim role %u", mine.role);
        return 0;
    }
    if (!ds4_link_prove(tp->control_fd, "ds4 tp control v53", "tp hello", mine.token_set, theirs.token_set,
                        mine.role, theirs.role, mine.nonce, theirs.nonce, err, errlen))
        return 0;
    tp->side_port = theirs.side_port;
    if (theirs.world && mine.world && theirs.world != mine.world) {
        tp_set_err(err, errlen,
                   "tp hello: world mismatch (local %u, peer %u)",
                   mine.world, theirs.world);
        return 0;
    }
    if (theirs.gguf_bytes != mine.gguf_bytes || theirs.model_id != mine.model_id ||
        theirs.n_layer != mine.n_layer || theirs.n_embd != mine.n_embd ||
        theirs.n_vocab != mine.n_vocab || theirs.quant_bits != mine.quant_bits ||
        theirs.gate_slot_start != mine.gate_slot_start ||
        theirs.gate_slot_step != mine.gate_slot_step ||
        theirs.gates_per_token != mine.gates_per_token ||
        memcmp(theirs.gate_slot_mask, mine.gate_slot_mask,
               sizeof(mine.gate_slot_mask)) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: model mismatch (peer gguf=%llu id=%u layers=%u embd=%u "
                   "vocab=%u qbits=%u)",
                   (unsigned long long)theirs.gguf_bytes, theirs.model_id,
                   theirs.n_layer, theirs.n_embd, theirs.n_vocab, theirs.quant_bits);
        return 0;
    }
    if (theirs.prefill_chunk != mine.prefill_chunk) {
        tp_set_err(err, errlen,
                   "tp hello: effective prefill chunks differ (local %u, peer %u): "
                   "every HY4 rank must use the same --prefill-chunk",
                   mine.prefill_chunk, theirs.prefill_chunk);
        return 0;
    }
    if (memcmp(theirs.expert_shares, mine.expert_shares, sizeof(mine.expert_shares)) != 0) {
        char a[96], b[96];
        tp_format_shares(mine.expert_shares, a, sizeof(a));
        tp_format_shares(theirs.expert_shares, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: expert shares differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_EXPERT_SHARES", a, b);
        return 0;
    }
    if (memcmp(theirs.prefill_expert_shares, mine.prefill_expert_shares,
               sizeof(mine.prefill_expert_shares)) != 0) {
        char a[96], b[96];
        tp_format_shares(mine.prefill_expert_shares, a, sizeof(a));
        tp_format_shares(theirs.prefill_expert_shares, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: prefill expert shares differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_PREFILL_EXPERT_SHARES", a, b);
        return 0;
    }
    if (memcmp(theirs.expert_slots, mine.expert_slots, sizeof(mine.expert_slots)) != 0) {
        char a[96], b[96];
        tp_format_slots(mine.expert_slots, a, sizeof(a));
        tp_format_slots(theirs.expert_slots, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: expert slots differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_EXPERT_SLOTS", a, b);
        return 0;
    }
    if (memcmp(theirs.dense_shares, mine.dense_shares, sizeof(mine.dense_shares)) != 0) {
        char a[96], b[96];
        tp_format_shares(mine.dense_shares, a, sizeof(a));
        tp_format_shares(theirs.dense_shares, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: dense shares differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_DENSE_SHARES", a, b);
        return 0;
    }
    if (memcmp(theirs.prefill_dense_shares, mine.prefill_dense_shares,
               sizeof(mine.prefill_dense_shares)) != 0) {
        char a[96], b[96];
        tp_format_shares(mine.prefill_dense_shares, a, sizeof(a));
        tp_format_shares(theirs.prefill_dense_shares, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: prefill dense shares differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_PREFILL_DENSE_SHARES", a, b);
        return 0;
    }
    if (memcmp(theirs.prefill_rows_shares, mine.prefill_rows_shares,
               sizeof(mine.prefill_rows_shares)) != 0) {
        char a[96], b[96];
        tp_format_shares(mine.prefill_rows_shares, a, sizeof(a));
        tp_format_shares(theirs.prefill_rows_shares, b, sizeof(b));
        tp_set_err(err, errlen,
                   "tp hello: prefill rows shares differ (this side %s, peer %s): "
                   "every rank must be given the same DS4_TP_PREFILL_ROWS_SHARES", a, b);
        return 0;
    }
    const uint64_t differ = theirs.split_flags ^ mine.split_flags;
    if (mine.version == DS4_TP_HY4_PROTOCOL_VERSION && (differ & DS4_TP_HY4_KV_F32)) {
        tp_set_err(err, errlen, "tp hello: HY4-Flash KV precision differs (DS4_HY4_KV_F32)");
        return 0;
    }
    if (differ) {
        const uint32_t bit = (uint32_t)__builtin_ctzll(differ);
        tp_set_err(err, errlen,
                   "tp hello: %s is %s on this side and %s on the peer: every rank "
                   "must split the same work",
                   tp_split_switch_name(mine.model_id, bit),
                   (mine.split_flags >> bit) & 1u ? "set" : "unset",
                   (theirs.split_flags >> bit) & 1u ? "set" : "unset");
        return 0;
    }
    const uint32_t mask_count = tp_gate_mask_count(mine.gate_slot_mask);
    const uint32_t n_slots = mine.n_layer * DS4_TP_GATES_PER_LAYER;
    if ((mask_count != 0 && mask_count != mine.gates_per_token) ||
        !tp_gate_mask_fits(mine.gate_slot_mask, n_slots)) {
        tp_set_err(err, errlen,
                   "tp hello: invalid gate schedule mask (%u bits, %u gates, %u slots)",
                   mask_count, mine.gates_per_token, n_slots);
        return 0;
    }
    if (tp->opt.role == DS4_TP_WORKER) {
        if (mine.debug_hash && mine.debug_hash != theirs.debug_hash) {
            tp_set_err(err, errlen,
                       "tp hello: --debug-hash %u differs from the leader's %u",
                       mine.debug_hash, theirs.debug_hash);
            return 0;
        }
        tp->debug_hash = theirs.debug_hash;
    } else {
        tp->debug_hash = mine.debug_hash;
    }
    tp->peer_ctx = theirs.ctx_size;
    tp->peer_rdma_addr = theirs.rdma_addr;
    tp->n_peer_ports = theirs.n_ports < 8u ? theirs.n_ports : 8u;
    memcpy(tp->peer_ports, theirs.ports, sizeof(tp->peer_ports));
    tp->cable_cap = mine.cable_cap && theirs.cable_cap ?
        (mine.cable_cap < theirs.cable_cap ? mine.cable_cap : theirs.cable_cap) :
        (mine.cable_cap ? mine.cable_cap : theirs.cable_cap);
    tp->bulk_msg = tp_msg_agreed(mine.bulk_msg, theirs.bulk_msg);
    tp->gate_msg = tp_msg_agreed(mine.gate_msg, theirs.gate_msg);
    if (tp->bulk_msg != DS4_TP_RDMA_MAX_MSG)
        TP_SAY(tp->opt.said_as, "prefill bulk rides in %u KiB messages (DS4_TP_RDMA_BULK_MSG)\n",
               tp->bulk_msg / 1024u);
    tp->world = mine.world ? mine.world : theirs.world;
    if (!tp->world) tp->world = 2u;
    if (tp->world < 2u || tp->world > 8u) {
        tp_set_err(err, errlen,
                   "tp hello: adopted world %u outside 2..8", tp->world);
        return 0;
    }
    if (tp->rank != 0) tp->rank = theirs.rank ? (int)theirs.rank : tp->rank;
    if (tp->opt.role == DS4_TP_WORKER && tp->opt.rank &&
        (uint32_t)tp->rank != tp->opt.rank) {
        tp_set_err(err, errlen,
                   "tp hello: this worker is rank %u by its plan and the leader "
                   "seated it at rank %d (a leader that seats by arrival order?)",
                   tp->opt.rank, tp->rank);
        return 0;
    }
    tp->n_layer = id->n_layer;
    tp->n_embd = id->n_embd;
    tp->vec_bytes = (uint64_t)id->n_embd * sizeof(float);
    tp->compact_dim = ds4_hy4_tp_exact_dim(id->model_id);
    tp->select_is_allreduce = (id->model_id == 10u);
    tp->ffn_bytes = tp->compact_dim ? ds4_moe_exact_compact_row_bytes(tp->compact_dim)
                  : id->model_id == 10u
                      ? ds4_m5_tp_ffn_row_bytes(id->model_id, id->n_embd, tp->world)
                      : ds4_ergo_tp_ffn_row_bytes(id->model_id, id->n_embd, tp->world);
    tp->n_slots = n_slots;
    tp->gate_slot_start = id->gate_slot_start;
    tp->gate_slot_step = id->gate_slot_step;
    tp->gates_per_token = id->gates_per_token;
    memcpy(tp->gate_slot_mask, id->gate_slot_mask,
           sizeof(tp->gate_slot_mask));
    tp_slab_layout(tp);
    int want_rdma = tp->opt.transport != DS4_TP_TRANSPORT_TCP;
    const bool same_machine = tp_peer_addr_is_local(tp->control_fd);
    tp->rdma_active = want_rdma && rdma_ok && theirs.rdma_ok && !same_machine;
    if (tp->opt.transport == DS4_TP_TRANSPORT_RDMA && !tp->rdma_active && !same_machine) {
        tp_set_err(err, errlen, "tp: --transport rdma but %s side has no active device",
                   rdma_ok ? "the peer" : "this");
        return 0;
    }
    if (same_machine && want_rdma && rdma_ok && theirs.rdma_ok)
        TP_SAY(tp->opt.said_as, "link to rank %d: tcp (both ranks on this machine; RDMA between "
               "two processes on one Mac is unproven)\n",
               tp->opt.role == DS4_TP_WORKER ? 0 : tp->rank == 0 ? 1 : tp->rank);
    tp_say_arithmetic(tp, mine.kernel_class, theirs.kernel_class, schedule.kv_bits != 0u);
    return 1;
}

static int tp_seat_by_declared_rank(ds4_tp *tp, uint32_t version, char *err, size_t errlen) {
    const uint32_t links = 1u + tp->n_peers;
    if (links > 8u) return 1;
    int fds[8], seat[8];
    uint32_t declared[8];
    for (uint32_t i = 0; i < links; i++) {
        fds[i] = i == 0 ? tp->control_fd : tp->peers[i - 1u]->control_fd;
        seat[i] = -1;
        ds4_tp_hello_fixed h;
        const size_t through_rank = offsetof(ds4_tp_hello_fixed, debug_hash);
        const ssize_t n = recv(fds[i], &h, through_rank, MSG_PEEK | MSG_WAITALL);
        declared[i] = n == (ssize_t)through_rank && h.magic == DS4_TP_MAGIC &&
                      h.version == version ? h.rank : 0u;
    }
    for (uint32_t i = 0; i < links; i++) {
        if (!declared[i]) continue;
        if (declared[i] > links) {
            tp_set_err(err, errlen, "tp: a worker declared rank %u in a world of %u",
                       declared[i], links + 1u);
            return 0;
        }
        if (seat[declared[i] - 1u] >= 0) {
            tp_set_err(err, errlen, "tp: two workers declared rank %u", declared[i]);
            return 0;
        }
        seat[declared[i] - 1u] = fds[i];
    }
    uint32_t next = 0;
    for (uint32_t i = 0; i < links; i++) {
        if (declared[i]) continue;
        while (next < links && seat[next] >= 0) next++;
        seat[next] = fds[i];
    }
    tp->control_fd = seat[0];
    for (uint32_t k = 0; k < tp->n_peers; k++) tp->peers[k]->control_fd = seat[k + 1u];
    return 1;
}

typedef struct {
    uint32_t rank;
    uint32_t port;
    uint32_t family;
    uint32_t pad;
    uint8_t addr[16];
    uint32_t n_addrs;
    uint8_t addrs[8][16];
} ds4_tp_mesh_addr;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t rank;
    uint32_t world;
    uint64_t gguf_bytes;
    uint32_t model_id;
    uint32_t n_layer;
    uint32_t channel;
    uint32_t rdma_ok;
    uint32_t rdma_addr;
    uint32_t cable_cap;
    uint32_t bulk_msg;
    uint32_t gate_msg;
    uint32_t side_port;
    uint32_t n_ports;
    uint32_t ports[8];
    uint32_t token_set;
    uint8_t  nonce[DS4_LINK_NONCE];
} ds4_tp_mesh_hello;

int ds4_tp_big_gate_exchange_sizes(ds4_tp *tp, uint32_t layer, uint64_t seq,
                                   const void *out, uint64_t bytes,
                                   void *in, uint64_t in_bytes);
#ifdef DS4_TP_HAVE_VERBS
static int __attribute__((unused)) tp_batch_block_begin_rdma(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                                             uint32_t n_slots, uint32_t rows_form);
#endif

static bool tp_mesh_wanted(const ds4_tp *tp) {
    return tp->world > 2u && tp->world <= 8u;
}

static bool tp_sockaddr_is_loopback(const struct sockaddr_storage *ss);

int ds4_tp_shares_machine(const ds4_tp *tp) {
    if (!tp) return 0;
    if (tp->mesh) return tp->shares_machine ? 1 : 0;
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    memset(&ss, 0, sizeof(ss));
    if (tp->control_fd < 0 || getpeername(tp->control_fd, (struct sockaddr *)&ss, &len) != 0) return 0;
    return tp_sockaddr_is_loopback(&ss) ? 1 : 0;
}

int ds4_tp_mesh(const ds4_tp *tp) {
    return tp && tp->mesh;
}

static bool tp_sockaddr_is_loopback(const struct sockaddr_storage *ss) {
    if (ss->ss_family == AF_INET)
        return (ntohl(((const struct sockaddr_in *)ss)->sin_addr.s_addr) >> 24) == 127u;
    if (ss->ss_family == AF_INET6)
        return IN6_IS_ADDR_LOOPBACK(&((const struct sockaddr_in6 *)ss)->sin6_addr);
    return false;
}

static bool tp_mesh_addr_is_loopback(const ds4_tp_mesh_addr *a) {
    if (a->family == AF_INET) return a->addr[0] == 127u;
    if (a->family == AF_INET6) {
        static const uint8_t lo[16] = { 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1 };
        return memcmp(a->addr, lo, 16) == 0;
    }
    return false;
}

static void tp_mesh_roster_for(int fd, const ds4_tp_mesh_addr *roster, ds4_tp_mesh_addr *out, uint32_t W) {
    memcpy(out, roster, (size_t)W * sizeof(*roster));
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    memset(&ss, 0, sizeof(ss));
    if (getsockname(fd, (struct sockaddr *)&ss, &len) != 0 || tp_sockaddr_is_loopback(&ss)) return;
    for (uint32_t r = 1; r < W; r++) {
        if (!tp_mesh_addr_is_loopback(&out[r]) || out[r].family != (uint32_t)ss.ss_family) continue;
        memset(out[r].addr, 0, sizeof(out[r].addr));
        if (ss.ss_family == AF_INET) memcpy(out[r].addr, &((const struct sockaddr_in *)&ss)->sin_addr, 4);
        else memcpy(out[r].addr, &((const struct sockaddr_in6 *)&ss)->sin6_addr, 16);
        memcpy(out[r].addrs[0], out[r].addr, sizeof(out[r].addr));
        out[r].n_addrs = 1u;
    }
}

static void tp_mesh_addr_push_v4(ds4_tp_mesh_addr *self, uint32_t ip_net) {
    if (ip_net == 0u || self->n_addrs >= 8u) return;
    for (uint32_t i = 0; i < self->n_addrs; i++) {
        if (memcmp(self->addrs[i], &ip_net, 4) == 0) return;
    }
    memcpy(self->addrs[self->n_addrs], &ip_net, 4);
    if (self->n_addrs == 0u) memcpy(self->addr, &ip_net, 4);
    self->n_addrs++;
}

static int tp_mesh_listen_like(const ds4_tp *tp, int fd, ds4_tp_mesh_addr *self,
                               char *err, size_t errlen) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    memset(&ss, 0, sizeof(ss));
    if (getsockname(fd, (struct sockaddr *)&ss, &len) != 0) {
        tp_set_err(err, errlen, "tp mesh: getsockname: %s", strerror(errno));
        return -1;
    }
    if (ss.ss_family == AF_INET) {
        ((struct sockaddr_in *)&ss)->sin_port = 0;
    } else if (ss.ss_family == AF_INET6) {
        ((struct sockaddr_in6 *)&ss)->sin6_port = 0;
    } else {
        tp_set_err(err, errlen, "tp mesh: control socket is neither IPv4 nor IPv6");
        return -1;
    }
    struct sockaddr_storage bind_ss = ss;
    if (ss.ss_family == AF_INET) {
        ((struct sockaddr_in *)&bind_ss)->sin_addr.s_addr = htonl(INADDR_ANY);
    } else {
        ((struct sockaddr_in6 *)&bind_ss)->sin6_addr = in6addr_any;
    }
    int lfd = socket(ss.ss_family, SOCK_STREAM, 0);
    if (lfd < 0) {
        tp_set_err(err, errlen, "tp mesh: socket: %s", strerror(errno));
        return -1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(lfd, (struct sockaddr *)&bind_ss, len) != 0 || listen(lfd, 16) != 0) {
        tp_set_err(err, errlen, "tp mesh: listen: %s", strerror(errno));
        close(lfd);
        return -1;
    }
    struct sockaddr_storage got;
    len = sizeof(got);
    if (getsockname(lfd, (struct sockaddr *)&got, &len) != 0) {
        tp_set_err(err, errlen, "tp mesh: getsockname: %s", strerror(errno));
        close(lfd);
        return -1;
    }
    memset(self, 0, sizeof(*self));
    self->family = (uint32_t)ss.ss_family;
    if (ss.ss_family == AF_INET) {
        self->port = ntohs(((const struct sockaddr_in *)&got)->sin_port);
        const uint32_t ctrl_ip = ((const struct sockaddr_in *)&ss)->sin_addr.s_addr;
        if (tp_sockaddr_is_loopback(&ss)) {
            tp_mesh_addr_push_v4(self, ctrl_ip);
        } else {
            if (tp) {
                for (int i = 0; i < tp->n_rdma_ports; i++)
                    tp_mesh_addr_push_v4(self, tp->rdma_ports[i].addr);
            }
            struct ifaddrs *ifs = NULL;
            if (getifaddrs(&ifs) == 0) {
                for (int pass = 0; pass < 2; pass++) {
                    for (const struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
                        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
                        if ((ifa->ifa_flags & IFF_UP) == 0 || (ifa->ifa_flags & IFF_LOOPBACK) != 0) continue;
                        const uint32_t ip = ((const struct sockaddr_in *)ifa->ifa_addr)->sin_addr.s_addr;
                        const bool link_local = (ntohl(ip) & 0xffff0000u) == 0xa9fe0000u;
                        if (pass == 0 && link_local) tp_mesh_addr_push_v4(self, ip);
                        else if (pass == 1 && !link_local) tp_mesh_addr_push_v4(self, ip);
                    }
                    if (pass == 0) tp_mesh_addr_push_v4(self, ctrl_ip);
                }
                freeifaddrs(ifs);
            }
            tp_mesh_addr_push_v4(self, ctrl_ip);
        }
    } else {
        self->port = ntohs(((const struct sockaddr_in6 *)&got)->sin6_port);
        memcpy(self->addr, &((const struct sockaddr_in6 *)&ss)->sin6_addr, 16);
        memcpy(self->addrs[0], self->addr, 16);
        self->n_addrs = 1u;
    }
    return lfd;
}

static ds4_tp_mesh_hello tp_mesh_hello_make(const ds4_tp *tp, const ds4_tp_identity *id,
                                            uint32_t channel, int rdma_ok, uint32_t rdma_addr,
                                            uint32_t side_port) {
    ds4_tp_mesh_hello h = {
        DS4_TP_MAGIC, tp_protocol_version(id->model_id), (uint32_t)tp->rank, tp->world,
        id->gguf_bytes, id->model_id, id->n_layer,
        channel, (uint32_t)rdma_ok, rdma_addr, tp_cable_cap(), tp_bulk_msg_wanted(),
        tp_gate_msg_wanted(), side_port,
        (uint32_t)(tp->n_rdma_ports < 8 ? tp->n_rdma_ports : 8), { 0 }, 0u, { 0 },
    };
    for (uint32_t i = 0; i < h.n_ports; i++) h.ports[i] = tp->rdma_ports[i].addr;
    uint8_t tok[32];
    h.token_set = ds4_link_token(tok) == 1 ? 1u : 0u;
    memset(tok, 0, sizeof(tok));
    ds4_link_nonce(h.nonce);
    return h;
}

static void tp_socket_set_io_timeout(int fd, uint64_t ms);

static int tp_mesh_hello_read_ex(int fd, const ds4_tp *tp, const ds4_tp_identity *id,
                                 ds4_tp_mesh_hello *theirs, uint32_t *peer_rank,
                                 bool *abandoned_probe, char *err, size_t errlen) {
    if (abandoned_probe) *abandoned_probe = false;
    char *p = (char *)theirs;
    ssize_t first = 0;
    for (;;) {
        first = read(fd, p, sizeof(*theirs));
        if (first < 0 && errno == EINTR) continue;
        break;
    }
    if (abandoned_probe && (first == 0 || (first < 0 && errno == ECONNRESET))) {
        *abandoned_probe = true;
        return 0;
    }
    if (first <= 0 || ((size_t)first < sizeof(*theirs) &&
                       !tp_read_full(fd, p + first, sizeof(*theirs) - (size_t)first))) {
        tp_set_err(err, errlen, "tp mesh: handshake on a worker link failed: %s", strerror(errno));
        return 0;
    }
    if (theirs->magic != DS4_TP_MAGIC || theirs->version != tp_protocol_version(id->model_id) ||
        theirs->world != tp->world || theirs->gguf_bytes != id->gguf_bytes ||
        theirs->model_id != id->model_id || theirs->n_layer != id->n_layer ||
        theirs->rank == 0 || theirs->rank >= tp->world || theirs->rank == (uint32_t)tp->rank ||
        theirs->channel > 1u) {
        tp_set_err(err, errlen, "tp mesh: rank %u is not this world's model or build "
                   "(protocol %u, world %u, %llu bytes)", theirs->rank, theirs->version,
                   theirs->world, (unsigned long long)theirs->gguf_bytes);
        return 0;
    }
    *peer_rank = theirs->rank;
    return 1;
}

static int tp_mesh_hello_read(int fd, const ds4_tp *tp, const ds4_tp_identity *id,
                              ds4_tp_mesh_hello *theirs, uint32_t *peer_rank,
                              char *err, size_t errlen) {
    return tp_mesh_hello_read_ex(fd, tp, id, theirs, peer_rank, NULL, err, errlen);
}

static bool tp_peer_addr_is_local(int fd) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    memset(&ss, 0, sizeof(ss));
    if (getpeername(fd, (struct sockaddr *)&ss, &len) != 0 || ss.ss_family != AF_INET) return false;
    const uint32_t want = ((const struct sockaddr_in *)&ss)->sin_addr.s_addr;
    if (want == htonl(INADDR_LOOPBACK)) return true;
    struct ifaddrs *ifa = NULL;
    if (getifaddrs(&ifa) != 0) return false;
    bool local = false;
    for (const struct ifaddrs *a = ifa; a && !local; a = a->ifa_next) {
        if (!a->ifa_addr || a->ifa_addr->sa_family != AF_INET) continue;
        local = ((const struct sockaddr_in *)a->ifa_addr)->sin_addr.s_addr == want;
    }
    freeifaddrs(ifa);
    return local;
}

static uint32_t tp_mesh_region(const ds4_tp *tp, uint32_t p);

static ds4_tp *tp_mesh_link_new(ds4_tp *tp, uint32_t peer, bool dialer) {
    ds4_tp *link = calloc(1, sizeof(*link));
    if (!link) return NULL;
    link->opt = tp->opt;
    link->opt.role = dialer ? DS4_TP_WORKER : DS4_TP_LEADER;
    link->rank = (int)peer;
    link->self_rank = tp->rank;
    link->peer_rank = (int)peer;
    link->link_index = peer < (uint32_t)tp->rank ? peer : peer - 1u;
    link->peer_region = tp_mesh_region(tp, peer);
    link->root = tp;
    link->world = tp->world;
    link->mesh = true;
    link->control_fd = -1;
    link->data_fd = -1;
    link->side_lfd = -1;
    link->reconnect_lfd = -1;
    for (uint32_t r = 0; r < 8u; r++) {
        link->mesh_fd[r] = -1;
        link->pending_reconnect_ctrl[r] = -1;
        link->pending_reconnect_data[r] = -1;
    }
    link->timeout_sec = tp->timeout_sec;
    link->gate_timeout_ms = tp->gate_timeout_ms;
    link->debug_hash = tp->debug_hash;
    link->peer_ctx = tp->peer_ctx;
    link->n_layer = tp->n_layer;
    link->n_embd = tp->n_embd;
    link->vec_bytes = tp->vec_bytes;
    link->compact_dim = tp->compact_dim;
    link->ffn_bytes = tp->ffn_bytes;
    link->n_slots = tp->n_slots;
    link->gate_slot_start = tp->gate_slot_start;
    link->gate_slot_step = tp->gate_slot_step;
    link->gates_per_token = tp->gates_per_token;
    memcpy(link->gate_slot_mask, tp->gate_slot_mask, sizeof(link->gate_slot_mask));
#ifdef DS4_TP_HAVE_VERBS
    link->rdma.api = tp->rdma.api;
#endif
    link->n_rdma_ports = tp->n_rdma_ports;
    memcpy(link->rdma_ports, tp->rdma_ports, sizeof(link->rdma_ports));
    memcpy(link->rdma_ifaces, tp->rdma_ifaces, sizeof(link->rdma_ifaces));
    tp_slab_layout(link);
    return link;
}

static int tp_mesh_link_finish(ds4_tp *tp, ds4_tp *link, int rdma_ok, char *err, size_t errlen) {
    tp_socket_tune(link->control_fd);
    tp_socket_tune(link->data_fd);
    if (!tp_socket_set_gate_timeout(link->data_fd, link->gate_timeout_ms)) {
        tp_set_err(err, errlen, "tp mesh socket timeout: %s", strerror(errno));
        return 0;
    }
    const bool same_machine = tp_peer_addr_is_local(link->control_fd);
    const int want_rdma = tp->opt.transport != DS4_TP_TRANSPORT_TCP;
    link->rdma_active = want_rdma && rdma_ok && link->peer_rdma_ok && !same_machine;
    if (tp->opt.transport == DS4_TP_TRANSPORT_RDMA && !link->rdma_active && !same_machine) {
        tp_set_err(err, errlen, "tp mesh: --transport rdma but %s side of the link from rank %d "
                   "to rank %d has no active device", rdma_ok ? "the peer" : "this",
                   link->self_rank, link->peer_rank);
        return 0;
    }
#ifdef DS4_TP_HAVE_VERBS
#ifndef __linux__
    if (link->rdma_active && !tp_rdma_cables_agree(link, err, errlen)) return 0;
#endif
    if (link->rdma_active && !tp_rdma_open(link, err, errlen)) return 0;
#endif
    if (!link->rdma_active)
        fprintf(stderr, "ds4-tp: mesh link rank %d -> rank %d: tcp (%s)\n",
                link->self_rank, link->peer_rank,
                same_machine ? "both ranks on this machine; RDMA between two processes on one "
                               "Mac is unproven" :
                !want_rdma ? "transport tcp" :
                !rdma_ok ? "no usable RDMA port here" : "no usable RDMA port on the peer");
    tp->mesh_fd[link->peer_rank] = link->data_fd;
    return 1;
}

static int tp_dial_unbound(const char *host, int port, double timeout_sec, char *err, size_t errlen) {
    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_len = sizeof(to);
    to.sin_family = AF_INET;
    to.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &to.sin_addr) != 1) {
        tp_set_err(err, errlen, "tp mesh: %s is not an IPv4 address", host);
        return -1;
    }
    const double deadline = tp_now_sec() + timeout_sec;
    int last = 0;
    do {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { last = errno; break; }
        if (tp_connect_within(fd, (const struct sockaddr *)&to, sizeof(to), DS4_TP_DIAL_ADDRESS_MS)) {
            fprintf(stderr, "ds4-tp: mesh link to %s:%d on this machine\n", host, port);
            return fd;
        }
        last = errno;
        close(fd);
        usleep(100 * 1000);
    } while (tp_now_sec() < deadline);
    tp_set_err(err, errlen, "tp mesh: cannot reach %s:%d on this machine: %s", host, port, strerror(last));
    return -1;
}

static bool tp_addr_is_own_v4(const ds4_tp_mesh_addr *to) {
    if (to->family != AF_INET) return false;
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return false;
    bool own = false;
    for (struct ifaddrs *ifa = ifs; ifa && !own; ifa = ifa->ifa_next)
        own = ifa->ifa_addr && ifa->ifa_addr->sa_family == AF_INET &&
              memcmp(&((const struct sockaddr_in *)ifa->ifa_addr)->sin_addr, to->addr, 4) == 0;
    freeifaddrs(ifs);
    return own;
}

static int tp_mesh_dial_bound_v4(const ds4_tp *tp, uint32_t ip, unsigned if_idx, int port,
                                 int timeout_ms) {
    if (ip == 0 || port <= 0) return -1;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
#ifdef IP_BOUND_IF
    if (if_idx != 0 && setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &if_idx, sizeof(if_idx)) != 0) {
        close(fd);
        return -1;
    }
#else
    (void)if_idx;
#endif
    struct sockaddr_in dst;
    memset(&dst, 0, sizeof(dst));
    dst.sin_len = sizeof(dst);
    dst.sin_family = AF_INET;
    dst.sin_port = htons((uint16_t)port);
    dst.sin_addr.s_addr = ip;
    if (!tp_connect_within(fd, (const struct sockaddr *)&dst, sizeof(dst), timeout_ms)) {
        close(fd);
        return -1;
    }
    char host[INET_ADDRSTRLEN] = "";
    inet_ntop(AF_INET, &ip, host, sizeof(host));
    tp_dial_log(tp ? tp->opt.said_as : NULL, host, if_idx, AF_INET);
    return fd;
}

static int tp_mesh_race_link_local_v4(const ds4_tp *tp, const ds4_tp_mesh_addr *to, int timeout_ms,
                                      uint32_t *out_ip, unsigned *out_if) {
    if (to->family != AF_INET) return -1;
    const uint32_t n_cand = to->n_addrs ? (to->n_addrs < 8u ? to->n_addrs : 8u) : 1u;
    uint32_t ll_ips[8];
    uint32_t n_ll = 0;
    for (uint32_t i = 0; i < n_cand; i++) {
        const uint8_t *raw = to->n_addrs ? to->addrs[i] : to->addr;
        uint32_t ip = 0;
        memcpy(&ip, raw, 4);
        if ((ntohl(ip) & 0xffff0000u) == 0xa9fe0000u) ll_ips[n_ll++] = ip;
    }
    if (n_ll == 0) return -1;
    unsigned idx[16];
    int n_if = ds4_net_subnet_interfaces(ll_ips[0], idx, 16);
    if (n_if <= 0) return -1;
    if (tp && tp->rdma_ifaces[0]) {
        unsigned ordered[16];
        int m = 0;
        for (int p = 0; p < 2; p++) {
            for (int k = 0; k < n_if; k++) {
                char name[IF_NAMESIZE] = "";
                const bool listed = if_indextoname(idx[k], name) &&
                                    tp_name_listed(tp->rdma_ifaces, name);
                if (listed == (p == 0)) ordered[m++] = idx[k];
            }
        }
        memcpy(idx, ordered, (size_t)m * sizeof(idx[0]));
    }
    struct pollfd pfds[64];
    int orig_flags[64];
    unsigned sock_if[64];
    uint32_t sock_ip[64];
    size_t nfds = 0;
    for (uint32_t i = 0; i < n_ll && nfds < 64u; i++) {
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_len = sizeof(dst);
        dst.sin_family = AF_INET;
        dst.sin_port = htons((uint16_t)to->port);
        dst.sin_addr.s_addr = ll_ips[i];
        for (int k = 0; k < n_if && nfds < 64u; k++) {
            const int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) continue;
#ifdef IP_BOUND_IF
            if (setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &idx[k], sizeof(idx[k])) != 0) {
                close(fd);
                continue;
            }
#endif
            const int fl = fcntl(fd, F_GETFL, 0);
            if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) {
                close(fd);
                continue;
            }
            if (connect(fd, (const struct sockaddr *)&dst, sizeof(dst)) == 0) {
                (void)fcntl(fd, F_SETFL, fl);
                for (size_t z = 0; z < nfds; z++) if (pfds[z].fd >= 0) close(pfds[z].fd);
                if (out_ip) *out_ip = ll_ips[i];
                if (out_if) *out_if = idx[k];
                char host[INET_ADDRSTRLEN] = "";
                inet_ntop(AF_INET, &ll_ips[i], host, sizeof(host));
                tp_dial_log(tp ? tp->opt.said_as : NULL, host, idx[k], AF_INET);
                return fd;
            }
            if (errno != EINPROGRESS) {
                close(fd);
                continue;
            }
            pfds[nfds] = (struct pollfd){ .fd = fd, .events = POLLOUT };
            orig_flags[nfds] = fl;
            sock_if[nfds] = idx[k];
            sock_ip[nfds] = ll_ips[i];
            nfds++;
        }
    }
    const double deadline = tp_now_sec() + (double)timeout_ms / 1000.0;
    int winner = -1;
    size_t win_idx = 0;
    while (nfds > 0 && winner < 0) {
        size_t open_count = 0;
        for (size_t z = 0; z < nfds; z++) if (pfds[z].fd >= 0) open_count++;
        if (open_count == 0) break;
        const double rem = deadline - tp_now_sec();
        if (rem <= 0.0) break;
        const int wait_ms = rem * 1000.0 < 1.0 ? 1 : (int)(rem * 1000.0);
        const int rc = poll(pfds, (nfds_t)nfds, wait_ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) break;
        for (size_t z = 0; z < nfds; z++) {
            if (pfds[z].fd < 0 || !pfds[z].revents) continue;
            int soerr = 0;
            socklen_t slen = sizeof(soerr);
            if ((pfds[z].revents & POLLOUT) &&
                getsockopt(pfds[z].fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) == 0 && soerr == 0) {
                winner = pfds[z].fd;
                win_idx = z;
                pfds[z].fd = -1;
                break;
            }
            close(pfds[z].fd);
            pfds[z].fd = -1;
        }
    }
    for (size_t z = 0; z < nfds; z++) if (pfds[z].fd >= 0) close(pfds[z].fd);
    if (winner >= 0) {
        (void)fcntl(winner, F_SETFL, orig_flags[win_idx]);
        if (out_ip) *out_ip = sock_ip[win_idx];
        if (out_if) *out_if = sock_if[win_idx];
        char host[INET_ADDRSTRLEN] = "";
        inet_ntop(AF_INET, &sock_ip[win_idx], host, sizeof(host));
        tp_dial_log(tp ? tp->opt.said_as : NULL, host, sock_if[win_idx], AF_INET);
    }
    return winner;
}

static int tp_mesh_dial_candidate(ds4_tp *tp, uint32_t j, const ds4_tp_mesh_addr *to,
                                  uint32_t *out_ip, unsigned *out_if,
                                  char *err, size_t errlen) {
    if (to->family == AF_INET) {
        const int fast_fd = tp_mesh_race_link_local_v4(tp, to, 600, out_ip, out_if);
        if (fast_fd >= 0) return fast_fd;
        char lan_hosts[320] = "", all_hosts[320] = "";
        const uint32_t n_cand = to->n_addrs ? (to->n_addrs < 8u ? to->n_addrs : 8u) : 1u;
        for (uint32_t i = 0; i < n_cand; i++) {
            const uint8_t *raw = to->n_addrs ? to->addrs[i] : to->addr;
            char one[INET_ADDRSTRLEN] = "";
            if (!inet_ntop(AF_INET, raw, one, sizeof(one))) continue;
            uint32_t ip = 0;
            memcpy(&ip, raw, 4);
            const size_t aoff = strlen(all_hosts);
            if (aoff + strlen(one) + 2u < sizeof(all_hosts))
                snprintf(all_hosts + aoff, sizeof(all_hosts) - aoff, "%s%s", aoff ? "," : "", one);
            if ((ntohl(ip) & 0xffff0000u) != 0xa9fe0000u) {
                const size_t loff = strlen(lan_hosts);
                if (loff + strlen(one) + 2u < sizeof(lan_hosts))
                    snprintf(lan_hosts + loff, sizeof(lan_hosts) - loff, "%s%s", loff ? "," : "", one);
            }
        }
        const char *pick = lan_hosts[0] ? lan_hosts : all_hosts;
        if (!pick[0]) {
            tp_set_err(err, errlen, "tp mesh: worker %u's address is not an address", j);
            return -1;
        }
        return tp_dial(pick, (int)to->port, (double)tp->timeout_sec,
                       tp->rdma_ifaces, tp->opt.said_as, err, errlen);
    }
    char host[INET6_ADDRSTRLEN] = "";
    if (!inet_ntop((int)to->family, to->addr, host, sizeof(host))) {
        tp_set_err(err, errlen, "tp mesh: worker %u's address is not an address", j);
        return -1;
    }
    return tp_dial(host, (int)to->port, (double)tp->timeout_sec,
                   tp->rdma_ifaces, tp->opt.said_as, err, errlen);
}

static int tp_mesh_dial_link(ds4_tp *tp, const ds4_tp_identity *id, uint32_t j,
                             const ds4_tp_mesh_addr *to, int rdma_ok, char *err, size_t errlen) {
    const bool own = tp_addr_is_own_v4(to);
    if (own) rdma_ok = 0;
    ds4_tp *link = tp_mesh_link_new(tp, j, true);
    if (!link) {
        tp_set_err(err, errlen, "tp mesh: link allocation failed");
        return 0;
    }
    tp->mesh_link[j] = link;
    uint32_t win_ip = 0u;
    unsigned win_if = 0u;
    for (uint32_t channel = 0; channel < 2u; channel++) {
        int fd = -1;
        if (own) {
            fd = tp_dial_unbound("127.0.0.1", (int)to->port, (double)tp->timeout_sec, err, errlen);
        } else {
            if (channel == 1u && win_ip != 0u)
                fd = tp_mesh_dial_bound_v4(tp, win_ip, win_if, (int)to->port, 600);
            if (fd < 0)
                fd = tp_mesh_dial_candidate(tp, j, to, &win_ip, &win_if, err, errlen);
        }
        if (fd < 0) return 0;
        if (channel == 0) {
            link->control_fd = fd;
            if (link->side_lfd < 0) link->side_lfd = tp_side_listen(link->control_fd);
        } else {
            link->data_fd = fd;
        }
#if defined(DS4_TP_HAVE_VERBS) && !defined(__linux__)
        if (channel == 0 && rdma_ok) link->rdma_addr = tp_rdma_worker_port_addr(link);
#endif
        const uint32_t my_side_port = (channel == 0 && link->side_lfd >= 0)
            ? tp_bound_port(link->side_lfd) : 0u;
        ds4_tp_mesh_hello mine = tp_mesh_hello_make(tp, id, channel, rdma_ok, link->rdma_addr, my_side_port), theirs;
        uint32_t peer = 0;
        if (!tp_write_full(fd, &mine, sizeof(mine))) {
            tp_set_err(err, errlen, "tp mesh: hello to worker %u failed: %s", j, strerror(errno));
            return 0;
        }
        if (!tp_mesh_hello_read(fd, tp, id, &theirs, &peer, err, errlen)) return 0;
        if (peer != j || theirs.channel != channel) {
            tp_set_err(err, errlen, "tp mesh: dialed worker %u, rank %u answered", j, peer);
            return 0;
        }
        if (!ds4_link_prove(fd, "ds4 tp mesh v53", "tp mesh", mine.token_set, theirs.token_set,
                            (uint32_t)tp->rank, peer, mine.nonce, theirs.nonce, err, errlen))
            return 0;
        if (channel == 0) {
            link->side_port = theirs.side_port;
            link->peer_rdma_addr = theirs.rdma_addr;
            link->peer_rdma_ok = theirs.rdma_ok != 0;
            link->n_peer_ports = theirs.n_ports < 8u ? theirs.n_ports : 8u;
            memcpy(link->peer_ports, theirs.ports, sizeof(link->peer_ports));
            link->cable_cap = mine.cable_cap && theirs.cable_cap ?
                (mine.cable_cap < theirs.cable_cap ? mine.cable_cap : theirs.cable_cap) :
                (mine.cable_cap ? mine.cable_cap : theirs.cable_cap);
            link->bulk_msg = tp_msg_agreed(mine.bulk_msg, theirs.bulk_msg);
            link->gate_msg = tp_msg_agreed(mine.gate_msg, theirs.gate_msg);
        }
    }
    return tp_mesh_link_finish(tp, link, rdma_ok, err, errlen);
}

static int tp_mesh_connect(ds4_tp *tp, const ds4_tp_identity *id, int rdma_ok, char *err, size_t errlen) {
    const uint32_t W = tp->world, me = (uint32_t)tp->rank;
    for (uint32_t r = 0; r < 8u; r++) {
        tp->mesh_fd[r] = -1;
        tp->mesh_owned[r] = false;
    }
    static const char *const kinds[] = { "mesh", "heads", "cube", "ring" };
    tp->sched_kind = getenv("DS4_TP_SCHEDULE_HEADS") ? DS4_TP_SCHED_HEADS :
                     getenv("DS4_TP_SCHEDULE_CUBE") ? DS4_TP_SCHED_CUBE :
                     getenv("DS4_TP_SCHEDULE_RING") ? DS4_TP_SCHED_RING : DS4_TP_SCHED_MESH;
    {
        ds4_tp_sched all[8];
        char why[256] = "";
        for (uint32_t r = 0; r < W; r++) {
            if (!ds4_tp_sched_build((ds4_tp_sched_kind)tp->sched_kind, W, r, &all[r])) {
                tp_set_err(err, errlen, "tp mesh: the %s schedule does not serve a world of %u",
                           kinds[tp->sched_kind], W);
                return 0;
            }
        }
        if (!ds4_tp_sched_check_tables(all, W, why, sizeof(why))) {
            tp_set_err(err, errlen, "tp mesh: the %s schedule at world %u does not prove out: %s",
                       kinds[tp->sched_kind], W, why);
            return 0;
        }
        tp->sched = all[me];
    }
    ds4_tp_mesh_addr roster[8];
    memset(roster, 0, sizeof(roster));
    if (me == 0) {
        for (uint32_t r = 1; r < W; r++) {
            ds4_tp *link = tp_leader_link(tp, r - 1u);
            uint32_t type = 0, bytes = 0;
            if (!tp_read_frame_header(link->control_fd, &type, &bytes) ||
                type != DS4_TP_FRAME_MESH_ADDR || bytes != sizeof(roster[r]) ||
                !tp_read_full(link->control_fd, &roster[r], sizeof(roster[r])) ||
                roster[r].rank != r) {
                tp_set_err(err, errlen, "tp mesh: worker %u sent no listen address", r);
                return 0;
            }
            tp->mesh_fd[r] = link->data_fd;
        }
        {
            struct sockaddr_storage peer[8];
            bool local[8] = { false };
            memset(peer, 0, sizeof(peer));
            for (uint32_t r = 1; r < W; r++) {
                socklen_t len = sizeof(peer[r]);
                if (getpeername(tp_leader_link(tp, r - 1u)->control_fd, (struct sockaddr *)&peer[r], &len) == 0)
                    local[r] = tp_sockaddr_is_loopback(&peer[r]);
            }
            for (uint32_t r = 1; r < W; r++) {
                bool shares = local[r];
                for (uint32_t q = 1; q < W && !shares; q++) {
                    if (q == r || local[q] || local[r] || peer[q].ss_family != peer[r].ss_family) continue;
                    if (peer[r].ss_family == AF_INET &&
                        ((struct sockaddr_in *)&peer[q])->sin_addr.s_addr ==
                        ((struct sockaddr_in *)&peer[r])->sin_addr.s_addr) shares = true;
                    if (peer[r].ss_family == AF_INET6 &&
                        memcmp(&((struct sockaddr_in6 *)&peer[q])->sin6_addr,
                               &((struct sockaddr_in6 *)&peer[r])->sin6_addr, 16) == 0) shares = true;
                }
                if (shares) roster[r].pad |= 1u;
                if (local[r]) tp->shares_machine = true;
            }
        }
        for (uint32_t r = 1; r < W; r++) {
            ds4_tp *link = tp_leader_link(tp, r - 1u);
            ds4_tp_mesh_addr theirs[8];
            tp_mesh_roster_for(link->control_fd, roster, theirs, W);
            if (!tp_send_frame(link->control_fd, DS4_TP_FRAME_MESH_ROSTER, theirs,
                               (uint32_t)(W * sizeof(theirs[0])))) {
                tp_set_err(err, errlen, "tp mesh: roster to worker %u failed", r);
                return 0;
            }
        }
        tp->mesh = true;
        for (uint32_t k = 0; k < tp->n_peers; k++) {
            if (tp->peers[k]) tp->peers[k]->mesh = true;
        }
        tp_slab_layout(tp);
        uint32_t rdma = 0, tcp = 0;
        for (uint32_t r = 1; r < W; r++) {
            if (tp_leader_link(tp, r - 1u)->rdma_active) rdma++; else tcp++;
        }
        fprintf(stderr, "ds4-tp: mesh: rank 0 of %u, a link to every other rank "
                        "(%u rdma, %u tcp), %s schedule\n", W, rdma, tcp, kinds[tp->sched_kind]);
        return 1;
    }
    ds4_tp_mesh_addr self;
    const int lfd = tp_mesh_listen_like(tp, tp->control_fd, &self, err, errlen);
    if (lfd < 0) return 0;
    self.rank = me;
    uint32_t type = 0, bytes = 0;
    int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_MESH_ADDR, &self, sizeof(self)) &&
             tp_read_frame_header(tp->control_fd, &type, &bytes) &&
             type == DS4_TP_FRAME_MESH_ROSTER && bytes == W * sizeof(roster[0]) &&
             tp_read_full(tp->control_fd, roster, bytes);
    if (!ok) {
        tp_set_err(err, errlen, "tp mesh: no roster from the leader");
        close(lfd);
        return 0;
    }
    tp->shares_machine = (roster[me].pad & 1u) != 0;
    tp->mesh_fd[0] = tp->data_fd;
    for (uint32_t j = 1; ok && j < me; j++)
        ok = tp_mesh_dial_link(tp, id, j, &roster[j], rdma_ok, err, errlen);
    const uint32_t expected = 2u * (W - 1u - me);
    const double accept_deadline = tp_now_sec() + (double)tp->timeout_sec;
    uint32_t probes_dropped = 0u;
    for (uint32_t got = 0; ok && got < expected; ) {
        const double rem = accept_deadline - tp_now_sec();
        const int wait_ms = rem <= 0.0 ? 0 : (rem * 1000.0 < 1.0 ? 1 : (int)(rem * 1000.0));
        struct pollfd pfd = { .fd = lfd, .events = POLLIN };
        const int ready = wait_ms > 0 ? poll(&pfd, 1, wait_ms) : 0;
        const int fd = ready > 0 ? accept(lfd, NULL, NULL) : -1;
        if (fd < 0) {
            tp_set_err(err, errlen, "tp mesh: a higher worker never dialed rank %u (%u of %u sockets)",
                       me, got, expected);
            ok = 0;
            break;
        }
        tp_socket_set_io_timeout(fd, 5000u);
        ds4_tp_mesh_hello theirs;
        uint32_t peer = 0;
        bool abandoned_probe = false;
        if (!tp_mesh_hello_read_ex(fd, tp, id, &theirs, &peer, &abandoned_probe, err, errlen)) {
            close(fd);
            if (abandoned_probe && probes_dropped < 512u) {
                probes_dropped++;
                continue;
            }
            if (abandoned_probe)
                tp_set_err(err, errlen, "tp mesh: rank %u dropped too many empty connections (%u)",
                           me, probes_dropped);
            ok = 0;
            break;
        }
        if (peer <= me) {
            tp_set_err(err, errlen, "tp mesh: rank %u dialed rank %u out of turn", peer, me);
            close(fd);
            ok = 0;
            break;
        }
        ds4_tp *link = tp->mesh_link[peer];
        if (!link) {
            link = tp_mesh_link_new(tp, peer, false);
            if (!link) {
                tp_set_err(err, errlen, "tp mesh: link allocation failed");
                close(fd);
                ok = 0;
                break;
            }
            tp->mesh_link[peer] = link;
        }
        int *slot = theirs.channel == 0 ? &link->control_fd : &link->data_fd;
        if (*slot >= 0) {
            tp_set_err(err, errlen, "tp mesh: rank %u opened rank %u's %s socket twice", peer, me,
                       theirs.channel == 0 ? "control" : "data");
            close(fd);
            ok = 0;
            break;
        }
        *slot = fd;
        uint32_t my_side_port = 0u;
        if (theirs.channel == 0) {
            if (link->side_lfd < 0) link->side_lfd = tp_side_listen(link->control_fd);
            my_side_port = link->side_lfd >= 0 ? tp_bound_port(link->side_lfd) : 0u;
            link->side_port = theirs.side_port;
        }
        ds4_tp_mesh_hello mine = tp_mesh_hello_make(tp, id, theirs.channel, rdma_ok, 0u, my_side_port);
        if (theirs.channel == 0) {
            link->peer_rdma_addr = theirs.rdma_addr;
            link->peer_rdma_ok = theirs.rdma_ok != 0;
            link->n_peer_ports = theirs.n_ports < 8u ? theirs.n_ports : 8u;
            memcpy(link->peer_ports, theirs.ports, sizeof(link->peer_ports));
            link->cable_cap = mine.cable_cap && theirs.cable_cap ?
                (mine.cable_cap < theirs.cable_cap ? mine.cable_cap : theirs.cable_cap) :
                (mine.cable_cap ? mine.cable_cap : theirs.cable_cap);
            link->bulk_msg = tp_msg_agreed(mine.bulk_msg, theirs.bulk_msg);
            link->gate_msg = tp_msg_agreed(mine.gate_msg, theirs.gate_msg);
        }
        if (!tp_write_full(fd, &mine, sizeof(mine))) {
            tp_set_err(err, errlen, "tp mesh: hello to worker %u failed: %s", peer, strerror(errno));
            ok = 0;
            break;
        }
        if (!ds4_link_prove(fd, "ds4 tp mesh v53", "tp mesh", mine.token_set, theirs.token_set,
                            me, peer, mine.nonce, theirs.nonce, err, errlen)) {
            ok = 0;
            break;
        }
        tp_socket_set_io_timeout(fd, 0u);
        got++;
    }
    close(lfd);
    for (uint32_t n = me + 1u; ok && n < W; n++) {
        ds4_tp *link = tp->mesh_link[n];
        if (!link || link->control_fd < 0 || link->data_fd < 0) {
            tp_set_err(err, errlen, "tp mesh: rank %u opened only one socket to rank %u", n, me);
            ok = 0;
            break;
        }
        ok = tp_mesh_link_finish(tp, link, rdma_ok, err, errlen);
    }
    if (ok) {
        tp->mesh = true;
        tp_slab_layout(tp);
        uint32_t rdma = tp->rdma_active ? 1u : 0u, tcp = tp->rdma_active ? 0u : 1u;
        for (uint32_t r = 1; r < W; r++) {
            if (r == me) continue;
            if (tp->mesh_link[r]->rdma_active) rdma++; else tcp++;
        }
        fprintf(stderr, "ds4-tp: mesh: rank %u of %u, a link to every other rank "
                        "(%u rdma, %u tcp), %s schedule\n", me, W, rdma, tcp, kinds[tp->sched_kind]);
    }
    return ok;
}

static uint32_t tp_mesh_region(const ds4_tp *tp, uint32_t p) {
    return p < (uint32_t)tp->rank ? p : p - 1u;
}

static ds4_tp *tp_mesh_link_to(ds4_tp *tp, uint32_t p) {
    if (tp->rank == 0) return tp_leader_link(tp, p - 1u);
    return p == 0 ? tp : tp->mesh_link[p];
}

static int tp_mesh_xfer(ds4_tp *tp, const ds4_tp_gate_header hs[8], const void *const send[8],
                        void *const recv[8], size_t bytes,
                        ds4_tp_gate_header ph[8], uint32_t *failed_rank) {
    const uint32_t W = tp->world, me = (uint32_t)tp->rank;
    struct iovec tx[8][2], rx[8][2];
    struct msghdr sm[8], rm[8];
    int saved[8];
    for (uint32_t p = 0; p < W; p++) {
        saved[p] = -1;
        sm[p] = (struct msghdr){ 0 };
        rm[p] = (struct msghdr){ 0 };
        if (p == me || (!send[p] && !recv[p])) continue;
        tx[p][0] = (struct iovec){ (void *)&hs[p], sizeof(hs[p]) };
        tx[p][1] = (struct iovec){ (void *)send[p], bytes };
        rx[p][0] = (struct iovec){ &ph[p], sizeof(ph[p]) };
        rx[p][1] = (struct iovec){ recv[p], bytes };
        if (send[p]) sm[p] = (struct msghdr){ .msg_iov = tx[p], .msg_iovlen = 2 };
        if (recv[p]) rm[p] = (struct msghdr){ .msg_iov = rx[p], .msg_iovlen = 2 };
        saved[p] = fcntl(tp->mesh_fd[p], F_GETFL);
        if (saved[p] < 0 || fcntl(tp->mesh_fd[p], F_SETFL, saved[p] | O_NONBLOCK) < 0) {
            *failed_rank = p;
            return 0;
        }
    }
    const double timeout = tp->gate_timeout_ms / 1000.0;
    double deadline = tp_now_sec() + timeout;
    int ok = 1;
    for (;;) {
        int progress = 0, pending = 0;
        for (uint32_t p = 0; ok && p < W; p++) {
            if (p == me) continue;
            const int fd = tp->mesh_fd[p];
            if (sm[p].msg_iovlen) {
                int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
                flags |= MSG_NOSIGNAL;
#endif
                const ssize_t n = sendmsg(fd, &sm[p], flags);
                if (n > 0) { tp_iov_advance(&sm[p], (size_t)n); progress = 1; }
                else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    ok = 0;
                    *failed_rank = p;
                }
            }
            if (ok && rm[p].msg_iovlen) {
                const ssize_t n = recvmsg(fd, &rm[p], MSG_DONTWAIT);
                if (n > 0) { tp_iov_advance(&rm[p], (size_t)n); progress = 1; }
                else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    ok = 0;
                    *failed_rank = p;
                }
            }
            pending += (sm[p].msg_iovlen || rm[p].msg_iovlen);
        }
        if (!ok || !pending) break;
        if (ds4_tp_failed(tp)) {
            for (uint32_t p = 0; p < W; p++)
                if (p != me && (sm[p].msg_iovlen || rm[p].msg_iovlen)) { *failed_rank = p; break; }
            errno = EPIPE;
            ok = 0;
            break;
        }
        if (progress) { deadline = tp_now_sec() + timeout; continue; }
        const double remaining_ms = (deadline - tp_now_sec()) * 1000.0;
        if (remaining_ms <= 0.0) {
            for (uint32_t p = 0; p < W; p++)
                if (p != me && (sm[p].msg_iovlen || rm[p].msg_iovlen)) { *failed_rank = p; break; }
            errno = ETIMEDOUT;
            ok = 0;
            break;
        }
        struct pollfd pfd[8];
        nfds_t n = 0;
        for (uint32_t p = 0; p < W; p++) {
            if (p == me || !(sm[p].msg_iovlen || rm[p].msg_iovlen)) continue;
            pfd[n++] = (struct pollfd){ .fd = tp->mesh_fd[p],
                .events = (short)((sm[p].msg_iovlen ? POLLOUT : 0) | (rm[p].msg_iovlen ? POLLIN : 0)) };
        }
        const int wait_ms = remaining_ms >= INT_MAX ? INT_MAX : (int)remaining_ms + 1;
        if (poll(pfd, n, wait_ms) < 0 && errno != EINTR) { ok = 0; break; }
    }
    const int saved_errno = errno;
    for (uint32_t p = 0; p < W; p++)
        if (p != me && saved[p] >= 0) (void)fcntl(tp->mesh_fd[p], F_SETFL, saved[p]);
    errno = saved_errno;
    return ok;
}

typedef enum { TP_PAYLOAD_F32, TP_PAYLOAD_I64, TP_PAYLOAD_HY4_EXACT, TP_PAYLOAD_BF16 } tp_payload;

static float tp_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t tp_f32_to_bf16_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x0040u);
    const uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7FFFu + lsb) >> 16);
}

static tp_payload tp_gate_payload(const ds4_tp *tp, uint32_t gate) {
    if (tp->compact_dim && gate == DS4_TP_GATE_FFN) return TP_PAYLOAD_HY4_EXACT;
    return (tp->payload_i64 >> gate) & 1u ? TP_PAYLOAD_I64 : TP_PAYLOAD_F32;
}

static void tp_payload_add(const ds4_tp *tp, void *dst, const void *a, const void *b,
                            uint64_t bytes, tp_payload payload) {
    if (payload == TP_PAYLOAD_HY4_EXACT) {
        const uint32_t dim = tp->compact_dim;
        for (uint64_t off = 0; off < bytes; off += tp->ffn_bytes) {
            uint64_t *d = (uint64_t *)((uint8_t *)dst + off);
            const uint64_t *x = (const uint64_t *)((const uint8_t *)a + off);
            const uint64_t *y = (const uint64_t *)((const uint8_t *)b + off);
            uint8_t *dh = (uint8_t *)(d + dim);
            const uint8_t *xh = (const uint8_t *)(x + dim);
            const uint8_t *yh = (const uint8_t *)(y + dim);
            for (uint32_t i = 0; i < dim; i++) {
                const uint64_t low = x[i], sum = low + y[i];
                dh[i] = (uint8_t)(xh[i] + yh[i] + (sum < low));
                d[i] = sum;
            }
        }
    } else if (payload == TP_PAYLOAD_I64) {
        int64_t *d = dst;
        const int64_t *x = a, *y = b;
        for (uint64_t i = 0; i < bytes / sizeof(*d); i++) d[i] = x[i] + y[i];
    } else if (payload == TP_PAYLOAD_BF16) {
        uint16_t *d = dst;
        const uint16_t *x = a, *y = b;
        for (uint64_t i = 0; i < bytes / sizeof(*d); i++)
            d[i] = tp_f32_to_bf16_rne(tp_bf16_to_f32(x[i]) + tp_bf16_to_f32(y[i]));
    } else {
        float *d = dst;
        const float *x = a, *y = b;
        for (uint64_t i = 0; i < bytes / sizeof(*d); i++) d[i] = x[i] + y[i];
    }
}

static void tp_mesh_ordered_add(const ds4_tp *tp, void *dst, const void *const parts[8], uint32_t W,
                                 uint64_t bytes, tp_payload payload) {
    if (payload == TP_PAYLOAD_BF16) {
        uint16_t *d = dst;
        const uint64_t n = bytes / sizeof(*d);
        for (uint64_t i = 0; i < n; i++) {
            float acc = tp_bf16_to_f32(((const uint16_t *)parts[0])[i]);
            for (uint32_t r = 1; r < W; r++) acc += tp_bf16_to_f32(((const uint16_t *)parts[r])[i]);
            d[i] = tp_f32_to_bf16_rne(acc);
        }
        return;
    }
    if (dst != parts[0]) memcpy(dst, parts[0], (size_t)bytes);
    for (uint32_t r = 1; r < W; r++) tp_payload_add(tp, dst, dst, parts[r], bytes, payload);
}

void ds4_tp_set_payload_i64(ds4_tp *tp, uint32_t gates) {
    if (tp) tp->payload_i64 = gates;
}

typedef enum { TP_MESH_DECODE, TP_MESH_BATCH, TP_MESH_BIG } tp_mesh_kind;

static int tp_sched_run(ds4_tp *tp, tp_mesh_kind kind, uint32_t layer, uint32_t gate, uint64_t seq,
                        const uint8_t *own, uint8_t *dst, uint64_t bytes, const char *what, tp_payload payload) {
    const ds4_tp_sched *t = &tp->sched;
    const uint64_t need = (uint64_t)t->n_bufs * bytes;
    if (tp->sched_buf_bytes < need) {
        uint8_t *grown = realloc(tp->sched_buf, (size_t)need);
        if (!grown) return 0;
        tp->sched_buf = grown;
        tp->sched_buf_bytes = need;
    }
    uint8_t *buf = tp->sched_buf;
    memcpy(buf, own, (size_t)bytes);
    for (uint32_t s = 0; s < t->n_steps; s++) {
        const ds4_tp_sched_step *st = &t->step[s];
        const void *send[8] = { NULL };
        void *recv[8] = { NULL };
        for (uint32_t i = 0; i < st->n_xfer; i++) {
            const uint32_t p = st->xfer[i].peer;
            if (st->xfer[i].send != DS4_TP_SCHED_NONE) send[p] = buf + st->xfer[i].send * bytes;
            if (st->xfer[i].recv != DS4_TP_SCHED_NONE) recv[p] = buf + st->xfer[i].recv * bytes;
        }
        ds4_tp_gate_header hs[8], ph[8];
        memset(hs, 0, sizeof(hs));
        memset(ph, 0, sizeof(ph));
        for (uint32_t p = 0; p < tp->world; p++) {
            if (p == (uint32_t)tp->rank || (!send[p] && !recv[p])) continue;
            const uint64_t s = kind == TP_MESH_DECODE ? seq : ++tp_mesh_link_to(tp, p)->link_seq;
            hs[p] = (ds4_tp_gate_header){ DS4_TP_MAGIC, (uint16_t)layer, (uint16_t)gate, s };
        }
        uint32_t failed = 0;
        if (st->n_xfer && !tp_mesh_xfer(tp, hs, send, recv, (size_t)bytes, ph, &failed)) {
            fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu, step %u): the link from rank %d "
                    "to rank %u failed: %s\n", what, layer, (unsigned long long)seq, s,
                    tp->rank, failed, strerror(errno));
            ds4_tp_mark_failed(tp);
            return 0;
        }
        for (uint32_t i = 0; i < st->n_xfer; i++) {
            const uint32_t p = st->xfer[i].peer;
            if (!recv[p]) continue;
            if (ph[p].magic != DS4_TP_MAGIC || ph[p].layer != (uint16_t)layer ||
                ph[p].gate != (uint16_t)gate || ph[p].seq != hs[p].seq) {
                fprintf(stderr, "ds4-tp: mesh %s desync from rank %u at step %u\n", what, p, s);
                ds4_tp_mark_failed(tp);
                return 0;
            }
        }
        for (uint32_t i = 0; i < st->n_add; i++) {
            uint8_t *d = buf + st->add[i].dst * bytes;
            const uint8_t *a = buf + st->add[i].a * bytes;
            if (st->add[i].b == DS4_TP_SCHED_NONE) {
                if (d != a) memcpy(d, a, (size_t)bytes);
                continue;
            }
            tp_payload_add(tp, d, a, buf + st->add[i].b * bytes, bytes, payload);
        }
    }
    memcpy(dst, buf + t->result * bytes, (size_t)bytes);
    return 1;
}


#ifdef DS4_TP_HAVE_VERBS
static void tp_mesh_reset_failed_blocks(ds4_tp *tp, uint32_t W, uint32_t me) {
    for (uint32_t q = 0; q < W; q++) {
        if (q == me) continue;
        ds4_tp *ql = tp_mesh_link_to(tp, q);
        if (!ql || !ql->rdma_active || !ql->rdma.block_active) continue;
        const uint32_t qnc = ql->rdma.block_cables > 1u ? ql->rdma.block_cables : 1u;
        tp_rdma_lock_cables(ql, qnc);
        tp_rdma_reset_block_all(ql);
        tp_rdma_unlock_cables(ql, qnc);
    }
}
#endif

static int tp_mesh_links_exchange(ds4_tp *tp, tp_mesh_kind kind, uint32_t layer, uint32_t gate,
                                  uint32_t row0, uint64_t seq, const uint8_t *out,
                                  void *const in[8], uint64_t bytes, uint32_t peers,
                                  const char *what) {
    const uint32_t W = tp->world, me = (uint32_t)tp->rank;
#ifdef DS4_TP_HAVE_VERBS
    const uint64_t row_bytes = ds4_tp_gate_row_bytes(tp, layer);
    const uint32_t rows = kind == TP_MESH_BATCH && row_bytes ? (uint32_t)(bytes / row_bytes) : 0u;
#else
    (void)row0;
#endif
    if (!peers) return 1;
    bool tcp_any = false;
    void *tcp_in[8] = { NULL };
#ifdef DS4_TP_HAVE_VERBS
    bool by_socket[8] = { false };
    bool rolling[8] = { false };
#endif
    for (uint32_t p = 0; p < W; p++) {
        if (p == me || !(peers & (1u << p))) continue;
        ds4_tp *link = tp_mesh_link_to(tp, p);
        if (!link) return 0;
#ifdef DS4_TP_HAVE_VERBS
        if (link->rdma_active && kind == TP_MESH_BATCH &&
            (!link->rdma.block_active || link->rdma.block_rolling || link->rdma.block_idle)) {
            const bool out_in_slab = link->slab && out >= link->slab &&
                out <= link->slab + link->slab_bytes &&
                bytes <= (uint64_t)((link->slab + link->slab_bytes) - out);
            if (out_in_slab && tp_rdma_rolling_batch_wanted(link, rows, bytes)) {
                rolling[p] = true;
            } else {
                if (link->rdma.block_active && (link->rdma.block_rolling || link->rdma.block_idle) &&
                    !tp_rdma_drain_batch_windows(link)) {
                    fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu): link rank %u -> rank %u "
                                    "failed draining batch RDMA window\n",
                            what, layer, (unsigned long long)seq, me, p);
                    return 0;
                }
                by_socket[p] = true;
            }
        }
        if (link->rdma_active && !by_socket[p]) {
            int ok = 1;
            if (kind == TP_MESH_DECODE) {
                ok = tp_rdma_link_gate_send(link, layer, gate, seq);
            } else if (kind == TP_MESH_BATCH) {
                ok = rolling[p]
                    ? tp_rdma_rolling_batch_send(link, layer, row0, rows, out, bytes)
                    : tp_rdma_link_batch_send_range(link, layer, row0, rows);
            } else {
                ok = ds4_tp_big_gate_exchange_sizes(link, layer, seq, out, bytes, in[p], bytes);
            }
            if (!ok) {
                tp_mesh_reset_failed_blocks(tp, W, me);
                fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu): the link from rank %u to rank %u (rdma) failed\n",
                        what, layer, (unsigned long long)seq, me, p);
                return 0;
            }
            continue;
        }
#endif
        tcp_in[p] = in[p];
        tcp_any = true;
    }
    if (tcp_any) {
        const uint32_t magic = kind == TP_MESH_DECODE ? DS4_TP_MAGIC : DS4_TP_BATCH_MAGIC;
        ds4_tp_gate_header hs[8], ph[8];
        memset(hs, 0, sizeof(hs));
        memset(ph, 0, sizeof(ph));
        uint32_t failed = 0;
        const void *send[8] = { NULL };
        for (uint32_t p = 0; p < W; p++) {
            if (!tcp_in[p]) continue;
            send[p] = out;
            const uint64_t s = kind == TP_MESH_DECODE ? seq : ++tp_mesh_link_to(tp, p)->link_seq;
            hs[p] = (ds4_tp_gate_header){ magic, (uint16_t)layer, (uint16_t)gate, s };
        }
        if (!tp_mesh_xfer(tp, hs, send, tcp_in, (size_t)bytes, ph, &failed)) {
            fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu): the link from rank %u to rank %u "
                    "failed: %s\n", what, layer, (unsigned long long)seq, me, failed, strerror(errno));
            return 0;
        }
        for (uint32_t p = 0; p < W; p++) {
            if (!tcp_in[p]) continue;
            if (ph[p].magic != magic || ph[p].layer != (uint16_t)layer ||
                ph[p].gate != (uint16_t)gate || ph[p].seq != hs[p].seq) {
                fprintf(stderr, "ds4-tp: mesh %s desync from rank %u: got l=%u g=%u seq=%llu, "
                        "want l=%u g=%u seq=%llu\n", what, p, ph[p].layer, ph[p].gate,
                        (unsigned long long)ph[p].seq, layer, gate, (unsigned long long)hs[p].seq);
                return 0;
            }
        }
    }
#ifdef DS4_TP_HAVE_VERBS
    for (uint32_t p = 0; p < W; p++) {
        if (p == me || !(peers & (1u << p))) continue;
        ds4_tp *link = tp_mesh_link_to(tp, p);
        if (!link->rdma_active || by_socket[p]) continue;
        int ok = 1;
        if (kind == TP_MESH_DECODE) ok = tp_rdma_link_gate_wait(link, layer, gate, seq);
        else if (kind == TP_MESH_BATCH) {
            ok = rolling[p]
                ? tp_rdma_rolling_batch_wait(link, layer, row0, rows, in[p], bytes)
                : tp_rdma_link_batch_wait_range(link, layer, row0, rows);
        }
        if (kind == TP_MESH_BATCH && getenv("DS4_TP_BIG_GATE_DEBUG")) {
            const ds4_tp_rdma *r = &link->rdma;
            const float *v = (const float *)(link->slab + ds4_tp_slab_batch_in_offset(link, layer));
            fprintf(stderr, "ds4-tp: mesh verify gate link rank %d -> rank %u: slot %u rows %u ok=%d, "
                            "posted %u/%u current %u, messages received %llu, region[0]=%g in_off=%llu\n",
                    link->self_rank, p, layer, rows, ok, r->block_posted, r->block_layers,
                    r->block_current, (unsigned long long)r->block_recv_done, v[0],
                    (unsigned long long)ds4_tp_slab_batch_in_offset(link, layer));
        }
        if (!ok) {
            tp_mesh_reset_failed_blocks(tp, W, me);
            fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu): the link from rank %u to rank %u "
                    "(rdma) failed waiting\n", what, layer, (unsigned long long)seq, me, p);
            return 0;
        }
    }
#endif
    return 1;
}

static int tp_mesh_own_sends_done(ds4_tp *tp) {
#ifdef DS4_TP_HAVE_VERBS
    const uint32_t W = tp->world, me = (uint32_t)tp->rank;
    for (uint32_t p = 0; p < W; p++) {
        if (p == me) continue;
        ds4_tp *link = tp_mesh_link_to(tp, p);
        if (!link || !link->rdma_active) continue;
        const uint32_t nc = link->n_cables > 1u && link->n_cables <= DS4_TP_MAX_CABLES
            ? link->n_cables : 1u;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(link, k);
            while (rk && rk->send_outstanding > 0)
                if (!tp_rdma_drain_cable_cq(rk)) return 0;
        }
    }
#else
    (void)tp;
#endif
    return 1;
}

static int tp_mesh_allreduce(ds4_tp *tp, tp_mesh_kind kind, uint32_t layer, uint32_t gate,
                             uint32_t row0, uint64_t seq, uint8_t *out,
                             uint8_t *const in_by_region[8], uint64_t bytes, const char *what,
                             tp_payload payload) {
    if (!tp || ds4_tp_failed(tp) || !tp->mesh) return 0;
    if (tp->sched_kind != DS4_TP_SCHED_MESH) {
        return tp_sched_run(tp, kind, layer, gate, seq, out,
                            tp->rank == 0 ? out : in_by_region[0], bytes, what, payload);
    }
    const uint32_t W = tp->world, me = (uint32_t)tp->rank;
    void *in[8] = { NULL };
    const void *parts[8] = { NULL };
    for (uint32_t p = 0; p < W; p++) {
        if (p == me) { parts[p] = out; continue; }
        in[p] = in_by_region[tp_mesh_region(tp, p)];
        parts[p] = in[p];
    }
    uint32_t peers = 0;
    for (uint32_t p = 0; p < W; p++)
        if (p != me) peers |= 1u << p;
    if (!tp_mesh_links_exchange(tp, kind, layer, gate, row0, seq, out, in, bytes, peers, what) ||
        (me == 0 && !tp_mesh_own_sends_done(tp))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    tp_mesh_ordered_add(tp, me == 0 ? out : in[0], parts, W, bytes, payload);
    return 1;
}

int ds4_tp_gate_allreduce(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    if (!tp || !tp->mesh) return 0;
    uint8_t *in[8] = { NULL };
    for (uint32_t r = 0; r + 1u < tp->world; r++)
        in[r] = tp->slab + tp_in_region_offset(tp, r, layer, gate);
    return tp_mesh_allreduce(tp, TP_MESH_DECODE, layer, gate, 0u, seq,
                             tp->slab + ds4_tp_slab_out_offset(tp, layer, gate),
                             in, ds4_tp_gate_row_bytes(tp, gate), "gate", tp_gate_payload(tp, gate));
}

int ds4_tp_batch_gate_allreduce_rows(ds4_tp *tp, uint32_t bslot, uint32_t row0, uint32_t rows,
                                     uint64_t seq) {
    if (!tp || !tp->mesh || bslot >= tp->n_slots || !ds4_tp_batch_range_fits(row0, rows)) return 0;
    const uint64_t row_bytes = ds4_tp_gate_row_bytes(tp, bslot);
    const uint64_t off = (uint64_t)row0 * row_bytes;
    uint8_t *in[8] = { NULL };
    for (uint32_t r = 0; r + 1u < tp->world; r++)
        in[r] = tp->slab + tp_batch_in_region_offset(tp, r, bslot) + off;
    return tp_mesh_allreduce(tp, TP_MESH_BATCH, bslot, 0xB5u, row0, seq,
                             tp->slab + ds4_tp_slab_batch_out_offset(tp, bslot) + off,
                             in, (uint64_t)rows * row_bytes, "verify gate",
                             tp_gate_payload(tp, bslot % DS4_TP_GATES_PER_LAYER));
}

int ds4_tp_batch_gate_allreduce(ds4_tp *tp, uint32_t bslot, uint32_t rows, uint64_t seq) {
    return ds4_tp_batch_gate_allreduce_rows(tp, bslot, 0u, rows, seq);
}

static uint32_t tp_select_peers(const ds4_tp *tp, void *in[8], uint32_t layer, uint32_t gate,
                                bool batch, uint32_t bslot) {
    const uint32_t me = (uint32_t)tp->rank, W = tp->world;
    uint32_t peers = 0;
    if (me == 0) {
        for (uint32_t r = 1; r < W; r++) {
            const uint32_t region = tp_mesh_region(tp, r);
            in[r] = tp->slab + (batch ? tp_batch_in_region_offset(tp, region, bslot)
                                      : tp_in_region_offset(tp, region, layer, gate));
            peers |= 1u << r;
        }
        return peers;
    }
    in[0] = tp->slab + (batch ? tp_batch_in_region_offset(tp, 0, bslot)
                              : tp_in_region_offset(tp, 0, layer, gate));
    return 1u;
}

static const char *tp_sched_kind_name(int kind) {
    switch (kind) {
    case DS4_TP_SCHED_HEADS: return "heads";
    case DS4_TP_SCHED_CUBE: return "cube";
    case DS4_TP_SCHED_RING: return "ring";
    default: return "mesh";
    }
}

static int tp_select_one_way(ds4_tp *tp, tp_mesh_kind kind, uint32_t layer, uint32_t gate, uint64_t seq,
                             const uint8_t *own, uint8_t *dst, uint64_t bytes, const char *what) {
    const uint32_t me = (uint32_t)tp->rank;
    const void *send[8] = { NULL };
    void *recv[8] = { NULL };
    ds4_tp_gate_header hs[8], ph[8];
    memset(hs, 0, sizeof(hs));
    memset(ph, 0, sizeof(ph));
    for (uint32_t p = 0; p < tp->world; p++) {
        if (p == me || (me != 0u && p != 0u)) continue;
        if (me == 0u) send[p] = own;
        else recv[p] = dst;
        const uint64_t s = kind == TP_MESH_DECODE ? seq : ++tp_mesh_link_to(tp, p)->link_seq;
        hs[p] = (ds4_tp_gate_header){ DS4_TP_MAGIC, (uint16_t)layer, (uint16_t)gate, s };
    }
    uint32_t failed = 0;
    if (!tp_mesh_xfer(tp, hs, send, recv, (size_t)bytes, ph, &failed)) {
        fprintf(stderr, "ds4-tp: mesh %s (layer %u seq %llu, %s schedule): the link from rank %d to rank %u "
                "failed: %s\n", what, layer, (unsigned long long)seq, tp_sched_kind_name(tp->sched_kind),
                tp->rank, failed, strerror(errno));
        ds4_tp_mark_failed(tp);
        return 0;
    }
    if (me != 0u && (ph[0].magic != DS4_TP_MAGIC || ph[0].layer != (uint16_t)layer ||
                     ph[0].gate != (uint16_t)gate || ph[0].seq != hs[0].seq)) {
        fprintf(stderr, "ds4-tp: mesh %s desync from rank 0 on the %s schedule\n", what,
                tp_sched_kind_name(tp->sched_kind));
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

int ds4_tp_gate_select(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (!tp->mesh) {
        if (tp->world > 2u) return 0;
#ifdef DS4_TP_HAVE_VERBS
        if (tp->rdma_active) return tp_rdma_gate_exchange(tp, layer, gate, seq);
#endif
        ds4_tp_gate_header h = { DS4_TP_MAGIC, (uint16_t)layer, (uint16_t)gate, seq };
        ds4_tp_gate_header ph;
        if (!tp_tcp_exchange(tp, &h, &ph,
                tp->slab + ds4_tp_slab_out_offset(tp, layer, gate),
                tp->slab + ds4_tp_slab_in_offset(tp, layer, gate), ds4_tp_gate_row_bytes(tp, gate))) return 0;
        if (ph.magic != DS4_TP_MAGIC || ph.layer != layer || ph.gate != gate || ph.seq != seq) {
            fprintf(stderr, "ds4-tp: select gate desync: got l=%u g=%u seq=%llu, want l=%u g=%u seq=%llu\n",
                    ph.layer, ph.gate, (unsigned long long)ph.seq,
                    layer, gate, (unsigned long long)seq);
            return 0;
        }
        return 1;
    }
    if (tp->sched_kind != DS4_TP_SCHED_MESH)
        return tp_select_one_way(tp, TP_MESH_DECODE, layer, gate, seq,
                                 tp->slab + ds4_tp_slab_out_offset(tp, layer, gate),
                                 tp->slab + tp_in_region_offset(tp, 0, layer, gate),
                                 ds4_tp_gate_row_bytes(tp, gate),
                                 "select gate");
    void *in[8] = { NULL };
    const uint32_t peers = tp_select_peers(tp, in, layer, gate, false, 0);
    if (!tp_mesh_links_exchange(tp, TP_MESH_DECODE, layer, gate, 0u, seq,
                                tp->slab + ds4_tp_slab_out_offset(tp, layer, gate),
                                in, ds4_tp_gate_row_bytes(tp, gate), peers, "select gate") ||
        ((uint32_t)tp->rank == 0 && !tp_mesh_own_sends_done(tp))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

int ds4_tp_batch_gate_select_rows(ds4_tp *tp, uint32_t bslot, uint32_t row0, uint32_t rows,
                                  uint64_t seq) {
    if (!tp || ds4_tp_failed(tp) || bslot >= tp->n_slots || !ds4_tp_batch_range_fits(row0, rows)) return 0;
    const uint64_t row_bytes = ds4_tp_gate_row_bytes(tp, bslot);
    const uint64_t bytes = rows * row_bytes, off = row0 * row_bytes;
    if (!tp->mesh) {
        if (tp->world > 2u) return 0;
        return ds4_tp_batch_gate_exchange_rows(tp, bslot, row0, rows, seq);
    }
    if (tp->sched_kind != DS4_TP_SCHED_MESH)
        return tp_select_one_way(tp, TP_MESH_BATCH, bslot, 0xB5u, seq,
                                 tp->slab + ds4_tp_slab_batch_out_offset(tp, bslot) + off,
                                 tp->slab + tp_batch_in_region_offset(tp, 0, bslot) + off, bytes,
                                 "batch select gate");
    void *in[8] = { NULL };
    const uint32_t peers = tp_select_peers(tp, in, bslot, 0, true, bslot);
    for (uint32_t p = 0; p < tp->world; p++)
        if (in[p]) in[p] = (uint8_t *)in[p] + off;
    if (!tp_mesh_links_exchange(tp, TP_MESH_BATCH, bslot, 0xB5u, row0, seq,
                                tp->slab + ds4_tp_slab_batch_out_offset(tp, bslot) + off,
                                in, bytes, peers, "batch select gate") ||
        ((uint32_t)tp->rank == 0 && !tp_mesh_own_sends_done(tp))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

int ds4_tp_big_gate_select(ds4_tp *tp, uint32_t layer, uint64_t seq, const void *out, void *in,
                           uint64_t bytes) {
    if (!tp || ds4_tp_failed(tp) || !out || !in || bytes == 0) return 0;
    const bool sender = tp->rank == 0;
    if (!tp->mesh) {
        if (tp->world > 2u) return 0;
        return ds4_tp_big_gate_exchange_sizes(tp, layer, seq, out, sender ? bytes : 0u, in, sender ? 0u : bytes);
    }
    if (tp->sched_kind != DS4_TP_SCHED_MESH)
        return tp_select_one_way(tp, TP_MESH_BIG, layer, 0xB18u, seq, out, in, bytes, "prefill select gate");
    void *targets[8] = { NULL };
    uint32_t peers = 0;
    for (uint32_t p = 0; p < tp->world; p++) {
        if (p == (uint32_t)tp->rank || (!sender && p != 0u)) continue;
        peers |= 1u << p;
        targets[p] = (uint8_t *)in + (sender ? (uint64_t)(p - 1u) * bytes : 0u);
    }
    if (!tp_mesh_links_exchange(tp, TP_MESH_BIG, layer, 0xB18u, 0u, seq, out, targets, bytes, peers,
                                "prefill select gate") ||
        (sender && !tp_mesh_own_sends_done(tp))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

static int tp_big_gate_allreduce(ds4_tp *tp, uint32_t layer, uint64_t seq,
                                void *out, void *in, uint64_t bytes, tp_payload payload) {
    if (!tp || !tp->mesh || !out || !in) return 0;
    uint8_t *regions[8] = { NULL };
    for (uint32_t r = 0; r + 1u < tp->world; r++)
        regions[r] = (uint8_t *)in + (uint64_t)r * bytes;
    return tp_mesh_allreduce(tp, TP_MESH_BIG, layer, 0xB16u, 0u, seq, out, regions, bytes, "prefill gate", payload);
}

int ds4_tp_big_gate_allreduce(ds4_tp *tp, uint32_t layer, uint64_t seq,
                              void *out, void *in, uint64_t bytes, int i64) {
    return tp_big_gate_allreduce(tp, layer, seq, out, in, bytes, i64 ? TP_PAYLOAD_I64 : TP_PAYLOAD_F32);
}

int ds4_tp_big_gate_allgather(ds4_tp *tp, uint32_t layer, uint64_t seq,
                              const void *out, void *in, uint64_t chunk_bytes) {
    if (!tp || !tp->mesh || !out || !in || chunk_bytes == 0) return 0;
    if (ds4_tp_failed(tp)) return 0;
    if (tp->sched_kind != DS4_TP_SCHED_MESH) {
        fprintf(stderr, "ds4-tp: mesh prefill rows: the %s schedule carries no row gate yet\n",
                tp->sched_kind == DS4_TP_SCHED_HEADS ? "heads" :
                tp->sched_kind == DS4_TP_SCHED_CUBE ? "cube" : "ring");
        ds4_tp_mark_failed(tp);
        return 0;
    }
    void *targets[8] = { NULL };
    uint32_t peers = 0;
    for (uint32_t p = 0; p < tp->world; p++) {
        if (p == (uint32_t)tp->rank) continue;
        peers |= 1u << p;
        const uint32_t at = tp->rank == 0 ? p - 1u : p;
        targets[p] = (uint8_t *)in + (uint64_t)at * chunk_bytes;
    }
    if (!tp_mesh_links_exchange(tp, TP_MESH_BIG, layer, 0xB17u, 0u, seq, out, targets, chunk_bytes,
                                peers, "prefill rows")) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

int ds4_tp_big_gate_route(ds4_tp *tp, uint32_t layer, uint64_t seq, const void *out, uint64_t bytes,
                          void *in, uint64_t in_bytes, uint32_t shape) {
    int ok;
    const bool compact = (shape & 0x0fu) == DS4_TP_BIG_SHAPE_REDUCE &&
                         (shape & DS4_TP_BIG_SHAPE_HY4_EXACT) != 0;
    if (compact && (!tp || !tp->ffn_bytes || bytes == 0 || bytes % tp->ffn_bytes != 0 ||
                    in_bytes != bytes)) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    if ((shape & 0x0fu) == DS4_TP_BIG_SHAPE_PEER) {
        ok = ds4_tp_big_gate_exchange_peer(tp, shape >> 8, layer, seq, out, bytes, in, in_bytes);
    } else if ((shape & 0x0fu) == DS4_TP_BIG_SHAPE_SELECT) {
        ok = ds4_tp_big_gate_select(tp, layer, seq, out, in, bytes);
    } else if (ds4_tp_mesh(tp) && (shape & 0x0fu) == DS4_TP_BIG_SHAPE_REDUCE) {
        const tp_payload payload = compact ? TP_PAYLOAD_HY4_EXACT :
            (shape & DS4_TP_BIG_SHAPE_I64) ? TP_PAYLOAD_I64 :
            (shape & DS4_TP_BIG_SHAPE_BF16) ? TP_PAYLOAD_BF16 : TP_PAYLOAD_F32;
        ok = tp_big_gate_allreduce(tp, layer, seq, (void *)out, in, bytes, payload);
    } else if (ds4_tp_mesh(tp)) {
        ok = ds4_tp_big_gate_allgather(tp, layer, seq, out, in, bytes / (uint32_t)ds4_tp_world(tp));
    } else {
        ok = ds4_tp_big_gate_exchange_sizes(tp, layer, seq, out, bytes, in, in_bytes);
    }
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

static ds4_tp_sched_step *tp_sched_step(ds4_tp_sched *s) {
    return &s->step[s->n_steps++];
}

static void tp_sched_xfer(ds4_tp_sched_step *st, uint32_t peer, uint32_t send, uint32_t recv) {
    st->xfer[st->n_xfer].peer = (uint8_t)peer;
    st->xfer[st->n_xfer].send = (uint8_t)send;
    st->xfer[st->n_xfer].recv = (uint8_t)recv;
    st->n_xfer++;
}

static void tp_sched_add(ds4_tp_sched_step *st, uint32_t dst, uint32_t a, uint32_t b) {
    st->add[st->n_add].dst = (uint8_t)dst;
    st->add[st->n_add].a = (uint8_t)a;
    st->add[st->n_add].b = (uint8_t)b;
    st->n_add++;
}

static void tp_sched_sum_ranks(ds4_tp_sched_step *st, uint32_t acc, uint32_t first,
                               uint32_t end) {
    if (end - first == 1u) {
        tp_sched_add(st, acc, 1u + first, DS4_TP_SCHED_NONE);
        return;
    }
    tp_sched_add(st, acc, 1u + first, 1u + first + 1u);
    for (uint32_t p = first + 2u; p < end; p++) tp_sched_add(st, acc, acc, 1u + p);
}

int ds4_tp_sched_build(ds4_tp_sched_kind kind, uint32_t W, uint32_t me, ds4_tp_sched *out) {
    memset(out, 0, sizeof(*out));
    if (W < 2u || W > 8u || me >= W) return 0;
    if (kind == DS4_TP_SCHED_MESH) {
        out->n_bufs = (uint8_t)(W + 2u);
        out->result = (uint8_t)(W + 1u);
        ds4_tp_sched_step *st = tp_sched_step(out);
        for (uint32_t p = 0; p < W; p++)
            if (p != me) tp_sched_xfer(st, p, 0u, 1u + p);
        tp_sched_add(st, 1u + me, 0u, DS4_TP_SCHED_NONE);
        tp_sched_sum_ranks(st, W + 1u, 0u, W);
        return 1;
    }
    if (kind == DS4_TP_SCHED_HEADS) {
        if (W < 5u) return 0;
        const uint32_t a = (W + 1u) / 2u;
        const bool in_a = me < a;
        const uint32_t g0 = in_a ? 0u : a, g1 = in_a ? a : W;
        const uint32_t head = g0, other = in_a ? a : 0u;
        const uint32_t G = W + 1u, H = W + 2u, T = W + 3u;
        out->n_bufs = (uint8_t)(W + 4u);
        out->result = (uint8_t)T;
        ds4_tp_sched_step *st = tp_sched_step(out);
        for (uint32_t p = g0; p < g1; p++)
            if (p != me) tp_sched_xfer(st, p, 0u, 1u + p);
        tp_sched_add(st, 1u + me, 0u, DS4_TP_SCHED_NONE);
        tp_sched_sum_ranks(st, G, g0, g1);
        st = tp_sched_step(out);
        if (me == head) {
            tp_sched_xfer(st, other, G, H);
            if (in_a) tp_sched_add(st, T, G, H);
            else tp_sched_add(st, T, H, G);
        }
        st = tp_sched_step(out);
        if (me == head) {
            for (uint32_t p = g0 + 1u; p < g1; p++) tp_sched_xfer(st, p, T, DS4_TP_SCHED_NONE);
        } else {
            tp_sched_xfer(st, head, DS4_TP_SCHED_NONE, T);
        }
        return 1;
    }
    if (kind == DS4_TP_SCHED_CUBE) {
        if (W & (W - 1u)) return 0;
        out->n_bufs = 2u;
        out->result = 0u;
        for (uint32_t bit = 1u; bit < W; bit <<= 1u) {
            ds4_tp_sched_step *st = tp_sched_step(out);
            const uint32_t partner = me ^ bit;
            tp_sched_xfer(st, partner, 0u, 1u);
            if (me < partner) tp_sched_add(st, 0u, 0u, 1u);
            else tp_sched_add(st, 0u, 1u, 0u);
        }
        return 1;
    }
    if (kind == DS4_TP_SCHED_RING) {
        if (W < 3u) return 0;
        out->n_bufs = (uint8_t)(W + 2u);
        out->result = (uint8_t)(W + 1u);
        const uint32_t right = (me + 1u) % W, left = (me + W - 1u) % W;
        const uint32_t steps = W / 2u;
        for (uint32_t s = 1; s <= steps; s++) {
            ds4_tp_sched_step *st = tp_sched_step(out);
            const uint32_t going_right = (me + W - (s - 1u)) % W;
            const uint32_t going_left = (me + s - 1u) % W;
            const uint32_t from_left = (me + W - s) % W;
            const uint32_t from_right = (me + s) % W;
            const bool last_even = (W % 2u) == 0u && s == steps;
            tp_sched_xfer(st, right, s == 1u ? 0u : 1u + going_right,
                          last_even ? DS4_TP_SCHED_NONE : 1u + from_right);
            tp_sched_xfer(st, left, last_even ? DS4_TP_SCHED_NONE :
                                    (s == 1u ? 0u : 1u + going_left),
                          1u + from_left);
            if (s == 1u) tp_sched_add(st, 1u + me, 0u, DS4_TP_SCHED_NONE);
            if (s == steps) tp_sched_sum_ranks(st, W + 1u, 0u, W);
        }
        return 1;
    }
    return 0;
}

#define DS4_TP_SCHED_EXPR 192u

int ds4_tp_sched_check_tables(const ds4_tp_sched *t, uint32_t W, char *why, size_t whylen) {
    if (W < 2u || W > 8u) { tp_set_err(why, whylen, "world %u", W); return 0; }
    static char expr[8][DS4_TP_SCHED_MAX_BUFS][DS4_TP_SCHED_EXPR];
    static char wire[8][8][DS4_TP_SCHED_EXPR];
    memset(expr, 0, sizeof(expr));
    uint32_t steps = 0;
    for (uint32_t r = 0; r < W; r++) {
        if (t[r].n_bufs == 0 || t[r].n_bufs > DS4_TP_SCHED_MAX_BUFS ||
            t[r].result >= t[r].n_bufs) {
            tp_set_err(why, whylen, "rank %u: bad buffer count or result", r);
            return 0;
        }
        snprintf(expr[r][0], DS4_TP_SCHED_EXPR, "p%u", r);
        if (t[r].n_steps > steps) steps = t[r].n_steps;
    }
    for (uint32_t s = 0; s < steps; s++) {
        memset(wire, 0, sizeof(wire));
        for (uint32_t r = 0; r < W; r++) {
            if (s >= t[r].n_steps) continue;
            const ds4_tp_sched_step *st = &t[r].step[s];
            for (uint32_t i = 0; i < st->n_xfer; i++) {
                const uint32_t peer = st->xfer[i].peer, send = st->xfer[i].send;
                if (peer >= W || peer == r) {
                    tp_set_err(why, whylen, "step %u rank %u: transfer to rank %u", s, r, peer);
                    return 0;
                }
                if (send == DS4_TP_SCHED_NONE) continue;
                if (send >= t[r].n_bufs || !expr[r][send][0]) {
                    tp_set_err(why, whylen, "step %u rank %u: sends buffer %u before it holds anything",
                               s, r, send);
                    return 0;
                }
                if (wire[r][peer][0]) {
                    tp_set_err(why, whylen, "step %u rank %u: two sends to rank %u", s, r, peer);
                    return 0;
                }
                memcpy(wire[r][peer], expr[r][send], DS4_TP_SCHED_EXPR);
            }
        }
        for (uint32_t r = 0; r < W; r++) {
            const ds4_tp_sched_step *st = s < t[r].n_steps ? &t[r].step[s] : NULL;
            for (uint32_t from = 0; from < W; from++) {
                if (from == r) continue;
                uint32_t recv = DS4_TP_SCHED_NONE;
                bool listed = false;
                for (uint32_t i = 0; st && i < st->n_xfer; i++) {
                    if (st->xfer[i].peer == from) { recv = st->xfer[i].recv; listed = true; }
                }
                const bool sent = wire[from][r][0] != 0;
                if (sent && (!listed || recv == DS4_TP_SCHED_NONE)) {
                    tp_set_err(why, whylen, "step %u: rank %u sends to rank %u, which does not receive it",
                               s, from, r);
                    return 0;
                }
                if (!sent && listed && recv != DS4_TP_SCHED_NONE) {
                    tp_set_err(why, whylen, "step %u: rank %u waits for rank %u, which sends nothing",
                               s, r, from);
                    return 0;
                }
                if (sent) {
                    if (recv >= t[r].n_bufs) {
                        tp_set_err(why, whylen, "step %u rank %u: receives into buffer %u", s, r, recv);
                        return 0;
                    }
                    memcpy(expr[r][recv], wire[from][r], DS4_TP_SCHED_EXPR);
                }
            }
            for (uint32_t i = 0; st && i < st->n_add; i++) {
                const uint32_t d = st->add[i].dst, a = st->add[i].a, b = st->add[i].b;
                if (d >= t[r].n_bufs || a >= t[r].n_bufs || !expr[r][a][0] ||
                    (b != DS4_TP_SCHED_NONE && (b >= t[r].n_bufs || !expr[r][b][0]))) {
                    tp_set_err(why, whylen, "step %u rank %u: adds a buffer that holds nothing", s, r);
                    return 0;
                }
                char next[DS4_TP_SCHED_EXPR];
                if (b == DS4_TP_SCHED_NONE) {
                    memcpy(next, expr[r][a], DS4_TP_SCHED_EXPR);
                } else if (snprintf(next, sizeof(next), "(%s+%s)", expr[r][a], expr[r][b]) >=
                           (int)sizeof(next)) {
                    tp_set_err(why, whylen, "step %u rank %u: expression too long", s, r);
                    return 0;
                }
                memcpy(expr[r][d], next, DS4_TP_SCHED_EXPR);
            }
        }
    }
    const char *first = expr[0][t[0].result];
    for (uint32_t r = 1; r < W; r++) {
        if (strcmp(expr[r][t[r].result], first) != 0) {
            tp_set_err(why, whylen, "rank %u sums %s where rank 0 sums %s",
                       r, expr[r][t[r].result], first);
            return 0;
        }
    }
    for (uint32_t p = 0; p < W; p++) {
        char name[8];
        snprintf(name, sizeof(name), "p%u", p);
        uint32_t count = 0;
        for (const char *at = first; (at = strstr(at, name)) != NULL; at += strlen(name)) count++;
        if (count != 1u) {
            tp_set_err(why, whylen, "rank %u's partial is in the sum %u times: %s", p, count, first);
            return 0;
        }
    }
    return 1;
}

int ds4_tp_create(
        ds4_tp **out,
        const ds4_tp_options *opt,
        const ds4_tp_identity *id,
        char *err,
        size_t errlen)
{
    *out = NULL;
    ds4_tp *tp = calloc(1, sizeof(*tp));
    if (!tp) {
        tp_set_err(err, errlen, "tp: out of memory");
        return 0;
    }
    tp->opt = *opt;
    tp->rank = opt->role == DS4_TP_LEADER ? 0 : 1;
    tp->self_rank = tp->rank;
    tp->peer_rank = tp->rank == 0 ? 1 : 0;
    tp->link_index = 0;
    tp->control_fd = -1;
    tp->data_fd = -1;
    tp->side_lfd = -1;
    tp->reconnect_lfd = -1;
    for (uint32_t r = 0; r < 8u; r++) {
        tp->mesh_fd[r] = -1;
        tp->pending_reconnect_ctrl[r] = -1;
        tp->pending_reconnect_data[r] = -1;
    }
    int listener = opt->listen_ready ? opt->listen_fd : -1;
    tp->world = opt->role == DS4_TP_WORKER && !opt->workers
        ? 0u : ds4_tp_world_size(opt);
    if (tp->world != 0u && (tp->world < 2u || tp->world > 8u)) {
        tp_set_err(err, errlen, "tp: tensor-parallel world must be 2..8");
        goto fail;
    }
    tp->timeout_sec = opt->timeout_sec ? opt->timeout_sec : DS4_TP_DEFAULT_TIMEOUT_SEC;
    const char *tmo = getenv("DS4_TP_TIMEOUT_SEC");
    if (tmo) tp->timeout_sec = (uint64_t)atoi(tmo);
    tp->gate_timeout_ms = DS4_TP_DEFAULT_GATE_TIMEOUT_MS;
    const char *gate_tmo = getenv("DS4_TP_GATE_TIMEOUT_MS");
    if (gate_tmo) {
        const long value = strtol(gate_tmo, NULL, 10);
        if (value > 0 && value <= 60000) tp->gate_timeout_ms = (uint64_t)value;
    }

    int rdma_ok = 0;
#ifdef DS4_TP_HAVE_VERBS
    if (opt->transport != DS4_TP_TRANSPORT_TCP &&
        (uint64_t)id->n_embd * sizeof(float) <= 4ull * DS4_TP_RDMA_MAX_MSG)
        rdma_ok = tp_rdma_probe(&tp->rdma.api);
#ifndef __linux__
    if (rdma_ok) {
        char why[256] = "";
        if (!tp_rdma_usable(&tp->rdma.api, opt, why, sizeof(why))) {
            rdma_ok = 0;
            if (opt->transport == DS4_TP_TRANSPORT_RDMA) {
                tp_set_err(err, errlen, "tp rdma: %s", why);
                goto fail;
            }
            TP_SAY(tp->opt.said_as, "rdma cannot connect from here: %s; "
                   "the gates go over tcp\n", why);
            {
                char event[384];
                ds4_json j;
                ds4_json_init(&j, event, sizeof event, "link", "fallback");
                ds4_json_text(&j, "why", why);
                ds4_json_send(&j);
            }
        }
    }
    if (rdma_ok) tp_rdma_ports_list(tp);
#endif
#endif
    const ds4_tp_hello_schedule schedule = tp_hello_schedule_for_model(id->model_id);

    if (tp->rank == 0) {
        if (listener < 0) listener = tp_listen(opt->listen_host, opt->listen_port, err, errlen);
        if (listener < 0) goto fail;
        TP_SAY(tp->opt.said_as, "waiting for worker on %s:%d ...\n",
               opt->listen_host ? opt->listen_host : "0.0.0.0", opt->listen_port);
        tp->control_fd = tp_accept_within(listener, opt->timeout_sec);
        if (tp->control_fd < 0) {
            tp_set_err(err, errlen, "tp accept: %s", strerror(errno));
            goto fail;
        }
        tp->n_peers = tp->world ? tp->world - 2u : 0u;
        if (tp->n_peers) {
            tp->peers = calloc(tp->n_peers, sizeof(*tp->peers));
            if (!tp->peers) {
                tp_set_err(err, errlen, "tp: peer link allocation failed");
                goto fail;
            }
        }
        for (uint32_t k = 0; k < tp->n_peers; k++) {
            ds4_tp *peer = calloc(1, sizeof(*peer));
            if (!peer) {
                tp_set_err(err, errlen, "tp: peer link allocation failed");
                goto fail;
            }
            tp->peers[k] = peer;
            peer->opt = tp->opt;
            peer->rank = (int)(k + 2u);
            peer->self_rank = 0;
            peer->peer_rank = (int)(k + 2u);
            peer->link_index = k + 1u;
            peer->peer_region = k + 1u;
#ifdef DS4_TP_HAVE_VERBS
            peer->rdma.api = tp->rdma.api;
#endif
            peer->n_rdma_ports = tp->n_rdma_ports;
            memcpy(peer->rdma_ports, tp->rdma_ports, sizeof(peer->rdma_ports));
            memcpy(peer->rdma_ifaces, tp->rdma_ifaces, sizeof(peer->rdma_ifaces));
            peer->control_fd = -1;
            peer->data_fd = -1;
            peer->side_lfd = -1;
            peer->reconnect_lfd = -1;
            for (uint32_t r = 0; r < 8u; r++) {
                peer->pending_reconnect_ctrl[r] = -1;
                peer->pending_reconnect_data[r] = -1;
            }
            peer->root = tp;
            peer->timeout_sec = tp->timeout_sec;
            peer->gate_timeout_ms = tp->gate_timeout_ms;
            peer->world = tp->world;
            peer->control_fd = tp_accept_within(listener, opt->timeout_sec);
            if (peer->control_fd < 0) {
                tp_set_err(err, errlen, "tp accept: %s", strerror(errno));
                goto fail;
            }
        }
        if (!tp_seat_by_declared_rank(tp, tp_protocol_version(id->model_id), err, errlen)) goto fail;
        tp_socket_tune(tp->control_fd);
        if (!tp_hello_exchange(tp, id, schedule, rdma_ok, err, errlen)) goto fail;
#ifdef DS4_TP_HAVE_VERBS
        if (tp->rdma_active) {
#ifndef __linux__
            if (!tp_rdma_cables_agree(tp, err, errlen)) goto fail;
#endif
            if (!tp_rdma_open(tp, err, errlen)) goto fail;
        }
#endif
        tp->data_fd = tp_accept_within(listener, opt->timeout_sec);
        if (tp->data_fd < 0) {
            tp_set_err(err, errlen, "tp data accept: %s", strerror(errno));
            goto fail;
        }
        for (uint32_t k = 0; k < tp->n_peers; k++) {
            ds4_tp *peer = tp->peers[k];
            tp_socket_tune(peer->control_fd);
            if (!tp_hello_exchange(peer, id, schedule, rdma_ok, err, errlen)) goto fail;
#ifdef DS4_TP_HAVE_VERBS
            if (peer->rdma_active) {
#ifndef __linux__
                if (!tp_rdma_cables_agree(peer, err, errlen)) goto fail;
#endif
                if (!tp_rdma_open(peer, err, errlen)) goto fail;
            }
#endif
            peer->data_fd = tp_accept_within(listener, opt->timeout_sec);
            if (peer->data_fd < 0) {
                tp_set_err(err, errlen, "tp data accept: %s", strerror(errno));
                goto fail;
            }
        }
    } else {
        tp->control_fd = tp_dial(opt->leader_host, opt->leader_port,
                                 (double)tp->timeout_sec, tp->rdma_ifaces,
                                 opt->said_as, err, errlen);
        if (tp->control_fd < 0) goto fail;
        tp_socket_tune(tp->control_fd);
        if (!tp_hello_exchange(tp, id, schedule, rdma_ok, err, errlen)) goto fail;
        tp->self_rank = tp->rank;
#ifdef DS4_TP_HAVE_VERBS
        if (tp->rdma_active) {
#ifndef __linux__
            if (!tp_rdma_cables_agree(tp, err, errlen)) goto fail;
#endif
            if (!tp_rdma_open(tp, err, errlen)) goto fail;
        }
#endif
        tp->data_fd = tp_dial(opt->leader_host, opt->leader_port,
                              (double)tp->timeout_sec, tp->rdma_ifaces,
                              opt->said_as, err, errlen);
        if (tp->data_fd < 0) goto fail;
    }
    {
        tp_socket_tune(tp->data_fd);
        if (!tp_socket_set_gate_timeout(tp->data_fd, tp->gate_timeout_ms)) {
            tp_set_err(err, errlen, "tp data socket timeout: %s", strerror(errno));
            goto fail;
        }
        for (uint32_t k = 0; k < tp->n_peers; k++) {
            ds4_tp *peer = tp->peers[k];
            tp_socket_tune(peer->data_fd);
            if (!tp_socket_set_gate_timeout(peer->data_fd, peer->gate_timeout_ms)) {
                tp_set_err(err, errlen, "tp data socket timeout: %s", strerror(errno));
                goto fail;
            }
        }
    }
    if (listener >= 0) {
        if (tp->rank == 0) tp->reconnect_lfd = listener;
        else close(listener);
    }
    listener = -1;
    if (tp_mesh_wanted(tp) && !tp_mesh_connect(tp, id, rdma_ok, err, errlen)) goto fail;
    if (tp->n_peers) {
        fprintf(stderr, "ds4-tp: connected, world=%u links:", tp->world ? tp->world : 2u);
        fprintf(stderr, " link0=rank%d %s", tp->rank, tp->rdma_active ? "rdma" : "tcp");
        for (uint32_t k = 0; k < tp->n_peers; k++) {
            const ds4_tp *peer = tp->peers[k];
            fprintf(stderr, " link%u=rank%d %s", k + 1u, peer->rank,
                    peer->rdma_active ? "rdma" : "tcp");
        }
        fprintf(stderr, " gate-timeout=%llums\n",
                (unsigned long long)tp->gate_timeout_ms);
    } else if (!tp->opt.said_as) {
        fprintf(stderr, "ds4-tp: %s connected, transport=%s gate-timeout=%llums\n",
                tp->rank == 0 ? "worker" : "leader",
                tp->rdma_active ? "rdma" : "tcp",
                (unsigned long long)tp->gate_timeout_ms);
    }
    {
        char event[256];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "link", "up");
        ds4_json_uint(&j, "rank", tp->rank);
        ds4_json_uint(&j, "world", tp->world ? tp->world : 2u);
        ds4_json_text(&j, "transport", tp->rdma_active ? "rdma" : "tcp");
        ds4_json_uint(&j, "gateTimeoutMs", tp->gate_timeout_ms);
        ds4_json_send(&j);
    }
    *out = tp;
    return 1;
fail:
    if (listener >= 0) close(listener);
    ds4_tp_free(tp);
    return 0;
}

static void tp_attach_link_copy(const ds4_tp *tp, ds4_tp *peer, void *base) {
    {
        peer->slab = base;
        peer->slab_bytes = tp->slab_bytes;
        peer->n_layer = tp->n_layer;
        peer->n_embd = tp->n_embd;
        peer->vec_bytes = tp->vec_bytes;
        peer->compact_dim = tp->compact_dim;
        peer->ffn_bytes = tp->ffn_bytes;
        peer->n_slots = tp->n_slots;
        peer->gate_slot_start = tp->gate_slot_start;
        peer->gate_slot_step = tp->gate_slot_step;
        peer->gates_per_token = tp->gates_per_token;
        memcpy(peer->gate_slot_mask, tp->gate_slot_mask,
               sizeof(peer->gate_slot_mask));
        peer->has_select = tp->has_select;
        peer->select_is_allreduce = tp->select_is_allreduce;
        peer->out_off = tp->out_off;
        peer->in_off = tp->in_off + peer->peer_region * tp_data_region_bytes(tp);
        peer->in_flags_off = tp->in_flags_off +
            (uint64_t)peer->peer_region * tp->n_slots * 8;
        peer->token_off = tp->token_off;
        peer->out_flags_off = tp->out_flags_off;
        peer->gpu_flags_off = tp->gpu_flags_off;
        peer->batch_out_off = tp->batch_out_off;
        peer->batch_in_off = tp->batch_in_off + peer->peer_region * tp_batch_region_bytes(tp);
    }
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_attach_link_rdma(ds4_tp *link, char *err, size_t errlen) {
    for (uint32_t c = 0; c < (link->n_cables ? link->n_cables : 1u); c++) {
        ds4_tp_rdma *r = c == 0 ? &link->rdma : &link->cable[c - 1u];
        for (;;) {
            r->warm_failed = 0;
            if (tp_rdma_register_and_exchange(link, r, err, errlen)) break;
            if (!r->warm_failed || r->setup_attempt >= 3) return 0;
            r->setup_attempt++;
            TP_SAY(link->opt.said_as, "%s; recreating the queue pair (cable %u, setup attempt %u)\n",
                   err, c, r->setup_attempt + 1u);
            if (!tp_rdma_recreate_qp(link, r, err, errlen)) return 0;
        }
    }
    {
        const uint64_t msg = tp_gate_msg(link);
        const uint64_t max_gate = tp_gate_max_bytes(link);
        if (max_gate <= msg)
            TP_SAY(link->opt.said_as, "rdma link rank %d -> rank %d: a gate's rows ride as one message "
                   "up to %llu KiB (a peer's limit or DS4_TP_RDMA_GATE_MSG); a block sent in "
                   "row ranges keeps %u KiB chunks, %llu a row\n",
                   link->self_rank, link->peer_rank, (unsigned long long)(msg / 1024u),
                   DS4_TP_RDMA_MAX_MSG / 1024u,
                   (unsigned long long)((max_gate + DS4_TP_RDMA_MAX_MSG - 1u) /
                                        DS4_TP_RDMA_MAX_MSG));
        else
            TP_SAY(link->opt.said_as, "rdma link rank %d -> rank %d: a gate's %llu-byte row rides in "
                   "%llu messages of up to %llu KiB (a peer's limit or "
                   "DS4_TP_RDMA_GATE_MSG)\n",
                   link->self_rank, link->peer_rank, (unsigned long long)max_gate,
                   (unsigned long long)((max_gate + msg - 1u) / msg),
                   (unsigned long long)(msg / 1024u));
    }
    return 1;
}
#endif

int ds4_tp_attach_slab(ds4_tp *tp, void *base, char *err, size_t errlen) {
    tp->slab = base;
    for (uint32_t k = 0; k < tp->n_peers; k++)
        if (tp->peers[k]) tp_attach_link_copy(tp, tp->peers[k], base);
    for (uint32_t r = 0; r < 8u; r++)
        if (tp->mesh_link[r]) tp_attach_link_copy(tp, tp->mesh_link[r], base);
    const uint64_t flag_regions = tp->n_slots *
        (tp->rank == 0 || tp->mesh ? (tp->world ? tp->world : 2u) - 1u : 1u);
    memset(tp->slab + tp->in_flags_off -
           (uint64_t)tp->peer_region * tp->n_slots * 8, 0, flag_regions * 8);
    memset(tp->slab + tp->token_off, 0, 16);
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active && !tp_attach_link_rdma(tp, err, errlen)) return 0;
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *peer = tp->peers[k];
        if (peer && peer->rdma_active && !tp_attach_link_rdma(peer, err, errlen)) return 0;
    }
    for (uint32_t r = 1; r < 8u; r++) {
        ds4_tp *link = tp->mesh_link[r];
        if (link && link->rdma_active && !tp_attach_link_rdma(link, err, errlen)) return 0;
    }
#endif
    (void)err; (void)errlen;
    return 1;
}

void ds4_tp_free(ds4_tp *tp) {
    if (!tp) return;
    ds4_tp_side_stop(tp);
    free(tp->native_batch.wide_items);
    free(tp->native_cache.wide_ids);
    free(tp->sched_buf);
    tp->sched_buf = NULL;
    for (uint32_t r = 0; r < 8u; r++) {
        if (tp->mesh_owned[r] && tp->mesh_fd[r] >= 0) close(tp->mesh_fd[r]);
        tp->mesh_fd[r] = -1;
        tp->mesh_owned[r] = false;
    }
#ifdef DS4_TP_HAVE_VERBS
    tp_rdma_close(tp);
#endif
    if (tp->control_fd >= 0) close(tp->control_fd);
    if (tp->data_fd >= 0) close(tp->data_fd);
    if (tp->side_lfd >= 0) close(tp->side_lfd);
    if (tp->reconnect_lfd >= 0) close(tp->reconnect_lfd);
    for (uint32_t r = 0; r < 8u; r++) {
        if (tp->pending_reconnect_ctrl[r] >= 0) close(tp->pending_reconnect_ctrl[r]);
        if (tp->pending_reconnect_data[r] >= 0) close(tp->pending_reconnect_data[r]);
        tp->pending_reconnect_ctrl[r] = -1;
        tp->pending_reconnect_data[r] = -1;
    }
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *peer = tp->peers[k];
        if (!peer) continue;
        if (peer->side_lfd >= 0) close(peer->side_lfd);
#ifdef DS4_TP_HAVE_VERBS
        tp_rdma_close(peer);
#endif
        if (peer->control_fd >= 0) close(peer->control_fd);
        if (peer->data_fd >= 0) close(peer->data_fd);
        free(peer);
    }
    free(tp->peers);
    tp->peers = NULL;
    tp->n_peers = 0;
    for (uint32_t r = 0; r < 8u; r++) {
        ds4_tp *link = tp->mesh_link[r];
        if (!link) continue;
        if (link->side_lfd >= 0) close(link->side_lfd);
#ifdef DS4_TP_HAVE_VERBS
        tp_rdma_close(link);
#endif
        if (link->control_fd >= 0) close(link->control_fd);
        if (link->data_fd >= 0) close(link->data_fd);
        free(link);
        tp->mesh_link[r] = NULL;
    }
    free(tp);
}

void ds4_tp_detach_slab(ds4_tp *tp) {
    if (!tp) return;
#ifdef DS4_TP_HAVE_VERBS
    tp_rdma_close(tp);
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        if (tp->peers[k]) tp_rdma_close(tp->peers[k]);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        if (tp->mesh_link[r]) tp_rdma_close(tp->mesh_link[r]);
    }
#endif
    tp->slab = NULL;
    tp->rdma_active = false;
    atomic_store_explicit(&tp->failed, true, memory_order_release);
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        if (tp->peers[k]) atomic_store_explicit(&tp->peers[k]->failed, true, memory_order_release);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        if (tp->mesh_link[r]) atomic_store_explicit(&tp->mesh_link[r]->failed, true, memory_order_release);
    }
}

int ds4_tp_rank(const ds4_tp *tp) { return tp->rank; }

int ds4_tp_set_gate_schedule(ds4_tp *tp, uint32_t start, uint32_t step,
                             uint32_t per_token,
                             const uint64_t mask[DS4_TP_GATE_MASK_WORDS],
                             char *err, size_t errlen) {
    if (!tp || tp->slab) {
        tp_set_err(err, errlen, "tp: a gate schedule is settled before the slab is attached");
        return 0;
    }
    const uint32_t count = tp_gate_mask_count(mask);
    if ((count != 0 && count != per_token) || !tp_gate_mask_fits(mask, tp->n_slots)) {
        tp_set_err(err, errlen, "tp: the settled gate schedule names %u slots for %u gates a token",
                   count, per_token);
        return 0;
    }
    tp->gate_slot_start = start;
    tp->gate_slot_step = step;
    tp->gates_per_token = per_token;
    memcpy(tp->gate_slot_mask, mask, sizeof(tp->gate_slot_mask));
    tp->has_select = tp_layout_has_select(tp);
    return 1;
}

bool ds4_tp_is_rdma(const ds4_tp *tp) {
    if (!tp) return false;
    if (!tp->rdma_active) return false;
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        const ds4_tp *peer = tp->peers[k];
        if (!peer || !peer->rdma_active) return false;
    }
    for (uint32_t r = 0; r < 8u; r++) {
        const ds4_tp *link = tp->mesh_link[r];
        if (link && !link->rdma_active) return false;
    }
    return true;
}

uint32_t ds4_tp_cables(const ds4_tp *tp) {
#ifdef DS4_TP_HAVE_VERBS
    return tp && tp->rdma_active ? tp->n_cables : 0u;
#else
    (void)tp;
    return 0u;
#endif
}

int ds4_tp_peer_rdma_ok(const ds4_tp *tp) {
    return tp ? tp->peer_rdma_ok : 0;
}

uint32_t ds4_tp_peer_ctx(const ds4_tp *tp) { return tp->peer_ctx; }
bool ds4_tp_failed(const ds4_tp *tp) {
    if (!tp) return false;
    if (atomic_load_explicit(&tp->failed, memory_order_acquire)) return true;
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        const ds4_tp *peer = tp->peers[k];
        if (peer && atomic_load_explicit(&peer->failed, memory_order_acquire))
            return true;
    }
    for (uint32_t r = 0; r < 8u; r++) {
        const ds4_tp *link = tp->mesh_link[r];
        if (link && atomic_load_explicit(&link->failed, memory_order_acquire))
            return true;
    }
    return false;
}
static atomic_bool g_tp_leader_carries_on;

void ds4_tp_set_leader_carries_on(bool on) {
    atomic_store_explicit(&g_tp_leader_carries_on, on, memory_order_release);
}

static void tp_set_batch_decode_active(ds4_tp *tp, bool active) {
    if (!tp) return;
    atomic_store_explicit(&tp->batch_decode_active, active, memory_order_release);
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *peer = tp->peers[k];
        if (peer) atomic_store_explicit(&peer->batch_decode_active, active, memory_order_release);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        ds4_tp *link = tp->mesh_link[r];
        if (link) atomic_store_explicit(&link->batch_decode_active, active, memory_order_release);
    }
}

static void tp_native_cache_invalidate(ds4_tp *tp) {
    if (!tp) return;
    tp->native_cache.staged = false;
    tp->native_cache.valid = false;
    tp->native_cache.count = 0;
}

void ds4_tp_mark_failed(ds4_tp *tp) {
    if (!tp) return;
    tp_set_batch_decode_active(tp, false);
    tp_native_cache_invalidate(tp);
    if (!atomic_exchange_explicit(&tp->failed, true, memory_order_acq_rel)) {
        const bool carries_on = tp->rank == 0 &&
            atomic_load_explicit(&g_tp_leader_carries_on, memory_order_acquire);
        ds4_log(stderr, DS4_LOG_ERROR,
                carries_on
                    ? "ds4-tp: the tensor-parallel world failed; the leader carries on alone as one machine\n"
                    : "ds4-tp: the tensor-parallel world failed; this run cannot answer again\n");
        if (!carries_on)
            ds4_status_failed("tp-world", "the tensor-parallel world failed");
    }
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *peer = tp->peers[k];
        if (peer) atomic_store_explicit(&peer->failed, true, memory_order_release);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        ds4_tp *link = tp->mesh_link[r];
        if (link) atomic_store_explicit(&link->failed, true, memory_order_release);
    }
}

static void tp_mark_failed_link(ds4_tp *tp, uint32_t k, const ds4_tp *link) {
    ds4_log(stderr, DS4_LOG_ERROR,
            "ds4-tp: worker link %u (rank %u) failed — whole world marked failed\n",
            k, k == 0 ? 1u : (unsigned)(link ? link->rank : 0u));
    ds4_tp_mark_failed(tp);
}

static ds4_tp *tp_leader_link(ds4_tp *tp, uint32_t k) {
    return k == 0 ? tp : tp->peers[k - 1];
}

static void tp_shutdown_link(const ds4_tp *link) {
    if (link->control_fd >= 0) shutdown(link->control_fd, SHUT_RDWR);
    if (link->data_fd >= 0) shutdown(link->data_fd, SHUT_RDWR);
}

void ds4_tp_abort_native_batch(ds4_tp *tp) {
    if (!tp) return;
    ds4_tp_mark_failed(tp);
    tp_shutdown_link(tp);
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        if (tp->peers[k]) tp_shutdown_link(tp->peers[k]);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        if (tp->mesh_link[r]) tp_shutdown_link(tp->mesh_link[r]);
    }
}

typedef struct {
    uint32_t magic;
    uint32_t live_mask;
    uint32_t tcp_fallback;
    uint32_t reset_qps;
} ds4_tp_reconf;

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t rank;
    uint32_t channel;
    uint32_t epoch;
    uint32_t token_set;
    uint8_t nonce[DS4_LINK_NONCE];
} ds4_tp_reconnect_hello;

static bool tp_tcp_fallback_enabled(void) {
    const char *env = getenv("DS4_TP_TCP_FALLBACK");
    return env && env[0] && strcmp(env, "0") != 0;
}

static void tp_socket_set_io_timeout(int fd, uint64_t ms) {
    struct timeval tv;
    tv.tv_sec = (time_t)(ms / 1000u);
    tv.tv_usec = (suseconds_t)((ms % 1000u) * 1000u);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

#ifdef DS4_TP_HAVE_VERBS
static bool tp_rdma_port_active_const(const ds4_tp *tp, uint32_t idx) {
    if (!tp || !tp->rdma_active || idx >= tp->n_cables) return false;
    const ds4_tp_rdma *r = tp_rdma_cable_cptr(tp, idx);
    if (!r || !r->ctx || !r->qp) return false;
    const char *drop = getenv("DS4_TEST_TP_DROP_CABLE");
    if (drop && drop[0] && (uint32_t)atoi(drop) == tp->cable_orig_idx[idx]) return false;
    struct ibv_port_attr pa = {0};
    if (r->api.query_port(r->ctx, 1, &pa) != 0) return false;
    return pa.state == IBV_PORT_ACTIVE;
}

static uint32_t tp_rdma_live_mask(const ds4_tp *tp) {
    if (!tp || !tp->rdma_active) return 0u;
    uint32_t mask = 0u;
    for (uint32_t k = 0; k < tp->n_cables && k < DS4_TP_MAX_CABLES; k++) {
        if (tp_rdma_port_active_const(tp, k)) mask |= 1u << k;
    }
    return mask;
}

static void tp_rdma_emit_cable_lost(const ds4_tp *tp, uint32_t orig_idx, const ds4_tp_rdma *r,
                                    const char *transport_now) {
    char event[384], mine[INET_ADDRSTRLEN] = "";
    const char *dev = (r && r->ctx && r->ctx->device && r->api.get_device_name)
        ? r->api.get_device_name(r->ctx->device) : "";
    if (r) {
        const uint8_t *g = r->gid.raw;
        if (g[12] || g[13] || g[14] || g[15])
            snprintf(mine, sizeof(mine), "%u.%u.%u.%u", g[12], g[13], g[14], g[15]);
    }
    ds4_json j;
    ds4_json_init(&j, event, sizeof(event), "link", "cable_lost");
    ds4_json_uint(&j, "rank", tp->self_rank);
    ds4_json_uint(&j, "peerRank", tp->peer_rank);
    ds4_json_uint(&j, "cable", orig_idx);
    if (dev && dev[0]) ds4_json_text(&j, "device", dev);
    if (mine[0]) ds4_json_text(&j, "mine", mine);
    ds4_json_text(&j, "why", "Cable disconnected.");
    if (transport_now && transport_now[0]) ds4_json_text(&j, "transport", transport_now);
    ds4_json_send(&j);
}

static bool tp_rdma_has_armed_recvs(const ds4_tp *tp) {
    if (!tp || !tp->rdma_active) return false;
    if (tp->rdma.block_active) return true;
    for (uint32_t k = 0; k < tp->n_cables && k < DS4_TP_MAX_CABLES; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        if (rk && (rk->recv_window_active || rk->block_active || rk->send_outstanding > 0))
            return true;
    }
    return false;
}

static bool tp_rdma_reconf_needs_reset(uint32_t mine_flags, uint32_t theirs_flags, bool retired) {
    const uint32_t both = mine_flags | theirs_flags;
    return (both & 1u) != 0u || (retired && (both & 2u) != 0u);
}

static int tp_rdma_retire_cables(ds4_tp *tp, uint32_t keep_mask, bool tcp_fallback) {
    if (!tp || !tp->rdma_active) return 1;
    const uint32_t old_n = tp->n_cables;
    uint32_t new_n = 0u;
    for (uint32_t k = 0; k < old_n; k++) {
        if (keep_mask & (1u << k)) new_n++;
    }
    if (new_n == old_n) return 1;
    const char *new_transport = (new_n == 0u && tcp_fallback) ? "tcp" : NULL;
    for (uint32_t k = 0; k < old_n; k++) {
        if (keep_mask & (1u << k)) continue;
        ds4_tp_rdma *r = tp_rdma_cable_ptr(tp, k);
        fprintf(stderr, "ds4-tp: rdma link rank %d -> rank %d: cable %u disconnected; retiring\n",
                tp->self_rank, tp->peer_rank, tp->cable_orig_idx[k]);
        tp_rdma_emit_cable_lost(tp, tp->cable_orig_idx[k], r, new_transport);
        tp_rdma_close_cable(r);
    }
    if (new_n == 0u) {
        tp->n_cables = 0u;
        if (!tcp_fallback) return 0;
        tp->rdma_active = false;
        fprintf(stderr, "ds4-tp: rdma link rank %d -> rank %d: all RDMA cables lost; falling back to TCP\n",
                tp->self_rank, tp->peer_rank);
        return 1;
    }
    uint32_t dst = 0u;
    for (uint32_t src = 0; src < old_n; src++) {
        if (!(keep_mask & (1u << src))) continue;
        if (dst != src) {
            ds4_tp_rdma *d = tp_rdma_cable_ptr(tp, dst);
            ds4_tp_rdma *s = tp_rdma_cable_ptr(tp, src);
            if (s->post_lock_ready) {
                pthread_mutex_destroy(&s->post_lock);
                s->post_lock_ready = false;
            }
            if (d->post_lock_ready) {
                pthread_mutex_destroy(&d->post_lock);
                d->post_lock_ready = false;
            }
            *d = *s;
            memset(s, 0, sizeof(*s));
            pthread_mutex_init(&d->post_lock, NULL);
            d->post_lock_ready = true;
            d->recv_window_active = false;
            tp_rdma_reset_rolling_state(d);
            d->recv_done = 0;
            d->send_outstanding = 0;
            tp->cable_peer_addr[dst] = tp->cable_peer_addr[src];
            tp->cable_orig_idx[dst] = tp->cable_orig_idx[src];
            tp->cable_bytes[dst] = tp->cable_bytes[src];
            tp->cable_peer_addr[src] = 0;
            tp->cable_bytes[src] = 0;
        }
        dst++;
    }
    tp->n_cables = new_n;
    for (uint32_t k = 0; k < new_n; k++)
        tp_rdma_reset_block_cable(tp_rdma_cable_ptr(tp, k));
    fprintf(stderr, "ds4-tp: rdma link rank %d -> rank %d: continuing on %u surviving cable%s\n",
            tp->self_rank, tp->peer_rank, tp->n_cables, tp->n_cables == 1u ? "" : "s");
    return 1;
}

static int tp_rdma_reset_surviving_qps(ds4_tp *tp) {
    if (!tp || !tp->rdma_active || !tp->slab || tp->n_cables == 0u) return 1;
    uint8_t *saved_send = malloc(DS4_TP_RDMA_MAX_MSG);
    uint8_t *saved_recv = malloc(DS4_TP_RDMA_MAX_MSG);
    if (!saved_send || !saved_recv) {
        free(saved_send);
        free(saved_recv);
        return 0;
    }
    memcpy(saved_send, tp->slab + tp->batch_out_off, DS4_TP_RDMA_MAX_MSG);
    memcpy(saved_recv, tp->slab + tp->batch_in_off, DS4_TP_RDMA_MAX_MSG);
    char err[256] = "";
    int ok = 1;
    tp_socket_set_io_timeout(tp->control_fd, 5000);
    for (uint32_t k = 0; ok && k < tp->n_cables; k++) {
        ds4_tp_rdma *r = tp_rdma_cable_ptr(tp, k);
        r->setup_attempt++;
        r->recv_window_active = false;
        tp_rdma_reset_rolling_state(r);
        if (!tp_rdma_recreate_qp(tp, r, err, sizeof(err)) ||
            !tp_rdma_register_and_exchange(tp, r, err, sizeof(err))) {
            fprintf(stderr, "ds4-tp: cable %u QP recovery failed: %s\n", k, err);
            ok = 0;
        }
    }
    tp_socket_set_io_timeout(tp->control_fd, 0);
    memcpy(tp->slab + tp->batch_out_off, saved_send, DS4_TP_RDMA_MAX_MSG);
    memcpy(tp->slab + tp->batch_in_off, saved_recv, DS4_TP_RDMA_MAX_MSG);
    free(saved_send);
    free(saved_recv);
    return ok;
}
#endif

static bool tp_link_can_rehome(const ds4_tp *link) {
    if (!link) return false;
    if (!link->rdma_active) return true;
#ifdef DS4_TP_HAVE_VERBS
    if (link->n_cables > 1u || tp_tcp_fallback_enabled()) return true;
    return tp_rdma_live_mask(link) != 0u;
#else
    return true;
#endif
}

static int tp_link_rehome_leader(ds4_tp *root, ds4_tp *link) {
    const int lfd = root ? root->reconnect_lfd : -1;
    if (lfd < 0 || !link || link->peer_rank < 1 || link->peer_rank >= 8) return 0;
    if (tp_stop_requested(root) || tp_stop_requested(link)) return 0;
    const uint32_t world = root->world ? root->world : 2u;
    int new_ctrl = root->pending_reconnect_ctrl[link->peer_rank];
    int new_data = root->pending_reconnect_data[link->peer_rank];
    root->pending_reconnect_ctrl[link->peer_rank] = -1;
    root->pending_reconnect_data[link->peer_rank] = -1;
    uint8_t tok[32];
    const uint32_t my_token_set = ds4_link_token(tok) == 1 ? 1u : 0u;
    memset(tok, 0, sizeof(tok));
    const double deadline = tp_now_sec() + 16.0;
    char err[256] = "";
    while ((new_ctrl < 0 || new_data < 0) && tp_now_sec() < deadline &&
           !tp_stop_requested(root) && !tp_stop_requested(link)) {
        const int fd = tp_accept_within_ms(lfd, 200);
        if (fd < 0) continue;
        tp_socket_set_io_timeout(fd, 3000);
        ds4_tp_reconnect_hello theirs;
        if (!tp_read_full(fd, &theirs, sizeof(theirs)) ||
            theirs.magic != DS4_TP_MAGIC ||
            theirs.type != DS4_TP_FRAME_RECONNECT ||
            theirs.rank < 1u || theirs.rank >= world || theirs.rank >= 8u ||
            theirs.channel > 1u) {
            close(fd);
            continue;
        }
        ds4_tp_reconnect_hello mine = {
            .magic = DS4_TP_MAGIC,
            .type = DS4_TP_FRAME_RECONNECT,
            .rank = 0u,
            .channel = theirs.channel,
            .epoch = ++root->reconnect_epoch,
            .token_set = my_token_set,
        };
        ds4_link_nonce(mine.nonce);
        if (!tp_write_full(fd, &mine, sizeof(mine)) ||
            !ds4_link_prove(fd, "ds4 tp reconnect v1", "tp reconnect",
                            mine.token_set, theirs.token_set,
                            0u, theirs.rank, mine.nonce, theirs.nonce,
                            err, sizeof(err))) {
            if (err[0]) fprintf(stderr, "ds4-tp: reconnect rejected: %s\n", err);
            close(fd);
            continue;
        }
        tp_socket_set_io_timeout(fd, 0);
        tp_socket_tune(fd);
        if (theirs.channel == 1u) tp_socket_set_gate_timeout(fd, link->gate_timeout_ms);
        if (theirs.rank == (uint32_t)link->peer_rank) {
            if (theirs.channel == 0u) {
                if (new_ctrl >= 0) close(new_ctrl);
                new_ctrl = fd;
            } else {
                if (new_data >= 0) close(new_data);
                new_data = fd;
            }
        } else if (theirs.channel == 0u) {
            if (root->pending_reconnect_ctrl[theirs.rank] >= 0)
                close(root->pending_reconnect_ctrl[theirs.rank]);
            root->pending_reconnect_ctrl[theirs.rank] = fd;
        } else {
            if (root->pending_reconnect_data[theirs.rank] >= 0)
                close(root->pending_reconnect_data[theirs.rank]);
            root->pending_reconnect_data[theirs.rank] = fd;
        }
    }
    if (new_ctrl < 0 || new_data < 0) {
        if (new_ctrl >= 0) close(new_ctrl);
        if (new_data >= 0) close(new_data);
        return 0;
    }
    if (link->control_fd >= 0) close(link->control_fd);
    if (link->data_fd >= 0) close(link->data_fd);
    link->control_fd = new_ctrl;
    link->data_fd = new_data;
    if (root && root->mesh && link->peer_rank >= 0 && link->peer_rank < 8 &&
        !root->mesh_owned[link->peer_rank])
        root->mesh_fd[link->peer_rank] = new_data;
    fprintf(stderr, "ds4-tp: link rank %d -> rank %d re-homed control/data sockets\n",
            link->self_rank, link->peer_rank);
    return 1;
}

static int tp_link_rehome_worker(ds4_tp *tp) {
    if (!tp || tp->opt.role != DS4_TP_WORKER || !tp->opt.leader_host || !tp->opt.leader_host[0])
        return 0;
    uint8_t tok[32];
    const uint32_t my_token_set = ds4_link_token(tok) == 1 ? 1u : 0u;
    memset(tok, 0, sizeof(tok));
    const double deadline = tp_now_sec() + 16.0;
    int fds[2] = { -1, -1 };
    char err[256] = "";
    while (tp_now_sec() < deadline) {
        bool ok = true;
        for (uint32_t ch = 0; ch < 2u; ch++) {
            const double remain = deadline - tp_now_sec();
            if (remain <= 0.0) { ok = false; break; }
            int fd = tp_dial(tp->opt.leader_host, tp->opt.leader_port,
                             remain < 4.0 ? remain : 4.0,
                             tp->rdma_ifaces, tp->opt.said_as, err, sizeof(err));
            if (fd < 0) { ok = false; break; }
            tp_socket_set_io_timeout(fd, 3000);
            ds4_tp_reconnect_hello mine = {
                .magic = DS4_TP_MAGIC,
                .type = DS4_TP_FRAME_RECONNECT,
                .rank = (uint32_t)tp->rank,
                .channel = ch,
                .epoch = ++tp->reconnect_epoch,
                .token_set = my_token_set,
            };
            ds4_link_nonce(mine.nonce);
            ds4_tp_reconnect_hello theirs;
            if (!tp_write_full(fd, &mine, sizeof(mine)) ||
                !tp_read_full(fd, &theirs, sizeof(theirs)) ||
                theirs.magic != DS4_TP_MAGIC ||
                theirs.type != DS4_TP_FRAME_RECONNECT ||
                theirs.rank != 0u ||
                theirs.channel != ch ||
                !ds4_link_prove(fd, "ds4 tp reconnect v1", "tp reconnect",
                                mine.token_set, theirs.token_set,
                                (uint32_t)tp->rank, 0u, mine.nonce, theirs.nonce,
                                err, sizeof(err))) {
                close(fd);
                ok = false;
                break;
            }
            tp_socket_set_io_timeout(fd, 0);
            tp_socket_tune(fd);
            if (ch == 1u) tp_socket_set_gate_timeout(fd, tp->gate_timeout_ms);
            fds[ch] = fd;
        }
        if (ok) {
            if (tp->control_fd >= 0) close(tp->control_fd);
            if (tp->data_fd >= 0) close(tp->data_fd);
            tp->control_fd = fds[0];
            tp->data_fd = fds[1];
            if (tp->mesh && !tp->mesh_owned[0]) tp->mesh_fd[0] = fds[1];
            fprintf(stderr, "ds4-tp: worker rank %d re-homed control/data sockets to leader\n", tp->rank);
            return 1;
        }
        for (uint32_t ch = 0; ch < 2u; ch++) {
            if (fds[ch] >= 0) { close(fds[ch]); fds[ch] = -1; }
        }
        usleep(200000);
    }
    return 0;
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_link_rehome(ds4_tp *link) {
    if (!link || (link->self_rank > 0 && link->peer_rank > 0)) return 0;
    if (link->opt.role == DS4_TP_WORKER) return tp_link_rehome_worker(link);
    return tp_link_rehome_leader(link->root ? link->root : link, link);
}

static int tp_rdma_recover_link(ds4_tp *link, bool reset_qps) {
    if (!link || !link->rdma_active) return 0;
    if (!tp_link_can_rehome(link)) return 0;
    const bool had_armed = tp_rdma_has_armed_recvs(link);
    ds4_tp_reconf mine = {
        .magic = DS4_TP_MAGIC,
        .live_mask = tp_rdma_live_mask(link),
        .tcp_fallback = tp_tcp_fallback_enabled() ? 1u : 0u,
        .reset_qps = (reset_qps ? 1u : 0u) | (had_armed ? 2u : 0u),
    };
    ds4_tp_reconf theirs = {0};
    int exchanged = 0;
    for (int attempt = 0; attempt < 2 && !exchanged; attempt++) {
        tp_socket_set_io_timeout(link->control_fd, 3000);
        uint32_t type = 0, bytes = 0;
        if (tp_send_frame(link->control_fd, DS4_TP_FRAME_LINK_RECONF, &mine, sizeof(mine)) &&
            tp_read_frame_header(link->control_fd, &type, &bytes) &&
            type == DS4_TP_FRAME_LINK_RECONF && bytes == sizeof(theirs) &&
            tp_read_full(link->control_fd, &theirs, sizeof(theirs)) &&
            theirs.magic == DS4_TP_MAGIC) {
            exchanged = 1;
        }
        tp_socket_set_io_timeout(link->control_fd, 0);
        if (!exchanged && tp_peer_closed_eof(link)) return 0;
        if (!exchanged && attempt == 0 && !tp_link_rehome(link)) return 0;
    }
    if (!exchanged) return 0;
    const uint32_t full_mask = link->n_cables >= 32u ? ~0u : ((1u << link->n_cables) - 1u);
    const uint32_t agreed = mine.live_mask & theirs.live_mask;
    const bool retired = agreed != full_mask;
    const bool use_tcp = mine.tcp_fallback != 0u && theirs.tcp_fallback != 0u;
    if (!tp_rdma_retire_cables(link, agreed, use_tcp)) return 0;
    const bool do_reset = tp_rdma_reconf_needs_reset(mine.reset_qps, theirs.reset_qps, retired);
    if (retired || do_reset) {
        ds4_tp *root = link->root ? link->root : link;
        root->native_batch.count = 0;
        root->native_batch.cached_step = false;
        tp_native_cache_invalidate(root);
    }
    if (link->rdma_active && do_reset) {
        if (!tp_rdma_reset_surviving_qps(link)) return 0;
    }
    return 1;
}
#endif

int ds4_tp_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (gate == DS4_TP_GATE_SELECT && !tp->select_is_allreduce) return ds4_tp_gate_select(tp, layer, gate, seq);
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) {
        if (tp_rdma_gate_exchange(tp, layer, gate, seq)) return 1;
        if (!tp_peer_closed_eof(tp) &&
            (tp->n_cables > 1u || tp_tcp_fallback_enabled()) && tp_rdma_recover_link(tp, true)) {
            if (tp->rdma_active) return tp_rdma_gate_exchange(tp, layer, gate, seq);
        } else {
            return 0;
        }
    }
#endif
    ds4_tp_gate_header h = { DS4_TP_MAGIC, (uint16_t)layer, (uint16_t)gate, seq };
    ds4_tp_gate_header ph;
    if (!tp_tcp_exchange(tp, &h, &ph,
            tp->slab + ds4_tp_slab_out_offset(tp, layer, gate),
            tp->slab + ds4_tp_slab_in_offset(tp, layer, gate), ds4_tp_gate_row_bytes(tp, gate))) return 0;
    if (ph.magic != DS4_TP_MAGIC || ph.layer != layer || ph.gate != gate || ph.seq != seq) {
        fprintf(stderr, "ds4-tp: gate desync: got l=%u g=%u seq=%llu, want l=%u g=%u seq=%llu\n",
                ph.layer, ph.gate, (unsigned long long)ph.seq,
                layer, gate, (unsigned long long)seq);
        return 0;
    }
    return 1;
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_batch_block_begin_rdma_rows(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                          const uint32_t *slot_rows, uint32_t n_slots,
                                          uint32_t rows_form) {
    ds4_tp_rdma *r = &tp->rdma;
    const bool explicit_open = r->block_active && !r->block_rolling && !r->block_idle;
    if (rows == 0 || rows > DS4_TP_BATCH_MAX_ROWS || n_slots == 0 || explicit_open ||
        n_slots > tp->n_slots) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: %u rows, %u of %u gates, "
                        "%s%s\n", rows, n_slots, tp->n_slots,
                        explicit_open ? "a window is already open" : "the row or gate count",
                        n_slots > tp->n_slots ? " (more gates than the hello registered)" : "");
        return 0;
    }
    for (uint32_t i = 0; i < n_slots; i++) {
        if (slots[i] >= tp->n_slots) {
            fprintf(stderr, "ds4-tp: a verify window's gate %u is past the %u the hello registered\n",
                    slots[i], tp->n_slots);
            return 0;
        }
        if (slot_rows && (slot_rows[i] == 0 || slot_rows[i] > DS4_TP_BATCH_MAX_ROWS)) {
            fprintf(stderr, "ds4-tp: a verify window's gate %u asks for %u rows\n",
                    slots[i], slot_rows[i]);
            return 0;
        }
    }
    bool any_stripe = false;
    if (rows_form == DS4_TP_BLOCK_WHOLE_ROWS) {
        for (uint32_t i = 0; i < n_slots; i++) {
            const uint32_t sr = slot_rows ? slot_rows[i] : rows;
            if (sr * ds4_tp_gate_row_bytes(tp, slots[i]) >= DS4_TP_STRIPE_MIN_BYTES) {
                any_stripe = true;
                break;
            }
        }
    }
    const uint32_t nc = any_stripe ? tp_rdma_batch_stripe_cables(tp) : 1u;
    const uint32_t epoch = ds4_tp_split_epoch(tp);
    const bool want_persist = tp_rdma_persist_block_enabled() &&
        atomic_load_explicit(&tp->batch_decode_active, memory_order_acquire) &&
        n_slots >= 2u && slots[0] != slots[n_slots - 1u];
    if (r->block_active && !r->block_rolling && r->block_idle) {
        const uint32_t armed_nc = r->block_cables > 1u ? r->block_cables : 1u;
        const bool slots_match = r->block_layers == n_slots && r->block_slots &&
            memcmp(r->block_slots, slots, (size_t)n_slots * sizeof(*slots)) == 0;
        const bool srows_match = r->block_has_slot_rows == (slot_rows != NULL) &&
            (!slot_rows || (r->block_slot_rows &&
             memcmp(r->block_slot_rows, slot_rows, (size_t)n_slots * sizeof(*slot_rows)) == 0));
        if (r->block_rows == rows && r->block_rows_form == rows_form &&
            r->block_epoch == epoch && armed_nc == nc && r->block_posted == 1u &&
            slots_match && srows_match) {
            r->block_idle = false;
            r->block_persist = want_persist;
            r->block_sent = 0;
            r->block_current_rows = 0;
            r->block_range_sent = 0;
            return 1;
        }
        if (!tp_rdma_drain_persist_block_window(tp)) {
            fprintf(stderr, "ds4-tp: a verify window cannot arm: the previous batch RDMA window did not drain\n");
            return 0;
        }
    }
    if (r->block_slots_cap < n_slots) {
        uint32_t *grown = realloc(r->block_slots, (size_t)n_slots * sizeof(*grown));
        if (!grown) return 0;
        r->block_slots = grown;
        r->block_slots_cap = n_slots;
    }
    if (slot_rows && r->block_slot_rows_cap < n_slots) {
        uint32_t *grown = realloc(r->block_slot_rows, (size_t)n_slots * sizeof(*grown));
        if (!grown) return 0;
        r->block_slot_rows = grown;
        r->block_slot_rows_cap = n_slots;
    }
    if (!tp_rdma_drain_batch_windows(tp)) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: the batch RDMA window did not drain\n");
        return 0;
    }
    if (!tp_rdma_drain_decode_window(tp)) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: the decode window did not drain\n");
        return 0;
    }
    tp_rdma_lock_cables(tp, nc);
    for (uint32_t k = 0; k < nc; k++) tp_rdma_reset_block_cable(tp_rdma_cable_ptr(tp, k));
    memcpy(r->block_slots, slots, (size_t)n_slots * sizeof(*slots));
    r->block_has_slot_rows = slot_rows != NULL;
    if (slot_rows) memcpy(r->block_slot_rows, slot_rows, (size_t)n_slots * sizeof(*slot_rows));
    r->block_active = true;
    r->block_rolling = false;
    r->block_persist = want_persist;
    r->block_idle = false;
    r->block_epoch = epoch;
    r->block_cables = nc;
    r->block_rows = rows;
    r->block_rows_form = rows_form;
    r->block_layers = n_slots;
    const int ok = tp_rdma_block_post_index(tp, 0);
    if (!ok) tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    if (!ok) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: its first receive was not posted\n");
        return 0;
    }
    if (!tp_rdma_verify_window_barrier(tp, rows, slots, n_slots)) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: the barrier with the peer failed\n");
        tp_rdma_lock_cables(tp, nc);
        tp_rdma_reset_block_all(tp);
        tp_rdma_unlock_cables(tp, nc);
        return 0;
    }
    if (getenv("DS4_TP_BIG_GATE_DEBUG")) {
        const uint32_t srows0 = tp_rdma_block_rows_at(r, 0);
        fprintf(stderr, "ds4-tp: verify window armed: %u rows x %u gates from slot %u, "
                        "%u messages for the first gate (%u cable%s%s)\n",
                rows, n_slots, slots[0],
                tp_rdma_block_messages(tp_rdma_block_wire_for(tp, slots[0], srows0), srows0),
                nc, nc == 1u ? "" : "s", want_persist ? ", persist" : "");
    }
    {
        static int said;
        if (!said) {
            said = 1;
            fprintf(stderr, "ds4-tp: rank %d armed a verify window at window %u (%u of them bulk)\n",
                    tp->rank, __atomic_load_n(&g_window_count, __ATOMIC_RELAXED),
                    __atomic_load_n(&g_bulk_count, __ATOMIC_RELAXED));
        }
    }
    return 1;
}

static int __attribute__((unused)) tp_batch_block_begin_rdma(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                                             uint32_t n_slots, uint32_t rows_form) {
    return tp_batch_block_begin_rdma_rows(tp, rows, slots, NULL, n_slots, rows_form);
}
#endif

static int tp_batch_block_begin_links(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                      const uint32_t *slot_rows, uint32_t n_slots,
                                      uint32_t rows_form);

int ds4_tp_batch_block_begin_slot_rows(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                       const uint32_t *slot_rows, uint32_t n_slots,
                                       uint32_t rows_form) {
    if (!tp) return 0;
    if (ds4_tp_failed(tp)) {
        fprintf(stderr, "ds4-tp: a verify window cannot arm: the tensor-parallel world "
                        "has already failed\n");
        return 0;
    }
    if (tp_batch_block_begin_links(tp, rows, slots, slot_rows, n_slots, rows_form)) return 1;
    ds4_tp_mark_failed(tp);
    return 0;
}

int ds4_tp_batch_block_begin(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                             uint32_t n_slots, uint32_t rows_form) {
    return ds4_tp_batch_block_begin_slot_rows(tp, rows, slots, NULL, n_slots, rows_form);
}

static int tp_batch_block_begin_links(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                      const uint32_t *slot_rows, uint32_t n_slots,
                                      uint32_t rows_form) {
#ifdef DS4_TP_HAVE_VERBS
    const uint32_t world = ds4_tp_world(tp);
    if (tp->mesh) {
        if (tp->sched_kind != DS4_TP_SCHED_MESH) return 1;
        if (getenv("DS4_TP_DISABLE_VERIFY_WINDOW")) return 1;
        uint32_t kept[DS4_TP_GATE_MASK_WORDS * 64u];
        uint32_t kept_rows[DS4_TP_GATE_MASK_WORDS * 64u];
        if (n_slots > DS4_TP_GATE_MASK_WORDS * 64u) return 0;
        int ok = 1;
        for (uint32_t p = 0; p < world && ok; p++) {
            if (p == (uint32_t)tp->rank) continue;
            ds4_tp *link = tp_mesh_link_to(tp, p);
            if (!link || !link->rdma_active || !tp_rdma_big_gate_capable(link)) continue;
            uint32_t nk = 0;
            for (uint32_t i = 0; i < n_slots; i++)
                if (tp_link_carries(link, slots[i] % DS4_TP_GATES_PER_LAYER)) {
                    kept[nk] = slots[i];
                    if (slot_rows) kept_rows[nk] = slot_rows[i];
                    nk++;
                }
            if (nk == 0) continue;
            if (!tp_batch_block_begin_rdma_rows(link, rows, kept, slot_rows ? kept_rows : NULL,
                                                nk, rows_form)) {
                fprintf(stderr, "ds4-tp: mesh verify window cannot arm the link from rank %d to rank %u\n",
                        tp->rank, p);
                ok = 0;
            }
        }
        return ok;
    }
    if (!tp->rdma_active || !tp_rdma_big_gate_capable(tp)) return 1;
    if (getenv("DS4_TP_DISABLE_VERIFY_WINDOW")) return 1;
    return tp_batch_block_begin_rdma_rows(tp, rows, slots, slot_rows, n_slots, rows_form);
#else
    (void)tp; (void)rows; (void)slots; (void)slot_rows; (void)n_slots; (void)rows_form;
    return 1;
#endif
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_batch_block_end_rdma(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active) return 1;
    if (r->block_rolling) return tp_rdma_drain_rolling_batch_window(tp);
    if (r->block_idle) return tp_rdma_drain_persist_block_window(tp);
    const uint32_t nc = r->block_cables > 1u ? r->block_cables : 1u;
    if (r->block_sent != r->block_layers) {
        fprintf(stderr, "ds4-tp: a verify window was closed with %u of its %u gates sent by this rank; "
                        "its forward stopped before the last gate, or the window was closed before the command "
                        "batch carrying its gates had completed\n",
                r->block_sent, r->block_layers);
        tp_rdma_lock_cables(tp, nc);
        tp_rdma_reset_block_all(tp);
        tp_rdma_unlock_cables(tp, nc);
        return 0;
    }
    uint64_t want[DS4_TP_MAX_CABLES] = {0};
    for (uint32_t k = 0; k < nc; k++) {
        const ds4_tp_rdma *rk = tp_rdma_cable_cptr(tp, k);
        want[k] = rk->block_posted_messages - (r->block_persist ? rk->block_last_messages : 0u);
    }
    int ok = 1;
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (ok) {
        bool done = true;
        for (uint32_t k = 0; k < nc; k++) {
            ds4_tp_rdma *rk = tp_rdma_cable_ptr(tp, k);
            if (rk->block_recv_done < want[k] || rk->send_outstanding > 0) {
                done = false;
                if (ds4_tp_failed(tp) || !tp_rdma_drain_cable_cq(rk)) { ok = 0; break; }
            }
        }
        if (!ok || done) break;
        ++peer_poll;
        if ((peer_poll & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: verify-block end: peer disconnected\n");
            ok = 0;
        } else if ((peer_poll & 0x3fu) == 0) {
            const double now = tp_now_sec();
            if (deadline == 0.0) deadline = now + (double)wait_ms / 1000.0;
            else if (now > deadline) {
                fprintf(stderr, "ds4-tp: verify-block end: %llu/%llu messages received, %u sends pending, waited %llu ms\n",
                        (unsigned long long)r->block_recv_done, (unsigned long long)want[0],
                        r->send_outstanding, (unsigned long long)wait_ms);
                ok = 0;
            }
        }
    }
    if (getenv("DS4_TP_BIG_GATE_DEBUG"))
        fprintf(stderr, "ds4-tp: verify window closed: %llu/%llu messages, ok=%d%s\n",
                (unsigned long long)r->block_recv_done, (unsigned long long)want[0], ok,
                (ok && r->block_persist) ? " (kept idle)" : "");
    if (ok && r->block_persist && r->block_posted == 1u) {
        r->block_idle = true;
        r->block_sent = 0;
        r->block_current_rows = 0;
        r->block_range_sent = 0;
        return 1;
    }
    tp_rdma_lock_cables(tp, nc);
    tp_rdma_reset_block_all(tp);
    tp_rdma_unlock_cables(tp, nc);
    return ok;
}
#endif

int ds4_tp_batch_block_end(ds4_tp *tp) {
    if (!tp || ds4_tp_failed(tp)) return 0;
#ifdef DS4_TP_HAVE_VERBS
    if (!tp_batch_block_end_rdma(tp)) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *p = tp->peers[k];
        if (!p || !p->rdma_active || !p->rdma.block_active) continue;
        if (!tp_batch_block_end_rdma(p)) {
            tp_mark_failed_link(tp, k + 1u, p);
            return 0;
        }
    }
    for (uint32_t r = 1; r < 8u; r++) {
        ds4_tp *p = tp->mesh_link[r];
        if (!p || !p->rdma_active || !p->rdma.block_active) continue;
        if (!tp_batch_block_end_rdma(p)) {
            fprintf(stderr, "ds4-tp: mesh link rank %d -> rank %d failed closing a verify window\n",
                    p->self_rank, p->peer_rank);
            ds4_tp_mark_failed(tp);
            return 0;
        }
    }
    return 1;
#else
    (void)tp;
    return 1;
#endif
}

int ds4_tp_batch_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t rows,
                               uint64_t seq) {
    return ds4_tp_batch_gate_exchange_rows(tp, layer, 0, rows, seq);
}

int ds4_tp_batch_gate_exchange_rows(ds4_tp *tp, uint32_t layer, uint32_t row0,
                                    uint32_t rows, uint64_t seq) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (tp->data_fd < 0 || layer >= tp->n_slots || !ds4_tp_batch_range_fits(row0, rows)) return 0;
    const uint64_t row_bytes = ds4_tp_gate_row_bytes(tp, layer);
    const uint64_t bytes = rows * row_bytes, off = row0 * row_bytes;
    const uint16_t field = (uint16_t)(rows | (row0 << 8));
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active && tp->rdma.block_active && !tp->rdma.block_rolling && !tp->rdma.block_idle)
        return tp_rdma_block_gate_exchange_rows(tp, layer, row0, rows);
    if (tp_rdma_rolling_batch_wanted(tp, rows, bytes)) {
        const void *src = tp->slab + ds4_tp_slab_batch_out_offset(tp, layer) + off;
        void *dst = tp->slab + ds4_tp_slab_batch_in_offset(tp, layer) + off;
        return tp_rdma_rolling_batch_send(tp, layer, row0, rows, src, bytes) &&
               tp_rdma_rolling_batch_wait(tp, layer, row0, rows, dst, bytes);
    }
#endif
    const uint64_t lseq = ++tp->link_seq;
    ds4_tp_gate_header h = { DS4_TP_BATCH_MAGIC, (uint16_t)layer, field, lseq };
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active && tp_rdma_big_gate_capable(tp)) {
        static bool warned_unblocked;
        if (rows > 1u && tp_slot_in_decode_schedule(tp, layer) &&
            !warned_unblocked && !getenv("DS4_TP_DISABLE_VERIFY_WINDOW")) {
            warned_unblocked = true;
            fprintf(stderr, "ds4-tp: rank %d ran a multi-row RDMA gate (%u rows, slot %u) without an armed verify window\n",
                    tp->rank, rows, layer);
        }
        if (!tp_write_full(tp->data_fd, &h, sizeof(h))) return 0;
        ds4_tp_gate_header ph;
        if (!tp_read_full(tp->data_fd, &ph, sizeof(ph))) return 0;
        if (ph.magic != DS4_TP_BATCH_MAGIC || ph.layer != layer ||
            ph.gate != field || ph.seq != lseq) {
            fprintf(stderr,
                    "ds4-tp: batch gate desync: got l=%u rows=%u..%u seq=%llu, "
                    "want l=%u rows=%u..%u seq=%llu (this rank's gate %llu)\n",
                    ph.layer, ph.gate >> 8, (ph.gate >> 8) + (ph.gate & 0xffu),
                    (unsigned long long)ph.seq, layer, row0, row0 + rows,
                    (unsigned long long)lseq, (unsigned long long)seq);
            return 0;
        }
        if (!tp_rdma_drain_decode_window(tp)) return 0;
        if (!tp_rdma_drain_batch_windows(tp)) return 0;
        return tp_rdma_big_gate_exchange(
                tp,
                tp->slab + ds4_tp_slab_batch_out_offset(tp, layer) + off,
                tp->slab + ds4_tp_slab_batch_in_offset(tp, layer) + off,
                bytes);
    }
#endif
    ds4_tp_gate_header ph;
    if (!tp_tcp_exchange(tp, &h, &ph,
            tp->slab + ds4_tp_slab_batch_out_offset(tp, layer) + off,
            tp->slab + ds4_tp_slab_batch_in_offset(tp, layer) + off, bytes)) return 0;
    if (ph.magic != DS4_TP_BATCH_MAGIC || ph.layer != layer ||
        ph.gate != field || ph.seq != lseq) {
        fprintf(stderr,
                "ds4-tp: batch gate desync: got l=%u rows=%u..%u seq=%llu, "
                "want l=%u rows=%u..%u seq=%llu (this rank's gate %llu)\n",
                ph.layer, ph.gate >> 8, (ph.gate >> 8) + (ph.gate & 0xffu),
                (unsigned long long)ph.seq, layer, row0, row0 + rows,
                (unsigned long long)lseq, (unsigned long long)seq);
        return 0;
    }
    return 1;
}

int ds4_tp_big_gate_exchange(ds4_tp *tp, uint32_t layer, uint64_t seq,
                             const void *out, void *in, uint64_t bytes) {
    return ds4_tp_big_gate_exchange_sizes(tp, layer, seq, out, bytes, in, bytes);
}

int ds4_tp_big_gate_exchange_sizes(ds4_tp *tp, uint32_t layer, uint64_t seq,
                                   const void *out, uint64_t bytes,
                                   void *in, uint64_t in_bytes) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (tp->data_fd < 0 || (bytes && !out) || (in_bytes && !in) || (bytes == 0 && in_bytes == 0)) return 0;
#ifdef DS4_TP_HAVE_VERBS
    static int dbg = -1;
    if (dbg < 0) dbg = getenv("DS4_TP_BIG_GATE_DEBUG") != NULL;
    const double t_start = dbg ? tp_now_sec() : 0.0;
#endif
    const uint64_t wait_ms = tp_big_gate_wait_ms(tp);
    if (!tp_socket_set_gate_timeout(tp->data_fd, wait_ms)) return 0;
    const uint64_t lseq = ++tp->link_seq;
    ds4_tp_gate_header h = { DS4_TP_BATCH_MAGIC, (uint16_t)layer, 0xB16u, lseq };
    ds4_tp_gate_header ph;
    const bool header_ok = tp_write_full(tp->data_fd, &h, sizeof(h)) &&
        tp_read_full(tp->data_fd, &ph, sizeof(ph));
    if (!header_ok)
        fprintf(stderr, "ds4-tp: big gate header exchange failed or peer closed (layer %u seq %llu, waited %llu ms): %s\n",
                layer, (unsigned long long)seq, (unsigned long long)wait_ms, strerror(errno));
    const bool timeout_restored = tp_socket_set_gate_timeout(tp->data_fd, tp->gate_timeout_ms);
    if (!header_ok || !timeout_restored) return 0;
#ifdef DS4_TP_HAVE_VERBS
    const double t_hs = dbg ? tp_now_sec() : 0.0;
#endif
    if (ph.magic != DS4_TP_BATCH_MAGIC || ph.layer != layer ||
        ph.gate != 0xB16u || ph.seq != lseq) {
        fprintf(stderr,
                "ds4-tp: big gate desync: got l=%u tag=%x seq=%llu, want l=%u seq=%llu "
                "(this rank's gate %llu)\n",
                ph.layer, ph.gate, (unsigned long long)ph.seq,
                layer, (unsigned long long)lseq, (unsigned long long)seq);
        return 0;
    }
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active && tp_rdma_big_gate_capable(tp)) {
        if (!tp_rdma_drain_decode_window(tp) || !tp_rdma_drain_batch_windows(tp)) {
            if (tp_peer_closed_eof(tp) ||
                !(tp->n_cables > 1u || tp_tcp_fallback_enabled()) || !tp_rdma_recover_link(tp, true))
                return 0;
        }
        if (tp->rdma_active) {
            int ok = tp_rdma_big_gate_exchange_sizes(tp, out, bytes, in, in_bytes);
            if (!ok && !tp_peer_closed_eof(tp) &&
                (tp->n_cables > 1u || tp_tcp_fallback_enabled()) && tp_rdma_recover_link(tp, true)) {
                if (tp->rdma_active) ok = tp_rdma_big_gate_exchange_sizes(tp, out, bytes, in, in_bytes);
                else ok = -1;
            }
            if (ok >= 0) {
                if (dbg) {
                    static unsigned n;
                    static double hs_acc, tx_acc, last_end;
                    const double t_end = tp_now_sec();
                    hs_acc += t_hs - t_start; tx_acc += t_end - t_hs;
                    if (getenv("DS4_TP_BIG_GATE_DEBUG")[0] == '2')
                        fprintf(stderr, "ds4-tp: big gate #%u layer %u: %llu bytes, since last release %.2f ms, handshake %.2f, transfer %.2f; "
                                        "%u windows: copy in %.2f (memcpy %.2f, post receives %.2f), barrier %.2f, wire %.2f, copy out %.2f\n",
                                n + 1, layer, (unsigned long long)bytes,
                                last_end > 0.0 ? (t_start - last_end) * 1e3 : 0.0,
                                (t_hs - t_start) * 1e3, (t_end - t_hs) * 1e3, tp_window_phases.windows,
                                tp_window_phases.prep * 1e3, tp_window_phases.copy * 1e3, tp_window_phases.post * 1e3,
                                tp_window_phases.barrier * 1e3,
                                tp_window_phases.wire * 1e3, tp_window_phases.out * 1e3);
                    last_end = t_end;
                    if ((++n % 32u) == 0u) {
                        fprintf(stderr, "ds4-tp: big gate %u: %llu bytes, last: handshake wait %.2f ms, transfer %.2f ms; avg over 32: %.2f / %.2f ms\n",
                                n, (unsigned long long)bytes, (t_hs - t_start) * 1e3, (t_end - t_hs) * 1e3,
                                hs_acc / 32.0 * 1e3, tx_acc / 32.0 * 1e3);
                        hs_acc = tx_acc = 0.0;
                    }
                }
                return ok;
            }
        }
    }
#endif
    if (!tp_tcp_exchange_sizes(tp, NULL, NULL, out, bytes, in, in_bytes)) {
        fprintf(stderr, "ds4-tp: big gate payload exchange failed (layer %u): %s\n",
                layer, strerror(errno));
        return 0;
    }
    if (getenv("DS4_GLM_TP_DEBUG")) {
        const float *o = (const float *)out, *i = (const float *)in;
        fprintf(stderr,
                "ds4-tp: big gate l=%u seq=%llu out[0..3]=%g %g %g %g in[0..3]=%g %g %g %g\n",
                layer, (unsigned long long)seq,
                o[0], o[1], o[2], o[3], i[0], i[1], i[2], i[3]);
    }
    return 1;
}

int ds4_tp_big_gate_exchange_peer(ds4_tp *tp, uint32_t peer, uint32_t layer, uint64_t seq,
                                  const void *out, uint64_t bytes, void *in, uint64_t in_bytes) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (tp->world <= 2u) return ds4_tp_big_gate_exchange_sizes(tp, layer, seq, out, bytes, in, in_bytes);
    if (!tp->mesh || peer >= tp->world || peer == (uint32_t)tp->rank) {
        fprintf(stderr, "ds4-tp: a peer gate to rank %u needs the mesh (world %u)\n", peer, tp->world);
        ds4_tp_mark_failed(tp);
        return 0;
    }
    ds4_tp *link = tp_mesh_link_to(tp, peer);
    if (!link || !ds4_tp_big_gate_exchange_sizes(link, layer, seq, out, bytes, in, in_bytes)) {
        fprintf(stderr, "ds4-tp: peer gate (layer %u seq %llu): the link from rank %d to rank %u failed\n",
                layer, (unsigned long long)seq, tp->rank, peer);
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

typedef struct {
    uint64_t session_id;
    uint32_t count;
    uint32_t reserved;
} ds4_tp_token_command_header;

typedef struct {
    uint64_t session_id;
    uint32_t token_count;
    uint32_t image_count;
} ds4_tp_multimodal_command_header;

typedef struct {
    uint64_t session_id;
    int32_t value;
    uint32_t reserved;
} ds4_tp_value_command;

typedef struct {
    uint64_t session_id;
    uint64_t seq;
    int32_t token;
    uint32_t reserved;
} ds4_tp_eval_command;

typedef struct {
    uint32_t count;
    uint32_t reserved;
} ds4_tp_batch_command_header;

typedef struct {
    uint32_t count;
    uint32_t first_count;
} ds4_tp_native_batch_header;

typedef struct {
    ds4_tp_native_batch_header shape;
    uint32_t first_exec;
    uint32_t second_exec;
} ds4_tp_native_batch_check_header;

_Static_assert(sizeof(ds4_tp_native_batch_check_header) == 16u, "TP native batch wire header size");

typedef struct {
    uint64_t prefill_session_id;
    uint32_t prompt_count;
    uint32_t item_count;
} ds4_tp_mixed_command_header;

typedef struct {
    uint64_t session_id;
    int32_t status;
    uint32_t reserved;
} ds4_tp_command_ack;

static int tp_leader_send_frame_parts(ds4_tp *tp, uint32_t type,
                                      const void *a, uint32_t a_bytes,
                                      const void *b, uint32_t b_bytes) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    if (tp->rank != 0) {
        if (tp_send_frame2(tp->control_fd, type, a, a_bytes, b, b_bytes)) return 1;
        ds4_tp_mark_failed(tp);
        return 0;
    }
    if (type != DS4_TP_FRAME_CHECK_NATIVE_BATCH &&
        type != DS4_TP_FRAME_EVAL_BATCH_ROWS &&
        type != DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) {
        tp->native_batch.count = 0;
        tp->native_batch.cached_step = false;
        tp_native_cache_invalidate(tp);
    }
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        if (!tp_send_frame2(p->control_fd, type, a, a_bytes, b, b_bytes)) {
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    return 1;
}

static int tp_leader_send_frame(ds4_tp *tp, uint32_t type,
                                const void *payload, uint32_t bytes) {
    return tp_leader_send_frame_parts(tp, type, payload, bytes, NULL, 0);
}

void ds4_tp_set_before_pass(ds4_tp *tp, ds4_tp_before_pass_fn fn, void *ud) {
    if (!tp) return;
    tp->before_pass = fn;
    tp->before_pass_ud = ud;
}

static int tp_leader_before_pass(ds4_tp *tp) {
    return !tp || tp->rank != 0 || !tp->before_pass || ds4_tp_failed(tp) || tp->before_pass(tp->before_pass_ud);
}

void ds4_tp_set_split_epoch(ds4_tp *tp, uint32_t epoch) {
    if (!tp) return;
    tp_native_cache_invalidate(tp);
    atomic_store_explicit(&tp->split_epoch, epoch, memory_order_release);
    for (uint32_t k = 0; k < tp->n_peers; k++) {
        ds4_tp *peer = tp->peers[k];
        if (peer) atomic_store_explicit(&peer->split_epoch, epoch, memory_order_release);
    }
    for (uint32_t r = 0; r < 8u; r++) {
        ds4_tp *link = tp->mesh_link[r];
        if (link) atomic_store_explicit(&link->split_epoch, epoch, memory_order_release);
    }
}

uint32_t ds4_tp_split_epoch(const ds4_tp *tp) {
    return tp ? atomic_load_explicit(&tp->split_epoch, memory_order_acquire) : 0u;
}

int ds4_tp_send_decode_figure(ds4_tp *tp, const ds4_tp_decode_figure *figure) {
    if (!tp || !figure || tp->rank == 0 || ds4_tp_failed(tp)) return 0;
    if (tp_send_frame(tp->control_fd, DS4_TP_FRAME_DECODE_FIGURE, figure, sizeof(*figure))) return 1;
    ds4_tp_mark_failed(tp);
    return 0;
}

int ds4_tp_leader_decode_figures(ds4_tp *tp, ds4_tp_decode_figure *by_rank) {
    if (!tp || tp->rank != 0 || !by_rank || ds4_tp_failed(tp)) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        for (;;) {
            ds4_tp_frame_header h;
            const ssize_t n = recv(p->control_fd, &h, sizeof(h), MSG_PEEK | MSG_DONTWAIT);
            if (n != (ssize_t)sizeof(h) || h.magic != DS4_TP_MAGIC || h.type != DS4_TP_FRAME_DECODE_FIGURE) break;
            if (!tp_read_full(p->control_fd, &h, sizeof(h)) || !tp_stash_decode_figure(p->control_fd, h.bytes)) {
                fprintf(stderr, "ds4-tp: a decode figure from link %u did not arrive whole\n", k);
                tp_mark_failed_link(tp, k, p);
                return 0;
            }
        }
    }
    pthread_mutex_lock(&g_tp_decode_figures_mu);
    for (uint32_t r = 1; r < tp->world && r < DS4_TP_SHARE_SLOTS; r++) by_rank[r] = g_tp_decode_figures[r];
    pthread_mutex_unlock(&g_tp_decode_figures_mu);
    return 1;
}

typedef struct {
    uint32_t epoch;
    uint32_t refused;
} ds4_tp_split_echo;

int ds4_tp_leader_send_split(ds4_tp *tp, const ds4_decode_move *move) {
    if (!tp || tp->rank != 0 || !move) return 0;
    if (!tp_leader_send_frame(tp, DS4_TP_FRAME_SPLIT, move, sizeof(*move))) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t rank = k == 0 ? 1u : (uint32_t)p->rank;
        ds4_tp_split_echo echo = { 0, 1 };
        uint32_t type = 0, bytes = 0;
        if (!tp_read_frame_header(p->control_fd, &type, &bytes) || type != DS4_TP_FRAME_SPLIT_ECHO ||
            bytes != sizeof(echo) || !tp_read_full(p->control_fd, &echo, sizeof(echo))) {
            fprintf(stderr, "ds4-tp: rank %u did not answer the decode split of epoch %u (frame %u, %u bytes)\n",
                    rank, move->tables.epoch, type, bytes);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
        if (echo.refused || echo.epoch != move->tables.epoch) {
            fprintf(stderr, "ds4-tp: the ranks hold different decode splits: the leader moved to epoch %u and "
                            "rank %u %s epoch %u: the world stops\n",
                    move->tables.epoch, rank, echo.refused ? "refused it and stays at" : "answered", echo.epoch);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    ds4_tp_set_split_epoch(tp, move->tables.epoch);
    return 1;
}

int ds4_tp_send_split_echo(ds4_tp *tp, uint32_t epoch, int refused) {
    if (!tp || tp->rank == 0) return 0;
    const ds4_tp_split_echo echo = { epoch, refused ? 1u : 0u };
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_SPLIT_ECHO, &echo, sizeof(echo))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    if (!refused) ds4_tp_set_split_epoch(tp, epoch);
    return 1;
}

static int tp_send_token_command(ds4_tp *tp, uint32_t type,
                                 uint64_t session_id, const int *tokens,
                                 uint32_t count) {
    const uint64_t bytes64 = sizeof(ds4_tp_token_command_header) +
                             (uint64_t)count * sizeof(int32_t);
    if (!tp || (!tokens && count != 0) || bytes64 > UINT32_MAX) return 0;
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes ? bytes : 1u);
    if (!payload) return 0;
    ds4_tp_token_command_header h = { session_id, count, 0 };
    memcpy(payload, &h, sizeof(h));
    int32_t *wire_tokens = (int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < count; i++) wire_tokens[i] = (int32_t)tokens[i];
    const int ok = tp_leader_send_frame(tp, type, payload, bytes);
    free(payload);
    return ok;
}

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size) {
    if (ds4_tp_profile_enabled() && !ds4_tp_leader_ping(tp, 16)) return 0;
    ds4_tp_value_command msg = { session_id, (int32_t)ctx_size, 0 };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_SESSION_CREATE,
                                &msg, sizeof(msg));
}

int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id) {
    return tp_leader_send_frame(tp, DS4_TP_FRAME_SESSION_DESTROY,
                                &session_id, sizeof(session_id));
}

int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens) {
    tp_set_batch_decode_active(tp, false);
    return tp_send_token_command(tp, DS4_TP_FRAME_SYNC, session_id,
                                 tokens, n_tokens);
}

int ds4_tp_send_sync_multimodal(ds4_tp *tp, uint64_t session_id,
                                const int *tokens, uint32_t n_tokens,
                                const ds4_vision_span *images,
                                uint32_t image_count) {
    tp_set_batch_decode_active(tp, false);
    uint64_t bytes64 = sizeof(ds4_tp_multimodal_command_header) +
                       (uint64_t)n_tokens * sizeof(int32_t);
    if (!tp || (!tokens && n_tokens) || (!images && image_count) ||
        tp->n_embd == 0 || bytes64 > UINT32_MAX)
        return 0;
    for (uint32_t i = 0; i < image_count; i++) {
        const uint64_t values = (uint64_t)images[i].embedding.token_count *
                                tp->n_embd;
        if (values > UINT64_MAX / sizeof(float)) return 0;
        const uint64_t data_bytes = values * sizeof(float);
        const uint64_t add_bytes = sizeof(ds4_tp_vision_wire) + data_bytes;
        if (!images[i].embedding.data || add_bytes > UINT32_MAX ||
            bytes64 > UINT32_MAX - add_bytes)
            return 0;
        bytes64 += add_bytes;
    }
    uint8_t *payload = malloc((size_t)bytes64);
    if (!payload) return 0;
    ds4_tp_multimodal_command_header h = {
        session_id, n_tokens, image_count
    };
    memcpy(payload, &h, sizeof(h));
    uint8_t *p = payload + sizeof(h);
    int32_t *wire_tokens = (int32_t *)p;
    for (uint32_t i = 0; i < n_tokens; i++) wire_tokens[i] = tokens[i];
    p += (uint64_t)n_tokens * sizeof(int32_t);
    for (uint32_t i = 0; i < image_count; i++) {
        const ds4_vision_embedding *embedding = &images[i].embedding;
        const ds4_tp_vision_wire wire = ds4_tp_vision_wire_encode(&images[i], tp->n_embd);
        memcpy(p, &wire, sizeof(wire));
        p += sizeof(wire);
        uint64_t data_bytes = (uint64_t)embedding->token_count *
                              tp->n_embd * sizeof(float);
        memcpy(p, embedding->data, (size_t)data_bytes);
        p += data_bytes;
    }
    int ok = tp_leader_send_frame(tp, DS4_TP_FRAME_SYNC_MULTIMODAL,
                                  payload, (uint32_t)bytes64);
    free(payload);
    return ok;
}

int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token, int whole) {
    tp_set_batch_decode_active(tp, false);
    if (!tp_leader_before_pass(tp)) return 0;
    if (ds4_tp_profile_enabled()) {
        const double since = ds4_engine_tp_since_release_ms();
        if (since >= 0.0) ds4_tp_profile_note(DS4_TP_PROF_LEADER_EVAL_SINCE_RELEASE, since);
    }
    ds4_tp_eval_command msg = { session_id, seq, (int32_t)token, whole ? 1 : 0 };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_EVAL, &msg, sizeof(msg));
}

int ds4_tp_send_glm_mtp(ds4_tp *tp, uint64_t session_id,
                       uint64_t seq, int token, int limit, uint32_t flags) {
    tp_set_batch_decode_active(tp, false);
    if (limit < 1 || limit > DS4_TP_GLM_SPEC_LIMIT_MAX || (flags & ~DS4_TP_SPEC_FLAGS) != 0 ||
        !tp_leader_before_pass(tp)) return 0;
    if (ds4_tp_profile_enabled()) {
        const double since = ds4_engine_tp_since_release_ms();
        if (since >= 0.0) ds4_tp_profile_note(DS4_TP_PROF_LEADER_CYCLE_SINCE_RELEASE, since);
    }
    ds4_tp_eval_command msg = { session_id, seq, (int32_t)token, (uint32_t)limit | flags };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_GLM_MTP, &msg, sizeof(msg));
}

int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos) {
    ds4_tp_value_command msg = { session_id, (int32_t)pos, 0 };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_REWIND,
                                &msg, sizeof(msg));
}

int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id) {
    return tp_leader_send_frame(tp, DS4_TP_FRAME_INVALIDATE,
                                &session_id, sizeof(session_id));
}

int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                           uint32_t count) {
    const uint64_t bytes64 = sizeof(ds4_tp_batch_command_header) +
                             (uint64_t)count * sizeof(*items);
    if (!tp || !items || count == 0 || bytes64 > UINT32_MAX || !tp_leader_before_pass(tp)) return 0;
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes);
    if (!payload) return 0;
    ds4_tp_batch_command_header h = { count, 0 };
    memcpy(payload, &h, sizeof(h));
    memcpy(payload + sizeof(h), items, (size_t)count * sizeof(*items));
    const int ok = tp_leader_send_frame(tp, DS4_TP_FRAME_EVAL_BATCH,
                                        payload, bytes);
    free(payload);
    tp_set_batch_decode_active(tp, ok != 0);
    return ok;
}

static ds4_tp_batch_item *tp_native_batch_reserve(ds4_tp_batch_item **wide,
                                                  uint32_t *cap, uint32_t count) {
    if (count > *cap) {
        ds4_tp_batch_item *v = realloc(*wide, (size_t)count * sizeof(*v));
        if (!v) return NULL;
        *wide = v;
        *cap = count;
    }
    return *wide;
}

static bool tp_native_batch_prepare(ds4_tp_native_batch *batch,
                                     const ds4_tp_batch_item *items,
                                     const ds4_tp_native_batch_check_header *h) {
    const uint32_t count = h->shape.count;
    ds4_tp_batch_item *saved = batch->items;
    if (count > 2 * DS4_TP_BATCH_MAX_ROWS) {
        saved = tp_native_batch_reserve(&batch->wide_items, &batch->wide_cap, count);
        if (!saved) return false;
    }
    memcpy(saved, items, count * sizeof(*items));
    batch->count = count;
    batch->first_count = h->shape.first_count;
    batch->first_exec = h->first_exec;
    batch->second_exec = h->second_exec;
    batch->at = 0;
    return true;
}

static bool tp_native_batch_matches(const ds4_tp_native_batch *batch,
                                    const ds4_tp_batch_item *items, uint32_t count) {
    if (!batch->count || !items) return false;
    const ds4_tp_batch_item *saved = batch->count > 2 * DS4_TP_BATCH_MAX_ROWS ?
        batch->wide_items : batch->items;
    return count == (batch->at ? batch->count - batch->at : batch->first_count) &&
           memcmp(saved + batch->at, items, count * sizeof(*items)) == 0;
}

static void tp_native_batch_advance(ds4_tp_native_batch *batch, uint32_t count) {
    batch->at += count;
    if (batch->at == batch->count) {
        batch->count = batch->at = 0;
        batch->cached_step = false;
    }
}

static bool tp_native_batch_cache_enabled(void) {
    const char *env = getenv("DS4_TP_NATIVE_BATCH_CACHE");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static void tp_native_cache_stage(ds4_tp *tp, const ds4_tp_batch_item *items,
                                  const ds4_tp_native_batch_check_header *h,
                                  uint32_t split_epoch) {
    ds4_tp_native_cache *c = &tp->native_cache;
    const uint32_t count = h->shape.count;
    uint64_t *dst = c->session_ids;
    if (count > 2u * DS4_TP_BATCH_MAX_ROWS) {
        if (count > c->wide_cap) {
            uint64_t *v = realloc(c->wide_ids, (size_t)count * sizeof(*v));
            if (!v) {
                tp_native_cache_invalidate(tp);
                return;
            }
            c->wide_ids = v;
            c->wide_cap = count;
        }
        dst = c->wide_ids;
    }
    for (uint32_t i = 0; i < count; i++) dst[i] = items[i].session_id;
    c->count = count;
    c->first_count = h->shape.first_count;
    c->first_exec = h->first_exec;
    c->second_exec = h->second_exec;
    c->split_epoch = split_epoch;
    c->staged = true;
    c->valid = false;
}

static bool tp_native_cache_matches(const ds4_tp *tp, const ds4_tp_batch_item *items,
                                    const ds4_tp_native_batch_check_header *h,
                                    uint32_t split_epoch) {
    const ds4_tp_native_cache *c = &tp->native_cache;
    if (!c->valid || c->count != h->shape.count || c->first_count != h->shape.first_count ||
        c->first_exec != h->first_exec || c->second_exec != h->second_exec ||
        c->split_epoch != split_epoch) {
        return false;
    }
    const uint64_t *saved = c->count > 2u * DS4_TP_BATCH_MAX_ROWS ? c->wide_ids : c->session_ids;
    if (!saved) return false;
    for (uint32_t i = 0; i < c->count; i++) {
        if (items[i].reserved || saved[i] != items[i].session_id) return false;
    }
    return true;
}

bool ds4_tp_native_batch_groups_enabled(void) {
    const char *groups = getenv("DS4_METAL_SESSION_BATCH_GROUPS");
    return groups && strcmp(groups, "1") == 0;
}

static bool tp_native_batch_exec_ok(uint32_t count, uint32_t exec) {
    const uint32_t form = exec & DS4_TP_BATCH_EXEC_FORM_MASK;
    const uint32_t modifier = exec & ~(uint32_t)DS4_TP_BATCH_EXEC_FORM_MASK;
    if (form == DS4_TP_BATCH_EXEC_MEMBERS) return modifier == 0;
    if (modifier && modifier != DS4_TP_BATCH_EXEC_GLM_SHARED_SMALL &&
        modifier != DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL) return false;
    return form == DS4_TP_BATCH_EXEC_BIG_ROWS ||
           (form == DS4_TP_BATCH_EXEC_FLAG_ROWS && count <= DS4_TP_BATCH_MAX_ROWS);
}

static bool tp_native_batch_shape_ok(uint32_t type, const ds4_tp_native_batch_check_header *h) {
    const uint32_t count = h->shape.count;
    const uint32_t first_count = h->shape.first_count;
    if (count < 2 || count > DS4_TP_NATIVE_BATCH_MAX_ITEMS) return false;
    if (type == DS4_TP_FRAME_EVAL_BATCH_ROWS) return first_count == 0;
    if (type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) {
        return first_count == count && h->second_exec == 0 &&
               tp_native_batch_exec_ok(count, h->first_exec);
    }
    if (!tp_native_batch_exec_ok(first_count, h->first_exec)) return false;
    if (first_count == count) return h->second_exec == 0;
    return count >= 4 && first_count == (count + 1u) / 2u &&
           tp_native_batch_exec_ok(count - first_count, h->second_exec) &&
           first_count <= DS4_TP_BATCH_MAX_ROWS;
}

static int tp_send_native_batch_frame(ds4_tp *tp, uint32_t type,
                                      const ds4_tp_batch_item *items,
                                      const ds4_tp_native_batch_check_header *h) {
    const uint32_t item_bytes = h->shape.count * (uint32_t)sizeof(*items);
    const uint32_t header_bytes = (type == DS4_TP_FRAME_CHECK_NATIVE_BATCH ||
        type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) ? sizeof(*h) : sizeof(h->shape);
    return tp_leader_send_frame_parts(tp, type, h, header_bytes, items, item_bytes);
}

int ds4_tp_send_eval_batch_rows(ds4_tp *tp, const ds4_tp_batch_item *items,
                                uint32_t count) {
    if (!tp || tp->rank != 0) return 0;
    ds4_tp_native_batch *batch = &tp->native_batch;
    const uint32_t ftype = batch->cached_step ?
        DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT : DS4_TP_FRAME_EVAL_BATCH_ROWS;
    const uint32_t exec = batch->at ? batch->second_exec : batch->first_exec;
    const ds4_tp_native_batch_check_header h = batch->cached_step ?
        (ds4_tp_native_batch_check_header){ { count, count }, exec, 0 } :
        (ds4_tp_native_batch_check_header){ .shape.count = count };
    if (!tp_native_batch_matches(batch, items, count) ||
        !tp_send_native_batch_frame(tp, ftype, items, &h)) {
        batch->count = 0;
        batch->cached_step = false;
        tp_native_cache_invalidate(tp);
        tp_set_batch_decode_active(tp, false);
        return 0;
    }
    tp_native_batch_advance(batch, count);
    tp_set_batch_decode_active(tp, true);
    return 1;
}

int ds4_tp_finish_native_batch(ds4_tp *tp) {
    tp_set_batch_decode_active(tp, false);
    if (!tp || tp->rank != 0 || tp->native_batch.count || ds4_tp_failed(tp)) {
        tp_native_cache_invalidate(tp);
        return 0;
    }
    const bool keep_cache = tp->native_cache.valid || tp->native_cache.staged;
    const uint32_t expected_epoch = tp->native_cache.split_epoch;
    if (!tp_leader_before_pass(tp)) {
        tp_native_cache_invalidate(tp);
        return 0;
    }
    if (keep_cache && (tp->native_cache.valid || tp->native_cache.staged) &&
        tp->native_cache.split_epoch == ds4_tp_split_epoch(tp) &&
        expected_epoch == ds4_tp_split_epoch(tp)) {
        tp->native_cache.valid = true;
        tp->native_cache.staged = false;
    } else {
        tp_native_cache_invalidate(tp);
    }
    return 1;
}

int ds4_tp_send_mixed_batch(ds4_tp *tp, uint64_t prefill_session_id,
                            const int *prompt, uint32_t prompt_count,
                            const ds4_tp_batch_item *items,
                            uint32_t count) {
    const uint64_t prompt_bytes = (uint64_t)prompt_count * sizeof(int32_t);
    const uint64_t item_bytes = (uint64_t)count * sizeof(*items);
    const uint64_t bytes64 = sizeof(ds4_tp_mixed_command_header) +
                             prompt_bytes + item_bytes;
    if (!tp || !prompt || prompt_count == 0 || !items || count == 0 ||
        bytes64 > UINT32_MAX || !tp_leader_before_pass(tp)) return 0;
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes);
    if (!payload) return 0;
    ds4_tp_mixed_command_header h = {
        prefill_session_id, prompt_count, count
    };
    memcpy(payload, &h, sizeof(h));
    int32_t *wire_tokens = (int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < prompt_count; i++) {
        wire_tokens[i] = (int32_t)prompt[i];
    }
    memcpy(payload + sizeof(h) + prompt_bytes, items, (size_t)item_bytes);
    const int ok = tp_leader_send_frame(tp, DS4_TP_FRAME_MIXED_BATCH,
                                        payload, bytes);
    free(payload);
    tp_set_batch_decode_active(tp, ok != 0);
    return ok;
}

int ds4_tp_send_command_ack(ds4_tp *tp, uint64_t session_id, int status) {
    ds4_tp_command_ack ack = { session_id, (int32_t)status, 0 };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_COMMAND_ACK,
                         &ack, sizeof(ack));
}

static int tp_wait_native_batch_status(ds4_tp *link, int *status,
                                       const char *operation, char *err, size_t errlen) {
    if (!tp_socket_set_gate_timeout(link->control_fd, link->gate_timeout_ms)) return 0;
    const int ok = ds4_tp_wait_command_status(link, 0, status, operation, err, errlen);
    return tp_socket_set_gate_timeout(link->control_fd, 0) && ok;
}

typedef enum {
    TP_ACK_AGREE,
    TP_ACK_NATIVE_BATCH,
    TP_ACK_STATE_PUSH,
} tp_ack_mode;

static int tp_leader_wait_command_status(ds4_tp *tp, uint64_t session_id,
                                        int *status, const char *operation,
                                        char *err, size_t errlen, tp_ack_mode mode) {
    const bool native_check = mode == TP_ACK_NATIVE_BATCH;
    const bool state_push = mode == TP_ACK_STATE_PUSH;
    int first = 0, worst = 0;
    uint32_t worst_k = 0;
    const ds4_tp *worst_p = NULL;
    bool disagree = false;
    bool refused = false;
    uint32_t disagree_k = 0;
    int disagree_status = 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        int link_status = 0;
        const int got = native_check ?
            tp_wait_native_batch_status(p, &link_status, operation, err, errlen) :
            ds4_tp_wait_command_status(p, session_id, &link_status, operation, err, errlen);
        if (!got) {
            tp_mark_failed_link(tp, k, p);
            tp_set_err(err, errlen,
                       "tp: worker link %u (rank %u) failed during %s",
                       k, k == 0 ? 1u : (unsigned)p->rank,
                       operation ? operation : "command");
            return 0;
        }
        if ((native_check && link_status == DS4_BATCH_ROWS_REFUSED) ||
            (state_push && link_status == DS4_TP_STATE_TARGET_ONLY)) {
            refused = true;
            continue;
        }
        if (k == 0) first = link_status;
        if ((mode == TP_ACK_AGREE ? link_status > 0 : link_status != 0) && !worst_p) {
            worst = link_status;
            worst_k = k;
            worst_p = p;
        } else if (mode == TP_ACK_AGREE && link_status != first && !disagree) {
            disagree = true;
            disagree_k = k;
            disagree_status = link_status;
        }
    }
    if (worst_p) {
        tp_set_err(err, errlen,
                   "tp: worker link %u (rank %u) failed (session %llu, status %d)",
                   worst_k, worst_k == 0 ? 1u : (unsigned)worst_p->rank,
                   (unsigned long long)session_id, worst);
        if (native_check) {
            tp_mark_failed_link(tp, worst_k, worst_p);
            return 0;
        }
        *status = state_push ? 1 : worst;
        return 1;
    }
    if (disagree) {
        const ds4_tp *p = tp_leader_link(tp, disagree_k);
        tp_set_err(err, errlen,
                   "tp: the workers disagree on %s: rank %u answered %d, rank 1 %d "
                   "(session %llu)",
                   operation ? operation : "a command",
                   (unsigned)p->rank, disagree_status, first,
                   (unsigned long long)session_id);
        *status = 1;
        return 1;
    }
    *status = native_check ? (refused ? DS4_BATCH_ROWS_REFUSED : 0) :
              state_push ? (refused ? DS4_TP_STATE_TARGET_ONLY : 0) : first;
    return 1;
}

int ds4_tp_leader_wait_command_status(ds4_tp *tp, uint64_t session_id,
                                      int *status, const char *operation,
                                      char *err, size_t errlen) {
    return tp_leader_wait_command_status(tp, session_id, status, operation, err, errlen, TP_ACK_AGREE);
}

int ds4_tp_check_native_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                              uint32_t count, uint32_t first_count,
                              uint32_t first_exec, uint32_t second_exec,
                              char *err, size_t errlen) {
    const ds4_tp_native_batch_check_header h = { { count, first_count }, first_exec, second_exec };
    if (!tp || tp->rank != 0 || !items ||
        !tp_native_batch_shape_ok(DS4_TP_FRAME_CHECK_NATIVE_BATCH, &h)) {
        tp_native_cache_invalidate(tp);
        tp_set_err(err, errlen, "tp: invalid native batch admission");
        return 1;
    }
    const uint32_t split_epoch = ds4_tp_split_epoch(tp);
    if (tp_native_batch_cache_enabled() &&
        tp_native_cache_matches(tp, items, &h, split_epoch)) {
        tp->native_batch.count = 0;
        if (!tp_native_batch_prepare(&tp->native_batch, items, &h)) {
            tp_native_cache_invalidate(tp);
            tp_set_err(err, errlen, "tp: cannot reserve native batch admission");
            return 1;
        }
        tp->native_batch.cached_step = true;
        return 0;
    }
    tp_native_cache_invalidate(tp);
    tp->native_batch.count = 0;
    tp->native_batch.cached_step = false;
    if (!tp_native_batch_prepare(&tp->native_batch, items, &h)) {
        tp_set_err(err, errlen, "tp: cannot reserve native batch admission");
        return 1;
    }
    tp->native_batch.count = 0;
    if (!tp_send_native_batch_frame(tp, DS4_TP_FRAME_CHECK_NATIVE_BATCH, items, &h)) {
        tp_set_err(err, errlen, "tp: cannot send native batch admission");
        ds4_tp_abort_native_batch(tp);
        return 1;
    }
    int status;
    if (!tp_leader_wait_command_status(tp, 0, &status, "native batch admission", err, errlen, TP_ACK_NATIVE_BATCH)) {
        ds4_tp_abort_native_batch(tp);
        return 1;
    }
    if (status == 0) {
        tp->native_batch.count = count;
        tp->native_batch.cached_step = false;
        tp_native_cache_stage(tp, items, &h, split_epoch);
    }
    return status;
}

int ds4_tp_leader_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                                   const char *operation, char *err,
                                   size_t errlen) {
    tp_set_batch_decode_active(tp, false);
    int status = 0;
    if (!ds4_tp_leader_wait_command_status(tp, session_id, &status,
                                           operation, err, errlen)) return 0;
    if (status != 0) return 0;
    return 1;
}

int ds4_tp_wait_command_status(ds4_tp *tp, uint64_t session_id, int *status,
                               const char *operation, char *err, size_t errlen) {
    uint32_t type = 0, bytes = 0;
    ds4_tp_command_ack ack;
    const bool stopping = tp_stop_requested(tp);
    if (stopping) tp_socket_set_io_timeout(tp->control_fd, 500);
    const bool got = tp_read_frame_header(tp->control_fd, &type, &bytes) &&
                     type == DS4_TP_FRAME_COMMAND_ACK && bytes == sizeof(ack) &&
                     tp_read_full(tp->control_fd, &ack, sizeof(ack));
    if (stopping) tp_socket_set_io_timeout(tp->control_fd, 0);
    if (!got) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen, "tp: worker failed during %s",
                   operation ? operation : "command");
        return 0;
    }
    if (ack.session_id != session_id || ack.reserved != 0) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp: worker %s failed (session %llu, status %d)",
                   operation ? operation : "command",
                   (unsigned long long)ack.session_id, (int)ack.status);
        return 0;
    }
    *status = ack.status;
    return 1;
}

int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen) {
    int status;
    if (!ds4_tp_wait_command_status(tp, session_id, &status, operation, err, errlen))
        return 0;
    if (status != 0) {
        tp_set_err(err, errlen, "tp: worker %s failed (session %llu, status %d)",
                   operation ? operation : "command", (unsigned long long)session_id, status);
        return 0;
    }
    return 1;
}

static bool tp_frame_arrives(int fd, uint32_t rank, uint32_t wait_ms, const char *what) {
    struct pollfd p = { .fd = fd, .events = POLLIN };
    int rc;
    do rc = poll(&p, 1, (int)wait_ms); while (rc < 0 && errno == EINTR);
    if (rc == 1) return true;
    fprintf(stderr, "ds4-tp: rank %u sent no %s within %u ms; the world fails\n", rank, what, wait_ms);
    return false;
}

int ds4_tp_leader_sync_checkpoint(ds4_tp *tp, uint32_t point, int current,
                                  int total, uint32_t requested, uint32_t *agreed) {
    if (!tp || tp->rank != 0 || !agreed) return 0;
    const uint64_t seq = ++tp->sync_checkpoint_seq;
    uint32_t any = requested;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        struct { uint64_t seq; uint32_t point; int32_t current, total;
                 uint32_t cancelled; } local = { seq, point, current, total,
                                                 requested }, peer;
        uint32_t type = DS4_TP_FRAME_SYNC_CHECKPOINT, bytes = sizeof(peer);
        const bool ahead = p->checkpoint_ahead;
        if (ahead) memcpy(&peer, &p->checkpoint_peer, sizeof(peer));
        p->checkpoint_ahead = false;
        if (ds4_tp_failed(p) ||
            !tp_send_frame(p->control_fd, DS4_TP_FRAME_SYNC_CHECKPOINT,
                           &local, sizeof(local)) ||
            (!ahead && (!tp_frame_arrives(p->control_fd, k == 0 ? 1u : p->rank, DS4_TP_CHECKPOINT_WAIT_MS,
                                          "prefill checkpoint") ||
                        !tp_read_frame_header(p->control_fd, &type, &bytes))) ||
            type != DS4_TP_FRAME_SYNC_CHECKPOINT || bytes != sizeof(peer) ||
            (!ahead && !tp_read_full(p->control_fd, &peer, sizeof(peer))) ||
            peer.seq != local.seq || peer.point != point ||
            peer.current != current || peer.total != total ||
            peer.cancelled > 3u) {
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
        any |= peer.cancelled;
    }
    *agreed = any;
    return 1;
}

int ds4_tp_sync_checkpoint(ds4_tp *tp, ds4_session *session, uint32_t point, int current, int total,
                            uint32_t requested, uint32_t *agreed) {
    if (!tp || !agreed) return 0;
    struct {
        uint64_t seq;
        uint32_t point;
        int32_t current, total;
        uint32_t cancelled;
    } local = {++tp->sync_checkpoint_seq, point, current, total, requested}, peer;
    uint32_t type, bytes;
    if (ds4_tp_failed(tp) ||
        !tp_send_frame(tp->control_fd, DS4_TP_FRAME_SYNC_CHECKPOINT, &local, sizeof(local)) ||
        !tp_read_frame_header(tp->control_fd, &type, &bytes)) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    while (type == DS4_TP_FRAME_STATE_PULL) {
        uint64_t session_id = 0;
        uint8_t *state = NULL;
        uint64_t state_bytes = 0;
        char err[256] = {0};
        if (bytes != sizeof(session_id) || !tp_read_full(tp->control_fd, &session_id, sizeof(session_id))) {
            ds4_tp_mark_failed(tp);
            return 0;
        }
        if (!session || ds4_session_tp_local_state(session, &state, &state_bytes, err, sizeof(err)) != 0) {
            if (err[0]) fprintf(stderr, "ds4-tp: checkpoint state at a prefill checkpoint: %s\n", err);
            free(state);
            state = NULL;
            state_bytes = 0;
        }
        const int sent = ds4_tp_send_state_data(tp, state, state_bytes);
        free(state);
        if (!sent || !tp_read_frame_header(tp->control_fd, &type, &bytes)) {
            ds4_tp_mark_failed(tp);
            return 0;
        }
    }
    if (type != DS4_TP_FRAME_SYNC_CHECKPOINT || bytes != sizeof(peer) ||
        !tp_read_full(tp->control_fd, &peer, sizeof(peer)) ||
        peer.seq != local.seq || peer.point != point ||
        peer.current != current || peer.total != total || peer.cancelled > 3u) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    *agreed = requested | peer.cancelled;
    return 1;
}

int ds4_tp_send_stop(ds4_tp *tp) {
    tp_set_batch_decode_active(tp, false);
    return tp_leader_send_frame(tp, DS4_TP_FRAME_STOP, NULL, 0);
}

void ds4_tp_command_free(ds4_tp_command *command) {
    if (!command) return;
    free(command->tokens);
    free(command->items);
    ds4_vision_spans_free(command->images, command->n_images);
    free(command->blob);
    memset(command, 0, sizeof(*command));
    command->type = DS4_TP_FRAME_ERROR;
}

static int tp_command_decode_tokens(ds4_tp_command *command,
                                    const uint8_t *payload,
                                    uint32_t bytes,
                                    char *err, size_t errlen) {
    if (bytes < sizeof(ds4_tp_token_command_header)) return 0;
    ds4_tp_token_command_header h;
    memcpy(&h, payload, sizeof(h));
    const uint64_t want = sizeof(h) + (uint64_t)h.count * sizeof(int32_t);
    if (want != bytes) return 0;
    int *tokens = malloc(h.count ? (size_t)h.count * sizeof(*tokens) : 1u);
    if (!tokens) {
        tp_set_err(err, errlen, "tp: command token allocation failed");
        return -1;
    }
    const int32_t *wire_tokens = (const int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < h.count; i++) tokens[i] = wire_tokens[i];
    command->session_id = h.session_id;
    command->tokens = tokens;
    command->n_tokens = h.count;
    return 1;
}

static int tp_command_decode_multimodal(ds4_tp *tp,
                                        ds4_tp_command *command,
                                        const uint8_t *payload,
                                        uint32_t bytes,
                                        char *err, size_t errlen) {
    if (bytes < sizeof(ds4_tp_multimodal_command_header)) return 0;
    ds4_tp_multimodal_command_header h;
    memcpy(&h, payload, sizeof(h));
    uint64_t pos = sizeof(h);
    uint64_t token_bytes = (uint64_t)h.token_count * sizeof(int32_t);
    if (pos + token_bytes > bytes) return 0;
    if (h.image_count > ((uint64_t)bytes - pos - token_bytes) /
                        sizeof(ds4_tp_vision_wire))
        return 0;
    int *tokens = malloc(h.token_count ?
                         (size_t)h.token_count * sizeof(tokens[0]) : 1u);
    ds4_vision_span *images = h.image_count ?
        calloc(h.image_count, sizeof(images[0])) : NULL;
    if (!tokens || (h.image_count && !images)) {
        free(tokens);
        free(images);
        tp_set_err(err, errlen, "tp: multimodal command allocation failed");
        return -1;
    }
    const int32_t *wire_tokens = (const int32_t *)(payload + pos);
    for (uint32_t i = 0; i < h.token_count; i++) tokens[i] = wire_tokens[i];
    pos += token_bytes;
    uint64_t previous_end = 0;
    for (uint32_t i = 0; i < h.image_count; i++) {
        if (pos + sizeof(ds4_tp_vision_wire) > bytes) goto malformed;
        ds4_tp_vision_wire wire;
        memcpy(&wire, payload + pos, sizeof(wire));
        pos += sizeof(wire);
        uint64_t values = (uint64_t)wire.token_count * wire.data_width;
        if (!ds4_tp_vision_wire_decode(&images[i], &wire, tp->n_embd, &previous_end, h.token_count) ||
            values > SIZE_MAX / sizeof(float))
            goto malformed;
        uint64_t data_bytes = values * sizeof(float);
        if (data_bytes > (uint64_t)bytes - pos) goto malformed;
        images[i].embedding.data = malloc((size_t)data_bytes);
        if (!images[i].embedding.data) {
            tp_set_err(err, errlen, "tp: image embedding allocation failed");
            goto allocation_failed;
        }
        memcpy(images[i].embedding.data, payload + pos, (size_t)data_bytes);
        pos += data_bytes;
    }
    if (pos != bytes) goto malformed;
    command->session_id = h.session_id;
    command->tokens = tokens;
    command->n_tokens = h.token_count;
    command->images = images;
    command->n_images = h.image_count;
    return 1;

malformed:
    tp_set_err(err, errlen, "tp: malformed multimodal sync command");
allocation_failed:
    ds4_vision_spans_free(images, h.image_count);
    free(tokens);
    return 0;
}

static int tp_worker_read_header(ds4_tp *tp, uint32_t *type, uint32_t *bytes) {
    ds4_engine_tp_worker_waiting(1);
    const int got = tp_read_frame_header(tp->control_fd, type, bytes);
    ds4_engine_tp_worker_waiting(0);
    return got;
}

static int tp_recv_command(ds4_tp *tp, ds4_tp_command *command, uint32_t max_native_items,
                            ds4_tp_batch_item **wide_items, uint32_t *wide_cap, bool stream_state,
                            char *err, size_t errlen) {
    memset(command, 0, sizeof(*command));
    command->type = DS4_TP_FRAME_ERROR;
    uint32_t ftype = 0, bytes = 0;
    const bool profile = ds4_tp_profile_enabled() != 0;
    const double t0 = profile ? tp_now_ms() : 0.0;
    if (!tp_worker_read_header(tp, &ftype, &bytes)) {
        if (!tp_link_can_rehome(tp) || !tp_link_rehome_worker(tp) ||
            !tp_worker_read_header(tp, &ftype, &bytes)) {
            tp_set_err(err, errlen, "tp: control channel closed");
            return 0;
        }
    }
    if (profile && (ftype == DS4_TP_FRAME_EVAL || ftype == DS4_TP_FRAME_GLM_MTP ||
                    ftype == DS4_TP_FRAME_VERIFY)) {
        const double since = ds4_engine_tp_since_release_ms();
        const int kind = ftype == DS4_TP_FRAME_EVAL ? DS4_TP_PROF_WORKER_EVAL_SINCE_RELEASE :
                         ftype == DS4_TP_FRAME_VERIFY ? DS4_TP_PROF_WORKER_VERIFY_SINCE_RELEASE :
                                                        DS4_TP_PROF_WORKER_CYCLE_SINCE_RELEASE;
        if (since >= 0.0) ds4_tp_profile_note(kind, since);
        ds4_tp_profile_note(DS4_TP_PROF_WORKER_COMMAND_WAIT, tp_now_ms() - t0);
    }
    if (ftype == DS4_TP_FRAME_CHECK_NATIVE_BATCH ||
        ftype == DS4_TP_FRAME_EVAL_BATCH_ROWS ||
        ftype == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) {
        ds4_tp_native_batch_check_header h = {0};
        const size_t header_bytes = (ftype == DS4_TP_FRAME_CHECK_NATIVE_BATCH ||
            ftype == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) ? sizeof(h) : sizeof(h.shape);
        command->type = (ds4_tp_frame_type)ftype;
        if (bytes < header_bytes ||
            !tp_read_full(tp->control_fd, &h, header_bytes) ||
            h.shape.count > max_native_items ||
            !tp_native_batch_shape_ok(ftype, &h) ||
            bytes != header_bytes + h.shape.count * sizeof(command->native_items[0])) {
            tp_set_err(err, errlen, "tp: invalid native batch frame type %u (%u bytes)", ftype, bytes);
            return 0;
        }
        ds4_tp_batch_item *items = command->native_items;
        if (h.shape.count > 2 * DS4_TP_BATCH_MAX_ROWS) {
            if (wide_items) items = tp_native_batch_reserve(wide_items, wide_cap, h.shape.count);
            else items = command->items = malloc(bytes - header_bytes);
        }
        if (!items || !tp_read_full(tp->control_fd, items, bytes - header_bytes)) {
            free(command->items);
            command->items = NULL;
            tp_set_err(err, errlen, "tp: unreadable native batch frame");
            return 0;
        }
        command->native_rows = items;
        command->n_items = h.shape.count;
        command->first_count = h.shape.first_count;
        command->first_exec = h.first_exec;
        command->second_exec = h.second_exec;
        return 1;
    }
    uint8_t *payload = NULL;
    if (bytes != 0) {
        payload = malloc(bytes);
        if (!payload || !tp_read_full(tp->control_fd, payload, bytes)) {
            free(payload);
            tp_set_err(err, errlen, "tp: truncated command frame");
            return 0;
        }
    }
    int ok = 1;
    switch (ftype) {
    case DS4_TP_FRAME_SYNC:
    case DS4_TP_FRAME_VERIFY:
        ok = tp_command_decode_tokens(command, payload, bytes, err, errlen);
        break;
    case DS4_TP_FRAME_SYNC_MULTIMODAL:
        ok = tp_command_decode_multimodal(tp, command, payload, bytes,
                                          err, errlen);
        break;
    case DS4_TP_FRAME_SESSION_CREATE:
    case DS4_TP_FRAME_REWIND: {
        ds4_tp_value_command msg;
        if (bytes != sizeof(msg)) { ok = 0; break; }
        memcpy(&msg, payload, sizeof(msg));
        command->session_id = msg.session_id;
        command->value = msg.value;
        break;
    }
    case DS4_TP_FRAME_STATE_PUSH: {
        uint64_t n = 0;
        if (bytes != sizeof(command->session_id) + sizeof(n)) { ok = 0; break; }
        memcpy(&command->session_id, payload, sizeof(command->session_id));
        memcpy(&n, payload + sizeof(command->session_id), sizeof(n));
        command->blob_bytes = n;
        if (stream_state) break;
        command->blob = n ? malloc(n) : NULL;
        if (command->blob) ok = tp_read_state_bytes(tp->control_fd, command->blob, n);
        else ok = tp_skip_state_bytes(tp->control_fd, n);
        if (!ok) tp_set_err(err, errlen, "tp: truncated checkpoint");
        break;
    }
    case DS4_TP_FRAME_SESSION_DESTROY:
    case DS4_TP_FRAME_INVALIDATE:
    case DS4_TP_FRAME_VOCAB_FETCH:
    case DS4_TP_FRAME_STATE_PULL:
    case DS4_TP_FRAME_STATE_TARGET_ONLY:
        if (bytes != sizeof(command->session_id)) { ok = 0; break; }
        memcpy(&command->session_id, payload, sizeof(command->session_id));
        break;
    case DS4_TP_FRAME_EVAL:
    case DS4_TP_FRAME_GLM_MTP: {
        ds4_tp_eval_command msg;
        if (bytes != sizeof(msg)) { ok = 0; break; }
        memcpy(&msg, payload, sizeof(msg));
        command->session_id = msg.session_id;
        command->seq = msg.seq;
        command->value = msg.token;
        if (ftype == DS4_TP_FRAME_GLM_MTP) {
            const uint32_t limit = msg.reserved & ~DS4_TP_SPEC_FLAGS;
            if (limit < 1 || limit > DS4_TP_GLM_SPEC_LIMIT_MAX) { ok = 0; break; }
            command->limit = (int)limit;
            command->spec_flags = msg.reserved & DS4_TP_SPEC_FLAGS;
        } else if (msg.reserved > 1) {
            ok = 0;
        } else {
            command->whole = (int)msg.reserved;
        }
        break;
    }
    case DS4_TP_FRAME_EVAL_BATCH: {
        ds4_tp_batch_command_header h;
        if (bytes < sizeof(h)) { ok = 0; break; }
        memcpy(&h, payload, sizeof(h));
        const uint64_t want = sizeof(h) +
                              (uint64_t)h.count * sizeof(ds4_tp_batch_item);
        if (h.count == 0 || want != bytes) { ok = 0; break; }
        command->items = malloc((size_t)h.count * sizeof(*command->items));
        if (!command->items) { ok = -1; break; }
        memcpy(command->items, payload + sizeof(h),
               (size_t)h.count * sizeof(*command->items));
        command->n_items = h.count;
        break;
    }
    case DS4_TP_FRAME_MIXED_BATCH: {
        ds4_tp_mixed_command_header h;
        if (bytes < sizeof(h)) { ok = 0; break; }
        memcpy(&h, payload, sizeof(h));
        const uint64_t token_bytes =
            (uint64_t)h.prompt_count * sizeof(int32_t);
        const uint64_t item_bytes =
            (uint64_t)h.item_count * sizeof(ds4_tp_batch_item);
        const uint64_t want = sizeof(h) + token_bytes + item_bytes;
        if (h.prompt_count == 0 || h.item_count == 0 || want != bytes) {
            ok = 0;
            break;
        }
        command->tokens = malloc((size_t)h.prompt_count *
                                 sizeof(*command->tokens));
        command->items = malloc((size_t)h.item_count *
                                sizeof(*command->items));
        if (!command->tokens || !command->items) { ok = -1; break; }
        const int32_t *wire_tokens =
            (const int32_t *)(payload + sizeof(h));
        for (uint32_t i = 0; i < h.prompt_count; i++) {
            command->tokens[i] = wire_tokens[i];
        }
        memcpy(command->items, payload + sizeof(h) + token_bytes,
               (size_t)item_bytes);
        command->session_id = h.prefill_session_id;
        command->n_tokens = h.prompt_count;
        command->n_items = h.item_count;
        break;
    }
    case DS4_TP_FRAME_STOP:
        if (bytes != 0) ok = 0;
        break;
    case DS4_TP_FRAME_PING:
        if (bytes != sizeof(command->seq)) { ok = 0; break; }
        memcpy(&command->seq, payload, sizeof(command->seq));
        break;
    case DS4_TP_FRAME_SPLIT:
        if (bytes != sizeof(ds4_decode_move)) { ok = 0; break; }
        command->blob = malloc(bytes);
        if (!command->blob) { ok = -1; break; }
        memcpy(command->blob, payload, bytes);
        command->blob_bytes = bytes;
        break;
    case DS4_TP_FRAME_LINK_RECONF:
        if (bytes != sizeof(ds4_tp_reconf)) { ok = 0; break; }
        command->blob = malloc(bytes);
        if (!command->blob) { ok = -1; break; }
        memcpy(command->blob, payload, bytes);
        command->blob_bytes = bytes;
        break;
    default:
        ok = 0;
        break;
    }
    free(payload);
    if (ok <= 0) {
        ds4_tp_command_free(command);
        if (ok == 0) {
            tp_set_err(err, errlen, "tp: invalid command frame type %u (%u bytes)",
                       ftype, bytes);
        } else if (!err || !err[0]) {
            tp_set_err(err, errlen, "tp: command allocation failed");
        }
        return 0;
    }
    command->type = (ds4_tp_frame_type)ftype;
    return 1;
}

int ds4_tp_recv_command(ds4_tp *tp, ds4_tp_command *command,
                        char *err, size_t errlen) {
    return tp_recv_command(tp, command, DS4_TP_NATIVE_BATCH_MAX_ITEMS, NULL, NULL, false, err, errlen);
}

typedef struct {
    int fd;
    uint64_t remaining;
    bool io_error;
} tp_state_stream;

static int tp_state_stream_read(void *cookie, char *buf, int size) {
    tp_state_stream *st = cookie;
    if (size <= 0 || st->remaining == 0) return 0;
    if (st->io_error) {
        errno = EIO;
        return -1;
    }
    const size_t want = st->remaining < (uint64_t)size ? (size_t)st->remaining : (size_t)size;
    if (!tp_read_full(st->fd, buf, want)) {
        st->io_error = true;
        errno = EIO;
        return -1;
    }
    st->remaining -= want;
    return (int)want;
}

static int tp_worker_recv_state_push_stream(
        int fd, uint64_t bytes,
        int (*load_fn)(void *ctx, FILE *fp, uint64_t bytes, char *err, size_t errlen),
        void *ctx, int *load_rc_out, char *err, size_t errlen) {
    tp_state_stream st = { .fd = fd, .remaining = bytes, .io_error = false };
    FILE *fp = funopen(&st, tp_state_stream_read, NULL, NULL, NULL);
    if (!fp) {
        tp_set_err(err, errlen, "cannot open checkpoint stream");
        *load_rc_out = 1;
        return tp_skip_state_bytes(fd, bytes);
    }
    const size_t buf_bytes = 256u * 1024u;
    char *io_buf = malloc(buf_bytes);
    if (io_buf) (void)setvbuf(fp, io_buf, _IOFBF, buf_bytes);
    *load_rc_out = load_fn(ctx, fp, bytes, err, errlen);
    (void)fclose(fp);
    free(io_buf);
    if (st.io_error) {
        tp_set_err(err, errlen, "tp: truncated checkpoint");
        *load_rc_out = 1;
        return 0;
    }
    if (st.remaining > 0 && !tp_skip_state_bytes(fd, st.remaining)) {
        tp_set_err(err, errlen, "tp: truncated checkpoint");
        *load_rc_out = 1;
        return 0;
    }
    return 1;
}

typedef struct {
    ds4_session *session;
    bool target_only;
} tp_worker_state_load_ctx;

static int tp_worker_state_load_cb(void *vctx, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    tp_worker_state_load_ctx *ctx = vctx;
    return ds4_session_tp_load_state_stream(ctx->session, fp, bytes, &ctx->target_only, err, errlen);
}

int ds4_tp_send_logits_slice(ds4_tp *tp, const float *slice, uint32_t count) {
    ds4_tp_frame_header h = { DS4_TP_MAGIC, DS4_TP_FRAME_LOGITS,
                              count * (uint32_t)sizeof(float) };
    return tp_write_full(tp->control_fd, &h, sizeof(h)) &&
           tp_write_full(tp->control_fd, slice, count * sizeof(float));
}

int ds4_tp_recv_logits_slice(ds4_tp *tp, float *slice, uint32_t count) {
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_LOGITS || bytes != count * sizeof(float)) {
        fprintf(stderr, "ds4-tp: bad logits frame (type %u bytes %u)\n", type, bytes);
        return 0;
    }
    return tp_read_full(tp->control_fd, slice, count * sizeof(float));
}

int ds4_tp_send_vocab_top(ds4_tp *tp, const ds4_tp_vocab_top *top) {
    if (!tp || !top || top->count > DS4_TP_VOCAB_TOP_K) return 0;
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_VOCAB_TOP, top, sizeof(*top));
}

int ds4_tp_leader_recv_vocab_tops(ds4_tp *tp, ds4_tp_vocab_top *tops) {
    if (!tp || tp->rank != 0 || !tops) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t r = k == 0 ? 1u : p->rank;
        uint32_t type = 0, bytes = 0;
        if (r == 0 || r >= ds4_tp_world(tp) ||
            !tp_read_frame_header(p->control_fd, &type, &bytes) ||
            type != DS4_TP_FRAME_VOCAB_TOP || bytes != sizeof(tops[r - 1u]) ||
            !tp_read_full(p->control_fd, &tops[r - 1u], sizeof(tops[r - 1u])) ||
            tops[r - 1u].count > DS4_TP_VOCAB_TOP_K) {
            fprintf(stderr, "ds4-tp: bad vocabulary frame from link %u (type %u bytes %u)\n",
                    k, type, bytes);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    return 1;
}

int ds4_tp_send_vocab_tops_batch(ds4_tp *tp, const ds4_tp_vocab_top *tops, uint32_t count) {
    if (!tp || !tops || count == 0 || count > DS4_TP_NATIVE_BATCH_MAX_ITEMS) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (tops[i].count > DS4_TP_VOCAB_TOP_K) return 0;
    }
    const uint64_t payload_bytes = (uint64_t)count * sizeof(*tops);
    if (payload_bytes > UINT32_MAX - sizeof(count)) return 0;
    return tp_send_frame2(tp->control_fd, DS4_TP_FRAME_VOCAB_TOPS_BATCH,
                          &count, sizeof(count), tops, (uint32_t)payload_bytes);
}

int ds4_tp_leader_recv_vocab_tops_batch(ds4_tp *tp, ds4_tp_vocab_top *tops, uint32_t count) {
    if (!tp || tp->rank != 0 || !tops || count == 0 || count > DS4_TP_NATIVE_BATCH_MAX_ITEMS) return 0;
    const uint64_t payload_bytes = (uint64_t)count * sizeof(*tops);
    if (payload_bytes > UINT32_MAX - sizeof(count)) return 0;
    const uint32_t want_bytes = (uint32_t)(sizeof(count) + payload_bytes);
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t r = k == 0 ? 1u : p->rank;
        uint32_t type = 0, bytes = 0, got_count = 0;
        ds4_tp_vocab_top *dst = r > 0 && r < ds4_tp_world(tp) ?
            tops + (size_t)(r - 1u) * count : NULL;
        bool ok = dst != NULL &&
            tp_read_frame_header(p->control_fd, &type, &bytes) &&
            type == DS4_TP_FRAME_VOCAB_TOPS_BATCH && bytes == want_bytes &&
            tp_read_full(p->control_fd, &got_count, sizeof(got_count)) &&
            got_count == count &&
            tp_read_full(p->control_fd, dst, (size_t)payload_bytes);
        for (uint32_t i = 0; ok && i < count; i++) {
            if (dst[i].count > DS4_TP_VOCAB_TOP_K) ok = false;
        }
        if (!ok) {
            fprintf(stderr, "ds4-tp: bad vocabulary batch frame from link %u (type %u bytes %u count %u)\n",
                    k, type, bytes, got_count);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    return 1;
}

int ds4_tp_send_state_push(ds4_tp *tp, uint64_t session_id, const void *payload, uint64_t bytes) {
    if (!tp || tp->rank != 0 || ds4_tp_failed(tp) || (!payload && bytes)) return 0;
    tp->native_batch.count = 0;
    tp->native_batch.cached_step = false;
    tp_native_cache_invalidate(tp);
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        if (!tp_send_frame2(p->control_fd, DS4_TP_FRAME_STATE_PUSH, &session_id, sizeof(session_id),
                            &bytes, sizeof(bytes)) ||
            !tp_write_state_bytes(p->control_fd, payload, bytes)) {
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    return 1;
}

int ds4_tp_finish_state_push(ds4_tp *tp, uint64_t session_id, int local_status, bool *target_only,
                             char *err, size_t errlen) {
    int status;
    if (!tp_leader_wait_command_status(tp, session_id, &status, "checkpoint restore",
                                       err, errlen, TP_ACK_STATE_PUSH) || status > 0 || local_status > 0)
        return 0;
    *target_only = local_status == DS4_TP_STATE_TARGET_ONLY || status == DS4_TP_STATE_TARGET_ONLY;
    if (!*target_only) return 1;
    if (!tp_leader_send_frame(tp, DS4_TP_FRAME_STATE_TARGET_ONLY, &session_id, sizeof(session_id))) {
        tp_set_err(err, errlen, "tp: could not agree to restore target state only");
        return 0;
    }
    return ds4_tp_leader_wait_command_ack(tp, session_id, "target-only checkpoint", err, errlen);
}

int ds4_tp_send_state_pull(ds4_tp *tp, uint64_t session_id) {
    return tp_leader_send_frame(tp, DS4_TP_FRAME_STATE_PULL, &session_id, sizeof(session_id));
}

int ds4_tp_leader_recv_state(ds4_tp *tp, bool at_checkpoint, uint8_t **datas, uint64_t *bytes) {
    if (!tp || tp->rank != 0 || !datas || !bytes) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t r = k == 0 ? 1u : p->rank;
        uint32_t type = 0, fb = 0;
        uint64_t n = 0;
        if (at_checkpoint && !p->checkpoint_ahead) {
            if (!tp_frame_arrives(p->control_fd, r, DS4_TP_CHECKPOINT_WAIT_MS, "prefill checkpoint") ||
                !tp_read_frame_header(p->control_fd, &type, &fb) ||
                type != DS4_TP_FRAME_SYNC_CHECKPOINT || fb != sizeof(p->checkpoint_peer) ||
                !tp_read_full(p->control_fd, &p->checkpoint_peer, sizeof(p->checkpoint_peer))) {
                fprintf(stderr, "ds4-tp: no prefill checkpoint before the session state from link %u\n", k);
                tp_mark_failed_link(tp, k, p);
                return 0;
            }
            p->checkpoint_ahead = true;
        }
        if (r == 0 || r >= ds4_tp_world(tp) ||
            !tp_frame_arrives(p->control_fd, r, DS4_TP_STATE_WAIT_MS, "session state") ||
            !tp_read_frame_header(p->control_fd, &type, &fb) || type != DS4_TP_FRAME_STATE_DATA ||
            fb != sizeof(n) || !tp_read_full(p->control_fd, &n, sizeof(n))) {
            fprintf(stderr, "ds4-tp: bad session state frame from link %u (type %u)\n", k, type);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
        uint8_t *buf = malloc(n ? n : 1u);
        if (!buf || !tp_read_state_bytes(p->control_fd, buf, n)) {
            free(buf);
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
        free(datas[r - 1u]);
        datas[r - 1u] = buf;
        bytes[r - 1u] = n;
    }
    return 1;
}

int ds4_tp_send_state_data(ds4_tp *tp, const void *data, uint64_t bytes) {
    if (!tp || (!data && bytes)) return 0;
    if (tp_send_frame(tp->control_fd, DS4_TP_FRAME_STATE_DATA, &bytes, sizeof(bytes)) &&
        tp_write_state_bytes(tp->control_fd, data, bytes)) return 1;
    ds4_tp_mark_failed(tp);
    return 0;
}

int ds4_tp_send_vocab_fetch(ds4_tp *tp, uint64_t session_id) {
    return tp_leader_send_frame(tp, DS4_TP_FRAME_VOCAB_FETCH,
                                &session_id, sizeof(session_id));
}

int ds4_tp_leader_recv_logits_ranges(ds4_tp *tp, float *logits,
                                     const uint32_t *first, const uint32_t *count) {
    if (!tp || tp->rank != 0 || !logits || !first || !count) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t r = k == 0 ? 1u : p->rank;
        if (r >= ds4_tp_world(tp) ||
            !ds4_tp_recv_logits_slice(p, logits + first[r], count[r])) {
            tp_mark_failed_link(tp, k, p);
            return 0;
        }
    }
    return 1;
}

int ds4_tp_leader_recv_logits_slices(ds4_tp *tp, float *buf, uint32_t slice,
                                     uint32_t last_slice) {
    if (!tp || tp->rank != 0 || !buf || !slice || !last_slice) return 0;
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        const uint32_t n = (k == tp->n_peers) ? last_slice : slice;
        if (!ds4_tp_recv_logits_slice(p, buf + (uint64_t)(k + 1u) * slice, n))
            return 0;
    }
    return 1;
}

int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n) {
    tp_set_batch_decode_active(tp, false);
    return tp_leader_before_pass(tp) &&
        tp_send_token_command(tp, DS4_TP_FRAME_VERIFY, session_id, drafts, n);
}

int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t token_count) {
    struct { int32_t mode; int32_t count; } msg = { mode, token_count };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_VERIFY_COMMIT,
                                &msg, sizeof(msg));
}

int ds4_tp_send_dflash_drafts(ds4_tp *tp, int32_t n, const int *toks) {
    struct { int32_t n; int32_t toks[DS4_TP_DFLASH_DRAFTS_MAX]; } msg;
    memset(&msg, 0, sizeof(msg));
    if (n < 0 || n > DS4_TP_DFLASH_DRAFTS_MAX) return 0;
    msg.n = n;
    for (int32_t i = 0; i < n; i++) msg.toks[i] = toks[i];
    return tp_leader_send_frame(tp, DS4_TP_FRAME_DFLASH_DRAFTS, &msg, sizeof(msg));
}

int ds4_tp_recv_dflash_drafts(ds4_tp *tp, int32_t *n, int *toks) {
    struct { int32_t n; int32_t toks[DS4_TP_DFLASH_DRAFTS_MAX]; } msg;
    uint32_t type = 0, bytes = 0;
    if (!tp_worker_read_header(tp, &type, &bytes) ||
        type != DS4_TP_FRAME_DFLASH_DRAFTS || bytes != sizeof(msg) ||
        !tp_read_full(tp->control_fd, &msg, sizeof(msg)) ||
        msg.n < 0 || msg.n > DS4_TP_DFLASH_DRAFTS_MAX) {
        fprintf(stderr, "ds4-tp: bad DFlash drafts frame (type %u bytes %u)\n", type, bytes);
        return 0;
    }
    *n = msg.n;
    for (int32_t i = 0; i < msg.n; i++) toks[i] = msg.toks[i];
    return 1;
}

int ds4_tp_send_dflash_keep(ds4_tp *tp, int32_t keep) {
    return tp_leader_send_frame(tp, DS4_TP_FRAME_DFLASH_KEEP, &keep, sizeof(keep));
}

int ds4_tp_recv_dflash_keep(ds4_tp *tp, int32_t *keep) {
    uint32_t type = 0, bytes = 0;
    int32_t v = 0;
    if (!tp_worker_read_header(tp, &type, &bytes) ||
        type != DS4_TP_FRAME_DFLASH_KEEP || bytes != sizeof(v) ||
        !tp_read_full(tp->control_fd, &v, sizeof(v)) || v < 1 ||
        v > DS4_TP_DFLASH_DRAFTS_MAX) {
        fprintf(stderr, "ds4-tp: bad DFlash keep frame (type %u bytes %u)\n", type, bytes);
        return 0;
    }
    *keep = v;
    return 1;
}

int ds4_tp_send_spec_verdict(ds4_tp *tp, int32_t kept, int32_t replacement) {
    const int32_t msg[2] = { kept, replacement };
    return tp_leader_send_frame(tp, DS4_TP_FRAME_SPEC_VERDICT, msg, sizeof(msg));
}

int ds4_tp_recv_spec_verdict(ds4_tp *tp, int32_t *kept, int32_t *replacement) {
    uint32_t type = 0, bytes = 0;
    int32_t msg[2] = { 0, -1 };
    if (!tp_worker_read_header(tp, &type, &bytes) ||
        type != DS4_TP_FRAME_SPEC_VERDICT || bytes != sizeof(msg) ||
        !tp_read_full(tp->control_fd, msg, sizeof(msg)) ||
        msg[0] < 1 || msg[0] > DS4_TP_GLM_SPEC_LIMIT_MAX || msg[1] < -1) {
        fprintf(stderr, "ds4-tp: bad speculative verdict frame (type %u bytes %u)\n", type, bytes);
        return 0;
    }
    *kept = msg[0];
    *replacement = msg[1];
    return 1;
}

int ds4_tp_recv_verify_commit(ds4_tp *tp, int32_t *mode, int32_t *token_count) {
    uint32_t type = 0, bytes = 0;
    struct { int32_t mode; int32_t count; } msg;
    const double t0 = ds4_tp_profile_enabled() ? tp_now_ms() : 0.0;
    const int got = tp_worker_read_header(tp, &type, &bytes);
    if (t0 > 0.0) ds4_tp_profile_note(DS4_TP_PROF_WORKER_COMMIT_WAIT, tp_now_ms() - t0);
    if (!got ||
        type != DS4_TP_FRAME_VERIFY_COMMIT || bytes != sizeof(msg) ||
        !tp_read_full(tp->control_fd, &msg, sizeof(msg))) {
        fprintf(stderr, "ds4-tp: bad verify-commit frame (type %u bytes %u)\n",
                type, bytes);
        return 0;
    }
    *mode = msg.mode;
    *token_count = msg.count;
    return 1;
}

int ds4_tp_leader_ping(ds4_tp *tp, int count) {
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        for (int i = 0; i < count; i++) {
            const uint64_t seq = (uint64_t)i;
            uint64_t back = UINT64_MAX;
            uint32_t type = 0, bytes = 0;
            const double t0 = tp_now_ms();
            if (!tp_send_frame(p->control_fd, DS4_TP_FRAME_PING, &seq, sizeof(seq)) ||
                !tp_read_frame_header(p->control_fd, &type, &bytes) ||
                type != DS4_TP_FRAME_PING || bytes != sizeof(back) ||
                !tp_read_full(p->control_fd, &back, sizeof(back)) || back != seq) {
                fprintf(stderr, "ds4-tp: control ping to link %u failed\n", k);
                return 0;
            }
            ds4_tp_profile_note(DS4_TP_PROF_PING, tp_now_ms() - t0);
        }
    }
    return 1;
}

int ds4_tp_leader_health_check(ds4_tp *tp) {
    if (!tp || tp->rank != 0 || ds4_tp_failed(tp) || tp_stop_requested(tp)) return 0;
    static bool test_drop_done = false;
    const char *drop_env = !test_drop_done ? getenv("DS4_TEST_TP_DROP_CTRL") : NULL;
    if (drop_env && drop_env[0]) {
        test_drop_done = true;
        const bool drop_all = strcmp(drop_env, "all") == 0;
        for (uint32_t k = 0; k <= tp->n_peers; k++) {
            if (!drop_all && k != 0u) break;
            ds4_tp *p = tp_leader_link(tp, k);
            if (p->control_fd >= 0) shutdown(p->control_fd, SHUT_RDWR);
            if (p->data_fd >= 0) shutdown(p->data_fd, SHUT_RDWR);
        }
    }
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        uint32_t my_mask = 0u;
        bool had_armed = false;
#ifdef DS4_TP_HAVE_VERBS
        if (p->rdma_active) {
            my_mask = tp_rdma_live_mask(p);
            had_armed = tp_rdma_has_armed_recvs(p);
        }
#endif
        ds4_tp_reconf mine = {
            .magic = DS4_TP_MAGIC,
            .live_mask = my_mask,
            .tcp_fallback = tp_tcp_fallback_enabled() ? 1u : 0u,
            .reset_qps = had_armed ? 2u : 0u,
        };
        ds4_tp_reconf theirs = {0};
        int exchanged = 0;
        bool rehomed = false;
        for (int attempt = 0; attempt < 2 && !exchanged; attempt++) {
            tp_socket_set_io_timeout(p->control_fd, 2000);
            uint32_t type = 0, bytes = 0;
            if (tp_send_frame(p->control_fd, DS4_TP_FRAME_LINK_RECONF, &mine, sizeof(mine)) &&
                tp_read_frame_header(p->control_fd, &type, &bytes) &&
                type == DS4_TP_FRAME_LINK_RECONF && bytes == sizeof(theirs) &&
                tp_read_full(p->control_fd, &theirs, sizeof(theirs)) &&
                theirs.magic == DS4_TP_MAGIC) {
                exchanged = 1;
            }
            tp_socket_set_io_timeout(p->control_fd, 0);
            if (!exchanged && attempt == 0) {
                if (tp_stop_requested(tp) || !tp_link_can_rehome(p) || !tp_link_rehome_leader(tp, p)) break;
                rehomed = true;
            }
        }
        if (!exchanged) {
            if (!tp_stop_requested(tp))
                fprintf(stderr, "ds4-tp: idle health check to link %u failed\n", k);
            ds4_tp_mark_failed(tp);
            return 0;
        }
        bool link_changed = rehomed;
#ifdef DS4_TP_HAVE_VERBS
        if (p->rdma_active) {
            const uint32_t full_mask = p->n_cables >= 32u ? ~0u : ((1u << p->n_cables) - 1u);
            const uint32_t agreed = mine.live_mask & theirs.live_mask;
            const bool retired = agreed != full_mask;
            if (retired) {
                link_changed = true;
                const bool use_tcp = mine.tcp_fallback != 0u && theirs.tcp_fallback != 0u;
                if (!tp_rdma_retire_cables(p, agreed, use_tcp)) {
                    ds4_tp_mark_failed(tp);
                    return 0;
                }
            }
            if (p->rdma_active && tp_rdma_reconf_needs_reset(mine.reset_qps, theirs.reset_qps, retired)) {
                link_changed = true;
                if (!tp_rdma_reset_surviving_qps(p)) {
                    ds4_tp_mark_failed(tp);
                    return 0;
                }
            }
        }
#endif
        if (link_changed) {
            tp->native_batch.count = 0;
            tp->native_batch.cached_step = false;
            tp_native_cache_invalidate(tp);
        }
    }
    return 1;
}

int ds4_tp_worker_handle_link_reconf(ds4_tp *tp, const void *blob, uint64_t bytes) {
    if (!tp || !blob || bytes != sizeof(ds4_tp_reconf)) return 0;
    ds4_tp_reconf theirs;
    memcpy(&theirs, blob, sizeof(theirs));
    if (theirs.magic != DS4_TP_MAGIC) return 0;
    uint32_t my_mask = 0u;
    bool had_armed = false;
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) {
        my_mask = tp_rdma_live_mask(tp);
        had_armed = tp_rdma_has_armed_recvs(tp);
    }
#endif
    ds4_tp_reconf mine = {
        .magic = DS4_TP_MAGIC,
        .live_mask = my_mask,
        .tcp_fallback = tp_tcp_fallback_enabled() ? 1u : 0u,
        .reset_qps = had_armed ? 2u : 0u,
    };
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_LINK_RECONF, &mine, sizeof(mine))) {
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: link reconfiguration reply failed\n");
        return 0;
    }
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) {
        const uint32_t full_mask = tp->n_cables >= 32u ? ~0u : ((1u << tp->n_cables) - 1u);
        const uint32_t agreed = mine.live_mask & theirs.live_mask;
        const bool retired = agreed != full_mask;
        if (retired) {
            const bool use_tcp = mine.tcp_fallback != 0u && theirs.tcp_fallback != 0u;
            if (!tp_rdma_retire_cables(tp, agreed, use_tcp)) {
                ds4_tp_mark_failed(tp);
                return 0;
            }
        }
        if (tp->rdma_active && tp_rdma_reconf_needs_reset(mine.reset_qps, theirs.reset_qps, retired)) {
            if (!tp_rdma_reset_surviving_qps(tp)) {
                ds4_tp_mark_failed(tp);
                return 0;
            }
        }
    }
#endif
    return 1;
}

int ds4_tp_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash, char *err, size_t errlen) {
    struct { uint64_t seq; uint64_t hash; } mine = { seq, hash }, theirs;
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_HASH, &mine, sizeof(mine))) {
        tp_set_err(err, errlen, "tp: hash send failed");
        return 0;
    }
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_HASH || bytes != sizeof(theirs) ||
        !tp_read_full(tp->control_fd, &theirs, sizeof(theirs))) {
        tp_set_err(err, errlen, "tp: hash recv failed");
        return 0;
    }
    if (theirs.seq != seq || theirs.hash != hash) {
        tp_set_err(err, errlen,
                   "tp: LOCKSTEP DIVERGENCE: local seq %llu hash %016llx, peer seq %llu hash %016llx",
                   (unsigned long long)seq, (unsigned long long)hash,
                   (unsigned long long)theirs.seq, (unsigned long long)theirs.hash);
        return -1;
    }
    return 1;
}

int ds4_tp_leader_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash,
                             char *err, size_t errlen) {
    for (uint32_t k = 0; k <= tp->n_peers; k++) {
        ds4_tp *p = tp_leader_link(tp, k);
        struct { uint64_t seq; uint64_t hash; } mine = { seq, hash }, theirs;
        if (!tp_send_frame(p->control_fd, DS4_TP_FRAME_HASH, &mine, sizeof(mine))) {
            tp_set_err(err, errlen, "tp: hash send failed");
            return 0;
        }
        uint32_t type = 0, bytes = 0;
        if (!tp_read_frame_header(p->control_fd, &type, &bytes) ||
            type != DS4_TP_FRAME_HASH || bytes != sizeof(theirs) ||
            !tp_read_full(p->control_fd, &theirs, sizeof(theirs))) {
            tp_set_err(err, errlen, "tp: hash recv failed");
            return 0;
        }
        if (theirs.seq != seq || theirs.hash != hash) {
            tp_set_err(err, errlen,
                       "tp: LOCKSTEP DIVERGENCE: local seq %llu hash %016llx, "
                       "worker %u seq %llu hash %016llx",
                       (unsigned long long)seq, (unsigned long long)hash, k + 1u,
                       (unsigned long long)theirs.seq, (unsigned long long)theirs.hash);
            return -1;
        }
    }
    return 1;
}

typedef struct {
    uint64_t id;
    ds4_session *session;
} ds4_tp_worker_session;

typedef struct {
    ds4_tp_worker_session *v;
    uint32_t len;
    uint32_t cap;
} ds4_tp_worker_sessions;

static int tp_worker_session_index(const ds4_tp_worker_sessions *sessions,
                                   uint64_t id) {
    if (!sessions || id == 0) return -1;
    for (uint32_t i = 0; i < sessions->len; i++) {
        if (sessions->v[i].id == id) return (int)i;
    }
    return -1;
}

static ds4_session *tp_worker_session_find(
        const ds4_tp_worker_sessions *sessions, uint64_t id) {
    const int index = tp_worker_session_index(sessions, id);
    return index >= 0 ? sessions->v[index].session : NULL;
}

static int tp_worker_session_add(ds4_tp_worker_sessions *sessions,
                                 uint64_t id, ds4_session *session) {
    if (!sessions || !session || id == 0 ||
        tp_worker_session_index(sessions, id) >= 0) return 0;
    if (sessions->len == sessions->cap) {
        uint32_t cap = sessions->cap ? sessions->cap * 2u : 8u;
        ds4_tp_worker_session *v =
            realloc(sessions->v, (size_t)cap * sizeof(*v));
        if (!v) return 0;
        sessions->v = v;
        sessions->cap = cap;
    }
    sessions->v[sessions->len++] = (ds4_tp_worker_session){ id, session };
    return 1;
}

static void tp_worker_session_remove(ds4_tp_worker_sessions *sessions,
                                     uint32_t index) {
    if (!sessions || index >= sessions->len) return;
    ds4_session_free(sessions->v[index].session);
    if (index + 1u < sessions->len) {
        memmove(&sessions->v[index], &sessions->v[index + 1u],
                (size_t)(sessions->len - index - 1u) * sizeof(sessions->v[0]));
    }
    sessions->len--;
}

static int tp_worker_send_logits(ds4_tp *tp, ds4_session *session,
                                 float *logits, int vocab) {
    if (!logits || vocab <= 0) return 0;
    uint32_t first = 0, count = 0;
    if (!ds4_engine_tp_vocab_range((uint32_t)ds4_tp_rank(tp), &first, &count) ||
        count == 0 || (uint64_t)first + count > (uint64_t)vocab) {
        ds4_log(stderr, DS4_LOG_ERROR,
                "tp worker: rank %d holds no rows of the vocabulary head\n", ds4_tp_rank(tp));
        return 0;
    }
    if (ds4_session_tp_copy_own_logits(session, logits, vocab) != vocab) {
        ds4_log(stderr, DS4_LOG_ERROR,
                "tp worker: this rank's logits could not be read for the leader\n");
        return 0;
    }
    if (!ds4_tp_send_logits_slice(tp, logits + first, count)) {
        ds4_log(stderr, DS4_LOG_ERROR,
                "tp worker: this rank's logits slice did not reach the leader\n");
        return 0;
    }
    return 1;
}

static int tp_worker_ack(ds4_tp *tp, uint64_t session_id, int status, const char *what) {
    if (ds4_tp_send_command_ack(tp, session_id, status)) return 1;
    ds4_log(stderr, DS4_LOG_ERROR,
            "tp worker: the %s acknowledgement did not reach the leader\n", what);
    return 0;
}

static bool tp_worker_map_native_items(const ds4_tp_worker_sessions *sessions,
                                       const ds4_tp_command *command,
                                       ds4_decode_item *items, int vocab) {
    for (uint32_t i = 0; i < command->n_items; i++) {
        const ds4_tp_batch_item *wire = &command->native_rows[i];
        if (wire->reserved || wire->token < 0 || wire->token >= vocab) return false;
        ds4_session *s = tp_worker_session_find(sessions, wire->session_id);
        if (!s) return false;
        for (uint32_t j = 0; j < i; j++) if (items[j].session == s) return false;
        items[i] = (ds4_decode_item){ .session = s, .token = wire->token };
    }
    return true;
}

static bool tp_worker_native_items_ready(const ds4_decode_item *items, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!ds4_session_checkpoint_valid(s) || ds4_session_pos(s) >= ds4_session_ctx(s))
            return false;
    }
    return true;
}

int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt) {
    char err[256] = "";
    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(engine),
        .model_id = (uint32_t)ds4_engine_model_id(engine),
        .n_layer = (uint32_t)ds4_engine_tp_layer_count(engine),
        .n_embd = (uint32_t)ds4_engine_embd_dim(engine),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(engine),
        .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(engine),
        .ctx_size = 0,
        .world = opt->workers,
    };
    ds4_engine_tp_gate_schedule(engine,
                                &id.gate_slot_start,
                                &id.gate_slot_step,
                                &id.gates_per_token,
                                id.gate_slot_mask);

    ds4_tp *tp = NULL;
    ds4_status_move(DS4_STATUS_DIALING);
    if (!ds4_tp_create(&tp, opt, &id, err, sizeof(err))) {
        ds4_status_failed("tp-connect", err);
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", err);
        return 1;
    }
    ds4_status_move(DS4_STATUS_LINKED);
    if (!ds4_engine_tp_bind(engine, tp, err, sizeof(err))) {
        ds4_status_failed("tp-bind", err);
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", err);
        ds4_tp_free(tp);
        return 1;
    }
    ds4_status_move(DS4_STATUS_BOUND);
    ds4_tp_worker_sessions sessions = {0};
    uint32_t sessions_made = 0;
    uint64_t session_bytes = 0;
    const int vocab = ds4_engine_vocab_size(engine);
    float *logits = ds4_engine_tp_vocab_split(engine) ?
        malloc((size_t)vocab * sizeof(*logits)) : NULL;
    if (ds4_engine_tp_vocab_split(engine) && !logits) {
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: logits buffer allocation failed\n");
        ds4_engine_tp_unbind(engine);
        ds4_tp_free(tp);
        return 1;
    }
    ds4_status_move(DS4_STATUS_SERVING);
    ds4_log(stderr, DS4_LOG_OK, "tp worker ready for mirrored sessions\n");

    int rc = 0;
    ds4_tokens prompt = {0};
    ds4_tp_native_batch *batch = &tp->native_batch;
    ds4_decode_item inline_prepared[2 * DS4_TP_BATCH_MAX_ROWS];
    ds4_decode_item *prepared_items = inline_prepared;
    ds4_decode_item *wide_prepared = NULL;
    ds4_tp_batch_item *wide_items = NULL;
    uint32_t wide_prepared_cap = 0, wide_cap = 0;
    bool checked_execution = false;
    uint64_t status_work = 0, status_prefill_rows = 0, status_decode_tokens = 0, status_decode_pending = 0;
    double status_last_t = tp_now_sec();
    while (1) {
        ds4_tp_command command;
        if (!tp_recv_command(tp, &command, sessions.len, &wide_items, &wide_cap, true, err, sizeof(err))) {
            ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", err);
            if (checked_execution || batch->count || command.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH ||
                command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS ||
                command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) ds4_tp_abort_native_batch(tp);
            rc = 1;
            break;
        }
        checked_execution = command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS ||
                            command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT;
        if (command.type == DS4_TP_FRAME_STOP) {
            ds4_log(stderr, DS4_LOG_DEFAULT, "tp worker: leader finished\n");
            ds4_status_move(DS4_STATUS_LEADER_FINISHED);
            ds4_tp_command_free(&command);
            break;
        }
        if (command.type == DS4_TP_FRAME_PING) {
            const uint64_t seq = command.seq;
            ds4_tp_command_free(&command);
            if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_PING, &seq, sizeof(seq))) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: the ping answer did not reach the leader\n");
                rc = 1;
                break;
            }
            continue;
        }
        if (command.type == DS4_TP_FRAME_LINK_RECONF) {
            const int ok_reconf = ds4_tp_worker_handle_link_reconf(tp, command.blob, command.blob_bytes);
            ds4_tp_command_free(&command);
            if (!ok_reconf) {
                rc = 1;
                break;
            }
            continue;
        }

        tp_set_batch_decode_active(tp, false);
        if (command.type != DS4_TP_FRAME_EVAL_BATCH_ROWS) {
            batch->count = 0;
            batch->at = 0;
        }

        if (command.type == DS4_TP_FRAME_SPLIT) {
            ds4_decode_move move;
            uint32_t epoch = 0;
            memcpy(&move, command.blob, sizeof(move));
            ds4_tp_command_free(&command);
            const int taken = ds4_engine_tp_split_apply(engine, &move, &epoch);
            if (!ds4_tp_send_split_echo(tp, epoch, !taken)) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: the decode split's echo did not reach the leader\n");
                rc = 1;
                break;
            }
            if (!taken) {
                ds4_tp_mark_failed(tp);
                rc = 1;
                break;
            }
            continue;
        }

        if (command.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH) {
            const uint32_t count = command.n_items;
            const uint32_t first_count = command.first_count;
            prepared_items = inline_prepared;
            if (count > 2 * DS4_TP_BATCH_MAX_ROWS) {
                if (count > wide_prepared_cap && (uint64_t)count * sizeof(*wide_prepared) <= SIZE_MAX) {
                    ds4_decode_item *v = realloc(wide_prepared, (size_t)count * sizeof(*v));
                    if (v) {
                        wide_prepared = v;
                        wide_prepared_cap = count;
                    }
                }
                prepared_items = count <= wide_prepared_cap ? wide_prepared : NULL;
            }
            int status = DS4_BATCH_ROWS_REFUSED;
            if (!prepared_items) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: cannot reserve native batch items\n");
                status = 1;
            } else if (!tp_worker_map_native_items(&sessions, &command, prepared_items, vocab)) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: invalid or unmapped native batch items\n");
                status = 1;
            } else if ((first_count == count || ds4_tp_native_batch_groups_enabled()) &&
                       tp_worker_native_items_ready(prepared_items, count)) {
                const uint32_t first = ds4_sessions_eval_batch_native_descriptor(
                    prepared_items, (int)first_count, engine);
                const uint32_t second = first_count == count ? 0 : ds4_sessions_eval_batch_native_descriptor(
                    prepared_items + first_count, (int)(count - first_count), engine);
                if (first == command.first_exec && second == command.second_exec) {
                    const ds4_tp_native_batch_check_header h = { { count, first_count }, first, second };
                    status = tp_native_batch_prepare(batch, command.native_rows, &h) ? 0 : 1;
                }
            }
            if (!tp_worker_ack(tp, 0, status, "native batch admission") || status == 1) {
                ds4_tp_abort_native_batch(tp);
                rc = 1;
                break;
            }
            continue;
        }

        if (command.type == DS4_TP_FRAME_SESSION_CREATE) {
            ds4_session *session = NULL;
            int status = 1;
            char why[200] = "";
            const bool room = ds4_session_room(sessions_made,
                                               ds4_session_admit_bytes(engine, (int)command.value, sessions_made,
                                                                       session_bytes),
                                               "rank", why, sizeof(why));
            if (!room) ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", why);
            const uint64_t before = ds4_gpu_current_allocated_size();
            if (room && command.session_id != 0 && command.value > 0 &&
                tp_worker_session_index(&sessions, command.session_id) < 0 &&
                ds4_session_create(&session, engine, command.value) == 0 &&
                tp_worker_session_add(&sessions, command.session_id, session)) {
                if (sessions_made++ < 2) {
                    const uint64_t after = ds4_gpu_current_allocated_size();
                    session_bytes = after > before ? after - before : 0;
                }
                ds4_session_gpu_warmup(session);
                status = 0;
            } else if (session) {
                ds4_session_free(session);
            }
            if (!tp_worker_ack(tp, command.session_id, status, "session")) {
                rc = 1;
            }
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        if (command.type == DS4_TP_FRAME_SESSION_DESTROY) {
            const int index = tp_worker_session_index(&sessions,
                                                      command.session_id);
            const int status = index >= 0 ? 0 : 1;
            if (index >= 0) tp_worker_session_remove(&sessions, (uint32_t)index);
            if (!tp_worker_ack(tp, command.session_id, status, "session end")) rc = 1;
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        ds4_session *session =
            tp_worker_session_find(&sessions, command.session_id);
        if (command.type != DS4_TP_FRAME_EVAL_BATCH &&
            command.type != DS4_TP_FRAME_MIXED_BATCH &&
            command.type != DS4_TP_FRAME_EVAL_BATCH_ROWS &&
            command.type != DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT && !session) {
            ds4_log(stderr, DS4_LOG_ERROR,
                    "tp worker: unknown session %llu for frame %d\n",
                    (unsigned long long)command.session_id,
                    (int)command.type);
            ds4_tp_command_free(&command);
            rc = 1;
            break;
        }

        uint64_t step_prefill_rows = 0;
        uint64_t step_decode_tokens = 0;
        if (command.type == DS4_TP_FRAME_SYNC ||
            command.type == DS4_TP_FRAME_SYNC_MULTIMODAL) {
            prompt.len = 0;
            for (uint32_t i = 0; i < command.n_tokens; i++) {
                ds4_tokens_push(&prompt, command.tokens[i]);
            }
            const int common = ds4_session_common_prefix(session, &prompt);
            int sync_rc = command.type == DS4_TP_FRAME_SYNC_MULTIMODAL ?
                ds4_session_sync_multimodal(session, &prompt,
                                            command.images, command.n_images,
                                            err, sizeof(err)) :
                ds4_session_sync(session, &prompt, err, sizeof(err));
            if (sync_rc == 0 || sync_rc == DS4_SESSION_SYNC_INTERRUPTED) {
                const int after = ds4_session_pos(session);
                if (after > common) step_prefill_rows = (uint64_t)(after - common);
            }
            if (!tp_worker_ack(tp, command.session_id, sync_rc, "prefill sync")) {
                rc = 1;
            } else if (sync_rc != 0 && sync_rc != DS4_SESSION_SYNC_INTERRUPTED &&
                       sync_rc != DS4_SESSION_SYNC_RANK_DROPPED) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker sync: %s\n", err);
                rc = 1;
            } else if (sync_rc == 0 && ds4_engine_tp_vocab_split(engine) &&
                       !tp_worker_send_logits(tp, session, logits, vocab)) {
                rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_EVAL) {
            ds4_session_tp_set_vocab_whole(session, command.whole != 0);
            if (ds4_session_eval(session, command.value, err, sizeof(err)) != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker eval: %s\n", err);
                rc = 1;
            } else {
                step_decode_tokens = 1u;
            }
        } else if (command.type == DS4_TP_FRAME_GLM_MTP) {
            ds4_session_tp_cycle_ack_id(session, command.session_id);
            ds4_session_tp_set_cycle_flags(session, command.spec_flags);
            int spec_rc = ds4_session_glm_tp_spec_cycle(
                session, command.value, command.limit, err, sizeof(err));
            ds4_session_tp_set_cycle_flags(session, 0);
            const bool acked = ds4_session_tp_take_cycle_ack(session);
            if ((!acked && !tp_worker_ack(tp, command.session_id,
                                          spec_rc < 0 ? 1 : -spec_rc, "speculative cycle")) ||
                spec_rc < 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker MTP: %s\n", err);
                rc = 1;
            } else if (ds4_session_tp_cycle_check_hash(session, spec_rc,
                                                       err, sizeof(err)) != 1) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker GLM MTP: %s\n", err);
                rc = 1;
            } else {
                step_decode_tokens = (uint64_t)(spec_rc > 0 ? spec_rc : 1);
            }
        } else if (command.type == DS4_TP_FRAME_VERIFY) {
            const int before = ds4_session_pos(session);
            int spec_rc = ds4_session_tp_spec_cycle(session, command.tokens,
                                                    (int)command.n_tokens,
                                                    err, sizeof(err));
            if (spec_rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker verify: %s\n", err);
                rc = 1;
            } else {
                const int after = ds4_session_pos(session);
                step_decode_tokens = after > before ? (uint64_t)(after - before) :
                    (command.n_tokens ? 1u : 0u);
            }
        } else if (command.type == DS4_TP_FRAME_REWIND) {
            ds4_session_rewind(session, command.value);
        } else if (command.type == DS4_TP_FRAME_INVALIDATE) {
            ds4_session_invalidate(session);
        } else if (command.type == DS4_TP_FRAME_STATE_PUSH) {
            tp_worker_state_load_ctx load_ctx = { .session = session, .target_only = false };
            int load_rc = 1;
            const int wire_ok = tp_worker_recv_state_push_stream(
                tp->control_fd, command.blob_bytes, tp_worker_state_load_cb, &load_ctx,
                &load_rc, err, sizeof(err));
            if (!wire_ok) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker checkpoint restore: %s\n", err);
                rc = 1;
            } else {
                if (load_rc != 0) ds4_log(stderr, DS4_LOG_ERROR, "tp worker checkpoint restore: %s\n", err);
                const int status = load_rc != 0 ? 1 : load_ctx.target_only ? DS4_TP_STATE_TARGET_ONLY : 0;
                if (!tp_worker_ack(tp, command.session_id, status, "checkpoint restore")) rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_STATE_TARGET_ONLY) {
            ds4_session_tp_set_restore_target_only(session);
            if (!tp_worker_ack(tp, command.session_id, 0, "target-only checkpoint")) rc = 1;
        } else if (command.type == DS4_TP_FRAME_STATE_PULL) {
            uint8_t *state = NULL;
            uint64_t state_bytes = 0;
            if (ds4_session_tp_local_state(session, &state, &state_bytes, err, sizeof(err)) != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker checkpoint state: %s\n", err);
                free(state);
                state = NULL;
                state_bytes = 0;
            }
            if (!ds4_tp_send_state_data(tp, state, state_bytes)) rc = 1;
            free(state);
        } else if (command.type == DS4_TP_FRAME_VOCAB_FETCH) {
            if (!ds4_session_tp_send_vocab_slice(session, err, sizeof(err))) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker vocabulary: %s\n", err);
                rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS) {
            const uint32_t count = command.n_items;
            ds4_decode_item *items = batch->count ? prepared_items + batch->at : NULL;
            const uint32_t exec = batch->at ? batch->second_exec : batch->first_exec;
            err[0] = '\0';
            if (!tp_native_batch_matches(batch, command.native_rows, count) ||
                !tp_worker_native_items_ready(items, count) ||
                ds4_sessions_eval_batch_native_descriptor(items, (int)count, engine) != exec) {
                tp_set_err(err, sizeof(err), "native batch rows no longer match their admission");
                rc = 1;
            } else {
                tp_set_batch_decode_active(tp, true);
                const int rows_rc = ds4_sessions_eval_batch_native_rows(items, (int)count, engine,
                                                                        NULL, NULL, exec, err, sizeof(err));
                tp_set_batch_decode_active(tp, false);
                if (rows_rc != 0 || !tp_worker_ack(tp, 0, 0, "native batch rows")) {
                    rc = 1;
                } else if (ds4_engine_tp_vocab_split(engine)) {
                    for (uint32_t i = 0; rc == 0 && i < count; i++) {
                        if (!tp_worker_send_logits(tp, items[i].session, logits, vocab)) rc = 1;
                    }
                }
            }
            if (rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", err[0] ? err : "native batch rows failed");
                ds4_tp_abort_native_batch(tp);
            } else {
                tp_native_batch_advance(batch, count);
                step_decode_tokens = (uint64_t)count;
            }
        } else if (command.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT) {
            const uint32_t count = command.n_items;
            const uint32_t exec = command.first_exec;
            prepared_items = inline_prepared;
            if (count > 2u * DS4_TP_BATCH_MAX_ROWS) {
                if (count > wide_prepared_cap && (uint64_t)count * sizeof(*wide_prepared) <= SIZE_MAX) {
                    ds4_decode_item *v = realloc(wide_prepared, (size_t)count * sizeof(*v));
                    if (v) {
                        wide_prepared = v;
                        wide_prepared_cap = count;
                    }
                }
                prepared_items = count <= wide_prepared_cap ? wide_prepared : NULL;
            }
            err[0] = '\0';
            if (!prepared_items ||
                !tp_worker_map_native_items(&sessions, &command, prepared_items, vocab) ||
                !tp_worker_native_items_ready(prepared_items, count) ||
                ds4_sessions_eval_batch_native_descriptor(prepared_items, (int)count, engine) != exec) {
                tp_set_err(err, sizeof(err), "direct native batch rows do not match worker admission");
                rc = 1;
            } else {
                tp_set_batch_decode_active(tp, true);
                const int rows_rc = ds4_sessions_eval_batch_native_rows(prepared_items, (int)count, engine,
                                                                        NULL, NULL, exec, err, sizeof(err));
                tp_set_batch_decode_active(tp, false);
                if (rows_rc != 0 || !tp_worker_ack(tp, 0, 0, "native batch rows")) {
                    rc = 1;
                } else if (ds4_engine_tp_vocab_split(engine)) {
                    for (uint32_t i = 0; rc == 0 && i < count; i++) {
                        if (!tp_worker_send_logits(tp, prepared_items[i].session, logits, vocab)) rc = 1;
                    }
                }
            }
            if (rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s\n", err[0] ? err : "native batch rows failed");
                ds4_tp_abort_native_batch(tp);
            } else {
                step_decode_tokens = (uint64_t)count;
            }
        } else if (command.type == DS4_TP_FRAME_EVAL_BATCH ||
                   command.type == DS4_TP_FRAME_MIXED_BATCH) {
            ds4_decode_item *items =
                calloc(command.n_items, sizeof(*items));
            bool mapped = items != NULL;
            for (uint32_t i = 0; mapped && i < command.n_items; i++) {
                items[i].session = tp_worker_session_find(
                    &sessions, command.items[i].session_id);
                items[i].token = command.items[i].token;
                mapped = items[i].session != NULL;
            }
            ds4_session *prefill = NULL;
            int prefill_common = 0;
            if (mapped && command.type == DS4_TP_FRAME_MIXED_BATCH) {
                prefill = tp_worker_session_find(&sessions,
                                                 command.session_id);
                mapped = prefill != NULL;
                prompt.len = 0;
                for (uint32_t i = 0; mapped && i < command.n_tokens; i++) {
                    ds4_tokens_push(&prompt, command.tokens[i]);
                }
                if (mapped) prefill_common = ds4_session_common_prefix(prefill, &prompt);
            }
            int batch_rc = 1;
            if (mapped && command.type == DS4_TP_FRAME_EVAL_BATCH) {
                tp_set_batch_decode_active(tp, true);
                batch_rc = ds4_sessions_eval_batch(
                    items, (int)command.n_items, err, sizeof(err));
                tp_set_batch_decode_active(tp, false);
            } else if (mapped) {
                tp_set_batch_decode_active(tp, true);
                batch_rc = ds4_sessions_eval_batch_with_prefill(
                    items, (int)command.n_items, prefill, &prompt,
                    err, sizeof(err));
                tp_set_batch_decode_active(tp, false);
            }
            if (!tp_worker_ack(tp, command.session_id, batch_rc, "batch")) {
                rc = 1;
            } else if (batch_rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR,
                        "tp worker batch: %s\n", err[0] ? err : "failed");
                rc = 1;
            } else {
                if (prefill) {
                    const int after = ds4_session_pos(prefill);
                    if (after > prefill_common) step_prefill_rows = (uint64_t)(after - prefill_common);
                }
                step_decode_tokens = (uint64_t)command.n_items;
                bool worker_spec_spans = command.type == DS4_TP_FRAME_EVAL_BATCH && command.n_items >= 2u;
                if (worker_spec_spans) {
                    bool any_repeat = false;
                    for (uint32_t i = 1; i < command.n_items; i++) {
                        if (command.items[i].session_id == command.items[i - 1u].session_id) {
                            any_repeat = true;
                            break;
                        }
                    }
                    worker_spec_spans = any_repeat;
                }
                if (!worker_spec_spans && ds4_engine_tp_vocab_split(engine)) {
                    if (prefill &&
                        !tp_worker_send_logits(tp, prefill, logits, vocab)) {
                        rc = 1;
                    }
                    for (uint32_t i = 0; rc == 0 && i < command.n_items; i++) {
                        if (!tp_worker_send_logits(tp, items[i].session,
                                                   logits, vocab)) rc = 1;
                    }
                }
            }
            free(items);
        } else {
            ds4_log(stderr, DS4_LOG_ERROR, "tp worker: unexpected frame %d\n",
                    (int)command.type);
            rc = 1;
        }
        ds4_tp_command_free(&command);
        if (rc != 0) break;
        if (step_prefill_rows || step_decode_tokens) {
            status_prefill_rows += step_prefill_rows;
            status_decode_tokens += step_decode_tokens;
            status_decode_pending += step_decode_tokens;
            const double now = tp_now_sec();
            if (step_prefill_rows > 0 || status_decode_pending >= 16u ||
                (status_decode_pending > 0 && now - status_last_t >= 1.0)) {
                status_work++;
                status_decode_pending = 0;
                status_last_t = now;
                ds4_status_progress(status_work, status_prefill_rows, status_decode_tokens);
            }
        }
        ds4_tp_decode_figure figure;
        if (ds4_engine_tp_decode_figure_due(engine, &figure) && !ds4_tp_send_decode_figure(tp, &figure)) {
            ds4_log(stderr, DS4_LOG_ERROR, "tp worker: its decode figure did not reach the leader\n");
            rc = 1;
            break;
        }
    }
    ds4_tokens_free(&prompt);
    free(wide_items);
    free(wide_prepared);
    while (sessions.len != 0) {
        tp_worker_session_remove(&sessions, sessions.len - 1u);
    }
    free(sessions.v);
    free(logits);
    ds4_engine_tp_unbind(engine);
    ds4_tp_free(tp);
    if (rc != 0) ds4_status_failed("tp-worker", err[0] ? err : "the tensor-parallel worker stopped");
    else ds4_status_move(DS4_STATUS_EXITED);
    return rc;
}
