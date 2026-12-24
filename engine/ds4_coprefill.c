#include "ds4_link_auth.h"
#include "ds4_distributed.h"
#include "ds4_gpu.h"
#include "ds4_peer_socket.h"
#include "ds4_internal.h"
#include "ds4_status.h"

#include <arpa/inet.h>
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

#define DS4_HELPER_VERSION 8u
#define DS4_HELPER_FRAME_WORDS 16u
#define DS4_HELPER_HELLO_WORDS 11u
#define DS4_HELPER_SYNC_WORDS 5u
#define DS4_HELPER_CHUNK_WORDS 3u
#define DS4_HELPER_RELAY_CHUNK_WORDS 4u
#define DS4_HELPER_PIECE_WORDS 7u
#define DS4_HELPER_DONE_WORDS 1u
#define DS4_HELPER_IMAGES_WORDS 3u
#define DS4_HELPER_REPLY_WORDS 3u
_Static_assert(DS4_HELPER_HELLO_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill HELLO outgrows a frame");
_Static_assert(DS4_HELPER_SYNC_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill SYNC outgrows a frame");
_Static_assert(DS4_HELPER_CHUNK_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill CHUNK outgrows a frame");
_Static_assert(DS4_HELPER_PIECE_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill piece CHUNK outgrows a frame");
_Static_assert(DS4_HELPER_DONE_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill DONE outgrows a frame");
_Static_assert(DS4_HELPER_IMAGES_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill IMAGES outgrows a frame");
_Static_assert(DS4_HELPER_REPLY_WORDS <= DS4_HELPER_FRAME_WORDS, "the co-prefill reply outgrows a frame");
#define DS4_HELPER_WINDOW 2u
#define DS4_HELPER_CARRY_MIN 256u

typedef struct {
    int fd;
    ds4_dist_bulk *bulk;
} ds4_helper_link;

struct ds4_helper {
    ds4_helper_link link;
    ds4_engine *engine;
    uint32_t layer_start;
    uint32_t first;
    uint32_t layers;
    uint64_t row_values;
    uint64_t image_width;
    ds4_tp_vision_wire *images_sent;
    uint32_t images_sent_n;
    int *held;
    uint32_t held_len;
    uint32_t held_cap;
    bool failed;
    uint8_t *blob;
    uint64_t blob_cap;
    float *hidden;
    uint64_t hidden_cap;
    const ds4_session *session;
    uint32_t session_generation;
};

static bool helper_grow(void **buf, uint64_t *cap, uint64_t want) {
    if (*cap >= want) return true;
    void *grown = realloc(*buf, (size_t)want);
    if (!grown) return false;
    *buf = grown;
    *cap = want;
    return true;
}

static int helper_write_frame(int fd, uint32_t type, const uint32_t *words, uint32_t n, const int *tokens,
                              uint32_t n_tokens) {
    const uint64_t bytes = ((uint64_t)n + n_tokens) * sizeof(uint32_t);
    if (n > DS4_HELPER_FRAME_WORDS || bytes > UINT32_MAX || dist_write_frame_header(fd, type, (uint32_t)bytes) != 0)
        return -1;
    uint32_t wire[1024];
    for (uint32_t i = 0; i < n; i++) wire[i] = htonl(words[i]);
    if (n && dist_write_full(fd, wire, (size_t)n * sizeof(wire[0])) != 0) return -1;
    for (uint32_t at = 0; at < n_tokens;) {
        const uint32_t part = n_tokens - at < 1024u ? n_tokens - at : 1024u;
        for (uint32_t i = 0; i < part; i++) wire[i] = htonl((uint32_t)tokens[at + i]);
        if (dist_write_full(fd, wire, (size_t)part * sizeof(wire[0])) != 0) return -1;
        at += part;
    }
    return 0;
}

static int helper_read_body(int fd, uint32_t bytes, uint32_t *words, uint32_t n, int **tokens, uint32_t *n_tokens,
                            char *err, size_t errlen) {
    if (bytes < n * sizeof(uint32_t) || (bytes - n * sizeof(uint32_t)) % sizeof(uint32_t) != 0) {
        if (errlen) snprintf(err, errlen, "a co-prefill frame of %u bytes does not hold its %u words", bytes, n);
        return -1;
    }
    uint32_t wire[DS4_HELPER_FRAME_WORDS];
    if (n > DS4_HELPER_FRAME_WORDS || (n && dist_read_full(fd, wire, n * sizeof(wire[0])) <= 0)) {
        if (errlen) snprintf(err, errlen, "a co-prefill frame was cut short");
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) words[i] = ntohl(wire[i]);
    const uint32_t count = (bytes - n * (uint32_t)sizeof(uint32_t)) / (uint32_t)sizeof(uint32_t);
    if (n_tokens) *n_tokens = count;
    if (!tokens) return count == 0 ? 0 : -1;
    *tokens = count ? malloc((size_t)count * sizeof(int)) : NULL;
    if (count && !*tokens) return -1;
    if (count && dist_read_full(fd, *tokens, (size_t)count * sizeof(int)) <= 0) {
        free(*tokens);
        *tokens = NULL;
        if (errlen) snprintf(err, errlen, "a co-prefill frame's token ids were cut short");
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) (*tokens)[i] = (int)ntohl((uint32_t)(*tokens)[i]);
    return 0;
}

static int helper_read_frame(int fd, uint32_t want, uint32_t *words, uint32_t n, int **tokens, uint32_t *n_tokens,
                             char *err, size_t errlen, bool *peer_error) {
    uint32_t type = 0, bytes = 0;
    if (peer_error) *peer_error = false;
    if (errlen) err[0] = '\0';
    if (dist_read_frame_header(fd, &type, &bytes, err, errlen) <= 0) {
        if (errlen && !err[0]) snprintf(err, errlen, "the other machine closed the co-prefill connection");
        return -1;
    }
    if (type == DS4_DIST_MSG_ERROR) {
        if (peer_error) *peer_error = true;
        char said[512];
        const uint32_t keep = bytes < sizeof(said) - 1u ? bytes : (uint32_t)sizeof(said) - 1u;
        if (dist_read_full(fd, said, keep) <= 0) said[0] = '\0';
        else said[keep] = '\0';
        if (errlen) snprintf(err, errlen, "the co-prefill helper said: %s", said);
        return -1;
    }
    if (type != want) {
        if (errlen) snprintf(err, errlen, "expected co-prefill frame %u, got frame %u", want, type);
        return -1;
    }
    return helper_read_body(fd, bytes, words, n, tokens, n_tokens, err, errlen);
}

static int helper_send_data(ds4_helper_link *l, const void *buf, uint64_t bytes) {
    if (bytes == 0) return 0;
    if (l->bulk) return ds4_tp_big_gate_exchange_sizes(l->bulk->tp, 0u, ++l->bulk->seq, buf, bytes, NULL, 0) ? 0 : -1;
    return dist_write_full(l->fd, buf, (size_t)bytes);
}

static int helper_recv_data(ds4_helper_link *l, void *buf, uint64_t bytes) {
    if (bytes == 0) return 0;
    if (l->bulk) return ds4_tp_big_gate_exchange_sizes(l->bulk->tp, 0u, ++l->bulk->seq, NULL, 0, buf, bytes) ? 0 : -1;
    return dist_read_full(l->fd, buf, (size_t)bytes) > 0 ? 0 : -1;
}

typedef struct {
    uint32_t token_set;
    uint8_t nonce[DS4_LINK_NONCE];
} helper_auth_wire;

static int helper_auth_exchange(int fd, uint32_t me, uint32_t them, char *err, size_t errlen) {
    uint8_t tok[32];
    const int token = ds4_link_token(tok);
    memset(tok, 0, sizeof(tok));
    if (token < 0) {
        if (errlen) snprintf(err, errlen, "co-prefill hello: DS4_TP_TOKEN is not 64 hex digits");
        return -1;
    }
    helper_auth_wire mine = { htonl(token == 1 ? 1u : 0u), { 0 } }, theirs;
    ds4_link_nonce(mine.nonce);
    if (dist_write_full(fd, &mine, sizeof(mine)) != 0 || dist_read_full(fd, &theirs, sizeof(theirs)) <= 0) {
        if (errlen) snprintf(err, errlen, "co-prefill hello: failed to exchange authentication handshake");
        return -1;
    }
    return ds4_link_prove(fd, "ds4 helper v1", "co-prefill hello", token == 1 ? 1u : 0u, ntohl(theirs.token_set),
                          me, them, mine.nonce, theirs.nonce, err, errlen) ? 0 : -1;
}

int ds4_helper_connect(ds4_helper **out, ds4_engine *e, const ds4_helper_options *opt, char *err, size_t errlen) {
    *out = NULL;
    const uint32_t layers = (uint32_t)ds4_engine_layer_count(e);
    if (!opt || !opt->host || opt->port <= 0 || opt->first == 0 || opt->layer_start >= opt->first ||
        opt->first >= layers) {
        if (errlen) snprintf(err, errlen, "co-prefill needs a host, a port and a first layer of 1..%u", layers - 1u);
        return 1;
    }
    {
        uint8_t tok[32];
        const int token = ds4_link_token(tok);
        memset(tok, 0, sizeof(tok));
        if (token < 0) {
            if (errlen) snprintf(err, errlen, "co-prefill hello: DS4_TP_TOKEN is not 64 hex digits");
            return 1;
        }
    }
    const uint64_t row_values = ds4_engine_hidden_f32_values(e);
    uint32_t hashes[32] = {0};
    const uint32_t nvars = ds4_engine_helper_env(e, hashes, 32u);
    uint32_t fingerprint[4] = {0};
    ds4_engine_helper_fingerprint(e, fingerprint, 4u);
    const uint32_t hello[DS4_HELPER_HELLO_WORDS] = { DS4_HELPER_VERSION, opt->first, layers, (uint32_t)row_values,
                                                     (uint32_t)opt->ctx_size, nvars, opt->layer_start, fingerprint[0],
                                                     fingerprint[1], fingerprint[2], fingerprint[3] };
    int fd = -1;
    char last[512] = "";
    const double deadline = dist_now_sec() + 300.0;
    uint32_t attempt = 0;
    for (;;) {
        int last_errno = 0;
        if (errlen) err[0] = '\0';
        fd = dist_connect_host_list(opt->host, opt->port, (attempt % 5u) == 4u, &last_errno, err, errlen);
        attempt++;
        if (fd >= 0) {
            struct timeval wait = { .tv_sec = 1, .tv_usec = 0 };
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
            bool peer_error = false;
            uint32_t status = 1;
            int write_errno = 0, read_errno = 0;
            const int wrote = helper_write_frame(fd, DS4_DIST_MSG_HELPER_HELLO, hello, DS4_HELPER_HELLO_WORDS,
                                                 (const int *)hashes, nvars);
            write_errno = errno;
            const int auth = wrote == 0 ? helper_auth_exchange(fd, 0u, 1u, err, errlen) : -1;
            if (wrote == 0 && auth != 0 && err && ds4_link_auth_error(err)) {
                close(fd);
                return 1;
            }
            const int read = wrote == 0 && auth == 0 ?
                helper_read_frame(fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, NULL, err, errlen,
                                  &peer_error) : -1;
            read_errno = errno;
            if (wrote == 0 && auth == 0 && read == 0 && status == 0) break;
            if (peer_error) {
                close(fd);
                return 1;
            }
            if (wrote == 0 && auth == 0 && read == 0) {
                if (errlen) snprintf(err, errlen, "the co-prefill helper returned status %u for the hello", status);
                close(fd);
                return 1;
            }
            const bool timed_out = wrote == 0 && err && err[0] &&
                (strstr(err, "failed to read frame header") != NULL ||
                 strstr(err, "a co-prefill frame was cut short") != NULL ||
                 strstr(err, "failed to exchange authentication handshake") != NULL) &&
                (read_errno == EAGAIN || read_errno == EWOULDBLOCK || read_errno == ETIMEDOUT);
            if (wrote == 0 && err && err[0] && !timed_out &&
                strstr(err, "failed to read frame header") == NULL &&
                strstr(err, "a co-prefill frame was cut short") == NULL &&
                strstr(err, "failed to exchange authentication handshake") == NULL &&
                strstr(err, "the other machine closed") == NULL) {
                close(fd);
                return 1;
            }
            if (timed_out)
                snprintf(last, sizeof(last), "the co-prefill helper did not answer within 1 second");
            else if (wrote != 0)
                snprintf(last, sizeof(last), "the co-prefill helper reset the connection (%s)",
                         strerror(write_errno ? write_errno : ECONNRESET));
            else if (err && err[0])
                snprintf(last, sizeof(last), "%s", err);
            else
                snprintf(last, sizeof(last), "the co-prefill helper closed the connection before answering");
            close(fd);
            fd = -1;
        } else {
            if (!dist_connect_errno_retryable(last_errno)) return 1;
            snprintf(last, sizeof(last), "%s",
                     err && err[0] ? err : "the co-prefill helper is not accepting connections");
        }
        if (dist_now_sec() >= deadline) {
            if (errlen) snprintf(err, errlen, "%s (gave up after 300 s)", last);
            return 1;
        }
        fprintf(stderr, "ds4: co-prefill: waiting for the helper at %s:%d (%s); retrying\n",
                opt->host, opt->port, last);
        struct timespec ts = { .tv_sec = 1, .tv_nsec = 0 };
        while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
    }
    struct timeval none = { .tv_sec = 0, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &none, sizeof(none));
    ds4_peer_socket_watch(fd);
    ds4_dist_bulk *bulk = NULL;
    if (dist_bulk_dial(fd, opt->transport, opt->rdma_device, opt->rdma_gid_index, opt->rdma_gid_index_set,
                       opt->layer_start, opt->first - 1u, opt->first, layers - 1u, &bulk, err, errlen) != 0) {
        close(fd);
        return 1;
    }
    ds4_helper *h = calloc(1, sizeof(*h));
    if (!h) {
        dist_bulk_unref(bulk);
        close(fd);
        if (errlen) snprintf(err, errlen, "out of memory for co-prefill");
        return 1;
    }
    h->link.fd = fd;
    h->link.bulk = bulk;
    h->engine = e;
    h->layer_start = opt->layer_start;
    h->first = opt->first;
    h->layers = layers;
    h->row_values = row_values;
    h->image_width = (uint64_t)ds4_engine_embd_dim(e);
    fprintf(stderr, "ds4: co-prefill helper at %s:%d runs layers %u:%u of each prompt chunk; this machine runs %u:%u "
                    "and decodes\n", opt->host, opt->port, opt->layer_start, opt->first - 1u, opt->first, layers - 1u);
    *out = h;
    return 0;
}

void ds4_helper_free(ds4_helper *h) {
    if (!h) return;
    dist_bulk_unref(h->link.bulk);
    if (h->link.fd >= 0) close(h->link.fd);
    free(h->held);
    free(h->blob);
    free(h->hidden);
    free(h->images_sent);
    free(h);
}

static int helper_fail(ds4_helper *h, const char *why) {
    if (!h) return 1;
    if (!h->failed) {
        fprintf(stderr, "ds4: co-prefill helper dropped: %s; this machine runs every layer from here\n", why);
        h->failed = true;
        dist_bulk_unref(h->link.bulk);
        h->link.bulk = NULL;
        if (h->link.fd >= 0) close(h->link.fd);
        h->link.fd = -1;
        ds4_status_move(DS4_STATUS_SERVING_ALONE);
    }
    return 1;
}

bool ds4_helper_health_check(ds4_helper *h) {
    if (!h || h->failed || h->link.fd < 0) return false;
    struct timeval wait = { .tv_sec = 2, .tv_usec = 0 };
    setsockopt(h->link.fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
    setsockopt(h->link.fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof(wait));
    uint32_t status = 1u;
    char err[256] = "";
    const bool ok = helper_write_frame(h->link.fd, DS4_DIST_MSG_HELPER_PING, NULL, 0u, NULL, 0u) == 0 &&
        helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS,
                          NULL, NULL, err, sizeof(err), NULL) == 0 &&
        status == 0u;
    struct timeval none = { .tv_sec = 0, .tv_usec = 0 };
    setsockopt(h->link.fd, SOL_SOCKET, SO_RCVTIMEO, &none, sizeof(none));
    setsockopt(h->link.fd, SOL_SOCKET, SO_SNDTIMEO, &none, sizeof(none));
    if (!ok) {
        helper_fail(h, err[0] ? err : "the helper did not answer the health check");
        return false;
    }
    return true;
}

static bool helper_hold(ds4_helper *h, const int *tokens, uint32_t from, uint32_t to) {
    if (to > h->held_cap) {
        void *grown = realloc(h->held, (size_t)to * sizeof(int));
        if (!grown) return false;
        h->held = grown;
        h->held_cap = to;
    }
    memcpy(h->held + from, tokens + from, (size_t)(to - from) * sizeof(int));
    h->held_len = to;
    return true;
}

static int helper_sync(ds4_helper *h, ds4_session *s, const int *tokens, uint32_t from, uint32_t pos0,
                       char *err, size_t errlen) {
    const uint64_t lower = pos0 > from
        ? ds4_session_helper_sync_range_bytes(s, h->layer_start, h->first, from, pos0 - from)
        : 0;
    const uint64_t tail = ds4_session_helper_seat_bytes(s, from, pos0);
    if (!tail || !helper_grow((void **)&h->blob, &h->blob_cap, lower + tail)) {
        if (errlen) snprintf(err, errlen, "the co-prefill helper's state for tokens %u..%u could not be sized", from, pos0);
        return -1;
    }
    if ((lower && ds4_session_helper_export_sync_range(s, h->layer_start, h->first, from, pos0 - from, h->blob, err, errlen) != 0) ||
        ds4_session_helper_export_seat(s, from, pos0, h->blob + lower, err, errlen) != 0)
        return -1;
    const uint32_t words[DS4_HELPER_SYNC_WORDS] = { from, pos0, (uint32_t)(lower >> 32), (uint32_t)lower, (uint32_t)tail };
    uint32_t status = 1;
    if (helper_write_frame(h->link.fd, DS4_DIST_MSG_HELPER_SYNC, words, DS4_HELPER_SYNC_WORDS, tokens, pos0) != 0 ||
        helper_send_data(&h->link, h->blob, lower + tail) != 0 ||
        helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, NULL, err, errlen,
                          NULL) != 0 ||
        status != 0) {
        if (errlen && !err[0]) snprintf(err, errlen, "the co-prefill helper did not take tokens %u..%u", from, pos0);
        return -1;
    }
    if (!helper_hold(h, tokens, 0, pos0)) return -1;
    fprintf(stderr, "ds4: co-prefill helper seated at token %u (%u from this machine, %.1f MiB)\n", pos0, pos0 - from,
            (double)(lower + tail) / (1024.0 * 1024.0));
    return 0;
}

static int helper_images(ds4_helper *h, ds4_session *s, uint32_t pos0, char *err, size_t errlen) {
    const ds4_vision_span *spans = NULL;
    const size_t all = ds4_session_helper_images(s, &spans);
    size_t first = 0;
    while (first < all && (uint64_t)spans[first].token_start + spans[first].embedding.token_count <= pos0) first++;
    const uint32_t count = (uint32_t)(all - first);
    ds4_tp_vision_wire *wires = count ? calloc(count, sizeof(*wires)) : NULL;
    if (count && !wires) {
        if (errlen) snprintf(err, errlen, "out of memory for the prompt's image table");
        return -1;
    }
    uint64_t bytes = (uint64_t)count * sizeof(*wires);
    for (uint32_t i = 0; i < count; i++) {
        const ds4_vision_span *sp = &spans[first + i];
        wires[i] = ds4_tp_vision_wire_encode(sp, (uint32_t)h->image_width);
        bytes += (uint64_t)sp->embedding.token_count * h->image_width * sizeof(float);
    }
    if (count == h->images_sent_n && (!count || !memcmp(wires, h->images_sent, (size_t)count * sizeof(*wires)))) {
        free(wires);
        return 0;
    }
    if (!helper_grow((void **)&h->blob, &h->blob_cap, bytes)) {
        free(wires);
        if (errlen) snprintf(err, errlen, "out of memory for %llu bytes of image rows", (unsigned long long)bytes);
        return -1;
    }
    uint64_t at = 0;
    for (uint32_t i = 0; i < count; i++) {
        const uint64_t data = (uint64_t)wires[i].token_count * h->image_width * sizeof(float);
        memcpy(h->blob + at, &wires[i], sizeof(wires[i]));
        memcpy(h->blob + at + sizeof(wires[i]), spans[first + i].embedding.data, (size_t)data);
        at += sizeof(wires[i]) + data;
    }
    const uint32_t words[DS4_HELPER_IMAGES_WORDS] = { count, (uint32_t)(bytes >> 32), (uint32_t)bytes };
    uint32_t status = 1;
    if (helper_write_frame(h->link.fd, DS4_DIST_MSG_HELPER_IMAGES, words, DS4_HELPER_IMAGES_WORDS, NULL, 0) != 0 ||
        helper_send_data(&h->link, h->blob, bytes) != 0 ||
        helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, NULL, err, errlen,
                          NULL) != 0 ||
        status != 0) {
        free(wires);
        if (errlen && !err[0]) snprintf(err, errlen, "the co-prefill helper did not take the prompt's %u images", count);
        return -1;
    }
    free(h->images_sent);
    h->images_sent = wires;
    h->images_sent_n = count;
    if (count)
        fprintf(stderr, "ds4: co-prefill helper holds the rows of %u images (%.1f MiB)\n", count,
                (double)bytes / (1024.0 * 1024.0));
    return 0;
}

static int helper_images_decode(const uint8_t *p, uint64_t bytes, uint32_t count, uint64_t width, uint32_t ctx,
                                ds4_vision_span **out, char *err, size_t errlen) {
    *out = NULL;
    if (count > bytes / sizeof(ds4_tp_vision_wire) || (!count && bytes)) {
        if (errlen) snprintf(err, errlen, "a co-prefill image table of %u images does not fit %llu bytes", count,
                             (unsigned long long)bytes);
        return -1;
    }
    ds4_vision_span *spans = count ? calloc(count, sizeof(*spans)) : NULL;
    if (count && !spans) {
        if (errlen) snprintf(err, errlen, "out of memory for %u images", count);
        return -1;
    }
    uint64_t at = 0, previous_end = 0;
    for (uint32_t i = 0; i < count; i++) {
        ds4_tp_vision_wire w;
        if (bytes - at < sizeof(w)) goto malformed;
        memcpy(&w, p + at, sizeof(w));
        at += sizeof(w);
        const uint64_t data = (uint64_t)w.token_count * width * sizeof(float);
        if (!ds4_tp_vision_wire_decode(&spans[i], &w, (uint32_t)width, &previous_end, ctx) || data > bytes - at)
            goto malformed;
        spans[i].embedding.data = malloc((size_t)data);
        if (!spans[i].embedding.data) {
            ds4_vision_spans_free(spans, count);
            if (errlen) snprintf(err, errlen, "out of memory for image %u's rows", i);
            return -1;
        }
        memcpy(spans[i].embedding.data, p + at, (size_t)data);
        at += data;
    }
    if (at != bytes) goto malformed;
    *out = spans;
    return 0;
malformed:
    ds4_vision_spans_free(spans, count);
    if (errlen) snprintf(err, errlen, "the main machine's image table is malformed or leaves the %u-token context", ctx);
    return -1;
}

static int helper_take_images(ds4_helper_link *l, ds4_session *hs, uint32_t bytes, uint64_t width, uint32_t ctx,
                              uint8_t **blob, uint64_t *blob_cap, ds4_vision_span **images, uint32_t *n_images,
                              char *err, size_t errlen) {
    uint32_t words[DS4_HELPER_IMAGES_WORDS] = {0};
    int rc = helper_read_body(l->fd, bytes, words, DS4_HELPER_IMAGES_WORDS, NULL, NULL, err, errlen);
    const uint64_t total = ((uint64_t)words[1] << 32) | words[2];
    const uint64_t most = (uint64_t)words[0] * sizeof(ds4_tp_vision_wire) + (uint64_t)ctx * width * sizeof(float);
    if (rc == 0 && (words[0] > ctx || total > most)) {
        if (errlen) snprintf(err, errlen, "a co-prefill image table of %u images and %llu bytes is more than a "
                             "%u-token context holds", words[0], (unsigned long long)total, ctx);
        rc = -1;
    }
    if (rc == 0 && (!helper_grow((void **)blob, blob_cap, total) || helper_recv_data(l, *blob, total) != 0)) rc = -1;
    ds4_vision_span *got = NULL;
    if (rc == 0 && helper_images_decode(*blob, total, words[0], width, ctx, &got, err, errlen) != 0) rc = -1;
    if (rc == 0) {
        ds4_session_sync_images_bind(hs, got, words[0]);
        ds4_vision_spans_free(*images, *n_images);
        *images = got;
        *n_images = words[0];
    }
    const uint32_t status = rc == 0 ? 0u : 1u;
    if (helper_write_frame(l->fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, 0) != 0) rc = -1;
    return rc;
}

static uint32_t helper_chunk_rows(uint32_t at, uint32_t upto, uint32_t chunk, bool carry) {
    if (at + chunk < upto) return chunk;
    const uint32_t rows = upto > at ? upto - at : 0u;
    return carry && rows >= DS4_HELPER_CARRY_MIN ? rows : 0u;
}

static int helper_send_piece(ds4_helper *h, ds4_session *s, const int *tokens, uint32_t upto,
                             uint32_t *sent, uint32_t *pass_pos, uint32_t *pass_rows, uint32_t *piece,
                             uint32_t *off, bool *wide, bool *suffix, char *err, size_t errlen) {
    if (*sent >= upto) return 0;
    if (!*pass_rows) {
        *pass_pos = *sent;
        *pass_rows = ds4_session_helper_rows(s, *sent, upto);
        if (!*pass_rows) return -1;
        ds4_session_helper_shape(s, *sent, *pass_rows, piece, wide, suffix);
        if (!*piece || *piece > *pass_rows) *piece = *pass_rows;
    }
    uint32_t rows = *pass_rows - *off;
    if (rows > *piece) rows = *piece;
    uint32_t next = 0;
    if (*off + rows == *pass_rows) {
        const uint32_t np = ds4_session_helper_rows(s, *sent + rows, upto);
        if (np) {
            uint32_t p = 0;
            bool w = false, sf = false;
            ds4_session_helper_shape(s, *sent + rows, np, &p, &w, &sf);
            next = p && p < np ? p : np;
        }
    } else {
        const uint32_t left = *pass_rows - *off - rows;
        next = left < *piece ? left : *piece;
    }
    const uint32_t flags = (*wide ? 1u : 0u) | (*suffix ? 2u : 0u);
    const uint32_t words[DS4_HELPER_PIECE_WORDS] = { *sent, rows, next, *piece, flags, *pass_pos, *pass_rows };
    if (helper_write_frame(h->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words, DS4_HELPER_PIECE_WORDS, tokens + *sent,
                           rows + next) != 0) {
        if (errlen) snprintf(err, errlen, "a co-prefill piece could not be sent");
        return -1;
    }
    *sent += rows;
    *off += rows;
    if (*off == *pass_rows) { *pass_rows = 0u; *off = 0u; }
    return 0;
}

static int helper_advance_pieces(ds4_helper *h, ds4_session *s, const int *tokens, uint32_t upto,
                                 uint32_t max_rows, bool carry, bool *pending, char *err, size_t errlen) {
    uint32_t sent = (uint32_t)ds4_session_pos(s), done = sent, done_pass_pos = 0, done_pass_rows = 0;
    uint32_t done_piece = 0, done_off = 0, sent_pass_pos = 0, sent_pass_rows = 0, sent_piece = 0, sent_off = 0;
    bool done_wide = false, done_suffix = false, sent_wide = false, sent_suffix = false;
    uint32_t pieces = 0;
    bool carried = false;
    const double started = dist_now_sec();
    double waited = 0.0, taken = 0.0, ran = 0.0, helper_ms = 0.0;
    uint64_t moved = 0;
    while (done < upto) {
        if (!done_pass_rows) {
            done_pass_pos = done;
            done_pass_rows = ds4_session_helper_rows(s, done, upto);
            if (!done_pass_rows) break;
            ds4_session_helper_shape(s, done, done_pass_rows, &done_piece, &done_wide, &done_suffix);
            if (!done_piece || done_piece > done_pass_rows) done_piece = done_pass_rows;
        }
        uint32_t rows = done_pass_rows - done_off;
        if (rows > done_piece) rows = done_piece;
        if (sent == done && helper_send_piece(h, s, tokens, upto, &sent, &sent_pass_pos, &sent_pass_rows,
                                              &sent_piece, &sent_off, &sent_wide, &sent_suffix, err, errlen) != 0)
            return helper_fail(h, err[0] ? err : "a co-prefill piece could not be sent");
        const uint64_t lower = ds4_session_helper_lower_bytes(s, h->first, done, rows);
        if (!lower || !helper_grow((void **)&h->blob, &h->blob_cap, lower) ||
            !helper_grow((void **)&h->hidden, &h->hidden_cap, (uint64_t)rows * h->row_values * sizeof(float)))
            return helper_fail(h, "the piece's state could not be sized");
        uint32_t reply[DS4_HELPER_REPLY_WORDS] = { 1u, 0u, 0u };
        const double asked = dist_now_sec();
        if (helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, reply, DS4_HELPER_REPLY_WORDS, NULL, NULL, err, errlen,
                              NULL) != 0 ||
            reply[0] != 0)
            return helper_fail(h, err[0] ? err : "a piece did not come back");
        const uint64_t rows_bytes = (uint64_t)rows * h->row_values * (reply[1] ? sizeof(uint16_t) : sizeof(float));
        if (helper_recv_data(&h->link, h->hidden, rows_bytes) != 0 || helper_recv_data(&h->link, h->blob, lower) != 0)
            return helper_fail(h, err[0] ? err : "a piece did not come back");
        const double came = dist_now_sec();
        waited += came - asked;
        moved += rows_bytes + lower;
        helper_ms += reply[2];
        pieces++;
        if (!helper_hold(h, tokens, done, done + rows)) return helper_fail(h, "out of memory");
        if (carry && done + rows == upto) {
            ds4_session_helper_carry(s, done, rows, h->first, h->hidden, reply[1] != 0, h->blob);
            ds4_session_helper_shape_set(s, done_pass_pos, done_piece, done_wide, done_suffix);
            ds4_session_helper_carry_mask(s, done_pass_pos + done_pass_rows);
            ds4_session_helper_carry_pass(s, done_pass_pos, done_pass_rows, done_piece);
            carried = true;
            break;
        }
        if (helper_send_piece(h, s, tokens, upto, &sent, &sent_pass_pos, &sent_pass_rows, &sent_piece,
                              &sent_off, &sent_wide, &sent_suffix, err, errlen) != 0)
            return helper_fail(h, err[0] ? err : "a co-prefill piece could not be sent");
        *pending = true;
        if (ds4_session_helper_import_lower(s, h->first, done, rows, h->blob, err, errlen) != 0)
            return helper_fail(h, err);
        ds4_session_helper_shape_set(s, done_pass_pos, done_piece, done_wide, done_suffix);
        ds4_session_helper_carry_mask(s, done_pass_pos + done_pass_rows);
        const double took = dist_now_sec();
        ds4_session_slice_rows_halves(s, reply[1] != 0, false);
        ds4_session_slice_next_token(s, done + rows < upto ? tokens[done + rows] : -1);
        const int ran_rc = ds4_session_eval_layer_slice(s, tokens + done, rows, done, h->first, h->layers - 1u,
                                                        h->hidden, NULL, false, NULL, err, errlen);
        ds4_session_slice_rows_halves(s, false, false);
        if (ran_rc != 0) {
            if (ds4_session_cancelled(s) && sent > done + rows) {
                const uint32_t ahead = sent - (done + rows);
                const uint64_t lower = ds4_session_helper_lower_bytes(s, h->first, done + rows, ahead);
                if (!lower || !helper_grow((void **)&h->blob, &h->blob_cap, lower) ||
                    !helper_grow((void **)&h->hidden, &h->hidden_cap,
                                 (uint64_t)ahead * h->row_values * sizeof(float)))
                    return helper_fail(h, "the cancelled piece's state could not be sized");
                uint32_t drain[DS4_HELPER_REPLY_WORDS] = { 1u, 0u, 0u };
                if (helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, drain, DS4_HELPER_REPLY_WORDS, NULL, NULL, err,
                                      errlen, NULL) != 0 ||
                    drain[0] != 0)
                    return helper_fail(h, err[0] ? err : "the cancelled piece did not come back");
                const uint64_t bytes = (uint64_t)ahead * h->row_values * (drain[1] ? sizeof(uint16_t) : sizeof(float));
                if (helper_recv_data(&h->link, h->hidden, bytes) != 0 ||
                    helper_recv_data(&h->link, h->blob, lower) != 0)
                    return helper_fail(h, err[0] ? err : "the cancelled piece did not come back");
                return 1;
            }
            return helper_fail(h, err);
        }
        taken += took - came;
        ran += dist_now_sec() - took;
        done += rows;
        done_off += rows;
        if (done_off == done_pass_rows) {
            if (ds4_session_helper_pass_end(s, done_pass_pos, done_pass_rows, err, errlen) != 0)
                return helper_fail(h, err);
            done_pass_rows = 0u;
            done_off = 0u;
            *pending = false;
            ds4_session_report_progress(s, "prefill_chunk", (int)done, (int)upto);
        }
    }
    if (pieces) {
        const uint32_t here = pieces - (carried ? 1u : 0u);
        fprintf(stderr, "ds4: co-prefill: %u chunks of up to %u rows in %.1f ms: the helper %.1f ms a chunk on "
                        "layers 0:%u, this machine %.1f ms a chunk on layers %u:%u; %.1f ms waiting for the helper, "
                        "%.1f ms taking its state; %.1f MiB a chunk\n",
                pieces, done_piece ? done_piece : max_rows, (dist_now_sec() - started) * 1e3, helper_ms / pieces,
                h->first - 1u, here ? ran * 1e3 / here : 0.0, h->first, h->layers - 1u, waited * 1e3, taken * 1e3,
                (double)moved / pieces / 1048576.0);
        {
            char event[384];
            ds4_json j;
            ds4_json_init(&j, event, sizeof event, "coprefill", NULL);
            ds4_json_uint(&j, "chunks", pieces);
            ds4_json_uint(&j, "rows", done_piece ? done_piece : max_rows);
            ds4_json_double(&j, "totalMs", (dist_now_sec() - started) * 1e3);
            ds4_json_double(&j, "helperMs", helper_ms / pieces);
            ds4_json_uint(&j, "helperLayers", h->first);
            ds4_json_double(&j, "leaderMs", here ? ran * 1e3 / here : 0.0);
            ds4_json_uint(&j, "leaderFirst", h->first);
            ds4_json_uint(&j, "leaderLayers", h->layers - h->first);
            ds4_json_send(&j);
        }
        if (carried)
            fprintf(stderr, "ds4: co-prefill: the last piece goes on in this machine's prefill\n");
    }
    return 0;
}

int ds4_helper_advance(ds4_helper *h, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                       char *err, size_t errlen) {
    if (!h || h->failed || !s || !tokens || chunk == 0) return 1;
    const uint32_t ring = ds4_session_prefill_draft_tail(s);
    const bool to_end = ring == 0u;
    if (!to_end) upto = upto > ring ? upto - ring : 0u;
    const uint32_t pos0 = ds4_session_checkpoint_valid(s) ? (uint32_t)ds4_session_pos(s) : 0u;
    if (pos0 >= upto) return 0;
    if (!to_end && pos0 + chunk < upto)
        fprintf(stderr, "ds4: co-prefill: the helper takes tokens up to %u; the drafter's last %u run here on every "
                        "layer\n", upto, ring);
    uint32_t common = 0;
    const uint32_t generation = ds4_session_helper_generation(s);
    if (h->session != s || h->session_generation != generation) {
        h->session = s;
        h->session_generation = generation;
        h->held_len = 0;
    }
    while (common < h->held_len && common < pos0 && h->held[common] == tokens[common]) common++;
    if (common != pos0 || h->held_len != pos0) {
        uint32_t from = common == pos0 && pos0 > 0 ? pos0 - 1u : common;
        const uint32_t ring = ds4_session_helper_seat_ring(s);
        const uint32_t ring_from = ring && pos0 > ring ? pos0 - ring : 0u;
        if (ring && h->held_len > common && from > ring_from) from = ring_from;
        if (helper_sync(h, s, tokens, from, pos0, err, errlen) != 0) return helper_fail(h, err);
    }
    if (helper_images(h, s, pos0, err, errlen) != 0) return helper_fail(h, err);
    if (ds4_session_helper_pieces(s)) {
        bool pending = false;
        const int rc = helper_advance_pieces(h, s, tokens, upto, chunk, to_end, &pending, err, errlen);
        if (pending) s->checkpoint_valid = false;
        if (rc != 0) ds4_session_helper_shape_clear(s);
        return rc;
    }
    const bool carry = to_end && ds4_session_helper_can_carry(s);
    if (pos0 + chunk >= upto) return 0;
    const uint64_t hidden_bytes = (uint64_t)chunk * h->row_values * sizeof(float);
    if (!helper_grow((void **)&h->hidden, &h->hidden_cap, hidden_bytes)) return helper_fail(h, "out of memory");
    uint32_t sent = pos0, done = pos0, chunks = 0;
    bool carried = false;
    const double started = dist_now_sec();
    double waited = 0.0, taken = 0.0, ran = 0.0, helper_ms = 0.0;
    uint64_t moved = 0;
    for (uint32_t rows = helper_chunk_rows(done, upto, chunk, carry); rows;
         rows = helper_chunk_rows(done, upto, chunk, carry)) {
        for (uint32_t ahead = helper_chunk_rows(sent, upto, chunk, carry);
             ahead && sent < done + DS4_HELPER_WINDOW * chunk; ahead = helper_chunk_rows(sent, upto, chunk, carry)) {
            const uint32_t next = helper_chunk_rows(sent + ahead, upto, chunk, carry);
            const uint32_t words[DS4_HELPER_CHUNK_WORDS] = { sent, ahead, next };
            if (helper_write_frame(h->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words, DS4_HELPER_CHUNK_WORDS, tokens + sent,
                                   ahead + next) != 0)
                return helper_fail(h, "a chunk could not be sent");
            sent += ahead;
        }
        uint32_t reply[DS4_HELPER_REPLY_WORDS] = { 1u, 0u, 0u };
        const uint64_t lower = ds4_session_helper_lower_bytes(s, h->first, done, rows);
        if (!lower || !helper_grow((void **)&h->blob, &h->blob_cap, lower))
            return helper_fail(h, "the chunk's state could not be sized");
        const double asked = dist_now_sec();
        if (helper_read_frame(h->link.fd, DS4_DIST_MSG_HELPER_DONE, reply, DS4_HELPER_REPLY_WORDS, NULL, NULL, err, errlen,
                              NULL) != 0 ||
            reply[0] != 0)
            return helper_fail(h, err[0] ? err : "a chunk did not come back");
        const uint64_t rows_bytes = (uint64_t)rows * h->row_values * (reply[1] ? sizeof(uint16_t) : sizeof(float));
        if (helper_recv_data(&h->link, h->hidden, rows_bytes) != 0 || helper_recv_data(&h->link, h->blob, lower) != 0)
            return helper_fail(h, err[0] ? err : "a chunk did not come back");
        const double came = dist_now_sec();
        waited += came - asked;
        moved += rows_bytes + lower;
        helper_ms += reply[2];
        chunks++;
        if (!helper_hold(h, tokens, done, done + rows)) return helper_fail(h, "out of memory");
        if (done + rows == upto) {
            ds4_session_helper_carry(s, done, rows, h->first, h->hidden, reply[1] != 0, h->blob);
            carried = true;
            break;
        }
        if (ds4_session_helper_import_lower(s, h->first, done, rows, h->blob, err, errlen) != 0)
            return helper_fail(h, err);
        const double took = dist_now_sec();
        ds4_session_slice_rows_halves(s, reply[1] != 0, false);
        ds4_session_slice_next_token(s, done + rows < upto ? tokens[done + rows] : -1);
        const int ran_rc = ds4_session_eval_layer_slice(s, tokens + done, rows, done, h->first, h->layers - 1u,
                                                        h->hidden, NULL, false, NULL, err, errlen);
        ds4_session_slice_rows_halves(s, false, false);
        if (ran_rc != 0) return helper_fail(h, err);
        taken += took - came;
        ran += dist_now_sec() - took;
        done += rows;
        ds4_session_report_progress(s, "prefill_chunk", (int)done, (int)upto);
    }
    if (chunks) {
        const uint32_t here = chunks - (carried ? 1u : 0u);
        fprintf(stderr, "ds4: co-prefill: %u chunks of up to %u rows in %.1f ms: the helper %.1f ms a chunk on layers "
                        "0:%u, this machine %.1f ms a chunk on layers %u:%u; %.1f ms waiting for the helper, %.1f ms "
                        "taking its state; %.1f MiB a chunk%s\n",
                chunks, chunk, (dist_now_sec() - started) * 1e3, helper_ms / chunks, h->first - 1u,
                here ? ran * 1e3 / here : 0.0, h->first, h->layers - 1u, waited * 1e3, taken * 1e3,
                (double)moved / chunks / 1048576.0, carried ? "; the last chunk goes on in this machine's prefill" : "");
        {
            char event[384];
            ds4_json j;
            ds4_json_init(&j, event, sizeof event, "coprefill", NULL);
            ds4_json_uint(&j, "chunks", chunks);
            ds4_json_uint(&j, "rows", chunk);
            ds4_json_double(&j, "totalMs", (dist_now_sec() - started) * 1e3);
            ds4_json_double(&j, "helperMs", helper_ms / chunks);
            ds4_json_uint(&j, "helperLayers", h->first);
            ds4_json_double(&j, "leaderMs", here ? ran * 1e3 / here : 0.0);
            ds4_json_uint(&j, "leaderFirst", h->first);
            ds4_json_uint(&j, "leaderLayers", h->layers - h->first);
            ds4_json_send(&j);
        }
    }
    return 0;
}

static int helper_bulk_answer(ds4_helper_link *l, uint32_t bytes, const ds4_helper_options *opt, uint32_t layers) {
    uint32_t wire[2];
    char err[256] = "", why[256] = "", host[NI_MAXHOST];
    if (bytes != sizeof(wire) || l->bulk || dist_read_full(l->fd, wire, sizeof(wire)) <= 0) return -1;
    uint32_t port = 0;
    int listener = -1;
    if (opt->transport != DS4_TP_TRANSPORT_TCP) {
        const int picked = dist_bulk_listen(l->fd, host, sizeof(host), &listener, why, sizeof(why));
        if (picked > 0) port = (uint32_t)picked;
    }
    if (dist_bulk_write_words(l->fd, DS4_DIST_MSG_BULK_OFFER, &port, 1u) != 0) {
        if (listener >= 0) close(listener);
        return -1;
    }
    if (port == 0u) return 0;
    ds4_dist_bulk *bulk = dist_bulk_create(DS4_TP_LEADER, host, (int)port, listener, opt->transport,
                                           opt->rdma_device, opt->rdma_gid_index, opt->rdma_gid_index_set,
                                           why, sizeof(why));
    const uint32_t mine = bulk && bulk->rdma ? 1u : (!bulk && ds4_link_auth_error(why)) ? 2u : 0u;
    uint32_t theirs = 0;
    if (dist_bulk_read_words(l->fd, DS4_DIST_MSG_BULK_STATE, &theirs, 1u, err, sizeof(err)) != 0 ||
        dist_bulk_write_words(l->fd, DS4_DIST_MSG_BULK_STATE, &mine, 1u) != 0) {
        dist_bulk_unref(bulk);
        return -1;
    }
    return dist_bulk_settle(bulk, mine, theirs, why, opt->transport, opt->layer_start, opt->first - 1u, opt->first,
                            layers - 1u, &l->bulk, err, sizeof(err));
}

struct ds4_helper_chain {
    ds4_helper *helpers[DS4_HELPER_CHAIN_MAX];
    uint32_t count;
    bool failed;
};

static int chain_fail(ds4_helper_chain *c, ds4_session *s, bool invalidate_session, const char *why) {
    if (!c) return 1;
    if (invalidate_session && s) s->checkpoint_valid = false;
    if (!c->failed) {
        c->failed = true;
        for (uint32_t i = 0; i < c->count; i++)
            if (c->helpers[i]) helper_fail(c->helpers[i], why);
    }
    return 1;
}

int ds4_helper_chain_connect(ds4_helper_chain **out, ds4_engine *e, const ds4_helper_options *opts, uint32_t count,
                             char *err, size_t errlen) {
    *out = NULL;
    const uint32_t layers = (uint32_t)ds4_engine_layer_count(e);
    if (!opts || count == 0u || count > DS4_HELPER_CHAIN_MAX) {
        if (errlen) snprintf(err, errlen, "co-prefill supports 1..%u helpers", (unsigned)DS4_HELPER_CHAIN_MAX);
        return 1;
    }
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t want_start = i == 0u ? 0u : opts[i - 1u].first;
        if (opts[i].layer_start != want_start || opts[i].first <= opts[i].layer_start || opts[i].first >= layers) {
            if (errlen)
                snprintf(err, errlen, "co-prefill helper %u layers %u:%u must follow 0..%u contiguously",
                         i, opts[i].layer_start, opts[i].first ? opts[i].first - 1u : 0u, layers - 1u);
            return 1;
        }
    }
    ds4_helper_chain *c = calloc(1, sizeof(*c));
    if (!c) {
        if (errlen) snprintf(err, errlen, "out of memory for co-prefill chain");
        return 1;
    }
    c->count = count;
    for (uint32_t i = 0; i < count; i++) {
        if (ds4_helper_connect(&c->helpers[i], e, &opts[i], err, errlen) != 0) {
            ds4_helper_chain_free(c);
            return 1;
        }
    }
    *out = c;
    return 0;
}

void ds4_helper_chain_free(ds4_helper_chain *c) {
    if (!c) return;
    for (uint32_t i = 0; i < c->count; i++) ds4_helper_free(c->helpers[i]);
    free(c);
}

bool ds4_helper_chain_health_check(ds4_helper_chain *c) {
    if (!c || c->failed || c->count == 0u) return false;
    for (uint32_t i = 0; i < c->count; i++) {
        if (!ds4_helper_health_check(c->helpers[i])) {
            chain_fail(c, NULL, false, "a helper did not answer the health check");
            return false;
        }
    }
    return true;
}

static uint32_t chain_chunk_rows(uint32_t at, uint32_t upto, uint32_t step) {
    if (at + step < upto) return step;
    if (upto <= at + 1u) return 0u;
    const uint32_t aligned = (upto - 1u - at) & ~63u;
    return aligned >= DS4_HELPER_CARRY_MIN ? aligned : 0u;
}

typedef struct {
    bool busy;
    uint32_t pos;
    uint32_t rows;
    uint32_t next;
    uint32_t piece;
    uint32_t flags;
    uint32_t pass_pos;
    uint32_t pass_rows;
} chain_slot;

static int chain_advance_pieces(ds4_helper_chain *c, ds4_session *s, const int *tokens, uint32_t upto,
                                uint32_t max_rows, bool carry, bool *pending, char *err, size_t errlen) {
    const uint32_t H = c->count;
    const uint32_t main_first = c->helpers[H - 1u]->first;
    const uint32_t layers = c->helpers[0]->layers;
    const uint64_t row_values = c->helpers[0]->row_values;
    uint32_t done = (uint32_t)ds4_session_pos(s);
    uint32_t total_pieces = 0, last_piece = max_rows;
    bool carried = false;
    const double started = dist_now_sec();
    double waited = 0.0, taken = 0.0, ran = 0.0, helper_ms = 0.0;
    uint64_t moved = 0;
    while (done < upto) {
        const uint32_t pass_pos = done;
        const uint32_t pass_rows = ds4_session_helper_rows(s, pass_pos, upto);
        if (!pass_rows) break;
        uint32_t piece = 0;
        bool wide = false, suffix = false;
        ds4_session_helper_shape(s, pass_pos, pass_rows, &piece, &wide, &suffix);
        if (!piece || piece > pass_rows) piece = pass_rows;
        last_piece = piece;
        const uint32_t base_flags = (wide ? 1u : 0u) | (suffix ? 2u : 0u);
        chain_slot q0[DS4_HELPER_WINDOW] = {{0}};
        uint32_t q0_len = 0, sent_off = 0, done_off = 0;
        chain_slot slot[DS4_HELPER_CHAIN_MAX] = {{0}};
        while (done_off < pass_rows) {
            while (q0_len < DS4_HELPER_WINDOW && sent_off < pass_rows) {
                uint32_t rows = pass_rows - sent_off;
                if (rows > piece) rows = piece;
                uint32_t next = 0;
                if (sent_off + rows < pass_rows) {
                    const uint32_t left = pass_rows - sent_off - rows;
                    next = left < piece ? left : piece;
                } else {
                    const uint32_t np = ds4_session_helper_rows(s, pass_pos + pass_rows, upto);
                    if (np) {
                        uint32_t p2 = 0;
                        bool w2 = false, sf2 = false;
                        ds4_session_helper_shape(s, pass_pos + pass_rows, np, &p2, &w2, &sf2);
                        next = p2 && p2 < np ? p2 : np;
                    }
                }
                const uint32_t words[DS4_HELPER_PIECE_WORDS] = {
                    pass_pos + sent_off, rows, next, piece, base_flags, pass_pos, pass_rows
                };
                if (helper_write_frame(c->helpers[0]->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words,
                                       DS4_HELPER_PIECE_WORDS, tokens + pass_pos + sent_off, rows + next) != 0)
                    return chain_fail(c, s, true, "a co-prefill piece could not be sent");
                q0[q0_len++] = (chain_slot){ true, pass_pos + sent_off, rows, next, piece, base_flags,
                                             pass_pos, pass_rows };
                sent_off += rows;
            }
            bool have_main = false;
            chain_slot main_item = {0};
            bool main_halves = false;
            for (int i = (int)H - 1; i >= 0; i--) {
                const bool active = i == 0 ? q0_len > 0 : slot[i].busy;
                const bool can_drain = i == (int)H - 1 ? !have_main : !slot[i + 1].busy;
                if (!active || !can_drain) continue;
                chain_slot cur = i == 0 ? q0[0] : slot[i];
                if (i == 0) {
                    for (uint32_t k = 1; k < q0_len; k++) q0[k - 1] = q0[k];
                    q0_len--;
                } else {
                    slot[i].busy = false;
                }
                ds4_helper *hi = c->helpers[i];
                const uint64_t lower = ds4_session_helper_range_bytes(s, hi->layer_start, hi->first,
                                                                      cur.pos, cur.rows);
                if (!lower || !helper_grow((void **)&hi->blob, &hi->blob_cap, lower) ||
                    !helper_grow((void **)&hi->hidden, &hi->hidden_cap,
                                 (uint64_t)cur.rows * row_values * sizeof(float)))
                    return chain_fail(c, s, true, "the piece's state could not be sized");
                uint32_t reply[DS4_HELPER_REPLY_WORDS] = { 1u, 0u, 0u };
                const double asked = dist_now_sec();
                if (helper_read_frame(hi->link.fd, DS4_DIST_MSG_HELPER_DONE, reply, DS4_HELPER_REPLY_WORDS,
                                      NULL, NULL, err, errlen, NULL) != 0 || reply[0] != 0)
                    return chain_fail(c, s, true, err[0] ? err : "a piece did not come back");
                const bool out_halves = reply[1] != 0u;
                const uint64_t rows_bytes = (uint64_t)cur.rows * row_values *
                                            (out_halves ? sizeof(uint16_t) : sizeof(float));
                if (helper_recv_data(&hi->link, hi->hidden, rows_bytes) != 0 ||
                    helper_recv_data(&hi->link, hi->blob, lower) != 0)
                    return chain_fail(c, s, true, err[0] ? err : "a piece did not come back");
                const double came = dist_now_sec();
                waited += came - asked;
                moved += rows_bytes + lower;
                helper_ms += reply[2];
                if (!helper_hold(hi, tokens, cur.pos, cur.pos + cur.rows))
                    return chain_fail(c, s, true, "out of memory");
                *pending = true;
                if (carry && i + 1 == (int)H && done == cur.pos && cur.pos + cur.rows == upto) {
                    taken += dist_now_sec() - came;
                    ds4_session_helper_carry_range(s, cur.pos, cur.rows, hi->layer_start, hi->first,
                                                   hi->hidden, out_halves, hi->blob);
                    ds4_session_helper_shape_set(s, pass_pos, piece, wide, suffix);
                    ds4_session_helper_carry_mask(s, pass_pos + pass_rows);
                    ds4_session_helper_carry_pass(s, pass_pos, pass_rows, piece);
                    carried = true;
                    total_pieces++;
                    break;
                }
                if (ds4_session_helper_import_range(s, hi->layer_start, hi->first, cur.pos, cur.rows,
                                                    hi->blob, err, errlen) != 0)
                    return chain_fail(c, s, true, err);
                taken += dist_now_sec() - came;
                if (i + 1 < (int)H) {
                    ds4_helper *hn = c->helpers[i + 1];
                    const uint32_t flags = cur.flags | (out_halves ? 4u : 0u);
                    const uint32_t words[DS4_HELPER_PIECE_WORDS] = {
                        cur.pos, cur.rows, cur.next, cur.piece, flags, cur.pass_pos, cur.pass_rows
                    };
                    if (helper_write_frame(hn->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words, DS4_HELPER_PIECE_WORDS,
                                           tokens + cur.pos, cur.rows + cur.next) != 0 ||
                        helper_send_data(&hn->link, hi->hidden, rows_bytes) != 0)
                        return chain_fail(c, s, true, "a co-prefill piece could not be forwarded");
                    slot[i + 1] = cur;
                    slot[i + 1].busy = true;
                } else {
                    have_main = true;
                    main_item = cur;
                    main_halves = out_halves;
                }
            }
            if (carried) break;
            while (q0_len < DS4_HELPER_WINDOW && sent_off < pass_rows) {
                uint32_t rows = pass_rows - sent_off;
                if (rows > piece) rows = piece;
                uint32_t next = 0;
                if (sent_off + rows < pass_rows) {
                    const uint32_t left = pass_rows - sent_off - rows;
                    next = left < piece ? left : piece;
                }
                const uint32_t words[DS4_HELPER_PIECE_WORDS] = {
                    pass_pos + sent_off, rows, next, piece, base_flags, pass_pos, pass_rows
                };
                if (helper_write_frame(c->helpers[0]->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words,
                                       DS4_HELPER_PIECE_WORDS, tokens + pass_pos + sent_off, rows + next) != 0)
                    return chain_fail(c, s, true, "a co-prefill piece could not be sent");
                q0[q0_len++] = (chain_slot){ true, pass_pos + sent_off, rows, next, piece, base_flags,
                                             pass_pos, pass_rows };
                sent_off += rows;
            }
            if (have_main) {
                ds4_session_helper_shape_set(s, pass_pos, piece, wide, suffix);
                ds4_session_helper_carry_mask(s, pass_pos + pass_rows);
                const double took = dist_now_sec();
                ds4_session_slice_rows_halves(s, main_halves, false);
                ds4_session_slice_next_token(s, main_item.pos + main_item.rows < upto
                                                    ? tokens[main_item.pos + main_item.rows] : -1);
                const int ran_rc = ds4_session_eval_layer_slice(s, tokens + main_item.pos, main_item.rows,
                                                                main_item.pos, main_first, layers - 1u,
                                                                c->helpers[H - 1u]->hidden, NULL, false, NULL,
                                                                err, errlen);
                ds4_session_slice_rows_halves(s, false, false);
                if (ran_rc != 0) return chain_fail(c, s, true, err[0] ? err : "upper slice failed");
                ran += dist_now_sec() - took;
                done_off += main_item.rows;
                done += main_item.rows;
                total_pieces++;
            }
        }
        if (carried) break;
        if (ds4_session_helper_pass_end(s, pass_pos, pass_rows, err, errlen) != 0)
            return chain_fail(c, s, true, err);
        *pending = false;
        ds4_session_report_progress(s, "prefill_chunk", (int)done, (int)upto);
    }
    if (total_pieces) {
        const uint32_t here = total_pieces - (carried ? 1u : 0u);
        fprintf(stderr, "ds4: co-prefill: %u chunks of up to %u rows in %.1f ms: the helper %.1f ms a chunk on "
                        "layers 0:%u, this machine %.1f ms a chunk on layers %u:%u; %.1f ms waiting for %u helpers, "
                        "%.1f ms taking state; %.1f MiB a chunk\n",
                total_pieces, last_piece, (dist_now_sec() - started) * 1e3, helper_ms / (total_pieces * H),
                main_first - 1u, here ? ran * 1e3 / here : 0.0, main_first, layers - 1u, waited * 1e3, H, taken * 1e3,
                (double)moved / total_pieces / 1048576.0);
        char event[384];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "coprefill", NULL);
        ds4_json_uint(&j, "chunks", total_pieces);
        ds4_json_uint(&j, "rows", last_piece);
        ds4_json_double(&j, "totalMs", (dist_now_sec() - started) * 1e3);
        ds4_json_double(&j, "helperMs", helper_ms / (total_pieces * H));
        ds4_json_uint(&j, "helperLayers", main_first);
        ds4_json_double(&j, "leaderMs", here ? ran * 1e3 / here : 0.0);
        ds4_json_uint(&j, "leaderFirst", main_first);
        ds4_json_uint(&j, "leaderLayers", layers - main_first);
        ds4_json_send(&j);
        if (carried)
            fprintf(stderr, "ds4: co-prefill: the last piece goes on in this machine's prefill\n");
    }
    return 0;
}

int ds4_helper_chain_advance(ds4_helper_chain *c, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                             char *err, size_t errlen) {
    if (!c || c->failed || c->count == 0u || !s || !tokens || chunk == 0u) return 1;
    if (c->count == 1u && c->helpers[0]->layer_start == 0u) {
        const int rc = ds4_helper_advance(c->helpers[0], s, tokens, upto, chunk, err, errlen);
        if (c->helpers[0]->failed) c->failed = true;
        return rc;
    }
    const uint32_t H = c->count;
    const uint32_t ring = ds4_session_prefill_draft_tail(s);
    const bool to_end = ring == 0u;
    if (!to_end) upto = upto > ring ? upto - ring : 0u;
    const uint32_t pos0 = ds4_session_checkpoint_valid(s) ? (uint32_t)ds4_session_pos(s) : 0u;
    if (pos0 >= upto) return 0;
    const uint32_t generation = ds4_session_helper_generation(s);
    const uint32_t seat_ring = ds4_session_helper_seat_ring(s);
    for (uint32_t i = 0; i < H; i++) {
        ds4_helper *hi = c->helpers[i];
        if (hi->session != s || hi->session_generation != generation) {
            hi->session = s;
            hi->session_generation = generation;
            hi->held_len = 0;
        }
        uint32_t common = 0;
        while (common < hi->held_len && common < pos0 && hi->held[common] == tokens[common]) common++;
        if (common != pos0 || hi->held_len != pos0) {
            uint32_t from = common == pos0 && pos0 > 0 ? pos0 - 1u : common;
            const uint32_t ring_from = seat_ring && pos0 > seat_ring ? pos0 - seat_ring : 0u;
            if (seat_ring && hi->held_len > common && from > ring_from) from = ring_from;
            if (helper_sync(hi, s, tokens, from, pos0, err, errlen) != 0)
                return chain_fail(c, s, false, err[0] ? err : "helper sync failed");
        }
        if (helper_images(hi, s, pos0, err, errlen) != 0)
            return chain_fail(c, s, false, err[0] ? err : "helper image sync failed");
    }
    if (ds4_session_helper_pieces(s)) {
        bool pending = false;
        const int rc = chain_advance_pieces(c, s, tokens, upto, chunk, to_end, &pending, err, errlen);
        if (pending) s->checkpoint_valid = false;
        if (rc != 0) ds4_session_helper_shape_clear(s);
        return rc;
    }
    uint32_t step = chunk;
    if (upto - pos0 < (H + 2u) * step && step > 512u) {
        uint32_t sub = ((upto - pos0 - 1u) / (2u * (H + 1u))) & ~63u;
        if (sub < 512u) sub = 512u;
        if (sub < step) step = sub;
    }
    if (chain_chunk_rows(pos0, upto, step) == 0u) return 0;
    const uint64_t row_values = c->helpers[0]->row_values;
    const uint32_t layers = c->helpers[0]->layers;
    const uint32_t main_first = c->helpers[H - 1u]->first;
    for (uint32_t i = 0; i < H; i++) {
        if (!helper_grow((void **)&c->helpers[i]->hidden, &c->helpers[i]->hidden_cap,
                         (uint64_t)step * row_values * sizeof(float)))
            return chain_fail(c, s, false, "out of memory");
    }
    chain_slot q0[DS4_HELPER_WINDOW] = {{0}};
    uint32_t q0_len = 0, sent = pos0, done = pos0, chunks = 0;
    chain_slot slot[DS4_HELPER_CHAIN_MAX] = {{0}};
    const double started = dist_now_sec();
    double waited = 0.0, taken = 0.0, ran = 0.0, helper_ms = 0.0;
    uint64_t moved = 0;
    for (;;) {
        while (q0_len < DS4_HELPER_WINDOW) {
            const uint32_t ahead = chain_chunk_rows(sent, upto, step);
            if (!ahead) break;
            const uint32_t next = chain_chunk_rows(sent + ahead, upto, step);
            const uint32_t words[DS4_HELPER_CHUNK_WORDS] = { sent, ahead, next };
            if (helper_write_frame(c->helpers[0]->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words,
                                   DS4_HELPER_CHUNK_WORDS, tokens + sent, ahead + next) != 0)
                return chain_fail(c, s, done > pos0, "a chunk could not be sent");
            q0[q0_len++] = (chain_slot){ .busy = true, .pos = sent, .rows = ahead, .next = next };
            sent += ahead;
        }
        bool any_busy = q0_len > 0;
        for (uint32_t i = 1; i < H; i++) if (slot[i].busy) any_busy = true;
        if (!any_busy) break;

        bool have_main = false;
        chain_slot main_item = {0};
        bool main_halves = false;
        for (int i = (int)H - 1; i >= 0; i--) {
            const bool active = i == 0 ? q0_len > 0 : slot[i].busy;
            const bool can_drain = i == (int)H - 1 ? !have_main : !slot[i + 1].busy;
            if (!active || !can_drain) continue;
            chain_slot cur = i == 0 ? q0[0] : slot[i];
            if (i == 0) {
                for (uint32_t k = 1; k < q0_len; k++) q0[k - 1] = q0[k];
                q0_len--;
            } else {
                slot[i].busy = false;
            }
            ds4_helper *hi = c->helpers[i];
            const uint64_t lower = ds4_session_helper_range_bytes(s, hi->layer_start, hi->first, cur.pos, cur.rows);
            if (!lower || !helper_grow((void **)&hi->blob, &hi->blob_cap, lower))
                return chain_fail(c, s, true, "the chunk's state could not be sized");
            uint32_t reply[DS4_HELPER_REPLY_WORDS] = { 1u, 0u, 0u };
            const double asked = dist_now_sec();
            if (helper_read_frame(hi->link.fd, DS4_DIST_MSG_HELPER_DONE, reply, DS4_HELPER_REPLY_WORDS,
                                  NULL, NULL, err, errlen, NULL) != 0 || reply[0] != 0)
                return chain_fail(c, s, true, err[0] ? err : "a chunk did not come back");
            const bool out_halves = reply[1] != 0u;
            const uint64_t rows_bytes = (uint64_t)cur.rows * row_values *
                                        (out_halves ? sizeof(uint16_t) : sizeof(float));
            if (helper_recv_data(&hi->link, hi->hidden, rows_bytes) != 0 ||
                helper_recv_data(&hi->link, hi->blob, lower) != 0)
                return chain_fail(c, s, true, err[0] ? err : "a chunk did not come back");
            const double came = dist_now_sec();
            waited += came - asked;
            moved += rows_bytes + lower;
            helper_ms += reply[2];
            if (!helper_hold(hi, tokens, cur.pos, cur.pos + cur.rows))
                return chain_fail(c, s, true, "out of memory");
            if (ds4_session_helper_import_range(s, hi->layer_start, hi->first, cur.pos, cur.rows,
                                                hi->blob, err, errlen) != 0)
                return chain_fail(c, s, true, err);
            taken += dist_now_sec() - came;
            if (i + 1 < (int)H) {
                ds4_helper *hn = c->helpers[i + 1];
                const uint32_t words[DS4_HELPER_RELAY_CHUNK_WORDS] = {
                    cur.pos, cur.rows, cur.next, out_halves ? 1u : 0u
                };
                if (helper_write_frame(hn->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words,
                                       DS4_HELPER_RELAY_CHUNK_WORDS, tokens + cur.pos, cur.rows + cur.next) != 0 ||
                    helper_send_data(&hn->link, hi->hidden, rows_bytes) != 0)
                    return chain_fail(c, s, true, "a chunk could not be forwarded");
                slot[i + 1] = cur;
                slot[i + 1].busy = true;
            } else {
                have_main = true;
                main_item = cur;
                main_halves = out_halves;
            }
        }
        while (q0_len < DS4_HELPER_WINDOW) {
            const uint32_t ahead = chain_chunk_rows(sent, upto, step);
            if (!ahead) break;
            const uint32_t next = chain_chunk_rows(sent + ahead, upto, step);
            const uint32_t words[DS4_HELPER_CHUNK_WORDS] = { sent, ahead, next };
            if (helper_write_frame(c->helpers[0]->link.fd, DS4_DIST_MSG_HELPER_CHUNK, words,
                                   DS4_HELPER_CHUNK_WORDS, tokens + sent, ahead + next) != 0)
                return chain_fail(c, s, true, "a chunk could not be sent");
            q0[q0_len++] = (chain_slot){ .busy = true, .pos = sent, .rows = ahead, .next = next };
            sent += ahead;
        }
        if (have_main) {
            const double took = dist_now_sec();
            ds4_session_slice_rows_halves(s, main_halves, false);
            ds4_session_slice_next_token(s, main_item.pos + main_item.rows < upto
                                                ? tokens[main_item.pos + main_item.rows] : -1);
            const int ran_rc = ds4_session_eval_layer_slice(s, tokens + main_item.pos, main_item.rows,
                                                            main_item.pos, main_first, layers - 1u,
                                                            c->helpers[H - 1u]->hidden, NULL, false, NULL,
                                                            err, errlen);
            ds4_session_slice_rows_halves(s, false, false);
            if (ran_rc != 0) return chain_fail(c, s, true, err[0] ? err : "upper slice failed");
            ran += dist_now_sec() - took;
            done = main_item.pos + main_item.rows;
            chunks++;
            ds4_session_report_progress(s, "prefill_chunk", (int)done, (int)upto);
        }
    }
    if (chunks) {
        fprintf(stderr, "ds4: co-prefill: %u chunks of up to %u rows in %.1f ms: the helper %.1f ms a chunk on "
                        "layers 0:%u, this machine %.1f ms a chunk on layers %u:%u; %.1f ms waiting for %u helpers, "
                        "%.1f ms taking state; %.1f MiB a chunk\n",
                chunks, step, (dist_now_sec() - started) * 1e3, helper_ms / (chunks * H), main_first - 1u,
                ran * 1e3 / chunks, main_first, layers - 1u, waited * 1e3, H, taken * 1e3,
                (double)moved / chunks / 1048576.0);
        char event[384];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "coprefill", NULL);
        ds4_json_uint(&j, "chunks", chunks);
        ds4_json_uint(&j, "rows", step);
        ds4_json_double(&j, "totalMs", (dist_now_sec() - started) * 1e3);
        ds4_json_double(&j, "helperMs", helper_ms / (chunks * H));
        ds4_json_uint(&j, "helperLayers", main_first);
        ds4_json_double(&j, "leaderMs", ran * 1e3 / chunks);
        ds4_json_uint(&j, "leaderFirst", main_first);
        ds4_json_uint(&j, "leaderLayers", layers - main_first);
        ds4_json_send(&j);
    }
    return 0;
}

static void helper_serve_one(ds4_engine *e, ds4_session *hs, int fd, const ds4_helper_options *opt) {
    ds4_peer_socket_watch(fd);
    const uint32_t layers = (uint32_t)ds4_engine_layer_count(e);
    const uint64_t row_values = ds4_engine_hidden_f32_values(e);
    char err[512] = "";
    int *env = NULL;
    uint32_t nenv = 0;
    uint32_t hello[DS4_HELPER_HELLO_WORDS] = {0};
    if (helper_read_frame(fd, DS4_DIST_MSG_HELPER_HELLO, hello, DS4_HELPER_HELLO_WORDS, &env, &nenv, err, sizeof(err),
                          NULL) != 0) {
        fprintf(stderr, "ds4: co-prefill: %s\n", err);
        free(env);
        return;
    }
    if (hello[0] != DS4_HELPER_VERSION) {
        snprintf(err, sizeof(err), "this helper speaks co-prefill protocol %u, not %u",
                 (unsigned)DS4_HELPER_VERSION, hello[0]);
        fprintf(stderr, "ds4: co-prefill: %s\n", err);
        free(env);
        dist_send_error(fd, err);
        return;
    }
    if (helper_auth_exchange(fd, 1u, 0u, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: co-prefill: %s\n", err[0] ? err : "the HELLO's token was not proved");
        free(env);
        return;
    }
    uint32_t hashes[32] = {0};
    const uint32_t mine = ds4_engine_helper_env(e, hashes, 32u);
    uint32_t names_count = 0;
    const char *const *names = ds4_engine_helper_env_names(&names_count);
    const char *bad = NULL;
    uint32_t fingerprint[4] = {0};
    ds4_engine_helper_fingerprint(e, fingerprint, 4u);
    bool fp_ok = hello[7] == fingerprint[0] && hello[8] == fingerprint[1] &&
        hello[9] == fingerprint[2] && hello[10] == fingerprint[3];
    bool settings_ok = hello[0] == DS4_HELPER_VERSION && hello[1] == opt->first && hello[6] == opt->layer_start &&
        hello[2] == layers && hello[3] == row_values && hello[4] == (uint32_t)opt->ctx_size &&
        hello[5] == mine && nenv == mine && fp_ok;
    if (settings_ok) {
        for (uint32_t i = 0; i < mine; i++)
            if ((uint32_t)env[i] != hashes[i]) {
                bad = i < names_count && names ? names[i] : "an environment variable";
                settings_ok = false;
                break;
            }
    }
    if (!settings_ok) {
        if (!bad) bad = fp_ok ? "the environment-variable count" : "the model fingerprint";
        snprintf(err, sizeof(err), "this helper runs layers %u:%u of a %u-layer model (rows of %llu values), ctx %d; "
                 "the main machine asked for %u:%u of %u (rows of %u), ctx %u; %s differs", opt->layer_start,
                 opt->first - 1u, layers, (unsigned long long)row_values, opt->ctx_size, hello[6],
                 hello[1] ? hello[1] - 1u : 0u, hello[2], hello[3], hello[4],
                 bad ? bad : "the environment-variable count");
        fprintf(stderr, "ds4: co-prefill: %s\n", err);
        free(env);
        dist_send_error(fd, err);
        return;
    }
    fprintf(stderr, "ds4: co-prefill: helper ctx %d rows of %llu values, fingerprint %08x%08x%08x%08x; "
                    "main ctx %u rows of %u values, fingerprint %08x%08x%08x%08x; match\n",
            opt->ctx_size, (unsigned long long)row_values,
            fingerprint[0], fingerprint[1], fingerprint[2], fingerprint[3],
            hello[4], hello[3],
            hello[7], hello[8], hello[9], hello[10]);
    ds4_status_move(DS4_STATUS_SEATED);
    free(env);
    const uint32_t ok = 0;
    if (helper_write_frame(fd, DS4_DIST_MSG_HELPER_DONE, &ok, DS4_HELPER_DONE_WORDS, NULL, 0) != 0) return;
    ds4_helper_link l = { fd, NULL };
    uint8_t *blob = NULL;
    uint64_t blob_cap = 0;
    float *hidden = NULL, *in_hidden = NULL;
    uint64_t hidden_cap = 0, in_hidden_cap = 0;
    ds4_vision_span *images = NULL;
    uint32_t n_images = 0;
    for (;;) {
        uint32_t type = 0, bytes = 0;
        if (dist_read_frame_header(fd, &type, &bytes, err, sizeof(err)) <= 0) break;
        int *tokens = NULL;
        uint32_t n_tokens = 0, words[DS4_HELPER_FRAME_WORDS] = {0};
        int rc = 0;
        if (type == DS4_DIST_MSG_BULK_ASK) {
            rc = helper_bulk_answer(&l, bytes, opt, layers);
        } else if (type == DS4_DIST_MSG_HELPER_PING) {
            const uint32_t status = bytes == 0u ? 0u : 1u;
            if (bytes != 0u) rc = -1;
            else if (helper_write_frame(fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, 0) != 0)
                rc = -1;
        } else if (type == DS4_DIST_MSG_HELPER_SYNC) {
            rc = helper_read_body(fd, bytes, words, DS4_HELPER_SYNC_WORDS, &tokens, &n_tokens, err, sizeof(err));
            const uint64_t lower = ((uint64_t)words[2] << 32) | words[3], tail = words[4];
            if (rc == 0 && (words[1] != n_tokens || !helper_grow((void **)&blob, &blob_cap, lower + tail) ||
                            helper_recv_data(&l, blob, lower + tail) != 0))
                rc = -1;
            if (rc == 0 && ds4_session_helper_seat_range(hs, tokens, opt->layer_start, opt->first, words[0], words[1],
                                                         blob, blob + lower, err, sizeof(err)) != 0)
                rc = -1;
            const uint32_t status = rc == 0 ? 0u : 1u;
            if (rc == 0) fprintf(stderr, "ds4: co-prefill: seated at token %u\n", words[1]);
            if (helper_write_frame(fd, DS4_DIST_MSG_HELPER_DONE, &status, DS4_HELPER_DONE_WORDS, NULL, 0) != 0) rc = -1;
        } else if (type == DS4_DIST_MSG_HELPER_IMAGES) {
            rc = helper_take_images(&l, hs, bytes, (uint64_t)ds4_engine_embd_dim(e), (uint32_t)opt->ctx_size, &blob,
                                    &blob_cap, &images, &n_images, err, sizeof(err));
        } else if (type == DS4_DIST_MSG_HELPER_CHUNK) {
            const bool pieces = ds4_session_helper_pieces(hs);
            const uint32_t nw = pieces ? DS4_HELPER_PIECE_WORDS
                                       : (opt->layer_start > 0u ? DS4_HELPER_RELAY_CHUNK_WORDS : DS4_HELPER_CHUNK_WORDS);
            rc = helper_read_body(fd, bytes, words, nw, &tokens, &n_tokens, err, sizeof(err));
            const uint32_t pos0 = words[0], rows = words[1], next = words[2];
            bool in_halves = false;
            if (rc == 0 && pieces) {
                const uint32_t flags = words[4];
                in_halves = (flags & 4u) != 0u;
                ds4_session_helper_shape_set(hs, words[5], words[3], (flags & 1u) != 0, (flags & 2u) != 0);
            } else if (rc == 0) {
                if (opt->layer_start > 0u) in_halves = words[3] != 0u;
                ds4_session_helper_shape_clear(hs);
            }
            const uint64_t hidden_bytes = (uint64_t)rows * row_values * sizeof(float);
            const uint64_t lower = rc == 0 && rows <= n_tokens && n_tokens - rows == next
                                       ? ds4_session_helper_range_bytes(hs, opt->layer_start, opt->first, pos0, rows)
                                       : 0;
            if (rc == 0 && (!lower || !helper_grow((void **)&hidden, &hidden_cap, hidden_bytes) ||
                            !helper_grow((void **)&blob, &blob_cap, lower)))
                rc = -1;
            if (rc == 0 && opt->layer_start > 0u) {
                const uint64_t in_bytes = (uint64_t)rows * row_values * (in_halves ? sizeof(uint16_t) : sizeof(float));
                if (!helper_grow((void **)&in_hidden, &in_hidden_cap, hidden_bytes) ||
                    helper_recv_data(&l, in_hidden, in_bytes) != 0)
                    rc = -1;
            }
            if (rc == 0 && pos0 == 0 && ds4_session_helper_restart(hs, err, sizeof(err)) != 0) rc = -1;
            if (rc == 0 && next) ds4_session_helper_read_ahead(hs, pos0, tokens, rows, next);
            ds4_session_slice_rows_halves(hs, opt->layer_start > 0u && in_halves, true);
            const double began = dist_now_sec();
            if (rc == 0 && (ds4_session_eval_layer_slice(hs, tokens, rows, pos0, opt->layer_start, opt->first - 1u,
                                                         opt->layer_start > 0u ? in_hidden : NULL, hidden, false, NULL,
                                                         err, sizeof(err)) != 0 ||
                            ds4_session_helper_export_range(hs, opt->layer_start, opt->first, pos0, rows, blob, err,
                                                            sizeof(err)) != 0))
                rc = -1;
            const uint32_t reply[DS4_HELPER_REPLY_WORDS] = { rc == 0 ? 0u : 1u,
                                                             rc == 0 && ds4_session_slice_output_halves(hs) ? 1u : 0u,
                                                             (uint32_t)((dist_now_sec() - began) * 1e3 + 0.5) };
            ds4_session_slice_rows_halves(hs, false, false);
            const uint64_t rows_bytes = (uint64_t)rows * row_values * (reply[1] ? sizeof(uint16_t) : sizeof(float));
            if (helper_write_frame(fd, DS4_DIST_MSG_HELPER_DONE, reply, DS4_HELPER_REPLY_WORDS, NULL, 0) != 0 ||
                (rc == 0 && (helper_send_data(&l, hidden, rows_bytes) != 0 || helper_send_data(&l, blob, lower) != 0)))
                rc = -1;
        } else {
            snprintf(err, sizeof(err), "unexpected co-prefill frame %u", type);
            rc = -1;
        }
        free(tokens);
        if (rc < 0) {
            fprintf(stderr, "ds4: co-prefill: %s\n", err[0] ? err : "the main machine's request failed");
            break;
        }
    }
    dist_bulk_unref(l.bulk);
    ds4_session_sync_images_bind(hs, NULL, 0);
    ds4_vision_spans_free(images, n_images);
    free(blob);
    free(hidden);
    free(in_hidden);
}

void ds4_helper_serve_connection(ds4_engine *e, ds4_session *hs, int fd, const ds4_helper_options *opt) {
    helper_serve_one(e, hs, fd, opt);
}

int ds4_helper_serve(ds4_engine *e, const ds4_helper_options *opt, int ctx_size, char *err, size_t errlen) {
    ds4_session *hs = NULL;
    if (ds4_session_create(&hs, e, ctx_size) != 0 || !hs) {
        if (errlen) snprintf(err, errlen, "the co-prefill helper could not create its session");
        return 1;
    }
    const int lfd = dist_open_listener(opt->host, opt->port, err, errlen);
    if (lfd < 0) {
        ds4_session_free(hs);
        return 1;
    }
    fprintf(stderr, "ds4: co-prefill: listening on %s:%d; runs layers %u:%u for a main machine\n", opt->host,
            opt->port, opt->layer_start, opt->first - 1u);
    ds4_status_move(DS4_STATUS_LISTENING);
    for (;;) {
        const int fd = accept(lfd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        helper_serve_one(e, hs, fd, opt);
        close(fd);
        ds4_status_move(DS4_STATUS_LISTENING);
        fprintf(stderr, "ds4: co-prefill: the main machine left; waiting for the next\n");
    }
    ds4_session_free(hs);
    close(lfd);
    return 0;
}
