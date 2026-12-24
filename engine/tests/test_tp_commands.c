#include "../ds4_tp.c"
#include <assert.h>
#include <pthread.h>
#include "tp_select_world.h"

typedef struct {
    ds4_tp tp;
    uint8_t *out, *in;
    uint64_t bytes;
    useconds_t delay;
    int ok;
} bulk_peer;

static void *exchange_bulk(void *arg) {
    bulk_peer *p = arg;
    if (p->delay) usleep(p->delay);
    p->ok = ds4_tp_big_gate_exchange(&p->tp, 39, 17, p->out, p->in, p->bytes);
    return NULL;
}

static void check_bulk_exchange(void) {
    const uint64_t sizes[] = {20480, 2 * 1024 * 1024 - 4,
        2 * 1024 * 1024, 2 * 1024 * 1024 + 4, 7 * 1024 * 1024 + 4};
    for (unsigned n = 0; n < sizeof(sizes) / sizeof(*sizes); n++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        bulk_peer peer[2] = {0};
        for (unsigned rank = 0; rank < 2; rank++) {
            tp_socket_tune(fd[rank]);
            assert(tp_socket_set_gate_timeout(fd[rank], 3000));
            peer[rank].tp.data_fd = fd[rank];
            peer[rank].tp.gate_timeout_ms = 3000;
            peer[rank].bytes = sizes[n];
            peer[rank].out = malloc(sizes[n]);
            peer[rank].in = malloc(sizes[n]);
            assert(peer[rank].out && peer[rank].in);
            for (uint64_t i = 0; i < sizes[n]; i++)
                peer[rank].out[i] = (uint8_t)(i * 31u + rank * 17u);
        }
        if (n == 0) {
            peer[0].tp.gate_timeout_ms = peer[1].tp.gate_timeout_ms = 50;
            peer[1].delay = 150000;
        }
        pthread_t thread;
        assert(pthread_create(&thread, NULL, exchange_bulk, &peer[1]) == 0);
        exchange_bulk(&peer[0]);
        assert(pthread_join(thread, NULL) == 0);
        assert(peer[0].ok && peer[1].ok);
        assert(!memcmp(peer[0].in, peer[1].out, sizes[n]));
        assert(!memcmp(peer[1].in, peer[0].out, sizes[n]));
        for (unsigned rank = 0; rank < 2; rank++) {
            struct timeval timeout;
            socklen_t len = sizeof(timeout);
            assert(getsockopt(fd[rank], SOL_SOCKET, SO_RCVTIMEO, &timeout, &len) == 0);
            assert((uint64_t)timeout.tv_sec * 1000u + timeout.tv_usec / 1000u ==
                   peer[rank].tp.gate_timeout_ms);
            free(peer[rank].in); free(peer[rank].out); close(fd[rank]);
        }
    }
    for (unsigned failure = 0; failure < 3; failure++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(tp_socket_set_gate_timeout(fd[0], 50));
        uint32_t out = 42, in = 123;
        ds4_tp tp = {.data_fd = fd[0], .gate_timeout_ms = 50};
        if (failure == 0) {
            ds4_tp_gate_header h = {DS4_TP_BATCH_MAGIC, 39, 0xB16u, 17};
            assert(tp_write_full(fd[1], &h, sizeof(h)));
            assert(shutdown(fd[1], SHUT_WR) == 0);
        } else if (failure == 1) {
            ds4_tp_gate_header h = {DS4_TP_BATCH_MAGIC, 38, 0xB16u, 17};
            assert(tp_write_full(fd[1], &h, sizeof(h)));
        }
        assert(!ds4_tp_big_gate_exchange(&tp, 39, 17, &out, &in, sizeof(in)));
        assert(in == 123);
        close(fd[0]); close(fd[1]);
    }
    puts("TP bulk TCP: exact payloads, chunk boundaries, delayed peer, EOF/desync/timeout: ok");
}

typedef struct {
    ds4_tp tp;
    uint32_t point;
    uint32_t request, cancelled;
    int ok;
} cancel_peer;

static void *exchange_cancel(void *ud) {
    cancel_peer *p = ud;
    p->ok = ds4_tp_sync_checkpoint(&p->tp, NULL, p->point, 4096, 65536,
                                   p->request, &p->cancelled);
    return NULL;
}

static void check_sync_cancellation(void) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    cancel_peer peer[2] = {{{.control_fd = fd[0]}, 2, 0u, 0u, 0},
                           {{.control_fd = fd[1]}, 2, 0u, 0u, 0}};
    for (unsigned i = 0; i < 6; i++) {
        peer[0].request = i == 1;
        peer[1].request = i == 3;
        pthread_t thread;
        assert(pthread_create(&thread, NULL, exchange_cancel, &peer[1]) == 0);
        exchange_cancel(&peer[0]);
        assert(pthread_join(thread, NULL) == 0);
        assert(peer[0].ok && peer[1].ok);
        assert(peer[0].cancelled == (i == 1 || i == 3));
        assert(peer[0].cancelled == peer[1].cancelled);
        assert(!ds4_tp_failed(&peer[0].tp) && !ds4_tp_failed(&peer[1].tp));
    }
    char err[256];
    int status = -1;
    assert(ds4_tp_send_command_ack(&peer[1].tp, 42, DS4_SESSION_SYNC_INTERRUPTED));
    assert(ds4_tp_wait_command_status(&peer[0].tp, 42, &status, "cancel", err, sizeof(err)));
    assert(status == DS4_SESSION_SYNC_INTERRUPTED && !ds4_tp_failed(&peer[0].tp));
    peer[1].point = 3;
    pthread_t thread;
    assert(pthread_create(&thread, NULL, exchange_cancel, &peer[1]) == 0);
    exchange_cancel(&peer[0]);
    assert(pthread_join(thread, NULL) == 0);
    assert(!peer[0].ok && !peer[1].ok);
    assert(ds4_tp_failed(&peer[0].tp) && ds4_tp_failed(&peer[1].tp));
    close(fd[0]); close(fd[1]);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp tp = {.control_fd = fd[0]};
    assert(tp_socket_set_gate_timeout(fd[0], 50));
    uint32_t cancelled = 0;
    assert(!ds4_tp_sync_checkpoint(&tp, NULL, 0, 0, 1, 0u, &cancelled));
    assert(ds4_tp_failed(&tp));
    close(fd[0]); close(fd[1]);
    puts("TP cancellation agreement, reuse, interrupted acknowledgment, mismatch and timeout: ok");
}

static void check_backend_options(void) {
    char err[256];
    ds4_engine_options opt = {.backend = DS4_BACKEND_METAL,
        .tp = {.role = DS4_TP_LEADER, .requested = true}};
    assert(ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.backend = DS4_BACKEND_CPU;
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.backend = DS4_BACKEND_CUDA;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
    assert(ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.ssd_streaming = true;
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.ssd_streaming = false;
    opt.cuda_tensor_parallel = true;
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
#else
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
#endif
    puts("TP backend and mutually exclusive placement options: ok");
}

static void check_logits_halves(void) {
    const float expected[] = {1.25f, -2.5f, 0, -0.0f, 9, -17, 0.125f, 65536};
    float received[10];
    const uint32_t canary = UINT32_C(0xa5a5a5a5);
    for (unsigned mode = 0; mode < 7; mode++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(tp_socket_set_gate_timeout(fd[0], 50));
        ds4_tp leader = {.control_fd = fd[0]}, worker = {.control_fd = fd[1]};
        memset(received, 0xa5, sizeof(received));
        if (mode == 0) {
            for (unsigned repeat = 0; repeat < 3; repeat++) {
                assert(ds4_tp_send_logits_slice(&worker, expected, 8));
                assert(ds4_tp_recv_logits_slice(&leader, received + 1, 8));
                assert(!memcmp(received + 1, expected, sizeof(expected)));
            }
        } else {
            if (mode != 1 && mode != 5) {
                ds4_tp_frame_header h = {DS4_TP_MAGIC,
                    mode == 3 ? DS4_TP_FRAME_STOP : DS4_TP_FRAME_LOGITS,
                    mode == 4 ? sizeof(expected) - sizeof(float) : sizeof(expected)};
                assert(tp_write_full(fd[1], &h, sizeof(h)));
                if (mode == 2 || mode == 6)
                    assert(tp_write_full(fd[1], expected, 2 * sizeof(float)));
            }
            if (mode <= 4) assert(shutdown(fd[1], SHUT_WR) == 0);
            assert(!ds4_tp_recv_logits_slice(&leader, received + 1, 8));
        }
        assert(!memcmp(received, &canary, sizeof(canary)));
        assert(!memcmp(received + 9, &canary, sizeof(canary)));
        close(fd[0]); close(fd[1]);
    }
    puts("TP logits halves: exact frames, reuse, canaries, EOF, invalid frames and timeout: ok");
}

typedef struct {
    ds4_tp tp;
    uint64_t session_id;
    uint64_t ack_session;
    int status;
    int ok;
} star_ack_peer;

static void *star_ack_run(void *ud) {
    star_ack_peer *p = ud;
    char err[256] = "";
    ds4_tp_command cmd;
    p->ok = ds4_tp_recv_command(&p->tp, &cmd, err, sizeof(err)) &&
            cmd.session_id == p->session_id &&
            ds4_tp_send_command_ack(&p->tp, p->ack_session, p->status);
    ds4_tp_command_free(&cmd);
    return NULL;
}

typedef struct {
    ds4_tp tp;
    const float *vals;
    uint32_t count;
    int ok;
} star_logits_peer;

static void *star_logits_run(void *ud) {
    star_logits_peer *p = ud;
    p->ok = ds4_tp_send_logits_slice(&p->tp, p->vals, p->count);
    return NULL;
}

typedef struct {
    ds4_tp tp;
    uint64_t seq;
    uint64_t hash;
    char err[256];
    int rc;
} star_hash_peer;

static void *star_hash_run(void *ud) {
    star_hash_peer *p = ud;
    p->rc = ds4_tp_hash_check(&p->tp, p->seq, p->hash, p->err, sizeof(p->err));
    return NULL;
}

static void check_star_command_plane(void) {
    int c1[2], d1[2], c2[2], d2[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c1) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, d1) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c2) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, d2) == 0);
    ds4_tp leader = {.control_fd = c1[0], .data_fd = d1[0], .rank = 0,
                     .world = 3, .gate_timeout_ms = 3000};
    ds4_tp peer = {.control_fd = c2[0], .data_fd = d2[0], .rank = 2,
                   .world = 3, .gate_timeout_ms = 3000};
    ds4_tp worker1 = {.control_fd = c1[1], .data_fd = d1[1], .rank = 1,
                      .world = 3, .gate_timeout_ms = 3000};
    ds4_tp worker2 = {.control_fd = c2[1], .data_fd = d2[1], .rank = 2,
                      .world = 3, .gate_timeout_ms = 3000};
    ds4_tp *peer_ptrs[1] = {&peer};
    leader.n_peers = 1;
    leader.peers = peer_ptrs;
    char err[256];
    pthread_t t1, t2;

    const unsigned max_rows = DS4_TP_BATCH_MAX_ROWS;
    const unsigned wide_rows = 2u * max_rows;
    ds4_tp_batch_item items[2 * DS4_TP_BATCH_MAX_ROWS + 1];
    for (unsigned i = 0; i < wide_rows + 1u; i++)
        items[i] = (ds4_tp_batch_item){.session_id = 100u + i, .token = 17 + (int)i};
    ds4_tp *workers[] = {&worker1, &worker2};
    assert(ds4_tp_check_native_batch(&leader, items, max_rows + 1u, max_rows + 1u,
                                     DS4_TP_BATCH_EXEC_FLAG_ROWS, 0, err, sizeof(err)) == 1);
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, wide_rows,
                                     DS4_TP_BATCH_EXEC_MEMBERS | DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL,
                                     0, err, sizeof(err)) == 1);
    for (unsigned round = 0; round < 7; round++) {
        const unsigned count = round >= 5 ? 2u : round == 4 ? wide_rows + 1u : wide_rows;
        const unsigned first = count == wide_rows && (round & 1u) ? max_rows : count;
        const uint32_t first_exec = count == wide_rows + 1u ? DS4_TP_BATCH_EXEC_MEMBERS :
                                    first <= DS4_TP_BATCH_MAX_ROWS ? DS4_TP_BATCH_EXEC_FLAG_ROWS :
                                                                   DS4_TP_BATCH_EXEC_BIG_ROWS;
        const uint32_t second_exec = first == count ? 0u :
                                     DS4_TP_BATCH_EXEC_BIG_ROWS | DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL;
        for (unsigned rank = 0; rank < 2; rank++)
            assert(ds4_tp_send_command_ack(workers[rank], 0,
                    round == rank || (round == 5 && rank == 1) ? DS4_BATCH_ROWS_REFUSED : 0));
        const int admitted = ds4_tp_check_native_batch(&leader, items, count, first,
                                                       first_exec, second_exec, err, sizeof(err));
        assert(admitted == (round < 2 || round == 5 ? DS4_BATCH_ROWS_REFUSED : 0));
        for (unsigned rank = 0; rank < 2; rank++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH && cmd.first_count == first);
            assert(cmd.first_exec == first_exec && cmd.second_exec == second_exec);
            assert(cmd.n_items == count && !memcmp(cmd.native_rows, items, count * sizeof(*items)));
            ds4_tp_command_free(&cmd);
        }
        if (admitted) {
            assert(!ds4_tp_failed(&leader));
            assert(!ds4_tp_send_eval_batch_rows(&leader, items, first));
            continue;
        }
        for (unsigned at = 0; at < count; at += first) {
            assert(ds4_tp_send_eval_batch_rows(&leader, items + at, first));
            assert(atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
            assert(atomic_load_explicit(&peer.batch_decode_active, memory_order_acquire));
            for (unsigned rank = 0; rank < 2; rank++) {
                ds4_tp_command cmd;
                assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
                assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS && cmd.n_items == first);
                assert(!memcmp(cmd.native_rows, items + at, first * sizeof(*items)));
                ds4_tp_command_free(&cmd);
            }
        }
        assert(ds4_tp_finish_native_batch(&leader));
        assert(!atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
        assert(!atomic_load_explicit(&peer.batch_decode_active, memory_order_acquire));
    }
    assert(ds4_tp_send_eval_batch(&leader, items, 4));
    assert(atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
    assert(atomic_load_explicit(&peer.batch_decode_active, memory_order_acquire));
    for (unsigned rank = 0; rank < 2; rank++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH && cmd.n_items == 4);
        ds4_tp_command_free(&cmd);
        assert(ds4_tp_send_command_ack(workers[rank], 0, 0));
    }
    assert(ds4_tp_leader_wait_command_ack(&leader, 0, "eval batch", err, sizeof(err)));
    assert(!atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
    assert(!atomic_load_explicit(&peer.batch_decode_active, memory_order_acquire));
    assert(ds4_tp_send_eval_batch(&leader, items, 2));
    assert(atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
    assert(ds4_tp_send_eval(&leader, 100, 1, 7, 1));
    assert(!atomic_load_explicit(&leader.batch_decode_active, memory_order_acquire));
    assert(!atomic_load_explicit(&peer.batch_decode_active, memory_order_acquire));
    for (unsigned rank = 0; rank < 2; rank++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH && cmd.n_items == 2);
        ds4_tp_command_free(&cmd);
        assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL && cmd.session_id == 100 && cmd.value == 7);
        ds4_tp_command_free(&cmd);
    }
    free(leader.native_batch.wide_items);
    leader.native_batch.wide_items = NULL;
    leader.native_batch.wide_cap = 0;
    free(leader.native_cache.wide_ids);
    leader.native_cache.wide_ids = NULL;
    leader.native_cache.wide_cap = 0;

    star_ack_peer aw1 = {worker1, 7, 7, 0, 0}, aw2 = {worker2, 7, 7, 0, 0};
    assert(pthread_create(&t1, NULL, star_ack_run, &aw1) == 0);
    assert(pthread_create(&t2, NULL, star_ack_run, &aw2) == 0);
    assert(ds4_tp_send_session_create(&leader, 7, 4096));
    memset(err, 0, sizeof(err));
    assert(ds4_tp_leader_wait_command_ack(&leader, 7, "session create",
                                          err, sizeof(err)));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(aw1.ok && aw2.ok);
    assert(!ds4_tp_failed(&leader) && !ds4_tp_failed(&peer));

    aw2.status = 5;
    assert(pthread_create(&t1, NULL, star_ack_run, &aw1) == 0);
    assert(pthread_create(&t2, NULL, star_ack_run, &aw2) == 0);
    assert(ds4_tp_send_session_create(&leader, 7, 4096));
    memset(err, 0, sizeof(err));
    assert(!ds4_tp_leader_wait_command_ack(&leader, 7, "status check",
                                           err, sizeof(err)));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(strstr(err, "link 1") && strstr(err, "rank 2"));
    assert(!ds4_tp_failed(&leader));

    const uint8_t checkpoint[] = {7, 11, 19};
    const int restore[][3] = {
        {0, 0, 0},
        {DS4_TP_STATE_TARGET_ONLY, 0, 0},
        {0, DS4_TP_STATE_TARGET_ONLY, 0},
        {0, 0, DS4_TP_STATE_TARGET_ONLY},
        {0, DS4_TP_STATE_TARGET_ONLY, 1},
        {1, DS4_TP_STATE_TARGET_ONLY, 0},
        {0, 0, 0},
    };
    for (size_t i = 0; i < sizeof(restore) / sizeof(*restore); i++) {
        const int *status = restore[i];
        const bool ok = status[0] <= 0 && status[1] <= 0 && status[2] <= 0;
        const bool target_only = ok && (status[0] || status[1] || status[2]);
        assert(ds4_tp_send_state_push(&leader, 7, checkpoint, sizeof(checkpoint)));
        for (unsigned rank = 0; rank < 2; rank++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_STATE_PUSH && cmd.session_id == 7);
            assert(cmd.blob_bytes == sizeof(checkpoint) && !memcmp(cmd.blob, checkpoint, sizeof(checkpoint)));
            ds4_tp_command_free(&cmd);
            assert(ds4_tp_send_command_ack(workers[rank], 7, status[rank + 1u]));
            if (target_only) assert(ds4_tp_send_command_ack(workers[rank], 7, 0));
        }
        bool agreed = false;
        assert(ds4_tp_finish_state_push(&leader, 7, status[0], &agreed, err, sizeof(err)) == ok);
        assert(agreed == target_only && !ds4_tp_failed(&leader));
        for (unsigned rank = 0; target_only && rank < 2; rank++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[rank], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_STATE_TARGET_ONLY && cmd.session_id == 7);
            ds4_tp_command_free(&cmd);
        }
    }

    cancel_peer sc1 = {worker1, 2, 0u, 0u, 0};
    cancel_peer sc2 = {worker2, 2, 0u, 0u, 0};
    for (unsigned i = 0; i < 6; i++) {
        sc1.request = i == 3;
        sc2.request = i == 3;
        uint32_t lcancelled = 0;
        assert(pthread_create(&t1, NULL, exchange_cancel, &sc1) == 0);
        assert(pthread_create(&t2, NULL, exchange_cancel, &sc2) == 0);
        assert(ds4_tp_leader_sync_checkpoint(&leader, 2, 4096, 65536,
                                             (uint32_t)(i == 1), &lcancelled));
        assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
        assert(sc1.ok && sc2.ok);
        assert(lcancelled == (i == 1 || i == 3));
        assert(sc1.cancelled == lcancelled && sc2.cancelled == lcancelled);
        assert(!ds4_tp_failed(&leader));
    }

    const float own[4] = {1, 1, 1, 1};
    const float w1[4] = {2, 2, 2, 2};
    const float w2[4] = {3, 3, 3, 3};
    float buf[12];
    memcpy(buf, own, sizeof(own));
    star_logits_peer lw1 = {worker1, w1, 4, 0}, lw2 = {worker2, w2, 4, 0};
    assert(pthread_create(&t1, NULL, star_logits_run, &lw1) == 0);
    assert(pthread_create(&t2, NULL, star_logits_run, &lw2) == 0);
    assert(ds4_tp_leader_recv_logits_slices(&leader, buf, 4, 4));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(lw1.ok && lw2.ok);
    assert(!memcmp(buf, own, sizeof(own)));
    assert(!memcmp(buf + 4, w1, sizeof(w1)));
    assert(!memcmp(buf + 8, w2, sizeof(w2)));

    star_hash_peer hw1 = {worker1, 9, 0xABCDEF, {0}, 0};
    star_hash_peer hw2 = {worker2, 9, 0xABCDEF, {0}, 0};
    assert(pthread_create(&t1, NULL, star_hash_run, &hw1) == 0);
    assert(pthread_create(&t2, NULL, star_hash_run, &hw2) == 0);
    memset(err, 0, sizeof(err));
    assert(ds4_tp_leader_hash_check(&leader, 9, 0xABCDEF, err, sizeof(err)) == 1);
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(hw1.rc == 1 && hw2.rc == 1);

    hw2.hash = 0xDEADBEEF;
    assert(pthread_create(&t1, NULL, star_hash_run, &hw1) == 0);
    assert(pthread_create(&t2, NULL, star_hash_run, &hw2) == 0);
    memset(err, 0, sizeof(err));
    assert(ds4_tp_leader_hash_check(&leader, 9, 0xABCDEF, err, sizeof(err)) == -1);
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(hw1.rc == 1 && hw2.rc == -1);
    assert(strstr(err, "worker 2"));

    star_ack_peer fw1 = {worker1, 11, 11, 0, 0};
    star_ack_peer fw2 = {worker2, 11, 99, 0, 0};
    assert(pthread_create(&t1, NULL, star_ack_run, &fw1) == 0);
    assert(pthread_create(&t2, NULL, star_ack_run, &fw2) == 0);
    assert(ds4_tp_send_session_create(&leader, 11, 4096));
    memset(err, 0, sizeof(err));
    assert(!ds4_tp_leader_wait_command_ack(&leader, 11, "failure path",
                                           err, sizeof(err)));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0);
    assert(strstr(err, "link 1") && strstr(err, "rank 2"));
    assert(ds4_tp_failed(&leader) && ds4_tp_failed(&peer));
    assert(!ds4_tp_failed(&worker1));
    close(c1[0]); close(c1[1]); close(d1[0]); close(d1[1]);
    close(c2[0]); close(c2[1]); close(d2[0]); close(d2[1]);
    puts("TP star command plane: fan-out acks, status, sync, logits fan-in, hash, failure: ok");
}

static void check_star_logits_remainder(uint32_t world, uint32_t vocab) {
    const uint32_t slice = vocab / world;
    const uint32_t last = vocab - (world - 1u) * slice;
    int cf[3][2], df[3][2];
    for (uint32_t k = 0; k < 3; k++) {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf[k]) == 0);
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, df[k]) == 0);
    }
    ds4_tp leader = {.control_fd = cf[0][0], .data_fd = df[0][0], .rank = 0,
                     .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker1 = {.control_fd = cf[0][1], .data_fd = df[0][1], .rank = 1,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker2 = {.control_fd = cf[1][1], .data_fd = df[1][1], .rank = 2,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker3 = {.control_fd = cf[2][1], .data_fd = df[2][1], .rank = 3,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp p1 = {.control_fd = cf[1][0], .data_fd = df[1][0], .rank = 2,
                 .world = world, .gate_timeout_ms = 3000};
    ds4_tp p2 = {.control_fd = cf[2][0], .data_fd = df[2][0], .rank = 3,
                 .world = world, .gate_timeout_ms = 3000};
    ds4_tp *peer_ptrs[2] = {&p1, &p2};
    leader.n_peers = world - 2;
    leader.peers = peer_ptrs;
    float vals[14], buf[14];
    for (uint32_t i = 0; i < vocab; i++) vals[i] = (float)i;
    memset(buf, 0, sizeof(buf));
    memcpy(buf, vals, (size_t)slice * sizeof(float));
    const uint32_t n1 = 1u == world - 1u ? last : slice;
    const uint32_t n2 = 2u == world - 1u ? last : slice;
    const uint32_t n3 = 3u == world - 1u ? last : slice;
    star_logits_peer lw1 = {worker1, vals + slice, n1, 0};
    star_logits_peer lw2 = {worker2, vals + 2u * slice, n2, 0};
    star_logits_peer lw3 = {worker3, vals + (world - 1u) * slice, n3, 0};
    pthread_t t1, t2, t3;
    assert(pthread_create(&t1, NULL, star_logits_run, &lw1) == 0);
    assert(pthread_create(&t2, NULL, star_logits_run, &lw2) == 0);
    assert(pthread_create(&t3, NULL, star_logits_run, &lw3) == 0);
    assert(ds4_tp_leader_recv_logits_slices(&leader, buf, slice, last));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0 &&
           pthread_join(t3, NULL) == 0);
    assert(lw1.ok && lw2.ok && lw3.ok);
    assert(!memcmp(buf, vals, (size_t)vocab * sizeof(float)));
    close(cf[0][0]); close(cf[0][1]); close(df[0][0]); close(df[0][1]);
    close(cf[1][0]); close(cf[1][1]); close(df[1][0]); close(df[1][1]);
    close(cf[2][0]); close(cf[2][1]); close(df[2][0]); close(df[2][1]);
}

typedef struct {
    ds4_tp *tp;
    const ds4_tp_identity *id;
    char err[256];
    int ok;
    ds4_tp_hello_schedule schedule;
} hello_side;

static void *hello_exchange_run(void *ud) {
    hello_side *s = ud;
    s->ok = tp_hello_exchange(s->tp, s->id, s->schedule, 0, s->err, sizeof(s->err));
    return NULL;
}

static void check_hello_world_adoption(void) {
    ds4_tp_identity id = {.gguf_bytes = 1024, .model_id = 7,
                          .n_layer = 1, .n_embd = 64, .n_vocab = 128,
                          .quant_bits = 16, .ctx_size = 4096,
                          .gate_slot_start = 0, .gate_slot_step = 1,
                          .gates_per_token = 1,
                          .gate_slot_mask = {1}};
    ds4_tp_options lopt = {.role = DS4_TP_LEADER,
                           .transport = DS4_TP_TRANSPORT_TCP,
                           .workers = 3};
    ds4_tp_options wopt = {.role = DS4_TP_WORKER,
                           .transport = DS4_TP_TRANSPORT_TCP};
    int cf[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf) == 0);
    ds4_tp leader = {.opt = lopt, .control_fd = cf[0], .rank = 0, .world = 3,
                     .n_peers = 0};
    ds4_tp worker = {.opt = wopt, .control_fd = cf[1], .rank = 1, .world = 0};
    const ds4_tp_hello_schedule schedule = tp_hello_schedule_for_model(id.model_id);
    hello_side hs = {.tp = &worker, .id = &id, .schedule = schedule};
    pthread_t th;
    assert(pthread_create(&th, NULL, hello_exchange_run, &hs) == 0);
    char err[256] = "";
    assert(tp_hello_exchange(&leader, &id, schedule, 0, err, sizeof(err)));
    assert(pthread_join(th, NULL) == 0 && hs.ok);
    assert(leader.world == 3 && leader.rank == 0);
    assert(worker.world == 3 && worker.rank == 1);
    close(cf[0]); close(cf[1]);

    int cf2[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf2) == 0);
    ds4_tp_options wopt2 = {.role = DS4_TP_WORKER,
                            .transport = DS4_TP_TRANSPORT_TCP,
                            .workers = 2};
    ds4_tp leader2 = {.opt = lopt, .control_fd = cf2[0], .rank = 0, .world = 3,
                      .n_peers = 0};
    ds4_tp worker2 = {.opt = wopt2, .control_fd = cf2[1], .rank = 1, .world = 2};
    hello_side hs2 = {.tp = &worker2, .id = &id, .schedule = schedule};
    assert(pthread_create(&th, NULL, hello_exchange_run, &hs2) == 0);
    memset(err, 0, sizeof(err));
    assert(!tp_hello_exchange(&leader2, &id, schedule, 0, err, sizeof(err)));
    assert(pthread_join(th, NULL) == 0 && !hs2.ok);
    assert(strstr(err, "world mismatch") && strstr(hs2.err, "world mismatch"));
    close(cf2[0]); close(cf2[1]);
}

static void check_dense_range(void) {
    const uint32_t even[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t one_one[DS4_TP_SHARE_SLOTS] = {1, 1};
    const uint32_t odd[DS4_TP_SHARE_SLOTS] = {21, 43};
    const uint32_t two_one[DS4_TP_SHARE_SLOTS] = {2, 1};
    uint32_t first, count;
    ds4_tp_dense_range(NULL, 0, 2, 64, 1, &first, &count);
    assert(first == 0 && count == 32);
    ds4_tp_dense_range(even, 1, 2, 65, 1, &first, &count);
    assert(first == 32 && count == 33);
    ds4_tp_dense_range(one_one, 1, 2, 65, 1, &first, &count);
    assert(first == 32 && count == 33);
    ds4_tp_dense_range(odd, 0, 2, 64, 1, &first, &count);
    assert(first == 0 && count == 21);
    ds4_tp_dense_range(odd, 1, 2, 64, 1, &first, &count);
    assert(first == 21 && count == 43);
    ds4_tp_dense_range(two_one, 0, 2, 12288, 256, &first, &count);
    assert(first == 0 && count == 8192);
    const struct {
        uint32_t world, units, align;
        uint32_t shares[DS4_TP_SHARE_SLOTS], counts[DS4_TP_SHARE_SLOTS];
    } cases[] = {
        {2, 65, 2, {65536, 1}, {62, 3}},
        {3, 32, 1, {100, 1, 100}, {16, 1, 15}},
        {3, 64, 1, {100, 1, 100}, {32, 1, 31}},
        {8, 33, 2, {100, 1, 1, 1, 1, 1, 1, 100}, {16, 2, 2, 2, 2, 2, 2, 5}},
        {3,  2, 1, {100, 1, 100}, {1, 0, 1}},
        {3, UINT32_MAX, 1, {UINT32_MAX, UINT32_MAX, UINT32_MAX}, {1431655765u, 1431655765u, 1431655765u}},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t next = 0;
        for (uint32_t r = 0; r < cases[i].world; r++) {
            ds4_tp_dense_range(cases[i].shares, r, cases[i].world, cases[i].units,
                               cases[i].align, &first, &count);
            assert(first == next && first % cases[i].align == 0 && count == cases[i].counts[r]);
            next = first + count;
        }
        assert(next == cases[i].units);
    }
    const uint32_t tables[][DS4_TP_SHARE_SLOTS] = {
        {0}, {1, 1}, {2, 1}, {21, 43}, {5, 3, 2}, {7, 1, 1, 1}, {1, 2, 3, 4, 5, 6, 7, 8},
    };
    const uint32_t worlds[] = {2, 2, 2, 2, 3, 4, 8};
    const uint32_t units[] = {64, 65, 96, 12288, 4096, 129280, 7};
    const uint32_t aligns[] = {1, 2, 32, 256};
    for (size_t t = 0; t < sizeof(worlds) / sizeof(*worlds); t++) {
        for (size_t u = 0; u < sizeof(units) / sizeof(*units); u++) {
            for (size_t a = 0; a < sizeof(aligns) / sizeof(*aligns); a++) {
                uint32_t next = 0;
                for (uint32_t r = 0; r < worlds[t]; r++) {
                    ds4_tp_dense_range(tables[t], r, worlds[t], units[u], aligns[a],
                                       &first, &count);
                    assert(first == next);
                    assert(first % aligns[a] == 0);
                    assert(units[u] / aligns[a] < worlds[t] || count >= aligns[a]);
                    next = first + count;
                }
                assert(next == units[u]);
            }
        }
    }

    ds4_tp_set_active_shares(NULL, 0);
    unsetenv("DS4_TP_DENSE_SHARES");
    unsetenv("DS4_TP_EXPERT_SHARES");
    assert(!ds4_tp_proportional_split(0, 0, 8, &first, &count));
    assert(!ds4_tp_proportional_split(2, 2, 8, &first, &count));
    assert(!ds4_tp_proportional_split(0, 2, 0, &first, &count));
    assert(!ds4_tp_proportional_split(0, 2, 1, &first, &count));
    assert(first == 0 && count == 1);
    assert(!ds4_tp_proportional_split(1, 2, 1, &first, &count));
    assert(first == 1 && count == 0);
    assert(ds4_tp_proportional_split(0, 1, 8, &first, &count) && first == 0 && count == 8);
    assert(ds4_tp_proportional_split(0, 2, 65, &first, &count) && first == 0 && count == 32);
    assert(ds4_tp_proportional_split(1, 2, 65, &first, &count) && first == 32 && count == 33);

    const uint32_t s_384_128[2] = {384, 128};
    ds4_tp_set_active_shares(s_384_128, 2);
    assert(ds4_tp_proportional_split(0, 2, 8, &first, &count) && first == 0 && count == 6);
    assert(ds4_tp_proportional_split(1, 2, 8, &first, &count) && first == 6 && count == 2);
    assert(ds4_tp_proportional_split(0, 2, 16, &first, &count) && first == 0 && count == 12);
    assert(ds4_tp_proportional_split(1, 2, 16, &first, &count) && first == 12 && count == 4);
    assert(ds4_tp_decode_unit_range(0, 2, 248320, 256, &first, &count) &&
           first == 0 && count == 186112);
    uint32_t f1 = 0, c1 = 0;
    assert(ds4_tp_decode_unit_range(1, 2, 248320, 256, &f1, &c1) &&
           f1 == count && count + c1 == 248320);

    const uint32_t s_2_1[2] = {2, 1};
    ds4_tp_set_active_shares(s_2_1, 2);
    assert(ds4_tp_proportional_split(0, 2, 8, &first, &count) && first == 0 && count == 5);
    assert(ds4_tp_proportional_split(1, 2, 8, &first, &count) && first == 5 && count == 3);
    assert(ds4_tp_proportional_split(0, 2, 16, &first, &count) && first == 0 && count == 11);
    assert(ds4_tp_proportional_split(1, 2, 16, &first, &count) && first == 11 && count == 5);
    assert(ds4_tp_proportional_split(0, 2, 2, &first, &count) && first == 0 && count == 1);
    assert(ds4_tp_proportional_split(1, 2, 2, &first, &count) && first == 1 && count == 1);

    const uint32_t s_skew_hi[2] = {999, 1};
    const uint32_t s_skew_lo[2] = {1, 999};
    ds4_tp_set_active_shares(s_skew_hi, 2);
    assert(ds4_tp_proportional_split(0, 2, 2, &first, &count) && first == 0 && count == 1);
    assert(ds4_tp_proportional_split(1, 2, 2, &first, &count) && first == 1 && count == 1);
    ds4_tp_set_active_shares(s_skew_lo, 2);
    assert(ds4_tp_proportional_split(0, 2, 2, &first, &count) && first == 0 && count == 1);
    assert(ds4_tp_proportional_split(1, 2, 2, &first, &count) && first == 1 && count == 1);

    ds4_tp_set_active_shares(NULL, 0);
    setenv("DS4_TP_EXPERT_SHARES", "2,1", 1);
    assert(ds4_tp_proportional_split(0, 2, 48, &first, &count) && first == 0 && count == 32);
    assert(ds4_tp_proportional_split(1, 2, 48, &first, &count) && first == 32 && count == 16);
    setenv("DS4_TP_DENSE_SHARES", "3,1", 1);
    assert(ds4_tp_proportional_split(0, 2, 48, &first, &count) && first == 0 && count == 36);
    assert(ds4_tp_proportional_split(1, 2, 48, &first, &count) && first == 36 && count == 12);
    unsetenv("DS4_TP_DENSE_SHARES");
    unsetenv("DS4_TP_EXPERT_SHARES");
}

static void check_tp_schedules(void) {
    static const char *const names[DS4_TP_SCHED_KINDS] = { "mesh", "heads", "cube", "ring" };
    ds4_tp_sched t[8];
    char why[256];
    for (uint32_t k = 0; k < DS4_TP_SCHED_KINDS; k++) {
        for (uint32_t W = 2; W <= 8; W++) {
            bool built = true;
            for (uint32_t r = 0; r < W; r++)
                built = built && ds4_tp_sched_build((ds4_tp_sched_kind)k, W, r, &t[r]);
            if (!built) continue;
            why[0] = '\0';
            if (!ds4_tp_sched_check_tables(t, W, why, sizeof(why))) {
                fprintf(stderr, "schedule %s at world %u: %s\n", names[k], W, why);
                assert(0);
            }
        }
    }
    for (uint32_t r = 0; r < 6; r++) assert(ds4_tp_sched_build(DS4_TP_SCHED_HEADS, 6, r, &t[r]));
    ds4_tp_sched_step *h = &t[3].step[1];
    const uint8_t a = h->add[0].a;
    h->add[0].a = h->add[0].b;
    h->add[0].b = a;
    assert(!ds4_tp_sched_check_tables(t, 6, why, sizeof(why)) && strstr(why, "sums"));
    for (uint32_t r = 0; r < 8; r++) assert(ds4_tp_sched_build(DS4_TP_SCHED_RING, 8, r, &t[r]));
    t[5].step[0].xfer[0].recv = DS4_TP_SCHED_NONE;
    assert(!ds4_tp_sched_check_tables(t, 8, why, sizeof(why)) && strstr(why, "does not receive"));
    for (uint32_t r = 0; r < 4; r++) assert(ds4_tp_sched_build(DS4_TP_SCHED_MESH, 4, r, &t[r]));
    for (uint32_t r = 0; r < 4; r++) t[r].step[0].add[2].b = 1u + 1u;
    assert(!ds4_tp_sched_check_tables(t, 4, why, sizeof(why)) && strstr(why, "times"));
    puts("TP schedules: mesh, heads, cube and ring prove out at every world they serve; broken tables refused: ok");
}

static void check_is_rdma_aggregate(void) {
    ds4_tp peer = {.rdma_active = true};
    ds4_tp *peers[1] = {&peer};
    ds4_tp leader = {.rdma_active = true, .n_peers = 1, .peers = peers};
    assert(ds4_tp_is_rdma(&leader));
    peer.rdma_active = false;
    assert(!ds4_tp_is_rdma(&leader));
    leader.rdma_active = false;
    assert(!ds4_tp_is_rdma(&leader));
}

static void check_failed_world(void) {
    for (unsigned world = 2; world <= 3; world++) {
        int fd[2], extra[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, extra) == 0);
        ds4_tp peer = {.control_fd = extra[0], .data_fd = extra[0], .rank = 2};
        ds4_tp *peers[1] = {&peer};
        ds4_tp tp = {.control_fd = fd[0], .data_fd = fd[0], .n_layer = 1};
        if (world == 3) { tp.peers = peers; tp.n_peers = 1; }
        ds4_tp_mark_failed(world == 3 ? &peer : &tp);
        assert(ds4_tp_failed(&tp));
        const int token = 7;
        uint32_t out = 42, in = 123;
        assert(!ds4_tp_send_session_create(&tp, 1, 4096));
        assert(!ds4_tp_send_sync(&tp, 1, &token, 1));
        assert(!ds4_tp_send_eval(&tp, 1, 1, token, 0));
        assert(!ds4_tp_send_glm_mtp(&tp, 1, 1, token, 1, 0u));
        assert(!ds4_tp_send_verify(&tp, 1, &token, 1));
        assert(!ds4_tp_send_verify_commit(&tp, 0, 1));
        assert(!ds4_tp_send_rewind(&tp, 1, 0));
        assert(!ds4_tp_send_stop(&tp));
        assert(!ds4_tp_gate_exchange(&tp, 0, 0, 1));
        assert(!ds4_tp_batch_gate_exchange(&tp, 0, 2, 1));
        assert(!ds4_tp_big_gate_exchange(&tp, 0, 1, &out, &in, sizeof(out)));
        const uint32_t first_slot = 0;
        assert(!ds4_tp_batch_block_begin(&tp, 2, &first_slot, 1, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(!ds4_tp_batch_block_end(&tp));
        assert(in == 123 && ds4_tp_failed(&tp));
        char byte;
        assert(recv(fd[1], &byte, 1, MSG_DONTWAIT) == -1 &&
               (errno == EAGAIN || errno == EWOULDBLOCK));
        assert(recv(extra[1], &byte, 1, MSG_DONTWAIT) == -1 &&
               (errno == EAGAIN || errno == EWOULDBLOCK));
        if (world == 2) tp.mesh_link[1] = &peer;
        ds4_tp_abort_native_batch(&tp);
        assert(recv(fd[1], &byte, 1, MSG_DONTWAIT) == 0);
        assert(recv(extra[1], &byte, 1, MSG_DONTWAIT) == 0);
        close(fd[0]); close(fd[1]); close(extra[0]); close(extra[1]);
    }
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp tp = {.control_fd = fd[0], .data_fd = fd[0], .n_layer = 1};
    close(fd[1]);
    signal(SIGPIPE, SIG_IGN);
    assert(!ds4_tp_send_eval(&tp, 1, 1, 7, 0));
    assert(ds4_tp_failed(&tp));
    close(fd[0]);
    puts("TP failed worlds refuse commands and gates without I/O: ok");
}

static void check_multimodal_wire(ds4_tp *leader, ds4_tp *worker) {
    enum { EMBD = 4 };
    leader->n_embd = worker->n_embd = EMBD;
    float rows_a[2 * EMBD], rows_b[3 * EMBD];
    for (int i = 0; i < 2 * EMBD; i++) rows_a[i] = 0.25f * (float)i;
    for (int i = 0; i < 3 * EMBD; i++) rows_b[i] = -0.5f * (float)i - 1.0f;
    ds4_vision_span spans[2];
    memset(spans, 0, sizeof(spans));
    spans[0].token_start = 1;
    spans[0].embedding = (ds4_vision_embedding){.data = rows_a, .token_count = 2, .layout = 1,
        .grid_width = 2, .grid_height = 1, .width = 28, .height = 14, .content_width = 27, .content_height = 13};
    spans[1].token_start = 4;
    spans[1].embedding = (ds4_vision_embedding){.data = rows_b, .token_count = 3, .layout = 0,
        .grid_width = 1, .grid_height = 3, .width = 14, .height = 42, .content_width = 12, .content_height = 40};
    for (int i = 0; i < 32; i++) {
        spans[0].embedding.fingerprint[i] = (uint8_t)i;
        spans[1].embedding.fingerprint[i] = (uint8_t)(255 - i);
    }
    const int tokens[] = {1, 9, 9, 2, 9, 9, 9, 3};
    char err[256] = "";
    ds4_tp_command cmd;
    assert(ds4_tp_send_sync_multimodal(leader, 42, tokens, 8, spans, 2));
    assert(ds4_tp_recv_command(worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_SYNC_MULTIMODAL && cmd.n_tokens == 8 && cmd.n_images == 2);
    assert(memcmp(cmd.tokens, tokens, sizeof(tokens)) == 0);
    for (uint32_t i = 0; i < 2; i++) {
        const ds4_vision_embedding *sent = &spans[i].embedding;
        ds4_vision_embedding got;
        memcpy(&got, &cmd.images[i].embedding, sizeof(got));
        assert(cmd.images[i].token_start == spans[i].token_start);
        assert(memcmp(got.data, sent->data, (size_t)sent->token_count * EMBD * sizeof(float)) == 0);
        got.data = sent->data;
        assert(memcmp(&got, sent, sizeof(got)) == 0);
    }
    ds4_tp_command_free(&cmd);
    spans[1].embedding.grid_height = 4;
    assert(ds4_tp_send_sync_multimodal(leader, 42, tokens, 8, spans, 2));
    assert(!ds4_tp_recv_command(worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    spans[1].embedding.grid_height = 3;
    assert(ds4_tp_send_sync_multimodal(leader, 42, tokens, 6, spans, 2));
    assert(!ds4_tp_recv_command(worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    leader->n_embd = worker->n_embd = 0;
    puts("TP multimodal sync: every embedding field and row reaches the worker: ok");
}

enum { HELLO_HY4_MODEL_ID = 8 };

typedef enum {
    HELLO_MATCH,
    HELLO_ATTN_SPLIT,
    HELLO_RDMA_BATCH_BLOCK,
    HELLO_RDMA_PERSIST_BLOCK,
    HELLO_RDMA_BATCH_STRIPE,
    HELLO_NATIVE_BATCH_CACHE,
    HELLO_M5_VOCAB_SPLIT,
    HELLO_M5_PREFILL_BF16,
    HELLO_RETIRED_LEADER,
    HELLO_RETIRED_WORKER,
} hello_difference;

static void check_hello_schedule(uint32_t model_id, uint32_t world, hello_difference difference,
                                 uint32_t worker_chunk, uint32_t leader_kv, uint32_t worker_kv, const char *reason) {
    ds4_tp_identity id = {.gguf_bytes = 1024, .model_id = model_id,
                          .n_layer = 1, .n_embd = 64, .n_vocab = 128,
                          .quant_bits = 16, .ctx_size = 4096,
                          .gate_slot_step = 1, .gates_per_token = 1, .gate_slot_mask = {1}};
    int cf[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf) == 0);
    const uint32_t peer_rank = world - 1u;
    ds4_tp leader = {.opt = {.role = DS4_TP_LEADER, .transport = DS4_TP_TRANSPORT_TCP},
                     .control_fd = cf[0], .rank = world == 2 ? 0 : (int)peer_rank, .world = world};
    ds4_tp worker = {.opt = {.role = DS4_TP_WORKER, .transport = DS4_TP_TRANSPORT_TCP,
                             .rank = peer_rank},
                     .control_fd = cf[1], .rank = 1};
    ds4_tp_hello_schedule schedule = tp_hello_schedule_for_model(model_id);
    assert((schedule.kv_bits != 0u) == (model_id == HELLO_HY4_MODEL_ID));
    if (leader_kv) schedule.kv_bits = leader_kv;
    if (difference == HELLO_ATTN_SPLIT) {
        assert(setenv("DS4_HY4_TP_ATTN_SPLIT", "1", 1) == 0);
        assert(setenv("DS4_HY4_MOE_TILES", "0", 1) == 0);
    } else if (difference == HELLO_RDMA_BATCH_BLOCK) {
        assert(setenv("DS4_TP_RDMA_BATCH_BLOCK", "0", 1) == 0);
    } else if (difference == HELLO_RDMA_PERSIST_BLOCK) {
        assert(setenv("DS4_TP_RDMA_PERSIST_BLOCK", "0", 1) == 0);
    } else if (difference == HELLO_RDMA_BATCH_STRIPE) {
        assert(setenv("DS4_TP_RDMA_BATCH_STRIPE", "0", 1) == 0);
    } else if (difference == HELLO_NATIVE_BATCH_CACHE) {
        assert(setenv("DS4_TP_NATIVE_BATCH_CACHE", "0", 1) == 0);
    } else if (difference == HELLO_M5_VOCAB_SPLIT) {
        assert(setenv("DS4_M5_TP_VOCAB_SPLIT", "0", 1) == 0);
    } else if (difference == HELLO_M5_PREFILL_BF16) {
        assert(setenv("DS4_M5_TP_PREFILL_BF16", "0", 1) == 0);
    }
    hello_side peer = {.tp = &worker, .id = &id, .schedule = tp_hello_schedule_for_model(model_id)};
    if (difference == HELLO_ATTN_SPLIT) {
        assert(unsetenv("DS4_HY4_TP_ATTN_SPLIT") == 0);
        assert(unsetenv("DS4_HY4_MOE_TILES") == 0);
    } else if (difference == HELLO_RDMA_BATCH_BLOCK) {
        assert(unsetenv("DS4_TP_RDMA_BATCH_BLOCK") == 0);
    } else if (difference == HELLO_RDMA_PERSIST_BLOCK) {
        assert(unsetenv("DS4_TP_RDMA_PERSIST_BLOCK") == 0);
    } else if (difference == HELLO_RDMA_BATCH_STRIPE) {
        assert(unsetenv("DS4_TP_RDMA_BATCH_STRIPE") == 0);
    } else if (difference == HELLO_NATIVE_BATCH_CACHE) {
        assert(unsetenv("DS4_TP_NATIVE_BATCH_CACHE") == 0);
    } else if (difference == HELLO_M5_VOCAB_SPLIT) {
        assert(unsetenv("DS4_M5_TP_VOCAB_SPLIT") == 0);
    } else if (difference == HELLO_M5_PREFILL_BF16) {
        assert(unsetenv("DS4_M5_TP_PREFILL_BF16") == 0);
    }
    if (worker_chunk) peer.schedule.prefill_chunk = worker_chunk;
    if (worker_kv) peer.schedule.kv_bits = worker_kv;
    if (difference == HELLO_RETIRED_LEADER)
        schedule.split_flags |= UINT64_C(1) << 47;
    if (difference == HELLO_RETIRED_WORKER)
        peer.schedule.split_flags |= (UINT64_C(1) << 47) | (UINT64_C(1) << 62);
    pthread_t th;
    assert(pthread_create(&th, NULL, hello_exchange_run, &peer) == 0);
    char err[256] = "";
    const int ok = tp_hello_exchange(&leader, &id, schedule, 0, err, sizeof(err));
    assert(pthread_join(th, NULL) == 0);
    assert(ok == !reason && peer.ok == !reason);
    if (reason) {
        assert(strstr(err, reason) && strstr(peer.err, reason));
    } else {
        assert(worker.world == world && worker.rank == (int)peer_rank);
    }
    close(cf[0]); close(cf[1]);
}

static void check_split_flags_wide(void) {
    assert(unsetenv("DS4_TP_TOKEN") == 0);
    const uint64_t retired = (UINT64_C(1) << 47) | (UINT64_C(1) << 62);
    assert(((tp_split_flags(true) | tp_split_flags(false)) & retired) == 0u);
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_RETIRED_LEADER, 2048, 16, 16, "a split switch");
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_RETIRED_WORKER, 2048, 32, 32, "a split switch");
    assert(setenv("DS4_TP_PREFILL_DROP_AT", "1", 1) == 0);
    assert(setenv("DS4_HY4_TP_ATTN_SPLIT", "1", 1) == 0);
    assert(!strcmp(tp_split_switches[32], "DS4_TP_PREFILL_DROP_AT"));
    assert(!strcmp(tp_split_switches[33], "DS4_HY4_TP_ATTN_SPLIT"));
    assert(((tp_split_flags(true) >> 32) & 3u) == 3u);
    assert((tp_split_flags(false) >> 32) == 1u);
    assert(unsetenv("DS4_TP_PREFILL_DROP_AT") == 0);
    assert(unsetenv("DS4_HY4_TP_ATTN_SPLIT") == 0);
    assert(unsetenv("DS4_HY4_MOE_TILES") == 0);
    const uint64_t split = tp_split_flags(true);
    assert(setenv("DS4_HY4_MOE_TILES", "0", 1) == 0);
    assert(setenv("DS4_HY4_MOE_NAX", "0", 1) == 0);
    assert(tp_split_flags(true) == split);
    assert(unsetenv("DS4_HY4_MOE_TILES") == 0);
    assert(unsetenv("DS4_HY4_MOE_NAX") == 0);
    assert(tp_protocol_version(7u) == 67u && tp_protocol_version(HELLO_HY4_MODEL_ID) == 68u);

    check_hello_schedule(7, 3, HELLO_ATTN_SPLIT, 0, 0, 0, NULL);
    check_hello_schedule(7, 2, HELLO_RDMA_BATCH_BLOCK, 0, 0, 0, "DS4_TP_RDMA_BATCH_BLOCK=0");
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_RDMA_BATCH_BLOCK, 0, 0, 0, "DS4_TP_RDMA_BATCH_BLOCK=0");
    check_hello_schedule(7, 2, HELLO_RDMA_PERSIST_BLOCK, 0, 0, 0, "DS4_TP_RDMA_PERSIST_BLOCK=0");
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_RDMA_PERSIST_BLOCK, 0, 0, 0, "DS4_TP_RDMA_PERSIST_BLOCK=0");
    check_hello_schedule(7, 2, HELLO_RDMA_BATCH_STRIPE, 0, 0, 0, "DS4_TP_RDMA_BATCH_STRIPE=0");
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_RDMA_BATCH_STRIPE, 0, 0, 0, "DS4_TP_RDMA_BATCH_STRIPE=0");
    check_hello_schedule(7, 2, HELLO_NATIVE_BATCH_CACHE, 0, 0, 0, "DS4_TP_NATIVE_BATCH_CACHE=0");
    check_hello_schedule(HELLO_HY4_MODEL_ID, 2, HELLO_NATIVE_BATCH_CACHE, 0, 0, 0, "DS4_TP_NATIVE_BATCH_CACHE=0");
    assert(!strcmp(tp_split_switch_name(10u, 36u), "DS4_M5_TP_VOCAB_SPLIT=0"));
    assert(!strcmp(tp_split_switch_name(10u, 38u), "DS4_M5_TP_PREFILL_BF16=0"));
    check_hello_schedule(10u, 2, HELLO_MATCH, 0, 0, 0, NULL);
    check_hello_schedule(10u, 2, HELLO_M5_VOCAB_SPLIT, 0, 0, 0, "DS4_M5_TP_VOCAB_SPLIT=0");
    check_hello_schedule(10u, 3, HELLO_M5_PREFILL_BF16, 0, 0, 0, "DS4_M5_TP_PREFILL_BF16=0");
    check_hello_schedule(7u, 2, HELLO_M5_VOCAB_SPLIT, 0, 0, 0, NULL);
    check_hello_schedule(7u, 2, HELLO_M5_PREFILL_BF16, 0, 0, 0, NULL);
    const uint32_t worlds[] = {2u, 3u, DS4_TP_SHARE_SLOTS};
    for (size_t i = 0; i < sizeof(worlds) / sizeof(*worlds); i++) {
        const uint32_t world = worlds[i];
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_MATCH, 2048, 0, 0, NULL);
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_MATCH, 2048, 32, 32, NULL);
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_MATCH, 2048, 16, 32, "DS4_HY4_KV_F32");
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_MATCH, 2048, 32, 16, "DS4_HY4_KV_F32");
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_MATCH, 1024, 0, 0, "effective prefill chunks differ");
        check_hello_schedule(HELLO_HY4_MODEL_ID, world, HELLO_ATTN_SPLIT, 2048, 0, 0, "DS4_HY4_TP_ATTN_SPLIT");
    }
    puts("TP HELLO: HY4 split flags are scoped to HY4; both KV formats join with matching precision and chunk: ok");
    puts("TP HELLO: retired split flags are refused in either role: ok");
}

static void check_legacy_hello(void) {
    const ds4_tp_identity id = {.gguf_bytes = 1024, .model_id = HELLO_HY4_MODEL_ID,
                               .n_layer = 1, .n_embd = 64, .n_vocab = 128};
    const ds4_tp_hello_schedule schedule = tp_hello_schedule_for_model(id.model_id);
    for (int leader = 0; leader <= 1; leader++) {
        int cf[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf) == 0);
        assert(tp_socket_set_gate_timeout(cf[0], 1000));
        ds4_tp local = {.opt = {.role = leader ? DS4_TP_LEADER : DS4_TP_WORKER,
                                .transport = DS4_TP_TRANSPORT_TCP},
                        .control_fd = cf[0], .rank = leader ? 0 : 1, .world = 2};
        const uint32_t v63_hello[96] = {DS4_TP_MAGIC, 63, leader ? DS4_TP_WORKER : DS4_TP_LEADER};
        assert(tp_write_full(cf[1], v63_hello, sizeof(v63_hello)));
        char err[256] = "";
        assert(!tp_hello_exchange(&local, &id, schedule, 0, err, sizeof(err)));
        assert(strstr(err, "tp hello: protocol version 63 !="));
        uint32_t reply[96];
        assert(tp_read_full(cf[1], reply, sizeof(reply)));
        assert(reply[0] == DS4_TP_MAGIC && reply[1] != 63);
        close(cf[0]); close(cf[1]);
        const uint32_t versions[] = {64u, 65u, 66u, 67u, 69u};
        for (size_t i = 0; i < sizeof(versions) / sizeof(*versions); i++) {
            assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf) == 0);
            assert(tp_socket_set_gate_timeout(cf[0], 1000));
            local.control_fd = cf[0];
            const ds4_tp_hello_fixed old = {
                .magic = DS4_TP_MAGIC, .version = versions[i], .role = v63_hello[2], .prefill_chunk = 2048,
            };
            assert(tp_write_full(cf[1], &old, sizeof(old)));
            assert(!tp_hello_exchange(&local, &id, schedule, 0, err, sizeof(err)));
            char expected[64];
            snprintf(expected, sizeof(expected), "tp hello: protocol version %u != 68", versions[i]);
            assert(strstr(err, expected));
            close(cf[0]); close(cf[1]);
        }
    }
    puts("TP HELLO: HY4 v63-v67 and future versions are refused on both sides: ok");
}

static void check_big_gate_select(uint32_t world, ds4_tp_sched_kind kind) {
    assert(tp_select_world(world, kind, false));
    printf("TP prefill select gate at %u ranks (%s), %u rows of %u bytes: every rank holds rank 0's payload bit for "
           "bit: ok\n", world, world == 2u ? "the pair's exchange" : kind == DS4_TP_SCHED_MESH ? "mesh schedule" :
           "ring schedule", (unsigned)TP_SELECT_ROWS, (unsigned)TP_SELECT_ROW_BYTES);
}

static void check_select_schedules(void) {
    const uint64_t mask[DS4_TP_GATE_MASK_WORDS] = {UINT64_C(1) << DS4_TP_GATE_SELECT};
    for (int kind = DS4_TP_SCHED_HEADS; kind <= DS4_TP_SCHED_RING; kind++) {
        ds4_tp tp = {.mesh = true, .sched_kind = kind, .rdma_active = true, .n_slots = 3};
        char err[256] = "";
        assert(ds4_tp_set_gate_schedule(&tp, 0, 1, 1, mask, err, sizeof(err)) && tp.has_select);
    }
    puts("TP select gates settle on the heads, cube and ring schedules over RDMA links: ok");
}

typedef struct {
    int fd;
    const uint8_t *data;
    uint64_t declared_bytes;
    uint64_t send_bytes;
    bool send_ping;
    uint64_t ping_seq;
    bool close_after;
    int ok;
} state_stream_sender;

static void *state_stream_send_thread(void *arg) {
    state_stream_sender *s = arg;
    const uint64_t sid = 77;
    s->ok = tp_send_frame2(s->fd, DS4_TP_FRAME_STATE_PUSH, &sid, sizeof(sid),
                           &s->declared_bytes, sizeof(s->declared_bytes)) &&
            (s->send_bytes == 0 || tp_write_state_bytes(s->fd, s->data, s->send_bytes));
    if (s->ok && s->send_ping)
        s->ok = tp_send_frame(s->fd, DS4_TP_FRAME_PING, &s->ping_seq, sizeof(s->ping_seq));
    if (s->close_after) shutdown(s->fd, SHUT_WR);
    return NULL;
}

typedef struct {
    const uint8_t *expected;
    uint64_t stop_after;
    int return_rc;
    uint64_t read_total;
    bool matched;
} state_stream_loader;

static int state_stream_load_cb(void *vctx, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    state_stream_loader *l = vctx;
    l->read_total = 0;
    l->matched = true;
    uint8_t buf[32768];
    const uint64_t limit = l->stop_after < bytes ? l->stop_after : bytes;
    while (l->read_total < limit) {
        const size_t want = (size_t)((limit - l->read_total) < sizeof(buf) ? (limit - l->read_total) : sizeof(buf));
        const size_t got = fread(buf, 1, want, fp);
        if (got == 0) {
            tp_set_err(err, errlen, "short read");
            l->matched = false;
            return 1;
        }
        if (l->expected && memcmp(buf, l->expected + l->read_total, got) != 0) l->matched = false;
        l->read_total += got;
    }
    return l->return_rc;
}

static void check_state_push_stream(void) {
    const uint64_t big = 1536u * 1024u + 137u;
    uint8_t *payload = malloc((size_t)big);
    assert(payload);
    for (uint64_t i = 0; i < big; i++) payload[i] = (uint8_t)((i * 37u + 11u) & 0xffu);

    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp worker = {.control_fd = fd[1], .data_fd = -1, .rank = 1};
    char err[256] = "";

    for (int mode = 0; mode < 3; mode++) {
        const uint64_t decl = mode == 2 ? 0u : big;
        state_stream_sender sender = {
            .fd = fd[0], .data = payload, .declared_bytes = decl, .send_bytes = decl,
            .send_ping = true, .ping_seq = 0x5500u + (uint64_t)mode, .close_after = false,
        };
        pthread_t th;
        assert(pthread_create(&th, NULL, state_stream_send_thread, &sender) == 0);

        ds4_tp_command cmd;
        assert(tp_recv_command(&worker, &cmd, DS4_TP_NATIVE_BATCH_MAX_ITEMS, NULL, NULL, true, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_STATE_PUSH && cmd.session_id == 77);
        assert(cmd.blob == NULL && cmd.blob_bytes == decl);
        ds4_tp_command_free(&cmd);

        state_stream_loader loader = {
            .expected = payload,
            .stop_after = mode == 1 ? 64u : decl,
            .return_rc = mode == 0 ? 0 : 1,
        };
        int load_rc = -1;
        assert(tp_worker_recv_state_push_stream(worker.control_fd, decl, state_stream_load_cb,
                                                &loader, &load_rc, err, sizeof(err)) == 1);
        assert(load_rc == (mode == 0 ? 0 : 1));
        assert(loader.matched && loader.read_total == (mode == 1 ? 64u : decl));

        assert(tp_recv_command(&worker, &cmd, DS4_TP_NATIVE_BATCH_MAX_ITEMS, NULL, NULL, true, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_PING && cmd.seq == 0x5500u + (uint64_t)mode);
        ds4_tp_command_free(&cmd);

        assert(pthread_join(th, NULL) == 0);
        assert(sender.ok);
    }
    close(fd[0]);
    close(fd[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    worker.control_fd = fd[1];
    state_stream_sender trunc = {
        .fd = fd[0], .data = payload, .declared_bytes = big, .send_bytes = 100u * 1024u,
        .send_ping = false, .close_after = true,
    };
    pthread_t th;
    assert(pthread_create(&th, NULL, state_stream_send_thread, &trunc) == 0);
    ds4_tp_command cmd;
    assert(tp_recv_command(&worker, &cmd, DS4_TP_NATIVE_BATCH_MAX_ITEMS, NULL, NULL, true, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_STATE_PUSH && cmd.blob == NULL && cmd.blob_bytes == big);
    ds4_tp_command_free(&cmd);
    state_stream_loader loader = { .expected = payload, .stop_after = big, .return_rc = 0 };
    int load_rc = 0;
    assert(tp_worker_recv_state_push_stream(worker.control_fd, big, state_stream_load_cb,
                                            &loader, &load_rc, err, sizeof(err)) == 0);
    assert(load_rc != 0);
    assert(pthread_join(th, NULL) == 0);
    assert(trunc.ok);
    close(fd[0]);
    close(fd[1]);
    free(payload);
}

typedef struct {
    ds4_tp *tp;
    useconds_t delay_us;
} stop_trigger_arg;

static void *stop_trigger_thread(void *arg) {
    stop_trigger_arg *a = arg;
    if (a->delay_us) usleep(a->delay_us);
    ds4_tp_request_stop(a->tp);
    return NULL;
}

static int bind_loopback_listener(void) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    int yes = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    assert(bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) == 0);
    assert(listen(lfd, 4) == 0);
    return lfd;
}

static int bump_epoch_before_pass(void *ud) {
    ds4_tp *tp = ud;
    ds4_tp_set_split_epoch(tp, ds4_tp_split_epoch(tp) + 1u);
    return 1;
}

typedef struct {
    ds4_tp *worker;
    const ds4_tp_vocab_top *tops;
    uint32_t count;
    int ok;
} vocab_batch_peer;

static void *vocab_batch_send_run(void *ud) {
    vocab_batch_peer *p = ud;
    p->ok = ds4_tp_send_vocab_tops_batch(p->worker, p->tops, p->count);
    return NULL;
}

static void check_native_batch_cache_and_vocab_tops_batch(void) {
    assert(unsetenv("DS4_TP_NATIVE_BATCH_CACHE") == 0);
    int c1[2], c2[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c1) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c2) == 0);
    ds4_tp leader = {.control_fd = c1[0], .data_fd = -1, .rank = 0, .world = 3, .gate_timeout_ms = 3000};
    ds4_tp peer = {.control_fd = c2[0], .data_fd = -1, .rank = 2, .world = 3, .gate_timeout_ms = 3000};
    ds4_tp worker1 = {.control_fd = c1[1], .data_fd = -1, .rank = 1, .world = 3, .gate_timeout_ms = 3000};
    ds4_tp worker2 = {.control_fd = c2[1], .data_fd = -1, .rank = 2, .world = 3, .gate_timeout_ms = 3000};
    ds4_tp *peer_ptrs[1] = {&peer};
    leader.n_peers = 1;
    leader.peers = peer_ptrs;
    ds4_tp *workers[2] = {&worker1, &worker2};
    char err[256] = "";

    const uint32_t max_rows = DS4_TP_BATCH_MAX_ROWS;
    const uint32_t wide_rows = 2u * max_rows;
    ds4_tp_batch_item items[2 * DS4_TP_BATCH_MAX_ROWS + 1];
    for (unsigned i = 0; i < wide_rows + 1u; i++)
        items[i] = (ds4_tp_batch_item){.session_id = 500u + i, .token = 10 + (int)i};

    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, 4u, 4u, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH && cmd.n_items == 4u && cmd.first_count == 4u);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_send_eval_batch_rows(&leader, items, 4u));
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS && cmd.n_items == 4u);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_finish_native_batch(&leader));

    for (unsigned step = 0; step < 2; step++) {
        for (unsigned i = 0; i < 4; i++) items[i].token = 100 + (int)(step * 10u + i);
        assert(ds4_tp_check_native_batch(&leader, items, 4u, 4u, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u, err, sizeof(err)) == 0);
        for (unsigned r = 0; r < 2; r++) {
            char b;
            assert(recv(workers[r]->control_fd, &b, 1, MSG_DONTWAIT) == -1 &&
                   (errno == EAGAIN || errno == EWOULDBLOCK));
        }
        assert(ds4_tp_send_eval_batch_rows(&leader, items, 4u));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT && cmd.n_items == 4u &&
                   cmd.first_count == 4u && cmd.first_exec == DS4_TP_BATCH_EXEC_FLAG_ROWS &&
                   cmd.second_exec == 0u);
            assert(memcmp(cmd.native_rows, items, 4u * sizeof(*items)) == 0);
            ds4_tp_command_free(&cmd);
        }
        assert(ds4_tp_finish_native_batch(&leader));
    }

    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, max_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH && cmd.n_items == max_rows && cmd.first_count == max_rows);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_send_eval_batch_rows(&leader, items, max_rows));
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS && cmd.n_items == max_rows);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_finish_native_batch(&leader));

    for (unsigned i = 0; i < max_rows; i++) items[i].token = 250 + (int)i;
    assert(ds4_tp_check_native_batch(&leader, items, max_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        char b;
        assert(recv(workers[r]->control_fd, &b, 1, MSG_DONTWAIT) == -1 &&
               (errno == EAGAIN || errno == EWOULDBLOCK));
    }
    assert(ds4_tp_send_eval_batch_rows(&leader, items, max_rows));
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT && cmd.n_items == max_rows &&
               cmd.first_count == max_rows && cmd.first_exec == DS4_TP_BATCH_EXEC_FLAG_ROWS &&
               cmd.second_exec == 0u);
        assert(memcmp(cmd.native_rows, items, (size_t)max_rows * sizeof(*items)) == 0);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_finish_native_batch(&leader));

    const uint32_t second_exec = DS4_TP_BATCH_EXEC_BIG_ROWS | DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL;
    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH && cmd.n_items == wide_rows && cmd.first_count == max_rows);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS && cmd.n_items == max_rows);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));

    for (unsigned i = 0; i < wide_rows; i++) items[i].token = 400 + (int)i;
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        char b;
        assert(recv(workers[r]->control_fd, &b, 1, MSG_DONTWAIT) == -1 &&
               (errno == EAGAIN || errno == EWOULDBLOCK));
    }
    for (unsigned g = 0; g < 2u; g++) {
        const uint32_t at = g * max_rows;
        const uint32_t want_exec = g == 0u ? DS4_TP_BATCH_EXEC_FLAG_ROWS : second_exec;
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT && cmd.n_items == max_rows &&
                   cmd.first_count == max_rows && cmd.first_exec == want_exec && cmd.second_exec == 0u);
            assert(memcmp(cmd.native_rows, items + at, (size_t)max_rows * sizeof(*items)) == 0);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));

    const uint64_t tmp_id = items[0].session_id;
    items[0].session_id = items[1].session_id;
    items[1].session_id = tmp_id;
    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS);
            ds4_tp_command_free(&cmd);
        }
    }
    ds4_tp_set_before_pass(&leader, bump_epoch_before_pass, &leader);
    assert(ds4_tp_finish_native_batch(&leader));
    ds4_tp_set_before_pass(&leader, NULL, NULL);

    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));

    assert(ds4_tp_send_eval(&leader, 500u, 1u, 9, 0));
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));

    const uint8_t push_ckpt[4] = { 1u, 2u, 3u, 4u };
    assert(leader.native_cache.valid);
    assert(ds4_tp_send_state_push(&leader, 500u, push_ckpt, sizeof(push_ckpt)));
    assert(!leader.native_cache.valid);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_STATE_PUSH && cmd.session_id == 500u &&
               cmd.blob_bytes == sizeof(push_ckpt) &&
               memcmp(cmd.blob, push_ckpt, sizeof(push_ckpt)) == 0);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));

    assert(setenv("DS4_TP_NATIVE_BATCH_CACHE", "0", 1) == 0);
    for (unsigned r = 0; r < 2; r++) assert(ds4_tp_send_command_ack(workers[r], 0, 0));
    assert(ds4_tp_check_native_batch(&leader, items, wide_rows, max_rows, DS4_TP_BATCH_EXEC_FLAG_ROWS, second_exec, err, sizeof(err)) == 0);
    for (unsigned r = 0; r < 2; r++) {
        ds4_tp_command cmd;
        assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_CHECK_NATIVE_BATCH);
        ds4_tp_command_free(&cmd);
    }
    for (unsigned at = 0; at < wide_rows; at += max_rows) {
        assert(ds4_tp_send_eval_batch_rows(&leader, items + at, max_rows));
        for (unsigned r = 0; r < 2; r++) {
            ds4_tp_command cmd;
            assert(ds4_tp_recv_command(workers[r], &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL_BATCH_ROWS);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(ds4_tp_finish_native_batch(&leader));
    assert(unsetenv("DS4_TP_NATIVE_BATCH_CACHE") == 0);

    close(c1[0]); close(c1[1]); close(c2[0]); close(c2[1]);

    const ds4_tp_native_batch_check_header bad_direct[] = {
        { { 4u, 2u }, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u },
        { { 4u, 4u }, DS4_TP_BATCH_EXEC_FLAG_ROWS, DS4_TP_BATCH_EXEC_FLAG_ROWS },
        { { max_rows + 1u, max_rows + 1u }, DS4_TP_BATCH_EXEC_FLAG_ROWS, 0u },
    };
    for (unsigned b = 0; b < sizeof(bad_direct) / sizeof(*bad_direct); b++) {
        int bf[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bf) == 0);
        ds4_tp bw = {.control_fd = bf[1], .rank = 1, .world = 2};
        assert(tp_send_frame2(bf[0], DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT,
                              &bad_direct[b], sizeof(bad_direct[b]),
                              items, bad_direct[b].shape.count * (uint32_t)sizeof(*items)));
        ds4_tp_command cmd;
        assert(!ds4_tp_recv_command(&bw, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
        close(bf[0]); close(bf[1]);
    }

    const uint32_t counts[3] = { 1u, 4u, 16u };
    for (unsigned ci = 0; ci < 3; ci++) {
        const uint32_t n = counts[ci];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c1) == 0);
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c2) == 0);
        ds4_tp vl = {.control_fd = c1[0], .rank = 0, .world = 3};
        ds4_tp vp = {.control_fd = c2[0], .rank = 2, .world = 3};
        ds4_tp vw1 = {.control_fd = c1[1], .rank = 1, .world = 3};
        ds4_tp vw2 = {.control_fd = c2[1], .rank = 2, .world = 3};
        ds4_tp *vpeers[1] = {&vp};
        vl.n_peers = 1;
        vl.peers = vpeers;
        ds4_tp_vocab_top s1[16], s2[16], got[32];
        memset(s1, 0, sizeof(s1));
        memset(s2, 0, sizeof(s2));
        memset(got, 0, sizeof(got));
        for (uint32_t i = 0; i < n; i++) {
            s1[i].count = (i % 5u) + 1u;
            s1[i].argmax_id = (int32_t)(1000u + i);
            s1[i].argmax_logit = 3.5f + (float)i;
            for (uint32_t j = 0; j < s1[i].count; j++) {
                s1[i].cand[j] = (ds4_tp_vocab_cand){ .id = (int32_t)(i * 10u + j), .logit = (float)(j + 1u) };
            }
            s2[i].count = ((i + 2u) % 5u) + 1u;
            s2[i].argmax_id = (int32_t)(2000u + i);
            s2[i].argmax_logit = -1.25f - (float)i;
            for (uint32_t j = 0; j < s2[i].count; j++) {
                s2[i].cand[j] = (ds4_tp_vocab_cand){ .id = (int32_t)(500u + i * 10u + j), .logit = -(float)(j + 1u) };
            }
        }
        vocab_batch_peer p1 = { &vw1, s1, n, 0 }, p2 = { &vw2, s2, n, 0 };
        pthread_t vt1, vt2;
        assert(pthread_create(&vt1, NULL, vocab_batch_send_run, &p1) == 0);
        assert(pthread_create(&vt2, NULL, vocab_batch_send_run, &p2) == 0);
        assert(ds4_tp_leader_recv_vocab_tops_batch(&vl, got, n));
        assert(pthread_join(vt1, NULL) == 0 && pthread_join(vt2, NULL) == 0);
        assert(p1.ok && p2.ok);
        assert(memcmp(got, s1, (size_t)n * sizeof(*got)) == 0);
        assert(memcmp(got + n, s2, (size_t)n * sizeof(*got)) == 0);
        assert(!ds4_tp_send_vocab_tops_batch(&vw1, s1, 0u));
        assert(!ds4_tp_send_vocab_tops_batch(&vw1, s1, DS4_TP_NATIVE_BATCH_MAX_ITEMS + 1u));
        s1[0].count = DS4_TP_VOCAB_TOP_K + 1u;
        assert(!ds4_tp_send_vocab_tops_batch(&vw1, s1, n));
        close(c1[0]); close(c1[1]); close(c2[0]); close(c2[1]);
    }

    for (unsigned mode = 0; mode < 3; mode++) {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, c1) == 0);
        ds4_tp vl = {.control_fd = c1[0], .rank = 0, .world = 2};
        ds4_tp_vocab_top bad[2];
        memset(bad, 0, sizeof(bad));
        bad[0].count = mode == 2 ? DS4_TP_VOCAB_TOP_K + 1u : 1u;
        bad[1].count = 1u;
        const uint32_t hdr_count = mode == 1 ? 1u : 2u;
        const uint32_t ftype = mode == 0 ? DS4_TP_FRAME_VOCAB_TOP : DS4_TP_FRAME_VOCAB_TOPS_BATCH;
        assert(tp_send_frame2(c1[1], ftype, &hdr_count, sizeof(hdr_count), bad, sizeof(bad)));
        ds4_tp_vocab_top got[2];
        assert(!ds4_tp_leader_recv_vocab_tops_batch(&vl, got, 2u));
        assert(ds4_tp_failed(&vl));
        close(c1[0]); close(c1[1]);
    }
    free(leader.native_batch.wide_items);
    free(leader.native_cache.wide_ids);
    puts("TP native batch admission cache + DIRECT execute + batched VOCAB_TOPS_BATCH: ok");
}

static void check_stop_aborts_rehome(void) {
    int ctrl[2], data[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, ctrl) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, data) == 0);
    close(ctrl[1]);
    close(data[1]);
    int lfd = bind_loopback_listener();
    ds4_tp leader = {
        .rank = 0,
        .world = 2,
        .self_rank = 0,
        .peer_rank = 1,
        .control_fd = ctrl[0],
        .data_fd = data[0],
        .reconnect_lfd = lfd,
    };
    for (int i = 0; i < 8; i++) {
        leader.pending_reconnect_ctrl[i] = -1;
        leader.pending_reconnect_data[i] = -1;
    }
    stop_trigger_arg arg = { .tp = &leader, .delay_us = 100000 };
    pthread_t th;
    assert(pthread_create(&th, NULL, stop_trigger_thread, &arg) == 0);
    const double t0 = tp_now_sec();
    assert(!ds4_tp_leader_health_check(&leader));
    const double dt = tp_now_sec() - t0;
    assert(pthread_join(th, NULL) == 0);
    assert(dt < 2.0);
    close(ctrl[0]);
    close(data[0]);
    close(lfd);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, ctrl) == 0);
    ds4_tp wedged = {
        .rank = 0,
        .world = 2,
        .self_rank = 0,
        .peer_rank = 1,
        .control_fd = ctrl[0],
        .data_fd = -1,
        .reconnect_lfd = -1,
    };
    ds4_tp_request_stop(&wedged);
    const double t1 = tp_now_sec();
    int status = 0;
    char err[128] = "";
    assert(!ds4_tp_wait_command_status(&wedged, 1, &status, "session destroy", err, sizeof(err)));
    assert(tp_now_sec() - t1 < 2.0);
    close(ctrl[0]);
    close(ctrl[1]);
    puts("TP stop aborts rehome and bounds shutdown ack wait: ok");
}

int main(void) {
    check_backend_options();
    check_big_gate_select(2, DS4_TP_SCHED_MESH);
    check_big_gate_select(3, DS4_TP_SCHED_MESH);
    check_big_gate_select(3, DS4_TP_SCHED_RING);
    check_select_schedules();
    check_bulk_exchange();
    check_sync_cancellation();
    check_logits_halves();
    check_split_flags_wide();
    check_legacy_hello();
    check_star_command_plane();
    check_hello_world_adoption();
    check_dense_range();
    check_tp_schedules();
    check_is_rdma_aggregate();
    check_star_logits_remainder(3, 13);
    check_star_logits_remainder(4, 14);
    check_failed_world();
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp leader = { .control_fd = fd[0] };
    ds4_tp worker = { .control_fd = fd[1] };
    char err[256] = "";
    ds4_tp_command cmd;
    for (int i = 0; i < 4; i++) {
        assert(ds4_tp_send_eval(&leader, 42, 2*i, 100+i, i & 1));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL && cmd.value == 100+i);
        assert(cmd.whole == (i & 1) && cmd.limit == 0 && cmd.session_id == 42 && cmd.seq == (uint64_t)2*i);
        ds4_tp_command_free(&cmd);
        const int limit = 1 + i%2;
        const uint32_t flags = i == 1 ? DS4_TP_SPEC_FLAGS : i == 2 ? DS4_TP_SPEC_START_SNAPSHOT : 0u;
        assert(ds4_tp_send_glm_mtp(&leader, 42, 2*i+1, 200+i, limit, flags));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_GLM_MTP && cmd.value == 200+i && cmd.spec_flags == flags);
        assert(cmd.limit == limit && cmd.session_id == 42 && cmd.seq == (uint64_t)2*i+1);
        ds4_tp_command_free(&cmd);
    }
    assert(ds4_tp_send_glm_mtp(&leader, 42, 9, 1, DS4_TP_GLM_SPEC_LIMIT_MAX, DS4_TP_SPEC_LEADER_JUDGES));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_GLM_MTP && cmd.limit == DS4_TP_GLM_SPEC_LIMIT_MAX &&
           cmd.spec_flags == DS4_TP_SPEC_LEADER_JUDGES);
    ds4_tp_command_free(&cmd);
    assert(!ds4_tp_send_glm_mtp(&leader, 42, 9, 1, 0, 0u));
    assert(!ds4_tp_send_glm_mtp(&leader, 42, 9, 1, DS4_TP_GLM_SPEC_LIMIT_MAX + 1, 0u));
    assert(!ds4_tp_send_glm_mtp(&leader, 42, 9, 1, 2, 1u << 20));
    int32_t kept = 0, replacement = 0;
    assert(ds4_tp_send_spec_verdict(&leader, 1, 4321));
    assert(ds4_tp_recv_spec_verdict(&worker, &kept, &replacement) && kept == 1 && replacement == 4321);
    assert(ds4_tp_send_spec_verdict(&leader, DS4_TP_GLM_SPEC_LIMIT_MAX, -1));
    assert(ds4_tp_recv_spec_verdict(&worker, &kept, &replacement) &&
           kept == DS4_TP_GLM_SPEC_LIMIT_MAX && replacement == -1);
    const int32_t bad_verdicts[][2] = {{0, -1}, {DS4_TP_GLM_SPEC_LIMIT_MAX + 1, -1}, {1, -2}};
    for (size_t b = 0; b < sizeof(bad_verdicts) / sizeof(bad_verdicts[0]); b++) {
        assert(tp_send_frame(fd[0], DS4_TP_FRAME_SPEC_VERDICT, bad_verdicts[b], sizeof(bad_verdicts[b])));
        assert(!ds4_tp_recv_spec_verdict(&worker, &kept, &replacement));
    }
    const uint32_t bad_limits[] = {0, DS4_TP_GLM_SPEC_LIMIT_MAX + 1, DS4_TP_SPEC_LEADER_JUDGES, 2u | (1u << 20)};
    for (size_t b = 0; b < sizeof(bad_limits) / sizeof(bad_limits[0]); b++) {
        ds4_tp_eval_command msg = {42, 9, 1, bad_limits[b]};
        assert(tp_send_frame(fd[0], DS4_TP_FRAME_GLM_MTP, &msg, sizeof(msg)));
        assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
    }
    ds4_tp_eval_command bad_eval = {42, 9, 1, 2};
    assert(tp_send_frame(fd[0], DS4_TP_FRAME_EVAL, &bad_eval, sizeof(bad_eval)));
    assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    assert(ds4_tp_send_rewind(&leader, 42, 123));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_REWIND && cmd.value == 123);
    ds4_tp_command_free(&cmd);
    assert(ds4_tp_send_invalidate(&leader, 42));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_INVALIDATE && cmd.session_id == 42);
    ds4_tp_command_free(&cmd);
    const int tokens[] = {7, 19, 5};
    assert(ds4_tp_send_sync(&leader, 42, tokens, 3));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_SYNC && cmd.n_tokens == 3);
    assert(memcmp(cmd.tokens, tokens, sizeof(tokens)) == 0);
    ds4_tp_command_free(&cmd);
    check_multimodal_wire(&leader, &worker);
    assert(ds4_tp_send_command_ack(&worker, 42, 0));
    assert(ds4_tp_wait_command_ack(&leader, 42, "rebuild", err, sizeof(err)));
    assert(ds4_tp_send_command_ack(&worker, 42, 1));
    assert(!ds4_tp_wait_command_ack(&leader, 42, "GLM MTP", err, sizeof(err)));
    close(fd[0]);
    close(fd[1]);
    check_state_push_stream();
    check_native_batch_cache_and_vocab_tops_batch();
    check_stop_aborts_rehome();
    puts("TP command tests: ok");
    return 0;
}
