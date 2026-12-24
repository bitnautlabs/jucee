#include "../ds4_tp.c"
#include "core/ds4_core_rows_follow.h"
#include <assert.h>

typedef struct {
    ds4_tp tp;
    unsigned rank;
    bool nonblocking;
    int result;
} tcp_peer;

static void pattern(void *buffer, size_t bytes, unsigned rank) {
    unsigned char *p = buffer;
    for (size_t i = 0; i < bytes; i++) p[i] = (unsigned char)(i * 37 + rank);
}

static void check_pattern(const void *buffer, size_t bytes, unsigned rank) {
    const unsigned char *p = buffer;
    for (size_t i = 0; i < bytes; i++) assert(p[i] == (unsigned char)(i * 37 + rank));
}

static void *exchange(void *arg) {
    tcp_peer *p = arg;
    ds4_tp *tp = &p->tp;
    if (p->rank) usleep(20000);
    for (unsigned step = 0; step < 160; step++) {
        const unsigned layer = (step % 80) / 2, gate = step % 2;
        pattern(tp->slab + ds4_tp_slab_out_offset(tp, layer, gate), tp->vec_bytes, p->rank);
        if (!ds4_tp_gate_exchange(tp, layer, gate, step + 1)) return NULL;
        check_pattern(tp->slab + ds4_tp_slab_in_offset(tp, layer, gate), tp->vec_bytes, 1 - p->rank);
    }
    for (unsigned rows = 1; rows <= DS4_TP_BATCH_MAX_ROWS; rows++) {
        const size_t bytes = tp->vec_bytes * rows;
        pattern(tp->slab + ds4_tp_slab_batch_out_offset(tp, 0), bytes, p->rank);
        if (!ds4_tp_batch_gate_exchange(tp, 0, rows, rows)) return NULL;
        check_pattern(tp->slab + ds4_tp_slab_batch_in_offset(tp, 0), bytes, 1 - p->rank);
    }
    const size_t capacity = 16 * 1024 * 1024 + 13;
    void *out = malloc(capacity), *in = malloc(capacity);
    assert(out && in);
    const size_t lengths[] = {1, 7, 16385, 2 * 1024 * 1024, capacity};
    p->result = 1;
    for (unsigned i = 0; i < sizeof(lengths) / sizeof(*lengths); i++) {
        pattern(out, lengths[i], p->rank);
        const int ok = p->nonblocking ?
            tp_tcp_exchange(tp, NULL, NULL, out, in, lengths[i]) :
            ds4_tp_big_gate_exchange(tp, 0, i, out, in, lengths[i]);
        if (!ok) {
            p->result = 0;
            break;
        }
        check_pattern(in, lengths[i], 1 - p->rank);
    }
    free(in); free(out);
    return NULL;
}

static void pair(int fd[2], bool tcp) {
    if (tcp) {
        int listener = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr = {.sin_family = AF_INET,
            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
        socklen_t len = sizeof(addr);
        assert(listener >= 0 && bind(listener, (struct sockaddr *)&addr, len) == 0);
#ifdef __linux__
        const int mss = 512;
        assert(setsockopt(listener, IPPROTO_TCP, TCP_MAXSEG, &mss, sizeof(mss)) == 0);
#endif
        assert(getsockname(listener, (struct sockaddr *)&addr, &len) == 0);
        assert(listen(listener, 1) == 0);
        fd[0] = socket(AF_INET, SOCK_STREAM, 0);
        assert(fd[0] >= 0);
#ifdef __linux__
        assert(setsockopt(fd[0], IPPROTO_TCP, TCP_MAXSEG, &mss, sizeof(mss)) == 0);
#endif
        assert(connect(fd[0], (struct sockaddr *)&addr, len) == 0);
        fd[1] = accept(listener, NULL, NULL);
        assert(fd[1] >= 0);
        close(listener);
    } else {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    }
    for (unsigned i = 0; i < 2; i++) {
        int small = 1024;
        assert(setsockopt(fd[i], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)) == 0);
        assert(setsockopt(fd[i], SOL_SOCKET, SO_RCVBUF, &small, sizeof(small)) == 0);
#ifdef SO_NOSIGPIPE
        int one = 1;
        assert(setsockopt(fd[i], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) == 0);
#endif
        assert(tp_socket_set_gate_timeout(fd[i], 1000));
        if (tcp) {
            int one = 1;
            assert(setsockopt(fd[i], IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0);
        }
    }
}

static void check_stall_and_close(bool tcp) {
    int fd[2];
    pair(fd, tcp);
    ds4_tp tp = {.data_fd = fd[0], .gate_timeout_ms = 50};
    const int flags = fcntl(fd[0], F_GETFL);
    assert(flags >= 0 && !(flags & O_NONBLOCK));
    char out[32768] = {0}, in[32768];
    double start = tp_now_sec();
    assert(!tp_tcp_exchange(&tp, NULL, NULL, out, in, sizeof(out)));
    assert(errno == ETIMEDOUT && tp_now_sec() - start < 1.0);
    assert(fcntl(fd[0], F_GETFL) == flags);
    close(fd[0]); close(fd[1]);
    pair(fd, tcp);
    tp.data_fd = fd[0];
    assert(shutdown(fd[1], SHUT_WR) == 0);
    assert(!tp_tcp_exchange(&tp, NULL, NULL, out, in, sizeof(out)));
    assert(errno == ECONNRESET);
    assert(fcntl(fd[0], F_GETFL) == flags);
    close(fd[1]);
    assert(!tp_tcp_exchange(&tp, NULL, NULL, out, in, sizeof(out)));
    close(fd[0]);
    puts("TCP stalled, half-closed and disconnected peers: PASS");
}

static void check_exchange(bool tcp, bool nonblocking) {
    int fd[2];
    pair(fd, tcp);
    int flags[2];
    tcp_peer peer[2] = {0};
    pthread_t threads[2];
    for (unsigned i = 0; i < 2; i++) {
        flags[i] = fcntl(fd[i], F_GETFL);
        assert(flags[i] >= 0);
        if (nonblocking) {
            flags[i] |= O_NONBLOCK;
            assert(fcntl(fd[i], F_SETFL, flags[i]) == 0);
        }
        peer[i].rank = i;
        peer[i].nonblocking = nonblocking;
        peer[i].tp = (ds4_tp){.data_fd = fd[i], .n_layer = 40, .n_slots = 80,
            .n_embd = 5120, .vec_bytes = 5120 * 4, .gate_timeout_ms = 1000};
        tp_slab_layout(&peer[i].tp);
        peer[i].tp.slab = calloc(1, peer[i].tp.slab_bytes);
        assert(peer[i].tp.slab);
        assert(pthread_create(&threads[i], NULL, exchange, &peer[i]) == 0);
    }
    for (unsigned i = 0; i < 2; i++) {
        assert(pthread_join(threads[i], NULL) == 0 && peer[i].result);
        assert(fcntl(fd[i], F_GETFL) == flags[i]);
        free(peer[i].tp.slab);
        close(fd[i]);
    }
    printf("%s tiny-buffer decode, 1..8-row gates and bulk payloads, nonblocking=%d: PASS\n",
           tcp ? "TCP" : "Unix", nonblocking);
}

static ds4_rows_carry carry_of(uint32_t rank, uint32_t world, uint32_t epoch) {
    ds4_rows_carry c;
    memset(&c, 0, sizeof(c));
    c.figures = (ds4_tp_rows_figures){
        .chunk = 3, .layers = 20, .own_rows = 1000u + rank, .total_rows = 8192,
        .own_row_layers = 20u * (1000u + rank), .total_row_layers = 20u * 8192u, .experts = 100u + rank,
        .handoff_us = 30000u + rank, .stages_us = 60000u + rank, .experts_us = 61000u + rank,
        .handoff_wait_us = 4000u + rank, .mix_wait_us = 26000u + rank, .partial_wait_us = 45000u + rank,
    };
    c.plan.epoch = epoch;
    for (uint32_t r = 0; r < world; r++) {
        c.plan.weight[r] = (uint8_t)(DS4_ROWS_PLAN_WEIGHTS / world + (r ? 0u : DS4_ROWS_PLAN_WEIGHTS % world));
        c.plan.experts[r] = (uint16_t)(384u / world);
    }
    return c;
}

typedef struct {
    ds4_tp tp;
    uint32_t value;
    int crossed;
    bool carried;
    ds4_rows_carry by_rank[2];
} frame_peer;

static void *agree(void *arg) {
    frame_peer *p = arg;
    const ds4_rows_carry mine = carry_of(0, 2, 5);
    p->crossed = p->carried
        ? ds4_tp_agree_min_u32_carry(&p->tp, &p->value, &mine, p->by_rank, sizeof(mine))
        : ds4_tp_agree_min_u32(&p->tp, &p->value);
    return NULL;
}

static void check_agree_frame(bool carried) {
    int fd[2];
    pair(fd, false);
    static frame_peer p;
    memset(&p, 0, sizeof(p));
    p.tp.world = 2;
    p.tp.data_fd = fd[0];
    p.tp.gate_timeout_ms = 1000;
    p.value = 4096;
    p.carried = carried;
    pthread_t thread;
    assert(pthread_create(&thread, NULL, agree, &p) == 0);
    const ds4_rows_carry sent = carry_of(0, 2, 5), answer = carry_of(1, 2, 5);
    const size_t len = 1u + sizeof(uint32_t) + (carried ? sizeof(sent) : 0u);
    uint8_t frame[1u + sizeof(uint32_t) + sizeof(ds4_rows_carry)], more;
    uint32_t value = 0;
    assert(tp_read_full(fd[1], frame, len));
    memcpy(&value, frame + 1, sizeof(value));
    assert(frame[0] == 0xC1u && value == 4096u);
    assert(!carried || !memcmp(frame + 1u + sizeof(value), &sent, sizeof(sent)));
    assert(recv(fd[1], &more, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
    value = 2048;
    memcpy(frame + 1, &value, sizeof(value));
    memcpy(frame + 1u + sizeof(value), &answer, sizeof(answer));
    assert(tp_write_full(fd[1], frame, len));
    assert(pthread_join(thread, NULL) == 0);
    assert(p.crossed && p.value == 2048u);
    assert(!carried || (!memcmp(&p.by_rank[0], &sent, sizeof(sent)) &&
                        !memcmp(&p.by_rank[1], &answer, sizeof(answer))));
    close(fd[0]); close(fd[1]);
    printf("prefill chunk barrier 0xC1 %s: a frame of %zu bytes, the smaller value kept: PASS\n",
           carried ? "with a rank's figures and plan" : "as before", len);
}

enum { CARRY_RANKS = DS4_TP_SHARE_SLOTS };

typedef struct {
    ds4_tp tp;
    uint32_t world, value, epoch;
    ds4_rows_carry by_rank[CARRY_RANKS];
    int crossed, agreed;
    char said[640];
} carry_peer;

static void *carry(void *arg) {
    carry_peer *p = arg;
    const ds4_rows_carry mine = carry_of((uint32_t)p->tp.rank, p->world, p->epoch);
    p->crossed = ds4_tp_agree_min_u32_carry(&p->tp, &p->value, &mine, p->by_rank, sizeof(mine));
    p->agreed = p->crossed &&
        ds4_rows_carry_agrees(p->by_rank, p->world, (uint32_t)p->tp.rank, p->said, sizeof(p->said));
    return NULL;
}

static void check_agree_carry(uint32_t world, bool tcp, int other_plan_rank) {
    assert(world >= 2u && world <= CARRY_RANKS);
    static carry_peer peer[CARRY_RANKS];
    int fd[CARRY_RANKS][CARRY_RANKS];
    pthread_t threads[CARRY_RANKS];
    memset(peer, 0, sizeof(peer));
    for (uint32_t a = 0; a < world; a++) {
        for (uint32_t b = a + 1u; b < world; b++) {
            int link[2];
            pair(link, tcp);
            fd[a][b] = link[0];
            fd[b][a] = link[1];
        }
    }
    for (uint32_t r = 0; r < world; r++) {
        peer[r].tp.rank = (int)r;
        peer[r].tp.world = world;
        peer[r].tp.mesh = world > 2u;
        peer[r].tp.gate_timeout_ms = 1000;
        peer[r].tp.data_fd = world == 2u ? fd[r][1u - r] : -1;
        for (uint32_t q = 0; q < 8u; q++)
            peer[r].tp.mesh_fd[q] = world > 2u && q < world && q != r ? fd[r][q] : -1;
        peer[r].world = world;
        peer[r].value = 8192u - 64u * r;
        peer[r].epoch = (int)r == other_plan_rank ? 6u : 5u;
        assert(pthread_create(&threads[r], NULL, carry, &peer[r]) == 0);
    }
    for (uint32_t r = 0; r < world; r++) assert(pthread_join(threads[r], NULL) == 0);
    for (uint32_t r = 0; r < world; r++) {
        assert(peer[r].crossed && peer[r].value == 8192u - 64u * (world - 1u));
        for (uint32_t q = 0; q < world; q++) {
            const ds4_rows_carry sent = carry_of(q, world, (int)q == other_plan_rank ? 6u : 5u);
            assert(!memcmp(&peer[r].by_rank[q], &sent, sizeof(sent)));
        }
        assert(peer[r].agreed == (other_plan_rank < 0));
        assert(other_plan_rank < 0 || (strstr(peer[r].said, "the ranks hold different prefill plans") &&
                                       strstr(peer[r].said, "epoch 5") && strstr(peer[r].said, "epoch 6")));
    }
    for (uint32_t a = 0; a < world; a++)
        for (uint32_t b = 0; b < world; b++) if (a != b) close(fd[a][b]);
    printf("%s prefill chunk barrier at %u ranks, every rank's figures and plan on every rank, %s: PASS\n",
           tcp ? "TCP" : "Unix", world,
           other_plan_rank < 0 ? "one plan agreed" : "a rank holding another plan refused by every rank");
}

enum { SPLIT_RANKS = 3, SPLIT_EXPERTS = 384, SPLIT_HEADS = 64, SPLIT_HEAD_BLOCK = 8 };

static ds4_decode_limits split_limits_of(uint32_t world) {
    ds4_decode_limits limits = {
        .world = world, .n_expert = SPLIT_EXPERTS, .n_head = SPLIT_HEADS, .head_block = SPLIT_HEAD_BLOCK,
    };
    const uint32_t each = SPLIT_EXPERTS / world;
    for (uint32_t r = 0; r < world; r++) {
        const uint32_t first = r ? r * each - 8u : 0u;
        const uint32_t end = r + 1u < world ? (r + 1u) * each + 8u : SPLIT_EXPERTS;
        limits.window_first[r] = first;
        limits.window_count[r] = end - first;
    }
    return limits;
}

static ds4_decode_move split_move_of(uint32_t world, uint32_t epoch) {
    ds4_decode_move move;
    memset(&move, 0, sizeof(move));
    move.tables.epoch = epoch;
    move.passes = 64;
    move.head_block_us = 4500;
    for (uint32_t r = 0; r < world; r++) {
        move.tables.experts[r] = (uint16_t)(SPLIT_EXPERTS / world + (r ? 0u : SPLIT_EXPERTS % world));
        move.tables.heads[r] = (uint8_t)(r ? 16u : SPLIT_HEADS - 16u * (world - 1u));
        move.attention_us[r] = 9000u + r;
        move.ffn_us[r] = 18000u + r;
    }
    return move;
}

static ds4_tp_decode_figure split_figure_of(uint32_t rank, uint64_t passes) {
    return (ds4_tp_decode_figure){
        .passes = passes, .rank = rank, .epoch = 3, .window = DS4_TP_DECODE_WINDOW_PASSES, .compute_us = 27000u + rank,
        .attention_us = 9000u + rank, .ffn_us = 18000u + rank, .rows = 37,
    };
}

static void check_split_frames(void) {
    int fd[2];
    pair(fd, false);
    static ds4_tp leader, worker;
    memset(&leader, 0, sizeof(leader));
    memset(&worker, 0, sizeof(worker));
    leader.world = worker.world = 2;
    leader.control_fd = fd[0];
    worker.rank = 1;
    worker.control_fd = fd[1];
    ds4_tp_frame_header h;
    ds4_tp_decode_figure by_rank[DS4_TP_SHARE_SLOTS];
    char err[128] = "";
    int status = 1;
    assert(sizeof(ds4_tp_decode_figure) == 40u && sizeof(ds4_decode_tables) == 28u && sizeof(ds4_decode_move) == 104u);

    ds4_tp_decode_figure figure = split_figure_of(1, 128);
    assert(ds4_tp_send_decode_figure(&worker, &figure) && ds4_tp_send_command_ack(&worker, 77, 0));
    assert(recv(fd[0], &h, sizeof(h), MSG_PEEK) == (ssize_t)sizeof(h) && h.magic == DS4_TP_MAGIC &&
           h.type == DS4_TP_FRAME_DECODE_FIGURE && h.bytes == sizeof(figure));
    assert(ds4_tp_wait_command_status(&leader, 77, &status, "a test", err, sizeof(err)) && status == 0);
    memset(by_rank, 0, sizeof(by_rank));
    assert(ds4_tp_leader_decode_figures(&leader, by_rank) && !memcmp(&by_rank[1], &figure, sizeof(figure)));

    assert(ds4_tp_send_command_ack(&worker, 78, 0));
    assert(ds4_tp_leader_decode_figures(&leader, by_rank) && by_rank[1].passes == 128u);
    assert(ds4_tp_wait_command_status(&leader, 78, &status, "a test", err, sizeof(err)) && status == 0);

    figure = split_figure_of(1, 160);
    assert(ds4_tp_send_decode_figure(&worker, &figure) && ds4_tp_send_decode_figure(&worker, &figure));
    assert(ds4_tp_leader_decode_figures(&leader, by_rank) && !memcmp(&by_rank[1], &figure, sizeof(figure)));
    assert(recv(fd[0], &h, sizeof(h), MSG_PEEK | MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));

    const ds4_decode_move move = split_move_of(2, 4);
    ds4_decode_move wire;
    assert(ds4_tp_send_split_echo(&worker, 4, 0) && ds4_tp_split_epoch(&worker) == 4u);
    assert(ds4_tp_leader_send_split(&leader, &move) && ds4_tp_split_epoch(&leader) == 4u);
    assert(tp_read_full(fd[1], &h, sizeof(h)) && h.magic == DS4_TP_MAGIC && h.type == DS4_TP_FRAME_SPLIT &&
           h.bytes == sizeof(wire) && tp_read_full(fd[1], &wire, sizeof(wire)) && !memcmp(&wire, &move, sizeof(move)));

    uint32_t echo[2] = { 0, 0 };
    assert(ds4_tp_send_split_echo(&worker, 5, 1) && ds4_tp_split_epoch(&worker) == 4u);
    assert(tp_read_full(fd[0], &h, sizeof(h)) && h.type == DS4_TP_FRAME_SPLIT_ECHO && h.bytes == sizeof(echo) &&
           tp_read_full(fd[0], echo, sizeof(echo)) && echo[0] == 5u && echo[1] == 1u);
    close(fd[0]); close(fd[1]);
    printf("decode follow frames: a 40-byte figure stashed ahead of an ack and taken without blocking, a 104-byte "
           "split and its 8-byte echo: PASS\n");
}

typedef struct {
    ds4_tp tp;
    uint32_t world, echo_skew;
    int answered, fits;
    ds4_decode_move got;
    char why[240];
} split_worker;

static void *split_work(void *arg) {
    split_worker *w = arg;
    ds4_tp_decode_figure figure = split_figure_of((uint32_t)w->tp.rank, 64);
    ds4_tp_command command;
    char err[128] = "";
    if (!ds4_tp_send_decode_figure(&w->tp, &figure) || !ds4_tp_recv_command(&w->tp, &command, err, sizeof(err)))
        return NULL;
    if (command.type == DS4_TP_FRAME_SPLIT && command.blob_bytes == sizeof(w->got)) {
        const ds4_decode_limits limits = split_limits_of(w->world);
        memcpy(&w->got, command.blob, sizeof(w->got));
        w->fits = ds4_decode_tables_fit(&w->got.tables, &limits, w->why, sizeof(w->why));
        figure.passes = 96;
        w->answered = ds4_tp_send_decode_figure(&w->tp, &figure) &&
            ds4_tp_send_split_echo(&w->tp, w->fits ? w->got.tables.epoch + w->echo_skew : figure.epoch, !w->fits);
    }
    ds4_tp_command_free(&command);
    return NULL;
}

static void check_split(uint32_t world, bool tcp, int other_epoch_rank, bool heads_off_the_blocks) {
    assert(world >= 2u && world <= SPLIT_RANKS);
    static ds4_tp leader, link[SPLIT_RANKS];
    static split_worker worker[SPLIT_RANKS];
    static ds4_tp *peers[SPLIT_RANKS];
    pthread_t threads[SPLIT_RANKS];
    int fd[SPLIT_RANKS][2];
    memset(&leader, 0, sizeof(leader));
    memset(link, 0, sizeof(link));
    memset(worker, 0, sizeof(worker));
    memset(peers, 0, sizeof(peers));
    leader.world = world;
    leader.n_peers = world - 2u;
    leader.peers = peers;
    for (uint32_t r = 1; r < world; r++) {
        pair(fd[r], tcp);
        ds4_tp *end = r == 1u ? &leader : &link[r];
        end->control_fd = fd[r][0];
        if (r > 1u) {
            end->rank = (int)r;
            peers[r - 2u] = end;
        }
        worker[r].tp.rank = (int)r;
        worker[r].tp.world = world;
        worker[r].tp.control_fd = fd[r][1];
        worker[r].world = world;
        worker[r].echo_skew = (int)r == other_epoch_rank ? 1u : 0u;
        assert(pthread_create(&threads[r], NULL, split_work, &worker[r]) == 0);
    }
    ds4_tp_decode_figure figures[DS4_TP_SHARE_SLOTS];
    for (unsigned tries = 0; tries < 5000u; tries++) {
        bool every = true;
        memset(figures, 0, sizeof(figures));
        assert(ds4_tp_leader_decode_figures(&leader, figures));
        for (uint32_t r = 1; r < world; r++) if (figures[r].passes != 64u) every = false;
        if (every) break;
        usleep(1000);
    }
    for (uint32_t r = 1; r < world; r++) {
        const ds4_tp_decode_figure sent = split_figure_of(r, 64);
        assert(!memcmp(&figures[r], &sent, sizeof(sent)));
    }
    ds4_decode_move move = split_move_of(world, 4);
    const ds4_decode_limits limits = split_limits_of(world);
    char why[240] = "";
    if (heads_off_the_blocks) {
        move.tables.heads[0] += 4;
        move.tables.heads[world - 1u] -= 4;
    }
    assert(ds4_decode_tables_fit(&move.tables, &limits, why, sizeof(why)) == !heads_off_the_blocks);
    assert(!heads_off_the_blocks || strstr(why, "do not tile 0..63 in blocks of 8"));
    const bool agreed = other_epoch_rank < 0 && !heads_off_the_blocks;
    const int sent = ds4_tp_leader_send_split(&leader, &move);
    for (uint32_t r = 1; r < world; r++) assert(pthread_join(threads[r], NULL) == 0);
    assert((sent != 0) == agreed && ds4_tp_failed(&leader) == !agreed);
    assert(ds4_tp_split_epoch(&leader) == (agreed ? 4u : 0u));
    for (uint32_t r = 1; r < world; r++) {
        assert(worker[r].answered && !memcmp(&worker[r].got, &move, sizeof(move)));
        assert(worker[r].fits == !heads_off_the_blocks);
        assert(!heads_off_the_blocks || strstr(worker[r].why, "do not tile 0..63 in blocks of 8"));
        assert(ds4_tp_split_epoch(&worker[r].tp) == (heads_off_the_blocks ? 0u : 4u + worker[r].echo_skew));
        if (agreed) assert(ds4_tp_split_epoch(r == 1u ? &leader : &link[r]) == 4u);
    }
    if (agreed) {
        memset(figures, 0, sizeof(figures));
        assert(ds4_tp_leader_decode_figures(&leader, figures));
        for (uint32_t r = 1; r < world; r++) assert(figures[r].passes == 96u);
    }
    for (uint32_t r = 1; r < world; r++) {
        close(fd[r][0]);
        close(fd[r][1]);
    }
    printf("%s decode split at %u ranks, every worker's figure taken and the split sent in command order, %s: PASS\n",
           tcp ? "TCP" : "Unix", world,
           agreed ? "every rank at epoch 4" :
           heads_off_the_blocks ? "heads off the blocks of 8 refused by every rank" :
                                  "a rank answering another epoch stops the world");
}

static void compact_rows(uint8_t *data, uint32_t rows, uint32_t source, bool verify) {
    const uint32_t dim = 1536, stride = 13824;
    for (uint32_t row = 0; row < rows; row++) {
        uint64_t *low = (uint64_t *)(data + row * stride);
        uint8_t *hi = (uint8_t *)(low + dim);
        for (uint32_t i = 0; i < dim; i++) {
            const uint64_t x = (uint64_t)row * dim + i;
            const uint64_t l = source == 0 ? UINT64_MAX - x : x + 1u + source;
            const uint8_t h = source == 1 ? UINT8_MAX : source >= 2 ? 1 : 0;
            if (verify) {
                assert(low[i] == l && hi[i] == h);
            } else {
                low[i] = l;
                hi[i] = h;
            }
        }
    }
}

static void *compact_exchange(void *ud) {
    ds4_tp *tp = ud;
    const uint32_t source = tp->mesh ? 3u : 1u - (uint32_t)tp->rank;
    const uint32_t gate = DS4_TP_GATE_FFN;
    uint8_t *out = tp->slab + ds4_tp_slab_out_offset(tp, 0, gate);
    uint8_t *in = tp->slab + ds4_tp_slab_in_offset(tp, 0, gate);
    compact_rows(out, 1, (uint32_t)tp->rank, false);
    assert(tp->mesh ? ds4_tp_gate_allreduce(tp, 0, gate, 1) : ds4_tp_gate_exchange(tp, 0, gate, 1));
    compact_rows(tp->mesh && tp->rank == 0 ? out : in, 1, source, true);
    out = tp->slab + ds4_tp_slab_batch_out_offset(tp, gate);
    in = tp->slab + ds4_tp_slab_batch_in_offset(tp, gate);
    compact_rows(out, DS4_TP_BATCH_MAX_ROWS, (uint32_t)tp->rank, false);
    if (tp->mesh) {
        assert(ds4_tp_batch_gate_allreduce(tp, gate, DS4_TP_BATCH_MAX_ROWS, 2));
        compact_rows(tp->rank == 0 ? out : in, DS4_TP_BATCH_MAX_ROWS, source, true);
    } else {
        const uint32_t tail0 = DS4_TP_BATCH_MAX_ROWS - 2u;
        const uint64_t off = (uint64_t)tail0 * 13824u;
        assert(!ds4_tp_batch_gate_exchange_rows(tp, gate, DS4_TP_BATCH_MAX_ROWS - 1u, 2, 2));
        assert(!ds4_tp_batch_gate_exchange_rows(tp, gate, tail0, UINT32_MAX, 2));
        assert(!ds4_tp_batch_gate_exchange_rows(tp, tp->n_slots, tail0, 2, 2));
        memset(in, 0xA5, (size_t)off);
        compact_rows(out + off, 2, (uint32_t)tp->rank, false);
        assert(ds4_tp_batch_gate_exchange_rows(tp, gate, tail0, 2, 2));
        compact_rows(in + off, 2, source, true);
        for (uint64_t i = 0; i < off; i++) assert(in[i] == 0xA5);
    }
    const uint32_t select = DS4_TP_GATE_SELECT;
    out = tp->slab + ds4_tp_slab_out_offset(tp, 0, select);
    in = tp->slab + ds4_tp_slab_in_offset(tp, 0, select);
    pattern(out, 12288u, (uint32_t)tp->rank);
    assert(ds4_tp_gate_select(tp, 0, select, 3));
    if (tp->mesh && tp->rank) check_pattern(in, 12288u, 0);
    else if (!tp->mesh) check_pattern(in, 12288u, source);

    for (uint32_t rows = 2; rows <= 3; rows++) {
        const uint64_t bytes = rows * 13824u;
        out = malloc((size_t)bytes);
        in = malloc((size_t)bytes * (tp->world - 1u));
        assert(out && in);
        compact_rows(out, rows, (uint32_t)tp->rank, false);
        assert(ds4_tp_big_gate_route(tp, 0, rows + 2u, out, bytes, in, bytes,
                                    DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_HY4_EXACT));
        compact_rows(tp->mesh && tp->rank == 0 ? out : in, rows, source, true);
        free(out); free(in);
    }
    {
        const uint32_t n = 4096u;
        const uint64_t bytes = (uint64_t)n * sizeof(uint16_t);
        uint16_t *bout = malloc((size_t)bytes);
        uint16_t *bin = malloc((size_t)bytes * (tp->world - 1u));
        assert(bout && bin);
        for (uint32_t i = 0; i < n; i++) {
            const float v = (i & 1u)
                ? (tp->rank == 0 ? 1.0f : 0.003f)
                : ((float)(tp->rank + 1) * 0.25f + (float)(i & 31u) * 0.0625f);
            bout[i] = tp_f32_to_bf16_rne(v);
        }
        assert(ds4_tp_big_gate_route(tp, 0, 9u, bout, bytes, bin, bytes,
                                     DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_BF16));
        const uint16_t *got = tp->mesh && tp->rank == 0 ? bout : bin;
        for (uint32_t i = 0; i < n; i++) {
            uint16_t want = 0u;
            if (tp->mesh) {
                if (tp->sched_kind == DS4_TP_SCHED_MESH) {
                    float acc = 0.0f;
                    uint16_t chained = 0u;
                    for (uint32_t r = 0; r < tp->world; r++) {
                        const float rv = (i & 1u)
                            ? (r == 0u ? 1.0f : 0.003f)
                            : ((float)(r + 1u) * 0.25f + (float)(i & 31u) * 0.0625f);
                        const uint16_t h = tp_f32_to_bf16_rne(rv);
                        acc += tp_bf16_to_f32(h);
                        chained = r == 0u ? h : tp_f32_to_bf16_rne(tp_bf16_to_f32(chained) + tp_bf16_to_f32(h));
                    }
                    want = tp_f32_to_bf16_rne(acc);
                    if ((i & 1u) && tp->world >= 3u) assert(want != chained);
                } else {
                    for (uint32_t r = 0; r < tp->world; r++) {
                        const float rv = (i & 1u)
                            ? (r == 0u ? 1.0f : 0.003f)
                            : ((float)(r + 1u) * 0.25f + (float)(i & 31u) * 0.0625f);
                        const uint16_t h = tp_f32_to_bf16_rne(rv);
                        want = r == 0u ? h : tp_f32_to_bf16_rne(tp_bf16_to_f32(want) + tp_bf16_to_f32(h));
                    }
                }
            } else {
                const uint32_t peer = tp->rank == 0 ? 1u : 0u;
                const float pv = (i & 1u)
                    ? (peer == 0u ? 1.0f : 0.003f)
                    : ((float)(peer + 1u) * 0.25f + (float)(i & 31u) * 0.0625f);
                want = tp_f32_to_bf16_rne(pv);
            }
            assert(got[i] == want);
        }
        free(bout); free(bin);
    }
    return NULL;
}

static void check_compact_tcp(uint32_t world, ds4_tp_sched_kind kind) {
    static ds4_tp rank[3], links[3][3];
    ds4_tp *root_peer = &links[0][2];
    int fd[3][3];
    pthread_t threads[3];
    memset(rank, 0, sizeof(rank));
    memset(links, 0, sizeof(links));
    for (uint32_t a = 0; a < world; a++) {
        for (uint32_t b = a + 1u; b < world; b++) {
            int link[2];
            pair(link, true);
            fd[a][b] = link[0];
            fd[b][a] = link[1];
        }
    }
    for (uint32_t r = 0; r < world; r++) {
        ds4_tp *tp = &rank[r];
        tp->rank = (int)r;
        tp->world = world;
        tp->mesh = world > 2u;
        tp->sched_kind = kind;
        if (tp->mesh) assert(ds4_tp_sched_build(kind, world, r, &tp->sched));
        tp->gate_timeout_ms = 3000;
        tp->data_fd = r ? fd[r][0] : fd[0][1];
        tp->n_layer = 1;
        tp->n_slots = 3;
        tp->vec_bytes = 12288;
        tp->compact_dim = 1536;
        tp->ffn_bytes = 13824;
        tp->peers = &root_peer;
        tp->n_peers = r == 0 ? world - 2u : 0;
        for (uint32_t q = 0; q < world; q++) {
            if (q == r) continue;
            tp->mesh_fd[q] = fd[r][q];
            links[r][q].data_fd = fd[r][q];
            if (r != 0 && q != 0) tp->mesh_link[q] = &links[r][q];
        }
        tp_slab_layout(tp);
        assert(tp->slab_bytes == ds4_tp_slab_layout_bytes(1, 3072, 13824, world - 1u));
        assert(ds4_tp_slab_out_offset(tp, 0, DS4_TP_GATE_SELECT) == 26112);
        assert(tp->batch_out_off % 8u == 0);
        assert(ds4_tp_slab_batch_out_offset(tp, DS4_TP_GATE_SELECT) ==
               tp->batch_out_off + (uint64_t)DS4_TP_BATCH_MAX_ROWS * 26112u);
        tp->slab = calloc(1, tp->slab_bytes);
        assert(tp->slab);
    }
    for (uint32_t r = 0; r < world; r++) assert(pthread_create(&threads[r], NULL, compact_exchange, &rank[r]) == 0);
    for (uint32_t r = 0; r < world; r++) assert(pthread_join(threads[r], NULL) == 0);
    for (uint32_t r = 0; r < world; r++) {
        for (uint32_t q = 0; q < world; q++) if (q != r) close(fd[r][q]);
        free(rank[r].slab);
        free(rank[r].sched_buf);
    }
}

typedef struct {
    int port;
    int lfd6;
    bool open_v4;
    unsigned delay_ms;
    int accepted;
    int accepted_family;
} dial_server_arg;

static void *delayed_accept_thread(void *arg) {
    dial_server_arg *s = arg;
    int lfd4 = -1;
    if (s->lfd6 >= 0) assert(listen(s->lfd6, 4) == 0);
    if (s->delay_ms && s->open_v4) {
        struct pollfd p6 = { .fd = s->lfd6, .events = POLLIN };
        if (s->lfd6 >= 0) {
            int r0 = poll(&p6, 1, (int)s->delay_ms);
            if (r0 > 0 && (p6.revents & POLLIN)) {
                s->accepted = accept(s->lfd6, NULL, NULL);
                s->accepted_family = AF_INET6;
                return NULL;
            }
        } else {
            usleep(s->delay_ms * 1000u);
        }
    }
    if (s->open_v4) {
        int one = 1;
        lfd4 = socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd4 >= 0);
        setsockopt(lfd4, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in sin = {0};
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = htons((uint16_t)s->port);
        assert(bind(lfd4, (struct sockaddr *)&sin, sizeof(sin)) == 0);
        assert(listen(lfd4, 4) == 0);
    }
    struct pollfd pfds[2];
    int nfds = 0;
    if (lfd4 >= 0) { pfds[nfds].fd = lfd4; pfds[nfds].events = POLLIN; nfds++; }
    if (s->lfd6 >= 0) { pfds[nfds].fd = s->lfd6; pfds[nfds].events = POLLIN; nfds++; }
    int rc;
    do rc = poll(pfds, (nfds_t)nfds, 8000); while (rc < 0 && errno == EINTR);
    assert(rc > 0);
    for (int i = 0; i < nfds; i++) {
        if (pfds[i].revents & POLLIN) {
            s->accepted = accept(pfds[i].fd, NULL, NULL);
            s->accepted_family = pfds[i].fd == lfd4 ? AF_INET : AF_INET6;
            break;
        }
    }
    if (lfd4 >= 0) close(lfd4);
    return NULL;
}

static int pick_free_dual_port(int *lfd6_out) {
    *lfd6_out = -1;
    int one = 1;
    for (int tries = 0; tries < 16; tries++) {
        int probe4 = socket(AF_INET, SOCK_STREAM, 0);
        if (probe4 < 0) return -1;
        struct sockaddr_in sin = {0};
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        if (bind(probe4, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
            close(probe4);
            continue;
        }
        socklen_t slen = sizeof(sin);
        if (getsockname(probe4, (struct sockaddr *)&sin, &slen) != 0) {
            close(probe4);
            continue;
        }
        const int port = ntohs(sin.sin_port);
        int lfd6 = socket(AF_INET6, SOCK_STREAM, 0);
        if (lfd6 < 0) {
            close(probe4);
            return -1;
        }
        setsockopt(lfd6, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        setsockopt(lfd6, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof(one));
        struct sockaddr_in6 sin6 = {0};
        sin6.sin6_family = AF_INET6;
        sin6.sin6_addr = in6addr_loopback;
        sin6.sin6_port = htons((uint16_t)port);
        if (bind(lfd6, (struct sockaddr *)&sin6, sizeof(sin6)) == 0) {
            close(probe4);
            *lfd6_out = lfd6;
            return port;
        }
        close(lfd6);
        close(probe4);
    }
    return -1;
}

static void check_tp_dial_refused_retry(void) {
    int lfd6 = -1;
    const int port = pick_free_dual_port(&lfd6);
    if (port > 0 && lfd6 >= 0) {
        dial_server_arg srv = {
            .port = port, .lfd6 = lfd6, .open_v4 = true,
            .delay_ms = 350u, .accepted = -1, .accepted_family = 0,
        };
        pthread_t th;
        assert(pthread_create(&th, NULL, delayed_accept_thread, &srv) == 0);
        usleep(50 * 1000);

        char err[256] = "";
        const double t0 = tp_now_sec();
        const int cfd = tp_dial("127.0.0.1,::1", port, 12.0, NULL, "test", err, sizeof(err));
        const double elapsed = tp_now_sec() - t0;
        assert(cfd >= 0);
        assert(pthread_join(th, NULL) == 0);
        assert(srv.accepted >= 0);
        assert(srv.accepted_family == AF_INET);
        assert(elapsed < 2.0);
        close(cfd);
        close(srv.accepted);
        close(lfd6);
    }

    lfd6 = -1;
    const int port6 = pick_free_dual_port(&lfd6);
    if (port6 > 0 && lfd6 >= 0) {
        dial_server_arg srv6 = {
            .port = port6, .lfd6 = lfd6, .open_v4 = false,
            .delay_ms = 0u, .accepted = -1, .accepted_family = 0,
        };
        pthread_t th;
        assert(pthread_create(&th, NULL, delayed_accept_thread, &srv6) == 0);
        usleep(50 * 1000);
        char err[256] = "";
        const int cfd6 = tp_dial("127.0.0.1,::1", port6, 6.0, NULL, "test", err, sizeof(err));
        assert(cfd6 >= 0);
        assert(pthread_join(th, NULL) == 0);
        assert(srv6.accepted >= 0);
        assert(srv6.accepted_family == AF_INET6);
        close(cfd6);
        close(srv6.accepted);
        close(lfd6);
    }
}

#ifdef DS4_TP_HAVE_VERBS
static void check_tp_peer_closed_eof(void) {
    int fd[2] = {-1, -1};
    pair(fd, true);
    ds4_tp tp = {0};
    tp.control_fd = fd[0];
    assert(tp_peer_closed_eof(&tp) == 0);
    const char ping = 'x';
    assert(send(fd[1], &ping, 1, 0) == 1);
    usleep(10000);
    assert(tp_peer_closed_eof(&tp) == 0);
    char got = 0;
    assert(recv(fd[0], &got, 1, 0) == 1 && got == 'x');
    assert(tp_peer_closed_eof(&tp) == 0);
    close(fd[1]);
    fd[1] = -1;
    int eof = 0;
    for (int i = 0; i < 100 && !eof; i++) {
        eof = tp_peer_closed_eof(&tp);
        if (!eof) usleep(1000);
    }
    assert(eof == 1);
    close(fd[0]);

    int rfd[2] = {-1, -1};
    pair(rfd, true);
    struct linger lg = { .l_onoff = 1, .l_linger = 0 };
    assert(setsockopt(rfd[1], SOL_SOCKET, SO_LINGER, &lg, sizeof(lg)) == 0);
    close(rfd[1]);
    usleep(10000);
    ds4_tp rtp = {0};
    rtp.control_fd = rfd[0];
    assert(tp_peer_closed_eof(&rtp) == 0);
    close(rfd[0]);
    puts("TP peer_closed_eof distinguishes open idle/RST socket from peer FIN: PASS");
}
#endif

static void side_tag_serve(int fd, void *ctx) {
    const char *tag = (const char *)ctx;
    char req = 0;
    if (ds4_tp_side_read(fd, &req, 1) && req == '?')
        (void)ds4_tp_side_write(fd, tag, 1);
}

static void check_side_channel_bidirectional(void) {
    int ctrl[2];
    pair(ctrl, true);
    ds4_tp leader = {0}, worker = {0};
    leader.opt.role = DS4_TP_LEADER;
    worker.opt.role = DS4_TP_WORKER;
    leader.control_fd = ctrl[0];
    worker.control_fd = ctrl[1];
    leader.side_lfd = tp_side_listen(leader.control_fd);
    worker.side_lfd = tp_side_listen(worker.control_fd);
    assert(leader.side_lfd >= 0 && worker.side_lfd >= 0);
    worker.side_port = tp_bound_port(leader.side_lfd);
    leader.side_port = tp_bound_port(worker.side_lfd);
    assert(worker.side_port != 0u && leader.side_port != 0u);
    assert(ds4_tp_side_serve(&leader, side_tag_serve, (void *)"L") == 1);
    assert(ds4_tp_side_serve(&worker, side_tag_serve, (void *)"W") == 1);

    char err[128] = "";
    const int lfd = ds4_tp_side_connect_peer(&leader, 1u, err, sizeof(err));
    assert(lfd >= 0);
    char q = '?', reply = 0;
    assert(ds4_tp_side_write(lfd, &q, 1) && ds4_tp_side_read(lfd, &reply, 1) && reply == 'W');
    close(lfd);

    const int wfd = ds4_tp_side_connect(&worker, err, sizeof(err));
    assert(wfd >= 0);
    reply = 0;
    assert(ds4_tp_side_write(wfd, &q, 1) && ds4_tp_side_read(wfd, &reply, 1) && reply == 'L');
    close(wfd);

    assert(ds4_tp_side_connect_peer(&worker, 1u, err, sizeof(err)) < 0);
    assert(ds4_tp_side_connect_peer(&leader, 2u, err, sizeof(err)) < 0);
    const int idle_fd = ds4_tp_side_connect_peer(&leader, 1u, err, sizeof(err));
    assert(idle_fd >= 0);
    ds4_tp_side_stop(&leader);
    ds4_tp_side_stop(&worker);
    close(idle_fd);
    assert(leader.side_lfd == -1 && worker.side_lfd == -1);
    close(ctrl[0]);
    close(ctrl[1]);

    {
        int mctrl[2];
        pair(mctrl, true);
        assert(setenv("DS4_TP_TOKEN",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", 1) == 0);
        ds4_tp w1 = {0}, w2 = {0}, m12 = {0}, m21 = {0};
        w1.opt.role = DS4_TP_WORKER; w1.rank = 1; w1.world = 3; w1.control_fd = -1; w1.side_lfd = -1;
        w2.opt.role = DS4_TP_WORKER; w2.rank = 2; w2.world = 3; w2.control_fd = -1; w2.side_lfd = -1;
        m12.opt.role = DS4_TP_LEADER; m12.rank = 2; m12.self_rank = 1; m12.peer_rank = 2;
        m12.control_fd = mctrl[0]; m12.side_lfd = tp_side_listen(m12.control_fd);
        m21.opt.role = DS4_TP_WORKER; m21.rank = 1; m21.self_rank = 2; m21.peer_rank = 1;
        m21.control_fd = mctrl[1]; m21.side_lfd = tp_side_listen(m21.control_fd);
        assert(m12.side_lfd >= 0 && m21.side_lfd >= 0);
        m21.side_port = tp_bound_port(m12.side_lfd);
        m12.side_port = tp_bound_port(m21.side_lfd);
        w1.mesh_link[2] = &m12;
        w2.mesh_link[1] = &m21;
        assert(ds4_tp_side_serve(&w1, side_tag_serve, (void *)"1") == 1);
        assert(ds4_tp_side_serve(&w2, side_tag_serve, (void *)"2") == 1);
        assert(ds4_tp_side_connect_peer(&w1, 1u, err, sizeof(err)) < 0);
        const int p12 = ds4_tp_side_connect_peer(&w1, 2u, err, sizeof(err));
        assert(p12 >= 0);
        reply = 0;
        assert(ds4_tp_side_write(p12, &q, 1) && ds4_tp_side_read(p12, &reply, 1) && reply == '2');
        close(p12);
        const int p21 = ds4_tp_side_connect_peer(&w2, 1u, err, sizeof(err));
        assert(p21 >= 0);
        reply = 0;
        assert(ds4_tp_side_write(p21, &q, 1) && ds4_tp_side_read(p21, &reply, 1) && reply == '1');
        close(p21);
        ds4_tp_side_stop(&w1);
        ds4_tp_side_stop(&w2);
        assert(m12.side_lfd == -1 && m21.side_lfd == -1);
        close(mctrl[0]);
        close(mctrl[1]);
        assert(unsetenv("DS4_TP_TOKEN") == 0);
    }
    puts("TP side channel serves bidirectionally between leader and worker (and worker-to-worker mesh): PASS");
}

struct mesh_probe_rank_arg {
    ds4_tp *tp;
    ds4_tp_identity id;
    int ok;
    char err[256];
};

static void *run_mesh_probe_worker(void *arg) {
    struct mesh_probe_rank_arg *a = arg;
    a->ok = tp_mesh_connect(a->tp, &a->id, 0, a->err, sizeof(a->err));
    return NULL;
}

static void check_mesh_abandoned_probes(void) {
    assert(setenv("DS4_TP_TOKEN",
                  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", 1) == 0);
    int c01[2], d01[2], c02[2], d02[2];
    pair(c01, true);
    pair(d01, true);
    pair(c02, true);
    pair(d02, true);
    assert(tp_socket_set_gate_timeout(c01[0], 5000) && tp_socket_set_gate_timeout(c01[1], 5000));
    assert(tp_socket_set_gate_timeout(c02[0], 5000) && tp_socket_set_gate_timeout(c02[1], 5000));
    static ds4_tp r0, r1, r2, p01, p02;
    memset(&r0, 0, sizeof(r0));
    memset(&r1, 0, sizeof(r1));
    memset(&r2, 0, sizeof(r2));
    memset(&p01, 0, sizeof(p01));
    memset(&p02, 0, sizeof(p02));
    ds4_tp *peers0[2] = { &p01, &p02 };
    r0.opt.role = DS4_TP_LEADER; r0.opt.transport = DS4_TP_TRANSPORT_TCP;
    r0.rank = 0; r0.world = 3; r0.timeout_sec = 5u; r0.gate_timeout_ms = 500u;
    r0.n_peers = 2u; r0.peers = peers0; r0.control_fd = -1; r0.data_fd = -1;
    p01.control_fd = c01[0]; p01.data_fd = d01[0]; p01.rank = 1; p01.self_rank = 0; p01.peer_rank = 1;
    p02.control_fd = c02[0]; p02.data_fd = d02[0]; p02.rank = 2; p02.self_rank = 0; p02.peer_rank = 2;

    r1.opt.role = DS4_TP_WORKER; r1.opt.transport = DS4_TP_TRANSPORT_TCP;
    r1.rank = 1; r1.world = 3; r1.timeout_sec = 5u; r1.gate_timeout_ms = 500u;
    r1.control_fd = c01[1]; r1.data_fd = d01[1];

    r2.opt.role = DS4_TP_WORKER; r2.opt.transport = DS4_TP_TRANSPORT_TCP;
    r2.rank = 2; r2.world = 3; r2.timeout_sec = 5u; r2.gate_timeout_ms = 500u;
    r2.control_fd = c02[1]; r2.data_fd = d02[1];

    const ds4_tp_identity id = { .gguf_bytes = 4096u, .model_id = 10u, .n_layer = 4u };
    struct mesh_probe_rank_arg a1 = { .tp = &r1, .id = id };
    struct mesh_probe_rank_arg a2 = { .tp = &r2, .id = id };
    pthread_t t1, t2;
    ds4_tp_mesh_addr roster[8];
    memset(roster, 0, sizeof(roster));
    assert(pthread_create(&t1, NULL, run_mesh_probe_worker, &a1) == 0);
    {
        uint32_t type = 0, bytes = 0;
        assert(tp_read_frame_header(p01.control_fd, &type, &bytes) &&
               type == DS4_TP_FRAME_MESH_ADDR && bytes == sizeof(roster[1]) &&
               tp_read_full(p01.control_fd, &roster[1], sizeof(roster[1])) &&
               roster[1].rank == 1u);
    }
    assert(pthread_create(&t2, NULL, run_mesh_probe_worker, &a2) == 0);
    {
        uint32_t type = 0, bytes = 0;
        assert(tp_read_frame_header(p02.control_fd, &type, &bytes) &&
               type == DS4_TP_FRAME_MESH_ADDR && bytes == sizeof(roster[2]) &&
               tp_read_full(p02.control_fd, &roster[2], sizeof(roster[2])) &&
               roster[2].rank == 2u);
    }
    for (int k = 0; k < 4; k++) {
        const int pfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(pfd >= 0);
        struct sockaddr_in to;
        memset(&to, 0, sizeof(to));
        to.sin_len = sizeof(to);
        to.sin_family = AF_INET;
        to.sin_port = htons((uint16_t)roster[1].port);
        to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(connect(pfd, (const struct sockaddr *)&to, sizeof(to)) == 0);
        close(pfd);
    }
    for (uint32_t r = 1; r < 3u; r++) {
        ds4_tp *link = r == 1u ? &p01 : &p02;
        assert(tp_send_frame(link->control_fd, DS4_TP_FRAME_MESH_ROSTER, roster,
                             (uint32_t)(3u * sizeof(roster[0]))));
    }
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    assert(a1.ok == 1 && a2.ok == 1);
    assert(r1.mesh_link[2] && r1.mesh_link[2]->control_fd >= 0 && r1.mesh_link[2]->data_fd >= 0);
    assert(r2.mesh_link[1] && r2.mesh_link[1]->control_fd >= 0 && r2.mesh_link[1]->data_fd >= 0);
    close(r1.mesh_link[2]->control_fd); close(r1.mesh_link[2]->data_fd);
    if (r1.mesh_link[2]->side_lfd >= 0) close(r1.mesh_link[2]->side_lfd);
    free(r1.mesh_link[2]);
    close(r2.mesh_link[1]->control_fd); close(r2.mesh_link[1]->data_fd);
    if (r2.mesh_link[1]->side_lfd >= 0) close(r2.mesh_link[1]->side_lfd);
    free(r2.mesh_link[1]);
    close(c01[0]); close(c01[1]); close(d01[0]); close(d01[1]);
    close(c02[0]); close(c02[1]); close(d02[0]); close(d02[1]);
    assert(unsetenv("DS4_TP_TOKEN") == 0);
    puts("TP world=3 mesh discards abandoned parallel-dial probe sockets cleanly: PASS");
}

int main(void) {
#ifdef DS4_TP_HAVE_VERBS
    check_tp_peer_closed_eof();
#endif
    check_side_channel_bidirectional();
    check_mesh_abandoned_probes();
    check_tp_dial_refused_retry();
    for (int tcp = 0; tcp < 2; tcp++) {
        check_exchange(tcp, false);
        check_exchange(tcp, true);
        check_stall_and_close(tcp);
    }
    check_compact_tcp(2, DS4_TP_SCHED_MESH);
    check_compact_tcp(3, DS4_TP_SCHED_MESH);
    check_compact_tcp(3, DS4_TP_SCHED_RING);
    check_agree_frame(false);
    check_agree_frame(true);
    for (int tcp = 0; tcp < 2; tcp++) {
        const uint32_t worlds[] = {2u, 3u, CARRY_RANKS};
        for (size_t i = 0; i < sizeof(worlds) / sizeof(*worlds); i++) {
            check_agree_carry(worlds[i], tcp, -1);
            check_agree_carry(worlds[i], tcp, (int)worlds[i] - 1);
        }
    }
    check_split_frames();
    for (int tcp = 0; tcp < 2; tcp++) {
        for (uint32_t world = 2; world <= SPLIT_RANKS; world++) {
            check_split(world, tcp, -1, false);
            check_split(world, tcp, (int)world - 1, false);
            check_split(world, tcp, -1, true);
        }
    }
    return 0;
}
