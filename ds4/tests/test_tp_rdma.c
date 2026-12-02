#include "../ds4_tp.c"
#include "core/ds4_core_rows_follow.h"
#include <assert.h>
#include "tp_select_world.h"

#ifdef DS4_TP_HAVE_VERBS
static atomic_uint decode_barriers;

#ifdef __linux__
static int fake_gid(struct ibv_context *ctx, uint32_t port, uint32_t index,
                     struct ibv_gid_entry *entry, uint32_t flags, size_t size) {
    (void)ctx;
    assert(port == 1 && !flags && size == sizeof(*entry) && index < 5);
    memset(entry, 0, sizeof(*entry));
    entry->gid_type = index < 2 ? IBV_GID_TYPE_ROCE_V1 : IBV_GID_TYPE_ROCE_V2;
    if (index == 4) return 0;
    entry->gid.raw[10] = entry->gid.raw[11] = 0xff;
    entry->gid.raw[12] = 127;
    entry->gid.raw[15] = index == 2 ? 2 : 1;
    return 0;
}

static void check_gid(void) {
    ds4_tp tp = {0};
    tp.rdma.api.query_gid_ex = fake_gid;
    tp.control_fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(tp.control_fd >= 0);
    struct sockaddr_in address = {.sin_family = AF_INET,
        .sin_addr = {.s_addr = htonl(INADDR_LOOPBACK)}};
    assert(bind(tp.control_fd, (struct sockaddr *)&address, sizeof(address)) == 0);
    struct ibv_port_attr port = {.gid_tbl_len = 5};
    union ibv_gid gid;
    int index = -1;
    assert(tp_rdma_linux_gid(&tp, NULL, &port, &gid, &index) == 2 && index == 3);
    tp.opt.rdma_gid_index_set = true;
    tp.opt.rdma_gid_index = 2;
    assert(tp_rdma_linux_gid(&tp, NULL, &port, &gid, &index) == 1 && index == 2);
    const int bad[] = {-1, 1, 4, 5, INT_MAX};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        tp.opt.rdma_gid_index = bad[i];
        assert(!tp_rdma_linux_gid(&tp, NULL, &port, &gid, &index));
    }
    close(tp.control_fd);
    puts("RoCEv2 GID selection, direct address and invalid indices: PASS");
}
#endif

typedef struct {
    struct ibv_wc recv[1024], send[1024];
    uint64_t send_addr[1024];
    uint32_t send_len[1024];
    unsigned recv_at[1024], send_at[1024];
    unsigned nr, dr, ns, ds, posts, poll_batch, unsignaled;
    const uint8_t *expected;
    uint64_t expected_bytes, offset;
    unsigned fault;
    unsigned required_decode_barriers;
    bool injected;
    bool keep_counts;
    double recv_delay_sec;
    double hold_recv_until;
} fake_rdma;

static int fake_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                      struct ibv_recv_wr **bad) {
    fake_rdma *f = qp->qp_context;
    (void)bad;
    if (!f->keep_counts && f->dr == f->nr && f->ds == f->ns)
        f->nr = f->dr = f->ns = f->ds = 0;
    for (; wr; wr = wr->next) {
        assert(wr->num_sge == 1 && f->nr < 1024);
        const struct ibv_sge *s = wr->sg_list;
        assert(s->length <= f->expected_bytes - f->offset);
        memcpy((void *)(uintptr_t)s->addr, f->expected + f->offset, s->length);
        f->offset += s->length;
        f->recv_at[f->nr] = f->posts++;
        f->recv[f->nr++] = (struct ibv_wc){.wr_id = wr->wr_id,
            .status = IBV_WC_SUCCESS, .opcode = IBV_WC_RECV,
            .byte_len = s->length};
    }
    return 0;
}

static int fake_send(struct ibv_qp *qp, struct ibv_send_wr *wr,
                      struct ibv_send_wr **bad) {
    fake_rdma *f = qp->qp_context;
    (void)bad;
    assert(atomic_load(&decode_barriers) >= f->required_decode_barriers);
    for (; wr; wr = wr->next) {
        assert(wr->num_sge == 1 && f->ns < 1024);
        if (!(wr->send_flags & IBV_SEND_SIGNALED)) f->unsignaled++;
        f->send_addr[f->ns] = wr->sg_list->addr;
        f->send_len[f->ns] = wr->sg_list->length;
        f->send_at[f->ns] = f->posts++;
        f->send[f->ns++] = (struct ibv_wc){.wr_id = wr->wr_id,
            .status = IBV_WC_SUCCESS, .opcode = IBV_WC_SEND};
    }
    return 0;
}

static int fake_poll(struct ibv_cq *cq, int cap, struct ibv_wc *wc) {
    fake_rdma *f = cq->cq_context;
    unsigned n = 0;
    if ((unsigned)cap > f->poll_batch) cap = (int)f->poll_batch;
    while (n < (unsigned)cap && (f->dr < f->nr || f->ds < f->ns)) {
        if (f->ds < f->ns) {
            wc[n] = f->send[f->ds++];
            if (f->fault == 4 && !f->injected) {
                f->injected = true;
                wc[n].wr_id = DS4_TP_RDMA_BULK_WR_TAG | 999u;
            }
        } else {
            if (f->recv_delay_sec > 0.0) {
                f->hold_recv_until = tp_now_sec() + f->recv_delay_sec;
                f->recv_delay_sec = 0.0;
                break;
            }
            if (f->hold_recv_until != 0.0 && tp_now_sec() < f->hold_recv_until) break;
            wc[n] = f->recv[f->dr++];
            if (f->fault && f->fault <= 3 && !f->injected) {
                f->injected = true;
                if (f->fault == 1) f->dr--;
                if (f->fault == 2) wc[n].byte_len++;
                if (f->fault == 3) wc[n].status = IBV_WC_GENERAL_ERR;
            }
        }
        n++;
    }
    return (int)n;
}

static atomic_uint verify_rows_skew, verify_msgs_skew, agree_carried, agree_value_cut, agree_epoch_skew,
    split_epoch_skew;

static void echo_read(int fd, void *buf, size_t len) {
    uint8_t *at = buf;
    for (size_t got = 0; got < len; ) {
        const ssize_t n = read(fd, at + got, len - got);
        assert(n > 0);
        got += (size_t)n;
    }
}

static void *echo_barriers(void *arg) {
    int fd = *(int *)arg;
    uint8_t tag;
    while (read(fd, &tag, 1) == 1) {
        assert(write(fd, &tag, 1) == 1);
        if (tag == 0xD1u) {
            uint32_t epoch = 0;
            atomic_fetch_add(&decode_barriers, 1u);
            echo_read(fd, &epoch, sizeof(epoch));
            epoch += atomic_load(&split_epoch_skew);
            assert(write(fd, &epoch, sizeof(epoch)) == (ssize_t)sizeof(epoch));
            continue;
        }
        if (tag == 0xC1u) {
            struct { uint32_t value; ds4_rows_carry carry; } agreed;
            const size_t len = sizeof(agreed.value) + (atomic_load(&agree_carried) ? sizeof(agreed.carry) : 0u);
            memset(&agreed, 0, sizeof(agreed));
            echo_read(fd, &agreed, len);
            agreed.value -= atomic_load(&agree_value_cut);
            agreed.carry.figures.own_rows++;
            agreed.carry.plan.epoch += atomic_load(&agree_epoch_skew);
            assert(write(fd, &agreed, len) == (ssize_t)len);
            continue;
        }
        if (tag != 0xB5u) continue;
        uint32_t shape[6];
        echo_read(fd, shape, sizeof(shape));
        shape[0] -= atomic_load(&verify_rows_skew);
        shape[4] += atomic_load(&verify_msgs_skew);
        shape[5] += atomic_load(&split_epoch_skew);
        assert(write(fd, shape, sizeof(shape)) == (ssize_t)sizeof(shape));
    }
    return NULL;
}

static void drain_window(ds4_tp *tp, fake_rdma *f, const uint8_t *out, uint64_t bytes,
                         uint64_t last_seq, uint32_t msgs) {
    *f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    tp->rdma.last_gate_seq = last_seq;
    for (uint64_t seq = last_seq + 1u; seq < last_seq + 1u + DS4_TP_RDMA_RECV_WINDOW; seq++)
        assert(tp_rdma_post_gate_recv(tp, seq));
    assert(f->nr == DS4_TP_RDMA_RECV_WINDOW * msgs);
    assert(tp_rdma_drain_decode_window(tp));
    assert(!tp->rdma.recv_window_active && f->ns == f->nr && f->ds == f->ns && !f->unsignaled);
    for (unsigned i = 0; i < f->ns; i++) assert(f->send_len[i] == f->recv[i].byte_len);
}

static void check_block(ds4_tp *tp, fake_rdma *f, const uint8_t *out, uint64_t bytes,
                        uint32_t rows, uint32_t rows_form, bool link, uint32_t msgs) {
    const uint32_t slots[3] = { 4, 5, 9 };
    const uint64_t slot_bytes = (uint64_t)rows * tp->vec_bytes;
    *f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(tp_batch_block_begin_rdma(tp, rows, slots, 3, rows_form));
    assert(tp_rdma_block_messages(tp_rdma_block_wire(tp, slots[0]), rows) == msgs);
    for (uint32_t k = 0; k < 3; k++) {
        if (link) {
            assert(tp_rdma_link_batch_send_rows(tp, slots[k], rows));
            assert(tp_rdma_link_batch_wait_rows(tp, slots[k], rows));
            assert(!tp->rdma.send_outstanding);
        } else if (rows_form == DS4_TP_BLOCK_ROW_RANGES && rows > 1u) {
            assert(tp_rdma_block_gate_exchange_rows(tp, slots[k], 0, rows / 2u));
            assert(tp_rdma_block_gate_exchange_rows(tp, slots[k], rows / 2u, rows - rows / 2u));
            assert(!tp->rdma.send_outstanding);
        } else {
            assert(tp_rdma_block_gate_exchange_rows(tp, slots[k], 0, rows));
            assert(!tp->rdma.send_outstanding);
        }
    }
    assert(ds4_tp_batch_block_end(tp));
    assert(f->nr == 3u * msgs && f->ns == 3u * msgs);
    assert(f->dr == f->nr && f->ds == f->ns && !f->unsignaled && !tp->rdma.send_outstanding);
    for (uint32_t k = 0; k < 3; k++) {
        const uintptr_t base = (uintptr_t)(tp->slab + ds4_tp_slab_batch_out_offset(tp, slots[k]));
        uint64_t at = 0;
        for (uint32_t m = 0; m < msgs; m++) {
            const unsigned i = k * msgs + m;
            const uint32_t len = f->send_len[i];
            assert(f->send_addr[i] == base + at && f->recv[i].byte_len == len);
            if (msgs == 1u) assert(len == slot_bytes);
            else assert(len <= DS4_TP_RDMA_MAX_MSG && at / tp->vec_bytes == (at + len - 1u) / tp->vec_bytes);
            at += len;
        }
        assert(at == slot_bytes);
        if (k + 1u < 3u) assert(f->recv_at[(k + 1u) * msgs + msgs - 1u] < f->send_at[k * msgs]);
        assert(!memcmp(tp->slab + ds4_tp_slab_batch_in_offset(tp, slots[k]), out + k * slot_bytes,
                       slot_bytes));
    }
}

static void check_compact_rdma(ds4_tp *tp, fake_rdma *f, uint8_t *out, uint8_t *in, uint64_t bytes,
                               const struct ibv_qp *base_qp, const struct ibv_cq *base_cq) {
    const uint32_t slots[] = {0, 1, 2};
    const uint32_t mixed[] = {1, 2, 1};
    tp->gate_msg = 24576;
    tp->vec_bytes = 12288;
    tp->compact_dim = 1536;
    tp->ffn_bytes = ds4_moe_exact_compact_row_bytes(tp->compact_dim);
    assert(tp->ffn_bytes == 13824);
    free(tp->slab);
    tp_slab_layout(tp);
    tp->slab = calloc(1, tp->slab_bytes);
    assert(tp->slab);
    for (unsigned form = DS4_TP_BLOCK_WHOLE_ROWS; form <= DS4_TP_BLOCK_ROW_RANGES; form++) {
        *f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        assert(tp_batch_block_begin_rdma(tp, 2, slots, 3, form));
        uint64_t offset = 0;
        unsigned next = 0;
        for (uint32_t slot = 0; slot < 3; slot++) {
            const uint64_t row_bytes = slot == DS4_TP_GATE_FFN ? 13824u : 12288u;
            if (form == DS4_TP_BLOCK_WHOLE_ROWS) {
                assert(tp_rdma_link_batch_send_rows(tp, slot, 2));
                assert(tp_rdma_link_batch_wait_rows(tp, slot, 2));
            } else {
                assert(tp_rdma_block_gate_exchange_rows(tp, slot, 0, 1));
                assert(tp_rdma_block_gate_exchange_rows(tp, slot, 1, 1));
            }
            const unsigned n = form == DS4_TP_BLOCK_WHOLE_ROWS ? mixed[slot] : 2u;
            const uintptr_t base = (uintptr_t)(tp->slab + ds4_tp_slab_batch_out_offset(tp, slot));
            for (unsigned i = 0; i < n; i++) {
                assert(f->send_addr[next + i] == base + i * row_bytes);
                assert(f->send_len[next + i] == 2u * row_bytes / n);
            }
            next += n;
            assert(f->dr == next && f->ds == next);
            assert(!memcmp(tp->slab + ds4_tp_slab_batch_in_offset(tp, slot), out + offset, 2u * row_bytes));
            offset += 2u * row_bytes;
        }
        assert(ds4_tp_batch_block_end(tp) && f->nr == next && f->ns == next);
    }
    *f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    tp->rdma.recv_done = tp->rdma.last_gate_seq = 0;
    tp->gates_per_token = tp->n_slots;
    tp->gate_slot_step = 1;
    assert(tp_rdma_gate_exchange(tp, 0, DS4_TP_GATE_ATTN, 1));
    assert(tp_rdma_gate_exchange(tp, 0, DS4_TP_GATE_FFN, 2));
    assert(f->send_len[0] == 12288 && f->send_len[1] == 13824);
    assert(tp_rdma_drain_decode_window(tp));
    assert(f->ns == f->nr && f->dr == f->nr && f->ds == f->ns);
    for (unsigned i = 0; i < f->ns; i++) assert(f->send_len[i] == f->recv[i].byte_len);

    fake_rdma other;
    struct ibv_qp qp = *base_qp;
    struct ibv_cq cq = *base_cq;
    qp.qp_context = cq.cq_context = &other;
    tp->cable[0].qp = &qp;
    tp->cable[0].cq = &cq;
    tp->cable[0].mr = tp->rdma.mr;
    tp->cable[0].recv_depth = tp->rdma.recv_depth;
    tp->cable[0].send_depth = tp->rdma.send_depth;
    tp->n_cables = 2;
    tp->bulk_msg = DS4_TP_RDMA_MAX_MSG;
    for (uint32_t rows = 2; rows <= 3; rows++) {
        const uint64_t payload = rows * tp->ffn_bytes;
        const uint64_t first = rows == 3 ? 2u * DS4_TP_RDMA_MAX_MSG : payload;
        *f = (fake_rdma){.expected = out, .expected_bytes = first, .poll_batch = 1};
        other = (fake_rdma){.expected = out + first, .expected_bytes = payload - first, .poll_batch = 1};
        assert(tp_rdma_big_gate_exchange(tp, out, in, payload));
        assert(!memcmp(out, in, payload) && f->offset == first && other.offset == payload - first);
    }
    *f = (fake_rdma){.expected = out, .expected_bytes = 2u * DS4_TP_RDMA_MAX_MSG, .poll_batch = 1};
    other = (fake_rdma){.expected = out + 2u * DS4_TP_RDMA_MAX_MSG,
        .expected_bytes = 3u * tp->ffn_bytes - 2u * DS4_TP_RDMA_MAX_MSG, .poll_batch = 1, .fault = 3};
    assert(!tp_rdma_big_gate_exchange(tp, out, in, 3u * tp->ffn_bytes));
    assert(other.injected);
    free(tp->cable[0].win_sge); free(tp->cable[0].win_rwr); free(tp->cable[0].win_swr);
}

static void check_rdma(void) {
    const uint64_t bytes = 3u * 4u * 1024u * 1024u + 4u;
    uint8_t *out = malloc(bytes), *in = malloc(bytes);
    assert(out && in);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 17u + (i >> 13));
    fake_rdma f = {.expected = out, .expected_bytes = bytes};
    struct ibv_context ctx = {.ops = {.post_recv = fake_recv,
        .post_send = fake_send, .poll_cq = fake_poll}};
    struct ibv_qp qp = {.context = &ctx, .qp_context = &f};
    struct ibv_cq cq = {.context = &ctx, .cq_context = &f};
    struct ibv_mr mr = {.lkey = 1};
    ds4_tp tp = {.n_layer = 40, .n_slots = 120, .vec_bytes = 5120 * 4,
        .gate_timeout_ms = 1000};
    tp_slab_layout(&tp);
    tp.slab = calloc(1, tp.slab_bytes);
    assert(tp.slab);
    tp.rdma.qp = &qp; tp.rdma.cq = &cq; tp.rdma.mr = &mr;
    tp.rdma.recv_depth = tp.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&tp.rdma.post_lock, NULL) == 0);
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    tp.control_fd = tp.data_fd = fd[0];
    assert(tp_socket_set_gate_timeout(fd[0], 1000));
    pthread_t echo;
    assert(pthread_create(&echo, NULL, echo_barriers, &fd[1]) == 0);

    tp.world = 2;
    uint32_t agreed_rows = 8192;
    assert(ds4_tp_agree_min_u32(&tp, &agreed_rows) && agreed_rows == 8192u);
    atomic_store(&agree_value_cut, 1024u);
    assert(ds4_tp_agree_min_u32(&tp, &agreed_rows) && agreed_rows == 7168u);
    atomic_store(&agree_carried, 1u);
    ds4_rows_carry mine, by_rank[2];
    char plans_said[640] = "";
    memset(&mine, 0, sizeof(mine));
    mine.figures = (ds4_tp_rows_figures){.chunk = 2, .layers = 20, .own_rows = 5120, .total_rows = 8192,
        .own_row_layers = 102400, .total_row_layers = 163840, .experts = 297, .handoff_us = 37036,
        .stages_us = 61136, .experts_us = 61803, .handoff_wait_us = 4110, .mix_wait_us = 26840,
        .partial_wait_us = 45595};
    mine.plan = (ds4_rows_plan){.epoch = 4, .experts = {297, 87}, .weight = {40, 24}};
    agreed_rows = 8192;
    assert(ds4_tp_agree_min_u32_carry(&tp, &agreed_rows, &mine, by_rank, sizeof(mine)) && agreed_rows == 7168u);
    assert(!memcmp(&by_rank[0], &mine, sizeof(mine)) && by_rank[1].figures.own_rows == 5121u);
    assert(ds4_rows_carry_agrees(by_rank, 2, 0, plans_said, sizeof(plans_said)));
    atomic_store(&agree_epoch_skew, 1u);
    assert(ds4_tp_agree_min_u32_carry(&tp, &agreed_rows, &mine, by_rank, sizeof(mine)));
    assert(!ds4_rows_carry_agrees(by_rank, 2, 0, plans_said, sizeof(plans_said)) &&
           strstr(plans_said, "epoch 4") && strstr(plans_said, "epoch 5"));
    assert(!ds4_tp_agree_min_u32_carry(&tp, &agreed_rows, &mine, by_rank, DS4_TP_AGREE_CARRY_MAX + 1u));
    atomic_store(&agree_carried, 0u);
    atomic_store(&agree_value_cut, 0u);
    atomic_store(&agree_epoch_skew, 0u);
    tp.world = 0;

    const unsigned polls[] = {1, 7, 64};
    for (unsigned p = 0; p < 3; p++) {
        for (unsigned depth = 64; depth <= 1024; depth *= 4) {
            f = (fake_rdma){.expected = out, .expected_bytes = bytes,
                .poll_batch = polls[p]};
            tp.rdma.send_depth = depth;
            memset(in, 0, bytes);
            assert(tp_rdma_big_gate_exchange(&tp, out, in, bytes));
            assert(f.dr == f.nr && f.ds == f.ns && !f.unsignaled);
            assert(!memcmp(out, in, bytes));
        }
    }
    for (unsigned fault = 1; fault <= 4; fault++) {
        f = (fake_rdma){.expected = out, .expected_bytes = bytes,
            .poll_batch = 7, .fault = fault};
        assert(!tp_rdma_big_gate_exchange(&tp, out, in, bytes));
    }

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
        .required_decode_barriers = 1};
    tp.gates_per_token = 120; tp.gate_slot_step = 1;
    assert(tp_rdma_gate_exchange(&tp, 0, 0, 1));
    assert(atomic_load(&decode_barriers) == 1u);
    assert(!tp.rdma.send_outstanding);
    assert(f.ns == 2 && f.ds == 2 && !f.unsignaled);
    f.recv_delay_sec = 0.8;
    tp.gate_timeout_ms = 750;
    assert(tp_rdma_gate_exchange(&tp, 0, 1, 2));
    assert(!tp.rdma.send_outstanding);
    tp.gate_timeout_ms = 1000;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    tp.rdma.last_gate_seq = 1;
    for (uint64_t seq = 2; seq < 2 + DS4_TP_RDMA_RECV_WINDOW; seq++)
        assert(tp_rdma_post_gate_recv(&tp, seq));
    assert(tp_rdma_drain_decode_window(&tp));
    assert(!tp.rdma.recv_window_active && f.ds == f.ns && !f.unsignaled);

    tp.rank = 1; tp.self_rank = 1; tp.peer_rank = 2; tp.has_select = tp_layout_has_select(&tp);
    assert(tp.has_select);
    assert(!tp_link_carries(&tp, DS4_TP_GATE_SELECT));
    assert(tp_link_carries(&tp, DS4_TP_GATE_ATTN));
    assert(tp_next_carried(&tp, 2) == 2);
    assert(tp_next_carried(&tp, 3) == 4);
    {
        const uint32_t slots[3] = { ds4_tp_batch_slot(0, DS4_TP_GATE_ATTN),
                                    ds4_tp_batch_slot(0, DS4_TP_GATE_SELECT),
                                    ds4_tp_batch_slot(0, DS4_TP_GATE_FFN) };
        uint32_t kept = 0;
        for (uint32_t i = 0; i < 3; i++)
            if (tp_link_carries(&tp, slots[i] % DS4_TP_GATES_PER_LAYER)) kept++;
        assert(kept == 2);
    }

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    tp.rdma.last_gate_seq = 1;
    {
        uint64_t s = 1;
        for (uint32_t k = 0; k < DS4_TP_RDMA_RECV_WINDOW; k++) {
            s = tp_next_carried(&tp, s + 1u);
            assert(s % 3u != 0u);
            assert(tp_rdma_post_gate_recv(&tp, s));
        }
        assert(s == 25);
        assert(f.nr == DS4_TP_RDMA_RECV_WINDOW *
                       (uint32_t)((tp.vec_bytes + DS4_TP_RDMA_MAX_MSG - 1u) / DS4_TP_RDMA_MAX_MSG));
    }
    assert(tp_rdma_drain_decode_window(&tp));
    assert(!tp.rdma.recv_window_active && f.ds == f.ns && !f.unsignaled);
    tp.rank = 0; tp.self_rank = 0; tp.peer_rank = 0;
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    free(tp.rdma.win_sge); free(tp.rdma.win_rwr); free(tp.rdma.win_swr);
    tp.rdma.win_sge = NULL; tp.rdma.win_rwr = NULL; tp.rdma.win_swr = NULL;
    tp.rdma_active = true;
    const uint32_t one_gate = 0;
    assert(ds4_tp_batch_block_begin(&tp, 8, &one_gate, 1, DS4_TP_BLOCK_WHOLE_ROWS));
    const uint64_t gate_timeout_ms = tp.gate_timeout_ms;
    tp.gate_timeout_ms = 50;
    f.recv_delay_sec = 0.2;
    assert(tp_rdma_block_gate_exchange_rows(&tp, 0, 0, 8));
    assert(!tp.rdma.send_outstanding);
    assert(f.dr == f.nr && f.nr == 16u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !ds4_tp_failed(&tp));
    tp.gate_timeout_ms = gate_timeout_ms;
    assert(f.ns == 16 && f.ds == 16 && !f.unsignaled);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    const uint32_t two_gates[2] = { 2, 3 };
    assert(ds4_tp_batch_block_begin(&tp, 8, two_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, 3, 0, 8));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 2, 0, 8));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 3, 0, 8));
    assert(ds4_tp_batch_block_end(&tp));
    assert(f.ns == 32 && f.ds == 32 && !f.unsignaled);
    assert(ds4_tp_slab_batch_out_offset(&tp, 3) - ds4_tp_slab_batch_out_offset(&tp, 2) ==
           (uint64_t)DS4_TP_BATCH_MAX_ROWS * tp.vec_bytes);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    atomic_store(&verify_rows_skew, 1u);
    assert(!tp_batch_block_begin_rdma(&tp, 3, two_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_active);
    atomic_store(&verify_rows_skew, 0u);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    assert(tp_batch_block_begin_rdma(&tp, 3, two_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 2, 0, 3));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 3, 0, 3));
    assert(ds4_tp_batch_block_end(&tp));

    unsetenv("DS4_TP_RDMA_GATE_MSG");
    assert(tp_gate_msg_wanted() == 262144u);
    setenv("DS4_TP_RDMA_GATE_MSG", "16384", 1);
    assert(tp_gate_msg_wanted() == 16384u);
    setenv("DS4_TP_RDMA_GATE_MSG", "4096", 1);
    assert(tp_gate_msg_wanted() == 16384u);
    setenv("DS4_TP_RDMA_GATE_MSG", "70000", 1);
    assert(tp_gate_msg_wanted() == 69632u);
    setenv("DS4_TP_RDMA_GATE_MSG", "1048576", 1);
    assert(tp_gate_msg_wanted() == 262144u);
    setenv("DS4_TP_RDMA_GATE_MSG", "0", 1);
    assert(tp_gate_msg_wanted() == 0u);
    unsetenv("DS4_TP_RDMA_GATE_MSG");
    assert(tp_msg_agreed(262144u, 0u) == DS4_TP_RDMA_MAX_MSG);
    assert(tp_msg_agreed(0u, 262144u) == DS4_TP_RDMA_MAX_MSG);
    assert(tp_msg_agreed(262144u, 16384u) == 16384u);
    assert(tp_msg_agreed(65536u, 262144u) == 65536u);

    tp.gate_msg = tp_msg_agreed(tp_gate_msg_wanted(), tp_gate_msg_wanted());
    assert(tp.gate_msg == 262144u && tp.vec_bytes > DS4_TP_RDMA_MAX_MSG);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
        .required_decode_barriers = 2};
    assert(tp_rdma_gate_exchange(&tp, 0, 1, 2));
    assert(atomic_load(&decode_barriers) == 2u);
    assert(f.nr == DS4_TP_RDMA_RECV_WINDOW + 1u && f.ns == 1u && !tp.rdma.send_outstanding);
    assert(f.send_len[0] == tp.vec_bytes &&
           f.send_addr[0] == (uintptr_t)(tp.slab + ds4_tp_slab_out_offset(&tp, 0, 1)));
    for (unsigned i = 0; i < f.nr; i++) assert(f.recv[i].byte_len == tp.vec_bytes);
    assert(!memcmp(tp.slab + ds4_tp_slab_in_offset(&tp, 0, 1), out, tp.vec_bytes));
    assert(f.ds == 1u && !f.unsignaled);
    drain_window(&tp, &f, out, bytes, 2, 1);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
        .required_decode_barriers = 3};
    assert(tp_rdma_link_gate_send(&tp, 0, 2, 3));
    assert(tp_rdma_link_gate_wait(&tp, 0, 2, 3));
    assert(atomic_load(&decode_barriers) == 3u);
    assert(!tp.rdma.send_outstanding);
    assert(f.nr == DS4_TP_RDMA_RECV_WINDOW + 1u && f.ns == 1u && f.send_len[0] == tp.vec_bytes);
    drain_window(&tp, &f, out, bytes, 3, 1);

    tp.gate_msg = tp_msg_agreed(tp_gate_msg_wanted(), 0u);
    assert(tp.gate_msg == DS4_TP_RDMA_MAX_MSG);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
        .required_decode_barriers = 4};
    assert(tp_rdma_gate_exchange(&tp, 1, 0, 4));
    assert(f.nr == 2u * (DS4_TP_RDMA_RECV_WINDOW + 1u) && f.ns == 2u);
    assert(!tp.rdma.send_outstanding);
    assert(f.send_len[0] == DS4_TP_RDMA_MAX_MSG &&
           f.send_len[1] == tp.vec_bytes - DS4_TP_RDMA_MAX_MSG);
    drain_window(&tp, &f, out, bytes, 4, 2);
    check_block(&tp, &f, out, bytes, 8, DS4_TP_BLOCK_WHOLE_ROWS, false, 16u);
    check_block(&tp, &f, out, bytes, 8, DS4_TP_BLOCK_WHOLE_ROWS, true, 16u);
    check_block(&tp, &f, out, bytes, 1, DS4_TP_BLOCK_WHOLE_ROWS, false, 2u);

    tp.gate_msg = 262144u;
    for (uint32_t rows = 1; rows <= DS4_TP_BATCH_MAX_ROWS; rows++) {
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_WHOLE_ROWS, false, 1u);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_WHOLE_ROWS, true, 1u);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_ROW_RANGES, false, rows * 2u);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_ROW_RANGES, true, rows * 2u);
    }
    tp.gate_msg = 65536u;
    check_block(&tp, &f, out, bytes, 3, DS4_TP_BLOCK_WHOLE_ROWS, false, 1u);
    check_block(&tp, &f, out, bytes, 4, DS4_TP_BLOCK_WHOLE_ROWS, false, 8u);

    tp.gate_msg = 262144u;
    const uint32_t whole_gates[2] = { 7, 8 };
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    assert(tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, 7, 0, 4));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, 7, 4, 4));
    assert(f.ns == 0u);
    assert(tp_rdma_block_gate_exchange_rows(&tp, 7, 0, 8));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 8, 0, 8));
    assert(ds4_tp_batch_block_end(&tp));
    assert(f.ns == 2u && f.ds == 2u && !f.unsignaled);

    for (uint32_t rows = 2; rows <= 8; rows++) {
        f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
        assert(tp_batch_block_begin_rdma(&tp, rows, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(tp_rdma_block_gate_exchange_rows(&tp, 7, 0, rows));
        assert(!ds4_tp_batch_block_end(&tp) && ds4_tp_failed(&tp) && !tp.rdma.block_active);
        while (tp.rdma.send_outstanding) assert(tp_rdma_drain_cq(&tp));
        assert(f.nr == 2u && f.ns == 1u);
        atomic_store(&tp.failed, false);
    }

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    atomic_store(&verify_msgs_skew, 1u);
    assert(!tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_active && f.ns == 0u);
    atomic_store(&verify_msgs_skew, 0u);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    tp.rdma.recv_depth = 32;
    assert(!tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_ROW_RANGES));
    assert(!tp.rdma.block_active && f.nr == 0u);
    tp.rdma.recv_depth = 1024;
    tp.rdma.send_depth = 32;
    assert(tp_batch_block_begin_rdma(&tp, 8, whole_gates, 1, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, 7, 0, 8));
    assert(f.ns == 0u);
    tp.rdma.block_active = false;
    tp.rdma.send_depth = 1024;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    ds4_tp_set_split_epoch(&tp, 3u);
    assert(tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 7, 0, 8));
    assert(tp_rdma_block_gate_exchange_rows(&tp, 8, 0, 8));
    assert(ds4_tp_batch_block_end(&tp) && !ds4_tp_failed(&tp));
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
    atomic_store(&split_epoch_skew, 1u);
    assert(!tp_batch_block_begin_rdma(&tp, 8, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_active && f.ns == 0u && ds4_tp_failed(&tp));
    atomic_store(&tp.failed, false);
    assert(!tp_rdma_decode_window_barrier(&tp) && ds4_tp_failed(&tp));
    atomic_store(&tp.failed, false);
    atomic_store(&split_epoch_skew, 0u);
    assert(tp_rdma_decode_window_barrier(&tp) && !ds4_tp_failed(&tp));
    ds4_tp_set_split_epoch(&tp, 0u);
    check_compact_rdma(&tp, &f, out, in, bytes, &qp, &cq);

    shutdown(fd[0], SHUT_RDWR);
    assert(pthread_join(echo, NULL) == 0);
    close(fd[0]); close(fd[1]);
    pthread_mutex_destroy(&tp.rdma.post_lock);
    free(tp.rdma.win_sge); free(tp.rdma.win_rwr); free(tp.rdma.win_swr);
    free(tp.slab); free(in); free(out);
    puts("RDMA per-message completion accounting, bulk/decode/drain/late verify receive, one message a gate at "
         "rows 1-8, row ranges, a 16,384 peer in chunks, and a verify window closed before this rank "
         "sent its last gate refused though the peer's gates all arrived: PASS");
}

static void check_select_on_schedule(void) {
    const struct { ds4_tp_sched_kind kind; uint32_t world; } at[] = {
        {DS4_TP_SCHED_RING, 3}, {DS4_TP_SCHED_CUBE, 4}, {DS4_TP_SCHED_HEADS, 5},
    };
    for (size_t i = 0; i < sizeof(at) / sizeof(at[0]); i++)
        assert(tp_select_world(at[i].world, at[i].kind, true));
    puts("RDMA links under the ring (3 ranks), cube (4) and heads (5) schedules: a select gate goes from rank 0 "
         "over the schedule's sockets, every rank holding rank 0's payload bit for bit: PASS");
}

static char fake_open_dev_storage[256];
static struct ibv_device *fake_open_dev_list[2];
static struct ibv_context fake_open_ctx;
static int fake_open_pd_token;
static struct ibv_cq fake_open_cq;
static struct ibv_qp fake_open_qp;
static bool fake_open_fail_pd;

static struct ibv_device **fake_open_get_device_list(int *num) {
    fake_open_dev_list[0] = (struct ibv_device *)fake_open_dev_storage;
    fake_open_dev_list[1] = NULL;
    if (num) *num = 1;
    return fake_open_dev_list;
}
static void fake_open_free_device_list(struct ibv_device **list) { (void)list; }
static const char *fake_open_get_device_name(struct ibv_device *dev) {
    (void)dev;
    return "rdma_en5";
}
static struct ibv_context *fake_open_device(struct ibv_device *dev) {
    memset(&fake_open_ctx, 0, sizeof(fake_open_ctx));
    fake_open_ctx.device = dev;
    return &fake_open_ctx;
}
static int fake_open_close_device(struct ibv_context *ctx) { (void)ctx; return 0; }
static int fake_open_query_port(struct ibv_context *ctx, uint8_t port, struct ibv_port_attr *pa) {
    (void)ctx; (void)port;
    memset(pa, 0, sizeof(*pa));
    pa->state = IBV_PORT_ACTIVE;
    pa->gid_tbl_len = 3;
    pa->link_layer = IBV_LINK_LAYER_THUNDERBOLT;
    pa->active_width = 16;
    pa->active_speed = 1;
    return 0;
}
static int fake_open_query_gid(struct ibv_context *ctx, uint8_t port, int idx, union ibv_gid *gid) {
    (void)ctx; (void)port;
    memset(gid, 0, sizeof(*gid));
    if (idx != 2) return 0;
    gid->raw[10] = gid->raw[11] = 0xff;
    gid->raw[12] = 169; gid->raw[13] = 254; gid->raw[14] = 99; gid->raw[15] = 83;
    return 0;
}
static struct ibv_pd *fake_open_alloc_pd(struct ibv_context *ctx) {
    (void)ctx;
    return fake_open_fail_pd ? NULL : (struct ibv_pd *)&fake_open_pd_token;
}
static struct ibv_cq *fake_open_create_cq(struct ibv_context *ctx, int cqe, void *c,
                                          struct ibv_comp_channel *ch, int cv) {
    (void)ctx; (void)cqe; (void)c; (void)ch; (void)cv;
    memset(&fake_open_cq, 0, sizeof(fake_open_cq));
    return &fake_open_cq;
}
static struct ibv_qp *fake_open_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *attr) {
    (void)pd; (void)attr;
    memset(&fake_open_qp, 0, sizeof(fake_open_qp));
    return &fake_open_qp;
}

static size_t read_status_drain(int fd, char *buf, size_t cap) {
    size_t got = 0;
    uint8_t hdr[4];
    for (;;) {
        size_t h = 0;
        while (h < 4) {
            ssize_t n = read(fd, hdr + h, 4 - h);
            if (n <= 0) {
                assert(h == 0);
                buf[got] = '\0';
                return got;
            }
            h += (size_t)n;
        }
        const uint32_t len = ((uint32_t)hdr[0] << 24) | ((uint32_t)hdr[1] << 16) |
                             ((uint32_t)hdr[2] << 8) | (uint32_t)hdr[3];
        assert(got + len + 2 <= cap);
        size_t body = 0;
        while (body < len) {
            ssize_t n = read(fd, buf + got + body, len - body);
            assert(n > 0);
            body += (size_t)n;
        }
        got += len;
        buf[got++] = '\n';
    }
}

static void init_fake_open_tp(ds4_tp *tp, uint32_t peer_addr) {
    memset(tp, 0, sizeof(*tp));
    tp->control_fd = -1;
    tp->self_rank = 0;
    tp->peer_rank = 1;
    tp->peer_rdma_addr = peer_addr;
    tp->opt.rdma_device = "rdma_en5";
    tp->rdma.api.get_device_list = fake_open_get_device_list;
    tp->rdma.api.free_device_list = fake_open_free_device_list;
    tp->rdma.api.get_device_name = fake_open_get_device_name;
    tp->rdma.api.open_device = fake_open_device;
    tp->rdma.api.close_device = fake_open_close_device;
    tp->rdma.api.query_port = fake_open_query_port;
    tp->rdma.api.query_gid = fake_open_query_gid;
    tp->rdma.api.alloc_pd = fake_open_alloc_pd;
    tp->rdma.api.create_cq = fake_open_create_cq;
    tp->rdma.api.create_qp = fake_open_create_qp;
}

static void check_cable0_status(void) {
    int sv[2];
    char err[256] = "", got[4096];
    ds4_tp tp;
    uint32_t peer_ip = 0;
    assert(inet_pton(AF_INET, "169.254.30.245", &peer_ip) == 1);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    ds4_status_attach(sv[0], DS4_STATUS_KIND_TP_LEADER);
    fake_open_fail_pd = false;
    init_fake_open_tp(&tp, peer_ip);
    assert(tp_rdma_open(&tp, err, sizeof(err)) == 1);
    assert(tp.n_cables == 1 && tp.cable_orig_idx[0] == 0);
    if (tp.rdma.post_lock_ready) pthread_mutex_destroy(&tp.rdma.post_lock);
    ds4_status_close();
    read_status_drain(sv[1], got, sizeof(got));
    close(sv[1]);
    assert(strstr(got, "\"t\":\"link\",\"shape\":\"cable\",\"rank\":0,\"peerRank\":1,\"cable\":0,"
                       "\"device\":\"rdma_en5\",\"mine\":\"169.254.99.83\",\"peer\":\"169.254.30.245\"") != NULL);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    ds4_status_attach(sv[0], DS4_STATUS_KIND_TP_LEADER);
    fake_open_fail_pd = false;
    init_fake_open_tp(&tp, 0u);
    assert(tp_rdma_open(&tp, err, sizeof(err)) == 1);
    if (tp.rdma.post_lock_ready) pthread_mutex_destroy(&tp.rdma.post_lock);
    ds4_status_close();
    read_status_drain(sv[1], got, sizeof(got));
    close(sv[1]);
    assert(strstr(got, "\"t\":\"link\",\"shape\":\"cable\",\"rank\":0,\"peerRank\":1,\"cable\":0,"
                       "\"device\":\"rdma_en5\",\"mine\":\"169.254.99.83\",\"peer\":\"\"") != NULL);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    ds4_status_attach(sv[0], DS4_STATUS_KIND_TP_LEADER);
    fake_open_fail_pd = true;
    init_fake_open_tp(&tp, peer_ip);
    assert(tp_rdma_open(&tp, err, sizeof(err)) == 0);
    ds4_status_close();
    read_status_drain(sv[1], got, sizeof(got));
    close(sv[1]);
    assert(strstr(got, "\"shape\":\"cable\"") == NULL);
    fake_open_fail_pd = false;
    puts("RDMA cable 0 status frame emitted on open (with/without peer addr) and omitted on queue setup failure: PASS");
}
#endif

int main(void) {
#ifdef DS4_TP_HAVE_VERBS
#ifdef __linux__
    check_gid();
#endif
    check_rdma();
    check_select_on_schedule();
    check_cable0_status();
#else
    puts("SKIP: RDMA completion tests require verbs headers");
#endif
    return 0;
}
