#include "../ds4_tp.c"
#include "core/ds4_core_rows_follow.h"
#include <assert.h>
#include <sys/wait.h>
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

static atomic_uint verify_rows_skew, verify_msgs_skew, verify_barriers, agree_carried,
    agree_value_cut, agree_epoch_skew, split_epoch_skew, batch_barriers, batch_bytes_skew,
    batch_headers_seen;
static bool fake_fail_recv, fake_fail_send, fake_fail_reg_mr;
static unsigned fake_dereg_count;

static struct ibv_pd *fake_batch_pd(void) {
    static int dummy_pd;
    return (struct ibv_pd *)&dummy_pd;
}

static struct ibv_mr fake_batch_stage_mr = {.lkey = 7, .rkey = 7};

static struct ibv_mr *fake_batch_reg_mr(struct ibv_pd *pd, void *addr, size_t len, int access) {
    (void)pd; (void)addr; (void)len; (void)access;
    if (fake_fail_reg_mr) return NULL;
    return &fake_batch_stage_mr;
}

static int fake_batch_dereg_mr(struct ibv_mr *mr) {
    if (mr == &fake_batch_stage_mr) fake_dereg_count++;
    return 0;
}

static int fake_fail_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                               struct ibv_recv_wr **bad) {
    if (fake_fail_recv) {
        if (bad) *bad = wr;
        errno = ENOMEM;
        return ENOMEM;
    }
    return fake_recv(qp, wr, bad);
}

static int fake_fail_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr,
                               struct ibv_send_wr **bad) {
    if (fake_fail_send) {
        if (bad) *bad = wr;
        errno = EIO;
        return EIO;
    }
    return fake_send(qp, wr, bad);
}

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
            else if (rows_form == DS4_TP_BLOCK_WHOLE_ROWS && tp_gate_msg(tp) > DS4_TP_RDMA_MAX_MSG)
                assert(len <= tp_gate_msg(tp));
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
            const uint64_t step = form == DS4_TP_BLOCK_WHOLE_ROWS ? tp_gate_msg(tp) : row_bytes;
            uint64_t at = 0;
            for (unsigned i = 0; i < n; i++) {
                const uint64_t left = 2u * row_bytes - at;
                const uint64_t expect = left > step ? step : left;
                assert(f->send_addr[next + i] == base + at);
                assert(f->send_len[next + i] == expect);
                at += expect;
            }
            assert(at == 2u * row_bytes);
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
        const uint32_t whole_msgs =
            (uint32_t)(((uint64_t)rows * tp.vec_bytes + tp.gate_msg - 1u) / tp.gate_msg);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_WHOLE_ROWS, false, whole_msgs);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_WHOLE_ROWS, true, whole_msgs);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_ROW_RANGES, false, rows * 2u);
        check_block(&tp, &f, out, bytes, rows, DS4_TP_BLOCK_ROW_RANGES, true, rows * 2u);
    }
    tp.gate_msg = 65536u;
    check_block(&tp, &f, out, bytes, 3, DS4_TP_BLOCK_WHOLE_ROWS, false, 1u);
    check_block(&tp, &f, out, bytes, 4, DS4_TP_BLOCK_WHOLE_ROWS, false, 2u);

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

    for (uint32_t rows = 2; rows <= DS4_TP_BATCH_MAX_ROWS; rows++) {
        const uint32_t whole_msgs =
            (uint32_t)(((uint64_t)rows * tp.vec_bytes + tp.gate_msg - 1u) / tp.gate_msg);
        f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1};
        assert(tp_batch_block_begin_rdma(&tp, rows, whole_gates, 2, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(tp_rdma_block_gate_exchange_rows(&tp, 7, 0, rows));
        assert(!ds4_tp_batch_block_end(&tp) && ds4_tp_failed(&tp) && !tp.rdma.block_active);
        while (tp.rdma.send_outstanding) assert(tp_rdma_drain_cq(&tp));
        assert(f.nr == 2u * whole_msgs && f.ns == whole_msgs);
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
    puts("RDMA per-message completion accounting, bulk/decode/drain/late verify receive, whole-row gates at "
         "rows 1-16, row ranges, a 16,384 peer in chunks, and a verify window closed before this rank "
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

static struct ibv_mr fake_ergo_mr = {.lkey = 1, .rkey = 1};

static struct ibv_mr *fake_ergo_reg_mr(struct ibv_pd *pd, void *addr, size_t len, int access) {
    (void)pd; (void)addr; (void)len; (void)access;
    return &fake_ergo_mr;
}

static int fake_ergo_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int mask) {
    (void)qp; (void)attr; (void)mask;
    return 0;
}

static void *echo_rdma_handshake(void *arg) {
    int fd = *(int *)arg;
    uint32_t type = 0, bytes = 0;
    while (tp_read_frame_header(fd, &type, &bytes)) {
        uint8_t buf[256];
        assert(bytes <= sizeof(buf));
        if (bytes > 0) assert(tp_read_full(fd, buf, bytes));
        assert(tp_send_frame(fd, type, bytes ? buf : NULL, bytes));
    }
    return NULL;
}

static void check_ergo_dual_ffn_rdma(void) {
    const uint64_t bytes = 2u * 1024u * 1024u;
    uint8_t *out = malloc(bytes);
    assert(out);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 29u + (i >> 7));

    int hs_fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, hs_fd) == 0);
    pthread_t hs_thread;
    assert(pthread_create(&hs_thread, NULL, echo_rdma_handshake, &hs_fd[1]) == 0);

    setenv("DS4_TP_DISABLE_RDMA_WARMUP", "1", 1);
    struct ibv_qp hs_qp = {.qp_num = 7};
    ds4_tp hs_tp = {0};
    hs_tp.control_fd = hs_fd[0];
    hs_tp.vec_bytes = 8192u * sizeof(float);
    hs_tp.ffn_bytes = 2u * 8192u * sizeof(float);
    hs_tp.slab = out;
    hs_tp.slab_bytes = bytes;
    hs_tp.rdma.qp = &hs_qp;
    hs_tp.rdma.port.active_mtu = IBV_MTU_4096;
    hs_tp.rdma.port.link_layer = IBV_LINK_LAYER_THUNDERBOLT;
    hs_tp.rdma.api.reg_mr = fake_ergo_reg_mr;
    hs_tp.rdma.api.modify_qp = fake_ergo_modify_qp;
    char err[256] = "";
    assert(tp_rdma_register_and_exchange(&hs_tp, &hs_tp.rdma, err, sizeof(err)) == 1);

    hs_tp.ffn_bytes = 4u * DS4_TP_RDMA_MAX_MSG + 4u;
    err[0] = '\0';
    assert(tp_rdma_register_and_exchange(&hs_tp, &hs_tp.rdma, err, sizeof(err)) == 0);
    assert(strstr(err, "exceeds four times") != NULL);
    unsetenv("DS4_TP_DISABLE_RDMA_WARMUP");

    shutdown(hs_fd[0], SHUT_RDWR);
    assert(pthread_join(hs_thread, NULL) == 0);
    close(hs_fd[0]);
    close(hs_fd[1]);

    fake_rdma f = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_context ctx = {.ops = {.post_recv = fake_recv, .post_send = fake_send, .poll_cq = fake_poll}};
    struct ibv_qp qp = {.context = &ctx, .qp_context = &f};
    struct ibv_cq cq = {.context = &ctx, .cq_context = &f};
    ds4_tp tp = {
        .n_layer = 4, .n_slots = 12, .vec_bytes = 8192u * sizeof(float),
        .ffn_bytes = 2u * 8192u * sizeof(float), .gate_timeout_ms = 1000,
        .gates_per_token = 12, .gate_slot_step = 1,
    };
    tp_slab_layout(&tp);
    tp.slab = calloc(1, tp.slab_bytes);
    assert(tp.slab);
    tp.rdma.qp = &qp; tp.rdma.cq = &cq; tp.rdma.mr = &fake_ergo_mr;
    tp.rdma.recv_depth = tp.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&tp.rdma.post_lock, NULL) == 0);
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    tp.control_fd = tp.data_fd = fd[0];
    assert(tp_socket_set_gate_timeout(fd[0], 1000));
    pthread_t echo;
    assert(pthread_create(&echo, NULL, echo_barriers, &fd[1]) == 0);

    const uint32_t gate_msgs[2] = { 262144u, DS4_TP_RDMA_MAX_MSG };
    for (unsigned m = 0; m < 2; m++) {
        tp.gate_msg = gate_msgs[m];
        tp.rdma.recv_done = tp.rdma.last_gate_seq = 0;
        f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        assert(tp_rdma_gate_exchange(&tp, 0, DS4_TP_GATE_ATTN, 1));
        assert(tp_rdma_gate_exchange(&tp, 0, DS4_TP_GATE_FFN, 2));
        if (m == 0) {
            assert(f.ns == 2u && f.send_len[0] == 32768u && f.send_len[1] == 65536u);
        } else {
            assert(f.ns == 6u);
            for (unsigned i = 0; i < 6u; i++) assert(f.send_len[i] == DS4_TP_RDMA_MAX_MSG);
        }
        assert(tp_rdma_drain_decode_window(&tp));
        assert(f.ns == f.nr && f.dr == f.nr && f.ds == f.ns);
        for (unsigned i = 0; i < f.ns; i++) assert(f.send_len[i] == f.recv[i].byte_len);
    }

    tp.gate_msg = 262144u;
    const uint32_t slots[2] = { DS4_TP_GATE_ATTN, DS4_TP_GATE_FFN };
    const uint32_t rows_list[3] = { 4u, 8u, 16u };
    for (unsigned r = 0; r < 3; r++) {
        const uint32_t rows = rows_list[r];
        memset(tp.slab, 0, tp.slab_bytes);
        f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        assert(tp_batch_block_begin_rdma(&tp, rows, slots, 2, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(tp_rdma_block_gate_exchange_rows(&tp, DS4_TP_GATE_ATTN, 0, rows));
        assert(tp_rdma_block_gate_exchange_rows(&tp, DS4_TP_GATE_FFN, 0, rows));
        assert(ds4_tp_batch_block_end(&tp));
        const unsigned expect_msgs = rows == 4u ? 2u : rows == 8u ? 3u : 6u;
        assert(f.nr == expect_msgs && f.ns == expect_msgs && f.dr == expect_msgs && f.ds == expect_msgs);
        if (rows >= 8u) {
            for (unsigned i = 0; i < expect_msgs; i++) assert(f.send_len[i] == 262144u);
        }
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, DS4_TP_GATE_ATTN),
                      out, (size_t)((uint64_t)rows * tp.vec_bytes)) == 0);
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, DS4_TP_GATE_FFN),
                      out + (uint64_t)rows * tp.vec_bytes,
                      (size_t)((uint64_t)rows * tp.ffn_bytes)) == 0);
    }

    shutdown(fd[0], SHUT_RDWR);
    assert(pthread_join(echo, NULL) == 0);
    close(fd[0]); close(fd[1]);
    pthread_mutex_destroy(&tp.rdma.post_lock);
    free(tp.rdma.block_slots);
    free(tp.rdma.win_sge); free(tp.rdma.win_rwr); free(tp.rdma.win_swr);
    free(tp.slab);
    free(out);
    puts("Ergo 65536-byte dual-FFN RDMA handshake, 1- and 4-message decode/drain, and verify blocks (rows 4, 8, 16): PASS");
}

static void *echo_batch_headers_and_barriers(void *arg) {
    int fd = *(int *)arg;
    uint8_t b0;
    while (read(fd, &b0, 1) == 1) {
        if (b0 == (uint8_t)(DS4_TP_BATCH_MAGIC & 0xffu)) {
            ds4_tp_gate_header h;
            uint8_t *p = (uint8_t *)&h;
            p[0] = b0;
            echo_read(fd, p + 1, sizeof(h) - 1);
            assert(h.magic == DS4_TP_BATCH_MAGIC);
            atomic_fetch_add(&batch_headers_seen, 1u);
            assert(write(fd, &h, sizeof(h)) == (ssize_t)sizeof(h));
            continue;
        }
        assert(write(fd, &b0, 1) == 1);
        if (b0 == 0xD1u) {
            uint32_t epoch = 0;
            echo_read(fd, &epoch, sizeof(epoch));
            assert(write(fd, &epoch, sizeof(epoch)) == (ssize_t)sizeof(epoch));
        } else if (b0 == 0xB5u) {
            uint32_t shape[6];
            atomic_fetch_add(&verify_barriers, 1u);
            echo_read(fd, shape, sizeof(shape));
            shape[4] += atomic_load(&verify_msgs_skew);
            shape[5] += atomic_load(&split_epoch_skew);
            assert(write(fd, shape, sizeof(shape)) == (ssize_t)sizeof(shape));
        } else if (b0 == 0xB6u) {
            uint32_t shape[4];
            atomic_fetch_add(&batch_barriers, 1u);
            echo_read(fd, shape, sizeof(shape));
            shape[0] += atomic_load(&batch_bytes_skew);
            shape[3] += atomic_load(&split_epoch_skew);
            assert(write(fd, shape, sizeof(shape)) == (ssize_t)sizeof(shape));
        }
    }
    return NULL;
}

static void check_slot_rows_and_unblocked_warning(void) {
    const uint64_t bytes = 1024u * 1024u;
    uint8_t *out = malloc(bytes);
    assert(out);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 19u + (i >> 5));

    fake_rdma f = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_context ctx = {.ops = {.post_recv = fake_recv, .post_send = fake_send, .poll_cq = fake_poll}};
    struct ibv_qp qp = {.context = &ctx, .qp_context = &f};
    struct ibv_cq cq = {.context = &ctx, .cq_context = &f};
    ds4_tp tp = {
        .n_layer = 20, .n_slots = 60, .vec_bytes = 3072u * sizeof(float),
        .ffn_bytes = 13824u, .gate_timeout_ms = 1000,
        .gates_per_token = 60, .gate_slot_step = 1, .world = 2, .rdma_active = true, .gate_msg = 262144u,
    };
    tp_slab_layout(&tp);
    tp.slab = calloc(1, tp.slab_bytes);
    assert(tp.slab);
    tp.rdma.qp = &qp; tp.rdma.cq = &cq; tp.rdma.mr = &fake_ergo_mr;
    tp.rdma.recv_depth = tp.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&tp.rdma.post_lock, NULL) == 0);
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    tp.control_fd = tp.data_fd = fd[0];
    assert(tp_socket_set_gate_timeout(fd[0], 1000));
    pthread_t echo;
    assert(pthread_create(&echo, NULL, echo_batch_headers_and_barriers, &fd[1]) == 0);

    const uint32_t hy4_slots[4] = {
        0u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_SELECT,
        1u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN,
        1u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_SELECT,
        2u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN,
    };
    const uint32_t hy4_rows[4] = { 5u, 8u, 5u, 8u };
    const uint32_t bad_zero[4] = { 0u, 8u, 5u, 8u };
    const uint32_t bad_high[4] = { 5u, DS4_TP_BATCH_MAX_ROWS + 1u, 5u, 8u };
    assert(!ds4_tp_batch_block_begin_slot_rows(&tp, 8u, hy4_slots, bad_zero, 4u, DS4_TP_BLOCK_WHOLE_ROWS));
    atomic_store(&tp.failed, false);
    assert(!ds4_tp_batch_block_begin_slot_rows(&tp, 8u, hy4_slots, bad_high, 4u, DS4_TP_BLOCK_WHOLE_ROWS));
    atomic_store(&tp.failed, false);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 8u, hy4_slots, hy4_rows, 4u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, hy4_slots[0], 0u, 8u));
    assert(!tp_rdma_block_gate_exchange_rows(&tp, hy4_slots[0], 0u, 4u));
    assert(f.ns == 0u);
    for (uint32_t i = 0; i < 4u; i++)
        assert(tp_rdma_block_gate_exchange_rows(&tp, hy4_slots[i], 0u, hy4_rows[i]));
    assert(ds4_tp_batch_block_end(&tp));
    assert(f.ns == 4u && f.nr == 4u && f.ds == 4u && f.dr == 4u);
    assert(f.send_len[0] == 5u * 12288u && f.recv[0].byte_len == 5u * 12288u);
    assert(f.send_len[1] == 8u * 13824u && f.recv[1].byte_len == 8u * 13824u);
    assert(f.send_len[2] == 5u * 12288u && f.recv[2].byte_len == 5u * 12288u);
    assert(f.send_len[3] == 8u * 13824u && f.recv[3].byte_len == 8u * 13824u);

    atomic_store(&verify_msgs_skew, 1u);
    assert(!ds4_tp_batch_block_begin_slot_rows(&tp, 8u, hy4_slots, hy4_rows, 4u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_active);
    atomic_store(&tp.failed, false);
    atomic_store(&verify_msgs_skew, 0u);

    fake_rdma mf0 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    fake_rdma mf1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_qp mqp0 = {.context = &ctx, .qp_context = &mf0}, mqp1 = {.context = &ctx, .qp_context = &mf1};
    struct ibv_cq mcq0 = {.context = &ctx, .cq_context = &mf0}, mcq1 = {.context = &ctx, .cq_context = &mf1};
    int mfd0[2], mfd1[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd0) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd1) == 0);
    pthread_t mecho0, mecho1;
    assert(pthread_create(&mecho0, NULL, echo_batch_headers_and_barriers, &mfd0[1]) == 0);
    assert(pthread_create(&mecho1, NULL, echo_batch_headers_and_barriers, &mfd1[1]) == 0);
    ds4_tp mesh = {
        .n_layer = 20, .n_slots = 60, .vec_bytes = 3072u * sizeof(float), .ffn_bytes = 13824u,
        .gate_timeout_ms = 1000, .world = 3, .rank = 1, .self_rank = 1, .peer_rank = 0,
        .mesh = true, .rdma_active = true, .gate_msg = 262144u, .slab = tp.slab, .slab_bytes = tp.slab_bytes,
        .control_fd = mfd0[0], .data_fd = mfd0[0],
    };
    ds4_tp link1 = mesh;
    link1.mesh = false;
    link1.peer_rank = 2;
    link1.control_fd = link1.data_fd = mfd1[0];
    tp_slab_layout(&mesh);
    tp_slab_layout(&link1);
    mesh.rdma.qp = &mqp0; mesh.rdma.cq = &mcq0; mesh.rdma.mr = &fake_ergo_mr;
    mesh.rdma.recv_depth = mesh.rdma.send_depth = 1024;
    link1.rdma.qp = &mqp1; link1.rdma.cq = &mcq1; link1.rdma.mr = &fake_ergo_mr;
    link1.rdma.recv_depth = link1.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&mesh.rdma.post_lock, NULL) == 0);
    assert(pthread_mutex_init(&link1.rdma.post_lock, NULL) == 0);
    mesh.mesh_link[2] = &link1;
    assert(ds4_tp_batch_block_begin_slot_rows(&mesh, 8u, hy4_slots, hy4_rows, 4u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(mesh.rdma.block_layers == 4u && link1.rdma.block_layers == 2u);
    assert(!tp_rdma_link_batch_send_rows(&mesh, hy4_slots[0], 8u));
    for (uint32_t i = 0; i < 4u; i++) {
        assert(tp_rdma_link_batch_send_rows(&mesh, hy4_slots[i], hy4_rows[i]));
        assert(tp_rdma_link_batch_wait_rows(&mesh, hy4_slots[i], hy4_rows[i]));
    }
    assert(!tp_rdma_link_batch_send_rows(&link1, hy4_slots[1], 5u));
    assert(tp_rdma_link_batch_send_rows(&link1, hy4_slots[1], 8u));
    assert(tp_rdma_link_batch_wait_rows(&link1, hy4_slots[1], 8u));
    assert(tp_rdma_link_batch_send_rows(&link1, hy4_slots[3], 8u));
    assert(tp_rdma_link_batch_wait_rows(&link1, hy4_slots[3], 8u));
    assert(ds4_tp_batch_block_end(&mesh));
    assert(mf0.ns == 4u && mf0.send_len[0] == 5u * 12288u && mf0.send_len[1] == 8u * 13824u);
    assert(mf1.ns == 2u && mf1.send_len[0] == 8u * 13824u && mf1.send_len[1] == 8u * 13824u);
    shutdown(mfd0[0], SHUT_RDWR); shutdown(mfd1[0], SHUT_RDWR);
    assert(pthread_join(mecho0, NULL) == 0 && pthread_join(mecho1, NULL) == 0);
    close(mfd0[0]); close(mfd0[1]); close(mfd1[0]); close(mfd1[1]);
    pthread_mutex_destroy(&mesh.rdma.post_lock);
    pthread_mutex_destroy(&link1.rdma.post_lock);
    free(mesh.rdma.block_slots); free(mesh.rdma.block_slot_rows);
    free(mesh.rdma.win_sge); free(mesh.rdma.win_rwr); free(mesh.rdma.win_swr);
    free(link1.rdma.block_slots); free(link1.rdma.block_slot_rows);
    free(link1.rdma.win_sge); free(link1.rdma.win_rwr); free(link1.rdma.win_swr);

    int errp[2];
    assert(pipe(errp) == 0);
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        close(errp[0]);
        assert(dup2(errp[1], STDERR_FILENO) >= 0);
        close(errp[1]);
        unsetenv("DS4_TP_DISABLE_VERIFY_WINDOW");
        int cfd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cfd) == 0);
        pthread_t cecho;
        assert(pthread_create(&cecho, NULL, echo_batch_headers_and_barriers, &cfd[1]) == 0);
        fake_rdma cf = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        struct ibv_qp cqp = {.context = &ctx, .qp_context = &cf};
        struct ibv_cq ccq = {.context = &ctx, .cq_context = &cf};
        ds4_tp ctp = {
            .n_layer = 20, .n_slots = 60, .vec_bytes = 3072u * sizeof(float), .ffn_bytes = 13824u,
            .gate_timeout_ms = 1000, .gates_per_token = 1u, .gate_slot_step = 1u,
            .world = 2, .rdma_active = true, .gate_msg = 262144u,
            .slab = tp.slab, .slab_bytes = tp.slab_bytes, .control_fd = cfd[0], .data_fd = cfd[0],
        };
        const uint32_t nextn_slot = 18u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN;
        ctp.gate_slot_mask[hy4_slots[1] / 64u] = UINT64_C(1) << (hy4_slots[1] % 64u);
        tp_slab_layout(&ctp);
        ctp.rdma.qp = &cqp; ctp.rdma.cq = &ccq; ctp.rdma.mr = &fake_ergo_mr;
        ctp.rdma.recv_depth = ctp.rdma.send_depth = 1024;
        assert(pthread_mutex_init(&ctp.rdma.post_lock, NULL) == 0);
        assert(ds4_tp_batch_gate_exchange_rows(&ctp, hy4_slots[1], 0u, 1u, 1u));
        assert(ds4_tp_batch_gate_exchange_rows(&ctp, nextn_slot, 0u, 2u, 2u));
        fprintf(stderr, "MARK_AFTER_EXEMPT\n");
        fflush(stderr);
        assert(ds4_tp_batch_gate_exchange_rows(&ctp, hy4_slots[1], 0u, 2u, 3u));
        fflush(stderr);
        shutdown(cfd[0], SHUT_RDWR);
        assert(pthread_join(cecho, NULL) == 0);
        _exit(0);
    }
    close(errp[1]);
    char ebuf[4096];
    size_t egot = 0;
    for (;;) {
        const ssize_t n = read(errp[0], ebuf + egot, sizeof(ebuf) - 1u - egot);
        if (n <= 0) break;
        egot += (size_t)n;
    }
    close(errp[0]);
    ebuf[egot] = '\0';
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    char *mark = strstr(ebuf, "MARK_AFTER_EXEMPT");
    assert(mark != NULL);
    *mark = '\0';
    assert(strstr(ebuf, "without an armed verify window") == NULL);
    assert(strstr(mark + 1, "without an armed verify window") != NULL);

    ds4_tp sched = { .n_slots = 150u };
    assert(tp_slot_in_decode_schedule(&sched, 0u) && tp_slot_in_decode_schedule(&sched, 149u) &&
           !tp_slot_in_decode_schedule(&sched, 150u));
    sched.gate_slot_start = 4u;
    sched.gate_slot_step = 3u;
    sched.gates_per_token = 44u;
    assert(!tp_slot_in_decode_schedule(&sched, 1u) && tp_slot_in_decode_schedule(&sched, 4u) &&
           !tp_slot_in_decode_schedule(&sched, 5u) && tp_slot_in_decode_schedule(&sched, 133u) &&
           !tp_slot_in_decode_schedule(&sched, 136u));
    sched.gate_slot_step = 0u;
    assert(tp_slot_in_decode_schedule(&sched, 4u) && !tp_slot_in_decode_schedule(&sched, 7u));
    sched.gate_slot_mask[145u / 64u] = UINT64_C(1) << (144u % 64u);
    assert(tp_slot_in_decode_schedule(&sched, 144u) && !tp_slot_in_decode_schedule(&sched, 145u) &&
           !tp_slot_in_decode_schedule(&sched, 4u));

    shutdown(fd[0], SHUT_RDWR);
    assert(pthread_join(echo, NULL) == 0);
    close(fd[0]); close(fd[1]);
    pthread_mutex_destroy(&tp.rdma.post_lock);
    free(tp.rdma.block_slots); free(tp.rdma.block_slot_rows);
    free(tp.rdma.win_sge); free(tp.rdma.win_rwr); free(tp.rdma.win_swr);
    free(tp.slab);
    free(out);
    puts("RDMA per-slot row counts (N=2 and N=3 mesh SELECT/FFN) and 1-row vs multi-row unblocked warning: PASS");
}

static void check_rolling_batch_rdma(void) {
    const uint64_t bytes = 16u * 1024u * 1024u;
    uint8_t *out = malloc(bytes);
    uint8_t *big_in = malloc(256u * 1024u);
    assert(out && big_in);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 37u + (i >> 6) + 3u);

    unsetenv("DS4_TP_RDMA_BATCH_BLOCK");
    unsetenv("DS4_TP_DISABLE_VERIFY_WINDOW");
    atomic_store(&batch_barriers, 0u);
    atomic_store(&batch_bytes_skew, 0u);
    atomic_store(&split_epoch_skew, 0u);
    atomic_store(&batch_headers_seen, 0u);
    fake_fail_recv = false;
    fake_fail_send = false;
    fake_fail_reg_mr = false;
    fake_dereg_count = 0u;

    fake_rdma f = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_context ctx = {.ops = {.post_recv = fake_fail_post_recv,
                                      .post_send = fake_fail_post_send,
                                      .poll_cq = fake_poll}};
    struct ibv_qp qp = {.context = &ctx, .qp_context = &f};
    struct ibv_cq cq = {.context = &ctx, .cq_context = &f};
    ds4_tp tp = {
        .n_layer = 16, .n_slots = 48, .vec_bytes = 4096u * sizeof(float),
        .gate_timeout_ms = 1000, .gates_per_token = 16, .gate_slot_start = 1,
        .gate_slot_step = 3, .world = 2, .rdma_active = true, .gate_msg = 262144u,
    };
    tp_slab_layout(&tp);
    tp.slab = calloc(1, tp.slab_bytes);
    assert(tp.slab);
    tp.rdma.qp = &qp; tp.rdma.cq = &cq; tp.rdma.mr = &fake_ergo_mr;
    tp.rdma.pd = fake_batch_pd();
    tp.rdma.api.reg_mr = fake_batch_reg_mr;
    tp.rdma.api.dereg_mr = fake_batch_dereg_mr;
    tp.rdma.recv_depth = tp.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&tp.rdma.post_lock, NULL) == 0);

    for (int rollback = 0; rollback <= 1; rollback++) {
        int errp[2];
        assert(pipe(errp) == 0);
        const pid_t child = fork();
        assert(child >= 0);
        if (child == 0) {
            close(errp[0]);
            assert(dup2(errp[1], STDERR_FILENO) >= 0);
            close(errp[1]);
            unsetenv("DS4_TP_DISABLE_VERIFY_WINDOW");
            if (rollback) setenv("DS4_TP_RDMA_BATCH_BLOCK", "0", 1);
            else unsetenv("DS4_TP_RDMA_BATCH_BLOCK");
            int cfd[2];
            assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cfd) == 0);
            pthread_t cecho;
            assert(pthread_create(&cecho, NULL, echo_batch_headers_and_barriers, &cfd[1]) == 0);
            fake_rdma cf = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
            struct ibv_qp cqp = {.context = &ctx, .qp_context = &cf};
            struct ibv_cq ccq = {.context = &ctx, .cq_context = &cf};
            ds4_tp ctp = {
                .n_layer = 16, .n_slots = 48, .vec_bytes = 4096u * sizeof(float),
                .gate_timeout_ms = 1000, .gates_per_token = 16, .gate_slot_start = 1,
                .gate_slot_step = 3, .world = 2, .rdma_active = true, .gate_msg = 262144u,
                .slab = tp.slab, .slab_bytes = tp.slab_bytes, .control_fd = cfd[0], .data_fd = cfd[0],
            };
            tp_slab_layout(&ctp);
            ctp.rdma.qp = &cqp; ctp.rdma.cq = &ccq; ctp.rdma.mr = &fake_ergo_mr;
            ctp.rdma.pd = fake_batch_pd();
            ctp.rdma.api.reg_mr = fake_batch_reg_mr; ctp.rdma.api.dereg_mr = fake_batch_dereg_mr;
            ctp.rdma.recv_depth = ctp.rdma.send_depth = 1024;
            assert(pthread_mutex_init(&ctp.rdma.post_lock, NULL) == 0);
            tp_set_batch_decode_active(&ctp, true);
            const uint32_t run_rows[] = { 2u, 4u, 8u, 16u, 16u };
            for (size_t i = 0; i < sizeof(run_rows) / sizeof(*run_rows); i++) {
                assert(ds4_tp_batch_gate_exchange_rows(&ctp, ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN),
                                                       0u, run_rows[i], i + 1u));
                assert(ctp.rdma.block_active == !rollback);
            }
            assert(ds4_tp_batch_block_end(&ctp));
            assert(!ctp.rdma.block_active);
            fflush(stderr);
            shutdown(cfd[0], SHUT_RDWR);
            assert(pthread_join(cecho, NULL) == 0);
            _exit(0);
        }
        close(errp[1]);
        char ebuf[4096];
        size_t egot = 0;
        for (;;) {
            const ssize_t n = read(errp[0], ebuf + egot, sizeof(ebuf) - 1u - egot);
            if (n <= 0) break;
            egot += (size_t)n;
        }
        close(errp[0]);
        ebuf[egot] = '\0';
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        if (rollback) {
            assert(strstr(ebuf, "without an armed verify window") != NULL);
            assert(strstr(ebuf, "armed a batch RDMA window") == NULL);
        } else {
            assert(strstr(ebuf, "without an armed verify window") == NULL);
            assert(strstr(ebuf, "armed a batch RDMA window") != NULL);
        }
    }

    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    tp.control_fd = tp.data_fd = fd[0];
    assert(tp_socket_set_gate_timeout(fd[0], 1000));
    pthread_t echo;
    assert(pthread_create(&echo, NULL, echo_batch_headers_and_barriers, &fd[1]) == 0);

    tp_set_batch_decode_active(&tp, true);
    const uint32_t widths[] = { 2u, 4u, 4u, 8u, 8u, 16u, 16u, 5u, 4u };
    const uint32_t expected_barriers[] = { 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 6u };
    const uint32_t step_slots[4] = {
        ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN),
        ds4_tp_batch_slot(1u, DS4_TP_GATE_ATTN),
        ds4_tp_batch_slot(1u, DS4_TP_GATE_FFN),
        ds4_tp_batch_slot(1u, DS4_TP_GATE_FFN),
    };
    uint64_t seq = 1u;
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t rows = widths[wi];
        const uint64_t gbytes = (uint64_t)rows * tp.vec_bytes;
        const bool same_width = wi > 0 && widths[wi] == widths[wi - 1];
        if (!same_width && wi == 0) {
            f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        }
        const uint64_t before_headers = atomic_load(&batch_headers_seen);
        for (uint32_t si = 0; si < 4u; si++) {
            const uint32_t slot = step_slots[si];
            const uint64_t off_before = f.offset;
            const bool was_rolling = tp.rdma.block_active && tp.rdma.block_rolling;
            const bool already_armed = was_rolling && tp.rdma.block_rolling_bytes == gbytes;
            const uint64_t expected_data_off = already_armed ? off_before - gbytes : off_before;
            const unsigned expected_nr_delta = already_armed ? 1u : 2u;
            const unsigned expected_ns_delta = (was_rolling && !already_armed) ? 2u : 1u;
            const unsigned nr_before = f.nr;
            const unsigned ns_before = f.ns;
            memset(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slot), 0, (size_t)gbytes);
            assert(ds4_tp_batch_gate_exchange_rows(&tp, slot, 0u, rows, seq++));
            assert(tp.rdma.block_active && tp.rdma.block_rolling);
            assert(tp.rdma.block_rolling_bytes == gbytes);
            assert(!tp.rdma.send_outstanding);
            assert(f.send_len[f.ns - 1u] == gbytes);
            assert(f.send_addr[f.ns - 1u] ==
                   (uintptr_t)(tp.slab + ds4_tp_slab_batch_out_offset(&tp, slot)));
            assert(f.nr == nr_before + expected_nr_delta && f.ns == ns_before + expected_ns_delta);
            assert(f.recv_at[f.nr - 1u] < f.send_at[f.ns - 1u]);
            assert(!memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slot),
                           out + expected_data_off, (size_t)gbytes));
        }
        assert(atomic_load(&batch_headers_seen) == before_headers);
        assert(atomic_load(&batch_barriers) == expected_barriers[wi]);
    }

    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && !tp.rdma.send_outstanding);
    assert(f.nr == f.ns && f.dr == f.nr && f.ds == f.ns);

    tp.gate_msg = DS4_TP_RDMA_MAX_MSG;
    const uint32_t mm_rows[2] = { 8u, 16u };
    for (unsigned mi = 0; mi < 2u; mi++) {
        const uint32_t rmm = mm_rows[mi];
        f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        for (uint32_t k = 0; k < 3u; k++) {
            const uint32_t slot = ds4_tp_batch_slot(k, DS4_TP_GATE_FFN);
            const uint64_t gbytes = (uint64_t)rmm * tp.vec_bytes;
            const uint64_t data_off = (uint64_t)k * gbytes;
            memset(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slot), 0, (size_t)gbytes);
            assert(ds4_tp_batch_gate_exchange_rows(&tp, slot, 0u, rmm, seq++));
            assert(tp.rdma.block_active && tp.rdma.block_rolling && tp.rdma.block_rolling_msgs == rmm);
            assert(!memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slot), out + data_off, (size_t)gbytes));
        }
        assert(ds4_tp_batch_block_end(&tp));
        assert(!tp.rdma.block_active && !tp.rdma.block_rolling && f.nr == f.ns && f.nr == 4u * rmm);
    }
    tp.gate_msg = 262144u;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(tp_rdma_gate_exchange(&tp, 0u, DS4_TP_GATE_FFN, 1u));
    assert(tp.rdma.recv_window_active && !tp.rdma.block_active);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN), 0u, 4u, seq++));
    assert(!tp.rdma.recv_window_active && tp.rdma.block_active && tp.rdma.block_rolling);
    assert(tp_rdma_gate_exchange(&tp, 1u, DS4_TP_GATE_FFN, 2u));
    assert(tp.rdma.recv_window_active && !tp.rdma.block_active && !tp.rdma.block_rolling);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, ds4_tp_batch_slot(2u, DS4_TP_GATE_FFN), 0u, 4u, seq++));
    assert(!tp.rdma.recv_window_active && tp.rdma.block_active && tp.rdma.block_rolling);
    const uint32_t vslots[2] = { ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN),
                                 ds4_tp_batch_slot(1u, DS4_TP_GATE_FFN) };
    assert(ds4_tp_batch_block_begin(&tp, 4u, vslots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp.rdma.block_active && !tp.rdma.block_rolling);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 4u, seq++));
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[1], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && !tp.rdma.block_rolling && tp.rdma.block_idle);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && !tp.rdma.block_idle);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 4u, seq++));
    assert(tp.rdma.block_active && tp.rdma.block_rolling);
    assert(ds4_tp_big_gate_exchange(&tp, 0u, seq++, out, big_in, 32768u));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 4u, seq++));
    assert(tp.rdma.block_active && tp.rdma.block_rolling);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 1u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 4u, seq++));
    const unsigned b_before = atomic_load(&batch_barriers);
    ds4_tp_set_split_epoch(&tp, 2u);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[1], 0u, 4u, seq++));
    assert(atomic_load(&batch_barriers) == b_before + 1u && tp.rdma.block_rolling_epoch == 2u);
    assert(ds4_tp_batch_block_end(&tp));
    ds4_tp_set_split_epoch(&tp, 0u);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
                    .keep_counts = true, .recv_delay_sec = 0.03};
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(tp.rdma.block_active && tp.rdma.block_rolling);
    assert(ds4_tp_batch_block_end(&tp));

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    atomic_store(&batch_bytes_skew, 4u);
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    atomic_store(&batch_bytes_skew, 0u);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    atomic_store(&split_epoch_skew, 1u);
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && ds4_tp_failed(&tp));
    atomic_store(&tp.failed, false);
    tp_set_batch_decode_active(&tp, true);
    atomic_store(&split_epoch_skew, 0u);

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    tp.rdma.recv_depth = 4;
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 8u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && f.nr == 0u);
    tp.rdma.recv_depth = 1024;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    fake_fail_recv = true;
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    fake_fail_recv = false;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    fake_fail_send = true;
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    fake_fail_send = false;

    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1,
                    .keep_counts = true, .fault = 3u};
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    tp.rdma.send_outstanding = 0;

    if (tp.rdma.batch_stage_mr) {
        tp.rdma.api.dereg_mr(tp.rdma.batch_stage_mr);
        tp.rdma.batch_stage_mr = NULL;
    }
    free(tp.rdma.batch_stage);
    tp.rdma.batch_stage = NULL;
    tp.rdma.batch_stage_bytes = tp.rdma.batch_stage_stride = 0;
    fake_fail_reg_mr = true;
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling &&
           !tp.rdma.batch_stage && !tp.rdma.batch_stage_mr);
    fake_fail_reg_mr = false;

    int dfd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, dfd) == 0);
    assert(tp_socket_set_gate_timeout(dfd[0], 1000));
    pthread_t decho;
    assert(pthread_create(&decho, NULL, echo_batch_headers_and_barriers, &dfd[1]) == 0);
    tp.control_fd = tp.data_fd = dfd[0];
    f = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_gate_exchange_rows(&tp, vslots[0], 0u, 2u, seq++));
    assert(tp.rdma.block_active && tp.rdma.block_rolling);
    shutdown(dfd[1], SHUT_RDWR);
    assert(pthread_join(decho, NULL) == 0);
    close(dfd[1]);
    f.recv_delay_sec = 5.0;
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, vslots[1], 0u, 2u, seq++));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);
    tp.rdma.send_outstanding = 0;
    close(dfd[0]);
    tp.control_fd = tp.data_fd = fd[0];

    fake_rdma mf0 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    fake_rdma mf1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_qp mqp0 = {.context = &ctx, .qp_context = &mf0}, mqp1 = {.context = &ctx, .qp_context = &mf1};
    struct ibv_cq mcq0 = {.context = &ctx, .cq_context = &mf0}, mcq1 = {.context = &ctx, .cq_context = &mf1};
    int mfd0[2], mfd1[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd0) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd1) == 0);
    pthread_t mecho0, mecho1;
    assert(pthread_create(&mecho0, NULL, echo_batch_headers_and_barriers, &mfd0[1]) == 0);
    assert(pthread_create(&mecho1, NULL, echo_batch_headers_and_barriers, &mfd1[1]) == 0);
    ds4_tp mesh = {
        .n_layer = 8, .n_slots = 24, .vec_bytes = 4096u * sizeof(float),
        .gate_timeout_ms = 1000, .world = 3, .rank = 1, .self_rank = 1, .peer_rank = 0,
        .mesh = true, .rdma_active = true, .gate_msg = 262144u,
        .control_fd = mfd0[0], .data_fd = mfd0[0],
    };
    tp_slab_layout(&mesh);
    mesh.slab = calloc(1, mesh.slab_bytes);
    assert(mesh.slab);
    ds4_tp link1 = mesh;
    link1.mesh = false;
    link1.peer_rank = 2;
    link1.peer_region = 1;
    link1.control_fd = link1.data_fd = mfd1[0];
    tp_slab_layout(&link1);
    mesh.rdma.qp = &mqp0; mesh.rdma.cq = &mcq0; mesh.rdma.mr = &fake_ergo_mr;
    mesh.rdma.pd = fake_batch_pd();
    mesh.rdma.api.reg_mr = fake_batch_reg_mr; mesh.rdma.api.dereg_mr = fake_batch_dereg_mr;
    mesh.rdma.recv_depth = mesh.rdma.send_depth = 1024;
    link1.rdma.qp = &mqp1; link1.rdma.cq = &mcq1; link1.rdma.mr = &fake_ergo_mr;
    link1.rdma.pd = fake_batch_pd();
    link1.rdma.api.reg_mr = fake_batch_reg_mr; link1.rdma.api.dereg_mr = fake_batch_dereg_mr;
    link1.rdma.recv_depth = link1.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&mesh.rdma.post_lock, NULL) == 0);
    assert(pthread_mutex_init(&link1.rdma.post_lock, NULL) == 0);
    mesh.mesh_link[2] = &link1;
    tp_set_batch_decode_active(&mesh, true);
    const uint64_t mh_before = atomic_load(&batch_headers_seen);
    assert(ds4_tp_batch_gate_allreduce(&mesh, ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN), 4u, 1u));
    assert(mesh.rdma.block_active && mesh.rdma.block_rolling);
    assert(link1.rdma.block_active && link1.rdma.block_rolling);
    assert(ds4_tp_batch_gate_select_rows(&mesh, ds4_tp_batch_slot(0u, DS4_TP_GATE_SELECT), 0u, 4u, 2u));
    assert(atomic_load(&batch_headers_seen) == mh_before);
    assert(mf0.ns == 2u && mf1.ns == 1u);
    assert(ds4_tp_batch_block_end(&mesh));
    assert(!mesh.rdma.block_active && !mesh.rdma.block_rolling);
    assert(!link1.rdma.block_active && !link1.rdma.block_rolling);
    assert(mf0.nr == mf0.ns && mf1.nr == mf1.ns);
    shutdown(mfd0[0], SHUT_RDWR); shutdown(mfd1[0], SHUT_RDWR);
    assert(pthread_join(mecho0, NULL) == 0 && pthread_join(mecho1, NULL) == 0);
    close(mfd0[0]); close(mfd0[1]); close(mfd1[0]); close(mfd1[1]);
    mesh.rdma.qp = NULL; mesh.rdma.mr = NULL; mesh.rdma.cq = NULL; mesh.rdma.pd = NULL;
    link1.rdma.qp = NULL; link1.rdma.mr = NULL; link1.rdma.cq = NULL; link1.rdma.pd = NULL;
    mesh.rdma.post_lock_ready = true;
    link1.rdma.post_lock_ready = true;
    const unsigned dereg_before = fake_dereg_count;
    tp_rdma_close_cable(&mesh.rdma);
    tp_rdma_close_cable(&link1.rdma);
    assert(fake_dereg_count == dereg_before + 2u && !mesh.rdma.batch_stage && !link1.rdma.batch_stage);
    free(mesh.slab);

    shutdown(fd[0], SHUT_RDWR);
    assert(pthread_join(echo, NULL) == 0);
    close(fd[0]); close(fd[1]);
    tp.rdma.qp = NULL; tp.rdma.mr = NULL; tp.rdma.cq = NULL; tp.rdma.pd = NULL;
    tp.rdma.post_lock_ready = true;
    tp_rdma_close_cable(&tp.rdma);
    free(tp.slab);
    free(big_in);
    free(out);
    puts("RDMA rolling batch block window (B=2,4,8,16, mesh, transitions, rollback, error/disconnect cleanup): PASS");
}

static void check_persist_and_striped_batch_rdma(void) {
    assert(unsetenv("DS4_TP_RDMA_PERSIST_BLOCK") == 0);
    assert(unsetenv("DS4_TP_RDMA_BATCH_STRIPE") == 0);
    assert(unsetenv("DS4_TP_RDMA_BATCH_BLOCK") == 0);
    assert(unsetenv("DS4_TP_DISABLE_VERIFY_WINDOW") == 0);

    const uint64_t bytes = 16u * 1024u * 1024u;
    uint8_t *out = malloc(bytes);
    uint8_t *big_in = malloc(128u * 1024u);
    assert(out && big_in);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 29u + (i >> 7) + 13u);

    fake_rdma f0 = {0}, f1 = {0}, f2 = {0};
    struct ibv_context ctx = {
        .ops = {
            .post_recv = fake_fail_post_recv,
            .post_send = fake_fail_post_send,
            .poll_cq = fake_poll,
        },
    };
    struct ibv_qp qp0 = {.context = &ctx, .qp_context = &f0};
    struct ibv_cq cq0 = {.context = &ctx, .cq_context = &f0};
    struct ibv_qp qp1 = {.context = &ctx, .qp_context = &f1};
    struct ibv_cq cq1 = {.context = &ctx, .cq_context = &f1};
    struct ibv_qp qp2 = {.context = &ctx, .qp_context = &f2};
    struct ibv_cq cq2 = {.context = &ctx, .cq_context = &f2};

    ds4_tp tp = {
        .n_layer = 8, .n_slots = 24, .vec_bytes = 32768u, .ffn_bytes = 65536u,
        .gate_timeout_ms = 1000, .gates_per_token = 24, .gate_slot_step = 1,
        .world = 2, .rdma_active = true, .n_cables = 1, .gate_msg = 262144u,
    };
    tp_slab_layout(&tp);
    tp.slab = calloc(1, tp.slab_bytes);
    assert(tp.slab);
    tp.rdma.qp = &qp0; tp.rdma.cq = &cq0; tp.rdma.mr = &fake_ergo_mr;
    tp.rdma.pd = fake_batch_pd();
    tp.rdma.api.reg_mr = fake_batch_reg_mr; tp.rdma.api.dereg_mr = fake_batch_dereg_mr;
    tp.rdma.recv_depth = tp.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&tp.rdma.post_lock, NULL) == 0);
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    tp.control_fd = tp.data_fd = fd[0];
    assert(tp_socket_set_gate_timeout(fd[0], 1000));
    pthread_t echo;
    assert(pthread_create(&echo, NULL, echo_batch_headers_and_barriers, &fd[1]) == 0);

    const uint32_t slots[3] = {
        0u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN,
        0u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN,
        1u * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN,
    };
    const uint32_t slot_rows_a[3] = { 4u, 4u, 4u };
    const uint32_t slot_rows_b[3] = { 3u, 4u, 3u };
    uint64_t seq = 1;

    for (unsigned poll_b = 0; poll_b < 2; poll_b++) {
        const unsigned pb = poll_b == 0 ? 1u : 16u;
        f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = pb, .keep_counts = true};
        tp_set_batch_decode_active(&tp, true);
        const uint64_t vb0 = atomic_load(&verify_barriers);
        const uint64_t bh0 = atomic_load(&batch_headers_seen);
        uint64_t expect_off = 0;
        memset(tp.slab, 0xaa, tp.slab_bytes);
        for (unsigned step = 0; step < 3; step++) {
            assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
            assert(tp.rdma.block_active && !tp.rdma.block_rolling && tp.rdma.block_persist && !tp.rdma.block_idle);
            for (unsigned g = 0; g < 3; g++) {
                const uint64_t gb = 4u * ds4_tp_gate_row_bytes(&tp, slots[g]);
                assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
                assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slots[g]), out + expect_off, (size_t)gb) == 0);
                expect_off += gb;
            }
            assert(ds4_tp_batch_block_end(&tp));
            assert(tp.rdma.block_active && tp.rdma.block_persist && tp.rdma.block_idle);
        }
        assert(atomic_load(&verify_barriers) == vb0 + 1u);
        assert(atomic_load(&batch_headers_seen) == bh0);

        tp_set_batch_decode_active(&tp, false);
        assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(atomic_load(&verify_barriers) == vb0 + 1u);
        assert(tp.rdma.block_active && !tp.rdma.block_persist && !tp.rdma.block_idle);
        for (unsigned g = 0; g < 3; g++) {
            const uint64_t gb = 4u * ds4_tp_gate_row_bytes(&tp, slots[g]);
            assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
            assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, slots[g]), out + expect_off, (size_t)gb) == 0);
            expect_off += gb;
        }
        assert(ds4_tp_batch_block_end(&tp));
        assert(!tp.rdma.block_active && !tp.rdma.block_idle && !tp.rdma.block_persist);
        assert(f0.nr == f0.ns && f0.dr == f0.nr && f0.ds == f0.ns);
    }

    tp_set_batch_decode_active(&tp, true);
    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    const uint64_t vb1 = atomic_load(&verify_barriers);
    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 4u, slots, slot_rows_a, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, slot_rows_a[g], seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle && atomic_load(&verify_barriers) == vb1 + 1u);

    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 4u, slots, slot_rows_a, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(atomic_load(&verify_barriers) == vb1 + 1u);
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, slot_rows_a[g], seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);

    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 4u, slots, slot_rows_b, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(atomic_load(&verify_barriers) == vb1 + 2u);
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, slot_rows_b[g], seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);

    ds4_tp_set_split_epoch(&tp, 2u);
    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 4u, slots, slot_rows_b, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(atomic_load(&verify_barriers) == vb1 + 3u);
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, slot_rows_b[g], seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);

    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);
    assert(f0.nr == f0.ns && f0.dr == f0.nr && f0.ds == f0.ns);

    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);
    tp.rdma.recv_done = tp.rdma.last_gate_seq = 0;
    assert(tp_rdma_gate_exchange(&tp, 0u, DS4_TP_GATE_ATTN, 1u));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle && tp.rdma.recv_window_active);
    assert(tp_rdma_drain_decode_window(&tp));

    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);
    assert(ds4_tp_big_gate_exchange_sizes(&tp, 0u, seq++, out, 65536u, big_in, 65536u));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);

    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
    for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(tp.rdma.block_active && tp.rdma.block_idle);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[0], 0u, 2u, seq++));
    assert(tp.rdma.block_active && tp.rdma.block_rolling && !tp.rdma.block_idle);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling);

    const uint32_t single_slot[1] = { slots[0] };
    const uint32_t alias_slots[2] = { slots[0], slots[0] };
    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin(&tp, 4u, single_slot, 1u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_persist);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, single_slot[0], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);

    assert(ds4_tp_batch_block_begin(&tp, 4u, alias_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!tp.rdma.block_persist);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, alias_slots[0], 0u, 4u, seq++));
    assert(ds4_tp_batch_gate_exchange_rows(&tp, alias_slots[1], 0u, 4u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);

    assert(setenv("DS4_TP_RDMA_PERSIST_BLOCK", "0", 1) == 0);
    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    const uint64_t vb_rb = atomic_load(&verify_barriers);
    for (unsigned step = 0; step < 2; step++) {
        assert(ds4_tp_batch_block_begin(&tp, 4u, slots, 3u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(!tp.rdma.block_persist);
        for (unsigned g = 0; g < 3; g++) assert(ds4_tp_batch_gate_exchange_rows(&tp, slots[g], 0u, 4u, seq++));
        assert(ds4_tp_batch_block_end(&tp));
        assert(!tp.rdma.block_active && !tp.rdma.block_idle);
    }
    assert(atomic_load(&verify_barriers) == vb_rb + 2u);
    assert(unsetenv("DS4_TP_RDMA_PERSIST_BLOCK") == 0);

    tp.n_cables = 2;
    tp.cable[0].qp = &qp1; tp.cable[0].cq = &cq1; tp.cable[0].mr = &fake_ergo_mr;
    tp.cable[0].pd = fake_batch_pd();
    tp.cable[0].api.reg_mr = fake_batch_reg_mr; tp.cable[0].api.dereg_mr = fake_batch_dereg_mr;
    tp.cable[0].recv_depth = tp.cable[0].send_depth = 1024;
    assert(pthread_mutex_init(&tp.cable[0].post_lock, NULL) == 0);
    tp.cable[0].post_lock_ready = true;

    const uint32_t ergo_slots[2] = { DS4_TP_GATE_ATTN, DS4_TP_GATE_FFN };
    uint8_t *exp_c0 = malloc(8u * 1024u * 1024u);
    uint8_t *exp_c1 = malloc(8u * 1024u * 1024u);
    uint8_t *exp_c2 = malloc(8u * 1024u * 1024u);
    assert(exp_c0 && exp_c1 && exp_c2);
    uint64_t off_c0 = 0, off_c1 = 0;
    for (unsigned step = 0; step < 4; step++) {
        for (unsigned g = 0; g < 2; g++) {
            const uint64_t gb = 8u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
            const uint8_t *src = out + (step * 2u + g) * 524288u;
            uint64_t o0, l0, o1, l1;
            tp_rdma_stripe_slice(gb, 2u, 0u, &o0, &l0);
            tp_rdma_stripe_slice(gb, 2u, 1u, &o1, &l1);
            memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
            memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
        }
    }
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    tp.cable_bytes[0] = tp.cable_bytes[1] = 0;
    const uint64_t vb_st = atomic_load(&verify_barriers);
    for (unsigned step = 0; step < 3; step++) {
        assert(ds4_tp_batch_block_begin(&tp, 8u, ergo_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(tp.rdma.block_cables == 2u && tp.rdma.block_persist && !tp.rdma.block_idle);
        for (unsigned g = 0; g < 2; g++) {
            const uint64_t gb = 8u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
            const uint8_t *expect = out + (step * 2u + g) * 524288u;
            assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[g], 0u, 8u, seq++));
            assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, ergo_slots[g]), expect, (size_t)gb) == 0);
        }
        assert(ds4_tp_batch_block_end(&tp));
        assert(tp.rdma.block_active && tp.rdma.block_idle);
    }
    assert(atomic_load(&verify_barriers) == vb_st + 1u);
    assert(f0.ns == 6u && f1.ns == 6u);
    assert(f0.send_len[0] == 131072u && f1.send_len[0] == 131072u);
    assert(f0.send_len[1] == 262144u && f1.send_len[1] == 262144u);
    assert(tp.cable_bytes[0] > 0u && tp.cable_bytes[1] > 0u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);
    assert(f0.nr == f0.ns && f1.nr == f1.ns);

    off_c0 = off_c1 = 0;
    for (unsigned step = 0; step < 4; step++) {
        for (unsigned g = 0; g < 2; g++) {
            const uint64_t gb = 16u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
            const uint8_t *src = out + (uint64_t)(step * 2u + g) * 1048576u;
            uint64_t o0, l0, o1, l1;
            tp_rdma_stripe_slice(gb, 2u, 0u, &o0, &l0);
            tp_rdma_stripe_slice(gb, 2u, 1u, &o1, &l1);
            memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
            memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
        }
    }
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    tp.cable_bytes[0] = tp.cable_bytes[1] = 0;
    const uint64_t vb_st16 = atomic_load(&verify_barriers);
    memset(tp.slab, 0xaa, tp.slab_bytes);
    for (unsigned step = 0; step < 3; step++) {
        assert(ds4_tp_batch_block_begin(&tp, 16u, ergo_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(tp.rdma.block_cables == 2u && tp.rdma.block_persist && !tp.rdma.block_idle);
        for (unsigned g = 0; g < 2; g++) {
            const uint64_t gb = 16u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
            const uint8_t *expect = out + (uint64_t)(step * 2u + g) * 1048576u;
            assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[g], 0u, 16u, seq++));
            assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, ergo_slots[g]), expect, (size_t)gb) == 0);
        }
        assert(ds4_tp_batch_block_end(&tp));
        assert(tp.rdma.block_active && tp.rdma.block_idle);
    }
    assert(atomic_load(&verify_barriers) == vb_st16 + 1u);
    assert(f0.ns == 9u && f1.ns == 9u);
    for (unsigned i = 0; i < 9u; i++) assert(f0.send_len[i] == 262144u && f1.send_len[i] == 262144u);
    assert(tp.cable_bytes[0] > 0u && tp.cable_bytes[1] > 0u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_idle);
    assert(f0.nr == f0.ns && f1.nr == f1.ns);

    const uint32_t mixed_rows[2] = { 1u, 2u };
    off_c0 = off_c1 = 0;
    for (unsigned g = 0; g < 2; g++) {
        const uint64_t gb = mixed_rows[g] * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
        const uint8_t *src = out + g * 262144u;
        uint64_t o0, l0, o1, l1;
        tp_rdma_stripe_slice(gb, 2u, 0u, &o0, &l0);
        tp_rdma_stripe_slice(gb, 2u, 1u, &o1, &l1);
        memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
        memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
    }
    memcpy(exp_c0 + off_c0, out, 32768u); off_c0 += 32768u;
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    assert(ds4_tp_batch_block_begin_slot_rows(&tp, 2u, ergo_slots, mixed_rows, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp.rdma.block_cables == 2u);
    for (unsigned g = 0; g < 2; g++) {
        const uint64_t gb = mixed_rows[g] * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
        assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[g], 0u, mixed_rows[g], seq++));
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, ergo_slots[g]), out + g * 262144u, (size_t)gb) == 0);
    }
    assert(ds4_tp_batch_block_end(&tp));
    assert(f0.ns == 2u && f1.ns == 1u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && f0.nr == f0.ns && f1.nr == f1.ns);

    tp.n_cables = 3;
    tp.cable[1].qp = &qp2; tp.cable[1].cq = &cq2; tp.cable[1].mr = &fake_ergo_mr;
    tp.cable[1].pd = fake_batch_pd();
    tp.cable[1].api.reg_mr = fake_batch_reg_mr; tp.cable[1].api.dereg_mr = fake_batch_dereg_mr;
    tp.cable[1].recv_depth = tp.cable[1].send_depth = 1024;
    assert(pthread_mutex_init(&tp.cable[1].post_lock, NULL) == 0);
    tp.cable[1].post_lock_ready = true;
    uint64_t off_c2 = 0;
    off_c0 = off_c1 = 0;
    for (unsigned g = 0; g < 2; g++) {
        const uint64_t gb = 4u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
        const uint8_t *src = out + g * 524288u;
        uint64_t o0, l0, o1, l1, o2, l2;
        tp_rdma_stripe_slice(gb, 3u, 0u, &o0, &l0);
        tp_rdma_stripe_slice(gb, 3u, 1u, &o1, &l1);
        tp_rdma_stripe_slice(gb, 3u, 2u, &o2, &l2);
        memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
        memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
        memcpy(exp_c2 + off_c2, src + o2, (size_t)l2); off_c2 += l2;
    }
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    f2 = (fake_rdma){.expected = exp_c2, .expected_bytes = off_c2, .poll_batch = 1, .keep_counts = true};
    tp_set_batch_decode_active(&tp, false);
    assert(ds4_tp_batch_block_begin(&tp, 4u, ergo_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp.rdma.block_cables == 3u && !tp.rdma.block_persist);
    for (unsigned g = 0; g < 2; g++) {
        const uint64_t gb = 4u * ds4_tp_gate_row_bytes(&tp, ergo_slots[g]);
        assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[g], 0u, 4u, seq++));
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, ergo_slots[g]), out + g * 524288u, (size_t)gb) == 0);
    }
    assert(ds4_tp_batch_block_end(&tp));
    assert(f0.ns == 2u && f1.ns == 2u && f2.ns == 2u);
    tp.n_cables = 2;

    tp_set_batch_decode_active(&tp, true);
    assert(setenv("DS4_TP_RDMA_BATCH_STRIPE", "0", 1) == 0);
    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    tp.cable_bytes[0] = tp.cable_bytes[1] = 0;
    assert(ds4_tp_batch_block_begin(&tp, 8u, ergo_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(tp.rdma.block_cables == 1u);
    assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[0], 0u, 8u, seq++));
    assert(ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[1], 0u, 8u, seq++));
    assert(ds4_tp_batch_block_end(&tp));
    assert(ds4_tp_batch_block_end(&tp));
    assert(f0.ns > 0u && f1.ns == 0u && tp.cable_bytes[1] == 0u);
    assert(unsetenv("DS4_TP_RDMA_BATCH_STRIPE") == 0);

    off_c0 = off_c1 = 0;
    for (unsigned step = 0; step < 3; step++) {
        const uint64_t gb = 4u * tp.vec_bytes;
        const uint8_t *src = out + step * gb;
        uint64_t o0, l0, o1, l1;
        tp_rdma_stripe_slice(gb, 2u, 0u, &o0, &l0);
        tp_rdma_stripe_slice(gb, 2u, 1u, &o1, &l1);
        memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
        memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
    }
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    tp.cable_bytes[0] = tp.cable_bytes[1] = 0;
    for (unsigned step = 0; step < 2; step++) {
        const uint64_t gb = 4u * tp.vec_bytes;
        assert(ds4_tp_batch_gate_exchange_rows(&tp, DS4_TP_GATE_ATTN, 0u, 4u, seq++));
        assert(tp.rdma.block_active && tp.rdma.block_rolling && tp.rdma.block_cables == 2u);
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, DS4_TP_GATE_ATTN), out + step * gb, (size_t)gb) == 0);
    }
    assert(tp.cable_bytes[0] > 0u && tp.cable_bytes[1] > 0u && f0.ns == 2u && f1.ns == 2u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && f0.nr == f0.ns && f1.nr == f1.ns);

    off_c0 = off_c1 = 0;
    for (unsigned step = 0; step < 3; step++) {
        const uint64_t gb = 16u * tp.ffn_bytes;
        const uint8_t *src = out + (uint64_t)step * gb;
        uint64_t o0, l0, o1, l1;
        tp_rdma_stripe_slice(gb, 2u, 0u, &o0, &l0);
        tp_rdma_stripe_slice(gb, 2u, 1u, &o1, &l1);
        memcpy(exp_c0 + off_c0, src + o0, (size_t)l0); off_c0 += l0;
        memcpy(exp_c1 + off_c1, src + o1, (size_t)l1); off_c1 += l1;
    }
    f0 = (fake_rdma){.expected = exp_c0, .expected_bytes = off_c0, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = exp_c1, .expected_bytes = off_c1, .poll_batch = 1, .keep_counts = true};
    tp.cable_bytes[0] = tp.cable_bytes[1] = 0;
    for (unsigned step = 0; step < 2; step++) {
        const uint64_t gb = 16u * tp.ffn_bytes;
        memset(tp.slab + ds4_tp_slab_batch_in_offset(&tp, DS4_TP_GATE_FFN), 0, (size_t)gb);
        assert(ds4_tp_batch_gate_exchange_rows(&tp, DS4_TP_GATE_FFN, 0u, 16u, seq++));
        assert(tp.rdma.block_active && tp.rdma.block_rolling && tp.rdma.block_cables == 2u);
        assert(memcmp(tp.slab + ds4_tp_slab_batch_in_offset(&tp, DS4_TP_GATE_FFN),
                      out + (uint64_t)step * gb, (size_t)gb) == 0);
    }
    assert(tp.cable_bytes[0] > 0u && tp.cable_bytes[1] > 0u && f0.ns == 4u && f1.ns == 4u);
    for (unsigned i = 0; i < 4u; i++) assert(f0.send_len[i] == 262144u && f1.send_len[i] == 262144u);
    assert(ds4_tp_batch_block_end(&tp));
    assert(!tp.rdma.block_active && !tp.rdma.block_rolling && f0.nr == f0.ns && f1.nr == f1.ns);

    f0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    f1 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true, .fault = 3u};
    assert(ds4_tp_batch_block_begin(&tp, 4u, ergo_slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
    assert(!ds4_tp_batch_gate_exchange_rows(&tp, ergo_slots[0], 0u, 4u, seq++));
    assert(!tp.rdma.block_active && !tp.cable[0].block_active);
    tp.rdma.send_outstanding = tp.cable[0].send_outstanding = 0;

    fake_rdma mf0 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    fake_rdma mf1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
    struct ibv_qp mqp0 = {.context = &ctx, .qp_context = &mf0}, mqp1 = {.context = &ctx, .qp_context = &mf1};
    struct ibv_cq mcq0 = {.context = &ctx, .cq_context = &mf0}, mcq1 = {.context = &ctx, .cq_context = &mf1};
    int mfd0[2], mfd1[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd0) == 0);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, mfd1) == 0);
    pthread_t mecho0, mecho1;
    assert(pthread_create(&mecho0, NULL, echo_batch_headers_and_barriers, &mfd0[1]) == 0);
    assert(pthread_create(&mecho1, NULL, echo_batch_headers_and_barriers, &mfd1[1]) == 0);
    ds4_tp mesh = {
        .n_layer = 8, .n_slots = 24, .vec_bytes = 4096u * sizeof(float),
        .gate_timeout_ms = 1000, .gates_per_token = 24, .gate_slot_step = 1,
        .world = 3, .rank = 1, .self_rank = 1, .peer_rank = 0,
        .mesh = true, .rdma_active = true, .n_cables = 1, .gate_msg = 262144u,
        .control_fd = mfd0[0], .data_fd = mfd0[0],
    };
    tp_slab_layout(&mesh);
    mesh.slab = calloc(1, mesh.slab_bytes);
    assert(mesh.slab);
    ds4_tp link1 = mesh;
    link1.mesh = false;
    link1.peer_rank = 2;
    link1.peer_region = 1;
    link1.control_fd = link1.data_fd = mfd1[0];
    tp_slab_layout(&link1);
    mesh.rdma.qp = &mqp0; mesh.rdma.cq = &mcq0; mesh.rdma.mr = &fake_ergo_mr;
    mesh.rdma.recv_depth = mesh.rdma.send_depth = 1024;
    link1.rdma.qp = &mqp1; link1.rdma.cq = &mcq1; link1.rdma.mr = &fake_ergo_mr;
    link1.rdma.recv_depth = link1.rdma.send_depth = 1024;
    assert(pthread_mutex_init(&mesh.rdma.post_lock, NULL) == 0);
    assert(pthread_mutex_init(&link1.rdma.post_lock, NULL) == 0);
    mesh.mesh_link[2] = &link1;
    tp_set_batch_decode_active(&mesh, true);
    const uint32_t mslots[2] = {
        ds4_tp_batch_slot(0u, DS4_TP_GATE_ATTN),
        ds4_tp_batch_slot(0u, DS4_TP_GATE_FFN),
    };
    const uint64_t vb_m = atomic_load(&verify_barriers);
    for (unsigned step = 0; step < 3; step++) {
        assert(ds4_tp_batch_block_begin(&mesh, 4u, mslots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(ds4_tp_batch_gate_allreduce(&mesh, mslots[0], 4u, seq++));
        assert(ds4_tp_batch_gate_allreduce(&mesh, mslots[1], 4u, seq++));
        assert(ds4_tp_batch_block_end(&mesh));
        assert(mesh.rdma.block_active && mesh.rdma.block_idle);
        assert(link1.rdma.block_active && link1.rdma.block_idle);
    }
    assert(atomic_load(&verify_barriers) == vb_m + 2u);
    assert(ds4_tp_batch_block_end(&mesh));
    assert(!mesh.rdma.block_active && !link1.rdma.block_active);
    assert(mf0.nr == mf0.ns && mf1.nr == mf1.ns);

    {
        fake_rdma mf0_c1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        struct ibv_qp mqp0_c1 = {.context = &ctx, .qp_context = &mf0_c1};
        struct ibv_cq mcq0_c1 = {.context = &ctx, .cq_context = &mf0_c1};
        mf0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        mf1 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        mesh.n_cables = 2u;
        mesh.rdma.pd = fake_batch_pd();
        mesh.rdma.api.reg_mr = fake_batch_reg_mr; mesh.rdma.api.dereg_mr = fake_batch_dereg_mr;
        mesh.cable[0].qp = &mqp0_c1;
        mesh.cable[0].cq = &mcq0_c1;
        mesh.cable[0].mr = &fake_ergo_mr;
        mesh.cable[0].pd = fake_batch_pd();
        mesh.cable[0].api.reg_mr = fake_batch_reg_mr; mesh.cable[0].api.dereg_mr = fake_batch_dereg_mr;
        mesh.cable[0].recv_depth = mesh.cable[0].send_depth = 1024;
        link1.rdma.pd = fake_batch_pd();
        link1.rdma.api.reg_mr = fake_batch_reg_mr; link1.rdma.api.dereg_mr = fake_batch_dereg_mr;
        assert(pthread_mutex_init(&mesh.cable[0].post_lock, NULL) == 0);
        mesh.cable_bytes[0] = mesh.cable_bytes[1] = 0;
        tp_set_batch_decode_active(&mesh, false);
        assert(ds4_tp_batch_block_begin(&mesh, 4u, mslots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
        assert(mesh.rdma.block_cables == 2u && link1.rdma.block_cables == 1u);
        assert(ds4_tp_batch_gate_allreduce(&mesh, mslots[0], 4u, seq++));
        assert(ds4_tp_batch_gate_allreduce(&mesh, mslots[1], 4u, seq++));
        assert(mesh.cable_bytes[0] > 0u && mesh.cable_bytes[1] > 0u);
        assert(mf0.ns == 2u && mf0_c1.ns == 2u && mf1.ns == 2u);
        assert(ds4_tp_batch_block_end(&mesh));
        assert(!mesh.rdma.block_active && !link1.rdma.block_active);

        mf0 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        mf0_c1 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        mf1 = (fake_rdma){.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        tp_set_batch_decode_active(&mesh, true);
        assert(ds4_tp_batch_gate_allreduce_rows(&mesh, mslots[0], 2u, 2u, seq++));
        assert(mesh.rdma.block_rolling && mesh.rdma.block_cables == 1u && link1.rdma.block_cables == 1u);
        assert(ds4_tp_batch_gate_allreduce_rows(&mesh, mslots[0], 2u, 4u, seq++));
        assert(mesh.rdma.block_rolling && mesh.rdma.block_cables == 2u && link1.rdma.block_cables == 1u);
        tp_set_batch_decode_active(&mesh, false);
        assert(ds4_tp_batch_block_end(&mesh));
        assert(!mesh.rdma.block_active && !link1.rdma.block_active);
        assert(mf0.nr == mf0.ns && mf0_c1.nr == mf0_c1.ns && mf1.nr == mf1.ns);

        mesh.cable[0].qp = NULL; mesh.cable[0].mr = NULL; mesh.cable[0].cq = NULL; mesh.cable[0].pd = NULL;
        mesh.rdma.pd = NULL; link1.rdma.pd = NULL;
        mesh.cable[0].post_lock_ready = true;
        tp_rdma_close_cable(&mesh.cable[0]);
        mesh.n_cables = 1u;
    }

    shutdown(mfd0[0], SHUT_RDWR); shutdown(mfd1[0], SHUT_RDWR);
    assert(pthread_join(mecho0, NULL) == 0 && pthread_join(mecho1, NULL) == 0);
    close(mfd0[0]); close(mfd0[1]); close(mfd1[0]); close(mfd1[1]);
    mesh.rdma.qp = NULL; mesh.rdma.mr = NULL; mesh.rdma.cq = NULL;
    link1.rdma.qp = NULL; link1.rdma.mr = NULL; link1.rdma.cq = NULL;
    mesh.rdma.post_lock_ready = true;
    link1.rdma.post_lock_ready = true;
    tp_rdma_close_cable(&mesh.rdma);
    tp_rdma_close_cable(&link1.rdma);
    free(mesh.slab);

    shutdown(fd[0], SHUT_RDWR);
    assert(pthread_join(echo, NULL) == 0);
    close(fd[0]); close(fd[1]);
    tp.rdma.qp = NULL; tp.rdma.mr = NULL; tp.rdma.cq = NULL; tp.rdma.pd = NULL;
    tp.cable[0].qp = NULL; tp.cable[0].mr = NULL; tp.cable[0].cq = NULL; tp.cable[0].pd = NULL;
    tp.cable[1].qp = NULL; tp.cable[1].mr = NULL; tp.cable[1].cq = NULL; tp.cable[1].pd = NULL;
    tp.rdma.post_lock_ready = true;
    const unsigned dereg0 = fake_dereg_count;
    tp_rdma_close_cable(&tp.rdma);
    tp_rdma_close_cable(&tp.cable[0]);
    tp_rdma_close_cable(&tp.cable[1]);
    assert(fake_dereg_count == dereg0 + 2u);
    free(tp.slab);
    free(exp_c0);
    free(exp_c1);
    free(exp_c2);
    free(big_in);
    free(out);
    puts("RDMA persistent explicit batch window + multi-cable batch striping (2/3 cables, B=8/16, mesh, rollbacks, faults): PASS");
}

typedef struct {
    struct ibv_context ctx;
    _Atomic int port_active;
    struct ibv_qp fresh_qp;
    struct ibv_cq fresh_cq;
    fake_rdma *fresh_f;
    _Atomic unsigned create_qps;
    _Atomic unsigned destroy_qps;
} fake_reconf_dev;

static int fake_reconf_query_port(struct ibv_context *ctx, uint8_t port,
                                  struct ibv_port_attr *attr) {
    (void)port;
    fake_reconf_dev *d = (fake_reconf_dev *)ctx;
    memset(attr, 0, sizeof(*attr));
    attr->state = atomic_load(&d->port_active) ? IBV_PORT_ACTIVE : IBV_PORT_DOWN;
    attr->active_mtu = IBV_MTU_1024;
    attr->link_layer = IBV_LINK_LAYER_ETHERNET;
    return 0;
}

static struct ibv_cq *fake_reconf_create_cq(struct ibv_context *ctx, int cqe, void *cq_ctx,
                                            struct ibv_comp_channel *ch, int comp_vec) {
    (void)cqe; (void)cq_ctx; (void)ch; (void)comp_vec;
    fake_reconf_dev *d = (fake_reconf_dev *)ctx;
    d->fresh_cq = (struct ibv_cq){.context = ctx, .cq_context = d->fresh_f};
    return &d->fresh_cq;
}

static int fake_reconf_destroy_cq(struct ibv_cq *cq) {
    (void)cq;
    return 0;
}

static struct ibv_qp *fake_reconf_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *attr) {
    (void)pd;
    fake_reconf_dev *d = (fake_reconf_dev *)attr->send_cq->context;
    atomic_fetch_add(&d->create_qps, 1u);
    attr->cap.max_recv_wr = 1024;
    attr->cap.max_send_wr = 1024;
    d->fresh_qp = (struct ibv_qp){.context = &d->ctx, .qp_context = d->fresh_f, .qp_num = 77};
    return &d->fresh_qp;
}

static int fake_reconf_destroy_qp(struct ibv_qp *qp) {
    fake_reconf_dev *d = (fake_reconf_dev *)qp->context;
    atomic_fetch_add(&d->destroy_qps, 1u);
    return 0;
}

static int fake_reconf_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int mask) {
    (void)qp; (void)attr; (void)mask;
    return 0;
}

static int fake_reconf_dealloc_pd(struct ibv_pd *pd) {
    (void)pd;
    return 0;
}

static int fake_reconf_close_device(struct ibv_context *ctx) {
    (void)ctx;
    return 0;
}

static const char *fake_reconf_device_name(struct ibv_device *dev) {
    (void)dev;
    return "rdma_test";
}

typedef struct {
    ds4_tp *worker;
    int ok;
} worker_reconf_arg;

static void *worker_reconf_thread(void *ud) {
    worker_reconf_arg *a = ud;
    char err[256] = "";
    ds4_tp_command cmd;
    a->ok = ds4_tp_recv_command(a->worker, &cmd, err, sizeof(err)) &&
            cmd.type == DS4_TP_FRAME_LINK_RECONF &&
            ds4_tp_worker_handle_link_reconf(a->worker, cmd.blob, cmd.blob_bytes);
    ds4_tp_command_free(&cmd);
    return NULL;
}

static void init_reconf_cable(ds4_tp_rdma *r, fake_reconf_dev *d, struct ibv_qp *qp,
                              struct ibv_cq *cq, fake_rdma *f) {
    d->ctx = (struct ibv_context){
        .ops = {
            .post_recv = fake_fail_post_recv,
            .post_send = fake_fail_post_send,
            .poll_cq = fake_poll,
        },
    };
    *qp = (struct ibv_qp){.context = &d->ctx, .qp_context = f, .qp_num = 11};
    *cq = (struct ibv_cq){.context = &d->ctx, .cq_context = f};
    memset(r, 0, sizeof(*r));
    r->ctx = &d->ctx;
    r->pd = fake_batch_pd();
    r->qp = qp;
    r->cq = cq;
    r->mr = &fake_ergo_mr;
    r->recv_depth = r->send_depth = 1024;
    r->port.active_mtu = IBV_MTU_1024;
    r->port.link_layer = IBV_LINK_LAYER_ETHERNET;
    r->api.query_port = fake_reconf_query_port;
    r->api.create_cq = fake_reconf_create_cq;
    r->api.destroy_cq = fake_reconf_destroy_cq;
    r->api.create_qp = fake_reconf_create_qp;
    r->api.destroy_qp = fake_reconf_destroy_qp;
    r->api.modify_qp = fake_reconf_modify_qp;
    r->api.reg_mr = fake_batch_reg_mr;
    r->api.dereg_mr = fake_batch_dereg_mr;
    r->api.dealloc_pd = fake_reconf_dealloc_pd;
    r->api.close_device = fake_reconf_close_device;
    r->api.get_device_name = fake_reconf_device_name;
    assert(pthread_mutex_init(&r->post_lock, NULL) == 0);
    r->post_lock_ready = true;
}

static void check_retire_cables_resets_armed_batch_qps(void) {
    assert(unsetenv("DS4_TP_RDMA_PERSIST_BLOCK") == 0);
    assert(unsetenv("DS4_TP_RDMA_BATCH_STRIPE") == 0);
    assert(unsetenv("DS4_TP_RDMA_BATCH_BLOCK") == 0);
    assert(setenv("DS4_TP_DISABLE_RDMA_WARMUP", "1", 1) == 0);

    const uint64_t bytes = 4u * 1024u * 1024u;
    uint8_t *out = malloc(bytes);
    assert(out);
    for (uint64_t i = 0; i < bytes; i++) out[i] = (uint8_t)(i * 37u + (i >> 6) + 5u);

    const uint32_t slots[2] = { DS4_TP_GATE_ATTN, DS4_TP_GATE_FFN };

    for (unsigned mode = 0; mode < 2; mode++) {
        int ctrl[2], data[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, ctrl) == 0);
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, data) == 0);
        assert(tp_socket_set_gate_timeout(data[0], 1000));
        pthread_t echo;
        assert(pthread_create(&echo, NULL, echo_batch_headers_and_barriers, &data[1]) == 0);

        fake_rdma fl0 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        fake_rdma fl1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        fake_rdma fw0 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        fake_rdma fw1 = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        fake_rdma fl_fresh = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};
        fake_rdma fw_fresh = {.expected = out, .expected_bytes = bytes, .poll_batch = 1, .keep_counts = true};

        fake_reconf_dev dl0 = {.fresh_f = &fl_fresh}, dl1 = {.fresh_f = &fl_fresh};
        fake_reconf_dev dw0 = {.fresh_f = &fw_fresh}, dw1 = {.fresh_f = &fw_fresh};
        atomic_store(&dl0.port_active, 1);
        atomic_store(&dl1.port_active, 1);
        atomic_store(&dw0.port_active, 1);
        atomic_store(&dw1.port_active, 1);

        struct ibv_qp ql0, ql1, qw0, qw1;
        struct ibv_cq cl0, cl1, cw0, cw1;

        ds4_tp leader = {
            .n_layer = 4, .n_slots = 12, .vec_bytes = 32768u, .ffn_bytes = 65536u,
            .gate_timeout_ms = 1000, .gates_per_token = 12, .gate_slot_step = 1,
            .world = 2, .rank = 0, .self_rank = 0, .peer_rank = 1,
            .rdma_active = true, .n_cables = 2, .gate_msg = 262144u,
            .control_fd = ctrl[0], .data_fd = data[0],
        };
        tp_slab_layout(&leader);
        leader.slab = calloc(1, leader.slab_bytes);
        assert(leader.slab);
        leader.cable_orig_idx[0] = 0; leader.cable_orig_idx[1] = 1;
        init_reconf_cable(&leader.rdma, &dl0, &ql0, &cl0, &fl0);
        init_reconf_cable(&leader.cable[0], &dl1, &ql1, &cl1, &fl1);

        ds4_tp worker = {
            .n_layer = 4, .n_slots = 12, .vec_bytes = 32768u, .ffn_bytes = 65536u,
            .gate_timeout_ms = 1000, .gates_per_token = 12, .gate_slot_step = 1,
            .world = 2, .rank = 1, .self_rank = 1, .peer_rank = 0,
            .rdma_active = true, .n_cables = 2, .gate_msg = 262144u,
            .control_fd = ctrl[1], .data_fd = -1,
        };
        tp_slab_layout(&worker);
        worker.slab = calloc(1, worker.slab_bytes);
        assert(worker.slab);
        worker.cable_orig_idx[0] = 0; worker.cable_orig_idx[1] = 1;
        init_reconf_cable(&worker.rdma, &dw0, &qw0, &cw0, &fw0);
        init_reconf_cable(&worker.cable[0], &dw1, &qw1, &cw1, &fw1);

        tp_set_batch_decode_active(&leader, true);
        if (mode == 0) {
            assert(ds4_tp_batch_block_begin(&leader, 4u, slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
            assert(leader.rdma.block_cables == 2u && leader.rdma.block_persist);
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[0], 0u, 4u, 1u));
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[1], 0u, 4u, 2u));
            assert(ds4_tp_batch_block_end(&leader));
            assert(leader.rdma.block_active && leader.rdma.block_idle && fl0.nr > fl0.ns && fl1.nr > fl1.ns);
            worker.rdma.block_active = true;
            worker.rdma.block_idle = true;
            worker.rdma.block_cables = 2u;
        } else {
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[0], 0u, 4u, 1u));
            assert(leader.rdma.block_active && leader.rdma.block_rolling && leader.rdma.block_cables == 2u);
            assert(fl0.nr > fl0.ns && fl1.nr > fl1.ns);
            worker.rdma.block_active = true;
            worker.rdma.block_rolling = true;
            worker.rdma.block_cables = 2u;
        }

        leader.native_cache.valid = true;
        leader.native_cache.count = 4u;

        worker_reconf_arg wa = {.worker = &worker};
        pthread_t wt;
        assert(pthread_create(&wt, NULL, worker_reconf_thread, &wa) == 0);
        assert(ds4_tp_leader_health_check(&leader));
        assert(pthread_join(wt, NULL) == 0 && wa.ok);
        assert(leader.n_cables == 2u && worker.n_cables == 2u);
        assert(atomic_load(&dl0.create_qps) == 0u && atomic_load(&dw0.create_qps) == 0u);
        assert(leader.rdma.block_active && leader.native_cache.valid);

        if (mode == 0) {
            atomic_store(&dl1.port_active, 0);
            atomic_store(&dw1.port_active, 0);
        } else {
            atomic_store(&dl0.port_active, 0);
            atomic_store(&dw0.port_active, 0);
        }
        wa = (worker_reconf_arg){.worker = &worker};
        assert(pthread_create(&wt, NULL, worker_reconf_thread, &wa) == 0);
        assert(ds4_tp_leader_health_check(&leader));
        assert(pthread_join(wt, NULL) == 0 && wa.ok);
        assert(leader.n_cables == 1u && worker.n_cables == 1u);
        assert(!leader.rdma.block_active && !leader.rdma.block_idle && !leader.rdma.block_rolling);
        assert(!worker.rdma.block_active && !worker.rdma.block_idle && !worker.rdma.block_rolling);
        assert(!leader.native_cache.valid);
        fake_reconf_dev *surv_l = mode == 0 ? &dl0 : &dl1;
        fake_reconf_dev *surv_w = mode == 0 ? &dw0 : &dw1;
        assert(atomic_load(&surv_l->create_qps) == 1u && atomic_load(&surv_w->create_qps) == 1u);
        assert(leader.rdma.qp == &surv_l->fresh_qp && worker.rdma.qp == &surv_w->fresh_qp);

        if (mode == 0) {
            const uint64_t g0_bytes = 4u * ds4_tp_gate_row_bytes(&leader, slots[0]);
            const uint64_t g1_bytes = 4u * ds4_tp_gate_row_bytes(&leader, slots[1]);
            assert(ds4_tp_batch_block_begin(&leader, 4u, slots, 2u, DS4_TP_BLOCK_WHOLE_ROWS));
            assert(leader.rdma.block_cables == 1u);
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[0], 0u, 4u, 3u));
            assert(memcmp(leader.slab + ds4_tp_slab_batch_in_offset(&leader, slots[0]), out, (size_t)g0_bytes) == 0);
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[1], 0u, 4u, 4u));
            assert(memcmp(leader.slab + ds4_tp_slab_batch_in_offset(&leader, slots[1]), out + g0_bytes, (size_t)g1_bytes) == 0);
            assert(ds4_tp_batch_block_end(&leader));
            assert(ds4_tp_batch_block_end(&leader));
            assert(!leader.rdma.block_active && fl_fresh.nr == fl_fresh.ns && fl_fresh.dr == fl_fresh.nr);
        } else {
            const uint64_t g0_bytes = 4u * ds4_tp_gate_row_bytes(&leader, slots[0]);
            assert(ds4_tp_batch_gate_exchange_rows(&leader, slots[0], 0u, 4u, 3u));
            assert(leader.rdma.block_active && leader.rdma.block_rolling && leader.rdma.block_cables == 1u);
            assert(memcmp(leader.slab + ds4_tp_slab_batch_in_offset(&leader, slots[0]), out, (size_t)g0_bytes) == 0);
            assert(ds4_tp_batch_block_end(&leader));
            assert(!leader.rdma.block_active && fl_fresh.nr == fl_fresh.ns && fl_fresh.dr == fl_fresh.nr);
        }

        shutdown(data[0], SHUT_RDWR);
        assert(pthread_join(echo, NULL) == 0);
        close(data[0]); close(data[1]);
        close(ctrl[0]); close(ctrl[1]);
        tp_rdma_close_cable(&leader.rdma);
        tp_rdma_close_cable(&worker.rdma);
        free(leader.slab);
        free(worker.slab);
    }

    assert(unsetenv("DS4_TP_DISABLE_RDMA_WARMUP") == 0);
    free(out);
    puts("RDMA cable retirement resets surviving QPs on armed block_idle/block_rolling and clears native_cache: PASS");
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
    check_ergo_dual_ffn_rdma();
    check_slot_rows_and_unblocked_warning();
    check_rolling_batch_rdma();
    check_persist_and_striped_batch_rdma();
    check_retire_cables_resets_armed_batch_qps();
#else
    puts("SKIP: RDMA completion tests require verbs headers");
#endif
    return 0;
}
