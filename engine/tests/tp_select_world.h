#ifndef TP_SELECT_WORLD_H
#define TP_SELECT_WORLD_H

#include <assert.h>
#include <pthread.h>

enum { TP_SELECT_RANKS = 5, TP_SELECT_ROWS = 16, TP_SELECT_ROW_BYTES = (1536 + 16 + 16) * 4 };

typedef struct {
    ds4_tp tp;
    ds4_tp links[TP_SELECT_RANKS];
    ds4_tp *peers[TP_SELECT_RANKS];
    uint8_t *out, *in;
    uint64_t bytes;
    uint32_t shape;
    int ok;
} tp_select_rank;

static void *tp_select_rank_run(void *ud) {
    tp_select_rank *r = ud;
    r->ok = ds4_tp_big_gate_route(&r->tp, 7, 5, r->out, r->bytes, r->in, r->bytes, r->shape);
    return NULL;
}

static void tp_select_fill(uint8_t *out, uint64_t bytes, uint32_t rank) {
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)rank << 40);
    for (uint64_t i = 0; i < bytes; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        out[i] = (uint8_t)s;
    }
    const uint32_t special[4] = {0x80000000u, 0x7FC00001u, 0x00000001u, 0xFF800000u};
    memcpy(out, special, sizeof(special));
}

static bool tp_select_world(uint32_t world, ds4_tp_sched_kind kind, bool rdma_links) {
    static tp_select_rank rank[TP_SELECT_RANKS];
    int fd[TP_SELECT_RANKS][TP_SELECT_RANKS];
    pthread_t threads[TP_SELECT_RANKS];
    const uint64_t bytes = (uint64_t)TP_SELECT_ROWS * TP_SELECT_ROW_BYTES;
    memset(rank, 0, sizeof(rank));
    for (uint32_t a = 0; a < world; a++) {
        for (uint32_t b = a + 1u; b < world; b++) {
            int link[2];
            assert(socketpair(AF_UNIX, SOCK_STREAM, 0, link) == 0);
            fd[a][b] = link[0];
            fd[b][a] = link[1];
        }
    }
    for (uint32_t r = 0; r < world; r++) {
        tp_select_rank *c = &rank[r];
        c->tp.rank = (int)r;
        c->tp.world = world;
        c->tp.mesh = world > 2u;
        c->tp.sched_kind = kind;
        c->tp.gate_timeout_ms = 3000;
        c->tp.data_fd = world == 2u ? fd[r][1u - r] : -1;
        c->tp.rdma_active = rdma_links;
        assert(ds4_tp_sched_build(kind, world, r, &c->tp.sched));
        for (uint32_t q = 0; q < 8u; q++) c->tp.mesh_fd[q] = world > 2u && q < world && q != r ? fd[r][q] : -1;
        for (uint32_t q = 0; q < world; q++) {
            if (q == r || q == 0u || (r == 0u && q == 1u)) continue;
            c->links[q].data_fd = -1;
            c->links[q].rdma_active = rdma_links;
            if (r == 0u) c->peers[q - 2u] = &c->links[q];
            else c->tp.mesh_link[q] = &c->links[q];
        }
        c->tp.peers = c->peers;
        c->tp.n_peers = world - 2u;
        c->bytes = bytes;
        c->shape = DS4_TP_BIG_SHAPE_SELECT;
        c->out = malloc(bytes);
        c->in = malloc((uint64_t)(world - 1u) * bytes);
        assert(c->out && c->in);
        tp_select_fill(c->out, bytes, r);
        memset(c->in, 0xA5, (size_t)((world - 1u) * bytes));
    }
    uint8_t *want = malloc(bytes);
    assert(want);
    memcpy(want, rank[0].out, bytes);
    for (uint32_t r = 0; r < world; r++) assert(pthread_create(&threads[r], NULL, tp_select_rank_run, &rank[r]) == 0);
    for (uint32_t r = 0; r < world; r++) assert(pthread_join(threads[r], NULL) == 0);
    bool held = true;
    for (uint32_t r = 0; r < world; r++)
        held = held && rank[r].ok && !memcmp(r == 0u ? rank[r].out : rank[r].in, want, bytes);
    for (uint32_t r = 0; r < world; r++) {
        free(rank[r].out);
        free(rank[r].in);
        for (uint32_t q = 0; q < world; q++) if (q != r) close(fd[r][q]);
    }
    free(want);
    return held;
}

#endif
