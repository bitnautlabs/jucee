#include "../ds4_unity.c"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef DS4_HAS_QWEN4_METAL

typedef struct {
    uint8_t *base;
    uint64_t size;
    uint64_t used;
} test_arena;

static uint64_t test_rng = UINT64_C(0x9e3779b97f4a7c15);

static float test_frand(void) {
    test_rng ^= test_rng << 13;
    test_rng ^= test_rng >> 7;
    test_rng ^= test_rng << 17;
    return (float)((double)(test_rng >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static uint16_t test_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void test_arena_init(test_arena *a, uint64_t size) {
    void *ptr = NULL;
    assert(posix_memalign(&ptr, 16384u, (size_t)size) == 0 && ptr != NULL);
    memset(ptr, 0, (size_t)size);
    a->base = ptr;
    a->size = size;
    a->used = 0u;
}

static uint64_t test_arena_alloc(test_arena *a, uint64_t bytes) {
    const uint64_t off = (a->used + 63u) & ~UINT64_C(63);
    assert(off <= a->size && bytes <= a->size - off);
    a->used = off + bytes;
    return off;
}

static ds4_tensor test_make_q8_0(test_arena *a, uint64_t in_dim, uint64_t out_dim, float scale) {
    assert((in_dim % 32u) == 0u);
    const uint64_t blocks = in_dim / 32u;
    const uint64_t bytes = out_dim * blocks * 34u;
    const uint64_t off = test_arena_alloc(a, bytes);
    uint8_t *dst = a->base + off;
    for (uint64_t r = 0; r < out_dim; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                vals[j] = scale * test_frand();
                const float av = fabsf(vals[j]);
                if (av > amax) amax = av;
            }
            const float d = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
            const uint16_t dh = test_f32_to_f16(d);
            uint8_t *blk = dst + (r * blocks + b) * 34u;
            blk[0] = (uint8_t)(dh & 0xffu);
            blk[1] = (uint8_t)(dh >> 8);
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(vals[j] / d);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                blk[2 + j] = (uint8_t)(int8_t)q;
            }
        }
    }
    ds4_tensor t = {0};
    t.type = DS4_TENSOR_Q8_0;
    t.ndim = 2u;
    t.dim[0] = in_dim;
    t.dim[1] = out_dim;
    t.elements = in_dim * out_dim;
    t.bytes = bytes;
    t.abs_offset = off;
    return t;
}

static ds4_tensor test_make_f32(test_arena *a, uint64_t d0, uint64_t d1, float lo, float hi) {
    const uint64_t n = d0 * (d1 ? d1 : 1u);
    const uint64_t bytes = n * sizeof(float);
    const uint64_t off = test_arena_alloc(a, bytes);
    float *dst = (float *)(a->base + off);
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    for (uint64_t i = 0; i < n; i++) dst[i] = mid + half * test_frand();
    ds4_tensor t = {0};
    t.type = DS4_TENSOR_F32;
    t.ndim = d1 ? 2u : 1u;
    t.dim[0] = d0;
    t.dim[1] = d1 ? d1 : 1u;
    t.elements = n;
    t.bytes = bytes;
    t.abs_offset = off;
    return t;
}

static ds4_tensor test_make_f16(test_arena *a, uint64_t d0, uint64_t d1, float scale) {
    const uint64_t n = d0 * (d1 ? d1 : 1u);
    const uint64_t bytes = n * sizeof(uint16_t);
    const uint64_t off = test_arena_alloc(a, bytes);
    uint16_t *dst = (uint16_t *)(a->base + off);
    for (uint64_t i = 0; i < n; i++) dst[i] = test_f32_to_f16(scale * test_frand());
    ds4_tensor t = {0};
    t.type = DS4_TENSOR_F16;
    t.ndim = d1 ? 2u : 1u;
    t.dim[0] = d0;
    t.dim[1] = d1 ? d1 : 1u;
    t.elements = n;
    t.bytes = bytes;
    t.abs_offset = off;
    return t;
}

static void test_configure_shape(void) {
    memset(&g_ds4_shape, 0, sizeof(g_ds4_shape));
    g_ds4_shape.family = DS4_MODEL_FAMILY_QWEN4_EXP;
    g_ds4_shape.n_layer = 4u;
    g_ds4_shape.n_nextn_predict = 0u;
    g_ds4_shape.n_full_attn_interval = 4u;
    g_ds4_shape.n_embd = 256u;
    g_ds4_shape.n_head = 8u;
    g_ds4_shape.n_head_kv = 2u;
    g_ds4_shape.n_head_dim = 256u;
    g_ds4_shape.n_rot = 64u;
    g_ds4_shape.n_indexer_head = 4u;
    g_ds4_shape.n_indexer_head_dim = 128u;
    g_ds4_shape.n_indexer_top_k = 16u;
    g_ds4_shape.n_lin_k_head = 2u;
    g_ds4_shape.n_lin_v_head = 6u;
    g_ds4_shape.n_lin_head_dim = 128u;
    g_ds4_shape.n_lin_conv = 4u;
    g_ds4_shape.n_hc = 4u;
    g_ds4_shape.n_hc_lowrank = 32u;
    g_ds4_shape.n_vocab = 64u;
    g_ds4_shape.n_expert = 4u;
    g_ds4_shape.n_expert_used = 2u;
    g_ds4_shape.n_ff_exp = 64u;
    g_ds4_shape.rope_freq_base = 1.0e7f;
    g_ds4_shape.rms_eps = 1e-6f;
}

static void test_check_close(const char *what, const float *got, const float *want, uint64_t n,
                             float max_abs_tol, float min_want_norm) {
    double max_abs = 0.0, want_sq = 0.0, got_sq = 0.0;
    uint64_t worst = 0u;
    for (uint64_t i = 0; i < n; i++) {
        assert(isfinite(got[i]) && isfinite(want[i]));
        const double d = fabs((double)got[i] - (double)want[i]);
        if (d > max_abs) {
            max_abs = d;
            worst = i;
        }
        want_sq += (double)want[i] * (double)want[i];
        got_sq += (double)got[i] * (double)got[i];
    }
    const double want_norm = sqrt(want_sq);
    if (want_norm < (double)min_want_norm || max_abs > (double)max_abs_tol) {
        fprintf(stderr, "FAIL %s: max_abs=%g (tol %g) at %" PRIu64 " (got=%g want=%g) norm_want=%g norm_got=%g\n",
                what, max_abs, (double)max_abs_tol, worst, (double)got[worst], (double)want[worst],
                want_norm, sqrt(got_sq));
        exit(1);
    }
}

static void test_check_bytes_equal(const char *what, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                                   uint64_t bytes) {
    uint8_t *ba = xmalloc((size_t)bytes);
    uint8_t *bb = xmalloc((size_t)bytes);
    assert(ds4_gpu_tensor_read(a, 0, ba, bytes) && ds4_gpu_tensor_read(b, 0, bb, bytes));
    if (memcmp(ba, bb, (size_t)bytes) != 0) {
        for (uint64_t i = 0; i < bytes; i++) {
            if (ba[i] != bb[i]) {
                fprintf(stderr, "FAIL %s: byte mismatch at %" PRIu64 " (%02x vs %02x)\n",
                        what, i, ba[i], bb[i]);
                exit(1);
            }
        }
    }
    free(bb);
    free(ba);
}

static float test_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t m = (uint32_t)(h & 0x3ffu);
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            e = 113u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            bits = s | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void test_check_f16_close1(const char *what, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                                  uint64_t bytes) {
    const uint64_t n = bytes / sizeof(uint16_t);
    uint16_t *ha = xmalloc((size_t)bytes);
    uint16_t *hb = xmalloc((size_t)bytes);
    assert(ds4_gpu_tensor_read(a, 0, ha, bytes) && ds4_gpu_tensor_read(b, 0, hb, bytes));
    for (uint64_t i = 0; i < n; i++) {
        const uint16_t va = ha[i], vb = hb[i];
        if (va == vb) continue;
        const bool same_sign = ((va ^ vb) & 0x8000u) == 0u;
        const int ulp = (int)(va & 0x7fffu) - (int)(vb & 0x7fffu);
        if (same_sign && ulp >= -1 && ulp <= 1) continue;
        const float fa = test_f16_to_f32(va), fb = test_f16_to_f32(vb);
        if (fabsf(fa - fb) <= 1e-4f) continue;
        fprintf(stderr, "FAIL %s: f16 mismatch at %" PRIu64 " (%04x=%.6g vs %04x=%.6g)\n",
                what, i, va, fa, vb, fb);
        exit(1);
    }
    free(hb);
    free(ha);
}

static void test_check_f16_near(const char *what, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                                uint64_t bytes, float tol) {
    const uint64_t n = bytes / sizeof(uint16_t);
    uint16_t *ha = xmalloc((size_t)bytes);
    uint16_t *hb = xmalloc((size_t)bytes);
    assert(ds4_gpu_tensor_read(a, 0, ha, bytes) && ds4_gpu_tensor_read(b, 0, hb, bytes));
    for (uint64_t i = 0; i < n; i++) {
        const uint16_t va = ha[i], vb = hb[i];
        if (va == vb) continue;
        const float fa = test_f16_to_f32(va), fb = test_f16_to_f32(vb);
        if (isfinite(fa) && isfinite(fb) && fabsf(fa - fb) <= tol * (1.0f + fabsf(fb))) continue;
        fprintf(stderr, "FAIL %s: f16 mismatch at %" PRIu64 " (%04x=%.6g vs %04x=%.6g)\n",
                what, i, va, fa, vb, fb);
        exit(1);
    }
    free(hb);
    free(ha);
}

static void test_scratch_reservation_forked(void) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("DS4_QWEN4_PLE_ROWS", "0", 1);
        setenv("DS4_QWEN4_NO_FUSE", "1", 1);
        ds4_session s = {0};
        uint64_t sizes_off[QWEN4_BATCH_SCRATCH_SLOTS] = {0};
        uint64_t sizes_on[QWEN4_BATCH_SCRATCH_SLOTS] = {0};
        qwen4_native_session_batch_scratch_sizes(&s, 4u, false, sizes_off);
        if (sizes_off[2] != 0u) _exit(2);
        s.qwen4_graph.tp_delta_split = true;
        qwen4_native_session_batch_scratch_sizes(&s, 4u, false, sizes_on);
        const uint64_t need = (uint64_t)(DS4_N_LAYER + 1u) * QWEN4_BATCH_MAX_ROWS * DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES;
        if (sizes_on[2] < need) _exit(3);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    printf("  scratch reservation for tp_delta_split (PLE_ROWS=0, NO_FUSE=1): ok\n");
}

static __attribute__((noinline)) void test_policy_checks(void) {
    ds4_engine e = {0};
    ds4_qwen4_gpu_graph arena = {0};
    ds4_session sessions[QWEN4_SESSION_MEMBERS];
    ds4_decode_item items[QWEN4_SESSION_MEMBERS];
    memset(sessions, 0, sizeof(sessions));

    const uint64_t qg_bytes = (uint64_t)QWEN4_SESSION_MEMBERS * 2u * DS4_N_HEAD * DS4_N_HEAD_DIM * sizeof(float);
    const uint64_t small_bytes = 64u * sizeof(float);
    ds4_gpu_tensor *t_R = ds4_gpu_tensor_alloc(small_bytes);
    ds4_gpu_tensor *t_hc_u = ds4_gpu_tensor_alloc(small_bytes);
    ds4_gpu_tensor *t_qg = ds4_gpu_tensor_alloc(qg_bytes);
    ds4_gpu_tensor *t_mid = ds4_gpu_tensor_alloc((uint64_t)QWEN4_SESSION_ROWS * (DS4_N_HC + 1u) * DS4_N_EMBD * sizeof(float));
    ds4_gpu_tensor *t_part = ds4_gpu_tensor_alloc(2u * (uint64_t)QWEN4_SESSION_ROWS * (DS4_N_HC + 1u) * DS4_N_EMBD * sizeof(float));
    ds4_gpu_tensor *t_bounce_out = ds4_gpu_tensor_alloc(small_bytes);
    ds4_gpu_tensor *t_bounce_in = ds4_gpu_tensor_alloc(small_bytes);
    ds4_gpu_tensor *t_mtp = ds4_gpu_tensor_alloc(small_bytes);
    assert(t_R && t_hc_u && t_qg && t_mid && t_part && t_bounce_out && t_bounce_in && t_mtp);

    e.backend = DS4_BACKEND_METAL;
    e.tp.active = true;
    e.qwen4_shared_workspace = &arena;

    arena.cap_tokens = QWEN4_SESSION_ROWS;
    arena.n_block_cap = 32u;
    arena.R = t_R;
    arena.hc_u = t_hc_u;
    arena.qg = t_qg;
    arena.mid = t_mid;
    arena.part = t_part;
    arena.tp_world = 2u;
    arena.tp_rank = 1u;
    arena.tp_attn_split = true;
    arena.tp_head0 = 4u;
    arena.tp_heads = 4u;
    arena.tp_delta_split = true;
    arena.tp_vh0 = 4u;
    arena.tp_vheads = 2u;
    arena.tp_bounce_out = t_bounce_out;
    arena.tp_bounce_in = t_bounce_in;

    for (int i = 0; i < QWEN4_SESSION_MEMBERS; i++) {
        sessions[i].engine = &e;
        sessions[i].ctx_size = 64;
        sessions[i].checkpoint_valid = true;
        sessions[i].checkpoint.len = 4;
        sessions[i].qwen4_graph_ready = true;
        sessions[i].qwen4_graph = arena;
        sessions[i].qwen4_graph.owns_scratch = false;
        sessions[i].qwen4_graph.pos = 4u;
        sessions[i].qwen4_graph.ctx_cap = 64u;
        sessions[i].qwen4_graph.mtp_R = t_mtp;
        items[i] = (ds4_decode_item){ .session = &sessions[i], .token = i + 1 };
    }

    const bool saved_delta = g_qwen4_tp_split_delta;
    const bool saved_attn = g_qwen4_tp_split_attn;
    g_qwen4_tp_split_delta = true;
    g_qwen4_tp_split_attn = true;
    unsetenv("DS4_QWEN4_TP_BATCH_SPLIT");
    unsetenv("DS4_QWEN4_SESSION_BATCH");
    unsetenv("DS4_QWEN4_BATCH_WIDE16");

    const int widths[] = { 2, 4, 8, 12, 16 };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        assert(qwen4_graph_native_session_batch_check(items, widths[wi], &e, false));
        assert(qwen4_graph_native_session_batch_check(items, widths[wi], &e, true));
    }
    assert(qwen4_graph_native_session_batch_check_rows(items, 16, 48u, &e, true, true));
    assert(!qwen4_graph_native_session_batch_check_rows(items, 16, 49u, &e, true, true));
    {
        ds4_decode_item rep[48];
        for (int i = 0; i < 16; i++) {
            for (int k = 0; k < 3; k++) {
                rep[i * 3 + k] = (ds4_decode_item){ .session = &sessions[i], .token = (i * 3 + k) % 31 + 1 };
            }
        }
        e.tp.rank = 1;
        assert(qwen4_family_batch_supported(rep, 48, &e));
        e.tp.rank = 0;
        assert(!qwen4_family_batch_supported(rep, 48, &e));
        e.tp.rank = 1;
        ds4_decode_item non_contig[3] = {
            { .session = &sessions[0], .token = 1 },
            { .session = &sessions[1], .token = 2 },
            { .session = &sessions[0], .token = 3 },
        };
        assert(!qwen4_family_batch_supported(non_contig, 3, &e));
        ds4_decode_item span4[5] = {
            { .session = &sessions[0], .token = 1 },
            { .session = &sessions[0], .token = 2 },
            { .session = &sessions[0], .token = 3 },
            { .session = &sessions[0], .token = 4 },
            { .session = &sessions[1], .token = 5 },
        };
        assert(!qwen4_family_batch_supported(span4, 5, &e));
        e.tp.rank = 0;
    }
    assert((qwen4_tp_layer_gates(0u) & (1u << DS4_TP_GATE_ATTN)) != 0u);
    assert((qwen4_tp_layer_gates(3u) & (1u << DS4_TP_GATE_ATTN)) != 0u);

    setenv("DS4_QWEN4_TP_BATCH_SPLIT", "0", 1);
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    g_qwen4_tp_split_delta = false;
    arena.tp_delta_split = false;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_delta_split = false;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    g_qwen4_tp_split_attn = false;
    arena.tp_attn_split = false;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_attn_split = false;
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));

    unsetenv("DS4_QWEN4_TP_BATCH_SPLIT");
    g_qwen4_tp_split_delta = true;
    g_qwen4_tp_split_attn = true;
    arena.tp_delta_split = true;
    arena.tp_attn_split = true;
    for (int i = 0; i < QWEN4_SESSION_MEMBERS; i++) {
        sessions[i].qwen4_graph.tp_delta_split = true;
        sessions[i].qwen4_graph.tp_attn_split = true;
    }
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));

    sessions[1].qwen4_graph.tp_head0 = 0u;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    sessions[1].qwen4_graph.tp_head0 = arena.tp_head0;
    sessions[1].qwen4_graph.tp_vh0 = 0u;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    sessions[1].qwen4_graph.tp_vh0 = arena.tp_vh0;
    sessions[1].qwen4_graph.tp_attn_split = false;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    sessions[1].qwen4_graph.tp_attn_split = true;
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));

    arena.tp_vh0 = 1u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_vh0 = 1u;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    arena.tp_vh0 = 4u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_vh0 = 4u;

    arena.tp_head0 = 2u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_head0 = 2u;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    arena.tp_head0 = 4u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_head0 = 4u;

    arena.tp_heads = 3u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_heads = 3u;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    arena.tp_heads = 1u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_heads = 1u;
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));
    arena.tp_heads = 4u;
    for (int i = 0; i < 4; i++) sessions[i].qwen4_graph.tp_heads = 4u;

    arena.qg = t_R;
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    arena.qg = t_qg;
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));

    e.tp.active = false;
    arena.tp_world = 1u;
    arena.tp_rank = 0u;
    arena.tp_attn_split = false;
    arena.tp_delta_split = false;
    for (int i = 0; i < 4; i++) {
        sessions[i].qwen4_graph.tp_world = 1u;
        sessions[i].qwen4_graph.tp_rank = 0u;
        sessions[i].qwen4_graph.tp_attn_split = false;
        sessions[i].qwen4_graph.tp_delta_split = false;
    }
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, false));
    assert(qwen4_graph_native_session_batch_check(items, 4, &e, true));
    setenv("DS4_QWEN4_TP_BATCH_SPLIT", "0", 1);
    assert(!qwen4_graph_native_session_batch_check(items, 4, &e, false));
    unsetenv("DS4_QWEN4_TP_BATCH_SPLIT");

    g_qwen4_tp_split_delta = saved_delta;
    g_qwen4_tp_split_attn = saved_attn;
    ds4_gpu_tensor_free(arena.batch_attn_part);
    ds4_gpu_tensor_free(arena.batch_attn_rows);
    ds4_gpu_tensor_free(arena.batch_gdn_rows);
    ds4_gpu_tensor_free(arena.batch_head_x);
    ds4_gpu_tensor_free(arena.batch_logits);
    ds4_gpu_tensor_free(t_mtp);
    ds4_gpu_tensor_free(t_bounce_in);
    ds4_gpu_tensor_free(t_bounce_out);
    ds4_gpu_tensor_free(t_part);
    ds4_gpu_tensor_free(t_mid);
    ds4_gpu_tensor_free(t_qg);
    ds4_gpu_tensor_free(t_hc_u);
    ds4_gpu_tensor_free(t_R);
    printf("  policy checks (default ON, rollback=0, mismatch, bounds, leader-alone): ok\n");
}

static ds4_qwen4_gpu_graph *test_alloc_workspace(uint32_t cap_tokens, uint32_t ctx_cap) {
    ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
    g->cap_tokens = cap_tokens;
    g->ctx_cap = ctx_cap;
    g->k_blocks = DS4_N_INDEXER_TOP_K / 4u;
    g->n_block_cap = ctx_cap / 4u + 1u;
    g->sel_stride = g->k_blocks * 4u + 4u;
    g->owns_scratch = true;
    assert(qwen4_graph_scratch_alloc(g, cap_tokens));
    uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS];
    qwen4_batch_scratch_sizes(sizes, true, true);
    ds4_gpu_tensor **dst[QWEN4_BATCH_SCRATCH_SLOTS] = {
        &g->batch_logits, &g->batch_head_x, &g->batch_gdn_rows, &g->batch_attn_rows, &g->batch_attn_part,
    };
    assert(qwen4_batch_scratch_reserve(dst, sizes));
    return g;
}

static void test_free_workspace(ds4_qwen4_gpu_graph *g) {
    qwen4_graph_free(g);
    free(g);
}

static __attribute__((noinline)) void test_batch_linear_tp_split_parity(test_arena *a, const ds4_model *m) {
    const uint32_t E = DS4_N_EMBD, K = DS4_N_LIN_K_HEAD, V = DS4_N_LIN_V_HEAD, D = DS4_N_LIN_HEAD_DIM;
    const uint32_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint32_t qk = 2u * K * D;
    const uint32_t hist_rows = DS4_N_LIN_CONV - 1u;
    const uint32_t il = 0u;

    ds4_tensor lin_qkv = test_make_q8_0(a, E, conv_dim, 0.25f);
    ds4_tensor lin_gate = test_make_q8_0(a, E, V * D, 0.25f);
    ds4_tensor lin_out = test_make_q8_0(a, V * D, E, 0.25f);
    ds4_tensor lin_alpha = test_make_f32(a, E, V, -0.25f, 0.25f);
    ds4_tensor lin_beta = test_make_f32(a, E, V, -0.25f, 0.25f);
    ds4_tensor lin_conv = test_make_f32(a, DS4_N_LIN_CONV, conv_dim, -0.4f, 0.4f);
    ds4_tensor lin_a = test_make_f32(a, V, 0u, -1.5f, -0.2f);
    ds4_tensor lin_dt_bias = test_make_f32(a, V, 0u, -0.5f, 0.5f);
    ds4_tensor lin_norm = test_make_f32(a, D, 0u, 0.5f, 1.5f);

    ds4_layer_weights l = {0};
    l.lin_qkv = &lin_qkv;
    l.lin_gate = &lin_gate;
    l.lin_out = &lin_out;
    l.lin_alpha = &lin_alpha;
    l.lin_beta = &lin_beta;
    l.lin_conv = &lin_conv;
    l.lin_a = &lin_a;
    l.lin_dt_bias = &lin_dt_bias;
    l.lin_norm = &lin_norm;

    ds4_engine engine = {0};
    engine.backend = DS4_BACKEND_METAL;

    const uint32_t vh0_of[2] = { 0u, 4u };
    const uint32_t nv_of[2] = { 4u, 2u };
    const uint32_t widths[] = { 2u, 4u, 8u, 12u, 16u };

    for (int mode = 0; mode < 3; mode++) {
        if (mode == 1) setenv("DS4_QWEN4_NO_BATCH_SCAN", "1", 1);
        else unsetenv("DS4_QWEN4_NO_BATCH_SCAN");

        for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
            const uint32_t T = widths[wi];
            ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(QWEN4_SESSION_ROWS, 64u);
            ds4_qwen4_gpu_graph *ws_rk[2] = {
                test_alloc_workspace(QWEN4_SESSION_ROWS, 64u),
                test_alloc_workspace(QWEN4_SESSION_ROWS, 64u),
            };
            ds4_gpu_tensor *saved_rows[2] = { ws_rk[0]->batch_gdn_rows, ws_rk[1]->batch_gdn_rows };
            if (mode == 2) {
                ws_rk[0]->batch_gdn_rows = NULL;
                ws_rk[1]->batch_gdn_rows = NULL;
            }
            for (int rk = 0; rk < 2; rk++) {
                ws_rk[rk]->tp_world = 2u;
                ws_rk[rk]->tp_rank = (uint32_t)rk;
                ws_rk[rk]->tp_delta_split = true;
                ws_rk[rk]->tp_vh0 = vh0_of[rk];
                ws_rk[rk]->tp_vheads = nv_of[rk];
            }

            ds4_session sess_ref[QWEN4_SESSION_MEMBERS];
            ds4_session sess_rk[2][QWEN4_SESSION_MEMBERS];
            ds4_decode_item items_ref[QWEN4_SESSION_MEMBERS];
            ds4_decode_item items_rk[2][QWEN4_SESSION_MEMBERS];
            ds4_qwen4_gpu_graph *rowg_ref[QWEN4_SESSION_MEMBERS];
            ds4_qwen4_gpu_graph *rowg_rk[2][QWEN4_SESSION_MEMBERS];
            memset(sess_ref, 0, sizeof(sess_ref));
            memset(sess_rk, 0, sizeof(sess_rk));

            const uint64_t state_floats = (uint64_t)V * D * D;
            const uint64_t hist_floats = (uint64_t)hist_rows * conv_dim;
            float *init_state = xmalloc((size_t)state_floats * sizeof(float));
            float *init_hist = xmalloc((size_t)hist_floats * sizeof(float));
            float *split_hist = xmalloc((size_t)hist_floats * sizeof(float));

            for (uint32_t i = 0; i < T; i++) {
                for (uint64_t j = 0; j < state_floats; j++) init_state[j] = 0.1f * test_frand();
                for (uint64_t j = 0; j < hist_floats; j++) init_hist[j] = 0.25f * test_frand();

                sess_ref[i].engine = &engine;
                sess_ref[i].qwen4_slot = -1;
                sess_ref[i].qwen4_graph.layer_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
                sess_ref[i].qwen4_graph.layer_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
                assert(sess_ref[i].qwen4_graph.layer_lin_state[il] && sess_ref[i].qwen4_graph.layer_lin_hist[il]);
                assert(ds4_gpu_tensor_write(sess_ref[i].qwen4_graph.layer_lin_state[il], 0, init_state,
                                            state_floats * sizeof(float)));
                assert(ds4_gpu_tensor_write(sess_ref[i].qwen4_graph.layer_lin_hist[il], 0, init_hist,
                                            hist_floats * sizeof(float)));
                items_ref[i] = (ds4_decode_item){ .session = &sess_ref[i], .token = (int)i + 1 };
                rowg_ref[i] = &sess_ref[i].qwen4_graph;

                for (int rk = 0; rk < 2; rk++) {
                    const uint32_t vh0 = vh0_of[rk], nv = nv_of[rk], vloc = nv * D;
                    sess_rk[rk][i].engine = &engine;
                    sess_rk[rk][i].qwen4_slot = -1;
                    sess_rk[rk][i].qwen4_graph.tp_world = 2u;
                    sess_rk[rk][i].qwen4_graph.tp_rank = (uint32_t)rk;
                    sess_rk[rk][i].qwen4_graph.tp_delta_split = true;
                    sess_rk[rk][i].qwen4_graph.tp_vh0 = vh0;
                    sess_rk[rk][i].qwen4_graph.tp_vheads = nv;
                    sess_rk[rk][i].qwen4_graph.layer_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
                    sess_rk[rk][i].qwen4_graph.layer_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
                    assert(sess_rk[rk][i].qwen4_graph.layer_lin_state[il] &&
                           sess_rk[rk][i].qwen4_graph.layer_lin_hist[il]);
                    assert(ds4_gpu_tensor_write(sess_rk[rk][i].qwen4_graph.layer_lin_state[il], 0,
                                                init_state + (uint64_t)vh0 * D * D,
                                                (uint64_t)nv * D * D * sizeof(float)));
                    for (uint32_t r = 0; r < hist_rows; r++) {
                        memcpy(split_hist + (uint64_t)r * qk, init_hist + (uint64_t)r * conv_dim,
                               qk * sizeof(float));
                        memcpy(split_hist + (uint64_t)hist_rows * qk + (uint64_t)r * vloc,
                               init_hist + (uint64_t)r * conv_dim + qk + (uint64_t)vh0 * D,
                               vloc * sizeof(float));
                    }
                    assert(ds4_gpu_tensor_write(sess_rk[rk][i].qwen4_graph.layer_lin_hist[il], 0, split_hist,
                                                (uint64_t)hist_rows * (qk + vloc) * sizeof(float)));
                    items_rk[rk][i] = (ds4_decode_item){ .session = &sess_rk[rk][i], .token = (int)i + 1 };
                    rowg_rk[rk][i] = &sess_rk[rk][i].qwen4_graph;
                }
            }
            free(split_hist);
            free(init_hist);
            free(init_state);

            qwen4_batch_tiles vt_ref = {0};
            qwen4_batch_row views_ref[QWEN4_SESSION_MEMBERS] = {0};
            qwen4_batch_row views_rk[2][QWEN4_SESSION_MEMBERS] = {0};
            assert(qwen4_batch_tiles_init(&vt_ref, ws_ref, T, false, true, false, false));
            assert(qwen4_batch_rows_build(views_ref, (int)T, ws_ref, false, true, false));
            for (int rk = 0; rk < 2; rk++)
                assert(qwen4_batch_rows_build(views_rk[rk], (int)T, ws_rk[rk], false, true, false));

            float *x_in = xmalloc((size_t)T * E * sizeof(float));
            float *blk_ref = xmalloc((size_t)T * E * sizeof(float));
            float *blk_r0 = xmalloc((size_t)T * E * sizeof(float));
            float *blk_r1 = xmalloc((size_t)T * E * sizeof(float));
            float *blk_sum = xmalloc((size_t)T * E * sizeof(float));

            for (int step = 0; step < 3; step++) {
                for (uint64_t j = 0; j < (uint64_t)T * E; j++) x_in[j] = 0.5f * test_frand();
                assert(ds4_gpu_tensor_write(ws_ref->mixed, 0, x_in, (uint64_t)T * E * sizeof(float)));
                assert(ds4_gpu_tensor_write(ws_rk[0]->mixed, 0, x_in, (uint64_t)T * E * sizeof(float)));
                assert(ds4_gpu_tensor_write(ws_rk[1]->mixed, 0, x_in, (uint64_t)T * E * sizeof(float)));

                bool combined = true;
                assert(ds4_gpu_begin_commands());
                assert(qwen4_batch_linear(items_ref, (int)T, views_ref, rowg_ref, ws_ref, m, &l, il, T,
                                          false, &combined, &vt_ref));
                assert(!combined);
                assert(ds4_gpu_end_commands());

                for (int rk = 0; rk < 2; rk++) {
                    bool rk_combined = true;
                    assert(ds4_gpu_begin_commands());
                    assert(qwen4_batch_linear(items_rk[rk], (int)T, views_rk[rk], rowg_rk[rk], ws_rk[rk], m, &l,
                                              il, T, true, &rk_combined, NULL));
                    assert(!rk_combined);
                    assert(ds4_gpu_end_commands());
                }

                assert(ds4_gpu_tensor_read(ws_ref->blk, 0, blk_ref, (uint64_t)T * E * sizeof(float)));
                assert(ds4_gpu_tensor_read(ws_rk[0]->blk, 0, blk_r0, (uint64_t)T * E * sizeof(float)));
                assert(ds4_gpu_tensor_read(ws_rk[1]->blk, 0, blk_r1, (uint64_t)T * E * sizeof(float)));
                double r0_sq = 0.0, r1_sq = 0.0;
                for (uint64_t j = 0; j < (uint64_t)T * E; j++) {
                    blk_sum[j] = blk_r0[j] + blk_r1[j];
                    r0_sq += (double)blk_r0[j] * (double)blk_r0[j];
                    r1_sq += (double)blk_r1[j] * (double)blk_r1[j];
                }
                assert(sqrt(r0_sq) > 0.05 && sqrt(r1_sq) > 0.05);
                char label[128];
                snprintf(label, sizeof(label), "batch linear TP split T=%u step=%d mode=%d", T, step, mode);
                test_check_close(label, blk_sum, blk_ref, (uint64_t)T * E, 5e-4f, 0.1f);
            }

            float *st_ref = xmalloc((size_t)state_floats * sizeof(float));
            float *st_got = xmalloc((size_t)state_floats * sizeof(float));
            float *h_ref = xmalloc((size_t)hist_floats * sizeof(float));
            float *h_got = xmalloc((size_t)hist_floats * sizeof(float));
            float *h_want = xmalloc((size_t)hist_floats * sizeof(float));
            for (uint32_t i = 0; i < T; i++) {
                assert(ds4_gpu_tensor_read(sess_ref[i].qwen4_graph.layer_lin_state[il], 0, st_ref,
                                           state_floats * sizeof(float)));
                assert(ds4_gpu_tensor_read(sess_ref[i].qwen4_graph.layer_lin_hist[il], 0, h_ref,
                                           hist_floats * sizeof(float)));
                for (int rk = 0; rk < 2; rk++) {
                    const uint32_t vh0 = vh0_of[rk], nv = nv_of[rk], vloc = nv * D;
                    assert(ds4_gpu_tensor_read(sess_rk[rk][i].qwen4_graph.layer_lin_state[il], 0, st_got,
                                               (uint64_t)nv * D * D * sizeof(float)));
                    test_check_close("batch linear state slice", st_got, st_ref + (uint64_t)vh0 * D * D,
                                     (uint64_t)nv * D * D, 5e-4f, 0.05f);
                    assert(ds4_gpu_tensor_read(sess_rk[rk][i].qwen4_graph.layer_lin_hist[il], 0, h_got,
                                               (uint64_t)hist_rows * (qk + vloc) * sizeof(float)));
                    for (uint32_t r = 0; r < hist_rows; r++) {
                        memcpy(h_want + (uint64_t)r * qk, h_ref + (uint64_t)r * conv_dim, qk * sizeof(float));
                        memcpy(h_want + (uint64_t)hist_rows * qk + (uint64_t)r * vloc,
                               h_ref + (uint64_t)r * conv_dim + qk + (uint64_t)vh0 * D, vloc * sizeof(float));
                    }
                    test_check_close("batch linear two-plane hist", h_got, h_want,
                                     (uint64_t)hist_rows * (qk + vloc), 1e-4f, 0.05f);
                }
            }
            free(h_want);
            free(h_got);
            free(h_ref);
            free(st_got);
            free(st_ref);
            free(blk_sum);
            free(blk_r1);
            free(blk_r0);
            free(blk_ref);
            free(x_in);

            qwen4_batch_rows_free(views_ref, (int)T);
            for (int rk = 0; rk < 2; rk++) qwen4_batch_rows_free(views_rk[rk], (int)T);
            qwen4_batch_tiles_free(&vt_ref);
            for (uint32_t i = 0; i < T; i++) {
                ds4_gpu_tensor_free(sess_ref[i].qwen4_graph.layer_lin_state[il]);
                ds4_gpu_tensor_free(sess_ref[i].qwen4_graph.layer_lin_hist[il]);
                for (int rk = 0; rk < 2; rk++) {
                    ds4_gpu_tensor_free(sess_rk[rk][i].qwen4_graph.layer_lin_state[il]);
                    ds4_gpu_tensor_free(sess_rk[rk][i].qwen4_graph.layer_lin_hist[il]);
                }
            }
            ws_rk[0]->batch_gdn_rows = saved_rows[0];
            ws_rk[1]->batch_gdn_rows = saved_rows[1];
            test_free_workspace(ws_rk[1]);
            test_free_workspace(ws_rk[0]);
            test_free_workspace(ws_ref);
        }
    }

    unsetenv("DS4_QWEN4_NO_BATCH_SCAN");
    printf("  batch linear TP split parity (B=2,4,8,12,16 x 3 steps, rows2 + no-scan + per-member): ok\n");
}

static __attribute__((noinline)) void test_batch_attention_tp_split_parity(test_arena *a, const ds4_model *m, uint32_t world) {
    const uint32_t E = DS4_N_EMBD, H = DS4_N_HEAD, Hkv = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM;
    const uint32_t Hi = DS4_N_INDEXER_HEAD, Di = DS4_N_INDEXER_HEAD_DIM;
    const uint32_t q_dim = H * D, kv_dim = Hkv * D, iq_dim = Hi * Di;
    const uint32_t tp_heads = H / world;
    const uint32_t ratio = 4u, il = 3u, ctx_cap = 80u, n_bk_cap = ctx_cap / ratio + 1u;

    ds4_tensor attn_q = test_make_q8_0(a, E, 2u * q_dim, 0.25f);
    ds4_tensor attn_output = test_make_q8_0(a, q_dim, E, 0.25f);
    ds4_tensor attn_k = test_make_f32(a, E, kv_dim, -0.25f, 0.25f);
    ds4_tensor attn_v = test_make_f32(a, E, kv_dim, -0.25f, 0.25f);
    ds4_tensor indexer_q_proj = test_make_f32(a, E, iq_dim, -0.25f, 0.25f);
    ds4_tensor indexer_k_proj = test_make_f32(a, E, Di, -0.25f, 0.25f);
    ds4_tensor attn_q_norm = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor attn_k_norm = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor indexer_q_norm = test_make_f32(a, Di, 0u, 0.5f, 1.5f);
    ds4_tensor indexer_k_norm = test_make_f32(a, Di, 0u, 0.5f, 1.5f);

    ds4_layer_weights l = {0};
    l.attn_q = &attn_q;
    l.attn_output = &attn_output;
    l.attn_k = &attn_k;
    l.attn_v = &attn_v;
    l.indexer_q_proj = &indexer_q_proj;
    l.indexer_k_proj = &indexer_k_proj;
    l.attn_q_norm = &attn_q_norm;
    l.attn_k_norm = &attn_k_norm;
    l.indexer_q_norm = &indexer_q_norm;
    l.indexer_k_norm = &indexer_k_norm;

    const uint32_t widths[] = { 2u, 4u, 8u, 12u, 16u };
    const uint32_t base_pos[4] = { 3u, 7u, 19u, 55u };

    for (int fallback = 0; fallback < 2; fallback++) {
        if (fallback) setenv("DS4_QWEN4_NO_BATCH_ATTN", "1", 1);
        else unsetenv("DS4_QWEN4_NO_BATCH_ATTN");

        for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
            const uint32_t T = widths[wi];
            ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(QWEN4_SESSION_ROWS, ctx_cap);
            ds4_qwen4_gpu_graph *ws_rk[4] = {0};
            for (uint32_t rk = 0; rk < world; rk++) {
                ws_rk[rk] = test_alloc_workspace(QWEN4_SESSION_ROWS, ctx_cap);
                ws_rk[rk]->tp_world = world;
                ws_rk[rk]->tp_rank = rk;
                ws_rk[rk]->tp_attn_split = true;
                ws_rk[rk]->tp_head0 = rk * tp_heads;
                ws_rk[rk]->tp_heads = tp_heads;
            }

            ds4_qwen4_gpu_graph sess_ref[QWEN4_SESSION_MEMBERS];
            ds4_qwen4_gpu_graph sess_rk[4][QWEN4_SESSION_MEMBERS];
            ds4_qwen4_gpu_graph *rowg_ref[QWEN4_SESSION_MEMBERS];
            ds4_qwen4_gpu_graph *rowg_rk[4][QWEN4_SESSION_MEMBERS];
            memset(sess_ref, 0, sizeof(sess_ref));
            memset(sess_rk, 0, sizeof(sess_rk));

            const uint64_t kv_bytes = (uint64_t)ctx_cap * kv_dim * 2u;
            const uint64_t ik_bytes = (uint64_t)ctx_cap * Di * sizeof(float);
            const uint64_t bk_bytes = (uint64_t)n_bk_cap * Di * 2u;
            const uint64_t pos3_bytes = (uint64_t)ctx_cap * 16u;
            uint16_t *kh0 = xmalloc((size_t)kv_bytes);
            uint16_t *vh0 = xmalloc((size_t)kv_bytes);
            uint16_t *bh0 = xmalloc((size_t)bk_bytes);
            float *ikh0 = xmalloc((size_t)ik_bytes);
            uint32_t *p3 = xcalloc((size_t)ctx_cap * 4u, sizeof(uint32_t));
            for (uint32_t p = 0; p < ctx_cap; p++) p3[p * 4u] = p3[p * 4u + 1u] = p3[p * 4u + 2u] = p;

            for (uint32_t i = 0; i < T; i++) {
                for (uint64_t j = 0; j < (uint64_t)ctx_cap * kv_dim; j++) {
                    kh0[j] = test_f32_to_f16(test_frand());
                    vh0[j] = test_f32_to_f16(test_frand());
                }
                for (uint64_t j = 0; j < (uint64_t)n_bk_cap * Di; j++) bh0[j] = test_f32_to_f16(test_frand());
                for (uint64_t j = 0; j < (uint64_t)ctx_cap * Di; j++) ikh0[j] = test_frand();

                ds4_qwen4_gpu_graph *rg = &sess_ref[i];
                *rg = *ws_ref;
                rg->owns_scratch = false;
                rg->pos = base_pos[i % 4u];
                rg->layer_k_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                rg->layer_v_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                rg->layer_ik_cache[il] = ds4_gpu_tensor_alloc(ik_bytes);
                rg->layer_block_key[il] = ds4_gpu_tensor_alloc(bk_bytes);
                rg->pos3 = ds4_gpu_tensor_alloc(pos3_bytes);
                assert(rg->layer_k_cache[il] && rg->layer_v_cache[il] && rg->layer_ik_cache[il] &&
                       rg->layer_block_key[il] && rg->pos3);
                assert(ds4_gpu_tensor_write(rg->layer_k_cache[il], 0, kh0, kv_bytes) &&
                       ds4_gpu_tensor_write(rg->layer_v_cache[il], 0, vh0, kv_bytes) &&
                       ds4_gpu_tensor_write(rg->layer_ik_cache[il], 0, ikh0, ik_bytes) &&
                       ds4_gpu_tensor_write(rg->layer_block_key[il], 0, bh0, bk_bytes) &&
                       ds4_gpu_tensor_write(rg->pos3, 0, p3, pos3_bytes));
                rowg_ref[i] = rg;

                for (uint32_t rk = 0; rk < world; rk++) {
                    ds4_qwen4_gpu_graph *sg = &sess_rk[rk][i];
                    *sg = *ws_rk[rk];
                    sg->owns_scratch = false;
                    sg->pos = base_pos[i % 4u];
                    sg->layer_k_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                    sg->layer_v_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                    sg->layer_ik_cache[il] = ds4_gpu_tensor_alloc(ik_bytes);
                    sg->layer_block_key[il] = ds4_gpu_tensor_alloc(bk_bytes);
                    sg->pos3 = ds4_gpu_tensor_alloc(pos3_bytes);
                    assert(sg->layer_k_cache[il] && sg->layer_v_cache[il] && sg->layer_ik_cache[il] &&
                           sg->layer_block_key[il] && sg->pos3);
                    assert(ds4_gpu_tensor_write(sg->layer_k_cache[il], 0, kh0, kv_bytes) &&
                           ds4_gpu_tensor_write(sg->layer_v_cache[il], 0, vh0, kv_bytes) &&
                           ds4_gpu_tensor_write(sg->layer_ik_cache[il], 0, ikh0, ik_bytes) &&
                           ds4_gpu_tensor_write(sg->layer_block_key[il], 0, bh0, bk_bytes) &&
                           ds4_gpu_tensor_write(sg->pos3, 0, p3, pos3_bytes));
                    rowg_rk[rk][i] = sg;
                }
            }
            free(p3);
            free(ikh0);
            free(bh0);
            free(vh0);
            free(kh0);

            qwen4_batch_tiles vt_ref = {0};
            qwen4_batch_tiles vt_rk[4];
            memset(vt_rk, 0, sizeof(vt_rk));
            qwen4_batch_row views_ref[QWEN4_SESSION_MEMBERS] = {0};
            qwen4_batch_row views_rk[4][QWEN4_SESSION_MEMBERS] = {0};
            assert(qwen4_batch_tiles_init(&vt_ref, ws_ref, T, false, true, false, false));
            assert(qwen4_batch_rows_build(views_ref, (int)T, ws_ref, false, false, true));
            for (uint32_t rk = 0; rk < world; rk++) {
                assert(qwen4_batch_tiles_init(&vt_rk[rk], ws_rk[rk], T, false, true, false, false));
                assert(qwen4_batch_rows_build(views_rk[rk], (int)T, ws_rk[rk], false, false, true));
            }

            float *x_in = xmalloc((size_t)T * E * sizeof(float));
            float *blk_ref = xmalloc((size_t)T * E * sizeof(float));
            float *blk_rk = xmalloc((size_t)T * E * sizeof(float));
            float *blk_sum = xmalloc((size_t)T * E * sizeof(float));

            for (int step = 0; step < 2; step++) {
                for (uint64_t j = 0; j < (uint64_t)T * E; j++) x_in[j] = 0.5f * test_frand();
                assert(ds4_gpu_tensor_write(ws_ref->mixed, 0, x_in, (uint64_t)T * E * sizeof(float)));
                for (uint32_t rk = 0; rk < world; rk++)
                    assert(ds4_gpu_tensor_write(ws_rk[rk]->mixed, 0, x_in, (uint64_t)T * E * sizeof(float)));

                ds4_gpu_qwen4_set_attn_kv_window(0u, 0u);
                bool combined = true;
                assert(ds4_gpu_begin_commands());
                assert(qwen4_batch_attention((int)T, rowg_ref, views_ref, ws_ref, m, &l, il, T,
                                             false, &combined, &vt_ref));
                assert(!combined);
                assert(ds4_gpu_end_commands());
                assert(ds4_gpu_tensor_read(ws_ref->blk, 0, blk_ref, (uint64_t)T * E * sizeof(float)));

                memset(blk_sum, 0, (size_t)T * E * sizeof(float));
                for (uint32_t rk = 0; rk < world; rk++) {
                    bool rk_combined = true;
                    assert(ds4_gpu_begin_commands());
                    assert(qwen4_batch_attention((int)T, rowg_rk[rk], views_rk[rk], ws_rk[rk], m, &l, il, T,
                                                 true, &rk_combined, &vt_rk[rk]));
                    assert(!rk_combined);
                    assert(ds4_gpu_end_commands());
                    assert(ds4_gpu_tensor_read(ws_rk[rk]->blk, 0, blk_rk, (uint64_t)T * E * sizeof(float)));
                    double rk_sq = 0.0;
                    for (uint64_t j = 0; j < (uint64_t)T * E; j++) {
                        blk_sum[j] += blk_rk[j];
                        rk_sq += (double)blk_rk[j] * (double)blk_rk[j];
                    }
                    assert(sqrt(rk_sq) > 0.05);
                }
                char label[128];
                snprintf(label, sizeof(label), "batch attn TP split world=%u T=%u step=%d fallback=%d",
                         world, T, step, fallback);
                test_check_close(label, blk_sum, blk_ref, (uint64_t)T * E, 5e-4f, 0.1f);

                for (uint32_t i = 0; i < T; i++) {
                    for (uint32_t rk = 0; rk < world; rk++) {
                        test_check_bytes_equal("k cache", rowg_ref[i]->layer_k_cache[il],
                                               rowg_rk[rk][i]->layer_k_cache[il], kv_bytes);
                        test_check_bytes_equal("v cache", rowg_ref[i]->layer_v_cache[il],
                                               rowg_rk[rk][i]->layer_v_cache[il], kv_bytes);
                        test_check_bytes_equal("ik cache", rowg_ref[i]->layer_ik_cache[il],
                                               rowg_rk[rk][i]->layer_ik_cache[il], ik_bytes);
                        test_check_bytes_equal("block key", rowg_ref[i]->layer_block_key[il],
                                               rowg_rk[rk][i]->layer_block_key[il], bk_bytes);
                        rowg_rk[rk][i]->pos++;
                    }
                    rowg_ref[i]->pos++;
                }
            }

            free(blk_sum);
            free(blk_rk);
            free(blk_ref);
            free(x_in);
            qwen4_batch_rows_free(views_ref, (int)T);
            qwen4_batch_tiles_free(&vt_ref);
            for (uint32_t rk = 0; rk < world; rk++) {
                qwen4_batch_rows_free(views_rk[rk], (int)T);
                qwen4_batch_tiles_free(&vt_rk[rk]);
            }
            for (uint32_t i = 0; i < T; i++) {
                ds4_gpu_tensor_free(sess_ref[i].layer_k_cache[il]);
                ds4_gpu_tensor_free(sess_ref[i].layer_v_cache[il]);
                ds4_gpu_tensor_free(sess_ref[i].layer_ik_cache[il]);
                ds4_gpu_tensor_free(sess_ref[i].layer_block_key[il]);
                ds4_gpu_tensor_free(sess_ref[i].pos3);
                for (uint32_t rk = 0; rk < world; rk++) {
                    ds4_gpu_tensor_free(sess_rk[rk][i].layer_k_cache[il]);
                    ds4_gpu_tensor_free(sess_rk[rk][i].layer_v_cache[il]);
                    ds4_gpu_tensor_free(sess_rk[rk][i].layer_ik_cache[il]);
                    ds4_gpu_tensor_free(sess_rk[rk][i].layer_block_key[il]);
                    ds4_gpu_tensor_free(sess_rk[rk][i].pos3);
                }
            }
            for (uint32_t rk = 0; rk < world; rk++) test_free_workspace(ws_rk[rk]);
            test_free_workspace(ws_ref);
        }
    }

    unsetenv("DS4_QWEN4_NO_BATCH_ATTN");
    ds4_gpu_qwen4_set_attn_kv_window(0u, 0u);
    printf("  batch attention TP split parity (world=%u, B=2,4,8,12,16 x 2 steps, rows + fallback): ok\n", world);
}

static __attribute__((noinline)) void test_batch_vocab_split_and_attn_combine(test_arena *a, const ds4_model *m) {
    ds4_qwen4_gpu_graph g = {0};
    g.tp_world = 2u;
    g.tp_vocab_v0 = 0u;
    g.tp_vocab_nv = DS4_N_VOCAB / 2u;
    unsetenv("DS4_QWEN4_TP_BATCH_VOCAB_SPLIT");
    assert(qwen4_batch_vocab_rows(&g, 1u) == DS4_N_VOCAB);
    assert(qwen4_batch_vocab_rows(&g, 2u) == g.tp_vocab_nv);
    assert(qwen4_batch_vocab_rows(&g, 4u) == g.tp_vocab_nv);
    assert(qwen4_batch_vocab_rows(&g, 8u) == g.tp_vocab_nv);
    assert(qwen4_batch_vocab_rows(&g, 12u) == g.tp_vocab_nv);
    assert(qwen4_batch_vocab_rows(&g, 16u) == g.tp_vocab_nv);
    setenv("DS4_QWEN4_TP_BATCH_VOCAB_SPLIT", "0", 1);
    assert(qwen4_batch_vocab_rows(&g, 2u) == DS4_N_VOCAB);
    assert(qwen4_batch_vocab_rows(&g, 8u) == DS4_N_VOCAB);
    assert(qwen4_batch_vocab_rows(&g, 16u) == g.tp_vocab_nv);
    unsetenv("DS4_QWEN4_TP_BATCH_VOCAB_SPLIT");
    g.tp_vocab_v0 = DS4_N_VOCAB - 4u;
    g.tp_vocab_nv = 8u;
    assert(qwen4_batch_vocab_rows(&g, 4u) == DS4_N_VOCAB);

    const uint32_t E = DS4_N_EMBD, H = DS4_N_HEAD, Hkv = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM;
    const uint32_t Hi = DS4_N_INDEXER_HEAD, Di = DS4_N_INDEXER_HEAD_DIM, T = 4u, il = 3u, ctx_cap = 32u;
    const uint64_t mark = a->used;
    ds4_tensor attn_q = test_make_q8_0(a, E, 2u * H * D, 0.15f);
    ds4_tensor attn_k = test_make_q8_0(a, E, Hkv * D, 0.15f);
    ds4_tensor attn_v = test_make_q8_0(a, E, Hkv * D, 0.15f);
    ds4_tensor attn_out = test_make_q8_0(a, H * D, E, 0.15f);
    ds4_tensor idx_q = test_make_q8_0(a, E, Hi * Di, 0.15f);
    ds4_tensor idx_k = test_make_q8_0(a, E, Di, 0.15f);
    ds4_tensor g_q = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor g_k = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor g_iq = test_make_f32(a, Di, 0u, 0.5f, 1.5f);
    ds4_tensor g_ik = test_make_f32(a, Di, 0u, 0.5f, 1.5f);
    ds4_layer_weights l = {0};
    l.attn_q = &attn_q; l.attn_k = &attn_k; l.attn_v = &attn_v; l.attn_output = &attn_out;
    l.indexer_q_proj = &idx_q; l.indexer_k_proj = &idx_k;
    l.attn_q_norm = &g_q; l.attn_k_norm = &g_k; l.indexer_q_norm = &g_iq; l.indexer_k_norm = &g_ik;

    ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(QWEN4_SESSION_ROWS, ctx_cap);
    ds4_qwen4_gpu_graph *ws_fus = test_alloc_workspace(QWEN4_SESSION_ROWS, ctx_cap);
    ds4_qwen4_gpu_graph sref[4], sfus[4];
    ds4_qwen4_gpu_graph *rg_ref[4], *rg_fus[4];
    memset(sref, 0, sizeof(sref)); memset(sfus, 0, sizeof(sfus));
    const uint64_t kv_bytes = (uint64_t)ctx_cap * Hkv * D * sizeof(uint16_t);
    const uint64_t ik_bytes = (uint64_t)ctx_cap * Di * sizeof(float);
    const uint64_t bk_bytes = (uint64_t)(ctx_cap / 4u + 1u) * Di * sizeof(uint16_t);
    const uint64_t p3_bytes = (uint64_t)ctx_cap * 4u * sizeof(uint32_t);
    uint32_t *p3 = xcalloc((size_t)ctx_cap * 4u, sizeof(uint32_t));
    for (uint32_t p = 0; p < ctx_cap; p++) { p3[4u * p] = p; p3[4u * p + 1u] = p; p3[4u * p + 2u] = p; }
    for (uint32_t i = 0; i < T; i++) {
        ds4_qwen4_gpu_graph *arr[2] = { &sref[i], &sfus[i] };
        for (int k = 0; k < 2; k++) {
            arr[k]->ctx_cap = ctx_cap; arr[k]->pos = 3u + i;
            arr[k]->layer_k_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
            arr[k]->layer_v_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
            arr[k]->layer_ik_cache[il] = ds4_gpu_tensor_alloc(ik_bytes);
            arr[k]->layer_block_key[il] = ds4_gpu_tensor_alloc(bk_bytes);
            arr[k]->pos3 = ds4_gpu_tensor_alloc(p3_bytes);
            assert(ds4_gpu_tensor_fill_f32(arr[k]->layer_k_cache[il], 0.0f, kv_bytes / 4u) &&
                   ds4_gpu_tensor_fill_f32(arr[k]->layer_v_cache[il], 0.0f, kv_bytes / 4u) &&
                   ds4_gpu_tensor_fill_f32(arr[k]->layer_ik_cache[il], 0.0f, ik_bytes / 4u) &&
                   ds4_gpu_tensor_fill_f32(arr[k]->layer_block_key[il], 0.0f, bk_bytes / 4u) &&
                   ds4_gpu_tensor_write(arr[k]->pos3, 0, p3, p3_bytes));
        }
        rg_ref[i] = &sref[i]; rg_fus[i] = &sfus[i];
    }
    free(p3);
    const uint64_t R_n = (uint64_t)T * DS4_N_HC * E;
    const uint64_t inj_n = (uint64_t)T * DS4_N_HC * DS4_QWEN4_HC_CHUNKS * DS4_N_HC;
    float *R0 = xmalloc((size_t)R_n * sizeof(float)), *inj0 = xmalloc((size_t)inj_n * sizeof(float));
    float *xin = xmalloc((size_t)T * E * sizeof(float));
    for (uint64_t i = 0; i < R_n; i++) R0[i] = 0.5f * test_frand();
    for (uint64_t i = 0; i < inj_n; i++) inj0[i] = 0.1f * test_frand();
    for (uint64_t i = 0; i < (uint64_t)T * E; i++) xin[i] = 0.5f * test_frand();
    assert(ds4_gpu_tensor_write(ws_ref->R, 0, R0, R_n * 4u) && ds4_gpu_tensor_write(ws_fus->R, 0, R0, R_n * 4u));
    assert(ds4_gpu_tensor_write(ws_ref->inj, 0, inj0, inj_n * 4u) && ds4_gpu_tensor_write(ws_fus->inj, 0, inj0, inj_n * 4u));
    assert(ds4_gpu_tensor_write(ws_ref->mixed, 0, xin, (uint64_t)T * E * 4u) &&
           ds4_gpu_tensor_write(ws_fus->mixed, 0, xin, (uint64_t)T * E * 4u));

    qwen4_batch_tiles vt_ref = {0}, vt_fus = {0};
    qwen4_batch_row vw_ref[4] = {0}, vw_fus[4] = {0};
    assert(qwen4_batch_tiles_init(&vt_ref, ws_ref, T, false, true, false, false) &&
           qwen4_batch_tiles_init(&vt_fus, ws_fus, T, false, true, false, false) &&
           qwen4_batch_rows_build(vw_ref, (int)T, ws_ref, false, false, true) &&
           qwen4_batch_rows_build(vw_fus, (int)T, ws_fus, false, false, true));

    bool c_ref = true, c_fus = false;
    assert(ds4_gpu_begin_commands() &&
           qwen4_batch_attention((int)T, rg_ref, vw_ref, ws_ref, m, &l, il, T, false, &c_ref, &vt_ref) &&
           !c_ref &&
           ds4_gpu_qwen4_hc_combine_tensor(ws_ref->R, ws_ref->blk, ws_ref->inj, T, E, DS4_N_HC) != 0 &&
           ds4_gpu_end_commands());
    assert(ds4_gpu_begin_commands() &&
           qwen4_batch_attention((int)T, rg_fus, vw_fus, ws_fus, m, &l, il, T, true, &c_fus, &vt_fus) &&
           c_fus &&
           ds4_gpu_end_commands());
    float *got_R = xmalloc((size_t)R_n * sizeof(float)), *want_R = xmalloc((size_t)R_n * sizeof(float));
    assert(ds4_gpu_tensor_read(ws_fus->R, 0, got_R, R_n * 4u) && ds4_gpu_tensor_read(ws_ref->R, 0, want_R, R_n * 4u));
    test_check_close("solo attn fused hc_combine R", got_R, want_R, R_n, 2e-5f, 0.1f);

    free(want_R); free(got_R); free(xin); free(inj0); free(R0);
    qwen4_batch_rows_free(vw_fus, (int)T); qwen4_batch_rows_free(vw_ref, (int)T);
    qwen4_batch_tiles_free(&vt_fus); qwen4_batch_tiles_free(&vt_ref);
    for (uint32_t i = 0; i < T; i++) {
        ds4_gpu_tensor_free(sref[i].layer_k_cache[il]); ds4_gpu_tensor_free(sref[i].layer_v_cache[il]);
        ds4_gpu_tensor_free(sref[i].layer_ik_cache[il]); ds4_gpu_tensor_free(sref[i].layer_block_key[il]);
        ds4_gpu_tensor_free(sref[i].pos3);
        ds4_gpu_tensor_free(sfus[i].layer_k_cache[il]); ds4_gpu_tensor_free(sfus[i].layer_v_cache[il]);
        ds4_gpu_tensor_free(sfus[i].layer_ik_cache[il]); ds4_gpu_tensor_free(sfus[i].layer_block_key[il]);
        ds4_gpu_tensor_free(sfus[i].pos3);
    }
    test_free_workspace(ws_fus); test_free_workspace(ws_ref);
    a->used = mark;
    {
        const uint64_t hc_mark = a->used;
        const uint32_t T16 = 16u, hc = DS4_N_HC, rank = DS4_N_HC_LOWRANK;
        ds4_tensor hc_norm = test_make_f32(a, E * hc, 0u, 0.5f, 1.5f);
        ds4_tensor hc_down = test_make_f16(a, E * hc, rank, 0.1f);
        ds4_tensor hc_up = test_make_f16(a, rank, E * hc, 0.1f);
        ds4_tensor hc_inj = test_make_f16(a, E * hc, hc, 0.1f);
        ds4_qwen4_gpu_graph *ws_a = test_alloc_workspace(QWEN4_SESSION_ROWS, 32u);
        ds4_qwen4_gpu_graph *ws_b = test_alloc_workspace(QWEN4_SESSION_ROWS, 32u);
        const uint64_t r16_n = (uint64_t)T16 * hc * E;
        const uint64_t m16_n = (uint64_t)T16 * E;
        float *r16 = xmalloc((size_t)r16_n * sizeof(float));
        for (uint64_t i = 0; i < r16_n; i++) r16[i] = 0.5f * test_frand();
        assert(ds4_gpu_tensor_write(ws_a->R, 0, r16, r16_n * 4u) &&
               ds4_gpu_tensor_write(ws_b->R, 0, r16, r16_n * 4u));
        qwen4_batch_tiles vt_a = {0}, vt_b = {0};
        assert(qwen4_batch_tiles_init(&vt_a, ws_a, T16, false, true, false, false) &&
               qwen4_batch_tiles_init(&vt_b, ws_b, T16, false, true, false, false));
        setenv("DS4_QWEN4_HC_MIX_VEC4", "0", 1);
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_hc_mix(ws_a, m, &hc_norm, &hc_down, &hc_up, &hc_inj, T16, &vt_a, false) &&
               ds4_gpu_end_commands());
        setenv("DS4_QWEN4_HC_MIX_VEC4", "1", 1);
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_hc_mix(ws_b, m, &hc_norm, &hc_down, &hc_up, &hc_inj, T16, &vt_b, false) &&
               ds4_gpu_end_commands());
        unsetenv("DS4_QWEN4_HC_MIX_VEC4");
        float *got_m = xmalloc((size_t)m16_n * sizeof(float)), *want_m = xmalloc((size_t)m16_n * sizeof(float));
        assert(ds4_gpu_tensor_read(ws_b->mixed, 0, got_m, m16_n * 4u) &&
               ds4_gpu_tensor_read(ws_a->mixed, 0, want_m, m16_n * 4u));
        test_check_close("B=16 single-pass hc_mix mixed", got_m, want_m, m16_n, 2e-5f, 0.1f);
        free(want_m); free(got_m); free(r16);
        qwen4_batch_tiles_free(&vt_b); qwen4_batch_tiles_free(&vt_a);
        test_free_workspace(ws_b); test_free_workspace(ws_a);
        a->used = hc_mark;
    }
    printf("  TP batch vocab split policy + solo attn fused hc_combine + B=16 hc_mix parity: ok\n");
}

static __attribute__((noinline)) void test_batch_mtp_prime_wave_parity(test_arena *a, const ds4_model *m) {
    const uint64_t mark = a->used;
    const uint32_t saved_nextn = g_ds4_shape.n_nextn_predict;
    g_ds4_shape.n_nextn_predict = 1u;
    const uint32_t il = DS4_N_LAYER - 1u;
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, rank = DS4_N_HC_LOWRANK;
    const uint32_t Hkv = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM, Di = DS4_N_INDEXER_HEAD_DIM, ctx_cap = 32u;

    ds4_tensor tok_embd = test_make_f32(a, E, DS4_N_VOCAB, -0.5f, 0.5f);
    ds4_tensor enorm = test_make_f32(a, E, 0u, 0.5f, 1.5f);
    ds4_tensor hnorm = test_make_f32(a, E * hc, 0u, 0.5f, 1.5f);
    ds4_tensor eh_proj = test_make_q8_0(a, 2u * E, E, 0.15f);
    ds4_tensor hc_norm = test_make_f32(a, E * hc, 0u, 0.5f, 1.5f);
    ds4_tensor hc_down = test_make_f16(a, E * hc, rank, 0.1f);
    ds4_tensor hc_up = test_make_f16(a, rank, E * hc, 0.1f);
    ds4_tensor hc_inj = test_make_f16(a, E * hc, hc, 0.1f);
    ds4_tensor attn_k = test_make_q8_0(a, E, Hkv * D, 0.15f);
    ds4_tensor attn_v = test_make_q8_0(a, E, Hkv * D, 0.15f);
    ds4_tensor idx_k = test_make_q8_0(a, E, Di, 0.15f);
    ds4_tensor g_q = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor g_k = test_make_f32(a, D, 0u, 0.5f, 1.5f);
    ds4_tensor g_iq = test_make_f32(a, Di, 0u, 0.5f, 1.5f);
    ds4_tensor g_ik = test_make_f32(a, Di, 0u, 0.5f, 1.5f);

    ds4_weights w = {0};
    w.token_embd = &tok_embd;
    w.layer[il].nextn_enorm = &enorm;
    w.layer[il].nextn_hnorm = &hnorm;
    w.layer[il].nextn_eh_proj = &eh_proj;
    w.layer[il].hc_attn_norm = &hc_norm;
    w.layer[il].hc_attn_down = &hc_down;
    w.layer[il].hc_attn_up = &hc_up;
    w.layer[il].hc_attn_inject = &hc_inj;
    w.layer[il].attn_k = &attn_k;
    w.layer[il].attn_v = &attn_v;
    w.layer[il].indexer_k_proj = &idx_k;
    w.layer[il].attn_q_norm = &g_q;
    w.layer[il].attn_k_norm = &g_k;
    w.layer[il].indexer_q_norm = &g_iq;
    w.layer[il].indexer_k_norm = &g_ik;

    const uint32_t widths[3] = { 4u, 8u, 16u };
    const uint64_t kv_bytes = (uint64_t)ctx_cap * Hkv * D * sizeof(uint16_t);
    const uint64_t ik_bytes = (uint64_t)ctx_cap * Di * sizeof(float);
    const uint64_t bk_bytes = (uint64_t)(ctx_cap / 4u + 1u) * Di * sizeof(uint16_t);
    const uint64_t p3_bytes = (uint64_t)ctx_cap * 4u * sizeof(uint32_t);
    const uint64_t hc_bytes = (uint64_t)E * hc * sizeof(float);
    uint32_t *p3 = xcalloc((size_t)ctx_cap * 4u, sizeof(uint32_t));
    for (uint32_t p = 0; p < ctx_cap; p++) { p3[4u * p] = p; p3[4u * p + 1u] = p; p3[4u * p + 2u] = p; }
    float *ik0 = xmalloc((size_t)ctx_cap * Di * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)ctx_cap * Di; i++) ik0[i] = 0.25f * test_frand();

    for (int mm_mode = 0; mm_mode < 2; mm_mode++) {
        setenv("DS4_QWEN4_MTP_PRIME_MM", mm_mode ? "1" : "0", 1);
        for (int wi = 0; wi < 3; wi++) {
            const uint32_t P = widths[wi];
            ds4_qwen4_gpu_graph *ws_wave = test_alloc_workspace(64u, ctx_cap);
            ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(64u, ctx_cap);
            float *R_sent = xmalloc((size_t)P * hc_bytes);
            for (uint64_t i = 0; i < (uint64_t)P * E * hc; i++) R_sent[i] = 0.75f * test_frand();
            assert(ds4_gpu_tensor_write(ws_wave->R, 0, R_sent, (uint64_t)P * hc_bytes));

            ds4_qwen4_gpu_graph tg_wave[16], tg_ref[16];
            ds4_qwen4_gpu_graph *ptrs[16];
            int tokens[16];
            uint32_t pos[16];
            memset(tg_wave, 0, sizeof(tg_wave)); memset(tg_ref, 0, sizeof(tg_ref));
            for (uint32_t i = 0; i < P; i++) {
                tokens[i] = (int)((i * 7u + 3u) % DS4_N_VOCAB);
                pos[i] = 3u + i;
                float *r_in = xmalloc((size_t)hc_bytes);
                for (uint64_t j = 0; j < (uint64_t)E * hc; j++) r_in[j] = 0.5f * test_frand();
                ds4_qwen4_gpu_graph *pair[2] = { &tg_wave[i], &tg_ref[i] };
                for (int k = 0; k < 2; k++) {
                    pair[k]->ctx_cap = ctx_cap;
                    pair[k]->mtp_prime_last_R = ds4_gpu_tensor_alloc(hc_bytes);
                    pair[k]->layer_k_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                    pair[k]->layer_v_cache[il] = ds4_gpu_tensor_alloc(kv_bytes);
                    pair[k]->layer_ik_cache[il] = ds4_gpu_tensor_alloc(ik_bytes);
                    pair[k]->layer_block_key[il] = ds4_gpu_tensor_alloc(bk_bytes);
                    pair[k]->pos3 = ds4_gpu_tensor_alloc(p3_bytes);
                    assert(ds4_gpu_tensor_write(pair[k]->mtp_prime_last_R, 0, r_in, hc_bytes) &&
                           ds4_gpu_tensor_fill_f32(pair[k]->layer_k_cache[il], 0.0f, kv_bytes / 4u) &&
                           ds4_gpu_tensor_fill_f32(pair[k]->layer_v_cache[il], 0.0f, kv_bytes / 4u) &&
                           ds4_gpu_tensor_write(pair[k]->layer_ik_cache[il], 0, ik0, ik_bytes) &&
                           ds4_gpu_tensor_fill_f32(pair[k]->layer_block_key[il], 0.0f, bk_bytes / 4u) &&
                           ds4_gpu_tensor_write(pair[k]->pos3, 0, p3, p3_bytes));
                }
                free(r_in);
                ptrs[i] = &tg_wave[i];
            }

            const uint64_t waves_before = g_qwen4_batch_mtp_sync_batched_waves;
            assert(qwen4_batch_mtp_prime_wave_can(ws_wave, &w, ptrs, tokens, pos, P));
            assert(ds4_gpu_begin_commands());
            for (uint32_t i = 0; i < P; i++) {
                assert(ds4_gpu_tensor_copy(ws_wave->hc_u, (uint64_t)i * hc_bytes,
                                           tg_wave[i].mtp_prime_last_R, 0, hc_bytes) != 0);
            }
            assert(qwen4_batch_mtp_prime_wave(ws_wave, m, &w, ptrs, tokens, pos, P) &&
                   ds4_gpu_end_commands());
            assert(g_qwen4_batch_mtp_sync_batched_waves == waves_before + 1u);

            float *R_after = xmalloc((size_t)P * hc_bytes);
            assert(ds4_gpu_tensor_read(ws_wave->R, 0, R_after, (uint64_t)P * hc_bytes));
            assert(memcmp(R_sent, R_after, (size_t)P * hc_bytes) == 0);
            free(R_after); free(R_sent);

            ws_ref->mtp_R = ds4_gpu_tensor_alloc(hc_bytes);
            assert(ws_ref->mtp_R != NULL);
            for (uint32_t i = 0; i < P; i++) {
                ws_ref->mtp_pos = pos[i];
                ws_ref->layer_k_cache[il] = tg_ref[i].layer_k_cache[il];
                ws_ref->layer_v_cache[il] = tg_ref[i].layer_v_cache[il];
                ws_ref->layer_ik_cache[il] = tg_ref[i].layer_ik_cache[il];
                ws_ref->layer_block_key[il] = tg_ref[i].layer_block_key[il];
                ws_ref->pos3 = tg_ref[i].pos3;
                assert(ds4_gpu_begin_commands() &&
                       qwen4_graph_mtp_prime_rows(ws_ref, m, &w, tg_ref[i].mtp_prime_last_R, 0u, &tokens[i], 1u, pos[i]) &&
                       ds4_gpu_end_commands());
                ws_ref->layer_k_cache[il] = ws_ref->layer_v_cache[il] = ws_ref->layer_ik_cache[il] =
                    ws_ref->layer_block_key[il] = ws_ref->pos3 = NULL;
                if (mm_mode == 0) {
                    test_check_f16_close1("mtp prime wave k_cache", tg_wave[i].layer_k_cache[il], tg_ref[i].layer_k_cache[il], kv_bytes);
                    test_check_f16_close1("mtp prime wave v_cache", tg_wave[i].layer_v_cache[il], tg_ref[i].layer_v_cache[il], kv_bytes);
                    test_check_f16_close1("mtp prime wave block_key", tg_wave[i].layer_block_key[il], tg_ref[i].layer_block_key[il], bk_bytes);
                } else {
                    test_check_f16_near("mtp prime wave mm k_cache", tg_wave[i].layer_k_cache[il], tg_ref[i].layer_k_cache[il], kv_bytes, 0.002f);
                    test_check_f16_near("mtp prime wave mm v_cache", tg_wave[i].layer_v_cache[il], tg_ref[i].layer_v_cache[il], kv_bytes, 0.002f);
                    test_check_f16_near("mtp prime wave mm block_key", tg_wave[i].layer_block_key[il], tg_ref[i].layer_block_key[il], bk_bytes, 0.002f);
                }
                {
                    const uint64_t ik_n = ik_bytes / sizeof(float);
                    float *ik_got = xmalloc((size_t)ik_bytes), *ik_want = xmalloc((size_t)ik_bytes);
                    assert(ds4_gpu_tensor_read(tg_wave[i].layer_ik_cache[il], 0, ik_got, ik_bytes) &&
                           ds4_gpu_tensor_read(tg_ref[i].layer_ik_cache[il], 0, ik_want, ik_bytes));
                    test_check_close(mm_mode ? "mtp prime wave mm ik_cache" : "mtp prime wave ik_cache",
                                     ik_got, ik_want, ik_n, mm_mode ? 2e-3f : 1e-5f, 0.1f);
                    free(ik_want); free(ik_got);
                }
            }

            for (uint32_t i = 0; i < P; i++) {
                ds4_qwen4_gpu_graph *pair[2] = { &tg_wave[i], &tg_ref[i] };
                for (int k = 0; k < 2; k++) {
                    ds4_gpu_tensor_free(pair[k]->mtp_prime_last_R);
                    ds4_gpu_tensor_free(pair[k]->layer_k_cache[il]);
                    ds4_gpu_tensor_free(pair[k]->layer_v_cache[il]);
                    ds4_gpu_tensor_free(pair[k]->layer_ik_cache[il]);
                    ds4_gpu_tensor_free(pair[k]->layer_block_key[il]);
                    ds4_gpu_tensor_free(pair[k]->pos3);
                }
            }
            test_free_workspace(ws_ref); test_free_workspace(ws_wave);
        }
    }
    unsetenv("DS4_QWEN4_MTP_PRIME_MM");

    free(ik0); free(p3);
    g_ds4_shape.n_nextn_predict = saved_nextn;
    a->used = mark;
    printf("  batched MTP prime wave parity (P=4,8,16, MV <=1-ULP + MM <=2e-3 predictor KV/block_key/ik, R untouched): ok\n");
}

static void test_batch_gpu_argmax_parity(void) {
    const uint32_t V = 248320u;
    const uint32_t widths[4] = { 8u, 16u, 24u, 48u };
    const uint32_t base_peaks[16] = {
        0u, V - 1u, 12345u, 65536u, 131071u, 199999u, 32768u, 77777u,
        1u, V - 2u, 54321u, 98765u, 160000u, 222222u, 4096u, 111111u
    };
    for (int wi = 0; wi < 4; wi++) {
        const uint32_t T = widths[wi];
        float *logits = xmalloc((size_t)T * V * sizeof(float));
        int32_t want[48];
        for (uint32_t r = 0; r < T; r++) {
            const uint32_t peak = (base_peaks[r & 15u] + (r / 16u) * 17u) % V;
            for (uint32_t v = 0; v < V; v++) logits[(size_t)r * V + v] = -5.0f + 0.5f * test_frand();
            logits[(size_t)r * V + peak] = ((r & 7u) == 6u) ? -1.0f : (3.0f + (float)r);
            if ((r & 7u) == 7u && peak + 100u < V)
                logits[(size_t)r * V + peak + 100u] = logits[(size_t)r * V + peak];
            want[r] = (int32_t)peak;
        }
        ds4_gpu_tensor *g_logits = ds4_gpu_tensor_alloc((uint64_t)T * V * sizeof(float));
        ds4_gpu_tensor *g_sel = ds4_gpu_tensor_alloc((uint64_t)T * sizeof(int32_t));
        assert(g_logits && g_sel && ds4_gpu_tensor_write(g_logits, 0, logits, (uint64_t)T * V * sizeof(float)));
        assert(ds4_gpu_begin_commands() &&
               ds4_gpu_core_argmax_rows_tensor(g_sel, g_logits, V, T) != 0 &&
               ds4_gpu_end_commands());
        int32_t got[48] = {0};
        assert(ds4_gpu_tensor_read(g_sel, 0, got, (uint64_t)T * sizeof(int32_t)));
        for (uint32_t r = 0; r < T; r++) assert(got[r] == want[r]);
        ds4_gpu_tensor_free(g_sel); ds4_gpu_tensor_free(g_logits);
        free(logits);
    }
    printf("  batch GPU argmax rows parity (N=8,16,24,48 x 248320, edges + negative + tie): ok\n");
}

static void test_mtp_frontier_swap_parity(void) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint64_t row_bytes = (uint64_t)hc_dim * sizeof(float);
    const uint32_t counts[4] = { 1u, 4u, 8u, 16u };
    const uint64_t swap_off = (((uint64_t)QWEN4_SESSION_MEMBERS * E * sizeof(float) +
                                (uint64_t)QWEN4_SESSION_MEMBERS * sizeof(int32_t) + 15u) & ~UINT64_C(15));
    ds4_gpu_tensor *table = ds4_gpu_tensor_alloc(swap_off + 16u * 16u);
    assert(table != NULL);

    for (int ci = 0; ci < 4; ci++) {
        const uint32_t N = counts[ci];
        for (int all_save = 0; all_save < 2; all_save++) {
            ds4_gpu_tensor *R = ds4_gpu_tensor_alloc((uint64_t)N * row_bytes);
            ds4_gpu_tensor *hc_u = ds4_gpu_tensor_alloc((uint64_t)N * row_bytes);
            float *R_in = xmalloc((size_t)N * row_bytes);
            float *f_init[16] = {0};
            ds4_gpu_tensor *f_buf[16] = {0};
            ds4_gpu_qwen4_mtp_frontier_row rows[16];
            uint32_t P = 0;
            for (uint32_t i = 0; i < N; i++) {
                f_init[i] = xmalloc((size_t)row_bytes);
                for (uint32_t d = 0; d < hc_dim; d++) {
                    R_in[(size_t)i * hc_dim + d] = 0.25f * test_frand() + (float)i;
                    f_init[i][d] = -0.5f * test_frand() - (float)i;
                }
                f_buf[i] = ds4_gpu_tensor_alloc(row_bytes);
                assert(f_buf[i] && ds4_gpu_tensor_write(f_buf[i], 0, f_init[i], row_bytes));
                const bool prime = !all_save && (N == 1u || (i % 3u) != 1u);
                rows[i] = (ds4_gpu_qwen4_mtp_frontier_row){
                    .frontier = f_buf[i], .r_row = i, .prime_slot = prime ? P++ : UINT32_MAX,
                };
            }
            assert(R && hc_u && ds4_gpu_tensor_write(R, 0, R_in, (uint64_t)N * row_bytes) &&
                   ds4_gpu_tensor_fill_f32(hc_u, -7.0f, (uint64_t)N * hc_dim));

            assert(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_mtp_frontier_swap_tensor(hc_u, R, table, swap_off, rows, N, P, N, hc_dim) != 0 &&
                   ds4_gpu_end_commands());

            float *R_got = xmalloc((size_t)N * row_bytes);
            float *u_got = xmalloc((size_t)N * row_bytes);
            float *f_got = xmalloc((size_t)row_bytes);
            assert(ds4_gpu_tensor_read(R, 0, R_got, (uint64_t)N * row_bytes) &&
                   ds4_gpu_tensor_read(hc_u, 0, u_got, (uint64_t)N * row_bytes));
            assert(memcmp(R_got, R_in, (size_t)N * row_bytes) == 0);
            for (uint32_t i = 0; i < N; i++) {
                assert(ds4_gpu_tensor_read(f_buf[i], 0, f_got, row_bytes));
                assert(memcmp(f_got, R_in + (size_t)i * hc_dim, (size_t)row_bytes) == 0);
                if (rows[i].prime_slot != UINT32_MAX) {
                    assert(memcmp(u_got + (size_t)rows[i].prime_slot * hc_dim, f_init[i], (size_t)row_bytes) == 0);
                }
                ds4_gpu_tensor_free(f_buf[i]);
                free(f_init[i]);
            }
            if (ci == 1 && all_save == 0) {
                ds4_gpu_qwen4_mtp_frontier_row bad = rows[0];
                bad.frontier = ds4_gpu_tensor_alloc(row_bytes);
                bad.r_row = N;
                assert(!ds4_gpu_qwen4_mtp_frontier_swap_tensor(hc_u, R, table, swap_off, &bad, 1u, 1u, N, hc_dim));
                bad.r_row = 0u;
                bad.prime_slot = 1u;
                assert(!ds4_gpu_qwen4_mtp_frontier_swap_tensor(hc_u, R, table, swap_off, &bad, 1u, 1u, N, hc_dim));
                bad.prime_slot = 0u;
                assert(!ds4_gpu_qwen4_mtp_frontier_swap_tensor(hc_u, R, table, swap_off + 16u * 16u, &bad, 1u, 1u, N, hc_dim));
                ds4_gpu_tensor_free(bad.frontier);
            }
            free(f_got); free(u_got); free(R_got); free(R_in);
            ds4_gpu_tensor_free(hc_u); ds4_gpu_tensor_free(R);
        }
    }
    ds4_gpu_tensor_free(table);
    printf("  MTP frontier swap compute parity (N=1,4,8,16, mixed/save-only, 0-ULP + bounds): ok\n");
}

static void test_unpooled_gdn_scan_rows2_t2_8(test_arena *a, const ds4_model *m) {
    const size_t mark = a->used;
    const uint32_t E = DS4_N_EMBD, K = DS4_N_LIN_K_HEAD, V = DS4_N_LIN_V_HEAD, D = DS4_N_LIN_HEAD_DIM;
    const uint32_t conv_dim = DS4_N_LIN_CONV_DIM, v_dim = V * D;
    const uint32_t il = 0u;
    ds4_layer_weights l = {0};
    ds4_tensor t_qkv = test_make_q8_0(a, E, conv_dim, 0.1f);
    ds4_tensor t_gate = test_make_q8_0(a, E, v_dim, 0.1f);
    ds4_tensor t_out = test_make_q8_0(a, v_dim, E, 0.1f);
    ds4_tensor t_alpha = test_make_f32(a, E, V, -0.1f, 0.1f);
    ds4_tensor t_beta = test_make_f32(a, E, V, -0.1f, 0.1f);
    ds4_tensor t_conv = test_make_f32(a, DS4_N_LIN_CONV, conv_dim, -0.25f, 0.25f);
    ds4_tensor t_a = test_make_f32(a, V, 1u, -0.5f, -0.05f);
    ds4_tensor t_dt = test_make_f32(a, V, 1u, -0.25f, 0.25f);
    ds4_tensor t_norm = test_make_f32(a, D, 1u, 0.5f, 1.5f);
    l.lin_qkv = &t_qkv; l.lin_gate = &t_gate; l.lin_out = &t_out;
    l.lin_alpha = &t_alpha; l.lin_beta = &t_beta; l.lin_conv = &t_conv;
    l.lin_a = &t_a; l.lin_dt_bias = &t_dt; l.lin_norm = &t_norm;

    const uint64_t state_floats = (uint64_t)V * D * D;
    const uint64_t hist_floats = (uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim;
    const uint32_t widths[3] = { 2u, 4u, 8u };
    for (int wi = 0; wi < 3; wi++) {
        const uint32_t T = widths[wi];
        ds4_engine eng = {0};
        ds4_qwen4_gpu_graph *ws_fast = test_alloc_workspace(32u, 32u);
        ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(32u, 32u);
        float *mixed_in = xmalloc((size_t)T * E * sizeof(float));
        for (uint32_t i = 0; i < T * E; i++) mixed_in[i] = 0.5f * test_frand();
        assert(ds4_gpu_tensor_write(ws_fast->mixed, 0, mixed_in, (uint64_t)T * E * sizeof(float)) &&
               ds4_gpu_tensor_write(ws_ref->mixed, 0, mixed_in, (uint64_t)T * E * sizeof(float)));

        ds4_session sess_fast[8], sess_ref[8];
        ds4_decode_item items_fast[8], items_ref[8];
        ds4_qwen4_gpu_graph *rowg_fast[8], *rowg_ref[8];
        memset(sess_fast, 0, sizeof(sess_fast));
        memset(sess_ref, 0, sizeof(sess_ref));
        for (uint32_t i = 0; i < T; i++) {
            float *s0 = xmalloc((size_t)state_floats * sizeof(float));
            float *h0 = xmalloc((size_t)hist_floats * sizeof(float));
            for (uint64_t j = 0; j < state_floats; j++) s0[j] = 0.1f * test_frand();
            for (uint64_t j = 0; j < hist_floats; j++) h0[j] = 0.25f * test_frand();
            ds4_session *pair[2] = { &sess_fast[i], &sess_ref[i] };
            for (int k = 0; k < 2; k++) {
                pair[k]->engine = &eng;
                pair[k]->qwen4_slot = -1;
                pair[k]->qwen4_graph.layer_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
                pair[k]->qwen4_graph.layer_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
                assert(pair[k]->qwen4_graph.layer_lin_state[il] && pair[k]->qwen4_graph.layer_lin_hist[il] &&
                       ds4_gpu_tensor_write(pair[k]->qwen4_graph.layer_lin_state[il], 0, s0, state_floats * sizeof(float)) &&
                       ds4_gpu_tensor_write(pair[k]->qwen4_graph.layer_lin_hist[il], 0, h0, hist_floats * sizeof(float)));
            }
            free(h0); free(s0);
            items_fast[i] = (ds4_decode_item){ .session = &sess_fast[i], .token = 1 };
            items_ref[i] = (ds4_decode_item){ .session = &sess_ref[i], .token = 1 };
            rowg_fast[i] = &sess_fast[i].qwen4_graph;
            rowg_ref[i] = &sess_ref[i].qwen4_graph;
        }
        qwen4_batch_row views_ref[8] = {0};
        qwen4_batch_tiles tiles = {0};
        assert(qwen4_batch_rows_build(views_ref, (int)T, ws_ref, false, true, false));
        bool c_fast = false, c_ref = false;

        unsetenv("DS4_QWEN4_NO_BATCH_SCAN");
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_linear(items_fast, (int)T, NULL, rowg_fast, ws_fast, m, &l, il, T, false, &c_fast, &tiles) &&
               ds4_gpu_end_commands());

        setenv("DS4_QWEN4_NO_BATCH_SCAN", "1", 1);
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_linear(items_ref, (int)T, views_ref, rowg_ref, ws_ref, m, &l, il, T, false, &c_ref, &tiles) &&
               ds4_gpu_end_commands());
        unsetenv("DS4_QWEN4_NO_BATCH_SCAN");

        float *blk_f = xmalloc((size_t)T * E * sizeof(float));
        float *blk_r = xmalloc((size_t)T * E * sizeof(float));
        assert(ds4_gpu_tensor_read(ws_fast->blk, 0, blk_f, (uint64_t)T * E * sizeof(float)) &&
               ds4_gpu_tensor_read(ws_ref->blk, 0, blk_r, (uint64_t)T * E * sizeof(float)));
        assert(memcmp(blk_f, blk_r, (size_t)T * E * sizeof(float)) == 0);
        free(blk_r); free(blk_f);

        float *sf = xmalloc((size_t)state_floats * sizeof(float));
        float *sr = xmalloc((size_t)state_floats * sizeof(float));
        float *hf = xmalloc((size_t)hist_floats * sizeof(float));
        float *hr = xmalloc((size_t)hist_floats * sizeof(float));
        for (uint32_t i = 0; i < T; i++) {
            assert(ds4_gpu_tensor_read(rowg_fast[i]->layer_lin_state[il], 0, sf, state_floats * sizeof(float)) &&
                   ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_state[il], 0, sr, state_floats * sizeof(float)) &&
                   ds4_gpu_tensor_read(rowg_fast[i]->layer_lin_hist[il], 0, hf, hist_floats * sizeof(float)) &&
                   ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_hist[il], 0, hr, hist_floats * sizeof(float)));
            assert(memcmp(sf, sr, (size_t)state_floats * sizeof(float)) == 0);
            assert(memcmp(hf, hr, (size_t)hist_floats * sizeof(float)) == 0);
            ds4_gpu_tensor_free(rowg_fast[i]->layer_lin_state[il]);
            ds4_gpu_tensor_free(rowg_fast[i]->layer_lin_hist[il]);
            ds4_gpu_tensor_free(rowg_ref[i]->layer_lin_state[il]);
            ds4_gpu_tensor_free(rowg_ref[i]->layer_lin_hist[il]);
        }
        free(hr); free(hf); free(sr); free(sf);
        qwen4_batch_rows_free(views_ref, (int)T);
        free(mixed_in);
        test_free_workspace(ws_ref); test_free_workspace(ws_fast);
    }
    a->used = mark;
    (void)K;
    printf("  unpooled GDN scan_rows2 parity (T=2,4,8, NULL views, 0-ULP blk/state/hist): ok\n");
}

static void test_batch_fusions_and_window_keep_policy(void) {
    ds4_qwen4_gpu_graph ws = {0}, sg = {0};
    ds4_gpu_tensor *r = ds4_gpu_tensor_alloc(64u);
    ds4_gpu_tensor *u = ds4_gpu_tensor_alloc(64u);
    ds4_gpu_tensor *inj = ds4_gpu_tensor_alloc(64u);
    ds4_gpu_tensor *inj_alt = ds4_gpu_tensor_alloc(64u);
    assert(r && u && inj && inj_alt);
    ws.R = r; ws.hc_u = u; ws.inj = inj; ws.inj_alt = inj_alt;
    sg.mtp_R = r;
    sg.tp_world = 2u;
    ds4_model m = {0};
    ds4_weights w = {0};
    setenv("DS4_QWEN4_DECODE_FUSIONS", "1", 1);
    unsetenv("DS4_QWEN4_BATCH_FUSIONS");
    assert(qwen4_batch_decode_fusions(&ws, &sg, &m, &w));
    setenv("DS4_QWEN4_BATCH_FUSIONS", "0", 1);
    assert(!qwen4_batch_decode_fusions(&ws, &sg, &m, &w));
    unsetenv("DS4_QWEN4_BATCH_FUSIONS");
    ws.tp_delta_split = true;
    assert(!qwen4_batch_decode_fusions(&ws, &sg, &m, &w));
    ws.tp_delta_split = false;
    ws.tp_attn_split = true;
    assert(!qwen4_batch_decode_fusions(&ws, &sg, &m, &w));
    unsetenv("DS4_QWEN4_DECODE_FUSIONS");
    ds4_gpu_tensor_free(inj_alt); ds4_gpu_tensor_free(inj); ds4_gpu_tensor_free(u); ds4_gpu_tensor_free(r);

    ds4_session s = {0};
    s.logits_behind = true;
    qwen4_window_ctx ctx = { .s = &s, .last_row0 = 0u };
    assert(qwen4_window_keep(&ctx, 1u, 1u, 1u, 42));
    assert(!s.logits_behind && s.qwen4_device_logits_valid && s.qwen4_device_logits_argmax == 42);
    printf("  batch decode fusions (mtp/TP) + qwen4_window_keep logits_behind clear: ok\n");
}

static void test_moe_mm_min_and_asymmetric_splits(void) {
    {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            setenv("DS4_QWEN4_MOE_MM_MIN", "19", 1);
            if (qwen4_moe_mm_min() != 19u) _exit(2);
            _exit(0);
        }
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    unsetenv("DS4_QWEN4_MOE_MM_MIN");
    assert(!g_qwen4_fast_batch_moe && qwen4_moe_mm_min() == 64u);
    g_qwen4_fast_batch_moe = true;
    assert(qwen4_moe_mm_min() == 16u);
    g_qwen4_fast_batch_moe = false;

    uint8_t saved_follow[sizeof(g_decode_follow)];
    memcpy(saved_follow, &g_decode_follow, sizeof(g_decode_follow));
    memset(&g_decode_follow, 0, sizeof(g_decode_follow));
    g_decode_follow.world = 2u;
    g_decode_follow.limits.n_expert = 512u;
    g_decode_follow.now.experts[0] = 384u;
    g_decode_follow.now.experts[1] = 128u;

    uint32_t f0 = 0, c0 = 0, f1 = 0, c1 = 0;
    qwen4_tp_proportional_split(0u, 2u, 640u, 32u, &f0, &c0);
    qwen4_tp_proportional_split(1u, 2u, 640u, 32u, &f1, &c1);
    assert(f0 == 0u && c0 == 480u && f1 == 480u && c1 == 160u);

    qwen4_tp_proportional_split(0u, 2u, 48u, 16u, &f0, &c0);
    qwen4_tp_proportional_split(1u, 2u, 48u, 16u, &f1, &c1);
    assert(f0 == 0u && c0 == 32u && f1 == 32u && c1 == 16u);

    qwen4_tp_proportional_split(0u, 2u, 4u, 1u, &f0, &c0);
    qwen4_tp_proportional_split(1u, 2u, 4u, 1u, &f1, &c1);
    assert(f0 == 0u && c0 == 3u && f1 == 3u && c1 == 1u);

    g_decode_follow.now.experts[0] = 256u;
    g_decode_follow.now.experts[1] = 256u;
    qwen4_tp_proportional_split(0u, 2u, 640u, 32u, &f0, &c0);
    qwen4_tp_proportional_split(1u, 2u, 640u, 32u, &f1, &c1);
    assert(f0 == 0u && c0 == 320u && f1 == 320u && c1 == 320u);

    qwen4_tp_proportional_split(0u, 2u, 48u, 16u, &f0, &c0);
    qwen4_tp_proportional_split(1u, 2u, 48u, 16u, &f1, &c1);
    assert(f0 == 0u && c0 == 32u && f1 == 32u && c1 == 16u);

    g_decode_follow.now.experts[0] = 248u;
    g_decode_follow.now.experts[1] = 264u;
    qwen4_tp_launch_proportional_split(0u, 2u, 48u, 16u, &f0, &c0);
    qwen4_tp_launch_proportional_split(1u, 2u, 48u, 16u, &f1, &c1);
    assert(f0 == 0u && c0 == 32u && f1 == 32u && c1 == 16u);

    memcpy(&g_decode_follow, saved_follow, sizeof(g_decode_follow));
    printf("  NAX MoE mm_min=7 default/override + asymmetric 3:1/2:1 TP splits: ok\n");
}

static __attribute__((noinline)) void test_wide48_depth2_gdn_ple_snap2_and_rewind_mode(test_arena *a, const ds4_model *m, bool mm_mode) {
    if (!mm_mode) setenv("DS4_QWEN4_BATCH_PROJECT_MM", "0", 1);
    else unsetenv("DS4_QWEN4_BATCH_PROJECT_MM");
    g_qwen4_fast_batch_moe = mm_mode;
    const float tol = mm_mode ? 8e-3f : 5e-5f;
    const size_t mark = a->used;
    const uint32_t E = DS4_N_EMBD, K = DS4_N_LIN_K_HEAD, V = DS4_N_LIN_V_HEAD, D = DS4_N_LIN_HEAD_DIM;
    const uint32_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint32_t qk = 2u * K * D;
    const uint32_t hist_rows = DS4_N_LIN_CONV - 1u;
    const uint32_t il = 0u;
    const uint32_t n_sess = QWEN4_SESSION_MEMBERS;
    const uint32_t span = 3u;
    const uint32_t T = n_sess * span;

    ds4_tensor lin_qkv = test_make_q8_0(a, E, conv_dim, 0.25f);
    ds4_tensor lin_gate = test_make_q8_0(a, E, V * D, 0.25f);
    ds4_tensor lin_out = test_make_q8_0(a, V * D, E, 0.25f);
    ds4_tensor lin_alpha = test_make_f32(a, E, V, -0.25f, 0.25f);
    ds4_tensor lin_beta = test_make_f32(a, E, V, -0.25f, 0.25f);
    ds4_tensor lin_conv = test_make_f32(a, DS4_N_LIN_CONV, conv_dim, -0.4f, 0.4f);
    ds4_tensor lin_a = test_make_f32(a, V, 0u, -1.5f, -0.2f);
    ds4_tensor lin_dt_bias = test_make_f32(a, V, 0u, -0.5f, 0.5f);
    ds4_tensor lin_norm = test_make_f32(a, D, 0u, 0.5f, 1.5f);

    ds4_layer_weights l = {0};
    l.lin_qkv = &lin_qkv;
    l.lin_gate = &lin_gate;
    l.lin_out = &lin_out;
    l.lin_alpha = &lin_alpha;
    l.lin_beta = &lin_beta;
    l.lin_conv = &lin_conv;
    l.lin_a = &lin_a;
    l.lin_dt_bias = &lin_dt_bias;
    l.lin_norm = &lin_norm;

    const uint32_t vh0_of[2] = { 0u, 4u };
    const uint32_t nv_of[2] = { 4u, 2u };
    const uint64_t state_floats = (uint64_t)V * D * D;
    const uint64_t hist_floats = (uint64_t)hist_rows * conv_dim;

    ds4_engine eng_ref = {0}, eng_rk[2] = {{0}, {0}};
    eng_ref.backend = DS4_BACKEND_METAL;
    for (int rk = 0; rk < 2; rk++) {
        eng_rk[rk].backend = DS4_BACKEND_METAL;
        eng_rk[rk].tp.active = true;
        eng_rk[rk].tp.rank = rk;
    }

    ds4_qwen4_gpu_graph *ws_ref = test_alloc_workspace(QWEN4_SESSION_ROWS, 64u);
    ds4_qwen4_gpu_graph *ws_unsplit = test_alloc_workspace(QWEN4_SESSION_ROWS, 64u);
    ds4_qwen4_gpu_graph *ws_rk[2] = {
        test_alloc_workspace(QWEN4_SESSION_ROWS, 64u),
        test_alloc_workspace(QWEN4_SESSION_ROWS, 64u),
    };
    eng_rk[0].qwen4_shared_workspace = ws_rk[0];
    eng_rk[1].qwen4_shared_workspace = ws_rk[1];
    for (int rk = 0; rk < 2; rk++) {
        ws_rk[rk]->tp_world = 2u;
        ws_rk[rk]->tp_rank = (uint32_t)rk;
        ws_rk[rk]->tp_delta_split = true;
        ws_rk[rk]->tp_vh0 = vh0_of[rk];
        ws_rk[rk]->tp_vheads = nv_of[rk];
    }

    ds4_session sess_ref[QWEN4_SESSION_MEMBERS], sess_unsplit[QWEN4_SESSION_MEMBERS];
    ds4_session sess_rk[2][QWEN4_SESSION_MEMBERS];
    ds4_qwen4_gpu_graph *rowg_ref[QWEN4_SESSION_MEMBERS], *rowg_unsplit[QWEN4_SESSION_MEMBERS];
    ds4_qwen4_gpu_graph *rowg_rk[2][QWEN4_SESSION_MEMBERS];
    qwen4_wide_member mem_unsplit[QWEN4_SESSION_MEMBERS], mem_rk[2][QWEN4_SESSION_MEMBERS];
    memset(sess_ref, 0, sizeof(sess_ref));
    memset(sess_unsplit, 0, sizeof(sess_unsplit));
    memset(sess_rk, 0, sizeof(sess_rk));

    float *init_state = xmalloc((size_t)state_floats * sizeof(float));
    float *init_hist = xmalloc((size_t)hist_floats * sizeof(float));
    float *split_hist = xmalloc((size_t)hist_floats * sizeof(float));
    float *ref_after_t0_state[QWEN4_SESSION_MEMBERS] = {0};
    float *ref_after_t0_hist[QWEN4_SESSION_MEMBERS] = {0};
    float *ref_after_t1_state[QWEN4_SESSION_MEMBERS] = {0};
    float *ref_after_t1_hist[QWEN4_SESSION_MEMBERS] = {0};

    for (uint32_t i = 0; i < n_sess; i++) {
        for (uint64_t j = 0; j < state_floats; j++) init_state[j] = 0.1f * test_frand();
        for (uint64_t j = 0; j < hist_floats; j++) init_hist[j] = 0.25f * test_frand();

        sess_ref[i].engine = &eng_ref;
        sess_ref[i].qwen4_slot = -1;
        sess_ref[i].qwen4_graph.layer_start = 0u;
        sess_ref[i].qwen4_graph.layer_end = 0u;
        sess_ref[i].qwen4_graph.layer_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
        sess_ref[i].qwen4_graph.layer_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
        assert(sess_ref[i].qwen4_graph.layer_lin_state[il] && sess_ref[i].qwen4_graph.layer_lin_hist[il]);
        assert(ds4_gpu_tensor_write(sess_ref[i].qwen4_graph.layer_lin_state[il], 0, init_state, state_floats * sizeof(float)));
        assert(ds4_gpu_tensor_write(sess_ref[i].qwen4_graph.layer_lin_hist[il], 0, init_hist, hist_floats * sizeof(float)));
        rowg_ref[i] = &sess_ref[i].qwen4_graph;

        sess_unsplit[i].engine = &eng_ref;
        sess_unsplit[i].qwen4_slot = -1;
        sess_unsplit[i].qwen4_graph.layer_start = 0u;
        sess_unsplit[i].qwen4_graph.layer_end = 0u;
        sess_unsplit[i].qwen4_graph.pos = 10u;
        sess_unsplit[i].qwen4_graph.layer_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.layer_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.snap_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.snap_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.snap2_lin_state[il] = ds4_gpu_tensor_alloc(state_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.snap2_lin_hist[il] = ds4_gpu_tensor_alloc(hist_floats * sizeof(float));
        sess_unsplit[i].qwen4_graph.snap_after_first = true;
        sess_unsplit[i].qwen4_graph.snap_after_second = true;
        assert(ds4_gpu_tensor_write(sess_unsplit[i].qwen4_graph.layer_lin_state[il], 0, init_state, state_floats * sizeof(float)));
        assert(ds4_gpu_tensor_write(sess_unsplit[i].qwen4_graph.layer_lin_hist[il], 0, init_hist, hist_floats * sizeof(float)));
        rowg_unsplit[i] = &sess_unsplit[i].qwen4_graph;
        mem_unsplit[i] = (qwen4_wide_member){ .session = &sess_unsplit[i], .tokens = {1, 2, 3}, .n = span, .row0 = i * span };

        for (int rk = 0; rk < 2; rk++) {
            const uint32_t vh0 = vh0_of[rk], nv = nv_of[rk], vloc = nv * D;
            ds4_qwen4_gpu_graph *sg = &sess_rk[rk][i].qwen4_graph;
            sess_rk[rk][i].engine = &eng_rk[rk];
            sess_rk[rk][i].qwen4_slot = -1;
            sess_rk[rk][i].logits = xcalloc(DS4_N_VOCAB, sizeof(float));
            sg->layer_start = 0u;
            sg->layer_end = 0u;
            sg->pos = 10u;
            sg->tp_world = 2u;
            sg->tp_rank = (uint32_t)rk;
            sg->tp_delta_split = true;
            sg->tp_vh0 = vh0;
            sg->tp_vheads = nv;
            sg->layer_lin_state[il] = ds4_gpu_tensor_alloc((uint64_t)nv * D * D * sizeof(float));
            sg->layer_lin_hist[il] = ds4_gpu_tensor_alloc((uint64_t)hist_rows * (qk + vloc) * sizeof(float));
            sg->snap_lin_state[il] = ds4_gpu_tensor_alloc((uint64_t)nv * D * D * sizeof(float));
            sg->snap_lin_hist[il] = ds4_gpu_tensor_alloc((uint64_t)hist_rows * (qk + vloc) * sizeof(float));
            sg->snap2_lin_state[il] = ds4_gpu_tensor_alloc((uint64_t)nv * D * D * sizeof(float));
            sg->snap2_lin_hist[il] = ds4_gpu_tensor_alloc((uint64_t)hist_rows * (qk + vloc) * sizeof(float));
            sg->snap_after_first = true;
            sg->snap_after_second = true;
            sg->snap_pos = 11u;
            sg->snap2_pos = 12u;
            assert(ds4_gpu_tensor_write(sg->layer_lin_state[il], 0, init_state + (uint64_t)vh0 * D * D,
                                        (uint64_t)nv * D * D * sizeof(float)));
            for (uint32_t r = 0; r < hist_rows; r++) {
                memcpy(split_hist + (uint64_t)r * qk, init_hist + (uint64_t)r * conv_dim, qk * sizeof(float));
                memcpy(split_hist + (uint64_t)hist_rows * qk + (uint64_t)r * vloc,
                       init_hist + (uint64_t)r * conv_dim + qk + (uint64_t)vh0 * D, vloc * sizeof(float));
            }
            assert(ds4_gpu_tensor_write(sg->layer_lin_hist[il], 0, split_hist,
                                        (uint64_t)hist_rows * (qk + vloc) * sizeof(float)));
            rowg_rk[rk][i] = sg;
            mem_rk[rk][i] = (qwen4_wide_member){ .session = &sess_rk[rk][i], .tokens = {1, 2, 3}, .n = span, .row0 = i * span };
        }
        ref_after_t0_state[i] = xmalloc((size_t)state_floats * sizeof(float));
        ref_after_t0_hist[i] = xmalloc((size_t)hist_floats * sizeof(float));
        ref_after_t1_state[i] = xmalloc((size_t)state_floats * sizeof(float));
        ref_after_t1_hist[i] = xmalloc((size_t)hist_floats * sizeof(float));
    }
    free(split_hist);
    free(init_hist);
    free(init_state);

    float *x_all = xmalloc((size_t)T * E * sizeof(float));
    float *blk_ref_all = xmalloc((size_t)T * E * sizeof(float));
    for (uint64_t j = 0; j < (uint64_t)T * E; j++) x_all[j] = 0.5f * test_frand();

    qwen4_batch_tiles vt_ref = {0};
    qwen4_batch_row views_ref[QWEN4_SESSION_MEMBERS] = {0};
    ds4_decode_item items_ref[QWEN4_SESSION_MEMBERS];
    for (uint32_t i = 0; i < n_sess; i++) items_ref[i] = (ds4_decode_item){ .session = &sess_ref[i], .token = 1 };
    assert(qwen4_batch_tiles_init(&vt_ref, ws_ref, n_sess, false, false, false, false));
    assert(qwen4_batch_rows_build(views_ref, (int)n_sess, ws_ref, false, true, false));

    float *x_step = xmalloc((size_t)n_sess * E * sizeof(float));
    float *blk_step = xmalloc((size_t)n_sess * E * sizeof(float));
    for (uint32_t tok = 0; tok < span; tok++) {
        for (uint32_t i = 0; i < n_sess; i++) {
            memcpy(x_step + (size_t)i * E, x_all + (size_t)(i * span + tok) * E, E * sizeof(float));
        }
        assert(ds4_gpu_tensor_write(ws_ref->mixed, 0, x_step, (uint64_t)n_sess * E * sizeof(float)));
        bool c_ref = false;
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_linear(items_ref, (int)n_sess, views_ref, rowg_ref, ws_ref, m, &l, il, n_sess,
                                  false, &c_ref, &vt_ref) &&
               ds4_gpu_end_commands());
        assert(ds4_gpu_tensor_read(ws_ref->blk, 0, blk_step, (uint64_t)n_sess * E * sizeof(float)));
        for (uint32_t i = 0; i < n_sess; i++) {
            memcpy(blk_ref_all + (size_t)(i * span + tok) * E, blk_step + (size_t)i * E, E * sizeof(float));
            if (tok == 0u) {
                assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_state[il], 0, ref_after_t0_state[i], state_floats * sizeof(float)));
                assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_hist[il], 0, ref_after_t0_hist[i], hist_floats * sizeof(float)));
            } else if (tok == 1u) {
                assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_state[il], 0, ref_after_t1_state[i], state_floats * sizeof(float)));
                assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_hist[il], 0, ref_after_t1_hist[i], hist_floats * sizeof(float)));
            }
        }
    }
    free(blk_step);
    free(x_step);
    qwen4_batch_rows_free(views_ref, (int)n_sess);
    qwen4_batch_tiles_free(&vt_ref);

    assert(ds4_gpu_tensor_write(ws_unsplit->mixed, 0, x_all, (uint64_t)T * E * sizeof(float)));
    {
        qwen4_batch_tiles vt_u = {0};
        assert(qwen4_batch_tiles_init(&vt_u, ws_unsplit, T, false, false, false, false));
        ds4_gpu_qwen4_gdn_row grows[QWEN4_SESSION_MEMBERS];
        ds4_gpu_qwen4_gdn_snap2 gsnap2[QWEN4_SESSION_MEMBERS];
        for (uint32_t i = 0; i < n_sess; i++) {
            ds4_qwen4_gpu_graph *rg = rowg_unsplit[i];
            grows[i] = (ds4_gpu_qwen4_gdn_row){
                .state = rg->layer_lin_state[il], .hist = rg->layer_lin_hist[il],
                .snap_state = rg->snap_lin_state[il], .snap_hist = rg->snap_lin_hist[il],
                .row0 = i * span, .n_tok = span,
            };
            gsnap2[i] = (ds4_gpu_qwen4_gdn_snap2){
                .snap2_state = rg->snap2_lin_state[il], .snap2_hist = rg->snap2_lin_hist[il],
            };
        }
        const uint64_t entry0 = (uint64_t)il * QWEN4_BATCH_MAX_ROWS;
        const uint64_t v_dim = (uint64_t)V * D;
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_project(ws_unsplit->qkv, m, l.lin_qkv, ws_unsplit->mixed, T, vt_u.qkv, vt_u.mixed) &&
               qwen4_batch_project(ws_unsplit->z, m, l.lin_gate, ws_unsplit->mixed, T, vt_u.z, vt_u.mixed) &&
               qwen4_batch_project(ws_unsplit->ga, m, l.lin_alpha, ws_unsplit->mixed, T, vt_u.ga, vt_u.mixed) &&
               qwen4_batch_project(ws_unsplit->gb, m, l.lin_beta, ws_unsplit->mixed, T, vt_u.gb, vt_u.mixed) &&
               ds4_gpu_qwen4_gdn_rows_stage_snap2(ws_unsplit->batch_gdn_rows, entry0, grows, gsnap2, n_sess) &&
               ds4_gpu_qwen4_conv_stream_rows2_tensor(ws_unsplit->qkv, m->map, m->size, l.lin_conv->abs_offset,
                                                      ws_unsplit->batch_gdn_rows, entry0, grows, n_sess, T,
                                                      conv_dim, DS4_N_LIN_CONV, conv_dim, 1) &&
               ds4_gpu_qwen4_gdn_prep_tensor(ws_unsplit->qkv, ws_unsplit->ga, ws_unsplit->gb, m->map, m->size,
                                             l.lin_a->abs_offset, l.lin_dt_bias->abs_offset, T, K, V, D) &&
               ds4_gpu_qwen4_gdn_scan_out_rows_tensor(ws_unsplit->lin_o, ws_unsplit->qkv, ws_unsplit->ga,
                                                      ws_unsplit->gb, ws_unsplit->z, m->map, m->size,
                                                      l.lin_norm->abs_offset, ws_unsplit->batch_gdn_rows, entry0,
                                                      grows, n_sess, T, K, V, D, conv_dim, (uint32_t)v_dim,
                                                      DS4_RMS_EPS) &&
               qwen4_batch_proj_out(ws_unsplit, m, l.lin_out, ws_unsplit->lin_o, T, false, &vt_u, vt_u.lin_o) &&
               ds4_gpu_end_commands());
        qwen4_batch_tiles_free(&vt_u);
    }

    float *blk_u = xmalloc((size_t)T * E * sizeof(float));
    assert(ds4_gpu_tensor_read(ws_unsplit->blk, 0, blk_u, (uint64_t)T * E * sizeof(float)));
    test_check_close("wide48 unsplit blk", blk_u, blk_ref_all, (uint64_t)T * E, tol, 0.1f);

    const float tp_tol = 8e-3f;
    for (int rk = 0; rk < 2; rk++) {
        assert(ds4_gpu_tensor_write(ws_rk[rk]->mixed, 0, x_all, (uint64_t)T * E * sizeof(float)));
        bool comb = true;
        assert(ds4_gpu_begin_commands() &&
               qwen4_batch_linear_split_ragged(mem_rk[rk], (int)n_sess, NULL, rowg_rk[rk], ws_rk[rk], m, &l, il, T, &comb) &&
               !comb &&
               ds4_gpu_end_commands());
    }
    float *blk_r0 = xmalloc((size_t)T * E * sizeof(float));
    float *blk_r1 = xmalloc((size_t)T * E * sizeof(float));
    float *blk_sum = xmalloc((size_t)T * E * sizeof(float));
    assert(ds4_gpu_tensor_read(ws_rk[0]->blk, 0, blk_r0, (uint64_t)T * E * sizeof(float)) &&
           ds4_gpu_tensor_read(ws_rk[1]->blk, 0, blk_r1, (uint64_t)T * E * sizeof(float)));
    for (uint64_t j = 0; j < (uint64_t)T * E; j++) blk_sum[j] = blk_r0[j] + blk_r1[j];
    test_check_close("wide48 tp split blk sum", blk_sum, blk_ref_all, (uint64_t)T * E, tp_tol, 0.1f);
    if (mm_mode) test_check_close("wide48 tp split vs unsplit NAX blk", blk_sum, blk_u, (uint64_t)T * E, 2e-4f, 0.1f);
    free(blk_sum); free(blk_r1); free(blk_r0);
    free(blk_u);

    float *got_s = xmalloc((size_t)state_floats * sizeof(float));
    float *got_h = xmalloc((size_t)hist_floats * sizeof(float));
    float *ref_s = xmalloc((size_t)state_floats * sizeof(float));
    float *ref_h = xmalloc((size_t)hist_floats * sizeof(float));
    float *exp_s = xmalloc((size_t)state_floats * sizeof(float));
    for (uint32_t i = 0; i < n_sess; i++) {
        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->layer_lin_state[il], 0, got_s, state_floats * sizeof(float)));
        assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_state[il], 0, ref_s, state_floats * sizeof(float)));
        test_check_close("wide48 unsplit final state", got_s, ref_s, state_floats, tol, 0.01f);

        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->layer_lin_hist[il], 0, got_h, hist_floats * sizeof(float)));
        assert(ds4_gpu_tensor_read(rowg_ref[i]->layer_lin_hist[il], 0, ref_h, hist_floats * sizeof(float)));
        test_check_close("wide48 unsplit final hist", got_h, ref_h, hist_floats, tol, 0.01f);

        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->snap_lin_state[il], 0, got_s, state_floats * sizeof(float)));
        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->snap_lin_hist[il], 0, got_h, hist_floats * sizeof(float)));
        test_check_close("wide48 unsplit snap0 state", got_s, ref_after_t0_state[i], state_floats, tol, 0.01f);
        test_check_close("wide48 unsplit snap0 hist", got_h, ref_after_t0_hist[i], hist_floats, tol, 0.01f);

        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->snap2_lin_state[il], 0, got_s, state_floats * sizeof(float)));
        assert(ds4_gpu_tensor_read(rowg_unsplit[i]->snap2_lin_hist[il], 0, got_h, hist_floats * sizeof(float)));
        test_check_close("wide48 unsplit snap2 state", got_s, ref_after_t1_state[i], state_floats, tol, 0.01f);
        test_check_close("wide48 unsplit snap2 hist", got_h, ref_after_t1_hist[i], hist_floats, tol, 0.01f);

        for (int rk = 0; rk < 2; rk++) {
            const uint32_t vh0 = vh0_of[rk], nv = nv_of[rk];
            const uint64_t slice_n = (uint64_t)nv * D * D;
            ds4_qwen4_gpu_graph *sg = rowg_rk[rk][i];
            sg->pos = 13u;
            sg->snap_valid = true;
            sg->snap2_valid = true;
            if (rk == 0) {
                sg->snap_logits_valid = false;
                sg->snap_logit_rows = QWEN4_WIDE_BATCH_LOGIT_TAG | (i * span);
                sg->wide_logit_arena = ws_rk[0];
                sg->wide_logits_epoch = ws_rk[0]->wide_logits_epoch;
                sg->wide_logit_span = span;
            }
            if ((i & 1u) == 0u) {
                assert(ds4_gpu_tensor_read(sg->snap2_lin_state[il], 0, exp_s, slice_n * sizeof(float)));
                test_check_close("wide48 tp split snap2 state", exp_s,
                                 ref_after_t1_state[i] + (uint64_t)vh0 * D * D, slice_n, tp_tol, 0.01f);
                assert(qwen4_family_rewind_state(&sess_rk[rk][i], 12) && !sess_rk[rk][i].qwen4_rewound);
                assert(ds4_gpu_tensor_read(sg->layer_lin_state[il], 0, got_s, slice_n * sizeof(float)));
                assert(memcmp(got_s, exp_s, (size_t)slice_n * sizeof(float)) == 0);
            } else {
                assert(ds4_gpu_tensor_read(sg->snap_lin_state[il], 0, exp_s, slice_n * sizeof(float)));
                test_check_close("wide48 tp split snap0 state", exp_s,
                                 ref_after_t0_state[i] + (uint64_t)vh0 * D * D, slice_n, tp_tol, 0.01f);
                assert(qwen4_family_rewind_state(&sess_rk[rk][i], 11) && !sess_rk[rk][i].qwen4_rewound);
                assert(ds4_gpu_tensor_read(sg->layer_lin_state[il], 0, got_s, slice_n * sizeof(float)));
                assert(memcmp(got_s, exp_s, (size_t)slice_n * sizeof(float)) == 0);
            }
        }
    }
    free(exp_s);
    free(ref_h);
    free(ref_s);
    free(got_h);
    free(got_s);

    for (uint32_t i = 0; i < n_sess; i++) {
        ds4_gpu_tensor_free(rowg_ref[i]->layer_lin_state[il]);
        ds4_gpu_tensor_free(rowg_ref[i]->layer_lin_hist[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->layer_lin_state[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->layer_lin_hist[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->snap_lin_state[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->snap_lin_hist[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->snap2_lin_state[il]);
        ds4_gpu_tensor_free(rowg_unsplit[i]->snap2_lin_hist[il]);
        for (int rk = 0; rk < 2; rk++) {
            ds4_gpu_tensor_free(rowg_rk[rk][i]->layer_lin_state[il]);
            ds4_gpu_tensor_free(rowg_rk[rk][i]->layer_lin_hist[il]);
            ds4_gpu_tensor_free(rowg_rk[rk][i]->snap_lin_state[il]);
            ds4_gpu_tensor_free(rowg_rk[rk][i]->snap_lin_hist[il]);
            ds4_gpu_tensor_free(rowg_rk[rk][i]->snap2_lin_state[il]);
            ds4_gpu_tensor_free(rowg_rk[rk][i]->snap2_lin_hist[il]);
            free(sess_rk[rk][i].logits);
        }
        free(ref_after_t0_state[i]);
        free(ref_after_t0_hist[i]);
        free(ref_after_t1_state[i]);
        free(ref_after_t1_hist[i]);
    }
    free(blk_ref_all);
    free(x_all);
    test_free_workspace(ws_rk[1]);
    test_free_workspace(ws_rk[0]);
    test_free_workspace(ws_unsplit);
    test_free_workspace(ws_ref);
    unsetenv("DS4_QWEN4_BATCH_PROJECT_MM");
    g_qwen4_fast_batch_moe = false;
    a->used = mark;
}

static __attribute__((noinline)) void test_wide48_paused_session_logits_eviction(void) {
    const uint32_t V = DS4_N_VOCAB;
    const uint64_t row_bytes = (uint64_t)V * sizeof(float);
    ds4_engine eng = {0};
    eng.backend = DS4_BACKEND_METAL;
    ds4_qwen4_gpu_graph arena_g = {0};
    arena_g.batch_logits = ds4_gpu_tensor_alloc(6u * row_bytes);
    assert(arena_g.batch_logits != NULL);
    arena_g.wide_logits_epoch = 1u;
    eng.qwen4_shared_workspace = &arena_g;

    float *src = xmalloc(6u * (size_t)row_bytes);
    for (uint32_t r = 0; r < 6u; r++) {
        for (uint32_t j = 0; j < V; j++) {
            src[(size_t)r * V + j] = (float)(r * 100u + (j % 17u)) + 0.25f;
        }
    }
    assert(ds4_gpu_tensor_write(arena_g.batch_logits, 0, src, 6u * row_bytes));

    ds4_session sA = {0}, sB = {0};
    sA.engine = &eng;
    sB.engine = &eng;
    sA.logits = xmalloc((size_t)row_bytes);
    sB.logits = xmalloc((size_t)row_bytes);
    sA.qwen4_graph.snap_logit_cap = 4u;
    sA.qwen4_graph.snap_logits = ds4_gpu_tensor_alloc(4u * row_bytes);
    assert(sA.qwen4_graph.snap_logits != NULL);

    sA.qwen4_graph.snap_logits_valid = false;
    sA.qwen4_graph.snap_logit_rows = QWEN4_WIDE_BATCH_LOGIT_TAG | 0u;
    sA.qwen4_graph.wide_logit_arena = &arena_g;
    sA.qwen4_graph.wide_logits_epoch = arena_g.wide_logits_epoch;
    sA.qwen4_graph.wide_logit_span = 3u;
    sA.qwen4_device_logits_valid = true;
    sA.qwen4_device_logits_row = 2u;

    sB.qwen4_graph.snap_logits_valid = false;
    sB.qwen4_graph.snap_logit_rows = QWEN4_WIDE_BATCH_LOGIT_TAG | 3u;
    sB.qwen4_graph.wide_logit_arena = &arena_g;
    sB.qwen4_graph.wide_logits_epoch = arena_g.wide_logits_epoch;
    sB.qwen4_graph.wide_logit_span = 3u;
    sB.qwen4_device_logits_valid = true;
    sB.qwen4_device_logits_row = 4u;

    arena_g.wide_logit_owners[0] = &sA;
    arena_g.wide_logit_owners[1] = &sB;
    arena_g.wide_logit_owner_count = 2u;

    assert(ds4_session_materialize_logits(&sB));
    assert(!sB.qwen4_device_logits_valid);
    assert(memcmp(sB.logits, src + (size_t)4u * V, (size_t)row_bytes) == 0);

    ds4_session *keep_b[1] = { &sB };
    assert(qwen4_arena_evict_wide_logits(&arena_g, keep_b, 1u));
    assert(arena_g.wide_logits_epoch == 2u);
    assert(arena_g.wide_logit_owner_count == 0u);
    assert(sA.qwen4_graph.snap_logits_valid);
    assert(sA.qwen4_graph.snap_logit_rows == 3u);
    assert(sA.qwen4_device_logits_valid && sA.qwen4_device_logits_row == 2u);

    float *poison = xmalloc(6u * (size_t)row_bytes);
    for (size_t k = 0; k < (size_t)6u * V; k++) poison[k] = -999.0f;
    assert(ds4_gpu_tensor_write(arena_g.batch_logits, 0, poison, 6u * row_bytes));

    float *got = xmalloc((size_t)row_bytes);
    assert(qwen4_family_device_logits(&sA, got) == 1);
    assert(memcmp(got, src + (size_t)2u * V, (size_t)row_bytes) == 0);
    assert(qwen4_graph_read_saved_logit_row(&sA.qwen4_graph, 0u, got));
    assert(memcmp(got, src + (size_t)0u * V, (size_t)row_bytes) == 0);
    assert(qwen4_graph_read_saved_logit_row(&sA.qwen4_graph, 1u, got));
    assert(memcmp(got, src + (size_t)1u * V, (size_t)row_bytes) == 0);

    sB.qwen4_graph.snap_logits_valid = false;
    sB.qwen4_graph.snap_logit_rows = QWEN4_WIDE_BATCH_LOGIT_TAG | 3u;
    sB.qwen4_graph.wide_logit_arena = &arena_g;
    sB.qwen4_graph.wide_logits_epoch = 1u;
    sB.qwen4_graph.wide_logit_span = 3u;
    sB.qwen4_device_logits_valid = true;
    sB.qwen4_device_logits_row = 4u;
    assert(qwen4_family_device_logits(&sB, got) == -1);

    free(got);
    free(poison);
    free(src);
    ds4_gpu_tensor_free(sA.qwen4_graph.snap_logits);
    ds4_gpu_tensor_free(arena_g.batch_logits);
    free(sB.logits);
    free(sA.logits);
    printf("  WIDE48 paused-session batch_logits eviction + epoch guard: ok\n");
}

static __attribute__((noinline)) void test_wide48_depth2_policy_and_auto_leader_tables(void) {
    ds4_engine e = {0};
    ds4_qwen4_gpu_graph arena = {0};
    uint8_t fake_map[64] = {0};
    const uint32_t saved_ple_ngram = g_ds4_shape.n_ple_ngram;
    const uint32_t saved_ple_heads_per = g_ds4_shape.n_ple_heads_per_ngram;
    g_ds4_shape.n_ple_ngram = 2u;
    g_ds4_shape.n_ple_heads_per_ngram = 8u;
    ds4_tensor fake_ngram = {
        .bytes = 64,
        .dim = { DS4_N_EMBD / DS4_N_PLE_HEADS, g_ds4_qwen4_ple.n_rows ? g_ds4_qwen4_ple.n_rows : 8 },
        .type = DS4_TENSOR_BF16,
    };
    e.backend = DS4_BACKEND_METAL;
    e.model.ngram_tensor = &fake_ngram;
    e.model.ngram_map = fake_map;
    e.weights.token_embd = &fake_ngram;
    arena.cap_tokens = QWEN4_SESSION_ROWS;
    arena.mid = ds4_gpu_tensor_alloc((uint64_t)QWEN4_SESSION_ROWS * (DS4_N_HC + 1u) * DS4_N_EMBD * sizeof(float));
    arena.part = ds4_gpu_tensor_alloc(2u * (uint64_t)QWEN4_SESSION_ROWS * (DS4_N_HC + 1u) * DS4_N_EMBD * sizeof(float));
    assert(arena.mid && arena.part);

    unsetenv("DS4_QWEN4_WIDE_DEPTH");
    e.qwen4_batch_spec_cycles = 0u;
    e.qwen4_batch_p = 0.0f;
    assert(!qwen4_wide_depth2_wanted(&e, &arena, 8, 3, true));
    e.qwen4_batch_spec_cycles = 7u;
    e.qwen4_batch_p = 0.90f;
    assert(!qwen4_wide_depth2_wanted(&e, &arena, 8, 3, true));
    e.qwen4_batch_spec_cycles = 8u;
    e.qwen4_batch_p = 0.70f;
    assert(!qwen4_wide_depth2_wanted(&e, &arena, 8, 3, true));
    e.qwen4_batch_p = 0.75f;
    assert(qwen4_wide_depth2_wanted(&e, &arena, 8, 3, true));
    assert(!qwen4_wide_depth2_wanted(&e, &arena, 16, 3, true));
    e.qwen4_batch_p = 0.79f;
    assert(qwen4_wide_depth2_wanted(&e, &arena, 16, 3, true));
    e.tp.active = true;
    assert(!qwen4_wide_depth2_wanted(&e, &arena, 16, 3, true));
    e.qwen4_batch_p = 0.81f;
    assert(qwen4_wide_depth2_wanted(&e, &arena, 16, 3, true));
    e.tp.active = false;

    const uint8_t *saved_kept = g_qwen4_ngram_kept_map;
    const uint8_t *saved_refused = g_qwen4_ngram_refused_map;
    g_qwen4_ngram_kept_map = NULL;
    g_qwen4_ngram_refused_map = fake_map;
    assert(qwen4_family_tp_auto_leader_tables(&e, true));
    assert(qwen4_family_tp_auto_leader_tables(&e, false));
    e.model.ngram_map = NULL;
    assert(qwen4_family_tp_auto_leader_tables(&e, true));
    assert(!qwen4_family_tp_auto_leader_tables(&e, false));
    e.model.ngram_map = fake_map;
    g_qwen4_ngram_kept_map = fake_map;
    g_qwen4_ngram_refused_map = NULL;
    assert(!qwen4_family_tp_auto_leader_tables(&e, true));
    assert(qwen4_family_tp_auto_leader_tables(&e, false));
    g_qwen4_ngram_kept_map = saved_kept;
    g_qwen4_ngram_refused_map = saved_refused;
    g_ds4_shape.n_ple_ngram = saved_ple_ngram;
    g_ds4_shape.n_ple_heads_per_ngram = saved_ple_heads_per;

    {
        const bool saved_attn = g_qwen4_tp_split_attn;
        const bool saved_shared = g_qwen4_tp_split_shared;
        const bool saved_delta = g_qwen4_tp_split_delta;
        const bool saved_vocab = g_qwen4_tp_split_vocab;
        const uint32_t saved_world = g_qwen4_tp_plan_world;
        ds4_engine *tpe = calloc(1, sizeof(*tpe));
        assert(tpe);
        ds4_tensor q8_t = { .type = DS4_TENSOR_Q8_0 };
        ds4_tensor f32_t = { .type = DS4_TENSOR_F32 };
        tpe->backend = DS4_BACKEND_METAL;
        tpe->ssd_streaming = false;
        tpe->weights.output = &q8_t;
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            ds4_layer_weights *lw = &tpe->weights.layer[il];
            lw->ffn_gate_shexp = &q8_t;
            lw->ffn_up_shexp = &q8_t;
            lw->ffn_down_shexp = &q8_t;
            if (il + DS4_N_NEXTN_PREDICT < DS4_N_LAYER && ds4_qwen4_layer_is_linear(il)) {
                lw->lin_qkv = &q8_t;
                lw->lin_gate = &q8_t;
                lw->lin_out = &q8_t;
                lw->lin_alpha = &f32_t;
                lw->lin_beta = &f32_t;
            } else {
                lw->attn_q = &q8_t;
                lw->attn_output = &q8_t;
            }
        }
        ds4_engine_options opt = {0};
        opt.tp.role = DS4_TP_LEADER;
        opt.tp.workers = 2u;
        unsetenv("DS4_QWEN4_TP_ATTN_SPLIT");
        unsetenv("DS4_QWEN4_TP_DELTA_SPLIT");
        assert(qwen4_family_tp_open(tpe, &opt, true));
        assert(!g_qwen4_tp_split_attn && !g_qwen4_tp_split_delta);
        assert(g_qwen4_tp_split_shared && g_qwen4_tp_split_vocab);

        setenv("DS4_QWEN4_TP_ATTN_SPLIT", "1", 1);
        setenv("DS4_QWEN4_TP_DELTA_SPLIT", "1", 1);
        assert(qwen4_family_tp_open(tpe, &opt, true));
        assert(g_qwen4_tp_split_attn && g_qwen4_tp_split_delta);
        unsetenv("DS4_QWEN4_TP_ATTN_SPLIT");
        unsetenv("DS4_QWEN4_TP_DELTA_SPLIT");

        ds4_session *tps = calloc(1, sizeof(*tps));
        assert(tps);
        tps->engine = tpe;
        tps->qwen4_graph.tp_world = 2u;
        const bool saved_dl = g_tp_decode_leader;
        g_tp_decode_leader = true;
        assert(qwen4_tp_leader_alone_refused(&tps->qwen4_graph) != NULL);
        assert(!qwen4_graph_tp_leader_alone_ok(&tps->qwen4_graph));
        g_qwen4_tp_leader_alone_bound = true;
        g_qwen4_tp_leader_alone_agreed = true;
        tps->qwen4_graph.tp_bound_world = 2u;
        assert(qwen4_graph_tp_leader_alone_ok(&tps->qwen4_graph));
        g_qwen4_tp_leader_alone_agreed = false;
        assert(!qwen4_graph_tp_leader_alone_ok(&tps->qwen4_graph));
        g_qwen4_tp_leader_alone_bound = false;
        g_tp_decode_leader = saved_dl;

        {
            const uint32_t saved_nextn = g_ds4_shape.n_nextn_predict;
            g_ds4_shape.n_nextn_predict = 1u;
            ds4_gpu_tensor *slots[DS4_MAX_LAYER * DS4_TP_GATES_PER_LAYER] = {0};
            ds4_gpu_tensor *fake_blk = arena.mid;
            ds4_gpu_tensor *fake_tp0 = arena.part;
            slots[0 * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN] = fake_tp0;
            slots[0 * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN] = fake_tp0;
            const uint32_t nextn_il = DS4_N_LAYER - 1u;
            slots[nextn_il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN] = fake_tp0;
            slots[nextn_il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN] = fake_tp0;
            tps->qwen4_graph.blk = fake_blk;
            tps->qwen4_graph.tp_out = slots;
            assert(!ds4_qwen4_layer_is_nextn(0u));
            assert(ds4_qwen4_layer_is_nextn(nextn_il));
            assert(qwen4_graph_tp_attn_out(&tps->qwen4_graph, 0u, 1u) == fake_tp0);
            assert(qwen4_graph_tp_attn_out(&tps->qwen4_graph, 0u, 2u) == fake_blk);
            assert(qwen4_graph_tp_attn_out(&tps->qwen4_graph, nextn_il, 1u) == fake_blk);
            assert(qwen4_graph_tp_ffn_out(&tps->qwen4_graph, nextn_il, 1u) == fake_blk);
            g_ds4_shape.n_nextn_predict = saved_nextn;
        }

        {
            unsetenv("DS4_QWEN4_MTP_DEPTH");
            unsetenv("DS4_QWEN4_MTP_LEGACY_POLICY");
            ds4_session *ws = calloc(1, sizeof(*ws));
            assert(ws);
            ws->engine = tpe;
            for (int step = 0; step < 8; step++) qwen4_spec_note_first_draft(tps, true);
            assert(qwen4_spec_depth(tps) == 3 && tps->qwen4_depth3_engaged);
            assert(qwen4_spec_depth(ws) == 2 && !ws->qwen4_depth3_engaged);

            char rerr[128] = "";
            const ds4_tokens empty_prompt = {0};
            tps->checkpoint_valid = false;
            assert(qwen4_family_prefill(tps, &empty_prompt, rerr, sizeof(rerr)) == 0);
            assert(!tps->qwen4_depth3_engaged && tps->qwen4_depth_cycles == 0u && tps->qwen4_depth_window == 0u);
            assert(qwen4_spec_depth(tps) == qwen4_spec_depth(ws));

            for (int step = 0; step < 8; step++) qwen4_spec_note_first_draft(tps, true);
            assert(qwen4_spec_depth(tps) == 3 && tps->qwen4_depth3_engaged);
            assert(qwen4_family_stage_reset(tps, rerr, sizeof(rerr)) == 0);
            assert(!tps->qwen4_depth3_engaged && tps->qwen4_depth_cycles == 0u && tps->qwen4_depth_window == 0u);
            assert(qwen4_spec_depth(tps) == qwen4_spec_depth(ws));

            for (int step = 0; step < 8; step++) qwen4_spec_note_first_draft(tps, true);
            tps->qwen4_second_window = 0x3fu;
            tps->qwen4_second_samples = 6u;
            assert(qwen4_spec_depth(tps) >= 3 && tps->qwen4_depth3_engaged);
            assert(ds4_qwen4_tp_prepare_restore(tps, rerr, sizeof(rerr)) == 0);
            assert(!tps->qwen4_depth3_engaged && tps->qwen4_depth_cycles == 0u &&
                   tps->qwen4_second_window == 0u && tps->qwen4_second_samples == 0u);
            assert(qwen4_spec_depth(tps) == qwen4_spec_depth(ws));

            const bool saved_tp_active = tpe->tp.active;
            tpe->tp.active = false;
            tps->qwen4_graph.tp_world = 1u;
            for (int step = 0; step < 8; step++) qwen4_spec_note_first_draft(tps, true);
            assert(qwen4_spec_depth(tps) == 3 && tps->qwen4_depth3_engaged);
            tps->checkpoint_valid = false;
            assert(qwen4_family_prefill(tps, &empty_prompt, rerr, sizeof(rerr)) == 0);
            assert(tps->qwen4_depth3_engaged && qwen4_spec_depth(tps) == 3);
            tpe->tp.active = saved_tp_active;
            tps->qwen4_graph.tp_world = 2u;
            free(ws);
        }

        free(tps);
        free(tpe);

        g_qwen4_tp_split_attn = saved_attn;
        g_qwen4_tp_split_shared = saved_shared;
        g_qwen4_tp_split_delta = saved_delta;
        g_qwen4_tp_split_vocab = saved_vocab;
        g_qwen4_tp_plan_world = saved_world;
    }

    ds4_gpu_tensor_free(arena.part);
    ds4_gpu_tensor_free(arena.mid);
    printf("  WIDE48 depth-2 warmup policy + rank-1 auto leader table fallback + default TP splits: ok\n");
}

static __attribute__((noinline)) void test_wide48_depth2_gdn_ple_snap2_and_rewind(test_arena *a, const ds4_model *m) {
    test_wide48_depth2_gdn_ple_snap2_and_rewind_mode(a, m, false);
    test_wide48_depth2_gdn_ple_snap2_and_rewind_mode(a, m, true);
    test_wide48_paused_session_logits_eviction();
    test_wide48_depth2_policy_and_auto_leader_tables();
    printf("  WIDE48 depth-2 (16x3=48 rows) MV <=5e-5 + NAX MM + 2-Mac TP split GDN snap/snap2 + 0-ULP rewind: ok\n");
}

int main(void) {
    test_configure_shape();
    test_scratch_reservation_forked();
    test_moe_mm_min_and_asymmetric_splits();
    assert(ds4_gpu_init());
    test_policy_checks();

    test_arena arena;
    test_arena_init(&arena, 64u * 1024u * 1024u);
    assert(ds4_gpu_add_weight_map(arena.base, arena.size));
    ds4_model m = {0};
    m.map = arena.base;
    m.size = arena.size;

    test_batch_linear_tp_split_parity(&arena, &m);
    test_batch_attention_tp_split_parity(&arena, &m, 2u);
    test_batch_attention_tp_split_parity(&arena, &m, 4u);
    test_batch_vocab_split_and_attn_combine(&arena, &m);
    test_batch_mtp_prime_wave_parity(&arena, &m);
    test_mtp_frontier_swap_parity();
    test_unpooled_gdn_scan_rows2_t2_8(&arena, &m);
    test_batch_fusions_and_window_keep_policy();
    test_batch_gpu_argmax_parity();
    test_wide48_depth2_gdn_ple_snap2_and_rewind(&arena, &m);

    ds4_gpu_cleanup();
    free(arena.base);
    printf("Qwen3.8 TP batch split tests: all passed\n");
    return 0;
}

#else
int main(void) {
    printf("Qwen3.8 TP batch split tests: skipped (no Metal)\n");
    return 0;
}
#endif
