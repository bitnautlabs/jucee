#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

enum {
    ROWS = 4096, HEADS = 64, LORA = 512, NOPE = 256, VALUE = 256, POOL = 4, TOP_POOLS = 512,
    SELECTED = TOP_POOLS * POOL + POOL - 1, DENSE_LIMIT = SELECTED, SLICE = 2048,
    EMBD = 4096, HC = 4, MIX = (2 + HC) * HC, SINKHORN = 20, REPS = 5, WARM = 2,
    LORA_Q = 1536, KDA = 64 * 128, KDA_HEADS = 64, KDA_RANK = 128, IDX_HEADS = 32, IDX_DIM = 128,
    N_EXPERT = 288, TOPK = 8, FF = 2048,
};
enum { Q8_0 = 8u, Q4_K = 12u };
#define ROUTE_SEED 0x2545f4914f6cdd1dull
#define SWIGLU_LIMIT 10.0f

static const uint32_t g_positions[] = {0, 8192, 28672};

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static uint32_t rnd_u32(uint32_t n) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)((g_rng >> 32) % n);
}

static void require(bool ok, const char *what) {
    if (!ok) { printf("FAIL: %s\n", what); exit(1); }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

typedef bool (*bench_fn)(void *ctx);

static double median_ms(bench_fn fn, void *ctx) {
    double t[REPS];
    for (int i = 0; i < WARM + REPS; i++) {
        const double t0 = now_s();
        require(ds4_gpu_begin_commands() != 0, "begin commands");
        require(fn(ctx), "timed call");
        require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end commands");
        if (i >= WARM) t[i - WARM] = (now_s() - t0) * 1e3;
    }
    qsort(t, REPS, sizeof(*t), cmp_double);
    return t[REPS / 2];
}

static ds4_gpu_tensor *upload(const void *p, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    require(t && ds4_gpu_tensor_write(t, 0, p, bytes), "upload");
    return t;
}

static ds4_gpu_tensor *random_f32(uint64_t n, float amp) {
    float *h = malloc(n * 4);
    require(h != NULL, "host allocation");
    for (uint64_t i = 0; i < n; i++) h[i] = rnd() * amp;
    ds4_gpu_tensor *t = upload(h, n * 4);
    free(h);
    return t;
}

static ds4_gpu_tensor *random_f16(uint64_t n, float amp) {
    __fp16 *h = malloc(n * 2);
    require(h != NULL, "host allocation");
    for (uint64_t i = 0; i < n; i++) h[i] = (__fp16)(rnd() * amp);
    ds4_gpu_tensor *t = upload(h, n * 2);
    free(h);
    return t;
}

typedef struct {
    const char *name;
    uint32_t in, out;
    uint64_t off;
} proj;

static proj g_dsa[] = {
    {"q_a", EMBD, LORA_Q, 0}, {"kv_a", EMBD, LORA, 0}, {"q_b", LORA_Q, HEADS * NOPE, 0},
    {"indexer q_b", LORA_Q, IDX_HEADS * IDX_DIM, 0}, {"attn_output", HEADS * VALUE, EMBD, 0},
};
static proj g_kda[] = {
    {"q", EMBD, KDA, 0}, {"k", EMBD, KDA, 0}, {"v", EMBD, KDA, 0}, {"f_a", EMBD, KDA_RANK, 0},
    {"g_a", EMBD, KDA_RANK, 0}, {"beta", EMBD, KDA_HEADS, 0},
    {"f_b", KDA_RANK, KDA, 0}, {"g_b", KDA_RANK, KDA, 0}, {"kda_output", KDA, EMBD, 0},
};
static proj g_shared[] = {
    {"shared gate", EMBD, FF, 0}, {"shared up", EMBD, FF, 0}, {"shared down", FF, EMBD, 0},
};

typedef struct {
    unsigned char *map;
    uint64_t bytes, kb_off, vb_off, fn_off, scale_off, base_off, norm_off;
    uint64_t gate_off, up_off, down_off;
    uint64_t qconv_off, kconv_off, vconv_off, alog_off, dt_off, onorm_off;
} model;

static model g_m;
static const uint64_t g_gate_row = (EMBD / 256) * 144, g_down_row = (FF / 256) * 144;

static uint64_t q8_bytes(uint32_t in, uint32_t out) { return (uint64_t)out * (in / 32) * 34; }

static void lay(proj *p, size_t n, uint64_t *at) {
    for (size_t i = 0; i < n; i++) { p[i].off = *at; *at += q8_bytes(p[i].in, p[i].out); }
}

static void fill_q8_0(unsigned char *dst, uint64_t blocks) {
    for (uint64_t i = 0; i < blocks; i++) {
        unsigned char *b = dst + i * 34u;
        const _Float16 d = (_Float16)(0.004f * (1 + (i % 5)));
        memcpy(b, &d, 2);
        for (int k = 0; k < 32; k++) b[2 + k] = (unsigned char)(int8_t)(rnd() * 120.0f);
    }
}

static void fill_projs(const proj *p, size_t n) {
    for (size_t i = 0; i < n; i++) fill_q8_0(g_m.map + p[i].off, q8_bytes(p[i].in, p[i].out) / 34);
}

static void build_model(void) {
    uint64_t at = 16384;
    g_m.kb_off = at; at += (uint64_t)HEADS * LORA * (NOPE / 32) * 34;
    g_m.vb_off = at; at += (uint64_t)HEADS * VALUE * (LORA / 32) * 34;
    g_m.fn_off = at; at += (uint64_t)MIX * HC * EMBD * 2;
    g_m.scale_off = at; at += 64;
    g_m.base_off = at; at += 256;
    g_m.norm_off = at; at += (uint64_t)EMBD * 4;
    lay(g_dsa, sizeof(g_dsa) / sizeof(*g_dsa), &at);
    lay(g_kda, sizeof(g_kda) / sizeof(*g_kda), &at);
    lay(g_shared, sizeof(g_shared) / sizeof(*g_shared), &at);
    g_m.qconv_off = at; at += (uint64_t)KDA * 4 * 4;
    g_m.kconv_off = at; at += (uint64_t)KDA * 4 * 4;
    g_m.vconv_off = at; at += (uint64_t)KDA * 4 * 4;
    g_m.alog_off = at; at += (uint64_t)KDA_HEADS * 4;
    g_m.dt_off = at; at += (uint64_t)KDA * 4;
    g_m.onorm_off = at; at += 128 * 4;
    at = (at + 16383) / 16384 * 16384;
    g_m.gate_off = at; at += g_gate_row * FF * N_EXPERT;
    g_m.up_off = at; at += g_gate_row * FF * N_EXPERT;
    g_m.down_off = at; at += g_down_row * EMBD * N_EXPERT;
    g_m.bytes = (at + 16383) / 16384 * 16384;
    g_m.map = mmap(NULL, g_m.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(g_m.map != MAP_FAILED, "model map");

    fill_q8_0(g_m.map + g_m.kb_off, (uint64_t)HEADS * LORA * (NOPE / 32));
    fill_q8_0(g_m.map + g_m.vb_off, (uint64_t)HEADS * VALUE * (LORA / 32));
    uint16_t *fn = (uint16_t *)(g_m.map + g_m.fn_off);
    for (uint64_t i = 0; i < (uint64_t)MIX * HC * EMBD; i++) {
        const float v = rnd() * 0.02f;
        uint32_t b; memcpy(&b, &v, 4);
        fn[i] = (uint16_t)(b >> 16);
    }
    float *scale = (float *)(g_m.map + g_m.scale_off), *base = (float *)(g_m.map + g_m.base_off);
    float *norm = (float *)(g_m.map + g_m.norm_off);
    for (int i = 0; i < 3; i++) scale[i] = 0.5f + 0.1f * (float)i;
    for (int i = 0; i < MIX; i++) base[i] = rnd() * 0.1f;
    for (int i = 0; i < EMBD; i++) norm[i] = 1.0f + rnd() * 0.1f;
    fill_projs(g_dsa, sizeof(g_dsa) / sizeof(*g_dsa));
    fill_projs(g_kda, sizeof(g_kda) / sizeof(*g_kda));
    fill_projs(g_shared, sizeof(g_shared) / sizeof(*g_shared));
    float *conv = (float *)(g_m.map + g_m.qconv_off);
    for (uint64_t i = 0; i < (uint64_t)KDA * 4 * 3; i++) conv[i] = rnd() * 0.3f;
    float *alog = (float *)(g_m.map + g_m.alog_off), *dt = (float *)(g_m.map + g_m.dt_off);
    for (int i = 0; i < KDA_HEADS; i++) alog[i] = rnd() * 0.5f;
    for (int i = 0; i < KDA; i++) dt[i] = rnd() * 0.1f;
    float *onorm = (float *)(g_m.map + g_m.onorm_off);
    for (int i = 0; i < 128; i++) onorm[i] = 1.0f + rnd() * 0.1f;
    uint64_t r = 88172645463325252ull;
    for (uint64_t o = g_m.gate_off; o < g_m.bytes; o += 8) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        memcpy(g_m.map + o, &r, 8);
    }
    for (uint64_t o = g_m.gate_off; o + 144 <= g_m.bytes; o += 144) {
        const uint16_t d = 0x1800, dm = 0x1400;
        memcpy(g_m.map + o, &d, 2);
        memcpy(g_m.map + o + 2, &dm, 2);
    }
    require(ds4_gpu_set_model_map(g_m.map, g_m.bytes), "model registration");
}

static void route(int32_t *sel, float *w) {
    double cw[N_EXPERT];
    double total = 0.0;
    for (int e = 0; e < N_EXPERT; e++) { total += 1.0 / sqrt((double)(e + 1)); cw[e] = total; }
    uint64_t s = ROUTE_SEED;
    for (uint32_t t = 0; t < ROWS; t++) {
        int32_t *row = sel + (uint64_t)t * TOPK;
        for (uint32_t k = 0; k < TOPK; ) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            const double target = (double)(s >> 11) * (1.0 / 9007199254740992.0) * total;
            int e = 0;
            while (e < N_EXPERT - 1 && cw[e] <= target) e++;
            bool dup = false;
            for (uint32_t j = 0; j < k; j++) dup |= row[j] == e;
            if (dup) continue;
            row[k] = e;
            w[(uint64_t)t * TOPK + k] = 1.0f / TOPK;
            k++;
        }
    }
}

typedef struct {
    uint32_t pos0, cap;
    ds4_gpu_tensor *q, *qk_low, *lora, *heads, *kv, *rope, *sel;
    ds4_gpu_tensor *stream, *mix, *split, *collapsed, *normed, *normed_h, *block, *stream_out;
} parts;

static bool attention_chunk(void *ctx) {
    parts *p = ctx;
    bool ok = ds4_gpu_glm_qk_lowrank_typed_batch_tensor(p->qk_low, p->q, g_m.map, g_m.bytes, g_m.kb_off,
                                                        Q8_0, ROWS, HEADS, LORA, NOPE, NOPE) != 0;
    for (uint32_t t0 = 0; ok && t0 < ROWS; ) {
        const uint32_t slice_pos = p->pos0 + t0;
        uint32_t slice = ROWS - t0 < SLICE ? ROWS - t0 : SLICE;
        const bool causal = slice_pos < DENSE_LIMIT;
        if (causal && slice > DENSE_LIMIT - slice_pos) slice = DENSE_LIMIT - slice_pos;
        ds4_gpu_tensor *qv = ds4_gpu_tensor_view(p->q, (uint64_t)t0 * HEADS * NOPE * 4, (uint64_t)slice * HEADS * NOPE * 4);
        ds4_gpu_tensor *lv = ds4_gpu_tensor_view(p->qk_low, (uint64_t)t0 * HEADS * LORA * 4, (uint64_t)slice * HEADS * LORA * 4);
        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(p->lora, (uint64_t)t0 * HEADS * LORA * 4, (uint64_t)slice * HEADS * LORA * 4);
        ds4_gpu_tensor *hv = ds4_gpu_tensor_view(p->heads, (uint64_t)t0 * HEADS * VALUE * 4, (uint64_t)slice * HEADS * VALUE * 4);
        ds4_gpu_tensor *sv = causal ? NULL :
            ds4_gpu_tensor_view(p->sel, (uint64_t)t0 * SELECTED * 4, (uint64_t)slice * SELECTED * 4);
        ok = qv && lv && ov && hv && (causal || sv);
        const uint32_t n_rows = p->pos0 + ROWS;
        if (ok && causal) {
            ok = ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
                     ov, qv, lv, p->kv, p->rope, slice, slice_pos, n_rows < DENSE_LIMIT ? n_rows : DENSE_LIMIT,
                     p->cap, true, HEADS, LORA, NOPE, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) != 0;
        } else if (ok) {
            ok = ds4_gpu_glm_attention_indexed_batch_lora_tensor(
                     ov, qv, lv, p->kv, p->rope, sv, slice, SELECTED, p->cap, true, HEADS, LORA, NOPE, 0, 0,
                     10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) != 0;
        }
        if (ok) ok = ds4_gpu_glm_value_project_typed_batch_heads_tensor(hv, NULL, ov, g_m.map, g_m.bytes,
                                                                        g_m.vb_off, Q8_0, slice, HEADS, LORA,
                                                                        VALUE) != 0;
        ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(ov);
        ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(sv);
        t0 += slice;
    }
    return ok;
}

static bool hc_site(void *ctx) {
    parts *p = ctx;
    return ds4_gpu_hc_rms_project_rows_tensor(p->mix, p->stream, g_m.map, g_m.bytes, g_m.fn_off, 1,
                                              HC * EMBD, MIX, ROWS, 1.0e-5f) != 0 &&
           ds4_gpu_hc_split_weighted_sum_tensor(p->collapsed, p->split, p->mix, p->stream, g_m.map,
                                                g_m.bytes, g_m.scale_off, g_m.base_off, EMBD, HC, SINKHORN,
                                                1.0e-6f) != 0 &&
           ds4_gpu_rms_norm_weight_rows_half_tensor(p->normed, p->normed_h, p->collapsed, g_m.map,
                                                    g_m.bytes, g_m.norm_off, EMBD, ROWS, 1.0e-5f) != 0 &&
           ds4_gpu_hc_expand_split_tensor(p->stream_out, p->block, p->stream, p->split, EMBD, HC) != 0;
}

static void selection(parts *p) {
    uint32_t *sel = malloc((uint64_t)ROWS * SELECTED * 4);
    uint32_t *pick = malloc((uint64_t)(p->cap / POOL + 1) * 4);
    require(sel && pick, "selection allocation");
    for (uint32_t t = 0; t < ROWS; t++) {
        const uint32_t pos = p->pos0 + t, pools = (pos + 1u) / POOL;
        uint32_t *row = sel + (uint64_t)t * SELECTED;
        for (uint32_t i = 0; i < SELECTED; i++) row[i] = 0xffffffffu;
        if (pos < DENSE_LIMIT || pools < TOP_POOLS) continue;
        for (uint32_t i = 0; i < pools; i++) pick[i] = i;
        for (uint32_t i = 0; i < TOP_POOLS; i++) {
            const uint32_t j = i + rnd_u32(pools - i);
            const uint32_t v = pick[j]; pick[j] = pick[i]; pick[i] = v;
            for (uint32_t r = 0; r < POOL; r++) row[i * POOL + r] = pick[i] * POOL + r;
        }
        for (uint32_t r = 0; r < POOL - 1u && pools * POOL + r <= pos; r++) row[TOP_POOLS * POOL + r] = pools * POOL + r;
    }
    p->sel = upload(sel, (uint64_t)ROWS * SELECTED * 4);
    free(sel); free(pick);
}

static void setup_attention(parts *p, uint32_t pos0) {
    p->pos0 = pos0;
    p->cap = pos0 + ROWS;
    p->q = random_f32((uint64_t)ROWS * HEADS * NOPE, 1.0f);
    p->kv = random_f16((uint64_t)p->cap * LORA, 0.5f);
    p->rope = ds4_gpu_tensor_alloc(64);
    p->qk_low = ds4_gpu_tensor_alloc((uint64_t)ROWS * HEADS * LORA * 4);
    p->lora = ds4_gpu_tensor_alloc((uint64_t)ROWS * HEADS * LORA * 4);
    p->heads = ds4_gpu_tensor_alloc((uint64_t)ROWS * HEADS * VALUE * 4);
    require(p->rope && p->qk_low && p->lora && p->heads, "attention allocation");
    selection(p);
}

static void setup_hc(parts *p) {
    const uint64_t stream_n = (uint64_t)ROWS * HC * EMBD;
    uint16_t *stream = malloc(stream_n * 2);
    require(stream != NULL, "stream allocation");
    for (uint64_t i = 0; i < stream_n; i++) {
        const float v = rnd();
        uint32_t b; memcpy(&b, &v, 4);
        stream[i] = (uint16_t)(b >> 16);
    }
    p->stream = upload(stream, stream_n * 2);
    free(stream);
    p->stream_out = ds4_gpu_tensor_alloc(stream_n * 2);
    ds4_gpu_tensor_set_stream_bf16(p->stream, 1);
    ds4_gpu_tensor_set_stream_bf16(p->stream_out, 1);
    p->block = random_f32((uint64_t)ROWS * EMBD, 1.0f);
    p->mix = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    p->split = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    p->collapsed = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMBD * 4);
    p->normed = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMBD * 4);
    p->normed_h = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMBD * 2);
    require(p->stream_out && p->mix && p->split && p->collapsed && p->normed && p->normed_h, "hc allocation");
}

static void free_parts(parts *p) {
    ds4_gpu_tensor *all[] = { p->q, p->qk_low, p->lora, p->heads, p->kv, p->rope, p->sel, p->stream, p->mix,
                              p->split, p->collapsed, p->normed, p->normed_h, p->block, p->stream_out };
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    memset(p, 0, sizeof(*p));
}

typedef struct {
    ds4_gpu_tensor *x, *q_rank, *heads, *kda_mid, *rank, *ff_mid, *out;
} dense_io;

static bool run_proj(const proj *p, const ds4_gpu_tensor *x, ds4_gpu_tensor *out) {
    return ds4_gpu_matmul_quant_tensor(out, g_m.map, g_m.bytes, p->off, Q8_0, p->in, p->out, x, ROWS) != 0;
}

static bool run_group(const proj *p, size_t n, const ds4_gpu_tensor *x, ds4_gpu_tensor *out) {
    ds4_gpu_core_mm_same_input(1);
    bool ok = true;
    for (size_t i = 0; ok && i < n; i++) ok = run_proj(&p[i], x, out);
    ds4_gpu_core_mm_same_input(0);
    return ok;
}

static bool dense_dsa(void *ctx) {
    dense_io *d = ctx;
    return run_group(&g_dsa[0], 2, d->x, d->out) && run_group(&g_dsa[2], 2, d->q_rank, d->out) &&
           run_proj(&g_dsa[4], d->heads, d->out);
}

static bool dense_kda(void *ctx) {
    dense_io *d = ctx;
    return run_group(&g_kda[0], 6, d->x, d->out) && run_proj(&g_kda[6], d->rank, d->out) &&
           run_proj(&g_kda[7], d->rank, d->out) && run_proj(&g_kda[8], d->kda_mid, d->out);
}

static bool dense_shared(void *ctx) {
    dense_io *d = ctx;
    return run_group(&g_shared[0], 2, d->x, d->out) && run_proj(&g_shared[2], d->ff_mid, d->out);
}

typedef struct { ds4_gpu_tensor *x, *sel, *w, *out, *mid; } moe_io;

static bool routed_experts(void *ctx) {
    moe_io *m = ctx;
    const uint64_t gate_exp = g_gate_row * FF, down_exp = g_down_row * EMBD;
    return ds4_gpu_core_moe_pair_batch_tensor(
        m->out, m->mid, g_m.map, g_m.bytes, g_m.gate_off, g_m.up_off, g_m.down_off, Q4_K, Q4_K, Q4_K,
        gate_exp, g_gate_row, gate_exp, g_gate_row, down_exp, g_down_row,
        EMBD, FF, EMBD, m->sel, m->w, N_EXPERT, TOPK, SWIGLU_LIMIT, 5, m->x, ROWS, TOPK * FF,
        true, DS4_GPU_MOE_SUM_F32) != 0;
}

typedef struct { ds4_gpu_tensor *out, *conv, *state, *q, *k, *v, *gate, *beta, *ogate; } kda_io;

static bool kda_chunk(void *ctx) {
    kda_io *k = ctx;
    return ds4_gpu_glm53_kda_prefill(k->out, NULL, k->conv, k->state, k->q, k->k, k->v, k->gate, k->beta, k->ogate,
                                     g_m.map, g_m.bytes, g_m.qconv_off, g_m.kconv_off, g_m.vconv_off,
                                     g_m.alog_off, g_m.dt_off, g_m.onorm_off, KDA_HEADS, ROWS, -5.0f,
                                     1.0e-5f) != 0;
}

typedef struct {
    uint32_t pos0;
    ds4_gpu_tensor *q, *w, *keys, *scores, *pool_sel, *raw;
} indexer_io;

static bool indexer_chunk(void *ctx) {
    indexer_io *ix = ctx;
    const uint32_t first = ix->pos0 < DENSE_LIMIT ? DENSE_LIMIT - ix->pos0 : 0u;
    const uint32_t rows = ROWS - first, pos = ix->pos0 + first, pools = (ix->pos0 + ROWS) / POOL;
    ds4_gpu_tensor *qv = ds4_gpu_tensor_view(ix->q, (uint64_t)first * IDX_HEADS * IDX_DIM * 4,
                                             (uint64_t)rows * IDX_HEADS * IDX_DIM * 4);
    ds4_gpu_tensor *wv = ds4_gpu_tensor_view(ix->w, (uint64_t)first * IDX_HEADS * 4, (uint64_t)rows * IDX_HEADS * 4);
    const bool ok = qv && wv &&
        ds4_gpu_core_indexer_scores_batch_tensor(ix->scores, qv, wv, ix->keys, pools, rows, pos, POOL, IDX_HEADS,
                                                 IDX_DIM, 1.0f / sqrtf((float)(IDX_DIM * IDX_HEADS)),
                                                 DS4_GPU_INDEX_KEYS_F16) != 0 &&
        ds4_gpu_indexer_topk_tensor(ix->pool_sel, ix->scores, pools, rows, TOP_POOLS) != 0 &&
        ds4_gpu_core_expand_pool_selection_tensor(ix->raw, ix->pool_sel, rows, pos, TOP_POOLS,
                                                  TOP_POOLS * POOL, POOL, SELECTED) != 0;
    ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(wv);
    return ok;
}

static void dry_run(void) {
    for (size_t i = 0; i < sizeof(g_positions) / sizeof(*g_positions); i++) {
        printf("ours attention: %u rows at %u, q %ux%ux%u f32, latent cache %ux%u f16, %u selected, "
               "slices of %u, causal below %u\n", ROWS, g_positions[i], ROWS, HEADS, NOPE,
               g_positions[i] + ROWS, LORA, SELECTED, SLICE, DENSE_LIMIT);
        printf("ours indexer: %u rows at %u over %u pooled keys f16, top %u pools, expanded to %u\n", ROWS,
               g_positions[i], (g_positions[i] + ROWS) / POOL, TOP_POOLS, SELECTED);
    }
    printf("ours hc site: %u rows, stream %ux%ux%u bf16, mix %u, sinkhorn %u\n", ROWS, ROWS, HC, EMBD, MIX, SINKHORN);
    printf("ours dense DSA layer, Q8_0, f32 in: q_a+kv_a 4096->1536,512; q_b+indexer q_b 1536->16384,4096; "
           "attn_output 16384->4096\n");
    printf("ours dense KDA layer, Q8_0: q,k,v 4096->8192, f_a,g_a 4096->128, beta 4096->64, f_b,g_b 128->8192, "
           "kda_output 8192->4096\n");
    printf("ours shared expert, Q8_0: gate,up 4096->2048, down 2048->4096\n");
    printf("ours routed experts, Q4_K: %u experts, top %u, 4096->2048x2 and 2048->4096, router-like skew "
           "(weight 1/sqrt(rank+1)), seed 0x%llx\n", N_EXPERT, TOPK, (unsigned long long)ROUTE_SEED);
    {
        int32_t *sel = malloc((uint64_t)ROWS * TOPK * 4);
        float *w = malloc((uint64_t)ROWS * TOPK * 4);
        require(sel && w, "routing allocation");
        route(sel, w);
        printf("ours routed experts: first routed rows [");
        for (uint32_t t = 0; t < 2; t++) {
            printf("%s[", t ? ", " : "");
            for (uint32_t k = 0; k < TOPK; k++) printf("%s%d", k ? ", " : "", sel[t * TOPK + k]);
            printf("]");
        }
        printf("]\n");
        free(sel); free(w);
    }
    printf("ours KDA chunk: %u rows, %u heads x 128, conv 4, prefill (conv, recurrence, gated norm)\n", ROWS,
           KDA_HEADS);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--dry-run") == 0) {
        dry_run();
        return 0;
    }
    require(ds4_gpu_init() != 0, "GPU init");
    build_model();
    for (size_t i = 0; i < sizeof(g_positions) / sizeof(*g_positions); i++) {
        parts p = {0};
        setup_attention(&p, g_positions[i]);
        printf("ours attention pos0=%u rows=%u: %.2f ms (qk_low + attention + value projection, median of %d)\n",
               g_positions[i], ROWS, median_ms(attention_chunk, &p), REPS);
        free_parts(&p);
    }
    {
        parts p = {0};
        setup_hc(&p);
        printf("ours hc site rows=%u: %.2f ms (project + sinkhorn collapse + norm + expand, median of %d)\n",
               ROWS, median_ms(hc_site, &p), REPS);
        free_parts(&p);
    }
    {
        dense_io d = {
            .x = random_f32((uint64_t)ROWS * EMBD, 1.0f), .q_rank = random_f32((uint64_t)ROWS * LORA_Q, 1.0f),
            .heads = random_f32((uint64_t)ROWS * HEADS * VALUE, 1.0f), .kda_mid = random_f32((uint64_t)ROWS * KDA, 1.0f),
            .rank = random_f32((uint64_t)ROWS * KDA_RANK, 1.0f), .ff_mid = random_f32((uint64_t)ROWS * FF, 1.0f),
            .out = ds4_gpu_tensor_alloc((uint64_t)ROWS * HEADS * NOPE * 4),
        };
        require(d.out != NULL, "dense allocation");
        printf("ours dense DSA layer rows=%u: %.2f ms (q_a, kv_a, q_b, indexer q_b, attn_output; Q8_0)\n", ROWS,
               median_ms(dense_dsa, &d));
        printf("ours dense KDA layer rows=%u: %.2f ms (q, k, v, f_a, g_a, beta, f_b, g_b, kda_output; Q8_0)\n", ROWS,
               median_ms(dense_kda, &d));
        printf("ours shared expert rows=%u: %.2f ms (gate, up, down; Q8_0)\n", ROWS, median_ms(dense_shared, &d));
        ds4_gpu_tensor *all[] = { d.x, d.q_rank, d.heads, d.kda_mid, d.rank, d.ff_mid, d.out };
        for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    {
        int32_t *sel = malloc((uint64_t)ROWS * TOPK * 4);
        float *w = malloc((uint64_t)ROWS * TOPK * 4);
        require(sel && w, "routing allocation");
        route(sel, w);
        moe_io m = {
            .x = random_f32((uint64_t)ROWS * EMBD, 1.0f), .sel = upload(sel, (uint64_t)ROWS * TOPK * 4),
            .w = upload(w, (uint64_t)ROWS * TOPK * 4), .out = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMBD * 4),
            .mid = ds4_gpu_tensor_alloc((uint64_t)ROWS * TOPK * FF * 4),
        };
        require(m.out && m.mid, "routed allocation");
        printf("ours routed experts rows=%u: %.2f ms (Q4_K mid + down + reduce, %u of %u experts)\n", ROWS,
               median_ms(routed_experts, &m), TOPK, N_EXPERT);
        free(sel); free(w);
        ds4_gpu_tensor *all[] = { m.x, m.sel, m.w, m.out, m.mid };
        for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    {
        kda_io k = {
            .out = ds4_gpu_tensor_alloc((uint64_t)ROWS * KDA * 4),
            .conv = ds4_gpu_tensor_alloc((uint64_t)9 * KDA * 4),
            .state = ds4_gpu_tensor_alloc((uint64_t)KDA * 128 * 4),
            .q = random_f32((uint64_t)ROWS * KDA, 1.0f), .k = random_f32((uint64_t)ROWS * KDA, 1.0f),
            .v = random_f32((uint64_t)ROWS * KDA, 1.0f), .gate = random_f32((uint64_t)ROWS * KDA, 1.0f),
            .beta = random_f32((uint64_t)ROWS * KDA_HEADS, 1.0f), .ogate = random_f32((uint64_t)ROWS * KDA, 1.0f),
        };
        require(k.out && k.conv && k.state && ds4_gpu_tensor_fill_f32(k.conv, 0.0f, (uint64_t)9 * KDA) &&
                ds4_gpu_tensor_fill_f32(k.state, 0.0f, (uint64_t)KDA * 128), "KDA allocation");
        printf("ours KDA chunk rows=%u: %.2f ms (conv, recurrence, gated norm; projections not included)\n", ROWS,
               median_ms(kda_chunk, &k));
        ds4_gpu_tensor *all[] = { k.out, k.conv, k.state, k.q, k.k, k.v, k.gate, k.beta, k.ogate };
        for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    for (size_t i = 0; i < sizeof(g_positions) / sizeof(*g_positions); i++) {
        const uint32_t pos0 = g_positions[i], pools = (pos0 + ROWS) / POOL;
        indexer_io ix = {
            .pos0 = pos0, .q = random_f32((uint64_t)ROWS * IDX_HEADS * IDX_DIM, 1.0f),
            .w = random_f32((uint64_t)ROWS * IDX_HEADS, 1.0f), .keys = random_f16((uint64_t)pools * IDX_DIM, 1.0f),
            .scores = ds4_gpu_tensor_alloc((uint64_t)ROWS * pools * 4),
            .pool_sel = ds4_gpu_tensor_alloc((uint64_t)ROWS * TOP_POOLS * 4),
            .raw = ds4_gpu_tensor_alloc((uint64_t)ROWS * SELECTED * 4),
        };
        require(ix.scores && ix.pool_sel && ix.raw, "indexer allocation");
        printf("ours indexer pos0=%u rows=%u: %.2f ms (scores + top-k + expansion over %u pooled keys)\n", pos0, ROWS,
               median_ms(indexer_chunk, &ix), pools);
        ds4_gpu_tensor *all[] = { ix.q, ix.w, ix.keys, ix.scores, ix.pool_sel, ix.raw };
        for (size_t k = 0; k < sizeof(all) / sizeof(*all); k++) ds4_gpu_tensor_free(all[k]);
    }
    return 0;
}
