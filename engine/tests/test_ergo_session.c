#include "../ds4.h"
#include "../ds4_distributed.h"
#include "../ds4_tp.h"
#include "ergo_fixture.h"
#include <arpa/inet.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern void ds4_ergo_batch_stats(uint64_t *grouped_layers, uint64_t *fast_layers,
                                 uint64_t *fence_layers, uint64_t *tp_steps);
extern bool ds4_ergo_batch_gpu_argmax_set(ds4_session *s, bool allow);

static const char *g_self_exe;

static uint16_t pick_tcp_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) abort();
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0) abort();
    socklen_t sl = sizeof(sin);
    if (getsockname(fd, (struct sockaddr *)&sin, &sl) != 0) abort();
    const uint16_t port = ntohs(sin.sin_port);
    close(fd);
    return port;
}

static float ref_bf(float x) {
    uint16_t bits;
    ds4q_f32_to_bf16_row(&x, &bits, 1);
    return ds4q_bf16_to_f32(bits);
}

typedef struct {
    char name[96];
    uint32_t ndim;
    uint64_t dim[3];
    uint32_t qtype;
    uint64_t abs_off;
} ref_tensor;

typedef struct {
    uint8_t *file;
    size_t file_size;
    ref_tensor *t;
    size_t nt;
} ref_gguf;

static uint32_t rd_u32(const uint8_t *p, size_t *off) {
    uint32_t v;
    memcpy(&v, p + *off, 4);
    *off += 4;
    return v;
}

static uint64_t rd_u64(const uint8_t *p, size_t *off) {
    uint64_t v;
    memcpy(&v, p + *off, 8);
    *off += 8;
    return v;
}

static void skip_gguf_val(const uint8_t *p, size_t *off, uint32_t vt) {
    switch (vt) {
    case 0: case 1: case 7: *off += 1; break;
    case 2: case 3: *off += 2; break;
    case 4: case 5: case 6: *off += 4; break;
    case 10: case 11: case 12: *off += 8; break;
    case 8: { const uint64_t n = rd_u64(p, off); *off += (size_t)n; break; }
    case 9: {
        const uint32_t et = rd_u32(p, off);
        const uint64_t len = rd_u64(p, off);
        for (uint64_t i = 0; i < len; i++) skip_gguf_val(p, off, et);
        break;
    }
    default: abort();
    }
}

static void ref_gguf_load(ref_gguf *g, const char *path) {
    memset(g, 0, sizeof(*g));
    FILE *fp = fopen(path, "rb");
    if (!fp) abort();
    fseek(fp, 0, SEEK_END);
    g->file_size = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    g->file = malloc(g->file_size);
    if (!g->file || fread(g->file, 1, g->file_size, fp) != g->file_size) abort();
    fclose(fp);
    size_t off = 8;
    const uint64_t nt = rd_u64(g->file, &off);
    const uint64_t nkv = rd_u64(g->file, &off);
    for (uint64_t i = 0; i < nkv; i++) {
        const uint64_t kl = rd_u64(g->file, &off);
        off += (size_t)kl;
        const uint32_t vt = rd_u32(g->file, &off);
        skip_gguf_val(g->file, &off, vt);
    }
    g->nt = (size_t)nt;
    g->t = calloc(g->nt, sizeof(*g->t));
    for (size_t i = 0; i < g->nt; i++) {
        const uint64_t nl = rd_u64(g->file, &off);
        const size_t cp = nl < sizeof(g->t[i].name) - 1 ? (size_t)nl : sizeof(g->t[i].name) - 1;
        memcpy(g->t[i].name, g->file + off, cp);
        g->t[i].name[cp] = '\0';
        off += (size_t)nl;
        g->t[i].ndim = rd_u32(g->file, &off);
        for (uint32_t d = 0; d < g->t[i].ndim; d++) g->t[i].dim[d] = rd_u64(g->file, &off);
        g->t[i].qtype = rd_u32(g->file, &off);
        g->t[i].abs_off = rd_u64(g->file, &off);
    }
    const uint64_t base = ergo_align_up((uint64_t)off, ERGO_FIX_ALIGN);
    for (size_t i = 0; i < g->nt; i++) g->t[i].abs_off += base;
}

static void ref_gguf_free(ref_gguf *g) {
    free(g->t);
    free(g->file);
    memset(g, 0, sizeof(*g));
}

static const ref_tensor *ref_find(const ref_gguf *g, const char *name) {
    for (size_t i = 0; i < g->nt; i++)
        if (strcmp(g->t[i].name, name) == 0) return &g->t[i];
    fprintf(stderr, "missing ref tensor %s\n", name);
    abort();
}

static const ref_tensor *ref_findf(const ref_gguf *g, const char *fmt, uint32_t il) {
    char nm[96];
    snprintf(nm, sizeof(nm), fmt, il);
    return ref_find(g, nm);
}

static void ref_matvec(const ref_gguf *g, const ref_tensor *wt, uint32_t expert,
                       const float *x, float *y) {
    const uint32_t in_d = (uint32_t)wt->dim[0];
    const uint32_t out_d = (uint32_t)wt->dim[1];
    const size_t row_b = ds4q_row_size((ds4q_type)wt->qtype, in_d);
    const uint8_t *base = g->file + wt->abs_off + (size_t)expert * out_d * row_b;
    float row[ERGO_FIX_FF_DENSE];
    for (uint32_t r = 0; r < out_d; r++) {
        if (wt->qtype == DS4Q_TYPE_BF16) {
            const uint16_t *p = (const uint16_t *)(base + (size_t)r * row_b);
            for (uint32_t k = 0; k < in_d; k++) row[k] = ds4q_bf16_to_f32(p[k]);
        } else if (!ds4q_dequantize_row((ds4q_type)wt->qtype, base + (size_t)r * row_b, row, in_d)) {
            abort();
        }
        double acc = 0.0;
        for (uint32_t k = 0; k < in_d; k++) acc += (double)row[k] * (double)x[k];
        y[r] = (float)acc;
    }
}

static void ref_rmsnorm(const float *x, const float *w, uint32_t d, float eps, bool bf_in, float *y) {
    double ss = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        const float a = bf_in ? ref_bf(x[i]) : x[i];
        ss += (double)a * a;
    }
    const float inv = 1.0f / sqrtf((float)(ss / d) + eps);
    for (uint32_t i = 0; i < d; i++) {
        const float a = bf_in ? ref_bf(x[i]) : x[i];
        y[i] = ref_bf(a * inv * w[i]);
    }
}

static void ref_mix(float *state, const float *branch, const float *norm_w, const float *res_g,
                    uint32_t d, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        const float a = ref_bf(branch[i]);
        ss += (double)a * a;
    }
    const float inv = 1.0f / sqrtf((float)(ss / d) + eps);
    for (uint32_t i = 0; i < d; i++) {
        const float norm = ref_bf(branch[i]) * inv * norm_w[i];
        const float g = res_g[i];
        const float br = 1.0f / (1.0f + expf(-g));
        state[i] = norm * br + state[i] * sqrtf((1.0f + br) / (1.0f + expf(g)));
    }
}

static void ref_forward(const ref_gguf *g, const int *ids, int n_tok, int vocab, float *logits_seq) {
    const uint32_t E = ERGO_FIX_EMBD, H = ERGO_FIX_HEAD, HK = ERGO_FIX_HEAD_KV, D = ERGO_FIX_HEAD_DIM;
    const uint32_t N = ERGO_FIX_EXPERT, K = ERGO_FIX_USED;
    const float eps = 1e-6f, theta = 10000.0f, escale = 2.8284271247461903f;
    float *kcache = calloc((size_t)ERGO_FIX_LAYERS * HK * (size_t)n_tok * D, sizeof(float));
    float *vcache = calloc((size_t)ERGO_FIX_LAYERS * HK * (size_t)n_tok * D, sizeof(float));
    const float *tok_emb = (const float *)(g->file + ref_find(g, "token_embd.weight")->abs_off);
    const float *out_norm = (const float *)(g->file + ref_find(g, "output_norm.weight")->abs_off);
    const ref_tensor *out_w = ref_find(g, "output.weight");

    for (int t = 0; t < n_tok; t++) {
        float state[ERGO_FIX_EMBD], norm[ERGO_FIX_EMBD], branch[ERGO_FIX_EMBD];
        float qkv[(ERGO_FIX_HEAD + 2 * ERGO_FIX_HEAD_KV) * ERGO_FIX_HEAD_DIM];
        float q[ERGO_FIX_HEAD * ERGO_FIX_HEAD_DIM], attn[ERGO_FIX_HEAD * ERGO_FIX_HEAD_DIM];
        float mid[ERGO_FIX_FF_DENSE], shared[ERGO_FIX_EMBD], scores[ERGO_FIX_EXPERT];
        memcpy(state, tok_emb + (size_t)ids[t] * E, E * sizeof(float));

        for (uint32_t il = 0; il < ERGO_FIX_LAYERS; il++) {
            const float *an = (const float *)(g->file + ref_findf(g, "blk.%u.attn_norm.weight", il)->abs_off);
            const float *pan = (const float *)(g->file + ref_findf(g, "blk.%u.post_attn_norm.weight", il)->abs_off);
            const float *ar = (const float *)(g->file + ref_findf(g, "blk.%u.attn_residual.weight", il)->abs_off);
            const float *qn = (const float *)(g->file + ref_findf(g, "blk.%u.attn_q_norm.weight", il)->abs_off);
            const float *kn = (const float *)(g->file + ref_findf(g, "blk.%u.attn_k_norm.weight", il)->abs_off);
            ref_rmsnorm(state, an, E, eps, false, norm);
            ref_matvec(g, ref_findf(g, "blk.%u.attn_qkv.weight", il), 0, norm, qkv);

            const bool local = ((il + 1u) % ERGO_FIX_GLOBAL_PERIOD) != 0u;
            for (uint32_t h = 0; h < H; h++) {
                float tmp[ERGO_FIX_HEAD_DIM];
                ref_rmsnorm(qkv + h * D, qn, D, eps, true, tmp);
                if (local) {
                    for (uint32_t j = 0; j < D; j += 2) {
                        const double ph = (double)t / pow((double)theta, (double)j / D);
                        const float c = (float)cos(ph), s = (float)sin(ph);
                        q[h * D + j] = ref_bf(tmp[j] * c - tmp[j + 1] * s);
                        q[h * D + j + 1] = ref_bf(tmp[j] * s + tmp[j + 1] * c);
                    }
                } else {
                    memcpy(q + h * D, tmp, D * sizeof(float));
                }
            }
            for (uint32_t kh = 0; kh < HK; kh++) {
                float tmp[ERGO_FIX_HEAD_DIM];
                ref_rmsnorm(qkv + (H + kh) * D, kn, D, eps, true, tmp);
                float *kd = kcache + ((size_t)il * HK + kh) * n_tok * D + (size_t)t * D;
                float *vd = vcache + ((size_t)il * HK + kh) * n_tok * D + (size_t)t * D;
                if (local) {
                    for (uint32_t j = 0; j < D; j += 2) {
                        const double ph = (double)t / pow((double)theta, (double)j / D);
                        const float c = (float)cos(ph), s = (float)sin(ph);
                        kd[j] = ref_bf(tmp[j] * c - tmp[j + 1] * s);
                        kd[j + 1] = ref_bf(tmp[j] * s + tmp[j + 1] * c);
                    }
                } else {
                    for (uint32_t j = 0; j < D; j++) kd[j] = ref_bf(tmp[j]);
                }
                for (uint32_t j = 0; j < D; j++) vd[j] = ref_bf(qkv[(H + HK + kh) * D + j]);
            }
            const int start = (local && t >= ERGO_FIX_SWA) ? t - (ERGO_FIX_SWA - 1) : 0;
            const float ascale = 1.0f / sqrtf((float)D);
            for (uint32_t h = 0; h < H; h++) {
                const uint32_t kh = h / (H / HK);
                const float *kbase = kcache + ((size_t)il * HK + kh) * n_tok * D;
                const float *vbase = vcache + ((size_t)il * HK + kh) * n_tok * D;
                float sc[256], mx = -INFINITY;
                for (int p = start; p <= t; p++) {
                    double dot = 0.0;
                    for (uint32_t j = 0; j < D; j++) dot += (double)q[h * D + j] * (double)kbase[(size_t)p * D + j];
                    sc[p] = (float)dot * ascale;
                    if (sc[p] > mx) mx = sc[p];
                }
                double den = 0.0;
                for (int p = start; p <= t; p++) { sc[p] = expf(sc[p] - mx); den += sc[p]; }
                for (uint32_t j = 0; j < D; j++) {
                    double acc = 0.0;
                    for (int p = start; p <= t; p++) acc += (sc[p] / den) * (double)vbase[(size_t)p * D + j];
                    attn[h * D + j] = ref_bf((float)acc);
                }
            }
            ref_matvec(g, ref_findf(g, "blk.%u.attn_output.weight", il), 0, attn, branch);
            ref_mix(state, branch, pan, ar, E, eps);

            const float *fn = (const float *)(g->file + ref_findf(g, "blk.%u.ffn_norm.weight", il)->abs_off);
            const float *pfn = (const float *)(g->file + ref_findf(g, "blk.%u.post_ffn_norm.weight", il)->abs_off);
            const float *fr = (const float *)(g->file + ref_findf(g, "blk.%u.ffn_residual.weight", il)->abs_off);
            ref_rmsnorm(state, fn, E, eps, false, norm);

            if (il < ERGO_FIX_LEAD_DENSE) {
                ref_matvec(g, ref_findf(g, "blk.%u.ffn_up.weight", il), 0, norm, mid);
                for (uint32_t i = 0; i < ERGO_FIX_FF_DENSE; i++) {
                    const float a = fmaxf(ref_bf(mid[i]), 0.0f);
                    mid[i] = ref_bf(a * a);
                }
                ref_matvec(g, ref_findf(g, "blk.%u.ffn_down.weight", il), 0, mid, branch);
            } else {
                const float *shn = (const float *)(g->file + ref_findf(g, "blk.%u.ffn_shexp_norm.weight", il)->abs_off);
                const float *exn = (const float *)(g->file + ref_findf(g, "blk.%u.ffn_exp_norm.weight", il)->abs_off);
                const float *rb = (const float *)(g->file + ref_findf(g, "blk.%u.exp_probs_b.weight", il)->abs_off);
                ref_matvec(g, ref_findf(g, "blk.%u.ffn_up_shexp.weight", il), 0, norm, mid);
                for (uint32_t i = 0; i < ERGO_FIX_FF_SHARED; i++) {
                    const float a = fmaxf(ref_bf(mid[i]), 0.0f);
                    mid[i] = ref_bf(a * a);
                }
                ref_matvec(g, ref_findf(g, "blk.%u.ffn_down_shexp.weight", il), 0, mid, branch);
                ref_rmsnorm(branch, shn, E, eps, true, shared);

                ref_matvec(g, ref_findf(g, "blk.%u.ffn_gate_inp.weight", il), 0, norm, scores);
                int sel[ERGO_FIX_USED];
                for (uint32_t j = 0; j < K; j++) sel[j] = -1;
                for (uint32_t i = 0; i < N; i++) {
                    scores[i] = 1.0f / (1.0f + expf(-scores[i]));
                    const float v = scores[i] + rb[i];
                    uint32_t j = 0;
                    while (j < K && sel[j] >= 0 && v <= scores[sel[j]] + rb[sel[j]]) j++;
                    if (j < K) {
                        memmove(sel + j + 1, sel + j, (K - 1 - j) * sizeof(int));
                        sel[j] = (int)i;
                    }
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j < K; j++) sum += scores[sel[j]];
                float routed[ERGO_FIX_EMBD];
                memset(routed, 0, sizeof(routed));
                const ref_tensor *up_e = ref_findf(g, "blk.%u.ffn_up_exps.weight", il);
                const ref_tensor *dn_e = ref_findf(g, "blk.%u.ffn_down_exps.weight", il);
                for (uint32_t j = 0; j < K; j++) {
                    const uint32_t ex = (uint32_t)sel[j];
                    const float wgt = ref_bf(scores[ex] / (sum + 1e-20f) * escale);
                    float emid[ERGO_FIX_FF_EXP], ey[ERGO_FIX_EMBD], en[ERGO_FIX_EMBD];
                    ref_matvec(g, up_e, ex, norm, emid);
                    for (uint32_t i = 0; i < ERGO_FIX_FF_EXP; i++) {
                        const float a = fmaxf(ref_bf(emid[i]), 0.0f);
                        emid[i] = ref_bf(a * a);
                    }
                    ref_matvec(g, dn_e, ex, emid, ey);
                    ref_rmsnorm(ey, exn + (size_t)ex * E, E, eps, true, en);
                    for (uint32_t i = 0; i < E; i++) routed[i] += en[i] * wgt;
                }
                for (uint32_t i = 0; i < E; i++) branch[i] = ref_bf(ref_bf(routed[i]) + shared[i]);
            }
            ref_mix(state, branch, pfn, fr, E, eps);
        }
        ref_rmsnorm(state, out_norm, E, eps, false, norm);
        ref_matvec(g, out_w, 0, norm, logits_seq + (size_t)t * vocab);
    }
    free(kcache);
    free(vcache);
}

static int compare_logits_tol(const float *out, const float *ref, int n, double cos_lim, double max_err_lim, const char *label) {
    double dot = 0.0, a = 0.0, b = 0.0, worst = 0.0;
    int actual = 0, expected = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)out[i] * ref[i];
        a += (double)out[i] * out[i];
        b += (double)ref[i] * ref[i];
        worst = fmax(worst, fabs((double)out[i] - ref[i]));
        if (out[i] > out[actual]) actual = i;
        if (ref[i] > ref[expected]) expected = i;
    }
    const double cosv = dot / sqrt(a * b);
    if (!(cosv > cos_lim) || worst > max_err_lim || actual != expected) {
        fprintf(stderr, "FAIL [%s]: argmax %d (ref %d), cos %.8f, max_err %.6f\n",
                label, actual, expected, cosv, worst);
        return 0;
    }
    return 1;
}

static int compare_logits(const float *out, const float *ref, int n, const char *label) {
    return compare_logits_tol(out, ref, n, 0.9999, 0.04, label);
}

static void collect_tok(void *arg, int tok) { ds4_tokens_push(arg, tok); }

typedef struct {
    ds4_session *s;
    const float *ref;
    float *out;
    int vocab, target, shown, chunks;
    bool stop, bad;
} prog_ctx;

static void on_prog(void *arg, const char *ev, int cur, int tot) {
    prog_ctx *p = arg;
    if (tot != p->target || cur < p->shown || cur > tot) p->bad = true;
    p->shown = cur;
    if (!strcmp(ev, "prefill_chunk")) {
        p->chunks++;
        if (cur < 1 || ds4_session_pos(p->s) != cur ||
            ds4_session_copy_logits(p->s, p->out, p->vocab) != p->vocab ||
            !compare_logits(p->out, p->ref + (size_t)(cur - 1) * p->vocab, p->vocab, "progress"))
            p->bad = true;
    } else if (strcmp(ev, "prefill_display")) {
        p->bad = true;
    }
}

static bool on_cancel(void *arg) {
    prog_ctx *p = arg;
    return p->stop && p->shown > 1;
}

static int check_single_resident_and_batch(const char *path, const ds4_tokens *toks,
                                           const float *ref, int vocab, int expect_bits) {
    ds4_engine *e = NULL;
    ds4_session *s = NULL, *a = NULL, *b = NULL;
    ds4_session_snapshot snap = {0};
    float *out = calloc((size_t)vocab, sizeof(float));
    float *saved = calloc((size_t)vocab, sizeof(float));
    char err[256] = "";
    const char *stage = "open";
    int ok = 0;

    ds4_engine_options opt = {
        .model_path = path,
        .backend = DS4_BACKEND_METAL,
        .prefill_chunk = 3,
    };
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 48)) goto done;
    if (ds4_engine_routed_quant_bits(e) != expect_bits) goto done;

    stage = "decode";
    for (int i = 0; i < toks->len; i++) {
        ds4_tokens one = { .v = toks->v, .len = 1 };
        const int rc = i ? ds4_session_eval(s, toks->v[i], err, sizeof(err))
                         : ds4_session_sync(s, &one, err, sizeof(err));
        if (rc || ds4_session_copy_logits(s, out, vocab) != vocab ||
            !compare_logits(out, ref + (size_t)i * vocab, vocab, "resident-decode"))
            goto done;
    }

    stage = "interrupt";
    prog_ctx p = { .s = s, .ref = ref, .out = out, .vocab = vocab, .target = toks->len, .stop = true };
    ds4_tokens first = { .v = toks->v, .len = 1 };
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, &first, err, sizeof(err))) goto done;
    ds4_session_set_progress(s, on_prog, &p);
    ds4_session_set_display_progress(s, on_prog, &p);
    ds4_session_set_cancel(s, on_cancel, &p);
    if (ds4_session_sync(s, toks, err, sizeof(err)) != DS4_SESSION_SYNC_INTERRUPTED || p.bad || p.chunks || p.shown <= 1)
        goto done;
    p.stop = false;
    p.shown = 0;
    if (ds4_session_sync(s, toks, err, sizeof(err)) || p.bad || p.chunks <= 1 || p.shown != toks->len) goto done;
    ds4_session_set_cancel(s, NULL, NULL);
    ds4_session_set_progress(s, NULL, NULL);
    ds4_session_set_display_progress(s, NULL, NULL);

    stage = "snapshot";
    if (ds4_session_save_snapshot(s, &snap, err, sizeof(err)) ||
        ds4_session_eval(s, toks->v[0], err, sizeof(err)) ||
        ds4_session_copy_logits(s, saved, vocab) != vocab)
        goto done;
    ds4_session_free(s);
    s = NULL;
    if (ds4_session_create(&s, e, 32) || ds4_session_load_snapshot(s, &snap, err, sizeof(err)) ||
        ds4_session_eval(s, toks->v[0], err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        memcmp(out, saved, (size_t)vocab * sizeof(float)) != 0)
        goto done;
    snap.len--;
    if (!ds4_session_load_snapshot(s, &snap, err, sizeof(err))) goto done;

    stage = "rewind";
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, toks, err, sizeof(err)) || ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)(toks->len - 1) * vocab, vocab, "resident-after-corrupt"))
        goto done;
    ds4_session_rewind(s, toks->len - 2);
    if (ds4_session_eval(s, toks->v[toks->len - 2], err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)(toks->len - 2) * vocab, vocab, "resident-rewind-ring"))
        goto done;
    ds4_session_rewind(s, 2);
    ds4_tokens three_rw = { .v = toks->v, .len = 3 };
    if (ds4_session_sync(s, &three_rw, err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)2 * vocab, vocab, "resident-rewind-replay"))
        goto done;

    stage = "greedy";
    ds4_tokens emitted = {0};
    ds4_tokens two = { .v = toks->v, .len = 2 };
    if (ds4_engine_generate_argmax(e, &two, 3, 24, collect_tok, NULL, &emitted, NULL, NULL) ||
        emitted.len != 3 || ds4_session_sync(s, &two, err, sizeof(err))) {
        ds4_tokens_free(&emitted);
        goto done;
    }
    for (int i = 0; i < emitted.len; i++) {
        if (ds4_session_argmax(s) != emitted.v[i] || ds4_session_eval(s, emitted.v[i], err, sizeof(err))) {
            ds4_tokens_free(&emitted);
            goto done;
        }
    }
    ds4_tokens_free(&emitted);

    stage = "batch";
    ds4_tokens three = { .v = toks->v, .len = 3 }, six = { .v = toks->v, .len = 6 };
    if (ds4_session_create(&a, e, 24) || ds4_session_create(&b, e, 24) ||
        ds4_session_sync(a, &two, err, sizeof(err)) || ds4_session_sync(b, &three, err, sizeof(err)))
        goto done;
    ds4_decode_item items[] = { { a, toks->v[2] }, { b, toks->v[3] } };
    if (ds4_sessions_eval_batch(items, 2, err, sizeof(err)) ||
        ds4_session_copy_logits(a, out, vocab) != vocab || !compare_logits(out, ref + (size_t)2 * vocab, vocab, "batch-a") ||
        ds4_session_copy_logits(b, out, vocab) != vocab || !compare_logits(out, ref + (size_t)3 * vocab, vocab, "batch-b"))
        goto done;
    items[0].token = toks->v[3];
    if (ds4_sessions_eval_batch_with_prefill(items, 1, b, &six, err, sizeof(err)) ||
        ds4_session_copy_logits(a, out, vocab) != vocab || !compare_logits(out, ref + (size_t)3 * vocab, vocab, "batch-pf-a") ||
        ds4_session_copy_logits(b, out, vocab) != vocab || !compare_logits(out, ref + (size_t)5 * vocab, vocab, "batch-pf-b"))
        goto done;

    ds4_session_free(b); b = NULL;
    ds4_session_free(a); a = NULL;
    ds4_session_free(s); s = NULL;
    ds4_engine_close(e); e = NULL;

    stage = "nax-prefill";
    opt.prefill_chunk = 20;
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 48) ||
        ds4_session_sync(s, toks, err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)(toks->len - 1) * vocab, vocab, "resident-nax-prefill"))
        goto done;

    ok = 1;
    puts("Ergo single-Mac resident, NAX prefill, fast decode, snapshots, rewind, batch: ok");
done:
    if (!ok) fprintf(stderr, "single resident/batch check failed at %s: %s\n", stage, err);
    ds4_session_snapshot_free(&snap);
    ds4_session_free(b);
    ds4_session_free(a);
    ds4_session_free(s);
    ds4_engine_close(e);
    free(saved);
    free(out);
    return ok;
}

static int check_ssd_streaming_and_retry(const char *path, const ds4_tokens *toks, const float *ref, int vocab) {
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    float *out = calloc((size_t)vocab, sizeof(float));
    float *saved = calloc((size_t)vocab, sizeof(float));
    char err[256] = "";
    char copy_path[] = "/tmp/ds4-ergo-ssd-retry-XXXXXX";
    int cfd = -1;
    uint8_t *copy_data = NULL;
    ds4_session_snapshot snap = {0};
    int ok = 0;

    ds4_engine_options opt = {
        .model_path = path,
        .backend = DS4_BACKEND_METAL,
        .ssd_streaming = true,
        .ssd_streaming_cache_experts = 1,
        .ssd_streaming_preload_experts = 1,
        .prefill_chunk = 3,
    };
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 48) ||
        ds4_session_sync(s, toks, err, sizeof(err)) ||
        ds4_session_copy_logits(s, saved, vocab) != vocab ||
        !compare_logits(saved, ref + (size_t)(toks->len - 1) * vocab, vocab, "ssd-1slot"))
        goto done;
    ds4_session_free(s); s = NULL;
    ds4_engine_close(e); e = NULL;

    opt.ssd_streaming_cache_experts = 18;
    opt.ssd_streaming_preload_experts = 8;
    opt.prefill_chunk = 20;
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 48) ||
        ds4_session_sync(s, toks, err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)(toks->len - 1) * vocab, vocab, "ssd-staged"))
        goto done;
    ds4_session_free(s); s = NULL;
    ds4_engine_close(e); e = NULL;

    FILE *src = fopen(path, "rb");
    cfd = mkstemp(copy_path);
    if (!src || cfd < 0) { if (src) fclose(src); goto done; }
    fseek(src, 0, SEEK_END);
    const long fsize = ftell(src);
    fseek(src, 0, SEEK_SET);
    copy_data = malloc((size_t)fsize);
    const long tail = 131072;
    if (!copy_data || fsize <= tail || fread(copy_data, 1, (size_t)fsize, src) != (size_t)fsize ||
        write(cfd, copy_data, (size_t)fsize) != fsize) {
        fclose(src);
        goto done;
    }
    fclose(src);
    opt.model_path = copy_path;
    opt.ssd_streaming_cache_experts = 1;
    opt.ssd_streaming_cold = true;
    opt.prefill_chunk = 3;
    ds4_tokens first = { .v = toks->v, .len = 1 };
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 24) ||
        ds4_session_sync(s, &first, err, sizeof(err)) ||
        ds4_session_save_snapshot(s, &snap, err, sizeof(err)) ||
        ds4_session_eval(s, toks->v[1], err, sizeof(err)) ||
        ds4_session_copy_logits(s, saved, vocab) != vocab ||
        ds4_session_load_snapshot(s, &snap, err, sizeof(err)) ||
        ftruncate(cfd, fsize - tail) != 0)
        goto done;
    if (!ds4_session_eval(s, toks->v[1], err, sizeof(err)) ||
        !ds4_session_eval(s, toks->v[1], err, sizeof(err)) ||
        pwrite(cfd, copy_data + fsize - tail, (size_t)tail, fsize - tail) != tail ||
        ds4_session_eval(s, toks->v[1], err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        memcmp(out, saved, (size_t)vocab * sizeof(float)) != 0)
        goto done;

    ok = 1;
    puts("Ergo SSD expert streaming (1-slot eviction, staged prefill, read retry): ok");
done:
    if (!ok) fprintf(stderr, "SSD streaming check failed: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_session_free(s);
    ds4_engine_close(e);
    free(copy_data);
    if (cfd >= 0) { close(cfd); unlink(copy_path); }
    free(saved);
    free(out);
    return ok;
}

static int check_coprefill(const char *path, const ds4_tokens *toks, const float *ref, int vocab) {
    ds4_engine *e = NULL;
    ds4_session *lead = NULL, *helper = NULL;
    float *hidden = calloc(2u * ERGO_FIX_EMBD, sizeof(float));
    float *out = calloc((size_t)vocab, sizeof(float));
    uint8_t *lower = NULL;
    char err[256] = "";
    int ok = 0;

    ds4_engine_options opt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 8 };
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&lead, e, 24) || ds4_session_create(&helper, e, 24))
        goto done;
    const uint32_t first = 2u;
    const uint32_t last = ERGO_FIX_LAYERS - 1u;
    ds4_tokens prefix = { .v = toks->v, .len = 2 };
    if (ds4_session_sync(lead, &prefix, err, sizeof(err)) ||
        ds4_session_eval_layer_slice(helper, toks->v, 2u, 0u, 0u, first - 1u, NULL, NULL, false, NULL, err, sizeof(err)))
        goto done;
    if (ds4_session_eval_layer_slice(helper, toks->v + 2, 2u, 2u, 0u, first - 1u, NULL, hidden, false, NULL, err, sizeof(err)))
        goto done;
    const uint64_t lbytes = ds4_session_helper_lower_bytes(helper, first, 2u, 2u);
    if (!lbytes || !(lower = malloc((size_t)lbytes))) goto done;
    if (ds4_session_helper_export_lower(helper, first, 2u, 2u, lower, err, sizeof(err)) ||
        ds4_session_helper_import_lower(lead, first, 2u, 2u, lower, err, sizeof(err)) ||
        ds4_session_eval_layer_slice(lead, toks->v + 2, 2u, 2u, first, last, hidden, NULL, false, NULL, err, sizeof(err)) ||
        ds4_session_helper_pass_end(lead, 2u, 2u, err, sizeof(err)))
        goto done;
    if (ds4_session_eval(lead, toks->v[4], err, sizeof(err)) ||
        ds4_session_copy_logits(lead, out, vocab) != vocab ||
        !compare_logits(out, ref + (size_t)4 * vocab, vocab, "coprefill-next"))
        goto done;

    {
        const uint16_t hp1 = pick_tcp_port(), hp2 = pick_tcp_port();
        pid_t hpids[2] = { -1, -1 };
        ds4_helper_chain *chain = NULL;
        ds4_session *lead3 = NULL;
        bool chain_ok = false;
        const uint32_t starts_h[2] = { 0u, 1u }, firsts_h[2] = { 1u, 2u };
        const uint16_t ports_h[2] = { hp1, hp2 };
        for (int h = 0; h < 2; h++) {
            pid_t pid = fork();
            if (pid < 0) abort();
            if (pid == 0) {
                char lock[64], pbuf[16], sbuf[16], fbuf[16];
                snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-hw-%d-%d.lock", (int)getpid(), h);
                setenv("DS4_LOCK_FILE", lock, 1);
                snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)ports_h[h]);
                snprintf(sbuf, sizeof(sbuf), "%u", starts_h[h]);
                snprintf(fbuf, sizeof(fbuf), "%u", firsts_h[h]);
                char *argv_h[] = { (char *)g_self_exe, "--helper-worker", (char *)path, pbuf, sbuf, fbuf, NULL };
                execv(g_self_exe, argv_h);
                _exit(127);
            }
            hpids[h] = pid;
        }
        ds4_helper_options hopts[2] = {
            { .host = "127.0.0.1", .port = (int)hp1, .layer_start = 0u, .first = 1u,
              .transport = DS4_TP_TRANSPORT_TCP, .ctx_size = 24 },
            { .host = "127.0.0.1", .port = (int)hp2, .layer_start = 1u, .first = 2u,
              .transport = DS4_TP_TRANSPORT_TCP, .ctx_size = 24 },
        };
        for (int tries = 0; tries < 80 && !chain; tries++) {
            if (ds4_helper_chain_connect(&chain, e, hopts, 2u, err, sizeof(err)) != 0) {
                chain = NULL;
                usleep(50000);
            }
        }
        if (chain && ds4_session_create(&lead3, e, 24) == 0) {
            ds4_tokens full_pf = { .v = toks->v, .len = 14 };
            chain_ok =
                ds4_helper_chain_health_check(chain) &&
                ds4_helper_chain_advance(chain, lead3, toks->v, 7u, 2u, err, sizeof(err)) == 0 &&
                ds4_session_sync(lead3, &(ds4_tokens){ .v = toks->v, .len = 7 }, err, sizeof(err)) == 0 &&
                ds4_helper_chain_advance(chain, lead3, toks->v, 14u, 2u, err, sizeof(err)) == 0 &&
                ds4_session_sync(lead3, &full_pf, err, sizeof(err)) == 0 &&
                ds4_session_copy_logits(lead3, out, vocab) == vocab &&
                compare_logits(out, ref + (size_t)13 * vocab, vocab, "coprefill-chain3-sync") &&
                ds4_session_eval(lead3, toks->v[14], err, sizeof(err)) == 0 &&
                ds4_session_copy_logits(lead3, out, vocab) == vocab &&
                compare_logits(out, ref + (size_t)14 * vocab, vocab, "coprefill-chain3-decode");
        }
        ds4_session_free(lead3);
        ds4_helper_chain_free(chain);
        for (int h = 0; h < 2; h++) {
            if (hpids[h] > 0) {
                kill(hpids[h], SIGTERM);
                waitpid(hpids[h], NULL, 0);
                char lock[64];
                snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-hw-%d-%d.lock", (int)hpids[h], h);
                unlink(lock);
            }
        }
        if (!chain_ok) goto done;
    }

    ok = 1;
    puts("Ergo Co-Prefill (helper lower export/import + 3-Mac helper chain pos0=0 & pos0>0): ok");
done:
    if (!ok) fprintf(stderr, "Co-Prefill check failed: %s\n", err);
    free(lower);
    free(out);
    free(hidden);
    ds4_session_free(helper);
    ds4_session_free(lead);
    ds4_engine_close(e);
    return ok;
}

static int check_pipeline(const char *path, const ds4_tokens *toks, const float *ref, int vocab, int world) {
    const uint32_t starts2[2] = { 0, 2 }, ends2[2] = { 1, 3 };
    const uint32_t starts3[3] = { 0, 1, 3 }, ends3[3] = { 0, 2, 3 };
    const uint32_t *starts = world == 2 ? starts2 : starts3;
    const uint32_t *ends = world == 2 ? ends2 : ends3;
    const uint16_t coord_port = pick_tcp_port();
    pid_t pids[2] = { -1, -1 };

    ds4_engine_options copt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 3 };
    copt.distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    copt.distributed.transport = DS4_TP_TRANSPORT_TCP;
    copt.distributed.listen_host = "127.0.0.1";
    copt.distributed.listen_port = coord_port;
    copt.distributed.layers.set = true;
    copt.distributed.layers.start = starts[0];
    copt.distributed.layers.end = ends[0];
    copt.distributed.layers.has_output = false;

    char err[256] = "";
    ds4_engine *ce = NULL;
    ds4_session *owner = NULL;
    ds4_dist_session *ds = NULL;
    float *out = calloc((size_t)vocab, sizeof(float));
    float *saved = calloc((size_t)vocab, sizeof(float));
    FILE *pfp = NULL;
    int ok = 0;

    if (ds4_dist_prepare_engine_options(&copt.distributed, &copt, err, sizeof(err)) ||
        ds4_engine_open(&ce, &copt) ||
        ds4_session_create(&owner, ce, 32) ||
        ds4_dist_session_create(&ds, ce, &copt.distributed, owner, 32, err, sizeof(err)))
        goto done;

    for (int w = 1; w < world; w++) {
        pid_t pid = fork();
        if (pid < 0) abort();
        if (pid == 0) {
            char lock[64], pbuf[16], sbuf[16], ebuf[16], obuf[16];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-pw-%d-%d.lock", (int)getpid(), w);
            setenv("DS4_LOCK_FILE", lock, 1);
            snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)coord_port);
            snprintf(sbuf, sizeof(sbuf), "%u", starts[w]);
            snprintf(ebuf, sizeof(ebuf), "%u", ends[w]);
            snprintf(obuf, sizeof(obuf), "%d", w == world - 1 ? 1 : 0);
            char *argv_w[] = { (char *)g_self_exe, "--pipe-worker", (char *)path, pbuf, sbuf, ebuf, obuf, NULL };
            execv(g_self_exe, argv_w);
            _exit(127);
        }
        pids[w - 1] = pid;
    }

    for (int tries = 0; tries < 300; tries++) {
        if (ds4_dist_session_route_ready(ds, err, sizeof(err)) == 1) break;
        usleep(50000);
    }
    if (ds4_dist_session_route_ready(ds, err, sizeof(err)) != 1) goto done;

    ds4_tokens prefix = { .v = toks->v, .len = 6 };
    int reused = 0;
    if (ds4_dist_session_sync(ds, owner, NULL, &prefix, out, &reused, err, sizeof(err)) ||
        !compare_logits(out, ref + (size_t)5 * vocab, vocab, world == 2 ? "pipe-n2-pf" : "pipe-n3-pf"))
        goto done;
    if (ds4_dist_session_eval(ds, owner, &prefix, toks->v[6], out, err, sizeof(err)) ||
        !compare_logits(out, ref + (size_t)6 * vocab, vocab, world == 2 ? "pipe-n2-dec" : "pipe-n3-dec"))
        goto done;

    pfp = tmpfile();
    if (!pfp || ds4_dist_session_save_payload(ds, owner, pfp, err, sizeof(err))) goto done;
    const uint64_t pbytes = (uint64_t)ftell(pfp);
    ds4_tokens seven = { .v = toks->v, .len = 7 };
    if (ds4_dist_session_eval(ds, owner, &seven, toks->v[7], saved, err, sizeof(err)) ||
        !compare_logits(saved, ref + (size_t)7 * vocab, vocab, world == 2 ? "pipe-n2-dec2" : "pipe-n3-dec2"))
        goto done;
    rewind(pfp);
    if (ds4_dist_session_load_payload(ds, owner, pfp, pbytes, err, sizeof(err)) ||
        ds4_dist_session_eval(ds, owner, &seven, toks->v[7], out, err, sizeof(err)) ||
        memcmp(out, saved, (size_t)vocab * sizeof(float)) != 0)
        goto done;

    ok = 1;
    printf("Ergo Pipeline N=%d (prefill, decode, stage KV payload save/load): ok\n", world);
done:
    if (!ok) fprintf(stderr, "Pipeline N=%d failed: %s\n", world, err);
    if (pfp) fclose(pfp);
    ds4_dist_session_free(ds);
    ds4_session_free(owner);
    ds4_engine_close(ce);
    for (int i = 0; i < world - 1; i++) {
        if (pids[i] > 0) {
            kill(pids[i], SIGTERM);
            waitpid(pids[i], NULL, 0);
            char lock[64];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-pw-%d-%d.lock", (int)pids[i], i + 1);
            unlink(lock);
        }
    }
    free(saved);
    free(out);
    return ok;
}

static int check_tp_ex(const char *path, const ds4_tokens *toks, const float *ref, int vocab,
                       int world, const char *shares, int attn_split, int ffn_split, int vocab_split,
                       uint32_t prefill_chunk, int bf16_gates, int prefill_halves, int half_min,
                       uint64_t *leader_bytes_out) {
    const uint16_t leader_port = pick_tcp_port();
    pid_t pids[2] = { -1, -1 };
    setenv("DS4_TP_EXPERT_SHARES", shares, 1);
    setenv("DS4_ERGO_TP_ATTN_SPLIT", attn_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_FFN_SPLIT", ffn_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_VOCAB_SPLIT", vocab_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_BIG_GATE_BF16", bf16_gates ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_PREFILL_HALVES", prefill_halves ? "1" : "0", 1);
    if (half_min > 0) {
        setenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL", "1", 1);
    } else {
        unsetenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL");
    }
    setenv("DS4_TP_DECODE_LEADER", "0", 1);
    if (prefill_chunk != 3u) {
        char cbuf[16];
        snprintf(cbuf, sizeof(cbuf), "%u", (unsigned)prefill_chunk);
        setenv("DS4_TEST_ERGO_PREFILL_CHUNK", cbuf, 1);
    } else {
        unsetenv("DS4_TEST_ERGO_PREFILL_CHUNK");
    }

    ds4_engine_options lopt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = prefill_chunk };
    lopt.tp.role = DS4_TP_LEADER;
    lopt.tp.transport = DS4_TP_TRANSPORT_TCP;
    lopt.tp.listen_host = "127.0.0.1";
    lopt.tp.listen_port = leader_port;
    lopt.tp.workers = (uint32_t)world;

    ds4_engine *le = NULL;
    ds4_tp *tp = NULL;
    ds4_session *s = NULL;
    float *out = calloc((size_t)vocab, sizeof(float));
    char err[256] = "";
    int ok = 0;

    if (ds4_engine_open(&le, &lopt)) goto done;
    const uint64_t leader_planned = ds4_engine_planned_bytes(le, 32);
    if (leader_bytes_out) *leader_bytes_out = leader_planned;
    if (attn_split && ffn_split && !vocab_split) {
        char mbuf[32];
        snprintf(mbuf, sizeof(mbuf), "%llu", (unsigned long long)leader_planned);
        setenv("DS4_TEST_ERGO_MAX_WORKER_BYTES", mbuf, 1);
    } else {
        unsetenv("DS4_TEST_ERGO_MAX_WORKER_BYTES");
    }

    for (int w = 1; w < world; w++) {
        pid_t pid = fork();
        if (pid < 0) abort();
        if (pid == 0) {
            char lock[64], pbuf[16], rbuf[16], wbuf[16];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-tw-%d-%d.lock", (int)getpid(), w);
            setenv("DS4_LOCK_FILE", lock, 1);
            snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)leader_port);
            snprintf(rbuf, sizeof(rbuf), "%d", w);
            snprintf(wbuf, sizeof(wbuf), "%d", world);
            char *argv_w[] = { (char *)g_self_exe, "--tp-worker", (char *)path, pbuf, rbuf, wbuf, NULL };
            execv(g_self_exe, argv_w);
            _exit(127);
        }
        pids[w - 1] = pid;
    }

    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(le),
        .model_id = (uint32_t)ds4_engine_model_id(le),
        .n_layer = (uint32_t)ds4_engine_tp_layer_count(le),
        .n_embd = (uint32_t)ds4_engine_embd_dim(le),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(le),
        .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(le),
        .ctx_size = 32,
    };
    ds4_engine_tp_gate_schedule(le, &id.gate_slot_start, &id.gate_slot_step, &id.gates_per_token, id.gate_slot_mask);
    if (!ds4_tp_create(&tp, &lopt.tp, &id, err, sizeof(err)) ||
        !ds4_engine_tp_bind(le, tp, err, sizeof(err)) ||
        ds4_session_create(&s, le, 32))
        goto done;

    const double cos_lim = bf16_gates ? 0.9998 : 0.9999;
    const double tol = bf16_gates ? 0.08 : (prefill_chunk >= 18u ? 0.05 : 0.04);
    const int prefix_len = prefill_chunk >= 18u && toks->len >= 20
        ? (prefill_chunk == 19u ? 19 : 18) : 6;
    ds4_tokens prefix = { .v = toks->v, .len = prefix_len };
    if (ds4_session_sync(s, &prefix, err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits_tol(out, ref + (size_t)(prefix_len - 1) * vocab, vocab, cos_lim, tol, "tp-prefill"))
        goto done;
    int decode_start = prefix_len;
    if (vocab_split) {
        const int deferred_end = toks->len > prefix_len + 4 ? prefix_len + 4 : toks->len;
        for (int i = prefix_len; i < deferred_end; i++) {
            const float *rrow = ref + (size_t)i * vocab;
            int ref_best = 0;
            for (int v = 1; v < vocab; v++)
                if (rrow[v] > rrow[ref_best]) ref_best = v;
            if (ds4_session_eval(s, toks->v[i], err, sizeof(err))) goto done;
            const int got_best = ds4_session_argmax(s);
            if (got_best != ref_best) {
                snprintf(err, sizeof(err), "deferred vocab-split argmax mismatch at %d: got %d ref %d",
                         i, got_best, ref_best);
                goto done;
            }
        }
        decode_start = deferred_end;
    }
    for (int i = decode_start; i < toks->len - 1; i++) {
        if (ds4_session_eval(s, toks->v[i], err, sizeof(err)) ||
            ds4_session_copy_logits(s, out, vocab) != vocab ||
            !compare_logits_tol(out, ref + (size_t)i * vocab, vocab, cos_lim, tol, "tp-decode"))
            goto done;
    }
    if (attn_split && !vocab_split) {
        ds4_session_snapshot snap = {0};
        if (ds4_session_save_snapshot(s, &snap, err, sizeof(err))) {
            ds4_session_snapshot_free(&snap);
            goto done;
        }
        ds4_session_free(s);
        s = NULL;
        if (ds4_session_create(&s, le, 32) ||
            ds4_session_load_snapshot(s, &snap, err, sizeof(err))) {
            ds4_session_snapshot_free(&snap);
            goto done;
        }
        ds4_session_snapshot_free(&snap);
    }
    if (ds4_session_eval(s, toks->v[toks->len - 1], err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits_tol(out, ref + (size_t)(toks->len - 1) * vocab, vocab, cos_lim, tol, "tp-decode-last"))
        goto done;

    ok = 1;
    printf("Ergo Asymmetric TP N=%d shares=%s attn=%d ffn=%d vocab=%d chunk=%u bf16=%d halves=%d: ok\n",
           world, shares, attn_split, ffn_split, vocab_split, (unsigned)prefill_chunk, bf16_gates, prefill_halves);
done:
    if (!ok) fprintf(stderr, "TP N=%d shares=%s attn=%d ffn=%d vocab=%d chunk=%u bf16=%d halves=%d failed: %s\n",
                     world, shares, attn_split, ffn_split, vocab_split, (unsigned)prefill_chunk,
                     bf16_gates, prefill_halves, err);
    if (tp) (void)ds4_tp_send_stop(tp);
    ds4_session_free(s);
    ds4_engine_close(le);
    ds4_tp_free(tp);
    for (int i = 0; i < world - 1; i++) {
        if (pids[i] > 0) {
            int st = 0;
            waitpid(pids[i], &st, 0);
            if (ok && (!WIFEXITED(st) || WEXITSTATUS(st) != 0)) {
                fprintf(stderr, "TP worker %d exited abnormally (status=%d)\n", i + 1, st);
                ok = 0;
            }
            char lock[64];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-tw-%d-%d.lock", (int)pids[i], i + 1);
            unlink(lock);
        }
    }
    unsetenv("DS4_TP_EXPERT_SHARES");
    unsetenv("DS4_ERGO_TP_ATTN_SPLIT");
    unsetenv("DS4_ERGO_TP_FFN_SPLIT");
    unsetenv("DS4_ERGO_TP_VOCAB_SPLIT");
    unsetenv("DS4_ERGO_TP_BIG_GATE_BF16");
    unsetenv("DS4_ERGO_TP_PREFILL_HALVES");
    unsetenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL");
    unsetenv("DS4_TEST_ERGO_PREFILL_CHUNK");
    unsetenv("DS4_TP_DECODE_LEADER");
    unsetenv("DS4_TEST_ERGO_MAX_WORKER_BYTES");
    free(out);
    return ok;
}

static int check_batch_fast16(const char *path, const ds4_tokens *toks, const float *ref, int vocab) {
    enum { N_MAX = 16 };
    ds4_engine_options opt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 20 };
    ds4_engine *e = NULL;
    ds4_session *ss[N_MAX];
    memset(ss, 0, sizeof(ss));
    float *out = calloc((size_t)vocab, sizeof(float));
    char err[256] = "";
    const char *stage = "open";
    int ok = 0;

    if (!out || ds4_engine_open(&e, &opt)) goto done;
    for (int i = 0; i < N_MAX; i++) {
        if (ds4_session_create(&ss[i], e, 32)) goto done;
    }

    const int widths[2] = { 12, 16 };
    int pos[N_MAX];
    for (int wi = 0; wi < 2; wi++) {
        const int bn = widths[wi];
        stage = "sync";
        for (int i = 0; i < bn; i++) {
            pos[i] = wi == 0 ? (2 + (i % 5)) : (10 + (i % 6));
            ds4_tokens p = { .v = toks->v, .len = pos[i] };
            if (ds4_session_sync(ss[i], &p, err, sizeof(err))) goto done;
        }
        ds4_decode_item items[N_MAX];
        for (int i = 0; i < bn; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };

        stage = "fast16-grouped";
        unsetenv("DS4_ERGO_BATCH_FAST16");
        unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
        uint64_t g0 = 0, f0 = 0, s0 = 0, g1 = 0, f1 = 0, s1 = 0;
        ds4_ergo_batch_stats(&g0, &f0, &s0, NULL);
        if (ds4_sessions_eval_batch(items, bn, err, sizeof(err))) goto done;
        ds4_ergo_batch_stats(&g1, &f1, &s1, NULL);
        if (g1 - g0 != (uint64_t)(ERGO_FIX_LAYERS - ERGO_FIX_LEAD_DENSE) || f1 != f0 || s1 != s0) {
            snprintf(err, sizeof(err), "B=%d grouped stats mismatch: g=%llu f=%llu fence=%llu",
                     bn, (unsigned long long)(g1 - g0), (unsigned long long)(f1 - f0),
                     (unsigned long long)(s1 - s0));
            goto done;
        }
        for (int i = 0; i < bn; i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "fast16-grouped B=%d i=%d pos=%d", bn, i, pos[i]);
            if (ds4_session_copy_logits(ss[i], out, vocab) != vocab ||
                !compare_logits_tol(out, ref + (size_t)pos[i] * vocab, vocab, 0.9998, 0.05, lbl))
                goto done;
            pos[i]++;
        }

        stage = "fast16-resident-fast";
        for (int i = 0; i < bn; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        setenv("DS4_ERGO_MOE_GROUPED_NAX", "0", 1);
        ds4_ergo_batch_stats(&g0, &f0, &s0, NULL);
        if (ds4_sessions_eval_batch(items, bn, err, sizeof(err))) goto done;
        ds4_ergo_batch_stats(&g1, &f1, &s1, NULL);
        unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
        if (g1 != g0 || f1 - f0 != (uint64_t)(ERGO_FIX_LAYERS - ERGO_FIX_LEAD_DENSE) || s1 != s0) {
            snprintf(err, sizeof(err), "B=%d fast16 stats mismatch: g=%llu f=%llu fence=%llu",
                     bn, (unsigned long long)(g1 - g0), (unsigned long long)(f1 - f0),
                     (unsigned long long)(s1 - s0));
            goto done;
        }
        for (int i = 0; i < bn; i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "fast16-resident-fast B=%d i=%d pos=%d", bn, i, pos[i]);
            if (ds4_session_copy_logits(ss[i], out, vocab) != vocab ||
                !compare_logits(out, ref + (size_t)pos[i] * vocab, vocab, lbl))
                goto done;
            pos[i]++;
        }

        stage = "fast16-rollback";
        for (int i = 0; i < bn; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        setenv("DS4_ERGO_BATCH_FAST16", "0", 1);
        ds4_ergo_batch_stats(&g0, &f0, &s0, NULL);
        if (ds4_sessions_eval_batch(items, bn, err, sizeof(err))) goto done;
        ds4_ergo_batch_stats(&g1, &f1, &s1, NULL);
        unsetenv("DS4_ERGO_BATCH_FAST16");
        if (g1 != g0 || f1 != f0 || s1 - s0 != (uint64_t)(ERGO_FIX_LAYERS - ERGO_FIX_LEAD_DENSE)) {
            snprintf(err, sizeof(err), "B=%d rollback stats mismatch: g=%llu f=%llu fence=%llu",
                     bn, (unsigned long long)(g1 - g0), (unsigned long long)(f1 - f0),
                     (unsigned long long)(s1 - s0));
            goto done;
        }
        for (int i = 0; i < bn; i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "fast16-rollback B=%d i=%d pos=%d", bn, i, pos[i]);
            if (ds4_session_copy_logits(ss[i], out, vocab) != vocab ||
                !compare_logits(out, ref + (size_t)pos[i] * vocab, vocab, lbl))
                goto done;
            pos[i]++;
        }
    }

    stage = "dup-refusal";
    {
        ds4_decode_item dup[2] = { { ss[0], toks->v[pos[0]] }, { ss[0], toks->v[pos[0]] } };
        char rerr[128] = "";
        if (ds4_sessions_eval_batch_rows(dup, 2, rerr, sizeof(rerr)) == 0) {
            snprintf(err, sizeof(err), "repeated session batch was not refused");
            goto done;
        }
    }

    ok = 1;
    puts("Ergo B=12/16 fence-free grouped NAX, fast16 fallback, and DS4_ERGO_BATCH_FAST16=0 rollback: ok");
done:
    unsetenv("DS4_ERGO_BATCH_FAST16");
    unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
    if (!ok) fprintf(stderr, "batch fast16 check failed at %s: %s\n", stage, err);
    for (int i = 0; i < N_MAX; i++) ds4_session_free(ss[i]);
    ds4_engine_close(e);
    free(out);
    return ok;
}

static int check_batch_opt_and_rollback_n(const char *path, const ds4_tokens *toks,
                                          const float *ref, int vocab, int B) {
    enum { N_MAX = 16 };
    static const char *const flags[] = {
        "DS4_ERGO_MOE_TILED",
        "DS4_ERGO_ATTN_BATCH",
        "DS4_ERGO_QKV_FUSED",
        "DS4_ERGO_BF16_MV_WIDE",
        "DS4_ERGO_BATCH_FLUSH",
    };
    if (B < 2 || B > N_MAX) return 0;
    ds4_engine_options opt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 20u };
    ds4_engine *e = NULL;
    ds4_session *ss[N_MAX];
    memset(ss, 0, sizeof(ss));
    float *out_opt = calloc((size_t)B * (size_t)vocab, sizeof(float));
    float *out_rb = calloc((size_t)B * (size_t)vocab, sizeof(float));
    char err[256] = "";
    int ok = 0;
    if (!out_opt || !out_rb || ds4_engine_open(&e, &opt)) goto done;
    for (int i = 0; i < B; i++) {
        if (ds4_session_create(&ss[i], e, 32)) goto done;
    }
    static const int pos_tab[N_MAX] = { 2, 4, 6, 8, 10, 3, 5, 7, 11, 12, 13, 14, 15, 3, 5, 7 };
    int pos[N_MAX];
    if (B > 8) setenv("DS4_ERGO_MOE_GROUPED_NAX", "0", 1);
    for (int mode = 0; mode < 2; mode++) {
        for (size_t fi = 0; fi < sizeof(flags) / sizeof(flags[0]); fi++) {
            if (mode == 0) unsetenv(flags[fi]);
            else setenv(flags[fi], "0", 1);
        }
        for (int i = 0; i < B; i++) {
            pos[i] = pos_tab[i];
            ds4_tokens p = { .v = toks->v, .len = pos[i] };
            if (ds4_session_sync(ss[i], &p, err, sizeof(err))) goto done;
        }
        ds4_decode_item items[N_MAX];
        for (int i = 0; i < B; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        if (ds4_sessions_eval_batch(items, B, err, sizeof(err))) goto done;
        float *dst = mode == 0 ? out_opt : out_rb;
        for (int i = 0; i < B; i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "b%d-%s i=%d pos=%d", B, mode == 0 ? "opt" : "rollback", i, pos[i]);
            if (ds4_session_copy_logits(ss[i], dst + (size_t)i * (size_t)vocab, vocab) != vocab ||
                !compare_logits(dst + (size_t)i * (size_t)vocab, ref + (size_t)pos[i] * (size_t)vocab, vocab, lbl))
                goto done;
        }
    }
    for (int i = 0; i < B; i++) {
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "b%d-opt-vs-rollback i=%d", B, i);
        if (!compare_logits_tol(out_opt + (size_t)i * (size_t)vocab,
                                out_rb + (size_t)i * (size_t)vocab, vocab, 0.99999, 1e-3, lbl))
            goto done;
    }
    for (size_t fi = 0; fi < sizeof(flags) / sizeof(flags[0]); fi++) unsetenv(flags[fi]);
    if (ds4_ergo_batch_gpu_argmax_set(ss[0], true)) {
        ds4_decode_item items[N_MAX];
        for (int i = 0; i < B; i++) {
            ds4_tokens p = { .v = toks->v, .len = pos[i] };
            if (ds4_session_sync(ss[i], &p, err, sizeof(err))) goto done;
            (void)ds4_ergo_batch_gpu_argmax_set(ss[i], true);
            items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        }
        if (ds4_sessions_eval_batch(items, B, err, sizeof(err))) goto done;
        for (int i = 0; i < B; i++) {
            const float *orow = out_opt + (size_t)i * (size_t)vocab;
            const float *rrow = ref + (size_t)pos[i] * (size_t)vocab;
            int opt_best = 0, ref_best = 0;
            for (int v = 1; v < vocab; v++) {
                if (orow[v] > orow[opt_best]) opt_best = v;
                if (rrow[v] > rrow[ref_best]) ref_best = v;
            }
            const int got_best = ds4_session_argmax(ss[i]);
            if (got_best != opt_best || got_best != ref_best) {
                snprintf(err, sizeof(err), "B=%d GPU argmax mismatch item %d (pos=%d): got %d opt %d ref %d",
                         B, i, pos[i], got_best, opt_best, ref_best);
                goto done;
            }
            (void)ds4_ergo_batch_gpu_argmax_set(ss[i], false);
        }
    }
    ok = 1;
    printf("Ergo B=%d batch optimizations (tiled MoE, batch attn, bf16 wide, argmax) + rollback parity: ok\n", B);
done:
    for (size_t fi = 0; fi < sizeof(flags) / sizeof(flags[0]); fi++) unsetenv(flags[fi]);
    unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
    if (!ok) fprintf(stderr, "batch b%d opt/rollback check failed: %s\n", B, err);
    for (int i = 0; i < B; i++) ds4_session_free(ss[i]);
    ds4_engine_close(e);
    free(out_rb);
    free(out_opt);
    return ok;
}

static int check_batch_b8_opt_and_rollback(const char *path, const ds4_tokens *toks,
                                           const float *ref, int vocab) {
    return check_batch_opt_and_rollback_n(path, toks, ref, vocab, 8) &&
           check_batch_opt_and_rollback_n(path, toks, ref, vocab, 16);
}

static int check_tp_batch(const char *path, const ds4_tokens *toks, const float *ref, int vocab,
                          int world, const char *shares, int attn_split, int ffn_split, int vocab_split,
                          int bf16_gates, int batch_n, int grouped_nax) {
    enum { N_MAX = 16 };
    const uint16_t leader_port = pick_tcp_port();
    pid_t pids[2] = { -1, -1 };
    setenv("DS4_TP_EXPERT_SHARES", shares, 1);
    setenv("DS4_ERGO_TP_ATTN_SPLIT", attn_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_FFN_SPLIT", ffn_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_VOCAB_SPLIT", vocab_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_BIG_GATE_BF16", bf16_gates ? "1" : "0", 1);
    setenv("DS4_ERGO_MOE_GROUPED_NAX", grouped_nax ? "1" : "0", 1);
    setenv("DS4_TP_DECODE_LEADER", "0", 1);
    setenv("DS4_TEST_ERGO_PREFILL_CHUNK", "20", 1);
    unsetenv("DS4_ERGO_TP_BATCH");
    unsetenv("DS4_ERGO_BATCH_FAST16");
    unsetenv("DS4_TEST_ERGO_MAX_WORKER_BYTES");

    ds4_engine_options lopt = { .model_path = path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 20u };
    lopt.tp.role = DS4_TP_LEADER;
    lopt.tp.transport = DS4_TP_TRANSPORT_TCP;
    lopt.tp.listen_host = "127.0.0.1";
    lopt.tp.listen_port = leader_port;
    lopt.tp.workers = (uint32_t)world;

    ds4_engine *le = NULL;
    ds4_tp *tp = NULL;
    ds4_session *ss[N_MAX];
    memset(ss, 0, sizeof(ss));
    float *out = calloc((size_t)vocab, sizeof(float));
    char err[256] = "";
    int ok = 0;

    if (!out || batch_n < 2 || batch_n > N_MAX || ds4_engine_open(&le, &lopt)) goto done;

    for (int w = 1; w < world; w++) {
        pid_t pid = fork();
        if (pid < 0) abort();
        if (pid == 0) {
            char lock[64], pbuf[16], rbuf[16], wbuf[16];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-tb-%d-%d.lock", (int)getpid(), w);
            setenv("DS4_LOCK_FILE", lock, 1);
            snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)leader_port);
            snprintf(rbuf, sizeof(rbuf), "%d", w);
            snprintf(wbuf, sizeof(wbuf), "%d", world);
            char *argv_w[] = { (char *)g_self_exe, "--tp-worker", (char *)path, pbuf, rbuf, wbuf, NULL };
            execv(g_self_exe, argv_w);
            _exit(127);
        }
        pids[w - 1] = pid;
    }

    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(le),
        .model_id = (uint32_t)ds4_engine_model_id(le),
        .n_layer = (uint32_t)ds4_engine_tp_layer_count(le),
        .n_embd = (uint32_t)ds4_engine_embd_dim(le),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(le),
        .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(le),
        .ctx_size = 32,
    };
    ds4_engine_tp_gate_schedule(le, &id.gate_slot_start, &id.gate_slot_step, &id.gates_per_token, id.gate_slot_mask);
    if (!ds4_tp_create(&tp, &lopt.tp, &id, err, sizeof(err)) ||
        !ds4_engine_tp_bind(le, tp, err, sizeof(err)))
        goto done;

    int pos[N_MAX];
    for (int i = 0; i < batch_n; i++) {
        pos[i] = 3 + (i % 4);
        ds4_tokens prefix = { .v = toks->v, .len = pos[i] };
        if (ds4_session_create(&ss[i], le, 32) || ds4_session_sync(ss[i], &prefix, err, sizeof(err)))
            goto done;
    }

    const double cos_lim = bf16_gates ? 0.9998 : 0.9999;
    const double tol = bf16_gates ? 0.08 : (batch_n > 8 ? 0.05 : 0.04);
    const uint64_t moe_layers = (uint64_t)(ERGO_FIX_LAYERS - ERGO_FIX_LEAD_DENSE);
    for (int step = 0; step < 2; step++) {
        ds4_decode_item items[N_MAX];
        for (int i = 0; i < batch_n; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        uint64_t g0 = 0, f0 = 0, s0 = 0, t0 = 0, g1 = 0, f1 = 0, s1 = 0, t1 = 0;
        ds4_ergo_batch_stats(&g0, &f0, &s0, &t0);
        if (ds4_sessions_eval_batch(items, batch_n, err, sizeof(err))) goto done;
        ds4_ergo_batch_stats(&g1, &f1, &s1, &t1);
        const uint64_t expect_g = batch_n > 8 && grouped_nax ? moe_layers : 0u;
        const uint64_t expect_f = batch_n <= 8 || !grouped_nax ? moe_layers : 0u;
        if (t1 - t0 != 1u || g1 - g0 != expect_g || f1 - f0 != expect_f || s1 != s0) {
            snprintf(err, sizeof(err), "step %d TP batch stats mismatch: tp=%llu g=%llu f=%llu fence=%llu",
                     step, (unsigned long long)(t1 - t0), (unsigned long long)(g1 - g0),
                     (unsigned long long)(f1 - f0), (unsigned long long)(s1 - s0));
            goto done;
        }
        int step_ok = 1;
        for (int i = 0; i < batch_n; i++) {
            if (vocab_split) {
                const float *rrow = ref + (size_t)pos[i] * vocab;
                int ref_best = 0;
                for (int v = 1; v < vocab; v++)
                    if (rrow[v] > rrow[ref_best]) ref_best = v;
                const int got_best = ds4_session_argmax(ss[i]);
                if (got_best != ref_best) {
                    snprintf(err, sizeof(err), "TP batch vocab-split argmax mismatch item %d: got %d ref %d",
                             i, got_best, ref_best);
                    goto done;
                }
            }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "tp-batch B=%d step=%d i=%d pos=%d", batch_n, step, i, pos[i]);
            if (ds4_session_copy_logits(ss[i], out, vocab) != vocab) goto done;
            if (!compare_logits_tol(out, ref + (size_t)pos[i] * vocab, vocab, cos_lim, tol, lbl))
                step_ok = 0;
            pos[i]++;
        }
        if (!step_ok) goto done;
    }

    if ((batch_n <= 8 || (batch_n == 16 && !grouped_nax)) && !vocab_split && attn_split && ffn_split) {
        ds4_decode_item items[N_MAX];
        for (int i = 0; i < batch_n; i++) items[i] = (ds4_decode_item){ ss[i], toks->v[pos[i]] };
        setenv("DS4_ERGO_TP_BATCH", "0", 1);
        uint64_t t0 = 0, t1 = 0;
        ds4_ergo_batch_stats(NULL, NULL, NULL, &t0);
        if (ds4_sessions_eval_batch(items, batch_n, err, sizeof(err))) goto done;
        ds4_ergo_batch_stats(NULL, NULL, NULL, &t1);
        unsetenv("DS4_ERGO_TP_BATCH");
        if (t1 != t0) {
            snprintf(err, sizeof(err), "DS4_ERGO_TP_BATCH=0 still ran native TP batch (delta=%llu)",
                     (unsigned long long)(t1 - t0));
            goto done;
        }
        for (int i = 0; i < batch_n; i++) {
            if (ds4_session_copy_logits(ss[i], out, vocab) != vocab ||
                !compare_logits_tol(out, ref + (size_t)pos[i] * vocab, vocab, cos_lim, tol, "tp-batch-rollback"))
                goto done;
            pos[i]++;
        }
    }

    ok = 1;
    printf("Ergo TP native batch N=%d B=%d shares=%s attn=%d ffn=%d vocab=%d bf16=%d nax=%d: ok\n",
           world, batch_n, shares, attn_split, ffn_split, vocab_split, bf16_gates, grouped_nax);
done:
    if (!ok) fprintf(stderr, "TP batch N=%d B=%d shares=%s attn=%d ffn=%d vocab=%d bf16=%d nax=%d failed: %s\n",
                     world, batch_n, shares, attn_split, ffn_split, vocab_split, bf16_gates, grouped_nax, err);
    if (tp) (void)ds4_tp_send_stop(tp);
    for (int i = 0; i < N_MAX; i++) ds4_session_free(ss[i]);
    ds4_engine_close(le);
    ds4_tp_free(tp);
    for (int i = 0; i < world - 1; i++) {
        if (pids[i] > 0) {
            int st = 0;
            waitpid(pids[i], &st, 0);
            if (ok && (!WIFEXITED(st) || WEXITSTATUS(st) != 0)) {
                fprintf(stderr, "TP batch worker %d exited abnormally (status=%d)\n", i + 1, st);
                ok = 0;
            }
            char lock[64];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-tb-%d-%d.lock", (int)pids[i], i + 1);
            unlink(lock);
        }
    }
    unsetenv("DS4_TP_EXPERT_SHARES");
    unsetenv("DS4_ERGO_TP_ATTN_SPLIT");
    unsetenv("DS4_ERGO_TP_FFN_SPLIT");
    unsetenv("DS4_ERGO_TP_VOCAB_SPLIT");
    unsetenv("DS4_ERGO_TP_BIG_GATE_BF16");
    unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
    unsetenv("DS4_TP_DECODE_LEADER");
    unsetenv("DS4_TEST_ERGO_PREFILL_CHUNK");
    unsetenv("DS4_ERGO_TP_BATCH");
    unsetenv("DS4_ERGO_BATCH_FAST16");
    free(out);
    return ok;
}

static int check_tp(const char *path, const ds4_tokens *toks, const float *ref, int vocab,
                    int world, const char *shares, int attn_split, int ffn_split, int vocab_split,
                    uint64_t *leader_bytes_out) {
    return check_tp_ex(path, toks, ref, vocab, world, shares, attn_split, ffn_split, vocab_split,
                       3u, 1, 1, 0, leader_bytes_out);
}

static int run_spec_loop(ds4_session *s, int n_gen, float temp, int top_k, float top_p,
                         uint64_t seed, int *out_toks, uint64_t *cycles_out, uint64_t *proposed_out,
                         char *err, size_t errlen) {
    uint64_t rng = seed;
    int got = 0;
    while (got < n_gen) {
        const int tok = temp > 0.0f
            ? ds4_session_sample(s, temp, top_k, top_p, 0.0f, &rng)
            : ds4_session_argmax(s);
        if (tok < 0) {
            snprintf(err, errlen, "sampling failed at step %d", got);
            return 0;
        }
        int acc[16];
        const int n = temp > 0.0f
            ? ds4_session_eval_speculative(s, tok, n_gen - got, -1, temp, top_k, top_p, 0.0f, &rng,
                                           acc, 16, err, errlen)
            : ds4_session_eval_speculative_argmax(s, tok, n_gen - got, -1, acc, 16, err, errlen);
        if (n < 1 || got + n > n_gen) {
            if (!err[0]) snprintf(err, errlen, "speculative step returned %d at %d", n, got);
            return 0;
        }
        for (int i = 0; i < n; i++) out_toks[got++] = acc[i];
    }
    uint64_t cyc = 0, prop = 0;
    (void)ds4_session_draft_counts(s, &cyc, &prop);
    if (cycles_out) *cycles_out = cyc;
    if (proposed_out) *proposed_out = prop;
    return 1;
}

static int check_dspark_single_mode(const char *model_path, const char *dspark_path,
                                    const ds4_tokens *prefix, int vocab, int n_gen,
                                    const int *ref_greedy, const float *ref_greedy_logits,
                                    int ssd_stream, int conf_mode,
                                    int *samp_out, float *samp_logits_out, const char *label) {
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    float *out = calloc((size_t)vocab, sizeof(float));
    int *got = calloc((size_t)n_gen, sizeof(int));
    char err[256] = "";
    int ok = 0;
    if (ssd_stream) setenv("DS4_STREAMED_DRAFTERS", "1", 1);
    setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);

    ds4_engine_options opt = {
        .model_path = model_path,
        .mtp_path = dspark_path,
        .backend = DS4_BACKEND_METAL,
        .dspark = true,
        .dspark_exact_sampling = true,
        .ssd_streaming = ssd_stream != 0,
        .ssd_streaming_cache_experts = ssd_stream ? 4 : 0,
        .ssd_streaming_preload_experts = ssd_stream ? 2 : 0,
        .prefill_chunk = 8,
    };
    if (conf_mode > 0) {
        opt.dspark_confidence_threshold_set = true;
        opt.dspark_confidence_threshold = conf_mode == 1 ? 0.9999f : 0.01f;
    }
    if (ds4_engine_open(&e, &opt) || ds4_engine_mtp_draft_tokens(e) != 4 ||
        ds4_session_create(&s, e, 48) || ds4_session_sync(s, prefix, err, sizeof(err)))
        goto done;

    uint64_t cyc = 0, prop = 0;
    if (!run_spec_loop(s, n_gen, 0.0f, 0, 1.0f, 1ull, got, &cyc, &prop, err, sizeof(err))) goto done;
    if (memcmp(got, ref_greedy, (size_t)n_gen * sizeof(int)) != 0) {
        snprintf(err, sizeof(err), "greedy token mismatch on %s", label);
        goto done;
    }
    if (ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref_greedy_logits, vocab, label))
        goto done;
    if (conf_mode == 1) {
        if (cyc != 0) {
            snprintf(err, sizeof(err), "expected 0 speculative cycles at high confidence threshold, got %llu",
                     (unsigned long long)cyc);
            goto done;
        }
    } else if (cyc == 0 || prop == 0) {
        snprintf(err, sizeof(err), "expected speculative draft cycles on %s, got cycles=%llu proposed=%llu",
                 label, (unsigned long long)cyc, (unsigned long long)prop);
        goto done;
    }

    if (samp_out) {
        ds4_session_free(s);
        s = NULL;
        if (ds4_session_create(&s, e, 48) || ds4_session_sync(s, prefix, err, sizeof(err)) ||
            !run_spec_loop(s, n_gen, 0.8f, 16, 0.95f, 0x123456789abcdef0ull, samp_out, &cyc, &prop,
                           err, sizeof(err)) ||
            ds4_session_copy_logits(s, samp_logits_out, vocab) != vocab)
            goto done;
        for (int i = 0; i < n_gen; i++) {
            if (samp_out[i] < 0 || samp_out[i] >= vocab) {
                snprintf(err, sizeof(err), "sampled token out of range");
                goto done;
            }
        }
    }

    ok = 1;
    printf("Ergo-DSpark %s (cycles=%llu proposed=%llu): ok\n",
           label, (unsigned long long)cyc, (unsigned long long)prop);
done:
    if (!ok) fprintf(stderr, "Ergo-DSpark %s failed: %s\n", label, err);
    unsetenv("DS4_SPEC_WINDOW_PLAIN");
    if (ssd_stream) unsetenv("DS4_STREAMED_DRAFTERS");
    ds4_session_free(s);
    ds4_engine_close(e);
    free(got);
    free(out);
    return ok;
}

static int check_dspark_pipeline(const char *model_path, const char *dspark_path,
                                 const ds4_tokens *prefix, int vocab, int n_gen, int world,
                                 const int *ref_greedy, const float *ref_greedy_logits,
                                 int *pipe_samp_out, float *pipe_samp_logits_out) {
    const uint32_t starts2[2] = { 0, 2 }, ends2[2] = { 1, 3 };
    const uint32_t starts3[3] = { 0, 1, 3 }, ends3[3] = { 0, 2, 3 };
    const uint32_t *starts = world == 2 ? starts2 : starts3;
    const uint32_t *ends = world == 2 ? ends2 : ends3;
    const uint16_t coord_port = pick_tcp_port();
    pid_t pids[2] = { -1, -1 };
    setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);
    setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1);

    ds4_engine_options copt = {
        .model_path = model_path,
        .mtp_path = dspark_path,
        .backend = DS4_BACKEND_METAL,
        .dspark = true,
        .dspark_exact_sampling = true,
        .prefill_chunk = 8,
    };
    copt.distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    copt.distributed.transport = DS4_TP_TRANSPORT_TCP;
    copt.distributed.listen_host = "127.0.0.1";
    copt.distributed.listen_port = coord_port;
    copt.distributed.layers.set = true;
    copt.distributed.layers.start = starts[0];
    copt.distributed.layers.end = ends[0];
    copt.distributed.layers.has_output = false;

    char err[256] = "";
    ds4_engine *ce = NULL;
    ds4_session *owner = NULL;
    ds4_dist_session *ds = NULL;
    float *out = calloc((size_t)vocab, sizeof(float));
    int *got = calloc((size_t)n_gen, sizeof(int));
    int ok = 0;

    if (ds4_dist_prepare_engine_options(&copt.distributed, &copt, err, sizeof(err)) ||
        ds4_engine_open(&ce, &copt) ||
        ds4_session_create(&owner, ce, 48) ||
        ds4_dist_session_create(&ds, ce, &copt.distributed, owner, 48, err, sizeof(err)))
        goto done;

    for (int w = 1; w < world; w++) {
        pid_t pid = fork();
        if (pid < 0) abort();
        if (pid == 0) {
            char lock[64], pbuf[16], sbuf[16], ebuf[16], obuf[16];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-dpw-%d-%d.lock", (int)getpid(), w);
            setenv("DS4_LOCK_FILE", lock, 1);
            snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)coord_port);
            snprintf(sbuf, sizeof(sbuf), "%u", starts[w]);
            snprintf(ebuf, sizeof(ebuf), "%u", ends[w]);
            snprintf(obuf, sizeof(obuf), "%d", w == world - 1 ? 1 : 0);
            char *argv_w[] = {
                (char *)g_self_exe, "--pipe-worker", (char *)model_path,
                pbuf, sbuf, ebuf, obuf, (char *)dspark_path, NULL
            };
            execv(g_self_exe, argv_w);
            _exit(127);
        }
        pids[w - 1] = pid;
    }

    for (int tries = 0; tries < 300; tries++) {
        if (ds4_dist_session_route_ready(ds, err, sizeof(err)) == 1) break;
        usleep(50000);
    }
    if (ds4_dist_session_route_ready(ds, err, sizeof(err)) != 1) goto done;

    uint64_t cyc = 0, prop = 0;
    if (ds4_session_sync(owner, prefix, err, sizeof(err)) ||
        !run_spec_loop(owner, n_gen, 0.0f, 0, 1.0f, 1ull, got, &cyc, &prop, err, sizeof(err)) ||
        cyc == 0 || prop == 0 ||
        memcmp(got, ref_greedy, (size_t)n_gen * sizeof(int)) != 0 ||
        ds4_session_copy_logits(owner, out, vocab) != vocab ||
        !compare_logits(out, ref_greedy_logits, vocab, world == 2 ? "dspark-pipe-n2" : "dspark-pipe-n3"))
        goto done;

    ds4_session_invalidate(owner);
    if (ds4_session_sync(owner, prefix, err, sizeof(err)) ||
        !run_spec_loop(owner, n_gen, 0.8f, 16, 0.95f, 0x123456789abcdef0ull, pipe_samp_out, &cyc, &prop, err, sizeof(err)) ||
        ds4_session_copy_logits(owner, pipe_samp_logits_out, vocab) != vocab)
        goto done;
    for (int i = 0; i < n_gen; i++) {
        if (pipe_samp_out[i] < 0 || pipe_samp_out[i] >= vocab) {
            snprintf(err, sizeof(err), "pipeline sampled token out of range");
            goto done;
        }
    }

    ok = 1;
    printf("Ergo-DSpark Pipeline N=%d (greedy + exact sampling, cycles=%llu proposed=%llu): ok\n",
           world, (unsigned long long)cyc, (unsigned long long)prop);
done:
    if (!ok) fprintf(stderr, "Ergo-DSpark Pipeline N=%d failed: %s\n", world, err);
    unsetenv("DS4_SPEC_WINDOW_DEPTH");
    unsetenv("DS4_SPEC_WINDOW_PLAIN");
    ds4_dist_session_free(ds);
    ds4_session_free(owner);
    ds4_engine_close(ce);
    for (int i = 0; i < world - 1; i++) {
        if (pids[i] > 0) {
            kill(pids[i], SIGTERM);
            waitpid(pids[i], NULL, 0);
            char lock[64];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-dpw-%d-%d.lock", (int)pids[i], i + 1);
            unlink(lock);
        }
    }
    free(got);
    free(out);
    return ok;
}

static int check_dspark_tp_ex(const char *model_path, const char *dspark_path,
                              const ds4_tokens *prefix, int vocab, int n_gen, int world,
                              const char *shares, int vocab_split,
                              uint32_t prefill_chunk, int bf16, int halves, int half_min,
                              const int *ref_greedy, const float *ref_greedy_logits,
                              const int *ref_samp, const float *ref_samp_logits) {
    const uint16_t leader_port = pick_tcp_port();
    pid_t pids[2] = { -1, -1 };
    char chunk_s[16];
    snprintf(chunk_s, sizeof(chunk_s), "%u", prefill_chunk);
    setenv("DS4_TP_EXPERT_SHARES", shares, 1);
    setenv("DS4_ERGO_TP_ATTN_SPLIT", "1", 1);
    setenv("DS4_ERGO_TP_VOCAB_SPLIT", vocab_split ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_BIG_GATE_BF16", bf16 ? "1" : "0", 1);
    setenv("DS4_ERGO_TP_PREFILL_HALVES", halves ? "1" : "0", 1);
    if (half_min > 0) setenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL", "1", 1);
    else unsetenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL");
    setenv("DS4_TEST_ERGO_PREFILL_CHUNK", chunk_s, 1);
    setenv("DS4_TP_DECODE_LEADER", "0", 1);
    setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);
    setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1);

    const uint32_t ctx = (uint32_t)(prefix->len + n_gen + 32);
    ds4_engine_options lopt = {
        .model_path = model_path,
        .mtp_path = dspark_path,
        .backend = DS4_BACKEND_METAL,
        .dspark = true,
        .dspark_exact_sampling = true,
        .prefill_chunk = prefill_chunk,
    };
    lopt.tp.role = DS4_TP_LEADER;
    lopt.tp.transport = DS4_TP_TRANSPORT_TCP;
    lopt.tp.listen_host = "127.0.0.1";
    lopt.tp.listen_port = leader_port;
    lopt.tp.workers = (uint32_t)world;

    ds4_engine *le = NULL;
    ds4_tp *tp = NULL;
    ds4_session *s = NULL;
    ds4_session_snapshot snap = {0};
    float *out = calloc((size_t)vocab, sizeof(float));
    int *got = calloc((size_t)n_gen, sizeof(int));
    char err[256] = "";
    int ok = 0;

    if (ds4_engine_open(&le, &lopt)) goto done;

    for (int w = 1; w < world; w++) {
        pid_t pid = fork();
        if (pid < 0) abort();
        if (pid == 0) {
            char lock[64], pbuf[16], rbuf[16], wbuf[16];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-dtw-%d-%d.lock", (int)getpid(), w);
            setenv("DS4_LOCK_FILE", lock, 1);
            snprintf(pbuf, sizeof(pbuf), "%u", (unsigned)leader_port);
            snprintf(rbuf, sizeof(rbuf), "%d", w);
            snprintf(wbuf, sizeof(wbuf), "%d", world);
            char *argv_w[] = {
                (char *)g_self_exe, "--tp-worker", (char *)model_path, pbuf, rbuf, wbuf, "dspark", NULL
            };
            execv(g_self_exe, argv_w);
            _exit(127);
        }
        pids[w - 1] = pid;
    }

    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(le),
        .model_id = (uint32_t)ds4_engine_model_id(le),
        .n_layer = (uint32_t)ds4_engine_tp_layer_count(le),
        .n_embd = (uint32_t)ds4_engine_embd_dim(le),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(le),
        .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(le),
        .ctx_size = ctx,
    };
    ds4_engine_tp_gate_schedule(le, &id.gate_slot_start, &id.gate_slot_step, &id.gates_per_token, id.gate_slot_mask);
    if (!ds4_tp_create(&tp, &lopt.tp, &id, err, sizeof(err)) ||
        !ds4_engine_tp_bind(le, tp, err, sizeof(err)) ||
        ds4_session_create(&s, le, ctx))
        goto done;

    uint64_t cyc = 0, prop = 0;
    if (ds4_session_sync(s, prefix, err, sizeof(err)) ||
        ds4_session_save_snapshot(s, &snap, err, sizeof(err)) ||
        !run_spec_loop(s, n_gen, 0.0f, 0, 1.0f, 1ull, got, &cyc, &prop, err, sizeof(err)) ||
        cyc == 0 || prop == 0 ||
        memcmp(got, ref_greedy, (size_t)n_gen * sizeof(int)) != 0 ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref_greedy_logits, vocab, world == 2 ? "dspark-tp-n2" : "dspark-tp-n3"))
        goto done;

    ds4_session_free(s);
    s = NULL;
    if (ds4_session_create(&s, le, ctx) ||
        ds4_session_load_snapshot(s, &snap, err, sizeof(err)) ||
        !run_spec_loop(s, n_gen, 0.0f, 0, 1.0f, 1ull, got, &cyc, &prop, err, sizeof(err)) ||
        cyc == 0 || prop == 0 ||
        memcmp(got, ref_greedy, (size_t)n_gen * sizeof(int)) != 0 ||
        ds4_session_copy_logits(s, out, vocab) != vocab ||
        !compare_logits(out, ref_greedy_logits, vocab, world == 2 ? "dspark-tp-n2-restored" : "dspark-tp-n3-restored"))
        goto done;

    ds4_session_free(s);
    s = NULL;
    if (ds4_session_create(&s, le, ctx) ||
        ds4_session_sync(s, prefix, err, sizeof(err)) ||
        !run_spec_loop(s, n_gen, 0.8f, 16, 0.95f, 0x123456789abcdef0ull, got, &cyc, &prop, err, sizeof(err)) ||
        ds4_session_copy_logits(s, out, vocab) != vocab)
        goto done;
    if (!bf16) {
        if (memcmp(got, ref_samp, (size_t)n_gen * sizeof(int)) != 0 ||
            !compare_logits(out, ref_samp_logits, vocab, world == 2 ? "dspark-tp-n2-samp" : "dspark-tp-n3-samp"))
            goto done;
    } else {
        float *replay = calloc((size_t)vocab, sizeof(float));
        ds4_session_free(s);
        s = NULL;
        int rok = replay && !ds4_session_create(&s, le, ctx) && !ds4_session_sync(s, prefix, err, sizeof(err));
        for (int i = 0; rok && i < n_gen; i++)
            if (ds4_session_eval(s, got[i], err, sizeof(err))) rok = 0;
        if (rok && (ds4_session_copy_logits(s, replay, vocab) != vocab ||
                    !compare_logits(out, replay, vocab, world == 2 ? "dspark-tp-n2-bf16-samp-replay" : "dspark-tp-n3-bf16-samp-replay")))
            rok = 0;
        free(replay);
        if (!rok) goto done;
    }

    ok = 1;
    printf("Ergo-DSpark Asymmetric TP N=%d shares=%s vocab=%d chunk=%u bf16=%d halves=%d (greedy + restored + exact sampling, cycles=%llu proposed=%llu): ok\n",
           world, shares, vocab_split, prefill_chunk, bf16, halves, (unsigned long long)cyc, (unsigned long long)prop);
done:
    ds4_session_snapshot_free(&snap);
    if (!ok) fprintf(stderr, "Ergo-DSpark TP N=%d vocab=%d chunk=%u bf16=%d halves=%d failed: %s\n",
                     world, vocab_split, prefill_chunk, bf16, halves, err);
    if (tp) (void)ds4_tp_send_stop(tp);
    ds4_session_free(s);
    ds4_engine_close(le);
    ds4_tp_free(tp);
    for (int i = 0; i < world - 1; i++) {
        if (pids[i] > 0) {
            waitpid(pids[i], NULL, 0);
            char lock[64];
            snprintf(lock, sizeof(lock), "/tmp/ds4-ergo-dtw-%d-%d.lock", (int)pids[i], i + 1);
            unlink(lock);
        }
    }
    unsetenv("DS4_TP_EXPERT_SHARES");
    unsetenv("DS4_ERGO_TP_ATTN_SPLIT");
    unsetenv("DS4_ERGO_TP_VOCAB_SPLIT");
    unsetenv("DS4_ERGO_TP_BIG_GATE_BF16");
    unsetenv("DS4_ERGO_TP_PREFILL_HALVES");
    unsetenv("DS4_ERGO_TP_PREFILL_HALVES_SMALL");
    unsetenv("DS4_TEST_ERGO_PREFILL_CHUNK");
    unsetenv("DS4_TP_DECODE_LEADER");
    unsetenv("DS4_SPEC_WINDOW_DEPTH");
    unsetenv("DS4_SPEC_WINDOW_PLAIN");
    free(got);
    free(out);
    return ok;
}

static int check_dspark_tp(const char *model_path, const char *dspark_path,
                           const ds4_tokens *prefix, int vocab, int n_gen, int world,
                           const char *shares, int vocab_split,
                           const int *ref_greedy, const float *ref_greedy_logits,
                           const int *ref_samp, const float *ref_samp_logits) {
    return check_dspark_tp_ex(model_path, dspark_path, prefix, vocab, n_gen, world,
                              shares, vocab_split, 8u, 0, 0, 0,
                              ref_greedy, ref_greedy_logits, ref_samp, ref_samp_logits);
}

static int check_dspark_all(const char *model_path, const ds4_tokens *toks, int vocab) {
    enum { N_GEN = 10 };
    char df_bf16[] = "/tmp/ds4-ergo-dspark-bf16-XXXXXX";
    char df_q8[] = "/tmp/ds4-ergo-dspark-q8-XXXXXX";
    int f1 = mkstemp(df_bf16), f2 = mkstemp(df_q8);
    if (f1 < 0 || f2 < 0) {
        if (f1 >= 0) { close(f1); unlink(df_bf16); }
        if (f2 >= 0) { close(f2); unlink(df_q8); }
        return 0;
    }
    close(f1);
    close(f2);

    int ok = 0;
    ds4_engine *be = NULL;
    ds4_session *bs = NULL;
    float *ref_greedy_logits = calloc((size_t)vocab, sizeof(float));
    float *ref_samp_logits = calloc((size_t)vocab, sizeof(float));
    float *replay_logits = calloc((size_t)vocab, sizeof(float));
    float *pipe2_samp_logits = calloc((size_t)vocab, sizeof(float));
    float *pipe3_samp_logits = calloc((size_t)vocab, sizeof(float));
    int ref_greedy[N_GEN], ref_samp[N_GEN], ssd_samp[N_GEN], pipe2_samp[N_GEN], pipe3_samp[N_GEN];
    char err[256] = "";
    ds4_tokens prefix = { .v = toks->v, .len = 6 };

    if (!ergo_fix_write_dspark_gguf(df_bf16, vocab, 0) || !ergo_fix_write_dspark_gguf(df_q8, vocab, 1))
        goto done;

    ds4_engine_options bopt = { .model_path = model_path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 8 };
    if (ds4_engine_open(&be, &bopt) || ds4_session_create(&bs, be, 48) ||
        ds4_session_sync(bs, &prefix, err, sizeof(err)))
        goto done;
    for (int i = 0; i < N_GEN; i++) {
        ref_greedy[i] = ds4_session_argmax(bs);
        if (ref_greedy[i] < 0 || ds4_session_eval(bs, ref_greedy[i], err, sizeof(err))) goto done;
    }
    if (ds4_session_copy_logits(bs, ref_greedy_logits, vocab) != vocab) goto done;
    ds4_session_free(bs); bs = NULL;
    ds4_engine_close(be); be = NULL;

    setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1);
    if (!check_dspark_single_mode(model_path, df_bf16, &prefix, vocab, N_GEN,
                                  ref_greedy, ref_greedy_logits, 0, 0, NULL, NULL, "single-BF16") ||
        !check_dspark_single_mode(model_path, df_bf16, &prefix, vocab, N_GEN,
                                  ref_greedy, ref_greedy_logits, 0, 1, NULL, NULL, "single-BF16-conf-hi") ||
        !check_dspark_single_mode(model_path, df_q8, &prefix, vocab, N_GEN,
                                  ref_greedy, ref_greedy_logits, 0, 0, ref_samp, ref_samp_logits, "single-Q8"))
        goto done;

    if (ds4_engine_open(&be, &bopt) || ds4_session_create(&bs, be, 48) ||
        ds4_session_sync(bs, &prefix, err, sizeof(err)))
        goto done;
    for (int i = 0; i < N_GEN; i++)
        if (ds4_session_eval(bs, ref_samp[i], err, sizeof(err))) goto done;
    if (ds4_session_copy_logits(bs, replay_logits, vocab) != vocab ||
        !compare_logits(ref_samp_logits, replay_logits, vocab, "dspark-samp-replay"))
        goto done;
    ds4_session_free(bs); bs = NULL;
    ds4_engine_close(be); be = NULL;

    if (!check_dspark_single_mode(model_path, df_q8, &prefix, vocab, N_GEN,
                                  ref_greedy, ref_greedy_logits, 1, 0, ssd_samp, replay_logits, "single-SSD-Q8") ||
        memcmp(ssd_samp, ref_samp, sizeof(ref_samp)) != 0 ||
        !compare_logits(replay_logits, ref_samp_logits, vocab, "dspark-ssd-samp"))
        goto done;

    if (!check_dspark_pipeline(model_path, df_q8, &prefix, vocab, N_GEN, 2,
                               ref_greedy, ref_greedy_logits, pipe2_samp, pipe2_samp_logits) ||
        !check_dspark_pipeline(model_path, df_q8, &prefix, vocab, N_GEN, 3,
                               ref_greedy, ref_greedy_logits, pipe3_samp, pipe3_samp_logits) ||
        memcmp(pipe2_samp, pipe3_samp, sizeof(pipe2_samp)) != 0 ||
        !compare_logits(pipe2_samp_logits, pipe3_samp_logits, vocab, "dspark-pipe-n2-vs-n3-samp"))
        goto done;

    if (ds4_engine_open(&be, &bopt) || ds4_session_create(&bs, be, 48) ||
        ds4_session_sync(bs, &prefix, err, sizeof(err)))
        goto done;
    for (int i = 0; i < N_GEN; i++)
        if (ds4_session_eval(bs, pipe2_samp[i], err, sizeof(err))) goto done;
    if (ds4_session_copy_logits(bs, replay_logits, vocab) != vocab ||
        !compare_logits(pipe2_samp_logits, replay_logits, vocab, "dspark-pipe-samp-replay"))
        goto done;
    ds4_session_free(bs); bs = NULL;
    ds4_engine_close(be); be = NULL;

    if (!check_dspark_tp(model_path, df_q8, &prefix, vocab, N_GEN, 2, "5,3", 0,
                         ref_greedy, ref_greedy_logits, ref_samp, ref_samp_logits) ||
        !check_dspark_tp(model_path, df_q8, &prefix, vocab, N_GEN, 2, "5,3", 1,
                         ref_greedy, ref_greedy_logits, ref_samp, ref_samp_logits) ||
        !check_dspark_tp(model_path, df_q8, &prefix, vocab, N_GEN, 3, "4,2,2", 0,
                         ref_greedy, ref_greedy_logits, ref_samp, ref_samp_logits))
        goto done;

    {
        ds4_tokens long_prefix = { .v = toks->v, .len = toks->len };
        int lg[N_GEN], ls[N_GEN];
        float *lgl = calloc((size_t)vocab, sizeof(float));
        float *lsl = calloc((size_t)vocab, sizeof(float));
        ds4_engine *lbe = NULL;
        ds4_session *lbs = NULL;
        int lok = lgl && lsl;
        ds4_engine_options lbopt = { .model_path = model_path, .backend = DS4_BACKEND_METAL, .prefill_chunk = 20 };
        if (lok && (ds4_engine_open(&lbe, &lbopt) || ds4_session_create(&lbs, lbe, 64) ||
                    ds4_session_sync(lbs, &long_prefix, err, sizeof(err))))
            lok = 0;
        for (int i = 0; lok && i < N_GEN; i++) {
            lg[i] = ds4_session_argmax(lbs);
            if (lg[i] < 0 || ds4_session_eval(lbs, lg[i], err, sizeof(err))) lok = 0;
        }
        if (lok && ds4_session_copy_logits(lbs, lgl, vocab) != vocab) lok = 0;
        ds4_session_free(lbs); lbs = NULL;
        ds4_engine_close(lbe); lbe = NULL;
        if (lok) {
            ds4_engine_options lsopt = {
                .model_path = model_path, .mtp_path = df_q8, .backend = DS4_BACKEND_METAL,
                .dspark = true, .dspark_exact_sampling = true, .prefill_chunk = 20,
            };
            uint64_t lcyc = 0, lprop = 0;
            if (ds4_engine_open(&lbe, &lsopt) || ds4_session_create(&lbs, lbe, 64) ||
                ds4_session_sync(lbs, &long_prefix, err, sizeof(err)) ||
                !run_spec_loop(lbs, N_GEN, 0.8f, 16, 0.95f, 0x123456789abcdef0ull, ls, &lcyc, &lprop, err, sizeof(err)) ||
                ds4_session_copy_logits(lbs, lsl, vocab) != vocab)
                lok = 0;
            ds4_session_free(lbs); lbs = NULL;
            ds4_engine_close(lbe); lbe = NULL;
        }
        if (lok) {
            lok = check_dspark_tp_ex(model_path, df_q8, &long_prefix, vocab, N_GEN, 2, "5,3", 0,
                                     20u, 0, 1, 18, lg, lgl, ls, lsl) &&
                  check_dspark_tp_ex(model_path, df_q8, &long_prefix, vocab, N_GEN, 2, "5,3", 0,
                                     20u, 1, 1, 18, lg, lgl, ls, lsl) &&
                  check_dspark_tp_ex(model_path, df_q8, &long_prefix, vocab, N_GEN, 3, "4,2,2", 0,
                                     20u, 1, 1, 18, lg, lgl, ls, lsl);
        }
        free(lsl);
        free(lgl);
        if (!lok) goto done;
    }

    ok = 1;
done:
    unsetenv("DS4_SPEC_WINDOW_DEPTH");
    ds4_session_free(bs);
    ds4_engine_close(be);
    free(pipe3_samp_logits);
    free(pipe2_samp_logits);
    free(replay_logits);
    free(ref_samp_logits);
    free(ref_greedy_logits);
    unlink(df_bf16);
    unlink(df_q8);
    return ok;
}

static int check_q8_dense_mode(const ds4_tokens *toks, int vocab, int dense_mode, const char *label) {
    char path[] = "/tmp/ds4-ergo-q8-dense-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 0;
    close(fd);
    int mv = 0;
    if (!ergo_fix_write_gguf_dense(path, &mv, DS4Q_TYPE_IQ2_XXS, DS4Q_TYPE_Q2_K, dense_mode) || mv != vocab) {
        unlink(path);
        return 0;
    }
    ref_gguf rg;
    ref_gguf_load(&rg, path);
    unsigned dense_q8 = 0, dense_bf16 = 0;
    for (size_t i = 0; i < rg.nt; i++) {
        const char *role = strncmp(rg.t[i].name, "blk.", 4) == 0 ? strchr(rg.t[i].name + 4, '.') : NULL;
        if (!role || (strcmp(role, ".attn_qkv.weight") != 0 && strcmp(role, ".attn_output.weight") != 0 &&
                      strcmp(role, ".ffn_up.weight") != 0 && strcmp(role, ".ffn_down.weight") != 0 &&
                      strcmp(role, ".ffn_up_shexp.weight") != 0 && strcmp(role, ".ffn_down_shexp.weight") != 0))
            continue;
        if (rg.t[i].qtype == DS4Q_TYPE_Q8_0) dense_q8++;
        else if (rg.t[i].qtype == DS4Q_TYPE_BF16) dense_bf16++;
    }
    const unsigned dense_all = 4u * ERGO_FIX_LAYERS;
    if (dense_q8 + dense_bf16 != dense_all || (dense_mode == 1 ? dense_bf16 != 0u : dense_q8 == 0u || dense_bf16 == 0u)) {
        fprintf(stderr, "Q8_0 dense %s fixture holds %u Q8_0 and %u BF16 dense tensors of %u\n", label,
                dense_q8, dense_bf16, dense_all);
        ref_gguf_free(&rg);
        unlink(path);
        return 0;
    }
    float *ref = calloc((size_t)toks->len * (size_t)vocab, sizeof(float));
    if (!ref) abort();
    ref_forward(&rg, toks->v, toks->len, vocab, ref);
    ref_gguf_free(&rg);

    uint64_t off_bytes = 0, split_bytes = 0;
    int ok = check_single_resident_and_batch(path, toks, ref, vocab, 2) &&
             check_batch_fast16(path, toks, ref, vocab) &&
             check_ssd_streaming_and_retry(path, toks, ref, vocab) &&
             check_pipeline(path, toks, ref, vocab, 2) &&
             check_tp(path, toks, ref, vocab, 2, "5,3", 0, 0, 0, &off_bytes) &&
             check_tp(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, &split_bytes) &&
             split_bytes < off_bytes &&
             check_tp(path, toks, ref, vocab, 3, "4,2,2", 1, 1, 0, NULL) &&
             check_tp(path, toks, ref, vocab, 2, "5,3", 1, 1, 1, NULL) &&
             check_tp_batch(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 4, 1) &&
             check_tp_batch(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 1, 10, 1) &&
             check_tp_ex(path, toks, ref, vocab, 2, "5,3", 1, 0, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(path, toks, ref, vocab, 2, "5,3", 0, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(path, toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 19u, 1, 1, 18, NULL);
    if (ok && dense_mode == 1) ok = check_dspark_all(path, toks, vocab);
    if (off_bytes && split_bytes >= off_bytes)
        fprintf(stderr, "Q8_0 dense %s TP N=2 attn+ffn split bytes %llu not < unsplit %llu\n", label,
                (unsigned long long)split_bytes, (unsigned long long)off_bytes);
    if (ok) printf("Ergo Q8_0 dense %s (resident, SSD streaming, pipeline, TP N=2/N=3%s): ok\n", label,
                   dense_mode == 1 ? ", DSpark" : "");
    free(ref);
    unlink(path);
    return ok;
}

static int check_q8_dense_all(const ds4_tokens *toks, int vocab) {
    return check_q8_dense_mode(toks, vocab, 1, "all") &&
           check_q8_dense_mode(toks, vocab, 2, "mixed odd") &&
           check_q8_dense_mode(toks, vocab, 3, "mixed even");
}

static int check_mxfp4_all(const ds4_tokens *toks, int vocab) {
    char path[] = "/tmp/ds4-ergo-mxfp4-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 0;
    close(fd);
    int mv = 0;
    if (!ergo_fix_write_gguf_ex(path, &mv, DS4Q_TYPE_MXFP4, DS4Q_TYPE_MXFP4) || mv != vocab) {
        unlink(path);
        return 0;
    }
    ref_gguf rg;
    ref_gguf_load(&rg, path);
    float *ref = calloc((size_t)toks->len * (size_t)vocab, sizeof(float));
    if (!ref) abort();
    ref_forward(&rg, toks->v, toks->len, vocab, ref);
    ref_gguf_free(&rg);

    const int ok = check_single_resident_and_batch(path, toks, ref, vocab, 4) &&
                   check_batch_fast16(path, toks, ref, vocab) &&
                   check_ssd_streaming_and_retry(path, toks, ref, vocab) &&
                   check_tp(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, NULL) &&
                   check_tp(path, toks, ref, vocab, 3, "4,2,2", 1, 1, 0, NULL) &&
                   check_tp_ex(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
                   check_tp_ex(path, toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
                   check_tp_batch(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 4, 1) &&
                   check_tp_batch(path, toks, ref, vocab, 2, "5,3", 1, 1, 0, 1, 10, 1);
    if (ok) printf("Ergo MXFP4 (resident, SSD streaming, Asymmetric TP N=2/N=3): ok\n");
    free(ref);
    unlink(path);
    return ok;
}

int main(int argc, char **argv) {
    g_self_exe = argv[0];
    if (argc == 6 && strcmp(argv[1], "--helper-worker") == 0) {
        const uint32_t lstart = (uint32_t)strtoul(argv[4], NULL, 10);
        const uint32_t lfirst = (uint32_t)strtoul(argv[5], NULL, 10);
        ds4_engine_options hopt = {
            .model_path = argv[2],
            .backend = DS4_BACKEND_METAL,
            .context_size = 24,
            .prefill_chunk = 8,
        };
        hopt.distributed.layers.set = true;
        hopt.distributed.layers.start = lstart;
        hopt.distributed.layers.end = lfirst - 1u;
        hopt.distributed.layers.has_output = false;
        ds4_engine *he = NULL;
        if (ds4_engine_open(&he, &hopt)) return 2;
        ds4_helper_options srv = {
            .host = "127.0.0.1",
            .port = atoi(argv[3]),
            .layer_start = lstart,
            .first = lfirst,
            .transport = DS4_TP_TRANSPORT_TCP,
            .ctx_size = 24,
        };
        char herr[256] = "";
        const int rc = ds4_helper_serve(he, &srv, 24, herr, sizeof(herr));
        ds4_engine_close(he);
        return rc;
    }
    if ((argc == 7 || argc == 8) && strcmp(argv[1], "--pipe-worker") == 0) {
        ds4_engine_options wopt = {
            .model_path = argv[2],
            .backend = DS4_BACKEND_METAL,
            .context_size = argc == 8 ? 48 : 32,
            .prefill_chunk = argc == 8 ? 8 : 3,
        };
        if (argc == 8) {
            wopt.mtp_path = argv[7];
            wopt.dspark = true;
        }
        wopt.distributed.role = DS4_DISTRIBUTED_WORKER;
        wopt.distributed.transport = DS4_TP_TRANSPORT_TCP;
        wopt.distributed.coordinator_host = "127.0.0.1";
        wopt.distributed.coordinator_port = atoi(argv[3]);
        wopt.distributed.layers.set = true;
        wopt.distributed.layers.start = (uint32_t)strtoul(argv[4], NULL, 10);
        wopt.distributed.layers.end = (uint32_t)strtoul(argv[5], NULL, 10);
        wopt.distributed.layers.has_output = atoi(argv[6]) != 0;
        char werr[256] = "";
        ds4_engine *we = NULL;
        if (ds4_dist_prepare_engine_options(&wopt.distributed, &wopt, werr, sizeof(werr)) ||
            ds4_engine_open(&we, &wopt)) {
            fprintf(stderr, "pipe-worker open failed: %s\n", werr);
            return 2;
        }
        ds4_dist_generation_options gopt = { .ctx_size = argc == 8 ? 48 : 32 };
        const int rc = ds4_dist_run(we, &wopt.distributed, &gopt);
        ds4_engine_close(we);
        return rc;
    }
    if ((argc == 6 || argc == 7) && strcmp(argv[1], "--tp-worker") == 0) {
        usleep(120000);
        const char *chunk_env = getenv("DS4_TEST_ERGO_PREFILL_CHUNK");
        uint32_t wchunk = argc == 7 ? 8u : 3u;
        if (chunk_env && chunk_env[0]) wchunk = (uint32_t)strtoul(chunk_env, NULL, 10);
        ds4_engine_options wopt = {
            .model_path = argv[2],
            .backend = DS4_BACKEND_METAL,
            .prefill_chunk = wchunk,
            .dspark = argc == 7,
        };
        wopt.tp.role = DS4_TP_WORKER;
        wopt.tp.transport = DS4_TP_TRANSPORT_TCP;
        wopt.tp.leader_host = "127.0.0.1";
        wopt.tp.leader_port = atoi(argv[3]);
        wopt.tp.rank = (uint32_t)strtoul(argv[4], NULL, 10);
        wopt.tp.workers = (uint32_t)strtoul(argv[5], NULL, 10);
        ds4_engine *we = NULL;
        if (ds4_engine_open(&we, &wopt)) return 2;
        const char *lim_env = getenv("DS4_TEST_ERGO_MAX_WORKER_BYTES");
        if (lim_env && lim_env[0]) {
            const uint64_t lim = strtoull(lim_env, NULL, 10);
            const uint64_t got = ds4_engine_planned_bytes(we, 32);
            if (!(got < lim)) {
                fprintf(stderr, "TP worker rank %u planned bytes %llu not < leader %llu\n",
                        wopt.tp.rank, (unsigned long long)got, (unsigned long long)lim);
                ds4_engine_close(we);
                return 3;
            }
        }
        const int rc = ds4_tp_worker_run(we, &wopt.tp);
        ds4_engine_close(we);
        return rc;
    }
    char model_path[] = "/tmp/ds4-ergo-sess-model-XXXXXX";
    int fd = mkstemp(model_path);
    if (fd < 0) return 1;
    close(fd);

    int vocab = 0;
    if (!ergo_fix_write_gguf(model_path, &vocab)) {
        unlink(model_path);
        return 1;
    }

    ds4_engine *inspect = NULL;
    ds4_engine_options iopt = { .model_path = model_path, .backend = DS4_BACKEND_CPU };
    ds4_tokens toks = {0};
    if (ds4_engine_open(&inspect, &iopt)) {
        unlink(model_path);
        return 1;
    }
    ds4_tokenize_text(inspect, "ab ab xyz!? hello world ab xyz!? hello world ab ab", &toks);
    ds4_engine_close(inspect);
    if (toks.len < 20) {
        fprintf(stderr, "expected >= 20 tokens, got %d\n", toks.len);
        ds4_tokens_free(&toks);
        unlink(model_path);
        return 1;
    }
    toks.len = 20;

    ref_gguf rg;
    ref_gguf_load(&rg, model_path);
    float *ref = calloc((size_t)toks.len * (size_t)vocab, sizeof(float));
    if (!ref) abort();
    ref_forward(&rg, toks.v, toks.len, vocab, ref);
    ref_gguf_free(&rg);

    uint64_t tp_off_bytes = 0, tp_split_bytes = 0, tp_n3_off_bytes = 0, tp_n3_split_bytes = 0;
    int ok = check_single_resident_and_batch(model_path, &toks, ref, vocab, 2) &&
             check_batch_fast16(model_path, &toks, ref, vocab) &&
             check_batch_b8_opt_and_rollback(model_path, &toks, ref, vocab) &&
             check_ssd_streaming_and_retry(model_path, &toks, ref, vocab) &&
             check_coprefill(model_path, &toks, ref, vocab) &&
             check_pipeline(model_path, &toks, ref, vocab, 2) &&
             check_pipeline(model_path, &toks, ref, vocab, 3) &&
             check_tp(model_path, &toks, ref, vocab, 2, "5,3", 0, 0, 0, &tp_off_bytes) &&
             check_tp(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, &tp_split_bytes) &&
             tp_split_bytes < tp_off_bytes &&
             check_tp(model_path, &toks, ref, vocab, 3, "4,2,2", 0, 0, 0, &tp_n3_off_bytes) &&
             check_tp(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, &tp_n3_split_bytes) &&
             tp_n3_split_bytes < tp_n3_off_bytes &&
             check_tp(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 1, NULL) &&
             check_tp(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 1, NULL) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 4, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 8, 0) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 10, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 1, 10, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 10, 0) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 0, 0, 0, 0, 4, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 0, 0, 1, 10, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 1, 0, 4, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 1, 4, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 1, 10, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 0, 16, 0) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 1, 0, 16, 0) &&
             check_tp_batch(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 1, 16, 1) &&
             check_tp_batch(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 1, 0, 16, 0) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 0, 0, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 0, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 1, 0, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 19u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 0, 0, 20u, 0, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 0, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 0, 1, 0, 20u, 0, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 0, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 0, 0, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 20u, 0, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 19u, 0, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 19u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 3, "4,2,2", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 3, "4,2,2", 0, 0, 0, 20u, 1, 1, 18, NULL) &&
             check_dspark_all(model_path, &toks, vocab) &&
             check_mxfp4_all(&toks, vocab) &&
             check_q8_dense_all(&toks, vocab);
    if (ok) {
        setenv("DS4_ERGO_MOE_GROUPED_NAX", "0", 1);
        ok = check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 1, 0, 20u, 1, 1, 18, NULL) &&
             check_tp_ex(model_path, &toks, ref, vocab, 2, "5,3", 1, 0, 0, 20u, 0, 1, 18, NULL);
        unsetenv("DS4_ERGO_MOE_GROUPED_NAX");
    }
    if (tp_off_bytes && tp_split_bytes >= tp_off_bytes)
        fprintf(stderr, "TP N=2 attn+ffn split bytes %llu not < unsplit %llu\n",
                (unsigned long long)tp_split_bytes, (unsigned long long)tp_off_bytes);
    if (tp_n3_off_bytes && tp_n3_split_bytes >= tp_n3_off_bytes)
        fprintf(stderr, "TP N=3 attn+ffn split bytes %llu not < unsplit %llu\n",
                (unsigned long long)tp_n3_split_bytes, (unsigned long long)tp_n3_off_bytes);

    free(ref);
    ds4_tokens_free(&toks);
    unlink(model_path);
    return !ok;
}
