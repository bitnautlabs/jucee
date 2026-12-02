#ifndef DS4_TESTS_MUSE_REF_H
#define DS4_TESTS_MUSE_REF_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_latent;
    uint32_t n_ff;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t n_vocab;
    uint32_t window;
    double eps_norm;
    double eps_post;
    double rope_theta;
    double logit_scale;
    double softcap;
    double route_floor;
} muse_ref_shape;

typedef struct {
    bool sliding;
    const double *attn_norm;
    const double *wq;
    const double *wk;
    const double *wv;
    const double *wgate;
    const double *q_norm;
    const double *k_norm;
    const double *wo;
    const double *alpha_attn;
    const double *beta_attn;
    const double *ffn_norm;
    const double *router;
    const double *router_bias;
    const double *latent_down;
    const double *pre_exp_norm;
    const double *gate;
    const double *up;
    const double *down;
    const double *post_exp_norm;
    const double *latent_up;
    const double *post_ffw_norm;
    const double *alpha_ffn;
    const double *beta_ffn;
} muse_ref_layer;

typedef struct {
    const float *logits_in;
    double *a;
    double *q;
    double *k;
    double *v;
    double *g;
    double *heads;
    double *o_gated;
    double *o;
    double *h;
    double *f;
    double *scores;
    int32_t *selected;
    double *weights;
    double *l;
    double *y;
    double *m;
    double *u;
} muse_ref_trace;

static inline double muse_ref_sigmoid(double x) {
    return x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}

static inline double muse_ref_silu(double x) { return x * muse_ref_sigmoid(x); }

static inline double muse_ref_inv_rms(const double *x, uint32_t n, double eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    return 1.0 / sqrt(ss / (double)n + eps);
}

static inline void muse_ref_rms_norm(double *out, const double *x, const double *w, uint32_t n, double eps) {
    const double inv = muse_ref_inv_rms(x, n, eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0);
}

static inline void muse_ref_scale_rms_norm(double *out, const double *x, const double *w, uint32_t n, double eps) {
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * w[i];
    const double inv = muse_ref_inv_rms(out, n, eps);
    for (uint32_t i = 0; i < n; i++) out[i] *= inv;
}

static inline void muse_ref_matmul(double *y, const double *x, const double *W, uint32_t T, uint32_t in, uint32_t out) {
    for (uint32_t t = 0; t < T; t++) {
        const double *xt = x + (size_t)t * in;
        double *yt = y + (size_t)t * out;
        for (uint32_t o = 0; o < out; o++) {
            const double *w = W + (size_t)o * in;
            double acc = 0.0;
            for (uint32_t i = 0; i < in; i++) acc += xt[i] * w[i];
            yt[o] = acc;
        }
    }
}

static inline void muse_ref_rope_head(double *v, uint32_t head_dim, uint32_t pos, double theta) {
    for (uint32_t i = 0; i + 1 < head_dim; i += 2) {
        const double freq = pow(theta, -(double)i / (double)head_dim);
        const double ang = (double)pos * freq;
        const double c = cos(ang), s = sin(ang);
        const double x0 = v[i], x1 = v[i + 1];
        v[i] = x0 * c - x1 * s;
        v[i + 1] = x0 * s + x1 * c;
    }
}

static inline void muse_ref_route(const muse_ref_shape *s, const double *logits, const double *bias,
                                  double *scores, int32_t *selected, double *weights) {
    const uint32_t E = s->n_expert, K = s->n_used;
    for (uint32_t e = 0; e < E; e++) scores[e] = muse_ref_sigmoid(logits[e]);
    bool *taken = (bool *)calloc(E, sizeof(bool));
    double sum = 0.0;
    for (uint32_t k = 0; k < K; k++) {
        int32_t best = -1;
        double best_v = -INFINITY;
        for (uint32_t e = 0; e < E; e++) {
            if (taken[e]) continue;
            const double v = scores[e] + bias[e];
            if (v > best_v) { best_v = v; best = (int32_t)e; }
        }
        taken[best] = true;
        selected[k] = best;
        weights[k] = scores[best];
        sum += scores[best];
    }
    free(taken);
    if (sum < s->route_floor) sum = s->route_floor;
    for (uint32_t k = 0; k < K; k++) weights[k] /= sum;
}

static inline void muse_ref_layer_forward(const muse_ref_shape *s, const muse_ref_layer *L, uint32_t pos0, uint32_t T,
                                          const double *x_in, double *K, double *V, double *x_out,
                                          muse_ref_trace *tr) {
    const uint32_t E = s->n_embd, H = s->n_head, HK = s->n_head_kv, D = s->head_dim;
    const uint32_t QD = H * D, KD = HK * D, LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, KU = s->n_used;
    const uint32_t group = H / HK;
    double *a = (double *)malloc((size_t)T * E * sizeof(double));
    double *q = (double *)malloc((size_t)T * QD * sizeof(double));
    double *k = (double *)malloc((size_t)T * KD * sizeof(double));
    double *v = (double *)malloc((size_t)T * KD * sizeof(double));
    double *g = (double *)malloc((size_t)T * QD * sizeof(double));
    double *heads = (double *)malloc((size_t)T * QD * sizeof(double));
    double *o = (double *)malloc((size_t)T * E * sizeof(double));
    double *h = (double *)malloc((size_t)T * E * sizeof(double));
    double *f = (double *)malloc((size_t)T * E * sizeof(double));
    double *tmp = (double *)malloc((size_t)(E > QD ? E : QD) * sizeof(double));

    for (uint32_t t = 0; t < T; t++) muse_ref_rms_norm(a + (size_t)t * E, x_in + (size_t)t * E, L->attn_norm, E, s->eps_norm);
    muse_ref_matmul(q, a, L->wq, T, E, QD);
    muse_ref_matmul(k, a, L->wk, T, E, KD);
    muse_ref_matmul(v, a, L->wv, T, E, KD);
    muse_ref_matmul(g, a, L->wgate, T, E, QD);
    if (tr && tr->a) memcpy(tr->a, a, (size_t)T * E * sizeof(double));
    if (tr && tr->g) memcpy(tr->g, g, (size_t)T * QD * sizeof(double));

    for (uint32_t t = 0; t < T; t++) {
        const uint32_t pos = pos0 + t;
        for (uint32_t hh = 0; hh < H; hh++) {
            double *qh = q + (size_t)t * QD + (size_t)hh * D;
            muse_ref_rms_norm(tmp, qh, L->q_norm, D, s->eps_norm);
            memcpy(qh, tmp, D * sizeof(double));
            if (L->sliding) muse_ref_rope_head(qh, D, pos, s->rope_theta);
        }
        for (uint32_t kh = 0; kh < HK; kh++) {
            double *kk = k + (size_t)t * KD + (size_t)kh * D;
            muse_ref_rms_norm(tmp, kk, L->k_norm, D, s->eps_norm);
            memcpy(kk, tmp, D * sizeof(double));
            if (L->sliding) muse_ref_rope_head(kk, D, pos, s->rope_theta);
            memcpy(K + ((size_t)pos * HK + kh) * D, kk, D * sizeof(double));
            memcpy(V + ((size_t)pos * HK + kh) * D, v + (size_t)t * KD + (size_t)kh * D, D * sizeof(double));
        }
    }
    if (tr && tr->q) memcpy(tr->q, q, (size_t)T * QD * sizeof(double));
    if (tr && tr->k) memcpy(tr->k, k, (size_t)T * KD * sizeof(double));
    if (tr && tr->v) memcpy(tr->v, v, (size_t)T * KD * sizeof(double));

    {
        const double scale = 1.0 / sqrt((double)D);
        double *p = (double *)malloc((size_t)(pos0 + T) * sizeof(double));
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t pos = pos0 + t;
            const uint32_t lo = (L->sliding && pos + 1 > s->window) ? pos + 1 - s->window : 0;
            for (uint32_t hh = 0; hh < H; hh++) {
                const uint32_t kh = hh / group;
                const double *qh = q + (size_t)t * QD + (size_t)hh * D;
                double mx = -INFINITY;
                for (uint32_t j = lo; j <= pos; j++) {
                    const double *kj = K + ((size_t)j * HK + kh) * D;
                    double dot = 0.0;
                    for (uint32_t i = 0; i < D; i++) dot += qh[i] * kj[i];
                    p[j] = dot * scale;
                    if (p[j] > mx) mx = p[j];
                }
                double sum = 0.0;
                for (uint32_t j = lo; j <= pos; j++) { p[j] = exp(p[j] - mx); sum += p[j]; }
                double *oh = heads + (size_t)t * QD + (size_t)hh * D;
                for (uint32_t i = 0; i < D; i++) oh[i] = 0.0;
                for (uint32_t j = lo; j <= pos; j++) {
                    const double *vj = V + ((size_t)j * HK + kh) * D;
                    const double w = p[j] / sum;
                    for (uint32_t i = 0; i < D; i++) oh[i] += w * vj[i];
                }
            }
        }
        free(p);
    }
    if (tr && tr->heads) memcpy(tr->heads, heads, (size_t)T * QD * sizeof(double));

    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t hh = 0; hh < H; hh++) {
            double *oh = heads + (size_t)t * QD + (size_t)hh * D;
            const double *gh = g + (size_t)t * QD + (size_t)hh * D;
            muse_ref_rms_norm(tmp, oh, NULL, D, s->eps_norm);
            for (uint32_t i = 0; i < D; i++) oh[i] = tmp[i] * muse_ref_sigmoid(gh[i]);
        }
    }
    if (tr && tr->o_gated) memcpy(tr->o_gated, heads, (size_t)T * QD * sizeof(double));
    muse_ref_matmul(o, heads, L->wo, T, QD, E);
    if (tr && tr->o) memcpy(tr->o, o, (size_t)T * E * sizeof(double));

    for (uint32_t t = 0; t < T; t++) {
        muse_ref_rms_norm(tmp, o + (size_t)t * E, NULL, E, s->eps_post);
        for (uint32_t i = 0; i < E; i++)
            h[(size_t)t * E + i] = L->alpha_attn[i] * x_in[(size_t)t * E + i] + L->beta_attn[i] * tmp[i];
    }
    if (tr && tr->h) memcpy(tr->h, h, (size_t)T * E * sizeof(double));

    for (uint32_t t = 0; t < T; t++) muse_ref_rms_norm(f + (size_t)t * E, h + (size_t)t * E, L->ffn_norm, E, s->eps_norm);
    if (tr && tr->f) memcpy(tr->f, f, (size_t)T * E * sizeof(double));
    double *logits = (double *)malloc((size_t)T * NE * sizeof(double));
    double *scores = (double *)malloc((size_t)T * NE * sizeof(double));
    int32_t *selected = (int32_t *)malloc((size_t)T * KU * sizeof(int32_t));
    double *weights = (double *)malloc((size_t)T * KU * sizeof(double));
    if (tr && tr->logits_in) {
        for (size_t i = 0; i < (size_t)T * NE; i++) logits[i] = tr->logits_in[i];
    } else {
        muse_ref_matmul(logits, f, L->router, T, E, NE);
    }
    for (uint32_t t = 0; t < T; t++)
        muse_ref_route(s, logits + (size_t)t * NE, L->router_bias, scores + (size_t)t * NE,
                       selected + (size_t)t * KU, weights + (size_t)t * KU);
    if (tr && tr->scores) memcpy(tr->scores, scores, (size_t)T * NE * sizeof(double));
    if (tr && tr->selected) memcpy(tr->selected, selected, (size_t)T * KU * sizeof(int32_t));
    if (tr && tr->weights) memcpy(tr->weights, weights, (size_t)T * KU * sizeof(double));

    double *l = (double *)malloc((size_t)T * LAT * sizeof(double));
    double *ld = (double *)malloc((size_t)T * LAT * sizeof(double));
    muse_ref_matmul(ld, f, L->latent_down, T, E, LAT);
    for (uint32_t t = 0; t < T; t++) muse_ref_rms_norm(l + (size_t)t * LAT, ld + (size_t)t * LAT, L->pre_exp_norm, LAT, s->eps_norm);
    if (tr && tr->l) memcpy(tr->l, l, (size_t)T * LAT * sizeof(double));

    double *m = (double *)calloc((size_t)T * LAT, sizeof(double));
    double *gt = (double *)malloc(FF * sizeof(double));
    double *ut = (double *)malloc(FF * sizeof(double));
    double *ye = (double *)malloc(LAT * sizeof(double));
    double *yn = (double *)malloc(LAT * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t kslot = 0; kslot < KU; kslot++) {
            const int32_t e = selected[(size_t)t * KU + kslot];
            const double *Ge = L->gate + (size_t)e * FF * LAT;
            const double *Ue = L->up + (size_t)e * FF * LAT;
            const double *De = L->down + (size_t)e * LAT * FF;
            muse_ref_matmul(gt, l + (size_t)t * LAT, Ge, 1, LAT, FF);
            muse_ref_matmul(ut, l + (size_t)t * LAT, Ue, 1, LAT, FF);
            for (uint32_t i = 0; i < FF; i++) gt[i] = muse_ref_silu(gt[i]) * ut[i];
            muse_ref_matmul(ye, gt, De, 1, FF, LAT);
            if (tr && tr->y) memcpy(tr->y + ((size_t)t * KU + kslot) * LAT, ye, LAT * sizeof(double));
            muse_ref_scale_rms_norm(yn, ye, L->post_exp_norm, LAT, s->eps_post);
            const double w = weights[(size_t)t * KU + kslot];
            for (uint32_t i = 0; i < LAT; i++) m[(size_t)t * LAT + i] += w * yn[i];
        }
    }
    if (tr && tr->m) memcpy(tr->m, m, (size_t)T * LAT * sizeof(double));

    double *u = (double *)malloc((size_t)T * E * sizeof(double));
    muse_ref_matmul(u, m, L->latent_up, T, LAT, E);
    if (tr && tr->u) memcpy(tr->u, u, (size_t)T * E * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        muse_ref_scale_rms_norm(tmp, u + (size_t)t * E, L->post_ffw_norm, E, s->eps_post);
        for (uint32_t i = 0; i < E; i++)
            x_out[(size_t)t * E + i] = L->alpha_ffn[i] * h[(size_t)t * E + i] + L->beta_ffn[i] * tmp[i];
    }

    free(a); free(q); free(k); free(v); free(g); free(heads); free(o); free(h); free(f); free(tmp);
    free(logits); free(scores); free(selected); free(weights); free(l); free(ld); free(m);
    free(gt); free(ut); free(ye); free(yn); free(u);
}

static inline void muse_ref_embed(const muse_ref_shape *s, const double *row, double *x) {
    muse_ref_rms_norm(x, row, NULL, s->n_embd, s->eps_norm);
}

static inline void muse_ref_head(const muse_ref_shape *s, const double *x, const double *output_norm,
                                 const double *output, uint32_t T, double *logits) {
    const uint32_t E = s->n_embd, VV = s->n_vocab;
    double *xn = (double *)malloc((size_t)T * E * sizeof(double));
    for (uint32_t t = 0; t < T; t++) muse_ref_rms_norm(xn + (size_t)t * E, x + (size_t)t * E, output_norm, E, s->eps_norm);
    muse_ref_matmul(logits, xn, output, T, E, VV);
    for (size_t i = 0; i < (size_t)T * VV; i++)
        logits[i] = s->softcap * tanh(logits[i] * s->logit_scale / s->softcap);
    free(xn);
}

#endif
