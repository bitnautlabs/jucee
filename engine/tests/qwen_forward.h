#ifndef QWEN_FORWARD_H
#define QWEN_FORWARD_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIDDEN   1024
#define LAYERS   24
#define NH       8
#define NKV      2
#define HD       256
#define NVH      16
#define KHD      128
#define VHD      128
#define CDIM     6144
#define CK       4
#define INTER    3584
#define VOCAB    248320
#define MAXT     64

typedef struct {
    uint8_t *buf;
    uint64_t size;
    uint64_t data_base;
    int nt;
    struct { char name[256]; uint32_t type; uint64_t off; uint64_t ne; } *t;
} gguf;

static uint64_t qf_rd_u64(const uint8_t *p){ return ((uint64_t)p[0])|((uint64_t)p[1]<<8)|((uint64_t)p[2]<<16)|((uint64_t)p[3]<<24)|((uint64_t)p[4]<<32)|((uint64_t)p[5]<<40)|((uint64_t)p[6]<<48)|((uint64_t)p[7]<<56); }
static uint32_t qf_rd_u32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }

static int gguf_load(gguf *g, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return 0; }
    g->buf = buf; g->size = (uint64_t)sz;
    const uint8_t *p = buf + 4;
    uint32_t version = qf_rd_u32(p); p += 4;
    (void)version;
    uint64_t nt = qf_rd_u64(p); p += 8;
    uint64_t nmeta = qf_rd_u64(p); p += 8;
    for (uint64_t i = 0; i < nmeta; i++) {
        uint64_t klen = qf_rd_u64(p); p += 8 + klen;
        uint32_t vtype = qf_rd_u32(p); p += 4;
        if (vtype == 8) { uint64_t slen = qf_rd_u64(p); p += 8 + slen; }
        else if (vtype == 0) { p += 1; }
        else if (vtype == 1) { uint64_t n = qf_rd_u64(p); p += 8 + n; }
        else if (vtype == 4 || vtype == 6) { p += 4; }
        else if (vtype == 7) { p += 1; }
        else if (vtype == 10) { p += 8; }
        else if (vtype == 9) {
            uint32_t et = qf_rd_u32(p); p += 4;
            uint64_t cnt = qf_rd_u64(p); p += 8;
            for (uint64_t j = 0; j < cnt; j++) {
                if (et == 8) { uint64_t slen = qf_rd_u64(p); p += 8 + slen; }
                else if (et == 4 || et == 6 || et == 0) { p += 4; }
                else if (et == 7) { p += 1; }
                else if (et == 10) { p += 8; }
                else { p += 4; }
            }
        }
        else { return 0; }
    }
    g->nt = (int)nt;
    g->t = calloc(nt ? (size_t)nt : 1, sizeof(*g->t));
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nlen = qf_rd_u64(p); p += 8;
        memcpy(g->t[i].name, p, nlen < sizeof(g->t[i].name)-1 ? nlen : sizeof(g->t[i].name)-1);
        g->t[i].name[nlen < sizeof(g->t[i].name)-1 ? nlen : sizeof(g->t[i].name)-1] = 0;
        p += nlen;
        uint32_t nd = qf_rd_u32(p); p += 4;
        uint64_t ne = 1;
        for (uint32_t j = 0; j < nd && j < 8; j++) { uint64_t d = qf_rd_u64(p); p += 8; ne *= d; }
        uint32_t tt = qf_rd_u32(p); p += 4;
        uint64_t off = qf_rd_u64(p); p += 8;
        g->t[i].type = tt; g->t[i].off = off; g->t[i].ne = ne;
    }
    uint64_t hdr_end = (uint64_t)(p - buf);
    g->data_base = (hdr_end + 31) / 32 * 32;
    return 1;
}

static uint64_t qf_tensor(const gguf *g, const char *name, uint32_t *type, uint64_t *off) {
    for (int i = 0; i < g->nt; i++) if (!strcmp(g->t[i].name, name)) { if (type) *type = g->t[i].type; if (off) *off = g->t[i].off; return g->t[i].ne; }
    if (type) *type = 0; if (off) *off = 0; return 0;
}

static const uint8_t *qf_tdat(const gguf *g, const char *name) {
    uint64_t off; uint32_t type;
    uint64_t ne = qf_tensor(g, name, &type, &off);
    (void)ne; (void)type;
    if (!off) return NULL;
    return g->buf + g->data_base + off;
}

static inline float qf_b2f(const uint8_t *p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    uint32_t f32 = (uint32_t)u << 16;
    float out; memcpy(&out, &f32, 4); return out;
}

static void qf_load_f(const gguf *g, const char *name, float *out) {
    uint64_t off; uint32_t type;
    uint64_t ne = qf_tensor(g, name, &type, &off);
    const uint8_t *p = g->buf + g->data_base + off;
    if (type == 30) { for (uint64_t i = 0; i < ne; i++) out[i] = qf_b2f(p + 2*i); }
    else if (type == 0) { for (uint64_t i = 0; i < ne; i++) { memcpy(&out[i], p + 4*i, 4); } }
    else { for (uint64_t i = 0; i < ne; i++) out[i] = 0.f; }
}

static inline float qf_sigmoid(float x){ return 1.0f / (1.0f + expf(-x)); }
static inline float qf_silu(float x){ return x * qf_sigmoid(x); }

static void qf_rms_norm_1p(float *x, const float *w, int n, float eps) {
    float ss = 0.f; for (int i=0;i<n;i++) ss += x[i]*x[i];
    float inv = 1.0f / sqrtf(ss/(float)n + eps);
    for (int i=0;i<n;i++) x[i] = x[i]*inv*(1.0f + w[i]);
}
static void qf_rms_norm_plain(float *x, const float *w, int n, float eps) {
    float ss = 0.f; for (int i=0;i<n;i++) ss += x[i]*x[i];
    float inv = 1.0f / sqrtf(ss/(float)n + eps);
    for (int i=0;i<n;i++) x[i] = x[i]*inv*w[i];
}
static void qf_l2norm(float *x, int n) {
    float ss = 0.f; for (int i=0;i<n;i++) ss += x[i]*x[i];
    float inv = 1.0f / sqrtf(ss + 1e-6f);
    for (int i=0;i<n;i++) x[i] = x[i]*inv;
}
static void qf_matmul(const float *y, const float *w, float *out, int M, int K, int N) {
    for (int m=0;m<M;m++) for (int n=0;n<N;n++) {
        float acc=0.f; const float *yp=y+m*K;
        for (int k=0;k<K;k++) acc += yp[k]*w[k*N+n];
        out[m*N+n]=acc;
    }
}

typedef struct {
    float **gdn_state;
    float **layer_scores;
    float *final_hidden;
} qwen_out;

static int qwen_forward(const gguf *g, const int *ids, int T, int want_scores,
                        int capture_nkeys, qwen_out *out) {
    if (T < 1 || T > MAXT) return 0;
    if (capture_nkeys < 0 || capture_nkeys > T) capture_nkeys = T;
    memset(out, 0, sizeof(*out));
    out->gdn_state = calloc(LAYERS, sizeof(float*));
    out->layer_scores = calloc(LAYERS, sizeof(float*));

    float *emb = malloc((size_t)HIDDEN*VOCAB*sizeof(float));
    float *in_norm = malloc(HIDDEN*sizeof(float));
    float *out_norm = malloc(HIDDEN*sizeof(float));
    qf_load_f(g, "token_embd.weight", emb);
    qf_load_f(g, "output_norm.weight", out_norm);

    int ROT = (int)(HD*0.25f);
    float *cos_tab = malloc((size_t)T*ROT*sizeof(float)), *sin_tab = malloc((size_t)T*ROT*sizeof(float));
    float *inv_freq = malloc((size_t)ROT*sizeof(float));
    { const float theta = 1e7f;
      for (int i=0;i<ROT/2;i++) inv_freq[i] = 1.0f/powf(theta, (2.0f*((float)i))/ROT);
      for (int t=0;t<T;t++) for (int i=0;i<ROT;i++){ float fr=inv_freq[i % (ROT/2)];
        cos_tab[t*ROT+i]=cosf((float)t*fr); sin_tab[t*ROT+i]=sinf((float)t*fr); } }

    float *x = malloc((size_t)T*HIDDEN*sizeof(float));
    for (int t=0;t<T;t++) for (int i=0;i<HIDDEN;i++) x[t*HIDDEN+i] = emb[i*VOCAB + ids[t]];

    float *pre = malloc((size_t)T*HIDDEN*sizeof(float));
    float *post = malloc((size_t)T*HIDDEN*sizeof(float));
    float *mix = malloc((size_t)T*CDIM*sizeof(float));
    float *mixc = malloc((size_t)T*CDIM*sizeof(float));
    float *q = malloc((size_t)T*NVH*KHD*sizeof(float));
    float *k = malloc((size_t)T*NVH*KHD*sizeof(float));
    float *v = malloc((size_t)T*NVH*VHD*sizeof(float));
    float *z = malloc((size_t)T*NVH*VHD*sizeof(float));
    float *outb = malloc((size_t)T*NVH*VHD*sizeof(float));
    float *core = malloc((size_t)T*NVH*VHD*sizeof(float));
    float *state = malloc((size_t)NVH*KHD*VHD*sizeof(float));
    float *aa = malloc((size_t)T*NVH*sizeof(float));
    float *bb = malloc((size_t)T*NVH*sizeof(float));
    float *bt = malloc((size_t)T*NVH*sizeof(float));
    float *gg = malloc((size_t)T*NVH*sizeof(float));
    float *gnorm = malloc(VHD*sizeof(float));
    float *gatew = malloc((size_t)INTER*HIDDEN*sizeof(float));
    float *upw   = malloc((size_t)INTER*HIDDEN*sizeof(float));
    float *downw= malloc((size_t)INTER*HIDDEN*sizeof(float));
    float *fnorm = malloc(HIDDEN*sizeof(float));

    for (int li=0; li<LAYERS; li++) {
        char tn[512];
        const uint8_t *p;

        snprintf(tn,sizeof tn,"blk.%d.attn_norm.weight",li);
        qf_load_f(g, tn, in_norm);
        for (int t=0;t<T;t++) { float *xp=x+t*HIDDEN; memcpy(pre+t*HIDDEN, xp, HIDDEN*sizeof(float)); qf_rms_norm_1p(xp, in_norm, HIDDEN, 1e-6f); }

        int is_attn = 0;
        snprintf(tn,sizeof tn,"blk.%d.attn_q.weight",li);
        p = qf_tdat(g, tn);
        if (p) is_attn = 1;

        if (!is_attn) {
            float *wq = malloc((size_t)CDIM*HIDDEN*sizeof(float));
            float *wz = malloc((size_t)NVH*VHD*HIDDEN*sizeof(float));
            float *wa = malloc((size_t)NVH*HIDDEN*sizeof(float));
            float *wb = malloc((size_t)NVH*HIDDEN*sizeof(float));
            float *wal= malloc((size_t)NVH*sizeof(float));
            float *wdt= malloc((size_t)NVH*sizeof(float));
            float *wcv= malloc((size_t)CK*CDIM*sizeof(float));
            float *wo = malloc((size_t)NVH*VHD*HIDDEN*sizeof(float));
            float *wgn= malloc(VHD*sizeof(float));
            snprintf(tn,sizeof tn,"blk.%d.gdn_in_proj_qkv.weight",li); qf_load_f(g, tn, wq);
            snprintf(tn,sizeof tn,"blk.%d.gdn_in_proj_z.weight",li);   qf_load_f(g, tn, wz);
            snprintf(tn,sizeof tn,"blk.%d.gdn_in_proj_a.weight",li);   qf_load_f(g, tn, wa);
            snprintf(tn,sizeof tn,"blk.%d.gdn_in_proj_b.weight",li);   qf_load_f(g, tn, wb);
            snprintf(tn,sizeof tn,"blk.%d.gdn_a_log.weight",li);       qf_load_f(g, tn, wal);
            snprintf(tn,sizeof tn,"blk.%d.gdn_dt_bias.weight",li);     qf_load_f(g, tn, wdt);
            snprintf(tn,sizeof tn,"blk.%d.gdn_conv1d.weight",li);      qf_load_f(g, tn, wcv);
            snprintf(tn,sizeof tn,"blk.%d.gdn_output.weight",li);      qf_load_f(g, tn, wo);
            snprintf(tn,sizeof tn,"blk.%d.gdn_norm.weight",li);        qf_load_f(g, tn, wgn);

            qf_matmul(x, wq, mix, T, HIDDEN, CDIM);
            for (int t=0;t<T;t++) for (int o=0;o<CDIM;o++) {
                float acc=0.f;
                for (int kk=0;kk<CK;kk++){ int tt=t-kk; if (tt>=0) acc += wcv[(CK-1-kk)*CDIM+o]*mix[tt*CDIM+o]; }
                mixc[t*CDIM+o]=acc;
            }
            for (int t=0;t<T;t++) for (int h=0;h<NVH;h++) {
                const float *mr = mixc + t*CDIM;
                for (int d=0;d<KHD;d++){ q[(t*NVH+h)*KHD+d]=mr[h*KHD+d]; k[(t*NVH+h)*KHD+d]=mr[(NVH*KHD)+(h*KHD)+d]; }
                for (int d=0;d<VHD;d++) v[(t*NVH+h)*VHD+d]=mr[2*NVH*KHD + h*KHD + d];
            }
            qf_matmul(x, wz, z, T, HIDDEN, NVH*VHD);
            qf_matmul(x, wa, aa, T, HIDDEN, NVH);
            qf_matmul(x, wb, bb, T, HIDDEN, NVH);
            for (int t=0;t<T;t++) for (int h=0;h<NVH;h++) {
                float a_ = aa[t*NVH+h] + wdt[h];
                bt[t*NVH+h] = qf_sigmoid(bb[t*NVH+h]);
                gg[t*NVH+h] = -expf(wal[h]) * log1pf(expf(a_));
            }
            for (int t=0;t<T;t++) for (int h=0;h<NVH;h++) {
                qf_l2norm(q+(t*NVH+h)*KHD, KHD);
                qf_l2norm(k+(t*NVH+h)*KHD, KHD);
                float s = 1.0f/sqrtf((float)KHD);
                for (int d=0;d<KHD;d++) q[(t*NVH+h)*KHD+d]*=s;
            }
            memset(state,0,(size_t)NVH*KHD*VHD*sizeof(float));
            memset(outb,0,(size_t)T*NVH*VHD*sizeof(float));
            for (int t=0;t<T;t++) {
                for (int h=0;h<NVH;h++) {
                    const float *qt=q+(t*NVH+h)*KHD;
                    const float *kt=k+(t*NVH+h)*KHD;
                    const float *vt=v+(t*NVH+h)*VHD;
                    float *st=state+(h*KHD)*VHD;
                    float gd=gg[t*NVH+h], bd=bt[t*NVH+h];
                    float kvmem[VHD]; float delta[KHD*VHD];
                    for (int k=0;k<KHD;k++) for (int v=0;v<VHD;v++) st[k*VHD+v]*=expf(gd);
                    for (int v=0;v<VHD;v++){ float s=0.f; for(int k=0;k<KHD;k++) s+=st[k*VHD+v]*kt[k]; kvmem[v]=s; }
                    for (int k=0;k<KHD;k++) for (int v=0;v<VHD;v++) delta[k*VHD+v]=(vt[v]-kvmem[v])*bd;
                    for (int k=0;k<KHD;k++) for (int v=0;v<VHD;v++) st[k*VHD+v]+=kt[k]*delta[k*VHD+v];
                    float *ot=outb+(t*NVH+h)*VHD;
                    for (int d=0;d<VHD;d++){ float s=0.f; for(int k=0;k<KHD;k++) s+=st[k*VHD+d]*qt[k]; ot[d]=s; }
                }
            }
            for (int t=0;t<T;t++) for (int h=0;h<NVH;h++) {
                float *cr=core+(t*NVH+h)*VHD;
                for (int d=0;d<VHD;d++) cr[d]=outb[(t*NVH+h)*VHD+d];
                qf_rms_norm_plain(cr, wgn, VHD, 1e-6f);
                for (int d=0;d<VHD;d++) cr[d]*=qf_silu(z[(t*NVH+h)*VHD+d]);
            }
            qf_matmul(core, wo, x, T, NVH*VHD, HIDDEN);
            for (int t=0;t<T;t++) for (int i=0;i<HIDDEN;i++) x[t*HIDDEN+i] += pre[t*HIDDEN+i];

            out->gdn_state[li] = malloc((size_t)NVH*KHD*VHD*sizeof(float));
            memcpy(out->gdn_state[li], state, (size_t)NVH*KHD*VHD*sizeof(float));

            free(wq);free(wz);free(wa);free(wb);free(wal);free(wdt);free(wcv);free(wo);free(wgn);
        } else {
            float *wq, *wk, *wv, *wo, *wgn_q, *wgn_k, *wg, *wn;
            wq=malloc((size_t)2*NH*HD*HIDDEN*sizeof(float));
            wk=malloc((size_t)NKV*HD*HIDDEN*sizeof(float));
            wv=malloc((size_t)NKV*HD*HIDDEN*sizeof(float));
            wo=malloc((size_t)NH*HD*HIDDEN*sizeof(float));
            wgn_q=malloc(HD*sizeof(float)); wgn_k=malloc(HD*sizeof(float));
            wg=malloc((size_t)NH*HD*sizeof(float)); wn=malloc(HIDDEN*sizeof(float));
            snprintf(tn,sizeof tn,"blk.%d.attn_q.weight",li); qf_load_f(g,tn,wq);
            snprintf(tn,sizeof tn,"blk.%d.attn_k.weight",li); qf_load_f(g,tn,wk);
            snprintf(tn,sizeof tn,"blk.%d.attn_v.weight",li); qf_load_f(g,tn,wv);
            snprintf(tn,sizeof tn,"blk.%d.attn_output.weight",li); qf_load_f(g,tn,wo);
            snprintf(tn,sizeof tn,"blk.%d.attn_q_norm.weight",li); qf_load_f(g,tn,wgn_q);
            snprintf(tn,sizeof tn,"blk.%d.attn_k_norm.weight",li); qf_load_f(g,tn,wgn_k);
            snprintf(tn,sizeof tn,"blk.%d.attn_norm.weight",li); qf_load_f(g,tn,wn);

            float *Q=malloc((size_t)T*NH*HD*sizeof(float));
            float *Kv=malloc((size_t)T*NKV*HD*sizeof(float));
            float *Vv=malloc((size_t)T*NKV*HD*sizeof(float));
            float *GATE=malloc((size_t)T*NH*HD*sizeof(float));
            float *qg=malloc((size_t)T*2*NH*HD*sizeof(float));
            qf_matmul(x,wq,qg,T,HIDDEN,2*NH*HD);
            for (int t=0;t<T;t++) for (int h=0;h<NH;h++) {
                memcpy(Q+(t*NH+h)*HD, qg+(t*NH+h)*2*HD, (size_t)HD*sizeof(float));
                memcpy(GATE+(t*NH+h)*HD, qg+(t*NH+h)*2*HD+HD, (size_t)HD*sizeof(float));
            }
            qf_matmul(x,wk,Kv,T,HIDDEN,NKV*HD);
            qf_matmul(x,wv,Vv,T,HIDDEN,NKV*HD);
            for (int t=0;t<T;t++) for (int h=0;h<NH;h++) {
                float *qq=Q+(t*NH+h)*HD; qf_rms_norm_1p(qq,wgn_q,HD,1e-6f);
            }
            for (int t=0;t<T;t++) for (int h=0;h<NKV;h++) {
                float *kk=Kv+(t*NKV+h)*HD; qf_rms_norm_1p(kk,wgn_k,HD,1e-6f);
            }
            for (int t=0;t<T;t++) for (int h=0;h<NH;h++) {
                float *qq=Q+(t*NH+h)*HD;
                for (int d=0;d<ROT/2;d++) {
                    float c=cos_tab[t*ROT+d], s=sin_tab[t*ROT+d];
                    float x0=qq[d], x1=qq[d+ROT/2];
                    qq[d]      = x0*c + (-x1)*s;
                    qq[d+ROT/2]= x1*c + x0*s;
                }
            }
            for (int t=0;t<T;t++) for (int h=0;h<NKV;h++) {
                float *kk=Kv+(t*NKV+h)*HD;
                for (int d=0;d<ROT/2;d++) {
                    float c=cos_tab[t*ROT+d], s=sin_tab[t*ROT+d];
                    float x0=kk[d], x1=kk[d+ROT/2];
                    kk[d]      = x0*c + (-x1)*s;
                    kk[d+ROT/2]= x1*c + x0*s;
                }
            }
            float scale = 1.0f/sqrtf((float)HD);
            if (want_scores) {
                out->layer_scores[li] = malloc((size_t)capture_nkeys*sizeof(float));
                for (int kp=0;kp<capture_nkeys;kp++) {
                    float mx=-1e30f;
                    for (int h=0;h<NH;h++) {
                        const float *qq=Q+((T-1)*NH+h)*HD;
                        const float *kk=Kv+(kp*NKV + (h/(NH/NKV)))*HD;
                        float acc=0.f; for(int d=0;d<HD;d++) acc+=qq[d]*kk[d];
                        float smax=-1e30f; for(int k2=0;k2<T;k2++){ const float*kk2=Kv+(k2*NKV + (h/(NH/NKV)))*HD; float a2=0.f; for(int d=0;d<HD;d++)a2+=qq[d]*kk2[d]; float s2=a2*scale; if(s2>smax)smax=s2; }
                        float den=0.f; for(int k2=0;k2<T;k2++){ const float*kk2=Kv+(k2*NKV + (h/(NH/NKV)))*HD; float a2=0.f; for(int d=0;d<HD;d++)a2+=qq[d]*kk2[d]; den+=expf(a2*scale-smax); }
                        float p=expf(acc*scale-smax)/den;
                        if(p>mx) mx=p;
                    }
                    out->layer_scores[li][kp]=mx;
                }
            }
            float *attn_out=malloc((size_t)T*NH*HD*sizeof(float));
            for (int t=0;t<T;t++) for (int h=0;h<NH;h++) {
                float *ao=attn_out+(t*NH+h)*HD;
                float mx=-1e30f; for(int t2=0;t2<=t;t2++){ float acc=0.f; const float*qq=Q+(t*NH+h)*HD; const float*kk=Kv+(t2*NKV + (h/(NH/NKV)))*HD; for(int d=0;d<HD;d++)acc+=qq[d]*kk[d]; float s=acc*scale; if(s>mx)mx=s; }
                float sum=0.f;
                for (int t2=0;t2<=t;t2++){ float acc=0.f; const float*qq=Q+(t*NH+h)*HD; const float*kk=Kv+(t2*NKV + (h/(NH/NKV)))*HD; for(int d=0;d<HD;d++)acc+=qq[d]*kk[d]; float e=expf(acc*scale-mx); sum+=e; }
                for (int d=0;d<HD;d++){ float o=0.f; for(int t2=0;t2<=t;t2++){ float acc=0.f; const float*qq=Q+(t*NH+h)*HD; const float*kk=Kv+(t2*NKV + (h/(NH/NKV)))*HD; for(int dd=0;dd<HD;dd++)acc+=qq[dd]*kk[dd]; float e=expf(acc*scale-mx)/sum; o+=e*Vv[(t2*NKV + (h/(NH/NKV)))*HD+d];} ao[d]=o*qf_sigmoid(GATE[(t*NH+h)*HD+d]); }
            }
            qf_matmul(attn_out, wo, x, T, NH*HD, HIDDEN);
            for (int t=0;t<T;t++) for (int i=0;i<HIDDEN;i++) x[t*HIDDEN+i] += pre[t*HIDDEN+i];
            free(wq);free(wk);free(wv);free(wo);free(wgn_q);free(wgn_k);free(wg);free(wn);
            free(Q);free(Kv);free(Vv);free(attn_out);
        }

        snprintf(tn,sizeof tn,"blk.%d.ffn_norm.weight",li); qf_load_f(g,tn,fnorm);
        for (int t=0;t<T;t++){ float *xp=x+t*HIDDEN; memcpy(post+t*HIDDEN,xp,HIDDEN*sizeof(float)); qf_rms_norm_1p(xp,fnorm,HIDDEN,1e-6f); }
        snprintf(tn,sizeof tn,"blk.%d.ffn_gate.weight",li); qf_load_f(g,tn,gatew);
        snprintf(tn,sizeof tn,"blk.%d.ffn_up.weight",li);   qf_load_f(g,tn,upw);
        snprintf(tn,sizeof tn,"blk.%d.ffn_down.weight",li); qf_load_f(g,tn,downw);
        float *gout=malloc((size_t)T*INTER*sizeof(float));
        float *uout=malloc((size_t)T*INTER*sizeof(float));
        float *dout=malloc((size_t)T*HIDDEN*sizeof(float));
        qf_matmul(x,gatew,gout,T,HIDDEN,INTER);
        qf_matmul(x,upw,uout,T,HIDDEN,INTER);
        for (int t=0;t<T;t++) for(int i=0;i<INTER;i++) gout[t*INTER+i]=qf_silu(gout[t*INTER+i])*uout[t*INTER+i];
        qf_matmul(gout,downw,dout,T,INTER,HIDDEN);
        for (int t=0;t<T;t++) for(int i=0;i<HIDDEN;i++) x[t*HIDDEN+i]=post[t*HIDDEN+i]+dout[t*HIDDEN+i];
        free(gout);free(uout);free(dout);
    }

    for (int t=0;t<T;t++){ float *xp=x+t*HIDDEN; memcpy(pre,xp,HIDDEN*sizeof(float)); qf_rms_norm_1p(pre,out_norm,HIDDEN,1e-6f); memcpy(xp,pre,HIDDEN*sizeof(float)); }

    out->final_hidden = malloc((size_t)T*HIDDEN*sizeof(float));
    memcpy(out->final_hidden, x, (size_t)T*HIDDEN*sizeof(float));

    free(emb);free(in_norm);free(out_norm);
    free(cos_tab);free(sin_tab);free(inv_freq);
    free(x);free(pre);free(post);free(mix);free(mixc);
    free(q);free(k);free(v);free(z);free(outb);free(core);free(state);
    free(aa);free(bb);free(bt);free(gg);free(gnorm);
    free(gatew);free(upw);free(downw);free(fnorm);
    return 1;
}

static void qwen_out_free(qwen_out *out) {
    for (int li=0;li<LAYERS;li++) {
        if (out->gdn_state && out->gdn_state[li]) free(out->gdn_state[li]);
        if (out->layer_scores && out->layer_scores[li]) free(out->layer_scores[li]);
    }
    free(out->gdn_state);
    free(out->layer_scores);
    free(out->final_hidden);
}

#endif
