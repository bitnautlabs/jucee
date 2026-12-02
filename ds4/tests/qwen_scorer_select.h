#ifndef QWEN_SCORER_SELECT_H
#define QWEN_SCORER_SELECT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXMSG 16
#define MAXCHUNK (MAXMSG*8)

typedef struct {
    int role;
    char *content;
    size_t target_start, target_end, select_start, select_end, draft_start, draft_end;
    int eligible;
    int *draft_token_indices;
    int n_draft_tokens;
} message;

typedef struct {
    int n_chunks, n_cand, kept_count, n_forced, n_merged;
    int *msg;
    int *tstart;
    int *tend;
    int *cstart;
    int *cend;
    float *score;
    int *forced;
    int *rank;
    size_t *merged_lo, *merged_hi;
    int *merged_count;
    char *compressed;
} qwen_sel_out;

static int scorer_select(const double *imp, const char *prompt,
                         size_t plen, const int *offsets,
                         const message *msgs, int n_msgs,
                         int n_struct, const int *struct_spans,
                         int pool, int chunk, float keep,
                         const char *delimiter, qwen_sel_out *out) {
    memset(out, 0, sizeof(*out));
    int pad = pool/2;
    float *kernel = malloc((size_t)pool*sizeof(float));
    for (int i=0;i<pool;i++) kernel[i] = 1.0f/(float)pool;

    out->msg = malloc(MAXCHUNK*sizeof(int));
    out->tstart = malloc(MAXCHUNK*sizeof(int));
    out->tend = malloc(MAXCHUNK*sizeof(int));
    out->cstart = malloc(MAXCHUNK*sizeof(int));
    out->cend = malloc(MAXCHUNK*sizeof(int));
    out->score = malloc(MAXCHUNK*sizeof(float));
    out->forced = malloc(MAXCHUNK*sizeof(int));
    out->rank = malloc(MAXCHUNK*sizeof(int));

    int n_chunks=0, n_cand=0, n_forced=0;
    for (int mi=0; mi<n_msgs; mi++) {
        if (!msgs[mi].eligible) continue;
        int ni = msgs[mi].n_draft_tokens;
        if (ni==0) continue;
        const int *indices = msgs[mi].draft_token_indices;
        float *lsc = malloc((size_t)(ni + 2*pad)*sizeof(float));
        for (int i=0;i<ni + 2*pad;i++) lsc[i] = 0.f;
        for (int i=0;i<ni;i++) lsc[pad + i] = (float)imp[indices[i]];
        float *sm = malloc((size_t)ni*sizeof(float));
        for (int i=0;i<ni;i++) {
            float acc=0.f;
            for (int j=0;j<pool;j++) acc += kernel[j]*lsc[i+j];
            sm[i]=acc;
        }
        size_t tstart = msgs[mi].select_start, tend = msgs[mi].select_end;
        size_t dstart = msgs[mi].draft_start;
        int mtarget_start = (int)msgs[mi].target_start;
        for (int lstart=0; lstart<ni; lstart+=chunk) {
            int lend = lstart+chunk < ni ? lstart+chunk : ni;
            int token_index = indices[lstart];
            int cstart, cend;
            if (lstart==0) cstart = (int)tstart;
            else cstart = mtarget_start + (offsets[2*token_index] > (int)dstart ? offsets[2*token_index] - (int)dstart : 0);
            if (lend==ni) cend = (int)tend;
            else { int nt2 = indices[lend]; cend = mtarget_start + (offsets[2*nt2] > (int)dstart ? offsets[2*nt2] - (int)dstart : 0); }
            if (cstart < (int)tstart) cstart = (int)tstart;
            if (cstart > (int)tend) cstart = (int)tend;
            if (cend < cstart) cend = cstart;
            if (cend > (int)tend) cend = (int)tend;
            int forced = 0;
            for (int si=0; si<n_struct; si++) {
                int s0 = struct_spans[2*si], s1 = struct_spans[2*si+1];
                if (cend > s0 && cstart < s1) { forced = 1; break; }
            }
            if (n_chunks >= MAXCHUNK) { free(lsc); free(sm); free(kernel); return 0; }
            out->msg[n_chunks]=mi;
            out->tstart[n_chunks]=token_index;
            out->tend[n_chunks]=indices[lend-1]+1;
            out->cstart[n_chunks]=cstart; out->cend[n_chunks]=cend;
            float sc=0.f; for (int i=lstart;i<lend;i++) sc+=sm[i]; sc/=(float)(lend-lstart);
            out->score[n_chunks]=sc; out->forced[n_chunks]=forced;
            if (forced) n_forced++; else n_cand++;
            n_chunks++;
        }
        free(lsc); free(sm);
    }

    int keep_n = n_cand ? (int)(keep*(float)n_cand + 0.5f) : 0;
    if (keep_n<1) keep_n = n_cand ? 1 : 0;
    int *cand = malloc((size_t)(n_cand?n_cand:1)*sizeof(int));
    int cc=0;
    for (int i=0;i<n_chunks;i++) if (!out->forced[i]) cand[cc++]=i;
    for (int i=0;i<cc;i++) for (int j=i+1;j<cc;j++)
        if (out->score[cand[j]] > out->score[cand[i]]) { int t=cand[i]; cand[i]=cand[j]; cand[j]=t; }
    int kept_count = keep_n < cc ? keep_n : cc;
    for (int i=0;i<kept_count;i++) out->rank[i]=cand[i];
    for (int i=0;i<n_chunks;i++) if (out->forced[i]) out->rank[kept_count++]=i;
    for (int i=0;i<kept_count;i++) for (int j=i+1;j<kept_count;j++)
        if (out->cstart[out->rank[j]] < out->cstart[out->rank[i]]) { int t=out->rank[i]; out->rank[i]=out->rank[j]; out->rank[j]=t; }
    free(cand);

    size_t er_lo[MAXMSG], er_hi[MAXMSG]; int n_er=0;
    for (int i=0;i<n_msgs;i++) if (msgs[i].eligible) { er_lo[n_er]=msgs[i].select_start; er_hi[n_er]=msgs[i].select_end; n_er++; }
    for (int i=0;i<n_er;i++) for (int j=i+1;j<n_er;j++)
        if (er_lo[j] < er_lo[i]) { size_t t=er_lo[i]; er_lo[i]=er_lo[j]; er_lo[j]=t; t=er_hi[i]; er_hi[i]=er_hi[j]; er_hi[j]=t; }
    size_t keep_ranges[MAXCHUNK+2*MAXMSG+2][2]; int n_keep=0;
    size_t cursor=0;
    for (int i=0;i<n_er;i++) {
        if (cursor < er_lo[i]) { keep_ranges[n_keep][0]=cursor; keep_ranges[n_keep][1]=er_lo[i]; n_keep++; }
        cursor = er_hi[i] > cursor ? er_hi[i] : cursor;
    }
    if (cursor < plen) { keep_ranges[n_keep][0]=cursor; keep_ranges[n_keep][1]=plen; n_keep++; }
    for (int i=0;i<n_struct;i++) {
        if (n_keep >= MAXCHUNK+2*MAXMSG+2) { free(kernel); return 0; }
        keep_ranges[n_keep][0]=struct_spans[2*i]; keep_ranges[n_keep][1]=struct_spans[2*i+1]; n_keep++;
    }
    for (int i=0;i<kept_count;i++) {
        if (n_keep >= MAXCHUNK+2*MAXMSG+2) { free(kernel); return 0; }
        keep_ranges[n_keep][0]=out->cstart[out->rank[i]]; keep_ranges[n_keep][1]=out->cend[out->rank[i]]; n_keep++;
    }
    int nk=0; size_t tmp[MAXCHUNK+2*MAXMSG+2][2];
    for (int i=0;i<n_keep;i++) if (keep_ranges[i][1] > keep_ranges[i][0]) { tmp[nk][0]=keep_ranges[i][0]; tmp[nk][1]=keep_ranges[i][1]; nk++; }
    for (int i=0;i<nk;i++) for (int j=i+1;j<nk;j++)
        if (tmp[j][0] < tmp[i][0]) { size_t t=tmp[i][0]; tmp[i][0]=tmp[j][0]; tmp[j][0]=t; t=tmp[i][1]; tmp[i][1]=tmp[j][1]; tmp[j][1]=t; }
    int nm=0; size_t merged_ranges[MAXCHUNK+2*MAXMSG+2][2];
    for (int i=0;i<nk;i++) {
        if (nm && tmp[i][0] <= merged_ranges[nm-1][1]) {
            if (tmp[i][1] > merged_ranges[nm-1][1]) merged_ranges[nm-1][1]=tmp[i][1];
        } else {
            merged_ranges[nm][0]=tmp[i][0]; merged_ranges[nm][1]=tmp[i][1]; nm++;
        }
    }
    char *compressed = malloc(65536);
    int clen=0;
    for (int i=0;i<nm;i++) {
        if (i) { const char *d=delimiter; for (const char *q=d;*q;q++) compressed[clen++]=*q; compressed[clen++]=' '; }
        for (size_t j=merged_ranges[i][0]; j<merged_ranges[i][1]; j++) compressed[clen++]=prompt[j];
    }
    compressed[clen]=0;

    out->n_chunks=n_chunks; out->n_cand=n_cand;
    out->kept_count=kept_count; out->n_forced=n_forced; out->n_merged=nm;
    out->merged_lo = malloc((size_t)(nm?nm:1)*sizeof(size_t));
    out->merged_hi = malloc((size_t)(nm?nm:1)*sizeof(size_t));
    out->merged_count = malloc((size_t)(nm?nm:1)*sizeof(int));
    for (int i=0;i<nm;i++) { out->merged_lo[i]=merged_ranges[i][0]; out->merged_hi[i]=merged_ranges[i][1]; out->merged_count[i]=0; }
    out->compressed = compressed;
    free(kernel);
    return 1;
}

static void scorer_select_free(qwen_sel_out *out) {
    free(out->msg); free(out->tstart); free(out->tend);
    free(out->cstart); free(out->cend); free(out->score); free(out->forced);
    free(out->rank);
    free(out->merged_lo); free(out->merged_hi); free(out->merged_count);
    free(out->compressed);
}

#endif
