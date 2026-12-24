#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen_forward.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_qwen_numerical GGUF TOKENS\n"); return 2; }
    gguf g = {0};
    if (!gguf_load(&g, argv[1])) { fprintf(stderr, "cannot open gguf %s\n", argv[1]); return 2; }

    int ids[MAXT]; int T = 0;
    { FILE *tf = fopen(argv[2], "rb"); if (!tf) return 2;
      char c; int inarr=0, sign=1, num=0;
      while ((c=fgetc(tf))!=EOF) {
          if (c=='[') inarr=1;
          else if (c==']') { if (inarr && num) { ids[T++]=sign*num; } break; }
          else if (c=='-') sign=-1;
          else if (c==',' && inarr) { ids[T++]=sign*num; num=0; sign=1; }
          else if (c>='0'&&c<='9') num=num*10+(c-'0');
      }
      fclose(tf);
    }
    if (T < 1 || T > MAXT) { fprintf(stderr, "bad token count %d\n", T); return 2; }

    qwen_out out;
    if (!qwen_forward(&g, ids, T, 1, T, &out)) { fprintf(stderr, "forward failed\n"); return 2; }

    printf("{\n  \"model\":\"qwen3.5-0.8b\",\n  \"T\":%d,\n", T);
    printf("  \"gdn_states\":[");
    int gfirst=1;
    for (int li=0;li<LAYERS;li++) {
        float *gs=out.gdn_state[li];
        if (!gs) continue;
        printf("%s[", gfirst?"":","); gfirst=0;
        for (int i=0;i<NVH*KHD*VHD;i++) printf("%s%.9g", i?",":"", gs[i]);
        printf("]");
    }
    printf("],\n  \"layer_scores\":[");
    int first=1;
    for (int li=0;li<LAYERS;li++) {
        if (out.layer_scores[li]) {
            printf("%s[", first?"":","); first=0;
            for (int kp=0;kp<T;kp++) printf("%s%.9g", kp?",":"", out.layer_scores[li][kp]);
            printf("]");
        }
    }
    printf("],\n");

    printf("  \"final_hidden\":[");
    for (int t=0;t<T;t++) for (int i=0;i<HIDDEN;i++) printf("%s%.9g", (t||i)?",":"", out.final_hidden[t*HIDDEN+i]);
    printf("],\n  \"top_logits\":[");
    for (int t=0;t<T;t++) {
        float *lg=malloc((size_t)VOCAB*sizeof(float));
        const float *fh=out.final_hidden+t*HIDDEN;
        float *emb = malloc((size_t)HIDDEN*VOCAB*sizeof(float));
        qf_load_f(&g, "token_embd.weight", emb);
        for (int v=0;v<VOCAB;v++){ float acc=0.f; for(int i=0;i<HIDDEN;i++) acc+=fh[i]*emb[i*VOCAB+v]; lg[v]=acc; }
        int topi[64]; float topv[64];
        for (int j=0;j<64;j++) topi[j]=j, topv[j]=-INFINITY;
        for (int v=0;v<VOCAB;v++){ for (int j=0;j<64;j++) if (lg[v]>topv[j]) { for (int q=63;q>j;q--){topi[q]=topi[q-1];topv[q]=topv[q-1];} topi[j]=v;topv[j]=lg[v]; break; } }
        printf("%s{\"indices\":[", t?",":"");
        for (int j=0;j<64;j++) printf("%s%d", j?",":"", topi[j]);
        printf("],\"values\":[");
        for (int j=0;j<64;j++) printf("%s%.9g", j?",":"", topv[j]);
        printf("]}");
        free(lg);
        free(emb);
    }
    printf("]\n}\n");

    qwen_out_free(&out);
    free(g.buf);
    free(g.t);
    return 0;
}
