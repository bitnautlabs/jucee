#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen_forward.h"
#include "qwen_scorer_select.h"

static int arr_buf[64];

#ifndef _GNU_SOURCE
static char *strndup_impl(const char *s, size_t n) {
    char *r = malloc(n + 1);
    if (!r) return NULL;
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}
#define strndup strndup_impl
#endif

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;
    if (out_len) *out_len = n;
    return buf;
}

static void print_str(const char *s) {
    putchar('"');
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else putchar(c);
    }
    putchar('"');
}

static int *read_ints(const char *path, int *out_n) {
    size_t len; char *buf = read_file(path, &len);
    if (!buf) return NULL;
    char *p = strchr(buf, '['); if (!p) { free(buf); return NULL; } p++;
    char *end = strchr(p, ']'); if (!end) { free(buf); return NULL; } *end = 0;
    int *out = NULL; int n = 0;
    char *tok = strtok(p, ", \t\r\n");
    while (tok) {
        int *tmp = realloc(out, (size_t)(n+1) * sizeof(int));
        if (!tmp) { free(out); free(buf); return NULL; }
        out = tmp; out[n++] = atoi(tok);
        tok = strtok(NULL, ", \t\r\n");
    }
    free(buf);
    if (out_n) *out_n = n;
    return out;
}

static int *read_pairs(const char *path, int *out_n) {
    size_t len; char *buf = read_file(path, &len);
    if (!buf) return NULL;
    char *p = strchr(buf, '['); if (!p) { free(buf); return NULL; } p++;
    char *end = strrchr(buf, ']'); if (!end) { free(buf); return NULL; } *end = 0;
    int *out = NULL; int n = 0;
    char *tok = strtok(p, "[], \t\r\n");
    while (tok) {
        int a = atoi(tok);
        tok = strtok(NULL, "[], \t\r\n");
        if (!tok) { free(out); free(buf); return NULL; }
        int b = atoi(tok);
        int *tmp = realloc(out, (size_t)(n+1) * 2 * sizeof(int));
        if (!tmp) { free(out); free(buf); return NULL; }
        out = tmp; out[2*n] = a; out[2*n+1] = b; n++;
        tok = strtok(NULL, "[], \t\r\n");
    }
    free(buf);
    if (out_n) *out_n = n;
    return out;
}

static char *read_json_string_field(const char *buf, const char *key) {
    const char *p = strstr(buf, key);
    if (!p) return NULL;
    p += strlen(key);
    while (*p && *p != '"') p++;
    if (*p != '"') return NULL;
    p++;
    const char *s = p;
    while (*p && *p != '"') p++;
    if (*p != '"') return NULL;
    char *out = malloc((size_t)(p - s) + 1);
    memcpy(out, s, (size_t)(p - s)); out[p - s] = 0;
    return out;
}

static int read_json_int_field(const char *buf, const char *key, int *out) {
    const char *p = strstr(buf, key);
    if (!p) return 0;
    p += strlen(key);
    while (*p && (*p == ' ' || *p == ':' || *p == '"')) p++;
    *out = atoi(p);
    return 1;
}

static int read_json_float_field(const char *buf, const char *key, float *out) {
    const char *p = strstr(buf, key);
    if (!p) return 0;
    p += strlen(key);
    while (*p && (*p == ' ' || *p == ':' || *p == '"')) p++;
    *out = (float)atof(p);
    return 1;
}

static int parse_messages(const char *path, message *msgs, int *out_n) {
    size_t len; char *buf = read_file(path, &len);
    if (!buf) return -1;
    char *p = strchr(buf, '[');
    if (!p) { free(buf); return -1; }
    p++;
    int mi = -1;
    while (*p) {
        while (*p && *p != '{') p++;
        if (!*p) break;
        p++;
        int cur = -1;
        for (int m = 0; m < MAXMSG; m++) {
            if (msgs[m].role == 0 && !msgs[m].content && msgs[m].target_start == 0
                && msgs[m].n_draft_tokens == 0) { cur = m; break; }
        }
        if (cur < 0) { free(buf); return -1; }
        while (*p && *p != '}') {
            while (*p && (*p != '"' || p[1] == '\0')) p++;
            if (!*p || *p != '"') break;
            char *ks = ++p;
            while (*p && *p != '"') p++;
            if (!*p) { free(buf); return -1; }
            char key[32]; size_t kn = (size_t)(p - ks);
            if (kn > 31) kn = 31;
            memcpy(key, ks, kn); key[kn] = 0;
            p++;
            while (*p && (*p == ' ' || *p == ':')) p++;
            if (!*p) { free(buf); return -1; }
            if (!strcmp(key, "role")) {
                msgs[cur].role = atoi(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "content")) {
                if (*p == '"') { char *cs = ++p; while (*p && *p != '"') p++; msgs[cur].content = strndup(cs, (size_t)(p-cs)); p++; }
                else { while (*p && *p != ',' && *p != '}') p++; }
            } else if (!strcmp(key, "target_start")) {
                msgs[cur].target_start = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "target_end")) {
                msgs[cur].target_end = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "select_start")) {
                msgs[cur].select_start = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "select_end")) {
                msgs[cur].select_end = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "eligible")) {
                int v = 0;
                if (strncmp(p, "true", 4) == 0) v = 1;
                else if (strncmp(p, "false", 5) == 0) v = 0;
                else v = atoi(p);
                msgs[cur].eligible = v;
                while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "draft_start")) {
                msgs[cur].draft_start = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "draft_end")) {
                msgs[cur].draft_end = (size_t)atol(p); while (*p && *p != ',' && *p != '}') p++;
            } else if (!strcmp(key, "draft_token_indices")) {
                if (*p == '[') { p++; int an = 0;
                    while (*p && *p != ']') {
                        while (*p && (*p == ' ' || *p == ',')) p++;
                        if (*p && *p != ']') { arr_buf[an++] = atoi(p); while (*p && *p != ',' && *p != ']') p++; }
                    }
                    msgs[cur].n_draft_tokens = an;
                    msgs[cur].draft_token_indices = malloc((size_t)(an?an:1)*sizeof(int));
                    if (!msgs[cur].draft_token_indices) { free(buf); return -1; }
                    memcpy(msgs[cur].draft_token_indices, arr_buf, (size_t)an*sizeof(int));
                } else { while (*p && *p != ',' && *p != '}') p++; }
            } else {
                while (*p && *p != ',' && *p != '}') p++;
            }
            while (*p && *p == ',') p++;
            while (*p && *p == ' ') p++;
        }
        mi = cur;
        p++;
        while (*p && (*p == ' ' || *p == ',')) p++;
    }
    free(buf);
    if (out_n) *out_n = mi + 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_qwen_scorer_e2e GGUF FIXTURE\n"); return 2; }
    gguf g = {0};
    if (!gguf_load(&g, argv[1])) { fprintf(stderr, "cannot open gguf %s\n", argv[1]); return 2; }

    size_t jlen; char *j = read_file(argv[2], &jlen);
    if (!j) { fprintf(stderr, "bad fixture\n"); return 2; }

    char *prompt = read_json_string_field(j, "\"prompt\"");
    if (!prompt) { fprintf(stderr, "bad prompt\n"); return 2; }
    size_t plen = strlen(prompt);

    int lookahead = 1, pool = 13, chunk = 32;
    float keep = 0.25f;
    read_json_int_field(j, "\"lookahead\"", &lookahead);
    read_json_int_field(j, "\"pool\"", &pool);
    read_json_int_field(j, "\"chunk\"", &chunk);
    char *delimiter = read_json_string_field(j, "\"delimiter\"");
    if (!delimiter) delimiter = "[...]";
    if (!read_json_float_field(j, "\"keep\"", &keep)) keep = 0.25f;

    char ids_path[1024], offs_path[1024], msgs_path[1024];
    snprintf(ids_path, sizeof ids_path, "%s.ids.json", argv[2]);
    snprintf(offs_path, sizeof offs_path, "%s.offs.json", argv[2]);
    snprintf(msgs_path, sizeof msgs_path, "%s.msgs.json", argv[2]);

    int S = 0; int *ids = read_ints(ids_path, &S);
    if (!ids || S < 1 || S > MAXT) { fprintf(stderr, "bad draft ids\n"); return 2; }
    int n_off = 0; int *offs = read_pairs(offs_path, &n_off);
    if (!offs || n_off != S) { fprintf(stderr, "bad offsets\n"); return 2; }
    message msgs[MAXMSG]; memset(msgs, 0, sizeof(msgs)); int n_msgs = 0;
    if (parse_messages(msgs_path, msgs, &n_msgs) != 0 || n_msgs == 0) { fprintf(stderr, "bad messages\n"); return 2; }

    int *ids1 = malloc((size_t)(S+1)*sizeof(int));
    memcpy(ids1, ids, (size_t)S*sizeof(int));

    int tok1 = 0;
    {
        qwen_out o;
        if (!qwen_forward(&g, ids, S, 0, 0, &o)) { fprintf(stderr, "fwd1 failed\n"); return 2; }
        const float *fh = o.final_hidden + (S-1)*HIDDEN;
        float *emb = malloc((size_t)HIDDEN*VOCAB*sizeof(float));
        qf_load_f(&g, "token_embd.weight", emb);
        float best=-1e30f; int bi=0;
        for (int v=0;v<VOCAB;v++){ float acc=0.f; for(int i=0;i<HIDDEN;i++) acc+=fh[i]*emb[i*VOCAB+v]; if(acc>best){best=acc;bi=v;} }
        tok1 = bi;
        free(emb);
        qwen_out_free(&o);
    }
    ids1[S] = tok1;

    qwen_out o2;
    if (!qwen_forward(&g, ids1, S+1, 1, S, &o2)) { fprintf(stderr, "fwd2 failed\n"); return 2; }

    double *imp = malloc((size_t)S*sizeof(double));
    for (int kp=0;kp<S;kp++) {
        float mx=-1e30f;
        for (int li=0;li<LAYERS;li++) if (o2.layer_scores[li]) {
            if (o2.layer_scores[li][kp] > mx) mx = o2.layer_scores[li][kp];
        }
        imp[kp] = mx;
    }

    qwen_sel_out sel;
    if (!scorer_select(imp, prompt, plen, offs, msgs, n_msgs,
                       0, NULL, pool, chunk, keep, delimiter, &sel)) {
        fprintf(stderr, "selection failed\n"); return 2;
    }

    printf("{\n  \"lookahead\": %d,\n  \"imp\": [", tok1);
    for (int kp=0;kp<S;kp++) printf("%s%.9g", kp?",":"", imp[kp]);
    printf("],\n  \"chunks\": %d,\n  \"candidates\": %d,\n  \"selected\": %d,\n  \"forced\": %d,\n",
           sel.n_chunks, sel.n_cand, sel.kept_count, sel.n_forced);
    printf("  \"chunk_list\": [");
    for (int i=0;i<sel.n_chunks;i++) {
        printf("%s{\"text_start\":%zu,\"text_end\":%zu,\"score\":%.9g,\"forced\":%d}",
               i?",":"", (size_t)sel.cstart[i], (size_t)sel.cend[i], sel.score[i], sel.forced[i]);
    }
    printf("],\n  \"selected_list\": [");
    for (int i=0;i<sel.kept_count;i++) printf("%s%d", i?",":"", sel.rank[i]);
    printf("],\n  \"output_spans\": [");
    for (int i=0;i<sel.n_merged;i++) printf("%s[%zu,%zu]", i?",":"", sel.merged_lo[i], sel.merged_hi[i]);
    printf("],\n  \"compressed\": ");
    print_str(sel.compressed);
    printf("\n}\n");

    scorer_select_free(&sel);
    free(imp); free(ids); free(ids1); free(offs); free(prompt); free(j);
    qwen_out_free(&o2);
    free(g.buf); free(g.t);
    return 0;
}
