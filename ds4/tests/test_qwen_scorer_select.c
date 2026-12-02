#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double *read_floats(const char *path, int *out_n) {
    size_t len; char *buf = read_file(path, &len);
    if (!buf) return NULL;
    char *p = strchr(buf, '['); if (!p) { free(buf); return NULL; } p++;
    char *end = strchr(p, ']'); if (!end) { free(buf); return NULL; } *end = 0;
    double *out = NULL; int n = 0;
    char *tok = strtok(p, ", \t\r\n");
    while (tok) {
        double *tmp = realloc(out, (size_t)(n+1) * sizeof(double));
        if (!tmp) { free(out); free(buf); return NULL; }
        out = tmp; out[n++] = strtod(tok, NULL);
        tok = strtok(NULL, ", \t\r\n");
    }
    free(buf);
    if (out_n) *out_n = n;
    return out;
}

static int *read_offsets(const char *path, int *out_n) {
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
    if (argc < 3) { fprintf(stderr, "usage: test_qwen_scorer_select IMP_FILE PROMPT "
        "[--pool P] [--chunk C] [--keep K] [--delimiter D] [--offsets F] "
        "[--messages M] [--structural S]\n"); return 2; }
    int pool = 13, chunk = 32;
    float keep = 0.25f;
    const char *delimiter = "[...]";
    const char *off_file = NULL;
    const char *msg_file = NULL;
    const char *struct_file = NULL;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--pool") && i+1 < argc) pool = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk") && i+1 < argc) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--keep") && i+1 < argc) keep = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--delimiter") && i+1 < argc) delimiter = argv[++i];
        else if (!strcmp(argv[i], "--offsets") && i+1 < argc) off_file = argv[++i];
        else if (!strcmp(argv[i], "--messages") && i+1 < argc) msg_file = argv[++i];
        else if (!strcmp(argv[i], "--structural") && i+1 < argc) struct_file = argv[++i];
    }
    if (pool < 1 || pool % 2 == 0) { fprintf(stderr, "bad pool\n"); return 2; }
    if (chunk < 1) { fprintf(stderr, "bad chunk\n"); return 2; }
    if (!(keep > 0.f && keep <= 1.f)) { fprintf(stderr, "bad keep\n"); return 2; }

    int n_imp = 0;
    double *imp = read_floats(argv[1], &n_imp);
    if (!imp || n_imp == 0) { fprintf(stderr, "bad imp file\n"); return 2; }

    size_t plen = 0;
    char *ptext = read_file(argv[2], &plen);
    if (!ptext) { fprintf(stderr, "bad prompt file\n"); return 2; }

    int n_off = 0;
    int *offs = off_file ? read_offsets(off_file, &n_off) : NULL;
    if (off_file && (!offs || n_off != n_imp)) { fprintf(stderr, "bad offsets\n"); return 2; }
    if (!offs) {
        offs = malloc((size_t)n_imp * 2 * sizeof(int));
        for (int i=0;i<n_imp;i++) { offs[2*i]=i; offs[2*i+1]=i+1; }
    }

    int n_struct = 0;
    int *struct_spans = struct_file ? read_offsets(struct_file, &n_struct) : NULL;

    message msgs[MAXMSG]; memset(msgs, 0, sizeof(msgs)); int n_msgs = 0;
    if (msg_file) {
        if (parse_messages(msg_file, msgs, &n_msgs) != 0 || n_msgs == 0) return 2;
    } else {
        msgs[0].role = 1; msgs[0].content = NULL;
        msgs[0].target_start = 0; msgs[0].target_end = plen;
        msgs[0].select_start = 0; msgs[0].select_end = plen;
        msgs[0].draft_start = 0; msgs[0].draft_end = plen;
        msgs[0].eligible = 1;
        msgs[0].draft_token_indices = malloc((size_t)n_imp * sizeof(int));
        for (int i=0;i<n_imp;i++) msgs[0].draft_token_indices[i]=i;
        msgs[0].n_draft_tokens = n_imp;
        n_msgs = 1;
    }

    qwen_sel_out out;
    if (!scorer_select(imp, ptext, plen, offs, msgs, n_msgs,
                       n_struct, struct_spans, pool, chunk, keep,
                       delimiter, &out)) {
        fprintf(stderr, "selection failed\n"); return 2;
    }

    printf("{\n  \"chunks\": %d,\n  \"candidates\": %d,\n  \"selected\": %d,\n  \"forced\": %d,\n",
           out.n_chunks, out.n_cand, out.kept_count, out.n_forced);
    printf("  \"chunk_list\": [");
    for (int i=0;i<out.n_chunks;i++) {
        printf("%s{\"text_start\":%zu,\"text_end\":%zu,\"score\":%.9g,\"forced\":%d}",
               i?",":"", (size_t)out.cstart[i], (size_t)out.cend[i], out.score[i], out.forced[i]);
    }
    printf("],\n  \"selected_list\": [");
    for (int i=0;i<out.kept_count;i++) printf("%s%d", i?",":"", out.rank[i]);
    printf("],\n  \"output_spans\": [");
    for (int i=0;i<out.n_merged;i++) printf("%s[%zu,%zu]", i?",":"", out.merged_lo[i], out.merged_hi[i]);
    printf("],\n  \"compressed\": ");
    print_str(out.compressed);
    printf("\n}\n");

    scorer_select_free(&out);
    free(imp); free(ptext); free(offs); free(struct_spans);
    return 0;
}
