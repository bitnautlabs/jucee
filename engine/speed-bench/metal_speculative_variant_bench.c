#include "ds4.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH "metal-speculative-variant-bench"

enum {
    MAX_ENV = 8,
    MAX_ACCEPTED = 4,
    MAX_VARIANTS = 5,
    DEFAULT_PREFIX = 2048,
    DEFAULT_CTX = 8192,
    DEFAULT_GEN = 256,
    DEFAULT_WARMUP = 1,
    DEFAULT_REPEAT = 4,
};

typedef struct {
    char *name;
    char *value;
} env_setting;

typedef struct {
    const char *model_path;
    const char *prompt_path;
    int prefix_tokens;
    int ctx;
    int gen;
    int warmup;
    int repeat;
    bool mtp_timing;
    bool qwen_copy_quad_matrix;
    bool qwen_copy_match_sweep;
    bool glm_policy_matrix;
    env_setting candidate[MAX_ENV];
    int n_candidate;
} bench_config;

typedef struct {
    double seconds;
    int cycles;
    int accepted_hist[MAX_ACCEPTED + 1];
    uint64_t copy_cycles;
    uint64_t copy_proposed;
    uint64_t copy_accepted;
    uint64_t copy_full;
    int *tokens;
    float *final_logits;
} run_result;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void usage(FILE *fp, const char *argv0) {
    fprintf(fp,
            "usage: %s [options]\n"
            "\n"
            "  -m, --model PATH       GGUF path (default: ds4flash.gguf)\n"
            "  --prompt-file PATH     token source (default: ds4.c)\n"
            "  --prefix-tokens N      retained prefix length (default: %d)\n"
            "  --ctx N                session context allocation (default: %d)\n"
            "  --gen N                committed tokens per run (default: %d)\n"
            "  --warmup N             untimed runs per variant (default: %d)\n"
            "  --repeat N             measured control/candidate pairs (default: %d)\n"
            "  --candidate-env N[=V]  unset for control, set for candidate; repeatable\n"
            "  --qwen-copy-quad-matrix run the five-cell Qwen copy/quad/T=4 matrix\n"
            "  --qwen-copy-match-sweep sweep copy+quad match lengths 8/12/16/24\n"
            "  --glm-policy-matrix   compare target-only, legacy MTP, and scheduled MTP\n"
            "  --mtp-timing           print the engine's MTP/copy counters\n"
            "\n"
            "The engine enables MTP with a four-token accepted block. Both variants\n"
            "ignore EOS so every run commits exactly --gen tokens. Candidate flags\n"
            "must be read at dispatch time; initialization-only flags are invalid.\n",
            argv0, DEFAULT_PREFIX, DEFAULT_CTX, DEFAULT_GEN,
            DEFAULT_WARMUP, DEFAULT_REPEAT);
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc) {
        fprintf(stderr, BENCH ": %s requires an argument\n", opt);
        exit(2);
    }
    return argv[++*i];
}

static int parse_int_arg(const char *value, const char *opt, int minimum) {
    char *end = NULL;
    errno = 0;
    const long parsed = strtol(value, &end, 10);
    if (errno || !value[0] || !end || *end || parsed < minimum || parsed > INT_MAX) {
        fprintf(stderr, BENCH ": invalid value for %s: %s\n", opt, value);
        exit(2);
    }
    return (int)parsed;
}

static void add_candidate_env(bench_config *cfg, const char *text) {
    if (cfg->n_candidate >= MAX_ENV) {
        fprintf(stderr, BENCH ": at most %d --candidate-env settings are supported\n", MAX_ENV);
        exit(2);
    }
    char *copy = strdup(text);
    if (!copy) {
        fprintf(stderr, BENCH ": out of memory parsing --candidate-env\n");
        exit(2);
    }
    char *equals = strchr(copy, '=');
    char *value = NULL;
    if (equals) {
        *equals = '\0';
        value = strdup(equals + 1);
    } else {
        value = strdup("1");
    }
    if (!copy[0] || !value || !value[0] || strchr(copy, '=')) {
        fprintf(stderr, BENCH ": invalid --candidate-env: %s\n", text);
        free(copy);
        free(value);
        exit(2);
    }
    cfg->candidate[cfg->n_candidate++] = (env_setting){copy, value};
}

static bench_config parse_options(int argc, char **argv) {
    bench_config cfg = {
        .model_path = "ds4flash.gguf",
        .prompt_path = "ds4.c",
        .prefix_tokens = DEFAULT_PREFIX,
        .ctx = DEFAULT_CTX,
        .gen = DEFAULT_GEN,
        .warmup = DEFAULT_WARMUP,
        .repeat = DEFAULT_REPEAT,
    };
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            usage(stdout, argv[0]);
            exit(0);
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            cfg.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--prompt-file")) {
            cfg.prompt_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--prefix-tokens")) {
            cfg.prefix_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg, 1);
        } else if (!strcmp(arg, "--ctx")) {
            cfg.ctx = parse_int_arg(need_arg(&i, argc, argv, arg), arg, 1);
        } else if (!strcmp(arg, "--gen")) {
            cfg.gen = parse_int_arg(need_arg(&i, argc, argv, arg), arg, 1);
        } else if (!strcmp(arg, "--warmup")) {
            cfg.warmup = parse_int_arg(need_arg(&i, argc, argv, arg), arg, 0);
        } else if (!strcmp(arg, "--repeat")) {
            cfg.repeat = parse_int_arg(need_arg(&i, argc, argv, arg), arg, 1);
        } else if (!strcmp(arg, "--candidate-env")) {
            add_candidate_env(&cfg, need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--qwen-copy-quad-matrix")) {
            cfg.qwen_copy_quad_matrix = true;
        } else if (!strcmp(arg, "--qwen-copy-match-sweep")) {
            cfg.qwen_copy_match_sweep = true;
        } else if (!strcmp(arg, "--glm-policy-matrix")) {
            cfg.glm_policy_matrix = true;
        } else if (!strcmp(arg, "--mtp-timing")) {
            cfg.mtp_timing = true;
        } else {
            fprintf(stderr, BENCH ": unknown option %s\n", arg);
            usage(stderr, argv[0]);
            exit(2);
        }
    }
    const int special_modes = (cfg.qwen_copy_quad_matrix ? 1 : 0) +
                              (cfg.qwen_copy_match_sweep ? 1 : 0) +
                              (cfg.glm_policy_matrix ? 1 : 0);
    if (special_modes > 1) {
        fprintf(stderr, BENCH ": select only one matrix/sweep mode\n");
        exit(2);
    }
    if (special_modes && cfg.n_candidate) {
        fprintf(stderr, BENCH ": matrix/sweep modes cannot be combined with --candidate-env\n");
        exit(2);
    }
    if (!special_modes && !cfg.n_candidate) {
        fprintf(stderr, BENCH ": --candidate-env or a matrix/sweep mode is required\n");
        exit(2);
    }
    if ((int64_t)cfg.prefix_tokens + cfg.gen + MAX_ACCEPTED > cfg.ctx) {
        fprintf(stderr, BENCH ": --ctx must exceed prefix + generation by at least %d tokens\n",
                MAX_ACCEPTED);
        exit(2);
    }
    return cfg;
}

static char *read_text(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, BENCH ": cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) || ftell(fp) < 0) {
        fprintf(stderr, BENCH ": cannot size %s\n", path);
        fclose(fp);
        return NULL;
    }
    const long length = ftell(fp);
    if (fseek(fp, 0, SEEK_SET)) {
        fprintf(stderr, BENCH ": cannot rewind %s\n", path);
        fclose(fp);
        return NULL;
    }
    char *text = malloc((size_t)length + 1u);
    if (!text || fread(text, 1, (size_t)length, fp) != (size_t)length) {
        fprintf(stderr, BENCH ": cannot read %s\n", path);
        free(text);
        fclose(fp);
        return NULL;
    }
    text[length] = '\0';
    fclose(fp);
    return text;
}

static int set_env_value(const char *name, const char *value) {
    const int rc = value ? setenv(name, value, 1) : unsetenv(name);
    if (rc) {
        fprintf(stderr, BENCH ": cannot %s %s: %s\n",
                value ? "set" : "unset", name, strerror(errno));
        return 1;
    }
    return 0;
}

static int select_variant(const bench_config *cfg, int variant) {
    if (cfg->glm_policy_matrix) {
        return set_env_value("DS4_GLM_MTP_NO_SCHEDULER",
                             variant == 1 ? "1" : NULL);
    }
    if (cfg->qwen_copy_match_sweep) {
        static const char *const matches[MAX_VARIANTS] = {NULL, "8", "12", "16", "24"};
        const bool copy = variant != 0;
        if (set_env_value("DS4_QWEN4_COPY_SPEC", copy ? "1" : NULL) ||
            set_env_value("DS4_QWEN4_HC_QUAD", copy ? "1" : "0") ||
            set_env_value("DS4_QWEN4_COPY_MATCH", matches[variant]) ||
            set_env_value("DS4_QWEN4_MTP_DEPTH", NULL)) return 1;
        return 0;
    }
    if (cfg->qwen_copy_quad_matrix) {
        const bool copy = variant == 1 || variant == 2;
        const bool quad = variant == 2 || variant == 4;
        const bool force4 = variant == 3 || variant == 4;
        if (set_env_value("DS4_QWEN4_COPY_SPEC", copy ? "1" : NULL) ||
            set_env_value("DS4_QWEN4_HC_QUAD", quad ? "1" : "0") ||
            set_env_value("DS4_QWEN4_MTP_DEPTH", force4 ? "4" : NULL)) return 1;
        return 0;
    }
    for (int i = 0; i < cfg->n_candidate; i++) {
        const env_setting *setting = &cfg->candidate[i];
        if (set_env_value(setting->name, variant ? setting->value : NULL)) return 1;
    }
    return 0;
}

static const char *variant_name(const bench_config *cfg, int variant) {
    static const char *const matrix_names[MAX_VARIANTS] = {
        "baseline", "copy", "copy+quad", "forced-t4", "forced-t4+quad"
    };
    static const char *const sweep_names[MAX_VARIANTS] = {
        "baseline", "copy+quad-m8", "copy+quad-m12", "copy+quad-m16", "copy+quad-m24"
    };
    static const char *const glm_names[3] = {
        "target-only", "legacy-mtp", "scheduled-mtp"
    };
    if (cfg->glm_policy_matrix) return glm_names[variant];
    if (cfg->qwen_copy_match_sweep) return sweep_names[variant];
    return cfg->qwen_copy_quad_matrix ? matrix_names[variant] :
           variant ? "candidate" : "control";
}

static int run_generation(ds4_engine *engine, ds4_session *session,
                          const ds4_tokens *prefix, int gen, int eos,
                          int vocab, bool target_only, run_result *result) {
    char err[256] = {0};
    memset(result->accepted_hist, 0, sizeof(result->accepted_hist));
    result->cycles = 0;
    if (ds4_session_sync(session, prefix, err, sizeof(err)) != 0) {
        fprintf(stderr, BENCH ": prefix restore failed: %s\n", err);
        return 1;
    }
    ds4_session_spec_stats before = {0}, after = {0};
    (void)ds4_session_get_spec_stats(session, &before);
    const double started = now_sec();
    int produced = 0;
    while (produced < gen) {
        const int token = ds4_session_argmax_excluding(session, eos);
        if (token < 0) {
            fprintf(stderr, BENCH ": no non-EOS token at output %d\n", produced);
            return 1;
        }
        int accepted[MAX_ACCEPTED] = {-1, -1, -1, -1};
        const int remaining = gen - produced;
        const int cap = remaining < MAX_ACCEPTED ? remaining : MAX_ACCEPTED;
        int n;
        if (target_only) {
            n = ds4_session_eval(session, token, err, sizeof(err)) == 0 ? 1 : -1;
            accepted[0] = token;
        } else {
            n = ds4_session_eval_speculative_argmax_ignoring_eos(
                session, token, remaining, eos, DS4_THINK_HIGH,
                accepted, cap, err, sizeof(err));
        }
        if (n <= 0 || n > cap || accepted[0] != token) {
            fprintf(stderr, BENCH ": speculative cycle failed at output %d: n=%d cap=%d %s\n",
                    produced, n, cap, err[0] ? err : "invalid accepted block");
            return 1;
        }
        memcpy(result->tokens + produced, accepted, (size_t)n * sizeof(accepted[0]));
        produced += n;
        result->cycles++;
        result->accepted_hist[n]++;
    }
    result->seconds = now_sec() - started;
    (void)ds4_session_get_spec_stats(session, &after);
    result->copy_cycles = after.copy_cycles - before.copy_cycles;
    result->copy_proposed = after.copy_proposed - before.copy_proposed;
    result->copy_accepted = after.copy_accepted - before.copy_accepted;
    result->copy_full = after.copy_full - before.copy_full;
    if (ds4_session_copy_logits(session, result->final_logits, vocab) != vocab) {
        fprintf(stderr, BENCH ": final logit read failed\n");
        return 1;
    }
    (void)engine;
    return 0;
}

static int compare_results(const run_result *control, const run_result *candidate,
                           int gen, int vocab, int eos, int repeat,
                           const char *candidate_name) {
    for (int i = 0; i < gen; i++) {
        if (control->tokens[i] != candidate->tokens[i]) {
            fprintf(stderr, BENCH ": output mismatch repeat=%d token=%d control=%d candidate=%d\n",
                    repeat, i, control->tokens[i], candidate->tokens[i]);
            return -1;
        }
    }
    if (memcmp(control->final_logits, candidate->final_logits,
               (size_t)vocab * sizeof(float)) != 0) {
        int differing = 0;
        int first = -1;
        double worst = 0.0;
        for (int i = 0; i < vocab; i++) {
            if (memcmp(&control->final_logits[i], &candidate->final_logits[i],
                       sizeof(float)) == 0) continue;
            if (first < 0) first = i;
            differing++;
            const double delta = fabs((double)control->final_logits[i] -
                                      (double)candidate->final_logits[i]);
            if (delta > worst) worst = delta;
        }
        int control_top = -1, candidate_top = -1;
        float control_value = -FLT_MAX, candidate_value = -FLT_MAX;
        for (int i = 0; i < vocab; i++) {
            if (i == eos) continue;
            if (control->final_logits[i] > control_value) {
                control_value = control->final_logits[i];
                control_top = i;
            }
            if (candidate->final_logits[i] > candidate_value) {
                candidate_value = candidate->final_logits[i];
                candidate_top = i;
            }
        }
        fprintf(stderr, BENCH ": final logits drift repeat=%d candidate=%s differing=%d/%d first=%d worst=%.3e tops=%d/%d\n",
                repeat, candidate_name, differing, vocab, first, worst,
                control_top, candidate_top);
        if (control_top != candidate_top) {
            fprintf(stderr, BENCH ": next-token mismatch repeat=%d candidate=%s control=%d candidate=%d\n",
                    repeat, candidate_name, control_top, candidate_top);
            return -1;
        }
        return 1;
    }
    return 0;
}

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void free_config(bench_config *cfg) {
    for (int i = 0; i < cfg->n_candidate; i++) {
        free(cfg->candidate[i].name);
        free(cfg->candidate[i].value);
    }
}

int main(int argc, char **argv) {
    bench_config cfg = parse_options(argc, argv);
    int rc = 1;
    char *text = NULL;
    ds4_tokens corpus = {0};
    ds4_engine *engine = NULL;
    ds4_session *sessions[2] = {NULL, NULL};
    run_result result[MAX_VARIANTS] = {0};
    double *samples[MAX_VARIANTS] = {NULL, NULL, NULL, NULL, NULL};
    const bool multi_variant = cfg.qwen_copy_quad_matrix ||
                               cfg.qwen_copy_match_sweep ||
                               cfg.glm_policy_matrix;
    const int variant_count = cfg.glm_policy_matrix ? 3 :
                              multi_variant ? MAX_VARIANTS : 2;

    if (select_variant(&cfg, 0) != 0) goto done;
    ds4_engine_options options = {
        .model_path = cfg.model_path,
        .backend = DS4_BACKEND_METAL,
        .context_size = cfg.ctx,
        .mtp_draft_tokens = MAX_ACCEPTED,
        .power_percent = 100,
        .warm_weights = true,
        .glm_mtp = true,
        .glm_mtp_timing = cfg.mtp_timing,
        .placement_session_count_hint = 2,
        .share_session_prefill_workspace = true,
    };
    fprintf(stderr, BENCH ": model=%s prompt=%s prefix=%d ctx=%d gen=%d warmup=%d repeat=%d mode=",
            cfg.model_path, cfg.prompt_path, cfg.prefix_tokens, cfg.ctx,
            cfg.gen, cfg.warmup, cfg.repeat);
    if (cfg.qwen_copy_quad_matrix) {
        fprintf(stderr, "qwen-copy-quad-matrix");
    } else if (cfg.qwen_copy_match_sweep) {
        fprintf(stderr, "qwen-copy-match-sweep");
    } else if (cfg.glm_policy_matrix) {
        fprintf(stderr, "glm-policy-matrix");
    } else {
        for (int i = 0; i < cfg.n_candidate; i++) {
            fprintf(stderr, "%s%s=%s", i ? "," : "",
                    cfg.candidate[i].name, cfg.candidate[i].value);
        }
    }
    fputc('\n', stderr);

    if (ds4_engine_open(&engine, &options) != 0) {
        fprintf(stderr, BENCH ": failed to open %s\n", cfg.model_path);
        goto done;
    }
    text = read_text(cfg.prompt_path);
    if (!text) goto done;
    ds4_tokenize_text(engine, text, &corpus);
    free(text);
    text = NULL;
    if (corpus.len < cfg.prefix_tokens) {
        fprintf(stderr, BENCH ": prompt has %d tokens; need %d\n",
                corpus.len, cfg.prefix_tokens);
        goto done;
    }
    const ds4_tokens prefix = {
        .v = corpus.v,
        .len = cfg.prefix_tokens,
        .cap = cfg.prefix_tokens,
    };
    const int vocab = ds4_engine_vocab_size(engine);
    const int eos = ds4_token_eos(engine);
    for (int i = 0; i < 2; i++) {
        if (ds4_session_create(&sessions[i], engine, cfg.ctx) != 0) {
            fprintf(stderr, BENCH ": failed to create session %d\n", i);
            goto done;
        }
    }
    for (int i = 0; i < variant_count; i++) {
        result[i].tokens = malloc((size_t)cfg.gen * sizeof(int));
        result[i].final_logits = malloc((size_t)vocab * sizeof(float));
        samples[i] = malloc((size_t)cfg.repeat * sizeof(double));
        if (!result[i].tokens || !result[i].final_logits || !samples[i]) {
            fprintf(stderr, BENCH ": result allocation failed\n");
            goto done;
        }
    }

    for (int warm = 0; warm < cfg.warmup; warm++) {
        for (int variant = 0; variant < variant_count; variant++) {
            if (select_variant(&cfg, variant) != 0 ||
                run_generation(engine, sessions[variant & 1], &prefix, cfg.gen,
                               eos, vocab,
                               cfg.glm_policy_matrix && variant == 0,
                               &result[variant]) != 0) goto done;
        }
    }

    double total_seconds[MAX_VARIANTS] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int total_cycles[MAX_VARIANTS] = {0, 0, 0, 0, 0};
    int total_hist[MAX_VARIANTS][MAX_ACCEPTED + 1] = {{0}};
    uint64_t total_copy[MAX_VARIANTS][4] = {{0}};
    bool logits_exact[MAX_VARIANTS] = {true, true, true, true, true};
    static const int matrix_order[5][5] = {
        {0, 1, 2, 4, 3},
        {1, 2, 4, 3, 0},
        {2, 4, 3, 0, 1},
        {4, 3, 0, 1, 2},
        {3, 0, 1, 2, 4},
    };
    static const int glm_order[3][3] = {
        {0, 1, 2},
        {1, 2, 0},
        {2, 0, 1},
    };
    for (int repeat = 0; repeat < cfg.repeat; repeat++) {
        for (int slot = 0; slot < variant_count; slot++) {
            const int variant = cfg.glm_policy_matrix ?
                glm_order[repeat % 3][slot] :
                multi_variant ? matrix_order[repeat % 5][slot] :
                (repeat + slot) & 1;
            if (select_variant(&cfg, variant) != 0 ||
                run_generation(engine, sessions[(slot + repeat / 5) & 1], &prefix, cfg.gen,
                               eos, vocab,
                               cfg.glm_policy_matrix && variant == 0,
                               &result[variant]) != 0) goto done;
            samples[variant][repeat] = (double)cfg.gen / result[variant].seconds;
            total_seconds[variant] += result[variant].seconds;
            total_cycles[variant] += result[variant].cycles;
            for (int n = 1; n <= MAX_ACCEPTED; n++)
                total_hist[variant][n] += result[variant].accepted_hist[n];
            total_copy[variant][0] += result[variant].copy_cycles;
            total_copy[variant][1] += result[variant].copy_proposed;
            total_copy[variant][2] += result[variant].copy_accepted;
            total_copy[variant][3] += result[variant].copy_full;
            printf("repeat=%d slot=%d variant=%s tokens=%d cycles=%d seconds=%.6f tokens_per_second=%.3f accepted=",
                   repeat, slot, variant_name(&cfg, variant), cfg.gen,
                   result[variant].cycles, result[variant].seconds,
                   samples[variant][repeat]);
            for (int n = 1; n <= MAX_ACCEPTED; n++)
                printf("%s%d:%d", n == 1 ? "" : ",", n, result[variant].accepted_hist[n]);
            printf(" copy=%llu/%llu/%llu/%llu",
                   (unsigned long long)result[variant].copy_cycles,
                   (unsigned long long)result[variant].copy_accepted,
                   (unsigned long long)result[variant].copy_proposed,
                   (unsigned long long)result[variant].copy_full);
            putchar('\n');
            fflush(stdout);
        }
        for (int variant = 1; variant < variant_count; variant++) {
            const int comparison = compare_results(
                &result[0], &result[variant], cfg.gen, vocab, eos, repeat,
                variant_name(&cfg, variant));
            if (comparison < 0) goto done;
            if (comparison > 0) logits_exact[variant] = false;
        }
    }
    for (int variant = 0; variant < variant_count; variant++) {
        qsort(samples[variant], (size_t)cfg.repeat, sizeof(double), compare_double);
        const double median = cfg.repeat & 1
            ? samples[variant][cfg.repeat / 2]
            : 0.5 * (samples[variant][cfg.repeat / 2 - 1] +
                     samples[variant][cfg.repeat / 2]);
        printf("aggregate variant=%s tokens=%d cycles=%d seconds=%.6f tokens_per_second=%.3f median_run_tps=%.3f accepted=",
               variant_name(&cfg, variant), cfg.gen * cfg.repeat,
               total_cycles[variant], total_seconds[variant],
               (double)(cfg.gen * cfg.repeat) / total_seconds[variant], median);
        for (int n = 1; n <= MAX_ACCEPTED; n++)
            printf("%s%d:%d", n == 1 ? "" : ",", n, total_hist[variant][n]);
        printf(" copy=%llu/%llu/%llu/%llu",
               (unsigned long long)total_copy[variant][0],
               (unsigned long long)total_copy[variant][2],
               (unsigned long long)total_copy[variant][1],
               (unsigned long long)total_copy[variant][3]);
        putchar('\n');
    }
    const double control_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[0];
    for (int variant = 1; variant < variant_count; variant++) {
        const double candidate_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[variant];
        printf("compare baseline=%s candidate=%s output_identity=yes next_selection_identity=yes final_logits_identity=%s delta=%+.3f%%\n",
               variant_name(&cfg, 0), variant_name(&cfg, variant),
               logits_exact[variant] ? "yes" : "no",
               100.0 * (candidate_tps / control_tps - 1.0));
    }
    if (cfg.qwen_copy_quad_matrix) {
        const double copy_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[1];
        const double copy_quad_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[2];
        const double t4_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[3];
        const double t4_quad_tps = (double)(cfg.gen * cfg.repeat) / total_seconds[4];
        printf("isolate control=copy candidate=copy+quad delta=%+.3f%%\n",
               100.0 * (copy_quad_tps / copy_tps - 1.0));
        printf("isolate control=forced-t4 candidate=forced-t4+quad delta=%+.3f%%\n",
               100.0 * (t4_quad_tps / t4_tps - 1.0));
    }
    rc = 0;

done:
    (void)select_variant(&cfg, 0);
    free(text);
    for (int i = 0; i < MAX_VARIANTS; i++) {
        free(result[i].tokens);
        free(result[i].final_logits);
        free(samples[i]);
    }
    for (int i = 0; i < 2; i++) if (sessions[i]) ds4_session_free(sessions[i]);
    ds4_tokens_free(&corpus);
    if (engine) ds4_engine_close(engine);
    free_config(&cfg);
    return rc;
}
