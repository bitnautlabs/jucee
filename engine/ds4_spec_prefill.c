#include "ds4_spec_prefill.h"
#include "ds4.h"

#include <errno.h>
#include <ctype.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct { size_t lo, hi; int rank; } coding_unit;

static bool coding_ident(unsigned char c) {
    return isalnum(c) || c == '_';
}

static bool coding_focus(const char *text, size_t len,
                          const char *focus, size_t focus_len) {
    if (!focus) return false;
    for (size_t i = 0; i < focus_len;) {
        if (!coding_ident((unsigned char)focus[i])) { i++; continue; }
        size_t start = i++;
        while (i < focus_len && coding_ident((unsigned char)focus[i])) i++;
        size_t n = i - start;
        if (n < 4) continue;
        static const char *common[] = {"function", "return", "const", "unsigned",
            "uint64_t", "size_t", "complete", "code", "file", "read", "submit"};
        bool skip = false;
        for (size_t k = 0; k < sizeof(common)/sizeof(common[0]); k++)
            if (strlen(common[k]) == n && !memcmp(focus + start, common[k], n))
                skip = true;
        if (skip) continue;
        for (size_t j = 0; j + n <= len; j++) {
            if ((j && coding_ident((unsigned char)text[j-1])) ||
                (j+n < len && coding_ident((unsigned char)text[j+n]))) continue;
            if (!memcmp(text+j, focus+start, n)) return true;
        }
    }
    return false;
}

static void coding_add(coding_unit units[128], size_t *count,
                        size_t lo, size_t hi, int rank) {
    if (lo >= hi) return;
    if (*count == 128) {
        size_t victim = 0;
        for (size_t i = 1; i < *count; i++)
            if (units[i].rank < units[victim].rank) victim = i;
        if (units[victim].rank > rank) return;
        memmove(units + victim, units + victim + 1,
                (*count - victim - 1) * sizeof(*units));
        (*count)--;
    }
    units[(*count)++] = (coding_unit){lo, hi, rank};
}

static size_t coding_line_end(const char *text, size_t len, size_t pos) {
    while (pos < len && text[pos] != '\n') pos++;
    return pos < len ? pos + 1 : pos;
}

static bool coding_diagnostic(const char *s, size_t n) {
    static const char *markers[] = {"error:", "Error:", "ERROR", "Traceback",
        "AssertionError", "assertion failed", "FAILED", "Expected:", "Actual:",
        "Required ", "Repair ", "Preserve ", "Use "};
    for (size_t k = 0; k < sizeof(markers)/sizeof(markers[0]); k++) {
        size_t m = strlen(markers[k]);
        for (size_t i = 0; i+m <= n; i++)
            if (!memcmp(s+i, markers[k], m)) return true;
    }
    return false;
}

size_t ds4_spec_prefill_coding_ranges(const char *text, size_t len,
    const char *focus, size_t focus_len, size_t budget,
    ds4_spec_prefill_protected_range *out, size_t capacity) {
    if (!text || !out || !budget || !capacity) return 0;
    coding_unit units[128];
    size_t count = 0, fence_start = 0, fence_len = 0;
    char fence_char = 0;
    for (size_t pos = 0; pos < len;) {
        size_t end = coding_line_end(text, len, pos), p = pos;
        while (p < end && p-pos < 3 && text[p] == ' ') p++;
        size_t run = 0;
        if (p < end && (text[p] == '`' || text[p] == '~'))
            while (p+run < end && text[p+run] == text[p]) run++;
        if (run >= 3) {
            if (!fence_char) {
                fence_char = text[p]; fence_len = run; fence_start = pos;
            } else if (text[p] == fence_char && run >= fence_len) {
                size_t tail = p + run;
                while (tail < end && isspace((unsigned char)text[tail])) tail++;
                if (tail == end) {
                    int rank = coding_focus(text+fence_start, end-fence_start,
                                             focus, focus_len) ? 3 : 1;
                    coding_add(units, &count, fence_start, end, rank);
                    fence_char = 0;
                }
            }
        } else if (!fence_char && coding_diagnostic(text+pos, end-pos) &&
                   coding_focus(text+pos, end-pos, focus, focus_len)) {
            size_t block_end = end;
            while (block_end < len &&
                   (text[block_end] == ' ' || text[block_end] == '\t'))
                block_end = coding_line_end(text, len, block_end);
            coding_add(units, &count, pos, block_end, 2);
        }
        pos = end;
    }
    size_t line = 0, block = 0;
    int depth = 0;
    bool block_comment = false, line_comment = false, escape = false;
    char quote = 0;
    fence_char = 0;
    for (size_t i = 0; i < len; i++) {
        if (i == line && !quote && !block_comment) {
            size_t end = coding_line_end(text, len, i), p = i;
            while (p < end && p-i < 3 && text[p] == ' ') p++;
            size_t run = 0;
            if (p < end && (text[p] == '`' || text[p] == '~'))
                while (p+run < end && text[p+run] == text[p]) run++;
            if (run >= 3) {
                if (!fence_char) { fence_char = text[p]; fence_len = run; }
                else if (text[p] == fence_char && run >= fence_len) {
                    size_t tail = p+run;
                    while (tail < end && isspace((unsigned char)text[tail])) tail++;
                    if (tail == end) fence_char = 0;
                }
                line = end; i = end-1; continue;
            }
        }
        if (fence_char) {
            if (text[i] == '\n') line = i+1;
            continue;
        }
        char c = text[i], next = i+1 < len ? text[i+1] : 0;
        if (c == '\n') { line = i+1; line_comment = false; }
        if (line_comment) continue;
        if (block_comment) {
            if (c == '*' && next == '/') { block_comment = false; i++; }
            continue;
        }
        if (quote) {
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == quote) quote = 0;
            continue;
        }
        if (c == '/' && next == '/') { line_comment = true; i++; continue; }
        if (c == '/' && next == '*') { block_comment = true; i++; continue; }
        if (c == '\'' || c == '"') { quote = c; continue; }
        if (c == '{') {
            if (!depth) {
                block = line;
                if (!memchr(text+line, '(', i-line)) {
                    size_t cursor = line;
                    for (int back = 0; back < 4 && cursor; back++) {
                        size_t prev = cursor-1;
                        while (prev && text[prev-1] != '\n') prev--;
                        if (memchr(text+prev, ';', cursor-prev) ||
                            memchr(text+prev, '}', cursor-prev)) break;
                        if (memchr(text+prev, '(', cursor-prev)) { block = prev; break; }
                        cursor = prev;
                    }
                }
                if (block) {
                    size_t prev = block-1;
                    while (prev && text[prev-1] != '\n') prev--;
                    size_t p = prev;
                    while (p < block && (text[p] == ' ' || text[p] == '\t')) p++;
                    static const char *types[] = {"static ", "unsigned ", "uint", "int\n",
                        "void\n", "float\n", "double\n", "const "};
                    bool type = false, plain = true;
                    for (size_t k = 0; k < sizeof(types)/sizeof(types[0]); k++) {
                        size_t n = strlen(types[k]);
                        if (n <= block-p && !memcmp(text+p, types[k], n)) type = true;
                    }
                    for (size_t k = prev; k < block; k++)
                        if (!coding_ident((unsigned char)text[k]) && text[k] != '*' &&
                            !isspace((unsigned char)text[k])) plain = false;
                    if (type && plain) block = prev;
                }
            }
            depth++;
        } else if (c == '}' && depth) {
            if (--depth) continue;
            size_t end = coding_line_end(text, len, i);
            size_t open = block;
            while (open < i && text[open] != '(' && text[open] != '{') open++;
            if (open < i && text[open] == '(' &&
                coding_focus(text+block, open-block, focus, focus_len))
                coding_add(units, &count, block, end, 3);
        }
    }
    size_t used = 0, n = 0;
    for (int rank = 3; rank >= 1; rank--) {
        for (size_t k = count; k > 0 && n < capacity; k--) {
            coding_unit u = units[k-1];
            if (u.rank != rank || u.hi-u.lo > budget-used) continue;
            bool covered = false;
            for (size_t j = 0; j < n; j++)
                if (u.lo >= out[j].start && u.hi <= out[j].end) covered = true;
            if (covered) continue;
            out[n++] = (ds4_spec_prefill_protected_range){u.lo, u.hi};
            used += u.hi-u.lo;
        }
    }
    return n;
}

static double spec_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

__attribute__((weak))
const ds4_spec_prefill_backend_ops *ds4_spec_prefill_native_backend(void) {
    return NULL;
}

static const ds4_spec_prefill_backend_ops *spec_native_ops(void) {
    const ds4_spec_prefill_backend_ops *ops = ds4_spec_prefill_native_backend();
    if (!ops || ops->abi != DS4_SPEC_NATIVE_ABI_VERSION ||
        !ops->open || !ops->run || !ops->close) return NULL;
    return ops;
}

#define SPEC_NATIVE_MAX_SLOTS 8

static void *spec_native_handle[SPEC_NATIVE_MAX_SLOTS];
static ds4_spec_prefill_options spec_native_opt[SPEC_NATIVE_MAX_SLOTS];

static int spec_native_key(const ds4_spec_prefill_options *opt) {
    if (!opt || opt->slot_key <= 0) return 0;
    if (opt->slot_key >= SPEC_NATIVE_MAX_SLOTS) return SPEC_NATIVE_MAX_SLOTS - 1;
    return opt->slot_key;
}

static bool spec_native_options_match(const ds4_spec_prefill_options *a,
                                      const ds4_spec_prefill_options *b) {
    return a->keep == b->keep &&
           a->chunk == b->chunk &&
           a->lookahead == b->lookahead &&
           a->pool == b->pool &&
           a->draft_batch == b->draft_batch &&
           a->draft_context == b->draft_context &&
           a->last_message_only == b->last_message_only &&
           a->exclude_system_from_draft == b->exclude_system_from_draft &&
           !strcmp(a->delimiter, b->delimiter) &&
           !strcmp(a->draft_model, b->draft_model);
}

static void spec_apply_native_model_default(ds4_spec_prefill_options *opt) {
    if (opt->draft_model[0]) return;
    const char *env = getenv("DS4_SPEC_PREFILL_NATIVE_MODEL");
    if (env && env[0]) {
        snprintf(opt->draft_model, sizeof(opt->draft_model), "%s", env);
        return;
    }
    snprintf(opt->draft_model, sizeof(opt->draft_model),
             "gguf/Qwen3.5-0.8B-Q4_K_M.gguf");
}

static bool spec_copy_path(char dst[DS4_SPEC_PREFILL_PATH_MAX],
                           const char *src,
                           char *err,
                           size_t errlen) {
    if (!src || !src[0]) {
        if (err && errlen) snprintf(err, errlen, "path must not be empty");
        return false;
    }
    size_t n = strlen(src);
    if (n >= DS4_SPEC_PREFILL_PATH_MAX) {
        if (err && errlen) snprintf(err, errlen, "path is too long");
        return false;
    }
    memcpy(dst, src, n + 1);
    return true;
}

static void spec_copy_env(char dst[DS4_SPEC_PREFILL_PATH_MAX],
                          const char *name,
                          const char *fallback) {
    const char *value = getenv(name);
    if (!value || !value[0]) value = fallback;
    if (!value) value = "";
    snprintf(dst, DS4_SPEC_PREFILL_PATH_MAX, "%s", value);
}

void ds4_spec_prefill_options_init(ds4_spec_prefill_options *opt) {
    if (!opt) return;
    memset(opt, 0, sizeof(*opt));
    opt->keep = 0.25;
    opt->chunk = 32;
    opt->lookahead = 8;
    opt->pool = 13;
    opt->draft_batch = 2048;
    opt->draft_context = 262144;
    opt->min_bytes = 32768;
    opt->max_bytes = 2400000;
    snprintf(opt->delimiter, sizeof(opt->delimiter), "[...]");

    spec_copy_env(opt->draft_model, "DS4_SPEC_PREFILL_MODEL", "");
}

static void spec_resolve_one(char path[DS4_SPEC_PREFILL_PATH_MAX]) {
    if (!path[0] || !strchr(path, '/')) return;
    char resolved[DS4_SPEC_PREFILL_PATH_MAX];
    if (realpath(path, resolved)) {
        snprintf(path, DS4_SPEC_PREFILL_PATH_MAX, "%s", resolved);
    }
}

static bool spec_backend_viable(const ds4_spec_prefill_options *opt) {
    struct stat st;
    if (!spec_native_ops()) return false;
    return stat(opt->draft_model, &st) == 0;
}

static bool spec_gguf_u32(const char *path, const char *key, uint32_t *out);

void ds4_spec_prefill_resolve_paths(ds4_spec_prefill_options *opt) {
    if (!opt) return;
    spec_apply_native_model_default(opt);
    spec_resolve_one(opt->draft_model);
    if (!opt->draft_context_set) {
        if (opt->target_context > 0) {
            opt->draft_context = opt->target_context;
        } else if (opt->draft_model[0]) {
            uint32_t declared = 0;
            if (spec_gguf_u32(opt->draft_model, "qwen35.context_length",
                              &declared) &&
                declared > 0 && declared <= (uint32_t)INT_MAX)
                opt->draft_context = (int)declared;
        }
    }
    if (!spec_backend_viable(opt)) opt->enabled = false;
}

static const char *spec_need_arg(int *index, int argc, char **argv,
                                 const char *option,
                                 char *err, size_t errlen) {
    if (!index || *index + 1 >= argc) {
        if (err && errlen)
            snprintf(err, errlen, "missing value for %s", option);
        return NULL;
    }
    return argv[++(*index)];
}

static bool spec_parse_positive_int(const char *text, int *out) {
    char *end = NULL;
    errno = 0;
    long value = strtol(text ? text : "", &end, 10);
    if (errno || !text || !text[0] || !end || *end ||
        value <= 0 || value > INT_MAX) return false;
    *out = (int)value;
    return true;
}

ds4_spec_prefill_cli_result ds4_spec_prefill_parse_cli_arg(
        const char *arg, int *index, int argc, char **argv,
        ds4_spec_prefill_options *opt, char *err, size_t errlen) {
    if (!arg || !opt) return DS4_SPEC_PREFILL_CLI_NO_MATCH;
    if (!strcmp(arg, "--spec-prefill")) {
        opt->enabled = true;
        return DS4_SPEC_PREFILL_CLI_MATCHED;
    }
    const char *value = NULL;
    if (!strcmp(arg, "--spec-prefill-keep")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_SPEC_PREFILL_CLI_ERROR;
        char *end = NULL;
        errno = 0;
        double keep = strtod(value, &end);
        if (errno || !end || *end || !(keep > 0.0 && keep <= 1.0)) {
            snprintf(err, errlen, "%s must be in (0, 1]", arg);
            return DS4_SPEC_PREFILL_CLI_ERROR;
        }
        opt->keep = keep;
    } else if (!strcmp(arg, "--spec-prefill-model")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        if (!value || !spec_copy_path(opt->draft_model, value, err, errlen))
            return DS4_SPEC_PREFILL_CLI_ERROR;
    } else if (!strcmp(arg, "--spec-prefill-batch") ||
               !strcmp(arg, "--spec-prefill-draft-ctx") ||
               !strcmp(arg, "--spec-prefill-chunk") ||
               !strcmp(arg, "--spec-prefill-lookahead") ||
               !strcmp(arg, "--spec-prefill-pool")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        int parsed = 0;
        if (!value || !spec_parse_positive_int(value, &parsed)) {
            snprintf(err, errlen, "invalid positive integer for %s", arg);
            return DS4_SPEC_PREFILL_CLI_ERROR;
        }
        if (!strcmp(arg, "--spec-prefill-batch")) opt->draft_batch = parsed;
        else if (!strcmp(arg, "--spec-prefill-draft-ctx")) {
            opt->draft_context = parsed;
            opt->draft_context_set = true;
        }
        else if (!strcmp(arg, "--spec-prefill-chunk")) opt->chunk = parsed;
        else if (!strcmp(arg, "--spec-prefill-lookahead")) opt->lookahead = parsed;
        else {
            if ((parsed & 1) == 0) {
                snprintf(err, errlen, "%s must be odd", arg);
                return DS4_SPEC_PREFILL_CLI_ERROR;
            }
            opt->pool = parsed;
        }
    } else if (!strcmp(arg, "--spec-prefill-min-bytes")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_SPEC_PREFILL_CLI_ERROR;
        char *end = NULL;
        errno = 0;
        unsigned long long parsed = strtoull(value, &end, 10);
        if (errno || !value[0] || !end || *end || parsed > SIZE_MAX) {
            snprintf(err, errlen, "invalid byte count for %s", arg);
            return DS4_SPEC_PREFILL_CLI_ERROR;
        }
        opt->min_bytes = (size_t)parsed;
    } else if (!strcmp(arg, "--spec-prefill-max-bytes")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        if (!value) return DS4_SPEC_PREFILL_CLI_ERROR;
        char *end = NULL;
        errno = 0;
        unsigned long long parsed = strtoull(value, &end, 10);
        if (errno || !value[0] || !end || *end || parsed > SIZE_MAX) {
            snprintf(err, errlen, "invalid byte count for %s", arg);
            return DS4_SPEC_PREFILL_CLI_ERROR;
        }
        opt->max_bytes = (size_t)parsed;
    } else if (!strcmp(arg, "--spec-prefill-delimiter")) {
        value = spec_need_arg(index, argc, argv, arg, err, errlen);
        if (!value || !value[0] || strlen(value) >= sizeof(opt->delimiter)) {
            snprintf(err, errlen,
                     "%s must be 1..%zu bytes", arg,
                     sizeof(opt->delimiter) - 1);
            return DS4_SPEC_PREFILL_CLI_ERROR;
        }
        snprintf(opt->delimiter, sizeof(opt->delimiter), "%s", value);
    } else {
        return DS4_SPEC_PREFILL_CLI_NO_MATCH;
    }

    opt->enabled = true;
    return DS4_SPEC_PREFILL_CLI_MATCHED;
}

static const char *spec_last_substring(const char *text, const char *needle) {
    const char *last = NULL;
    const char *at = text;
    size_t n = strlen(needle);
    while ((at = strstr(at, needle)) != NULL) {
        last = at;
        at += n;
    }
    return last;
}

static const char *spec_last_substring_before(const char *text,
                                               const char *limit,
                                               const char *needle) {
    const char *last = NULL;
    const char *at = text;
    const size_t n = strlen(needle);
    while (at < limit && (at = strstr(at, needle)) != NULL && at < limit) {
        last = at;
        at += n;
    }
    return last;
}

static const char QWEN_TURN_PREFIX[]      = "<\x7cim_start\x7c>";
static const char QWEN_USER_MARKER[]      = "<\x7cim_start\x7c>user";
static const char QWEN_ASSISTANT_MARKER[] = "<\x7cim_start\x7c>assistant";
static const ds4_hy4_tags SPEC_HY4_INTERNAL = DS4_HY4_TAGS_INIT(DS4_HY4_TK);
static const ds4_hy4_tags SPEC_HY4_OPENSOURCE = DS4_HY4_TAGS_INIT(DS4_HY4_TK_OPENSOURCE);

static const ds4_hy4_tags *spec_hy4_tags(const char *prompt) {
    if (!prompt) return &SPEC_HY4_INTERNAL;
    const char *os = strstr(prompt, SPEC_HY4_OPENSOURCE.start);
    const char *in = strstr(prompt, SPEC_HY4_INTERNAL.start);
    if (os && (!in || os < in))
        return &SPEC_HY4_OPENSOURCE;
    return &SPEC_HY4_INTERNAL;
}

static ds4_spec_prefill_syntax spec_detect_syntax(
        ds4_spec_prefill_syntax syntax, const char *prompt) {
    if (syntax != DS4_SPEC_PREFILL_SYNTAX_AUTO || !prompt) return syntax;
    if (!strncmp(prompt, "<｜begin▁of▁sentence｜>",
                 strlen("<｜begin▁of▁sentence｜>")))
        return DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK;
    if (!strncmp(prompt, "[gMASK]<sop>", strlen("[gMASK]<sop>")))
        return DS4_SPEC_PREFILL_SYNTAX_GLM;
    if (!strncmp(prompt, QWEN_TURN_PREFIX, strlen(QWEN_TURN_PREFIX)))
        return DS4_SPEC_PREFILL_SYNTAX_QWEN;
    if (!strncmp(prompt, SPEC_HY4_INTERNAL.system_turn, strlen(SPEC_HY4_INTERNAL.system_turn)) ||
        !strncmp(prompt, SPEC_HY4_OPENSOURCE.system_turn, strlen(SPEC_HY4_OPENSOURCE.system_turn)))
        return DS4_SPEC_PREFILL_SYNTAX_HY4;
    return DS4_SPEC_PREFILL_SYNTAX_AUTO;
}

static const char *spec_first_dynamic_marker(ds4_spec_prefill_syntax syntax,
                                              const char *prompt) {
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_QWEN)
        return strstr(prompt, QWEN_USER_MARKER);
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK)
        return strstr(prompt, "<｜User｜>");
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_GLM) {
        const char *user = strstr(prompt, "<|user|>");
        const char *observation = strstr(prompt, "<|observation|>");
        if (!user) return observation;
        if (!observation) return user;
        return user < observation ? user : observation;
    }
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_HY4) {
        const ds4_hy4_tags *tk = spec_hy4_tags(prompt);
        const char *user = strstr(prompt, tk->user_turn);
        const char *tool = strstr(prompt, tk->tool_turn);
        if (!user) return tool;
        if (!tool) return user;
        return user < tool ? user : tool;
    }
    return NULL;
}

static size_t spec_dynamic_marker_len(ds4_spec_prefill_syntax syntax,
                                      const char *prompt,
                                      const char *marker) {
    if (!marker) return 0;
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_QWEN)
        return strlen(QWEN_USER_MARKER);
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_GLM &&
        !strncmp(marker, "<|observation|>", strlen("<|observation|>")))
        return strlen("<|observation|>");
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_HY4) {
        const ds4_hy4_tags *tk = spec_hy4_tags(prompt);
        return !strncmp(marker, tk->tool_turn, strlen(tk->tool_turn)) ?
            strlen(tk->tool_turn) : strlen(tk->user_turn);
    }
    return syntax == DS4_SPEC_PREFILL_SYNTAX_GLM ?
        strlen("<|user|>") : strlen("<｜User｜>");
}

size_t ds4_spec_prefill_source_bytes_for_syntax(
        ds4_spec_prefill_syntax syntax, const char *prompt) {
    if (!prompt) return 0;
    syntax = spec_detect_syntax(syntax, prompt);
    const char *marker = spec_first_dynamic_marker(syntax, prompt);
    const char *assistant = syntax == DS4_SPEC_PREFILL_SYNTAX_GLM ?
        "<|assistant|>" : syntax == DS4_SPEC_PREFILL_SYNTAX_HY4 ?
        spec_hy4_tags(prompt)->assistant_turn : "<｜Assistant｜>";
    const char *a = spec_last_substring(prompt,
        syntax == DS4_SPEC_PREFILL_SYNTAX_QWEN ? QWEN_ASSISTANT_MARKER :
                                                 assistant);
    const size_t marker_len = spec_dynamic_marker_len(syntax, prompt, marker);
    if (marker && a && a >= marker + marker_len)
        return (size_t)(a - (marker + marker_len));
    return strlen(prompt);
}

size_t ds4_spec_prefill_source_bytes(const char *prompt) {
    return ds4_spec_prefill_source_bytes_for_syntax(
        DS4_SPEC_PREFILL_SYNTAX_AUTO, prompt);
}

size_t ds4_spec_prefill_eligible_bytes(
        const ds4_spec_prefill_options *opt, const char *prompt) {
    if (!opt || !prompt) return 0;
    const size_t prompt_bytes = strlen(prompt);
    if (opt->protect_prefix_bytes >= prompt_bytes) return 0;

    const ds4_spec_prefill_syntax syntax =
        spec_detect_syntax(opt->syntax, prompt);
    const char *assistant = syntax == DS4_SPEC_PREFILL_SYNTAX_GLM ?
        "<|assistant|>" : syntax == DS4_SPEC_PREFILL_SYNTAX_HY4 ?
        spec_hy4_tags(prompt)->assistant_turn : "<｜Assistant｜>";
    const char *a = spec_last_substring(prompt,
        syntax == DS4_SPEC_PREFILL_SYNTAX_QWEN ? QWEN_ASSISTANT_MARKER :
                                                 assistant);
    const char *start_marker = NULL;
    size_t marker_len = 0;
    if (syntax == DS4_SPEC_PREFILL_SYNTAX_GLM) {
        static const char user[] = "<|user|>";
        static const char observation[] = "<|observation|>";
        const char *u = a ? spec_last_substring_before(prompt, a, user) : NULL;
        const char *o = a ? spec_last_substring_before(prompt, a, observation) : NULL;
        if (opt->last_message_only) {
            start_marker = !u ? o : (!o ? u : (u > o ? u : o));
        } else {
            start_marker = spec_first_dynamic_marker(syntax, prompt);
        }
    } else if (syntax == DS4_SPEC_PREFILL_SYNTAX_QWEN) {
        const char *u = a ? spec_last_substring_before(prompt, a,
                                                       QWEN_USER_MARKER) : NULL;
        start_marker = opt->last_message_only ?
            u : strstr(prompt, QWEN_USER_MARKER);
    } else if (syntax == DS4_SPEC_PREFILL_SYNTAX_HY4) {
        const ds4_hy4_tags *tk = spec_hy4_tags(prompt);
        const char *u = a ? spec_last_substring_before(prompt, a,
                                                       tk->user_turn) : NULL;
        const char *t = a ? spec_last_substring_before(prompt, a,
                                                       tk->tool_turn) : NULL;
        start_marker = opt->last_message_only ?
            (!u ? t : (!t ? u : (u > t ? u : t))) :
            spec_first_dynamic_marker(syntax, prompt);
    } else if (syntax == DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK) {
        static const char user[] = "<｜User｜>";
        start_marker = a && opt->last_message_only ?
            spec_last_substring_before(prompt, a, user) : strstr(prompt, user);
    }
    marker_len = spec_dynamic_marker_len(syntax, prompt, start_marker);
    if (!a || !start_marker || a < start_marker + marker_len)
        return prompt_bytes - opt->protect_prefix_bytes;
    size_t start = (size_t)((start_marker + marker_len) - prompt);
    size_t end = (size_t)(a - prompt);
    if (start < opt->protect_prefix_bytes) start = opt->protect_prefix_bytes;
    return end > start ? end - start : 0;
}

static pthread_mutex_t spec_native_mu = PTHREAD_MUTEX_INITIALIZER;

void ds4_spec_prefill_shutdown(void) {
    pthread_mutex_lock(&spec_native_mu);
    const ds4_spec_prefill_backend_ops *ops = spec_native_ops();
    for (int i = 0; i < SPEC_NATIVE_MAX_SLOTS; i++) {
        if (spec_native_handle[i]) {
            if (ops) ops->close(spec_native_handle[i]);
            spec_native_handle[i] = NULL;
        }
    }
    pthread_mutex_unlock(&spec_native_mu);
}

ds4_spec_prefill_result ds4_spec_prefill_compress(
        const ds4_spec_prefill_options *opt,
        const char *prompt,
        const char *system,
        char **compressed,
        ds4_spec_prefill_stats *stats,
        char *err,
        size_t errlen) {
    if (compressed) *compressed = NULL;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (!opt || !opt->enabled || !prompt || !compressed) {
        if (err && errlen) snprintf(err, errlen, "invalid speculative prefill request");
        return DS4_SPEC_PREFILL_ERROR;
    }
    if (opt->protected_range_count && !opt->protected_ranges) {
        if (err && errlen) snprintf(err, errlen,
                                    "missing protected prompt ranges");
        return DS4_SPEC_PREFILL_ERROR;
    }

    ds4_spec_prefill_options nopt = *opt;
    ds4_spec_prefill_resolve_paths(&nopt);
    opt = &nopt;
    if (!opt->enabled) {
        if (stats) { stats->skipped = true; stats->backend_unavailable = true; }
        return DS4_SPEC_PREFILL_OK;
    }

    const size_t input_bytes = strlen(prompt);
    const size_t source_bytes = ds4_spec_prefill_eligible_bytes(opt, prompt);
    if (stats) {
        stats->input_bytes = input_bytes;
        stats->source_bytes = source_bytes;
    }
    if (source_bytes < opt->min_bytes) {
        if (stats) stats->skipped = true;
        return DS4_SPEC_PREFILL_OK;
    }
    if (opt->max_bytes && source_bytes > opt->max_bytes) {
        if (stats) { stats->skipped = true; stats->over_max = true; }
        fprintf(stderr,
                "ds4-spec-prefill: eligible %zu bytes exceeds the %zu-byte cost "
                "ceiling; the draft's quadratic prefill would cost more than it "
                "saves, so the target prompt is unchanged\n",
                source_bytes, opt->max_bytes);
        return DS4_SPEC_PREFILL_OK;
    }
    if (opt->cancel && opt->cancel(opt->cancel_ud)) {
        if (err && errlen) snprintf(err, errlen, "interrupted");
        return DS4_SPEC_PREFILL_CANCELLED;
    }

    const ds4_spec_prefill_backend_ops *ops = spec_native_ops();
    if (!ops) {
        if (stats) stats->backend_unavailable = true;
        snprintf(err, errlen, "native speculative prefill backend is not "
                 "linked into this binary (CPU build?)");
        return DS4_SPEC_PREFILL_ERROR;
    }
    struct stat nst;
    if (stat(opt->draft_model, &nst) != 0 || !S_ISREG(nst.st_mode)) {
        if (stats) stats->backend_unavailable = true;
        snprintf(err, errlen, "native draft model is unavailable: %s",
                 opt->draft_model);
        return DS4_SPEC_PREFILL_ERROR;
    }

    pthread_mutex_lock(&spec_native_mu);
    const int key = spec_native_key(opt);
    if (spec_native_handle[key] &&
        !spec_native_options_match(&spec_native_opt[key], opt)) {
        ops->close(spec_native_handle[key]);
        spec_native_handle[key] = NULL;
    }
    if (!spec_native_handle[key]) {
        spec_native_handle[key] = ops->open(opt, err, errlen);
        if (spec_native_handle[key]) spec_native_opt[key] = *opt;
    }
    int use = key;
    if (!spec_native_handle[use] && key != 0) {
        fprintf(stderr, "[sp-native] slot %d draft runtime unavailable; "
                "falling back to the shared runtime\n", key);
        use = 0;
        if (!spec_native_handle[0]) {
            spec_native_handle[0] = ops->open(opt, err, errlen);
            if (spec_native_handle[0]) spec_native_opt[0] = *opt;
        }
    }
    if (!spec_native_handle[use]) {
        pthread_mutex_unlock(&spec_native_mu);
        if (err && !err[0])
            snprintf(err, errlen, "failed to open native draft lifecycle");
        return DS4_SPEC_PREFILL_ERROR;
    }
    double t0 = spec_now_sec();
    ds4_spec_prefill_result rc = ops->run(spec_native_handle[use], opt, prompt,
                                          system, compressed, stats,
                                          err, errlen);
    if (stats) stats->seconds = spec_now_sec() - t0;
    pthread_mutex_unlock(&spec_native_mu);
    if (rc == DS4_SPEC_PREFILL_OK) {
        if (!*compressed) {
            if (stats) stats->skipped = true;
        } else {
            size_t out = strlen(*compressed);
            if (stats) stats->output_bytes = out;
            if (out == input_bytes &&
                memcmp(*compressed, prompt, input_bytes) == 0) {
                free(*compressed);
                *compressed = NULL;
                if (stats) stats->skipped = true;
            }
        }
    }
    return rc;
}

#define SPEC_GGUF_TYPE_UINT32 4
#define SPEC_GGUF_TYPE_STRING 8
#define SPEC_GGUF_TYPE_ARRAY  9
#define SPEC_GGUF_TYPE_UINT64 10
#define SPEC_TOK_GRAMMAR_N 9

static const char *const spec_grammar_tokens[SPEC_TOK_GRAMMAR_N] = {
    "<" "\x7c" "endoftext" "\x7c" ">",
    "<" "\x7c" "im_start" "\x7c" ">",
    "<" "\x7c" "im_end" "\x7c" ">",
    "<" "tool_call" ">", "</" "tool_call" ">",
    "<" "tool_response" ">", "</" "tool_response" ">",
    "<" "think" ">", "</" "think" ">",
};
static const char *const spec_grammar_names[SPEC_TOK_GRAMMAR_N] = {
    "end of text", "turn opener", "turn closer", "tool call open",
    "tool call close", "tool result open", "tool result close",
    "thinking open", "thinking close",
};

typedef struct {
    bool readable;
    bool has_tokens;
    bool has_merges;
    char pre[64];
    uint64_t token_count;
    uint64_t merge_count;
    uint64_t merge_hash;
    uint64_t *token_hash;
    int grammar_id[SPEC_TOK_GRAMMAR_N];
} spec_tokenizer;

static uint64_t spec_fnv(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ULL; }
    return h;
}

static uint64_t spec_fnv_mix(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; i++) { h ^= (v >> (8 * i)); h *= 0x100000001b3ULL; }
    return h;
}

static bool spec_read_u32(FILE *f, uint32_t *v) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return false;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
         ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return true;
}

static bool spec_read_u64(FILE *f, uint64_t *v) {
    unsigned char b[8];
    if (fread(b, 1, 8, f) != 8) return false;
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) r |= (uint64_t)b[i] << (8 * i);
    *v = r;
    return true;
}

static bool spec_read_str(FILE *f, char **out, size_t *len) {
    uint64_t n = 0;
    if (!spec_read_u64(f, &n) || n > (1ULL << 26)) return false;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return false;
    if (n && fread(s, 1, (size_t)n, f) != n) { free(s); return false; }
    s[n] = 0;
    *out = s;
    *len = (size_t)n;
    return true;
}

static bool spec_skip_value(FILE *f, uint32_t type, int depth) {
    static const uint8_t width[13] = {
        1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
    };
    if (type == SPEC_GGUF_TYPE_STRING) {
        uint64_t n = 0;
        return spec_read_u64(f, &n) && !fseek(f, (long)n, SEEK_CUR);
    }
    if (type == SPEC_GGUF_TYPE_ARRAY) {
        uint32_t elem = 0;
        uint64_t count = 0;
        if (!spec_read_u32(f, &elem) || !spec_read_u64(f, &count)) return false;
        if (depth >= 4) return false;
        if (elem != SPEC_GGUF_TYPE_ARRAY && elem < 13 && width[elem])
            return !fseek(f, (long)(count * width[elem]), SEEK_CUR);
        for (uint64_t i = 0; i < count; i++)
            if (!spec_skip_value(f, elem, depth + 1)) return false;
        return true;
    }
    if (type >= 13 || !width[type]) return false;
    return !fseek(f, width[type], SEEK_CUR);
}

static bool spec_gguf_u32(const char *path, const char *key, uint32_t *out) {
    if (!path || !key || !out) return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    bool found = false;
    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4) &&
        spec_read_u32(f, &version) && version >= 3 &&
        spec_read_u64(f, &n_tensors) && spec_read_u64(f, &n_kv)) {
        for (uint64_t i = 0; i < n_kv; i++) {
            char *k = NULL;
            size_t klen = 0;
            uint32_t type = 0;
            if (!spec_read_str(f, &k, &klen) || !spec_read_u32(f, &type)) {
                free(k);
                break;
            }
            const bool match = !strcmp(k, key);
            free(k);
            if (match) {
                if (type == SPEC_GGUF_TYPE_UINT32) {
                    found = spec_read_u32(f, out);
                } else if (type == SPEC_GGUF_TYPE_UINT64) {
                    uint64_t wide = 0;
                    found = spec_read_u64(f, &wide) && wide <= 0xffffffffULL;
                    if (found) *out = (uint32_t)wide;
                }
                break;
            }
            if (!spec_skip_value(f, type, 0)) break;
        }
    }
    fclose(f);
    return found;
}

static void spec_tokenizer_scan(const char *path, spec_tokenizer *t) {
    memset(t, 0, sizeof(*t));
    for (int g = 0; g < SPEC_TOK_GRAMMAR_N; g++) t->grammar_id[g] = -1;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) ||
        !spec_read_u32(f, &version) || !spec_read_u64(f, &n_tensors) ||
        !spec_read_u64(f, &n_kv) || version < 3) {
        fclose(f);
        return;
    }
    t->readable = true;
    for (uint64_t i = 0; i < n_kv; i++) {
        char *key = NULL;
        size_t klen = 0;
        uint32_t type = 0;
        if (!spec_read_str(f, &key, &klen) || !spec_read_u32(f, &type)) {
            free(key);
            break;
        }
        const bool is_pre = !strcmp(key, "tokenizer.ggml.pre");
        const bool is_tokens = !strcmp(key, "tokenizer.ggml.tokens");
        const bool is_merges = !strcmp(key, "tokenizer.ggml.merges");
        free(key);
        bool handled = false;
        if (is_pre && type == SPEC_GGUF_TYPE_STRING) {
            char *v = NULL;
            size_t n = 0;
            if (spec_read_str(f, &v, &n)) {
                snprintf(t->pre, sizeof t->pre, "%s", v);
                free(v);
                handled = true;
            }
        } else if ((is_tokens || is_merges) && type == SPEC_GGUF_TYPE_ARRAY) {
            uint32_t elem = 0;
            uint64_t count = 0;
            if (spec_read_u32(f, &elem) && spec_read_u64(f, &count) &&
                elem == SPEC_GGUF_TYPE_STRING && count <= (1ULL << 24)) {
                uint64_t *hashes = is_tokens ? (uint64_t *)malloc(
                    sizeof(uint64_t) * (size_t)(count ? count : 1)) : NULL;
                uint64_t h = 1469598103934665603ULL;
                uint64_t done = 0;
                for (uint64_t j = 0; j < count; j++) {
                    char *s = NULL;
                    size_t n = 0;
                    if (!spec_read_str(f, &s, &n)) break;
                    const uint64_t sh = spec_fnv(s, n);
                    h = spec_fnv_mix(spec_fnv_mix(h, sh), (uint64_t)n);
                    if (hashes) hashes[j] = sh;
                    if (is_tokens && s[0] == '<') {
                        for (int g = 0; g < SPEC_TOK_GRAMMAR_N; g++) {
                            if (t->grammar_id[g] < 0 && n ==
                                    strlen(spec_grammar_tokens[g]) &&
                                !memcmp(s, spec_grammar_tokens[g], n))
                                t->grammar_id[g] = (int)j;
                        }
                    }
                    free(s);
                    done = j + 1;
                }
                if (is_tokens) {
                    t->has_tokens = true;
                    t->token_count = done;
                    t->token_hash = hashes;
                } else {
                    t->has_merges = true;
                    t->merge_count = done;
                    t->merge_hash = h;
                }
                handled = true;
            }
        }
        if (handled) continue;
        if (!spec_skip_value(f, type, 0)) break;
    }
    fclose(f);
}

ds4_spec_tokenizer_check ds4_spec_prefill_check_tokenizers(
        const char *draft_model, const char *target_model,
        char *msg, size_t msglen) {
    if (msg && msglen) msg[0] = 0;
    if (!draft_model || !draft_model[0] || !target_model || !target_model[0])
        return DS4_SPEC_TOKENIZERS_UNKNOWN;

    spec_tokenizer d, t;
    spec_tokenizer_scan(draft_model, &d);
    spec_tokenizer_scan(target_model, &t);

    ds4_spec_tokenizer_check rc = DS4_SPEC_TOKENIZERS_UNKNOWN;
    if (!d.readable || !t.readable) {
        snprintf(msg, msglen, "cannot read the GGUF header of %s; tokenizer "
                 "compatibility is unverified",
                 !d.readable ? draft_model : target_model);
    } else if (!d.has_tokens || !t.has_tokens || !d.pre[0] || !t.pre[0]) {
        snprintf(msg, msglen, "%s GGUF carries no tokenizer metadata; "
                 "compatibility is unverified",
                 !d.has_tokens ? "draft" : "target");
    } else if (strcmp(d.pre, t.pre) != 0) {
        rc = DS4_SPEC_TOKENIZERS_CROSS_FAMILY;
        snprintf(msg, msglen, "draft and target are different tokenizer "
                 "families (pre-tokenizer \"%s\" versus \"%s\"); the draft "
                 "compresses bytes only and no token identity is assumed",
                 d.pre, t.pre);
    } else if (!d.has_merges || !t.has_merges) {
        snprintf(msg, msglen, "the %s GGUF carries no BPE merge table; "
                 "compatibility is unverified",
                 d.has_merges ? "target" : "draft");
    } else if (d.merge_count != t.merge_count || d.merge_hash != t.merge_hash) {
        rc = DS4_SPEC_TOKENIZERS_MISMATCH;
        snprintf(msg, msglen, "draft and target share the \"%s\" pre-tokenizer "
                 "but their BPE merge tables differ (%llu versus %llu "
                 "entries); the draft would score a different token sequence "
                 "than the target reads",
                 d.pre, (unsigned long long)d.merge_count,
                 (unsigned long long)t.merge_count);
    } else if (d.token_count != t.token_count) {
        rc = DS4_SPEC_TOKENIZERS_MISMATCH;
        snprintf(msg, msglen, "draft and target vocabularies differ in size "
                 "(%llu versus %llu entries)", (unsigned long long)d.token_count,
                 (unsigned long long)t.token_count);
    } else {
        char bad[256] = "";
        size_t used = 0;
        for (int g = 0; g < SPEC_TOK_GRAMMAR_N; g++) {
            if (d.grammar_id[g] == t.grammar_id[g]) continue;
            if (used)
                used += (size_t)snprintf(bad + used, sizeof(bad) - used, ", ");
            used += (size_t)snprintf(bad + used, sizeof(bad) - used,
                                     "%s (%lld/%lld)", spec_grammar_names[g],
                                     (long long)d.grammar_id[g],
                                     (long long)t.grammar_id[g]);
        }
        if (bad[0]) {
            rc = DS4_SPEC_TOKENIZERS_MISMATCH;
            snprintf(msg, msglen, "draft and target disagree about the chat "
                     "grammar ids: %s", bad);
        } else {
            uint64_t diff = 0;
            for (uint64_t i = 0; i < d.token_count; i++)
                if (d.token_hash[i] != t.token_hash[i]) diff++;
            rc = DS4_SPEC_TOKENIZERS_MATCH;
            snprintf(msg, msglen, "draft and target share one tokenizer "
                     "(pre-tokenizer \"%s\", %llu ids, %llu merges, "
                     "%llu non-grammar slots differ)", d.pre,
                     (unsigned long long)d.token_count,
                     (unsigned long long)d.merge_count,
                     (unsigned long long)diff);
        }
    }
    free(d.token_hash);
    free(t.token_hash);
    return rc;
}

bool ds4_spec_prefill_tokenizer_gate(const ds4_spec_prefill_options *opt,
                                     const char *target_model,
                                     char *msg, size_t msglen) {
    if (msg && msglen) msg[0] = 0;
    if (!opt || !opt->enabled || !opt->draft_model[0]) return true;
    return ds4_spec_prefill_check_tokenizers(opt->draft_model, target_model,
                                             msg, msglen) !=
        DS4_SPEC_TOKENIZERS_MISMATCH;
}
