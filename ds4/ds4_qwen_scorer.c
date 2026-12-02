#include "ds4_qwen_scorer.h"
#include "ds4.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static const char M_BOS[]        = "<" "\xef\xbd\x9c" "begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c" ">";
static const char M_USER[]       = "<" "\xef\xbd\x9c" "User" "\xef\xbd\x9c" ">";
static const char M_ASSISTANT[]  = "<" "\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c" ">";
static const char M_EOS[]        = "<" "\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c" ">";
static const char M_TOOL_RESULT_OPEN[]  = "<tool_result>";
static const char M_TOOL_RESULT_CLOSE[] = "</tool_result>";
static const char M_GLM_PREFIX[]        = "[gMASK]<sop>";
static const char M_GLM_SYSTEM[]        = "<|system|>";
static const char M_GLM_USER[]          = "<|user|>";
static const char M_GLM_ASSISTANT[]     = "<|assistant|>";
static const char M_GLM_OBSERVATION[]   = "<|observation|>";
static const char M_GLM_TOOL_RESPONSE_OPEN[]  = "<tool_response>";
static const char M_GLM_TOOL_RESPONSE_CLOSE[] = "</tool_response>";

static const char M_QWEN_IM_START[]   = "<\x7cim_start\x7c>";
static const char M_QWEN_IM_END[]     = "<\x7cim_end\x7c>";
static const char M_QWEN_SYSTEM[]     = "<\x7cim_start\x7c>system";
static const char M_QWEN_USER[]       = "<\x7cim_start\x7c>user";
static const char M_QWEN_ASSISTANT[]  = "<\x7cim_start\x7c>assistant";
static const char M_QWEN_CALL_OPEN[]  = "<" "tool_call" ">";
static const char M_QWEN_CALL_CLOSE[] = "</" "tool_call" ">";

static const ds4_hy4_tags QWEN_HY4_INTERNAL = DS4_HY4_TAGS_INIT(DS4_HY4_TK);
static const ds4_hy4_tags QWEN_HY4_OPENSOURCE = DS4_HY4_TAGS_INIT(DS4_HY4_TK_OPENSOURCE);

static const ds4_hy4_tags *qwen_hy4_tags(const char *prompt, size_t len) {
    const size_t ml = strlen(QWEN_HY4_OPENSOURCE.system_turn);
    if (prompt && len >= ml && memcmp(prompt, QWEN_HY4_OPENSOURCE.system_turn, ml) == 0)
        return &QWEN_HY4_OPENSOURCE;
    return &QWEN_HY4_INTERNAL;
}

static size_t slen(const char *s) { return s ? strlen(s) : 0; }

static bool starts_with_at(const char *s, size_t pos, size_t len,
                           const char *marker) {
    size_t ml = slen(marker);
    if (pos + ml > len) return false;
    return memcmp(s + pos, marker, ml) == 0;
}

static size_t find_from(const char *s, size_t pos, size_t len,
                        const char *marker) {
    size_t ml = slen(marker);
    if (ml == 0 || pos > len) return (size_t)-1;
    for (size_t i = pos; i + ml <= len; i++)
        if (memcmp(s + i, marker, ml) == 0) return i;
    return (size_t)-1;
}

static size_t rfind_at_most(const char *s, size_t pos, size_t len,
                            const char *marker) {
    size_t ml = slen(marker);
    if (ml == 0 || pos > len) return (size_t)-1;
    size_t start = pos < len ? pos : len;
    if (start >= ml) {
        for (size_t i = start - ml + 1; i-- > 0;)
            if (memcmp(s + i, marker, ml) == 0) return i;
    }
    return (size_t)-1;
}

static size_t find_bytes_from(const char *s, size_t pos, size_t len,
                              const char *needle, size_t needle_len) {
    if (!needle_len || pos > len) return (size_t)-1;
    for (size_t i = pos; i + needle_len <= len; i++)
        if (memcmp(s + i, needle, needle_len) == 0) return i;
    return (size_t)-1;
}

static size_t count_bytes(const char *s, size_t len,
                          const char *needle, size_t needle_len) {
    size_t count = 0;
    if (!needle_len) return 0;
    for (size_t i = 0; i + needle_len <= len; i++)
        if (memcmp(s + i, needle, needle_len) == 0) count++;
    return count;
}

typedef struct { size_t at; const char *marker; } role_hit;

static role_hit next_role(const char *s, size_t len, size_t start,
                          const char *const *markers, size_t nmarkers) {
    role_hit best = { (size_t)-1, NULL };
    for (size_t k = 0; k < nmarkers; k++) {
        size_t at = find_from(s, start, len, markers[k]);
        if (at != (size_t)-1 && (best.at == (size_t)-1 || at < best.at)) {
            best.at = at;
            best.marker = markers[k];
        }
    }
    return best;
}

static role_hit next_glm_role(const char *s, size_t len, size_t start,
                              const char *const *markers, size_t nmarkers) {
    role_hit best = { (size_t)-1, NULL };
    for (size_t k = 0; k < nmarkers; k++) {
        const char *mk = markers[k];
        size_t at = find_from(s, start, len, mk);
        while (at != (size_t)-1) {
            size_t payload = at + slen(mk);
            bool credible = true;
            if (mk == M_GLM_OBSERVATION)
                credible = starts_with_at(s, payload, len, M_GLM_TOOL_RESPONSE_OPEN);
            else if (mk == M_GLM_ASSISTANT)
                credible = starts_with_at(s, payload, len, "<think>");
            if (credible) {
                if (best.at == (size_t)-1 || at < best.at) {
                    best.at = at;
                    best.marker = mk;
                }
                break;
            }
            at = find_from(s, at + slen(mk), len, mk);
        }
    }
    return best;
}

static size_t wrapped_run_end(const char *s, size_t len, size_t content_start,
                              const char *open, const char *close) {
    if (!starts_with_at(s, content_start, len, open))
        return (size_t)-1;
    size_t pos = content_start;
    while (starts_with_at(s, pos, len, open)) {
        size_t payload_start = pos + slen(open);
        size_t payload_end = find_from(s, payload_start, len, close);
        if (payload_end == (size_t)-1) return (size_t)-2;
        pos = payload_end + slen(close);
    }
    return pos;
}

static size_t tool_result_user_end(const char *s, size_t len, size_t content_start) {
    size_t pos = wrapped_run_end(s, len, content_start,
                                 M_TOOL_RESULT_OPEN, M_TOOL_RESULT_CLOSE);
    if (pos == (size_t)-1 || pos == (size_t)-2) return pos;
    if (!(starts_with_at(s, pos, len, M_ASSISTANT) ||
          starts_with_at(s, pos, len, M_USER)))
        return (size_t)-2;
    return pos;
}

static size_t glm_observation_end(const char *s, size_t len, size_t content_start) {
    size_t pos = wrapped_run_end(s, len, content_start,
                                 M_GLM_TOOL_RESPONSE_OPEN, M_GLM_TOOL_RESPONSE_CLOSE);
    if (pos == (size_t)-1 || pos == (size_t)-2) return (size_t)-2;
    if (!(starts_with_at(s, pos, len, M_GLM_ASSISTANT) ||
          starts_with_at(s, pos, len, M_GLM_USER)))
        return (size_t)-2;
    return pos;
}

static size_t hy4_tool_turn_end(const char *s, size_t len, size_t content_start,
                                const ds4_hy4_tags *tk) {
    size_t pos = wrapped_run_end(s, len, content_start,
                                 tk->tool_response_start, tk->tool_response_end);
    if (pos == (size_t)-1 || pos == (size_t)-2) return (size_t)-2;
    if (!starts_with_at(s, pos, len, tk->end)) return (size_t)-2;
    return pos;
}

static int msg_push(ds4_qwen_parsed *p, ds4_qwen_role role,
                    const char *content, size_t content_len,
                    size_t target_start, size_t target_end, bool pinned) {
    if (p->n_messages == p->cap) {
        int ncap = p->cap ? p->cap * 2 : 8;
        ds4_qwen_message *nm = (ds4_qwen_message *)realloc(
            p->messages, (size_t)ncap * sizeof(ds4_qwen_message));
        if (!nm) return -1;
        p->messages = nm;
        p->cap = ncap;
    }
    ds4_qwen_message *m = &p->messages[p->n_messages++];
    char *copy = NULL;
    if (content && content_len) {
        copy = (char *)malloc(content_len + 1);
        if (!copy) return -1;
        memcpy(copy, content, content_len);
        copy[content_len] = '\0';
    }
    m->role = role;
    m->content = copy;
    m->content_len = content_len;
    m->target_start = target_start;
    m->target_end = target_end;
    m->pinned = pinned;
    m->draft_start = 0;
    m->draft_end = 0;
    m->draft_token_indices = NULL;
    m->n_draft_tokens = 0;
    return 0;
}

static int parse_deepseek(const char *prompt, size_t len, ds4_qwen_parsed *parsed) {
    if (!(starts_with_at(prompt, 0, len, M_BOS) &&
          find_from(prompt, 0, len, M_USER) != (size_t)-1 &&
          find_from(prompt, 0, len, M_ASSISTANT) != (size_t)-1))
        return -1;

    size_t first_user = find_from(prompt, 0, len, M_USER);
    char *system = (char *)malloc(first_user + 1);
    if (!system) return -1;
    memcpy(system, prompt + slen(M_BOS), first_user - slen(M_BOS));
    system[first_user - slen(M_BOS)] = '\0';
    parsed->system = system;

    size_t pos = first_user;
    while (pos < len) {
        if (starts_with_at(prompt, pos, len, M_EOS)) {
            pos += slen(M_EOS);
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_USER)) {
            size_t content_start = pos + slen(M_USER);
            size_t content_end = tool_result_user_end(prompt, len, content_start);
            if (content_end == (size_t)-1) {
                role_hit hit = next_role(prompt, len, content_start,
                                         (const char *const[]){ M_USER, M_ASSISTANT }, 2);
                content_end = hit.at;
            }
            if (content_end == (size_t)-1 || content_end == (size_t)-2)
                return -1;
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         content_end - content_start, content_start, content_end, false))
                return -1;
            pos = content_end;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_ASSISTANT)) {
            size_t content_start = pos + slen(M_ASSISTANT);
            size_t content_end = find_from(prompt, content_start, len, M_EOS);
            if (content_end == (size_t)-1) { pos = len; break; }
            if (msg_push(parsed, DS4_QWEN_ROLE_ASSISTANT, prompt + content_start,
                         content_end - content_start, content_start, content_end, false))
                return -1;
            pos = content_end + slen(M_EOS);
            continue;
        }
        size_t next_user = find_from(prompt, pos, len, M_USER);
        if (next_user == (size_t)-1) return -1;
        if (next_user > pos) {
            if (msg_push(parsed, DS4_QWEN_ROLE_SYSTEM, prompt + pos,
                         next_user - pos, pos, next_user, true))
                return -1;
        }
        pos = next_user;
    }

    if (parsed->n_messages == 0) return -1;
    parsed->format = "deepseek";
    return 0;
}

static int system_append(char **sys, size_t *sys_len, size_t *sys_cap,
                         const char *text, size_t n) {
    if (*sys_len + n + 2 + 1 > *sys_cap) {
        size_t cap = (*sys_len + n + 2) * 2;
        char *ns = (char *)realloc(*sys, cap);
        if (!ns) return -1;
        *sys = ns;
        *sys_cap = cap;
    }
    if (*sys_len) { (*sys)[(*sys_len)++] = '\n'; (*sys)[(*sys_len)++] = '\n'; }
    memcpy(*sys + *sys_len, text, n);
    *sys_len += n;
    return 0;
}

static int parse_glm(const char *prompt, size_t len, ds4_qwen_parsed *parsed) {
    if (!(starts_with_at(prompt, 0, len, M_GLM_PREFIX) &&
          find_from(prompt, 0, len, M_GLM_ASSISTANT) != (size_t)-1))
        return -1;

    size_t sys_cap = 64, sys_len = 0;
    char *sys = (char *)malloc(sys_cap);
    if (!sys) return -1;

    size_t pos = slen(M_GLM_PREFIX);
    bool saw_dynamic = false;
    while (pos < len) {
        if (starts_with_at(prompt, pos, len, M_GLM_SYSTEM)) {
            size_t content_start = pos + slen(M_GLM_SYSTEM);
            role_hit hit = next_glm_role(prompt, len, content_start,
                (const char *const[]){ M_GLM_SYSTEM, M_GLM_USER, M_GLM_ASSISTANT,
                                       M_GLM_OBSERVATION }, 4);
            if (hit.at == (size_t)-1) { free(sys); return -1; }
            size_t content_end = hit.at;
            if (saw_dynamic) {
                if (msg_push(parsed, DS4_QWEN_ROLE_SYSTEM, prompt + content_start,
                             content_end - content_start, content_start, content_end, true)) {
                    free(sys); return -1;
                }
            } else if (system_append(&sys, &sys_len, &sys_cap,
                                     prompt + content_start,
                                     content_end - content_start)) {
                free(sys); return -1;
            }
            pos = content_end;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_GLM_USER)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(M_GLM_USER);
            role_hit hit = next_glm_role(prompt, len, content_start,
                                         (const char *const[]){ M_GLM_USER, M_GLM_ASSISTANT }, 2);
            if (hit.at == (size_t)-1) { free(sys); return -1; }
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         hit.at - content_start, content_start, hit.at, false)) {
                free(sys); return -1;
            }
            pos = hit.at;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_GLM_OBSERVATION)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(M_GLM_OBSERVATION);
            size_t content_end = glm_observation_end(prompt, len, content_start);
            if (content_end == (size_t)-2) { free(sys); return -1; }
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         content_end - content_start, content_start, content_end, false)) {
                free(sys); return -1;
            }
            pos = content_end;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_GLM_ASSISTANT)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(M_GLM_ASSISTANT);
            role_hit hit = next_glm_role(prompt, len, content_start,
                (const char *const[]){ M_GLM_SYSTEM, M_GLM_USER, M_GLM_ASSISTANT,
                                       M_GLM_OBSERVATION }, 4);
            if (hit.at == (size_t)-1) { pos = len; break; }
            if (msg_push(parsed, DS4_QWEN_ROLE_ASSISTANT, prompt + content_start,
                         hit.at - content_start, content_start, hit.at, false)) {
                free(sys); return -1;
            }
            pos = hit.at;
            continue;
        }
        free(sys);
        return -1;
    }

    if (parsed->n_messages == 0) { free(sys); return -1; }
    if (sys_len + 1 > sys_cap) {
        char *ns = (char *)realloc(sys, sys_len + 1);
        if (!ns) { free(sys); return -1; }
        sys = ns;
    }
    sys[sys_len] = '\0';
    parsed->system = sys;
    parsed->format = "glm";
    return 0;
}

static size_t qwen_tool_response_end(const char *s, size_t len,
                                     size_t content_start) {
    static const char open[]  = "<" "tool_response" ">";
    static const char close[] = "</" "tool_response" ">";
    size_t pos = content_start;
    if (pos < len && s[pos] == '\n') pos++;
    if (!starts_with_at(s, pos, len, open)) return (size_t)-1;
    while (starts_with_at(s, pos, len, open)) {
        size_t payload = pos + slen(open);
        size_t at = find_from(s, payload, len, close);
        if (at == (size_t)-1) return (size_t)-2;
        pos = at + slen(close);
        if (pos < len && s[pos] == '\n') pos++;
    }
    return pos;
}

static int parse_qwen(const char *prompt, size_t len, ds4_qwen_parsed *parsed) {
    static const char *const roles[] = {
        M_QWEN_SYSTEM, M_QWEN_USER, M_QWEN_ASSISTANT,
    };
    const size_t nroles = sizeof(roles) / sizeof(roles[0]);

    if (!starts_with_at(prompt, 0, len, M_QWEN_IM_START) ||
        find_from(prompt, 0, len, M_QWEN_ASSISTANT) == (size_t)-1)
        return -1;

    parsed->system = (char *)calloc(1, 1);
    if (!parsed->system) return -1;

    size_t pos = 0;
    while (pos < len) {
        if (starts_with_at(prompt, pos, len, M_QWEN_SYSTEM)) {
            size_t content_start = pos + slen(M_QWEN_SYSTEM);
            role_hit hit = next_role(prompt, len, content_start, roles, nroles);
            size_t content_end = hit.at == (size_t)-1 ? len : hit.at;
            if (msg_push(parsed, DS4_QWEN_ROLE_SYSTEM, prompt + content_start,
                         content_end - content_start, content_start,
                         content_end, true))
                return -1;
            pos = content_end;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_QWEN_USER)) {
            size_t content_start = pos + slen(M_QWEN_USER);
            size_t content_end = qwen_tool_response_end(prompt, len,
                                                        content_start);
            if (content_end == (size_t)-1) {
                role_hit hit = next_role(prompt, len, content_start,
                                         roles, nroles);
                content_end = hit.at;
            } else if (content_end == (size_t)-2) {
                return -1;
            }
            if (content_end == (size_t)-1) { pos = len; break; }
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         content_end - content_start, content_start,
                         content_end, false))
                return -1;
            pos = content_end;
            continue;
        }
        if (starts_with_at(prompt, pos, len, M_QWEN_ASSISTANT)) {
            size_t content_start = pos + slen(M_QWEN_ASSISTANT);
            role_hit hit = next_role(prompt, len, content_start, roles, nroles);
            if (hit.at == (size_t)-1) { pos = len; break; }
            if (msg_push(parsed, DS4_QWEN_ROLE_ASSISTANT,
                         prompt + content_start, hit.at - content_start,
                         content_start, hit.at, false))
                return -1;
            pos = hit.at;
            continue;
        }
        role_hit hit = next_role(prompt, len, pos + 1, roles, nroles);
        if (hit.at == (size_t)-1) break;
        pos = hit.at;
    }

    if (parsed->n_messages == 0) return -1;
    parsed->format = "qwen";
    return 0;
}

static int parse_hy4(const char *prompt, size_t len, ds4_qwen_parsed *parsed) {
    const ds4_hy4_tags *tk = qwen_hy4_tags(prompt, len);
    if (!(starts_with_at(prompt, 0, len, tk->system_turn) &&
          find_from(prompt, 0, len, tk->assistant_turn) != (size_t)-1))
        return -1;

    size_t sys_cap = 64, sys_len = 0;
    char *sys = (char *)malloc(sys_cap);
    if (!sys) return -1;

    size_t pos = 0;
    bool saw_dynamic = false;
    while (pos < len) {
        if (starts_with_at(prompt, pos, len, tk->system_turn)) {
            size_t content_start = pos + slen(tk->system_turn);
            size_t content_end = find_from(prompt, content_start, len, tk->end);
            if (content_end == (size_t)-1) { free(sys); return -1; }
            if (saw_dynamic) {
                if (msg_push(parsed, DS4_QWEN_ROLE_SYSTEM, prompt + content_start,
                             content_end - content_start, content_start, content_end, true)) {
                    free(sys); return -1;
                }
            } else {
                size_t text_end = content_end;
                if (pos == 0) {
                    size_t mode = rfind_at_most(prompt, content_end, len,
                                                tk->reasoning_mode);
                    if (mode != (size_t)-1 && mode >= content_start) text_end = mode;
                }
                if (system_append(&sys, &sys_len, &sys_cap, prompt + content_start,
                                  text_end - content_start)) {
                    free(sys); return -1;
                }
            }
            pos = content_end + slen(tk->end);
            continue;
        }
        if (starts_with_at(prompt, pos, len, tk->user_turn)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(tk->user_turn);
            size_t content_end = find_from(prompt, content_start, len, tk->end);
            if (content_end == (size_t)-1) { free(sys); return -1; }
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         content_end - content_start, content_start, content_end, false)) {
                free(sys); return -1;
            }
            pos = content_end + slen(tk->end);
            continue;
        }
        if (starts_with_at(prompt, pos, len, tk->tool_turn)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(tk->tool_turn);
            size_t content_end = hy4_tool_turn_end(prompt, len, content_start, tk);
            if (content_end == (size_t)-2) { free(sys); return -1; }
            if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt + content_start,
                         content_end - content_start, content_start, content_end, false)) {
                free(sys); return -1;
            }
            pos = content_end + slen(tk->end);
            continue;
        }
        if (starts_with_at(prompt, pos, len, tk->assistant_turn)) {
            saw_dynamic = true;
            size_t content_start = pos + slen(tk->assistant_turn);
            size_t content_end = find_from(prompt, content_start, len, tk->end);
            if (content_end == (size_t)-1) { pos = len; break; }
            if (msg_push(parsed, DS4_QWEN_ROLE_ASSISTANT, prompt + content_start,
                         content_end - content_start, content_start, content_end, false)) {
                free(sys); return -1;
            }
            pos = content_end + slen(tk->end);
            continue;
        }
        free(sys);
        return -1;
    }

    if (parsed->n_messages == 0) { free(sys); return -1; }
    if (sys_len + 1 > sys_cap) {
        char *ns = (char *)realloc(sys, sys_len + 1);
        if (!ns) { free(sys); return -1; }
        sys = ns;
    }
    sys[sys_len] = '\0';
    parsed->system = sys;
    parsed->format = "hy4";
    return 0;
}

int ds4_qwen_parse_target(const char *prompt, const char *plain_system,
                          ds4_qwen_syntax syntax, ds4_qwen_parsed *parsed) {
    memset(parsed, 0, sizeof(*parsed));
    size_t len = slen(prompt);
    if (syntax == DS4_QWEN_SYNTAX_DEEPSEEK ||
        (syntax == DS4_QWEN_SYNTAX_AUTO && starts_with_at(prompt, 0, len, M_BOS)))
        return parse_deepseek(prompt, len, parsed);
    if (syntax == DS4_QWEN_SYNTAX_GLM ||
        (syntax == DS4_QWEN_SYNTAX_AUTO && starts_with_at(prompt, 0, len, M_GLM_PREFIX)))
        return parse_glm(prompt, len, parsed);
    if (syntax == DS4_QWEN_SYNTAX_HY4 ||
        (syntax == DS4_QWEN_SYNTAX_AUTO &&
         (starts_with_at(prompt, 0, len, QWEN_HY4_INTERNAL.system_turn) ||
          starts_with_at(prompt, 0, len, QWEN_HY4_OPENSOURCE.system_turn))))
        return parse_hy4(prompt, len, parsed);
    if (syntax == DS4_QWEN_SYNTAX_QWEN)
        return parse_qwen(prompt, len, parsed);
    if (syntax != DS4_QWEN_SYNTAX_AUTO) return -1;
    const char *ps = plain_system ? plain_system : "";
    size_t pslen = slen(ps);
    char *sys = (char *)malloc(pslen + 1);
    if (!sys) return -1;
    memcpy(sys, ps, pslen);
    sys[pslen] = '\0';
    parsed->system = sys;
    if (msg_push(parsed, DS4_QWEN_ROLE_USER, prompt, len, 0, len, false)) {
        free(sys); return -1;
    }
    parsed->format = "plain";
    return 0;
}

void ds4_qwen_parsed_free(ds4_qwen_parsed *parsed) {
    if (!parsed) return;
    for (int i = 0; i < parsed->n_messages; i++) {
        free(parsed->messages[i].draft_token_indices);
        free((void *)parsed->messages[i].content);
    }
    free(parsed->messages);
    free(parsed->system);
    parsed->messages = NULL;
    parsed->system = NULL;
    parsed->n_messages = 0;
}

int ds4_qwen_draft_map(const char *model_path, const char *target_prompt,
                       ds4_qwen_parsed *parsed,
                       int **out_ids, int *out_n_ids,
                       size_t *out_stable_tokens, char **out_rendered,
                       uint64_t **out_token_starts,
                       uint64_t **out_token_ends) {
    if (!parsed || !parsed->n_messages || !out_ids || !out_n_ids ||
        !out_stable_tokens || !out_rendered)
        return -1;

    const char *fmt = parsed->format;
    const char *system = parsed->system;
    const char *tp = target_prompt;
    size_t tp_len = slen(tp);
    bool is_glm = strcmp(fmt, "glm") == 0;
    bool is_plain = strcmp(fmt, "plain") == 0;
    bool is_qwen = strcmp(fmt, "qwen") == 0;
    bool is_hy4 = strcmp(fmt, "hy4") == 0;

    bool single_user = (
        is_plain || (!is_qwen && parsed->n_messages == 1 &&
                     parsed->messages[0].role == DS4_QWEN_ROLE_USER));

    const char *content = NULL;
    size_t content_len = 0;
    size_t serialized_start = (size_t)-1;
    char *rendered = NULL;

    if (single_user) {
        content = parsed->messages[0].content;
        content_len = parsed->messages[0].content_len;
        const char *sys = (system && system[0]) ? system : NULL;
        rendered = ds4_render_qwen_one_shot(sys, content);
    } else if (is_qwen) {
        serialized_start = find_from(tp, 0, tp_len, M_QWEN_IM_START);
        if (serialized_start == (size_t)-1) return -1;
        content = tp + serialized_start;
        content_len = tp_len - serialized_start;
        rendered = (char *)malloc(content_len + 1);
        if (!rendered) return -1;
        memcpy(rendered, content, content_len);
        rendered[content_len] = '\0';
    } else {
        const ds4_hy4_tags *hy4_tk = is_hy4 ? qwen_hy4_tags(tp, tp_len) : NULL;
        const char *role_marker = is_glm ? M_GLM_USER : is_hy4 ? hy4_tk->user_turn : M_USER;
        const char *obs_marker = is_hy4 ? hy4_tk->tool_turn : M_GLM_OBSERVATION;
        size_t at0 = find_from(tp, 0, tp_len, role_marker);
        if (is_glm || is_hy4) {
            size_t at1 = find_from(tp, 0, tp_len, obs_marker);
            if (at0 != (size_t)-1 && at1 != (size_t)-1)
                serialized_start = at0 < at1 ? at0 : at1;
            else
                serialized_start = at0 != (size_t)-1 ? at0 : at1;
        } else {
            serialized_start = at0;
        }
        if (serialized_start == (size_t)-1) return -1;
        content = tp + serialized_start;
        content_len = tp_len - serialized_start;
        const char *sys = (system && system[0]) ? system : NULL;
        rendered = ds4_render_qwen_serialized(sys, content);
    }
    if (!rendered) return -1;

    size_t rlen = slen(rendered);
    size_t at = (size_t)-1;
    if (single_user) {
        size_t ml = content_len;
        while (ml > 0 && (content[ml-1] == ' ' || content[ml-1] == '\t' ||
                          content[ml-1] == '\n' || content[ml-1] == '\r')) ml--;
        at = find_bytes_from(rendered, 0, rlen, content, ml);
        if (at != (size_t)-1 && count_bytes(rendered, rlen, content, ml) != 1)
            at = (size_t)-1;
        if (at == (size_t)-1 || ml == 0) { free(rendered); return -1; }
        parsed->messages[0].draft_start = at;
        parsed->messages[0].draft_end = at + ml;
    } else {
        size_t ml = content_len;
        while (ml > 0 && (content[ml-1] == ' ' || content[ml-1] == '\t' ||
                          content[ml-1] == '\n' || content[ml-1] == '\r')) ml--;
        at = find_bytes_from(rendered, 0, rlen, content, ml);
        if (at != (size_t)-1 && count_bytes(rendered, rlen, content, ml) != 1)
            at = (size_t)-1;
        if (at == (size_t)-1 || ml == 0) { free(rendered); return -1; }
        for (int i = 0; i < parsed->n_messages; i++) {
            ds4_qwen_message *m = &parsed->messages[i];
            m->draft_start = at + (m->target_start - serialized_start);
            m->draft_end = at + (m->target_end - serialized_start);
        }
    }

    ds4_tokens toks = {0};
    if (ds4_tokenize_rendered_chat_file(model_path, rendered, &toks) != 0) {
        free(rendered);
        return -1;
    }
    if (!toks.has_offsets) {
        ds4_tokens_free(&toks);
        free(rendered);
        return -1;
    }

    int ntok = toks.len;
    int *ids = (int *)malloc((size_t)ntok * sizeof(int));
    if (!ids) { ds4_tokens_free(&toks); free(rendered); return -1; }
    for (int i = 0; i < ntok; i++) ids[i] = toks.v[i];
    uint64_t *starts = NULL, *ends = NULL;
    if (out_token_starts || out_token_ends) {
        starts = (uint64_t *)malloc((size_t)ntok * sizeof(uint64_t));
        ends = (uint64_t *)malloc((size_t)ntok * sizeof(uint64_t));
        if (!starts || !ends) {
            free(starts); free(ends); free(ids);
            ds4_tokens_free(&toks); free(rendered);
            return -1;
        }
        memcpy(starts, toks.starts, (size_t)ntok * sizeof(uint64_t));
        memcpy(ends, toks.ends, (size_t)ntok * sizeof(uint64_t));
    }

    for (int i = 0; i < parsed->n_messages; i++) {
        ds4_qwen_message *m = &parsed->messages[i];
        size_t lo = m->draft_start, hi = m->draft_end;
        int cnt = 0;
        for (int t = 0; t < ntok; t++)
            if (toks.ends[t] > lo && toks.starts[t] < hi) cnt++;
        int *idx = (int *)malloc((size_t)(cnt ? cnt : 1) * sizeof(int));
        if (!idx) {
            free(starts); free(ends); free(ids);
            ds4_tokens_free(&toks); free(rendered);
            return -1;
        }
        int j = 0;
        for (int t = 0; t < ntok; t++)
            if (toks.ends[t] > lo && toks.starts[t] < hi) idx[j++] = t;
        if (j > 0) {
            for (int k = 1; k < j; k++)
                if (idx[k] != idx[0] + k) {
                    free(idx); free(starts); free(ends); free(ids);
                    ds4_tokens_free(&toks); free(rendered);
                    return -1;
                }
        }
        free(m->draft_token_indices);
        m->draft_token_indices = idx;
        m->n_draft_tokens = j;
    }

    size_t stable_tokens = 0;
    if (!single_user) {
        const char *assistant_marker = is_glm ? M_GLM_ASSISTANT :
            is_qwen ? M_QWEN_ASSISTANT : is_hy4 ? qwen_hy4_tags(tp, tp_len)->assistant_turn : M_ASSISTANT;
        size_t final_assistant = rfind_at_most(tp, tp_len, tp_len, assistant_marker);
        if (final_assistant != (size_t)-1 && final_assistant >= serialized_start) {
            size_t stable_char = at + final_assistant - serialized_start;
            for (int t = 0; t < ntok; t++)
                if (toks.ends[t] <= stable_char) stable_tokens++;
        }
    }

    ds4_tokens_free(&toks);
    *out_ids = ids;
    *out_n_ids = ntok;
    *out_stable_tokens = stable_tokens;
    *out_rendered = rendered;
    if (out_token_starts) *out_token_starts = starts;
    else free(starts);
    if (out_token_ends) *out_token_ends = ends;
    else free(ends);
    return 0;
}

void ds4_qwen_draft_map_free(int *ids, char *rendered) {
    free(ids);
    free(rendered);
}

size_t ds4_qwen_commit_boundary(const ds4_qwen_parsed *parsed,
                                const uint64_t *token_ends, int n_tokens,
                                size_t protect_prefix_bytes) {
    if (!parsed || !token_ends || n_tokens <= 0) return 0;
    if (protect_prefix_bytes == 0) return (size_t)n_tokens;
    size_t stable_char = 0;
    for (int i = 0; i < parsed->n_messages; i++) {
        const ds4_qwen_message *m = &parsed->messages[i];
        if (m->target_end == 0 || m->target_end > protect_prefix_bytes)
            break;
        stable_char = m->draft_end;
    }
    size_t capped = 0;
    while (stable_char > 0 && capped < (size_t)n_tokens &&
           token_ends[capped] <= stable_char)
        capped++;
    return capped;
}

typedef struct { size_t lo, hi; } qwen_range;
typedef struct { int index; float score; size_t start; } qwen_rank;

static int range_push(qwen_range **ranges, int *count, int *capacity,
                      size_t lo, size_t hi) {
    if (hi <= lo) return 0;
    if (*count == *capacity) {
        int next = *capacity ? *capacity * 2 : 32;
        qwen_range *grown = (qwen_range *)realloc(
            *ranges, (size_t)next * sizeof(qwen_range));
        if (!grown) return -1;
        *ranges = grown;
        *capacity = next;
    }
    (*ranges)[*count].lo = lo;
    (*ranges)[*count].hi = hi;
    (*count)++;
    return 0;
}

static int chunk_push(ds4_qwen_selection *out, int *capacity,
                      ds4_qwen_chunk value) {
    if (out->n_chunks == *capacity) {
        int next = *capacity ? *capacity * 2 : 64;
        ds4_qwen_chunk *grown = (ds4_qwen_chunk *)realloc(
            out->chunks, (size_t)next * sizeof(ds4_qwen_chunk));
        if (!grown) return -1;
        out->chunks = grown;
        *capacity = next;
    }
    out->chunks[out->n_chunks++] = value;
    return 0;
}

static int range_compare(const void *a, const void *b) {
    const qwen_range *ra = (const qwen_range *)a;
    const qwen_range *rb = (const qwen_range *)b;
    if (ra->lo < rb->lo) return -1;
    if (ra->lo > rb->lo) return 1;
    if (ra->hi < rb->hi) return -1;
    if (ra->hi > rb->hi) return 1;
    return 0;
}

static int score_rank_compare(const void *a, const void *b) {
    const qwen_rank *ra = (const qwen_rank *)a;
    const qwen_rank *rb = (const qwen_rank *)b;
    if (ra->score > rb->score) return -1;
    if (ra->score < rb->score) return 1;
    return ra->index < rb->index ? -1 : ra->index > rb->index;
}

static int text_rank_compare(const void *a, const void *b) {
    const qwen_rank *ra = (const qwen_rank *)a;
    const qwen_rank *rb = (const qwen_rank *)b;
    if (ra->start < rb->start) return -1;
    if (ra->start > rb->start) return 1;
    return ra->index < rb->index ? -1 : ra->index > rb->index;
}

static bool exact_marker_at(const char *text, size_t len, size_t at,
                            size_t *marker_len,
                            const char *const *extra, size_t nextra) {
    static const char *const markers[] = {
        "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
        "<think>", "</think>", "<tool_result>", "</tool_result>",
        "<tool_response>", "</tool_response>",
        "<tool_call>", "</tool_call>",
        "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
    };
    const size_t nbase = sizeof(markers) / sizeof(markers[0]);
    for (size_t i = 0; i < nbase + nextra; i++) {
        const char *marker = i < nbase ? markers[i] : extra[i - nbase];
        size_t n = strlen(marker);
        if (at + n <= len && memcmp(text + at, marker, n) == 0) {
            *marker_len = n;
            return true;
        }
    }
    return false;
}

static int wrapped_ranges(const ds4_qwen_message *message,
                          const char *open, const char *close,
                          size_t select_start, size_t select_end,
                          qwen_range **out, int *count, int *capacity) {
    const char *text = message->content;
    size_t len = message->content_len;
    size_t pos = 0;
    while (pos < len) {
        size_t lo0 = find_from(text, pos, len, open);
        if (lo0 == (size_t)-1) break;
        size_t hi0 = find_from(text, lo0 + slen(open), len, close);
        if (hi0 == (size_t)-1) break;
        hi0 += slen(close);
        size_t lo = message->target_start + lo0;
        size_t hi = message->target_start + hi0;
        if (hi > select_start && lo < select_end &&
            range_push(out, count, capacity, lo, hi) != 0)
            return -1;
        pos = hi0;
    }
    return 0;
}

static int structural_ranges(const ds4_qwen_message *message,
                             const char *format,
                             size_t select_start, size_t select_end,
                             qwen_range **out, int *count, int *capacity) {
    static const char dsml_open[] = "<\xef\xbd\x9c" "DSML" "\xef\xbd\x9c";
    static const char dsml_close[] = "</\xef\xbd\x9c" "DSML" "\xef\xbd\x9c";
    const char *text = message->content;
    size_t len = message->content_len;
    static const char *const qwen_markers[] = {
        M_QWEN_IM_START, M_QWEN_IM_END,
    };
    static const char *const hy4_markers[] = {
        DS4_HY4_LIT_START(DS4_HY4_TK), DS4_HY4_LIT_MIDDLE(DS4_HY4_TK), DS4_HY4_LIT_END(DS4_HY4_TK),
        DS4_HY4_LIT_REASONING_MODE(DS4_HY4_TK),
        DS4_HY4_LIT_THINK_START(DS4_HY4_TK), DS4_HY4_LIT_THINK_END(DS4_HY4_TK),
        DS4_HY4_LIT_TOOL_CALLS_START(DS4_HY4_TK), DS4_HY4_LIT_TOOL_CALLS_END(DS4_HY4_TK),
        DS4_HY4_LIT_TOOL_CALL_START(DS4_HY4_TK), DS4_HY4_LIT_TOOL_CALL_END(DS4_HY4_TK),
        DS4_HY4_LIT_ARG_KEY_START(DS4_HY4_TK), DS4_HY4_LIT_ARG_KEY_END(DS4_HY4_TK),
        DS4_HY4_LIT_ARG_VALUE_START(DS4_HY4_TK), DS4_HY4_LIT_ARG_VALUE_END(DS4_HY4_TK),
        DS4_HY4_LIT_TOOL_RESPONSE_START(DS4_HY4_TK), DS4_HY4_LIT_TOOL_RESPONSE_END(DS4_HY4_TK),
        DS4_HY4_LIT_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_MIDDLE(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_REASONING_MODE(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_THINK_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_THINK_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_TOOL_CALLS_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_TOOL_CALLS_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_TOOL_CALL_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_TOOL_CALL_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_ARG_KEY_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_ARG_KEY_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_ARG_VALUE_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_ARG_VALUE_END(DS4_HY4_TK_OPENSOURCE),
        DS4_HY4_LIT_TOOL_RESPONSE_START(DS4_HY4_TK_OPENSOURCE), DS4_HY4_LIT_TOOL_RESPONSE_END(DS4_HY4_TK_OPENSOURCE),
    };
    const bool qwen = format && strcmp(format, "qwen") == 0;
    const bool hy4 = format && strcmp(format, "hy4") == 0;
    const char *const *extra = qwen ? qwen_markers : hy4 ? hy4_markers : NULL;
    const size_t nextra =
        qwen ? sizeof(qwen_markers) / sizeof(qwen_markers[0]) :
        hy4 ? sizeof(hy4_markers) / sizeof(hy4_markers[0]) : 0;
    for (size_t i = 0; i < len;) {
        size_t n = 0;
        bool dsml = starts_with_at(text, i, len, dsml_open) ||
                    starts_with_at(text, i, len, dsml_close);
        if (dsml) {
            const char *end = (const char *)memchr(text + i, '>', len - i);
            if (!end) { i++; continue; }
            n = (size_t)(end - (text + i)) + 1;
        } else if (!exact_marker_at(text, len, i, &n, extra, nextra)) {
            i++;
            continue;
        }
        size_t lo = message->target_start + i;
        size_t hi = lo + n;
        if (hi > select_start && lo < select_end &&
            range_push(out, count, capacity, lo, hi) != 0)
            return -1;
        i += n;
    }

    if (strcmp(format, "glm") == 0 &&
        wrapped_ranges(message, "<tool_call>", "</tool_call>",
                       select_start, select_end, out, count, capacity) != 0)
        return -1;
    if (qwen &&
        wrapped_ranges(message, M_QWEN_CALL_OPEN, M_QWEN_CALL_CLOSE,
                       select_start, select_end, out, count, capacity) != 0)
        return -1;
    if (hy4 &&
        (wrapped_ranges(message, QWEN_HY4_INTERNAL.tool_call_start, QWEN_HY4_INTERNAL.tool_call_end,
                        select_start, select_end, out, count, capacity) != 0 ||
         wrapped_ranges(message, QWEN_HY4_OPENSOURCE.tool_call_start, QWEN_HY4_OPENSOURCE.tool_call_end,
                        select_start, select_end, out, count, capacity) != 0))
        return -1;
    return 0;
}

void ds4_qwen_selection_free(ds4_qwen_selection *selection) {
    if (!selection) return;
    free(selection->chunks);
    free(selection->selected_chunks);
    free(selection->forced_chunks);
    free(selection->span_starts);
    free(selection->span_ends);
    free(selection->compressed);
    memset(selection, 0, sizeof(*selection));
}

int ds4_qwen_select(const char *prompt,
                    const ds4_qwen_parsed *parsed,
                    const uint64_t *token_starts,
                    const uint64_t *token_ends,
                    const float *importance,
                    int n_tokens,
                    size_t protect_prefix_bytes,
                    const size_t *protected_starts,
                    const size_t *protected_ends,
                    size_t protected_count,
                    bool last_message_only,
                    int pool,
                    int chunk_size,
                    float keep,
                    const char *delimiter,
                    ds4_qwen_selection *out) {
    if (!prompt || !parsed || !token_starts || !token_ends || !importance ||
        n_tokens <= 0 || pool < 1 || !(pool & 1) || chunk_size < 1 ||
        !(keep > 0.0f && keep <= 1.0f) || !delimiter || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const size_t prompt_len = strlen(prompt);
    if (protect_prefix_bytes > prompt_len) return -1;
    if (protected_count && (!protected_starts || !protected_ends)) return -1;
    size_t protected_cursor = protect_prefix_bytes;
    for (size_t i = 0; i < protected_count; i++) {
        if (protected_starts[i] < protected_cursor ||
            protected_starts[i] >= protected_ends[i] ||
            protected_ends[i] > prompt_len)
            return -1;
        protected_cursor = protected_ends[i];
    }

    int last_eligible = -1;
    if (last_message_only) {
        for (int i = 0; i < parsed->n_messages; i++)
            if (!parsed->messages[i].pinned) last_eligible = i;
    }
    qwen_range *structural = NULL;
    int n_structural = 0, cap_structural = 0, cap_chunks = 0;
    qwen_range *eligible_ranges = NULL;
    int n_eligible_ranges = 0, cap_eligible_ranges = 0;
    const int pad = pool / 2;

    for (int mi = 0; mi < parsed->n_messages; mi++) {
        const ds4_qwen_message *message = &parsed->messages[mi];
        bool eligible = !message->pinned &&
                        (!last_message_only || mi == last_eligible);
        size_t select_start = message->target_start > protect_prefix_bytes ?
                              message->target_start : protect_prefix_bytes;
        size_t select_end = message->target_end;
        if (!eligible || select_start >= select_end) continue;
        if (range_push(&eligible_ranges, &n_eligible_ranges,
                       &cap_eligible_ranges, select_start, select_end) != 0 ||
            structural_ranges(message, parsed->format, select_start, select_end,
                              &structural, &n_structural,
                              &cap_structural) != 0)
            goto fail;

        size_t draft_select_start = message->draft_start +
                                    (select_start - message->target_start);
        size_t draft_select_end = message->draft_start +
                                  (select_end - message->target_start);
        int *indices = (int *)malloc(
            (size_t)(message->n_draft_tokens ? message->n_draft_tokens : 1) *
            sizeof(int));
        if (!indices) goto fail;
        int ni = 0;
        for (int i = 0; i < message->n_draft_tokens; i++) {
            int token = message->draft_token_indices[i];
            if (token < 0 || token >= n_tokens) { free(indices); goto fail; }
            if (token_ends[token] > draft_select_start &&
                token_starts[token] < draft_select_end)
                indices[ni++] = token;
        }
        out->source_tokens += ni;
        if (ni == 0) { free(indices); continue; }

        float *smoothed = (float *)malloc((size_t)ni * sizeof(float));
        if (!smoothed) { free(indices); goto fail; }
        for (int i = 0; i < ni; i++) {
            float sum = 0.0f;
            int lo = i - pad, hi = i + pad;
            if (lo < 0) lo = 0;
            if (hi >= ni) hi = ni - 1;
            for (int j = lo; j <= hi; j++) sum += importance[indices[j]];
            smoothed[i] = sum / (float)pool;
        }
        for (int local_start = 0; local_start < ni;
             local_start += chunk_size) {
            int local_end = local_start + chunk_size;
            if (local_end > ni) local_end = ni;
            int token_index = indices[local_start];
            size_t char_start = select_start;
            if (local_start != 0) {
                uint64_t delta = token_starts[token_index] > message->draft_start ?
                    token_starts[token_index] - message->draft_start : 0;
                char_start = message->target_start + (size_t)delta;
            }
            size_t char_end = select_end;
            if (local_end != ni) {
                int next_token = indices[local_end];
                uint64_t delta = token_starts[next_token] > message->draft_start ?
                    token_starts[next_token] - message->draft_start : 0;
                char_end = message->target_start + (size_t)delta;
            }
            if (char_start < select_start) char_start = select_start;
            if (char_start > select_end) char_start = select_end;
            if (char_end < char_start) char_end = char_start;
            if (char_end > select_end) char_end = select_end;
            bool forced = false;
            for (int si = 0; si < n_structural; si++) {
                if (char_end > structural[si].lo &&
                    char_start < structural[si].hi) {
                    forced = true;
                    break;
                }
            }
            float score = 0.0f;
            for (int i = local_start; i < local_end; i++) score += smoothed[i];
            score /= (float)(local_end - local_start);
            ds4_qwen_chunk value = {
                .message = mi,
                .token_start = token_index,
                .token_end = indices[local_end - 1] + 1,
                .text_start = char_start,
                .text_end = char_end,
                .score = score,
                .forced = forced,
            };
            if (chunk_push(out, &cap_chunks, value) != 0) {
                free(smoothed); free(indices); goto fail;
            }
        }
        free(smoothed);
        free(indices);
    }
    if (out->source_tokens == 0) goto fail;

    int n_candidates = 0;
    for (int i = 0; i < out->n_chunks; i++)
        if (out->chunks[i].forced) out->n_forced++;
        else n_candidates++;
    qwen_rank *candidates = (qwen_rank *)malloc(
        (size_t)(n_candidates ? n_candidates : 1) * sizeof(qwen_rank));
    qwen_rank *kept = (qwen_rank *)malloc(
        (size_t)(out->n_chunks ? out->n_chunks : 1) * sizeof(qwen_rank));
    out->forced_chunks = (int *)malloc(
        (size_t)(out->n_forced ? out->n_forced : 1) * sizeof(int));
    if (!candidates || !kept || !out->forced_chunks) {
        free(candidates); free(kept); goto fail;
    }
    int ci = 0, fi = 0;
    for (int i = 0; i < out->n_chunks; i++) {
        if (out->chunks[i].forced) out->forced_chunks[fi++] = i;
        else candidates[ci++] = (qwen_rank){ i, out->chunks[i].score,
                                             out->chunks[i].text_start };
    }
    qsort(candidates, (size_t)n_candidates, sizeof(qwen_rank),
          score_rank_compare);
    int keep_n = n_candidates ? (int)lrintf(keep * (float)n_candidates) : 0;
    if (n_candidates && keep_n < 1) keep_n = 1;
    if (keep_n > n_candidates) keep_n = n_candidates;
    out->n_selected = keep_n;
    out->selected_chunks = (int *)malloc(
        (size_t)(keep_n ? keep_n : 1) * sizeof(int));
    if (!out->selected_chunks) { free(candidates); free(kept); goto fail; }
    int n_kept = 0;
    for (int i = 0; i < keep_n; i++) {
        out->selected_chunks[i] = candidates[i].index;
        kept[n_kept++] = candidates[i];
    }
    for (int i = 0; i < out->n_forced; i++) {
        int index = out->forced_chunks[i];
        kept[n_kept++] = (qwen_rank){ index, out->chunks[index].score,
                                      out->chunks[index].text_start };
    }
    qsort(kept, (size_t)n_kept, sizeof(qwen_rank), text_rank_compare);
    free(candidates);

    qwen_range *keep_ranges = NULL;
    int n_keep_ranges = 0, cap_keep_ranges = 0;
    qsort(eligible_ranges, (size_t)n_eligible_ranges, sizeof(qwen_range),
          range_compare);
    size_t cursor = 0;
    for (int i = 0; i < n_eligible_ranges; i++) {
        if (cursor < eligible_ranges[i].lo &&
            range_push(&keep_ranges, &n_keep_ranges, &cap_keep_ranges,
                       cursor, eligible_ranges[i].lo) != 0)
            goto selection_fail;
        if (eligible_ranges[i].hi > cursor) cursor = eligible_ranges[i].hi;
    }
    if (cursor < prompt_len &&
        range_push(&keep_ranges, &n_keep_ranges, &cap_keep_ranges,
                   cursor, prompt_len) != 0)
        goto selection_fail;
    for (int i = 0; i < n_structural; i++)
        if (range_push(&keep_ranges, &n_keep_ranges, &cap_keep_ranges,
                       structural[i].lo, structural[i].hi) != 0)
            goto selection_fail;
    for (size_t i = 0; i < protected_count; i++)
        if (range_push(&keep_ranges, &n_keep_ranges, &cap_keep_ranges,
                       protected_starts[i], protected_ends[i]) != 0)
            goto selection_fail;
    for (int i = 0; i < n_kept; i++) {
        const ds4_qwen_chunk *picked = &out->chunks[kept[i].index];
        if (range_push(&keep_ranges, &n_keep_ranges, &cap_keep_ranges,
                       picked->text_start, picked->text_end) != 0)
            goto selection_fail;
    }
    free(kept);
    kept = NULL;
    qsort(keep_ranges, (size_t)n_keep_ranges, sizeof(qwen_range),
          range_compare);
    qwen_range *merged = (qwen_range *)malloc(
        (size_t)(n_keep_ranges ? n_keep_ranges : 1) * sizeof(qwen_range));
    if (!merged) goto selection_fail;
    int n_merged = 0;
    for (int i = 0; i < n_keep_ranges; i++) {
        if (n_merged && keep_ranges[i].lo <= merged[n_merged - 1].hi) {
            if (keep_ranges[i].hi > merged[n_merged - 1].hi)
                merged[n_merged - 1].hi = keep_ranges[i].hi;
        } else {
            merged[n_merged++] = keep_ranges[i];
        }
    }
    free(keep_ranges);
    keep_ranges = NULL;
    out->span_starts = (size_t *)malloc(
        (size_t)(n_merged ? n_merged : 1) * sizeof(size_t));
    out->span_ends = (size_t *)malloc(
        (size_t)(n_merged ? n_merged : 1) * sizeof(size_t));
    size_t delimiter_len = strlen(delimiter);
    size_t compressed_cap = prompt_len +
        (size_t)(n_merged ? n_merged - 1 : 0) * (delimiter_len + 2) + 1;
    out->compressed = (char *)malloc(compressed_cap);
    if (!out->span_starts || !out->span_ends || !out->compressed) {
        free(merged); goto selection_fail;
    }
    size_t written = 0;
    for (int i = 0; i < n_merged; i++) {
        out->span_starts[i] = merged[i].lo;
        out->span_ends[i] = merged[i].hi;
        if (i) {
            out->compressed[written++] = ' ';
            memcpy(out->compressed + written, delimiter, delimiter_len);
            written += delimiter_len;
            out->compressed[written++] = ' ';
        }
        size_t n = merged[i].hi - merged[i].lo;
        memcpy(out->compressed + written, prompt + merged[i].lo, n);
        written += n;
    }
    out->compressed[written] = '\0';
    out->compressed_len = written;
    out->n_spans = n_merged;
    free(merged);
    free(structural);
    free(eligible_ranges);
    return 0;

selection_fail:
    free(keep_ranges);
    free(kept);
fail:
    free(structural);
    free(eligible_ranges);
    ds4_qwen_selection_free(out);
    return -1;
}
