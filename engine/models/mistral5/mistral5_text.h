#ifndef DS4_MISTRAL5_TEXT_H
#define DS4_MISTRAL5_TEXT_H

#include "models/mistral5/mistral5_unicode.inc"

typedef struct {
    uint32_t cp;
    size_t next;
    bool valid;
    bool letter;
    bool number;
    bool head;
    bool tail;
    bool space;
    bool newline;
    bool prefix;
    bool punct;
} mistral5_char;

static bool mistral5_in_ranges(const mistral5_urange *ranges, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid].lo) hi = mid;
        else if (cp > ranges[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

#define MISTRAL5_RANGES(name) mistral5_##name##_ranges, sizeof(mistral5_##name##_ranges) / sizeof(mistral5_##name##_ranges[0])

static mistral5_char mistral5_char_at(const char *s, size_t len, size_t pos) {
    mistral5_char c;
    memset(&c, 0, sizeof(c));
    if (pos >= len) return c;
    const uint8_t b = (uint8_t)s[pos];
    if (b < 0x80) {
        c.cp = b;
        c.next = pos + 1;
        c.valid = true;
        c.letter = (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
        c.number = b >= '0' && b <= '9';
        c.head = b >= 'A' && b <= 'Z';
        c.tail = b >= 'a' && b <= 'z';
        c.space = b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f';
        c.newline = b == '\n' || b == '\r';
        c.prefix = !c.newline && !c.letter && !c.number;
        c.punct = !c.space && !c.letter && !c.number;
        return c;
    }
    uint32_t cp = 0;
    size_t next = pos + 1;
    int need = 0;
    if ((b & 0xe0) == 0xc0) { cp = b & 0x1f; need = 1; }
    else if ((b & 0xf0) == 0xe0) { cp = b & 0x0f; need = 2; }
    else if ((b & 0xf8) == 0xf0) { cp = b & 0x07; need = 3; }
    else return c;
    if (pos + (size_t)need >= len) return c;
    for (int i = 1; i <= need; i++) {
        const uint8_t d = (uint8_t)s[pos + (size_t)i];
        if ((d & 0xc0) != 0x80) return c;
        cp = (cp << 6) | (uint32_t)(d & 0x3f);
    }
    if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) ||
        (need == 3 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
        return c;
    next = pos + (size_t)need + 1;
    c.cp = cp;
    c.next = next;
    c.valid = true;
    c.letter = mistral5_in_ranges(MISTRAL5_RANGES(letter), cp);
    c.number = mistral5_in_ranges(MISTRAL5_RANGES(number), cp);
    c.head = mistral5_in_ranges(MISTRAL5_RANGES(head), cp);
    c.tail = mistral5_in_ranges(MISTRAL5_RANGES(tail), cp);
    c.space = mistral5_in_ranges(MISTRAL5_RANGES(space), cp);
    c.newline = cp == '\r' || cp == '\n';
    c.prefix = !c.newline && !c.letter && !c.number;
    c.punct = !c.space && !c.letter && !c.number;
    return c;
}

static size_t mistral5_match_a(const char *s, size_t len, size_t q) {
    size_t p = q, last_tail = 0;
    for (;;) {
        const mistral5_char c = mistral5_char_at(s, len, p);
        if (!c.valid || !c.head) break;
        if (c.tail) last_tail = c.next;
        p = c.next;
    }
    if (p < len) {
        const mistral5_char c = mistral5_char_at(s, len, p);
        if (c.valid && c.tail) {
            size_t t = p;
            for (;;) {
                const mistral5_char d = mistral5_char_at(s, len, t);
                if (!d.valid || !d.tail) break;
                t = d.next;
            }
            return t;
        }
    }
    return last_tail;
}

static size_t mistral5_match_b(const char *s, size_t len, size_t q) {
    mistral5_char c = mistral5_char_at(s, len, q);
    if (!c.valid || !c.head) return 0;
    size_t p = c.next;
    for (;;) {
        c = mistral5_char_at(s, len, p);
        if (!c.valid || !c.head) break;
        p = c.next;
    }
    for (;;) {
        c = mistral5_char_at(s, len, p);
        if (!c.valid || !c.tail) break;
        p = c.next;
    }
    return p;
}

static size_t mistral5_piece_end(const char *text, size_t len, size_t pos) {
    if (pos >= len) return pos;
    const mistral5_char c = mistral5_char_at(text, len, pos);
    size_t e;
    if (c.prefix) {
        e = mistral5_match_a(text, len, c.next);
        if (e) return e;
    }
    e = mistral5_match_a(text, len, pos);
    if (e) return e;
    if (c.prefix) {
        e = mistral5_match_b(text, len, c.next);
        if (e) return e;
    }
    e = mistral5_match_b(text, len, pos);
    if (e) return e;
    if (c.number) {
        size_t t = pos, count = 0;
        for (;;) {
            const mistral5_char d = mistral5_char_at(text, len, t);
            if (!d.valid || !d.number) break;
            t = d.next;
            count++;
        }
        size_t k = (count - 1) % 3 + 1;
        size_t end = pos;
        for (size_t i = 0; i < k; i++) end = mistral5_char_at(text, len, end).next;
        return end;
    }
    {
        size_t q = pos;
        if (text[pos] == ' ') q++;
        if (q < len) {
            const mistral5_char d = mistral5_char_at(text, len, q);
            if (d.valid && d.punct) {
                size_t t = q;
                for (;;) {
                    const mistral5_char p = mistral5_char_at(text, len, t);
                    if (!p.valid || !p.punct) break;
                    t = p.next;
                }
                while (t < len && (text[t] == '\r' || text[t] == '\n' || text[t] == '/')) t++;
                return t;
            }
        }
    }
    if (c.space) {
        size_t t = pos, prev = pos, last_newline_end = 0;
        for (;;) {
            const mistral5_char d = mistral5_char_at(text, len, t);
            if (!d.valid || !d.space) break;
            if (d.newline) last_newline_end = d.next;
            prev = t;
            t = d.next;
        }
        if (last_newline_end) return last_newline_end;
        if (t == len) return t;
        if (prev > pos) return prev;
        return t;
    }
    return c.next > pos ? c.next : pos + 1;
}

typedef struct {
    int left;
    int right;
    int rank;
    int left_ver;
    int right_ver;
    int left_start;
} mistral5_bpe_heap_item;

typedef struct {
    int prev;
    int next;
    int start;
    int end;
    int token;
    int version;
    int alive;
} mistral5_bpe_sym;

typedef struct {
    mistral5_bpe_heap_item *item;
    int len;
    int cap;
} mistral5_bpe_heap;

static bool mistral5_bpe_less(const mistral5_bpe_heap_item *a, const mistral5_bpe_heap_item *b) {
    if (a->rank != b->rank) return a->rank < b->rank;
    return a->left_start < b->left_start;
}

static void mistral5_bpe_heap_push(mistral5_bpe_heap *h, mistral5_bpe_heap_item x) {
    if (h->len == h->cap) {
        h->cap = h->cap ? h->cap * 2 : 64;
        h->item = xrealloc(h->item, (size_t)h->cap * sizeof(h->item[0]));
    }
    int i = h->len++;
    while (i > 0) {
        const int p = (i - 1) / 2;
        if (!mistral5_bpe_less(&x, &h->item[p])) break;
        h->item[i] = h->item[p];
        i = p;
    }
    h->item[i] = x;
}

static mistral5_bpe_heap_item mistral5_bpe_heap_pop(mistral5_bpe_heap *h) {
    const mistral5_bpe_heap_item top = h->item[0];
    const mistral5_bpe_heap_item last = h->item[--h->len];
    int i = 0;
    for (;;) {
        int c = i * 2 + 1;
        if (c >= h->len) break;
        if (c + 1 < h->len && mistral5_bpe_less(&h->item[c + 1], &h->item[c])) c++;
        if (!mistral5_bpe_less(&h->item[c], &last)) break;
        h->item[i] = h->item[c];
        i = c;
    }
    if (h->len > 0) h->item[i] = last;
    return top;
}

static void mistral5_bpe_pair(const ds4_vocab *vocab, const char *piece,
                              const mistral5_bpe_sym *sym, int li, int ri,
                              mistral5_bpe_heap *heap) {
    if (li < 0 || ri < 0) return;
    int token = -1;
    if (!table_get(&vocab->token_to_id, piece + sym[li].start,
                   (uint64_t)(sym[ri].end - sym[li].start), &token)) return;
    const mistral5_bpe_heap_item it = {
        li, ri, token, sym[li].version, sym[ri].version, sym[li].start,
    };
    mistral5_bpe_heap_push(heap, it);
}

static int mistral5_byte_token(const ds4_vocab *vocab, unsigned char byte) {
    int token = -1;
    if (table_get(&vocab->token_to_id, (const char *)&byte, 1, &token)) return token;
    token = vocab_lookup_optional(vocab, "<unk>");
    return token >= 0 ? token : 0;
}

static void mistral5_bpe_piece(const ds4_vocab *vocab, const char *piece, size_t n,
                               uint64_t piece_abs, token_vec *out) {
    if (!n) return;
    mistral5_bpe_sym *sym = xmalloc(n * sizeof(sym[0]));
    mistral5_bpe_heap heap = {0};
    size_t count = n;
    for (size_t i = 0; i < n; i++) {
        sym[i].prev = i ? (int)i - 1 : -1;
        sym[i].next = i + 1 < n ? (int)i + 1 : -1;
        sym[i].start = (int)i;
        sym[i].end = (int)i + 1;
        sym[i].token = mistral5_byte_token(vocab, (unsigned char)piece[i]);
        sym[i].version = 0;
        sym[i].alive = 1;
    }
    for (size_t i = 0; i + 1 < n; i++)
        mistral5_bpe_pair(vocab, piece, sym, (int)i, (int)i + 1, &heap);
    while (heap.len) {
        const mistral5_bpe_heap_item it = mistral5_bpe_heap_pop(&heap);
        const int l = it.left, r = it.right;
        if (l < 0 || r < 0 || (size_t)l >= count || (size_t)r >= count) continue;
        if (!sym[l].alive || !sym[r].alive) continue;
        if (sym[l].next != r || sym[r].prev != l) continue;
        if (sym[l].version != it.left_ver || sym[r].version != it.right_ver) continue;
        sym[l].end = sym[r].end;
        sym[l].token = it.rank;
        sym[l].version++;
        sym[r].alive = 0;
        const int rn = sym[r].next;
        sym[l].next = rn;
        if (rn >= 0) sym[rn].prev = l;
        mistral5_bpe_pair(vocab, piece, sym, sym[l].prev, l, &heap);
        mistral5_bpe_pair(vocab, piece, sym, l, rn, &heap);
    }
    for (size_t i = 0; i < count; i++) {
        if (!sym[i].alive) continue;
        token_vec_push_off(out, sym[i].token,
                           piece_abs + (uint64_t)sym[i].start,
                           piece_abs + (uint64_t)sym[i].end);
    }
    free(heap.item);
    free(sym);
}

static void mistral5_tokenize_span(const ds4_vocab *vocab, const char *text, size_t len,
                                   uint64_t base, token_vec *out) {
    size_t pos = 0;
    while (pos < len) {
        size_t end = mistral5_piece_end(text, len, pos);
        if (end <= pos) end = pos + 1;
        mistral5_bpe_piece(vocab, text + pos, end - pos, base + pos, out);
        pos = end;
    }
}

static void mistral5_tokenize_text(const ds4_vocab *vocab, const char *text,
                                   uint64_t base, token_vec *out) {
    if (!text) return;
    mistral5_tokenize_span(vocab, text, strlen(text), base, out);
}

typedef struct {
    const char *text;
} mistral5_special_word;

static const mistral5_special_word mistral5_special_words[] = {
    {"[AVAILABLE_TOOLS]"}, {"[/AVAILABLE_TOOLS]"}, {"[MODEL_SETTINGS]"},
    {"[/MODEL_SETTINGS]"}, {"[SYSTEM_PROMPT]"}, {"[/SYSTEM_PROMPT]"},
    {"[TOOL_RESULTS]"}, {"[/TOOL_RESULTS]"}, {"[TOOL_CALLS]"},
    {"[TOOL_CONTENT]"}, {"[IMG_BREAK]"}, {"[IMG_END]"}, {"[BEGIN_AUDIO]"},
    {"[CALL_ID]"}, {"[PREFIX]"}, {"[MIDDLE]"}, {"[SUFFIX]"}, {"[THINK]"},
    {"[/THINK]"}, {"[INST]"}, {"[/INST]"}, {"[AUDIO]"}, {"[ARGS]"},
    {"[IMG]"}, {"<unk>"}, {"<pad>"}, {"<s>"}, {"</s>"},
};

static bool mistral5_special_at(const ds4_vocab *vocab, const char *s, size_t len,
                                int *token, size_t *slen) {
    if (len < 3 || (s[0] != '[' && s[0] != '<')) return false;
    for (size_t i = 0; i < sizeof(mistral5_special_words) / sizeof(mistral5_special_words[0]); i++) {
        const size_t n = strlen(mistral5_special_words[i].text);
        if (n > len || memcmp(s, mistral5_special_words[i].text, n) != 0) continue;
        const int id = vocab_lookup_optional(vocab, mistral5_special_words[i].text);
        if (id < 0) continue;
        *token = id;
        *slen = n;
        return true;
    }
    return false;
}

static void mistral5_tokenize_rendered(const ds4_vocab *vocab, const char *text, size_t len,
                                       uint64_t base, token_vec *out) {
    size_t pos = 0, span = 0;
    while (pos < len) {
        int token = -1;
        size_t slen = 0;
        if (mistral5_special_at(vocab, text + pos, len - pos, &token, &slen)) {
            if (span < pos) mistral5_tokenize_span(vocab, text + span, pos - span, base + span, out);
            token_vec_push_off(out, token, base + pos, base + pos + slen);
            pos += slen;
            span = pos;
            continue;
        }
        pos++;
    }
    if (span < len) mistral5_tokenize_span(vocab, text + span, len - span, base + span, out);
}

static const char *mistral5_reasoning_effort_text(ds4_think_mode mode) {
    const int level = ds4_think_mode_level(mode);
    if (level >= 0) return level <= 33 ? "low" : level <= 66 ? "high" : "max";
    switch (mode) {
    case DS4_THINK_LOW: return "low";
    case DS4_THINK_MAX: return "max";
    case DS4_THINK_NONE: return "low";
    default: return "high";
    }
}

static __thread ds4_think_mode g_mistral5_think_mode = DS4_THINK_HIGH;

static int mistral5_marker(const ds4_vocab *vocab, const char *text) {
    return vocab_lookup_optional(vocab, text);
}

static bool mistral5_tokens_have(const token_vec *tokens, int token) {
    if (token < 0) return false;
    for (int i = 0; i < tokens->len; i++)
        if (tokens->v[i] == token) return true;
    return false;
}

static void mistral5_chat_settings(const ds4_vocab *vocab, ds4_think_mode think_mode,
                                   token_vec *out) {
    const int begin = mistral5_marker(vocab, "[MODEL_SETTINGS]");
    const int end = mistral5_marker(vocab, "[/MODEL_SETTINGS]");
    if (begin < 0 || end < 0) return;
    char json[128];
    snprintf(json, sizeof(json), "{\"reasoning_effort\": \"%s\"}",
             mistral5_reasoning_effort_text(think_mode));
    token_vec_push(out, begin);
    mistral5_tokenize_text(vocab, json, 0, out);
    token_vec_push(out, end);
}

static void mistral5_chat_markers(ds4_vocab *vocab, const ds4_model *model) {
    if (!model || !model_get_token_id(model, "tokenizer.ggml.bos_token_id", &vocab->bos_id))
        vocab->bos_id = vocab_lookup_optional(vocab, "<s>");
    if (!model || !model_get_token_id(model, "tokenizer.ggml.eos_token_id", &vocab->eos_id))
        vocab->eos_id = vocab_lookup_optional(vocab, "</s>");
    vocab->system_id = mistral5_marker(vocab, "[SYSTEM_PROMPT]");
    vocab->user_id = mistral5_marker(vocab, "[INST]");
    vocab->assistant_id = mistral5_marker(vocab, "[/INST]");
    vocab->observation_id = mistral5_marker(vocab, "[TOOL_RESULTS]");
    vocab->sop_id = -1;
    vocab->think_start_id = mistral5_marker(vocab, "[THINK]");
    vocab->think_end_id = mistral5_marker(vocab, "[/THINK]");
    vocab->tool_call_start_id = mistral5_marker(vocab, "[TOOL_CALLS]");
    vocab->tool_call_end_id = -1;
    vocab->tool_response_start_id = mistral5_marker(vocab, "[TOOL_RESULTS]");
    vocab->tool_response_end_id = mistral5_marker(vocab, "[/TOOL_RESULTS]");
    vocab->arg_key_start_id = -1;
    vocab->arg_key_end_id = -1;
    vocab->arg_value_start_id = mistral5_marker(vocab, "[ARGS]");
    vocab->arg_value_end_id = -1;
    vocab->dsml_id = -1;
    vocab->im_start_id = -1;
    vocab->im_end_id = -1;
    vocab->endoftext_id = -1;
    vocab->start_id = -1;
    vocab->message_id = -1;
    vocab->eom_id = -1;
    vocab->eot_id = vocab->eos_id;
}

static void mistral5_chat_think_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode,
                                       token_vec *out) {
    (void)vocab;
    (void)out;
    g_mistral5_think_mode = think_mode;
}

static void mistral5_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                                         const char *content) {
    if (!role) role = "user";
    if (!content) content = "";
    const int system_begin = mistral5_marker(vocab, "[SYSTEM_PROMPT]");
    const int system_end = mistral5_marker(vocab, "[/SYSTEM_PROMPT]");
    const int inst_begin = mistral5_marker(vocab, "[INST]");
    const int inst_end = mistral5_marker(vocab, "[/INST]");
    const int results_begin = mistral5_marker(vocab, "[TOOL_RESULTS]");
    const int results_end = mistral5_marker(vocab, "[/TOOL_RESULTS]");
    if (!strcmp(role, "system") || !strcmp(role, "developer")) {
        if (system_begin >= 0) token_vec_push(tokens, system_begin);
        mistral5_tokenize_text(vocab, content, 0, tokens);
        if (system_end >= 0) token_vec_push(tokens, system_end);
    } else if (!strcmp(role, "assistant")) {
        mistral5_tokenize_rendered(vocab, content, strlen(content), 0, tokens);
        if (vocab->eos_id >= 0) token_vec_push(tokens, vocab->eos_id);
    } else if (!strcmp(role, "tool") || !strcmp(role, "observation") ||
               !strcmp(role, "function")) {
        if (results_begin >= 0) token_vec_push(tokens, results_begin);
        mistral5_tokenize_text(vocab, content, 0, tokens);
        if (results_end >= 0) token_vec_push(tokens, results_end);
    } else {
        const int settings = mistral5_marker(vocab, "[MODEL_SETTINGS]");
        if (!mistral5_tokens_have(tokens, settings))
            mistral5_chat_settings(vocab, g_mistral5_think_mode, tokens);
        if (inst_begin >= 0) token_vec_push(tokens, inst_begin);
        mistral5_tokenize_text(vocab, content, 0, tokens);
        if (inst_end >= 0) token_vec_push(tokens, inst_end);
    }
}

static void mistral5_chat_append_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode,
                                                  token_vec *out) {
    (void)vocab;
    (void)out;
    g_mistral5_think_mode = think_mode;
}

static void mistral5_encode_chat_prompt(const ds4_vocab *vocab, const char *system,
                                        const char *prompt, ds4_think_mode think_mode,
                                        token_vec *out) {
    if (vocab->bos_id < 0 || vocab->eos_id < 0 ||
        mistral5_marker(vocab, "[INST]") < 0 || mistral5_marker(vocab, "[/INST]") < 0)
        ds4_die("this tokenizer does not provide the Mistral 5 chat markers; use raw prompt tokenization");
    g_mistral5_think_mode = think_mode;
    chat_push_bos_sequence(vocab, out);
    if (system && system[0]) {
        token_vec_push(out, mistral5_marker(vocab, "[SYSTEM_PROMPT]"));
        mistral5_tokenize_text(vocab, system, 0, out);
        token_vec_push(out, mistral5_marker(vocab, "[/SYSTEM_PROMPT]"));
    }
    mistral5_chat_settings(vocab, think_mode, out);
    token_vec_push(out, mistral5_marker(vocab, "[INST]"));
    mistral5_tokenize_text(vocab, prompt ? prompt : "", 0, out);
    token_vec_push(out, mistral5_marker(vocab, "[/INST]"));
    mistral5_chat_append_assistant_prefix(vocab, think_mode, out);
}

static void mistral5_chat_append_system_rendered(const ds4_vocab *vocab, token_vec *tokens,
                                                 const char *rendered, bool with_think_mode,
                                                 ds4_think_mode think_mode) {
    (void)with_think_mode;
    g_mistral5_think_mode = think_mode;
    const int system_begin = mistral5_marker(vocab, "[SYSTEM_PROMPT]");
    const int system_end = mistral5_marker(vocab, "[/SYSTEM_PROMPT]");
    if (system_begin >= 0) token_vec_push(tokens, system_begin);
    if (rendered && rendered[0])
        mistral5_tokenize_rendered(vocab, rendered, strlen(rendered), 0, tokens);
    if (system_end >= 0) token_vec_push(tokens, system_end);
}

#endif
