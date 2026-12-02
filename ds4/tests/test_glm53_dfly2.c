#include "../ds4_unity.c"

enum { GLM53_DFLY2_TOKENS = 256, GLM53_DFLY2_CTX = 16384, GLM53_DFLY2_CASES = 5, GLM53_DFLY2_TEXT = 1u << 20 };

static const char glm53_dfly2_prompt[] =
    "Write a Python module that parses an INI file into nested dictionaries. Support sections, comments "
    "starting with ';' or '#', quoted values, and line continuations. Include docstrings and a short example "
    "at the bottom.";

typedef struct {
    const char *name;
    uint32_t below;
    bool image;
    bool plain_first;
} glm53_dfly2_case;

static const glm53_dfly2_case glm53_dfly2_cases[GLM53_DFLY2_CASES] = {
    { "short", 0, false, false },
    { "after plain decode", 0, false, true },
    { "across 2048", 2048, false, false },
    { "across 4096", 4096, false, false },
    { "image", 0, true, false },
};

static int glm53_dfly2_notes(ds4_engine *e, uint32_t below, ds4_tokens *out) {
    char *text = malloc(GLM53_DFLY2_TEXT);
    if (!text) return 1;
    for (uint32_t notes = below / 40u; notes < below; notes++) {
        size_t at = 0;
        for (uint32_t i = 0; i < notes && at + 256 < GLM53_DFLY2_TEXT; i++)
            at += (size_t)snprintf(text + at, GLM53_DFLY2_TEXT - at,
                                   "Note %u: the mill at bend %u ground %u sacks of barley before the river froze. ",
                                   i + 1u, (i * 7u) % 31u + 1u, (i * 13u) % 97u + 3u);
        snprintf(text + at, GLM53_DFLY2_TEXT - at, "Summarize what the notes say about the mills, bend by bend.");
        ds4_tokens_free(out);
        *out = (ds4_tokens){0};
        ds4_encode_chat_prompt(e, NULL, text, DS4_THINK_NONE, out);
        if ((uint32_t)out->len + 64u < below) continue;
        free(text);
        return (uint32_t)out->len < below && (uint32_t)out->len + GLM53_DFLY2_TOKENS > below + 64u ? 0 : 1;
    }
    free(text);
    return 1;
}

static int glm53_dfly2_generate(ds4_session *s, bool spec, bool plain_first, int *out, char *err, size_t errlen) {
    int n = 0, accepted[DS4_DFLASH_MAX_BLOCK + 1];
    while (n < GLM53_DFLY2_TOKENS) {
        const int token = ds4_session_argmax(s);
        if (!spec || (plain_first && n == 0)) {
            out[n++] = token;
            if (n < GLM53_DFLY2_TOKENS && ds4_session_eval(s, token, err, errlen) != 0) return -1;
            continue;
        }
        const int got = ds4_session_eval_speculative_argmax(s, token, GLM53_DFLY2_TOKENS - n, -1, accepted,
                                                            (int)(sizeof(accepted) / sizeof(accepted[0])),
                                                            err, errlen);
        if (got <= 0) {
            if (!err[0]) snprintf(err, errlen, "a speculative step at token %d returned %d", n, got);
            return -1;
        }
        for (int i = 0; i < got && n < GLM53_DFLY2_TOKENS; i++) out[n++] = accepted[i];
    }
    return n;
}

static int glm53_dfly2_case_run(ds4_engine *e, const glm53_dfly2_case *c, const char *image, bool spec, int *out,
                                int *prompt_len, uint64_t *drafted, uint64_t *held_taken, char *err, size_t errlen) {
    ds4_tokens prompt = {0};
    ds4_vision_embedding embedding = {0};
    ds4_vision_span span = {0};
    int n = -1;
    if (c->image) {
        const char *parts[2] = { "", "Describe this image in detail: every object, its color and where it sits." };
        ds4_chat_begin(e, &prompt);
        if (!ds4_engine_vision_encode_file(e, image, &embedding, err, errlen) ||
            !ds4_chat_append_multimodal_message(e, &prompt, "user", parts, &embedding, 1, &span, err, errlen)) {
            if (!err[0]) snprintf(err, errlen, "the image prompt was not built");
            goto done;
        }
        ds4_chat_append_assistant_prefix(e, &prompt, DS4_THINK_NONE);
    } else if (c->below) {
        if (glm53_dfly2_notes(e, c->below, &prompt) != 0) {
            snprintf(err, errlen, "no prompt sized to end just below position %u", c->below);
            goto done;
        }
    } else {
        ds4_encode_chat_prompt(e, NULL, glm53_dfly2_prompt, DS4_THINK_NONE, &prompt);
    }
    *prompt_len = prompt.len;
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, GLM53_DFLY2_CTX) != 0) {
        snprintf(err, errlen, "a session of %d tokens was not created", GLM53_DFLY2_CTX);
        goto done;
    }
    const int synced = c->image ? ds4_session_sync_multimodal(s, &prompt, &span, 1, err, errlen)
                                : ds4_session_sync(s, &prompt, err, errlen);
    if (synced == 0) n = glm53_dfly2_generate(s, spec, c->plain_first, out, err, errlen);
    else if (!err[0]) snprintf(err, errlen, "the prompt did not prefill");
    uint64_t cycles = 0;
    *drafted = 0;
    if (held_taken) *held_taken = 0;
    if (n >= 0 && spec) {
        ds4_session_draft_counts(s, &cycles, drafted);
        if (held_taken) *held_taken = s->spec_held.taken;
    }
    ds4_session_free(s);
done:
    ds4_vision_embedding_free(&embedding);
    ds4_tokens_free(&prompt);
    return n;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s GLM53_MODEL DFLY2_GGUF GLM53_MMPROJ IMAGE\n", argv[0]);
        return 2;
    }
    ds4_engine_options opt = {.model_path = argv[1], .backend = DS4_BACKEND_METAL,
                              .context_size = GLM53_DFLY2_CTX, .power_percent = 100, .vision_path = argv[3],
                              .mtp_path = argv[2], .dflash = true};
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "FAIL engine: the model did not open with the drafter\n");
        return 1;
    }
    int failures = 0;
    if (ds4_engine_mtp_draft_tokens(e) < 1) {
        fprintf(stderr, "FAIL DFly2: the engine opened with the drafter but drafts no tokens\n");
        failures++;
    }
    static int plain[GLM53_DFLY2_TOKENS], spec[GLM53_DFLY2_TOKENS];
    for (int k = 0; !failures && k < GLM53_DFLY2_CASES; k++) {
        const glm53_dfly2_case *c = &glm53_dfly2_cases[k];
        char err[256] = "";
        int plain_len = 0, spec_len = 0;
        uint64_t unused = 0, drafted = 0, held_taken = 0;
        if (glm53_dfly2_case_run(e, c, argv[4], false, plain, &plain_len, &unused, NULL, err, sizeof(err)) !=
                GLM53_DFLY2_TOKENS ||
            glm53_dfly2_case_run(e, c, argv[4], true, spec, &spec_len, &drafted, &held_taken, err, sizeof(err)) !=
                GLM53_DFLY2_TOKENS) {
            fprintf(stderr, "FAIL %s: %s\n", c->name, err);
            failures++;
            break;
        }
        int first = -1;
        for (int i = 0; i < GLM53_DFLY2_TOKENS && first < 0; i++)
            if (plain[i] != spec[i]) first = i;
        if (plain_len != spec_len) {
            fprintf(stderr, "FAIL %s: the prompt is %d tokens for the drafting session and %d for the plain one\n",
                    c->name, spec_len, plain_len);
            failures++;
        } else if (first >= 0) {
            fprintf(stderr, "FAIL %s token %d (position %d): DFly2 gave %d where one-row greedy decode gave %d\n",
                    c->name, first, plain_len + first, spec[first], plain[first]);
            failures++;
        }
        if (drafted == 0) {
            fprintf(stderr, "FAIL %s: no token was drafted, so the comparison proves nothing\n", c->name);
            failures++;
        }
        if (glm_dfly_window_enabled() && glm_dfly_held_on() && held_taken == 0) {
            fprintf(stderr, "FAIL %s: no held verify round was taken with DS4_GLM_DFLY2_HELD on\n", c->name);
            failures++;
        }
        printf("{\"case\":\"%s\",\"prompt\":%d,\"tokens\":%d,\"drafted\":%llu,\"held_taken\":%llu,\"first_difference\":%d}\n",
               c->name, plain_len, GLM53_DFLY2_TOKENS, (unsigned long long)drafted,
               (unsigned long long)held_taken, first);
    }
    ds4_engine_close(e);
    printf("{\"failures\":%d}\n", failures);
    return failures ? 1 : 0;
}
