#include "../ds4_unity.c"

static void print_tokens(const ds4_vocab *v, const token_vec *t) {
    printf("{\"ids\":[");
    for (int i = 0; i < t->len; i++) printf("%s%d", i ? ", " : "", t->v[i]);
    printf("],\"text\":\"");
    for (int i = 0; i < t->len; i++) {
        size_t len = 0;
        char *s = vocab_token_text(v, t->v[i], &len);
        for (size_t j = 0; j < len; j++) {
            const unsigned char c = (unsigned char)s[j];
            if (c == '"' || c == '\\') printf("\\%c", c);
            else if (c < 0x20) printf("\\u%04x", c);
            else putchar(c);
        }
        free(s);
    }
    printf("\"]}\n");
}

static int count_bad(const float *logits, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++) bad += !isfinite(logits[i]);
    return bad;
}

static int fixed_frontier_logits(ds4_engine *e, int ctx, const ds4_tokens *prefix,
                                 int prefill_len, const char *path, float *logits, int n, int *winner) {
    const ds4_tokens prefill = {.v = prefix->v, .len = prefill_len, .cap = prefill_len};
    ds4_session *s = NULL;
    char err[256] = "";
    int failed = 1;
    if (ds4_session_create(&s, e, ctx) != 0) {
        fprintf(stderr, "FAIL fixed frontier %s: session creation failed\n", path);
        goto done;
    }
    if (ds4_session_sync(s, &prefill, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL fixed frontier %s: prefill of %d tokens: %s\n", path, prefill_len, err);
        goto done;
    }
    for (int i = prefill_len; i < prefix->len; i++) {
        if (ds4_session_eval(s, prefix->v[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL fixed frontier %s: forced token %d at index %d: %s\n",
                    path, prefix->v[i], i, err);
            goto done;
        }
    }
    const int copied = ds4_session_copy_logits(s, logits, n);
    if (copied != n) {
        fprintf(stderr, "FAIL fixed frontier %s: copied %d of %d logits\n", path, copied, n);
        goto done;
    }
    int top = 0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(logits[i])) {
            fprintf(stderr, "FAIL fixed frontier %s: logit at token %d is not finite\n", path, i);
            goto done;
        }
        if (logits[i] > logits[top]) top = i;
    }
    const int session_top = ds4_session_argmax(s);
    if (session_top != top) {
        fprintf(stderr, "FAIL fixed frontier %s: session argmax %d differs from copied logits argmax %d\n",
                path, session_top, top);
        goto done;
    }
    *winner = top;
    failed = 0;
done:
    if (s) ds4_session_free(s);
    return failed;
}

static int check_fixed_frontier(ds4_engine *e, int ctx, const char *prompt, const ds4_tokens *tokens,
                                float *la, float *lb, int n) {
    const char *witness_prompt = "The capital of France is";
    const int prompt_len = 29;
    int ids[] = {
        120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121, 120025,
        120000, 3717, 120001, 802, 8778, 299, 12749, 341, 120025,
        120000, 611, 10372, 120001, 120029, 120030,
        802, 8778, 299, 12749, 341, 1574, 65431, 37043, 120025, 120025,
    };
    const int prefix_len = sizeof(ids) / sizeof(ids[0]);
    for (int i = 0; i < prefix_len; i++) {
        if (ids[i] < 0 || ids[i] >= n) {
            fprintf(stderr, "FAIL fixed frontier: token %d at index %d is outside vocabulary of %d\n", ids[i], i, n);
            return 1;
        }
    }
    ds4_tokens encoded = {0};
    if (strcmp(prompt, witness_prompt) != 0) {
        ds4_encode_chat_prompt(e, NULL, witness_prompt, DS4_THINK_NONE, &encoded);
        tokens = &encoded;
    }
    int failed = 0;
    if (tokens->len != prompt_len) {
        fprintf(stderr, "FAIL fixed frontier prompt: got %d tokens, expected %d\n", tokens->len, prompt_len);
        failed = 1;
    } else {
        for (int i = 0; i < prompt_len; i++) {
            if (tokens->v[i] != ids[i]) {
                fprintf(stderr, "FAIL fixed frontier prompt: token %d is %d, expected %d\n",
                        i, tokens->v[i], ids[i]);
                failed = 1;
                break;
            }
        }
    }
    ds4_tokens_free(&encoded);
    if (failed) return 1;

    const ds4_tokens prefix = {.v = ids, .len = prefix_len, .cap = prefix_len};
    int decoded_top, fresh_top;
    failed = fixed_frontier_logits(e, ctx, &prefix, prompt_len, "decode", la, n, &decoded_top);
    failed += fixed_frontier_logits(e, ctx, &prefix, prefix_len, "prefill", lb, n, &fresh_top);
    if (failed) return failed;

    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        const double gap = fabs((double)la[i] - lb[i]);
        if (gap > worst) worst = gap;
    }
    printf("{\"check\":\"fixed_frontier\",\"step\":%d,\"prompt_tokens\":%d,\"prefix_tokens\":%d,"
           "\"decoded\":%d,\"prefilled\":%d,\"logit_gap\":%.17g}\n",
           prefix_len - prompt_len, prompt_len, prefix_len, decoded_top, fresh_top, worst);
    if (decoded_top != fresh_top) {
        fprintf(stderr, "FAIL fixed frontier: expected equal winners, got decode %d and prefill %d\n",
                decoded_top, fresh_top);
        return 1;
    }
    return 0;
}

static int sync_new(ds4_engine *e, int ctx, const ds4_tokens *t, const ds4_vision_span *images, size_t image_count,
                    ds4_session **out, char *err, size_t errlen) {
    *out = NULL;
    if (ds4_session_create(out, e, ctx) != 0) {
        snprintf(err, errlen, "a session of %d tokens was not created", ctx);
        return 1;
    }
    return ds4_session_sync_multimodal(*out, t, images, image_count, err, errlen) != 0;
}

static int save_to_memory(ds4_session *s, char **buf, size_t *len, char *err, size_t errlen) {
    FILE *fp = open_memstream(buf, len);
    if (!fp) {
        snprintf(err, errlen, "no memory stream");
        return 1;
    }
    const int rc = ds4_session_save_payload(s, fp, err, errlen);
    return (fclose(fp) != 0) | (rc != 0);
}

enum { ROUND_TRIP_DECODE_STEPS = 8 };

static int run_round_trip(ds4_engine *e, int ctx, const char *label, const ds4_tokens *tokens,
                          const ds4_vision_span *images, size_t image_count, const ds4_tokens *next,
                          const ds4_vision_span *next_images, size_t next_image_count, int V) {
    const ds4_tokens prompt = *tokens;
    int failures = 0;
    char err[256] = "";
    ds4_session *a = NULL, *b = NULL, *wide = NULL;
    char *buf = NULL;
    size_t len = 0;
    float *la = malloc((size_t)V * sizeof(float)), *lb = malloc((size_t)V * sizeof(float));
    if (!la || !lb || sync_new(e, ctx, &prompt, images, image_count, &a, err, sizeof(err)) ||
        save_to_memory(a, &buf, &len, err, sizeof(err))) {
        fprintf(stderr, "FAIL %s round trip: the prompt of %d tokens was not saved: %s\n", label, prompt.len, err);
        failures++;
    }
    const uint64_t bytes = a ? ds4_session_payload_bytes(a) : 0;
    if (!failures && (uint64_t)len != bytes) {
        fprintf(stderr, "FAIL round trip: the snapshot wrote %zu bytes where it was sized %llu\n",
                len, (unsigned long long)bytes);
        failures++;
    }
    if (!failures && sync_new(e, 2 * ctx, &prompt, images, image_count, &wide, err, sizeof(err))) {
        fprintf(stderr, "FAIL round trip: the %d-token session did not prefill: %s\n", 2 * ctx, err);
        failures++;
    }
    if (!failures && ds4_session_payload_bytes(wide) != bytes) {
        fprintf(stderr, "FAIL round trip: %d rows take %llu bytes in a %d-token context and %llu in a %d-token one\n",
                prompt.len, (unsigned long long)bytes, ctx,
                (unsigned long long)ds4_session_payload_bytes(wide), 2 * ctx);
        failures++;
    }
    if (!failures) {
        FILE *fp = fmemopen(buf, len, "rb");
        if (!fp || ds4_session_create(&b, e, ctx) != 0 || ds4_session_load_payload(b, fp, len, err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL round trip: the saved session did not load: %s\n", err);
            failures++;
        }
        if (fp) fclose(fp);
    }
    if (!failures) {
        const ds4_tokens *held = ds4_session_tokens(b);
        bool same = ds4_session_pos(b) == prompt.len && held && held->len == prompt.len;
        for (int i = 0; same && i < prompt.len; i++) same = held->v[i] == prompt.v[i];
        if (!same) {
            fprintf(stderr, "FAIL round trip: the loaded session is at %d where %d tokens were saved\n",
                    ds4_session_pos(b), prompt.len);
            failures++;
        }
    }
    if (!failures && next &&
        (ds4_session_sync_multimodal(a, next, next_images, next_image_count, err, sizeof(err)) != 0 ||
         ds4_session_sync_multimodal(b, next, next_images, next_image_count, err, sizeof(err)) != 0)) {
        fprintf(stderr, "FAIL %s round trip: the next turn of %d tokens did not prefill: %s\n", label, next->len, err);
        failures++;
    }
    for (int k = 0; !failures && k <= ROUND_TRIP_DECODE_STEPS; k++) {
        if (ds4_session_copy_logits(a, la, V) != V || ds4_session_copy_logits(b, lb, V) != V ||
            memcmp(la, lb, (size_t)V * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL %s round trip step %d: the loaded session's logits are not the unbroken one's\n",
                    label, k);
            failures++;
            break;
        }
        if (k == ROUND_TRIP_DECODE_STEPS) break;
        const int t = ds4_session_argmax(a);
        printf("{\"round_trip_step\":%d,\"token\":%d}\n", k, t);
        if (ds4_session_eval(a, t, err, sizeof(err)) != 0 || ds4_session_eval(b, t, err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL %s round trip step %d: %s\n", label, k, err);
            failures++;
        }
    }
    if (!failures && ds4_session_payload_bytes(a) <= bytes) {
        fprintf(stderr, "FAIL round trip: the snapshot did not grow with %d more rows (%llu then %llu bytes)\n",
                ROUND_TRIP_DECODE_STEPS, (unsigned long long)bytes,
                (unsigned long long)ds4_session_payload_bytes(a));
        failures++;
    }
    printf("{\"round_trip\":\"%s\",\"rows\":%d,\"payload_bytes\":%llu,\"failures\":%d}\n", label, prompt.len,
           (unsigned long long)bytes, failures);
    free(buf);
    free(la);
    free(lb);
    if (a) ds4_session_free(a);
    if (b) ds4_session_free(b);
    if (wide) ds4_session_free(wide);
    return failures;
}

static int run_text_round_trip(ds4_engine *e, int ctx, int V) {
    static const char sentence[] = "The river runs past the old mill, and the miller counts the sacks of grain.\n";
    ds4_session *probe = NULL;
    if (ds4_session_create(&probe, e, ctx) != 0) {
        fprintf(stderr, "FAIL text round trip: a session of %d tokens was not created\n", ctx);
        return 1;
    }
    const uint32_t ring = probe->hy4_graph->ring;
    ds4_session_free(probe);

    const uint64_t first = 2ull * ring + 1u;
    const uint64_t end = 2ull * ring + HY4_N_SWA;
    if (ring < HY4_N_SWA || ctx > INT_MAX / 2 || end > INT_MAX / 2u) {
        fprintf(stderr, "FAIL text round trip: cannot size doubled contexts for the %u-row ring\n", ring);
        return 1;
    }
    const ds4_vocab *vocab = &e->vocab;
    ds4_tokens prompt = {0}, line = {0}, suffix = {0};
    hy4_open(vocab, "system", &prompt);
    hy4_reasoning_mode(vocab, DS4_THINK_NONE, &prompt);
    hy4_close(vocab, &prompt);
    hy4_open(vocab, "user", &prompt);
    hy4_tokenize_escaped(vocab, sentence, false, &line);
    hy4_close(vocab, &suffix);
    ds4_chat_append_assistant_prefix(e, &suffix, DS4_THINK_NONE);

    if (line.len > 0 && line.len < HY4_N_SWA) {
        while ((uint64_t)prompt.len + (uint64_t)suffix.len < first)
            for (int i = 0; i < line.len; i++) ds4_tokens_push(&prompt, line.v[i]);
    }
    for (int i = 0; i < suffix.len; i++) ds4_tokens_push(&prompt, suffix.v[i]);
    ds4_tokens_free(&line);
    ds4_tokens_free(&suffix);

    int failures = 1;
    const uint64_t needed = (uint64_t)prompt.len + ROUND_TRIP_DECODE_STEPS;
    if ((uint64_t)prompt.len < first || needed >= end) {
        fprintf(stderr, "FAIL text round trip: %d prompt tokens and %d decode tokens do not keep the window split "
                        "across the %u-row ring's second end\n", prompt.len, ROUND_TRIP_DECODE_STEPS, ring);
    } else {
        if (needed > (uint64_t)ctx) ctx = (int)needed;
        failures = run_round_trip(e, ctx, "text", &prompt, NULL, 0, NULL, NULL, 0, V);
    }
    ds4_tokens_free(&prompt);
    return failures;
}

static void append_image_turn(ds4_engine *e, ds4_tokens *prompt, ds4_vision_span *span) {
    const ds4_vocab *vocab = &e->vocab;
    hy4_open(vocab, "user", prompt);
    bpe_tokenize_text(vocab, "Look at this image.\n", prompt);
    ds4_tokens_push(prompt, vocab_lookup(vocab, "<｜hy_image▁start" DS4_HY4_TK "｜>"));
    span->token_start = (uint32_t)prompt->len;
    for (uint32_t i = 0; i < span->embedding.token_count; i++) ds4_tokens_push(prompt, e->vision_image_token);
    ds4_tokens_push(prompt, vocab_lookup(vocab, "<｜hy_image▁end" DS4_HY4_TK "｜>"));
    bpe_tokenize_text(vocab, "\nWhat colour is the disc? Answer in one word.", prompt);
    hy4_close(vocab, prompt);
    ds4_chat_append_assistant_prefix(e, prompt, DS4_THINK_NONE);
}

static int run_image_round_trip(ds4_engine *e, int ctx, int V) {
    enum { IMAGE_ROWS = 4, IMAGE_COLS = 5 };
    const uint32_t n = IMAGE_ROWS * IMAGE_COLS;
    ds4_vision_span span = {.embedding = {.token_count = n, .grid_height = IMAGE_ROWS * HY4_N_VISION_MERGE,
                                          .grid_width = (IMAGE_COLS - 1) * HY4_N_VISION_MERGE}};
    span.embedding.data = malloc((size_t)n * HY4_N_EMBD * sizeof(float));
    for (size_t i = 0; span.embedding.data && i < (size_t)n * HY4_N_EMBD; i++)
        span.embedding.data[i] = 0.02f * sinf(0.37f * (float)(i % HY4_N_EMBD) + 1.3f * (float)(i / HY4_N_EMBD));
    for (size_t i = 0; i < sizeof(span.embedding.fingerprint); i++) span.embedding.fingerprint[i] = (uint8_t)(i * 37u);
    ds4_tokens image = {0}, text = {0}, both = {0};
    ds4_chat_begin(e, &image);
    append_image_turn(e, &image, &span);
    for (int words = 0; words < 8 && (text.len == 0 || text.len % HY4_POOL_RATIO == 0); words++) {
        text.len = 0;
        ds4_chat_begin(e, &text);
        char ask[256] = "Describe a red disc";
        for (int w = 0; w < words; w++) strcat(ask, " please");
        g_ds4_family->chat.append_message(&e->vocab, &text, "user", ask);
        g_ds4_family->chat.append_message(&e->vocab, &text, "assistant", "A red disc on white.");
    }
    for (int i = 0; i < text.len; i++) ds4_tokens_push(&both, text.v[i]);
    ds4_vision_span later = span;
    append_image_turn(e, &both, &later);
    int failures = 0;
    if (!span.embedding.data) {
        fprintf(stderr, "FAIL image round trip: no memory for the image rows\n");
        failures++;
    } else if (span.token_start + n >= (uint32_t)image.len) {
        fprintf(stderr, "FAIL image round trip: the image does not end before the snapshot\n");
        failures++;
    } else if (image.len % HY4_POOL_RATIO == 0) {
        fprintf(stderr, "FAIL image round trip: %d tokens leave no open pool to restore\n", image.len);
        failures++;
    } else {
        failures += run_round_trip(e, ctx, "image", &image, &span, 1, NULL, NULL, 0, V);
    }
    if (!failures && text.len % HY4_POOL_RATIO == 0) {
        fprintf(stderr, "FAIL text then image round trip: the text turn's %d tokens close their last pool\n", text.len);
        failures++;
    }
    if (!failures)
        failures += run_round_trip(e, ctx, "text then image", &text, NULL, 0, &both, &later, 1, V);
    free(span.embedding.data);
    ds4_tokens_free(&image);
    ds4_tokens_free(&text);
    ds4_tokens_free(&both);
    return failures;
}

static int run_engine(const char *model, const char *prompt) {
    const char *tol = getenv("DS4_TEST_LOGIT_TOLERANCE");
    const bool measured = tol && tol[0];
    char *tol_end = NULL;
    const float tolerance = measured ? strtof(tol, &tol_end) : 0.0f;
    if (measured && (*tol_end != '\0' || !isfinite(tolerance) || tolerance < 0.0f)) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_LOGIT_TOLERANCE=%s\n", tol);
        return 1;
    }
    float observed_max_abs = 0.0f;
    ds4_engine_options opt = {.model_path = model, .backend = DS4_BACKEND_METAL,
                              .context_size = 8192, .power_percent = 100};
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "FAIL engine: the model did not open\n");
        return 1;
    }
    e->vision_ready = true;
    const int V = ds4_engine_vocab_size(e);
    ds4_tokens tokens = {0}, all = {0};
    ds4_encode_chat_prompt(e, NULL, prompt, DS4_THINK_NONE, &tokens);
    for (int i = 0; i < tokens.len; i++) ds4_tokens_push(&all, tokens.v[i]);
    ds4_session *s = NULL, *twin = NULL;
    char err[256] = "";
    int failures = 0, gen[12], n_gen = 0;
    float *la = malloc((size_t)V * sizeof(float)), *lb = malloc((size_t)V * sizeof(float));
    const int frontier_failures =
        la && lb ? check_fixed_frontier(e, opt.context_size, prompt, &tokens, la, lb, V) : 0;
    if (!la || !lb || ds4_session_create(&s, e, opt.context_size) != 0 ||
        ds4_session_sync(s, &tokens, err, sizeof(err)) != 0 ||
        ds4_session_create(&twin, e, opt.context_size) != 0 ||
        ds4_session_sync(twin, &tokens, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL engine: the prompt did not prefill: %s\n", err);
        failures++;
    }
    for (int k = 0; !failures && k < 12; k++) {
        ds4_session_copy_logits(s, la, V);
        const int bad = count_bad(la, V);
        if (bad) {
            fprintf(stderr, "FAIL decode: %d of %d logits are not finite at step %d\n", bad, V, k);
            failures++;
            break;
        }
        ds4_session_copy_logits(twin, lb, V);
        if (memcmp(la, lb, (size_t)V * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL decode step %d: a second session decoding the same tokens has other logits\n", k);
            failures++;
            break;
        }
        gen[n_gen++] = ds4_session_argmax(s);
        if (k >= 1) {
            ds4_session *fresh = NULL;
            if (ds4_session_create(&fresh, e, opt.context_size) != 0 ||
                ds4_session_sync(fresh, &all, err, sizeof(err)) != 0) {
                fprintf(stderr, "FAIL prefill of %d tokens: %s\n", all.len, err);
                failures++;
            } else {
                ds4_session_copy_logits(fresh, lb, V);
                const int fresh_bad = count_bad(lb, V);
                float max_abs = 0.0f;
                for (int i = 0; i < V; i++) {
                    const float d = fabsf(la[i] - lb[i]);
                    if (d > max_abs) max_abs = d;
                }
                if (max_abs > observed_max_abs) observed_max_abs = max_abs;
                const int fresh_top = ds4_session_argmax(fresh);
                printf("{\"step\":%d,\"decoded\":%d,\"prefilled\":%d,\"max_abs\":%g}\n", k, gen[k], fresh_top,
                       (double)max_abs);
                if (fresh_bad) {
                    fprintf(stderr, "FAIL prefill at step %d: %d of %d logits are not finite\n", k, fresh_bad, V);
                    failures++;
                } else if ((measured && max_abs > tolerance) || fresh_top != gen[k]) {
                    fprintf(stderr, "FAIL decode step %d: top %d where a prefill of the same %d tokens has top %d, "
                            "logits max_abs=%g tolerance=%s\n", k, gen[k], all.len, fresh_top, (double)max_abs,
                            measured ? tol : "not set");
                    const int decoded_top = gen[k];
                    if (decoded_top >= 0 && decoded_top < V && fresh_top >= 0 && fresh_top < V &&
                        decoded_top != fresh_top) {
                        fprintf(stderr, "  id %d: decode=%g prefill=%g; id %d: decode=%g prefill=%g; "
                                "winner margins: decode=%g prefill=%g\n",
                                decoded_top, (double)la[decoded_top], (double)lb[decoded_top],
                                fresh_top, (double)la[fresh_top], (double)lb[fresh_top],
                                (double)la[decoded_top] - la[fresh_top], (double)lb[fresh_top] - lb[decoded_top]);
                    }
                    failures++;
                }
            }
            if (fresh) ds4_session_free(fresh);
        }
        ds4_tokens_push(&all, gen[k]);
        if (!failures && (ds4_session_eval(s, gen[k], err, sizeof(err)) != 0 ||
                          ds4_session_eval(twin, gen[k], err, sizeof(err)) != 0)) {
            fprintf(stderr, "FAIL decode step %d: %s\n", k, err);
            failures++;
        }
    }
    char text[2048] = "";
    size_t at = 0;
    for (int k = 0; k < n_gen; k++) {
        size_t len = 0;
        char *piece = ds4_token_text(e, gen[k], &len);
        if (piece && at + len < sizeof(text)) { memcpy(text + at, piece, len); at += len; text[at] = '\0'; }
        free(piece);
    }
    printf("{\"prompt\":\"%s\",\"answer_tokens\":%d,\"answer\":\"", prompt, n_gen);
    for (size_t i = 0; i < at; i++) {
        const unsigned char c = (unsigned char)text[i];
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    printf("\"}\n");
    printf("{\"decode_against_prefill\":{\"steps\":%d,\"max_abs\":%g,\"tolerance\":\"%s\"}}\n", n_gen - 1,
           (double)observed_max_abs, measured ? tol : "not set");
    if (!failures && !strstr(text, "Paris")) {
        fprintf(stderr, "FAIL answer: the capital of France is not named\n");
        failures++;
    }
    free(la); free(lb);
    if (s) ds4_session_free(s);
    if (twin) ds4_session_free(twin);
    if (!failures)
        failures += run_text_round_trip(e, opt.context_size, V);
    if (!failures)
        failures += run_image_round_trip(e, opt.context_size, V);
    ds4_engine_close(e);
    return failures + frontier_failures;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "usage: %s MODEL [SYSTEM] PROMPT\n", argv[0]);
        return 2;
    }
    const char *system = argc == 4 ? argv[2] : NULL;
    const char *prompt = argv[argc - 1];
    ds4_model m;
    model_open(&m, argv[1], false, false);
    config_validate_model(&m);
    ds4_vocab v;
    vocab_load(&v, &m);
    token_vec t = {0};
    g_ds4_family->chat.encode_prompt(&v, system, prompt, DS4_THINK_HIGH, &t);
    int failures = 0;
    if (t.len < 6 || t.v[0] != 120000 || t.v[t.len - 1] != 120029) {
        fprintf(stderr, "FAIL template: %d tokens, first %d, last %d\n",
                t.len, t.len ? t.v[0] : -1, t.len ? t.v[t.len - 1] : -1);
        failures++;
    }
    print_tokens(&v, &t);
    token_vec n = {0};
    g_ds4_family->chat.encode_prompt(&v, system, prompt, DS4_THINK_NONE, &n);
    if (n.len < 2 || n.v[n.len - 1] != 120030 || n.v[n.len - 2] != 120029) {
        fprintf(stderr, "FAIL no_think template: %d tokens\n", n.len);
        failures++;
    }
    print_tokens(&v, &n);
    token_vec chat = {0};
    g_ds4_family->chat.encode_prompt(&v, NULL, prompt, DS4_THINK_HIGH, &chat);
    g_ds4_family->chat.append_message(&v, &chat, "user", prompt);
    const int assistant_at = chat.len;
    g_ds4_family->chat.append_message(&v, &chat, "assistant", "Paris.");
    const int middle = vocab_lookup(&v, HY4_MIDDLE);
    const int think_open = vocab_lookup(&v, HY4_THINK_START);
    const int think_close = vocab_lookup(&v, HY4_THINK_END);
    int at = assistant_at;
    while (at < chat.len && chat.v[at] != middle) at++;
    if (at + 2 >= chat.len || chat.v[at + 1] != think_open || chat.v[at + 2] != think_close) {
        fprintf(stderr, "FAIL assistant history: hy_middle is not followed by <think></think>\n");
        failures++;
    }
    print_tokens(&v, &chat);
    if (!failures) failures += run_engine(argv[1], prompt);
    printf("{\"failures\":%d}\n", failures);
    return failures ? 1 : 0;
}
