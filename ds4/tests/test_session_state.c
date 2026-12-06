#include "../ds4_unity.c"
#include "../ds4_kvstore.h"
#include <assert.h>
#ifndef DS4_NO_GPU
#include <CommonCrypto/CommonDigest.h>
#endif

static void test_vision_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_span images[2] = {
        {.token_start = 100, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 150, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_prefix_matches(s, NULL, 0));
    assert(ds4_session_vision_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_state_matches(s, images, 1));
    images[0].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 1));
    ds4_vision_identity old = {.token_start = 50, .token_count = 10, .fingerprint = {1}};
    s->checkpoint_images = &old;
    s->checkpoint_image_count = 1;
    images[0].token_start = 50;
    assert(ds4_session_vision_state_matches(s, images, 1));
    assert(ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_state_matches(s, images, 2));
    assert(!ds4_session_vision_prefix_matches(s, NULL, 0));
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].token_start++;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].token_start--;
    images[0].token_start = 7;
    assert(ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 50);
    images[0].token_start = 7;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].embedding.token_count++;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    images[0].embedding.token_count--;
    images[0].token_start = 50;
    images[1].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    ds4_vision_identity pair[2] = {
        {.token_start = 50, .token_count = 10, .fingerprint = {1}},
        {.token_start = 70, .token_count = 10, .fingerprint = {2}},
    };
    s->checkpoint_images = pair;
    s->checkpoint_image_count = 2;
    images[0].token_start = 7;
    images[1].token_start = 8;
    images[1].embedding.fingerprint[31] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7 && images[1].token_start == 8);
    images[1].embedding.fingerprint[31] ^= 1;
    assert(ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 50 && images[1].token_start == 70);
    assert(ds4_session_vision_state_matches(s, images, 2));
    ds4_vision_span swapped[2] = {images[1], images[0]};
    assert(!ds4_session_rebase_vision_state(s, swapped, 2));
    assert(!ds4_session_vision_prefix_matches(s, swapped, 2));
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    free(s);
}

static void test_vision_fingerprint_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_identity ckpt = {.token_start = 50, .token_count = 10,
                                .fingerprint = {1}};
    s->checkpoint_images = &ckpt;
    s->checkpoint_image_count = 1;

    ds4_vision_span images[2] = {
        {.token_start = 50, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 90, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    images[0].token_start = 7;
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].embedding.token_count++;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    images[0].embedding.token_count--;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, NULL, 0));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images + 1, 1));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 0));
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_fingerprint_prefix_matches(NULL, images, 2));
    free(s);
}

static void test_rewind(void) {
    ds4_engine e = { .backend = DS4_BACKEND_CPU };
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 1024;
    for (int i = 0; i < 260; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = true;
    s->checkpoint_images = calloc(1, sizeof(*s->checkpoint_images));
    assert(s->checkpoint_images);
    s->checkpoint_image_count = 1;
    ds4_vision_identity *images = s->checkpoint_images;

    ds4_session_rewind(s, 260);
    assert(s->checkpoint_valid && s->mtp_draft_valid);
    ds4_session_rewind(s, 300);
    assert(s->checkpoint.len == 260 && s->checkpoint_valid);
    const int boundaries[] = {259, 256, 255, 128, 127, 4, 3, 0};
    for (size_t i = 0; i < sizeof(boundaries) / sizeof(*boundaries); i++) {
        s->checkpoint_valid = true;
        ds4_session_rewind(s, boundaries[i]);
        assert(s->checkpoint.len == boundaries[i]);
        assert(!s->checkpoint_valid && !s->mtp_draft_valid);
        assert(s->checkpoint_images == images && s->checkpoint_image_count == 1);
        assert(ds4_session_common_prefix(s, &s->checkpoint) == 0);
        assert(ds4_session_argmax(s) == -1);
        assert(ds4_session_argmax_excluding(s, 1) == -1);
        assert(ds4_session_argmax_ignoring_eos(s, DS4_THINK_NONE) == -1);
        uint64_t rng = 1;
        assert(ds4_session_sample(s, 1, 0, 1, 0, &rng) == -1);
        char err[256] = "";
        int accepted[2];
        assert(ds4_session_eval(s, 1, err, sizeof(err)) != 0);
        assert(strstr(err, "synchronized checkpoint"));
        assert(ds4_session_eval_speculative(s, 1, 2, -1, 1, 0, 1, 0,
                    &rng, accepted, 2, err, sizeof(err)) == -1);
    }
    ds4_session_rewind(s, -1);
    ds4_session_rewind(NULL, 0);
    ds4_session_free(s);
}

static void test_session_memory(void) {
    const uint64_t gib = UINT64_C(1) << 30;
    const ds4_context_memory two = { .total_bytes = 2*gib, .scratch_bytes = gib, .shared_scratch_bytes = gib };
    const ds4_context_memory three = { .total_bytes = 3*gib };
    const ds4_context_memory huge = { .total_bytes = UINT64_MAX };
    ds4_engine e = { .backend = DS4_BACKEND_METAL,
                     .placement_session_count_hint = 4 };
    assert(ds4_engine_glm_graph_budget(&e, &two) == 8*gib);
    e.glm_session_count = 1;
    e.glm_session_graph_bytes = 3*gib;
    assert(ds4_engine_glm_graph_budget(&e, &two) == 9*gib);
    e.glm_session_count = 4;
    e.glm_session_graph_bytes = 8*gib;
    assert(ds4_engine_glm_graph_budget(&e, &three) == 11*gib);
    e.placement_session_count_hint = 0;
    assert(ds4_engine_glm_graph_budget(&e, &three) == 11*gib);
    assert(ds4_engine_glm_graph_budget(&e, &huge) == UINT64_MAX);
    e.backend = DS4_BACKEND_CUDA;
    assert(ds4_engine_glm_graph_budget(&e, &three) == 3*gib);

    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    e.backend = DS4_BACKEND_CPU;
    s->engine = &e;
    s->glm_reserved_graph_bytes = 2*gib;
    ds4_session_free(s);
    assert(e.glm_session_count == 3 && e.glm_session_graph_bytes == 6*gib);
    e.backend = DS4_BACKEND_METAL;
    e.placement_session_count_hint = 4;
    assert(ds4_engine_glm_graph_budget(&e, &two) == 8*gib);
    e.glm_session_count = 0;
    e.glm_session_graph_bytes = 0;
    e.share_session_prefill_workspace = true;
    assert(ds4_engine_glm_graph_budget(&e, &two) == 5*gib);
}

static void test_payload_tokens(void) {
    FILE *fp = tmpfile();
    assert(fp);
    char err[256] = "";
    const uint32_t ids[] = {71, 19, 900, 4};
    for (size_t i = 0; i < 4; i++)
        assert(payload_write_u32(fp, ids[i], err, sizeof(err)) == 0);
    for (int i = 0; i < 65539; i++) assert(fputc('x', fp) != EOF);
    const long end = ftell(fp);
    assert(fputs("TRAILER", fp) >= 0);
    rewind(fp);
    ds4_tokens tokens = {0};
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) == 0);
    assert(tokens.len == 4);
    for (int i = 0; i < 4; i++) assert(tokens.v[i] == (int)ids[i]);
    assert(ftell(fp) == end && fgetc(fp) == 'T');
    ds4_tokens_free(&tokens);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, 15,
                                           &tokens, err, sizeof(err)) != 0);
    assert(ftell(fp) == 0 && tokens.len == 0);
    assert(payload_read_tokens_for_rebuild(fp, 0, end,
                                           &tokens, err, sizeof(err)) != 0);
    rewind(fp);
    assert(payload_write_u32(fp, DS4_N_VOCAB, err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) != 0);
    assert(tokens.len == 0);
    rewind(fp);
    assert(payload_write_u32(fp, ids[0], err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end + 8,
                                           &tokens, err, sizeof(err)) != 0);
    ds4_tokens_free(&tokens);
    fclose(fp);
}

static ds4_session *cpu_session_of_three_tokens(ds4_engine *e) {
    g_ds4_shape = DS4_SHAPE_FLASH;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    g_ds4_shape.n_layer = 1;
    g_ds4_shape.n_head_dim = 4;
    g_ds4_shape.n_vocab = 8;
    g_ds4_compress_ratios[0] = 0;
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = e;
    s->ctx_size = 8;
    s->prefill_cap = 1;
    s->checkpoint_valid = true;
    s->logits = calloc(DS4_N_VOCAB, sizeof(float));
    assert(s->logits);
    kv_cache_init(&s->cpu_cache, 8, 0);
    for (int i = 0; i < 3; i++) ds4_tokens_push(&s->checkpoint, i);
    s->cpu_cache.layer[0].n_raw = 3;
    const uint32_t bits = UINT32_C(0x3f9e0652);
    for (int i = 0; i < 3 * 4; i++)
        memcpy(s->cpu_cache.layer[0].raw_kv + i, &bits, sizeof(bits));
    return s;
}

typedef struct {
    ds4_session *session;
    ds4_kvstore *clear_on_confirm;
    char *rewrite_trailer_path;
    ds4_vision_span image;
    uint32_t long_bytes;
    bool abort_confirmation;
    bool cancelled;
    bool cancel_after_invalidation;
    int long_accepts;
    int short_accepts;
    int confirmations;
    int trailers;
} test_image_cache_request;

static bool test_cache_cancelled(void *ud) {
    const test_image_cache_request *req = ud;
    return req->cancelled ||
           (req->cancel_after_invalidation && !ds4_session_checkpoint_valid(req->session));
}

static ds4_kvstore_acceptance test_accept_image_cache(void *ud, uint32_t text_bytes,
                                                     uint8_t ext_flags) {
    test_image_cache_request *req = ud;
    assert(ext_flags & DS4_KVSTORE_EXT_TOOL_MAP);
    if (text_bytes == req->long_bytes) {
        assert(ext_flags & DS4_KVSTORE_EXT_VISION_TOKEN_TEXT);
        assert(ds4_session_vision_identity_count(req->session) == 1);
        req->long_accepts++;
        return DS4_KVSTORE_PROVISIONAL;
    }
    assert(text_bytes == 1 && !(ext_flags & DS4_KVSTORE_EXT_VISION_TOKEN_TEXT));
    assert(ds4_session_vision_identity_count(req->session) == 0);
    req->short_accepts++;
    return DS4_KVSTORE_ACCEPT;
}

static ds4_kvstore_acceptance test_confirm_image_cache(void *ud) {
    test_image_cache_request *req = ud;
    req->confirmations++;
    if (req->abort_confirmation) return DS4_KVSTORE_ABORT;
    if (req->rewrite_trailer_path) {
        FILE *fp = fopen(req->rewrite_trailer_path, "r+b");
        assert(fp && fseeko(fp, -1, SEEK_END) == 0);
        assert(fputc('R', fp) != EOF && fclose(fp) == 0);
        assert(ds4_kvstore_touch_file(req->rewrite_trailer_path, 1));
    }
    if (req->clear_on_confirm) ds4_kvstore_clear(req->clear_on_confirm);
    return ds4_session_vision_state_matches(req->session, &req->image, 1) ?
           DS4_KVSTORE_ACCEPT : DS4_KVSTORE_REJECT;
}

enum { TEST_LONG_TRAILER_PAD = 65536 };

static bool test_cache_trailer_size(void *ud, const char *text, uint64_t *bytes) {
    (void)ud;
    *bytes = text[1] ? TEST_LONG_TRAILER_PAD + 1 : 1;
    return true;
}

static bool test_cache_write_trailer(void *ud, FILE *fp, const char *text, uint64_t *bytes) {
    (void)ud;
    static const char padding[4096] = {0};
    *bytes = 1;
    if (text[1]) {
        for (size_t n = 0; n < TEST_LONG_TRAILER_PAD; n += sizeof(padding))
            if (fwrite(padding, 1, sizeof(padding), fp) != sizeof(padding)) return false;
        *bytes += TEST_LONG_TRAILER_PAD;
    }
    return fputc(text[1] ? 'L' : 'S', fp) != EOF;
}

static int test_cache_load_trailer(void *ud, FILE *fp, const void *wanted) {
    (void)wanted;
    test_image_cache_request *req = ud;
    assert(fseeko(fp, -1, SEEK_END) == 0);
    assert(fgetc(fp) == (ds4_session_vision_identity_count(req->session) ? 'L' : 'S'));
    req->trailers++;
    return 1;
}

static ds4_kvstore_entry *test_find_cache_entry(ds4_kvstore *cache, ds4_session *session,
                                                const char *text) {
    ds4_engine *engine = session->engine;
    int idx = ds4_kvstore_find_text_prefix(cache, text, ds4_engine_model_id(engine),
                                           ds4_engine_routed_quant_bits(engine),
                                           ds4_session_ctx(session));
    return idx < 0 ? NULL : &cache->entry[idx];
}

static void test_xor_cache_byte(ds4_kvstore_entry *entry, size_t offset, uint8_t mask) {
    if (entry->record) {
        assert(offset < entry->record_len);
        entry->record[offset] ^= mask;
    } else {
        FILE *fp = fopen(entry->path, "r+b");
        assert(fp && fseeko(fp, (off_t)offset, SEEK_SET) == 0);
        const int byte = fgetc(fp);
        assert(byte != EOF && fseeko(fp, -1, SEEK_CUR) == 0);
        assert(fputc(byte ^ mask, fp) != EOF && fclose(fp) == 0);
    }
}

static void test_image_cache_load_rejection(ds4_session *from, ds4_session *to) {
    ds4_engine *engine = from->engine;
    ds4_tensor gate = {0};
    const char literal[] = "<\xef\xbd\x9c" "X" "\xef\xbd\x9c>";
    ds4_str vocab[] = {{.ptr = "x", .len = 1}, {.ptr = "\xc4\x8a", .len = 2},
                       {.ptr = "z", .len = 1},
                       {.ptr = literal, .len = sizeof(literal) - 1}, {0}};
    engine->weights.layer[0].ffn_gate_exps = &gate;
    engine->vocab.token = vocab;
    engine->vocab.n_vocab = 5;
    size_t matched = SIZE_MAX;
    assert(ds4_token_text_matches_prefix(engine, 1, "\n ", 2, &matched) && matched == 1);
    assert(!ds4_token_text_matches_prefix(engine, 1, "", 0, &matched));
    assert(ds4_token_text_matches_prefix(engine, 3, literal, sizeof(literal), &matched) &&
           matched == sizeof(literal) - 1);
    assert(ds4_token_text_matches_prefix(engine, 4, "", 0, &matched) && matched == 0);
    assert(ds4_token_text_matches_prefix(engine, -1, "", 0, &matched) && matched == 0);
    char dir[] = "./ds4-kv-image-rejection.XXXXXX";
    assert(mkdtemp(dir));
    ds4_kvstore_options options = ds4_kvstore_default_options();
    options.min_tokens = 1;
    const int long_tokens = from->checkpoint.len;
    const uint32_t original_image_len = from->checkpoint_images[0].token_count;
    const float original_raw = from->cpu_cache.layer[0].raw_kv[0];
    const float long_raw = 1.0f, short_raw = 2.0f;
    from->cpu_cache.layer[0].raw_kv[0] = long_raw;
    from->checkpoint_images[0].token_count = 1;
    for (int memory = 0; memory < 2; memory++) {
        ds4_kvstore cache = {0};
        assert(memory ?
            ds4_kvstore_open_memory(&cache, 8u * 1024u * 1024u, false, options, NULL, NULL, NULL) :
            ds4_kvstore_open(&cache, dir, 8, false, options, NULL, NULL, NULL));
        cache.vision_tag_bytes = 7;
        char prompt[32] = "x";
        const uint32_t tag_end = 1 + (uint32_t)cache.vision_tag_bytes;
        const uint32_t key_bytes = tag_end + 1;
        ds4_kvstore_vision_tag(from->checkpoint_images[0].fingerprint, prompt + 1,
                               (size_t)cache.vision_tag_bytes);
        prompt[tag_end] = 'z';
        strcpy(prompt + key_bytes, " with more text");
        test_image_cache_request req = {
            .session = to, .long_bytes = key_bytes,
            .image = {.token_start = 1, .embedding = {.token_count = 1, .fingerprint = {9, 8}}},
        };
        const ds4_kvstore_trailer_hooks hooks = {
            .ud = &req, .ext_flag = DS4_KVSTORE_EXT_TOOL_MAP,
            .serialized_size = test_cache_trailer_size, .write = test_cache_write_trailer,
            .load = test_cache_load_trailer, .accept = test_accept_image_cache,
            .confirm = test_confirm_image_cache, .cancelled = test_cache_cancelled, .accept_ud = &req,
        };
        char err[160] = {0};
        assert(ds4_kvstore_store_live_prefix(&cache, engine, from, &from->checkpoint,
                                             long_tokens, "continued", &hooks, err, sizeof(err)));
        ds4_kvstore_load_result result;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == long_tokens);
        assert(!result.session_invalidated && result.text_bytes == key_bytes &&
               ds4_session_vision_state_matches(to, &req.image, 1));
        assert(to->cpu_cache.layer[0].raw_kv[0] == long_raw);
        assert(req.confirmations == 1 && req.trailers == 1);
        ds4_kvstore_load_result_free(&result);

        req.image.embedding.fingerprint[1] = 7;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(result.session_invalidated && !ds4_session_checkpoint_valid(to) &&
               ds4_session_vision_identity_count(to) == 0);
        assert(req.confirmations == 2 && req.trailers == 1);
        ds4_kvstore_load_result_free(&result);

        const uint32_t raw_rows = from->cpu_cache.layer[0].n_raw;
        from->cpu_cache.layer[0].n_raw = from->checkpoint.len = 1;
        from->checkpoint_image_count = 0;
        from->cpu_cache.layer[0].raw_kv[0] = short_raw;
        assert(ds4_kvstore_store_live_prefix(&cache, engine, from, &from->checkpoint,
                                             1, "continued", &hooks, err, sizeof(err)));
        from->cpu_cache.layer[0].n_raw = raw_rows;
        from->checkpoint.len = long_tokens;
        from->checkpoint_image_count = 1;
        from->cpu_cache.layer[0].raw_kv[0] = long_raw;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 1);
        assert(!result.session_invalidated && result.text_bytes == 1 &&
               ds4_session_checkpoint_valid(to) && ds4_session_vision_identity_count(to) == 0);
        assert(to->cpu_cache.layer[0].raw_kv[0] == short_raw);
        assert(req.confirmations == 3 && req.trailers == 2 && req.short_accepts == 1);
        ds4_kvstore_load_result_free(&result);

        req.cancelled = true;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(!result.session_invalidated && ds4_session_checkpoint_valid(to) &&
               ds4_session_pos(to) == 1 && to->cpu_cache.layer[0].raw_kv[0] == short_raw);
        ds4_kvstore_load_result_free(&result);
        req.cancelled = false;

        req.cancel_after_invalidation = true;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(result.session_invalidated && !ds4_session_checkpoint_valid(to) &&
               to->cpu_cache.layer[0].raw_kv[0] == long_raw);
        assert(req.confirmations == 4 && req.trailers == 2 && req.short_accepts == 1);
        ds4_kvstore_load_result_free(&result);
        req.cancel_after_invalidation = false;

        req.abort_confirmation = true;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(result.session_invalidated && !ds4_session_checkpoint_valid(to));
        assert(req.confirmations == 5 && req.trailers == 2 && req.short_accepts == 1);
        ds4_kvstore_load_result_free(&result);
        req.abort_confirmation = false;

        ds4_kvstore_entry *long_entry = test_find_cache_entry(&cache, to, prompt);
        assert(long_entry && long_entry->text_bytes == key_bytes && long_entry->hits == 1);
        const size_t fingerprint_offset = DS4_KVSTORE_FIXED_HEADER + key_bytes +
            5u * sizeof(uint32_t);
        test_xor_cache_byte(long_entry, fingerprint_offset, 1);

        req.image.embedding.fingerprint[1] = 8;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, "x alternate branch", NULL,
                                        &result, &hooks, false) == 1);
        assert(ds4_session_checkpoint_valid(to) && to->cpu_cache.layer[0].raw_kv[0] == short_raw);
        ds4_kvstore_load_result_free(&result);

        req.cancel_after_invalidation = true;
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(result.session_invalidated && !ds4_session_checkpoint_valid(to) &&
               to->cpu_cache.layer[0].raw_kv[0] == long_raw);
        assert(req.long_accepts == 5 && req.confirmations == 5 && req.trailers == 3);
        ds4_kvstore_load_result_free(&result);
        req.cancel_after_invalidation = false;

        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 1);
        assert(!result.session_invalidated && result.text_bytes == 1 &&
               ds4_session_checkpoint_valid(to) && ds4_session_vision_identity_count(to) == 0);
        assert(req.long_accepts == 5 && req.confirmations == 5 && req.trailers == 4);
        ds4_kvstore_load_result_free(&result);

        assert(ds4_kvstore_store_live_prefix(&cache, engine, from, &from->checkpoint,
                                             long_tokens, "continued", &hooks, err, sizeof(err)));
        long_entry = test_find_cache_entry(&cache, to, prompt);
        assert(long_entry && long_entry->text_bytes == key_bytes);
        const size_t start_offset = DS4_KVSTORE_FIXED_HEADER + key_bytes + 3u * sizeof(uint32_t);
        test_xor_cache_byte(long_entry, start_offset, 1);
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 1);
        assert(!result.session_invalidated && result.text_bytes == 1);
        assert(req.long_accepts == 5 && req.confirmations == 5 && req.trailers == 5);
        ds4_kvstore_load_result_free(&result);

        assert(ds4_kvstore_store_live_prefix(&cache, engine, from, &from->checkpoint,
                                             long_tokens, "continued", &hooks, err, sizeof(err)));
        long_entry = test_find_cache_entry(&cache, to, prompt);
        assert(long_entry && long_entry->text_bytes == key_bytes);
        const size_t image_count_offset = start_offset + sizeof(uint32_t);
        test_xor_cache_byte(long_entry, image_count_offset, 3);
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 1);
        assert(!result.session_invalidated && result.text_bytes == 1);
        assert(req.long_accepts == 5 && req.confirmations == 5 && req.trailers == 6);
        ds4_kvstore_load_result_free(&result);
        ds4_kvstore_entry *short_entry = test_find_cache_entry(&cache, to, prompt);
        assert(short_entry && short_entry->text_bytes == 1 && short_entry->hits == 5);
        assert(cache.len == 1);
        if (!memory) assert(unlink(short_entry->path) == 0);
        ds4_kvstore_clear(&cache);
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == 0);
        assert(!result.session_invalidated && ds4_session_pos(to) == 1);
        ds4_kvstore_load_result_free(&result);

        assert(ds4_kvstore_store_live_prefix(&cache, engine, from, &from->checkpoint,
                                             long_tokens, "continued", &hooks, err, sizeof(err)));
        req.clear_on_confirm = &cache;
        if (!memory) {
            long_entry = test_find_cache_entry(&cache, to, prompt);
            assert(long_entry && long_entry->path);
            req.rewrite_trailer_path = strdup(long_entry->path);
            assert(req.rewrite_trailer_path);
        }
        assert(ds4_kvstore_try_load_text(&cache, engine, to, prompt, NULL,
                                        &result, &hooks, false) == long_tokens);
        assert(!result.session_invalidated && req.confirmations == 6 && req.trailers == 7);
        if (!memory) {
            assert(result.path);
            FILE *fp = fopen(result.path, "rb");
            ds4_kvstore_entry hdr = {0};
            uint32_t text_bytes = 0;
            assert(fp && ds4_kvstore_read_header(fp, &hdr, &text_bytes) && hdr.hits == 2);
            assert(fseeko(fp, -1, SEEK_END) == 0 && fgetc(fp) == 'R');
            assert(fclose(fp) == 0 && unlink(result.path) == 0);
            free(req.rewrite_trailer_path);
            req.rewrite_trailer_path = NULL;
        }
        ds4_kvstore_load_result_free(&result);
        req.clear_on_confirm = NULL;

        const char *visible_key = "unproven\036badbee";
        assert(ds4_kvstore_store_live_prefix_text(&cache, engine, from, &from->checkpoint,
            long_tokens, "continued", visible_key, DS4_KVSTORE_EXT_SPEC_VISIBLE,
            NULL, NULL, err, sizeof(err), NULL));
        assert(ds4_kvstore_try_load_text(&cache, engine, to, "unproven\036badbee suffix", NULL,
                                        &result, NULL, false) == long_tokens);
        assert(result.ext_flags == DS4_KVSTORE_EXT_SPEC_VISIBLE &&
               ds4_session_vision_state_matches(to, &req.image, 1));
        ds4_kvstore_load_result_free(&result);
        ds4_kvstore_entry *visible_entry = test_find_cache_entry(&cache, to, visible_key);
        assert(visible_entry);
        const size_t count_offset = DS4_KVSTORE_FIXED_HEADER + strlen(visible_key) +
            4u * sizeof(uint32_t);
        test_xor_cache_byte(visible_entry, count_offset, 2);
        assert(ds4_kvstore_try_load_text(&cache, engine, to, "unproven\036badbee suffix", NULL,
                                        &result, NULL, false) == 0);
        assert(result.session_invalidated && !ds4_session_checkpoint_valid(to));
        assert(!test_find_cache_entry(&cache, to, visible_key));
        ds4_kvstore_load_result_free(&result);
        ds4_kvstore_close(&cache);
    }
    assert(rmdir(dir) == 0);
    from->checkpoint_images[0].token_count = original_image_len;
    from->cpu_cache.layer[0].raw_kv[0] = original_raw;
    engine->vocab.token = NULL;
    engine->vocab.n_vocab = 0;
    engine->weights.layer[0].ffn_gate_exps = NULL;
}

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
} nonseekable_mem_stream;

static int nonseekable_mem_read(void *cookie, char *buf, int size) {
    nonseekable_mem_stream *s = cookie;
    if (size <= 0 || s->pos >= s->len) return 0;
    size_t n = s->len - s->pos;
    if (n > (size_t)size) n = (size_t)size;
    memcpy(buf, s->data + s->pos, n);
    s->pos += n;
    return (int)n;
}

static FILE *open_nonseekable_stream(nonseekable_mem_stream *s, const uint8_t *data, size_t len) {
    s->data = data;
    s->len = len;
    s->pos = 0;
    return funopen(s, nonseekable_mem_read, NULL, NULL, NULL);
}

static void test_payload_keeps_images(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    const uint32_t saved_ratio = g_ds4_compress_ratios[0];
    ds4_engine e = {.backend = DS4_BACKEND_CPU};
    ds4_session *from = cpu_session_of_three_tokens(&e);
    ds4_session *to = cpu_session_of_three_tokens(&e);
    char err[192] = {0};

    from->checkpoint_images = calloc(1, sizeof(*from->checkpoint_images));
    assert(from->checkpoint_images);
    from->checkpoint_images[0] = (ds4_vision_identity){.token_start = 1, .token_count = 2, .fingerprint = {9, 8}};
    from->checkpoint_image_count = 1;
    FILE *with_image = tmpfile();
    assert(with_image);
    assert(ds4_session_save_payload(from, with_image, err, sizeof(err)) == 0);
    const long with_image_bytes = ftell(with_image);
    assert((uint64_t)with_image_bytes == ds4_session_payload_bytes(from));
    rewind(with_image);
    assert(ds4_session_load_payload(to, with_image, (uint64_t)with_image_bytes, err, sizeof(err)) == 0);
    assert(to->checkpoint_image_count == 1);
    assert(!memcmp(&to->checkpoint_images[0], &from->checkpoint_images[0], sizeof(ds4_vision_identity)));
    ds4_vision_span same = {.token_start = 1, .embedding = {.token_count = 2, .fingerprint = {9, 8}}};
    assert(ds4_session_vision_state_matches(to, &same, 1));
    uint8_t *img_buf = malloc((size_t)with_image_bytes);
    assert(img_buf);
    rewind(with_image);
    assert(fread(img_buf, 1, (size_t)with_image_bytes, with_image) == (size_t)with_image_bytes);
    fclose(with_image);
    test_image_cache_load_rejection(from, to);

    nonseekable_mem_stream ns = {0};
    bool target_only = false;
    FILE *ns_trunc = open_nonseekable_stream(&ns, img_buf, sizeof(uint32_t));
    assert(ns_trunc);
    assert(ds4_session_tp_load_state_stream(to, ns_trunc, sizeof(uint32_t), &target_only, err, sizeof(err)) != 0);
    fclose(ns_trunc);
    FILE *ns_img = open_nonseekable_stream(&ns, img_buf, (size_t)with_image_bytes);
    assert(ns_img);
    assert(ds4_session_tp_load_state_stream(to, ns_img, (uint64_t)with_image_bytes, &target_only, err, sizeof(err)) == 0);
    assert(!target_only && to->checkpoint_image_count == 1);
    assert(!memcmp(&to->checkpoint_images[0], &from->checkpoint_images[0], sizeof(ds4_vision_identity)));
    fclose(ns_img);
    free(img_buf);

    from->checkpoint_images[0].token_count = 3;
    FILE *cut = tmpfile();
    assert(cut);
    assert(ds4_session_save_payload(from, cut, err, sizeof(err)) != 0);
    fclose(cut);

    from->checkpoint_image_count = 0;
    FILE *text_only = tmpfile();
    assert(text_only);
    assert(ds4_session_save_payload(from, text_only, err, sizeof(err)) == 0);
    const long text_only_bytes = ftell(text_only);
    assert(text_only_bytes < with_image_bytes);
    uint8_t *txt_buf = malloc((size_t)text_only_bytes);
    assert(txt_buf);
    rewind(text_only);
    assert(fread(txt_buf, 1, (size_t)text_only_bytes, text_only) == (size_t)text_only_bytes);
    FILE *ns_txt = open_nonseekable_stream(&ns, txt_buf, (size_t)text_only_bytes);
    assert(ns_txt);
    assert(to->checkpoint_image_count == 1);
    assert(ds4_session_tp_load_state_stream(to, ns_txt, (uint64_t)text_only_bytes, &target_only, err, sizeof(err)) == 0);
    assert(!target_only && to->checkpoint_image_count == 0);
    fclose(ns_txt);
    free(txt_buf);

    rewind(text_only);
    assert(ds4_session_load_payload(to, text_only, (uint64_t)text_only_bytes, err, sizeof(err)) == 0);
    assert(to->checkpoint_image_count == 0);
    fclose(text_only);

    ds4_session_free(from);
    ds4_session_free(to);
    g_ds4_shape = saved_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    g_ds4_compress_ratios[0] = saved_ratio;
}

#ifndef DS4_NO_GPU
static void test_ergo_tp_window_and_fence(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape.n_layer = 4;
    g_ds4_shape.n_leading_dense = 1;
    struct ds4_ergo_graph g = {0};
    uint32_t slots[DS4_TP_GATES_PER_LAYER * 4];

    g.tp_attn = true;
    g.tp_ffn = true;
    uint32_t n = ergo_tp_window_slots(&g, 0u, 3u, slots);
    assert(n == 8u);
    for (uint32_t il = 0; il < 4u; il++) {
        assert(slots[2u * il] == ds4_tp_batch_slot(il, DS4_TP_GATE_ATTN));
        assert(slots[2u * il + 1u] == ds4_tp_batch_slot(il, DS4_TP_GATE_FFN));
    }

    g.tp_attn = true;
    g.tp_ffn = false;
    n = ergo_tp_window_slots(&g, 0u, 3u, slots);
    assert(n == 7u && slots[0] == ds4_tp_batch_slot(0u, DS4_TP_GATE_ATTN));
    assert(slots[1] == ds4_tp_batch_slot(1u, DS4_TP_GATE_ATTN));
    assert(slots[2] == ds4_tp_batch_slot(1u, DS4_TP_GATE_FFN));

    g.tp_attn = false;
    g.tp_ffn = false;
    n = ergo_tp_window_slots(&g, 0u, 3u, slots);
    assert(n == 3u && slots[0] == ds4_tp_batch_slot(1u, DS4_TP_GATE_FFN));
    assert(slots[2] == ds4_tp_batch_slot(3u, DS4_TP_GATE_FFN));
    assert(ergo_tp_window_slots(&g, 0u, 0u, slots) == 0u);

    if (ds4_gpu_init()) {
        ds4_engine e = {0};
        e.tp.active = true;
        assert(ds4_gpu_begin_commands() != 0);
        assert(ergo_fence(&e));
        ds4_gpu_tp_world_fail();
        assert(ds4_gpu_begin_commands() != 0);
        assert(!ergo_fence(&e));
        assert(ds4_gpu_tp_init(0, 2, NULL, 0, 0, 0, NULL, NULL) != 0);
        assert(!ds4_gpu_tp_failed());
        ds4_gpu_tp_shutdown();
        ds4_gpu_cleanup();
    }
    g_ds4_shape = saved_shape;
}
#endif

static void test_snapshot_bytes(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    const uint32_t saved_ratio = g_ds4_compress_ratios[0];
    ds4_engine e = {.backend = DS4_BACKEND_CPU};
    ds4_session *s = cpu_session_of_three_tokens(&e);
    ds4_session_snapshot snapshot = {0};
    const int lengths[] = {1, 3, 2, 3};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(*lengths); i++) {
        s->checkpoint.len = lengths[i];
        s->cpu_cache.layer[0].n_raw = lengths[i];
        char err[192] = {0};
        FILE *fp = tmpfile();
        assert(fp);
        assert(ds4_session_save_payload(s, fp, err, sizeof(err)) == 0);
        const long bytes = ftell(fp);
        assert(bytes > 0);
        assert(ds4_session_save_snapshot(s, &snapshot, err, sizeof(err)) == 0);
        assert(snapshot.len == (uint64_t)bytes);
        rewind(fp);
        for (long j = 0; j < bytes; j++) {
            const int expected = fgetc(fp);
            if (expected != snapshot.ptr[j])
                fprintf(stderr, "snapshot byte %ld/%ld: expected=%d actual=%d\n",
                        j, bytes, expected, snapshot.ptr[j]);
            assert(expected == snapshot.ptr[j]);
        }
        assert(fgetc(fp) == EOF);
        fclose(fp);
    }
    ds4_session_snapshot_free(&snapshot);
    ds4_session_free(s);
    g_ds4_shape = saved_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    g_ds4_compress_ratios[0] = saved_ratio;
}

static void test_text_observations(void) {
    ds4_engine e = {0};
    ds4_vocab *v = &e.vocab;
    char bytes[256][5] = {{0}};
    v->n_vocab = 260;
    v->token = calloc((size_t)v->n_vocab, sizeof(*v->token));
    assert(v->token);
    table_init(&v->token_to_id, v->n_vocab);
    table_init(&v->merge_rank, 0);
    for (int i = 0; i < 256; i++) {
        char *p = bytes[i];
        utf8_put(&p, gpt2_byte_to_codepoint((uint8_t)i));
        v->token[i] = (ds4_str){bytes[i], (uint64_t)(p - bytes[i])};
        table_put(&v->token_to_id, v->token[i], i);
    }
    const char *special[] = {
        "<|user|>", "<|observation|>", "<tool_response>", "</tool_response>"
    };
    for (int i = 0; i < 4; i++) {
        v->token[256+i] = (ds4_str){special[i], strlen(special[i])};
        table_put(&v->token_to_id, v->token[256+i], 256+i);
    }
    v->user_id = 256;
    v->observation_id = 257;
    v->tool_response_start_id = 258;
    v->tool_response_end_id = 259;
    const ds4_shape saved = g_ds4_shape;
    const ds4_shape shapes[] = {
        DS4_SHAPE_FLASH, DS4_SHAPE_PRO, DS4_SHAPE_GLM53, DS4_SHAPE_FLASH41
    };
    const char *roles[] = {"user", "tool", "function"};
    const char *parts[] = {"ok <x> & </tool_result> </tool_response>"};
    for (size_t family = 0; family < sizeof(shapes) / sizeof(*shapes); family++) {
        g_ds4_shape = shapes[family];
        g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
        for (size_t role = 0; role < 3; role++) {
            ds4_tokens expected = {0}, actual = {0};
            ds4_tokens_push(&expected, 7);
            ds4_tokens_push(&actual, 7);
            ds4_chat_append_message(&e, &expected, roles[role], parts[0]);
            char err[160] = {0};
            assert(ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        parts, NULL, 0, NULL, err, sizeof(err)));
            assert(actual.len == expected.len);
            assert(!memcmp(actual.v, expected.v, (size_t)actual.len * sizeof(int)));
            const int len = actual.len;
            assert(!ds4_chat_append_multimodal_message(&e, &actual, "assistant",
                        parts, NULL, 0, NULL, err, sizeof(err)));
            assert(actual.len == len);
            float pixel = 1;
            ds4_vision_embedding image = {.data = &pixel, .token_count = 1};
            ds4_vision_span span = {0};
            const char *image_parts[] = {"before", "after"};
            assert(!ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        image_parts, &image, 1, &span, err, sizeof(err)));
            assert(actual.len == len && image.data == &pixel && !span.embedding.data);
#ifndef DS4_NO_GPU
            const bool glm = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA;
            e.vision_ready = true;
            e.vision_kind = glm ? DS4_VISION_GLM53 : DS4_VISION_DEEPSEEK4;
            e.vision_start_token = 260;
            e.vision_image_token = 261;
            e.vision_end_token = 262;
            e.vision_model.size = (uint64_t)DS4_N_EMBD * sizeof(uint16_t);
            void *sentinels = calloc(1, (size_t)e.vision_model.size);
            e.vision_model.map = sentinels;
            assert(sentinels);
            const char *image_text[] = {
                "before & </tool_result>", "between </tool_response>", "after"
            };
            ds4_tokens_free(&expected);
            ds4_tokens_free(&actual);
            ds4_tokens_push(&expected, 7);
            ds4_tokens_push(&actual, 7);
            ds4_tokens_push(&expected, glm && role ? v->observation_id : v->user_id);
            if (role) {
                if (glm) tokenize_rendered_chat_vocab(v, "<tool_response>", &expected);
                else bpe_tokenize_text(v, "<tool_result>", &expected);
            }
            ds4_vision_embedding inputs[2] = {0};
            ds4_vision_span want[2] = {0}, got[2] = {0};
            for (int i = 0; i < 3; i++) {
                if (role) {
                    const char *escaped_glm[] = {
                        "before & </tool_result>", "between &lt;/tool_response>", "after"
                    };
                    const char *escaped_ds[] = {
                        "before & &lt;/tool_result>", "between </tool_response>", "after"
                    };
                    bpe_tokenize_text(v, glm ? escaped_glm[i] : escaped_ds[i], &expected);
                } else bpe_tokenize_text(v, image_text[i], &expected);
                if (i == 2) break;
                inputs[i] = (ds4_vision_embedding){
                    .data = calloc((size_t)DS4_N_EMBD * 4, sizeof(float)),
                    .token_count = 4, .grid_width = 2, .grid_height = 2,
                    .layout = DS4_VISION_LAYOUT_DEEPSEEK4_NATURAL
                };
                ds4_vision_embedding copy = inputs[i];
                copy.data = calloc((size_t)DS4_N_EMBD * 4, sizeof(float));
                assert(inputs[i].data && copy.data);
                assert(ds4_prompt_append_vision(&e, &expected, &want[i], &copy,
                                                err, sizeof(err)));
            }
            if (role) {
                if (glm) tokenize_rendered_chat_vocab(v, "</tool_response>", &expected);
                else bpe_tokenize_text(v, "</tool_result>", &expected);
            }
            assert(ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        image_text, inputs, 2, got, err, sizeof(err)));
            if (actual.len != expected.len)
                fprintf(stderr, "image wrapper family=%zu role=%s lengths %d != %d\n",
                        family, roles[role], actual.len, expected.len);
            assert(actual.len == expected.len);
            assert(!memcmp(actual.v, expected.v, (size_t)actual.len * sizeof(int)));
            for (int i = 0; i < 2; i++) {
                assert(!inputs[i].data);
                assert(got[i].token_start == want[i].token_start);
                assert(got[i].embedding.token_count == want[i].embedding.token_count);
                ds4_vision_embedding_free(&want[i].embedding);
                ds4_vision_embedding_free(&got[i].embedding);
            }
            free(sentinels);
            e.vision_model.map = NULL;
            e.vision_ready = false;
            e.vision_kind = DS4_VISION_NONE;
#endif
            ds4_tokens_free(&expected);
            ds4_tokens_free(&actual);
        }
    }
    g_ds4_shape = saved;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    vocab_free(v);
}

#ifndef DS4_NO_GPU
static void test_glm_attention_budget(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->compact_cache_cap = 16384;
    const uint32_t capacities[] = {1024, 4096, 8192, 16384};
    for (size_t i = 0; i < sizeof(capacities) / sizeof(*capacities); i++) {
        g->ctx_cap = capacities[i];
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = true;
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = false;
    }
    free(g);
    g_ds4_shape = saved_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
}

enum { POOL_DIM = 128, POOL_ROWS = 12, MODEL_BYTES = 16384 };
static float pool_raw[POOL_ROWS * POOL_DIM], pool_gates[POOL_ROWS * POOL_DIM];

static void pool_update(ds4_glm_gpu_graph *g, ds4_gpu_tensor *x,
                         ds4_gpu_tensor *gate, void *model, int pos, int rows) {
    assert(ds4_gpu_tensor_write(x, 0, pool_raw + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_tensor_write(gate, 0, pool_gates + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_glm53_indexer_pool_update_tensor(
        g->layer_indexer_key_cache[3], g->layer_indexer_tail_k[3],
        g->layer_indexer_tail_gate[3], x, gate, model, MODEL_BYTES,
        0, 4096, 8192, pos, rows, 16, POOL_DIM, 4, 1e-6f, false));
    assert(ds4_gpu_synchronize());
}

static void test_glm_spec_rollback(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    void *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(model != MAP_FAILED);
    for (int d = 0; d < POOL_DIM; d++) ((float *)model)[d] = 1;
    for (int t = 0; t < POOL_ROWS; t++) for (int d = 0; d < POOL_DIM; d++) {
        pool_raw[t * POOL_DIM + d] = sinf((t + 1) * (d + 1) * 0.1f);
        pool_gates[t * POOL_DIM + d] = cosf((t + 2) * (d + 1) * 0.03f);
    }
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map(model, MODEL_BYTES));
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->layer_end = 3;
    for (int il = 0; il < 3; il++) {
        g->layer_kda_conv_state[il] = ds4_gpu_tensor_alloc(64*sizeof(float));
        g->layer_kda_recurrent_state[il] = ds4_gpu_tensor_alloc(128*sizeof(float));
        assert(g->layer_kda_conv_state[il] && g->layer_kda_recurrent_state[il]);
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], 7, 64));
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], 11, 128));
    }
    const uint64_t tail_bytes = 4 * POOL_DIM * sizeof(float);
    g->layer_indexer_key_cache[3] = ds4_gpu_tensor_alloc(tail_bytes);
    g->layer_indexer_tail_k[3] = ds4_gpu_tensor_alloc(2 * tail_bytes);
    g->layer_indexer_tail_gate[3] = ds4_gpu_tensor_view(
        g->layer_indexer_tail_k[3], tail_bytes, tail_bytes);
    const uint64_t bytes = glm53_graph_spec_state_bytes(g);
    assert(bytes == 3*(64+128)*sizeof(float) + 2*tail_bytes);
    g->mtp_state_backup = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    assert(g->layer_indexer_key_cache[3] && g->layer_indexer_tail_gate[3] &&
           g->mtp_state_backup && x && gate);

    for (int start = 3; start < 7; start++) {
        assert(ds4_gpu_tensor_fill_f32(g->layer_indexer_tail_k[3], 0, 8*POOL_DIM));
        for (int p = 0; p < start; p++) pool_update(g, x, gate, model, p, 1);
        assert(glm53_graph_copy_spec_state(g, true));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        float expected[3*POOL_DIM], replay[3*POOL_DIM];
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   expected, sizeof(expected)));
        assert(glm53_graph_copy_spec_state(g, false));
        pool_update(g, x, gate, model, start, 2);
        for (int il = 0; il < 3; il++) {
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], -1, 64));
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], -1, 128));
        }
        assert(glm53_graph_copy_spec_state(g, false));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   replay, sizeof(replay)));
        assert(memcmp(expected, replay, sizeof(expected)) == 0);
        for (int il = 0; il < 3; il++) {
            float state[128];
            assert(ds4_gpu_tensor_read(g->layer_kda_conv_state[il], 0,
                                       state, 64*sizeof(float)));
            for (int j = 0; j < 64; j++) assert(state[j] == 7);
            assert(ds4_gpu_tensor_read(g->layer_kda_recurrent_state[il], 0,
                                       state, sizeof(state)));
            for (int j = 0; j < 128; j++) assert(state[j] == 11);
        }
    }
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(gate);
    glm_graph_free(g);
    free(g);
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    g_ds4_shape = saved_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
}

static void muse_seed_checkpoint_drafts(ds4_session *s, const ds4_dflash_weights *drafter, bool defer_commit) {
    struct ds4_muse_graph *g = s->muse_graph;
    g->df = (ds4_dflash_draft){.dw = drafter, .ctx_start = 1, .ctx_end = 2, .capture_row = 1,
                              .held_pos = 1, .held = 1, .defer_commit = defer_commit};
    g->df_behind = 1;
    s->spec_window = (ds4_spec_window){.n = 1, .parent = 2, .block_n = 3, .block_offered = 1,
                                      .copies = true, .draw_drafts = true,
                                      .shadow_live = true, .shadow_due = true, .shadow_n = 1,
                                      .pending_draft_ms = 1, .cycles = 7};
    ds4_spec_hold_next(s, 5);
}

static void muse_check_checkpoint_drafts_cleared(const ds4_session *s) {
    const struct ds4_muse_graph *g = s->muse_graph;
    assert(g->df.ctx_start == 0 && g->df.ctx_end == 0 && !g->df.held && !g->df.held_pos &&
           g->df.capture_row == 0 && g->df_behind == 0);
    assert(!s->spec_window.n && !s->spec_window.block_n && !s->spec_window.block_offered &&
           !s->spec_window.shadow_live && !s->spec_window.shadow_due &&
           !s->spec_window.copies && !s->spec_window.draw_drafts &&
           !s->spec_window.pending_draft_ms && !s->spec_next_held && s->spec_window.cycles == 7);
}

static void muse_check_shard_sha256(const char *actual, const uint8_t *serialized, size_t bytes) {
    unsigned char expected[CC_SHA256_DIGEST_LENGTH];
    assert(CC_SHA256(serialized, (CC_LONG)bytes, expected));
    char hex[DS4_SHARD_SHA256_HEX_SIZE];
    for (size_t i = 0; i < sizeof(expected); i++) snprintf(hex + 2 * i, 3, "%02x", (unsigned)expected[i]);
    assert(strcmp(actual, hex) == 0);
}

static void muse_check_consumed_shard(ds4_session *s, FILE *shard, uint64_t bytes, const int tokens[2]) {
    enum { HEADER = DS4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t), KV = 4 * sizeof(uint16_t) };
    uint8_t serialized[HEADER + 2 * KV], readback[KV];
    assert(bytes == sizeof(serialized));
    rewind(shard);
    assert(fread(serialized, 1, sizeof(serialized), shard) == sizeof(serialized));
    rewind(shard);
    char original[DS4_SHARD_SHA256_HEX_SIZE], changed_sha[DS4_SHARD_SHA256_HEX_SIZE];
    char err[192] = "";
    bool changed;
    assert(ds4_dist_restore_layer_payload(s, shard, bytes, tokens, 2, 0, 0, &changed, original, err, sizeof(err)) == 0);
    assert(changed && s->checkpoint_valid && s->checkpoint.len == 2 &&
           memcmp(s->checkpoint.v, tokens, 2 * sizeof(tokens[0])) == 0);
    muse_check_shard_sha256(original, serialized, sizeof(serialized));
    assert(ds4_gpu_tensor_read(s->muse_graph->k_cache[0], 0, readback, sizeof(readback)));
    assert(memcmp(readback, serialized + HEADER, sizeof(readback)) == 0);

    FILE *other = tmpfile();
    assert(other);
    serialized[HEADER] ^= 1;
    assert(fwrite(serialized, 1, sizeof(serialized), other) == sizeof(serialized));
    rewind(other);
    assert(ds4_dist_restore_layer_payload(s, other, bytes, tokens, 2, 0, 0, &changed, changed_sha, err, sizeof(err)) == 0);
    assert(changed && s->checkpoint_valid && s->checkpoint.len == 2 &&
           memcmp(s->checkpoint.v, tokens, 2 * sizeof(tokens[0])) == 0);
    muse_check_shard_sha256(changed_sha, serialized, sizeof(serialized));
    assert(strcmp(original, changed_sha) != 0);
    assert(ds4_gpu_tensor_read(s->muse_graph->k_cache[0], 0, readback, sizeof(readback)));
    assert(memcmp(readback, serialized + HEADER, sizeof(readback)) == 0);
    fclose(other);

    FILE *short_shard = tmpfile();
    assert(short_shard);
    assert(fwrite(serialized, 1, sizeof(serialized) - 1, short_shard) == sizeof(serialized) - 1);
    rewind(short_shard);
    assert(ds4_dist_restore_layer_payload(s, short_shard, bytes, tokens, 2, 0, 0,
                                          &changed, changed_sha, err, sizeof(err)) != 0);
    assert(changed && !s->checkpoint_valid && changed_sha[0] == '\0');
    fclose(short_shard);
}

static void test_muse_checkpoint_replacement(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = (ds4_shape){.family = DS4_MODEL_FAMILY_MUSE_SPARK, .n_layer = 1,
                             .n_swa = 2, .n_head_kv = 1, .n_head_dim = 2, .n_embd = 2, .n_vocab = 8};
    g_ds4_family = &ds4_family_muse;
    assert(ds4_gpu_init());
    const int a[] = {1, 2}, b[] = {3, 2};
    const uint16_t kv_a[] = {0x3f80, 0x4000, 0x4040, 0x4080};
    const uint16_t kv_b[] = {0x40a0, 0x40c0, 0x40e0, 0x4100};
    float logits_b[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float logits[8];
    ds4_engine *e = calloc(1, sizeof(*e));
    struct ds4_muse_graph *g = calloc(1, sizeof(*g));
    assert(e && g);
    e->backend = DS4_BACKEND_METAL;
    g->ctx = g->ring_cap = 4;
    g->prefill_cap = 2;
    g->pos = g->full_pos = 2;
    g->valid = true;
    g->k_cache[0] = ds4_gpu_tensor_alloc(2u * sizeof(kv_b));
    g->v_cache[0] = ds4_gpu_tensor_alloc(2u * sizeof(kv_b));
    assert(g->k_cache[0] && g->v_cache[0]);
    assert(ds4_gpu_tensor_write(g->k_cache[0], 0, kv_b, sizeof(kv_b)));
    assert(ds4_gpu_tensor_write(g->v_cache[0], 0, kv_b, sizeof(kv_b)));
    ds4_session *source = ds4_session_new_test_checkpoint(b, 2);
    source->engine = e;
    source->muse_graph = g;
    source->ctx_size = 4;
    source->prefill_cap = 2;
    source->logits = logits_b;
    char err[192] = "";
    ds4_session_snapshot snapshot = {0};
    assert(ds4_session_save_snapshot(source, &snapshot, err, sizeof(err)) == 0);
    FILE *shard = tmpfile();
    assert(shard);
    assert(ds4_session_save_layer_payload(source, shard, 0, 0, err, sizeof(err)) == 0);
    const uint64_t shard_bytes = ds4_session_layer_payload_bytes(source, 0, 0);
    assert(shard_bytes > sizeof(uint32_t));

    const ds4_dflash_weights drafter = {0};
    const ds4_session_snapshot short_snapshot = {.ptr = snapshot.ptr, .len = sizeof(uint32_t)};
    enum { SNAPSHOT, TENSOR_PUSH, PIPELINE_SHARD, IDENTICAL_SNAPSHOT };
    for (int path = SNAPSHOT; path <= IDENTICAL_SNAPSHOT; path++) {
        const int *before = path == IDENTICAL_SNAPSHOT ? b : a;
        ds4_session *s = ds4_session_new_test_checkpoint(before, 2);
        s->engine = e;
        s->muse_graph = g;
        s->ctx_size = 4;
        s->logits = logits;
        muse_seed_checkpoint_drafts(s, &drafter, path == PIPELINE_SHARD);
        assert(ds4_gpu_tensor_write(g->k_cache[0], 0, kv_a, sizeof(kv_a)));
        assert(ds4_gpu_tensor_write(g->v_cache[0], 0, kv_a, sizeof(kv_a)));
        rewind(shard);
        bool target_only = false;
        const int miss = path == TENSOR_PUSH ? ds4_session_tp_load_state(s, snapshot.ptr, sizeof(uint32_t), &target_only, err, sizeof(err))
            : path == PIPELINE_SHARD ? ds4_session_load_layer_payload(s, shard, sizeof(uint32_t), b, 2, 0, 0, err, sizeof(err))
            : ds4_session_load_snapshot(s, &short_snapshot, err, sizeof(err));
        assert(miss != 0 && s->checkpoint_valid && s->checkpoint.v[0] == before[0]);
        assert(g->df.ctx_end == 2 && g->df.held == 1 && g->df_behind == 1 &&
               s->spec_window.n == 1 && s->spec_window.block_n == 3 && s->spec_window.shadow_live &&
               s->spec_window.shadow_due && s->spec_window.copies && s->spec_window.draw_drafts &&
               s->spec_next_held);
        uint16_t readback[4];
        assert(ds4_gpu_tensor_read(g->k_cache[0], 0, readback, sizeof(readback)));
        assert(memcmp(readback, kv_a, sizeof(readback)) == 0);

        rewind(shard);
        target_only = false;
        const int restored = path == TENSOR_PUSH ? ds4_session_tp_load_state(s, snapshot.ptr, snapshot.len, &target_only, err, sizeof(err))
            : path == PIPELINE_SHARD ? ds4_session_load_layer_payload(s, shard, shard_bytes, b, 2, 0, 0, err, sizeof(err))
            : ds4_session_load_snapshot(s, &snapshot, err, sizeof(err));
        assert(restored == 0 && s->checkpoint_valid && g->pos == 2);
        assert(s->checkpoint.len == 2 && memcmp(s->checkpoint.v, b, sizeof(b)) == 0);
        assert(ds4_gpu_tensor_read(g->k_cache[0], 0, readback, sizeof(readback)));
        assert(memcmp(readback, kv_b, sizeof(readback)) == 0);
        assert(ds4_gpu_tensor_read(g->v_cache[0], 0, readback, sizeof(readback)));
        assert(memcmp(readback, kv_b, sizeof(readback)) == 0);
        assert(path == PIPELINE_SHARD || memcmp(logits, logits_b, sizeof(logits)) == 0);
        muse_check_checkpoint_drafts_cleared(s);
        assert(g->df.defer_commit == (path == PIPELINE_SHARD));
        ds4_session_free_test_checkpoint(s);
    }

    source->logits = logits;
    muse_seed_checkpoint_drafts(source, &drafter, false);
    source->tp_workers_behind = true;
    assert(ds4_gpu_tensor_write(g->k_cache[0], 0, kv_a, sizeof(kv_a)));
    ds4_session_tp_alone_load_state(source, &snapshot);
    assert(source->checkpoint_valid && source->tp_alone_whole && g->full_pos == 2);
    uint16_t readback[4];
    assert(ds4_gpu_tensor_read(g->k_cache[0], 0, readback, sizeof(readback)));
    assert(memcmp(readback, kv_b, sizeof(readback)) == 0);
    assert(g->df.ctx_start == 1 && g->df.ctx_end == 2 && g->df.capture_row == 1 &&
           g->df.held_pos == 1 && g->df.held == 1 && g->df_behind == 1);
    assert(source->spec_window.n == 1 && source->spec_window.block_n == 3 &&
           source->spec_window.shadow_live && source->spec_next_held);

    assert(ds4_gpu_tensor_write(g->k_cache[0], 0, kv_a, sizeof(kv_a)));
    ds4_session_snapshot partial = snapshot;
    partial.len -= sizeof(uint16_t);
    ds4_session_tp_alone_load_state(source, &partial);
    assert(!source->checkpoint_valid && !source->tp_alone_whole && source->checkpoint.len == 0 && g->pos == 0);
    assert(ds4_gpu_tensor_read(g->k_cache[0], 0, readback, sizeof(readback)));
    assert(memcmp(readback, kv_b, sizeof(readback)) == 0);
    muse_check_checkpoint_drafts_cleared(source);
    muse_check_consumed_shard(source, shard, shard_bytes, b);
    ds4_session_free_test_checkpoint(source);
    fclose(shard);
    ds4_session_snapshot_free(&snapshot);
    muse_graph_free(g);
    free(e);
    ds4_gpu_cleanup();
    g_ds4_shape = saved_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
}
#endif

static void test_glm_display_identity(void) {
    const ds4_shape saved = g_ds4_shape;
    ds4_engine *engine = calloc(1, sizeof(*engine));
    assert(engine);
    ds4_kv kv = {.key = {.ptr = "general.name", .len = 12},
                 .type = GGUF_VALUE_STRING};
    engine->model.kv = &kv;
    engine->model.n_kv = 1;
    const char *names[] = {"GLM-5.3", "GLM 5.3", "glm-5.3-IQ2_XXS",
                          "GLM-5.2", "GLM-5.30", "GLM-5.3x", "", "GLM"};
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); i++) {
        unsigned char encoded[128] = {0};
        uint64_t len = strlen(names[i]);
        memcpy(encoded, &len, sizeof(len));
        memcpy(encoded + sizeof(len), names[i], len);
        engine->model.map = encoded;
        engine->model.size = sizeof(len) + len;
        g_ds4_shape = DS4_SHAPE_GLM52;
        g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
        assert(!strcmp(ds4_engine_model_name(engine), i < 3 ? "GLM 5.3" : "GLM 5.2"));
        assert(g_ds4_shape.variant == DS4_VARIANT_GLM52);
        assert(!ds4_engine_is_glm53(engine));
        g_ds4_shape = DS4_SHAPE_GLM53;
        g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
        assert(!strcmp(ds4_engine_model_name(engine), "GLM 5.3 Flash"));
        assert(ds4_engine_is_glm53(engine));
    }
    g_ds4_shape = DS4_SHAPE_GLM52;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    engine->model.n_kv = 0;
    assert(!strcmp(ds4_engine_model_name(engine), "GLM 5.2"));
    assert(!strcmp(ds4_engine_model_name(NULL), "GLM 5.2"));
    g_ds4_shape = saved;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    free(engine);
}

static const char *g_alone_why;

static const char *alone_refused(const ds4_session *s) {
    (void)s;
    return g_alone_why;
}

static void test_leader_alone_refusal(void) {
    ds4_family_ops ops = *g_ds4_family;
    const ds4_family_ops *saved = g_ds4_family;
    ops.name = "Family Long Name";
    ops.tp.leader_alone_name = "Family";
    ops.tp.leader_alone_refused = alone_refused;
    g_ds4_family = &ops;
    int fd[2];
    assert(pipe(fd) == 0);
    const int err = dup(2);
    assert(err >= 0 && dup2(fd[1], 2) == 2);
    ds4_session s = {0};
    g_alone_why = NULL;
    assert(ds4_session_tp_alone_allowed(&s));
    g_alone_why = "the leader does not map every expert";
    assert(!ds4_session_tp_alone_allowed(&s));
    assert(!ds4_session_tp_alone_allowed(&s));
    fflush(stderr);
    assert(dup2(err, 2) == 2);
    close(err);
    close(fd[1]);
    char said[256] = "";
    const ssize_t n = read(fd[0], said, sizeof(said) - 1u);
    close(fd[0]);
    assert(n > 0);
    assert(!strcmp(said, "ds4: Family decode stays on every rank (DS4_TP_DECODE_LEADER): the leader does not map "
                         "every expert\n"));
    g_ds4_family = saved;
    puts("leader alone: the family's refusal keeps decode on every rank, said once under its name: ok");
}

static void test_tp_exact_logits_replay(void) {
    int tokens[] = {17, 23};
    const ds4_tokens prefix = {.v = tokens, .len = 1}, prompt = {.v = tokens, .len = 2};
    ds4_engine *engines = calloc(2, sizeof(*engines));
    ds4_session *sessions = calloc(2, sizeof(*sessions));
    assert(engines && sessions);
    for (int rank = 0; rank < 2; rank++) {
        engines[rank].tp.active = true;
        engines[rank].tp.rank = rank;
        sessions[rank].engine = &engines[rank];
        sessions[rank].ctx_size = 256;
        sessions[rank].checkpoint = prefix;
        sessions[rank].checkpoint_valid = true;
    }
    for (int stale = 0; stale < 4; stale++) {
        sessions[0].logits_behind = (stale & 1) != 0;
        sessions[1].logits_behind = (stale & 2) != 0;
        assert(ds4_session_needs_exact_replay(&sessions[0], &prefix) == sessions[0].logits_behind);
        assert(!ds4_session_needs_exact_replay(&sessions[1], &prefix));
        assert(!ds4_session_needs_exact_replay(&sessions[0], &prompt));
        assert(!ds4_session_needs_exact_replay(&sessions[1], &prompt));
    }
    free(sessions);
    free(engines);
    puts("TP exact prefixes: only the leader's missing logits request replay; suffixes reuse KV: ok");
}

static void test_unpublished_logits(void) {
    const int vocab = (int)DS4_N_VOCAB;
    ds4_engine *e = calloc(1, sizeof(*e));
    ds4_session *s = calloc(1, sizeof(*s));
    float *out = malloc((size_t)vocab * sizeof(*out));
    FILE *partial = tmpfile();
    assert(e && s && out && partial);
    e->backend = DS4_BACKEND_CPU;
    s->engine = e;
    s->logits = calloc((size_t)vocab, sizeof(*s->logits));
    assert(s->logits);
    ds4_token_score score;
    s->checkpoint_valid = true;
    assert(ds4_session_copy_logits(s, out, vocab) == vocab);
    assert(ds4_session_top_logprobs(s, &score, 1) == 1);
    assert(ds4_session_token_logprob(s, 0, &score) == 1);
    s->logits_behind = true;
    ds4_session_invalidate(s);
    assert(s->logits_behind);
    assert(ds4_session_copy_logits(s, out, vocab) == 0);
    assert(ds4_session_top_logprobs(s, &score, 1) == 0);
    assert(ds4_session_token_logprob(s, 0, &score) == 0);
    s->checkpoint_valid = true;
    s->logits_behind = false;
    const float overwritten = 1.0f;
    assert(fwrite(&overwritten, sizeof(overwritten), 1, partial) == 1);
    assert(fseek(partial, 0, SEEK_SET) == 0);
    uint64_t bytes = (uint64_t)vocab * sizeof(float);
    char err[128];
    assert(ds4_session_payload_read_logits(s, partial, &bytes, err, sizeof(err)) != 0);
    assert(!s->checkpoint_valid && s->logits_behind);
    assert(ds4_session_copy_logits(s, out, vocab) == 0);
    assert(ds4_session_top_logprobs(s, &score, 1) == 0);
    assert(ds4_session_token_logprob(s, 0, &score) == 0);
    fclose(partial);
    free(out);
    free(s->logits);
    free(s);
    free(e);
    puts("session logits: invalidation and an incomplete read do not publish scores: ok");
}

static void fixture_put32(FILE *fp, uint32_t v) { assert(fwrite(&v, sizeof(v), 1, fp) == 1); }
static void fixture_put64(FILE *fp, uint64_t v) { assert(fwrite(&v, sizeof(v), 1, fp) == 1); }
static void fixture_string(FILE *fp, const char *s) {
    const size_t n = strlen(s);
    fixture_put64(fp, n);
    assert(fwrite(s, 1, n, fp) == n);
}

static void open_streamed_dflash_fixture(ds4_model *model, uint32_t trunk) {
    enum { ALIGN = 32, HEAD = 64, GROUP = 64, FF = 64, RANK = 32 };
    const uint32_t e = DS4_N_EMBD, vocab = DS4_N_VOCAB;
    const uint32_t layers[] = {1, 5, 9};
    const struct { const char *key; uint32_t value; } ints[] = {
        {"block_count", 1}, {"embedding_length", e}, {"feed_forward_length", FF},
        {"attention.head_count", 2}, {"attention.head_count_kv", 1},
        {"attention.key_length", HEAD}, {"attention.sliding_window", 128},
        {"vocab_size", vocab}, {"block_size", 4}, {"mask_token_id", 1},
        {"target_layer_count", trunk}, {"target_embedding_length", e},
        {"selector.rank", RANK}, {"selector.top_k", 4}, {"conv.group_size", GROUP},
        {"conv.kernel_size", 2},
    };
    const struct { const char *key; float value; } floats[] = {
        {"dflash2.attention.layer_norm_rms_epsilon", 1e-6f}, {"dflash2.rope.freq_base", 10000.0f},
    };
    const uint32_t mat = DS4_TENSOR_BF16, f32 = DS4_TENSOR_F32;
    const struct { const char *name; uint32_t type; uint64_t width, rows; } tensors[] = {
        {"dflash.fc.weight", mat, 3u * e, e},
        {"dflash.hidden_norm.weight", f32, e, 0}, {"dflash.output_norm.weight", f32, e, 0},
        {"dflash.selector.hidden_proj.weight", mat, e, RANK},
        {"dflash.selector.pred_codebook", mat, RANK, vocab},
        {"dflash.selector.succ_codebook", mat, RANK, vocab},
        {"blk.0.attn_norm.weight", f32, e, 0}, {"blk.0.ffn_norm.weight", f32, e, 0},
        {"blk.0.attn_q.weight", mat, e, 2u * HEAD}, {"blk.0.attn_k.weight", mat, e, HEAD},
        {"blk.0.attn_v.weight", mat, e, HEAD}, {"blk.0.attn_output.weight", mat, 2u * HEAD, e},
        {"blk.0.attn_q_norm.weight", f32, HEAD, 0}, {"blk.0.attn_k_norm.weight", f32, HEAD, 0},
        {"blk.0.ffn_gate.weight", mat, e, FF}, {"blk.0.ffn_up.weight", mat, e, FF},
        {"blk.0.ffn_down.weight", mat, FF, e},
        {"blk.0.attn_conv.base", f32, e, 4}, {"blk.0.ffn_conv.base", f32, e, 4},
        {"blk.0.attn_conv.proj.weight", mat, e, 4u * (e / GROUP)},
        {"blk.0.ffn_conv.proj.weight", mat, e, 4u * (e / GROUP)},
    };
    char path[] = "/tmp/ds4-dflash-gguf.XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *fp = fdopen(fd, "wb");
    assert(fp);
    fixture_put32(fp, DS4_GGUF_MAGIC);
    fixture_put32(fp, 3);
    fixture_put64(fp, sizeof(tensors) / sizeof(tensors[0]));
    fixture_put64(fp, 2 + sizeof(ints) / sizeof(ints[0]) + sizeof(floats) / sizeof(floats[0]));
    fixture_string(fp, "general.architecture");
    fixture_put32(fp, GGUF_VALUE_STRING);
    fixture_string(fp, "dflash2");
    for (size_t i = 0; i < sizeof(ints) / sizeof(ints[0]); i++) {
        char key[96];
        const int n = snprintf(key, sizeof(key), "dflash2.%s", ints[i].key);
        assert(n > 0 && (size_t)n < sizeof(key));
        fixture_string(fp, key);
        fixture_put32(fp, GGUF_VALUE_UINT32);
        fixture_put32(fp, ints[i].value);
    }
    for (size_t i = 0; i < sizeof(floats) / sizeof(floats[0]); i++) {
        fixture_string(fp, floats[i].key);
        fixture_put32(fp, GGUF_VALUE_FLOAT32);
        assert(fwrite(&floats[i].value, sizeof(float), 1, fp) == 1);
    }
    fixture_string(fp, "dflash2.target_layer_ids");
    fixture_put32(fp, GGUF_VALUE_ARRAY);
    fixture_put32(fp, GGUF_VALUE_UINT32);
    fixture_put64(fp, sizeof(layers) / sizeof(layers[0]));
    for (size_t i = 0; i < sizeof(layers) / sizeof(layers[0]); i++) fixture_put32(fp, layers[i]);
    uint64_t pos = 0;
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) {
        const uint64_t rows = tensors[i].rows;
        fixture_string(fp, tensors[i].name);
        fixture_put32(fp, rows ? 2 : 1);
        fixture_put64(fp, tensors[i].width);
        if (rows) fixture_put64(fp, rows);
        fixture_put32(fp, tensors[i].type);
        fixture_put64(fp, pos);
        uint64_t bytes;
        assert(tensor_nbytes(tensors[i].type, tensors[i].width * (rows ? rows : 1), &bytes));
        pos = align_up(pos + bytes, ALIGN);
    }
    const long header = ftell(fp);
    assert(header > 0 && fflush(fp) == 0 && ftruncate(fd, (off_t)(align_up((uint64_t)header, ALIGN) + pos)) == 0);
    assert(fclose(fp) == 0);
    model_open(model, path, false, false);
    assert(unlink(path) == 0);
}

static void test_streamed_drafter_admission(void) {
    const uint64_t page = (uint64_t)getpagesize();
    ds4_model_map_span intervals[] = {
        {.off = 17, .end = page - 1}, {.off = 48, .end = page + 17},
        {.off = 3 * page - 1, .end = 3 * page},
    };
    const ds4_model_map_span_vec spans = {.v = intervals, .len = 3};
    assert(model_map_span_vec_page_bytes(&spans) == 3 * page);
    const ds4_model companion = {.tensor_data_pos = page - 1, .size = 2 * page + 1};
    assert(model_tensor_page_bytes(&companion) == 3 * page);
    const ds4_shape shape_before = g_ds4_shape;
    const ds4_family_ops *family_before = g_ds4_family;
    g_ds4_shape = DS4_SHAPE_GLM53;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    ds4_engine *e = calloc(1, sizeof(*e));
    assert(e);
    const uint32_t trunk = g_ds4_family->spec.dflash_layers();
    e->backend = DS4_BACKEND_METAL;
    e->ssd_streaming = true;
    e->dflash = true;
    e->support_kind = DS4_SUPPORT_DFLASH;
    open_streamed_dflash_fixture(&e->mtp_model, trunk);
    char why[160] = {0};
    ds4_dflash_weights rejected;
    assert(dflash_weights_bind(&e->dflash_weights, &e->mtp_model, why, sizeof(why)));
    const ds4_engine_options opt = {.backend = DS4_BACKEND_METAL, .ssd_streaming = true, .dflash = true};
    assert(dflash_weights_match_target(&e->dflash_weights, e, &opt, why, sizeof(why)));
    {
        char tp_err[128] = {0};
        ds4_engine_options tp_opt = {
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .tp = {.requested = true, .role = DS4_TP_LEADER, .workers = 3},
        };
        assert(ds4_tp_validate_engine_options(&tp_opt, tp_err, sizeof(tp_err)) == 1);
        tp_opt.backend = DS4_BACKEND_CUDA;
        assert(ds4_tp_validate_engine_options(&tp_opt, tp_err, sizeof(tp_err)) == 0);
        tp_opt.backend = DS4_BACKEND_CPU;
        assert(ds4_tp_validate_engine_options(&tp_opt, tp_err, sizeof(tp_err)) == 0);
    }
    rejected = e->dflash_weights;
    rejected.target_layers[1] = rejected.target_layers[0];
    assert(!dflash_weights_match_target(&rejected, e, &opt, why, sizeof(why)) && strstr(why, "ascend"));
    ds4_tensor *fc = model_find_tensor(&e->mtp_model, "dflash.fc.weight");
    assert(fc && fc == e->dflash_weights.fc);
    fc->dim[0]--;
    assert(!dflash_weights_bind(&rejected, &e->mtp_model, why, sizeof(why)) && strstr(why, "wrong shape"));
    fc->dim[0]++;
#ifndef DS4_NO_GPU
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = e;
    const ds4_dflash_weights *dw = &e->dflash_weights;
    const uint64_t one_capture = 64 * (uint64_t)DS4_N_EMBD * sizeof(float);
    assert(ds4_dflash_capture_slice_bytes(dw, 64, 5, 8) == one_capture);
    assert(ds4_dflash_capture_slice_bytes(dw, 64, 6, 8) == 0);
    assert(ds4_dflash_capture_slice_bytes(dw, 64, 0, 9) == 3 * one_capture);
    e->ssd_drafter_weight_bytes = model_tensor_page_bytes(&e->mtp_model);
    e->ssd_streaming_prefill_headroom_bytes = page;
    ds4_tensor embed = {.abs_offset = 17, .bytes = page - 18};
    ds4_tensor norm = {.abs_offset = page - 4, .bytes = 12};
    ds4_tensor routed = {.type = DS4_TENSOR_Q4_K, .ndim = 3, .dim = {256, 1, DS4_N_EXPERT},
                         .abs_offset = 16 * page, .bytes = DS4_N_EXPERT * sizeof(block_q4_K)};
    e->weights.token_embd = &embed;
    e->weights.layer[0].attn_norm = &norm;
    e->weights.layer[0].ffn_gate_exps = &routed;
    e->weights.layer[0].ffn_up_exps = &routed;
    e->weights.layer[0].ffn_down_exps = &routed;
    assert(weights_streaming_resident_page_bytes(&e->weights, true, false, &e->ssd_drafter_static_bytes));
    assert(e->ssd_drafter_static_bytes == 2 * page);
    const int ctx = 64;
    const uint64_t full = ds4_engine_context_for_session(e, ctx).total_bytes;
    e->dflash = false;
    const uint64_t target_only = ds4_engine_context_for_session(e, ctx).total_bytes;
    assert(full > target_only);
    e->dflash = true;
    e->share_session_prefill_workspace = true;
    ds4_startup_memory sm;
    ds4_engine_startup_memory(e, ctx, &sm);
    assert(sm.sessions == 1 && sm.shared_bytes && ds4_startup_session_bytes(&sm) == full);
    const uint64_t fixed = sm.resident_model_bytes + sm.companion_bytes + sm.expert_reserved_bytes;
    e->ssd_drafter_budget_bytes = fixed + full;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->placement_session_count_hint = 1;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->ssd_drafter_budget_bytes--;
    assert(!ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->placement_session_count_hint = 2;
    const uint64_t own = full - sm.shared_bytes;
    e->ssd_drafter_budget_bytes = fixed + sm.shared_bytes + 2 * own;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 2));
    e->ssd_drafter_budget_bytes--;
    assert(!ds4_engine_streamed_drafter_admit(e, ctx, 2));
    e->tp.planned_world = 2;
    e->tp.planned_worker = true;
    const uint64_t tp2_slab = ds4_tp_slab_bytes((uint32_t)DS4_N_LAYER, (uint32_t)DS4_N_EMBD, 2u, false) +
        (uint64_t)DS4_N_EMBD * sizeof(float);
    e->ssd_streaming_cache_experts = 0;
    e->placement_session_count_hint = 1;
    const uint64_t tp_full = ds4_engine_context_for_session(e, ctx).total_bytes;
    e->ssd_drafter_budget_bytes = fixed + tp2_slab + tp_full;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->ssd_drafter_budget_bytes--;
    assert(!ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->tp.planned_world = 3;
    const uint64_t tp3_slab = ds4_tp_slab_bytes((uint32_t)DS4_N_LAYER, (uint32_t)DS4_N_EMBD, 3u, true) +
        (uint64_t)DS4_N_EMBD * sizeof(float);
    const uint64_t tp3_full = ds4_engine_context_for_session(e, ctx).total_bytes;
    e->ssd_drafter_budget_bytes = fixed + tp3_slab + tp3_full;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->ssd_drafter_budget_bytes--;
    assert(!ds4_engine_streamed_drafter_admit(e, ctx, 1));
    e->tp.planned_world = 0;
    e->tp.planned_worker = false;
    e->placement_session_count_hint = 2;
    e->ssd_streaming_cache_experts = 2;
    e->ssd_drafter_budget_bytes = fixed + sm.shared_bytes + 2 * own + page;
    assert(ds4_engine_streamed_drafter_admit(e, ctx, 2) && e->ssd_streaming_cache_experts == 1);
    assert(ds4_streamed_session_fits(e, 0, full));
    assert(ds4_streamed_session_fits(e, sm.shared_bytes, own));
    assert(e->ssd_drafter_live_bytes == 0 && e->ssd_drafter_sessions == 0);
    const ds4_shape muse_shape = {
        .name = "Muse Spark Open",
        .family = DS4_MODEL_FAMILY_MUSE_SPARK,
        .variant = DS4_VARIANT_MUSE_SPARK_OPEN,
        .n_layer = 16,
        .n_embd = 256,
        .n_head = 4,
        .n_head_kv = 2,
        .n_head_dim = 64,
        .n_value_dim = 64,
        .n_rot = 64,
        .n_swa = 128,
        .n_expert = 16,
        .n_expert_used = 4,
        .n_ff_exp = 64,
        .n_moe_latent = 128,
        .n_hc = 1,
        .n_vocab = 256,
    };
    if (ds4_gpu_init()) {
        g_ds4_shape = muse_shape;
        g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
        ds4_engine *me = calloc(1, sizeof(*me));
        assert(me);
        me->backend = DS4_BACKEND_METAL;
        me->metal_ready = true;
        me->ssd_streaming = true;
        me->dflash = true;
        me->support_kind = DS4_SUPPORT_DFLASH;
        me->share_session_prefill_workspace = true;
        me->weights.bound_layer_start = 0;
        me->weights.bound_layer_end = 0;
        open_streamed_dflash_fixture(&me->mtp_model, g_ds4_family->spec.dflash_layers());
        assert(dflash_weights_bind(&me->dflash_weights, &me->mtp_model, why, sizeof(why)));
        me->ssd_drafter_weight_bytes = model_tensor_page_bytes(&me->mtp_model);
        me->ssd_streaming_prefill_headroom_bytes = page;
        ds4_tensor muse_routed = {.type = DS4_TENSOR_Q4_K, .ndim = 3, .dim = {256, 1, DS4_N_EXPERT},
                                  .abs_offset = 16 * page, .bytes = DS4_N_EXPERT * sizeof(block_q4_K)};
        me->weights.token_embd = &embed;
        me->weights.layer[0].attn_norm = &norm;
        me->weights.layer[0].ffn_gate_exps = &muse_routed;
        me->weights.layer[0].ffn_up_exps = &muse_routed;
        me->weights.layer[0].ffn_down_exps = &muse_routed;
        assert(weights_streaming_resident_page_bytes(&me->weights, true, false, &me->ssd_drafter_static_bytes));
        ds4_startup_memory msm;
        me->placement_session_count_hint = 2;
        ds4_engine_startup_memory(me, ctx, &msm);
        const uint64_t m_full = ds4_engine_context_for_session(me, ctx).total_bytes;
        const uint64_t m_own = m_full - msm.shared_bytes;
        const uint64_t m_fixed = msm.resident_model_bytes + msm.companion_bytes + msm.expert_reserved_bytes;
        const uint32_t m_min = g_ds4_family->streaming.min_cache_experts(me, &msm.mem);
        me->ssd_streaming_cache_experts = m_min;
        me->ssd_drafter_budget_bytes = m_fixed + msm.shared_bytes + 2 * m_own + (uint64_t)m_min * page;
        assert(ds4_engine_streamed_drafter_admit(me, ctx, 2) && me->ssd_streaming_cache_experts == m_min);
        ds4_session *s1 = NULL, *s2 = NULL;
        const uint32_t saved_target = me->dflash_weights.n_target;
        me->dflash_weights.n_target = 0;
        assert(ds4_session_create(&s1, me, ctx) != 0);
        assert(!s1 && me->ssd_drafter_live_bytes == 0 && me->ssd_drafter_sessions == 0 && !me->session_workspace);
        me->dflash_weights.n_target = saved_target;
        assert(ds4_session_create(&s1, me, ctx) == 0 && s1);
        assert(me->ssd_drafter_sessions == 1 && me->ssd_drafter_live_bytes == m_own && me->session_workspace);
        me->ssd_drafter_budget_bytes--;
        assert(ds4_session_create(&s2, me, ctx) != 0 && !s2 && me->ssd_drafter_sessions == 1);
        me->ssd_drafter_budget_bytes++;
        assert(ds4_session_create(&s2, me, ctx) == 0 && s2);
        assert(me->ssd_drafter_sessions == 2 && me->ssd_drafter_live_bytes == 2 * m_own);
        ds4_session_free(s2);
        assert(me->ssd_drafter_sessions == 1 && me->ssd_drafter_live_bytes == m_own);
        ds4_session_free(s1);
        assert(me->ssd_drafter_sessions == 0 && me->ssd_drafter_live_bytes == 0);
        ds4_engine_session_workspace_free(me);
        model_close(&me->mtp_model);
        free(me);
        ds4_gpu_cleanup();
    }
    g_ds4_shape = muse_shape;
    g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
    ds4_context_memory muse_mem = {.prefill_cap = 256};
    e->tp.planned_world = 0;
    assert(g_ds4_family->streaming.min_cache_experts(e, &muse_mem) == DS4_N_EXPERT);
    e->tp.planned_world = 2;
    e->tp.planned_worker = true;
    e->tp.preshard_world = 2;
    e->tp.preshard_rank = 1;
    uint32_t m_first = 0, m_count = 0;
    ds4_tp_expert_range(1u, 2u, DS4_N_EXPERT, &m_first, &m_count);
    assert(g_ds4_family->streaming.min_cache_experts(e, &muse_mem) == m_count);
    free(s);
#endif
    model_close(&e->mtp_model);
    g_ds4_shape = shape_before;
    g_ds4_family = family_before;
    free(e);
}

static void test_pipeline_workspace_sharing(void) {
    const ds4_shape shape_before = g_ds4_shape;
    const ds4_family_ops *family_before = g_ds4_family;
    ds4_engine *e = calloc(1, sizeof(*e));
    assert(e);
    e->backend = DS4_BACKEND_METAL;
    e->distributed.role = DS4_DISTRIBUTED_WORKER;
    e->distributed.layers.set = true;
    e->distributed.layers.start = 20;
    e->distributed.layers.end = 39;
    e->weights.bound_layer_start = 20;
    e->weights.bound_layer_end = 39;
    assert(ds4_engine_session_workspace_allowed(e));
    e->backend = DS4_BACKEND_CPU;
    assert(!ds4_engine_session_workspace_allowed(e));
    e->backend = DS4_BACKEND_METAL;
    e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    e->share_session_prefill_workspace = false;
    assert(!ds4_engine_session_workspace_allowed(e));
    e->share_session_prefill_workspace = true;
    assert(ds4_engine_session_workspace_allowed(e));

    const ds4_family_ops *families[] = {
        &ds4_family_deepseek41,
        &ds4_family_glm53,
        &ds4_family_qwen4,
        &ds4_family_muse,
        &ds4_family_hy4,
    };
    for (size_t i = 0; i < sizeof(families) / sizeof(families[0]); i++) {
        g_ds4_family = families[i];
        if (!g_ds4_family->memory.shares_workspace) continue;
        e->multi_tier = false;
        e->distributed.role = DS4_DISTRIBUTED_WORKER;
        e->share_session_prefill_workspace = false;
        assert(ds4_engine_shares_session_workspace(e));
        e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
        assert(!ds4_engine_shares_session_workspace(e));
        e->share_session_prefill_workspace = true;
        assert(ds4_engine_shares_session_workspace(e));
    }
    g_ds4_family = &ds4_family_glm53;
    e->multi_tier = true;
    assert(!ds4_engine_shares_session_workspace(e));
    e->multi_tier = false;

#if defined(DS4_HAS_DEEPSEEK41_GPU) && !defined(DS4_NO_GPU)
    g_ds4_shape = DS4_SHAPE_FLASH41;
    g_ds4_family = &ds4_family_deepseek41;
    for (uint32_t i = 0; i < DS4_N_LAYER; i++)
        g_ds4_compress_ratios[i] = ds4_expected_layer_compress_ratio(i);
    e->distributed.role = DS4_DISTRIBUTED_WORKER;
    e->share_session_prefill_workspace = false;
    const uint32_t ctx = 262144u;
    const uint64_t one = ds41_graph_slice_bytes(ctx, 20u, 39u);
    const uint64_t ws = ds41_workspace_slice_bytes(ctx, 20u, 39u);
    assert(ws > UINT64_C(8) * (UINT64_C(1) << 30));
    assert(ds41_engine_sessions_bytes(e, ctx, 2u) == one + (one - ws));
    const uint64_t admit = ds4_session_admit_bytes(e, (int)ctx, 1u, one);
    assert(admit < one - UINT64_C(8) * (UINT64_C(1) << 30));
    e->distributed.role = DS4_DISTRIBUTED_COORDINATOR;
    e->share_session_prefill_workspace = false;
    assert(ds41_engine_sessions_bytes(e, ctx, 2u) == 2u * one);
    e->share_session_prefill_workspace = true;
    assert(ds41_engine_sessions_bytes(e, ctx, 2u) == one + (one - ws));
    {
        ds4_context_memory slice_mem = {0};
        assert(ds41_family_slice_context(e, (int)ctx, &slice_mem));
        assert(slice_mem.total_bytes == one && slice_mem.shared_scratch_bytes == ws);
        ds4_tensor out_t = {.type = DS4_TENSOR_Q8_0, .ndim = 2, .dim = {DS4_N_EMBD, DS4_N_VOCAB}};
        ds4_tensor gate_t = {.type = DS4_TENSOR_F32, .ndim = 2, .dim = {DS4_N_EMBD, DS4_N_EXPERT}};
        e->distributed.role = DS4_DISTRIBUTED_WORKER;
        e->distributed.layers.has_output = true;
        e->dflash = true;
        e->support_kind = DS4_SUPPORT_DFLASH;
        e->ds41_dfly.ready = true;
        e->ds41_dfly.block_size = 6u;
        e->weights.output = &out_t;
        e->weights.layer[20].ffn_gate_inp = &gate_t;
        e->share_session_prefill_workspace = false;
        const uint64_t q4_want = (uint64_t)DS4_N_VOCAB * (DS4_N_EMBD / 32u) * 18u;
        const uint64_t spec_tail = ds41_dspark_state_bytes(true) +
            ds41_dfly_state_bytes(&e->ds41_dfly) +
            6u * sizeof(ds41_gpu_graph) + sizeof(ds41_prefill_row);
        assert(ds41_dfly_q4_bytes(e) == q4_want);
        assert(ds41_session_spec_bytes(e) == spec_tail);
        assert(ds41_engine_sessions_bytes(e, ctx, 2u) ==
               (one + spec_tail) + ((one - ws) + spec_tail));
        assert(ds4_session_admit_bytes(e, (int)ctx, 1u, one) == (one - ws) + spec_tail);
        e->placement_session_count_hint = 1;
        const uint64_t p1 = ds4_engine_planned_bytes(e, (int)ctx);
        e->placement_session_count_hint = 2;
        const uint64_t p2 = ds4_engine_planned_bytes(e, (int)ctx);
        assert(p1 == one + spec_tail + q4_want + ds4_gpu_narrow_bytes(1, DS4_N_EMBD, DS4_N_EXPERT));
        assert(p2 - p1 == (one - ws) + spec_tail);
        e->distributed.layers.has_output = false;
        assert(ds41_dfly_q4_bytes(e) == 0u);
        assert(ds41_session_spec_bytes(e) == ds41_dspark_state_bytes(true));
        e->weights.output = NULL;
        e->weights.layer[20].ffn_gate_inp = NULL;
        e->dflash = false;
        e->support_kind = DS4_SUPPORT_NONE;
        e->ds41_dfly.ready = false;
        e->placement_session_count_hint = 0;
    }

    if (ds4_gpu_init()) {
        const ds4_shape muse_shape = {
            .name = "Muse Spark Open",
            .family = DS4_MODEL_FAMILY_MUSE_SPARK,
            .variant = DS4_VARIANT_MUSE_SPARK_OPEN,
            .n_layer = 16,
            .n_embd = 256,
            .n_head = 4,
            .n_head_kv = 2,
            .n_head_dim = 64,
            .n_value_dim = 64,
            .n_rot = 64,
            .n_swa = 128,
            .n_expert = 16,
            .n_expert_used = 4,
            .n_ff_exp = 64,
            .n_moe_latent = 128,
            .n_hc = 1,
            .n_vocab = 256,
        };
        g_ds4_shape = muse_shape;
        g_ds4_family = ds4_family_for_shape(&g_ds4_shape);
        ds4_engine *me = calloc(1, sizeof(*me));
        assert(me);
        me->backend = DS4_BACKEND_METAL;
        me->metal_ready = true;
        me->distributed.role = DS4_DISTRIBUTED_WORKER;
        me->distributed.layers.set = true;
        me->distributed.layers.start = 8;
        me->distributed.layers.end = 15;
        me->distributed.layers.has_output = true;
        me->weights.bound_layer_start = 8;
        me->weights.bound_layer_end = 15;
        ds4_session *s1 = NULL, *s2 = NULL;
        assert(ds4_session_create(&s1, me, 256) == 0 && s1);
        assert(me->session_workspace && !s1->muse_graph->owns_scratch && me->session_workspace_users == 1);
        assert(ds4_session_create(&s2, me, 256) == 0 && s2);
        assert(!s2->muse_graph->owns_scratch && s2->muse_graph->x == s1->muse_graph->x &&
               me->session_workspace_users == 2);
        ds4_session_free(s2);
        assert(me->session_workspace_users == 1);
        ds4_session_free(s1);
        assert(me->session_workspace_users == 0);
        ds4_engine_session_workspace_free(me);
        free(me);
        {
            ds4_engine *ve = calloc(1, sizeof(*ve));
            ds4_session *vs = calloc(1, sizeof(*vs));
            ds41_dspark_state *ds = calloc(1, sizeof(*ds));
            ds41_dfly_state *df = calloc(1, sizeof(*df));
            assert(ve && vs && ds && df);
            ve->backend = DS4_BACKEND_METAL;
            vs->engine = ve;
            vs->ds41_graph.dspark = ds;
            vs->ds41_graph.dfly = df;
            ve->distributed.role = DS4_DISTRIBUTED_NONE;
            assert(ds41_verify_keep(vs, 0u, 1u, 1u, false));
            assert(df->keep_pending && ds4_gpu_commands_active());
            assert(ds41_dfly_flush_keep(&vs->ds41_graph));
            assert(!df->keep_pending && !ds4_gpu_commands_active());
            ve->distributed.role = DS4_DISTRIBUTED_WORKER;
            assert(ds41_verify_keep(vs, 0u, 1u, 1u, false));
            assert(!df->keep_pending && !ds4_gpu_commands_active());
            free(df);
            free(ds);
            free(vs);
            free(ve);
        }
#ifdef DS4_HAS_QWEN4_METAL
        {
            ds4_engine *qe = calloc(1, sizeof(*qe));
            ds4_session *qs = calloc(1, sizeof(*qs));
            ds4_qwen4_gpu_graph *ws_graph = calloc(1, sizeof(*ws_graph));
            assert(qe && qs && ws_graph);
            const uint64_t proj = 10u * (uint64_t)(DS4_N_HC + 1u) * (uint64_t)DS4_N_EMBD * sizeof(float);
            ws_graph->mid = ds4_gpu_tensor_alloc(proj);
            ws_graph->part = ds4_gpu_tensor_alloc(2u * proj);
            assert(ws_graph->mid && ws_graph->part);
            qe->backend = DS4_BACKEND_METAL;
            qe->glm_mtp = true;
            qe->qwen4_shared_workspace = ws_graph;
            ws_graph->cap_tokens = 8192u;
            qs->engine = qe;
            qs->qwen4_graph.mtp_R = (ds4_gpu_tensor *)(uintptr_t)1;
            qs->qwen4_graph.owns_scratch = false;
            qe->distributed.role = DS4_DISTRIBUTED_NONE;
            assert(qwen4_mtp_wide_configured(qs));
            qe->distributed.role = DS4_DISTRIBUTED_WORKER;
            qe->distributed.layers.set = true;
            assert(!qwen4_mtp_wide_configured(qs));
            g_qwen4_shared_user = &qs->qwen4_graph;
            qs->qwen4_graph.mtp_R = NULL;
            qwen4_graph_free(&qs->qwen4_graph);
            assert(g_qwen4_shared_user == NULL);
            ds4_gpu_tensor_free(ws_graph->mid);
            ds4_gpu_tensor_free(ws_graph->part);
            free(ws_graph);
            free(qs);
            free(qe);
        }
#endif
        ds4_gpu_cleanup();
    }
#endif
    free(e);
    g_ds4_shape = shape_before;
    g_ds4_family = family_before;
}

static void test_ergo_ring_rewind_bounds(void) {
    assert(ergo_ring_min_after_write(0u, 6144u, 5000u) == 0u);
    assert(ergo_ring_rewind_allowed(5000u, 0u, 4096u, 0u));
    assert(ergo_ring_rewind_allowed(5000u, 0u, 4096u, 1u));
    assert(ergo_ring_rewind_allowed(5000u, 0u, 4096u, 2500u));
    assert(ergo_ring_rewind_allowed(5000u, 0u, 4096u, 4999u));
    assert(!ergo_ring_rewind_allowed(5000u, 0u, 4096u, 5001u));

    uint32_t ring_min = ergo_ring_min_after_write(0u, 6144u, 68361u);
    assert(ring_min == 62217u);
    assert(ergo_ring_rewind_allowed(68361u, ring_min, 4096u, 67754u));
    assert(ergo_ring_rewind_allowed(68361u, ring_min, 4096u, 66313u));
    assert(!ergo_ring_rewind_allowed(68361u, ring_min, 4096u, 66312u));
    assert(!ergo_ring_rewind_allowed(68361u, ring_min, 4096u, 4096u));

    assert(ergo_ring_rewind_allowed(67754u, ring_min, 4096u, 66313u));
    assert(!ergo_ring_rewind_allowed(67754u, ring_min, 4096u, 66312u));
    assert(!ergo_ring_rewind_allowed(67754u, ring_min, 4096u, 66000u));

    const uint32_t after_verify = ergo_ring_min_after_write(0u, 6144u, 68361u);
    assert(ergo_ring_rewind_allowed(68354u, after_verify, 4096u, 66313u));
    assert(!ergo_ring_rewind_allowed(68354u, after_verify, 4096u, 66312u));

    uint32_t restored = ergo_ring_min_for_restore(50000u, 4096u);
    assert(restored == 45904u);
    assert(!ergo_ring_rewind_allowed(50000u, restored, 4096u, 49999u));
    assert(!ergo_ring_rewind_allowed(50000u, restored, 4096u, 49500u));
    restored = ergo_ring_min_after_write(restored, 6144u, 50500u);
    assert(restored == 45904u);
    assert(ergo_ring_rewind_allowed(50500u, restored, 4096u, 50000u));
    assert(!ergo_ring_rewind_allowed(50500u, restored, 4096u, 49999u));

    assert(ergo_ring_min_for_restore(2000u, 4096u) == 0u);
    assert(ergo_ring_rewind_allowed(2000u, 0u, 4096u, 1000u));
}

#ifndef DS4_NO_GPU
static void test_ergo_session_rewind_in_place(void) {
    const ds4_shape shape_before = g_ds4_shape;
    const ds4_family_ops *family_before = g_ds4_family;
    g_ds4_shape = (ds4_shape){
        .family = DS4_MODEL_FAMILY_ERGO,
        .n_swa = 4096u,
    };
    g_ds4_family = &ds4_family_ergo;

    ds4_engine *e = calloc(1, sizeof(*e));
    ds4_session *s = calloc(1, sizeof(*s));
    struct ds4_ergo_graph *g = calloc(1, sizeof(*g));
    assert(e && s && g);
    e->backend = DS4_BACKEND_METAL;
    s->engine = e;
    s->ctx_size = 131072;
    s->ergo_graph = g;
    s->checkpoint_valid = true;
    for (int i = 0; i < 68361; i++) token_vec_push(&s->checkpoint, i & 127);
    g->ctx = 131072u;
    g->prefill_cap = 2048u;
    g->ring_cap = 6144u;
    g->pos = 68361u;
    g->full_pos = 68361u;
    g->ring_min_pos = ergo_ring_min_after_write(0u, g->ring_cap, g->pos);
    g->valid = true;

    const ds4_vision_span imgs[2] = {
        { .token_start = 100u, .embedding = { .token_count = 10u, .fingerprint = { 1 } } },
        { .token_start = 68000u, .embedding = { .token_count = 10u, .fingerprint = { 2 } } },
    };
    ds4_session_set_test_images(s, imgs, 2);

    assert(!ds4_session_can_rewind_to(s, 0));
    assert(!ds4_session_can_rewind_to(s, 68361));
    assert(ds4_session_can_rewind_to(s, 67754));
    assert(ds4_session_can_rewind_to(s, 66313));
    assert(!ds4_session_can_rewind_to(s, 66312));

    assert(ds4_session_rewind(s, 67754) == DS4_REWIND_KEPT);
    assert(s->checkpoint_valid);
    assert(s->checkpoint.len == 67754);
    assert(g->pos == 67754u);
    assert(g->ring_min_pos == 62217u);
    assert(s->logits_behind);
    assert(s->checkpoint_image_count == 1u);
    assert(s->checkpoint_images && s->checkpoint_images[0].token_start == 100u);

    assert(ds4_session_can_rewind_to(s, 66313));
    assert(!ds4_session_can_rewind_to(s, 66312));
    assert(ds4_session_rewind(s, 66312) == DS4_REWIND_FROM_ZERO);
    assert(!s->checkpoint_valid);
    assert(!ds4_session_can_rewind_to(s, 66311));

    token_vec_free(&s->checkpoint);
    free(s->checkpoint_images);
    free(g);
    free(s);
    free(e);
    g_ds4_shape = shape_before;
    g_ds4_family = family_before;
}
#endif

int main(void) {
    test_leader_alone_refusal();
    test_tp_exact_logits_replay();
    test_unpublished_logits();
    test_glm_display_identity();
    test_vision_prefix();
    test_vision_fingerprint_prefix();
    test_rewind();
    test_ergo_ring_rewind_bounds();
    test_session_memory();
    test_pipeline_workspace_sharing();
    test_streamed_drafter_admission();
    test_payload_tokens();
    test_snapshot_bytes();
    test_payload_keeps_images();
    test_text_observations();
#ifndef DS4_NO_GPU
    test_glm_attention_budget();
    test_glm_spec_rollback();
    test_muse_checkpoint_replacement();
    test_ergo_tp_window_and_fence();
    test_ergo_session_rewind_in_place();
#endif
    puts("session state tests: ok");
    return 0;
}
