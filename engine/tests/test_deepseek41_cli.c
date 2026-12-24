#define DS4_TEST_HOOKS
#define main ds4_cli_main
#include "../ds4_cli.c"
#undef main
#include <assert.h>

static ds4_session *test_cli_replay_session(ds4_engine *engine, int ctx,
                                            ds4_vision_span *spans, size_t count, void *ud) {
    repl_chat *chat = ud;
    if (repl_chat_create_session(engine, chat, ctx) != 0) return NULL;
    for (size_t i = 0; i < count; i++) {
        ds4_vision_span *span = repl_chat_add_image(chat);
        if (!span) return chat->session;
        *span = spans[i];
        memset(&spans[i], 0, sizeof(spans[i]));
    }
    if (repl_chat_set_ctx(engine, chat, ctx) != 0) return NULL;
    return chat->session;
}

static int test_cli_pipeline_image_replay(void) {
    repl_chat chat = {0};
    char err[256] = "";
    const int rc = ds4_dist_test_frontend_replay(test_cli_replay_session, &chat, err, sizeof(err));
    if (rc) fprintf(stderr, "ds4 CLI pipeline image replay: %s\n", err);
    chat.session = NULL;
    repl_chat_free(&chat);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--pipeline-image-replay"))
        return test_cli_pipeline_image_replay();
    if (argc != 2) return 2;
    ds4_engine *engine = NULL;
    ds4_engine_options opt = {.model_path = argv[1], .backend = DS4_BACKEND_METAL,
        .ssd_streaming = true, .ssd_streaming_cache_experts = 512,
        .context_size = 256, .power_percent = 100};
    assert(ds4_engine_open(&engine, &opt) == 0);
    const ds4_think_mode modes[] = {DS4_THINK_NONE, DS4_THINK_HIGH,
        (ds4_think_mode)(DS4_THINK_LEVEL_BASE + 25), DS4_THINK_MAX,
        (ds4_think_mode)DS4_THINK_LEVEL_BASE, DS4_THINK_HIGH, DS4_THINK_NONE};
    for (int system = 0; system < 2; system++) {
        repl_chat chat = {.initial_system_text = system != 0};
        ds4_chat_begin(engine, &chat.transcript);
        chat.think_prefix_pos = chat.transcript.len;
        repl_chat_apply_think_prefix(engine, &chat, modes[0]);
        if (system) ds4_chat_append_message(engine, &chat.transcript, "system", "System text.");
        ds4_chat_append_message(engine, &chat.transcript, "user", "First question");
        ds4_chat_append_message(engine, &chat.transcript, "assistant", "First answer");
        for (size_t i = 0; i < sizeof(modes) / sizeof(*modes); i++) {
            assert(repl_chat_apply_think_prefix(engine, &chat, modes[i]));
            ds4_tokens expected = {0};
            ds4_chat_begin(engine, &expected);
            ds4_chat_append_think_prefix(engine, &expected, modes[i]);
            if (system) ds4_chat_append_message(engine, &expected, "system", "System text.");
            ds4_chat_append_message(engine, &expected, "user", "First question");
            ds4_chat_append_message(engine, &expected, "assistant", "First answer");
            assert(expected.len == chat.transcript.len &&
                   ds4_tokens_starts_with(&chat.transcript, &expected));
            ds4_tokens_free(&expected);
        }
        ds4_tokens before = {0};
        ds4_tokens_copy(&before, &chat.transcript);
        chat.ctx_size = chat.transcript.len + 1;
        assert(!repl_chat_apply_think_prefix(engine, &chat, DS4_THINK_MAX));
        assert(before.len == chat.transcript.len && ds4_tokens_starts_with(&chat.transcript, &before));
        ds4_tokens_free(&before);
        repl_chat_free(&chat);
    }
    ds4_engine_close(engine);
    puts("V4.1 CLI thinking prefix transitions: PASS");
    return 0;
}
