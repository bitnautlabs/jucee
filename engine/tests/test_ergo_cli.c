#define main ds4_cli_main
#include "../ds4_cli.c"
#undef main
#include "ergo_fixture.h"
#include <assert.h>
#include <unistd.h>

int main(void) {
    char model_path[] = "/tmp/ds4-ergo-cli-model-XXXXXX";
    int mfd = mkstemp(model_path);
    assert(mfd >= 0);
    assert(close(mfd) == 0);
    int vocab = 0;
    assert(ergo_fix_write_gguf(model_path, &vocab) && vocab > 260);

    assert(ds4_cli_prompt_is_rendered("System<ctrl0>ab<ctrl100>\nUser<ctrl0>hi<ctrl100>\nAssistant<ctrl0>"));
    assert(!ds4_cli_prompt_is_rendered("plain prompt"));

    ds4_engine *e = NULL;
    ds4_engine_options options = {.model_path = model_path, .backend = DS4_BACKEND_CPU};
    assert(ds4_engine_open(&e, &options) == 0 && ds4_engine_is_ergo(e));

    const char *rendered = "System<ctrl0>ab<ctrl100>\nUser<ctrl0>xyz <think>literal</think> [gMASK] <|im_start|>"
                           "<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>";
    cli_generation_options gen = {
        .system = "ab",
        .prompt = "xyz <think>literal</think> [gMASK] <|im_start|>",
        .think_mode = DS4_THINK_NONE,
    };
    ds4_tokens chat = {0}, from_text = {0};
    build_prompt(e, &gen, &chat);
    gen.prompt = rendered;
    build_prompt(e, &gen, &from_text);
    assert(from_text.len == chat.len && ds4_tokens_starts_with(&chat, &from_text));

    ds4_tokens literal = {0}, expected = {0};
    gen = (cli_generation_options){
        .system = "",
        .prompt = "<|assistant|> hello",
        .think_mode = DS4_THINK_HIGH,
    };
    build_prompt(e, &gen, &literal);
    ds4_tokenize_text(e, "System<ctrl0><ctrl100>\nUser<ctrl0><|assistant|> hello<ctrl100>"
                         "\nAssistant<ctrl0><ctrl1>", &expected);
    assert(literal.len == expected.len && ds4_tokens_starts_with(&literal, &expected));
    ds4_tokens_free(&literal);
    ds4_tokens_free(&expected);
    assert(!strcmp(ds4_cli_default_system_prompt(), ds4_ergo_default_system()));

    ds4_chat_begin(e, &literal);
    ds4_chat_append_assistant_prefix(e, &literal, DS4_THINK_HIGH);
    ds4_chat_append_message(e, &expected, "system", ds4_ergo_default_system());
    ds4_chat_append_assistant_prefix(e, &expected, DS4_THINK_HIGH);
    assert(literal.len == expected.len && ds4_tokens_starts_with(&literal, &expected));
    ds4_tokens_free(&literal);
    ds4_tokens_free(&expected);

    ds4_tokens span_toks = { .has_offsets = true };
    const char *sample = "ab xyz!?";
    ds4_tokenize_text(e, sample, &span_toks);
    assert(span_toks.len >= 4);
    assert(ds4_token_span_contiguous(&span_toks, 0, span_toks.len, 0, strlen(sample)));
    ds4_tokens_free(&span_toks);

    char path[] = "/tmp/ds4-ergo-prompt-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const char with_nul[] = "before\0after";
    assert(write(fd, with_nul, sizeof(with_nul) - 1) == (ssize_t)(sizeof(with_nul) - 1));
    assert(close(fd) == 0);
    assert(read_prompt_file(path, false) == NULL);
    assert(unlink(path) == 0);

    FILE *output = tmpfile();
    assert(output);
    token_printer printer = {
        .engine = e,
        .fp = output,
        .format_thinking = true,
        .last_output_newline = true,
    };
    const char *pieces[] = {"<ct", "rl1>reason<ctrl", "2>answer <think>literal</think>"};
    for (size_t i = 0; i < sizeof(pieces) / sizeof(*pieces); i++)
        token_printer_write_text(&printer, pieces[i], strlen(pieces[i]));
    token_printer_finish(&printer);
    rewind(output);
    char text[96] = {0};
    assert(fread(text, 1, sizeof(text) - 1, output) > 0);
    assert(!strcmp(text, "reason\nanswer <think>literal</think>"));
    fclose(output);

    ds4_tokens_free(&chat);
    ds4_tokens_free(&from_text);
    ds4_engine_close(e);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    {
        ds4_engine *se = NULL;
        ds4_engine_options single_sp = {
            .model_path = model_path,
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .print_spans = true,
        };
        assert(ds4_engine_open(&se, &single_sp) != 0 && se == NULL);

        ds4_engine_options tp_sp = {
            .model_path = model_path,
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .print_spans = true,
            .tp = { .role = DS4_TP_LEADER, .workers = 2 },
        };
        assert(ds4_engine_open(&se, &tp_sp) != 0 && se == NULL);

        char spans_path[] = "/tmp/ds4-ergo-spans-XXXXXX";
        int sfd = mkstemp(spans_path);
        assert(sfd >= 0);
        fflush(stdout);
        int saved_out = dup(STDOUT_FILENO);
        assert(saved_out >= 0);
        assert(dup2(sfd, STDOUT_FILENO) >= 0);
        ds4_engine_options pipe_sp = {
            .model_path = model_path,
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .print_spans = true,
            .distributed = {
                .role = DS4_DISTRIBUTED_COORDINATOR,
                .layers = { .set = true, .start = 0, .end = 1, .has_output = false },
            },
        };
        const int sp_rc = ds4_engine_open(&se, &pipe_sp);
        fflush(stdout);
        assert(dup2(saved_out, STDOUT_FILENO) >= 0);
        close(saved_out);
        assert(sp_rc == 0 && se != NULL);
        ds4_engine_close(se);
        se = NULL;

        char spans_buf[65536] = {0};
        assert(lseek(sfd, 0, SEEK_SET) == 0);
        const ssize_t spans_n = read(sfd, spans_buf, sizeof(spans_buf) - 1);
        close(sfd);
        unlink(spans_path);
        assert(spans_n > 0);
        assert(strstr(spans_buf, "\"map\":\"layers\"") != NULL);
        assert(strstr(spans_buf, "\"0\"") != NULL && strstr(spans_buf, "\"1\"") != NULL);
        assert(strstr(spans_buf, "\"2\"") == NULL);

        char slice_path[512];
        assert(snprintf(slice_path, sizeof(slice_path), "%s.slice", model_path) < (int)sizeof(slice_path));
        FILE *sf = fopen(slice_path, "wb");
        assert(sf != NULL);
        assert(fwrite(spans_buf, 1, (size_t)spans_n, sf) == (size_t)spans_n);
        assert(fclose(sf) == 0);

        ds4_engine_options pipe_open = {
            .model_path = model_path,
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .ssd_streaming_cache_experts = 2,
            .distributed = {
                .role = DS4_DISTRIBUTED_COORDINATOR,
                .layers = { .set = true, .start = 0, .end = 1, .has_output = false },
            },
        };
        assert(ds4_engine_open(&se, &pipe_open) == 0 && se != NULL);
        ds4_engine_close(se);
        se = NULL;

        ds4_engine_options single_open = {
            .model_path = model_path,
            .backend = DS4_BACKEND_METAL,
            .ssd_streaming = true,
            .ssd_streaming_cache_experts = 2,
        };
        assert(ds4_engine_open(&se, &single_open) != 0 && se == NULL);

        ds4_engine_options pipe_miss = pipe_open;
        pipe_miss.distributed.layers.end = 2;
        assert(ds4_engine_open(&se, &pipe_miss) != 0 && se == NULL);

        assert(unlink(slice_path) == 0);
    }
#endif
    unlink(model_path);
    puts("Ergo CLI tokenizer, rendered prompt, NUL rejection, pipeline slice streaming, and streamed reasoning passed");
    return 0;
}
