#include <stdio.h>
#include <string.h>

#include "ds4_spec_prefill.h"
#include "ds4.h"

static int failures;

static void ok(int cond, const char *what) {
    printf("%-66s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
}

#define IM_START   "<" "\x7c" "im_start" "\x7c" ">"
#define IM_END     "<" "\x7c" "im_end" "\x7c" ">"
#define ROLE(r)    IM_START r
#define RESP_OPEN  "<" "tool_response" ">"
#define RESP_CLOSE "</" "tool_response" ">"
#define THINK_OPEN "<" "think" ">"
#define HY4_ROLE(r) HY4_START r HY4_MIDDLE

static size_t oracle_source(const char *p, const char *open,
                            const char *assistant) {
    const char *s = strstr(p, open);
    const char *e = NULL;
    for (const char *q = p; (q = strstr(q, assistant)) != NULL; q++) e = q;
    if (!s || !e) return strlen(p);
    s += strlen(open);
    return e > s ? (size_t)(e - s) : strlen(p);
}

static size_t oracle_last_turn(const char *p, const char *open,
                               const char *assistant) {
    const char *e = NULL;
    for (const char *q = p; (q = strstr(q, assistant)) != NULL; q++) e = q;
    if (!e) return strlen(p);
    const char *s = NULL;
    for (const char *q = p; (q = strstr(q, open)) != NULL && q < e; q++) s = q;
    if (!s) return strlen(p);
    s += strlen(open);
    return e > s ? (size_t)(e - s) : strlen(p);
}

static const char *qwen_transcript(void) {
    static char buf[4096];
    snprintf(buf, sizeof buf,
             ROLE("system") "\n# Tools\n<tools>bash</tools>\n"
             "IMPORTANT: reply with a tool call.\n" IM_END "\n"
             ROLE("user") "\nPlease list the directory.\n" IM_END "\n"
             ROLE("assistant") "\n" THINK_OPEN "\nI should look.\n</" "think>\n"
             "<" "tool_call" ">\n<function=bash>\n"
             "<parameter=command>\nls\n</parameter>\n"
             "</function>\n</" "tool_call" ">\n" IM_END "\n"
             ROLE("user") "\n" RESP_OPEN "\nfile-a\nfile-b\n" RESP_CLOSE "\n"
             "</" "think>\n"
             ROLE("assistant") "\n" THINK_OPEN "\n");
    return buf;
}

static void test_qwen_span(void) {
    const char *t = qwen_transcript();
    const size_t want = oracle_source(t, ROLE("user"), ROLE("assistant"));

    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_QWEN, t) == want,
       "the Qwen gate measures the ChatML dynamic span");

    ok(ds4_spec_prefill_source_bytes(t) == want,
       "AUTO detects a ChatML prompt and agrees");

    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK, t) == strlen(t),
       "the DeepSeek gate would claim the whole Qwen prompt");

    ok(want > 0 && want < strlen(t),
       "the Qwen span is a real subrange, not the whole prompt");
}

static void test_qwen_eligible(void) {
    const char *t = qwen_transcript();
    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.syntax = DS4_SPEC_PREFILL_SYNTAX_QWEN;

    const size_t all = oracle_source(t, ROLE("user"), ROLE("assistant"));
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == all,
       "eligible bytes span every turn by default");

    o.last_message_only = true;
    const size_t last = oracle_last_turn(t, ROLE("user"), ROLE("assistant"));
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == last,
       "last_message_only measures only the final turn");
    ok(last > 0 && last < all,
       "the final tool turn is narrower than the whole conversation");

    o.last_message_only = false;
    o.protect_prefix_bytes = strlen(t) / 2;
    const size_t clamped = ds4_spec_prefill_eligible_bytes(&o, t);
    ok(clamped < all, "protect_prefix_bytes trims the measured span");

    o.protect_prefix_bytes = strlen(t) + 1;
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == 0,
       "a prefix past the end leaves nothing eligible");
}

static const char *hy4_transcript(void) {
    return HY4_ROLE("system") "# Tools\n\n<tools>\nbash\n</tools>\n\n"
           "For function call returns, you should first print "
           HY4_TOOL_CALLS_START "\n\nReply with a tool call."
           HY4_REASONING_MODE "reasoning_effort:high" HY4_END
           HY4_ROLE("user") "Please list the directory." HY4_END
           HY4_ROLE("assistant") HY4_THINK_START "I should look."
           HY4_THINK_END HY4_TOOL_CALLS_START HY4_TOOL_CALL_START "bash"
           HY4_ARG_KEY_START "command" HY4_ARG_KEY_END
           HY4_ARG_VALUE_START "ls" HY4_ARG_VALUE_END
           HY4_TOOL_CALL_END HY4_TOOL_CALLS_END HY4_END
           HY4_ROLE("tool") HY4_TOOL_RESPONSE_START "file-a\nfile-b\n"
           HY4_TOOL_RESPONSE_END HY4_END
           HY4_ROLE("assistant") HY4_THINK_START;
}

static void test_hy4_span(void) {
    const char *t = hy4_transcript();
    const size_t want = oracle_source(t, HY4_ROLE("user"), HY4_ROLE("assistant"));

    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_HY4, t) == want,
       "the HY4 gate measures the hy_start dynamic span");

    ok(ds4_spec_prefill_source_bytes(t) == want,
       "AUTO detects an HY4 prompt by its leading system turn and agrees");

    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK, t) == strlen(t),
       "the DeepSeek gate would claim the whole HY4 prompt");

    ok(want > 0 && want < strlen(t),
       "the HY4 span is a real subrange, not the whole prompt");

    const char *tool_first =
        HY4_ROLE("system") HY4_REASONING_MODE "reasoning_effort:high" HY4_END
        HY4_ROLE("tool") HY4_TOOL_RESPONSE_START "out"
        HY4_TOOL_RESPONSE_END HY4_END
        HY4_ROLE("user") "next" HY4_END
        HY4_ROLE("assistant") HY4_THINK_START;
    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_HY4, tool_first) ==
       oracle_source(tool_first, HY4_ROLE("tool"), HY4_ROLE("assistant")),
       "an HY4 tool turn opens the dynamic span when it comes first");
}

static void test_hy4_eligible(void) {
    const char *t = hy4_transcript();
    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.syntax = DS4_SPEC_PREFILL_SYNTAX_HY4;

    const size_t all = oracle_source(t, HY4_ROLE("user"), HY4_ROLE("assistant"));
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == all,
       "HY4 eligible bytes span every turn by default");

    o.last_message_only = true;
    const size_t last = oracle_last_turn(t, HY4_ROLE("tool"), HY4_ROLE("assistant"));
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == last,
       "HY4 last_message_only measures only the final tool turn");
    ok(last > 0 && last < all,
       "the final HY4 tool turn is narrower than the whole conversation");

    o.syntax = DS4_SPEC_PREFILL_SYNTAX_AUTO;
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == last,
       "AUTO resolves HY4 for eligible bytes too");
}

static void test_hy4_opensource_span(void) {
    const char *t =
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools"
        "<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"
        "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Please list.<｜hy_end:opensource｜>"
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>ok</think:opensource>"
        "<tool_calls:opensource><tool_call:opensource>bash"
        "<arg_key:opensource>command</arg_key:opensource>"
        "<arg_value:opensource>ls</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>"
        "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>"
        "<tool_response:opensource>a\n</tool_response:opensource><｜hy_end:opensource｜>"
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>";
    const size_t want = oracle_source(t,
        "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>",
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>");
    ok(ds4_spec_prefill_source_bytes_for_syntax(DS4_SPEC_PREFILL_SYNTAX_HY4, t) == want,
       "HY4 opensource gate measures the hy_start:opensource dynamic span");
    ok(ds4_spec_prefill_source_bytes(t) == want,
       "AUTO detects an HY4 opensource prompt and agrees");
    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.syntax = DS4_SPEC_PREFILL_SYNTAX_AUTO;
    o.last_message_only = true;
    const size_t last = oracle_last_turn(t,
        "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>",
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>");
    ok(ds4_spec_prefill_eligible_bytes(&o, t) == last,
       "HY4 opensource last_message_only measures only the final tool turn");
}

static void test_other_families_unchanged(void) {
    const char *ds =
        "<" "\xef\xbd\x9c" "begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence"
        "\xef\xbd\x9c" ">"
        "<" "\xef\xbd\x9c" "System" "\xef\xbd\x9c" ">tools\n"
        "<" "\xef\xbd\x9c" "User" "\xef\xbd\x9c" ">list the directory\n"
        "<" "\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c" ">"
        "<" "\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence"
        "\xef\xbd\x9c" ">";
    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK, ds) ==
       oracle_source(ds, "<" "\xef\xbd\x9c" "User" "\xef\xbd\x9c" ">",
                     "<" "\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c" ">"),
       "the DeepSeek gate is unchanged");

    const char *glm =
        "[gMASK]<sop><|system|>tools<|user|>list the directory"
        "<|assistant|>";
    ok(ds4_spec_prefill_source_bytes_for_syntax(
           DS4_SPEC_PREFILL_SYNTAX_GLM, glm) ==
       oracle_source(glm, "<|user|>", "<|assistant|>"),
       "the GLM gate is unchanged");

    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.protect_prefix_bytes = 3;
    ok(ds4_spec_prefill_eligible_bytes(&o, "plain prose prompt") ==
       strlen("plain prose prompt") - 3,
       "an unrecognized prompt keeps the whole-prompt fallback");
}

static void test_coding_units(void) {
    const char *focus = "Repair wanted and preserve its constants.";
    const char *text = "unrelated prose\n"
        "```c\nint unrelated(void) { return 4; }\n```\n"
        "```c\nint wanted(void) { /* } */ const char *s=\"{\"; return 7; }\n```\n"
        "Error: wanted returned 0, expected 7\n    at unit_test.c:9\n";
    ds4_spec_prefill_protected_range ranges[64];
    const char *block = strstr(text, "```c\nint wanted");
    const char *end = strstr(block+4, "```\n")+4;
    const size_t exact = (size_t)(end-block);
    size_t n = ds4_spec_prefill_coding_ranges(text, strlen(text), focus,
        strlen(focus), exact, ranges, 64);
    ok(n == 1 && ranges[0].start == (size_t)(block-text) &&
       ranges[0].end == (size_t)(end-text), "focused code block outranks irrelevant code; kept whole");
    n = ds4_spec_prefill_coding_ranges(text, strlen(text), focus,
        strlen(focus), 1024, ranges, 64);
    size_t used = 0;
    bool diagnostic = false;
    for (size_t i = 0; i < n; i++) {
        used += ranges[i].end-ranges[i].start;
        if (ranges[i].start == (size_t)(strstr(text, "Error:")-text))
            diagnostic = ranges[i].end == strlen(text);
    }
    ok(diagnostic && used <= 1024, "diagnostic and indented stack context survive within budget");
    n = ds4_spec_prefill_coding_ranges(block, exact, focus, strlen(focus),
        exact-1, ranges, 64);
    ok(n == 0, "oversized fenced unit is not truncated or replaced with raw fragment");
    const char *raw = "int wanted(void)\n{\n const char *s=\"}\"; /* { */\n"
                      " if (1) { return 7; }\n}\nint irrelevant(void){return 0;}\n";
    n = ds4_spec_prefill_coding_ranges(raw, strlen(raw), focus, strlen(focus),
        1024, ranges, 64);
    ok(n == 1 && ranges[0].start == 0 &&
       ranges[0].end == (size_t)(strstr(raw, "int irrelevant")-raw),
       "complete focused raw function handles multiline braces, strings, comments");
    const char *open = "```c\nint wanted(void){return 7;}\n";
    ok(ds4_spec_prefill_coding_ranges(open, strlen(open), focus, strlen(focus),
       1024, ranges, 64) == 0, "unclosed fence cannot leak a raw-code fragment");
    ok(ds4_spec_prefill_coding_ranges(raw, strlen(raw), focus, strlen(focus),
       1024, ranges, 0) == 0, "zero capacity produces no ranges");
    const char *multiline = "static unsigned long\nwanted(void)\n{\n return 7;\n}\n";
    n = ds4_spec_prefill_coding_ranges(multiline, strlen(multiline), focus,
        strlen(focus), 1024, ranges, 64);
    ok(n == 1 && ranges[0].start == 0 && ranges[0].end == strlen(multiline),
       "raw function protection includes a return type on its own line");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    test_qwen_span();
    test_qwen_eligible();
    test_hy4_span();
    test_hy4_eligible();
    test_hy4_opensource_span();
    test_other_families_unchanged();
    test_coding_units();
    printf("\n%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
