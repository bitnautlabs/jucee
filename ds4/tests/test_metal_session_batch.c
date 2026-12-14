#include "ds4_internal.h"

#define MAX_SESSION_COUNT (2 * DS4_TP_BATCH_MAX_ROWS)
#define MAX_DECODE_STEPS 64
#define DEFAULT_DECODE_STEPS 6
#define MIXED_SUFFIX_TOKENS 8
#define TEST_CTX 512

static const char *prompts[] = {
    "Write the integers from 1 to 80, separated by commas.",
    "Explain a binary search using one compact worked example.",
    "Give three concise reasons to test concurrent model sessions.",
    "Write a four-line description of merge sort.",
    "List five prime numbers and briefly define a prime number.",
    "Explain the difference between a stack and a queue in two sentences.",
    "Give a compact example of hexadecimal notation.",
    "Describe one invariant of a binary search tree.",
    "Convert 37 degrees Celsius to Fahrenheit and show the calculation.",
    "Explain why the Moon shows phases throughout a month.",
    "Translate 'good morning' into French, Spanish, and German.",
    "Name the colors of the visible spectrum in order of increasing wavelength.",
    "Write a short dialogue between a gardener and a curious child.",
    "Describe how to fold a square piece of paper into eight equal triangles.",
    "Give a simple example of conservation of momentum without using a car.",
    "Explain how to find the median of an even number of measurements.",
    "Explain how a hash table resolves collisions with linear probing.",
    "List the planets of the solar system in order from the Sun.",
    "Describe the water cycle in three concise sentences.",
    "Give a short example of dynamic programming using Fibonacci numbers.",
    "Explain the difference between a process and a thread in two sentences.",
    "Convert the binary number 101101 to decimal and show each step.",
    "Describe why ships made of steel are able to float on water.",
    "Write a two-sentence summary of how photosynthesis works.",
    "Explain what a deadlock is using a brief everyday analogy.",
    "List four common musical time signatures and explain 3/4 time.",
    "Describe the difference between latitude and longitude in two sentences.",
    "Give a brief worked example of finding the greatest common divisor.",
    "Explain why the sky looks blue during the day and red at sunset.",
    "Describe one use case for a priority queue in operating systems.",
    "Explain how a compass needle aligns with the magnetic field of Earth.",
    "Write a short checklist for verifying a backup before deleting old files.",
    "Explain how Dijkstra's algorithm selects its next vertex.",
    "List three properties of an equivalence relation in mathematics.",
    "Describe the difference between TCP and UDP in two sentences.",
    "Convert 255 from decimal to binary and hexadecimal.",
    "Explain why ice floats on liquid water using molecular density.",
    "Give a compact example of tail recursion using factorial.",
    "Describe how a bloom filter trades false positives for space.",
    "Name the four nucleotide bases found in DNA.",
    "Explain the difference between latency and throughput with an example.",
    "Write a three-line summary of how a compiler lexer works.",
    "Describe one advantage of B-trees for disk-backed indexes.",
    "Convert 90 degrees into radians as a simplified fraction of pi.",
    "Explain why seasons reverse between the northern and southern hemispheres.",
    "Give two reasons why version control commits should stay atomic.",
    "Describe how binary addition handles a carry bit.",
    "Explain the role of a mutex when two threads share a counter.",
    "List the first six powers of two starting from two to the zero.",
    "Describe how Newton's third law applies to a swimmer pushing off a wall.",
    "Explain what idempotence means for an HTTP PUT request.",
    "Give a short example of memoization on a grid path count.",
    "Describe the difference between compilation and interpretation.",
    "Explain how parity bits detect single-bit transmission errors.",
    "Name three layers of Earth's interior from surface to center.",
    "Describe why hash functions for tables differ from cryptographic hashes.",
    "Convert three quarters and two fifths to a common denominator.",
    "Explain how a ring buffer tracks empty versus full states.",
    "Describe the purpose of an operating system page table.",
    "Give one worked example of matrix multiplication on two-by-two matrices.",
    "Explain why sound travels faster in water than in air.",
    "Describe how topological sort orders a directed acyclic graph.",
    "List three HTTP status code classes and what each class indicates.",
    "Explain the difference between big-endian and little-endian byte order.",
    "Give a compact example of De Morgan's laws in boolean logic.",
    "Describe how red-black trees bound worst-case search depth.",
    "Explain why tides occur twice a day on most coastlines.",
    "Convert 1.5 kilometers into meters and centimeters.",
    "Describe how copy-on-write avoids duplicating unchanged memory pages.",
    "Explain the difference between precision and recall in classification.",
    "Give a brief example of Euler's formula on a cube's vertices and faces.",
    "Describe how sliding window protocols control network flow.",
    "Explain why catalysts speed up chemical reactions without being consumed.",
    "List the five stages of a classic RISC instruction pipeline.",
    "Describe how Huffman coding assigns shorter bit strings to frequent symbols.",
    "Explain what associative cache mapping solves compared to direct mapping.",
    "Convert the octal number 755 into binary permission bits.",
    "Describe how two's complement represents negative integers.",
    "Explain why geostationary satellites orbit above the equator.",
    "Give one example of an amortized constant-time data structure operation.",
    "Describe the difference between synchronous and asynchronous I/O.",
    "Explain how checksums and CRCs differ in error detection strength.",
    "Name four noble gases in order of atomic number.",
    "Describe how an LRU cache evicts entries in constant time.",
    "Explain why transformers scale quadratically with sequence length in full attention.",
    "Give a short worked example of modular arithmetic mod 7.",
    "Describe how DNS resolves a domain name through authoritative servers.",
    "Explain the difference between stack allocation and heap allocation.",
    "Convert 45 minutes into seconds and into a fraction of an hour.",
    "Describe how double buffering prevents visual tearing in graphics.",
    "Explain why prime moduli help reduce clustering in modular hashing.",
    "Give a two-sentence overview of how TLS establishes a shared session key.",
    "Describe how union-find uses path compression to flatten trees.",
    "Explain the difference between cold cache misses and capacity misses.",
    "List three standard metric prefixes larger than kilo in ascending order.",
    "Describe how monotonic clocks differ from wall-clock time.",
};
_Static_assert(sizeof(prompts) / sizeof(prompts[0]) >= MAX_SESSION_COUNT,
               "prompts must cover MAX_SESSION_COUNT");

static float observed_max_abs;
static bool compare_argmax_only;
static bool require_rows;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static void fail(const char *what, int session, int step) {
    fprintf(stderr, "FAIL: %s session=%d step=%d\n", what, session, step);
    exit(1);
}

static ds4_tp_transport tp_transport_from_env(void) {
    const char *value = getenv("DS4_TEST_TP_TRANSPORT");
    if (!value || !value[0] || strcmp(value, "auto") == 0) {
        return DS4_TP_TRANSPORT_AUTO;
    }
    if (strcmp(value, "tcp") == 0) return DS4_TP_TRANSPORT_TCP;
    if (strcmp(value, "rdma") == 0) return DS4_TP_TRANSPORT_RDMA;
    fprintf(stderr, "FAIL: invalid DS4_TEST_TP_TRANSPORT=%s\n", value);
    exit(1);
}

static int tp_port_from_env(void) {
    const char *value = getenv("DS4_TEST_TP_PORT");
    if (!value || !value[0]) return 19452;
    char *end = NULL;
    long port = strtol(value, &end, 10);
    if (end == value || *end != '\0' || port < 1 || port > 65535) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_TP_PORT=%s\n", value);
        exit(1);
    }
    return (int)port;
}

static uint32_t tp_world_from_env(void) {
    const char *value = getenv("DS4_TEST_TP_WORLD");
    if (!value || !value[0]) return 0;
    char *end = NULL;
    long world = strtol(value, &end, 10);
    if (end == value || *end != '\0' || world < 2 || world > 8) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_TP_WORLD=%s\n", value);
        exit(1);
    }
    return (uint32_t)world;
}

typedef enum {
    TP_BATCH_DEFAULT,
    TP_BATCH_STAGED,
    TP_BATCH_STAGED_VETO,
    TP_BATCH_STAGED_OPT_IN_VETO,
    TP_BATCH_V41_GATE,
    TP_BATCH_V41_GATE_VETO,
    TP_BATCH_QWEN_NARROW_VETO,
    TP_BATCH_WIDE,
    TP_BATCH_WIDE_ENV_VETO,
    TP_BATCH_WIDE_SCRATCH_VETO,
    TP_BATCH_GLM_WIDE,
    TP_BATCH_GLM_WIDE_PROFILE_VETO,
    TP_BATCH_GLM_WIDE_MEMBERS,
    TP_BATCH_GLM_WIDE_SHARED,
    TP_BATCH_GLM_WIDE_SHARED_VETO,
} tp_batch_case;

static tp_batch_case tp_batch_case_from_env(const char **mode) {
    static const struct { const char *name; tp_batch_case kind; } cases[] = {
        {"1", TP_BATCH_STAGED},
        {"refuse", TP_BATCH_STAGED_VETO},
        {"staging-refuse", TP_BATCH_STAGED_OPT_IN_VETO},
        {"v41-gate", TP_BATCH_V41_GATE},
        {"v41-gate-refuse", TP_BATCH_V41_GATE_VETO},
        {"qwen-narrow-refuse", TP_BATCH_QWEN_NARROW_VETO},
        {"wide", TP_BATCH_WIDE},
        {"wide-refuse", TP_BATCH_WIDE_ENV_VETO},
        {"wide-scratch", TP_BATCH_WIDE_SCRATCH_VETO},
        {"glm-wide", TP_BATCH_GLM_WIDE},
        {"glm-wide-refuse", TP_BATCH_GLM_WIDE_PROFILE_VETO},
        {"glm-wide-members", TP_BATCH_GLM_WIDE_MEMBERS},
        {"glm-wide-shared", TP_BATCH_GLM_WIDE_SHARED},
        {"glm-wide-shared-refuse", TP_BATCH_GLM_WIDE_SHARED_VETO},
    };
    const char *value = getenv("DS4_TEST_TP_GROUPS");
    if (!value || !value[0]) return TP_BATCH_DEFAULT;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (strcmp(value, cases[i].name) != 0) continue;
        *mode = cases[i].name;
        return cases[i].kind;
    }
    fprintf(stderr, "FAIL: invalid DS4_TEST_TP_GROUPS=%s\n", value);
    exit(1);
}

static void tp_fixture_result(uint32_t rank, uint32_t world, const char *mode) {
    fprintf(stderr, "DS4_TP_FIXTURE_RESULT_V1 rank=%u world=%u mode=%s rc=0\n", rank, world, mode);
}

static int session_count_from_env(void) {
    const char *value = getenv("DS4_TEST_SESSION_COUNT");
    if (!value || !value[0]) return 2;
    char *end = NULL;
    long count = strtol(value, &end, 10);
    if (end == value || *end != '\0' || count < 2 ||
        count > MAX_SESSION_COUNT) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_SESSION_COUNT=%s\n", value);
        exit(1);
    }
    return (int)count;
}

static int decode_steps_from_env(void) {
    const char *value = getenv("DS4_TEST_DECODE_STEPS");
    if (!value || !value[0]) return DEFAULT_DECODE_STEPS;
    char *end = NULL;
    long steps = strtol(value, &end, 10);
    if (end == value || *end != '\0' || steps < 1 ||
        steps > MAX_DECODE_STEPS) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_DECODE_STEPS=%s\n", value);
        exit(1);
    }
    return (int)steps;
}

static unsigned disconnect_delay_ms_from_env(void) {
    const char *value = getenv("DS4_TEST_TP_DISCONNECT_DELAY_MS");
    if (!value || !value[0]) return 1000;
    char *end = NULL;
    unsigned long delay = strtoul(value, &end, 10);
    if (end == value || *end != '\0' || delay > 60000) {
        fprintf(stderr,
                "FAIL: invalid DS4_TEST_TP_DISCONNECT_DELAY_MS=%s\n",
                value);
        exit(1);
    }
    return (unsigned)delay;
}

static uint32_t context_size_from_env(void) {
    const char *value = getenv("DS4_TEST_CONTEXT_SIZE");
    if (!value || !value[0]) return TEST_CTX;
    char *end = NULL;
    unsigned long size = strtoul(value, &end, 10);
    if (end == value || *end != '\0' || size < 16 || size > UINT32_MAX) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_CONTEXT_SIZE=%s\n", value);
        exit(1);
    }
    return (uint32_t)size;
}

static char *read_prompt_file(const char *path) {
    if (!path || !path[0]) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp || fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "FAIL: cannot open prompt file %s\n", path);
        exit(1);
    }
    long size = ftell(fp);
    if (size < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "FAIL: cannot size prompt file %s\n", path);
        exit(1);
    }
    char *text = malloc((size_t)size + 1u);
    if (!text || fread(text, 1, (size_t)size, fp) != (size_t)size) {
        fprintf(stderr, "FAIL: cannot read prompt file %s\n", path);
        exit(1);
    }
    fclose(fp);
    text[size] = '\0';
    return text;
}

static float logit_tolerance_from_env(void) {
    const char *value = getenv("DS4_TEST_LOGIT_TOLERANCE");
    if (!value || !value[0]) return 0.0f;
    char *end = NULL;
    float tolerance = strtof(value, &end);
    if (end == value || *end != '\0' || !isfinite(tolerance) || tolerance < 0.0f) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_LOGIT_TOLERANCE=%s\n", value);
        exit(1);
    }
    return tolerance;
}

static float steering_scale_from_env(const char *name, float fallback) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    float scale = strtof(value, &end);
    if (end == value || *end != '\0' || !isfinite(scale) ||
        scale < -100.0f || scale > 100.0f) {
        fprintf(stderr, "FAIL: invalid %s=%s\n", name, value);
        exit(1);
    }
    return scale;
}

static void archive_logits(ds4_session *session, float *dst, int vocab,
                           int session_id, int step) {
    if (ds4_session_copy_logits(session, dst, vocab) != vocab) {
        fail("copy logits", session_id, step);
    }
}

static void compare_logits(ds4_session *session, const float *expected,
                           float *actual, int vocab, int expected_argmax,
                           float tolerance, int session_id, int step) {
    archive_logits(session, actual, vocab, session_id, step);
    float max_abs = 0.0f;
    int different = 0;
    int low_different = 0;
    int high_different = 0;
    for (int i = 0; i < vocab; i++) {
        uint32_t actual_bits, expected_bits;
        memcpy(&actual_bits, &actual[i], sizeof(actual_bits));
        memcpy(&expected_bits, &expected[i], sizeof(expected_bits));
        if ((actual_bits & 0x7f800000u) == 0x7f800000u ||
            (expected_bits & 0x7f800000u) == 0x7f800000u)
            fail("nonfinite logits", session_id, step);
        if (memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
            different++;
            if (i < vocab / 2) low_different++;
            else high_different++;
        }
        float d = fabsf(actual[i] - expected[i]);
        if (d > max_abs) max_abs = d;
    }
    int actual_argmax = ds4_session_argmax(session);
    if (max_abs > observed_max_abs) observed_max_abs = max_abs;
    const bool logits_mismatch = require_rows ? different != 0 :
        !compare_argmax_only && max_abs > tolerance;
    if (logits_mismatch || actual_argmax != expected_argmax) {
        fprintf(stderr,
                "FAIL: logits mismatch session=%d step=%d expected_top=%d "
                "actual_top=%d differing=%d low=%d high=%d max_abs=%g tolerance=%g\n",
                session_id, step, expected_argmax, actual_argmax,
                different, low_different, high_different, max_abs, tolerance);
        exit(1);
    }
}

static void check_mixed_shapes(ds4_engine *engine, uint32_t ctx) {
    const int vocab = ds4_engine_vocab_size(engine);
    const size_t bytes = (size_t)vocab * sizeof(float);
    ds4_session *base = NULL, *control = NULL, *sessions[8] = {0};
    ds4_session_snapshot snapshot = {0};
    ds4_tokens text = {0}, prompt = {0};
    char error[256] = {0};
    float *expected = malloc(8u * 5u * bytes), *actual = malloc(bytes);
    if (!expected || !actual) fail("mixed shape allocation", -1, -1);
    ds4_tokenize_text(engine, " The programmer checked every boundary and preserved the original data.", &text);
    if (text.len == 0) fail("mixed shape tokenization", -1, -1);
    for (uint32_t i = 0; i < ctx; i++) ds4_tokens_push(&prompt, text.v[i % (uint32_t)text.len]);
    if (ds4_session_create(&base, engine, ctx) || ds4_session_create(&control, engine, ctx))
        fail("mixed shape controls", -1, -1);
    for (int i = 0; i < 8; i++)
        if (ds4_session_create(&sessions[i], engine, ctx)) fail("mixed shape session", i, -1);
    const int starts[] = {127, 128, 1023, 16383, 32767, 65535};
    for (size_t b = 0; b < sizeof(starts) / sizeof(*starts); b++) {
        const int start = starts[b];
        if ((uint32_t)(start + 16) >= ctx) continue;
        prompt.len = start;
        if (ds4_session_sync(base, &prompt, error, sizeof(error)) ||
            ds4_session_save_snapshot(base, &snapshot, error, sizeof(error)))
            fail("mixed shape base", -1, start);
        for (int prefix = 1; prefix <= 7; prefix++) {
            const int count = 8 - prefix;
            int tokens[8][5];
            for (int i = 0; i <= count; i++) {
                if (ds4_session_load_snapshot(control, &snapshot, error, sizeof(error)) ||
                    ds4_session_load_snapshot(sessions[i], &snapshot, error, sizeof(error)))
                    fail("mixed shape restore", i, start);
                tokens[i][0] = prompt.v[start + i];
                const int n = i == 0 ? prefix : 1;
                for (int j = 0; j < n; j++)
                    if (ds4_session_eval(control, i == 0 ? prompt.v[start + j] : tokens[i][0],
                                          error, sizeof(error))) fail("mixed scalar", i, j);
                for (int step = 0; step < 5; step++) {
                    archive_logits(control, expected + (i * 5u + step) * (size_t)vocab,
                                   vocab, i, step);
                    if (step < 4) {
                        tokens[i][step + 1] = prompt.v[start + prefix + i + step];
                        if (ds4_session_eval(control, tokens[i][step + 1], error, sizeof(error)))
                            fail("mixed scalar followup", i, step);
                    }
                }
            }
            ds4_decode_item items[8];
            for (int i = 0; i < count; i++) items[i] = (ds4_decode_item){sessions[i + 1], tokens[i + 1][0]};
            prompt.len = start + prefix;
            const int saved_token = items[0].token;
            items[0].token = vocab;
            if (!ds4_sessions_eval_batch_with_prefill(items, count, sessions[0], &prompt,
                                                       error, sizeof(error)))
                fail("mixed invalid token accepted", -1, prefix);
            for (int i = 0; i <= count; i++)
                if (ds4_session_pos(sessions[i]) != start) fail("mixed invalid input advanced", i, prefix);
            items[0].token = saved_token;
            const double serial_begin = now_seconds();
            if (ds4_session_sync(sessions[0], &prompt, error, sizeof(error)) ||
                ds4_sessions_eval_batch(items, count, error, sizeof(error)))
                fail("mixed serialized baseline", -1, prefix);
            const double serial_seconds = now_seconds() - serial_begin;
            for (int i = 0; i <= count; i++)
                if (ds4_session_load_snapshot(sessions[i], &snapshot, error, sizeof(error)))
                    fail("mixed timed baseline restore", i, prefix);
            const double begin = now_seconds();
            if (ds4_sessions_eval_batch_with_prefill(items, count, sessions[0], &prompt,
                                                      error, sizeof(error))) {
                fprintf(stderr, "%s\n", error);
                fail("mixed shape execute", -1, prefix);
            }
            const double elapsed = now_seconds() - begin;
            for (int step = 0; step < 5; step++) {
                for (int i = 0; i <= count; i++) {
                    const float *row = expected + (i * 5u + step) * (size_t)vocab;
                    int top = 0;
                    for (int v = 1; v < vocab; v++) if (row[v] > row[top]) top = v;
                    compare_logits(sessions[i], row, actual, vocab, top, 0.0002f, i, step);
                    if (ds4_session_pos(sessions[i]) != start + (i == 0 ? prefix : 1) + step)
                        fail("mixed shape position", i, step);
                }
                if (step == 4) break;
                for (int i = 0; i <= count; i++)
                    items[i] = (ds4_decode_item){sessions[i], tokens[i][step + 1]};
                if (ds4_sessions_eval_batch(items, count + 1, error, sizeof(error)))
                    fail("mixed shape next batch", -1, step);
            }
            fprintf(stderr, "mixed shape PASS start=%d prefix=%d decode=%d seconds=%.6f serial=%.6f\n",
                    start, prefix, count, elapsed, serial_seconds);
        }
    }
    ds4_session_snapshot_free(&snapshot);
    for (int i = 0; i < 8; i++) ds4_session_free(sessions[i]);
    ds4_session_free(base); ds4_session_free(control);
    ds4_tokens_free(&text); ds4_tokens_free(&prompt);
    free(expected); free(actual);
    fprintf(stderr, "V4.1 mixed shapes PASS full_logits_max_abs=%g\n", observed_max_abs);
}

typedef struct {
    ds4_session *decode;
    float *logits;
    int position, vocab;
    bool decode_committed;
} mixed_checkpoint;

static void check_mixed_checkpoint(void *ud, const char *event, int current, int total) {
    mixed_checkpoint *check = ud;
    if (strcmp(event, "prefill_chunk") || current != total) return;
    if (ds4_session_pos(check->decode) == check->position &&
        ds4_session_copy_logits(check->decode, check->logits, check->vocab) == check->vocab)
        check->decode_committed = true;
}

static void check_headless_batch(ds4_engine *engine) {
    const int vocab = ds4_engine_vocab_size(engine);
    const uint32_t last_layer = (uint32_t)ds4_engine_layer_count(engine) - 1u;
    const size_t bytes = (size_t)vocab * sizeof(float);
    float *previous = malloc(bytes), *expected = malloc(bytes), *actual = malloc(bytes);
    ds4_session *sessions[4] = {0};
    char err[256] = "";
    int tokens[] = {17, 23, 31, 43, 53, 61};
    ds4_tokens prompt = {.v = tokens, .len = 2};
    if (!previous || !expected || !actual) fail("headless batch allocation", -1, -1);
    for (int i = 0; i < 4; i++) {
        if (ds4_session_create(&sessions[i], engine, TEST_CTX) ||
            ds4_session_sync(sessions[i], &prompt, err, sizeof(err)))
            fail("headless batch base", i, -1);
    }
    ds4_decode_item items[2] = {{.session = sessions[0]}, {.session = sessions[1]}};
    for (int phase = 0; phase < 2; phase++) {
        const uint32_t pos = phase ? 4u : 2u;
        archive_logits(sessions[0], previous, vocab, 0, phase);
        for (int i = 0; i < 4; i++) {
            if (ds4_session_eval_layer_slice(sessions[i], tokens + pos, 1u, pos, 0, last_layer,
                                             NULL, NULL, false, NULL, err, sizeof(err)) ||
                !ds4_session_checkpoint_valid(sessions[i]) ||
                ds4_session_copy_logits(sessions[i], actual, vocab) != 0)
                fail("headless batch input", i, phase);
        }
        items[0].token = tokens[pos + 1u];
        items[1].token = items[0].token + 1;
        int rc;
        if (phase) {
            prompt.len = (int)pos + 2;
            mixed_checkpoint check = {
                .decode = sessions[1], .logits = actual, .position = prompt.len, .vocab = vocab,
            };
            ds4_session_set_progress(sessions[0], check_mixed_checkpoint, &check);
            rc = ds4_sessions_eval_batch_with_prefill(&items[1], 1, sessions[0], &prompt, err, sizeof(err));
            ds4_session_set_progress(sessions[0], NULL, NULL);
            if (rc == 0 && !check.decode_committed)
                fail("mixed prefill completed before native decode publication", 1, phase);
        } else {
            rc = ds4_sessions_eval_batch_rows(items, 2, err, sizeof(err));
        }
        if (rc != 0) {
            fprintf(stderr, "%s\n", err);
            fail("headless batch execution", -1, phase);
        }
        for (int i = 0; i < 2; i++) {
            ds4_session *control = sessions[i + 2];
            if (ds4_session_eval(control, items[i].token, err, sizeof(err)))
                fail("headless batch scalar reference", i, phase);
            archive_logits(control, expected, vocab, i, phase);
            compare_logits(sessions[i], expected, actual, vocab, ds4_session_argmax(control),
                           0.0002f, i, phase);
            if (ds4_session_pos(sessions[i]) != (int)pos + 2 || memcmp(previous, actual, bytes) == 0)
                fail("headless batch returned the previous frontier's logits", i, phase);
        }
    }
    for (int i = 0; i < 4; i++) ds4_session_free(sessions[i]);
    free(previous);
    free(expected);
    free(actual);
    fprintf(stderr, "V4.1 headless native batch PASS decode and mixed sessions have their own fresh logits\n");
}

static void check_batch_isolation(ds4_engine *engine, int count, int steps,
                                  uint32_t ctx, const char *prompt_text) {
    const int vocab = ds4_engine_vocab_size(engine);
    const size_t bytes = (size_t)vocab * sizeof(float);
    float *expected = malloc((size_t)(steps + 3) * bytes);
    float *actual = malloc(bytes);
    float *unchanged = malloc(bytes);
    int target[MAX_DECODE_STEPS + 1];
    int top[MAX_DECODE_STEPS + 3];
    double seconds[2] = {0};
    if (!expected || !actual || !unchanged) fail("isolation allocation", -1, -1);
    compare_argmax_only = false;
    for (int phase = 0; phase < 2; phase++) {
        ds4_session *sessions[MAX_SESSION_COUNT] = {0};
        ds4_tokens transcript = {0};
        char error[256] = {0};
        for (int i = 0; i < count; i++) {
            ds4_tokens prompt = {0};
            const char *text = i ? prompts[(i + phase * 3) % 8] :
                                    (prompt_text ? prompt_text : prompts[0]);
            ds4_encode_chat_prompt(engine, NULL, text, DS4_THINK_NONE, &prompt);
            if (i == 0) ds4_tokens_copy(&transcript, &prompt);
            if (ds4_session_create(&sessions[i], engine, ctx) != 0 ||
                ds4_session_sync(sessions[i], &prompt, error, sizeof(error)) != 0) {
                fprintf(stderr, "isolation prefill failed: %s\n", error);
                fail("isolation prefill", i, phase);
            }
            ds4_tokens_free(&prompt);
        }
        archive_logits(sessions[0], actual, vocab, 0, -1);
        const int before = ds4_session_pos(sessions[0]);
        const int next = ds4_session_argmax(sessions[0]);
        ds4_decode_item invalid[2] = {{.session = sessions[0], .token = next},
                                     {.session = sessions[0], .token = next}};
        if (!ds4_sessions_eval_batch(NULL, 0, error, sizeof(error)) ||
            !ds4_sessions_eval_batch(invalid, 2, error, sizeof(error)))
            fail("isolation invalid batch accepted", phase, -1);
        invalid[1].session = sessions[1];
        invalid[1].token = vocab;
        if (!ds4_sessions_eval_batch(invalid, 2, error, sizeof(error)) ||
            ds4_session_pos(sessions[0]) != before)
            fail("isolation invalid batch advanced", phase, -1);
        compare_logits(sessions[0], actual, unchanged, vocab, next, 0, 0, -1);
        error[0] = '\0';
        for (int step = 0; step <= steps + 2; step++) {
            float *reference = expected + (size_t)step * vocab;
            if (!phase) {
                archive_logits(sessions[0], reference, vocab, 0, step);
                top[step] = ds4_session_argmax(sessions[0]);
            } else compare_logits(sessions[0], reference, actual, vocab, top[step], 0, 0, step);
            if (step == steps + 2) break;
            ds4_decode_item items[MAX_SESSION_COUNT];
            if (step < steps) {
                if (!phase) target[step] = ds4_session_argmax(sessions[0]);
                for (int row = 0; row < count; row++) {
                    const int i = (row + step + phase) % count;
                    items[row] = (ds4_decode_item){.session = sessions[i],
                        .token = i ? ds4_session_argmax(sessions[i]) : target[step]};
                }
                const double begin = now_seconds();
                if (ds4_sessions_eval_batch(items, count, error, sizeof(error)) != 0)
                    fail("isolation batch", phase, step);
                seconds[phase] += now_seconds() - begin;
                ds4_tokens_push(&transcript, target[step]);
            } else if (step == steps) {
                ds4_tokenize_text(engine, "\nGive a brief verification of the result.", &transcript);
                for (int i = 1; i < count; i++)
                    items[i - 1] = (ds4_decode_item){.session = sessions[i],
                        .token = ds4_session_argmax(sessions[i])};
                const int rc = phase ? ds4_session_sync(sessions[0], &transcript, error, sizeof(error)) :
                    ds4_sessions_eval_batch_with_prefill(items, count - 1, sessions[0],
                                                         &transcript, error, sizeof(error));
                if (rc != 0) fail("isolation mixed prefill", phase, step);
            } else {
                if (!phase) target[steps] = ds4_session_argmax(sessions[0]);
                if (ds4_session_eval(sessions[0], target[steps], error, sizeof(error)) != 0)
                    fail("isolation resumed serial decode", phase, step);
                ds4_tokens_push(&transcript, target[steps]);
            }
            if (ds4_session_pos(sessions[0]) != transcript.len)
                fail("isolation checkpoint", phase, step);
        }
        for (int i = 0; i < count; i++) ds4_session_free(sessions[i]);
        ds4_tokens_free(&transcript);
    }
    free(unchanged);
    free(actual);
    free(expected);
    fprintf(stderr, "test_metal_session_batch ISOLATION PASS sessions=%d steps=%d "
                    "full_logits=exact rotated_rows changed_companions mixed_prefill resumed_decode\n",
            count, steps);
    fprintf(stderr, "isolation decode aggregate_tps=%.3f/%.3f tokens_per_phase=%d\n",
            (double)count * steps / seconds[0], (double)count * steps / seconds[1], count * steps);
}

static void check_checkpoint_unchanged(ds4_session *session,
                                       const ds4_tokens *prompt, int row) {
    const ds4_tokens *checkpoint = ds4_session_tokens(session);
    if (!ds4_session_checkpoint_valid(session) || checkpoint->len != prompt->len ||
        !ds4_tokens_starts_with(checkpoint, prompt)) {
        fail("TP group preflight changed the checkpoint", row, -1);
    }
}

int main(void) {
    const char *model = getenv("DS4_TEST_MODEL");
    if (!model || !model[0]) {
        fprintf(stderr, "FAIL: DS4_TEST_MODEL is not set\n");
        return 1;
    }
    setenv("DS4_METAL_SESSION_BATCH_LOG", "1", 1);
    const char *fixture_mode = NULL;
    const tp_batch_case tp_case = tp_batch_case_from_env(&fixture_mode);
    const bool tp_groups = tp_case != TP_BATCH_DEFAULT;
    const bool tp_qwen_narrow_veto = tp_case == TP_BATCH_QWEN_NARROW_VETO;
    const bool tp_wide_env_veto = tp_case == TP_BATCH_WIDE_ENV_VETO;
    const bool tp_wide_scratch_veto = tp_case == TP_BATCH_WIDE_SCRATCH_VETO;
    const bool tp_staging_veto = tp_case == TP_BATCH_STAGED_OPT_IN_VETO;
    const bool tp_v41_gate_veto = tp_case == TP_BATCH_V41_GATE_VETO;
    const bool tp_v41_gate = tp_case == TP_BATCH_V41_GATE || tp_v41_gate_veto;
    const bool tp_glm_profile_veto = tp_case == TP_BATCH_GLM_WIDE_PROFILE_VETO;
    const bool tp_glm_members = tp_case == TP_BATCH_GLM_WIDE_MEMBERS;
    const bool tp_glm_shared_veto = tp_case == TP_BATCH_GLM_WIDE_SHARED_VETO;
    const bool tp_glm_shared = tp_case == TP_BATCH_GLM_WIDE_SHARED || tp_glm_shared_veto;
    const bool tp_glm_wide = tp_case == TP_BATCH_GLM_WIDE || tp_glm_profile_veto ||
        tp_glm_members || tp_glm_shared;
    const bool tp_qwen_wide = tp_case == TP_BATCH_WIDE || tp_wide_env_veto || tp_wide_scratch_veto;
    const bool tp_wide = tp_qwen_wide || tp_glm_wide;
    const bool tp_scalar_after_veto = tp_case == TP_BATCH_STAGED_VETO ||
        tp_staging_veto || tp_wide_env_veto || tp_glm_profile_veto ||
        tp_v41_gate_veto || tp_glm_shared_veto || tp_qwen_narrow_veto;
    const bool tp_expect_veto = tp_scalar_after_veto || tp_wide_scratch_veto;
    const bool tp_staged_width = tp_v41_gate || tp_staging_veto;
    const int session_count = tp_qwen_narrow_veto ? 2 : tp_staged_width ?
        (getenv("DS4_TEST_SESSION_COUNT") ? session_count_from_env() : DS4_TP_BATCH_MAX_ROWS + 1) :
        tp_qwen_wide ? (int)DS4_SESSION_BATCH_ROWS :
        tp_groups ? MAX_SESSION_COUNT : session_count_from_env();
    if (tp_staged_width && session_count <= DS4_TP_BATCH_MAX_ROWS)
        fail("TP test requires a staged width (> DS4_TP_BATCH_MAX_ROWS)", -1, -1);
    const char *strict = getenv("DS4_TEST_REQUIRE_ROWS");
    require_rows = strict && strcmp(strict, "1") == 0;
    const int decode_steps = decode_steps_from_env();
    const uint32_t context_size = context_size_from_env();
    const float logit_tolerance = require_rows ? 0.0f : logit_tolerance_from_env();
    const bool skip_mixed = !tp_qwen_narrow_veto && (tp_groups || getenv("DS4_TEST_SKIP_MIXED") != NULL);
    const int mixed_suffix_tokens = skip_mixed ? 0 : tp_qwen_narrow_veto ? 1 : MIXED_SUFFIX_TOKENS;
    const bool live_controls = getenv("DS4_TEST_LIVE_CONTROLS") != NULL;
    if (require_rows && getenv("DS4_TEST_PROMPT_FILE"))
        fail("native rows require distinct prompts", -1, -1);
    char *prompt_file_text = read_prompt_file(getenv("DS4_TEST_PROMPT_FILE"));
    const char *argmax_only = getenv("DS4_TEST_ARGMAX_ONLY");
    compare_argmax_only = !require_rows && !tp_glm_profile_veto && !tp_v41_gate &&
        !tp_glm_members && !tp_glm_shared && !tp_staging_veto && !tp_qwen_narrow_veto &&
        argmax_only && strcmp(argmax_only, "0") != 0;

    const char *tp_mode = getenv("DS4_TEST_TP_MODE");
    const bool tp_leader = tp_mode && strcmp(tp_mode, "leader") == 0;
    const bool tp_worker = tp_mode && strcmp(tp_mode, "worker") == 0;
    if (tp_mode && tp_mode[0] && !tp_leader && !tp_worker) {
        fprintf(stderr, "FAIL: invalid DS4_TEST_TP_MODE=%s\n", tp_mode);
        return 1;
    }
    const bool tp_disconnect = tp_leader && getenv("DS4_TEST_TP_DISCONNECT");
    if (tp_groups &&
        ((!tp_leader && !tp_worker) ||
         (tp_case == TP_BATCH_STAGED_VETO && !tp_leader) ||
         (tp_expect_veto && tp_disconnect) ||
         getenv("DS4_TEST_BATCH_ISOLATION") || getenv("DS4_TEST_MIXED_SHAPES"))) {
        fail("TP batch oracle requires a compatible leader/worker mode", -1, -1);
    }
    if ((tp_groups || tp_disconnect) && setenv("DS4_TP_DECODE_LEADER", "0", 1) != 0)
        fail("configure mirrored TP decode", -1, -1);
    if (tp_groups &&
        ((tp_qwen_wide && setenv("DS4_QWEN4_BATCH_WIDE16", "1", 1) != 0) ||
         setenv("DS4_METAL_V41_SESSION_BATCH", "1", 1) != 0 ||
         ((tp_leader || tp_wide || tp_staged_width || tp_qwen_narrow_veto) &&
          setenv("DS4_METAL_TP_SESSION_BATCH", tp_worker && tp_wide_env_veto ? "0" : "1", 1) != 0))) {
        fail("configure mirrored TP native decode", -1, -1);
    }
    if (tp_groups && tp_worker &&
        setenv("DS4_METAL_SESSION_BATCH_GROUPS",
               tp_staging_veto || tp_glm_members || tp_glm_shared || tp_qwen_narrow_veto ? "0" : "1", 1) != 0) {
        fail("configure worker TP staging opt-in", -1, -1);
    }
    if (tp_qwen_narrow_veto &&
        (setenv("DS4_QWEN4_BATCH_WIDE16", "0", 1) != 0 ||
         setenv("DS4_QWEN4_SESSION_BATCH", "1", 1) != 0 ||
         unsetenv("DS4_TP_BIG_GATE_ROWS") != 0 ||
         unsetenv("DS4_GLM_TP_BIG_GATE_ROWS") != 0)) {
        fail("configure the Qwen narrow admission contract", -1, -1);
    }
    if (tp_v41_gate &&
        (unsetenv("DS4_TP_BIG_GATE_ROWS") != 0 ||
         unsetenv("DS4_GLM_TP_BIG_GATE_ROWS") != 0 ||
         unsetenv("DS4_METAL_DISABLE_V41_SESSION_BATCH") != 0 ||
         (tp_worker && tp_v41_gate_veto && setenv("DS4_TP_BIG_GATE_ROWS", "1", 1) != 0))) {
        fail("configure V4.1 staged gate contract", -1, -1);
    }
    if (tp_glm_wide &&
        (setenv("DS4_GLM_TP_KDA_SPLIT", "0", 1) != 0 ||
         unsetenv("DS4_GLM53_DISABLE_INDEXED_PREFILL") != 0 ||
         unsetenv("DS4_EXPERT_PROFILE") != 0 || unsetenv("DS4_EXPERT_HOTLIST") != 0)) {
        fail("configure the mirrored GLM graph for the wide TP oracle", -1, -1);
    }
    if (tp_glm_shared &&
        (setenv("DS4_GLM_TP_HEAD_SPLIT_MIN", "16", 1) != 0 ||
         setenv("DS4_GLM_TP_ROW_SPLIT", "0", 1) != 0 ||
         unsetenv("DS4_GLM_TP_REPLICATED_SHARED") != 0 ||
         setenv("DS4_GLM_TP_PREFILL_SHARED_SLICE", tp_worker && tp_glm_shared_veto ? "0" : "1", 1) != 0)) {
        fail("configure the GLM shared expert reduction contract", -1, -1);
    }
    const char *tp_vocab_test = getenv("DS4_TEST_TP_SKEWED_VOCAB");
    const bool skewed_vocab = tp_vocab_test && strcmp(tp_vocab_test, "1") == 0;
    if (skewed_vocab) {
        fixture_mode = "skewed-vocab";
        if ((!tp_leader && !tp_worker) ||
            (tp_leader && (!require_rows || session_count <= 8 || live_controls)))
            fail("skewed vocabulary test requires TP and strict wide rows without live controls", -1, -1);
        if (setenv("DS4_TP_DENSE_SHARES", "3,1", 1) != 0 ||
            setenv("DS4_QWEN4_TP_VOCAB_SPLIT", "1", 1) != 0)
            fail("configure the skewed TP vocabulary", -1, -1);
    }
    if (require_rows &&
        (getenv("DS4_TEST_BATCH_ISOLATION") || getenv("DS4_TEST_MIXED_SHAPES") ||
         tp_expect_veto || tp_worker || (tp_leader && getenv("DS4_TEST_TP_DISCONNECT")))) {
        fprintf(stderr, "FAIL: DS4_TEST_REQUIRE_ROWS requires the serial-oracle decode test\n");
        return 1;
    }
    const int tp_port = tp_port_from_env();
    ds4_engine_options opt = {
        .model_path = model,
        .backend = DS4_BACKEND_METAL,
        .n_threads = 1,
        .context_size = context_size,
        .prefill_chunk = tp_worker && tp_wide_scratch_veto ? (uint32_t)(DS4_SESSION_BATCH_ROWS / 2u) : 0,
        .expert_profile_path = tp_glm_members || (tp_worker && tp_glm_profile_veto) ? "/dev/null" : NULL,
        .placement_session_count_hint = session_count,
        .share_session_prefill_workspace = true,
    };
    const char *steering_file =
        getenv("DS4_TEST_DIRECTIONAL_STEERING_FILE");
    if (steering_file && steering_file[0]) {
        opt.directional_steering_file = steering_file;
        opt.directional_steering_attn = steering_scale_from_env(
                "DS4_TEST_DIRECTIONAL_STEERING_ATTN", 0.0f);
        opt.directional_steering_ffn = steering_scale_from_env(
                "DS4_TEST_DIRECTIONAL_STEERING_FFN", 1.0f);
    }
    if (tp_leader || tp_worker) opt.tp.workers = tp_world_from_env();
    if ((tp_wide || tp_v41_gate) && !opt.tp.workers) opt.tp.workers = tp_glm_shared ? 2 : 3;
    if (tp_qwen_narrow_veto) {
        if (!opt.tp.workers) opt.tp.workers = 3;
        if (opt.tp.workers != 3) fail("Qwen narrow admission test requires three ranks", -1, -1);
    }
    if (tp_leader) {
        opt.tp.role = DS4_TP_LEADER;
        opt.tp.listen_host = getenv("DS4_TEST_TP_LISTEN_HOST");
        if (!opt.tp.listen_host || !opt.tp.listen_host[0]) {
            opt.tp.listen_host = "0.0.0.0";
        }
        opt.tp.listen_port = tp_port;
        opt.tp.transport = tp_transport_from_env();
    } else if (tp_worker) {
        opt.tp.role = DS4_TP_WORKER;
        opt.tp.leader_host = getenv("DS4_TEST_TP_LEADER_HOST");
        if (!opt.tp.leader_host || !opt.tp.leader_host[0]) {
            fprintf(stderr, "FAIL: DS4_TEST_TP_LEADER_HOST is required for worker mode\n");
            return 1;
        }
        opt.tp.leader_port = tp_port;
        opt.tp.transport = tp_transport_from_env();
        const char *rank_env = getenv("DS4_TEST_TP_RANK");
        if (rank_env && rank_env[0]) {
            char *end = NULL;
            const long rank = strtol(rank_env, &end, 10);
            if (end == rank_env || *end != '\0' || rank < 1 ||
                rank >= (long)ds4_tp_world_size(&opt.tp)) {
                fprintf(stderr, "FAIL: invalid DS4_TEST_TP_RANK=%s\n", rank_env);
                return 1;
            }
            opt.tp.rank = (uint32_t)rank;
        }
        if ((tp_wide || tp_staged_width) &&
            (!opt.tp.rank || (tp_expect_veto && opt.tp.rank != ds4_tp_world_size(&opt.tp) - 1)))
            fail("set DS4_TEST_TP_RANK; only the last rank may veto the TP fixture", -1, -1);
        if (tp_qwen_narrow_veto) {
            if (!opt.tp.rank) fail("set DS4_TEST_TP_RANK for the Qwen narrow admission test", -1, -1);
            if (opt.tp.rank == 2) opt.prefill_chunk = 1;
        }
    }
    opt.tp.rdma_device = getenv("DS4_TEST_TP_RDMA_DEVICE");
    const char *gid = getenv("DS4_TEST_TP_GID_INDEX");
    if (gid && gid[0]) {
        char *end = NULL;
        const long value = strtol(gid, &end, 10);
        if (end == gid || *end || value < 0 || value > 255)
            fail("invalid RDMA GID index", -1, -1);
        opt.tp.rdma_gid_index = (int)value;
        opt.tp.rdma_gid_index_set = true;
    }
    ds4_engine *engine = NULL;
    if (ds4_engine_open(&engine, &opt) != 0) fail("engine open", -1, -1);
    if ((require_rows || skewed_vocab || tp_qwen_wide || tp_qwen_narrow_veto) && !ds4_engine_is_qwen4(engine))
        fail("the requested native-row or skewed vocabulary case requires Qwen3.8", -1, -1);
    if (tp_glm_wide && !ds4_engine_is_glm53(engine))
        fail("the wide GLM case requires a GLM-5.3 model", -1, -1);
    if (tp_v41_gate && !ds4_engine_is_deepseek41(engine))
        fail("the staged gate test requires a DeepSeek V4.1 model", -1, -1);

    if (tp_worker) {
        const int worker_rc = ds4_tp_worker_run(engine, &opt.tp);
        ds4_engine_close(engine);
        if (worker_rc == 0 && fixture_mode && opt.tp.rank && opt.tp.workers)
            tp_fixture_result(opt.tp.rank, opt.tp.workers, fixture_mode);
        return worker_rc;
    }

    ds4_tp *tp = NULL;
    uint32_t fixture_world = 0;
    if (tp_leader) {
        char tp_err[256] = "";
        ds4_tp_identity identity = {
            .gguf_bytes = ds4_engine_model_bytes(engine),
            .model_id = (uint32_t)ds4_engine_model_id(engine),
            .n_layer = (uint32_t)ds4_engine_tp_layer_count(engine),
            .n_embd = (uint32_t)ds4_engine_embd_dim(engine),
            .n_vocab = (uint32_t)ds4_engine_vocab_size(engine),
            .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(engine),
            .ctx_size = context_size,
        };
        ds4_engine_tp_gate_schedule(engine,
                                    &identity.gate_slot_start,
                                    &identity.gate_slot_step,
                                    &identity.gates_per_token,
                                    identity.gate_slot_mask);
        if (getenv("DS4_TEST_TP_IDENTITY_MISMATCH")) {
            identity.n_vocab++;
        }
        if (!ds4_tp_create(&tp, &opt.tp, &identity,
                           tp_err, sizeof(tp_err)) ||
            !ds4_engine_tp_bind(engine, tp, tp_err, sizeof(tp_err))) {
            fprintf(stderr, "FAIL: TP leader setup: %s\n", tp_err);
            return 1;
        }
        fixture_world = ds4_tp_world(tp);
        if (ds4_tp_rank(tp) != 0 || fixture_world != ds4_tp_world_size(&opt.tp))
            fail("unexpected TP leader rank or world", -1, -1);
        if (skewed_vocab &&
            (ds4_tp_world(tp) != 2 || !engine->tp.vocab_reduced ||
             engine->tp.vocab_first[0] != 0 ||
             engine->tp.vocab_first[1] != engine->tp.vocab_count[0] ||
             !engine->tp.vocab_count[1] ||
             engine->tp.vocab_count[0] <= engine->tp.vocab_count[1] ||
             engine->tp.vocab_first[1] + engine->tp.vocab_count[1] !=
                 (uint32_t)ds4_engine_vocab_size(engine)))
            fail("expected two unequal TP vocabulary ranges", -1, -1);
    }

    if (getenv("DS4_TEST_BATCH_ISOLATION") || getenv("DS4_TEST_MIXED_SHAPES")) {
        if (getenv("DS4_TEST_MIXED_SHAPES")) check_mixed_shapes(engine, context_size);
        else {
            if (!tp_leader && ds4_engine_is_deepseek41(engine)) check_headless_batch(engine);
            check_batch_isolation(engine, session_count, decode_steps, context_size, prompt_file_text);
        }
        free(prompt_file_text);
        if (tp) (void)ds4_tp_send_stop(tp);
        ds4_engine_close(engine);
        ds4_tp_free(tp);
        return 0;
    }
    ds4_tokens prompt[MAX_SESSION_COUNT] = {0};
    ds4_session *batched[MAX_SESSION_COUNT] = {0};
    char err[256] = {0};
    for (int i = 0; i < session_count; i++) {
        if (tp_v41_gate || tp_qwen_narrow_veto) {
            ds4_tokens_push(&prompt[i], i + 1);
        } else if (tp_wide_scratch_veto || tp_glm_wide) {
            for (int j = 0; j < 4; j++) ds4_tokens_push(&prompt[i], i + j + 1);
        } else {
            ds4_encode_chat_prompt(engine, NULL,
                                   prompt_file_text ? prompt_file_text : prompts[require_rows ? i : i % 8],
                                   DS4_THINK_NONE, &prompt[i]);
        }
        if (ds4_session_create(&batched[i], engine, context_size) != 0) {
            fail("session create", i, -1);
        }
        if (ds4_session_sync(batched[i], &prompt[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL: prefill session=%d: %s\n", i, err);
            return 1;
        }
    }
    if (steering_file && steering_file[0] && !tp_leader) {
        const float initial = opt.directional_steering_ffn;
        if (ds4_session_directional_steering_ffn(batched[0]) != initial ||
            ds4_session_set_directional_steering_ffn(batched[0], 0.0f) != 0 ||
            ds4_session_directional_steering_ffn(batched[0]) != 0.0f ||
            ds4_session_set_directional_steering_ffn(batched[0], initial) != 0 ||
            ds4_session_directional_steering_ffn(batched[0]) != initial) {
            fail("live steering control", 0, -1);
        }
    }

    if (tp_groups) {
        ds4_decode_item items[MAX_SESSION_COUNT];
        for (int i = 0; i < session_count; i++)
            items[i] = (ds4_decode_item){batched[i], i};
        if (setenv("DS4_METAL_SESSION_BATCH_GROUPS", "0", 1) != 0)
            fail("disable staged TP batches for whole-width control", -1, -1);
        const uint32_t wide_rows_exec = ds4_tp_rows_take_flag_gate((uint32_t)session_count) ?
            DS4_TP_BATCH_EXEC_FLAG_ROWS : DS4_TP_BATCH_EXEC_BIG_ROWS;
        const uint32_t expected = tp_qwen_narrow_veto ? DS4_TP_BATCH_EXEC_FLAG_ROWS :
            !tp_wide ? 0u : tp_glm_members ? DS4_TP_BATCH_EXEC_MEMBERS : wide_rows_exec;
        const uint32_t whole_exec = ds4_sessions_eval_batch_native_descriptor(items, session_count, engine);
        const uint32_t compared = tp_glm_wide && !tp_glm_members && !tp_glm_shared ?
            whole_exec & DS4_TP_BATCH_EXEC_FORM_MASK : whole_exec;
        const uint32_t expected_exec = tp_glm_shared ?
            expected | DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL : expected;
        if (compared != expected_exec) {
            fprintf(stderr, "FAIL: leader whole TP descriptor=%u expected=%u\n", whole_exec, expected_exec);
            return 1;
        }
        if ((!tp_wide && !tp_qwen_narrow_veto) || tp_wide_scratch_veto) {
            const int first_count = (session_count + 1) / 2;
            const uint32_t first_exec = ds4_sessions_eval_batch_native_descriptor(items, first_count, engine);
            const uint32_t second_exec = ds4_sessions_eval_batch_native_descriptor(items + first_count,
                                                                                    session_count - first_count, engine);
            if (!first_exec || !second_exec ||
                (tp_v41_gate && (first_exec != DS4_TP_BATCH_EXEC_FLAG_ROWS ||
                                 second_exec != DS4_TP_BATCH_EXEC_FLAG_ROWS))) {
                fprintf(stderr, "FAIL: leader staged TP descriptors=%u,%u\n", first_exec, second_exec);
                return 1;
            }
        }
        if (!tp_wide && !tp_qwen_narrow_veto) {
            if (ds4_sessions_eval_batch_rows(items, session_count, err, sizeof(err)) !=
                DS4_BATCH_ROWS_REFUSED) {
                fail("TP whole width must refuse without groups", -1, -1);
            }
            for (int i = 0; i < session_count; i++)
                check_checkpoint_unchanged(batched[i], &prompt[i], i);
            if (setenv("DS4_METAL_SESSION_BATCH_GROUPS", "1", 1) != 0)
                fail("enable staged TP batches", -1, -1);
        }
    }

    if (tp_disconnect) {
        ds4_decode_item items[MAX_SESSION_COUNT];
        for (int i = 0; i < session_count; i++) {
            items[i].session = batched[i];
            items[i].token = ds4_session_argmax(batched[i]);
        }
        const bool check_whole = session_count > DS4_TP_BATCH_MAX_ROWS || ds4_engine_is_qwen4(engine);
        const bool whole_admission = check_whole &&
            ds4_sessions_eval_batch_native_descriptor(items, session_count, engine) != 0;
        const int width = g_ds4_family->batch.group_width;
        const int first_count = (session_count + 1) / 2;
        const bool staged_admission = !whole_admission &&
            width > 0 && width <= DS4_TP_BATCH_MAX_ROWS &&
            session_count > width && session_count <= 2 * width &&
            ds4_tp_native_batch_groups_enabled() &&
            ds4_sessions_eval_batch_native_descriptor(items, first_count, engine) != 0 &&
            ds4_sessions_eval_batch_native_descriptor(items + first_count,
                                                       session_count - first_count, engine) != 0;
        const bool expect_admission = whole_admission || staged_admission;
        fprintf(stderr, "TP_DISCONNECT_READY\n");
        fflush(stderr);
        usleep(disconnect_delay_ms_from_env() * 1000u);
        err[0] = '\0';
        const int rc = tp_groups ?
            ds4_sessions_eval_batch_rows(items, session_count, err, sizeof(err)) :
            ds4_sessions_eval_batch(items, session_count, err, sizeof(err));
        const bool admission_failed = strcmp(err, "tp: cannot send native batch admission") == 0 ||
            strstr(err, "failed during native batch admission") != NULL;
        if (rc != 1 || !ds4_tp_failed(tp) || admission_failed != expect_admission) {
            fprintf(stderr, "FAIL: disconnect batch rc=%d err=%s\n", rc, err);
            return 1;
        }
        for (int i = 0; i < session_count; i++) {
            if (admission_failed) {
                check_checkpoint_unchanged(batched[i], &prompt[i], i);
            } else if (ds4_session_checkpoint_valid(batched[i]) ||
                       ds4_session_pos(batched[i]) != 0) {
                fail("disconnect did not invalidate checkpoint", i, -1);
            }
            ds4_session_free(batched[i]);
            ds4_tokens_free(&prompt[i]);
        }
        free(prompt_file_text);
        ds4_engine_close(engine);
        ds4_tp_free(tp);
        fprintf(stderr,
                "test_metal_session_batch DISCONNECT PASS %s=%d err=%s\n",
                admission_failed ? "untouched_preflight" : "invalidated",
                session_count, err[0] ? err : "unknown");
        return 0;
    }

    const int vocab = ds4_engine_vocab_size(engine);
    const size_t frontier_count =
        (size_t)session_count * ((size_t)decode_steps + 1u);
    float *expected = malloc(frontier_count * (size_t)vocab * sizeof(float));
    float *actual = malloc((size_t)vocab * sizeof(float));
    int *argmax = malloc(frontier_count * sizeof(int));
    int generated[MAX_SESSION_COUNT][MAX_DECODE_STEPS];
    ds4_session *live_control[MAX_SESSION_COUNT] = {0};
    double control_seconds = 0.0;
    double live_control_seconds = 0.0;
    if (!expected || !actual || !argmax) fail("oracle allocation", -1, -1);

#define FRONTIER(step_, session_) \
    ((size_t)(step_) * (size_t)session_count + (size_t)(session_))
    for (int i = 0; i < session_count; i++) {
        size_t f = FRONTIER(0, i);
        archive_logits(batched[i], expected + f * (size_t)vocab,
                       vocab, i, 0);
        argmax[f] = ds4_session_argmax(batched[i]);
    }
    if (tp_expect_veto) {
        ds4_decode_item items[MAX_SESSION_COUNT];
        for (int i = 0; i < session_count; i++)
            items[i] = (ds4_decode_item){batched[i], i};
        err[0] = '\0';
        const int rc = ds4_sessions_eval_batch_rows(items, session_count, err, sizeof(err));
        if (rc != DS4_BATCH_ROWS_REFUSED || ds4_tp_failed(tp)) {
            fprintf(stderr, "FAIL: expected a clean TP group veto, rc=%d err=%s\n", rc, err);
            return 1;
        }
        for (int i = 0; i < session_count; i++) {
            check_checkpoint_unchanged(batched[i], &prompt[i], i);
            archive_logits(batched[i], actual, vocab, i, 0);
            if (memcmp(actual, expected + FRONTIER(0, i) * (size_t)vocab,
                       (size_t)vocab * sizeof(*actual)) != 0) {
                fail("TP group veto changed the logits", i, 0);
            }
        }
        if (tp_wide_scratch_veto && setenv("DS4_METAL_SESSION_BATCH_GROUPS", "1", 1) != 0)
            fail("enable staged TP batches after the wide scratch veto", -1, -1);
    }
    if (live_controls) {
        for (int i = 0; i < session_count; i++) {
            if (ds4_session_create(&live_control[i], engine,
                                   context_size) != 0) {
                fail("live control create", i, 0);
            }
            if (ds4_session_sync(live_control[i], &prompt[i],
                                 err, sizeof(err)) != 0) {
                fprintf(stderr, "FAIL: live control prefill session=%d: %s\n",
                        i, err);
                return 1;
            }
            const size_t f = FRONTIER(0, i);
            compare_logits(live_control[i],
                           expected + f * (size_t)vocab,
                           actual, vocab, argmax[f], logit_tolerance, i, 0);
        }
    }

    const double batch_t0 = now_seconds();
    for (int step = 0; step < decode_steps; step++) {
        ds4_decode_item items[MAX_SESSION_COUNT];
        for (int row = 0; row < session_count; row++) {
            int i = (step & 1) ? session_count - 1 - row : row;
            if (tp_groups) i = (i + step) % session_count;
            if (skewed_vocab) ds4_session_tp_set_vocab_whole(batched[i], false);
            const int token = tp_groups && step == 0 ? i : ds4_session_argmax(batched[i]);
            generated[i][step] = token;
            items[row].session = batched[i];
            items[row].token = token;
        }
        err[0] = '\0';
        const int rc = (require_rows || (tp_groups && !tp_scalar_after_veto)) ?
            ds4_sessions_eval_batch_rows(items, session_count, err, sizeof(err)) :
            ds4_sessions_eval_batch(items, session_count, err, sizeof(err));
        if (rc != 0 || (tp_groups && ds4_tp_failed(tp))) {
            fprintf(stderr, "FAIL: batch step=%d rc=%d: %s\n", step, rc, err);
            return 1;
        }
        for (int k = 0; k < session_count; k++) {
            int i = k;
            if (skewed_vocab) {
                const int row = (k + 1) % session_count;
                i = (step & 1) ? session_count - 1 - row : row;
            }
            if (require_rows || tp_groups) {
                const ds4_tokens *checkpoint = ds4_session_tokens(batched[i]);
                const int at = prompt[i].len + step;
                if (!ds4_session_checkpoint_valid(batched[i]) || checkpoint->len != at + 1 ||
                    checkpoint->v[at] != generated[i][step]) {
                    fail("batch checkpoint did not commit the expected token", i, step + 1);
                }
            }
            size_t f = FRONTIER(step + 1, i);
            if (skewed_vocab) {
                ds4_session *s = batched[i];
                const size_t first = engine->tp.vocab_first[1];
                const size_t count = engine->tp.vocab_count[1];
                const float *previous = expected + FRONTIER(step, i) * (size_t)vocab;
                if (!s->tp_vocab_deferred ||
                    memcmp(s->logits + first, previous + first, count * sizeof(float)) != 0)
                    fail("native rows did not retain rank-local logits", i, step + 1);
                argmax[f] = ds4_session_sample(s, 0.0f, 0, 1.0f, 0.0f, NULL);
                if (argmax[f] < 0 || !s->tp_vocab_deferred)
                    fail("native rows did not provide a compact argmax", i, step + 1);
            }
            archive_logits(batched[i], expected + f * (size_t)vocab,
                           vocab, i, step + 1);
            const int full_argmax = ds4_session_argmax(batched[i]);
            if (skewed_vocab &&
                (batched[i]->tp_vocab_deferred || full_argmax != argmax[f]))
                fail("out-of-order vocabulary fetch changed argmax", i, step + 1);
            argmax[f] = full_argmax;
            if (live_controls) {
                const double eval_t0 = now_seconds();
                const int eval_rc = ds4_session_eval(
                        live_control[i], generated[i][step],
                        err, sizeof(err));
                live_control_seconds += now_seconds() - eval_t0;
                if (eval_rc != 0) {
                    fprintf(stderr,
                            "FAIL: live control eval session=%d step=%d: %s\n",
                            i, step, err);
                    return 1;
                }
                compare_logits(live_control[i],
                               expected + f * (size_t)vocab,
                               actual, vocab, argmax[f], logit_tolerance,
                               i, step + 1);
            }
        }
    }
    const double batch_seconds =
        now_seconds() - batch_t0 - live_control_seconds;
    for (int i = 0; i < session_count; i++) {
        ds4_session_free(batched[i]);
        if (live_control[i]) ds4_session_free(live_control[i]);
    }

    if (!skip_mixed) {
        ds4_tokens mixed_prompt = {0};
        ds4_tokens suffix = {0};
        ds4_tokens_copy(&mixed_prompt, &prompt[0]);
        ds4_tokenize_text(engine,
                          " Continue with a concise verification example and conclusion.",
                          &suffix);
        if (suffix.len < mixed_suffix_tokens) {
            fail("mixed suffix tokenization", -1, -1);
        }
        for (int i = 0; i < mixed_suffix_tokens; i++) {
            ds4_tokens_push(&mixed_prompt, suffix.v[i]);
        }

    ds4_session *mixed_prefill = NULL;
    ds4_session *mixed_decode[MAX_SESSION_COUNT] = {0};
    float *mixed_expected = malloc(
            (size_t)(session_count + 1) * (size_t)vocab * sizeof(float));
    int mixed_argmax[MAX_SESSION_COUNT + 1];
    if (!mixed_expected) fail("mixed oracle allocation", -1, -1);
    if (ds4_session_create(&mixed_prefill, engine, context_size) != 0) {
        fail("mixed prefill create", -1, -1);
    }
    if (ds4_session_sync(mixed_prefill, &prompt[0], err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL: mixed base prefill: %s\n", err);
        return 1;
    }
    ds4_decode_item mixed_items[MAX_SESSION_COUNT];
    for (int i = 0; i < session_count; i++) {
        if (ds4_session_create(&mixed_decode[i], engine, context_size) != 0) {
            fail("mixed decode create", i, -1);
        }
        if (ds4_session_sync(mixed_decode[i], &prompt[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL: mixed decode prefill session=%d: %s\n", i, err);
            return 1;
        }
        mixed_items[i].session = mixed_decode[i];
        mixed_items[i].token = ds4_session_argmax(mixed_decode[i]);
    }
    if (tp_qwen_narrow_veto &&
        ds4_sessions_eval_batch_native_descriptor(mixed_items, session_count, engine) !=
            DS4_TP_BATCH_EXEC_FLAG_ROWS) {
        fail("leader mixed continuation must be eligible for checked Qwen rows", -1, -1);
    }
    if (ds4_sessions_eval_batch_with_prefill(
                mixed_items, session_count, mixed_prefill, &mixed_prompt,
                err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL: Metal mixed batch: %s\n", err);
        return 1;
    }

    archive_logits(mixed_prefill, mixed_expected, vocab, -1, -1);
    mixed_argmax[0] = ds4_session_argmax(mixed_prefill);
    for (int i = 0; i < session_count; i++) {
        archive_logits(mixed_decode[i],
                       mixed_expected + (size_t)(i + 1) * (size_t)vocab,
                       vocab, i, -1);
        mixed_argmax[i + 1] = ds4_session_argmax(mixed_decode[i]);
    }

    ds4_session *mixed_control = NULL;
    if (ds4_session_create(&mixed_control, engine, context_size) != 0) {
        fail("mixed prefill control create", -1, -1);
    }
    if (ds4_session_sync(mixed_control, &prompt[0], err, sizeof(err)) != 0 ||
        ds4_session_sync(mixed_control, &mixed_prompt, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL: mixed prefill control: %s\n", err);
        return 1;
    }
    compare_logits(mixed_control, mixed_expected, actual, vocab,
                   mixed_argmax[0], logit_tolerance,
                   -1, -1);
    if (ds4_session_pos(mixed_prefill) != mixed_prompt.len ||
        ds4_session_pos(mixed_control) != mixed_prompt.len) {
        fail("mixed prefill checkpoint", -1, -1);
    }
    ds4_session_free(mixed_control);

    for (int i = 0; i < session_count; i++) {
        mixed_control = NULL;
        if (ds4_session_create(&mixed_control, engine, context_size) != 0) {
            fail("mixed decode control create", i, -1);
        }
        if (ds4_session_sync(mixed_control, &prompt[i], err, sizeof(err)) != 0 ||
            ds4_session_eval(mixed_control, mixed_items[i].token,
                             err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL: mixed decode control session=%d: %s\n", i, err);
            return 1;
        }
        compare_logits(mixed_control,
                       mixed_expected + (size_t)(i + 1) * (size_t)vocab,
                       actual, vocab, mixed_argmax[i + 1],
                       logit_tolerance, i, -1);
        if (ds4_session_pos(mixed_decode[i]) != prompt[i].len + 1 ||
            ds4_session_pos(mixed_control) != prompt[i].len + 1) {
            fail("mixed decode checkpoint", i, -1);
        }
        ds4_session_free(mixed_control);
        ds4_session_free(mixed_decode[i]);
    }
    ds4_session_free(mixed_prefill);
    free(mixed_expected);
    ds4_tokens_free(&suffix);
    ds4_tokens_free(&mixed_prompt);
    }

    for (int i = 0; i < session_count; i++) {
        ds4_session *control = NULL;
        if (ds4_session_create(&control, engine, context_size) != 0) {
            fail("control create", i, -1);
        }
        if (ds4_session_sync(control, &prompt[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL: control prefill session=%d: %s\n", i, err);
            return 1;
        }
        for (int step = 0; step <= decode_steps; step++) {
            size_t f = FRONTIER(step, i);
            compare_logits(control, expected + f * (size_t)vocab,
                           actual, vocab, argmax[f], logit_tolerance,
                           i, step);
            if (step < decode_steps) {
                if (skewed_vocab) ds4_session_tp_set_vocab_whole(control, true);
                const double eval_t0 = now_seconds();
                const int eval_rc = ds4_session_eval(
                        control, generated[i][step], err, sizeof(err));
                control_seconds += now_seconds() - eval_t0;
                if (eval_rc != 0) {
                    fprintf(stderr,
                            "FAIL: control eval session=%d step=%d: %s\n",
                            i, step, err);
                    return 1;
                }
            }
        }
        ds4_session_free(control);
        ds4_tokens_free(&prompt[i]);
    }

    free(argmax);
    free(actual);
    free(expected);
    if (tp_groups) {
        const char *shape = tp_v41_gate_veto ? "v41_gate_veto_then_scalar" :
            tp_v41_gate ? "v41_staged_gate" :
            tp_staging_veto ? "staging_opt_in_veto_then_scalar" :
            tp_glm_profile_veto ? "glm_wide_profile_veto_then_scalar" :
            tp_glm_members ? "glm_wide_per_member" :
            tp_glm_shared_veto ? "glm_wide_shared_veto_then_scalar" :
            tp_glm_shared ? "glm_wide_shared" :
            tp_glm_wide ? "glm_one_wide" :
            tp_qwen_narrow_veto ? "qwen_narrow_veto_then_scalar" :
            tp_wide_scratch_veto ? "wide_scratch_veto_then_staged" :
            tp_wide_env_veto ? "wide_env_veto_then_scalar" :
            tp_wide ? "one_wide" : tp_scalar_after_veto ? "staged_veto_then_scalar" : "two_staged";
        fprintf(stderr, "test_metal_session_batch TP_GROUPS PASS world=%u rows=%d %s\n",
                ds4_tp_world(tp), session_count, shape);
    }
    free(prompt_file_text);
    if (tp && !ds4_tp_send_stop(tp) && fixture_mode) fail("finish TP fixture", -1, -1);
    ds4_engine_close(engine);
    ds4_tp_free(tp);
    if (skewed_vocab)
        fprintf(stderr, "Qwen TP vocab PASS shares=3,1 rank_local out_of_order full_logits=exact\n");
    fprintf(stderr,
            "test_metal_session_batch PASS sessions=%d steps=%d mixed_suffix=%d "
            "comparison=%s logit_tolerance=%g max_abs=%g batch=%.2f rows/s "
            "serial=%.2f rows/s speedup=%.2fx decode=%s\n",
            session_count, decode_steps,
            mixed_suffix_tokens,
            require_rows ? "exact_logits" : compare_argmax_only ? "argmax" : "logits",
            logit_tolerance, observed_max_abs,
            (double)(session_count * decode_steps) / batch_seconds,
            (double)(session_count * decode_steps) / control_seconds,
            control_seconds / batch_seconds,
            require_rows ? "native_rows" : "ordinary_batch");
    if (fixture_mode) tp_fixture_result(0, fixture_world, fixture_mode);
    return 0;
#undef FRONTIER
}
