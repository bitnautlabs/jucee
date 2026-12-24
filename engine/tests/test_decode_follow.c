#include <stdio.h>
#include <string.h>

#include "core/ds4_core_decode_follow.h"

enum { RANKS = 3, N_EXPERT = 384, N_HEAD = 64, HEAD_BLOCK = 8 };

typedef struct {
    const char *what;
    ds4_decode_tables held;
    ds4_tp_decode_figure figures[RANKS];
    const ds4_decode_limits *limits;
    uint64_t moved_at;
    bool moves;
    uint16_t experts[RANKS];
    uint8_t heads[RANKS];
    uint32_t head_block_us;
} follow_case;

typedef struct {
    const char *what;
    ds4_decode_tables tables;
    const ds4_decode_limits *limits;
    const char *why;
} fit_case;

static int g_failures;

static const ds4_decode_limits g_pair = {
    .world = 2, .n_expert = N_EXPERT, .n_head = N_HEAD, .head_block = HEAD_BLOCK,
    .window_first = {0, 281}, .window_count = {297, 103},
};
static const ds4_decode_limits g_pair_experts_only = {
    .world = 2, .n_expert = N_EXPERT, .window_first = {0, 281}, .window_count = {297, 103},
};
static const ds4_decode_limits g_three = {
    .world = 3, .n_expert = N_EXPERT, .n_head = N_HEAD, .head_block = HEAD_BLOCK,
    .window_first = {0, 150, 280}, .window_count = {160, 138, 104},
};

static ds4_tp_decode_figure figure_of(uint32_t rank, uint64_t passes, uint32_t epoch, uint32_t window,
                                      uint32_t attention_us, uint32_t ffn_us) {
    return (ds4_tp_decode_figure){
        .passes = passes, .rank = rank, .epoch = epoch, .window = window, .compute_us = attention_us + ffn_us,
        .attention_us = attention_us, .ffn_us = ffn_us, .rows = window,
    };
}

static void fail(const char *what, const char *why) {
    fprintf(stderr, "FAIL %s: %s\n", what, why);
    g_failures++;
}

static void check_case(const follow_case *c) {
    const uint32_t world = c->limits->world;
    ds4_decode_move move[2];
    bool moved[2];
    for (int again = 0; again < 2; again++)
        moved[again] = ds4_decode_follow_next(&c->held, c->figures, c->limits, c->moved_at, &move[again]);
    if (moved[0] != moved[1] || memcmp(&move[0], &move[1], sizeof(move[0]))) {
        fail(c->what, "the same figures decided two different moves");
        return;
    }
    if (moved[0] != c->moves) {
        fail(c->what, c->moves ? "the split did not move" : "the split moved");
        return;
    }
    if (move[0].tables.epoch != c->held.epoch + (c->moves ? 1u : 0u)) fail(c->what, "the epoch is wrong");
    uint32_t experts = 0, heads = 0;
    for (uint32_t r = 0; r < world; r++) {
        experts += move[0].tables.experts[r];
        heads += move[0].tables.heads[r];
        if (move[0].tables.experts[r] != c->experts[r] || move[0].tables.heads[r] != c->heads[r]) {
            char said[160];
            snprintf(said, sizeof(said), "rank %u holds %u experts and %u heads, expected %u and %u", r,
                     (unsigned)move[0].tables.experts[r], (unsigned)move[0].tables.heads[r],
                     (unsigned)c->experts[r], (unsigned)c->heads[r]);
            fail(c->what, said);
        }
    }
    if (experts != N_EXPERT || heads != N_HEAD) fail(c->what, "the tables do not sum to the whole");
    if (c->moves && !ds4_decode_tables_fit(&move[0].tables, c->limits, NULL, 0))
        fail(c->what, "the move leaves a window or the blocks of 8");
    if (c->head_block_us && move[0].head_block_us != c->head_block_us) fail(c->what, "a block's worth is wrong");
}

static void check_rule(void) {
    const follow_case cases[] = {
        {.what = "pair: FFN figures over 12% apart move 1/64 of the experts to the faster rank",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 32, 9000, 18000), figure_of(1, 128, 2, 32, 9000, 22000)},
         .limits = &g_pair, .moved_at = 64, .moves = true, .experts = {291, 93}, .heads = {40, 24}},
        {.what = "pair: FFN figures exactly 12% of their mean apart move nothing",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 32, 9000, 18800), figure_of(1, 128, 2, 32, 9000, 21200)},
         .limits = &g_pair, .moved_at = 64, .moves = false, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "pair: FFN figures a hair over the dead band move the experts back to the faster rank 1",
         .held = {.epoch = 2, .experts = {291, 93}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 32, 9000, 21201), figure_of(1, 128, 2, 32, 9000, 18799)},
         .limits = &g_pair, .moved_at = 64, .moves = true, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "pair: the boundary stops at the upper edge of the two windows",
         .held = {.epoch = 5, .experts = {294, 90}, .heads = {40, 24}},
         .figures = {figure_of(0, 320, 5, 32, 9000, 15000), figure_of(1, 320, 5, 32, 9000, 30000)},
         .limits = &g_pair, .moved_at = 256, .moves = true, .experts = {297, 87}, .heads = {40, 24}},
        {.what = "pair: a boundary already at the windows' upper edge stays",
         .held = {.epoch = 6, .experts = {297, 87}, .heads = {40, 24}},
         .figures = {figure_of(0, 384, 6, 32, 9000, 15000), figure_of(1, 384, 6, 32, 9000, 30000)},
         .limits = &g_pair, .moved_at = 320, .moves = false, .experts = {297, 87}, .heads = {40, 24}},
        {.what = "pair: the boundary stops at the lower edge of the two windows",
         .held = {.epoch = 5, .experts = {283, 101}, .heads = {40, 24}},
         .figures = {figure_of(0, 320, 5, 32, 9000, 26000), figure_of(1, 320, 5, 32, 9000, 18000)},
         .limits = &g_pair, .moved_at = 256, .moves = true, .experts = {281, 103}, .heads = {40, 24}},
        {.what = "pair: attention figures over half a block's worth apart move one block of 8 heads",
         .held = {.epoch = 0, .experts = {281, 103}, .heads = {40, 24}},
         .figures = {figure_of(0, 64, 0, 32, 9000, 20000), figure_of(1, 64, 0, 32, 14000, 20000)},
         .limits = &g_pair, .moved_at = 0, .moves = true, .experts = {281, 103}, .heads = {48, 16},
         .head_block_us = 6466},
        {.what = "pair: attention figures inside half a block's worth move nothing",
         .held = {.epoch = 0, .experts = {281, 103}, .heads = {40, 24}},
         .figures = {figure_of(0, 64, 0, 32, 9000, 20000), figure_of(1, 64, 0, 32, 11800, 20000)},
         .limits = &g_pair, .moved_at = 0, .moves = false, .experts = {281, 103}, .heads = {40, 24},
         .head_block_us = 5733},
        {.what = "pair: a rank at its last block of 8 heads keeps it",
         .held = {.epoch = 3, .experts = {281, 103}, .heads = {56, 8}},
         .figures = {figure_of(0, 256, 3, 32, 9000, 20000), figure_of(1, 256, 3, 32, 30000, 20000)},
         .limits = &g_pair, .moved_at = 192, .moves = false, .experts = {281, 103}, .heads = {56, 8}},
        {.what = "pair: experts and heads move in one epoch",
         .held = {.epoch = 7, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 640, 7, 32, 9000, 18000), figure_of(1, 640, 7, 32, 14000, 22000)},
         .limits = &g_pair, .moved_at = 576, .moves = true, .experts = {291, 93}, .heads = {48, 16}},
        {.what = "pair: a family whose heads do not follow moves its experts alone",
         .held = {.epoch = 7, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 640, 7, 32, 9000, 18000), figure_of(1, 640, 7, 32, 14000, 22000)},
         .limits = &g_pair_experts_only, .moved_at = 576, .moves = true, .experts = {291, 93}, .heads = {40, 24}},
        {.what = "no second move inside 64 passes of the last",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 32, 9000, 18000), figure_of(1, 128, 2, 32, 14000, 22000)},
         .limits = &g_pair, .moved_at = 96, .moves = false, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "figures measured at another epoch move nothing",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 32, 9000, 18000), figure_of(1, 128, 1, 32, 14000, 22000)},
         .limits = &g_pair, .moved_at = 0, .moves = false, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "a window short of 32 passes moves nothing",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 128, 2, 30, 9000, 18000), figure_of(1, 128, 2, 30, 14000, 22000)},
         .limits = &g_pair, .moved_at = 0, .moves = false, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "ranks whose windows closed at different passes move nothing",
         .held = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}},
         .figures = {figure_of(0, 160, 2, 32, 9000, 18000), figure_of(1, 128, 2, 32, 14000, 22000)},
         .limits = &g_pair, .moved_at = 0, .moves = false, .experts = {285, 99}, .heads = {40, 24}},
        {.what = "three ranks: each boundary moves toward its faster side and stops at a window's edge; the slowest "
                 "rank's block of heads goes to the first of the fastest",
         .held = {.epoch = 1, .experts = {155, 127, 102}, .heads = {24, 24, 16}},
         .figures = {figure_of(0, 192, 1, 32, 9000, 18000), figure_of(1, 192, 1, 32, 9000, 24000),
                     figure_of(2, 192, 1, 32, 15000, 18000)},
         .limits = &g_three, .moved_at = 128, .moves = true, .experts = {160, 120, 104}, .heads = {32, 24, 8},
         .head_block_us = 10500},
        {.what = "three ranks: boundaries at their windows' edges and a rank at its last block stay",
         .held = {.epoch = 2, .experts = {160, 120, 104}, .heads = {32, 24, 8}},
         .figures = {figure_of(0, 256, 2, 32, 9000, 18000), figure_of(1, 256, 2, 32, 9000, 24000),
                     figure_of(2, 256, 2, 32, 15000, 18000)},
         .limits = &g_three, .moved_at = 192, .moves = false, .experts = {160, 120, 104}, .heads = {32, 24, 8}},
        {.what = "three ranks: staircase skew (each adjacent pair under 12%, global spread over 20%) relays a step "
                 "from rank 2 through rank 1 to rank 0 in one epoch",
         .held = {.epoch = 1, .experts = {152, 130, 102}, .heads = {24, 24, 16}},
         .figures = {figure_of(0, 192, 1, 32, 9000, 18000), figure_of(1, 192, 1, 32, 9000, 20000),
                     figure_of(2, 192, 1, 32, 9000, 22200)},
         .limits = &g_three, .moved_at = 128, .moves = true, .experts = {158, 130, 96}, .heads = {24, 24, 16}},
        {.what = "three ranks: staircase inside global 12% dead band moves nothing",
         .held = {.epoch = 1, .experts = {152, 130, 102}, .heads = {24, 24, 16}},
         .figures = {figure_of(0, 192, 1, 32, 9000, 19000), figure_of(1, 192, 1, 32, 9000, 20000),
                     figure_of(2, 192, 1, 32, 9000, 21000)},
         .limits = &g_three, .moved_at = 128, .moves = false, .experts = {152, 130, 102}, .heads = {24, 24, 16}},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) check_case(&cases[i]);
}

static void check_fit(void) {
    const fit_case cases[] = {
        {"the pair's launch tables", {.experts = {281, 103}, .heads = {40, 24}}, &g_pair, NULL},
        {"three ranks inside their windows", {.experts = {155, 127, 102}, .heads = {24, 24, 16}}, &g_three, NULL},
        {"heads off the blocks of 8", {.experts = {281, 103}, .heads = {36, 28}}, &g_pair,
         "heads 0+36,36+28 do not tile 0..63 in blocks of 8"},
        {"heads short of 64", {.experts = {281, 103}, .heads = {40, 16}}, &g_pair, "do not tile 0..63"},
        {"a rank with no block of heads", {.experts = {281, 103}, .heads = {64, 0}}, &g_pair, "do not tile 0..63"},
        {"rank 0 past its window", {.experts = {300, 84}, .heads = {40, 24}}, &g_pair,
         "rank 0 would own experts 0+300, outside the 0+297 it mapped at launch"},
        {"rank 1 before its window", {.experts = {280, 104}, .heads = {40, 24}}, &g_pair,
         "rank 1 would own experts 280+104, outside the 281+103 it mapped at launch"},
        {"experts short of the whole", {.experts = {281, 100}, .heads = {40, 24}}, &g_pair, "do not cover 0..383"},
        {"a rank with no expert", {.experts = {384, 0}, .heads = {40, 24}}, &g_pair, "rank 0 would own experts"},
        {"the middle rank of three past its window", {.experts = {155, 135, 94}, .heads = {24, 24, 16}}, &g_three,
         "rank 1 would own experts 155+135, outside the 150+138 it mapped at launch"},
        {"heads off the blocks where the heads do not follow", {.experts = {281, 103}, .heads = {36, 28}},
         &g_pair_experts_only, NULL},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        char why[240] = "";
        const bool fits = ds4_decode_tables_fit(&cases[i].tables, cases[i].limits, why, sizeof(why));
        if (fits != (cases[i].why == NULL)) fail(cases[i].what, fits ? "the tables were taken" : why);
        else if (cases[i].why && !strstr(why, cases[i].why)) fail(cases[i].what, why);
    }
}

static void check_lines(void) {
    const ds4_decode_tables was = {.epoch = 2, .experts = {285, 99}, .heads = {40, 24}};
    const ds4_tp_decode_figure figures[2] = {
        figure_of(0, 128, 2, 32, 9000, 18000), figure_of(1, 128, 2, 32, 14000, 22000),
    };
    const char *want = "ds4-tp: balance move: rank 1 of 2, epoch 3 at pass 128: experts 0+291,291+93, heads "
                       "0+48,48+16 (were experts 0+285,285+99, heads 0+40,40+24); by rank attention 9000,14000 us "
                       "and ffn 18000,22000 us a pass";
    ds4_decode_move move;
    char said[640] = "", none[32] = "";
    if (!ds4_decode_follow_next(&was, figures, &g_pair, 64, &move)) {
        fail("the move's line", "the split did not move");
        return;
    }
    ds4_decode_move_said(&move, &was, 1, 2, HEAD_BLOCK, said, sizeof(said));
    if (strncmp(said, want, strlen(want))) fail("the move's line", said);
    const ds4_decode_tables unknown = {0};
    ds4_decode_tables_heads_said(&unknown, 2, none, sizeof(none));
    if (strcmp(none, "-")) fail("a table no rank holds", none);
}

int main(void) {
    check_rule();
    check_fit();
    check_lines();
    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("decode follow: the dead bands, steps, floors and window edges at two and three ranks, the tables a rank "
           "refuses and the move's line: ok\n");
    return 0;
}
