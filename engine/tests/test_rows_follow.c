#include <stdio.h>
#include <string.h>

#include "core/ds4_core_rows_follow.h"

enum { RANKS = 3, N_EXPERT = 384 };

typedef struct {
    const char *what;
    uint32_t world;
    ds4_rows_plan held;
    ds4_tp_rows_figures figures[RANKS];
    ds4_rows_limits limits;
    bool moves;
    uint8_t weight[RANKS];
    uint16_t experts[RANKS];
} follow_case;

static int g_failures;

static ds4_tp_rows_figures figures_of(uint32_t chunk, uint32_t layers, uint32_t own_rows, uint32_t total_rows,
                                      uint32_t experts, uint32_t attention_us, uint32_t experts_us) {
    return (ds4_tp_rows_figures){
        .chunk = chunk, .layers = layers, .own_rows = own_rows, .total_rows = total_rows,
        .own_row_layers = own_rows * layers, .total_row_layers = total_rows * layers, .experts = experts,
        .handoff_us = attention_us / 4u, .stages_us = attention_us - attention_us / 4u, .experts_us = experts_us,
    };
}

static void fail(const char *what, const char *why) {
    fprintf(stderr, "FAIL %s: %s\n", what, why);
    g_failures++;
}

static void check_case(const follow_case *c) {
    ds4_rows_plan next[2];
    ds4_rows_costs costs[2];
    bool moved[2];
    for (int rank = 0; rank < 2; rank++)
        moved[rank] = ds4_rows_plan_next(&c->held, c->figures, &c->limits, &next[rank], &costs[rank]);
    if (moved[0] != moved[1] || memcmp(&next[0], &next[1], sizeof(next[0])) ||
        memcmp(&costs[0], &costs[1], sizeof(costs[0]))) {
        fail(c->what, "two ranks given the same figures made different plans");
        return;
    }
    if (moved[0] != c->moves) {
        fail(c->what, c->moves ? "the plan did not move" : "the plan moved");
        return;
    }
    if (next[0].epoch != c->held.epoch + (c->moves ? 1u : 0u)) fail(c->what, "the epoch is wrong");
    uint32_t weights = 0, experts = 0;
    for (uint32_t r = 0; r < c->world; r++) {
        weights += next[0].weight[r];
        experts += next[0].experts[r];
        if (next[0].weight[r] != c->weight[r] || next[0].experts[r] != c->experts[r]) {
            char said[160];
            snprintf(said, sizeof(said), "rank %u holds weight %u and %u experts, expected %u and %u", r,
                     (unsigned)next[0].weight[r], (unsigned)next[0].experts[r], (unsigned)c->weight[r],
                     (unsigned)c->experts[r]);
            fail(c->what, said);
        }
    }
    if (weights != DS4_ROWS_PLAN_WEIGHTS || experts != N_EXPERT) fail(c->what, "the plan does not sum to the whole");
}

static void check_rule(void) {
    const ds4_rows_limits pair = {
        .world = 2, .n_expert = N_EXPERT, .floor_rows = {160, 160},
        .window_first = {0, 281}, .window_count = {297, 103},
    };
    const ds4_rows_limits pair_no_band = {
        .world = 2, .n_expert = N_EXPERT, .floor_rows = {160, 160},
        .window_first = {0, 192}, .window_count = {192, 192},
    };
    const ds4_rows_limits three = {
        .world = 3, .n_expert = N_EXPERT, .floor_rows = {160, 160, 160},
        .window_first = {0, 150, 280}, .window_count = {160, 138, 104},
    };
    follow_case cases[] = {
        {.what = "pair: the rows step is capped at 4/64 and the experts stay at the window's edge", .world = 2,
         .held = {.epoch = 3, .experts = {297, 87}, .weight = {40, 24}},
         .figures = {figures_of(2, 20, 5120, 8192, 297, 64000, 30000), figures_of(2, 20, 3072, 8192, 87, 96000, 61000)},
         .limits = pair, .moves = true, .weight = {44, 20}, .experts = {297, 87}},
        {.what = "pair: the rows stay inside the dead band and the experts stop at the band's lower edge", .world = 2,
         .held = {.epoch = 4, .experts = {290, 94}, .weight = {44, 20}},
         .figures = {figures_of(2, 20, 5632, 8192, 290, 70400, 61000), figures_of(2, 20, 2560, 8192, 94, 80000, 15000)},
         .limits = pair, .moves = true, .weight = {44, 20}, .experts = {281, 103}},
        {.what = "the prompt's first chunk changes nothing", .world = 2,
         .held = {.epoch = 3, .experts = {297, 87}, .weight = {40, 24}},
         .figures = {figures_of(1, 20, 5120, 8192, 297, 64000, 30000), figures_of(1, 20, 3072, 8192, 87, 96000, 61000)},
         .limits = pair, .moves = false, .weight = {40, 24}, .experts = {297, 87}},
        {.what = "a chunk with fewer than 8 counted layers on a rank changes nothing", .world = 2,
         .held = {.epoch = 3, .experts = {297, 87}, .weight = {40, 24}},
         .figures = {figures_of(2, 20, 5120, 8192, 297, 64000, 30000), figures_of(2, 7, 3072, 8192, 87, 96000, 61000)},
         .limits = pair, .moves = false, .weight = {40, 24}, .experts = {297, 87}},
        {.what = "ranks at different chunks of a prompt change nothing", .world = 2,
         .held = {.epoch = 3, .experts = {297, 87}, .weight = {40, 24}},
         .figures = {figures_of(2, 20, 5120, 8192, 297, 64000, 30000), figures_of(3, 20, 3072, 8192, 87, 96000, 61000)},
         .limits = pair, .moves = false, .weight = {40, 24}, .experts = {297, 87}},
        {.what = "pair: a rank is kept at the weight that holds its 128 rows", .world = 2,
         .held = {.epoch = 0, .experts = {192, 192}, .weight = {52, 12}},
         .figures = {figures_of(2, 20, 832, 1024, 192, 10000, 30000), figures_of(2, 20, 192, 1024, 192, 30000, 30000)},
         .limits = pair_no_band, .moves = true, .weight = {54, 10}, .experts = {192, 192}},
        {.what = "a plan already under its floors does not move", .world = 2,
         .held = {.epoch = 9, .experts = {192, 192}, .weight = {62, 2}},
         .figures = {figures_of(2, 20, 832, 1024, 192, 10000, 30000), figures_of(2, 20, 192, 1024, 192, 30000, 30000)},
         .limits = pair_no_band, .moves = false, .weight = {62, 2}, .experts = {192, 192}},
        {.what = "three ranks: rows move from the last rank to the first, experts to both lower edges", .world = 3,
         .held = {.epoch = 1, .experts = {160, 128, 96}, .weight = {24, 20, 20}},
         .figures = {figures_of(2, 20, 3600, 9600, 160, 48000, 60000), figures_of(2, 20, 3000, 9600, 128, 60000, 40000),
                     figures_of(2, 20, 3000, 9600, 96, 86000, 40000)},
         .limits = three, .moves = true, .weight = {28, 20, 16}, .experts = {150, 130, 104}},
        {.what = "three ranks: experts at their windows' upper edges stay", .world = 3,
         .held = {.epoch = 1, .experts = {160, 128, 96}, .weight = {30, 20, 14}},
         .figures = {figures_of(2, 20, 3600, 9600, 160, 48000, 40000), figures_of(2, 20, 3000, 9600, 128, 60000, 40000),
                     figures_of(2, 20, 3000, 9600, 96, 86000, 60000)},
         .limits = three, .moves = false, .weight = {30, 20, 14}, .experts = {160, 128, 96}},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) check_case(&cases[i]);
}

static void check_launch(void) {
    const struct {
        uint32_t weight[2], experts[2];
        uint8_t want[2];
    } launches[] = {
        {{45, 19}, {297, 87}, {45, 19}},
        {{2, 1}, {256, 128}, {43, 21}},
        {{1000, 1}, {383, 1}, {63, 1}},
    };
    for (size_t i = 0; i < sizeof(launches) / sizeof(*launches); i++) {
        ds4_rows_plan plan;
        ds4_rows_plan_launch(2, launches[i].weight, launches[i].experts, &plan);
        if (plan.epoch != 0 || plan.weight[0] != launches[i].want[0] || plan.weight[1] != launches[i].want[1] ||
            plan.experts[0] != launches[i].experts[0] || plan.experts[1] != launches[i].experts[1])
            fail("the launch's tables as the plan before any figure", "the weights or the experts are wrong");
    }
}

static void check_carry(void) {
    for (uint32_t world = 2; world <= RANKS; world++) {
        ds4_rows_carry by_rank[RANKS];
        memset(by_rank, 0, sizeof(by_rank));
        for (uint32_t r = 0; r < world; r++) {
            by_rank[r].figures = figures_of(4, 20, 1000u + r, 8192, 100u + r, 60000u + r, 30000u + r);
            by_rank[r].plan = (ds4_rows_plan){.epoch = 7, .experts = {200, 100, 84}, .weight = {30, 20, 14}};
        }
        char said[640] = "";
        for (uint32_t me = 0; me < world; me++)
            if (!ds4_rows_carry_agrees(by_rank, world, me, said, sizeof(said)))
                fail("ranks holding one plan", "a rank refused it");
        by_rank[world - 1u].plan.epoch = 8;
        by_rank[world - 1u].plan.weight[0] = 31;
        by_rank[world - 1u].plan.weight[world - 1u]--;
        for (uint32_t me = 0; me < world; me++) {
            said[0] = '\0';
            if (ds4_rows_carry_agrees(by_rank, world, me, said, sizeof(said)))
                fail("a rank holding another plan", "a rank computed on");
            else if (!strstr(said, "epoch 7") || !strstr(said, "epoch 8"))
                fail("a rank holding another plan", "the line does not name both plans");
        }
        by_rank[world - 1u].plan = by_rank[0].plan;
        by_rank[world - 1u].figures.chunk = 5;
        for (uint32_t me = 0; me < world; me++)
            if (ds4_rows_carry_agrees(by_rank, world, me, said, sizeof(said)))
                fail("a rank at another chunk of the prompt", "a rank computed on");
    }
}

static void check_limits(void) {
    const ds4_rows_limits base = {
        .world = 2, .n_expert = N_EXPERT, .floor_rows = {160, 160},
        .window_first = {0, 281}, .window_count = {297, 103},
    };
    ds4_rows_limits same = base, suffix = base, window = base;
    same.floor_rows[5] = 7;
    suffix.floor_rows[0] = 3470;
    window.window_count[0] = 300;
    if (ds4_rows_limits_word(&base) != ds4_rows_limits_word(&same))
        fail("limits alike on the world's ranks", "their words differ");
    if (ds4_rows_limits_word(&base) == ds4_rows_limits_word(&suffix))
        fail("a rank given another tail floor", "its word is the other ranks'");
    if (ds4_rows_limits_word(&base) == ds4_rows_limits_word(&window))
        fail("a rank given another expert window", "its word is the other ranks'");
    for (uint32_t world = 2; world <= RANKS; world++) {
        ds4_rows_carry by_rank[RANKS];
        memset(by_rank, 0, sizeof(by_rank));
        for (uint32_t r = 0; r < world; r++) by_rank[r].limits = ds4_rows_limits_word(&base);
        for (uint32_t me = 0; me < world; me++) {
            uint32_t other = me;
            if (!ds4_rows_limits_agree(by_rank, world, me, &other))
                fail("ranks with one set of limits", "a rank would not follow");
        }
        by_rank[world - 1u].limits = ds4_rows_limits_word(&suffix);
        for (uint32_t me = 0; me < world; me++) {
            uint32_t other = me;
            if (ds4_rows_limits_agree(by_rank, world, me, &other))
                fail("a rank with other limits", "a rank would move its plan");
            else if (other >= world || by_rank[other].limits == by_rank[me].limits)
                fail("a rank with other limits", "the rank named is not one that differs");
        }
    }
}
static void check_tp_drop(void) {
    uint32_t permille = 0;
    if (ds4_tp_drop_due(800, 1, 1000, 1, 0, &permille) || permille != 800)
        fail("a healthy chunk", "800 permille dropped or read wrong");
    if (!ds4_tp_drop_due(2000, 1, 1000, 1, 0, &permille) || permille != 2000)
        fail("a chunk at the line", "2000 permille did not drop");
    if (ds4_tp_drop_due(1999, 1, 1000, 1, 0, &permille) || permille != 1999)
        fail("a chunk under the line", "1999 permille dropped");
    if (ds4_tp_drop_due(1000, 3, 1000, 5, 0, &permille) || permille)
        fail("a short remainder chunk", "a smaller size class was judged");
    if (ds4_tp_drop_due(1000, 1, 0, 1, 0, &permille) || permille)
        fail("no reference", "a zero reference was judged");
    if (ds4_tp_drop_due(1000, 1, 1000, 0, 0, &permille) || permille)
        fail("no reference rows", "a zero reference rows was judged");
    if (ds4_tp_drop_due(1000, 0, 1000, 1, 0, &permille) || permille)
        fail("no rows", "a zero-row chunk was judged");
    if (!ds4_tp_drop_due(UINT64_MAX, 1, 1, 1, 0, &permille) || permille != UINT32_MAX)
        fail("huge values", "the permille wrapped");
    if (!ds4_tp_drop_due(1, 1, 1000, 1, 1, &permille) || permille != 1)
        fail("a line of one", "a thousandth did not drop");
    if (ds4_tp_drop_due(1, 1, 1001, 1, 1, &permille) || permille)
        fail("a line of one", "below a thousandth dropped");
}

int main(void) {
    check_rule();
    check_launch();
    check_carry();
    check_limits();
    check_tp_drop();
    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("prefill follow: the rule's targets, steps, dead bands, floors and windows at two and three ranks, "
           "the launch's plan, the carried plan's check, the limits every rank must share, and the drop's line, "
           "size class and 128-bit arithmetic: ok\n");
    return 0;
}
