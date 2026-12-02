#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ds4_qwen_config.h"

static int failures;

static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
}

static float plain_freq(uint32_t i, uint32_t rope_dim, double theta) {
    return (float)pow(theta, -2.0 * (double)i / (double)rope_dim);
}

static void qwen4_reference(uint32_t n_rot, double base, uint32_t native_ctx,
                            double factor, float freq[32], float *mscale) {
    const uint32_t half = n_rot / 2u;
    const bool yarn = factor > 1.0 && native_ctx > 0;
    double low = 0.0, high = 0.0;
    if (yarn) {
        low = fmax(0.0, floor(n_rot * log(native_ctx / (32.0 * 2.0 * M_PI)) / (2.0 * log(base))));
        high = fmin((double)n_rot - 1.0, ceil(n_rot * log(native_ctx / (2.0 * M_PI)) / (2.0 * log(base))));
        if (high == low) high += 0.001;
    }
    for (uint32_t i = 0; i < 32u; i++) {
        double f = i < half ? pow(base, -2.0 * (double)i / (double)n_rot) : 0.0;
        if (yarn && i < half) {
            const double extrap = 1.0 - fmin(1.0, fmax(0.0, ((double)i - low) / (high - low)));
            f = (f / factor) * (1.0 - extrap) + f * extrap;
        }
        freq[i] = (float)f;
    }
    *mscale = yarn ? (float)(0.1 * log(factor) + 1.0) : 1.0f;
}

static void test_plain_when_not_asked(void) {
    const uint32_t rope = 64, native = 262144;
    const double theta = 1e7;
    float freq[QW_CFG_MAX_ROPE_PAIRS];
    float mscale;

    const struct { double factor; uint32_t native; double base; const char *why; } off[] = {
        { 0.0, native, theta, "factor unset" },
        { 1.0, native, theta, "factor 1 is not an extension" },
        { 0.5, native, theta, "factor below 1 is not an extension" },
        { 2.0, 0,      theta, "no declared native window" },
        { 2.0, native, 1.0,   "degenerate base" },
    };
    for (size_t c = 0; c < sizeof off / sizeof off[0]; c++) {
        mscale = ds4_qwen_yarn_freq_table(rope, (float)off[c].base,
                                          off[c].native, off[c].factor, freq);
        int same = (mscale == 1.0f);
        for (uint32_t i = 0; i < rope / 2u; i++)
            if (freq[i] != plain_freq(i, rope, off[c].base)) same = 0;
        char label[96];
        snprintf(label, sizeof label, "%s leaves plain rope", off[c].why);
        ok(same, label);
        char pred[96];
        snprintf(pred, sizeof pred, "%s is not enabled", off[c].why);
        ok(!ds4_qwen_yarn_enabled(off[c].native, (float)off[c].base,
                                  off[c].factor), pred);
    }

    ok(ds4_qwen_yarn_enabled(native, (float)theta, 2.0),
       "a factor over a declared window is enabled");
}

static void test_band_split(void) {
    const uint32_t rope = 64, native = 262144;
    const double theta = 1e7;
    const double factor = 2.0;
    float freq[QW_CFG_MAX_ROPE_PAIRS];
    const float mscale = ds4_qwen_yarn_freq_table(rope, (float)theta, native,
                                                  factor, freq);

    ok(mscale == (float)(0.1 * log(factor) + 1.0),
       "magnitude scale is 0.1*ln(factor)+1");

    ok(freq[0] == plain_freq(0, rope, theta),
       "lowest pair is not stretched");
    ok(freq[rope / 2u - 1u] == plain_freq(rope / 2u - 1u, rope, theta) / (float)factor,
       "highest pair is divided by the factor");

    int monotone = 1;
    for (uint32_t i = 1; i < rope / 2u; i++)
        if (freq[i] > freq[i - 1]) monotone = 0;
    ok(monotone, "pairs stay non-increasing");

    int tail_zero = 1;
    for (uint32_t i = rope / 2u; i < QW_CFG_MAX_ROPE_PAIRS; i++)
        if (freq[i] != 0.0f) tail_zero = 0;
    ok(tail_zero, "pairs beyond rope_dim/2 are zeroed");
}

static void test_matches_target_recipe(void) {
    const uint32_t rope = 64;
    const double theta = 1e7;
    const double factors[] = { 1.5, 2.0, 4.0 };
    const uint32_t windows[] = { 32768, 131072, 262144 };

    for (size_t f = 0; f < sizeof factors / sizeof factors[0]; f++) {
        for (size_t w = 0; w < sizeof windows / sizeof windows[0]; w++) {
            float got[QW_CFG_MAX_ROPE_PAIRS], want[QW_CFG_MAX_ROPE_PAIRS];
            float gm, wm;
            gm = ds4_qwen_yarn_freq_table(rope, (float)theta, windows[w],
                                          factors[f], got);
            qwen4_reference(rope, theta, windows[w], factors[f], want, &wm);
            int same = (gm == wm) && !memcmp(got, want, sizeof got);
            char label[128];
            snprintf(label, sizeof label,
                     "matches the qwen4 recipe at factor %g / window %u",
                     factors[f], windows[w]);
            ok(same, label);
        }
    }
}

static void test_pair_width(void) {
    float freq[QW_CFG_MAX_ROPE_PAIRS];
    const float mscale = ds4_qwen_yarn_freq_table(32, 1e7f, 262144, 2.0, freq);
    int tail_zero = 1;
    for (uint32_t i = 16; i < QW_CFG_MAX_ROPE_PAIRS; i++)
        if (freq[i] != 0.0f) tail_zero = 0;
    ok(tail_zero && mscale > 1.0f,
       "a narrower rotary width fills only its own pairs");
}

static void test_factor_for_limit(void) {
    ok(ds4_qwen_yarn_factor_for_limit(262144, 262144) == 1.0,
       "a limit at the native window needs no stretch");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 131072) == 1.0,
       "a smaller limit needs no stretch");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 262145) == 2.0,
       "one position past native rounds up to a whole factor");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 393216) == 2.0,
       "DeepSeek Think Max's 393216 gets factor 2");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 524288) == 2.0,
       "exactly double is factor 2");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 524289) == 3.0,
       "past double rounds up again");
    ok(ds4_qwen_yarn_factor_for_limit(262144, 1048576) == 4.0,
       "1M gets factor 4");
    ok(ds4_qwen_yarn_factor_for_limit(0, 1048576) == 1.0,
       "an unknown native window never scales");

    int covers = 1;
    for (uint32_t limit = 262145u; limit < 1100000u; limit += 7777u) {
        const double f = ds4_qwen_yarn_factor_for_limit(262144u, limit);
        if (f * 262144.0 < (double)limit) covers = 0;
    }
    ok(covers, "every derived factor covers the limit it was sized for");
}

int main(void) {
    test_plain_when_not_asked();
    test_band_split();
    test_matches_target_recipe();
    test_pair_width();
    test_factor_for_limit();
    if (failures) {
        printf("\n%d failure(s)\n", failures);
        return 1;
    }
    printf("\nall draft YaRN checks passed\n");
    return 0;
}
