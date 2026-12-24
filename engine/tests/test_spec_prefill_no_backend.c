#include <stdio.h>
#include <string.h>

#include "ds4_spec_prefill.h"

static int failures;

static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    ok(ds4_spec_prefill_native_backend() == NULL,
       "native accessor resolves to NULL without the lifecycle object");

    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    char *argv[1] = { (char *)"--spec-prefill" };
    int idx = 0;
    char err[256] = "";
    ok(ds4_spec_prefill_parse_cli_arg(argv[0], &idx, 1, argv, &o,
                                      err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_MATCHED && o.enabled,
       "--spec-prefill parses on the no-backend link");

    ds4_spec_prefill_resolve_paths(&o);
    ok(!o.enabled, "resolve_paths disables an unlinked backend");

    o.enabled = true;
    static const char prompt[] = "the target must see exactly these bytes";
    for (int i = 0; i < 3; i++) {
        char *compressed = (char *)0x1;
        ds4_spec_prefill_stats st;
        err[0] = 0;
        ds4_spec_prefill_result rc = ds4_spec_prefill_compress(
            &o, prompt, NULL, &compressed, &st, err, sizeof err);
        ok(rc == DS4_SPEC_PREFILL_OK && compressed == NULL &&
           st.skipped && st.backend_unavailable,
           "compress fails open with unchanged prompt");
    }

    ds4_spec_prefill_shutdown();
    ds4_spec_prefill_shutdown();
    ok(1, "double shutdown with no resident handle is safe");

    printf("\n%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
