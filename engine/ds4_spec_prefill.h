#ifndef DS4_SPEC_PREFILL_H
#define DS4_SPEC_PREFILL_H

#include <stdbool.h>
#include <stddef.h>

#define DS4_SPEC_PREFILL_PATH_MAX 4096
#define DS4_SPEC_PREFILL_DELIMITER_MAX 256

typedef bool (*ds4_spec_prefill_cancel_fn)(void *ud);

typedef enum {
    DS4_SPEC_PREFILL_SYNTAX_AUTO = 0,
    DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK,
    DS4_SPEC_PREFILL_SYNTAX_GLM,
    DS4_SPEC_PREFILL_SYNTAX_QWEN,
    DS4_SPEC_PREFILL_SYNTAX_HY4,
} ds4_spec_prefill_syntax;

typedef struct {
    size_t start;
    size_t end;
} ds4_spec_prefill_protected_range;

size_t ds4_spec_prefill_coding_ranges(const char *text, size_t len,
    const char *focus, size_t focus_len, size_t budget,
    ds4_spec_prefill_protected_range *out, size_t capacity);

typedef struct {
    bool enabled;
    double keep;
    int chunk;
    int lookahead;
    int pool;
    int draft_batch;
    int draft_context;
    int target_context;
    bool draft_context_set;
    size_t min_bytes;
    size_t max_bytes;
    char delimiter[DS4_SPEC_PREFILL_DELIMITER_MAX];
    bool last_message_only;
    bool exclude_system_from_draft;
    ds4_spec_prefill_syntax syntax;
    size_t protect_prefix_bytes;
    const ds4_spec_prefill_protected_range *protected_ranges;
    size_t protected_range_count;
    ds4_spec_prefill_cancel_fn cancel;
    void *cancel_ud;
    int slot_key;
    char draft_model[DS4_SPEC_PREFILL_PATH_MAX];
} ds4_spec_prefill_options;

typedef struct {
    bool skipped;
    bool over_max;
    size_t input_bytes;
    size_t source_bytes;
    size_t output_bytes;
    double seconds;
    bool backend_unavailable;
} ds4_spec_prefill_stats;

typedef enum {
    DS4_SPEC_PREFILL_OK = 0,
    DS4_SPEC_PREFILL_ERROR = 1,
    DS4_SPEC_PREFILL_CANCELLED = 2,
} ds4_spec_prefill_result;

typedef enum {
    DS4_SPEC_TOKENIZERS_MATCH = 0,
    DS4_SPEC_TOKENIZERS_CROSS_FAMILY,
    DS4_SPEC_TOKENIZERS_MISMATCH,
    DS4_SPEC_TOKENIZERS_UNKNOWN,
} ds4_spec_tokenizer_check;

ds4_spec_tokenizer_check ds4_spec_prefill_check_tokenizers(
    const char *draft_model, const char *target_model,
    char *msg, size_t msglen);

typedef struct {
    int abi;
    void *(*open)(const ds4_spec_prefill_options *opt, char *err, size_t errlen);
    ds4_spec_prefill_result (*run)(void *backend,
                                   const ds4_spec_prefill_options *opt,
                                   const char *prompt,
                                   const char *system,
                                   char **compressed,
                                   ds4_spec_prefill_stats *stats,
                                   char *err, size_t errlen);
    void (*invalidate)(void *backend);
    void (*close)(void *backend);
} ds4_spec_prefill_backend_ops;

#define DS4_SPEC_NATIVE_ABI_VERSION 1

const ds4_spec_prefill_backend_ops *ds4_spec_prefill_native_backend(void);

typedef enum {
    DS4_SPEC_PREFILL_CLI_NO_MATCH = 0,
    DS4_SPEC_PREFILL_CLI_MATCHED,
    DS4_SPEC_PREFILL_CLI_ERROR,
} ds4_spec_prefill_cli_result;

void ds4_spec_prefill_options_init(ds4_spec_prefill_options *opt);

void ds4_spec_prefill_resolve_paths(ds4_spec_prefill_options *opt);

ds4_spec_prefill_cli_result ds4_spec_prefill_parse_cli_arg(
    const char *arg,
    int *index,
    int argc,
    char **argv,
    ds4_spec_prefill_options *opt,
    char *err,
    size_t errlen);

size_t ds4_spec_prefill_source_bytes_for_syntax(
    ds4_spec_prefill_syntax syntax, const char *prompt);

size_t ds4_spec_prefill_source_bytes(const char *prompt);

size_t ds4_spec_prefill_eligible_bytes(
    const ds4_spec_prefill_options *opt,
    const char *prompt);

ds4_spec_prefill_result ds4_spec_prefill_compress(
    const ds4_spec_prefill_options *opt,
    const char *prompt,
    const char *system,
    char **compressed,
    ds4_spec_prefill_stats *stats,
    char *err,
    size_t errlen);

void ds4_spec_prefill_shutdown(void);

bool ds4_spec_prefill_tokenizer_gate(const ds4_spec_prefill_options *opt,
                                     const char *target_model,
                                     char *msg, size_t msglen);

#endif
