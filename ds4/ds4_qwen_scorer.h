#ifndef DS4_QWEN_SCORER_H
#define DS4_QWEN_SCORER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    DS4_QWEN_SYNTAX_AUTO = 0,
    DS4_QWEN_SYNTAX_DEEPSEEK = 1,
    DS4_QWEN_SYNTAX_GLM = 2,
    DS4_QWEN_SYNTAX_QWEN = 3,
    DS4_QWEN_SYNTAX_HY4 = 4,
} ds4_qwen_syntax;

typedef enum {
    DS4_QWEN_ROLE_SYSTEM = 0,
    DS4_QWEN_ROLE_USER = 1,
    DS4_QWEN_ROLE_ASSISTANT = 2,
} ds4_qwen_role;

typedef struct {
    ds4_qwen_role role;
    const char *content;
    size_t content_len;
    size_t target_start;
    size_t target_end;
    bool pinned;
    size_t draft_start;
    size_t draft_end;
    int *draft_token_indices;
    int n_draft_tokens;
} ds4_qwen_message;

typedef struct {
    char *system;
    ds4_qwen_message *messages;
    int n_messages;
    int cap;
    const char *format;
} ds4_qwen_parsed;

int ds4_qwen_parse_target(const char *prompt, const char *plain_system,
                          ds4_qwen_syntax syntax, ds4_qwen_parsed *parsed);

void ds4_qwen_parsed_free(ds4_qwen_parsed *parsed);

int ds4_qwen_draft_map(const char *model_path, const char *target_prompt,
                       ds4_qwen_parsed *parsed,
                       int **out_ids, int *out_n_ids,
                       size_t *out_stable_tokens, char **out_rendered,
                       uint64_t **out_token_starts,
                       uint64_t **out_token_ends);

void ds4_qwen_draft_map_free(int *ids, char *rendered);

size_t ds4_qwen_commit_boundary(const ds4_qwen_parsed *parsed,
                                const uint64_t *token_ends, int n_tokens,
                                size_t protect_prefix_bytes);

typedef struct {
    int message;
    int token_start;
    int token_end;
    size_t text_start;
    size_t text_end;
    float score;
    bool forced;
} ds4_qwen_chunk;

typedef struct {
    ds4_qwen_chunk *chunks;
    int n_chunks;
    int *selected_chunks;
    int n_selected;
    int *forced_chunks;
    int n_forced;
    size_t *span_starts;
    size_t *span_ends;
    int n_spans;
    char *compressed;
    size_t compressed_len;
    int source_tokens;
} ds4_qwen_selection;

int ds4_qwen_select(const char *prompt,
                    const ds4_qwen_parsed *parsed,
                    const uint64_t *token_starts,
                    const uint64_t *token_ends,
                    const float *importance,
                    int n_tokens,
                    size_t protect_prefix_bytes,
                    const size_t *protected_starts,
                    const size_t *protected_ends,
                    size_t protected_count,
                    bool last_message_only,
                    int pool,
                    int chunk_size,
                    float keep,
                    const char *delimiter,
                    ds4_qwen_selection *selection);

void ds4_qwen_selection_free(ds4_qwen_selection *selection);

#endif
