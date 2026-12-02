#ifndef DS4_SUPERVISOR_REGISTRY_H
#define DS4_SUPERVISOR_REGISTRY_H

#include <stdbool.h>
#include <stddef.h>

#define REG_VALUE_MAX 512
#define REG_TITLE_MAX 240

typedef struct reg_pair {
    char *key;
    char *value;
    struct reg_pair *next;
} reg_pair;

typedef struct {
    char *id;
    reg_pair *pairs;
} reg_entry;

typedef struct {
    reg_entry *entries;
    int count;
} registry;

bool registry_load(registry *r, const char *path);
bool registry_load_text(registry *r, const char *text);
void registry_free(registry *r);
const reg_entry *registry_get(const registry *r, const char *id);
const char *registry_value(const reg_entry *e, const char *key);
bool registry_append(const char *path, const char *id, const char *model, int ctx);
bool registry_put(const char *path, const char *id, const reg_pair *pairs);
typedef enum { REGISTRY_FILE_OK, REGISTRY_FILE_CHANGED, REGISTRY_FILE_ERROR } registry_file_result;
registry_file_result registry_rebind_file(const char *path, const char *id, const char *model,
                                         const char *key, const char *expected, const char *replacement);
bool registry_remove(const char *path, const char *id);

#endif
