#ifndef DS4_SUPERVISOR_COMMON_H
#define DS4_SUPERVISOR_COMMON_H

#include <stdbool.h>

#define DS4_DEFAULT_PORT 47291
#define SESSIONS_BY_DEFAULT 2

void log_line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

#define ARGV_MAX 256

typedef struct {
    char *word[ARGV_MAX];
    int count;
} argv_list;

bool argv_add(argv_list *v, const char *word);
void argv_add_pair(argv_list *v, const char *flag, const char *value);
void argv_free(argv_list *v);
bool argv_remove_last(argv_list *v, const char *word);
void argv_add_words(argv_list *v, const char *text);
void argv_add_host_port(argv_list *v, const char *flag, const char *value);

#endif
