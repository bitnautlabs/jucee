#ifndef SUP_ACCESS_H

#define SUP_ACCESS_H

#include "shared.h"

bool method_writes(const char *m);
void api_key_path(char *out, size_t cap);
bool api_key_read(char out[API_KEY_MAX + 1]);
bool api_key_valid(const char *k);
bool api_key_write(const char *k);
void api_key_message(buf *b, long epoch);
bool api_key_unseal(const char *body, long epoch, char out[API_KEY_MAX + 1]);
bool api_key_ok(const char *given);
bool c2_token_make(const char *label, long long exp, char *out, size_t cap);
bool c2_token_ok(const char *label, const char *tok);
bool c2_bearer_ok(void);
bool c2_cookie_ok(void);
bool c2_open(const char *method, const char *path);
bool api_key_set_everywhere(const char *k, bool *made_cluster, int *told, int *others);
void hex_of(const uint8_t *p, size_t n, char *out);
const char *content_type_for(const char *path);
bool path_has_parent(const char *rel);
bool origin_on_this_network(const char *origin);
bool host_is_this_machine(const char *host_port);

#endif
