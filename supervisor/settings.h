#ifndef SUP_SETTINGS_H

#define SUP_SETTINGS_H

#include "shared.h"

extern const setting_def g_settings[47];
extern const engine_setting g_engine_settings[18];
extern char g_engine_values[ENGINE_SETTING_COUNT][256];
extern pthread_mutex_t g_engine_mu;

const char *kv(const reg_entry *e, const char *key);
bool hf_token_read(char *out, size_t cap);
bool hf_token_write(const char *token);
void sampling_canonical(const char *in, bool count_only, char *out, size_t cap);
void engine_settings_load(void);
void engine_settings_save(void);
const char *machine_setting_locked(void *ctx, const char *key);
void engine_setting_copy(const char *key, char *out, size_t cap);
void payload_engine_settings(buf *b);
bool setting_travels(const setting_def *d);
bool register_model(const char *id, const char *path, const char *settings);
bool setting_is_off(const char *v);
bool community_upload_off(const char *v);
long community_upload_policy_epoch(void);
long community_upload_policy_commit(void);
bool community_upload_policy_accept(bool off, long epoch);
void setting_value(const char *body, const setting_def *d, char *out, size_t cap);
char *support_beside(const char *model_path);
char *dspark_beside(const char *model_path, const char *arch);
char *dflash_beside(const char *model_path, const char *arch);
bool blend_mode_ok(const char *v);
bool blend_entry_p(const reg_entry *e);
void entry_file_path(const char *value, char *out, size_t cap);
int entry_files(const registry *reg, const reg_entry *e, entry_file *out,
                       int cap);
bool package_memory_for(const char *id, int *macs, int *gb);
const package_meta *package_for(const char *id);
const package_meta *package_at(size_t i);
bool package_replaces_file(const char *id, const char *role, const char *filename);
const char *package_replaced_by(const char *role, const char *filename, char *id_out, size_t id_cap);
int package_replaces_for(const char *id, const char *role, char out[][256], int cap);
bool package_is_replaced_file(const char *filename);
const catalog_item *catalog_find(const catalog_item *items, int count, const char *id);
const catalog_item *catalog_lock(int *count);
const catalog_item *catalog_lock_with_parked(int *count);
void catalog_unlock(void);
bool catalog_has_extra(const catalog_item *it, const char *file);
int vision_candidates_read(vision_candidate **out);
char *vision_by_header(const char *model_value,
                              const vision_candidate *list, int count);
bool header_admits_vision(const char *model_value);
void blend_entry_json(buf *b, const reg_entry *e, registry *reg);
bool entry_companion_key(const char *key);
bool entry_companion_here(const char *value);
typedef struct {
    char model[MAX_PATH_LEN];
    char attachment[MAX_PATH_LEN];
} companion_binding;
int companion_target(const char *id, const char *main, const char *key, const char *file,
                     companion_binding *binding, char *why, size_t why_cap);
int companion_bind(const char *id, const char *key, const char *landed,
                   const companion_binding *binding, const struct stat *confirmed, char *why, size_t why_cap);
bool entry_missing_companions(const reg_entry *e, unsigned files, buf *out, char *first, size_t cap);
const char *model_setting(void *ctx, const char *key);
int ttl_effective_seconds(const char *model_ttl);
char *sampling_filled(const char *method, const char *path, const char *body,
                             size_t blen, size_t *out_len);
bool flag_is_known(const char *a);

#endif
