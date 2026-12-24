#ifndef DS4_MODEL_ACCESS_H
#define DS4_MODEL_ACCESS_H

#include <stdint.h>

#include "ds4_qwen_config.h"

typedef struct ds4_aux_model ds4_aux_model;

typedef struct {
    uint32_t ndim;
    uint64_t dim[4];
    uint32_t type;
    uint64_t offset;
    uint64_t elements;
    uint64_t bytes;
} ds4_aux_tensor_info;

ds4_aux_model *ds4_aux_model_open_qwen35(const char *path,
                                         int metal_mapping);
void ds4_aux_model_close(ds4_aux_model *model);
int ds4_qwen_config_read(const ds4_aux_model *model, ds4_qwen_config *cfg);

const void *ds4_aux_model_map(const ds4_aux_model *model);
uint64_t ds4_aux_model_size(const ds4_aux_model *model);
uint64_t ds4_aux_model_data_offset(const ds4_aux_model *model);
uint64_t ds4_aux_model_max_tensor_bytes(const ds4_aux_model *model);
int ds4_aux_model_tensor(const ds4_aux_model *model, const char *name,
                         ds4_aux_tensor_info *info);
int ds4_aux_model_u32(const ds4_aux_model *model, const char *key,
                      uint32_t *value);
int ds4_aux_model_u64(const ds4_aux_model *model, const char *key,
                      uint64_t *value);
int ds4_aux_model_f32(const ds4_aux_model *model, const char *key,
                      float *value);
int ds4_aux_model_u32_array(const ds4_aux_model *model, const char *key,
                            uint32_t *values, uint32_t count);

#endif
