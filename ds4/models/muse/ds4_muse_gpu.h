#ifndef DS4_MUSE_GPU_H
#define DS4_MUSE_GPU_H

#include <stdint.h>

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

int ds4_gpu_muse_logit_softcap_tensor(ds4_gpu_tensor *x, uint64_t n, float scale, float cap);

#ifdef __cplusplus
}
#endif
#endif
