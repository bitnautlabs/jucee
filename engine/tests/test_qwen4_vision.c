#include "ds4.h"

#include <stdio.h>
#include <stdlib.h>

int ds4_qwen4_vision_dump(const char *vision_path, const char *image_path, const char *out_path,
                          uint32_t min_image_tokens, uint32_t max_image_tokens);

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s mmproj.gguf image out.bin [min_tokens max_tokens]\n", argv[0]);
        return 2;
    }
    const uint32_t min_tokens = argc > 4 ? (uint32_t)atoi(argv[4]) : 64u;
    const uint32_t max_tokens = argc > 5 ? (uint32_t)atoi(argv[5]) : 1024u;
    return ds4_qwen4_vision_dump(argv[1], argv[2], argv[3], min_tokens, max_tokens) ? 0 : 1;
}
