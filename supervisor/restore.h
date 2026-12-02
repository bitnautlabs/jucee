#ifndef SUP_RESTORE_H
#define SUP_RESTORE_H

#include "shared.h"

#define RESTORE_PATH "/restore-check/"

void restore_identify_supervisor(void);
bool restore_answer(int fd, const char *method, const char *path, const char *query, const char *body, size_t blen);

#endif
