#ifndef SUP_SHARE_H
#define SUP_SHARE_H

#include "shared.h"

#define SHARE_SCRUBBER "1.2.0"

void share_export(int fd, const char *method, const char *id, const char *body);
void share_send(int fd, const char *method, const char *id, const char *body);
void share_auto(const char *id);
void share_sweep_start(void);
void share_forget(const char *id);
void share_upload_json(const char *id, buf *b);

#endif
