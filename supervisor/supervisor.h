#ifndef SUP_SUPERVISOR_H

#define SUP_SUPERVISOR_H

#include "shared.h"

extern config g_cfg;
extern char g_dl_state_path[MAX_PATH_LEN];
extern double g_proc_started;
extern __thread char request_origin[256];
extern __thread char request_agent[128];
extern __thread char request_client[48];
extern __thread char request_app_token[80];
extern __thread char request_signature[256];
extern __thread char request_proof_nonce[40];
extern __thread char request_authorization[160];
extern __thread char request_cookie[1024];
extern __thread long long request_range_from;
extern __thread long long request_range_to;
extern __thread char request_id[96];
extern __thread bool request_wants_timings;

#endif
