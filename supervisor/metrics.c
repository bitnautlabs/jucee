#define _DARWIN_C_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <libproc.h>
#include <dns_sd.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <SystemConfiguration/SystemConfiguration.h>
#include <netinet/in.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <net/if_media.h>
#include <CommonCrypto/CommonDigest.h>
#include <CommonCrypto/CommonHMAC.h>
#include <Security/Security.h>
#include <pwd.h>
#include <net/if_mib.h>
#include <net/route.h>
#include <net/if_dl.h>
#include <net/if_var.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <limits.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "common.h"
#include "engine.h"
#include "gguf.h"
#include "registry.h"
#include "json.h"
#include "planner.h"

#include "metrics.h"

#include "launch.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

#define CPU_SAMPLE_MIN_SECONDS 0.4

#define SENSOR_SAMPLE_MIN_SECONDS 1.0

typedef struct { uint32_t data_size, data_type; uint8_t data_attributes; } smc_key_info;

typedef struct {
    uint32_t key;
    smc_vers vers;
    smc_plimit plimit;
    smc_key_info key_info;
    uint8_t result, status, data8;
    uint32_t data32;
    uint8_t bytes[32];
} smc_key_data;

#define SMC_SELECTOR 2

#define SMC_CMD_READ_BYTES 5

#define SMC_CMD_READ_INDEX 8

#define SMC_CMD_READ_KEYINFO 9

static io_connect_t g_smc_conn = 0;

static bool g_smc_tried = false;

#define SMC_TEMP_KEYS_MAX 48

static char g_cpu_keys[SMC_TEMP_KEYS_MAX][5];

static int g_cpu_key_n = 0;

static char g_gpu_keys[SMC_TEMP_KEYS_MAX][5];

static int g_gpu_key_n = 0;

static bool g_temp_keys_looked = false;

static void * g_ioreport_lib = NULL;

static bool g_ioreport_tried = false;

static io_report_subscription g_ioreport_sub = NULL;

static CFMutableDictionaryRef g_ioreport_chan = NULL;

static CFDictionaryRef g_ioreport_prev = NULL;

static double g_ioreport_prev_at = 0.0;

static CFMutableDictionaryRef (* p_ioreport_group)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);

static io_report_subscription (* p_ioreport_subscribe)(CFTypeRef, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);

static CFDictionaryRef (* p_ioreport_samples)(io_report_subscription, CFMutableDictionaryRef, CFTypeRef);

static CFDictionaryRef (* p_ioreport_delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);

static CFStringRef (* p_ioreport_channel_name)(CFDictionaryRef);

static CFStringRef (* p_ioreport_unit)(CFDictionaryRef);

static int64_t (* p_ioreport_value)(CFDictionaryRef, int32_t);

#define GPU_CLOCK_STATES_MAX 64
#define GPU_CLAMP_ACTIVE_MIN 0.15
#define GPU_CLAMP_BOOST_FRAC 0.70
#define GPU_CLAMP_ACTUAL_MAX_FRAC 0.35
#define GPU_CLAMP_CLTM_MIN 0.15
#define GPU_CLAMP_CLTM_ACTIVE_SHARE 0.50
#define GPU_CLAMP_COOL_MAX_C 65.0
#define GPU_CLAMP_LATCH_SAMPLES 6
#define GPU_CLAMP_CLEAR_SAMPLES 2
#define GPU_CLAMP_CLEAR_MHZ_FRAC 0.55
#define GPU_CLAMP_CLTM_CLEAR_MAX 0.05
#define GPU_CLAMP_IDLE_EXPIRE_S 30.0

typedef struct {
    double gpu_mhz;
    double gpu_active_frac;
    double boost_mhz;
    double cltm_frac;
    bool have_boost;
    bool have_cltm;
} ioreport_gpu_sample;

typedef struct {
    bool clamped;
    bool synthetic_clock;
    int clamp_streak;
    int clear_streak;
    double clock_mhz;
    double max_mhz;
    double temp_c;
    double last_clamped_at;
} gpu_clamp_state;

static double g_gpu_clock_mhz[GPU_CLOCK_STATES_MAX];
static int g_gpu_clock_states;
static pthread_mutex_t g_sensors_mu = PTHREAD_MUTEX_INITIALIZER;
static gpu_clamp_state g_gpu_clamp = { false, false, 0, 0, -1.0, -1.0, -1.0, 0.0 };
static int32_t (*p_ioreport_state_count)(CFDictionaryRef);
static CFStringRef (*p_ioreport_state_name)(CFDictionaryRef, int32_t);
static int64_t (*p_ioreport_residency)(CFDictionaryRef, int32_t);

#define CLIENT_SLOTS 32

typedef struct {
    pthread_mutex_t mu;
    unsigned long long next;
    int n;
    struct {
        unsigned long long seq;
        int claimed;
        char client[48];
        char agent[128];
    } slot[CLIENT_SLOTS];
} sup_g_clients;

static sup_g_clients g_clients = {.mu = PTHREAD_MUTEX_INITIALIZER};

#define CLIENT_MAX 64

static pthread_mutex_t g_clients_mu = PTHREAD_MUTEX_INITIALIZER;

static int g_client_count = 0;

void node_load(void);
void chip_hw_estimate(const char *chip, int cores_in, int *cores_out, double *bw_out);
double cpu_usage_percent(void);
static void node_read_product(void);
static void node_read_gpu_hw(void);
double gpu_usage_percent(void);
static uint32_t smc_fourcc(const char *k);
static bool smc_open(void);
static bool smc_call(const smc_key_data *in, smc_key_data *out);
static bool smc_key_info_of(uint32_t key, smc_key_info *info);
static bool smc_key_bytes(uint32_t key, const smc_key_info *info, uint8_t *dst, size_t n);
static bool smc_float(const char *key, double *out);
static void smc_find_temp_keys(void);
static bool smc_temp_avg(const char keys[][5], int n, double *out);
static bool ioreport_open(void);
static double energy_to_watts(double value, const char *unit, double seconds);
static bool ioreport_power(double *cpu_w, double *gpu_w, double *other_w, ioreport_gpu_sample *gpu_out);
void sensors_read(sensor_readings *out);
bool gpu_clamped_read(double *clock_mhz, double *max_mhz, double *temp_c);
static void metrics_sample_locked(double at, double tps, double tokens, double seconds);
static int context_bucket(double tokens);
static void history_append_locked(const request_record *r);
static open_request *metrics_open_by_state_id_locked(const char *id);
static void metrics_note_engine_open(const char *id, const char *kind);
void metrics_note_engine_record(const char *json);
static void metrics_recent_locked(const request_record *r);
static void metrics_sample_memory_locked(double at, double tokens, int decoding);
static void metrics_finish_locked(open_request *q, const request_record *rec, double at, int ok, const char *error);
static open_request *metrics_open_request_locked(unsigned long long id);
static const open_request *metrics_newest_open_locked(void);
unsigned metrics_begin_session(void);
unsigned metrics_session_now(void);
void answer_begins(void);
void answer_ends(void);
void sends_move(int by);
unsigned long long client_arrive(void);
void client_leave(unsigned long long seq);
static void client_claim(char *client, size_t client_cap, char *agent, size_t agent_cap);
void metrics_engine_gone(unsigned session);
void metrics_note(const engine_line *ev, unsigned session);
void metrics_note_engine_progress(uint64_t work, uint64_t prefill, uint64_t decode);
int metrics_open_requests(void);
void metrics_record_json(buf *b, const request_record *r);
void metrics_json(buf *b);
bool clients_enter(void);
void clients_leave(void);
void clients_refresh(void);

void node_load(void) {
    char path[MAX_PATH_LEN], dir[MAX_PATH_LEN];
    state_dir(dir, sizeof(dir));
    state_file(dir, "node.json", path, sizeof(path));
    memset(&g_node, 0, sizeof(g_node));

    FILE *f = fopen(path, "r");
    if (f) {
        char text[4096];
        size_t n = fread(text, 1, sizeof(text) - 1, f);
        fclose(f);
        text[n] = '\0';
        const char *keys[] = {"nodeId", "friendlyName", "modelId", "chipId", "osVersion"};
        char *dsts[] = {g_node.node_id, g_node.friendly_name, g_node.model_id,
                        g_node.chip_id, g_node.os_version};
        size_t caps[] = {sizeof(g_node.node_id), sizeof(g_node.friendly_name),
                         sizeof(g_node.model_id), sizeof(g_node.chip_id),
                         sizeof(g_node.os_version)};
        for (size_t i = 0; i < 5; i++) {
            char needle[64];
            snprintf(needle, sizeof(needle), "\"%s\"", keys[i]);
            const char *at = strstr(text, needle);
            if (!at) continue;
            at = strchr(at + strlen(needle), ':');
            if (!at) continue;
            at = strchr(at, '"');
            if (!at) continue;
            at++;
            size_t j = 0;
            while (*at && *at != '"' && j + 1 < caps[i]) dsts[i][j++] = *at++;
            dsts[i][j] = '\0';
        }
        g_node.identity_persisted = g_node.node_id[0] != '\0';
    }

    if (!g_node.node_id[0]) {
        unsigned char bytes[8];
        arc4random_buf(bytes, sizeof(bytes));
        for (size_t i = 0; i < sizeof(bytes); i++)
            snprintf(g_node.node_id + i * 2, 3, "%02x", bytes[i]);
        g_node.identity_persisted = false;
        char tmp[MAX_PATH_LEN];
        snprintf(tmp, sizeof(tmp), "%s.tmp", path);
        FILE *out = fopen(tmp, "w");
        if (out) {
            const bool wrote = fprintf(out, "{\"nodeId\":\"%s\"}\n", g_node.node_id) > 0;
            if (fclose(out) == 0 && wrote && rename(tmp, path) == 0)
                g_node.identity_persisted = true;
            else
                unlink(tmp);
        }
    }
    if (!g_node.friendly_name[0]) {
        char name[128] = "";
        FILE *p = popen("scutil --get ComputerName 2>/dev/null", "r");
        if (p) {
            if (fgets(name, sizeof(name), p)) {
                name[strcspn(name, "\n")] = '\0';
            }
            pclose(p);
        }
        snprintf(g_node.friendly_name, sizeof(g_node.friendly_name), "%s",
                 name[0] ? name : "this machine");
    }
    if (!g_node.model_id[0]) sysctl_str("hw.model", g_node.model_id, sizeof(g_node.model_id));
    if (!g_node.chip_id[0])
        sysctl_str("machdep.cpu.brand_string", g_node.chip_id, sizeof(g_node.chip_id));
    if (!g_node.os_version[0]) {
        char v[32] = "";
        FILE *p = popen("sw_vers -productVersion 2>/dev/null", "r");
        if (p) {
            if (fgets(v, sizeof(v), p)) v[strcspn(v, "\n")] = '\0';
            pclose(p);
        }
        snprintf(g_node.os_version, sizeof(g_node.os_version), "%s", v);
    }
    node_read_product();
    node_read_gpu_hw();
}

double cpu_usage_percent(void) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static host_cpu_load_info_data_t prev;
    static bool have_prev = false;
    static double prev_at = 0.0;
    static double last = -1.0;

    host_cpu_load_info_data_t now;
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t kr = host_statistics(host, HOST_CPU_LOAD_INFO,
                                       (host_info_t)&now, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr != KERN_SUCCESS) return -1.0;
    const double at = now_sec();

    pthread_mutex_lock(&mu);
    double out = last;
    if (have_prev && at - prev_at >= CPU_SAMPLE_MIN_SECONDS) {
        uint64_t busy = 0, total = 0;
        for (int i = 0; i < CPU_STATE_MAX; i++) {
            const uint32_t delta = now.cpu_ticks[i] - prev.cpu_ticks[i];
            total += delta;
            if (i != CPU_STATE_IDLE) busy += delta;
        }
        if (total > 0) {
            last = 100.0 * (double)busy / (double)total;
            out = last;
        }
    }
    prev = now;
    prev_at = at;
    have_prev = true;
    pthread_mutex_unlock(&mu);
    return out;
}

static void node_read_product(void) {
    g_node.product_name[0] = '\0';
    io_registry_entry_t product = IORegistryEntryFromPath(IO_MAIN_PORT, "IODeviceTree:/product");
    if (product == MACH_PORT_NULL) return;
    CFTypeRef v = IORegistryEntryCreateCFProperty(product, CFSTR("product-name"),
                                                  kCFAllocatorDefault, 0);
    IOObjectRelease(product);
    if (!v) return;
    if (CFGetTypeID(v) == CFDataGetTypeID()) {
        const CFIndex n = CFDataGetLength((CFDataRef)v);
        const UInt8 *bytes = CFDataGetBytePtr((CFDataRef)v);
        size_t at = 0;
        for (CFIndex i = 0; i < n && at + 1 < sizeof(g_node.product_name); i++) {
            if (!bytes[i]) break;
            g_node.product_name[at++] = (char)bytes[i];
        }
        g_node.product_name[at] = '\0';
    } else if (CFGetTypeID(v) == CFStringGetTypeID()) {
        CFStringGetCString((CFStringRef)v, g_node.product_name, sizeof(g_node.product_name),
                           kCFStringEncodingUTF8);
    }
    CFRelease(v);
}

void chip_hw_estimate(const char *chip, int cores_in, int *cores_out, double *bw_out) {
    int cores = cores_in > 0 ? cores_in : 0;
    double bw = 0.0;
    const char *m = chip ? strstr(chip, "Apple M") : NULL;
    if (m) {
        int gen = 0;
        const char *p = m + 7;
        while (*p >= '0' && *p <= '9') { gen = gen * 10 + (*p - '0'); p++; }
        const bool ultra = strstr(p, "Ultra") != NULL;
        const bool max_tier = !ultra && strstr(p, "Max") != NULL;
        const bool pro = !ultra && !max_tier && strstr(p, "Pro") != NULL;
        if (gen >= 5) {
            if (ultra) { if (!cores) cores = 80; bw = 1228.8; }
            else if (max_tier) { if (!cores) cores = 40; bw = (cores > 0 && cores <= 32) ? 491.5 : 614.4; }
            else if (pro) { if (!cores) cores = 20; bw = 307.2; }
            else { if (!cores) cores = 10; bw = 153.6; }
        } else if (gen == 4) {
            if (ultra) { if (!cores) cores = 80; bw = 1092.0; }
            else if (max_tier) { if (!cores) cores = 40; bw = (cores > 0 && cores <= 32) ? 410.0 : 546.0; }
            else if (pro) { if (!cores) cores = 20; bw = 273.0; }
            else { if (!cores) cores = 10; bw = 120.0; }
        } else if (gen == 3) {
            if (ultra) { if (!cores) cores = 80; bw = 819.2; }
            else if (max_tier) { if (!cores) cores = 40; bw = (cores > 0 && cores <= 30) ? 300.0 : 400.0; }
            else if (pro) { if (!cores) cores = 18; bw = 150.0; }
            else { if (!cores) cores = 10; bw = 100.0; }
        } else if (gen == 2) {
            if (ultra) { if (!cores) cores = 76; bw = 800.0; }
            else if (max_tier) { if (!cores) cores = 38; bw = 400.0; }
            else if (pro) { if (!cores) cores = 19; bw = 200.0; }
            else { if (!cores) cores = 10; bw = 100.0; }
        } else if (gen == 1) {
            if (ultra) { if (!cores) cores = 64; bw = 800.0; }
            else if (max_tier) { if (!cores) cores = 32; bw = 400.0; }
            else if (pro) { if (!cores) cores = 16; bw = 200.0; }
            else { if (!cores) cores = 8; bw = 68.25; }
        }
    }
    if (cores_out) *cores_out = cores;
    if (bw_out) *bw_out = bw;
}

static void node_read_gpu_hw(void) {
    int cores = 0;
    io_service_t accel = IOServiceGetMatchingService(IO_MAIN_PORT, IOServiceMatching("IOAccelerator"));
    if (accel != MACH_PORT_NULL) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(accel, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) {
                int val = 0;
                if (CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &val) && val > 0)
                    cores = val;
            }
            CFRelease(v);
        }
        IOObjectRelease(accel);
    }
    chip_hw_estimate(g_node.chip_id, cores, &g_node.gpu_cores, &g_node.mem_bw_gbs);
}

double gpu_usage_percent(void) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static io_service_t accelerator = 0;
    static bool looked = false;
    static double last = -1.0;
    static double last_at = 0.0;

    const double at = now_sec();
    pthread_mutex_lock(&mu);
    if (at - last_at < GPU_SAMPLE_MIN_SECONDS) {
        const double cached = last;
        pthread_mutex_unlock(&mu);
        return cached;
    }
    last_at = at;
    if (!looked) {
        looked = true;
        io_iterator_t found = 0;
        if (IOServiceGetMatchingServices(IO_MAIN_PORT,
                                         IOServiceMatching("IOAccelerator"),
                                         &found) == KERN_SUCCESS) {
            accelerator = IOIteratorNext(found);
            IOObjectRelease(found);
        }
    }
    double out = -1.0;
    if (accelerator) {
        CFTypeRef stats = IORegistryEntryCreateCFProperty(
            accelerator, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (stats) {
            if (CFGetTypeID(stats) == CFDictionaryGetTypeID()) {
                static const char *keys[] = {
                    "Device Utilization %",
                    "GPU Core Utilization",
                    "Renderer Utilization %",
                };
                for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]) && out < 0; i++) {
                    CFStringRef key = CFStringCreateWithCString(
                        kCFAllocatorDefault, keys[i], kCFStringEncodingUTF8);
                    if (!key) continue;
                    CFTypeRef value = CFDictionaryGetValue((CFDictionaryRef)stats, key);
                    CFRelease(key);
                    if (value && CFGetTypeID(value) == CFNumberGetTypeID()) {
                        int percent = 0;
                        if (CFNumberGetValue((CFNumberRef)value, kCFNumberIntType, &percent))
                            out = (double)percent;
                    }
                }
            }
            CFRelease(stats);
        }
    }
    last = out;
    pthread_mutex_unlock(&mu);
    return out;
}

static uint32_t smc_fourcc(const char *k) {
    return ((uint32_t)(uint8_t)k[0] << 24) | ((uint32_t)(uint8_t)k[1] << 16)
         | ((uint32_t)(uint8_t)k[2] << 8) | (uint32_t)(uint8_t)k[3];
}

static bool smc_open(void) {
    if (g_smc_tried) return g_smc_conn != 0;
    g_smc_tried = true;
    io_iterator_t found = 0;
    if (IOServiceGetMatchingServices(IO_MAIN_PORT, IOServiceMatching("AppleSMC"),
                                     &found) != KERN_SUCCESS) return false;
    io_service_t service;
    while ((service = IOIteratorNext(found))) {
        io_name_t name = "";
        IORegistryEntryGetName(service, name);
        if (strcmp(name, "AppleSMCKeysEndpoint") == 0) {
            if (IOServiceOpen(service, mach_task_self(), 0, &g_smc_conn) != KERN_SUCCESS)
                g_smc_conn = 0;
        }
        IOObjectRelease(service);
        if (g_smc_conn) break;
    }
    IOObjectRelease(found);
    return g_smc_conn != 0;
}

static bool smc_call(const smc_key_data *in, smc_key_data *out) {
    size_t out_len = sizeof(*out);
    memset(out, 0, sizeof(*out));
    if (IOConnectCallStructMethod(g_smc_conn, SMC_SELECTOR, in, sizeof(*in),
                                  out, &out_len) != KERN_SUCCESS) return false;
    return out->result == 0;
}

static bool smc_key_info_of(uint32_t key, smc_key_info *info) {
    smc_key_data in, out;
    memset(&in, 0, sizeof(in));
    in.key = key;
    in.data8 = SMC_CMD_READ_KEYINFO;
    if (!smc_call(&in, &out)) return false;
    *info = out.key_info;
    return true;
}

static bool smc_key_bytes(uint32_t key, const smc_key_info *info, uint8_t *dst, size_t n) {
    smc_key_data in, out;
    memset(&in, 0, sizeof(in));
    in.key = key;
    in.data8 = SMC_CMD_READ_BYTES;
    in.key_info = *info;
    if (!smc_call(&in, &out)) return false;
    const size_t take = info->data_size < n ? info->data_size : n;
    memcpy(dst, out.bytes, take);
    return true;
}

static bool smc_float(const char *key, double *out) {
    if (!smc_open()) return false;
    const uint32_t code = smc_fourcc(key);
    smc_key_info info;
    if (!smc_key_info_of(code, &info)) return false;
    if (info.data_size != 4 || info.data_type != smc_fourcc("flt ")) return false;
    uint8_t raw[4];
    if (!smc_key_bytes(code, &info, raw, 4)) return false;
    float value;
    memcpy(&value, raw, sizeof(value));
    if (!(value > 0.0f) || !(value < 1.0e6f)) return false;
    *out = (double)value;
    return true;
}

static void smc_find_temp_keys(void) {
    if (g_temp_keys_looked) return;
    g_temp_keys_looked = true;
    if (!smc_open()) return;
    const uint32_t count_key = smc_fourcc("#KEY");
    smc_key_info info;
    uint8_t count_bytes[4];
    if (!smc_key_info_of(count_key, &info) || info.data_size != 4) return;
    if (!smc_key_bytes(count_key, &info, count_bytes, 4)) return;
    const uint32_t count = ((uint32_t)count_bytes[0] << 24) | ((uint32_t)count_bytes[1] << 16)
                         | ((uint32_t)count_bytes[2] << 8) | (uint32_t)count_bytes[3];
    for (uint32_t i = 0; i < count; i++) {
        smc_key_data in, out;
        memset(&in, 0, sizeof(in));
        in.data8 = SMC_CMD_READ_INDEX;
        in.data32 = i;
        if (!smc_call(&in, &out)) continue;
        char name[5];
        name[0] = (char)(out.key >> 24);
        name[1] = (char)(out.key >> 16);
        name[2] = (char)(out.key >> 8);
        name[3] = (char)out.key;
        name[4] = '\0';
        const bool cpu = strncmp(name, "Tp", 2) == 0 || strncmp(name, "Te", 2) == 0
                      || strncmp(name, "Ts", 2) == 0;
        const bool gpu = strncmp(name, "Tg", 2) == 0;
        if (!cpu && !gpu) continue;
        double value;
        if (!smc_float(name, &value)) continue;
        if (cpu && g_cpu_key_n < SMC_TEMP_KEYS_MAX) memcpy(g_cpu_keys[g_cpu_key_n++], name, 5);
        if (gpu && g_gpu_key_n < SMC_TEMP_KEYS_MAX) memcpy(g_gpu_keys[g_gpu_key_n++], name, 5);
    }
}

static bool smc_temp_avg(const char keys[][5], int n, double *out) {
    double sum = 0.0;
    int used = 0;
    for (int i = 0; i < n; i++) {
        double value;
        if (!smc_float(keys[i], &value)) continue;
        if (value <= 0.0 || value > 150.0) continue;
        sum += value;
        used++;
    }
    if (!used) return false;
    *out = sum / (double)used;
    return true;
}

static void gpu_clock_read_states(void) {
    io_service_t pmgr = IOServiceGetMatchingService(IO_MAIN_PORT, IOServiceNameMatching("pmgr"));
    if (!pmgr) return;
    CFTypeRef value = IORegistryEntryCreateCFProperty(pmgr, CFSTR("voltage-states9"),
                                                       kCFAllocatorDefault, 0);
    IOObjectRelease(pmgr);
    if (!value) return;
    if (CFGetTypeID(value) == CFDataGetTypeID()) {
        const CFDataRef data = (CFDataRef)value;
        const CFIndex bytes = CFDataGetLength(data);
        const UInt8 *p = CFDataGetBytePtr(data);
        if (bytes >= 16 && bytes % 8 == 0 && bytes / 8 <= GPU_CLOCK_STATES_MAX) {
            const int n = (int)(bytes / 8);
            for (int i = 0; i < n; i++, p += 8) {
                const uint32_t hz = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                g_gpu_clock_mhz[i] = (double)hz / 1.0e6;
            }
            if (g_gpu_clock_mhz[0] == 0.0 && g_gpu_clock_mhz[1] > 0.0)
                g_gpu_clock_states = n;
        }
    }
    CFRelease(value);
}

static void ioreport_merge_gpu_subgroup(
    void (*merge)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef),
    CFStringRef subgroup) {
    CFMutableDictionaryRef group = p_ioreport_group(CFSTR("GPU Stats"), subgroup, 0, 0, 0);
    if (!group) return;
    merge(g_ioreport_chan, group, NULL);
    CFRelease(group);
}

static void ioreport_add_gpu_clock(void) {
    void (*merge)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef) = NULL;
    *(void **)(&merge) = dlsym(g_ioreport_lib, "IOReportMergeChannels");
    *(void **)(&p_ioreport_state_count) = dlsym(g_ioreport_lib, "IOReportStateGetCount");
    *(void **)(&p_ioreport_state_name) = dlsym(g_ioreport_lib, "IOReportStateGetNameForIndex");
    *(void **)(&p_ioreport_residency) = dlsym(g_ioreport_lib, "IOReportStateGetResidency");
    if (!merge || !p_ioreport_state_count || !p_ioreport_state_name || !p_ioreport_residency) return;
    gpu_clock_read_states();
    if (!g_gpu_clock_states) return;
    ioreport_merge_gpu_subgroup(merge, CFSTR("GPU Performance States"));
    ioreport_merge_gpu_subgroup(merge, CFSTR("GPU Boost Controller Performance States"));
    ioreport_merge_gpu_subgroup(merge, CFSTR("CLTM-induced GPU Performance States"));
}

static bool ioreport_open(void) {
    if (g_ioreport_tried) return g_ioreport_sub != NULL;
    g_ioreport_tried = true;
    g_ioreport_lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
    if (!g_ioreport_lib) return false;
    *(void **)(&p_ioreport_group) = dlsym(g_ioreport_lib, "IOReportCopyChannelsInGroup");
    *(void **)(&p_ioreport_subscribe) = dlsym(g_ioreport_lib, "IOReportCreateSubscription");
    *(void **)(&p_ioreport_samples) = dlsym(g_ioreport_lib, "IOReportCreateSamples");
    *(void **)(&p_ioreport_delta) = dlsym(g_ioreport_lib, "IOReportCreateSamplesDelta");
    *(void **)(&p_ioreport_channel_name) = dlsym(g_ioreport_lib, "IOReportChannelGetChannelName");
    *(void **)(&p_ioreport_unit) = dlsym(g_ioreport_lib, "IOReportChannelGetUnitLabel");
    *(void **)(&p_ioreport_value) = dlsym(g_ioreport_lib, "IOReportSimpleGetIntegerValue");
    if (!p_ioreport_group || !p_ioreport_subscribe || !p_ioreport_samples
        || !p_ioreport_delta || !p_ioreport_channel_name || !p_ioreport_unit
        || !p_ioreport_value) return false;
    g_ioreport_chan = p_ioreport_group(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!g_ioreport_chan) return false;
    ioreport_add_gpu_clock();
    CFMutableDictionaryRef subbed = NULL;
    g_ioreport_sub = p_ioreport_subscribe(NULL, g_ioreport_chan, &subbed, 0, NULL);
    return g_ioreport_sub != NULL;
}

static double energy_to_watts(double value, const char *unit, double seconds) {
    if (!(seconds > 0.0)) return 0.0;
    const double watts = value / seconds;
    if (strcmp(unit, "mJ") == 0) return watts / 1.0e3;
    if (strcmp(unit, "uJ") == 0) return watts / 1.0e6;
    if (strcmp(unit, "nJ") == 0) return watts / 1.0e9;
    return -1.0;
}

static double gpu_clock_max_mhz(void) {
    double best = -1.0;
    for (int i = 1; i < g_gpu_clock_states; i++) {
        if (g_gpu_clock_mhz[i] > best) best = g_gpu_clock_mhz[i];
    }
    return best;
}

static bool ioreport_gpu_clock_sample(CFDictionaryRef item, double *mhz_out, double *active_frac_out) {
    *mhz_out = -1.0;
    *active_frac_out = 0.0;
    if (!g_gpu_clock_states) return false;
    const int n = p_ioreport_state_count(item);
    if (n < g_gpu_clock_states || n > GPU_CLOCK_STATES_MAX) return false;
    int state = 1;
    double total = 0.0, active = 0.0, weighted = 0.0;
    for (int i = 0; i < n; i++) {
        CFStringRef name = p_ioreport_state_name(item, i);
        if (!name) return false;
        const int64_t ticks = p_ioreport_residency(item, i);
        if (ticks < 0) return false;
        total += (double)ticks;
        if (CFEqual(name, CFSTR("OFF")) || CFEqual(name, CFSTR("IDLE")) ||
            CFEqual(name, CFSTR("DOWN")) || CFEqual(name, CFSTR("NO_CLTM"))) continue;
        const double mhz = state < g_gpu_clock_states ? g_gpu_clock_mhz[state] : 0.0;
        if (ticks > 0 && mhz <= 0.0) return false;
        active += (double)ticks;
        weighted += mhz * (double)ticks;
        state++;
    }
    if (state < g_gpu_clock_states) return false;
    if (total > 0.0) *active_frac_out = active / total;
    if (active > 0.0) *mhz_out = weighted / active;
    return true;
}

static bool ioreport_gpu_cltm_fraction(CFDictionaryRef item, double *cltm_frac_out) {
    *cltm_frac_out = 0.0;
    const int n = p_ioreport_state_count(item);
    if (n <= 0 || n > GPU_CLOCK_STATES_MAX) return false;
    double total = 0.0, no_cltm = 0.0;
    bool have_no_cltm = false;
    for (int i = 0; i < n; i++) {
        CFStringRef name = p_ioreport_state_name(item, i);
        if (!name) return false;
        const int64_t ticks = p_ioreport_residency(item, i);
        if (ticks < 0) return false;
        total += (double)ticks;
        if (CFEqual(name, CFSTR("NO_CLTM"))) {
            have_no_cltm = true;
            no_cltm += (double)ticks;
        }
    }
    if (!have_no_cltm || total <= 0.0) return false;
    *cltm_frac_out = (total - no_cltm) / total;
    return true;
}

static void gpu_clamp_reset_locked(void) {
    g_gpu_clamp.clamped = false;
    g_gpu_clamp.synthetic_clock = false;
    g_gpu_clamp.clamp_streak = 0;
    g_gpu_clamp.clear_streak = 0;
    g_gpu_clamp.clock_mhz = -1.0;
    g_gpu_clamp.max_mhz = -1.0;
    g_gpu_clamp.temp_c = -1.0;
    g_gpu_clamp.last_clamped_at = 0.0;
}

static void gpu_clamp_observe(const ioreport_gpu_sample *sample, double max_mhz, double gpu_temp_c,
                              double at, bool synthetic_clock) {
    if (max_mhz <= 0.0 || !sample->have_boost || !sample->have_cltm) return;
    if (sample->gpu_active_frac < GPU_CLAMP_ACTIVE_MIN) {
        g_gpu_clamp.clamp_streak = 0;
        if (g_gpu_clamp.clamped && g_gpu_clamp.last_clamped_at > 0.0 &&
            (at - g_gpu_clamp.last_clamped_at) >= GPU_CLAMP_IDLE_EXPIRE_S) {
            log_line("gpu: GPU clock clamp cleared after %.0fs idle",
                     at - g_gpu_clamp.last_clamped_at);
            gpu_clamp_reset_locked();
        }
        return;
    }
    const bool cool = gpu_temp_c < 0.0 || gpu_temp_c < GPU_CLAMP_COOL_MAX_C;
    const bool clamped_now = cool
        && sample->boost_mhz >= max_mhz * GPU_CLAMP_BOOST_FRAC
        && sample->gpu_mhz > 0.0
        && sample->gpu_mhz <= max_mhz * GPU_CLAMP_ACTUAL_MAX_FRAC
        && sample->cltm_frac >= GPU_CLAMP_CLTM_MIN
        && sample->cltm_frac >= sample->gpu_active_frac * GPU_CLAMP_CLTM_ACTIVE_SHARE;
    const bool healthy_now = sample->gpu_mhz >= max_mhz * GPU_CLAMP_CLEAR_MHZ_FRAC
        || (sample->gpu_mhz > 0.0 && sample->cltm_frac <= GPU_CLAMP_CLTM_CLEAR_MAX);
    if (clamped_now) {
        g_gpu_clamp.clear_streak = 0;
        if (g_gpu_clamp.clamped) {
            g_gpu_clamp.clock_mhz = sample->gpu_mhz;
            g_gpu_clamp.max_mhz = max_mhz;
            g_gpu_clamp.temp_c = gpu_temp_c;
            g_gpu_clamp.last_clamped_at = at;
            g_gpu_clamp.synthetic_clock = synthetic_clock;
        } else if (++g_gpu_clamp.clamp_streak >= GPU_CLAMP_LATCH_SAMPLES) {
            log_line("gpu: macOS thermal controller clamped GPU to %.0f MHz (max %.0f MHz, %.1f C)",
                     sample->gpu_mhz, max_mhz, gpu_temp_c);
            g_gpu_clamp.clamped = true;
            g_gpu_clamp.clock_mhz = sample->gpu_mhz;
            g_gpu_clamp.max_mhz = max_mhz;
            g_gpu_clamp.temp_c = gpu_temp_c;
            g_gpu_clamp.last_clamped_at = at;
            g_gpu_clamp.synthetic_clock = synthetic_clock;
        }
    } else if (healthy_now) {
        g_gpu_clamp.clamp_streak = 0;
        if (g_gpu_clamp.clamped && ++g_gpu_clamp.clear_streak >= GPU_CLAMP_CLEAR_SAMPLES) {
            log_line("gpu: GPU clock clamp cleared (%.0f MHz of %.0f MHz)",
                     sample->gpu_mhz, max_mhz);
            gpu_clamp_reset_locked();
        }
    } else {
        g_gpu_clamp.clamp_streak = 0;
        g_gpu_clamp.clear_streak = 0;
        if (g_gpu_clamp.clamped && g_gpu_clamp.last_clamped_at > 0.0 &&
            (at - g_gpu_clamp.last_clamped_at) >= GPU_CLAMP_IDLE_EXPIRE_S) {
            log_line("gpu: GPU clock clamp expired after %.0fs without cool floor clamp",
                     at - g_gpu_clamp.last_clamped_at);
            gpu_clamp_reset_locked();
        }
    }
}

static bool ioreport_power(double *cpu_w, double *gpu_w, double *other_w, ioreport_gpu_sample *gpu_out) {
    gpu_out->gpu_mhz = -1.0;
    gpu_out->gpu_active_frac = 0.0;
    gpu_out->boost_mhz = -1.0;
    gpu_out->cltm_frac = 0.0;
    gpu_out->have_boost = false;
    gpu_out->have_cltm = false;
    if (!ioreport_open()) return false;
    CFDictionaryRef now = p_ioreport_samples(g_ioreport_sub, g_ioreport_chan, NULL);
    if (!now) return false;
    const double at = now_sec();
    if (!g_ioreport_prev) {
        g_ioreport_prev = now;
        g_ioreport_prev_at = at;
        return false;
    }
    const double seconds = at - g_ioreport_prev_at;
    CFDictionaryRef diff = p_ioreport_delta(g_ioreport_prev, now, NULL);
    CFRelease(g_ioreport_prev);
    g_ioreport_prev = now;
    g_ioreport_prev_at = at;
    if (!diff) return false;
    CFTypeRef channels = CFDictionaryGetValue(diff, CFSTR("IOReportChannels"));
    if (!channels || CFGetTypeID(channels) != CFArrayGetTypeID()) {
        CFRelease(diff);
        return false;
    }
    const CFIndex n = CFArrayGetCount((CFArrayRef)channels);
    double cpu = 0.0, gpu = 0.0, other = 0.0;
    bool any = false;
    for (CFIndex i = 0; i < n; i++) {
        CFDictionaryRef item = (CFDictionaryRef)CFArrayGetValueAtIndex((CFArrayRef)channels, i);
        if (!item || CFGetTypeID(item) != CFDictionaryGetTypeID()) continue;
        char name[64] = "", unit[16] = "";
        CFStringRef name_ref = p_ioreport_channel_name(item);
        if (name_ref && CFEqual(name_ref, CFSTR("GPUPH"))) {
            ioreport_gpu_clock_sample(item, &gpu_out->gpu_mhz, &gpu_out->gpu_active_frac);
            continue;
        }
        if (name_ref && CFEqual(name_ref, CFSTR("BSTGPUPH"))) {
            double boost_active = 0.0;
            gpu_out->have_boost = ioreport_gpu_clock_sample(item, &gpu_out->boost_mhz, &boost_active);
            continue;
        }
        if (name_ref && CFEqual(name_ref, CFSTR("GPU_CLTM"))) {
            gpu_out->have_cltm = ioreport_gpu_cltm_fraction(item, &gpu_out->cltm_frac);
            continue;
        }
        CFStringRef unit_ref = p_ioreport_unit(item);
        if (name_ref) CFStringGetCString(name_ref, name, sizeof(name), kCFStringEncodingUTF8);
        if (unit_ref) CFStringGetCString(unit_ref, unit, sizeof(unit), kCFStringEncodingUTF8);
        const int64_t raw = p_ioreport_value(item, 0);
        const double watts = energy_to_watts((double)raw, unit, seconds);
        if (watts < 0.0) continue;
        any = true;
        const size_t len = strlen(name);
        if (strcmp(name, "GPU Energy") == 0) gpu += watts;
        else if (len >= 10 && strcmp(name + len - 10, "CPU Energy") == 0) cpu += watts;
        else if (strncmp(name, "ANE", 3) == 0) other += watts;
        else if (strncmp(name, "DRAM", 4) == 0) other += watts;
        else if (strncmp(name, "GPU SRAM", 8) == 0) other += watts;
    }
    CFRelease(diff);
    if (!any) return false;
    *cpu_w = cpu;
    *gpu_w = gpu;
    *other_w = other;
    return true;
}

static const char *gpu_clamp_test_file(void) {
    if (strcmp(g_cfg.host, "127.0.0.1") != 0) return NULL;
    const char *p = getenv("JUCEE_TEST_GPU_CLAMP_FILE");
    return (p && p[0]) ? p : NULL;
}

void sensors_read(sensor_readings *out) {
    static sensor_readings last = { -1, -1, -1, -1, -1, -1 };
    static double last_at = 0.0;
    static bool have_last = false;

    const double at = now_sec();
    pthread_mutex_lock(&g_sensors_mu);
    if (have_last && at - last_at < SENSOR_SAMPLE_MIN_SECONDS) {
        *out = last;
        pthread_mutex_unlock(&g_sensors_mu);
        return;
    }
    last_at = at;
    have_last = true;

    double cpu_w = -1.0, gpu_w = -1.0, other_w = -1.0;
    ioreport_gpu_sample gpu_sample;
    last.gpu_clock_mhz = -1.0;
    const bool have_ioreport = ioreport_power(&cpu_w, &gpu_w, &other_w, &gpu_sample);
    if (have_ioreport) {
        last.cpu_w = cpu_w;
        last.gpu_w = gpu_w;
        last.gpu_clock_mhz = gpu_sample.gpu_mhz;
    }
    double pstr = -1.0;
    if (smc_float("PSTR", &pstr) || smc_float("PD0R", &pstr)) last.power_w = pstr;
    else if (cpu_w >= 0.0 || gpu_w >= 0.0) {
        const double total = (cpu_w > 0 ? cpu_w : 0.0) + (gpu_w > 0 ? gpu_w : 0.0)
                           + (other_w > 0 ? other_w : 0.0);
        last.power_w = total > 0.0 ? total : -1.0;
    } else {
        last.power_w = -1.0;
    }
    if (last.cpu_w >= 0.0 || last.gpu_w >= 0.0) {
        const double parts = (last.cpu_w > 0 ? last.cpu_w : 0.0)
                           + (last.gpu_w > 0 ? last.gpu_w : 0.0);
        if (parts > 0.0 && parts > last.power_w) last.power_w = parts;
    }

    smc_find_temp_keys();
    double temp = -1.0;
    if (smc_temp_avg(g_cpu_keys, g_cpu_key_n, &temp)) last.cpu_temp_c = temp;
    if (smc_temp_avg(g_gpu_keys, g_gpu_key_n, &temp)) last.gpu_temp_c = temp;
    if (have_ioreport && !gpu_clamp_test_file())
        gpu_clamp_observe(&gpu_sample, gpu_clock_max_mhz(), last.gpu_temp_c, at, false);

    *out = last;
    pthread_mutex_unlock(&g_sensors_mu);
}

bool gpu_clamped_read(double *clock_mhz, double *max_mhz, double *temp_c) {
    const double at = now_sec();
    pthread_mutex_lock(&g_sensors_mu);
    const char *test_clamp = gpu_clamp_test_file();
    if (test_clamp) {
        static FILE *test_fp;
        static bool test_opened;
        if (!test_opened) {
            test_opened = true;
            test_fp = fopen(test_clamp, "r");
        }
        char line[256];
        double tmax = 0.0, tgpu = 0.0, tact = 0.0, tboost = 0.0, tcltm = 0.0, ttemp = -1.0, tat = 0.0;
        if (test_fp && fgets(line, sizeof(line), test_fp) &&
            sscanf(line, "%lf %lf %lf %lf %lf %lf %lf",
                   &tmax, &tgpu, &tact, &tboost, &tcltm, &ttemp, &tat) == 7) {
            ioreport_gpu_sample s = { tgpu, tact, tboost, tcltm, true, true };
            gpu_clamp_observe(&s, tmax, ttemp, tat, true);
        }
    }
    if (g_gpu_clamp.clamped && !g_gpu_clamp.synthetic_clock && g_gpu_clamp.last_clamped_at > 0.0 &&
        (at - g_gpu_clamp.last_clamped_at) >= GPU_CLAMP_IDLE_EXPIRE_S) {
        log_line("gpu: GPU clock clamp expired after %.0fs without clamped load",
                 at - g_gpu_clamp.last_clamped_at);
        gpu_clamp_reset_locked();
    }
    const bool clamped = g_gpu_clamp.clamped;
    if (clamped) {
        if (clock_mhz) *clock_mhz = g_gpu_clamp.clock_mhz;
        if (max_mhz) *max_mhz = g_gpu_clamp.max_mhz;
        if (temp_c) *temp_c = g_gpu_clamp.temp_c;
    }
    pthread_mutex_unlock(&g_sensors_mu);
    return clamped;
}

static void metrics_sample_locked(double at, double tps, double tokens, double seconds) {
    int slot = g_metrics.samples_n < METRIC_SAMPLES ? g_metrics.samples_n : 0;
    if (g_metrics.samples_n < METRIC_SAMPLES) g_metrics.samples_n++;
    else {
        memmove(g_metrics.samples_at, g_metrics.samples_at + 1,
                sizeof(double) * (METRIC_SAMPLES - 1));
        memmove(g_metrics.samples_tps, g_metrics.samples_tps + 1,
                sizeof(double) * (METRIC_SAMPLES - 1));
        memmove(g_metrics.samples_tokens, g_metrics.samples_tokens + 1,
                sizeof(double) * (METRIC_SAMPLES - 1));
        memmove(g_metrics.samples_seconds, g_metrics.samples_seconds + 1,
                sizeof(double) * (METRIC_SAMPLES - 1));
        slot = METRIC_SAMPLES - 1;
    }
    g_metrics.samples_at[slot] = at;
    g_metrics.samples_tps[slot] = tps;
    g_metrics.samples_tokens[slot] = tokens;
    g_metrics.samples_seconds[slot] = seconds;
}

static int context_bucket(double tokens) {
    double v = tokens >= 1024 ? tokens : 1024;
    int b = 0;
    while (v >= 2048 && b < METRIC_CONTEXT_BUCKETS - 1) { v /= 2; b++; }
    return b;
}

static void history_append_locked(const request_record *r) {
    if (g_metrics.history_n >= g_metrics.history_cap) {
        int want = g_metrics.history_cap ? g_metrics.history_cap * 2 : 256;
        if (want > METRIC_HISTORY_MAX) want = METRIC_HISTORY_MAX;
        if (want == g_metrics.history_cap) {
            const int drop = g_metrics.history_cap / 4;
            if (drop <= 0) return;
            memmove(g_metrics.history, g_metrics.history + drop,
                    sizeof(request_record) * (size_t)(g_metrics.history_n - drop));
            g_metrics.history_n -= drop;
            g_metrics.history_first += drop;
        } else {
            request_record *grown = realloc(g_metrics.history,
                                            sizeof(request_record) * (size_t)want);
            if (!grown) return;
            g_metrics.history = grown;
            g_metrics.history_cap = want;
        }
    }
    g_metrics.history[g_metrics.history_n++] = *r;
}

static open_request *metrics_open_by_state_id_locked(const char *id) {
    for (int i = 0; id && id[0] && i < g_metrics.open_requests; i++)
        if (g_metrics.open[i].state_id[0] && strcmp(g_metrics.open[i].state_id, id) == 0)
            return &g_metrics.open[i];
    return g_metrics.open_requests == 1 ? &g_metrics.open[0] : NULL;
}

static void metrics_note_engine_open(const char *id, const char *kind) {
    pthread_mutex_lock(&g_metrics.mu);
    const double at = now_sec();
    if (g_metrics.open_requests > 0) {
        open_request *last = &g_metrics.open[g_metrics.open_requests - 1];
        if (!last->state_id[0] && at - last->started < 5.0) {
            snprintf(last->state_id, sizeof(last->state_id), "%s", id);
            if (kind[0]) snprintf(last->kind, sizeof(last->kind), "%s", kind);
            last->decode_base = g_metrics.state_decode;
            last->prefill_base = g_metrics.state_prefill;
            last->decode_started = 0.0;
            last->decode_first = 0;
            pthread_mutex_unlock(&g_metrics.mu);
            return;
        }
    }
    if (g_metrics.open_requests == OPEN_REQUESTS_MAX)
        metrics_finish_locked(&g_metrics.open[0], NULL, at, 0, "more requests were open than this machine keeps");
    open_request *opened = &g_metrics.open[g_metrics.open_requests++];
    memset(opened, 0, sizeof(*opened));
    opened->started = at;
    opened->decode_base = g_metrics.state_decode;
    opened->prefill_base = g_metrics.state_prefill;
    snprintf(opened->kind, sizeof(opened->kind), "%s", kind);
    snprintf(opened->state_id, sizeof(opened->state_id), "%s", id);
    client_claim(opened->client, sizeof(opened->client), opened->agent, sizeof(opened->agent));
    pthread_mutex_unlock(&g_metrics.mu);
}

static void metrics_merge_helper(request_record *dst, int seen, double helper_ms, double leader_ms,
                                 unsigned helper_layers, unsigned leader_layers) {
    if (dst->helper_seen || !seen) return;
    dst->helper_seen = 1;
    dst->helper_ms = helper_ms;
    dst->leader_ms = leader_ms;
    dst->helper_layers = helper_layers;
    dst->leader_layers = leader_layers;
}

void metrics_note_engine_record(const char *json) {
    jv *doc = jv_parse(json);
    if (!doc) return;
    const char *phase = jv_str(jv_get(doc, "phase"));
    if (phase && strcmp(phase, "open") == 0) {
        const jv *rec = jv_get(doc, "record");
        const char *id = jv_s(jv_get(rec, "id"));
        const char *kind = jv_s(jv_get(rec, "kind"));
        metrics_note_engine_open(id ? id : "", kind ? kind : "chat");
        jv_free(doc);
        return;
    }
    if (!phase || strcmp(phase, "close") != 0) { jv_free(doc); return; }
    const jv *rec = jv_get(doc, "record");
    if (!jv_is_obj(rec)) { jv_free(doc); return; }
    request_record r;
    memset(&r, 0, sizeof(r));
    r.at = now_sec();
    r.drafts_cycles = -1;
    r.drafts_proposed = -1;
    snprintf(r.id, sizeof(r.id), "%s", jv_s(jv_get(rec, "id")) ? jv_s(jv_get(rec, "id")) : "");
    snprintf(r.kind, sizeof(r.kind), "%s", jv_s(jv_get(rec, "kind")) ? jv_s(jv_get(rec, "kind")) : "chat");
    r.prompt_tokens = (int)jv_num(jv_path(rec, "prompt.evaluated"), 0);
    r.prompt_raw = (int)jv_num(jv_path(rec, "prompt.raw"), 0);
    r.prompt_cached = (int)jv_num(jv_path(rec, "prompt.cached"), 0);
    r.completion_tokens = (int)jv_num(jv_path(rec, "decode.tokens"), 0);
    r.ttft = jv_num(jv_get(rec, "ttftSeconds"), 0.0);
    r.tps = jv_num(jv_path(rec, "decode.tps"), 0.0);
    r.decode_seconds = jv_num(jv_path(rec, "decode.seconds"), 0.0);
    r.seconds = r.ttft + r.decode_seconds;
    r.prefill_tps = jv_num(jv_path(rec, "prefill.tps"), 0.0);
    r.spec_tps = jv_num(jv_path(rec, "specPrefill.tps"), 0.0);
    r.spec_seconds = jv_num(jv_path(rec, "specPrefill.seconds"), 0.0);
    const char *scope = jv_s(jv_path(rec, "specPrefill.scope"));
    r.spec_prefill = scope[0] && strcmp(scope, "none") != 0;
    const jv *disk = jv_get(rec, "diskRowsWaitSeconds");
    if (jv_is_num(disk)) { r.disk_wait_seconds = jv_num(disk, 0.0); r.disk_wait_seen = 1; }
    const jv *drafts = jv_get(rec, "drafts");
    if (jv_is_obj(drafts) && jv_num(jv_get(drafts, "steps"), 0) > 0) {
        r.drafts_seen = 1;
        r.drafts_steps = (int)jv_num(jv_get(drafts, "steps"), 0);
        r.drafts_accepted = (int)jv_num(jv_get(drafts, "accepted"), 0);
        r.drafts_cycles = (long long)jv_num(jv_get(drafts, "cycles"), -1);
        r.drafts_proposed = (long long)jv_num(jv_get(drafts, "proposed"), -1);
    }
    const jv *helper = jv_get(rec, "helper");
    if (jv_is_obj(helper) && jv_num(jv_get(helper, "layers"), 0) > 0) {
        r.helper_seen = 1;
        r.helper_layers = (int)jv_num(jv_get(helper, "layers"), 0);
        r.helper_ms = jv_num(jv_get(helper, "msPerChunk"), 0.0);
        r.leader_layers = (int)jv_num(jv_get(helper, "leaderLayers"), 0);
        r.leader_ms = jv_num(jv_get(helper, "leaderMs"), 0.0);
    }
    r.decode_step_ms = jv_num(jv_path(rec, "decode.stepMs"), 0.0);
    const jv *batch = jv_get(rec, "batch");
    if (jv_is_obj(batch)) {
        r.batch_rows = (int)jv_num(jv_get(batch, "rows"), 0);
        r.batch_count = (int)jv_num(jv_get(batch, "count"), 0);
        const char *path = jv_s(jv_get(batch, "path"));
        if (path && strcmp(path, "none") != 0) snprintf(r.batch_path, sizeof(r.batch_path), "%s", path);
    }
    const char *finish = jv_s(jv_get(rec, "finish"));
    r.ok = !finish || strcmp(finish, "error") != 0;
    if (!r.ok) snprintf(r.error, sizeof(r.error), "generation failed");
    jv_free(doc);
    pthread_mutex_lock(&g_metrics.mu);
    open_request *opened = metrics_open_by_state_id_locked(r.id);
    if (opened) {
        if (opened->started > 0.0 && r.seconds <= 0.0) r.seconds = r.at - opened->started;
        if (!r.client[0]) snprintf(r.client, sizeof(r.client), "%s", opened->client);
        if (!r.agent[0]) snprintf(r.agent, sizeof(r.agent), "%s", opened->agent);
        if (!r.kind[0]) snprintf(r.kind, sizeof(r.kind), "%s", opened->kind);
        metrics_merge_helper(&r, opened->helper_seen, opened->helper_ms, opened->leader_ms,
                             opened->helper_layers, opened->leader_layers);
        metrics_finish_locked(opened, &r, r.at, r.ok, r.ok ? NULL : "generation failed");
    }
    request_record *match = NULL;
    for (int i = g_metrics.history_n - 1; i >= 0 && i >= g_metrics.history_n - 4; i--) {
        request_record *cand = &g_metrics.history[i];
        if (cand->id[0] || r.at - cand->at > 60.0) continue;
        if (cand->prompt_tokens && r.prompt_tokens &&
            cand->prompt_tokens != r.prompt_tokens) continue;
        match = cand;
        break;
    }
    if (!match) {
        g_metrics.requests_total++;
        metrics_recent_locked(&r);
        pthread_mutex_unlock(&g_metrics.mu);
        return;
    }
    const double tps_gap = match->tps > 0.0 && r.tps > 0.0
                               ? (match->tps > r.tps ? match->tps - r.tps : r.tps - match->tps) : 0.0;
    const double tps_tolerance = match->tps > 0.0 ? match->tps * 0.02 : 0.5;
    if (tps_gap > tps_tolerance || match->completion_tokens != r.completion_tokens) {
        log_line("requests: stats mismatch for %s: engine reported %d tokens (%.2f t/s), parsed %d (%.2f t/s)",
                 r.id[0] ? r.id : "a request", r.completion_tokens, r.tps,
                 match->completion_tokens, match->tps);
    }
    snprintf(r.client, sizeof(r.client), "%s", match->client);
    snprintf(r.agent, sizeof(r.agent), "%s", match->agent);
    metrics_merge_helper(&r, match->helper_seen, match->helper_ms, match->leader_ms,
                         match->helper_layers, match->leader_layers);
    const double match_at = match->at;
    *match = r;
    for (int i = g_metrics.recent_n - 1; i >= 0; i--) {
        if (!g_metrics.recent[i].id[0] && g_metrics.recent[i].at == match_at) {
            g_metrics.recent[i] = r;
            break;
        }
    }
    pthread_mutex_unlock(&g_metrics.mu);
}

static void metrics_recent_locked(const request_record *r) {
    int slot = g_metrics.recent_n < METRIC_RECENT ? g_metrics.recent_n : 0;
    if (g_metrics.recent_n < METRIC_RECENT) g_metrics.recent_n++;
    else {
        memmove(g_metrics.recent, g_metrics.recent + 1,
                sizeof(request_record) * (METRIC_RECENT - 1));
        slot = METRIC_RECENT - 1;
    }
    g_metrics.recent[slot] = *r;
    history_append_locked(r);
    if (!r->ok) {
        int eslot = g_metrics.errors_n < METRIC_ERRORS ? g_metrics.errors_n : 0;
        if (g_metrics.errors_n < METRIC_ERRORS) g_metrics.errors_n++;
        else {
            memmove(g_metrics.errors, g_metrics.errors + 1,
                    sizeof(request_record) * (METRIC_ERRORS - 1));
            eslot = METRIC_ERRORS - 1;
        }
        g_metrics.errors[eslot] = *r;
    }
    const int bucket = context_bucket((double)r->prompt_tokens);
    g_metrics.ctx_recent[bucket] = *r;
    int used = 0;
    for (int i = 0; i < METRIC_CONTEXT_BUCKETS; i++)
        if (g_metrics.ctx_recent[i].at > 0) used++;
    g_metrics.ctx_recent_n = used;
    if (r->spec_prefill) {
        g_metrics.ctx_spec_recent[bucket] = *r;
        used = 0;
        for (int i = 0; i < METRIC_CONTEXT_BUCKETS; i++)
            if (g_metrics.ctx_spec_recent[i].at > 0) used++;
        g_metrics.ctx_spec_recent_n = used;
    }
}

static void metrics_sample_memory_locked(double at, double tokens, int decoding) {
    const long long bytes = process_phys_footprint(g_child_pid);
    if (bytes <= 0) return;
    g_metrics.cur_process_bytes = bytes;
    if (bytes > g_metrics.peak_process_bytes) {
        g_metrics.peak_process_bytes = bytes;
        g_metrics.peak_process_tokens = (int)tokens;
        g_metrics.peak_process_phase = decoding ? "decode" : "prefill";
    }
    const int slot = context_bucket(tokens);
    if (g_metrics.mem_samples_at[slot] == 0) {
        int used = 0;
        for (int i = 0; i < METRIC_CONTEXT_BUCKETS; i++)
            if (g_metrics.mem_samples_at[i] > 0) used++;
        g_metrics.mem_samples_n = used;
    }
    g_metrics.mem_samples_at[slot] = at;
    g_metrics.mem_samples_bytes[slot] = bytes;
    g_metrics.mem_samples_tokens[slot] = tokens;
    g_metrics.mem_samples_phase[slot] = (unsigned char)(decoding ? 1 : 0);
}

static void metrics_finish_locked(open_request *q, const request_record *rec, double at, int ok, const char *error) {
    request_record r;
    if (rec) {
        r = *rec;
    } else {
        memset(&r, 0, sizeof(r));
        r.at = at;
        r.prompt_tokens = q->prompt_tokens;
        r.completion_tokens = q->completion_tokens;
        r.seconds = q->started > 0 ? at - q->started : 0.0;
        r.tps = q->decode_tps > 0 ? q->decode_tps : 0.0;
        r.prefill_tps = q->prefill_tps;
        r.disk_wait_seconds = q->disk_wait_seconds;
        r.disk_wait_seen = q->disk_wait_seen;
        r.spec_prefill = q->spec_prefill;
        r.spec_tps = q->spec_tps;
        r.spec_seconds = q->spec_seconds;
        r.ttft = q->ttft;
        r.prompt_raw = q->prompt_raw;
        r.prompt_cached = q->prompt_cached;
        r.drafts_seen = q->drafts_seen;
        r.drafts_steps = q->drafts_steps;
        r.drafts_accepted = q->drafts_accepted;
        r.drafts_cycles = q->drafts_cycles;
        r.drafts_proposed = q->drafts_proposed;
        r.helper_seen = q->helper_seen;
        r.helper_ms = q->helper_ms;
        r.leader_ms = q->leader_ms;
        r.helper_layers = q->helper_layers;
        r.leader_layers = q->leader_layers;
    }
    if (q->client[0]) snprintf(r.client, sizeof(r.client), "%s", q->client);
    if (q->agent[0]) snprintf(r.agent, sizeof(r.agent), "%s", q->agent);
    if (!r.kind[0]) snprintf(r.kind, sizeof(r.kind), "%s", q->kind[0] ? q->kind : "chat");
    r.ok = ok ? 1 : 0;
    snprintf(r.error, sizeof(r.error), "%s", error ? error : "");
    const double seconds = r.seconds;
    const int completion = r.completion_tokens;
    const double tps = r.tps > 0 ? r.tps : 0.0;
    if (!rec) {
        request_record *typed = NULL;
        for (int i = g_metrics.history_n - 1; i >= 0 && at - g_metrics.history[i].at <= 60.0; i--) {
            request_record *cand = &g_metrics.history[i];
            if (!cand->id[0]) continue;
            if (q->state_id[0]) {
                if (strcmp(cand->id, q->state_id) == 0) { typed = cand; break; }
                continue;
            }
            if (cand->completion_tokens && completion &&
                cand->completion_tokens != completion) continue;
            typed = cand;
            break;
        }
        if (typed) {
            snprintf(typed->client, sizeof(typed->client), "%s", r.client);
            snprintf(typed->agent, sizeof(typed->agent), "%s", r.agent);
            metrics_merge_helper(typed, r.helper_seen, r.helper_ms, r.leader_ms,
                                 r.helper_layers, r.leader_layers);
            for (int i = g_metrics.recent_n - 1; i >= 0; i--) {
                if (g_metrics.recent[i].id[0] && strcmp(g_metrics.recent[i].id, typed->id) == 0) {
                    g_metrics.recent[i] = *typed;
                    break;
                }
            }
        } else {
            metrics_recent_locked(&r);
            g_metrics.requests_total++;
        }
    }
    if (!ok) g_metrics.requests_errors++;
    g_metrics.prompt_tokens_total += r.prompt_tokens;
    g_metrics.completion_tokens_total += completion;
    if (tps > 0) {
        g_metrics.last_tps = tps;
        if (tps > g_metrics.peak_tps) g_metrics.peak_tps = tps;
        g_metrics.tps_sum += tps;
        g_metrics.tps_count++;
        metrics_sample_locked(at, tps, completion, seconds);
    }
    if (r.prefill_tps > 0) {
        g_metrics.last_prefill_tps = r.prefill_tps;
        g_metrics.prefill_sum += r.prefill_tps;
        g_metrics.prefill_count++;
    }
    if (r.spec_prefill && r.spec_tps > 0) {
        g_metrics.last_spec_prefill_tps = r.spec_tps;
        g_metrics.spec_prefill_sum += r.spec_tps;
        g_metrics.spec_prefill_count++;
    }
    if (r.ttft > 0) {
        g_metrics.last_ttft = r.ttft;
        g_metrics.ttft_sum += r.ttft;
        g_metrics.ttft_count++;
    }
    g_metrics.last_latency = seconds;
    if (seconds > g_metrics.peak_latency) g_metrics.peak_latency = seconds;
    const int index = (int)(q - g_metrics.open);
    memmove(q, q + 1, sizeof(*q) * (size_t)(g_metrics.open_requests - index - 1));
    g_metrics.open_requests--;
}

static open_request *metrics_open_request_locked(unsigned long long id) {
    for (int i = 0; id && i < g_metrics.open_requests; i++)
        if (g_metrics.open[i].id == id) return &g_metrics.open[i];
    return !id && g_metrics.open_requests == 1 ? &g_metrics.open[0] : NULL;
}

static const open_request *metrics_newest_open_locked(void) {
    return g_metrics.open_requests > 0 ? &g_metrics.open[g_metrics.open_requests - 1] : NULL;
}

unsigned metrics_begin_session(void) {
    pthread_mutex_lock(&g_metrics.mu);
    free(g_metrics.history);
    const size_t first = offsetof(__typeof__(g_metrics), requests_total);
    memset((char *)&g_metrics + first, 0, sizeof(g_metrics) - first);
    const unsigned session = ++g_metrics.session;
    pthread_mutex_unlock(&g_metrics.mu);
    return session;
}

unsigned metrics_session_now(void) {
    pthread_mutex_lock(&g_metrics.mu);
    const unsigned session = g_metrics.session;
    pthread_mutex_unlock(&g_metrics.mu);
    return session;
}

void answer_begins(void) {
    pthread_mutex_lock(&g_answers.mu);
    g_answers.n++;
    pthread_mutex_unlock(&g_answers.mu);
}

void answer_ends(void) {
    pthread_mutex_lock(&g_answers.mu);
    g_answers.n--;
    pthread_mutex_unlock(&g_answers.mu);
}

void sends_move(int by) {
    pthread_mutex_lock(&g_sends.mu);
    g_sends.n += by;
    pthread_mutex_unlock(&g_sends.mu);
}

unsigned long long client_arrive(void) {
    pthread_mutex_lock(&g_clients.mu);
    if (g_clients.n == CLIENT_SLOTS) {
        memmove(&g_clients.slot[0], &g_clients.slot[1],
                sizeof(g_clients.slot[0]) * (CLIENT_SLOTS - 1));
        g_clients.n--;
    }
    const unsigned long long seq = ++g_clients.next;
    g_clients.slot[g_clients.n].seq = seq;
    g_clients.slot[g_clients.n].claimed = 0;
    snprintf(g_clients.slot[g_clients.n].client, sizeof(g_clients.slot[0].client), "%s", request_client);
    snprintf(g_clients.slot[g_clients.n].agent, sizeof(g_clients.slot[0].agent), "%s", request_agent);
    g_clients.n++;
    pthread_mutex_unlock(&g_clients.mu);
    return seq;
}

void client_leave(unsigned long long seq) {
    pthread_mutex_lock(&g_clients.mu);
    for (int i = 0; i < g_clients.n; i++) {
        if (g_clients.slot[i].seq != seq) continue;
        memmove(&g_clients.slot[i], &g_clients.slot[i + 1],
                sizeof(g_clients.slot[0]) * (size_t)(g_clients.n - i - 1));
        g_clients.n--;
        break;
    }
    pthread_mutex_unlock(&g_clients.mu);
}

static void client_claim(char *client, size_t client_cap, char *agent, size_t agent_cap) {
    client[0] = '\0';
    agent[0] = '\0';
    pthread_mutex_lock(&g_clients.mu);
    for (int i = 0; i < g_clients.n; i++) {
        if (g_clients.slot[i].claimed) continue;
        g_clients.slot[i].claimed = 1;
        snprintf(client, client_cap, "%s", g_clients.slot[i].client);
        snprintf(agent, agent_cap, "%s", g_clients.slot[i].agent);
        break;
    }
    pthread_mutex_unlock(&g_clients.mu);
}

void metrics_engine_gone(unsigned session) {
    pthread_mutex_lock(&g_metrics.mu);
    while (g_metrics.session == session && g_metrics.open_requests > 0)
        metrics_finish_locked(&g_metrics.open[0], NULL, now_sec(), 0, "The model stopped before it answered.");
    pthread_mutex_unlock(&g_metrics.mu);
}

void metrics_note(const engine_line *ev, unsigned session) {
    pthread_mutex_lock(&g_metrics.mu);
    if (g_metrics.session != session) {
        pthread_mutex_unlock(&g_metrics.mu);
        return;
    }
    open_request *q = metrics_open_request_locked(0);
    if (q && ev->helper_seen) {
        q->helper_seen = 1;
        q->helper_ms = ev->helper_ms;
        q->leader_ms = ev->leader_ms;
        q->helper_layers = ev->helper_layers;
        q->leader_layers = ev->leader_layers;
    }
    if (ev->resident_seen)
        g_metrics.resident_bytes = (unsigned long long)(ev->resident_gib * 1024.0 * 1024.0 * 1024.0);
    if (ev->decode_batch_seen) {
        g_metrics.batch_lines++;
        if (ev->decode_batch_ok && ev->decode_batch_count >= 2) {
            g_metrics.batch_together++;
            if (ev->decode_batch_all_native) g_metrics.batch_rows++;
        }
        if (ev->decode_batch_ok && ev->decode_batch_count >= 1 && ev->decode_batch_ms > 0.0 &&
            ev->decode_batch_tokens > 0) {
            const int slot = ev->decode_batch_count <= BENCH_AT_ONCE_MAX
                ? ev->decode_batch_count : BENCH_AT_ONCE_MAX;
            g_metrics.batch_count_steps[slot]++;
            g_metrics.batch_count_tokens[slot] += ev->decode_batch_tokens;
            g_metrics.batch_count_ms[slot] += ev->decode_batch_ms;
        }
    }
    if (ev->session_batch_seen && ev->session_batch_rows >= 2 && ev->session_batch_prefill_rows == 0)
        g_metrics.batch_rows++;
    if (ev->session_turns_seen)
        snprintf(g_metrics.batch_turns, sizeof(g_metrics.batch_turns), "%s", ev->session_turns_why);
    if (ev->ctx_seen) g_metrics.ctx_size = ev->ctx_size;
    pthread_mutex_unlock(&g_metrics.mu);
}

void metrics_note_engine_progress(uint64_t work, uint64_t prefill, uint64_t decode) {
    pthread_mutex_lock(&g_metrics.mu);
    const double at = now_sec();
    const bool grew = work > g_metrics.state_work || prefill > g_metrics.state_prefill ||
                      decode > g_metrics.state_decode;
    g_metrics.state_work = work;
    g_metrics.state_prefill = prefill;
    g_metrics.state_decode = decode;
    if (grew) {
        if (!g_metrics.worker_open) {
            g_metrics.worker_open = 1;
            g_metrics.worker_started = at;
            g_metrics.worker_prompt = 0;
            g_metrics.worker_completion = 0;
            g_metrics.worker_tps = 0.0;
            g_metrics.worker_steps = 0;
            g_metrics.worker_since = 0.0;
        }
        g_metrics.worker_last = at;
        g_metrics.worker_decoding = 1;
        g_metrics.worker_completion = (int)decode;
        g_metrics.worker_steps++;
        if (g_metrics.open_requests > 0) {
            open_request *live = &g_metrics.open[g_metrics.open_requests - 1];
            if (decode > live->decode_base) {
                live->completion_tokens = (int)(decode - live->decode_base);
                if (live->decode_started <= 0.0) {
                    live->decode_started = at;
                    live->decode_first = decode;
                } else {
                    const double dsince = at - live->decode_started;
                    if (dsince > 0.25 && decode > live->decode_first)
                        live->decode_tps = (double)(decode - live->decode_first) / dsince;
                }
            }
            if (prefill > live->prefill_base) {
                live->prompt_tokens = (int)(prefill - live->prefill_base);
                const double since = at - live->started;
                if (since > 0.05)
                    live->prefill_tps = (double)(prefill - live->prefill_base) / since;
            }
        }
    }
    pthread_mutex_unlock(&g_metrics.mu);
}

int metrics_open_requests(void) {
    pthread_mutex_lock(&g_metrics.mu);
    const int open = g_metrics.open_requests;
    pthread_mutex_unlock(&g_metrics.mu);
    return open;
}

int metrics_ctx_size(void) {
    pthread_mutex_lock(&g_metrics.mu);
    const int ctx = g_metrics.ctx_size;
    pthread_mutex_unlock(&g_metrics.mu);
    return ctx;
}

unsigned long long metrics_resident_bytes(void) {
    pthread_mutex_lock(&g_metrics.mu);
    const unsigned long long bytes = g_metrics.resident_bytes;
    pthread_mutex_unlock(&g_metrics.mu);
    return bytes;
}

void metrics_record_json(buf *b, const request_record *r) {
    const char *endpoint = strcmp(r->kind, "completion") == 0 ? "completion" : "chat";
    if (r->id[0]) {
        buf_puts(b, "{\"id\":");
        json_escape(b, r->id);
        buf_printf(b, ",\"at\":%.3f,\"endpoint\":\"%s\",\"model\":", r->at, endpoint);
    } else {
        buf_printf(b, "{\"at\":%.3f,\"endpoint\":\"%s\",\"model\":", r->at, endpoint);
    }
    json_escape(b, g_instance.model_id[0] ? g_instance.model_id : "model");
    buf_printf(b, ",\"promptTokens\":%d,\"completionTokens\":%d,\"seconds\":%.2f,\"decodeSeconds\":%.3f,",
               r->prompt_tokens, r->completion_tokens, r->seconds, r->decode_seconds);
    if (r->tps > 0) buf_printf(b, "\"tokensPerSecond\":%.1f,", r->tps);
    else buf_puts(b, "\"tokensPerSecond\":null,");
    if (r->prefill_tps > 0)
        buf_printf(b, "\"prefillTokensPerSecond\":%.1f,", r->prefill_tps);
    else buf_puts(b, "\"prefillTokensPerSecond\":null,");
    if (r->disk_wait_seen)
        buf_printf(b, "\"diskRowsWaitSeconds\":%.3f,", r->disk_wait_seconds);
    else buf_puts(b, "\"diskRowsWaitSeconds\":null,");
    if (r->ttft > 0) buf_printf(b, "\"ttftSeconds\":%.3f,", r->ttft);
    else buf_puts(b, "\"ttftSeconds\":null,");
    if (r->prompt_raw > 0) buf_printf(b, "\"promptRawTokens\":%d,", r->prompt_raw);
    if (r->prompt_cached > 0) buf_printf(b, "\"cachedTokens\":%d,", r->prompt_cached);
    if (r->drafts_seen) {
        buf_printf(b, "\"drafts\":{\"steps\":%d,\"accepted\":%d", r->drafts_steps, r->drafts_accepted);
        if (r->drafts_cycles >= 0) buf_printf(b, ",\"cycles\":%lld", r->drafts_cycles);
        if (r->drafts_proposed >= 0) buf_printf(b, ",\"proposed\":%lld", r->drafts_proposed);
        buf_puts(b, "},");
    }
    if (r->helper_seen)
        buf_printf(b, "\"helper\":{\"helperLayers\":%u,\"helperMsPerChunk\":%.1f,\"leaderLayers\":%u,"
                      "\"leaderMsPerChunk\":%.1f},",
                   r->helper_layers, r->helper_ms, r->leader_layers, r->leader_ms);
    if (r->client[0]) {
        buf_puts(b, "\"client\":");
        json_escape(b, r->client);
        buf_puts(b, ",");
    }
    if (r->agent[0]) {
        buf_puts(b, "\"userAgent\":");
        json_escape(b, r->agent);
        buf_puts(b, ",");
    }
    if (r->spec_prefill && r->spec_tps > 0)
        buf_printf(b, "\"specPrefillTokensPerSecond\":%.1f,", r->spec_tps);
    if (r->spec_prefill && r->spec_seconds > 0)
        buf_printf(b, "\"specPrefillSeconds\":%.3f,", r->spec_seconds);
    if (r->decode_step_ms > 0) buf_printf(b, "\"decodeStepMs\":%.3f,", r->decode_step_ms);
    if (r->batch_path[0]) {
        buf_printf(b, "\"batch\":{\"rows\":%d,\"count\":%d,\"path\":", r->batch_rows, r->batch_count);
        json_escape(b, r->batch_path);
        buf_puts(b, "},");
    }
    if (r->error[0]) {
        buf_puts(b, "\"error\":");
        json_escape(b, r->error);
        buf_puts(b, ",");
    }
    buf_printf(b, "\"stream\":true,\"ok\":%s,\"specPrefill\":%s}",
               r->ok ? "true" : "false", r->spec_prefill ? "true" : "false");
}

void metrics_json(buf *b) {
    pthread_mutex_lock(&g_metrics.mu);
    if (g_metrics.worker_open &&
        now_sec() - g_metrics.worker_last > metrics_worker_quiet_limit_locked())
        g_metrics.worker_open = 0;
    buf_printf(b, "{\"requestsTotal\":%ld,\"requestsErrors\":%ld,"
                  "\"requestsActive\":%d,\"promptTokensTotal\":%lld,"
                  "\"completionTokensTotal\":%lld,",
               g_metrics.requests_total, g_metrics.requests_errors, g_metrics.open_requests,
               g_metrics.prompt_tokens_total, g_metrics.completion_tokens_total);
    if (g_metrics.tps_count > 0) {
        buf_printf(b, "\"avgTokensPerSecond\":%.1f,",
                   g_metrics.tps_sum / (double)g_metrics.tps_count);
    } else {
        buf_puts(b, "\"avgTokensPerSecond\":null,");
    }
    if (g_metrics.last_tps > 0) buf_printf(b, "\"lastTokensPerSecond\":%.1f,", g_metrics.last_tps);
    else buf_puts(b, "\"lastTokensPerSecond\":null,");
    if (g_metrics.peak_tps > 0) buf_printf(b, "\"peakTokensPerSecond\":%.1f,", g_metrics.peak_tps);
    else buf_puts(b, "\"peakTokensPerSecond\":null,");
    if (g_metrics.prefill_count > 0) {
        buf_printf(b, "\"avgPrefillTokensPerSecond\":%.1f,",
                   g_metrics.prefill_sum / (double)g_metrics.prefill_count);
    } else {
        buf_puts(b, "\"avgPrefillTokensPerSecond\":null,");
    }
    if (g_metrics.last_prefill_tps > 0) {
        buf_printf(b, "\"lastPrefillTokensPerSecond\":%.1f,", g_metrics.last_prefill_tps);
    } else {
        buf_puts(b, "\"lastPrefillTokensPerSecond\":null,");
    }
    const open_request *shown = metrics_newest_open_locked();
    if (shown && shown->decode_tps > 0)
        buf_printf(b, "\"currentTokensPerSecond\":%.1f,", shown->decode_tps);
    if (shown && shown->prefill_tps > 0)
        buf_printf(b, "\"currentPrefillTokensPerSecond\":%.1f,", shown->prefill_tps);
    if (shown && shown->prompt_tokens > 0)
        buf_printf(b, "\"currentPromptTokens\":%d,", shown->prompt_tokens);
    if (g_metrics.spec_prefill_count > 0) {
        buf_printf(b, "\"avgSpecPrefillTokensPerSecond\":%.1f,",
                   g_metrics.spec_prefill_sum / (double)g_metrics.spec_prefill_count);
    } else {
        buf_puts(b, "\"avgSpecPrefillTokensPerSecond\":null,");
    }
    if (g_metrics.last_spec_prefill_tps > 0) {
        buf_printf(b, "\"lastSpecPrefillTokensPerSecond\":%.1f,",
                   g_metrics.last_spec_prefill_tps);
    } else {
        buf_puts(b, "\"lastSpecPrefillTokensPerSecond\":null,");
    }
    if (g_metrics.ttft_count > 0) {
        buf_printf(b, "\"avgTtftSeconds\":%.3f,",
                   g_metrics.ttft_sum / (double)g_metrics.ttft_count);
    } else {
        buf_puts(b, "\"avgTtftSeconds\":null,");
    }
    if (g_metrics.last_ttft > 0) {
        buf_printf(b, "\"lastTtftSeconds\":%.3f,", g_metrics.last_ttft);
    } else {
        buf_puts(b, "\"lastTtftSeconds\":null,");
    }
    if (g_metrics.last_latency > 0) buf_printf(b, "\"lastLatencySeconds\":%.2f,", g_metrics.last_latency);
    else buf_puts(b, "\"lastLatencySeconds\":null,");
    if (g_metrics.peak_latency > 0) buf_printf(b, "\"peakLatencySeconds\":%.2f,", g_metrics.peak_latency);
    else buf_puts(b, "\"peakLatencySeconds\":null,");
    double mem_tokens = 0.0;
    int mem_decoding = 0;
    bool mem_sample = true;
    if (shown) {
        mem_tokens = (double)shown->prompt_tokens + (double)shown->completion_tokens;
        mem_decoding = shown->completion_tokens > 0;
        if (mem_tokens <= 0.0 && g_metrics.recent_n > 0) mem_sample = false;
    } else if (g_metrics.recent_n > 0) {
        const request_record *last = &g_metrics.recent[g_metrics.recent_n - 1];
        const int last_prompt = last->prompt_tokens + last->prompt_cached;
        mem_tokens = (double)(last_prompt > 0 ? last_prompt : last->prompt_raw) +
                     (double)last->completion_tokens;
        mem_decoding = last->completion_tokens > 0;
    }
    if (mem_sample) metrics_sample_memory_locked(now_sec(), mem_tokens, mem_decoding);
    if (g_metrics.peak_process_bytes > 0) {
        buf_printf(b, "\"peakProcessMemoryBytes\":%lld,", g_metrics.peak_process_bytes);
    } else {
        buf_puts(b, "\"peakProcessMemoryBytes\":null,");
    }
    if (g_metrics.peak_process_phase) {
        buf_printf(b, "\"peakProcessMemory\":{\"tokens\":%d,\"phase\":\"%s\"},",
                   g_metrics.peak_process_tokens, g_metrics.peak_process_phase);
    } else {
        buf_puts(b, "\"peakProcessMemory\":null,");
    }
    if (g_metrics.cur_process_bytes > 0) {
        buf_printf(b, "\"processMemoryBytes\":%lld,", g_metrics.cur_process_bytes);
    } else {
        buf_puts(b, "\"processMemoryBytes\":null,");
    }
    if (g_metrics.resident_bytes > 0) {
        buf_printf(b, "\"residentModelBytes\":%llu,", g_metrics.resident_bytes);
    } else {
        buf_puts(b, "\"residentModelBytes\":null,");
    }
    buf_puts(b, "\"samples\":[");
    for (int i = 0; i < g_metrics.samples_n; i++) {
        if (i) buf_putc_write(b, ',');
        buf_printf(b, "{\"at\":%.1f,\"tps\":%.1f,\"tokens\":%d,\"seconds\":%.2f}",
                   g_metrics.samples_at[i], g_metrics.samples_tps[i],
                   (int)g_metrics.samples_tokens[i], g_metrics.samples_seconds[i]);
    }
    buf_puts(b, "],\"memorySamples\":[");
    for (int i = 0, first = 1; i < METRIC_CONTEXT_BUCKETS; i++) {
        if (g_metrics.mem_samples_at[i] <= 0) continue;
        if (!first) buf_putc_write(b, ',');
        first = 0;
        buf_printf(b, "{\"at\":%.1f,\"bytes\":%lld,\"tokens\":%.0f,\"phase\":\"%s\"}",
                   g_metrics.mem_samples_at[i], g_metrics.mem_samples_bytes[i],
                   g_metrics.mem_samples_tokens[i],
                   g_metrics.mem_samples_phase[i] ? "decode" : "prefill");
    }
    buf_puts(b, "],\"recent\":[");
    for (int i = 0; i < g_metrics.recent_n; i++) {
        if (i) buf_putc_write(b, ',');
        metrics_record_json(b, &g_metrics.recent[i]);
    }
    buf_puts(b, "],\"contexts\":[");
    for (int i = 0, first = 1; i < METRIC_CONTEXT_BUCKETS; i++) {
        if (g_metrics.ctx_recent[i].at <= 0) continue;
        if (!first) buf_putc_write(b, ',');
        first = 0;
        metrics_record_json(b, &g_metrics.ctx_recent[i]);
    }
    buf_puts(b, "],\"specContexts\":[");
    for (int i = 0, first = 1; i < METRIC_CONTEXT_BUCKETS; i++) {
        if (g_metrics.ctx_spec_recent[i].at <= 0) continue;
        if (!first) buf_putc_write(b, ',');
        first = 0;
        metrics_record_json(b, &g_metrics.ctx_spec_recent[i]);
    }
    buf_puts(b, "],\"errors\":[");
    for (int i = 0; i < g_metrics.errors_n; i++) {
        if (i) buf_putc_write(b, ',');
        metrics_record_json(b, &g_metrics.errors[i]);
    }
    buf_puts(b, "]}");
    pthread_mutex_unlock(&g_metrics.mu);
}

bool clients_enter(void) {
    bool room = false;
    pthread_mutex_lock(&g_clients_mu);
    if (g_client_count < CLIENT_MAX) {
        g_client_count++;
        room = true;
    }
    pthread_mutex_unlock(&g_clients_mu);
    return room;
}

void clients_leave(void) {
    pthread_mutex_lock(&g_clients_mu);
    if (g_client_count > 0) g_client_count--;
    pthread_mutex_unlock(&g_clients_mu);
}

void clients_refresh(void) {
    if (!strstr(g_cfg.console_dir, ".app/Contents/Resources/")) return;
    char res[MAX_PATH_LEN];
    snprintf(res, sizeof(res), "%s", g_cfg.console_dir);
    char *slash = strrchr(res, '/');
    if (slash && slash[1] == '\0') { *slash = '\0'; slash = strrchr(res, '/'); }
    if (!slash) return;
    *slash = '\0';
    char src[MAX_PATH_LEN];
    path_join(src, sizeof(src), res, "clients/jucee-models.ts");
    buf want = {0};
    if (!read_file(src, &want) || !want.len) { buf_free(&want); return; }
    const char *home = getenv("HOME");
    static const char *const homes[] = { ".pi/agent/extensions/jucee-models.ts" };
    for (size_t i = 0; home && home[0] && i < sizeof(homes) / sizeof(homes[0]); i++) {
        char dst[MAX_PATH_LEN];
        path_join(dst, sizeof(dst), home, homes[i]);
        buf have = {0};
        const bool there = read_file(dst, &have);
        const bool same = there && have.len == want.len && memcmp(have.ptr, want.ptr, want.len) == 0;
        buf_free(&have);
        if (!there || same) continue;
        char tmp[MAX_PATH_LEN + 8];
        snprintf(tmp, sizeof(tmp), "%s.new", dst);
        FILE *f = fopen(tmp, "wb");
        const bool wrote = f && fwrite(want.ptr, 1, want.len, f) == want.len;
        if (f) fclose(f);
        if (wrote && rename(tmp, dst) == 0) {
            log_line("clients: updated extension at %s (takes effect on next restart)", dst);
        } else {
            unlink(tmp);
            log_line("clients: failed to update extension at %s: %s", dst, strerror(errno));
        }
    }
    buf_free(&want);
}
