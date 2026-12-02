#define _DARWIN_C_SOURCE
#define _XOPEN_SOURCE 700
#include "ds4_dflash_proof.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK_ID "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
#define RUN_ID "00000000000000000000000000000001"
#define PROOF_PATH "/.jucee/restore-check/" CHECK_ID "/generations/" RUN_ID "/" RUN_ID

enum { THREADS = 4, RECORDS = 200, LIMIT = 16384, LINE_BYTES = 4096 };
enum scenario {
    DISABLED, RECORD, OVERFLOW, OVERSIZED, FAIL_CAPTURE, UNPAIRED_SEAL, BOUND_SEAL,
    FAIL_WRITE, SHORT_WRITE, FAIL_SEAL, UNSAFE_PATH, MISSING_PARENT, BAD_PARENT, EXISTING_FILE, EXISTING_LINK
};

static void proof_path(char path[PATH_MAX], const char *dir, pid_t pid) {
    int len = snprintf(path, PATH_MAX, "%s/restore-proof-%ld.jsonl", dir, (long)pid);
    assert(len > 0 && len < PATH_MAX);
}

static void *thread_records(void *arg) {
    int slot = *(int *)arg;
    assert(!ds4_restore_diag_request_active() && ds4_restore_diag_request_epoch() == 0);
    assert(!ds4_restore_diag_bind(CHECK_ID "-not-this-launch", slot));
    assert(ds4_restore_diag_bind(RUN_ID "-\"\\\n", slot));
    uint64_t epoch = ds4_restore_diag_request_epoch();
    assert(epoch && ds4_restore_diag_restore_id == 0);
    ds4_restore_diag_restore_id = (uint64_t)slot + 1;
    for (unsigned i = 0; i < RECORDS; i++)
        ds4_restore_diag_note("\"kind\":\"record\",\"index\":%u,\"epoch\":%llu", i, (unsigned long long)epoch);
    assert(ds4_restore_diag_restore_id == (uint64_t)slot + 1);
    ds4_restore_diag_unbind();
    assert(!ds4_restore_diag_request_active() && ds4_restore_diag_restore_id == 0);
    return NULL;
}

static const char prefix_event[] = "\"kind\":\"prefix\"";

static bool file_limited(enum scenario mode) {
    return mode == FAIL_WRITE || mode == SHORT_WRITE || mode == FAIL_SEAL;
}

static void stop_at_file_limit(const char *dir, enum scenario mode) {
    assert(signal(SIGXFSZ, SIG_IGN) != SIG_ERR);
    ds4_restore_diag_note("%s", prefix_event);
    char path[PATH_MAX];
    proof_path(path, dir, getpid());
    struct stat st;
    struct rlimit limit;
    assert(stat(path, &st) == 0 && st.st_size > 0 && getrlimit(RLIMIT_FSIZE, &limit) == 0);
    limit.rlim_cur = (rlim_t)st.st_size + (mode == SHORT_WRITE ? 5 : 0);
    assert(setrlimit(RLIMIT_FSIZE, &limit) == 0);
    if (mode != FAIL_SEAL) ds4_restore_diag_note("\"kind\":\"unwritable\"");
    assert(!ds4_restore_diag_seal() && !ds4_restore_diag_enabled());
}

static void stage_after_seal(const char *dir) {
    char moved[PATH_MAX];
    int n = snprintf(moved, sizeof(moved), "%s-open", dir);
    assert(n > 0 && (size_t)n < sizeof(moved) && rename(dir, moved) == 0);
    FILE *f = ds4_restore_diag_stage_open();
    assert(f);
    struct stat container, file;
    const int fd = fileno(f);
    const int flags = fcntl(fd, F_GETFD);
    assert(flags >= 0 && (flags & FD_CLOEXEC) != 0);
    assert(stat(moved, &container) == 0 && fstat(fd, &file) == 0);
    assert(S_ISREG(file.st_mode) && (file.st_mode & 0777) == 0600 &&
           file.st_dev == container.st_dev && file.st_nlink == 0);
    assert(fputs("payload", f) >= 0 && fseek(f, 0, SEEK_SET) == 0 && fgetc(f) == 'p');
    assert(fclose(f) == 0 && rename(moved, dir) == 0);
}

static void proof_env(const char *dir, pid_t parent) {
    char pid[32];
    const int n = snprintf(pid, sizeof(pid), "%ld", (long)parent);
    assert(n > 0 && (size_t)n < sizeof(pid));
    assert(setenv("DS4_RESTORE_DIAG_RUN_ID", RUN_ID, 1) == 0);
    assert(setenv("DS4_RESTORE_DIAG_DIR", dir, 1) == 0);
    assert(setenv("DS4_RESTORE_DIAG_PARENT_PID", pid, 1) == 0);
}

static bool refused_setup(enum scenario mode) {
    return mode == UNSAFE_PATH || mode == MISSING_PARENT || mode == BAD_PARENT;
}

static void child(const char *dir, const char *existing_target, pid_t parent, enum scenario mode) {
    if (mode == DISABLED) {
        assert(unsetenv("DS4_RESTORE_DIAG_RUN_ID") == 0);
        assert(unsetenv("DS4_RESTORE_DIAG_DIR") == 0);
        assert(unsetenv("DS4_RESTORE_DIAG_PARENT_PID") == 0);
    } else {
        proof_env(dir, parent);
        if (mode == MISSING_PARENT) assert(unsetenv("DS4_RESTORE_DIAG_PARENT_PID") == 0);
        if (mode == BAD_PARENT) assert(setenv("DS4_RESTORE_DIAG_PARENT_PID", "1", 1) == 0);
    }
    if (mode == EXISTING_FILE || mode == EXISTING_LINK) {
        char path[PATH_MAX];
        proof_path(path, dir, getpid());
        if (mode == EXISTING_LINK) {
            assert(symlink(existing_target, path) == 0);
        } else {
            FILE *f = fopen(path, "wx");
            assert(f && fputs("unrelated\n", f) >= 0 && fclose(f) == 0);
        }
    }
    assert(ds4_restore_diag_init() == (!refused_setup(mode) && mode != EXISTING_FILE && mode != EXISTING_LINK));
    const bool owned = mode != DISABLED && !refused_setup(mode);
    assert(ds4_restore_diag_owned_launch() == owned);
    assert(ds4_restore_diag_route_request(RUN_ID "-route") == owned);
    assert(!ds4_restore_diag_route_request(CHECK_ID "-route") &&
           !ds4_restore_diag_route_request(RUN_ID "-route-extra") &&
           !ds4_restore_diag_route_request(RUN_ID) && !ds4_restore_diag_route_request(NULL));
    assert(!ds4_restore_diag_request_active());
    switch (mode) {
    case RECORD: {
        assert(ds4_restore_diag_enabled());
        pthread_t th[THREADS];
        int slots[THREADS];
        for (int i = 0; i < THREADS; i++) {
            slots[i] = i;
            assert(pthread_create(&th[i], NULL, thread_records, &slots[i]) == 0);
        }
        for (int i = 0; i < THREADS; i++) assert(pthread_join(th[i], NULL) == 0);
        assert(ds4_restore_diag_seal() && !ds4_restore_diag_enabled());
        assert(ds4_restore_diag_route_request(RUN_ID "-route"));
        assert(!ds4_restore_diag_seal() && !ds4_restore_diag_admit());
        stage_after_seal(dir);
        ds4_restore_diag_note("\"kind\":\"must_not_write\"");
        break;
    }
    case OVERFLOW:
        for (unsigned i = 1; i < LIMIT; i++) ds4_restore_diag_note("\"kind\":\"limit\"");
        assert(ds4_restore_diag_enabled());
        assert(!ds4_restore_diag_admit() && !ds4_restore_diag_enabled());
        ds4_restore_diag_note("\"kind\":\"must_not_write\"");
        break;
    case OVERSIZED:
        ds4_restore_diag_note("\"kind\":\"%0*d\"", LINE_BYTES, 0);
        assert(!ds4_restore_diag_enabled());
        break;
    case FAIL_CAPTURE:
        assert(ds4_restore_diag_admit());
        ds4_restore_diag_fail();
        assert(!ds4_restore_diag_enabled());
        break;
    case UNPAIRED_SEAL:
        ds4_restore_diag_note("%s", prefix_event);
        assert(ds4_restore_diag_admit());
        assert(!ds4_restore_diag_seal() && !ds4_restore_diag_enabled());
        break;
    case BOUND_SEAL:
        assert(ds4_restore_diag_bind(RUN_ID "-bound", 0));
        ds4_restore_diag_note("%s", prefix_event);
        assert(!ds4_restore_diag_seal() && !ds4_restore_diag_enabled());
        ds4_restore_diag_unbind();
        break;
    case FAIL_WRITE:
    case SHORT_WRITE:
    case FAIL_SEAL:
        stop_at_file_limit(dir, mode);
        break;
    default:
        assert(!ds4_restore_diag_enabled() && !ds4_restore_diag_admit());
        if (!owned) assert(!ds4_restore_diag_stage_open() && errno == ENOENT);
    }
    assert(ds4_restore_diag_owned_launch() == owned);
    _exit(0);
}

static void run(const char *actual_dir, const char *dir, const char *existing_target, enum scenario mode) {
    const pid_t parent = getpid();
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) child(dir, existing_target, parent, mode);
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    char path[PATH_MAX];
    proof_path(path, actual_dir, pid);
    struct stat st;
    if (refused_setup(mode) || mode == DISABLED) {
        assert(lstat(path, &st) < 0 && errno == ENOENT);
        return;
    }
    assert(lstat(path, &st) == 0);
    FILE *f = fopen(path, "r");
    assert(f);
    char line[LINE_BYTES + 1];
    if (file_limited(mode)) {
        char expected[128];
        int n = snprintf(expected, sizeof(expected), "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":1,%s}\n",
                         RUN_ID, (long)pid, prefix_event);
        assert(n > 0 && (size_t)n < sizeof(expected));
        assert(S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);
        assert(fgets(line, sizeof(line), f) && strcmp(line, expected) == 0);
        size_t remaining = mode == SHORT_WRITE ? 5 : 0;
        assert(st.st_size == n + (off_t)remaining);
        assert(fread(line, 1, sizeof(line), f) == remaining && feof(f));
        assert(fclose(f) == 0 && unlink(path) == 0);
        return;
    }
    if (mode == EXISTING_FILE || mode == EXISTING_LINK) {
        assert((mode == EXISTING_LINK) == S_ISLNK(st.st_mode));
        assert(fgets(line, sizeof(line), f) && strcmp(line, "unrelated\n") == 0);
        assert(!fgets(line, sizeof(line), f) && feof(f));
    } else {
        assert(S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);
        assert(st.st_size <= (off_t)LIMIT * LINE_BYTES);
        unsigned count = 0, by_slot[THREADS] = {0};
        unsigned long long epochs[THREADS] = {0};
        while (fgets(line, sizeof(line), f)) {
            count++;
            char prefix[128];
            int n = snprintf(prefix, sizeof(prefix), "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":%u,", RUN_ID, (long)pid, count);
            assert(n > 0 && (size_t)n < sizeof(prefix) && strncmp(line, prefix, (size_t)n) == 0);
            assert(line[strlen(line) - 1] == '\n');
            if (mode == RECORD && count <= THREADS * RECORDS) {
                int slot, end = 0;
                unsigned i;
                unsigned long long epoch;
                assert(sscanf(line + n, "\"request\":\"" RUN_ID "-\\\"\\\\\\u000a\",\"slot\":%d,"
                              "\"kind\":\"record\",\"index\":%u,\"epoch\":%llu}\n%n", &slot, &i, &epoch, &end) == 3);
                assert(end > 0 && !line[n + end] && slot >= 0 && slot < THREADS && i == by_slot[slot]++ && epoch);
                if (epochs[slot]) assert(epoch == epochs[slot]);
                else epochs[slot] = epoch;
            } else if (mode == RECORD) {
                assert(strcmp(line + n, "\"kind\":\"proof_sealed\"}\n") == 0);
            } else if (mode == UNPAIRED_SEAL && count == 1) {
                assert(strcmp(line + n, "\"kind\":\"prefix\"}\n") == 0);
            } else if (mode == BOUND_SEAL && count == 1) {
                assert(strcmp(line + n, "\"request\":\"" RUN_ID "-bound\",\"slot\":0,\"kind\":\"prefix\"}\n") == 0);
            } else if (mode == OVERFLOW && count < LIMIT) {
                assert(strcmp(line + n, "\"kind\":\"limit\"}\n") == 0);
            } else {
                const char *reason = mode == OVERFLOW ? "overflow" : mode == OVERSIZED ? "invalid_record" :
                                     mode == FAIL_CAPTURE ? "capture" : "unpaired_seal";
                char terminal[96];
                snprintf(terminal, sizeof(terminal), "\"kind\":\"proof_incomplete\",\"reason\":\"%s\"}\n", reason);
                assert(strcmp(line + n, terminal) == 0);
            }
        }
        assert(feof(f));
        assert(count == (mode == RECORD ? THREADS * RECORDS + 1 : mode == OVERFLOW ? LIMIT :
                         mode == UNPAIRED_SEAL || mode == BOUND_SEAL ? 2 : 1));
        if (mode == RECORD) {
            for (int i = 0; i < THREADS; i++) {
                assert(by_slot[i] == RECORDS);
                for (int j = 0; j < i; j++) assert(epochs[i] != epochs[j]);
            }
        }
    }
    assert(fclose(f) == 0 && unlink(path) == 0);
}

static void expect_exit(pid_t pid) {
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static ssize_t read_with_deadline(int fd, void *dst, size_t n) {
    struct pollfd p = {.fd = fd, .events = POLLIN};
    assert(poll(&p, 1, 5000) == 1 && (p.revents & (POLLIN | POLLHUP)));
    return read(fd, dst, n);
}

static void parent_loss(const char *dir, bool before_setup) {
    int control[2], report[2];
    assert(pipe(control) == 0 && pipe(report) == 0);
    pid_t supervisor = fork();
    assert(supervisor >= 0);
    if (supervisor == 0) {
        close(control[1]);
        close(report[0]);
        const pid_t expected = getpid();
        pid_t engine = fork();
        assert(engine >= 0);
        char go;
        if (engine > 0) {
            close(report[1]);
            if (!before_setup) assert(read(control[0], &go, 1) == 1);
            _exit(0);
        }
        assert(signal(SIGALRM, SIG_DFL) != SIG_ERR);
        alarm(15);
        if (before_setup) assert(read(control[0], &go, 1) == 1 && getppid() != expected);
        close(control[0]);
        proof_env(dir, expected);
        assert(ds4_restore_diag_init() == !before_setup);
        if (!before_setup) ds4_restore_diag_note("%s", prefix_event);
        const pid_t self = getpid();
        assert(write(report[1], &self, sizeof(self)) == (ssize_t)sizeof(self));
        if (before_setup) _exit(0);
        for (;;) pause();
    }
    close(control[0]);
    close(report[1]);
    if (before_setup) {
        expect_exit(supervisor);
        assert(write(control[1], "g", 1) == 1);
    }
    pid_t engine;
    assert(read_with_deadline(report[0], &engine, sizeof(engine)) == (ssize_t)sizeof(engine));
    if (!before_setup) {
        assert(write(control[1], "g", 1) == 1);
        expect_exit(supervisor);
    }
    char byte;
    assert(read_with_deadline(report[0], &byte, 1) == 0);
    close(control[1]);
    close(report[0]);
    char path[PATH_MAX];
    proof_path(path, dir, engine);
    if (before_setup) {
        assert(access(path, F_OK) < 0 && errno == ENOENT);
    } else {
        FILE *f = fopen(path, "r");
        char line[128];
        assert(f && fgets(line, sizeof(line), f) && strstr(line, prefix_event));
        assert(!fgets(line, sizeof(line), f) && feof(f));
        assert(fclose(f) == 0 && unlink(path) == 0);
    }
}

int main(void) {
    umask(077);
    assert(ds4_restore_diag_hash("foobar", 6) == UINT64_C(0x85944171f73967e8));
    assert(ds4_restore_diag_hash_update(ds4_restore_diag_hash("foo", 3), "bar", 3) ==
           ds4_restore_diag_hash("foobar", 6));
    const int tokens[] = {0x01020304, -1};
    const unsigned char wire[] = {4, 3, 2, 1, 255, 255, 255, 255};
    assert(ds4_restore_diag_token_hash(tokens, 2) ==
           ds4_restore_diag_hash_update(UINT64_C(1469598103934665603), wire, sizeof(wire)));
    char tmp[] = "/tmp/ds4-proof.XXXXXX";
    char root[PATH_MAX], dirs[6][PATH_MAX];
    assert(mkdtemp(tmp) && realpath(tmp, root));
    const char *parts[] = {".jucee", "restore-check", CHECK_ID, "generations", RUN_ID, RUN_ID};
    for (unsigned i = 0; i < 6; i++) {
        int n = snprintf(dirs[i], sizeof(dirs[i]), "%s/%s", i ? dirs[i - 1] : root, parts[i]);
        assert(n > 0 && (size_t)n < sizeof(dirs[i]) && mkdir(dirs[i], 0700) == 0);
    }
    const char *trace = dirs[5];
    run(trace, trace, NULL, DISABLED);
    run(trace, trace, NULL, MISSING_PARENT);
    run(trace, trace, NULL, BAD_PARENT);
    parent_loss(trace, true);
    parent_loss(trace, false);
    run(trace, trace, NULL, RECORD);
    run(trace, trace, NULL, OVERFLOW);
    run(trace, trace, NULL, FAIL_WRITE);
    run(trace, trace, NULL, SHORT_WRITE);
    run(trace, trace, NULL, FAIL_SEAL);
    run(trace, trace, NULL, UNPAIRED_SEAL);
    run(trace, trace, NULL, BOUND_SEAL);
    run(trace, trace, NULL, OVERSIZED);
    run(trace, trace, NULL, FAIL_CAPTURE);
    run(trace, trace, NULL, EXISTING_FILE);

    char other[PATH_MAX], path[PATH_MAX];
    assert(snprintf(other, sizeof(other), "%s/unrelated", root) < PATH_MAX);
    FILE *f = fopen(other, "wx");
    assert(f && fputs("unrelated\n", f) >= 0 && fclose(f) == 0);
    run(trace, trace, other, EXISTING_LINK);
    assert(unlink(other) == 0);

    assert(chmod(dirs[2], 0750) == 0);
    run(trace, trace, NULL, UNSAFE_PATH);
    assert(chmod(dirs[2], 0700) == 0);
    assert(snprintf(path, sizeof(path), "%s/../%s" PROOF_PATH, root, strrchr(root, '/') + 1) < PATH_MAX);
    run(trace, path, NULL, UNSAFE_PATH);
    assert(snprintf(path, sizeof(path), "%s/." PROOF_PATH, root) < PATH_MAX);
    run(trace, path, NULL, UNSAFE_PATH);
    assert(snprintf(path, sizeof(path), "%s/" PROOF_PATH, root) < PATH_MAX);
    run(trace, path, NULL, UNSAFE_PATH);
    assert(snprintf(other, sizeof(other), "%s/link", root) < PATH_MAX && symlink(root, other) == 0);
    assert(snprintf(path, sizeof(path), "%s" PROOF_PATH, other) < PATH_MAX);
    run(trace, path, NULL, UNSAFE_PATH);
    assert(unlink(other) == 0);

    for (int i = 5; i >= 0; i--) assert(rmdir(dirs[i]) == 0);
    assert(rmdir(root) == 0);
    puts("run-owned DFlash proof sink: ok");
    return 0;
}
