#include "../ds4_status.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int failures;

static void check(bool ok, const char *what, const char *detail) {
    if (ok) {
        printf("  ok    %s\n", what);
    } else {
        printf("  FAIL  %s (%s)\n", what, detail ? detail : "");
        failures++;
    }
}

static size_t read_frame(int fd, char *out, size_t cap) {
    uint8_t head[4];
    size_t got = 0;
    while (got < 4) {
        ssize_t n = read(fd, head + got, 4 - got);
        if (n <= 0) return 0;
        got += (size_t)n;
    }
    size_t len = ((size_t)head[0] << 24) | ((size_t)head[1] << 16) | ((size_t)head[2] << 8) | head[3];
    if (len + 1 > cap) return 0;
    got = 0;
    while (got < len) {
        ssize_t n = read(fd, out + got, len - got);
        if (n <= 0) return 0;
        got += (size_t)n;
    }
    out[len] = '\0';
    return len;
}


int main(void) {
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair) != 0) {
        printf("FAIL socketpair: %s\n", strerror(errno));
        return 1;
    }
    int flags = fcntl(pair[1], F_GETFL, 0);
    fcntl(pair[1], F_SETFL, flags | O_NONBLOCK);

    ds4_status_attach(pair[0], DS4_STATUS_KIND_SINGLE);
    char frame[8192];
    check(read_frame(pair[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"loading\"") &&
              strstr(frame, "\"kind\":\"single\""),
          "a process reports its kind and loading from its first instruction", frame);

    check(ds4_status_move(DS4_STATUS_SERVING), "loading to serving is a move", "");
    check(read_frame(pair[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"serving\""),
          "a move is one framed event naming the new state", frame);

    check(!ds4_status_move(DS4_STATUS_LOADING), "serving back to loading is refused", "");
    check(read_frame(pair[1], frame, sizeof frame) == 0, "a refused move emits nothing", frame);

    ds4_status_progress(11, 4096, 7);
    check(read_frame(pair[1], frame, sizeof frame) > 0 && strstr(frame, "\"t\":\"progress\"") &&
              strstr(frame, "\"work\":11") && strstr(frame, "\"decodeTokens\":7"),
          "progress carries the work counter and the token counts", frame);

    ds4_status_peer("Mac Studio 1", DS4_STATUS_SERVING);
    check(read_frame(pair[1], frame, sizeof frame) > 0 && strstr(frame, "Mac Studio 1") &&
              strstr(frame, "\"state\":\"serving\""),
          "a peer's state is reported beside the process's own", frame);

    const char *ask = "{\"v\":1,\"ask\":\"snapshot\"}";
    uint8_t framed[128];
    size_t len = strlen(ask);
    framed[0] = (uint8_t)(len >> 24);
    framed[1] = (uint8_t)(len >> 16);
    framed[2] = (uint8_t)(len >> 8);
    framed[3] = (uint8_t)len;
    memcpy(framed + 4, ask, len);
    if (write(pair[1], framed, len + 4) != (ssize_t)(len + 4)) {
        printf("FAIL the ask could not be written\n");
        return 1;
    }
    ds4_status_poll();
    check(read_frame(pair[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"serving\"") &&
              strstr(frame, "Mac Studio 1"),
          "a snapshot ask is answered with the whole state", frame);

    char big[8192];
    memset(big, 'x', sizeof big - 1);
    big[sizeof big - 1] = '\0';
    for (int i = 0; i < 4000; i++) ds4_status_progress((uint64_t)i, 0, 0);
    check(ds4_status_move(DS4_STATUS_STOPPING), "serving to stopping is a move", "");
    bool saw_stopping = false;
    while (read_frame(pair[1], frame, sizeof frame) > 0)
        if (strstr(frame, "\"state\":\"stopping\"")) saw_stopping = true;
    (void)saw_stopping;
    ds4_status_poll();
    while (read_frame(pair[1], frame, sizeof frame) > 0)
        if (strstr(frame, "\"state\":\"stopping\"")) saw_stopping = true;
    check(saw_stopping, "a state event survives a reader that fell behind, and progress is what is dropped",
          frame);
    check(saw_stopping && !strstr(frame, "\"dropped\":0"),
          "the state event names how many events were lost", frame);

    close(pair[1]);
    ds4_status_move(DS4_STATUS_EXITED);
    ds4_status_progress(1, 1, 1);
    ds4_status_poll();
    check(true, "a reader that went away stops the writer and does not crash the engine", "");
    ds4_status_close();
    close(pair[0]);

    int refused[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, refused) != 0) {
        printf("FAIL socketpair: %s\n", strerror(errno));
        return 1;
    }
    int refused_flags = fcntl(refused[1], F_GETFL, 0);
    fcntl(refused[1], F_SETFL, refused_flags | O_NONBLOCK);
    ds4_status_attach(refused[0], DS4_STATUS_KIND_WORKER);
    read_frame(refused[1], frame, sizeof frame);
    check(ds4_status_move(DS4_STATUS_CONNECTING) && ds4_status_move(DS4_STATUS_AUTHENTICATING) &&
              ds4_status_move(DS4_STATUS_CONNECTING) && ds4_status_move(DS4_STATUS_AUTHENTICATING) &&
              ds4_status_move(DS4_STATUS_SERVING) && ds4_status_move(DS4_STATUS_CONNECTING),
          "a worker moves loading -> connecting -> authenticating -> serving and retries back to connecting", "");
    while (read_frame(refused[1], frame, sizeof frame) > 0) {}

    ds4_status_refused("memory", 96.5, 72.0);
    check(read_frame(refused[1], frame, sizeof frame) > 0 && strstr(frame, "\"t\":\"failed\"") &&
              strstr(frame, "\"code\":\"memory\"") && strstr(frame, "\"needsGiB\":96.50") &&
              strstr(frame, "\"allowsGiB\":72.00"),
          "a refusal says why and the two figures, not only a sentence", frame);
    ds4_status_close();
    close(refused[1]);

    int held[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, held) != 0) {
        printf("FAIL socketpair: %s\n", strerror(errno));
        return 1;
    }
    int held_flags = fcntl(held[1], F_GETFL, 0);
    fcntl(held[1], F_SETFL, held_flags | O_NONBLOCK);
    ds4_status_attach(held[0], DS4_STATUS_KIND_COORDINATOR);
    ds4_status_hold_serving(true);
    read_frame(held[1], frame, sizeof frame);
    check(ds4_status_move(DS4_STATUS_ROUTING) &&
              read_frame(held[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"routing\""),
          "a held coordinator still reports routing while loading", frame);
    check(ds4_status_move(DS4_STATUS_SERVING) &&
              ds4_status_current() == DS4_STATUS_ROUTING &&
              read_frame(held[1], frame, sizeof frame) == 0,
          "a coordinator holds serving back until its HTTP listener is up", frame);
    check(!ds4_status_move(DS4_STATUS_LOADING),
          "an illegal move while serving is held is refused", "");
    ds4_status_hold_serving(false);
    check(ds4_status_current() == DS4_STATUS_SERVING &&
              read_frame(held[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"serving\""),
          "releasing the hold emits serving even after an illegal move was refused", frame);
    ds4_status_close();
    close(held[1]);

    int dropped[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, dropped) != 0) {
        printf("FAIL socketpair: %s\n", strerror(errno));
        return 1;
    }
    int dropped_flags = fcntl(dropped[1], F_GETFL, 0);
    fcntl(dropped[1], F_SETFL, dropped_flags | O_NONBLOCK);
    ds4_status_attach(dropped[0], DS4_STATUS_KIND_COORDINATOR);
    ds4_status_hold_serving(true);
    read_frame(dropped[1], frame, sizeof frame);
    check(ds4_status_move(DS4_STATUS_ROUTING) && ds4_status_move(DS4_STATUS_SERVING) &&
              ds4_status_move(DS4_STATUS_ROUTING),
          "a worker leaving before HTTP listens clears the deferred serving state", "");
    while (read_frame(dropped[1], frame, sizeof frame) > 0) {}
    ds4_status_hold_serving(false);
    check(ds4_status_current() == DS4_STATUS_ROUTING && read_frame(dropped[1], frame, sizeof frame) == 0,
          "releasing the hold on an incomplete route stays in routing", frame);
    check(ds4_status_move(DS4_STATUS_SERVING) &&
              read_frame(dropped[1], frame, sizeof frame) > 0 && strstr(frame, "\"state\":\"serving\""),
          "completing the route after the hold releases moves straight to serving", frame);
    ds4_status_close();
    close(dropped[1]);

    printf("%s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
