#ifndef DS4_LINK_AUTH_H
#define DS4_LINK_AUTH_H

#include <CommonCrypto/CommonHMAC.h>
#include <ctype.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DS4_LINK_NONCE 16u
#define DS4_LINK_MAC 32u

static inline bool ds4_link_auth_error(const char *why) {
    return why && (strstr(why, "run token") != NULL ||
                   strstr(why, "run's token") != NULL ||
                   strstr(why, "DS4_TP_TOKEN") != NULL ||
                   strstr(why, "not in one cluster") != NULL ||
                   strstr(why, "not a rank of this run") != NULL ||
                   strstr(why, "token's answer") != NULL);
}

static inline int ds4_link_token(uint8_t token[32]) {
    const char *hex = getenv("DS4_TP_TOKEN");
    if (!hex || !hex[0]) return 0;
    if (strlen(hex) != 64u) return -1;
    for (int i = 0; i < 32; i++) {
        const char a = hex[2 * i], b = hex[2 * i + 1];
        if (!isxdigit((unsigned char)a) || !isxdigit((unsigned char)b)) return -1;
        const char pair[3] = {a, b, '\0'};
        token[i] = (uint8_t)strtoul(pair, NULL, 16);
    }
    return 1;
}

static inline void ds4_link_nonce(uint8_t nonce[DS4_LINK_NONCE]) {
    arc4random_buf(nonce, DS4_LINK_NONCE);
}

static inline void ds4_link_mac(const uint8_t token[32], const char *label, uint32_t sender,
                                const uint8_t *sender_nonce, const uint8_t *receiver_nonce,
                                uint8_t mac[DS4_LINK_MAC]) {
    CCHmacContext ctx;
    CCHmacInit(&ctx, kCCHmacAlgSHA256, token, 32);
    CCHmacUpdate(&ctx, label, strlen(label));
    const uint8_t s[4] = {(uint8_t)sender, (uint8_t)(sender >> 8), (uint8_t)(sender >> 16),
                          (uint8_t)(sender >> 24)};
    CCHmacUpdate(&ctx, s, sizeof(s));
    if (sender_nonce) CCHmacUpdate(&ctx, sender_nonce, DS4_LINK_NONCE);
    if (receiver_nonce) CCHmacUpdate(&ctx, receiver_nonce, DS4_LINK_NONCE);
    CCHmacFinal(&ctx, mac);
}

static inline int ds4_link_write_full(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len) {
        const ssize_t n = write(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        p += n;
        len -= (size_t)n;
    }
    return 1;
}

static inline int ds4_link_read_full(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len) {
        const ssize_t n = read(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        p += n;
        len -= (size_t)n;
    }
    return 1;
}

static inline int ds4_link_prove(int fd, const char *label, const char *what,
                                 uint32_t mine_set, uint32_t theirs_set,
                                 uint32_t me, uint32_t them,
                                 const uint8_t my_nonce[DS4_LINK_NONCE],
                                 const uint8_t their_nonce[DS4_LINK_NONCE],
                                 char *err, size_t errlen) {
    if (!mine_set && !theirs_set) return 1;
    if (mine_set != theirs_set) {
        snprintf(err, errlen, "%s: %s: the two machines are not in one cluster", what,
                 mine_set ? "this end holds this run's token and the other does not"
                          : "the other end holds a run token and this end has none");
        return 0;
    }
    uint8_t token[32];
    if (ds4_link_token(token) != 1) {
        snprintf(err, errlen, "%s: DS4_TP_TOKEN is not 64 hex digits", what);
        return 0;
    }
    uint8_t mine[DS4_LINK_MAC], want[DS4_LINK_MAC], got[DS4_LINK_MAC];
    ds4_link_mac(token, label, me, my_nonce, their_nonce, mine);
    ds4_link_mac(token, label, them, their_nonce, my_nonce, want);
    memset(token, 0, sizeof(token));
    if (!ds4_link_write_full(fd, mine, sizeof(mine)) || !ds4_link_read_full(fd, got, sizeof(got))) {
        snprintf(err, errlen, "%s: the token's answer was not exchanged", what);
        return 0;
    }
    if (timingsafe_bcmp(want, got, sizeof(want)) != 0) {
        snprintf(err, errlen, "%s: the other end does not hold this run's token: it is not a rank of this "
                 "run", what);
        return 0;
    }
    return 1;
}

static inline int ds4_link_side_challenge(int fd) {
    uint8_t token[32];
    const int t = ds4_link_token(token);
    if (t == 0) return 1;
    if (t < 0) return 0;
    uint8_t nonce[DS4_LINK_NONCE], want[DS4_LINK_MAC], got[DS4_LINK_MAC];
    ds4_link_nonce(nonce);
    ds4_link_mac(token, "ds4 side v1", 0u, nonce, NULL, want);
    memset(token, 0, sizeof(token));
    if (!ds4_link_write_full(fd, nonce, sizeof(nonce)) || !ds4_link_read_full(fd, got, sizeof(got))) return 0;
    return timingsafe_bcmp(want, got, sizeof(want)) == 0;
}

static inline int ds4_link_side_answer(int fd) {
    uint8_t token[32];
    const int t = ds4_link_token(token);
    if (t == 0) return 1;
    if (t < 0) return 0;
    uint8_t nonce[DS4_LINK_NONCE], mac[DS4_LINK_MAC];
    if (!ds4_link_read_full(fd, nonce, sizeof(nonce))) { memset(token, 0, sizeof(token)); return 0; }
    ds4_link_mac(token, "ds4 side v1", 0u, nonce, NULL, mac);
    memset(token, 0, sizeof(token));
    return ds4_link_write_full(fd, mac, sizeof(mac));
}

#endif
