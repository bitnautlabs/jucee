#ifndef DS4_PEER_SOCKET_H
#define DS4_PEER_SOCKET_H

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#define DS4_PEER_KEEPALIVE_IDLE_SEC 5
#define DS4_PEER_KEEPALIVE_INTERVAL_SEC 2
#define DS4_PEER_KEEPALIVE_PROBES 3
#define DS4_PEER_UNACKED_DROP_SEC 10

static inline int ds4_peer_socket_watch(int fd) {
    int rc = 0;
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one)) != 0) rc = -1;
    int idle = DS4_PEER_KEEPALIVE_IDLE_SEC;
#if defined(TCP_KEEPALIVE)
    if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle)) != 0) rc = -1;
#elif defined(TCP_KEEPIDLE)
    if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle)) != 0) rc = -1;
#else
    (void)idle;
#endif
#if defined(TCP_KEEPINTVL)
    int interval = DS4_PEER_KEEPALIVE_INTERVAL_SEC;
    if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval)) != 0) rc = -1;
#endif
#if defined(TCP_KEEPCNT)
    int probes = DS4_PEER_KEEPALIVE_PROBES;
    if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) != 0) rc = -1;
#endif
#if defined(TCP_RXT_CONNDROPTIME)
    int drop = DS4_PEER_UNACKED_DROP_SEC;
    if (setsockopt(fd, IPPROTO_TCP, TCP_RXT_CONNDROPTIME, &drop, sizeof(drop)) != 0) rc = -1;
#elif defined(TCP_USER_TIMEOUT)
    unsigned int drop_ms = DS4_PEER_UNACKED_DROP_SEC * 1000u;
    if (setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &drop_ms, sizeof(drop_ms)) != 0) rc = -1;
#endif
    return rc;
}

#endif
