/* Ultra-low-latency (~1ms) native C Unix-socket client for the unified
 * WorldQuant `research_cli.py` main CLI app process.
 *
 * Build: gcc -O2 -Wall -Wextra -o /srv/work/bin/wq research_app/wq_client.c
 * Usage:
 *   wq prior score-spec SPEC.json --top 15 [--text]
 *   wq prior recommend --region GLB --top 25 [--text]
 *   wq prior gems --region GLB --top 15 [--text]
 *   wq svd --book-svd [--text]
 *   wq svd --ledger LEDGER.jsonl --top 10 [--text]
 *   wq rsm --ledgers ... --checks ... [--text]
 *   wq themes list | wq alpha list --limit 5 --compact | wq app status
 *   (shorthands: `wq score-spec ...`, `wq recommend ...`, `wq gems ...` -> `prior <cmd> --text`)
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_grow(Buf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *p = (char *)realloc(b->data, ncap);
    if (!p) { perror("realloc"); exit(1); }
    b->data = p;
    b->cap = ncap;
}

static void buf_puts(Buf *b, const char *s) {
    size_t n = strlen(s);
    buf_grow(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void buf_json_str(Buf *b, const char *s) {
    buf_puts(b, "\"");
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"') buf_puts(b, "\\\"");
        else if (*p == '\\') buf_puts(b, "\\\\");
        else if (*p == '\n') buf_puts(b, "\\n");
        else if (*p == '\r') buf_puts(b, "\\r");
        else if (*p == '\t') buf_puts(b, "\\t");
        else if (*p < 0x20) {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", *p);
            buf_puts(b, esc);
        } else {
            buf_grow(b, 1);
            b->data[b->len++] = (char)*p;
            b->data[b->len] = '\0';
        }
    }
    buf_puts(b, "\"");
}

static int write_all(int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int read_exact(int fd, void *buf, size_t n) {
    unsigned char *p = (unsigned char *)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += (size_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static int relay_exact(int src_fd, int dst_fd, uint32_t n) {
    char tmp[65536];
    while (n > 0) {
        size_t chunk = n < sizeof(tmp) ? n : sizeof(tmp);
        ssize_t r = read(src_fd, tmp, chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        if (write_all(dst_fd, tmp, (size_t)r) < 0) return -1;
        n -= (uint32_t)r;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: wq <prior|svd|rsm|app|themes|alpha|catalog|...> [args...]\n"
                "  Shorthands: wq score-spec ... | wq recommend ... | wq gems ...\n");
        return 2;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    const char *env_sock = getenv("WQ_RESEARCH_APP_SOCK");
    if (env_sock && env_sock[0]) {
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", env_sock);
    } else {
        snprintf(addr.sun_path, sizeof(addr.sun_path), "/tmp/wq_research_app_%u.sock", (unsigned)getuid());
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "wq-research-app not running at %s (start: sudo systemctl start wq-research-app)\n", addr.sun_path);
        close(fd);
        return 1;
    }

    char cwd[4096];
    if (!getcwd(cwd, sizeof(cwd))) strcpy(cwd, "/srv/work");

    const char *cmd = argv[1];
    Buf req = {0};

    if (strcmp(cmd, "app") == 0 && argc >= 3 &&
        (strcmp(argv[2], "status") == 0 || strcmp(argv[2], "ping") == 0 || strcmp(argv[2], "reload") == 0)) {
        buf_puts(&req, "{\"mode\":\"control\",\"tool\":");
        buf_json_str(&req, argv[2]);
        buf_puts(&req, "}\n");
    } else if (strcmp(cmd, "score-spec") == 0 || strcmp(cmd, "recommend") == 0 || strcmp(cmd, "gems") == 0) {
        buf_puts(&req, "{\"mode\":\"tool\",\"tool\":\"prior_ranker\",\"cwd\":");
        buf_json_str(&req, cwd);
        buf_puts(&req, ",\"argv\":[");
        for (int i = 1; i < argc; i++) {
            if (i > 1) buf_puts(&req, ",");
            buf_json_str(&req, argv[i]);
        }
        buf_puts(&req, "]}\n");
    } else {
        buf_puts(&req, "{\"mode\":\"cli\",\"cwd\":");
        buf_json_str(&req, cwd);
        buf_puts(&req, ",\"argv\":[");
        for (int i = 1; i < argc; i++) {
            if (i > 1) buf_puts(&req, ",");
            buf_json_str(&req, argv[i]);
        }
        buf_puts(&req, "]}\n");
    }

    if (write_all(fd, req.data, req.len) < 0) {
        perror("write");
        free(req.data);
        close(fd);
        return 1;
    }
    free(req.data);

    unsigned char hdr[12];
    if (read_exact(fd, hdr, 12) < 0) {
        fprintf(stderr, "wq-research-app closed connection before response\n");
        close(fd);
        return 1;
    }
    int32_t rc = 0;
    uint32_t out_len = 0, err_len = 0;
    memcpy(&rc, hdr, 4);
    memcpy(&out_len, hdr + 4, 4);
    memcpy(&err_len, hdr + 8, 4);

    if (out_len > 0 && relay_exact(fd, STDOUT_FILENO, out_len) < 0) { close(fd); return 1; }
    if (err_len > 0 && relay_exact(fd, STDERR_FILENO, err_len) < 0) { close(fd); return 1; }

    close(fd);
    return (int)rc;
}
