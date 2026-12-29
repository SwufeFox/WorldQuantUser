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

#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

static int send_all(int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char *)buf;
    while (n > 0) {
#ifdef MSG_NOSIGNAL
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, p, n, 0);
#endif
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

static void strip_trailing_slashes(char *path) {
    size_t len = strlen(path);
    while (len > 1 && path[len - 1] == '/') {
        path[--len] = '\0';
    }
}

static int is_writable_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode) && access(path, W_OK) == 0;
}

static int is_private_xdg_runtime_dir(const char *path) {
    char clean[PATH_MAX];
    int n = snprintf(clean, sizeof(clean), "%s", path);
    if (n <= 0 || (size_t)n >= sizeof(clean)) return 0;
    strip_trailing_slashes(clean);
    struct stat st;
    if (lstat(clean, &st) != 0) return 0;
    return S_ISDIR(st.st_mode) && st.st_uid == getuid() && (st.st_mode & 07777) == 0700;
}

static int expand_user_path(const char *raw, char *out, size_t out_size) {
    if (raw[0] == '~' && (raw[1] == '/' || raw[1] == '\0')) {
        const char *home = getenv("HOME");
        if (!home || !home[0]) return -1;
        int n = snprintf(out, out_size, "%s%s", home, raw + 1);
        return (n > 0 && (size_t)n < out_size) ? 0 : -1;
    }
    int n = snprintf(out, out_size, "%s", raw);
    return (n > 0 && (size_t)n < out_size) ? 0 : -1;
}

static int resolve_research_dir(char *out, size_t out_size) {
    const char *explicit = getenv("BRAIN_RESEARCH_DIR");
    if (explicit && explicit[0]) {
        return expand_user_path(explicit, out, out_size);
    }
    if (is_writable_dir("/data/worldquant-research")) {
        int n = snprintf(out, out_size, "/data/worldquant-research");
        return (n > 0 && (size_t)n < out_size) ? 0 : -1;
    }
    if (is_writable_dir("/srv/work/data/worldquant-research")) {
        int n = snprintf(out, out_size, "/srv/work/data/worldquant-research");
        return (n > 0 && (size_t)n < out_size) ? 0 : -1;
    }
    if (is_writable_dir("/data")) {
        int n = snprintf(out, out_size, "/data/worldquant-research");
        return (n > 0 && (size_t)n < out_size) ? 0 : -1;
    }
    const char *xdg_data = getenv("XDG_DATA_HOME");
    if (xdg_data && xdg_data[0]) {
        char base[PATH_MAX];
        if (expand_user_path(xdg_data, base, sizeof(base)) == 0) {
            strip_trailing_slashes(base);
            int n = snprintf(out, out_size, "%s/worldquant-research", base);
            return (n > 0 && (size_t)n < out_size) ? 0 : -1;
        }
    }
    const char *home = getenv("HOME");
    if (!home || !home[0]) return -1;
    int n = snprintf(out, out_size, "%s/.local/share/worldquant-research", home);
    return (n > 0 && (size_t)n < out_size) ? 0 : -1;
}

static const char *extract_research_dir_arg(int argc, char **argv) {
    const char *found = NULL;
    for (int i = 1; i < argc; ) {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) {
            break;
        }
        if (strcmp(tok, "--research-dir") == 0) {
            if (i + 1 < argc && argv[i + 1][0]) {
                found = argv[i + 1];
            }
            i += 2;
            continue;
        }
        if (strncmp(tok, "--research-dir=", 15) == 0) {
            if (tok[15] != '\0') {
                found = tok + 15;
            }
            i += 1;
            continue;
        }
        if (strcmp(tok, "--save") == 0) {
            i += 2;
            continue;
        }
        i += 1;
    }
    return found;
}

static int resolve_path_abs(const char *raw, char *out, size_t out_size) {
    char expanded[PATH_MAX];
    if (expand_user_path(raw, expanded, sizeof(expanded)) != 0) {
        return -1;
    }
    if (expanded[0] == '/') {
        int n = snprintf(out, out_size, "%s", expanded);
        return (n > 0 && (size_t)n < out_size) ? 0 : -1;
    }
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd))) {
        return -1;
    }
    strip_trailing_slashes(cwd);
    int n = snprintf(out, out_size, "%s/%s", cwd, expanded);
    return (n > 0 && (size_t)n < out_size) ? 0 : -1;
}

static int resolve_socket_path(int argc, char **argv, char *out, size_t out_size) {
    const char *env_sock = getenv("WQ_RESEARCH_APP_SOCK");
    if (env_sock && env_sock[0]) {
        if (strlen(env_sock) >= out_size) {
            fprintf(stderr, "wq-research-app socket path exceeds %zu bytes: %s\n", out_size - 1, env_sock);
            return -1;
        }
        memcpy(out, env_sock, strlen(env_sock) + 1);
        return 0;
    }

    const char *xdg_runtime = getenv("XDG_RUNTIME_DIR");
    if (xdg_runtime && xdg_runtime[0] && is_private_xdg_runtime_dir(xdg_runtime)) {
        char clean[PATH_MAX];
        int cn = snprintf(clean, sizeof(clean), "%s", xdg_runtime);
        if (cn > 0 && (size_t)cn < sizeof(clean)) {
            strip_trailing_slashes(clean);
            int n = snprintf(out, out_size, "%s/wq_research_app/app.sock", clean);
            if (n > 0 && (size_t)n < out_size) return 0;
        }
    }

    char rdir[PATH_MAX];
    const char *cli_rdir = extract_research_dir_arg(argc, argv);
    if (cli_rdir && resolve_path_abs(cli_rdir, rdir, sizeof(rdir)) == 0) {
        strip_trailing_slashes(rdir);
        int n = snprintf(out, out_size, "%s/daemon/wq_research_app.sock", rdir);
        if (n > 0 && (size_t)n < out_size) return 0;
    }

    if (resolve_research_dir(rdir, sizeof(rdir)) == 0) {
        strip_trailing_slashes(rdir);
        int n = snprintf(out, out_size, "%s/daemon/wq_research_app.sock", rdir);
        if (n > 0 && (size_t)n < out_size) return 0;
    }

    const char *home = getenv("HOME");
    if (home && home[0]) {
        char clean_home[PATH_MAX];
        int hn = snprintf(clean_home, sizeof(clean_home), "%s", home);
        if (hn > 0 && (size_t)hn < sizeof(clean_home)) {
            strip_trailing_slashes(clean_home);
            int n = snprintf(out, out_size, "%s/.cache/wq_research_app/app.sock", clean_home);
            if (n > 0 && (size_t)n < out_size) return 0;
        }
    }

    fprintf(stderr, "wq-research-app default Unix socket path exceeds %zu bytes\n", out_size - 1);
    return -1;
}

static int validate_socket_target(const char *sock_path) {
    char parent[PATH_MAX];
    const char *slash = strrchr(sock_path, '/');
    if (!slash) {
        snprintf(parent, sizeof(parent), ".");
    } else if (slash == sock_path) {
        snprintf(parent, sizeof(parent), "/");
    } else {
        size_t plen = (size_t)(slash - sock_path);
        if (plen >= sizeof(parent)) {
            fprintf(stderr, "wq-research-app socket parent path too long: %s\n", sock_path);
            return -1;
        }
        memcpy(parent, sock_path, plen);
        parent[plen] = '\0';
        strip_trailing_slashes(parent);
    }

    uid_t uid = getuid();
    struct stat pst;
    if (lstat(parent, &pst) != 0) {
        fprintf(stderr, "wq-research-app not running at %s (parent directory unavailable)\n", sock_path);
        return -1;
    }
    if (!S_ISDIR(pst.st_mode) || pst.st_uid != uid || (pst.st_mode & 0077) != 0) {
        fprintf(stderr, "wq-research-app refusing unsafe socket parent directory: %s\n", parent);
        return -1;
    }

    struct stat sst;
    if (lstat(sock_path, &sst) != 0) {
        fprintf(stderr, "wq-research-app not running at %s (start: sudo systemctl start wq-research-app)\n", sock_path);
        return -1;
    }
    if (!S_ISSOCK(sst.st_mode) || sst.st_uid != uid) {
        fprintf(stderr, "wq-research-app refusing unsafe socket file: %s\n", sock_path);
        return -1;
    }
    return 0;
}

static int has_arg(int argc, char **argv, const char *flag) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], flag) == 0) return 1;
    }
    return 0;
}

static int has_flag_before_dd(int argc, char **argv, const char *flag) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) return 0;
        if (strcmp(argv[i], flag) == 0) return 1;
    }
    return 0;
}

static int uses_stdin_arg(int argc, char **argv) {
    for (int i = 1; i < argc; ) {
        if (strcmp(argv[i], "--save") == 0) {
            i += 2;
            continue;
        }
        if (strcmp(argv[i], "-") == 0) return 1;
        i += 1;
    }
    return 0;
}

static int has_cli_envelope_flag_before_dd(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) return 0;
        if (strcmp(tok, "--research-dir") == 0 || strncmp(tok, "--research-dir=", 15) == 0 ||
            strcmp(tok, "--save") == 0 || strncmp(tok, "--save=", 7) == 0 ||
            strcmp(tok, "--compact") == 0 || strcmp(tok, "--quiet") == 0 ||
            strcmp(tok, "--verbose") == 0 || strcmp(tok, "--stream") == 0) {
            return 1;
        }
    }
    return 0;
}

static int is_known_bool_flag(const char *tok) {
    static const char *const bool_flags[] = {
        "--compact", "--quiet", "--verbose", "--stream", "--no-daemon",
        "--offline", "--text", "--json", "--drift", "--sync", NULL
    };
    for (int i = 0; bool_flags[i] != NULL; i++) {
        if (strcmp(tok, bool_flags[i]) == 0) return 1;
    }
    return 0;
}

static void extract_cmd_pair(int argc, char **argv, const char **cmd_out, const char **sub_out) {
    const char *found[2] = {NULL, NULL};
    int count = 0;
    for (int i = 1; i < argc && count < 2; ) {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) {
            i += 1;
            while (i < argc && count < 2) {
                found[count++] = argv[i++];
            }
            break;
        }
        if (strcmp(tok, "--research-dir") == 0 || strcmp(tok, "--save") == 0) {
            i += 2;
            continue;
        }
        if (tok[0] == '-' && tok[1] == '-') {
            if (strchr(tok, '=') != NULL || is_known_bool_flag(tok)) {
                i += 1;
                continue;
            }
            if (count > 0) {
                break;
            }
            i += 1;
            continue;
        }
        found[count++] = tok;
        i += 1;
    }
    *cmd_out = found[0];
    *sub_out = found[1];
}

static int is_prior_shorthand(const char *tok) {
    return strcmp(tok, "score-spec") == 0 || strcmp(tok, "recommend") == 0 ||
           strcmp(tok, "gems") == 0 || strcmp(tok, "datasets") == 0;
}

static int is_fast_cli_command(int argc, char **argv) {
    static const char *const fast_cmds[] = {
        "gm", "brief", "help", "schema", "labs", "runs", "inspect", "inbox",
        "shelf", "ledger", "daemon", "auth", "catalog", "wave", "book", "alpha",
        NULL
    };
    if (has_flag_before_dd(argc, argv, "--no-daemon") || uses_stdin_arg(argc, argv)) return 0;

    const char *first = argv[1];
    if (is_prior_shorthand(first)) {
        return 1;
    }

    const char *cmd = NULL, *sub = NULL;
    extract_cmd_pair(argc, argv, &cmd, &sub);
    if (!cmd) return 0;

    if (strcmp(cmd, "lint") == 0) {
        return has_flag_before_dd(argc, argv, "--offline");
    }
    if (has_flag_before_dd(argc, argv, "--refresh")) return 0;

    int in_fast = 0;
    for (int i = 0; fast_cmds[i] != NULL; i++) {
        if (strcmp(cmd, fast_cmds[i]) == 0) {
            in_fast = 1;
            break;
        }
    }
    if (!in_fast) return 0;

    if (strcmp(cmd, "daemon") == 0) {
        return sub && (strcmp(sub, "ping") == 0 || strcmp(sub, "reload") == 0);
    }
    if (strcmp(cmd, "auth") == 0) {
        return sub && (strcmp(sub, "themes") == 0 || strcmp(sub, "cache") == 0);
    }
    if (strcmp(cmd, "catalog") == 0) {
        return sub && strcmp(sub, "mine") == 0;
    }
    if (strcmp(cmd, "wave") == 0) {
        return sub && strcmp(sub, "gate") == 0;
    }
    if (strcmp(cmd, "book") == 0) {
        if (!sub) return 0;
        if (strcmp(sub, "health") == 0 || strcmp(sub, "independence") == 0 || strcmp(sub, "marginal") == 0) {
            return 1;
        }
        if (strcmp(sub, "pyramids") == 0) {
            return !has_arg(argc, argv, "sync");
        }
        return 0;
    }
    if (strcmp(cmd, "alpha") == 0) {
        if (!sub) return 0;
        if (strcmp(sub, "near") == 0 || strcmp(sub, "resurrect") == 0) return 1;
        if (strcmp(sub, "preflight") == 0) return has_flag_before_dd(argc, argv, "--offline");
        if (strcmp(sub, "crowd-proxy") == 0) return !has_flag_before_dd(argc, argv, "--fetch-missing");
        return 0;
    }
    if (strcmp(cmd, "gm") == 0 && has_arg(argc, argv, "prior") && has_arg(argc, argv, "build")) {
        return 0;
    }
    if (strcmp(cmd, "shelf") == 0 && ((sub && strcmp(sub, "sync") == 0) || (!sub && has_arg(argc, argv, "sync")))) return 0;
    if (strcmp(cmd, "ledger") == 0 && (
        (sub && (strcmp(sub, "sync") == 0 || strcmp(sub, "record") == 0)) ||
        (!sub && (has_arg(argc, argv, "sync") || has_arg(argc, argv, "record")))
    )) return 0;
    if (strcmp(cmd, "brief") == 0 && (has_flag_before_dd(argc, argv, "--drift") || has_flag_before_dd(argc, argv, "--sync"))) return 0;
    return 1;
}

static int is_readable_regular_file(const char *path) {
    struct stat st;
    return path && path[0] == '/' &&
           stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
           access(path, R_OK) == 0;
}

static int locate_research_cli(char *out, size_t out_size) {
    const char *env_cli = getenv("WQ_RESEARCH_CLI");
    if (env_cli && env_cli[0]) {
        if (is_readable_regular_file(env_cli)) {
            int n = snprintf(out, out_size, "%s", env_cli);
            if (n > 0 && (size_t)n < out_size) return 0;
        }
        return -1;
    }
    char exe[PATH_MAX];
    ssize_t r = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (r > 0) {
        exe[r] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            int n = snprintf(out, out_size, "%s/research_cli.py", exe);
            if (n > 0 && (size_t)n < out_size && is_readable_regular_file(out)) return 0;
            n = snprintf(out, out_size, "%s/../research_cli.py", exe);
            if (n > 0 && (size_t)n < out_size && is_readable_regular_file(out)) return 0;
        }
    }
#ifdef WQ_DEFAULT_RESEARCH_CLI
    {
        const char *default_cli = WQ_DEFAULT_RESEARCH_CLI;
        if (is_readable_regular_file(default_cli)) {
            int n = snprintf(out, out_size, "%s", default_cli);
            if (n > 0 && (size_t)n < out_size) return 0;
        }
    }
#endif
    return -1;
}

static int exec_direct_cli(int argc, char **argv) {
    char cli_path[PATH_MAX];
    if (locate_research_cli(cli_path, sizeof(cli_path)) == 0) {
        int shorthand = is_prior_shorthand(argv[1]);
        char **exec_argv = (char **)calloc((size_t)argc + 7, sizeof(char *));
        if (exec_argv) {
            int j = 0;
            int seen_dd = 0;
            exec_argv[j++] = "python3";
            exec_argv[j++] = cli_path;
            if (shorthand) {
                exec_argv[j++] = "gm";
                exec_argv[j++] = "--text";
                exec_argv[j++] = "prior";
            }
            for (int i = 1; i < argc; i++) {
                if (!seen_dd && strcmp(argv[i], "--") == 0) {
                    seen_dd = 1;
                    exec_argv[j++] = argv[i];
                    continue;
                }
                if (!seen_dd && strcmp(argv[i], "--no-daemon") == 0) {
                    continue;
                }
                exec_argv[j++] = argv[i];
            }
            exec_argv[j] = NULL;
            execvp("python3", exec_argv);
            free(exec_argv);
        }
    }
    fprintf(stderr,
            "wq: command '%s' bypasses warm socket; set WQ_RESEARCH_CLI or run research_cli.py directly\n",
            argv[1]);
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: wq <gm|daemon|book|ledger|alpha|catalog|wave|auth|...> [args...]\n"
                "  Shorthands: wq score-spec ... | wq recommend ... | wq gems ...\n");
        return 2;
    }

    if (!is_fast_cli_command(argc, argv)) {
        return exec_direct_cli(argc, argv);
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (resolve_socket_path(argc, argv, addr.sun_path, sizeof(addr.sun_path)) < 0) {
        return 1;
    }
    if (validate_socket_target(addr.sun_path) < 0) {
        return 1;
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "wq-research-app not running at %s (start: python3 research_cli.py daemon start)\n", addr.sun_path);
        close(fd);
        return 1;
    }

#ifdef SO_PEERCRED
    struct ucred cred;
    socklen_t cred_len = sizeof(cred);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) < 0 ||
        cred_len != sizeof(cred) ||
        cred.uid != getuid()) {
        fprintf(stderr, "wq-research-app peer UID verification failed for %s\n", addr.sun_path);
        close(fd);
        return 1;
    }
#endif

    char cwd[4096];
    if (!getcwd(cwd, sizeof(cwd))) strcpy(cwd, "/srv/work");

    const char *cmd = argv[1];
    Buf req = {0};

    if (argc == 3 && strcmp(cmd, "daemon") == 0 &&
        (strcmp(argv[2], "ping") == 0 || strcmp(argv[2], "reload") == 0)) {
        buf_puts(&req, "{\"mode\":\"control\",\"tool\":");
        buf_json_str(&req, argv[2]);
        buf_puts(&req, "}\n");
    } else if (is_prior_shorthand(cmd) && !has_cli_envelope_flag_before_dd(argc, argv)) {
        buf_puts(&req, "{\"mode\":\"tool\",\"tool\":\"prior_ranker\",\"cwd\":");
        buf_json_str(&req, cwd);
        buf_puts(&req, ",\"argv\":[");
        for (int i = 1; i < argc; i++) {
            if (i > 1) buf_puts(&req, ",");
            buf_json_str(&req, argv[i]);
        }
        buf_puts(&req, "]}\n");
    } else if (is_prior_shorthand(cmd)) {
        buf_puts(&req, "{\"mode\":\"cli\",\"cwd\":");
        buf_json_str(&req, cwd);
        buf_puts(&req, ",\"argv\":[\"gm\",\"--text\",\"prior\"");
        for (int i = 1; i < argc; i++) {
            buf_puts(&req, ",");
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

    signal(SIGPIPE, SIG_IGN);
    int send_err = 0;
    if (send_all(fd, req.data, req.len) < 0) {
        if (errno != EPIPE && errno != ECONNRESET) {
            perror("send");
            free(req.data);
            close(fd);
            return 1;
        }
        send_err = errno;
    }
    free(req.data);

    unsigned char hdr[12];
    if (read_exact(fd, hdr, 12) < 0) {
        if (send_err != 0) {
            errno = send_err;
            perror("send");
        } else {
            fprintf(stderr, "wq-research-app closed connection before response\n");
        }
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
