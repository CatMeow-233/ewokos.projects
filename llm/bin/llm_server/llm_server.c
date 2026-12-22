/*
 * llm_server - OpenAI-compatible HTTP API for the libllm engine.
 *
 *   llm_server <model.gguf> [cubin-dir|image] [--port N] [--ctx N]
 *
 * Routes:
 *   GET  /v1/models
 *   POST /v1/chat/completions   (stream:true SSE and stream:false)
 *   POST /v1/completions        (stream:true SSE and stream:false)
 *
 * One connection per pthread; a global mutex serializes inference (one
 * GPU context).  JSON requests are parsed with tinyjson after a \uXXXX ->
 * UTF-8 preprocess pass (tinyjson's lexer leaves \u escapes literal);
 * responses are serialized here with full string escaping (tinyjson's
 * writer emits raw string bytes).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#ifdef LLM_HOST
#include <signal.h>
#endif
#include <llm.h>
#include <tinyjson/tinyjson.h>

#define MAX_BODY (1024 * 1024)
#define MAX_HDR  (64 * 1024)

static llm_engine *engine;
static const char *model_id = "llm";
static pthread_mutex_t infer_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned req_counter;

/* ---------------- dynamic string buffer ---------------- */

typedef struct {
    char *s;
    size_t len, cap;
} sb_t;

static void sb_init(sb_t *b)
{
    b->cap = 256;
    b->s = malloc(b->cap);
    b->s[0] = 0;
    b->len = 0;
}

static void sb_addn(sb_t *b, const char *s, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        while (b->len + n + 1 > b->cap)
            b->cap *= 2;
        b->s = realloc(b->s, b->cap);
    }
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = 0;
}

static void sb_add(sb_t *b, const char *s)
{
    sb_addn(b, s, strlen(s));
}

static void sb_free(sb_t *b)
{
    free(b->s);
    b->s = NULL;
    b->len = b->cap = 0;
}

/* JSON string escaping; UTF-8 bytes >= 0x80 pass through verbatim */
static void sb_json_str(sb_t *b, const char *s)
{
    static const char hex[] = "0123456789abcdef";
    sb_add(b, "\"");
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  sb_add(b, "\\\""); break;
        case '\\': sb_add(b, "\\\\"); break;
        case '\n': sb_add(b, "\\n"); break;
        case '\r': sb_add(b, "\\r"); break;
        case '\t': sb_add(b, "\\t"); break;
        case '\b': sb_add(b, "\\b"); break;
        case '\f': sb_add(b, "\\f"); break;
        default:
            if (*p < 0x20) {
                char esc[7] = { '\\', 'u', '0', '0', hex[*p >> 4],
                                hex[*p & 15], 0 };
                sb_add(b, esc);
            } else {
                sb_addn(b, (const char *)p, 1);
            }
        }
    }
    sb_add(b, "\"");
}

/* ---------------- \uXXXX -> UTF-8 preprocess (inside JSON strings only) -- */

static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int hex4(const char *p, uint32_t *out)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval(p[i]);
        if (h < 0)
            return 0;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 1;
}

static void utf8_emit(sb_t *b, uint32_t cp)
{
    char u[4];
    int n;
    if (cp < 0x80) { u[0] = (char)cp; n = 1; }
    else if (cp < 0x800) {
        u[0] = (char)(0xC0 | (cp >> 6));
        u[1] = (char)(0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp < 0x10000) {
        u[0] = (char)(0xE0 | (cp >> 12));
        u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char)(0x80 | (cp & 0x3F));
        n = 3;
    } else {
        u[0] = (char)(0xF0 | (cp >> 18));
        u[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (char)(0x80 | (cp & 0x3F));
        n = 4;
    }
    sb_addn(b, u, (size_t)n);
}

static void json_unescape_u(const char *body, sb_t *out)
{
    int in_str = 0;
    const char *p = body;
    while (*p) {
        if (!in_str) {
            if (*p == '"')
                in_str = 1;
            sb_addn(out, p, 1);
            p++;
            continue;
        }
        if (*p == '"') {
            in_str = 0;
            sb_addn(out, p, 1);
            p++;
            continue;
        }
        if (*p == '\\' && p[1]) {
            if (p[1] == 'u') {
                uint32_t cp;
                if (hex4(p + 2, &cp)) {
                    p += 6;
                    if (cp >= 0xD800 && cp <= 0xDBFF &&
                        p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo;
                        if (hex4(p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF)
                        cp = 0xFFFD;   /* lone surrogate */
                    utf8_emit(out, cp);
                    continue;
                }
            }
            sb_addn(out, p, 2);   /* other escapes: tinyjson handles them */
            p += 2;
            continue;
        }
        sb_addn(out, p, 1);
        p++;
    }
}

/* ---------------- strict JSON parser ----------------
 * tinyjson's own parser loops forever on malformed input (no EOF guard in
 * the object/array loops) and lexes '-' as a char token, so we parse strict
 * JSON here and build the tinyjson var tree with its constructors. */

typedef struct {
    const char *p;
    int err;
    int depth;
} jp_t;

static json_var_t *jp_value(jp_t *j);

static void jp_ws(jp_t *j)
{
    while (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')
        j->p++;
}

static int jp_hex4(const char *p, uint32_t *out)
{
    return hex4(p, out);
}

static json_var_t *jp_string(jp_t *j)
{
    sb_t b;
    sb_init(&b);
    j->p++;   /* opening quote */
    while (*j->p && *j->p != '"') {
        unsigned char c = (unsigned char)*j->p;
        if (c < 0x20) {
            j->err = 1;
            break;
        }
        if (c == '\\') {
            j->p++;
            switch (*j->p) {
            case '"': sb_add(&b, "\""); break;
            case '\\': sb_add(&b, "\\"); break;
            case '/': sb_add(&b, "/"); break;
            case 'b': sb_add(&b, "\b"); break;
            case 'f': sb_add(&b, "\f"); break;
            case 'n': sb_add(&b, "\n"); break;
            case 'r': sb_add(&b, "\r"); break;
            case 't': sb_add(&b, "\t"); break;
            case 'u': {
                uint32_t cp;
                if (!jp_hex4(j->p + 1, &cp)) {
                    j->err = 1;
                    break;
                }
                j->p += 5;
                utf8_emit(&b, cp);
                continue;
            }
            default: j->err = 1;
            }
            if (j->err)
                break;
            j->p++;
        } else {
            sb_addn(&b, (const char *)&c, 1);
            j->p++;
        }
    }
    if (*j->p != '"')
        j->err = 1;
    else
        j->p++;
    json_var_t *v = NULL;
    if (!j->err)
        v = json_var_new_str(b.s);
    sb_free(&b);
    return v;
}

static json_var_t *jp_number(jp_t *j)
{
    char buf[64];
    int n = 0;
    int is_float = 0;
#define TAKE(c) do { if (n < 63) buf[n++] = (c); j->p++; } while (0)
    if (*j->p == '-')
        TAKE('-');
    if (*j->p == '0') {
        TAKE('0');
    } else if (*j->p >= '1' && *j->p <= '9') {
        while (*j->p >= '0' && *j->p <= '9')
            TAKE(*j->p);
    } else {
        j->err = 1;
        return NULL;
    }
    if (*j->p == '.') {
        is_float = 1;
        TAKE('.');
        if (!(*j->p >= '0' && *j->p <= '9')) {
            j->err = 1;
            return NULL;
        }
        while (*j->p >= '0' && *j->p <= '9')
            TAKE(*j->p);
    }
    if (*j->p == 'e' || *j->p == 'E') {
        is_float = 1;
        TAKE(*j->p);
        if (*j->p == '+' || *j->p == '-')
            TAKE(*j->p);
        if (!(*j->p >= '0' && *j->p <= '9')) {
            j->err = 1;
            return NULL;
        }
        while (*j->p >= '0' && *j->p <= '9')
            TAKE(*j->p);
    }
#undef TAKE
    buf[n] = 0;
    if (!is_float) {
        long long ll = strtoll(buf, NULL, 10);
        if (ll >= -2147483647LL - 1 && ll <= 2147483647LL)
            return json_var_new_int((int)ll);
    }
    return json_var_new_float((float)atof(buf));
}

static json_var_t *jp_object(jp_t *j)
{
    j->p++;   /* '{' */
    json_var_t *obj = json_var_new_obj(NULL, NULL);
    jp_ws(j);
    if (*j->p == '}') {
        j->p++;
        return obj;
    }
    for (;;) {
        jp_ws(j);
        if (*j->p != '"') {
            j->err = 1;
            break;
        }
        json_var_t *key = jp_string(j);
        if (!key)
            break;
        const char *name = json_var_get_str(key);
        jp_ws(j);
        if (*j->p != ':') {
            json_var_unref(key);
            j->err = 1;
            break;
        }
        j->p++;
        jp_ws(j);
        json_var_t *v = jp_value(j);
        if (!v) {
            json_var_unref(key);
            break;
        }
        json_var_add(obj, name, v);
        json_var_unref(key);
        jp_ws(j);
        if (*j->p == ',') {
            j->p++;
            continue;
        }
        if (*j->p == '}') {
            j->p++;
            return obj;
        }
        j->err = 1;
        break;
    }
    json_var_unref(obj);
    return NULL;
}

static json_var_t *jp_array(jp_t *j)
{
    j->p++;   /* '[' */
    json_var_t *arr = json_var_new_array();
    jp_ws(j);
    if (*j->p == ']') {
        j->p++;
        return arr;
    }
    for (;;) {
        jp_ws(j);
        json_var_t *v = jp_value(j);
        if (!v)
            break;
        json_var_array_add(arr, v);
        jp_ws(j);
        if (*j->p == ',') {
            j->p++;
            continue;
        }
        if (*j->p == ']') {
            j->p++;
            return arr;
        }
        j->err = 1;
        break;
    }
    json_var_unref(arr);
    return NULL;
}

static json_var_t *jp_value(jp_t *j)
{
    if (j->err)
        return NULL;
    if (++j->depth > 64) {
        j->err = 1;
        return NULL;
    }
    json_var_t *v = NULL;
    char c = *j->p;
    if (c == '"')
        v = jp_string(j);
    else if (c == '{')
        v = jp_object(j);
    else if (c == '[')
        v = jp_array(j);
    else if (c == '-' || (c >= '0' && c <= '9'))
        v = jp_number(j);
    else if (!strncmp(j->p, "true", 4)) {
        j->p += 4;
        v = json_var_new_bool(1);
    } else if (!strncmp(j->p, "false", 5)) {
        j->p += 5;
        v = json_var_new_bool(0);
    } else if (!strncmp(j->p, "null", 4)) {
        j->p += 4;
        v = json_var_new_null();
    } else
        j->err = 1;
    j->depth--;
    return v;
}

static json_var_t *jp_parse(const char *s)
{
    jp_t j = { s, 0, 0 };
    jp_ws(&j);
    json_var_t *v = jp_value(&j);
    if (v) {
        jp_ws(&j);
        if (*j.p || j.err) {
            json_var_unref(v);
            return NULL;
        }
    }
    return j.err ? NULL : v;
}

/* ---------------- socket helpers ---------------- */

static int send_all(int fd, const char *buf, size_t len)
{
    size_t sent = 0;
    while (sent < len) {
        int ret = send(fd, buf + sent, (uint32_t)(len - sent), 0);
        if (ret <= 0)
            return -1;
        sent += (size_t)ret;
    }
    return 0;
}

static void send_response(int fd, int code, const char *reason,
                          const char *ctype, const char *body, size_t blen)
{
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.0 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %u\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n",
                     code, reason, ctype, (unsigned)blen);
    send_all(fd, hdr, (size_t)n);
    send_all(fd, body, blen);
}

static void send_error(int fd, int code, const char *reason, const char *msg)
{
    sb_t b;
    sb_init(&b);
    sb_add(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, msg);
    sb_add(&b, ",\"type\":\"invalid_request_error\",\"code\":");
    {
        char num[16];
        snprintf(num, sizeof(num), "%d", code);
        sb_add(&b, num);
    }
    sb_add(&b, "}}");
    send_response(fd, code, reason, "application/json", b.s, b.len);
    sb_free(&b);
}

/* case-insensitive substring search (libc portability) */
static char *ci_find(const char *hay, const char *needle)
{
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i]) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
            if (a != b)
                break;
            i++;
        }
        if (i == nl)
            return (char *)p;
    }
    return NULL;
}

/* read one HTTP request: headers to \r\n\r\n, then Content-Length body */
static int read_request(int fd, sb_t *hdr, sb_t *body)
{
    char buf[4096];
    size_t hdr_end = 0;
    sb_init(hdr);
    sb_init(body);
    for (;;) {
        int r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0)
            return -1;
        sb_addn(hdr, buf, (size_t)r);
        char *e = strstr(hdr->s, "\r\n\r\n");
        if (e) {
            hdr_end = (size_t)(e - hdr->s) + 4;
            break;
        }
        if (hdr->len > MAX_HDR)
            return -1;
    }
    /* body bytes already received past the header */
    if (hdr->len > hdr_end)
        sb_addn(body, hdr->s + hdr_end, hdr->len - hdr_end);
    long clen = 0;
    {
        char *cl = ci_find(hdr->s, "content-length:");
        if (cl)
            clen = strtol(cl + 15, NULL, 10);
    }
    if (clen < 0 || clen > MAX_BODY)
        return -1;
    while (body->len < (size_t)clen) {
        int r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0)
            return -1;
        sb_addn(body, buf, (size_t)r);
    }
    return 0;
}

/* ---------------- request handling ---------------- */

typedef struct {
    int fd;
    int stream;
    int dead;          /* peer went away; abort generation */
    int is_chat;
    char id[48];
    long created;
    sb_t text;         /* non-stream accumulation */
    int first_chunk;
} req_ctx;

static void sse_headers(int fd)
{
    const char *h = "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
    send_all(fd, h, strlen(h));
}

static void sse_event(req_ctx *c, const char *json)
{
    sb_t b;
    sb_init(&b);
    sb_add(&b, "data: ");
    sb_add(&b, json);
    sb_add(&b, "\n\n");
    if (send_all(c->fd, b.s, b.len))
        c->dead = 1;
    sb_free(&b);
}

static void chunk_json(req_ctx *c, sb_t *b, const char *piece,
                       const char *finish)
{
    sb_add(b, "{\"id\":");
    sb_json_str(b, c->id);
    sb_add(b, ",\"object\":");
    sb_json_str(b, c->is_chat ? "chat.completion.chunk" : "text_completion");
    {
        char num[64];
        snprintf(num, sizeof(num), ",\"created\":%ld,\"model\":", c->created);
        sb_add(b, num);
    }
    sb_json_str(b, model_id);
    sb_add(b, ",\"choices\":[{\"index\":0,");
    if (c->is_chat) {
        sb_add(b, "\"delta\":{");
        if (c->first_chunk) {
            sb_add(b, "\"role\":\"assistant\",\"content\":\"\"");
            c->first_chunk = 0;
        } else if (piece) {
            sb_add(b, "\"content\":");
            sb_json_str(b, piece);
        }
        sb_add(b, "},");
    } else {
        sb_add(b, "\"text\":");
        sb_json_str(b, piece ? piece : "");
        sb_add(b, ",");
    }
    sb_add(b, "\"finish_reason\":");
    if (finish)
        sb_json_str(b, finish);
    else
        sb_add(b, "null");
    sb_add(b, "}]}");
}

static int gen_cb(const char *piece, int32_t id, void *user)
{
    (void)id;
    req_ctx *c = user;
    if (c->dead)
        return 1;
    if (c->stream) {
        sb_t b;
        sb_init(&b);
        chunk_json(c, &b, piece, NULL);
        sse_event(c, b.s);
        sb_free(&b);
        return c->dead ? 1 : 0;
    }
    sb_add(&c->text, piece);
    return 0;
}

static const char *finish_str(int finish)
{
    return finish == LLM_FINISH_LENGTH ? "length" : "stop";
}

static void usage_json(sb_t *b, const llm_stats *st)
{
    char num[192];
    snprintf(num, sizeof(num),
             ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
             "\"total_tokens\":%d,"
             "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
             st->prompt_tokens, st->gen_tokens,
             st->prompt_tokens + st->gen_tokens, st->prompt_cached);
    sb_add(b, num);
}

static void full_response(req_ctx *c, const llm_stats *st)
{
    sb_t b;
    sb_init(&b);
    sb_add(&b, "{\"id\":");
    sb_json_str(&b, c->id);
    sb_add(&b, ",\"object\":");
    sb_json_str(&b, c->is_chat ? "chat.completion" : "text_completion");
    {
        char num[64];
        snprintf(num, sizeof(num), ",\"created\":%ld,\"model\":", c->created);
        sb_add(&b, num);
    }
    sb_json_str(&b, model_id);
    sb_add(&b, ",\"choices\":[{\"index\":0,");
    if (c->is_chat)
        sb_add(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
    else
        sb_add(&b, "\"text\":");
    sb_json_str(&b, c->text.s);
    if (c->is_chat)
        sb_add(&b, "}");
    sb_add(&b, ",\"finish_reason\":");
    sb_json_str(&b, finish_str(st->finish));
    sb_add(&b, "}]");
    usage_json(&b, st);
    sb_add(&b, "}");
    send_response(c->fd, 200, "OK", "application/json", b.s, b.len);
    sb_free(&b);
}

static void stream_finish(req_ctx *c, const llm_stats *st)
{
    sb_t b;
    sb_init(&b);
    chunk_json(c, &b, NULL, finish_str(st->finish));
    sse_event(c, b.s);
    sb_free(&b);
    if (!c->dead)
        sse_event(c, "[DONE]");
}

/* pull sampling/generation params shared by both completion routes */
static void read_params(json_var_t *req, llm_params *p, int *stream,
                        const char **stops, int *n_stop)
{
    memset(p, 0, sizeof(*p));
    *stream = json_get_bool_def(req, "stream", 0);
    p->temperature = json_get_float_def(req, "temperature", 1.0f);
    p->top_p = json_get_float_def(req, "top_p", 1.0f);
    p->top_k = json_get_int_def(req, "top_k", 0);
    p->seed = (uint64_t)json_get_int_def(req, "seed", 0);
    p->max_tokens = json_get_int_def(req, "max_tokens", 0);
    if (p->max_tokens <= 0)
        p->max_tokens = json_get_int_def(req, "max_completion_tokens", 0);
    if (p->max_tokens <= 0)
        p->max_tokens = 512;
    *n_stop = 0;
    json_var_t *sv = json_find_var(req, "stop");
    if (sv) {
        if (sv->type == JSON_V_STRING) {
            stops[(*n_stop)++] = json_var_get_str(sv);
        } else if (sv->json_is_array) {
            uint32_t n = json_var_array_size(sv);
            for (uint32_t i = 0; i < n && *n_stop < 8; i++) {
                json_var_t *e = json_var_array_get_var(sv, (int32_t)i);
                if (e && e->type == JSON_V_STRING)
                    stops[(*n_stop)++] = json_var_get_str(e);
            }
        }
    }
    p->stop = stops;
    p->n_stop = *n_stop;
}

static void handle_chat(int fd, json_var_t *req)
{
    json_var_t *msgs = json_get_obj(req, "messages");
    if (!msgs || !msgs->json_is_array || json_var_array_size(msgs) == 0) {
        send_error(fd, 400, "Bad Request", "messages must be a non-empty array");
        return;
    }
    uint32_t n = json_var_array_size(msgs);
    if (n > 64) {
        send_error(fd, 400, "Bad Request", "too many messages (max 64)");
        return;
    }
    tok_msg m[64];
    sb_t joined[64];
    int n_joined = 0;
    for (uint32_t i = 0; i < n; i++) {
        json_var_t *mi = json_var_array_get_var(msgs, (int32_t)i);
        m[i].role = json_get_str_def(mi, "role", "user");
        json_var_t *cv = json_find_var(mi, "content");
        if (cv && cv->type == JSON_V_STRING) {
            m[i].content = json_var_get_str(cv);
        } else if (cv && cv->json_is_array) {
            /* content-parts form: concatenate the text parts */
            sb_t *jb = &joined[n_joined++];
            sb_init(jb);
            uint32_t np = json_var_array_size(cv);
            for (uint32_t k = 0; k < np; k++) {
                json_var_t *part = json_var_array_get_var(cv, (int32_t)k);
                const char *t = json_get_str_def(part, "text", NULL);
                if (t)
                    sb_add(jb, t);
            }
            m[i].content = jb->s;
        } else {
            m[i].content = "";
        }
    }
    llm_params p;
    int stream, n_stop;
    const char *stops[8];
    read_params(req, &p, &stream, stops, &n_stop);
    req_ctx c;
    memset(&c, 0, sizeof(c));
    c.fd = fd;
    c.stream = stream;
    c.is_chat = 1;
    c.first_chunk = 1;
    snprintf(c.id, sizeof(c.id), "chatcmpl-%u", ++req_counter);
    c.created = (long)time(NULL);
    sb_init(&c.text);
    llm_stats st;
    pthread_mutex_lock(&infer_mu);
    if (stream) {
        sse_headers(fd);
        /* OpenAI sends a role-only delta before the first content chunk */
        sb_t b;
        sb_init(&b);
        chunk_json(&c, &b, NULL, NULL);
        sse_event(&c, b.s);
        sb_free(&b);
    }
    int rc = llm_chat(engine, m, (int)n, &p, gen_cb, &c, &st);
    pthread_mutex_unlock(&infer_mu);
    if (rc == 0 && !c.dead) {
        if (stream)
            stream_finish(&c, &st);
        else
            full_response(&c, &st);
    } else if (rc != 0 && !stream) {
        send_error(fd, 400, "Bad Request",
                   "generation failed (prompt too long for context?)");
    }
    sb_free(&c.text);
    for (int i = 0; i < n_joined; i++)
        sb_free(&joined[i]);
}

static void handle_completions(int fd, json_var_t *req)
{
    const char *prompt = json_get_str_def(req, "prompt", NULL);
    if (!prompt) {
        send_error(fd, 400, "Bad Request", "prompt must be a string");
        return;
    }
    llm_params p;
    int stream, n_stop;
    const char *stops[8];
    read_params(req, &p, &stream, stops, &n_stop);
    req_ctx c;
    memset(&c, 0, sizeof(c));
    c.fd = fd;
    c.stream = stream;
    c.is_chat = 0;
    c.first_chunk = 1;
    snprintf(c.id, sizeof(c.id), "cmpl-%u", ++req_counter);
    c.created = (long)time(NULL);
    sb_init(&c.text);
    llm_stats st;
    pthread_mutex_lock(&infer_mu);
    if (stream)
        sse_headers(fd);
    int rc = llm_complete(engine, prompt, 1, &p, gen_cb, &c, &st);
    pthread_mutex_unlock(&infer_mu);
    if (rc == 0 && !c.dead) {
        if (stream)
            stream_finish(&c, &st);
        else
            full_response(&c, &st);
    } else if (rc != 0 && !stream) {
        send_error(fd, 400, "Bad Request",
                   "generation failed (prompt too long for context?)");
    }
    sb_free(&c.text);
}

static void handle_models(int fd)
{
    sb_t b;
    sb_init(&b);
    sb_add(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sb_json_str(&b, model_id);
    {
        char num[64];
        snprintf(num, sizeof(num), ",\"object\":\"model\",\"created\":%ld,",
                 (long)time(NULL));
        sb_add(&b, num);
    }
    sb_add(&b, "\"owned_by\":\"ewokos\"}]}");
    send_response(fd, 200, "OK", "application/json", b.s, b.len);
    sb_free(&b);
}

static void *conn_thread(void *arg)
{
    int fd = (int)(intptr_t)arg;
    sb_t hdr, body;
    if (read_request(fd, &hdr, &body)) {
        sb_free(&hdr);
        sb_free(&body);
        close(fd);
        return NULL;
    }
    char method[8] = {0}, path[256] = {0};
    sscanf(hdr.s, "%7s %255s", method, path);
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
        handle_models(fd);
    } else if (!strcmp(method, "POST") &&
               (!strcmp(path, "/v1/chat/completions") ||
                !strcmp(path, "/v1/completions"))) {
        sb_t pre;
        sb_init(&pre);
        json_unescape_u(body.s, &pre);
        json_var_t *req = jp_parse(pre.s);
        sb_free(&pre);
        if (!req) {
            send_error(fd, 400, "Bad Request", "invalid JSON body");
        } else {
            if (!strcmp(path, "/v1/chat/completions"))
                handle_chat(fd, req);
            else
                handle_completions(fd, req);
            json_var_unref(req);
        }
    } else if (!strcmp(method, "OPTIONS")) {
        const char *h = "HTTP/1.0 204 No Content\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Connection: close\r\n\r\n";
        send_all(fd, h, strlen(h));
    } else {
        send_error(fd, 404, "Not Found", "unknown route");
    }
    sb_free(&hdr);
    sb_free(&body);
    close(fd);
    return NULL;
}

int llm_server_main(int argc, char **argv)
{
#ifdef LLM_HOST
    signal(SIGPIPE, SIG_IGN);   /* peer disconnect must not kill the daemon */
#endif
    const char *model = NULL, *cubin = "ops.cubin";
    int port = 8080, ctx = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
            ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc)
            cubin = argv[++i];
        else if (!model)
            model = argv[i];
        else
            cubin = argv[i];
    }
    if (!model) {
        printf("usage: llm_server <model.gguf> [cubin-dir|image] "
               "[--port N] [--ctx N] [--cubin path]\n");
        return 1;
    }
    char cubin_path[512];
    size_t alen = strlen(cubin);
    if ((alen > 6 && !strcmp(cubin + alen - 6, ".cubin")) ||
        (alen > 7 && !strcmp(cubin + alen - 7, ".fatbin")) ||
        (alen > 4 && !strcmp(cubin + alen - 4, ".q8b")))
        snprintf(cubin_path, sizeof(cubin_path), "%s", cubin);
    else
        snprintf(cubin_path, sizeof(cubin_path), "%s/ops.cubin", cubin);
    engine = llm_load(model, cubin_path, ctx);
    if (!engine)
        return 1;
    model_id = llm_name(engine);
    int serv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (serv < 0) {
        printf("llm_server: socket failed\n");
        return 1;
    }
#ifdef LLM_HOST
    int one = 1;
    setsockopt(serv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
#ifdef LLM_HOST
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
#else
    addr.sin_addr.s_un.s_addr = htonl(INADDR_ANY);
#endif
    addr.sin_port = htons(port);
    if (bind(serv, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
        printf("llm_server: bind port %d failed\n", port);
        return 1;
    }
    if (listen(serv, 5) == -1) {
        printf("llm_server: listen failed\n");
        return 1;
    }
    printf("llm_server: %s on port %d (ctx %d)\n",
           model_id, port, llm_ctx(engine));
    fflush(stdout);
    for (;;) {
        struct sockaddr_in ca;
        socklen_t cl = sizeof(ca);
        int fd = accept(serv, (struct sockaddr *)&ca, &cl);
        if (fd <= 0)
            continue;
        pthread_t t;
        if (pthread_create(&t, NULL, conn_thread, (void *)(intptr_t)fd))
            close(fd);
    }
    return 0;
}

#ifdef LLM_SERVER_STANDALONE
int main(int argc, char **argv)
{
    return llm_server_main(argc, argv);
}
#endif