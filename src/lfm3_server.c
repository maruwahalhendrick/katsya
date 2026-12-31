#include "lfm3_server.h"
#include "lfm3_json.h"
#include "lfm3_lora.h"
#include "lfm3_sampler.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_srv_stop = 0;

static void srv_sig_handler(int sig) {
    (void)sig;
    g_srv_stop = 1;
}

#define SRV_REPLAY_SLOTS 8

typedef struct {
    char  call_id[64];
    char *raw_assistant; /* Exact think_prefix + generated raw text for 100% Turn-2 token match */
} srv_replay_t;

typedef struct {
    lfm3_ctx_t              *ctx;
    const lfm3_model_t      *m;
    const lfm3_tokenizer_t  *tok;
    const lfm3_server_cfg_t *cfg;
    lfm3_lora_t             *owned_lora; /* Dynamically swapped adapter owned by server */
    srv_replay_t             replay[SRV_REPLAY_SLOTS];
    int                      replay_next;
    pthread_mutex_t          infer_mu;
    _Atomic int              infer_busy;
    _Atomic int              active_conns;
    _Atomic uint64_t         req_seq;
} srv_state_t;

static void srv_replay_store(srv_state_t *st, const char *call_id, const char *think_pfx, const char *raw_text) {
    if (!st || !call_id || !call_id[0] || !raw_text) return;
    int idx = st->replay_next % SRV_REPLAY_SLOTS;
    st->replay_next = (idx + 1) % SRV_REPLAY_SLOTS;
    free(st->replay[idx].raw_assistant);
    snprintf(st->replay[idx].call_id, sizeof(st->replay[idx].call_id), "%s", call_id);
    size_t lp = think_pfx ? strlen(think_pfx) : 0;
    size_t lr = strlen(raw_text);
    char *buf = (char *)malloc(lp + lr + 1);
    if (buf) {
        if (lp) memcpy(buf, think_pfx, lp);
        memcpy(buf + lp, raw_text, lr + 1);
    }
    st->replay[idx].raw_assistant = buf;
}

static const char *srv_replay_lookup(const srv_state_t *st, const char *call_id) {
    if (!st || !call_id || !call_id[0]) return NULL;
    for (int i = 0; i < SRV_REPLAY_SLOTS; i++) {
        if (st->replay[i].raw_assistant && strcmp(st->replay[i].call_id, call_id) == 0) {
            return st->replay[i].raw_assistant;
        }
    }
    return NULL;
}

/* Serialize a tool call in LFM3 native XML format:
 * <tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call> */
static void append_lfm3_xml_tool_call(katsya_sb_t *out, const char *fname, const char *args_json) {
    katsya_sb_append(out, "<tool_call>\n<function=");
    katsya_sb_append(out, fname);
    katsya_sb_append(out, ">\n");
    const char *p = args_json;
    if (p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '{') {
            p++;
            while (*p) {
                while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
                if (*p == '}' || *p == '\0' || *p != '"') break;
                const char *ks = p + 1;
                const char *ae = lfm3_json_skip_str(p);
                if (ae <= ks || *(ae - 1) != '"') break;
                size_t klen = (size_t)((ae - 1) - ks);
                p = ae;
                while (*p && isspace((unsigned char)*p)) p++;
                if (*p != ':') break;
                p++;
                while (*p && isspace((unsigned char)*p)) p++;
                const char *vend = lfm3_json_skip_val(p);
                if (vend <= p) break;

                katsya_sb_append(out, "<parameter=");
                katsya_sb_append_n(out, ks, klen);
                katsya_sb_append(out, ">\n");
                if (*p == '"') {
                    char *dec = lfm3_json_decode_str(p);
                    if (dec) { katsya_sb_append(out, dec); free(dec); }
                } else {
                    katsya_sb_append_n(out, p, (size_t)(vend - p));
                }
                katsya_sb_append(out, "\n</parameter>\n");
                p = vend;
            }
        }
    }
    katsya_sb_append(out, "</function>\n</tool_call>");
}

typedef struct {
    srv_state_t *st;
    int          cfd;
} srv_conn_t;

/* Reuse the single shared string builder & JSON walkers from lfm3_json.c */
typedef katsya_sb_t ssb_t;
#define ssb_init          katsya_sb_init
#define ssb_addn          katsya_sb_append_n
#define ssb_add           katsya_sb_append
#define ssb_free          katsya_sb_free
#define srv_skip_str      lfm3_json_skip_str
#define srv_skip_val      lfm3_json_skip_val
#define srv_find_top_key  lfm3_json_find_key

/* ==================== Safe Socket I/O ==================== */

static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

static void send_http_json_cors(int fd, int status, const char *status_text,
                                const char *json_body, const char *cors_origin) {
    size_t blen = strlen(json_body);
    char hdr[768];
    int hlen;
    if (cors_origin && cors_origin[0]) {
        hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Access-Control-Allow-Origin: %s\r\n"
            "Connection: close\r\n\r\n",
            status, status_text, blen, cors_origin);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            status, status_text, blen);
    }
    if (hlen > 0 && (size_t)hlen < sizeof(hdr)) {
        if (send_all(fd, hdr, (size_t)hlen)) {
            send_all(fd, json_body, blen);
        }
    }
}

#define send_http_json(fd, st, txt, body) send_http_json_cors((fd), (st), (txt), (body), cfg ? cfg->cors_origin : NULL)

/* Extract message content supporting BOTH string and OpenAI content-parts array [{"type":"text","text":"..."}] */
static void append_message_content(ssb_t *dst, const char *msg_obj) {
    const char *cv = srv_find_top_key(msg_obj, "content");
    if (!cv || strncmp(cv, "null", 4) == 0) return;

    if (*cv == '"') {
        size_t cap = strlen(msg_obj) + 16;
        char *tmp = (char *)malloc(cap);
        if (tmp && lfm3_json_get_string(msg_obj, "content", tmp, cap)) {
            ssb_add(dst, tmp);
        }
        free(tmp);
    } else if (*cv == '[') {
        const char *p = cv + 1;
        while (*p) {
            while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
            if (*p == ']' || *p == '\0') break;
            if (*p == '{') {
                const char *end = srv_skip_val(p);
                size_t olen = (size_t)(end - p);
                char *part = (char *)malloc(olen + 1);
                if (part) {
                    memcpy(part, p, olen);
                    part[olen] = '\0';
                    char *txt = (char *)malloc(olen + 16);
                    if (txt && lfm3_json_get_string(part, "text", txt, olen + 16)) {
                        ssb_add(dst, txt);
                    }
                    free(txt);
                    free(part);
                }
                p = end;
            } else {
                p = srv_skip_val(p);
            }
        }
    }
}

/* Extract top-level "tools" array into <tools>\n{...}\n</tools> block */
static void build_tools_block(ssb_t *tools_sb, const char *body) {
    const char *tv = srv_find_top_key(body, "tools");
    if (!tv || *tv != '[') return;

    const char *p = tv + 1;
    bool any = false;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (*p == ']' || *p == '\0') break;
        const char *end = srv_skip_val(p);
        if (*p == '{' && end > p) {
            size_t olen = (size_t)(end - p);
            char *tobj = (char *)malloc(olen + 1);
            if (tobj) {
                memcpy(tobj, p, olen);
                tobj[olen] = '\0';
                const char *fn = srv_find_top_key(tobj, "function");
                const char *src = fn ? fn : tobj;
                const char *src_end = fn ? srv_skip_val(fn) : (tobj + olen);
                if (!any) {
                    ssb_add(tools_sb, "\n<tools>\n");
                    any = true;
                } else {
                    ssb_add(tools_sb, "\n");
                }
                ssb_addn(tools_sb, src, (size_t)(src_end - src));
                free(tobj);
            }
        }
        p = end;
    }
    if (any) {
        ssb_add(tools_sb, "\n</tools>\nCall tools using <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.");
    }
}

static bool srv_is_llama3(const lfm3_tokenizer_t *tok) {
    return tok && tok->im_start_id < 0 && tok->eot_id >= 0;
}

static void srv_append_role(ssb_t *out, const lfm3_tokenizer_t *tok, const char *role) {
    if (srv_is_llama3(tok)) {
        ssb_add(out, "<|start_header_id|>");
        ssb_add(out, role);
        ssb_add(out, "<|end_header_id|>\n\n");
    } else {
        ssb_add(out, "<|im_start|>");
        ssb_add(out, role);
        ssb_add(out, "\n");
    }
}

/* Serialize OpenAI messages[] + tools[] into model-native ChatML or Llama-3 format (preserving prefix KV reuse!) */
static char *build_prompt_from_request(const srv_state_t *st, const lfm3_model_t *m,
                                       const lfm3_tokenizer_t *tok, const char *body,
                                       bool enable_thinking, size_t *out_sys_prefix_bytes) {
    if (out_sys_prefix_bytes) *out_sys_prefix_bytes = 0;
    bool l3 = srv_is_llama3(tok);
    const char *tend = l3 ? "<|eot_id|>" : "<|im_end|>\n";
    ssb_t out;
    ssb_init(&out, strlen(body) + 1024);
    ssb_add(&out, lfm3_chat_bos(m, l3));

    ssb_t tools_block;
    ssb_init(&tools_block, 256);
    build_tools_block(&tools_block, body);

    const char *mv = srv_find_top_key(body, "messages");
    bool injected_tools = false;
    bool has_system = false;

    /* Peek if first message is system/developer */
    if (mv && *mv == '[') {
        const char *p = mv + 1;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '{') {
            const char *end = srv_skip_val(p);
            size_t olen = (size_t)(end - p);
            char *obj = (char *)malloc(olen + 1);
            if (obj) {
                memcpy(obj, p, olen);
                obj[olen] = '\0';
                char role[32] = {0};
                if (lfm3_json_get_string(obj, "role", role, sizeof(role)) &&
                    (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0)) {
                    has_system = true;
                }
                free(obj);
            }
        }
    }

    if (!has_system && tools_block.len > 0) {
        srv_append_role(&out, tok, "system");
        ssb_add(&out, "You are a helpful AI assistant.");
        ssb_addn(&out, tools_block.data, tools_block.len);
        ssb_add(&out, tend);
        injected_tools = true;
        if (out_sys_prefix_bytes && *out_sys_prefix_bytes == 0) *out_sys_prefix_bytes = out.len;
    }

    if (mv && *mv == '[') {
        const char *p = mv + 1;
        while (*p) {
            while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
            if (*p == ']' || *p == '\0') break;
            const char *end = srv_skip_val(p);
            if (*p == '{' && end > p) {
                size_t olen = (size_t)(end - p);
                char *obj = (char *)malloc(olen + 1);
                if (obj) {
                    memcpy(obj, p, olen);
                    obj[olen] = '\0';
                    char role[32] = "user";
                    lfm3_json_get_string(obj, "role", role, sizeof(role));
                    if (strcmp(role, "developer") == 0) strcpy(role, "system");
                    const char *emit_role = (strcmp(role, "tool") == 0 && m->h.arch != LFM3_ARCH_LFM3) ? "user" : role;

                    srv_append_role(&out, tok, emit_role);

                    if (strcmp(role, "assistant") == 0) {
                        const char *tcv = srv_find_top_key(obj, "tool_calls");
                        const char *replayed = NULL;
                        /* Fast exact-token replay if this assistant turn's tool_call id was generated by us */
                        if (tcv && *tcv == '[') {
                            const char *tp0 = tcv + 1;
                            while (*tp0 && isspace((unsigned char)*tp0)) tp0++;
                            if (*tp0 == '{') {
                                const char *te0 = srv_skip_val(tp0);
                                size_t tl0 = (size_t)(te0 - tp0);
                                char *first_tc = (char *)malloc(tl0 + 1);
                                if (first_tc) {
                                    memcpy(first_tc, tp0, tl0);
                                    first_tc[tl0] = '\0';
                                    char cid[64] = {0};
                                    if (lfm3_json_get_string(first_tc, "id", cid, sizeof(cid))) {
                                        replayed = srv_replay_lookup(st, cid);
                                    }
                                    free(first_tc);
                                }
                            }
                        }

                        if (replayed) {
                            ssb_add(&out, replayed);
                        } else {
                            /* Prefix parity with generation prompt */
                            ssb_add(&out, lfm3_chat_think_prefix(m, false));
                            append_message_content(&out, obj);
                            /* Re-emit assistant tool_calls history in model-native format (LFM3 XML vs JSON) */
                            if (tcv && *tcv == '[') {
                                const char *tp = tcv + 1;
                                while (*tp) {
                                    while (*tp && (isspace((unsigned char)*tp) || *tp == ',')) tp++;
                                    if (*tp == ']' || *tp == '\0') break;
                                    const char *tend_tc = srv_skip_val(tp);
                                    if (*tp == '{' && tend_tc > tp) {
                                        size_t tlen = (size_t)(tend_tc - tp);
                                        char *tcobj = (char *)malloc(tlen + 1);
                                        if (tcobj) {
                                            memcpy(tcobj, tp, tlen);
                                            tcobj[tlen] = '\0';
                                            const char *fn = srv_find_top_key(tcobj, "function");
                                            if (fn && *fn == '{') {
                                                const char *fend = srv_skip_val(fn);
                                                size_t flen = (size_t)(fend - fn);
                                                char *fobj = (char *)malloc(flen + 1);
                                                if (fobj) {
                                                    memcpy(fobj, fn, flen);
                                                    fobj[flen] = '\0';
                                                    char fname[128] = {0};
                                                    char *fargs = (char *)malloc(flen + 16);
                                                    if (lfm3_json_get_string(fobj, "name", fname, sizeof(fname)) && fargs) {
                                                        if (!lfm3_json_get_string(fobj, "arguments", fargs, flen + 16)) {
                                                            strcpy(fargs, "{}");
                                                        }
                                                        if (m->h.arch == LFM3_ARCH_LFM3) {
                                                            append_lfm3_xml_tool_call(&out, fname, fargs);
                                                        } else {
                                                            ssb_add(&out, "\n<tool_call>{\"name\":\"");
                                                            ssb_add(&out, fname);
                                                            ssb_add(&out, "\",\"arguments\":");
                                                            ssb_add(&out, fargs);
                                                            ssb_add(&out, "}</tool_call>");
                                                        }
                                                    }
                                                    free(fargs);
                                                    free(fobj);
                                                }
                                            }
                                            free(tcobj);
                                        }
                                    }
                                    tp = tend_tc;
                                }
                            }
                        }
                    } else if (strcmp(role, "tool") == 0) {
                        ssb_t tcontent;
                        ssb_init(&tcontent, 256);
                        append_message_content(&tcontent, obj);
                        if (tcontent.data && strstr(tcontent.data, "<tool_response>")) {
                            ssb_addn(&out, tcontent.data, tcontent.len);
                        } else {
                            ssb_add(&out, "<tool_response>\n");
                            if (tcontent.data) ssb_addn(&out, tcontent.data, tcontent.len);
                            ssb_add(&out, "\n</tool_response>");
                        }
                        ssb_free(&tcontent);
                    } else {
                        append_message_content(&out, obj);
                        if (strcmp(role, "system") == 0 && !injected_tools && tools_block.len > 0) {
                            ssb_addn(&out, tools_block.data, tools_block.len);
                            injected_tools = true;
                        }
                    }

                    ssb_add(&out, tend);
                    if (strcmp(role, "system") == 0 && out_sys_prefix_bytes && *out_sys_prefix_bytes == 0) {
                        *out_sys_prefix_bytes = out.len;
                    }
                    free(obj);
                }
            }
            p = end;
        }
    }

    ssb_free(&tools_block);
    srv_append_role(&out, tok, "assistant");
    ssb_add(&out, lfm3_chat_think_prefix(m, enable_thinking));
    return out.data;
}

static bool check_bearer_auth(const char *req, const char *api_key) {
    if (!api_key || !api_key[0]) return true;
    const char *hdr_end = strstr(req, "\r\n\r\n");
    size_t hlen = hdr_end ? (size_t)(hdr_end - req) : strlen(req);
    const char *p = req;
    const char *end = req + hlen;
    while (p < end) {
        if (strncasecmp(p, "Authorization:", 14) == 0) {
            p += 14;
            while (p < end && (*p == ' ' || *p == '\t')) p++;
            if (strncasecmp(p, "Bearer ", 7) == 0) {
                p += 7;
                size_t klen = strlen(api_key);
                if (p + klen <= end && memcmp(p, api_key, klen) == 0 &&
                    (p + klen == end || p[klen] == '\r' || p[klen] == '\n' || p[klen] == ' ')) {
                    return true;
                }
            }
            return false;
        }
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!nl) break;
        p = nl + 1;
    }
    return false;
}

/* Decode HTTP Transfer-Encoding: chunked body in place */
static char *decode_chunked_body(const char *src, size_t src_len) {
    ssb_t out;
    ssb_init(&out, src_len + 16);
    const char *p = src;
    const char *end = src + src_len;
    while (p < end) {
        char *ep = NULL;
        unsigned long chunk_sz = strtoul(p, &ep, 16);
        if (ep == p) break;
        const char *crlf = strstr(ep, "\r\n");
        if (!crlf || crlf >= end) break;
        p = crlf + 2;
        if (chunk_sz == 0) break;
        if (p + chunk_sz > end) chunk_sz = (unsigned long)(end - p);
        ssb_addn(&out, p, (size_t)chunk_sz);
        p += chunk_sz;
        if (p + 2 <= end && p[0] == '\r' && p[1] == '\n') p += 2;
    }
    return out.data;
}

/* Check how many trailing bytes form an incomplete UTF-8 sequence */
static size_t incomplete_utf8_tail(const uint8_t *buf, size_t len) {
    if (len == 0) return 0;
    size_t check = len < 4 ? len : 4;
    for (size_t i = 1; i <= check; i++) {
        uint8_t b = buf[len - i];
        if ((b & 0xC0) != 0x80) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            return (i < need) ? i : 0;
        }
    }
    return 0;
}

static bool send_sse_delta(int cfd, const char *req_id, long ts, const char *mname_esc,
                           const char *field, const char *raw_text) {
    char *esc = lfm3_json_escape(raw_text);
    ssb_t chunk;
    ssb_init(&chunk, strlen(esc) + 256);
    char hdr[256];
    snprintf(hdr, sizeof(hdr),
             "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
             "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
             req_id, ts, mname_esc, field);
    ssb_add(&chunk, hdr);
    ssb_add(&chunk, esc);
    ssb_add(&chunk, "\"},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(cfd, chunk.data, chunk.len);
    ssb_free(&chunk);
    free(esc);
    return ok;
}

static void handle_chat_completions(int cfd, srv_state_t *st, const char *body) {
    lfm3_ctx_t *ctx = st->ctx;
    const lfm3_model_t *m = st->m;
    const lfm3_tokenizer_t *tok = st->tok;
    const lfm3_server_cfg_t *cfg = st->cfg;
    float temp = 0.1f, top_p = 0.95f;
    int top_k = 40, max_tokens = 512;
    bool stream = false;
    bool enable_thinking = cfg->default_thinking;

    lfm3_json_get_float(body, "temperature", &temp);
    lfm3_json_get_float(body, "top_p", &top_p);
    lfm3_json_get_int(body, "top_k", &top_k);
    if (!lfm3_json_get_int(body, "max_tokens", &max_tokens)) {
        lfm3_json_get_int(body, "max_completion_tokens", &max_tokens);
    }
    lfm3_json_get_bool(body, "stream", &stream);
    lfm3_json_get_bool(body, "enable_thinking", &enable_thinking);
    if (max_tokens <= 0) max_tokens = 512;
    if (max_tokens > ctx->max_ctx) max_tokens = ctx->max_ctx;

    size_t sys_prefix_bytes = 0;
    char *prompt = build_prompt_from_request(st, m, tok, body, enable_thinking, &sys_prefix_bytes);
    if (!prompt) {
        send_http_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"oom\"}}");
        return;
    }

    int32_t *ids = (int32_t *)malloc((size_t)ctx->max_ctx * sizeof(int32_t));
    if (!ids) { free(prompt); send_http_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"oom\"}}"); return; }
    int n_prompt = lfm3_tokenize(tok, prompt, strlen(prompt), ids, ctx->max_ctx - 8, true);

    /* Identify exact system+tools prefix token count for reusable Slot-0 checkpoint */
    int sys_tok_len = 0;
    if (sys_prefix_bytes > 0 && sys_prefix_bytes < strlen(prompt) && n_prompt > 0) {
        int32_t *sys_ids = (int32_t *)malloc((size_t)ctx->max_ctx * sizeof(int32_t));
        if (sys_ids) {
            int n_sys = lfm3_tokenize(tok, prompt, sys_prefix_bytes, sys_ids, ctx->max_ctx - 8, true);
            if (n_sys > 0 && n_sys < n_prompt &&
                memcmp(sys_ids, ids, (size_t)n_sys * sizeof(int32_t)) == 0) {
                sys_tok_len = n_sys;
            }
            free(sys_ids);
        }
    }
    free(prompt);

    if (n_prompt <= 0) {
        free(ids);
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"empty prompt\"}}");
        return;
    }

    struct timespec ts_pp0, ts_pp1;
    clock_gettime(CLOCK_MONOTONIC, &ts_pp0);

    int cached = lfm3_ctx_prepare_prefix(ctx, m, ids, n_prompt);
    float *logits = NULL;
    if (sys_tok_len > 0 && cached < sys_tok_len && sys_tok_len < n_prompt) {
        /* Two-phase prefill: compute & snapshot system+tools into Slot 0 so new questions skip it! */
        lfm3_forward_batch(ctx, m, ids + cached, sys_tok_len - cached, false);
        lfm3_ctx_save_checkpoint(ctx, m, 0);
        logits = lfm3_forward_batch(ctx, m, ids + sys_tok_len, n_prompt - sys_tok_len, true);
    } else if (n_prompt > cached) {
        logits = lfm3_forward_batch(ctx, m, ids + cached, n_prompt - cached, true);
    } else {
        lfm3_ctx_reset(ctx, m);
        cached = 0;
        logits = lfm3_forward_batch(ctx, m, ids, n_prompt, true);
    }
    free(ids);

    if (!logits) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"context window exceeded\"}}");
        return;
    }

    /* Save pre-generation turn boundary in Slot 1 so even modified Turn-2 replays skip user1 */
    if (n_prompt > sys_tok_len + 4) {
        lfm3_ctx_save_checkpoint(ctx, m, 1);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_pp1);
    double pp_ms = ((double)(ts_pp1.tv_sec - ts_pp0.tv_sec) * 1000.0) +
                   ((double)(ts_pp1.tv_nsec - ts_pp0.tv_nsec) * 1e-6);
    fprintf(stderr, "[katsya-server] prompt=%d cached=%d prefill=%d (%.1fms, sys_ckpt=%d)\n",
            n_prompt, cached, n_prompt - cached, pp_ms, sys_tok_len);

    int avail_gen = ctx->max_ctx - ctx->pos - 1;
    if (avail_gen < 1) avail_gen = 1;
    if (max_tokens > avail_gen) max_tokens = avail_gen;

    uint64_t seq = atomic_fetch_add_explicit(&st->req_seq, 1, memory_order_relaxed) + 1;
    lfm3_sampler_t sampler;
    lfm3_sampler_init(&sampler, temp, top_k, top_p, 0.0f, 1.1f, (uint64_t)time(NULL) ^ seq);

    char req_id[64];
    long ts = (long)time(NULL);
    snprintf(req_id, sizeof(req_id), "chatcmpl-katsya-%ld-%llu", ts, (unsigned long long)seq);
    char *mname_esc = lfm3_json_escape(cfg->model_name ? cfg->model_name : "katsya");

    int32_t *gen = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    if (!gen) { free(mname_esc); send_http_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"oom\"}}"); return; }
    int n_gen = 0;
    bool hit_eos = false;

    if (stream) {
        char sse_hdr[512];
        if (cfg->cors_origin && cfg->cors_origin[0]) {
            snprintf(sse_hdr, sizeof(sse_hdr),
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: %s\r\n"
                "Connection: close\r\n\r\n",
                cfg->cors_origin);
        } else {
            snprintf(sse_hdr, sizeof(sse_hdr),
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n");
        }
        bool alive = send_all(cfd, sse_hdr, strlen(sse_hdr));

        /* Initial role chunk */
        if (alive) {
            ssb_t init_c;
            ssb_init(&init_c, 256);
            char hbuf[256];
            snprintf(hbuf, sizeof(hbuf),
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
                     req_id, ts, mname_esc);
            ssb_add(&init_c, hbuf);
            alive = send_all(cfd, init_c.data, init_c.len);
            ssb_free(&init_c);
        }

        ssb_t full_out, pending, tc_buf;
        ssb_init(&full_out, 512);
        ssb_init(&pending, 128);
        ssb_init(&tc_buf, 256);
        bool in_think = enable_thinking;
        bool in_tool  = false;

        for (int step = 0; alive && step < max_tokens && ctx->pos < ctx->max_ctx - 1; step++) {
            int32_t next = lfm3_sample(&sampler, logits, m->h.n_vocab, gen, n_gen);
            if (next == tok->eos_id || next == tok->im_end_id || next == tok->eot_id) { hit_eos = true; break; }
            gen[n_gen++] = next;

            size_t plen = 0;
            const char *piece = lfm3_token_to_bytes(tok, next, &plen);
            ssb_addn(&full_out, piece, plen);

            if (next == tok->think_end_id) {
                /* Flush remaining pending reasoning */
                if (pending.len > 0) {
                    alive = send_sse_delta(cfd, req_id, ts, mname_esc, "reasoning_content", pending.data);
                    pending.len = 0; pending.data[0] = '\0';
                }
                in_think = false;
            } else if (in_tool) {
                ssb_addn(&tc_buf, piece, plen);
                if (strstr(tc_buf.data, "</tool_call>")) { hit_eos = true; break; }
            } else {
                ssb_addn(&pending, piece, plen);
                if (!in_think) {
                    char *tc_pos = strstr(pending.data, "<tool_call>");
                    if (tc_pos) {
                        /* Flush text before <tool_call> */
                        size_t pre = (size_t)(tc_pos - pending.data);
                        if (pre > 0) {
                            char *pre_s = (char *)malloc(pre + 1);
                            if (pre_s) {
                                memcpy(pre_s, pending.data, pre);
                                pre_s[pre] = '\0';
                                alive = send_sse_delta(cfd, req_id, ts, mname_esc, "content", pre_s);
                                free(pre_s);
                            }
                        }
                        ssb_add(&tc_buf, tc_pos);
                        pending.len = 0; pending.data[0] = '\0';
                        in_tool = true;
                        if (strstr(tc_buf.data, "</tool_call>")) { hit_eos = true; break; }
                    } else {
                        /* Hold back if trailing bytes could be start of "<tool_call>" or incomplete UTF-8 */
                        size_t hold = incomplete_utf8_tail((const uint8_t *)pending.data, pending.len);
                        const char *lt = strrchr(pending.data, '<');
                        if (lt && (size_t)(pending.data + pending.len - lt) < 11) {
                            size_t tag_tail = (size_t)(pending.data + pending.len - lt);
                            if (strncmp("<tool_call>", lt, tag_tail) == 0 && tag_tail > hold) {
                                hold = tag_tail;
                            }
                        }
                        if (pending.len > hold) {
                            size_t emit = pending.len - hold;
                            char *em = (char *)malloc(emit + 1);
                            if (em) {
                                memcpy(em, pending.data, emit);
                                em[emit] = '\0';
                                alive = send_sse_delta(cfd, req_id, ts, mname_esc, "content", em);
                                free(em);
                            }
                            memmove(pending.data, pending.data + emit, hold);
                            pending.len = hold;
                            pending.data[hold] = '\0';
                        }
                    }
                } else {
                    size_t hold = incomplete_utf8_tail((const uint8_t *)pending.data, pending.len);
                    if (pending.len > hold) {
                        size_t emit = pending.len - hold;
                        char *em = (char *)malloc(emit + 1);
                        if (em) {
                            memcpy(em, pending.data, emit);
                            em[emit] = '\0';
                            alive = send_sse_delta(cfd, req_id, ts, mname_esc, "reasoning_content", em);
                            free(em);
                        }
                        memmove(pending.data, pending.data + emit, hold);
                        pending.len = hold;
                        pending.data[hold] = '\0';
                    }
                }
            }

            if (alive) {
                logits = lfm3_forward_token(ctx, m, next, true);
                if (!logits) break;
            }
        }

        /* Flush any remaining buffered text */
        if (alive && pending.len > 0) {
            alive = send_sse_delta(cfd, req_id, ts, mname_esc, in_think ? "reasoning_content" : "content", pending.data);
        }

        /* Parse and emit OpenAI delta.tool_calls if any were captured */
        lfm3_tool_call_t calls[4];
        int n_calls = in_tool ? lfm3_parse_tool_calls(tc_buf.data, calls, 4) : 0;
        if (n_calls > 0 && full_out.data) {
            char first_cid[64];
            snprintf(first_cid, sizeof(first_cid), "call_%llu_0", (unsigned long long)seq);
            srv_replay_store(st, first_cid, lfm3_chat_think_prefix(m, enable_thinking), full_out.data);
        }
        if (alive && n_calls > 0) {
            for (int c = 0; c < n_calls && alive; c++) {
                char *ne = lfm3_json_escape(calls[c].name);
                char *ae = lfm3_json_escape(calls[c].arguments_json);
                ssb_t tc_ev;
                ssb_init(&tc_ev, strlen(ne) + strlen(ae) + 256);
                char hdr[512];
                snprintf(hdr, sizeof(hdr),
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                         "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"call_%llu_%d\","
                         "\"type\":\"function\",\"function\":{\"name\":\"",
                         req_id, ts, mname_esc, c, (unsigned long long)seq, c);
                ssb_add(&tc_ev, hdr);
                ssb_add(&tc_ev, ne);
                ssb_add(&tc_ev, "\",\"arguments\":\"");
                ssb_add(&tc_ev, ae);
                ssb_add(&tc_ev, "\"}}]},\"finish_reason\":null}]}\n\n");
                alive = send_all(cfd, tc_ev.data, tc_ev.len);
                ssb_free(&tc_ev);
                free(ne); free(ae);
            }
            lfm3_tool_calls_free(calls, n_calls);
        }

        if (alive) {
            const char *fr = (n_calls > 0) ? "tool_calls" : (hit_eos ? "stop" : "length");
            ssb_t done_c;
            ssb_init(&done_c, 512);
            char dbuf[512];
            snprintf(dbuf, sizeof(dbuf),
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n"
                     "data: [DONE]\n\n",
                     req_id, ts, mname_esc, fr,
                     req_id, ts, mname_esc, n_prompt, n_gen, n_prompt + n_gen);
            ssb_add(&done_c, dbuf);
            send_all(cfd, done_c.data, done_c.len);
            ssb_free(&done_c);
        }

        ssb_free(&full_out);
        ssb_free(&pending);
        ssb_free(&tc_buf);
    } else {
        for (int step = 0; step < max_tokens && ctx->pos < ctx->max_ctx - 1; step++) {
            int32_t next = lfm3_sample(&sampler, logits, m->h.n_vocab, gen, n_gen);
            if (next == tok->eos_id || next == tok->im_end_id || next == tok->eot_id) { hit_eos = true; break; }
            gen[n_gen++] = next;
            logits = lfm3_forward_token(ctx, m, next, true);
            if (!logits) break;
        }

        char *text = lfm3_detokenize(tok, gen, n_gen, false);
        lfm3_tool_call_t calls[4];
        int n_calls = lfm3_parse_tool_calls(text, calls, 4);
        if (n_calls > 0 && text) {
            char first_cid[64];
            snprintf(first_cid, sizeof(first_cid), "call_%llu_0", (unsigned long long)seq);
            srv_replay_store(st, first_cid, lfm3_chat_think_prefix(m, enable_thinking), text);
        }

        /* Strip <tool_call>...</tool_call> from visible content when tool calls exist */
        char *visible = text;
        if (n_calls > 0) {
            char *tc_pos = strstr(text, "<tool_call>");
            if (tc_pos) *tc_pos = '\0';
        }
        char *esc = lfm3_json_escape(visible);

        ssb_t resp;
        ssb_init(&resp, strlen(esc) + 1024);
        char hdr[256];
        snprintf(hdr, sizeof(hdr),
                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
                 req_id, ts, mname_esc);
        ssb_add(&resp, hdr);
        if (n_calls > 0 && esc[0] == '\0') {
            ssb_add(&resp, "null");
        } else {
            ssb_add(&resp, "\"");
            ssb_add(&resp, esc);
            ssb_add(&resp, "\"");
        }
        if (n_calls > 0) {
            ssb_add(&resp, ",\"tool_calls\":[");
            for (int c = 0; c < n_calls; c++) {
                if (c > 0) ssb_add(&resp, ",");
                char *ne = lfm3_json_escape(calls[c].name);
                char *ae = lfm3_json_escape(calls[c].arguments_json);
                char cid[128];
                snprintf(cid, sizeof(cid), "{\"id\":\"call_%llu_%d\",\"type\":\"function\",\"function\":{\"name\":\"",
                         (unsigned long long)seq, c);
                ssb_add(&resp, cid);
                ssb_add(&resp, ne);
                ssb_add(&resp, "\",\"arguments\":\"");
                ssb_add(&resp, ae);
                ssb_add(&resp, "\"}}");
                free(ne); free(ae);
            }
            ssb_add(&resp, "]");
            lfm3_tool_calls_free(calls, n_calls);
        }
        const char *fr = (n_calls > 0) ? "tool_calls" : (hit_eos ? "stop" : "length");
        char tail[256];
        snprintf(tail, sizeof(tail),
                 "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                 fr, n_prompt, n_gen, n_prompt + n_gen);
        ssb_add(&resp, tail);

        send_http_json(cfd, 200, "OK", resp.data);
        ssb_free(&resp);
        free(esc);
        free(text);
    }

    free(gen);
    free(mname_esc);
}

/* Sandboxed path resolution inside --lora-dir for safe runtime POST /v1/lora hot-swap */
static bool resolve_lora_in_dir(const char *lora_dir, const char *rel, char *out, size_t cap) {
    if (!lora_dir || !lora_dir[0] || !rel || !rel[0]) return false;
    char *dir_real = realpath(lora_dir, NULL);
    if (!dir_real) return false;
    size_t dlen = strlen(dir_real);

    char cand[2048];
    int n = (rel[0] == '/')
        ? snprintf(cand, sizeof(cand), "%s", rel)
        : snprintf(cand, sizeof(cand), "%s/%s", dir_real, rel);
    if (n < 0 || (size_t)n >= sizeof(cand)) { free(dir_real); return false; }

    char *res_real = realpath(cand, NULL);
    if (!res_real) { free(dir_real); return false; }

    bool inside = (strncmp(res_real, dir_real, dlen) == 0) &&
                  (res_real[dlen] == '/' || (dlen == 1 && dir_real[0] == '/'));
    if (inside && strlen(res_real) < cap) {
        snprintf(out, cap, "%s", res_real);
        free(res_real);
        free(dir_real);
        return true;
    }
    free(res_real);
    free(dir_real);
    return false;
}

static void handle_lora_swap(int cfd, srv_state_t *st, const char *body) {
    const lfm3_server_cfg_t *cfg = st->cfg;
    if (!cfg->lora_dir || !cfg->lora_dir[0]) {
        send_http_json(cfd, 403, "Forbidden",
                       "{\"error\":{\"message\":\"runtime LoRA hot-swap disabled (start with --lora-dir <dir>)\"}}");
        return;
    }
    char rel[512] = {0};
    float scale = 1.0f;
    lfm3_json_get_string(body, "path", rel, sizeof(rel));
    lfm3_json_get_float(body, "scale", &scale);

    /* Empty path unloads any active adapter back to base weights */
    if (rel[0] == '\0') {
        pthread_mutex_lock(&st->infer_mu);
        lfm3_ctx_set_lora(st->ctx, st->m, NULL);
        if (st->owned_lora) {
            lfm3_lora_free(st->owned_lora);
            free(st->owned_lora);
            st->owned_lora = NULL;
        }
        pthread_mutex_unlock(&st->infer_mu);
        send_http_json(cfd, 200, "OK", "{\"status\":\"ok\",\"lora\":null,\"matched_pairs\":0}");
        return;
    }

    char resolved[1024] = {0};
    if (!resolve_lora_in_dir(cfg->lora_dir, rel, resolved, sizeof(resolved))) {
        send_http_json(cfd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"invalid or out-of-sandbox LoRA path\"}}");
        return;
    }

    lfm3_lora_t *next = (lfm3_lora_t *)calloc(1, sizeof(lfm3_lora_t));
    if (!next) {
        send_http_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"oom\"}}");
        return;
    }
    if (lfm3_lora_load(next, resolved, st->m, scale) != 0) {
        free(next);
        send_http_json(cfd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"failed to load or validate GGUF LoRA adapter\"}}");
        return;
    }

    pthread_mutex_lock(&st->infer_mu);
    lfm3_ctx_set_lora(st->ctx, st->m, next);
    if (st->owned_lora) {
        lfm3_lora_free(st->owned_lora);
        free(st->owned_lora);
    }
    st->owned_lora = next;
    pthread_mutex_unlock(&st->infer_mu);

    char *esc = lfm3_json_escape(rel);
    char resp[512];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"lora\":\"%s\",\"scale\":%.3f,\"matched_pairs\":%d,\"max_rank\":%d}",
             esc, scale, next->n_tensors_matched, next->max_rank);
    free(esc);
    send_http_json(cfd, 200, "OK", resp);
}

static void *srv_conn_worker(void *arg) {
    srv_conn_t *conn = (srv_conn_t *)arg;
    srv_state_t *st  = conn->st;
    int cfd          = conn->cfd;
    free(conn);

    const lfm3_server_cfg_t *cfg = st->cfg;
    const size_t MAX_REQ = 2 * 1024 * 1024;
    char *req = (char *)malloc(MAX_REQ);
    if (!req) {
        send_http_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"oom\"}}");
        close(cfd);
        atomic_fetch_sub_explicit(&st->active_conns, 1, memory_order_release);
        return NULL;
    }

    struct timeval tv = { .tv_sec = 30, .tv_usec = 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t total = 0;
    size_t content_len = 0;
    bool is_chunked = false;
    bool too_large = false;
    char *hdr_end = NULL;

    while (total + 1 < MAX_REQ) {
        ssize_t r = recv(cfd, req + total, MAX_REQ - 1 - total, 0);
        if (r <= 0) break;
        total += (size_t)r;
        req[total] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *line = req;
                while (line < hdr_end) {
                    if (strncasecmp(line, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoul(line + 15, NULL, 10);
                    } else if (strncasecmp(line, "Transfer-Encoding:", 18) == 0 &&
                               strcasestr(line, "chunked") && strcasestr(line, "chunked") < hdr_end) {
                        is_chunked = true;
                    }
                    const char *nl = strstr(line, "\r\n");
                    if (!nl) break;
                    line = nl + 2;
                }
                size_t hdr_bytes = (size_t)((hdr_end + 4) - req);
                if (!is_chunked && (content_len >= MAX_REQ || hdr_bytes >= MAX_REQ - content_len)) {
                    too_large = true;
                    break;
                }
            }
        }
        if (hdr_end) {
            char *body_start = hdr_end + 4;
            size_t body_have = total - (size_t)(body_start - req);
            if (is_chunked) {
                if (strstr(body_start, "\r\n0\r\n\r\n") || strncmp(body_start, "0\r\n\r\n", 5) == 0) break;
            } else if (body_have >= content_len) {
                body_start[content_len] = '\0';
                break;
            }
        }
    }

    if (too_large) {
        send_http_json(cfd, 413, "Payload Too Large", "{\"error\":{\"message\":\"request exceeds 2MB limit\"}}");
    } else if (total > 0) {
        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        char *qmark = strchr(path, '?');
        if (qmark) *qmark = '\0';

        if (strcmp(method, "OPTIONS") == 0) {
            char opt_resp[512];
            if (cfg->cors_origin && cfg->cors_origin[0]) {
                snprintf(opt_resp, sizeof(opt_resp),
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: %s\r\n"
                    "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Connection: close\r\n\r\n",
                    cfg->cors_origin);
            } else {
                snprintf(opt_resp, sizeof(opt_resp),
                    "HTTP/1.1 204 No Content\r\n"
                    "Connection: close\r\n\r\n");
            }
            send_all(cfd, opt_resp, strlen(opt_resp));
        } else if (strcmp(path, "/health") == 0) {
            /* Non-blocking even while a completion holds infer_mu */
            bool busy = atomic_load_explicit(&st->infer_busy, memory_order_acquire) != 0;
            char hbody[128];
            snprintf(hbody, sizeof(hbody), "{\"status\":\"ok\",\"engine\":\"katsya\",\"busy\":%s}",
                     busy ? "true" : "false");
            send_http_json(cfd, 200, "OK", hbody);
        } else if (!check_bearer_auth(req, cfg->api_key)) {
            send_http_json(cfd, 401, "Unauthorized", "{\"error\":{\"message\":\"invalid bearer token\"}}");
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            char *me = lfm3_json_escape(cfg->model_name ? cfg->model_name : "katsya");
            ssb_t mb; ssb_init(&mb, strlen(me) + 128);
            ssb_add(&mb, "{\"object\":\"list\",\"data\":[{\"id\":\"");
            ssb_add(&mb, me);
            ssb_add(&mb, "\",\"object\":\"model\",\"owned_by\":\"katsya\"}]}");
            send_http_json(cfd, 200, "OK", mb.data);
            ssb_free(&mb);
            free(me);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/lora") == 0 && hdr_end) {
            char *raw_body = hdr_end + 4;
            char *decoded = is_chunked ? decode_chunked_body(raw_body, total - (size_t)(raw_body - req)) : NULL;
            handle_lora_swap(cfd, st, is_chunked ? (decoded ? decoded : "") : raw_body);
            free(decoded);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0 && hdr_end) {
            char *raw_body = hdr_end + 4;
            char *decoded = is_chunked ? decode_chunked_body(raw_body, total - (size_t)(raw_body - req)) : NULL;
            const char *body_use = is_chunked ? (decoded ? decoded : "") : raw_body;

            pthread_mutex_lock(&st->infer_mu);
            atomic_store_explicit(&st->infer_busy, 1, memory_order_release);
            handle_chat_completions(cfd, st, body_use);
            atomic_store_explicit(&st->infer_busy, 0, memory_order_release);
            pthread_mutex_unlock(&st->infer_mu);

            free(decoded);
        } else {
            send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        }
    }

    free(req);
    close(cfd);
    atomic_fetch_sub_explicit(&st->active_conns, 1, memory_order_release);
    return NULL;
}

int lfm3_server_run(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                    const lfm3_server_cfg_t *cfg) {
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("[server] socket"); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    const char *bind_host = (cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    if (strcmp(bind_host, "localhost") == 0) bind_host = "127.0.0.1";

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)(cfg->port > 0 ? cfg->port : 8081));
    if (strcmp(bind_host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[server] Invalid bind IP: %s\n", bind_host);
        close(sfd);
        return -1;
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("[server] bind"); close(sfd); return -1; }
    if (listen(sfd, 16) != 0) { perror("[server] listen"); close(sfd); return -1; }

    g_srv_stop = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = srv_sig_handler;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    srv_state_t st;
    memset(&st, 0, sizeof(st));
    st.ctx = ctx;
    st.m   = m;
    st.tok = tok;
    st.cfg = cfg;
    pthread_mutex_init(&st.infer_mu, NULL);
    atomic_init(&st.infer_busy, 0);
    atomic_init(&st.active_conns, 0);
    atomic_init(&st.req_seq, 0);

    fprintf(stderr, "[katsya-server] Listening on http://%s:%d/v1 (model=%s, auth=%s, cors=%s, SIMD=%s)\n",
            bind_host, cfg->port > 0 ? cfg->port : 8081,
            cfg->model_name ? cfg->model_name : "katsya",
            (cfg->api_key && cfg->api_key[0]) ? "Bearer" : "none",
            (cfg->cors_origin && cfg->cors_origin[0]) ? cfg->cors_origin : "disabled",
            lfm3_simd_info());

    const int MAX_CONNS = 16;
    while (!g_srv_stop) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int cur = atomic_fetch_add_explicit(&st.active_conns, 1, memory_order_acq_rel);
        if (cur >= MAX_CONNS) {
            atomic_fetch_sub_explicit(&st.active_conns, 1, memory_order_release);
            send_http_json_cors(cfd, 503, "Service Unavailable",
                                "{\"error\":{\"message\":\"too many concurrent connections\"}}",
                                cfg->cors_origin);
            close(cfd);
            continue;
        }
        srv_conn_t *conn = (srv_conn_t *)malloc(sizeof(srv_conn_t));
        if (!conn) {
            atomic_fetch_sub_explicit(&st.active_conns, 1, memory_order_release);
            close(cfd);
            continue;
        }
        conn->st  = &st;
        conn->cfd = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, srv_conn_worker, conn) != 0) {
            free(conn);
            atomic_fetch_sub_explicit(&st.active_conns, 1, memory_order_release);
            close(cfd);
            continue;
        }
        pthread_detach(th);
    }

    close(sfd);
    /* Wait for all in-flight handlers to finish before caller destroys ctx */
    while (atomic_load_explicit(&st.active_conns, memory_order_acquire) > 0) {
        struct timespec ts_wait = { .tv_sec = 0, .tv_nsec = 10 * 1000 * 1000 };
        nanosleep(&ts_wait, NULL);
    }
    if (st.owned_lora) {
        lfm3_ctx_set_lora(st.ctx, st.m, NULL);
        lfm3_lora_free(st.owned_lora);
        free(st.owned_lora);
        st.owned_lora = NULL;
    }
    for (int i = 0; i < SRV_REPLAY_SLOTS; i++) {
        free(st.replay[i].raw_assistant);
        st.replay[i].raw_assistant = NULL;
    }
    pthread_mutex_destroy(&st.infer_mu);
    return 0;
}
