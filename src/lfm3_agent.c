#include "lfm3_agent.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ==================== Dynamic String Builder (Checked Allocation) ==================== */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} sb_t;

static void sb_init(sb_t *sb, size_t init_cap) {
    sb->cap  = init_cap > 64 ? init_cap : 64;
    sb->data = (char *)malloc(sb->cap);
    sb->len  = 0;
    sb->oom  = (sb->data == NULL);
    if (sb->data) sb->data[0] = '\0';
}

static bool sb_reserve(sb_t *sb, size_t extra) {
    if (sb->oom) return false;
    if (extra > (size_t)-1 - sb->len - 1) { sb->oom = true; return false; }
    size_t need = sb->len + extra + 1;
    if (need <= sb->cap) return true;
    size_t new_cap = sb->cap;
    while (new_cap < need) {
        if (new_cap > ((size_t)-1) / 2) { new_cap = need; break; }
        new_cap *= 2;
    }
    char *p = (char *)realloc(sb->data, new_cap);
    if (!p) { sb->oom = true; return false; }
    sb->data = p;
    sb->cap  = new_cap;
    return true;
}

static void sb_append_n(sb_t *sb, const char *s, size_t n) {
    if (!s || n == 0 || !sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append(sb_t *sb, const char *s) {
    if (s) sb_append_n(sb, s, strlen(s));
}

static void sb_append_ch(sb_t *sb, char c) {
    if (!sb_reserve(sb, 1)) return;
    sb->data[sb->len++] = c;
    sb->data[sb->len]   = '\0';
}

static void sb_free(sb_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
    sb->oom = false;
}

/* ==================== Depth-Aware JSON Helpers (Handles \\" & \uXXXX) ==================== */

char *lfm3_json_escape(const char *s) {
    if (!s) return strdup("");
    sb_t sb;
    sb_init(&sb, strlen(s) + 32);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  sb_append(&sb, "\\\""); break;
            case '\\': sb_append(&sb, "\\\\"); break;
            case '\b': sb_append(&sb, "\\b");  break;
            case '\f': sb_append(&sb, "\\f");  break;
            case '\n': sb_append(&sb, "\\n");  break;
            case '\r': sb_append(&sb, "\\r");  break;
            case '\t': sb_append(&sb, "\\t");  break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", *p);
                    sb_append(&sb, buf);
                } else {
                    sb_append_ch(&sb, (char)*p);
                }
        }
    }
    return sb.data ? sb.data : strdup("");
}

/* Skip a JSON string starting at opening '"'; returns pointer after closing '"' */
static const char *skip_json_string(const char *p) {
    if (*p != '"') return p;
    p++;
    while (*p) {
        if (*p == '\\') {
            if (p[1]) p += 2;
            else p++;
        } else if (*p == '"') {
            return p + 1;
        } else {
            p++;
        }
    }
    return p;
}

/* Skip any JSON value (object, array, string, number, bool, null) */
static const char *skip_json_value(const char *p) {
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '"') return skip_json_string(p);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (*p) {
            if (*p == '"') { p = skip_json_string(p); continue; }
            if (*p == open) depth++;
            else if (*p == close) {
                depth--;
                p++;
                if (depth == 0) return p;
                continue;
            }
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

/* Find top-level (depth-1) key inside a JSON object string */
static const char *json_find_key_val(const char *json, const char *key) {
    if (!json || !key) return NULL;
    size_t klen = strlen(key);
    const char *p = json;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '{') return NULL;
    p++;

    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (*p == '}' || *p == '\0') break;
        if (*p != '"') break;

        const char *ks = p + 1;
        const char *after_key = skip_json_string(p);
        if (after_key <= ks || *(after_key - 1) != '"') break;
        size_t len = (size_t)((after_key - 1) - ks);
        p = after_key;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != ':') break;
        p++;
        while (*p && isspace((unsigned char)*p)) p++;

        if (len == klen && memcmp(ks, key, klen) == 0) {
            return p;
        }
        p = skip_json_value(p);
    }
    return NULL;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void sb_append_utf8(sb_t *sb, uint32_t cp) {
    if (cp < 0x80) {
        sb_append_ch(sb, (char)cp);
    } else if (cp < 0x800) {
        sb_append_ch(sb, (char)(0xC0 | (cp >> 6)));
        sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        sb_append_ch(sb, (char)(0xE0 | (cp >> 12)));
        sb_append_ch(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    } else {
        sb_append_ch(sb, (char)(0xF0 | (cp >> 18)));
        sb_append_ch(sb, (char)(0x80 | ((cp >> 12) & 0x3F)));
        sb_append_ch(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    }
}

/* Decode JSON string starting at '"' into newly malloc'd buffer */
static char *decode_json_string_alloc(const char *v) {
    if (!v || *v != '"') return NULL;
    v++;
    sb_t sb;
    sb_init(&sb, 128);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            switch (*v) {
                case 'n':  sb_append_ch(&sb, '\n'); v++; break;
                case 'r':  sb_append_ch(&sb, '\r'); v++; break;
                case 't':  sb_append_ch(&sb, '\t'); v++; break;
                case 'b':  sb_append_ch(&sb, '\b'); v++; break;
                case 'f':  sb_append_ch(&sb, '\f'); v++; break;
                case '"':  sb_append_ch(&sb, '"');  v++; break;
                case '\\': sb_append_ch(&sb, '\\'); v++; break;
                case '/':  sb_append_ch(&sb, '/');  v++; break;
                case 'u': {
                    int h0 = v[1] ? hex_val(v[1]) : -1;
                    int h1 = (h0 >= 0 && v[2]) ? hex_val(v[2]) : -1;
                    int h2 = (h1 >= 0 && v[3]) ? hex_val(v[3]) : -1;
                    int h3 = (h2 >= 0 && v[4]) ? hex_val(v[4]) : -1;
                    if (h3 >= 0) {
                        uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        v += 5;
                        /* Surrogate pair */
                        if (cp >= 0xD800 && cp <= 0xDBFF && v[0] == '\\' && v[1] == 'u') {
                            int l0 = v[2] ? hex_val(v[2]) : -1;
                            int l1 = (l0 >= 0 && v[3]) ? hex_val(v[3]) : -1;
                            int l2 = (l1 >= 0 && v[4]) ? hex_val(v[4]) : -1;
                            int l3 = (l2 >= 0 && v[5]) ? hex_val(v[5]) : -1;
                            if (l3 >= 0) {
                                uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                    v += 6;
                                }
                            }
                        }
                        sb_append_utf8(&sb, cp);
                    } else {
                        sb_append_ch(&sb, *v++);
                    }
                    break;
                }
                default:
                    sb_append_ch(&sb, *v++);
                    break;
            }
        } else {
            sb_append_ch(&sb, *v++);
        }
    }
    if (*v != '"') { sb_free(&sb); return NULL; }
    return sb.data;
}

bool lfm3_json_get_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return false;
    const char *v = json_find_key_val(json, key);
    char *s = decode_json_string_alloc(v);
    if (!s) return false;
    snprintf(out, out_cap, "%s", s);
    free(s);
    return true;
}

bool lfm3_json_get_int(const char *json, const char *key, int *out) {
    const char *v = json_find_key_val(json, key);
    if (!v) return false;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    if (end == v) return false;
    *out = (int)val;
    return true;
}

bool lfm3_json_get_float(const char *json, const char *key, float *out) {
    const char *v = json_find_key_val(json, key);
    if (!v) return false;
    char *end = NULL;
    float val = strtof(v, &end);
    if (end == v) return false;
    *out = val;
    return true;
}

bool lfm3_json_get_bool(const char *json, const char *key, bool *out) {
    const char *v = json_find_key_val(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { *out = true;  return true; }
    if (strncmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

static char *extract_json_object(const char *p) {
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '"') {
        /* Handle JSON-encoded string form: "arguments": "{\"path\":\"...\"}" */
        char *unwrapped = decode_json_string_alloc(p);
        if (!unwrapped) return NULL;
        const char *u = unwrapped;
        while (*u && isspace((unsigned char)*u)) u++;
        if (*u == '{') return unwrapped;
        free(unwrapped);
        return NULL;
    }
    if (*p != '{') return NULL;
    const char *end = skip_json_value(p);
    if (end <= p) return NULL;
    size_t len = (size_t)(end - p);
    char *res = (char *)malloc(len + 1);
    if (!res) return NULL;
    memcpy(res, p, len);
    res[len] = '\0';
    return res;
}

static bool is_json_literal(const char *s) {
    if (!s || !s[0]) return false;
    if (strcmp(s, "true") == 0 || strcmp(s, "false") == 0 || strcmp(s, "null") == 0) return true;
    /* Balanced JSON object or array */
    if ((s[0] == '{' && s[strlen(s) - 1] == '}') || (s[0] == '[' && s[strlen(s) - 1] == ']')) {
        const char *end = skip_json_value(s);
        while (*end && isspace((unsigned char)*end)) end++;
        if (*end == '\0') return true;
    }
    /* Strict JSON number */
    const char *p = s;
    if (*p == '-') p++;
    if (!isdigit((unsigned char)*p)) return false;
    if (*p == '0') {
        p++;
        if (isdigit((unsigned char)*p)) return false;
    } else {
        while (isdigit((unsigned char)*p)) p++;
    }
    if (*p == '.') {
        p++;
        if (!isdigit((unsigned char)*p)) return false;
        while (isdigit((unsigned char)*p)) p++;
    }
    if (*p == 'e' || *p == 'E') {
        p++;
        if (*p == '+' || *p == '-') p++;
        if (!isdigit((unsigned char)*p)) return false;
        while (isdigit((unsigned char)*p)) p++;
    }
    return (*p == '\0');
}

/* ==================== Self-Healing Tool Call Parser & JSON Validator ==================== */

static bool is_known_tool_name(const char *name) {
    if (!name) return false;
    static const char *known[] = {
        "read_file", "write_file", "edit_file", "list_dir", "grep_search",
        "bash", "run_shell", "log_triage", "sec_audit", "sys_diag", NULL
    };
    for (int i = 0; known[i]; i++) {
        if (strcmp(name, known[i]) == 0) return true;
    }
    return false;
}

static bool json_get_string_any(const char *json, const char **keys, char *out, size_t cap) {
    for (int i = 0; keys[i]; i++) {
        if (lfm3_json_get_string(json, keys[i], out, cap)) return true;
    }
    return false;
}

/* Strip leading markdown code fences like ```json\n ... ``` */
static const char *skip_md_fence(const char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    if (strncmp(s, "```", 3) == 0) {
        s += 3;
        while (*s && *s != '\n' && *s != '{' && *s != '<') s++;
        while (*s && isspace((unsigned char)*s)) s++;
    }
    return s;
}

/* Strict recursive JSON validator for --json extraction mode */
static const char *validate_json_val(const char *p, int depth);

static const char *validate_json_str(const char *p) {
    if (*p != '"') return NULL;
    p++;
    while (*p) {
        if ((unsigned char)*p < 0x20) return NULL;
        if (*p == '\\') {
            if (!p[1]) return NULL;
            p += 2;
        } else if (*p == '"') {
            return p + 1;
        } else {
            p++;
        }
    }
    return NULL;
}

static const char *validate_json_val(const char *p, int depth) {
    if (!p || depth > 16) return NULL;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '"') return validate_json_str(p);
    if (*p == '{') {
        p++;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '}') return p + 1;
        for (;;) {
            while (*p && isspace((unsigned char)*p)) p++;
            p = validate_json_str(p);
            if (!p) return NULL;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p != ':') return NULL;
            p++;
            p = validate_json_val(p, depth + 1);
            if (!p) return NULL;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == ',') { p++; continue; }
            if (*p == '}') return p + 1;
            return NULL;
        }
    }
    if (*p == '[') {
        p++;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == ']') return p + 1;
        for (;;) {
            p = validate_json_val(p, depth + 1);
            if (!p) return NULL;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
    }
    if (strncmp(p, "true", 4) == 0)  return p + 4;
    if (strncmp(p, "false", 5) == 0) return p + 5;
    if (strncmp(p, "null", 4) == 0)  return p + 4;
    if (*p == '-' || isdigit((unsigned char)*p)) {
        if (*p == '-') p++;
        if (!isdigit((unsigned char)*p)) return NULL;
        while (isdigit((unsigned char)*p)) p++;
        if (*p == '.') {
            p++;
            if (!isdigit((unsigned char)*p)) return NULL;
            while (isdigit((unsigned char)*p)) p++;
        }
        if (*p == 'e' || *p == 'E') {
            p++;
            if (*p == '+' || *p == '-') p++;
            if (!isdigit((unsigned char)*p)) return NULL;
            while (isdigit((unsigned char)*p)) p++;
        }
        return p;
    }
    return NULL;
}

char *lfm3_extract_valid_json(const char *raw) {
    if (!raw) return NULL;
    const char *p = raw;
    const char *te = strstr(p, "</think>");
    if (te) {
        p = te + 8;
    } else if (strstr(p, "<think>")) {
        return NULL; /* Unclosed <think> block — do not extract hypothetical reasoning JSON */
    }

    while ((p = strchr(p, '{')) != NULL) {
        const char *end = validate_json_val(p, 0);
        if (end && end > p) {
            size_t len = (size_t)(end - p);
            char *res = (char *)malloc(len + 1);
            if (!res) return NULL;
            memcpy(res, p, len);
            res[len] = '\0';
            return res;
        }
        p++;
    }
    return NULL;
}

int lfm3_parse_tool_calls(const char *text, lfm3_tool_call_t *out_calls, int max_calls) {
    if (!text || max_calls <= 0) return 0;
    int count = 0;
    const char *p = text;

    /* Skip any <think>...</think> reasoning preamble; reject unclosed <think> */
    const char *think_end = strstr(p, "</think>");
    if (think_end) {
        p = think_end + 8;
    } else if (strstr(p, "<think>")) {
        return 0;
    }

    const char *scan_start = p;
    while (count < max_calls) {
        const char *open = strstr(p, "<tool_call>");
        if (!open) break;
        const char *body = open + 11;
        const char *close = strstr(body, "</tool_call>");
        /* Self-healing: if model hit EOS right after '}' without closing tag, recover up to end of text */
        const char *block_end = close ? close : (body + strlen(body));

        size_t blen = (size_t)(block_end - body);
        char *block = (char *)malloc(blen + 1);
        if (!block) break;
        memcpy(block, body, blen);
        block[blen] = '\0';

        const char *s = skip_md_fence(block);

        if (*s == '{') {
            char name[128] = {0};
            if (lfm3_json_get_string(s, "name", name, sizeof(name))) {
                const char *av = json_find_key_val(s, "arguments");
                if (!av) av = json_find_key_val(s, "parameters");
                char *args_obj = av ? extract_json_object(av) : NULL;
                out_calls[count].name           = strdup(name);
                out_calls[count].arguments_json = args_obj ? args_obj : strdup("{}");
                count++;
            }
        } else {
            const char *fn = strstr(s, "<function=");
            const char *fn_close = fn ? strstr(fn, "</function>") : NULL;
            if (fn) {
                fn += 10;
                const char *fn_end = strchr(fn, '>');
                if (fn_end && (!fn_close || fn_end < fn_close)) {
                    size_t nlen = (size_t)(fn_end - fn);
                    char *name = (char *)malloc(nlen + 1);
                    if (name) {
                        memcpy(name, fn, nlen);
                        name[nlen] = '\0';

                        sb_t args_sb;
                        sb_init(&args_sb, 256);
                        sb_append_ch(&args_sb, '{');
                        bool first = true;
                        const char *pp = fn_end + 1;
                        while ((pp = strstr(pp, "<parameter=")) != NULL) {
                            if (fn_close && pp >= fn_close) break;
                            pp += 11;
                            const char *pk_end = strchr(pp, '>');
                            if (!pk_end || (fn_close && pk_end >= fn_close)) break;
                            size_t klen = (size_t)(pk_end - pp);
                            char *pk = (char *)malloc(klen + 1);
                            if (!pk) break;
                            memcpy(pk, pp, klen);
                            pk[klen] = '\0';

                            const char *val_s = pk_end + 1;
                            if (val_s[0] == '\r' && val_s[1] == '\n') val_s += 2;
                            else if (val_s[0] == '\n') val_s += 1;
                            const char *val_e = strstr(val_s, "</parameter>");
                            if (!val_e || (fn_close && val_e > fn_close)) { free(pk); break; }
                            size_t vlen = (size_t)(val_e - val_s);
                            while (vlen > 0 && (val_s[vlen - 1] == '\n' || val_s[vlen - 1] == '\r')) vlen--;

                            char *raw_val = (char *)malloc(vlen + 1);
                            if (!raw_val) { free(pk); break; }
                            memcpy(raw_val, val_s, vlen);
                            raw_val[vlen] = '\0';

                            char *ek = lfm3_json_escape(pk);
                            if (!first) sb_append(&args_sb, ", ");
                            first = false;
                            sb_append_ch(&args_sb, '"');
                            sb_append(&args_sb, ek);
                            sb_append(&args_sb, "\": ");
                            if (is_json_literal(raw_val)) {
                                sb_append(&args_sb, raw_val);
                            } else {
                                char *ev = lfm3_json_escape(raw_val);
                                sb_append_ch(&args_sb, '"');
                                sb_append(&args_sb, ev);
                                sb_append_ch(&args_sb, '"');
                                free(ev);
                            }

                            free(ek); free(raw_val); free(pk);
                            pp = val_e + 12;
                        }
                        sb_append_ch(&args_sb, '}');

                        out_calls[count].name           = name;
                        out_calls[count].arguments_json = args_sb.data ? args_sb.data : strdup("{}");
                        count++;
                    }
                }
            }
        }

        free(block);
        if (!close) break;
        p = close + 12;
    }

    /* Self-healing fallback: if tiny model emitted bare JSON {"name":"<known_tool>","arguments":{...}} without XML tags */
    if (count == 0) {
        const char *q = scan_start;
        while ((q = strchr(q, '{')) != NULL && count < max_calls) {
            const char *end = skip_json_value(q);
            if (end > q && *(end - 1) == '}') {
                size_t olen = (size_t)(end - q);
                char *obj = (char *)malloc(olen + 1);
                if (obj) {
                    memcpy(obj, q, olen);
                    obj[olen] = '\0';
                    char name[128] = {0};
                    if (lfm3_json_get_string(obj, "name", name, sizeof(name)) && is_known_tool_name(name)) {
                        const char *av = json_find_key_val(obj, "arguments");
                        if (!av) av = json_find_key_val(obj, "parameters");
                        char *args_obj = av ? extract_json_object(av) : NULL;
                        out_calls[count].name           = strdup(name);
                        out_calls[count].arguments_json = args_obj ? args_obj : strdup("{}");
                        count++;
                    }
                    free(obj);
                }
                q = end;
            } else {
                q++;
            }
        }
    }
    return count;
}

void lfm3_tool_calls_free(lfm3_tool_call_t *calls, int n_calls) {
    for (int i = 0; i < n_calls; i++) {
        free(calls[i].name);
        free(calls[i].arguments_json);
    }
}

/* ==================== Built-in Pure-C Agent Tools ==================== */

static bool resolve_path(const char *work_dir, const char *rel, char *out, size_t cap) {
    const char *wd = (work_dir && work_dir[0]) ? work_dir : ".";
    char *wd_real = realpath(wd, NULL);
    if (!wd_real) return false;
    size_t wlen = strlen(wd_real);

    char cand[2048];
    int n;
    if (!rel || !rel[0]) {
        n = snprintf(cand, sizeof(cand), "%s", wd_real);
    } else if (rel[0] == '/') {
        n = snprintf(cand, sizeof(cand), "%s", rel);
    } else {
        n = snprintf(cand, sizeof(cand), "%s/%s", wd_real, rel);
    }
    if (n <= 0 || (size_t)n >= sizeof(cand)) { free(wd_real); return false; }

    /* Canonicalize target (or parent directory for new files) and enforce workdir containment */
    char *resolved = realpath(cand, NULL);
    if (resolved) {
        bool ok = (strncmp(resolved, wd_real, wlen) == 0 &&
                   (resolved[wlen] == '\0' || resolved[wlen] == '/'));
        if (ok) ok = (snprintf(out, cap, "%s", resolved) < (int)cap);
        free(resolved);
        free(wd_real);
        return ok;
    }

    /* Target may not exist yet (e.g. write_file): validate parent directory + reject '..' */
    if (strstr(cand, "/../") || (strlen(cand) >= 3 && strcmp(cand + strlen(cand) - 3, "/..") == 0)) {
        free(wd_real);
        return false;
    }
    char *slash = strrchr(cand, '/');
    if (!slash) { free(wd_real); return false; }
    const char *fname = slash + 1;
    if (!fname[0] || strcmp(fname, "..") == 0) { free(wd_real); return false; }
    *slash = '\0';

    char *parent_real = realpath(cand[0] ? cand : "/", NULL);
    if (!parent_real) { free(wd_real); return false; }
    bool ok = (strncmp(parent_real, wd_real, wlen) == 0 &&
               (parent_real[wlen] == '\0' || parent_real[wlen] == '/'));
    if (ok) {
        int r = snprintf(out, cap, "%s/%s", parent_real, fname);
        ok = (r > 0 && (size_t)r < cap);
    }
    free(parent_real);
    free(wd_real);
    return ok;
}

static bool confirm_action(const char *action, const char *detail) {
    fprintf(stderr, "\n[SAFE-MODE] Allow %s (%s)? [y/N]: ", action, detail);
    fflush(stderr);
    char ans[16] = {0};
    if (!fgets(ans, sizeof(ans), stdin)) return false;
    return (ans[0] == 'y' || ans[0] == 'Y');
}

static char *tool_read_file(const lfm3_agent_cfg_t *cfg, const char *args) {
    char rel[512] = {0}, full[1024] = {0};
    static const char *path_keys[] = { "path", "file_path", "filename", "file", NULL };
    if (!json_get_string_any(args, path_keys, rel, sizeof(rel))) {
        return strdup("{\"error\": \"missing required parameter 'path'\"}");
    }
    int start_line = 1, end_line = 120;
    lfm3_json_get_int(args, "start_line", &start_line);
    lfm3_json_get_int(args, "end_line", &end_line);
    if (start_line < 1) start_line = 1;
    if (end_line < start_line) end_line = start_line + 100;

    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        return strdup("{\"error\": \"path too long\"}");
    }
    FILE *f = fopen(full, "r");
    if (!f) {
        char *em = lfm3_json_escape(strerror(errno));
        sb_t sb; sb_init(&sb, 128);
        sb_append(&sb, "{\"error\": \"cannot open file: ");
        sb_append(&sb, em);
        sb_append(&sb, "\"}");
        free(em);
        return sb.data;
    }

    sb_t content; sb_init(&content, 2048);
    char line[4096];
    int ln = 1;
    bool at_line_start = true;
    while (fgets(line, sizeof(line), f)) {
        size_t l = strlen(line);
        bool has_nl = (l > 0 && line[l - 1] == '\n');
        if (ln >= start_line && ln <= end_line) {
            if (at_line_start) {
                char num[24];
                snprintf(num, sizeof(num), "%d: ", ln);
                sb_append(&content, num);
            }
            sb_append_n(&content, line, l);
            if (content.len > 6000) {
                sb_append(&content, "\n...[truncated]...");
                break;
            }
        }
        if (has_nl) { ln++; at_line_start = true; }
        else        { at_line_start = false; }
        if (ln > end_line) break;
    }
    fclose(f);

    char *esc = lfm3_json_escape(content.data);
    sb_free(&content);
    sb_t out; sb_init(&out, strlen(esc) + 128);
    sb_append(&out, "{\"path\": \"");
    char *ep = lfm3_json_escape(full);
    sb_append(&out, ep);
    free(ep);
    sb_append(&out, "\", \"content\": \"");
    sb_append(&out, esc);
    sb_append(&out, "\"}");
    free(esc);
    return out.data;
}

static char *tool_write_file(const lfm3_agent_cfg_t *cfg, const char *args) {
    if (cfg->readonly_mode) return strdup("{\"error\": \"write_file disabled in --readonly mode\"}");
    char rel[512] = {0}, full[1024] = {0};
    static const char *path_keys[] = { "path", "file_path", "filename", NULL };
    if (!json_get_string_any(args, path_keys, rel, sizeof(rel))) {
        return strdup("{\"error\": \"missing 'path'\"}");
    }
    const char *cv = json_find_key_val(args, "content");
    char *content = decode_json_string_alloc(cv);
    if (!content) {
        return strdup("{\"error\": \"missing 'content'\"}");
    }
    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        free(content);
        return strdup("{\"error\": \"path too long\"}");
    }
    if (cfg->safe_mode && !confirm_action("write_file", full)) {
        free(content);
        return strdup("{\"error\": \"denied by user in safe mode\"}");
    }
    FILE *f = fopen(full, "wb");
    if (!f) {
        free(content);
        return strdup("{\"error\": \"failed to open file for writing\"}");
    }
    size_t len = strlen(content);
    size_t nw = fwrite(content, 1, len, f);
    int rc = fclose(f);
    free(content);
    if (nw != len || rc != 0) {
        return strdup("{\"error\": \"write failed\"}");
    }
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"status\": \"ok\", \"bytes_written\": %zu}", len);
    return strdup(buf);
}

static char *tool_edit_file(const lfm3_agent_cfg_t *cfg, const char *args) {
    if (cfg->readonly_mode) return strdup("{\"error\": \"edit_file disabled in --readonly mode\"}");
    char rel[512] = {0}, full[1024] = {0};
    static const char *path_keys[] = { "path", "file_path", "filename", NULL };
    if (!json_get_string_any(args, path_keys, rel, sizeof(rel))) {
        return strdup("{\"error\": \"missing 'path'\"}");
    }
    char *target = decode_json_string_alloc(json_find_key_val(args, "target"));
    char *repl   = decode_json_string_alloc(json_find_key_val(args, "replacement"));
    if (!target || !repl || target[0] == '\0') {
        free(target); free(repl);
        return strdup("{\"error\": \"missing 'target' or 'replacement'\"}");
    }
    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        free(target); free(repl);
        return strdup("{\"error\": \"path too long\"}");
    }
    if (cfg->safe_mode && !confirm_action("edit_file", full)) {
        free(target); free(repl);
        return strdup("{\"error\": \"denied by user in safe mode\"}");
    }
    FILE *f = fopen(full, "rb");
    if (!f) { free(target); free(repl); return strdup("{\"error\": \"cannot open file\"}"); }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 0 || fsz > 2 * 1024 * 1024) {
        fclose(f); free(target); free(repl);
        return strdup("{\"error\": \"file too large\"}");
    }
    char *buf = (char *)malloc((size_t)fsz + 1);
    if (!buf) { fclose(f); free(target); free(repl); return strdup("{\"error\": \"oom\"}"); }
    size_t nr = fread(buf, 1, (size_t)fsz, f);
    fclose(f);
    buf[nr] = '\0';

    char *pos = strstr(buf, target);
    if (!pos) {
        free(buf); free(target); free(repl);
        return strdup("{\"error\": \"target text not found in file\"}");
    }

    sb_t out;
    sb_init(&out, nr + strlen(repl) + 16);
    sb_append_n(&out, buf, (size_t)(pos - buf));
    sb_append(&out, repl);
    sb_append(&out, pos + strlen(target));
    free(buf); free(target); free(repl);

    f = fopen(full, "wb");
    if (!f) { sb_free(&out); return strdup("{\"error\": \"cannot write file\"}"); }
    size_t nw = fwrite(out.data, 1, out.len, f);
    int rc = fclose(f);
    size_t final_len = out.len;
    sb_free(&out);
    if (nw != final_len || rc != 0) return strdup("{\"error\": \"write failed\"}");

    char rbuf[128];
    snprintf(rbuf, sizeof(rbuf), "{\"status\": \"ok\", \"bytes\": %zu}", final_len);
    return strdup(rbuf);
}

static char *tool_list_dir(const lfm3_agent_cfg_t *cfg, const char *args) {
    char rel[512] = {0}, full[1024] = {0};
    static const char *dir_keys[] = { "path", "dir", "directory", NULL };
    json_get_string_any(args, dir_keys, rel, sizeof(rel));
    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        return strdup("{\"error\": \"path too long\"}");
    }
    DIR *d = opendir(full);
    if (!d) return strdup("{\"error\": \"cannot open directory\"}");
    sb_t sb; sb_init(&sb, 1024);
    sb_append(&sb, "{\"entries\": [");
    struct dirent *ent;
    bool first = true;
    int count = 0;
    while ((ent = readdir(d)) != NULL && count < 100) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        bool is_dir = (ent->d_type == DT_DIR);
        if (ent->d_type == DT_UNKNOWN) {
            char sub[1280];
            struct stat st;
            if (snprintf(sub, sizeof(sub), "%s/%s", full, ent->d_name) < (int)sizeof(sub) &&
                stat(sub, &st) == 0 && S_ISDIR(st.st_mode)) {
                is_dir = true;
            }
        }
        char *en = lfm3_json_escape(ent->d_name);
        if (!first) sb_append(&sb, ", ");
        first = false;
        sb_append_ch(&sb, '"');
        sb_append(&sb, en);
        if (is_dir) sb_append_ch(&sb, '/');
        sb_append_ch(&sb, '"');
        free(en);
        count++;
    }
    closedir(d);
    sb_append(&sb, "]}");
    return sb.data;
}

static void grep_dir_rec(const char *dir, const char *pat, sb_t *matches, int *count, int depth) {
    if (depth > 4 || *count >= 40) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && *count < 40) {
        if (ent->d_name[0] == '.') continue;
        char sub[1024];
        if (snprintf(sub, sizeof(sub), "%s/%s", dir, ent->d_name) >= (int)sizeof(sub)) continue;
        struct stat st;
        if (stat(sub, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (strcmp(ent->d_name, "build") == 0 || strcmp(ent->d_name, "node_modules") == 0) continue;
            grep_dir_rec(sub, pat, matches, count, depth + 1);
        } else if (S_ISREG(st.st_mode) && st.st_size < 512 * 1024) {
            FILE *f = fopen(sub, "r");
            if (!f) continue;
            char line[2048];
            int ln = 0;
            while (fgets(line, sizeof(line), f) && *count < 40) {
                ln++;
                if (strstr(line, pat)) {
                    size_t l = strlen(line);
                    while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
                    char hdr[1280];
                    snprintf(hdr, sizeof(hdr), "%s:%d: %.180s\n", sub, ln, line);
                    sb_append(matches, hdr);
                    (*count)++;
                }
            }
            fclose(f);
        }
    }
    closedir(d);
}

static char *tool_grep_search(const lfm3_agent_cfg_t *cfg, const char *args) {
    char pat[256] = {0}, rel[512] = {0}, full[1024] = {0};
    static const char *pat_keys[] = { "pattern", "query", "regex", "text", NULL };
    static const char *dir_keys[] = { "path", "file_path", "dir", NULL };
    if (!json_get_string_any(args, pat_keys, pat, sizeof(pat))) {
        return strdup("{\"error\": \"missing 'pattern'\"}");
    }
    json_get_string_any(args, dir_keys, rel, sizeof(rel));
    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        return strdup("{\"error\": \"path too long\"}");
    }
    sb_t m; sb_init(&m, 1024);
    int cnt = 0;
    grep_dir_rec(full, pat, &m, &cnt, 0);
    char *esc = lfm3_json_escape(m.data);
    sb_free(&m);
    sb_t out; sb_init(&out, strlen(esc) + 64);
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "{\"count\": %d, \"matches\": \"", cnt);
    sb_append(&out, hdr);
    sb_append(&out, esc);
    sb_append(&out, "\"}");
    free(esc);
    return out.data;
}

static char *tool_bash(const lfm3_agent_cfg_t *cfg, const char *args) {
    if (cfg->readonly_mode) return strdup("{\"error\": \"bash disabled in --readonly mode\"}");
    char cmd[2048] = {0};
    static const char *cmd_keys[] = { "command", "cmd", NULL };
    if (!json_get_string_any(args, cmd_keys, cmd, sizeof(cmd))) {
        return strdup("{\"error\": \"missing 'command'\"}");
    }
    if (cfg->safe_mode && !confirm_action("bash", cmd)) {
        return strdup("{\"error\": \"denied by user in safe mode\"}");
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) return strdup("{\"error\": \"pipe failed\"}");

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return strdup("{\"error\": \"fork failed\"}");
    }
    if (pid == 0) {
        setpgid(0, 0); /* Own process group so timeout kills grandchildren too */
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        if (cfg->work_dir && cfg->work_dir[0]) {
            if (chdir(cfg->work_dir) != 0) _exit(126);
        }
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }

    close(pipefd[1]);
    fcntl(pipefd[0], F_SETFL, O_NONBLOCK);

    sb_t out; sb_init(&out, 1024);
    int timeout_ms = (cfg->bash_timeout_s > 0 ? cfg->bash_timeout_s : 15) * 1000;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    bool timed_out = false;

    for (;;) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        int elapsed_ms = (int)((now.tv_sec - t0.tv_sec) * 1000 + (now.tv_nsec - t0.tv_nsec) / 1000000);
        int rem = timeout_ms - elapsed_ms;
        if (rem <= 0) {
            timed_out = true;
            kill(-pid, SIGKILL);
            break;
        }
        struct pollfd pfd = { .fd = pipefd[0], .events = POLLIN };
        int pr = poll(&pfd, 1, rem > 200 ? 200 : rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr > 0) {
            char buf[1024];
            ssize_t r = read(pipefd[0], buf, sizeof(buf));
            if (r > 0) {
                if (out.len < 4096) {
                    size_t take = (size_t)r;
                    if (out.len + take > 4096) take = 4096 - out.len;
                    sb_append_n(&out, buf, take);
                }
            } else if (r == 0) {
                break; /* Clean EOF after child closed pipe */
            } else if (errno != EAGAIN && errno != EINTR) {
                break;
            } else if (pfd.revents & POLLHUP) {
                break;
            }
        }
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    int exit_code = timed_out ? -1 : (WIFEXITED(status) ? WEXITSTATUS(status) : -1);

    char *esc = lfm3_json_escape(out.data);
    sb_free(&out);
    sb_t res; sb_init(&res, strlen(esc) + 128);
    char hdr[96];
    snprintf(hdr, sizeof(hdr), "{\"exit_code\": %d, \"timed_out\": %s, \"output\": \"",
             exit_code, timed_out ? "true" : "false");
    sb_append(&res, hdr);
    sb_append(&res, esc);
    sb_append(&res, "\"}");
    free(esc);
    return res.data;
}

/* ==================== High-Signal C Pre-Digest Tools for <=2B Models ==================== */

/* Extract first IPv4 address from a log line into out[32] */
static bool extract_ipv4(const char *line, char out[32]) {
    const char *p = line;
    while (*p) {
        if (isdigit((unsigned char)*p)) {
            unsigned a = 0, b = 0, c = 0, d = 0;
            int n = 0;
            if (sscanf(p, "%u.%u.%u.%u%n", &a, &b, &c, &d, &n) == 4 &&
                a <= 255 && b <= 255 && c <= 255 && d <= 255 && n >= 7 && n < 16) {
                char next = p[n];
                if (!isdigit((unsigned char)next) && next != '.') {
                    snprintf(out, 32, "%u.%u.%u.%u", a, b, c, d);
                    return true;
                }
            }
            while (isdigit((unsigned char)*p)) p++;
        } else {
            p++;
        }
    }
    return false;
}

typedef struct {
    char ip[32];
    int  count;
} ip_hit_t;

static char *tool_log_triage(const lfm3_agent_cfg_t *cfg, const char *args) {
    char rel[512] = {0}, full[1024] = {0};
    static const char *path_keys[] = { "path", "file_path", "filename", "log_path", NULL };
    if (!json_get_string_any(args, path_keys, rel, sizeof(rel))) {
        return strdup("{\"error\": \"missing 'path'\"}");
    }
    int max_lines = 50000;
    lfm3_json_get_int(args, "max_lines", &max_lines);
    if (max_lines < 10) max_lines = 10;

    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        return strdup("{\"error\": \"path too long\"}");
    }
    FILE *f = fopen(full, "r");
    if (!f) return strdup("{\"error\": \"cannot open log file\"}");

    int total = 0, n_err = 0, n_warn = 0, n_5xx = 0, n_4xx = 0, n_auth_fail = 0, n_oom = 0;
    ip_hit_t ips[64];
    int n_ips = 0;
    /* Keep up to 3 deduplicated critical sample lines (timestamps stripped -> 6x fewer tokens!) */
    char samples[3][96] = {{0}};
    int  sample_ln[3] = {0};
    int  n_samples = 0;

    char line[2048];
    while (total < max_lines && fgets(line, sizeof(line), f)) {
        total++;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';

        bool is_err  = (strstr(line, "ERROR") || strstr(line, "CRITICAL") || strstr(line, "FATAL") ||
                        strstr(line, "Exception") || strstr(line, "panic"));
        bool is_warn = (strstr(line, "WARN") || strstr(line, "WARNING"));
        bool is_5xx  = (strstr(line, " 500 ") || strstr(line, " 502 ") || strstr(line, " 503 ") ||
                        strstr(line, " 504 ") || strstr(line, "status=502") || strstr(line, "status=500"));
        bool is_4xx  = (strstr(line, " 401 ") || strstr(line, " 403 ") || strstr(line, " 404 ") || strstr(line, " 429 "));
        bool is_auth = (strstr(line, "Failed password") || strstr(line, "Invalid user") ||
                        strstr(line, "authentication failure") || strstr(line, "Unauthorized"));
        bool is_oom  = (strstr(line, "Out of memory") || strstr(line, "OOM") || strstr(line, "Killed process"));

        if (is_err)  n_err++;
        if (is_warn) n_warn++;
        if (is_5xx)  n_5xx++;
        if (is_4xx)  n_4xx++;
        if (is_auth) n_auth_fail++;
        if (is_oom)  n_oom++;

        if (is_err || is_5xx || is_auth || is_oom) {
            char ip[32];
            if (extract_ipv4(line, ip)) {
                int found = -1;
                for (int i = 0; i < n_ips; i++) {
                    if (strcmp(ips[i].ip, ip) == 0) { found = i; break; }
                }
                if (found >= 0) ips[found].count++;
                else if (n_ips < 64) {
                    strcpy(ips[n_ips].ip, ip);
                    ips[n_ips].count = 1;
                    n_ips++;
                }
            }
            /* Strip leading YYYY-MM-DD HH:MM:SS timestamp to save ~18 digit-tokens per line */
            const char *msg = line;
            if (l > 20 && isdigit((unsigned char)msg[0]) && msg[4] == '-' && msg[10] == ' ' && msg[13] == ':') {
                msg += 20;
            }
            /* Deduplicate by first 24 chars of stripped message */
            bool dup = false;
            for (int s = 0; s < n_samples; s++) {
                if (strncmp(samples[s], msg, 24) == 0) { dup = true; break; }
            }
            if (!dup) {
                if (n_samples < 3) {
                    snprintf(samples[n_samples], sizeof(samples[n_samples]), "%.88s", msg);
                    sample_ln[n_samples] = total;
                    n_samples++;
                } else if (is_5xx || is_oom || strstr(msg, "CRITICAL") || strstr(msg, "exhausted")) {
                    snprintf(samples[2], sizeof(samples[2]), "%.88s", msg);
                    sample_ln[2] = total;
                }
            }
        }
    }
    fclose(f);

    /* Sort top IPs descending */
    for (int i = 0; i < n_ips; i++) {
        for (int j = i + 1; j < n_ips; j++) {
            if (ips[j].count > ips[i].count) {
                ip_hit_t tmp = ips[i]; ips[i] = ips[j]; ips[j] = tmp;
            }
        }
    }

    sb_t out;
    sb_init(&out, 512);
    char hdr[320];
    snprintf(hdr, sizeof(hdr),
             "{\"lines\":%d,\"errors\":%d,\"http_5xx\":%d,\"auth_fails\":%d,\"oom\":%d,\"top_ips\":[",
             total, n_err, n_5xx, n_auth_fail, n_oom);
    sb_append(&out, hdr);
    int top_k = n_ips < 2 ? n_ips : 2;
    for (int i = 0; i < top_k; i++) {
        char buf[80];
        snprintf(buf, sizeof(buf), "%s{\"ip\":\"%s\",\"hits\":%d}", i > 0 ? "," : "", ips[i].ip, ips[i].count);
        sb_append(&out, buf);
    }
    sb_append(&out, "],\"samples\":[");
    for (int i = 0; i < n_samples; i++) {
        char *esc = lfm3_json_escape(samples[i]);
        char lbuf[32];
        snprintf(lbuf, sizeof(lbuf), "%s{\"line\":%d,\"msg\":\"", i > 0 ? "," : "", sample_ln[i]);
        sb_append(&out, lbuf);
        sb_append(&out, esc);
        sb_append(&out, "\"}");
        free(esc);
    }
    sb_append(&out, "]}");
    return out.data;
}

/* Deterministic defensive static security scanner */
static void sec_scan_file(const char *path, sb_t *findings, int *n_find, int *n_files) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size > 512 * 1024) return;
    (*n_files)++;

    if ((st.st_mode & 0002) && *n_find < 20) {
        char *ep = lfm3_json_escape(path);
        sb_append(findings, (*n_find)++ > 0 ? ", " : "");
        sb_append(findings, "{\"file\":\""); sb_append(findings, ep);
        sb_append(findings, "\",\"line\":0,\"cwe\":\"CWE-732\",\"severity\":\"MEDIUM\",\"rule\":\"world_writable_file\",\"snippet\":\"chmod o-w recommended\"}");
        free(ep);
    }

    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[2048];
    int ln = 0;
    while (fgets(line, sizeof(line), f) && *n_find < 20) {
        ln++;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        const char *s = line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (s[0] == '#' || (s[0] == '/' && s[1] == '/')) continue;

        const char *cwe = NULL, *sev = NULL, *rule = NULL;
        if (strstr(s, "sk-live-") || strstr(s, "sk-proj-") || strstr(s, "AKIA") ||
            strstr(s, "BEGIN PRIVATE KEY") || strstr(s, "ghp_") ||
            ((strstr(s, "SECRET_KEY") || strstr(s, "API_KEY") || strstr(s, "DB_PASS") || strstr(s, "password")) &&
             (strstr(s, "= \"") || strstr(s, "=\"") || strstr(s, "= '") || strstr(s, "='")) &&
             !strstr(s, "os.environ") && !strstr(s, "getenv"))) {
            cwe = "CWE-798"; sev = "HIGH"; rule = "hardcoded_secret";
        } else if ((strstr(s, "SELECT ") || strstr(s, "DELETE ") || strstr(s, "UPDATE ") || strstr(s, "INSERT ")) &&
                   (strstr(s, "f\"") || strstr(s, "f'") || strstr(s, " + ") || strstr(s, ".format(") || strstr(s, "% ("))) {
            cwe = "CWE-89"; sev = "CRITICAL"; rule = "sql_injection_string_concat";
        } else if (strstr(s, "shell=True") || strstr(s, "os.system(") || strstr(s, "eval(") || strstr(s, "exec(")) {
            cwe = "CWE-78"; sev = "HIGH"; rule = "unsafe_command_or_eval";
        } else if (strstr(s, "hashlib.md5") || strstr(s, "hashlib.sha1") || strstr(s, "MD5(")) {
            cwe = "CWE-327"; sev = "MEDIUM"; rule = "weak_crypto_hash";
        } else if (strstr(s, "debug=True") || strstr(s, "verify=False")) {
            cwe = "CWE-489"; sev = "MEDIUM"; rule = "insecure_debug_or_tls_disabled";
        }

        if (cwe) {
            /* Use basename only -> cuts ~150 junk path tokens per audit on <=2B models! */
            const char *base = strrchr(path, '/');
            base = base ? (base + 1) : path;
            char *ep = lfm3_json_escape(base);
            char lbuf[32];
            snprintf(lbuf, sizeof(lbuf), "%d", ln);
            sb_append(findings, (*n_find)++ > 0 ? "," : "");
            sb_append(findings, "{\"file\":\""); sb_append(findings, ep);
            sb_append(findings, "\",\"line\":"); sb_append(findings, lbuf);
            sb_append(findings, ",\"cwe\":\""); sb_append(findings, cwe);
            sb_append(findings, "\",\"sev\":\""); sb_append(findings, sev);
            sb_append(findings, "\",\"rule\":\""); sb_append(findings, rule);
            sb_append(findings, "\"}");
            free(ep);
        }
    }
    fclose(f);
}

static void sec_scan_rec(const char *path, sb_t *findings, int *n_find, int *n_files, int depth) {
    if (depth > 4 || *n_find >= 20) return;
    struct stat st;
    if (stat(path, &st) != 0) return;
    if (S_ISREG(st.st_mode)) {
        sec_scan_file(path, findings, n_find, n_files);
        return;
    }
    if (!S_ISDIR(st.st_mode)) return;
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && *n_find < 20) {
        if (ent->d_name[0] == '.') continue;
        if (strcmp(ent->d_name, "build") == 0 || strcmp(ent->d_name, "node_modules") == 0) continue;
        char sub[1024];
        if (snprintf(sub, sizeof(sub), "%s/%s", path, ent->d_name) >= (int)sizeof(sub)) continue;
        sec_scan_rec(sub, findings, n_find, n_files, depth + 1);
    }
    closedir(d);
}

static char *tool_sec_audit(const lfm3_agent_cfg_t *cfg, const char *args) {
    char rel[512] = {0}, full[1024] = {0};
    static const char *path_keys[] = { "path", "file_path", "target", "dir", NULL };
    json_get_string_any(args, path_keys, rel, sizeof(rel));
    if (!resolve_path(cfg->work_dir, rel, full, sizeof(full))) {
        return strdup("{\"error\": \"path too long\"}");
    }
    sb_t findings; sb_init(&findings, 1024);
    int n_find = 0, n_files = 0;
    sec_scan_rec(full, &findings, &n_find, &n_files, 0);

    sb_t out; sb_init(&out, findings.len + 128);
    char hdr[128];
    snprintf(hdr, sizeof(hdr), "{\"files_scanned\": %d, \"finding_count\": %d, \"findings\": [", n_files, n_find);
    sb_append(&out, hdr);
    sb_append_n(&out, findings.data, findings.len);
    sb_append(&out, "]}");
    sb_free(&findings);
    return out.data;
}

static char *tool_sys_diag(const lfm3_agent_cfg_t *cfg, const char *args) {
    (void)args;
    long mem_total_kb = 0, mem_avail_kb = 0, swap_total_kb = 0, swap_free_kb = 0;
    FILE *fm = fopen("/proc/meminfo", "r");
    if (fm) {
        char buf[128];
        while (fgets(buf, sizeof(buf), fm)) {
            sscanf(buf, "MemTotal: %ld kB", &mem_total_kb);
            sscanf(buf, "MemAvailable: %ld kB", &mem_avail_kb);
            sscanf(buf, "SwapTotal: %ld kB", &swap_total_kb);
            sscanf(buf, "SwapFree: %ld kB", &swap_free_kb);
        }
        fclose(fm);
    }
    double load1 = 0, load5 = 0, load15 = 0;
    FILE *fl = fopen("/proc/loadavg", "r");
    if (fl) {
        if (fscanf(fl, "%lf %lf %lf", &load1, &load5, &load15) != 3) { load1 = load5 = load15 = 0; }
        fclose(fl);
    }
    double disk_free_gb = 0.0, disk_total_gb = 0.0;
    struct statvfs vfs;
    const char *wd = (cfg && cfg->work_dir && cfg->work_dir[0]) ? cfg->work_dir : ".";
    if (statvfs(wd, &vfs) == 0) {
        disk_total_gb = (double)vfs.f_blocks * (double)vfs.f_frsize / (1024.0 * 1024.0 * 1024.0);
        disk_free_gb  = (double)vfs.f_bavail * (double)vfs.f_frsize / (1024.0 * 1024.0 * 1024.0);
    }
    char out[384];
    snprintf(out, sizeof(out),
             "{\"mem_total_mb\": %ld, \"mem_avail_mb\": %ld, \"swap_used_mb\": %ld, "
             "\"load_avg\": [%.2f, %.2f, %.2f], \"disk_free_gb\": %.2f, \"disk_total_gb\": %.2f}",
             mem_total_kb / 1024, mem_avail_kb / 1024, (swap_total_kb - swap_free_kb) / 1024,
             load1, load5, load15, disk_free_gb, disk_total_gb);
    return strdup(out);
}

char *lfm3_execute_tool(const lfm3_agent_cfg_t *cfg, const char *name, const char *args_json) {
    if (!name) return strdup("{\"error\": \"null tool name\"}");
    if (strcmp(name, "read_file") == 0)   return tool_read_file(cfg, args_json);
    if (strcmp(name, "write_file") == 0)  return tool_write_file(cfg, args_json);
    if (strcmp(name, "edit_file") == 0)   return tool_edit_file(cfg, args_json);
    if (strcmp(name, "list_dir") == 0)    return tool_list_dir(cfg, args_json);
    if (strcmp(name, "grep_search") == 0) return tool_grep_search(cfg, args_json);
    if (strcmp(name, "log_triage") == 0)  return tool_log_triage(cfg, args_json);
    if (strcmp(name, "sec_audit") == 0)   return tool_sec_audit(cfg, args_json);
    if (strcmp(name, "sys_diag") == 0)    return tool_sys_diag(cfg, args_json);
    if (strcmp(name, "bash") == 0 || strcmp(name, "run_shell") == 0) return tool_bash(cfg, args_json);
    return strdup("{\"error\": \"unknown tool; available: read_file, write_file, edit_file, list_dir, grep_search, log_triage, sec_audit, sys_diag, bash\"}");
}

/* ==================== Tiny-Model Focused Presets (Qwen3 + LFM3 Native <tools> Format!) ==================== */

static const char *COMPACT_AGENT_SYS =
    "You are katsya, a concise local engineering agent. "
    "Answer general knowledge or math questions directly WITHOUT calling tools. "
    "Only call tools to inspect local files, logs, or system state.\n"
    "# Tools\n<tools>\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"description\":\"List directory\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read file lines\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"grep_search\",\"description\":\"Search text\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"}},\"required\":[\"pattern\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"log_triage\",\"description\":\"Analyze log file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"sec_audit\",\"description\":\"Static security scan\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"sys_diag\",\"description\":\"Host RAM/load/disk\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}\n"
    "</tools>\n"
    "To call a tool, output:\n<tool_call>\n{\"name\":\"<tool>\",\"arguments\":{...}}\n</tool_call>";

static const char *PRESET_TRIAGE_SYS =
    "You are katsya Incident Triage Agent. You MUST call log_triage before answering.\n"
    "# Tools\n<tools>\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"log_triage\",\"description\":\"Analyze log for errors, 5xx, auth fails, top IPs, and critical samples\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"sys_diag\",\"description\":\"Host RAM/load/disk\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}\n"
    "</tools>\n"
    "For each function call, return a json object within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n{\"name\":\"log_triage\",\"arguments\":{\"path\":\"<file>\"}}\n</tool_call>\n"
    "After receiving the tool response, DO NOT call more tools. Reply in 3-4 short plain bullets (<80 words, NO markdown tables) stating exact attacker IP, 502 root cause, and one immediate fix.";

static const char *PRESET_SEC_AUDIT_SYS =
    "You are katsya Defensive Security Auditor. You MUST call sec_audit before answering.\n"
    "# Tools\n<tools>\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"sec_audit\",\"description\":\"Static security scan returning exact file, line, CWE, severity, rule\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}\n"
    "</tools>\n"
    "For each function call, return a json object within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n{\"name\":\"sec_audit\",\"arguments\":{\"path\":\"<file>\"}}\n</tool_call>\n"
    "After receiving the tool response, DO NOT call more tools. Reply in plain short bullets (1 line per finding, NO markdown tables, <100 words) copying exact line numbers and CWE IDs verbatim with a 5-word fix each.";

static const char *PRESET_CODE_FIX_SYS =
    "You are katsya Code Inspection Agent.\n"
    "# Tools\n<tools>\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"description\":\"List directory\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read file lines\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}\n"
    "{\"type\":\"function\",\"function\":{\"name\":\"grep_search\",\"description\":\"Search text\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"}},\"required\":[\"pattern\"]}}}\n"
    "</tools>\n"
    "Call tools via <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. Cite exact file names and line numbers concisely.";

static const char *PRESET_EXTRACT_SYS =
    "You are a strict JSON extraction engine. Output ONLY one valid raw JSON object starting with { and ending with }. No markdown fences, no commentary.";

static const char *COMPACT_CHAT_SYS =
    "You are katsya, a concise and technically accurate local AI assistant.";

static const char *select_system_prompt(const lfm3_agent_cfg_t *cfg) {
    if (cfg->json_mode || (cfg->preset && strcmp(cfg->preset, "extract") == 0)) return PRESET_EXTRACT_SYS;
    if (cfg->no_tools) return COMPACT_CHAT_SYS;
    if (cfg->preset) {
        if (strcmp(cfg->preset, "triage") == 0)    return PRESET_TRIAGE_SYS;
        if (strcmp(cfg->preset, "sec-audit") == 0) return PRESET_SEC_AUDIT_SYS;
        if (strcmp(cfg->preset, "code-fix") == 0)  return PRESET_CODE_FIX_SYS;
    }
    return COMPACT_AGENT_SYS;
}

static uint64_t hash_call_sig(const char *name, const char *args) {
    uint64_t h = 14695981039346656037ULL;
    for (const char *p = name ? name : ""; *p; p++) { h ^= (uint8_t)*p; h *= 1099511628211ULL; }
    h ^= (uint8_t)':'; h *= 1099511628211ULL;
    for (const char *p = args ? args : ""; *p; p++) {
        if (isspace((unsigned char)*p)) continue;
        h ^= (uint8_t)*p; h *= 1099511628211ULL;
    }
    return h;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void log_session_entry(const char *path, const char *role, const char *content) {
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "a");
    if (!f) return;
    char *ec = lfm3_json_escape(content);
    fprintf(f, "{\"role\":\"%s\",\"content\":\"%s\"}\n", role, ec);
    free(ec);
    fclose(f);
}

static bool is_llama3_chat(const lfm3_tokenizer_t *tok) {
    return tok && tok->im_start_id < 0 && tok->eot_id >= 0;
}

static void sb_append_role_open(sb_t *sb, const lfm3_tokenizer_t *tok, const char *role) {
    if (is_llama3_chat(tok)) {
        sb_append(sb, "<|start_header_id|>");
        sb_append(sb, role);
        sb_append(sb, "<|end_header_id|>\n\n");
    } else {
        sb_append(sb, "<|im_start|>");
        sb_append(sb, role);
        sb_append(sb, "\n");
    }
}

static const char *chat_turn_end(const lfm3_tokenizer_t *tok) {
    return is_llama3_chat(tok) ? "<|eot_id|>" : "<|im_end|>\n";
}

static void init_system_prefix(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                               const lfm3_agent_cfg_t *cfg) {
    lfm3_ctx_reset(ctx, m);
    sb_t sys;
    sb_init(&sys, 1024);
    sb_append(&sys, lfm3_chat_bos(m, is_llama3_chat(tok)));
    sb_append_role_open(&sys, tok, "system");
    sb_append(&sys, select_system_prompt(cfg));
    sb_append(&sys, chat_turn_end(tok));

    int32_t ids[1024];
    int n = lfm3_tokenize(tok, sys.data, sys.len, ids, 1024, true);
    if (n > 0) {
        double t0 = now_sec();
        lfm3_forward_batch(ctx, m, ids, n, false);
        double dt = now_sec() - t0;
        fprintf(stderr, "[katsya] System prefix cached (%d tok in %.2fs, %.1f tok/s)\n",
                n, dt, dt > 0 ? n / dt : 0.0);
    }
    sb_free(&sys);
}

static char *generate_turn(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                           lfm3_sampler_t *sampler, const lfm3_agent_cfg_t *cfg,
                           const char *append_prompt, bool stream_stdout,
                           int *out_n_gen, double *out_tps) {
    int avail = ctx->max_ctx - ctx->pos - 16;
    if (avail <= 16) {
        fprintf(stderr, "[katsya] Context nearly full (%d/%d) — resetting session prefix.\n",
                ctx->pos, ctx->max_ctx);
        init_system_prefix(ctx, m, tok, cfg);
        avail = ctx->max_ctx - ctx->pos - 16;
    }

    int32_t *ids = (int32_t *)malloc((size_t)avail * sizeof(int32_t));
    if (!ids) return strdup("");
    int n_in = lfm3_tokenize(tok, append_prompt, strlen(append_prompt), ids, avail, true);
    if (n_in <= 0) { free(ids); return strdup(""); }

    float *logits = lfm3_forward_batch(ctx, m, ids, n_in, true);
    free(ids);
    if (!logits) return strdup("");

    int max_gen = cfg->max_tokens > 0 ? cfg->max_tokens : 512;
    int32_t *gen = (int32_t *)malloc((size_t)max_gen * sizeof(int32_t));
    if (!gen) return strdup("");
    int n_gen = 0;

    sb_t out;
    sb_init(&out, 512);
    bool in_think = cfg->enable_thinking;
    size_t answer_start = 0;

    double t0 = now_sec();
    for (int step = 0; step < max_gen && ctx->pos < ctx->max_ctx - 1; step++) {
        int32_t next = lfm3_sample(sampler, logits, m->h.n_vocab, gen, n_gen);
        if (next == tok->eos_id || next == tok->im_end_id || next == tok->eot_id) break;

        gen[n_gen++] = next;
        size_t plen = 0;
        const char *piece = lfm3_token_to_bytes(tok, next, &plen);
        sb_append_n(&out, piece, plen);

        if (next == tok->think_end_id) {
            in_think = false;
            answer_start = out.len;
            if (stream_stdout && cfg->show_thinking) fprintf(stderr, "\n[thinking done]\n");
        } else if (stream_stdout) {
            if (!in_think) {
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);
            } else if (cfg->show_thinking) {
                fwrite(piece, 1, plen, stderr);
                fflush(stderr);
            }
        }

        /* Only stop on </tool_call> emitted AFTER </think> (never inside reasoning text!) */
        if (!cfg->no_tools && !in_think && out.data && answer_start <= out.len &&
            strstr(out.data + answer_start, "</tool_call>") != NULL) {
            break;
        }

        logits = lfm3_forward_token(ctx, m, next, true);
        if (!logits) break;
    }
    double dt = now_sec() - t0;
    if (out_n_gen) *out_n_gen = n_gen;
    if (out_tps)   *out_tps   = (dt > 0.0 && n_gen > 0) ? ((double)n_gen / dt) : 0.0;

    const char *tend = chat_turn_end(tok);
    int32_t end_ids[8];
    int n_end = lfm3_tokenize(tok, tend, strlen(tend), end_ids, 8, true);
    if (n_end > 0 && ctx->pos + n_end < ctx->max_ctx) {
        lfm3_forward_batch(ctx, m, end_ids, n_end, false);
    }

    free(gen);
    return out.data ? out.data : strdup("");
}

static void run_user_message(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                             lfm3_sampler_t *sampler, const lfm3_agent_cfg_t *cfg,
                             const char *user_msg) {
    log_session_entry(cfg->session_log, "user", user_msg);

    sb_t turn;
    sb_init(&turn, strlen(user_msg) + 128);
    sb_append_role_open(&turn, tok, "user");
    sb_append(&turn, user_msg);
    sb_append(&turn, chat_turn_end(tok));
    sb_append_role_open(&turn, tok, "assistant");
    sb_append(&turn, lfm3_chat_think_prefix(m, cfg->enable_thinking));

    int max_steps = (cfg->no_tools || cfg->json_mode) ? 1 : (cfg->max_steps > 0 ? cfg->max_steps : 6);
    uint64_t seen_calls[16];
    int n_seen = 0;

    if (cfg->json_mode) {
        /* Strict JSON mode: generate, validate, and auto-retry once if malformed */
        for (int attempt = 0; attempt < 2; attempt++) {
            int n_gen = 0; double tps = 0.0;
            char *reply = generate_turn(ctx, m, tok, sampler, cfg, turn.data, false, &n_gen, &tps);
            fprintf(stderr, "[json attempt %d | %d tok | %.2f tok/s | ctx %d/%d]\n",
                    attempt + 1, n_gen, tps, ctx->pos, ctx->max_ctx);
            char *valid = lfm3_extract_valid_json(reply);
            if (valid) {
                printf("%s\n", valid);
                log_session_entry(cfg->session_log, "assistant", valid);
                free(valid);
                free(reply);
                sb_free(&turn);
                return;
            }
            if (attempt == 1) {
                printf("%s\n", reply);
                log_session_entry(cfg->session_log, "assistant", reply);
                free(reply);
                break;
            }
            fprintf(stderr, "[katsya] Invalid JSON detected — triggering self-repair retry.\n");
            free(reply);
            sb_free(&turn);
            sb_init(&turn, 256);
            sb_append_role_open(&turn, tok, "user");
            sb_append(&turn, "Your previous output was not valid JSON. Return ONLY a single valid JSON object starting with { and ending with }. No prose or markdown.");
            sb_append(&turn, chat_turn_end(tok));
            sb_append_role_open(&turn, tok, "assistant");
            sb_append(&turn, lfm3_chat_think_prefix(m, false));
        }
        sb_free(&turn);
        return;
    }

    for (int step = 0; step < max_steps; step++) {
        int n_gen = 0;
        double tps = 0.0;
        char *reply = generate_turn(ctx, m, tok, sampler, cfg, turn.data, true, &n_gen, &tps);
        printf("\n");
        fprintf(stderr, "[step %d | %d tok | %.2f tok/s | ctx %d/%d]\n",
                step + 1, n_gen, tps, ctx->pos, ctx->max_ctx);
        log_session_entry(cfg->session_log, "assistant", reply);

        lfm3_tool_call_t calls[4];
        int n_calls = cfg->no_tools ? 0 : lfm3_parse_tool_calls(reply, calls, 4);
        free(reply);
        if (n_calls == 0) break;

        sb_free(&turn);
        sb_init(&turn, 1024);
        /* LFM3 uses role 'tool'; Qwen3 / Qwen2.5 / Llama-3.2 expect tool responses under role 'user' */
        sb_append_role_open(&turn, tok, (m->h.arch == LFM3_ARCH_LFM3) ? "tool" : "user");
        for (int c = 0; c < n_calls; c++) {
            uint64_t sig = hash_call_sig(calls[c].name, calls[c].arguments_json);
            bool is_dup = false;
            for (int k = 0; k < n_seen; k++) {
                if (seen_calls[k] == sig) { is_dup = true; break; }
            }
            char *res = NULL;
            if (is_dup) {
                fprintf(stderr, "[loop-breaker] Blocked duplicate call: %s(%s)\n",
                        calls[c].name, calls[c].arguments_json);
                res = strdup("{\"warning\": \"duplicate_call_blocked\", \"instruction\": \"You already ran this exact tool call. Use the prior result and write your final concise answer now.\"}");
            } else {
                if (n_seen < 16) seen_calls[n_seen++] = sig;
                fprintf(stderr, "[tool] %s(%s)\n", calls[c].name, calls[c].arguments_json);
                res = lfm3_execute_tool(cfg, calls[c].name, calls[c].arguments_json);
            }
            if (!res) res = strdup("{\"error\": \"oom\"}");
            if (res) {
                fprintf(stderr, "[tool_result] %.240s%s\n", res, strlen(res) > 240 ? "..." : "");
                log_session_entry(cfg->session_log, "tool", res);
                sb_append(&turn, "<tool_response>\n");
                sb_append(&turn, res);
                sb_append(&turn, "\n</tool_response>\n");
                free(res);
            }
        }
        lfm3_tool_calls_free(calls, n_calls);
        sb_append(&turn, chat_turn_end(tok));
        sb_append_role_open(&turn, tok, "assistant");
        sb_append(&turn, lfm3_chat_think_prefix(m, cfg->enable_thinking));
    }
    sb_free(&turn);
}

int lfm3_agent_run(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                   lfm3_sampler_t *sampler, const lfm3_agent_cfg_t *cfg,
                   const char *one_shot_prompt) {
    init_system_prefix(ctx, m, tok, cfg);

    if (one_shot_prompt) {
        run_user_message(ctx, m, tok, sampler, cfg, one_shot_prompt);
        return 0;
    }

    fprintf(stderr, "katsya interactive %s (commands: /clear, /stats, /exit)\n",
            cfg->no_tools ? "chat" : "agent");
    char line[4096];
    for (;;) {
        printf("\n> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
        if (strcmp(line, "/clear") == 0) {
            init_system_prefix(ctx, m, tok, cfg);
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            fprintf(stderr, "ctx: %d/%d tokens | state heap: %.2f MB | threads: %d | SIMD: %s\n",
                    ctx->pos, ctx->max_ctx, (double)ctx->state_bytes / (1024.0 * 1024.0),
                    ctx->n_threads, lfm3_simd_info());
            continue;
        }
        run_user_message(ctx, m, tok, sampler, cfg, line);
    }
    return 0;
}
