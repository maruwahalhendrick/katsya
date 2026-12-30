#include "lfm3_json.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ==================== Overflow-Checked Dynamic String Builder ==================== */

void katsya_sb_init(katsya_sb_t *sb, size_t init_cap) {
    sb->cap  = init_cap > 64 ? init_cap : 64;
    sb->data = (char *)malloc(sb->cap);
    sb->len  = 0;
    sb->oom  = (sb->data == NULL);
    if (sb->data) sb->data[0] = '\0';
}

bool katsya_sb_reserve(katsya_sb_t *sb, size_t extra) {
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

void katsya_sb_append_n(katsya_sb_t *sb, const char *s, size_t n) {
    if (!s || n == 0 || !katsya_sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

void katsya_sb_append(katsya_sb_t *sb, const char *s) {
    if (s) katsya_sb_append_n(sb, s, strlen(s));
}

void katsya_sb_append_ch(katsya_sb_t *sb, char c) {
    if (!katsya_sb_reserve(sb, 1)) return;
    sb->data[sb->len++] = c;
    sb->data[sb->len]   = '\0';
}

void katsya_sb_append_utf8(katsya_sb_t *sb, uint32_t cp) {
    if (cp < 0x80) {
        katsya_sb_append_ch(sb, (char)cp);
    } else if (cp < 0x800) {
        katsya_sb_append_ch(sb, (char)(0xC0 | (cp >> 6)));
        katsya_sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        katsya_sb_append_ch(sb, (char)(0xE0 | (cp >> 12)));
        katsya_sb_append_ch(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        katsya_sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    } else {
        katsya_sb_append_ch(sb, (char)(0xF0 | (cp >> 18)));
        katsya_sb_append_ch(sb, (char)(0x80 | ((cp >> 12) & 0x3F)));
        katsya_sb_append_ch(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        katsya_sb_append_ch(sb, (char)(0x80 | (cp & 0x3F)));
    }
}

void katsya_sb_free(katsya_sb_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
    sb->oom = false;
}

/* ==================== Depth-Aware JSON Helpers ==================== */

char *lfm3_json_escape(const char *s) {
    if (!s) return strdup("");
    katsya_sb_t sb;
    katsya_sb_init(&sb, strlen(s) + 32);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  katsya_sb_append(&sb, "\\\""); break;
            case '\\': katsya_sb_append(&sb, "\\\\"); break;
            case '\b': katsya_sb_append(&sb, "\\b");  break;
            case '\f': katsya_sb_append(&sb, "\\f");  break;
            case '\n': katsya_sb_append(&sb, "\\n");  break;
            case '\r': katsya_sb_append(&sb, "\\r");  break;
            case '\t': katsya_sb_append(&sb, "\\t");  break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", *p);
                    katsya_sb_append(&sb, buf);
                } else {
                    katsya_sb_append_ch(&sb, (char)*p);
                }
        }
    }
    return sb.data ? sb.data : strdup("");
}

const char *lfm3_json_skip_str(const char *p) {
    if (!p || *p != '"') return p;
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

const char *lfm3_json_skip_val(const char *p) {
    if (!p) return NULL;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '"') return lfm3_json_skip_str(p);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (*p) {
            if (*p == '"') { p = lfm3_json_skip_str(p); continue; }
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

const char *lfm3_json_find_key(const char *json, const char *key) {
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
        const char *after_key = lfm3_json_skip_str(p);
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
        p = lfm3_json_skip_val(p);
    }
    return NULL;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

char *lfm3_json_decode_str(const char *v) {
    if (!v || *v != '"') return NULL;
    v++;
    katsya_sb_t sb;
    katsya_sb_init(&sb, 128);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            switch (*v) {
                case 'n':  katsya_sb_append_ch(&sb, '\n'); v++; break;
                case 'r':  katsya_sb_append_ch(&sb, '\r'); v++; break;
                case 't':  katsya_sb_append_ch(&sb, '\t'); v++; break;
                case 'b':  katsya_sb_append_ch(&sb, '\b'); v++; break;
                case 'f':  katsya_sb_append_ch(&sb, '\f'); v++; break;
                case '"':  katsya_sb_append_ch(&sb, '"');  v++; break;
                case '\\': katsya_sb_append_ch(&sb, '\\'); v++; break;
                case '/':  katsya_sb_append_ch(&sb, '/');  v++; break;
                case 'u': {
                    int h0 = v[1] ? hex_val(v[1]) : -1;
                    int h1 = (h0 >= 0 && v[2]) ? hex_val(v[2]) : -1;
                    int h2 = (h1 >= 0 && v[3]) ? hex_val(v[3]) : -1;
                    int h3 = (h2 >= 0 && v[4]) ? hex_val(v[4]) : -1;
                    if (h3 >= 0) {
                        uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        v += 5;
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
                        katsya_sb_append_utf8(&sb, cp);
                    } else {
                        katsya_sb_append_ch(&sb, *v++);
                    }
                    break;
                }
                default:
                    katsya_sb_append_ch(&sb, *v++);
                    break;
            }
        } else {
            katsya_sb_append_ch(&sb, *v++);
        }
    }
    if (*v != '"') { katsya_sb_free(&sb); return NULL; }
    return sb.data;
}

bool lfm3_json_get_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return false;
    const char *v = lfm3_json_find_key(json, key);
    char *s = lfm3_json_decode_str(v);
    if (!s) return false;
    snprintf(out, out_cap, "%s", s);
    free(s);
    return true;
}

bool lfm3_json_get_int(const char *json, const char *key, int *out) {
    const char *v = lfm3_json_find_key(json, key);
    if (!v) return false;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    if (end == v) return false;
    *out = (int)val;
    return true;
}

bool lfm3_json_get_float(const char *json, const char *key, float *out) {
    const char *v = lfm3_json_find_key(json, key);
    if (!v) return false;
    char *end = NULL;
    float val = strtof(v, &end);
    if (end == v) return false;
    *out = val;
    return true;
}

bool lfm3_json_get_bool(const char *json, const char *key, bool *out) {
    const char *v = lfm3_json_find_key(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { *out = true;  return true; }
    if (strncmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

/* ==================== Strict JSON Validator & Tool-Call Parser ==================== */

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
        return NULL;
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

static char *extract_json_object(const char *p) {
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '"') {
        char *unwrapped = lfm3_json_decode_str(p);
        if (!unwrapped) return NULL;
        const char *u = unwrapped;
        while (*u && isspace((unsigned char)*u)) u++;
        if (*u == '{') return unwrapped;
        free(unwrapped);
        return NULL;
    }
    if (*p != '{') return NULL;
    const char *end = lfm3_json_skip_val(p);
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
    size_t slen = strlen(s);
    if ((s[0] == '{' && s[slen - 1] == '}') || (s[0] == '[' && s[slen - 1] == ']')) {
        const char *end = lfm3_json_skip_val(s);
        while (*end && isspace((unsigned char)*end)) end++;
        if (*end == '\0') return true;
    }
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

static const char *skip_md_fence(const char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    if (strncmp(s, "```", 3) == 0) {
        s += 3;
        while (*s && *s != '\n' && *s != '{' && *s != '<') s++;
        while (*s && isspace((unsigned char)*s)) s++;
    }
    return s;
}

int lfm3_parse_tool_calls(const char *text, lfm3_tool_call_t *out_calls, int max_calls) {
    if (!text || max_calls <= 0) return 0;
    int count = 0;
    const char *p = text;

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
                const char *av = lfm3_json_find_key(s, "arguments");
                if (!av) av = lfm3_json_find_key(s, "parameters");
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

                        katsya_sb_t args_sb;
                        katsya_sb_init(&args_sb, 256);
                        katsya_sb_append_ch(&args_sb, '{');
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
                            if (!first) katsya_sb_append(&args_sb, ", ");
                            first = false;
                            katsya_sb_append_ch(&args_sb, '"');
                            katsya_sb_append(&args_sb, ek);
                            katsya_sb_append(&args_sb, "\": ");
                            if (is_json_literal(raw_val)) {
                                katsya_sb_append(&args_sb, raw_val);
                            } else {
                                char *ev = lfm3_json_escape(raw_val);
                                katsya_sb_append_ch(&args_sb, '"');
                                katsya_sb_append(&args_sb, ev);
                                katsya_sb_append_ch(&args_sb, '"');
                                free(ev);
                            }

                            free(ek); free(raw_val); free(pk);
                            pp = val_e + 12;
                        }
                        katsya_sb_append_ch(&args_sb, '}');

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

    if (count == 0) {
        const char *q = scan_start;
        while ((q = strchr(q, '{')) != NULL && count < max_calls) {
            const char *end = lfm3_json_skip_val(q);
            if (end > q && *(end - 1) == '}') {
                size_t olen = (size_t)(end - q);
                char *obj = (char *)malloc(olen + 1);
                if (obj) {
                    memcpy(obj, q, olen);
                    obj[olen] = '\0';
                    char name[128] = {0};
                    if (lfm3_json_get_string(obj, "name", name, sizeof(name)) && is_known_tool_name(name)) {
                        const char *av = lfm3_json_find_key(obj, "arguments");
                        if (!av) av = lfm3_json_find_key(obj, "parameters");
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
