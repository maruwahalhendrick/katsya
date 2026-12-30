#ifndef LFM3_JSON_H
#define LFM3_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==================== Overflow-Checked Dynamic String Builder ==================== */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} katsya_sb_t;

void katsya_sb_init(katsya_sb_t *sb, size_t init_cap);
bool katsya_sb_reserve(katsya_sb_t *sb, size_t extra);
void katsya_sb_append_n(katsya_sb_t *sb, const char *s, size_t n);
void katsya_sb_append(katsya_sb_t *sb, const char *s);
void katsya_sb_append_ch(katsya_sb_t *sb, char c);
void katsya_sb_append_utf8(katsya_sb_t *sb, uint32_t cp);
void katsya_sb_free(katsya_sb_t *sb);

/* ==================== Depth-Aware JSON Helpers ==================== */

const char *lfm3_json_skip_str(const char *p);
const char *lfm3_json_skip_val(const char *p);
const char *lfm3_json_find_key(const char *json, const char *key);
char       *lfm3_json_decode_str(const char *v);

char *lfm3_json_escape(const char *s);
bool  lfm3_json_get_string(const char *json, const char *key, char *out, size_t out_cap);
bool  lfm3_json_get_int(const char *json, const char *key, int *out);
bool  lfm3_json_get_float(const char *json, const char *key, float *out);
bool  lfm3_json_get_bool(const char *json, const char *key, bool *out);

/* Validate & extract clean balanced JSON object from raw model output */
char *lfm3_extract_valid_json(const char *raw);

/* ==================== Tool-Call Wire Parser ==================== */

typedef struct {
    char *name;
    char *arguments_json; /* Normalized JSON object string */
} lfm3_tool_call_t;

int  lfm3_parse_tool_calls(const char *text, lfm3_tool_call_t *out_calls, int max_calls);
void lfm3_tool_calls_free(lfm3_tool_call_t *calls, int n_calls);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_JSON_H */
