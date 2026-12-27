#ifndef LFM3_AGENT_H
#define LFM3_AGENT_H

#include <stdbool.h>
#include <stddef.h>
#include "lfm3_model.h"
#include "lfm3_tokenizer.h"
#include "lfm3_sampler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char *name;
    char *arguments_json; /* Normalized JSON object string */
} lfm3_tool_call_t;

typedef struct {
    const char *work_dir;
    const char *preset;         /* "general", "triage", "sec-audit", "code-fix", "extract" */
    bool        safe_mode;      /* Confirm before bash / write / edit */
    bool        readonly_mode;  /* Hard-block write_file, edit_file, bash */
    bool        no_tools;       /* Disable tool execution (pure chat / extract) */
    bool        json_mode;      /* Validate & auto-repair/retry final JSON output */
    bool        enable_thinking;/* Allow <think> reasoning block */
    bool        show_thinking;  /* Print <think> content to stderr/stdout */
    int         max_steps;      /* Max tool-call loop turns per user message */
    int         max_tokens;     /* Max generated tokens per turn */
    int         bash_timeout_s; /* Command execution timeout in seconds */
    const char *session_log;    /* Optional JSONL session transcript file */
} lfm3_agent_cfg_t;

/* Validate & extract clean balanced JSON object from raw model output (strips prose/fences).
 * Returns heap-allocated JSON object string if valid, or NULL if invalid. */
char *lfm3_extract_valid_json(const char *raw);

/* Parse either XML-JSON (<tool_call>{"name":...}</tool_call>) or
 * LFM3 native XML-tag (<tool_call><function=name><parameter=k>v</parameter></function></tool_call>).
 * Returns number of tool calls parsed (up to max_calls). Caller frees via lfm3_tool_calls_free. */
int  lfm3_parse_tool_calls(const char *text, lfm3_tool_call_t *out_calls, int max_calls);
void lfm3_tool_calls_free(lfm3_tool_call_t *calls, int n_calls);

/* Execute a single built-in tool. Returns heap-allocated JSON result string (caller must free). */
char *lfm3_execute_tool(const lfm3_agent_cfg_t *cfg, const char *name, const char *args_json);

/* Run agentic harness: if one_shot_prompt != NULL, runs once and exits; otherwise interactive REPL. */
int lfm3_agent_run(lfm3_ctx_t *ctx, const lfm3_model_t *m, const lfm3_tokenizer_t *tok,
                   lfm3_sampler_t *sampler, const lfm3_agent_cfg_t *cfg,
                   const char *one_shot_prompt);

/* Minimal JSON string helpers used by both agent and HTTP server */
char *lfm3_json_escape(const char *s);
bool  lfm3_json_get_string(const char *json, const char *key, char *out, size_t out_cap);
bool  lfm3_json_get_int(const char *json, const char *key, int *out);
bool  lfm3_json_get_float(const char *json, const char *key, float *out);
bool  lfm3_json_get_bool(const char *json, const char *key, bool *out);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_AGENT_H */
