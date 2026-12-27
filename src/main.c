#include "lfm3_gguf.h"
#include "lfm3_quant.h"
#include "lfm3_tokenizer.h"
#include "lfm3_model.h"
#include "lfm3_sampler.h"
#include "lfm3_agent.h"
#include "lfm3_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double get_peak_rss_mb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
}

static void print_usage(void) {
    fprintf(stderr,
        "katsya - Ultra-Lightweight Pure-C11 Tiny-Model (LFM3/Qwen3/Qwen2.5/Llama-3.2) Engine & Harness\n"
        "SIMD: %s\n\n"
        "Usage:\n"
        "  katsya inspect -m <model.gguf>\n"
        "  katsya run     -m <model.gguf> -p <prompt> [options]\n"
        "  katsya chat    -m <model.gguf> [options]\n"
        "  katsya agent   -m <model.gguf> [--safe] [--print <prompt>] [options]\n"
        "  katsya serve   -m <model.gguf> [--host 127.0.0.1] [--port 8081] [--api-key <key>]\n"
        "  katsya bench   -m <model.gguf> [-t <threads>] [-p <pp_len>] [-n <tg_len>]\n\n"
        "Common Options:\n"
        "  -m <path>          Path to GGUF model (LFM3 / Qwen3 / Qwen2.5 / Llama-3.2)\n"
        "  -t <int>           Worker threads (default: 2 — optimal for 2-core Sandy Bridge)\n"
        "  -c <int>           Context length (default: 2048)\n"
        "  -n <int>           Max tokens to generate (default: 256)\n"
        "  --temp <float>     Sampling temperature (0 = greedy, default: 0.1)\n"
        "  --top-k <int>      Top-K sampling (default: 40)\n"
        "  --top-p <float>    Top-P nucleus sampling (default: 0.95)\n"
        "  --repeat <float>   Repetition penalty (default: 1.1)\n"
        "  --seed <u64>       RNG seed (default: 42)\n"
        "  --think            Enable <think> reasoning mode\n"
        "  --show-think       Display <think> tokens on stderr\n"
        "  --kv-q8            Use Q8_0 quantized KV cache (~47%% less RAM; auto-ON for Qwen3)\n"
        "  --kv-f16           Force FP16 KV cache\n"
        "  --raw              Do not wrap prompt in ChatML (for `run`)\n"
        "  --safe             Ask confirmation before bash/write_file (for `agent`)\n"
        "  --readonly         Hard-block write_file, edit_file, bash (safe audit mode)\n"
        "  --preset <name>    Tiny-model preset: general|triage|sec-audit|code-fix|extract\n"
        "  --json             Enforce valid JSON output with auto-repair/retry\n"
        "  --workdir <dir>    Working directory for agent tools (default: .)\n"
        "  --session <path>   Append JSONL transcript to file (for `agent`)\n",
        lfm3_simd_info());
}

static int cmd_inspect(const char *model_path) {
    double t0 = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    double dt = (now_sec() - t0) * 1000.0;

    int n_conv = 0, n_swa = 0, n_full = 0;
    for (int i = 0; i < m.h.n_layer; i++) {
        if (m.h.is_recr[i]) n_conv++;
        else if (m.h.is_swa[i]) n_swa++;
        else n_full++;
    }
    printf("File        : %s (%.2f MB)\n", model_path, (double)g.file_size / (1024.0 * 1024.0));
    printf("Open+Load   : %.2f ms (zero-copy mmap)\n", dt);
    printf("GGUF        : v%u | %llu tensors | %llu metadata keys\n",
           g.version, (unsigned long long)g.n_tensors, (unsigned long long)g.n_kv);
    printf("Arch        : %s (%d layers: %d ShortConv L=%d, %d SWA W=%d, %d FullAttn)\n",
           lfm3_arch_name(m.h.arch), m.h.n_layer, n_conv, m.h.l_cache, n_swa, m.h.sliding_window, n_full);
    printf("Dimensions  : embd=%d, ff=%d, heads=%d (kv=%d, hd=%d), vocab=%d\n",
           m.h.n_embd, m.h.n_ff, m.h.n_head, m.h.n_head_kv_default, m.h.head_dim, m.h.n_vocab);
    printf("RoPE        : full=%.0f (partial=%s), swa=%.0f\n",
           m.h.rope_freq_base, m.rope_freqs ? "yes" : "no", m.h.rope_freq_base_swa);
    printf("Weights     : embd=%s (tied=%s), blk0.ffn_gate=%s, blk0.ffn_down=%s\n",
           ggml_type_name(m.tok_embd.type),
           (m.output_weight.data == m.tok_embd.data) ? "yes" : "no",
           ggml_type_name(m.layers[0].ffn_gate.type),
           ggml_type_name(m.layers[0].ffn_down.type));
    printf("SIMD Engine : %s\n", lfm3_simd_info());
    gguf_close(&g);
    return 0;
}

static int cmd_bench(const char *model_path, int n_threads, int ctx_len, int pp_len, int tg_len, int kv_q8_mode) {
    double t_load0 = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
    lfm3_ctx_t ctx;
    if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) { gguf_close(&g); return 1; }
    double load_ms = (now_sec() - t_load0) * 1000.0;

    int32_t *prompt = (int32_t *)malloc((size_t)pp_len * sizeof(int32_t));
    for (int i = 0; i < pp_len; i++) prompt[i] = 597 + (i % 1000);

    lfm3_ctx_reset(&ctx, &m);
    double t_pp0 = now_sec();
    float *logits = lfm3_forward_batch(&ctx, &m, prompt, pp_len, true);
    double t_pp = now_sec() - t_pp0;

    lfm3_sampler_t sampler;
    lfm3_sampler_init(&sampler, 0.0f, 0, 1.0f, 0.0f, 1.0f, 42);

    double t_tg0 = now_sec();
    int32_t tok = lfm3_sample(&sampler, logits, m.h.n_vocab, NULL, 0);
    for (int i = 1; i < tg_len; i++) {
        logits = lfm3_forward_token(&ctx, &m, tok, true);
        tok = lfm3_sample(&sampler, logits, m.h.n_vocab, NULL, 0);
    }
    double t_tg = now_sec() - t_tg0;

    printf("| engine | arch | kv | threads | ctx | load_ms | state_MB | peak_RSS_MB | pp%d (t/s) | tg%d (t/s) |\n",
           pp_len, tg_len);
    printf("| ------ | ---- | -- | ------: | --: | ------: | -------: | ----------: | ---------: | ---------: |\n");
    printf("| katsya | %s | %s | %7d | %3d | %7.1f | %8.2f | %11.1f | %10.2f | %10.2f |\n",
           lfm3_arch_short(m.h.arch),
           ctx.kv_q8 ? "q8_0" : "f16",
           n_threads, ctx_len, load_ms, (double)ctx.state_bytes / (1024.0 * 1024.0),
           get_peak_rss_mb(), (double)pp_len / t_pp, (double)tg_len / t_tg);

    free(prompt);
    lfm3_ctx_free(&ctx);
    gguf_close(&g);
    return 0;
}

static int cmd_run(const char *model_path, int n_threads, int ctx_len, const char *prompt,
                   int max_tokens, float temp, int top_k, float top_p, float repeat_pen,
                   uint64_t seed, bool raw, bool enable_thinking, int kv_q8_mode) {
    double t0 = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    lfm3_tokenizer_t tok;
    if (lfm3_tokenizer_init(&tok, &g) != 0) { gguf_close(&g); return 1; }
    bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
    lfm3_ctx_t ctx;
    if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) { lfm3_tokenizer_free(&tok); gguf_close(&g); return 1; }
    double load_ms = (now_sec() - t0) * 1000.0;

    char *full_prompt = NULL;
    if (raw) {
        full_prompt = strdup(prompt);
    } else {
        bool llama3_fmt = (tok.im_start_id < 0 && tok.eot_id >= 0);
        size_t cap = strlen(prompt) + 256;
        full_prompt = (char *)malloc(cap);
        if (llama3_fmt) {
            snprintf(full_prompt, cap,
                     "%s<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                     lfm3_chat_bos(&m, true), prompt);
        } else {
            snprintf(full_prompt, cap,
                     "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                     lfm3_chat_bos(&m, false), prompt, lfm3_chat_think_prefix(&m, enable_thinking));
        }
    }

    int32_t *ids = (int32_t *)malloc((size_t)ctx_len * sizeof(int32_t));
    int n_in = lfm3_tokenize(&tok, full_prompt, strlen(full_prompt), ids, ctx_len - 4, true);
    free(full_prompt);

    double t_pp0 = now_sec();
    float *logits = lfm3_forward_batch(&ctx, &m, ids, n_in, true);
    double t_pp = now_sec() - t_pp0;

    lfm3_sampler_t sampler;
    lfm3_sampler_init(&sampler, temp, top_k, top_p, 0.0f, repeat_pen, seed);

    int32_t *gen = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    int n_gen = 0;

    double t_tg0 = now_sec();
    for (int i = 0; i < max_tokens && ctx.pos < ctx.max_ctx - 1; i++) {
        int32_t next = lfm3_sample(&sampler, logits, m.h.n_vocab, gen, n_gen);
        if (next == tok.eos_id || next == tok.im_end_id || next == tok.eot_id) break;
        gen[n_gen++] = next;
        size_t plen = 0;
        const char *piece = lfm3_token_to_bytes(&tok, next, &plen);
        fwrite(piece, 1, plen, stdout);
        fflush(stdout);
        logits = lfm3_forward_token(&ctx, &m, next, true);
        if (!logits) break;
    }
    double t_tg = now_sec() - t_tg0;
    printf("\n");
    fprintf(stderr, "\n[katsya] load=%.1fms | pp=%d tok (%.2f t/s) | tg=%d tok (%.2f t/s) | state=%.1fMB | peak_RSS=%.1fMB\n",
            load_ms, n_in, t_pp > 0 ? n_in / t_pp : 0.0,
            n_gen, t_tg > 0 ? n_gen / t_tg : 0.0,
            (double)ctx.state_bytes / (1024.0 * 1024.0), get_peak_rss_mb());

    free(gen);
    free(ids);
    lfm3_ctx_free(&ctx);
    lfm3_tokenizer_free(&tok);
    gguf_close(&g);
    return 0;
}

int main(int argc, char **argv) {
    lfm3_quant_init();
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "-h") == 0 || strcmp(cmd, "--help") == 0) {
        print_usage();
        return 0;
    }
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *host = "127.0.0.1";
    const char *api_key = NULL;
    const char *model_name = "lfm3-1.7b";
    const char *workdir = ".";
    const char *preset  = "general";
    const char *session_log = NULL;
    int   n_threads = 2;
    int   ctx_len = 2048;
    int   max_tokens = 256;
    int   pp_len = 128;
    int   tg_len = 64;
    int   port = 8081;
    int   top_k = 40;
    float temp = 0.1f;
    float top_p = 0.95f;
    float repeat_pen = 1.1f;
    uint64_t seed = 42;
    bool  raw = false;
    bool  enable_thinking = false;
    bool  show_thinking = false;
    bool  safe_mode = false;
    bool  readonly_mode = false;
    bool  json_mode = false;
    int   kv_q8_mode = -1; /* -1=auto (ON for Qwen3, OFF for LFM3), 0=f16, 1=q8_0 */

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0 || strcmp(argv[i], "--print") == 0) && i + 1 < argc) {
            if (strcmp(cmd, "bench") == 0) pp_len = atoi(argv[++i]);
            else prompt = argv[++i];
        }
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            max_tokens = v;
            tg_len = v;
        }
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat_pen = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--workdir") == 0 && i + 1 < argc) workdir = argv[++i];
        else if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset = argv[++i];
        else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) session_log = argv[++i];
        else if (strcmp(argv[i], "--raw") == 0) raw = true;
        else if (strcmp(argv[i], "--think") == 0) enable_thinking = true;
        else if (strcmp(argv[i], "--show-think") == 0) { enable_thinking = true; show_thinking = true; }
        else if (strcmp(argv[i], "--kv-q8") == 0) kv_q8_mode = 1;
        else if (strcmp(argv[i], "--kv-f16") == 0) kv_q8_mode = 0;
        else if (strcmp(argv[i], "--safe") == 0) safe_mode = true;
        else if (strcmp(argv[i], "--readonly") == 0) readonly_mode = true;
        else if (strcmp(argv[i], "--json") == 0) json_mode = true;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(); return 0; }
    }

    if (!model_path) {
        fprintf(stderr, "Error: -m <model.gguf> is required.\n\n");
        print_usage();
        return 1;
    }

    if (strcmp(cmd, "inspect") == 0) {
        return cmd_inspect(model_path);
    }
    if (strcmp(cmd, "bench") == 0) {
        return cmd_bench(model_path, n_threads, ctx_len, pp_len, tg_len, kv_q8_mode);
    }
    if (strcmp(cmd, "run") == 0) {
        if (!prompt) { fprintf(stderr, "Error: -p <prompt> is required for 'run'.\n"); return 1; }
        return cmd_run(model_path, n_threads, ctx_len, prompt, max_tokens, temp, top_k, top_p,
                       repeat_pen, seed, raw, enable_thinking, kv_q8_mode);
    }

    /* Commands requiring full model + tokenizer + context: chat, agent, serve */
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    lfm3_tokenizer_t tok;
    if (lfm3_tokenizer_init(&tok, &g) != 0) { gguf_close(&g); return 1; }
    bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
    lfm3_ctx_t ctx;
    if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) {
        lfm3_tokenizer_free(&tok); gguf_close(&g); return 1;
    }

    int rc = 0;
    if (strcmp(cmd, "chat") == 0 || strcmp(cmd, "agent") == 0) {
        lfm3_sampler_t sampler;
        lfm3_sampler_init(&sampler, temp, top_k, top_p, 0.0f, repeat_pen, seed);
        lfm3_agent_cfg_t acfg = {
            .work_dir        = workdir,
            .preset          = preset,
            .safe_mode       = safe_mode,
            .readonly_mode   = readonly_mode,
            .no_tools        = (strcmp(cmd, "chat") == 0) || json_mode || (strcmp(preset, "extract") == 0),
            .json_mode       = json_mode || (strcmp(preset, "extract") == 0),
            .enable_thinking = enable_thinking,
            .show_thinking   = show_thinking,
            .max_steps       = 6,
            .max_tokens      = max_tokens,
            .bash_timeout_s  = 15,
            .session_log     = session_log,
        };
        rc = lfm3_agent_run(&ctx, &m, &tok, &sampler, &acfg, prompt);
    } else if (strcmp(cmd, "serve") == 0) {
        lfm3_server_cfg_t scfg = {
            .host             = host,
            .port             = port,
            .api_key          = api_key,
            .model_name       = model_name,
            .default_thinking = enable_thinking,
        };
        rc = lfm3_server_run(&ctx, &m, &tok, &scfg);
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
        print_usage();
        rc = 1;
    }

    lfm3_ctx_free(&ctx);
    lfm3_tokenizer_free(&tok);
    gguf_close(&g);
    return rc;
}
