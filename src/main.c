#include "katsya.h"
#include "lfm3_gguf.h"
#include "lfm3_lora.h"
#include "lfm3_quant.h"
#include "lfm3_tokenizer.h"
#include "lfm3_model.h"
#include "lfm3_sampler.h"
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
        "katsya %s - Pure-C11 Zero-Dependency Tiny-Model (LFM3/Qwen3/Qwen2.5/Llama) Inference Engine\n"
        "SIMD: %s\n\n"
        "Usage:\n"
        "  katsya inspect -m <model.gguf>\n"
        "  katsya run     -m <model.gguf> -p <prompt> [options]\n"
        "  katsya bench   -m <model.gguf> [-t <threads>] [-p <pp_len>] [-n <tg_len>]\n"
        "  katsya serve   -m <model.gguf> [--host 127.0.0.1] [--port 8081] [--api-key <key>]\n"
        "  (For tiny-model tool-calling agent workflows, use the companion `katsya-agent` binary.)\n\n"
        "Common Options:\n"
        "  -m <path>             Path to GGUF model (LFM3 / Qwen3 / Qwen2.5 / Llama-3.2)\n"
        "  -t <int>              Worker threads (default: 2)\n"
        "  -c <int>              Context length (default: 2048)\n"
        "  -n <int>              Max tokens to generate (default: 256)\n"
        "  --temp <float>        Sampling temperature (0 = greedy, default: 0.1)\n"
        "  --top-k <int>         Top-K sampling (default: 40)\n"
        "  --top-p <float>       Top-P nucleus sampling (default: 0.95)\n"
        "  --repeat <float>      Repetition penalty (default: 1.1)\n"
        "  --seed <u64>          RNG seed (default: 42)\n"
        "  --think               Enable <think> reasoning mode\n"
        "  --kv-q8               Use Q8_0 quantized KV cache (auto-ON for dense GQA)\n"
        "  --kv-f16              Force FP16 KV cache\n"
        "  --raw                 Do not wrap prompt in chat template (for `run`)\n"
        "  --lora <path>         Attach a standard GGUF LoRA adapter at runtime\n"
        "  --lora-scale <float>  LoRA adapter multiplier (default: 1.0)\n"
        "  --lora-dir <dir>      Enable sandboxed POST /v1/lora hot-swap in `serve`\n"
        "  --cors-origin <orig>  Enable CORS header for given origin (default: disabled)\n",
        KATSYA_VERSION_STRING, lfm3_simd_info());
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

static int cmd_bench(const char *model_path, const char *lora_path, float lora_scale,
                     int n_threads, int ctx_len, int pp_len, int tg_len, int kv_q8_mode) {
    double t_load0 = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    lfm3_lora_t lora;
    bool has_lora = false;
    if (lora_path) {
        if (lfm3_lora_load(&lora, lora_path, &m, lora_scale) != 0) { gguf_close(&g); return 1; }
        has_lora = true;
    }
    bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
    lfm3_ctx_t ctx;
    if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) {
        if (has_lora) lfm3_lora_free(&lora);
        gguf_close(&g);
        return 1;
    }
    if (has_lora) lfm3_ctx_set_lora(&ctx, &m, &lora);
    double load_ms = (now_sec() - t_load0) * 1000.0;

    int32_t *prompt = (int32_t *)malloc((size_t)pp_len * sizeof(int32_t));
    if (!prompt) { lfm3_ctx_free(&ctx); gguf_close(&g); return 1; }
    for (int i = 0; i < pp_len; i++) prompt[i] = (597 + (i % 1000)) % m.h.n_vocab;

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
    if (has_lora) lfm3_lora_free(&lora);
    gguf_close(&g);
    return 0;
}

static int stdout_cb(const char *bytes, size_t len, void *user_data) {
    (void)user_data;
    fwrite(bytes, 1, len, stdout);
    fflush(stdout);
    return 0;
}

static int cmd_run(const char *model_path, const char *lora_path, float lora_scale,
                   int n_threads, int ctx_len, const char *prompt,
                   int max_tokens, float temp, int top_k, float top_p, float repeat_pen,
                   uint64_t seed, bool raw, bool enable_thinking, int kv_q8_mode) {
    double t0 = now_sec();
    katsya_model_t *km = katsya_model_open(model_path);
    if (!km) return 1;
    katsya_lora_t *kl = NULL;
    if (lora_path) {
        kl = katsya_lora_open(km, lora_path, lora_scale);
        if (!kl) { katsya_model_close(km); return 1; }
        fprintf(stderr, "[katsya] LoRA attached: %s (pairs=%d, max_rank=%d, scale=%.2f)\n",
                lora_path, katsya_lora_matched_pairs(kl), katsya_lora_max_rank(kl), lora_scale);
    }
    katsya_ctx_t *kc = katsya_ctx_create(km, ctx_len, n_threads, kv_q8_mode);
    if (!kc) { katsya_lora_close(kl); katsya_model_close(km); return 1; }
    if (kl) katsya_ctx_set_lora(kc, kl);
    double load_ms = (now_sec() - t0) * 1000.0;

    katsya_gen_params_t gp = katsya_default_params();
    gp.max_tokens      = max_tokens;
    gp.temperature     = temp;
    gp.top_k           = top_k;
    gp.top_p           = top_p;
    gp.repeat_penalty  = repeat_pen;
    gp.seed            = seed;
    gp.raw_prompt      = raw;
    gp.enable_thinking = enable_thinking;

    double t_gen0 = now_sec();
    int n_gen = katsya_generate(kc, prompt, &gp, stdout_cb, NULL);
    double t_gen = now_sec() - t_gen0;
    printf("\n");
    fprintf(stderr, "\n[katsya] load=%.1fms | gen=%d tok (%.2fs) | state=%.1fMB | peak_RSS=%.1fMB\n",
            load_ms, n_gen > 0 ? n_gen : 0, t_gen,
            (double)katsya_ctx_state_bytes(kc) / (1024.0 * 1024.0), get_peak_rss_mb());

    katsya_ctx_destroy(kc);
    katsya_lora_close(kl);
    katsya_model_close(km);
    return n_gen >= 0 ? 0 : 1;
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
    if (strcmp(cmd, "--version") == 0 || strcmp(cmd, "-v") == 0) {
        printf("katsya %s (ABI %d) [%s]\n", KATSYA_VERSION_STRING, KATSYA_ABI_VERSION, lfm3_simd_info());
        return 0;
    }
    if (strcmp(cmd, "agent") == 0 || strcmp(cmd, "chat") == 0) {
        fprintf(stderr, "Note: '%s' lives in the separate `katsya-agent` binary (clean Unix separation).\n"
                        "Run: katsya-agent %s ...\n", cmd, cmd);
        return 2;
    }

    const char *model_path  = NULL;
    const char *lora_path   = NULL;
    const char *lora_dir    = NULL;
    const char *prompt      = NULL;
    const char *host        = "127.0.0.1";
    const char *api_key     = NULL;
    const char *cors_origin = NULL;
    const char *model_name  = "katsya";
    int   n_threads  = 2;
    int   ctx_len    = 2048;
    int   max_tokens = 256;
    int   pp_len     = 128;
    int   tg_len     = 64;
    int   port       = 8081;
    int   top_k      = 40;
    float temp       = 0.1f;
    float top_p      = 0.95f;
    float repeat_pen = 1.1f;
    float lora_scale = 1.0f;
    uint64_t seed    = 42;
    bool  raw        = false;
    bool  enable_thinking = false;
    int   kv_q8_mode = -1;

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) lora_scale = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--lora-dir") == 0 && i + 1 < argc) lora_dir = argv[++i];
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            if (strcmp(cmd, "bench") == 0) pp_len = atoi(argv[++i]);
            else prompt = argv[++i];
        }
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) { max_tokens = atoi(argv[++i]); tg_len = max_tokens; }
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat_pen = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(argv[i], "--cors-origin") == 0 && i + 1 < argc) cors_origin = argv[++i];
        else if (strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--raw") == 0) raw = true;
        else if (strcmp(argv[i], "--think") == 0) enable_thinking = true;
        else if (strcmp(argv[i], "--kv-q8") == 0) kv_q8_mode = 1;
        else if (strcmp(argv[i], "--kv-f16") == 0) kv_q8_mode = 0;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(); return 0; }
    }

    if (!model_path) {
        fprintf(stderr, "Error: -m <model.gguf> is required.\n\n");
        print_usage();
        return 1;
    }

    if (strcmp(cmd, "inspect") == 0) return cmd_inspect(model_path);
    if (strcmp(cmd, "bench") == 0)   return cmd_bench(model_path, lora_path, lora_scale, n_threads, ctx_len, pp_len, tg_len, kv_q8_mode);
    if (strcmp(cmd, "run") == 0) {
        if (!prompt) { fprintf(stderr, "Error: -p <prompt> is required for 'run'.\n"); return 1; }
        return cmd_run(model_path, lora_path, lora_scale, n_threads, ctx_len, prompt, max_tokens, temp, top_k, top_p,
                       repeat_pen, seed, raw, enable_thinking, kv_q8_mode);
    }
    if (strcmp(cmd, "serve") == 0) {
        gguf_file_t g;
        if (gguf_open(&g, model_path) != 0) return 1;
        lfm3_model_t m;
        if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
        lfm3_tokenizer_t tok;
        if (lfm3_tokenizer_init(&tok, &g) != 0) { gguf_close(&g); return 1; }
        lfm3_lora_t init_lora;
        bool has_lora = false;
        if (lora_path) {
            if (lfm3_lora_load(&init_lora, lora_path, &m, lora_scale) != 0) {
                lfm3_tokenizer_free(&tok); gguf_close(&g); return 1;
            }
            has_lora = true;
            fprintf(stderr, "[katsya] Initial LoRA loaded: %s (pairs=%d, max_rank=%d, scale=%.2f)\n",
                    lora_path, init_lora.n_tensors_matched, init_lora.max_rank, lora_scale);
        }
        bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
        lfm3_ctx_t ctx;
        if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) {
            if (has_lora) lfm3_lora_free(&init_lora);
            lfm3_tokenizer_free(&tok); gguf_close(&g); return 1;
        }
        if (has_lora) lfm3_ctx_set_lora(&ctx, &m, &init_lora);
        lfm3_server_cfg_t scfg = {
            .host             = host,
            .port             = port,
            .api_key          = api_key,
            .model_name       = model_name,
            .cors_origin      = cors_origin,
            .lora_dir         = lora_dir,
            .default_thinking = enable_thinking,
        };
        int rc = lfm3_server_run(&ctx, &m, &tok, &scfg);
        lfm3_ctx_free(&ctx);
        if (has_lora) lfm3_lora_free(&init_lora);
        lfm3_tokenizer_free(&tok);
        gguf_close(&g);
        return rc;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd);
    print_usage();
    return 1;
}
