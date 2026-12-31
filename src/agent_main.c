#include "katsya.h"
#include "lfm3_agent.h"
#include "lfm3_gguf.h"
#include "lfm3_lora.h"
#include "lfm3_model.h"
#include "lfm3_quant.h"
#include "lfm3_sampler.h"
#include "lfm3_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_agent_usage(void) {
    fprintf(stderr,
        "katsya-agent %s - Companion Tiny-Model Agentic Harness (built on libkatsya)\n"
        "SIMD: %s\n\n"
        "Usage:\n"
        "  katsya-agent agent -m <model.gguf> [--preset triage|sec-audit|code-fix|extract|general] [options]\n"
        "  katsya-agent chat  -m <model.gguf> [options]\n\n"
        "Options:\n"
        "  -m <path>          Path to GGUF model\n"
        "  -p / --print <str> One-shot prompt (omit for interactive REPL)\n"
        "  -t <int>           Worker threads (default: 2)\n"
        "  -c <int>           Context length (default: 2048)\n"
        "  -n <int>           Max tokens per turn (default: 256)\n"
        "  --temp <float>     Sampling temperature (default: 0.1)\n"
        "  --top-k <int>      Top-K sampling (default: 40)\n"
        "  --top-p <float>    Top-P sampling (default: 0.95)\n"
        "  --repeat <float>   Repetition penalty (default: 1.1)\n"
        "  --seed <u64>       RNG seed (default: 42)\n"
        "  --think            Enable <think> reasoning mode\n"
        "  --show-think       Display <think> tokens on stderr\n"
        "  --kv-q8            Use Q8_0 quantized KV cache (auto-ON for dense GQA)\n"
        "  --kv-f16           Force FP16 KV cache\n"
        "  --safe             Ask confirmation before bash/write_file\n"
        "  --readonly         Hard-block write_file, edit_file, bash\n"
        "  --preset <name>    Tiny-model preset: general|triage|sec-audit|code-fix|extract\n"
        "  --json             Enforce valid JSON output with auto-repair/retry\n"
        "  --workdir <dir>    Working directory for agent tools (default: .)\n"
        "  --lora <path>      Attach a standard GGUF LoRA adapter at runtime\n"
        "  --lora-scale <f>   LoRA adapter multiplier (default: 1.0)\n"
        "  --session <path>   Append JSONL transcript to file\n",
        KATSYA_VERSION_STRING, lfm3_simd_info());
}

int main(int argc, char **argv) {
    lfm3_quant_init();
    if (argc < 2) {
        print_agent_usage();
        return 1;
    }

    int arg_start = 1;
    const char *cmd = "agent";
    if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_agent_usage();
        return 0;
    }
    if (strcmp(argv[1], "agent") == 0 || strcmp(argv[1], "chat") == 0) {
        cmd = argv[1];
        arg_start = 2;
    }

    const char *model_path  = NULL;
    const char *lora_path   = NULL;
    const char *prompt      = NULL;
    const char *workdir     = ".";
    const char *preset      = "general";
    const char *session_log = NULL;
    int   n_threads  = 2;
    int   ctx_len    = 2048;
    int   max_tokens = 256;
    int   top_k      = 40;
    float temp       = 0.1f;
    float top_p      = 0.95f;
    float repeat_pen = 1.1f;
    float lora_scale = 1.0f;
    uint64_t seed    = 42;
    bool  enable_thinking = false;
    bool  show_thinking   = false;
    bool  safe_mode       = false;
    bool  readonly_mode   = false;
    bool  json_mode       = false;
    int   kv_q8_mode      = -1;

    for (int i = arg_start; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) lora_scale = strtof(argv[++i], NULL);
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0 || strcmp(argv[i], "--print") == 0) && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat_pen = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--workdir") == 0 && i + 1 < argc) workdir = argv[++i];
        else if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset = argv[++i];
        else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) session_log = argv[++i];
        else if (strcmp(argv[i], "--think") == 0) enable_thinking = true;
        else if (strcmp(argv[i], "--show-think") == 0) { enable_thinking = true; show_thinking = true; }
        else if (strcmp(argv[i], "--kv-q8") == 0) kv_q8_mode = 1;
        else if (strcmp(argv[i], "--kv-f16") == 0) kv_q8_mode = 0;
        else if (strcmp(argv[i], "--safe") == 0) safe_mode = true;
        else if (strcmp(argv[i], "--readonly") == 0) readonly_mode = true;
        else if (strcmp(argv[i], "--json") == 0) json_mode = true;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_agent_usage(); return 0; }
    }

    if (!model_path) {
        fprintf(stderr, "Error: -m <model.gguf> is required.\n\n");
        print_agent_usage();
        return 1;
    }

    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;
    lfm3_model_t m;
    if (lfm3_model_load(&m, &g) != 0) { gguf_close(&g); return 1; }
    lfm3_tokenizer_t tok;
    if (lfm3_tokenizer_init(&tok, &g) != 0) { gguf_close(&g); return 1; }
    lfm3_lora_t lora;
    bool has_lora = false;
    if (lora_path) {
        if (lfm3_lora_load(&lora, lora_path, &m, lora_scale) != 0) {
            lfm3_tokenizer_free(&tok); gguf_close(&g); return 1;
        }
        has_lora = true;
        fprintf(stderr, "[katsya-agent] LoRA attached: %s (pairs=%d, max_rank=%d, scale=%.2f)\n",
                lora_path, lora.n_tensors_matched, lora.max_rank, lora_scale);
    }
    bool use_q8 = (kv_q8_mode == 1) || (kv_q8_mode == -1 && m.h.arch != LFM3_ARCH_LFM3);
    lfm3_ctx_t ctx;
    if (lfm3_ctx_init(&ctx, &m, ctx_len, n_threads, use_q8) != 0) {
        if (has_lora) lfm3_lora_free(&lora);
        lfm3_tokenizer_free(&tok); gguf_close(&g); return 1;
    }
    if (has_lora) lfm3_ctx_set_lora(&ctx, &m, &lora);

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
    int rc = lfm3_agent_run(&ctx, &m, &tok, &sampler, &acfg, prompt);

    lfm3_ctx_free(&ctx);
    if (has_lora) lfm3_lora_free(&lora);
    lfm3_tokenizer_free(&tok);
    gguf_close(&g);
    return rc;
}
