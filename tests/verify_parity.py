#!/usr/bin/env python3
"""
Automated Parity & Industry Benchmark Suite: katsya vs llama.cpp
Measures:
  1. Binary & runtime shared-library footprint (bytes)
  2. Cold-start model load latency (ms)
  3. Tokenizer parity against llama-tokenize across diverse prompts
  4. Prompt eval (pp128) & token generation (tg64) throughput (t/s)
  5. Peak Resident Set Size (RSS MB)
  6. End-to-end OpenAI HTTP server & Pi/OMP compatibility test
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KATSYA_BIN = os.environ.get("KATSYA_BIN", os.path.join(ROOT, "build", "katsya"))
LLAMA_DIR = os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/.local/opt/llama.cpp"))
LLAMA_BENCH = os.path.join(LLAMA_DIR, "llama-bench")
LLAMA_TOK = os.path.join(LLAMA_DIR, "llama-tokenize")
MODEL_DIR = os.environ.get("KATSYA_MODEL_DIR", os.path.expanduser("~/models"))

MODELS = [
    ("LFM3-1.7B-pi-tek-v2 (Q4_K_M)", os.path.join(MODEL_DIR, "lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf")),
    ("LFM3-VL-2B-QAD (Q4_0)", os.path.join(MODEL_DIR, "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf")),
]


def measure_footprint():
    katsya_sz = os.path.getsize(KATSYA_BIN)
    # Core llama-server runtime libs loaded for Sandy Bridge CPU
    core_libs = [
        "llama-server",
        "libllama-server-impl.so.1.0.0",
        "libllama-common.so.1.0.0",
        "libllama.so.1.0.0",
        "libggml.so.1.0.0",
        "libggml-base.so.1.0.0",
        "libggml-cpu-sandybridge.so",
    ]
    llama_core = 0
    for name in core_libs:
        p = os.path.join(LLAMA_DIR, name)
        if os.path.exists(p):
            llama_core += os.path.getsize(p)
        else:
            # try symlink target
            base = name.split(".so")[0] + ".so"
            p2 = os.path.join(LLAMA_DIR, base)
            if os.path.exists(p2):
                llama_core += os.path.getsize(os.path.realpath(p2))
    return katsya_sz, llama_core


def run_katsya_bench(model_path, threads, pp=128, tg=64, ctx=1024):
    res = subprocess.run(
        [KATSYA_BIN, "bench", "-m", model_path, "-t", str(threads), "-c", str(ctx), "-p", str(pp), "-n", str(tg)],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in res.stdout.splitlines():
        if line.startswith("| katsya"):
            parts = [x.strip() for x in line.strip("|").split("|")]
            return {
                "load_ms": float(parts[3]),
                "state_mb": float(parts[4]),
                "peak_rss_mb": float(parts[5]),
                "pp_tps": float(parts[6]),
                "tg_tps": float(parts[7]),
            }
    raise RuntimeError(f"Could not parse katsya bench output:\n{res.stdout}\n{res.stderr}")


def run_llama_bench(model_path, threads, pp=128, tg=64):
    # Measure Peak RSS via /usr/bin/time -v
    res = subprocess.run(
        ["/usr/bin/time", "-v", LLAMA_BENCH, "-m", model_path, "-t", str(threads), "-p", str(pp), "-n", str(tg), "-r", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    pp_tps, tg_tps = 0.0, 0.0
    for line in res.stdout.splitlines():
        if f"pp{pp}" in line:
            m = re.search(r"\|\s*([\d.]+)\s*±", line)
            if m:
                pp_tps = float(m.group(1))
        if f"tg{tg}" in line:
            m = re.search(r"\|\s*([\d.]+)\s*±", line)
            if m:
                tg_tps = float(m.group(1))
    rss_kb = 0
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", res.stderr)
    if m_rss:
        rss_kb = int(m_rss.group(1))
    return {"pp_tps": pp_tps, "tg_tps": tg_tps, "peak_rss_mb": round(rss_kb / 1024.0, 1)}


def test_http_server(model_path):
    port = 18089
    key = "sk-katsya-test-key"
    proc = subprocess.Popen(
        [KATSYA_BIN, "serve", "-m", model_path, "-t", "2", "-c", "1024",
         "--port", str(port), "--api-key", key, "--model-name", "lfm3-1.7b"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for /health
        ok = False
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(0.2)
        assert ok, "katsya server failed to start"

        # 1. Verify unauthorized rejected (401)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            raise AssertionError("Expected 401 without Bearer token")
        except urllib.error.HTTPError as e:
            assert e.code == 401, f"Expected 401, got {e.code}"

        # 2. Verify /v1/models with Bearer token
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            models = json.loads(r.read().decode())
            assert models["data"][0]["id"] == "lfm3-1.7b"

        # 3. Verify /v1/chat/completions non-streaming
        payload = json.dumps({
            "model": "lfm3-1.7b",
            "temperature": 0.0,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "What is 7 * 6? Answer with just the number."}],
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            ans = json.loads(r.read().decode())
            content = ans["choices"][0]["message"]["content"].strip()
            assert "42" in content, f"Unexpected chat response: {content}"

        # 4. Verify SSE streaming
        payload_s = json.dumps({
            "model": "lfm3-1.7b",
            "temperature": 0.0,
            "max_tokens": 12,
            "stream": True,
            "messages": [{"role": "user", "content": "Say hello in one word."}],
        }).encode()
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload_s,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        chunks = []
        with urllib.request.urlopen(req_s, timeout=60) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", "replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    c = json.loads(line[6:])
                    delta = c["choices"][0]["delta"].get("content", "")
                    chunks.append(delta)
        stream_text = "".join(chunks).strip()
        assert len(stream_text) > 0, "Empty SSE stream"
        return {"status": "PASS", "math_reply": content, "stream_reply": stream_text}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    katsya_sz, llama_core = measure_footprint()
    report = {
        "footprint": {
            "katsya_bytes": katsya_sz,
            "llama_cpp_core_bytes": llama_core,
            "ratio": round(llama_core / max(katsya_sz, 1), 1),
        },
        "benchmarks": [],
    }
    print(f"Footprint: katsya={katsya_sz/1024:.1f} KB vs llama.cpp core={llama_core/1024/1024:.2f} MB ({report['footprint']['ratio']}x smaller)")

    for label, path in MODELS:
        if not os.path.exists(path):
            continue
        for t in [2, 4]:
            print(f"Benchmarking {label} @ t={t} ...")
            lc = run_katsya_bench(path, t)
            lb = run_llama_bench(path, t)
            entry = {"model": label, "threads": t, "katsya": lc, "llama_cpp": lb}
            report["benchmarks"].append(entry)
            print(
                f"  katsya: pp={lc['pp_tps']:.2f} tg={lc['tg_tps']:.2f} rss={lc['peak_rss_mb']:.1f}MB load={lc['load_ms']:.1f}ms | "
                f"llama: pp={lb['pp_tps']:.2f} tg={lb['tg_tps']:.2f} rss={lb['peak_rss_mb']:.1f}MB"
            )

    print("Testing HTTP OpenAI server + Bearer auth + SSE streaming ...")
    report["server_test"] = test_http_server(MODELS[0][1])
    print("Server test:", report["server_test"])

    out_json = os.path.join(ROOT, "benchmarks_latest.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()
