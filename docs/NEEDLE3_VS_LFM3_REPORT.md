# Empirical Head-to-Head Report — Cactus Needle-3 (Single & 3-Agent Swarm) vs `katsya` + `LFM3-1.7B`

> **Date:** December 27, 2026  
> **Hardware:** Lenovo ThinkPad E430 (`Intel Core i5-2520M`, Sandy Bridge 2C/4T, non-AVX2/FMA/F16C, `5.6 GiB` DDR3 RAM)  
> **Challenger:** **Cactus Needle-3** (`121M` params, `35.3 MB` `needle3.cact`, official `cactus-compute 4.4.1` / `libcactus.so 4.2.2`)  
> **Baseline:** **`katsya` v4.2** (`181 KB` pure-C11 binary) + **`LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf`** (`1.73B` params, `1.05 GB`)  
> **Raw Evidence:** [`tests/bench_needle3.py`](../tests/bench_needle3.py), [`tests/bench_needle3_results.json`](../tests/bench_needle3_results.json), [`tests/eval_round3.json`](../tests/eval_round3.json)

---

## 1. Executive Verdict

**Research Question:** *Can a group/swarm of ultra-small Cactus Needle-3 (`121M`, `35.3 MB`) models outperform or replace a single `LFM3-1.7B` (`1.73B`, `1.05 GB`) running on `katsya` for real-world ops, security auditing, and JSON extraction on legacy hardware?*

**Empirical Answer: NO — decisively defeated (`0/4` vs `4/4`), slower end-to-end in swarm mode (`103–111s` vs `77–79s`), and `782×` slower to cold-load (`11.35s` vs `14.5ms`).**

While Needle-3 is an impressive research artifact for **short, single-intent mobile/smart-home voice commands** (`"What's the weather in Lagos?"`) under strict `<450 MB` RAM budgets, **stacking multiple `121M` models into a swarm does NOT compensate for the fundamental semantic & multilingual reasoning floor required by real-world DevOps/security workflows**.

**Engineering Decision:** **Do NOT port Needle-3's exotic `.cact` backend (`mHC` + `Hadamard MLP` + `Engram` + `2-bit cactus-quants`) into `katsya`.** Focus `katsya`'s `<220 KB` budget on proven `1B–2B` GGUF families (`LFM3`, `Qwen3`, and next `Qwen2.5-1.5B` / `Llama-3.2-1B`).

---

## 2. Raw Speed & Footprint Comparison (Sandy Bridge `i5-2520M`, `t=2`)

| Metric | **Cactus Needle-3** (`121M`, `libcactus.so`) | **`katsya` + `LFM3-1.7B`** (`1.73B`, `Q4_K_M`) | Delta / Winner |
| :--- | :---: | :---: | :--- |
| **Runtime Binary Footprint** | `2.16 MB` (`libcactus.so`) + Python/Pydantic venv | **`181 KB`** (single zero-dep C11 ELF) | **`katsya` (`12×` smaller engine)** |
| **Model File Size** | **`35.3 MB`** (`.cact`, 2-bit/4-bit) | `1,048.7 MB` (`.gguf`, `Q4_K_M`) | **Needle-3 (`29.7×` smaller on disk)** |
| **Cold Load Time** | `11,349 ms` *(3× Swarm: `17,884 ms`)* | **`14.5 ms`** | **`katsya` (`782×` faster cold start!)** |
| **RAM Footprint** | **`124.5 MB`** internal / **`432.0 MB`** proc RSS *(3× Swarm: `432.0 MB`)* | `16.59 MB` heap / `1,067.4 MB` Peak RSS (incl. mmap) | **Needle-3 (`2.47×` lower total RSS)** |
| **Prompt Prefill (`t=2`)** | `14.2 tok/s` (`t=4`: `13.4 tok/s`) | **`14.86 tok/s`** *(cool peak: `17.96 tok/s`)* | **`katsya` + LFM3-1.7B** |
| **Token Decode (`t=2`)** | **`9.2 tok/s`** (`t=4`: `7.9 tok/s`) | `5.41 tok/s` *(cool peak: `7.24 tok/s`)* | **Needle-3 (`1.3×–1.7×` faster decode)** |

### Why Needle-3 Is Only `9.2 t/s` (Not `100+ t/s`) on Sandy Bridge
Forensic inspection of `libcactus.so` (`objdump -d`) reveals **200+ AVX2/FMA instructions (`vfmadd`/`vpmaddubsw`)** behind runtime CPUID dispatch. Because our 2011 Sandy Bridge (`i5-2520M`) lacks AVX2/FMA3/F16C, `libcactus.so` falls back to its slow generic/scalar path — yielding just `12.5–15.5 t/s` prefill, `8.0–9.4 t/s` decode, and `11.35s` cold load. On modern ARM64/Apple Silicon/AVX2 CPUs, Cactus's fast kernels do hit much higher speeds.

### Forensic Follow-Up: Where Needle-3 *Does* Work (Textbook Short Commands)
When tested with clean, single-intent English commands and flat tool schemas (`strict=False`), Needle-3 performs accurately as a pure JSON dispatcher (`type: "respond"` returning raw `results` dict):
- `"What is the weather in Lagos?"` → `conf=0.981` → `get_weather("Lagos")` (`21.8s` on Sandy Bridge)
- `"Scan vuln_app.py"` → `conf=0.936` → `scan_file("vuln_app.py")` (`11.8s`)
- `"Check system memory"` → `conf=0.969` → `check_memory()` (`8.7s`)

However, it **never generates natural-language prose explanations or remediation advice**, breaks on multi-clause ops prompts (`conf=0.0054`), and fails bilingual Indonesian/English extraction (`None`).

---

## 3. Head-to-Head Real-World Task Evaluation (Single vs 3-Agent Swarm vs `LFM3-1.7B`)

| Task | **1× Needle-3** | **Swarm 3× Needle-3** *(Router + Triage Ext + Sec Ext)* | **`katsya` + `LFM3-1.7B`** |
| :--- | :--- | :--- | :--- |
| **`T1_log_triage`** (`prod_incident.log`) | **FAIL** (`39.1s`): garbled args (`path="https 502 root cause"`), all calls suppressed (`conf=0.0054`). Clean prompt (`27.2s`): `calls=[]`. | **FAIL** (`103.0s`): `routed=False`, `ext=None`! | **PASS** (`77.3s`): calls `log_triage`, exact IP `203.0.113.77`, exact HTTP 502 root cause & fix. |
| **`T2_sec_audit`** (`vuln_app.py`) | **FAIL** (`13.4s`): called wrong tools (`log_triage("vuln_app.py")` + `sys_diag`). Clean prompt (`29.2s`): `calls=[]`. | **FAIL** (`111.4s`): `routed=False`; extractor hallucinated `{"line":8, "cwe":"vuln_app.py", "severity":"mild", "fix":"mild"}`! | **PASS** (`79.2s`): calls `sec_audit`, **5/5 exact CWEs & line numbers** (`L8`, `L14`, `L20`, `L26`, `L30`) + actionable fixes. |
| **`T3_json_extract`** (Bilingual ID/EN) | **FAIL** (`43.3s`): returned `None`. *(Even pure-English rewrite `36.8s` scrambled fields: `service="CRITICAL"`, `severity="redis"`, `root_cause="restart redis-node-2"`!)* | **FAIL** (same extractor schema confusion) | **PASS** (`28.9s`, Attempt 1): 100% valid JSON, exact `service="payment-api"`, `severity="CRITICAL"`, accurate root cause & 3 action items. |
| **`T4_tool_restraint`** (`HTTPS port?`) | **FAIL** (`7.8s`): `resp=''`; raw `complete()` (`6.7s`) hallucinated `log_triage(path="TCP port")`. | **FAIL** (cannot perform general technical QA) | **PASS** (`32.5s`): `0 tools`, direct answer `"HTTPS uses TCP port 443 by default."` |
| **Total Score** | **0 / 4 (0%)** | **0 / 4 (0%)** | **4 / 4 (100%)** |

---

## 4. Key Architectural Takeaways

1. **Multi-Agent Swarms Cannot Bridge a Below-Floor Model Capability:** Running 3 specialized `121M` Needle-3 instances simultaneously consumed `432 MB` RSS and `103–111s` per pipeline — **slower than a single `LFM3-1.7B` (`77–79s`)** — while failing both tool selection (`routed=False`) and field extraction (`cwe="vuln_app.py"`, `severity="mild"`).
2. **`1.5B–2B` Is the Practical Intelligence Floor for Real-World Edge Ops:** With `katsya`'s C pre-digest tools (`log_triage`, `sec_audit`, `sys_diag`), **`1.7B` models (`LFM3-1.7B`, `LFM3-VL-2B`, `Qwen3-1.7B`) cross the reliability threshold cleanly (`12/12 = 100%`)**, including bilingual Indonesian/English structured extraction — while `121M` falls well below that floor.
3. **Where Needle-3 *Does* Make Sense:** Ultra-constrained `<256 MB` RAM embedded devices / mobile apps / WebAssembly widgets handling **strictly short, English-only, single-intent commands** (e.g., `"Turn on living room lights"`, `"Get weather in Jakarta"`) — NOT general engineering/cybersecurity agentic harnesses.
