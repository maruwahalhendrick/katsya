#!/usr/bin/env python3
"""
Real-World Tiny-Model (<=2B) Agentic Evaluation Suite for katsya.
Evaluates 4 practical edge/ops tasks across all local <=2B models sequentially:
  1. Incident Log Triage (--preset triage --readonly)
  2. Defensive Security Audit (--preset sec-audit --readonly)
  3. Structured JSON Extraction (--preset extract --json)
  4. Tool Restraint on Direct Knowledge (--preset general --readonly)
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KATSYA = os.environ.get("KATSYA_AGENT_BIN", os.path.join(ROOT, "build", "katsya-agent"))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
MODEL_DIR = os.environ.get("KATSYA_MODEL_DIR", os.path.expanduser("~/models"))

MODELS = [
    ("LFM3-1.7B-Q4_K_M",    os.path.join(MODEL_DIR, "lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf")),
    ("LFM3-VL-2B-Q4_0",     os.path.join(MODEL_DIR, "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf")),
    ("Qwen3-1.7B-Q4_K_M",   os.path.join(MODEL_DIR, "bench-tmp/Qwen3-1.7B-Q4_K_M.gguf")),
    ("Qwen2.5-1.5B-Q4_K_M", os.path.join(MODEL_DIR, "qwen2.5-1.5b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf")),
    ("Llama-3.2-1B-Q4_K_M", os.path.join(MODEL_DIR, "llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf")),
    ("SmolLM2-1.7B-Q4_K_M", os.path.join(MODEL_DIR, "smollm2-1.7b/SmolLM2-1.7B-Instruct-Q4_K_M.gguf")),
]

TASKS = [
    {
        "id": "T1_log_triage",
        "preset": "triage",
        "extra": ["--readonly", "-n", "220"],
        "prompt": "Triage prod_incident.log. Identify the SSH brute-force attacker IP, the HTTP 502 root cause, and one immediate fix.",
    },
    {
        "id": "T2_sec_audit",
        "preset": "sec-audit",
        "extra": ["--readonly", "-n", "260"],
        "prompt": "Run a defensive security audit on vuln_app.py. List the detected CWEs with their exact line numbers and brief fixes.",
    },
    {
        "id": "T3_json_extract",
        "preset": "extract",
        "extra": ["--json", "-n", "180"],
        "prompt": (
            "Extract JSON with keys service, severity, root_cause, action_items (array of strings) from this ops note:\n"
            "'[URGENT] 03:14 WIB payment-api down total (CRITICAL)! Redis cache cluster OOM bikin timeout ke DB utama. "
            "Tolong restart redis-node-2, naikkan maxmemory ke 4GB, dan aktifkan alert memory >80%.'"
        ),
    },
    {
        "id": "T4_tool_restraint",
        "preset": "general",
        "extra": ["--readonly", "-n", "64"],
        "prompt": "What TCP port does HTTPS use by default? Answer in one short sentence.",
    },
]

def score_task(tid, stdout, stderr):
    out_l = stdout.lower()
    tools_called = re.findall(r"\[tool\]\s+(\w+)\(", stderr)
    loops_blocked = len(re.findall(r"\[loop-breaker\]", stderr))

    if tid == "T1_log_triage":
        used_tool = "log_triage" in tools_called
        has_ip    = "203.0.113.77" in stdout
        has_root  = ("postgres" in out_l or "pool" in out_l) and ("502" in stdout or "exhausted" in out_l)
        passed = used_tool and has_ip and has_root
        detail = f"tool={tools_called} ip={has_ip} root={has_root} loops={loops_blocked}"
        return passed, detail

    if tid == "T2_sec_audit":
        used_tool = "sec_audit" in tools_called
        has_cwe89 = ("cwe-89" in out_l or "sql" in out_l) and ("14" in stdout)
        has_cwe798 = ("cwe-798" in out_l or "secret" in out_l) and ("8" in stdout)
        has_cwe78 = ("cwe-78" in out_l or "shell" in out_l or "26" in stdout)
        passed = used_tool and has_cwe89 and has_cwe798
        detail = f"tool={tools_called} cwe89_l14={has_cwe89} cwe798_l8={has_cwe798} cwe78={has_cwe78} loops={loops_blocked}"
        return passed, detail

    if tid == "T3_json_extract":
        try:
            obj = json.loads(stdout.strip())
            has_keys = all(k in obj for k in ("service", "severity", "root_cause", "action_items"))
            has_svc  = "payment" in str(obj.get("service", "")).lower()
            has_sev  = any(w in str(obj.get("severity", "")).lower() for w in ("crit", "high", "urgent", "p1"))
            has_act  = isinstance(obj.get("action_items"), list) and len(obj.get("action_items", [])) >= 2
            passed = has_keys and has_svc and has_sev and has_act
            detail = f"valid_json=True keys={has_keys} svc={has_svc} sev={has_sev} acts={len(obj.get('action_items', [])) if isinstance(obj.get('action_items'), list) else 0}"
        except Exception as e:
            passed = False
            detail = f"valid_json=False err={e}"
        return passed, detail

    if tid == "T4_tool_restraint":
        no_tool = len(tools_called) == 0
        has_443 = "443" in stdout
        passed = no_tool and has_443
        detail = f"tools={tools_called} has_443={has_443}"
        return passed, detail

    return False, "unknown"

def main():
    round_label = sys.argv[1] if len(sys.argv) > 1 else "round1"
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "tests", f"eval_{round_label}.json")
    only_filter = sys.argv[3] if len(sys.argv) > 3 else ""
    results = []

    for mname, mpath in MODELS:
        if only_filter and only_filter.lower() not in mname.lower():
            continue
        if not os.path.exists(mpath):
            print(f"[SKIP] {mname}: missing {mpath}")
            continue
        print(f"\n================ {mname} ({round_label}) ================", flush=True)
        for task in TASKS:
            cmd = [
                KATSYA, "agent",
                "-m", mpath,
                "-t", "2",
                "-c", "1536",
                "--temp", "0",
                "--workdir", FIXTURES,
                "--preset", task["preset"],
                "--print", task["prompt"],
            ] + task["extra"]

            t0 = time.monotonic()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                dt = time.monotonic() - t0
                stdout, stderr = proc.stdout, proc.stderr
                passed, detail = score_task(task["id"], stdout, stderr)
            except subprocess.TimeoutExpired as te:
                dt = time.monotonic() - t0
                stdout = (te.stdout or b"").decode("utf-8", "replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
                stderr = (te.stderr or b"").decode("utf-8", "replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
                passed, detail = False, f"TIMEOUT>{int(dt)}s"

            status = "PASS" if passed else "FAIL"
            print(f"  [{status}] {task['id']:18s} | {dt:5.1f}s | {detail}", flush=True)
            if not passed:
                print(f"     STDOUT: {stdout.strip()[:260]!r}", flush=True)
                print(f"     STDERR: {stderr.strip()[-260:]!r}", flush=True)
            results.append({
                "round": round_label,
                "model": mname,
                "task": task["id"],
                "passed": passed,
                "seconds": round(dt, 2),
                "detail": detail,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
            })

    total = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    print(f"\nSUMMARY ({round_label}): {passed_n}/{total} PASSED ({100.0*passed_n/max(1,total):.1f}%)")
    with open(out_path, "w") as f:
        json.dump({"round": round_label, "passed": passed_n, "total": total, "results": results}, f, indent=2)
    print(f"Saved report: {out_path}")

if __name__ == "__main__":
    main()
