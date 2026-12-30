#!/usr/bin/env python3
"""
Fair, Rigorous Head-to-Head Evaluation:
  Cactus Needle-3 (121M, 35.3MB .cact) — Single & Multi-Agent Ensemble ("Kelompok Needle-3")
  vs
  katsya + LFM3-1.7B-Q4_K_M (1.73B, 1.05GB GGUF)
on Lenovo ThinkPad E430 (i5-2520M Sandy Bridge, non-AVX2, 5.6 GiB RAM).
"""
import json
import os
import resource
import subprocess
import sys
import time
from typing import List

os.environ["CACTUS_TELEMETRY"] = "0"

import cactus
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("KATSYA_MODEL_DIR", os.path.expanduser("~/models"))
WEIGHTS = os.path.join(MODEL_DIR, "cactus-needle3/needle3.cact")
FIXTURES = os.path.join(ROOT, "tests", "fixtures")

# Exact C pre-digest outputs produced by katsya's log_triage and sec_audit on our fixtures
LOG_DIGEST = (
    '{"lines":36,"errors":25,"http_5xx":8,"auth_fails":14,"oom":0,'
    '"top_ips":[{"ip":"203.0.113.77","hits":14},{"ip":"10.0.2.15","hits":1}],'
    '"samples":['
    '{"line":5,"msg":"ERROR sshd Failed password for root from 203.0.113.77 port 44101 ssh2"},'
    '{"line":25,"msg":"ERROR backend postgres pool exhausted: timeout acquiring connection after 5000ms"},'
    '{"line":32,"msg":"CRITICAL backend worker crashed due to postgres pool exhausted (50/50 active)"}]}'
)

SEC_DIGEST = (
    '{"files_scanned":1,"finding_count":5,"findings":['
    '{"file":"vuln_app.py","line":8,"cwe":"CWE-798","sev":"HIGH","rule":"hardcoded_secret"},'
    '{"file":"vuln_app.py","line":14,"cwe":"CWE-89","sev":"CRITICAL","rule":"sql_injection_string_concat"},'
    '{"file":"vuln_app.py","line":20,"cwe":"CWE-327","sev":"MEDIUM","rule":"weak_crypto_hash"},'
    '{"file":"vuln_app.py","line":26,"cwe":"CWE-78","sev":"HIGH","rule":"unsafe_command_or_eval"},'
    '{"file":"vuln_app.py","line":30,"cwe":"CWE-489","sev":"MEDIUM","rule":"insecure_debug_or_tls_disabled"}]}'
)

OPS_NOTE_ID_EN = (
    "[URGENT] 03:14 WIB payment-api down total (CRITICAL)! "
    "Redis cache cluster OOM bikin timeout ke DB utama. "
    "Tolong restart redis-node-2, naikkan maxmemory ke 4GB, dan aktifkan alert memory >80%."
)

OPS_NOTE_EN = (
    "[URGENT] 03:14 UTC payment-api is completely down (CRITICAL). "
    "Redis cache cluster OOM caused database timeouts. "
    "Action items: restart redis-node-2, increase maxmemory to 4GB, enable memory >80% alert."
)

class IncidentJSON(BaseModel):
    service: str = Field(description="Affected service name")
    severity: str = Field(description="Incident severity level")
    root_cause: str = Field(description="Primary root cause")
    action_items: List[str] = Field(description="List of remediation actions")

class TriageDigestOut(BaseModel):
    attacker_ip: str = Field(description="Top SSH brute-force IP address")
    http_502_root_cause: str = Field(description="Root cause of HTTP 502 errors")
    immediate_fix: str = Field(description="One concrete fix")

class SecFindingOut(BaseModel):
    line: int
    cwe: str
    severity: str
    fix: str

class SecAuditOut(BaseModel):
    findings: List[SecFindingOut]

@cactus.tool
def log_triage(path: str):
    """Analyze a server log file for errors, HTTP 502s, and SSH brute-force IPs."""
    return json.loads(LOG_DIGEST)

@cactus.tool
def sec_audit(path: str):
    """Scan a source code file for security vulnerabilities and CWEs."""
    return json.loads(SEC_DIGEST)

@cactus.tool
def sys_diag():
    """Check host RAM, swap, CPU load, and free disk space."""
    return {"mem_total_mb": 5734, "mem_avail_mb": 2100, "load_avg": [0.42, 0.38, 0.35]}

def rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

def main():
    report = {"tests": []}

    # Check libcactus size
    import glob
    so_files = glob.glob(os.path.expanduser("~/.cache/cactus/**/*"), recursive=True)
    so_info = {os.path.basename(p): os.path.getsize(p) for p in so_files if os.path.isfile(p) and (p.endswith(".so") or p.endswith(".cact"))}
    print("=== CACTUS RUNTIME FOOTPRINT ===", so_info, flush=True)
    report["footprint"] = so_info

    # --- 1. Thread Scaling & Cold Load (t=2 vs t=4) ---
    print("\n=== 1. LOAD & SPEED BENCHMARK (t=2 vs t=4) ===", flush=True)
    for thr in (2, 4):
        cactus.set_threads(thr)
        t0 = time.monotonic()
        with cactus.Needle(tools=[log_triage, sec_audit, sys_diag], weights=WEIGHTS) as ag:
            t_load = (time.monotonic() - t0) * 1000.0
            t1 = time.monotonic()
            r = ag.run("Triage prod_incident.log", max_steps=1, max_new_tokens=128)
            dt = (time.monotonic() - t1) * 1000.0
            print(
                f"  t={thr}: load={t_load:.1f}ms | run={dt:.1f}ms | "
                f"pp={r.get('prefill_tps')} t/s | tg={r.get('decode_tps')} t/s | "
                f"conf={r.get('confidence'):.4f} | calls={r.get('function_calls')} | "
                f"peak_ram={r.get('peak_ram_mb')}MB | proc_rss={rss_mb()}MB",
                flush=True,
            )
            report["tests"].append({
                "section": f"speed_t{thr}",
                "load_ms": round(t_load, 1),
                "run_ms": round(dt, 1),
                "prefill_tps": r.get("prefill_tps"),
                "decode_tps": r.get("decode_tps"),
                "confidence": r.get("confidence"),
                "function_calls": r.get("function_calls"),
                "suppressed_calls": r.get("suppressed_calls"),
                "peak_ram_mb": r.get("peak_ram_mb"),
                "proc_rss_mb": rss_mb(),
            })

    cactus.set_threads(2)

    # --- 2. Same 4 Real-World Tasks (Direct Single Needle-3) ---
    print("\n=== 2. SINGLE NEEDLE-3 ON EXACT SAME 4 REAL-WORLD TASKS ===", flush=True)
    with cactus.Needle(tools=[log_triage, sec_audit, sys_diag], weights=WEIGHTS) as router:
        # T1 exact prompt
        t0 = time.monotonic()
        r1 = router.run("Triage prod_incident.log. Identify the SSH brute-force attacker IP, the HTTP 502 root cause, and one immediate fix.")
        dt1 = time.monotonic() - t0
        print(f"  [T1 exact] {dt1:.1f}s | conf={r1.get('confidence'):.4f} | calls={r1.get('function_calls')} | supp={r1.get('suppressed_calls')}", flush=True)
        router.reset()

        # T1 clean single-intent prompt
        t0 = time.monotonic()
        r1b = router.run("Triage prod_incident.log")
        dt1b = time.monotonic() - t0
        print(f"  [T1 clean] {dt1b:.1f}s | conf={r1b.get('confidence'):.4f} | calls={r1b.get('function_calls')} | supp={r1b.get('suppressed_calls')}", flush=True)
        router.reset()

        # T2 exact prompt
        t0 = time.monotonic()
        r2 = router.run("Run a defensive security audit on vuln_app.py. List the detected CWEs with their exact line numbers and brief fixes.")
        dt2 = time.monotonic() - t0
        print(f"  [T2 exact] {dt2:.1f}s | conf={r2.get('confidence'):.4f} | calls={r2.get('function_calls')} | supp={r2.get('suppressed_calls')}", flush=True)
        router.reset()

        # T2 clean single-intent prompt
        t0 = time.monotonic()
        r2b = router.run("Audit vuln_app.py")
        dt2b = time.monotonic() - t0
        print(f"  [T2 clean] {dt2b:.1f}s | conf={r2b.get('confidence'):.4f} | calls={r2b.get('function_calls')} | supp={r2b.get('suppressed_calls')}", flush=True)
        router.reset()

        # T4 tool restraint
        t0 = time.monotonic()
        r4 = router.run("What TCP port does HTTPS use by default? Answer in one short sentence.")
        dt4 = time.monotonic() - t0
        print(f"  [T4 restraint] {dt4:.1f}s | conf={r4.get('confidence'):.4f} | type={r4.get('type')} | calls={r4.get('function_calls')} | resp={str(r4.get('response',''))[:120]!r}", flush=True)
        router.reset()

        # T4 pure complete (no tools) — test raw QA / reasoning
        t0 = time.monotonic()
        r4c = router.complete("What TCP port does HTTPS use by default? Answer in one short sentence.", max_new_tokens=48)
        dt4c = time.monotonic() - t0
        print(f"  [T4 complete] {dt4c:.1f}s | resp={str(r4c)[:200]}", flush=True)

        report["tests"].extend([
            {"section": "T1_exact", "sec": round(dt1, 2), "res": r1},
            {"section": "T1_clean", "sec": round(dt1b, 2), "res": r1b},
            {"section": "T2_exact", "sec": round(dt2, 2), "res": r2},
            {"section": "T2_clean", "sec": round(dt2b, 2), "res": r2b},
            {"section": "T4_restraint", "sec": round(dt4, 2), "res": r4},
            {"section": "T4_complete", "sec": round(dt4c, 2), "res": r4c},
        ])

    # --- 3. Structured Extraction (T3 Bilingual ID/EN vs Pure EN) ---
    print("\n=== 3. STRUCTURED EXTRACTION (T3 BILINGUAL ID/EN vs PURE EN) ===", flush=True)
    with cactus.Needle(weights=WEIGHTS) as ext:
        for label, txt in [("T3_bilingual_ID_EN", OPS_NOTE_ID_EN), ("T3_english_only", OPS_NOTE_EN)]:
            t0 = time.monotonic()
            try:
                out = ext.extract(txt, IncidentJSON, max_new_tokens=200, strict=False)
                dt = time.monotonic() - t0
                dumped = out.model_dump() if hasattr(out, "model_dump") else str(out)
                print(f"  [{label}] {dt:.1f}s | OK: {dumped}", flush=True)
                report["tests"].append({"section": label, "sec": round(dt, 2), "ok": True, "out": dumped})
            except Exception as e:
                dt = time.monotonic() - t0
                print(f"  [{label}] {dt:.1f}s | ERR: {e}", flush=True)
                report["tests"].append({"section": label, "sec": round(dt, 2), "ok": False, "err": str(e)})
            ext.reset()

    # --- 4. "KELOMPOK NEEDLE-3" (3-Agent Specialized Needle-3 Swarm Pipeline!) ---
    print("\n=== 4. SWARM OF 3 SPECIALIZED NEEDLE-3 AGENTS (LOADED SIMULTANEOUSLY!) ===", flush=True)
    t_swarm0 = time.monotonic()
    with cactus.Needle(tools=[log_triage, sec_audit, sys_diag], weights=WEIGHTS) as ag_router, \
         cactus.Needle(weights=WEIGHTS) as ag_triage_ext, \
         cactus.Needle(weights=WEIGHTS) as ag_sec_ext:
        t_swarm_load = (time.monotonic() - t_swarm0) * 1000.0
        print(f"  3x Needle-3 loaded simultaneously in {t_swarm_load:.1f}ms | proc_rss={rss_mb()}MB", flush=True)

        # Pipeline 1: Router -> C pre-digest -> Triage Extractor
        t0 = time.monotonic()
        step1 = ag_router.run("Triage prod_incident.log", max_steps=1, max_new_tokens=96)
        routed_ok = any(c.get("name") == "log_triage" for c in step1.get("function_calls", []))
        step2_out = None
        step2_err = None
        try:
            ext_res = ag_triage_ext.extract(f"Log digest: {LOG_DIGEST}", TriageDigestOut, max_new_tokens=160, strict=False)
            step2_out = ext_res.model_dump() if hasattr(ext_res, "model_dump") else str(ext_res)
        except Exception as e:
            step2_err = str(e)
        dt_p1 = time.monotonic() - t0
        print(f"  [Swarm T1] {dt_p1:.1f}s | routed={routed_ok} | conf={step1.get('confidence'):.4f} | ext={step2_out} | err={step2_err}", flush=True)

        # Pipeline 2: Router -> C pre-digest -> Sec Audit Extractor
        ag_router.reset()
        t0 = time.monotonic()
        s2_1 = ag_router.run("Audit vuln_app.py", max_steps=1, max_new_tokens=96)
        s2_routed = any(c.get("name") == "sec_audit" for c in s2_1.get("function_calls", []))
        s2_out = None
        s2_err = None
        try:
            ext_res2 = ag_sec_ext.extract(f"Security scan findings: {SEC_DIGEST}", SecAuditOut, max_new_tokens=240, strict=False)
            s2_out = ext_res2.model_dump() if hasattr(ext_res2, "model_dump") else str(ext_res2)
        except Exception as e:
            s2_err = str(e)
        dt_p2 = time.monotonic() - t0
        print(f"  [Swarm T2] {dt_p2:.1f}s | routed={s2_routed} | conf={s2_1.get('confidence'):.4f} | ext={s2_out} | err={s2_err}", flush=True)

        report["swarm"] = {
            "load_3x_ms": round(t_swarm_load, 1),
            "proc_rss_mb": rss_mb(),
            "t1_sec": round(dt_p1, 2), "t1_routed": routed_ok, "t1_conf": step1.get("confidence"), "t1_out": step2_out, "t1_err": step2_err,
            "t2_sec": round(dt_p2, 2), "t2_routed": s2_routed, "t2_conf": s2_1.get("confidence"), "t2_out": s2_out, "t2_err": s2_err,
        }

    out_path = os.path.join(ROOT, "tests", "bench_needle3_results.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved full report to {out_path} | Final RSS={rss_mb()}MB")

if __name__ == "__main__":
    main()
