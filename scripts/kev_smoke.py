"""Wave v2.4 Step 1: kev-4b smoke test & throughput benchmark (gated).

Verifies the local Ollama `/v1/systemone` endpoint with model `kev-4b` on the
RTX 3050 6GB, then scores 25 real historical NSE filings from the existing
50-symbol archive with all five typed questions in ONE shared-state forward
pass per filing. Measures latency, peak VRAM and parse-failure rate, and prints
five scored samples for sanity.

The schema was discovered empirically (see module docstring in
`stockml.data.fo_bhavcopy`-style probing during v2.4 Step 1):

    POST /v1/systemone
    {"model": "kev-4b", "state": "<filing text>",
     "questions": {
        "<name>": {"type": "noul",   "instructions": "..."},
        "<name>": {"type": "choice", "instructions": "...",
                   "criteria": {"<label>": "<definition>", ...}},
        "<name>": {"type": "score",  "instructions": "...",
                   "criteria": ["<level 1>", ..., "<level 5>"]}}}

`score` answers come back as a 0-based expected index over the criteria list,
so the 1-5 level is index + 1 (index 2 is neutral).

Run:  .venv\\Scripts\\python.exe scripts\\kev_smoke.py [--n 25]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

import pandas as pd
import requests

BASE = "http://localhost:11434"
ARCHIVE = Path("data/raw/announcements")
OUT = Path("results/kev_smoke_report.json")
MODEL = "kev-4b"
WINDOW_START = pd.Timestamp("2020-01-01")
WINDOW_END = pd.Timestamp("2025-11-30")
MAX_CHARS = 6000

QUESTIONS: dict[str, Any] = {
    "earnings_or_guidance_surprise": {
        "type": "score",
        "instructions": ("Rate the earnings or guidance surprise in this filing "
                         "relative to expectations. Judge only what the text says; "
                         "if there is no earnings or guidance content, rate it neutral."),
        "criteria": [
            "Major miss: earnings far below expectations or a major guidance cut",
            "Miss: earnings below expectations or a slight guidance cut",
            "Neutral: in line with expectations, or no earnings/guidance content",
            "Beat: earnings above expectations or a slight guidance raise",
            "Major beat: earnings far above expectations or a major guidance raise",
        ],
    },
    "catalyst_direction": {
        "type": "choice",
        "instructions": "What is the directional catalyst of this filing for the stock?",
        "criteria": {
            "strongly_positive": "A major positive catalyst likely to materially raise the share price.",
            "mildly_positive": "A modestly positive development.",
            "neutral": "No directional catalyst; routine, expected or already known.",
            "mildly_negative": "A modestly negative development.",
            "strongly_negative": "A major negative catalyst likely to materially lower the share price.",
        },
    },
    "materiality": {
        "type": "noul",
        "instructions": ("Is this filing economically material to the company's "
                         "revenue, margins, order book or governance?"),
    },
    "governance_or_regulatory_risk": {
        "type": "noul",
        "instructions": ("Does this filing indicate governance or regulatory risk: "
                         "SEBI or regulatory action, a tax demand, litigation, an "
                         "auditor or key-personnel exit, or a promoter pledge?"),
    },
    "catalyst_type": {
        "type": "choice",
        "instructions": "What type of catalyst is this filing?",
        "criteria": {
            "earnings_results": "Quarterly/annual results, earnings or guidance.",
            "order_or_contract_win": "A contract award, order win or major agreement.",
            "capex_or_expansion": "Capacity expansion, capex plan or new plant/project.",
            "ma_or_demerger": "Acquisition, merger, demerger, stake sale or corporate restructuring.",
            "capital_action": "Dividend, buyback, rights/bonus issue, fundraise or debt action.",
            "regulatory_or_governance": "Regulatory action, litigation, tax demand or governance event.",
            "routine_compliance": "Routine compliance intimation with no material catalyst.",
        },
    },
}


def gpu_used_mb() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def verify_endpoint(session: requests.Session) -> dict[str, Any]:
    tags = session.get(f"{BASE}/api/tags", timeout=15)
    models = [m["name"] for m in tags.json().get("models", [])]
    ok = any(m.startswith("kev-4b") for m in models)
    return {"tags_http": tags.status_code, "models": models,
            "kev_registered": ok}


def load_filings(n: int) -> pd.DataFrame:
    frames = []
    for path in sorted(ARCHIVE.glob("*.parquet")):
        f = pd.read_parquet(path, columns=["article_id", "published_utc", "symbol",
                                           "subject", "text", "text_sha"])
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["published_utc"] = pd.to_datetime(df["published_utc"], errors="coerce")
    df = df[(df["published_utc"] >= WINDOW_START) & (df["published_utc"] <= WINDOW_END + pd.Timedelta(days=1))]
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.len() >= 80].sort_values("published_utc").reset_index(drop=True)
    if len(df) <= n:
        return df
    # evenly spaced across the whole window so the sample spans regimes
    idx = df.index[(pd.Series(range(len(df))) * n // len(df)).to_numpy()].to_numpy()
    picked = df.iloc[sorted(set(idx.tolist()))]
    return picked.head(n).reset_index(drop=True)


def score_one(session: requests.Session, text: str) -> tuple[dict[str, Any] | None, str | None]:
    state = text[:MAX_CHARS]
    try:
        r = session.post(f"{BASE}/v1/systemone",
                         json={"model": MODEL, "state": state, "questions": QUESTIONS},
                         timeout=600)
    except Exception as exc:                       # noqa: BLE001
        return None, f"request failed: {exc}"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    try:
        body = r.json()
        answers = body["answers"]
        out: dict[str, Any] = {}
        surv = answers["earnings_or_guidance_surprise"]
        out["earnings_surprise_level"] = float(surv["score"]) + 1.0   # 0-based -> 1..5
        out["earnings_surprise_probs"] = surv["probabilities"]
        out["catalyst_direction"] = answers["catalyst_direction"]["choice"]
        out["catalyst_direction_probs"] = answers["catalyst_direction"]["probabilities"]
        out["materiality_prob"] = float(answers["materiality"]["noul"])
        out["governance_risk_prob"] = float(answers["governance_or_regulatory_risk"]["noul"])
        out["catalyst_type"] = answers["catalyst_type"]["choice"]
        out["catalyst_type_probs"] = answers["catalyst_type"]["probabilities"]
        out["usage"] = body.get("usage")
        return out, None
    except Exception as exc:                       # noqa: BLE001
        return None, f"parse failed: {exc}: {r.text[:200]}"


def main() -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="kev-4b smoke test (v2.4 Step 1)")
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()

    session = requests.Session()
    print("=== endpoint verification ===")
    verify = verify_endpoint(session)
    print(json.dumps(verify, indent=1))
    if not verify["kev_registered"]:
        print("STOP: kev-4b is not registered. Run: ollama create kev-4b -f <Modelfile>")
        return {"status": "STOP_NOT_REGISTERED", **verify}

    filings = load_filings(args.n)
    print(f"\n=== scoring {len(filings)} filings (one forward pass each) ===")
    results = []
    failures = []
    peak = gpu_used_mb() or 0.0
    total_ms = 0.0
    for i, row in filings.iterrows():
        before = gpu_used_mb() or 0.0
        t0 = time.perf_counter()
        scored, err = score_one(session, str(row["text"]))
        ms = (time.perf_counter() - t0) * 1000.0
        after = gpu_used_mb() or 0.0
        peak = max(peak, before, after)
        total_ms += ms
        subj = str(row["subject"])[:90]
        if err:
            failures.append({"symbol": row["symbol"], "subject": subj, "error": err})
            print(f"[{i}] FAIL {row['symbol']} {err} ({ms:.0f} ms)")
            continue
        results.append({"symbol": row["symbol"], "published_utc": str(row["published_utc"]),
                        "subject": subj, "latency_ms": round(ms, 1), **scored})
        print(f"[{i}] {row['symbol']:<14} {ms:7.0f} ms  mat={scored['materiality_prob']:.2f} "
              f"gov={scored['governance_risk_prob']:.2f} dir={scored['catalyst_direction']:<18} "
              f"type={scored['catalyst_type']}")
    n = len(filings)
    report = {
        "schema": "kev-smoke-v1",
        "endpoint": verify,
        "model": MODEL,
        "n_requested": n,
        "n_scored": len(results),
        "n_failed": len(failures),
        "failure_rate": (len(failures) / n) if n else None,
        "latency_ms_mean": (total_ms / n) if n else None,
        "peak_vram_mb": peak,
        "questions": list(QUESTIONS),
        "samples": results[:5],
        "all_scored": results,
        "failures": failures,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print()
    print(f"scored {len(results)}/{n} | failures {len(failures)} "
          f"({report['failure_rate']:.0%} if any) | mean latency "
          f"{report['latency_ms_mean']:.0f} ms/filing | peak VRAM {peak:.0f} MB")
    print("\n--- 5 samples ---")
    for s in results[:5]:
        print(json.dumps(s, default=str)[:600])
    return report


if __name__ == "__main__":
    main()