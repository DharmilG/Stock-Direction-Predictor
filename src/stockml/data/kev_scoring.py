"""Resumable kev-4b scoring ledger for material NSE filings (v2.4 Step 2.2).

One shared-state forward pass per filing answers all five typed questions
(earnings surprise score, catalyst direction, materiality, governance risk,
catalyst type). The ledger is the checkpoint: every batch is fsync'd via atomic
parquet writes keyed on `article_id`, so an interrupted run resumes exactly
where it stopped and a completed filing is never rescored.

Concurrency was measured in Step 1: 1 worker ~0.37 filings/s, 4 workers
1.34/s, 8 workers 1.63/s on the RTX 3050. Six workers balances throughput
against thermals, and a thermal guard pauses between batches above 80C rather
than letting the laptop throttle mid-ledger.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ..config import ROOT
from ..utils.io import atomic_write_parquet
from . import filing_filter as FF

LEDGER = ROOT / "data" / "v24" / "kev_event_ledger.parquet"
ANNOUNCEMENTS = ROOT / "data" / "v24" / "announcements_nifty200.parquet"
BASE = "http://localhost:11434"
MODEL = "kev-4b"
MAX_CHARS = 6000
THERMAL_PAUSE_C = 80.0
THERMAL_RESUME_C = 76.0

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

DIRECTION_VALUES = {"strongly_negative": -2.0, "mildly_negative": -1.0,
                    "neutral": 0.0, "mildly_positive": 1.0, "strongly_positive": 2.0}


def gpu_temp_c() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def _wait_for_cool() -> None:
    while True:
        temp = gpu_temp_c()
        if temp is None or temp <= THERMAL_RESUME_C:
            return
        time.sleep(30)


def parse_answers(body: dict[str, Any]) -> dict[str, Any]:
    """Normalise one SystemOne response into scalar ledger fields."""
    answers = body["answers"]
    surv = answers["earnings_or_guidance_surprise"]
    direction = answers["catalyst_direction"]
    ctype = answers["catalyst_type"]
    return {
        "earnings_level": float(surv["score"]) + 1.0,      # 0-based index -> 1..5
        "earnings_probs": surv["probabilities"],
        "catalyst_direction": direction["choice"],
        "direction_probs": direction["probabilities"],
        "direction_confidence": direction.get("confidence"),
        "materiality_prob": float(answers["materiality"]["noul"]),
        "governance_prob": float(answers["governance_or_regulatory_risk"]["noul"]),
        "catalyst_type": ctype["choice"],
        "type_probs": ctype["probabilities"],
        "input_tokens": (body.get("usage") or {}).get("input_tokens"),
    }


def score_text(session: requests.Session, text: str) -> dict[str, Any]:
    r = session.post(f"{BASE}/v1/systemone",
                     json={"model": MODEL, "state": str(text)[:MAX_CHARS],
                           "questions": QUESTIONS}, timeout=600)
    r.raise_for_status()
    return parse_answers(r.json())


# the sleeve's decay lookback is capped at 20 sessions and the OOF span starts
# 2022-01-06, so filings decided before 2021-12-06 cannot influence any scored
# session. They stay in the announcements plane (and any already scored stay in
# the ledger) but are not queued: at ~1.4 filings/s they would add ~6 GPU-hours
# of provably inert compute.
QUEUE_MIN_DECISION_DATE = pd.Timestamp("2021-12-06")


def load_queue(announcements: pd.DataFrame | None = None,
               min_decision_date: pd.Timestamp | None = QUEUE_MIN_DECISION_DATE
               ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Material filings from the backfill, after the boilerplate filter."""
    df = announcements if announcements is not None else pd.read_parquet(ANNOUNCEMENTS)
    filtered, report = FF.apply_filter(df)
    queue = filtered[filtered["keep_for_kev"]].copy()
    if min_decision_date is not None:
        before = int(len(queue))
        queue = queue[pd.to_datetime(queue["decision_date"]) >= pd.Timestamp(min_decision_date)]
        report["excluded_before_queue_window"] = before - int(len(queue))
        report["queue_min_decision_date"] = str(pd.Timestamp(min_decision_date).date())
        report["queue_scope_reason"] = (
            "filings decided before 2021-12-06 cannot reach any OOF session "
            "under the sleeve's exact 20-session decay cap")
    report["estimated_gpu_hours_at_1.5_per_s"] = round(len(queue) / 1.5 / 3600.0, 2)
    return queue, report


def _existing_ids() -> set[str]:
    if not LEDGER.exists():
        return set()
    return set(pd.read_parquet(LEDGER, columns=["article_id"])["article_id"].astype(str))


def _flush(rows: list[dict[str, Any]]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    have = pd.read_parquet(LEDGER) if LEDGER.exists() else pd.DataFrame()
    merged = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if len(have) \
        else pd.DataFrame(rows)
    merged = merged.drop_duplicates(subset=["article_id"], keep="first")
    merged = merged.sort_values(["decision_date", "symbol"]).reset_index(drop=True)
    atomic_write_parquet(merged, LEDGER)


def run_ledger(workers: int = 6, batch: int = 250, limit: int | None = None,
               queue: pd.DataFrame | None = None) -> dict[str, Any]:
    """Score every queued filing not already in the ledger. Resumable."""
    if queue is None:
        queue, report = load_queue()
    else:
        report = {"total": int(len(queue))}
    done_ids = _existing_ids()
    todo = queue[~queue["article_id"].astype(str).isin(done_ids)].copy()
    if limit:
        todo = todo.head(limit)
    print(f"queue: {len(todo)} to score ({len(done_ids)} already ledgered)", flush=True)

    local = threading.local()

    def _worker(row: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        text = f"{row.get('subject') or ''}. {row.get('text') or ''}"
        t0 = time.perf_counter()
        try:
            ans = score_text(local.session, text)
            status, error = "ok", ""
        except Exception as exc:                       # noqa: BLE001
            ans, status, error = {}, "failed", str(exc)[:200]
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "article_id": str(row["article_id"]), "symbol": row["symbol"],
            "decision_date": pd.Timestamp(row["decision_date"]),
            "published_utc": pd.Timestamp(row["published_utc"]),
            "subject": str(row.get("subject") or "")[:200],
            "is_quarterly_result_filing": bool(row.get("is_quarterly_result_filing")),
            "earnings_level": ans.get("earnings_level"),
            "catalyst_direction": ans.get("catalyst_direction"),
            "materiality_prob": ans.get("materiality_prob"),
            "governance_prob": ans.get("governance_prob"),
            "catalyst_type": ans.get("catalyst_type"),
            "p_strongly_positive": (ans.get("direction_probs") or {}).get("strongly_positive"),
            "p_strongly_negative": (ans.get("direction_probs") or {}).get("strongly_negative"),
            "direction_expected": (sum(float(p) * DIRECTION_VALUES.get(k, 0.0)
                                        for k, p in (ans.get("direction_probs") or {}).items())
                                   if ans else None),
            "probs_json": json.dumps({"earnings": ans.get("earnings_probs"),
                                      "direction": ans.get("direction_probs"),
                                      "type": ans.get("type_probs")}, default=str),
            "latency_ms": round(ms, 1), "status": status, "error": error,
            "scored_at": datetime.now(timezone.utc).isoformat(),
        }

    rows: list[dict[str, Any]] = []
    scored = failed = 0
    todo_rows = todo.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(todo_rows), batch):
            temp = gpu_temp_c()
            if temp is not None and temp > THERMAL_PAUSE_C:
                print(f"  thermal pause at {temp:.0f}C (> {THERMAL_PAUSE_C:.0f}C)", flush=True)
                _wait_for_cool()
            chunk = todo_rows[start:start + batch]
            for out in pool.map(_worker, chunk):
                rows.append(out)
                if out["status"] == "ok":
                    scored += 1
                else:
                    failed += 1
            _flush(rows)
            rows = []
            print(f"  ledgered {scored} ok / {failed} failed "
                  f"({min(start + batch, len(todo_rows))}/{len(todo_rows)}) "
                  f"temp={gpu_temp_c()}", flush=True)
    return {"queued_total": int(len(queue)), "scored_now": int(scored),
            "failed_now": int(failed), "ledger_rows": int(len(_existing_ids())),
            "filter_report": report}


def main() -> None:
    ap = argparse.ArgumentParser(description="kev-4b scoring ledger (v2.4 Step 2)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--count-only", action="store_true",
                    help="report the material queue size and estimated runtime")
    args = ap.parse_args()
    if args.count_only:
        queue, report = load_queue()
        print(json.dumps(report, indent=2))
        return
    print(json.dumps(run_ledger(workers=args.workers, batch=args.batch,
                                limit=args.limit), indent=2, default=str))


if __name__ == "__main__":
    main()