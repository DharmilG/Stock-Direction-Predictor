"""Deterministic boilerplate pre-filter for NSE corporate filings (v2.4).

Before any GPU call, pure routine-compliance noise is dropped with auditable
regex/subject rules. Every dropped filing carries the rule that dropped it, so
the filter's recall can be audited by reading the dropped pile - a filter that
cannot be audited is just a smaller dataset with unknown contents.

The quarterly-results tag lives here too, so the exact filing timestamps that
anchor a future fundamentals wave are marked at ingest time.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

# (reason, subject pattern, text pattern) - matched case-insensitively
BOILERPLATE_RULES: list[tuple[str, str, str | None]] = [
    ("trading_window_closure",
     r"trading window|closure of trading window|re-?opening of trading window", None),
    ("share_certificate",
     r"loss of share certificate|duplicate share certificate|issue of duplicate", None),
    ("newspaper_advertisement",
     r"newspaper|advertisement.*published|published.*advertisement|copy of newspaper", None),
    ("postal_ballot_notice",
     r"postal ballot", None),
    ("iepf_transfer",
     r"\bIEPF\b|investor education and protection fund",
     r"\bIEPF\b|investor education and protection fund"),
    ("restoration_of_immovable_property",
     r"restoration of immovable property", None),
    ("book_closure_intimation_only",
     r"intimation of book closure|book closure.*intimation", None),
    ("newspaper_publication",
     r"newspaper publication|published in.*newspaper", None),
]

OUTCOME_MARKERS = (
    "outcome", "transcript", "earnings", "revenue", "profit", "results",
    "presentation", "investor presentation", "recorded", "weblink",
)
MEET_SUBJECT = re.compile(
    r"analyst|institutional investor|investor meet|conference call|investor call|"
    r"investors' conference|nbfc|earnings call", re.IGNORECASE)

QUARTERLY_RE = re.compile(
    r"financial result|quarterly result|results for the quarter|"
    r"quarter ended|unaudited.*financial|audited.*financial results|"
    r"outcome of.*board meeting.*result|standalone.*result|consolidated.*result",
    re.IGNORECASE)


def is_quarterly_result_filing(subject: str, text: str) -> bool:
    """True for filings that carry quarterly financial results."""
    return bool(QUARTERLY_RE.search(f"{subject or ''} {text or ''}"))


def classify(subject: str, text: str) -> tuple[bool, str]:
    """Return (keep_for_kev, reason). Deterministic and auditable."""
    subj = str(subject or "")
    body = str(text or "")
    blob = f"{subj} {body}".lower()
    if len(body.strip()) < 40 and len(subj.strip()) < 10:
        return False, "empty_or_trivial_text"
    for reason, subj_pat, text_pat in BOILERPLATE_RULES:
        if re.search(subj_pat, subj, flags=re.IGNORECASE):
            return False, reason
        if text_pat and re.search(text_pat, body, flags=re.IGNORECASE):
            return False, reason
    if MEET_SUBJECT.search(subj):
        # an intimation with no outcome attached is meeting logistics, not news;
        # anything carrying results/presentation/transcript content stays
        if not any(m in blob for m in OUTCOME_MARKERS):
            return False, "investor_meet_intimation_no_outcome"
    if "shareholders meeting" in subj.lower() and "outcome" not in blob \
            and "resolution" not in blob and "approved" not in blob:
        return False, "shareholder_meeting_notice_only"
    if "trading window" in blob and "results" not in blob:
        return False, "trading_window_closure"
    return True, "material_candidate"


def apply_filter(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add keep/drop columns and return the report counts.

    Dedupe happens first on (symbol, text_sha) within a rolling day: the same
    filing retransmitted by NSE with a new seq id must not be scored twice.
    """
    df = frame.copy()
    df["is_quarterly_result_filing"] = [
        is_quarterly_result_filing(s, t) for s, t in zip(df["subject"], df["text"])]
    df = df.sort_values(["symbol", "published_utc"]).reset_index(drop=True)
    keep_mask = pd.Series(True, index=df.index)
    seen: dict[tuple[str, str], pd.Timestamp] = {}
    dup = pd.Series(False, index=df.index)
    for i, row in enumerate(df.itertuples()):
        key = (str(row.symbol), str(getattr(row, "text_sha", "")))
        prev = seen.get(key)
        if prev is not None and (row.published_utc - prev).days <= 1:
            dup.iloc[i] = True
        else:
            seen[key] = row.published_utc
    decisions = [classify(s, t) for s, t in zip(df["subject"], df["text"])]
    df["keep_for_kev"] = [k and not d for (k, _r), d in zip(decisions, dup)]
    df["filter_reason"] = [r if not d else "duplicate_retransmission"
                           for (_k, r), d in zip(decisions, dup)]
    raw = int(len(df))
    kept = int(df["keep_for_kev"].sum())
    by_reason = df.loc[~df["keep_for_kev"], "filter_reason"].value_counts().to_dict()
    report = {
        "raw_filings": raw,
        "material_queued": kept,
        "dropped": raw - kept,
        "dropped_by_reason": {str(k): int(v) for k, v in by_reason.items()},
        "quarterly_result_filings": int(df["is_quarterly_result_filing"].sum()),
        "quarterly_kept": int((df["keep_for_kev"]
                                & df["is_quarterly_result_filing"]).sum()),
    }
    return df, report