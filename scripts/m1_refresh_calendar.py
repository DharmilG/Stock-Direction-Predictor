"""M1: extend the NSE session calendar from the v2 index fetch.

The v1 calendar stops at 2026-10-28, which makes every later real trading day
look like a "non-session date" in the leakage audit. This rebuilds the calendar
from ^NSEI daily closes (data/raw_v2/IDX_NSEI_DAILY.parquet), which is the same
NSE index the v1 builder uses, and writes it to data/reference/trading_calendar.parquet.

The v1 file is overwritten *in place* on purpose: it is a shared reference, and
stale sessions are a correctness bug for every v2 result that touches a date
after 2026-10-28. Sessions before 2026-10-28 are preserved exactly - the index's
own history is a superset, so the union is idempotent and monotonic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stockml.data.trading_calendar import build_calendar, load_calendar  # noqa: E402
from stockml.utils.io import atomic_write_parquet  # noqa: E402

IDX = ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet"
CAL = ROOT / "data" / "reference" / "trading_calendar.parquet"


def main() -> None:
    old = load_calendar()
    idx = pd.read_parquet(IDX)
    cols = {c.lower(): c for c in idx.columns}
    close_col = cols.get("close", cols.get("adj close", idx.columns[0]))
    frame = pd.DataFrame({"nifty": idx[close_col]})
    # The v1 builder requires a column literally named "nifty".
    if close_col != "nifty":
        frame = frame.rename(columns={close_col: "nifty"})
    sessions = build_calendar(frame)
    print(f"sessions from {IDX.name}: {len(sessions)} "
          f"({sessions[0].date()} .. {sessions[-1].date()})" if len(sessions) else
          "no sessions derived from index")

    # Union, never replace: v1 sessions are a subset of ^NSEI history.
    merged = pd.DatetimeIndex(sorted(set(old) | set(sessions)))
    merged = pd.DatetimeIndex(pd.to_datetime(merged)).drop_duplicates().sort_values()

    if len(merged) > len(old):
        atomic_write_parquet(pd.DataFrame({"session": merged}), CAL)
        print(f"calendar: {len(old)} -> {len(merged)} sessions, "
              f"{merged[0].date()} .. {merged[-1].date()}")
        print(f"added: {len(merged) - len(old)} new sessions")
    else:
        print("no new sessions to add; calendar left unchanged")


if __name__ == "__main__":
    main()