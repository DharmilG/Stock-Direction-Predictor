"""M1: NIFTY 200 universe loading and sector map (Alpha Engine v2).

Reads the official NIFTY 200 constituent list with Industry/Sector from
niftyindices.com and writes it to config/universe_v2.yaml and
data/reference/sector_map_v2.json, together with config/symbol_aliases_v2.yaml
for any yfinance .NS mapping corrections.

NIFTY 200 membership is *today's* roster: historical constituent dates are not
published for free, so the M1 manifest records survivorship_adjusted=false and
this module never invents a membership history. It records the roster's own
metadata (date, source, sha256) so any later comparison has something to diff
against.

Deliberately offline-friendly: if niftyindices.com is unreachable from this
machine, the fetch fails loudly and the caller records that failure instead of
silently building a smaller universe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import requests
import yaml

from ..config import ROOT

CSV_URLS = [
    "https://niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
]
REQUEST_TIMEOUT = 30
REQUEST_ATTEMPTS = 3
REQUEST_BACKOFF = (3, 8)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# NSE symbol -> yfinance ticker overrides used only when the mapping is not
# the naive <SYMBOL>.NS. Kept explicit so a silent rename cannot drift.
TICKER_OVERRIDES: dict[str, str] = {}


def fetch_roster() -> tuple[list[dict[str, str]], str]:
    """Fetch the NIFTY 200 constituent CSV. Returns (rows, source_url)."""
    last_error: Exception | None = None
    for url in CSV_URLS:
        for attempt in range(REQUEST_ATTEMPTS):
            try:
                resp = requests.get(
                    url,
                    headers={"User-Agent": USER_AGENT},
                    timeout=REQUEST_TIMEOUT,
                )
                if resp.status_code == 404:
                    last_error = RuntimeError(f"{url} returned 404")
                    continue
                resp.raise_for_status()
                text = resp.text.lstrip("\ufeff")
                rows = list(csv.DictReader(io.StringIO(text)))
                if not rows:
                    raise RuntimeError(f"{url} returned no constituent rows")
                return rows, url
            except Exception as exc:  # noqa: BLE001 - report and try the next source
                last_error = exc
                import time

                if attempt < REQUEST_ATTEMPTS - 1:
                    time.sleep(REQUEST_BACKOFF[attempt])
    raise RuntimeError(f"could not fetch the NIFTY 200 roster: {last_error}")


def _norm(value: Any) -> str:
    return (str(value) if value is not None else "").strip()


def normalise_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only the columns we care about, normalised and de-duplicated."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        symbol = _norm(row.get("Symbol"))
        if not symbol:
            continue
        symbol = symbol.upper()
        if symbol in seen:
            continue
        seen.add(symbol)
        industry = _norm(row.get("Industry") or row.get("Sector"))
        yahoo = TICKER_OVERRIDES.get(symbol, f"{symbol}.NS")
        out.append(
            {
                "symbol": symbol,
                "yahoo_ticker": yahoo,
                "industry": industry,
            }
        )
    out.sort(key=lambda r: r["symbol"])
    return out


def build(rows: list[dict[str, str]], source_url: str) -> dict[str, Any]:
    """Write config/universe_v2.yaml, sector_map_v2.json, symbol_aliases_v2.yaml."""
    config_dir = ROOT / "config"
    ref_dir = ROOT / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_name": "nifty200",
        "source": source_url,
        "fetched_at": date.today().isoformat(),
        "count": len(rows),
        "survivorship_adjusted": False,
        "survivorship_note": (
            "Today's published roster only. NSE does not publish free historical "
            "constituent membership, so per-year active counts must be computed from "
            "the eligibility ledger in v2_eligibility.py, not from this file."
        ),
        "extra_tickers": ["^NSEI", "^INDIAVIX"],
        "symbols": rows,
    }
    (config_dir / "universe_v2.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    sector_map = {r["symbol"]: r["industry"] for r in rows}
    (ref_dir / "sector_map_v2.json").write_text(
        json.dumps(sector_map, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )

    aliases = {
        "generated_at": date.today().isoformat(),
        "ticker_overrides": TICKER_OVERRIDES,
        "note": (
            "Rotate to the yahoo_ticker in universe_v2.yaml instead of hardcoding .NS "
            "when a symbol is renamed (e.g. a scheme of arrangement print)."
        ),
    }
    (config_dir / "symbol_aliases_v2.yaml").write_text(
        yaml.safe_dump(aliases, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "count": len(rows),
        "industries": len(set(r["industry"] for r in rows)),
        "roster_sha16": digest,
        "paths": [
            str(config_dir / "universe_v2.yaml"),
            str(ref_dir / "sector_map_v2.json"),
            str(config_dir / "symbol_aliases_v2.yaml"),
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch the NIFTY 200 roster (M1).")
    ap.add_argument("--from-csv", default="", help="Use a local CSV instead of fetching.")
    args = ap.parse_args()

    if args.from_csv:
        rows = list(csv.DictReader(io.StringIO(Path(args.from_csv).read_text(encoding="utf-8").lstrip("\ufeff"))))
        source = f"file:{args.from_csv}"
    else:
        rows, source = fetch_roster()
    rows = normalise_rows(rows)
    report = build(rows, source)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()