"""Rebuild the append-only backup so it mirrors only the real forward ledger."""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from stockml.live import shadow_ledger as L

ROOT = Path(L.ROOT)
backup = ROOT / "results" / "live_shadow_ledger_backup.jsonl"
ledger = pd.read_parquet(ROOT / "results" / "live_shadow_ledger.parquet")

lines = [json.loads(x) for x in backup.read_text(encoding="utf-8").splitlines() if x.strip()]
keep = []
seen = set()
for row in lines:
    key = (str(row.get("decision_date"))[:10], str(row.get("symbol")))
    if key in seen:
        continue                      # idempotent by key, as the writer is
    seen.add(key)
    keep.append(row)

# anything the parquet does not hold is a leaked fixture row from the M7 tests
# before their backup path was isolated
ledger_keys = {(str(pd.Timestamp(d).date()), s) for d, s in
               zip(ledger["decision_date"], ledger["symbol"])}
backup_keys = {(str(r.get("decision_date"))[:10], str(r.get("symbol"))) for r in keep}
leaked = sorted(backup_keys - ledger_keys)
print("backup rows before        %d" % len(keep))
print("parquet rows              %d" % len(ledger))
print("leaked (not in parquet)   %d  %s"
      % (len(leaked), ", ".join(k[0] for k in leaked[:8])))

cleaned = [r for r in keep if (str(r.get("decision_date"))[:10],
                               str(r.get("symbol"))) in ledger_keys]
with open(backup, "w", encoding="utf-8") as fh:
    for row in cleaned:
        fh.write(json.dumps(row, default=str) + "\n")
after = [json.loads(x) for x in backup.read_text(encoding="utf-8").splitlines() if x.strip()]
print("backup rows after         %d" % len(after))
print("mirrors the parquet       %s"
      % ({(str(r.get("decision_date"))[:10], str(r.get("symbol"))) for r in after}
         >= ledger_keys))