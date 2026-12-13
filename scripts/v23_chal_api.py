import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

from fastapi.testclient import TestClient

from stockml.api.server import app

with TestClient(app) as client:
    for path in ("/dashboard/v2/live/challenger", "/dashboard/v2/live/latest",
                 "/dashboard/v2/live/summary-5d", "/dashboard/v2/live/health"):
        r = client.get(path)
        print("%-42s %s" % (path, r.status_code))
    d = client.get("/dashboard/v2/live/challenger").json()
    print("mode:", d.get("mode"))
    data = d["data"]
    print("variant:", data["variant"], "| date:", data["decision_date"],
          "| eligible:", data["eligible"], "| ledger_b_rows:", data["ledger_b_rows"])
    print("top15 B:", [r["symbol"] for r in data["top15"]])
    print("comparison:", json.dumps(data["comparison_vs_a"], default=str)[:300])
    spec = client.get("/openapi.json").json()
    print("total paths:", len(spec["paths"]),
          "| live paths:", sorted(p for p in spec["paths"] if "/v2/live" in p))