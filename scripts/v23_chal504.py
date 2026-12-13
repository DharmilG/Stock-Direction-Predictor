import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

from stockml.live import challenger_v22b as CH
from stockml.live.daily_runner import calendar

t0 = time.time()
m = CH.train_challenger(cap_sessions=504)
print("trained cap504:", m["h20"]["models"], m["h5"]["models"],
      "train windows:", m["h20"]["train_window"], m["h5"]["train_window"],
      "%.1fs" % (time.time() - t0))
out = CH.run_challenger(sessions=calendar())
print("run:", out["decision_date"], "eligible", out["eligible"], out["ledger_b"])
for r in out["top15"][:10]:
    print("  %2d %-11s %-28s %+.4f %.2f%%" % (r["rank_b"], r["symbol"], r["sector"],
                                             r["score_b"], r["target_weight_b"] * 100))
print("elapsed %.1fs" % (time.time() - t0))