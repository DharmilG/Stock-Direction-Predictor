import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")
import pandas as pd

from stockml.validation import v2_walk_forward as WF

cal = pd.DatetimeIndex(
    pd.to_datetime(pd.read_parquet("data/reference/trading_calendar.parquet").iloc[:, 0])
).tz_localize(None)
s = cal[(cal >= "2020-01-02") & (cal <= "2025-11-28")]
print("sessions", len(s), s[0].date(), s[-1].date())
for h in (5, 10, 20):
    folds = WF.split_sessions(s, h)
    a = WF.window_overlap_violations(folds, h)
    f = folds[0]
    print("h=%d folds=%d viol=%d ok=%s | fold0 train=%s val=%s test=%s val_len=%d gap=%d test_start=%s"
          % (h, len(folds), a["violations"], a["ok"], f["inner_train"], f["inner_val"],
             f["oof_test"], f["val_sessions"], f["gap_sessions"], f["test_start_session"]))
    last = folds[-1]
    print("   last fold test", last["test_start_session"], "..", last["test_end_session"],
          "len", last["test_sessions"])