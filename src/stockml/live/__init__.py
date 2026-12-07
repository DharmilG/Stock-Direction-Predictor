"""M7: live shadow / paper-trading engine for the frozen v2 champion.

Nothing in this package retrains, re-tunes or re-shops. It consumes the frozen
champion in config/champion_v2.yaml and the frozen M4/M6.6 artifacts, and it
appends forward-looking shadow records that are reconciled only once their
20-session horizon has actually traded.

Every entry point here is a view or an append. The frozen research plane in
data/raw_v2 and the snapshots in data/snapshots are read-only inputs.
"""