"""Build the frozen v1 research snapshot with a SHA-256 manifest (M0, Alpha Engine v2).

Why this exists
---------------
M1-M6 experiments must not train on a moving, live-fetching dataset: if data
shifts while features are being tweaked, an metric change cannot be attributed
to the feature. This script pins a self-contained local snapshot and a
verifiable manifest so every comparison is reproducible.

What it does
------------
1. Copies the verified v1 tables into ``data/snapshots/<name>/``:
   processed datasets parquet, reference calendar and sector maps, the config
   files, the frozen v1 baseline, the Q0 verdict, and config snapshots.
2. Writes ``MANIFEST.sha256`` with POSIX-style paths relative to the snapshot
   root, so ``sha256sum -c`` (git bash) and the PowerShell snippet in the header
   both verify it.
3. Fails loudly if any source file lies outside the repo root: a path with
   ``..`` would silently escape the snapshot and is a bug, not a feature.

The snapshot directory is gitignored (it is a local, 170 MB research plane).
This script is the reproducible source of truth for rebuilding it.

Usage
-----
    .venv/Scripts/python.exe scripts/build_frozen_snapshot.py
    # or a dated snapshot:
    .venv/Scripts/python.exe scripts/build_frozen_snapshot.py --name nse_v1_2026-12-04
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import shutil
import sys
from datetime import date
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_V2 = REPO_ROOT / "data" / "raw_v2"

FILES = [
    "config/config.yaml",
    "config/q_track.yaml",
    "config/universe_history.json.example",
    "config/universe_v2.yaml",
    "config/symbol_aliases_v2.yaml",
    "data/reference/trading_calendar.parquet",
    "data/reference/sector_map.json",
    "data/reference/sector_map_v2.json",
    "data/reference_v2/eligibility_v2.parquet",
    "results/metrics.json",
    "results/backtest_metrics.json",
    "results/v1_baseline_frozen.json",
    "results/reference_v2_audit.json",
    "results/m1_leakage_audit.json",
    "track_q/phase_0/verdict/q0_d1.json",
]

MANIFEST_HEADER = r"""
# SHA-256 manifest of the frozen v1 research snapshot.
#
# Milestone : M0 (Alpha Engine v2 pivot) -- see DOCS/MASTER_PLAN.md section 15.
# Plan file : C:\\Users\\Ronny\\.opencode\\plan\\2026-12-03-alpha-engine-v2-pivot.md
#
# RULE: every M1-M6 experiment reads from this snapshot; nothing fetches live
# during those milestones. The final 18 months are the sealed holdout
# (test_start 2023-08-29, see metrics.json).
#
# Format: <sha256><two spaces><posix-path relative to the snapshot root>
#
# Verify (git bash, from the snapshot directory):
#   cd data/snapshots/{name} && sha256sum -c MANIFEST.sha256
#
# Verify (PowerShell, from the repo root):
#   Get-Content \"data/snapshots/{name}/MANIFEST.sha256\" |
#     Where-Object {{ $_ -match '^([0-9a-f]{{64}})\s\s(.+)$' }} |
#     ForEach-Object {{
#       $exp = $Matches[1]; $p = $Matches[2]
#       $act = (Get-FileHash 'data/snapshots/{name}/' + $p).Hash
#       if ($act -ne $exp) {{ \"MISMATCH $p\" }} else {{ \"OK $p\" }}
#     }}
#
# ---- files ----
"""


def rel_to(f: str, base: Path) -> str:
    """POSIX path of ``f`` relative to ``base``; raises on any escape attempt."""
    abs_f = Path(os.path.abspath(f)).resolve()
    abs_b = Path(os.path.abspath(str(base))).resolve()
    try:
        return PurePosixPath(*abs_f.relative_to(abs_b).parts).as_posix()
    except ValueError:
        raise RuntimeError(f"{f} is not under {base}; refusing to build a broken snapshot")


def build(name: str) -> int:
    os.chdir(REPO_ROOT)
    snap = REPO_ROOT / "data" / "snapshots" / name

    files = (sorted(glob.glob("data/processed/*_dataset.parquet"))
             + sorted(glob.glob("data/raw_v2/*.NS.parquet"))
             + sorted(glob.glob("data/raw_v2/IDX_*.parquet"))
             + [str(RAW_V2 / "nse_bhavcopy_v2.parquet")]
             + FILES)
    files = [f for f in files if os.path.exists(f)]
    missing = [f for f in FILES if not os.path.exists(f)]
    if missing:
        print("WARNING missing source files:", missing, file=sys.stderr)

    rows = []
    for f in files:
        rel = rel_to(f, REPO_ROOT)
        dest = snap / Path(*PurePosixPath(rel).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # v1_baseline_frozen.json is deliberately read-only on disk; lift the flag
        # on the destination before overwriting, otherwise a rebuild fails.
        if dest.exists():
            dest.chmod(dest.stat().st_mode | 0o200)
        shutil.copy2(f, dest)
        rows.append((hashlib.sha256(Path(f).read_bytes()).hexdigest(), rel))
    rows.sort(key=lambda r: r[1])

    header = MANIFEST_HEADER.replace("{name}", name).lstrip("\n")
    (snap / "MANIFEST.sha256").write_text(
        header + "\n".join(f"{d}  {rel}" for d, rel in rows) + "\n", encoding="utf-8"
    )

    real = sorted(
        PurePosixPath(*p.relative_to(snap).parts).as_posix()
        for p in snap.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    )
    listed = sorted(rel for _, rel in rows)
    extra, gone = sorted(set(real) - set(listed)), sorted(set(listed) - set(real))
    total_mb = sum(p.stat().st_size for p in snap.rglob("*") if p.is_file()) / 1e6

    print(f"snapshot         : data/snapshots/{name}")
    print(f"manifest entries : {len(listed)}")
    print(f"extra on disk    : {extra}")
    print(f"missing on disk  : {gone}")
    print(f"snapshot size    : {total_mb:.1f} MB")
    print("EXIT CHECK: OK" if not extra and not gone else "EXIT CHECK: FAIL")
    return 0 if not extra and not gone else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default=f"nse_v1_{date.today().isoformat()}")
    args = ap.parse_args()
    raise SystemExit(build(args.name))


if __name__ == "__main__":
    main()