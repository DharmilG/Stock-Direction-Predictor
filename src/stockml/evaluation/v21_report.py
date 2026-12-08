"""v2.1 report assembly: one JSON, one Markdown, one entry point.

Runs the four research blocks, each of which also writes its own artefact so a
long run can be inspected while it is still going, then merges them into the
single pre-registered report `results/v21_confidence_and_justification.{json,md}`.

    python -m stockml.evaluation.v21_report              # everything
    python -m stockml.evaluation.v21_report --from-both  # reuse existing blocks
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import ROOT
from . import v21_common as C

OUT_JSON = ROOT / "results" / "v21_confidence_and_justification.json"
OUT_MD = ROOT / "results" / "v21_confidence_and_justification.md"
LEARNING_CURVES = ROOT / "results" / "v21_learning_curves.json"
RISK_CONTROL = ROOT / "results" / "v21_risk_control.json"
CONFIDENCE = ROOT / "results" / "v21_quantiles_confidence.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def assemble(*, run_curves: bool = True, run_confidence: bool = True,
             run_justification: bool = True, run_risk: bool = True) -> dict[str, Any]:
    """Run every block and merge it into one report."""
    from ..features import v21_justification as J
    from ..models import v21_confidence as V

    guard = C.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "schema": "v21-confidence-and-justification-v1",
        "generated_at": started,
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"],
                       "sealed": guard["sealed"]},
        "blocks": [],
    }

    if run_curves:
        from . import v21_learning_curves as L

        curves = L.main()
        report["learning_curves"] = {
            "history": curves["history"], "breadth": curves["breadth"],
            "verdict": curves["verdict"],
        }
        report["blocks"].append("learning_curves")

    if run_justification:
        flow, meta = J.build_and_tag()
        report["flow_justification"] = {
            "tags": J.tag_forward_returns(flow),
            "tag_counts": flow["flow_tag"].value_counts().to_dict(),
            "truncation": J.truncation_proof(flow),
            "features": J.FLOW_FEATURES, "rows": meta["rows"],
            "as_of": meta["as_of"],
        }
        report["blocks"].append("flow_justification")

    if run_confidence:
        conf = V.main()
        report["quantiles"] = {"coverage": conf["quantile_coverage"]}
        report["risk_coverage"] = conf["risk_coverage"]
        report["calibration_detail"] = conf["calibration_detail"]
        report["ece_target"] = conf["ece_target"]
        report["blocks"].append("confidence")

    if run_risk:
        from . import v21_risk_control as R

        risk = R.main()
        report["sigma60_cap"] = risk["variants"]
        report["sigma60_verdict"] = risk["verdict"]
        report["blocks"].append("sigma60_cap")

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = _summary(report)
    C.write_report(OUT_JSON, report)
    OUT_MD.write_text(C.render_markdown(report), encoding="utf-8")
    return report


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    """The one-paragraph answer to each question the wave asked."""
    out: dict[str, Any] = {}
    lc = report.get("learning_curves", {})
    if lc:
        v = lc.get("verdict", {})
        out["learning_curves"] = {
            "history_ic_gain": v.get("history_ic_gain_full_over_shortest"),
            "breadth_ic_gain": v.get("breadth_ic_gain_full_over_top50"),
            "data_starved": v.get("data_starved"),
            "breadth_limited": v.get("breadth_limited"),
        }
    fj = report.get("flow_justification", {})
    if fj:
        tags = fj.get("tags", {})
        out["flow_justification"] = {
            "truncation_passes": fj.get("truncation", {}).get("passes"),
            "spike_5d_bps": (tags.get("UNJUSTIFIED_SPIKE", {}) or {}).get("excess_5d_bps"),
            "justified_up_5d_bps": (tags.get("JUSTIFIED_UP", {}) or {}).get("excess_5d_bps"),
            "spread_5d_bps": _spread(tags.get("JUSTIFIED_UP"), tags.get("UNJUSTIFIED_SPIKE")),
        }
    q = report.get("quantiles", {})
    if q:
        out["quantile_calibration"] = {
            h: v.get("inside_frac") for h, v in q.get("coverage", {}).items()}
    rc = report.get("risk_coverage", {})
    if rc:
        out["selective_prediction"] = {
            h: {row["coverage"]: row.get("precision") for row in rows}
            for h, rows in rc.items()}
    cap = report.get("sigma60_cap", {})
    if cap:
        out["sigma60_cap"] = {
            "tilt_before": cap["champion"]["sigma_60_tilt"],
            "tilt_after": cap["orthogonalised"]["sigma_60_tilt"],
            "ic_before": cap["champion"]["rank_ic_mean"],
            "ic_after": cap["orthogonalised"]["rank_ic_mean"],
            "sharpe_before": cap["champion"]["backtest"].get("sharpe_net"),
            "sharpe_after": cap["orthogonalised"]["backtest"].get("sharpe_net"),
        }
    return out


def _spread(a: dict[str, Any] | None, b: dict[str, Any] | None) -> float | None:
    if not a or not b:
        return None
    x, y = a.get("excess_5d_bps"), b.get("excess_5d_bps")
    return None if x is None or y is None else x - y


def main() -> dict[str, Any]:
    """Run every block and merge it into one report.

    Each block also writes its own artefact first, so a long run can be inspected
    while later blocks are still going, and `--reuse` can rebuild the merged
    report from those without re-running any model.

    `--reuse` must not fall through to `assemble` with every block disabled:
    `assemble` always writes the merged report, so calling it with nothing to
    run would overwrite the confidence block's own artefact - which lives at a
    different path now - and, before that split, the block's output itself.
    """
    ap = argparse.ArgumentParser(description="v2.1 report assembly")
    ap.add_argument("--no-curves", action="store_true")
    ap.add_argument("--no-confidence", action="store_true")
    ap.add_argument("--no-justification", action="store_true")
    ap.add_argument("--no-risk", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="rebuild the merged report from the block artefacts "
                         "already on disk, without re-running any model")
    args = ap.parse_args()

    if args.reuse:
        report = _assemble_from_disk()
    else:
        report = assemble(run_curves=not args.no_curves,
                          run_confidence=not args.no_confidence,
                          run_justification=not args.no_justification,
                          run_risk=not args.no_risk)
    print(json.dumps({"blocks": report["blocks"], "summary": report["summary"]},
                     indent=2, default=str))
    return report


def _assemble_from_disk() -> dict[str, Any]:
    """Rebuild the merged report from the block artefacts already on disk."""
    guard = C.audit_touch_log()
    report: dict[str, Any] = {
        "schema": "v21-confidence-and-justification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"],
                       "sealed": guard["sealed"]},
        "blocks": [],
    }
    lc = _load(LEARNING_CURVES)
    if lc:
        report["learning_curves"] = {"history": lc["history"], "breadth": lc["breadth"],
                                     "verdict": lc["verdict"]}
        report["blocks"].append("learning_curves")
    conf = _load(CONFIDENCE)
    if conf and "quantile_coverage" in conf:
        report["quantiles"] = {"coverage": conf["quantile_coverage"]}
        report["risk_coverage"] = conf["risk_coverage"]
        report["calibration_detail"] = conf["calibration_detail"]
        report["ece_target"] = conf["ece_target"]
        report["blocks"].append("confidence")
    elif conf:
        # the block artefact is the merged report's own shape, which means the
        # confidence module's output was overwritten before it could be merged;
        # say so rather than silently dropping the block
        print("WARNING: %s is not a confidence block artefact (its keys are %s); "
              "re-run `python -m stockml.models.v21_confidence`"
              % (CONFIDENCE.name, sorted(conf)[:6]))
    rc = _load(RISK_CONTROL)
    if rc:
        report["sigma60_cap"] = rc["variants"]
        report["sigma60_verdict"] = rc["verdict"]
        report["blocks"].append("sigma60_cap")

    # the justification block has no separate artefact of its own, so it is
    # recomputed here: it is the cheapest block (~40s) and it keeps a rebuilt
    # report from silently losing the flow-justification section
    from ..features import v21_justification as J

    flow, meta = J.build_and_tag()
    report["flow_justification"] = {
        "tags": J.tag_forward_returns(flow),
        "tag_counts": flow["flow_tag"].value_counts().to_dict(),
        "truncation": J.truncation_proof(flow),
        "features": J.FLOW_FEATURES, "rows": meta["rows"], "as_of": meta["as_of"],
    }
    report["blocks"].append("flow_justification")

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = _summary(report)
    C.write_report(OUT_JSON, report)
    OUT_MD.write_text(C.render_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()