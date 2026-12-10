#!/usr/bin/env python3
"""Require a completed GDS and clear automated checks for a Caravel OpenLane run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from n2s.backend.openlane import inspect_openlane_results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = inspect_openlane_results(args.design_dir)
    required_stages = ("synthesis", "floorplan", "placement", "clock_tree_synthesis", "routing")
    stages = report.get("stage_summary", {})
    missing_stages = [name for name in required_stages if not stages.get(name)]
    summary = {
        "schema": "n2s.caravel-physical-gate/v1",
        "design_dir": str(args.design_dir.resolve()),
        "run_dir": report.get("run_dir"),
        "gds_generated": report.get("gds_generated", False),
        "automated_checks": report.get("automated_checks", {}),
        "automated_checks_clear": report.get("automated_checks_clear", False),
        "signoff_blockers": report.get("signoff_blockers", []),
        "stage_summary": stages,
        "missing_required_stages": missing_stages,
        "foundry_signoff_verified": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

    failures = []
    if not summary["gds_generated"]:
        failures.append("final_gds_missing")
    if missing_stages:
        failures.append("missing_stages:" + ",".join(missing_stages))
    if not summary["automated_checks_clear"]:
        failures.extend(summary["signoff_blockers"] or ["automated_checks_not_clear"])
    if failures:
        raise SystemExit("Caravel physical gate failed: " + "; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
