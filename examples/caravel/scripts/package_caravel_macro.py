#!/usr/bin/env python3
"""Copy verified OpenLane macro views to the Caravel wrapper's expected paths."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _latest_run(design_dir: Path) -> Path:
    runs = design_dir / "runs"
    candidates = [p for p in runs.iterdir() if p.is_dir()] if runs.is_dir() else []
    if not candidates:
        raise SystemExit(f"No OpenLane runs found in {runs}.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _one(root: Path, patterns: tuple[str, ...], label: str) -> Path:
    for pattern in patterns:
        matches = sorted(p for p in root.rglob(pattern) if p.is_file())
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SystemExit(
                f"Expected one preferred {label} matching {pattern!r}, "
                f"found {len(matches)}: " + ", ".join(str(p) for p in matches[:8])
            )
    raise SystemExit(
        f"Could not locate {label} in {root}; tried " + ", ".join(patterns)
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--design-dir",
        type=Path,
        default=repo_root / "examples" / "caravel" / "openlane" / "n2s_caravel_user_project",
    )
    args = parser.parse_args()
    design_dir = args.design_dir.expanduser().resolve()
    run_dir = _latest_run(design_dir)
    final_dir = run_dir / "final"
    if not final_dir.is_dir():
        raise SystemExit(f"OpenLane final directory does not exist: {final_dir}")

    name = "n2s_caravel_user_project"
    sources = {
        "gds": _one(final_dir, ("n2s_caravel_user_project.gds",), "GDS"),
        "lef": _one(final_dir, ("n2s_caravel_user_project.lef",), "LEF"),
        "nl": _one(final_dir, ("n2s_caravel_user_project.nl.v", "n2s_caravel_user_project.v"), "gate-level Verilog"),
        "min_spef": _one(final_dir, ("n2s_caravel_user_project.min.spef",), "min SPEF"),
        "nom_spef": _one(final_dir, ("n2s_caravel_user_project.nom.spef",), "nom SPEF"),
        "max_spef": _one(final_dir, ("n2s_caravel_user_project.max.spef",), "max SPEF"),
    }
    destinations = {
        "gds": repo_root / "examples/caravel/gds" / f"{name}.gds",
        "lef": repo_root / "examples/caravel/lef" / f"{name}.lef",
        "nl": repo_root / "examples/caravel/verilog/gl" / f"{name}.v",
        "min_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.min.spef",
        "nom_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.nom.spef",
        "max_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.max.spef",
    }
    copied = {}
    for key, source in sources.items():
        destination = destinations[key]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied[key] = {
            "source": str(source),
            "destination": str(destination),
            "size_bytes": destination.stat().st_size,
        }

    report = {
        "schema": "n2s.caravel-macro-package/v1",
        "run_dir": str(run_dir),
        "final_dir": str(final_dir),
        "design": name,
        "views": copied,
        "signoff_verified": False,
        "note": "Packaging P&R views does not certify the macro or wrapper as signoff clean.",
    }
    report_path = repo_root / "examples/caravel/build" / "macro_package_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
