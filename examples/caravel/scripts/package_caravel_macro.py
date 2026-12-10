#!/usr/bin/env python3
"""Copy final OpenLane macro views to the Caravel wrapper's expected paths."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

EXPECTED_LIB_CORNERS = {
    "min_ff_n40C_1v95", "min_ss_100C_1v60", "min_tt_025C_1v80",
    "nom_ff_n40C_1v95", "nom_ss_100C_1v60", "nom_tt_025C_1v80",
    "max_ff_n40C_1v95", "max_ss_100C_1v60", "max_tt_025C_1v80",
}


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
    raise SystemExit(f"Could not locate {label} in {root}; tried " + ", ".join(patterns))


def _liberty_views(final_dir: Path, design_name: str) -> dict[str, Path]:
    lib_dir = final_dir / "lib"
    files = sorted(lib_dir.rglob(f"{design_name}__*.lib")) if lib_dir.is_dir() else []
    found: dict[str, Path] = {}
    prefix = f"{design_name}__"
    for path in files:
        corner = path.stem.removeprefix(prefix)
        if corner in found:
            raise SystemExit(f"Duplicate Liberty timing corner {corner!r}: {found[corner]} and {path}")
        found[corner] = path
    missing = sorted(EXPECTED_LIB_CORNERS - set(found))
    unexpected = sorted(set(found) - EXPECTED_LIB_CORNERS)
    if missing or unexpected:
        raise SystemExit(
            f"Expected the nine SKY130 macro Liberty corners; missing={missing}, unexpected={unexpected}."
        )
    return found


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
        "gds": _one(final_dir, (f"gds/{name}.gds",), "GDS"),
        "lef": _one(final_dir, (f"lef/{name}.lef",), "LEF"),
        "nl": _one(final_dir, (f"nl/{name}.nl.v", f"nl/{name}.v"), "gate-level Verilog"),
        "min_spef": _one(final_dir, (f"spef/min/{name}.min.spef",), "min SPEF"),
        "nom_spef": _one(final_dir, (f"spef/nom/{name}.nom.spef",), "nom SPEF"),
        "max_spef": _one(final_dir, (f"spef/max/{name}.max.spef",), "max SPEF"),
    }
    destinations = {
        "gds": repo_root / "examples/caravel/gds" / f"{name}.gds",
        "lef": repo_root / "examples/caravel/lef" / f"{name}.lef",
        "nl": repo_root / "examples/caravel/verilog/gl" / f"{name}.v",
        "min_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.min.spef",
        "nom_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.nom.spef",
        "max_spef": repo_root / "examples/caravel/spef/multicorner" / f"{name}.max.spef",
    }
    copied: dict[str, object] = {}
    for key, source in sources.items():
        destination = destinations[key]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied[key] = {
            "source": str(source),
            "destination": str(destination),
            "size_bytes": destination.stat().st_size,
        }

    libs = _liberty_views(final_dir, name)
    lib_entries: dict[str, list[str]] = {"min_*": [], "nom_*": [], "max_*": []}
    for corner, source in sorted(libs.items()):
        destination = (
            repo_root / "examples" / "caravel" / "lib" / "multicorner" /
            corner / source.name
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        interconnect = corner.split("_", 1)[0]
        lib_entries[f"{interconnect}_*"].append(
            f"dir::../../lib/multicorner/{corner}/{source.name}"
        )
        copied[f"lib:{corner}"] = {
            "source": str(source),
            "destination": str(destination),
            "size_bytes": destination.stat().st_size,
        }

    wrapper_config_path = (
        repo_root / "examples" / "caravel" / "openlane" / "user_project_wrapper" / "config.json"
    )
    wrapper_config = json.loads(wrapper_config_path.read_text(encoding="utf-8"))
    macro = wrapper_config["MACROS"][name]
    macro["lib"] = lib_entries
    wrapper_config_path.write_text(
        json.dumps(wrapper_config, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "schema": "n2s.caravel-macro-package/v2",
        "run_dir": str(run_dir),
        "final_dir": str(final_dir),
        "design": name,
        "views": copied,
        "liberty_corner_count": len(libs),
        "wrapper_config": str(wrapper_config_path),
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
