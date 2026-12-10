#!/usr/bin/env python3
"""Install the pinned Caravel fixed wrapper DEF and canonical pin order locally."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--caravel-root",
        type=Path,
        default=repo_root / "third_party" / "caravel",
        help="Path to the pinned efabless/caravel submodule.",
    )
    args = parser.parse_args()
    caravel_root = args.caravel_root.expanduser().resolve()

    source_def = caravel_root / "def" / "user_project_wrapper.def"
    source_pin_order = caravel_root / "openlane" / "user_project_wrapper" / "pin_order.cfg"
    missing = [str(path) for path in (source_def, source_pin_order) if not path.is_file()]
    if missing:
        raise SystemExit(
            "Caravel harness is not initialized or does not contain the expected files:\n"
            + "\n".join(missing)
            + "\nRun: git submodule update --init --recursive"
        )

    wrapper_dir = repo_root / "examples" / "caravel" / "openlane" / "user_project_wrapper"
    fixed_dir = wrapper_dir / "fixed_dont_change"
    fixed_dir.mkdir(parents=True, exist_ok=True)
    target_def = fixed_dir / "user_project_wrapper.def"
    target_pin_order = wrapper_dir / "pin_order.cfg"
    shutil.copy2(source_def, target_def)
    shutil.copy2(source_pin_order, target_pin_order)

    config = json.loads((wrapper_dir / "config.json").read_text(encoding="utf-8"))
    pdk_config = config.get("pdk::sky130A", {})
    expected_die = "0 0 2920 3520"
    if pdk_config.get("DIE_AREA") != expected_die:
        raise SystemExit(
            f"Caravel fixed wrapper die area must be {expected_die!r}; "
            f"found {pdk_config.get('DIE_AREA')!r}."
        )
    expected_def = "dir::fixed_dont_change/user_project_wrapper.def"
    if pdk_config.get("FP_DEF_TEMPLATE") != expected_def:
        raise SystemExit(
            f"FP_DEF_TEMPLATE must point to {expected_def!r}; "
            f"found {pdk_config.get('FP_DEF_TEMPLATE')!r}."
        )
    if config.get("FP_PIN_ORDER_CFG") != "dir::pin_order.cfg":
        raise SystemExit("FP_PIN_ORDER_CFG must point to the harness pin_order.cfg.")

    try:
        caravel_commit = subprocess.run(
            ["git", "-C", str(caravel_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        caravel_commit = "unknown"

    result = {
        "caravel_root": str(caravel_root),
        "caravel_commit": caravel_commit,
        "fixed_wrapper_def": str(target_def),
        "pin_order": str(target_pin_order),
        "die_area_um": expected_die,
        "copied_from_pinned_harness": True,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
