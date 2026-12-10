#!/usr/bin/env python3
"""Install the pinned Caravel fixed wrapper DEF and canonical pin order locally."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def git_blob_sha(path: Path) -> str:
    """Return the SHA-1 Git uses for a blob without requiring a Git checkout."""
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    caravel_dir = repo_root / "examples" / "caravel" / "vendor"
    lock_path = caravel_dir / "caravel-harness.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    wrapper_dir = repo_root / "examples" / "caravel" / "openlane" / "user_project_wrapper"
    fixed_dir = wrapper_dir / "fixed_dont_change"
    fixed_dir.mkdir(parents=True, exist_ok=True)

    copied = {}
    targets = {
        "def/user_project_wrapper.def": fixed_dir / "user_project_wrapper.def",
        "openlane/user_project_wrapper/pin_order.cfg": wrapper_dir / "pin_order.cfg",
    }
    for relative, target in targets.items():
        record = lock["files"][relative]
        source = repo_root / record["vendored_path"]
        if not source.is_file():
            raise SystemExit(f"Missing vendored Caravel file: {source}")
        actual_sha = git_blob_sha(source)
        expected_sha = record["git_blob_sha"]
        if actual_sha != expected_sha:
            raise SystemExit(
                f"Caravel source hash mismatch for {relative}: "
                f"expected {expected_sha}, got {actual_sha}."
            )
        shutil.copy2(source, target)
        copied[relative] = {
            "source": str(source),
            "target": str(target),
            "git_blob_sha": actual_sha,
        }

    config = json.loads((wrapper_dir / "config.json").read_text(encoding="utf-8"))
    expected_die = [0, 0, 2920, 3520]
    if config.get("DIE_AREA") != expected_die:
        raise SystemExit(
            f"Caravel fixed wrapper die area must be {expected_die!r}; "
            f"found {config.get('DIE_AREA')!r}."
        )
    expected_def = "dir::fixed_dont_change/user_project_wrapper.def"
    if config.get("FP_DEF_TEMPLATE") != expected_def:
        raise SystemExit(
            f"FP_DEF_TEMPLATE must point to {expected_def!r}; "
            f"found {config.get('FP_DEF_TEMPLATE')!r}."
        )
    if config.get("FP_PIN_ORDER_CFG") != "dir::pin_order.cfg":
        raise SystemExit("FP_PIN_ORDER_CFG must point to the harness pin_order.cfg.")

    result = {
        "source_repository": lock["source_repository"],
        "source_commit": lock["source_commit"],
        "die_area_um": "0 0 2920 3520",
        "copied_files": copied,
        "copied_from_hash_pinned_vendor_snapshot": True,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
