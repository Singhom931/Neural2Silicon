"""Reproducible provenance manifest for the SKY130 ngspice device models."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from n2s.backend.sky130_analog import _resolve_sky130_spice_library


def sky130_pdk_provenance(pdk_root: str | Path) -> dict[str, Any]:
    """Hash the selected corner library and primitive-device SPICE model files.

    The manifest deliberately describes its scope: it fingerprints the top-level
    ngspice library and every file in libs.ref/sky130_fd_pr/spice. It does not
    claim to fingerprint unrelated digital libraries, layout rules or tools.
    """
    pdk_dir, library_path = _resolve_sky130_spice_library(pdk_root)
    primitive_dir = pdk_dir / "libs.ref" / "sky130_fd_pr" / "spice"
    files = [library_path, *sorted(path for path in primitive_dir.rglob("*") if path.is_file())]
    entries = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({
            "path": path.relative_to(pdk_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
        })
    manifest_payload = "\n".join(
        f"{entry['sha256']}  {entry['path']}" for entry in entries
    ).encode("utf-8")
    return {
        "schema": "n2s.sky130-pdk-provenance/v1",
        "pdk_root": str(pdk_dir),
        "scope": [
            "libs.tech/ngspice/sky130.lib.spice",
            "all files under libs.ref/sky130_fd_pr/spice",
        ],
        "file_count": len(entries),
        "files": entries,
        "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
    }
