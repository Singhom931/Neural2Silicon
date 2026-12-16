import hashlib

from n2s.backend.sky130_provenance import sky130_pdk_provenance


def _make_pdk(root):
    pdk = root / "sky130A"
    library = pdk / "libs.tech" / "ngspice" / "sky130.lib.spice"
    primitive = pdk / "libs.ref" / "sky130_fd_pr" / "spice"
    library.parent.mkdir(parents=True)
    primitive.mkdir(parents=True)
    library.write_text(".lib tt\n.endl tt\n", encoding="utf-8")
    (primitive / "nfet.spice").write_text(".model nfet nmos\n", encoding="utf-8")
    (primitive / "nested").mkdir()
    (primitive / "nested" / "pfet.spice").write_text(".model pfet pmos\n", encoding="utf-8")
    return pdk


def test_sky130_pdk_provenance_hashes_model_inputs_deterministically(tmp_path):
    pdk = _make_pdk(tmp_path)
    first = sky130_pdk_provenance(tmp_path)
    second = sky130_pdk_provenance(pdk)

    assert first == second
    assert first["schema"] == "n2s.sky130-pdk-provenance/v1"
    assert first["file_count"] == 3
    assert [entry["path"] for entry in first["files"]] == [
        "libs.tech/ngspice/sky130.lib.spice",
        "libs.ref/sky130_fd_pr/spice/nested/pfet.spice",
        "libs.ref/sky130_fd_pr/spice/nfet.spice",
    ]
    assert all(len(entry["sha256"]) == 64 for entry in first["files"])
    assert len(first["manifest_sha256"]) == 64


def test_sky130_pdk_provenance_changes_when_a_model_changes(tmp_path):
    pdk = _make_pdk(tmp_path)
    before = sky130_pdk_provenance(tmp_path)["manifest_sha256"]
    (pdk / "libs.ref" / "sky130_fd_pr" / "spice" / "nfet.spice").write_text(
        ".model nfet nmos level=1\n", encoding="utf-8"
    )
    after = sky130_pdk_provenance(tmp_path)["manifest_sha256"]
    assert after != before


def test_sky130_pdk_provenance_rejects_incomplete_tree(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="complete SKY130"):
        sky130_pdk_provenance(tmp_path)
