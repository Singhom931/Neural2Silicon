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



def test_cli_persists_pdk_provenance_manifest(tmp_path):
    import hashlib
    import json

    from n2s.cli import _write_sky130_provenance

    _make_pdk(tmp_path)
    output = tmp_path / "artifacts"
    output.mkdir()
    report = {}
    deck_path = output / "test.cir"
    deck_path.write_text("* test deck\\n", encoding="utf-8")
    _write_sky130_provenance(str(tmp_path), output, deck_path, report)
    assert report["deck_sha256"] == hashlib.sha256(deck_path.read_bytes()).hexdigest()

    manifest_path = output / "sky130_pdk_provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_sha256"] == report["pdk_provenance"]["manifest_sha256"]
    assert report["pdk_provenance"]["file_count"] == 3
    assert report["pdk_provenance"]["manifest"] == str(manifest_path.resolve())



def test_ota_cli_writes_pdk_provenance_with_report(tmp_path):
    import hashlib
    import json

    from n2s.cli import _sky130_ota_spice

    _make_pdk(tmp_path)
    output = tmp_path / "ota-output"
    result = _sky130_ota_spice(
        str(tmp_path), str(output), "tt", 1.8, 0.9, 100_000.0, 1e-3,
        0.5, 2.0, 2.0, 1.0, 2e-12, False,
    )
    report = json.loads((output / "sky130_ota_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "sky130_pdk_provenance.json").read_text(encoding="utf-8"))

    assert result == 0
    assert report["pdk_provenance"]["manifest_sha256"] == manifest["manifest_sha256"]
    assert report["pdk_provenance"]["file_count"] == 3
    assert report["deck_sha256"] == hashlib.sha256((output / "sky130_ota.cir").read_bytes()).hexdigest()
    assert report["qualification"]["status"] == "incomplete"
    assert "validated loop-gain stability measurements" in report["qualification"]["required_evidence_missing"]


def test_tia_cli_writes_pdk_provenance_with_report(tmp_path):
    import hashlib
    import json

    from n2s.cli import _sky130_tia_spice

    _make_pdk(tmp_path)
    output = tmp_path / "tia-output"
    result = _sky130_tia_spice(
        str(tmp_path), str(output), "tt", 1.8, 0.9, 100_000.0,
        100_000.0, 100e-15, 100e-9, 10e3, False,
    )
    report = json.loads((output / "sky130_tia_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "sky130_pdk_provenance.json").read_text(encoding="utf-8"))

    assert result == 0
    assert report["pdk_provenance"]["manifest_sha256"] == manifest["manifest_sha256"]
    assert report["pdk_provenance"]["file_count"] == 3
    assert report["deck_sha256"] == hashlib.sha256((output / "sky130_tia.cir").read_bytes()).hexdigest()
    assert report["qualification"]["status"] == "incomplete"
    assert "validated loop-gain stability measurements" in report["qualification"]["required_evidence_missing"]
