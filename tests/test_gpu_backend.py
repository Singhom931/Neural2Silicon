from pathlib import Path
import subprocess

import pytest

from n2s.backend import gpu


def test_find_culs_prefers_path_lookup(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/tools/gpuls")
    assert gpu.find_culs() == "/tools/gpuls"


def test_optimize_aig_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input AIG"):
        gpu.optimize_aig_with_culs(tmp_path / "missing.aig", tmp_path / "out.aig")


def test_optimize_aig_rejects_same_input_and_output(tmp_path):
    source = tmp_path / "input.aig"
    source.write_bytes(b"aig")
    with pytest.raises(ValueError, match="different"):
        gpu.optimize_aig_with_culs(source, source)


def test_optimize_aig_records_result_and_does_not_claim_equivalence(tmp_path, monkeypatch):
    source = tmp_path / "input.aig"
    output = tmp_path / "out.aig"
    source.write_bytes(b"input")
    monkeypatch.setattr(gpu, "find_culs", lambda executable=None: "/tools/gpuls")

    def fake_run(command, **kwargs):
        output.write_bytes(b"optimized")
        return subprocess.CompletedProcess(command, 0, "CULS complete", "")

    monkeypatch.setattr(gpu.subprocess, "run", fake_run)
    report = gpu.optimize_aig_with_culs(source, output)
    assert report["backend"] == "CULS"
    assert report["equivalence_checked"] is False
    assert report["output_bytes"] == len(b"optimized")
    assert Path(report["report_path"]).is_file()
