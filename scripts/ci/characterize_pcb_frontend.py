import json
import math
import subprocess
from pathlib import Path
import numpy as np
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_frontend import generate_nonideal_frontend_spice_deck

root = Path("artifacts/pcb-copper/generated")
output = root / "ac_characterization"
output.mkdir(parents=True, exist_ok=True)
weights = np.load("artifacts/pcb-copper/weights.npy")
inputs = np.load("artifacts/pcb-copper/input.npy")
design = encode_fixed_weight_matrix(weights)
deck, report = generate_nonideal_frontend_spice_deck(
    design, inputs, ac_input_voltage_scale_v=1e-3
)
deck_path = output / "frontend_ac.spice"
deck_path.write_text(deck, encoding="utf-8")
run = subprocess.run(
    ["ngspice", "-b", str(deck_path.name)],
    cwd=output, capture_output=True, text=True,
)
log = run.stdout + "\\n" + run.stderr
assert run.returncode == 0, log

summaries = []
for filename in report["ac_characterization"]["output_files"]:
    path = output / filename
    assert path.is_file() and path.stat().st_size > 0, filename
    rows = np.loadtxt(path)
    assert rows.ndim == 2 and rows.shape[0] >= 700
    assert rows.shape[1] >= 5 and np.all(np.isfinite(rows))
    frequency = rows[:, 0]
    assert np.all(np.diff(frequency) > 0)
    assert math.isclose(frequency[0], 1.0, rel_tol=1e-6)
    assert math.isclose(frequency[-1], 100e6, rel_tol=1e-6)
    magnitude_column = None
    db_column = None
    for mag_col in range(1, rows.shape[1]):
        magnitude = rows[:, mag_col]
        if np.any(magnitude <= 0):
            continue
        expected_db = 20.0 * np.log10(magnitude)
        for db_col in range(1, rows.shape[1]):
            if db_col != mag_col and np.allclose(
                rows[:, db_col], expected_db, rtol=1e-5, atol=1e-5
            ):
                magnitude_column, db_column = mag_col, db_col
                break
        if db_column is not None:
            break
    assert db_column is not None, f"No matching magnitude/dB columns in {filename}"
    response_dbv = rows[:, db_column]
    relative_drop_db = response_dbv[0] - response_dbv
    crossing = np.flatnonzero(relative_drop_db >= 3.01029995664)
    bandwidth_hz = float(frequency[crossing[0]]) if crossing.size else None
    response_at = {}
    for target_hz in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
        if frequency[0] <= target_hz <= frequency[-1]:
            response_at[f"{target_hz:g}_hz_dbv"] = float(np.interp(
                math.log10(target_hz), np.log10(frequency), response_dbv
            ))
    summaries.append({
        "file": filename,
        "rows": int(rows.shape[0]),
        "frequency_start_hz": float(frequency[0]),
        "frequency_stop_hz": float(frequency[-1]),
        "column_count": int(rows.shape[1]),
        "low_frequency_output_dbv": float(response_dbv[0]),
        "relative_minus_3db_bandwidth_hz": bandwidth_hz,
        "output_response_dbv": response_at,
        "response_is_monotonic_nonincreasing": bool(
            np.all(np.diff(response_dbv) <= 1e-5)
        ),
    })
report["simulation_performed"] = True
report["simulation_execution"] = {
    "engine": "ngspice",
    "mode": "batch",
    "return_code": int(run.returncode),
    "analysis": "AC",
    "validated_output_count": len(summaries),
}
report["validation"] = {
    "passed": True,
    "outputs": summaries,
    "scope": "small-signal end-to-end response; not loop-gain or phase-margin validation",
}
report_path = output / "ac_characterization_report.json"
report_path.write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
# Parse the persisted file, not just the in-memory object, to catch
# malformed serialization or trailing non-JSON data.
persisted_report = json.loads(report_path.read_text(encoding="utf-8"))
assert persisted_report["simulation_performed"] is True
assert persisted_report["validation"]["passed"] is True
print("AC characterization artifacts validated:", summaries)
