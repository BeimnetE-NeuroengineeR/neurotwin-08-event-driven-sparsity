import csv
import math
import os
import re
import subprocess
import sys


def test_event_driven_sparsity_gate():
    print("Running Project 8 Sanity Check: Event-Driven Sparsity...")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_src = os.path.join(repo_root, "src/event_driven_sparsity.py")
    out_csv = os.path.join(repo_root, "results/gate_sparsity.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    assert os.path.isfile(py_src), f"Missing Python source at {py_src}"

    proc = subprocess.run(
        [sys.executable, py_src, "--input-scale", "1.00", "--num-steps", "300", "--dt", "0.01", "--out-csv", out_csv],
        capture_output=True,
        text=True,
        check=True,
    )
    line = proc.stdout.strip()
    print(line)

    match = re.search(
        r"Input_Scale=([0-9.]+)\s+Dense_Energy=([0-9.]+)\s+Sparse_Energy=([0-9.]+)\s+Efficiency_Gain=([+-]?[0-9.]+)",
        line,
    )
    assert match is not None, f"Could not parse sparsity line: {line}"

    dense_e = float(match.group(2))
    sparse_e = float(match.group(3))
    gain = float(match.group(4))

    assert 0.0 <= sparse_e <= 1.0, f"Sparse_Energy out of bounds: {sparse_e}"
    assert 0.0 <= dense_e <= 1.0, f"Dense_Energy out of bounds: {dense_e}"
    assert math.isfinite(gain) and abs(gain - (dense_e - sparse_e)) < 1e-3, "Efficiency_Gain mismatch"

    assert os.path.isfile(out_csv), "Sparsity trace CSV was not created"
    with open(out_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 300, f"Expected 300 trace rows, got {len(rows)}"
    for r in rows:
        de = float(r["Dense_Energy"])
        se = float(r["Sparse_Energy"])
        af = float(r["Active_Frac"])
        assert math.isfinite(de) and math.isfinite(se)
        assert 0.0 <= af <= 1.0

    os.remove(out_csv)
    print("Event-driven sparsity gate passed! All 300 trace steps valid.")


if __name__ == "__main__":
    test_event_driven_sparsity_gate()
