import os
import re
import subprocess
import sys
import pandas as pd
import matplotlib.pyplot as plt


def parse_line(line: str) -> dict:
    match = re.search(
        r"Input_Scale=([0-9.]+)\s+Dense_Energy=([0-9.]+)\s+Sparse_Energy=([0-9.]+)\s+Efficiency_Gain=([+-]?[0-9.]+)",
        line,
    )
    if not match:
        raise ValueError(f"Could not parse sparsity summary line: {line}")
    return {
        "Input_Scale": float(match.group(1)),
        "Dense_Energy": float(match.group(2)),
        "Sparse_Energy": float(match.group(3)),
        "Efficiency_Gain": float(match.group(4)),
    }


def main():
    print("Running Project 8: Event-Driven Sparsity Sweep...")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_src = os.path.join(repo_root, "src/event_driven_sparsity.py")
    results_dir = os.path.join(repo_root, "results")
    figures_dir = os.path.join(repo_root, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    input_scales = [0.25, 0.50, 1.00, 1.50, 2.00]
    rows = []

    for sc in input_scales:
        proc = subprocess.run(
            [sys.executable, py_src, "--input-scale", f"{sc:.2f}", "--num-steps", "320", "--dt", "0.01"],
            capture_output=True,
            text=True,
            check=True,
        )
        rows.append(parse_line(proc.stdout.strip()))

    df = pd.DataFrame(rows)
    sweep_csv = os.path.join(results_dir, "sparsity_sweep.csv")
    df.to_csv(sweep_csv, index=False)

    trace_csv = os.path.join(results_dir, "trace_input1.00.csv")
    subprocess.run(
        [sys.executable, py_src, "--input-scale", "1.00", "--num-steps", "320", "--dt", "0.01", "--out-csv", trace_csv],
        capture_output=True,
        text=True,
        check=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    ax0 = axes[0]
    ax0.plot(df["Input_Scale"], df["Dense_Energy"], marker="o", lw=1.8, label="Dense Clocked")
    ax0.plot(df["Input_Scale"], df["Sparse_Energy"], marker="s", lw=1.8, linestyle="--", label="Sparse Event-Driven")
    ax0.set_title("Normalized Energy Across Input Drive Scales")
    ax0.set_xlabel("Input Scale")
    ax0.set_ylabel("Normalized Energy")
    ax0.set_ylim(0.0, 1.1)
    ax0.legend(loc="best")
    ax0.grid(True, linestyle=":", alpha=0.5)

    ax1 = axes[1]
    ax1.bar(df["Input_Scale"].astype(str), df["Efficiency_Gain"], width=0.5)
    ax1.axhline(0.0, lw=1.0, color="black")
    ax1.set_title("Efficiency Gain Across Input Drive Scales")
    ax1.set_xlabel("Input Scale")
    ax1.set_ylabel("Efficiency Gain (Dense - Sparse)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_png = os.path.join(figures_dir, "main_result.png")
    plt.savefig(out_png)

    print("\nEvent-Driven Sparsity Sweep Results:")
    print(df.to_string(index=False))
    print("\nSaved sweep to results/sparsity_sweep.csv and plot to figures/main_result.png!")


if __name__ == "__main__":
    main()
