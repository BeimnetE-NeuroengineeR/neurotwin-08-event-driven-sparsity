import argparse
import csv
import os
import numpy as np


def build_weights(n_neurons: int) -> np.ndarray:
    idx = np.arange(n_neurons)
    i_grid = idx[:, None]
    j_grid = idx[None, :]
    diff = np.abs(i_grid - j_grid)
    w = np.zeros((n_neurons, n_neurons), dtype=np.float64)

    local_mask = (diff > 0) & (diff <= 4)
    inhib_mask = diff >= 10

    w = np.where(local_mask, 0.18 * np.exp(-0.22 * diff), w)
    w = np.where(inhib_mask, -0.05 * np.cos(0.35 * (i_grid + j_grid)), w)
    return w


def simulate_event_driven_sparsity(
    input_scale: float,
    num_steps: int = 320,
    dt: float = 0.01,
    n_neurons: int = 32,
    seed: int = 42,
):
    steps = max(50, int(num_steps))
    rng = np.random.default_rng(seed)
    w_syn = build_weights(n_neurons)

    tau_m = 0.025
    v_th = 1.00
    activity_gate = 0.35

    v_dense = 0.20 * np.sin(0.45 * np.arange(n_neurons))
    v_sparse = v_dense.copy()
    last_spike_dense = np.zeros(n_neurons, dtype=np.float64)
    last_spike_sparse = np.zeros(n_neurons, dtype=np.float64)

    dense_ops_total = 0.0
    sparse_ops_total = 0.0
    trace_rows = []

    for t in range(steps):
        time_s = t * dt
        drive = input_scale * (0.45 + 0.30 * np.sin(2.0 * np.pi * 2.5 * time_s + 0.25 * np.arange(n_neurons)))
        drive += 0.05 * rng.standard_normal(n_neurons)

        # Dense clocked update: evaluates all n_neurons x n_neurons synaptic paths every step
        dense_syn_ops = float(n_neurons * n_neurons)
        dense_neuron_ops = float(n_neurons)
        rec_dense = w_syn @ last_spike_dense
        dv_dense = (-v_dense + rec_dense + drive) / tau_m
        v_dense = v_dense + dv_dense * dt
        sp_dense = (v_dense >= v_th).astype(np.float64)
        v_dense = np.where(sp_dense > 0.0, 0.0, v_dense)
        last_spike_dense = sp_dense

        # Sparse event-driven update: only updates neurons with active drive/potential or recent spikes
        active_sources = np.flatnonzero((last_spike_sparse > 0.0) | (np.abs(v_sparse) >= activity_gate))
        active_targets = np.flatnonzero(
            (np.abs(v_sparse) >= activity_gate) | (np.abs(drive) >= 0.30) | (last_spike_sparse > 0.0)
        )

        if len(active_sources) > 0:
            sparse_syn_ops = float(len(active_sources) * max(1, len(active_targets)))
        else:
            sparse_syn_ops = float(len(active_targets))
        sparse_neuron_ops = float(len(active_targets))

        rec_sparse = np.zeros(n_neurons, dtype=np.float64)
        if len(active_sources) > 0 and len(active_targets) > 0:
            rec_sparse[active_targets] = (
                w_syn[np.ix_(active_targets, active_sources)] @ last_spike_sparse[active_sources]
            )

        v_next = v_sparse.copy()
        if len(active_targets) > 0:
            dv_sub = (-v_sparse[active_targets] + rec_sparse[active_targets] + drive[active_targets]) / tau_m
            v_next[active_targets] = v_sparse[active_targets] + dv_sub * dt
        v_sparse = v_next

        sp_sparse = np.zeros(n_neurons, dtype=np.float64)
        if len(active_targets) > 0:
            fired = v_sparse[active_targets] >= v_th
            fired_idx = active_targets[fired]
            sp_sparse[fired_idx] = 1.0
            v_sparse[fired_idx] = 0.0
        last_spike_sparse = sp_sparse

        # Normalized energy proxies (synaptic event cost + neuron state update cost)
        norm_factor = float(n_neurons * n_neurons + n_neurons)
        e_dense = (dense_syn_ops + dense_neuron_ops) / norm_factor
        e_sparse = (sparse_syn_ops + sparse_neuron_ops) / norm_factor

        dense_ops_total += e_dense
        sparse_ops_total += e_sparse

        trace_rows.append({
            "Step": t,
            "Time_s": round(time_s, 5),
            "Dense_Energy": round(e_dense, 6),
            "Sparse_Energy": round(e_sparse, 6),
            "Active_Frac": round(len(active_targets) / float(n_neurons), 6),
            "Dense_Spikes": int(np.sum(sp_dense)),
            "Sparse_Spikes": int(np.sum(sp_sparse)),
        })

    dense_energy = dense_ops_total / steps
    sparse_energy = sparse_ops_total / steps
    efficiency_gain = dense_energy - sparse_energy
    return dense_energy, sparse_energy, efficiency_gain, trace_rows


def write_trace_csv(rows: list, out_csv: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    fieldnames = [
        "Step",
        "Time_s",
        "Dense_Energy",
        "Sparse_Energy",
        "Active_Frac",
        "Dense_Spikes",
        "Sparse_Spikes",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Event-driven neuromorphic sparsity benchmark")
    parser.add_argument("--input-scale", type=float, default=1.00)
    parser.add_argument("--num-steps", type=int, default=320)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--out-csv", type=str, default="")
    args = parser.parse_args()

    dense_e, sparse_e, gain, rows = simulate_event_driven_sparsity(
        input_scale=args.input_scale,
        num_steps=args.num_steps,
        dt=args.dt,
    )

    print(
        f"Input_Scale={args.input_scale:.3f} "
        f"Dense_Energy={dense_e:.4f} "
        f"Sparse_Energy={sparse_e:.4f} "
        f"Efficiency_Gain={gain:+.4f}"
    )

    if args.out_csv:
        write_trace_csv(rows, args.out_csv)


if __name__ == "__main__":
    main()
