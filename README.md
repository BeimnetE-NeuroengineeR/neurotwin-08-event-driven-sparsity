# Sparse Event-Driven Neuromorphic Computation (`neurotwin-08-event-driven-sparsity`)

Compare dense clocked spiking updates against sparse event-driven computation across input drive scales (`Input_Scale`) in **Python**, evaluating normalized energy (`Dense_Energy`, `Sparse_Energy`) and net savings (`Efficiency_Gain`).

![Event-Driven Sparsity & Efficiency Results](figures/main_result.png)

## Scientific Motivation & Overview

Clocked dense execution evaluates all synaptic connections and neuron states at every time step regardless of activity. Event-driven neuromorphic execution skips inactive subthreshold compartments and quiescent synapses, reducing operational cost during sparse or low-drive regimes.

This project implements:

1. A 32-neuron recurrent spiking network simulator (`src/event_driven_sparsity.py`) with local excitatory coupling, distal inhibitory/modulatory coupling, and time-varying sinusoidal plus Gaussian drive scaled by `Input_Scale`.
2. Side-by-side tracking of dense clocked updates (`n_neurons x n_neurons` synaptic evaluations and `n_neurons` state updates per step) versus activity-gated event-driven updates (`active_sources` and `active_targets`).
3. A sanity verification gate (`tests/verify_gate.py`) and an input drive sweep (`scripts/run_sparsity_sweep.py`) across `Input_Scale` values from `0.25` to `2.00`.

## Repository Structure

- `src/event_driven_sparsity.py`: Dense vs. sparse event-driven spiking simulation, energy proxy accounting, CLI runner, and step trace CSV exporter.
- `scripts/run_sparsity_sweep.py`: Sweeps `Input_Scale` across `[0.25, 0.50, 1.00, 1.50, 2.00]`, saves `results/sparsity_sweep.csv` and `results/trace_input1.00.csv`, and generates `figures/main_result.png`.
- `tests/verify_gate.py`: Verification gate checking CLI execution, 300-step trace CSV validity, normalized energy bounds, and `Efficiency_Gain` consistency.
- `results/`: Generated sweep and step-trace CSV outputs (`sparsity_sweep.csv`, `trace_input1.00.csv`).
- `figures/main_result.png`: Two-panel summary figure showing `Dense_Energy` vs. `Sparse_Energy` and `Efficiency_Gain` across input scales.
- `data/.gitkeep`: Placeholder directory for external or benchmark datasets.

## Sweep Results (320 steps, `dt = 0.01`, 32 neurons)

| Input Scale | Dense Energy | Sparse Energy | Efficiency Gain |
| :--- | :--- | :--- | :--- |
| `0.25` | `1.0000` | `0.0001` | `+0.9999` |
| `0.50` | `1.0000` | `0.0718` | `+0.9282` |
| `1.00` | `1.0000` | `0.4549` | `+0.5451` |
| `1.50` | `1.0000` | `0.6903` | `+0.3097` |
| `2.00` | `1.0000` | `0.8836` | `+0.1164` |

## Key Findings & Conclusions

- **Large gains in sparse/low-drive regimes:** At `Input_Scale = 0.25` and `0.50`, sparse event-driven updates reduce normalized energy to `0.0001` (`Efficiency_Gain = +0.9999`) and `0.0718` (`Efficiency_Gain = +0.9282`), respectively.
- **Crossover as activity rises:** Increasing `Input_Scale` raises membrane potentials and spike activity, expanding active target/source sets so `Sparse_Energy` climbs to `0.4549` (`1.00`), `0.6903` (`1.50`), and `0.8836` (`2.00`).
- **Monotonic efficiency gradient:** `Efficiency_Gain` decreases smoothly from `+0.9999` at `0.25` down to `+0.1164` at `2.00`, quantifying the exact regime where event-driven overhead approaches dense evaluation.

## Next Steps for Future Researchers & Collaborators

1. **Spike-parity and accuracy trade-off:** Measure spike-train similarity or downstream decoding accuracy between dense and activity-gated sparse trajectories across `activity_gate` thresholds.
2. **Hardware routing & event-queue overhead:** Model crossbar/NoC routing energy, refractory windows, and synaptic fan-out costs alongside compute savings.
3. **Larger network topologies:** Benchmark scaling across 128–1,024 neurons and sparser structured connectivity graphs.
4. **Adaptive gating policies:** Dynamically adjust `activity_gate` based on workload demand or power budgets.

## How to Run Locally

```bash
python3 tests/verify_gate.py
python3 scripts/run_sparsity_sweep.py
```
