# Moth-Flame Optimization (MFO) — Experiments and Economic Dispatch

This repository contains a Python implementation of the **Moth-Flame Optimization (MFO)** algorithm, a small benchmarking runner, and a **power/economic dispatch** example solved with MFO.
Note: The repository only serves as an example for a university project. It will be archived and privatized in one month. For a better look at MFO and similar algorithms, refer to the EvoloPy repository.

## Contents

- [`MFO.py`](./MFO.py): Core MFO optimizer implementation (generic objective function interface).
- [`mfo_benchmark.py`](./mfo_benchmark.py): Batch runner to benchmark MFO on multiple test functions and repeat runs.
- [`power_dispatch_problem.py`](./power_dispatch_problem.py): Self-contained **Economic Dispatch / Power Dispatch** problem solved via an MFO variant with constraint handling (repair + penalties).

---

## 1) `MFO.py` — Core optimizer

`MFO.py` exposes a function:

```python
def MFO(objf, lb, ub, dim, N, Max_iteration):
	...
```

- `objf`: objective function to minimize. Called as `objf(x)` where `x` is a 1D vector of length `dim`.
- `lb`, `ub`: lower/upper bounds (either scalars or lists of length `dim`).
- `dim`: problem dimension.
- `N`: population size (number of moths).
- `Max_iteration`: max iterations.

The function returns a `solution.solution()` instance (from `solution.py` in the broader project layout) containing metadata such as:
- `bestIndividual`, `convergence`, `executionTime`, etc.

---

## 2) `mfo_benchmark.py` — Benchmark runner

`mfo_benchmark.py` runs MFO against a set of benchmark functions using the repository’s `optimizer.run` entry point:

- Configured optimizers:
  - `optimizer = ["MFO"]`
- Example objective functions:
  - `["F1", "F2", "F3", "F4", "ackley", "rosenbrock", "rastrigin", "griewank"]`
- Number of independent runs:
  - `NumOfRuns = 30`
- Default parameters:
  - `PopulationSize = 30`
  - `Iterations = 100`
- Export flags:
  - `Export_convergence = True`

### Run

From the repository (or your configured environment):

```bash
python mfo_benchmark.py
```

Notes:
- This script assumes the surrounding project provides `optimizer.py` (and any benchmark functions referenced by name).
- It also modifies `sys.path` to include the parent directory, so run it from the repo folder to avoid import issues.

---

## 3) `power_dispatch_problem.py` — Economic Dispatch with MFO (self-contained)

`power_dispatch_problem.py` is a standalone example that solves a quadratic-cost **economic dispatch** problem:

- Decision variables: generator outputs `P_i`
- Objective: minimize total cost  
  \[
  \sum_i (a_i P_i^2 + b_i P_i + c_i)
  \]
- Constraints:
  - Power balance: \(\sum_i P_i = \text{Demand}\) (handled via a **repair** operator)
  - Generator limits: \(P_{min,i} \le P_i \le P_{max,i}\) (clamped)
  - Optional spinning reserve: \(\sum_i (P_{max,i} - P_i) \ge \text{Reserve}\) (penalty)

The script includes:
- `EconomicDispatchProblem`: cost evaluation, clamping, power-balance repair, and fitness computation (with penalties).
- `moth_flame_optimization(...)`: an MFO implementation tailored for constrained dispatch.

### Run

```bash
python power_dispatch_problem.py
```

This prints the best dispatch, mismatch, reserve margin/violation, total cost, and fitness. If `matplotlib` is installed, it also plots the best-so-far fitness curve.

---

## Requirements

- Python 3.9+ recommended
- `numpy`
- Optional: `matplotlib` (only for plotting in `power_dispatch_problem.py`)

Install:

```bash
pip install -r requirements.txt
```

---

## Typical workflows

### Benchmarking MFO on test functions

1. Ensure the project provides the benchmark functions and `optimizer.run`.
2. Run:
   ```bash
   python mfo_benchmark.py
   ```

### Solving an economic dispatch case

1. Edit `example_problem()` in `power_dispatch_problem.py` to match your generator coefficients, bounds, demand, and reserve.
2. Run:
   ```bash
   python power_dispatch_problem.py
   ```

---

## Notes on constraint handling (dispatch example)

The dispatch solver uses:
- **Repair** to enforce \(\sum_i P_i = \text{Demand}\) while respecting generator bounds.
- **Penalty terms** for any remaining mismatch (if infeasible) and for spinning reserve violations.

These choices make the script robust for typical dispatch instances while staying simple and readable.