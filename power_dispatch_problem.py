"""
Power Dispatch (Economic Dispatch) solved with Moth-Flame Optimization (MFO).

- Decision variables: generator outputs P_i (continuous)
- Objective: minimize total quadratic cost sum(a_i P_i^2 + b_i P_i + c_i)
- Constraints:
    1) Sum_i P_i = Demand (handled primarily by repair)
    2) Pmin_i <= P_i <= Pmax_i (clamp)
    3) Optional spinning reserve: sum_i (Pmax_i - P_i) >= Reserve (penalty)

This is a self-contained script: run it directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import math
import numpy as np


# -----------------------------
# Problem definition
# -----------------------------

@dataclass(frozen=True)
class EconomicDispatchProblem:
    a: np.ndarray          # quadratic coefficients
    b: np.ndarray          # linear coefficients
    c: np.ndarray          # constant coefficients
    pmin: np.ndarray       # lower bounds
    pmax: np.ndarray       # upper bounds
    demand: float          # MW
    reserve: float = 0.0   # MW (optional)

    def __post_init__(self):
        G = len(self.a)
        assert self.b.shape == (G,)
        assert self.c.shape == (G,)
        assert self.pmin.shape == (G,)
        assert self.pmax.shape == (G,)
        assert np.all(self.pmax >= self.pmin)
        assert self.demand >= 0.0
        assert self.reserve >= 0.0

    @property
    def dim(self) -> int:
        return int(self.a.shape[0])

    def clamp(self, P: np.ndarray) -> np.ndarray:
        return np.clip(P, self.pmin, self.pmax)

    def quadratic_cost(self, P: np.ndarray) -> float:
        return float(np.sum(self.a * P * P + self.b * P + self.c))

    def reserve_margin(self, P: np.ndarray) -> float:
        # total headroom available
        return float(np.sum(self.pmax - P))

    def feasible_power_balance(self, P: np.ndarray, tol: float = 1e-6) -> bool:
        return abs(float(np.sum(P)) - self.demand) <= tol

    def repair_power_balance(
        self,
        P: np.ndarray,
        max_passes: int = 10,
        tol: float = 1e-8,
    ) -> Tuple[np.ndarray, float]:
        """
        Attempts to enforce sum(P) == demand while respecting bounds.
        Returns (repaired_P, residual_mismatch).

        Strategy: iteratively distribute mismatch across generators
        proportional to available headroom (if need increase) or footroom
        (if need decrease).
        """
        P = self.clamp(P).astype(float, copy=True)

        for _ in range(max_passes):
            mismatch = self.demand - float(np.sum(P))
            if abs(mismatch) <= tol:
                return P, 0.0

            if mismatch > 0:
                # need to increase generation
                headroom = self.pmax - P
                total = float(np.sum(headroom))
                if total <= 0.0:
                    return P, mismatch  # infeasible
                step = mismatch * (headroom / total)
                P = self.clamp(P + step)
            else:
                # need to decrease generation
                footroom = P - self.pmin
                total = float(np.sum(footroom))
                if total <= 0.0:
                    return P, mismatch  # infeasible
                step = mismatch * (footroom / total)  # mismatch is negative
                P = self.clamp(P + step)

        # final residual after limited passes
        mismatch = self.demand - float(np.sum(P))
        return P, mismatch

    def fitness(
        self,
        P: np.ndarray,
        penalty_balance: float = 1e6,
        penalty_reserve: float = 1e3,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Returns (fitness_value_to_minimize, diagnostics).
        Uses repair for balance first; remaining mismatch is penalized.
        Reserve is handled by penalty (you can add repair if desired).
        """
        P_rep, mismatch = self.repair_power_balance(P)
        base = self.quadratic_cost(P_rep)

        # Power balance penalty (ideally near zero after repair, unless infeasible)
        bal_pen = penalty_balance * (abs(mismatch) ** 2)

        # Spinning reserve penalty
        res_margin = self.reserve_margin(P_rep)
        res_violation = max(0.0, self.reserve - res_margin)
        res_pen = penalty_reserve * (res_violation ** 2)

        fit = base + bal_pen + res_pen
        diag = {
            "cost": base,
            "mismatch": float(mismatch),
            "reserve_margin": float(res_margin),
            "reserve_violation": float(res_violation),
            "fitness": float(fit),
        }
        return fit, diag


# -----------------------------
# MFO optimizer
# -----------------------------

@dataclass
class MFOConfig:
    pop_size: int = 40
    iters: int = 300
    b: float = 1.0
    seed: int = 42

    penalty_balance: float = 1e6
    penalty_reserve: float = 1e3

    # If True, keep the best-so-far dispatch exactly as stored flame
    elitism: bool = True


def _flame_count(N: int, t: int, T: int) -> int:
    # t in [1..T]
    fc = int(round(N - t * (N - 1) / T))
    return max(1, min(N, fc))


def moth_flame_optimization(
    problem: EconomicDispatchProblem,
    cfg: MFOConfig,
) -> Dict[str, object]:
    rng = np.random.default_rng(cfg.seed)
    N = int(cfg.pop_size)
    T = int(cfg.iters)
    d = problem.dim

    # Initialize moths uniformly in bounds, then repair
    moths = rng.uniform(problem.pmin, problem.pmax, size=(N, d))
    for i in range(N):
        moths[i], _ = problem.repair_power_balance(moths[i])

    # Evaluate initial moths
    moth_fit = np.empty(N, dtype=float)
    moth_diag = [None] * N
    for i in range(N):
        moth_fit[i], moth_diag[i] = problem.fitness(
            moths[i],
            penalty_balance=cfg.penalty_balance,
            penalty_reserve=cfg.penalty_reserve,
        )

    # Flames are best-so-far solutions (sorted)
    order = np.argsort(moth_fit)
    flames = moths[order].copy()
    flame_fit = moth_fit[order].copy()

    best_curve = []
    best_P = flames[0].copy()
    best_fit = float(flame_fit[0])
    best_diag = moth_diag[int(order[0])]

    # Main loop
    for t in range(1, T + 1):
        fc = _flame_count(N, t, T)

        # Sort flames by fitness each iteration
        f_order = np.argsort(flame_fit)
        flames = flames[f_order]
        flame_fit = flame_fit[f_order]

        # Update each moth
        for i in range(N):
            j = min(i, fc - 1)  # 0-indexed flame target

            D = np.abs(flames[j] - moths[i])
            l = rng.uniform(-1.0, 1.0)

            # Spiral update (vectorized across dimensions)
            moths[i] = D * math.exp(cfg.b * l) * math.cos(2.0 * math.pi * l) + flames[j]

            # Enforce feasibility via repair + fitness
            moths[i], _ = problem.repair_power_balance(moths[i])
            moth_fit[i], moth_diag[i] = problem.fitness(
                moths[i],
                penalty_balance=cfg.penalty_balance,
                penalty_reserve=cfg.penalty_reserve,
            )

        # Merge moths + flames and keep best N as new flames
        merged = np.vstack([flames, moths])
        merged_fit = np.concatenate([flame_fit, moth_fit])

        m_order = np.argsort(merged_fit)
        flames = merged[m_order[:N]].copy()
        flame_fit = merged_fit[m_order[:N]].copy()

        if cfg.elitism and flame_fit[0] < best_fit:
            best_fit = float(flame_fit[0])
            best_P = flames[0].copy()
            # Recompute diag for best (cheap)
            _, best_diag = problem.fitness(
                best_P,
                penalty_balance=cfg.penalty_balance,
                penalty_reserve=cfg.penalty_reserve,
            )

        best_curve.append(best_fit)

    return {
        "best_P": best_P,
        "best_fitness": best_fit,
        "best_cost": float(best_diag["cost"]),
        "diagnostics": best_diag,
        "best_curve": np.array(best_curve, dtype=float),
        "config": cfg,
    }


# -----------------------------
# Example usage / runner
# -----------------------------

def example_problem() -> EconomicDispatchProblem:
    """
    Simple synthetic dispatch instance (6 generators).
    Replace coefficients with your case data.
    """
    a = np.array([0.0030, 0.0025, 0.0035, 0.0020, 0.0040, 0.0032])
    b = np.array([5.5,    6.0,    5.0,    6.5,    4.8,    5.3   ])
    c = np.array([120.0,  100.0,  150.0,  80.0,   200.0,  130.0 ])

    pmin = np.array([50,  40,  30,  20,  50,  30], dtype=float)
    pmax = np.array([200, 180, 150, 120, 210, 160], dtype=float)

    demand = 650.0
    reserve = 60.0

    return EconomicDispatchProblem(a=a, b=b, c=c, pmin=pmin, pmax=pmax, demand=demand, reserve=reserve)


def main():
    prob = example_problem()

    cfg = MFOConfig(
        pop_size=50,
        iters=300,
        b=1.0,
        seed=7,
        penalty_balance=1e6,
        penalty_reserve=1e3,
    )

    result = moth_flame_optimization(prob, cfg)

    P = result["best_P"]
    diag = result["diagnostics"]

    print("=== Best Dispatch ===")
    for i, pi in enumerate(P, start=1):
        print(f"G{i:02d}: {pi:10.4f} MW")
    print("---------------------")
    print(f"Sum P:             {float(np.sum(P)):10.4f} MW  (Demand={prob.demand})")
    print(f"Mismatch:          {diag['mismatch']:.6e} MW")
    print(f"Reserve margin:    {diag['reserve_margin']:.4f} MW  (Req={prob.reserve})")
    print(f"Reserve violation: {diag['reserve_violation']:.6e} MW")
    print(f"Total cost:        {result['best_cost']:.6f}")
    print(f"Fitness:           {result['best_fitness']:.6f}")

    # Optional plot (only if matplotlib is available)
    try:
        import matplotlib.pyplot as plt
        y = result["best_curve"]
        plt.plot(np.arange(1, len(y) + 1), y, linewidth=2, label="MFO best-so-far")
        plt.xlabel("Iteration")
        plt.ylabel("Fitness")
        plt.title("Economic Dispatch via MFO")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()