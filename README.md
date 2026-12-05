# Simplex Method — From Scratch

A hand-coded implementation of the simplex algorithm for linear programming, built with NumPy. Written from first principles to understand the algorithm, not to replace existing solvers.

---

## Goal

To understand the simplex method deeply by implementing it myself — no `scipy.optimize.linprog`, no black boxes. The focus is the linear-algebra mechanism: the basis matrix, reduced costs, and pivoting — not performance or feature completeness.

## Problem Form

Currently solves standard-form **maximization** problems:

```
maximize   cᵀx
subject to Ax ≤ b,  x ≥ 0
```

Slack variables convert the inequalities to equalities; the slack-variable identity matrix forms the initial basis.

## Method — Revised Simplex

The implementation maintains an explicit basis matrix `B` (columns drawn from the original augmented matrix `[A | I]`) rather than the full tableau:

1. **Initial basis** — identity matrix (all slack variables basic).
2. **Reduced costs** — `C_B·B⁻¹·[A | I] − [c | 0]`; the most negative entry is the entering variable.
3. **Ratio test** — minimum ratio `X_B / pivot_column` over positive pivots picks the leaving variable.
4. **Pivot** — replace the leaving column of `B` with the *original* column of the entering variable, and update `C_B`.

A subtle point worth recording: `B` must be updated with **original** columns, while the ratio test uses **transformed** columns (`B⁻¹` times the entering column). Mixing these two is the classic revised-simplex pitfall.

## Current Status

**Done**

- `__init__` — stores `c`, `A`, `b`; builds the slack basis and slack-variable objective coefficients.
- `seek_optimal_solution()` — full simplex loop (reduced costs, entering/leaving selection, ratio test, pivot).
- Correct on non-degenerate cases — verified against the textbook Wyndor Glass Co. example (`Z = 36`, `x₁ = 2`, `x₂ = 6`).

**Not yet**

- Degenerate cases (a basic variable equal to zero).
- The ratio test emits a divide-by-zero warning for non-positive pivot entries (cosmetic — does not affect results).

## Roadmap

- [ ] Handle degeneracy (allow a zero ratio in the ratio test).
- [ ] Clean up the ratio test to skip non-positive pivots (removes the warning).
- [ ] Map `Basic_Variable_Value` back to variable names for readable output.
- [ ] Sensitivity analysis.
- [ ] Extend to equality / `≥` constraints (two-phase or Big-M), and minimization.

## Usage

```python
from MySimplex import SimplexMethod

s = SimplexMethod(
    c=[3, 5],                    # objective coefficients
    A=[[1, 0], [0, 2], [3, 2]],  # constraint matrix
    b=[4, 12, 18],               # right-hand side
)

Z, x = s.seek_optimal_solution()
print(Z, x)   # 36.0, [2. 6. 2.]   (x1=2, x2=6, s1=2)
```

## Tech Stack

`numpy`
