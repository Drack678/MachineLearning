"""Game-theoretic analysis of an empirical writer-vs-editors meta-game.

Each cell (i, j) is the average outcome when writer strategy i plays against editor-team
strategy j (measured by simulation). From the bimatrix we compute best responses, pure
Nash equilibria, the Pareto front and the welfare cost of equilibrium play.
"""

from __future__ import annotations

import numpy as np


def best_responses(row_payoff: np.ndarray, col_payoff: np.ndarray, tol: float = 1e-9):
    """Boolean masks: br_row[i, j] = i is a best response to j; br_col[i, j] = j is a BR to i."""
    br_row = row_payoff >= row_payoff.max(axis=0, keepdims=True) - tol
    br_col = col_payoff >= col_payoff.max(axis=1, keepdims=True) - tol
    return br_row, br_col


def pure_nash(row_payoff: np.ndarray, col_payoff: np.ndarray, tol: float = 1e-9) -> list[tuple[int, int]]:
    br_row, br_col = best_responses(row_payoff, col_payoff, tol)
    return [tuple(map(int, ij)) for ij in np.argwhere(br_row & br_col)]


def pareto_front(row_payoff: np.ndarray, col_payoff: np.ndarray) -> list[tuple[int, int]]:
    """Cells not weakly dominated in (row payoff, column payoff) by any other cell."""
    cells = [(i, j) for i in range(row_payoff.shape[0]) for j in range(row_payoff.shape[1])]
    front = []
    for i, j in cells:
        a, b = row_payoff[i, j], col_payoff[i, j]
        dominated = any(
            row_payoff[k, m] >= a and col_payoff[k, m] >= b and (row_payoff[k, m] > a or col_payoff[k, m] > b)
            for k, m in cells
        )
        if not dominated:
            front.append((i, j))
    return front


def best_response_cycle(row_payoff: np.ndarray, col_payoff: np.ndarray, start_col: int = 0) -> list[tuple[str, int]]:
    """Follow alternating best responses from a column strategy until a strategy repeats."""
    seq: list[tuple[str, int]] = [("col", start_col)]
    seen = {("col", start_col)}
    while True:
        side, idx = seq[-1]
        nxt = ("row", int(np.argmax(row_payoff[:, idx]))) if side == "col" else ("col", int(np.argmax(col_payoff[idx])))
        if nxt in seen:
            return seq[seq.index(nxt):]
        seen.add(nxt)
        seq.append(nxt)


def mixed_nash(row_payoff: np.ndarray, col_payoff: np.ndarray, tol: float = 1e-9) -> list[dict]:
    """All Nash equilibria of a (non-degenerate) bimatrix game by support enumeration.

    For every pair of equal-size supports (I, J) solve the indifference conditions
    A[I, J] q = v, p^T B[I, J] = u with p, q on the simplex, and keep the solution if no
    pure strategy outside the support is a profitable deviation.
    """
    from itertools import combinations

    m, n = row_payoff.shape
    found: list[dict] = []
    for k in range(1, min(m, n) + 1):
        for rows in combinations(range(m), k):
            for cols in combinations(range(n), k):
                q = _indifferent_mix(row_payoff[np.ix_(rows, cols)])
                p = _indifferent_mix(col_payoff[np.ix_(rows, cols)].T)
                if p is None or q is None:
                    continue
                p_full, q_full = np.zeros(m), np.zeros(n)
                p_full[list(rows)], q_full[list(cols)] = p, q
                row_vals, col_vals = row_payoff @ q_full, p_full @ col_payoff
                v, u = float(p_full @ row_vals), float(col_vals @ q_full)
                if row_vals.max() > v + 1e-7 or col_vals.max() > u + 1e-7:
                    continue
                if any(np.allclose(p_full, e["row_mix"]) and np.allclose(q_full, e["col_mix"]) for e in found):
                    continue
                found.append({"row_mix": p_full, "col_mix": q_full, "row_value": v, "col_value": u})
    return found


def _indifferent_mix(payoff: np.ndarray) -> np.ndarray | None:
    """Mix over the columns of ``payoff`` that makes every row equally good (None if invalid)."""
    k = payoff.shape[1]
    system = np.zeros((payoff.shape[0] + 1, k + 1))
    system[:-1, :k] = payoff
    system[:-1, k] = -1.0
    system[-1, :k] = 1.0
    rhs = np.zeros(payoff.shape[0] + 1)
    rhs[-1] = 1.0
    try:
        sol = np.linalg.solve(system, rhs) if system.shape[0] == system.shape[1] else None
    except np.linalg.LinAlgError:
        return None
    if sol is None or np.any(sol[:k] < -1e-9):
        return None
    return np.clip(sol[:k], 0.0, None) / max(1e-12, np.clip(sol[:k], 0.0, None).sum())


def analyze(row_names: list[str], col_names: list[str], row_payoff: np.ndarray,
            col_payoff: np.ndarray, welfare: np.ndarray) -> dict:
    nash = pure_nash(row_payoff, col_payoff)
    mixed = mixed_nash(row_payoff, col_payoff)
    cycle = best_response_cycle(row_payoff, col_payoff)
    pareto = pareto_front(row_payoff, col_payoff)
    best_welfare = float(welfare.max())
    nash_welfare = [float(welfare[i, j]) for i, j in nash]
    return {
        "writer_strategies": row_names,
        "editor_strategies": col_names,
        "pure_nash": [{"writer": row_names[i], "editors": col_names[j],
                       "writer_payoff": float(row_payoff[i, j]), "editor_payoff": float(col_payoff[i, j]),
                       "welfare": float(welfare[i, j])} for i, j in nash],
        "nash_equilibria_all": [{
            "writer_mix": {row_names[i]: round(float(x), 4) for i, x in enumerate(e["row_mix"]) if x > 1e-6},
            "editor_mix": {col_names[j]: round(float(x), 4) for j, x in enumerate(e["col_mix"]) if x > 1e-6},
            "writer_payoff": e["row_value"], "editor_payoff": e["col_value"],
            "expected_welfare": float(e["row_mix"] @ welfare @ e["col_mix"]),
        } for e in mixed],
        "best_response_cycle": [row_names[i] if side == "row" else col_names[i] for side, i in cycle],
        "pareto_front": [{"writer": row_names[i], "editors": col_names[j]} for i, j in pareto],
        "nash_is_pareto": [ij in pareto for ij in nash],
        "best_welfare": best_welfare,
        "best_welfare_cell": [row_names[int(np.argmax(welfare) // welfare.shape[1])],
                              col_names[int(np.argmax(welfare) % welfare.shape[1])]],
        # price-of-anarchy style gap: optimal welfare minus welfare of the worst equilibrium
        "welfare_gap_worst_nash": (best_welfare - min(nash_welfare)) if nash_welfare else (
            best_welfare - min(float(e["row_mix"] @ welfare @ e["col_mix"]) for e in mixed) if mixed else None),
        "writer_best_response_to": {col_names[j]: row_names[int(np.argmax(row_payoff[:, j]))]
                                    for j in range(len(col_names))},
        "editors_best_response_to": {row_names[i]: col_names[int(np.argmax(col_payoff[i]))]
                                     for i in range(len(row_names))},
    }
