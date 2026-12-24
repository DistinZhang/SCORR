"""Fixed additive cost domain; uniform costs use the original unit-cost kernel."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostBudget:
    costs: dict
    budget: float

    def __post_init__(self):
        if not math.isfinite(self.budget) or self.budget < 0:
            raise ValueError("invalid budget")
        if any(not math.isfinite(c) or c < 0 for c in self.costs.values()):
            raise ValueError("invalid cost")
        object.__setattr__(self, "_node_universe", frozenset(self.costs))
        object.__setattr__(self, "_unit_cost", all(c == 1.0 for c in self.costs.values()))

    @property
    def tolerance(self):
        return 1e-10 * max(1.0, self.budget)

    def total(self, state):
        if hasattr(state, "total_cost"):
            return state.total_cost
        if self._unit_cost:
            return float(len(state))
        return math.fsum(self.costs[u] for u in state)

    def feasible(self, state):
        state = tuple(state)
        nodes = set(state)
        return (
            len(nodes) == len(state)
            and nodes <= self._node_universe
            and self.total(state) <= self.budget + self.tolerance
        )

    def saturate(self, order):
        if self._unit_cost:
            return tuple(sorted(order[: int(self.budget)]))
        chosen = []
        spent = 0.0
        for u in order:
            if spent + self.costs[u] <= self.budget + self.tolerance:
                chosen.append(u)
                spent += self.costs[u]
        while chosen and self.total(chosen) > self.budget + self.tolerance:
            chosen.pop()
        return tuple(sorted(chosen))


def prepare(costs, budget):
    """Exact equality detects uniform costs. No fuzzy merging of distinct costs."""
    raw = {int(u): float(c) for u, c in costs.items()}
    budget = float(budget)
    if (
        not math.isfinite(budget)
        or budget < 0
        or any(not math.isfinite(c) or c < 0 for c in raw.values())
    ):
        raise ValueError("costs and budget must be finite and nonnegative")
    values = set(raw.values())
    uniform = len(values) == 1 and next(iter(values)) > 0
    if uniform:
        unit = next(iter(values))
        # Strict floor of represented B/c; no undocumented upward rounding.
        ratio = budget / unit
        k = len(raw) if ratio >= len(raw) else math.floor(ratio)
        internal = {u: 1.0 for u in raw}
        return CostBudget(internal, float(k)), {
            "path": "uniform_native",
            "cost_unit": unit,
            "effective_K": k,
            "original_budget": budget,
        }
    return CostBudget(raw, budget), {
        "path": "heterogeneous",
        "cost_unit": 1.0,
        "effective_K": None,
        "original_budget": budget,
    }
