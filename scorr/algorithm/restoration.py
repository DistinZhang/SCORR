"""Screen over-budget prefixes; return feasible exchanges for exact evaluation."""

import math
import time
from bisect import insort


def _unit_completions(
    evaluator, parent, incoming, constraint, rng, deadline, screen_prefix, screen_terminal
):
    removed = set(parent) | set(incoming)
    if constraint.feasible(removed):
        return [()]
    pool = list(parent)
    rng.shuffle(pool)
    anchors = [None] + rng.sample(pool, min(3, len(pool)))
    result = set()
    cap = 64 if screen_prefix and len(parent) > 64 else 0
    terminal_cap = 64 if screen_terminal and len(parent) > 64 else 0
    # Production unit-cost B is integer K. Refuse the specialization otherwise.
    if constraint.budget != int(constraint.budget):
        raise ValueError("unit specialization requires integer B")
    r = len(removed) - int(constraint.budget)
    for index, anchor in enumerate(anchors):
        if time.perf_counter_ns() >= deadline:
            break
        prefix = () if anchor is None else (anchor,)
        if len(prefix) >= r:
            result.add(tuple(sorted(prefix)))
            continue
        if not terminal_cap and len(prefix) == r - 1:
            remaining = [u for u in pool if u not in prefix]
            complete = True
        elif terminal_cap and r == 1:
            # Never pre-score feasible singleton restorations behind the log.
            remaining = pool[: min(len(pool), terminal_cap + 8)]
            complete = True
        else:
            prefix, remaining, complete = evaluator.unit_prefix(
                pool, r - 1, anchor, deadline, cap, terminal_cap, index
            )
        if not complete:
            break
        result.update(tuple(sorted(prefix + (u,))) for u in remaining if u not in prefix)
    return sorted(result)


class PrefixCost:
    """Keep an exact floating expansion; fsum rounds only the tiny expansion.

    Nonnegative fixed costs avoid cancellation/overflow of the usual expansion
    algorithm. This preserves fsum tie/feasibility decisions without rescanning
    the complete restoration prefix on every commit.
    """

    def __init__(self, values=()):
        self.partials = []
        for value in values:
            self.add(value)

    def add(self, value):
        partials = self.partials
        index = 0
        for other in partials:
            if abs(value) < abs(other):
                value, other = other, value
            high = value + other
            low = other - (high - value)
            if low:
                partials[index] = low
                index += 1
            value = high
        partials[index:] = [value]

    def total(self):
        return math.fsum(self.partials)


def completions(
    evaluator, parent, incoming, constraint, rng, deadline, screen_prefix=True, screen_terminal=True
):
    if constraint._unit_cost:
        return _unit_completions(
            evaluator,
            parent,
            incoming,
            constraint,
            rng,
            deadline,
            screen_prefix=screen_prefix,
            screen_terminal=screen_terminal,
        )
    removed = set(parent) | set(incoming)
    required = constraint.total(removed) - constraint.budget - constraint.tolerance
    if required <= 0:
        return [()]
    # Restoring a zero-cost isolated vertex cannot release budget or improve LCC.
    pool = [u for u in parent if constraint.costs[u] > 0]
    rng.shuffle(pool)
    costs = constraint.costs
    max_cost = max((costs[u] for u in pool), default=0.0)
    anchors = [None] + rng.sample(pool, min(3, len(pool)))
    result = set()

    def shortlist(order, cap):
        if not cap or len(order) <= cap:
            return list(order)
        rows = list(order[:cap])
        rest = order[cap:]
        rows += rng.sample(rest, min(8, len(rest)))
        return rows

    for anchor in anchors:
        if time.perf_counter_ns() >= deadline:
            break
        prefix = [] if anchor is None else [anchor]
        chosen = set(prefix)
        accumulator = PrefixCost(constraint.costs[u] for u in prefix)
        released = accumulator.total()
        if released >= required:
            result.add(tuple(sorted(prefix)))
            continue
        evaluator.begin_prefix(pool, prefix)
        try:
            left = [u for u in pool if u not in chosen]
            first = True
            while time.perf_counter_ns() < deadline:
                # If even the most expensive restoration cannot release enough
                # budget, every remaining node is still an infeasible prefix.
                # This exact bound avoids two Python scans on long prefixes.
                if released + max_cost < required:
                    feasible = []
                    partial = left
                else:
                    feasible = []
                    partial = []
                    for u in left:
                        (feasible if released + costs[u] >= required else partial).append(u)
                for u in shortlist(feasible, 64 if screen_terminal else 0):
                    out = list(prefix)
                    insort(out, u)
                    result.add(tuple(out))
                if not partial:
                    break
                # Only over-budget prefixes receive unlogged screening scores.
                if first:
                    values, moments = evaluator.next_values(partial)
                    partial = [
                        u
                        for _, _, _, u in sorted(
                            (v, m, -constraint.costs[u], u)
                            for u, v, m in zip(partial, values, moments)
                        )
                    ]
                    rank = {u: i for i, u in enumerate(partial)}
                    left = sorted(left, key=lambda u: (rank.get(u, len(rank)), u))
                    first = False
                probes = shortlist(partial, 64 if screen_prefix else 0)
                values, moments = evaluator.next_values(probes)
                i = min(
                    range(len(probes)),
                    key=lambda i: (values[i], moments[i], -constraint.costs[probes[i]], probes[i]),
                )
                u = probes[i]
                evaluator.commit(u)
                insort(prefix, u)
                chosen.add(u)
                accumulator.add(constraint.costs[u])
                released = accumulator.total()
                left.remove(u)
        finally:
            evaluator.end_prefix()
    return sorted(result)
