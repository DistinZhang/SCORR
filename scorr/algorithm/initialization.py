"""Shared online initialization for SCORR and AT-ILS."""

import math
import time

from .evaluator import FragmentEvaluator


def initialize(run, constraint, build, observer=None):
    """Stream at most 128 distinct budget-saturated solutions; I uses only random orders."""
    data = run.data
    guided = run.variant != "I"
    seen = set()
    evaluator = FragmentEvaluator(data, build)
    try:
        for attempt in range(513):
            if run.expired():
                break
            if guided and attempt == 0:
                order = sorted(
                    data.nodes,
                    key=lambda u: (
                        -len(data.adj[u]) / constraint.costs[u]
                        if constraint.costs[u] > 0
                        else -math.inf,
                        u,
                    ),
                )
            else:
                order = list(data.nodes)
                run.rng.shuffle(order)
            state = constraint.saturate(order)
            if state in seen:
                continue
            seen.add(state)
            value = evaluator.full_batch([state])[0]
            if observer is not None:
                observer.record(order, value)
            elapsed = time.perf_counter_ns() - run.start
            if elapsed <= run.deadline - run.start:
                run.observations[state] = value
                run.trace.append([elapsed, value, False, state, -1])
            if guided and attempt == 0:
                run.initialization["static_degree_cost"] = {
                    "LCC": value,
                    "cost": constraint.total(state),
                    "removal_count": len(state),
                    "completion_s": elapsed / 1e9,
                }
            if len(seen) == 128:
                break
    finally:
        evaluator.close()
    run.initial_best = min(run.observations.values(), default=None)
    run.initialization.update(
        guided=guided,
        completed_labels=len(run.observations),
        elapsed_s=(time.perf_counter_ns() - run.start) / 1e9,
    )
