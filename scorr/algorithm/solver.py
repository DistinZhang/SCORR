"""Single-instance SCORR solver and common online timing protocol."""

import math
import os
import random
import signal
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from . import audit, selection, state
from .budget import prepare
from .evaluator import build_library
from .history import Rounds
from .initialization import initialize
from .search import active_search


class GraphData:
    def __init__(self, graph):
        self.n = len(graph)
        self.nodes = tuple(range(self.n))
        self.index = self.nodes
        self.adj = tuple(tuple(sorted(graph.neighbors(u))) for u in self.nodes)


class Run:
    def __init__(self, seconds, seed, variant, max_rounds, initial_lcc, beta, gamma, alpha_max,
                 save_iterations):
        self.seconds = seconds
        self.rng = random.Random(seed)
        self.variant = variant
        self.max_rounds = max_rounds
        self.initial_lcc = initial_lcc
        self.direction = selection.DirectionConfig(beta, gamma)
        self.ratios = selection.removal_ratios(alpha_max)
        self.parameters = {
            "beta": beta,
            "gamma": gamma,
            "alpha_max": alpha_max,
            "scale_ratios": self.ratios,
        }
        self.trace = []
        self.rounds = Rounds(save_iterations)
        self.observations = {}
        self.initialization = {}
        self.initial_best = None
        self.reason = None
        self.start = time.perf_counter_ns()
        self.deadline = self.start + int(seconds * 1e9)

    def expired(self):
        if time.perf_counter_ns() >= self.deadline:
            self.reason = "wall_time_budget"
            return True
        return False

    def keep_running(self, best):
        if self.max_rounds is not None and self.rounds.count >= self.max_rounds:
            self.reason = "fixed_round_check"
        elif best <= 1:
            self.reason = "LCC_lower_bound_1"
        elif (
            int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            >= 16 * 1024**3
        ):
            self.reason = "actual_process_RSS_16GiB"
        else:
            return not self.expired()
        return False


class TimeLimit(Exception):
    pass


def _timeout(signum, frame):
    raise TimeLimit


def _boundary(raw, budget, dispatch):
    if not raw or math.fsum(raw.values()) <= budget:
        return tuple(raw)
    if dispatch["effective_K"] == 0:
        return ()
    if min((c for c in raw.values() if c > 0), default=math.inf) > budget:
        return tuple(u for u, c in raw.items() if c == 0)
    return None


def solve(
    graph,
    costs,
    budget,
    *,
    seconds=600,
    seed=0,
    variant="F",
    beta=1.0,
    gamma=1.0,
    alpha_max=0.3,
    network="custom",
    output=None,
    journal=False,
    summary_only=True,
    max_rounds=None,
    build_dir=None,
    baseline=None,
):
    """Minimize residual LCC on a simple undirected graph with IDs 0..N-1.

    Use the main thread of a Linux process; timing uses SIGALRM. The default
    variant F is the full method. I/A/B/C/D each disable one paper component.
    max_rounds is a regression limit, not the default stopping rule.
    A batch may supply a private temporary build_dir shared by its sequential jobs.
    """
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("simple undirected graph required")
    if set(graph) != set(range(len(graph))) or any(type(u) is not int for u in graph):
        raise ValueError("integer node IDs 0..N-1 required")
    raw = {
        int(u): float(c)
        for u, c in (costs.items() if hasattr(costs, "items") else enumerate(costs))
    }
    if set(raw) != set(graph):
        raise ValueError("one fixed cost per node required")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("positive time limit required")
    if max_rounds is not None and (not isinstance(max_rounds, int) or max_rounds < 1):
        raise ValueError("positive regression round count required")
    if variant not in ("F", "I", "A", "B", "C", "D"):
        raise ValueError(f"unknown variant: {variant}")
    if variant != "F" and (baseline is not None or (beta, gamma, alpha_max) != (1, 1, 0.3)):
        raise ValueError("each ablation changes only its designated component")
    budget = float(budget)
    constraint, dispatch = prepare(raw, budget)
    out = Path(output) if output is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "result.json").exists():
            raise FileExistsError(out / "result.json")
    with TemporaryDirectory() as tmp:
        build = build_library(build_dir if build_dir is not None else tmp)
        initial_lcc = max(map(len, nx.connected_components(graph)), default=0)
        state.reset_stats()
        run = Run(seconds, seed, variant, max_rounds, initial_lcc, beta, gamma, alpha_max,
                  save_iterations=out is not None and not summary_only)
        trivial = _boundary(raw, budget, dispatch)
        detail = {}
        if trivial is not None:
            residual = graph.copy()
            residual.remove_nodes_from(trivial)
            run.initial_best = max(map(len, nx.connected_components(residual)), default=0)
            run.trace.append(
                [time.perf_counter_ns() - run.start, run.initial_best, False, trivial, -1]
            )
            run.reason = "exact_budget_boundary"
        else:
            previous = signal.signal(signal.SIGALRM, _timeout)
            try:
                run.data = GraphData(graph)
                signal.setitimer(
                    signal.ITIMER_REAL, max(0.001, (run.deadline - time.perf_counter_ns()) / 1e9)
                )
                initialize(run, constraint, build, observer=baseline)
                if baseline is None:
                    detail = active_search(run, constraint, build)
                else:
                    detail = baseline.search(run)
                    run.reason = "native_search_completed"
            except TimeLimit:
                run.reason = "wall_time_budget"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
        elapsed = (time.perf_counter_ns() - run.start) / 1e9
        return audit.finalize(
            graph,
            raw,
            budget,
            constraint,
            dispatch,
            run,
            build,
            out=out,
            journal=journal,
            summary_only=summary_only,
            elapsed=elapsed,
            detail=detail,
            network=network,
            seed=seed,
            method="SCORR" if baseline is None else baseline.name,
        )
