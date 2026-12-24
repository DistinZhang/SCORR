"""Post-clock observations only; never changes search or reads prior answers."""

import csv
import gzip
import hashlib
import json
import math
from contextlib import nullcontext

import networkx as nx
import numpy as np

from . import state as compact
from .evaluator import FullGraphAudit
from .history import History

CHECKPOINTS = (30.0, 60.0, 120.0, 180.0, 300.0, 450.0, 600.0)


def summarize(
    trace,
    seconds,
    initial_lcc,
    graph,
    costs,
    budget,
    dispatch,
    full,
    output=None,
):
    targets = sorted({t for t in CHECKPOINTS if t <= seconds} | {float(seconds)})
    rows = []
    # Use exactly the final-winner ordering, including equal-LCC unit-cost ties.
    for t in targets:
        winner, count = _best_completed(trace, t, dispatch["path"] == "uniform_native")
        nodes = list(winner[3]) if winner else []
        value = int(winner[1]) if winner else initial_lcc
        spent = math.fsum(float(costs[u]) for u in nodes)
        assert len(nodes) == len(set(nodes)) and full(nodes) == value
        assert spent <= budget + 1e-10 * max(1.0, budget)
        if dispatch["path"] == "uniform_native" and winner:
            assert len(nodes) == dispatch["effective_K"]
        item = {
            "online_seconds": t,
            "LCC": value,
            "actual_cost": spent,
            "removal_count": len(nodes),
            "best_query_completed_s": winner[0] / 1e9 if winner else None,
            "evaluated_query_count": count,
            "removed_nodes": nodes,
        }
        rows.append(item)
    improvements = []
    best = initial_lcc
    for row in trace.rows(contenders=True) if isinstance(trace, History) else trace:
        if row[0] <= seconds * 1e9 and int(row[1]) < best:
            best = int(row[1])
            improvements.append((row[0] / 1e9, best))
    final = rows[-1]["LCC"]
    last = improvements[-1][0] if improvements else 0.0

    def incumbent(t):
        return min([initial_lcc] + [v for s, v in improvements if s <= t])

    def first_within(fraction):
        if initial_lcc <= final * (1.0 + fraction):
            return 0.0
        return next((s for s, v in improvements if v <= final * (1.0 + fraction)), None)

    convergence = {
        "final_LCC": final,
        "last_improvement_s": last,
        "trailing_no_improvement_s": max(0.0, seconds - last),
        "first_within_1pct_of_observed_final_s": first_within(0.01),
        "first_within_5pct_of_observed_final_s": first_within(0.05),
        "last_120s_LCC_drop": incumbent(max(0.0, seconds - 120.0)) - final,
        "last_300s_LCC_drop": incumbent(max(0.0, seconds - 300.0)) - final,
        "stability_observation_only": True,
        "caveat": "Retrospective stability within this run, not proof of global convergence or an online stopping rule.",
    }
    if output is not None:
        output.mkdir(exist_ok=True)
        for item in rows:
            (output / f"checkpoint_{item['online_seconds']:g}s.json").write_text(
                json.dumps(item, indent=2) + "\n"
            )
        (output / "convergence.json").write_text(json.dumps(convergence, indent=2) + "\n")
    return [{k: v for k, v in r.items() if k != "removed_nodes"} for r in rows], convergence


def _best_completed(trace, seconds, lexicographic):
    ns = seconds * 1e9
    if isinstance(trace, History):
        rows = trace.rows(contenders=True)
        count = trace.count_through(ns)
    else:
        rows = trace
        count = sum(r[0] <= ns for r in trace)
    winner = None
    for row in rows:
        if row[0] > ns:
            continue
        if winner is None or row[1] < winner[1]:
            winner = row
            continue
        if not lexicographic or row[1] != winner[1]:
            continue
        if tuple(row[3]) < tuple(winner[3]):
            winner = row
    return winner, count


FIELDS = [
    "network",
    "heuristic",
    "removals",
    "LCC_ratio",
    "LCC",
    "network_size",
    "dismantling_time",
]


def finalize(
    graph,
    raw,
    budget,
    constraint,
    dispatch,
    run,
    build,
    *,
    out,
    journal,
    summary_only,
    elapsed,
    detail,
    network,
    seed,
    method,
):
    """Check deadlines, budgets and LCC independently before returning a result."""
    trace = run.trace
    if isinstance(trace, History):
        trace.finish()
    seconds = run.seconds
    initial_lcc = run.initial_lcc
    full = FullGraphAudit(graph, build)
    if summary_only:
        anytime_checkpoints, convergence = [], None
    else:
        anytime_checkpoints, convergence = summarize(
            trace,
            seconds,
            initial_lcc,
            graph,
            raw,
            float(budget),
            dispatch,
            full,
            output=out,
        )
    winner, eligible = _best_completed(trace, seconds, dispatch["path"] == "uniform_native")
    if winner is None:
        raise RuntimeError("no feasible evaluation completed before online deadline")
    nodes = list(winner[3]) if winner else []
    value = int(winner[1]) if winner else initial_lcc
    residual = graph.copy()
    residual.remove_nodes_from(nodes)
    assert full(nodes) == max(map(len, nx.connected_components(residual)), default=0) == value
    spent = math.fsum(raw[u] for u in nodes)
    assert len(nodes) == len(set(nodes)) and spent <= float(budget) + 1e-10 * max(
        1.0, float(budget)
    )
    digest = hashlib.sha256()
    initial_digest = hashlib.sha256()
    best = initial_lcc
    improvements = []
    time_to_best = winner[0]
    checks = (
        set(np.linspace(0, len(trace) - 1, min(32, len(trace)), dtype=int).tolist())
        if trace
        else set()
    )
    with (
        gzip.open(out / "queries.jsonl.gz", "wt", compresslevel=2)
        if journal and out is not None
        else nullcontext()
    ) as stream:
        for i, row in enumerate(trace):
            if row[1] == value:
                time_to_best = min(time_to_best, row[0])
            state = row[3]
            payload = compact.state_payload(state)
            payload.pop("parent_index", None)
            cost = constraint.total(state)
            assert cost <= constraint.budget + constraint.tolerance
            if dispatch["path"] == "uniform_native":
                assert len(state) == dispatch["effective_K"]
            encoded = (
                json.dumps([int(row[1]), payload, int(row[4])], separators=(",", ":")).encode()
                + b"\n"
            )
            digest.update(encoded)
            if row[4] == -1:
                initial_digest.update(encoded)
            improving = row[0] <= seconds * 1e9 and row[1] < best
            if i in checks or improving:
                chosen = list(state)
                assert len(chosen) == len(set(chosen)) and full(chosen) == row[1]
                assert math.fsum(raw[u] for u in chosen) <= float(budget) + 1e-10 * max(
                    1.0, float(budget)
                )
            if improving:
                best = int(row[1])
                improvements.append(
                    {
                        "query_index": i,
                        "time_s": row[0] / 1e9,
                        "LCC": best,
                        "removed_count": len(state),
                    }
                )
            if stream is not None:
                stream.write(
                    json.dumps(
                        dict(
                            index=i,
                            completion_ns=row[0],
                            LCC=int(row[1]),
                            parent_index=int(row[4]),
                            cost=cost * dispatch["cost_unit"],
                            **payload,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    result = {
        "status": "completed",
        "network": network,
        "heuristic": method,
        "seed": seed,
        "N": len(graph),
        "M": graph.number_of_edges(),
        "initialization": run.initialization,
        "direction_policy": run.parameters,
        "ablation_variant": run.variant,
        "costs_fixed": True,
        "cost_budget": float(budget),
        "actual_cost": spent,
        "removed_nodes": nodes,
        "removal_count": len(nodes),
        "initial_LCC": initial_lcc,
        "LCC": value,
        "LCC_ratio": value / max(1, len(graph)),
        "initial_best_lcc": run.initial_best,
        "anytime_checkpoints": anytime_checkpoints,
        "convergence": convergence,
        "dismantling_time": elapsed,
        "time_to_best_s": time_to_best / 1e9,
        "algorithm_time_limit_s": seconds,
        "termination": run.reason,
        "dispatch": dispatch,
        "unique_queries_recorded": len(trace),
        "eligible_queries": eligible,
        "query_sequence_sha256": digest.hexdigest(),
        "initial_sequence_sha256": initial_digest.hexdigest(),
        "proposal_sequence_sha256": run.rounds.hexdigest(),
        "regression_round_limit": run.max_rounds,
        "completed_ticks": run.rounds.count,
        "detail": detail,
        "compact_stats": dict(compact.STATS),
        "validation": "all-query budget and uniform cardinality; independent full BFS improvements and sample; final materialized NetworkX",
        "timing_scope": "graph setup, up to 128 initial labels and search; excludes imports, compilation, shared input preparation, output and independent audit",
    }
    if out is not None:
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        (out / "improvements.json").write_text(json.dumps(improvements, indent=2) + "\n")
        if run.rounds.count and not summary_only:
            with (out / "iterations.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=run.rounds.fields)
                w.writeheader()
                w.writerows(run.rounds)
        with (out / "result.csv").open("w", newline="") as f:
            row = {
                "network": network,
                "heuristic": method,
                "removals": repr(list(enumerate(nodes, 1))),
                "LCC_ratio": result["LCC_ratio"],
                "LCC": value,
                "network_size": len(graph),
                "dismantling_time": elapsed,
            }
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerow(row)
    return result
