"""Replay fixed orders, or solve again with the original fixed-cost C++ adapters."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import data
from scorr import BASE, MAIN, TRANS, key, new_output, output_root, rows, write

WEIGHTED = ("GND", "GNDR", "EGND", "FINDER")


def prefix(order, costs, limit):
    if len(set(order)) != len(order) or any(v < 0 or v >= len(costs) for v in order):
        raise ValueError("Invalid removal sequence")
    lo, hi = 0, len(order)
    values = [float(costs[i]) for i in order]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if math.fsum(values[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return order[:lo]


def evaluate(r, order):
    c, b, n = key(r)
    weights = data.costs(n, c)
    limit = data.budget(n, c, b)
    # Preserve the original baseline's float64 reduction at the budget boundary.
    if c in data.COSTS[1:]:
        limit = float(b) * float(weights.sum())
    if r.get("budget"):
        assert math.isclose(float(r["budget"]), limit, abs_tol=1e-10, rel_tol=1e-13)
        limit = float(r["budget"])
    ids = prefix(order, weights, limit)
    lcc, spent = data.evaluate(n, c, b, ids)
    return dict(LCC=lcc, actual_cost=spent, removal_count=len(ids),
                removed=" ".join(map(str, ids)))


def replay(r):
    if r.get("status") == "time_limit_24h":
        assert not r["order"] and not r["LCC"]
        return None
    result = evaluate(r, list(map(int, r["order"].split())))
    assert result["LCC"] == int(r["LCC"]), (key(r), result["LCC"], r["LCC"])
    if r.get("actual_cost"):
        assert math.isclose(result["actual_cost"], float(r["actual_cost"]), abs_tol=1e-9)
        assert result["removal_count"] == int(r["removal_count"])
    return result


def compile_native(method, root):
    names = {"GND": "gnd_fixed", "EGND": "egnd_fixed", "GNDR": "reinsertion_fixed"}
    for m in (["GND", "GNDR"] if method == "GNDR" else [method]):
        args = ["g++", "-O3", "-std=c++17", BASE/m/(names[m]+".cpp"), "-o", root/m]
        if m == "GNDR":
            args.append("-lboost_program_options")
        subprocess.run(args, check=True)


def native(method, r, root, seconds):
    c, _, n = key(r)
    costs = data.costs(n, "normalized" if c == "passengers" else c)
    target = int(r["target_LCC"])
    with TemporaryDirectory(dir=root) as tmp:
        wd = Path(tmp)
        graph, weights = wd/"graph", wd/"costs"
        np.savetxt(graph, data.topology(n)[1].astype(np.int64)+1, fmt="%d")
        np.savetxt(weights, costs, fmt="%.17g")
        started = time.monotonic()

        def execute(cmd):
            subprocess.run(cmd, cwd=wd, check=True, stdout=subprocess.DEVNULL,
                           timeout=max(.001, seconds-(time.monotonic()-started)))

        def read_order(path):
            return [int(u)-1 for u in path.read_text().split()]

        ensemble = method == "EGND"
        path = wd/("member_" if ensemble else "gnd.txt")
        args = [graph, weights, str(len(costs))]
        execute([root/("EGND" if ensemble else "GND"), *args, str(target),
                 path, "-", "fixed", "0", "1000", os.devnull])
        if ensemble:
            best = math.inf
            for i in range(1000):
                order = read_order(wd/f"member_{i}.txt")
                cost = math.fsum(costs[i] for i in order)
                if cost < best:
                    best, selected = cost, order
            return selected
        if method == "GNDR":
            restored = wd/"restored.txt"
            execute([root/"GNDR", *args, str(target+1), path, restored, "fixed"])
            path = restored
        return read_order(path)


def main(method):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--network", choices=data.NETWORKS + data.TRANSPORT)
    p.add_argument("--cost", choices=data.COSTS[1:])
    p.add_argument("--ratio", choices=data.RATIOS)
    p.add_argument("--transport", action="store_true", help="Use adopted transport cases")
    if method != "FINDER":
        p.add_argument("--output", type=Path, help="Run directory for native results")
        p.add_argument("--native", action="store_true", help="Solve the recorded LCC targets")
        p.add_argument("--seconds", type=float, default=86400)
    args = p.parse_args()
    is_native = getattr(args, "native", False)
    if is_native and not (0 < args.seconds < math.inf):
        p.error("Use a positive finite time limit")
    folder = BASE/method/"results"
    if args.transport:
        cases = [dict(r, cost="passengers", order=r["order"] or r["removed"], actual_cost=r["actual_cost_raw"])
                 for r in rows(TRANS/"solutions.csv") if r["method"] == method]
    else:
        cases = rows(folder/"orders.csv.gz")
    cases = [r for r in cases if (not args.network or args.network == r["network"])
             and (not args.ratio or args.ratio == r["budget_ratio"])
             and (not args.cost or args.cost == r["cost"])]
    if not cases:
        p.error("No cases matched; for London/airport include --transport")
    if not is_native:
        if getattr(args, "output", None):
            p.error("--output requires --native")
        stats = Counter("checked" if replay(r) else "timeout" for r in cases)
        print(method, "transport sets" if args.transport else "weighted orders", dict(stats))
        return
    if args.output:
        branch = "transport" if args.transport else "weighted"
        out = output_root(output_root(args.output)/"baselines"/branch/method)
        if (out/"results.csv").exists():
            p.error("Native results already exist; use a new --output")
    else:
        out = new_output(folder, method)
    print(out, flush=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        compile_native(method, root)
        for r in cases:
            c, b, n = key(r)
            record = dict(method=method, network=n, cost=c, budget_ratio=b,
                          target_LCC=r["target_LCC"], seconds=args.seconds)
            start = time.monotonic()
            try:
                order = native(method, r, root, args.seconds)
                record.update(status="completed", **evaluate(r, order), order=" ".join(map(str, order)))
            except subprocess.TimeoutExpired:
                record.update(status="timeout", LCC="", actual_cost="", removal_count="",
                              removed="", order="")
            record["elapsed_s"] = time.monotonic()-start
            print(n, c, b, record["status"], "LCC", record["LCC"], flush=True)
            write(out/"results.csv", [record], "a")


def native_records(source, transport):
    """A supplied native method replaces its whole domain, never just its successes."""
    if source is None:
        return {}
    branch = "transport" if transport else "weighted"
    records = {}
    for method in WEIGHTED[:-1]:
        path = source/"baselines"/branch/method/"results.csv"
        if not path.exists():
            continue
        results = rows(path)
        expected = (set(("passengers", b, n) for b in data.RATIOS for n in data.TRANSPORT)
                    if transport else {key(r) for r in rows(BASE/method/"results/orders.csv.gz")})
        if len(results) != len(expected) or {key(r) for r in results} != expected:
            raise ValueError(f"Incomplete native {method} batch: expected {len(expected)} cases in {path}")
        for r in results:
            assert r["method"] == method and r["status"] in ("completed", "timeout")
            if r["status"] == "completed":
                assert replay(r)["removed"] == r["removed"]
            else:
                assert not r["LCC"]
            records[method, *key(r)] = r
        print(f"Using {len(results)} native {method} results ({branch})")
    return records


def verify():
    points = rows(MAIN/"baseline_points.csv")
    tests = Counter()
    all_rows = []
    for path in BASE.glob("*/results/results.csv"):
        method = path.parents[1].name
        saved = rows(path)
        all_rows.extend(saved)
        records = rows(path.with_name("unit.csv.gz"))
        expected = {(r["method"], key(r)): r["LCC"] for r in saved
                    if r["cost"] == "unit" and r["status"] == "plotted"}
        assert len(records) == len(expected)
        for r in records:
            assert expected.pop((r["method"], key(r))) == r["LCC"]
            replay(r)
            tests["unit"] += 1
        if method not in WEIGHTED:
            continue
        expected = {key(r): r for r in saved if r["cost"] != "unit"}
        assert len(expected) == 96
        for r in rows(path.with_name("orders.csv.gz")):
            point = expected.pop(key(r))
            if replay(r):
                assert point["status"] == "plotted" and point["LCC"] == r["LCC"]
                tests["weighted"] += 1
            else:
                assert method == "EGND" and point["status"] == "missing_solution"
                tests["timeout"] += 1
        assert not expected
    assert Counter(tuple(r.items()) for r in points) == Counter(tuple(r.items()) for r in all_rows)
    assert tests == {"unit": 929, "weighted": 372, "timeout": 12}, tests
    print("Baseline prefix checks:", dict(tests), flush=True)
