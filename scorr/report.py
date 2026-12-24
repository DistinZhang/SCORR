"""Rebuild paper summaries from the saved solutions and the shared graph inputs."""
from collections import Counter, defaultdict
from itertools import product
import math
import statistics

import networkx as nx
import data
from baseline import sequences
from scorr import (ABL, MAIN, ROOT, SENS, TRANS, VARIANTS, analysis_args, key,
                   new_output, rows, run_folder, write)
from scorr.batch import CONFIGS, DEFAULT_CONFIG, run_key, summarize
from scorr.check import verify_sources

if not __debug__:
    raise RuntimeError("Do not disable checks with -O")

CASES = set(product(data.COSTS, data.RATIOS, data.NETWORKS))


def record(folder, name, results):
    path = folder / name
    assert rows(path) == [{k: str(v) for k, v in r.items()} for r in results], path
    print(f"{folder.parent.name}: {len(results)} rows in {name}", flush=True)


def check_sets(folder, metadata, *labels):
    def index(r):
        return (*key(r), *(r[label] for label in labels))

    todo = {index(r): r for r in metadata}
    assert len(todo) == len(metadata)
    for r in sorted(rows(folder/"sets.csv.gz"), key=lambda v: v["network"]):
        meta = todo.pop(index(r))
        c, b, n = key(r)
        ids = list(map(int, r["removed"].split()))
        value, spent = data.evaluate(n, c, b, ids)
        assert int(meta["LCC"]) == value and int(meta["N"]) == data.topology(n)[0], index(r)
        assert math.isclose(float(meta["LCC_over_N"]), value/int(meta["N"]), abs_tol=1e-12)
        if c == "unit":
            assert len(ids) == int(data.budget(n, c, b))
        assert math.isclose(spent, float(meta["actual_cost"]), rel_tol=1e-12, abs_tol=1e-9)
        assert len(ids) == int(meta["removal_count"])
        budget = meta["budget"] if "budget" in meta else meta["cost_budget"]
        assert math.isclose(data.budget(n, c, b), float(budget), rel_tol=1e-12)
    assert not todo


def baseline_points(source=None):
    points = rows(MAIN/"baseline_points.csv")
    overrides = sequences.native_records(source, transport=False)
    for r in points:
        replacement = overrides.pop((r["method"], *key(r)), None)
        if replacement:
            r.update(status="plotted" if replacement["LCC"] else "missing_solution",
                     time_s=replacement["elapsed_s"], LCC=replacement["LCC"])
    assert not overrides
    return points


def scores_by_method(source=None):
    methods = defaultdict(dict)
    for r in baseline_points(source):
        if r["status"] == "plotted":
            assert float(r["time_s"]) <= 86400
            methods[r["method"]][key(r)] = int(r["LCC"])
    # AT-ILS is paired with SCORR in the main five-seed batch.
    assert len(methods) == 20 and "AT-ILS" not in methods
    return methods


def check_multiseed(root, methods, source=None):
    folder = run_folder(root, source)
    meta = rows(folder/"results.csv")
    def identity(r):
        return key(r), r["method"], int(r["seed"])

    saved = {identity(r): r for r in meta}
    if len(saved) != len(meta) or set(saved) != set(product(CASES, methods, range(5))):
        raise ValueError(f"{root.parent.name}: expected all 144 instances, {list(methods)}, seeds 0-4")
    if not all(float(r["seconds"]) == 600 for r in meta):
        raise ValueError("Manuscript comparisons require 600-second runs")
    initial = {}
    for r in meta:
        if r["method"] != "I":
            digest = r["initial_sequence_sha256"]
            assert digest and initial.setdefault((key(r), r["seed"]), digest) == digest
    check_sets(folder, meta, "method", "seed")
    last = {}
    for r in rows(folder/"curves.csv.gz"):
        k = identity(r)
        t, v = float(r["time_s"]), int(r["LCC"])
        old_t, old_v = last.get(k, (0, math.inf))
        assert old_t <= t <= 600 and v < old_v, k
        last[k] = t, v
    assert last == {k: (float(r["time_to_best_s"]), int(r["LCC"])) for k,r in saved.items()}
    means = defaultdict(dict)
    for r in rows(folder/"summary.csv"):
        case, m = key(r), r["method"]
        assert case not in means[m] and int(r["runs"]) == 5
        values = [int(saved[case,m,s]["LCC"]) for s in range(5)]
        n = int(data.INDEX[case[2],case[0]]["N"])
        avg, sd = statistics.mean(values), statistics.stdev(values)
        for field, value in (("LCC_mean",avg), ("LCC_sd",sd), ("f_mean",avg/n), ("f_sd",sd/n)):
            assert math.isclose(float(r[field]), value, abs_tol=1e-12), (case,m,field)
        means[m][case] = avg
    assert set(means) == set(methods) and all(set(v) == CASES for v in means.values())
    print(f"{root.parent.name}: {len(meta)} solutions, trajectories and five-seed summaries verified")
    return means


def comparison(source=None):
    means = check_multiseed(MAIN, ("SCORR", "AT-ILS"), source)
    methods = {**scores_by_method(source), "AT-ILS": means["AT-ILS"]}
    outcomes = Counter()
    for k, value in means["SCORR"].items():
        best = min(m[k] for m in methods.values() if k in m)
        outcomes[(value > best) - (value < best)] += 1
    print("SCORR vs best available baseline (W/T/L):", "/".join(str(outcomes[s]) for s in (-1,0,1)))


def ablation(source=None):
    check_multiseed(ABL, VARIANTS, source)
    from experiment_jobs.ablation.plot import load
    traces, _ = load(source)
    print(f"Figure 6: {len(traces)} iteration traces verified")


def transport_inputs(source=None):
    reference = rows(TRANS/"solutions.csv")
    if source is None:
        return reference, rows(TRANS/"multiseed.csv")
    folder = run_folder(TRANS, source)
    meta = rows(folder/"results.csv")
    check_sets(folder, meta, "method", "seed")
    removed = {run_key(r): r["removed"] for r in rows(folder/"sets.csv.gz")}
    timed = [dict(r, removed=removed[run_key(r)]) for r in meta if r["method"] != "Cost-only"]
    expected = set(product(data.TRANSPORT, data.RATIOS, ("SCORR","AT-ILS"), range(5)))
    actual = {(r["network"],r["budget_ratio"],r["method"],int(r["seed"])) for r in timed}
    if actual != expected or len(timed) != len(expected):
        raise ValueError("Transport figures require both networks, both budgets and seeds 0-4")
    if len({float(r["seconds"]) for r in timed}) != 1:
        raise ValueError("Inconsistent time limits")
    overrides = sequences.native_records(source, transport=True)
    maps = []
    for r in reference:
        method, net, b = r["method"], r["network"], r["budget_ratio"]
        if method in ("SCORR", "AT-ILS"):
            continue
        new = overrides.pop((method,"passengers",b,net), None)
        if new is not None:
            if not new["LCC"]:
                raise ValueError(f"Cannot plot timed-out transport baseline: {method} {net} {b}")
            r = dict(new, actual_cost_raw=new["actual_cost"], cost_budget_raw=data.budget(net,"passengers",b))
        maps.append(r)
    assert not overrides
    maps.extend(dict(r, actual_cost_raw=r["actual_cost"], cost_budget_raw=r["budget"])
                for r in timed if r["seed"] == "0")
    return maps, [r for r in timed if r["seed"] != "0"]


def transport_stats(maps, extra):
    """Seed 0 supplies the four map pairs. Seeds 1-4 are additional timed solves."""
    methods = ("SCORR", "AT-ILS")
    saved = [dict(r,seed="0",actual_cost=r["actual_cost_raw"]) for r in maps if r["method"] in methods]
    saved += extra
    values, initial = {}, {}
    for r in saved:
        net, b, m, s = r["network"], r["budget_ratio"], r["method"], int(r["seed"])
        k = net, b, m, s
        assert k not in values
        if "seconds" in r:
            assert r["cost"] == "passengers" and int(r["initial_count"]) == 128
            digest = r["initial_sequence_sha256"]
            assert initial.setdefault((net,b,s),digest) == digest
            assert 0 <= float(r["time_to_best_s"]) <= float(r["seconds"])
        ids = list(map(int,r["removed"].split()))
        n = data.topology(net)[0]
        size, spent = data.evaluate(net,"passengers",b,ids)
        assert size == int(r["LCC"]) and spent == float(r["actual_cost"])
        assert n == int(r["N"]) and len(ids) == int(r["removal_count"])
        values[k] = size, n-len(ids), len(ids)
    assert set(values) == set(product(data.TRANSPORT,data.RATIOS,methods,range(5)))
    result = []
    for net,b,m in product(data.TRANSPORT,data.RATIOS,methods):
        row = dict(network=net,budget_ratio=b,method=m,runs=5)
        obs = [values[net,b,m,s] for s in range(5)]
        for label,col in zip(("LCC","retained","removed"),zip(*obs),strict=True):
            row[label+"_mean"] = statistics.fmean(col)
            row[label+"_sd"] = statistics.stdev(col)
        result.append(row)
    return result


def transport(source=None, out=None):
    maps, extra = transport_inputs(source)
    if source is None:
        assert all(float(r["seconds"]) == 600 for r in extra)
    results = []
    for n in data.TRANSPORT:
        edges, raw, _ = data.load(n, "passengers", "0.05")
        graph = nx.Graph()
        graph.add_nodes_from(range(len(raw)))
        graph.add_edges_from(edges)
        records = [r for r in maps if r["network"] == n]
        for b in data.RATIOS:
            limit = data.budget(n, "passengers", b)
            cheap = sequences.prefix(sorted(range(len(raw)), key=lambda i:(raw[i], i)), raw, limit)
            entries = [r for r in records if r["budget_ratio"] == b]
            assert len(entries) == 6 and {r["method"] for r in entries} == {"SCORR","AT-ILS",*sequences.WEIGHTED}
            for r in entries + [dict(method="Cost-only", removed=" ".join(map(str, cheap)))]:
                ids = list(map(int, r["removed"].split()))
                value, spent = data.evaluate(n, "passengers", b, ids)
                residual = graph.copy()
                residual.remove_nodes_from(ids)
                if r["method"] != "Cost-only":
                    assert value == int(r["LCC"]) and spent == float(r["actual_cost_raw"])
                    assert len(ids) == int(r["removal_count"]) and limit == float(r["cost_budget_raw"])
                    if r.get("order"):
                        result = sequences.replay(dict(r, cost="passengers", actual_cost=spent))
                        assert set(result["removed"].split()) == set(r["removed"].split())
                results.append(dict(network=n, budget_ratio=b, method=r["method"], N=len(raw),
                     LCC=value, removal_count=len(ids), component_count=nx.number_connected_components(residual),
                     residual_edges=residual.number_of_edges(), retained=len(residual), actual_cost_raw=int(spent),
                     actual_cost_percent=100*spent/int(raw.sum())))
    control = [r for r in results if r["method"] in ("SCORR","Cost-only")]
    assert len(control) == 8
    stats = transport_stats(maps, extra)
    if source is None:
        for a, b in zip(control, rows(TRANS/"cost_only.csv"), strict=True):
            for k, v in a.items():
                assert str(v) == b[k] or (k == "actual_cost_percent" and math.isclose(v,float(b[k])))
        record(TRANS, "summary.csv", results)
        record(TRANS, "multiseed_summary.csv", stats)
    if out:
        write(out/"map_summary.csv", results)
        write(out/"multiseed_summary.csv", stats)
    print("Transport: 24 map solutions, 4 deterministic controls, 40 timed solutions including seed 0")
    return maps, stats, {(r["network"], r["budget_ratio"]): r for r in control if r["method"] == "Cost-only"}


def sensitivity_records(run=None):
    """Rebuild the shared default from SCORR seed 0, never from five-run means."""
    source = [r for r in rows(run_folder(MAIN,run)/"results.csv")
              if r["method"] == "SCORR" and r["seed"] == "0"]
    main = {key(r): r for r in source}
    if len(source) != len(main) or set(main) != CASES:
        raise ValueError("Appendix E needs the 144 SCORR seed-0 runs from the main comparison")
    if run is not None:
        folder = run_folder(SENS, run)
        fresh = rows(folder/"results.csv")
        if {(r["method"],key(r)) for r in fresh} != set(product(set(CONFIGS)-{DEFAULT_CONFIG}, CASES)):
            raise ValueError("Appendix E needs 10 non-default configurations on all 144 instances")
        check_sets(folder, fresh, "method", "seed")
        records = []
        for r in source + fresh:
            if r["seed"] != "0" or float(r["seconds"]) != 600:
                raise ValueError("Appendix E requires 600-second runs with seed 0")
            config = DEFAULT_CONFIG if r["method"] == "SCORR" else r["method"]
            c, b, n = key(r)
            records.append(dict(r, config_id=config, group="URD"[data.COSTS.index(c)] + b[-2:]))
        assert len(records) == 1584
        return records
    records = rows(SENS/"results.csv")
    seen = set()
    for r in records:
        config = r["config_id"]
        c, b, n = key(r)
        assert tuple(float(r[f]) for f in ("beta","gamma","alpha_max")) == CONFIGS[config]
        assert r["group"] == "URD"[data.COSTS.index(c)] + b[-2:]
        assert r["seed"] == "0" and float(r["algorithm_time_limit_s"]) == 600
        assert r["N"] == data.INDEX[n,c]["N"]
        seen.add((config, key(r)))
        if config != DEFAULT_CONFIG:
            continue
        run = main[key(r)]
        assert float(run["seconds"]) == 600 and run["N"] == r["N"]
        # Keep the table's case identifiers; discard all old run-specific metadata.
        fixed = {"task_index","config_id","beta","gamma","alpha_max","network",
                 "cost","budget_ratio","group","unit_floor_K"}
        for field in r:
            if field not in fixed:
                r[field] = run.get(field, data.INDEX[n,c].get(field, ""))
        r.update(cost_budget=run["budget"], algorithm_time_limit_s="600",
                 online_elapsed_s=run["elapsed_s"], process_wall_s=run["wall_s"],
                 online_overshoot_s=str(max(0.,float(run["elapsed_s"])-600)),
                 peak_rss_GiB=str(float(run["peak_process_rss_MiB"])/1024))
    assert len(seen) == len(records) == 1584 and seen == set(product(CONFIGS, CASES))
    return records


def sensitivity_points(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["config_id"],r["group"]].append(int(r["LCC"])/int(r["N"]))
    assert len(groups) == 66 and all(len(v) == 24 for v in groups.values())
    points = []
    for i,axis in enumerate(("beta","gamma","alpha_max")):
        for cfg,p in sorted(CONFIGS.items(), key=lambda x:x[1][i]):
            if any(p[j] != CONFIGS[DEFAULT_CONFIG][j] for j in range(3) if j != i):
                continue
            for group in ("U05","U10","R05","R10","D05","D10"):
                points.append(dict(axis=axis, parameter_value=float(p[i]), config_id=cfg,
                                   group=group, Q=math.fsum(groups[cfg,group])))
    assert len(points) == 78
    return points


def sensitivity(source=None, out=None):
    meta = sensitivity_records(source)
    if source is None:
        assert meta == rows(SENS/"results.csv"), "Default rows must match SCORR seed 0"
        check_sets(SENS, [r for r in meta if r["config_id"] != DEFAULT_CONFIG], "config_id")
    points = sensitivity_points(meta)
    if source is None:
        record(SENS, "plot_data.csv", points)
    if out:
        write(out/"plot_data.csv", points)
    groups = defaultdict(list)
    for p in points:
        groups[p["axis"],p["group"]].append(p["Q"])
    peaks = {}
    for axis in ("beta","gamma","alpha_max"):
        peak = max((max(v)-min(v))/min(v) for (a,_),v in groups.items() if a == axis)
        peaks[axis] = peak
        print(f"Maximum relative range for {axis}: {peak:.2%}")
    print("Sensitivity: 144 SCORR seed-0 defaults + 1,440 non-default cases verified")
    return peaks


def section_report(section):
    args = analysis_args(f"Check and summarize {section.parent.name}")
    handlers = {MAIN: comparison, ABL: ablation, TRANS: transport, SENS: sensitivity}
    if args.input is None and args.output is None:
        handlers[section]()
        return
    out = new_output(section, "tables", args.output)
    print(out)
    if args.input:
        folder = run_folder(section, args.input)
        meta = rows(folder/"results.csv")
        if not meta or len({float(r["seconds"]) for r in meta}) != 1:
            raise ValueError("Missing results or mismatched time limits")
        check_sets(folder, meta, "method", "seed")
        groups = defaultdict(list)
        for r in meta:
            groups[run_key(r)[:4]].append(int(r["LCC"]))
        summarize(out, groups)
        print(f"Verified {len(meta)} solutions in {len(groups)} groups")
        expected = {MAIN:1440, ABL:3600, TRANS:40, SENS:1440}
        if (len(meta) < expected[section] or
                (section != TRANS and float(meta[0]["seconds"]) != 600)):
            print("Partial run: per-instance summary only. No reference results substituted.")
            return
    if section in (TRANS, SENS):
        handlers[section](args.input, out)
    else:
        from scorr.tables import aggregate_scores
        handlers[section](args.input)
        records = aggregate_scores(CASES, scores_by_method(args.input), args.input, section)
        write(out/"scores.csv", records[section])


def verify():
    from scorr.tables import check_tables

    verify_sources()
    data.verify()
    sequences.verify()
    comparison()
    ablation()
    transport()
    peaks = sensitivity()
    check_tables(CASES, scores_by_method())
    paper = ROOT/"els-cas-templates"
    figures = [f for root in (MAIN, ABL, TRANS, SENS) for f in (root/"figures").glob("figure_*.pdf")]
    assert len(figures) == 14 and {f.name for f in figures} == {f"figure_{i}.pdf" for i in range(3,17)}
    assert all(f.read_bytes().startswith(b"%PDF-") for f in figures)
    print("PASS: tables 2-4 (CSV), 14 figure files, 5,040 paired runs + 1,440 sensitivity runs")
    if not paper.exists():
        return
    appendix = (paper/"cas-sc-appendix.tex").read_text()
    section = appendix.split(r"\label{app:sensitivity}", 1)[1].split(r"\clearpage", 1)[0]
    for axis, label in (("beta", r"\beta"), ("gamma", r"\gamma"), ("alpha_max", r"\alpha_{\max}")):
        expected = f"{100*peaks[axis]:.2f}" + r"\% for $" + label + "$"
        assert expected in section, f"Appendix E: expected {expected}"
    for figure in figures:
        assert figure.read_bytes() == (paper/"figures"/figure.name).read_bytes(), figure
    print("PASS: 4 LaTeX tables, 14 manuscript figures and Appendix E ranges")


if __name__ == "__main__":
    verify()
