"""One process per timed solve, with a private native build cache per batch."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import fcntl
import gzip
import hashlib
from itertools import chain, product
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import data
from scorr import ABL, BASE, MAIN, ROOT, SENS, TRANS, VARIANTS, new_output, output_root, rows, write

CONFIGS = {}
for axis, levels in enumerate(((.5, 1, 2, 4), (.5, 1, 2, 4), (.1, .2, .3, .4, .5))):
    params = [1, 1, .3]
    for level in levels:
        params[axis] = level
        name = f"b{params[0]:g}_g{params[1]:g}_a{round(params[2]*100)}"
        CONFIGS[name] = tuple(params)


LARGE = tuple(n for n in data.NETWORKS if int(data.INDEX[n, "unit"]["N"]) > 10_000)
DEFAULT_CONFIG = "b1_g1_a30"
KEY = ("method", "network", "cost", "budget_ratio", "seed", "seconds")


def seed_list(value):
    seeds = []
    for part in value.split(","):
        first, _, last = part.partition("-")
        a, b = int(first), int(last or first)
        if not 0 <= a <= b < 2**64 or b - a > 10000 or part.endswith("-"):
            raise argparse.ArgumentTypeError("Invalid seed range")
        seeds.extend(range(a, b + 1))
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Duplicate seed")
    return seeds


def plan(networks, costs, ratios, seeds, methods):
    # Rotate the starting seed across networks, but keep each matched block together.
    for offset, cost, ratio in product(range(len(seeds)), costs, ratios):
        for i, network in enumerate(networks):
            seed = seeds[(offset + i) % len(seeds)]
            for method in methods:
                if method != "Cost-only" or seed == seeds[0]:
                    yield method, network, cost, ratio, seed


def suite_plan(networks, costs, ratios, seeds, blocks):
    """Interleave size strata and rotate costs, budgets and method blocks."""
    ranked = sorted(networks, key=lambda n: int(data.INDEX[n, "unit"]["N"]), reverse=True)
    stride = max(1, len(ranked) // 6)
    order = [n for j in range(stride) for n in ranked[j::stride]]
    settings = list(product(costs, ratios))
    for seed, offset, turn in product(seeds, range(len(settings)), range(len(blocks))):
        for i, network in enumerate(order):
            cost, ratio = settings[(offset + i + i // 6) % len(settings)]
            for method in blocks[(turn + i) % len(blocks)]:
                yield method, network, cost, ratio, seed


def run(section):
    suite = section == "multiseed"
    parser = argparse.ArgumentParser(description=f"SCORR: {section}")
    transport = section == "transport"
    nets = data.TRANSPORT if transport else data.NETWORKS
    costs = ("normalized",) if transport else data.COSTS
    parser.add_argument("--network", choices=nets)
    parser.add_argument("--cost", choices=costs)
    parser.add_argument("--ratio", choices=data.RATIOS)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--output", type=Path, help="Shared run directory, e.g. reruns/study")
    parser.add_argument("--allow-modified", action="store_true",
                        help="Use the current solver sources instead of requiring the reference checksums")
    cpus = sorted(os.sched_getaffinity(0))
    if suite:
        cpus = cpus[:32]
    parser.add_argument("--workers", type=int, default=len(cpus) if suite else 1)
    parser.add_argument("--seed", "--seeds", type=seed_list, default="0-4" if suite else "0")
    if suite:
        parser.add_argument("--include-sensitivity", action="store_true",
                            help="Append the ten non-default settings at seed 0")
        parser.add_argument("--resume", action="store_true")
    elif not transport:
        parser.add_argument("--large-only", action="store_true")
    parser.add_argument("--list", action="store_true", help="Print tasks without solving")
    options = {"comparison": ("SCORR",), "AT-ILS": ("AT-ILS",),
               "multiseed": ("SCORR", "AT-ILS"),
               "transport": ("SCORR", "AT-ILS", "Cost-only"),
               "ablation": tuple(VARIANTS),
               "sensitivity": tuple(m for m in CONFIGS if m != DEFAULT_CONFIG)}[section]
    if not suite:
        parser.add_argument("--method", "--variant", "--config", choices=options)
    args = parser.parse_args()
    if section == "sensitivity" and args.seed != [0]:
        parser.error("Appendix E uses only seed 0")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Use a positive, finite duration")
    if not 1 <= args.workers <= len(cpus):
        parser.error(f"Choose 1 to {len(cpus)} workers")
    if getattr(args, "large_only", False):
        if args.network and args.network not in LARGE:
            parser.error("Network excluded by --large-only")
        nets = LARGE
    domains = ([args.network] if args.network else nets,
               [args.cost] if args.cost else costs,
               [args.ratio] if args.ratio else data.RATIOS)
    if suite:
        if args.include_sensitivity and 0 not in args.seed:
            parser.error("Appendix E requires seed 0 in --seeds")
        stages = {
            MAIN: list(suite_plan(*domains, args.seed, [options])),
            ABL: list(suite_plan(*domains, args.seed, [(m,) for m in VARIANTS])),
        }
        if args.include_sensitivity:
            configs = [(m,) for m in CONFIGS if m != DEFAULT_CONFIG]
            stages[SENS] = list(suite_plan(*domains, [0], configs))
        if not args.list:
            run_suite(stages, args, cpus[:args.workers])
            return
        tasks = chain.from_iterable(stages.values())
    else:
        tasks = list(plan(*domains, args.seed, [args.method] if args.method else options))
    if args.list:
        for case in tasks:
            print(*case[:4], args.seconds, f"seed={case[4]}")
        return
    folder = {"comparison": MAIN, "AT-ILS": MAIN,
              "transport": TRANS, "ablation": ABL, "sensitivity": SENS}[section]
    base = output_root(args.output) if args.output else new_output(folder, section)
    out = output_root(base/folder.parent.name)
    print(f"Run directory: {base}", flush=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (base/MAIN.parent.name/"protocol.json").exists() and folder in (MAIN, ABL):
            raise ValueError("Use multiseed --resume for this run directory")
        digest = solver_digest(args.allow_modified)
        signature = out/"solver.sha256"
        if signature.exists() and signature.read_text().strip() != digest:
            raise ValueError("Solver sources changed; choose a new --output")
        previous = recover(out)
        if any(float(r["seconds"]) != args.seconds or run_key(r) in tasks for r in previous):
            raise ValueError("Duplicate tasks or different duration; choose a new --output")
        signature.write_text(digest + "\n")
        groups = defaultdict(list)
        for row in previous:
            groups[run_key(row)[:4]].append(int(row["LCC"]))
        for row, ids, events, iterations in execute(tasks, args.seconds, cpus[:args.workers], False, digest):
            commit(out, row, ids, events, iterations)
            groups[run_key(row)[:4]].append(row["LCC"])
        summarize(out, groups)


def memory_key(task):
    # SCORR and its variants share a search engine; AT-ILS uses a native controller.
    return task[0] == "AT-ILS", *task[1:4]


def estimate_gib(task, peaks):
    """Reserve for late peaks using the largest observed RSS across matching seeds."""
    method, network, cost, _, _ = task
    peak = peaks.get(memory_key(task))
    if peak is not None:
        return max(0.75, 1.25 * peak)
    if method == "AT-ILS":
        return 1.25 if network in LARGE else 0.5
    if int(data.INDEX[network, cost]["N"]) > 100_000 and cost != "unit":
        return 6.0
    return 1.25


def worker_gib(pid):
    """Count private anonymous memory only, not shared libraries or file cache."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 2**20
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return 0.0


def available_gib(active, peaks):
    """Account for live usage plus only the growth still expected from active solves."""
    cg = Path("/sys/fs/cgroup")
    limits = []
    for name in ("memory.max", "memory.high"):
        if (cg/name).exists():
            value = (cg/name).read_text().strip()
            if value != "max":
                limits.append(int(value))
    if not limits:
        return 48 - sum(estimate_gib(t, peaks) for _, t, _, _ in active)
    growth = sum(max(0, estimate_gib(t, peaks) - worker_gib(pid)) for _, t, _, pid in active)
    stats = {k: int(v) for k, v in (line.split() for line in (cg/"memory.stat").read_text().splitlines())}
    clean = max(0, stats["file"] - stats["shmem"] - stats["file_dirty"] - stats["file_writeback"])
    used = int((cg/"memory.current").read_text()) - clean
    return (0.92 * min(limits) - used) / 2**30 - growth


def collect(process):
    with process:
        output, _ = process.communicate()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args, output)
        return output


def solver_manifest():
    here = ROOT/"scorr"
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(here)}\n"
                   for p in sorted((here/"algorithm").rglob("*"), key=lambda p: (p.parent, p.name))
                   if p.is_file() and p.suffix in (".py", ".h", ".hpp", ".cpp")).encode()


def solver_digest(allow_modified):
    current = solver_manifest()
    if not allow_modified and current != (ROOT/"scorr/algorithm.sha256").read_bytes():
        raise ValueError("Solver changed; use --allow-modified for a new experiment")
    return hashlib.sha256(current).hexdigest()


def execute(tasks, seconds, cpus, suite, algorithm, peaks=None):
    """One serial queue per core. Only the parent writes shared result files."""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    pending = list(enumerate(tasks, 1))
    if peaks is None:
        peaks = {}
    failed = []
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(len(cpus)) as pool:
        # Each solve is a fresh interpreter. Pin the checked sources for the
        # entire batch, even if the working tree changes while it is running.
        snapshot = Path(tmp)
        manifest = solver_manifest()
        if hashlib.sha256(manifest).hexdigest() != algorithm:
            raise RuntimeError("Algorithm changed while preparing this batch")
        for line in manifest.decode().splitlines():
            expected, name = line.split()
            if not name.startswith("algorithm/") or ".." in Path(name).parts:
                raise ValueError(f"Invalid algorithm source path: {name}")
            target = snapshot / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / "scorr" / name, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"SCORR checksum mismatch: {name}")
        active = {}

        def submit(cpu, entry):
            i, task = entry
            cache = Path(tmp)/str(cpu)
            cache.mkdir(exist_ok=True)
            trajectory = cache/"iterations.csv"
            trajectory.unlink(missing_ok=True)
            cmd = [sys.executable, "-B", "-m", "scorr.batch", *map(str, task),
                   str(seconds), str(cpu), str(cache), str(int(suite)), str(trajectory)]
            print(f"START {i}/{len(tasks)} cpu={cpu}", *task, flush=True)
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env, cwd=ROOT)
            job = pool.submit(collect, process)
            active[job] = cpu, task, trajectory, process.pid

        idle = set(cpus)
        next_start = 0.0
        while pending or active:
            timeout = None
            if idle and pending:
                timeout = max(0, next_start - time.monotonic())
                if not timeout:
                    space = available_gib(active.values(), peaks) if suite else math.inf
                    # Backfill with lighter jobs, without indefinitely skipping a large job.
                    index = next((j for j, (i, t) in enumerate(pending[:len(cpus)])
                                  if i - pending[0][0] < len(cpus) and
                                  (not suite or estimate_gib(t, peaks) <= space)), None)
                    if index is not None:
                        cpu = min(idle)
                        idle.remove(cpu)
                        submit(cpu, pending.pop(index))
                        next_start = time.monotonic() + (2 if suite else 0)
                        continue
                    if not active:
                        raise RuntimeError("Not enough memory to start a solve; check memory before resuming")
                    timeout = 5
            if not active:
                time.sleep(timeout)
                continue
            for job in wait(active, timeout=timeout, return_when=FIRST_COMPLETED).done:
                cpu, task, trajectory, _ = active.pop(job)
                idle.add(cpu)
                try:
                    result = json.loads(job.result())
                except subprocess.CalledProcessError as exc:
                    print("FAILED", *task, exc.returncode, flush=True)
                    failed.append(task)
                    if len(failed) >= 3:
                        raise RuntimeError("Three task failures; inspect the log before resuming") from exc
                else:
                    if result[3] and result[0]["completed_ticks"]:
                        result[3] = chain(result[3], iteration_rows(trajectory, result[0]["completed_ticks"]))
                    yield result
                    trajectory.unlink(missing_ok=True)
                    print("DONE", *task, "LCC=", result[0]["LCC"], flush=True)
    if failed:
        raise RuntimeError(f"Incomplete tasks: {failed}")


def iteration_rows(path, count):
    with path.open(newline="") as stream:
        tick = 0
        for tick, record in enumerate(csv.DictReader(stream), 1):
            if int(record["tick"]) != tick:
                raise ValueError("Non-sequential iteration trace")
            yield tick, int(record["best_lcc"]), int(record["queries"])
        if tick != count:
            raise ValueError(f"Expected {count} iterations, found {tick}")


def append_csv(path, records):
    opener = gzip.open if path.suffix == ".gz" else open
    header = not path.exists() or path.stat().st_size == 0
    records = iter(records)
    first = next(records)
    with opener(path, "at", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        if header:
            writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def commit(folder, row, ids, events, iterations):
    # Roll back all files of an interrupted commit together on resume.
    case = {k: row[k] for k in KEY}
    parts = {"sets.csv.gz": [dict(case, removed=ids)]}
    if events:
        parts["curves.csv.gz"] = [dict(case, **event) for event in events]
    if iterations:
        parts["iterations.csv.gz"] = (
            dict(case, iteration=i, LCC=v, cumulative_queries=q) for i, v, q in iterations
        )
    parts["results.csv"] = [row]
    sizes = {name: (folder/name).stat().st_size if (folder/name).exists() else 0 for name in parts}
    pending = folder/".pending"
    temp = folder/".pending.tmp"
    temp.write_text(json.dumps(sizes))
    temp.replace(pending)
    for name, records in parts.items():
        append_csv(folder/name, records)
        with (folder/name).open("rb") as stream:
            os.fsync(stream.fileno())
    pending.unlink()


def recover(folder):
    pending = folder/".pending"
    if pending.exists():
        for name, size in json.loads(pending.read_text()).items():
            if name not in {"results.csv", "sets.csv.gz", "iterations.csv.gz", "curves.csv.gz"}:
                raise ValueError("Invalid pending output")
            path = folder/name
            if size:
                if path.stat().st_size < size:
                    raise RuntimeError(f"Truncated output: {path}")
                os.truncate(path, size)
            else:
                path.unlink(missing_ok=True)
        pending.unlink()
    return rows(folder/"results.csv") if (folder/"results.csv").exists() else []


def summarize(folder, groups):
    records = []
    for (method, network, cost, ratio), values in sorted(groups.items()):
        if not values:
            continue
        n = int(data.INDEX[network, cost]["N"])
        records.append(dict(method=method, network=network, cost=cost, budget_ratio=ratio,
                            runs=len(values), LCC_mean=statistics.fmean(values),
                            LCC_sd=statistics.stdev(values) if len(values)>1 else "",
                            f_mean=statistics.fmean(values)/n,
                            f_sd=statistics.stdev(values)/n if len(values)>1 else ""))
    if records:
        write(folder/".summary.tmp", records)
        (folder/".summary.tmp").replace(folder/"summary.csv")


def run_suite(stages, args, cpus):
    args.digest = solver_digest(args.allow_modified)
    folders = {}
    base = output_root(args.output or os.environ.get("SCORR_OUT", ROOT/"reruns/multiseed"))
    print(f"Run directory: {base}", flush=True)
    for root in stages:
        folders[root] = output_root(base/root.parent.name)
    # Keep workers, cached binaries and per-case scratch data out of results/.
    from contextlib import ExitStack
    with ExitStack() as locks:
        for folder in folders.values():
            lock = locks.enter_context((folder/".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(stages, args, cpus, folders)


def run_key(row):
    return row["method"], row["network"], row["cost"], row["budget_ratio"], int(row["seed"])


def run_locked(stages, args, cpus, folders):
    baseline = BASE / "AT-ILS"
    sources = [baseline/"search.py", baseline/"timing.py", *sorted((baseline/"benchmark").glob("*"))]
    protocol = dict(seconds=args.seconds, seeds=args.seed, sensitivity_seeds=[0] if SENS in stages else [],
                    comparison=len(stages[MAIN]), ablation=len(stages[ABL]),
                    sensitivity=len(stages.get(SENS, [])),
                    sensitivity_configs={m: list(v) for m, v in CONFIGS.items()
                                         if SENS in stages and m != DEFAULT_CONFIG},
                    cases=hashlib.sha256(json.dumps([stages[MAIN], stages[ABL]]).encode()).hexdigest(),
                    at_ils={str(p.relative_to(baseline)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sources if p.is_file()},
                    algorithm=args.digest)
    manifest = folders[MAIN]/"protocol.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != protocol:
            raise ValueError("Existing suite: use --resume with identical settings or new SCORR_OUT")
    else:
        if any((folder/"results.csv").exists() for folder in folders.values()):
            raise ValueError("Existing results without protocol; use a new SCORR_OUT")
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    done, initial, peaks = set(), {}, {}
    groups = {root: defaultdict(list) for root in folders}
    expected = {root: set(tasks) for root, tasks in stages.items()}
    total = sum(map(len, stages.values()))
    if len(set.union(*expected.values())) != total:
        raise RuntimeError("Duplicate task in multiseed plan")

    def register(root, row):
        key = run_key(row)
        if key not in expected[root] or key in done or float(row["seconds"]) != args.seconds:
            raise RuntimeError(f"Unexpected or duplicate run: {key}")
        if key[0] != "I":
            digest = row["initial_sequence_sha256"]
            if initial.setdefault(key[1:], digest) != digest:
                raise RuntimeError(f"Matched initial sets differ: {key}")
        done.add(key)
        bucket = memory_key(key)
        peaks[bucket] = max(peaks.get(bucket, 0), float(row["peak_process_rss_MiB"]) / 1024)
        groups[root][key[:4]].append(int(row["LCC"]))
        if SENS in groups and key[0] == "SCORR" and key[-1] == 0:
            groups[SENS][(DEFAULT_CONFIG, *key[1:4])].append(int(row["LCC"]))

    for root, folder in folders.items():
        for row in recover(folder):
            register(root, row)
    for root, folder in folders.items():
        summarize(folder, groups[root])
    print(f"Multiseed: completed={len(done)}/{total}, workers={len(cpus)}, "
          f"seconds={args.seconds}, pid={os.getpid()}", flush=True)
    for root, tasks in stages.items():
        remaining = [t for t in tasks if t not in done]
        name = root.parent.name
        print(f"STAGE {name}: remaining={len(remaining)}/{len(tasks)}", flush=True)
        if remaining:
            for row, ids, events, iterations in execute(remaining, args.seconds, cpus, True,
                                                        protocol["algorithm"], peaks):
                register(root, row)
                commit(folders[root], row, ids, events, iterations)
                summarize(folders[root], groups[root])
                print(f"COMMITTED {len(done)}/{total}", flush=True)
        saved = recover(folders[root])
        if (len(saved) != len(tasks) or {run_key(r) for r in saved} != expected[root]
                or not expected[root] <= done or any(float(r["seconds"]) != args.seconds for r in saved)):
            raise RuntimeError(f"Incomplete or inconsistent stage: {name}")
        print(f"VERIFIED {name}: {len(saved)} runs", flush=True)
        if root == MAIN and SENS in groups:
            summarize(folders[SENS], groups[SENS])
    print(f"COMPLETE {len(done)} runs", flush=True)


def solve(method, network, cost, ratio, seed, seconds, cpu, tmp, suite, trajectory_file=None):
    os.sched_setaffinity(0, {cpu})
    import networkx as nx
    from scorr.algorithm import solve as scorr_solve

    started = time.monotonic()
    transport = network in data.TRANSPORT
    edges, weights, limit = data.load(network, cost, ratio)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(weights)))
    graph.add_edges_from((int(u), int(v)) for u, v in edges)
    cost_key = "passengers" if transport else cost
    common = dict(method=method, network=network, cost=cost_key, budget_ratio=ratio,
                  seed=seed, seconds=seconds, N=len(weights))
    events, iterations = [], []
    meta = dict(initial_count="", initial_best_LCC="", initial_sequence_sha256="",
                elapsed_s="", time_to_best_s="", completed_ticks="", termination="deterministic")
    if method == "Cost-only":
        from baseline.sequences import prefix
        raw = data.costs(network, cost_key)
        ids = prefix(sorted(range(len(raw)), key=lambda i: (raw[i], i)),
                     raw, data.budget(network, cost_key, ratio))
        result = None
    else:
        # Fig. 6 uses only the four large networks. Save improvements and sets for every solve.
        trajectory = network in LARGE and ratio == "0.10" and method in ("SCORR", "I", "A")
        kwargs = dict(seconds=seconds, seed=seed, network=network, build_dir=tmp,
                      summary_only=not trajectory)
        with TemporaryDirectory(dir=tmp) as work:
            work = Path(work)
            kwargs["output"] = work/"solver"
            if method == "AT-ILS":
                sys.path.insert(0, str(BASE/"AT-ILS"))
                import search
                result = search.at_ils(graph, weights, limit, edges, cost, ratio,
                                       work, Path(tmp), **kwargs)
            elif method in CONFIGS:
                beta, gamma, alpha = CONFIGS[method]
                result = scorr_solve(graph, weights, limit, beta=beta, gamma=gamma,
                                     alpha_max=alpha, **kwargs)
            else:
                variant = "F" if method == "SCORR" else method
                result = scorr_solve(graph, weights, limit, variant=variant, **kwargs)
            events = json.loads((work/"solver/improvements.json").read_text())
            ids = result["removed_nodes"]
            init = result["initialization"]
            meta.update(initial_count=init.get("completed_labels", 0),
                        initial_best_LCC=result["initial_best_lcc"],
                        initial_sequence_sha256=result["initial_sequence_sha256"],
                        elapsed_s=result["dismantling_time"], time_to_best_s=result["time_to_best_s"],
                        completed_ticks=result["completed_ticks"] if method != "AT-ILS" else "",
                        termination=result["termination"])
            if suite and (meta["initial_count"] != 128 or init.get("guided") != (method != "I")):
                raise RuntimeError("Incomplete or incorrect initialization")
            if trajectory:
                iterations = [[0, meta["initial_best_LCC"], meta["initial_count"]]]
                path = work/"solver/iterations.csv"
                if meta["completed_ticks"]:
                    if trajectory_file is None:
                        iterations.extend(iteration_rows(path, meta["completed_ticks"]))
                    else:
                        path.replace(trajectory_file)
    lcc, spent = data.evaluate(network, cost_key, ratio, ids)
    if result is not None:
        if lcc != result["LCC"] or result["termination"] == "actual_process_RSS_16GiB":
            raise RuntimeError("Failed final LCC or memory check")
        if events and (events[-1]["LCC"] != lcc or events[-1]["time_s"] > seconds):
            raise RuntimeError("Inconsistent improvement trajectory")
    rss = max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    row = dict(common, LCC=lcc, LCC_over_N=lcc/len(weights), actual_cost=spent,
               budget=data.budget(network, cost_key, ratio), removal_count=len(ids), **meta,
               cpu=cpu, peak_process_rss_MiB=rss/1024, wall_s=time.monotonic()-started)
    return row, " ".join(map(str, ids)), events, iterations


if __name__ == "__main__":
    if sys.argv[1] == "multiseed":
        sys.argv.pop(1)
        run("multiseed")
    else:
        m, n, c, b, seed, seconds, cpu, tmp, suite, *files = sys.argv[1:]
        import scorr

        snapshot = Path(tmp).parent
        if not (snapshot / "algorithm/__init__.py").is_file():
            raise RuntimeError("Missing batch algorithm snapshot")
        scorr.__path__.insert(0, str(snapshot))
        print(json.dumps(solve(m, n, c, b, int(seed), float(seconds), int(cpu), tmp, int(suite), *files)))
