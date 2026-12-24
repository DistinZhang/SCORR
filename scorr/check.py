"""Read-only source verification and fixed-round search regression tests."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

import data

HERE = Path(__file__).resolve().parent

# Hash of ordered (LCC, deletion set or exchange, parent index) records, without time.
EXPECTED = {
    ("unit", "F"): "4a4f644b305cce87d4c37bcb794dbbd235b615bf9dd7bfa726173fc65d89bb78",
    ("unit", "C"): "17e20141fd40195d99aa730ec30a5d1145bdf124ac889e2895bbec0a26285486",
    (
        "degree_original_normalized",
        "F",
    ): "ba82fbca4b9b2ce7d8640d85688fc67311e3a81fd4496b51a962017abdd179b1",
    ("random_uniform", "F"): "5d5f7db4dc232e24aaf07427967e7df555bfcb5793ebbf8d28692a43d0548efc",
    ("random_uniform", "I"): "c143fa906e4bebba23c305cc9acd3a09f7079592520bf5efaf4deeb317d0872f",
    ("random_uniform", "A"): "149bc9b3fb79480682c6d0b929af83ef65219bd3782d9a335e64b5cf8322e17d",
    ("random_uniform", "B"): "b4a1a4433961dfaba8f1de140c5dba18963335cf5abe20740b36440786979780",
    ("random_uniform", "C"): "1cfd1e2c0fb0052b2c654385b00e6f6261ea502daec5dc300950e36936832e45",
    ("random_uniform", "D"): "7637690300b32784c947539f00384fb802eb283cdb3f5bc3d1d181d4f4080658",
}


def verify_sources():
    entries = (HERE / "algorithm.sha256").read_text().splitlines()
    for entry in entries:
        expected, name = entry.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SCORR checksum mismatch: {name}")
    print(f"SCORR: {len(entries)} source files verified", flush=True)


def check_history():
    """Exercise exact identity, deadline ties and the packed large-batch path."""
    from .algorithm.audit import _best_completed
    from .algorithm.budget import CostBudget
    from .algorithm.history import History
    from .algorithm.state import Factory

    nodes = range(8)
    factory = Factory(nodes, CostBudget(dict.fromkeys(nodes, 1.), 2), force_collision=True)
    history = History([[1, 7, False, (1, 2), -1], [2, 6, False, (1, 3), -1]], factory)
    p, q = history.bases
    a = factory.exchange(p, (4,), (2,))
    b = factory.exchange(p, (0,), (2,))
    history.record([a], [5], 3)
    history.record([b], [5], 4)
    duplicate = factory.exchange(q, (4,), (3,))
    assert history.lookup(duplicate) and duplicate.query_id == a.query_id
    assert history.lookup(factory.exchange(p, (3,), (2,)))
    assert not history.lookup(factory.exchange(p, (5,), (2,)))
    assert len(history) == 4 and history.count_through(3) == 3
    for ns, lex, expected in ((3, True, (1, 4)), (4, True, (0, 1)), (4, False, (1, 4))):
        winner, count = _best_completed(history, ns / 1e9, lex)
        assert tuple(winner[3]) == expected and count == ns

    nodes = range(1024)
    factory = Factory(nodes, CostBudget(dict.fromkeys(nodes, 1.), 512))
    base = tuple(range(512))
    history = History([[1, 512, False, base, -1]], factory)
    p = factory.base(base)
    incoming = tuple(range(512, 768))
    batch = [factory.exchange(p, incoming, tuple(range(i, i + 256))) for i in range(160)]
    history.record(batch, range(160), 2)
    assert isinstance(history.groups[0].nodes, bytes)
    assert all(history.lookup(s) for s in batch)
    history.finish()
    for i, row in enumerate(history):
        assert tuple(row[3]) == (base if i == 0 else tuple(batch[i - 1]))
    print("PASS: exact deduplication, deadline ties and compressed exchange replay")


def regression():
    from .algorithm import solve

    verify_sources()
    check_history()
    network, ratio = "arenas-meta", "0.10"
    with TemporaryDirectory() as cache:
        for (cost, variant), expected in EXPECTED.items():
            edges, weights, budget = data.load(network, cost, ratio)
            graph = nx.Graph()
            graph.add_nodes_from(range(len(weights)))
            graph.add_edges_from((int(u), int(v)) for u, v in edges)
            result = solve(
                graph,
                weights,
                budget,
                seconds=60,
                seed=0,
                variant=variant,
                max_rounds=48,
                build_dir=cache,
            )
            if result["completed_ticks"] != 48 or result["query_sequence_sha256"] != expected:
                raise AssertionError(f"Query sequence changed: {cost}, {variant}")
            lcc, _ = data.evaluate(network, cost, ratio, result["removed_nodes"])
            if lcc != result["LCC"]:
                raise AssertionError(f"LCC mismatch: {cost}, {variant}")
            print(f"{cost} {variant}: 48 rounds, LCC={lcc}", flush=True)
    print(f"PASS: {len(EXPECTED)} fixed-round search traces")


if __name__ == "__main__":
    regression()
