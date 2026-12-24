"""Shared, hash-checked inputs for the SCORR paper (zero-based node IDs)."""
import csv
import hashlib
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
with (HERE / "index.csv").open(newline="") as fp:
    INDEX = {(row["network"], row["cost"]): row for row in csv.DictReader(fp)}
NETWORKS = tuple(n for n, c in INDEX if c == "unit")
TRANSPORT = tuple(n for n, c in INDEX if c == "passengers")
COSTS = ("unit", "random_uniform", "degree_original_normalized")
RATIOS = ("0.05", "0.10")
MAPS = {
    "london": ("ons_london_boroughs_2023.geojson",
               "b6716137f42f71b6ceb229beb2a0dc3d24a5cdce6d946a844e2f1c60bbd37fe2"),
    "airport": ("ne_110m_admin_0_countries.geojson",
                "6866c877d39cba9c357620878839b336d569f8c662d3cfab4cb1dbe2d39c977f"),
}


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def basemap(network):
    filename, expected = MAPS[network]
    path = HERE / "transport/maps" / filename
    check(path, expected)
    return path


@lru_cache(maxsize=4)
def topology(network):
    transport = network in TRANSPORT
    row = INDEX[network, "passengers" if transport else "unit"]
    path = (HERE / "transport" if transport else HERE) / "networks" / f"{network}.npz"
    check(path, row["topology_sha256"])
    with np.load(path, allow_pickle=False) as z:
        n, edges = int(z["n"]), z["edges"]
    if n != int(row["N"]) or edges.shape != (int(row["M"]), 2):
        raise ValueError(f"Topology size mismatch: {network}")
    edges.flags.writeable = False
    return n, edges


@lru_cache(maxsize=12)
def costs(network, cost):
    row = INDEX[network, cost]
    n = int(row["N"])
    if cost == "unit":
        weights = np.ones(n)
    else:
        root = HERE / "transport" if network in TRANSPORT else HERE
        path = root / "costs" / cost / f"{network}.npy"
        check(path, row["costs_sha256"])
        weights = np.load(path, allow_pickle=False)
    if weights.shape != (n,) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError(f"Invalid costs: {network}, {cost}")
    weights.flags.writeable = False
    return weights


@lru_cache(maxsize=32)
def budget(network, cost, ratio):
    if str(ratio) not in RATIOS and ratio != 0.1:
        raise ValueError("Use 0.05 or 0.10")
    w = costs(network, cost)
    if cost in ("passengers", "unit"):
        return float(Decimal(str(ratio)) * int(w.sum()))
    return float(ratio) * math.fsum(w)


def load(network, cost, ratio):
    return topology(network)[1], costs(network, cost), budget(network, cost, ratio)


def evaluate(network, cost, ratio, removed):
    edges, w, limit = load(network, cost, ratio)
    ids = np.asarray(removed)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("Expected integer node IDs")
    ids = ids.astype(np.int64, copy=False)
    if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= len(w))):
        raise ValueError("Duplicate or invalid node IDs")
    spent = math.fsum(w[ids])
    if spent > limit + (0 if cost in ("passengers", "unit") else 1e-8):
        raise ValueError(f"Budget exceeded: {network} {cost} {spent} > {limit}")
    alive = np.ones(len(w), dtype=bool)
    alive[ids] = False
    u, v = edges.T
    keep = alive[u] & alive[v]
    graph = coo_matrix((np.ones(keep.sum(), np.uint8), (u[keep], v[keep])), shape=(len(w), len(w)))
    labels = connected_components(graph, directed=False)[1]
    return int(np.bincount(labels[alive]).max(initial=0)), spent


def verify():
    assert len(NETWORKS) == 24 and set(TRANSPORT) == {"london", "airport"}
    assert len(INDEX) == 76
    for n in NETWORKS + TRANSPORT:
        count, edges = topology(n)
        assert edges.dtype.kind in "iu" and edges.min() >= 0 and edges.max() < count
        assert np.all(edges[:, 0] != edges[:, 1])
        assert len(np.unique(np.sort(edges, axis=1), axis=0)) == len(edges)
        if n in NETWORKS:
            degree = np.bincount(edges.ravel(), minlength=count)
            assert np.allclose(costs(n, COSTS[2]), degree / degree.max(), rtol=0, atol=1e-15)
            assert np.all((costs(n, COSTS[1]) > 0) & (costs(n, COSTS[1]) < 1))
        else:
            basemap(n)
            raw = costs(n, "passengers")
            assert np.array_equal(raw, raw.astype(int)) and np.all(raw > 0)
            assert np.array_equal(costs(n, "normalized"), raw / raw.max())
            for folder in ("coordinates", "nodes"):
                with (HERE / "transport" / folder / f"{n}.csv").open() as fp:
                    rows = list(csv.DictReader(fp))
                assert [int(r["node"]) for r in rows] == list(range(count))
                assert np.array_equal([float(r["raw_cost"]) for r in rows], raw)
    print("Inputs verified: 24 benchmarks, 3 cost models, 2 transport networks")
