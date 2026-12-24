"""Use the shared online initializer and hand off to the native AT-ILS controller."""

import subprocess
from pathlib import Path

import numpy as np
import timing

import data
from scorr.algorithm import solve


def at_ils(graph, costs, budget, edges, cost, ratio, work, tmp, **kwargs):
    network = kwargs["network"]
    transport = network in data.TRANSPORT
    kind = "transport" if transport else "benchmark"
    binary = tmp / kind
    if not binary.exists():
        src = Path(__file__).resolve().parent / kind / "adapter.cpp"
        subprocess.run(["g++", "-std=c++20", "-O3", src, "-o", binary], check=True)
    timing.clock_probe(binary)
    instance = work / "instance.txt"
    k = int(budget) if cost == "unit" else -1
    cap = k if k >= 0 else budget
    if transport:
        raw = data.costs(network, "passengers")
        cap = int(data.budget(network, "passengers", ratio))
    with instance.open("w") as f:
        print(len(costs), len(edges), k, cap, file=f)
        print(" ".join(map(str, map(int, raw) if transport else costs)), file=f)
        np.savetxt(f, edges, fmt="%d")
    controller = timing.Controller(binary, instance, work, kwargs["seed"])
    result = solve(graph, costs, budget, baseline=controller, **kwargs)
    if not result["detail"].get("native_search_started"):
        raise RuntimeError("AT-ILS: insufficient time for the live 128-state initialization")
    return result
