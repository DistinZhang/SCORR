"""Multiscale structural deletion proposals on the residual graph."""

import math
from collections import OrderedDict
from dataclasses import dataclass


def removal_ratios(maximum):
    if maximum not in (0.1, 0.2, 0.3, 0.4, 0.5):
        raise ValueError("maximum removal ratio must be .1, .2, .3, .4 or .5")
    return tuple(r for r in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5) if r <= maximum)


@dataclass(frozen=True)
class DirectionConfig:
    split_weight: float = 1.0
    auxiliary_weight: float = 1.0

    def __post_init__(self):
        for value in (self.split_weight, self.auxiliary_weight):
            if not math.isfinite(value) or value < 0:
                raise ValueError("direction weights must be finite and nonnegative")


def structural_score(mass, split, residual_degree, maximum, node_count, config):
    """Pre-cost score. The search applies the fixed node-cost division once."""
    if maximum < 1 or node_count < 1:
        raise ValueError("direction scores require a nonempty residual graph")
    return (
        mass / maximum
        + config.split_weight * split / maximum
        + config.auxiliary_weight * (residual_degree + int(split > 0)) / node_count
    )


def round_half_up(value: float) -> int:
    if value < 0:
        raise ValueError("round_half_up expects a non-negative value")
    return math.floor(value + 0.5)


def exchange_sizes(k: int, n: int, ratios: tuple[float, ...]) -> tuple[int, ...]:
    if not 0 <= k <= n:
        raise ValueError("K must lie in [0,N]")
    if k == 0 or k == n:
        return ()
    capacity = min(k, n - k)
    values: list[int] = []
    for ratio in ratios:
        size = min(capacity, max(1, round_half_up(float(ratio) * k)))
        if size not in values:
            values.append(size)
    return tuple(values)


def split_summary(data, current):
    """One integer low-link pass on an already-queried parent; no exact oracle."""
    removed = {data.index[node] for node in current}
    n = data.n
    labels = [-1] * n
    sizes = []
    discovery = [-1] * n
    low = [0] * n
    parent = [-1] * n
    subtree = [1] * n
    sep_sum = [0] * n
    sep_max = [0] * n
    clock = 0
    for start in range(n):
        if start in removed or discovery[start] >= 0:
            continue
        comp = len(sizes)
        size = 1
        labels[start] = comp
        discovery[start] = low[start] = clock
        clock += 1
        stack = [(start, iter(data.adj[start]))]
        while stack:
            node, neighbors = stack[-1]
            neighbor = next(neighbors, None)
            if neighbor is not None:
                if neighbor in removed:
                    continue
                if discovery[neighbor] < 0:
                    parent[neighbor] = node
                    labels[neighbor] = comp
                    discovery[neighbor] = low[neighbor] = clock
                    clock += 1
                    size += 1
                    stack.append((neighbor, iter(data.adj[neighbor])))
                elif neighbor != parent[node]:
                    low[node] = min(low[node], discovery[neighbor])
            else:
                stack.pop()
                previous = parent[node]
                if previous >= 0:
                    subtree[previous] += subtree[node]
                    low[previous] = min(low[previous], low[node])
                    if low[node] >= discovery[previous]:
                        sep_sum[previous] += subtree[node]
                        sep_max[previous] = max(sep_max[previous], subtree[node])
        sizes.append(size)
    largest_piece = [0] * n
    for node in range(n):
        if labels[node] >= 0:
            largest_piece[node] = max(sep_max[node], sizes[labels[node]] - 1 - sep_sum[node])
    return {"labels": labels, "sizes": sizes, "largest_piece": largest_piece}


def direction_scores(data, current, config):
    state = tuple(current)
    cache = getattr(data, "_trace_direction_cache", None)
    if cache is None:
        cache = data._trace_direction_cache = OrderedDict()
    key = (config, state)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    removed = set(state)
    summary = split_summary(data, state)
    sizes = summary["sizes"]
    maximum = max(sizes, default=0)
    incoming = {}
    for u in data.nodes:
        if u in removed:
            continue
        index = data.index[u]
        mass = int(sizes[int(summary["labels"][index])])
        split = mass - 1 - int(summary["largest_piece"][index])
        degree = sum(data.nodes[int(i)] not in removed for i in data.adj[index])
        incoming[u] = structural_score(mass, split, degree, maximum, data.n, config)
    # The selected exact-search path requests only incoming scores.
    # Its restoration choices use the exact component evaluator instead.
    # Recomputing an evicted ranking is deterministic and consumes no RNG draws.
    capacity = max(1, min(64, (32 * 1024**2) // (96 * data.n)))
    if len(cache) >= capacity:
        cache.popitem(last=False)
    cache[key] = incoming
    return incoming


def weighted_sample(rng, pool, scores, count):
    """Sequential score-proportional draws, removing each selected node."""
    available = list(pool)
    if not 0 <= count <= len(available):
        raise ValueError("invalid sample size")
    selected = []
    for _ in range(count):
        weights = [float(scores[u]) for u in available]
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("sampling scores must be finite and nonnegative")
        u = (
            rng.choices(available, weights=weights, k=1)[0]
            if any(weights)
            else rng.choice(available)
        )
        selected.append(u)
        available.remove(u)
    return tuple(sorted(selected))


def choose_nodes(rng, ranked, scores, count, group_size, mode):
    if not 0 <= count <= len(ranked):
        raise ValueError("not enough eligible nodes")
    if mode == 0:
        return tuple(ranked[:count])
    if mode in (1, 2):
        shortlist = ranked[: min(len(ranked), 2 * group_size)]
        return weighted_sample(rng, shortlist, scores, count)
    if mode == 3:
        return tuple(rng.sample(list(ranked), count))
    raise ValueError("invalid selection mode")


def covering_incoming(data, summary, ranked, scores, count, threshold, rng, mode):
    required = [i for i, size in enumerate(summary["sizes"]) if size >= threshold]
    if len(required) > count:
        return None
    selected = []
    for component in required:
        local = [u for u in ranked if int(summary["labels"][data.index[u]]) == component]
        selected.extend(choose_nodes(rng, local, scores, 1, count, mode))
    chosen = set(selected)
    remaining = [u for u in ranked if u not in chosen]
    selected.extend(choose_nodes(rng, remaining, scores, count - len(selected), count, mode))
    return tuple(sorted(selected))
