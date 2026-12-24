"""Exact state identity with compact exchange journals and demand materialization."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from functools import total_ordering

STATS = {}


def reset_stats():
    STATS.clear()
    STATS.update(
        created=0,
        materializations=0,
        exact_hash_comparisons=0,
        lex_comparisons=0,
        materialization_cache_hits=0,
        materialization_cache_peak_bytes=0,
        elite_candidates=0,
        elite_rejected_by_value=0,
        elite_rejected_by_order=0,
    )


def update_elites(elites, changed, limit=16):
    """Exact top-k under the exact (LCC, sorted nodes) order.

    Changed labels are new, distinct states, as enforced by record(). Only
    competitive labels enter the bounded sorted list. No approximate tie key.
    """
    selected = list(elites)
    keys = [(s.value, s) for s in selected]
    for state in changed:
        STATS["elite_candidates"] += 1
        value = state.value
        if len(selected) == limit and value > keys[-1][0]:
            STATS["elite_rejected_by_value"] += 1
            continue
        key = (value, state)
        if len(selected) == limit and not key < keys[-1]:
            STATS["elite_rejected_by_order"] += 1
            continue
        at = bisect_left(keys, key)
        keys.insert(at, key)
        selected.insert(at, state)
        if len(selected) > limit:
            keys.pop()
            selected.pop()
    return selected


@total_ordering
class State:
    __slots__ = (
        "canonical",
        "factory",
        "fingerprint",
        "incoming",
        "n",
        "outgoing",
        "parent",
        "query_id",
        "value",
        "total_cost",
    )

    def __init__(self, factory, *, base=None, parent=None, incoming=(), outgoing=()):
        self.factory = factory
        self.parent = parent
        self.incoming = incoming
        self.outgoing = outgoing
        self.query_id = self.value = None
        self.canonical = base
        if parent is None:
            self.n = len(base)
            self.fingerprint = 0
            for u in base:
                self.fingerprint ^= factory.tokens[u]
        else:
            self.n = len(parent) + len(incoming) - len(outgoing)
            self.fingerprint = parent.fingerprint
            for u in incoming:
                self.fingerprint ^= factory.tokens[u]
            for u in outgoing:
                self.fingerprint ^= factory.tokens[u]
        self.total_cost = (
            float(self.n)
            if factory.unit
            else (
                sum(factory.costs[u] for u in base)
                if parent is None
                else parent.total_cost
                + sum(factory.costs[u] for u in incoming)
                - sum(factory.costs[u] for u in outgoing)
            )
        )
        STATS["created"] += 1

    def materialize(self, cache=False):
        if self.canonical is not None:
            return self.canonical
        value = self.factory.cached(self)
        if value is not None:
            if cache:
                self.canonical = value
                self.factory.uncache(self)
            return value
        STATS["materializations"] += 1
        nodes = (set(self.parent.materialize()) - set(self.outgoing)) | set(self.incoming)
        value = tuple(sorted(nodes))
        if cache:
            self.canonical = value
        else:
            self.factory.remember(self, value)
        return value

    def __iter__(self):
        return iter(self.materialize())

    def __len__(self):
        return self.n

    def __hash__(self):
        return hash(self.fingerprint)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, State):
            return NotImplemented
        if self.n != other.n or self.fingerprint != other.fingerprint:
            return False
        STATS["exact_hash_comparisons"] += 1
        if self.parent is other.parent and self.parent is not None:
            return self.incoming == other.incoming and self.outgoing == other.outgoing
        return self.materialize() == other.materialize()

    def __lt__(self, other):
        if not isinstance(other, State):
            return NotImplemented
        STATS["lex_comparisons"] += 1
        if self is other:
            return False
        if self.parent is other.parent and self.parent is not None and self.n == other.n:
            # The minimum element of the symmetric difference determines
            # lexicographic order for sorted equal-cardinality node sets.
            sa = set(self.incoming) ^ set(self.outgoing)
            sb = set(other.incoming) ^ set(other.outgoing)
            delta = sa ^ sb
            if not delta:
                return False
            u = min(delta)
            a_has = (u in self.incoming) or (u in other.outgoing and u not in self.outgoing)
            return a_has
        return self.materialize() < other.materialize()


class Factory:
    def __init__(self, nodes, constraint, force_collision=False):
        # Deterministic node tags do not consume the search RNG. Collisions are
        # always resolved by exact node equality, including forced collisions.
        import hashlib

        self.costs = constraint.costs
        self.budget = constraint.budget
        self.unit = constraint._unit_cost
        self.universe = frozenset(nodes)
        self.tokens = {
            u: (
                0
                if force_collision
                else int.from_bytes(
                    hashlib.blake2b(str(u).encode(), digest_size=16).digest(), "little"
                )
            )
            for u in nodes
        }
        self.bases = {}
        self.last_parent = self.last_incoming = None
        # Temporary expansions stay bounded. Selected parents/elites retain
        # their existing canonical cache. The unit-cost path needs no extra cache.
        self.materialized = OrderedDict()
        self.cached_bytes = 0
        self.cache_limit = 64 * 1024**2 if not self.unit else 0

    def cached(self, state):
        row = self.materialized.get(id(state))
        if row is None:
            return None
        assert row[0] is state
        self.materialized.move_to_end(id(state))
        STATS["materialization_cache_hits"] += 1
        return row[1]

    def uncache(self, state):
        row = self.materialized.pop(id(state), None)
        if row is not None:
            self.cached_bytes -= row[2]

    def remember(self, state, value):
        size = value.__sizeof__() + 96
        if size > self.cache_limit:
            return
        self.uncache(state)
        while self.materialized and self.cached_bytes + size > self.cache_limit:
            _, row = self.materialized.popitem(last=False)
            self.cached_bytes -= row[2]
        self.materialized[id(state)] = (state, value, size)
        self.cached_bytes += size
        STATS["materialization_cache_peak_bytes"] = max(
            STATS["materialization_cache_peak_bytes"], self.cached_bytes
        )

    def base(self, nodes):
        nodes = tuple(nodes)
        if nodes not in self.bases:
            self.bases[nodes] = State(self, base=nodes)
        return self.bases[nodes]

    def exchange(self, parent, incoming, outgoing):
        assert isinstance(parent, State)
        parent.materialize(cache=True)
        if self.last_parent is not parent or self.last_incoming is not incoming:
            self.last_parent = parent
            self.last_incoming = incoming
            self.parent_set = set(parent.canonical)
            inc = set(incoming)
            if len(inc) != len(incoming) or inc & self.parent_set or not inc <= self.universe:
                raise ValueError("illegal compact incoming")
        out = set(outgoing)
        if len(out) != len(outgoing) or not out <= self.parent_set:
            raise ValueError("illegal compact exchange")
        if self.unit:
            if len(out) != len(incoming):
                raise ValueError("unit cost requires equal exchange sizes")
        elif parent.total_cost + sum(self.costs[u] for u in incoming) - sum(
            self.costs[u] for u in outgoing
        ) > self.budget + 1e-10 * max(1.0, self.budget):
            raise ValueError("cost-infeasible compact exchange")
        return State(self, parent=parent, incoming=incoming, outgoing=outgoing)


def state_payload(state):
    if getattr(state, "parent", None) is not None:
        return {
            "parent_index": state.parent.query_id,
            "incoming": state.incoming,
            "outgoing": state.outgoing,
        }
    return {"full_nodes": list(state)}


reset_stats()
