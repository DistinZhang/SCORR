"""Lossless, in-memory storage for completed queries and round diagnostics."""

import hashlib
import json
import struct
import zlib
from array import array
from functools import lru_cache


class Rounds:
    fields = ("tick", "elapsed_s", "best_lcc", "queries", "prefix_checks", "fragmentations")
    record = struct.Struct("=QdQQQQ")

    def __init__(self, save):
        self.count = 0
        self.rows = bytearray() if save else None
        self.tail = hashlib.sha256(b"["), None

    def start(self, family):
        # The most recent proposal may still be incomplete when the clock expires.
        digest, pending = self.tail
        if pending is not None:
            digest = digest.copy()
            digest.update(self._encode(pending) + b",")
        self.tail = digest, family

    @staticmethod
    def _encode(family):
        return json.dumps(family, sort_keys=True, separators=(",", ":")).encode()

    def hexdigest(self):
        digest, pending = self.tail
        digest = digest.copy()
        if pending is not None:
            digest.update(self._encode(pending))
        digest.update(b"]")
        return digest.hexdigest()

    def append(self, *values):
        if self.rows is not None:
            self.rows.extend(self.record.pack(self.count + 1, *values))
        self.count += 1

    def __iter__(self):
        for row in self.record.iter_unpack(self.rows):
            yield dict(zip(self.fields, row))


class Exchange:
    """A read-only view used for exact collision checks and post-clock audits."""

    __slots__ = ("parent", "incoming", "outgoing", "total_cost")

    def __init__(self, group, outgoing, cost):
        self.parent = group.parent
        self.incoming = group.incoming
        self.outgoing = outgoing
        self.total_cost = cost

    def __len__(self):
        return len(self.parent) + len(self.incoming) - len(self.outgoing)

    def __iter__(self):
        return iter(sorted((set(self.parent) - set(self.outgoing)) | set(self.incoming)))


class Group:
    __slots__ = ("parent", "incoming", "completed", "nodes")

    def __init__(self, state, completed):
        self.parent = state.parent
        self.incoming = state.incoming
        self.completed = completed
        self.nodes = bytearray()


@lru_cache(maxsize=128)
def _nodes(width, count):
    return struct.Struct(f"={count}{width}")


class History:
    """Keep parent states only; store other exchanges in packed evaluation batches.

    Search uses a chained index of integer row IDs. A tag match is never enough:
    compare the actual exchange for a common parent, or the two complete sets.
    The value column is appended last so SIGALRM cannot expose a partial row.
    """

    def __init__(self, initial, factory):
        self.initial = initial
        self.bases = {}
        for i, (_, value, _, nodes, _) in enumerate(initial):
            state = factory.base(nodes)
            state.query_id, state.value = i, value
            self.bases[state] = i
        n = len(factory.tokens)
        self.width = "B" if n <= 256 else "H" if n <= 65536 else "I"
        self.groups = []
        self.group_ids = array("I")
        self.offsets = array("I")
        self.costs = array("d")
        self.values = array("I")
        self.tags = array("I")
        self.links = array("I")
        self.heads = array("I", [0]) * (1 << (22 if n <= 10000 else 19))
        self.mask = len(self.heads) - 1
        self.cached = (None, None)

    def __len__(self):
        return len(self.initial) + len(self.values)

    def _outgoing(self, group, i):
        nodes = group.nodes
        if isinstance(nodes, bytes):
            if self.cached[0] is not group:
                self.cached = group, zlib.decompress(nodes)
            nodes = self.cached[1]
        pos = self.offsets[i]
        count = struct.unpack_from("=I", nodes, pos)[0]
        return _nodes(self.width, count).unpack_from(nodes, pos + 4)

    def lookup(self, state):
        key = state.fingerprint
        link = self.heads[key & self.mask]
        tag = key >> 64 & 0xFFFFFFFF
        while link:
            i = link - 1
            if self.tags[i] == tag:
                group = self.groups[self.group_ids[i]]
                out = self._outgoing(group, i)
                if group.parent is state.parent:
                    equal = group.incoming == state.incoming and out == state.outgoing
                else:
                    equal = tuple(Exchange(group, out, self.costs[i])) == state.materialize()
                if equal:
                    state.query_id, state.value = len(self.initial) + i, self.values[i]
                    return True
            link = self.links[i]
        base = self.bases.get(state)
        if base is not None:
            state.query_id, state.value = base, self.initial[base][1]
            return True
        return False

    def record(self, candidates, values, completed):
        group = None
        changed = []
        for state, value in zip(candidates, values, strict=True):
            if self.lookup(state):
                if state.value != value:
                    raise RuntimeError("Inconsistent LCC for identical deletion sets")
                continue
            if group is None:
                group = Group(state, completed)
                self.groups.append(group)
            assert group.parent is state.parent and group.incoming == state.incoming
            state.query_id, state.value = len(self), int(value)
            self.group_ids.append(len(self.groups) - 1)
            self.offsets.append(len(group.nodes))
            self.costs.append(state.total_cost)
            group.nodes.extend(struct.pack("=I", len(state.outgoing)))
            group.nodes.extend(_nodes(self.width, len(state.outgoing)).pack(*state.outgoing))
            slot = state.fingerprint & self.mask
            self.tags.append(state.fingerprint >> 64 & 0xFFFFFFFF)
            self.links.append(self.heads[slot])
            self.heads[slot] = len(self.values) + 1
            self.values.append(state.value)
            changed.append(state)
        # Large restoration batches share long prefixes. Compress only sealed batches.
        if group is not None and len(group.nodes) >= 65536:
            group.nodes = zlib.compress(group.nodes, 1)
        return changed

    def finish(self):
        self.heads = self.tags = self.links = self.bases = None

    def rows(self, contenders=False):
        yield from self.initial
        best = min(row[1] for row in self.initial)
        for i, value in enumerate(self.values):
            if contenders and value > best:
                continue
            best = min(best, value)
            group = self.groups[self.group_ids[i]]
            view = Exchange(group, self._outgoing(group, i), self.costs[i])
            yield group.completed, value, False, view, group.parent.query_id

    def __iter__(self):
        return self.rows()

    def count_through(self, ns):
        # SCORR records batches in monotone completion order.
        count = sum(r[0] <= ns for r in self.initial)
        lo, hi = 0, len(self.values)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.groups[self.group_ids[mid]].completed <= ns:
                lo = mid + 1
            else:
                hi = mid
        return count + lo
