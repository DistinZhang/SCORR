"""Exact quotient after deletion-induced fragmentation; no neural approximation."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "native"
I64 = ct.POINTER(ct.c_int64)
U8 = ct.POINTER(ct.c_uint8)
FLAGS = ["-std=c++17", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]
RESTORE_BUFFER_NODES = 1 << 20  # 8 MiB of int64 IDs, or one longer row.


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_library(build_dir):
    source = HERE / "restoration.cpp"
    executable = shutil.which("g++")
    if not executable:
        raise RuntimeError("SCORR requires g++ with C++17 support")
    compiler = Path(executable).resolve()
    identity = {
        "source": sha256(source),
        "included_base": sha256(HERE / "connectivity.hpp"),
        "bfs": sha256(HERE / "bfs.cpp"),
        "compiler": sha256(compiler),
        "flags": FLAGS,
        "version": subprocess.check_output([str(compiler), "--version"], text=True),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    root = Path(build_dir).resolve()
    root.mkdir(exist_ok=True, parents=True)
    library = root / f"fragment_{key}.so"
    record = library.with_suffix(".json")
    if library.exists():
        saved = json.loads(record.read_text())
        if saved["identity"] != identity or saved["sha256"] != sha256(library):
            raise RuntimeError("native library identity mismatch")
        return saved
    subprocess.run(
        [str(compiler), *FLAGS, str(source), str(HERE / "bfs.cpp"), "-o", str(library)],
        check=True,
        timeout=60,
    )
    saved = {"identity": identity, "library": str(library), "sha256": sha256(library)}
    record.write_text(json.dumps(saved, indent=2) + "\n")
    return saved


def ptr(array, kind=I64):
    return array.ctypes.data_as(kind)


class FragmentEvaluator:
    def __init__(self, data, build):
        if sha256(build["library"]) != build["sha256"]:
            raise RuntimeError("native library changed")
        self.data = data
        self.lib = ct.CDLL(build["library"])
        self.lib.fragment_create.argtypes = [ct.c_int64, I64, I64]
        self.lib.fragment_create.restype = ct.c_void_p
        self.lib.fragment_destroy.argtypes = [ct.c_void_p]
        self.lib.fragment_partition.argtypes = [ct.c_void_p, U8, I64, I64, I64]
        self.lib.fragment_restore_batch.argtypes = [ct.c_void_p, ct.c_int64, I64, I64, I64, I64]
        self.lib.fragment_full_batch.argtypes = [ct.c_void_p, ct.c_int64, I64, I64, I64]
        indptr = np.zeros(data.n + 1, dtype=np.int64)
        indptr[1:] = np.cumsum([len(row) for row in data.adj])
        indices = np.array([v for row in data.adj for v in row], dtype=np.int64)
        self.handle = self.lib.fragment_create(data.n, ptr(indptr), ptr(indices))
        if not self.handle:
            raise RuntimeError("native context creation failed")
        self.fragmentations = self.partial_checks = self.fixed_k_checks = 0

    def close(self):
        if self.handle:
            handle = self.handle
            self.handle = None
            self.lib.fragment_destroy(handle)

    def partition(self, removed):
        mask = np.zeros(self.data.n, dtype=np.uint8)
        mask[[self.data.index[u] for u in removed]] = 1
        labels = np.empty(self.data.n, dtype=np.int64)
        sizes = np.empty(self.data.n, dtype=np.int64)
        count = ct.c_int64()
        status = self.lib.fragment_partition(
            self.handle, ptr(mask, U8), ptr(labels), ptr(sizes), ct.byref(count)
        )
        if status:
            raise RuntimeError(f"partition failed: {status}")
        self.fragmentations += 1
        return labels, sizes[: count.value].copy()

    def restore(self, outgoing_sets, *, fixed_k=False):
        offsets = np.zeros(len(outgoing_sets) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(row) for row in outgoing_sets])
        lcc = np.empty(len(outgoing_sets), dtype=np.int64)
        moments = np.empty(len(outgoing_sets), dtype=np.int64)
        # Split only the transfer buffer. No search state or completion time is
        # published until all rows of the original batch have been evaluated.
        start = 0
        while start < len(outgoing_sets):
            end = len(outgoing_sets)
            if offsets[-1] - offsets[start] > RESTORE_BUFFER_NODES:
                stop = np.searchsorted(offsets, offsets[start] + RESTORE_BUFFER_NODES, side="right")
                end = max(start + 1, int(stop) - 1)
            local = offsets if not start else offsets[start:end + 1] - offsets[start]
            size = int(offsets[end] - offsets[start])
            if size < 8192:
                ids = [self.data.index[u] for row in outgoing_sets[start:end] for u in row]
                nodes = np.array(ids or [0], dtype=np.int64)
            else:
                nodes = np.fromiter(
                    (self.data.index[u] for row in outgoing_sets[start:end] for u in row),
                    dtype=np.int64, count=size,
                )
            status = self.lib.fragment_restore_batch(
                self.handle, end - start, ptr(local), ptr(nodes), ptr(lcc[start:end]),
                ptr(moments[start:end]),
            )
            if status:
                raise RuntimeError(f"restoration failed: {status}")
            start = end
        if fixed_k:
            self.fixed_k_checks += len(outgoing_sets)
        else:
            self.partial_checks += len(outgoing_sets)
        return lcc.tolist(), moments.tolist()

    def full_batch(self, states):
        """Compute LCC for initial deletion sets by full BFS."""
        offsets = np.zeros(len(states) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(s) for s in states])
        positions = np.array([self.data.index[u] for s in states for u in s], dtype=np.int64)
        if not len(positions):
            positions = np.zeros(1, dtype=np.int64)
        values = np.empty(len(states), dtype=np.int64)
        status = self.lib.fragment_full_batch(
            self.handle, len(states), ptr(offsets), ptr(positions), ptr(values)
        )
        if status:
            raise RuntimeError(f"full batch failed: {status}")
        return values.tolist()


class Evaluator(FragmentEvaluator):
    def __init__(self, data, build, *, static_ranking=False):
        super().__init__(data, build)
        self.static_ranking = static_ranking
        self.prefix_handle = None
        self.recomputations = self.cache_hits = self.requested_scores = 0
        self.lib.scorr_prefix_create.argtypes = [ct.c_void_p, ct.c_int64, I64, ct.c_int64]
        self.lib.scorr_prefix_create.restype = ct.c_void_p
        self.lib.scorr_prefix_destroy.argtypes = [ct.c_void_p]
        self.lib.scorr_prefix_commit.argtypes = [ct.c_void_p, ct.c_int64]
        self.lib.scorr_prefix_scores.argtypes = [ct.c_void_p, ct.c_int64] + [I64] * 4
        self.lib.scorr_unit_prefix.argtypes = (
            [ct.c_void_p, ct.c_int64, I64]
            + [ct.c_int64] * 6
            + [ct.c_uint64, ct.c_int64]
            + [I64] * 5
        )
        self.cached = True
        self.lib.scorr_split.argtypes = [ct.c_void_p, U8] + [I64] * 4
        self.split_passes = 0

    def split(self, removed):
        mask = np.zeros(self.data.n, dtype=np.uint8)
        mask[[self.data.index[u] for u in removed]] = 1
        labels = np.empty(self.data.n, dtype=np.int64)
        sizes = labels.copy()
        largest = labels.copy()
        count = ct.c_int64()
        status = self.lib.scorr_split(
            self.handle, ptr(mask, U8), ptr(labels), ptr(sizes), ct.byref(count), ptr(largest)
        )
        if status:
            raise RuntimeError("conditional split failed")
        self.split_passes += 1
        return {"labels": labels, "sizes": sizes[: count.value].copy(), "largest_piece": largest}

    def end_prefix(self):
        if self.prefix_handle:
            handle = self.prefix_handle
            self.prefix_handle = None
            self.lib.scorr_prefix_destroy(handle)

    def close(self):
        self.end_prefix()
        super().close()

    def begin_prefix(self, pool, prefix=()):
        self.initial_scores = None
        self.end_prefix()
        nodes = np.array([self.data.index[u] for u in pool], dtype=np.int64)
        self.prefix_handle = self.lib.scorr_prefix_create(
            self.handle, len(pool), ptr(nodes), int(self.cached)
        )
        if not self.prefix_handle:
            raise RuntimeError("prefix create failed")
        self._prefix_stats = np.zeros(3, dtype=np.int64)
        for u in prefix:
            self.commit(u)

    def commit(self, u):
        if self.lib.scorr_prefix_commit(self.prefix_handle, self.data.index[u]):
            raise RuntimeError("prefix commit failed")

    def next_values(self, nodes):
        # The first call ranks all over-budget candidates. Later sets only shrink.
        if self.static_ranking and self.initial_scores is not None:
            return (
                [self.initial_scores[u][0] for u in nodes],
                [self.initial_scores[u][1] for u in nodes],
            )
        ids = np.array([self.data.index[u] for u in nodes], dtype=np.int64)
        values = np.empty(len(nodes), dtype=np.int64)
        moments = np.empty(len(nodes), dtype=np.int64)
        stats = np.zeros(3, dtype=np.int64)
        status = self.lib.scorr_prefix_scores(
            self.prefix_handle, len(nodes), ptr(ids), ptr(values), ptr(moments), ptr(stats)
        )
        if status:
            raise RuntimeError("prefix score failed")
        delta = stats - self._prefix_stats
        self._prefix_stats = stats
        self.partial_checks += int(delta[0])
        self.requested_scores += int(delta[0])
        self.recomputations += int(delta[1])
        self.cache_hits += int(delta[2])
        if self.static_ranking:
            self.initial_scores = dict(zip(nodes, zip(values.tolist(), moments.tolist())))
        return values.tolist(), moments.tolist()

    def unit_prefix(self, pool, target, anchor, deadline, screen_cap=0, terminal_cap=0, seed=0):
        nodes = np.array([self.data.index[u] for u in pool], dtype=np.int64)
        output = np.empty(max(1, len(pool)), dtype=np.int64)
        terminals = output.copy()
        count = ct.c_int64()
        terminal_count = ct.c_int64()
        stats = np.zeros(3, dtype=np.int64)
        status = self.lib.scorr_unit_prefix(
            self.handle,
            len(pool),
            ptr(nodes),
            target,
            -1 if anchor is None else self.data.index[anchor],
            int(self.cached),
            screen_cap,
            terminal_cap,
            int(self.static_ranking),
            seed,
            max(0, deadline - time.perf_counter_ns()),
            ptr(output),
            ct.byref(count),
            ptr(terminals),
            ct.byref(terminal_count),
            ptr(stats),
        )
        self.partial_checks += int(stats[0])
        self.requested_scores += int(stats[0])
        self.recomputations += int(stats[1])
        self.cache_hits += int(stats[2])
        if status < 0:
            raise RuntimeError(f"unit prefix failed: {status}")
        chosen = tuple(self.data.nodes[int(u)] for u in output[: count.value])
        remaining = tuple(self.data.nodes[int(u)] for u in terminals[: terminal_count.value])
        return chosen, remaining, status == 0


class FullGraphAudit:
    def __init__(self, graph, build):
        self.n = len(graph)
        self.offsets = np.zeros(self.n + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum([len(graph[u]) for u in range(self.n)])
        self.neighbors = np.fromiter(
            (v for u in range(self.n) for v in graph[u]),
            dtype=np.int64,
            count=int(self.offsets[-1]),
        )
        self.mask = np.zeros(self.n, dtype=np.uint8)
        self.lib = ct.CDLL(build["library"])
        self.lib.audit_lcc.argtypes = [ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        self.lib.audit_lcc.restype = ct.c_int64

    def __call__(self, nodes):
        self.mask.fill(0)
        self.mask[list(nodes)] = 1
        return int(
            self.lib.audit_lcc(
                self.n, self.offsets.ctypes.data, self.neighbors.ctypes.data, self.mask.ctypes.data
            )
        )
