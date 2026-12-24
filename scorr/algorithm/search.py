"""SCORR search: multiscale deletion, budget restoration and local refinement."""

import hashlib
import json
import time
from collections import Counter

from . import refinement, restoration, selection
from .evaluator import Evaluator
from .history import History
from .state import Factory, update_elites


def active_search(run, constraint, build):
    """Iterate from the best or an elite solution. Every fourth round explores."""
    if not run.observations:
        return {}
    search = Search(run, constraint, build)
    try:
        while run.keep_running(search.best.value):
            attempt = run.rounds.count + 1
            explore = attempt % 4 == 0
            parent = run.rng.choice(search.elites) if explore else search.best
            try:
                search.step(parent, attempt, explore)
            finally:
                run.rounds.append(
                    (time.perf_counter_ns() - run.start) / 1e9,
                    search.best.value,
                    search.eligible,
                    search.evaluator.partial_checks,
                    search.evaluator.fragmentations,
                )
    finally:
        search.evaluator.close()
    return {
        "counts": dict(search.counts),
        "prefix_cache_hits": search.evaluator.cache_hits,
        "prefix_recomputations": search.evaluator.recomputations,
    }


class Search:
    def __init__(self, run, constraint, build):
        self.run = run
        self.constraint = constraint
        self.factory = Factory(run.data.nodes, constraint)
        run.trace = History(run.trace, self.factory)
        self.eligible = len(run.trace)
        self.elites = sorted(run.trace.bases, key=lambda s: (s.value, s))[:16]
        self.best = self.elites[0]
        self.counts = Counter()
        self.evaluator = Evaluator(run.data, build, static_ranking=run.variant == "C")

    def record(self, candidates, values, completed):
        changed = self.run.trace.record(candidates, values, completed)
        if completed > self.run.deadline - self.run.start:
            return
        self.eligible += len(changed)
        for state in changed:
            if (state.value, state) < (self.best.value, self.best):
                self.best = state
        if changed:
            if self.factory.unit:
                self.elites = sorted(set(self.elites + changed), key=lambda s: (s.value, s))[:16]
            else:
                self.elites = update_elites(self.elites, changed)
            for state in self.elites:
                state.materialize(cache=True)

    def evaluate(self, parent, incoming, outgoing_sets, *, reuse_partition):
        candidates = [self.factory.exchange(parent, incoming, out) for out in outgoing_sets]
        unseen = [s for s in candidates if not self.run.trace.lookup(s)]
        if unseen and time.perf_counter_ns() < self.run.deadline:
            if not reuse_partition:
                self.evaluator.partition(set(parent) | set(incoming))
            values, _ = self.evaluator.restore([s.outgoing for s in unseen], fixed_k=True)
            self.record(unseen, values, time.perf_counter_ns() - self.run.start)
            self.counts["evaluated"] += len(unseen)
        return candidates

    def step(self, parent, attempt, explore):
        run, constraint = self.run, self.constraint
        data, rng = run.data, run.rng
        family = {
            "attempt": attempt,
            "parent_size": len(parent),
            "parent_digest": hashlib.sha256(
                json.dumps(tuple(parent), separators=(",", ":")).encode()
            ).hexdigest(),
            "generated": False,
            "evaluate_returned": False,
        }
        run.rounds.start(family)

        structural = selection.direction_scores(data, parent, run.direction)
        scores = {
            u: s / constraint.costs[u] if constraint.costs[u] > 0 else 0.0
            for u, s in structural.items()
        }
        ranked = sorted(scores, key=lambda u: (-scores[u], u))
        # B removes structural scoring from ordinary proposals only.
        repair_ranked, repair_scores = ranked, scores
        if run.variant == "B":
            scores = {
                u: 1.0 / constraint.costs[u] if constraint.costs[u] > 0 else 0.0 for u in scores
            }
            ranked = sorted(scores, key=lambda u: (-scores[u], u))

        sizes = sorted(set((1,) + selection.exchange_sizes(len(parent), data.n, run.ratios)))
        planned = min(sizes[(attempt - 1) % len(sizes)], len(ranked))
        r = min(2, len(parent), len(ranked)) if run.variant == "A" else planned
        family.update(r=r, original_r=planned, exploration=explore)
        mode = (attempt // len(sizes)) % 4
        if not explore:
            summary = selection.split_summary(data, parent)
            incoming = selection.covering_incoming(
                data, summary, ranked, scores, r, self.best.value, rng, mode
            )
        else:
            incoming = tuple(sorted(selection.choose_nodes(rng, ranked, scores, r, r, mode)))

        # Restoring vertices can only increase LCC. Prune on the deletion-only bound,
        # except during exploration. Feasible deletion-only states are true evaluations.
        returned = 0
        if incoming is not None:
            family["incoming"] = list(incoming)
            if constraint.total(incoming) <= constraint.budget + constraint.tolerance:
                returned = self.restore(parent, incoming, repair_ranked, repair_scores, family)
            else:
                self.counts["over_budget"] += 1
        else:
            self.counts["uncoverable"] += 1
        family.update(generated=True, materialized_candidates=returned, evaluate_returned=True)

    def restore(self, parent, incoming, ranked, scores, family):
        run, constraint = self.run, self.constraint
        base = set(parent) | set(incoming)
        _, fragment_sizes = self.evaluator.partition(base)
        bound = int(max(fragment_sizes, default=0))
        family["base_lcc"] = bound
        if constraint.feasible(base):
            state = self.factory.exchange(parent, incoming, ())
            self.record([state], [bound], time.perf_counter_ns() - run.start)
            return 0
        if not family["exploration"] and bound >= self.best.value:
            self.counts["pruned"] += 1
            return 0
        outgoing = restoration.completions(
            self.evaluator, parent, incoming, constraint, run.rng, run.deadline
        )
        family["outgoing_sets"] = len(outgoing)
        candidates = self.evaluate(parent, incoming, outgoing, reuse_partition=True)
        if run.variant == "D":
            return len(candidates)
        if len(incoming) >= 2 and candidates and time.perf_counter_ns() < run.deadline:
            known = [s for s in candidates if s.value is not None]
            if known:
                seed = min(known, key=lambda s: (s.value, s))
                repairs = refinement.propose(
                    parent,
                    incoming,
                    seed.outgoing,
                    ranked,
                    scores,
                    self.evaluator,
                    run.deadline,
                    family["attempt"],
                    constraint,
                )
                for new_incoming, new_outgoing in repairs:
                    self.counts["repairs"] += 1
                    self.evaluate(parent, new_incoming, new_outgoing, reuse_partition=False)
        return 0
