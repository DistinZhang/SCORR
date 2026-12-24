"""Replace one proposed deletion using the partially restored residual graph."""

import time


def _over_budget(nodes, total, u, constraint):
    cost = constraint.costs[u]
    limit = constraint.budget + constraint.tolerance
    estimate = total - cost
    margin = 1e-12 * max(1.0, total, cost, limit)
    if abs(estimate - limit) <= margin:
        return constraint.total(nodes - {u}) > limit
    return estimate > limit


def propose(parent, incoming, outgoing, ranked, scores, evaluator, deadline, attempt, constraint):
    """Return (new deletions, feasible restoration sets) without scoring final states."""
    if len(incoming) < 2 or not outgoing or time.perf_counter_ns() >= deadline:
        return []
    unit = constraint._unit_cost
    deleted, added = set(parent), set(incoming)
    ordered = tuple(sorted(outgoing))
    terminal = ordered[(attempt // 4) % len(ordered)]
    prefix = set(ordered) - {terminal}
    partial = (deleted | added) - prefix
    if not unit:
        # With slack, removing just the terminal may still leave a feasible set.
        limit = constraint.budget + constraint.tolerance
        for u in reversed(ordered):
            if constraint.total(partial) > limit:
                break
            if u in prefix:
                prefix.remove(u)
                partial.add(u)
        if constraint.total(partial) <= limit:
            return []

    summary = evaluator.split(partial)
    labels, sizes, piece = summary["labels"], summary["sizes"], summary["largest_piece"]
    maximum = max(sizes, default=0)
    multiplicity = sum(int(x) == maximum for x in sizes)
    second = max((int(x) for x in sizes if x < maximum), default=0)

    def replacement_key(u):
        mass = int(sizes[labels[u]])
        other = second if mass == maximum and multiplicity == 1 else int(maximum)
        return max(other, int(piece[u])), -(mass - 1 - int(piece[u])), -scores[u], u

    eligible = [u for u in ranked if u not in added and u not in deleted]
    choices = sorted(eligible, key=replacement_key)[:2]
    release_order = sorted(added, key=lambda u: (scores[u], u))[:32]
    proposals = []
    for v in choices:
        if time.perf_counter_ns() >= deadline:
            break
        diagnostic = partial | {v}
        release = release_order
        if not unit:
            total = constraint.total(diagnostic)
            release = [u for u in release_order if _over_budget(diagnostic, total, u, constraint)]
        if not release:
            continue
        evaluator.partition(diagnostic)
        values, moments = evaluator.restore([(u,) for u in release])
        _, _, drop = min(zip(values, moments, release))
        new_incoming = tuple(sorted((added - {drop}) | {v}))
        pool = [u for u in parent if u not in prefix][:72]
        if not unit:
            remaining = (deleted | set(new_incoming)) - prefix
            total = constraint.total(remaining)
            pool = [u for u in pool if not _over_budget(remaining, total, u, constraint)]
        if pool:
            proposals.append((new_incoming, [tuple(sorted(prefix | {u})) for u in pool]))
    return proposals
