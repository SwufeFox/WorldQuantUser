"""Submission planner: pick an independent subset and an order, from evidence.

The planner does no research and no scoring of its own.  Weights come from the
caller (for example the marginal Sharpe each candidate would add to the current
book), correlations come from measured daily PnL, and the only computation here
is deterministic: a weighted maximum independent set on the conflict graph
defined by a correlation threshold, plus a submission order.

Two rules keep it honest:

* a candidate without a weight, or a pair without a measured correlation, is
  ``unknown`` -- it is never treated as conflict-free;
* the result is a suggestion with its evidence attached, not an authorization.
  Submitting still needs the platform checks and the user's word.
"""

from __future__ import annotations

import itertools
import math

import correlation

from . import stats

DEFAULT_MAX_CORRELATION = 0.5
_NODE_LIMIT = 200_000


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _key(a, b):
    return (a, b) if a <= b else (b, a)


def conflict_graph(candidate_ids, correlations, max_correlation=DEFAULT_MAX_CORRELATION):
    """Undirected conflict edges plus the pairs that have no measurement.

    ``correlations`` maps ``(a, b)`` to a signed correlation.  A pair is in
    conflict when ``|rho| >= max_correlation``: a strongly negative correlation
    is the same position with the sign flipped, not an independent bet.
    """
    ids = list(dict.fromkeys(candidate_ids))
    edges = {}
    missing = []
    for a, b in itertools.combinations(ids, 2):
        key = _key(a, b)
        rho = correlations[key] if key in correlations else correlations.get((key[1], key[0]))
        if not _finite_number(rho):
            missing.append(key)
            continue
        if abs(rho) >= max_correlation:
            edges[key] = float(rho)
    return {"ids": ids, "edges": edges, "missing": missing, "threshold": max_correlation}


def _components(neighbours):
    """Yield disjoint components in weight order, including isolated vertices."""
    unseen = (1 << len(neighbours)) - 1
    while unseen:
        frontier = unseen & -unseen
        component = 0
        while frontier:
            bit = frontier & -frontier
            unseen ^= bit
            component |= bit
            frontier = (frontier ^ bit) | (neighbours[bit.bit_length() - 1] & unseen)
        yield component


def _clique_bound(remaining, neighbours, weights):
    """At most one vertex per clique can contribute its weight to the solution."""
    bound = 0
    while remaining:
        clique = remaining
        # The lowest bit in each clique is its heaviest vertex.
        bound += weights[(clique & -clique).bit_length() - 1]
        while clique:
            bit = clique & -clique
            remaining ^= bit
            clique &= neighbours[bit.bit_length() - 1]
    return bound


def weighted_independent_set(weights, graph):
    """Solve each conflict component by bounded, iterative branch and bound.

    Missing correlations block co-selection. A greedy feasible set covers every
    component even when the global search budget runs out before proving optimality.
    """
    missing = sorted(i for i in graph["ids"] if not _finite_number(weights.get(i)))
    if missing:
        return {"selected": [], "weight": None, "optimal": False,
                "reason": "no weight for %s" % ", ".join(missing)}
    order = sorted((i for i in graph["ids"] if weights[i] > 0), key=lambda i: (-weights[i], i))
    index = {name: i for i, name in enumerate(order)}
    neighbours = [0] * len(order)
    for a, b in itertools.chain(graph["edges"], graph.get("missing") or ()):
        if a in index and b in index:
            i, j = index[a], index[b]
            neighbours[i] |= 1 << j
            neighbours[j] |= 1 << i

    # Float denominators are powers of two. Use exact sums for pruning and ties.
    ratios = [weights[name].as_integer_ratio() for name in order]
    denominator = max((d for _, d in ratios), default=1)
    scores = [num * (denominator // den) for num, den in ratios]
    selected = nodes = 0
    optimal = True
    for component in _components(neighbours):
        if component & (component - 1) == 0:
            selected |= component
            continue
        remaining = component
        best = best_score = 0
        while remaining:
            bit = remaining & -remaining
            i = bit.bit_length() - 1
            best |= bit
            best_score += scores[i]
            remaining &= ~(bit | neighbours[i])

        stack = [(component, 0, 0)]
        while stack and nodes < _NODE_LIMIT:
            remaining, chosen, score = stack.pop()
            nodes += 1
            if score > best_score:
                best, best_score = chosen, score
            if score + _clique_bound(remaining, neighbours, scores) <= best_score:
                continue
            bit = remaining & -remaining
            i = bit.bit_length() - 1
            remaining ^= bit
            stack.append((remaining, chosen, score))
            stack.append((remaining & ~neighbours[i], chosen | bit, score + scores[i]))
        if stack:
            optimal = False
        selected |= best

    names = [name for i, name in enumerate(order) if selected & (1 << i)]
    return {"selected": names, "weight": math.fsum(weights[name] for name in names),
            "optimal": optimal, "nodes": nodes}


def plan(candidates, correlations, max_correlation=DEFAULT_MAX_CORRELATION):
    """Select an independent subset and order it for submission.

    ``candidates`` is a list of ``{"id": str, "weight": float}``.  Anything the
    planner cannot measure is reported under ``unknown_pairs`` and cannot be
    co-selected: an unmeasured pair is not evidence of independence.
    """
    weights = {}
    unnamed = []
    for item in candidates or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        weight = item.get("weight")
        if not _finite_number(weight):
            unnamed.append(item.get("id"))
            continue
        weights[item["id"]] = float(weight)
    if unnamed:
        return {"ok": False, "reason": "no weight for %s" % ", ".join(map(str, unnamed)),
                "selected": [], "order": [], "excluded": [], "unknown": []}

    graph = conflict_graph(list(weights), correlations or {}, max_correlation)
    solution = weighted_independent_set(weights, graph)
    if solution.get("reason"):
        return {"ok": False, "reason": solution["reason"], "selected": [],
                "order": [], "excluded": [], "unknown": graph["missing"]}

    selected = set(solution["selected"])
    conflicts, unmeasured = {}, {}
    for (a, b), rho in graph["edges"].items():
        if a in selected or b in selected:
            other, candidate = (a, b) if a in selected else (b, a)
            conflicts.setdefault(candidate, []).append({"id": other, "rho": rho})
    for a, b in graph["missing"]:
        if a in selected or b in selected:
            other, candidate = (a, b) if a in selected else (b, a)
            unmeasured.setdefault(candidate, []).append(other)
    excluded = []
    for candidate in graph["ids"]:
        if candidate in selected:
            continue
        entry = {"id": candidate, "weight": weights[candidate],
                 "conflicts": conflicts.get(candidate, [])}
        if candidate in unmeasured:
            entry["unmeasured_with"] = sorted(unmeasured[candidate])
        excluded.append(entry)

    order = solution["selected"]
    return {
        "ok": True,
        "threshold": max_correlation,
        "selected": order,
        "order": order,
        "weight": solution["weight"],
        "optimal": solution["optimal"],
        "excluded": excluded,
        "unknown_pairs": graph["missing"],
        "evidence": {
            "weights": "caller-supplied",
            "correlations": "measured; unknown pairs are listed, never assumed",
            "graph_edges": len(graph["edges"]),
        },
        "note": ("order is by supplied weight; re-measure the marginal against "
                 "the book after each submission"),
    }


def plan_from_pnl(weights, series, *, max_correlation, weight_basis):
    """Apply a shared overlap and unrounded conflict rule to training-only PnL."""
    matrix = correlation.matrix(series, min_overlap=stats.MIN_PORTFOLIO_OVERLAP)
    correlations = {(p["a"], p["b"]): p["r"] for p in matrix["pairs"]}
    candidates = [{"id": name, "weight": weight} for name, weight in weights.items()]
    planned = plan(candidates, correlations, max_correlation=max_correlation)
    planned["weight_basis"] = weight_basis
    return planned
