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
        if not stats.is_finite_number(rho):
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
    missing = sorted(i for i in graph["ids"] if not stats.is_finite_number(weights.get(i)))
    if missing:
        return {"selected": [], "weight": None, "optimal": False,
                "reason": f"no weight for {', '.join(missing)}"}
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
        if not stats.is_finite_number(weight):
            unnamed.append(item.get("id"))
            continue
        weights[item["id"]] = float(weight)
    if unnamed:
        return {"ok": False, "reason": f"no weight for {', '.join(map(str, unnamed))}",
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


PYRAMID_STEP_BONUS = {
    0: 0.22,
    1: 0.35,
    2: 0.65,
}


def _orth_comp_from_delta_s(delta_s_vol):
    if not stats.is_finite_number(delta_s_vol):
        return 0.0
    return max(-0.70, min(1.05, 32.0 * float(delta_s_vol)))


def sequence_submodular(
    selected_ids,
    *,
    weights,
    series_map=None,
    candidate_meta=None,
    book_panel=None,
    daily_quota=None,
):
    """Order an independent candidate subset by dynamic submodular marginal gain.

    At each step *t*, updates:
      1. Virtual pyramid counts (once a ``GAP_2/3`` pyramid reaches ``>= 3`` active
         alphas in an earlier step, its one-time ``+0.65`` unlock bonus drops to
         ``0.0`` for remaining candidates in the same pyramid);
      2. Virtual book volatility-normalized portfolio ``port_vol`` so candidate
         portfolio Sharpe shifts reflect prior selections in today's schedule.
    """
    import numpy as np
    import pnl_panel

    ids = list(selected_ids or [])
    if not ids:
        return {
            "order": [],
            "quota_deferred": [],
            "schedule": [],
            "submodular_total_gain": 0.0,
        }

    meta_map = candidate_meta if isinstance(candidate_meta, dict) else {}
    s_map = series_map if isinstance(series_map, dict) else {}

    port_vol = None
    m_book = 0
    panel_dates = None
    date_to_idx = None
    if book_panel is not None and getattr(book_panel, "book_ids", None):
        panel_dates = list(book_panel.dates)
        date_to_idx = dict(book_panel.date_to_idx)
        port_vol = np.array(book_panel.port_vol, dtype=np.float64, copy=True)
        m_book = len(book_panel.book_ids)
    elif len(ids) >= 2 and s_map:
        with_pnl = [aid for aid in ids if isinstance(s_map.get(aid), dict) and len(s_map[aid]) >= stats.MIN_PORTFOLIO_OVERLAP]
        if len(with_pnl) >= 2:
            all_d = sorted({d for aid in with_pnl for d in s_map[aid]})
            if len(all_d) >= stats.MIN_PORTFOLIO_OVERLAP:
                panel_dates = all_d
                date_to_idx = {d: idx for idx, d in enumerate(all_d)}
                port_vol = np.zeros(len(all_d), dtype=np.float64)
                m_book = 0

    initial_m_book = m_book
    active_mask = (
        np.ones(len(panel_dates), dtype=bool)
        if (panel_dates and initial_m_book > 0)
        else (np.zeros(len(panel_dates), dtype=bool) if panel_dates else None)
    )
    aligned_cand = {}
    if port_vol is not None and panel_dates and date_to_idx is not None:
        n_dates = len(panel_dates)
        for aid in ids:
            ser = s_map.get(aid)
            if not isinstance(ser, dict) or not ser:
                continue
            common_d = [d for d in panel_dates if d in ser]
            if len(common_d) < stats.MIN_PORTFOLIO_OVERLAP:
                continue
            c_vec = np.fromiter((float(ser[d]) for d in common_d), dtype=np.float64, count=len(common_d))
            _, c_std, _ = pnl_panel.series_sample_stats(c_vec)
            if c_std <= 0.0:
                continue
            z_vec = c_vec / c_std
            idxs = (
                None
                if len(common_d) == n_dates
                else np.fromiter((date_to_idx[d] for d in common_d), dtype=np.intp, count=len(common_d))
            )
            m_info = meta_map.get(aid) or {}
            static_ds = m_info.get("delta_s_vol")
            if not stats.is_finite_number(static_ds) and initial_m_book > 0:
                pv0 = port_vol if idxs is None else port_vol[idxs]
                _, _, sv0 = pnl_panel.series_sample_stats(pv0)
                _, _, sv1 = pnl_panel.series_sample_stats((initial_m_book * pv0 + z_vec) / (initial_m_book + 1))
                static_ds = float(sv1 - sv0)
            aligned_cand[aid] = (idxs, z_vec, _orth_comp_from_delta_s(static_ds))

    pyr_counts = {}
    remaining = list(ids)
    full_order = []
    schedule = []
    cum_gain = 0.0

    step = 0
    while remaining:
        step += 1
        step_eval = {}
        for aid in remaining:
            base_w = float(weights[aid])
            m_info = meta_map.get(aid) or {}
            pyr = m_info.get("pyramid")
            c0 = m_info.get("pyramid_initial_count")
            pyr_adj = 0.0
            c_before = None
            if pyr and isinstance(c0, int) and not isinstance(c0, bool) and c0 >= 0:
                c_before = pyr_counts.get(pyr, c0)
                b0 = PYRAMID_STEP_BONUS.get(c0, 0.0)
                b_now = PYRAMID_STEP_BONUS.get(c_before, 0.0)
                pyr_adj = b_now - b0

            orth_adj = 0.0
            ds_step = None
            if port_vol is not None and aid in aligned_cand and m_book > 0:
                idxs, z_vec, static_orth = aligned_cand[aid]
                if initial_m_book > 0:
                    pv_sub = port_vol if idxs is None else port_vol[idxs]
                    _, _, sv_prev = pnl_panel.series_sample_stats(pv_sub)
                    _, _, sv_next = pnl_panel.series_sample_stats((m_book * pv_sub + z_vec) / (m_book + 1))
                    ds_step = float(sv_next - sv_prev)
                    orth_adj = _orth_comp_from_delta_s(ds_step) - static_orth
                elif active_mask is not None:
                    # No initial book in base_w: penalize excess positive overlap with already-scheduled legs
                    if idxs is None:
                        n_ov = int(active_mask.sum())
                        if n_ov >= stats.MIN_PORTFOLIO_OVERLAP:
                            r_sched = pnl_panel.pearson_1d(port_vol[active_mask], z_vec[active_mask])
                        else:
                            r_sched = 0.0
                    else:
                        sub_act = active_mask[idxs]
                        n_ov = int(sub_act.sum())
                        if n_ov >= stats.MIN_PORTFOLIO_OVERLAP:
                            r_sched = pnl_panel.pearson_1d(port_vol[idxs][sub_act], z_vec[sub_act])
                        else:
                            r_sched = 0.0
                    if n_ov >= stats.MIN_PORTFOLIO_OVERLAP:
                        noise_floor = 2.0 / math.sqrt(float(n_ov))
                        r_excess = max(0.0, float(r_sched) - noise_floor)
                        orth_adj = -0.45 * r_excess

            gain = round(base_w + pyr_adj + orth_adj, 6)
            step_eval[aid] = (gain, pyr, c_before, pyr_adj, ds_step)

        best_id = min(remaining, key=lambda a: (-step_eval[a][0], a))
        best_gain, best_pyr, c_before, pyr_adj, ds_step = step_eval[best_id]
        remaining.remove(best_id)
        full_order.append(best_id)
        cum_gain = round(cum_gain + best_gain, 6)

        c_after = None
        if best_pyr and c_before is not None:
            c_after = c_before + 1
            pyr_counts[best_pyr] = c_after

        if port_vol is not None and best_id in aligned_cand:
            idxs, z_vec, _ = aligned_cand[best_id]
            if idxs is None:
                port_vol = z_vec.copy() if m_book == 0 else (m_book * port_vol + z_vec) / (m_book + 1)
                if active_mask is not None:
                    active_mask[:] = True
            else:
                if m_book == 0:
                    port_vol.fill(0.0)
                    port_vol[idxs] = z_vec
                else:
                    port_vol *= m_book / (m_book + 1)
                    port_vol[idxs] += z_vec / (m_book + 1)
                if active_mask is not None:
                    active_mask[idxs] = True
            m_book += 1

        step_row = {
            "step": step,
            "id": best_id,
            "static_weight": round(float(weights[best_id]), 4),
            "marginal_gain": round(best_gain, 4),
            "cumulative_gain": round(cum_gain, 4),
        }
        if best_pyr:
            step_row["pyramid"] = best_pyr
            step_row["pyramid_count_before"] = c_before
            step_row["pyramid_count_after"] = c_after
            step_row["pyramid_step_adjustment"] = round(pyr_adj, 4)
        if ds_step is not None:
            step_row["delta_s_vol_step"] = round(ds_step, 5)
        schedule.append(step_row)

    if daily_quota is not None and int(daily_quota) > 0 and len(full_order) > int(daily_quota):
        q = int(daily_quota)
        active_order = full_order[:q]
        quota_deferred = full_order[q:]
        active_schedule = schedule[:q]
        total_gain = active_schedule[-1]["cumulative_gain"] if active_schedule else 0.0
    else:
        active_order = full_order
        quota_deferred = []
        active_schedule = schedule
        total_gain = round(cum_gain, 4)

    return {
        "order": active_order,
        "quota_deferred": quota_deferred,
        "schedule": active_schedule,
        "submodular_total_gain": total_gain,
    }


def plan_from_pnl(
    weights,
    series,
    *,
    max_correlation,
    weight_basis,
    candidate_meta=None,
    book_panel=None,
    daily_quota=None,
):
    """Apply a shared overlap and unrounded conflict rule to training-only PnL."""
    matrix = correlation.matrix(series, min_overlap=stats.MIN_PORTFOLIO_OVERLAP)
    correlations = {(p["a"], p["b"]): p["r"] for p in matrix["pairs"]}
    candidates = [{"id": name, "weight": weight} for name, weight in weights.items()]
    planned = plan(candidates, correlations, max_correlation=max_correlation)
    planned["weight_basis"] = weight_basis
    if planned.get("ok") and (candidate_meta or book_panel is not None or daily_quota is not None):
        seq = sequence_submodular(
            planned["selected"],
            weights=weights,
            series_map=series,
            candidate_meta=candidate_meta,
            book_panel=book_panel,
            daily_quota=daily_quota,
        )
        planned["selected"] = seq["order"]
        planned["order"] = seq["order"]
        planned["weight"] = math.fsum(weights[name] for name in seq["order"])
        planned["schedule"] = seq["schedule"]
        planned["submodular_total_gain"] = seq["submodular_total_gain"]
        planned["note"] = (
            "order is sequenced by dynamic submodular marginal gain (virtual book Sharpe + pyramid step-unlock)"
        )
        if daily_quota is not None:
            planned["daily_quota"] = int(daily_quota)
            planned["quota_deferred"] = seq["quota_deferred"]
    return planned
