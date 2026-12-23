"""Pure stdlib-only analytics aggregations shared by the SQLite index and JSONL fallbacks."""

from __future__ import annotations

from collections import defaultdict
import statistics

#: Additive thresholds shared by convergence aggregation and command metadata.
CONVERGENCE_ADDITIVE_MARGINAL = 0.3
CONVERGENCE_MIN_TRAIN_SHARPE = 1.0


def upper_middle_median(values):
    """Return the upper-middle median rounded to 2 decimals, or ``None`` if empty."""
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[len(ordered) // 2], 2)


def aggregate_mechanisms(groups, *, skipped=(), marginals=None):
    """Assemble mechanism rows, per-block rollups, and summary envelope.

    ``groups`` is an iterable of ``(block, skeleton, member_ids, families, fitness_vals)``
    in insertion order (preserved for tie-breaking on ``(-members, block)``).
    """
    marginals = marginals or {}
    members_total = 0
    rows = []
    for block, skeleton, member_ids, families, fitness_vals in groups:
        count = len(member_ids)
        members_total += count
        clean_families = sorted({
            name for name in families
            if name is not None and name != "" and name != "-"
        })
        clean_fitness = [val for val in fitness_vals if val is not None]
        marginal_vals = (
            [marginals[aid] for aid in member_ids if aid in marginals]
            if marginals else []
        )
        rows.append({
            "block": block,
            "members": count,
            "alpha_ids": member_ids[:6],
            "families": clean_families,
            "median_fitness": upper_middle_median(clean_fitness),
            "median_marginal": upper_middle_median(marginal_vals),
            "skeleton": skeleton[:120],
        })

    rows.sort(key=lambda row: (-row["members"], row["block"]))
    by_block = defaultdict(lambda: {"mechanisms": 0, "members": 0, "marginal": []})
    for row in rows:
        bucket = by_block[row["block"]]
        bucket["mechanisms"] += 1
        bucket["members"] += row["members"]
        if row["median_marginal"] is not None:
            bucket["marginal"].append(row["median_marginal"])

    blocks = [
        {
            "block": name,
            "mechanisms": value["mechanisms"],
            "members": value["members"],
            "median_marginal": upper_middle_median(value["marginal"]),
        }
        for name, value in by_block.items()
    ]
    blocks.sort(key=lambda row: -row["members"])
    return {
        "mechanisms": len(rows),
        "members": members_total,
        "skipped": list(skipped)[:10],
        "blocks": blocks,
        "rows": rows,
    }


def aggregate_convergence(records, *, marginals=None, recent_batches=8):
    """Aggregate per-batch convergence signals from normalized ledger records.

    Each item in ``records`` is a 6-tuple:
    ``(idea, status, mechanism_key, train_sharpe, recorded_at, lookup_key)``.
    """
    marginals = marginals or {}
    batches = defaultdict(list)
    book_keys = set()
    for idea, status, key, train_sharpe, recorded_at, lookup_key in records:
        batch_name = (idea or "").strip() or "untagged"
        batches[batch_name].append((key, train_sharpe, recorded_at, lookup_key))
        if str(status or "").upper() == "ACTIVE" and key is not None:
            book_keys.add(key)

    rows = []
    for idea, members in batches.items():
        keys = [item[0] for item in members if item[0] is not None]
        if not keys:
            continue
        # A positive marginal alone is not enough: an alpha with train Sharpe 0.5 and no
        # correlation scores +0.5 and is useless. Same floor as the pool screen.
        additive = 0
        for _, train_sharpe, _, lookup_key in members:
            marginal = marginals.get(lookup_key)
            if (marginal is not None and marginal >= CONVERGENCE_ADDITIVE_MARGINAL
                    and isinstance(train_sharpe, (int, float))
                    and train_sharpe >= CONVERGENCE_MIN_TRAIN_SHARPE):
                additive += 1
        key_set = set(keys)
        rows.append({
            "batch": idea[:30],
            "arms": len(members),
            "mechanisms": len(key_set),
            "new_to_book": len(key_set - book_keys),
            "additive": additive,
            "first_record": min((item[2] or "")[:10] for item in members),
        })

    rows.sort(key=lambda row: row["first_record"])
    tail = rows[-recent_batches:]
    productive = [row for row in tail if row["additive"] > 0]
    return {
        "batches": len(rows),
        "recent": tail,
        "recent_productive": len(productive),
        "recent_additive": sum(row["additive"] for row in tail),
        "book_mechanisms": len(book_keys),
    }


def aggregate_decay(rows_by_block, *, min_arms=2):
    """Aggregate per-block train-to-full Sharpe decay ratios.

    ``rows_by_block`` maps block name to a list of ``(train_sharpe, full_sharpe, status)``
    tuples in the desired tie-breaking block order.
    """
    rows = []
    for block, values in rows_by_block.items():
        if len(values) < min_arms:
            continue
        ratio_pairs = [(full / train, status) for train, full, status in values if train]
        if not ratio_pairs:
            continue
        ratios = [ratio for ratio, _status in ratio_pairs]
        book = [
            ratio for ratio, status in ratio_pairs
            if str(status or "").upper() in ("ACTIVE", "SUBMITTED")
        ]
        rows.append({
            "block": block,
            "n": len(values),
            "median_train": round(statistics.median([v[0] for v in values]), 2),
            "median_full": round(statistics.median([v[1] for v in values]), 2),
            "median_ratio": round(statistics.median(ratios), 3),
            "share_below_80pct": round(
                sum(1 for r in ratios if r < 0.8) / len(ratios), 2),
            "book_ratio": None if not book else round(statistics.median(book), 3),
        })
    rows.sort(key=lambda row: row["median_ratio"])
    return rows


def form_stats(values):
    """Return count, median, and directional reliability for a set of Sharpes."""
    if not values:
        return {"n": 0, "median": None, "net_positive": None}
    positive = sum(1 for value in values if value > 0.5) / len(values)
    negative = sum(1 for value in values if value < -0.5) / len(values)
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "net_positive": round(positive - negative, 2),
    }


def aggregate_form(buckets, *, min_arms=4, min_per_form=2):
    """Aggregate level-vs-change Sharpe statistics and verdicts per block.

    ``buckets`` maps block name to ``{"level": [...], "change": [...]}`` in the desired
    tie-breaking block order.
    """
    rows = []
    for block, bucket in buckets.items():
        if len(bucket["level"]) + len(bucket["change"]) < min_arms:
            continue
        level, change = form_stats(bucket["level"]), form_stats(bucket["change"])
        verdict = "insufficient"
        if level["n"] >= min_per_form and change["n"] >= min_per_form:
            edge = change["net_positive"] - level["net_positive"]
            if abs(edge) >= 0.1:
                verdict = "change" if edge > 0 else "level"
            else:
                # Reliability is close, so the magnitude decides - but only by a margin
                # big enough to be worth naming; otherwise the honest answer is a tie.
                median_edge = (change["median"] or 0) - (level["median"] or 0)
                verdict = ("change" if median_edge >= 0.3
                           else "level" if median_edge <= -0.3 else "tie")
        rows.append({
            "block": block,
            "level": level,
            "change": change,
            "verdict": verdict,
        })
    rows.sort(key=lambda row: -(row["level"]["n"] + row["change"]["n"]))
    return rows
