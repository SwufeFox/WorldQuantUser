"""Discount platform Fitness using scoring priors and portfolio contribution.

The train-Sharpe bands and optional economic-block factors are scoring coefficients.
Raw calibration observations, sample sizes and individual alpha outcomes belong in
the research directory. Operator count warns about auditability without multiplying
the score. Validation requires a persisted training selection and preserves its order;
these local scores do not establish platform eligibility or future performance.
"""

import json
import os

import research_paths

from . import costs, legs, mechanisms, runtime, selection

#: Piecewise scoring coefficients: strongest confidence in the middle Sharpe band.
SHRINK_BANDS = (
    (1.0, 0.48),
    (1.5, 0.91),
    (2.0, 1.00),
    (2.5, 0.75),
    (99.0, 0.58),
)

#: Normalised scoring priors; raw performance measurements are not shipped.
BLOCK_PRIORS = {
    'price_path': 1.1199999999999999,
    'analyst_yield': 1.2133333333333334,
    'value_quality': 0.27999999999999997,
    'turnover_structure': 0.9199999999999999,
    'other': 0.25,
    'volatility_structure': 0.8933333333333334,
    'derivative_pricing': 0.6133333333333334,
    'analyst_dispersion': 2.0,
    'news_sentiment': 0.25,
    'debt_structure': 0.3333333333333333,
}

DEFAULTS = {
    "weight_shrink": 1.0,
    "weight_contribution": 1.0,
    "weight_retention": 1.0,
    "weight_block": 1.0,
    # Off by default: the factor only exists when a caller opts in, so the score keeps
    # its old meaning unless the criteria file says otherwise.
    "block_ratio": 0,
    "delta_full_credit": 0.05,
    "ops_warn": [8, 16, 32],
    "note": ("Weights default to 1.0 because there is no evidence to prefer another "
             "value; the factors themselves carry the information. Treat this as a "
             "ranking aid with a stated basis, not a calibrated score."),
}


def refine_criteria(path):
    """File over defaults, exactly like ``prune-criteria.json``."""
    criteria, _ = runtime.load_criteria_overrides(path, DEFAULTS, "benchmark criteria")
    return criteria


def shrink_factor(train_sharpe):
    """How much of the train-period signal to believe, by the hump above."""
    if train_sharpe is None:
        return 0.6
    for limit, factor in SHRINK_BANDS:
        if train_sharpe < limit:
            return factor
    return 0.55


def contribution_factor(delta, full_credit):
    """Score book Sharpe delta in ``[0.0, 1.0]``; dilutive deltas receive zero."""
    if delta is None:
        return 0.5
    if delta <= 0:
        return 0.0
    return min(1.0, delta / full_credit)


def retention_factor(block_retention, baseline=0.85):
    """Scale block retention relative to ``baseline``, clamped to ``[0.5, 1.2]``."""
    if block_retention is None:
        return 1.0
    return max(0.5, min(1.2, block_retention / baseline))


def block_factor(block, criteria):
    """Apply an optional block prior; an unknown block receives no penalty."""
    if not criteria.get("block_ratio"):
        return 1.0
    return BLOCK_PRIORS.get(block or "", 1.0)


def ops_warning(ops, thresholds):
    """A warning string when the expression is long, or ``None``.

    Long expressions cost more to audit; complexity alone does not justify a penalty.
    """
    if ops is None:
        return None
    for limit in thresholds:
        if ops <= limit:
            if limit == thresholds[0]:
                return None
            return f"ops<={limit} (no score penalty; audit expression complexity)"
    return f"ops>{thresholds[-1]}: long expression, consider splitting before it becomes unauditable"


def _latest_entries(registry_path=None, *, alpha_ids=None, include_statuses=None):
    import registry_index

    return registry_index.load_latest_entries(
        registry_path,
        alpha_ids=alpha_ids,
        include_statuses=include_statuses,
    )


def benchmark_rows(ids=None, registry_path=None, pnl_dir=None, criteria=None,
                   block_retention=None, selection_path=None, cost_bps=None):
    """Annotate a frozen training choice with validation scores, never rerank it."""
    from .book_state import describe_book

    if not selection_path:
        raise ValueError("benchmark validation requires --selection from a training freeze")
    manifest = selection.load(selection_path)
    frozen_ids = [row["alpha_id"] for row in manifest["rows"]]
    if ids and set(ids) != set(frozen_ids):
        raise ValueError("candidate IDs conflict with the frozen selection")
    for key, value in (("registry_path", registry_path), ("pnl_dir", pnl_dir)):
        saved = manifest["inputs"].get(key)
        if value is not None and saved is not None and os.path.abspath(os.path.expanduser(os.fspath(value))) != saved:
            raise ValueError(f"{key} conflicts with the frozen selection")
    registry_path = manifest["inputs"].get("registry_path") or registry_path
    pnl_dir = manifest["inputs"].get("pnl_dir") or pnl_dir
    frozen_criteria = {**DEFAULTS, **{key: value for key, value in manifest["criteria"].items() if key in DEFAULTS}}
    if criteria and any(frozen_criteria.get(key) != value for key, value in criteria.items()):
        raise ValueError("benchmark criteria conflict with the frozen selection")
    criteria = frozen_criteria
    saved_costs = manifest["criteria"].get("cost_bps")
    if cost_bps is not None and saved_costs is not None and list(cost_bps) != saved_costs:
        raise ValueError("cost scenarios conflict with the frozen selection")
    cost_bps = saved_costs if saved_costs is not None else cost_bps
    costs.evidence({}, "full", cost_bps)
    latest = _latest_entries(
        registry_path,
        alpha_ids=frozen_ids,
        include_statuses=("ACTIVE", "SUBMITTED"),
    )

    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    book_ids = [
        key for key, entry in latest.items()
        if str(entry.get("status") or "").upper() in ("ACTIVE", "SUBMITTED")
    ]
    loaded_pnls = legs.load_pnls(book_ids + frozen_ids, directory)
    series = {key: loaded_pnls[key] for key in book_ids if loaded_pnls.get(key)}
    dates = None
    for values in series.values():
        dates = set(values) if dates is None else dates & set(values)
    dates = sorted(dates or [])
    book_state = describe_book(latest, series=series, registry_path=registry_path, pnl_dir=directory)
    n = len(series)
    book_series = list(series.values())
    book_sum = {day: sum(values[day] for values in book_series) for day in dates}

    rows = []
    for frozen in manifest["rows"]:
        alpha_id = frozen["alpha_id"]
        entry = latest.get(alpha_id)
        if entry is None:
            continue
        metrics = entry.get("metrics") or {}
        split = entry.get("out_of_sample") or {}
        train = (split.get("train") or {}).get("sharpe")
        test = (split.get("test") or {}).get("sharpe")
        expression = entry.get("expression") or ""
        ops = expression.count("(")
        candidate = loaded_pnls.get(alpha_id) or {}
        delta = rho = None
        if candidate and dates:
            common = [day for day in dates if day in candidate]
            if len(common) >= 120:
                book_slice = [book_sum[day] for day in common]
                values = [candidate[day] for day in common]
                rho = legs.correlation(values, book_slice)
                now, after = legs.sharpe_of(book_slice), legs.sharpe_of(
                    [(b + v) / (n + 1) for b, v in zip(book_slice, values)])
                if now is not None and after is not None:
                    delta = after - now

        fitness = metrics.get("fitness")
        block = entry.get("block") or mechanisms.block_of(expression)
        factors = {
            "shrink": shrink_factor(train),
            "contribution": contribution_factor(delta, criteria["delta_full_credit"]),
            "retention": retention_factor(
                (block_retention or {}).get(block or "", None)),
            "block": block_factor(block, criteria),
        }
        weights = {
            "shrink": criteria["weight_shrink"],
            "contribution": criteria["weight_contribution"],
            "retention": criteria["weight_retention"],
            "block": criteria["weight_block"],
        }
        combined = 1.0
        for name, value in factors.items():
            combined *= value ** weights[name]
        internal = None if fitness is None else round(fitness * combined, 3)
        rows.append({
            "alpha_id": alpha_id,
            **{key: frozen[key] for key in selection.IDENTITY_FIELDS if key in frozen},
            "costs": costs.evidence(metrics, "full", cost_bps),
            "costs_by_period": {period: costs.evidence(split.get(period) or {}, period, cost_bps)
                                for period in ("train", "test")},
            "source_settings": entry.get("settings") or {},
            "source_expression": entry.get("expression"),
            "source_changes": {key: {"frozen": frozen.get(key), "current": value}
                               for key, value in (("source_settings", entry.get("settings") or {}),
                                                  ("source_expression", entry.get("expression")))
                               if key in frozen and frozen[key] != value},
            "platform_fitness": fitness,
            "internal_fitness": internal,
            "train_sharpe": train,
            "test_sharpe": test,
            "retention": None if not train or test is None else round(test / train, 2),
            "rho_book": None if rho is None else round(rho, 3),
            "delta": None if delta is None else round(delta, 4),
            "ops": ops,
            "ops_warning": ops_warning(ops, criteria["ops_warn"]),
            "factors": {k: round(v, 3) for k, v in factors.items()},
        })
    rows = selection.ordered_rows(manifest, rows)
    research_paths.log_view("benchmark", "test", frozen_ids,
                            note={"selection_id": manifest["selection_id"],
                                  "selection_path": os.path.abspath(os.fspath(selection_path))})
    return {
        "criteria": criteria,
        "book_members": n,
        "selection_id": manifest["selection_id"],
        "frozen_window": manifest["window"],
        "window": {"mode": "full", "observed_start": dates[0] if dates else None,
                   "observed_end": dates[-1] if dates else None, "days": len(dates)},
        "book_state": book_state,
        "frozen_book_state": manifest["inputs"].get("book_state"),
        "book_changed": book_state != manifest["inputs"].get("book_state"),
        "rows": rows,
        "note": ("internal_fitness = platform_fitness * shrink * contribution * retention"
                 + (" * block" if criteria.get("block_ratio") else "") + ". "
                 "Shrink and optional block factors are scoring priors; "
                 "operator count produces auditability warnings without a score penalty. "
                 "Rows retain immutable training order; scores do not establish platform eligibility."),
    }


def _parse_iso_ts(raw_ts):
    from datetime import UTC, datetime

    if not raw_ts:
        return None
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)
    txt = str(raw_ts).strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    dt_val = datetime.fromisoformat(txt)
    return dt_val if dt_val.tzinfo else dt_val.replace(tzinfo=UTC)


def _mann_whitney_auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Compute exact Mann-Whitney U ROC-AUC with tie averaging."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (n_pos * n_neg), 4)


def _extract_replay_outcome(entry: dict, anchors: dict, prod_max: float) -> dict:
    """Classify one historical registry entry into survivor / zero-fail / non-survivor labels."""
    from . import stats

    aid = str(entry.get("alpha_id") or "")
    status = str(entry.get("status") or "").upper()
    is_d = entry.get("is") if isinstance(entry.get("is"), dict) else {}
    alpha_d = entry.get("alpha") if isinstance(entry.get("alpha"), dict) else {}
    alpha_is = alpha_d.get("is") if isinstance(alpha_d.get("is"), dict) else {}
    metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}

    checks = entry.get("checks")
    if not isinstance(checks, list):
        checks = is_d.get("checks") if isinstance(is_d.get("checks"), list) else alpha_is.get("checks")
    checks = checks if isinstance(checks, list) else []

    prod_val = None
    anch_info = anchors.get(aid) if isinstance(anchors, dict) else None
    for cand in (
        (anch_info or {}).get("max_prod") if isinstance(anch_info, dict) else None,
        entry.get("prod_corr"),
        entry.get("live_prod_max"),
        metrics.get("prod_corr"),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool):
            prod_val = float(cand)
            break
    if prod_val is None:
        for chk in checks:
            if isinstance(chk, dict) and chk.get("name") == "PROD_CORRELATION":
                v = chk.get("value")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    prod_val = float(v)
                    break

    n_sub_fails = None
    basis = "unlabeled"
    if checks:
        sub_fails, _ = stats.partition_check_fails(checks)
        n_sub_fails = len(sub_fails)
        basis = "checks"
    elif isinstance(entry.get("nfail"), int):
        n_sub_fails = int(entry["nfail"])
        basis = "nfail"
    elif isinstance(entry.get("n_submission_fails"), int):
        n_sub_fails = int(entry["n_submission_fails"])
        basis = "n_submission_fails"
    elif status in ("ACTIVE", "SUBMITTED"):
        n_sub_fails = 0
        basis = "active_status"

    is_zero_fail = n_sub_fails == 0
    is_survivor = bool(
        is_zero_fail and ((prod_val is not None and prod_val < prod_max) or (prod_val is None and status in ("ACTIVE", "SUBMITTED")))
    )
    is_non_survivor = bool(
        (n_sub_fails is not None and n_sub_fails > 0) or (prod_val is not None and prod_val >= prod_max)
    )
    return {
        "n_sub_fails": n_sub_fails,
        "prod_val": prod_val,
        "is_zero_fail": is_zero_fail,
        "is_survivor": is_survivor,
        "is_non_survivor": is_non_survivor,
        "basis": basis,
    }


def benchmark_gate_replay(
    *,
    research_dir=None,
    registry_path=None,
    pnl_dir=None,
    asof: str | None = None,
    region: str | None = None,
    track: str | None = None,
    max_ops: int = 8,
    prod_max: float = 0.70,
    include_beliefs: bool = False,
    limit: int | None = None,
) -> dict:
    """Run zero-network point-in-time Replay Benchmark over historical ledger alphas for presim_gate, prior_ranker & crowd_proxy."""
    from collections import Counter
    import math
    from pathlib import Path

    import alpha_registry
    import machine_lib as ml

    from . import consultant_scope, crowd_proxy, local_corr, pnl_snapshot, presim_gate

    rdir = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
    reg_file = Path(registry_path).expanduser().resolve() if registry_path else (rdir / "alpha-registry.jsonl")
    pdir = Path(pnl_dir).expanduser().resolve() if pnl_dir else (rdir / "pnl")
    cutoff = _parse_iso_ts(asof) if asof else None
    asof_day = cutoff.date().isoformat() if cutoff is not None else None
    reg_filter = str(region).strip().upper() if region else None

    kept: dict[str, dict] = {}
    order: list[str] = []
    first_ts_by_id: dict[str, object] = {}
    pre_asof_ids: set[str] = set()
    if reg_file.is_file():
        with reg_file.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                k = str(row.get("alpha_id") or row.get("key") or "")
                if not k or k.startswith("failure:"):
                    continue
                stamp = row.get("recorded_at") or row.get("ts")
                row_dt = None
                if stamp:
                    try:
                        row_dt = _parse_iso_ts(stamp)
                    except ValueError:
                        row_dt = None
                if row_dt is not None:
                    prev_first = first_ts_by_id.get(k)
                    if prev_first is None or row_dt < prev_first:  # type: ignore[operator]
                        first_ts_by_id[k] = row_dt
                if k not in kept:
                    order.append(k)
                kept[k] = row

    if cutoff is not None:
        for k in order:
            f_dt = first_ts_by_id.get(k)
            if f_dt is not None and f_dt < cutoff:  # type: ignore[operator]
                pre_asof_ids.add(k)

    c_state = consultant_scope.load_consultant_state(rdir)
    super_ids = frozenset(c_state.get("super_ids") or ())
    anchors_all = crowd_proxy.load_prod_anchors(rdir) or {}
    pre_asof_anchors = {}
    for aid, info in anchors_all.items():
        if not isinstance(info, dict):
            continue
        if cutoff is not None:
            upd = info.get("updated_at") or info.get("recorded_at")
            if not upd:
                continue
            try:
                if _parse_iso_ts(upd) >= cutoff:
                    continue
            except ValueError:
                continue
        pre_asof_anchors[aid] = info

    cohort: list[dict] = []
    for k in order:
        if cutoff is not None:
            f_dt = first_ts_by_id.get(k)
            if f_dt is None or f_dt < cutoff:  # type: ignore[operator]
                continue
        row = kept[k]
        aid = str(row.get("alpha_id") or "").strip()
        expr = str(row.get("expression") or row.get("expr") or "").strip()
        if not aid or not expr:
            continue
        st_str = str(row.get("status") or "").upper()
        if st_str in {"ERROR", "FAILED", "CANCELLED"}:
            continue
        extra = row.get("extra") if isinstance(row.get("extra"), dict) else {}
        atype = str(
            row.get("type")
            or extra.get("platform_type")
            or (row.get("alpha") or {}).get("type")
            or ("SUPER" if aid in super_ids else "REGULAR")
        ).upper()
        if atype == "SUPER":
            continue
        setg = dict(row.get("settings") or {})
        if ml.is_python_language(setg.get("language") or row.get("language")):
            continue
        row_reg = str(setg.get("region") or row.get("region") or "USA").upper()
        if reg_filter and row_reg != reg_filter:
            continue
        setg["region"] = row_reg
        outcome = _extract_replay_outcome(row, anchors_all, float(prod_max))
        cohort.append({
            "alpha_id": aid,
            "expression": expr,
            "settings": setg,
            "region": row_reg,
            "idea": str(row.get("idea") or "historical replay benchmark"),
            "outcome": outcome,
        })

    if limit is not None and int(limit) > 0 and len(cohort) > int(limit):
        cohort = cohort[-int(limit) :]

    split_mode = "out_of_time_asof" if cutoff is not None else "holdout_cohort"
    if not cohort:
        return {
            "mode": "gate_replay",
            "asof": asof,
            "split_mode": split_mode,
            "train_history_count": len(pre_asof_ids) if cutoff is not None else len(kept),
            "prod_max": float(prod_max),
            "cohort_size": 0,
            "survivor_count": 0,
            "zero_fail_count": 0,
            "non_survivor_count": 0,
            "presim_gate": {"survivor_recall": None, "false_rejection_rate": None, "negative_rejection_rate": None},
            "prior_ranker": {"roc_auc": None, "recall_at_top_pct": {}},
            "crowd_proxy": {"evaluated_count": 0, "survivor_recall": None, "crowded_catch_rate": None},
        }

    spec_arms = []
    holdout_sigs = set()
    by_aid: dict[str, dict] = {}
    for item in cohort:
        aid = item["alpha_id"]
        by_aid[aid] = item
        eff = {**ml.DEFAULT_SETTINGS, **item["settings"]}
        holdout_sigs.add(presim_gate._arm_exact_sig(item["expression"], eff))
        spec_arms.append({
            "label": aid,
            "expression": item["expression"],
            "idea": item["idea"],
            "settings": item["settings"],
        })

    # De-duplicate expression+settings within the replay spec itself so within-spec repeat does not
    # confound historical survivor recall when the same expression was simulated twice.
    seen_replay_sigs = set()
    unique_arms = []
    for arm, item in zip(spec_arms, cohort, strict=False):
        sig = (
            alpha_registry.expression_hash(item["expression"], "FASTEXPR"),
            str(item["settings"].get("region") or "USA").upper(),
            str(item["settings"].get("universe") or "TOP3000").upper(),
            int(item["settings"].get("delay") if item["settings"].get("delay") is not None else 1),
            str(item["settings"].get("neutralization") or "SUBINDUSTRY").upper(),
            int(item["settings"].get("decay") if item["settings"].get("decay") is not None else 8),
        )
        if sig in seen_replay_sigs:
            by_aid.pop(arm["label"], None)
            continue
        seen_replay_sigs.add(sig)
        unique_arms.append(arm)

    eval_items = [by_aid[a["label"]] for a in unique_arms]
    eval_id_set = frozenset(it["alpha_id"] for it in eval_items)
    train_history_count = (
        len(pre_asof_ids - eval_id_set)
        if cutoff is not None
        else max(0, len(set(kept) - eval_id_set))
    )
    gate_rep = presim_gate.gate_and_rank_document(
        {"arms": unique_arms},
        research_dir=rdir,
        track=track,
        max_ops=int(max_ops),
        check_beliefs=bool(include_beliefs),
        check_prior_gate=False,
        holdout_exact_sigs=holdout_sigs,
        rank_by_prior=True,
        prior_asof=asof,
        prior_exclude_ids=eval_id_set,
        prior_registry_path=reg_file,
    )
    ranked = gate_rep.get("ranked") or []
    rejected = gate_rep.get("rejected") or []
    passed_set = {str(r["label"]) for r in ranked if r.get("label")}
    rej_reason_by_id = {str(r["label"]): str(r.get("reason") or "unknown") for r in rejected if r.get("label")}

    survivors = [it for it in eval_items if it["outcome"]["is_survivor"]]
    zero_fails = [it for it in eval_items if it["outcome"]["is_zero_fail"]]
    non_survivors = [it for it in eval_items if it["outcome"]["is_non_survivor"]]

    surv_passed = [it for it in survivors if it["alpha_id"] in passed_set]
    surv_rejected = [it for it in survivors if it["alpha_id"] not in passed_set]
    false_rej_reasons = Counter(rej_reason_by_id.get(it["alpha_id"], "unknown") for it in surv_rejected)

    zf_passed = [it for it in zero_fails if it["alpha_id"] in passed_set]
    ns_rejected = [it for it in non_survivors if it["alpha_id"] not in passed_set]

    n_surv = len(survivors)
    n_zf = len(zero_fails)
    n_ns = len(non_survivors)

    # 2. Prior Ranker calibration among passed arms
    ranked_ids = [str(r["label"]) for r in ranked if r.get("label") in by_aid]
    score_by_id = {str(r["label"]): float(r.get("ucb_score") or 0.0) for r in ranked if r.get("label")}
    pos_scores = [score_by_id[it["alpha_id"]] for it in surv_passed if it["alpha_id"] in score_by_id]
    neg_scores = [score_by_id[it["alpha_id"]] for it in non_survivors if it["alpha_id"] in score_by_id]
    if not pos_scores and zf_passed:
        pos_scores = [score_by_id[it["alpha_id"]] for it in zf_passed if it["alpha_id"] in score_by_id]
    auc = _mann_whitney_auc(pos_scores, neg_scores)

    recall_top: dict[str, float | None] = {}
    n_ranked = len(ranked_ids)
    denom_rank = len(surv_passed) if surv_passed else len(zf_passed)
    target_rank_set = {it["alpha_id"] for it in (surv_passed if surv_passed else zf_passed)}
    for pct_key, frac in (("top_10_pct", 0.10), ("top_25_pct", 0.25), ("top_50_pct", 0.50)):
        if n_ranked > 0 and denom_rank > 0:
            cutoff_k = max(1, int(math.ceil(n_ranked * frac)))
            hits = sum(1 for aid in ranked_ids[:cutoff_k] if aid in target_rank_set)
            recall_top[pct_key] = round(hits / denom_rank, 4)
        else:
            recall_top[pct_key] = None

    # 3. Crowd Proxy replay over cohort members with observed PROD & cached PnL
    prod_items = [it for it in eval_items if it["outcome"]["prod_val"] is not None]
    cp_eval = 0
    cp_abs_errs: list[float] = []
    cp_sq_errs: list[float] = []
    cp_cov90_hits = 0
    cp_cov90_total = 0
    cp_low_total = 0
    cp_low_kept = 0
    cp_high_total = 0
    cp_high_caught = 0
    if prod_items and pdir.is_dir():
        prod_ids = [it["alpha_id"] for it in prod_items]
        pnl_map = pnl_snapshot.load_series_map(pdir, prod_ids, end_day=asof_day)
        bundles_by_reg: dict[str, dict] = {}
        pit_anchors_only = {
            aid: info
            for aid, info in pre_asof_anchors.items()
            if aid not in eval_id_set
        }
        for it in prod_items:
            aid = it["alpha_id"]
            series = pnl_map.get(aid)
            if not series or len(series) < 60:
                continue
            reg = it["region"]
            if reg not in bundles_by_reg:
                if cutoff is not None:
                    bundles_by_reg[reg] = crowd_proxy.load_anchor_bundle(
                        region=reg,
                        research_dir=rdir,
                        pnl_dir=pdir,
                        min_days=60,
                        end_day=asof_day,
                        anchors_override=pit_anchors_only,
                    )
                else:
                    bundles_by_reg[reg] = local_corr.load_anchor_bundle_cached(
                        region=reg, research_dir=rdir, pnl_dir=pdir, min_days=60, end_day=asof_day
                    )
            tri = crowd_proxy.triangulate_series(
                aid, series, bundles_by_reg[reg], min_overlap=60, prod_threshold=float(prod_max)
            )
            if not tri or tri.get("prod_coverage_status") == "NO_ANCHORS":
                continue
            obs_p = float(it["outcome"]["prod_val"])
            pred_p = tri.get("triangulated_prod")
            cp_eval += 1
            if isinstance(pred_p, (int, float)):
                err = abs(float(pred_p) - obs_p)
                cp_abs_errs.append(err)
                cp_sq_errs.append(err * err)
            lo90, hi90 = tri.get("pred_low_90"), tri.get("pred_high_90")
            if isinstance(lo90, (int, float)) and isinstance(hi90, (int, float)):
                cp_cov90_total += 1
                if float(lo90) - 1e-6 <= obs_p <= float(hi90) + 1e-6:
                    cp_cov90_hits += 1
            pred_crowded = bool(
                tri.get("provably_dead")
                or (isinstance(pred_p, (int, float)) and float(pred_p) >= float(prod_max) and not tri.get("virgin_unexplored"))
            )
            if obs_p < float(prod_max):
                cp_low_total += 1
                if not pred_crowded:
                    cp_low_kept += 1
            else:
                cp_high_total += 1
                if pred_crowded:
                    cp_high_caught += 1

    return {
        "mode": "gate_replay",
        "asof": asof,
        "split_mode": split_mode,
        "train_history_count": train_history_count,
        "region": reg_filter,
        "track": track or "REGULAR",
        "max_ops": int(max_ops),
        "prod_max": float(prod_max),
        "include_beliefs": bool(include_beliefs),
        "cohort_size": len(eval_items),
        "survivor_count": n_surv,
        "zero_fail_count": n_zf,
        "non_survivor_count": n_ns,
        "presim_gate": {
            "survivors_passed": len(surv_passed),
            "survivors_rejected": len(surv_rejected),
            "survivor_recall": round(len(surv_passed) / n_surv, 4) if n_surv else None,
            "false_rejection_rate": round(len(surv_rejected) / n_surv, 4) if n_surv else None,
            "false_rejections_by_reason": dict(false_rej_reasons),
            "false_rejected_ids": [it["alpha_id"] for it in surv_rejected[:25]],
            "zero_fail_recall": round(len(zf_passed) / n_zf, 4) if n_zf else None,
            "zero_fail_false_rejection_rate": round((n_zf - len(zf_passed)) / n_zf, 4) if n_zf else None,
            "non_survivors_rejected": len(ns_rejected),
            "negative_rejection_rate": round(len(ns_rejected) / n_ns, 4) if n_ns else None,
            "skip_reasons_all": gate_rep["summary"]["skip_reasons"],
        },
        "prior_ranker": {
            "prior_ranker_used": gate_rep["summary"]["prior_ranker_used"],
            "ranked_count": n_ranked,
            "roc_auc": auc,
            "recall_at_top_pct": recall_top,
        },
        "crowd_proxy": {
            "evaluated_count": cp_eval,
            "mae": round(sum(cp_abs_errs) / len(cp_abs_errs), 4) if cp_abs_errs else None,
            "rmse": round(math.sqrt(sum(cp_sq_errs) / len(cp_sq_errs)), 4) if cp_sq_errs else None,
            "interval_90_coverage": round(cp_cov90_hits / cp_cov90_total, 4) if cp_cov90_total else None,
            "survivor_recall": round(cp_low_kept / cp_low_total, 4) if cp_low_total else None,
            "false_rejection_rate": round((cp_low_total - cp_low_kept) / cp_low_total, 4) if cp_low_total else None,
            "crowded_catch_rate": round(cp_high_caught / cp_high_total, 4) if cp_high_total else None,
        },
    }


def cmd_benchmark(args, _sink):
    """CLI handler for ``benchmark``: validate frozen selection or run offline gate replay benchmark."""
    from .runtime import CliError

    if bool(getattr(args, "replay_gates", False)):
        return benchmark_gate_replay(
            registry_path=getattr(args, "registry", None),
            asof=getattr(args, "asof", None),
            region=getattr(args, "region", None),
            track=getattr(args, "track", None),
            max_ops=int(getattr(args, "max_ops", 8) or 8),
            prod_max=float(getattr(args, "prod_max", 0.70) or 0.70),
            include_beliefs=bool(getattr(args, "include_beliefs", False)),
            limit=getattr(args, "limit", None),
        )

    try:
        criteria = (refine_criteria(args.criteria) if getattr(args, "criteria", None) else None)
        ids = list(getattr(args, "ids", None) or [])
        if getattr(args, "batch", None):
            path = os.path.expanduser(args.batch)
            try:
                with open(path, encoding="utf-8") as handle:
                    document = json.load(handle)
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot read batch file {path}: {exc}") from exc
            ids.extend(row.get("alpha_id") for row in document.get("rows") or []
                       if row.get("alpha_id"))
        ids = [alpha_id for alpha_id in dict.fromkeys(ids) if alpha_id and alpha_id != "None"]
        return benchmark_rows(ids, getattr(args, "registry", None), criteria=criteria,
                              selection_path=getattr(args, "selection", None),
                              cost_bps=getattr(args, "cost_bps", None))
    except ValueError as exc:
        raise CliError(
            "INVALID_INPUT", str(exc),
            "pass --selection PATH from a training freeze (or `--replay-gates` for offline gate calibration)",
        ) from exc
