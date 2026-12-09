"""Offline PROD-crowding proxy (regional PnL PCA + PROD anchors) and dead-signal resurrection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

import machine_lib as ml
import pnl_store
import research_paths

from .runtime import CliError, with_session


ANCHORS_FILENAME = "prod-anchors.json"


def anchors_path(research_dir=None):
    """Return path to the workspace-local PROD anchor calibration file."""
    base = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    return base / ANCHORS_FILENAME


def load_prod_anchors(research_dir=None):
    """Load recorded UI/API PROD correlation anchors from the research directory."""
    path = anchors_path(research_dir)
    if not path.exists():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    anchors = doc.get("anchors") if isinstance(doc, dict) else None
    return dict(anchors) if isinstance(anchors, dict) else {}


def save_prod_anchors(anchors, research_dir=None):
    """Persist PROD correlation anchors atomically into the research directory."""
    path = anchors_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchors": dict(sorted(anchors.items())),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def record_prod_anchor(
    alpha_id,
    max_prod,
    *,
    min_prod=None,
    tail_bins=None,
    region=None,
    note=None,
    research_dir=None,
):
    """Record or update one observed PROD correlation anchor (from UI or archive)."""
    if not alpha_id or not str(alpha_id).strip():
        raise CliError("USAGE", "alpha_id is required when recording a PROD anchor",
                       "use `--record ALPHA_ID=0.8424`")
    try:
        max_val = float(max_prod)
    except (TypeError, ValueError) as exc:
        raise CliError("USAGE", f"invalid max_prod value {max_prod!r}",
                       "pass a float in [-1, 1], e.g. `--record RR92rlvz=0.8424`") from exc
    if not math.isfinite(max_val) or not (-1.0 <= max_val <= 1.0):
        raise CliError("USAGE", f"max_prod out of range: {max_val}",
                       "pass a correlation value between -1.0 and 1.0")
    anchors = load_prod_anchors(research_dir)
    entry = dict(anchors.get(alpha_id) or {})
    entry["max_prod"] = round(max_val, 4)
    if min_prod is not None:
        entry["min_prod"] = round(float(min_prod), 4)
    if tail_bins is not None:
        entry["tail_bins"] = dict(tail_bins)
    if region:
        entry["region"] = str(region).upper()
    if note:
        entry["note"] = str(note)
    entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    anchors[str(alpha_id)] = entry
    save_prod_anchors(anchors, research_dir)
    return entry


def import_prod_archive(archive_path, *, region=None, research_dir=None):
    """Import one ``build_prod_correlation_archive`` JSON capture into ``prod-anchors.json``."""
    path = Path(archive_path)
    if not path.exists():
        raise CliError("NOT_FOUND", f"archive file not found: {path}",
                       "pass a valid JSON path saved by `alpha prod-corr --save-archive`")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"could not parse JSON archive: {path}",
                       "ensure the file is valid JSON from `alpha prod-corr --save-archive`") from exc

    results = doc.get("results") if isinstance(doc, dict) else None
    if not isinstance(results, dict):
        raise CliError("INVALID_INPUT", "archive missing top-level `results` map",
                       "use an archive produced by `alpha prod-corr --save-archive`")

    imported = {}
    for alpha_id, captures in results.items():
        if not isinstance(captures, list) or not captures:
            continue
        raw = captures[-1].get("raw_json_response") if isinstance(captures[-1], dict) else None
        if not isinstance(raw, dict) or raw.get("max") is None:
            continue
        tail = {}
        for row in raw.get("records") or ():
            if isinstance(row, (list, tuple)) and len(row) == 3:
                lo, hi, cnt = row
                if isinstance(lo, (int, float)) and lo >= 0.699:
                    tail[f"{lo:.1f}..{hi:.1f}"] = int(cnt)
        imported[alpha_id] = record_prod_anchor(
            alpha_id,
            raw["max"],
            min_prod=raw.get("min"),
            tail_bins=tail or None,
            region=region,
            note=f"imported from {path.name}",
            research_dir=research_dir,
        )
    return imported


def _parse_id_list(values):
    """Split space- or comma-separated IDs while preserving order."""
    out = []
    for value in values or ():
        for part in str(value).replace(",", " ").split():
            if part and part not in out:
                out.append(part)
    return out


def _read_registry_meta(research_dir, candidate_ids, *, region=None):
    """Read compact metadata from ``alpha-registry.jsonl`` for candidate PnL IDs."""
    reg_path = Path(research_dir) / "alpha-registry.jsonl"
    meta = {}
    if not reg_path.exists():
        return meta
    reg_upper = str(region).upper() if region else None
    with reg_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            aid = doc.get("alpha_id")
            if not aid or aid not in candidate_ids or aid in meta:
                continue
            settings = doc.get("settings") or {}
            row_region = str(settings.get("region") or doc.get("region") or "").upper()
            if reg_upper and row_region != reg_upper:
                continue
            metrics = doc.get("metrics") or {}
            expr = doc.get("expression") or (doc.get("regular") or {}).get("code") or ""
            meta[aid] = {
                "region": row_region or None,
                "universe": settings.get("universe") or doc.get("universe"),
                "neutralization": settings.get("neutralization"),
                "decay": settings.get("decay"),
                "sharpe": metrics.get("sharpe") if metrics.get("sharpe") is not None else doc.get("sharpe"),
                "fitness": metrics.get("fitness") if metrics.get("fitness") is not None else doc.get("fitness"),
                "turnover": metrics.get("turnover") if metrics.get("turnover") is not None else doc.get("turnover"),
                "margin": metrics.get("margin") if metrics.get("margin") is not None else doc.get("margin"),
                "family": doc.get("family"),
                "expression": expr,
            }
    return meta


def _cached_pnl_ids(pnl_dir, *, min_days=1800):
    """Return alpha IDs with complete cached daily PnL of at least ``min_days`` points."""
    db_path = Path(pnl_dir) / "meta.sqlite"
    if not db_path.exists():
        return set()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT alpha_id FROM pnl_evidence WHERE complete = 1 AND COALESCE(points, 0) >= ?",
            (int(min_days),),
        ).fetchall()
    return {str(row[0]) for row in rows if row and row[0]}


def build_regional_pca_model(
    research_dir,
    *,
    region="GLB",
    min_days=1800,
    pcs=10,
    extra_ids=(),
    series_override=None,
    meta_override=None,
):
    """Build a regional Top-K PnL PCA crowding model from local Parquet PnL cache.

    Returns a dictionary containing the aligned standardized unit matrix, Top-K
    singular vectors, variance ratios, per-alpha ``r2_pca``, ``local_clones_70``,
    ``pnl_sharpe``, and registry metadata.
    """
    rdir = Path(research_dir)
    pnl_dir = rdir / "pnl"
    extra_set = set(extra_ids or ())

    if series_override is not None:
        smap = {aid: dict(vals) for aid, vals in series_override.items() if len(vals) >= min_days}
        meta = dict(meta_override or {})
    else:
        cached_ids = _cached_pnl_ids(pnl_dir, min_days=min_days)
        meta = _read_registry_meta(rdir, cached_ids, region=region)
        load_ids = sorted(set(meta.keys()) | extra_set)
        if not load_ids:
            raise CliError(
                "NOT_FOUND",
                f"no cached PnL series found for region {region} with >= {min_days} days",
                "lower --min-days or hydrate daily PnL via `alpha corr` / `act ... hydrate-pnl` first",
            )
        raw_map = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=load_ids)
        smap = {aid: vals for aid, vals in raw_map.items() if len(vals) >= min_days}
        # Backfill metadata for extra_ids that may not have been matched under the region filter.
        missing_meta = [aid for aid in extra_set if aid in smap and aid not in meta]
        if missing_meta:
            meta.update(_read_registry_meta(rdir, set(missing_meta), region=None))

    if len(smap) < 2:
        raise CliError(
            "NOT_FOUND",
            f"need at least 2 cached PnL series (>= {min_days} days) to build a crowding subspace",
            "lower --min-days or inspect another region with more cached PnL history",
        )

    # Build a common trading calendar across dates present in >= 70% of series.
    date_counts = {}
    for vals in smap.values():
        for day in vals:
            date_counts[day] = date_counts.get(day, 0) + 1
    threshold = max(2, int(math.ceil(len(smap) * 0.70)))
    dates = sorted(day for day, cnt in date_counts.items() if cnt >= threshold)
    if len(dates) < max(20, min(200, min_days)):
        dates = sorted(date_counts.keys())

    cols = sorted(smap.keys())
    mat = np.zeros((len(dates), len(cols)), dtype=np.float64)
    for j, aid in enumerate(cols):
        vals = smap[aid]
        for i, day in enumerate(dates):
            v = vals.get(day)
            if v is not None:
                mat[i, j] = float(v)

    means = mat.mean(axis=0)
    stds = mat.std(axis=0, ddof=1)
    keep = stds > 1e-12
    if int(keep.sum()) < 2:
        raise CliError("NOT_FOUND", "cached PnL series have zero variance",
                       "check cached PnL files under the research directory")
    mat = mat[:, keep]
    means = means[keep]
    stds = stds[keep]
    cols = [c for c, ok in zip(cols, keep) if ok]

    sharpes = (means / stds) * math.sqrt(252.0)
    z = (mat - means) / stds
    norms = np.linalg.norm(z, axis=0, keepdims=True)
    z_unit = z / np.where(norms > 0, norms, 1.0)

    k = max(1, min(int(pcs), len(cols) - 1, len(dates) - 1))
    u, s_vals, _ = np.linalg.svd(z / math.sqrt(max(1, len(dates) - 1)), full_matrices=False)
    total_var = float((s_vals ** 2).sum()) or 1.0
    var_explained = [round(float((sv ** 2) / total_var), 4) for sv in s_vals[:k]]
    u_k = u[:, :k]
    proj = u_k.T @ z_unit
    r2_pca = (proj ** 2).sum(axis=0)

    corr_mat = z_unit.T @ z_unit
    np.clip(corr_mat, -1.0, 1.0, out=corr_mat)
    clones_70 = (np.abs(corr_mat) >= 0.70).sum(axis=1) - 1
    col_idx = {aid: idx for idx, aid in enumerate(cols)}

    return {
        "region": str(region).upper(),
        "n_days": len(dates),
        "n_alphas": len(cols),
        "pcs": k,
        "var_explained": var_explained,
        "cum_var_explained": round(sum(var_explained), 4),
        "cols": cols,
        "col_idx": col_idx,
        "sharpes": sharpes,
        "r2_pca": r2_pca,
        "clones_70": clones_70,
        "corr_mat": corr_mat,
        "meta": meta,
    }


def _classify_prod_risk(r2_val, max_proj_prod):
    """Classify estimated PROD collision risk from PCA R^2 and anchor projection."""
    if (max_proj_prod is not None and max_proj_prod >= 0.72) or r2_val >= 0.55:
        return "HIGH"
    if (max_proj_prod is not None and max_proj_prod >= 0.55) or r2_val >= 0.25:
        return "MEDIUM"
    return "LOW"


def cmd_alpha_crowd_proxy(args, _sink):
    """Score candidates on local regional PnL PCA crowding and recorded PROD anchors.

    Runs 100% offline against cached Parquet PnL unless ``--fetch-missing`` is
    explicitly enabled. Never queries BRAIN's PROD or Power Pool endpoints.
    """
    rdir = Path(research_paths.ensure_dir())
    region = str(getattr(args, "region", "GLB") or "GLB").upper()
    recorded = {}

    for item in getattr(args, "record", None) or ():
        if "=" not in str(item):
            raise CliError("USAGE", f"invalid --record entry {item!r}",
                           "use `--record ALPHA_ID=0.8424`")
        aid, raw_val = str(item).split("=", 1)
        recorded[aid.strip()] = record_prod_anchor(
            aid.strip(), raw_val.strip(),
            region=region,
            note=getattr(args, "note", None),
            research_dir=rdir,
        )

    archive_path = getattr(args, "import_archive", None)
    if archive_path:
        recorded.update(import_prod_archive(archive_path, region=region, research_dir=rdir))

    anchors = load_prod_anchors(rdir)
    target_ids = _parse_id_list(getattr(args, "alpha_id", None) or [])
    if not target_ids:
        return {
            "anchors_file": str(anchors_path(rdir)),
            "recorded_now": recorded,
            "anchors_count": len(anchors),
            "anchors": anchors,
        }

    min_days = int(getattr(args, "min_days", 1800) or 1800)
    pcs = int(getattr(args, "pcs", 10) or 10)
    suggest_partners = not bool(getattr(args, "no_partners", False))
    fetch_missing = bool(getattr(args, "fetch_missing", False))

    pnl_dir = rdir / "pnl"
    if fetch_missing:
        needed = list(dict.fromkeys([*target_ids, *anchors.keys()]))
        cached = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=needed)
        missing = [aid for aid in needed if len(cached.get(aid) or {}) < min_days]
        if missing:
            def _fetch(session):
                for aid in missing:
                    ml.fetch_daily_pnl(session, aid, cache_dir=pnl_dir, max_age_hours=720.0)
            with_session(args, _fetch)

    model = build_regional_pca_model(
        rdir,
        region=region,
        min_days=min_days,
        pcs=pcs,
        extra_ids=[*target_ids, *anchors.keys()],
    )

    col_idx = model["col_idx"]
    corr_mat = model["corr_mat"]
    r2_pca = model["r2_pca"]
    clones_70 = model["clones_70"]
    sharpes = model["sharpes"]
    cols = model["cols"]
    meta = model["meta"]

    # Pre-select low-crowding pool for de-crowding partner suggestions.
    partner_pool = [
        j for j in range(len(cols))
        if float(r2_pca[j]) <= 0.22 and abs(float(sharpes[j])) >= 1.0 and int(clones_70[j]) <= 5
    ]

    results = []
    missing_targets = []
    for aid in target_ids:
        if aid not in col_idx:
            missing_targets.append(aid)
            continue
        i = col_idx[aid]
        s_i = float(sharpes[i])
        r2_i = float(r2_pca[i])

        anchor_hits = []
        for anch_id, anch_info in anchors.items():
            if anch_id not in col_idx:
                continue
            r_val = float(corr_mat[i, col_idx[anch_id]])
            prod_v = float(anch_info["max_prod"])
            anchor_hits.append({
                "anchor_id": anch_id,
                "r": round(r_val, 4),
                "anchor_max_prod": prod_v,
                "projected_prod": round(abs(r_val) * prod_v, 4),
            })
        anchor_hits.sort(key=lambda item: item["projected_prod"], reverse=True)
        top_anchor = anchor_hits[0] if anchor_hits else None
        max_proj = top_anchor["projected_prod"] if top_anchor else None

        partners = []
        if suggest_partners:
            cand_p = []
            for j in partner_pool:
                if j == i:
                    continue
                r_ij = float(corr_mat[i, j])
                if abs(r_ij) > 0.30:
                    continue
                cand_p.append((j, r_ij))
            # combo_sharpe_50_50 and projected_prod_after_blend are display-only
            # during their phase-out. Select by absolute leg correlation.
            cand_p.sort(key=lambda item: (abs(item[1]), cols[item[0]]))
            for j, r_ij in cand_p[:3]:
                pid = cols[j]
                pmeta = meta.get(pid) or {}
                s_j = float(sharpes[j])
                sign_j = 1.0 if s_j >= 0 else -1.0
                eff_r = r_ij * sign_j
                blend_norm = math.sqrt(max(1e-9, 2.0 + 2.0 * eff_r))
                s_combo = (s_i + sign_j * s_j) / blend_norm
                r_ct = (1.0 + eff_r) / blend_norm
                # Combine both signed correlations on the same anchor before taking the magnitude.
                blend_projections = []
                for hit in anchor_hits:
                    k = col_idx[hit["anchor_id"]]
                    blend_r = (float(corr_mat[i, k]) + sign_j * float(corr_mat[j, k])) / blend_norm
                    blend_projections.append(abs(blend_r) * hit["anchor_max_prod"])
                blend_proj = max(blend_projections, default=None)
                partners.append({
                    "partner_id": pid,
                    "sign_flip": sign_j < 0,
                    "partner_sharpe": round(s_j, 2),
                    "partner_r2_pca": round(float(r2_pca[j]), 4),
                    "r_with_target": round(r_ij, 4),
                    "combo_sharpe_50_50": round(s_combo, 2),
                    "combo_r_with_target": round(r_ct, 4),
                    "projected_prod_after_blend": round(blend_proj, 4) if blend_proj is not None else None,
                    "expression": (pmeta.get("expression") or "")[:120],
                })

        results.append({
            "alpha_id": aid,
            "pnl_sharpe": round(s_i, 2),
            "r2_pca": round(r2_i, 4),
            "local_clones_70": int(clones_70[i]),
            "prod_risk_tier": _classify_prod_risk(r2_i, max_proj),
            "max_projected_prod": max_proj,
            "closest_anchor": top_anchor,
            "anchor_corrs": anchor_hits[:5],
            **({"de_crowd_partners": partners} if suggest_partners else {}),
        })

    return {
        "region": model["region"],
        "subspace": {
            "n_alphas": model["n_alphas"],
            "n_days": model["n_days"],
            "pcs": model["pcs"],
            "cum_var_explained": model["cum_var_explained"],
            "var_explained": model["var_explained"],
        },
        "anchors_file": str(anchors_path(rdir)),
        "anchors_count": len(anchors),
        **({"recorded_now": recorded} if recorded else {}),
        "candidates": results,
        "missing": missing_targets,
    }


def _upgrade_hint(meta_row, sharpe_val):
    """Suggest the highest-leverage structural upgrade for a low-crowding dead signal."""
    hints = []
    if sharpe_val < 0:
        hints.append("flip sign (-expr)")
    univ = str((meta_row or {}).get("universe") or "").upper()
    neut = str((meta_row or {}).get("neutralization") or "").upper()
    region = str((meta_row or {}).get("region") or "").upper()
    if region == "GLB" and univ and univ != "MINVOL1M":
        hints.append("upgrade universe -> MINVOL1M")
    if neut and neut != "STATISTICAL":
        hints.append("test subindustry + STATISTICAL neut")
    if not hints:
        hints.append("test ts_av_diff / decay smoothing or pair with orthogonal leg")
    return "; ".join(hints)


def cmd_alpha_resurrect(args, _sink):
    """Mine low-crowding dead/weak/flipped signals and orthogonal resurrection pairs from local PnL.

    Runs 100% offline against cached Parquet PnL and ``alpha-registry.jsonl``.
    """
    rdir = Path(research_paths.ensure_dir())
    region = str(getattr(args, "region", "GLB") or "GLB").upper()
    min_days = int(getattr(args, "min_days", 1800) or 1800)
    pcs = int(getattr(args, "pcs", 10) or 10)
    min_abs_s = float(getattr(args, "min_abs_sharpe", 0.7) or 0.7)
    max_abs_s = float(getattr(args, "max_abs_sharpe", 1.9) or 1.9)
    max_r2 = float(getattr(args, "max_r2", 0.20) or 0.20)
    max_clones = int(getattr(args, "max_clones", 5) if getattr(args, "max_clones", None) is not None else 5)
    limit = int(getattr(args, "limit", 15) or 15)
    find_pairs = bool(getattr(args, "pairs", False))
    min_combo_s = float(getattr(args, "min_combo_sharpe", 1.90) or 1.90)
    vs_ids = _parse_id_list(getattr(args, "vs_ids", None) or [])

    model = build_regional_pca_model(
        rdir,
        region=region,
        min_days=min_days,
        pcs=pcs,
        extra_ids=vs_ids,
    )
    cols = model["cols"]
    col_idx = model["col_idx"]
    sharpes = model["sharpes"]
    r2_pca = model["r2_pca"]
    clones_70 = model["clones_70"]
    corr_mat = model["corr_mat"]
    meta = model["meta"]

    solo_idxs = []
    for i, aid in enumerate(cols):
        if aid in set(vs_ids) and aid not in meta:
            continue
        s_val = float(sharpes[i])
        if min_abs_s <= abs(s_val) <= max_abs_s and float(r2_pca[i]) <= max_r2 and int(clones_70[i]) <= max_clones:
            solo_idxs.append(i)

    solo_rows = []
    for i in solo_idxs:
        aid = cols[i]
        s_val = float(sharpes[i])
        r2_val = float(r2_pca[i])
        mrow = meta.get(aid) or {}
        score = abs(s_val) / (0.10 + r2_val)
        vs_corrs = {
            vid: round(float(corr_mat[i, col_idx[vid]]), 4)
            for vid in vs_ids if vid in col_idx
        }
        solo_rows.append({
            "alpha_id": aid,
            "resurrection_score": round(score, 2),
            "pnl_sharpe": round(s_val, 2),
            "sign_flip": s_val < 0,
            "r2_pca": round(r2_val, 4),
            "local_clones_70": int(clones_70[i]),
            "universe": mrow.get("universe"),
            "neutralization": mrow.get("neutralization"),
            "decay": mrow.get("decay"),
            "margin_bp": round(float(mrow["margin"]) * 10000.0, 2) if mrow.get("margin") is not None else None,
            "upgrade_hint": _upgrade_hint(mrow, s_val),
            **({"vs_corrs": vs_corrs} if vs_corrs else {}),
            "expression": (mrow.get("expression") or "")[:160],
        })
    solo_rows.sort(key=lambda r: r["resurrection_score"], reverse=True)

    pair_rows = []
    if find_pairs and len(solo_idxs) >= 2:
        raw_pairs = []
        # Cap pair scan pool to top 200 lowest-crowding dead signals for instant execution.
        pool = sorted(solo_idxs, key=lambda idx: abs(float(sharpes[idx])) / (0.10 + float(r2_pca[idx])), reverse=True)[:200]
        for p_a in range(len(pool)):
            ia = pool[p_a]
            sa = float(sharpes[ia])
            sgn_a = 1.0 if sa >= 0 else -1.0
            for p_b in range(p_a + 1, len(pool)):
                ib = pool[p_b]
                sb = float(sharpes[ib])
                sgn_b = 1.0 if sb >= 0 else -1.0
                r_eff = float(corr_mat[ia, ib]) * sgn_a * sgn_b
                if r_eff > 0.20:
                    continue
                s_combo = (abs(sa) + abs(sb)) / math.sqrt(max(1e-9, 2.0 + 2.0 * r_eff))
                if s_combo >= min_combo_s:
                    raw_pairs.append((s_combo, ia, sa, sgn_a, ib, sb, sgn_b, r_eff))
        raw_pairs.sort(reverse=True)
        used = set()
        for s_combo, ia, sa, sgn_a, ib, sb, sgn_b, r_eff in raw_pairs:
            a_id, b_id = cols[ia], cols[ib]
            if a_id in used or b_id in used:
                continue
            used.add(a_id)
            used.add(b_id)
            ma = meta.get(a_id) or {}
            mb = meta.get(b_id) or {}
            pair_rows.append({
                "combo_sharpe": round(s_combo, 2),
                "effective_r": round(r_eff, 4),
                "leg_a": {
                    "alpha_id": a_id, "pnl_sharpe": round(sa, 2), "sign_flip": sgn_a < 0,
                    "r2_pca": round(float(r2_pca[ia]), 4), "expression": (ma.get("expression") or "")[:120],
                },
                "leg_b": {
                    "alpha_id": b_id, "pnl_sharpe": round(sb, 2), "sign_flip": sgn_b < 0,
                    "r2_pca": round(float(r2_pca[ib]), 4), "expression": (mb.get("expression") or "")[:120],
                },
            })
            if len(pair_rows) >= limit:
                break

    return {
        "region": model["region"],
        "subspace": {
            "n_alphas": model["n_alphas"],
            "n_days": model["n_days"],
            "pcs": model["pcs"],
            "cum_var_explained": model["cum_var_explained"],
        },
        "filters": {
            "min_abs_sharpe": min_abs_s,
            "max_abs_sharpe": max_abs_s,
            "max_r2": max_r2,
            "max_clones": max_clones,
        },
        "matched_solo_count": len(solo_rows),
        "solo_candidates": solo_rows[:limit],
        **({"pair_resurrections": pair_rows} if find_pairs else {}),
    }
