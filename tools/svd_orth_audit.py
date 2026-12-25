#!/usr/bin/env python3
"""Active Book SVD Spectral Decomposition & Orthogonal Residual Auditor.

100% offline linear-algebra audit matching `research_cli.py alpha corr --vs-book`
and `alpha book-impact` PnL conventions:
  - Reads local Parquet daily PnL cache (`<research_dir>/pnl` via `pnl_store`)
  - Loads ACTIVE/SUBMITTED book membership (fast mtime-cached, avoids re-reading 468MB JSONL)
  - Performs SVD on the standardized active book PnL matrix P in R^{T x M}:
      * Top 10 PC variance explained & cumulative variance
      * Participation-ratio Effective Independent Dimension: N_eff = (sum lambda_i)^2 / sum(lambda_i^2)
      * Shannon entropy effective dimension & regional breakdown
  - Audits candidate alphas (positional IDs or `--ledger PATH --top 15`) in ~0.1s:
      * max_r (full book + closest peer + same-region max_r)
      * Ridge projection onto book subspace -> Orthogonal Residual Sharpe S_perp, R^2_book, survival S_perp/S
      * Exact marginal equal-weight portfolio Sharpe delta: dS_port_vol & dS_port_raw

100% offline. Zero HTTP calls. Zero simulations launched.
"""

from __future__ import annotations

try:
    from ._gm_common import fast_loads as _fast_loads, try_dispatch_tool as _try_dispatch_tool
except ImportError:
    from _gm_common import fast_loads as _fast_loads, try_dispatch_tool as _try_dispatch_tool

# Ultra-fast Unix-socket daemon shortcut BEFORE importing numpy/polars
if __name__ == "__main__":
    _try_dispatch_tool("svd_orth_audit", __file__, timeout=30.0)

import argparse
from collections import OrderedDict, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pnl_panel
import pnl_store
import research_paths
from research_app import local_corr

_MAX_SVD_MEMO = 32


def _write_text_atomic(path: Path, text: str) -> None:
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        tmp.replace(path)
    except OSError:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Fast Cached Active Book Metadata
# ---------------------------------------------------------------------------

def _mtime_sig(path: Path) -> list[Any]:
    try:
        st = path.stat()
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return [0, 0]


def load_active_book_meta_fast(research_dir: Path) -> dict[str, dict[str, Any]]:
    """Load ACTIVE/SUBMITTED book meta in <0.05s via mtime-keyed cache or unified parquet."""
    reg_path = research_dir / "alpha-registry.jsonl"
    snap_path = research_dir / "alpha-registry.jsonl.platform.json"
    cache_path = research_dir / "cache" / "active_book_meta_cache.json"
    unified_path = research_dir / "cache" / "sim_history_unified.parquet"

    sig = {"reg": _mtime_sig(reg_path), "snap": _mtime_sig(snap_path)}
    if cache_path.is_file():
        try:
            obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if obj.get("sig") == sig and isinstance(obj.get("meta"), dict) and obj["meta"]:
                return obj["meta"]
        except Exception:
            pass

    # Fast path: if unified parquet is newer than or equal to registry & snapshot, extract from parquet!
    meta: dict[str, dict[str, Any]] = {}
    if unified_path.is_file():
        u_mt = _mtime_sig(unified_path)[0]
        if u_mt >= max(sig["reg"][0], sig["snap"][0]):
            try:
                df = pl.read_parquet(
                    unified_path,
                    columns=["alpha_id", "status", "is_submitted", "region", "primary_dataset", "sharpe", "fitness"],
                ).filter(pl.col("is_submitted"))
                for r in df.to_dicts():
                    meta[r["alpha_id"]] = {
                        "alpha_id": r["alpha_id"],
                        "status": r["status"],
                        "region": str(r["region"] or "").upper() or None,
                        "dataset": r.get("primary_dataset") or "",
                        "sharpe": r.get("sharpe"),
                        "fitness": r.get("fitness"),
                    }
            except Exception:
                meta = {}

    if not meta:
        meta = local_corr._read_active_book_meta(research_dir)

    _write_text_atomic(cache_path, json.dumps({"sig": sig, "meta": meta}, ensure_ascii=False))
    return meta


def read_pnl_fast_manifest(pnl_dir: Path, alpha_ids: list[str]) -> dict[str, dict[str, float]]:
    """Fast read-only Polars loader honoring pnl_store's meta.sqlite manifest (~0.2s for 150 alphas)."""
    db_path = pnl_dir / "meta.sqlite"
    if not db_path.is_file():
        return pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=alpha_ids)
    ids = list(dict.fromkeys(alpha_ids))
    if not ids:
        return {}
    by_ref: dict[str, list[str]] = defaultdict(list)
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        for off in range(0, len(ids), 500):
            batch = ids[off:off + 500]
            qs = ",".join("?" for _ in batch)
            for aid, ref in con.execute(f"SELECT alpha_id, delta_file FROM pnl_evidence WHERE alpha_id IN ({qs})", batch):
                by_ref[ref or ""].append(aid)
        con.close()
    except sqlite3.Error:
        return pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=alpha_ids)

    out: dict[str, dict[str, float]] = {}
    for ref, ref_ids in by_ref.items():
        if not ref:
            pp = pnl_dir / "base.parquet"
        elif ref.startswith("base-"):
            pp = pnl_dir / ref
        else:
            pp = pnl_dir / "deltas" / ref
        if not pp.is_file():
            continue
        try:
            frame = (
                pl.scan_parquet(pp)
                .filter(pl.col("alpha_id").is_in(ref_ids) & pl.col("pnl").is_finite())
                .select("alpha_id", "day", "pnl")
                .collect()
            )
            if frame.is_empty():
                continue
            for key, sub in frame.partition_by("alpha_id", as_dict=True, maintain_order=False).items():
                aid = key[0] if isinstance(key, tuple) else key
                days = sub.get_column("day").to_list()
                pnls = sub.get_column("pnl").to_list()
                if days:
                    out[aid] = dict(zip(days, pnls))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Book Matrix Construction & SVD Engine
# ---------------------------------------------------------------------------

def _sharpe_vec(v: np.ndarray) -> tuple[float, float, float]:
    return pnl_panel.series_sample_stats(v, std_eps=1e-12)


class BookSVDEngine:
    """Precomputed active book daily PnL panel & SVD spectral engine."""

    def __init__(
        self,
        book_ids: list[str],
        book_meta: dict[str, dict[str, Any]],
        series_map: dict[str, dict[str, float]],
        min_book_days: int = 60,
        region_filter: str | None = None,
    ):
        self.region_filter = region_filter.upper() if region_filter else None
        kept = []
        for aid in sorted(book_ids):
            smap = series_map.get(aid)
            if not smap or len(smap) < min_book_days:
                continue
            reg = (book_meta.get(aid) or {}).get("region")
            if self.region_filter and str(reg or "").upper() != self.region_filter:
                continue
            kept.append(aid)

        self.book_ids = kept
        self.book_meta = book_meta
        self.series_map = {aid: series_map[aid] for aid in kept}
        self.n_book = len(kept)
        if self.n_book == 0:
            raise ValueError("No active book alphas with cached PnL matched filters.")

        panel = pnl_panel.build_book_panel(
            kept,
            self.series_map,
            std_eps=1e-12,
            compute_common=True,
            compute_standardized=True,
        )
        self.dates = panel.dates
        self.date_to_idx = panel.date_to_idx
        self.n_days = len(panel.dates)
        self.common_dates = panel.common_dates
        self.common_idx = panel.common_idx
        self.P_raw = panel.raw
        self.P_mask = panel.mask
        self.book_stds = panel.stds
        self.book_means = panel.means
        self.book_sharpes = panel.sharpes
        self.book_regions: list[str] = [
            str((book_meta.get(aid) or {}).get("region") or "UNK").upper()
            for aid in kept
        ]
        self.P_vol = panel.vol
        self.P_std = panel.std
        self.port_raw = panel.port_raw
        self.port_vol = panel.port_vol
        self.base_sharpe_raw = panel.base_sharpe_raw
        self.base_sharpe_vol = panel.base_sharpe_vol
        # Memoized (T, idxs_blake2b, excluded_col) -> pre-factored SVD + normalized slices (10x+ batch speedup)
        self._memo_lock = threading.Lock()
        self._svd_memo: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()

    @classmethod
    def from_npz_cache(
        cls,
        npz_path: Path,
        expected_sig_str: str,
        book_meta: dict[str, dict[str, Any]],
        region_filter: str | None = None,
    ) -> BookSVDEngine | None:
        """Load a precomputed BookSVDEngine snapshot from NPZ cache if its signature matches."""
        if not npz_path.is_file():
            return None
        try:
            with np.load(npz_path, allow_pickle=False) as d:
                if str(d["sig_str"].item()) != expected_sig_str:
                    return None
                rf = region_filter.upper() if region_filter else ""
                if str(d["region_filter"].item()) != rf:
                    return None
                obj = cls.__new__(cls)
                obj.region_filter = rf or None
                obj.book_ids = d["book_ids"].tolist()
                obj.book_meta = book_meta
                obj.series_map = {}
                obj.n_book = len(obj.book_ids)
                obj.dates = d["dates"].tolist()
                obj.date_to_idx = {dt: i for i, dt in enumerate(obj.dates)}
                obj.n_days = len(obj.dates)
                obj.common_dates = d["common_dates"].tolist()
                obj.common_idx = d["common_idx"]
                obj.P_raw = d["P_raw"]
                obj.P_mask = d["P_mask"]
                obj.book_stds = d["book_stds"]
                obj.book_means = d["book_means"]
                obj.book_sharpes = d["book_sharpes"]
                obj.book_regions = d["book_regions"].tolist()
                obj.P_vol = d["P_vol"]
                obj.P_std = d["P_std"]
                obj.port_raw = d["port_raw"]
                obj.port_vol = d["port_vol"]
                obj.base_sharpe_raw = float(d["base_sharpe_raw"].item())
                obj.base_sharpe_vol = float(d["base_sharpe_vol"].item())
                obj._memo_lock = threading.Lock()
                obj._svd_memo = OrderedDict()
                return obj
        except Exception:
            return None

    def save_npz_cache(self, npz_path: Path, sig_str: str) -> None:
        """Atomically persist the precomputed active-book matrices into an NPZ cache."""
        tmp: Path | None = None
        try:
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{npz_path.name}.", suffix=".npz", dir=str(npz_path.parent))
            os.close(fd)
            tmp = Path(tmp_name)
            with open(tmp, "wb") as fh:
                np.savez(
                    fh,
                    sig_str=np.array(sig_str),
                    region_filter=np.array(self.region_filter or ""),
                    book_ids=np.array(self.book_ids),
                    dates=np.array(self.dates),
                    common_dates=np.array(self.common_dates),
                    common_idx=self.common_idx,
                    P_raw=self.P_raw,
                    P_mask=self.P_mask,
                    book_stds=self.book_stds,
                    book_means=self.book_means,
                    book_sharpes=self.book_sharpes,
                    book_regions=np.array(self.book_regions),
                    P_vol=self.P_vol,
                    P_std=self.P_std,
                    port_raw=self.port_raw,
                    port_vol=self.port_vol,
                    base_sharpe_raw=np.array(self.base_sharpe_raw),
                    base_sharpe_vol=np.array(self.base_sharpe_vol),
                )
            tmp.replace(npz_path)
        except Exception:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def svd_summary(self, use_common_window: bool = False) -> dict[str, Any]:
        """Compute SVD spectrum, variance explained, N_eff, and top PC loadings."""
        if use_common_window and len(self.common_idx) >= 60:
            M = self.P_raw[self.common_idx, :].copy()
            # Re-standardize on the common window
            mu = M.mean(axis=0, keepdims=True)
            sd = M.std(axis=0, ddof=1, keepdims=True)
            sd = np.where(sd > 1e-12, sd, 1.0)
            Z = (M - mu) / sd
            t_used = Z.shape[0]
            window_desc = f"{self.common_dates[0]}..{self.common_dates[-1]} (common {t_used}d)"
        else:
            Z = self.P_std
            t_used = Z.shape[0]
            window_desc = f"{self.dates[0]}..{self.dates[-1]} (union {t_used}d)"

        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        eigvals = (S ** 2) / max(1, t_used - 1)
        tot = float(eigvals.sum())
        if tot <= 1e-15:
            return {"error": "degenerate_matrix"}

        p = eigvals / tot
        n_eff_pr = float((tot ** 2) / np.sum(eigvals ** 2))
        p_pos = p[p > 1e-15]
        n_eff_ent = float(math.exp(-np.sum(p_pos * np.log(p_pos))))

        top10 = []
        cum = 0.0
        for k in range(min(10, len(eigvals))):
            ve = float(p[k])
            cum += ve
            # Top 3 absolute loading alphas for this PC
            loadings = Vt[k]
            top_idx = np.argsort(np.abs(loadings))[::-1][:3]
            drivers = [
                f"{self.book_ids[i]}({self.book_regions[i]}:{loadings[i]:+.2f})"
                for i in top_idx
            ]
            top10.append({
                "pc": k + 1,
                "eigenvalue": round(float(eigvals[k]), 4),
                "var_explained": round(ve, 4),
                "cum_var": round(cum, 4),
                "top_drivers": drivers,
            })

        # Regional breakdown of N_eff
        reg_groups: dict[str, list[int]] = defaultdict(list)
        for j, r in enumerate(self.book_regions):
            reg_groups[r].append(j)
        reg_breakdown = {}
        for r, idxs in sorted(reg_groups.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < 2:
                reg_breakdown[r] = {"m": len(idxs), "n_eff": float(len(idxs)), "ratio": 1.0, "pc1_var": 1.0}
                continue
            Zr = Z[:, idxs]
            _, sr, _ = np.linalg.svd(Zr, full_matrices=False)
            er = (sr ** 2) / max(1, t_used - 1)
            tr = float(er.sum())
            ne = float((tr ** 2) / np.sum(er ** 2)) if tr > 1e-12 else 0.0
            reg_breakdown[r] = {
                "m": len(idxs),
                "n_eff": round(ne, 2),
                "ratio": round(ne / len(idxs), 3),
                "pc1_var": round(float(er[0] / tr), 4) if tr > 1e-12 else 0.0,
            }

        return {
            "n_book": self.n_book,
            "n_days": t_used,
            "window": window_desc,
            "base_sharpe_vol": round(self.base_sharpe_vol, 4),
            "base_sharpe_raw": round(self.base_sharpe_raw, 4),
            "n_eff_participation": round(n_eff_pr, 2),
            "n_eff_ratio": round(n_eff_pr / self.n_book, 4),
            "n_eff_entropy": round(n_eff_ent, 2),
            "top10_pcs": top10,
            "regional_breakdown": reg_breakdown,
        }

    def audit_candidate(
        self,
        alpha_id: str,
        cand_series: dict[str, float],
        *,
        ridge_alpha: float = 1.0,
        min_overlap: int = 200,
        cand_region: str | None = None,
    ) -> dict[str, Any]:
        """Compute max_r, Ridge orthogonal residual Sharpe S_perp, and marginal dS_port."""
        common_dates = [d for d in self.dates if d in cand_series]
        if len(common_dates) < min_overlap:
            return {
                "alpha_id": alpha_id,
                "status": "INSUFFICIENT_OVERLAP",
                "overlap_days": len(common_dates),
            }

        idxs = np.array([self.date_to_idx[d] for d in common_dates], dtype=np.int32)
        c = np.array([float(cand_series[d]) for d in common_dates], dtype=np.float64)
        c_mean, c_std, c_sharpe = _sharpe_vec(c)
        if c_std <= 1e-12:
            return {"alpha_id": alpha_id, "status": "CONSTANT_PNL", "overlap_days": len(common_dates)}

        # Exclude candidate itself if it happens to already be in the active book
        excl_col = -1
        for j, bid in enumerate(self.book_ids):
            if bid == alpha_id:
                excl_col = j
                break

        # Memoize book slice + SVD by (T, idxs_blake2b, excluded_col) so batch audits compute SVD ONCE!
        T = len(c)
        idxs_digest = hashlib.blake2b(np.ascontiguousarray(idxs).tobytes(), digest_size=8).digest()
        memo_key = (T, idxs_digest, excl_col)
        with self._memo_lock:
            cached = self._svd_memo.get(memo_key)
            if cached is not None:
                self._svd_memo.move_to_end(memo_key)
        if cached is None:
            keep_cols = [j for j in range(self.n_book) if j != excl_col]
            n_b = len(keep_cols)
            if T == self.n_days and excl_col < 0:
                B_raw = self.P_raw
                B_vol = self.P_vol
                B_mu = self.book_means[None, :]
                B_sd = self.book_stds[None, :]
                valid_b = self.book_stds > 1e-12
                B_cent = self.P_std
                B_unit = self.P_vol[:, valid_b]
                pv, pr, sv0, sr0 = self.port_vol, self.port_raw, self.base_sharpe_vol, self.base_sharpe_raw
            else:
                B_raw = self.P_raw[idxs][:, keep_cols]
                B_vol = self.P_vol[idxs][:, keep_cols]
                B_mu = B_raw.mean(axis=0, keepdims=True)
                B_sd = B_raw.std(axis=0, ddof=1, keepdims=True)
                valid_b = B_sd[0] > 1e-12
                B_cent = np.zeros_like(B_raw)
                B_cent[:, valid_b] = (B_raw[:, valid_b] - B_mu[:, valid_b]) / B_sd[:, valid_b]
                B_unit = B_raw[:, valid_b] / B_sd[:, valid_b]
                pv = B_vol.mean(axis=1)
                pr = B_raw.mean(axis=1)
                _, _, sv0 = _sharpe_vec(pv)
                _, _, sr0 = _sharpe_vec(pr)
            b_ids = [self.book_ids[j] for j in keep_cols]
            b_regs = [self.book_regions[j] for j in keep_cols]
            X_c = B_cent[:, valid_b]
            U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
            reg_col_map: dict[str, list[int]] = defaultdict(list)
            for j, r in enumerate(b_regs):
                reg_col_map[r].append(j)
            reg_pv_map: dict[str, tuple[np.ndarray, float]] = {}
            for r, rcols in reg_col_map.items():
                if len(rcols) >= 3:
                    pvr = B_vol[:, rcols].mean(axis=1)
                    _, _, srv0 = _sharpe_vec(pvr)
                    reg_pv_map[r] = (pvr, srv0)
            cached = (n_b, b_ids, b_regs, B_cent, B_unit, U, S, Vt, pv, pr, sv0, sr0, reg_col_map, reg_pv_map)
            with self._memo_lock:
                existing = self._svd_memo.get(memo_key)
                if existing is not None:
                    cached = existing
                else:
                    self._svd_memo[memo_key] = cached
                self._svd_memo.move_to_end(memo_key)
                while len(self._svd_memo) > _MAX_SVD_MEMO:
                    self._svd_memo.popitem(last=False)

        n_b, b_ids, b_regs, B_cent, B_unit, U, S, Vt, pv, pr, sv0, sr0, reg_col_map, reg_pv_map = cached

        # 1. Exact Pearson correlations vs every active book alpha
        c_cent = (c - c_mean) / c_std
        corrs = (B_cent.T @ c_cent) / (T - 1)
        corrs = np.clip(corrs, -1.0, 1.0)

        best_i = int(np.argmax(np.abs(corrs)))
        max_r = float(corrs[best_i])
        closest_id = b_ids[best_i]
        closest_reg = b_regs[best_i]

        max_r_reg = None
        closest_reg_id = None
        if cand_region:
            reg_u = cand_region.upper()
            reg_idxs = reg_col_map.get(reg_u)
            if reg_idxs:
                r_sub = corrs[reg_idxs]
                bi = int(np.argmax(np.abs(r_sub)))
                max_r_reg = float(r_sub[bi])
                closest_reg_id = b_ids[reg_idxs[bi]]

        # 2. Ridge Projection onto Book Subspace via cached SVD
        lam = max(1e-6, ridge_alpha) * (T - 1)
        ut_y = U.T @ (c - c_mean)
        beta_valid = Vt.T @ ((S / (S ** 2 + lam)) * ut_y)
        hedged_leg = B_unit @ beta_valid
        r_perp = c - hedged_leg
        _, rp_std, s_perp = _sharpe_vec(r_perp)
        r2_book = max(0.0, 1.0 - float(np.var(r_perp, ddof=1)) / float(np.var(c, ddof=1)))
        survival = (s_perp / c_sharpe) if abs(c_sharpe) > 1e-6 else 0.0

        # 3. Exact Marginal Equal-Weight Portfolio Sharpe Delta (matches alpha book-impact)
        c_vol = c / c_std
        new_pv = (n_b * pv + c_vol) / (n_b + 1)
        new_pr = (n_b * pr + c) / (n_b + 1)
        _, _, sv1 = _sharpe_vec(new_pv)
        _, _, sr1 = _sharpe_vec(new_pr)
        rho_book_port = float(np.corrcoef(c_vol, pv)[0, 1]) if np.std(pv) > 1e-12 else 0.0

        ds_mv = (math.sqrt(sv0 ** 2 + max(0.0, s_perp) ** 2) - sv0) if s_perp > 0 else 0.0

        ds_reg_vol = None
        if cand_region:
            reg_u = cand_region.upper()
            rpv = reg_pv_map.get(reg_u)
            if rpv is not None:
                pv_r, srv0 = rpv
                n_r = len(reg_col_map[reg_u])
                new_pvr = (n_r * pv_r + c_vol) / (n_r + 1)
                _, _, srv1 = _sharpe_vec(new_pvr)
                ds_reg_vol = round(srv1 - srv0, 4)

        return {
            "alpha_id": alpha_id,
            "status": "OK",
            "overlap_days": T,
            "pnl_sharpe": round(c_sharpe, 3),
            "max_r": round(max_r, 4),
            "closest_book": f"{closest_id}({closest_reg})",
            "max_r_reg": round(max_r_reg, 4) if max_r_reg is not None else None,
            "closest_reg": closest_reg_id,
            "rho_port": round(rho_book_port, 4),
            "r2_book": round(r2_book, 4),
            "s_perp": round(s_perp, 3),
            "s_survival": round(survival, 3),
            "dS_port_vol": round(sv1 - sv0, 4),
            "dS_port_raw": round(sr1 - sr0, 4),
            "dS_reg_vol": ds_reg_vol,
            "dS_mv_upper": round(ds_mv, 4),
            "base_s_vol": round(sv0, 3),
            "new_s_vol": round(sv1, 3),
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_ledger_top(ledger_path: Path, top_n: int) -> list[dict[str, Any]]:
    rows = []
    for line in ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        aid = r.get("id") or r.get("alpha_id")
        if not aid:
            continue
        s = r.get("S") if "S" in r else (r.get("metrics") or {}).get("sharpe")
        f = r.get("F") if "F" in r else (r.get("metrics") or {}).get("fitness")
        rows.append({
            "alpha_id": str(aid),
            "tag": str(r.get("tag") or r.get("label") or ""),
            "region": str(r.get("reg") or r.get("region") or (r.get("settings") or {}).get("region") or "").upper(),
            "S": float(s) if s is not None else -99.0,
            "F": float(f) if f is not None else -99.0,
        })
    # Deduplicate by alpha_id keeping highest F
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        old = by_id.get(r["alpha_id"])
        if old is None or r["F"] > old["F"]:
            by_id[r["alpha_id"]] = r
    ranked = sorted(by_id.values(), key=lambda x: (x["F"], x["S"]), reverse=True)
    return ranked[:top_n] if top_n > 0 else ranked


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for svd_orth_audit."""
    p = argparse.ArgumentParser(
        prog="svd_orth_audit.py",
        description="Offline Active Book SVD effective dimension (N_eff) & Ridge orthogonal residual Sharpe auditor.",
    )
    p.add_argument("alpha_ids", nargs="*", help="Candidate alpha IDs to audit against the active book.")
    p.add_argument("--ledger", help="Path to a wave ledger JSONL; audits its top candidates.")
    p.add_argument("--top", type=int, default=15, help="Top N candidates to audit from --ledger (default: 15).")
    p.add_argument("--book-svd", action="store_true", help="Print full Active Book SVD spectrum & N_eff report.")
    p.add_argument("--region", default="", help="Optional region filter for the active book (e.g. GLB, EUR, USA).")
    p.add_argument("--cand-region", default="", help="Candidate region for same-region max_r and dS_reg_vol.")
    p.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge regularization lambda on book correlation matrix (default: 1.0).")
    p.add_argument("--min-overlap", type=int, default=200, help="Minimum overlapping days (default: 200).")
    p.add_argument("--json", action="store_true", help="Output JSON.")
    return p


_MEM_SVD_LOCK = threading.RLock()
_MEM_SVD: dict[Any, Any] = {}
_MAX_SVD_WORKSPACES = 8


def clear_memory_caches() -> None:
    """Clear process-local SVD engine and candidate PnL caches."""
    with _MEM_SVD_LOCK:
        _MEM_SVD.clear()


def _get_engine_cached(rdir: Path, region_filter: str | None) -> tuple[BookSVDEngine, dict[str, dict[str, Any]], str]:
    rdir_key = str(rdir.resolve())
    pnl_dir = rdir / "pnl"
    book_meta = load_active_book_meta_fast(rdir)
    book_ids = sorted(book_meta.keys())
    pnl_meta_sig = _mtime_sig(pnl_dir / "meta.sqlite")
    book_sig = {"book_ids": book_ids, "pnl_meta": pnl_meta_sig}
    sig_str = json.dumps(book_sig, separators=(",", ":"))
    reg_key = (region_filter or "ALL").upper()
    eng_key = ("eng", rdir_key, reg_key)
    svd_u_key = ("svd_u", rdir_key, reg_key)
    svd_c_key = ("svd_c", rdir_key, reg_key)

    with _MEM_SVD_LOCK:
        hit = _MEM_SVD.get(eng_key)
        if hit is not None and hit[0] == sig_str:
            return hit[1], book_meta, sig_str

    book_pnl_cache = rdir / "cache" / "active_book_pnl_cache.json"
    book_npz_cache = rdir / "cache" / f"active_book_svd_cache_{reg_key}.npz"
    engine = BookSVDEngine.from_npz_cache(
        book_npz_cache, sig_str, book_meta, region_filter=region_filter or None,
    )
    if engine is None:
        series_map: dict[str, dict[str, float]] = {}
        book_loaded_from_cache = False
        if book_pnl_cache.is_file():
            try:
                cached = _fast_loads(book_pnl_cache.read_bytes())
                if cached.get("sig") == book_sig and isinstance(cached.get("series"), dict):
                    series_map.update(cached["series"])
                    book_loaded_from_cache = True
            except Exception:
                pass
        if not book_loaded_from_cache:
            book_series = read_pnl_fast_manifest(pnl_dir, book_ids)
            series_map.update(book_series)
            _write_text_atomic(
                book_pnl_cache,
                json.dumps({"sig": book_sig, "series": book_series}, separators=(",", ":")),
            )
        engine = BookSVDEngine(
            book_ids, book_meta, series_map, min_book_days=60,
            region_filter=region_filter or None,
        )
        engine.save_npz_cache(book_npz_cache, sig_str)

    # Precompute full-window SVD summary and memoize full-book Ridge SVD for instant queries
    svd_u = engine.svd_summary(use_common_window=False)
    svd_c = engine.svd_summary(use_common_window=True)
    with _MEM_SVD_LOCK:
        _MEM_SVD[eng_key] = (sig_str, engine)
        _MEM_SVD[svd_u_key] = (sig_str, svd_u)
        _MEM_SVD[svd_c_key] = (sig_str, svd_c)
        if len(_MEM_SVD) > _MAX_SVD_WORKSPACES * 12:
            for k in list(_MEM_SVD.keys())[: len(_MEM_SVD) - _MAX_SVD_WORKSPACES * 8]:
                _MEM_SVD.pop(k, None)
    return engine, book_meta, sig_str


def warm_memory_caches(rdir: Path) -> None:
    """Pre-warm the default active-book SVD engine and summaries for a workspace."""
    _get_engine_cached(rdir, None)


def main(argv: list[str] | None = None) -> int:
    """Run the offline Active Book SVD spectral and candidate orthogonality audit CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    t0 = time.time()

    rdir = Path(research_paths.ensure_dir())
    rdir_key = str(rdir.resolve())
    pnl_dir = rdir / "pnl"
    reg_key = (args.region or "ALL").upper()
    engine, book_meta, sig_str = _get_engine_cached(rdir, args.region or None)

    # Collect candidates
    cands: list[dict[str, Any]] = []
    for aid in args.alpha_ids:
        cands.append({"alpha_id": aid, "tag": "", "region": args.cand_region.upper()})
    if args.ledger:
        cands.extend(_load_ledger_top(research_paths.resolve_request_path(args.ledger), args.top))

    seen_c = set()
    uniq_cands = []
    for c in cands:
        if c["alpha_id"] not in seen_c:
            seen_c.add(c["alpha_id"])
            uniq_cands.append(c)

    cand_key = ("cand_pnl", rdir_key)
    with _MEM_SVD_LOCK:
        cand_pnl_cache: dict[str, dict[str, float]] = _MEM_SVD.setdefault(cand_key, {})
        cand_snapshot: dict[str, dict[str, float]] = {
            c["alpha_id"]: cand_pnl_cache[c["alpha_id"]]
            for c in uniq_cands
            if c["alpha_id"] in cand_pnl_cache
        }
    cand_missing = [c["alpha_id"] for c in uniq_cands if c["alpha_id"] not in cand_snapshot]
    if cand_missing:
        fetched = read_pnl_fast_manifest(pnl_dir, cand_missing)
        cand_snapshot.update(fetched)
        with _MEM_SVD_LOCK:
            cand_pnl_cache = _MEM_SVD.setdefault(cand_key, {})
            cand_pnl_cache.update(fetched)
            # Keep in-memory candidate PnL cache bounded (~500 alphas max)
            if len(cand_pnl_cache) > 500:
                for k in list(cand_pnl_cache.keys())[:len(cand_pnl_cache) - 400]:
                    cand_pnl_cache.pop(k, None)

    show_svd = args.book_svd or (len(uniq_cands) == 0)
    svd_u_key = ("svd_u", rdir_key, reg_key)
    svd_c_key = ("svd_c", rdir_key, reg_key)
    with _MEM_SVD_LOCK:
        svd_u_hit = _MEM_SVD.get(svd_u_key)
        svd_c_hit = _MEM_SVD.get(svd_c_key)
    svd_union = (
        svd_u_hit[1]
        if (show_svd and svd_u_hit is not None and svd_u_hit[0] == sig_str)
        else (engine.svd_summary(use_common_window=False) if show_svd else None)
    )
    svd_common = (
        svd_c_hit[1]
        if (show_svd and svd_c_hit is not None and svd_c_hit[0] == sig_str)
        else (engine.svd_summary(use_common_window=True) if show_svd else None)
    )

    audit_results = []
    for c in uniq_cands:
        aid = c["alpha_id"]
        smap = cand_snapshot.get(aid)
        if not smap:
            audit_results.append({"alpha_id": aid, "tag": c["tag"], "status": "MISSING_PNL"})
            continue
        res = engine.audit_candidate(
            aid, smap, ridge_alpha=args.ridge_alpha, min_overlap=args.min_overlap,
            cand_region=c["region"] or (args.cand_region.upper() or None),
        )
        res["tag"] = c["tag"]
        audit_results.append(res)

    elapsed = round(time.time() - t0, 3)

    if args.json:
        print(json.dumps({
            "elapsed_sec": elapsed,
            "svd_union": svd_union,
            "svd_common": svd_common,
            "audits": audit_results,
        }, ensure_ascii=False, indent=2))
        return 0

    if show_svd and svd_union and svd_common:
        print(f"=== ACTIVE BOOK SVD SPECTRAL REPORT (M={engine.n_book}, elapsed={elapsed:.2f}s) ===")
        for label, s in (("Full Union Window", svd_union), ("Strict Common Window", svd_common)):
            print(f"\n[{label}] {s['window']}")
            print(f"  Equal-Weight Book Sharpe : vol={s['base_sharpe_vol']:.3f}, raw={s['base_sharpe_raw']:.3f}")
            print(f"  Effective Dimension N_eff: {s['n_eff_participation']:.2f} / {s['n_book']} "
                  f"({s['n_eff_ratio']:.1%} independence) | Entropy N_eff={s['n_eff_entropy']:.2f}")
            print(f"  {'PC':>3} {'Eigenval':>8} {'VarExp':>8} {'CumVar':>8}  Top Loading Book Alphas")
            for pc in s["top10_pcs"]:
                print(f"  PC{pc['pc']:<2} {pc['eigenvalue']:>8.3f} {pc['var_explained']:>7.2%} {pc['cum_var']:>7.2%}  {', '.join(pc['top_drivers'])}")
        print("\n  Regional Independent Dimension Breakdown (Common Window):")
        for reg, st in svd_common["regional_breakdown"].items():
            print(f"    {reg:<5}: M={st['m']:>3} | N_eff={st['n_eff']:>5.2f} ({st['ratio']:>5.1%}) | PC1={st['pc1_var']:>5.1%}")

    if audit_results:
        print(f"\n=== ORTHOGONAL RESIDUAL AUDIT (vs M={engine.n_book} active book, ridge_alpha={args.ridge_alpha}, elapsed={elapsed:.2f}s) ===")
        print(f"{'AlphaID':<10} {'Days':>5} {'S_pnl':>6} {'max_r':>6} {'ClosestBook':<15} {'R2_bk':>6} "
              f"{'S_perp':>7} {'Surv':>5} {'dS_vol':>7} {'dS_raw':>7} {'dS_reg':>7} {'Tag'}")
        print("-" * 120)
        for r in audit_results:
            if r["status"] != "OK":
                print(f"{r['alpha_id']:<10} {r['status']:<60} {r.get('tag','')}")
                continue
            dsr = f"{r['dS_reg_vol']:+.4f}" if r.get("dS_reg_vol") is not None else "    -  "
            print(f"{r['alpha_id']:<10} {r['overlap_days']:>5} {r['pnl_sharpe']:>6.2f} {r['max_r']:>+6.3f} "
                  f"{r['closest_book'][:15]:<15} {r['r2_book']:>6.3f} {r['s_perp']:>+7.2f} {r['s_survival']:>5.2f} "
                  f"{r['dS_port_vol']:>+7.4f} {r['dS_port_raw']:>+7.4f} {dsr:>7} {r.get('tag','')[:28]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
