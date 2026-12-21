#!/usr/bin/env python3
"""Ridge-Regularized Quadratic Response Surface (RSM) & Constrained Pareto Optimizer.

Fits smooth, low-variance local response surfaces (2-4 continuous parameters ->
S, F, TO, CLUST, PROD) directly from wave ledgers + live check JSONs (or a generic
JSON/CSV table), selects ridge regularization via exact Hat-Matrix Leave-One-Out CV
(LOOCV), searches the constrained Pareto frontier under:
    CLUST >= 1.62,  PROD <= 0.62,  TO <= 18.0%  (all configurable via CLI)
and outputs 6-8 maximally diverse Latin Hypercube / Pareto candidate parameter points
for the next refinement wave.

100% offline. Pure NumPy. Zero HTTP calls. Zero simulations launched.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# Ultra-fast Unix-socket daemon shortcut BEFORE importing numpy
if __name__ == "__main__" and "--no-daemon" not in _sys.argv:
    _sock_p = _os.environ.get("WQ_RESEARCH_APP_SOCK") or f"/tmp/wq_research_app_{_os.getuid()}.sock"
    if _os.path.exists(_sock_p):
        try:
            import json as _j, socket as _s, struct as _st
            _c = _s.socket(_s.AF_UNIX, _s.SOCK_STREAM)
            _c.settimeout(30.0)
            _c.connect(_sock_p)
            _c.sendall((_j.dumps({"mode": "tool", "tool": "rsm_optimizer", "argv": _sys.argv[1:], "cwd": _os.getcwd()}) + "\n").encode("utf-8"))
            _hdr = b""
            while len(_hdr) < 12:
                _b = _c.recv(12 - len(_hdr))
                if not _b:
                    raise EOFError
                _hdr += _b
            _rc, _ol, _el = _st.unpack("<iII", _hdr)
            for _fd, _n in ((_sys.stdout.buffer, _ol), (_sys.stderr.buffer, _el)):
                _rem = _n
                while _rem > 0:
                    _b = _c.recv(min(65536, _rem))
                    if not _b:
                        break
                    _fd.write(_b)
                    _rem -= len(_b)
                _fd.flush()
            _c.close()
            raise SystemExit(_rc)
        except SystemExit:
            raise
        except Exception:
            pass

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

try:
    import orjson as _orjson
    _fast_loads = _orjson.loads
except Exception:
    _orjson = None
    _fast_loads = json.loads


# ---------------------------------------------------------------------------
# Parameter Extraction from Wave Ledgers + Live Check JSONs
# ---------------------------------------------------------------------------

_RE_SP = re.compile(r"(?:signed_power|power)\s*\(.*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)\s*$")
_RE_TS_DECAY = re.compile(r"ts_decay_linear\s*\([^,]+,\s*([0-9]+(?:\.[0-9]+)?)\s*\)")
_RE_SURP = re.compile(r"-\s*([0-9]*\.[0-9]+)\s*\*\s*ts_(?:mean|median|decay_linear)")


def _safe_float(v: Any) -> float:
    if v is None or isinstance(v, bool):
        return math.nan
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


def load_live_checks(check_paths: list[str]) -> dict[str, dict[str, float]]:
    """Parse live check JSONs (CLI `alpha check` format or dict-by-id format)."""
    out: dict[str, dict[str, float]] = {}
    for cp in check_paths:
        p = Path(cp).expanduser().resolve()
        if not p.is_file():
            continue
        obj = _fast_loads(p.read_bytes())
        items = []
        if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("results"), list):
            items = [(str(r["alpha_id"]), r) for r in obj["data"]["results"] if isinstance(r, dict) and r.get("alpha_id")]
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict):
                    items.append((str(k), v))
        elif isinstance(obj, list):
            items = [(str(r.get("alpha_id") or r.get("id")), r) for r in obj if isinstance(r, dict)]

        for aid, r in items:
            checks = r.get("checks") if isinstance(r.get("checks"), dict) else {}
            rec = out.setdefault(aid, {})
            for cname, key in (
                ("CLUSTER_TEST", "CLUST"),
                ("PROD_CORRELATION", "PROD"),
                ("SELF_CORRELATION", "SELF"),
                ("LOW_SHARPE", "S_chk"),
                ("LOW_FITNESS", "F_chk"),
            ):
                v = _safe_float((checks.get(cname) or {}).get("value"))
                if math.isfinite(v):
                    rec[key] = v
    return out


def extract_design_points_from_ledgers(
    ledger_paths: list[str],
    check_paths: list[str],
    *,
    expr_filter: str = "",
    expr_exclude: str = "",
    neu_filter: str = "",
) -> list[dict[str, Any]]:
    """Extract parameter + response points for one mechanism from ledgers + live check JSONs."""
    live = load_live_checks(check_paths)
    rx_inc = re.compile(expr_filter) if expr_filter else None
    rx_exc = re.compile(expr_exclude) if expr_exclude else None
    neu_u = neu_filter.upper() if neu_filter else ""

    by_id: dict[str, dict[str, Any]] = {}
    for lp in ledger_paths:
        p = Path(lp).expanduser().resolve()
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = _fast_loads(line)
            except Exception:
                continue
            aid = str(r.get("id") or r.get("alpha_id") or "")
            expr = str(r.get("expr") or r.get("expression") or "")
            if not aid or not expr:
                continue
            if rx_inc and not rx_inc.search(expr):
                continue
            if rx_exc and rx_exc.search(expr):
                continue
            neu = str(r.get("neu") or r.get("neutralization") or "").upper()
            if neu_u and neu != neu_u:
                continue

            # Extract continuous parameters
            m_sp = _RE_SP.search(expr.strip())
            sp = float(m_sp.group(1)) if m_sp else math.nan
            d_matches = [float(x) for x in _RE_TS_DECAY.findall(expr)]
            d1 = d_matches[0] if len(d_matches) >= 1 else math.nan
            d2 = d_matches[1] if len(d_matches) >= 2 else math.nan
            m_surp = _RE_SURP.search(expr)
            surp_coef = float(m_surp.group(1)) if m_surp else math.nan
            decay = _safe_float(r.get("dec") if "dec" in r else r.get("decay"))
            trunc = _safe_float(r.get("trunc") if "trunc" in r else r.get("truncation"))

            lc = live.get(aid) or {}
            to_v = _safe_float(r.get("TO") if "TO" in r else r.get("turnover"))
            if math.isfinite(to_v) and to_v <= 1.5:
                to_v *= 100.0

            by_id[aid] = {
                "alpha_id": aid,
                "tag": str(r.get("tag") or r.get("label") or ""),
                "neu": neu,
                "sp": sp,
                "decay": decay,
                "d1": d1,
                "d2": d2,
                "surp_coef": surp_coef,
                "trunc": trunc,
                "S": _safe_float(r.get("S")),
                "F": _safe_float(r.get("F")),
                "TO": to_v,
                "M": _safe_float(r.get("M")),
                "TE": _safe_float(r.get("TE")),
                "lPC": _safe_float(r.get("local_prod_est")),
                "CLUST": lc.get("CLUST", math.nan),
                "PROD": lc.get("PROD", math.nan),
                "SELF": lc.get("SELF", math.nan),
                "expr": expr,
            }
    return list(by_id.values())


# ---------------------------------------------------------------------------
# Ridge-Regularized Quadratic Response Surface Model with Exact LOOCV
# ---------------------------------------------------------------------------

class QuadraticRSM:
    """Ridge-regularized 2nd-order Response Surface Model with coded variables & exact LOOCV."""

    def __init__(self, param_names: list[str], integer_params: set[str] | None = None):
        self.param_names = list(param_names)
        self.d = len(param_names)
        self.integer_params = integer_params or set()
        self.center_: np.ndarray = np.zeros(self.d)
        self.scale_: np.ndarray = np.ones(self.d)
        self.degree_: int = 2
        self.lam_: float = 1.0
        self.coef_: np.ndarray = np.array([])
        self.cov_inv_: np.ndarray = np.array([])
        self.sigma_eps_: float = 0.0
        self.term_names_: list[str] = []
        self.loo_r2_: float = math.nan
        self.loo_rmse_: float = math.nan
        self.n_fit_: int = 0

    def _code(self, X: np.ndarray) -> np.ndarray:
        return (X - self.center_[None, :]) / self.scale_[None, :]

    def _basis(self, Z: np.ndarray, degree: int) -> tuple[np.ndarray, list[str], np.ndarray]:
        n, d = Z.shape
        cols = [np.ones(n, dtype=np.float64)]
        names = ["1"]
        pen = [0.0]  # intercept unpenalized

        for j in range(d):
            cols.append(Z[:, j])
            names.append(self.param_names[j])
            pen.append(0.20)  # linear terms light penalty

        if degree >= 2:
            for j in range(d):
                cols.append(Z[:, j] ** 2)
                names.append(f"{self.param_names[j]}^2")
                pen.append(1.0)
            for j in range(d):
                for k in range(j + 1, d):
                    cols.append(Z[:, j] * Z[:, k])
                    names.append(f"{self.param_names[j]}*{self.param_names[k]}")
                    pen.append(1.0)

        return np.column_stack(cols), names, np.array(pen, dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuadraticRSM":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X = X[ok]
        y = y[ok]
        n = len(y)
        self.n_fit_ = n
        if n < 3:
            raise ValueError(f"Need at least 3 valid design points to fit RSM, got {n}")

        # Coded scaling to [-1, 1]
        lo = X.min(axis=0)
        hi = X.max(axis=0)
        self.center_ = 0.5 * (lo + hi)
        self.scale_ = np.where((hi - lo) > 1e-9, 0.5 * (hi - lo), 1.0)
        Z = self._code(X)

        # Use full quadratic when n >= d + 3, else linear ridge
        self.degree_ = 2 if n >= self.d + 3 else 1
        Phi, names, pen = self._basis(Z, self.degree_)
        self.term_names_ = names

        # Exact Hat-Matrix LOOCV over log-grid of ridge lambda
        best_mse = float("inf")
        best_lam = 1.0
        best_w = None
        best_Ainv = None
        lam_grid = np.logspace(-3.0, 2.0, 41)

        for lam in lam_grid:
            A = Phi.T @ Phi + np.diag(lam * pen + 1e-8)
            try:
                Ainv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                continue
            w = Ainv @ (Phi.T @ y)
            yhat = Phi @ w
            # Diagonal of hat matrix H = Phi Ainv Phi^T
            h = np.einsum("ij,jk,ik->i", Phi, Ainv, Phi)
            denom = np.maximum(1.0 - h, 1e-3)
            loo_err = (y - yhat) / denom
            mse = float(np.mean(loo_err ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lam = float(lam)
                best_w = w
                best_Ainv = Ainv

        self.lam_ = best_lam
        self.coef_ = best_w
        self.cov_inv_ = best_Ainv
        resid = y - Phi @ best_w
        dof = max(1.0, n - float(np.trace(Phi @ best_Ainv @ Phi.T)))
        self.sigma_eps_ = math.sqrt(float(np.sum(resid ** 2)) / dof)
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        self.loo_rmse_ = math.sqrt(best_mse)
        self.loo_r2_ = (1.0 - (best_mse * n) / ss_tot) if ss_tot > 1e-12 else 0.0
        return self

    def predict(self, X: np.ndarray, return_std: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        Z = self._code(np.asarray(X, dtype=np.float64))
        Phi, _, _ = self._basis(Z, self.degree_)
        mean = Phi @ self.coef_
        if not return_std:
            return mean
        var = np.maximum(0.0, np.einsum("ij,jk,ik->i", Phi, self.cov_inv_, Phi))
        std = self.sigma_eps_ * np.sqrt(var)
        return mean, std

    def linear_sensitivities(self) -> dict[str, float]:
        return {self.param_names[j]: round(float(self.coef_[1 + j]), 4) for j in range(self.d)}


# ---------------------------------------------------------------------------
# Latin Hypercube Sampling & Multi-Objective Pareto Frontier Search
# ---------------------------------------------------------------------------

def latin_hypercube(n_samples: int, lo: np.ndarray, hi: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = len(lo)
    X = np.empty((n_samples, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n_samples)
        u = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / n_samples
        X[:, j] = lo[j] + u * (hi[j] - lo[j])
    return X


def pareto_non_dominated_mask(objs_to_maximize: np.ndarray) -> np.ndarray:
    """Return boolean mask of Pareto-optimal rows (all columns are to be maximized)."""
    n = objs_to_maximize.shape[0]
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_eff[i]:
            continue
        # Any point strictly better in >=1 objective and >= in all objectives dominates i
        ge = np.all(objs_to_maximize[is_eff] >= objs_to_maximize[i], axis=1)
        gt = np.any(objs_to_maximize[is_eff] > objs_to_maximize[i], axis=1)
        if np.any(ge & gt):
            is_eff[i] = False
        else:
            # Remove points dominated by i
            sub_idx = np.where(is_eff)[0]
            dom_by_i = np.all(objs_to_maximize[i] >= objs_to_maximize[sub_idx], axis=1) & \
                       np.any(objs_to_maximize[i] > objs_to_maximize[sub_idx], axis=1)
            is_eff[sub_idx[dom_by_i]] = False
    return is_eff


def select_diverse_candidates(
    X_cand: np.ndarray,
    scores: np.ndarray,
    X_existing: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    n_select: int = 8,
    min_dist_existing: float = 0.14,
    min_pair_dist: float = 0.25,
) -> list[int]:
    """Select n_select high-scoring maximally diverse points via greedy maximin distance."""
    Zc = (X_cand - center[None, :]) / scale[None, :]
    Ze = (X_existing - center[None, :]) / scale[None, :]

    # Filter out candidates almost identical to already-tested designs
    if len(Ze) > 0:
        d_ex = np.linalg.norm(Zc[:, None, :] - Ze[None, :, :], axis=2).min(axis=1)
        avail = np.where(d_ex >= min_dist_existing)[0]
        if len(avail) < n_select:
            avail = np.arange(len(Zc))
    else:
        avail = np.arange(len(Zc))

    if len(avail) == 0:
        return []

    s_avail = scores[avail]
    s_norm = (s_avail - s_avail.min()) / max(1e-9, s_avail.max() - s_avail.min())
    chosen = [int(avail[int(np.argmax(s_norm))])]
    chosen_set = set(chosen)

    while len(chosen) < min(n_select, len(avail)):
        Z_ch = Zc[chosen]
        best_idx = -1
        best_val = -1e18
        # First pass enforces strict min_pair_dist; fallback relaxes if frontier is tight
        for enforce_gap in (True, False):
            for pos, idx in enumerate(avail):
                ii = int(idx)
                if ii in chosen_set:
                    continue
                min_d = float(np.linalg.norm(Z_ch - Zc[ii], axis=1).min())
                if enforce_gap and min_d < min_pair_dist:
                    continue
                val = 0.55 * float(s_norm[pos]) + 0.45 * min(1.5, min_d)
                if val > best_val:
                    best_val = val
                    best_idx = ii
            if best_idx >= 0:
                break
        if best_idx < 0:
            break
        chosen.append(best_idx)
        chosen_set.add(best_idx)
    return chosen


# ---------------------------------------------------------------------------
# End-to-End Optimization Pipeline
# ---------------------------------------------------------------------------

def run_rsm_optimization(
    points: list[dict[str, Any]],
    param_names: list[str],
    *,
    integer_params: set[str],
    bounds_override: dict[str, tuple[float, float]] | None = None,
    min_clust: float = 1.62,
    max_prod: float = 0.62,
    max_to: float = 18.0,
    min_s: float = 1.58,
    min_f: float = 1.0,
    n_lhs: int = 6000,
    n_recommend: int = 8,
    expand_frac: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Quadratic RSM per target, search constrained Pareto front, return next-round points."""
    # Filter points with all required params finite
    valid_pts = [p for p in points if all(math.isfinite(_safe_float(p.get(k))) for k in param_names)]
    if len(valid_pts) < 4:
        raise ValueError(f"Insufficient valid points ({len(valid_pts)}) for parameters {param_names}")

    X = np.array([[float(p[k]) for k in param_names] for p in valid_pts], dtype=np.float64)
    targets = ["S", "F", "TO", "CLUST", "PROD"]
    models: dict[str, QuadraticRSM] = {}
    fit_report: dict[str, dict[str, Any]] = {}

    for t in targets:
        y = np.array([_safe_float(p.get(t)) for p in valid_pts], dtype=np.float64)
        n_ok = int(np.isfinite(y).sum())
        if n_ok < 4:
            continue
        rsm = QuadraticRSM(param_names, integer_params=integer_params).fit(X, y)
        models[t] = rsm
        fit_report[t] = {
            "n_fit": rsm.n_fit_,
            "degree": rsm.degree_,
            "ridge_lam": round(rsm.lam_, 5),
            "loo_r2": round(rsm.loo_r2_, 4),
            "loo_rmse": round(rsm.loo_rmse_, 4),
            "sensitivities": rsm.linear_sensitivities(),
        }

    # Build search box around observed points (+ mild controlled expansion)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    box_lo = lo - expand_frac * span
    box_hi = hi + expand_frac * span

    # Physical domain floors/ceilings
    domain_limits = {
        "sp": (0.8, 3.5),
        "decay": (2.0, 30.0),
        "d1": (4.0, 30.0),
        "d2": (4.0, 30.0),
        "surp_coef": (0.0, 1.0),
        "trunc": (0.02, 0.20),
    }
    for j, k in enumerate(param_names):
        if k in domain_limits:
            box_lo[j] = max(box_lo[j], domain_limits[k][0])
            box_hi[j] = min(box_hi[j], domain_limits[k][1])
        if bounds_override and k in bounds_override:
            box_lo[j], box_hi[j] = bounds_override[k]

    # Sample Latin Hypercube points & snap integer params
    X_lhs = latin_hypercube(n_lhs, box_lo, box_hi, seed=seed)
    for j, k in enumerate(param_names):
        if k in integer_params:
            X_lhs[:, j] = np.round(X_lhs[:, j])
        else:
            X_lhs[:, j] = np.round(X_lhs[:, j], 2)

    # Deduplicate snapped LHS points
    _, uniq_idx = np.unique(X_lhs, axis=0, return_index=True)
    X_lhs = X_lhs[np.sort(uniq_idx)]

    preds: dict[str, np.ndarray] = {}
    stds: dict[str, np.ndarray] = {}
    for t, m in models.items():
        mu, sd = m.predict(X_lhs, return_std=True)
        preds[t] = mu
        stds[t] = sd

    # Evaluate hard constraints
    feasible = np.ones(len(X_lhs), dtype=bool)
    if "CLUST" in preds:
        feasible &= preds["CLUST"] >= min_clust
    if "PROD" in preds:
        feasible &= preds["PROD"] <= max_prod
    if "TO" in preds:
        feasible &= preds["TO"] <= max_to
    if "S" in preds:
        feasible &= preds["S"] >= min_s
    if "F" in preds:
        feasible &= preds["F"] >= min_f

    strict_feasible_count = int(feasible.sum())
    used_soft_fallback = False

    if strict_feasible_count >= n_recommend:
        cand_idx = np.where(feasible)[0]
    else:
        used_soft_fallback = True
        # Rank by minimal total constraint violation
        viol = np.zeros(len(X_lhs), dtype=np.float64)
        if "CLUST" in preds:
            viol += np.maximum(0.0, (min_clust - preds["CLUST"]) / 0.15) ** 2
        if "PROD" in preds:
            viol += np.maximum(0.0, (preds["PROD"] - max_prod) / 0.03) ** 2
        if "TO" in preds:
            viol += np.maximum(0.0, (preds["TO"] - max_to) / 1.5) ** 2
        cand_idx = np.argsort(viol)[: max(200, n_recommend * 25)]

    # Multi-objective Pareto frontier on feasible set: max S, max F, max CLUST, min PROD, min TO
    obj_cols = []
    if "S" in preds:
        obj_cols.append(preds["S"][cand_idx])
    if "F" in preds:
        obj_cols.append(preds["F"][cand_idx])
    if "CLUST" in preds:
        obj_cols.append(preds["CLUST"][cand_idx])
    if "PROD" in preds:
        obj_cols.append(-preds["PROD"][cand_idx])
    if "TO" in preds:
        obj_cols.append(-preds["TO"][cand_idx])
    objs = np.column_stack(obj_cols)

    # Downsample if feasible set huge to keep exact Pareto fast
    if len(cand_idx) > 1500:
        # Keep top 1500 by composite utility before exact Pareto
        z_objs = (objs - objs.mean(axis=0)) / np.maximum(objs.std(axis=0), 1e-6)
        keep_sub = np.argsort(z_objs.sum(axis=1))[::-1][:1500]
        cand_idx = cand_idx[keep_sub]
        objs = objs[keep_sub]

    pf_mask = pareto_non_dominated_mask(objs)
    pf_idx = cand_idx[pf_mask]

    # Composite desirability score along the Pareto frontier (with mild risk-aversion on extrapolation SE)
    comp = np.zeros(len(pf_idx), dtype=np.float64)
    if "F" in preds:
        comp += 1.6 * preds["F"][pf_idx]
    if "S" in preds:
        comp += 0.9 * preds["S"][pf_idx]
    if "CLUST" in preds:
        comp += 2.0 * np.minimum(preds["CLUST"][pf_idx] - 0.35 * stds["CLUST"][pf_idx] - min_clust, 0.35)
    if "PROD" in preds:
        comp += 8.0 * (max_prod - (preds["PROD"][pf_idx] + 0.35 * stds["PROD"][pf_idx]))
    if "TO" in preds:
        comp += 0.12 * (max_to - preds["TO"][pf_idx])

    ref_model = next(iter(models.values()))
    sel_local = select_diverse_candidates(
        X_lhs[pf_idx], comp, X, ref_model.center_, ref_model.scale_,
        n_select=n_recommend, min_dist_existing=0.14,
    )
    rec_idx = pf_idx[sel_local]

    recommendations = []
    for ii in rec_idx:
        params_dict = {
            k: (int(round(X_lhs[ii, j])) if k in integer_params else round(float(X_lhs[ii, j]), 2))
            for j, k in enumerate(param_names)
        }
        row = {"params": params_dict, "feasible": bool(feasible[ii])}
        for t in targets:
            if t in preds:
                row[f"pred_{t}"] = round(float(preds[t][ii]), 4 if t == "PROD" else 3)
                row[f"se_{t}"] = round(float(stds[t][ii]), 4 if t == "PROD" else 3)
        recommendations.append(row)

    # Sort final recommendations by pred_F + bonus for lower PROD & higher CLUST
    recommendations.sort(
        key=lambda r: (
            r.get("pred_F", 0.0) * 1.5
            + (r.get("pred_CLUST", 1.6) - 1.58) * 1.5
            - (r.get("pred_PROD", 0.60) - 0.55) * 8.0
        ),
        reverse=True,
    )

    return {
        "n_observed": len(valid_pts),
        "param_names": param_names,
        "bounds": {k: [round(float(box_lo[j]), 3), round(float(box_hi[j]), 3)] for j, k in enumerate(param_names)},
        "constraints": {"CLUST_min": min_clust, "PROD_max": max_prod, "TO_max": max_to, "S_min": min_s, "F_min": min_f},
        "rsm_fits": fit_report,
        "n_lhs_evaluated": len(X_lhs),
        "n_feasible": strict_feasible_count,
        "used_soft_fallback": used_soft_fallback,
        "n_pareto": len(pf_idx),
        "observed": [
            {
                "alpha_id": p.get("alpha_id", ""),
                "tag": p.get("tag", ""),
                "params": {k: p[k] for k in param_names},
                **{t: (round(float(p[t]), 4) if math.isfinite(_safe_float(p.get(t))) else None) for t in targets},
            }
            for p in valid_pts
        ],
        "recommendations": recommendations,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_table(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, list) else (obj.get("points") or obj.get("rows") or [])
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rsm_optimizer.py",
        description="Ridge-regularized Quadratic Response Surface (RSM) & Constrained Pareto Hyperparameter Optimizer.",
    )
    p.add_argument("--ledgers", nargs="*", default=[], help="Wave ledger JSONL files.")
    p.add_argument("--checks", nargs="*", default=[], help="Live check JSON files (for CLUST & PROD).")
    p.add_argument("--table", default="", help="Optional generic JSON/CSV table of design points instead of --ledgers.")
    p.add_argument("--filter", default="", help="Regex filter on expression when reading --ledgers.")
    p.add_argument("--exclude-expr", default="", help="Regex exclusion on expression (e.g. '1\\.3 \\*|zscore\\(ts_decay').")
    p.add_argument("--neu", default="", help="Optional neutralization filter (e.g. COUNTRY).")
    p.add_argument("--params", default="", help="Comma-separated parameter names (auto-detected if omitted).")
    p.add_argument("--int-params", default="decay,d1,d2", help="Comma-separated integer-snapped parameter names.")
    p.add_argument("--min-clust", type=float, default=1.62, help="Constraint: CLUST >= value (default: 1.62).")
    p.add_argument("--max-prod", type=float, default=0.62, help="Constraint: PROD <= value (default: 0.62).")
    p.add_argument("--max-to", type=float, default=18.0, help="Constraint: TO%% <= value (default: 18.0).")
    p.add_argument("--min-s", type=float, default=1.58, help="Constraint: S >= value (default: 1.58).")
    p.add_argument("--min-f", type=float, default=1.0, help="Constraint: F >= value (default: 1.0).")
    p.add_argument("--n-recommend", type=int, default=8, help="Number of Pareto/LHS candidate points (default: 8).")
    p.add_argument("--expand", type=float, default=0.12, help="Box expansion fraction around observed min/max (default: 0.12).")
    p.add_argument("--out-json", default="", help="Optional path to save full JSON result.")
    p.add_argument("--json", action="store_true", help="Print JSON to stdout.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.table:
        pts = _load_table(Path(args.table).expanduser().resolve())
    elif args.ledgers:
        pts = extract_design_points_from_ledgers(
            args.ledgers, args.checks,
            expr_filter=args.filter, expr_exclude=args.exclude_expr, neu_filter=args.neu,
        )
    else:
        parser.error("Provide either --ledgers or --table")

    if not pts:
        print("No design points matched the filters.", file=sys.stderr)
        return 1

    if args.params:
        param_names = [x.strip() for x in args.params.split(",") if x.strip()]
    else:
        # Auto-detect non-constant numeric parameters
        candidates = ["sp", "decay", "d1", "surp_coef", "trunc"]
        param_names = []
        for k in candidates:
            vals = [_safe_float(p.get(k)) for p in pts]
            fin = [v for v in vals if math.isfinite(v)]
            if len(fin) >= 4 and (max(fin) - min(fin)) > 1e-6:
                param_names.append(k)
        if not param_names:
            print("Could not auto-detect varying parameters; specify --params.", file=sys.stderr)
            return 1

    int_params = {x.strip() for x in args.int_params.split(",") if x.strip()}
    result = run_rsm_optimization(
        pts, param_names,
        integer_params=int_params,
        min_clust=args.min_clust, max_prod=args.max_prod, max_to=args.max_to,
        min_s=args.min_s, min_f=args.min_f,
        n_recommend=args.n_recommend, expand_frac=args.expand,
    )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"=== QUADRATIC RSM + CONSTRAINED PARETO OPTIMIZER ===")
    print(f"Observed points: {result['n_observed']} | Params: {result['param_names']} | Bounds: {result['bounds']}")
    c = result["constraints"]
    print(f"Constraints    : CLUST >= {c['CLUST_min']}, PROD <= {c['PROD_max']}, TO <= {c['TO_max']}%, S >= {c['S_min']}, F >= {c['F_min']}")
    print(f"LHS Search     : {result['n_lhs_evaluated']} points -> {result['n_feasible']} feasible "
          f"(soft_fallback={result['used_soft_fallback']}) -> {result['n_pareto']} Pareto-optimal")

    print("\n1) Observed Design Points:")
    p_hdr = " ".join(f"{k:>7}" for k in param_names)
    print(f"  {'AlphaID':<10} {p_hdr} | {'S':>5} {'F':>5} {'TO%':>5} {'CLUST':>5} {'PROD':>6}  Tag")
    for p in result["observed"]:
        p_str = " ".join(f"{p['params'][k]:>7.2f}" for k in param_names)
        def _f(v: Any, w: int, pr: int) -> str:
            return f"{v:{w}.{pr}f}" if v is not None else f"{'-':>{w}}"
        print(f"  {p['alpha_id']:<10} {p_str} | {_f(p['S'],5,2)} {_f(p['F'],5,2)} {_f(p['TO'],5,2)} "
              f"{_f(p['CLUST'],5,2)} {_f(p['PROD'],6,4)}  {p['tag'][:32]}")

    print("\n2) Fitted Quadratic RSM (Exact Hat-Matrix LOOCV):")
    print(f"  {'Target':<6} {'N':>3} {'Deg':>3} {'Lambda':>8} {'LOO_R2':>7} {'LOO_RMSE':>8}  Coded Linear Sensitivities")
    for t, st in result["rsm_fits"].items():
        sens = ", ".join(f"{k}:{v:+.3f}" for k, v in st["sensitivities"].items())
        print(f"  {t:<6} {st['n_fit']:>3} {st['degree']:>3} {st['ridge_lam']:>8.4f} {st['loo_r2']:>7.4f} {st['loo_rmse']:>8.4f}  {sens}")

    print(f"\n3) Next-Round Top {len(result['recommendations'])} Pareto/LHS Candidate Parameter Points:")
    print(f"  {'#':>2} {p_hdr} | {'pS':>5} {'pF':>5} {'pTO%':>5} {'pCLUST':>11} {'pPROD':>12} {'Feas'}")
    for i, r in enumerate(result["recommendations"], 1):
        p_str = " ".join(f"{r['params'][k]:>7.2f}" if isinstance(r["params"][k], float) else f"{r['params'][k]:>7d}"
                         for k in param_names)
        cl = f"{r['pred_CLUST']:.2f}±{r['se_CLUST']:.2f}" if "pred_CLUST" in r else "-"
        pr = f"{r['pred_PROD']:.4f}±{r['se_PROD']:.3f}" if "pred_PROD" in r else "-"
        print(f"  {i:>2} {p_str} | {r.get('pred_S',0):>5.2f} {r.get('pred_F',0):>5.2f} {r.get('pred_TO',0):>5.2f} "
              f"{cl:>11} {pr:>12} {'YES' if r['feasible'] else 'SOFT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
