"""Pure-NumPy Histogram GBDT, Empirical Bayes encoders, feature builders, and UCB scoring for prior_ranker."""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import math
import os as _os
from pathlib import Path
import shutil
import stat as _stat
import subprocess
import sys as _sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import polars as pl

try:
    from ._gm_common import safe_float as _safe_float
    from ._prior_common import (
        CAT_LIST,
        CLUSTER_FRIENDLY_NEU,
        NEU_LIST,
        REGION_LIST,
        _ALPHA_BUCKET_EDGES,
        _CAT_IDX,
        _NEU_IDX,
        _REGION_IDX,
    )
except ImportError:
    from _gm_common import safe_float as _safe_float
    from _prior_common import (
        CAT_LIST,
        CLUSTER_FRIENDLY_NEU,
        NEU_LIST,
        REGION_LIST,
        _ALPHA_BUCKET_EDGES,
        _CAT_IDX,
        _NEU_IDX,
        _REGION_IDX,
    )


_NATIVE_LOCK = threading.RLock()
_NATIVE_CHECKED = False
_NATIVE_LIB: Any = None
_NATIVE_FALLBACK_DIR: Path | None = None
_NATIVE_C_SRC = Path(__file__).resolve().with_name("_hist_gbdt.c")


def _verify_and_tighten_fd(
    fd: int,
    path: Path,
    *,
    label: str,
    type_check,
    type_error: str,
    target_mode: int,
    uid: int,
) -> _os.stat_result:
    """Verify open descriptor type/owner/non-writable bits and tighten private permissions in place."""
    st = _os.fstat(fd)
    if not type_check(st.st_mode):
        raise PermissionError(type_error)
    if st.st_uid != uid:
        raise PermissionError(f"{label} {path} is owned by uid {st.st_uid}, expected {uid}")
    mode = _stat.S_IMODE(st.st_mode)
    if mode & 0o022:
        raise PermissionError(f"{label} {path} has unsafe writable permissions {oct(mode)}")
    if mode & 0o077:
        _os.fchmod(fd, target_mode)
        st = _os.fstat(fd)
        if _stat.S_IMODE(st.st_mode) & 0o077:
            raise PermissionError(
                f"{label} {path} could not be tightened to {oct(target_mode)} "
                f"(got {oct(_stat.S_IMODE(st.st_mode))})"
            )
    return st


def _open_private_dir_fd(path: Path) -> tuple[int, _os.stat_result]:
    """Create or verify a user-owned private (0o700) directory and return ``(dir_fd, stat)``."""
    uid = _os.getuid()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    flags = _os.O_RDONLY | getattr(_os, "O_DIRECTORY", 0) | getattr(_os, "O_NOFOLLOW", 0)
    try:
        fd = _os.open(path, flags)
    except OSError as exc:
        raise PermissionError(f"native cache directory {path} is not a real directory: {exc}") from exc
    try:
        st = _verify_and_tighten_fd(
            fd,
            path,
            label="native cache directory",
            type_check=_stat.S_ISDIR,
            type_error=f"native cache path {path} is not a directory",
            target_mode=0o700,
            uid=uid,
        )
        return fd, st
    except BaseException:
        _os.close(fd)
        raise


def _ensure_private_dir(path: Path) -> _os.stat_result:
    """Create or verify a user-owned private (0o700) directory without following symlinks.

    Legacy user-owned directories created under default umasks (e.g. ``0o755`` —
    not group- or world-writable) are safely tightened in place via ``fchmod`` on
    an ``O_NOFOLLOW | O_DIRECTORY`` descriptor so existing workspaces retain C99
    acceleration. Symlinks, wrong-UID directories, and group/world-writable modes
    fail closed with ``PermissionError``.
    """
    fd, st = _open_private_dir_fd(path)
    _os.close(fd)
    return st


def _open_verified_so(
    so_path: Path,
    dir_stat: _os.stat_result,
    *,
    dir_fd: int | None = None,
) -> int:
    """Open *so_path* with ``O_NOFOLLOW | O_NONBLOCK``, verify owner/type/mode, and return its fd.

    Legacy user-owned shared libraries without group/world write bits (e.g.
    ``0o755`` / ``0o644``) are tightened in place to ``0o600`` via ``fchmod``.
    Symlinks, non-regular files, wrong-UID owners, and group/world-writable files
    raise ``PermissionError``.
    """
    uid = _os.getuid()
    flags = _os.O_RDONLY | getattr(_os, "O_NOFOLLOW", 0) | getattr(_os, "O_NONBLOCK", 0)
    try:
        if dir_fd is not None:
            fd = _os.open(so_path.name, flags, dir_fd=dir_fd)
        else:
            fd = _os.open(so_path, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise PermissionError(f"native shared library {so_path} is not a regular file: {exc}") from exc
    try:
        _verify_and_tighten_fd(
            fd,
            so_path,
            label="native shared library",
            type_check=_stat.S_ISREG,
            type_error=f"native shared library {so_path} is not a regular file",
            target_mode=0o600,
            uid=uid,
        )
        parent_st = _os.fstat(dir_fd) if dir_fd is not None else _os.lstat(so_path.parent)
        if (
            not _stat.S_ISDIR(parent_st.st_mode)
            or parent_st.st_uid != uid
            or (_stat.S_IMODE(parent_st.st_mode) & 0o077) != 0
            or (parent_st.st_dev, parent_st.st_ino) != (dir_stat.st_dev, dir_stat.st_ino)
        ):
            raise PermissionError(f"native cache directory {so_path.parent} changed during validation")
        return fd
    except BaseException:
        _os.close(fd)
        raise


def _native_cache_dir() -> Path:
    """Return the owner-verified private native build cache directory."""
    global _NATIVE_FALLBACK_DIR
    try:
        import research_paths
        cache_dir = Path(research_paths.cache_root()) / "native"
        _ensure_private_dir(cache_dir)
        return cache_dir
    except PermissionError:
        raise
    except Exception:
        with _NATIVE_LOCK:
            if _NATIVE_FALLBACK_DIR is not None:
                try:
                    _ensure_private_dir(_NATIVE_FALLBACK_DIR)
                    return _NATIVE_FALLBACK_DIR
                except OSError:
                    _NATIVE_FALLBACK_DIR = None
            fallback = Path(tempfile.mkdtemp(prefix="wq_native_"))
            _ensure_private_dir(fallback)
            _NATIVE_FALLBACK_DIR = fallback
            atexit.register(shutil.rmtree, str(fallback), ignore_errors=True)
            return fallback


def _load_cdll_from_fd(fd: int, so_path: Path) -> ctypes.CDLL:
    """Load an already-verified shared library descriptor via ``/proc/self/fd`` when available."""
    proc_fd = f"/proc/self/fd/{fd}"
    if _os.path.exists(proc_fd):
        return ctypes.CDLL(proc_fd)
    # Non-Linux fallback: re-verify lstat inode matches the opened fd right before dlopen.
    fd_st = _os.fstat(fd)
    path_st = _os.lstat(so_path)
    if (path_st.st_dev, path_st.st_ino) != (fd_st.st_dev, fd_st.st_ino):
        raise PermissionError(f"native shared library {so_path} changed before dlopen")
    return ctypes.CDLL(str(so_path))


def _load_native_gbdt() -> Any:
    """Compile (once per source hash) and load the optional C99+OpenMP HistGBDT shared library."""
    global _NATIVE_CHECKED, _NATIVE_LIB
    if _NATIVE_CHECKED:
        return _NATIVE_LIB
    if _os.environ.get("WQ_DISABLE_NATIVE_GBDT", "").strip().lower() in {"1", "true", "yes"}:
        with _NATIVE_LOCK:
            _NATIVE_CHECKED = True
        return None
    with _NATIVE_LOCK:
        if _NATIVE_CHECKED:
            return _NATIVE_LIB
        try:
            if not _NATIVE_C_SRC.is_file():
                return None
            gcc = shutil.which("gcc")
            if gcc is None:
                return None
            src_bytes = _NATIVE_C_SRC.read_bytes()
            digest = hashlib.sha256(src_bytes).hexdigest()[:12]
            cache_dir = _native_cache_dir()
            dir_fd, dir_stat = _open_private_dir_fd(cache_dir)
            try:
                so_path = cache_dir / f"hist_gbdt_{digest}.so"
                use_dir_fd = _os.open in _os.supports_dir_fd

                fd: int | None = None
                try:
                    fd = _open_verified_so(so_path, dir_stat, dir_fd=dir_fd if use_dir_fd else None)
                except FileNotFoundError:
                    with tempfile.TemporaryDirectory(prefix=".build_", dir=str(cache_dir)) as build_dir:
                        build_path = Path(build_dir)
                        _ensure_private_dir(build_path)
                        tmp_so = build_path / f"hist_gbdt_{digest}.so"
                        compiled = False
                        for extra in (["-fopenmp"], []):
                            proc = subprocess.run(
                                [
                                    gcc, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
                                    *extra, "-shared", "-fPIC", str(_NATIVE_C_SRC), "-lm", "-o", str(tmp_so),
                                ],
                                capture_output=True,
                                check=False,
                            )
                            if proc.returncode == 0 and tmp_so.is_file():
                                compiled = True
                                break
                        if not compiled:
                            return None
                        tmp_fd = _os.open(
                            tmp_so,
                            _os.O_RDONLY | getattr(_os, "O_NOFOLLOW", 0) | getattr(_os, "O_NONBLOCK", 0),
                        )
                        try:
                            tmp_st = _os.fstat(tmp_fd)
                            if not _stat.S_ISREG(tmp_st.st_mode) or tmp_st.st_uid != _os.getuid():
                                raise PermissionError(f"compiled native artifact {tmp_so} failed ownership validation")
                            _os.fchmod(tmp_fd, 0o600)
                        finally:
                            _os.close(tmp_fd)
                        if use_dir_fd and _os.replace in _os.supports_dir_fd:
                            _os.replace(str(tmp_so), so_path.name, dst_dir_fd=dir_fd)
                        else:
                            _ensure_private_dir(cache_dir)
                            _os.replace(tmp_so, so_path)
                    fd = _open_verified_so(so_path, dir_stat, dir_fd=dir_fd if use_dir_fd else None)

                try:
                    lib = _load_cdll_from_fd(fd, so_path)
                finally:
                    _os.close(fd)
            finally:
                _os.close(dir_fd)

            lib.apply_bins_u8.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            lib.apply_bins_u8.restype = None
            lib.fit_and_update_tree_u8.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.fit_and_update_tree_u8.restype = ctypes.c_int
            _NATIVE_LIB = lib
        except PermissionError as exc:
            _NATIVE_LIB = None
            _sys.stderr.write(f"[prior_models] native GBDT cache rejected ({exc}); falling back to NumPy\n")
        except Exception:
            _NATIVE_LIB = None
        finally:
            _NATIVE_CHECKED = True
        return _NATIVE_LIB


def _flat_to_hist_tree(
    feat: np.ndarray,
    thresh: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    val: np.ndarray,
    gain: np.ndarray,
    nid: int = 0,
) -> _HistTree:
    f = int(feat[nid])
    if f < 0:
        return _HistTree(val=float(val[nid]))
    return _HistTree(
        feat=f,
        thresh=int(thresh[nid]),
        left=_flat_to_hist_tree(feat, thresh, left, right, val, gain, int(left[nid])),
        right=_flat_to_hist_tree(feat, thresh, left, right, val, gain, int(right[nid])),
        val=float(val[nid]),
        gain=float(gain[nid]),
    )


class _HistTree:
    """Compact depth-bounded histogram decision tree with exact L2 Newton leaf weights."""

    __slots__ = ("feat", "thresh", "left", "right", "val", "gain")

    def __init__(self, feat: int = -1, thresh: int = 0, left: Any = None, right: Any = None,
                 val: float = 0.0, gain: float = 0.0):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.val = val
        self.gain = gain

    def to_dict(self) -> dict[str, Any]:
        """Serialize this histogram tree node recursively into a JSON-safe dict."""
        data: dict[str, Any] = {
            "feat": int(self.feat),
            "thresh": int(self.thresh),
            "val": float(self.val),
            "gain": float(self.gain),
        }
        if self.left is not None:
            data["left"] = self.left.to_dict()
        if self.right is not None:
            data["right"] = self.right.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _HistTree:
        """Reconstruct a histogram tree node recursively from a dict."""
        return cls(
            feat=int(data["feat"]),
            thresh=int(data["thresh"]),
            left=cls.from_dict(data["left"]) if data.get("left") is not None else None,
            right=cls.from_dict(data["right"]) if data.get("right") is not None else None,
            val=float(data["val"]),
            gain=float(data.get("gain", 0.0)),
        )


def _build_node_hists(
    Xb_cols: list[np.ndarray],
    sub_g: np.ndarray,
    sub_h: np.ndarray | None,
    idx: np.ndarray,
    n_bins: int,
    full_slice: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-feature (grad, hess, count) histograms for a tree node."""
    n_cols = len(Xb_cols)
    g_hists = np.empty((n_cols, n_bins), dtype=np.float64)
    c_hists = np.empty((n_cols, n_bins), dtype=np.int64)
    if sub_h is None:
        for ci, col in enumerate(Xb_cols):
            b = col if full_slice else col[idx]
            g_hists[ci] = np.bincount(b, weights=sub_g, minlength=n_bins)
            c_hists[ci] = np.bincount(b, minlength=n_bins)
        h_hists = c_hists.astype(np.float64)
    else:
        h_hists = np.empty((n_cols, n_bins), dtype=np.float64)
        for ci, col in enumerate(Xb_cols):
            b = col if full_slice else col[idx]
            g_hists[ci] = np.bincount(b, weights=sub_g, minlength=n_bins)
            h_hists[ci] = np.bincount(b, weights=sub_h, minlength=n_bins)
            c_hists[ci] = np.bincount(b, minlength=n_bins)
    return g_hists, h_hists, c_hists


def _fit_hist_tree(
    Xb_cols: list[np.ndarray], g: np.ndarray, h: np.ndarray | None, idx: np.ndarray,
    n_bins: int, max_depth: int, min_leaf: int, reg_lambda: float,
    col_mask: np.ndarray, gain_acc: np.ndarray, depth: int = 0,
    hists: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    full_slice: bool = False,
) -> _HistTree:
    n_node = len(idx)
    sub_g = g if full_slice else g[idx]
    G = float(sub_g.sum())
    if h is None:
        sub_h = None
        H = float(n_node)
    else:
        sub_h = h if full_slice else h[idx]
        H = float(sub_h.sum())
    leaf_val = -G / (H + reg_lambda)
    if depth >= max_depth or n_node < 2 * min_leaf or H <= 1e-12:
        return _HistTree(val=leaf_val)

    if hists is None:
        g_hists, h_hists, c_hists = _build_node_hists(
            Xb_cols, sub_g, sub_h, idx, n_bins, full_slice=full_slice,
        )
    else:
        g_hists, h_hists, c_hists = hists

    parent_score = (G * G) / (H + reg_lambda)
    GL = np.cumsum(g_hists, axis=1)[:, :-1]
    HL = np.cumsum(h_hists, axis=1)[:, :-1]
    CL = np.cumsum(c_hists, axis=1)[:, :-1]
    GR = G - GL
    HR = H - HL
    CR = n_node - CL

    valid = (CL >= min_leaf) & (CR >= min_leaf) & (HL > 1e-12) & (HR > 1e-12)
    if not valid.any():
        return _HistTree(val=leaf_val)

    gains = (GL * GL) / (HL + reg_lambda) + (GR * GR) / (HR + reg_lambda) - parent_score
    gains = np.where(valid, gains, -1.0)
    flat_best = int(np.argmax(gains))
    best_ci, best_bin = divmod(flat_best, n_bins - 1)
    best_gain = float(gains[best_ci, best_bin])
    if best_gain <= 1e-7:
        return _HistTree(val=leaf_val)

    best_feat = int(col_mask[best_ci])
    gain_acc[best_feat] += best_gain
    split_col = Xb_cols[best_ci]
    mask_l = (split_col <= best_bin) if full_slice else (split_col[idx] <= best_bin)
    idx_l = idx[mask_l]
    idx_r = idx[~mask_l]

    next_depth = depth + 1
    can_split_l = next_depth < max_depth and len(idx_l) >= 2 * min_leaf
    can_split_r = next_depth < max_depth and len(idx_r) >= 2 * min_leaf

    hists_l: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    hists_r: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if can_split_l or can_split_r:
        # Sibling histogram subtraction: build only the smaller child and subtract from parent.
        if len(idx_l) <= len(idx_r):
            hists_l = _build_node_hists(
                Xb_cols, g[idx_l], None if h is None else h[idx_l], idx_l, n_bins,
            )
            if can_split_r:
                hists_r = (
                    g_hists - hists_l[0],
                    np.maximum(h_hists - hists_l[1], 0.0),
                    np.maximum(c_hists - hists_l[2], 0),
                )
        else:
            hists_r = _build_node_hists(
                Xb_cols, g[idx_r], None if h is None else h[idx_r], idx_r, n_bins,
            )
            if can_split_l:
                hists_l = (
                    g_hists - hists_r[0],
                    np.maximum(h_hists - hists_r[1], 0.0),
                    np.maximum(c_hists - hists_r[2], 0),
                )

    left = _fit_hist_tree(
        Xb_cols, g, h, idx_l, n_bins, max_depth, min_leaf, reg_lambda,
        col_mask, gain_acc, next_depth, hists=hists_l,
    )
    right = _fit_hist_tree(
        Xb_cols, g, h, idx_r, n_bins, max_depth, min_leaf, reg_lambda,
        col_mask, gain_acc, next_depth, hists=hists_r,
    )
    return _HistTree(feat=best_feat, thresh=best_bin, left=left, right=right, val=leaf_val, gain=best_gain)


def _predict_hist_tree(tree: _HistTree, Xb: np.ndarray | list[np.ndarray], n_rows: int | None = None) -> np.ndarray:
    cols = Xb if isinstance(Xb, list) else None
    n = n_rows if n_rows is not None else (len(cols[0]) if cols else Xb.shape[0])
    out = np.empty(n, dtype=np.float64)
    stack = [(tree, np.arange(n, dtype=np.int32))]
    while stack:
        node, idx = stack.pop()
        if node.feat < 0 or len(idx) == 0:
            out[idx] = node.val
        else:
            m = (cols[node.feat][idx] <= node.thresh) if cols is not None else (Xb[idx, node.feat] <= node.thresh)
            if m.any():
                stack.append((node.left, idx[m]))
            if (~m).any():
                stack.append((node.right, idx[~m]))
    return out


class NumpyHistGBDT:
    """Fast Pure-NumPy Histogram GBDT supporting LogLoss classification and MSE regression,
    with split-gain feature importance and split-ensemble epistemic variance estimation."""

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 80,
        max_depth: int = 4,
        lr: float = 0.08,
        reg_lambda: float = 5.0,
        min_leaf: int = 25,
        n_bins: int = 31,
        subsample: float = 0.8,
        colsample: float = 0.8,
        seed: int = 42,
    ):
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.edges_: list[np.ndarray] = []
        self.init_score_: float = 0.0
        self.trees_: list[_HistTree] = []
        self.feature_importances_: np.ndarray = np.array([])
        self._compiled_len_: int = -1
        self._c_depth: int = 0
        self._c_F: np.ndarray | None = None
        self._c_TH: np.ndarray | None = None
        self._c_L: np.ndarray | None = None
        self._c_R: np.ndarray | None = None
        self._c_V: np.ndarray | None = None
        self._c_tidx: np.ndarray | None = None

    def _bin_dtype(self) -> np.dtype:
        return np.dtype(np.uint8) if self.n_bins < 255 else np.dtype(np.int16)

    def _apply_bins_native(self, X: np.ndarray, lib: Any) -> np.ndarray:
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X_c.shape
        Xb = np.empty((n, d), dtype=np.uint8, order="F")
        if n == 0 or d == 0:
            return Xb
        edge_lens = np.array([len(e) for e in self.edges_], dtype=np.int32)
        edge_offs = np.empty(d, dtype=np.int32)
        pos = 0
        for j, ln in enumerate(edge_lens):
            edge_offs[j] = pos
            pos += int(ln)
        edges_flat = (
            np.ascontiguousarray(np.concatenate(self.edges_), dtype=np.float64)
            if pos > 0
            else np.zeros(1, dtype=np.float64)
        )
        lib.apply_bins_u8(
            X_c.ctypes.data, int(n), int(d),
            edges_flat.ctypes.data, edge_offs.ctypes.data, edge_lens.ctypes.data,
            int(self.n_bins), Xb.ctypes.data,
        )
        return Xb

    def _fit_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]

        def _col_edges(j: int) -> np.ndarray:
            col = X[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) == 0:
                return np.array([0.0], dtype=np.float64)
            edges = np.unique(np.quantile(fin, qs))
            if len(edges) == 0:
                return np.array([float(fin[0])], dtype=np.float64)
            return edges

        if n >= 4096 and d >= 8:
            workers = min(4, _os.cpu_count() or 2)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                self.edges_ = list(ex.map(_col_edges, range(d)))
        else:
            self.edges_ = [_col_edges(j) for j in range(d)]

        lib = _load_native_gbdt() if self.n_bins < 255 else None
        if lib is not None and n > 0 and d > 0:
            return self._apply_bins_native(X, lib)

        Xb = np.empty((n, d), dtype=self._bin_dtype(), order="F")
        for j in range(d):
            Xb[:, j] = self._apply_bin_col(X[:, j], self.edges_[j])
        return Xb

    def _apply_bin_col(self, col: np.ndarray, edges: np.ndarray) -> np.ndarray:
        # Missing values get dedicated last bin (n_bins)
        fin = np.isfinite(col)
        b = np.searchsorted(edges, np.where(fin, col, 0.0), side="right")
        b = np.where(fin, b, len(edges) + 1)
        return np.clip(b, 0, self.n_bins).astype(self._bin_dtype(), copy=False)

    def _transform_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        lib = _load_native_gbdt() if (self.n_bins < 255 and n >= 256 and d > 0) else None
        if lib is not None:
            return self._apply_bins_native(X, lib)
        Xb = np.empty((n, d), dtype=self._bin_dtype())
        for j in range(d):
            Xb[:, j] = self._apply_bin_col(X[:, j], self.edges_[j])
        return Xb

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        _prebinned: tuple[np.ndarray, list[np.ndarray]] | None = None,
    ) -> NumpyHistGBDT:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        unit_weight = sample_weight is None
        w = np.ones(n, dtype=np.float64) if unit_weight else np.ascontiguousarray(sample_weight, dtype=np.float64)
        valid = np.isfinite(y) & np.isfinite(w) & (w > 0.0)
        if not bool(valid.all()):
            X = X[valid]
            y = y[valid]
            w = w[valid]
            n = X.shape[0]
            if _prebinned is not None:
                Xb = np.asfortranarray(_prebinned[0][valid])
                pre_edges = _prebinned[1]
                _prebinned = (Xb, pre_edges)
        if _prebinned is not None:
            Xb, pre_edges = _prebinned
            self.edges_ = list(pre_edges)
        else:
            Xb = self._fit_bins(X)
        if n == 0 or float(w.sum()) <= 0.0:
            self.init_score_ = 0.0
            self.trees_ = []
            self.feature_importances_ = np.zeros(d, dtype=np.float64)
            self._compiled_len_ = -1
            self._c_F = None
            return self
        rng = np.random.default_rng(self.seed)

        if self.task == "classification":
            p0 = float(np.clip(np.average(y, weights=w), 1e-5, 1.0 - 1e-5))
            self.init_score_ = math.log(p0 / (1.0 - p0))
        else:
            self.init_score_ = float(np.average(y, weights=w))

        raw = np.full(n, self.init_score_, dtype=np.float64)
        gain_acc = np.zeros(d, dtype=np.float64)
        self.trees_ = []
        self._compiled_len_ = -1
        self._c_F = None
        n_sub = max(10, int(n * self.subsample))
        n_col = max(1, int(round(d * self.colsample)))
        full_idx = np.arange(n, dtype=np.int32)
        all_feat_idx = np.arange(d, dtype=np.int32)
        use_unit_h = self.task != "classification" and unit_weight

        lib = (
            _load_native_gbdt()
            if (n > 0 and d > 0 and Xb.dtype == np.uint8 and Xb.flags.f_contiguous and self.max_depth <= 10)
            else None
        )
        if lib is not None:
            max_nodes = 1 << (self.max_depth + 1)
            tmp_idx = np.empty(max(n, n_sub), dtype=np.int32)
            full_work_idx = np.empty(n, dtype=np.int32)
            out_feat = np.empty(max_nodes, dtype=np.int16)
            out_thresh = np.empty(max_nodes, dtype=np.int16)
            out_left = np.empty(max_nodes, dtype=np.int32)
            out_right = np.empty(max_nodes, dtype=np.int32)
            out_val = np.empty(max_nodes, dtype=np.float64)
            out_gain = np.empty(max_nodes, dtype=np.float64)
            all_cols = None
        else:
            all_cols = [Xb[:, j] for j in range(d)]

        for _ in range(self.n_estimators):
            if self.task == "classification":
                p = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                g = np.ascontiguousarray((p - y) * w, dtype=np.float64)
                h: np.ndarray | None = np.ascontiguousarray(np.maximum(p * (1.0 - p), 1e-5) * w, dtype=np.float64)
            elif use_unit_h:
                g = np.ascontiguousarray(raw - y, dtype=np.float64)
                h = None
            else:
                g = np.ascontiguousarray((raw - y) * w, dtype=np.float64)
                h = w

            if n_sub < n:
                idx = rng.choice(n, size=n_sub, replace=False).astype(np.int32, copy=False)
                idx.sort()
                is_full = False
            else:
                idx = full_work_idx if lib is not None else full_idx
                is_full = True
            cols = (
                rng.choice(d, size=n_col, replace=False).astype(np.int32, copy=False)
                if n_col < d
                else all_feat_idx
            )
            if lib is not None:
                n_written = lib.fit_and_update_tree_u8(
                    Xb.ctypes.data, int(n),
                    cols.ctypes.data, int(len(cols)),
                    idx.ctypes.data, tmp_idx.ctypes.data,
                    int(n if is_full else len(idx)), 1 if is_full else 0,
                    g.ctypes.data, 0 if h is None else h.ctypes.data,
                    int(self.n_bins + 1), int(self.max_depth), int(self.min_leaf),
                    float(self.reg_lambda), float(self.lr),
                    gain_acc.ctypes.data, raw.ctypes.data,
                    out_feat.ctypes.data, out_thresh.ctypes.data,
                    out_left.ctypes.data, out_right.ctypes.data,
                    out_val.ctypes.data, out_gain.ctypes.data,
                    int(max_nodes),
                )
                if n_written > 0:
                    self.trees_.append(_flat_to_hist_tree(out_feat, out_thresh, out_left, out_right, out_val, out_gain))
                    continue
                # Fallback if C allocation failed
                if all_cols is None:
                    all_cols = [Xb[:, j] for j in range(d)]

            sel_cols = [all_cols[int(c)] for c in cols]
            tree = _fit_hist_tree(
                sel_cols, g, h, full_idx if is_full else idx, self.n_bins + 1, self.max_depth, self.min_leaf,
                self.reg_lambda, cols, gain_acc, full_slice=is_full,
            )
            self.trees_.append(tree)
            raw += self.lr * _predict_hist_tree(tree, all_cols, n_rows=n)

        tot = float(gain_acc.sum())
        self.feature_importances_ = (gain_acc / tot) if tot > 0 else np.zeros(d, dtype=np.float64)
        return self

    def _compile_trees(self) -> None:
        """Flatten tree ensemble into contiguous 2D NumPy arrays for branchless vectorized inference."""
        if (
            self._c_F is not None
            and self._compiled_len_ >= 0
            and (not self.trees_ or self._compiled_len_ == len(self.trees_))
        ):
            return
        feats_all: list[np.ndarray] = []
        thresh_all: list[np.ndarray] = []
        left_all: list[np.ndarray] = []
        right_all: list[np.ndarray] = []
        val_all: list[np.ndarray] = []
        max_depth = 0

        def _walk(
            node: _HistTree,
            d: int,
            f_l: list[int],
            t_l: list[int],
            l_l: list[int],
            r_l: list[int],
            v_l: list[float],
        ) -> int:
            nonlocal max_depth
            if d > max_depth:
                max_depth = d
            nid = len(f_l)
            f_l.append(node.feat)
            t_l.append(node.thresh)
            l_l.append(nid)
            r_l.append(nid)
            v_l.append(node.val)
            if node.feat >= 0:
                l_l[nid] = _walk(node.left, d + 1, f_l, t_l, l_l, r_l, v_l)
                r_l[nid] = _walk(node.right, d + 1, f_l, t_l, l_l, r_l, v_l)
            return nid

        for tree in self.trees_:
            f_l, t_l, l_l, r_l, v_l = [], [], [], [], []
            _walk(tree, 0, f_l, t_l, l_l, r_l, v_l)
            feats_all.append(np.array(f_l, dtype=np.int16))
            thresh_all.append(np.array(t_l, dtype=np.int16))
            left_all.append(np.array(l_l, dtype=np.int32))
            right_all.append(np.array(r_l, dtype=np.int32))
            val_all.append(np.array(v_l, dtype=np.float64))
        n_trees = len(feats_all)
        max_nodes = max((len(a) for a in feats_all), default=1)
        F = np.full((n_trees, max_nodes), -1, dtype=np.int16)
        TH = np.zeros((n_trees, max_nodes), dtype=np.int16)
        L = np.zeros((n_trees, max_nodes), dtype=np.int32)
        R = np.zeros((n_trees, max_nodes), dtype=np.int32)
        V = np.zeros((n_trees, max_nodes), dtype=np.float64)
        for ti in range(n_trees):
            m = len(feats_all[ti])
            F[ti, :m] = feats_all[ti]
            TH[ti, :m] = thresh_all[ti]
            L[ti, :m] = left_all[ti]
            R[ti, :m] = right_all[ti]
            V[ti, :m] = val_all[ti]
        self._c_F = F
        self._c_TH = TH
        self._c_L = L
        self._c_R = R
        self._c_V = V
        self._c_depth = max_depth
        self._c_tidx = np.arange(n_trees, dtype=np.int32)[None, :]
        self._compiled_len_ = n_trees

    def _predict_raw_binned(self, Xb: np.ndarray) -> np.ndarray:
        n = Xb.shape[0]
        if n == 0 or (not self.trees_ and self._compiled_len_ <= 0):
            return np.full(n, self.init_score_, dtype=np.float64)
        self._compile_trees()
        n_trees = self._compiled_len_
        if n_trees <= 0:
            return np.full(n, self.init_score_, dtype=np.float64)
        nodes = np.zeros((n, n_trees), dtype=np.int32)
        tidx = self._c_tidx
        F, TH, L, R, V = self._c_F, self._c_TH, self._c_L, self._c_R, self._c_V
        ridx = np.arange(n, dtype=np.int32)[:, None]
        for _ in range(self._c_depth):
            feat = F[tidx, nodes]
            is_split = feat >= 0
            if not is_split.any():
                break
            safe_f = np.where(is_split, feat, 0)
            go_left = Xb[ridx, safe_f] <= TH[tidx, nodes]
            next_n = np.where(go_left, L[tidx, nodes], R[tidx, nodes])
            nodes = np.where(is_split, next_n, nodes)
        return self.init_score_ + self.lr * V[tidx, nodes].sum(axis=1)

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        Xb = self._transform_bins(np.asarray(X, dtype=np.float64))
        return self._predict_raw_binned(Xb)

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        if self.task == "classification":
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
        return raw

    def to_dict(
        self,
        arrays: dict[str, np.ndarray] | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Serialize model parameters, compiled tree arrays (or trees), and bin edges."""
        data: dict[str, Any] = {
            "task": str(self.task),
            "n_estimators": int(self.n_estimators),
            "max_depth": int(self.max_depth),
            "lr": float(self.lr),
            "reg_lambda": float(self.reg_lambda),
            "min_leaf": int(self.min_leaf),
            "n_bins": int(self.n_bins),
            "subsample": float(self.subsample),
            "colsample": float(self.colsample),
            "seed": int(self.seed),
            "init_score_": float(self.init_score_),
        }
        if arrays is not None:
            self._compile_trees()
            ft_key = f"{prefix}__c_FT"
            lr_key = f"{prefix}__c_LR"
            v_key = f"{prefix}__c_V"
            arrays[ft_key] = np.stack(
                (np.asarray(self._c_F, dtype=np.int16), np.asarray(self._c_TH, dtype=np.int16)),
                axis=0,
            )
            arrays[lr_key] = np.stack(
                (np.asarray(self._c_L, dtype=np.int32), np.asarray(self._c_R, dtype=np.int32)),
                axis=0,
            )
            arrays[v_key] = np.asarray(self._c_V, dtype=np.float64)
            data["compiled_keys"] = {
                "FT": ft_key,
                "LR": lr_key,
                "V": v_key,
            }
            data["compiled_depth_"] = int(self._c_depth)
            data["compiled_len_"] = int(self._compiled_len_)

            fi_arr = np.asarray(self.feature_importances_, dtype=np.float64).ravel()
            edge_arrs = [np.asarray(edge, dtype=np.float64).ravel() for edge in self.edges_]
            vec_key = f"{prefix}__vec"
            arrays[vec_key] = np.concatenate([fi_arr, *edge_arrs]) if (len(fi_arr) or edge_arrs) else np.empty(0, dtype=np.float64)
            data["vec_key"] = vec_key
            data["fi_len"] = int(len(fi_arr))
            data["edge_lens"] = [int(len(e)) for e in edge_arrs]
        else:
            data["trees_"] = [t.to_dict() for t in self.trees_]
            data["feature_importances_"] = np.asarray(self.feature_importances_, dtype=np.float64).tolist()
            data["edges_"] = [np.asarray(edge, dtype=np.float64).tolist() for edge in self.edges_]
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        arrays: Any = None,
    ) -> NumpyHistGBDT:
        """Reconstruct a NumpyHistGBDT from JSON metadata and optional NPZ array mapping."""
        obj = cls(
            task=str(data["task"]),
            n_estimators=int(data["n_estimators"]),
            max_depth=int(data["max_depth"]),
            lr=float(data["lr"]),
            reg_lambda=float(data["reg_lambda"]),
            min_leaf=int(data["min_leaf"]),
            n_bins=int(data["n_bins"]),
            subsample=float(data["subsample"]),
            colsample=float(data["colsample"]),
            seed=int(data["seed"]),
        )
        obj.init_score_ = float(data["init_score_"])
        if "vec_key" in data:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT vectors")
            vec = np.asarray(arrays[data["vec_key"]], dtype=np.float64)
            fi_len = int(data["fi_len"])
            obj.feature_importances_ = vec[:fi_len]
            pos = fi_len
            edges: list[np.ndarray] = []
            for ln in data["edge_lens"]:
                ln_i = int(ln)
                edges.append(vec[pos : pos + ln_i])
                pos += ln_i
            obj.edges_ = edges
        else:
            if "edges_flat_key" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT edges")
                flat = np.asarray(arrays[data["edges_flat_key"]], dtype=np.float64)
                edges = []
                pos = 0
                for ln in data["edge_lens"]:
                    ln_i = int(ln)
                    edges.append(flat[pos : pos + ln_i])
                    pos += ln_i
                obj.edges_ = edges
            elif "edge_keys" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT edges")
                obj.edges_ = [np.asarray(arrays[ek], dtype=np.float64) for ek in data["edge_keys"]]
            else:
                obj.edges_ = [np.asarray(e, dtype=np.float64) for e in data.get("edges_", [])]
            if "feature_importances_key" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT feature_importances")
                obj.feature_importances_ = np.asarray(
                    arrays[data["feature_importances_key"]], dtype=np.float64
                )
            else:
                obj.feature_importances_ = np.asarray(data.get("feature_importances_", []), dtype=np.float64)
        compiled_keys = data.get("compiled_keys")
        if compiled_keys is not None:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load compiled NumpyHistGBDT arrays")
            if "FT" in compiled_keys:
                ft = np.asarray(arrays[compiled_keys["FT"]], dtype=np.int16)
                lr_arr = np.asarray(arrays[compiled_keys["LR"]], dtype=np.int32)
                obj._c_F = ft[0]
                obj._c_TH = ft[1]
                obj._c_L = lr_arr[0]
                obj._c_R = lr_arr[1]
            else:
                obj._c_F = np.asarray(arrays[compiled_keys["F"]], dtype=np.int16)
                obj._c_TH = np.asarray(arrays[compiled_keys["TH"]], dtype=np.int16)
                obj._c_L = np.asarray(arrays[compiled_keys["L"]], dtype=np.int32)
                obj._c_R = np.asarray(arrays[compiled_keys["R"]], dtype=np.int32)
            obj._c_V = np.asarray(arrays[compiled_keys["V"]], dtype=np.float64)
            obj._c_depth = int(data["compiled_depth_"])
            obj._compiled_len_ = int(data["compiled_len_"])
            obj._c_tidx = np.arange(obj._compiled_len_, dtype=np.int32)[None, :]
            obj.trees_ = []
        else:
            obj.trees_ = [_HistTree.from_dict(t) for t in data.get("trees_", [])]
        return obj


class BootstrapPhysicsEnsemble:
    """3-seed bootstrap ensemble of NumpyHistGBDT for mean + epistemic variance prediction."""

    def __init__(self, task: str = "regression", n_models: int = 3, **kwargs: Any):
        self.task = task
        self.n_models = n_models
        self.kwargs = kwargs
        self.models_: list[NumpyHistGBDT] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> BootstrapPhysicsEnsemble:
        X_arr = np.asarray(X, dtype=np.float64)
        base_seed = int(self.kwargs.get("seed", 42))
        # Quantile bin edges depend solely on X, so bin once and share the read-only F-order uint8 matrix.
        binner = NumpyHistGBDT(task=self.task, **dict(self.kwargs))
        Xb = binner._fit_bins(X_arr)
        prebinned = (Xb, binner.edges_)

        def _train_one(k: int) -> NumpyHistGBDT:
            kw = dict(self.kwargs)
            kw["seed"] = base_seed + 101 * k
            m = NumpyHistGBDT(task=self.task, **kw)
            m.fit(X_arr, y, _prebinned=prebinned)
            return m

        if self.n_models >= 2 and X_arr.shape[0] >= 2000 and _load_native_gbdt() is None:
            workers = min(self.n_models, max(2, min(4, _os.cpu_count() or 2)))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                self.models_ = list(ex.map(_train_one, range(self.n_models)))
        else:
            self.models_ = [_train_one(k) for k in range(self.n_models)]
        if self.models_:
            self.feature_importances_ = np.mean([m.feature_importances_ for m in self.models_], axis=0)
        else:
            self.feature_importances_ = np.zeros(X_arr.shape[1], dtype=np.float64)
        return self

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        if not self.models_:
            z = np.zeros(X_arr.shape[0], dtype=np.float64)
            return z, z
        m0 = self.models_[0]
        shared_edges = all(
            m.n_bins == m0.n_bins
            and len(m.edges_) == len(m0.edges_)
            and all(np.array_equal(a, b) for a, b in zip(m.edges_, m0.edges_))
            for m in self.models_[1:]
        )
        if shared_edges:
            Xb = m0._transform_bins(X_arr)
            pred_list = []
            for m in self.models_:
                raw = m._predict_raw_binned(Xb)
                pred_list.append(
                    1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                    if m.task == "classification"
                    else raw
                )
            preds = np.stack(pred_list, axis=0)
        else:
            preds = np.stack([m.predict(X_arr) for m in self.models_], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_std(X)
        return mean

    def to_dict(
        self,
        arrays: dict[str, np.ndarray] | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Serialize bootstrap ensemble metadata and constituent models."""
        data: dict[str, Any] = {
            "task": str(self.task),
            "n_models": int(self.n_models),
            "kwargs": dict(self.kwargs),
            "models_": [
                m.to_dict(arrays=arrays, prefix=f"{prefix}__m{i}")
                for i, m in enumerate(self.models_)
            ],
        }
        if arrays is not None:
            fi_key = f"{prefix}__fi"
            arrays[fi_key] = np.asarray(self.feature_importances_, dtype=np.float64)
            data["feature_importances_key"] = fi_key
        else:
            data["feature_importances_"] = np.asarray(self.feature_importances_, dtype=np.float64).tolist()
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        arrays: Any = None,
    ) -> BootstrapPhysicsEnsemble:
        """Reconstruct a BootstrapPhysicsEnsemble from JSON metadata and optional NPZ arrays."""
        obj = cls(
            task=str(data["task"]),
            n_models=int(data["n_models"]),
            **dict(data.get("kwargs") or {}),
        )
        obj.models_ = [NumpyHistGBDT.from_dict(md, arrays=arrays) for md in data.get("models_", [])]
        if "feature_importances_key" in data:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load ensemble feature_importances")
            obj.feature_importances_ = np.array(
                arrays[data["feature_importances_key"]], dtype=np.float64, copy=True
            )
        else:
            obj.feature_importances_ = np.asarray(data.get("feature_importances_", []), dtype=np.float64)
        return obj


# ---------------------------------------------------------------------------
# Empirical Bayes Hierarchical Shrinkage (Out-of-Fold Safe, Low-Dim Physics)
# ---------------------------------------------------------------------------

class HierarchicalEB:
    """Empirical Bayes Beta-Binomial / Normal-Normal shrinkage tables.

    Strictly avoids sparse field-ID memorization: aggregates only on well-populated
    structural dimensions (category, dataset cross-region, skeleton_family, neutralization,
    region) with strong shrinkage prior strength `m`.
    """

    def __init__(self, prior_m: float = 20.0):
        self.prior_m = prior_m
        self.global_mean: float = 0.0
        self.reg_stats: dict[str, tuple[float, int]] = {}
        self.cat_stats: dict[str, tuple[float, int]] = {}
        self.neu_stats: dict[str, tuple[float, int]] = {}
        self.skel_stats: dict[str, tuple[float, int]] = {}
        self.xreg_ds_stats: dict[str, tuple[float, int]] = {}
        self.reg_ds_stats: dict[tuple[str, str], tuple[float, int]] = {}

    def fit(
        self,
        rows: dict[str, list[Any]] | pl.DataFrame,
        y: np.ndarray,
        *,
        normalized: bool = False,
    ) -> HierarchicalEB:
        y_arr = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(y_arr)
        yv = y_arr[valid]
        self.global_mean = float(yv.mean()) if len(yv) else 0.0
        if not len(yv):
            self.reg_stats = {}
            self.cat_stats = {}
            self.neu_stats = {}
            self.skel_stats = {}
            self.xreg_ds_stats = {}
            self.reg_ds_stats = {}
            return self

        if isinstance(rows, pl.DataFrame):
            base = rows.select(_EB_SOURCE_COLS) if not normalized else rows
            if not normalized:
                base = _normalize_eb_frame(base)
            df = base.with_columns(pl.Series("_y", y_arr, dtype=pl.Float64)).filter(pl.col("_y").is_finite())
        else:
            regs, cats, neus, skels, dss = _normalize_eb_columns(rows)
            df = pl.DataFrame({
                "region": regs,
                "ds_category": cats,
                "neutralization": neus,
                "skeleton_family": skels,
                "primary_dataset": dss,
                "_y": y_arr,
            }).filter(pl.col("_y").is_finite())

        def _agg(col: str) -> dict[Any, tuple[float, int]]:
            g = df.group_by(col).agg(pl.col("_y").sum().alias("_s"), pl.len().alias("_c"))
            return dict(zip(g[col].to_list(), zip(g["_s"].to_list(), g["_c"].to_list())))

        self.reg_stats = _agg("region")
        self.cat_stats = _agg("ds_category")
        self.neu_stats = _agg("neutralization")
        self.skel_stats = _agg("skeleton_family")
        self.xreg_ds_stats = _agg("primary_dataset")
        g_rds = df.group_by(["region", "primary_dataset"]).agg(
            pl.col("_y").sum().alias("_s"), pl.len().alias("_c")
        )
        self.reg_ds_stats = dict(
            zip(
                zip(g_rds["region"].to_list(), g_rds["primary_dataset"].to_list()),
                zip(g_rds["_s"].to_list(), g_rds["_c"].to_list()),
            )
        )
        return self

    def _shrinkage_tables(
        self,
        *,
        str_keys_only: bool = False,
    ) -> tuple[
        dict[Any, float],
        dict[Any, float],
        dict[Any, float],
        dict[Any, float],
        dict[Any, float],
        dict[Any, float],
    ]:
        """Build Empirical Bayes shrunk lookup tables for categorical and cross-region dataset stats."""
        g = self.global_mean
        m = self.prior_m

        def _shrink(stats: dict[Any, tuple[float, int]]) -> dict[Any, float]:
            return {
                k: (s + m * g) / (c + m)
                for k, (s, c) in stats.items()
                if not str_keys_only or isinstance(k, str)
            }

        reg_tbl = _shrink(self.reg_stats)
        cat_tbl = _shrink(self.cat_stats)
        neu_tbl = _shrink(self.neu_stats)
        skel_tbl = _shrink(self.skel_stats)
        xds_s_tbl = {
            k: float(s)
            for k, (s, _) in self.xreg_ds_stats.items()
            if not str_keys_only or isinstance(k, str)
        }
        xds_n_tbl = {
            k: float(c)
            for k, (_, c) in self.xreg_ds_stats.items()
            if not str_keys_only or isinstance(k, str)
        }
        return reg_tbl, cat_tbl, neu_tbl, skel_tbl, xds_s_tbl, xds_n_tbl

    def transform_batch(
        self,
        regions: list[str],
        ds_cats: list[str],
        neus: list[str],
        skels: list[str],
        dss: list[str],
    ) -> np.ndarray:
        """Compute vectorized hierarchical empirical-Bayes features returning shape ``(n, 8)``."""
        n = len(regions)
        out = np.empty((n, 8), dtype=np.float64)
        if n == 0:
            return out
        g = self.global_mean
        m = self.prior_m
        m_rds = m * 1.5
        reg_tbl, cat_tbl, neu_tbl, skel_tbl, xds_s_tbl, xds_n_tbl = self._shrinkage_tables()
        rds_s_tbl = {k: s for k, (s, _) in self.reg_ds_stats.items()}
        rds_n_tbl = {k: float(c) for k, (_, c) in self.reg_ds_stats.items()}

        reg_get, cat_get, neu_get, skel_get = reg_tbl.get, cat_tbl.get, neu_tbl.get, skel_tbl.get
        out[:, 0] = np.fromiter((reg_get(r, g) for r in regions), dtype=np.float64, count=n)
        p_cat = np.fromiter((cat_get(c, g) for c in ds_cats), dtype=np.float64, count=n)
        out[:, 1] = p_cat
        out[:, 2] = np.fromiter((neu_get(u, g) for u in neus), dtype=np.float64, count=n)
        out[:, 3] = np.fromiter((skel_get(s, g) for s in skels), dtype=np.float64, count=n)

        xs_get, xn_get = xds_s_tbl.get, xds_n_tbl.get
        xs = np.fromiter((xs_get(d, 0.0) for d in dss), dtype=np.float64, count=n)
        xn = np.fromiter((xn_get(d, -1.0) for d in dss), dtype=np.float64, count=n)
        has_x = xn >= 0.0
        xn_safe = np.where(has_x, xn, 0.0)
        p_xds = np.where(has_x, (xs + m * p_cat) / (xn_safe + m), p_cat)
        out[:, 4] = p_xds
        out[:, 6] = np.log1p(xn_safe)

        rs_get, rn_get = rds_s_tbl.get, rds_n_tbl.get
        rs = np.fromiter((rs_get(k, 0.0) for k in zip(regions, dss)), dtype=np.float64, count=n)
        rn = np.fromiter((rn_get(k, -1.0) for k in zip(regions, dss)), dtype=np.float64, count=n)
        has_r = rn >= 0.0
        rn_safe = np.where(has_r, rn, 0.0)
        out[:, 5] = np.where(has_r, (rs + m_rds * p_xds) / (rn_safe + m_rds), p_xds)
        out[:, 7] = np.log1p(rn_safe)
        return out

    def transform_frame(self, norm_df: pl.DataFrame) -> np.ndarray:
        """Polars-native equivalent of ``transform_batch`` on an already-normalized 5-column frame."""
        if norm_df.is_empty():
            return np.empty((0, 8), dtype=np.float64)
        g = self.global_mean
        m = self.prior_m
        m_rds = m * 1.5
        reg_tbl, cat_tbl, neu_tbl, skel_tbl, xds_s, xds_n = self._shrinkage_tables(str_keys_only=True)

        p_reg = pl.col("region").replace_strict(reg_tbl, default=g, return_dtype=pl.Float64)
        p_cat = pl.col("ds_category").replace_strict(cat_tbl, default=g, return_dtype=pl.Float64)
        p_neu = pl.col("neutralization").replace_strict(neu_tbl, default=g, return_dtype=pl.Float64)
        p_skel = pl.col("skeleton_family").replace_strict(skel_tbl, default=g, return_dtype=pl.Float64)
        xs = pl.col("primary_dataset").replace_strict(xds_s, default=0.0, return_dtype=pl.Float64)
        xn = pl.col("primary_dataset").replace_strict(xds_n, default=-1.0, return_dtype=pl.Float64)
        xn_safe = pl.when(xn >= 0.0).then(xn).otherwise(0.0)
        p_xds = pl.when(xn >= 0.0).then((xs + m * p_cat) / (xn_safe + m)).otherwise(p_cat)

        base = norm_df.select(
            "region",
            "primary_dataset",
            p_reg.alias("_eb0"),
            p_cat.alias("_eb1"),
            p_neu.alias("_eb2"),
            p_skel.alias("_eb3"),
            p_xds.alias("_eb4"),
            xn_safe.log1p().alias("_eb6"),
        )
        rds_items = [
            (k[0], k[1], float(s), float(c))
            for k, (s, c) in self.reg_ds_stats.items()
            if isinstance(k[0], str) and isinstance(k[1], str)
        ]
        if rds_items:
            rds_df = pl.DataFrame(
                rds_items,
                schema={"region": pl.String, "primary_dataset": pl.String, "_rs": pl.Float64, "_rn": pl.Float64},
                orient="row",
            )
            base = base.join(rds_df, on=["region", "primary_dataset"], how="left")
            p_rds = (
                pl.when(pl.col("_rn").is_not_null())
                .then((pl.col("_rs") + m_rds * pl.col("_eb4")) / (pl.col("_rn") + m_rds))
                .otherwise(pl.col("_eb4"))
            )
            rn_log = pl.col("_rn").fill_null(0.0).log1p()
        else:
            p_rds = pl.col("_eb4")
            rn_log = pl.lit(0.0)
        return base.select(
            "_eb0", "_eb1", "_eb2", "_eb3", "_eb4", p_rds.alias("_eb5"), "_eb6", rn_log.alias("_eb7")
        ).to_numpy()

    def to_dict(self) -> dict[str, Any]:
        """Serialize hierarchical Empirical Bayes shrinkage tables to a JSON-safe dict."""
        return {
            "prior_m": float(self.prior_m),
            "global_mean": float(self.global_mean),
            "reg_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.reg_stats.items()},
            "cat_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.cat_stats.items()},
            "neu_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.neu_stats.items()},
            "skel_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.skel_stats.items()},
            "xreg_ds_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.xreg_ds_stats.items()},
            "reg_ds_stats": [
                [str(k[0]), str(k[1]), float(s), int(c)]
                for k, (s, c) in sorted(self.reg_ds_stats.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HierarchicalEB:
        """Reconstruct a HierarchicalEB instance from a serialized dict."""
        obj = cls(prior_m=float(data["prior_m"]))
        obj.global_mean = float(data["global_mean"])
        obj.reg_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("reg_stats") or {}).items()}
        obj.cat_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("cat_stats") or {}).items()}
        obj.neu_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("neu_stats") or {}).items()}
        obj.skel_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("skel_stats") or {}).items()}
        obj.xreg_ds_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("xreg_ds_stats") or {}).items()}
        obj.reg_ds_stats = {
            (str(item[0]), str(item[1])): (float(item[2]), int(item[3]))
            for item in (data.get("reg_ds_stats") or [])
        }
        return obj


# ---------------------------------------------------------------------------
# Feature Matrix Construction (Low-Dim Platform Physics Only!)
# ---------------------------------------------------------------------------

BASE_PHYSICS_FEATURES = [
    # Catalog & crowding physics
    "ds_alpha_count_log", "ds_alpha_count_bucket", "ds_user_count_log",
    "ds_coverage", "ds_date_coverage", "ds_underutilized", "ds_pbvkxvd", "ds_pyramid_mult",
    "field_alpha_count_max_log", "field_coverage_min", "field_date_coverage_min", "field_has_vector",
    # Expression structural physics
    "n_ops", "n_charged_ops", "n_unique_ops", "n_fields", "n_total_fields_genius",
    "n_datasets", "is_single_dataset", "is_pp_eligible_struct",
    "has_group_rank", "has_group_zscore", "has_zscore", "has_rank",
    "has_signed_power", "has_surp", "has_ts_decay", "has_if_else",
    "has_vec_avg", "has_ts_backfill", "has_group_backfill",
    "has_group_mean", "has_winsorize", "has_ts_rank", "has_ts_zscore", "has_ts_delta",
    # Simulation settings physics
    "region_idx", "neu_idx", "neu_cluster_friendly", "cat_idx",
    "decay_log", "truncation", "nan_handling_on", "mode_is_full",
    # Data-intrinsic fertility & adoption physics (userCount, yield/user, valueScore)
    "ds_value_score", "ds_yield_per_user_log", "field_user_count_max_log", "field_yield_per_user_max_log",
    # Low-dim Empirical Bayes physics priors (out-of-fold safe; MUST remain last 8 columns)
    "eb_reg", "eb_cat", "eb_neu", "eb_skel", "eb_xds", "eb_rds", "eb_xds_logn", "eb_rds_logn",
]

POSTSIM_EXTRA_FEATURES = ["sharpe", "fitness", "turnover_pct", "margin_bps", "local_prod_est", "local_self_max"]

_ZERO_DEFAULT_STRUCT_COLS = (
    "field_has_vector",
    "n_ops", "n_charged_ops", "n_unique_ops", "n_fields", "n_total_fields_genius",
    "n_datasets", "is_single_dataset", "is_pp_eligible_struct",
    "has_group_rank", "has_group_zscore", "has_zscore", "has_rank",
    "has_signed_power", "has_surp", "has_ts_decay", "has_if_else",
    "has_vec_avg", "has_ts_backfill", "has_group_backfill",
    "has_group_mean", "has_winsorize", "has_ts_rank", "has_ts_zscore", "has_ts_delta",
)


def _col_float(values: list[Any]) -> np.ndarray:
    """Coerce a column list to float64 with non-finite/bool/None mapped to NaN."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not any(type(v) is bool for v in values):
        try:
            arr = np.asarray(values, dtype=np.float64)
            if arr.ndim == 1:
                nonfinite = ~np.isfinite(arr)
                if np.any(nonfinite):
                    arr = arr.copy()
                    arr[nonfinite] = np.nan
                return arr
        except (TypeError, ValueError):
            pass
    return np.fromiter((_safe_float(v) for v in values), dtype=np.float64, count=n)


def _col_float_zero(values: list[Any]) -> np.ndarray:
    """Coerce a column list matching ``float(v or 0)`` semantics."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    return np.fromiter((float(v) if v else 0.0 for v in values), dtype=np.float64, count=n)


def _log1p_nonneg(arr: np.ndarray) -> np.ndarray:
    """Vectorized ``math.log1p(max(0.0, x))`` for finite entries, else ``NaN``."""
    finite = np.isfinite(arr)
    safe = np.where(finite, np.maximum(0.0, arr), 0.0)
    return np.where(finite, np.log1p(safe), np.nan)


_EB_SOURCE_COLS = ("region", "ds_category", "neutralization", "skeleton_family", "primary_dataset")


def _pl_norm_str(
    col: str,
    default: str,
    *,
    upper: bool = False,
    lower: bool = False,
    alias: str | None = None,
) -> pl.Expr:
    """Normalize a Polars string column: cast to String, replace null/empty with ``default``, optional case."""
    s = pl.col(col).cast(pl.String).fill_null(default)
    s = pl.when(s == "").then(pl.lit(default)).otherwise(s)
    if upper:
        s = s.str.to_uppercase()
    elif lower:
        s = s.str.to_lowercase()
    if alias is not None:
        s = s.alias(alias)
    return s


def _normalize_eb_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Return a 5-column Polars DataFrame with normalized Empirical Bayes key columns."""
    return df.select(
        _pl_norm_str("region", "OTHER", upper=True, alias="region"),
        _pl_norm_str("ds_category", "unknown", lower=True, alias="ds_category"),
        _pl_norm_str("neutralization", "OTHER", upper=True, alias="neutralization"),
        _pl_norm_str("skeleton_family", "plain", alias="skeleton_family"),
        _pl_norm_str("primary_dataset", "unknown", alias="primary_dataset"),
    )


def _normalize_eb_columns(
    col_dict: dict[str, list[Any]],
    sub_idx: np.ndarray | None = None,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """Normalize the 5 Empirical Bayes categorical key columns, optionally sliced by ``sub_idx``."""
    raw_reg = col_dict["region"]
    raw_cat = col_dict["ds_category"]
    raw_neu = col_dict["neutralization"]
    raw_skel = col_dict["skeleton_family"]
    raw_ds = col_dict["primary_dataset"]
    if sub_idx is None:
        regs = [str(v or "OTHER").upper() for v in raw_reg]
        cats = [str(v or "unknown").lower() for v in raw_cat]
        neus = [str(v or "OTHER").upper() for v in raw_neu]
        skels = [str(v or "plain") for v in raw_skel]
        dss = [str(v or "unknown") for v in raw_ds]
    else:
        idxs = sub_idx.tolist()
        regs = [str(raw_reg[i] or "OTHER").upper() for i in idxs]
        cats = [str(raw_cat[i] or "unknown").lower() for i in idxs]
        neus = [str(raw_neu[i] or "OTHER").upper() for i in idxs]
        skels = [str(raw_skel[i] or "plain") for i in idxs]
        dss = [str(raw_ds[i] or "unknown") for i in idxs]
    return regs, cats, neus, skels, dss


def _build_feature_matrix_polars(
    df: pl.DataFrame,
    eb: HierarchicalEB,
    include_postsim: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Fast Polars-native feature extraction avoiding Python list boxing on large DataFrames."""
    n = len(df)
    feat_names = list(BASE_PHYSICS_FEATURES) + (list(POSTSIM_EXTRA_FEATURES) if include_postsim else [])
    X = np.empty((n, len(feat_names)), dtype=np.float64)
    if n == 0:
        return X, feat_names

    schema = df.schema

    def _pl_finite(col: str) -> pl.Expr:
        if col not in schema or schema.get(col) == pl.Boolean:
            return pl.lit(float("nan"))
        e = pl.col(col).cast(pl.Float64, strict=False)
        return pl.when(e.is_finite()).then(e).otherwise(pl.lit(float("nan")))

    def _pl_log1p(col: str) -> pl.Expr:
        e = _pl_finite(col)
        return pl.when(e.is_finite()).then(e.clip(lower_bound=0.0).log1p()).otherwise(pl.lit(float("nan")))

    def _pl_zero(col: str) -> pl.Expr:
        return pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0)

    reg_e = _pl_norm_str("region", "OTHER", upper=True)
    cat_e = _pl_norm_str("ds_category", "unknown", lower=True)
    neu_e = _pl_norm_str("neutralization", "OTHER", upper=True)
    ac_e = _pl_finite("ds_alpha_count")
    ac_bucket = (
        pl.when(~ac_e.is_finite() | (ac_e < 0)).then(-1.0)
        .when(ac_e < 100).then(0.0)
        .when(ac_e < 1000).then(1.0)
        .when(ac_e < 5000).then(2.0)
        .when(ac_e < 20000).then(3.0)
        .otherwise(4.0)
    )
    uc_e = _pl_finite("ds_user_count")
    fac_e = _pl_finite("field_alpha_count_max")
    fuc_e = _pl_finite("field_user_count_max")
    ds_ypu_log = (
        pl.when(ac_e.is_finite() & uc_e.is_finite())
        .then((ac_e.clip(lower_bound=0.0) / uc_e.clip(lower_bound=1.0)).log1p())
        .otherwise(pl.lit(float("nan")))
    )
    f_ypu_log = (
        pl.when(fac_e.is_finite() & fuc_e.is_finite())
        .then((fac_e.clip(lower_bound=0.0) / fuc_e.clip(lower_bound=1.0)).log1p())
        .otherwise(pl.lit(float("nan")))
    )
    exprs = [
        _pl_log1p("ds_alpha_count").alias("_c0"),
        ac_bucket.alias("_c1"),
        _pl_log1p("ds_user_count").alias("_c2"),
        _pl_finite("ds_coverage").alias("_c3"),
        _pl_finite("ds_date_coverage").alias("_c4"),
        _pl_zero("ds_underutilized").alias("_c5"),
        _pl_zero("ds_pbvkxvd").alias("_c6"),
        _pl_finite("ds_pyramid_mult").alias("_c7"),
        _pl_log1p("field_alpha_count_max").alias("_c8"),
        _pl_finite("field_coverage_min").alias("_c9"),
        _pl_finite("field_date_coverage_min").alias("_c10"),
        *[_pl_zero(c).alias(f"_s{i}") for i, c in enumerate(_ZERO_DEFAULT_STRUCT_COLS)],
        reg_e.replace_strict(_REGION_IDX, default=float(len(REGION_LIST) - 1), return_dtype=pl.Float64).alias("_c36"),
        neu_e.replace_strict(_NEU_IDX, default=float(len(NEU_LIST) - 1), return_dtype=pl.Float64).alias("_c37"),
        neu_e.is_in(list(CLUSTER_FRIENDLY_NEU)).cast(pl.Float64).alias("_c38"),
        cat_e.replace_strict(_CAT_IDX, default=float(len(CAT_LIST) - 1), return_dtype=pl.Float64).alias("_c39"),
        _pl_log1p("decay").alias("_c40"),
        _pl_finite("truncation").alias("_c41"),
        (pl.col("nan_handling").cast(pl.String).fill_null("").str.to_uppercase() == "ON").cast(pl.Float64).alias("_c42"),
        (pl.col("mode").cast(pl.String).fill_null("").str.to_uppercase() == "FULL").cast(pl.Float64).alias("_c43"),
        _pl_finite("ds_value_score").alias("_c44"),
        ds_ypu_log.alias("_c45"),
        _pl_log1p("field_user_count_max").alias("_c46"),
        f_ypu_log.alias("_c47"),
    ]
    if include_postsim:
        exprs.extend(_pl_finite(c).alias(f"_p{i}") for i, c in enumerate(POSTSIM_EXTRA_FEATURES))

    non_eb = df.select(exprs).to_numpy()
    X[:, :48] = non_eb[:, :48]
    X[:, 48:56] = eb.transform_frame(_normalize_eb_frame(df))
    if include_postsim:
        X[:, 56:] = non_eb[:, 48:]
    return X, feat_names


def build_feature_matrix(
    rows: dict[str, list[Any]] | pl.DataFrame,
    eb: HierarchicalEB,
    include_postsim: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Construct the vectorized float64 physics + EB feature matrix."""
    if isinstance(rows, pl.DataFrame):
        return _build_feature_matrix_polars(rows, eb, include_postsim=include_postsim)
    n = len(rows["region"])
    feat_names = list(BASE_PHYSICS_FEATURES) + (list(POSTSIM_EXTRA_FEATURES) if include_postsim else [])
    X = np.empty((n, len(feat_names)), dtype=np.float64)
    if n == 0:
        return X, feat_names

    regs, cats, neus, skels, dss = _normalize_eb_columns(rows)

    ac = _col_float(rows["ds_alpha_count"])
    uc = _col_float(rows["ds_user_count"])
    fac = _col_float(rows["field_alpha_count_max"])
    dec = _col_float(rows["decay"])

    X[:, 0] = _log1p_nonneg(ac)
    ac_valid = np.isfinite(ac) & (ac >= 0.0)
    X[:, 1] = np.where(
        ac_valid,
        np.searchsorted(_ALPHA_BUCKET_EDGES, np.where(ac_valid, ac, 0.0), side="right").astype(np.float64),
        -1.0,
    )
    X[:, 2] = _log1p_nonneg(uc)
    X[:, 3] = _col_float(rows["ds_coverage"])
    X[:, 4] = _col_float(rows["ds_date_coverage"])
    X[:, 5] = _col_float_zero(rows["ds_underutilized"])
    X[:, 6] = _col_float_zero(rows["ds_pbvkxvd"])
    X[:, 7] = _col_float(rows["ds_pyramid_mult"])
    X[:, 8] = _log1p_nonneg(fac)
    X[:, 9] = _col_float(rows["field_coverage_min"])
    X[:, 10] = _col_float(rows["field_date_coverage_min"])
    for offset, col_name in enumerate(_ZERO_DEFAULT_STRUCT_COLS, start=11):
        X[:, offset] = _col_float_zero(rows[col_name])

    reg_default = float(len(REGION_LIST) - 1)
    neu_default = float(len(NEU_LIST) - 1)
    cat_default = float(len(CAT_LIST) - 1)
    reg_get, neu_get, cat_get = _REGION_IDX.get, _NEU_IDX.get, _CAT_IDX.get
    X[:, 36] = np.fromiter((reg_get(r, reg_default) for r in regs), dtype=np.float64, count=n)
    X[:, 37] = np.fromiter((neu_get(u, neu_default) for u in neus), dtype=np.float64, count=n)
    X[:, 38] = np.fromiter((1.0 if u in CLUSTER_FRIENDLY_NEU else 0.0 for u in neus), dtype=np.float64, count=n)
    X[:, 39] = np.fromiter((cat_get(c, cat_default) for c in cats), dtype=np.float64, count=n)
    X[:, 40] = _log1p_nonneg(dec)
    X[:, 41] = _col_float(rows["truncation"])
    X[:, 42] = np.fromiter(
        (1.0 if str(v or "").upper() == "ON" else 0.0 for v in rows["nan_handling"]),
        dtype=np.float64,
        count=n,
    )
    X[:, 43] = np.fromiter(
        (1.0 if str(v or "").upper() == "FULL" else 0.0 for v in rows["mode"]),
        dtype=np.float64,
        count=n,
    )
    vscore = _col_float(rows["ds_value_score"]) if "ds_value_score" in rows else np.full(n, np.nan, dtype=np.float64)
    fuc = _col_float(rows["field_user_count_max"]) if "field_user_count_max" in rows else np.full(n, np.nan, dtype=np.float64)
    ds_ypu_raw = np.where(np.isfinite(ac) & np.isfinite(uc), np.maximum(0.0, ac) / np.maximum(1.0, uc), np.nan)
    f_ypu_raw = np.where(np.isfinite(fac) & np.isfinite(fuc), np.maximum(0.0, fac) / np.maximum(1.0, fuc), np.nan)
    X[:, 44] = vscore
    X[:, 45] = _log1p_nonneg(ds_ypu_raw)
    X[:, 46] = _log1p_nonneg(fuc)
    X[:, 47] = _log1p_nonneg(f_ypu_raw)
    X[:, 48:56] = eb.transform_batch(regs, cats, neus, skels, dss)

    if include_postsim:
        for offset, col_name in enumerate(POSTSIM_EXTRA_FEATURES, start=56):
            X[:, offset] = _col_float(rows[col_name])
    return X, feat_names


# ---------------------------------------------------------------------------
# Evaluation Metrics (Pure NumPy)
# ---------------------------------------------------------------------------

def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = _average_ranks(y_score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-based average ranks with proper tie handling (matching scipy.stats.rankdata)."""
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    n = len(sorted_v)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sorted_v[1:] != sorted_v[:-1]
    edges = np.flatnonzero(diff)
    starts, ends = edges[:-1], edges[1:]
    avg = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def r2_rmse_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, RMSE, MAE, and tie-aware Spearman rank correlation with empty/constant guards."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    n = len(y_true)
    if n == 0:
        return {"r2": math.nan, "rmse": math.nan, "mae": math.nan, "spearman": math.nan}
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else math.nan
    rmse = math.sqrt(ss_res / n)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    if n < 2:
        rho = math.nan
    else:
        rt = _average_ranks(y_true)
        rp = _average_ranks(y_pred)
        rt -= rt.mean()
        rp -= rp.mean()
        denom = float(np.linalg.norm(rt) * np.linalg.norm(rp))
        rho = float(np.dot(rt, rp) / denom) if denom > 1e-12 else math.nan
    return {
        "r2": round(r2, 4) if math.isfinite(r2) else math.nan,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "spearman": round(rho, 4) if math.isfinite(rho) else math.nan,
    }


def _stratified_or_random_folds(y: np.ndarray, k: int = 5, stratify: bool = False, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    folds = np.zeros(n, dtype=np.int32)
    if stratify:
        for cls in (0, 1):
            cidx = np.where((y > 0.5) == bool(cls))[0]
            rng.shuffle(cidx)
            folds[cidx] = np.arange(len(cidx), dtype=np.int32) % k
    else:
        perm = rng.permutation(n)
        folds[perm] = np.arange(n, dtype=np.int32) % k
    return folds


def _top_importances(feat_names: list[str], imps: np.ndarray, top_k: int = 12) -> list[tuple[str, float]]:
    pairs = [(fn, round(float(v), 4)) for fn, v in zip(feat_names, imps)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def _fill_eb_cols(
    X_mat: np.ndarray,
    sub_idx: np.ndarray | None,
    col_dict: dict[str, list[Any]] | pl.DataFrame,
    eb_obj: HierarchicalEB,
    eb_start_col: int,
    *,
    normalized_frame: bool = False,
) -> np.ndarray:
    """Copy ``X_mat[sub_idx]`` (or all rows if ``sub_idx is None``) and overwrite its 8 EB columns."""
    out = X_mat.copy() if sub_idx is None else X_mat[sub_idx].copy()
    if out.shape[0] == 0:
        return out
    if isinstance(col_dict, pl.DataFrame):
        frame = col_dict if sub_idx is None else col_dict[sub_idx]
        if not normalized_frame:
            frame = _normalize_eb_frame(frame)
        out[:, eb_start_col : eb_start_col + 8] = eb_obj.transform_frame(frame)
        return out
    regs, cats, neus, skels, dss = _normalize_eb_columns(col_dict, sub_idx)
    out[:, eb_start_col : eb_start_col + 8] = eb_obj.transform_batch(regs, cats, neus, skels, dss)
    return out


def _fit_cv_and_ensemble(
    sub_df: pl.DataFrame,
    y: np.ndarray,
    *,
    prior_m: float,
    fold_seed: int,
    stratify: bool,
    gbdt_kwargs: dict[str, Any],
    seed_pre: int,
    seed_post: int | None = None,
    n_folds: int = 5,
    n_models: int = 3,
    top_k_imp: int = 12,
) -> dict[str, Any]:
    """Run K-fold out-of-fold EB + HistGBDT CV and full-data BootstrapPhysicsEnsemble fitting.

    When ``seed_post`` is provided, fits both pre-sim (base physics) and post-sim (base + postsim
    extra) views while fitting each fold's ``HierarchicalEB`` once per fold.
    """
    include_postsim = seed_post is not None
    n = len(sub_df)
    oof_pre = np.zeros(n, dtype=np.float64)
    oof_post = np.zeros(n, dtype=np.float64) if include_postsim else None

    eb_df = sub_df.select(_EB_SOURCE_COLS)
    eb_norm = _normalize_eb_frame(eb_df)
    eb_full = HierarchicalEB(prior_m=prior_m).fit(eb_norm, y, normalized=True)
    X_all, fnames_all = build_feature_matrix(sub_df, eb_full, include_postsim=include_postsim)
    n_base = len(BASE_PHYSICS_FEATURES)
    eb_start_col = n_base - 8
    fnames_pre = fnames_all[:n_base]
    X_pre = X_all[:, :n_base] if include_postsim else X_all
    X_post = X_all if include_postsim else None

    if n == 1:
        oof_pre[:] = eb_full.global_mean
        if oof_post is not None:
            oof_post[:] = eb_full.global_mean
    elif n >= 2:
        eff_folds = min(n_folds, n)
        folds = _stratified_or_random_folds(y, k=eff_folds, stratify=stratify, seed=fold_seed)
        for fold in range(eff_folds):
            tr = np.where(folds != fold)[0]
            va = np.where(folds == fold)[0]
            if len(tr) == 0 or len(va) == 0:
                continue
            eb_f = HierarchicalEB(prior_m=prior_m).fit(eb_norm[tr], y[tr], normalized=True)

            Xtr_pre = _fill_eb_cols(X_pre, tr, eb_norm, eb_f, eb_start_col, normalized_frame=True)
            Xva_pre = _fill_eb_cols(X_pre, va, eb_norm, eb_f, eb_start_col, normalized_frame=True)
            m_pre = NumpyHistGBDT(**gbdt_kwargs, seed=seed_pre + fold).fit(Xtr_pre, y[tr])
            oof_pre[va] = m_pre.predict(Xva_pre)

            if include_postsim:
                assert X_post is not None and oof_post is not None and seed_post is not None
                Xtr_post = _fill_eb_cols(X_post, tr, eb_norm, eb_f, eb_start_col, normalized_frame=True)
                Xva_post = _fill_eb_cols(X_post, va, eb_norm, eb_f, eb_start_col, normalized_frame=True)
                m_post = NumpyHistGBDT(**gbdt_kwargs, seed=seed_post + fold).fit(Xtr_post, y[tr])
                oof_post[va] = m_post.predict(Xva_post)

    model_pre = BootstrapPhysicsEnsemble(n_models=n_models, **gbdt_kwargs, seed=seed_pre).fit(X_pre, y)
    imp_pre = _top_importances(fnames_pre, model_pre.feature_importances_, top_k_imp)

    res: dict[str, Any] = {
        "eb": eb_full,
        "fnames_pre": fnames_pre,
        "oof_pre": oof_pre,
        "model_pre": model_pre,
        "imp_pre": imp_pre,
    }
    if include_postsim:
        assert X_post is not None and oof_post is not None and seed_post is not None
        model_post = BootstrapPhysicsEnsemble(n_models=n_models, **gbdt_kwargs, seed=seed_post).fit(X_post, y)
        res["fnames_post"] = fnames_all
        res["oof_post"] = oof_post
        res["model_post"] = model_post
        res["imp_post"] = _top_importances(fnames_all, model_post.feature_importances_, top_k_imp)
    return res


def _safe_mean(arr: np.ndarray) -> float:
    return float(arr.mean()) if len(arr) else math.nan


def _round_finite(val: float, digits: int) -> float:
    return round(float(val), digits) if math.isfinite(val) else math.nan


# ---------------------------------------------------------------------------
# Model Training Pipeline (5-Fold Out-of-Fold EB + Pure-NumPy HistGBDT Ensemble)
# ---------------------------------------------------------------------------

def train_prior_models(df: pl.DataFrame, verbose: bool = True) -> dict[str, Any]:
    """Train 3 models (P_pass, PROD_CORRELATION, CLUSTER_TEST) + cell evidence tables."""
    t0 = time.time()
    # --- Build Cell Evidence Counts for UCB & Safe HIGH_RISK_DEAD Tagging ---
    # Track exact sample counts for (region, dataset, skeleton_family) and (region, dataset, skeleton_family, neu)
    valid_df = df.filter(
        pl.col("sharpe").is_not_null() & pl.col("sharpe").is_finite()
        & pl.col("fitness").is_not_null() & pl.col("fitness").is_finite()
    )
    n_valid = len(valid_df)

    def _agg_cells(frame: pl.DataFrame, group_cols: list[str]) -> dict[tuple[str, ...], dict[str, float]]:
        if frame.is_empty():
            return {}
        g = frame.group_by(group_cols).agg(
            pl.len().alias("_n"),
            pl.col("_passed").sum().alias("_passes"),
            pl.col("_s").max().alias("_max_s"),
            pl.col("_f").max().alias("_max_f"),
            pl.col("_s").sum().alias("_sum_s"),
        )
        key_cols = [g[c].to_list() for c in group_cols]
        ns = g["_n"].to_list()
        passes_l = g["_passes"].to_list()
        max_s_l = g["_max_s"].to_list()
        max_f_l = g["_max_f"].to_list()
        sum_s_l = g["_sum_s"].to_list()
        return {
            key: {
                "n": int(n_val),
                "passes": int(p_val),
                "max_s": float(ms) if (ms is not None and math.isfinite(ms)) else -99.0,
                "max_f": float(mf) if (mf is not None and math.isfinite(mf)) else -99.0,
                "sum_s": float(ss),
            }
            for key, n_val, p_val, ms, mf, ss in zip(
                zip(*key_cols), ns, passes_l, max_s_l, max_f_l, sum_s_l
            )
        }

    cell_frame = valid_df.select(
        _pl_norm_str("region", "OTHER", upper=True, alias="_region"),
        _pl_norm_str("primary_dataset", "unknown", alias="_primary_dataset"),
        _pl_norm_str("skeleton_family", "plain", alias="_skeleton_family"),
        _pl_norm_str("neutralization", "OTHER", upper=True, alias="_neutralization"),
        pl.col("sharpe").cast(pl.Float64).alias("_s"),
        pl.col("fitness").cast(pl.Float64).alias("_f"),
    ).with_columns(
        ((pl.col("_s") >= 1.58) & (pl.col("_f") >= 1.0)).cast(pl.Int64).alias("_passed")
    )
    cell_rds: dict[tuple[str, str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset", "_skeleton_family"]
    )
    cell_rdsn: dict[tuple[str, str, str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset", "_skeleton_family", "_neutralization"]
    )
    ds_region_counts: dict[tuple[str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset"]
    )

    # --- Dataset-Intrinsic Empirical Retention & Performance Priors ---
    # Summarizes average performance, IS->OS/2Y decay, IC retention, margin/BE, and LOW_DURATION traps per (region, dataset).
    dataset_priors: dict[tuple[str, str], dict[str, Any]] = {}
    if not valid_df.is_empty():
        schema_v = valid_df.schema
        opt_os = (
            pl.col("os_retention").cast(pl.Float64)
            if "os_retention" in schema_v
            else pl.lit(None, dtype=pl.Float64)
        )
        opt_ic = (
            pl.col("ic_retention").cast(pl.Float64)
            if "ic_retention" in schema_v
            else pl.lit(None, dtype=pl.Float64)
        )
        opt_mbe = (
            pl.col("margin_be_ratio").cast(pl.Float64)
            if "margin_be_ratio" in schema_v
            else pl.lit(None, dtype=pl.Float64)
        )
        opt_ld = (
            pl.col("has_low_duration").cast(pl.Int64).fill_null(0)
            if "has_low_duration" in schema_v
            else pl.lit(0, dtype=pl.Int64)
        )
        opt_prod = (
            pl.coalesce([pl.col("prod_corr").cast(pl.Float64), pl.col("local_prod_est").cast(pl.Float64)])
            if ("prod_corr" in schema_v and "local_prod_est" in schema_v)
            else pl.lit(None, dtype=pl.Float64)
        )
        ds_prof = (
            valid_df.select(
                _pl_norm_str("region", "OTHER", upper=True, alias="_reg"),
                _pl_norm_str("primary_dataset", "unknown", alias="_ds"),
                pl.col("sharpe").cast(pl.Float64).alias("_s"),
                pl.col("fitness").cast(pl.Float64).alias("_f"),
                opt_os.alias("_os_ret"),
                opt_ic.alias("_ic_ret"),
                opt_mbe.alias("_mbe"),
                opt_ld.alias("_ld"),
                opt_prod.alias("_prod"),
            )
            .filter(pl.col("_ds") != "unknown")
            .group_by(["_reg", "_ds"])
            .agg(
                pl.len().alias("n"),
                ((pl.col("_s") >= 1.58) & (pl.col("_f") >= 1.0)).sum().alias("passes"),
                pl.col("_s").mean().alias("mean_s"),
                pl.col("_s").max().alias("max_s"),
                pl.col("_f").mean().alias("mean_f"),
                pl.col("_mbe").mean().alias("mean_mbe"),
                pl.col("_os_ret").mean().alias("mean_os_ret"),
                pl.col("_os_ret").count().alias("n_os_ret"),
                pl.col("_ic_ret").mean().alias("mean_ic_ret"),
                pl.col("_ic_ret").count().alias("n_ic_ret"),
                pl.col("_prod").mean().alias("mean_prod"),
                pl.col("_ld").sum().alias("n_low_dur"),
            )
        )
        for row in ds_prof.to_dicts():
            n_row = int(row["n"] or 0)
            n_ld = int(row["n_low_dur"] or 0)
            ld_rate = n_ld / max(1, n_row)
            dataset_priors[(str(row["_reg"]), str(row["_ds"]))] = {
                "n": n_row,
                "passes": int(row["passes"] or 0),
                "pass_rate": round(int(row["passes"] or 0) / max(1, n_row), 4),
                "mean_sharpe": _round_finite(_safe_float(row["mean_s"]), 3),
                "max_sharpe": _round_finite(_safe_float(row["max_s"]), 3),
                "mean_fitness": _round_finite(_safe_float(row["mean_f"]), 3),
                "mean_margin_be": _round_finite(_safe_float(row["mean_mbe"]), 3),
                "mean_os_retention": _round_finite(_safe_float(row["mean_os_ret"]), 3),
                "n_os_retention": int(row["n_os_ret"] or 0),
                "mean_ic_retention": _round_finite(_safe_float(row["mean_ic_ret"]), 3),
                "n_ic_retention": int(row["n_ic_ret"] or 0),
                "mean_prod": _round_finite(_safe_float(row["mean_prod"]), 4),
                "n_low_duration": n_ld,
                "low_duration_rate": round(ld_rate, 4),
                "low_duration_blocked": bool(n_ld >= 2 and ld_rate >= 0.45),
            }

    # --- Model 1: Signal Pass Rate P(S >= 1.58 & F >= 1.0) ---
    y_pass = cell_frame["_passed"].to_numpy().astype(np.float64, copy=False)
    pass_sub = 0.20 if n_valid > 50000 else (0.50 if n_valid > 15000 else 0.80)
    pass_min_leaf = 50 if n_valid >= 200 else max(2, n_valid // 4)
    res_pass = _fit_cv_and_ensemble(
        valid_df,
        y_pass,
        prior_m=25.0,
        fold_seed=42,
        stratify=True,
        gbdt_kwargs={
            "task": "classification", "n_estimators": 40, "max_depth": 4, "lr": 0.10,
            "reg_lambda": 8.0, "min_leaf": pass_min_leaf, "n_bins": 23, "subsample": pass_sub, "colsample": 0.65,
        },
        seed_pre=42,
    )
    fnames_pre = res_pass["fnames_pre"]
    eb_pass = res_pass["eb"]
    oof_pass = res_pass["oof_pre"]
    model_pass = res_pass["model_pre"]
    imp_pass = res_pass["imp_pre"]

    auc_pass = roc_auc_score(y_pass, oof_pass)
    brier_pass = float(np.mean((y_pass - oof_pass) ** 2)) if len(y_pass) else math.nan
    eps = 1e-6
    logloss_pass = (
        float(-np.mean(y_pass * np.log(np.clip(oof_pass, eps, 1 - eps)) +
                       (1 - y_pass) * np.log(np.clip(1 - oof_pass, eps, 1 - eps))))
        if len(y_pass) else math.nan
    )

    if verbose:
        print(f"[build] Model 1 P(S>=1.58 & F>=1.0): n={n_valid} (pos={int(y_pass.sum())}, rate={_safe_mean(y_pass):.3%}) | "
              f"5-fold CV AUC={auc_pass:.4f}, Brier={brier_pass:.4f}, LogLoss={logloss_pass:.4f}", flush=True)

    # --- Model 2: Production Crowding E[PROD_CORRELATION] (Pre-Sim & Post-Sim+lPC) ---
    prod_df = df.filter(pl.col("prod_corr").is_not_null() & pl.col("prod_corr").is_finite())
    n_prod = len(prod_df)
    y_prod = prod_df["prod_corr"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    prod_min_leaf = 12 if n_prod >= 60 else max(2, n_prod // 4)
    res_prod = _fit_cv_and_ensemble(
        prod_df,
        y_prod,
        prior_m=10.0,
        fold_seed=43,
        stratify=False,
        gbdt_kwargs={
            "task": "regression", "n_estimators": 65, "max_depth": 3, "lr": 0.06,
            "reg_lambda": 8.0, "min_leaf": prod_min_leaf, "subsample": 0.8, "colsample": 0.8,
        },
        seed_pre=142,
        seed_post=242,
    )
    fnames_post = res_prod["fnames_post"]
    eb_prod = res_prod["eb"]
    cv_prod_pre = r2_rmse_spearman(y_prod, res_prod["oof_pre"])
    cv_prod_post = r2_rmse_spearman(y_prod, res_prod["oof_post"])
    model_prod_pre = res_prod["model_pre"]
    model_prod_post = res_prod["model_post"]
    imp_prod_pre = res_prod["imp_pre"]
    imp_prod_post = res_prod["imp_post"]

    if verbose:
        print(f"[build] Model 2 E[PROD_CORRELATION]: n={n_prod} (mean={_safe_mean(y_prod):.4f}) | "
              f"Pre-Sim CV R2={cv_prod_pre['r2']:.4f}, RMSE={cv_prod_pre['rmse']:.4f}, rho={cv_prod_pre['spearman']:.4f} | "
              f"Post-Sim(+lPC) CV R2={cv_prod_post['r2']:.4f}, RMSE={cv_prod_post['rmse']:.4f}, rho={cv_prod_post['spearman']:.4f}")

    # --- Model 3: Cluster Sharpe E[CLUSTER_TEST] (Pre-Sim & Post-Sim) ---
    clust_df = df.filter(pl.col("cluster_test").is_not_null() & pl.col("cluster_test").is_finite())
    n_clust = len(clust_df)
    y_clust = clust_df["cluster_test"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    clust_sub = 0.45 if n_clust > 10000 else 0.80
    clust_min_leaf = 20 if n_clust >= 100 else max(2, n_clust // 4)
    res_clust = _fit_cv_and_ensemble(
        clust_df,
        y_clust,
        prior_m=10.0,
        fold_seed=44,
        stratify=False,
        gbdt_kwargs={
            "task": "regression", "n_estimators": 45, "max_depth": 3, "lr": 0.08,
            "reg_lambda": 8.0, "min_leaf": clust_min_leaf, "n_bins": 23, "subsample": clust_sub, "colsample": 0.65,
        },
        seed_pre=342,
        seed_post=442,
    )
    eb_clust = res_clust["eb"]
    oof_clust_pre = res_clust["oof_pre"]
    oof_clust_post = res_clust["oof_post"]
    cv_clust_pre = r2_rmse_spearman(y_clust, oof_clust_pre)
    cv_clust_post = r2_rmse_spearman(y_clust, oof_clust_post)
    auc_clust_pre = roc_auc_score((y_clust >= 1.58).astype(np.float64), oof_clust_pre)
    auc_clust_post = roc_auc_score((y_clust >= 1.58).astype(np.float64), oof_clust_post)
    model_clust_pre = res_clust["model_pre"]
    model_clust_post = res_clust["model_post"]
    imp_clust_pre = res_clust["imp_pre"]
    imp_clust_post = res_clust["imp_post"]

    if verbose:
        print(f"[build] Model 3a E[CLUSTER_TEST] (all): n={n_clust} (mean={_safe_mean(y_clust):.4f}, pass>=1.58={_safe_mean((y_clust>=1.58).astype(np.float64)):.1%}) | "
              f"Pre-Sim CV R2={cv_clust_pre['r2']:.4f}, RMSE={cv_clust_pre['rmse']:.4f}, AUC(>=1.58)={auc_clust_pre:.4f} | "
              f"Post-Sim CV R2={cv_clust_post['r2']:.4f}, RMSE={cv_clust_post['rmse']:.4f}, AUC(>=1.58)={auc_clust_post:.4f}", flush=True)

    # --- Model 3b: Conditional Cluster Sharpe E[CLUSTER_TEST | S>=1.58 & F>=1.0] ---
    # Mathematically required so P(pass & CLUST>=1.58) = P(pass) * P(CLUST>=1.58 | pass) without double-counting!
    clust_cond_df = df.filter(
        pl.col("cluster_test").is_not_null() & pl.col("cluster_test").is_finite()
        & pl.col("sharpe").is_not_null() & pl.col("sharpe").is_finite()
        & pl.col("fitness").is_not_null() & pl.col("fitness").is_finite()
        & (pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.0)
    )
    n_cc = len(clust_cond_df)
    y_cc = clust_cond_df["cluster_test"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    cc_min_leaf = 15 if n_cc >= 75 else max(2, n_cc // 4)
    res_cc = _fit_cv_and_ensemble(
        clust_cond_df,
        y_cc,
        prior_m=10.0,
        fold_seed=45,
        stratify=False,
        gbdt_kwargs={
            "task": "regression", "n_estimators": 50, "max_depth": 3, "lr": 0.07,
            "reg_lambda": 8.0, "min_leaf": cc_min_leaf, "n_bins": 23, "subsample": 0.8, "colsample": 0.7,
        },
        seed_pre=542,
    )
    eb_cc_full = res_cc["eb"]
    oof_cc_pre = res_cc["oof_pre"]
    cv_cc_pre = r2_rmse_spearman(y_cc, oof_cc_pre)
    auc_cc_pre = roc_auc_score((y_cc >= 1.58).astype(np.float64), oof_cc_pre)
    model_clust_cond = res_cc["model_pre"]
    imp_clust_cond = res_cc["imp_pre"]

    if verbose:
        print(f"[build] Model 3b E[CLUSTER_TEST | pass]: n={n_cc} (mean={_safe_mean(y_cc):.4f}, pass>=1.58={_safe_mean((y_cc>=1.58).astype(np.float64)):.1%}) | "
              f"Pre-Sim CV R2={cv_cc_pre['r2']:.4f}, RMSE={cv_cc_pre['rmse']:.4f}, AUC(>=1.58)={auc_cc_pre:.4f}", flush=True)
        print(f"[build] Training finished in {time.time()-t0:.1f}s", flush=True)

    return {
        "version": 3,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fnames_pre": fnames_pre,
        "fnames_post": fnames_post,
        "eb_pass": eb_pass,
        "eb_prod": eb_prod,
        "eb_clust": eb_clust,
        "eb_clust_cond": eb_cc_full,
        "model_pass": model_pass,
        "model_prod_pre": model_prod_pre,
        "model_prod_post": model_prod_post,
        "model_clust_pre": model_clust_pre,
        "model_clust_post": model_clust_post,
        "model_clust_cond": model_clust_cond,
        "cell_rds": cell_rds,
        "cell_rdsn": cell_rdsn,
        "ds_region_counts": ds_region_counts,
        "dataset_priors": dataset_priors,
        "cv_metrics": {
            "pass": {
                "n": n_valid, "pos": int(y_pass.sum()), "pos_rate": _round_finite(_safe_mean(y_pass), 5),
                "auc": _round_finite(auc_pass, 4), "brier": _round_finite(brier_pass, 4), "logloss": _round_finite(logloss_pass, 4),
            },
            "prod_pre": {"n": n_prod, "mean": _round_finite(_safe_mean(y_prod), 4), **cv_prod_pre},
            "prod_post": {"n": n_prod, "mean": _round_finite(_safe_mean(y_prod), 4), **cv_prod_post},
            "clust_pre": {"n": n_clust, "mean": _round_finite(_safe_mean(y_clust), 4), "auc_158": _round_finite(auc_clust_pre, 4), **cv_clust_pre},
            "clust_post": {"n": n_clust, "mean": _round_finite(_safe_mean(y_clust), 4), "auc_158": _round_finite(auc_clust_post, 4), **cv_clust_post},
            "clust_cond": {"n": n_cc, "mean": _round_finite(_safe_mean(y_cc), 4), "auc_158": _round_finite(auc_cc_pre, 4), **cv_cc_pre},
        },
        "feature_importance": {
            "pass": imp_pass,
            "prod_pre": imp_prod_pre,
            "prod_post": imp_prod_post,
            "clust_pre": imp_clust_pre,
            "clust_post": imp_clust_post,
            "clust_cond": imp_clust_cond,
        },
    }


# ---------------------------------------------------------------------------
# GrandMaster Utility + UCB + 70/30 Exploit/Explore Scoring
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def compute_gm_utility_and_ucb(
    p_pass: float,
    p_pass_std: float,
    pred_prod: float,
    pred_prod_std: float,
    pred_clust: float,
    pred_clust_std: float,
    region: str,
    is_single_dataset: int,
    ds_underutilized: int,
    ds_pbvkxvd: int,
    ds_pyramid_mult: float,
    is_pp_eligible: int,
    cell_n_rds: int,
    cell_rdsn_stats: dict[str, float] | None,
    beta: float = 0.50,
    *,
    book_marginal_mult: float = 1.0,
) -> dict[str, Any]:
    """Compute GrandMaster expected utility (pred_mean), epistemic uncertainty, UCB score,
    and MNAR-safe action tag (never hard-kills under-explored libraries)."""
    # Effective multiplier: GLB single-dataset + UU + PBVkxVD => 3.0 + (pyr - 1.0) = 3.0..3.4x
    if region == "GLB" and is_single_dataset and (ds_pbvkxvd or ds_underutilized):
        mult_eff = 3.0 + max(0.0, (ds_pyramid_mult - 1.0))
    else:
        mult_eff = max(1.0, ds_pyramid_mult)

    # Cluster test probability proxy (only active for GLB PBVkxVD or EUR/CHN)
    p_clust_ok = _sigmoid((pred_clust - 1.58) / 0.16)
    # Quality Factor penalty for high PROD_CORRELATION (steep decay above 0.55)
    prod_pen = max(0.05, 1.0 - 2.2 * (max(0.0, pred_prod - 0.35) ** 2))
    # Dual [Power Pool + Regular] bonus (EygJeO4: D1 + uu + <=8 ops + <=3 fields)
    pp_bonus = 1.15 if (is_pp_eligible and ds_underutilized) else 1.0
    bm_mult = max(0.15, float(book_marginal_mult)) if math.isfinite(book_marginal_mult) else 1.0

    pred_mean = float(p_pass * mult_eff * p_clust_ok * prod_pen * pp_bonus * bm_mult)

    # Epistemic uncertainty: combines finite-sample radius 1/sqrt(n+1) + tree ensemble variance
    count_unc = 1.0 / math.sqrt(cell_n_rds + 1.0)
    ens_unc = float(p_pass_std + 0.5 * pred_prod_std + 0.25 * pred_clust_std)
    # Scale uncertainty to utility units so beta ~ 0.5 gives sensible Exploit/Explore balance
    uncertainty = float(mult_eff * bm_mult * (0.28 * count_unc + 0.60 * ens_unc))
    ucb_score = float(pred_mean + beta * uncertainty)

    # MNAR-safe tagging: NEVER hard-kill new or under-explored combinations!
    if cell_n_rds < 5:
        action_tag = "EXPLORE_HIGH_UNCERTAINTY"
    elif (
        cell_rdsn_stats is not None
        and cell_rdsn_stats["n"] >= 8
        and cell_rdsn_stats["passes"] == 0
        and cell_rdsn_stats["max_s"] < 1.25
    ):
        action_tag = "HIGH_RISK_DEAD"
    elif pred_mean >= 0.35:
        action_tag = "EXPLOIT_TOP"
    else:
        action_tag = "NEUTRAL"

    return {
        "mult_eff": round(mult_eff, 2),
        "pred_mean": round(pred_mean, 4),
        "uncertainty": round(uncertainty, 4),
        "ucb_score": round(ucb_score, 4),
        "count_unc": round(count_unc, 4),
        "ens_unc": round(ens_unc, 4),
        "action_tag": action_tag,
    }
