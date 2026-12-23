/* Fused C99 + OpenMP histogram GBDT kernel for tools/_prior_models.py.
 *
 * Implements exact-parity uint8 binning, sibling-histogram-subtraction tree
 * fitting with stable index partitioning, and flat-array prediction updates.
 * Compiled lazily on demand with strict `-O3 -Wall -Wextra -Werror` and cached
 * by source SHA-256; callers transparently fall back to pure NumPy if gcc is
 * unavailable.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Bin all columns of row-major float64 X (n_rows x n_cols) into Fortran-order
 * uint8 Xb_f (n_rows x n_cols), matching np.searchsorted(..., side="right")
 * with non-finite values mapped to min(edge_len + 1, n_bins).
 */
void apply_bins_u8(
    const double *X_c,
    int n_rows,
    int n_cols,
    const double *edges_flat,
    const int32_t *edge_offs,
    const int32_t *edge_lens,
    int n_bins,
    uint8_t *Xb_f
) {
    #pragma omp parallel for schedule(static) if(n_rows >= 1024 && n_cols >= 4)
    for (int j = 0; j < n_cols; ++j) {
        const double *edges = edges_flat + (size_t)edge_offs[j];
        int elen = edge_lens[j];
        int nan_bin = elen + 1;
        if (nan_bin > n_bins) nan_bin = n_bins;
        uint8_t nan_u8 = (uint8_t)nan_bin;
        uint8_t *out_col = Xb_f + (size_t)j * (size_t)n_rows;

        for (int i = 0; i < n_rows; ++i) {
            double v = X_c[(size_t)i * (size_t)n_cols + (size_t)j];
            if (!isfinite(v)) {
                out_col[i] = nan_u8;
                continue;
            }
            /* Binary search (side="right"): first index where edges[lo] > v */
            int lo = 0, hi = elen;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (edges[mid] <= v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo > n_bins) lo = n_bins;
            out_col[i] = (uint8_t)lo;
        }
    }
}

static void build_hists_range(
    const uint8_t *Xb_f,
    int n_rows,
    const int32_t *col_ids,
    int n_cols,
    const int32_t *idx,
    int n_node,
    int full_slice,
    const double *g,
    const double *h,
    int n_bins,
    double *g_out,
    double *h_out,
    int64_t *c_out
) {
    #pragma omp parallel for schedule(static) if(n_node >= 512 && n_cols >= 4)
    for (int ci = 0; ci < n_cols; ++ci) {
        const uint8_t *col = Xb_f + (size_t)col_ids[ci] * (size_t)n_rows;
        double *go = g_out + (size_t)ci * (size_t)n_bins;
        double *ho = h_out + (size_t)ci * (size_t)n_bins;
        int64_t *co = c_out + (size_t)ci * (size_t)n_bins;
        memset(go, 0, (size_t)n_bins * sizeof(double));
        memset(co, 0, (size_t)n_bins * sizeof(int64_t));
        if (h != NULL) {
            memset(ho, 0, (size_t)n_bins * sizeof(double));
            if (full_slice) {
                for (int r = 0; r < n_node; ++r) {
                    uint8_t b = col[r];
                    if ((int)b < n_bins) {
                        go[b] += g[r];
                        ho[b] += h[r];
                        co[b] += 1;
                    }
                }
            } else {
                for (int i = 0; i < n_node; ++i) {
                    int r = idx[i];
                    uint8_t b = col[r];
                    if ((int)b < n_bins) {
                        go[b] += g[r];
                        ho[b] += h[r];
                        co[b] += 1;
                    }
                }
            }
        } else {
            if (full_slice) {
                for (int r = 0; r < n_node; ++r) {
                    uint8_t b = col[r];
                    if ((int)b < n_bins) {
                        go[b] += g[r];
                        co[b] += 1;
                    }
                }
            } else {
                for (int i = 0; i < n_node; ++i) {
                    int r = idx[i];
                    uint8_t b = col[r];
                    if ((int)b < n_bins) {
                        go[b] += g[r];
                        co[b] += 1;
                    }
                }
            }
            for (int b = 0; b < n_bins; ++b) {
                ho[b] = (double)co[b];
            }
        }
    }
}

typedef struct {
    const uint8_t *Xb_f;
    int n_rows;
    const int32_t *col_ids;
    int n_cols;
    const double *g;
    const double *h;
    int n_bins;
    int max_depth;
    int min_leaf;
    double reg_lambda;
    int32_t *idx;
    int32_t *tmp_idx;
    double *gain_acc;
    int16_t *out_feat;
    int16_t *out_thresh;
    int32_t *out_left;
    int32_t *out_right;
    double *out_val;
    double *out_gain;
    int node_count;
    int max_nodes;
} TreeCtx;

static int build_node_rec(
    TreeCtx *ctx,
    int lo,
    int hi,
    int depth,
    int full_slice,
    double *g_hist,
    double *h_hist,
    int64_t *c_hist,
    double *scratch_g,
    double *scratch_h,
    int64_t *scratch_c
) {
    int n_node = hi - lo;
    double G = 0.0;
    double H = 0.0;
    if (full_slice) {
        for (int r = 0; r < n_node; ++r) {
            G += ctx->g[r];
        }
        if (ctx->h != NULL) {
            for (int r = 0; r < n_node; ++r) {
                H += ctx->h[r];
            }
        } else {
            H = (double)n_node;
        }
    } else {
        const int32_t *sub = ctx->idx + lo;
        for (int i = 0; i < n_node; ++i) {
            G += ctx->g[sub[i]];
        }
        if (ctx->h != NULL) {
            for (int i = 0; i < n_node; ++i) {
                H += ctx->h[sub[i]];
            }
        } else {
            H = (double)n_node;
        }
    }

    int nid = ctx->node_count++;
    double leaf_val = -G / (H + ctx->reg_lambda);
    ctx->out_feat[nid] = -1;
    ctx->out_thresh[nid] = 0;
    ctx->out_left[nid] = nid;
    ctx->out_right[nid] = nid;
    ctx->out_val[nid] = leaf_val;
    ctx->out_gain[nid] = 0.0;

    if (depth >= ctx->max_depth || n_node < 2 * ctx->min_leaf || H <= 1e-12 || ctx->node_count + 2 > ctx->max_nodes) {
        return nid;
    }

    int n_cols = ctx->n_cols;
    int n_bins = ctx->n_bins;
    size_t hist_elems = (size_t)n_cols * (size_t)n_bins;

    if (g_hist == NULL) {
        g_hist = scratch_g;
        h_hist = scratch_h;
        c_hist = scratch_c;
        scratch_g += hist_elems;
        scratch_h += hist_elems;
        scratch_c += hist_elems;
        build_hists_range(
            ctx->Xb_f, ctx->n_rows, ctx->col_ids, n_cols,
            ctx->idx + lo, n_node, full_slice,
            ctx->g, ctx->h, n_bins, g_hist, h_hist, c_hist
        );
    }

    double reg_lambda = ctx->reg_lambda;
    double parent_score = (G * G) / (H + reg_lambda);
    double best_gain = 1e-7;
    int best_ci = -1;
    int best_bin = -1;
    int min_leaf = ctx->min_leaf;

    for (int ci = 0; ci < n_cols; ++ci) {
        const double *go = g_hist + (size_t)ci * (size_t)n_bins;
        const double *ho = h_hist + (size_t)ci * (size_t)n_bins;
        const int64_t *co = c_hist + (size_t)ci * (size_t)n_bins;
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int b = 0; b < n_bins - 1; ++b) {
            gl += go[b];
            hl += ho[b];
            cl += co[b];
            int64_t cr = (int64_t)n_node - cl;
            if (cl < min_leaf || cr < min_leaf) continue;
            double hr = H - hl;
            if (hl <= 1e-12 || hr <= 1e-12) continue;
            double gr = G - gl;
            double gain = (gl * gl) / (hl + reg_lambda) + (gr * gr) / (hr + reg_lambda) - parent_score;
            if (gain > best_gain) {
                best_gain = gain;
                best_ci = ci;
                best_bin = b;
            }
        }
    }

    if (best_ci < 0) {
        return nid;
    }

    int best_feat = ctx->col_ids[best_ci];
    ctx->gain_acc[best_feat] += best_gain;
    ctx->out_feat[nid] = (int16_t)best_feat;
    ctx->out_thresh[nid] = (int16_t)best_bin;
    ctx->out_gain[nid] = best_gain;

    /* Stable partition of idx[lo..hi) into left [lo..mid) and right [mid..hi) */
    const uint8_t *split_col = ctx->Xb_f + (size_t)best_feat * (size_t)ctx->n_rows;
    int32_t *sub = ctx->idx + lo;
    int32_t *tmp = ctx->tmp_idx + lo;
    int n_left = 0;
    int n_right = 0;
    if (full_slice) {
        for (int r = 0; r < n_node; ++r) {
            if ((int)split_col[r] <= best_bin) {
                sub[n_left++] = r;
            } else {
                tmp[n_right++] = r;
            }
        }
    } else {
        for (int i = 0; i < n_node; ++i) {
            int r = sub[i];
            if ((int)split_col[r] <= best_bin) {
                sub[n_left++] = r;
            } else {
                tmp[n_right++] = r;
            }
        }
    }
    if (n_right > 0) {
        memcpy(sub + n_left, tmp, (size_t)n_right * sizeof(int32_t));
    }
    int mid = lo + n_left;

    int next_depth = depth + 1;
    int can_l = (next_depth < ctx->max_depth) && (n_left >= 2 * min_leaf);
    int can_r = (next_depth < ctx->max_depth) && (n_right >= 2 * min_leaf);

    double *lg = NULL, *lh = NULL, *rg = NULL, *rh = NULL;
    int64_t *lc = NULL, *rc = NULL;
    double *next_sg = scratch_g;
    double *next_sh = scratch_h;
    int64_t *next_sc = scratch_c;

    if (can_l || can_r) {
        /* Sibling histogram subtraction: compute smaller child in next scratch slot
         * and overwrite parent buffer in-place for the larger sibling! */
        double *small_g = scratch_g;
        double *small_h = scratch_h;
        int64_t *small_c = scratch_c;
        next_sg = scratch_g + hist_elems;
        next_sh = scratch_h + hist_elems;
        next_sc = scratch_c + hist_elems;

        if (n_left <= n_right) {
            build_hists_range(
                ctx->Xb_f, ctx->n_rows, ctx->col_ids, n_cols,
                ctx->idx + lo, n_left, 0,
                ctx->g, ctx->h, n_bins, small_g, small_h, small_c
            );
            lg = small_g;
            lh = small_h;
            lc = small_c;
            if (can_r) {
                for (size_t k = 0; k < hist_elems; ++k) {
                    g_hist[k] -= small_g[k];
                    double hv = h_hist[k] - small_h[k];
                    h_hist[k] = hv > 0.0 ? hv : 0.0;
                    int64_t cv = c_hist[k] - small_c[k];
                    c_hist[k] = cv > 0 ? cv : 0;
                }
                rg = g_hist;
                rh = h_hist;
                rc = c_hist;
            }
        } else {
            build_hists_range(
                ctx->Xb_f, ctx->n_rows, ctx->col_ids, n_cols,
                ctx->idx + mid, n_right, 0,
                ctx->g, ctx->h, n_bins, small_g, small_h, small_c
            );
            rg = small_g;
            rh = small_h;
            rc = small_c;
            if (can_l) {
                for (size_t k = 0; k < hist_elems; ++k) {
                    g_hist[k] -= small_g[k];
                    double hv = h_hist[k] - small_h[k];
                    h_hist[k] = hv > 0.0 ? hv : 0.0;
                    int64_t cv = c_hist[k] - small_c[k];
                    c_hist[k] = cv > 0 ? cv : 0;
                }
                lg = g_hist;
                lh = h_hist;
                lc = c_hist;
            }
        }
    }

    /* Recurse on the smaller child first (it uses small_*, freeing next_sg on return),
     * while the larger sibling holds parent's buffer untouched until smaller finishes! */
    int left_id, right_id;
    if (n_left <= n_right) {
        left_id = build_node_rec(ctx, lo, mid, next_depth, 0, lg, lh, lc, next_sg, next_sh, next_sc);
        right_id = build_node_rec(ctx, mid, hi, next_depth, 0, rg, rh, rc, scratch_g, scratch_h, scratch_c);
    } else {
        right_id = build_node_rec(ctx, mid, hi, next_depth, 0, rg, rh, rc, next_sg, next_sh, next_sc);
        left_id = build_node_rec(ctx, lo, mid, next_depth, 0, lg, lh, lc, scratch_g, scratch_h, scratch_c);
    }
    ctx->out_left[nid] = left_id;
    ctx->out_right[nid] = right_id;
    return nid;
}

/* Fit one histogram tree and update raw[0..n_rows-1] += lr * pred in-place.
 * Returns the number of nodes written into out_* arrays (or -1 on allocation failure).
 */
int fit_and_update_tree_u8(
    const uint8_t *Xb_f,
    int n_rows,
    const int32_t *col_ids,
    int n_cols,
    int32_t *idx,
    int32_t *tmp_idx,
    int n_sub,
    int full_slice,
    const double *g,
    const double *h,
    int n_bins,
    int max_depth,
    int min_leaf,
    double reg_lambda,
    double lr,
    double *gain_acc,
    double *raw,
    int16_t *out_feat,
    int16_t *out_thresh,
    int32_t *out_left,
    int32_t *out_right,
    double *out_val,
    double *out_gain,
    int max_nodes
) {
    /* Depth stack requires at most (max_depth + 1) histogram slots because we
     * recurse on the smaller child first and reuse parent's slot for larger child. */
    int slots = max_depth + 2;
    size_t hist_elems = (size_t)n_cols * (size_t)n_bins;
    size_t total_elems = (size_t)slots * hist_elems;

    double *scratch_g = (double *)malloc(total_elems * sizeof(double));
    double *scratch_h = (double *)malloc(total_elems * sizeof(double));
    int64_t *scratch_c = (int64_t *)malloc(total_elems * sizeof(int64_t));
    if (!scratch_g || !scratch_h || !scratch_c) {
        free(scratch_g);
        free(scratch_h);
        free(scratch_c);
        return -1;
    }

    TreeCtx ctx;
    ctx.Xb_f = Xb_f;
    ctx.n_rows = n_rows;
    ctx.col_ids = col_ids;
    ctx.n_cols = n_cols;
    ctx.g = g;
    ctx.h = h;
    ctx.n_bins = n_bins;
    ctx.max_depth = max_depth;
    ctx.min_leaf = min_leaf;
    ctx.reg_lambda = reg_lambda;
    ctx.idx = idx;
    ctx.tmp_idx = tmp_idx;
    ctx.gain_acc = gain_acc;
    ctx.out_feat = out_feat;
    ctx.out_thresh = out_thresh;
    ctx.out_left = out_left;
    ctx.out_right = out_right;
    ctx.out_val = out_val;
    ctx.out_gain = out_gain;
    ctx.node_count = 0;
    ctx.max_nodes = max_nodes;

    build_node_rec(&ctx, 0, n_sub, 0, full_slice, NULL, NULL, NULL, scratch_g, scratch_h, scratch_c);

    free(scratch_g);
    free(scratch_h);
    free(scratch_c);

    /* Branchless flat-array prediction update in-place across all n_rows */
    #pragma omp parallel for schedule(static) if(n_rows >= 4096)
    for (int i = 0; i < n_rows; ++i) {
        int nid = 0;
        while (out_feat[nid] >= 0) {
            uint8_t b = Xb_f[(size_t)out_feat[nid] * (size_t)n_rows + (size_t)i];
            nid = ((int)b <= (int)out_thresh[nid]) ? out_left[nid] : out_right[nid];
        }
        raw[i] += lr * out_val[nid];
    }

    return ctx.node_count;
}
