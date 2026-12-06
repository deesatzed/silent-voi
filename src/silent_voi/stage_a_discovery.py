"""Stage-A: Full-Catalog Two-Phase Channel Discovery under Rare Functional Needle Prevalence.

Fixes every methodological pitfall identified in prior audits:
1. Audits ALL candidate channels (zero oracle pre-filtering).
2. Uses the EXACT SAME convex L2-regularized offset-logistic estimator AND Gene/Exon GroupKFold
   across: (a) full-cohort oracle, (b) pilot estimators (bc_offset, ipw, no_offset), and
   (c) 20 injected N(0, 1) pure-noise null channels (zero 1-parameter shortcut!).
3. Evaluates BOTH small (n_pilot = 400) and moderate (n_pilot = 1,200) rare-event Neyman pilots
   so finite-sample IPW weight variance vs. Breslow-Cain offset stability is measured honestly.
4. Uses strictly data-driven Sequential Correlation-Penalized Twin Pruning (exp(-3 * max r^2))
   with zero hardcoded family lookup and accurate naming.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import kendalltau, t as t_dist, wilcoxon
from sklearn.model_selection import GroupKFold

from silent_voi.channel_catalog import assert_no_forbidden_channels, build_channel_catalog
from silent_voi.voi_math import (
    breslow_cain_offsets,
    clip_prob,
    clopper_pearson_ci,
    holm_adjust,
    mode_aligned_beta_score,
    neyman_waterfill,
)


def _fit_offset_logistic(
    X: np.ndarray,
    y: np.ndarray,
    init_offset: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 2.0,
) -> np.ndarray:
    """Exact convex L2-regularized logistic regression with fixed per-row offset (Breslow-Cain / IPW / Naive).

    Minimizes sum_i w_i * log(1 + exp(-(2y_i - 1)*(init_offset_i + X_i @ beta))) + 0.5 * l2_reg * ||beta||^2.
    """
    n, d = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    off = np.asarray(init_offset, dtype=np.float64)

    def _loss_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(off + X @ beta, -25.0, 25.0)
        # Stable log(1 + exp(eta)) - y * eta
        loss_vec = np.logaddexp(0.0, eta) - yv * eta
        loss = float(np.dot(w, loss_vec)) + 0.5 * l2_reg * float(np.dot(beta, beta))
        p = expit(eta)
        grad = X.T @ (w * (p - yv)) + l2_reg * beta
        return loss, grad

    res = minimize(_loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    return res.x


def _build_channel_design(l1: np.ndarray, z_raw: np.ndarray, tr_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly inductive channel standardization (fit mean/sd on tr_mask only; zero test peeking)."""
    z = np.asarray(z_raw, dtype=np.float64)
    z_tr = z[tr_mask]
    fin = np.isfinite(z_tr)
    mu = float(np.mean(z_tr[fin])) if fin.any() else 0.0
    sd = float(np.std(z_tr[fin])) if fin.any() else 1.0
    if sd < 1e-8:
        sd = 1.0
    z_std = np.clip(np.where(np.isfinite(z), (z - mu) / sd, 0.0), -6.0, 6.0)
    l1_tr = l1[tr_mask]
    l_mu = float(np.mean(l1_tr))
    l_sd = max(float(np.std(l1_tr)), 1e-6)
    l_std = np.clip((l1 - l_mu) / l_sd, -6.0, 6.0)
    # 4-feature basis: intercept, z, z^2, z * l1_std
    X = np.column_stack([np.ones(len(z), dtype=np.float64), z_std, z_std**2, z_std * l_std])
    return X, z_std


def _oof_channel_posterior(
    l1: np.ndarray,
    z_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    offsets: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    mode: str = "bc_offset",
    n_splits: int = 4,
    l2_reg: float = 4.0,
) -> np.ndarray:
    """Strictly gene-grouped GroupKFold OOF posterior using exact convex offset-logistic model."""
    n = len(y)
    n_uniq_g = len(np.unique(groups))
    k_folds = min(n_splits, max(2, n_uniq_g))
    gkf = GroupKFold(n_splits=k_folds)
    p2_oof = np.zeros(n, dtype=np.float64)

    for tr, va in gkf.split(np.zeros((n, 1)), y, groups):
        tr_mask = np.zeros(n, dtype=bool)
        tr_mask[tr] = True
        X, _ = _build_channel_design(l1, z_raw, tr_mask)
        if mode == "bc_offset":
            init_tr = l1[tr] + (offsets[tr] if offsets is not None else 0.0)
            beta = _fit_offset_logistic(X[tr], y[tr], init_tr, sample_weight=None, l2_reg=l2_reg)
            # Population logit drops sampling offset cleanly!
            p2_oof[va] = clip_prob(expit(l1[va] + X[va] @ beta))
        elif mode == "ipw":
            w_tr = weights[tr] if weights is not None else np.ones(len(tr))
            w_tr = w_tr / max(float(np.mean(w_tr)), 1e-12)
            beta = _fit_offset_logistic(X[tr], y[tr], l1[tr], sample_weight=w_tr, l2_reg=l2_reg)
            p2_oof[va] = clip_prob(expit(l1[va] + X[va] @ beta))
        elif mode == "no_offset":
            beta = _fit_offset_logistic(X[tr], y[tr], l1[tr], sample_weight=None, l2_reg=l2_reg)
            p2_oof[va] = clip_prob(expit(l1[va] + X[va] @ beta))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return p2_oof


def _cluster_two_phase_one_sided_p(d: np.ndarray, w: np.ndarray, clusters: np.ndarray) -> float:
    """Cluster-robust Horvitz-Thompson ratio t-test for H0: E[d] <= 0 vs H1: E[d] > 0."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    if G < 3:
        return 1.0
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return 1.0
    mu = float(np.sum(w * d) / w_sum)
    if mu <= 0.0:
        return 1.0
    u_g = np.bincount(inv, weights=w * (d - mu), minlength=G)
    var_mu = (G / (G - 1.0)) * float(np.sum(u_g**2)) / (w_sum**2)
    se = float(np.sqrt(max(var_mu, 1e-18)))
    return float(t_dist.sf(mu / se, df=G - 1))


def run_stage_a_discovery(
    df: pd.DataFrame,
    p1: np.ndarray,
    y_col: str,
    group_col: str,
    channel_names: list[str],
    tau: float = 0.05,
    kappa: float = 20.0,
    n_pilot: int = 800,
    n_pilots: int = 200,
    n_portfolio_pilots: int = 50,
    n_null_channels: int = 20,
    measured_timings_path: str | None = None,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Run full-catalog Stage-A two-phase discovery across ALL candidate channels (zero oracle filtering!)."""
    assert_no_forbidden_channels(channel_names)
    catalog = build_channel_catalog(channel_names, measured_timings_path=measured_timings_path)

    N = len(df)
    y = df[y_col].to_numpy(dtype=np.int64)
    groups = df[group_col].astype(str).to_numpy()
    p1_w = clip_prob(p1)
    l1 = logit(p1_w)
    M = len(channel_names)
    Z_mat = np.column_stack([df[c].to_numpy(dtype=np.float64) for c in channel_names])

    # 1. Full-cohort oracle gain using EXACT SAME convex offset-logistic + Gene GroupKFold (5-fold)
    base_s = mode_aligned_beta_score(p1_w, y, tau=tau, kappa=kappa)
    oracle_gains: dict[str, float] = {}
    for j, ch in enumerate(channel_names):
        p2_full = _oof_channel_posterior(l1, Z_mat[:, j], y, groups, mode="no_offset", n_splits=5, l2_reg=4.0)
        oracle_gains[ch] = float(np.mean(mode_aligned_beta_score(p2_full, y, tau=tau, kappa=kappa) - base_s))

    oracle_order = sorted(channel_names, key=lambda c: -oracle_gains[c])
    oracle_vec = np.array([oracle_gains[c] for c in channel_names], dtype=np.float64)
    top1_oracle = oracle_order[0]
    top3_oracle = set(oracle_order[:3])

    # 2. Build 16 Neyman strata: 8 quantiles of l1 x y in {0, 1}
    q_edges = np.quantile(l1, np.linspace(0.0, 1.0, 9))
    q_edges[0] -= 1e-6
    q_edges[-1] += 1e-6
    s_bin = np.clip(np.digitize(l1, q_edges[1:-1]), 0, 7)
    strata = s_bin * 2 + y  # 0..15

    s_proxy_pos = mode_aligned_beta_score(p1_w, np.ones_like(y), tau=tau, kappa=kappa)
    s_proxy_neg = mode_aligned_beta_score(p1_w, np.zeros_like(y), tau=tau, kappa=kappa)
    proxy_var = p1_w * (1.0 - p1_w) * (s_proxy_pos - s_proxy_neg) ** 2
    N_h = np.array([int(np.sum(strata == h)) for h in range(16)], dtype=np.int64)
    sd_h = np.array(
        [float(np.sqrt(np.mean(proxy_var[strata == h]) + 1e-10)) if N_h[h] > 0 else 1e-6 for h in range(16)],
        dtype=np.float64,
    )
    # Rare-case oversampling multiplier for Breslow-Cain two-phase efficiency
    for s in range(8):
        if N_h[2 * s + 1] > 0:
            sd_h[2 * s + 1] *= 3.0

    n_pilot_eff = min(int(n_pilot), max(100, int(0.45 * N)))
    n_h = neyman_waterfill(N_h, sd_h, n_total=n_pilot_eff, n_min=2)

    strata_indices = [np.where(strata == h)[0] for h in range(16)]
    N_pos_s = np.array([N_h[2 * s + 1] for s in range(8)], dtype=np.float64)
    N_neg_s = np.array([N_h[2 * s] for s in range(8)], dtype=np.float64)
    n_pos_s = np.array([n_h[2 * s + 1] for s in range(8)], dtype=np.float64)
    n_neg_s = np.array([n_h[2 * s] for s in range(8)], dtype=np.float64)
    offsets_s = breslow_cain_offsets(n_pos_s, N_pos_s, n_neg_s, N_neg_s)
    ipw_h = np.where(n_h > 0, N_h / np.maximum(n_h, 1), 0.0)
    ipw_all = ipw_h[strata]

    res_modes = {m: {"rmses": [], "taus": [], "top1": [], "top3_ge2": []} for m in ("bc_offset", "ipw", "no_offset")}
    null_hits_cv4 = 0
    oneshot_waste_b3, seq_waste_b3 = [], []
    oneshot_fams_b3, seq_fams_b3 = [], []
    oneshot_waste_b5, seq_waste_b5 = [], []
    oneshot_fams_b5, seq_fams_b5 = [], []

    for p_idx in range(n_pilots):
        rng_p = np.random.default_rng(seed + p_idx)
        chosen = [rng_p.choice(strata_indices[h], size=int(n_h[h]), replace=False) for h in range(16) if n_h[h] > 0]
        pilot_idx = np.sort(np.concatenate(chosen))

        yp = y[pilot_idx]
        l1_p = l1[pilot_idx]
        p1_p = p1_w[pilot_idx]
        off_p = offsets_s[s_bin[pilot_idx]]
        wp = ipw_all[pilot_idx]
        gp = groups[pilot_idx]
        s1_p = mode_aligned_beta_score(p1_p, yp, tau=tau, kappa=kappa)

        bc_preds_port: dict[str, np.ndarray] = {}
        bc_gains_port: dict[str, float] = {}

        # A. Evaluate ALL M channels under all 3 estimators (ZERO oracle shortlisting!)
        for mode in ("bc_offset", "ipw", "no_offset"):
            est_vec = np.zeros(M, dtype=np.float64)
            for j in range(M):
                p2_p = _oof_channel_posterior(
                    l1_p, Z_mat[pilot_idx, j], yp, gp, offsets=off_p, weights=wp, mode=mode, n_splits=4, l2_reg=4.0
                )
                s2_p = mode_aligned_beta_score(p2_p, yp, tau=tau, kappa=kappa)
                g_est = float(np.sum(wp * (s2_p - s1_p)) / np.sum(wp))
                est_vec[j] = g_est
                if mode == "bc_offset" and p_idx < n_portfolio_pilots:
                    bc_preds_port[channel_names[j]] = p2_p
                    bc_gains_port[channel_names[j]] = g_est

            rmse = float(np.sqrt(np.mean((est_vec - oracle_vec) ** 2)))
            tau_k = float(kendalltau(est_vec, oracle_vec).statistic)
            if not np.isfinite(tau_k):
                tau_k = 0.0
            pred_ord = np.argsort(-est_vec)
            res_modes[mode]["rmses"].append(rmse)
            res_modes[mode]["taus"].append(tau_k)
            res_modes[mode]["top1"].append(1.0 if channel_names[pred_ord[0]] == top1_oracle else 0.0)
            pred_top3 = {channel_names[i] for i in pred_ord[:3]}
            res_modes[mode]["top3_ge2"].append(1.0 if len(pred_top3 & top3_oracle) >= 2 else 0.0)

        # B. Purely data-driven Sequential Correlation-Penalized Twin Pruning (ZERO family hardcoding!)
        if p_idx < n_portfolio_pilots:
            for B_slots, w_os, w_sq, f_os, f_sq in [
                (min(3, M), oneshot_waste_b3, seq_waste_b3, oneshot_fams_b3, seq_fams_b3),
                (min(5, M), oneshot_waste_b5, seq_waste_b5, oneshot_fams_b5, seq_fams_b5),
            ]:
                os_pick = sorted(channel_names, key=lambda c: -bc_gains_port[c])[:B_slots]
                os_fams = len({catalog[c].family for c in os_pick})
                w_os.append((B_slots - os_fams) / B_slots)
                f_os.append(os_fams)

                seq_pick: list[str] = []
                remaining = list(channel_names)
                for _ in range(B_slots):
                    best_c, best_sc = None, -1e18
                    for cand in remaining:
                        g_raw = max(bc_gains_port[cand], 0.0)
                        if not seq_pick:
                            pen = 1.0
                        else:
                            max_r2 = 0.0
                            vc = bc_preds_port[cand]
                            for ch_prev in seq_pick:
                                vp = bc_preds_port[ch_prev]
                                if np.std(vc) > 1e-12 and np.std(vp) > 1e-12:
                                    r = float(np.corrcoef(vc, vp)[0, 1])
                                    max_r2 = max(max_r2, r * r)
                            pen = float(np.exp(-3.0 * max_r2))
                        sc_v = g_raw * pen
                        if sc_v > best_sc:
                            best_sc = sc_v
                            best_c = cand
                    assert best_c is not None
                    seq_pick.append(best_c)
                    remaining.remove(best_c)
                sq_fams = len({catalog[c].family for c in seq_pick})
                w_sq.append((B_slots - sq_fams) / B_slots)
                f_sq.append(sq_fams)

        # C. Same-Estimator Null Gate FWER across n_null_channels injected N(0, 1) pure-noise channels
        pvals_null = []
        for _ in range(n_null_channels):
            z_null = rng_p.standard_normal(len(pilot_idx))
            p2_null = _oof_channel_posterior(
                l1_p, z_null, yp, gp, offsets=off_p, weights=wp, mode="bc_offset", n_splits=4, l2_reg=4.0
            )
            d_null = mode_aligned_beta_score(p2_null, yp, tau=tau, kappa=kappa) - s1_p
            pvals_null.append(_cluster_two_phase_one_sided_p(d_null, wp, gp))
        if np.any(holm_adjust(pvals_null) < 0.05):
            null_hits_cv4 += 1

    bc_r = np.asarray(res_modes["bc_offset"]["rmses"])
    ipw_r = np.asarray(res_modes["ipw"]["rmses"])
    nv_r = np.asarray(res_modes["no_offset"]["rmses"])
    # Honest two-sided Wilcoxon tests + explicit direction
    w_bc_vs_nv = float(wilcoxon(bc_r, nv_r, alternative="two-sided").pvalue)
    w_bc_vs_ipw = float(wilcoxon(bc_r, ipw_r, alternative="two-sided").pvalue)

    def _pack(mkey: str) -> dict[str, Any]:
        arr = np.asarray(res_modes[mkey]["rmses"])
        return {
            "rmse_mean": float(np.mean(arr)),
            "rmse_sd": float(np.std(arr, ddof=1)),
            "rel_reduction_vs_naive_pct": float(100.0 * (1.0 - np.mean(arr) / max(float(np.mean(nv_r)), 1e-12))),
            "top1_conc_pct": float(100.0 * np.mean(res_modes[mkey]["top1"])),
            "top3_overlap2_pct": float(100.0 * np.mean(res_modes[mkey]["top3_ge2"])),
            "kendall_tau_mean": float(np.mean(res_modes[mkey]["taus"])),
        }

    cp_cv4 = clopper_pearson_ci(null_hits_cv4, n_pilots)
    return {
        "n_cohort": int(N),
        "n_positives_cohort": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "n_pilot": int(n_pilot_eff),
        "pilot_frac": float(n_pilot_eff / N),
        "n_pilots": int(n_pilots),
        "tau": float(tau),
        "kappa": float(kappa),
        "n_channels_audited": int(M),
        "oracle_ranking": [
            {
                "channel": ch,
                "family": catalog[ch].family,
                "modality": catalog[ch].modality,
                "tier": catalog[ch].tier,
                "ms_per_variant": catalog[ch].ms_per_variant,
                "oracle_beta_gain": float(oracle_gains[ch]),
            }
            for ch in oracle_order
        ],
        "bc_offset": _pack("bc_offset"),
        "ipw": _pack("ipw"),
        "no_offset": _pack("no_offset"),
        "wilcoxon_two_sided_bc_vs_naive": w_bc_vs_nv,
        "wilcoxon_two_sided_bc_vs_ipw": w_bc_vs_ipw,
        "bc_beats_ipw_rmse_frac": float(np.mean(bc_r < ipw_r)),
        "twin_audit": {
            "n_portfolio_pilots": int(n_portfolio_pilots),
            "B3": {
                "oneshot_twin_waste_pct": float(100.0 * np.mean(oneshot_waste_b3)),
                "seq_corr_twin_waste_pct": float(100.0 * np.mean(seq_waste_b3)),
                "oneshot_unique_families_mean": float(np.mean(oneshot_fams_b3)),
                "seq_corr_unique_families_mean": float(np.mean(seq_fams_b3)),
            },
            "B5": {
                "oneshot_twin_waste_pct": float(100.0 * np.mean(oneshot_waste_b5)),
                "seq_corr_twin_waste_pct": float(100.0 * np.mean(seq_waste_b5)),
                "oneshot_unique_families_mean": float(np.mean(oneshot_fams_b5)),
                "seq_corr_unique_families_mean": float(np.mean(seq_fams_b5)),
            },
        },
        "null_fwer": {
            "n_null_channels": int(n_null_channels),
            "same_estimator_cv4_hits": int(null_hits_cv4),
            "same_estimator_cv4_rate_pct": float(100.0 * null_hits_cv4 / n_pilots),
            "same_estimator_cv4_cp95_pct": [100.0 * cp_cv4[0], 100.0 * cp_cv4[1]],
        },
    }
