#!/usr/bin/env python3
"""Checkpoint 1 (Option C-Lean): Experimental Fairness & VOI Dispersion Ablations.

Zero new API calls — runs entirely on locked cohort parquets under identical nested
5-fold outer x 3-fold inner Gene GroupKFold splits.

Tests every first-principles Phase 1 & Phase 2 question:
1. Full 2x2 factorial universal ceilings:
   - Stage1_Only (Policy A)
   - Screen_100 (Policy B: Stage-1 + nested-selected local screen)
   - HeavyFrontier_100 (Policy C: Stage-1 + AlphaGenome, no local screen)
   - FullFusion_100 (Policy D: Stage-1 + local screen + AlphaGenome, latency = screen + hf)
2. Exact fold-local matched-budget top-K routing (identical integer K_f per fold, zero overshoot):
   - Cascade_Random (20-seed mean)
   - Cascade_Risk (highest p_scr)
   - Cascade_BU (-|logit(p_scr) - logit(tau)|)
   - Cascade_VOI_ConstSigma (VOI with constant training-fold RMS sigma, GH-31)
   - Cascade_VOI_PermSigma (VOI with within-fold permuted sigma, 20-seed mean, GH-31)
   - Cascade_VOI_Learned_GH7 (original 7-node GH VOI with learned sigma(X))
   - Cascade_VOI_Learned_GH31 (31-node high-precision GH VOI with learned sigma(X))
   - Cascade_DirectGain_RB (cross-fitted Rao-Blackwellized expected flip-utility learner)
   - Cascade_DirectGain_Raw (cross-fitted realized Delta-NB learner)
   - Oracle_Flip (achievable posterior-flip ceiling: knows p_casc, zero y peeking)
   - Oracle_Realized (clairvoyant hindsight ceiling: knows y and p_casc)
   Plus streaming-threshold twins (Cascade_BU_Stream, Cascade_VOI_Stream) to quantify drift.
3. Diagnostics:
   - GH-7 vs GH-31 max/mean numerical divergence & rank correlation
   - Dispersion calibration (predicted sigma vs realized |Delta logit|, Spearman/Pearson + quintile RMS)
   - Predicted VOI vs realized expected & empirical utility gain (Spearman + top-decile lift)
   - Full 4-way positive overlap & absolute sensitivity (vs FullFusion_100, HeavyFrontier_100, and all y=1)
   - Complete per-fold nested selection manifest proving zero outer-fold leakage.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path("/Volumes/WS4TB/silent_voi")
sys.path.insert(0, str(ROOT / "src"))

import silent_voi  # noqa: E402, F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from scipy.stats import beta as beta_dist, spearmanr  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from silent_voi.channel_catalog import assert_no_forbidden_channels, build_channel_catalog  # noqa: E402
from silent_voi.splicing_features import STAGE1_CORE_FEATURES  # noqa: E402
from silent_voi.stage_b_triage import (  # noqa: E402
    _fit_channel_p2_and_sigma,
    _fit_stage1_oof_and_pred,
    _select_inner_oof_portfolio,
    _standardize_inductive,
)
from silent_voi.voi_math import (  # noqa: E402
    clip_prob,
    cluster_ratio_bootstrap,
    coherent_gh_voi,
    row_vickers_nb,
)

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "results" / "checkpoints"
TIMINGS_PATH = str(CKPT_DIR / "measured_timings.json")

# High-precision 31-node probabilist's Gauss-Hermite quadrature to test GH-7 kink accuracy
_GH31_X, _GH31_W = np.polynomial.hermite.hermgauss(31)
GH31_NODES = np.sqrt(2.0) * _GH31_X
GH31_WEIGHTS = _GH31_W / np.sqrt(np.pi)


def coherent_gh31_voi(p1: np.ndarray, sigma: np.ndarray, tau: float) -> np.ndarray:
    """High-precision 31-node Gauss-Hermite coherent VOI with 46-step exact martingale shift."""
    p1 = clip_prob(p1)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    l1 = logit(p1)
    lo = -14.0 * np.ones_like(p1)
    hi = 14.0 * np.ones_like(p1)
    nodes = GH31_NODES[None, :]
    weights = GH31_WEIGHTS[None, :]
    l1_col = l1[:, None]
    sig_col = sigma[:, None]
    for _ in range(46):
        mid = 0.5 * (lo + hi)
        val = np.sum(weights * expit(l1_col + mid[:, None] + sig_col * nodes), axis=1)
        lo = np.where(val < p1, mid, lo)
        hi = np.where(val >= p1, mid, hi)
    mu = 0.5 * (lo + hi)
    p2_grid = expit(l1_col + mu[:, None] + sig_col * nodes)
    ev_after = np.sum(weights * np.maximum(0.0, (p2_grid - tau) / (1.0 - tau)), axis=1)
    ev_before = np.maximum(0.0, (p1 - tau) / (1.0 - tau))
    return np.maximum(0.0, ev_after - ev_before)


def exact_topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Select exact top-k indices deterministically (mergesort, zero overshoot)."""
    n = len(scores)
    mask = np.zeros(n, dtype=bool)
    if k <= 0 or n == 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    mask[order[:k]] = True
    return mask


def expected_flip_utility(p_scr: np.ndarray, p_casc: np.ndarray, tau: float) -> np.ndarray:
    """Rao-Blackwellized expected utility gain of escalating from p_scr to p_casc under p_casc.

    Zero whenever decisions agree; strictly positive |p_casc - tau| / (1 - tau) whenever they flip.
    """
    d_scr = (p_scr >= tau).astype(np.float64)
    d_casc = (p_casc >= tau).astype(np.float64)
    return (d_casc - d_scr) * (p_casc - tau) / (1.0 - tau)


def fit_direct_gain_learners(
    X_mid_tr: np.ndarray,
    l_scr_tr: np.ndarray,
    p_scr_tr: np.ndarray,
    p_casc_tr: np.ndarray,
    y_tr: np.ndarray,
    X_mid_te: np.ndarray,
    l_scr_te: np.ndarray,
    tau: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit inductive Rao-Blackwellized and Raw realized-NB direct utility-gain learners."""
    X_tr_s, X_te_s = _standardize_inductive(X_mid_tr, X_mid_te)
    l_tau = float(logit(tau))
    F_tr = np.column_stack([X_tr_s, l_scr_tr, np.abs(l_scr_tr - l_tau)])
    F_te = np.column_stack([X_te_s, l_scr_te, np.abs(l_scr_te - l_tau)])

    # 1. Rao-Blackwellized expected decision-flip utility gain (non-negative, low variance)
    y_rb = expected_flip_utility(p_scr_tr, p_casc_tr, tau)
    reg_rb = LGBMRegressor(
        n_estimators=55,
        learning_rate=0.05,
        num_leaves=11,
        min_child_samples=20,
        reg_lambda=6.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    reg_rb.fit(F_tr, y_rb)
    pred_rb = reg_rb.predict(F_te)

    # 2. Raw realized Delta-NB target (higher variance, exact reviewer formula)
    y_raw = (row_vickers_nb(y_tr, p_casc_tr, tau) - row_vickers_nb(y_tr, p_scr_tr, tau)) / 1000.0
    reg_raw = LGBMRegressor(
        n_estimators=55,
        learning_rate=0.05,
        num_leaves=11,
        min_child_samples=20,
        reg_lambda=6.0,
        random_state=seed + 7,
        n_jobs=1,
        verbose=-1,
    )
    reg_raw.fit(F_tr, y_raw)
    pred_raw = reg_raw.predict(F_te)
    return pred_rb, pred_raw


def four_way_overlap(y: np.ndarray, p_pol: np.ndarray, p_ref: np.ndarray, tau: float) -> dict[str, Any]:
    """Complete 4-way positive overlap + absolute sensitivity + reference-relative miss bound."""
    pos = y == 1
    n_pos = int(np.sum(pos))
    c_pol = (p_pol >= tau) & pos
    c_ref = (p_ref >= tau) & pos
    tp_both = int(np.sum(c_pol & c_ref))
    tp_pol_only = int(np.sum(c_pol & (~c_ref)))
    tp_ref_only = int(np.sum((~c_pol) & c_ref))
    fn_both = int(np.sum((~c_pol) & (~c_ref) & pos))
    ref_caught = tp_both + tp_ref_only
    pol_caught = tp_both + tp_pol_only
    exact_ub95 = (
        0.0
        if ref_caught <= 0
        else (1.0 if tp_ref_only >= ref_caught else float(beta_dist.ppf(0.95, tp_ref_only + 1.0, ref_caught - tp_ref_only)))
    )
    fp_pol = int(np.sum((p_pol >= tau) & (~pos)))
    tn_pol = int(np.sum((p_pol < tau) & (~pos)))
    return {
        "n_known_positives": n_pos,
        "tp_both": tp_both,
        "tp_policy_only": tp_pol_only,
        "tp_ref_only_missed": tp_ref_only,
        "fn_both": fn_both,
        "policy_total_tp": pol_caught,
        "ref_total_tp": ref_caught,
        "policy_fp": fp_pol,
        "policy_tn": tn_pol,
        "absolute_sensitivity_pct": float(100.0 * pol_caught / max(n_pos, 1)),
        "ref_absolute_sensitivity_pct": float(100.0 * ref_caught / max(n_pos, 1)),
        "ref_relative_miss_rate_pct": float(100.0 * tp_ref_only / max(ref_caught, 1)),
        "ref_relative_exact_ub95_pct": float(100.0 * exact_ub95),
    }


def run_cohort_ablations(
    name: str,
    df: pd.DataFrame,
    stage1_cols: list[str],
    channel_names: list[str],
    y_col: str,
    group_col: str,
    tau: float,
    budget_fracs: list[float] | None = None,
    n_random_seeds: int = 20,
    seed: int = 20261206,
) -> dict[str, Any]:
    assert_no_forbidden_channels(stage1_cols)
    assert_no_forbidden_channels(channel_names)
    catalog = build_channel_catalog(channel_names, measured_timings_path=TIMINGS_PATH)
    if budget_fracs is None:
        budget_fracs = [0.05, 0.10, 0.25, 0.50]

    N = len(df)
    y = df[y_col].to_numpy(dtype=np.int64)
    groups = df[group_col].astype(str).to_numpy()
    X_all = df[stage1_cols].to_numpy(dtype=np.float64)
    Z_all = df[channel_names].to_numpy(dtype=np.float64)

    gkf_outer = GroupKFold(n_splits=5)
    splits = list(gkf_outer.split(X_all, y, groups))

    # Universal OOF predictions
    p1_oof = np.zeros(N, dtype=np.float64)
    p_scr_oof = np.zeros(N, dtype=np.float64)
    p_hf_oof = np.zeros(N, dtype=np.float64)
    p_casc_oof = np.zeros(N, dtype=np.float64)
    sig_learned_oof = np.zeros(N, dtype=np.float64)
    sig_const_oof = np.zeros(N, dtype=np.float64)
    voi_gh7_oof = np.zeros(N, dtype=np.float64)
    voi_gh31_oof = np.zeros(N, dtype=np.float64)
    voi_const_oof = np.zeros(N, dtype=np.float64)
    dg_rb_oof = np.zeros(N, dtype=np.float64)
    dg_raw_oof = np.zeros(N, dtype=np.float64)
    scr_ms_oof = np.zeros(N, dtype=np.float64)
    hf_ms_oof = np.zeros(N, dtype=np.float64)

    single_policies = [
        "Stage1_Only",
        "Screen_100",
        "HeavyFrontier_100",
        "FullFusion_100",
        "Cascade_Risk",
        "Cascade_BU",
        "Cascade_VOI_ConstSigma",
        "Cascade_VOI_Learned_GH7",
        "Cascade_VOI_Learned_GH31",
        "Cascade_DirectGain_RB",
        "Cascade_DirectGain_Raw",
        "Oracle_Flip",
        "Oracle_Realized",
        "Cascade_BU_Stream",
        "Cascade_VOI_Stream",
        "Cascade_Random_S0",
        "Cascade_VOI_PermSigma_S0",
    ]
    pfinal_b = {bf: {m: np.zeros(N, dtype=np.float64) for m in single_policies} for bf in budget_fracs}
    ms_b = {bf: {m: np.zeros(N, dtype=np.float64) for m in single_policies} for bf in budget_fracs}
    esc_b = {bf: {m: np.zeros(N, dtype=np.int8) for m in single_policies} for bf in budget_fracs}

    # Multi-seed storage for Random and Permuted-Sigma
    rand_nbs = {bf: np.zeros((n_random_seeds, N), dtype=np.float64) for bf in budget_fracs}
    perm_nbs = {bf: np.zeros((n_random_seeds, N), dtype=np.float64) for bf in budget_fracs}

    fold_manifest: list[dict[str, Any]] = []

    for f_idx, (tr, te) in enumerate(splits):
        X_tr, X_te = X_all[tr], X_all[te]
        y_tr, y_te = y[tr], y[te]
        g_tr, g_te = groups[tr], groups[te]
        Z_tr, Z_te = Z_all[tr], Z_all[te]

        p1_tr, p1_te = _fit_stage1_oof_and_pred(X_tr, y_tr, g_tr, X_te, seed=seed + f_idx * 17)
        p1_oof[te] = p1_te
        l1_tr, l1_te = logit(p1_tr), logit(p1_te)

        # Strictly nested inner-OOF selection (identical to stage_b_triage.py)
        portfolio, best_single, heavy_frontier, fold_gains = _select_inner_oof_portfolio(
            l1_tr, p1_tr, y_tr, g_tr, Z_tr, channel_names, catalog, tau=tau, B_slots=4
        )
        tier1 = [c for c in channel_names if catalog[c].tier == 1]
        tier2 = [c for c in channel_names if catalog[c].tier == 2]
        cheap_candidates = (
            sorted(tier1, key=lambda c: -fold_gains[c])[:2]
            + sorted(tier2, key=lambda c: -fold_gains[c])[:2]
        )
        eval_channels = list(dict.fromkeys(portfolio + [best_single, heavy_frontier] + cheap_candidates))
        hf_ms = float(catalog[heavy_frontier].ms_per_variant)
        fast_screens = [c for c in eval_channels if catalog[c].ms_per_variant <= 0.04 * hf_ms]
        screen_ch = (
            max(fast_screens, key=lambda c: fold_gains[c])
            if fast_screens
            else min(eval_channels, key=lambda c: catalog[c].ms_per_variant)
        )
        screen_ms = float(catalog[screen_ch].ms_per_variant)
        scr_ms_oof[te] = screen_ms
        hf_ms_oof[te] = hf_ms

        fold_manifest.append(
            {
                "fold": int(f_idx),
                "n_tr": int(len(tr)),
                "n_te": int(len(te)),
                "n_tr_genes": int(len(np.unique(g_tr))),
                "n_te_genes": int(len(np.unique(g_te))),
                "n_tr_pos": int(np.sum(y_tr)),
                "n_te_pos": int(np.sum(y_te)),
                "screen_ch": screen_ch,
                "screen_ms": screen_ms,
                "heavy_frontier": heavy_frontier,
                "hf_ms": hf_ms,
                "gene_overlap_tr_te": int(len(set(g_tr).intersection(set(g_te)))),
            }
        )

        # Policy B: Stage-1 + screen_ch
        s_idx = channel_names.index(screen_ch)
        p_scr_tr, p_scr_te, _, _ = _fit_channel_p2_and_sigma(
            X_tr, l1_tr, Z_tr[:, s_idx], y_tr, g_tr, X_te, l1_te, Z_te[:, s_idx], seed=seed + f_idx * 101 + s_idx
        )
        p_scr_oof[te] = p_scr_te
        l_scr_tr, l_scr_te = logit(p_scr_tr), logit(p_scr_te)

        # Policy C: Stage-1 + heavy_frontier (no screen)
        hf_idx = channel_names.index(heavy_frontier)
        _, p_hf_te, _, _ = _fit_channel_p2_and_sigma(
            X_tr, l1_tr, Z_tr[:, hf_idx], y_tr, g_tr, X_te, l1_te, Z_te[:, hf_idx], seed=seed + f_idx * 101 + hf_idx
        )
        p_hf_oof[te] = p_hf_te

        # Policy D: Stage-1 + screen_ch + heavy_frontier (FullFusion_100 when universal)
        X_mid_tr = np.column_stack([X_tr, np.where(np.isfinite(Z_tr[:, s_idx]), Z_tr[:, s_idx], 0.0)])
        X_mid_te = np.column_stack([X_te, np.where(np.isfinite(Z_te[:, s_idx]), Z_te[:, s_idx], 0.0)])
        p_casc_tr, p_casc_te, sig_casc_tr, sig_casc_te = _fit_channel_p2_and_sigma(
            X_mid_tr, l_scr_tr, Z_tr[:, hf_idx], y_tr, g_tr, X_mid_te, l_scr_te, Z_te[:, hf_idx], seed=seed + f_idx * 307
        )
        p_casc_oof[te] = p_casc_te
        sig_learned_oof[te] = sig_casc_te

        # Constant dispersion: training-fold RMS of inner-OOF logit updates
        rms_sigma_tr = float(np.clip(np.sqrt(np.mean((logit(p_casc_tr) - l_scr_tr) ** 2)), 0.05, 5.0))
        sig_const_tr = np.full(len(tr), rms_sigma_tr, dtype=np.float64)
        sig_const_te = np.full(len(te), rms_sigma_tr, dtype=np.float64)
        sig_const_oof[te] = sig_const_te

        # VOI scores (GH-7 vs GH-31 vs Const-Sigma)
        voi_gh7_tr, _ = coherent_gh_voi(p_scr_tr, sig_casc_tr, tau=tau)
        voi_gh7_te, _ = coherent_gh_voi(p_scr_te, sig_casc_te, tau=tau)
        voi_gh31_tr = coherent_gh31_voi(p_scr_tr, sig_casc_tr, tau=tau)
        voi_gh31_te = coherent_gh31_voi(p_scr_te, sig_casc_te, tau=tau)
        voi_const_te = coherent_gh31_voi(p_scr_te, sig_const_te, tau=tau)

        voi_gh7_oof[te] = voi_gh7_te
        voi_gh31_oof[te] = voi_gh31_te
        voi_const_oof[te] = voi_const_te

        # Boundary uncertainty & Risk scores
        prox_scr_tr = -np.abs(l_scr_tr - logit(tau))
        prox_scr_te = -np.abs(l_scr_te - logit(tau))

        # Direct learned acquisition-gain comparators (inductive on training fold)
        dg_rb_te, dg_raw_te = fit_direct_gain_learners(
            X_mid_tr, l_scr_tr, p_scr_tr, p_casc_tr, y_tr, X_mid_te, l_scr_te, tau=tau, seed=seed + f_idx * 503
        )
        dg_rb_oof[te] = dg_rb_te
        dg_raw_oof[te] = dg_raw_te

        # Two distinct Oracles (clearly separated!)
        oracle_flip_score = expected_flip_utility(p_scr_te, p_casc_te, tau)
        oracle_realized_score = row_vickers_nb(y_te, p_casc_te, tau) - row_vickers_nb(y_te, p_scr_te, tau)

        # Precompute 20 permuted-sigma VOI score arrays for this fold
        perm_voi_list = []
        for s_i in range(n_random_seeds):
            rng_p = np.random.default_rng(seed + 9000 + f_idx * 100 + s_i)
            sig_perm = rng_p.permutation(sig_casc_te)
            perm_voi_list.append(coherent_gh31_voi(p_scr_te, sig_perm, tau=tau))

        # Evaluate every budget cap at EXACT fold-local matched integer K_f
        n_te = len(te)
        for bf in budget_fracs:
            B_ms = bf * hf_ms
            rem_ms = max(0.0, B_ms - screen_ms)
            frac_rem = min(1.0, rem_ms / max(hf_ms, 1e-6))
            k_f = int(np.floor(frac_rem * n_te))

            # Universal baselines/ceilings
            pfinal_b[bf]["Stage1_Only"][te] = p1_te
            ms_b[bf]["Stage1_Only"][te] = 0.0

            pfinal_b[bf]["Screen_100"][te] = p_scr_te
            ms_b[bf]["Screen_100"][te] = screen_ms
            esc_b[bf]["Screen_100"][te] = 1

            pfinal_b[bf]["HeavyFrontier_100"][te] = p_hf_te
            ms_b[bf]["HeavyFrontier_100"][te] = hf_ms
            esc_b[bf]["HeavyFrontier_100"][te] = 1

            pfinal_b[bf]["FullFusion_100"][te] = p_casc_te
            ms_b[bf]["FullFusion_100"][te] = screen_ms + hf_ms
            esc_b[bf]["FullFusion_100"][te] = 1

            # Exact matched-K routing policies
            score_map = {
                "Cascade_Risk": p_scr_te,
                "Cascade_BU": prox_scr_te,
                "Cascade_VOI_ConstSigma": voi_const_te,
                "Cascade_VOI_Learned_GH7": voi_gh7_te,
                "Cascade_VOI_Learned_GH31": voi_gh31_te,
                "Cascade_DirectGain_RB": dg_rb_te,
                "Cascade_DirectGain_Raw": dg_raw_te,
                "Oracle_Flip": oracle_flip_score,
                "Oracle_Realized": oracle_realized_score,
            }
            for pname, sc in score_map.items():
                m_esc = exact_topk_mask(sc, k_f)
                pfinal_b[bf][pname][te] = np.where(m_esc, p_casc_te, p_scr_te)
                ms_b[bf][pname][te] = screen_ms + np.where(m_esc, hf_ms, 0.0)
                esc_b[bf][pname][te] = m_esc.astype(np.int8)

            # Streaming threshold twins (training-fold quantile applied online)
            thr_cbu = float(np.quantile(prox_scr_tr, 1.0 - frac_rem)) if frac_rem < 1.0 else -1e9
            esc_cbu_s = prox_scr_te >= thr_cbu
            pfinal_b[bf]["Cascade_BU_Stream"][te] = np.where(esc_cbu_s, p_casc_te, p_scr_te)
            ms_b[bf]["Cascade_BU_Stream"][te] = screen_ms + np.where(esc_cbu_s, hf_ms, 0.0)
            esc_b[bf]["Cascade_BU_Stream"][te] = esc_cbu_s.astype(np.int8)

            thr_voi = float(np.quantile(voi_gh31_tr, 1.0 - frac_rem)) if frac_rem < 1.0 else 0.0
            esc_voi_s = voi_gh31_te >= max(thr_voi, 1e-12)
            pfinal_b[bf]["Cascade_VOI_Stream"][te] = np.where(esc_voi_s, p_casc_te, p_scr_te)
            ms_b[bf]["Cascade_VOI_Stream"][te] = screen_ms + np.where(esc_voi_s, hf_ms, 0.0)
            esc_b[bf]["Cascade_VOI_Stream"][te] = esc_voi_s.astype(np.int8)

            # 20-seed Random & Permuted-Sigma at exact identical K_f
            for s_i in range(n_random_seeds):
                rng_r = np.random.default_rng(seed + 7000 + f_idx * 100 + s_i)
                m_r = exact_topk_mask(rng_r.random(n_te), k_f)
                pf_r = np.where(m_r, p_casc_te, p_scr_te)
                rand_nbs[bf][s_i, te] = row_vickers_nb(y_te, pf_r, tau)
                if s_i == 0:
                    pfinal_b[bf]["Cascade_Random_S0"][te] = pf_r
                    ms_b[bf]["Cascade_Random_S0"][te] = screen_ms + np.where(m_r, hf_ms, 0.0)
                    esc_b[bf]["Cascade_Random_S0"][te] = m_r.astype(np.int8)

                m_p = exact_topk_mask(perm_voi_list[s_i], k_f)
                pf_p = np.where(m_p, p_casc_te, p_scr_te)
                perm_nbs[bf][s_i, te] = row_vickers_nb(y_te, pf_p, tau)
                if s_i == 0:
                    pfinal_b[bf]["Cascade_VOI_PermSigma_S0"][te] = pf_p
                    ms_b[bf]["Cascade_VOI_PermSigma_S0"][te] = screen_ms + np.where(m_p, hf_ms, 0.0)
                    esc_b[bf]["Cascade_VOI_PermSigma_S0"][te] = m_p.astype(np.int8)

    # -------------------------------------------------------------------------
    # Diagnostics: GH-7 vs GH-31, Dispersion Calibration, VOI vs Realized Gain
    # -------------------------------------------------------------------------
    gh_diff = np.abs(voi_gh7_oof - voi_gh31_oof)
    gh_spearman = float(spearmanr(voi_gh7_oof, voi_gh31_oof).statistic)
    realized_abs_dlogit = np.abs(logit(p_casc_oof) - logit(p_scr_oof))
    disp_spearman = float(spearmanr(sig_learned_oof, realized_abs_dlogit).statistic)
    disp_pearson = float(np.corrcoef(sig_learned_oof, realized_abs_dlogit)[0, 1])

    # Quintile dispersion calibration table
    q_edges = np.quantile(sig_learned_oof, np.linspace(0.0, 1.0, 6))
    q_edges[0] -= 1e-9
    q_edges[-1] += 1e-9
    disp_quintiles = []
    for q in range(5):
        qm = (sig_learned_oof > q_edges[q]) & (sig_learned_oof <= q_edges[q + 1])
        if np.any(qm):
            disp_quintiles.append(
                {
                    "quintile": q + 1,
                    "n": int(np.sum(qm)),
                    "pred_sigma_rms": float(np.sqrt(np.mean(sig_learned_oof[qm] ** 2))),
                    "obs_dlogit_rms": float(np.sqrt(np.mean(realized_abs_dlogit[qm] ** 2))),
                    "obs_abs_dlogit_mean": float(np.mean(realized_abs_dlogit[qm])),
                }
            )

    # Predicted VOI vs realized expected flip utility & realized NB gain
    exp_flip_all = expected_flip_utility(p_scr_oof, p_casc_oof, tau)
    real_nb_gain_all = row_vickers_nb(y, p_casc_oof, tau) - row_vickers_nb(y, p_scr_oof, tau)
    voi_vs_expflip_spearman = float(spearmanr(voi_gh31_oof, exp_flip_all).statistic)
    voi_vs_realnb_spearman = float(spearmanr(voi_gh31_oof, real_nb_gain_all).statistic)
    top10_voi = exact_topk_mask(voi_gh31_oof, max(1, int(0.10 * N)))
    top10_bu = exact_topk_mask(-np.abs(logit(p_scr_oof) - logit(tau)), max(1, int(0.10 * N)))
    voi_calibration = {
        "gh7_vs_gh31_max_abs_diff": float(np.max(gh_diff)),
        "gh7_vs_gh31_mean_abs_diff": float(np.mean(gh_diff)),
        "gh7_vs_gh31_spearman": gh_spearman,
        "dispersion_spearman_vs_abs_dlogit": disp_spearman,
        "dispersion_pearson_vs_abs_dlogit": disp_pearson,
        "dispersion_cv_ratio": float(np.std(sig_learned_oof) / max(np.mean(sig_learned_oof), 1e-9)),
        "dispersion_quintiles": disp_quintiles,
        "voi_spearman_vs_expected_flip_gain": voi_vs_expflip_spearman,
        "voi_spearman_vs_realized_nb_gain": voi_vs_realnb_spearman,
        "pct_variants_decision_flip_full_fusion": float(100.0 * np.mean((p_casc_oof >= tau) != (p_scr_oof >= tau))),
        "top10pct_voi_captures_pct_of_flips": float(
            100.0 * np.sum(top10_voi & ((p_casc_oof >= tau) != (p_scr_oof >= tau)))
            / max(np.sum((p_casc_oof >= tau) != (p_scr_oof >= tau)), 1)
        ),
        "top10pct_bu_captures_pct_of_flips": float(
            100.0 * np.sum(top10_bu & ((p_casc_oof >= tau) != (p_scr_oof >= tau)))
            / max(np.sum((p_casc_oof >= tau) != (p_scr_oof >= tau)), 1)
        ),
        "top10pct_voi_mean_realized_nb_gain": float(np.mean(real_nb_gain_all[top10_voi])),
        "top10pct_bu_mean_realized_nb_gain": float(np.mean(real_nb_gain_all[top10_bu])),
        "overall_mean_realized_nb_gain": float(np.mean(real_nb_gain_all)),
    }

    # -------------------------------------------------------------------------
    # Per-budget summaries, matched-budget assertions, paired bootstraps, 4-way sensitivity
    # -------------------------------------------------------------------------
    by_budget: dict[str, Any] = {}
    for bf in budget_fracs:
        bk = f"{int(round(bf * 100))}pct"
        hf_ms_mean = float(np.mean(ms_b[bf]["HeavyFrontier_100"]))
        ff_ms_mean = float(np.mean(ms_b[bf]["FullFusion_100"]))

        row_nbs = {m: row_vickers_nb(y, pfinal_b[bf][m], tau) for m in single_policies}
        # Exact 20-seed mean row-level NB for Random & PermSigma so paired cluster bootstrap uses the low-variance expectation!
        row_nbs["Cascade_Random_Mean20"] = np.mean(rand_nbs[bf], axis=0)
        row_nbs["Cascade_VOI_PermSigma_Mean20"] = np.mean(perm_nbs[bf], axis=0)

        # Verify exact matched-K call count across ALL exact-budget policies
        k_counts = {
            m: int(np.sum(esc_b[bf][m]))
            for m in [
                "Cascade_Random_S0",
                "Cascade_Risk",
                "Cascade_BU",
                "Cascade_VOI_ConstSigma",
                "Cascade_VOI_PermSigma_S0",
                "Cascade_VOI_Learned_GH7",
                "Cascade_VOI_Learned_GH31",
                "Cascade_DirectGain_RB",
                "Cascade_DirectGain_Raw",
                "Oracle_Flip",
                "Oracle_Realized",
            ]
        }
        assert len(set(k_counts.values())) == 1, f"Matched-K violation in {name}/{bk}: {k_counts}"
        exact_k_total = next(iter(k_counts.values()))

        methods_out: dict[str, Any] = {}
        for m in single_policies:
            methods_out[m] = {
                "nb_per_1000": float(np.mean(row_nbs[m])),
                "n_heavy_calls": int(np.sum(esc_b[bf][m])) if m != "Stage1_Only" else 0,
                "mean_ms": float(np.mean(ms_b[bf][m])),
                "compute_pct_vs_hf": float(100.0 * np.mean(ms_b[bf][m]) / max(hf_ms_mean, 1e-9)),
                "compute_pct_vs_ff": float(100.0 * np.mean(ms_b[bf][m]) / max(ff_ms_mean, 1e-9)),
            }
        methods_out["Cascade_Random_Mean20"] = {
            "nb_per_1000": float(np.mean(row_nbs["Cascade_Random_Mean20"])),
            "nb_seed_sd": float(np.std(np.mean(rand_nbs[bf], axis=1))),
            "n_heavy_calls": exact_k_total,
            "compute_pct_vs_hf": methods_out["Cascade_Random_S0"]["compute_pct_vs_hf"],
        }
        methods_out["Cascade_VOI_PermSigma_Mean20"] = {
            "nb_per_1000": float(np.mean(row_nbs["Cascade_VOI_PermSigma_Mean20"])),
            "nb_seed_sd": float(np.std(np.mean(perm_nbs[bf], axis=1))),
            "n_heavy_calls": exact_k_total,
            "compute_pct_vs_hf": methods_out["Cascade_VOI_PermSigma_S0"]["compute_pct_vs_hf"],
        }

        # Key paired gene-cluster ratio bootstraps (B=5,000)
        B_boot = 5000
        contrasts = {
            "FullFusion_vs_HeavyFrontier": cluster_ratio_bootstrap(row_nbs["FullFusion_100"], row_nbs["HeavyFrontier_100"], groups, B=B_boot, seed=501),
            "VOI_GH31_vs_Cascade_BU": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_BU"], groups, B=B_boot, seed=502),
            "VOI_GH31_vs_VOI_ConstSigma": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_VOI_ConstSigma"], groups, B=B_boot, seed=503),
            "VOI_GH31_vs_VOI_PermSigma": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_VOI_PermSigma_Mean20"], groups, B=B_boot, seed=504),
            "VOI_GH31_vs_VOI_GH7": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_VOI_Learned_GH7"], groups, B=B_boot, seed=505),
            "VOI_GH31_vs_DirectGain_RB": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_DirectGain_RB"], groups, B=B_boot, seed=506),
            "VOI_GH31_vs_DirectGain_Raw": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_DirectGain_Raw"], groups, B=B_boot, seed=507),
            "VOI_GH31_vs_Random": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_Random_Mean20"], groups, B=B_boot, seed=508),
            "VOI_GH31_vs_Risk": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["Cascade_Risk"], groups, B=B_boot, seed=509),
            "VOI_GH31_vs_FullFusion_100": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_Learned_GH31"], row_nbs["FullFusion_100"], groups, B=B_boot, seed=510),
            "Cascade_BU_vs_FullFusion_100": cluster_ratio_bootstrap(row_nbs["Cascade_BU"], row_nbs["FullFusion_100"], groups, B=B_boot, seed=511),
            "VOI_ConstSigma_vs_Cascade_BU": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_ConstSigma"], row_nbs["Cascade_BU"], groups, B=B_boot, seed=512),
            "VOI_ConstSigma_vs_PermSigma": cluster_ratio_bootstrap(row_nbs["Cascade_VOI_ConstSigma"], row_nbs["Cascade_VOI_PermSigma_Mean20"], groups, B=B_boot, seed=513),
        }

        # 4-way positive overlap & absolute sensitivity against BOTH FullFusion_100 and HeavyFrontier_100
        overlap_ff = {
            m: four_way_overlap(y, pfinal_b[bf][m], pfinal_b[bf]["FullFusion_100"], tau)
            for m in ["Cascade_VOI_Learned_GH31", "Cascade_BU", "Cascade_VOI_ConstSigma", "Cascade_DirectGain_RB", "Screen_100"]
        }
        overlap_hf = {
            m: four_way_overlap(y, pfinal_b[bf][m], pfinal_b[bf]["HeavyFrontier_100"], tau)
            for m in ["Cascade_VOI_Learned_GH31", "Cascade_BU", "FullFusion_100"]
        }

        by_budget[bk] = {
            "exact_matched_heavy_calls": exact_k_total,
            "methods": methods_out,
            "contrasts_nb": contrasts,
            "overlap_vs_full_fusion": overlap_ff,
            "overlap_vs_heavy_frontier": overlap_hf,
        }

    return {
        "cohort": name,
        "n_variants": int(N),
        "n_positives": int(np.sum(y)),
        "n_genes": int(len(np.unique(groups))),
        "prevalence": float(np.mean(y)),
        "tau": float(tau),
        "fold_manifest": fold_manifest,
        "diagnostics": voi_calibration,
        "by_budget": by_budget,
    }


def _print_cohort_report(res: dict[str, Any]) -> None:
    d = res["diagnostics"]
    print(f"\n======================================================================")
    print(f"COHORT: {res['cohort']} (N={res['n_variants']:,}, pos={res['n_positives']:,}, prev={res['prevalence']*100:.2f}%, tau={res['tau']})")
    print(f"======================================================================")
    print(
        f"  GH-7 vs GH-31: max|diff|={d['gh7_vs_gh31_max_abs_diff']:.6f}, mean={d['gh7_vs_gh31_mean_abs_diff']:.7f}, "
        f"Spearman={d['gh7_vs_gh31_spearman']:.6f}"
    )
    print(
        f"  Dispersion cal: Spearman(sigma, |dlogit|)={d['dispersion_spearman_vs_abs_dlogit']:+.3f}, "
        f"Pearson={d['dispersion_pearson_vs_abs_dlogit']:+.3f}, CV(sigma)={d['dispersion_cv_ratio']:.3f}"
    )
    q_str = " | ".join(f"Q{q['quintile']}:{q['pred_sigma_rms']:.2f}->{q['obs_dlogit_rms']:.2f}" for q in d["dispersion_quintiles"])
    print(f"  Quintiles (pred_rms->obs_rms): {q_str}")
    print(
        f"  Decision flips (FullFusion vs Screen): {d['pct_variants_decision_flip_full_fusion']:.2f}% of variants | "
        f"Top-10% VOI captures {d['top10pct_voi_captures_pct_of_flips']:.1f}% of flips vs BU {d['top10pct_bu_captures_pct_of_flips']:.1f}%"
    )
    for bk in ["5pct", "10pct", "25pct"]:
        b = res["by_budget"][bk]
        m = b["methods"]
        c = b["contrasts_nb"]
        print(f"  --- Cap {bk} (Exact matched K={b['exact_matched_heavy_calls']:,}, act={m['Cascade_VOI_Learned_GH31']['compute_pct_vs_hf']:.2f}% vs HF) ---")
        print(
            f"    Ceilings: S1={m['Stage1_Only']['nb_per_1000']:.2f} | Scr100={m['Screen_100']['nb_per_1000']:.2f} | "
            f"HF100={m['HeavyFrontier_100']['nb_per_1000']:.2f} | FF100={m['FullFusion_100']['nb_per_1000']:.2f} "
            f"(FF-HF={c['FullFusion_vs_HeavyFrontier']['delta']:+.3f}, p={c['FullFusion_vs_HeavyFrontier']['p_two_sided']:.4g})"
        )
        print(
            f"    Routing : Rand={m['Cascade_Random_Mean20']['nb_per_1000']:.2f} | Risk={m['Cascade_Risk']['nb_per_1000']:.2f} | "
            f"BU={m['Cascade_BU']['nb_per_1000']:.2f} | ConstSig={m['Cascade_VOI_ConstSigma']['nb_per_1000']:.2f} | "
            f"PermSig={m['Cascade_VOI_PermSigma_Mean20']['nb_per_1000']:.2f} | "
            f"VOI_GH7={m['Cascade_VOI_Learned_GH7']['nb_per_1000']:.2f} | VOI_GH31={m['Cascade_VOI_Learned_GH31']['nb_per_1000']:.2f}"
        )
        print(
            f"    Rivals  : DG_RB={m['Cascade_DirectGain_RB']['nb_per_1000']:.2f} | DG_Raw={m['Cascade_DirectGain_Raw']['nb_per_1000']:.2f} | "
            f"OracFlip={m['Oracle_Flip']['nb_per_1000']:.2f} | OracReal={m['Oracle_Realized']['nb_per_1000']:.2f} | "
            f"Stream(BU/VOI)={m['Cascade_BU_Stream']['nb_per_1000']:.2f}/{m['Cascade_VOI_Stream']['nb_per_1000']:.2f} "
            f"({m['Cascade_VOI_Stream']['compute_pct_vs_hf']:.1f}%)"
        )
        print(
            f"    Deltas  : VOI-BU={c['VOI_GH31_vs_Cascade_BU']['delta']:+.3f}(p={c['VOI_GH31_vs_Cascade_BU']['p_two_sided']:.3g}) | "
            f"VOI-ConstSig={c['VOI_GH31_vs_VOI_ConstSigma']['delta']:+.3f}(p={c['VOI_GH31_vs_VOI_ConstSigma']['p_two_sided']:.3g}) | "
            f"VOI-PermSig={c['VOI_GH31_vs_VOI_PermSigma']['delta']:+.3f}(p={c['VOI_GH31_vs_VOI_PermSigma']['p_two_sided']:.3g}) | "
            f"VOI-DG_RB={c['VOI_GH31_vs_DirectGain_RB']['delta']:+.3f}(p={c['VOI_GH31_vs_DirectGain_RB']['p_two_sided']:.3g}) | "
            f"VOI-FF100={c['VOI_GH31_vs_FullFusion_100']['delta']:+.3f}"
        )
        ov = b["overlap_vs_full_fusion"]["Cascade_VOI_Learned_GH31"]
        ov_bu = b["overlap_vs_full_fusion"]["Cascade_BU"]
        print(
            f"    4-Way vs FF100 (pos={ov['n_known_positives']}): "
            f"VOI[both={ov['tp_both']}, polOnly={ov['tp_policy_only']}, missed={ov['tp_ref_only_missed']}/{ov['ref_total_tp']}, absSens={ov['absolute_sensitivity_pct']:.1f}%] | "
            f"BU[both={ov_bu['tp_both']}, polOnly={ov_bu['tp_policy_only']}, missed={ov_bu['tp_ref_only_missed']}/{ov_bu['ref_total_tp']}, absSens={ov_bu['absolute_sensitivity_pct']:.1f}%]"
        )


def main() -> None:
    t0 = time.perf_counter()
    df_p1_all = pd.read_parquet(PROC_DIR / "pillar1_mfass_silent.parquet")
    df_p1_syn = df_p1_all[df_p1_all["is_pure_synonymous"]].reset_index(drop=True)
    df_ind = pd.read_parquet(PROC_DIR / "pillar_live_acmg_intronic_indels.parquet")
    df_ind_priv = df_ind[~df_ind["in_gnomad_any"].fillna(False)].copy().reset_index(drop=True)
    df_p3 = pd.read_parquet(PROC_DIR / "pillar2_acmg_clinvar_synonymous.parquet")

    p1_syn_chs = [
        "phylop_mfass", "phastcons_470", "cactus_241", "fitcons", "linsight",
        "cadd_phred", "dann_score", "fathmm_score",
        "vienna_abs_dmfe", "vienna_signed_dmfe", "vienna_bp_diff",
        "openspliceai_80nt", "openspliceai_400nt", "hal_pred", "spanr_pred",
        "codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt",
        "ag_merged_splicing", "ag_splice_donor", "ag_splice_acceptor",
        "ag_rna_seq", "ag_polyadenylation", "ag_cage", "ag_procap",
        "ag_atac", "ag_dnase", "ag_chip_tf", "ag_chip_histone", "ag_contact_maps",
    ]
    p1_all_chs = [c for c in p1_syn_chs if not c.startswith("codonfm_")]
    ind_chs = [
        "vienna_abs_dmfe", "vienna_signed_dmfe", "vienna_bp_diff",
        "openspliceai_80nt", "openspliceai_400nt",
        "ag_merged_splicing", "ag_live_splice_sites", "ag_live_splice_usage",
        "ag_live_splice_junctions", "ag_live_rna_seq",
    ]
    p3_chs = [
        c for c in [
            "phastcons_470", "cactus_241",
            "vienna_abs_dmfe", "vienna_signed_dmfe", "vienna_bp_diff",
            "openspliceai_80nt", "openspliceai_400nt", "codonfm_80m",
            "ag_merged_splicing", "ag_splice_donor", "ag_splice_acceptor",
            "ag_rna_seq", "ag_polyadenylation", "ag_cage", "ag_procap",
            "ag_atac", "ag_dnase", "ag_chip_tf", "ag_chip_histone", "ag_contact_maps",
        ]
        if c in df_p3.columns
    ]

    specs = [
        ("live_indels_gnomad_absent", df_ind_priv, ind_chs, "y_pathogenic", "gene_id", 0.05),
        ("live_indels_all", df_ind, ind_chs, "y_pathogenic", "gene_id", 0.05),
        ("p1a_mfass_syn", df_p1_syn, p1_syn_chs, "y_sdv", "gene_id", 0.05),
        ("p1b_mfass_all", df_p1_all, p1_all_chs, "y_sdv", "gene_id", 0.05),
        ("p3a_acmg_1star", df_p3, p3_chs, "y_pathogenic", "gene_id", 0.005),
    ]

    out: dict[str, Any] = {}
    for cname, cdf, chs, ycol, gcol, tau in specs:
        res = run_cohort_ablations(cname, cdf, STAGE1_CORE_FEATURES, chs, ycol, gcol, tau)
        out[cname] = res
        _print_cohort_report(res)

    out_path = CKPT_DIR / "checkpoint1_voi_fairness_and_ablations.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Checkpoint 1 fairness & VOI ablations to {out_path} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
