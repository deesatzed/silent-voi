#!/usr/bin/env python3
"""Checkpoint 2: Controlled Bayesian Information-Heterogeneity Simulation for Silent-VOI v1.3.0.

Coherent conjugate Gaussian-signal Bayesian DGP (does NOT assume logistic-normal posterior updates!):
  X ~ N(0, I_4), p1 = expit(alpha_0 + 1.5*x1)  (~4% prevalence, tau=0.05)
  Y | X ~ Bernoulli(p1)
  H = max(0.05, mu_H + s_H * (sqrt(rho)*x2 + sqrt(1-rho)*eps)), eps ~ N(0, 1) unobserved
  Z | Y, H ~ N((2Y - 1)*H, 1)

Because eps is unobserved when rho < 1, the exact Bayes-optimal posterior q*(X, Z) = P(Y=1 | X, Z)
integrates out eps via 25-node Gauss-Hermite quadrature, and the exact Bayes-optimal feasible
pre-acquisition VOI*(X) integrates over (Y, eps, Z) | X via 15x15 tensor GH quadrature (zero peeking
at Z or Y).

Outputs:
- results/checkpoints/checkpoint2_controlled_simulation.json
- manuscript/figures/fig_sim_voi_applicability_map.png (clean 2-panel primary figure)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path("/Volumes/WS4TB/silent_voi")
sys.path.insert(0, str(ROOT / "src"))

import silent_voi  # noqa: E402, F401
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from scipy.stats import skew  # noqa: E402

from silent_voi.voi_math import clip_prob, row_vickers_nb  # noqa: E402

# Import converged smooth half-line GL-64 VOI & exact_topk_mask from 02f
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module  # noqa: E402

_m1b = import_module("02f_checkpoint1b_audit")
coherent_exact_halfline_voi = _m1b.coherent_exact_halfline_voi
exact_topk_mask = _m1b.exact_topk_mask
posterior_expected_gain = _m1b.posterior_expected_gain

CKPT_DIR = ROOT / "results" / "checkpoints"
FIG_DIR = ROOT / "manuscript" / "figures"

_GH25_X, _GH25_W = np.polynomial.hermite.hermgauss(25)
GH25_N = np.sqrt(2.0) * _GH25_X
GH25_W = _GH25_W / np.sqrt(np.pi)

_GH15_X, _GH15_W = np.polynomial.hermite.hermgauss(15)
GH15_N = np.sqrt(2.0) * _GH15_X
GH15_W = _GH15_W / np.sqrt(np.pi)


def _norm_pdf(u: np.ndarray, scale: float = 1.0) -> np.ndarray:
    z = u / scale
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * scale)


def exact_bayes_posterior_q(
    p1: np.ndarray,
    x2: np.ndarray,
    z: np.ndarray,
    mu_h: float,
    s_h: float,
    rho: float,
    asymmetric: bool = False,
) -> np.ndarray:
    """Exact P(Y=1 | X, Z) integrating out unobserved eps ~ N(0, 1) via 25-node GH."""
    if not asymmetric:
        if s_h <= 1e-12 or rho >= 1.0 - 1e-12:
            h = np.maximum(0.05, mu_h + s_h * x2)
            return clip_prob(expit(logit(clip_prob(p1)) + 2.0 * h * z))
        h_grid = np.maximum(0.05, mu_h + s_h * (np.sqrt(rho) * x2[:, None] + np.sqrt(1.0 - rho) * GH25_N[None, :]))
        l1 = np.sum(GH25_W[None, :] * _norm_pdf(z[:, None] - h_grid), axis=1)
        l0 = np.sum(GH25_W[None, :] * _norm_pdf(z[:, None] + h_grid), axis=1)
    else:
        # Asymmetric right-skewed signal: Z|Y=0 ~ N(0, 1), Z|Y=1,H ~ N(1.8*H, 1.75^2)
        h_grid = np.maximum(0.05, mu_h + s_h * (np.sqrt(rho) * x2[:, None] + np.sqrt(1.0 - rho) * GH25_N[None, :]))
        l1 = np.sum(GH25_W[None, :] * _norm_pdf(z[:, None] - 1.8 * h_grid, scale=1.75), axis=1)
        l0 = _norm_pdf(z, scale=1.0)
    num = p1 * l1
    den = num + (1.0 - p1) * l0
    return clip_prob(num / np.maximum(den, 1e-300))


def exact_true_preacquisition_voi(
    p1: np.ndarray,
    x2: np.ndarray,
    mu_h: float,
    s_h: float,
    rho: float,
    tau: float,
    asymmetric: bool = False,
) -> np.ndarray:
    """Exact Bayes-optimal feasible pre-acquisition VOI*(X) integrating over (Y, eps, Z) | X."""
    n = len(p1)
    out = np.zeros(n, dtype=np.float64)
    ev_before = np.maximum(0.0, (p1 - tau) / (1.0 - tau))
    chunk = 2000
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        p_c = p1[s:e]
        x2_c = x2[s:e]
        if (not asymmetric) and (s_h <= 1e-12 or rho >= 1.0 - 1e-12):
            h_c = np.maximum(0.05, mu_h + s_h * x2_c)[:, None]
            z_pos = h_c + GH25_N[None, :]
            z_neg = -h_c + GH25_N[None, :]
            l_p = logit(clip_prob(p_c))[:, None]
            q_pos = expit(l_p + 2.0 * h_c * z_pos)
            q_neg = expit(l_p + 2.0 * h_c * z_neg)
            ev_pos = np.sum(GH25_W[None, :] * np.maximum(0.0, (q_pos - tau) / (1.0 - tau)), axis=1)
            ev_neg = np.sum(GH25_W[None, :] * np.maximum(0.0, (q_neg - tau) / (1.0 - tau)), axis=1)
            ev_after = p_c * ev_pos + (1.0 - p_c) * ev_neg
            out[s:e] = np.maximum(0.0, ev_after - ev_before[s:e])
        else:
            h_m = np.maximum(
                0.05,
                mu_h + s_h * (np.sqrt(rho) * x2_c[:, None] + np.sqrt(1.0 - rho) * GH15_N[None, :]),
            )  # (C, 15)
            w_2d = GH15_W[None, :, None] * GH15_W[None, None, :]
            ev_after = np.zeros(e - s, dtype=np.float64)
            for y_val, prob_y in ((1.0, p_c), (0.0, 1.0 - p_c)):
                if not asymmetric:
                    sign = 2.0 * y_val - 1.0
                    z_mk = sign * h_m[:, :, None] + GH15_N[None, None, :]
                    l1 = np.sum(GH15_W[None, None, None, :] * _norm_pdf(z_mk[:, :, :, None] - h_m[:, None, None, :]), axis=-1)
                    l0 = np.sum(GH15_W[None, None, None, :] * _norm_pdf(z_mk[:, :, :, None] + h_m[:, None, None, :]), axis=-1)
                else:
                    if y_val == 1.0:
                        z_mk = 1.8 * h_m[:, :, None] + 1.75 * GH15_N[None, None, :]
                    else:
                        z_mk = np.broadcast_to(GH15_N[None, None, :], (e - s, 15, 15))
                    l1 = np.sum(GH15_W[None, None, None, :] * _norm_pdf(z_mk[:, :, :, None] - 1.8 * h_m[:, None, None, :], scale=1.75), axis=-1)
                    l0 = _norm_pdf(z_mk, scale=1.0)
                p3 = p_c[:, None, None]
                q_mk = (p3 * l1) / np.maximum(p3 * l1 + (1.0 - p3) * l0, 1e-300)
                ev_y = np.sum(w_2d * np.maximum(0.0, (q_mk - tau) / (1.0 - tau)), axis=(1, 2))
                ev_after += prob_y * ev_y
            out[s:e] = np.maximum(0.0, ev_after - ev_before[s:e])
    return out


def run_scenario(
    label: str,
    mu_h: float,
    s_h: float,
    rho: float,
    budget_frac: float = 0.10,
    tau: float = 0.05,
    n_train: int = 8000,
    n_test: int = 20000,
    miscalibrate_p1: bool = False,
    noisy_dispersion: bool = False,
    asymmetric: bool = False,
    seed: int = 20261207,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, 4))
        l1_true = -4.05 + 1.5 * X[:, 0]
        p1_true = clip_prob(expit(l1_true))
        y = (rng.random(n) < p1_true).astype(np.int64)
        eps = rng.normal(0.0, 1.0, size=n)
        h_true = np.maximum(0.05, mu_h + s_h * (np.sqrt(rho) * X[:, 1] + np.sqrt(1.0 - rho) * eps))
        if not asymmetric:
            z = rng.normal((2.0 * y - 1.0) * h_true, 1.0)
        else:
            z = np.where(y == 1, rng.normal(1.8 * h_true, 1.75), rng.normal(0.0, 1.0, size=n))
        q_star = exact_bayes_posterior_q(p1_true, X[:, 1], z, mu_h=mu_h, s_h=s_h, rho=rho, asymmetric=asymmetric)
        return X, p1_true, y, z, q_star

    X_tr, p1_tr_true, y_tr, _, q_tr = _gen(n_train)
    X_te, p1_te_true, y_te, _, q_te = _gen(n_test)

    # Martingale verification on Bayes posterior
    martingale_gap = float(abs(np.mean(q_te) - np.mean(p1_te_true)))
    assert martingale_gap < 0.01, f"Bayes posterior martingale check failed: {martingale_gap}"

    # Screening probabilities (calibrated or deliberately miscalibrated in stress test)
    if miscalibrate_p1:
        p1_tr = clip_prob(expit(1.4 * logit(p1_tr_true) + 0.35))
        p1_te = clip_prob(expit(1.4 * logit(p1_te_true) + 0.35))
    else:
        p1_tr = p1_tr_true
        p1_te = p1_te_true
    l1_tr, l1_te = logit(p1_tr), logit(p1_te)

    # Fit our exact Silent-VOI dispersion regressor on training set (log-squared residual + RMS scaling)
    delta_tr = logit(q_tr) - l1_tr
    y_log_sq = np.log(delta_tr**2 + 1e-4)
    F_tr = np.column_stack([X_tr, l1_tr])
    F_te = np.column_stack([X_te, l1_te])
    reg_sig = LGBMRegressor(
        n_estimators=55, learning_rate=0.06, num_leaves=15,
        min_child_samples=25, reg_lambda=6.0, random_state=seed + 11, n_jobs=1, verbose=-1,
    )
    reg_sig.fit(F_tr, y_log_sq)
    sig_tr_raw = np.sqrt(np.maximum(np.exp(reg_sig.predict(F_tr)) - 1e-4, 1e-4))
    rms_target = float(np.sqrt(np.mean(delta_tr**2)))
    scale = rms_target / max(float(np.sqrt(np.mean(sig_tr_raw**2))), 1e-6)
    sig_te = np.clip(np.sqrt(np.maximum(np.exp(reg_sig.predict(F_te)) - 1e-4, 1e-4)) * scale, 0.05, 6.0)
    if noisy_dispersion:
        sig_te = np.clip(sig_te * np.exp(rng.normal(0.0, 0.55, size=n_test)), 0.05, 6.0)

    sig_const_te = np.full(n_test, float(np.clip(rms_target, 0.05, 6.0)), dtype=np.float64)

    # DirectGain_RB and DirectGain_Raw
    F_dg_tr = np.column_stack([X_tr, l1_tr, np.abs(l1_tr - float(logit(tau)))])
    F_dg_te = np.column_stack([X_te, l1_te, np.abs(l1_te - float(logit(tau)))])
    y_rb = posterior_expected_gain(p1_tr, q_tr, tau)
    reg_rb = LGBMRegressor(
        n_estimators=55, learning_rate=0.05, num_leaves=15,
        min_child_samples=25, reg_lambda=6.0, random_state=seed + 23, n_jobs=1, verbose=-1,
    )
    reg_rb.fit(F_dg_tr, y_rb)
    dg_rb_te = reg_rb.predict(F_dg_te)

    y_raw = (row_vickers_nb(y_tr, q_tr, tau) - row_vickers_nb(y_tr, p1_tr, tau)) / 1000.0
    reg_raw = LGBMRegressor(
        n_estimators=55, learning_rate=0.05, num_leaves=15,
        min_child_samples=25, reg_lambda=6.0, random_state=seed + 29, n_jobs=1, verbose=-1,
    )
    reg_raw.fit(F_dg_tr, y_raw)
    dg_raw_te = reg_raw.predict(F_dg_te)

    # Scoring functions
    voi_learned_te, _, _ = coherent_exact_halfline_voi(p1_te, sig_te, tau=tau)
    voi_const_te, _, _ = coherent_exact_halfline_voi(p1_te, sig_const_te, tau=tau)
    voi_true_te = exact_true_preacquisition_voi(p1_te_true, X_te[:, 1], mu_h=mu_h, s_h=s_h, rho=rho, tau=tau, asymmetric=asymmetric)
    bu_te = -np.abs(l1_te - float(logit(tau)))

    k = int(np.floor(budget_frac * n_test))
    nb_scr = row_vickers_nb(y_te, p1_te, tau)
    nb_full = row_vickers_nb(y_te, q_te, tau)
    obs_flip = ((q_te >= tau) != (p1_te >= tau)).astype(np.float64)
    obs_flip_rate = float(np.mean(obs_flip))
    dlogit_te = logit(q_te) - l1_te
    flip_up_rate = float(np.mean((p1_te < tau) & (q_te >= tau)))
    flip_dn_rate = float(np.mean((p1_te >= tau) & (q_te < tau)))
    dlogit_skew = float(skew(dlogit_te))

    def _eval(score: np.ndarray) -> tuple[np.ndarray, float, float]:
        m = exact_topk_mask(score, k)
        pf = np.where(m, q_te, p1_te)
        r_nb = row_vickers_nb(y_te, pf, tau)
        flip_cov = float(100.0 * np.sum(m & (obs_flip > 0.5)) / max(np.sum(obs_flip), 1.0))
        exp_voi_captured = float(1000.0 * np.mean(np.where(m, voi_true_te, 0.0)))
        return r_nb, flip_cov, exp_voi_captured

    nb_true_voi, fc_true, ev_true = _eval(voi_true_te)
    nb_voi, fc_voi, ev_voi = _eval(voi_learned_te)
    nb_const, fc_const, ev_const = _eval(voi_const_te)
    nb_bu, fc_bu, ev_bu = _eval(bu_te)
    nb_risk, fc_risk, ev_risk = _eval(p1_te)
    nb_dg_rb, fc_dgrb, ev_dgrb = _eval(dg_rb_te)
    nb_dg_raw, fc_dgraw, ev_dgraw = _eval(dg_raw_te)

    # 20-seed Random & Permuted-Sigma
    rand_arr = np.zeros((20, n_test), dtype=np.float64)
    perm_arr = np.zeros((20, n_test), dtype=np.float64)
    for si in range(20):
        mr = exact_topk_mask(rng.random(n_test), k)
        rand_arr[si] = row_vickers_nb(y_te, np.where(mr, q_te, p1_te), tau)
        vp, _, _ = coherent_exact_halfline_voi(p1_te, rng.permutation(sig_te), tau=tau)
        mp = exact_topk_mask(vp, k)
        perm_arr[si] = row_vickers_nb(y_te, np.where(mp, q_te, p1_te), tau)
    nb_rand = np.mean(rand_arr, axis=0)
    nb_perm = np.mean(perm_arr, axis=0)

    # Paired SEs on large N_test = 20,000
    def _paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        d = a - b
        mu = float(np.mean(d))
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        return {"delta": mu, "se": se, "ci95_lo": mu - 1.96 * se, "ci95_hi": mu + 1.96 * se}

    return {
        "label": label,
        "params": {
            "mu_h": mu_h, "s_h": s_h, "rho": rho, "budget_frac": budget_frac, "tau": tau,
            "miscalibrate_p1": miscalibrate_p1, "noisy_dispersion": noisy_dispersion, "asymmetric": asymmetric,
        },
        "prevalence_pct": float(100.0 * np.mean(y_te)),
        "obs_flip_rate_pct": float(100.0 * obs_flip_rate),
        "obs_flip_down_over_up": float(flip_dn_rate / max(flip_up_rate, 1e-9)),
        "dlogit_skew": dlogit_skew,
        "acq_to_flip_ratio_R": float(budget_frac / max(obs_flip_rate, 1e-9)),
        "martingale_gap": martingale_gap,
        "nb_per_1000": {
            "Screen_Only": float(np.mean(nb_scr)),
            "Full_Bayes": float(np.mean(nb_full)),
            "Random": float(np.mean(nb_rand)),
            "Risk": float(np.mean(nb_risk)),
            "BU": float(np.mean(nb_bu)),
            "VOI_ConstSigma": float(np.mean(nb_const)),
            "VOI_PermSigma": float(np.mean(nb_perm)),
            "VOI_Learned": float(np.mean(nb_voi)),
            "DirectGain_RB": float(np.mean(nb_dg_rb)),
            "DirectGain_Raw": float(np.mean(nb_dg_raw)),
            "True_VOI_Star": float(np.mean(nb_true_voi)),
        },
        "expected_true_voi_captured_x1000": {
            "BU": ev_bu,
            "VOI_ConstSigma": ev_const,
            "VOI_Learned": ev_voi,
            "DirectGain_RB": ev_dgrb,
            "True_VOI_Star": ev_true,
            "regret_bu_vs_true": float(ev_true - ev_bu),
            "regret_voi_vs_true": float(ev_true - ev_voi),
            "regret_const_vs_true": float(ev_true - ev_const),
            "regret_dgrb_vs_true": float(ev_true - ev_dgrb),
            "utility_recovery_bu_pct": float(100.0 * ev_bu / max(ev_true, 1e-9)),
            "utility_recovery_voi_pct": float(100.0 * ev_voi / max(ev_true, 1e-9)),
            "utility_recovery_const_pct": float(100.0 * ev_const / max(ev_true, 1e-9)),
        },
        "flip_coverage_pct": {"BU": fc_bu, "VOI_Const": fc_const, "VOI_Learned": fc_voi, "DG_RB": fc_dgrb, "True_VOI_Star": fc_true},
        "paired_nb_contrasts": {
            "VOI_Learned_vs_BU": _paired(nb_voi, nb_bu),
            "VOI_Learned_vs_ConstSigma": _paired(nb_voi, nb_const),
            "VOI_Learned_vs_PermSigma": _paired(nb_voi, nb_perm),
            "VOI_Learned_vs_DirectGain_RB": _paired(nb_voi, nb_dg_rb),
            "True_VOI_Star_vs_BU": _paired(nb_true_voi, nb_bu),
            "VOI_ConstSigma_vs_BU": _paired(nb_const, nb_bu),
        },
    }


def make_sim_figure(grid_res: list[dict[str, Any]], sens_budget: list[dict[str, Any]]) -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 300, "savefig.dpi": 300,
    })
    s_vals = [0.0, 0.45, 0.85]
    r_vals = [0.0, 0.5, 0.9]
    mat_dnb = np.zeros((3, 3))
    mat_rec = np.zeros((3, 3))
    mat_star = np.zeros((3, 3))
    for item in grid_res:
        i = s_vals.index(item["params"]["s_h"])
        j = r_vals.index(item["params"]["rho"])
        mat_dnb[i, j] = item["paired_nb_contrasts"]["VOI_Learned_vs_BU"]["delta"]
        mat_star[i, j] = item["paired_nb_contrasts"]["True_VOI_Star_vs_BU"]["delta"]
        mat_rec[i, j] = item["expected_true_voi_captured_x1000"]["utility_recovery_voi_pct"] - item["expected_true_voi_captured_x1000"]["utility_recovery_bu_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    vmax = max(0.5, float(np.max(np.abs(mat_dnb))) * 1.15)
    im = ax1.imshow(mat_dnb, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["None\n($\\rho=0.0$)", "Partial\n($\\rho=0.5$)", "High\n($\\rho=0.9$)"])
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(["None\n($s_H=0.0$)", "Moderate\n($s_H=0.45$)", "High\n($s_H=0.85$)"])
    ax1.set_xlabel("Predictability of Information Heterogeneity ($\\rho$)")
    ax1.set_ylabel("Conditional Information Heterogeneity ($s_H$)")
    ax1.set_title("A. VOI Applicability Map ($\\Delta$NB: Learned VOI $-$ BU, 10% Cap)")
    for i in range(3):
        for j in range(3):
            v = mat_dnb[i, j]
            vs = mat_star[i, j]
            vr = mat_rec[i, j]
            col = "white" if abs(v) > 0.55 * vmax else "#111111"
            ax1.text(j, i, f"{v:+.2f} NB\n(VOI*: {vs:+.2f})\n({vr:+.1f}pp util)", ha="center", va="center", fontsize=7.8, color=col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("$\\Delta$NB per 1,000 (Learned VOI $-$ BU)")

    # Panel B: Budget sweep under High Het (s_H=0.85) & High Pred (rho=0.9)
    bs = [100.0 * r["params"]["budget_frac"] for r in sens_budget]
    ax2.plot(bs, [r["expected_true_voi_captured_x1000"]["utility_recovery_voi_pct"] for r in sens_budget], "o-", color="#0072B2", lw=2.2, label="Learned VOI (GL-64)")
    ax2.plot(bs, [r["expected_true_voi_captured_x1000"]["utility_recovery_const_pct"] for r in sens_budget], "s--", color="#E69F00", lw=1.7, label="Constant-$\\sigma$ VOI")
    ax2.plot(bs, [r["expected_true_voi_captured_x1000"]["utility_recovery_bu_pct"] for r in sens_budget], "^-.", color="#D55E00", lw=1.9, label="Boundary Uncertainty (BU)")
    ax2.plot(bs, [100.0 * r["expected_true_voi_captured_x1000"]["DirectGain_RB"] / max(r["expected_true_voi_captured_x1000"]["True_VOI_Star"], 1e-9) for r in sens_budget], "d:", color="#009E73", lw=1.9, label="DirectGain (RB)")
    ax2.axhline(100.0, color="#222222", ls="--", lw=1.0, label="Ideal Feasible VOI* (100%)")
    ax2.set_xlabel("Acquisition Budget (% of Cohort)")
    ax2.set_ylabel("True Expected Utility Recovery (% of Ideal VOI*)")
    ax2.set_title("B. Utility Recovery Across Budgets (High Het., High Pred.)")
    ax2.set_ylim(55, 104)
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig_sim_voi_applicability_map.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=== CHECKPOINT 2: CONTROLLED BAYESIAN VOI APPLICABILITY SIMULATION ===")

    # 1. Primary 3x3 Applicability Map (s_H x rho at 10% budget, mu_H=0.8, tau=0.05)
    grid_res = []
    idx = 0
    for s_h in (0.0, 0.45, 0.85):
        for rho in (0.0, 0.5, 0.9):
            idx += 1
            r = run_scenario(f"grid_sH{s_h}_rho{rho}", mu_h=0.8, s_h=s_h, rho=rho, budget_frac=0.10, tau=0.05, seed=50000 + idx * 101)
            grid_res.append(r)
            c_bu = r["paired_nb_contrasts"]["VOI_Learned_vs_BU"]
            c_cs = r["paired_nb_contrasts"]["VOI_Learned_vs_ConstSigma"]
            c_st = r["paired_nb_contrasts"]["True_VOI_Star_vs_BU"]
            ev = r["expected_true_voi_captured_x1000"]
            print(
                f"  [sH={s_h:.2f} rho={rho:.1f} flip={r['obs_flip_rate_pct']:4.1f}% R={r['acq_to_flip_ratio_R']:.2f}x] "
                f"VOI-BU={c_bu['delta']:+.3f}(±{c_bu['se']:.2f}) | VOI-Const={c_cs['delta']:+.3f}(±{c_cs['se']:.2f}) | "
                f"VOI*-BU={c_st['delta']:+.3f} | UtilRecov: BU={ev['utility_recovery_bu_pct']:.1f}% Const={ev['utility_recovery_const_pct']:.1f}% VOI={ev['utility_recovery_voi_pct']:.1f}%"
            )

    # 2. Sensitivity Suite (at High Het s_H=0.85, High Pred rho=0.9)
    # Reuse the exact 10% cell from grid_3x3 so Figure 5A, Figure 5B, and Table 5 are 100% identical!
    print("\n--- Sensitivity Suite (s_H=0.85, rho=0.9) ---")
    grid_hh_10 = [r for r in grid_res if r["params"]["s_h"] == 0.85 and r["params"]["rho"] == 0.9][0]
    sens_budget = []
    for bi, bf in enumerate((0.05, 0.10, 0.25, 0.50)):
        if abs(bf - 0.10) < 1e-9:
            r = dict(grid_hh_10)
            r["label"] = "sens_budget_10pct"
        else:
            r = run_scenario(f"sens_budget_{int(bf*100)}pct", mu_h=0.8, s_h=0.85, rho=0.9, budget_frac=bf, tau=0.05, seed=60000 + bi * 101)
        sens_budget.append(r)
        c_bu = r["paired_nb_contrasts"]["VOI_Learned_vs_BU"]
        ev = r["expected_true_voi_captured_x1000"]
        print(
            f"  [Budget {int(bf*100):2d}% R={r['acq_to_flip_ratio_R']:.2f}x] VOI-BU={c_bu['delta']:+.3f}(±{c_bu['se']:.2f}) | "
            f"UtilRecov: BU={ev['utility_recovery_bu_pct']:.1f}% Const={ev['utility_recovery_const_pct']:.1f}% VOI={ev['utility_recovery_voi_pct']:.1f}% | "
            f"NB(BU/Const/VOI/DGRB/VOI*)={r['nb_per_1000']['BU']:.2f}/{r['nb_per_1000']['VOI_ConstSigma']:.2f}/{r['nb_per_1000']['VOI_Learned']:.2f}/{r['nb_per_1000']['DirectGain_RB']:.2f}/{r['nb_per_1000']['True_VOI_Star']:.2f}"
        )

    sens_other = []
    other_specs = [
        ("sens_strength_weak", 0.4, 0.85, 0.9, 0.10, 0.05, False, False, False),
        ("sens_strength_strong", 1.2, 0.85, 0.9, 0.10, 0.05, False, False, False),
        ("sens_miscalibrated_p1", 0.8, 0.85, 0.9, 0.10, 0.05, True, False, False),
        ("sens_noisy_dispersion", 0.8, 0.85, 0.9, 0.10, 0.05, False, True, False),
        ("sens_tau_0p02", 0.8, 0.85, 0.9, 0.10, 0.02, False, False, False),
        ("sens_tau_0p10", 0.8, 0.85, 0.9, 0.10, 0.10, False, False, False),
        ("sens_asymmetric_high", 0.8, 0.85, 0.9, 0.10, 0.05, False, False, True),
        ("sens_asymmetric_part", 0.8, 0.85, 0.5, 0.10, 0.05, False, False, True),
    ]
    for oi, (lbl, mh, sh, rh, bf, tv, misc, ndisp, asym) in enumerate(other_specs):
        r = run_scenario(lbl, mu_h=mh, s_h=sh, rho=rh, budget_frac=bf, tau=tv, miscalibrate_p1=misc, noisy_dispersion=ndisp, asymmetric=asym, seed=70000 + oi * 101)
        sens_other.append(r)
        c_bu = r["paired_nb_contrasts"]["VOI_Learned_vs_BU"]
        c_cs = r["paired_nb_contrasts"]["VOI_Learned_vs_ConstSigma"]
        c_dg = r["paired_nb_contrasts"]["VOI_Learned_vs_DirectGain_RB"]
        ev = r["expected_true_voi_captured_x1000"]
        dg_rec = 100.0 * ev["DirectGain_RB"] / max(ev["True_VOI_Star"], 1e-9)
        print(
            f"  [{lbl:22s}] skew={r['dlogit_skew']:+.2f} dn/up={r['obs_flip_down_over_up']:.1f}x | "
            f"VOI-BU={c_bu['delta']:+.3f}(±{c_bu['se']:.2f}) | VOI-Const={c_cs['delta']:+.3f}(±{c_cs['se']:.2f}) | VOI-DGRB={c_dg['delta']:+.3f} | "
            f"UtilRecov: BU={ev['utility_recovery_bu_pct']:.1f}% Const={ev['utility_recovery_const_pct']:.1f}% VOI={ev['utility_recovery_voi_pct']:.1f}% DGRB={dg_rec:.1f}%"
        )

    make_sim_figure(grid_res, sens_budget)
    out = {"grid_3x3": grid_res, "sensitivity_budget": sens_budget, "sensitivity_other": sens_other}
    out_path = CKPT_DIR / "checkpoint2_controlled_simulation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and fig_sim_voi_applicability_map.png in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
