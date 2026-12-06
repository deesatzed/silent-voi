"""Core mathematical & statistical primitives for Silent-VOI:
- Mode-aligned strictly proper Beta scoring rule at rare functional threshold tau*
- Box-constrained water-filling Neyman pilot allocation
- Exact Breslow-Cain stratum log sampling-ratio offsets
- Coherent 7-node Gauss-Hermite VOI with 46-step exact martingale bisection
- Vickers Net Benefit, Enrichment Factor (EF@k), AUPRC, Recall@Budget, calibration metrics
- Paired gene-cluster ratio bootstrap (B=10,000, Davison-Hinkley floor)
- Gene-cluster bootstrap 95% upper bound for missed-needle ledgers (zero row-level CI optimism)
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, expit, logit
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# Exact 7-node probabilist's Gauss-Hermite quadrature nodes & weights for Z ~ N(0, 1)
_GH_X_PHYS, _GH_W_PHYS = np.polynomial.hermite.hermgauss(7)
GH7_NODES = np.sqrt(2.0) * _GH_X_PHYS
GH7_WEIGHTS = _GH_W_PHYS / np.sqrt(np.pi)


def clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def mode_aligned_beta_score(
    p: np.ndarray,
    y: np.ndarray,
    tau: float = 0.05,
    kappa: float = 20.0,
) -> np.ndarray:
    """Strictly proper positively oriented Beta scoring rule peaked at threshold tau."""
    p = clip_prob(p)
    y = np.asarray(y, dtype=np.float64)
    a = 1.0 + kappa * tau
    b = 1.0 + kappa * (1.0 - tau)
    term_pos = (b / (a + b)) * (1.0 - betainc(a, b + 1.0, p))
    term_neg = (a / (a + b)) * betainc(a + 1.0, b, p)
    return -(y * term_pos + (1.0 - y) * term_neg)


def neyman_waterfill(
    N_h: np.ndarray,
    sd_h: np.ndarray,
    n_total: int,
    n_min: int = 2,
) -> np.ndarray:
    """Box-constrained water-filling Neyman allocation: min(N_h, n_min) <= n_h <= N_h, sum == n_total."""
    N_h = np.asarray(N_h, dtype=np.int64)
    sd_h = np.maximum(np.asarray(sd_h, dtype=np.float64), 1e-8)
    lo_cap = np.minimum(N_h, n_min)
    if n_total <= int(lo_cap.sum()):
        return lo_cap.copy()
    if n_total >= int(N_h.sum()):
        return N_h.copy()

    w = N_h * sd_h
    lo, hi = 0.0, float(N_h.max()) / max(float(w[w > 0].min()) if np.any(w > 0) else 1e-12, 1e-12) * 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        alloc = np.clip(mid * w, lo_cap, N_h)
        if alloc.sum() < n_total:
            lo = mid
        else:
            hi = mid
    raw = np.clip(0.5 * (lo + hi) * w, lo_cap, N_h)
    n_h = np.floor(raw).astype(np.int64)
    rem = int(n_total - n_h.sum())
    if rem > 0:
        frac = raw - n_h
        room = (N_h - n_h) > 0
        order = np.argsort(-np.where(room, frac, -1.0))
        for idx in order[:rem]:
            n_h[idx] += 1
    elif rem < 0:
        frac = n_h - raw
        room = (n_h - lo_cap) > 0
        order = np.argsort(-np.where(room, frac, -1.0))
        for idx in order[: (-rem)]:
            n_h[idx] -= 1
    assert int(n_h.sum()) == n_total, f"Waterfill sum mismatch: {n_h.sum()} != {n_total}"
    assert np.all(n_h >= lo_cap) and np.all(n_h <= N_h)
    return n_h


def breslow_cain_offsets(
    n_pos_s: np.ndarray,
    N_pos_s: np.ndarray,
    n_neg_s: np.ndarray,
    N_neg_s: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """Exact Breslow-Cain stratum log sampling-ratio offsets: log(q_1(s) / q_0(s))."""
    q1 = np.clip(np.asarray(n_pos_s, dtype=np.float64) / np.maximum(N_pos_s, 1.0), eps, 1.0)
    q0 = np.clip(np.asarray(n_neg_s, dtype=np.float64) / np.maximum(N_neg_s, 1.0), eps, 1.0)
    return np.log(q1 / q0)


def solve_martingale_shift(p1: np.ndarray, sigma: np.ndarray, n_iter: int = 46) -> np.ndarray:
    """Exact vectorized 46-step bisection solving E_Z[expit(logit(p1) + mu* + sigma*Z)] = p1."""
    p1 = clip_prob(p1)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    l1 = logit(p1)
    lo = -14.0 * np.ones_like(p1)
    hi = 14.0 * np.ones_like(p1)
    nodes = GH7_NODES[None, :]
    weights = GH7_WEIGHTS[None, :]
    l1_col = l1[:, None]
    sig_col = sigma[:, None]
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        val = np.sum(weights * expit(l1_col + mid[:, None] + sig_col * nodes), axis=1)
        lo = np.where(val < p1, mid, lo)
        hi = np.where(val >= p1, mid, hi)
    return 0.5 * (lo + hi)


def coherent_gh_voi(
    p1: np.ndarray,
    sigma: np.ndarray,
    tau: float = 0.05,
    cost_nb: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Coherent 7-node Gauss-Hermite Value of Information at threshold tau (in Vickers NB units)."""
    p1 = clip_prob(p1)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    mu = solve_martingale_shift(p1, sigma)
    l1 = logit(p1)
    p2_grid = expit(l1[:, None] + mu[:, None] + sigma[:, None] * GH7_NODES[None, :])
    ev_after = np.sum(GH7_WEIGHTS[None, :] * np.maximum(0.0, (p2_grid - tau) / (1.0 - tau)), axis=1)
    ev_before = np.maximum(0.0, (p1 - tau) / (1.0 - tau))
    gross = np.maximum(0.0, ev_after - ev_before)
    net = gross - np.asarray(cost_nb, dtype=np.float64)
    return gross, net


def row_vickers_nb(y: np.ndarray, p: np.ndarray, tau: float, cost_nb: float | np.ndarray = 0.0) -> np.ndarray:
    """Per-variant Vickers Net Benefit contribution (x1000 so mean == NB per 1,000 variants)."""
    sel = (np.asarray(p, dtype=np.float64) >= tau).astype(np.float64)
    yv = np.asarray(y, dtype=np.float64)
    return 1000.0 * (sel * yv - (tau / (1.0 - tau)) * sel * (1.0 - yv) - np.asarray(cost_nb, dtype=np.float64))


def enrichment_factor(y: np.ndarray, scores: np.ndarray, top_frac: float = 0.05) -> float:
    """Enrichment Factor EF@top_frac = (hit rate in top_frac) / (base prevalence)."""
    y = np.asarray(y, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    prev = float(np.mean(y))
    if prev <= 0.0:
        return 0.0
    k = max(1, int(np.ceil(top_frac * len(y))))
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return float(np.mean(y[top_idx]) / prev)


def recall_at_top_frac(y: np.ndarray, scores: np.ndarray, top_frac: float = 0.05) -> float:
    """Recall among the top_frac highest-scoring variants."""
    y = np.asarray(y, dtype=np.float64)
    n_pos = float(np.sum(y))
    if n_pos <= 0.0:
        return 0.0
    k = max(1, int(np.ceil(top_frac * len(y))))
    top_idx = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:k]
    return float(np.sum(y[top_idx]) / n_pos)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def holm_adjust(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """AUROC, AUPRC, CITL, logistic calibration slope, and 20-quantile ICI."""
    y = np.asarray(y, dtype=np.int64)
    p = clip_prob(p)
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    auprc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else 0.0
    citl = float(np.mean(y) - np.mean(p))
    if len(np.unique(y)) > 1:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logit(p).reshape(-1, 1), y)
        slope = float(lr.coef_[0, 0])
    else:
        slope = 1.0
    q_edges = np.quantile(p, np.linspace(0.0, 1.0, 21))
    q_edges[0] -= 1e-9
    q_edges[-1] += 1e-9
    ici = 0.0
    n = len(y)
    for j in range(20):
        mask = (p > q_edges[j]) & (p <= q_edges[j + 1])
        if mask.any():
            ici += (mask.sum() / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"auroc": auroc, "auprc": auprc, "citl": citl, "slope": slope, "ici": float(ici)}


def cluster_ratio_bootstrap(
    val_a: np.ndarray,
    val_b: np.ndarray,
    clusters: np.ndarray,
    B: int = 10000,
    seed: int = 40261206,
) -> dict[str, float | list[float]]:
    """Paired gene-cluster ratio bootstrap of mean(val_a - val_b) with Davison-Hinkley floor p >= 2/(B+1)."""
    diff = np.asarray(val_a, dtype=np.float64) - np.asarray(val_b, dtype=np.float64)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    cl_sum = np.bincount(inv, weights=diff, minlength=G)
    cl_n = np.bincount(inv, minlength=G).astype(np.float64)
    point = float(cl_sum.sum() / max(cl_n.sum(), 1.0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    boot = cl_sum[idx].sum(axis=1) / np.maximum(cl_n[idx].sum(axis=1), 1.0)

    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    p_le0 = (1.0 + float(np.sum(boot <= 0.0))) / (B + 1.0)
    p_ge0 = (1.0 + float(np.sum(boot >= 0.0))) / (B + 1.0)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "delta": point,
        "ci95": [float(ci_lo), float(ci_hi)],
        "p_two_sided": float(p_two),
        "n_clusters": int(G),
        "B": int(B),
    }


def cluster_rate_ub95(
    num_indicator: np.ndarray,
    den_indicator: np.ndarray,
    clusters: np.ndarray,
    B: int = 10000,
    seed: int = 45261206,
) -> dict[str, float]:
    """Gene-cluster bootstrap point estimate & one-sided 95% upper bound for ratio sum(num)/sum(den)."""
    num = np.asarray(num_indicator, dtype=np.float64)
    den = np.asarray(den_indicator, dtype=np.float64)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    c_num = np.bincount(inv, weights=num, minlength=G)
    c_den = np.bincount(inv, weights=den, minlength=G)
    tot_den = float(c_den.sum())
    point = float(c_num.sum() / tot_den) if tot_den > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    b_num = c_num[idx].sum(axis=1)
    b_den = c_den[idx].sum(axis=1)
    valid = b_den > 0
    rates = np.where(valid, b_num / np.maximum(b_den, 1.0), 0.0)
    ub95 = float(np.percentile(rates, 95.0))
    return {"point": point, "cluster_ub95": ub95, "n_clusters": int(G), "num": float(c_num.sum()), "den": tot_den}
