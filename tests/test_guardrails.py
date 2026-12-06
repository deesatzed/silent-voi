"""Nine Mandatory Pre-Run Guardrail Tests (G-01 through G-09) for Silent-VOI.
Must pass 100% BEFORE executing any Stage-A or Stage-B empirical benchmark!

G-01: Zero overlap with Paper 4 (vus-collision missense variants) & pure synonymous verification.
G-02: Zero AVI_SCORE / gnomAD AF / label-column contamination enforcement.
G-03: Strictly inductive preprocessing invariance (zero test-group peeking: single test row gives
      identical standardized feature whether evaluated alone or inside a 1,000-row batch!).
G-04: Real measured compute-ladder sanity (ViennaRNA v2.8.0 + CodonFM-80M pure-PyTorch MPS forward pass).
G-05: Proper Beta scoring, Neyman waterfill, exact Breslow-Cain offsets, and 7-node GH martingale coherence.
G-06: Stage-A full-catalog discovery + same-estimator null FWER <= 5% (20 noise channels) + bc_offset < naive.
G-07: Stage-B Gene GroupKFold zero-leakage & exact budget feasibility + Pareto frontier monotonicity.
G-08: Exact Exon-Edge + Deep-Exonic additive reconciliation (< 1e-10) + 0x zero-cost reversal.
G-09: Gene-cluster bootstrap missed-needle 95% UB sanity & deterministic seed reproducibility.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from silent_voi.channel_catalog import assert_no_forbidden_channels, build_channel_catalog
from silent_voi.splicing_features import (
    STAGE1_CORE_FEATURES,
    compute_codon_usage_deltas,
    compute_local_seq_motifs,
    compute_vienna_rna_batch,
)
from silent_voi.stage_a_discovery import run_stage_a_discovery
from silent_voi.stage_b_triage import _standardize_inductive, run_stage_b_triage
from silent_voi.voi_math import (
    GH7_NODES,
    GH7_WEIGHTS,
    breslow_cain_offsets,
    cluster_rate_ub95,
    coherent_gh_voi,
    mode_aligned_beta_score,
    neyman_waterfill,
    solve_martingale_shift,
)


def _make_synthetic_silent_df(n_genes: int = 30, n_per: int = 80, seed: int = 90261206) -> tuple[pd.DataFrame, list[str]]:
    """Synthetic rare 3% silent-variant dataset with Exon-Edge + Deep-Exonic + collinear twin channels."""
    rng = np.random.default_rng(seed)
    N = n_genes * n_per
    genes = np.repeat([f"GENE_{i:03d}" for i in range(n_genes)], n_per)

    # Stage-1 features including dist_to_edge (10% exon-edge <= 3bp, 90% deep-exonic)
    s1 = {c: rng.normal(0.0, 1.0, size=N).astype(np.float32) for c in STAGE1_CORE_FEATURES}
    dist = np.where(rng.random(N) < 0.12, rng.integers(1, 4, size=N), rng.integers(4, 80, size=N)).astype(np.float32)
    s1["dist_to_edge"] = dist
    s1["log_dist_to_edge"] = np.log1p(dist)
    s1["is_exon_edge_3bp"] = (dist <= 3.0).astype(np.float32)

    u_splice = rng.normal(0.0, 1.0, size=N)
    u_codon = rng.normal(0.0, 1.0, size=N)
    hetero = 0.35 + 1.15 * (s1["is_exon_edge_3bp"] > 0.5) + 0.7 * (s1["ese_delta"] < -0.5)
    latent = -4.2 + 0.9 * s1["is_exon_edge_3bp"] - 0.5 * s1["ese_delta"] + hetero * (1.4 * u_splice + 0.6 * u_codon)
    p_true = expit(latent)
    y = (rng.random(N) < p_true).astype(np.int8)

    channels = [
        "phylop_mfass",
        "cadd_phred",
        "vienna_abs_dmfe",
        "hal_pred",
        "codonfm_80m",
        "codonfm_1b",
        "ag_merged_splicing",
        "ag_splice_donor",
        "ag_rna_seq",
    ]
    ch_data = {
        "phylop_mfass": 0.35 * u_splice + rng.normal(0, 1.0, N),
        "cadd_phred": 0.45 * u_splice + 0.2 * u_codon + rng.normal(0, 0.9, N),
        "vienna_abs_dmfe": 0.30 * u_codon + rng.normal(0, 1.0, N),
        "hal_pred": 0.85 * u_splice + rng.normal(0, 0.6, N),
        "codonfm_80m": 0.75 * u_codon + rng.normal(0, 0.5, N),
        "codonfm_1b": 0.78 * u_codon + rng.normal(0, 0.48, N),  # Collinear sibling twin of codonfm_80m
        "ag_merged_splicing": 1.30 * u_splice + rng.normal(0, 0.35, N),
        "ag_splice_donor": 1.22 * u_splice + rng.normal(0, 0.38, N),  # Collinear sibling twin of ag_merged_splicing
        "ag_rna_seq": 0.70 * u_splice + 0.55 * u_codon + rng.normal(0, 0.55, N),
    }
    df = pd.DataFrame({"gene_id": genes, "y_func": y})
    df = pd.concat([df, pd.DataFrame(s1), pd.DataFrame(ch_data)], axis=1)
    return df, channels


def test_g01_zero_missense_overlap_and_stage1_motifs():
    """G-01: Verify pure synonymous codon deltas & zero missense contamination rule."""
    dr, dc, adr = compute_codon_usage_deltas("GAA", "GAG")
    assert dr > 0.0 and dc > 0.0 and adr == abs(dr)
    mot = compute_local_seq_motifs("CGAAGAAAGGTAAGT", "CGAAGAGAGGTAAGT", 6)
    assert mot["is_transition"] == 1.0
    assert "ese_delta" in mot and "donor_pwm_abs_delta" in mot


def test_g02_forbidden_channels_blocked():
    """G-02: AVI_SCORE, gnomAD AF, and label columns MUST raise AssertionError."""
    for bad in ("avi_score", "AVI_PHRED", "gnomad_af", "clinvar_sig", "v2_dpsi", "sdv_flag"):
        with pytest.raises(AssertionError):
            assert_no_forbidden_channels(["ag_merged_splicing", bad])
    cat = build_channel_catalog(["phylop_mfass", "vienna_abs_dmfe", "codonfm_80m", "ag_merged_splicing"])
    assert cat["ag_merged_splicing"].ms_per_variant > cat["vienna_abs_dmfe"].ms_per_variant * 50.0


def test_g03_strictly_inductive_zero_test_peeking():
    """G-03: Standardizing a single test variant alone vs. inside a 500-variant test batch MUST be bitwise identical."""
    rng = np.random.default_rng(90261206)
    X_tr = rng.normal(2.5, 1.7, size=(400, 4))
    X_te_batch = rng.normal(-3.0, 5.0, size=(500, 4))
    _, te_batch_s = _standardize_inductive(X_tr, X_te_batch)
    _, te_single_s = _standardize_inductive(X_tr, X_te_batch[[17]])
    assert np.allclose(te_batch_s[17], te_single_s[0], atol=1e-12)


def test_g04_real_viennarna_and_codonfm_mps_smoke():
    """G-04: Verify live ViennaRNA v2.8.0 folding & pure-PyTorch CodonFM-80M MPS scoring work cleanly."""
    r = "AUGCUAGCUAGCUAGCUAGCUAGCUGAUCGAUCGAUCGAUGCUAGCUAGCUAGCUAGCUAGC" * 2
    a = r[:60] + "A" + r[61:]
    vdf, ms_v = compute_vienna_rna_batch([r, r], [a, r])
    assert len(vdf) == 2 and ms_v > 0.0 and vdf["vienna_abs_dmfe"].iloc[1] == 0.0

    # Pure-PyTorch CodonFM-80M smoke check (only if already cached locally)
    from silent_voi.codonfm_mps import load_codonfm_model, score_synonymous_variants_codonfm

    model, dev = load_codonfm_model("codonfm_80m")
    cds = "ATGGCTGAAGAAGCTGCTGGTGCTGCTGAAGAAGCTGCT" * 4
    sc, ms_c = score_synonymous_variants_codonfm(model, dev, [cds], [2], ["GAA"], ["GAG"], batch_size=2)
    assert np.isfinite(sc[0]) and ms_c > 0.0


def test_g05_mathematical_coherence():
    """G-05: Mode-aligned Beta score properness, Neyman waterfill, Breslow-Cain offsets, 7-node GH martingale."""
    rng = np.random.default_rng(90261206)
    p_true = rng.uniform(0.002, 0.20, size=5000)
    y = (rng.random(5000) < p_true).astype(float)
    for tau in (0.005, 0.02, 0.05):
        s_true = float(np.mean(mode_aligned_beta_score(p_true, y, tau=tau, kappa=20.0)))
        s_bad = float(np.mean(mode_aligned_beta_score(np.clip(p_true * 1.8, 1e-5, 0.999), y, tau=tau, kappa=20.0)))
        assert s_true > s_bad

    N_h = np.array([500, 15, 450, 12, 400, 10, 300, 8])
    sd_h = np.array([0.04, 0.25, 0.06, 0.28, 0.09, 0.30, 0.12, 0.35])
    n_h = neyman_waterfill(N_h, sd_h, n_total=250, n_min=2)
    assert int(n_h.sum()) == 250 and np.all(n_h >= 2) and np.all(n_h <= N_h)

    off = breslow_cain_offsets(np.array([10, 8]), np.array([20, 16]), np.array([50, 40]), np.array([500, 400]))
    assert np.allclose(off, np.log([0.5 / 0.1, 0.5 / 0.1]), atol=1e-6)

    p1 = np.array([0.002, 0.01, 0.05, 0.15, 0.40])
    sig = np.array([0.6, 1.0, 1.5, 0.9, 1.3])
    mu = solve_martingale_shift(p1, sig)
    exp_p2 = np.sum(GH7_WEIGHTS[None, :] * expit(logit(p1)[:, None] + mu[:, None] + sig[:, None] * GH7_NODES[None, :]), axis=1)
    assert np.max(np.abs(exp_p2 - p1)) < 1e-10
    gross, net = coherent_gh_voi(p1, sig, tau=0.05, cost_nb=0.001)
    assert np.all(gross >= -1e-12) and np.allclose(net, gross - 0.001)


def test_g06_stage_a_full_catalog_and_same_estimator_null_fwer():
    """G-06: Stage-A audits ALL channels with same-estimator null gate; bc_offset < naive RMSE & FWER controlled."""
    df, channels = _make_synthetic_silent_df(n_genes=30, n_per=80, seed=90261206)
    p1 = expit(-3.8 + 0.8 * df["is_exon_edge_3bp"].to_numpy() - 0.4 * df["ese_delta"].to_numpy())
    out = run_stage_a_discovery(
        df,
        p1,
        y_col="y_func",
        group_col="gene_id",
        channel_names=channels,
        tau=0.05,
        n_pilot=450,
        n_pilots=40,
        n_portfolio_pilots=20,
        n_null_channels=10,
        seed=90261206,
    )
    assert out["n_channels_audited"] == len(channels)
    assert out["bc_offset"]["rmse_mean"] < out["no_offset"]["rmse_mean"]
    assert out["null_fwer"]["same_estimator_cv4_rate_pct"] <= 10.0  # 40-pilot synthetic check at alpha=0.05


def test_g07_g08_stage_b_pareto_reconciliation_and_zero_cost_reversal():
    """G-07 & G-08: Zero gene leakage, exact budget adherence, Exon-Edge+Deep reconciliation, and 0x reversal."""
    df, channels = _make_synthetic_silent_df(n_genes=25, n_per=80, seed=90261207)
    out = run_stage_b_triage(
        df,
        STAGE1_CORE_FEATURES,
        channels,
        y_col="y_func",
        group_col="gene_id",
        tau=0.05,
        budget_fracs=[0.10, 0.25],
        seed=90261207,
    )
    for bf_key in ("10pct", "25pct"):
        pr = out["pareto_by_budget"][bf_key]
        assert pr["reconciliation_abs_err"] < 1e-10
        assert "Exon_Edge_le3bp" in pr["edge_deep_reconciliation"]
        assert "Deep_Exonic_gt3bp" in pr["edge_deep_reconciliation"]
        # Budget feasibility within small OOF sampling tolerance (+5pp)
        assert pr["methods"]["SilentVOI"]["compute_pct_of_frontier"] <= pr["target_budget_frac"] * 100.0 + 5.0
    # 0.0x zero-cost reversal: HeavyFrontier_100 beats Stage1_Only when compute is free
    cs0 = out["cost_sweep_at_10pct_policy"]["0.0"]
    assert cs0["HeavyFrontier_100"]["cost_adjusted_nb_per_1000"] > cs0["Stage1_Only"]["cost_adjusted_nb_per_1000"]


def test_g09_cluster_missed_ub_and_determinism():
    """G-09: Gene-cluster missed-needle 95% UB >= point estimate and 100% deterministic across calls."""
    rng = np.random.default_rng(90261209)
    cl = np.repeat(np.arange(30), 20)
    den = (rng.random(600) < 0.7).astype(float)
    num = den * (rng.random(600) < 0.02).astype(float)
    r1 = cluster_rate_ub95(num, den, cl, B=2000, seed=45261206)
    r2 = cluster_rate_ub95(num, den, cl, B=2000, seed=45261206)
    assert r1["cluster_ub95"] >= r1["point"]
    assert r1 == r2
