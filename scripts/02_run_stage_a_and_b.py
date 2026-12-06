#!/usr/bin/env python3
"""Run Full Silent-VOI Empirical Benchmarks: Stage-A Discovery & Stage-B Compute-Constrained Triage.

Executes across both orthogonal pillars:
- Pillar 1A: MFASS Pure Synonymous (N=4,775; 93.15% deep-exonic; tau=0.05)
- Pillar 1B: MFASS Full Non-Protein-Altering (N=18,337 = synonymous + intronic; tau=0.05)
- Pillar 2A: Exhaustive ACMG SF v3.2 ClinVar 1-star+ (N=62,814; tau=0.005) & 2-star+ (N=31,253; tau=0.005)
- Pillar 2B: Strict Prospective Post-July-2025 ClinVar Temporal Holdout (train <2025-07, test >=2025-07: N=20,352)

Saves clean JSON checkpoints under results/checkpoints/:
- stage_a_results.json
- stage_b_results.json
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", message="X does not have valid feature names")

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402
from silent_voi.splicing_features import STAGE1_CORE_FEATURES  # noqa: E402
from silent_voi.stage_a_discovery import run_stage_a_discovery  # noqa: E402
from silent_voi.stage_b_triage import _fit_stage1_oof_and_pred, run_stage_b_triage  # noqa: E402

PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
TIMINGS_PATH = os.path.join(CKPT_DIR, "measured_timings.json")
os.makedirs(CKPT_DIR, exist_ok=True)


def compute_oof_stage1_probs(
    df: pd.DataFrame,
    stage1_cols: list[str],
    y_col: str,
    group_col: str,
    seed: int = 20261206,
) -> np.ndarray:
    """Compute strictly out-of-fold 5-fold Gene GroupKFold Stage-1 calibrated probabilities for Stage-A pilots."""
    X = df[stage1_cols].to_numpy(dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.int64)
    g = df[group_col].astype(str).to_numpy()
    p1_oof = np.zeros(len(df), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for fi, (tr, te) in enumerate(gkf.split(X, y, g)):
        _, p1_te = _fit_stage1_oof_and_pred(X[tr], y[tr], g[tr], X[te], seed=seed + fi * 13)
        p1_oof[te] = p1_te
    return p1_oof


def _print_stage_a_summary(name: str, res: dict[str, Any]) -> None:
    print(f"\n--- Stage-A [{name}] (N={res['n_total']:,}, pos={res['n_pos']:,}, n_pilot={res['n_pilot']}, channels={res['n_channels_audited']}) ---")
    print(
        f"  RMSE: bc_offset={res['bc_offset']['rmse_mean']:.6f} | "
        f"ipw={res['ipw']['rmse_mean']:.6f} | no_offset={res['no_offset']['rmse_mean']:.6f}"
    )
    print(
        f"  Wilcoxon RMSE: bc vs no_offset p={res['wilcoxon_bc_vs_no_offset_rmse']['p_two_sided']:.3e} "
        f"(win={res['wilcoxon_bc_vs_no_offset_rmse']['win_rate_pct']:.1f}%) | "
        f"bc vs ipw p={res['wilcoxon_bc_vs_ipw_rmse']['p_two_sided']:.3e} "
        f"(win={res['wilcoxon_bc_vs_ipw_rmse']['win_rate_pct']:.1f}%)"
    )
    print(
        f"  Spearman rho: bc={res['bc_offset']['rho_mean']:.4f} | ipw={res['ipw']['rho_mean']:.4f} | "
        f"no_offset={res['no_offset']['rho_mean']:.4f}"
    )
    nf = res["null_fwer"]
    print(
        f"  Same-Estimator Null FWER (20 noise ch): cv4_gate={nf['same_estimator_cv4_rate_pct']:.2f}% | "
        f"uncorrected_z={nf['naive_uncorrected_z_rate_pct']:.2f}%"
    )
    top5 = sorted(res["oracle_channel_gains"].items(), key=lambda kv: -kv[1])[:5]
    print("  Top-5 Oracle Beta Gains:", ", ".join(f"{k}={v:.5f}" for k, v in top5))
    print(f"  Portfolio Recall@4={res['portfolio_selection']['mean_top4_oracle_recall_pct']:.1f}% | modal={res['portfolio_selection']['modal_portfolio']}")


def _print_stage_b_summary(name: str, res: dict[str, Any]) -> None:
    print(f"\n=== Stage-B [{name}] (N={res['n_evaluated']:,}, pos={res['n_positives']:,}, prev={res['prevalence']*100:.3f}%, tau={res['tau']}) ===")
    s1c = res["stage1_calibration"]
    print(f"  Stage-1 OOF Cal: AUROC={s1c['auroc']:.4f} | AUPRC={s1c['auprc']:.4f} | ECE={s1c['ece']:.5f} | slope={s1c['cal_slope']:.3f}")
    for bf_key, pr in res["pareto_by_budget"].items():
        m = pr["methods"]
        c_buf = pr["contrasts_nb"]["SilentVOI_vs_BU_Frontier"]
        c_buco = pr["contrasts_nb"]["SilentVOI_vs_BU_CostOptimal"]
        c_co100 = pr["contrasts_nb"]["SilentVOI_vs_CostOptimal_100"]
        ml = pr["missed_needle_ledger"]
        print(
            f"  [Budget {bf_key:5s}] S1={m['Stage1_Only']['nb_per_1000']:.2f} | "
            f"CO_100={m['CostOptimal_Single_100']['nb_per_1000']:.2f} ({m['CostOptimal_Single_100']['compute_pct_of_frontier']:.1f}%) | "
            f"BU_CO={m['BU_CostOptimal']['nb_per_1000']:.2f} ({m['BU_CostOptimal']['compute_pct_of_frontier']:.1f}%) | "
            f"BU_HF={m['BU_Frontier']['nb_per_1000']:.2f} ({m['BU_Frontier']['compute_pct_of_frontier']:.1f}%) | "
            f"SilentVOI={m['SilentVOI']['nb_per_1000']:.2f} ({m['SilentVOI']['compute_pct_of_frontier']:.1f}%, EF_ret={m['SilentVOI']['ef_retention_vs_frontier_pct']:.1f}%) | "
            f"Hybrid={m['Hybrid_Ensemble']['nb_per_1000']:.2f} | "
            f"HF_100={m['HeavyFrontier_100']['nb_per_1000']:.2f}"
        )
        print(
            f"    Deltas (NB/1k): vs BU_HF={c_buf['diff']:+.3f} (p={c_buf['p_two_sided']:.4g}) | "
            f"vs BU_CO={c_buco['diff']:+.3f} (p={c_buco['p_two_sided']:.4g}) | "
            f"vs CO_100={c_co100['diff']:+.3f} (p={c_co100['p_two_sided']:.4g}) | "
            f"Missed={ml['missed_n']}/{ml['frontier_caught_n']} (UB95_skip={ml['missed_of_skipped']['cluster_ub95']*100:.3f}%, UB95_caught={ml['missed_of_frontier_caught']['cluster_ub95']*100:.2f}%) | "
            f"recon_err={pr['reconciliation_abs_err']:.2e}"
        )
    cs0 = res["cost_sweep_at_10pct_policy"]["0.0"]
    cs1 = res["cost_sweep_at_10pct_policy"]["1.0"]
    print(
        f"  Cost Sweep: 0.0x [HF_100={cs0['HeavyFrontier_100']['cost_adjusted_nb_per_1000']:.2f} vs SilentVOI={cs0['SilentVOI']['cost_adjusted_nb_per_1000']:.2f}] | "
        f"1.0x [HF_100={cs1['HeavyFrontier_100']['cost_adjusted_nb_per_1000']:.2f} vs SilentVOI={cs1['SilentVOI']['cost_adjusted_nb_per_1000']:.2f}]"
    )


def main() -> None:
    t0 = time.perf_counter()
    print("=== Loading Pillar 1 (MFASS) & Pillar 2 (ACMG SF v3.2) Parquets ===")
    df_p1_all = pd.read_parquet(os.path.join(PROC_DIR, "pillar1_mfass_silent.parquet"))
    df_p1_syn = df_p1_all[df_p1_all["is_pure_synonymous"]].reset_index(drop=True)
    df_p2 = pd.read_parquet(os.path.join(PROC_DIR, "pillar2_acmg_clinvar_synonymous.parquet"))

    p1_syn_channels = [
        "phylop_mfass", "phastcons_470", "cactus_241", "fitcons", "linsight",
        "cadd_phred", "dann_score", "fathmm_score",
        "vienna_abs_dmfe", "vienna_signed_dmfe", "vienna_bp_diff",
        "openspliceai_80nt", "openspliceai_400nt",
        "hal_pred", "spanr_pred",
        "codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt",
        "ag_merged_splicing", "ag_splice_donor", "ag_splice_acceptor",
        "ag_rna_seq", "ag_polyadenylation", "ag_cage", "ag_procap",
        "ag_atac", "ag_dnase", "ag_chip_tf", "ag_chip_histone", "ag_contact_maps",
    ]
    # Pillar 1B (synonymous + intronic): exclude CDS-only CodonFM (intronic has no CDS), keep HAL (exonic partial coverage) & SPANR (99.8% full coverage)
    p1_all_channels = [c for c in p1_syn_channels if not c.startswith("codonfm_")]

    p2_channels = [
        c for c in [
            "phastcons_470", "cactus_241",
            "vienna_abs_dmfe", "vienna_signed_dmfe", "vienna_bp_diff",
            "openspliceai_80nt", "openspliceai_400nt",
            "codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt",
            "ag_merged_splicing", "ag_splice_donor", "ag_splice_acceptor",
            "ag_rna_seq", "ag_polyadenylation", "ag_cage", "ag_procap",
            "ag_atac", "ag_dnase", "ag_chip_tf", "ag_chip_histone", "ag_contact_maps",
        ]
        if c in df_p2.columns
    ]
    assert_no_forbidden_channels(p1_syn_channels)
    assert_no_forbidden_channels(p1_all_channels)
    assert_no_forbidden_channels(p2_channels)
    print(f"Channels: P1A={len(p1_syn_channels)} | P1B={len(p1_all_channels)} | P2={len(p2_channels)}")

    # =========================================================================
    # STAGE A: Full-Catalog Discovery + Same-Estimator Null FWER
    # =========================================================================
    print("\n================ RUNNING STAGE-A DISCOVERY ================")
    stage_a_out: dict[str, Any] = {}

    p1_syn_base = compute_oof_stage1_probs(df_p1_syn, STAGE1_CORE_FEATURES, "y_sdv", "gene_id", seed=10261206)
    for n_pil, tag in [(400, "p1a_mfass_syn_n400"), (1200, "p1a_mfass_syn_n1200")]:
        res = run_stage_a_discovery(
            df_p1_syn, p1_syn_base, y_col="y_sdv", group_col="gene_id",
            channel_names=p1_syn_channels, tau=0.05, n_pilot=n_pil,
            n_pilots=200, n_portfolio_pilots=100, n_null_channels=20, seed=10261206 + n_pil
        )
        stage_a_out[tag] = res
        _print_stage_a_summary(tag, res)

    p1_all_base = compute_oof_stage1_probs(df_p1_all, STAGE1_CORE_FEATURES, "y_sdv", "gene_id", seed=11261206)
    for n_pil, tag in [(400, "p1b_mfass_all_n400"), (1200, "p1b_mfass_all_n1200")]:
        res = run_stage_a_discovery(
            df_p1_all, p1_all_base, y_col="y_sdv", group_col="gene_id",
            channel_names=p1_all_channels, tau=0.05, n_pilot=n_pil,
            n_pilots=200, n_portfolio_pilots=100, n_null_channels=20, seed=11261206 + n_pil
        )
        stage_a_out[tag] = res
        _print_stage_a_summary(tag, res)

    p2_base = compute_oof_stage1_probs(df_p2, STAGE1_CORE_FEATURES, "y_pathogenic", "gene_id", seed=12261206)
    for n_pil, tag in [(600, "p2_acmg_syn_n600"), (2000, "p2_acmg_syn_n2000")]:
        res = run_stage_a_discovery(
            df_p2, p2_base, y_col="y_pathogenic", group_col="gene_id",
            channel_names=p2_channels, tau=0.005, n_pilot=n_pil,
            n_pilots=200, n_portfolio_pilots=100, n_null_channels=20, seed=12261206 + n_pil
        )
        stage_a_out[tag] = res
        _print_stage_a_summary(tag, res)

    with open(os.path.join(CKPT_DIR, "stage_a_results.json"), "w", encoding="utf-8") as f:
        json.dump(stage_a_out, f, indent=2)
    print(f"\n[Checkpoint] Saved stage_a_results.json ({time.perf_counter()-t0:.1f}s elapsed)")

    # =========================================================================
    # STAGE B: Strictly Inductive Compute-Constrained Pareto Frontier & Triage
    # =========================================================================
    print("\n================ RUNNING STAGE-B PARETO TRIAGE ================")
    stage_b_out: dict[str, Any] = {}

    # 1. Pillar 1A: MFASS Pure Synonymous (N=4,775)
    stage_b_out["p1a_mfass_syn"] = run_stage_b_triage(
        df_p1_syn, STAGE1_CORE_FEATURES, p1_syn_channels,
        y_col="y_sdv", group_col="gene_id", tau=0.05,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH, seed=20261206,
    )
    _print_stage_b_summary("P1A_MFASS_Pure_Synonymous", stage_b_out["p1a_mfass_syn"])

    # 2. Pillar 1B: MFASS Full Non-Protein-Altering (N=18,337)
    stage_b_out["p1b_mfass_all"] = run_stage_b_triage(
        df_p1_all, STAGE1_CORE_FEATURES, p1_all_channels,
        y_col="y_sdv", group_col="gene_id", tau=0.05,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH, seed=21261206,
    )
    _print_stage_b_summary("P1B_MFASS_All_NonProteinAltering", stage_b_out["p1b_mfass_all"])

    # 3. Pillar 2A: Exhaustive ACMG SF v3.2 ClinVar 1-star+ (N=62,814)
    stage_b_out["p2a_acmg_1star"] = run_stage_b_triage(
        df_p2, STAGE1_CORE_FEATURES, p2_channels,
        y_col="y_pathogenic", group_col="gene_id", tau=0.005,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH, seed=22261206,
    )
    _print_stage_b_summary("P2A_ACMG_1star_62814", stage_b_out["p2a_acmg_1star"])

    # 4. Pillar 2A Sensitivity: ACMG SF v3.2 2-star+ (N=31,253)
    df_p2_2s = df_p2[df_p2["is_2star"] == 1].reset_index(drop=True)
    stage_b_out["p2a_acmg_2star"] = run_stage_b_triage(
        df_p2_2s, STAGE1_CORE_FEATURES, p2_channels,
        y_col="y_pathogenic", group_col="gene_id", tau=0.005,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH, seed=23261206,
    )
    _print_stage_b_summary("P2A_ACMG_2star_31253", stage_b_out["p2a_acmg_2star"])

    # 5. Pillar 2B: Strict Prospective Post-July-2025 Temporal Holdout
    tr_idx = np.where(df_p2["is_post_2025_07"].to_numpy() == 0)[0]
    te_idx = np.where(df_p2["is_post_2025_07"].to_numpy() == 1)[0]
    stage_b_out["p2b_acmg_temporal_post202507"] = run_stage_b_triage(
        df_p2, STAGE1_CORE_FEATURES, p2_channels,
        y_col="y_pathogenic", group_col="gene_id", tau=0.005,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH, seed=24261206,
        custom_splits=[(tr_idx, te_idx)],
    )
    _print_stage_b_summary("P2B_ACMG_Prospective_Post202507", stage_b_out["p2b_acmg_temporal_post202507"])

    with open(os.path.join(CKPT_DIR, "stage_b_results.json"), "w", encoding="utf-8") as f:
        json.dump(stage_b_out, f, indent=2)

    print(f"\n=== ALL STAGE-A & STAGE-B BENCHMARKS COMPLETE in {time.perf_counter()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
