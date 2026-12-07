#!/usr/bin/env python3
"""Run Stage-A & Stage-B on v1.2.0 editorial strata:
1. live_indels_gnomad_absent (N=1,883, 87 P/LP, 4.62%, tau=0.05) — F12 catalogue-absent indels
2. live_indels_no_ba1_bs1    (N=3,518, 90 P/LP, 2.56%, tau=0.05) — F18 excluding BA1/BS1
3. p3_strict_unrereviewed_pre2019 (LastEvaluated < 2019-01-01, N=2,784, 13 P/LP, tau=0.005) — F14
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path("/Volumes/WS4TB/silent_voi")
sys.path.insert(0, str(ROOT / "src"))

import silent_voi  # noqa: E402, F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from silent_voi.splicing_features import STAGE1_CORE_FEATURES  # noqa: E402
from silent_voi.stage_a_discovery import run_stage_a_discovery  # noqa: E402
from silent_voi.stage_b_triage import _fit_stage1_oof_and_pred, run_stage_b_triage  # noqa: E402

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "results" / "checkpoints"
TIMINGS_PATH = str(CKPT_DIR / "measured_timings.json")


def _compute_oof_stage1(df: pd.DataFrame, y_col: str, seed: int = 42) -> np.ndarray:
    y = df[y_col].to_numpy(int)
    groups = df["gene_id"].to_numpy()
    X1 = df[STAGE1_CORE_FEATURES].to_numpy(float)
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(df), dtype=float)
    for fi, (tr, te) in enumerate(gkf.split(X1, y, groups)):
        _, oof[te] = _fit_stage1_oof_and_pred(X1[tr], y[tr], groups[tr], X1[te], seed=seed + fi)
    return oof


def _add_exact_ub95(res: dict) -> None:
    for pr in res["pareto_by_budget"].values():
        for lkey in ("missed_needle_ledger", "cascade_missed_needle_ledger"):
            for subk in ("missed_of_skipped", "missed_of_frontier_caught"):
                d = pr[lkey][subk]
                k, n = float(d["num"]), float(d["den"])
                d["exact_ub95"] = 0.0 if n <= 0 else (1.0 if k >= n else float(beta_dist.ppf(0.95, k + 1.0, n - k)))


def _print_sb(tag: str, res: dict, n_tot: int, n_pos: int) -> None:
    print(f"\n=== Stage-B [{tag}] (N={n_tot:,}, pos={n_pos}, prev={100.0*n_pos/max(n_tot,1):.2f}%, tau={res['tau']}) ===")
    for bk, pr in res["pareto_by_budget"].items():
        m = pr["methods"]
        c_bu = pr["contrasts_nb"]["CascadeSV_vs_BU_Frontier"]
        c_co = pr["contrasts_nb"]["CascadeSV_vs_CostOptimal_100"]
        c_cb = pr["contrasts_nb"].get("CascadeSV_vs_CascadeBU", {"delta": 0.0, "p_two_sided": 1.0})
        cml = pr["cascade_missed_needle_ledger"]
        fc = cml["missed_of_frontier_caught"]
        print(
            f"  [{bk:5s}] S1={m['Stage1_Only']['nb_per_1000']:.2f} | CO100={m['CostOptimal_Single_100']['nb_per_1000']:.2f} | "
            f"BU_HF={m['BU_Frontier']['nb_per_1000']:.2f} | CascBU={m['Cascade_BU']['nb_per_1000']:.2f} | "
            f"CascSV={m['Cascade_SilentVOI']['nb_per_1000']:.2f} ({m['Cascade_SilentVOI']['compute_pct_of_frontier']:.1f}%, "
            f"EF={m['Cascade_SilentVOI']['ef_retention_vs_frontier_pct']:.1f}%) | HF100={m['HeavyFrontier_100']['nb_per_1000']:.2f}"
        )
        print(
            f"    vs BU_HF={c_bu['delta']:+.3f} (p={c_bu['p_two_sided']:.4g}) | "
            f"vs CO100={c_co['delta']:+.3f} (p={c_co['p_two_sided']:.4g}) | "
            f"vs CascBU={c_cb['delta']:+.3f} (p={c_cb['p_two_sided']:.4g}) | "
            f"Missed={cml['missed_n']}/{cml['frontier_caught_n']} (exactUB95={fc['exact_ub95']*100:.2f}%, bootUB95={fc['cluster_ub95']*100:.2f}%)"
        )


def main() -> None:
    t0 = time.perf_counter()
    ind = pd.read_parquet(PROC_DIR / "pillar_live_acmg_intronic_indels.parquet")
    p3 = pd.read_parquet(PROC_DIR / "pillar2_acmg_clinvar_synonymous.parquet")

    ind_chs = [
        "vienna_abs_dmfe",
        "vienna_signed_dmfe",
        "vienna_bp_diff",
        "openspliceai_80nt",
        "openspliceai_400nt",
        "ag_merged_splicing",
        "ag_live_splice_sites",
        "ag_live_splice_usage",
        "ag_live_splice_junctions",
        "ag_live_rna_seq",
    ]
    p3_chs = [
        "phastcons_470",
        "cactus_241",
        "vienna_abs_dmfe",
        "vienna_signed_dmfe",
        "vienna_bp_diff",
        "openspliceai_80nt",
        "openspliceai_400nt",
        "codonfm_80m",
        "ag_merged_splicing",
        "ag_splice_donor",
        "ag_splice_acceptor",
        "ag_rna_seq",
        "ag_polyadenylation",
        "ag_cage",
        "ag_procap",
        "ag_atac",
        "ag_dnase",
        "ag_chip_tf",
        "ag_chip_histone",
        "ag_contact_maps",
    ]

    sa = json.loads((CKPT_DIR / "stage_a_results.json").read_text())
    sb = json.loads((CKPT_DIR / "stage_b_results.json").read_text())

    # 1. Stage-A & Stage-B on gnomAD-absent private indels (F12)
    ind_priv = ind[~ind["in_gnomad_any"].fillna(False)].copy().reset_index(drop=True)
    print(f"Running Stage-A on live_indels_gnomad_absent (N={len(ind_priv)}, pos={int(ind_priv['y_pathogenic'].sum())})...")
    p1_priv = _compute_oof_stage1(ind_priv, "y_pathogenic", seed=31261207)
    sa_priv = run_stage_a_discovery(
        ind_priv,
        p1_priv,
        y_col="y_pathogenic",
        group_col="gene_id",
        channel_names=ind_chs,
        tau=0.05,
        n_pilot=400,
        n_pilots=200,
        n_portfolio_pilots=100,
        n_null_channels=20,
        seed=31261207,
        measured_timings_path=TIMINGS_PATH,
    )
    for mk in ("bc_offset", "ipw", "no_offset"):
        sa_priv[mk]["rmse_mc_se"] = float(sa_priv[mk]["rmse_sd"] / np.sqrt(sa_priv["n_pilots"]))
    sa["live_indels_gnomad_absent_n400"] = sa_priv
    nf = sa_priv["null_fwer"]
    print(
        f"  [gnomad_absent n=400] BC RMSE={sa_priv['bc_offset']['rmse_mean']*1e4:.2f} (±{sa_priv['bc_offset']['rmse_mc_se']*1e4:.2f}) | "
        f"IPW={sa_priv['ipw']['rmse_mean']*1e4:.2f} | Naive={sa_priv['no_offset']['rmse_mean']*1e4:.2f} "
        f"(-{sa_priv['bc_offset']['rel_reduction_vs_naive_pct']:.1f}%) | "
        f"Top1 BC/IPW={sa_priv['bc_offset']['top1_conc_pct']:.1f}/{sa_priv['ipw']['top1_conc_pct']:.1f}% | "
        f"Null FWER={nf['same_estimator_cv4_rate_pct']:.2f}% {nf['same_estimator_cv4_cp95_pct']}"
    )

    res_priv = run_stage_b_triage(
        ind_priv,
        STAGE1_CORE_FEATURES,
        ind_chs,
        y_col="y_pathogenic",
        group_col="gene_id",
        tau=0.05,
        budget_fracs=[0.05, 0.10, 0.25, 0.50],
        measured_timings_path=TIMINGS_PATH,
        seed=32261207,
    )
    _add_exact_ub95(res_priv)
    sb["live_indels_gnomad_absent"] = res_priv
    _print_sb("live_indels_gnomad_absent", res_priv, len(ind_priv), int(ind_priv["y_pathogenic"].sum()))

    # 2. Stage-B on No-BA1/BS1 indels (F18)
    ind_noba1 = ind[~ind["cites_ba1_bs1"].fillna(False)].copy().reset_index(drop=True)
    res_noba1 = run_stage_b_triage(
        ind_noba1,
        STAGE1_CORE_FEATURES,
        ind_chs,
        y_col="y_pathogenic",
        group_col="gene_id",
        tau=0.05,
        budget_fracs=[0.10, 0.25],
        measured_timings_path=TIMINGS_PATH,
        seed=32261208,
    )
    _add_exact_ub95(res_noba1)
    sb["live_indels_no_ba1_bs1"] = res_noba1
    _print_sb("live_indels_no_ba1_bs1", res_noba1, len(ind_noba1), int(ind_noba1["y_pathogenic"].sum()))

    # 3. Stage-B on strictly un-rereviewed Pre-2019 (LastEvaluated < 2019-01-01, F14)
    valid_le = p3["last_evaluated"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")
    p3_pre19 = p3[valid_le & (p3["last_evaluated"].astype(str) < "2019-01-01")].copy().reset_index(drop=True)
    res_pre19 = run_stage_b_triage(
        p3_pre19,
        STAGE1_CORE_FEATURES,
        p3_chs,
        y_col="y_pathogenic",
        group_col="gene_id",
        tau=0.005,
        budget_fracs=[0.05, 0.10, 0.25],
        measured_timings_path=TIMINGS_PATH,
        seed=32261209,
    )
    _add_exact_ub95(res_pre19)
    sb["p3_strict_unrereviewed_pre2019"] = res_pre19
    _print_sb("p3_strict_unrereviewed_pre2019", res_pre19, len(p3_pre19), int(p3_pre19["y_pathogenic"].sum()))

    (CKPT_DIR / "stage_a_results.json").write_text(json.dumps(sa, indent=2))
    (CKPT_DIR / "stage_b_results.json").write_text(json.dumps(sb, indent=2))
    print(f"\n=== Completed v1.2.0 strata benchmarks in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
