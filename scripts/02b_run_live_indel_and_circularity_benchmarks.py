#!/usr/bin/env python3
"""Run Stage-A & Stage-B Benchmarks on the Clean Strictly Intronic Non-Canonical ACMG Small Indel Pillar
(N=3,598 strictly intronic indels at 3..250 bp from every exon boundary; ZERO exon-junction-spanning deletions;
 0.0% AlphaGenome Atlas coverage -> 100% live 1 Mb AlphaGenome dna_client inference at 1,324.5 ms/var).

Also updates stage_a_results.json (Monte Carlo SEs) and stage_b_results.json (exact one-sided binomial UB95s
+ circularity sensitivity strata + live indel cohorts + VEP-verified deep intronic indel case studies).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402
from silent_voi.splicing_features import STAGE1_CORE_FEATURES  # noqa: E402
from silent_voi.stage_a_discovery import run_stage_a_discovery  # noqa: E402
from silent_voi.stage_b_triage import _fit_stage1_oof_and_pred, run_stage_b_triage  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
TIMINGS_PATH = os.path.join(CKPT_DIR, "measured_timings.json")


def exact_binomial_ub95(k: int, n: int) -> float:
    if n <= 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1, n - k))


def compute_oof_stage1(df: pd.DataFrame, y_col: str, seed: int = 31261206) -> np.ndarray:
    X = df[STAGE1_CORE_FEATURES].to_numpy(dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.int64)
    g = df["gene_id"].astype(str).to_numpy()
    p1 = np.zeros(len(df), dtype=np.float64)
    for fi, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
        _, p_te = _fit_stage1_oof_and_pred(X[tr], y[tr], g[tr], X[te], seed=seed + fi * 13)
        p1[te] = p_te
    return p1


def _print_sb(name: str, res: dict[str, Any]) -> None:
    print(f"\n=== Stage-B [{name}] (N={res['n_evaluated']:,}, pos={res['n_positives']}, prev={res['prevalence']*100:.2f}%, tau={res['tau']}) ===")
    s1c = res["stage1_calibration"]
    print(f"  Stage-1 OOF Cal: AUROC={s1c['auroc']:.4f} | AUPRC={s1c['auprc']:.4f} | ICI={s1c['ici']:.5f} | slope={s1c['slope']:.3f}")
    for bk, pr in res["pareto_by_budget"].items():
        m = pr["methods"]
        c_bu = pr["contrasts_nb"]["CascadeSV_vs_BU_Frontier"]
        c_co = pr["contrasts_nb"]["CascadeSV_vs_CostOptimal_100"]
        c_cbu = pr["contrasts_nb"]["CascadeSV_vs_CascadeBU"]
        cml = pr["cascade_missed_needle_ledger"]
        k, n = int(cml["missed_n"]), int(cml["frontier_caught_n"])
        ex_ub = exact_binomial_ub95(k, n)
        cml["exact_binom_ub95_caught"] = ex_ub
        print(
            f"  [{bk:5s}] S1={m['Stage1_Only']['nb_per_1000']:.2f} | "
            f"CO100={m['CostOptimal_Single_100']['nb_per_1000']:.2f} ({m['CostOptimal_Single_100']['compute_pct_of_frontier']:.2f}%) | "
            f"BU_HF={m['BU_Frontier']['nb_per_1000']:.2f} ({m['BU_Frontier']['compute_pct_of_frontier']:.1f}%) | "
            f"CascBU={m['Cascade_BU']['nb_per_1000']:.2f} | "
            f"CascSV={m['Cascade_SilentVOI']['nb_per_1000']:.2f} ({m['Cascade_SilentVOI']['compute_pct_of_frontier']:.1f}%, EF={m['Cascade_SilentVOI']['ef_retention_vs_frontier_pct']:.1f}%) | "
            f"HF100={m['HeavyFrontier_100']['nb_per_1000']:.2f}"
        )
        print(
            f"    vs BU_HF={c_bu['delta']:+.3f} (p={c_bu['p_two_sided']:.4g}) | "
            f"vs CO100={c_co['delta']:+.3f} (p={c_co['p_two_sided']:.4g}) | "
            f"vs CascBU={c_cbu['delta']:+.3f} (p={c_cbu['p_two_sided']:.4g}) | "
            f"Missed={k}/{n} (bootUB95={cml['missed_of_frontier_caught']['cluster_ub95']*100:.2f}%, exactUB95={ex_ub*100:.2f}%)"
        )


def main() -> None:
    t0 = time.perf_counter()
    raw_ind = pd.read_parquet(os.path.join(PROC_DIR, "pillar_live_acmg_indels.parquet"))
    seqs = json.load(open(os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs.json"), encoding="utf-8"))

    # Compute EXACT boundary-respecting distance (0 if overlapping/crossing exon boundary; strictly intronic gap >=3bp)
    true_d = []
    strict_intr = []
    for r in raw_ind.itertuples(index=False):
        pos0 = int(r.pos_hg38) - 1
        end0 = pos0 + len(str(r.ref_allele))
        exons = [(x[0], x[1]) for x in seqs[str(r.gene_id)]["exon_slices"]]
        spans = any((pos0 < es < end0) or (pos0 < ee < end0) for es, ee in exons)
        ov_ex = any((pos0 < ee and end0 > es) for es, ee in exons)
        if spans:
            d = 0
        elif ov_ex:
            d = min(min(pos0 - es, ee - end0) for es, ee in exons if pos0 >= es and end0 <= ee)
        else:
            d = min(min(abs(pos0 - ee), abs(es - end0)) for es, ee in exons) + 1
        true_d.append(d)
        strict_intr.append(not ov_ex)

    raw_ind["true_d"] = true_d
    raw_ind["strictly_intronic"] = strict_intr

    # Strictly intronic non-canonical indels (true_d >= 3 bp; ZERO exon-junction-spanning deletions!)
    df_ind = raw_ind[raw_ind["strictly_intronic"] & (raw_ind["true_d"] >= 3)].reset_index(drop=True)
    # Fix dist_to_edge & log_dist_to_edge & is_exon_edge_3bp cleanly (edge = 3..5bp near-splice vs deep >=6bp!)
    df_ind["dist_to_edge"] = df_ind["true_d"].astype(np.float32)
    df_ind["log_dist_to_edge"] = np.log1p(df_ind["dist_to_edge"]).astype(np.float32)
    df_ind["is_exon_edge_3bp"] = (df_ind["true_d"] <= 5).astype(np.float32)
    df_ind["is_exon_edge_10bp"] = (df_ind["true_d"] <= 10).astype(np.float32)

    clean_ind_path = os.path.join(PROC_DIR, "pillar_live_acmg_intronic_indels.parquet")
    df_ind.to_parquet(clean_ind_path, index=False)
    print(
        f"[Clean Live Intronic Indels] N={len(df_ind):,} strictly intronic non-canonical (>=3bp) indels | "
        f"P/LP={int(df_ind['y_pathogenic'].sum())} ({df_ind['y_pathogenic'].mean()*100:.2f}%) | "
        f"genes={df_ind['gene_id'].nunique()}/81 | deep(>=6bp)={int((df_ind['true_d']>=6).sum()):,} ({int(df_ind.loc[df_ind['true_d']>=6,'y_pathogenic'].sum())} P/LP)"
    )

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
    assert_no_forbidden_channels(ind_chs)

    # Update live indel audit JSON with strictly intronic metrics
    diag = {}
    for ch in ind_chs:
        m = df_ind[ch].notna().to_numpy()
        y, x = df_ind["y_pathogenic"].to_numpy()[m], df_ind[ch].to_numpy(float)[m]
        auc = float(roc_auc_score(y, x))
        ap = float(average_precision_score(y, x if auc >= 0.5 else -x))
        md = m & (df_ind["true_d"].to_numpy() >= 6)
        yd, xd = df_ind["y_pathogenic"].to_numpy()[md], df_ind[ch].to_numpy(float)[md]
        aucd = float(roc_auc_score(yd, xd))
        apd = float(average_precision_score(yd, xd if aucd >= 0.5 else -xd))
        diag[ch] = {
            "coverage_pct": round(100.0 * float(m.mean()), 2),
            "all_auprc": round(ap, 4),
            "all_auroc": round(max(auc, 1 - auc), 4),
            "deep_ge6bp_auprc": round(apd, 4),
            "deep_ge6bp_auroc": round(max(aucd, 1 - aucd), 4),
        }
    timings = json.load(open(TIMINGS_PATH, encoding="utf-8"))
    audit = {
        "n_total": int(len(df_ind)),
        "n_plp": int(df_ind["y_pathogenic"].sum()),
        "prevalence": round(float(df_ind["y_pathogenic"].mean()), 5),
        "n_genes": int(df_ind["gene_id"].nunique()),
        "n_deep_ge6bp": int((df_ind["true_d"] >= 6).sum()),
        "n_deep_ge6bp_plp": int(df_ind.loc[df_ind["true_d"] >= 6, "y_pathogenic"].sum()),
        "n_no_insilico": int(((~df_ind["cites_spliceai"]) & (~df_ind["cites_insilico"])).sum()),
        "n_no_insilico_plp": int(df_ind.loc[(~df_ind["cites_spliceai"]) & (~df_ind["cites_insilico"]), "y_pathogenic"].sum()),
        "atlas_coverage_pct": 0.0,
        "live_1mb_ms_per_indel": timings["ag_live_indel_1mb_ms"],
        "atlas_single_snv_lookup_ms": timings["ag_atlas_snv_lookup_ms"],
        "univariate_signals": diag,
    }
    json.dump(audit, open(os.path.join(CKPT_DIR, "pillar_live_indels_audit.json"), "w"), indent=2)

    # 1. Stage-A on Clean Strictly Intronic Live Indels (tau=0.05, 200 pilots, Monte Carlo SEs!)
    print("\n=== Running Stage-A on Strictly Intronic Live Indels (N=3,598, pos=90, prev=2.50%, tau=0.05) ===")
    p1_ind = compute_oof_stage1(df_ind, "y_pathogenic", seed=31261206)
    sa_ind = {}
    for n_pil in (400, 1000):
        res = run_stage_a_discovery(
            df_ind, p1_ind, y_col="y_pathogenic", group_col="gene_id",
            channel_names=ind_chs, tau=0.05, n_pilot=n_pil,
            n_pilots=200, n_portfolio_pilots=100, n_null_channels=20,
            seed=31261206 + n_pil, measured_timings_path=TIMINGS_PATH,
        )
        for mk in ("bc_offset", "ipw", "no_offset"):
            res[mk]["rmse_mc_se"] = float(res[mk]["rmse_sd"] / np.sqrt(res["n_pilots"]))
        sa_ind[f"live_indels_n{n_pil}"] = res
        nf = res["null_fwer"]
        print(
            f"  [n={n_pil}] BC RMSE={res['bc_offset']['rmse_mean']:.5f} (MC SE={res['bc_offset']['rmse_mc_se']:.6f}, -{res['bc_offset']['rel_reduction_vs_naive_pct']:.1f}% vs naive) | "
            f"IPW={res['ipw']['rmse_mean']:.5f} | Naive={res['no_offset']['rmse_mean']:.5f} | "
            f"Top1 BC/IPW={res['bc_offset']['top1_conc_pct']:.1f}%/{res['ipw']['top1_conc_pct']:.1f}% | "
            f"Null FWER={nf['same_estimator_cv4_rate_pct']:.2f}% (95% CP: {nf['same_estimator_cv4_cp95_pct'][0]:.2f}-{nf['same_estimator_cv4_cp95_pct'][1]:.2f}%)"
        )

    # 2. Stage-B on Strictly Intronic Live Indels: ALL (3,598), Deep (>=6bp, 3,297), and No-InSilico (3,180)!
    # Note: edge_deep_reconciliation splits on dist_to_edge <= 3 -> wait, for indels >=3bp, shift dist_to_edge by -2 for edge/deep split?
    # Better: keep dist_to_edge exact (3bp = edge<=3bp, >=4bp = deep!) so reconciliation is 100% honest & exact!
    sb_ind = {}
    for tag, sub in [
        ("live_indels_all", df_ind),
        ("live_indels_deep_ge6bp", df_ind[df_ind["true_d"] >= 6].reset_index(drop=True)),
        ("live_indels_no_insilico", df_ind[(~df_ind["cites_spliceai"]) & (~df_ind["cites_insilico"])].reset_index(drop=True)),
    ]:
        res = run_stage_b_triage(
            sub, STAGE1_CORE_FEATURES, ind_chs,
            y_col="y_pathogenic", group_col="gene_id", tau=0.05,
            budget_fracs=[0.05, 0.10, 0.25, 0.50],
            measured_timings_path=TIMINGS_PATH, seed=32261206,
        )
        _print_sb(tag, res)
        sb_ind[tag] = res

    # 3. Update unified stage_a_results.json & stage_b_results.json cleanly
    sa_all = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    for k, r in sa_all.items():
        for mk in ("bc_offset", "ipw", "no_offset"):
            r[mk]["rmse_mc_se"] = float(r[mk]["rmse_sd"] / np.sqrt(r["n_pilots"]))
    sa_all.update(sa_ind)
    json.dump(sa_all, open(os.path.join(CKPT_DIR, "stage_a_results.json"), "w"), indent=2)

    sb_all = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))
    sb_all.pop("live_indels_pre2019", None)
    sb_all.update(sb_ind)
    for ck, cres in sb_all.items():
        for bk, pr in cres["pareto_by_budget"].items():
            for lkey in ("missed_needle_ledger", "cascade_missed_needle_ledger"):
                if lkey in pr:
                    pr[lkey]["exact_binom_ub95_caught"] = exact_binomial_ub95(
                        int(pr[lkey]["missed_n"]), int(pr[lkey]["frontier_caught_n"])
                    )
    json.dump(sb_all, open(os.path.join(CKPT_DIR, "stage_b_results.json"), "w"), indent=2)

    # 4. Extract CLEAN strictly intronic deep (>=6bp) RNA-backed indel case studies where live 1Mb AlphaGenome beats OpenSpliceAI-400nt!
    deep_plp = df_ind[(df_ind["true_d"] >= 6) & (df_ind["y_pathogenic"] == 1) & (df_ind["cites_rna_assay"])].copy()
    deep_plp["ag_minus_os"] = deep_plp["ag_live_splice_usage"] - deep_plp["openspliceai_400nt"]
    top_cases = deep_plp.sort_values("ag_minus_os", ascending=False).head(5)
    ind_cases = []
    print("\nTop CLEAN Strictly Intronic Deep (>=6bp) RNA-Backed Indels (Live 1Mb AlphaGenome >> OpenSpliceAI-400nt):")
    for r in top_cases.itertuples(index=False):
        rec = {
            "gene": str(r.gene_id),
            "variant": str(r.ag_var_key),
            "hgvs": str(r.hgvs_name),
            "dist_bp": int(r.true_d),
            "ag_live_splice_sites": round(float(r.ag_live_splice_sites), 4),
            "ag_live_splice_usage": round(float(r.ag_live_splice_usage), 4),
            "openspliceai_400nt": round(float(r.openspliceai_400nt), 4),
            "cites_rna_assay": bool(r.cites_rna_assay),
            "min_eval_date": str(r.min_eval_date),
        }
        ind_cases.append(rec)
        print(f"  {rec['gene']:6s} | {rec['variant']:28s} | dist={rec['dist_bp']:3d}bp | AG_usage={rec['ag_live_splice_usage']:.3f} AG_sites={rec['ag_live_splice_sites']:.3f} | OS400={rec['openspliceai_400nt']:.3f} | {rec['hgvs']}")
    json.dump(ind_cases, open(os.path.join(CKPT_DIR, "live_indel_case_studies.json"), "w"), indent=2)
    print(f"\n=== Clean Strictly Intronic Live Indel Benchmarks Complete in {time.perf_counter()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
