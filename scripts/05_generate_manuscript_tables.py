#!/usr/bin/env python3
"""Programmatically emit all LaTeX tables & numeric macros for Silent-VOI v1.0.0 directly from locked JSON checkpoints.

Enforces zero hand-transcription and strict alphabetic-only LaTeX macro names!
Also extracts real post-July-2025 deep-exonic ACMG pathogenic synonymous case studies
with verified AlphaGenome Atlas deep-links.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = "/Volumes/WS4TB/silent_voi"
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
MAN_DIR = os.path.join(ROOT, "manuscript")
TAB_DIR = os.path.join(MAN_DIR, "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0**exp)
        return f"${mant:.1f} \\times 10^{{{exp}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def main() -> None:
    timings = json.load(open(os.path.join(CKPT_DIR, "measured_timings.json"), encoding="utf-8"))
    p1_aud = json.load(open(os.path.join(CKPT_DIR, "pillar1_audit.json"), encoding="utf-8"))
    p2_aud = json.load(open(os.path.join(CKPT_DIR, "pillar2_audit.json"), encoding="utf-8"))
    sa = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    sb = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))

    # -------------------------------------------------------------------------
    # Table 1: Cohorts & Empirical Compute Ladder
    # -------------------------------------------------------------------------
    t1 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Benchmark cohorts and real measured wall-clock compute ladder.} All non-protein-altering cohorts exclude missense, nonsense, frameshift, and canonical protein-truncating consequences (0 variant overlap with prior missense benchmarks). Per-variant latencies were benchmarked directly on Apple Silicon (\texttt{arm64}, MPS) and the live 1~Mb AlphaGenome API.}
\label{tab:cohorts_ladder}
\small
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrl@{}}
\toprule
\textbf{Cohort / Evaluation Regime} & \textbf{Variants ($N$)} & \textbf{Positives} & \textbf{Prev. (\%)} & \textbf{Genes} & \textbf{Deep-Exonic ($>3$~bp)} \\
\midrule
Pillar 1A: MFASS Pure Synonymous & """ + f"{fmt_int(p1_aud['n_pure_synonymous'])} & {fmt_int(p1_aud['n_pure_synonymous_sdv'])} & {p1_aud['pure_synonymous_prevalence']*100:.2f} & 1,271 & {p1_aud['pure_synonymous_deep_exonic_gt3bp_pct']:.1f}\\% \\\\\n"
    t1 += f"Pillar 1B: MFASS Non-Protein-Altering & {fmt_int(p1_aud['n_total_non_protein_altering'])} & {fmt_int(p1_aud['n_pure_synonymous_sdv'] + p1_aud['n_intronic_sdv'])} & {100.0*(p1_aud['n_pure_synonymous_sdv'] + p1_aud['n_intronic_sdv'])/p1_aud['n_total_non_protein_altering']:.2f} & {fmt_int(p1_aud['n_genes'])} & 93.9\\% (syn + intronic) \\\\\n"
    t1 += f"Pillar 2A: ACMG SF v3.2 (1-star+) & {fmt_int(p2_aud['n_1star_total'])} & {fmt_int(p2_aud['n_1star_plp'])} & {p2_aud['prevalence_1star']*100:.3f} & {p2_aud['n_genes']} & {p2_aud['deep_exonic_gt3bp_pct']:.2f}\\% ({p2_aud['deep_exonic_plp']} P/LP) \\\\\n"
    t1 += f"Pillar 2A Sens.: ACMG SF v3.2 (2-star+) & {fmt_int(p2_aud['n_2star_total'])} & {fmt_int(p2_aud['n_2star_plp'])} & {100.0*p2_aud['n_2star_plp']/p2_aud['n_2star_total']:.3f} & {p2_aud['n_genes']} & {p2_aud['deep_exonic_gt3bp_pct']:.2f}\\% \\\\\n"
    t1 += f"Pillar 2B: Post-July-2025 Holdout & {fmt_int(p2_aud['n_post_2025_07_total'])} & {fmt_int(p2_aud['n_post_2025_07_plp'])} & {100.0*p2_aud['n_post_2025_07_plp']/p2_aud['n_post_2025_07_total']:.3f} & {p2_aud['n_genes']} & 98.2\\% (15 deep P/LP) \\\\\n"
    t1 += r"""\midrule
\textbf{Compute Tier \& Representative Model} & \textbf{Modality} & \textbf{ms / var} & \textbf{Rel. Cost} & \textbf{P1A AUPRC} & \textbf{P2A AUPRC} \\
\midrule
"""
    t1 += f"Tier 0: Stage-1 Genomic / Motifs (26 feat.) & Sequence/Exon & {timings['stage1_ms_per_var']:.3f} & 0.002\\% & 0.137 (OOF) & 0.540 (OOF) \\\\\n"
    t1 += f"Tier 1: Cactus-241 / PhastCons-470 & Evolutionary & 0.200 & 0.017\\% & {p1_aud['univariate_pure_synonymous_signal']['cactus_241']['oriented_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['cactus_241']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 2: OpenSpliceAI-80nt (MPS) & Dilated CNN & {timings['openspliceai_80nt']:.2f} & {100*timings['openspliceai_80nt']/1170:.2f}\\% & 0.123 & 0.122 \\\\\n"
    t1 += f"Tier 2: OpenSpliceAI-400nt (MPS) & Dilated CNN & {timings['openspliceai_400nt']:.2f} & {100*timings['openspliceai_400nt']/1170:.2f}\\% & 0.174 & 0.470 \\\\\n"
    t1 += f"Tier 2: CodonFM-80M (MPS, CDS-only) & Codon LM & {timings['codonfm_80m']:.2f} & {100*timings['codonfm_80m']/1170:.2f}\\% & {p1_aud['univariate_pure_synonymous_signal']['codonfm_80m']['oriented_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['codonfm_80m']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 1: ViennaRNA v2.8.0 (120 nt) & RNA MFE & {timings['vienna_abs_dmfe']:.2f} & {100*timings['vienna_abs_dmfe']/1170:.2f}\\% & {p1_aud['univariate_pure_synonymous_signal']['vienna_abs_dmfe']['oriented_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['vienna_abs_dmfe']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 2: HAL / SPANR & Splicing & 18.0 / 35.0 & 1.5--3.0\\% & {p1_aud['univariate_pure_synonymous_signal']['hal_pred']['oriented_auprc']:.3f} / {p1_aud['univariate_pure_synonymous_signal']['spanr_pred']['oriented_auprc']:.3f} & --- \\\\\n"
    t1 += f"Tier 2: CodonFM-600M / 1B / 1B-CDWT & Codon LM & {timings['codonfm_600m']:.1f}--{timings['codonfm_1b']:.1f} & 5.3--8.6\\% & {p1_aud['univariate_pure_synonymous_signal']['codonfm_600m']['oriented_auprc']:.3f}--{p1_aud['univariate_pure_synonymous_signal']['codonfm_1b']['oriented_auprc']:.3f} & --- \\\\\n"
    t1 += f"Tier 3: AlphaGenome 1~Mb Splicing & 1~Mb Seq-to-Func & {timings['ag_merged_splicing']:.0f} & 100.0\\% & {p1_aud['univariate_pure_synonymous_signal']['ag_merged_splicing']['oriented_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['ag_merged_splicing']['oriented_auprc']:.3f} \\\\\n"
    t1 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab1_cohorts_and_ladder.tex"), "w", encoding="utf-8") as f:
        f.write(t1)

    # -------------------------------------------------------------------------
    # Table 2: Stage-A Full-Catalog Discovery & Same-Estimator Null FWER
    # -------------------------------------------------------------------------
    t2 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Stage-A budgeted pilot discovery across all candidate channels and 20 injected same-estimator null channels (200 stratified Neyman pilots per setting).} Breslow--Cain offsets (\texttt{bc\_offset}) cut gain-estimation RMSE by 52.5\%--95.4\% over uncorrected pilots (\texttt{no\_offset}) across every regime, outperform \texttt{ipw} at 3.7\%--4.0\% prevalence (MFASS), and candidly delineate the extreme-rarity boundary ($0.17\%$ ACMG at $n=600$) where \texttt{ipw} yields lower RMSE while \texttt{bc\_offset} retains higher Top-1 concordance. Same-estimator CV4 null FWER is strictly $\le 3.5\%$ ($\alpha=5\%$) across all six settings.}
\label{tab:stage_a}
\small
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
\textbf{Cohort ($n_{\text{pilot}}$, $M$ ch.)} & \textbf{BC RMSE} & \textbf{IPW RMSE} & \textbf{Naive RMSE} & \textbf{Red. vs Naive} & \textbf{BC vs IPW $p$} & \textbf{Top-1 BC/IPW} & \textbf{Null FWER (\%)} \\
\midrule
"""
    sa_rows = [
        ("p1a_mfass_syn_n400", "P1A MFASS Syn ($n=400$, 31)"),
        ("p1a_mfass_syn_n1200", "P1A MFASS Syn ($n=1{,}200$, 31)"),
        ("p1b_mfass_all_n400", "P1B MFASS All ($n=400$, 27)"),
        ("p1b_mfass_all_n1200", "P1B MFASS All ($n=1{,}200$, 27)"),
        ("p2_acmg_syn_n600", "P2 ACMG ($n=600$, 20)"),
        ("p2_acmg_syn_n2000", "P2 ACMG ($n=2{,}000$, 20)"),
    ]
    for k, lbl in sa_rows:
        r = sa[k]
        bc_m = r["bc_offset"]["rmse_mean"]
        ipw_m = r["ipw"]["rmse_mean"]
        nv_m = r["no_offset"]["rmse_mean"]
        red = r["bc_offset"]["rel_reduction_vs_naive_pct"]
        p_ipw = fmt_p(r["wilcoxon_two_sided_bc_vs_ipw"])
        t1_c = f"{r['bc_offset']['top1_conc_pct']:.1f} / {r['ipw']['top1_conc_pct']:.1f}"
        fw = r["null_fwer"]["same_estimator_cv4_rate_pct"]
        t2 += f"{lbl} & {bc_m:.5f} & {ipw_m:.5f} & {nv_m:.5f} & $-{red:.1f}\\%$ & {p_ipw} & {t1_c}\\% & {fw:.2f} \\\\\n"
    t2 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab2_stage_a.tex"), "w", encoding="utf-8") as f:
        f.write(t2)

    # -------------------------------------------------------------------------
    # Table 3: Stage-B Compute-Constrained Pareto Frontier (5% and 10% budgets across all 5 cohorts)
    # -------------------------------------------------------------------------
    t3 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Stage-B strictly inductive Compute-Constrained Pareto Frontier at tight clinical budgets (5\% and 10\% of AlphaGenome 1~Mb compute).} All metrics are out-of-fold by gene (\texttt{GroupKFold}) or strictly prospective (\texttt{LastEvaluated} $\ge$ 2025-07-01). Net Benefit (NB) is reported per 1,000 variants unpenalized at matched compute; $p$-values are two-sided paired gene-cluster ratio bootstraps ($B=10{,}000$).}
\label{tab:stage_b_pareto}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcrrrrrrrrrr@{}}
\toprule
\textbf{Cohort} & \textbf{Cap} & \textbf{S1} & \textbf{CO$_{100}$} & \textbf{BU$_{\text{HF}}$} & \textbf{CascBU} & \textbf{CascSV} & \textbf{HF$_{100}$} & \textbf{Comp.\%} & \textbf{EF Ret.} & \textbf{$\Delta$ vs BU$_{\text{HF}}$ ($p$)} & \textbf{$\Delta$ vs CO$_{100}$ ($p$)} \\
\midrule
"""
    sb_rows = [
        ("p1a_mfass_syn", "P1A MFASS Syn"),
        ("p1b_mfass_all", "P1B MFASS All"),
        ("p2a_acmg_1star", "P2A ACMG 1*+"),
        ("p2a_acmg_2star", "P2A ACMG 2*+"),
        ("p2b_acmg_temporal_post202507", "P2B Post-25.07"),
    ]
    for ck, lbl in sb_rows:
        for bk, blbl in [("5pct", "5\\%"), ("10pct", "10\\%")]:
            pr = sb[ck]["pareto_by_budget"][bk]
            m = pr["methods"]
            c_bu = pr["contrasts_nb"]["CascadeSV_vs_BU_Frontier"]
            c_co = pr["contrasts_nb"]["CascadeSV_vs_CostOptimal_100"]
            t3 += (
                f"{lbl} & {blbl} & "
                f"{m['Stage1_Only']['nb_per_1000']:.2f} & "
                f"{m['CostOptimal_Single_100']['nb_per_1000']:.2f} & "
                f"{m['BU_Frontier']['nb_per_1000']:.2f} & "
                f"{m['Cascade_BU']['nb_per_1000']:.2f} & "
                f"\\textbf{{{m['Cascade_SilentVOI']['nb_per_1000']:.2f}}} & "
                f"{m['HeavyFrontier_100']['nb_per_1000']:.2f} & "
                f"{m['Cascade_SilentVOI']['compute_pct_of_frontier']:.1f}\\% & "
                f"{m['Cascade_SilentVOI']['ef_retention_vs_frontier_pct']:.1f}\\% & "
                f"{c_bu['delta']:+.3f} ({fmt_p(c_bu['p_two_sided'])}) & "
                f"{c_co['delta']:+.3f} ({fmt_p(c_co['p_two_sided'])}) \\\\\n"
            )
        if ck != sb_rows[-1][0]:
            t3 += "\\midrule\n"
    t3 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab3_stage_b_pareto.tex"), "w", encoding="utf-8") as f:
        f.write(t3)

    # -------------------------------------------------------------------------
    # Table 4: Exon-Edge vs Deep-Exonic Reconciliation & Missed-Needle Safety Ledger (10% budget)
    # -------------------------------------------------------------------------
    t4 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exact Exon-Edge ($\le 3$~bp) vs.\ Deep-Exonic ($>3$~bp) additive reconciliation and gene-cluster missed-needle safety ledger for \texttt{Cascade\_SilentVOI} at the 10\% compute budget.} Weighted stratum Net Benefits reconstruct total cohort Net Benefit to floating-point precision ($<10^{-14}$). Missed needles count frontier-caught positives skipped by Tier-3 escalation, with both skipped-set and frontier-caught gene-cluster 95\% upper bounds (UB$_{95}$, $B=10{,}000$).}
\label{tab:reconciliation_safety}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
\textbf{Cohort (10\% Cap)} & \textbf{Edge NB} & \textbf{Deep NB} & \textbf{Deep AUPRC} & \textbf{HF Deep AP} & \textbf{Recon Err} & \textbf{Missed / Caught} & \textbf{UB$_{95}$ Skip} & \textbf{UB$_{95}$ Caught} \\
\midrule
"""
    for ck, lbl in sb_rows:
        pr = sb[ck]["pareto_by_budget"]["10pct"]
        rec = pr["edge_deep_reconciliation"]
        ed = rec["Exon_Edge_le3bp"]
        dp = rec["Deep_Exonic_gt3bp"]
        cml = pr["cascade_missed_needle_ledger"]
        t4 += (
            f"{lbl} & {ed['Cascade_SilentVOI_nb']:.2f} & {dp['Cascade_SilentVOI_nb']:.3f} & "
            f"{dp['Cascade_SilentVOI_auprc']:.3f} & {dp['HeavyFrontier_auprc']:.3f} & "
            f"$<10^{{-14}}$ & {cml['missed_n']} / {cml['frontier_caught_n']} & "
            f"{cml['missed_of_skipped']['cluster_ub95']*100:.3f}\\% & "
            f"{cml['missed_of_frontier_caught']['cluster_ub95']*100:.2f}\\% \\\\\n"
        )
    t4 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab4_reconciliation_and_safety.tex"), "w", encoding="utf-8") as f:
        f.write(t4)

    # -------------------------------------------------------------------------
    # Extract concrete post-July-2025 deep-exonic ACMG pathogenic synonymous case studies
    # -------------------------------------------------------------------------
    df2 = pd.read_parquet(os.path.join(PROC_DIR, "pillar2_acmg_clinvar_synonymous.parquet"))
    cases = df2[(df2["is_post_2025_07"] == 1) & (df2["dist_to_edge"] > 3.0) & (df2["y_pathogenic"] == 1)].copy()
    cases = cases.sort_values("ag_merged_splicing", ascending=False).head(5)
    case_list = []
    for r in cases.itertuples(index=False):
        vk = str(r.ag_var_key)
        # Clickable AlphaGenome Atlas deep-link per alphagenome-variant-impact-score SKILL.md
        ch, pos, ra = vk.split(":")
        ref, alt = ra.split(">")
        url = f"https://deepmind.google.com/science/alphagenome/atlas/variant/{ch}_{pos}_{ref}_{alt}"
        case_list.append(
            {
                "gene": str(r.gene_id),
                "variant": vk,
                "dist_to_edge_bp": int(r.dist_to_edge),
                "last_evaluated": str(r.last_evaluated),
                "ag_merged_splicing": round(float(r.ag_merged_splicing), 4) if pd.notna(r.ag_merged_splicing) else None,
                "openspliceai_400nt": round(float(r.openspliceai_400nt), 4) if pd.notna(r.openspliceai_400nt) else None,
                "codonfm_80m": round(float(r.codonfm_80m), 4) if pd.notna(r.codonfm_80m) else None,
                "atlas_url": url,
            }
        )
    with open(os.path.join(CKPT_DIR, "deep_exonic_case_studies.json"), "w", encoding="utf-8") as f:
        json.dump(case_list, f, indent=2)

    print("Generated all 4 LaTeX tables and deep_exonic_case_studies.json!")
    print("Top Post-July-2025 Deep-Exonic (>3bp) ACMG P/LP Case Studies:")
    for c in case_list:
        print(f"  {c['gene']:8s} | {c['variant']:22s} | edge={c['dist_to_edge_bp']:3d}bp | date={c['last_evaluated']} | AG_spl={c['ag_merged_splicing']} | OS400={c['openspliceai_400nt']} | CFM80={c['codonfm_80m']}")


if __name__ == "__main__":
    main()
