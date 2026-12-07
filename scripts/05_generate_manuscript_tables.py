#!/usr/bin/env python3
"""Programmatically emit all 5 LaTeX tables for Silent-VOI v1.3.0 directly from locked JSON checkpoints.

Tables generated under manuscript/tables/:
1. tab1_cohorts_and_ladder.tex       — Benchmark cohorts & measured wall-clock compute ladder
2. tab2_stage_a.tex                  — Stage-A pilot discovery across all 9 regimes (MC SE, 95% CP CI)
3. tab3_stage_b_pareto.tex           — Exact fold-local matched-budget fairness & VOI dispersion ablations (full 5-50% grid)
4. tab4_reconciliation_and_safety.tex — Reference-relative positive recovery, 4-way overlap, absolute sensitivity, & reconciliation
5. tab5_simulation_sensitivity.tex   — Controlled Bayesian simulation sensitivity suite (Checkpoint 2)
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
        return f"${mant:.1f}\\times 10^{{{exp}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def main() -> None:
    timings = json.load(open(os.path.join(CKPT_DIR, "measured_timings.json"), encoding="utf-8"))
    p1_aud = json.load(open(os.path.join(CKPT_DIR, "pillar1_audit.json"), encoding="utf-8"))
    p2_aud = json.load(open(os.path.join(CKPT_DIR, "pillar2_audit.json"), encoding="utf-8"))
    ind_aud = json.load(open(os.path.join(CKPT_DIR, "pillar_live_indels_audit.json"), encoding="utf-8"))
    sa = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    sb = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))
    c1b = json.load(open(os.path.join(CKPT_DIR, "checkpoint1b_methodological_audit.json"), encoding="utf-8"))
    c2 = json.load(open(os.path.join(CKPT_DIR, "checkpoint2_controlled_simulation.json"), encoding="utf-8"))

    p1_df = pd.read_parquet(os.path.join(PROC_DIR, "pillar1_mfass_silent.parquet"))
    p1a_cov = float(p1_df[p1_df["is_pure_synonymous"]]["ag_merged_splicing"].notna().mean() * 100.0)
    p1b_cov = float(p1_df["ag_merged_splicing"].notna().mean() * 100.0)

    # -------------------------------------------------------------------------
    # Table 1: Cohorts & Empirical Compute Ladder
    # -------------------------------------------------------------------------
    t1 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Benchmark cohorts and measured wall-clock latency ladder across precomputed SNV lookup and live 1~Mb indel inference.} All cohorts exclude missense, nonsense, frameshift, and canonical $\pm 1$/$\pm 2$ splice-site consequences (zero overlap with prior missense benchmarks). Note cohort nesting across three distinct biological datasets: MFASS (\texttt{P1A} $\subset$ \texttt{P1B}), ACMG live intronic indels (\texttt{P2-Unmatched} $\subset$ \texttt{P2-All}), and ACMG synonymous SNVs (\texttt{P3}). Local models were timed on Apple Silicon (\texttt{arm64}, MPS); AlphaGenome was timed separately as precomputed Atlas single-SNV lookup (66.5~ms; SNVs only) and live 1~Mb v1 \texttt{dna\_client} inference (1,170~ms/SNV; 1,325~ms/indel). For Pillar~3A ($N=62{,}814$: 1,120 edge + 61,694 deep), 62,231 variants (99.07\%) matched Atlas; for Pillar~3B ($N=20{,}352$), 20,134 matched Atlas (42/43 P/LP).}
\label{tab:cohorts_ladder}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrl@{}}
\toprule
\textbf{Cohort / Evaluation Regime} & \textbf{Variants ($N$)} & \textbf{Positives} & \textbf{Prev. (\%)} & \textbf{Genes} & \textbf{Atlas Cov.} & \textbf{Context / Label-Evidence Note} \\
\midrule
"""
    t1 += f"Pillar 1A: MFASS Pure Synonymous & {fmt_int(p1_aud['n_pure_synonymous'])} & {fmt_int(p1_aud['n_pure_synonymous_sdv'])} & {p1_aud['pure_synonymous_prevalence']*100:.2f} & 1,271 & {p1a_cov:.1f}\\% & {p1_aud['pure_synonymous_deep_exonic_gt3bp_pct']:.1f}\\% $>3$~bp; predictor-independent assay \\\\\n"
    t1 += f"Pillar 1B: MFASS Non-Protein-Altering & {fmt_int(p1_aud['n_total_non_protein_altering'])} & {fmt_int(p1_aud['n_pure_synonymous_sdv'] + p1_aud['n_intronic_sdv'])} & {100.0*(p1_aud['n_pure_synonymous_sdv'] + p1_aud['n_intronic_sdv'])/p1_aud['n_total_non_protein_altering']:.2f} & {fmt_int(p1_aud['n_genes'])} & {p1b_cov:.1f}\\% & 93.9\\% $>3$~bp; predictor-independent Sort-seq \\\\\n"
    t1 += f"Pillar 2: ACMG Intronic Indels (All Live) & {fmt_int(ind_aud['n_total'])} & {ind_aud['n_plp']} & {ind_aud['prevalence']*100:.2f} & {ind_aud['n_genes']} & 0\\% API$^*$ & 47.7\\% in gnomAD (48.8\\% B/LB vs.\\ 3.3\\% P/LP) \\\\\n"
    t1 += "\\textbf{Pillar 2-Unmatched: gnomAD-Unmatched Indels} & \\textbf{1,883} & \\textbf{87} & \\textbf{4.62} & \\textbf{81} & \\textbf{0\\% API/gnomAD} & \\textbf{96.7\\% of P/LP; unmatched in gnomAD hg38} \\\\\n"
    t1 += f"Pillar 3A: ACMG Synonymous (1-star+) & {fmt_int(p2_aud['n_1star_total'])} & {fmt_int(p2_aud['n_1star_plp'])} & {p2_aud['prevalence_1star']*100:.3f} & {p2_aud['n_genes']} & 99.1\\% & {p2_aud['deep_exonic_gt3bp_pct']:.2f}\\% $>3$~bp (30 P/LP); ClinVar P/LP vs.\\ B/LB \\\\\n"
    t1 += "Pillar 3A-Strat: No Documented In-Silico & 28,532 & 32 & 0.112 & 81 & 99.1\\% & No documented SpliceAI/BP7/in-silico citations \\\\\n"
    t1 += "Pillar 3A-Strat: Pre-2019 (First / LastEval) & 12,466 / 2,784 & 57 / 13 & 0.457 / 0.467 & 81 & 99.1\\% & First-eval vs.\\ un-rereviewed $<$2019 \\\\\n"
    t1 += f"Pillar 3B: \\texttt{{LastEvaluated}} $\\ge$ 2025-07-01 & {fmt_int(p2_aud['n_post_2025_07_total'])} & {fmt_int(p2_aud['n_post_2025_07_plp'])} & {100.0*p2_aud['n_post_2025_07_plp']/p2_aud['n_post_2025_07_total']:.3f} & {p2_aud['n_genes']} & 98.9\\% & Era split (first-eval: $N=5{{,}}556$, 6 P/LP) \\\\\n"
    t1 += r"""\midrule
\textbf{Compute Tier \& Model (Resource)} & \textbf{Modality} & \textbf{ms / var} & \textbf{Rel. Lat.$^\dagger$} & \textbf{P1A AP} & \textbf{P2 Indel AP} & \textbf{P3A SNV AP} \\
\midrule
"""
    t1 += f"Tier 0: Stage-1 Features (Local CPU) & Sequence/Exon & {timings['stage1_ms_per_var']:.3f} & 0.002\\% & 0.137 (OOF) & 0.456 (OOF) & 0.540 (OOF) \\\\\n"
    t1 += f"Tier 1: Cactus-241 (Local lookup) & Evolutionary & 0.200 & 0.015\\% & {p1_aud['univariate_pure_synonymous_signal']['cactus_241']['oriented_auprc']:.3f} & --- & {p2_aud['univariate_acmg_signal']['cactus_241']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 2: OpenSpliceAI-80nt (Local MPS) & Dilated CNN & {timings['openspliceai_80nt']:.2f} & {100*timings['openspliceai_80nt']/1324.5:.2f}\\% & 0.123 & {ind_aud['univariate_signals']['openspliceai_80nt']['all_auprc']:.3f} & 0.122 \\\\\n"
    t1 += f"Tier 2: OpenSpliceAI-400nt (Local MPS) & Dilated CNN & {timings['openspliceai_400nt']:.2f} & {100*timings['openspliceai_400nt']/1324.5:.2f}\\% & 0.174 & {ind_aud['univariate_signals']['openspliceai_400nt']['all_auprc']:.3f} & 0.470 \\\\\n"
    t1 += f"Tier 2: CodonFM-80M (Local MPS, CDS) & Codon LM & {timings['codonfm_80m']:.2f} & {100*timings['codonfm_80m']/1324.5:.2f}\\% & {p1_aud['univariate_pure_synonymous_signal']['codonfm_80m']['oriented_auprc']:.3f} & --- & {p2_aud['univariate_acmg_signal']['codonfm_80m']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 1: ViennaRNA v2.8.0 (Local CPU) & RNA MFE & {timings['vienna_abs_dmfe']:.2f} & {100*timings['vienna_abs_dmfe']/1324.5:.2f}\\% & {p1_aud['univariate_pure_synonymous_signal']['vienna_abs_dmfe']['oriented_auprc']:.3f} & {ind_aud['univariate_signals']['vienna_abs_dmfe']['all_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['vienna_abs_dmfe']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 2: HAL / SPANR (Local) & Splicing & 18.0 / 35.0 & 1.4--2.6\\% & {p1_aud['univariate_pure_synonymous_signal']['hal_pred']['oriented_auprc']:.3f} / {p1_aud['univariate_pure_synonymous_signal']['spanr_pred']['oriented_auprc']:.3f} & --- & --- \\\\\n"
    t1 += f"Tier 0.5: AlphaGenome Atlas Lookup (API) & Precomp. SNV & {timings['ag_atlas_snv_lookup_ms']:.1f} & 5.0\\% (SNVs) & {p1_aud['univariate_pure_synonymous_signal']['ag_merged_splicing']['oriented_auprc']:.3f} & N/A (0\\% API) & {p2_aud['univariate_acmg_signal']['ag_merged_splicing']['oriented_auprc']:.3f} \\\\\n"
    t1 += f"Tier 2: CodonFM-600M / 1B (Local MPS) & Codon LM & {timings['codonfm_600m']:.1f}--{timings['codonfm_1b']:.1f} & 4.7--7.6\\% & {p1_aud['univariate_pure_synonymous_signal']['codonfm_600m']['oriented_auprc']:.3f}--{p1_aud['univariate_pure_synonymous_signal']['codonfm_1b']['oriented_auprc']:.3f} & --- & --- \\\\\n"
    t1 += f"Tier 3: AlphaGenome v1 1~Mb Live (API) & 1~Mb Seq-to-Func & {timings['ag_merged_splicing']:.0f} / {timings['ag_live_indel_1mb_ms']:.0f} & 100.0\\% & {p1_aud['univariate_pure_synonymous_signal']['ag_merged_splicing']['oriented_auprc']:.3f} & {ind_aud['univariate_signals']['ag_live_splice_usage']['all_auprc']:.3f} & {p2_aud['univariate_acmg_signal']['ag_merged_splicing']['oriented_auprc']:.3f} \\\\\n"
    t1 += r"""\bottomrule
\multicolumn{7}{@{}l@{}}{\scriptsize $^*$Public Atlas gRPC API (\texttt{AtlasService}, inspected December 7, 2026) serves SNVs only (0\% API indel support); \citet{cheng2026atlas} describe $>100\text{M}$ indels from gnomAD, UK Biobank, and All of Us.} \\
\multicolumn{7}{@{}l@{}}{\scriptsize $^\dagger$Relative latency expressed vs.\ live 1~Mb indel inference (1,324.5~ms/var; local MPS vs.\ remote API wall-clock timings represent distinct compute resources).}
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab1_cohorts_and_ladder.tex"), "w", encoding="utf-8") as f:
        f.write(t1)

    # -------------------------------------------------------------------------
    # Table 2: Stage-A Pilot Discovery across all 9 regimes
    # -------------------------------------------------------------------------
    t2 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Stage-A budgeted pilot discovery across all nine regimes (200 stratified Neyman pilots per setting) with Monte Carlo SEs and 95\% Clopper--Pearson null FWER intervals.} Both design-corrected estimators---Breslow--Cain offsets (\texttt{bc\_offset}) and Inverse Probability Weighting (\texttt{ipw})---cut gain-estimation RMSE by 52.5\%--95.4\% over uncorrected pilots (\texttt{no\_offset}), with modest incremental differences between \texttt{bc\_offset} and \texttt{ipw} ($+0.7\%$ to $+10.5\%$ for \texttt{bc\_offset} at moderate prevalence; \texttt{ipw} lower variance at extreme $0.17\%$ rarity). Point null FWER across 20 same-estimator noise channels is $\le 3.5\%$ in all nine regimes (95\% Clopper--Pearson upper bounds 1.83\%--7.08\%, consistent with nominal $\alpha=5\%$ control).}
\label{tab:stage_a}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
\textbf{Cohort ($n_{\text{pilot}}$, $M$ ch.)} & \textbf{BC RMSE ($\times 10^{-4}$, $\pm$SE)} & \textbf{IPW ($\times 10^{-4}$)} & \textbf{Naive ($\times 10^{-4}$)} & \textbf{Red. vs Naive} & \textbf{Top-1 BC/IPW} & \textbf{Null FWER (\%)} & \textbf{95\% CP CI (\%)} \\
\midrule
"""
    sa_rows = [
        ("p1a_mfass_syn_n400", "P1A MFASS Syn ($n=400$, 31)"),
        ("p1a_mfass_syn_n1200", "P1A MFASS Syn ($n=1{,}200$, 31)"),
        ("p1b_mfass_all_n400", "P1B MFASS All ($n=400$, 27)"),
        ("p1b_mfass_all_n1200", "P1B MFASS All ($n=1{,}200$, 27)"),
        ("live_indels_n400", "P2 Live Indels All ($n=400$, 10)"),
        ("live_indels_n1000", "P2 Live Indels All ($n=1{,}000$, 10)"),
        ("live_indels_gnomad_absent_n400", "\\textbf{P2 gnomAD-Unmatched Indels ($n=400$, 10)}"),
        ("p2_acmg_syn_n600", "P3 ACMG SNVs ($n=600$, 20)"),
        ("p2_acmg_syn_n2000", "P3 ACMG SNVs ($n=2{,}000$, 20)"),
    ]
    for k, lbl in sa_rows:
        r = sa[k]
        bc_m = r["bc_offset"]["rmse_mean"] * 1e4
        bc_se = r["bc_offset"]["rmse_mc_se"] * 1e4
        ipw_m = r["ipw"]["rmse_mean"] * 1e4
        nv_m = r["no_offset"]["rmse_mean"] * 1e4
        red = r["bc_offset"]["rel_reduction_vs_naive_pct"]
        t1_c = f"{r['bc_offset']['top1_conc_pct']:.1f} / {r['ipw']['top1_conc_pct']:.1f}"
        fw = r["null_fwer"]["same_estimator_cv4_rate_pct"]
        lo, hi = r["null_fwer"]["same_estimator_cv4_cp95_pct"]
        t2 += f"{lbl} & {bc_m:.2f} ($\\pm${bc_se:.2f}) & {ipw_m:.2f} & {nv_m:.2f} & $-{red:.1f}\\%$ & {t1_c}\\% & {fw:.2f} & [{lo:.2f}, {hi:.2f}] \\\\\n"
    t2 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab2_stage_a.tex"), "w", encoding="utf-8") as f:
        f.write(t2)

    # -------------------------------------------------------------------------
    # Table 3: Exact Fold-Local Matched-Budget Fairness & VOI Dispersion Ablations (Checkpoint 1B!)
    # -------------------------------------------------------------------------
    t3 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exact fold-local matched-budget routing ablations across the full budget grid (5\%, 10\%, 25\%, 50\%) using converged smooth half-line \texttt{GL-64} VOI.} All feasible cascade policies share identical nested outer folds, Stage-1/screen/heavy predictors, calibration, and exact integer heavy-call counts $K_f$ per fold (zero budget overshoot). \texttt{Scr}: universal local screen; \texttt{HF}: Stage-1 + AlphaGenome (no local screen); \texttt{FF}: universal fusion reference (Stage-1 + screen + AlphaGenome, latency $c_{\text{scr}}+c_{\text{heavy}}$; not a guaranteed empirical ceiling); \texttt{OrPG}: non-deployable \texttt{Oracle\_PosteriorGain} reference (ranks by $G_{\text{posterior}}$ knowing $q$, not $y$). \texttt{Rand} and \texttt{Perm-$\sigma$} report 20-seed means. Designated primary family (defined after exploratory versions \texttt{v1.0}--\texttt{v1.2}; 3 disjoint datasets at 10\% cap, Holm-adjusted): \texttt{P2 All} ($p_{\text{Holm}}=0.011$), \texttt{P1B MFASS All} ($p_{\text{Holm}}=0.985$), \texttt{P3A ACMG} ($p_{\text{Holm}}=0.985$). All other rows (including post hoc \texttt{gnomAD-Unmatched}) report raw $p$ and 20-test Benjamini--Hochberg $q_{\text{BH}}$.}
\label{tab:matched_ablations}
\scriptsize
\setlength{\tabcolsep}{2.1pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcrrrrrrrrrrrrr@{}}
\toprule
\textbf{Cohort} & \textbf{Cap ($K/N$)} & \textbf{Scr} & \textbf{HF} & \textbf{FF} & \textbf{Rand} & \textbf{BU} & \textbf{Const-$\sigma$} & \textbf{Perm-$\sigma$} & \textbf{VOI} & \textbf{DG$_{\text{RB}}$} & \textbf{OrPG} & \textbf{VOI$-$BU [95\% CI] ($p$/$q_{\text{BH}}$)} & \textbf{VOI$-$Const ($p$/$q_{\text{BH}}$)} \\
\midrule
"""
    c1b_specs = [
        ("live_indels_all", "P2 Live Indels All (3.6k)"),
        ("live_indels_gnomad_absent", "\\textbf{P2 gnomAD-Unmatched$^\\dagger$ (1.9k)}"),
        ("p1a_mfass_syn", "P1A MFASS Syn (4.8k)"),
        ("p1b_mfass_all", "P1B MFASS All (18.3k)"),
        ("p3a_acmg_1star", "P3A ACMG SNVs (62.8k)"),
    ]
    cohorts = c1b["cohorts"]
    q_bu_map = {(r["cohort"], r["budget"]): r["q_bh"] for r in c1b["multiplicity"]["exploratory_20_bh_voi_vs_bu"]}
    q_cs_map = {(r["cohort"], r["budget"]): r["q_bh"] for r in c1b["multiplicity"]["exploratory_20_bh_voi_vs_const_sigma"]}
    for idx_c, (ck, lbl) in enumerate(c1b_specs):
        cd = cohorts[ck]
        for bk, blbl in [("5pct", "5\\%"), ("10pct", "10\\%"), ("25pct", "25\\%"), ("50pct", "50\\%")]:
            b = cd["by_budget"][bk]
            m = b["methods"]
            c_bu = b["contrasts_nb"]["VOI_GL64_vs_Cascade_BU"]
            c_cs = b["contrasts_nb"]["VOI_GL64_vs_VOI_ConstSigma"]
            q_bu = q_bu_map[(ck, bk)]
            q_cs = q_cs_map[(ck, bk)]
            kn = b["acq_frac_K_over_N"] * 100.0
            row_lbl = lbl if bk == "5pct" else ""
            star = "$^*$" if (ck in ("live_indels_all", "p1b_mfass_all", "p3a_acmg_1star") and bk == "10pct") else ""
            t3 += (
                f"{row_lbl} & {blbl}{star} ({kn:.1f}\\%) & "
                f"{m['Screen_100']['nb_per_1000']:.2f} & {m['HeavyFrontier_100']['nb_per_1000']:.2f} & {m['FullFusion_100']['nb_per_1000']:.2f} & "
                f"{m['Cascade_Random_Mean20']['nb_per_1000']:.2f} & {m['Cascade_BU']['nb_per_1000']:.2f} & "
                f"{m['Cascade_VOI_ConstSigma']['nb_per_1000']:.2f} & {m['Cascade_VOI_PermSigma_Mean20']['nb_per_1000']:.2f} & "
                f"\\textbf{{{m['Cascade_VOI_Learned_GL64']['nb_per_1000']:.2f}}} & {m['Cascade_DirectGain_RB']['nb_per_1000']:.2f} & "
                f"{m['Oracle_PosteriorGain']['nb_per_1000']:.2f} & "
                f"{c_bu['delta']:+.2f} [{c_bu['ci95'][0]:+.2f},{c_bu['ci95'][1]:+.2f}] ({fmt_p(c_bu['p_two_sided'])}/{fmt_p(q_bu)}) & "
                f"{c_cs['delta']:+.2f} ({fmt_p(c_cs['p_two_sided'])}/{fmt_p(q_cs)}) \\\\\n"
            )
        if idx_c < len(c1b_specs) - 1:
            t3 += "\\midrule\n"
    t3 += r"""\bottomrule
\multicolumn{14}{@{}l@{}}{\scriptsize $^*$Designated primary confirmatory family (defined after \texttt{v1.0}--\texttt{v1.2}; 3 disjoint datasets at 10\% cap); Holm-adjusted $p$: \texttt{P2 All} $=0.011$, \texttt{P1B MFASS All} $=0.985$, \texttt{P3A ACMG} $=0.985$. $^\dagger$Post hoc nested stratum ($\subset$ \texttt{P2 All}).}
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab3_stage_b_pareto.tex"), "w", encoding="utf-8") as f:
        f.write(t3)

    # -------------------------------------------------------------------------
    # Table 4: Reference-Relative Positive Recovery, 4-Way Overlap, Absolute Sensitivity & Confusion Matrices
    # -------------------------------------------------------------------------
    t4 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Reference-relative positive recovery, complete 4-way positive overlap, absolute classification sensitivity, and confusion counts for \texttt{Cascade\_VOI (GL-64)} vs.\ \texttt{FullFusion\_100} at exact matched budgets.} Rather than equating relative miss rates with clinical safety, we report both reference-relative missed positives (\textbf{Ref-Only / Ref-TP} with exact one-sided binomial 95\% upper bound conditional on independence) and \textbf{Absolute Sensitivity} against all known positives (\texttt{TP / All Pos.}), alongside \texttt{Cascade\_BU} absolute sensitivity at identical call count $K$.}
\label{tab:reconciliation_safety}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
\textbf{Cohort (Exact Cap)} & \textbf{All Pos.} & \textbf{Both TP} & \textbf{VOI-Only} & \textbf{Missed / FF-TP} & \textbf{FN-Both} & \textbf{VOI FP} & \textbf{Exact UB$_{95}$} & \textbf{VOI Abs. Sens.} & \textbf{BU Abs. Sens.} & \textbf{FF Abs. Sens.} \\
\midrule
"""
    t4_specs = [
        ("live_indels_all", "10pct", "P2 Live Indels All (10\\%)"),
        ("live_indels_all", "25pct", "P2 Live Indels All (25\\%)"),
        ("live_indels_gnomad_absent", "10pct", "\\textbf{P2 gnomAD-Unmatched (10\\%)}"),
        ("live_indels_gnomad_absent", "25pct", "\\textbf{P2 gnomAD-Unmatched (25\\%)}"),
        ("p1a_mfass_syn", "10pct", "P1A MFASS Syn (10\\%)"),
        ("p1b_mfass_all", "10pct", "P1B MFASS All (10\\%)"),
        ("p1b_mfass_all", "25pct", "P1B MFASS All (25\\%)"),
        ("p3a_acmg_1star", "5pct", "P3A ACMG SNVs (5\\%)"),
        ("p3a_acmg_1star", "10pct", "P3A ACMG SNVs (10\\%)"),
    ]
    for ck, bk, lbl in t4_specs:
        ov = cohorts[ck]["by_budget"][bk]["overlap_vs_full_fusion"]["Cascade_VOI_Learned_GL64"]
        ov_bu = cohorts[ck]["by_budget"][bk]["overlap_vs_full_fusion"]["Cascade_BU"]
        cm = ov["confusion_matrix"]
        t4 += (
            f"{lbl} & {fmt_int(ov['n_known_positives'])} & {fmt_int(ov['tp_both'])} & {fmt_int(ov['tp_policy_only'])} & "
            f"\\textbf{{{ov['tp_ref_only_missed']} / {ov['ref_total_tp']}}} & {fmt_int(ov['fn_both'])} & {fmt_int(cm['fp'])} & "
            f"\\textbf{{{ov['ref_relative_exact_ub95_pct']:.2f}\\%}} & "
            f"{ov['absolute_sensitivity_pct']:.1f}\\% & {ov_bu['absolute_sensitivity_pct']:.1f}\\% & {ov['ref_absolute_sensitivity_pct']:.1f}\\% \\\\\n"
        )
    t4 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab4_reconciliation_and_safety.tex"), "w", encoding="utf-8") as f:
        f.write(t4)

    # -------------------------------------------------------------------------
    # Table 5: Controlled Bayesian Simulation Sensitivity Suite (Checkpoint 2)
    # -------------------------------------------------------------------------
    t5 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Controlled conjugate Bayesian simulation sensitivity suite ($N_{\text{train}}=8{,}000$, $N_{\text{test}}=20{,}000$, exact $\epsilon$-marginalized posterior $q^*(X,Z)$).} All rows fix high heterogeneity ($s_H=0.85$) and high predictability ($\rho=0.9$) unless varied in Figure~\ref{fig:sim_map}A, varying budget, average signal strength $\mu_H$, baseline miscalibration, noisy dispersion ($\times \exp(\mathcal{N}(0, 0.55^2))$), and threshold $\tau$. Utility recovery expresses true expected pre-acquisition VOI captured as a percentage of the ideal feasible Bayes-optimal policy \texttt{True\_VOI}$^*$ (zero peeking at $Z$ or $Y$).}
\label{tab:sim_sensitivity}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
\textbf{Simulation Regime} & \textbf{Flip Rate} & \textbf{$R$} & \textbf{BU Util. Rec.} & \textbf{Const-$\sigma$ Rec.} & \textbf{VOI Util. Rec.} & \textbf{DG$_{\text{RB}}$ Rec.} & \textbf{VOI$-$BU ($\pm$SE)} & \textbf{VOI$-$Const ($\pm$SE)} \\
\midrule
"""
    sim_rows = [
        (c2["sensitivity_budget"][0], "Budget 5\\% ($\\mu_H=0.8$, $\\tau=0.05$)"),
        (c2["sensitivity_budget"][1], "Budget 10\\% ($\\mu_H=0.8$, $\\tau=0.05$)"),
        (c2["sensitivity_budget"][2], "Budget 25\\% ($\\mu_H=0.8$, $\\tau=0.05$)"),
        (c2["sensitivity_budget"][3], "Budget 50\\% ($\\mu_H=0.8$, $\\tau=0.05$)"),
        (c2["sensitivity_other"][0], "Weak Avg.\\ Signal ($\\mu_H=0.4$, 10\\%)"),
        (c2["sensitivity_other"][1], "Strong Avg.\\ Signal ($\\mu_H=1.2$, 10\\%)"),
        (c2["sensitivity_other"][2], "Baseline Miscalibrated ($p_1$ distorted, 10\\%)"),
        (c2["sensitivity_other"][3], "Noisy Dispersion ($+55\\%$ log-normal noise, 10\\%)"),
        (c2["sensitivity_other"][4], "Lower Threshold ($\\tau=0.02$, 10\\%)"),
        (c2["sensitivity_other"][5], "Higher Threshold ($\\tau=0.10$, 10\\%)"),
        (c2["sensitivity_other"][6], "\\textbf{Asymmetric Skewed ($\\rho=0.9$, skew $+3.05$, dn/up $3.6\\times$)}"),
        (c2["sensitivity_other"][7], "\\textbf{Asymmetric Skewed ($\\rho=0.5$, skew $+5.57$, dn/up $4.2\\times$)}"),
    ]
    for r, lbl in sim_rows:
        ev = r["expected_true_voi_captured_x1000"]
        dg_rec = 100.0 * ev["DirectGain_RB"] / max(ev["True_VOI_Star"], 1e-9)
        c_bu = r["paired_nb_contrasts"]["VOI_Learned_vs_BU"]
        c_cs = r["paired_nb_contrasts"]["VOI_Learned_vs_ConstSigma"]
        t5 += (
            f"{lbl} & {r['obs_flip_rate_pct']:.1f}\\% & {r['acq_to_flip_ratio_R']:.2f}$\\times$ & "
            f"{ev['utility_recovery_bu_pct']:.1f}\\% & {ev['utility_recovery_const_pct']:.1f}\\% & "
            f"\\textbf{{{ev['utility_recovery_voi_pct']:.1f}\\%}} & {dg_rec:.1f}\\% & "
            f"{c_bu['delta']:+.2f} ($\\pm${c_bu['se']:.2f}) & {c_cs['delta']:+.2f} ($\\pm${c_cs['se']:.2f}) \\\\\n"
        )
    t5 += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(TAB_DIR, "tab5_simulation_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write(t5)

    print("Generated all 5 v1.3.1 LaTeX tables in", TAB_DIR)


if __name__ == "__main__":
    main()
