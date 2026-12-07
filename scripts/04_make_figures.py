#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for Silent-VOI v1.1.0 directly from locked JSON checkpoints.

Outputs under manuscript/figures/:
- fig1_compute_ladder_and_modality_blindness.png
- fig2_stage_a_discovery_audit.png
- fig3_pareto_frontiers.png
- fig4_edge_deep_and_cost_sweep.png
"""

from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/Volumes/WS4TB/silent_voi"
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#666666",
    "dark": "#222222",
}


def make_fig1(timings: dict, ind_aud: dict) -> None:
    """Fig 1: Measured Compute Ladder Across All 3 Pillars (incl. Atlas Lookup vs Live 1 Mb Indel Inference) & CodonFM Modality Blindness."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.4, 1.0]})

    p1_df = pd.read_parquet(os.path.join(PROC_DIR, "pillar1_mfass_silent.parquet"))
    p1_syn = p1_df[p1_df["is_pure_synonymous"]]
    p2_df = pd.read_parquet(os.path.join(PROC_DIR, "pillar2_acmg_clinvar_synonymous.parquet"))

    from sklearn.metrics import average_precision_score, roc_auc_score

    def _ap(df: pd.DataFrame, ycol: str, ch: str) -> float:
        m = df[ch].notna().to_numpy()
        y = df[ycol].to_numpy()[m]
        x = df[ch].to_numpy(float)[m]
        auc = roc_auc_score(y, x)
        return float(average_precision_score(y, x if auc >= 0.5 else -x))

    specs = [
        ("cactus_241", "Cactus-241", 0.2, "Tier1"),
        ("cadd_phred", "CADD", 1.5, "Tier1"),
        ("openspliceai_80nt", "OpenSpliceAI-80nt", timings["openspliceai_80nt"], "Tier2_Splice"),
        ("openspliceai_400nt", "OpenSpliceAI-400nt", timings["openspliceai_400nt"], "Tier2_Splice"),
        ("codonfm_80m", "CodonFM-80M", timings["codonfm_80m"], "Tier2_Codon"),
        ("vienna_abs_dmfe", "ViennaRNA", timings["vienna_abs_dmfe"], "Tier1"),
        ("hal_pred", "HAL", 18.0, "Tier2_Splice"),
        ("spanr_pred", "SPANR", 35.0, "Tier2_Splice"),
        ("codonfm_600m", "CodonFM-600M", timings["codonfm_600m"], "Tier2_Codon"),
        ("codonfm_1b", "CodonFM-1B", timings["codonfm_1b"], "Tier2_Codon"),
        ("ag_merged_splicing", "AlphaGenome 1Mb", timings["ag_merged_splicing"], "Tier3"),
    ]

    for ch, lbl, ms, grp in specs:
        if ch in p1_syn.columns:
            ap1 = _ap(p1_syn, "y_sdv", ch)
            c = COLORS["vermilion"] if grp == "Tier2_Codon" else COLORS["blue"]
            mk = "X" if grp == "Tier2_Codon" else "o"
            ax1.scatter(ms, ap1, color=c, marker=mk, s=66, zorder=4, edgecolor="white", linewidth=0.6)
        if ch in p2_df.columns:
            ap2 = _ap(p2_df, "y_pathogenic", ch)
            c = COLORS["vermilion"] if grp == "Tier2_Codon" else COLORS["green"]
            mk = "X" if grp == "Tier2_Codon" else "s"
            ax1.scatter(ms, ap2, color=c, marker=mk, s=62, zorder=4, edgecolor="white", linewidth=0.6)

    # Pillar 2: Live-inference ACMG strictly intronic indels (0% Atlas coverage!)
    indel_pts = [
        (timings["openspliceai_80nt"], ind_aud["univariate_signals"]["openspliceai_80nt"]["all_auprc"]),
        (timings["openspliceai_400nt"], ind_aud["univariate_signals"]["openspliceai_400nt"]["all_auprc"]),
        (timings["vienna_abs_dmfe"], ind_aud["univariate_signals"]["vienna_abs_dmfe"]["all_auprc"]),
        (timings["ag_live_indel_1mb_ms"], ind_aud["univariate_signals"]["ag_live_splice_usage"]["all_auprc"]),
    ]
    for ms, ap in indel_pts:
        ax1.scatter(ms, ap, color=COLORS["purple"], marker="^", s=78, zorder=5, edgecolor="white", linewidth=0.6)

    # Explicit AlphaGenome Atlas single-SNV lookup marker (66.5 ms, SNVs only)
    ap_p3_ag = _ap(p2_df, "y_pathogenic", "ag_merged_splicing")
    ax1.scatter(
        timings["ag_atlas_snv_lookup_ms"],
        ap_p3_ag,
        facecolors="none",
        edgecolors=COLORS["green"],
        marker="D",
        s=76,
        linewidth=1.8,
        zorder=5,
    )
    ax1.annotate(
        "",
        xy=(timings["ag_atlas_snv_lookup_ms"] * 1.15, ap_p3_ag),
        xytext=(timings["ag_merged_splicing"] * 0.85, ap_p3_ag),
        arrowprops={"arrowstyle": "->", "color": COLORS["green"], "ls": "--", "lw": 1.0},
    )

    ann = [
        (0.2, _ap(p1_syn, "y_sdv", "cactus_241"), "Cactus-241", (5, 7)),
        (timings["openspliceai_400nt"], ind_aud["univariate_signals"]["openspliceai_400nt"]["all_auprc"], "OpenSpliceAI-400nt\n(Indels: 0.618; 6.7 ms)", (-92, -32)),
        (timings["ag_atlas_snv_lookup_ms"], ap_p3_ag, "Atlas SNV Lookup\n(66.5 ms; SNVs only)", (14, 14)),
        (timings["ag_live_indel_1mb_ms"], ind_aud["univariate_signals"]["ag_live_splice_usage"]["all_auprc"], "Live 1 Mb AlphaGenome\nIndels: 0.712 (1,325 ms;\n0% public Atlas API)", (-148, -82)),
        (timings["ag_merged_splicing"], _ap(p1_syn, "y_sdv", "ag_merged_splicing"), "AlphaGenome\n(MFASS: 0.226)", (-96, 10)),
        (timings["codonfm_600m"], _ap(p1_syn, "y_sdv", "codonfm_600m"), "CodonFM 80M–1B\n(near chance: 0.002–0.042)", (-54, 24)),
    ]
    for x, y, txt, (dx, dy) in ann:
        ax1.annotate(
            txt,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            color=COLORS["vermilion"] if "CodonFM" in txt else (COLORS["purple"] if "Indels: 0.712" in txt else COLORS["dark"]),
            fontweight="bold" if ("CodonFM" in txt or "Indels: 0.712" in txt) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7} if abs(dx) > 12 or abs(dy) > 12 else None,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 3000)
    ax1.set_ylim(-0.03, 0.90)
    ax1.set_xlabel("Measured Per-Variant Wall-Clock Latency (ms, log scale)")
    ax1.set_ylabel("Univariate Zero-Shot AUPRC")
    ax1.set_title("A. Compute Ladder: Atlas SNV Lookup vs. Live 1 Mb Indel Inference")
    ax1.grid(True, which="major", alpha=0.22, linestyle="--")

    handles = [
        mpl.lines.Line2D([], [], color="none", marker="o", markerfacecolor=COLORS["blue"], markersize=6.8, label="Pillar 1A: MFASS Synonymous (N=4,775)"),
        mpl.lines.Line2D([], [], color="none", marker="^", markerfacecolor=COLORS["purple"], markersize=7.4, label="Pillar 2: Live Intronic Indels (N=3,598; 0% public API)"),
        mpl.lines.Line2D([], [], color="none", marker="s", markerfacecolor=COLORS["green"], markersize=6.5, label="Pillar 3: ACMG Synonymous SNVs (N=62,814)"),
        mpl.lines.Line2D([], [], color="none", marker="D", markerfacecolor="none", markeredgecolor=COLORS["green"], markeredgewidth=1.6, markersize=6.5, label="AlphaGenome Atlas SNV Lookup (66.5 ms; SNVs only)"),
        mpl.lines.Line2D([], [], color="none", marker="X", markerfacecolor=COLORS["vermilion"], markersize=7.5, label="CodonFM (CDS-Only; 80M/600M/1B)"),
    ]
    ax1.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.93, fontsize=7.0)

    # Panel B: CodonFM biological validation correlations on MFASS Pure Synonymous
    sub = p1_syn.dropna(subset=["codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt", "ag_merged_splicing", "hal_pred"])
    targets = [
        ("delta_log_cai", "Codon Optimality\n($\\Delta\\log\\mathrm{CAI}$)"),
        ("delta_rscu", "Codon Usage\n($\\Delta\\mathrm{RSCU}$)"),
        ("phylop_mfass", "Evolutionary\n(phyloP)"),
        ("hal_pred", "Exonic Splicing\n(HAL)"),
        ("ag_merged_splicing", "Pre-mRNA Splicing\n(AlphaGenome)"),
    ]
    c_80 = [float(sub["codonfm_80m"].corr(sub[c])) for c, _ in targets]
    c_1b = [float(sub["codonfm_1b"].corr(sub[c])) for c, _ in targets]
    y_pos = np.arange(len(targets))
    h = 0.34
    ax2.barh(y_pos - h / 2, c_80, height=h, color=COLORS["sky"], label="CodonFM-80M (10.4 ms)")
    ax2.barh(y_pos + h / 2, c_1b, height=h, color=COLORS["vermilion"], label="CodonFM-1B (100.5 ms)")
    ax2.axvline(0.0, color=COLORS["dark"], linewidth=0.9)
    for i, (v80, v1b) in enumerate(zip(c_80, c_1b)):
        ax2.text(v80 + (0.015 if v80 >= 0 else -0.015), i - h / 2, f"{v80:+.2f}", va="center", ha="left" if v80 >= 0 else "right", fontsize=7.6)
        ax2.text(v1b + (0.015 if v1b >= 0 else -0.015), i + h / 2, f"{v1b:+.2f}", va="center", ha="left" if v1b >= 0 else "right", fontsize=7.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([t[1] for t in targets])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.62, 0.42)
    ax2.set_xlabel("Pearson Correlation ($r$) with CodonFM LLR")
    ax2.set_title("B. Why CDS-Only CodonFM Misses Splicing")
    ax2.grid(True, axis="x", alpha=0.22, linestyle="--")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig1_compute_ladder_and_modality_blindness.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig2(sa: dict) -> None:
    """Fig 2: Stage-A Budgeted Pilot Discovery across all 9 settings (incl. Live & Catalogue-Absent Indels), Null FWER w/ 95% CP CIs, & Oracle Gains."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.34, 1.10, 1.08]})

    keys = [
        ("p1a_mfass_syn_n400", "P1A\n400"),
        ("p1a_mfass_syn_n1200", "P1A\n1.2k"),
        ("p1b_mfass_all_n400", "P1B\n400"),
        ("p1b_mfass_all_n1200", "P1B\n1.2k"),
        ("live_indels_n400", "P2 All\n400"),
        ("live_indels_n1000", "P2 All\n1.0k"),
        ("live_indels_gnomad_absent_n400", "P2 Unm\n400"),
        ("p2_acmg_syn_n600", "P3 SNV\n600"),
        ("p2_acmg_syn_n2000", "P3 SNV\n2.0k"),
    ]
    x = np.arange(len(keys))
    w = 0.27

    # Panel A: Normalized RMSE (% of Naive Uncorrected RMSE)
    ax = axes[0]
    nv_norm = [100.0 for _ in keys]
    ipw_norm = [100.0 * sa[k]["ipw"]["rmse_mean"] / sa[k]["no_offset"]["rmse_mean"] for k, _ in keys]
    bc_norm = [100.0 * sa[k]["bc_offset"]["rmse_mean"] / sa[k]["no_offset"]["rmse_mean"] for k, _ in keys]
    ax.bar(x - w, nv_norm, width=w, color="#BDBDBD", label="Naive (No Offset)")
    ax.bar(x, ipw_norm, width=w, color=COLORS["orange"], label="IPW")
    ax.bar(x + w, bc_norm, width=w, color=COLORS["blue"], label="Breslow-Cain Offset")
    for i, (vb, vi) in enumerate(zip(bc_norm, ipw_norm)):
        ax.text(i + w + 0.03, vb + 2.0, f"{vb:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COLORS["blue"])
        ax.text(i - 0.02, vi + 2.0, f"{vi:.0f}%", ha="center", va="bottom", fontsize=6.0, color="#9E6B00")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.3)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Pilot Gain RMSE (% of Naive Baseline)")
    ax.set_title("A. Pilot RMSE Across All 9 Regimes (incl. Live Indels)")
    ax.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.8)

    # Panel B: Same-Estimator Null FWER with 95% Clopper-Pearson intervals
    ax = axes[1]
    rates = [sa[k]["null_fwer"]["same_estimator_cv4_rate_pct"] for k, _ in keys]
    lo_err = [r - sa[k]["null_fwer"]["same_estimator_cv4_cp95_pct"][0] for r, (k, _) in zip(rates, keys)]
    hi_err = [sa[k]["null_fwer"]["same_estimator_cv4_cp95_pct"][1] - r for r, (k, _) in zip(rates, keys)]
    ax.errorbar(x, rates, yerr=[lo_err, hi_err], fmt="o", color=COLORS["green"], ecolor=COLORS["green"], elinewidth=1.5, capsize=3.5, markersize=6.0, label="Same-Estimator CV4 (95% CP CI)")
    ax.axhline(5.0, color=COLORS["vermilion"], linestyle="--", linewidth=1.2, label="Nominal $\\alpha = 5\\%$ FWER")
    for i, r in enumerate(rates):
        ax.text(i, sa[keys[i][0]]["null_fwer"]["same_estimator_cv4_cp95_pct"][1] + 0.3, f"{r:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.3)
    ax.set_ylim(-0.3, 9.2)
    ax.set_ylabel("Empirical Null FWER Across 20 Noise Channels (%)")
    ax.set_title("B. Same-Estimator Null Gate (95% Clopper-Pearson)")
    ax.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel C: Pillar 3 (ACMG 62,814) Discovered Channel Value showing automatic modality selection
    ax = axes[2]
    rank_p2 = sa["p2_acmg_syn_n2000"]["oracle_ranking"][:8]
    names_p2 = [r["channel"] for r in rank_p2]
    for extra in ("codonfm_80m", "vienna_abs_dmfe"):
        if extra not in names_p2:
            match = [r for r in sa["p2_acmg_syn_n2000"]["oracle_ranking"] if r["channel"] == extra]
            if match:
                rank_p2.append(match[0])
    pretty = {
        "ag_merged_splicing": "AlphaGenome Splicing (T3)",
        "ag_splice_donor": "AlphaGenome Donor (T3)",
        "openspliceai_400nt": "OpenSpliceAI-400nt (T2)",
        "ag_cage": "AlphaGenome CAGE (T3)",
        "ag_splice_acceptor": "AlphaGenome Acceptor (T3)",
        "openspliceai_80nt": "OpenSpliceAI-80nt (T2)",
        "cactus_241": "Cactus-241 (T1)",
        "ag_contact_maps": "AlphaGenome 3D Maps (T3)",
        "ag_rna_seq": "AlphaGenome RNA-seq (T3)",
        "codonfm_80m": "CodonFM-80M (T2, CDS-only)",
        "vienna_abs_dmfe": "ViennaRNA |ΔMFE| (T1)",
    }
    vals = [r["oracle_beta_gain"] * 1000.0 for r in rank_p2]
    lbls = [pretty.get(r["channel"], r["channel"]) for r in rank_p2]
    cols = [
        COLORS["vermilion"] if "codonfm" in r["channel"] else (COLORS["green"] if r["tier"] == 2 else (COLORS["blue"] if r["tier"] == 3 else COLORS["gray"]))
        for r in rank_p2
    ]
    yp = np.arange(len(vals))
    ax.barh(yp, vals, color=cols, height=0.68)
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Oracle Mode-Aligned Beta Gain ($\\times 10^{-3}$)")
    ax.set_title("C. Pillar 3 (ACMG 62,814) Discovered Channel Value")
    ax.grid(True, axis="x", alpha=0.22, linestyle="--")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(os.path.join(FIG_DIR, "fig2_stage_a_discovery_audit.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3(c1b: dict) -> None:
    """Fig 3: 2x2 Exact Fold-Local Matched-K Pareto Frontiers (GL-64) directly matching Table 3."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0))
    panels = [
        ("p1b_mfass_all", "A. Pillar 1B: MFASS Non-Protein-Altering (N=18,337; Predictor-Independent)"),
        ("live_indels_gnomad_absent", "B. Pillar 2 (Post Hoc): gnomAD-Unmatched Indels (N=1,883; 87 P/LP)"),
        ("live_indels_all", "C. Pillar 2 (Primary): All Live Intronic Indels (N=3,598; 90 P/LP)"),
        ("p3a_acmg_1star", "D. Pillar 3A: ACMG SF v3.2 Synonymous SNVs (N=62,814; 81 Genes)"),
    ]
    bkeys = ["5pct", "10pct", "25pct", "50pct"]
    cohorts = c1b["cohorts"]

    for ax, (ck, title) in zip(axes.flat, panels):
        res = cohorts[ck]["by_budget"]
        scr_nb = res["5pct"]["methods"]["Screen_100"]["nb_per_1000"]
        scr_x = res["5pct"]["methods"]["Screen_100"]["compute_pct_vs_hf"]
        hf_nb = res["5pct"]["methods"]["HeavyFrontier_100"]["nb_per_1000"]
        ff_nb = res["5pct"]["methods"]["FullFusion_100"]["nb_per_1000"]

        ax.axhline(ff_nb, color=COLORS["dark"], linestyle="-", linewidth=1.2, alpha=0.82, label=f"FullFusion_100 Ref. ({ff_nb:.2f})")
        ax.axhline(hf_nb, color=COLORS["gray"], linestyle="--", linewidth=1.1, alpha=0.80, label=f"HeavyFrontier_100 ({hf_nb:.2f})")
        ax.scatter([scr_x], [scr_nb], color=COLORS["purple"], marker="D", s=64, zorder=6, edgecolor="white", linewidth=0.7, label=f"Screen_100 ({scr_x:.1f}%: {scr_nb:.2f})")

        xs = [res[b]["methods"]["Cascade_VOI_Learned_GL64"]["compute_pct_vs_hf"] for b in bkeys]
        for mkey, lbl, col, mk, lw, ls in [
            ("Cascade_Random_Mean20", "Random (20-seed mean)", "#999999", "x", 1.3, ":"),
            ("Cascade_BU", "Cascade_BU", COLORS["orange"], "s", 1.8, "-."),
            ("Cascade_VOI_ConstSigma", "Const-$\\sigma$ VOI (GL-64)", COLORS["sky"], "^", 1.6, "--"),
            ("Cascade_DirectGain_RB", "DirectGain_RB", COLORS["green"], "d", 1.6, ":"),
            ("Cascade_VOI_Learned_GL64", "Learned VOI (GL-64)", COLORS["blue"], "o", 2.3, "-"),
        ]:
            ys = [res[b]["methods"][mkey]["nb_per_1000"] for b in bkeys]
            ax.plot(xs, ys, color=col, marker=mk, linewidth=lw, linestyle=ls, markersize=5.8, label=lbl, zorder=5 if "Learned" in mkey else 4)

        ax.set_xlabel("Matched Latency-Weighted Expenditure (% of HeavyFrontier_100)")
        ax.set_ylabel("Unpenalized Net Benefit / 1,000 Variants")
        ax.set_title(title)
        ax.set_xlim(-1.5, 54.0)
        ax.grid(True, alpha=0.22, linestyle="--")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.9)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig3_pareto_frontiers.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig4(sb: dict) -> None:
    """Fig 4: Deep-Stratum (>3bp) AUPRC Recovery & Streaming Cost-Multiplier Sweep (v1.2)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.08, 1.15]})

    # Panel A: Deep (>3bp) AUPRC comparison at 10% budget across P1A, P1B, gnomAD-Unmatched Indels, and P3A ACMG
    cohorts = [
        ("p1a_mfass_syn", "P1A: MFASS\nSyn (>3bp)"),
        ("p1b_mfass_all", "P1B: MFASS\nAll (>3bp)"),
        ("live_indels_gnomad_absent", "P2: gnomAD-Unm.\nIndels (>3bp)"),
        ("p2a_acmg_1star", "P3A: ACMG\n62.8k (>3bp)"),
    ]
    x = np.arange(len(cohorts))
    w = 0.26
    sv_ap = [sb[c]["pareto_by_budget"]["10pct"]["edge_deep_reconciliation"]["Deep_Exonic_gt3bp"]["SilentVOI_auprc"] for c, _ in cohorts]
    csv_ap = [sb[c]["pareto_by_budget"]["10pct"]["edge_deep_reconciliation"]["Deep_Exonic_gt3bp"]["Cascade_SilentVOI_auprc"] for c, _ in cohorts]
    hf_ap = [sb[c]["pareto_by_budget"]["10pct"]["edge_deep_reconciliation"]["Deep_Exonic_gt3bp"]["HeavyFrontier_auprc"] for c, _ in cohorts]

    ax1.bar(x - w, sv_ap, width=w, color=COLORS["sky"], label="SilentVOI 1-Step (10% Budget)")
    ax1.bar(x, csv_ap, width=w, color=COLORS["blue"], label="Cascade_SilentVOI (10% Budget)")
    ax1.bar(x + w, hf_ap, width=w, color=COLORS["dark"], alpha=0.80, label="HeavyFrontier_100 (100% Compute)")
    for i, (vc, vh) in enumerate(zip(csv_ap, hf_ap)):
        ax1.text(i, vc + 0.015, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLORS["blue"])
        ax1.text(i + w, vh + 0.015, f"{vh:.2f}", ha="center", va="bottom", fontsize=7.4, color=COLORS["dark"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cohorts], fontsize=8.0)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Deep Non-Edge (>3 bp) Out-of-Fold AUPRC")
    ax1.set_title("A. Deep Non-Edge (>3 bp) Recovery at 10% Compute Budget")
    ax1.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel B: Transparent Cost-Multiplier Sweep on Pillar 2 Live-Inference Intronic Indels (0% Atlas!)
    mults = ["0.0", "0.25", "0.5", "1.0", "2.0", "3.0"]
    mx = [float(m) for m in mults]
    cs = sb["live_indels_all"]["cost_sweep_at_10pct_policy"]
    for mkey, lbl, col, ls, mk in [
        ("HeavyFrontier_100", "HeavyFrontier_100 (100% Live 1 Mb)", COLORS["dark"], "--", "x"),
        ("Cascade_SilentVOI", "Cascade_SilentVOI (9.5% Live Compute)", COLORS["blue"], "-", "o"),
        ("Cascade_BU", "Cascade_BU (9.4% Live Compute)", COLORS["orange"], "-.", "s"),
        ("BU_Frontier", "BU_Frontier (9.1% Live Compute)", COLORS["gray"], "-.", "v"),
        ("CostOptimal_Single_100", "OpenSpliceAI-400nt (0.51% Compute)", COLORS["purple"], ":", "D"),
        ("Stage1_Only", "Stage1_Only (0% Stage-2)", "#999999", ":", "^"),
    ]:
        ys = [cs[m][mkey]["cost_adjusted_nb_per_1000"] for m in mults]
        ax2.plot(mx, ys, color=col, linestyle=ls, marker=mk, linewidth=2.1 if "Cascade_SilentVOI" in mkey else 1.5, markersize=5.6, label=lbl)

    ax2.annotate(
        "0.0x Free-Compute Reversal:\nUniversal Live 1 Mb leads (18.23)",
        xy=(0.0, cs["0.0"]["HeavyFrontier_100"]["cost_adjusted_nb_per_1000"]),
        xytext=(0.55, 18.0),
        fontsize=7.6,
        color=COLORS["dark"],
        arrowprops={"arrowstyle": "->", "color": COLORS["dark"], "lw": 0.8},
    )
    ax2.set_xlabel("Relative Compute-Price Multiplier (1.0x = Half-Breakeven vs. Stage-1)")
    ax2.set_ylabel("Cost-Adjusted Net Benefit / 1,000 Indels")
    ax2.set_title("B. Streaming Cost-Multiplier Sweep on Live Indels (v1.2, N=3,598)")
    ax2.set_xlim(-0.12, 3.12)
    ax2.set_ylim(10.8, 19.3)
    ax2.grid(True, alpha=0.22, linestyle="--")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig4_edge_deep_and_cost_sweep.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    timings = json.load(open(os.path.join(CKPT_DIR, "measured_timings.json"), encoding="utf-8"))
    ind_aud = json.load(open(os.path.join(CKPT_DIR, "pillar_live_indels_audit.json"), encoding="utf-8"))
    sa = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    sb = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))
    c1b = json.load(open(os.path.join(CKPT_DIR, "checkpoint1b_methodological_audit.json"), encoding="utf-8"))

    make_fig1(timings, ind_aud)
    make_fig2(sa)
    make_fig3(c1b)
    make_fig4(sb)
    print(f"Successfully generated all 4 300-DPI v1.3.3 publication figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
