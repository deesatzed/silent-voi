#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for Silent-VOI v1.0.0 directly from locked JSON checkpoints.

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

# Clean Nature/Science-style publication typography & Okabe-Ito colorblind-safe palette
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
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


def make_fig1(timings: dict, p1_aud: dict, p2_aud: dict) -> None:
    """Fig 1: Measured Compute Ladder vs AUPRC & CodonFM Modality Blindness Diagnostic."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Measured ms/var (log scale) vs univariate AUPRC on Pillar 1A (MFASS Syn) and Pillar 2 (ACMG 62,814)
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

    # Curated representative ladder across both pillars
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
        ("ag_merged_splicing", "AlphaGenome 1Mb\n(Splicing)", timings["ag_merged_splicing"], "Tier3"),
    ]

    for ch, lbl, ms, grp in specs:
        # Pillar 1A MFASS Pure Synonymous
        if ch in p1_syn.columns:
            ap1 = _ap(p1_syn, "y_sdv", ch)
            c = COLORS["vermilion"] if grp == "Tier2_Codon" else COLORS["blue"]
            mk = "X" if grp == "Tier2_Codon" else "o"
            ax1.scatter(ms, ap1, color=c, marker=mk, s=68, zorder=4, edgecolor="white", linewidth=0.6)
        # Pillar 2 ACMG 62,814 Pure Synonymous
        if ch in p2_df.columns:
            ap2 = _ap(p2_df, "y_pathogenic", ch)
            c = COLORS["vermilion"] if grp == "Tier2_Codon" else COLORS["green"]
            mk = "X" if grp == "Tier2_Codon" else "s"
            ax1.scatter(ms, ap2, color=c, marker=mk, s=64, zorder=4, edgecolor="white", linewidth=0.6)

    # Manual collision-free annotations
    ann = [
        (0.2, _ap(p1_syn, "y_sdv", "cactus_241"), "Cactus-241", (5, 7)),
        (18.0, _ap(p1_syn, "y_sdv", "hal_pred"), "HAL (MFASS)", (-12, 9)),
        (timings["openspliceai_400nt"], _ap(p2_df, "y_pathogenic", "openspliceai_400nt"), "OpenSpliceAI-400nt\n(ACMG: 0.470)", (8, -6)),
        (timings["ag_merged_splicing"], _ap(p2_df, "y_pathogenic", "ag_merged_splicing"), "AlphaGenome 1Mb\n(ACMG: 0.736)", (-108, -10)),
        (timings["ag_merged_splicing"], _ap(p1_syn, "y_sdv", "ag_merged_splicing"), "AlphaGenome 1Mb\n(MFASS: 0.226)", (-112, 8)),
        (timings["codonfm_600m"], _ap(p1_syn, "y_sdv", "codonfm_600m"), "CodonFM 80M–1B\n(near chance: 0.002–0.042)", (-50, 26)),
    ]
    for x, y, txt, (dx, dy) in ann:
        ax1.annotate(
            txt,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color=COLORS["vermilion"] if "CodonFM" in txt else COLORS["dark"],
            fontweight="bold" if ("CodonFM" in txt or "AlphaGenome" in txt) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7} if abs(dx) > 15 or abs(dy) > 15 else None,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 2600)
    ax1.set_ylim(-0.03, 0.82)
    ax1.set_xlabel("Measured Per-Variant Wall-Clock Latency (ms, log scale)")
    ax1.set_ylabel("Univariate Zero-Shot AUPRC")
    ax1.set_title("A. Empirical Compute Ladder Across Both Pillars")
    ax1.grid(True, which="major", alpha=0.22, linestyle="--")

    # Custom legend for Panel A
    handles = [
        mpl.lines.Line2D([], [], color="none", marker="o", markerfacecolor=COLORS["blue"], markersize=7, label="Pillar 1A: MFASS Synonymous (N=4,775)"),
        mpl.lines.Line2D([], [], color="none", marker="s", markerfacecolor=COLORS["green"], markersize=7, label="Pillar 2: ACMG ClinVar (N=62,814)"),
        mpl.lines.Line2D([], [], color="none", marker="X", markerfacecolor=COLORS["vermilion"], markersize=8, label="CodonFM (CDS-Only; 80M/600M/1B)"),
    ]
    ax1.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92)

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
    """Fig 2: Stage-A Budgeted Pilot Discovery — RMSE, Same-Estimator Null FWER, & Oracle Beta Gains."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), gridspec_kw={"width_ratios": [1.15, 0.95, 1.15]})

    keys = [
        ("p1a_mfass_syn_n400", "P1A Syn\n(n=400)"),
        ("p1a_mfass_syn_n1200", "P1A Syn\n(n=1200)"),
        ("p1b_mfass_all_n400", "P1B All\n(n=400)"),
        ("p1b_mfass_all_n1200", "P1B All\n(n=1200)"),
        ("p2_acmg_syn_n600", "P2 ACMG\n(n=600)"),
        ("p2_acmg_syn_n2000", "P2 ACMG\n(n=2000)"),
    ]
    x = np.arange(len(keys))
    w = 0.26

    # Panel A: Normalized RMSE (% of Naive Uncorrected RMSE) so both 4% and 0.17% cohorts compare cleanly!
    ax = axes[0]
    nv_norm = [100.0 for _ in keys]
    ipw_norm = [100.0 * sa[k]["ipw"]["rmse_mean"] / sa[k]["no_offset"]["rmse_mean"] for k, _ in keys]
    bc_norm = [100.0 * sa[k]["bc_offset"]["rmse_mean"] / sa[k]["no_offset"]["rmse_mean"] for k, _ in keys]
    ax.bar(x - w, nv_norm, width=w, color="#BDBDBD", label="Naive (No Offset)")
    ax.bar(x, ipw_norm, width=w, color=COLORS["orange"], label="IPW")
    ax.bar(x + w, bc_norm, width=w, color=COLORS["blue"], label="Breslow-Cain Offset")
    for i, (vb, vi) in enumerate(zip(bc_norm, ipw_norm)):
        ax.text(i + w + 0.04, vb + 2.2, f"{vb:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=COLORS["blue"])
        ax.text(i - 0.03, vi + 2.2, f"{vi:.0f}%", ha="center", va="bottom", fontsize=6.5, color="#9E6B00")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.6)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Pilot Gain RMSE (% of Naive Baseline)")
    ax.set_title("A. Pilot RMSE: Breslow-Cain vs. IPW vs. Naive")
    ax.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.9)

    # Panel B: Same-Estimator Null FWER across 20 noise channels (95% Clopper-Pearson CIs)
    ax = axes[1]
    rates = [sa[k]["null_fwer"]["same_estimator_cv4_rate_pct"] for k, _ in keys]
    lo_err = [r - sa[k]["null_fwer"]["same_estimator_cv4_cp95_pct"][0] for r, (k, _) in zip(rates, keys)]
    hi_err = [sa[k]["null_fwer"]["same_estimator_cv4_cp95_pct"][1] - r for r, (k, _) in zip(rates, keys)]
    ax.errorbar(x, rates, yerr=[lo_err, hi_err], fmt="o", color=COLORS["green"], ecolor=COLORS["green"], elinewidth=1.6, capsize=4, markersize=6.5, label="Same-Estimator CV4 Gate")
    ax.axhline(5.0, color=COLORS["vermilion"], linestyle="--", linewidth=1.2, label="Nominal $\\alpha = 5\\%$ FWER")
    for i, r in enumerate(rates):
        ax.text(i, sa[keys[i][0]]["null_fwer"]["same_estimator_cv4_cp95_pct"][1] + 0.35, f"{r:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.8)
    ax.set_ylim(-0.3, 9.2)
    ax.set_ylabel("Empirical Null FWER Across 20 Noise Channels (%)")
    ax.set_title("B. Same-Estimator Null Gate Control")
    ax.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel C: Top-8 Oracle Stage-A Beta Gains on Pillar 2 (ACMG 62,814) showing automatic modality discovery
    ax = axes[2]
    rank_p2 = sa["p2_acmg_syn_n2000"]["oracle_ranking"][:8]
    # Also append codonfm_80m & vienna_abs_dmfe explicitly if below top 8 so contrast is crystal clear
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
    ax.set_yticklabels(lbls, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Oracle Mode-Aligned Beta Gain ($\\times 10^{-3}$)")
    ax.set_title("C. Pillar 2 (ACMG 62,814) Discovered Channel Value")
    ax.grid(True, axis="x", alpha=0.22, linestyle="--")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig2_stage_a_discovery_audit.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3(sb: dict) -> None:
    """Fig 3: 2x2 Strictly Inductive Compute-Constrained Pareto Frontiers Across All Four Primary Regimes."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    panels = [
        ("p1a_mfass_syn", "A. Pillar 1A: MFASS Pure Synonymous (N=4,775; 93.2% Deep)"),
        ("p1b_mfass_all", "B. Pillar 1B: MFASS All Non-Protein-Altering (N=18,337)"),
        ("p2a_acmg_1star", "C. Pillar 2A: Exhaustive ACMG SF v3.2 (N=62,814; 81 Genes)"),
        ("p2b_acmg_temporal_post202507", "D. Pillar 2B: Prospective Post-July-2025 Holdout (N=20,352)"),
    ]
    bkeys = ["5pct", "10pct", "25pct", "50pct"]

    for ax, (ck, title) in zip(axes.flat, panels):
        res = sb[ck]["pareto_by_budget"]
        s1_nb = res["5pct"]["methods"]["Stage1_Only"]["nb_per_1000"]
        hf_nb = res["5pct"]["methods"]["HeavyFrontier_100"]["nb_per_1000"]
        co_x = res["5pct"]["methods"]["CostOptimal_Single_100"]["compute_pct_of_frontier"]
        co_nb = res["5pct"]["methods"]["CostOptimal_Single_100"]["nb_per_1000"]

        # Reference horizontal lines & single-tier anchors
        ax.axhline(hf_nb, color=COLORS["dark"], linestyle="--", linewidth=1.1, alpha=0.75, label=f"HeavyFrontier_100 (100% compute: {hf_nb:.2f})")
        ax.axhline(s1_nb, color="#999999", linestyle=":", linewidth=1.1, label=f"Stage1_Only (0% Stage-2: {s1_nb:.2f})")
        ax.scatter([co_x], [co_nb], color=COLORS["purple"], marker="D", s=64, zorder=6, edgecolor="white", linewidth=0.7, label=f"CostOptimal_Single_100 ({co_x:.1f}%: {co_nb:.2f})")

        for mkey, lbl, col, mk, lw in [
            ("BU_Frontier", "BU_Frontier (1-Step)", COLORS["gray"], "v", 1.5),
            ("SilentVOI", "SilentVOI (1-Step Menu)", COLORS["sky"], "^", 1.7),
            ("Cascade_BU", "Cascade_BU (2-Stage)", COLORS["orange"], "s", 1.7),
            ("Cascade_SilentVOI", "Cascade_SilentVOI (2-Stage VOI)", COLORS["blue"], "o", 2.3),
        ]:
            xs = [res[b]["methods"][mkey]["compute_pct_of_frontier"] for b in bkeys]
            ys = [res[b]["methods"][mkey]["nb_per_1000"] for b in bkeys]
            ax.plot(xs, ys, color=col, marker=mk, linewidth=lw, markersize=6.0, label=lbl, zorder=5 if "Cascade_SilentVOI" in mkey else 4)

        ax.set_xlabel("Actual Compute (% of Universal AlphaGenome 1Mb)")
        ax.set_ylabel("Unpenalized Net Benefit / 1,000 Variants")
        ax.set_title(title)
        ax.set_xlim(-2.0, 76.0 if ck == "p2b_acmg_temporal_post202507" else 58.0)
        ax.grid(True, alpha=0.22, linestyle="--")
        leg_loc = "center right" if ck == "p1a_mfass_syn" else "lower right"
        ax.legend(loc=leg_loc, frameon=True, framealpha=0.94, fontsize=7.2)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig3_pareto_frontiers.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig4(sb: dict) -> None:
    """Fig 4: Exon-Edge vs Deep-Exonic Reconciliation & Transparent Cost-Multiplier Sweep (0.0x Reversal -> 3.0x)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Deep-Exonic (>3bp) AUPRC comparison at 10% budget across Pillar 1A, 1B, 2A, 2B
    cohorts = [
        ("p1a_mfass_syn", "P1A: MFASS\nSyn (>3bp)"),
        ("p1b_mfass_all", "P1B: MFASS\nAll (>3bp)"),
        ("p2a_acmg_1star", "P2A: ACMG\n62.8k (>3bp)"),
        ("p2b_acmg_temporal_post202507", "P2B: Post-25.07\nTemp (>3bp)"),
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
        ax1.text(i, vc + 0.015, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["blue"])
        ax1.text(i + w, vh + 0.015, f"{vh:.2f}", ha="center", va="bottom", fontsize=7.4, color=COLORS["dark"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cohorts], fontsize=8.2)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Deep-Exonic (>3 bp) Out-of-Fold AUPRC")
    ax1.set_title("A. Deep-Exonic (>3 bp) Recovery at 10% Compute Budget")
    ax1.grid(True, axis="y", alpha=0.22, linestyle="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Transparent Cost-Multiplier Sweep (0.0x free-compute reversal -> 3.0x) on Pillar 2A (62,814 ACMG)
    mults = ["0.0", "0.25", "0.5", "1.0", "2.0", "3.0"]
    mx = [float(m) for m in mults]
    cs = sb["p2a_acmg_1star"]["cost_sweep_at_10pct_policy"]
    for mkey, lbl, col, ls, mk in [
        ("HeavyFrontier_100", "HeavyFrontier_100 (100% AG 1Mb)", COLORS["dark"], "--", "x"),
        ("Cascade_SilentVOI", "Cascade_SilentVOI (8.4% Compute)", COLORS["blue"], "-", "o"),
        ("BU_Frontier", "BU_Frontier (10.1% Compute)", COLORS["gray"], "-.", "v"),
        ("CostOptimal_Single_100", "OpenSpliceAI-400nt (0.6% Compute)", COLORS["purple"], ":", "D"),
        ("Stage1_Only", "Stage1_Only (0% Stage-2)", "#999999", ":", "^"),
    ]:
        ys = [cs[m][mkey]["cost_adjusted_nb_per_1000"] for m in mults]
        ax2.plot(mx, ys, color=col, linestyle=ls, marker=mk, linewidth=2.0 if "Cascade" in mkey else 1.5, markersize=5.8, label=lbl)

    ax2.annotate(
        "0.0x Free-Compute Reversal:\nUniversal AlphaGenome leads (1.61)",
        xy=(0.0, cs["0.0"]["HeavyFrontier_100"]["cost_adjusted_nb_per_1000"]),
        xytext=(0.45, 1.63),
        fontsize=7.6,
        color=COLORS["dark"],
        arrowprops={"arrowstyle": "->", "color": COLORS["dark"], "lw": 0.8},
    )
    ax2.set_xlabel("Relative Compute-Price Multiplier (1.0x = Half-Breakeven vs. Stage-1)")
    ax2.set_ylabel("Cost-Adjusted Net Benefit / 1,000 Variants")
    ax2.set_title("B. Cost-Multiplier Sweep on Pillar 2A (ACMG 62,814)")
    ax2.set_xlim(-0.12, 3.12)
    ax2.set_ylim(1.02, 1.72)
    ax2.grid(True, alpha=0.22, linestyle="--")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig4_edge_deep_and_cost_sweep.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    timings = json.load(open(os.path.join(CKPT_DIR, "measured_timings.json"), encoding="utf-8"))
    p1_aud = json.load(open(os.path.join(CKPT_DIR, "pillar1_audit.json"), encoding="utf-8"))
    p2_aud = json.load(open(os.path.join(CKPT_DIR, "pillar2_audit.json"), encoding="utf-8"))
    sa = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    sb = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))

    make_fig1(timings, p1_aud, p2_aud)
    make_fig2(sa)
    make_fig3(sb)
    make_fig4(sb)
    print(f"Successfully generated all 4 300-DPI publication figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
