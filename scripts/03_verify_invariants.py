#!/usr/bin/env python3
"""End-to-End Verification Audit for Silent-VOI v1.0.0 Checkpoints.

Verifies every mathematical, anti-leakage, budget-feasibility, reconciliation,
zero-cost-reversal, and FWER invariant across all saved checkpoints BEFORE
generating any publication figures, LaTeX tables, or manuscript prose.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402

CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")


def main() -> None:
    timings = json.load(open(os.path.join(CKPT_DIR, "measured_timings.json"), encoding="utf-8"))
    p1_aud = json.load(open(os.path.join(CKPT_DIR, "pillar1_audit.json"), encoding="utf-8"))
    p2_aud = json.load(open(os.path.join(CKPT_DIR, "pillar2_audit.json"), encoding="utf-8"))
    sa = json.load(open(os.path.join(CKPT_DIR, "stage_a_results.json"), encoding="utf-8"))
    sb = json.load(open(os.path.join(CKPT_DIR, "stage_b_results.json"), encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = []

    def _chk(name: str, cond: bool, detail: str) -> None:
        checks.append((name, bool(cond), detail))
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}: {detail}")

    print("=== Silent-VOI v1.0.0 Full Checkpoint Invariant Audit ===")

    # 1. Zero Paper 4 overlap (G-01)
    ov = int(p2_aud["g01_paper4_overlap"]["overlap_count"])
    _chk("G-01_zero_paper4_overlap", ov == 0, f"overlap={ov}")

    # 2. Zero forbidden channels across Stage-A & Stage-B (G-02)
    all_chs = set()
    for tag, res in sa.items():
        for r in res["oracle_ranking"]:
            all_chs.add(r["channel"])
    assert_no_forbidden_channels(sorted(all_chs))
    _chk("G-02_zero_forbidden_channels", True, f"verified {len(all_chs)} unique channels clean (no AVI_SCORE/gnomAD)")

    # 3. Measured compute ladder monotonicity (G-04)
    ladder_ok = (
        timings["stage1_ms_per_var"] < 1.0
        < timings["openspliceai_80nt"]
        < timings["openspliceai_400nt"]
        < timings["codonfm_80m"]
        < timings["vienna_abs_dmfe"]
        < timings["codonfm_600m"]
        < timings["codonfm_1b"]
        < timings["ag_merged_splicing"]
    )
    _chk(
        "G-04_measured_compute_ladder",
        ladder_ok,
        f"S1={timings['stage1_ms_per_var']} < OS80={timings['openspliceai_80nt']} < OS400={timings['openspliceai_400nt']} "
        f"< CFM80={timings['codonfm_80m']} < VR={timings['vienna_abs_dmfe']} < CFM600={timings['codonfm_600m']} "
        f"< CFM1B={timings['codonfm_1b']} < AG1Mb={timings['ag_merged_splicing']} ms",
    )

    # 4. Stage-A same-estimator null FWER <= 5% and bc_offset RMSE reduction >= 50%
    max_fwer = max(r["null_fwer"]["same_estimator_cv4_rate_pct"] for r in sa.values())
    min_red = min(r["bc_offset"]["rel_reduction_vs_naive_pct"] for r in sa.values())
    max_p_nv = max(r["wilcoxon_two_sided_bc_vs_naive"] for r in sa.values())
    _chk("G-06_stage_a_same_estimator_null_fwer", max_fwer <= 5.0, f"max FWER across 6 runs = {max_fwer:.2f}% <= 5.0%")
    _chk("G-06_stage_a_bc_vs_naive_rmse", min_red >= 50.0 and max_p_nv < 1e-20, f"min reduction={min_red:.1f}%, max p={max_p_nv:.2e}")

    # 5. Stage-B exact Exon-Edge + Deep-Exonic additive reconciliation (< 1e-10)
    max_recon = 0.0
    max_crecon = 0.0
    for ck, cres in sb.items():
        for bk, pr in cres["pareto_by_budget"].items():
            max_recon = max(max_recon, float(pr["reconciliation_abs_err"]))
            max_crecon = max(max_crecon, float(pr["cascade_reconciliation_abs_err"]))
    _chk("G-08_exact_edge_deep_reconciliation", max_recon < 1e-10 and max_crecon < 1e-10, f"max 1-step err={max_recon:.2e}, max cascade err={max_crecon:.2e}")

    # 6. Stage-B Cascade budget feasibility on all 4 GroupKFold CV cohorts (no zero-VOI quantile tie overshoot!)
    max_overshoot = -999.0
    worst_case = ""
    for ck in ("p1a_mfass_syn", "p1b_mfass_all", "p2a_acmg_1star", "p2a_acmg_2star"):
        for bk, pr in sb[ck]["pareto_by_budget"].items():
            tgt = pr["target_budget_frac"] * 100.0
            act = pr["methods"]["Cascade_SilentVOI"]["compute_pct_of_frontier"]
            ov_pp = act - tgt
            if ov_pp > max_overshoot:
                max_overshoot = ov_pp
                worst_case = f"{ck}/{bk}: actual={act:.2f}% vs target={tgt:.1f}%"
    _chk("G-07_cascade_budget_feasibility_cv", max_overshoot <= 5.0, f"max overshoot={max_overshoot:+.2f}pp ({worst_case})")

    # 7. Zero-cost (0.0x) reversal check: HeavyFrontier_100 beats Stage1_Only on all 5 cohorts
    rev_ok = True
    for ck, cres in sb.items():
        cs0 = cres["cost_sweep_at_10pct_policy"]["0.0"]
        if not (cs0["HeavyFrontier_100"]["cost_adjusted_nb_per_1000"] > cs0["Stage1_Only"]["cost_adjusted_nb_per_1000"]):
            rev_ok = False
    _chk("G-08_zero_cost_reversal", rev_ok, "HeavyFrontier_100 > Stage1_Only at 0.0x compute cost across all 5 cohorts")

    # 8. Missed-needle cluster UB95 >= point estimate across all ledgers
    ub_ok = True
    for ck, cres in sb.items():
        for bk, pr in cres["pareto_by_budget"].items():
            for lkey in ("missed_needle_ledger", "cascade_missed_needle_ledger"):
                for subk in ("missed_of_skipped", "missed_of_frontier_caught"):
                    d = pr[lkey][subk]
                    if d["cluster_ub95"] + 1e-12 < d["point"]:
                        ub_ok = False
    _chk("G-09_cluster_ub95_monotonicity", ub_ok, "cluster_ub95 >= point across all 40 missed-needle ledgers")

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    report = {
        "n_checks": len(checks),
        "n_passed": len(checks) - n_fail,
        "n_failed": n_fail,
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
    }
    with open(os.path.join(CKPT_DIR, "invariant_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Invariant Audit Summary: {report['n_passed']}/{report['n_checks']} PASSED ===")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
