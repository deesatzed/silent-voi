#!/usr/bin/env python3
"""Audit F12 (Atlas/gnomAD indel catalogue coverage), F14 (strictly pre-2019 un-rereviewed labels),
F15 (HGVS-derived intronic depths), F16 (bootstrap CIs on 6-positive first-evaluated subset),
and F18 (BA1/BS1 allele-frequency benign citations on Pillar 2 indels).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/Volumes/WS4TB/silent_voi")
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
CKPT_DIR = ROOT / "results" / "checkpoints"


def vcf_to_myvariant_hgvs(chrom: str, pos: int, ref: str, alt: str) -> str:
    """Convert 1-based VCF indel to MyVariant.info hg38 HGVS genomic ID."""
    c = str(chrom).replace("chr", "")
    # Trim common prefix
    p = int(pos)
    r, a = str(ref), str(alt)
    while len(r) > 0 and len(a) > 0 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    while len(r) > 0 and len(a) > 0 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    if len(r) == 0 and len(a) > 0:
        # Pure insertion between p-1 and p
        return f"chr{c}:g.{p-1}_{p}ins{a}"
    if len(a) == 0 and len(r) > 0:
        if len(r) == 1:
            return f"chr{c}:g.{p}del"
        return f"chr{c}:g.{p}_{p+len(r)-1}del"
    if len(r) == 1 and len(a) == 1:
        return f"chr{c}:g.{p}{r}>{a}"
    return f"chr{c}:g.{p}_{p+len(r)-1}delins{a}"


def query_myvariant_gnomad(ind: pd.DataFrame) -> pd.DataFrame:
    """Batch-query MyVariant.info hg38 for gnomAD exome/genome presence across all 3,598 indels."""
    cache_path = RAW_DIR / "acmg_indels_gnomad_audit_cache.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    ids = [
        vcf_to_myvariant_hgvs(r.chr_norm, int(r.pos_hg38), r.ref_allele, r.alt_allele)
        for r in ind.itertuples(index=False)
    ]
    found_gnomad_g = np.zeros(len(ids), dtype=bool)
    found_gnomad_e = np.zeros(len(ids), dtype=bool)
    gnomad_af_max = np.full(len(ids), np.nan, dtype=float)
    found_dbsnp = np.zeros(len(ids), dtype=bool)

    batch_size = 500
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        payload = json.dumps({"ids": chunk, "fields": "gnomad_genome.af,gnomad_exome.af,dbsnp.rsid"}).encode()
        req = urllib.request.Request(
            "https://myvariant.info/v1/variant?assembly=hg38",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            rows = json.loads(resp.read().decode())
        # Group by query string (MyVariant may return multiple hits per query)
        by_q: dict[str, list[dict]] = {}
        for item in rows:
            q = item.get("query", "")
            by_q.setdefault(q, []).append(item)
        for j, q in enumerate(chunk):
            idx = start + j
            for hit in by_q.get(q, []):
                if hit.get("notfound"):
                    continue
                if "dbsnp" in hit:
                    found_dbsnp[idx] = True
                gg = hit.get("gnomad_genome")
                if isinstance(gg, dict) and gg.get("af") is not None:
                    found_gnomad_g[idx] = True
                    af_val = gg["af"].get("af") if isinstance(gg["af"], dict) else gg["af"]
                    if af_val is not None:
                        gnomad_af_max[idx] = np.nanmax([gnomad_af_max[idx], float(af_val)])
                ge = hit.get("gnomad_exome")
                if isinstance(ge, dict) and ge.get("af") is not None:
                    found_gnomad_e[idx] = True
                    af_val = ge["af"].get("af") if isinstance(ge["af"], dict) else ge["af"]
                    if af_val is not None:
                        gnomad_af_max[idx] = np.nanmax([gnomad_af_max[idx], float(af_val)])
        time.sleep(0.15)

    out = pd.DataFrame(
        {
            "ag_var_key": ind["ag_var_key"].values,
            "myvariant_hgvs": ids,
            "in_gnomad_genome": found_gnomad_g,
            "in_gnomad_exome": found_gnomad_e,
            "in_gnomad_any": found_gnomad_g | found_gnomad_e,
            "gnomad_af_max": gnomad_af_max,
            "in_dbsnp": found_dbsnp,
        }
    )
    out.to_parquet(cache_path, index=False)
    return out


def parse_hgvs_intronic_depth(hgvsc: str) -> str:
    """Derive exact intronic offset range in bp directly from VEP/ClinVar HGVSc."""
    # e.g. c.442-22_442-13del -> 13-22 bp; c.4002-11_4002-10ins... -> 10-11 bp; c.250-15del -> 15 bp
    m2 = re.search(r"c\.\d+([+-])(\d+)_\d+([+-])(\d+)", str(hgvsc))
    if m2:
        d1, d2 = int(m2.group(2)), int(m2.group(4))
        lo, hi = min(d1, d2), max(d1, d2)
        return f"{lo}--{hi} bp" if lo != hi else f"{lo} bp"
    m1 = re.search(r"c\.\d+([+-])(\d+)", str(hgvsc))
    if m1:
        return f"{int(m1.group(2))} bp"
    return "unknown"


def main() -> None:
    report: dict = {}

    # -------------------------------------------------------------------------
    # F14: Pillar 3 strictly untouched pre-2019 & pre-2018 (LastEvaluated < cutoff)
    # -------------------------------------------------------------------------
    p3 = pd.read_parquet(PROC_DIR / "pillar2_acmg_clinvar_synonymous.parquet")
    valid_le = p3["last_evaluated"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")
    print("=== F14: Pillar 3 Strictly Un-Rereviewed Pre-2019 / Pre-2018 ===")
    f14 = {}
    for cutoff in ["2019-01-01", "2018-01-01"]:
        sub = p3[valid_le & (p3["last_evaluated"].astype(str) < cutoff)]
        m_ag = sub["ag_merged_splicing"].notna()
        y_ag = sub.loc[m_ag, "y_pathogenic"].to_numpy(int)
        ag_ap = float(average_precision_score(y_ag, sub.loc[m_ag, "ag_merged_splicing"])) if y_ag.sum() > 0 else np.nan
        ag_auc = float(roc_auc_score(y_ag, sub.loc[m_ag, "ag_merged_splicing"])) if y_ag.sum() > 0 else np.nan
        m_os = sub["openspliceai_400nt"].notna()
        y_os = sub.loc[m_os, "y_pathogenic"].to_numpy(int)
        os_ap = float(average_precision_score(y_os, sub.loc[m_os, "openspliceai_400nt"])) if y_os.sum() > 0 else np.nan
        os_auc = float(roc_auc_score(y_os, sub.loc[m_os, "openspliceai_400nt"])) if y_os.sum() > 0 else np.nan
        f14[cutoff] = {
            "n_total": int(len(sub)),
            "n_plp": int(sub["y_pathogenic"].sum()),
            "prev_pct": round(100.0 * float(sub["y_pathogenic"].mean()), 3),
            "ag_auprc": round(ag_ap, 4),
            "ag_auroc": round(ag_auc, 4),
            "os400_auprc": round(os_ap, 4),
            "os400_auroc": round(os_auc, 4),
        }
        print(f"  LastEvaluated < {cutoff}: N={len(sub):,} | P/LP={int(sub['y_pathogenic'].sum())} ({100*sub['y_pathogenic'].mean():.3f}%) | AG AP={ag_ap:.4f} AUC={ag_auc:.4f} | OS400 AP={os_ap:.4f} AUC={os_auc:.4f}")
    report["f14_strict_pre2019"] = f14

    # -------------------------------------------------------------------------
    # F16: Bootstrap 95% CIs on the 6-positive first-evaluated >= 2025-07-01 subset
    # -------------------------------------------------------------------------
    print("\n=== F16: First-Evaluated >= 2025-07-01 Subset Bootstrap 95% CIs ===")
    valid_me = p3["min_eval_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")
    fe = p3[valid_me & (p3["min_eval_date"].astype(str) >= "2025-07-01") & p3["ag_merged_splicing"].notna() & p3["openspliceai_400nt"].notna()].copy()
    rng = np.random.default_rng(42)
    y_fe = fe["y_pathogenic"].to_numpy(int)
    s_ag = fe["ag_merged_splicing"].to_numpy(float)
    s_os = fe["openspliceai_400nt"].to_numpy(float)
    pos_idx = np.where(y_fe == 1)[0]
    neg_idx = np.where(y_fe == 0)[0]
    B = 5000
    ag_aps, ag_aucs, os_aps, os_aucs = [], [], [], []
    for _ in range(B):
        # Stratified bootstrap preserving 6 positives + N_neg negatives so AP/AUC always defined
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), replace=True), rng.choice(neg_idx, len(neg_idx), replace=True)])
        yb = y_fe[idx]
        ag_aps.append(average_precision_score(yb, s_ag[idx]))
        ag_aucs.append(roc_auc_score(yb, s_ag[idx]))
        os_aps.append(average_precision_score(yb, s_os[idx]))
        os_aucs.append(roc_auc_score(yb, s_os[idx]))
    f16 = {
        "n_total_matched": int(len(fe)),
        "n_plp": int(y_fe.sum()),
        "ag_auprc": round(float(average_precision_score(y_fe, s_ag)), 4),
        "ag_auprc_ci95": [round(float(np.percentile(ag_aps, 2.5)), 4), round(float(np.percentile(ag_aps, 97.5)), 4)],
        "ag_auroc": round(float(roc_auc_score(y_fe, s_ag)), 4),
        "ag_auroc_ci95": [round(float(np.percentile(ag_aucs, 2.5)), 4), round(float(np.percentile(ag_aucs, 97.5)), 4)],
        "os400_auprc": round(float(average_precision_score(y_fe, s_os)), 4),
        "os400_auprc_ci95": [round(float(np.percentile(os_aps, 2.5)), 4), round(float(np.percentile(os_aps, 97.5)), 4)],
        "os400_auroc": round(float(roc_auc_score(y_fe, s_os)), 4),
        "os400_auroc_ci95": [round(float(np.percentile(os_aucs, 2.5)), 4), round(float(np.percentile(os_aucs, 97.5)), 4)],
    }
    print(f"  N={f16['n_total_matched']} ({f16['n_plp']} P/LP): AG AUPRC={f16['ag_auprc']} {f16['ag_auprc_ci95']} | AUROC={f16['ag_auroc']} {f16['ag_auroc_ci95']}")
    print(f"                     OS400 AUPRC={f16['os400_auprc']} {f16['os400_auprc_ci95']} | AUROC={f16['os400_auroc']} {f16['os400_auroc_ci95']}")
    report["f16_first_eval_ci"] = f16

    # -------------------------------------------------------------------------
    # F18: Pillar 2 Indels BA1/BS1 allele-frequency citations in submission_summary.txt.gz
    # -------------------------------------------------------------------------
    print("\n=== F18: Pillar 2 Indel BA1/BS1 & Population-Frequency Citations ===")
    ind = pd.read_parquet(PROC_DIR / "pillar_live_acmg_intronic_indels.parquet")
    vids = set(ind["variation_id"].astype(str))
    ba1_bs1 = set()
    freq_any = set()
    with gzip.open(RAW_DIR / "submission_summary.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            vid = parts[0]
            if vid not in vids:
                continue
            txt = line.upper()
            if "BA1" in txt or "BS1" in txt:
                ba1_bs1.add(vid)
            if any(k in txt for k in ("BA1", "BS1", "ALLELE FREQUENCY", "GNOMAD", "EXAC", "POPULATION")):
                freq_any.add(vid)
    ind["cites_ba1_bs1"] = ind["variation_id"].astype(str).isin(ba1_bs1)
    ind["cites_freq_any"] = ind["variation_id"].astype(str).isin(freq_any)
    f18 = {}
    for grp, sub in [("all", ind), ("plp", ind[ind["y_pathogenic"] == 1]), ("blb", ind[ind["y_pathogenic"] == 0])]:
        f18[grp] = {
            "n": int(len(sub)),
            "cites_ba1_bs1_n": int(sub["cites_ba1_bs1"].sum()),
            "cites_ba1_bs1_pct": round(100.0 * float(sub["cites_ba1_bs1"].mean()), 2),
            "cites_freq_any_n": int(sub["cites_freq_any"].sum()),
            "cites_freq_any_pct": round(100.0 * float(sub["cites_freq_any"].mean()), 2),
        }
        print(f"  Indels {grp:4s} (N={len(sub):4d}): BA1/BS1={f18[grp]['cites_ba1_bs1_n']:4d} ({f18[grp]['cites_ba1_bs1_pct']:5.1f}%) | Any freq={f18[grp]['cites_freq_any_n']:4d} ({f18[grp]['cites_freq_any_pct']:5.1f}%)")
    report["f18_ba1_bs1"] = f18

    # -------------------------------------------------------------------------
    # F12: Query MyVariant.info hg38 for gnomAD exome/genome presence across all 3,598 indels
    # -------------------------------------------------------------------------
    print("\n=== F12: Population Catalogue (gnomAD hg38) Coverage of 3,598 Intronic Indels ===")
    mv = query_myvariant_gnomad(ind)
    ind = ind.merge(mv, on="ag_var_key", how="left")
    ind.to_parquet(PROC_DIR / "pillar_live_acmg_intronic_indels.parquet", index=False)

    f12 = {}
    for grp, sub in [("all", ind), ("plp", ind[ind["y_pathogenic"] == 1]), ("blb", ind[ind["y_pathogenic"] == 0])]:
        in_g = sub["in_gnomad_any"].fillna(False)
        in_db = sub["in_dbsnp"].fillna(False)
        af_gt_001 = (sub["gnomad_af_max"].fillna(0.0) >= 0.001)
        f12[grp] = {
            "n": int(len(sub)),
            "in_gnomad_any_n": int(in_g.sum()),
            "in_gnomad_any_pct": round(100.0 * float(in_g.mean()), 2),
            "absent_from_gnomad_n": int((~in_g).sum()),
            "absent_from_gnomad_pct": round(100.0 * float((~in_g).mean()), 2),
            "gnomad_af_ge_0p1pct_n": int(af_gt_001.sum()),
            "in_dbsnp_n": int(in_db.sum()),
            "in_dbsnp_pct": round(100.0 * float(in_db.mean()), 2),
        }
        print(
            f"  Indels {grp:4s} (N={len(sub):4d}): in_gnomAD={f12[grp]['in_gnomad_any_n']:4d} ({f12[grp]['in_gnomad_any_pct']:5.1f}%) | "
            f"ABSENT_gnomAD={f12[grp]['absent_from_gnomad_n']:4d} ({f12[grp]['absent_from_gnomad_pct']:5.1f}%) | "
            f"AF>=0.1%={f12[grp]['gnomad_af_ge_0p1pct_n']:4d}"
        )

    # Check univariate AUPRC on gnomAD-absent AND No-BA1/BS1 indels!
    for label, sub in [
        ("gnomad_absent", ind[~ind["in_gnomad_any"].fillna(False)]),
        ("no_ba1_bs1", ind[~ind["cites_ba1_bs1"]]),
        ("no_ba1_bs1_and_gnomad_absent", ind[(~ind["cites_ba1_bs1"]) & (~ind["in_gnomad_any"].fillna(False))]),
    ]:
        y = sub["y_pathogenic"].to_numpy(int)
        os_ap = float(average_precision_score(y, sub["openspliceai_400nt"]))
        ag_u_ap = float(average_precision_score(y, sub["ag_live_splice_usage"]))
        ag_s_ap = float(average_precision_score(y, sub["ag_live_splice_sites"]))
        print(f"  Subset [{label:28s}]: N={len(sub):4d}, P/LP={int(y.sum()):2d} ({100*y.mean():.2f}%) | OS400 AP={os_ap:.4f} | AG_usage AP={ag_u_ap:.4f} | AG_sites AP={ag_s_ap:.4f}")
        f12[f"subset_{label}"] = {
            "n": int(len(sub)),
            "n_plp": int(y.sum()),
            "prev_pct": round(100.0 * float(y.mean()), 2),
            "os400_auprc": round(os_ap, 4),
            "ag_usage_auprc": round(ag_u_ap, 4),
            "ag_sites_auprc": round(ag_s_ap, 4),
        }
    report["f12_gnomad_indel_audit"] = f12

    # -------------------------------------------------------------------------
    # F15: Derive exact intronic depths directly from VEP HGVSc strings
    # -------------------------------------------------------------------------
    print("\n=== F15: Exact HGVS-Derived Intronic Depths ===")
    vep_path = CKPT_DIR / "vep_verified_case_studies.json"
    vep = json.loads(vep_path.read_text())
    for row in vep["intronic_indels"]:
        row["hgvs_intronic_depth"] = parse_hgvs_intronic_depth(row["hgvsc"])
        print(f"  {row['gene']:6s} | {row['hgvsc']:52s} | HGVS depth = {row['hgvs_intronic_depth']}")
    vep_path.write_text(json.dumps(vep, indent=2))
    report["f15_vep_hgvs_depths"] = [
        {"gene": r["gene"], "hgvsc": r["hgvsc"], "hgvs_intronic_depth": r["hgvs_intronic_depth"]}
        for r in vep["intronic_indels"]
    ]

    out_path = CKPT_DIR / "v1_2_editorial_audits.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\nSaved v1.2 editorial audit report to", out_path)


if __name__ == "__main__":
    main()
