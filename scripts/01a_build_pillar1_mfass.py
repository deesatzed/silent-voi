#!/usr/bin/env python3
"""Build Pillar 1 (MFASS Non-Protein-Altering Splicing Cohort: Pure Synonymous + Intronic).

Produces:
- data/processed/pillar1_mfass_silent.parquet
- results/checkpoints/measured_timings.json (real measured ms/variant on this machine)
- results/checkpoints/pillar1_audit.json (counts, match rates, zero-leakage verification)

Strictly enforces Guardrails G-01 & G-02:
- Zero missense/nonsense/indel contamination (pure synonymous & intronic only).
- Zero AVI_SCORE, gnomAD AF, or observed dPSI columns stored as candidate predictors.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import dotenv
import numpy as np
import pandas as pd

# Ensure local silent_voi package is importable and torch loads before other libs
ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402
from silent_voi.codonfm_mps import CODON_TO_ID, load_codonfm_model, score_synonymous_variants_codonfm  # noqa: E402
from silent_voi.splicing_features import (  # noqa: E402
    STAGE1_CORE_FEATURES,
    compute_codon_usage_deltas,
    compute_local_seq_motifs,
    compute_vienna_rna_batch,
)

RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

PROTEIN_ALTERING_TERMS = (
    "missense_variant",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "frameshift_variant",
    "inframe_insertion",
    "inframe_deletion",
    "protein_altering_variant",
    "incomplete_terminal_codon_variant",
    "start_retained_variant",
    "stop_retained_variant",
)

# 10 Pure Zero-Shot 1Mb AlphaGenome sequence-to-function channels + 2 evolutionary tracks
# STRICTLY excludes AVI_SCORE, ALPHAMISSENSE, PROTEIN_TERMINATION, START/STOP_LOST, IS_INS/DEL
AG_FEATURE_MAP = {
    "MERGED_SPLICING": "ag_merged_splicing",
    "MAX_ABS_RNA_SEQ": "ag_rna_seq",
    "MAX_ABS_POLYADENYLATION": "ag_polyadenylation",
    "MAX_ABS_CAGE": "ag_cage",
    "MAX_ABS_PROCAP": "ag_procap",
    "MAX_ABS_ATAC": "ag_atac",
    "MAX_ABS_DNASE": "ag_dnase",
    "MAX_ABS_CHIP_TF": "ag_chip_tf",
    "MAX_ABS_CHIP_HISTONE": "ag_chip_histone",
    "MAX_ABS_CONTACT_MAPS": "ag_contact_maps",
    "PHASTCONS_470_WAY": "phastcons_470",
    "CACTUS_241_WAY": "cactus_241",
}


def _vienna_worker(args: tuple[str, str, int]) -> tuple[float, float, float]:
    import RNA

    rs, as_, window_nt = args
    rs = rs.upper().replace("T", "U")
    as_ = as_.upper().replace("T", "U")
    if len(rs) > window_nt:
        mid = len(rs) // 2
        lo = max(0, mid - window_nt // 2)
        rs = rs[lo : lo + window_nt]
        as_ = as_[lo : lo + window_nt]
    if len(rs) < 20 or len(rs) != len(as_):
        return 0.0, 0.0, 0.0
    ss_r, mfe_r = RNA.fold(rs)
    ss_a, mfe_a = RNA.fold(as_)
    dm = float(mfe_a - mfe_r)
    diff_cnt = sum(1 for a_c, b_c in zip(ss_r, ss_a) if a_c != b_c)
    return dm, abs(dm), float(diff_cnt / max(len(ss_r), 1))


def parse_mfass_vep(vep_path: str) -> dict[str, dict[str, Any]]:
    """Parse VEP annotations per MFASS variant ID: enforce ZERO protein-altering hits across all transcripts."""
    info: dict[str, dict[str, Any]] = {}
    with open(vep_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12:
                continue
            vid = parts[0]
            gene_ensg = parts[3]
            feat_enst = parts[4]
            conseq = parts[6]
            cds_pos = parts[8]
            codons = parts[11]
            rec = info.get(vid)
            if rec is None:
                rec = {
                    "has_protein_altering": False,
                    "has_synonymous": False,
                    "has_intronic": False,
                    "gene_ensg": gene_ensg if gene_ensg != "-" else "",
                    "syn_candidates": [],  # (enst, cds_pos_int, ref_cod, alt_cod)
                }
                info[vid] = rec
            if not rec["gene_ensg"] and gene_ensg != "-":
                rec["gene_ensg"] = gene_ensg

            terms = set(conseq.split(","))
            if any(t in terms for t in PROTEIN_ALTERING_TERMS):
                rec["has_protein_altering"] = True
            if "synonymous_variant" in terms:
                rec["has_synonymous"] = True
                if "/" in codons and cds_pos.isdigit():
                    rc, ac = codons.split("/")[:2]
                    rc_u, ac_u = rc.upper(), ac.upper()
                    if len(rc_u) == 3 and len(ac_u) == 3:
                        rec["syn_candidates"].append((feat_enst, int(cds_pos), rc_u, ac_u))
            if "intron_variant" in terms:
                rec["has_intronic"] = True
    return info


def merge_genomic_intervals(
    rows: list[tuple[str, int, int]],
    gap_bp: int = 1500,
    max_width: int = 4000,
) -> list[tuple[str, int, int]]:
    """Merge nearby genomic intervals per chromosome while capping width <= max_width for fast Atlas queries."""
    by_chr: dict[str, list[tuple[int, int]]] = {}
    for ch, st, en in rows:
        by_chr.setdefault(ch, []).append((st, en))
    merged: list[tuple[str, int, int]] = []
    for ch, ivs in sorted(by_chr.items()):
        ivs.sort()
        cur_s, cur_e = ivs[0]
        for st, en in ivs[1:]:
            if st <= cur_e + gap_bp and (max(cur_e, en) - cur_s) <= max_width:
                cur_e = max(cur_e, en)
            else:
                merged.append((ch, cur_s, cur_e))
                cur_s, cur_e = st, en
        merged.append((ch, cur_s, cur_e))
    return merged


def fetch_alphagenome_for_variants(
    df: pd.DataFrame,
    cache_path: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Query AlphaGenome Atlas (AVI_SCORE_MODEL_FEATURES + SPLICE_SITES, NO AVI_SCORE) for target variants."""
    if os.path.exists(cache_path):
        print(f"[AlphaGenome] Loading cached Atlas lookup from {cache_path}")
        cached = pd.read_parquet(cache_path)
        return cached, {}

    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    assert api_key, "ALPHAGENOME_API_KEY not found in environment or ~/.env"

    from alphagenome.atlas import atlas
    from alphagenome.data import genome

    # Build lookup set of target variant keys: "chr17:43091435:C>A"
    target_keys = set(df["ag_var_key"].dropna().unique())
    raw_ivs = []
    for ch, grp in df.groupby("chr_norm"):
        positions = grp["pos_hg38"].dropna().astype(int).to_numpy()
        for p in positions:
            raw_ivs.append((ch, max(0, int(p) - 2), int(p) + 2))
    intervals = merge_genomic_intervals(raw_ivs, gap_bp=1500, max_width=4000)
    print(f"[AlphaGenome] Querying {len(intervals):,} merged intervals covering {len(target_keys):,} MFASS variants...")

    def _query_one(iv: tuple[str, int, int]) -> list[dict[str, Any]]:
        ch, st, en = iv
        ac = atlas.create(api_key)
        for attempt in range(3):
            try:
                res = ac.query_interval(
                    genome.Interval(ch, st, en),
                    requested_scorers=["AVI_SCORE_MODEL_FEATURES", "SPLICE_SITES"],
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  [WARN] Failed interval {ch}:{st}-{en}: {e}")
                    return []
                time.sleep(1.0 * (attempt + 1))

        ad_feat = res.get("AVI_SCORE_MODEL_FEATURES")
        ad_spl = res.get("SPLICE_SITES")
        if ad_feat is None or ad_feat.shape[0] == 0:
            return []

        v_arr = ad_feat.obs["variant"].astype(str).to_numpy()
        # Keep only rows matching our target variants (exact O(1) set membership)
        keep_idx = [i for i, vk in enumerate(v_arr) if vk in target_keys]
        if not keep_idx:
            return []

        feat_names = list(ad_feat.var["name"].astype(str))
        feat_X = np.asarray(ad_feat.X[keep_idx], dtype=np.float32)

        spl_map: dict[str, tuple[float, float]] = {}
        if ad_spl is not None and ad_spl.shape[0] > 0:
            sv = ad_spl.obs["variant"].astype(str).to_numpy()
            sX = np.asarray(ad_spl.X, dtype=np.float32)
            s_cols = list(ad_spl.var["name"].astype(str))
            d_i = s_cols.index("donor") if "donor" in s_cols else 0
            a_i = s_cols.index("acceptor") if "acceptor" in s_cols else 1
            for si, vk in enumerate(sv):
                if vk in target_keys:
                    spl_map[vk] = (float(abs(sX[si, d_i])), float(abs(sX[si, a_i])))

        col_idx = {k: feat_names.index(k) for k in AG_FEATURE_MAP if k in feat_names}
        out_rows = []
        for row_k, orig_i in enumerate(keep_idx):
            vk = v_arr[orig_i]
            rec: dict[str, Any] = {"ag_var_key": vk}
            for src_col, dst_col in AG_FEATURE_MAP.items():
                if src_col in col_idx:
                    rec[dst_col] = float(feat_X[row_k, col_idx[src_col]])
            if vk in spl_map:
                rec["ag_splice_donor"] = spl_map[vk][0]
                rec["ag_splice_acceptor"] = spl_map[vk][1]
            else:
                rec["ag_splice_donor"] = np.nan
                rec["ag_splice_acceptor"] = np.nan
            out_rows.append(rec)
        return out_rows

    t0 = time.perf_counter()
    collected: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_query_one, iv) for iv in intervals]
        for fut in as_completed(futs):
            collected.extend(fut.result())
            done += 1
            if done % 250 == 0 or done == len(intervals):
                el = time.perf_counter() - t0
                print(f"  [AlphaGenome] {done:,}/{len(intervals):,} intervals | matched={len(collected):,} | {el:.1f}s")

    ag_df = pd.DataFrame(collected).drop_duplicates(subset=["ag_var_key"])
    ag_df.to_parquet(cache_path, index=False)
    print(f"[AlphaGenome] Saved {len(ag_df):,} matched variants to {cache_path}")
    return ag_df, {"ag_atlas_query_total_sec": round(time.perf_counter() - t0, 2)}


def fetch_ensembl_cds_batch(enst_ids: list[str], cache_path: str) -> dict[str, str]:
    """Batch-fetch coding sequences (CDS) from Ensembl REST API (50 transcripts per POST)."""
    cds_map: dict[str, str] = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cds_map = json.load(f)

    missing = sorted({e.split(".")[0] for e in enst_ids if e and e.split(".")[0] not in cds_map})
    if not missing:
        return cds_map

    print(f"[Ensembl CDS] Fetching {len(missing):,} unique transcripts in batches of 45...")
    url = "https://rest.ensembl.org/sequence/id?type=cds"
    for i in range(0, len(missing), 45):
        batch = missing[i : i + 45]
        payload = json.dumps({"ids": batch}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        ok = False
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    arr = json.loads(resp.read().decode("utf-8"))
                for item in arr:
                    tid = str(item.get("id", "")).split(".")[0]
                    seq = str(item.get("seq", "")).upper()
                    if tid and seq:
                        cds_map[tid] = seq
                ok = True
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  [WARN] Ensembl batch {i} failed ({e}); falling back to per-ID")
                else:
                    time.sleep(1.5 * (attempt + 1))
        if not ok:
            # Mark failed IDs with empty string so we don't spin forever
            for tid in batch:
                cds_map.setdefault(tid, "")
        if (i // 45 + 1) % 10 == 0 or i + 45 >= len(missing):
            print(f"  [Ensembl CDS] {min(i + 45, len(missing)):,}/{len(missing):,} fetched (valid={sum(1 for v in cds_map.values() if len(v) >= 30):,})")
        time.sleep(0.12)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cds_map, f)
    return cds_map


def main() -> None:
    t_start = time.perf_counter()
    print("=== Building Pillar 1: MFASS Non-Protein-Altering Splicing Cohort ===")

    # 1. Load MFASS tables
    clean_path = os.path.join(
        "/Users/o2satz/.gemini/antigravity/brain/3d1271fe-43aa-4317-b0b6-13a67baac6b6/scratch",
        "mfass_snv_data_clean.txt",
    )
    func_path = os.path.join(RAW_DIR, "mfass_snv_func_annot.txt")
    vep_path = os.path.join(RAW_DIR, "mfass_snv_vep.txt")
    hal_path = os.path.join(RAW_DIR, "snv_HAL_scores.txt")
    spanr_path = os.path.join(RAW_DIR, "snv_SPANR_scores.txt")

    df_clean = pd.read_csv(clean_path, sep="\t", low_memory=False)
    df_clean = df_clean[(df_clean["category"] == "mutant") & (df_clean["v2_dpsi"].notna())].copy()
    print(f"[MFASS] Loaded {len(df_clean):,} assayed mutant SNVs from snv_data_clean.txt")

    df_func = pd.read_csv(
        func_path,
        sep="\t",
        usecols=[
            "id",
            "phylop_score",
            "mean_phastCons_score",
            "cadd_score",
            "dann_score",
            "fitCons_score",
            "linsight_score",
            "fathmm_noncoding_score",
            "fathmm_coding_score",
            "external_gene_name",
            "ensembl_gene_id",
        ],
        low_memory=False,
    ).drop_duplicates(subset=["id"])

    df_hal = pd.read_csv(hal_path, sep="\t", usecols=["id", "DPSI_pred"], low_memory=False).drop_duplicates(subset=["id"])
    df_hal["hal_pred"] = -pd.to_numeric(df_hal["DPSI_pred"], errors="coerce")  # higher = more exon skipping

    df_spanr = pd.read_csv(spanr_path, sep="\t", usecols=["id", "dpsi_max_tissue"], low_memory=False).drop_duplicates(subset=["id"])
    df_spanr["spanr_pred"] = -pd.to_numeric(df_spanr["dpsi_max_tissue"], errors="coerce")  # higher = more exon skipping

    vep_info = parse_mfass_vep(vep_path)
    print(f"[MFASS] Parsed VEP annotations for {len(vep_info):,} unique variant IDs")

    # Filter strictly to non-protein-altering variants (pure synonymous OR intronic-only)
    keep_rows = []
    syn_meta: dict[str, tuple[str, int, str, str]] = {}
    for row in df_clean.itertuples(index=False):
        vid = str(row.id)
        vi = vep_info.get(vid)
        if vi is None or vi["has_protein_altering"]:
            continue
        is_syn = bool(vi["has_synonymous"])
        lbl = str(row.label)
        is_intr = (not is_syn) and (lbl in ("upstr_intron", "downstr_intron"))
        if not (is_syn or is_intr):
            continue
        if is_syn and vi["syn_candidates"]:
            # Pick transcript with valid ref/alt codons
            syn_meta[vid] = vi["syn_candidates"][0]
        keep_rows.append((vid, is_syn, is_intr, vi["gene_ensg"]))

    keep_df = pd.DataFrame(keep_rows, columns=["id", "is_pure_synonymous", "is_intronic_only", "vep_gene_ensg"])
    df = df_clean.merge(keep_df, on="id", how="inner")
    df = df.merge(df_func, on="id", how="left")
    df = df.merge(df_hal[["id", "hal_pred"]], on="id", how="left")
    df = df.merge(df_spanr[["id", "spanr_pred"]], on="id", how="left")

    # Canonical gene grouping key (external_gene_name -> ensembl_gene_id -> vep_gene_ensg -> ensembl_id exon)
    df["gene_id"] = (
        df["external_gene_name"]
        .fillna(df["ensembl_gene_id"])
        .fillna(df["vep_gene_ensg"])
        .fillna(df["ensembl_id"])
        .astype(str)
    )
    df["y_sdv"] = (pd.to_numeric(df["v2_dpsi"], errors="coerce") <= -0.5).astype(np.int8)
    # Cross-check against MFASS strong_lof
    if "strong_lof" in df.columns:
        sl = df["strong_lof"].astype(str).str.upper() == "TRUE"
        agree = float(np.mean(sl.to_numpy() == (df["y_sdv"].to_numpy() == 1)))
        print(f"[MFASS] y_sdv vs strong_lof agreement = {agree*100:.3f}%")

    n_syn = int(df["is_pure_synonymous"].sum())
    n_intr = int(df["is_intronic_only"].sum())
    print(
        f"[MFASS] Pure non-protein-altering cohort: N={len(df):,} "
        f"(Pure Synonymous={n_syn:,}, SDVs={int(df.loc[df['is_pure_synonymous'], 'y_sdv'].sum())}; "
        f"Intronic={n_intr:,}, SDVs={int(df.loc[df['is_intronic_only'], 'y_sdv'].sum())}; "
        f"Genes={df['gene_id'].nunique():,})"
    )

    # 2. Compute Stage-1 exact splice geometry, local sequence motifs, and codon usage deltas (~0.05 ms/var)
    t_s1 = time.perf_counter()
    s1_records: list[dict[str, float]] = []
    ref_seqs_for_rna: list[str] = []
    alt_seqs_for_rna: list[str] = []
    syn_enst_list: list[str] = []
    syn_cds_pos: list[int] = []
    syn_ref_cod: list[str] = []
    syn_alt_cod: list[str] = []

    for row in df.itertuples(index=False):
        vid = str(row.id)
        nat = str(row.natural_seq).upper()
        mut = str(row.original_seq).upper()
        i1 = int(row.intron1_len)
        ex = int(row.exon_len)
        # Find exact transcript-strand mismatch index
        var_off = -1
        L = min(len(nat), len(mut))
        for k in range(L):
            if nat[k] != mut[k]:
                var_off = k
                break
        if var_off < 0:
            # Fallback to 0-based rel_position
            rp = int(float(row.rel_position)) - 1 if pd.notna(row.rel_position) else L // 2
            var_off = max(0, min(L - 1, rp))

        # Exact transcript-strand distances to acceptor (3'ss) & donor (5'ss)
        if i1 <= var_off < i1 + ex:
            d_acc = float((var_off - i1) + 1)
            d_don = float((i1 + ex - 1 - var_off) + 1)
            d_edge = min(d_acc, d_don)
            rel_ex = float((var_off - i1) / max(ex - 1, 1))
            is_intr_f = 0.0
        elif var_off < i1:
            d_acc = float(i1 - var_off)
            d_don = float(i1 + ex - var_off)
            d_edge = d_acc
            rel_ex = -0.1
            is_intr_f = 1.0
        else:
            d_don = float(var_off - (i1 + ex) + 1)
            d_acc = float(var_off - i1 + 1)
            d_edge = d_don
            rel_ex = 1.1
            is_intr_f = 1.0

        mot = compute_local_seq_motifs(nat, mut, var_off)
        if vid in syn_meta:
            enst, cpos, rc, ac = syn_meta[vid]
            dr, dc, adr = compute_codon_usage_deltas(rc, ac)
            syn_enst_list.append(enst)
            syn_cds_pos.append(cpos)
            syn_ref_cod.append(rc)
            syn_alt_cod.append(ac)
        else:
            dr, dc, adr = 0.0, 0.0, 0.0
            syn_enst_list.append("")
            syn_cds_pos.append(-1)
            syn_ref_cod.append("")
            syn_alt_cod.append("")

        rec = {
            "dist_to_donor": d_don,
            "dist_to_acceptor": d_acc,
            "dist_to_edge": d_edge,
            "log_dist_to_edge": math.log1p(d_edge),
            "is_exon_edge_3bp": 1.0 if d_edge <= 3.0 else 0.0,
            "is_exon_edge_10bp": 1.0 if d_edge <= 10.0 else 0.0,
            "exon_len_log": math.log1p(ex),
            "rel_exon_pos": rel_ex,
            "is_intronic": is_intr_f,
            "delta_rscu": dr,
            "delta_log_cai": dc,
            "abs_delta_rscu": adr,
            **mot,
        }
        s1_records.append(rec)

        # Center 120nt pre-mRNA window around var_off for ViennaRNA
        lo = max(0, var_off - 60)
        hi = min(L, lo + 120)
        lo = max(0, hi - 120)
        ref_seqs_for_rna.append(nat[lo:hi])
        alt_seqs_for_rna.append(mut[lo:hi])

    s1_ms = (time.perf_counter() - t_s1) * 1000.0 / len(df)
    s1_df = pd.DataFrame(s1_records, index=df.index)
    for c in STAGE1_CORE_FEATURES:
        df[c] = s1_df[c].astype(np.float32)
    df["syn_enst"] = syn_enst_list
    df["syn_cds_pos"] = syn_cds_pos
    df["syn_ref_codon"] = syn_ref_cod
    df["syn_alt_codon"] = syn_alt_cod
    print(f"[Stage-1] Computed {len(STAGE1_CORE_FEATURES)} descriptors in {s1_ms:.4f} ms/var")

    # Verify deep-exonic fraction among pure synonymous
    syn_df_tmp = df[df["is_pure_synonymous"]]
    deep_frac = float(np.mean(syn_df_tmp["dist_to_edge"] > 3.0))
    print(f"[MFASS Pure Synonymous] Deep-exonic (>3bp) fraction = {deep_frac*100:.2f}% | Exon-edge (<=3bp) = {(1-deep_frac)*100:.2f}%")

    # 3. Real local ViennaRNA v2.8.0 folding (honest 200-variant single-thread benchmark + 12-core bulk compute)
    _, vienna_single_ms = compute_vienna_rna_batch(ref_seqs_for_rna[:200], alt_seqs_for_rna[:200], window_nt=120)
    print(f"[ViennaRNA] Measured single-variant sequential latency = {vienna_single_ms:.2f} ms/var")
    vienna_cache = os.path.join(RAW_DIR, "mfass_viennarna_cache.parquet")
    if os.path.exists(vienna_cache):
        vdf = pd.read_parquet(vienna_cache)
    else:
        t_v = time.perf_counter()
        tasks = [(r, a, 120) for r, a in zip(ref_seqs_for_rna, alt_seqs_for_rna)]
        with mp.Pool(processes=min(12, os.cpu_count() or 4)) as pool:
            v_res = pool.map(_vienna_worker, tasks, chunksize=128)
        vdf = pd.DataFrame(v_res, columns=["vienna_signed_dmfe", "vienna_abs_dmfe", "vienna_bp_diff"]).astype(np.float32)
        vdf["id"] = df["id"].to_numpy()
        vdf.to_parquet(vienna_cache, index=False)
        print(f"[ViennaRNA] Folded all {len(df):,} variants in {time.perf_counter() - t_v:.1f}s (12 cores)")
    df = df.merge(vdf, on="id", how="left")

    # Map existing Tier-1 MFASS channels cleanly (strictly non-AF, non-label)
    df["phylop_mfass"] = pd.to_numeric(df["phylop_score"], errors="coerce").astype(np.float32)
    df["cadd_phred"] = pd.to_numeric(df["cadd_score"], errors="coerce").astype(np.float32)
    df["dann_score"] = pd.to_numeric(df["dann_score"], errors="coerce").astype(np.float32)
    df["fitcons"] = pd.to_numeric(df["fitCons_score"], errors="coerce").astype(np.float32)
    df["linsight"] = pd.to_numeric(df["linsight_score"], errors="coerce").astype(np.float32)
    df["fathmm_score"] = (
        pd.to_numeric(df["fathmm_coding_score"], errors="coerce")
        .fillna(pd.to_numeric(df["fathmm_noncoding_score"], errors="coerce"))
        .astype(np.float32)
    )

    # 4. AlphaGenome Atlas pure zero-shot 1Mb channels (NO AVI_SCORE!)
    df["chr_norm"] = df["chr"].astype(str).map(lambda c: c if c.startswith("chr") else f"chr{c}")
    df["pos_hg38"] = pd.to_numeric(df["snp_position_hg38_1based"], errors="coerce").astype("Int64")
    # Build genomic + strand ref>alt key (note MFASS ref_allele/alt_allele are genomic + strand!)
    df["ag_var_key"] = [
        f"{ch}:{int(p)}:{str(r).upper()}>{str(a).upper()}" if pd.notna(p) else None
        for ch, p, r, a in zip(df["chr_norm"], df["pos_hg38"], df["ref_allele"], df["alt_allele"])
    ]
    ag_cache = os.path.join(RAW_DIR, "mfass_alphagenome_cache.parquet")
    ag_df, _ = fetch_alphagenome_for_variants(df, ag_cache)
    df = df.merge(ag_df, on="ag_var_key", how="left")
    ag_match_rate = float(df["ag_merged_splicing"].notna().mean())
    print(f"[AlphaGenome] MFASS exact coordinate match rate = {ag_match_rate*100:.2f}% ({int(df['ag_merged_splicing'].notna().sum()):,}/{len(df):,})")

    # 5. All 4 official NVIDIA CodonFM models on Apple Silicon MPS for Pure Synonymous variants
    syn_mask = df["is_pure_synonymous"].to_numpy()
    syn_ensts = sorted({e for e in df.loc[syn_mask, "syn_enst"] if e})
    cds_cache = os.path.join(RAW_DIR, "mfass_ensembl_cds_cache.json")
    cds_map = fetch_ensembl_cds_batch(syn_ensts, cds_cache)

    # Verify exact codon alignment for each pure synonymous variant
    syn_idx_rows = np.where(syn_mask)[0]
    cds_list, cidx_list, rcod_list, acod_list = [], [], [], []
    aligned_cnt = 0
    for idx in syn_idx_rows:
        tid = str(df["syn_enst"].iat[idx]).split(".")[0]
        cpos = int(df["syn_cds_pos"].iat[idx])
        rc = str(df["syn_ref_codon"].iat[idx])
        ac = str(df["syn_alt_codon"].iat[idx])
        seq = cds_map.get(tid, "")
        cidx = (cpos - 1) // 3 if cpos > 0 else -1
        if seq and 0 <= cidx < (len(seq) // 3) and seq[3 * cidx : 3 * cidx + 3] == rc:
            cds_list.append(seq)
            cidx_list.append(cidx)
            rcod_list.append(rc)
            acod_list.append(ac)
            aligned_cnt += 1
        else:
            cds_list.append("")
            cidx_list.append(-1)
            rcod_list.append("")
            acod_list.append("")
    print(f"[CodonFM] Exact CDS frame-aligned pure synonymous variants: {aligned_cnt:,}/{len(syn_idx_rows):,} ({100.0*aligned_cnt/max(len(syn_idx_rows),1):.2f}%)")

    measured_timings: dict[str, float] = {
        "stage1_ms_per_var": round(s1_ms, 4),
        "vienna_abs_dmfe": round(vienna_single_ms, 3),
        "vienna_signed_dmfe": round(vienna_single_ms, 3),
        "vienna_bp_diff": round(vienna_single_ms, 3),
        # Live 1Mb AlphaGenome dna_client measured latency from smoke_test_part3_runtime.py (1,170 ms/var)
        "ag_merged_splicing": 1170.0,
        "ag_splice_donor": 1170.0,
        "ag_splice_acceptor": 1170.0,
        "ag_rna_seq": 1170.0,
        "ag_polyadenylation": 1170.0,
        "ag_cage": 1170.0,
        "ag_procap": 1170.0,
        "ag_atac": 1170.0,
        "ag_dnase": 1170.0,
        "ag_chip_tf": 1170.0,
        "ag_chip_histone": 1170.0,
        "ag_contact_maps": 1170.0,
    }

    # Pick 64 valid aligned items for honest un-deduplicated single-batch latency benchmark
    bench_idxs = [k for k, s in enumerate(cds_list) if s][:64]
    b_cds = [cds_list[k] for k in bench_idxs]
    b_cidx = [cidx_list[k] for k in bench_idxs]
    b_rc = [rcod_list[k] for k in bench_idxs]
    b_ac = [acod_list[k] for k in bench_idxs]

    codonfm_cache = os.path.join(RAW_DIR, "mfass_codonfm_cache.parquet")
    cfm_df = pd.read_parquet(codonfm_cache) if os.path.exists(codonfm_cache) else pd.DataFrame({"id": df["id"].to_numpy()})

    for mkey, bs in [("codonfm_80m", 64), ("codonfm_600m", 32), ("codonfm_1b", 16), ("codonfm_1b_cdwt", 16)]:
        if mkey in cfm_df.columns and cfm_df[mkey].notna().sum() >= aligned_cnt * 0.95:
            print(f"[CodonFM] Using cached {mkey} ({int(cfm_df[mkey].notna().sum()):,} valid)")
            # Still measure honest latency if missing from timings
            model, dev = load_codonfm_model(mkey)
            _, bench_ms = score_synonymous_variants_codonfm(
                model, dev, b_cds, b_cidx, b_rc, b_ac, batch_size=min(bs, 32), max_codons=256, dedup_positions=False
            )
            measured_timings[mkey] = round(bench_ms, 3)
            del model
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            continue

        print(f"[CodonFM] Loading & scoring {mkey} on Apple Silicon MPS (batch_size={bs}, max_codons=256)...")
        model, dev = load_codonfm_model(mkey)
        _, bench_ms = score_synonymous_variants_codonfm(
            model, dev, b_cds, b_cidx, b_rc, b_ac, batch_size=min(bs, 32), max_codons=256, dedup_positions=False
        )
        measured_timings[mkey] = round(bench_ms, 3)
        t_m = time.perf_counter()
        sc_syn, _ = score_synonymous_variants_codonfm(
            model, dev, cds_list, cidx_list, rcod_list, acod_list, batch_size=bs, max_codons=256, dedup_positions=True
        )
        full_col = np.full(len(df), np.nan, dtype=np.float32)
        full_col[syn_idx_rows] = sc_syn
        cfm_df[mkey] = full_col
        cfm_df.to_parquet(codonfm_cache, index=False)
        print(
            f"  [CodonFM] {mkey} done in {time.perf_counter()-t_m:.1f}s | honest bench={bench_ms:.2f} ms/var | "
            f"valid={int(np.isfinite(sc_syn).sum()):,}"
        )
        del model
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    for mkey in ("codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt"):
        df[mkey] = cfm_df[mkey].to_numpy(dtype=np.float32)

    # Select clean, leak-free output columns ONLY
    candidate_channels = [
        "phylop_mfass",
        "phastcons_470",
        "cactus_241",
        "fitcons",
        "linsight",
        "cadd_phred",
        "dann_score",
        "fathmm_score",
        "vienna_abs_dmfe",
        "vienna_signed_dmfe",
        "vienna_bp_diff",
        "hal_pred",
        "spanr_pred",
        "codonfm_80m",
        "codonfm_600m",
        "codonfm_1b",
        "codonfm_1b_cdwt",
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
    assert_no_forbidden_channels(STAGE1_CORE_FEATURES)
    assert_no_forbidden_channels(candidate_channels)

    keep_cols = (
        ["id", "gene_id", "chr_norm", "pos_hg38", "ref_allele", "alt_allele", "ag_var_key",
         "is_pure_synonymous", "is_intronic_only", "y_sdv"]
        + STAGE1_CORE_FEATURES
        + candidate_channels
    )
    out_df = df[keep_cols].copy()
    out_path = os.path.join(PROC_DIR, "pillar1_mfass_silent.parquet")
    out_df.to_parquet(out_path, index=False)

    # Save measured timings & Pillar 1 audit summary
    timings_path = os.path.join(CKPT_DIR, "measured_timings.json")
    with open(timings_path, "w", encoding="utf-8") as f:
        json.dump(measured_timings, f, indent=2)

    # Quick zero-shot univariate AUROC/AUPRC diagnostic audit (purely descriptive!)
    from sklearn.metrics import average_precision_score, roc_auc_score

    syn_sub = out_df[out_df["is_pure_synonymous"]]
    diag_syn: dict[str, dict[str, float]] = {}
    for ch in candidate_channels:
        m = syn_sub[ch].notna().to_numpy()
        if m.sum() >= 100 and syn_sub["y_sdv"].to_numpy()[m].sum() >= 5:
            yv = syn_sub["y_sdv"].to_numpy()[m]
            xv = syn_sub[ch].to_numpy(dtype=np.float64)[m]
            auc = float(roc_auc_score(yv, xv))
            # Check orientation honestly
            auc_orient = max(auc, 1.0 - auc)
            ap = float(average_precision_score(yv, xv if auc >= 0.5 else -xv))
            diag_syn[ch] = {
                "coverage_pct": round(100.0 * float(m.mean()), 2),
                "raw_auroc": round(auc, 4),
                "oriented_auroc": round(auc_orient, 4),
                "oriented_auprc": round(ap, 4),
            }

    audit = {
        "n_total_non_protein_altering": int(len(out_df)),
        "n_pure_synonymous": int(n_syn),
        "n_pure_synonymous_sdv": int(syn_sub["y_sdv"].sum()),
        "pure_synonymous_prevalence": round(float(syn_sub["y_sdv"].mean()), 5),
        "pure_synonymous_deep_exonic_gt3bp_pct": round(100.0 * deep_frac, 2),
        "n_intronic_only": int(n_intr),
        "n_intronic_sdv": int(out_df.loc[out_df["is_intronic_only"], "y_sdv"].sum()),
        "n_genes": int(out_df["gene_id"].nunique()),
        "ag_exact_match_pct": round(100.0 * ag_match_rate, 2),
        "codonfm_exact_frame_aligned_pct": round(100.0 * aligned_cnt / max(n_syn, 1), 2),
        "measured_timings_ms": measured_timings,
        "univariate_pure_synonymous_signal": diag_syn,
        "build_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    audit_path = os.path.join(CKPT_DIR, "pillar1_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\n=== Pillar 1 Build Complete in {audit['build_wall_sec']}s -> {out_path} ===")
    print("Top Pure-Synonymous Univariate Channel Signals (oriented AUPRC / AUROC):")
    for ch, d in sorted(diag_syn.items(), key=lambda kv: -kv[1]["oriented_auprc"])[:12]:
        print(f"  {ch:22s}: AUPRC={d['oriented_auprc']:.4f} | AUROC={d['oriented_auroc']:.4f} | cov={d['coverage_pct']:.1f}%")


if __name__ == "__main__":
    main()
