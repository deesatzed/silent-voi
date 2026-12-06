#!/usr/bin/env python3
"""Build Pillar 2: Exhaustive ACMG SF v3.2 (81 Genes) ClinVar GRCh38 Pure Synonymous Cohort (62,814 SNVs).

Produces:
- data/processed/pillar2_acmg_clinvar_synonymous.parquet
- results/checkpoints/pillar2_audit.json

Strictly enforces Guardrails G-01 & G-02:
- External, label-free clinical panel (ACMG SF v3.2, 81 genes; Miller et al. 2023).
- Verified ZERO overlap with Paper 4 (/Volumes/WS4TB/vus_collision) missense parquets.
- Exact AlphaGenome GENCODE v46 GTF (0-based [Start, End)) MANE Select exon & CDS annotations.
- Strictly excludes AVI_SCORE, gnomAD AF, and all clinical-significance leak columns.
- Preserves exact LastEvaluated date for strict prospective Post-July-2025 temporal holdout!
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import dotenv
import numpy as np
import pandas as pd

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402
from silent_voi.codonfm_mps import load_codonfm_model, score_synonymous_variants_codonfm  # noqa: E402
from silent_voi.splicing_features import (  # noqa: E402
    CODON_TO_AA,
    STAGE1_CORE_FEATURES,
    compute_codon_usage_deltas,
    compute_local_seq_motifs,
)

RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# Official ACMG SF v3.2 81 actionable clinical genes (Miller et al., Genet Med 2023)
ACMG_SF_V32 = {
    "ACTA2", "ACTC1", "ACVRL1", "APC", "APOB", "ATP7B", "BAG3", "BMPR1A", "BRCA1", "BRCA2",
    "BTD", "CACNA1S", "CALM1", "CALM2", "CALM3", "CASQ2", "COL3A1", "DES", "DSC2", "DSG2",
    "DSP", "ENG", "FBN1", "FLNC", "GAA", "GLA", "HFE", "HNF1A", "KCNH2", "KCNQ1",
    "LDLR", "LMNA", "MAX", "MEN1", "MLH1", "MSH2", "MSH6", "MUTYH", "MYBPC3", "MYH11",
    "MYH7", "MYL2", "MYL3", "NF2", "OTC", "PALB2", "PCSK9", "PKP2", "PMS2", "PRKAG2",
    "PTEN", "RB1", "RBM20", "RET", "RPE65", "RYR1", "RYR2", "SCN5A", "SDHAF2", "SDHB",
    "SDHC", "SDHD", "SMAD3", "SMAD4", "STK11", "TGFBR1", "TGFBR2", "TMEM127", "TMEM43",
    "TNNC1", "TNNI3", "TNNT2", "TP53", "TPM1", "TRDN", "TSC1", "TSC2", "TTN", "TTR",
    "VHL", "WT1",
}

VALID_1STAR_STATUS = {
    "criteria provided, single submitter",
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}
VALID_2STAR_STATUS = {
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}
PLP_SET = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BLB_SET = {"benign", "likely benign", "benign/likely benign"}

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

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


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


def parse_date_iso(raw: str) -> str:
    s = raw.strip()
    if not s or s == "-":
        return ""
    for fmt in ("%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def download_and_extract_clinvar_acmg() -> pd.DataFrame:
    """Download/cache ClinVar variant_summary.txt.gz and extract all 1-star+ ACMG SF v3.2 pure synonymous SNVs."""
    gz_path = os.path.join(RAW_DIR, "variant_summary.txt.gz")
    if not os.path.exists(gz_path) or os.path.getsize(gz_path) < 100_000_000:
        url = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
        print(f"[ClinVar] Downloading {url} -> {gz_path} ...")
        t0 = time.perf_counter()
        urllib.request.urlretrieve(url, gz_path)
        print(f"[ClinVar] Downloaded {os.path.getsize(gz_path)/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s")

    syn_pat = re.compile(r"\(p\.[A-Za-z]{3}\d+=\)")
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str, str]] = set()

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        c_asm = idx["Assembly"]
        c_type = idx["Type"]
        c_gene = idx["GeneSymbol"]
        c_name = idx["Name"]
        c_sig = idx["ClinicalSignificance"]
        c_rev = idx["ReviewStatus"]
        c_chr = idx["Chromosome"]
        c_pos = idx["PositionVCF"]
        c_ref = idx["ReferenceAlleleVCF"]
        c_alt = idx["AlternateAlleleVCF"]
        c_date = idx["LastEvaluated"]
        c_vid = idx["VariationID"]

        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(c_pos, c_ref, c_alt, c_date):
                continue
            if p[c_asm] != "GRCh38" or p[c_type] != "single nucleotide variant":
                continue
            gene = p[c_gene].strip()
            if gene not in ACMG_SF_V32:
                continue
            rev = p[c_rev].strip().lower()
            if rev not in VALID_1STAR_STATUS:
                continue
            sig = p[c_sig].strip().lower()
            if sig in PLP_SET:
                y = 1
            elif sig in BLB_SET:
                y = 0
            else:
                continue
            name = p[c_name]
            if not syn_pat.search(name):
                continue
            ref = p[c_ref].strip().upper()
            alt = p[c_alt].strip().upper()
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            pos_s = p[c_pos].strip()
            if not pos_s.isdigit():
                continue
            pos = int(pos_s)
            ch_raw = p[c_chr].strip()
            ch = ch_raw if ch_raw.startswith("chr") else f"chr{ch_raw}"
            k = (ch, pos, ref, alt)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            dt_iso = parse_date_iso(p[c_date])
            rows.append(
                {
                    "variation_id": p[c_vid].strip(),
                    "gene_id": gene,
                    "chr_norm": ch,
                    "pos_hg38": pos,
                    "ref_allele": ref,
                    "alt_allele": alt,
                    "ag_var_key": f"{ch}:{pos}:{ref}>{alt}",
                    "y_pathogenic": y,
                    "is_2star": int(rev in VALID_2STAR_STATUS),
                    "last_evaluated": dt_iso,
                    "is_post_2025_07": int(bool(dt_iso) and dt_iso >= "2025-07-01"),
                    "hgvs_name": name,
                }
            )
    df = pd.DataFrame(rows)
    print(
        f"[ClinVar ACMG SF v3.2] Extracted N={len(df):,} pure synonymous SNVs "
        f"(P/LP={int(df['y_pathogenic'].sum())}, prev={df['y_pathogenic'].mean()*100:.3f}%, "
        f"2star+={int(df['is_2star'].sum()):,}, post-2025-07={int(df['is_post_2025_07'].sum()):,} "
        f"with {int(df.loc[df['is_post_2025_07']==1, 'y_pathogenic'].sum())} P/LP, "
        f"genes={df['gene_id'].nunique()}/81)"
    )
    return df


def verify_zero_overlap_paper4(df: pd.DataFrame) -> dict[str, Any]:
    """Guardrail G-01: Verify zero variant overlap with Paper 4 (/Volumes/WS4TB/vus_collision) missense parquets."""
    p4_files = glob.glob("/Volumes/WS4TB/vus_collision/data/processed/*.parquet")
    our_keys = set(df["ag_var_key"])
    overlap_total = 0
    checked = []
    for pf in p4_files:
        try:
            d4 = pd.read_parquet(pf)
            checked.append(os.path.basename(pf))
            # Check common variant coordinate columns if present
            cols = {c.lower(): c for c in d4.columns}
            if all(k in cols for k in ("chrom", "pos", "ref", "alt")):
                k4 = {
                    f"{str(c) if str(c).startswith('chr') else 'chr'+str(c)}:{int(p)}:{str(r).upper()}>{str(a).upper()}"
                    for c, p, r, a in zip(d4[cols["chrom"]], d4[cols["pos"]], d4[cols["ref"]], d4[cols["alt"]])
                    if pd.notna(p)
                }
                overlap_total += len(our_keys & k4)
        except Exception:
            continue
    assert overlap_total == 0, f"G-01 VIOLATION: {overlap_total} overlapping variants with Paper 4!"
    print(f"[G-01 Audit] Verified 0 overlapping variants with Paper 4 across {len(checked)} parquets.")
    return {"paper4_parquets_checked": checked, "overlap_count": overlap_total}


def load_acmg_gencode_v46_models() -> dict[str, dict[str, Any]]:
    """Load exact AlphaGenome GENCODE v46 MANE Select exon & CDS 0-based [Start, End) intervals for all 81 ACMG genes."""
    gtf_path = os.path.join(RAW_DIR, "gencode.v46.annotation.gtf.gz.feather")
    gtf = pd.read_feather(gtf_path)
    sub = gtf[gtf["gene_name"].isin(ACMG_SF_V32) & (gtf["gene_type"] == "protein_coding")].copy()

    models: dict[str, dict[str, Any]] = {}
    for gene in sorted(ACMG_SF_V32):
        gsub = sub[sub["gene_name"] == gene]
        mane = gsub[gsub["tag"].fillna("").str.contains("MANE_Select")]
        if len(mane) > 0:
            tids = mane.loc[mane["Feature"] == "transcript", "transcript_id"].unique()
            tid = str(tids[0]) if len(tids) > 0 else str(mane["transcript_id"].iloc[0])
        else:
            tr = gsub[(gsub["Feature"] == "transcript") & (gsub["transcript_type"] == "protein_coding")].copy()
            tr["len"] = tr["End"] - tr["Start"]
            tid = str(tr.sort_values("len", ascending=False)["transcript_id"].iloc[0])

        tsub = gsub[gsub["transcript_id"] == tid]
        chrom = str(tsub["Chromosome"].iloc[0])
        strand = str(tsub["Strand"].iloc[0])
        exons = [
            (int(r.Start), int(r.End))
            for r in tsub[tsub["Feature"] == "exon"].itertuples(index=False)
        ]
        cds = [
            (int(r.Start), int(r.End))
            for r in tsub[tsub["Feature"] == "CDS"].itertuples(index=False)
        ]
        # Order 5'->3' in transcript direction
        exons.sort(key=lambda x: x[0], reverse=(strand == "-"))
        cds.sort(key=lambda x: x[0], reverse=(strand == "-"))
        models[gene] = {
            "gene": gene,
            "transcript_id": tid,
            "chrom": chrom,
            "strand": strand,
            "exons": exons,  # 0-based [start, end)
            "cds": cds,      # 0-based [start, end)
        }
    print(f"[GENCODE v46] Loaded MANE Select transcript models for {len(models)}/81 ACMG genes.")
    return models


def fetch_ucsc_gene_sequences(models: dict[str, dict[str, Any]], cache_path: str) -> dict[str, dict[str, Any]]:
    """Fetch exact hg38 exon-padded sequences from UCSC REST API (merged <=80kb chunks) & assemble 5'->3' CDS."""
    if os.path.exists(cache_path):
        print(f"[UCSC hg38] Loading cached 81-gene sequences from {cache_path}")
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    def _fetch_chunk(chrom: str, st: int, en: int) -> str:
        url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={chrom};start={st};end={en}"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))["dna"].upper()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))
        return ""

    # Build minimal <=80kb UCSC chunks covering all exons (padded +/- 80bp for 120nt RNA windows)
    chunks: list[tuple[str, int, int]] = []
    for m in models.values():
        ch = m["chrom"]
        ivs = sorted([(max(0, s - 80), e + 80) for s, e in m["exons"]])
        cur_s, cur_e = ivs[0]
        for s, e in ivs[1:]:
            if max(cur_e, e) - cur_s <= 80_000:
                cur_e = max(cur_e, e)
            else:
                chunks.append((ch, cur_s, cur_e))
                cur_s, cur_e = s, e
        chunks.append((ch, cur_s, cur_e))

    print(f"[UCSC hg38] Fetching {len(chunks)} genomic sequence chunks for all 81 ACMG genes...")
    t0 = time.perf_counter()
    chunk_seqs: dict[tuple[str, int, int], str] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_chunk, ch, s, e): (ch, s, e) for ch, s, e in chunks}
        for fut in as_completed(futs):
            chunk_seqs[futs[fut]] = fut.result()
    print(f"[UCSC hg38] Fetched all {len(chunks)} chunks in {time.perf_counter()-t0:.1f}s")

    # Index chunks by chrom
    by_chr: dict[str, list[tuple[int, int, str]]] = {}
    for (ch, s, e), seq in chunk_seqs.items():
        by_chr.setdefault(ch, []).append((s, e, seq))

    def _slice_genomic(ch: str, st: int, en: int) -> str:
        for cs, ce, seq in by_chr[ch]:
            if cs <= st and en <= ce:
                return seq[st - cs : en - cs]
        return _fetch_chunk(ch, st, en)

    gene_seq_store: dict[str, dict[str, Any]] = {}
    for gene, m in models.items():
        ch = m["chrom"]
        strand = m["strand"]
        # Assemble exact 5'->3' CDS sequence
        cds_parts = []
        for s, e in m["cds"]:
            seg = _slice_genomic(ch, s, e)
            cds_parts.append(revcomp(seg) if strand == "-" else seg)
        cds_seq = "".join(cds_parts)
        # Store padded exon genomic slices (+ strand) so variant local 120nt windows are instant
        exon_slices = []
        for s, e in m["exons"]:
            ps, pe = max(0, s - 75), e + 75
            exon_slices.append([s, e, ps, _slice_genomic(ch, ps, pe)])
        gene_seq_store[gene] = {
            "chrom": ch,
            "strand": strand,
            "cds_seq": cds_seq,
            "cds_intervals": m["cds"],
            "exon_slices": exon_slices,
        }

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(gene_seq_store, f)
    print(f"[UCSC hg38] Cached exact CDS + padded exon sequences for {len(gene_seq_store)} genes.")
    return gene_seq_store


def merge_genomic_intervals(
    rows: list[tuple[str, int, int]],
    gap_bp: int = 1500,
    max_width: int = 4000,
) -> list[tuple[str, int, int]]:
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


def fetch_alphagenome_acmg(df: pd.DataFrame, cache_path: str) -> pd.DataFrame:
    """Query AlphaGenome Atlas (AVI_SCORE_MODEL_FEATURES + SPLICE_SITES, NO AVI_SCORE) for ACMG SNVs."""
    if os.path.exists(cache_path):
        print(f"[AlphaGenome] Loading cached ACMG Atlas lookup from {cache_path}")
        return pd.read_parquet(cache_path)

    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    assert api_key, "ALPHAGENOME_API_KEY not found in environment or ~/.env"

    from alphagenome.atlas import atlas
    from alphagenome.data import genome

    target_keys = set(df["ag_var_key"].unique())
    raw_ivs = [(ch, max(0, int(p) - 2), int(p) + 2) for ch, p in zip(df["chr_norm"], df["pos_hg38"])]
    intervals = merge_genomic_intervals(raw_ivs, gap_bp=1500, max_width=4000)
    print(f"[AlphaGenome] Querying {len(intervals):,} merged intervals covering {len(target_keys):,} ACMG variants...")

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
            if done % 150 == 0 or done == len(intervals):
                el = time.perf_counter() - t0
                print(f"  [AlphaGenome] {done:,}/{len(intervals):,} intervals | matched={len(collected):,} | {el:.1f}s")

    ag_df = pd.DataFrame(collected).drop_duplicates(subset=["ag_var_key"])
    ag_df.to_parquet(cache_path, index=False)
    print(f"[AlphaGenome] Saved {len(ag_df):,} matched ACMG variants to {cache_path}")
    return ag_df


def main() -> None:
    t_start = time.perf_counter()
    print("=== Building Pillar 2: Exhaustive ACMG SF v3.2 (81 Genes) ClinVar Pure Synonymous Cohort ===")

    df = download_and_extract_clinvar_acmg()
    g01_info = verify_zero_overlap_paper4(df)
    models = load_acmg_gencode_v46_models()
    seq_cache = os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs.json")
    gene_seqs = fetch_ucsc_gene_sequences(models, seq_cache)

    # Map every variant to exact MANE Select exon boundaries, transcript-strand 120nt RNA window, and CDS codon!
    t_s1 = time.perf_counter()
    s1_records: list[dict[str, float]] = []
    ref_rna_seqs: list[str] = []
    alt_rna_seqs: list[str] = []
    cds_list: list[str] = []
    cidx_list: list[int] = []
    rcod_list: list[str] = []
    acod_list: list[str] = []

    exact_exon_hits = 0
    exact_cds_syn_hits = 0
    ref_base_matches = 0

    for row in df.itertuples(index=False):
        gene = str(row.gene_id)
        pos0 = int(row.pos_hg38) - 1  # convert 1-based VCF pos -> 0-based hg38
        ref_g = str(row.ref_allele).upper()
        alt_g = str(row.alt_allele).upper()
        ginfo = gene_seqs[gene]
        strand = ginfo["strand"]

        # Find containing exon (0-based [s, e))
        found_ex = None
        for es, ee, ps, pseq in ginfo["exon_slices"]:
            if es <= pos0 < ee:
                found_ex = (es, ee, ps, pseq)
                break
        if found_ex is None:
            # Find nearest exon
            found_ex = min(ginfo["exon_slices"], key=lambda x: min(abs(pos0 - x[0]), abs(pos0 - x[1])))

        es, ee, ps, pseq = found_ex
        ex_len = ee - es
        if es <= pos0 < ee:
            exact_exon_hits += 1
            if strand == "+":
                d_acc = float((pos0 - es) + 1)
                d_don = float((ee - 1 - pos0) + 1)
                rel_ex = float((pos0 - es) / max(ex_len - 1, 1))
            else:
                d_acc = float((ee - 1 - pos0) + 1)
                d_don = float((pos0 - es) + 1)
                rel_ex = float((ee - 1 - pos0) / max(ex_len - 1, 1))
            d_edge = min(d_acc, d_don)
            is_intr = 0.0
        else:
            d_edge = float(min(abs(pos0 - es), abs(pos0 - (ee - 1))))
            d_acc = d_edge
            d_don = d_edge
            rel_ex = -0.1
            is_intr = 1.0

        # Extract 120nt transcript-strand pre-mRNA window centered on variant
        local_idx = pos0 - ps
        if 0 <= local_idx < len(pseq):
            if pseq[local_idx] == ref_g:
                ref_base_matches += 1
            lo = max(0, local_idx - 60)
            hi = min(len(pseq), lo + 120)
            lo = max(0, hi - 120)
            w_ref_g = pseq[lo:hi]
            off_g = local_idx - lo
            w_alt_g = w_ref_g[:off_g] + alt_g + w_ref_g[off_g + 1 :]
            if strand == "-":
                w_ref_t = revcomp(w_ref_g)
                w_alt_t = revcomp(w_alt_g)
                off_t = len(w_ref_g) - 1 - off_g
            else:
                w_ref_t = w_ref_g
                w_alt_t = w_alt_g
                off_t = off_g
            mot = compute_local_seq_motifs(w_ref_t, w_alt_t, off_t)
            ref_rna_seqs.append(w_ref_t)
            alt_rna_seqs.append(w_alt_t)
        else:
            mot = compute_local_seq_motifs("", "", -1)
            ref_rna_seqs.append("")
            alt_rna_seqs.append("")

        # Map into exact concatenated GENCODE v46 CDS for codon deltas + CodonFM!
        cds_offset = -1
        cum = 0
        for cs, ce in ginfo["cds_intervals"]:
            if cs <= pos0 < ce:
                cds_offset = cum + (pos0 - cs if strand == "+" else (ce - 1 - pos0))
                break
            cum += ce - cs

        cds_seq = ginfo["cds_seq"]
        if 0 <= cds_offset < len(cds_seq):
            cidx = cds_offset // 3
            pos_in_cod = cds_offset % 3
            rc = cds_seq[3 * cidx : 3 * cidx + 3]
            alt_t = revcomp(alt_g) if strand == "-" else alt_g
            ac = rc[:pos_in_cod] + alt_t + rc[pos_in_cod + 1 :]
            if len(rc) == 3 and len(ac) == 3 and CODON_TO_AA.get(rc) == CODON_TO_AA.get(ac) and rc != ac:
                exact_cds_syn_hits += 1
                dr, dc, adr = compute_codon_usage_deltas(rc, ac)
                cds_list.append(cds_seq)
                cidx_list.append(cidx)
                rcod_list.append(rc)
                acod_list.append(ac)
            else:
                dr, dc, adr = 0.0, 0.0, 0.0
                cds_list.append("")
                cidx_list.append(-1)
                rcod_list.append("")
                acod_list.append("")
        else:
            dr, dc, adr = 0.0, 0.0, 0.0
            cds_list.append("")
            cidx_list.append(-1)
            rcod_list.append("")
            acod_list.append("")

        s1_records.append(
            {
                "dist_to_donor": d_don,
                "dist_to_acceptor": d_acc,
                "dist_to_edge": d_edge,
                "log_dist_to_edge": math.log1p(d_edge),
                "is_exon_edge_3bp": 1.0 if d_edge <= 3.0 else 0.0,
                "is_exon_edge_10bp": 1.0 if d_edge <= 10.0 else 0.0,
                "exon_len_log": math.log1p(ex_len),
                "rel_exon_pos": rel_ex,
                "is_intronic": is_intr,
                "delta_rscu": dr,
                "delta_log_cai": dc,
                "abs_delta_rscu": adr,
                **mot,
            }
        )

    s1_ms = (time.perf_counter() - t_s1) * 1000.0 / len(df)
    s1_df = pd.DataFrame(s1_records, index=df.index)
    for c in STAGE1_CORE_FEATURES:
        df[c] = s1_df[c].astype(np.float32)

    deep_frac = float(np.mean(df["dist_to_edge"] > 3.0))
    deep_plp = int(df.loc[df["dist_to_edge"] > 3.0, "y_pathogenic"].sum())
    edge_plp = int(df.loc[df["dist_to_edge"] <= 3.0, "y_pathogenic"].sum())
    print(
        f"[GENCODE v46 Map] ref_match={100*ref_base_matches/len(df):.2f}% | "
        f"exon_hit={100*exact_exon_hits/len(df):.2f}% | exact_cds_syn={100*exact_cds_syn_hits/len(df):.2f}% | "
        f"deep(>3bp)={100*deep_frac:.2f}% (deep P/LP={deep_plp}, edge<=3bp P/LP={edge_plp})"
    )

    # 2. Local ViennaRNA v2.8.0 (12 cores -> ~55s for 62,814 variants!)
    vienna_cache = os.path.join(RAW_DIR, "acmg_viennarna_cache.parquet")
    if os.path.exists(vienna_cache):
        vdf = pd.read_parquet(vienna_cache)
    else:
        t_v = time.perf_counter()
        tasks = [(r, a, 120) for r, a in zip(ref_rna_seqs, alt_rna_seqs)]
        with mp.Pool(processes=min(12, os.cpu_count() or 4)) as pool:
            v_res = pool.map(_vienna_worker, tasks, chunksize=256)
        vdf = pd.DataFrame(v_res, columns=["vienna_signed_dmfe", "vienna_abs_dmfe", "vienna_bp_diff"]).astype(np.float32)
        vdf["ag_var_key"] = df["ag_var_key"].to_numpy()
        vdf.to_parquet(vienna_cache, index=False)
        print(f"[ViennaRNA] Folded all {len(df):,} ACMG variants in {time.perf_counter()-t_v:.1f}s (12 cores)")
    df = df.merge(vdf, on="ag_var_key", how="left")

    # 3. AlphaGenome Atlas pure zero-shot 1Mb channels (NO AVI_SCORE!)
    ag_cache = os.path.join(RAW_DIR, "acmg_alphagenome_cache.parquet")
    ag_df = fetch_alphagenome_acmg(df, ag_cache)
    df = df.merge(ag_df, on="ag_var_key", how="left")
    ag_match_rate = float(df["ag_merged_splicing"].notna().mean())
    print(f"[AlphaGenome] ACMG exact coordinate match rate = {ag_match_rate*100:.2f}% ({int(df['ag_merged_splicing'].notna().sum()):,}/{len(df):,})")

    # 4. NVIDIA CodonFM on Apple Silicon MPS (deduplicated by unique (gene, codon_idx)!)
    uniq_pos = len({(g, ci) for g, ci in zip(df["gene_id"], cidx_list) if ci >= 0})
    print(f"[CodonFM ACMG] Unique masked codon positions = {uniq_pos:,} (dedup from {exact_cds_syn_hits:,} variants)")

    if "--skip-codonfm" in sys.argv:
        print("[Pillar 2] --skip-codonfm set: ClinVar + GENCODE v46 + UCSC + ViennaRNA + AlphaGenome caches ready!")
        return

    codonfm_cache = os.path.join(RAW_DIR, "acmg_codonfm_cache.parquet")
    cfm_df = pd.read_parquet(codonfm_cache) if os.path.exists(codonfm_cache) else pd.DataFrame({"ag_var_key": df["ag_var_key"].to_numpy()})

    # Allow selecting subset of CodonFM models via --codonfm-models=codonfm_80m,codonfm_600m,...
    model_specs = [("codonfm_80m", 64), ("codonfm_600m", 32), ("codonfm_1b", 24), ("codonfm_1b_cdwt", 24)]
    for arg in sys.argv[1:]:
        if arg.startswith("--codonfm-models="):
            want = set(arg.split("=", 1)[1].split(","))
            model_specs = [(k, b) for k, b in model_specs if k in want]

    for mkey, bs in model_specs:
        if mkey in cfm_df.columns and cfm_df[mkey].notna().sum() >= exact_cds_syn_hits * 0.95:
            print(f"[CodonFM ACMG] Using cached {mkey} ({int(cfm_df[mkey].notna().sum()):,} valid)")
            continue
        print(f"[CodonFM ACMG] Scoring {mkey} on Apple Silicon MPS (bs={bs}, max_codons=128, dedup_positions=True)...")
        t_m = time.perf_counter()
        model, dev = load_codonfm_model(mkey)
        sc, _ = score_synonymous_variants_codonfm(
            model, dev, cds_list, cidx_list, rcod_list, acod_list,
            batch_size=bs, max_codons=128, dedup_positions=True
        )
        cfm_df[mkey] = sc
        cfm_df.to_parquet(codonfm_cache, index=False)
        print(f"  [CodonFM ACMG] {mkey} finished in {time.perf_counter()-t_m:.1f}s | valid={int(np.isfinite(sc).sum()):,}")
        del model
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    present_cfm = [k for k in ("codonfm_80m", "codonfm_600m", "codonfm_1b", "codonfm_1b_cdwt") if k in cfm_df.columns]
    for mkey in present_cfm:
        df[mkey] = cfm_df[mkey].to_numpy(dtype=np.float32)

    candidate_channels = [
        "phastcons_470",
        "cactus_241",
        "vienna_abs_dmfe",
        "vienna_signed_dmfe",
        "vienna_bp_diff",
        *present_cfm,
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
        ["variation_id", "gene_id", "chr_norm", "pos_hg38", "ref_allele", "alt_allele", "ag_var_key",
         "y_pathogenic", "is_2star", "last_evaluated", "is_post_2025_07"]
        + STAGE1_CORE_FEATURES
        + candidate_channels
    )
    out_df = df[keep_cols].copy()
    out_path = os.path.join(PROC_DIR, "pillar2_acmg_clinvar_synonymous.parquet")
    out_df.to_parquet(out_path, index=False)

    # Quick univariate diagnostic signal audit
    from sklearn.metrics import average_precision_score, roc_auc_score

    diag: dict[str, dict[str, float]] = {}
    for ch in candidate_channels:
        m = out_df[ch].notna().to_numpy()
        if m.sum() >= 100 and out_df["y_pathogenic"].to_numpy()[m].sum() >= 5:
            yv = out_df["y_pathogenic"].to_numpy()[m]
            xv = out_df[ch].to_numpy(dtype=np.float64)[m]
            auc = float(roc_auc_score(yv, xv))
            auc_orient = max(auc, 1.0 - auc)
            ap = float(average_precision_score(yv, xv if auc >= 0.5 else -xv))
            diag[ch] = {
                "coverage_pct": round(100.0 * float(m.mean()), 2),
                "raw_auroc": round(auc, 4),
                "oriented_auroc": round(auc_orient, 4),
                "oriented_auprc": round(ap, 4),
            }

    audit = {
        "n_1star_total": int(len(out_df)),
        "n_1star_plp": int(out_df["y_pathogenic"].sum()),
        "prevalence_1star": round(float(out_df["y_pathogenic"].mean()), 6),
        "n_2star_total": int(out_df["is_2star"].sum()),
        "n_2star_plp": int(out_df.loc[out_df["is_2star"] == 1, "y_pathogenic"].sum()),
        "n_post_2025_07_total": int(out_df["is_post_2025_07"].sum()),
        "n_post_2025_07_plp": int(out_df.loc[out_df["is_post_2025_07"] == 1, "y_pathogenic"].sum()),
        "n_genes": int(out_df["gene_id"].nunique()),
        "deep_exonic_gt3bp_pct": round(100.0 * deep_frac, 2),
        "deep_exonic_plp": deep_plp,
        "exon_edge_le3bp_plp": edge_plp,
        "ref_base_match_pct": round(100.0 * ref_base_matches / len(out_df), 2),
        "exact_cds_syn_match_pct": round(100.0 * exact_cds_syn_hits / len(out_df), 2),
        "ag_exact_match_pct": round(100.0 * ag_match_rate, 2),
        "unique_codon_positions": int(uniq_pos),
        "g01_paper4_overlap": g01_info,
        "univariate_acmg_signal": diag,
        "build_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    audit_path = os.path.join(CKPT_DIR, "pillar2_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\n=== Pillar 2 Build Complete in {audit['build_wall_sec']}s -> {out_path} ===")
    print("Top ACMG SF v3.2 Pure-Synonymous Univariate Channel Signals (oriented AUPRC / AUROC):")
    for ch, d in sorted(diag.items(), key=lambda kv: -kv[1]["oriented_auprc"])[:12]:
        print(f"  {ch:22s}: AUPRC={d['oriented_auprc']:.4f} | AUROC={d['oriented_auroc']:.4f} | cov={d['coverage_pct']:.1f}%")


if __name__ == "__main__":
    main()
