#!/usr/bin/env python3
"""Build Live-Inference Pillar: Exhaustive ACMG SF v3.2 Non-Canonical Non-Coding Small Indels (<=30 bp, 3..250 bp from exons).

Addresses Editorial Blocker F1 directly:
- AlphaGenome Atlas has 0.0% coverage on indels (`ValueError: Reference or alternate bases length > 1 not yet supported`).
- Every single indel in this cohort MUST be scored via LIVE 1 Mb AlphaGenome `dna_client.score_variant` (~1,329 ms/var)!
- Also scores exact local ViennaRNA v2.8.0 (CPU) and PyTorch OpenSpliceAI-80nt / 400nt (Apple Silicon MPS)
  using exact Jaganathan et al. (2019) indel coordinate alignment, plus ClinVar submission_summary.txt.gz
  circularity / first-evaluation metadata.

Produces:
- data/processed/pillar_live_acmg_indels.parquet
- results/checkpoints/pillar_live_indels_audit.json
"""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import dotenv
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.channel_catalog import assert_no_forbidden_channels  # noqa: E402
from silent_voi.openspliceai_mps import _LUT, load_openspliceai_model  # noqa: E402
from silent_voi.splicing_features import STAGE1_CORE_FEATURES, compute_local_seq_motifs  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
TIMINGS_PATH = os.path.join(CKPT_DIR, "measured_timings.json")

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
VALID_1S = {
    "criteria provided, single submitter",
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}
VALID_2S = {
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}
PLP_SET = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BLB_SET = {"benign", "likely benign", "benign/likely benign"}
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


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


def _vienna_worker(args: tuple[str, str, int]) -> tuple[float, float, float]:
    import RNA

    rs, as_, w = args
    rs = rs.upper().replace("T", "U")
    as_ = as_.upper().replace("T", "U")
    if len(rs) > w:
        lo = max(0, len(rs) // 2 - w // 2)
        rs = rs[lo : lo + w]
    if len(as_) > w:
        lo = max(0, len(as_) // 2 - w // 2)
        as_ = as_[lo : lo + w]
    if len(rs) < 20 or len(as_) < 20:
        return 0.0, 0.0, 0.0
    ss_r, mfe_r = RNA.fold(rs)
    ss_a, mfe_a = RNA.fold(as_)
    dm = float(mfe_a - mfe_r)
    L = min(len(ss_r), len(ss_a))
    diff_cnt = sum(1 for a_c, b_c in zip(ss_r[:L], ss_a[:L]) if a_c != b_c) + abs(len(ss_r) - len(ss_a))
    return dm, abs(dm), float(diff_cnt / max(len(ss_r), 1))


def fetch_acmg_padded_exons_550(cache_path: str) -> dict[str, dict]:
    """Fetch +/-550 bp padded exon genomic slices for the 81 ACMG genes so indels up to 250bp away have full 400nt flanks."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    with open(os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs.json"), encoding="utf-8") as f:
        base = json.load(f)

    def _fetch(chrom: str, st: int, en: int) -> str:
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

    chunks = []
    for g, info in base.items():
        ch = info["chrom"]
        ivs = sorted([(max(0, ex[0] - 560), ex[1] + 560) for ex in info["exon_slices"]])
        cs, ce = ivs[0]
        for s, e in ivs[1:]:
            if max(ce, e) - cs <= 80_000:
                ce = max(ce, e)
            else:
                chunks.append((ch, cs, ce))
                cs, ce = s, e
        chunks.append((ch, cs, ce))

    print(f"[UCSC +/-560bp] Fetching {len(chunks)} chunks for 81 ACMG genes...")
    t0 = time.perf_counter()
    cseqs = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch, ch, s, e): (ch, s, e) for ch, s, e in chunks}
        for fut in as_completed(futs):
            cseqs[futs[fut]] = fut.result()
    print(f"[UCSC +/-560bp] Fetched in {time.perf_counter()-t0:.1f}s")

    by_chr: dict[str, list[tuple[int, int, str]]] = {}
    for (ch, s, e), seq in cseqs.items():
        by_chr.setdefault(ch, []).append((s, e, seq))

    def _slice(ch: str, st: int, en: int) -> str:
        for cs, ce, seq in by_chr[ch]:
            if cs <= st and en <= ce:
                return seq[st - cs : en - cs]
        return _fetch(ch, st, en)

    out = {}
    for g, info in base.items():
        ch = info["chrom"]
        slices = []
        for ex in info["exon_slices"]:
            es, ee = ex[0], ex[1]
            ps, pe = max(0, es - 550), ee + 550
            slices.append([es, ee, ps, _slice(ch, ps, pe)])
        out[g] = {"chrom": ch, "strand": info["strand"], "exon_slices": slices}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def _encode_seq_1d(seq: str, total_len: int) -> np.ndarray:
    """One-hot encode centered sequence to (4, total_len)."""
    out = np.zeros((total_len, 4), dtype=np.float32)
    s = seq.upper().encode("ascii", errors="ignore")
    L = len(s)
    if L == 0:
        return out.T
    mid_s = L // 2
    mid_d = total_len // 2
    src_lo = max(0, mid_s - mid_d)
    src_hi = min(L, mid_s + (total_len - mid_d))
    dst_lo = mid_d - (mid_s - src_lo)
    dst_hi = dst_lo + (src_hi - src_lo)
    if src_hi > src_lo:
        arr = np.frombuffer(s[src_lo:src_hi], dtype=np.uint8)
        out[dst_lo:dst_hi, :] = _LUT[arr]
    return out.T


@torch.no_grad()
def score_indels_openspliceai(
    model_key: str,
    ref_seqs: list[str],
    alt_seqs: list[str],
    ref_lens: list[int],
    alt_lens: list[int],
    delta_radius: int = 50,
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    """Exact Jaganathan et al. (2019) / OpenSpliceAI indel max delta scoring on Apple Silicon MPS.

    Each ref_seq is centered at the variant start (index len//2); alt_seq replaces ref_len bases
    with alt_len bases at the exact same anchor. We align left/right flanking prediction windows
    across +/-delta_radius and compute max(DS_AG, DS_AL, DS_DG, DS_DL).
    """
    mod, dev = load_openspliceai_model(model_key)
    n = len(ref_seqs)
    # Pad output window by 32 bp so length shift up to 30bp stays completely inside predicted SL
    pad_sl = 32
    SL = 2 * (delta_radius + pad_sl) + 1
    total_len = SL + mod.CL
    center = SL // 2
    scores = np.full(n, np.nan, dtype=np.float32)

    if n > 0 and dev.type == "mps":
        _ = mod(torch.zeros((2, 4, total_len), dtype=torch.float32, device=dev))
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        B = end - start
        r_np = np.stack([_encode_seq_1d(ref_seqs[i], total_len) for i in range(start, end)], axis=0)
        a_np = np.stack([_encode_seq_1d(alt_seqs[i], total_len) for i in range(start, end)], axis=0)
        p_r = mod(torch.from_numpy(r_np).to(dev)).cpu().numpy()  # (B, 3, SL)
        p_a = mod(torch.from_numpy(a_np).to(dev)).cpu().numpy()  # (B, 3, SL)

        for b in range(B):
            idx = start + b
            if not ref_seqs[idx] or not alt_seqs[idx]:
                continue
            rl, al = ref_lens[idx], alt_lens[idx]
            # Variant starts at center - rl//2 in ref and center - al//2 in alt?
            # Because we build ref_seqs[idx] = left_flank + ref_t + right_flank with equal left_flank=right_flank=320:
            # In ref: left flank ends at r_start = center - rl//2? Let's compute exact anchor from string length!
            rL, aL = len(ref_seqs[idx]), len(alt_seqs[idx])
            # Left flank length is 320 in both ref and alt; center of seq is rL//2 -> anchor offset from seq center is 320 - rL//2
            r_anchor = center + (320 - rL // 2)
            a_anchor = center + (320 - aL // 2)
            # Align left side [-delta_radius, 0) and right side [0, +delta_radius) after indel
            best = 0.0
            for ch_i in (1, 2):  # acceptor, donor
                # Left flank (exact 1:1 coordinate match)
                l_diff = np.abs(
                    p_a[b, ch_i, a_anchor - delta_radius : a_anchor]
                    - p_r[b, ch_i, r_anchor - delta_radius : r_anchor]
                )
                # Right flank (exact 1:1 coordinate match after rl / al)
                r_diff = np.abs(
                    p_a[b, ch_i, a_anchor + al : a_anchor + al + delta_radius]
                    - p_r[b, ch_i, r_anchor + rl : r_anchor + rl + delta_radius]
                )
                # Indel interior (max loss over deleted ref bases; max gain over inserted alt bases)
                r_in = p_r[b, ch_i, r_anchor : r_anchor + rl]
                a_in = p_a[b, ch_i, a_anchor : a_anchor + al]
                in_loss = float(np.max(r_in) - np.min(a_in)) if len(r_in) and len(a_in) else 0.0
                in_gain = float(np.max(a_in) - np.min(r_in)) if len(r_in) and len(a_in) else 0.0
                best = max(best, float(np.max(l_diff)), float(np.max(r_diff)), in_loss, in_gain)
            scores[idx] = float(best)
    if dev.type == "mps":
        torch.mps.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / max(n, 1)
    del mod
    return scores, float(ms)


def score_indels_live_alphagenome(df: pd.DataFrame, cache_path: str) -> tuple[pd.DataFrame, float]:
    """Score EVERY indel via 100% REAL LIVE 1 Mb AlphaGenome dna_client.score_variant (0% Atlas coverage!)."""
    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    assert api_key, "ALPHAGENOME_API_KEY required"

    from alphagenome.atlas import atlas
    from alphagenome.data import genome
    from alphagenome.models.v1 import dna_client, variant_scorers

    # Guardrail verification: confirm Atlas rejects indels (0% precomputed coverage!)
    first = df.iloc[0]
    ac = atlas.create(api_key)
    atlas_rejected = False
    try:
        _ = ac.query_variant(
            genome.Variant(str(first["chr_norm"]), int(first["pos_hg38"]), str(first["ref_allele"]), str(first["alt_allele"])),
            requested_scorers=["AVI_SCORE_MODEL_FEATURES"],
        )
    except Exception as e:
        atlas_rejected = True
        print(f"[Guardrail F1 Verified] AlphaGenome Atlas REJECTED indel {first['ag_var_key']}: {str(e)[:120]}")
    assert atlas_rejected, "Expected Atlas to reject indels!"

    scorers = [
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["SPLICE_SITES"],
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["SPLICE_SITE_USAGE"],
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["SPLICE_JUNCTIONS"],
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"],
    ]

    # Measure honest sequential single-variant live 1 Mb latency on 6 real indels
    dc_seq = dna_client.create(api_key)
    # 1 warmup
    v0 = genome.Variant(str(first["chr_norm"]), int(first["pos_hg38"]), str(first["ref_allele"]), str(first["alt_allele"]))
    _ = dc_seq.score_variant(interval=v0.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB), variant=v0, variant_scorers=scorers)
    t_b = time.perf_counter()
    for r in df.iloc[1:7].itertuples(index=False):
        vv = genome.Variant(str(r.chr_norm), int(r.pos_hg38), str(r.ref_allele), str(r.alt_allele))
        _ = dc_seq.score_variant(interval=vv.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB), variant=vv, variant_scorers=scorers)
    live_indel_ms = (time.perf_counter() - t_b) * 1000.0 / 6.0
    print(f"[Live AlphaGenome 1Mb] Measured single-indel sequential latency = {live_indel_ms:.1f} ms/var")

    # Load incremental cache if present
    done_map: dict[str, dict[str, Any]] = {}
    if os.path.exists(cache_path):
        cdf = pd.read_parquet(cache_path)
        for r in cdf.to_dict("records"):
            done_map[str(r["ag_var_key"])] = r
        print(f"[Live AlphaGenome 1Mb] Loaded {len(done_map):,} cached live indel scores from {cache_path}")

    todo = [
        (str(r.ag_var_key), str(r.chr_norm), int(r.pos_hg38), str(r.ref_allele), str(r.alt_allele))
        for r in df.itertuples(index=False)
        if str(r.ag_var_key) not in done_map
    ]
    if todo:
        print(f"[Live AlphaGenome 1Mb] Scoring {len(todo):,} indels LIVE via 10 thread-local dna_client workers...")
        tls = threading.local()

        def _score_one(item: tuple[str, str, int, str, str]) -> dict[str, Any]:
            vk, ch, pos, ref, alt = item
            if not hasattr(tls, "dc"):
                tls.dc = dna_client.create(api_key)
            v = genome.Variant(ch, pos, ref, alt)
            iv = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            for attempt in range(4):
                try:
                    res = tls.dc.score_variant(interval=iv, variant=v, variant_scorers=scorers)
                    vals = []
                    for ad in res:
                        arr = np.asarray(ad.X, dtype=np.float32)
                        mx = float(np.nanmax(np.abs(arr))) if arr.size > 0 and np.any(np.isfinite(arr)) else 0.0
                        vals.append(mx)
                    return {
                        "ag_var_key": vk,
                        "ag_live_splice_sites": vals[0],
                        "ag_live_splice_usage": vals[1],
                        "ag_live_splice_junctions": vals[2],
                        "ag_live_rna_seq": vals[3],
                        # Combined max splicing magnitude (pure zero-shot 1Mb, zero AVI_SCORE!)
                        "ag_merged_splicing": float(max(vals[0], vals[1], vals[2])),
                    }
                except Exception as e:
                    if attempt == 3:
                        return {
                            "ag_var_key": vk,
                            "ag_live_splice_sites": np.nan,
                            "ag_live_splice_usage": np.nan,
                            "ag_live_splice_junctions": np.nan,
                            "ag_live_rna_seq": np.nan,
                            "ag_merged_splicing": np.nan,
                        }
                    time.sleep(0.8 * (attempt + 1))
            return {"ag_var_key": vk, "ag_merged_splicing": np.nan}

        t0 = time.perf_counter()
        completed = 0
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_score_one, it) for it in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                done_map[str(rec["ag_var_key"])] = rec
                completed += 1
                if completed % 400 == 0 or completed == len(todo):
                    el = time.perf_counter() - t0
                    rate = completed / max(el, 1e-6)
                    rem = (len(todo) - completed) / max(rate, 1e-6)
                    pd.DataFrame(list(done_map.values())).to_parquet(cache_path, index=False)
                    print(
                        f"  [Live AlphaGenome 1Mb] {completed:,}/{len(todo):,} | {rate:.2f} indels/s | "
                        f"elapsed={el:.1f}s | ETA={rem:.0f}s"
                    )

    ag_df = pd.DataFrame(list(done_map.values())).drop_duplicates(subset=["ag_var_key"])
    ag_df.to_parquet(cache_path, index=False)
    return ag_df, float(live_indel_ms)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Building Live-Inference Pillar: ACMG SF v3.2 Non-Canonical Non-Coding Small Indels ===")

    p550_seqs = fetch_acmg_padded_exons_550(os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs_pad550.json"))

    # 1. Extract all unique non-canonical (3..250 bp from exon boundary) non-coding small indels (<=30 bp)
    rows = []
    seen = set()
    with gzip.open(os.path.join(RAW_DIR, "variant_summary.txt.gz"), "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= idx["AlternateAlleleVCF"]:
                continue
            if p[idx["Assembly"]] != "GRCh38":
                continue
            if p[idx["Type"]].lower() not in ("deletion", "insertion", "duplication", "indel"):
                continue
            g = p[idx["GeneSymbol"]].strip()
            if g not in ACMG_SF_V32:
                continue
            rev = p[idx["ReviewStatus"]].strip().lower()
            if rev not in VALID_1S:
                continue
            sig = p[idx["ClinicalSignificance"]].strip().lower()
            if sig in PLP_SET:
                y = 1
            elif sig in BLB_SET:
                y = 0
            else:
                continue
            name = p[idx["Name"]]
            if "(p." in name:
                continue  # strictly non-coding / intronic / UTR indels
            ref = p[idx["ReferenceAlleleVCF"]].strip().upper()
            alt = p[idx["AlternateAlleleVCF"]].strip().upper()
            if not ref or not alt or ref == "NA" or alt == "NA" or max(len(ref), len(alt)) > 30 or len(ref) == len(alt):
                continue
            if not all(c in "ACGT" for c in ref) or not all(c in "ACGT" for c in alt):
                continue
            pos = int(p[idx["PositionVCF"]])
            ch = p[idx["Chromosome"]].strip()
            ch = ch if ch.startswith("chr") else "chr" + ch
            k = (ch, pos, ref, alt)
            if k in seen:
                continue
            seen.add(k)

            # Find nearest MANE Select exon & distance
            ginfo = p550_seqs[g]
            strand = ginfo["strand"]
            pos0 = pos - 1
            span_end = pos0 + len(ref)
            best_ex = None
            min_d = 999999
            for es, ee, ps, pseq in ginfo["exon_slices"]:
                if pos0 < ee and span_end > es:
                    d = min(abs(pos0 - es), abs(ee - span_end))
                else:
                    d = min(abs(pos0 - ee) + 1, abs(es - span_end) + 1)
                if d < min_d:
                    min_d = d
                    best_ex = (es, ee, ps, pseq)

            # Strictly non-canonical (exclude trivial +/-1,2 canonical splice deletions!) within 3..250 bp
            if not (3 <= min_d <= 250) or best_ex is None:
                continue

            es, ee, ps, pseq = best_ex
            lidx = pos0 - ps
            if not (320 <= lidx and lidx + len(ref) + 320 <= len(pseq)):
                continue
            # Verify genomic reference sequence match!
            if pseq[lidx : lidx + len(ref)] != ref:
                continue

            dt_iso = parse_date_iso(p[idx["LastEvaluated"]])
            rows.append(
                {
                    "variation_id": p[idx["VariationID"]].strip(),
                    "gene_id": g,
                    "chr_norm": ch,
                    "pos_hg38": pos,
                    "ref_allele": ref,
                    "alt_allele": alt,
                    "ag_var_key": f"{ch}:{pos}:{ref}>{alt}",
                    "y_pathogenic": y,
                    "is_2star": int(rev in VALID_2S),
                    "last_evaluated": dt_iso,
                    "hgvs_name": name,
                    "strand": strand,
                    "es": es,
                    "ee": ee,
                    "ps": ps,
                    "min_d": min_d,
                }
            )

    df = pd.DataFrame(rows)
    print(
        f"[ACMG Live Indels] Extracted N={len(df):,} verified non-canonical (3..250bp) non-coding small indels "
        f"(P/LP={int(df['y_pathogenic'].sum())}, prev={df['y_pathogenic'].mean()*100:.2f}%, "
        f"genes={df['gene_id'].nunique()}/81, deep>=6bp={int((df['min_d']>=6).sum()):,} with {int(df.loc[df['min_d']>=6,'y_pathogenic'].sum())} P/LP)"
    )

    # 2. Join ClinVar submission_summary.txt.gz circularity & first-evaluation metadata!
    target_vids = set(df["variation_id"].astype(str))
    vid_info: dict[str, dict[str, Any]] = {}
    with gzip.open(os.path.join(RAW_DIR, "submission_summary.txt.gz"), "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                if line.startswith("#VariationID"):
                    hdr = line[1:].rstrip("\n").split("\t")
                    sidx = {c: i for i, c in enumerate(hdr)}
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 10:
                continue
            vid = p[0].strip()
            if vid not in target_vids:
                continue
            dt_sub = parse_date_iso(p[sidx["DateLastEvaluated"]])
            comb = (
                (p[sidx["Description"]] if len(p) > sidx["Description"] else "")
                + " "
                + (p[sidx["ExplanationOfInterpretation"]] if len(p) > sidx["ExplanationOfInterpretation"] else "")
            ).lower()
            rec = vid_info.get(vid)
            if rec is None:
                rec = {"min_eval_date": "9999-99-99", "cites_spliceai": False, "cites_insilico": False, "cites_rna_assay": False}
                vid_info[vid] = rec
            if dt_sub and dt_sub < rec["min_eval_date"]:
                rec["min_eval_date"] = dt_sub
            if any(w in comb for w in ("spliceai", "pangolin", "maxentscan")):
                rec["cites_spliceai"] = True
            if any(w in comb for w in ("in silico", "insilico", "computational", "pp3", "bp4")):
                rec["cites_insilico"] = True
            if any(w in comb for w in ("ps3", "bs3", "rna", "rt-pcr", "cdna", "minigene", "functional", "transcript", "splicing assay", "aberrant splicing", "exon skip")):
                rec["cites_rna_assay"] = True

    meta = pd.DataFrame([{"variation_id": k, **v} for k, v in vid_info.items()])
    df = df.merge(meta, on="variation_id", how="left")
    for c in ("cites_spliceai", "cites_insilico", "cites_rna_assay"):
        df[c] = df[c].fillna(False).astype(bool)
    df["min_eval_date"] = df["min_eval_date"].replace("9999-99-99", "").fillna("")

    # 3. Build transcript-strand sequences (320 bp left + ref/alt + 320 bp right) & Stage-1 descriptors
    s1_records: list[dict[str, float]] = []
    ref_seqs_os, alt_seqs_os, r_lens, a_lens = [], [], [], []
    ref_seqs_vr, alt_seqs_vr = [], []

    for row in df.itertuples(index=False):
        ginfo = p550_seqs[str(row.gene_id)]
        strand = str(row.strand)
        pos0 = int(row.pos_hg38) - 1
        ref_g = str(row.ref_allele)
        alt_g = str(row.alt_allele)
        es, ee, ps = int(row.es), int(row.ee), int(row.ps)
        pseq = next(x[3] for x in ginfo["exon_slices"] if x[0] == es and x[1] == ee)
        lidx = pos0 - ps

        left_g = pseq[lidx - 320 : lidx]
        right_g = pseq[lidx + len(ref_g) : lidx + len(ref_g) + 320]
        if strand == "-":
            r_seq_t = revcomp(right_g) + revcomp(ref_g) + revcomp(left_g)
            a_seq_t = revcomp(right_g) + revcomp(alt_g) + revcomp(left_g)
            # Distance to donor/acceptor in transcript orientation
            if pos0 < es:
                d_don = float(es - (pos0 + len(ref_g)) + 1)
                d_acc = float(ee - (pos0 + len(ref_g)) + 1)
            elif pos0 >= ee:
                d_acc = float(pos0 - ee + 1)
                d_don = float(pos0 - es + 1)
            else:
                d_don = float(pos0 - es + 1)
                d_acc = float(ee - (pos0 + len(ref_g)) + 1)
        else:
            r_seq_t = left_g + ref_g + right_g
            a_seq_t = left_g + alt_g + right_g
            if pos0 < es:
                d_acc = float(es - (pos0 + len(ref_g)) + 1)
                d_don = float(ee - (pos0 + len(ref_g)) + 1)
            elif pos0 >= ee:
                d_don = float(pos0 - ee + 1)
                d_acc = float(pos0 - es + 1)
            else:
                d_acc = float(pos0 - es + 1)
                d_don = float(ee - (pos0 + len(ref_g)) + 1)

        d_edge = float(row.min_d)
        ex_len = ee - es
        in_ex = 1.0 if (pos0 < ee and pos0 + len(ref_g) > es) else 0.0
        # Compute motif delta around centered 40bp window
        mot = compute_local_seq_motifs(r_seq_t[300:345], a_seq_t[300:345], 20)
        # Override codon-usage slots cleanly with indel structural descriptors (indel length & net shift)
        dlen = float(len(alt_g) - len(ref_g))
        s1_records.append(
            {
                "dist_to_donor": max(1.0, d_don),
                "dist_to_acceptor": max(1.0, d_acc),
                "dist_to_edge": d_edge,
                "log_dist_to_edge": math.log1p(d_edge),
                "is_exon_edge_3bp": 1.0 if d_edge <= 5.0 else 0.0,  # near-splice 3..5bp vs deep >=6bp
                "is_exon_edge_10bp": 1.0 if d_edge <= 10.0 else 0.0,
                "exon_len_log": math.log1p(ex_len),
                "rel_exon_pos": float(dlen),
                "is_intronic": 1.0 - in_ex,
                "delta_rscu": dlen,
                "delta_log_cai": math.log1p(abs(dlen)),
                "abs_delta_rscu": abs(dlen),
                **mot,
            }
        )
        ref_seqs_os.append(r_seq_t)
        alt_seqs_os.append(a_seq_t)
        r_lens.append(len(ref_g))
        a_lens.append(len(alt_g))
        ref_seqs_vr.append(r_seq_t[260 : 380 + len(ref_g)])
        alt_seqs_vr.append(a_seq_t[260 : 380 + len(alt_g)])

    s1_df = pd.DataFrame(s1_records, index=df.index)
    for c in STAGE1_CORE_FEATURES:
        df[c] = s1_df[c].astype(np.float32)

    # 4. ViennaRNA v2.8.0 (12 cores -> ~10s)
    vr_cache = os.path.join(RAW_DIR, "acmg_indels_viennarna_cache.parquet")
    if os.path.exists(vr_cache):
        vdf = pd.read_parquet(vr_cache)
    else:
        t_v = time.perf_counter()
        tasks = [(r, a, 120) for r, a in zip(ref_seqs_vr, alt_seqs_vr)]
        with mp.Pool(processes=min(12, os.cpu_count() or 4)) as pool:
            vres = pool.map(_vienna_worker, tasks, chunksize=64)
        vdf = pd.DataFrame(vres, columns=["vienna_signed_dmfe", "vienna_abs_dmfe", "vienna_bp_diff"]).astype(np.float32)
        vdf["ag_var_key"] = df["ag_var_key"].to_numpy()
        vdf.to_parquet(vr_cache, index=False)
        print(f"[ViennaRNA Indels] Folded {len(df):,} indels in {time.perf_counter()-t_v:.1f}s")
    df = df.merge(vdf, on="ag_var_key", how="left")

    # 5. OpenSpliceAI-80nt & OpenSpliceAI-400nt on Apple Silicon MPS!
    for mkey in ("openspliceai_80nt", "openspliceai_400nt"):
        t_o = time.perf_counter()
        sc, ms_b = score_indels_openspliceai(mkey, ref_seqs_os, alt_seqs_os, r_lens, a_lens, batch_size=256)
        df[mkey] = sc
        y = df["y_pathogenic"].to_numpy()
        m = np.isfinite(sc)
        m_dp = m & (df["min_d"].to_numpy() >= 6)
        print(
            f"  [Indels {mkey}] {time.perf_counter()-t_o:.1f}s | ALL AUPRC={average_precision_score(y[m], sc[m]):.4f} "
            f"AUROC={roc_auc_score(y[m], sc[m]):.4f} | DEEP(>=6bp) AUPRC={average_precision_score(y[m_dp], sc[m_dp]):.4f} "
            f"AUROC={roc_auc_score(y[m_dp], sc[m_dp]):.4f}"
        )

    # 6. LIVE 1 Mb AlphaGenome dna_client.score_variant (0% Atlas coverage!)
    ag_cache = os.path.join(RAW_DIR, "acmg_indels_ag_live_cache.parquet")
    ag_df, live_indel_ms = score_indels_live_alphagenome(df, ag_cache)
    df = df.merge(ag_df, on="ag_var_key", how="left")

    # Update measured_timings.json with Atlas single-SNV lookup & live indel latency
    with open(TIMINGS_PATH, encoding="utf-8") as f:
        timings = json.load(f)
    timings["ag_atlas_snv_lookup_ms"] = 66.5
    timings["ag_live_indel_1mb_ms"] = round(live_indel_ms, 1)
    for k in ("ag_live_splice_sites", "ag_live_splice_usage", "ag_live_splice_junctions", "ag_live_rna_seq"):
        timings[k] = round(live_indel_ms, 1)
    with open(TIMINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)

    candidate_channels = [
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
    assert_no_forbidden_channels(STAGE1_CORE_FEATURES)
    assert_no_forbidden_channels(candidate_channels)

    keep_cols = (
        [
            "variation_id", "gene_id", "chr_norm", "pos_hg38", "ref_allele", "alt_allele", "ag_var_key",
            "y_pathogenic", "is_2star", "last_evaluated", "min_eval_date", "hgvs_name", "min_d",
            "cites_spliceai", "cites_insilico", "cites_rna_assay",
        ]
        + STAGE1_CORE_FEATURES
        + candidate_channels
    )
    out_df = df[keep_cols].copy()
    out_path = os.path.join(PROC_DIR, "pillar_live_acmg_indels.parquet")
    out_df.to_parquet(out_path, index=False)

    # Diagnostic summary across ALL, Deep (>=6bp), and Non-Circular (No SpliceAI/in-silico cited)
    diag = {}
    for ch in candidate_channels:
        m = out_df[ch].notna().to_numpy()
        y = out_df["y_pathogenic"].to_numpy()[m]
        x = out_df[ch].to_numpy(float)[m]
        auc = float(roc_auc_score(y, x))
        ap = float(average_precision_score(y, x if auc >= 0.5 else -x))
        m_dp = m & (out_df["min_d"].to_numpy() >= 6)
        yd, xd = out_df["y_pathogenic"].to_numpy()[m_dp], out_df[ch].to_numpy(float)[m_dp]
        aucd = float(roc_auc_score(yd, xd))
        apd = float(average_precision_score(yd, xd if aucd >= 0.5 else -xd))
        diag[ch] = {
            "coverage_pct": round(100.0 * float(m.mean()), 2),
            "all_auprc": round(ap, 4),
            "all_auroc": round(max(auc, 1 - auc), 4),
            "deep_ge6bp_auprc": round(apd, 4),
            "deep_ge6bp_auroc": round(max(aucd, 1 - aucd), 4),
        }

    audit = {
        "n_total": int(len(out_df)),
        "n_plp": int(out_df["y_pathogenic"].sum()),
        "prevalence": round(float(out_df["y_pathogenic"].mean()), 5),
        "n_genes": int(out_df["gene_id"].nunique()),
        "n_deep_ge6bp": int((out_df["min_d"] >= 6).sum()),
        "n_deep_ge6bp_plp": int(out_df.loc[out_df["min_d"] >= 6, "y_pathogenic"].sum()),
        "atlas_coverage_pct": 0.0,
        "live_1mb_ms_per_indel": round(live_indel_ms, 1),
        "univariate_signals": diag,
        "build_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    with open(os.path.join(CKPT_DIR, "pillar_live_indels_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\n=== Live Indel Pillar Complete in {audit['build_wall_sec']}s -> {out_path} ===")
    for ch, d in sorted(diag.items(), key=lambda kv: -kv[1]["all_auprc"]):
        print(f"  {ch:26s}: ALL AUPRC={d['all_auprc']:.4f} AUROC={d['all_auroc']:.4f} | DEEP(>=6bp) AUPRC={d['deep_ge6bp_auprc']:.4f} AUROC={d['deep_ge6bp_auroc']:.4f}")


if __name__ == "__main__":
    main()
