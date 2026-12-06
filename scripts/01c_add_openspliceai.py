#!/usr/bin/env python3
"""Add real PyTorch Apple Silicon MPS OpenSpliceAI-80nt & OpenSpliceAI-400nt MANE channels
(Chao et al., Nature Communications 2025) to both Pillar 1 (MFASS) and Pillar 2 (ACMG SF v3.2).

Records honest measured steady-state ms/variant into results/checkpoints/measured_timings.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = "/Volumes/WS4TB/silent_voi"
sys.path.insert(0, os.path.join(ROOT, "src"))

import silent_voi  # noqa: F401,E402
from silent_voi.openspliceai_mps import load_openspliceai_model, score_variants_openspliceai  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
TIMINGS_PATH = os.path.join(CKPT_DIR, "measured_timings.json")

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def fetch_acmg_padded_exons_260(cache_path: str) -> dict[str, dict]:
    """Fetch +/-260 bp padded exon genomic slices for the 81 ACMG genes so OpenSpliceAI-400nt has full real flank."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    base_cache = os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs.json")
    with open(base_cache, encoding="utf-8") as f:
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
        ivs = sorted([(max(0, ex[0] - 270), ex[1] + 270) for ex in info["exon_slices"]])
        cs, ce = ivs[0]
        for s, e in ivs[1:]:
            if max(ce, e) - cs <= 80_000:
                ce = max(ce, e)
            else:
                chunks.append((ch, cs, ce))
                cs, ce = s, e
        chunks.append((ch, cs, ce))

    print(f"[UCSC +/-270bp] Fetching {len(chunks)} chunks for 81 ACMG genes...")
    t0 = time.perf_counter()
    cseqs = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch, ch, s, e): (ch, s, e) for ch, s, e in chunks}
        for fut in as_completed(futs):
            cseqs[futs[fut]] = fut.result()
    print(f"[UCSC +/-270bp] Fetched in {time.perf_counter()-t0:.1f}s")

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
            ps, pe = max(0, es - 260), ee + 260
            slices.append([es, ee, ps, _slice(ch, ps, pe)])
        out[g] = {"chrom": ch, "strand": info["strand"], "exon_slices": slices}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def main() -> None:
    with open(TIMINGS_PATH, encoding="utf-8") as f:
        timings = json.load(f)

    # -------------------------------------------------------------------------
    # 1. Pillar 1 (MFASS, N=18,337)
    # -------------------------------------------------------------------------
    print("=== Scoring OpenSpliceAI-80nt & 400nt on Pillar 1 (MFASS, 18,337 SNVs) ===")
    p1_path = os.path.join(PROC_DIR, "pillar1_mfass_silent.parquet")
    df1 = pd.read_parquet(p1_path)
    clean_path = "/Users/o2satz/.gemini/antigravity/brain/3d1271fe-43aa-4317-b0b6-13a67baac6b6/scratch/mfass_snv_data_clean.txt"
    df_seq = pd.read_csv(clean_path, sep="\t", usecols=["id", "natural_seq", "original_seq"], low_memory=False).drop_duplicates("id")
    seq_map = dict(zip(df_seq["id"], zip(df_seq["natural_seq"], df_seq["original_seq"])))

    r1_list, a1_list, off1_list = [], [], []
    for vid in df1["id"]:
        nat, mut = seq_map[vid]
        nat, mut = str(nat).upper(), str(mut).upper()
        vo = -1
        for k in range(min(len(nat), len(mut))):
            if nat[k] != mut[k]:
                vo = k
                break
        r1_list.append(nat)
        a1_list.append(mut)
        off1_list.append(vo)

    for mkey in ("openspliceai_80nt", "openspliceai_400nt"):
        mod, dev = load_openspliceai_model(mkey)
        # Honest batch=1 single-variant latency on 64 real variants (fair against single-var ViennaRNA/AG)
        _, ms_b1 = score_variants_openspliceai(mod, dev, r1_list[:64], a1_list[:64], off1_list[:64], batch_size=1)
        t0 = time.perf_counter()
        sc, ms_bat = score_variants_openspliceai(mod, dev, r1_list, a1_list, off1_list, batch_size=256)
        df1[mkey] = sc
        timings[mkey] = round(ms_b1, 3)
        y1 = df1["y_sdv"].to_numpy()
        syn_m = df1["is_pure_synonymous"].to_numpy() & np.isfinite(sc)
        all_m = np.isfinite(sc)
        print(
            f"  [MFASS {mkey}] {time.perf_counter()-t0:.1f}s | single-var={ms_b1:.2f} ms/var (batched={ms_bat:.3f}) | "
            f"ALL AUPRC={average_precision_score(y1[all_m], sc[all_m]):.4f} AUROC={roc_auc_score(y1[all_m], sc[all_m]):.4f} | "
            f"SYN AUPRC={average_precision_score(y1[syn_m], sc[syn_m]):.4f} AUROC={roc_auc_score(y1[syn_m], sc[syn_m]):.4f}"
        )
        del mod
    df1.to_parquet(p1_path, index=False)

    # -------------------------------------------------------------------------
    # 2. Pillar 2 (ACMG SF v3.2, N=62,814)
    # -------------------------------------------------------------------------
    print("\n=== Scoring OpenSpliceAI-80nt & 400nt on Pillar 2 (ACMG SF v3.2, 62,814 SNVs) ===")
    p2_path = os.path.join(PROC_DIR, "pillar2_acmg_clinvar_synonymous.parquet")
    df2 = pd.read_parquet(p2_path)
    p2_seqs = fetch_acmg_padded_exons_260(os.path.join(RAW_DIR, "acmg81_ucsc_hg38_seqs_pad260.json"))

    r2_list, a2_list, off2_list = [], [], []
    for row in df2.itertuples(index=False):
        ginfo = p2_seqs[str(row.gene_id)]
        pos0 = int(row.pos_hg38) - 1
        alt_g = str(row.alt_allele).upper()
        strand = ginfo["strand"]
        found = None
        for es, ee, ps, pseq in ginfo["exon_slices"]:
            if es <= pos0 < ee:
                found = (es, ee, ps, pseq)
                break
        if found is None:
            found = min(ginfo["exon_slices"], key=lambda x: min(abs(pos0 - x[0]), abs(pos0 - x[1])))
        _, _, ps, pseq = found
        lidx = pos0 - ps
        if 0 <= lidx < len(pseq):
            lo = max(0, lidx - 260)
            hi = min(len(pseq), lidx + 261)
            wg_r = pseq[lo:hi]
            og = lidx - lo
            wg_a = wg_r[:og] + alt_g + wg_r[og + 1 :]
            if strand == "-":
                r2_list.append(revcomp(wg_r))
                a2_list.append(revcomp(wg_a))
                off2_list.append(len(wg_r) - 1 - og)
            else:
                r2_list.append(wg_r)
                a2_list.append(wg_a)
                off2_list.append(og)
        else:
            r2_list.append("")
            a2_list.append("")
            off2_list.append(-1)

    for mkey in ("openspliceai_80nt", "openspliceai_400nt"):
        mod, dev = load_openspliceai_model(mkey)
        t0 = time.perf_counter()
        sc, ms_bat = score_variants_openspliceai(mod, dev, r2_list, a2_list, off2_list, batch_size=256)
        df2[mkey] = sc
        y2 = df2["y_pathogenic"].to_numpy()
        m_all = np.isfinite(sc)
        m_deep = m_all & (df2["dist_to_edge"].to_numpy() > 3.0)
        m_edge = m_all & (df2["dist_to_edge"].to_numpy() <= 3.0)
        print(
            f"  [ACMG {mkey}] {time.perf_counter()-t0:.1f}s | batched={ms_bat:.3f} ms/var | "
            f"ALL AUPRC={average_precision_score(y2[m_all], sc[m_all]):.4f} AUROC={roc_auc_score(y2[m_all], sc[m_all]):.4f} | "
            f"EDGE AUPRC={average_precision_score(y2[m_edge], sc[m_edge]):.4f} | "
            f"DEEP(>3bp) AUPRC={average_precision_score(y2[m_deep], sc[m_deep]):.4f} AUROC={roc_auc_score(y2[m_deep], sc[m_deep]):.4f}"
        )
        del mod
    df2.to_parquet(p2_path, index=False)

    with open(TIMINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print("\nUpdated measured_timings.json and both parquets with OpenSpliceAI-80nt & OpenSpliceAI-400nt!")


if __name__ == "__main__":
    main()
