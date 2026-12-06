"""Zero-GPU Stage-1 genomic/codon/splicing-motif descriptors (~0.05 ms/var)
and live ViennaRNA v2.8.0 local mRNA secondary-structure folding (~12 ms/var).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

# Kazusa Homo sapiens codon frequency per 1,000 codons (standard human codon usage)
HUMAN_CODON_FREQ: dict[str, float] = {
    "TTT": 17.6, "TTC": 20.3, "TTA": 7.7, "TTG": 12.9,
    "CTT": 13.2, "CTC": 19.6, "CTA": 7.2, "CTG": 39.6,
    "ATT": 16.0, "ATC": 20.8, "ATA": 7.5, "ATG": 22.0,
    "GTT": 11.0, "GTC": 14.5, "GTA": 7.1, "GTG": 28.1,
    "TCT": 15.2, "TCC": 17.7, "TCA": 12.2, "TCG": 4.4,
    "CCT": 17.5, "CCC": 19.8, "CCA": 16.9, "CCG": 6.9,
    "ACT": 13.1, "ACC": 18.9, "ACA": 15.1, "ACG": 6.1,
    "GCT": 18.4, "GCC": 27.7, "GCA": 15.8, "GCG": 7.4,
    "TAT": 12.2, "TAC": 15.3, "TAA": 1.0, "TAG": 0.8,
    "CAT": 10.9, "CAC": 15.1, "CAA": 12.3, "CAG": 34.2,
    "AAT": 17.0, "AAC": 19.1, "AAA": 24.4, "AAG": 31.9,
    "GAT": 21.8, "GAC": 25.1, "GAA": 29.0, "GAG": 39.6,
    "TGT": 10.6, "TGC": 12.6, "TGA": 1.6, "TGG": 13.2,
    "CGT": 4.5, "CGC": 10.4, "CGA": 6.2, "CGG": 11.4,
    "AGT": 12.1, "AGC": 19.5, "AGA": 12.2, "AGG": 12.0,
    "GGT": 10.8, "GGC": 22.2, "GGA": 16.5, "GGG": 16.5,
}

CODON_TO_AA: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Precompute human RSCU and relative adaptiveness w_i (for CAI)
_AA_CODONS: dict[str, list[str]] = {}
for _c, _a in CODON_TO_AA.items():
    _AA_CODONS.setdefault(_a, []).append(_c)

HUMAN_RSCU: dict[str, float] = {}
HUMAN_CAI_W: dict[str, float] = {}
for _aa, _clist in _AA_CODONS.items():
    _vals = [HUMAN_CODON_FREQ[c] for c in _clist]
    _mean = sum(_vals) / len(_vals)
    _mx = max(_vals)
    for _c in _clist:
        HUMAN_RSCU[_c] = HUMAN_CODON_FREQ[_c] / max(_mean, 1e-6)
        HUMAN_CAI_W[_c] = HUMAN_CODON_FREQ[_c] / max(_mx, 1e-6)

# Canonical human 5' donor 9-mer consensus (pos -3..+6: MAG|GTRAGT) log-odds proxy
_DONOR_CONS = [
    {"C": 0.4, "A": 0.4, "G": -0.4, "T": -0.4},  # -3 (M)
    {"A": 0.8, "G": -0.3, "C": -0.3, "T": -0.3},  # -2 (A)
    {"G": 1.3, "A": -0.5, "C": -0.6, "T": -0.6},  # -1 (G - last exon base!)
    {"G": 2.0, "A": -2.0, "C": -2.0, "T": -2.0},  # +1 (G)
    {"T": 2.0, "C": -1.5, "A": -2.0, "G": -2.0},  # +2 (T)
    {"A": 0.8, "G": 0.7, "C": -0.8, "T": -0.8},   # +3 (R)
    {"A": 1.0, "G": -0.4, "C": -0.5, "T": -0.5},  # +4 (A)
    {"G": 1.2, "A": -0.5, "C": -0.6, "T": -0.6},  # +5 (G)
    {"T": 0.6, "C": 0.1, "A": -0.3, "G": -0.4},   # +6 (T)
]

# Canonical purine-rich ESE (SRSF1/2/5/6 core hexamers) & poly-G/U ESS motifs (Ke et al. 2011 / RESCUE-ESE)
ESE_HEXAMERS = {
    "GAAGAA", "AAGAAG", "GAAAGA", "AGAAGA", "GGAAGA", "AGAGGA", "GAAGGA", "AAGGAA",
    "CGACGA", "GACGAC", "GAAGAG", "GAGAAG", "GAAGAT", "GATGAA", "AATGAA", "GAACAA",
    "CAAGAA", "GAGGAA", "GGAGGA", "TGGAGA", "GAGAGA", "AGAGAG", "GAAGTG", "TGGAAG",
}
ESS_HEXAMERS = {
    "TAGGTT", "TTAGGT", "GTAGGG", "TAGGGT", "GGGGTT", "TTTGGG", "GGTGGG", "TGGGTT",
    "CTAGGG", "GGGTTT", "TTTTTT", "GGGGGG", "TAGTAG", "GTTAGG", "TTTAGG", "AGGGTT",
    "TGGGGG", "GGGTAG", "TTGGGG", "AGTGGG", "CCCTGG", "TCTTTT", "CTTTTC", "TTTCTT",
}

STAGE1_CORE_FEATURES = [
    "dist_to_donor",
    "dist_to_acceptor",
    "dist_to_edge",
    "log_dist_to_edge",
    "is_exon_edge_3bp",
    "is_exon_edge_10bp",
    "exon_len_log",
    "rel_exon_pos",
    "is_intronic",
    "is_transition",
    "is_cpg_loss",
    "is_cpg_gain",
    "delta_gc",
    "ref_is_g",
    "alt_is_a",
    "creates_gt",
    "disrupts_gt",
    "creates_ag",
    "disrupts_ag",
    "ese_delta",
    "ess_delta",
    "donor_pwm_max_delta",
    "donor_pwm_abs_delta",
    "delta_rscu",
    "delta_log_cai",
    "abs_delta_rscu",
]


def _score_donor_9mer(seq9: str) -> float:
    if len(seq9) != 9:
        return 0.0
    return sum(_DONOR_CONS[i].get(seq9[i], -0.5) for i in range(9))


def compute_local_seq_motifs(ref_ctx: str, alt_ctx: str, var_offset: int) -> dict[str, float]:
    """Compute zero-GPU local sequence/splicing-motif features around a single SNV at `var_offset`."""
    r = ref_ctx.upper().replace("U", "T")
    a = alt_ctx.upper().replace("U", "T")
    L = min(len(r), len(a))
    if var_offset < 0 or var_offset >= L:
        return {k: 0.0 for k in (
            "is_transition", "is_cpg_loss", "is_cpg_gain", "delta_gc", "ref_is_g", "alt_is_a",
            "creates_gt", "disrupts_gt", "creates_ag", "disrupts_ag",
            "ese_delta", "ess_delta", "donor_pwm_max_delta", "donor_pwm_abs_delta",
        )}
    rb, ab = r[var_offset], a[var_offset]
    is_trans = 1.0 if (rb, ab) in (("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")) else 0.0
    d_gc = (1.0 if ab in ("G", "C") else 0.0) - (1.0 if rb in ("G", "C") else 0.0)

    # Dinucleotide checks around var_offset
    def _has_di(seq: str, di: str) -> bool:
        lo = max(0, var_offset - 1)
        hi = min(L, var_offset + 2)
        return di in seq[lo:hi]

    r_cpg, a_cpg = _has_di(r, "CG"), _has_di(a, "CG")
    r_gt, a_gt = _has_di(r, "GT"), _has_di(a, "GT")
    r_ag, a_ag = _has_di(r, "AG"), _has_di(a, "AG")

    # ESE / ESS hexamer overlaps covering var_offset
    ese_r = ese_a = ess_r = ess_a = 0
    for st in range(max(0, var_offset - 5), min(L - 5, var_offset + 1)):
        hr = r[st : st + 6]
        ha = a[st : st + 6]
        if hr in ESE_HEXAMERS:
            ese_r += 1
        if ha in ESE_HEXAMERS:
            ese_a += 1
        if hr in ESS_HEXAMERS:
            ess_r += 1
        if ha in ESS_HEXAMERS:
            ess_a += 1

    # Max 9-mer donor PWM change across windows covering var_offset
    best_signed = 0.0
    best_abs = 0.0
    for st in range(max(0, var_offset - 8), min(L - 8, var_offset + 1)):
        d = _score_donor_9mer(a[st : st + 9]) - _score_donor_9mer(r[st : st + 9])
        if abs(d) > best_abs:
            best_abs = abs(d)
            best_signed = d

    return {
        "is_transition": is_trans,
        "is_cpg_loss": 1.0 if (r_cpg and not a_cpg) else 0.0,
        "is_cpg_gain": 1.0 if (a_cpg and not r_cpg) else 0.0,
        "delta_gc": d_gc,
        "ref_is_g": 1.0 if rb == "G" else 0.0,
        "alt_is_a": 1.0 if ab == "A" else 0.0,
        "creates_gt": 1.0 if (a_gt and not r_gt) else 0.0,
        "disrupts_gt": 1.0 if (r_gt and not a_gt) else 0.0,
        "creates_ag": 1.0 if (a_ag and not r_ag) else 0.0,
        "disrupts_ag": 1.0 if (r_ag and not a_ag) else 0.0,
        "ese_delta": float(ese_a - ese_r),
        "ess_delta": float(ess_a - ess_r),
        "donor_pwm_max_delta": float(best_signed),
        "donor_pwm_abs_delta": float(best_abs),
    }


def compute_codon_usage_deltas(ref_codon: str | None, alt_codon: str | None) -> tuple[float, float, float]:
    """Compute (delta_rscu, delta_log_cai, abs_delta_rscu) from ref/alt DNA codons."""
    if not ref_codon or not alt_codon:
        return 0.0, 0.0, 0.0
    rc = ref_codon.upper().replace("U", "T")
    ac = alt_codon.upper().replace("U", "T")
    if rc not in HUMAN_RSCU or ac not in HUMAN_RSCU:
        return 0.0, 0.0, 0.0
    dr = HUMAN_RSCU[ac] - HUMAN_RSCU[rc]
    dc = math.log(max(HUMAN_CAI_W[ac], 1e-6)) - math.log(max(HUMAN_CAI_W[rc], 1e-6))
    return float(dr), float(dc), float(abs(dr))


def compute_vienna_rna_batch(
    ref_seqs: list[str],
    alt_seqs: list[str],
    window_nt: int = 120,
) -> tuple[pd.DataFrame, float]:
    """Run real local ViennaRNA v2.8.0 folding on (ref, alt) windows and return features + measured ms/var."""
    import RNA

    n = len(ref_seqs)
    signed_dmfe = np.zeros(n, dtype=np.float32)
    abs_dmfe = np.zeros(n, dtype=np.float32)
    bp_diff = np.zeros(n, dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n):
        rs = ref_seqs[i].upper().replace("T", "U")
        as_ = alt_seqs[i].upper().replace("T", "U")
        if len(rs) > window_nt:
            mid = len(rs) // 2
            lo = max(0, mid - window_nt // 2)
            rs = rs[lo : lo + window_nt]
            as_ = as_[lo : lo + window_nt]
        if len(rs) < 20 or len(rs) != len(as_):
            continue
        ss_r, mfe_r = RNA.fold(rs)
        ss_a, mfe_a = RNA.fold(as_)
        dm = float(mfe_a - mfe_r)
        signed_dmfe[i] = dm
        abs_dmfe[i] = abs(dm)
        # Hamming base-pairing structure change fraction
        diff_cnt = sum(1 for a_c, b_c in zip(ss_r, ss_a) if a_c != b_c)
        bp_diff[i] = float(diff_cnt / max(len(ss_r), 1))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_var = elapsed_ms / max(n, 1)

    df = pd.DataFrame(
        {
            "vienna_signed_dmfe": signed_dmfe,
            "vienna_abs_dmfe": abs_dmfe,
            "vienna_bp_diff": bp_diff,
        }
    )
    return df, float(ms_per_var)
