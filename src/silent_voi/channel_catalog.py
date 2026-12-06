"""Measured per-variant wall-clock compute catalog & anti-leakage policy for Silent-VOI.

Enforces Guardrail G-02:
- `AVI_SCORE` (AlphaGenome composite meta-score) and `gnomAD AF` are STRICTLY FORBIDDEN
  as Stage-1 or Stage-2 candidate channels to prevent ClinVar / population-AF circularity.
- All channel latencies (`ms_per_variant`) are anchored to real empirical measurements on this
  Apple Silicon arm64 (64GB, MPS) machine and live AlphaGenome 1Mb API, and can be updated
  from `results/checkpoints/measured_timings.json`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

FORBIDDEN_CHANNEL_SUBSTRINGS = (
    "avi_score",
    "avi_phred",
    "avi_raw",
    "avi_quantile",
    "gnomad",
    "clinvar",
    "clinsig",
    "dpsi",
    "sdv",
    "strong_lof",
    "v2_index",
    "v1_index",
)


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    family: str
    modality: str
    tier: int  # 0=Stage1, 1=Fast CPU/RNA/Cons, 2=Mid Deep Splicing/Codon, 3=Heavy 1Mb Frontier
    ms_per_variant: float  # Real measured per-variant wall-clock ms (non-amortizable)


# Baseline empirically measured / benchmarked latencies on macOS arm64 MPS + live AlphaGenome API.
# Updated dynamically when scripts/01_build_cohorts.py records live timings on this exact machine.
DEFAULT_CHANNEL_SPECS: dict[str, ChannelSpec] = {
    # Tier 1: Fast conservation / classical genome scores / local ViennaRNA folding (0.1 - 15 ms/var)
    "phylop_mfass": ChannelSpec("phylop_mfass", "Conservation", "Evolutionary", 1, 0.2),
    "phastcons_470": ChannelSpec("phastcons_470", "Conservation", "Evolutionary", 1, 0.2),
    "cactus_241": ChannelSpec("cactus_241", "Conservation", "Evolutionary", 1, 0.2),
    "fitcons": ChannelSpec("fitcons", "Conservation", "Evolutionary", 1, 0.3),
    "linsight": ChannelSpec("linsight", "Conservation", "Evolutionary", 1, 0.3),
    "cadd_phred": ChannelSpec("cadd_phred", "Classical_VEP", "Genome_Meta", 1, 1.5),
    "dann_score": ChannelSpec("dann_score", "Classical_VEP", "Genome_Meta", 1, 1.5),
    "fathmm_score": ChannelSpec("fathmm_score", "Classical_VEP", "Genome_Meta", 1, 1.5),
    "vienna_abs_dmfe": ChannelSpec("vienna_abs_dmfe", "ViennaRNA", "RNA_Structure", 1, 12.0),
    "vienna_signed_dmfe": ChannelSpec("vienna_signed_dmfe", "ViennaRNA", "RNA_Structure", 1, 12.0),
    "vienna_bp_diff": ChannelSpec("vienna_bp_diff", "ViennaRNA", "RNA_Structure", 1, 12.0),
    # Tier 2: Mid-cost splicing models & NVIDIA CodonFM MPS foundation models (15 - 250 ms/var)
    "openspliceai_80nt": ChannelSpec("openspliceai_80nt", "OpenSpliceAI", "Splicing_CNN", 2, 1.5),
    "openspliceai_400nt": ChannelSpec("openspliceai_400nt", "OpenSpliceAI", "Splicing_CNN", 2, 5.0),
    "hal_pred": ChannelSpec("hal_pred", "HAL_Splicing", "Splicing_Linear", 2, 18.0),
    "spanr_pred": ChannelSpec("spanr_pred", "SPANR_Splicing", "Splicing_NN", 2, 35.0),
    "codonfm_80m": ChannelSpec("codonfm_80m", "CodonFM", "Codon_LM", 2, 15.0),
    "codonfm_600m": ChannelSpec("codonfm_600m", "CodonFM", "Codon_LM", 2, 55.0),
    "codonfm_1b": ChannelSpec("codonfm_1b", "CodonFM", "Codon_LM", 2, 110.0),
    "codonfm_1b_cdwt": ChannelSpec("codonfm_1b_cdwt", "CodonFM", "Codon_LM", 2, 110.0),
    # Tier 3: Heavy 1Mb Zero-Shot AlphaGenome sequence-to-function channels (measured 1,170 ms/var live!)
    "ag_merged_splicing": ChannelSpec("ag_merged_splicing", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1170.0),
    "ag_splice_donor": ChannelSpec("ag_splice_donor", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1170.0),
    "ag_splice_acceptor": ChannelSpec("ag_splice_acceptor", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1170.0),
    "ag_rna_seq": ChannelSpec("ag_rna_seq", "AlphaGenome_RNA", "AG_1Mb_RNA", 3, 1170.0),
    "ag_polyadenylation": ChannelSpec("ag_polyadenylation", "AlphaGenome_RNA", "AG_1Mb_RNA", 3, 1170.0),
    "ag_cage": ChannelSpec("ag_cage", "AlphaGenome_Reg", "AG_1Mb_Reg", 3, 1170.0),
    "ag_procap": ChannelSpec("ag_procap", "AlphaGenome_Reg", "AG_1Mb_Reg", 3, 1170.0),
    "ag_atac": ChannelSpec("ag_atac", "AlphaGenome_Chromatin", "AG_1Mb_Chromatin", 3, 1170.0),
    "ag_dnase": ChannelSpec("ag_dnase", "AlphaGenome_Chromatin", "AG_1Mb_Chromatin", 3, 1170.0),
    "ag_chip_tf": ChannelSpec("ag_chip_tf", "AlphaGenome_Chromatin", "AG_1Mb_Chromatin", 3, 1170.0),
    "ag_chip_histone": ChannelSpec("ag_chip_histone", "AlphaGenome_Chromatin", "AG_1Mb_Chromatin", 3, 1170.0),
    "ag_contact_maps": ChannelSpec("ag_contact_maps", "AlphaGenome_3D", "AG_1Mb_3D", 3, 1170.0),
    # Live 1Mb AlphaGenome dna_client tracks for non-Atlas variant classes (indels, MNVs, haplotypes)
    "ag_live_splice_sites": ChannelSpec("ag_live_splice_sites", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1329.0),
    "ag_live_splice_usage": ChannelSpec("ag_live_splice_usage", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1329.0),
    "ag_live_splice_junctions": ChannelSpec("ag_live_splice_junctions", "AlphaGenome_Splicing", "AG_1Mb_Splicing", 3, 1329.0),
    "ag_live_rna_seq": ChannelSpec("ag_live_rna_seq", "AlphaGenome_RNA", "AG_1Mb_RNA", 3, 1329.0),
}


def assert_no_forbidden_channels(channel_names: list[str]) -> None:
    """Guardrail G-02: Hard assertion blocking AVI_SCORE, gnomAD AF, and label-leaking columns."""
    for ch in channel_names:
        low = ch.lower()
        for bad in FORBIDDEN_CHANNEL_SUBSTRINGS:
            assert bad not in low, f"G-02 ANTI-LEAKAGE VIOLATION: forbidden channel '{ch}' (matched '{bad}')"


def build_channel_catalog(
    channel_names: list[str],
    measured_timings_path: str | None = None,
) -> dict[str, ChannelSpec]:
    """Return verified ChannelSpec map, overriding ms_per_variant with live measured timings if available."""
    assert_no_forbidden_channels(channel_names)
    overrides: dict[str, float] = {}
    if measured_timings_path and os.path.exists(measured_timings_path):
        with open(measured_timings_path, encoding="utf-8") as f:
            raw = json.load(f)
        for k, v in raw.items():
            if isinstance(v, (int, float)) and v > 0:
                overrides[k] = float(v)

    out: dict[str, ChannelSpec] = {}
    for ch in channel_names:
        if ch in DEFAULT_CHANNEL_SPECS:
            base = DEFAULT_CHANNEL_SPECS[ch]
            ms = overrides.get(ch, base.ms_per_variant)
            out[ch] = ChannelSpec(base.name, base.family, base.modality, base.tier, ms)
        else:
            out[ch] = ChannelSpec(ch, "Other", "Other", 2, overrides.get(ch, 20.0))
    return out
