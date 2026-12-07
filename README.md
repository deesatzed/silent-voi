# Silent-VOI: Evaluating the Applicability and Limits of Value-of-Information Routing for Compute-Constrained Genomic Prediction

**Author:** Wayne A. Satz, MD (`satzwa@temple.edu`; ORCID: [0000-0003-3090-3852](https://orcid.org/0000-0003-3090-3852))  
**Release:** `v1.3.3` (December 7, 2026)  
**Manuscript:** [`manuscript/main.pdf`](manuscript/main.pdf) ([`manuscript/main.tex`](manuscript/main.tex))

## Overview

Silent-VOI investigates **when** instance-specific Value-of-Information (VOI) routing improves compute-constrained selective feature acquisition over simpler boundary-uncertainty routing (`Cascade_BU`) at identical realized inference expenditure, and **when** simpler routing suffices.

Using three frozen genomic benchmarks (live strictly intronic ACMG small indels, $N=3{,}598$; predictor-independent MFASS splicing assays, $N=18{,}337$; ClinVar ACMG synonymous SNVs, $N=62{,}814$) plus a controlled conjugate Bayesian simulation ($21$ scenarios including right-skewed asymmetric updates), the repository isolates:
1. Complementary multi-model fusion (`FullFusion_100` vs. `HeavyFrontier_100`),
2. Two-stage cascade architecture,
3. Converged kink-free half-line quadrature (`Smooth_GL64`, $<10^{-15}$ error vs. `scipy.integrate.quad`),
4. Learned instance-specific dispersion (`Learned` vs. `Const-σ`, `Perm-σ`, and `DirectGain_RB`), and
5. Regimes where `Cascade_BU` already recovers $\ge 97.7\%$ of ideal utility.

> **Research Use Only:** All *in silico* evaluations are strictly for molecular and functional variant-impact research, never standalone clinical diagnosis.

## Repository Structure

- `src/silent_voi/` — Core library (`voi_math.py`, `stage_a_discovery.py`, `stage_b_triage.py`, `splicing_features.py`, `channel_catalog.py`, `openspliceai_mps.py`, `codonfm_mps.py`).
- `scripts/` — End-to-end data builders (`01a`–`01d`), Stage-A/B & editorial audits (`02`, `02b`–`02g`), automated invariant auditor (`03_verify_invariants.py`), figure generator (`04_make_figures.py`), and programmatic LaTeX table generator (`05_generate_manuscript_tables.py`).
- `results/checkpoints/` — Locked JSON checkpoints for all reported metrics, fold manifests, VEP verification logs, and simulation outputs.
- `tests/test_guardrails.py` — Automated anti-leakage and mathematical guardrail suite (`G-01`–`G-09`).
- `manuscript/` — LaTeX source (`main.tex`, `references.bib`), programmatic tables (`tables/`), 300-DPI figures (`figures/`), and compiled PDF (`main.pdf`).

## Reproducing Verification, Tables, and Manuscript (Zero API Keys Required)

All locked JSON checkpoints are included under `results/checkpoints/`. To verify all automated guardrails, invariants, tables, and the compiled manuscript:

```bash
# 1. Run unit guardrails (8/8 tests)
PYTHONPATH=src pytest -q tests/test_guardrails.py

# 2. Run full 15-point checkpoint invariant audit (15/15 checks)
python3 scripts/03_verify_invariants.py

# 3. Regenerate all 5 LaTeX tables from locked checkpoints
python3 scripts/05_generate_manuscript_tables.py

# 4. Run the controlled Bayesian simulation (Checkpoint 2, 21 scenarios, ~2.5 min)
python3 scripts/02g_checkpoint2_simulation.py

# 5. Compile manuscript PDF (requires tectonic or pdflatex + bibtex)
cd manuscript && tectonic main.tex
```

To re-run the full genomic cohort builders from scratch (`scripts/01a`–`01d`), download MFASS, ClinVar GRCh38 (`variant_summary.txt.gz` and `submission_summary.txt.gz`), GENCODE v46, OpenSpliceAI MANE weights, NVIDIA CodonFM checkpoints, and set `ALPHAGENOME_API_KEY` for live AlphaGenome v1 `dna_client` and Atlas calls.

## License & Attribution

Code is released under the MIT License (`LICENSE`). Third-party dataset terms apply to MFASS, ClinVar, GENCODE, Ensembl, UCSC Genome Browser, gnomAD, ViennaRNA, OpenSpliceAI, NVIDIA CodonFM, and Google DeepMind AlphaGenome / AlphaGenome Atlas.
