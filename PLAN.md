# Pre-Registered Study Protocol & Statistical Analysis Plan (`PLAN.md`)

**Locked Prior to Data Extraction & Empirical Execution:** `2026-12-06`  
**Study Title:** *Silent-VOI: Budgeted Two-Phase Foundation-Model Discovery and Value-of-Information Triage for Rare Functional Synonymous and Non-Protein-Altering RNA Variants*  
**Principal Investigator:** Wayne A. Satz, MD (`satzwa@temple.edu`; ORCID `0000-0003-3090-3852`), Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University, Philadelphia, PA 19140, USA  
**Research-Use Framing:** All analyses are strictly retrospective, *in silico*, and framed exclusively in terms of predicted molecular/functional impact (splicing disruption, RNA abundance, codon/mRNA effects) and retrospective benchmark triage. No clinical diagnosis or medical advice is provided.

---

## 1. Anti-Drift & Operationalization Contract (All 8 Gates Prespecified)

1. **True Needle-in-a-Haystack Regime (`0.17%–3.73%`):**
   - **Pillar 1 (`MFASS`, Cheung et al. *Molecular Cell* 2019 — 100% Receipt-Bias-Free Experimental Wet-Lab Splicing):**
     - Primary synonymous cohort: ALL `4,778` pure synonymous ExAC SNVs (`178` experimental Splice-Disrupting Variants [SDVs], `v2_dpsi <= -0.5`, **`3.73%`** prevalence, **`78.1%` deep-exonic `> 3 bp`** from exon edge).
     - Companion expanded non-protein-altering cohort: ALL `18,173` non-protein-altering SNVs (`4,778` pure synonymous + `13,395` intronic; `599` SDVs, **`3.30%`** prevalence) across `2,198` exons.
   - **Pillar 2 (`ACMG SF v3.2`, 81 Actionable Clinical Genes on ClinVar GRCh38 Nov 30, 2026 Snapshot — 100% Label-Free External Clinical Panel):**
     - Exhaustive `1-star+` purely synonymous GRCh38 SNVs (`p.Xxx123=` with zero protein-altering consequence): ALL **`62,814`** variants (**`107` P/LP vs. `62,707` B/LB**, **`0.170%`** exact natural prevalence; zero subsampling, zero outcome-conditioned gene selection).
     - Prespecified sensitivity slices: (a) **`2-star+` high-confidence** (`82` P/LP / `31,171` B/LB = `0.262%`), (b) **strictly prospective Post-July-2025 temporal holdout** (`LastEvaluated >= 2025-07-01`, strictly post-AlphaGenome release: `43` P/LP / `20,309` B/LB = `0.211%`), and (c) **`Exon-Edge (<= 3 bp)` vs. `Deep-Exonic (> 3 bp)`** stratification (testing performance where simple exon-boundary rules are blind).
2. **Zero Overlap With Papers 1–4:**
   - Paper 4 (`vus-collision`) analyzed human **missense** protein variants (`ProteinGym` + ClinVar missense). `Silent-VOI` strictly excludes all missense/nonsense/frameshift variants (`0` shared variant IDs with Paper 4, verified by automated guardrail `G-01`).
3. **Zero `AVI_SCORE` & Zero `gnomAD AF` Circularity (`G-02`):**
   - `AlphaGenome AVI_SCORE` (composite meta-score) is **strictly excluded** from all Stage-1 and Stage-2 features to prevent any ClinVar/gnomAD meta-model contamination. Only **pure zero-shot 1Mb sequence-to-function channels** (`MERGED_SPLICING`, `SPLICE_SITES`, `MAX_ABS_RNA_SEQ`, `MAX_ABS_POLYADENYLATION`, `MAX_ABS_ATAC`, `MAX_ABS_DNASE`, `MAX_ABS_CHIP_TF`, `MAX_ABS_CHIP_HISTONE`, `MAX_ABS_CAGE`, `MAX_ABS_PROCAP`, `MAX_ABS_CONTACT_MAPS`) are used.
   - Primary ClinVar analyses are **strictly allele-frequency-free** (no `gnomAD AF` in Stage-1/Stage-2, eliminating ACMG `BA1`/`BS1`/`PM2` label circularity).
4. **100% Strictly Inductive Preprocessing (Zero Deployment Paradox, `G-03`):**
   - Zero transductive full-assay/full-gene test-group rank normalization. All Stage-2 model outputs use strictly inductive raw scores standardized solely via training-fold statistics (`fit` on train fold, `transform` on held-out test fold).
5. **100% Measured Per-Variant Wall-Clock Compute Ladder (Zero Fabricated Costs, `G-04`):**
   - Every channel's per-variant inference latency (ms/variant) is directly measured on this exact Apple Silicon (`arm64`, 64 GB, MPS) machine and live `AlphaGenome` API:
     - **Stage-1 (`~0.05 ms/var`, zero GPU):** GENCODE v46 exon/splice geometry (`dist_to_donor`, `dist_to_acceptor`, `dist_to_edge`, `exon_len`, `rel_exon_pos`), hexamer ESE/ESS splicing motif delta, codon usage delta ($\Delta\text{RSCU}$, $\Delta\text{CAI}$), nucleotide/GC/CpG transition features, and canonical splice-consensus PWM delta.
     - **Tier 1 (fast CPU/conservation/RNA folding, `~1–15 ms/var`):** `phyloP`, `phastCons`, `CACTUS_241_WAY`, `CADD`, `DANN`, `fitCons`, `LINSIGHT` (Pillar 1), and local **`ViennaRNA` v2.8.0** ($\Delta\text{MFE}$ & ensemble free-energy delta, measured `~12 ms/var`).
     - **Tier 2 (mid-cost deep RNA/splicing/codon models, `~15–200 ms/var`):** `HAL`, `SPANR` (Pillar 1), **`OpenSpliceAI`** PyTorch MANE (`80nt`, `400nt`, `2000nt`, `10000nt` context tiers), and **`CodonFM`** NVIDIA RoPE Transformer weights (`80M`, `600M`, `1B`, `1B-CDWT`) running natively in pure PyTorch SDPA on Apple Silicon MPS.
     - **Tier 3 (heavy 1Mb frontier, measured `1,170 ms/var`):** **`AlphaGenome`** pure zero-shot 1Mb sequence-to-function channels (`MERGED_SPLICING`, `SPLICE_SITES`, `MAX_ABS_RNA_SEQ`, `MAX_ABS_POLYADENYLATION`, and chromatin/TF tracks).
6. **Honest Stage-A Full-Catalog Discovery & Same-Estimator Null FWER (`G-05`, `G-06`):**
   - Evaluates **ALL candidate channels** (zero oracle shortlisting!), using the **exact same model class and `Gene`/`Exon`-grouped `GroupKFold`** across oracle, pilots, and **20 injected $\mathcal{N}(0,1)$ pure-noise channels** (zero 1-parameter shortcuts).
   - Evaluates **both small (`n_pilot = 400`) and moderate (`n_pilot = 1,200`)** rare-event stratified Neyman pilots comparing `bc_offset` vs. `ipw` vs. `no_offset` candidly on both near-threshold Beta-score gain RMSE and Top-1/Top-3/Kendall's $\tau$ ranking.
   - Correlation-penalized sequential twin pruning (`exp(-3 * max r^2)`, labeled accurately with zero false "Beta–KL" claim and zero hardcoded family lookup in Stage-B).
7. **Fair Stage-B Comparator Ladder & Compute-Constrained Pareto Frontiers (`G-07`, `G-08`):**
   - Strictly nested `5-fold` outer $\times$ `3-fold` inner `GroupKFold` grouped by **`GeneSymbol` / `ensembl_gene_id`** (zero gene/exon leakage across folds).
   - Primary evaluation: **Compute-Constrained Pareto Frontier** (Recall@Budget, Enrichment Factor, AUPRC, and Vickers Net Benefit at fixed measured compute budgets: `5%`, `10%`, `25%`, `50%`, `100%` of frontier compute—no arbitrary GPU-to-TP dollar conversion!).
   - Secondary evaluation: **Transparent Break-Even Cost Sweep** (`0x` free-compute reversal through `3x`, anchored to measured wall-clock latency + explicit wet-lab RT-PCR/minigene validation economics).
   - Fair comparator roster: `Stage1_Only`, `CostOptimal_Single_100` (best single channel at each cost tier), `HeavyFrontier_100` (`AlphaGenome 1MB`), `BU_CostOptimal` (inner-CV-tuned probability band on the *same* cost-optimal single channel), `BU_Frontier` (probability band on `AlphaGenome 1MB`), `BinVOI_Frontier`, `SilentVOI` (multi-tier coherent 7-node Gauss–Hermite VOI), and `Hybrid_Ensemble` (multi-modality consensus).
8. **Cluster-Robust Inference, Reproducibility & Audit Gates (`G-09`):**
   - All contrasts use `B = 10,000` paired **gene-cluster ratio bootstraps** (Davison–Hinkley floor $p \ge 0.0002$) with Holm step-down adjustment, cluster-bootstrap 95% upper bounds on missed-needle ledgers (reporting **both** fraction of skipped rows AND fraction of frontier-caught true needles missed + EF retention), and exact subgroup additive reconciliation (`Exon-Edge` + `Deep-Exonic`).
   - All `9` offline pre-run guardrail tests (`G-01`–`G-09` in `tests/test_guardrails.py`) must pass `100%` BEFORE running any Stage-A or Stage-B empirical script.
