# Deterministic Seed Manifest (`SEED_MANIFEST.md`)

All stochastic operations in `silent_voi` are controlled by explicit integer seeds locked prior to empirical execution (zero process-salted `hash()` calls):

| Component | Seed | Purpose |
| :--- | :---: | :--- |
| Global Master Seed | `20261206` | Deterministic reproducibility anchor |
| Stage-A Pilot Bank (Small & Moderate) | `20261206 + p` (`p = 0..199`) | 200 independent box-constrained Neyman pilots + 20 Gaussian null channels |
| Stage-A Twin Portfolio Audit | `30261206 + p` (`p = 0..49`) | 50 sequential correlation-pruned vs. one-shot portfolio pilots ($B = 3, 5$) |
| Stage-B Nested GroupKFold | Deterministic gene-name sort | 5-fold outer $\times$ 3-fold inner zero-gene-leakage splits |
| Stage-B Gene-Cluster Bootstrap | `40261206` (`B = 10,000`) | Paired gene-cluster ratio bootstrap CIs & Davison–Hinkley $p$ |
| Missed-Needle Cluster UB Bootstrap | `45261206` (`B = 10,000`) | Cluster-level 95% upper bound on missed functional needles |
| Guardrail Synthetic Controls | `90261206` | Offline pre-run guardrail suite (`G-01`–`G-09`) |
