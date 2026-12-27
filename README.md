# BW-CRISPR-PRISM

**Commercial-Permissive Multi-Study Human CRISPR-Cas9 sgRNA On-Target Editing Efficiency Prediction & Split-Conformal Guide Screening**  
*Frontiers of Intelligence* Gene Therapy & Precision Medicine Pillar #6 | BespokeWorks AI Ltd (Theo Coleman)

![BW-CRISPR-PRISM Dashboard](results/bw_crispr_prism_dashboard.png)

## Key Verified Results (21,970 Deduplicated Guides, 3 Studies x 5 Seeds = 15 Zero-Overlap Splits)

- **3-Regime Macro Performance:** Spearman **rho = 0.5838** (Friedman Rank **1.60**, p = 3.77e-19), Pearson **r = 0.5876**, **RMSE = 0.1801**, High-Efficiency **AUROC = 0.7746**, **EF5% = 2.31x**, **EF10% = 2.19x**.
- **Per-Study Zero-Overlap Spearman rho:**
  - `Kim2019_SeqDisjoint` (`13,352` guides, `0/5` shared 20-nt spacers or 12-nt seeds): **0.7904** (RMSE `0.1380`, AUROC `0.8833`, EF5% `2.86x`).
  - `Azimuth_GeneDisjoint` (`4,379` guides across `17` genes, `0/5` shared genes): **0.5086** (RMSE `0.2452`, AUROC `0.7189`, EF5% `2.10x`).
  - `Hart2016_GeneDisjoint` (`4,239` endogenous guides across `829` human genes, `0/5` shared genes): **0.4524** (RMSE `0.1572`, AUROC `0.7216`, EF5% `1.97x`).
- **Split-Conformal 90% Editing Intervals:** **89.74%** macro locked-test empirical coverage.
- **OP-16 Zero-Leakage Proofs:** Exact `0.000000e+00` live hostile `+1e9` test-label corruption drift, 5-seed shuffled-target null rho = `0.0035` (AUROC `0.5045`), 100% commercial-permissive weights (zero TabPFN v2.5).

## Reproducibility

```bash
python fetch_crispr_and_thermo.py
python bw_crispr_prism_engine.py
python plot_crispr_prism.py
python -B -m pytest -v test_crispr_op16.py
```

Full tables, ablations, cross-study zero-shot transfer receipts, and honest scientific disclosures are in `BW_CRISPR_PRISM_REPORT.md` and `results/crispr_prism_summary.json`.
