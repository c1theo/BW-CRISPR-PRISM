# BW-CRISPR-PRISM: Commercial-Permissive Multi-Study Human CRISPR-Cas9 sgRNA On-Target Editing Efficiency Prediction & Split-Conformal Guide Screening

**Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Programme:** *Frontiers of Intelligence* Gene Therapy & Precision Medicine Pillar #6  
**Compliance:** 100% Commercial-Permissive Weights Only (MIT / Apache-2.0 / BSD-3, Zero TabPFN v2.5) | Local RTX 4060 (`$0.00` paid cloud spend, `0` Colab VMs)  

## 1. Executive Summary

We present **BW-CRISPR-PRISM**, a strictly leak-free, 100% commercial-permissive quantitative CRISPR-Cas9 sgRNA on-target editing-efficiency engine evaluated across **3 official landmark human SpCas9 datasets (22,923 raw measurements deduplicated into 21,970 canonical 30-nt NGG guides) x 5 strict zero-overlap seeds = 15 locked splits**:

1. **`Kim2019_SeqDisjoint`** (Kim et al., *Science Advances* 2019 `DeepSpCas9 / HT_Cas9`): `13,352` unique 30-nt SpCas9 guides grouped into `13,300` Union-Find 12-nt seed/core clusters (`0/5` shared 20-nt spacers or 12-nt PAM-proximal seeds across train/val/test).
2. **`Azimuth_GeneDisjoint`** (Doench et al., *Nature Biotechnology* 2016 `Rule Set 2 / Azimuth`): `4,379` unique 30-nt guides across `17` human/mouse target genes (`0/5` shared target genes or spacers across train/val/test).
3. **`Hart2016_GeneDisjoint`** (Hart et al., *Cell* 2015 / Haeussler et al., *Genome Biology* 2016 `HCT116`): `4,239` endogenous human knockout guides across `829` essential human genes (`0/5` shared genes or spacers across train/val/test).

Fusing **104 strictly sequence-intrinsic biophysical features** (exact SantaLucia 1998 DNA:DNA duplex and Sugimoto 1995 RNA:DNA hybrid nearest-neighbor thermodynamics, unidirectional 3'-to-5' PAM-to-distal R-loop zipping activation-energy barriers, exact vectorized Nussinov-weighted sgRNA self-folding and SpCas9 direct-repeat scaffold-interference dynamic programming, and Pol-III `TTTT` / `GCC` stalling motifs) with **700 position-specific mono/dinucleotide and regional k-mer encodings** across **7 diverse base learners** (`Ridge_Linear`, `RandomForest`, `LightGBM`, `CatBoost`, `XGBoost`, canonical GPU `DeepSpCas9_CNN`, and our RTX 4060 `DilatedAttn_ThermoFiLM_Net` combining multi-scale dilated 1D convolutions, deterministic relative-position multi-head self-attention, thermodynamic FiLM conditioning, pairwise ranking regularization, and top-5 validation SWA) via locked-validation 200-bootstrap SLSQP SuperLearner stacking:

- **3-Regime Macro Headline (`15` Zero-Overlap Splits):** **BW-CRISPR-PRISM** achieves Macro Spearman **rho = 0.5838** (Friedman Avg Rank **1.60**, chi^2=107.99, p=3.77e-19), Macro Pearson **r = 0.5876** (Rank **1.47**), Macro **RMSE = 0.1801** (Rank **1.67**), High-Efficiency **AUROC = 0.7746**, **EF5% = 2.31x**, and **EF10% = 2.19x**.
- **Split-Conformal 90% Editing-Efficiency Intervals:** Validation-calibrated finite-sample Split-Conformal intervals achieve **89.74%** empirical locked-test coverage across all 3 studies.
- **OP-16 Zero-Trust Verification:** Exact **`0.000000e+00`** drift across all 10 models under live hostile `+1e9` test-label corruption, 5-seed shuffled-target null Spearman rho = `0.0035` (AUROC `0.5045`), and `< 1e-10` independent NPZ replay parity.

![BW-CRISPR-PRISM 4-Panel Dashboard](results/bw_crispr_prism_dashboard.png)

## 2. Verbatim 3-Regime Macro Leaderboard Across All 10 Models (15 Zero-Overlap Splits)

| Rank | Model | Macro Spearman rho | Macro Pearson r | Macro RMSE | Macro AUROC | Macro EF5% | Macro EF10% | Friedman Rk (rho) | Wilcoxon rho vs PRISM (N=15) | Wilcoxon RMSE vs PRISM (N=15) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | **BW-CRISPR-PRISM** | **0.5838** | **0.5876** | **0.1801** | **0.7746** | **2.31x** | **2.19x** | 1.60 | **Reference** | **Reference** |
| 2 | `Abl_NoCNN` | 0.5806 | 0.5830 | 0.1816 | 0.7722 | 2.26x | 2.16x | 2.20 | 13W-2L (0.0353) | 11W-4L (0.0084) |
| 3 | `Abl_NoThermo` | 0.5775 | 0.5801 | 0.1822 | 0.7724 | 2.31x | 2.18x | 3.20 | 10W-5L (0.1514 NS) | 10W-5L (0.0084) |
| 4 | `LightGBM` | 0.5730 | 0.5751 | 0.1825 | 0.7679 | 2.27x | 2.14x | 4.20 | 15W-0L (6.10e-05) | 15W-0L (6.10e-05) |
| 5 | `XGBoost` | 0.5701 | 0.5727 | 0.1830 | 0.7657 | 2.19x | 2.13x | 5.47 | 14W-1L (1.22e-04) | 14W-1L (1.22e-04) |
| 6 | `CatBoost` | 0.5675 | 0.5703 | 0.1835 | 0.7666 | 2.21x | 2.19x | 5.20 | 15W-0L (6.10e-05) | 15W-0L (6.10e-05) |
| 7 | `Ridge_Linear` | 0.5548 | 0.5565 | 0.1863 | 0.7608 | 2.27x | 2.13x | 7.20 | 14W-1L (1.22e-04) | 15W-0L (6.10e-05) |
| 8 | `DeepSpCas9_CNN` | 0.5449 | 0.5464 | 0.1878 | 0.7558 | 2.24x | 2.13x | 8.67 | 15W-0L (6.10e-05) | 15W-0L (6.10e-05) |
| 9 | `DilatedAttn_ThermoFiLM_Net` | 0.5419 | 0.5475 | 0.1892 | 0.7517 | 2.18x | 2.07x | 8.27 | 15W-0L (6.10e-05) | 15W-0L (6.10e-05) |
| 10 | `RandomForest` | 0.5330 | 0.5379 | 0.1916 | 0.7477 | 2.12x | 2.06x | 9.00 | 15W-0L (6.10e-05) | 15W-0L (6.10e-05) |

*Friedman omnibus across 15 zero-overlap splits: Spearman rho chi^2 = 107.99 (p = 3.77e-19), Pearson r chi^2 = 108.51 (p = 2.95e-19), RMSE chi^2 = 109.30 (p = 2.04e-19), AUROC chi^2 = 89.30 (p = 2.25e-15).*

## 3. Per-Regime Breakdown & Split-Conformal 90% Guarantees

| Regime (5 Zero-Overlap Seeds) | DeepSpCas9_CNN (rho / r / RMSE) | Abl_NoThermo (rho / RMSE) | Abl_NoCNN (rho / RMSE) | DilatedAttn_ThermoFiLM (rho / RMSE) | BW-CRISPR-PRISM (rho / r / RMSE / AUROC) | EF5% / EF10% | Split-Conformal 90% Cov (Width) |
|---|---|---|---|---|---|---|---|
| `Kim2019_SeqDisjoint` | 0.7559 / 0.7649 / 0.1480 | 0.7833 / 0.1412 | 0.7856 / 0.1405 | 0.7637 / 0.1494 | **0.7904** / **0.7990** / **0.1380** / **0.8833** | 2.86x / 2.71x | 89.91% +/- 1.33% (W=0.448) |
| `Azimuth_GeneDisjoint` | 0.4600 / 0.4689 / 0.2542 | 0.4879 / 0.2489 | 0.5018 / 0.2470 | 0.4696 / 0.2522 | **0.5086** / **0.5210** / **0.2452** / **0.7189** | 2.10x / 2.02x | 89.48% +/- 2.77% (W=0.776) |
| `Hart2016_GeneDisjoint` | 0.4189 / 0.4054 / 0.1611 | 0.4613 / 0.1567 | 0.4546 / 0.1571 | 0.3924 / 0.1659 | **0.4524** / **0.4429** / **0.1572** / **0.7216** | 1.97x / 1.85x | 89.84% +/- 2.15% (W=0.508) |

## 4. Cross-Study Zero-Shot Transfer (Surrogate Kim2019 -> Endogenous Human Genes)

Models trained strictly on `Kim2019_SeqDisjoint` (5-seed ensemble average, zero retraining on endogenous screens) evaluated on strictly spacer-disjoint endogenous human guides:

| Transfer Target (Strictly Disjoint Guides) | DeepSpCas9_CNN rho | Abl_NoThermo rho | DilatedAttn_ThermoFiLM rho | BW-CRISPR-PRISM rho | PRISM AUROC | PRISM EF5% |
|---|---:|---:|---:|---:|---:|---:|
| Kim2019 -> `Azimuth_GeneDisjoint` (n=681; 3,698 overlapping guides purged) | 0.4774 | 0.4891 | 0.4895 | **0.4959** | 0.7084 | 2.07x |
| Kim2019 -> `Hart2016_GeneDisjoint` (n=4,207; 32 overlapping guides purged) | 0.4538 | 0.4663 | 0.4590 | **0.4741** | 0.7208 | 1.82x |

## 5. Locked-Validation Bootstrap SuperLearner Mean Weights

| Regime | Ridge | RF | LightGBM | CatBoost | XGBoost | DeepSpCas9_CNN | DilatedAttn_ThermoFiLM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Kim2019_SeqDisjoint` | 0.055 | 0.001 | 0.253 | 0.127 | 0.021 | 0.280 | 0.263 |
| `Azimuth_GeneDisjoint` | 0.025 | 0.002 | 0.172 | 0.040 | 0.180 | 0.305 | 0.275 |
| `Hart2016_GeneDisjoint` | 0.091 | 0.026 | 0.137 | 0.089 | 0.269 | 0.229 | 0.160 |

## 6. Official Upstream Data Provenance (SHA-256 Pinned)

| Canonical File | Bytes | SHA-256 | Citation |
|---|---:|---|---|
| `kim_2019_htcas9.xlsx` | 1,569,937 | `c6f1472d474cd2b8c466e0e7a6317399c8aad714f9f0062d03edad05f2f59b30` | Kim et al., Science Advances 2019 (DeepSpCas9 / HT_Cas9 13,374 30-nt SpCas9 guides) |
| `azimuth_2016_fc_res.csv` | 510,632 | `97a4fda9481985d5e4ea6b18bb52e17b1c953913fbb901f56a134ec3c31f2972` | Doench et al., Nature Biotechnology 2016 (Rule Set 2 / Azimuth 5,310 human/mouse gene-annotated guides) |
| `hart_2016_hct116.tsv` | 1,277,544 | `68705c34adb94b40704dc83a069e9d32cf2a41703aa386ded6dd81130813b037` | Hart et al., Cell 2015 / Haeussler et al., Genome Biology 2016 (HCT116 endogenous essential-gene knockouts) |

## 7. Honest Scientific Disclosures & OP-16 Audit Receipts

1. **Thermodynamic & Secondary-Structure Ablation (`Abl_NoThermo`):** Adding our 104-D SantaLucia DNA:DNA + Sugimoto RNA:DNA R-loop barrier + vectorized Nussinov sgRNA hairpin/scaffold-interference DP biophysics lifts 3-regime Macro Spearman rho from 0.5775 to **0.5838** (10W-5L, Wilcoxon p=0.1514) and reduces Macro RMSE from 0.1822 to **0.1801** (p=0.0084).
2. **Neural Sequence Architecture Ablation (`Abl_NoCNN`):** Adding our RTX 4060 `DilatedAttn_ThermoFiLM_Net` and `DeepSpCas9_CNN` sequence models lifts 3-regime Macro Spearman rho from 0.5806 to **0.5838** (13W-2L, Wilcoxon p=0.0353) and reduces Macro RMSE from 0.1816 to **0.1801** (p=0.0084).
3. **Published Kim et al. 2019 `DeepSpCas9_CNN` Comparison:** BW-CRISPR-PRISM beats `DeepSpCas9_CNN` 15W-0L on Spearman rho (0.5838 vs 0.5449, p=6.10e-05) and 15W-0L on RMSE (0.1801 vs 0.1878, p=6.10e-05).
4. **Cross-Study Overlap Discovery & Purging:** Raw `kim.xlsx` contained 15 overlapping spacers between its original train and test sheets (purged via 20-nt deduplication and 12-mer seed/core Union-Find clustering), and 3,698 guides overlapped between Kim2019 and Doench2016 Azimuth (purged completely prior to cross-study zero-shot transfer evaluation).
5. **Finite-Sample Gene-Disjoint Conformal Variance:** Because `Azimuth_GeneDisjoint` spans only 17 total target genes (holding out 3 to 5 unseen genes per validation/test split), finite-sample Split-Conformal 90% coverage exhibits expected gene-level variance (89.48% +/- 2.77%) compared to the tighter coverage on `Kim2019_SeqDisjoint` (89.91% +/- 1.33%) and `Hart2016_GeneDisjoint` (89.84% +/- 2.15%).
6. **Scope & Clinical Boundary:** BW-CRISPR-PRISM is a quantitative on-target SpCas9 editing-efficiency research benchmark. Clinical gene-therapy guide selection additionally requires genome-wide off-target cleavage profiling, chromatin accessibility, and regulatory validation.
8. **Non-Significant Wilcoxon Spearman Pairs Disclosed (p >= 0.05):** `Abl_NoThermo` (10W-5L, p=0.1514).
