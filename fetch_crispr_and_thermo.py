"""
BW-CRISPR-PRISM: Official Multi-Study Human CRISPR-Cas9 Data Fetcher,
Strict Zero-Overlap Sequence/Gene Splitter, and Exact Nearest-Neighbor
Thermodynamic + Secondary-Structure Biophysical Feature Extractor.

Strictly commercial-permissive, 100% deterministic, zero target leakage.
All features are pure functions of the 30-nt target context sequence (4+20+3+3).
"""

import hashlib
import json
import math
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "kim_2019_htcas9.xlsx": {
        "url": "https://raw.githubusercontent.com/OrensteinLab/DeepCRISTL/main/CRISPROn/data/main_dataframes/kim.xlsx",
        "local_alias": "kim.xlsx",
        "citation": "Kim et al., Science Advances 2019 (DeepSpCas9 / HT_Cas9 13,374 30-nt SpCas9 guides)",
    },
    "azimuth_2016_fc_res.csv": {
        "url": "https://raw.githubusercontent.com/MicrosoftResearch/Azimuth/master/azimuth/data/FC_plus_RES_withPredictions.csv",
        "local_alias": "azimuth_fc_res.csv",
        "citation": "Doench et al., Nature Biotechnology 2016 (Rule Set 2 / Azimuth 5,310 human/mouse gene-annotated guides)",
    },
    "hart_2016_hct116.tsv": {
        "url": "https://raw.githubusercontent.com/OrensteinLab/DeepCRISTL/main/data/main_dataframes/u6t7/hart2016-Hct1162lib1Avg.tsv",
        "local_alias": "hart2016_hct116.tsv",
        "citation": "Hart et al., Cell 2015 / Haeussler et al., Genome Biology 2016 (HCT116 endogenous essential-gene knockouts)",
    },
}

BASES = "ACGT"
BASE_IDX = {b: i for i, b in enumerate(BASES)}
DINUCS = [a + b for a in BASES for b in BASES]
DINUC_IDX = {d: i for i, d in enumerate(DINUCS)}
TRINUCS = [a + b + c for a in BASES for b in BASES for c in BASES]
TRINUC_IDX = {t: i for i, t in enumerate(TRINUCS)}

# Exact SantaLucia (1998) Unified DNA:DNA Duplex Nearest-Neighbor Parameters
# (DeltaH in kcal/mol, DeltaS in cal/(mol*K), DeltaG_37 in kcal/mol)
DNA_NN_DH = {
    "AA": -7.9, "TT": -7.9, "AT": -7.2, "TA": -7.2,
    "CA": -8.5, "TG": -8.5, "GT": -8.4, "AC": -8.4,
    "CT": -7.8, "AG": -7.8, "GA": -8.2, "TC": -8.2,
    "CG": -10.6, "GC": -9.8, "GG": -8.0, "CC": -8.0,
}
DNA_NN_DS = {
    "AA": -22.2, "TT": -22.2, "AT": -20.4, "TA": -21.3,
    "CA": -22.7, "TG": -22.7, "GT": -22.4, "AC": -22.4,
    "CT": -21.0, "AG": -21.0, "GA": -22.2, "TC": -22.2,
    "CG": -27.2, "GC": -24.4, "GG": -19.9, "CC": -19.9,
}
DNA_NN_DG37 = {k: DNA_NN_DH[k] - 0.31015 * DNA_NN_DS[k] for k in DINUCS}

# Exact Sugimoto et al. (1995) RNA:DNA Hybrid Nearest-Neighbor Parameters
# Indexed by 5'->3' RNA spacer dinucleotide (using T for U) hybridized to antisense DNA template
# (DeltaH in kcal/mol, DeltaS in cal/(mol*K), DeltaG_37 in kcal/mol)
RNADNA_NN_DH = {
    "AA": -7.8, "AC": -5.9, "AG": -9.1, "AT": -8.3,
    "CA": -9.0, "CC": -9.3, "CG": -16.3, "CT": -7.0,
    "GA": -5.5, "GC": -8.0, "GG": -12.8, "GT": -7.8,
    "TA": -7.8, "TC": -8.6, "TG": -10.4, "TT": -11.5,
}
RNADNA_NN_DS = {
    "AA": -21.9, "AC": -12.3, "AG": -23.5, "AT": -23.9,
    "CA": -26.1, "CC": -23.2, "CG": -47.1, "CT": -19.7,
    "GA": -13.5, "GC": -17.1, "GG": -31.9, "GT": -21.6,
    "TA": -23.2, "TC": -22.9, "TG": -28.4, "TT": -36.4,
}
RNADNA_NN_DG37 = {k: RNADNA_NN_DH[k] - 0.31015 * RNADNA_NN_DS[k] for k in DINUCS}

# Canonical SpCas9 crRNA direct-repeat / tracrRNA scaffold stem (first 22 nt after 20-nt spacer)
SPCAS9_SCAFFOLD_22 = "GTTTTAGAGCTAGAAATAGCAA"

# RNA pairing energy proxy matrix (A, C, G, U/T) for exact Nussinov-weighted secondary structure DP
# GC = 3.0, AU = 1.5, GU wobble = 1.0 (negative free energy magnitude in kcal/mol proxy)
PAIR_WEIGHT = np.array([
    [0.0, 0.0, 0.0, 1.5],  # A pairs with U(T)
    [0.0, 0.0, 3.0, 0.0],  # C pairs with G
    [0.0, 3.0, 0.0, 1.0],  # G pairs with C, U(T)
    [1.5, 0.0, 1.0, 0.0],  # U(T) pairs with A, G
], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_files() -> dict:
    pins = {}
    for canonical_name, meta in SOURCES.items():
        dst = CACHE_DIR / canonical_name
        alias = CACHE_DIR / meta["local_alias"]
        if not dst.exists() and alias.exists():
            dst.write_bytes(alias.read_bytes())
        if not dst.exists():
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "BespokeWorks-CRISPR-PRISM"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dst.write_bytes(r.read())
        pins[canonical_name] = {
            "url": meta["url"],
            "citation": meta["citation"],
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
    return pins


def load_corpora() -> dict:
    """Load, canonicalize, and deduplicate all three official CRISPR-Cas9 corpora."""
    # 1. Kim et al. 2019 HT_Cas9 (Train + Test sheets deduplicated by 20-nt spacer)
    kim_path = CACHE_DIR / "kim_2019_htcas9.xlsx"
    tr = pd.read_excel(kim_path, sheet_name="HT_Cas9_Train")
    te = pd.read_excel(kim_path, sheet_name="HT_Cas9_Test")
    s_tr = tr["Target context sequence (4+20+3+3)"].astype(str).str.strip().str.upper()
    y_tr = tr["Background subtracted indel (%)"].astype(float) / 100.0
    s_te = te["Target context sequence (4+20+3+3)"].astype(str).str.strip().str.upper()
    y_te_col = [c for c in te.columns if "Background subtracted" in str(c)][0]
    y_te = te[y_te_col].astype(float) / 100.0

    raw_kim = pd.concat([
        pd.DataFrame({"seq30": s_tr, "y": y_tr, "orig_sheet": "HT_Cas9_Train"}),
        pd.DataFrame({"seq30": s_te, "y": y_te, "orig_sheet": "HT_Cas9_Test"}),
    ], ignore_index=True)
    raw_kim = raw_kim[raw_kim["seq30"].str.len() == 30].copy()
    raw_kim = raw_kim[raw_kim["seq30"].str.match(r"^[ACGT]{30}$") & raw_kim["y"].notna()].copy()
    raw_kim["spacer20"] = raw_kim["seq30"].str[4:24]
    raw_kim["pam"] = raw_kim["seq30"].str[24:27]
    raw_kim = raw_kim[raw_kim["pam"].str.endswith("GG")].copy()
    raw_kim_n = len(raw_kim)
    overlap_tr_te = len(set(s_tr.str[4:24]) & set(s_te.str[4:24]))
    kim_df = (
        raw_kim.sort_values(["spacer20", "seq30"])
        .groupby("spacer20", as_index=False)
        .agg({"seq30": "first", "y": "mean"})
        .sort_values("spacer20")
        .reset_index(drop=True)
    )
    kim_df["gene"] = "SURROGATE"
    kim_df["high_eff"] = (kim_df["y"] >= 0.55).astype(np.int32)

    # 2. Doench et al. 2016 Azimuth FC_plus_RES (deduplicated by 20-nt spacer, gene-annotated)
    az_raw = pd.read_csv(CACHE_DIR / "azimuth_2016_fc_res.csv")
    az_raw["seq30"] = az_raw["30mer"].astype(str).str.strip().str.upper()
    az_raw = az_raw[az_raw["seq30"].str.match(r"^[ACGT]{30}$") & az_raw["score_drug_gene_rank"].notna()].copy()
    az_raw["spacer20"] = az_raw["seq30"].str[4:24]
    az_raw["pam"] = az_raw["seq30"].str[24:27]
    az_raw = az_raw[az_raw["pam"].str.endswith("GG")].copy()
    raw_az_n = len(az_raw)
    az_df = (
        az_raw.sort_values(["spacer20", "seq30"])
        .groupby("spacer20", as_index=False)
        .agg({"seq30": "first", "Target gene": "first", "score_drug_gene_rank": "mean"})
        .rename(columns={"Target gene": "gene", "score_drug_gene_rank": "y"})
        .sort_values("spacer20")
        .reset_index(drop=True)
    )
    az_df["high_eff"] = (az_df["y"] >= 0.75).astype(np.int32)

    # 3. Hart et al. 2015 / Haeussler 2016 HCT116 Endogenous Essential-Gene Knockouts
    ht_raw = pd.read_csv(CACHE_DIR / "hart_2016_hct116.tsv", sep="\t")
    rows_ht = []
    for _, r in ht_raw.iterrows():
        g20 = str(r["seq"]).strip().upper()
        l100 = str(r["longSeq100Bp"]).strip().upper()
        idx = l100.find(g20)
        if idx >= 4 and idx + 26 <= len(l100):
            s30 = l100[idx - 4 : idx + 26]
            if len(s30) == 30 and all(ch in "ACGT" for ch in s30) and s30[25:27] == "GG":
                rows_ht.append({
                    "spacer20": g20,
                    "seq30": s30,
                    "gene": str(r["name"]).split("-")[0].strip().upper(),
                    "y": float(r["modFreq"]) / 10.0,
                })
    raw_ht_df = pd.DataFrame(rows_ht)
    raw_ht_n = len(raw_ht_df)
    ht_df = (
        raw_ht_df.sort_values(["spacer20", "seq30"])
        .groupby("spacer20", as_index=False)
        .agg({"seq30": "first", "gene": "first", "y": "mean"})
        .sort_values("spacer20")
        .reset_index(drop=True)
    )
    ht_df["high_eff"] = (ht_df["y"] >= 0.25).astype(np.int32)

    return {
        "Kim2019_SeqDisjoint": {
            "df": kim_df,
            "raw_n": raw_kim_n,
            "orig_train_test_overlap": overlap_tr_te,
            "high_eff_threshold": 0.55,
            "target_unit": "indel_fraction (background-subtracted % / 100)",
        },
        "Azimuth_GeneDisjoint": {
            "df": az_df,
            "raw_n": raw_az_n,
            "high_eff_threshold": 0.75,
            "target_unit": "score_drug_gene_rank [0, 1]",
        },
        "Hart2016_GeneDisjoint": {
            "df": ht_df,
            "raw_n": raw_ht_n,
            "high_eff_threshold": 0.25,
            "target_unit": "modFreq / 10.0 (endogenous knockout depletion)",
        },
    }


def make_kim_seq_disjoint_clusters(spacers: list) -> np.ndarray:
    """Union-Find clustering linking any spacers sharing a 12-nt PAM-proximal seed [8:20]
    OR a 12-nt cleavage-core [5:17] OR exact 20-nt spacer."""
    n = len(spacers)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_seed = {}
    seen_core = {}
    for i, sp in enumerate(spacers):
        k1 = sp[8:20]   # 12-nt PAM-proximal seed
        k2 = sp[5:17]   # 12-nt cleavage-zone core
        if k1 in seen_seed:
            union(i, seen_seed[k1])
        else:
            seen_seed[k1] = i
        if k2 in seen_core:
            union(i, seen_core[k2])
        else:
            seen_core[k2] = i

    roots = [find(i) for i in range(n)]
    uniq = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    return np.array([uniq[r] for r in roots], dtype=np.int32)


def build_group_splits(group_ids: np.ndarray, n_seeds: int = 5, base_seed: int = 2026) -> list:
    """Strictly zero-overlap group splits (70/10/20 target proportions) across 5 seeds.
    For small gene counts (like Azimuth's 17 genes with one dominant gene MED12),
    performs deterministic shuffled greedy bin-packing to keep val/test well-populated
    with ZERO group overlap across train/val/test."""
    uniq_g, counts = np.unique(group_ids, return_counts=True)
    n_total = len(group_ids)
    n_groups = len(uniq_g)
    splits = []

    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + 101 * s)
        if n_groups <= 30:
            # Deterministic greedy balanced bin-packing with seed-varied ordering
            # Keep largest gene (if > 35% of data) in train so val/test have multi-gene diversity,
            # while randomly partitioning all remaining genes across test (20%), val (12%), train (rest).
            order = np.argsort(-counts)
            # Rotate non-dominant genes deterministically per seed
            big = [uniq_g[i] for i in order if counts[i] > 0.35 * n_total]
            rest = [uniq_g[i] for i in order if counts[i] <= 0.35 * n_total]
            rng.shuffle(rest)
            tr_g, va_g, te_g = set(big), set(), set()
            tr_n = sum(int(counts[np.where(uniq_g == g)[0][0]]) for g in tr_g)
            va_n = 0
            te_n = 0
            target_te = int(round(0.22 * n_total))
            target_va = int(round(0.13 * n_total))
            for g in rest:
                c = int(counts[np.where(uniq_g == g)[0][0]])
                # Fill test first, then val, then train to guarantee multi-gene val & test
                if te_n < target_te and (te_n + c <= int(0.32 * n_total) or len(te_g) < 2):
                    te_g.add(g)
                    te_n += c
                elif va_n < target_va and (va_n + c <= int(0.22 * n_total) or len(va_g) < 2):
                    va_g.add(g)
                    va_n += c
                else:
                    tr_g.add(g)
                    tr_n += c
        else:
            perm = rng.permutation(uniq_g)
            tr_g, va_g, te_g = set(), set(), set()
            tr_n = va_n = te_n = 0
            target_tr = int(round(0.70 * n_total))
            target_va = int(round(0.10 * n_total))
            for g in perm:
                c = int(counts[np.where(uniq_g == g)[0][0]])
                if tr_n < target_tr:
                    tr_g.add(g)
                    tr_n += c
                elif va_n < target_va:
                    va_g.add(g)
                    va_n += c
                else:
                    te_g.add(g)
                    te_n += c

        tr_idx = np.where(np.isin(group_ids, list(tr_g)))[0].astype(np.int32)
        va_idx = np.where(np.isin(group_ids, list(va_g)))[0].astype(np.int32)
        te_idx = np.where(np.isin(group_ids, list(te_g)))[0].astype(np.int32)
        assert len(set(group_ids[tr_idx]) & set(group_ids[va_idx])) == 0
        assert len(set(group_ids[tr_idx]) & set(group_ids[te_idx])) == 0
        assert len(set(group_ids[va_idx]) & set(group_ids[te_idx])) == 0
        assert len(tr_idx) + len(va_idx) + len(te_idx) == n_total
        splits.append({"seed": base_seed + s, "train": tr_idx, "val": va_idx, "test": te_idx})
    return splits


def batch_nussinov_mfe(int_seqs: np.ndarray, min_loop: int = 3, chunk_size: int = 2048) -> tuple:
    """Exact vectorized Nussinov-weighted RNA secondary-structure DP.
    Returns:
      mfe: (N,) negative free-energy proxy (-max pairing score)
      pos_pair_prop: (N, L) per-position base-pairing propensity from compatible opposite-strand stems.
    100% deterministic pure function of the integer nucleotide sequences."""
    n, L = int_seqs.shape
    mfe = np.zeros(n, dtype=np.float32)
    pos_prop = np.zeros((n, L), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub = int_seqs[start:end]
        b = sub.shape[0]
        # Pair energy matrix P[b, i, j]
        P = PAIR_WEIGHT[sub[:, :, None], sub[:, None, :]]  # (b, L, L)
        dp = np.zeros((b, L, L), dtype=np.float32)

        for span in range(min_loop + 1, L):
            for i in range(L - span):
                j = i + span
                best = np.maximum(dp[:, i + 1, j], dp[:, i, j - 1])
                paired = dp[:, i + 1, j - 1] + P[:, i, j]
                best = np.maximum(best, paired)
                if span >= 2 * (min_loop + 1):
                    # Bifurcation: max over k in [i + min_loop + 1, j - min_loop - 1]
                    k_lo = i + min_loop + 1
                    k_hi = j - min_loop
                    bif = np.max(dp[:, i, k_lo:k_hi] + dp[:, k_lo:k_hi, j], axis=1)
                    best = np.maximum(best, bif)
                dp[:, i, j] = best

        mfe[start:end] = -dp[:, 0, L - 1]
        # Per-position base-pairing propensity: max complementary 3-nt stem energy involving pos i
        mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) > min_loop
        P_valid = P * mask[None, :, :]
        # Local 3-nt antiparallel stem score at (i, j): P[i,j] + P[i+1,j-1] + P[i-1,j+1]
        stem = P_valid.copy()
        stem[:, 1:-1, 1:-1] = (
            P_valid[:, 1:-1, 1:-1]
            + 0.5 * P_valid[:, :-2, 2:]
            + 0.5 * P_valid[:, 2:, :-2]
        )
        pos_prop[start:end] = np.max(stem, axis=2) / 6.0

    return mfe, pos_prop


def extract_crispr_features(seq30_list: list) -> dict:
    """Strictly sequence-intrinsic feature extractor for 30-nt SpCas9 target contexts (4+20+3+3).
    Returns:
      X_seq_only: (N, 700) pure sequence 1-hot mono + 1-hot di + regional k-mer counts
      X_thermo:   (N, D_t) SantaLucia DNA:DNA + Sugimoto RNA:DNA + R-loop barrier + Tm + Nussinov DP + motifs
      X_full:     (N, 700 + D_t) concatenation of X_seq_only and X_thermo
      S_seq4:     (N, 30, 4) pure 1-hot sequence tensor (for canonical DeepSpCas9_CNN)
      S_tensor:   (N, 30, 24) fused sequence + dinucleotide + spatial thermodynamic/hairpin tensor
      thermo_names: list of thermodynamic feature names
    """
    n = len(seq30_list)
    int30 = np.empty((n, 30), dtype=np.int32)
    for i, s in enumerate(seq30_list):
        for p, ch in enumerate(s):
            int30[i, p] = BASE_IDX[ch]

    # 1. Pure 1-hot mono (30 x 4 = 120) and 1-hot di (29 x 16 = 464)
    S_seq4 = np.zeros((n, 30, 4), dtype=np.float32)
    rows = np.arange(n)[:, None]
    pos30 = np.arange(30)[None, :]
    S_seq4[rows, pos30, int30] = 1.0
    mono_flat = S_seq4.reshape(n, 120)

    di_idx = int30[:, :-1] * 4 + int30[:, 1:]  # (N, 29) in 0..15
    S_di16 = np.zeros((n, 30, 16), dtype=np.float32)
    pos29 = np.arange(29)[None, :]
    S_di16[rows, pos29, di_idx] = 1.0
    di_flat = S_di16[:, :29, :].reshape(n, 464)

    # 2. Regional position-independent k-mer frequencies on 20-nt spacer [4:24]
    sp20 = int30[:, 4:24]            # (N, 20)
    sp_di = sp20[:, :-1] * 4 + sp20[:, 1:]  # (N, 19)
    sp_tri = sp20[:, :-2] * 16 + sp20[:, 1:-1] * 4 + sp20[:, 2:]  # (N, 18)

    k1 = np.zeros((n, 4), dtype=np.float32)
    for b in range(4):
        k1[:, b] = (sp20 == b).mean(axis=1)
    k2 = np.zeros((n, 16), dtype=np.float32)
    k2_seed = np.zeros((n, 16), dtype=np.float32)
    k2_dist = np.zeros((n, 16), dtype=np.float32)
    for d in range(16):
        k2[:, d] = (sp_di == d).mean(axis=1)
        k2_seed[:, d] = (sp_di[:, 11:] == d).mean(axis=1)   # PAM-proximal seed [12:20]
        k2_dist[:, d] = (sp_di[:, :8] == d).mean(axis=1)    # Distal [0:9]
    k3 = np.zeros((n, 64), dtype=np.float32)
    for t in range(64):
        k3[:, t] = (sp_tri == t).mean(axis=1)

    X_seq_only = np.concatenate([mono_flat, di_flat, k1, k2, k2_seed, k2_dist, k3], axis=1).astype(np.float32)
    assert X_seq_only.shape == (n, 700)

    # 3. Exact SantaLucia (1998) DNA:DNA & Sugimoto (1995) RNA:DNA Nearest-Neighbor Profiles
    dna_dh_lut = np.array([DNA_NN_DH[d] for d in DINUCS], dtype=np.float32)
    dna_ds_lut = np.array([DNA_NN_DS[d] for d in DINUCS], dtype=np.float32)
    dna_dg_lut = np.array([DNA_NN_DG37[d] for d in DINUCS], dtype=np.float32)

    rd_dh_lut = np.array([RNADNA_NN_DH[d] for d in DINUCS], dtype=np.float32)
    rd_ds_lut = np.array([RNADNA_NN_DS[d] for d in DINUCS], dtype=np.float32)
    rd_dg_lut = np.array([RNADNA_NN_DG37[d] for d in DINUCS], dtype=np.float32)

    # Local 29-step profiles across full 30-nt context
    dg_dna_29 = dna_dg_lut[di_idx]        # (N, 29)
    dh_dna_29 = dna_dh_lut[di_idx]
    ds_dna_29 = dna_ds_lut[di_idx]

    dg_rd_29 = rd_dg_lut[di_idx]          # (N, 29)
    dh_rd_29 = rd_dh_lut[di_idx]
    ds_rd_29 = rd_ds_lut[di_idx]

    dg_rloop_29 = dg_rd_29 - dg_dna_29    # Net R-loop step energy (negative = favorable R-loop)

    # Spacer steps are di_idx[:, 4:23] (19 adjacent steps inside the 20-nt spacer [4:24])
    # Subdomains inside 30-nt coordinates:
    #   flank_left: [0:4] -> steps 0:4
    #   distal:     [4:10] -> steps 4:9
    #   mid:        [10:15] -> steps 10:14
    #   cut_zone:   [15:20] -> steps 15:19 (cut site between 20 and 21 in 30-nt = pos 17/18 of spacer)
    #   seed:       [16:24] -> steps 16:23 (PAM-proximal 8-nt seed)
    #   core_seed:  [19:24] -> steps 19:23 (PAM-proximal 5-nt core seed)
    #   pam_right:  [23:29] -> steps 23:29
    thermo_feats = []
    thermo_names = []

    def add_f(name: str, arr: np.ndarray):
        thermo_names.append(name)
        thermo_feats.append(arr.astype(np.float32))

    # Initiation terms (SantaLucia 1998: G/C +0.98 each end, A/T +1.03 each end; Sugimoto +3.1)
    is_gc_start = ((int30[:, 4] == 1) | (int30[:, 4] == 2)).astype(np.float32)
    is_gc_end = ((int30[:, 23] == 1) | (int30[:, 23] == 2)).astype(np.float32)
    init_dna_dg = np.where(is_gc_start > 0.5, 0.98, 1.03) + np.where(is_gc_end > 0.5, 0.98, 1.03)
    init_dna_dh = np.where(is_gc_start > 0.5, 0.1, 2.3) + np.where(is_gc_end > 0.5, 0.1, 2.3)
    init_dna_ds = np.where(is_gc_start > 0.5, -2.8, 4.1) + np.where(is_gc_end > 0.5, -2.8, 4.1)

    dg_dna_sp = dg_dna_29[:, 4:23].sum(axis=1) + init_dna_dg
    dh_dna_sp = dh_dna_29[:, 4:23].sum(axis=1) + init_dna_dh
    ds_dna_sp = ds_dna_29[:, 4:23].sum(axis=1) + init_dna_ds

    dg_rd_sp = dg_rd_29[:, 4:23].sum(axis=1) + 3.1
    dh_rd_sp = dh_rd_29[:, 4:23].sum(axis=1) + 1.9
    ds_rd_sp = ds_rd_29[:, 4:23].sum(axis=1) - 3.9

    dg_rloop_sp = dg_rd_sp - dg_dna_sp
    add_f("dg_dna_spacer", dg_dna_sp)
    add_f("dh_dna_spacer", dh_dna_sp)
    add_f("ds_dna_spacer", ds_dna_sp)
    add_f("dg_rnadna_spacer", dg_rd_sp)
    add_f("dh_rnadna_spacer", dh_rd_sp)
    add_f("ds_rnadna_spacer", ds_rd_sp)
    add_f("dg_rloop_spacer", dg_rloop_sp)
    add_f("dg_dna_full30", dg_dna_29.sum(axis=1))
    add_f("dg_rnadna_full30", dg_rd_29.sum(axis=1))
    add_f("dg_rloop_full30", dg_rloop_29.sum(axis=1))

    # Nearest-neighbor melting temperatures (C = 1 uM, R = 1.987 cal/(mol*K))
    R_ln_C4 = 1.987 * math.log(1e-6 / 4.0)
    tm_dna = (dh_dna_sp * 1000.0) / np.minimum(ds_dna_sp + R_ln_C4, -1.0) - 273.15
    tm_rd = (dh_rd_sp * 1000.0) / np.minimum(ds_rd_sp + R_ln_C4, -1.0) - 273.15
    add_f("tm_dna_spacer", tm_dna)
    add_f("tm_rnadna_spacer", tm_rd)
    add_f("tm_rloop_diff", tm_rd - tm_dna)

    # Subdomain thermodynamic energies and local Tm
    regions = [
        ("flank_l", 0, 4),
        ("distal", 4, 9),
        ("mid", 9, 14),
        ("cut_zone", 15, 19),
        ("seed8", 16, 23),
        ("core_seed5", 19, 23),
        ("pam_right", 23, 29),
    ]
    for rname, a, b in regions:
        d_dna = dg_dna_29[:, a:b].sum(axis=1)
        d_rd = dg_rd_29[:, a:b].sum(axis=1)
        d_rl = dg_rloop_29[:, a:b].sum(axis=1)
        add_f(f"dg_dna_{rname}", d_dna)
        add_f(f"dg_rd_{rname}", d_rd)
        add_f(f"dg_rloop_{rname}", d_rl)
        if rname in ("distal", "mid", "seed8"):
            tm_r = (dh_rd_29[:, a:b].sum(axis=1) * 1000.0) / np.minimum(ds_rd_29[:, a:b].sum(axis=1) + R_ln_C4, -1.0) - 273.15
            add_f(f"tm_rd_{rname}", tm_r)

    # Seed vs Distal thermodynamic asymmetry (critical for SpCas9 HNH checkpoint!)
    add_f("dg_rd_seed_minus_distal", dg_rd_29[:, 16:23].sum(axis=1) - dg_rd_29[:, 4:11].sum(axis=1))
    add_f("dg_dna_seed_minus_distal", dg_dna_29[:, 16:23].sum(axis=1) - dg_dna_29[:, 4:11].sum(axis=1))
    add_f("dg_rloop_seed_minus_distal", dg_rloop_29[:, 16:23].sum(axis=1) - dg_rloop_29[:, 4:11].sum(axis=1))

    # Unidirectional 3'->5' PAM-to-Distal R-Loop Zipping Energy Barrier Profile
    rloop_3to5 = dg_rloop_29[:, 4:23][:, ::-1]  # step 0 = PAM-adjacent, step 18 = distal
    cum_rloop = np.cumsum(rloop_3to5, axis=1)
    add_f("rloop_zip_barrier_max", cum_rloop.max(axis=1))
    add_f("rloop_zip_barrier_min", cum_rloop.min(axis=1))
    add_f("rloop_zip_barrier_span", cum_rloop.max(axis=1) - cum_rloop.min(axis=1))
    add_f("rloop_zip_at_pos17_cut", cum_rloop[:, 3])
    add_f("rloop_zip_at_pos13_seed", cum_rloop[:, 7])
    add_f("rloop_zip_at_pos8_mid", cum_rloop[:, 12])
    add_f("rloop_zip_peak_pos", np.argmax(cum_rloop, axis=1).astype(np.float32) / 19.0)

    # Sliding 5-step window min/max/std across spacer for local stability peaks/troughs
    win5_dna = np.stack([dg_dna_29[:, 4 + k : 9 + k].sum(axis=1) for k in range(15)], axis=1)
    win5_rd = np.stack([dg_rd_29[:, 4 + k : 9 + k].sum(axis=1) for k in range(15)], axis=1)
    win5_rl = np.stack([dg_rloop_29[:, 4 + k : 9 + k].sum(axis=1) for k in range(15)], axis=1)
    for prefix, wmat in [("dna", win5_dna), ("rd", win5_rd), ("rloop", win5_rl)]:
        add_f(f"win5_{prefix}_min", wmat.min(axis=1))
        add_f(f"win5_{prefix}_max", wmat.max(axis=1))
        add_f(f"win5_{prefix}_std", wmat.std(axis=1))

    # 4. Exact Vectorized Nussinov-Weighted RNA Secondary Structure DP
    # (a) 20-nt spacer self-folding
    mfe_spacer, pair_prop_sp20 = batch_nussinov_mfe(sp20, min_loop=3)
    add_f("mfe_spacer_20", mfe_spacer)
    add_f("pair_prop_spacer_mean", pair_prop_sp20.mean(axis=1))
    add_f("pair_prop_spacer_max", pair_prop_sp20.max(axis=1))
    add_f("pair_prop_seed_mean", pair_prop_sp20[:, 12:20].mean(axis=1))
    add_f("pair_prop_distal_mean", pair_prop_sp20[:, :8].mean(axis=1))

    # (b) 20-nt spacer + 22-nt canonical SpCas9 scaffold handle interference
    scaf_int = np.array([BASE_IDX[ch] for ch in SPCAS9_SCAFFOLD_22], dtype=np.int32)
    scaf_alone_mfe, _ = batch_nussinov_mfe(scaf_int[None, :], min_loop=3)
    scaf_mfe0 = float(scaf_alone_mfe[0])
    sp_scaf = np.concatenate([sp20, np.broadcast_to(scaf_int, (n, len(scaf_int)))], axis=1)
    mfe_sp_scaf, pair_prop_42 = batch_nussinov_mfe(sp_scaf, min_loop=3)
    add_f("mfe_spacer_scaffold_42", mfe_sp_scaf)
    add_f("delta_mfe_scaffold_disruption", mfe_sp_scaf - mfe_spacer - scaf_mfe0)
    add_f("scaffold_interf_spacer_mean", pair_prop_42[:, :20].mean(axis=1))
    add_f("scaffold_interf_seed_mean", pair_prop_42[:, 12:20].mean(axis=1))
    add_f("scaffold_interf_handle_mean", pair_prop_42[:, 20:32].mean(axis=1))

    # Direct antiparallel spacer-to-scaffold stem complementarity (max contiguous WC+GU match)
    scaf_rev = scaf_int[::-1]
    P_cross = PAIR_WEIGHT[sp20[:, :, None], scaf_rev[None, None, :]] > 0  # (N, 20, 22)
    max_stem = np.zeros(n, dtype=np.float32)
    max_seed_stem = np.zeros(n, dtype=np.float32)
    for shift in range(-19, 22):
        # Extract diagonal of length d
        diag_i = np.arange(max(0, -shift), min(20, 22 - shift))
        diag_j = diag_i + shift
        if len(diag_i) < 3:
            continue
        vals = P_cross[:, diag_i, diag_j]
        run = np.zeros(n, dtype=np.float32)
        run_seed = np.zeros(n, dtype=np.float32)
        for idx_k, pos_i in enumerate(diag_i):
            hit = vals[:, idx_k]
            run = np.where(hit, run + 1.0, 0.0)
            max_stem = np.maximum(max_stem, run)
            if pos_i >= 11:
                run_seed = np.where(hit, run_seed + 1.0, 0.0)
                max_seed_stem = np.maximum(max_seed_stem, run_seed)
    add_f("max_spacer_scaffold_stem", max_stem)
    add_f("max_seed_scaffold_stem", max_seed_stem)

    # 5. GC / Homopolymer / Pol-III Terminator / Cut-Site / PAM Context Biophysics
    gc_sp = ((sp20 == 1) | (sp20 == 2)).astype(np.float32)
    gc_frac = gc_sp.mean(axis=1)
    add_f("gc_frac_spacer", gc_frac)
    add_f("gc_extreme_penalty", np.abs(gc_frac - 0.55))
    add_f("gc_frac_seed8", gc_sp[:, 12:20].mean(axis=1))
    add_f("gc_frac_core4", gc_sp[:, 16:20].mean(axis=1))
    add_f("gc_frac_distal8", gc_sp[:, :8].mean(axis=1))
    add_f("gc_frac_cut_zone", gc_sp[:, 13:19].mean(axis=1))
    add_f("gc_frac_full30", ((int30 == 1) | (int30 == 2)).mean(axis=1))

    g_cnt = (sp20 == 2).sum(axis=1).astype(np.float32)
    c_cnt = (sp20 == 1).sum(axis=1).astype(np.float32)
    a_cnt = (sp20 == 0).sum(axis=1).astype(np.float32)
    t_cnt = (sp20 == 3).sum(axis=1).astype(np.float32)
    add_f("gc_skew", (g_cnt - c_cnt) / np.maximum(g_cnt + c_cnt, 1.0))
    add_f("at_skew", (a_cnt - t_cnt) / np.maximum(a_cnt + t_cnt, 1.0))
    add_f("purine_frac_spacer", (a_cnt + g_cnt) / 20.0)
    add_f("purine_frac_seed4", ((sp20[:, 16:20] == 0) | (sp20[:, 16:20] == 2)).mean(axis=1))
    add_f("t_frac_seed4", (sp20[:, 16:20] == 3).mean(axis=1))
    add_f("g_at_pos20", (sp20[:, 19] == 2).astype(np.float32))
    add_f("c_at_pos20", (sp20[:, 19] == 1).astype(np.float32))
    add_f("t_at_pos20", (sp20[:, 19] == 3).astype(np.float32))
    add_f("c_at_pos18", (sp20[:, 17] == 1).astype(np.float32))
    add_f("g_at_pos16", (sp20[:, 15] == 2).astype(np.float32))

    # Homopolymer runs & Pol-III TTTT terminator / GCC stalling motifs
    max_run = np.zeros((n, 4), dtype=np.float32)
    for b in range(4):
        cur = np.zeros(n, dtype=np.float32)
        for p in range(20):
            cur = np.where(sp20[:, p] == b, cur + 1.0, 0.0)
            max_run[:, b] = np.maximum(max_run[:, b], cur)
        add_f(f"max_homopolymer_{BASES[b]}", max_run[:, b])

    has_tttt = (max_run[:, 3] >= 4.0).astype(np.float32)
    has_ttt = (max_run[:, 3] >= 3.0).astype(np.float32)
    has_gggg = (max_run[:, 2] >= 4.0).astype(np.float32)
    has_gcc_seed = np.array(["GCC" in s[19:24] for s in seq30_list], dtype=np.float32)
    has_tt_seed = np.array(["TT" in s[20:24] for s in seq30_list], dtype=np.float32)
    add_f("has_pol3_tttt", has_tttt)
    add_f("has_pol3_ttt", has_ttt)
    add_f("has_gggg_gquad", has_gggg)
    add_f("has_gcc_pam_prox", has_gcc_seed)
    add_f("has_tt_pam_prox", has_tt_seed)

    # Shannon entropy & DNA bendability/stacking proxy
    probs = np.clip(k1, 1e-6, 1.0)
    add_f("shannon_entropy_mono", -(probs * np.log2(probs)).sum(axis=1))
    probs2 = np.clip(k2, 1e-6, 1.0)
    add_f("shannon_entropy_di", -(probs2 * np.log2(probs2)).sum(axis=1))
    # Flexible AT/AA/TT/TA steps vs rigid GC/CG/GG/CC steps
    flex_mask = np.isin(sp_di, [DINUC_IDX[d] for d in ("AA", "TT", "AT", "TA")])
    rigid_mask = np.isin(sp_di, [DINUC_IDX[d] for d in ("GC", "CG", "GG", "CC")])
    add_f("dna_flex_step_frac", flex_mask.mean(axis=1))
    add_f("dna_rigid_step_frac", rigid_mask.mean(axis=1))
    add_f("cpg_dinuc_count", (sp_di == DINUC_IDX["CG"]).sum(axis=1).astype(np.float32))

    # Extended PAM context interaction (N of NGG + +1 downstream base)
    add_f("pam_n_is_c", (int30[:, 24] == 1).astype(np.float32))
    add_f("pam_n_is_g", (int30[:, 24] == 2).astype(np.float32))
    add_f("pam_n_is_t", (int30[:, 24] == 3).astype(np.float32))
    add_f("pam_plus1_is_g", (int30[:, 27] == 2).astype(np.float32))
    add_f("pam_plus1_is_c", (int30[:, 27] == 1).astype(np.float32))

    X_thermo = np.column_stack(thermo_feats).astype(np.float32)
    X_full = np.concatenate([X_seq_only, X_thermo], axis=1).astype(np.float32)

    # 6. Spatial 30-Position Biophysical Tensor (N, 30, 24) for GPU DilatedAttn_ThermoFiLM_Net
    S_bio4 = np.zeros((n, 30, 4), dtype=np.float32)
    S_bio4[:, :29, 0] = dg_dna_29
    S_bio4[:, 29, 0] = dg_dna_29[:, 28]
    S_bio4[:, :29, 1] = dg_rd_29
    S_bio4[:, 29, 1] = dg_rd_29[:, 28]
    S_bio4[:, :29, 2] = dg_rloop_29
    S_bio4[:, 29, 2] = dg_rloop_29[:, 28]
    S_bio4[:, 4:24, 3] = 0.5 * pair_prop_sp20 + 0.5 * pair_prop_42[:, :20]
    S_tensor = np.concatenate([S_seq4, S_di16, S_bio4], axis=2).astype(np.float32)
    assert S_tensor.shape == (n, 30, 24)

    return {
        "X_seq_only": X_seq_only,
        "X_thermo": X_thermo,
        "X_full": X_full,
        "S_seq4": S_seq4,
        "S_tensor": S_tensor,
        "thermo_names": thermo_names,
    }


def main():
    pins = ensure_raw_files()
    corpora = load_corpora()

    summary_meta = {"pins": pins, "regimes": {}}
    save_dict = {}

    for regime_name, info in corpora.items():
        df = info["df"]
        seqs = df["seq30"].tolist()
        spacers = df["spacer20"].tolist()
        genes = df["gene"].tolist()
        y = df["y"].to_numpy(dtype=np.float32)
        high_eff = df["high_eff"].to_numpy(dtype=np.int32)

        if regime_name == "Kim2019_SeqDisjoint":
            group_ids = make_kim_seq_disjoint_clusters(spacers)
            group_type = "12mer_seed_and_core_union_find"
            n_groups = int(len(np.unique(group_ids)))
        else:
            uniq_genes = sorted(set(genes))
            g_map = {g: idx for idx, g in enumerate(uniq_genes)}
            group_ids = np.array([g_map[g] for g in genes], dtype=np.int32)
            group_type = "human_target_gene"
            n_groups = len(uniq_genes)

        splits = build_group_splits(group_ids, n_seeds=5, base_seed=2026)

        # Verify ZERO spacer AND ZERO group overlap across all 5 seeds
        for sp in splits:
            tr, va, te = sp["train"], sp["val"], sp["test"]
            sp_tr = set(spacers[i] for i in tr)
            sp_va = set(spacers[i] for i in va)
            sp_te = set(spacers[i] for i in te)
            assert len(sp_tr & sp_va) == 0 and len(sp_tr & sp_te) == 0 and len(sp_va & sp_te) == 0
            if regime_name == "Kim2019_SeqDisjoint":
                s12_tr = set(s[8:20] for s in sp_tr)
                s12_va = set(s[8:20] for s in sp_va)
                s12_te = set(s[8:20] for s in sp_te)
                assert len(s12_tr & s12_va) == 0 and len(s12_tr & s12_te) == 0 and len(s12_va & s12_te) == 0

        feats = extract_crispr_features(seqs)
        prefix = regime_name
        save_dict[f"{prefix}__y"] = y
        save_dict[f"{prefix}__high_eff"] = high_eff
        save_dict[f"{prefix}__group_ids"] = group_ids
        save_dict[f"{prefix}__X_seq_only"] = feats["X_seq_only"]
        save_dict[f"{prefix}__X_thermo"] = feats["X_thermo"]
        save_dict[f"{prefix}__X_full"] = feats["X_full"]
        save_dict[f"{prefix}__S_seq4"] = feats["S_seq4"]
        save_dict[f"{prefix}__S_tensor"] = feats["S_tensor"]
        save_dict[f"{prefix}__seq30"] = np.array(seqs, dtype="<U30")
        save_dict[f"{prefix}__gene"] = np.array(genes, dtype="<U24")
        for s_idx, sp in enumerate(splits):
            save_dict[f"{prefix}__s{s_idx}_train"] = sp["train"]
            save_dict[f"{prefix}__s{s_idx}_val"] = sp["val"]
            save_dict[f"{prefix}__s{s_idx}_test"] = sp["test"]

        split_stats = [
            {
                "seed": sp["seed"],
                "n_train": int(len(sp["train"])),
                "n_val": int(len(sp["val"])),
                "n_test": int(len(sp["test"])),
                "n_test_groups": int(len(np.unique(group_ids[sp["test"]]))),
            }
            for sp in splits
        ]
        summary_meta["regimes"][regime_name] = {
            "raw_n": int(info["raw_n"]),
            "deduplicated_n": int(len(df)),
            "group_type": group_type,
            "n_groups": int(n_groups),
            "high_eff_threshold": float(info["high_eff_threshold"]),
            "high_eff_count": int(high_eff.sum()),
            "high_eff_rate_pct": round(100.0 * float(high_eff.mean()), 2),
            "target_unit": info["target_unit"],
            "n_seq_only_features": int(feats["X_seq_only"].shape[1]),
            "n_thermo_features": int(feats["X_thermo"].shape[1]),
            "n_full_features": int(feats["X_full"].shape[1]),
            "splits": split_stats,
        }
        if "orig_train_test_overlap" in info:
            summary_meta["regimes"][regime_name]["orig_train_test_overlap_purged"] = int(info["orig_train_test_overlap"])
        print(
            f"[{regime_name}] n={len(df):,} (raw {info['raw_n']:,}), groups={n_groups:,} ({group_type}), "
            f"high_eff={int(high_eff.sum()):,} ({100.0*high_eff.mean():.2f}%), "
            f"X_full={feats['X_full'].shape}, X_thermo={feats['X_thermo'].shape}",
            flush=True,
        )

    # Cross-study spacer overlap check (zero-shot transfer audit)
    k_sp = set(corpora["Kim2019_SeqDisjoint"]["df"]["spacer20"])
    a_sp = set(corpora["Azimuth_GeneDisjoint"]["df"]["spacer20"])
    h_sp = set(corpora["Hart2016_GeneDisjoint"]["df"]["spacer20"])
    summary_meta["cross_study_spacer_overlaps"] = {
        "Kim2019_vs_Azimuth": len(k_sp & a_sp),
        "Kim2019_vs_Hart2016": len(k_sp & h_sp),
        "Azimuth_vs_Hart2016": len(a_sp & h_sp),
    }
    summary_meta["thermo_feature_names"] = feats["thermo_names"]

    # Clean any temporary scouting files so cache stays crisp
    for tmp_name in ["kim_full.csv", "xiang2021_moesm7.xlsx", "kim.xlsx", "azimuth_fc_res.csv", "hart2016_hct116.tsv"]:
        p = CACHE_DIR / tmp_name
        if p.exists():
            p.unlink()

    np.savez_compressed(CACHE_DIR / "crispr_features_and_splits.npz", **save_dict)
    (CACHE_DIR / "crispr_pins.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(f"\nSaved {CACHE_DIR / 'crispr_features_and_splits.npz'} and cache/crispr_pins.json", flush=True)
    print("Cross-study overlaps:", summary_meta["cross_study_spacer_overlaps"], flush=True)


if __name__ == "__main__":
    main()
