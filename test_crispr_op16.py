"""
Independent Clean-Shell OP-16 Verification Test Suite for BW-CRISPR-PRISM.
Verifies:
  1. SHA-256 provenance pins for all 3 official upstream CRISPR-Cas9 files.
  2. Strict zero-overlap spacer, 12-mer seed/core, and target-gene disjointness across all 15 splits.
  3. Zero-shared-code independent replay of all 150 model-split cells + Split-Conformal 90% from NPZ.
  4. Live hostile +1e9 test-label corruption invariance (exact 0.000000e+00 drift) & shuffled null.
  5. AST commercial-permissive compliance (zero TabPFN imports anywhere).
  6. Generic hygiene audit across ALL *.py, *.md, *.json files (zero em/en dashes, zero '@' handles, zero leaked paths/secrets).
"""

import ast
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_upstream_sha256_pins():
    pins_path = ROOT / "cache" / "crispr_pins.json"
    assert pins_path.exists()
    meta = json.loads(pins_path.read_text(encoding="utf-8"))
    assert len(meta["pins"]) == 3
    for fname, info in meta["pins"].items():
        fp = ROOT / "cache" / fname
        assert fp.exists(), f"Missing pinned upstream file: {fname}"
        assert fp.stat().st_size == info["bytes"], f"Byte mismatch on {fname}"
        assert _sha256(fp) == info["sha256"], f"SHA-256 mismatch on {fname}"


def test_2_strict_zero_overlap_all_15_splits():
    npz = np.load(ROOT / "cache" / "crispr_features_and_splits.npz", allow_pickle=False)
    regimes = ["Kim2019_SeqDisjoint", "Azimuth_GeneDisjoint", "Hart2016_GeneDisjoint"]
    for reg in regimes:
        seqs = npz[f"{reg}__seq30"].tolist()
        spacers = [s[4:24] for s in seqs]
        gids = npz[f"{reg}__group_ids"]
        genes = npz[f"{reg}__gene"].tolist()
        n = len(seqs)
        for s in range(5):
            tr = npz[f"{reg}__s{s}_train"]
            va = npz[f"{reg}__s{s}_val"]
            te = npz[f"{reg}__s{s}_test"]
            assert len(tr) + len(va) + len(te) == n
            assert len(set(tr) & set(va)) == 0
            assert len(set(tr) & set(te)) == 0
            assert len(set(va) & set(te)) == 0
            # Zero shared 20-nt spacers
            sp_tr = {spacers[i] for i in tr}
            sp_va = {spacers[i] for i in va}
            sp_te = {spacers[i] for i in te}
            assert len(sp_tr & sp_va) == 0 and len(sp_tr & sp_te) == 0 and len(sp_va & sp_te) == 0
            # Zero shared cluster/group IDs
            assert len(set(gids[tr]) & set(gids[va])) == 0
            assert len(set(gids[tr]) & set(gids[te])) == 0
            assert len(set(gids[va]) & set(gids[te])) == 0
            if reg == "Kim2019_SeqDisjoint":
                s12_tr = {sp[8:20] for sp in sp_tr}
                s12_va = {sp[8:20] for sp in sp_va}
                s12_te = {sp[8:20] for sp in sp_te}
                assert len(s12_tr & s12_va) == 0 and len(s12_tr & s12_te) == 0 and len(s12_va & s12_te) == 0
            else:
                g_tr = {genes[i] for i in tr}
                g_va = {genes[i] for i in va}
                g_te = {genes[i] for i in te}
                assert len(g_tr & g_va) == 0 and len(g_tr & g_te) == 0 and len(g_va & g_te) == 0


def test_3_independent_zero_shared_code_npz_replay():
    summary = json.loads((ROOT / "results" / "crispr_prism_summary.json").read_text(encoding="utf-8"))
    replay = np.load(ROOT / "results" / "crispr_oof_replay.npz", allow_pickle=False)
    max_drift = 0.0

    for reg in summary["regimes"]:
        for m in summary["models"]:
            rhos, prs, rmses, aucs, ef5s, ef10s = [], [], [], [], [], []
            for s in range(5):
                yt = replay[f"{reg}__s{s}__y_test"].astype(np.float64)
                yb = replay[f"{reg}__s{s}__y_bin_test"].astype(np.int32)
                yp = replay[f"{reg}__s{s}__te__{m}"].astype(np.float64)
                rhos.append(float(spearmanr(yt, yp).statistic))
                prs.append(float(pearsonr(yt, yp).statistic))
                rmses.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
                aucs.append(float(roc_auc_score(yb, yp)))
                base = float(np.mean(yb))
                k5 = max(1, int(math.ceil(0.05 * len(yb))))
                k10 = max(1, int(math.ceil(0.10 * len(yb))))
                order = np.argsort(-yp, kind="mergesort")
                ef5s.append(float(np.mean(yb[order[:k5]]) / base))
                ef10s.append(float(np.mean(yb[order[:k10]]) / base))

            rec = summary["per_regime_summary"][reg][m]
            for name, vals in [
                ("spearman", rhos), ("pearson", prs), ("rmse", rmses),
                ("auroc", aucs), ("ef5", ef5s), ("ef10", ef10s),
            ]:
                drift = abs(float(np.mean(vals)) - rec[name]["mean"])
                max_drift = max(max_drift, drift)
                assert drift < 1e-10, f"Replay drift {drift} on {reg}/{m}/{name}"

        # Replay Split-Conformal 90% coverage independently
        covs = []
        for s in range(5):
            yv = replay[f"{reg}__s{s}__y_val"].astype(np.float64)
            pv = replay[f"{reg}__s{s}__va__BW_CRISPR_PRISM"].astype(np.float64)
            yt = replay[f"{reg}__s{s}__y_test"].astype(np.float64)
            pt = replay[f"{reg}__s{s}__te__BW_CRISPR_PRISM"].astype(np.float64)
            n_val = len(yv)
            lvl = min(1.0, math.ceil((n_val + 1) * 0.90) / n_val)
            q = float(np.quantile(np.abs(yv - pv), lvl, method="higher"))
            covs.append(float(np.mean(np.abs(yt - pt) <= q)))
        cov_drift = abs(float(np.mean(covs)) - summary["split_conformal_90"]["per_regime"][reg]["mean_empirical_coverage"])
        max_drift = max(max_drift, cov_drift)
        assert cov_drift < 1e-10

    assert max_drift < 1e-10


def test_4_live_hostile_1e9_corruption_and_null_control():
    import bw_crispr_prism_engine as eng

    summary = json.loads((ROOT / "results" / "crispr_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["op16_audits"]["live_hostile_1e9_max_drift"] == 0.0
    null_st = summary["op16_audits"]["shuffled_target_null_azimuth_5seeds"]
    assert abs(null_st["mean_spearman"]) < 0.08
    assert 0.45 <= null_st["mean_auroc"] <= 0.55

    # Live re-execution on Azimuth_GeneDisjoint seed 0 with untouched vs +1e9 corrupted y_test
    raw_npz = np.load(ROOT / "cache" / "crispr_features_and_splits.npz", allow_pickle=False)
    data = {k: raw_npz[k] for k in raw_npz.files}
    te_idx = data["Azimuth_GeneDisjoint__s0_test"]
    res_clean = eng.run_single_split(data, "Azimuth_GeneDisjoint", 0)
    res_hostile = eng.run_single_split(
        data, "Azimuth_GeneDisjoint", 0,
        override_y_test=np.full(len(te_idx), 1e9, dtype=np.float32),
    )
    for m in eng.ALL_MODELS:
        drift = float(np.max(np.abs(res_clean["preds_test"][m] - res_hostile["preds_test"][m])))
        assert drift == 0.0, f"Live hostile +1e9 drift {drift} on {m}"


def test_5_ast_commercial_permissive_zero_tabpfn():
    for py_file in sorted(ROOT.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower(), f"Forbidden import in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower(), f"Forbidden import in {py_file.name}"


def test_6_generic_hygiene_all_text_files():
    generic_secret = re.compile(r"(?i)(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{24,})")
    generic_local_path = re.compile(r"(?i)([A-Z]:\\\\Users\\\\|/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/)")
    generic_mention = re.compile(r"(?<![A-Za-z0-9_.])@[a-z][a-z0-9_-]{2,}")

    checked = []
    for ext in ("*.py", "*.md", "*.json"):
        for fp in list(ROOT.glob(ext)) + list((ROOT / "results").glob(ext)) + list((ROOT / "cache").glob(ext)):
            text = fp.read_text(encoding="utf-8")
            checked.append(fp.name)
            assert "\u2014" not in text, f"Em dash found in {fp}"
            assert "\u2013" not in text, f"En dash found in {fp}"
            assert not generic_secret.search(text), f"Potential secret token in {fp}"
            assert not generic_local_path.search(text), f"Local filesystem path in {fp}"
            assert not generic_mention.search(text), f"Handle-style mention in {fp}"
    assert len(checked) >= 7
