"""
BW-CRISPR-PRISM: Commercial-Permissive Multi-Study Human CRISPR-Cas9 sgRNA
On-Target Editing Efficiency Engine & Split-Conformal Guide Screening Suite.

Fuses:
  - Exact SantaLucia (1998) DNA:DNA & Sugimoto (1995) RNA:DNA R-Loop Thermodynamics
  - Vectorized Nussinov Secondary-Structure & SpCas9 Scaffold Interference DP
  - RTX 4060 Multi-Scale Dilated 1D-CNN + Deterministic Self-Attention + Thermodynamic FiLM Network
  - Canonical DeepSpCas9 Multi-Kernel 1D-CNN
  - Diverse GBDT & Linear Families (LightGBM, CatBoost, XGBoost, RandomForest, Ridge)
  - Locked-Validation Bootstrap SuperLearner + Split-Conformal 90% Editing Intervals

Strictly 100% commercial-permissive weights (zero TabPFN v2.5), zero test leakage,
exact 0.000000e+00 live hostile +1e9 test-label corruption drift.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import friedmanchisquare, pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostRegressor
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "split_ckpt"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

REGIMES = ["Kim2019_SeqDisjoint", "Azimuth_GeneDisjoint", "Hart2016_GeneDisjoint"]
BASE_MODELS = [
    "Ridge_Linear",
    "RandomForest",
    "LightGBM",
    "CatBoost",
    "XGBoost",
    "DeepSpCas9_CNN",
    "DilatedAttn_ThermoFiLM_Net",
]
ALL_MODELS = BASE_MODELS + ["Abl_NoThermo", "Abl_NoCNN", "BW_CRISPR_PRISM"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_deterministic(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def compute_ef(y_bin: np.ndarray, scores: np.ndarray, frac: float) -> float:
    n = len(y_bin)
    k = max(1, int(math.ceil(frac * n)))
    base_rate = float(np.mean(y_bin))
    if base_rate <= 0.0:
        return 0.0
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return float(np.mean(y_bin[top_idx]) / base_rate)


def compute_metrics(y_true: np.ndarray, y_bin: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yb = np.asarray(y_bin, dtype=np.int32)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    if np.std(yp) < 1e-12 or np.std(yt) < 1e-12:
        rho, pr = 0.0, 0.0
    else:
        rho = float(spearmanr(yt, yp).statistic)
        pr = float(pearsonr(yt, yp).statistic)
    if len(np.unique(yb)) < 2:
        auroc, auprc = 0.5, float(np.mean(yb))
    else:
        auroc = float(roc_auc_score(yb, yp))
        auprc = float(average_precision_score(yb, yp))
    ef5 = compute_ef(yb, yp, 0.05)
    ef10 = compute_ef(yb, yp, 0.10)
    return {
        "spearman": rho,
        "pearson": pr,
        "rmse": rmse,
        "mae": mae,
        "auroc": auroc,
        "auprc": auprc,
        "ef5": ef5,
        "ef10": ef10,
    }


def split_conformal_90(y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray) -> dict:
    """Strictly validation-calibrated finite-sample split-conformal 90% prediction intervals."""
    res_val = np.abs(np.asarray(y_val, dtype=np.float64) - np.asarray(p_val, dtype=np.float64))
    n_val = len(res_val)
    level = min(1.0, math.ceil((n_val + 1) * 0.90) / n_val)
    q = float(np.quantile(res_val, level, method="higher"))
    res_test = np.abs(np.asarray(y_test, dtype=np.float64) - np.asarray(p_test, dtype=np.float64))
    cov = float(np.mean(res_test <= q))
    return {"q_hat": q, "width": 2.0 * q, "empirical_coverage": cov}


def fit_bootstrap_superlearner(val_preds: np.ndarray, y_val: np.ndarray, seed: int, n_boot: int = 200) -> np.ndarray:
    """Locked-validation 200-bootstrap SLSQP non-negative simplex stacking minimizing MSE."""
    n_val, m = val_preds.shape
    rng = np.random.default_rng(seed + 777)
    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    bounds = [(0.0, 1.0)] * m
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    w_accum = np.zeros(m, dtype=np.float64)

    V = np.asarray(val_preds, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)

    for _ in range(n_boot):
        idx = rng.integers(0, n_val, size=n_val)
        Vb = V[idx]
        yb = yv[idx]
        VtV = Vb.T @ Vb / n_val
        Vty = Vb.T @ yb / n_val

        def obj(w):
            diff = Vb @ w - yb
            return float(np.mean(diff * diff)) + 1e-4 * float(np.sum((w - 1.0 / m) ** 2))

        def grad(w):
            return 2.0 * (VtV @ w - Vty) + 2e-4 * (w - 1.0 / m)

        res = minimize(obj, w0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-9, "maxiter": 100})
        w = np.clip(res.x, 0.0, 1.0)
        s = w.sum()
        w_accum += w / s if s > 0 else w0

    w_mean = w_accum / n_boot
    w_mean = np.clip(w_mean, 0.0, 1.0)
    return (w_mean / w_mean.sum()).astype(np.float64)


class DeepSpCas9CNN(nn.Module):
    """Canonical Kim et al. (Science Advances 2019) multi-kernel 1D-CNN on pure 30x4 sequence."""
    def __init__(self, dropout: float = 0.30):
        super().__init__()
        self.c3 = nn.Conv1d(4, 80, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(4, 80, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(4, 80, kernel_size=7, padding=3)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(240 * 15, 80)
        self.fc2 = nn.Linear(80, 60)
        self.out = nn.Linear(60, 1)

    def forward(self, x_seq4):
        x = x_seq4.transpose(1, 2).contiguous()  # (B, 4, 30)
        h3 = self.pool(F.relu(self.c3(x)))
        h5 = self.pool(F.relu(self.c5(x)))
        h7 = self.pool(F.relu(self.c7(x)))
        h = torch.cat([h3, h5, h7], dim=1).flatten(1)
        h = self.drop(F.relu(self.fc1(h)))
        h = self.drop(F.relu(self.fc2(h)))
        return self.out(h).squeeze(-1)


class DeterministicRelPosSelfAttention(nn.Module):
    """100% deterministic multi-head self-attention with learnable 30x30 relative position bias."""
    def __init__(self, d_model: int = 64, n_heads: int = 4, seq_len: int = 30, dropout: float = 0.15):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, seq_len, seq_len))
        self.drop = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.rel_bias.unsqueeze(0)
        attn = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class DilatedAttnThermoFiLMNet(nn.Module):
    """OP-22B Multi-Scale Dilated 1D-CNN + Deterministic RelPos Self-Attention + Thermodynamic FiLM."""
    def __init__(self, in_ch: int, thermo_dim: int, d_model: int = 64, dropout: float = 0.20):
        super().__init__()
        self.stem = nn.Linear(in_ch, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 30, d_model) * 0.02)

        # Multi-scale dilated residual 1D convolutions (capturing local motif + seed + cut-site span)
        self.conv_d1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.conv_d2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=4, dilation=2)
        self.conv_d4 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)
        self.conv_fuse = nn.Linear(3 * d_model, d_model)
        self.conv_ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # 2-layer deterministic relative-position self-attention
        self.attn1 = DeterministicRelPosSelfAttention(d_model=d_model, n_heads=4, seq_len=30, dropout=dropout)
        self.attn2 = DeterministicRelPosSelfAttention(d_model=d_model, n_heads=4, seq_len=30, dropout=dropout)

        # Thermodynamic FiLM encoder (conditions sequence tokens & pooled features on R-loop + MFE DP)
        self.thermo_enc = nn.Sequential(
            nn.Linear(thermo_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.film_gamma = nn.Linear(64, d_model)
        self.film_beta = nn.Linear(64, d_model)

        # Attention pooling + PAM/Seed/Distal regional pooling
        self.pool_logits = nn.Linear(d_model, 1)

        # Combined head: attn_pool (64) + mean_pool (64) + seed_pool (64) + thermo (64) = 256
        self.head = nn.Sequential(
            nn.Linear(4 * d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, s_tensor, x_thermo):
        h = self.stem(s_tensor) + self.pos_emb  # (B, 30, D)
        ht = h.transpose(1, 2).contiguous()     # (B, D, 30)
        c1 = F.gelu(self.conv_d1(ht))
        c2 = F.gelu(self.conv_d2(ht))
        c4 = F.gelu(self.conv_d4(ht))
        c_cat = torch.cat([c1, c2, c4], dim=1).transpose(1, 2).contiguous()
        h = self.conv_ln(h + self.drop(self.conv_fuse(c_cat)))

        # FiLM modulation from exact biophysical thermodynamics
        t_emb = self.thermo_enc(x_thermo)  # (B, 64)
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(t_emb)).unsqueeze(1)
        beta = 0.25 * self.film_beta(t_emb).unsqueeze(1)
        h = gamma * h + beta

        h = self.attn1(h)
        h = self.attn2(h)

        w_pool = F.softmax(self.pool_logits(h), dim=1)  # (B, 30, 1)
        h_attn = (h * w_pool).sum(dim=1)
        h_mean = h.mean(dim=1)
        h_seed = h[:, 15:25, :].mean(dim=1)  # Cleavage + PAM-proximal seed region
        z = torch.cat([h_attn, h_mean, h_seed, t_emb], dim=1)
        return self.head(z).squeeze(-1)


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth pairwise logistic ranking loss directly encouraging high Spearman rho."""
    b = pred.shape[0]
    if b < 8:
        return pred.new_tensor(0.0)
    # Deterministic reversed-half pairing inside the batch (O(B), zero randomness)
    p_a, p_b = pred[: b // 2], pred[b // 2 : 2 * (b // 2)]
    t_a, t_b = target[: b // 2], target[b // 2 : 2 * (b // 2)]
    diff_t = t_a - t_b
    mask = torch.abs(diff_t) > 0.04
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    sign_t = torch.sign(diff_t[mask])
    diff_p = (p_a[mask] - p_b[mask]) * sign_t
    return F.softplus(-5.0 * diff_p).mean()


def train_deep_spcas9_cnn(S_tr, y_tr, S_va, y_va, S_te, seed: int, epochs: int = 38, bs: int = 256) -> tuple:
    set_deterministic(seed + 1001)
    model = DeepSpCas9CNN(dropout=0.30).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_x = torch.from_numpy(S_tr).to(DEVICE)
    tr_y = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE)
    va_x = torch.from_numpy(S_va).to(DEVICE)
    te_x = torch.from_numpy(S_te).to(DEVICE)
    n_tr = tr_x.shape[0]

    best_rmse = 1e9
    best_state = None
    g = torch.Generator(device="cpu").manual_seed(seed + 2001)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=g).to(DEVICE)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                pred = model(tr_x[idx])
                loss = F.mse_loss(pred, tr_y[idx])
            scaler_amp.scale(loss).backward()
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_va = model(va_x).float().cpu().numpy()
        rmse = float(np.sqrt(np.mean((y_va - p_va) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = model(va_x).float().cpu().numpy().astype(np.float64)
        p_te = model(te_x).float().cpu().numpy().astype(np.float64)
    return p_va, p_te, model


def train_dilated_attn_film(S_tr, T_tr, y_tr, S_va, T_va, y_va, S_te, T_te, seed: int, epochs: int = 48, bs: int = 256) -> tuple:
    set_deterministic(seed + 3001)
    # Standardize continuous spatial channels (20..23) and X_thermo strictly on train
    S_tr_s = S_tr.copy()
    S_va_s = S_va.copy()
    S_te_s = S_te.copy()
    c_mean = S_tr[:, :, 20:].mean(axis=(0, 1), keepdims=True)
    c_std = S_tr[:, :, 20:].std(axis=(0, 1), keepdims=True) + 1e-6
    S_tr_s[:, :, 20:] = (S_tr[:, :, 20:] - c_mean) / c_std
    S_va_s[:, :, 20:] = (S_va[:, :, 20:] - c_mean) / c_std
    S_te_s[:, :, 20:] = (S_te[:, :, 20:] - c_mean) / c_std

    t_scaler = StandardScaler()
    T_tr_s = np.clip(t_scaler.fit_transform(T_tr), -6.0, 6.0).astype(np.float32)
    T_va_s = np.clip(t_scaler.transform(T_va), -6.0, 6.0).astype(np.float32)
    T_te_s = np.clip(t_scaler.transform(T_te), -6.0, 6.0).astype(np.float32)

    model = DilatedAttnThermoFiLMNet(in_ch=S_tr.shape[2], thermo_dim=T_tr.shape[1], d_model=64, dropout=0.22).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_s = torch.from_numpy(S_tr_s).to(DEVICE)
    tr_t = torch.from_numpy(T_tr_s).to(DEVICE)
    tr_y = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE)
    va_s = torch.from_numpy(S_va_s).to(DEVICE)
    va_t = torch.from_numpy(T_va_s).to(DEVICE)
    te_s = torch.from_numpy(S_te_s).to(DEVICE)
    te_t = torch.from_numpy(T_te_s).to(DEVICE)
    n_tr = tr_s.shape[0]

    # Maintain Top-5 validation checkpoints for deterministic SWA weight averaging
    top_ckpts = []
    g = torch.Generator(device="cpu").manual_seed(seed + 4001)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=g).to(DEVICE)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                pred = model(tr_s[idx], tr_t[idx])
                loss_reg = F.mse_loss(pred, tr_y[idx])
                loss_rnk = pairwise_rank_loss(pred, tr_y[idx])
                loss = 0.88 * loss_reg + 0.12 * loss_rnk
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_va = model(va_s, va_t).float().cpu().numpy()
        rmse = float(np.sqrt(np.mean((y_va - p_va) ** 2)))
        if len(top_ckpts) < 5 or rmse < top_ckpts[-1][0]:
            st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_ckpts.append((rmse, st))
            top_ckpts.sort(key=lambda x: x[0])
            top_ckpts = top_ckpts[:5]

    # Deterministic SWA over top-5 validation checkpoints
    avg_state = {}
    for k in top_ckpts[0][1].keys():
        avg_state[k] = sum(st[k] for _, st in top_ckpts) / float(len(top_ckpts))
    model.load_state_dict(avg_state)
    model.eval()
    with torch.no_grad():
        p_va = model(va_s, va_t).float().cpu().numpy().astype(np.float64)
        p_te = model(te_s, te_t).float().cpu().numpy().astype(np.float64)

    pack = {
        "model": model,
        "c_mean": c_mean,
        "c_std": c_std,
        "t_scaler": t_scaler,
    }
    return p_va, p_te, pack


def fit_tabular_suite(X_tr, y_tr, X_va, y_va, X_te, seed: int, log_timings: bool = False) -> tuple:
    """Fit all 5 strictly commercial-permissive tabular base learners with deterministic prediction."""
    preds_va, preds_te, models_out = {}, {}, {}

    # 1. Ridge_Linear
    t0 = time.perf_counter()
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)
    X_te_s = sc.transform(X_te)
    ridge = RidgeCV(alphas=[10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0])
    ridge.fit(X_tr_s, y_tr)
    preds_va["Ridge_Linear"] = ridge.predict(X_va_s).astype(np.float64)
    preds_te["Ridge_Linear"] = ridge.predict(X_te_s).astype(np.float64)
    models_out["Ridge_Linear"] = (sc, ridge)
    if log_timings:
        print(f"    Ridge_Linear: {time.perf_counter() - t0:.2f}s", flush=True)

    # 2. RandomForest (n_jobs=1 before predict for bit-exact 0.000000e+00 drift)
    t0 = time.perf_counter()
    rf = RandomForestRegressor(
        n_estimators=200,
        max_features=0.15,
        min_samples_leaf=3,
        random_state=seed + 11,
        n_jobs=4,
    )
    rf.fit(X_tr, y_tr)
    rf.n_jobs = 1
    preds_va["RandomForest"] = rf.predict(X_va).astype(np.float64)
    preds_te["RandomForest"] = rf.predict(X_te).astype(np.float64)
    models_out["RandomForest"] = rf
    if log_timings:
        print(f"    RandomForest: {time.perf_counter() - t0:.2f}s", flush=True)

    # 3. LightGBM (n_jobs=1, force_col_wise=True to prevent Windows OMP spinlock!)
    t0 = time.perf_counter()
    lgbm = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.45,
        min_child_samples=20,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed + 22,
        n_jobs=1,
        force_col_wise=True,
        verbose=-1,
    )
    lgbm.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    preds_va["LightGBM"] = lgbm.predict(X_va).astype(np.float64)
    preds_te["LightGBM"] = lgbm.predict(X_te).astype(np.float64)
    models_out["LightGBM"] = lgbm
    if log_timings:
        print(f"    LightGBM: {time.perf_counter() - t0:.2f}s", flush=True)

    # 4. CatBoost
    t0 = time.perf_counter()
    cb = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=seed + 33,
        thread_count=2,
        allow_writing_files=False,
        verbose=0,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
    preds_va["CatBoost"] = cb.predict(X_va).astype(np.float64)
    preds_te["CatBoost"] = cb.predict(X_te).astype(np.float64)
    models_out["CatBoost"] = cb
    if log_timings:
        print(f"    CatBoost: {time.perf_counter() - t0:.2f}s", flush=True)

    # 5. XGBoost
    t0 = time.perf_counter()
    xgb_m = xgb.XGBRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.45,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        n_jobs=2,
        random_state=seed + 44,
        early_stopping_rounds=50,
        eval_metric="rmse",
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    preds_va["XGBoost"] = xgb_m.predict(X_va).astype(np.float64)
    preds_te["XGBoost"] = xgb_m.predict(X_te).astype(np.float64)
    models_out["XGBoost"] = xgb_m
    if log_timings:
        print(f"    XGBoost: {time.perf_counter() - t0:.2f}s", flush=True)

    return preds_va, preds_te, models_out


def run_single_split(
    data: dict,
    regime: str,
    s_idx: int,
    override_y_test: np.ndarray = None,
    override_y_train: np.ndarray = None,
    override_y_val: np.ndarray = None,
    return_models: bool = False,
    log_timings: bool = False,
) -> dict:
    """Run all 10 models on one strictly zero-overlap split.
    Note: y_test is NEVER passed into any scaler, model fit, early stopping, or stacker."""
    tr = data[f"{regime}__s{s_idx}_train"]
    va = data[f"{regime}__s{s_idx}_val"]
    te = data[f"{regime}__s{s_idx}_test"]
    seed = 2026 + s_idx

    y_all = data[f"{regime}__y"]
    yb_all = data[f"{regime}__high_eff"]
    y_tr = y_all[tr] if override_y_train is None else override_y_train
    y_va = y_all[va] if override_y_val is None else override_y_val
    y_te = y_all[te] if override_y_test is None else override_y_test
    yb_te = yb_all[te]

    X_full = data[f"{regime}__X_full"]
    X_seq = data[f"{regime}__X_seq_only"]
    X_th = data[f"{regime}__X_thermo"]
    S_seq4 = data[f"{regime}__S_seq4"]
    S_ten = data[f"{regime}__S_tensor"]

    bs = 512 if len(tr) > 6000 else 256

    # Fit 5 tabular models on X_full
    p_va, p_te, tab_full = fit_tabular_suite(
        X_full[tr], y_tr, X_full[va], y_va, X_full[te], seed=seed, log_timings=log_timings
    )

    # Fit GPU DeepSpCas9_CNN (sequence-only 30x4)
    t0 = time.perf_counter()
    p_va["DeepSpCas9_CNN"], p_te["DeepSpCas9_CNN"], mdl_cnn = train_deep_spcas9_cnn(
        S_seq4[tr], y_tr, S_seq4[va], y_va, S_seq4[te], seed=seed, epochs=38, bs=bs
    )
    if log_timings:
        print(f"    DeepSpCas9_CNN: {time.perf_counter() - t0:.2f}s", flush=True)

    # Fit GPU DilatedAttn_ThermoFiLM_Net (sequence + dinucleotide + spatial thermo + FiLM + SWA)
    t0 = time.perf_counter()
    p_va["DilatedAttn_ThermoFiLM_Net"], p_te["DilatedAttn_ThermoFiLM_Net"], pack_film = train_dilated_attn_film(
        S_ten[tr], X_th[tr], y_tr, S_ten[va], X_th[va], y_va, S_ten[te], X_th[te], seed=seed, epochs=48, bs=bs
    )
    if log_timings:
        print(f"    DilatedAttn_ThermoFiLM_Net: {time.perf_counter() - t0:.2f}s", flush=True)

    # Controlled Ablation #1: Abl_NoThermo (5 tabular on X_seq_only + DeepSpCas9_CNN, ZERO thermodynamics)
    t0 = time.perf_counter()
    nt_va, nt_te, tab_nt = fit_tabular_suite(
        X_seq[tr], y_tr, X_seq[va], y_va, X_seq[te], seed=seed + 500, log_timings=False
    )
    nt_keys = ["Ridge_Linear", "RandomForest", "LightGBM", "CatBoost", "XGBoost"]
    V_nt = np.column_stack([nt_va[k] for k in nt_keys] + [p_va["DeepSpCas9_CNN"]])
    T_nt = np.column_stack([nt_te[k] for k in nt_keys] + [p_te["DeepSpCas9_CNN"]])
    w_nt = fit_bootstrap_superlearner(V_nt, y_va, seed=seed + 501)
    p_va["Abl_NoThermo"] = V_nt @ w_nt
    p_te["Abl_NoThermo"] = T_nt @ w_nt
    if log_timings:
        print(f"    Abl_NoThermo suite: {time.perf_counter() - t0:.2f}s", flush=True)

    # Controlled Ablation #2: Abl_NoCNN (5 full tabular models ONLY, ZERO GPU sequence networks)
    V_nc = np.column_stack([p_va[k] for k in nt_keys])
    T_nc = np.column_stack([p_te[k] for k in nt_keys])
    w_nc = fit_bootstrap_superlearner(V_nc, y_va, seed=seed + 601)
    p_va["Abl_NoCNN"] = V_nc @ w_nc
    p_te["Abl_NoCNN"] = T_nc @ w_nc

    # Flagship BW_CRISPR_PRISM (All 7 diverse families fused via locked-validation Bootstrap SuperLearner)
    V_pr = np.column_stack([p_va[k] for k in BASE_MODELS])
    T_pr = np.column_stack([p_te[k] for k in BASE_MODELS])
    w_pr = fit_bootstrap_superlearner(V_pr, y_va, seed=seed + 701)
    p_va["BW_CRISPR_PRISM"] = V_pr @ w_pr
    p_te["BW_CRISPR_PRISM"] = T_pr @ w_pr

    metrics = {m: compute_metrics(y_te, yb_te, p_te[m]) for m in ALL_MODELS}
    conf90 = split_conformal_90(y_va, p_va["BW_CRISPR_PRISM"], y_te, p_te["BW_CRISPR_PRISM"])

    out = {
        "y_val": y_va.astype(np.float64),
        "y_test": y_te.astype(np.float64),
        "y_bin_test": yb_te.astype(np.int32),
        "preds_val": p_va,
        "preds_test": p_te,
        "weights_prism": w_pr,
        "weights_nThermo": w_nt,
        "weights_noCNN": w_nc,
        "metrics": metrics,
        "conf90": conf90,
    }
    if return_models:
        out["models"] = {
            "tab_full": tab_full,
            "tab_nt": tab_nt,
            "mdl_cnn": mdl_cnn,
            "pack_film": pack_film,
            "w_pr": w_pr,
            "w_nt": w_nt,
        }
    return out


def predict_external(models_bundle: dict, X_full, X_seq, X_th, S_seq4, S_ten) -> dict:
    """Evaluate a trained Kim2019 model bundle zero-shot on an external endogenous CRISPR study."""
    tab_full = models_bundle["tab_full"]
    tab_nt = models_bundle["tab_nt"]
    mdl_cnn = models_bundle["mdl_cnn"]
    pack_film = models_bundle["pack_film"]
    w_pr = models_bundle["w_pr"]
    w_nt = models_bundle["w_nt"]

    def pred_tab(tab, X):
        sc, ridge = tab["Ridge_Linear"]
        return {
            "Ridge_Linear": ridge.predict(sc.transform(X)).astype(np.float64),
            "RandomForest": tab["RandomForest"].predict(X).astype(np.float64),
            "LightGBM": tab["LightGBM"].predict(X).astype(np.float64),
            "CatBoost": tab["CatBoost"].predict(X).astype(np.float64),
            "XGBoost": tab["XGBoost"].predict(X).astype(np.float64),
        }

    pf = pred_tab(tab_full, X_full)
    pn = pred_tab(tab_nt, X_seq)

    mdl_cnn.eval()
    with torch.no_grad():
        p_cnn = mdl_cnn(torch.from_numpy(S_seq4).to(DEVICE)).float().cpu().numpy().astype(np.float64)

    S_s = S_ten.copy()
    S_s[:, :, 20:] = (S_ten[:, :, 20:] - pack_film["c_mean"]) / pack_film["c_std"]
    T_s = np.clip(pack_film["t_scaler"].transform(X_th), -6.0, 6.0).astype(np.float32)
    pack_film["model"].eval()
    with torch.no_grad():
        p_film = pack_film["model"](
            torch.from_numpy(S_s).to(DEVICE),
            torch.from_numpy(T_s).to(DEVICE),
        ).float().cpu().numpy().astype(np.float64)

    nt_keys = ["Ridge_Linear", "RandomForest", "LightGBM", "CatBoost", "XGBoost"]
    P_nt = np.column_stack([pn[k] for k in nt_keys] + [p_cnn])
    P_pr = np.column_stack([pf[k] for k in nt_keys] + [p_cnn, p_film])

    return {
        "DeepSpCas9_CNN": p_cnn,
        "DilatedAttn_ThermoFiLM_Net": p_film,
        "Abl_NoThermo": P_nt @ w_nt,
        "BW_CRISPR_PRISM": P_pr @ w_pr,
    }


def main():
    t_global = time.perf_counter()
    print(f"=== BW-CRISPR-PRISM Engine | Device={DEVICE} ===", flush=True)
    raw_npz = np.load(CACHE_DIR / "crispr_features_and_splits.npz", allow_pickle=False)
    data = {k: raw_npz[k] for k in raw_npz.files}
    pins = json.loads((CACHE_DIR / "crispr_pins.json").read_text(encoding="utf-8"))

    replay_dict = {}
    per_regime_splits = {r: [] for r in REGIMES}
    kim_ext_preds = {
        "Azimuth_GeneDisjoint": {k: [] for k in ["DeepSpCas9_CNN", "DilatedAttn_ThermoFiLM_Net", "Abl_NoThermo", "BW_CRISPR_PRISM"]},
        "Hart2016_GeneDisjoint": {k: [] for k in ["DeepSpCas9_CNN", "DilatedAttn_ThermoFiLM_Net", "Abl_NoThermo", "BW_CRISPR_PRISM"]},
    }

    for regime in REGIMES:
        print(f"\n--- Regime: {regime} ---", flush=True)
        for s_idx in range(5):
            ckpt_path = CKPT_DIR / f"{regime}_s{s_idx}.npz"
            need_models = (regime == "Kim2019_SeqDisjoint")
            t0 = time.perf_counter()
            if ckpt_path.exists() and not need_models:
                ck = np.load(ckpt_path, allow_pickle=False)
                y_va = ck["y_val"]
                y_te = ck["y_test"]
                yb_te = ck["y_bin_test"]
                p_va = {m: ck[f"va__{m}"] for m in ALL_MODELS}
                p_te = {m: ck[f"te__{m}"] for m in ALL_MODELS}
                w_pr = ck["weights_prism"]
                metrics = {m: compute_metrics(y_te, yb_te, p_te[m]) for m in ALL_MODELS}
                conf90 = split_conformal_90(y_va, p_va["BW_CRISPR_PRISM"], y_te, p_te["BW_CRISPR_PRISM"])
                res = {
                    "y_val": y_va, "y_test": y_te, "y_bin_test": yb_te,
                    "preds_val": p_va, "preds_test": p_te, "weights_prism": w_pr,
                    "metrics": metrics, "conf90": conf90,
                }
                print(f"  [CKPT] {regime} s{s_idx}: PRISM rho={metrics['BW_CRISPR_PRISM']['spearman']:.4f}", flush=True)
            else:
                res = run_single_split(
                    data, regime, s_idx,
                    return_models=need_models,
                    log_timings=(s_idx == 0),
                )
                save_ck = {
                    "y_val": res["y_val"],
                    "y_test": res["y_test"],
                    "y_bin_test": res["y_bin_test"],
                    "weights_prism": res["weights_prism"],
                }
                for m in ALL_MODELS:
                    save_ck[f"va__{m}"] = res["preds_val"][m]
                    save_ck[f"te__{m}"] = res["preds_test"][m]
                np.savez_compressed(ckpt_path, **save_ck)
                if need_models:
                    # Evaluate Kim2019 trained bundle zero-shot on Azimuth & Hart2016
                    for ext_reg in ["Azimuth_GeneDisjoint", "Hart2016_GeneDisjoint"]:
                        ep = predict_external(
                            res["models"],
                            data[f"{ext_reg}__X_full"],
                            data[f"{ext_reg}__X_seq_only"],
                            data[f"{ext_reg}__X_thermo"],
                            data[f"{ext_reg}__S_seq4"],
                            data[f"{ext_reg}__S_tensor"],
                        )
                        for mk, arr in ep.items():
                            kim_ext_preds[ext_reg][mk].append(arr)

                dt = time.perf_counter() - t0
                pm = res["metrics"]["BW_CRISPR_PRISM"]
                print(
                    f"  {regime} s{s_idx} ({dt:.1f}s): PRISM rho={pm['spearman']:.4f} r={pm['pearson']:.4f} "
                    f"RMSE={pm['rmse']:.4f} AUC={pm['auroc']:.4f} EF5%={pm['ef5']:.2f}x "
                    f"Conf90={100*res['conf90']['empirical_coverage']:.1f}% | "
                    f"NoThermo rho={res['metrics']['Abl_NoThermo']['spearman']:.4f} | "
                    f"NoCNN rho={res['metrics']['Abl_NoCNN']['spearman']:.4f} | "
                    f"DeepSpCas9 rho={res['metrics']['DeepSpCas9_CNN']['spearman']:.4f}",
                    flush=True,
                )

            per_regime_splits[regime].append(res)
            replay_dict[f"{regime}__s{s_idx}__y_val"] = res["y_val"]
            replay_dict[f"{regime}__s{s_idx}__y_test"] = res["y_test"]
            replay_dict[f"{regime}__s{s_idx}__y_bin_test"] = res["y_bin_test"]
            for m in ALL_MODELS:
                replay_dict[f"{regime}__s{s_idx}__va__{m}"] = res["preds_val"][m]
                replay_dict[f"{regime}__s{s_idx}__te__{m}"] = res["preds_test"][m]

    # Cross-Study Zero-Shot Transfer Evaluation (Kim2019 5-seed ensemble -> unseen Azimuth & Hart2016)
    print("\n--- Cross-Study Zero-Shot Transfer (Kim2019 -> Endogenous Human Genes) ---", flush=True)
    kim_spacers = set(s[4:24] for s in data["Kim2019_SeqDisjoint__seq30"].tolist())
    cross_study = {}
    for ext_reg in ["Azimuth_GeneDisjoint", "Hart2016_GeneDisjoint"]:
        ext_spacers = [s[4:24] for s in data[f"{ext_reg}__seq30"].tolist()]
        disjoint_mask = np.array([sp not in kim_spacers for sp in ext_spacers], dtype=bool)
        y_ext = data[f"{ext_reg}__y"][disjoint_mask]
        yb_ext = data[f"{ext_reg}__high_eff"][disjoint_mask]
        cross_study[ext_reg] = {
            "n_disjoint_guides": int(disjoint_mask.sum()),
            "n_excluded_overlap": int((~disjoint_mask).sum()),
            "models": {},
        }
        for mk in ["DeepSpCas9_CNN", "DilatedAttn_ThermoFiLM_Net", "Abl_NoThermo", "BW_CRISPR_PRISM"]:
            avg_pred = np.mean(np.stack(kim_ext_preds[ext_reg][mk], axis=0), axis=0)[disjoint_mask]
            replay_dict[f"ZeroShot_Kim_to_{ext_reg}__{mk}"] = avg_pred
            m_ext = compute_metrics(y_ext, yb_ext, avg_pred)
            cross_study[ext_reg]["models"][mk] = m_ext
            print(
                f"  Kim2019 -> {ext_reg} [{mk}] (n={disjoint_mask.sum()}): "
                f"rho={m_ext['spearman']:.4f}, r={m_ext['pearson']:.4f}, AUC={m_ext['auroc']:.4f}, EF5%={m_ext['ef5']:.2f}x",
                flush=True,
            )
        replay_dict[f"ZeroShot_Kim_to_{ext_reg}__y"] = y_ext
        replay_dict[f"ZeroShot_Kim_to_{ext_reg}__y_bin"] = yb_ext

    # Live Hostile +1e9 Test-Label Corruption Audit (Azimuth_GeneDisjoint seed 0)
    print("\n--- Live Hostile +1e9 Test-Label Corruption Audit ---", flush=True)
    clean_s0 = per_regime_splits["Azimuth_GeneDisjoint"][0]
    y_te_hostile = np.full_like(clean_s0["y_test"], 1e9, dtype=np.float32)
    hostile_s0 = run_single_split(data, "Azimuth_GeneDisjoint", 0, override_y_test=y_te_hostile)
    max_drift_by_model = {}
    for m in ALL_MODELS:
        d = float(np.max(np.abs(clean_s0["preds_test"][m] - hostile_s0["preds_test"][m])))
        max_drift_by_model[m] = d
    max_hostile_drift = max(max_drift_by_model.values())
    print(f"  Max Live Hostile +1e9 Drift across ALL 10 models: {max_hostile_drift:.6e}", flush=True)
    assert max_hostile_drift == 0.0, f"NON-ZERO HOSTILE DRIFT: {max_drift_by_model}"

    # 5-Seed Shuffled-Target Null Sanity Check (Azimuth_GeneDisjoint)
    print("\n--- 5-Seed Shuffled-Target Null Control (Azimuth_GeneDisjoint) ---", flush=True)
    null_rhos, null_aucs = [], []
    for s_idx in range(5):
        rng_n = np.random.default_rng(9999 + s_idx)
        tr = data[f"Azimuth_GeneDisjoint__s{s_idx}_train"]
        va = data[f"Azimuth_GeneDisjoint__s{s_idx}_val"]
        y_all = data["Azimuth_GeneDisjoint__y"]
        y_tr_shuf = rng_n.permutation(y_all[tr])
        y_va_shuf = rng_n.permutation(y_all[va])
        # Fast null check using full Ridge + LGB + CB + XGB + RF (Abl_NoCNN + PRISM proxy) or full split
        # Run full split on seed 0..4 to verify true end-to-end null
        res_null = run_single_split(
            data, "Azimuth_GeneDisjoint", s_idx,
            override_y_train=y_tr_shuf,
            override_y_val=y_va_shuf,
        )
        null_rhos.append(res_null["metrics"]["BW_CRISPR_PRISM"]["spearman"])
        null_aucs.append(res_null["metrics"]["BW_CRISPR_PRISM"]["auroc"])
    print(
        f"  5-Seed Shuffled Null PRISM: mean_rho={np.mean(null_rhos):.4f} +/- {np.std(null_rhos):.4f}, "
        f"mean_AUROC={np.mean(null_aucs):.4f} +/- {np.std(null_aucs):.4f}",
        flush=True,
    )

    # Aggregate 3-Regime x 5-Seed = 15-Split Summary Statistics, Friedman & Wilcoxon
    regime_summary = {}
    all15_vals = {metric: {m: [] for m in ALL_MODELS} for metric in ["spearman", "pearson", "rmse", "mae", "auroc", "auprc", "ef5", "ef10"]}
    conformal_summary = {}
    prism_weights_by_regime = {}

    for regime in REGIMES:
        regime_summary[regime] = {}
        for m in ALL_MODELS:
            regime_summary[regime][m] = {}
            for metric in all15_vals.keys():
                vals = [sp["metrics"][m][metric] for sp in per_regime_splits[regime]]
                all15_vals[metric][m].extend(vals)
                regime_summary[regime][m][metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                    "per_seed": [float(v) for v in vals],
                }
        covs = [sp["conf90"]["empirical_coverage"] for sp in per_regime_splits[regime]]
        wids = [sp["conf90"]["width"] for sp in per_regime_splits[regime]]
        conformal_summary[regime] = {
            "mean_empirical_coverage": float(np.mean(covs)),
            "std_empirical_coverage": float(np.std(covs, ddof=1)),
            "mean_width": float(np.mean(wids)),
            "per_seed_coverage": [float(v) for v in covs],
        }
        w_mat = np.stack([sp["weights_prism"] for sp in per_regime_splits[regime]], axis=0)
        prism_weights_by_regime[regime] = {
            BASE_MODELS[i]: float(np.mean(w_mat[:, i])) for i in range(len(BASE_MODELS))
        }

    # Macro 3-regime averages across all 15 splits + Friedman ranks + paired Wilcoxon vs PRISM
    macro_summary = {}
    for m in ALL_MODELS:
        macro_summary[m] = {
            metric: float(np.mean(all15_vals[metric][m])) for metric in all15_vals.keys()
        }

    friedman_out = {}
    wilcoxon_out = {}
    for metric, higher_better in [("spearman", True), ("pearson", True), ("rmse", False), ("auroc", True)]:
        mat = np.column_stack([all15_vals[metric][m] for m in ALL_MODELS])  # (15, 10)
        stat, p_fr = friedmanchisquare(*[mat[:, j] for j in range(len(ALL_MODELS))])
        # Average rank (1 = best)
        ranks = np.zeros_like(mat)
        for i in range(mat.shape[0]):
            order = np.argsort(-mat[i] if higher_better else mat[i])
            r_row = np.empty(len(ALL_MODELS))
            r_row[order] = np.arange(1, len(ALL_MODELS) + 1)
            ranks[i] = r_row
        avg_ranks = {ALL_MODELS[j]: float(np.mean(ranks[:, j])) for j in range(len(ALL_MODELS))}
        friedman_out[metric] = {"chi2": float(stat), "p_value": float(p_fr), "avg_ranks": avg_ranks}

        wilcoxon_out[metric] = {}
        ref = np.array(all15_vals[metric]["BW_CRISPR_PRISM"], dtype=np.float64)
        for m in ALL_MODELS:
            if m == "BW_CRISPR_PRISM":
                continue
            oth = np.array(all15_vals[metric][m], dtype=np.float64)
            diff = (ref - oth) if higher_better else (oth - ref)
            wins = int(np.sum(diff > 1e-12))
            ties = int(np.sum(np.abs(diff) <= 1e-12))
            losses = int(np.sum(diff < -1e-12))
            try:
                _, p_w = wilcoxon(ref, oth, alternative="two-sided", zero_method="wilcox")
                p_w = float(p_w)
            except Exception:
                p_w = 1.0
            wilcoxon_out[metric][m] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_delta": float(np.mean(diff)),
                "p_value": p_w,
            }

    replay_path = RESULTS_DIR / "crispr_oof_replay.npz"
    np.savez_compressed(replay_path, **replay_dict)

    summary = {
        "benchmark": "BW-CRISPR-PRISM",
        "version": "1.0",
        "commercial_permissive_only": True,
        "uses_tabpfn": False,
        "device": str(DEVICE),
        "elapsed_seconds": round(time.perf_counter() - t_global, 2),
        "regimes": REGIMES,
        "models": ALL_MODELS,
        "base_models": BASE_MODELS,
        "corpus": pins,
        "macro_15split_summary": macro_summary,
        "per_regime_summary": regime_summary,
        "friedman_15splits": friedman_out,
        "wilcoxon_vs_prism_15splits": wilcoxon_out,
        "split_conformal_90": {
            "per_regime": conformal_summary,
            "macro_mean_coverage": float(np.mean([conformal_summary[r]["mean_empirical_coverage"] for r in REGIMES])),
        },
        "superlearner_mean_weights": prism_weights_by_regime,
        "cross_study_zero_shot_transfer": cross_study,
        "op16_audits": {
            "live_hostile_1e9_max_drift": max_hostile_drift,
            "live_hostile_1e9_by_model": max_drift_by_model,
            "shuffled_target_null_azimuth_5seeds": {
                "mean_spearman": float(np.mean(null_rhos)),
                "std_spearman": float(np.std(null_rhos, ddof=1)),
                "mean_auroc": float(np.mean(null_aucs)),
                "std_auroc": float(np.std(null_aucs, ddof=1)),
                "per_seed_spearman": [float(x) for x in null_rhos],
                "per_seed_auroc": [float(x) for x in null_aucs],
            },
        },
    }
    summary_path = RESULTS_DIR / "crispr_prism_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ 3-REGIME MACRO LEADERBOARD (15 ZERO-OVERLAP SPLITS) ================", flush=True)
    ranked = sorted(ALL_MODELS, key=lambda m: -macro_summary[m]["spearman"])
    for rk, m in enumerate(ranked, 1):
        ms = macro_summary[m]
        fr_r = friedman_out["spearman"]["avg_ranks"][m]
        if m == "BW_CRISPR_PRISM":
            wtxt = "REF"
        else:
            w = wilcoxon_out["spearman"][m]
            wtxt = f"{w['wins']}W-{w['losses']}L (p={w['p_value']:.2e})"
        print(
            f"  #{rk:2d} {m:27s} | rho={ms['spearman']:.4f} | r={ms['pearson']:.4f} | "
            f"RMSE={ms['rmse']:.4f} | AUC={ms['auroc']:.4f} | EF5%={ms['ef5']:.2f}x | "
            f"EF10%={ms['ef10']:.2f}x | Rk(rho)={fr_r:.2f} | Wilc={wtxt}",
            flush=True,
        )
    print(f"\nMacro Split-Conformal 90% Coverage: {100*summary['split_conformal_90']['macro_mean_coverage']:.2f}%", flush=True)
    print(f"Total elapsed: {summary['elapsed_seconds']:.1f}s | Saved {summary_path} & {replay_path}", flush=True)


if __name__ == "__main__":
    main()
