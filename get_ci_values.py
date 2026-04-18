#!/usr/bin/env python3
"""
Quick CI extraction script for Table 1 in main.tex.
Run: python3 get_ci_values.py
Outputs exact R², RMSE, 95% CI, Shapiro-Wilk p for all models.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import shapiro

DATA_DIR  = "data"
SEEDS     = [0, 1, 2, 3, 4, 5, 42]
N_FOLDS   = 5
BOOTSTRAP = 1000

FEATURES_BASE = [
    "ionic_radius_A", "hsab_hardness_eV", "charge", "coord_number",
    "donor_N", "donor_O", "total_donors", "ring_size", "is_macrocyclic",
    "size_mismatch_A", "cavity_volume_A3", "edta_logK",
]
FEATURES_DFT = FEATURES_BASE + ["eint_eV"]

# ── Data loading ───────────────────────────────────────────────────────────────
logk   = pd.read_csv(f"{DATA_DIR}/logK1_dataset.csv")
_m     = pd.read_csv(f"{DATA_DIR}/metal_descriptors.csv")
metals = _m.drop(columns=["metal"]).rename(columns={"symbol": "metal"})[["metal","charge","ionic_radius_A","coord_number","hsab_hardness_eV","edta_logK"]]
chels  = pd.read_csv(f"{DATA_DIR}/chelator_descriptors.csv")
chels  = chels[["chelator","ring_size","is_macrocyclic","donor_N","donor_O",
                "total_donors","cavity_volume_A3","optimal_radius_A"]]
dft_all = pd.read_csv(f"{DATA_DIR}/dft_eint.csv")
dft_kim = dft_all[dft_all["source"]=="Kim2026molpharm"][["metal","chelator","eint_eV"]]
dft_tw  = dft_all[dft_all["source"]=="ThisWork"][["metal","chelator","eint_eV"]]
dft = pd.merge(dft_kim, dft_tw, on=["metal","chelator"], how="outer", suffixes=("_kim","_tw"))
dft["eint_eV"] = dft["eint_eV_kim"].fillna(dft["eint_eV_tw"])
dft = dft[["metal","chelator","eint_eV"]]

df = logk.merge(metals, on="metal", how="left").merge(chels, on="chelator", how="left").merge(dft, on=["metal","chelator"], how="left")
df["size_mismatch_A"] = df["ionic_radius_A"] - df["optimal_radius_A"]
print(f"Dataset: n={len(df)}")

def bootstrap_ci(values, n_boot=BOOTSTRAP, ci=0.95, seed=0):
    rng   = np.random.RandomState(seed)
    boots = [rng.choice(values, len(values), replace=True).mean() for _ in range(n_boot)]
    return np.percentile(boots, 100*(1-ci)/2), np.percentile(boots, 100*(1+ci)/2)

def run_cv(df, features, factory, target="logK"):
    r2_list, rmse_list, oof_preds, oof_true = [], [], [], []
    X  = df[features].values.astype(float)
    y  = df[target].values.astype(float)
    for seed in SEEDS:
        for tr, te in KFold(N_FOLDS, shuffle=True, random_state=seed).split(X):
            Xtr, Xte = X[tr].copy(), X[te].copy()
            ytr, yte = y[tr], y[te]
            means = np.nanmean(Xtr, axis=0)
            for j in range(Xtr.shape[1]):
                Xtr[:,j] = np.where(np.isnan(Xtr[:,j]), means[j], Xtr[:,j])
                Xte[:,j] = np.where(np.isnan(Xte[:,j]), means[j], Xte[:,j])
            m = factory(seed); m.fit(Xtr, ytr); yp = m.predict(Xte)
            r2_list.append(r2_score(yte, yp))
            rmse_list.append(np.sqrt(mean_squared_error(yte, yp)))
            oof_preds.extend(yp); oof_true.extend(yte)
    return (np.array(r2_list), np.array(rmse_list),
            np.array(oof_preds), np.array(oof_true))

GBM = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, min_samples_leaf=3)

configs = [
    ("A0 Ridge",    lambda s: Ridge(alpha=1.0),                          FEATURES_BASE),
    ("A1 GBM",      lambda s: GradientBoostingRegressor(**GBM, random_state=s), FEATURES_BASE),
    ("A2 GBM+DFT",  lambda s: GradientBoostingRegressor(**GBM, random_state=s), FEATURES_DFT),
    ("A3 RF+GBM",   lambda s: RandomForestRegressor(n_estimators=200, max_depth=6, random_state=s), FEATURES_DFT),
]

print("\n" + "="*80)
print(f"{'Model':<14} {'R²':>7} {'±SD':>6} {'RMSE':>6} {'±SD':>6} {'95% CI R²':>18}")
print("="*80)

oof_a2 = None
for name, factory, feats in configs:
    df_use = df.dropna(subset=[f for f in feats if f != "eint_eV"])
    r2s, rmses, oof_p, oof_t = run_cv(df_use, feats, factory)
    ci_lo, ci_hi = bootstrap_ci(r2s)
    ci_rmse_lo, ci_rmse_hi = bootstrap_ci(rmses)
    print(f"{name:<14} {r2s.mean():>7.4f} {r2s.std():>6.4f} "
          f"{rmses.mean():>6.4f} {rmses.std():>6.4f} "
          f"  [{ci_lo:.4f}, {ci_hi:.4f}]")
    if name == "A2 GBM+DFT":
        oof_a2 = (oof_p, oof_t)

print("="*80)

# ── Shapiro–Wilk on A2 residuals ──────────────────────────────────────────────
if oof_a2 is not None:
    resid = oof_a2[1] - oof_a2[0]
    sw_s, sw_p = shapiro(resid[:5000])
    print(f"\nA2 Shapiro–Wilk: stat={sw_s:.4f}  p={sw_p:.4f}")
    print(f"A2 n_oof = {len(resid)}")

# ── LOMO-CV ───────────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("LOMO-CV (A2 GBM+DFT, seed=42)")
print("="*50)
df_a2 = df.dropna(subset=[f for f in FEATURES_DFT if f != "eint_eV"])
factory_a2 = lambda s: GradientBoostingRegressor(**GBM, random_state=s)
X  = df_a2[FEATURES_DFT].values.astype(float)
y  = df_a2["logK"].values.astype(float)
ms = df_a2["metal"].values

for metal in sorted(df_a2["metal"].unique()):
    mask = ms == metal
    Xtr, Xte = X[~mask].copy(), X[mask].copy()
    ytr, yte = y[~mask], y[mask]
    means = np.nanmean(Xtr, axis=0)
    for j in range(Xtr.shape[1]):
        Xtr[:,j] = np.where(np.isnan(Xtr[:,j]), means[j], Xtr[:,j])
        Xte[:,j] = np.where(np.isnan(Xte[:,j]), means[j], Xte[:,j])
    m = factory_a2(42); m.fit(Xtr, ytr); yp = m.predict(Xte)
    r2   = r2_score(yte, yp) if len(yte) > 1 else float('nan')
    rmse = np.sqrt(mean_squared_error(yte, yp))
    tier = "Interpolation" if r2>=0.6 else "Partial" if r2>=0 else "OOD"
    print(f"  {metal:<4} n={mask.sum():>2}  R²={r2:>7.4f}  RMSE={rmse:>6.4f}  {tier}")
