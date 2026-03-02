#!/usr/bin/env python3
"""
Reproducibility package — Effort-estimation framework for GenAI-assisted
software development.

Reproduces ALL empirical results reported in the paper:
  1. Retrospective calibration (N=20, LOOCV, p=3 governing-eq. components)
  2. Baseline comparisons (Expert, COCOMO II*, Simple OLS, Ridge, Lasso, ENet)
  3. Wilcoxon signed-rank + Holm-Bonferroni correction
  4. Bootstrap confidence intervals (B=10 000)
  5. Stratified accuracy by project size
  6. Leave-one-out and repeated 5-fold cross-validation
  7. Outlier sensitivity
  8. Bootstrapped PCA (B=10 000) for dimensional stability
  9. Sobol sensitivity analysis (N=10 000) with CIs
 10. EL-HI incremental validation
 11. Ablation study (top-1, top-2, full)
 12. Adjustment-factor form comparison (multiplicative / log-linear / additive)
 13. Productivity-paradox simulation
 14. Prospective validation (3 / 5 completed cases)
 15. Per-project results table

Usage:  python reproduce_all.py
Output: output/ directory  (JSON, CSV, PDF/PNG figures)
"""

import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 0  CONFIG ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
BASE   = os.path.dirname(os.path.abspath(__file__))
ODIR   = os.path.join(BASE, "output")
DDIR   = os.path.join(BASE, "data")
os.makedirs(ODIR, exist_ok=True)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── 1  DATA I/O ──────────────────────────────────────────────────────────
def load_retro():
    p = os.path.join(DDIR, "retrospective_projects.csv")
    df = pd.read_csv(p)
    df["L_gen"] = df["alpha_IA"] * df["L_total"] / np.maximum(1 - df["delta"], 0.01)
    return df

def load_prosp():
    p = os.path.join(DDIR, "prospective_cases.csv")
    df = pd.read_csv(p)
    df["L_gen"] = df["alpha_IA"] * df["L_total"] / np.maximum(1 - df["delta"], 0.01)
    return df

# ── 2  HVF MODEL (3-component governing equation) ───────────────────────
H_PE = 0.50; T_VL = 0.005; T_INV = 0.75; T_FB = 0.25; N_VC = 2.0

def _sub(df):
    """Per-row sub-components from the four dimensions."""
    Lg = df["L_gen"]; Lgpf = Lg / np.maximum(df["F"], 1)
    f_peo  = df["F"] * df["Phi_avg"] * df["mu_it"] * H_PE
    f_rev  = df["F"] * df["rho_v"] * df["Psi"] * Lgpf * T_VL
    f_hal  = df["eta"] * T_INV
    f_fb   = df["F"] * N_VC * T_FB
    f_man  = df["L_total"] * (1 - df["alpha_IA"]) / df["R_hum"]
    f_inf  = df["E_infra"].astype(float)
    return f_peo, f_rev, f_hal, f_fb, f_man, f_inf

def hvf_adj(df):
    return ((1 + df["xi_nov"]) * (1 - df["xi_skill"])) / (1 + df["xi_par"])

def hvf_X3(df):
    """Three composite features aligned with governing-equation components.
       C_AI  = sum of four AI-interaction sub-terms
       C_man = manual-coding effort proxy
       C_inf = infrastructure overhead
    """
    fp, fr, fh, ffb, fm, fi = _sub(df)
    a = hvf_adj(df).values
    C_AI  = (fp + fr + fh + ffb).values * a
    C_man = fm.values * a
    C_inf = fi.values * a
    return np.column_stack([C_AI, C_man, C_inf])

def hvf_X6(df):
    """Six sub-features × adjustment (used for ablation / EL-HI analyses)."""
    fp, fr, fh, ffb, fm, fi = _sub(df)
    a = hvf_adj(df).values
    return np.column_stack([v.values * a for v in [fp, fr, fh, ffb, fm, fi]])

P_FULL = 3                    # effective predictors for adj-R² with X3

def _loocv_ols(X, y):
    n = len(y); preds = np.zeros(n)
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        preds[i] = max(LinearRegression().fit(X[m], y[m]).predict(X[i:i+1])[0], 0)
    return preds

def hvf_loocv(df):
    return _loocv_ols(hvf_X3(df), df["actual_hours"].values)

def hvf_full(df):
    X, y = hvf_X3(df), df["actual_hours"].values
    reg = LinearRegression().fit(X, y)
    return np.maximum(reg.predict(X), 0), reg

# ── 3  BASELINES ─────────────────────────────────────────────────────────
def cocomo_preds(df, m_ai):
    a, b0, sf = 2.94, 0.91, 15.0
    b = b0 + 0.01 * sf
    risk_em = df["risk_level"].map({1: 0.88, 2: 1.05, 3: 1.30}).values
    ksloc = (df["L_total"] / 1000.0).values
    return a * np.power(ksloc, b) * risk_em * m_ai * 152.0

def fit_m_ai(df):
    y = df["actual_hours"].values
    best, bm = 999, 0.5
    for m in np.arange(0.05, 1.51, 0.01):
        p = cocomo_preds(df, m)
        mape = np.mean(np.abs(p - y) / y)
        if mape < best: best, bm = mape, m
    return bm

def cocomo_loocv(df):
    y = df["actual_hours"].values; n = len(y); out = np.zeros(n)
    for i in range(n):
        tr = df.drop(i).reset_index(drop=True)
        m = fit_m_ai(tr)
        out[i] = cocomo_preds(df.iloc[i:i+1], m)[0]
    return out

def simple_loocv(df):
    X = df[["L_total", "risk_level"]].values.astype(float)
    return _loocv_ols(X, df["actual_hours"].values)

def _ml_features(df):
    cols = ["F","L_total","alpha_IA","delta","kappa","rho_v","Phi_avg","Psi",
            "eta","R_hum","E_infra","xi_nov","xi_skill","xi_par","mu_it",
            "gen_ai_exp","tau_mu","phi_ctx","rho_thr","team_size","risk_level",
            "n_HI","L_gen"]
    return df[cols].values.astype(float)

def ml_loocv(df, cls, **kw):
    X, y = _ml_features(df), df["actual_hours"].values
    n = len(y); out = np.zeros(n); sc = StandardScaler()
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        Xs = sc.fit_transform(X[m])
        reg = cls(**kw).fit(Xs, y[m])
        out[i] = max(reg.predict(sc.transform(X[i:i+1]))[0], 0)
    return out

# ── 4  METRICS ───────────────────────────────────────────────────────────
def metrics(y, p, lab="", pp=P_FULL):
    ape = np.abs(p - y) / y; ae = np.abs(p - y); se = (p - y) / y
    smape = np.mean(2*ae / (np.abs(y)+np.abs(p))) * 100
    naive = np.mean(np.abs(y - np.mean(y)))
    mase = np.mean(ae) / naive if naive else np.nan
    ss_r = np.sum((y-p)**2); ss_t = np.sum((y-np.mean(y))**2)
    r2 = 1 - ss_r/ss_t if ss_t else np.nan
    n = len(y)
    ar2 = 1 - (1-r2)*(n-1)/(n-pp-1) if n > pp+1 else np.nan
    return dict(label=lab, MAPE=np.mean(ape)*100, MdAPE=np.median(ape)*100,
                sMAPE=smape, MAE=np.mean(ae), MdAE=np.median(ae),
                RMSE=np.sqrt(np.mean(ae**2)), MASE=mase,
                Pred025=np.mean(ape<=0.25), R2=r2, AdjR2=ar2,
                MeanSE=np.mean(se)*100, APE=ape*100)

# ── 5  STATISTICAL TESTS ────────────────────────────────────────────────
def wilcox(a, b):     return stats.wilcoxon(a, b)
def cliff(x, y):
    n1, n2 = len(x), len(y)
    return (sum(1 for xi in x for yi in y if xi>yi) -
            sum(1 for xi in x for yi in y if xi<yi)) / (n1*n2)
def holm(pvals):
    n = len(pvals); o = np.argsort(pvals); adj = np.zeros(n)
    for r, i in enumerate(o): adj[i] = min(pvals[i]*(n-r), 1.0)
    for r in range(1, n):
        adj[o[r]] = max(adj[o[r]], adj[o[r-1]])
    return adj

def boot_mape(y, p, B=10000, ci=0.95):
    ape = np.abs(p-y)/y; n = len(ape); rng = np.random.RandomState(SEED)
    ms = [np.mean(ape[rng.choice(n, n, replace=True)]) for _ in range(B)]
    lo = np.percentile(ms, (1-ci)/2*100)*100
    hi = np.percentile(ms, (1+ci)/2*100)*100
    return lo, hi

# ── 6  ROBUSTNESS ────────────────────────────────────────────────────────
def rep_kfold(df, nr=20, ns=5):
    X, y = hvf_X3(df), df["actual_hours"].values
    rkf = RepeatedKFold(n_splits=ns, n_repeats=nr, random_state=SEED)
    fm, fp = [], []
    for tri, tsi in rkf.split(X):
        reg = LinearRegression().fit(X[tri], y[tri])
        pr = np.maximum(reg.predict(X[tsi]), 0)
        a = np.abs(pr-y[tsi])/y[tsi]
        fm.append(np.mean(a)*100); fp.append(np.mean(a<=0.25))
    return dict(mean_mape=np.mean(fm), sd_mape=np.std(fm),
                p95_mape=np.percentile(fm, 95), mean_pred=np.mean(fp))

# ── 7  BOOTSTRAPPED PCA ─────────────────────────────────────────────────
def boot_pca(df, B=10000, nc=4):
    from sklearn.decomposition import PCA
    X = hvf_X6(df); n = X.shape[0]
    pca0 = PCA(n_components=min(nc, X.shape[1])).fit(X)
    vf = np.sum(pca0.explained_variance_ratio_)*100
    rng = np.random.RandomState(SEED); rec = 0; ves = []; ls = []
    for _ in range(B):
        idx = rng.choice(n, n, replace=True)
        try:
            pc = PCA(n_components=min(nc, X.shape[1])).fit(X[idx])
            v = np.sum(pc.explained_variance_ratio_)*100; ves.append(v)
            if v > 70: rec += 1
            ls.append(pc.components_)
        except: pass
    lm = np.array(ls)
    ciw = np.mean(np.percentile(lm, 97.5, axis=0) - np.percentile(lm, 2.5, axis=0))
    return dict(var_full=vf, recovery_pct=rec/len(ves)*100,
                mean_var=np.mean(ves), sd_var=np.std(ves), mean_ci_width=ciw)

# ── 8  SOBOL ─────────────────────────────────────────────────────────────
def sobol_analysis(N_s=10000):
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
    prob = dict(num_vars=5,
        names=["delta","rho_v","alpha_IA","Phi_avg","eta_norm"],
        bounds=[[0.10,0.45],[0.30,0.98],[0.18,0.65],[1.0,4.5],[0.0,1.0]])
    X = sobol_sample.sample(prob, N_s, calc_second_order=False)
    F,L,Rh,Ei = 15,2000,50,90; Psi=2.0; mu=1.5
    Y = np.zeros(len(X))
    for i,(d,rv,ai,ph,en) in enumerate(X):
        eta = en*40; Lg = ai*L/max(1-d,0.01); Lgf = Lg/F
        hpeo = ph*mu*H_PE
        tvrc = rv*Psi*Lgf*T_VL + (eta/F)*T_INV + N_VC*T_FB
        Y[i] = F*(hpeo+tvrc) + L*(1-ai)/Rh + Ei
    Si = sobol_analyze.analyze(prob, Y, calc_second_order=False,
                               conf_level=0.95, print_to_console=False)
    return dict(names=prob["names"], S1=Si["S1"], S1_conf=Si["S1_conf"],
                ST=Si["ST"], n_eval=len(Y))

# ── 9  EL-HI VALIDATION ─────────────────────────────────────────────────
def elhi_val(df):
    y = df["actual_hours"].values; n = len(y)
    a = hvf_adj(df).values
    X_full = hvf_X3(df)           # uses EL-HI via mu_it in C_AI
    pf = _loocv_ols(X_full, y)
    # LOC/h variant: replace C_AI with a purely LOC-proportional term
    fp, fr, fh, ffb, fm, fi = _sub(df)
    # Remove mu_it from f_peo → h_peo_simple = F * Phi * H_PE (no HI)
    fp_noh = df["F"] * df["Phi_avg"] * H_PE
    C_AI_loch = (fp_noh + fr + fh + ffb).values * a
    C_man = fm.values * a; C_inf = fi.values * a
    X_loch = np.column_stack([C_AI_loch, C_man, C_inf])
    pl = _loocv_ols(X_loch, y)
    mf = metrics(y, pf, "HVF-full"); ml_ = metrics(y, pl, "LOC/h-var")
    # Partial F
    r1 = LinearRegression().fit(X_full, y); r2_ = LinearRegression().fit(X_loch, y)
    ss1 = np.sum((y-r1.predict(X_full))**2); ss2 = np.sum((y-r2_.predict(X_loch))**2)
    F_stat = ((ss2-ss1)/1)/(ss1/(n-P_FULL-1)) if ss1 > 0 else 0
    F_p = 1 - stats.f.cdf(max(F_stat, 0), 1, n-P_FULL-1)
    return dict(full_mape=mf["MAPE"], full_pred=mf["Pred025"], full_r2=mf["R2"],
                loch_mape=ml_["MAPE"], loch_pred=ml_["Pred025"], loch_r2=ml_["R2"],
                delta_r2=mf["R2"]-ml_["R2"], f_stat=F_stat, f_p=F_p)

# ── 10  ABLATION ─────────────────────────────────────────────────────────
def ablation(df):
    y = df["actual_hours"].values; X = hvf_X3(df)
    configs = {"top1": [0], "top2": [0,1], "full": [0,1,2]}
    res = {}
    for nm, cols in configs.items():
        p = _loocv_ols(X[:, cols], y)
        m = metrics(y, p, nm, pp=len(cols))
        res[nm] = dict(MAPE=m["MAPE"], Pred025=m["Pred025"])
    return res

# ── 11  ADJUSTMENT FORM COMPARISON ───────────────────────────────────────
def adj_form(df):
    X_raw = hvf_X3(df); y = df["actual_hours"].values; n = len(y)
    xn, xs, xp = df["xi_nov"].values, df["xi_skill"].values, df["xi_par"].values
    # Form 1: multiplicative (current – embedded in X_raw)
    p1 = _loocv_ols(X_raw, y); m1 = np.mean(np.abs(p1-y)/y)*100
    # Need raw unadjusted features
    fp, fr, fh, ffb, fm, fi = _sub(df)
    C_AI_raw  = (fp+fr+fh+ffb).values
    C_man_raw = fm.values
    C_inf_raw = fi.values
    Xr = np.column_stack([C_AI_raw, C_man_raw, C_inf_raw])
    # Form 2: additive – raw features + adjustment columns
    X2 = np.column_stack([Xr, xn, xs, xp])
    p2 = _loocv_ols(X2, y); m2 = np.mean(np.abs(p2-y)/y)*100
    # Form 3: log-linear
    yl = np.log(np.maximum(y, 1)); Xl = np.column_stack([np.log(np.maximum(Xr, 0.01)), xn, xs, xp])
    p3l = np.zeros(n)
    for i in range(n):
        mk = np.ones(n, dtype=bool); mk[i] = False
        p3l[i] = np.exp(max(LinearRegression().fit(Xl[mk], yl[mk]).predict(Xl[i:i+1])[0], 0))
    m3 = np.mean(np.abs(p3l-y)/y)*100
    # AIC
    def aic(yy, pp, k): return len(yy)*np.log(np.sum((yy-pp)**2)/len(yy))+2*k
    a1=aic(y,p1,4); a2=aic(y,p2,7); a3=aic(y,p3l,7)
    return dict(multiplicative=m1, additive=m2, log_linear=m3,
                aic_mult=a1, aic_add=a2, aic_log=a3,
                delta_aic_loglin=a1-a3, delta_aic_add=a1-a2)

# ── 12  PARADOX SIMULATION ──────────────────────────────────────────────
def paradox():
    F,L,Psi,Rh,Ei = 10,1500,3.0,45,60; mu=2.0
    ai,d,rv,eta,Ph = 0.35,0.42,0.95,15,2.8
    Lg = ai*L/(1-d); Lgf = Lg/F
    hpeo = Ph*mu*H_PE
    tvrc = rv*Psi*Lgf*T_VL + (eta/F)*T_INV + N_VC*T_FB
    E_ai = F*(hpeo+tvrc) + L*(1-ai)/Rh + Ei
    E_man = L/Rh + Ei
    return dict(E_with_ai=E_ai, E_manual=E_man,
                pct_increase=(E_ai-E_man)/E_man*100, penalty=E_ai-E_man)

# ── 13  PROSPECTIVE ─────────────────────────────────────────────────────
def prospective(df_r, df_p):
    X, y = hvf_X3(df_r), df_r["actual_hours"].values
    reg = LinearRegression().fit(X, y)
    cp = df_p[df_p["completed"]==1].copy()
    Xp = hvf_X3(cp); hp = np.maximum(reg.predict(Xp), 0)
    ya = cp["actual_hours"].values; ye = cp["expert_estimate"].values
    ah = np.abs(hp-ya)/ya*100; ae = np.abs(ye-ya)/ya*100
    return dict(ids=cp["case_id"].tolist(), actuals=ya.tolist(),
                hvf=hp.tolist(), experts=ye.tolist(),
                ape_hvf=ah.tolist(), ape_exp=ae.tolist(),
                mean_hvf=np.mean(ah), mean_exp=np.mean(ae))

# ── 14  STRATIFIED ──────────────────────────────────────────────────────
def stratified(y, p):
    ape = np.abs(p-y)/y; ae = np.abs(p-y); out = []
    for nm, lo, hi in [("Small (<100h)",0,100),("Medium (100-300h)",100,300),("Large (>300h)",300,9999)]:
        m = (y>=lo)&(y<hi)
        if m.sum()==0: continue
        out.append(dict(name=nm, n=int(m.sum()), MAPE=np.mean(ape[m])*100,
                        MAE=np.mean(ae[m]), Pred025=np.mean(ape[m]<=0.25)))
    return out

# ── 15  LASSO FEATURE ANALYSIS ──────────────────────────────────────────
def lasso_feat(df):
    X = _ml_features(df); y = df["actual_hours"].values; n = len(y)
    cols = ["F","L_total","alpha_IA","delta","kappa","rho_v","Phi_avg","Psi",
            "eta","R_hum","E_infra","xi_nov","xi_skill","xi_par","mu_it",
            "gen_ai_exp","tau_mu","phi_ctx","rho_thr","team_size","risk_level",
            "n_HI","L_gen"]
    mrd = {cols.index(c) for c in ["tau_mu","phi_ctx","rho_thr"]}
    sc = StandardScaler(); sels = []; mrd_c = 0
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        Xs = sc.fit_transform(X[m])
        r = Lasso(alpha=1.0, max_iter=10000, random_state=SEED).fit(Xs, y[m])
        nz = np.where(np.abs(r.coef_)>1e-8)[0]; sels.append(len(nz))
        if any(j in mrd for j in nz): mrd_c += 1
    return dict(mean=np.mean(sels), sd=np.std(sels), mrd_pct=mrd_c/n*100)

# ── 16  FIGURES ──────────────────────────────────────────────────────────
def fig_sobol(sr):
    labels = [r"$\delta$ Discard", r"$\rho_v$ Valid.",
              r"$\alpha_{IA}$ AI rate", r"$\Phi$ Prompt", r"$\eta$ Halluc."]
    S1, ci = sr["S1"], sr["S1_conf"]
    cols = ["#d62728","#ff7f0e","#1f77b4","#2ca02c","#9467bd"]
    fig, ax = plt.subplots(figsize=(6,3.5))
    ax.bar(range(5), S1, color=cols, alpha=.8, yerr=ci, capsize=4,
           edgecolor="k", linewidth=.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("First-order Sobol index ($S_1$)", fontsize=10)
    ax.set_ylim(0, max(S1)*1.4)
    for i,(v,c) in enumerate(zip(S1,ci)):
        ax.text(i, v+c+.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    for ext in ("pdf","png"):
        plt.savefig(os.path.join(ODIR, f"fig_sobol.{ext}"), dpi=300)
    plt.close()

# ── 17  MAIN ─────────────────────────────────────────────────────────────
def main():
    W = 72
    def banner(t): print("\n"+"="*W); print(f"  {t}"); print("="*W)

    print("="*W)
    print("  REPRODUCIBILITY — Effort-Estimation Framework (GenAI)")
    print("="*W)

    # --- data ---
    print("\n[1] Loading data ...")
    df = load_retro()
    y = df["actual_hours"].values
    print(f"    N = {len(df)},  hours range [{y.min()}, {y.max()}]")

    # --- HVF ---
    print("\n[2] HVF model (LOOCV, p=3) ...")
    hvf_p = hvf_loocv(df)
    hvf_fp, hvf_reg = hvf_full(df)
    mh  = metrics(y, hvf_p,  "HVF (LOOCV)")
    mhf = metrics(y, hvf_fp, "HVF (full)")
    print(f"    LOOCV  MAPE = {mh['MAPE']:.1f}%   Pred(0.25) = {mh['Pred025']:.2f}")
    print(f"    Full-fit R² = {mhf['R2']:.2f}   adj R² = {mhf['AdjR2']:.2f}")

    # --- baselines ---
    print("\n[3] Baselines ...")
    ep = df["expert_estimate"].values
    me = metrics(y, ep, "Expert")
    print(f"    Expert   MAPE = {me['MAPE']:.1f}%")

    m_ai_g = fit_m_ai(df)
    cp = cocomo_loocv(df)
    mc = metrics(y, cp, "COCOMO II*")
    print(f"    COCOMO*  MAPE = {mc['MAPE']:.1f}%  (m_AI={m_ai_g:.2f})")

    sp = simple_loocv(df)
    ms = metrics(y, sp, "Simple")
    print(f"    Simple   MAPE = {ms['MAPE']:.1f}%")

    print("\n[4] ML baselines (LOOCV) ...")
    rp = ml_loocv(df, Ridge, alpha=1.0)
    lp = ml_loocv(df, Lasso, alpha=1.0, max_iter=10000, random_state=SEED)
    enp = ml_loocv(df, ElasticNet, alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=SEED)
    mr = metrics(y, rp, "Ridge"); ml = metrics(y, lp, "Lasso"); men = metrics(y, enp, "ElasticNet")
    print(f"    Ridge    MAPE = {mr['MAPE']:.1f}%")
    print(f"    Lasso    MAPE = {ml['MAPE']:.1f}%")
    print(f"    ENet     MAPE = {men['MAPE']:.1f}%")
    lf = lasso_feat(df)
    print(f"    Lasso features/fold = {lf['mean']:.1f} (SD {lf['sd']:.1f}), MRD retained {lf['mrd_pct']:.0f}%")

    # ── TABLES ───────────────────────────────────────────────────────────
    banner("TABLE: Summary accuracy (LOOCV)")
    all_m = [mh, me, mc, ms]
    hdr = f"{'Metric':<12}{'HVF':>8}{'Expert':>8}{'COC.II*':>8}{'Simple':>8}"
    print(hdr); print("-"*len(hdr))
    for k in ["MAPE","MdAPE","sMAPE","MAE","MdAE","RMSE","MASE","Pred025"]:
        def fmt(v, k=k):
            if k in ("MAPE","MdAPE","sMAPE"): return f"{v:.1f}%"
            if k in ("MAE","MdAE","RMSE"):    return f"{v:.1f}h"
            return f"{v:.2f}"
        vals = [fmt(m[k]) for m in all_m]
        lbl = "Pred(0.25)" if k=="Pred025" else k
        print(f"{lbl:<12}" + "".join(f"{v:>8}" for v in vals))
    print(f"{'R² (full)':<12}{mhf['R2']:>8.2f}{me['R2']:>8.2f}{mc['R2']:>8.2f}{ms['R2']:>8.2f}")
    print(f"{'Adj.R²':<12}{mhf['AdjR2']:>8.2f}{'---':>8}{'---':>8}{'---':>8}")
    print(f"\n  Mean signed error:  Expert {me['MeanSE']:+.1f}%  COCOMO {mc['MeanSE']:+.1f}%  HVF {mh['MeanSE']:+.1f}%")

    banner("TABLE: ML baselines (LOOCV)")
    print(f"{'Metric':<12}{'HVF':>8}{'Ridge':>8}{'Lasso':>8}{'ENet':>8}")
    for k,u in [("MAPE","%"),("MAE","h")]:
        print(f"{k:<12}{mh[k]:>7.1f}{u}{mr[k]:>7.1f}{u}{ml[k]:>7.1f}{u}{men[k]:>7.1f}{u}")
    print(f"{'Pred(0.25)':<12}{mh['Pred025']:>8.2f}{mr['Pred025']:>8.2f}{ml['Pred025']:>8.2f}{men['Pred025']:>8.2f}")

    # ── WILCOXON ─────────────────────────────────────────────────────────
    banner("Wilcoxon signed-rank tests")
    ah, ae_, ac = mh["APE"], me["APE"], mc["APE"]
    W1,p1 = wilcox(ah,ae_); W2,p2 = wilcox(ah,ac); W3,p3 = wilcox(ae_,ac)
    d1=cliff(ae_,ah); d2=cliff(ac,ah); d3=cliff(ac,ae_)
    pa = holm([p1,p2,p3])
    print(f"  HVF vs Expert:  W={W1:.0f} p={p1:.4f} (adj={pa[0]:.4f}) d={d1:.2f}")
    print(f"  HVF vs COCOMO:  W={W2:.0f} p={p2:.4f} (adj={pa[1]:.4f}) d={d2:.2f}")
    print(f"  Exp vs COCOMO:  W={W3:.0f} p={p3:.4f} (adj={pa[2]:.4f}) d={d3:.2f}")
    ar_, al_, aen_ = mr["APE"], ml["APE"], men["APE"]
    Wr,pr = wilcox(ah,ar_); Wl,pl = wilcox(ah,al_); We,pe = wilcox(ah,aen_)
    dr=cliff(ar_,ah); dl=cliff(al_,ah); de_=cliff(aen_,ah)
    print(f"\n  HVF vs Ridge:   W={Wr:.0f} p={pr:.4f} d={dr:.2f}")
    print(f"  HVF vs Lasso:   W={Wl:.0f} p={pl:.4f} d={dl:.2f}")
    print(f"  HVF vs ENet:    W={We:.0f} p={pe:.4f} d={de_:.2f}")

    # ── BOOTSTRAP CIs ────────────────────────────────────────────────────
    banner("Bootstrap 95% CIs for MAPE (B=10,000)")
    ci_h = boot_mape(y,hvf_p); ci_e = boot_mape(y,ep); ci_c = boot_mape(y,cp)
    print(f"  HVF:    [{ci_h[0]:.1f}%, {ci_h[1]:.1f}%]")
    print(f"  Expert: [{ci_e[0]:.1f}%, {ci_e[1]:.1f}%]")
    print(f"  COCOMO: [{ci_c[0]:.1f}%, {ci_c[1]:.1f}%]")
    print(f"  CIs overlap HVF-Expert: {'NO' if ci_h[1]<ci_e[0] else 'YES'}")

    # ── STRATIFIED ───────────────────────────────────────────────────────
    banner("Stratified accuracy by project size")
    for s in stratified(y, hvf_p):
        print(f"  {s['name']:<20} n={s['n']:>2}  MAPE={s['MAPE']:.1f}%  MAE={s['MAE']:.1f}h  Pred={s['Pred025']:.2f}")

    # ── REPEATED K-FOLD ──────────────────────────────────────────────────
    banner("Repeated 5-fold CV (20 reps)")
    rk = rep_kfold(df)
    print(f"  Mean MAPE: {rk['mean_mape']:.1f}% (SD {rk['sd_mape']:.1f}%)")
    print(f"  95th pct:  {rk['p95_mape']:.1f}%")
    print(f"  Mean Pred(0.25): {rk['mean_pred']:.2f}")

    # ── OUTLIER SENSITIVITY ──────────────────────────────────────────────
    sm = y >= 70
    if sm.sum() < len(y):
        mn = metrics(y[sm], hvf_p[sm], "no-small", P_FULL)
        print(f"\n  Outlier sensitivity (drop <70h): MAPE={mn['MAPE']:.1f}% Pred={mn['Pred025']:.2f}")

    # ── PCA ──────────────────────────────────────────────────────────────
    banner("Bootstrapped PCA (B=10,000)")
    pc = boot_pca(df)
    print(f"  Full-sample variance: {pc['var_full']:.1f}%")
    print(f"  4-comp recovery: {pc['recovery_pct']:.1f}%")
    print(f"  Mean variance: {pc['mean_var']:.1f}% (SD {pc['sd_var']:.1f}%)")
    print(f"  Mean loading CI width: {pc['mean_ci_width']:.2f}")

    # ── SOBOL ────────────────────────────────────────────────────────────
    banner("Sobol sensitivity (N=10,000)")
    sr = sobol_analysis()
    print(f"  Evaluations: {sr['n_eval']:,}")
    for nm, s1, ci in zip(sr["names"], sr["S1"], sr["S1_conf"]):
        print(f"    {nm:<12} S1={s1:.2f}  95%CI=[{s1-ci:.2f},{s1+ci:.2f}]")

    # ── EL-HI ────────────────────────────────────────────────────────────
    banner("EL-HI incremental validation")
    eh = elhi_val(df)
    print(f"  Full HVF:     MAPE={eh['full_mape']:.1f}% Pred={eh['full_pred']:.2f} R²={eh['full_r2']:.2f}")
    print(f"  LOC/h variant: MAPE={eh['loch_mape']:.1f}% Pred={eh['loch_pred']:.2f} R²={eh['loch_r2']:.2f}")
    print(f"  delta-R² = {eh['delta_r2']:.3f},  partial F = {eh['f_stat']:.2f}, p = {eh['f_p']:.4f}")

    # ── ABLATION ─────────────────────────────────────────────────────────
    banner("Ablation study (LOOCV)")
    ab = ablation(df)
    for nm, v in ab.items():
        print(f"  {nm:<6} MAPE={v['MAPE']:.1f}%  Pred(0.25)={v['Pred025']:.2f}")

    # ── ADJ FORM ─────────────────────────────────────────────────────────
    banner("Adjustment-factor form comparison (LOOCV)")
    af = adj_form(df)
    print(f"  Multiplicative: {af['multiplicative']:.1f}%")
    print(f"  Log-linear:     {af['log_linear']:.1f}%")
    print(f"  Additive:       {af['additive']:.1f}%")
    print(f"  dAIC (mult-loglin):  {af['delta_aic_loglin']:.1f}")
    print(f"  dAIC (mult-additive): {af['delta_aic_add']:.1f}")

    # ── PARADOX ──────────────────────────────────────────────────────────
    banner("Productivity-paradox simulation")
    pr = paradox()
    print(f"  AI-assisted: {pr['E_with_ai']:.0f}h    Manual-only: {pr['E_manual']:.0f}h")
    print(f"  Increase: +{pr['pct_increase']:.0f}% (+{pr['penalty']:.0f}h)")

    # ── PROSPECTIVE ──────────────────────────────────────────────────────
    banner("Prospective validation (3/5 completed)")
    try:
        dp = load_prosp()
        pv = prospective(df, dp)
        for cid,act,h,e,ah_,ae_ in zip(pv["ids"],pv["actuals"],pv["hvf"],
                                        pv["experts"],pv["ape_hvf"],pv["ape_exp"]):
            print(f"  Case {cid}: actual={act:.0f}h  HVF={h:.0f}h (APE={ah_:.1f}%)  Expert={e:.0f}h (APE={ae_:.1f}%)")
        print(f"  Mean APE — HVF: {pv['mean_hvf']:.1f}%   Expert: {pv['mean_exp']:.1f}%")
    except FileNotFoundError:
        print("  [SKIP] prospective data not found")

    # ── PER-PROJECT TABLE ────────────────────────────────────────────────
    banner("Per-project results")
    hdr = f"{'ID':<5}{'Domain':<22}{'R':>2}{'Actual':>7}{'HVF':>7}{'Expert':>7}{'COC*':>7}{'APE_H':>7}{'APE_E':>7}"
    print(hdr); print("-"*len(hdr))
    rm = {1:"L", 2:"M", 3:"H"}
    for i in range(len(df)):
        r = df.iloc[i]; ah_ = abs(hvf_p[i]-y[i])/y[i]*100; ae_ = abs(ep[i]-y[i])/y[i]*100
        print(f"{r['project_id']:<5}{r['domain']:<22}{rm[r['risk_level']]:>2}{y[i]:>7.0f}"
              f"{hvf_p[i]:>7.0f}{ep[i]:>7.0f}{cp[i]:>7.0f}{ah_:>6.1f}%{ae_:>6.1f}%")
    print(f"{'':<44}MAPE:{mh['MAPE']:>6.1f}%{me['MAPE']:>6.1f}%")

    # ── FIGURES ──────────────────────────────────────────────────────────
    print("\n[*] Generating figures ...")
    fig_sobol(sr)
    print("    Sobol figure -> output/fig_sobol.pdf")

    # ── JSON DUMP ────────────────────────────────────────────────────────
    def f(x):
        if isinstance(x, (np.floating, float)): return float(x)
        if isinstance(x, (np.integer, int)): return int(x)
        return None

    dump = {
        "summary": {m["label"]: {k: f(v) for k,v in m.items() if k not in ("APE","label")} for m in all_m},
        "hvf_full": {"R2": f(mhf["R2"]), "AdjR2": f(mhf["AdjR2"]),
                     "coefs": hvf_reg.coef_.tolist(), "intercept": float(hvf_reg.intercept_)},
        "ml": {m["label"]: {k: f(v) for k,v in m.items() if k not in ("APE","label")} for m in [mr,ml,men]},
        "wilcoxon": {"hvf_expert": {"W":f(W1),"p":f(p1),"p_adj":f(pa[0]),"d":f(d1)},
                     "hvf_cocomo": {"W":f(W2),"p":f(p2),"p_adj":f(pa[1]),"d":f(d2)},
                     "exp_cocomo": {"W":f(W3),"p":f(p3),"p_adj":f(pa[2]),"d":f(d3)}},
        "bootstrap_ci": {"hvf":list(ci_h), "expert":list(ci_e), "cocomo":list(ci_c)},
        "repeated_kfold": rk,
        "pca": pc,
        "sobol": {"S1":{n:f(s) for n,s in zip(sr["names"],sr["S1"])},
                  "S1_conf":{n:f(c) for n,c in zip(sr["names"],sr["S1_conf"])}},
        "elhi": {k:f(v) for k,v in eh.items()},
        "ablation": {k:{kk:f(vv) for kk,vv in v.items()} for k,v in ab.items()},
        "adj_form": {k:f(v) for k,v in af.items()},
        "paradox": {k:f(v) for k,v in pr.items()},
        "cocomo_m_ai": f(m_ai_g),
        "lasso_features": lf,
    }
    with open(os.path.join(ODIR, "all_results.json"), "w") as fp_:
        json.dump(dump, fp_, indent=2)
    print(f"    Full results -> output/all_results.json")

    print("\n" + "="*W)
    print("  REPRODUCTION COMPLETE")
    print("="*W)
    return dump

if __name__ == "__main__":
    main()
