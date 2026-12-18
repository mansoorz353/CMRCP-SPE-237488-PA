"""Model comparison for SPE-237488-PA, Table 2 and Fig. S-12.
Run python final_full_analysis_rev2.py with pipeline_rev2.py in the same folder.
The two scripts share digitised inputs through stage0_load_data().
The comparison reports in-sample and leave-one-out errors for four models.
The pore-network analysis uses the Zheng model for its physical interpretation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_rev2 import stage0_load_data, PSI_PER_MPA   # REV1: single shared dataset
coated, uncoated = stage0_load_data()
OUT = "pipeline_rev1_out"; os.makedirs(OUT, exist_ok=True)

# ---------------- models ----------------
def m_powerlaw(s, s0, C0, n):
    s = np.atleast_1d(s); return C0 * (s / s0) ** (-n)

def m_expdecay(s, s0, C0, k):
    s = np.atleast_1d(s); return C0 * np.exp(-k * (s - s0))

def m_zheng(s, s0, C0, cp0, alpha):
    s = np.atleast_1d(np.asarray(s, dtype=float)); ds = s - s0
    with np.errstate(divide="ignore", invalid="ignore"):
        cp = np.where(np.abs(alpha * ds) > 1e-8, cp0 * (1 - np.exp(-alpha * ds)) / (alpha * ds), cp0)
    return C0 * np.exp(-3.0 * cp * ds)

def m_barree(s, s0, C0, f_min, STrans, Exp, Sharp):
    s = np.atleast_1d(np.asarray(s, dtype=float)); Cmin = f_min * C0
    return Cmin + (C0 - Cmin) / (1.0 + (s / STrans) ** Exp) ** Sharp

MODELS = {
    "power_law":  dict(fn=m_powerlaw, x0s=[[1.0],[2.0]]),
    "exp_decay":  dict(fn=m_expdecay, x0s=[[0.03],[0.06]]),
    "zheng_2018": dict(fn=m_zheng, x0s=[[0.02,0.02],[0.03,-0.01]]),
    "barree_2017":dict(fn=m_barree, x0s=[[0.05,30,1.5,1.5]]),
}

def fit_model(name, s_fit, C_fit, s0v, C0v):
    spec = MODELS[name]; fn = spec["fn"]
    def loss(p):
        try: pred = fn(s_fit, s0v, C0v, *p)
        except Exception: return 1e6
        if np.any(~np.isfinite(pred)) or np.any(pred <= 0): return 1e6
        return np.sum((np.log(pred) - np.log(C_fit)) ** 2)
    best = None
    for x0 in spec["x0s"]:
        r = minimize(loss, x0=x0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=8000))
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun

def run_comparison(df, label):
    s0 = df.stress_MPa.iloc[0]; C0 = df.conductivity_mDft.iloc[0]
    targets = df.iloc[1:].reset_index(drop=True)
    print(f"\n{'='*70}\n{label}: anchor={df.stress_psi.iloc[0]} psi (C0={C0}), {len(targets)} test points\n{'='*70}")
    results = {}
    for name in MODELS:
        params, _ = fit_model(name, targets.stress_MPa.values, targets.conductivity_mDft.values, s0, C0)
        pred = MODELS[name]["fn"](targets.stress_MPa.values, s0, C0, *params)
        insample_err = np.mean(np.abs(100*(pred-targets.conductivity_mDft.values)/targets.conductivity_mDft.values))

        idxs = targets.index.tolist()
        fold_errs = []
        for held in idxs:
            train_idx = [i for i in idxs if i != held]
            s_train = targets.loc[train_idx, "stress_MPa"].values
            C_train = targets.loc[train_idx, "conductivity_mDft"].values
            p, _ = fit_model(name, s_train, C_train, s0, C0)
            s_test = targets.loc[held, "stress_MPa"]; C_test = targets.loc[held, "conductivity_mDft"]
            pred_test = MODELS[name]["fn"](np.array([s_test]), s0, C0, *p)[0]
            fold_errs.append(abs(100*(pred_test-C_test)/C_test))
        loocv_err = np.mean(fold_errs)
        results[name] = dict(params=params, n_params=len(params), insample=insample_err, loocv=loocv_err, s0=s0, C0=C0)
        print(f"  {name:12s} n={len(params)}  in-sample={insample_err:6.2f}%   LOOCV={loocv_err:6.2f}%   params={np.round(params,5)}")
    return results

res_coated = run_comparison(coated, "COATED (CMRCP, digitized Fig. 9)")
res_uncoated = run_comparison(uncoated, "UNCOATED (coconut shell, digitized Fig. 10)")

summary_rows = []
for label, res in [("coated", res_coated), ("uncoated", res_uncoated)]:
    for name, r in res.items():
        summary_rows.append(dict(material=label, model=name, n_params=r["n_params"],
                                  in_sample_pct_error=r["insample"], loocv_pct_error=r["loocv"]))
summary = pd.DataFrame(summary_rows).sort_values(["material","loocv_pct_error"])
print("\n\n=== FULL SUMMARY (sorted by LOOCV within each material) ===")
print(summary.round(2).to_string(index=False))
summary.to_csv(f"{OUT}/final_summary_both_materials.csv", index=False)

# pick overall best model = lowest average LOOCV across both materials
avg_loocv = summary.groupby("model")["loocv_pct_error"].mean().sort_values()
print("\n=== AVERAGE LOOCV ACROSS BOTH MATERIALS (overall best model) ===")
print(avg_loocv.round(2))
best_model = avg_loocv.index[0]
print(f"\n--> Overall best-generalizing model: {best_model}")

# Also report Zheng model specifically for the mechanistic coated-vs-uncoated check
print("\n=== ZHENG 2018 MODEL: coated vs uncoated parameter comparison ===")
zc = res_coated["zheng_2018"]["params"]; zu = res_uncoated["zheng_2018"]["params"]
print(f"Coated:   cp0={zc[0]:.5f}, alpha={zc[1]:+.5f}")
print(f"Uncoated: cp0={zu[0]:.5f}, alpha={zu[1]:+.5f}")
print(f"alpha(coated) {'>' if zc[1]>zu[1] else '<'} alpha(uncoated)  -- expect coated > uncoated (more crush-resistant)")

print(f"\n=== {best_model.upper()}: coated vs uncoated parameter comparison ===")
bc = res_coated[best_model]["params"]; bu = res_uncoated[best_model]["params"]
print(f"Coated params:   {np.round(bc,5)}")
print(f"Uncoated params: {np.round(bu,5)}")

# ------------- plot -------------
fig, axes = plt.subplots(1, 2, figsize=(14,6))

s_fine_c = np.linspace(500, 8000, 200); s_fine_c_MPa = s_fine_c/PSI_PER_MPA
s_fine_u = np.linspace(500, 6000, 200); s_fine_u_MPa = s_fine_u/PSI_PER_MPA

ax = axes[0]
for name, color in zip(MODELS, ["#e67e22","#8e44ad","#1f5fa8","#27ae60"]):
    p = res_coated[name]["params"]; s0=res_coated[name]["s0"]; C0=res_coated[name]["C0"]
    pred = MODELS[name]["fn"](s_fine_c_MPa, s0, C0, *p)
    lw = 3 if name==best_model else 1.3
    ax.plot(s_fine_c, pred, color=color, lw=lw, label=f"{name} (LOOCV={res_coated[name]['loocv']:.0f}%)")
ax.scatter(coated.stress_psi, coated.conductivity_mDft, color="black", zorder=5, s=60, label="Published CMRCP conductivity data")
ax.set_yscale("log"); ax.set_xlabel("Closure stress (psi)"); ax.set_ylabel("Fracture conductivity (mD*ft)")
ax.set_title("COATED (CMRCP)"); ax.legend(fontsize=8); ax.grid(True,which="both",ls=":",alpha=0.5)

ax = axes[1]
for name, color in zip(MODELS, ["#e67e22","#8e44ad","#1f5fa8","#27ae60"]):
    p = res_uncoated[name]["params"]; s0=res_uncoated[name]["s0"]; C0=res_uncoated[name]["C0"]
    pred = MODELS[name]["fn"](s_fine_u_MPa, s0, C0, *p)
    lw = 3 if name==best_model else 1.3
    ax.plot(s_fine_u, pred, color=color, lw=lw, label=f"{name} (LOOCV={res_uncoated[name]['loocv']:.0f}%)")
ax.scatter(uncoated.stress_psi, uncoated.conductivity_mDft, color="black", zorder=5, s=60, label="Published coconut shell conductivity data")
ax.set_yscale("log"); ax.set_xlabel("Closure stress (psi)"); ax.set_ylabel("Fracture conductivity (mD*ft)")
ax.set_title("UNCOATED (coconut shell)"); ax.legend(fontsize=8); ax.grid(True,which="both",ls=":",alpha=0.5)

fig.suptitle(f"Model comparison against published conductivity data (bold = overall winner: {best_model})")
fig.tight_layout()
fig.savefig(f"{OUT}/final_full_comparison_corrected.png", dpi=200)
print("\nsaved plot")

