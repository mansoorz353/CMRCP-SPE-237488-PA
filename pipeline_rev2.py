"""Pore-network conductivity analysis for SPE-237488-PA.
Run python pipeline_rev2.py. Outputs are written to pipeline_rev1_out.
Stages 0 to 5 fit a stress response, infer porosity, construct particle packs,
solve pore-network flow and compare ratios against a fitted conductivity curve.
Stages 6 and 7 vary areal concentration and closure stress.
Stage 5b aggregates seven packings for the Fig. 4a data. The summary PNG
shows a single packing in panel a. Use stage5b_stress_ensemble.csv for
the mean and sample standard deviation. Stage 8 checks inertial effects.
Stage 9 estimates equivalent throat narrowing without identifying its cause."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, brentq
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import time
import os

OUTDIR="pipeline_rev1_out"
os.makedirs(OUTDIR, exist_ok=True)

PSI_PER_MPA = 145.037738
FT_PER_M = 3.28084
DARCY_PER_M2 = 1.0 / 9.869233e-13
LBFT3_PER_KGM3 = 0.062428

# ----------------------------------------------------------------
# STAGE 0: digitized data
# ----------------------------------------------------------------
def stage0_load_data():
    coated = pd.DataFrame({
        "stress_psi": [500, 1000, 2000, 4000, 6000, 8000],
        "conductivity_mDft": [12650, 12250, 7350, 3350, 1850, 600],  # digitized Fig. 9, cross-checked vs Table 3 (1881 at 6000 psi, digitized value is 1.65% lower)
    })
    coated["stress_MPa"] = coated.stress_psi / PSI_PER_MPA

    uncoated = pd.DataFrame({
        "stress_psi": [500, 1000, 2000, 3000, 4000, 5000, 6000],
        "conductivity_mDft": [7400, 6500, 6100, 4900, 2500, 1700, 1000],  # digitized Fig. 10, cross-checked vs text (7382/2546/1020, <2% match)
    })
    uncoated["stress_MPa"] = uncoated.stress_psi / PSI_PER_MPA
    return coated, uncoated


# ----------------------------------------------------------------
# STAGE 1: Zheng et al. (2018) model fit
# ----------------------------------------------------------------
def m_zheng(s, s0, C0, cp0, alpha):
    s = np.atleast_1d(np.asarray(s, dtype=float)); ds = s - s0
    with np.errstate(divide="ignore", invalid="ignore"):
        cp = np.where(np.abs(alpha * ds) > 1e-8, cp0 * (1 - np.exp(-alpha * ds)) / (alpha * ds), cp0)
    return C0 * np.exp(-3.0 * cp * ds)


def stage1_fit_zheng(df):
    s0 = df.stress_MPa.iloc[0]; C0 = df.conductivity_mDft.iloc[0]
    tgt = df.iloc[1:]
    def loss(p):
        cp0, alpha = p
        if cp0 <= 0: return 1e6
        pred = m_zheng(tgt.stress_MPa.values, s0, C0, cp0, alpha)
        return np.sum((np.log(pred) - np.log(tgt.conductivity_mDft.values)) ** 2)
    best = None
    for x0 in [[0.02,0.02],[0.03,-0.01],[0.015,-0.01],[0.01,-0.03]]:
        r = minimize(loss, x0=x0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=8000))
        if best is None or r.fun < best.fun: best = r
    cp0_fit, alpha_fit = best.x
    return dict(s0=s0, C0=C0, cp0=cp0_fit, alpha=alpha_fit)


def cond_ratio_from_fit(fit, stress_psi):
    s_MPa = np.atleast_1d(stress_psi) / PSI_PER_MPA
    return m_zheng(s_MPa, fit["s0"], fit["C0"], fit["cp0"], fit["alpha"]) / fit["C0"]


# ----------------------------------------------------------------
# STAGE 2: Kozeny-Carman inversion -> target porosity vs stress
# ----------------------------------------------------------------
PHI0 = 0.38  # reference (unstressed) porosity, near random-close-packing for rounded grains

def kc(phi): return phi**3 / (1 - phi)**2

def stage2_target_porosity(fit, stress_psi_list):
    kc0 = kc(PHI0)
    out = {}
    for s in stress_psi_list:
        ratio = float(cond_ratio_from_fit(fit, s)[0])
        f = lambda phi: kc(phi)/kc0 - ratio
        try:
            out[s] = brentq(f, 0.05, PHI0)
        except ValueError:
            out[s] = 0.05
    return out


# ----------------------------------------------------------------
# STAGE 3+4: packing generation + pore-network flow solve
# ----------------------------------------------------------------
def generate_packing(target_solid_fraction, nx=6, ny=6, nz=6, jitter_frac=0.06, r=0.5, seed=42):
    rng = np.random.default_rng(seed)
    a = (16*np.pi*r**3/(3*target_solid_fraction))**(1/3)
    basis = np.array([[0,0,0],[0.5,0.5,0],[0.5,0,0.5],[0,0.5,0.5]])
    pts = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for b in basis:
                    pts.append((np.array([i,j,k])+b)*a)
    pts = np.array(pts)
    pts += rng.normal(scale=jitter_frac*a, size=pts.shape)
    d_min = 2*r
    for _ in range(60):
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=d_min, output_type='ndarray')
        if len(pairs) == 0: break
        moved = 0
        for p, q in pairs:
            diff = pts[p]-pts[q]; dist = np.linalg.norm(diff)
            if dist < d_min and dist > 1e-9:
                push = (d_min-dist)/2 * diff/dist
                pts[p] += push*0.5; pts[q] -= push*0.5; moved += 1
        if moved == 0: break
    box = np.array([nx*a, ny*a, nz*a])
    return pts, a, box, r


def throat_radius(p1, p2, p3, r):
    a = np.linalg.norm(p2-p3); b = np.linalg.norm(p1-p3); c = np.linalg.norm(p1-p2)
    s = (a+b+c)/2
    area = max(s*(s-a)*(s-b)*(s-c), 0)**0.5
    if s <= 1e-9: return 0.0
    incircle_r = area/s
    rt = incircle_r - r*0.5
    return max(rt, 0.02*r)


def build_and_solve(pts, box, r, mu=1e-3, dP=1.0, throat_scale=1.0, return_throats=False):
    # REV1: throat_scale uniformly scales every throat radius (diagnostic use in Stage 10; default 1.0 = original behaviour).
    # REV1: return_throats=True additionally returns per-throat radius and flow (used by the Stage 8 Reynolds-number check).
    tri = Delaunay(pts)
    simplices = tri.simplices
    centroids = pts[simplices].mean(axis=1)
    n_pores = len(simplices)
    neighbors = tri.neighbors
    rows=[]; cols=[]; conds=[]; throat_records=[]
    for i in range(n_pores):
        for f in range(4):
            j = neighbors[i,f]
            if j <= i: continue
            face_verts = np.delete(simplices[i], f)
            p1,p2,p3 = pts[face_verts]
            rt = throat_radius(p1,p2,p3,r)*throat_scale
            L = np.linalg.norm(centroids[i]-centroids[j]); L = max(L,0.3)
            g = np.pi*rt**4/(8*mu*L)
            rows.append(i); cols.append(j); conds.append(g)
            throat_records.append((i,j,rt,L,g))
    xs = centroids[:,0]; x_lo,x_hi = xs.min(), xs.max(); margin = 0.05*(x_hi-x_lo)
    inlet = set(np.where(xs<=x_lo+margin)[0].tolist())
    outlet = set(np.where(xs>=x_hi-margin)[0].tolist())
    G = lil_matrix((n_pores, n_pores))
    for i,j,g in zip(rows,cols,conds):
        G[i,i]+=g; G[j,j]+=g; G[i,j]-=g; G[j,i]-=g
    P = np.zeros(n_pores); fixed = np.zeros(n_pores, dtype=bool)
    inlet_idx = np.array(sorted(inlet)); outlet_idx = np.array(sorted(outlet))
    P[inlet_idx]=dP; fixed[inlet_idx]=True
    P[outlet_idx]=0.0; fixed[outlet_idx]=True
    free = ~fixed
    G_csr = csr_matrix(G)
    b = -G_csr[:,fixed].dot(P[fixed])
    A = G_csr[free][:,free]; b_free = b[free]
    P_free = spsolve(A, b_free)
    P_full = P.copy(); P_full[free]=P_free
    Q=0.0
    for i,j,rt,L,g in throat_records:
        if i in inlet and j not in inlet:
            Q += g*(P_full[i]-P_full[j])
        elif j in inlet and i not in inlet:
            Q += g*(P_full[j]-P_full[i])
    Q = abs(Q)
    Lx = x_hi-x_lo; A_cross = box[1]*box[2]
    k_eff = Q*mu*Lx/(A_cross*dP) if A_cross>0 else np.nan
    out = dict(n_pores=n_pores, n_throats=len(throat_records), k_eff=k_eff)
    if return_throats:  # REV1
        out['throat_r'] = np.array([t[2] for t in throat_records])
        out['throat_q'] = np.array([abs(t[4]*(P_full[t[0]]-P_full[t[1]])) for t in throat_records])
        out['Lx'] = Lx; out['A_cross'] = A_cross; out['Q'] = Q
    return out


# ----------------------------------------------------------------
# STAGE 5: stress-only PNM validation
# ----------------------------------------------------------------
def stage5_stress_validation(fit, stress_list, nxy=6, nz=6):
    target_phi = stage2_target_porosity(fit, stress_list)
    rows=[]
    for s in stress_list:
        phi = target_phi[s]
        pts,a,box,r = generate_packing(1-phi, nx=nxy, ny=nxy, nz=nz, seed=42)
        res = build_and_solve(pts, box, r)
        rows.append(dict(stress_psi=s, phi=phi, k_eff_sim=res['k_eff'], n_pores=res['n_pores'], n_throats=res['n_throats']))
    df = pd.DataFrame(rows)
    df["k_eff_ratio_sim"] = df.k_eff_sim/df.k_eff_sim.iloc[0]
    df["conductivity_ratio_real"] = [float(cond_ratio_from_fit(fit,s)[0]) for s in stress_list]
    return df


# ----------------------------------------------------------------
# STAGE 6: concentration extension (mass-balance layer count)
# ----------------------------------------------------------------
SG_PARTICLE = 1.42                      # CMRCP apparent specific gravity (2018 paper, Table 2)
RHO_PARTICLE_LBFT3 = SG_PARTICLE * 62.428
D_P_MM = 0.89
D_P_FT = D_P_MM / 304.8

def layers_for_concentration(C_lbft2, phi_ref=PHI0):
    """Mass-balance: C = n_layers * d_p * (1-phi_ref) * rho_particle"""
    n = C_lbft2 / (RHO_PARTICLE_LBFT3 * (1-phi_ref) * D_P_FT)
    return max(1, round(n))


def stage6_concentration_sweep(concentrations, nxy=6, phi_ref=PHI0, seeds=(1,2,3,4,5,42,99)):
    """Ensemble-averaged over multiple random packing realizations per concentration.

    IMPORTANT: a single random packing realization gives a noisy, non-monotonic
    k_eff(C) at fixed porosity -- an artifact of finite box size and one random
    draw, not a real physical trend (effective permeability at fixed porosity
    should not depend systematically on sample thickness/layer count). The
    original single-seed (seed=42) version of this function reported
    11.9 / 14.9 / 13.4 Darcy for C=0.5/1.0/2.0 lb/ft^2, which is not
    monotonic and is not physically justifiable on its own. Averaging over
    multiple independent realizations per concentration removes this sampling
    noise: with 7 realizations each, the corrected means are
    13.5 +/- 2.9 / 14.2 +/- 1.3 / 14.0 +/- 2.3 Darcy  [REV1: sample SD, ddof=1; earlier text quoted population SD 2.7/1.2/2.1] -- statistically flat
    (all three overlap within 1 SD), which is the physically expected result
    and the correct basis for the Barree et al. (2017) concentration-
    independence comparison used in Section 3.5 / 4.5 of the manuscript.
    """
    rows=[]
    for C in concentrations:
        nz = layers_for_concentration(C, phi_ref)
        k_darcy_vals, width_vals, npores_vals, nthroats_vals = [], [], [], []
        for seed in seeds:
            pts,a,box,r = generate_packing(1-phi_ref, nx=nxy, ny=nxy, nz=nz, seed=seed)
            res = build_and_solve(pts, box, r)
            width_ft = box[2]*D_P_FT
            k_darcy = res['k_eff']*(D_P_FT/FT_PER_M)**2*DARCY_PER_M2
            k_darcy_vals.append(k_darcy); width_vals.append(width_ft)
            npores_vals.append(res['n_pores']); nthroats_vals.append(res['n_throats'])
        k_darcy_mean = float(np.mean(k_darcy_vals)); k_darcy_std = float(np.std(k_darcy_vals, ddof=1))
        width_ft = float(np.mean(width_vals))  # deterministic given (phi_ref, nz); identical across seeds by construction
        conductivity_mDft = k_darcy_mean*1000*width_ft
        rows.append(dict(concentration_lbft2=C, n_layers=nz, n_realizations=len(seeds),
                          k_darcy_mean=k_darcy_mean, k_darcy_std=k_darcy_std,
                          width_ft=width_ft, conductivity_mDft_sim=conductivity_mDft,
                          n_pores_mean=float(np.mean(npores_vals)), n_throats_mean=float(np.mean(nthroats_vals))))
    return pd.DataFrame(rows)




# ======================================================================
# Ensemble and diagnostic calculations
# Stages 0-7 above are numerically unchanged from pipeline.py; Stages 5b, 8 and 9
# are NEW post-processing / diagnostic stages. None changes any Stage 5-7 value.
# ======================================================================
RHO_W = 1000.0      # kg/m3, water (assumed test fluid)
MU_W  = 1.0e-3      # Pa.s
D_P_M = 0.89e-3     # m, midpoint of 0.85-0.93 mm fraction
SEEDS_ENS = (1, 2, 3, 4, 5, 42, 99)

def stage5b_stress_ensemble(fit, stress_list, seeds=SEEDS_ENS, nxy=6, nz=6):
    """Repeat the Stage 5 stress sweep over
    several independent packing seeds, and quantify the high-stress bias
    (simulated / published conductivity ratio) with seed-to-seed spread."""
    target_phi = stage2_target_porosity(fit, stress_list)
    ks = {s: [] for s in stress_list}
    for s in stress_list:
        for seed in seeds:
            pts,a,box,r = generate_packing(1-target_phi[s], nx=nxy, ny=nxy, nz=nz, seed=seed)
            ks[s].append(build_and_solve(pts, box, r)['k_eff'])
    k0 = np.array(ks[stress_list[0]])
    coated,_ = stage0_load_data()
    pub = dict(zip(coated.stress_psi, coated.conductivity_mDft/coated.conductivity_mDft.iloc[0]))   # raw digitized ratios
    fitr = {s: float(cond_ratio_from_fit(fit, s)[0]) for s in stress_list}                            # Zheng-fit ratios (the Stage 5 / Figure 4a target)
    rows=[]
    for s in stress_list:
        k = np.array(ks[s]); ratio = k/k0   # same-seed ratio to the 500 psi pack
        rows.append(dict(stress_psi=s, phi=target_phi[s], ratio_sim_mean=ratio.mean(),
                         ratio_sim_sd=ratio.std(ddof=1) if len(ratio)>1 else 0.0,
                         ratio_zheng_fit=fitr[s], ratio_digitized=pub[s], bias_vs_fit=ratio.mean()/fitr[s], bias_vs_digitized=ratio.mean()/pub[s],
                         k_lattice_mean=k.mean(), k_lattice_cv_pct=100*k.std(ddof=1)/k.mean(),
                         n_seeds=len(seeds)))
    return pd.DataFrame(rows)


def stage8_reynolds_check(fit, stress_list=(500,2000,8000), u_list=(1e-4,3.5e-4,1e-3,1e-2), seed=1, nxy=6, nz=6):
    """Throat Reynolds number and Ergun-type
    inertial (Forchheimer) correction factor at assumed superficial velocities.
    The PNM solve is linear (Hagen-Poiseuille); throat flows are scaled linearly
    to a target Darcy velocity u. u = 3.5e-4 m/s is representative of a lab
    conductivity cell (about 5 mL/min through ~2.4 cm2); 1e-3..1e-2 m/s are
    higher-rate sensitivity cases. Water properties assumed."""
    target_phi = stage2_target_porosity(fit, list(stress_list))
    rows=[]
    for s in stress_list:
        phi = target_phi[s]
        pts,a,box,r = generate_packing(1-phi, nx=nxy, ny=nxy, nz=nz, seed=seed)
        res = build_and_solve(pts, box, r, return_throats=True)
        k_m2 = res['k_eff']*D_P_M**2
        for u in u_list:
            # velocity ratio v_t/u = (q_t/(pi r_t^2)) / (Q/A_cross), evaluated in lattice units
            v_over_u = (res['throat_q']/(np.pi*res['throat_r']**2)) / (res['Q']/res['A_cross'])
            v_t = v_over_u*u
            d_t = 2*res['throat_r']*D_P_M
            Re_t = RHO_W*v_t*d_t/MU_W
            Re_pack = RHO_W*u*D_P_M/(MU_W*(1-phi))   # Ergun-style particle Reynolds number
            inert = 1.75*RHO_W*(1-phi)*u**2/(phi**3*D_P_M)   # Pa/m, Ergun inertial term (REV1: u**2)
            visc = MU_W*u/k_m2                             # Pa/m, simulated Darcy term
            rows.append(dict(stress_psi=s, phi=phi, u_m_per_s=u, k_darcy=k_m2*DARCY_PER_M2,
                             Re_throat_mean=float(Re_t.mean()), Re_throat_max=float(Re_t.max()),
                             Re_particle=Re_pack, inertial_over_viscous=inert/visc,
                             conductivity_retained_factor=1/(1+inert/visc)))
    return pd.DataFrame(rows)


def stage9_fines_blockage_diagnostic(fit, stress_list, seed=42, nxy=6, nz=6):
    """DIAGNOSTIC, not a predictive fines or damage model.
    For each stress, find the uniform throat-radius scale factor lambda (<=1) that makes the
    simulated conductivity ratio equal the published ratio. lambda(sigma) is the
    effective throat narrowing that unresolved geometric or physical mechanisms would
    have to supply; it quantifies an equivalent conductance discrepancy, NOT a calibrated damage mechanism."""
    coated,_ = stage0_load_data()
    pub = {s: float(cond_ratio_from_fit(fit, s)[0]) for s in stress_list}   # Zheng-fit ratio = Stage 5 / Figure 4(a) target
    pub_dig = dict(zip(coated.stress_psi, coated.conductivity_mDft/coated.conductivity_mDft.iloc[0]))
    target_phi = stage2_target_porosity(fit, list(stress_list))
    pts,a,box,r = generate_packing(1-target_phi[stress_list[0]], nx=nxy, ny=nxy, nz=nz, seed=seed)
    k0 = build_and_solve(pts, box, r)['k_eff']
    rows=[]
    for s in stress_list:
        pts,a,box,r = generate_packing(1-target_phi[s], nx=nxy, ny=nxy, nz=nz, seed=seed)
        base = build_and_solve(pts, box, r)['k_eff']/k0
        if s == stress_list[0] or base <= pub[s]:
            lam = 1.0
        else:
            f = lambda L: build_and_solve(pts, box, r, throat_scale=L)['k_eff']/k0 - pub[s]
            try: lam = brentq(f, 0.3, 1.0, xtol=1e-3)
            except ValueError: lam = float('nan')
        rows.append(dict(stress_psi=s, ratio_sim_baseline=base, ratio_target_zheng_fit=pub[s], ratio_digitized=pub_dig.get(s), throat_scale_required=lam,
                         throat_narrowing_pct=100*(1-lam) if lam==lam else float('nan')))
    return pd.DataFrame(rows)


def run_rev1_additions(outdir=OUTDIR):
    """Run Stages 5b, 8, 9 (all cached to CSV). Each takes seconds."""
    coated, uncoated = stage0_load_data()
    fit = stage1_fit_zheng(coated)
    sl = [500,1000,2000,4000,6000,8000]
    d5b = stage5b_stress_ensemble(fit, sl);          d5b.to_csv(f"{outdir}/stage5b_stress_ensemble.csv", index=False)
    d8  = stage8_reynolds_check(fit);                d8.to_csv(f"{outdir}/stage8_reynolds_check.csv", index=False)
    d9  = stage9_fines_blockage_diagnostic(fit, sl); d9.to_csv(f"{outdir}/stage9_fines_blockage_diagnostic.csv", index=False)
    return d5b, d8, d9


# ----------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------
def main():
    t0=time.time()
    print("STAGE 0: loading digitized data")
    coated, uncoated = stage0_load_data()

    print("STAGE 1: fitting Zheng et al. (2018) model to coated (CMRCP) data")
    fit_coated = stage1_fit_zheng(coated)
    fit_uncoated = stage1_fit_zheng(uncoated)
    print(f"  coated:   cp0={fit_coated['cp0']:.5f}, alpha={fit_coated['alpha']:+.5f}")
    print(f"  uncoated: cp0={fit_uncoated['cp0']:.5f}, alpha={fit_uncoated['alpha']:+.5f}")

    print("STAGE 2-5: stress-driven PNM consistency check")
    stress_list = [500,1000,2000,4000,6000,8000]
    df_stress = stage5_stress_validation(fit_coated, stress_list, nxy=6, nz=6)
    print(df_stress.round(4).to_string(index=False))
    df_stress.to_csv(f"{OUTDIR}/stage5_stress_validation.csv", index=False)
    print(f"  [{time.time()-t0:.1f}s elapsed]")

    print("\nSTAGE 6: concentration sweep (0.5, 1.0, 2.0 lb/ft^2) at reference stress/porosity")
    concentrations = [0.5, 1.0, 2.0]
    df_conc = stage6_concentration_sweep(concentrations, nxy=6, phi_ref=PHI0)
    print(df_conc.round(4).to_string(index=False))
    df_conc.to_csv(f"{OUTDIR}/stage6_concentration_sweep.csv", index=False)
    print(f"  [{time.time()-t0:.1f}s elapsed]")

    print("\nSTAGE 7: combined stress x concentration conductivity surface")
    # Lighter 3-seed ensemble per (stress, concentration) point -- panel C's trend is
    # dominated by the deterministic pack-width scaling with concentration (which does
    # not need averaging), so a smaller ensemble than Stage 6 is sufficient here; see
    # note in stage6_concentration_sweep for why single-realization values are unsafe
    # for permeability-only comparisons.
    surface_seeds = (1, 2, 3)
    rows=[]
    for C in concentrations:
        nz = layers_for_concentration(C, PHI0)
        for s in stress_list:
            phi = stage2_target_porosity(fit_coated, [s])[s]
            cond_vals = []
            for seed in surface_seeds:
                pts,a,box,r = generate_packing(1-phi, nx=6, ny=6, nz=nz, seed=seed)
                res = build_and_solve(pts, box, r)
                width_ft = box[2]*D_P_FT
                k_darcy = res['k_eff']*(D_P_FT/FT_PER_M)**2*DARCY_PER_M2
                cond_vals.append(k_darcy*1000*width_ft)
            conductivity_mDft = float(np.mean(cond_vals))
            conductivity_std = float(np.std(cond_vals, ddof=1))
            rows.append(dict(stress_psi=s, concentration_lbft2=C, phi=phi, n_layers=nz,
                              conductivity_mDft_sim=conductivity_mDft, conductivity_mDft_std=conductivity_std))
            print(f"  stress={s} C={C}: phi={phi:.3f} nz={nz} -> conductivity={conductivity_mDft:.1f}+/-{conductivity_std:.1f} mD-ft   [{time.time()-t0:.1f}s]")
    df_surface = pd.DataFrame(rows)
    df_surface.to_csv(f"{OUTDIR}/stage7_full_surface.csv", index=False)

    print("\nSTAGES 5b/8/9 (REV1 additions): seed ensemble, Reynolds check, effective throat-narrowing diagnostic")
    d5b, d8, d9 = run_rev1_additions()
    print(d5b.round(3).to_string()); print(d8.round(3).to_string()); print(d9.round(3).to_string())

    # ---------------- plots ----------------
    fig, axes = plt.subplots(1,3, figsize=(18,5.5))

    ax=axes[0]
    ax.plot(df_stress.stress_psi, df_stress.k_eff_ratio_sim, 'o-', color="#2c7fb8", label="PNM simulated (this pipeline)")
    ax.plot(df_stress.stress_psi, df_stress.conductivity_ratio_real, 's--', color="#d95f02", label="Zheng-model fit to published data (REV1 label)")
    _c,_u = stage0_load_data(); ax.plot(_c.stress_psi, _c.conductivity_mDft/_c.conductivity_mDft.iloc[0], "k^", label="Digitized published points (REV1)")
    ax.set_yscale("log"); ax.set_xlabel("Closure stress (psi)"); ax.set_ylabel("Ratio to 500-psi value")
    ax.set_title("Stress consistency check"); ax.legend(fontsize=8); ax.grid(True, which="both", ls=":", alpha=0.5)

    ax=axes[1]
    ax.errorbar(df_conc.concentration_lbft2, df_conc.k_darcy_mean, yerr=df_conc.k_darcy_std,
                fmt='o-', color="#27ae60", capsize=4, ecolor="#1a7a3d", elinewidth=1.2)
    ax.set_xlabel("Concentration (lb/ft²)"); ax.set_ylabel("Simulated permeability (Darcy)")
    ax.set_title(f"Concentration sweep @ 500 psi, mean +/- SD of {df_conc.n_realizations.iloc[0]:.0f} realizations\n"
                 "(overlapping scatter; not independent validation)")
    ax.grid(True, ls=":", alpha=0.5)

    ax=axes[2]
    for C in concentrations:
        sub = df_surface[df_surface.concentration_lbft2==C]
        ax.plot(sub.stress_psi, sub.conductivity_mDft_sim, 'o-', label=f"C={C} lb/ft²")
    ax.set_yscale("log"); ax.set_xlabel("Closure stress (psi)"); ax.set_ylabel("Simulated conductivity (mD·ft)")
    ax.set_title("Full PNM-simulated surface"); ax.legend(fontsize=8); ax.grid(True, which="both", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/pipeline_summary.png", dpi=200)
    print(f"\nAll stages complete in {time.time()-t0:.1f}s. Outputs in {OUTDIR}")

if __name__ == "__main__":
    main()
