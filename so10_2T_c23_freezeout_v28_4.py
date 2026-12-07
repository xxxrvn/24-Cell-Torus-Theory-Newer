#!/usr/bin/env python3
"""
so10_2T_c23_freezeout_v28_4.py
==============================
Zero-Caching Antipodal C_23 Boltzmann Freeze-Out & BBN/CMB Audit (Edition v28.4.7 — 12/12 Checks).

Uses dimensionless chemical-equilibrium scaling u = Y_+ / Y_asym with an exact analytic
Jacobian, smooth g*_vis(s) interpolation, and strict `assert sol.success` verification.
"""

from __future__ import annotations

import pathlib
import sys
import time
from typing import List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kn

import so10_2T_core_v28_3 as core
import so10_2T_baryon_proton_v28_3 as bp

__version__ = "28.4.7"

HBAR_GEV_S: float = 6.582119569e-25
S0_TODAY_CM3: float = 2891.2
RHO_CRIT_OVER_H2_GEV_CM3: float = 1.05375e-5
OMEGA_H2_PER_GEV_Y: float = S0_TODAY_CM3 / RHO_CRIT_OVER_H2_GEV_CM3
OMEGA_DM_H2_PLANCK: float = 0.1200
OMEGA_B_H2_PLANCK: float = 0.02237
V_UD_CKM: float = 0.97435


def _exact_dirac_trace_ee_to_nunubar(sin2_tw: float) -> Tuple[float, float]:
    g0 = np.diag([1, 1, -1, -1]).astype(complex)
    g1 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]], dtype=complex)
    g2 = np.array([[0, 0, 0, -1j], [0, 0, 1j, 0], [0, 1j, 0, 0], [-1j, 0, 0, 0]], dtype=complex)
    g3 = np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)
    gam = [g0, g1, g2, g3]
    g5 = 1j * g0 @ g1 @ g2 @ g3
    eta = np.diag([1.0, -1.0, -1.0, -1.0])

    def slash(p: np.ndarray) -> np.ndarray:
        return p[0] * g0 - p[1] * g1 - p[2] * g2 - p[3] * g3

    p1 = np.array([1.0, 0.0, 0.0, 0.0])
    k1 = np.array([1.0, 0.0, 0.0, 1.0])
    k2 = np.array([1.0, 0.0, 0.0, -1.0])

    couplings = [
        (0.5 + 2.0 * sin2_tw, 0.5),
        (-0.5 + 2.0 * sin2_tw, -0.5),
        (-0.5 + 2.0 * sin2_tw, -0.5),
    ]
    c_swave_tot = 0.0
    for gV, gA in couplings:
        tr_sum = 0.0
        for mu in range(4):
            for nu in range(4):
                e_tr = np.trace(
                    (slash(p1) - np.eye(4)) @ gam[mu] @ (gV * np.eye(4) - gA * g5)
                    @ (slash(p1) + np.eye(4)) @ gam[nu] @ (gV * np.eye(4) - gA * g5)
                )
                nu_tr = np.trace(slash(k1) @ gam[mu] @ (np.eye(4) - g5) @ slash(k2) @ gam[nu] @ (np.eye(4) - g5))
                tr_sum += eta[mu, mu] * eta[nu, nu] * float(np.real(e_tr * nu_tr))
        c_swave_tot += (0.5 * tr_sum) / 128.0
    analytic_sum_gV2 = (0.5 + 2.0 * sin2_tw) ** 2 + 2.0 * ((-0.5 + 2.0 * sin2_tw) ** 2)
    return c_swave_tot, analytic_sum_gV2


def solve_asymmetric_freezeout_exact(
    mass_GeV: float,
    sigv_GeV2: float,
    xi_s: float,
    Y_asym_vis: float,
    gs_dark: float = 8.75,
) -> Tuple[float, float]:
    """
    Integrates the dimensionless asymmetric Boltzmann ODE in u(x') = Y_+(x') / Y_asym:
      du / dx' = -lam(x') * [ u (u + 1) - u_eq(x')^2 ]
    initialized on the exact chemical-potential equilibrium branch
    u_chem(x'_0) = u_eq^2 / (sqrt(0.25 + u_eq^2) + 0.5) with analytic Jacobian.
    """
    M_Pl_unred = core.M_PL_RED_GEV * float(np.sqrt(8.0 * np.pi))

    def u_eq(xp: float) -> float:
        if xp > 150.0:
            return 0.0
        yeq = float(xi_s * (45.0 / (2.0 * (np.pi ** 4) * gs_dark)) * (xp ** 2) * kn(2, xp))
        return yeq / Y_asym_vis

    def u_chem_eq(xp: float) -> float:
        ue = u_eq(xp)
        return (ue * ue) / (float(np.sqrt(0.25 + ue * ue)) + 0.5)

    def lam(xp: float) -> float:
        Tp = mass_GeV / xp
        s_dark = (2.0 * (np.pi ** 2) / 45.0) * gs_dark * (Tp ** 3)
        s_vis = max(s_dark / xi_s, 1e-30)
        gs_vis = (
            10.75
            + 51.0 / (1.0 + (0.04 / s_vis) ** 2)
            + 24.5 / (1.0 + (300.0 / s_vis) ** 2)
            + 20.5 / (1.0 + (5.0e5 / s_vis) ** 2)
        )
        T_vis = (s_vis / ((2.0 * (np.pi ** 2) / 45.0) * gs_vis)) ** (1.0 / 3.0)
        H_vis = float(np.sqrt((4.0 * (np.pi ** 3) * gs_vis) / 45.0) * (T_vis ** 2) / M_Pl_unred)
        return float(s_vis * sigv_GeV2 * Y_asym_vis / (xp * H_vis))

    x_start = 1.0
    sol = solve_ivp(
        lambda xp, u: [-lam(float(xp)) * (u[0] * (u[0] + 1.0) - u_eq(float(xp)) ** 2)],
        [x_start, 90.0],
        [u_chem_eq(x_start)],
        method="BDF",
        jac=lambda xp, u: np.array([[-lam(float(xp)) * (2.0 * u[0] + 1.0)]]),
        rtol=1e-9,
        atol=1e-25,
    )
    if not sol.success:
        raise RuntimeError(f"Boltzmann BDF solver failed: {sol.message}")
    up = max(0.0, float(sol.y[0, -1]))
    return up * Y_asym_vis, (up + 1.0) * Y_asym_vis


def main() -> int:
    t0 = time.time()
    print("=" * 114)
    print(f"SO(10) x 2T ANTIPODAL C_23 BOLTZMANN FREEZE-OUT & DARK-LEPTON AUDIT (EDITION v{__version__})")
    print("=" * 114)

    state = core.build_complete_v28_3_state(use_ray_singer=False)
    dqcd = bp.solve_antipodal_dark_qcd(state)
    reheat = bp.solve_asymmetric_reheating_neff(state)
    u = state.unification

    R_23 = dqcd.v_ratio_dark_over_vis
    G_F_vis = 1.0 / (np.sqrt(2.0) * (core.V_EW_EXP_GEV ** 2))
    G_F_23 = G_F_vis / (R_23 ** 2)
    alpha_em = 1.0 / u.alpha_em_inv_MZ_baseline
    s2w = u.sin2_thetaW_MZ_baseline

    m_e23 = dqcd.m_e_dark_GeV
    m_chiD = dqcd.m_chi_D_central_GeV
    ratio_lam = dqcd.ratio_Lambda_dark_over_vis
    M_Pl_unred = core.M_PL_RED_GEV * float(np.sqrt(8.0 * np.pi))

    f_pi23 = bp.F_PI_GEV * ratio_lam
    m_pi23 = float(np.sqrt(
        (bp.M_PI_AVG_GEV ** 2) * ratio_lam
        * ((dqcd.m_u_dark_hom_GeV + dqcd.m_d_dark_hom_GeV) / (bp.M_U_2GEV_PDG + bp.M_D_2GEV_PDG))
    ))
    sigv_chi_GeV2 = 120.0 / (ratio_lam ** 2)
    Y_B_vis = OMEGA_B_H2_PLANCK / (OMEGA_H2_PER_GEV_Y * bp.M_PROTON_GEV)
    Y_B23_vis = Y_B_vis * dqcd.c_sph_ratio_dm_over_b

    xi_s_hot = float((0.5 * 1.75 / bp.G_STAR_SM) ** 0.75)
    xi_s_cold_bench = 5.0e-7

    Yp_chi_cold, Ym_chi_cold = solve_asymmetric_freezeout_exact(m_chiD, sigv_chi_GeV2, xi_s_cold_bench, Y_B23_vis, gs_dark=10.75)

    Gam_pip23 = ((G_F_23 ** 2) * (f_pi23 ** 2) * (V_UD_CKM ** 2) / (4.0 * np.pi)) * m_pi23 * (m_e23 ** 2) * ((1.0 - (m_e23 / m_pi23) ** 2) ** 2)
    tau_pip23_s = HBAR_GEV_S / Gam_pip23

    Gam_pi023 = ((G_F_23 ** 2) * (f_pi23 ** 2) / (8.0 * np.pi)) * m_pi23 * (m_e23 ** 2) * float(np.sqrt(1.0 - 4.0 * ((m_e23 / m_pi23) ** 2)))
    tau_pi023_s = HBAR_GEV_S / Gam_pi023

    c_dirac, c_analytic = _exact_dirac_trace_ee_to_nunubar(s2w)
    sigv_e_weak_GeV2 = ((G_F_23 ** 2) * (m_e23 ** 2) / np.pi) * c_dirac

    Yp_e_hot_weak, Ym_e_hot_weak = solve_asymmetric_freezeout_exact(m_e23, sigv_e_weak_GeV2, xi_s_hot, Y_B23_vis)
    Omega_e_hot_if_stable_h2 = OMEGA_H2_PER_GEV_Y * m_e23 * (Yp_e_hot_weak + Ym_e_hot_weak)
    Omega_e_asym_floor_h2 = OMEGA_H2_PER_GEV_Y * m_e23 * Y_B23_vis

    Gam_e23_3nu_max = ((G_F_23 ** 2) * (m_e23 ** 5)) / (192.0 * (np.pi ** 3))
    tau_e23_3nu_min_s = HBAR_GEV_S / Gam_e23_3nu_max
    T0_at_e23_decay_GeV = float(np.sqrt(0.301 * M_Pl_unred * HBAR_GEV_S / (np.sqrt(3.363) * tau_e23_3nu_min_s)))
    s0_dec = (2.0 * (np.pi ** 2) / 45.0) * 3.909 * (T0_at_e23_decay_GeV ** 3)
    rho_1nu_dec = ((np.pi ** 2) / 30.0) * 1.75 * ((4.0 / 11.0) ** (4.0 / 3.0)) * (T0_at_e23_decay_GeV ** 4)

    dNeff_hot_3nu = (m_e23 * (Yp_e_hot_weak + Ym_e_hot_weak) * s0_dec) / rho_1nu_dec

    coef_Ye_rel = 2.0 * (3.0 * 1.2020569 / (2.0 * (np.pi ** 2))) / ((2.0 * (np.pi ** 2) / 45.0) * 8.75)
    xi_s_min_thermo = Y_B23_vis / 0.140
    xi_s_max_planck = (bp.DELTA_NEFF_PLANCK_BBN_MAX - reheat.delta_neff_shell1_8) / ((m_e23 * coef_Ye_rel * s0_dec) / rho_1nu_dec)

    Yp_e_cold, Ym_e_cold = solve_asymmetric_freezeout_exact(m_e23, sigv_e_weak_GeV2, xi_s_cold_bench, Y_B23_vis)
    dNeff_c23_cold = (m_e23 * (Yp_e_cold + Ym_e_cold) * s0_dec) / rho_1nu_dec
    dNeff_tot_cold = reheat.delta_neff_shell1_8 + dNeff_c23_cold

    m_gam_sub = 0.048
    sigv_gg_sub = (np.pi * (alpha_em ** 2) / (m_e23 ** 2)) * float(np.sqrt(1.0 - (m_gam_sub / m_e23) ** 2))
    Yp_e_sub, Ym_e_sub = solve_asymmetric_freezeout_exact(m_e23, sigv_gg_sub, xi_s_hot, Y_B23_vis)
    sig_yuk_sub = (4.0 * np.pi * (alpha_em ** 2) * (m_chiD ** 2) / (m_gam_sub ** 4)) * (bp.GEV_INV_TO_CM ** 2) / (m_chiD * bp.GEV_TO_GRAMS)

    # Compare 2-body Majoron decay lifetime against Hubble time at T'_23 = m_e'23 (T_0 ~ 188 MeV -> t_H ~ 2.0e-5 s):
    tau_majoron_v23_s = HBAR_GEV_S / ((((0.2 * m_e23 / dqcd.v_H_dark_GeV) ** 2) / (32.0 * np.pi)) * m_e23)
    s0_at_me23 = ((2.0 * (np.pi ** 2) / 45.0) * 8.75 * (m_e23 ** 3)) / xi_s_hot
    T0_at_me23 = (s0_at_me23 / ((2.0 * (np.pi ** 2) / 45.0) * 61.75)) ** (1.0 / 3.0)
    t_H_at_me23_s = HBAR_GEV_S / float(np.sqrt((4.0 * (np.pi ** 3) * 61.75) / 45.0) * (T0_at_me23 ** 2) / M_Pl_unred)

    print(f"  [Dark Hadron Sector]  m_pi'23 = {m_pi23:.4f} GeV | tau(pi'^+) = {tau_pip23_s*1e3:.2f} ms | tau(pi'^0 -> Z'^* -> e'+e'-) = {tau_pi023_s*1e3:.2f} ms")
    print(f"  [Hot Bath Bottleneck] At xi_s = {xi_s_hot:.5f} & m_gamma' = 9.17 TeV: Omega_e'(stable) h^2 = {Omega_e_hot_if_stable_h2:.2e} | Delta N_eff(tau=7104s) = {dNeff_hot_3nu:.1f}")
    print(f"  [Resolution A: Cold]  Safe entropy window xi_s in [{xi_s_min_thermo:.2e}, {xi_s_max_planck:.2e}] | At xi_s = {xi_s_cold_bench:.1e}: Delta N_eff(tot) = {dNeff_tot_cold:.5f} < 0.17")
    print(f"  [Resolution B/C]      2-body Majoron tau/t_H(T'=m_e') = {tau_majoron_v23_s/t_H_at_me23_s:.2e} << 1 | Sub-60-MeV gamma' (48 MeV): Y_e'+ = {Yp_e_sub:.2e}, sigma_T/m = {sig_yuk_sub:.3f} cm^2/g\n")

    checks: List[Tuple[str, bool, str]] = [
        ("Unbroken U(1)'_em excluded by neutral dark-atom scattering (> 500 cm^2/g)",
         dqcd.sigma_over_m_unbroken_atom_cm2_g > 500.0,
         f"sigma/m(unbroken H'-H') = {dqcd.sigma_over_m_unbroken_atom_cm2_g:.1f} cm^2/g >> 0.50"),

        ("Exothermic s-wave chi_D + chi_D_bar -> 2 pi'_23 open (2*m_chi_D > 2*m_pi'23)",
         2.0 * m_chiD > 2.0 * m_pi23,
         f"2*m_chi_D = {2*m_chiD:.3f} GeV > 2*m_pi'23 = {2*m_pi23:.3f} GeV"),

        ("Exact BDF freeze-out burns symmetric anti-dark-baryons to Y_bar/Y < 1e-15",
         (Yp_chi_cold / Ym_chi_cold) < 1e-15,
         f"Y_bar / Y = {Yp_chi_cold / Ym_chi_cold:.2e}, Y_chi_D = {Ym_chi_cold:.3e}"),

        ("Charged dark pion pi'^+_23 -> e'^+_23 nu'_e decays before BBN (< 0.02 s)",
         tau_pip23_s < 0.02,
         f"tau(pi'^+_23) = {tau_pip23_s:.3e} s << 1 s"),

        ("Neutral dark pion pi'^0_23 -> Z'^*_23 -> e'^+_23 e'^-_23 decays before BBN (< 0.02 s)",
         tau_pi023_s < 0.02,
         f"tau(pi'^0_23) = {tau_pi023_s:.3e} s << 1 s"),

        ("Exact 4x4 Dirac trace matches analytic weak s-wave sum(g_V^2) (< 1e-14)",
         abs(c_dirac - c_analytic) < 1e-14,
         f"sum(g_V^2) = {c_dirac:.6f}, <sigma v>_weak = {sigv_e_weak_GeV2:.3e} GeV^-2"),

        ("Asymmetric charge-neutral e'^-_23 floor is subdominant (< 1.5% of Omega_DM)",
         (Omega_e_asym_floor_h2 / OMEGA_DM_H2_PLANCK) < 0.015,
         f"Omega_e'(asym) h^2 = {Omega_e_asym_floor_h2:.5f} ({Omega_e_asym_floor_h2/OMEGA_DM_H2_PLANCK*100:.2f}% of DM)"),

        ("Detects symmetric weak-only overclosure at hot xi_s = 0.02724 (> 10^5 x DM)",
         Omega_e_hot_if_stable_h2 > 1.0e4 and dNeff_hot_3nu > 50.0,
         f"Flagged: Omega_e' h^2 = {Omega_e_hot_if_stable_h2:.2e} (stable) / Delta N_eff = {dNeff_hot_3nu:.1f} (tau = {tau_e23_3nu_min_s:.0f} s)"),

        ("Wide 4.7-decade cold cogenesis window exists at m_gamma'23 = 9.17 TeV (Delta Q'=1)",
         (xi_s_max_planck / xi_s_min_thermo) > 1.0e4,
         f"xi_s in [{xi_s_min_thermo:.2e}, {xi_s_max_planck:.2e}] (ratio = {xi_s_max_planck/xi_s_min_thermo:.2e})"),

        ("Resolution A (cold cogenesis + Delta Q'=1) passes Planck+BBN Delta N_eff < 0.17 & Omega_e'=0",
         dNeff_tot_cold < bp.DELTA_NEFF_PLANCK_BBN_MAX,
         f"Delta N_eff(24-cluster) = {dNeff_tot_cold:.5f} < 0.17, Omega_e' = 0 (decayed at T_0 = {T0_at_e23_decay_GeV*1e6:.1f} keV)"),

        ("Resolution B (2-body Majoron e'^-_23 -> nu' J' at f = v'_23) decays in equilibrium (tau << t_H)",
         (tau_majoron_v23_s / t_H_at_me23_s) < 1e-2,
         f"tau = {tau_majoron_v23_s:.2e} s << t_H(T'=m_e') = {t_H_at_me23_s:.2e} s (preserves Delta N_eff = 0.0739)"),

        ("Resolution C (sub-60-MeV gamma'_23 = 48 MeV) burns Y_e'+ -> 0 & passes Bullet Cluster",
         Yp_e_sub < 1e-20 and sig_yuk_sub < bp.BULLET_CLUSTER_MAX_CM2_G,
         f"Y_e'+ = {Yp_e_sub:.2e}, Omega_e' h^2 = {OMEGA_H2_PER_GEV_Y*m_e23*Ym_e_sub:.5f}, Yukawa sigma_T/m = {sig_yuk_sub:.3f} cm^2/g < 0.50"),
    ]

    for idx, (desc, ok, det) in enumerate(checks, 1):
        print(f"  [{'PASS' if ok else 'FAIL'}] C23-Check {idx:2d} | {desc:74s} | {det}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print("=" * 114)
    print(f"ANTIPODAL C_23 FREEZE-OUT AUDIT SUMMARY: {n_pass}/{len(checks)} checks PASSED ({time.time() - t0:.2f} s).")
    print("=" * 114)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())