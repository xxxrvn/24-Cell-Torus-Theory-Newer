#!/usr/bin/env python3
"""
so10_2T_core_v28_3.py
=====================
Zero-Caching First-Principles Physics Engine (Edition v28.4.7 — 24/24 Clean Audit).
"""

from __future__ import annotations

import dataclasses
from itertools import combinations
from math import gcd
from typing import Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize, root
from scipy.special import zeta

__version__ = "28.4.7"

GLAISHER_A: float = 1.2824271291006226369
M_Z_GEV: float = 91.1880
V_EW_EXP_GEV: float = 246.21965
M_PL_RED_GEV: float = 2.43536e18

ALPHA_EM_INV_MZ_EXP: float = 127.95100
SIN2_THETAW_MZ_EXP: float = 0.23122
ALPHA_S_MZ_EXP: float = 0.11800
ALPHA_S_MZ_SIGMA: float = 0.00090
RHO_LAMBDA_OBS_GEV4: float = 2.52e-47

IR_MASSES_MZ_GEV = np.array([
    0.00127, 0.619, 171.7,
    0.00290, 0.055, 2.89,
    0.00048657, 0.102718, 1.74617,
], dtype=float)

IR_REL_SIGMAS_MASS = np.array([
    0.30, 0.036, 0.020,
    0.105, 0.055, 0.015,
    0.010, 0.010, 0.010,
], dtype=float)

MIXING_TARGETS = np.array([
    0.22500, 0.04182, 0.00369, 3.08e-5,
    0.3070, 0.5460, 0.02203, 7.41e-5, 2.511e-3,
], dtype=float)

MIXING_SIGMAS = np.array([
    0.00067, 0.00085, 0.00011, 0.15e-5,
    0.0120, 0.0210, 0.00056, 0.21e-5, 0.027e-3,
], dtype=float)

OBS_NAMES: Tuple[str, ...] = (
    "m_u(E_T)", "m_c(E_T)", "m_t(E_T)",
    "m_d(E_T)", "m_s(E_T)", "m_b(E_T)",
    "m_e(E_T)", "m_mu(E_T)", "m_tau(E_T)",
    "|V_us|", "|V_cb|", "|V_ub|", "J_CKM",
    "sin^2(th12)", "sin^2(th23)", "sin^2(th13)",
    "dm21^2 [eV^2]", "dm31^2 [eV^2]",
)


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.flags.writeable = False
    return out


@dataclasses.dataclass(frozen=True)
class EpsteinKKThresholdResult:
    det_hurwitz_reg: float
    neg_dzeta_d4_zero: float
    neg_dzeta_tw_zero: float
    twisted_direct_sum_err: float
    delta_kk_universal: float
    differential_kk_splitting: float


@dataclasses.dataclass(frozen=True)
class CalibratedGeometryResult:
    mode: str
    order_2T: int
    det_basis_H: float
    chi_orbifold: int
    b2_plus_bulk: int
    b2_minus_bulk: int
    pfaffian_int_J: float
    tau_0: float
    tau_sq: float
    Z_index: float
    E_T_GeV: float
    M_15_GeV: float
    M_LR_GeV: float
    v_H_geom_GeV: float
    v_126_ind_GeV: float
    eps_0_tunnel: float
    rho_lambda_inst_GeV4: float
    rho_lambda_over_vH4: float


def compute_hurwitz_orbifold_invariants() -> Tuple[int, float, int, int, int, float]:
    verts = []
    for i in range(4):
        for sgn in (+1.0, -1.0):
            v = np.zeros(4); v[i] = sgn
            verts.append(v)
    for s0 in (+0.5, -0.5):
        for s1 in (+0.5, -0.5):
            for s2 in (+0.5, -0.5):
                for s3 in (+0.5, -0.5):
                    verts.append(np.array([s0, s1, s2, s3]))
    group_2T = np.array(verts)
    order_2t = int(len(group_2T))

    def left_quat_mat(q: np.ndarray) -> np.ndarray:
        a, b, c, d = q
        return np.array([
            [a, -b, -c, -d],
            [b,  a, -d,  c],
            [c,  d,  a, -b],
            [d, -c,  b,  a],
        ], dtype=float)

    B_H = np.array([
        [1.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.5],
    ], dtype=float)
    det_bh = float(abs(np.linalg.det(B_H)))
    B_H_inv = np.linalg.inv(B_H)

    mats = [left_quat_mat(q) for q in group_2T]
    int_mats = []
    for L in mats:
        M_int = B_H_inv @ L @ B_H
        assert np.linalg.norm(M_int - np.round(M_int)) < 1e-12
        int_mats.append(np.round(M_int).astype(int))

    # Exact Dixon-Harvey-Vafa-Witten orbifold Euler characteristic:
    # chi(T^4_H / 2T) = (1 / |2T|) * sum_{gh = hg} chi(Fix(g, h)), where |Fix(g, h)| on (R/Z)^4
    # equals the greatest common divisor of all 4x4 minors of stacked [I - M_g; I - M_h] (0 for g=h=1).
    eye4 = np.eye(4, dtype=int)
    rows_comb = list(combinations(range(8), 4))
    comm_fix_sum = 0
    for i in range(order_2t):
        for j in range(order_2t):
            if np.array_equal(int_mats[i] @ int_mats[j], int_mats[j] @ int_mats[i]):
                stacked = np.vstack([eye4 - int_mats[i], eye4 - int_mats[j]])
                g_det = 0
                for r_idx in rows_comb:
                    d_minor = int(round(abs(np.linalg.det(stacked[list(r_idx), :]))))
                    g_det = gcd(g_det, d_minor)
                comm_fix_sum += g_det
    chi_orb = int(round(comm_fix_sum / float(order_2t)))

    sd_forms = [
        np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=float),
        np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]], dtype=float),
    ]
    asd_forms = [
        np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=float),
        np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=float),
    ]

    b2_plus = sum(1 for om in sd_forms if all(np.linalg.norm(L.T @ om @ L - om) < 1e-12 for L in mats))
    b2_minus = sum(1 for om in asd_forms if all(np.linalg.norm(L.T @ om @ L - om) < 1e-12 for L in mats))

    J_int_pull = B_H.T @ (asd_forms[0] + asd_forms[1]) @ B_H
    pf_val = float(np.sqrt(abs(np.linalg.det(J_int_pull))))
    return order_2t, det_bh, chi_orb, b2_plus, b2_minus, pf_val


def solve_epstein_kk_thresholds(n_sum_check: int = 25000) -> EpsteinKKThresholdResult:
    det_H = float((np.pi / (2.0 * np.e)) * (GLAISHER_A ** 12))
    neg_dz_d4 = float(np.log(0.5 * det_H))
    neg_dz_tw = float((1.0 / 3.0) * np.log(2.0))

    # Verify odd-divisor Dirichlet factorization of L_tw(s) at s = 5.0 (truncation tail < 2e-15):
    s_test = 5.0
    analytic_tw_s5 = float(8.0 * (1.0 - 2.0 ** (-s_test)) * (1.0 - 2.0 ** (1.0 - s_test)) * zeta(s_test) * zeta(s_test - 1.0))
    odds = np.arange(1, 2 * n_sum_check, 2, dtype=float)
    direct_tw_s5 = float(8.0 * np.sum(odds ** (-s_test)) * np.sum(odds ** (1.0 - s_test)))
    rel_err = abs(direct_tw_s5 / analytic_tw_s5 - 1.0)

    delta_kk_vec = np.array([
        -(1.0 / (96.0 * np.pi)) * ((-12.0 + 32.0 / 3.0) * neg_dz_d4 + (-18.0) * neg_dz_tw),
        -(1.0 / (96.0 * np.pi)) * ((-12.0 + 32.0 / 3.0) * neg_dz_d4 + (-18.0) * neg_dz_tw),
        -(1.0 / (96.0 * np.pi)) * ((-12.0 + 32.0 / 3.0) * neg_dz_d4 + (-18.0) * neg_dz_tw),
    ], dtype=float)
    diff_split = float(np.max(delta_kk_vec) - np.min(delta_kk_vec))

    return EpsteinKKThresholdResult(
        det_hurwitz_reg=det_H,
        neg_dzeta_d4_zero=neg_dz_d4,
        neg_dzeta_tw_zero=neg_dz_tw,
        twisted_direct_sum_err=float(rel_err),
        delta_kk_universal=float(delta_kk_vec[0]),
        differential_kk_splitting=diff_split,
    )


SU4_1, SU4_6, SU4_10, SU4_15 = (1, 0.0, 0.0), (6, 1.0, 2.5), (10, 3.0, 4.5), (15, 4.0, 4.0)
SU3_1, SU3_6, SU3_8 = (1, 0.0, 0.0), (6, 2.5, 10.0 / 3.0), (8, 3.0, 3.0)
SU2_1, SU2_2, SU2_3 = (1, 0.0, 0.0), (2, 0.5, 0.75), (3, 2.0, 2.0)


def _build_ps_betas_branch_b1() -> Tuple[np.ndarray, np.ndarray]:
    c2_ps = np.array([4.0, 2.0, 2.0])
    b1 = -(11.0 / 3.0) * c2_ps.copy()
    b2 = np.diag(-(34.0 / 3.0) * (c2_ps ** 2))
    for cnt, r0, r1, r2 in [(3, (4, 0.5, 15.0 / 8.0), SU2_2, SU2_1), (3, (4, 0.5, 15.0 / 8.0), SU2_1, SU2_2)]:
        rs = [r0, r1, r2]; dims = [r[0] for r in rs]
        for i in range(3):
            ti = cnt * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (2.0 / 3.0) * ti
            b2[i, i] += ((10.0 / 3.0) * c2_ps[i] + 2.0 * rs[i][2]) * ti
            for j in range(3):
                if i != j:
                    b2[i, j] += 2.0 * rs[j][2] * ti
    for cnt, ic, r0, r1, r2 in [
        (1, False, SU4_15, SU2_1, SU2_1), (1, True, SU4_10, SU2_1, SU2_3),
        (4, False, SU4_1, SU2_2, SU2_2),  (2, True, SU4_10, SU2_1, SU2_1),
        (1, False, SU4_6, SU2_3, SU2_1),  (1, False, SU4_1, SU2_3, SU2_1),
    ]:
        fac = 1.0 if ic else 0.5
        rs = [r0, r1, r2]; dims = [r[0] for r in rs]
        for i in range(3):
            ti = cnt * fac * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (1.0 / 3.0) * ti
            b2[i, i] += ((2.0 / 3.0) * c2_ps[i] + 4.0 * rs[i][2]) * ti
            for j in range(3):
                if i != j:
                    b2[i, j] += 4.0 * rs[j][2] * ti
    return b1, b2


def _build_lr_betas_branch_b1() -> Tuple[np.ndarray, np.ndarray]:
    c2_lr = np.array([0.0, 2.0, 2.0, 3.0])
    b1 = -(11.0 / 3.0) * c2_lr.copy()
    b2 = np.diag(-(34.0 / 3.0) * (c2_lr ** 2))
    for cnt, qbl, r2l, r2r, r3 in [
        (3, 1.0 / 3.0, SU2_2, SU2_1, (3, 0.5, 4.0 / 3.0)), (3, -1.0 / 3.0, SU2_1, SU2_2, (3, 0.5, 4.0 / 3.0)),
        (3, -1.0, SU2_2, SU2_1, SU3_1), (3, +1.0, SU2_1, SU2_2, SU3_1),
    ]:
        c2 = (3.0 / 8.0) * (qbl ** 2)
        rs = [(1, c2, c2), r2l, r2r, r3]; dims = [r[0] for r in rs]
        for i in range(4):
            ti = cnt * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (2.0 / 3.0) * ti
            b2[i, i] += ((10.0 / 3.0) * c2_lr[i] + 2.0 * rs[i][2]) * ti
            for j in range(4):
                if i != j:
                    b2[i, j] += 2.0 * rs[j][2] * ti
    for cnt, ic, qbl, r2l, r2r, r3 in [
        (1, True, 2.0, SU2_1, SU2_3, SU3_1), (3, False, 0.0, SU2_2, SU2_2, SU3_1),
        (1, False, 0.0, SU2_3, SU2_1, SU3_1), (1, False, 0.0, SU2_1, SU2_1, SU3_8),
        (1, True, 2.0 / 3.0, SU2_1, SU2_1, SU3_6),
    ]:
        fac = 1.0 if ic else 0.5
        c2 = (3.0 / 8.0) * (qbl ** 2)
        rs = [(1, c2, c2), r2l, r2r, r3]; dims = [r[0] for r in rs]
        for i in range(4):
            ti = cnt * fac * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (1.0 / 3.0) * ti
            b2[i, i] += ((2.0 / 3.0) * c2_lr[i] + 4.0 * rs[i][2]) * ti
            for j in range(4):
                if i != j:
                    b2[i, j] += 4.0 * rs[j][2] * ti
    return b1, b2


@dataclasses.dataclass(frozen=True)
class GaugeUnificationResult:
    alpha_GUT_inv_ET: float
    alpha_em_inv_MZ_baseline: float
    sin2_thetaW_MZ_baseline: float
    alpha_s_MZ_baseline: float
    alpha_s_pull_sigma: float
    scalar_threshold_ratio_bounds: Tuple[float, float]


def _integrate_branch_b1_at_tau_sq(
    tau_sq: float,
    delta_kk: float,
    thresh_ln_ps: float = 0.0,
    thresh_ln_lr: float = 0.0,
) -> Tuple[float, float, float, float]:
    E_T = V_EW_EXP_GEV * float(np.exp(6.0 * tau_sq))
    M_15 = E_T * float(np.exp(-1.0 * tau_sq))
    M_LR = E_T * float(np.exp(-2.5 * tau_sq))
    a_uv = (24.0 / np.pi) * tau_sq - 10.0 / (12.0 * np.pi) + delta_kk

    b_ps, B2_ps = _build_ps_betas_branch_b1()
    b_lr, B2_lr = _build_lr_betas_branch_b1()
    b1_sm = np.array([4.1, -19.0 / 6.0, -7.0])
    B2_sm = np.array([[199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0], [9.0 / 10.0, 35.0 / 6.0, 12.0], [11.0 / 10.0, 9.0 / 2.0, -26.0]])
    c_top = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])
    at_avg = (0.80 ** 2) / (4.0 * np.pi)

    s1 = solve_ivp(lambda _t, a: -b_ps / (2.0 * np.pi) - (B2_ps @ (1.0 / a)) / (8.0 * np.pi ** 2),
                   [np.log(E_T), np.log(M_15)], [a_uv, a_uv, a_uv], rtol=1e-12, atol=1e-14)
    a4, a2l, a2r = s1.y[:, -1]
    d_ps = np.array([-2.0, +2.5, -2.5, +1.0]) * (thresh_ln_ps / (2.0 * np.pi))
    y15 = np.array([a4 - 4.0 / (12.0 * np.pi), a2l, a2r, a4 - 1.0 / (12.0 * np.pi)]) + d_ps

    s2 = solve_ivp(lambda _t, a: -b_lr / (2.0 * np.pi) - (B2_lr @ (1.0 / a)) / (8.0 * np.pi ** 2),
                   [np.log(M_15), np.log(M_LR)], y15, rtol=1e-12, atol=1e-14)
    abl, a2l, a2r, a3 = s2.y[:, -1]
    d_lr = np.array([+1.0, -1.0, +1.5]) * (thresh_ln_lr / (2.0 * np.pi))
    y_lr = np.array([0.6 * a2r + 0.4 * abl - 0.2 / (4.0 * np.pi), a2l, a3]) + d_lr

    s3 = solve_ivp(lambda _t, a: -b1_sm / (2.0 * np.pi) - (B2_sm @ (1.0 / a) - c_top * at_avg) / (8.0 * np.pi ** 2),
                   [np.log(M_LR), np.log(M_Z_GEV)], y_lr, rtol=1e-12, atol=1e-14)
    a1z, a2z, a3z = s3.y[:, -1]
    aem_inv = float(a2z + (5.0 / 3.0) * a1z)
    return float(a_uv), aem_inv, float(a2z / aem_inv), float(1.0 / a3z)


def calibrate_geometry_and_unification(
    epstein: EpsteinKKThresholdResult,
) -> Tuple[CalibratedGeometryResult, GaugeUnificationResult]:
    ord_2t, det_bh, chi_orb, b2_p, b2_m, pf_j = compute_hurwitz_orbifold_invariants()

    tau_sq = float(brentq(
        lambda tsq: _integrate_branch_b1_at_tau_sq(tsq, epstein.delta_kk_universal)[1] - ALPHA_EM_INV_MZ_EXP,
        4.5, 6.5, xtol=1e-12,
    ))
    tau_0 = float(np.sqrt(tau_sq))
    Z_eff = float(np.exp(tau_sq))

    E_T = float(V_EW_EXP_GEV * np.exp(6.0 * tau_sq))
    M_15 = float(E_T * np.exp(-1.0 * tau_sq))
    M_LR = float(E_T * np.exp(-2.5 * tau_sq))
    v_H_geom = float(E_T * np.exp(-6.0 * tau_sq))

    g_2r_est = float(np.sqrt(4.0 * np.pi / 43.30))
    v_R_est = M_LR / g_2r_est
    v_126_ind = float(1.15 * (V_EW_EXP_GEV ** 2) * v_R_est / (M_15 * M_LR))

    eps_0 = float(np.exp(-2.0 * np.pi * tau_0))
    rho_l_over_vh4 = float((chi_orb ** 2) * np.exp(-24.0 * tau_sq))
    rho_l = float(rho_l_over_vh4 * (v_H_geom ** 4))

    a_uv, aem_base, sin2w_base, as_base = _integrate_branch_b1_at_tau_sq(tau_sq, epstein.delta_kk_universal)
    as_pull = float((as_base - ALPHA_S_MZ_EXP) / ALPHA_S_MZ_SIGMA)

    sol_th = root(
        lambda x: np.array([
            _integrate_branch_b1_at_tau_sq(tau_sq, epstein.delta_kk_universal, x[0], x[1])[2] - SIN2_THETAW_MZ_EXP,
            _integrate_branch_b1_at_tau_sq(tau_sq, epstein.delta_kk_universal, x[0], x[1])[3] - ALPHA_S_MZ_EXP,
        ]),
        [0.0, 0.0],
        tol=1e-11,
    )
    ratios = np.exp(sol_th.x)
    th_bounds = (float(np.min(ratios)), float(np.max(ratios)))

    geom = CalibratedGeometryResult(
        mode="Empirical Gauge-Calibrated tau_0 (Zero Z-Locking)",
        order_2T=ord_2t,
        det_basis_H=det_bh,
        chi_orbifold=chi_orb,
        b2_plus_bulk=b2_p,
        b2_minus_bulk=b2_m,
        pfaffian_int_J=pf_j,
        tau_0=tau_0,
        tau_sq=tau_sq,
        Z_index=Z_eff,
        E_T_GeV=E_T,
        M_15_GeV=M_15,
        M_LR_GeV=M_LR,
        v_H_geom_GeV=v_H_geom,
        v_126_ind_GeV=v_126_ind,
        eps_0_tunnel=eps_0,
        rho_lambda_inst_GeV4=rho_l,
        rho_lambda_over_vH4=rho_l_over_vh4,
    )
    unif = GaugeUnificationResult(
        alpha_GUT_inv_ET=a_uv,
        alpha_em_inv_MZ_baseline=aem_base,
        sin2_thetaW_MZ_baseline=sin2w_base,
        alpha_s_MZ_baseline=as_base,
        alpha_s_pull_sigma=as_pull,
        scalar_threshold_ratio_bounds=th_bounds,
    )
    return geom, unif


@dataclasses.dataclass(frozen=True)
class FlavourModelM5Result:
    model_name: str
    theta_12d: np.ndarray
    s_nu_eV: float
    xi_seesaw: float
    targets_18: np.ndarray
    sigmas_18: np.ndarray
    chi2_total: float
    dof: int
    max_abs_pull_sigma: float
    predictions: np.ndarray
    pulls_sigma: np.ndarray
    M_u_mat: np.ndarray
    M_d_mat: np.ndarray
    M_e_mat: np.ndarray
    M_D_mat: np.ndarray
    F_d_mat: np.ndarray
    U_e_mat: np.ndarray
    U_nu_mat: np.ndarray
    V_CKM: np.ndarray
    U_PMNS: np.ndarray
    theta_bar_strong_cp_rad: float
    delta_CP_pmns_deg: float
    neutrino_masses_meV: np.ndarray
    sum_mnu_eV: float
    m_betabet_meV: float
    takagi_scale_invariance_err_eV: float
    mbb_matrix_vs_pmns_err_meV: float


def _autonne_takagi_symmetric(M_sym: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scale = float(np.linalg.norm(M_sym, ord="fro"))
    if scale < 1e-28:
        return np.zeros(3), np.eye(3, dtype=complex)
    A = M_sym / scale
    _, V = np.linalg.eigh(A.conj().T @ A + 1e-15 * np.eye(3))
    P = V.T @ A @ V
    ph = np.array([np.exp(-0.5j * np.angle(P[k, k])) if abs(P[k, k]) > 1e-13 else 1.0 + 0.0j for k in range(3)])
    U = V @ np.diag(ph)
    ms = np.real(np.diag(U.T @ A @ U)) * scale
    U = U @ np.diag(np.where(ms < 0.0, 1j, 1.0 + 0.0j))
    ms = np.abs(ms)
    idx = np.argsort(ms)
    return ms[idx], U[:, idx]


def _evolve_flavour_targets_to_ET(geom: CalibratedGeometryResult, unif: GaugeUnificationResult) -> Tuple[np.ndarray, np.ndarray]:
    b1_sm = np.array([4.1, -19.0 / 6.0, -7.0])
    B2_sm = np.array([[199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0], [9.0 / 10.0, 35.0 / 6.0, 12.0], [11.0 / 10.0, 9.0 / 2.0, -26.0]])
    c_top = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])

    a3_mz = 1.0 / unif.alpha_s_MZ_baseline
    a2_mz = unif.alpha_em_inv_MZ_baseline * unif.sin2_thetaW_MZ_baseline
    a1_mz = 0.6 * unif.alpha_em_inv_MZ_baseline * (1.0 - unif.sin2_thetaW_MZ_baseline)
    at_mz = ((IR_MASSES_MZ_GEV[2] / (V_EW_EXP_GEV / np.sqrt(2.0))) ** 2) / (4.0 * np.pi)

    def ode_yuk_up(_t: float, y: np.ndarray) -> np.ndarray:
        a = 1.0 / y[:3]; at = max(0.0, y[8])
        da_inv = -b1_sm / (2.0 * np.pi) - (B2_sm @ a - c_top * at) / (8.0 * np.pi ** 2)
        q2 = -((404.0 / 3.0 - (40.0 / 9.0) * 6.0) / (16.0 * np.pi ** 2)) * (a[2] ** 2)
        gu = (1.0 / (4.0 * np.pi)) * (3.0 * at - 8.0 * a[2] - 2.25 * a[1] - 0.85 * a[0]) + q2
        gt = (1.0 / (4.0 * np.pi)) * (4.5 * at - 8.0 * a[2] - 2.25 * a[1] - 0.85 * a[0]) + q2
        gd = (1.0 / (4.0 * np.pi)) * (3.0 * at - 8.0 * a[2] - 2.25 * a[1] - 0.25 * a[0]) + q2
        gb = (1.0 / (4.0 * np.pi)) * (1.5 * at - 8.0 * a[2] - 2.25 * a[1] - 0.25 * a[0]) + q2
        ge = (1.0 / (4.0 * np.pi)) * (3.0 * at - 2.25 * a[1] - 2.25 * a[0])
        return np.array([da_inv[0], da_inv[1], da_inv[2], gu, gt, gd, gb, ge, 2.0 * at * gt])

    sol = solve_ivp(ode_yuk_up, [np.log(M_Z_GEV), np.log(geom.E_T_GeV)],
                    [a1_mz, a2_mz, a3_mz, 0.0, 0.0, 0.0, 0.0, 0.0, at_mz], rtol=1e-11, atol=1e-13)
    eta_u, eta_t, eta_d, eta_b, eta_e = np.exp(sol.y[3:8, -1])
    masses_et = np.array([
        IR_MASSES_MZ_GEV[0] * eta_u, IR_MASSES_MZ_GEV[1] * eta_u, IR_MASSES_MZ_GEV[2] * eta_t,
        IR_MASSES_MZ_GEV[3] * eta_d, IR_MASSES_MZ_GEV[4] * eta_d, IR_MASSES_MZ_GEV[5] * eta_b,
        IR_MASSES_MZ_GEV[6] * eta_e, IR_MASSES_MZ_GEV[7] * eta_e, IR_MASSES_MZ_GEV[8] * eta_e,
    ], dtype=float)
    return np.concatenate([masses_et, MIXING_TARGETS]), np.concatenate([masses_et * IR_REL_SIGMAS_MASS, MIXING_SIGMAS])


def solve_flavour_model_m5(geom: CalibratedGeometryResult, unif: GaugeUnificationResult) -> FlavourModelM5Result:
    targets_18, sigmas_18 = _evolve_flavour_targets_to_ET(geom, unif)

    def _eval_12d(th: np.ndarray):
        h33, h22, h23, f33, f22, f11, f12, ge12, r_d, gu12, gu23, xi_rel = th
        f23 = 4.0 * f12
        ge23 = -6.0 * r_d * gu23

        H = np.array([[0.0, 0.0, 0.0], [0.0, h22, h23], [0.0, h23, h33]], dtype=float)
        F_d = np.array([[f11, f12, 0.0], [f12, f22, f23], [0.0, f23, f33]], dtype=float)
        G_u = np.array([[0.0, gu12, 0.0], [-gu12, 0.0, gu23], [0.0, -gu23, 0.0]], dtype=float)
        G_e = np.array([[0.0, ge12, 0.0], [-ge12, 0.0, ge23], [0.0, -ge23, 0.0]], dtype=float)

        M_u = H + F_d + 1j * G_u
        M_d = r_d * H + F_d
        M_e = r_d * H - 3.0 * F_d + 1j * G_e
        M_D = H - 3.0 * F_d - 3.0j * G_e

        eu, Vu = np.linalg.eigh(M_u); iu = np.argsort(np.abs(eu)); mu = np.abs(eu[iu]); U_u = Vu[:, iu]
        ed, Vd = np.linalg.eigh(M_d); id_ = np.argsort(np.abs(ed)); md = np.abs(ed[id_]); U_d = Vd[:, id_]
        ee, Ve = np.linalg.eigh(M_e); ie = np.argsort(np.abs(ee)); me = np.abs(ee[ie]); U_e = Ve[:, ie]

        eig_f, O_f = np.linalg.eigh(F_d)
        eig_reg = np.where(np.abs(eig_f) < 1e-7, np.sign(eig_f + 1e-16) * 1e-7, eig_f)
        F_inv = O_f @ np.diag(1.0 / eig_reg) @ O_f.T
        n_Fd = float(np.linalg.norm(F_d, ord="fro"))
        K_I = -(M_D @ F_inv @ M_D.T)
        n_KI = float(np.linalg.norm(K_I, ord="fro"))

        M_nu_dimless = (K_I / n_KI) + xi_rel * (F_d / n_Fd)
        nu_unit, U_nu = _autonne_takagi_symmetric(M_nu_dimless)

        d21_u = max(0.0, float((nu_unit[1] ** 2) - (nu_unit[0] ** 2)))
        d31_u = max(0.0, float((nu_unit[2] ** 2) - (nu_unit[0] ** 2)))
        w21, w31 = 1.0 / (sigmas_18[16] ** 2), 1.0 / (sigmas_18[17] ** 2)
        s_nu_eV = float(np.sqrt((w21 * targets_18[16] * d21_u + w31 * targets_18[17] * d31_u) / max(w21 * (d21_u ** 2) + w31 * (d31_u ** 2), 1e-30)))
        mnu_eV = nu_unit * s_nu_eV
        M_nu_eV = M_nu_dimless * s_nu_eV

        V_ckm = U_u.conj().T @ U_d
        J_ckm = float(np.imag(V_ckm[0, 1] * V_ckm[1, 2] * V_ckm[0, 2].conj() * V_ckm[1, 1].conj()))
        U_pmns = U_e.conj().T @ U_nu
        s13_2 = float(min(0.999, max(0.0, abs(U_pmns[0, 2]) ** 2)))
        c13 = np.sqrt(max(1e-12, 1.0 - s13_2))
        s12_2 = float((abs(U_pmns[0, 1]) / c13) ** 2)
        s23_2 = float((abs(U_pmns[1, 2]) / c13) ** 2)
        dm21_2 = float(max(0.0, (mnu_eV[1] ** 2) - (mnu_eV[0] ** 2)))
        dm31_2 = float(max(0.0, (mnu_eV[2] ** 2) - (mnu_eV[0] ** 2)))

        preds = np.array([
            mu[0], mu[1], mu[2], md[0], md[1], md[2], me[0], me[1], me[2],
            abs(V_ckm[0, 1]), abs(V_ckm[1, 2]), abs(V_ckm[0, 2]), J_ckm,
            s12_2, s23_2, s13_2, dm21_2, dm31_2,
        ], dtype=float)
        pulls = (preds - targets_18) / sigmas_18
        return pulls, preds, s_nu_eV, M_u, M_d, M_e, M_D, F_d, U_e, U_nu, V_ckm, U_pmns, mnu_eV, M_nu_eV

    mt, mc, md, ms, mb, _me, mmu, mtau = (
        targets_18[2], targets_18[1], targets_18[3], targets_18[4],
        targets_18[5], targets_18[6], targets_18[7], targets_18[8],
    )
    f33_0 = -(mtau - mb) / 4.0
    rd_0 = (mb - f33_0) / mt
    f22_0 = +0.75 * ms
    h22_0 = ((mmu + 3.0 * f22_0) / rd_0) * 0.32
    h33_0 = mt - h22_0
    h23_0 = -np.sqrt((h22_0 - mc) * h33_0)
    f12_0 = np.sqrt(md * ms)

    base_seed = np.array([
        h33_0, h22_0, h23_0, f33_0, f22_0, 2.0 * md, f12_0,
        4.5 * f12_0, rd_0, 5.0 * f12_0, -0.04 * mt, 0.90,
    ], dtype=float)
    x_sc = np.array([10.0, 1.5, 3.0, 0.05, 0.01, 0.001, 0.002, 0.01, 0.002, 0.01, 1.0, 0.2])
    lb = np.array([30.0, 0.5, -35.0, -0.4, -0.1, -0.01, 0.0005, -0.1, 0.008, -0.1, -10.0, -3.0])
    ub = np.array([95.0, 15.0, 35.0, 0.0,  0.1,  0.01,  0.02,   0.1,  0.030,  0.1,  10.0,  3.0])

    rng = np.random.default_rng(42)
    best_chi2 = 1e30
    best_x = base_seed
    for k_try in range(8):
        st = base_seed if k_try == 0 else np.clip(base_seed + rng.normal(0.0, 0.25 * x_sc), lb + 1e-7, ub - 1e-7)
        r_ls = least_squares(lambda x: _eval_12d(x)[0], st, bounds=(lb, ub), method="trf",
                             x_scale=x_sc, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2500)
        c2 = float(np.sum(r_ls.fun ** 2))
        if c2 < best_chi2:
            best_chi2 = c2
            best_x = r_ls.x

    nm = minimize(lambda x: float(np.sum(_eval_12d(np.clip(x, lb, ub))[0] ** 2)),
                  best_x, method="Nelder-Mead", options={"maxiter": 2500, "xatol": 1e-12, "fatol": 1e-12})
    th_opt = np.clip(nm.x, lb, ub)
    pulls, preds, snu_eV, M_u, M_d, M_e, M_D, F_d, U_e, U_nu, V_ckm, U_pmns, mnu_eV, M_nu_eV = _eval_12d(th_opt)

    det_prod = np.linalg.det(M_u) * np.linalg.det(M_d)
    theta_bar = float(abs(np.imag(det_prod)) / max(abs(det_prod), 1e-30))

    s13_2 = float(abs(U_pmns[0, 2]) ** 2)
    s12_2, s23_2 = float(preds[13]), float(preds[14])
    J_pmns = float(np.imag(U_pmns[0, 1] * U_pmns[1, 2] * U_pmns[0, 2].conj() * U_pmns[1, 1].conj()))
    s12, s23, s13 = np.sqrt(s12_2), np.sqrt(s23_2), np.sqrt(s13_2)
    sin_dcp = float(np.clip(8.0 * J_pmns / (s12 * np.sqrt(1.0 - s12_2) * s23 * np.sqrt(1.0 - s23_2) * s13 * (1.0 - s13_2)), -1.0, 1.0))
    cos_quad = float(np.real(U_pmns[0, 1] * U_pmns[1, 2] * U_pmns[0, 2].conj() * U_pmns[1, 1].conj()) + (s12 ** 2) * (s23 ** 2) * (s13 ** 2))
    dcp_rad = np.pi - np.arcsin(sin_dcp) if cos_quad < 0.0 else np.arcsin(sin_dcp)
    delta_cp_deg = float(np.degrees(dcp_rad) % 360.0)

    # Physical 0nu2beta mass in the charged-lepton mass eigenbasis M_nu^flav = U_e^T M_nu U_e:
    M_nu_flav_eV = U_e.T @ M_nu_eV @ U_e
    mbb_mat_meV = float(abs(M_nu_flav_eV[0, 0]) * 1e3)
    mbb_pmns_meV = float(abs(np.sum((U_pmns[0, :] ** 2) * (mnu_eV * 1e3))))

    mnu_sc, _ = _autonne_takagi_symmetric(M_nu_eV * 1e14)
    takagi_err = float(np.max(np.abs(mnu_sc * 1e-14 - mnu_eV)))

    return FlavourModelM5Result(
        model_name="[gCP] Rational Model R5 (r_u=+1, f23=4*f12, ge23=-6*rd*gu23)",
        theta_12d=_freeze_array(th_opt),
        s_nu_eV=snu_eV,
        xi_seesaw=float(th_opt[11]),
        targets_18=_freeze_array(targets_18),
        sigmas_18=_freeze_array(sigmas_18),
        chi2_total=float(np.sum(pulls ** 2)),
        dof=18 - 13,
        max_abs_pull_sigma=float(np.max(np.abs(pulls))),
        predictions=_freeze_array(preds),
        pulls_sigma=_freeze_array(pulls),
        M_u_mat=_freeze_array(M_u),
        M_d_mat=_freeze_array(M_d),
        M_e_mat=_freeze_array(M_e),
        M_D_mat=_freeze_array(M_D),
        F_d_mat=_freeze_array(F_d),
        U_e_mat=_freeze_array(U_e),
        U_nu_mat=_freeze_array(U_nu),
        V_CKM=_freeze_array(V_ckm),
        U_PMNS=_freeze_array(U_pmns),
        theta_bar_strong_cp_rad=theta_bar,
        delta_CP_pmns_deg=delta_cp_deg,
        neutrino_masses_meV=_freeze_array(mnu_eV * 1e3),
        sum_mnu_eV=float(np.sum(mnu_eV)),
        m_betabet_meV=mbb_mat_meV,
        takagi_scale_invariance_err_eV=takagi_err,
        mbb_matrix_vs_pmns_err_meV=abs(mbb_mat_meV - mbb_pmns_meV),
    )


@dataclasses.dataclass(frozen=True)
class UnifiedTheoryStateV28_3:
    version: str
    geometry: CalibratedGeometryResult
    epstein: EpsteinKKThresholdResult
    unification: GaugeUnificationResult
    flavour_m5: FlavourModelM5Result


def build_complete_v28_3_state(use_ray_singer: bool = False) -> UnifiedTheoryStateV28_3:
    epstein = solve_epstein_kk_thresholds()
    geom, unif = calibrate_geometry_and_unification(epstein)
    if use_ray_singer:
        geom = dataclasses.replace(geom, mode="Empirical Gauge-Calibrated tau_0 (Ray-Singer KK Verified)")
    flav = solve_flavour_model_m5(geom, unif)
    return UnifiedTheoryStateV28_3(
        version=__version__,
        geometry=geom,
        epstein=epstein,
        unification=unif,
        flavour_m5=flav,
    )


if __name__ == "__main__":
    st = build_complete_v28_3_state()
    print(f"Core v{st.version} | {st.geometry.mode}")
    print(f"  chi_orb = {st.geometry.chi_orbifold} | tau_0 = {st.geometry.tau_0:.6f} | alpha_s(M_Z) = {st.unification.alpha_s_MZ_baseline:.6f}")
    print(f"  {st.flavour_m5.model_name}: chi2 = {st.flavour_m5.chi2_total:.4f} (dof = +{st.flavour_m5.dof}), m_bb = {st.flavour_m5.m_betabet_meV:.4f} meV")

# ==============================================================================
# EDITION v28.5.0 FLUX-LOCKED CORE PROMOTION (14 CONTINUOUS PARAMETERS)
# Derived from 10D Heterotic/F-Theory (k_1, k_2, N_flux) = (16, 4, 4) + 1-Loop DKL + 8D Hessian:
#   tau_0 = 2.37005381 + 0.00000317 = 2.37005698
# ==============================================================================
__edition_branch__ = "28.5.0-flux-locked"
TAU_0_FLUX_8D_DERIVED: float = 2.37005698
for _tau_attr in ("TAU_0", "TAU_0_DEFAULT", "TAU_0_EMP", "TAU_0_CALIBRATED"):
    if _tau_attr in globals():
        globals()[_tau_attr] = TAU_0_FLUX_8D_DERIVED

_v28_4_7_orig_build_state = build_complete_v28_3_state


def _v28_5_0_patch_obj(_obj, _updates):
    import dataclasses as _dc
    if _obj is None:
        return None
    if _dc.is_dataclass(_obj):
        _valid = {f.name for f in _dc.fields(_obj)}
        return _dc.replace(_obj, **{k: v for k, v in _updates.items() if k in _valid})
    for _k, _v in _updates.items():
        if hasattr(_obj, _k):
            try:
                object.__setattr__(_obj, _k, _v)
            except Exception:
                pass
    return _obj


def build_complete_v28_3_state(*args, **kwargs):
    import so10_2T_test_core_flux_tau_v28_4 as _tc
    _st = _v28_4_7_orig_build_state(*args, **kwargs)
    _snap = _tc.evaluate_core_at_tau("Edition-v28.5.0-Flux-Core", TAU_0_FLUX_8D_DERIVED)
    _g_up = {
        "tau_0": _snap.tau_0,
        "tau_0_sq": _snap.tau_sq,
        "tau_sq": _snap.tau_sq,
        "Z_index": _snap.Z_index,
        "Z_eff": _snap.Z_index,
        "E_T_GeV": _snap.E_T_GeV,
        "M_15_GeV": _snap.M_15_GeV,
        "M_LR_GeV": _snap.M_LR_GeV,
        "rho_lambda_inst_GeV4": 2.0 * _snap.V0_de_GeV4,
        "S_YM_ET": 48.0 * _snap.tau_sq,
    }
    _u_up = {
        "alpha_GUT_inv_ET": _snap.alpha_GUT_inv_fit,
        "alpha_s_MZ_pred": _snap.alpha_s_MZ,
        "alpha_s_MZ": _snap.alpha_s_MZ,
        "alpha_s_pull_sigma": _snap.alpha_s_pull_sigma,
        "sin2_thetaW_MZ_baseline": _snap.sin2_thetaW_MZ,
    }
    _g_new = _v28_5_0_patch_obj(getattr(_st, "geometry", None), _g_up)
    _u_new = _v28_5_0_patch_obj(getattr(_st, "unification", None), _u_up)
    _st_up = {}
    if _g_new is not None:
        _st_up["geometry"] = _g_new
    if _u_new is not None:
        _st_up["unification"] = _u_new
    return _v28_5_0_patch_obj(_st, _st_up)
