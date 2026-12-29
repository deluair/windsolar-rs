#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle & benchmark for windsolar-rs.

Implements from primary literature (zero calls to Rust):
  - Duffie & Beckman (2013) / Spencer (1971) solar zenith, azimuth, EoT, Kasten-Young AM
  - Erbs, Klein & Duffie (1982) and Maxwell (1987) NREL DISC decomposition
  - Hay & Davies (1980) anisotropic plane-of-array (POA) irradiance
  - Dobos (2014) NREL PVWatts v5 cell temp, DC output, inverter efficiency & clipping
  - 2-parameter Weibull MLE via scipy.optimize.brentq (parity oracle) & vectorized
    log-space Newton-Raphson (scale benchmark), cross-checked vs scipy.stats.weibull_min
  - IEC 61400-12-1 cubic-spline turbine power curve via scipy.interpolate.CubicSpline
  - Jensen (1983) / Katic (1986) wake-loss array efficiency with exact circle overlap
  - Hirth (2013) capacity factor, capture price, value factor & covariance decomposition
  - 30-year Circular Block Bootstrap (O(1) doubled prefix sums) with Type-7 quantiles & CVaR

Measures wall-clock ms (cold + median of 3 warm runs for scale) and peak RSS MB,
writing benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.interpolate import CubicSpline

# Physical constants matching docs/MATH_SPEC.md
SOLAR_CONSTANT_W_M2 = 1367.0
STD_PRESSURE_PA = 101_325.0
STD_AIR_DENSITY_KG_M3 = 1.225
DRY_AIR_GAS_CONSTANT = 287.058
DEFAULT_MIN_COS_ZENITH = 0.065
DEFAULT_RB_MAX_ZENITH_DEG = 85.0
PVWATTS_T_REF_C = 25.0
PVWATTS_G_REF_W_M2 = 1000.0
PVWATTS_INV_EFF_REF = 0.9637
JENSEN_WAKE_DECAY_ONSHORE = 0.075

# Default NREL-3.4MW-130 turbine specification (matches CLI default)
TURBINE_RATED_KW = 3400.0
TURBINE_ROTOR_D_M = 130.0
TURBINE_HUB_H_M = 110.0
TURBINE_CUT_IN = 3.0
TURBINE_CUT_OUT = 25.0
TURBINE_KNOTS_V = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 15.0, 25.0], dtype=np.float64)
TURBINE_KNOTS_P = np.array(
    [0.0, 180.0, 420.0, 780.0, 1280.0, 1920.0, 2650.0, 3200.0, 3400.0, 3400.0, 3400.0],
    dtype=np.float64,
)
TURBINE_CT = 0.8
ANEMOMETER_HEIGHT_M = 10.0
SHEAR_ALPHA = 1.0 / 7.0


def peak_rss_mb() -> float:
    """Returns process peak RSS in MiB (Linux ru_maxrss is KiB; macOS is bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def standard_pressure_pa(elevation_m: np.ndarray | float) -> np.ndarray | float:
    return STD_PRESSURE_PA * np.power(1.0 - 2.25577e-5 * elevation_m, 5.25588)


def wrap_neg_pi_to_pi(angle_rad: np.ndarray) -> np.ndarray:
    two_pi = 2.0 * math.pi
    w = ((angle_rad + math.pi) % two_pi) - math.pi
    return np.where(w <= -math.pi, math.pi, w)


def build_turbine_spline() -> CubicSpline:
    return CubicSpline(TURBINE_KNOTS_V, TURBINE_KNOTS_P, bc_type="natural")


def eval_turbine_kw(
    spline: CubicSpline, v_hub: np.ndarray, air_density: np.ndarray
) -> np.ndarray:
    v_eq = v_hub * np.cbrt(air_density / STD_AIR_DENSITY_KG_M3)
    in_env = (v_eq >= TURBINE_CUT_IN) & (v_eq <= TURBINE_CUT_OUT)
    out = np.zeros_like(v_eq, dtype=np.float64)
    if np.any(in_env):
        vals = spline(v_eq[in_env])
        out[in_env] = np.clip(vals, 0.0, TURBINE_RATED_KW)
    return out


# ---------------------------------------------------------------------------
# Vectorized Solar Physics (Spencer 1971, Erbs 1982, DISC 1987, Hay-Davies 1980, PVWatts v5)
# ---------------------------------------------------------------------------

def solar_physics_vectorized(
    doy: np.ndarray,
    hour_utc: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    elev_m: np.ndarray,
    ghi: np.ndarray,
    temp_air_c: np.ndarray,
    wind_speed_m_s: np.ndarray,
    capacity_mw: np.ndarray,
    tilt_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    model: str = "erbs",
    albedo: float = 0.2,
    dc_ac_ratio: float = 1.20,
    inv_eff_nom: float = 0.96,
    gamma_pdc: float = -0.0047,
    loss_frac: float = 0.1408,
    need_details: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluates solar position, decomposition, Hay-Davies POA, and PVWatts v5 for arbitrary broadcast shapes."""
    pressure_pa = standard_pressure_pa(elev_m) if (need_details or model == "disc") else None

    b = (2.0 * math.pi / 365.0) * (doy - 1.0 + (hour_utc - 12.0) / 24.0)
    sin_b = np.sin(b)
    cos_b = np.cos(b)
    sin_2b = np.sin(2.0 * b)
    cos_2b = np.cos(2.0 * b)
    sin_3b = np.sin(3.0 * b)
    cos_3b = np.cos(3.0 * b)

    e0 = (
        1.000110
        + 0.034221 * cos_b
        + 0.001280 * sin_b
        + 0.000719 * cos_2b
        + 0.000077 * sin_2b
    )
    g_on = SOLAR_CONSTANT_W_M2 * e0

    dec = (
        0.006918
        - 0.399912 * cos_b
        + 0.070257 * sin_b
        - 0.006758 * cos_2b
        + 0.000907 * sin_2b
        - 0.002697 * cos_3b
        + 0.001480 * sin_3b
    )
    eot = 229.18 * (
        0.000075
        + 0.001868 * cos_b
        - 0.032077 * sin_b
        - 0.014615 * cos_2b
        - 0.04089 * sin_2b
    )

    tst = 60.0 * hour_utc + 4.0 * lon_deg + eot
    omega = wrap_neg_pi_to_pi((math.pi / 180.0) * (tst / 4.0 - 180.0))

    phi = np.radians(lat_deg)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    sin_dec = np.sin(dec)
    cos_dec = np.cos(dec)
    sin_omega = np.sin(omega)
    cos_omega = np.cos(omega)

    cos_z = np.clip(sin_phi * sin_dec + cos_phi * cos_dec * cos_omega, -1.0, 1.0)
    if need_details or model == "disc":
        zenith_rad = np.arccos(cos_z)
        zenith_deg = np.degrees(zenith_rad)
        sin_z = np.sin(zenith_rad)
    else:
        zenith_deg = None
        sin_z = np.sqrt(np.maximum(0.0, 1.0 - cos_z * cos_z))

    y_s = -cos_dec * sin_omega
    x_s = cos_phi * sin_dec - sin_phi * cos_dec * cos_omega
    beta = np.radians(tilt_deg)
    sin_beta = np.sin(beta)
    cos_beta = np.cos(beta)
    gamma_p = np.radians(azimuth_deg)

    if need_details:
        az_rad = np.where(
            np.hypot(x_s, y_s) < 1e-15,
            math.pi,
            np.arctan2(y_s, x_s) % (2.0 * math.pi),
        )
        az_deg = np.degrees(az_rad)
        cos_az_diff = np.cos(az_rad - gamma_p)
    else:
        az_deg = None
        r2 = x_s * x_s + y_s * y_s
        sin_gp = np.sin(gamma_p)
        cos_gp = np.cos(gamma_p)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_az_diff = np.where(
                r2 < 1e-30,
                -cos_gp,
                (x_s * cos_gp + y_s * sin_gp) / np.sqrt(np.where(r2 < 1e-30, 1.0, r2)),
            )

    # Kasten & Young (1989) air mass (computed only when requested or needed by DISC)
    am_rel = None
    am_abs = None
    day_z = None
    if need_details or model == "disc":
        day_z = zenith_deg < 90.0
        am_rel = np.full(zenith_deg.shape, np.nan, dtype=np.float64)
        am_abs = np.full(zenith_deg.shape, np.nan, dtype=np.float64)
        if np.any(day_z):
            zd = zenith_deg[day_z]
            cz = cos_z[day_z]
            amr = 1.0 / (cz + 0.50572 * np.power(96.07995 - zd, -1.6364))
            am_rel[day_z] = amr
            p_b = np.broadcast_to(pressure_pa, zenith_deg.shape)[day_z] if np.ndim(pressure_pa) > 0 else pressure_pa
            am_abs[day_z] = amr * (p_b / STD_PRESSURE_PA)

    # GHI decomposition
    active = (ghi > 0.0) & (cos_z > 0.0)
    mu = np.maximum(cos_z, DEFAULT_MIN_COS_ZENITH)
    kt = np.where(active, np.clip(ghi / (g_on * mu), 0.0, 1.0), 0.0)

    if model == "erbs":
        kd_poly = np.where(
            kt <= 0.22,
            1.0 - 0.09 * kt,
            np.where(
                kt <= 0.80,
                0.9511 + kt * (-0.1604 + kt * (4.388 + kt * (-16.638 + 12.336 * kt))),
                0.165,
            ),
        )
        dhi_init = kd_poly * ghi
        dni_raw = (ghi - dhi_init) / mu
        capped = dni_raw > g_on
        dni = np.where(
            active,
            np.where(capped, g_on, dni_raw),
            0.0,
        )
        dhi = np.where(
            active,
            np.where(capped, np.maximum(0.0, ghi - g_on * cos_z), dhi_init),
            0.0,
        )
    elif model == "disc":
        active_d = active & day_z
        am_safe = np.where(active_d, am_abs, 1.0)
        am_poly = np.minimum(am_safe, 12.0)
        k_nc = 0.866 + am_poly * (
            -0.122 + am_poly * (0.0121 + am_poly * (-0.000653 + 0.0000144 * am_poly))
        )
        low_kt = kt <= 0.60
        a = np.where(
            low_kt,
            0.512 + kt * (-1.56 + kt * (2.286 - 2.222 * kt)),
            -5.743 + kt * (21.77 + kt * (-27.49 + 11.56 * kt)),
        )
        b_c = np.where(
            low_kt,
            0.370 + 0.962 * kt,
            41.40 + kt * (-118.5 + kt * (66.05 + 31.90 * kt)),
        )
        c = np.where(
            low_kt,
            -0.280 + kt * (0.932 - 2.048 * kt),
            -47.01 + kt * (184.2 + kt * (-222.0 + 73.81 * kt)),
        )
        delta_kn = a + b_c * np.exp(c * am_safe)
        kn = np.maximum(0.0, k_nc - delta_kn)
        dni = np.where(active_d, np.minimum(g_on * kn, ghi / mu), 0.0)
        dhi = np.where(active_d, np.maximum(0.0, ghi - dni * cos_z), 0.0)
    else:
        raise ValueError(f"unknown decomposition model: {model}")

    # Hay & Davies (1980) POA
    cos_aoi = np.clip(cos_z * cos_beta + sin_z * sin_beta * cos_az_diff, -1.0, 1.0)
    aoi_deg = np.degrees(np.arccos(cos_aoi)) if need_details else None
    cos_aoi_pos = np.maximum(cos_aoi, 0.0)

    poa_direct = np.where(cos_z > 0.0, dni * cos_aoi_pos, 0.0)
    ai = np.clip(dni / g_on, 0.0, 1.0)
    cos_z_cap = math.cos(math.radians(DEFAULT_RB_MAX_ZENITH_DEG))
    rb = np.where(cos_z > 0.0, cos_aoi_pos / np.maximum(cos_z, cos_z_cap), 0.0)
    poa_sky = dhi * (ai * rb + (1.0 - ai) * 0.5 * (1.0 + cos_beta))
    poa_ground = ghi * albedo * 0.5 * (1.0 - cos_beta)
    poa_global = poa_direct + poa_sky + poa_ground

    # PVWatts v5 thermal, DC & inverter clipping AC power
    t_mod = poa_global * np.exp(-3.56 + (-0.0750) * wind_speed_m_s) + temp_air_c
    t_cell = t_mod + (poa_global / PVWATTS_G_REF_W_M2) * 3.0

    dc_cap_kw = capacity_mw * 1000.0 * dc_ac_ratio
    p_dc = np.maximum(
        0.0,
        (poa_global / PVWATTS_G_REF_W_M2)
        * dc_cap_kw
        * (1.0 + gamma_pdc * (t_cell - PVWATTS_T_REF_C)),
    )
    p_dc_net = p_dc * (1.0 - loss_frac)

    p_ac0 = dc_cap_kw / dc_ac_ratio
    p_dc0_inv = p_ac0 / inv_eff_nom
    zeta = p_dc_net / p_dc0_inv

    with np.errstate(divide="ignore", invalid="ignore"):
        eta = (inv_eff_nom / PVWATTS_INV_EFF_REF) * (-0.0162 * zeta - 0.0059 / zeta + 0.9858)
        mid = (zeta > 0.0) & (zeta < 1.0) & (eta > 0.0)
        high = zeta >= 1.0
        p_ac = np.where(high, p_ac0, np.where(mid, eta * p_dc_net, 0.0))
        p_clip = np.where(high, p_ac0 * (zeta - 1.0), 0.0)

    if not need_details:
        return {
            "poa_global_w_m2": poa_global,
            "p_ac_kw": p_ac,
            "clipped_kw": p_clip,
        }

    return {
        "zenith_deg": zenith_deg,
        "azimuth_deg": az_deg,
        "air_mass_relative": am_rel,
        "air_mass_absolute": am_abs,
        "dni_w_m2": dni,
        "dhi_w_m2": dhi,
        "poa_global_w_m2": poa_global,
        "aoi_deg": aoi_deg,
        "cell_temp_c": t_cell,
        "p_dc_kw": p_dc,
        "p_ac_kw": p_ac,
        "clipped_kw": p_clip,
    }


# ---------------------------------------------------------------------------
# Wind Physics: Weibull MLE, Cubic-Spline Power Curve, Jensen/Katic Wake
# ---------------------------------------------------------------------------

def _weibull_score_scalar(log_k: float, shifted_x: np.ndarray, mean_sx: float) -> float:
    k = math.exp(log_k)
    u = np.exp(k * shifted_x)
    w_tot = float(u.sum())
    mu = float(np.dot(u, shifted_x)) / w_tot
    return math.exp(-log_k) + mean_sx - mu


def fit_weibull_mle_brentq(speeds: np.ndarray, calm_threshold: float | None = None) -> dict[str, Any]:
    """Independent 2-parameter Weibull MLE using scipy.optimize.brentq to machine precision."""
    if calm_threshold is not None:
        pos = speeds[speeds > calm_threshold]
        n_calm = int(speeds.size - pos.size)
    else:
        if np.any(speeds <= 0.0):
            raise ValueError("non-positive wind speed under RejectNonPositive")
        pos = speeds
        n_calm = 0

    n = int(pos.size)
    log_v = np.log(pos)
    max_x = float(log_v.max())
    sum_x = float(log_v.sum())
    shifted_x = log_v - max_x
    mean_sx = float(shifted_x.mean())

    k0 = math.pi / (math.sqrt(6.0) * float(log_v.std(ddof=1)))
    lo = math.log(k0)
    hi = lo
    val = _weibull_score_scalar(lo, shifted_x, mean_sx)
    if val > 0.0:
        while _weibull_score_scalar(hi, shifted_x, mean_sx) > 0.0:
            lo = hi
            hi += 1.0
    elif val < 0.0:
        while _weibull_score_scalar(lo, shifted_x, mean_sx) < 0.0:
            hi = lo
            lo -= 1.0

    log_k = optimize.brentq(
        _weibull_score_scalar, lo, hi, args=(shifted_x, mean_sx), xtol=1e-15, rtol=1e-15, maxiter=200
    )
    k = math.exp(log_k)
    u = np.exp(k * shifted_x)
    w_tot = float(u.sum())
    ln_c = max_x + math.log(w_tot / n) / k
    c = math.exp(ln_c)

    z = u * (n / w_tot)
    delta = log_v - ln_c
    i_kk = n / (k * k) + float(np.sum(z * delta * delta))
    i_kc = -(k / c) * float(np.sum(z * delta))
    i_cc = (n * k * k) / (c * c)
    det = i_kk * i_cc - i_kc * i_kc
    se_k = math.sqrt(i_cc / det)
    se_c = math.sqrt(i_kk / det)
    cov_kc = -i_kc / det

    ll = n * math.log(k) - n * k * ln_c + (k - 1.0) * sum_x - n
    aic = 4.0 - 2.0 * ll
    bic = 2.0 * math.log(n) - 2.0 * ll
    bias_k = k * (n - 2.0) / (n - 0.68) if n >= 3 else k
    g1 = float(special.gamma(1.0 + 1.0 / k))
    g2 = float(special.gamma(1.0 + 2.0 / k))
    g3 = float(special.gamma(1.0 + 3.0 / k))

    return {
        "n_valid": n,
        "n_censored_calm": n_calm,
        "shape_k": k,
        "scale_c": c,
        "bias_corrected_k": bias_k,
        "std_err_k": se_k,
        "std_err_c": se_c,
        "cov_kc": cov_kc,
        "log_likelihood": ll,
        "aic": aic,
        "bic": bic,
        "mean_speed": c * g1,
        "variance": max(0.0, c * c * (g2 - g1 * g1)),
        "mean_power_density_w_m2": 0.5 * STD_AIR_DENSITY_KG_M3 * (c ** 3) * g3,
    }


def fit_weibull_mle_matrix_nr(
    speeds_mat: np.ndarray, max_iter: int = 100, tol_grad: float = 1e-13, tol_step: float = 1e-13
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2-parameter Weibull MLE across (n_sites, n_hours) via log-space Newton-Raphson.

    Matches Rust's NewtonConfig defaults (max_iter=100, tol_grad=1e-13, tol_step=1e-13).
    """
    log_v = np.log(speeds_mat)
    max_x = np.max(log_v, axis=1, keepdims=True)
    sx = log_v - max_x
    mean_sx = np.mean(sx, axis=1)
    std_x = np.std(log_v, axis=1, ddof=1)
    theta = np.clip(np.log(math.pi / (math.sqrt(6.0) * std_x)), -700.0, 700.0)

    converged = False
    for _ in range(max_iter):
        k = np.exp(theta)
        u = np.exp(k[:, None] * sx)
        w = np.sum(u, axis=1)
        mu = np.sum(u * sx, axis=1) / w
        inv_k = np.exp(-theta)
        h = inv_k + mean_sx - mu
        diff = sx - mu[:, None]
        var = np.sum(u * diff * diff, axis=1) / w
        hp = -inv_k - k * var
        step = np.clip(h / hp, -2.0, 2.0)
        next_theta = np.clip(theta - step, -700.0, 700.0)
        k_next = np.exp(next_theta)
        step_ok = np.all(np.abs(k_next - k) <= tol_step * (1.0 + k))
        theta = next_theta
        if float(np.max(np.abs(h))) <= tol_grad and step_ok:
            converged = True
            break

    if not converged:
        k_chk = np.exp(theta)
        u_chk = np.exp(k_chk[:, None] * sx)
        w_chk = np.sum(u_chk, axis=1)
        mu_chk = np.sum(u_chk * sx, axis=1) / w_chk
        res = float(np.max(np.abs(np.exp(-theta) + mean_sx - mu_chk)))
        if res > tol_grad:
            raise RuntimeError(f"fit_weibull_mle_matrix_nr failed to converge (max |h| = {res:.3e})")

    k = np.exp(theta)
    u = np.exp(k[:, None] * sx)
    w_mean = np.mean(u, axis=1)
    c = np.exp(max_x[:, 0] + np.log(w_mean) / k)
    return k, c


def circle_overlap_fraction_vec(r1: float, r2: np.ndarray, d: np.ndarray) -> np.ndarray:
    inv_area = 1.0 / (math.pi * r1 * r1)
    no_ov = d >= (r1 + r2)
    full_ov = d <= np.abs(r1 - r2)
    out = np.zeros_like(d, dtype=np.float64)
    if np.any(full_ov):
        r_min = np.minimum(r1, r2[full_ov])
        out[full_ov] = np.clip(math.pi * r_min * r_min * inv_area, 0.0, 1.0)
    part = (~no_ov) & (~full_ov)
    if np.any(part):
        rp = r2[part]
        dp = d[part]
        r1_sq = r1 * r1
        r2_sq = rp * rp
        d_sq = dp * dp
        c1 = np.clip((d_sq + r1_sq - r2_sq) / (2.0 * dp * r1), -1.0, 1.0)
        c2 = np.clip((d_sq + r2_sq - r1_sq) / (2.0 * dp * rp), -1.0, 1.0)
        lam = np.maximum(0.0, (-dp + r1 + rp) * (dp + r1 - rp) * (dp - r1 + rp) * (dp + r1 + rp))
        area = r1_sq * np.arccos(c1) + r2_sq * np.arccos(c2) - 0.5 * np.sqrt(lam)
        out[part] = np.clip(area * inv_area, 0.0, 1.0)
    return out


def evaluate_farm_wake_vectorized(
    coords: np.ndarray,
    v_hub: np.ndarray,
    wind_dir_deg: np.ndarray,
    air_density: np.ndarray,
    spline: CubicSpline,
    wake_decay_k: float = JENSEN_WAKE_DECAY_ONSHORE,
    ct: float = TURBINE_CT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Jensen/Katic wake model for constant CT over arbitrary array shape of wind states.

    Returns (gross_kw, net_kw, deficits) where deficits has shape (*v_hub.shape, n_turbines).
    """
    n_t = coords.shape[0]
    r0 = 0.5 * TURBINE_ROTOR_D_M
    base_def = 1.0 - math.sqrt(1.0 - ct)

    theta_w = np.radians(wind_dir_deg)
    sin_w = np.sin(theta_w)
    cos_w = np.cos(theta_w)
    u_dx = -sin_w
    u_dy = -cos_w
    u_cx = cos_w
    u_cy = -sin_w

    # Pairwise displacement (j - i): shape (n_t, n_t)
    dx_mat = coords[None, :, 0] - coords[:, None, 0]
    dy_mat = coords[None, :, 1] - coords[:, None, 1]

    flat_shape = v_hub.shape
    n_obs = v_hub.size
    udx_f = u_dx.ravel()
    udy_f = u_dy.ravel()
    ucx_f = u_cx.ravel()
    ucy_f = u_cy.ravel()

    # Accumulate squared velocity deficit per downstream turbine j across all upstream i
    dv_sq_sum = np.zeros((n_obs, n_t), dtype=np.float64)
    for i in range(n_t):
        for j in range(n_t):
            if i == j:
                continue
            rx = float(dx_mat[i, j])
            ry = float(dy_mat[i, j])
            x_ij = rx * udx_f + ry * udy_f
            down = x_ij > 0.0
            if not np.any(down):
                continue
            xd = x_ij[down]
            r_wake = r0 + wake_decay_k * xd
            d_ij = np.abs(rx * ucx_f[down] + ry * ucy_f[down])
            phi = circle_overlap_fraction_vec(r0, r_wake, d_ij)
            dv = base_def * (r0 / r_wake) ** 2 * phi
            dv_sq_sum[down, j] += dv * dv

    deficits = np.sqrt(dv_sq_sum)
    v_eff = v_hub.ravel()[:, None] * np.maximum(0.0, 1.0 - deficits)
    rho_rep = np.broadcast_to(air_density.ravel()[:, None], v_eff.shape)
    p_turb = eval_turbine_kw(spline, v_eff, rho_rep)
    net_kw = np.sum(p_turb, axis=1).reshape(flat_shape)
    gross_kw = (n_t * eval_turbine_kw(spline, v_hub, air_density)).reshape(flat_shape)
    return gross_kw, net_kw, deficits.reshape(*flat_shape, n_t)


# ---------------------------------------------------------------------------
# Economics & 30-Year Circular Block Bootstrap (O(1) Doubled Prefix Sums)
# ---------------------------------------------------------------------------

def market_metrics_vec(
    gen_mw: np.ndarray, price_usd_mwh: np.ndarray, capacity_mw: float, dt_hours: float = 1.0
) -> dict[str, Any]:
    e = gen_mw * dt_hours
    tot_e = float(np.sum(e))
    tot_r = float(np.sum(e * price_usd_mwh))
    n = gen_mw.size
    cf = tot_e / (capacity_mw * n * dt_hours)
    p_base = float(np.mean(price_usd_mwh))
    p_cap = tot_r / tot_e
    vf = None if abs(p_base) <= 1e-15 else p_cap / p_base
    corr = float(np.corrcoef(gen_mw, price_usd_mwh)[0, 1]) if (np.std(gen_mw) > 0 and np.std(price_usd_mwh) > 0) else 0.0
    neg_mask = price_usd_mwh < 0.0
    return {
        "total_generation_mwh": tot_e,
        "total_revenue_usd": tot_r,
        "capacity_factor": cf,
        "baseload_price_usd_mwh": p_base,
        "capture_price_usd_mwh": p_cap,
        "value_factor": vf,
        "profile_cost_usd_mwh": p_base - p_cap,
        "gen_price_correlation": corr,
        "negative_price_hours": int(np.sum(neg_mask)),
        "curtailed_revenue_delta_usd": float(np.sum(e[neg_mask] * (-price_usd_mwh[neg_mask]))),
    }


def summarize_quantiles(samples: np.ndarray) -> dict[str, float]:
    s = np.sort(samples)
    b = s.size
    mean = float(np.mean(s))
    std = float(np.std(s, ddof=1)) if b >= 2 else 0.0
    p99, p95, p90, p75, p50, p25, p10, p05, p01 = np.quantile(
        s, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], method="linear"
    )
    k90 = max(1, math.floor(0.10 * b))
    k99 = max(1, math.floor(0.01 * b))
    return {
        "mean": mean,
        "std_dev": std,
        "p99": float(p99),
        "p95": float(p95),
        "p90": float(p90),
        "p75": float(p75),
        "p50": float(p50),
        "p25": float(p25),
        "p10": float(p10),
        "p05": float(p05),
        "p01": float(p01),
        "cvar_p90": float(np.mean(s[:k90])),
        "cvar_p99": float(np.mean(s[:k99])),
    }


def circular_block_bootstrap_portfolio(
    gen_mw: np.ndarray,
    price_usd_mwh: np.ndarray,
    capacities_mw: np.ndarray,
    horizon_years: int = 30,
    hours_per_year: int = 8760,
    block_len_hours: int = 168,
    n_reps: int = 500,
    discount_rate: float = 0.06,
    annual_degradation_rate: float = 0.005,
    seed: int = 2026_0101,
    starts_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vectorized O(1) prefix-sum circular block bootstrap across (n_sites, t_obs).

    If starts_override is provided (shape: n_reps, horizon_years, blocks_per_year),
    uses those exact block indices (enables exact 1e-12 cross-language parity checks).
    """
    n_sites, t_obs = gen_mw.shape
    blocks_per_year = math.ceil(hours_per_year / block_len_hours)
    lengths = np.full(blocks_per_year, block_len_hours, dtype=np.int64)
    rem = hours_per_year - block_len_hours * (blocks_per_year - 1)
    lengths[-1] = rem

    # Doubled circular prefix sums: shape (n_sites, 2*t_obs + 1)
    e2 = np.concatenate([gen_mw, gen_mw], axis=1)
    r2 = np.concatenate([gen_mw * price_usd_mwh, gen_mw * price_usd_mwh], axis=1)
    pref_e = np.empty((n_sites, 2 * t_obs + 1), dtype=np.float64)
    pref_r = np.empty((n_sites, 2 * t_obs + 1), dtype=np.float64)
    pref_e[:, 0] = 0.0
    pref_r[:, 0] = 0.0
    np.cumsum(e2, axis=1, out=pref_e[:, 1:])
    np.cumsum(r2, axis=1, out=pref_r[:, 1:])

    if starts_override is not None:
        starts = starts_override
    else:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, t_obs, size=(n_reps, horizon_years, blocks_per_year), dtype=np.int64)
    ends = starts + lengths[None, None, :]

    degrad = np.power(1.0 - annual_degradation_rate, np.arange(horizon_years, dtype=np.float64))
    discount = np.power(1.0 / (1.0 + discount_rate), np.arange(1, horizon_years + 1, dtype=np.float64))
    deg_disc = degrad * discount

    # Tile replications to cap peak temporary RAM while staying fully vectorized
    tile = 32
    site_npv = np.empty((n_sites, n_reps), dtype=np.float64)
    site_ar = np.empty((n_sites, n_reps), dtype=np.float64)
    site_cf = np.empty((n_sites, n_reps), dtype=np.float64)
    port_npv = np.zeros(n_reps, dtype=np.float64)
    port_ar = np.zeros(n_reps, dtype=np.float64)

    flat_starts = starts.reshape(n_reps, horizon_years * blocks_per_year)
    flat_ends = ends.reshape(n_reps, horizon_years * blocks_per_year)
    total_hours = float(horizon_years * hours_per_year)

    for b0 in range(0, n_reps, tile):
        b1 = min(n_reps, b0 + tile)
        tb = b1 - b0
        fs = flat_starts[b0:b1]
        fe = flat_ends[b0:b1]
        p_npv_acc = np.zeros(tb, dtype=np.float64)
        p_ar_acc = np.zeros(tb, dtype=np.float64)
        for s in range(n_sites):
            be = (pref_e[s, fe] - pref_e[s, fs]).reshape(tb, horizon_years, blocks_per_year).sum(axis=2)
            br = (pref_r[s, fe] - pref_r[s, fs]).reshape(tb, horizon_years, blocks_per_year).sum(axis=2)
            npv_s = br @ deg_disc
            ar_s = (br @ degrad) / horizon_years
            cf_s = (be @ degrad) / (capacities_mw[s] * total_hours)
            site_npv[s, b0:b1] = npv_s
            site_ar[s, b0:b1] = ar_s
            site_cf[s, b0:b1] = cf_s
            p_npv_acc += npv_s
            p_ar_acc += ar_s
        port_npv[b0:b1] = p_npv_acc
        port_ar[b0:b1] = p_ar_acc

    site_p90_sum = float(np.sum(np.quantile(site_npv, 0.10, axis=1, method="linear")))
    port_npv_q = summarize_quantiles(port_npv)
    port_ar_q = summarize_quantiles(port_ar)

    return {
        "site_npv_q": [summarize_quantiles(site_npv[s]) for s in range(n_sites)] if n_sites <= 8 else None,
        "site_cf_q": [summarize_quantiles(site_cf[s]) for s in range(n_sites)] if n_sites <= 8 else None,
        "portfolio_npv_risk": port_npv_q,
        "portfolio_annual_revenue_risk": port_ar_q,
        "sum_standalone_p90_npv_usd": site_p90_sum,
        "diversification_benefit_p90_usd": port_npv_q["p90"] - site_p90_sum,
        "portfolio_p90_to_p50_ratio": port_npv_q["p90"] / port_npv_q["p50"] if abs(port_npv_q["p50"]) > 1e-15 else 0.0,
    }


# ---------------------------------------------------------------------------
# Fast Columnar CSV Loader & Pipelines
# ---------------------------------------------------------------------------

def load_hourly_csv_columnar(path: Path) -> dict[str, Any]:
    """Loads hourly site CSV into dense (n_sites, n_hours) NumPy arrays via pandas C parser."""
    df = pd.read_csv(
        path,
        usecols=[
            "site_id", "day_of_year", "hour_utc", "latitude_deg", "longitude_deg",
            "elevation_m", "ghi_w_m2", "temp_air_c", "wind_speed_m_s", "wind_dir_deg",
            "lmp_usd_mwh", "technology", "capacity_mw", "tilt_deg", "azimuth_deg",
        ],
        dtype={
            "site_id": "string",
            "day_of_year": np.float64,
            "hour_utc": np.float64,
            "latitude_deg": np.float64,
            "longitude_deg": np.float64,
            "elevation_m": np.float64,
            "ghi_w_m2": np.float64,
            "temp_air_c": np.float64,
            "wind_speed_m_s": np.float64,
            "wind_dir_deg": np.float64,
            "lmp_usd_mwh": np.float64,
            "technology": "string",
            "capacity_mw": np.float64,
            "tilt_deg": np.float64,
            "azimuth_deg": np.float64,
        },
        engine="c",
    )
    site_ids_series = df["site_id"]
    unique_sites = site_ids_series.drop_duplicates().tolist()
    n_sites = len(unique_sites)
    n_rows = len(df)
    n_hours = n_rows // n_sites
    if n_sites * n_hours != n_rows:
        raise ValueError(f"Expected rectangular site-hour table, got {n_rows} rows for {n_sites} sites")

    def mat(col: str) -> np.ndarray:
        return df[col].to_numpy(dtype=np.float64, copy=False).reshape(n_sites, n_hours)

    techs = df["technology"].to_numpy()[::n_hours].astype(str)
    return {
        "site_ids": unique_sites,
        "technology": techs,
        "n_sites": n_sites,
        "n_hours": n_hours,
        "n_rows": n_rows,
        "lat": mat("latitude_deg")[:, 0],
        "lon": mat("longitude_deg")[:, 0],
        "elev": mat("elevation_m")[:, 0],
        "cap_mw": mat("capacity_mw")[:, 0],
        "tilt": mat("tilt_deg")[:, 0],
        "azimuth": mat("azimuth_deg")[:, 0],
        "doy": mat("day_of_year"),
        "hour_utc": mat("hour_utc"),
        "ghi": mat("ghi_w_m2"),
        "temp": mat("temp_air_c"),
        "ws": mat("wind_speed_m_s"),
        "wd": mat("wind_dir_deg"),
        "lmp": mat("lmp_usd_mwh"),
    }


def run_parity_oracle(
    path: Path, reps: int = 1000, horizon: int = 30, block_hours: int = 168, seed: int = 2026_0101
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = load_hourly_csv_columnar(path)
    n = data["n_hours"]

    doy = data["doy"][0]
    hour_utc = data["hour_utc"][0]
    lat = float(data["lat"][0])
    lon = float(data["lon"][0])
    elev = float(data["elev"][0])
    cap_mw = float(data["cap_mw"][0])
    tilt = float(data["tilt"][0])
    azimuth = float(data["azimuth"][0])
    ghi = data["ghi"][0]
    temp = data["temp"][0]
    ws = data["ws"][0]
    wd = data["wd"][0]
    lmp = data["lmp"][0]

    erbs = solar_physics_vectorized(doy, hour_utc, lat, lon, elev, ghi, temp, ws, cap_mw, tilt, azimuth, model="erbs")
    disc = solar_physics_vectorized(doy, hour_utc, lat, lon, elev, ghi, temp, ws, cap_mw, tilt, azimuth, model="disc")

    solar_gen_mw = erbs["p_ac_kw"] * 1e-3
    solar_metrics = market_metrics_vec(solar_gen_mw, lmp, cap_mw, 1.0)
    day_mask = ~np.isnan(erbs["air_mass_relative"])

    # Sample hours matching Rust cmd_parity selection
    peak_idx = int(np.argmax(ghi))
    sample_indices: list[int] = []
    step = max(1, n // 6)
    cur = 0
    while cur < n and len(sample_indices) < 6:
        sample_indices.append(cur)
        cur += step
    if peak_idx not in sample_indices:
        sample_indices.append(peak_idx)
    sample_indices.sort()

    sample_hours = []
    for idx in sample_indices:
        sample_hours.append(
            {
                "hour_idx": idx,
                "day_of_year": int(doy[idx]),
                "hour_utc": float(hour_utc[idx]),
                "zenith_deg": float(erbs["zenith_deg"][idx]),
                "azimuth_deg": float(erbs["azimuth_deg"][idx]),
                "air_mass_relative": None if np.isnan(erbs["air_mass_relative"][idx]) else float(erbs["air_mass_relative"][idx]),
                "air_mass_absolute": None if np.isnan(erbs["air_mass_absolute"][idx]) else float(erbs["air_mass_absolute"][idx]),
                "erbs_dni_w_m2": float(erbs["dni_w_m2"][idx]),
                "erbs_dhi_w_m2": float(erbs["dhi_w_m2"][idx]),
                "disc_dni_w_m2": float(disc["dni_w_m2"][idx]),
                "disc_dhi_w_m2": float(disc["dhi_w_m2"][idx]),
                "poa_global_w_m2": float(erbs["poa_global_w_m2"][idx]),
                "aoi_deg": float(erbs["aoi_deg"][idx]),
                "cell_temp_c": float(erbs["cell_temp_c"][idx]),
                "p_dc_kw": float(erbs["p_dc_kw"][idx]),
                "p_ac_kw": float(erbs["p_ac_kw"][idx]),
                "clipped_kw": float(erbs["clipped_kw"][idx]),
            }
        )

    # Wind physics
    hub_speeds = ws * ((TURBINE_HUB_H_M / ANEMOMETER_HEIGHT_M) ** SHEAR_ALPHA)
    calm_th = 0.0 if np.any(ws <= 0.0) else None
    wb_hub = fit_weibull_mle_brentq(hub_speeds, calm_threshold=calm_th)
    wb_ref = fit_weibull_mle_brentq(ws, calm_threshold=calm_th)

    # Independent sanity check against scipy.stats.weibull_min.fit
    wb_scipy_k, _, wb_scipy_c = stats.weibull_min.fit(hub_speeds[hub_speeds > 0.0], floc=0)

    spline = build_turbine_spline()
    pressure_pa = float(standard_pressure_pa(elev))
    rho = pressure_pa / (DRY_AIR_GAS_CONSTANT * (temp + 273.15))
    spacing = 7.0 * TURBINE_ROTOR_D_M
    coords_4 = np.array([[0.0, 0.0], [spacing, 0.0], [0.0, spacing], [spacing, spacing]], dtype=np.float64)
    coords_2 = np.array([[0.0, 0.0], [spacing, 0.0]], dtype=np.float64)

    gross_kw, net_kw, _ = evaluate_farm_wake_vectorized(coords_4, hub_speeds, wd, rho, spline)
    wind_gross_mwh = float(np.sum(gross_kw) * 1e-3)
    wind_net_mwh = float(np.sum(net_kw) * 1e-3)
    wind_array_eff = min(1.0, max(0.0, wind_net_mwh / wind_gross_mwh)) if wind_gross_mwh > 0 else 1.0
    wind_cap_mw = 4.0 * TURBINE_RATED_KW * 1e-3
    wind_gen_mw = net_kw * 1e-3
    wind_metrics = market_metrics_vec(wind_gen_mw, lmp, wind_cap_mw, 1.0)

    # Canonical spline & wake anchors
    sp_eval = np.array([8.0, 8.5, 11.0], dtype=np.float64)
    sp_vals = eval_turbine_kw(spline, sp_eval, np.full(3, STD_AIR_DENSITY_KG_M3))
    g2, n2, d2 = evaluate_farm_wake_vectorized(
        coords_2, np.array([8.5]), np.array([270.0]), np.array([STD_AIR_DENSITY_KG_M3]), spline
    )
    g4, n4, _ = evaluate_farm_wake_vectorized(
        coords_4, np.array([8.5]), np.array([270.0]), np.array([STD_AIR_DENSITY_KG_M3]), spline
    )

    # Bootstrap with independent np.random.default_rng (benchmark baseline)
    gen_pair = np.vstack([solar_gen_mw, wind_gen_mw])
    caps_pair = np.array([cap_mw, wind_cap_mw], dtype=np.float64)
    risk = circular_block_bootstrap_portfolio(
        gen_pair, lmp, caps_pair, horizon_years=horizon, hours_per_year=min(n, 8760),
        block_len_hours=min(block_hours, n), n_reps=reps, seed=seed,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "input": str(path),
        "site_id": data["site_ids"][0],
        "n_sites": data["n_sites"],
        "n_rows": data["n_rows"],
        "n_hours": n,
        "solar": {
            "daylight_hours": int(np.sum(day_mask)),
            "mean_zenith_deg": float(np.mean(erbs["zenith_deg"])),
            "mean_azimuth_deg": float(np.mean(erbs["azimuth_deg"])),
            "mean_air_mass_relative": float(np.mean(erbs["air_mass_relative"][day_mask])) if np.any(day_mask) else None,
            "mean_air_mass_absolute": float(np.mean(erbs["air_mass_absolute"][day_mask])) if np.any(day_mask) else None,
            "total_ghi_kwh_m2": float(np.sum(ghi) * 1e-3),
            "erbs_total_dni_kwh_m2": float(np.sum(erbs["dni_w_m2"]) * 1e-3),
            "erbs_total_dhi_kwh_m2": float(np.sum(erbs["dhi_w_m2"]) * 1e-3),
            "erbs_total_poa_kwh_m2": float(np.sum(erbs["poa_global_w_m2"]) * 1e-3),
            "disc_total_dni_kwh_m2": float(np.sum(disc["dni_w_m2"]) * 1e-3),
            "disc_total_dhi_kwh_m2": float(np.sum(disc["dhi_w_m2"]) * 1e-3),
            "disc_total_poa_kwh_m2": float(np.sum(disc["poa_global_w_m2"]) * 1e-3),
            "mean_cell_temp_c": float(np.mean(erbs["cell_temp_c"])),
            "total_dc_mwh": float(np.sum(erbs["p_dc_kw"]) * 1e-3),
            "total_ac_mwh": float(np.sum(erbs["p_ac_kw"]) * 1e-3),
            "total_clipped_mwh": float(np.sum(erbs["clipped_kw"]) * 1e-3),
            "capacity_factor": solar_metrics["capacity_factor"],
            "baseload_price_usd_mwh": solar_metrics["baseload_price_usd_mwh"],
            "capture_price_usd_mwh": solar_metrics["capture_price_usd_mwh"],
            "value_factor": solar_metrics["value_factor"],
            "profile_cost_usd_mwh": solar_metrics["profile_cost_usd_mwh"],
            "gen_price_correlation": solar_metrics["gen_price_correlation"],
            "negative_price_hours": solar_metrics["negative_price_hours"],
            "curtailed_revenue_delta_usd": solar_metrics["curtailed_revenue_delta_usd"],
            "sample_hours": sample_hours,
        },
        "wind": {
            "n_valid": wb_hub["n_valid"],
            "n_censored_calm": wb_hub["n_censored_calm"],
            "weibull_hub_k": wb_hub["shape_k"],
            "weibull_hub_c": wb_hub["scale_c"],
            "weibull_hub_bias_corrected_k": wb_hub["bias_corrected_k"],
            "weibull_hub_se_k": wb_hub["std_err_k"],
            "weibull_hub_se_c": wb_hub["std_err_c"],
            "weibull_hub_cov_kc": wb_hub["cov_kc"],
            "weibull_hub_log_likelihood": wb_hub["log_likelihood"],
            "weibull_hub_aic": wb_hub["aic"],
            "weibull_hub_bic": wb_hub["bic"],
            "weibull_hub_mean_speed": wb_hub["mean_speed"],
            "weibull_hub_variance": wb_hub["variance"],
            "weibull_hub_mean_power_density_w_m2": wb_hub["mean_power_density_w_m2"],
            "scipy_weibull_min_k_check": float(wb_scipy_k),
            "scipy_weibull_min_c_check": float(wb_scipy_c),
            "weibull_ref_k": wb_ref["shape_k"],
            "weibull_ref_c": wb_ref["scale_c"],
            "weibull_ref_se_k": wb_ref["std_err_k"],
            "weibull_ref_se_c": wb_ref["std_err_c"],
            "weibull_ref_log_likelihood": wb_ref["log_likelihood"],
            "spline_eval_8ms_kw": float(sp_vals[0]),
            "spline_eval_8_5ms_kw": float(sp_vals[1]),
            "spline_eval_11ms_kw": float(sp_vals[2]),
            "canonical_2turbine_deficit": float(d2[0, 1]),
            "canonical_2turbine_array_efficiency": float(n2[0] / g2[0]),
            "canonical_4turbine_array_efficiency": float(n4[0] / g4[0]),
            "gross_generation_mwh": wind_gross_mwh,
            "net_generation_mwh": wind_net_mwh,
            "mean_array_efficiency": wind_array_eff,
            "mean_wake_loss_frac": 1.0 - wind_array_eff,
            "capacity_factor": wind_metrics["capacity_factor"],
            "capture_price_usd_mwh": wind_metrics["capture_price_usd_mwh"],
            "value_factor": wind_metrics["value_factor"],
            "profile_cost_usd_mwh": wind_metrics["profile_cost_usd_mwh"],
            "gen_price_correlation": wind_metrics["gen_price_correlation"],
        },
        "risk": {
            "horizon_years": horizon,
            "n_replications": reps,
            "block_len_hours": min(block_hours, n),
            "rng": "numpy.random.default_rng",
            "solar_npv_mean_usd": risk["site_npv_q"][0]["mean"],
            "solar_npv_std_usd": risk["site_npv_q"][0]["std_dev"],
            "solar_npv_p50_usd": risk["site_npv_q"][0]["p50"],
            "solar_npv_p90_usd": risk["site_npv_q"][0]["p90"],
            "solar_npv_p99_usd": risk["site_npv_q"][0]["p99"],
            "solar_cvar_p90_usd": risk["site_npv_q"][0]["cvar_p90"],
            "solar_cf_p50": risk["site_cf_q"][0]["p50"],
            "solar_cf_p90": risk["site_cf_q"][0]["p90"],
            "wind_npv_mean_usd": risk["site_npv_q"][1]["mean"],
            "wind_npv_std_usd": risk["site_npv_q"][1]["std_dev"],
            "wind_npv_p50_usd": risk["site_npv_q"][1]["p50"],
            "wind_npv_p90_usd": risk["site_npv_q"][1]["p90"],
            "wind_npv_p99_usd": risk["site_npv_q"][1]["p99"],
            "wind_cvar_p90_usd": risk["site_npv_q"][1]["cvar_p90"],
            "wind_cf_p50": risk["site_cf_q"][1]["p50"],
            "wind_cf_p90": risk["site_cf_q"][1]["p90"],
            "portfolio_npv_p50_usd": risk["portfolio_npv_risk"]["p50"],
            "portfolio_npv_p90_usd": risk["portfolio_npv_risk"]["p90"],
            "portfolio_npv_p99_usd": risk["portfolio_npv_risk"]["p99"],
            "diversification_benefit_p90_usd": risk["diversification_benefit_p90_usd"],
        },
        "elapsed_ms": elapsed_ms,
    }


def compute_scale_fleet(
    data: dict[str, Any], reps: int = 500, horizon: int = 30, block_hours: int = 168, seed: int = 2026_0101
) -> dict[str, Any]:
    """Fully vectorized 500-site x 8,760-hour physics + Weibull MLE + Jensen wake + 30-yr block bootstrap."""
    n_sites = data["n_sites"]
    n_hours = data["n_hours"]
    techs = data["technology"]
    is_wind = np.array([("wind" in t.lower()) or t.lower() in ("wt", "ws", "wnd") for t in techs])
    is_solar = ~is_wind

    gen_mw = np.empty((n_sites, n_hours), dtype=np.float64)
    capacities_mw = np.empty(n_sites, dtype=np.float64)
    total_clipped_mwh = 0.0
    mean_k = None
    mean_c = None
    mean_eta = None

    if np.any(is_solar):
        idx_s = np.where(is_solar)[0]
        res_s = solar_physics_vectorized(
            data["doy"][idx_s],
            data["hour_utc"][idx_s],
            data["lat"][idx_s, None],
            data["lon"][idx_s, None],
            data["elev"][idx_s, None],
            data["ghi"][idx_s],
            data["temp"][idx_s],
            data["ws"][idx_s],
            data["cap_mw"][idx_s, None],
            data["tilt"][idx_s, None],
            data["azimuth"][idx_s, None],
            model="erbs",
            need_details=False,
        )
        gen_mw[idx_s] = res_s["p_ac_kw"] * 1e-3
        capacities_mw[idx_s] = data["cap_mw"][idx_s]
        total_clipped_mwh = float(np.sum(res_s["clipped_kw"]) * 1e-3)

    if np.any(is_wind):
        idx_w = np.where(is_wind)[0]
        spline = build_turbine_spline()
        spacing = 7.0 * TURBINE_ROTOR_D_M
        coords_4 = np.array([[0.0, 0.0], [spacing, 0.0], [0.0, spacing], [spacing, spacing]], dtype=np.float64)
        shear_mult = (TURBINE_HUB_H_M / ANEMOMETER_HEIGHT_M) ** SHEAR_ALPHA
        hub_w = data["ws"][idx_w] * shear_mult
        wk, wc = fit_weibull_mle_matrix_nr(hub_w)
        mean_k = float(np.mean(wk))
        mean_c = float(np.mean(wc))

        press_w = standard_pressure_pa(data["elev"][idx_w, None])
        rho_w = press_w / (DRY_AIR_GAS_CONSTANT * (data["temp"][idx_w] + 273.15))
        gross_kw, net_kw, _ = evaluate_farm_wake_vectorized(coords_4, hub_w, data["wd"][idx_w], rho_w, spline)
        gen_mw[idx_w] = net_kw * 1e-3
        capacities_mw[idx_w] = 4.0 * TURBINE_RATED_KW * 1e-3

        gross_per_site = np.sum(gross_kw, axis=1)
        net_per_site = np.sum(net_kw, axis=1)
        etas = np.where(gross_per_site > 0.0, np.clip(net_per_site / gross_per_site, 0.0, 1.0), 1.0)
        mean_eta = float(np.mean(etas))

    lmp = data["lmp"]
    total_cap_mw = float(np.sum(capacities_mw))
    total_gen_mwh = float(np.sum(gen_mw))
    total_rev_usd = float(np.sum(gen_mw * lmp))
    fleet_cf = total_gen_mwh / (total_cap_mw * n_hours)
    fleet_baseload = float(np.mean(lmp))
    fleet_capture = total_rev_usd / total_gen_mwh
    fleet_vf = fleet_capture / fleet_baseload if abs(fleet_baseload) > 1e-15 else None

    port_risk = circular_block_bootstrap_portfolio(
        gen_mw, lmp, capacities_mw, horizon_years=horizon, hours_per_year=min(n_hours, 8760),
        block_len_hours=min(block_hours, n_hours), n_reps=reps, seed=seed,
    )

    return {
        "num_sites": n_sites,
        "total_site_hours": n_sites * n_hours,
        "solar_sites": int(np.sum(is_solar)),
        "wind_sites": int(np.sum(is_wind)),
        "total_capacity_mw": total_cap_mw,
        "total_generation_mwh": total_gen_mwh,
        "fleet_capacity_factor": fleet_cf,
        "fleet_baseload_price_usd_mwh": fleet_baseload,
        "fleet_capture_price_usd_mwh": fleet_capture,
        "fleet_value_factor": fleet_vf,
        "mean_weibull_k": mean_k,
        "mean_weibull_c": mean_c,
        "mean_wake_array_efficiency": mean_eta,
        "total_clipped_mwh": total_clipped_mwh,
        "portfolio_npv_mean_usd": port_risk["portfolio_npv_risk"]["mean"],
        "portfolio_npv_std_usd": port_risk["portfolio_npv_risk"]["std_dev"],
        "portfolio_npv_p50_usd": port_risk["portfolio_npv_risk"]["p50"],
        "portfolio_npv_p90_usd": port_risk["portfolio_npv_risk"]["p90"],
        "portfolio_npv_p99_usd": port_risk["portfolio_npv_risk"]["p99"],
        "portfolio_cvar_p90_usd": port_risk["portfolio_npv_risk"]["cvar_p90"],
        "portfolio_annual_revenue_p50_usd": port_risk["portfolio_annual_revenue_risk"]["p50"],
        "portfolio_annual_revenue_p90_usd": port_risk["portfolio_annual_revenue_risk"]["p90"],
        "sum_standalone_p90_npv_usd": port_risk["sum_standalone_p90_npv_usd"],
        "diversification_benefit_p90_usd": port_risk["diversification_benefit_p90_usd"],
        "portfolio_p90_to_p50_ratio": port_risk["portfolio_p90_to_p50_ratio"],
    }


def run_eia923_oracle(path: Path) -> dict[str, Any]:
    """Independent validation against the REAL EIA Form 923 plant-level CSV."""
    t0 = time.perf_counter()
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        raw_hdr = next(reader)
        headers = [" ".join(h.split()).lower() for h in raw_hdr]
        hmap = {h: i for i, h in enumerate(headers)}
        c_plant = hmap["plant id"]
        c_pm = hmap["reported prime mover"]
        c_fuel = hmap["reported fuel type code"]
        c_ann = hmap["net generation (megawatthours)"]
        month_cols = [
            hmap[f"netgen {m}"]
            for m in (
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "december",
            )
        ]

        def parse_opt(s: str) -> float | None:
            st = s.strip()
            if not st or st in (".", "-") or st.lower() == "na":
                return None
            try:
                v = float(st.replace(",", ""))
                return v if math.isfinite(v) else None
            except ValueError:
                return None

        n_solar = 0
        n_wind = 0
        sum_solar = 0.0
        sum_wind = 0.0
        monthly = np.zeros(12, dtype=np.float64)
        pos_annual = []
        for row in reader:
            if len(row) <= max(c_plant, c_pm, c_fuel, c_ann, *month_cols):
                continue
            pm = row[c_pm].strip()
            fuel = row[c_fuel].strip()
            if fuel not in ("SUN", "WND") and pm not in ("PV", "WT", "WS"):
                continue
            try:
                int(row[c_plant].strip())
            except ValueError:
                continue
            mvals = [parse_opt(row[ci]) or 0.0 for ci in month_cols]
            ann = parse_opt(row[c_ann])
            if ann is None:
                ann = sum(mvals)
            if fuel == "SUN" or pm == "PV":
                n_solar += 1
                sum_solar += ann
            else:
                n_wind += 1
                sum_wind += ann
            monthly += np.array(mvals, dtype=np.float64)
            if ann > 0.0:
                pos_annual.append(ann)

    wb = fit_weibull_mle_brentq(np.array(pos_annual, dtype=np.float64))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "input": str(path),
        "num_plants": n_solar + n_wind,
        "solar_plants": n_solar,
        "wind_plants": n_wind,
        "total_solar_generation_mwh": sum_solar,
        "total_wind_generation_mwh": sum_wind,
        "total_generation_mwh": sum_solar + sum_wind,
        "annual_gen_weibull_k": wb["shape_k"],
        "annual_gen_weibull_c": wb["scale_c"],
        "annual_gen_weibull_se_k": wb["std_err_k"],
        "annual_gen_weibull_se_c": wb["std_err_c"],
        "monthly_generation_mwh": monthly.tolist(),
        "elapsed_ms": elapsed_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python/NumPy/SciPy reference & benchmark")
    parser.add_argument("--parity-input", default="benchmarks/data/parity.csv")
    parser.add_argument("--scale-input", default="benchmarks/data/scale.csv")
    parser.add_argument("--output", default="benchmarks/python_results.json")
    parser.add_argument("--parity-reps", type=int, default=1000)
    parser.add_argument("--scale-reps", type=int, default=500)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026_0101)
    parser.add_argument("--skip-scale", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {
        "engine": "python-numpy-scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
    }

    parity_path = Path(args.parity_input)
    parity_res = run_parity_oracle(parity_path, reps=args.parity_reps, seed=args.seed)
    out["parity"] = parity_res

    real_eia923 = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")) / "eia_form923_gen_fuel_real.csv"
    if real_eia923.exists():
        out["eia923_real"] = run_eia923_oracle(real_eia923)

    if not args.skip_scale:
        scale_path = Path(args.scale_input)
        t_cold = time.perf_counter()
        data = load_hourly_csv_columnar(scale_path)
        t_load_cold = (time.perf_counter() - t_cold) * 1000.0
        scale_res = compute_scale_fleet(data, reps=args.scale_reps, seed=args.seed)
        cold_e2e_ms = (time.perf_counter() - t_cold) * 1000.0

        # Median of `scale_runs` warm end-to-end and compute-only runs
        e2e_times = []
        comp_times = []
        for _ in range(args.scale_runs):
            t1 = time.perf_counter()
            d_w = load_hourly_csv_columnar(scale_path)
            _ = compute_scale_fleet(d_w, reps=args.scale_reps, seed=args.seed)
            e2e_times.append((time.perf_counter() - t1) * 1000.0)
            del d_w

        for _ in range(args.scale_runs):
            t2 = time.perf_counter()
            scale_res = compute_scale_fleet(data, reps=args.scale_reps, seed=args.seed)
            comp_times.append((time.perf_counter() - t2) * 1000.0)

        scale_res.update(
            {
                "input": str(scale_path),
                "runs": args.scale_runs,
                "n_replications": args.scale_reps,
                "horizon_years": 30,
                "cold_load_ms": t_load_cold,
                "cold_e2e_ms": cold_e2e_ms,
                "median_e2e_ms": float(np.median(e2e_times)),
                "min_e2e_ms": float(np.min(e2e_times)),
                "median_compute_ms": float(np.median(comp_times)),
                "min_compute_ms": float(np.min(comp_times)),
                "warm_e2e_runs_ms": [float(x) for x in e2e_times],
                "warm_compute_runs_ms": [float(x) for x in comp_times],
                "peak_rss_mb": peak_rss_mb(),
            }
        )
        out["scale"] = scale_res
        out["scale_ms_median"] = float(scale_res["median_e2e_ms"])
        out["scale_compute_ms_median"] = float(scale_res["median_compute_ms"])

    out["peak_rss_mb"] = peak_rss_mb()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out_path), "peak_rss_mb": round(out["peak_rss_mb"], 2), "scale_median_e2e_ms": out.get("scale", {}).get("median_e2e_ms"), "scale_median_compute_ms": out.get("scale", {}).get("median_compute_ms")}))


if __name__ == "__main__":
    main()
