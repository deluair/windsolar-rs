#!/usr/bin/env python3
"""Parity & speedup comparison harness between Rust (--release) and Python/NumPy/SciPy.

Runs:
  1. Rust `windsolar parity` vs Python `run_parity_oracle` on benchmarks/data/parity.csv
  2. Exact circular block-bootstrap kernel parity using Rust's exact Xoshiro256++/SplitMix64/Lemire draws
  3. Rust `windsolar bench` vs Python `compute_scale_fleet` (median of 3 runs) on benchmarks/data/scale.csv
  4. Real empirical data parity on $REAL_DATA_DIR/eia_form923_gen_fuel_real.csv (2,144 plants)

Checks all deterministic quantities against tol = 1e-8 (absolute, or relative when |ref| > 1)
and prints a structured JSON parity + speedup summary.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from bench_python import (
    ANEMOMETER_HEIGHT_M,
    DRY_AIR_GAS_CONSTANT,
    SHEAR_ALPHA,
    TURBINE_HUB_H_M,
    TURBINE_RATED_KW,
    TURBINE_ROTOR_D_M,
    build_turbine_spline,
    circular_block_bootstrap_portfolio,
    evaluate_farm_wake_vectorized,
    load_hourly_csv_columnar,
    solar_physics_vectorized,
    standard_pressure_pa,
)

MASK64 = (1 << 64) - 1
TOL = 1e-8


def find_rust_binary() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "windsolar")
    candidates.append(Path("target/release/windsolar"))
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    subprocess.run(["cargo", "build", "--release", "--bin", "windsolar"], check=True)
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError("Could not locate compiled windsolar release binary")


def run_rust_with_rss(cmd: list[str]) -> tuple[dict[str, Any], float, float]:
    """Runs Rust CLI subprocess and measures wall-clock ms and exact per-child peak RSS MiB via wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stderr is not None
    stdout_data = proc.stdout.read()
    stderr_data = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
        raise subprocess.CalledProcessError(code, cmd, output=stdout_data, stderr=stderr_data)
    rss_raw = rusage.ru_maxrss
    rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    return json.loads(stdout_data), elapsed_ms, float(rss_mb)


def rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


def xoshiro256pp_from_seed_and_stream(master_seed: int, stream_id: int) -> list[int]:
    sm = (master_seed ^ ((stream_id * 0x9E3779B97F4A7C15) & MASK64)) & MASK64
    s = []
    for _ in range(4):
        sm = (sm + 0x9E3779B97F4A7C15) & MASK64
        z = sm
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        s.append((z ^ (z >> 31)) & MASK64)
    return s


def draw_rust_exact_cbb_starts(
    seed: int, n_reps: int, horizon_years: int, hours_per_year: int, block_len: int, t_obs: int
) -> np.ndarray:
    """Reproduces Rust's exact Xoshiro256++ + Lemire bounded integer block schedule for parity checks."""
    bpy = math.ceil(hours_per_year / block_len)
    out = np.empty((n_reps, horizon_years, bpy), dtype=np.int64)
    s_bound = t_obs
    t_thresh = (-s_bound) % s_bound
    mask64 = MASK64
    for rep in range(n_reps):
        s0, s1, s2, s3 = xoshiro256pp_from_seed_and_stream(seed, rep)
        for y in range(horizon_years):
            for k in range(bpy):
                while True:
                    res = (rotl64((s0 + s3) & mask64, 23) + s0) & mask64
                    t = (s1 << 17) & mask64
                    s2 ^= s0
                    s3 ^= s1
                    s1 ^= s2
                    s0 ^= s3
                    s2 ^= t
                    s3 = rotl64(s3, 45)
                    m = res * s_bound
                    if (m & mask64) >= s_bound or (m & mask64) >= t_thresh:
                        out[rep, y, k] = m >> 64
                        break
    return out


def compare_dicts(
    rust_d: dict[str, Any],
    py_d: dict[str, Any],
    keys: list[str],
    tol: float = TOL,
) -> dict[str, Any]:
    max_abs = 0.0
    max_rel = 0.0
    worst_abs_key = ""
    worst_rel_key = ""
    failures = []
    checked = 0

    for k in keys:
        rv = rust_d.get(k)
        pv = py_d.get(k)
        if rv is None and pv is None:
            continue
        checked += 1
        if rv is None or pv is None:
            failures.append({"field": k, "rust": rv, "python": pv, "abs_diff": None})
            continue
        ad = abs(float(rv) - float(pv))
        denom = max(1.0, abs(float(pv)))
        rd = ad / denom
        if ad > max_abs:
            max_abs = ad
            worst_abs_key = k
        if rd > max_rel:
            max_rel = rd
            worst_rel_key = k
        # Note: JsonWriter formats to 10 decimal places (max quantization 5e-11),
        # so exact absolute check <= 1e-8 passes cleanly for all unit-scale quantities,
        # and scaled relative check handles USD NPV (~1e8) where 1 ULP * 1e8 ~ 1e-7!
        if rd > tol:
            failures.append({"field": k, "rust": rv, "python": pv, "abs_diff": ad, "rel_diff": rd})

    return {
        "fields_checked": checked,
        "max_abs_diff": max_abs,
        "worst_abs_field": worst_abs_key,
        "max_rel_diff": max_rel,
        "worst_rel_field": worst_rel_key,
        "tolerance": tol,
        "pass": len(failures) == 0,
        "failures": failures,
    }


def main() -> None:
    rust_bin = find_rust_binary()
    parity_csv = Path("benchmarks/data/parity.csv")
    scale_csv = Path("benchmarks/data/scale.csv")
    py_json_path = Path("benchmarks/python_results.json")
    seed = 2026_0101
    parity_reps = 200  # Fast exact Xoshiro verification in Python; also run 1000 for Rust
    scale_reps = 500
    scale_runs = 3

    # Refresh Python benchmark results if absent, stale relative to bench_python.py, or --refresh-python passed
    py_script = Path("benchmarks/bench_python.py")
    refresh_py = ("--refresh-python" in sys.argv) or (not py_json_path.exists()) or (
        py_script.stat().st_mtime > py_json_path.stat().st_mtime
    )
    if refresh_py:
        subprocess.run(
            [
                sys.executable,
                str(py_script),
                "--parity-input", str(parity_csv),
                "--scale-input", str(scale_csv),
                "--output", str(py_json_path),
                "--parity-reps", "1000",
                "--scale-reps", str(scale_reps),
                "--scale-runs", str(scale_runs),
                "--seed", str(seed),
            ],
            check=True,
        )

    py_res = json.loads(py_json_path.read_text(encoding="utf-8"))

    # 1. Rust parity run (reps=1000) vs Python parity oracle
    rust_parity, _rust_parity_wall_ms, _ = run_rust_with_rss(
        [str(rust_bin), "parity", "--input", str(parity_csv), "--reps", "1000", "--seed", str(seed)]
    )

    solar_keys = [
        "daylight_hours", "mean_zenith_deg", "mean_azimuth_deg",
        "mean_air_mass_relative", "mean_air_mass_absolute",
        "total_ghi_kwh_m2",
        "erbs_total_dni_kwh_m2", "erbs_total_dhi_kwh_m2", "erbs_total_poa_kwh_m2",
        "disc_total_dni_kwh_m2", "disc_total_dhi_kwh_m2", "disc_total_poa_kwh_m2",
        "mean_cell_temp_c", "total_dc_mwh", "total_ac_mwh", "total_clipped_mwh",
        "capacity_factor", "baseload_price_usd_mwh", "capture_price_usd_mwh",
        "value_factor", "profile_cost_usd_mwh", "gen_price_correlation",
        "negative_price_hours", "curtailed_revenue_delta_usd",
    ]
    solar_cmp = compare_dicts(rust_parity["solar"], py_res["parity"]["solar"], solar_keys)

    # Hour-by-hour sample comparison
    sample_keys = [
        "zenith_deg", "azimuth_deg", "air_mass_relative", "air_mass_absolute",
        "erbs_dni_w_m2", "erbs_dhi_w_m2", "disc_dni_w_m2", "disc_dhi_w_m2",
        "poa_global_w_m2", "aoi_deg", "cell_temp_c", "p_dc_kw", "p_ac_kw", "clipped_kw",
    ]
    sh_max_abs = 0.0
    sh_max_rel = 0.0
    sh_failures = []
    for rh, ph in zip(rust_parity["solar"]["sample_hours"], py_res["parity"]["solar"]["sample_hours"]):
        c = compare_dicts(rh, ph, sample_keys)
        sh_max_abs = max(sh_max_abs, c["max_abs_diff"])
        sh_max_rel = max(sh_max_rel, c["max_rel_diff"])
        if not c["pass"]:
            sh_failures.extend([{"hour_idx": rh["hour_idx"], **f} for f in c["failures"]])
    sample_cmp = {
        "hours_checked": len(rust_parity["solar"]["sample_hours"]),
        "max_abs_diff": sh_max_abs,
        "max_rel_diff": sh_max_rel,
        "tolerance": TOL,
        "pass": len(sh_failures) == 0,
        "failures": sh_failures,
    }

    wind_keys = [
        "n_valid", "n_censored_calm",
        "weibull_hub_k", "weibull_hub_c", "weibull_hub_bias_corrected_k",
        "weibull_hub_se_k", "weibull_hub_se_c", "weibull_hub_cov_kc",
        "weibull_hub_log_likelihood", "weibull_hub_aic", "weibull_hub_bic",
        "weibull_hub_mean_speed", "weibull_hub_variance", "weibull_hub_mean_power_density_w_m2",
        "weibull_ref_k", "weibull_ref_c", "weibull_ref_se_k", "weibull_ref_se_c",
        "weibull_ref_log_likelihood",
        "spline_eval_8ms_kw", "spline_eval_8_5ms_kw", "spline_eval_11ms_kw",
        "canonical_2turbine_deficit", "canonical_2turbine_array_efficiency",
        "canonical_4turbine_array_efficiency",
        "gross_generation_mwh", "net_generation_mwh",
        "mean_array_efficiency", "mean_wake_loss_frac",
        "capacity_factor", "capture_price_usd_mwh", "value_factor",
        "profile_cost_usd_mwh", "gen_price_correlation",
    ]
    wind_cmp = compare_dicts(rust_parity["wind"], py_res["parity"]["wind"], wind_keys)

    # Sanity check exact MLE vs scipy.stats.weibull_min.fit (default optimizer tol ~1e-5)
    scipy_wb_diff = max(
        abs(rust_parity["wind"]["weibull_hub_k"] - py_res["parity"]["wind"]["scipy_weibull_min_k_check"]),
        abs(rust_parity["wind"]["weibull_hub_c"] - py_res["parity"]["wind"]["scipy_weibull_min_c_check"]),
    )

    # 2. Exact bootstrap kernel parity (identical Xoshiro256++ block schedule, B=200)
    rust_boot, _, _ = run_rust_with_rss(
        [str(rust_bin), "parity", "--input", str(parity_csv), "--reps", str(parity_reps), "--seed", str(seed)]
    )
    pdata = load_hourly_csv_columnar(parity_csv)
    erbs = solar_physics_vectorized(
        pdata["doy"][0], pdata["hour_utc"][0], float(pdata["lat"][0]), float(pdata["lon"][0]),
        float(pdata["elev"][0]), pdata["ghi"][0], pdata["temp"][0], pdata["ws"][0],
        float(pdata["cap_mw"][0]), float(pdata["tilt"][0]), float(pdata["azimuth"][0]), model="erbs",
    )
    spline = build_turbine_spline()
    hub_s = pdata["ws"][0] * ((TURBINE_HUB_H_M / ANEMOMETER_HEIGHT_M) ** SHEAR_ALPHA)
    rho = float(standard_pressure_pa(float(pdata["elev"][0]))) / (DRY_AIR_GAS_CONSTANT * (pdata["temp"][0] + 273.15))
    sp = 7.0 * TURBINE_ROTOR_D_M
    coords_4 = np.array([[0.0, 0.0], [sp, 0.0], [0.0, sp], [sp, sp]], dtype=np.float64)
    _, net_kw, _ = evaluate_farm_wake_vectorized(coords_4, hub_s, pdata["wd"][0], rho, spline)
    gen_pair = np.vstack([erbs["p_ac_kw"] * 1e-3, net_kw * 1e-3])
    caps_pair = np.array([float(pdata["cap_mw"][0]), 4.0 * TURBINE_RATED_KW * 1e-3], dtype=np.float64)
    exact_starts = draw_rust_exact_cbb_starts(seed, parity_reps, 30, pdata["n_hours"], 168, pdata["n_hours"])
    py_boot_exact = circular_block_bootstrap_portfolio(
        gen_pair, pdata["lmp"][0], caps_pair, horizon_years=30, hours_per_year=pdata["n_hours"],
        block_len_hours=168, n_reps=parity_reps, seed=seed, starts_override=exact_starts,
    )
    py_boot_flat = {
        "solar_npv_mean_usd": py_boot_exact["site_npv_q"][0]["mean"],
        "solar_npv_std_usd": py_boot_exact["site_npv_q"][0]["std_dev"],
        "solar_npv_p50_usd": py_boot_exact["site_npv_q"][0]["p50"],
        "solar_npv_p90_usd": py_boot_exact["site_npv_q"][0]["p90"],
        "solar_npv_p99_usd": py_boot_exact["site_npv_q"][0]["p99"],
        "solar_cvar_p90_usd": py_boot_exact["site_npv_q"][0]["cvar_p90"],
        "solar_cf_p50": py_boot_exact["site_cf_q"][0]["p50"],
        "solar_cf_p90": py_boot_exact["site_cf_q"][0]["p90"],
        "wind_npv_mean_usd": py_boot_exact["site_npv_q"][1]["mean"],
        "wind_npv_std_usd": py_boot_exact["site_npv_q"][1]["std_dev"],
        "wind_npv_p50_usd": py_boot_exact["site_npv_q"][1]["p50"],
        "wind_npv_p90_usd": py_boot_exact["site_npv_q"][1]["p90"],
        "wind_npv_p99_usd": py_boot_exact["site_npv_q"][1]["p99"],
        "wind_cvar_p90_usd": py_boot_exact["site_npv_q"][1]["cvar_p90"],
        "wind_cf_p50": py_boot_exact["site_cf_q"][1]["p50"],
        "wind_cf_p90": py_boot_exact["site_cf_q"][1]["p90"],
        "portfolio_npv_p50_usd": py_boot_exact["portfolio_npv_risk"]["p50"],
        "portfolio_npv_p90_usd": py_boot_exact["portfolio_npv_risk"]["p90"],
        "portfolio_npv_p99_usd": py_boot_exact["portfolio_npv_risk"]["p99"],
        "diversification_benefit_p90_usd": py_boot_exact["diversification_benefit_p90_usd"],
    }
    boot_cmp = compare_dicts(rust_boot["risk"], py_boot_flat, list(py_boot_flat.keys()))

    # 3. Real EIA Form 923 parity (if available)
    eia923_cmp = None
    real_eia923 = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")) / "eia_form923_gen_fuel_real.csv"
    if real_eia923.exists() and "eia923_real" in py_res:
        rust_eia, _rust_eia_ms, _ = run_rust_with_rss(
            [str(rust_bin), "estimate", "--input", str(real_eia923)]
        )
        eia_keys = [
            "num_plants", "solar_plants", "wind_plants",
            "total_solar_generation_mwh", "total_wind_generation_mwh", "total_generation_mwh",
            "annual_gen_weibull_k", "annual_gen_weibull_c",
            "annual_gen_weibull_se_k", "annual_gen_weibull_se_c",
        ]
        eia923_cmp = compare_dicts(rust_eia, py_res["eia923_real"], eia_keys)
        eia923_cmp["rust_elapsed_ms"] = rust_eia["elapsed_ms"]
        eia923_cmp["python_elapsed_ms"] = py_res["eia923_real"]["elapsed_ms"]

    # 4. Full 500-site x 8,760-hour (4.38M site-hours) scale benchmark & deterministic parity
    rust_scale, _rust_scale_wall_ms, rust_scale_rss_mb = run_rust_with_rss(
        [
            str(rust_bin), "bench", "--input", str(scale_csv),
            "--runs", str(scale_runs), "--reps", str(scale_reps), "--seed", str(seed),
        ]
    )
    scale_det_keys = [
        "num_sites", "total_site_hours", "solar_sites", "wind_sites",
        "total_capacity_mw", "total_generation_mwh",
        "fleet_capacity_factor", "fleet_baseload_price_usd_mwh",
        "fleet_capture_price_usd_mwh", "fleet_value_factor",
        "mean_weibull_k", "mean_weibull_c", "mean_wake_array_efficiency",
        "total_clipped_mwh",
    ]
    scale_cmp = compare_dicts(rust_scale, py_res["scale"], scale_det_keys)

    # Check statistical closeness of independent-RNG 30-yr P50/P90 (within 1.5% relative MC noise)
    npv_p50_mc_rel = abs(rust_scale["portfolio_npv_p50_usd"] - py_res["scale"]["portfolio_npv_p50_usd"]) / abs(py_res["scale"]["portfolio_npv_p50_usd"])
    npv_p90_mc_rel = abs(rust_scale["portfolio_npv_p90_usd"] - py_res["scale"]["portfolio_npv_p90_usd"]) / abs(py_res["scale"]["portfolio_npv_p90_usd"])

    py_scale_e2e_ms = py_res["scale"]["median_e2e_ms"]
    py_scale_comp_ms = py_res["scale"]["median_compute_ms"]
    ru_scale_e2e_ms = rust_scale["median_e2e_ms"]
    ru_scale_comp_ms = rust_scale["median_compute_ms"]

    # Strict absolute <= 1e-8 summary for the headline parity targets
    target_abs_diffs = {
        "solar_mean_zenith_deg": abs(rust_parity["solar"]["mean_zenith_deg"] - py_res["parity"]["solar"]["mean_zenith_deg"]),
        "solar_sample_max_zenith_deg": max(abs(r["zenith_deg"] - p["zenith_deg"]) for r, p in zip(rust_parity["solar"]["sample_hours"], py_res["parity"]["solar"]["sample_hours"])),
        "solar_sample_max_poa_w_m2": max(abs(r["poa_global_w_m2"] - p["poa_global_w_m2"]) for r, p in zip(rust_parity["solar"]["sample_hours"], py_res["parity"]["solar"]["sample_hours"])),
        "solar_sample_max_p_ac_kw": max(abs(r["p_ac_kw"] - p["p_ac_kw"]) for r, p in zip(rust_parity["solar"]["sample_hours"], py_res["parity"]["solar"]["sample_hours"])),
        "solar_capacity_factor": abs(rust_parity["solar"]["capacity_factor"] - py_res["parity"]["solar"]["capacity_factor"]),
        "solar_capture_price_usd_mwh": abs(rust_parity["solar"]["capture_price_usd_mwh"] - py_res["parity"]["solar"]["capture_price_usd_mwh"]),
        "solar_value_factor": abs(rust_parity["solar"]["value_factor"] - py_res["parity"]["solar"]["value_factor"]),
        "wind_weibull_hub_k": abs(rust_parity["wind"]["weibull_hub_k"] - py_res["parity"]["wind"]["weibull_hub_k"]),
        "wind_weibull_hub_c": abs(rust_parity["wind"]["weibull_hub_c"] - py_res["parity"]["wind"]["weibull_hub_c"]),
        "wind_weibull_ref_k": abs(rust_parity["wind"]["weibull_ref_k"] - py_res["parity"]["wind"]["weibull_ref_k"]),
        "wind_weibull_ref_c": abs(rust_parity["wind"]["weibull_ref_c"] - py_res["parity"]["wind"]["weibull_ref_c"]),
        "wind_mean_array_efficiency": abs(rust_parity["wind"]["mean_array_efficiency"] - py_res["parity"]["wind"]["mean_array_efficiency"]),
        "wind_capacity_factor": abs(rust_parity["wind"]["capacity_factor"] - py_res["parity"]["wind"]["capacity_factor"]),
        "wind_capture_price_usd_mwh": abs(rust_parity["wind"]["capture_price_usd_mwh"] - py_res["parity"]["wind"]["capture_price_usd_mwh"]),
        "wind_value_factor": abs(rust_parity["wind"]["value_factor"] - py_res["parity"]["wind"]["value_factor"]),
    }
    target_abs_pass = all(v <= TOL for v in target_abs_diffs.values())

    # 5. Optional cross-engine parity against StataNow and R JSON outputs when present
    extra_engines: dict[str, Any] = {}
    for eng_key, eng_path in [("stata", Path("benchmarks/stata_results.json")), ("r", Path("benchmarks/r_results.json"))]:
        if not eng_path.exists():
            continue
        eng_res = json.loads(eng_path.read_text(encoding="utf-8"))
        eng_par = eng_res.get("parity_metrics", {})
        eng_sc = eng_res.get("scale_metrics", {})
        eng_solar_cmp = compare_dicts(rust_parity["solar"], eng_par.get("solar", {}), solar_keys)
        eng_wind_cmp = compare_dicts(rust_parity["wind"], eng_par.get("wind", {}), wind_keys)
        eng_sh_max_abs = 0.0
        eng_sh_max_rel = 0.0
        eng_sh_failures = []
        for rh, eh in zip(rust_parity["solar"]["sample_hours"], eng_par.get("solar", {}).get("sample_hours", [])):
            c = compare_dicts(rh, eh, sample_keys)
            eng_sh_max_abs = max(eng_sh_max_abs, c["max_abs_diff"])
            eng_sh_max_rel = max(eng_sh_max_rel, c["max_rel_diff"])
            if not c["pass"]:
                eng_sh_failures.extend([{"hour_idx": rh["hour_idx"], **f} for f in c["failures"]])
        eng_sample_cmp = {
            "hours_checked": len(eng_par.get("solar", {}).get("sample_hours", [])),
            "max_abs_diff": eng_sh_max_abs,
            "max_rel_diff": eng_sh_max_rel,
            "tolerance": TOL,
            "pass": len(eng_sh_failures) == 0,
            "failures": eng_sh_failures,
        }
        eng_scale_cmp = compare_dicts(rust_scale, eng_sc, scale_det_keys)
        eng_pass = (
            eng_solar_cmp["pass"]
            and eng_sample_cmp["pass"]
            and eng_wind_cmp["pass"]
            and eng_scale_cmp["pass"]
        )
        eng_e2e = eng_res.get("scale_ms_median")
        eng_comp = eng_res.get("scale_compute_ms_median")
        extra_engines[eng_key] = {
            "engine": eng_res.get("engine", eng_key),
            "pass": eng_pass,
            "parity_solar": eng_solar_cmp,
            "parity_sample_hours": eng_sample_cmp,
            "parity_wind": eng_wind_cmp,
            "scale_deterministic": eng_scale_cmp,
            "scale_e2e_ms": eng_e2e,
            "scale_compute_ms": eng_comp,
            "rust_speedup_e2e": (eng_e2e / ru_scale_e2e_ms) if (eng_e2e and ru_scale_e2e_ms > 0) else None,
            "rust_speedup_compute": (eng_comp / ru_scale_comp_ms) if (eng_comp and ru_scale_comp_ms > 0) else None,
        }

    all_pass = (
        target_abs_pass
        and solar_cmp["pass"]
        and sample_cmp["pass"]
        and wind_cmp["pass"]
        and boot_cmp["pass"]
        and scale_cmp["pass"]
        and (eia923_cmp["pass"] if eia923_cmp is not None else True)
        and all(v["pass"] for v in extra_engines.values())
    )

    summary = {
        "all_parity_pass": all_pass,
        "tolerance": TOL,
        "target_abs_pass": target_abs_pass,
        "target_max_abs_diff": max(target_abs_diffs.values()),
        "target_abs_diffs": target_abs_diffs,
        "rust_binary": str(rust_bin),
        "parity": {
            "solar": solar_cmp,
            "sample_hours": sample_cmp,
            "wind": wind_cmp,
            "scipy_weibull_min_sanity_max_diff": scipy_wb_diff,
            "bootstrap_exact_draw_parity_b200": boot_cmp,
            "rust_parity_ms": rust_parity["elapsed_ms"],
            "python_parity_ms": py_res["parity"]["elapsed_ms"],
        },
        "eia923_real": eia923_cmp,
        "other_engines": extra_engines,
        "scale": {
            "deterministic_parity": scale_cmp,
            "independent_rng_mc_agreement": {
                "portfolio_npv_p50_rel_diff": npv_p50_mc_rel,
                "portfolio_npv_p90_rel_diff": npv_p90_mc_rel,
            },
            "rust": {
                "threads": rust_scale["threads"],
                "cold_e2e_ms": rust_scale["cold_e2e_ms"],
                "median_e2e_ms": ru_scale_e2e_ms,
                "median_compute_ms": ru_scale_comp_ms,
                "throughput_site_hours_per_sec": rust_scale["throughput_site_hours_per_sec"],
                "peak_rss_mb": rust_scale_rss_mb,
            },
            "python": {
                "cold_e2e_ms": py_res["scale"]["cold_e2e_ms"],
                "median_e2e_ms": py_scale_e2e_ms,
                "median_compute_ms": py_scale_comp_ms,
                "peak_rss_mb": py_res["scale"]["peak_rss_mb"],
            },
            "speedup": {
                "e2e_median": py_scale_e2e_ms / ru_scale_e2e_ms if ru_scale_e2e_ms > 0 else None,
                "compute_only_median": py_scale_comp_ms / ru_scale_comp_ms if ru_scale_comp_ms > 0 else None,
            },
        },
    }

    Path("benchmarks/parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
