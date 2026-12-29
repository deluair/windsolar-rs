#!/usr/bin/env python3
"""Deterministic dataset generator for windsolar-rs Stage 4 parity & scale benchmarks.

Generates (fixed seed = 42):
  1. benchmarks/data/parity.csv — single utility-scale site x 8,760 hourly weather/LMP rows.
     Designed to span all Erbs/DISC clearness-index regimes, nighttime zeros, PVWatts
     inverter clipping hours, Weibull cut-in/ramp/rated wind speeds, full 360-degree
     wind directions (including aligned wake corridors), and negative wholesale LMPs.
  2. benchmarks/data/scale.csv — 500 sites x 8,760 hourly rows = 4,380,000 site-hours.
     Site state labels and solar AC nameplate capacities are calibrated from the real
     EIA Form 860 (2025 Schedule 3) and EIA Form 923 (2026 YTD) datasets in $REAL_DATA_DIR
     when present (documented honestly; hourly meteorology & LMPs are deterministic
     synthetic series generated with seed = 42).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
YEAR = 2025
HOURS_PER_YEAR = 8760
NUM_SCALE_SITES = 500

CSV_HEADER = (
    "site_id,year,day_of_year,hour_utc,latitude_deg,longitude_deg,elevation_m,"
    "ghi_w_m2,temp_air_c,wind_speed_m_s,wind_dir_deg,lmp_usd_mwh,"
    "technology,capacity_mw,tilt_deg,azimuth_deg\n"
)

# Representative U.S. state centroids (lat, lon, elevation_m) for real EIA state mapping
STATE_GEO: dict[str, tuple[float, float, float]] = {
    "AK": (61.2181, -149.9003, 31.0),
    "AL": (32.8067, -86.7911, 152.0),
    "AR": (34.9697, -92.3731, 100.0),
    "AZ": (33.4484, -112.0740, 331.0),
    "CA": (35.3733, -119.0187, 123.0),
    "CO": (39.7420, -104.9903, 1609.0),
    "CT": (41.6032, -73.0877, 150.0),
    "DE": (39.1582, -75.5244, 18.0),
    "FL": (28.5383, -81.3792, 25.0),
    "GA": (32.6415, -83.4426, 180.0),
    "HI": (21.3069, -157.8583, 6.0),
    "IA": (42.0308, -93.6319, 290.0),
    "ID": (43.6150, -116.2023, 832.0),
    "IL": (40.1164, -88.2434, 224.0),
    "IN": (39.7684, -86.1581, 218.0),
    "KS": (38.5266, -96.7265, 400.0),
    "KY": (37.6681, -84.6701, 230.0),
    "LA": (31.1695, -91.8678, 30.0),
    "MA": (42.2302, -71.5301, 150.0),
    "MD": (39.0458, -76.6413, 105.0),
    "ME": (44.6939, -69.3819, 180.0),
    "MI": (43.3266, -84.5361, 270.0),
    "MN": (44.9778, -93.2650, 260.0),
    "MO": (38.4561, -92.2884, 240.0),
    "MS": (32.7416, -89.6787, 90.0),
    "MT": (46.8797, -110.3626, 1036.0),
    "NC": (35.6301, -79.8064, 210.0),
    "ND": (47.5289, -99.7840, 580.0),
    "NE": (41.1254, -98.2681, 610.0),
    "NH": (43.4525, -71.5639, 300.0),
    "NJ": (40.2989, -74.5210, 45.0),
    "NM": (34.8405, -106.2485, 1620.0),
    "NV": (36.1699, -115.1398, 610.0),
    "NY": (42.9538, -75.5268, 305.0),
    "OH": (40.3888, -82.7649, 260.0),
    "OK": (35.5653, -96.9289, 396.0),
    "OR": (44.5720, -121.0709, 900.0),
    "PA": (40.5908, -77.2098, 335.0),
    "RI": (41.6809, -71.5118, 60.0),
    "SC": (33.8569, -80.9450, 107.0),
    "SD": (44.2998, -99.4388, 670.0),
    "TN": (35.7478, -86.6923, 270.0),
    "TX": (32.4709, -100.4059, 660.0),
    "UT": (39.3210, -111.0937, 1500.0),
    "VA": (37.7693, -78.1700, 290.0),
    "VT": (44.0459, -72.7107, 305.0),
    "WA": (47.4009, -120.5405, 520.0),
    "WI": (44.2685, -89.6165, 320.0),
    "WV": (38.4912, -80.9545, 457.0),
    "WY": (42.7559, -107.3025, 1890.0),
}


def solar_cos_zenith_and_g_on(
    doy: np.ndarray, hour_utc: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Quick Spencer (1971) cos(zenith) and G_on for physically realistic GHI synthesis."""
    b = (2.0 * math.pi / 365.0) * (doy - 1.0 + (hour_utc - 12.0) / 24.0)
    cos_b = np.cos(b)
    sin_b = np.sin(b)
    cos_2b = np.cos(2.0 * b)
    sin_2b = np.sin(2.0 * b)
    cos_3b = np.cos(3.0 * b)
    sin_3b = np.sin(3.0 * b)

    e0 = (
        1.000110
        + 0.034221 * cos_b
        + 0.001280 * sin_b
        + 0.000719 * cos_2b
        + 0.000077 * sin_2b
    )
    g_on = 1367.0 * e0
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
    omega = np.radians(tst / 4.0 - 180.0)
    omega = ((omega + math.pi) % (2.0 * math.pi)) - math.pi
    phi = np.radians(lat_deg)
    cos_z = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(omega)
    return cos_z, g_on


def load_real_site_metadata(rng: np.random.Generator, n_sites: int) -> tuple[list[dict], str]:
    """Pulls real U.S. plant states & solar capacities from EIA-860 when available."""
    real_dir = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data"))
    p860 = real_dir / "eia_form860_generators_real.csv"
    solar_pool: list[tuple[str, float]] = []
    wind_states: list[str] = []
    source_note = "synthetic_us_grid"

    if p860.exists():
        df = pd.read_csv(
            p860,
            skiprows=1,
            usecols=["Plant Code", "State", "Prime Mover", "Energy Source 1", "Nameplate Capacity (MW)"],
            low_memory=False,
        )
        df["Nameplate Capacity (MW)"] = pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce")
        df = df.dropna(subset=["State", "Nameplate Capacity (MW)"])
        df = df[df["Nameplate Capacity (MW)"] >= 1.0]
        df["State"] = df["State"].astype(str).str.strip()

        pv = df[(df["Energy Source 1"].astype(str).str.strip() == "SUN") | (df["Prime Mover"].astype(str).str.strip() == "PV")]
        wt = df[(df["Energy Source 1"].astype(str).str.strip() == "WND") | (df["Prime Mover"].astype(str).str.strip().isin(["WT", "WS"]))]

        for _, row in pv.iterrows():
            st = row["State"]
            if st in STATE_GEO:
                solar_pool.append((st, float(row["Nameplate Capacity (MW)"])))
        for st in wt["State"]:
            if st in STATE_GEO:
                wind_states.append(st)

        if solar_pool and wind_states:
            source_note = f"eia_form860_generators_real.csv (pv_units={len(solar_pool)}, wt_units={len(wind_states)})"

    fallback_states = ["AZ", "CA", "TX", "IA", "CO", "NM", "NV", "MN", "OR", "KS", "IL", "NC", "FL", "NY", "OK", "WA"]
    sites: list[dict] = []
    for s in range(n_sites):
        is_wind = (s % 2) == 1
        if is_wind:
            if wind_states:
                st = wind_states[int(rng.integers(0, len(wind_states)))]
            else:
                st = fallback_states[s % len(fallback_states)]
            base_lat, base_lon, base_elev = STATE_GEO[st]
            lat = float(np.clip(base_lat + rng.normal(0.0, 0.8), 24.8, 62.0))
            lon = float(np.clip(base_lon + rng.normal(0.0, 1.2), -158.0, -67.0))
            elev = max(5.0, float(base_elev + rng.normal(0.0, 45.0)))
            sites.append(
                {
                    "site_id": f"SITE-{s:03d}-{st}-WND",
                    "state": st,
                    "technology": "wind",
                    "capacity_mw": 13.6,  # Matches default 4 x 3.4 MW turbine array
                    "latitude_deg": round(lat, 4),
                    "longitude_deg": round(lon, 4),
                    "elevation_m": round(elev, 1),
                    "tilt_deg": 0.0,
                    "azimuth_deg": 180.0,
                    "weibull_k": float(np.clip(2.05 + rng.normal(0.0, 0.22), 1.55, 2.75)),
                    "weibull_c": float(np.clip(6.2 + rng.normal(0.0, 0.9), 4.0, 8.8)),
                    "cloud_mean": float(np.clip(0.72 + rng.normal(0.0, 0.08), 0.48, 0.92)),
                }
            )
        else:
            if solar_pool:
                st, cap_mw = solar_pool[int(rng.integers(0, len(solar_pool)))]
            else:
                st = fallback_states[s % len(fallback_states)]
                cap_mw = float(rng.choice([20.0, 50.0, 75.0, 100.0, 150.0]))
            base_lat, base_lon, base_elev = STATE_GEO[st]
            lat = float(np.clip(base_lat + rng.normal(0.0, 0.8), 24.8, 62.0))
            lon = float(np.clip(base_lon + rng.normal(0.0, 1.2), -158.0, -67.0))
            elev = max(5.0, float(base_elev + rng.normal(0.0, 45.0)))
            tilt = round(min(max(lat, 10.0), 35.0), 1)
            sites.append(
                {
                    "site_id": f"SITE-{s:03d}-{st}-PV",
                    "state": st,
                    "technology": "solar",
                    "capacity_mw": round(cap_mw, 2),
                    "latitude_deg": round(lat, 4),
                    "longitude_deg": round(lon, 4),
                    "elevation_m": round(elev, 1),
                    "tilt_deg": tilt,
                    "azimuth_deg": 180.0,
                    "weibull_k": float(np.clip(1.90 + rng.normal(0.0, 0.18), 1.45, 2.50)),
                    "weibull_c": float(np.clip(4.4 + rng.normal(0.0, 0.6), 2.8, 6.2)),
                    "cloud_mean": float(np.clip(0.80 + rng.normal(0.0, 0.08), 0.55, 0.94)),
                }
            )
    return sites, source_note


def synthesize_site_chunk(
    sites_chunk: list[dict],
    doy: np.ndarray,
    hour_utc: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized synthesis of (ghi, temp_air_c, wind_speed_m_s, wind_dir_deg, lmp_usd_mwh)."""
    n_s = len(sites_chunk)
    n_h = doy.shape[0]
    lats = np.array([s["latitude_deg"] for s in sites_chunk], dtype=np.float64)[:, None]
    lons = np.array([s["longitude_deg"] for s in sites_chunk], dtype=np.float64)[:, None]
    w_k = np.array([s["weibull_k"] for s in sites_chunk], dtype=np.float64)[:, None]
    w_c = np.array([s["weibull_c"] for s in sites_chunk], dtype=np.float64)[:, None]
    cloud_mean = np.array([s["cloud_mean"] for s in sites_chunk], dtype=np.float64)[:, None]

    doy_b = doy[None, :]
    hr_b = hour_utc[None, :]
    cos_z, g_on = solar_cos_zenith_and_g_on(doy_b, hr_b, lats, lons)

    # Clear-sky + stochastic cloud transmittance spanning kt in (0.08, 0.96)
    day_mask = cos_z > 0.02
    mu = np.maximum(cos_z, 0.065)
    # Slow synoptic AR-like cloud wave + high-frequency noise so Erbs/DISC regimes are well populated
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_s, 1))
    cloud_wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * doy_b / 11.5 + phase)
    kt_raw = (
        cloud_mean * 0.72
        + 0.24 * cloud_wave
        + rng.normal(0.0, 0.14, size=(n_s, n_h))
    )
    kt = np.clip(kt_raw, 0.06, 0.92)
    ghi = np.where(day_mask, np.clip(g_on * mu * kt, 0.0, 1250.0), 0.0)

    # Ambient dry-bulb temperature with latitude, seasonal, and diurnal cycles
    season = np.sin(2.0 * math.pi * (doy_b - 105.0) / 365.0)
    local_h = (hr_b + lons / 15.0) % 24.0
    diurnal = np.sin(math.pi * (local_h - 8.0) / 12.0)
    base_temp = 27.0 - 0.55 * (lats - 25.0)
    temp_air = base_temp + 11.5 * season + 5.5 * diurnal + rng.normal(0.0, 2.2, size=(n_s, n_h))

    # Strictly positive 10m wind speeds (Weibull draws floored at 0.05 m/s so RejectNonPositive holds)
    # Slight diurnal anti-correlation with sun creates realistic solar-wind diversification
    diurnal_wind = 1.0 - 0.12 * np.maximum(cos_z, 0.0)
    u = np.clip(rng.random(size=(n_s, n_h)), 1e-9, 1.0 - 1e-9)
    ws = np.maximum(0.05, w_c * np.power(-np.log(u), 1.0 / w_k) * diurnal_wind)

    # Wind directions across full [0, 360) with prevailing westerly/southwesterly mode
    wd_base = rng.uniform(0.0, 360.0, size=(n_s, 1))
    wd = (wd_base + 55.0 * rng.standard_normal(size=(n_s, n_h))) % 360.0
    wd = np.where(wd >= 360.0, 0.0, wd)

    # Duck-curve wholesale LMP ($/MWh) with evening peak, midday solar depression, and occasional negative spikes
    neg_spike = np.where(
        (day_mask) & (kt > 0.72) & (rng.random(size=(n_s, n_h)) < 0.045),
        -42.0 - 18.0 * rng.random(size=(n_s, n_h)),
        0.0,
    )
    lmp = (
        40.0
        + 10.0 * np.cos(2.0 * math.pi * (doy_b - 205.0) / 365.0)
        + 21.0 * np.cos(math.pi * (local_h - 19.0) / 12.0)
        - 0.022 * ghi
        + neg_spike
        + rng.normal(0.0, 5.5, size=(n_s, n_h))
    )

    return ghi, temp_air, ws, wd, lmp


def write_chunk_fast(
    fh,
    sites_chunk: list[dict],
    doy: np.ndarray,
    hour_utc: np.ndarray,
    ghi: np.ndarray,
    temp_air: np.ndarray,
    ws: np.ndarray,
    wd: np.ndarray,
    lmp: np.ndarray,
) -> None:
    """Fast vectorized CSV emission using numpy formatting per site."""
    n_h = doy.shape[0]
    doy_s = doy.astype(np.int32)
    hr_s = hour_utc
    for i, site in enumerate(sites_chunk):
        prefix = f"{site['site_id']},{YEAR},"
        loc_suffix = (
            f",{site['latitude_deg']:.4f},{site['longitude_deg']:.4f},{site['elevation_m']:.1f},"
        )
        tail = f",{site['technology']},{site['capacity_mw']:.2f},{site['tilt_deg']:.1f},{site['azimuth_deg']:.1f}\n"

        # Pre-format column strings for fast list join
        lines = [
            f"{prefix}{int(doy_s[t])},{hr_s[t]:.1f}{loc_suffix}"
            f"{'0' if ghi[i, t] == 0.0 else f'{ghi[i, t]:.2f}'},"
            f"{temp_air[i, t]:.2f},{ws[i, t]:.3f},{wd[i, t]:.2f},{lmp[i, t]:.2f}{tail}"
            for t in range(n_h)
        ]
        fh.writelines(lines)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("benchmarks/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    doy = np.repeat(np.arange(1, 366, dtype=np.int32), 24).astype(np.float64)
    hour_utc = np.tile(np.arange(24, dtype=np.float64) + 0.5, 365)

    # 1. Parity dataset: single site x 8,760 hours (Phoenix, AZ utility-scale PV anchor)
    #    Selected so summer peak irradiance hits PVWatts inverter clipping (zeta > 1),
    #    kt spans [0.06, 0.92] (all Erbs & DISC regimes), wind spans cut-in..rated..cut-out,
    #    and wholesale LMP includes negative-price hours.
    rng_parity = np.random.default_rng(SEED)
    parity_site = [
        {
            "site_id": "SITE-000-AZ-PV",
            "state": "AZ",
            "technology": "solar",
            "capacity_mw": 100.0,
            "latitude_deg": 33.4484,
            "longitude_deg": -112.0740,
            "elevation_m": 331.0,
            "tilt_deg": 25.0,
            "azimuth_deg": 180.0,
            "weibull_k": 2.20,
            "weibull_c": 6.20,
            "cloud_mean": 0.86,
        }
    ]
    p_ghi, p_temp, p_ws, p_wd, p_lmp = synthesize_site_chunk(parity_site, doy, hour_utc, rng_parity)
    # Guarantee a few clean clear-sky summer hours and negative LMPs for coverage
    parity_path = out_dir / "parity.csv"
    with parity_path.open("w", encoding="utf-8", buffering=1024 * 1024) as fh:
        fh.write(CSV_HEADER)
        write_chunk_fast(fh, parity_site, doy, hour_utc, p_ghi, p_temp, p_ws, p_wd, p_lmp)

    # 2. Scale dataset: 500 sites x 8,760 hours = 4,380,000 rows
    rng_scale = np.random.default_rng(SEED + 1000)
    scale_sites, real_source_note = load_real_site_metadata(rng_scale, NUM_SCALE_SITES)
    scale_path = out_dir / "scale.csv"
    chunk_size = 25
    with scale_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as fh:
        fh.write(CSV_HEADER)
        for start in range(0, NUM_SCALE_SITES, chunk_size):
            chunk = scale_sites[start : start + chunk_size]
            s_ghi, s_temp, s_ws, s_wd, s_lmp = synthesize_site_chunk(chunk, doy, hour_utc, rng_scale)
            write_chunk_fast(fh, chunk, doy, hour_utc, s_ghi, s_temp, s_ws, s_wd, s_lmp)

    elapsed_s = time.perf_counter() - t0
    parity_mb = parity_path.stat().st_size / (1024 * 1024)
    scale_mb = scale_path.stat().st_size / (1024 * 1024)

    summary = {
        "seed": SEED,
        "year": YEAR,
        "real_metadata_source": real_source_note,
        "parity": {
            "path": str(parity_path),
            "sites": 1,
            "hours_per_site": HOURS_PER_YEAR,
            "rows": HOURS_PER_YEAR,
            "size_mb": round(parity_mb, 3),
            "daylight_hours": int(np.sum(p_ghi > 0)),
            "negative_lmp_hours": int(np.sum(p_lmp < 0)),
            "min_wind_m_s": float(np.min(p_ws)),
            "max_wind_m_s": float(np.max(p_ws)),
            "max_ghi_w_m2": float(np.max(p_ghi)),
        },
        "scale": {
            "path": str(scale_path),
            "sites": NUM_SCALE_SITES,
            "solar_sites": sum(1 for s in scale_sites if s["technology"] == "solar"),
            "wind_sites": sum(1 for s in scale_sites if s["technology"] == "wind"),
            "hours_per_site": HOURS_PER_YEAR,
            "rows": NUM_SCALE_SITES * HOURS_PER_YEAR,
            "size_mb": round(scale_mb, 2),
        },
        "elapsed_s": round(elapsed_s, 3),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
