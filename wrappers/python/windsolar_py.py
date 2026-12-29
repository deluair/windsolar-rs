"""Zero-extra-crate Python wrapper for the pure-Rust ``windsolar`` CLI engine.

Calls the compiled ``windsolar`` binary (from crate ``windsolar-cli``) via
``subprocess`` with automatic temporary CSV marshaling and RFC 8259 JSON
parsing, returning typed results containing ``numpy.ndarray`` outputs.

Supported workflows:
- ``estimate``: Full solar/wind physics (Spencer/Erbs/DISC/Hay-Davies/PVWatts
  v5, Weibull MLE, IEC cubic-spline power curve, Jensen/Katic wake model),
  Hirth (2013) merchant capture-price & value-factor metrics, and 30-year
  Circular Block Bootstrap P50/P90/P99 revenue risk (plus EIA Form 923 CSVs).
- ``weibull_mle``: Safeguarded log-space Newton-Raphson 2-parameter Weibull MLE
  with exact observed Fisher information standard errors.
- ``solar_sim``: Single-hour astronomical solar position, Erbs/DISC
  decomposition, Hay-Davies POA irradiance, and PVWatts v5 AC power/clipping.
- ``wake_eval``: Jensen/Katic wind-farm wake-loss array efficiency.
- ``risk_bootstrap``: Single-site 30-year block-bootstrap P50/P90/P99 risk.
- ``parity`` / ``demo``: Full parity suite and 4-site hybrid portfolio demo.

Quick doctest (requires compiled ``windsolar`` release/debug binary):

>>> import numpy as np
>>> s = solar_sim(lat=33.45, lon=-112.07, doy=172, hour=19.5, ghi=900.0)
>>> round(s.zenith_deg, 4), round(s.p_ac_kw, 2)
(9.9964, 626.79)
>>> s.irradiance_w_m2.shape, s.power_kw.dtype == np.float64
((3,), True)
>>> w = wake_eval(turbines=4, spacing_d=7.0, speed=8.5, dir_deg=270.0)
>>> round(w.array_efficiency, 6)
0.829498
>>> speeds = np.array([5.1, 6.4, 7.2, 8.8, 9.5, 10.1, 6.9, 7.7, 8.2, 6.0])
>>> wb = weibull_mle(speeds)
>>> wb.params.shape, wb.std_errors.shape
((2,), (2,))
>>> bool(wb.shape_k > 4.0 and wb.scale_c > 7.5 and wb.n_valid == 10)
True
>>> hours = np.arange(48, dtype=np.float64)
>>> panel = {
...     "site_id": "AZ-DEMO",
...     "year": 2025,
...     "day_of_year": 170 + (hours // 24).astype(int),
...     "hour_utc": (hours % 24) + 0.5,
...     "latitude_deg": 33.45,
...     "longitude_deg": -112.07,
...     "elevation_m": 331.0,
...     "ghi_w_m2": 900.0 * np.maximum(0.0, np.cos((hours % 24 - 19.0) * np.pi / 12.0)),
...     "temp_air_c": 22.0 + 8.0 * np.maximum(0.0, np.cos((hours % 24 - 19.0) * np.pi / 12.0)),
...     "wind_speed_m_s": 4.0 + 2.0 * np.sin(hours * 0.3),
...     "wind_dir_deg": 270.0,
...     "lmp_usd_mwh": 38.0 + 10.0 * np.cos(hours * 0.25),
...     "technology": "solar",
...     "capacity_mw": 50.0,
...     "tilt_deg": 25.0,
...     "azimuth_deg": 180.0,
... }
>>> est = estimate(panel, reps=40, horizon=5, block_hours=24, seed=42, threads=2)
>>> est.num_sites, est.total_site_hours, est.npv_quantiles.shape
(1, 48, (3,))
>>> bool(est.npv_quantiles[0] >= est.npv_quantiles[1] >= est.npv_quantiles[2])
True
>>> est.site_matrix.shape
(1, 8)
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SITE_MATRIX_COLUMNS",
    "Eia923Result",
    "EstimateResult",
    "ParityResult",
    "RiskBootstrapResult",
    "SolarSimResult",
    "WakeResult",
    "WeibullResult",
    "WindsolarClient",
    "WindsolarError",
    "demo",
    "estimate",
    "find_windsolar_binary",
    "parity",
    "risk_bootstrap",
    "solar_sim",
    "wake_eval",
    "weibull_mle",
]

SITE_MATRIX_COLUMNS: tuple[str, ...] = (
    "capacity_mw",
    "capacity_factor",
    "capture_price_usd_mwh",
    "value_factor",
    "mean_array_efficiency",
    "npv_p50_usd",
    "npv_p90_usd",
    "npv_p99_usd",
)

_SITE_METRIC_KEYS: tuple[str, ...] = (
    "capacity_mw",
    "capacity_factor",
    "baseload_price_usd_mwh",
    "capture_price_usd_mwh",
    "value_factor",
    "mean_array_efficiency",
    "total_clipped_mwh",
    "weibull_k",
    "weibull_c",
    "weibull_se_k",
    "weibull_se_c",
    "weibull_log_likelihood",
    "npv_p50_usd",
    "npv_p90_usd",
    "npv_p99_usd",
    "p90_to_p50_ratio",
)

_REQUIRED_HOURLY_ALIASES: tuple[tuple[str, ...], ...] = (
    ("site_id", "station_id"),
    ("day_of_year", "doy"),
    ("hour_utc", "hour"),
    ("latitude_deg", "latitude", "lat"),
    ("longitude_deg", "longitude", "lon"),
    ("ghi_w_m2", "ghi"),
    ("temp_air_c", "temp_c", "temperature_c"),
    ("wind_speed_m_s", "wind_speed"),
    ("lmp_usd_mwh", "lmp", "price_usd_mwh"),
)

_INTEGER_COLS: frozenset[str] = frozenset({"year", "day_of_year", "doy"})
_OPTIONAL_NULLABLE_COLS: frozenset[str] = frozenset(
    {
        "pressure_pa",
        "capacity_mw",
        "tilt_deg",
        "azimuth_deg",
        "technology",
        "tech",
        "asset_type",
    }
)


class WindsolarError(RuntimeError):
    """Raised when the underlying ``windsolar`` Rust binary exits with an error."""

    def __init__(self, returncode: int, stderr: str, cmd: Sequence[str]) -> None:
        self.returncode = returncode
        self.stderr = stderr.strip()
        self.cmd = tuple(cmd)
        detail = self.stderr or f"exit status {returncode}"
        super().__init__(f"windsolar CLI failed (rc={returncode}): {detail}")


@dataclass(frozen=True)
class EstimateResult:
    """Structured output from ``windsolar estimate`` or ``windsolar demo --json``."""

    command: str
    num_sites: int
    total_site_hours: int
    solar_sites: int
    wind_sites: int
    total_capacity_mw: float
    total_generation_mwh: float
    fleet_capacity_factor: float
    fleet_baseload_price_usd_mwh: float
    fleet_capture_price_usd_mwh: float
    fleet_value_factor: float | None
    mean_weibull_k: float | None
    mean_weibull_c: float | None
    mean_wake_array_efficiency: float | None
    total_clipped_mwh: float
    portfolio_npv_mean_usd: float
    portfolio_npv_std_usd: float
    portfolio_npv_p50_usd: float
    portfolio_npv_p90_usd: float
    portfolio_npv_p99_usd: float
    portfolio_cvar_p90_usd: float
    portfolio_annual_revenue_p50_usd: float
    portfolio_annual_revenue_p90_usd: float
    sum_standalone_p90_npv_usd: float
    diversification_benefit_p90_usd: float
    portfolio_p90_to_p50_ratio: float
    elapsed_ms: float
    npv_quantiles: np.ndarray
    site_ids: np.ndarray
    site_metrics: dict[str, np.ndarray]
    site_matrix: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class Eia923Result:
    """Structured output from ``windsolar estimate`` on an EIA Form 923 CSV."""

    num_plants: int
    solar_plants: int
    wind_plants: int
    total_solar_generation_mwh: float
    total_wind_generation_mwh: float
    total_generation_mwh: float
    annual_gen_weibull_k: float | None
    annual_gen_weibull_c: float | None
    annual_gen_weibull_se_k: float | None
    annual_gen_weibull_se_c: float | None
    monthly_generation_mwh: np.ndarray
    weibull_params: np.ndarray
    weibull_std_errors: np.ndarray
    elapsed_ms: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class WeibullResult:
    """Structured output from ``windsolar weibull-mle``."""

    n_valid: int
    n_censored_calm: int
    shape_k: float
    scale_c: float
    bias_corrected_k: float
    std_err_k: float
    std_err_c: float
    log_likelihood: float
    aic: float
    bic: float
    iterations: int
    score_residual: float
    params: np.ndarray
    std_errors: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class SolarSimResult:
    """Structured output from ``windsolar solar-sim``."""

    zenith_deg: float
    azimuth_deg: float
    air_mass_absolute: float | None
    dni_w_m2: float
    dhi_w_m2: float
    poa_global_w_m2: float
    cell_temp_c: float
    p_dc_kw: float
    p_ac_kw: float
    clipped_kw: float
    irradiance_w_m2: np.ndarray
    power_kw: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class WakeResult:
    """Structured output from ``windsolar wake-eval``."""

    n_turbines: int
    gross_power_kw: float
    net_power_kw: float
    array_efficiency: float
    wake_loss_frac: float
    power_kw: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class RiskBootstrapResult:
    """Structured output from ``windsolar risk-bootstrap``."""

    site_id: str
    capacity_factor: float
    capture_price_usd_mwh: float
    value_factor: float | None
    npv_p50_usd: float
    npv_p90_usd: float
    npv_p99_usd: float
    p90_to_p50_ratio: float
    npv_quantiles: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class ParityResult:
    """Structured output from ``windsolar parity``."""

    site_id: str
    n_sites: int
    n_rows: int
    n_hours: int
    solar: dict[str, Any]
    wind: dict[str, Any]
    risk: dict[str, Any]
    sample_hours: dict[str, np.ndarray]
    elapsed_ms: float
    raw: dict[str, Any]


def find_windsolar_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``windsolar`` Rust CLI binary.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``WINDSOLAR_BIN`` environment variable.
    3. ``$CARGO_TARGET_DIR/{release,debug}/windsolar``.
    4. Repo-relative and CWD-relative ``target/{release,debug}/windsolar``.
    5. ``PATH`` lookup for ``windsolar`` or ``windsolar-cli``.
    """
    exe_names = ("windsolar.exe", "windsolar-cli.exe") if os.name == "nt" else ("windsolar", "windsolar-cli")

    if binary is not None:
        explicit = Path(binary).expanduser().resolve()
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Explicit windsolar binary not found: {explicit}")

    env_bin = os.environ.get("WINDSOLAR_BIN")
    if env_bin:
        cand = Path(env_bin).expanduser().resolve()
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"WINDSOLAR_BIN points to missing file: {cand}")

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(ct / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(base / "target" / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    for name in ("windsolar", "windsolar-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate the compiled `windsolar` binary. "
        "Build it with `cargo build --release` or set WINDSOLAR_BIN=/path/to/windsolar."
    )


def _run_cli(args: Sequence[str], binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    bin_path = find_windsolar_binary(binary)
    cmd = [str(bin_path), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise WindsolarError(proc.returncode, proc.stderr, cmd)
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise WindsolarError(
            proc.returncode,
            f"Invalid JSON returned by windsolar: {exc}\nstdout={proc.stdout[:400]}",
            cmd,
        ) from exc
    if not isinstance(parsed, dict):
        raise WindsolarError(proc.returncode, "Expected top-level JSON object from windsolar", cmd)
    return parsed


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _is_scalar(obj: Any) -> bool:
    return isinstance(obj, (str, bytes, int, float, bool, np.generic)) or obj is None


def _format_csv_cell(col_norm: str, value: Any) -> str:
    if value is None:
        if col_norm in _OPTIONAL_NULLABLE_COLS:
            return ""
        raise ValueError(f"Missing (None) value in required column `{col_norm}`")

    if isinstance(value, (str, bytes)):
        s = value.decode("utf-8") if isinstance(value, bytes) else value
        return s.strip()

    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            if col_norm in _OPTIONAL_NULLABLE_COLS:
                return ""
            raise ValueError(f"Non-finite value ({fval}) in required column `{col_norm}`")
        if col_norm in _INTEGER_COLS:
            rounded = round(fval)
            if abs(fval - rounded) > 1e-9:
                raise ValueError(f"Column `{col_norm}` requires integer values, got {fval}")
            return str(int(rounded))
        return f"{fval:.17g}"

    return str(value)


def _normalize_tabular_columns(data: Any) -> tuple[list[str], dict[str, list[Any]], int]:
    """Normalize dict/DataFrame/structured-array/row-records into equal-length column lists."""
    # 1. Structured NumPy array
    if isinstance(data, np.ndarray):
        if data.dtype.names is None:
            raise TypeError(
                "Hourly input ndarray must be a structured array with named fields "
                "(or pass a dict of 1-D NumPy arrays / DataFrame / CSV path)."
            )
        headers = list(data.dtype.names)
        n_rows = int(data.shape[0])
        cols = {h: data[h].tolist() for h in headers}
        return headers, cols, n_rows

    # 2. Duck-typed pandas/polars DataFrame
    if hasattr(data, "columns") and hasattr(data, "__getitem__") and not isinstance(data, Mapping):
        headers = [str(c) for c in data.columns]
        n_rows = len(data)
        cols: dict[str, list[Any]] = {}
        for h in headers:
            col_obj = data[h]
            cols[h] = col_obj.tolist() if hasattr(col_obj, "tolist") else list(col_obj)
        return headers, cols, n_rows

    # 3. Columnar mapping (dict of arrays/lists/scalars)
    if isinstance(data, Mapping):
        headers = [str(k) for k in data]
        n_rows: int | None = None
        materialized: dict[str, list[Any] | Any] = {}
        for h in headers:
            v = data[h]
            if _is_scalar(v):
                materialized[h] = v
            else:
                seq = v.tolist() if isinstance(v, np.ndarray) else list(v)
                if n_rows is None:
                    n_rows = len(seq)
                elif len(seq) != n_rows:
                    raise ValueError(
                        f"Column `{h}` has length {len(seq)}, expected {n_rows}"
                    )
                materialized[h] = seq
        if n_rows is None:
            n_rows = 1 if headers else 0
        cols = {
            h: ([v] * n_rows if _is_scalar(v) else v)
            for h, v in materialized.items()
        }
        return headers, cols, n_rows

    # 4. Sequence of row dicts
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        rows = list(data)
        if not rows:
            raise ValueError("Hourly input sequence is empty")
        if not isinstance(rows[0], Mapping):
            raise TypeError("Sequence input must contain row dicts (Mapping[str, Any])")
        headers = [str(k) for k in rows[0]]
        cols = {h: [row.get(h) for row in rows] for h in headers}
        return headers, cols, len(rows)

    raise TypeError(
        "Unsupported tabular input type; expected CSV path, dict of arrays, "
        "structured NumPy array, DataFrame, or sequence of dicts."
    )


def _write_hourly_csv(data: Any, dest: Path, *, require_full_record: bool = False) -> None:
    headers, cols, n_rows = _normalize_tabular_columns(data)
    if n_rows == 0:
        raise ValueError("Hourly input contains zero rows")

    norm_present = {h.strip().lower() for h in headers}
    for aliases in _REQUIRED_HOURLY_ALIASES:
        if not any(a in norm_present for a in aliases):
            raise ValueError(
                f"Missing required hourly column (expected one of {aliases}; got {headers})"
            )

    # Ensure defaults required by `risk-bootstrap` (load_hourly_site_records) when absent
    if require_full_record:
        if "year" not in norm_present:
            headers.append("year")
            cols["year"] = [2025] * n_rows
            norm_present.add("year")
        if "elevation_m" not in norm_present and "elevation" not in norm_present:
            headers.append("elevation_m")
            cols["elevation_m"] = [0.0] * n_rows
            norm_present.add("elevation_m")
        if "wind_dir_deg" not in norm_present and "wind_dir" not in norm_present:
            headers.append("wind_dir_deg")
            cols["wind_dir_deg"] = [270.0] * n_rows
            norm_present.add("wind_dir_deg")

    norm_headers = [h.strip().lower() for h in headers]
    col_lists = [cols[h] for h in headers]

    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(n_rows):
            writer.writerow(
                [_format_csv_cell(norm_headers[j], col_lists[j][i]) for j in range(len(headers))]
            )


def _write_series_csv(values: Any, col_name: str, dest: Path) -> None:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Wind speed array is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Wind speed array contains NaN or infinite values")
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([col_name])
        for v in arr:
            writer.writerow([f"{float(v):.17g}"])


def _parse_estimate_result(payload: dict[str, Any]) -> EstimateResult | Eia923Result:
    if payload.get("mode") == "eia923_renewables":
        monthly = np.asarray(payload.get("monthly_generation_mwh", []), dtype=np.float64)
        k = _opt_float(payload.get("annual_gen_weibull_k"))
        c = _opt_float(payload.get("annual_gen_weibull_c"))
        se_k = _opt_float(payload.get("annual_gen_weibull_se_k"))
        se_c = _opt_float(payload.get("annual_gen_weibull_se_c"))
        params = np.array(
            [np.nan if k is None else k, np.nan if c is None else c], dtype=np.float64
        )
        std_errs = np.array(
            [np.nan if se_k is None else se_k, np.nan if se_c is None else se_c],
            dtype=np.float64,
        )
        return Eia923Result(
            num_plants=int(payload["num_plants"]),
            solar_plants=int(payload["solar_plants"]),
            wind_plants=int(payload["wind_plants"]),
            total_solar_generation_mwh=float(payload["total_solar_generation_mwh"]),
            total_wind_generation_mwh=float(payload["total_wind_generation_mwh"]),
            total_generation_mwh=float(payload["total_generation_mwh"]),
            annual_gen_weibull_k=k,
            annual_gen_weibull_c=c,
            annual_gen_weibull_se_k=se_k,
            annual_gen_weibull_se_c=se_c,
            monthly_generation_mwh=monthly,
            weibull_params=params,
            weibull_std_errors=std_errs,
            elapsed_ms=float(payload["elapsed_ms"]),
            raw=payload,
        )

    sites_raw: list[dict[str, Any]] = payload.get("sites", [])
    site_ids = np.array([str(s["site_id"]) for s in sites_raw], dtype=str)
    site_metrics: dict[str, np.ndarray] = {}
    for key in _SITE_METRIC_KEYS:
        vals = [
            np.nan if s.get(key) is None else float(s[key])
            for s in sites_raw
        ]
        site_metrics[key] = np.asarray(vals, dtype=np.float64)

    if sites_raw:
        site_matrix = np.column_stack([site_metrics[col] for col in SITE_MATRIX_COLUMNS])
    else:
        site_matrix = np.empty((0, len(SITE_MATRIX_COLUMNS)), dtype=np.float64)

    p50 = float(payload["portfolio_npv_p50_usd"])
    p90 = float(payload["portfolio_npv_p90_usd"])
    p99 = float(payload["portfolio_npv_p99_usd"])

    return EstimateResult(
        command=str(payload.get("command", "estimate")),
        num_sites=int(payload["num_sites"]),
        total_site_hours=int(payload["total_site_hours"]),
        solar_sites=int(payload["solar_sites"]),
        wind_sites=int(payload["wind_sites"]),
        total_capacity_mw=float(payload["total_capacity_mw"]),
        total_generation_mwh=float(payload["total_generation_mwh"]),
        fleet_capacity_factor=float(payload["fleet_capacity_factor"]),
        fleet_baseload_price_usd_mwh=float(payload["fleet_baseload_price_usd_mwh"]),
        fleet_capture_price_usd_mwh=float(payload["fleet_capture_price_usd_mwh"]),
        fleet_value_factor=_opt_float(payload.get("fleet_value_factor")),
        mean_weibull_k=_opt_float(payload.get("mean_weibull_k")),
        mean_weibull_c=_opt_float(payload.get("mean_weibull_c")),
        mean_wake_array_efficiency=_opt_float(payload.get("mean_wake_array_efficiency")),
        total_clipped_mwh=float(payload["total_clipped_mwh"]),
        portfolio_npv_mean_usd=float(payload["portfolio_npv_mean_usd"]),
        portfolio_npv_std_usd=float(payload["portfolio_npv_std_usd"]),
        portfolio_npv_p50_usd=p50,
        portfolio_npv_p90_usd=p90,
        portfolio_npv_p99_usd=p99,
        portfolio_cvar_p90_usd=float(payload["portfolio_cvar_p90_usd"]),
        portfolio_annual_revenue_p50_usd=float(payload["portfolio_annual_revenue_p50_usd"]),
        portfolio_annual_revenue_p90_usd=float(payload["portfolio_annual_revenue_p90_usd"]),
        sum_standalone_p90_npv_usd=float(payload["sum_standalone_p90_npv_usd"]),
        diversification_benefit_p90_usd=float(payload["diversification_benefit_p90_usd"]),
        portfolio_p90_to_p50_ratio=float(payload["portfolio_p90_to_p50_ratio"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        npv_quantiles=np.array([p50, p90, p99], dtype=np.float64),
        site_ids=site_ids,
        site_metrics=site_metrics,
        site_matrix=site_matrix,
        raw=payload,
    )


def estimate(
    data: str | os.PathLike[str] | Mapping[str, Any] | np.ndarray | Sequence[Mapping[str, Any]] | Any,
    *,
    reps: int = 500,
    horizon: int = 30,
    block_hours: int = 168,
    seed: int = 20260101,
    model: str = "erbs",
    tech: str = "auto",
    calm_threshold: float = 0.0,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> EstimateResult | Eia923Result:
    """Run the full ``windsolar estimate`` pipeline on an hourly panel or EIA-923 CSV.

    Parameters
    ----------
    data:
        Path to an existing CSV file (hourly site panel or EIA Form 923), a dict
        of NumPy arrays/lists (scalars broadcast automatically), a structured
        NumPy array, a pandas/polars DataFrame, or a list of row dicts.
    reps, horizon, block_hours, seed:
        Circular Block Bootstrap parameters.
    model:
        Solar DNI/DHI decomposition model: ``"erbs"`` or ``"disc"``.
    tech:
        Site technology policy: ``"auto"``, ``"solar"``, ``"wind"``, or ``"mixed"``.
    calm_threshold:
        Calm wind censoring threshold in m/s (default ``0.0``).
    threads:
        Optional worker thread count (``>= 1``).
    binary:
        Optional explicit path to the compiled ``windsolar`` executable.
    """
    base_args = [
        "estimate",
        "--reps",
        str(int(reps)),
        "--horizon",
        str(int(horizon)),
        "--block-hours",
        str(int(block_hours)),
        "--seed",
        str(int(seed)),
        "--model",
        str(model),
        "--tech",
        str(tech),
        "--calm-threshold",
        f"{float(calm_threshold):.17g}",
    ]
    if threads is not None:
        base_args.extend(["--threads", str(int(threads))])

    if isinstance(data, (str, os.PathLike)):
        csv_path = Path(data)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {csv_path}")
        payload = _run_cli([*base_args, "--input", str(csv_path)], binary=binary)
        return _parse_estimate_result(payload)

    with tempfile.TemporaryDirectory(prefix="windsolar_py_") as tmpdir:
        tmp_csv = Path(tmpdir) / "hourly_input.csv"
        _write_hourly_csv(data, tmp_csv, require_full_record=False)
        payload = _run_cli([*base_args, "--input", str(tmp_csv)], binary=binary)
        return _parse_estimate_result(payload)


def weibull_mle(
    wind_speed: str | os.PathLike[str] | np.ndarray | Sequence[float] | Any,
    *,
    col: str = "wind_speed_m_s",
    calm_threshold: float | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> WeibullResult:
    """Fit a 2-parameter Weibull distribution via safeguarded Newton-Raphson MLE.

    Accepts a 1-D NumPy array / Python sequence of wind speeds or a CSV path.
    """
    extra: list[str] = ["--col", col]
    if calm_threshold is not None:
        extra.extend(["--calm-threshold", f"{float(calm_threshold):.17g}"])

    if isinstance(wind_speed, (str, os.PathLike)):
        csv_path = Path(wind_speed)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {csv_path}")
        payload = _run_cli(["weibull-mle", "--input", str(csv_path), *extra], binary=binary)
    else:
        with tempfile.TemporaryDirectory(prefix="windsolar_py_") as tmpdir:
            tmp_csv = Path(tmpdir) / "wind_speeds.csv"
            _write_series_csv(wind_speed, col, tmp_csv)
            payload = _run_cli(["weibull-mle", "--input", str(tmp_csv), *extra], binary=binary)

    k = float(payload["shape_k"])
    c = float(payload["scale_c"])
    se_k = float(payload["std_err_k"])
    se_c = float(payload["std_err_c"])
    return WeibullResult(
        n_valid=int(payload["n_valid"]),
        n_censored_calm=int(payload["n_censored_calm"]),
        shape_k=k,
        scale_c=c,
        bias_corrected_k=float(payload["bias_corrected_k"]),
        std_err_k=se_k,
        std_err_c=se_c,
        log_likelihood=float(payload["log_likelihood"]),
        aic=float(payload["aic"]),
        bic=float(payload["bic"]),
        iterations=int(payload["iterations"]),
        score_residual=float(payload["score_residual"]),
        params=np.array([k, c], dtype=np.float64),
        std_errors=np.array([se_k, se_c], dtype=np.float64),
        raw=payload,
    )


def solar_sim(
    *,
    lat: float = 33.4484,
    lon: float = -112.0740,
    elev: float = 331.0,
    doy: int = 172,
    hour: float = 19.5,
    ghi: float = 920.0,
    temp: float = 34.0,
    wind: float = 3.5,
    tilt: float = 25.0,
    model: str = "erbs",
    binary: str | os.PathLike[str] | None = None,
) -> SolarSimResult:
    """Evaluate single-hour solar geometry, Erbs/DISC, Hay-Davies POA, and PVWatts v5."""
    args = [
        "solar-sim",
        "--lat",
        f"{float(lat):.17g}",
        "--lon",
        f"{float(lon):.17g}",
        "--elev",
        f"{float(elev):.17g}",
        "--doy",
        str(int(doy)),
        "--hour",
        f"{float(hour):.17g}",
        "--ghi",
        f"{float(ghi):.17g}",
        "--temp",
        f"{float(temp):.17g}",
        "--wind",
        f"{float(wind):.17g}",
        "--tilt",
        f"{float(tilt):.17g}",
        "--model",
        str(model),
    ]
    payload = _run_cli(args, binary=binary)
    dni = float(payload["dni_w_m2"])
    dhi = float(payload["dhi_w_m2"])
    poa = float(payload["poa_global_w_m2"])
    p_dc = float(payload["p_dc_kw"])
    p_ac = float(payload["p_ac_kw"])
    clip = float(payload["clipped_kw"])
    return SolarSimResult(
        zenith_deg=float(payload["zenith_deg"]),
        azimuth_deg=float(payload["azimuth_deg"]),
        air_mass_absolute=_opt_float(payload.get("air_mass_absolute")),
        dni_w_m2=dni,
        dhi_w_m2=dhi,
        poa_global_w_m2=poa,
        cell_temp_c=float(payload["cell_temp_c"]),
        p_dc_kw=p_dc,
        p_ac_kw=p_ac,
        clipped_kw=clip,
        irradiance_w_m2=np.array([dni, dhi, poa], dtype=np.float64),
        power_kw=np.array([p_dc, p_ac, clip], dtype=np.float64),
        raw=payload,
    )


def wake_eval(
    *,
    turbines: int = 16,
    spacing_d: float = 7.0,
    speed: float = 8.5,
    dir_deg: float = 270.0,
    kw: float = 0.075,
    binary: str | os.PathLike[str] | None = None,
) -> WakeResult:
    """Evaluate Jensen/Katic wind-farm wake-loss array efficiency."""
    args = [
        "wake-eval",
        "--turbines",
        str(int(turbines)),
        "--spacing-d",
        f"{float(spacing_d):.17g}",
        "--speed",
        f"{float(speed):.17g}",
        "--dir",
        f"{float(dir_deg):.17g}",
        "--kw",
        f"{float(kw):.17g}",
    ]
    payload = _run_cli(args, binary=binary)
    gross = float(payload["gross_power_kw"])
    net = float(payload["net_power_kw"])
    return WakeResult(
        n_turbines=int(payload["n_turbines"]),
        gross_power_kw=gross,
        net_power_kw=net,
        array_efficiency=float(payload["array_efficiency"]),
        wake_loss_frac=float(payload["wake_loss_frac"]),
        power_kw=np.array([gross, net], dtype=np.float64),
        raw=payload,
    )


def risk_bootstrap(
    data: str | os.PathLike[str] | Mapping[str, Any] | np.ndarray | Sequence[Mapping[str, Any]] | Any,
    *,
    capacity_mw: float = 100.0,
    reps: int = 1000,
    horizon: int = 30,
    block_hours: int = 168,
    seed: int = 20260101,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> RiskBootstrapResult:
    """Run single-site 30-year Circular Block Bootstrap P50/P90/P99 revenue risk."""
    base_args = [
        "risk-bootstrap",
        "--capacity-mw",
        f"{float(capacity_mw):.17g}",
        "--reps",
        str(int(reps)),
        "--horizon",
        str(int(horizon)),
        "--block-hours",
        str(int(block_hours)),
        "--seed",
        str(int(seed)),
    ]
    if threads is not None:
        base_args.extend(["--threads", str(int(threads))])

    if isinstance(data, (str, os.PathLike)):
        csv_path = Path(data)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {csv_path}")
        payload = _run_cli([*base_args, "--input", str(csv_path)], binary=binary)
    else:
        with tempfile.TemporaryDirectory(prefix="windsolar_py_") as tmpdir:
            tmp_csv = Path(tmpdir) / "site_hourly.csv"
            _write_hourly_csv(data, tmp_csv, require_full_record=True)
            payload = _run_cli([*base_args, "--input", str(tmp_csv)], binary=binary)

    p50 = float(payload["npv_p50_usd"])
    p90 = float(payload["npv_p90_usd"])
    p99 = float(payload["npv_p99_usd"])
    return RiskBootstrapResult(
        site_id=str(payload["site_id"]),
        capacity_factor=float(payload["capacity_factor"]),
        capture_price_usd_mwh=float(payload["capture_price_usd_mwh"]),
        value_factor=_opt_float(payload.get("value_factor")),
        npv_p50_usd=p50,
        npv_p90_usd=p90,
        npv_p99_usd=p99,
        p90_to_p50_ratio=float(payload["p90_to_p50_ratio"]),
        npv_quantiles=np.array([p50, p90, p99], dtype=np.float64),
        raw=payload,
    )


def parity(
    data: str | os.PathLike[str] | Mapping[str, Any] | np.ndarray | Sequence[Mapping[str, Any]] | Any,
    *,
    reps: int = 1000,
    horizon: int = 30,
    block_hours: int = 168,
    seed: int = 20260101,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> ParityResult:
    """Run ``windsolar parity`` and return structured dicts plus NumPy sample-hour arrays."""
    base_args = [
        "parity",
        "--reps",
        str(int(reps)),
        "--horizon",
        str(int(horizon)),
        "--block-hours",
        str(int(block_hours)),
        "--seed",
        str(int(seed)),
    ]
    if threads is not None:
        base_args.extend(["--threads", str(int(threads))])

    if isinstance(data, (str, os.PathLike)):
        csv_path = Path(data)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {csv_path}")
        payload = _run_cli([*base_args, "--input", str(csv_path)], binary=binary)
    else:
        with tempfile.TemporaryDirectory(prefix="windsolar_py_") as tmpdir:
            tmp_csv = Path(tmpdir) / "parity_input.csv"
            _write_hourly_csv(data, tmp_csv, require_full_record=False)
            payload = _run_cli([*base_args, "--input", str(tmp_csv)], binary=binary)

    sample_rows: list[dict[str, Any]] = payload.get("solar", {}).get("sample_hours", [])
    sample_arrays: dict[str, np.ndarray] = {}
    if sample_rows:
        for key in sample_rows[0]:
            vals = [np.nan if row.get(key) is None else float(row[key]) for row in sample_rows]
            sample_arrays[key] = np.asarray(vals, dtype=np.float64)

    return ParityResult(
        site_id=str(payload["site_id"]),
        n_sites=int(payload["n_sites"]),
        n_rows=int(payload["n_rows"]),
        n_hours=int(payload["n_hours"]),
        solar=dict(payload["solar"]),
        wind=dict(payload["wind"]),
        risk=dict(payload["risk"]),
        sample_hours=sample_arrays,
        elapsed_ms=float(payload["elapsed_ms"]),
        raw=payload,
    )


def demo(
    *,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> EstimateResult:
    """Run the built-in 4-site hybrid solar/wind portfolio demo in JSON mode."""
    args = ["demo", "--json"]
    if threads is not None:
        args.extend(["--threads", str(int(threads))])
    payload = _run_cli(args, binary=binary)
    res = _parse_estimate_result(payload)
    assert isinstance(res, EstimateResult)
    return res


class WindsolarClient:
    """Reusable client binding a specific ``windsolar`` binary and default thread count."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.binary = find_windsolar_binary(binary)
        self.threads = threads

    def estimate(self, data: Any, **kwargs: Any) -> EstimateResult | Eia923Result:
        kwargs.setdefault("threads", self.threads)
        return estimate(data, binary=self.binary, **kwargs)

    def weibull_mle(self, wind_speed: Any, **kwargs: Any) -> WeibullResult:
        return weibull_mle(wind_speed, binary=self.binary, **kwargs)

    def solar_sim(self, **kwargs: Any) -> SolarSimResult:
        return solar_sim(binary=self.binary, **kwargs)

    def wake_eval(self, **kwargs: Any) -> WakeResult:
        return wake_eval(binary=self.binary, **kwargs)

    def risk_bootstrap(self, data: Any, **kwargs: Any) -> RiskBootstrapResult:
        kwargs.setdefault("threads", self.threads)
        return risk_bootstrap(data, binary=self.binary, **kwargs)

    def parity(self, data: Any, **kwargs: Any) -> ParityResult:
        kwargs.setdefault("threads", self.threads)
        return parity(data, binary=self.binary, **kwargs)

    def demo(self, **kwargs: Any) -> EstimateResult:
        kwargs.setdefault("threads", self.threads)
        return demo(binary=self.binary, **kwargs)


def _run_example() -> None:
    client = WindsolarClient()
    print(f"Using Rust binary: {client.binary}")

    d = client.demo(threads=2)
    print(
        f"[demo] sites={d.num_sites} | CF={d.fleet_capacity_factor:.4f} | "
        f"capture=${d.fleet_capture_price_usd_mwh:.2f}/MWh | VF={d.fleet_value_factor:.4f} | "
        f"NPV [P50, P90, P99] ($M) = {np.round(d.npv_quantiles / 1e6, 2)}"
    )

    rng = np.random.default_rng(2026)
    speeds = 7.8 * rng.weibull(2.15, size=8760)
    wb = client.weibull_mle(speeds)
    print(
        f"[weibull_mle] params [k, c] = {np.round(wb.params, 4)} | "
        f"SE = {np.round(wb.std_errors, 4)} | LL = {wb.log_likelihood:.2f}"
    )

    s = client.solar_sim(lat=33.4484, lon=-112.0740, doy=172, hour=19.5, ghi=920.0)
    print(
        f"[solar_sim] zenith={s.zenith_deg:.3f} deg | "
        f"irradiance [DNI, DHI, POA] = {np.round(s.irradiance_w_m2, 2)} W/m2 | "
        f"power [DC, AC, clip] = {np.round(s.power_kw, 2)} kW"
    )

    wk = client.wake_eval(turbines=16, spacing_d=7.0, speed=8.5, dir_deg=270.0)
    print(
        f"[wake_eval] turbines={wk.n_turbines} | array_eff={wk.array_efficiency:.4f} | "
        f"power [gross, net] = {np.round(wk.power_kw, 1)} kW"
    )


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv[1:]:
        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
