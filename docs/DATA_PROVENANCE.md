# Data Provenance

This document records the primary public agency datasets used for empirical validation and calibration in `windsolar-rs`, alongside the deterministic benchmark datasets generated locally.

## 1. Real Agency Datasets (`$REAL_DATA_DIR`)

The following real public datasets from the U.S. Energy Information Administration (EIA) are read directly from `$REAL_DATA_DIR` (external to the git repository; no file > 2 MB is committed):

1. **EIA Form 860 — Schedule 3, Operable Generator Data (2025)**
   - **Agency / Source:** U.S. Energy Information Administration (EIA), Form EIA-860.
   - **Local File:** `$REAL_DATA_DIR/eia_form860_generators_real.csv`
   - **Total CSV Lines:** 15,001 lines (1 title banner row + 1 header row + 14,999 operable generator rows).
   - **Loader:** `windsolar_core::io::load_eia860_renewables` filters operable wind (`WND` / `WT`, `WS`) and solar (`SUN` / `PV`) generators with positive `Nameplate Capacity (MW)`.
   - **Usage:** Validated in `crates/windsolar-core/tests/integration_tests.rs` (`real_eia860_and_eia923_files_parse_cleanly_when_present`) and used by `benchmarks/generate_data.py` to sample authentic U.S. state locations and solar AC nameplate capacities for the 500-site scale benchmark.

2. **EIA Form 923 — Generation and Fuel Data**
   - **Agency / Source:** U.S. Energy Information Administration (EIA), Form EIA-923.
   - **Local File:** `$REAL_DATA_DIR/eia_form923_gen_fuel_real.csv`
   - **Total CSV Lines:** 7,959 lines (including multi-line quoted headers).
   - **Loader:** `windsolar_core::io::load_eia923_renewables` extracts monthly and annual `Net Generation (Megawatthours)` for wind (`WND` / `WT`, `WS`) and solar (`SUN` / `PV`) reporting plants.
   - **Usage:** Validated in `crates/windsolar-core/tests/integration_tests.rs` (`real_eia860_and_eia923_files_parse_cleanly_when_present`), supported directly by `windsolar estimate --input <eia923.csv>`, and checked in `benchmarks/compare_parity.py` (Rust vs Python/SciPy parity across 2,144 renewable plants).

## 2. Deterministic Benchmark Datasets (`benchmarks/data/`, gitignored)

Generated deterministically (`seed = 42`) by `benchmarks/generate_data.py` and excluded from git tracking via `.gitignore` (`benchmarks/data/*.csv`):

- `benchmarks/data/parity.csv`: 1 utility-scale site x 8,760 hourly rows spanning Erbs/DISC clearness regimes, nighttime zero-GHI hours, PVWatts inverter clipping, Weibull cut-in/ramp/rated wind speeds, 360-degree wind directions, and negative wholesale LMPs.
- `benchmarks/data/scale.csv`: 500 sites x 8,760 hourly rows (4,380,000 site-hours) calibrated with EIA Form 860 plant states and solar capacities when `$REAL_DATA_DIR/eia_form860_generators_real.csv` is present.
