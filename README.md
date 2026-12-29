# `windsolar-rs`

**Renewable Resource Physics & Merchant Economics in Pure Base Rust**

Exact astronomical solar position, Erbs/DISC DNI–DHI decomposition, Hay–Davies plane-of-array (POA) irradiance, NREL PVWatts v5 thermal and inverter clipping power, 2-parameter Weibull wind-speed MLE via safeguarded Newton–Raphson, IEC 61400-12-1 cubic-spline turbine power curves, Jensen/Katic wake-loss aerodynamics, Hirth (2013) merchant capture-price/value-factor accounting, and 30-year block-bootstrap P50/P90/P99 revenue risk — implemented in **zero-dependency IEEE-754 `f64` Rust**.

---

## 1. Overview & Why Pure Base Rust

Evaluating utility-scale renewable portfolios couples two workloads that are traditionally split across separate engineering tools and econometric scripts: (1) nonlinear hourly physics conversion (solar geometry, tilted irradiance, PV thermal derating and clipping, wind shear, air-density scaling, wake overlap, and Weibull MLE inference) and (2) correlated multi-year financial risk simulation (generation-weighted capture prices, value factors, negative-LMP curtailment, and spatially synchronized 30-year block-bootstrap quantiles). Running both stages across 500 sites × 8,760 hours (4.38 million site-hours) in interpreted environments introduces substantial compute, memory, and I/O overhead, while stitching together heterogeneous libraries exposes research pipelines to version drift and inconsistent numerical conventions.

`windsolar-rs` unifies the entire pipeline in two workspace crates with **zero external dependencies**:

- **`crates/windsolar-core/Cargo.toml`**: `[dependencies]` is empty. Only Rust `std` is used, including `std::thread::scope` for multi-core parallelism.
- **`crates/windsolar-cli/Cargo.toml`**: depends solely on `windsolar-core` (path dependency), with hand-written zero-dependency CLI parsing, CSV ingestion, and RFC 8259 IEEE-754 JSON emission.
- **`Cargo.lock`**: contains exactly two entries (`windsolar-core` and `windsolar-cli`).

Key engineering invariants enforced across both crates:

- `#![forbid(unsafe_code)]` in both `lib.rs` and `main.rs`.
- Zero `unwrap()` / `expect()` / `panic!()` in non-test library and CLI code; all validation and numerical failures return typed `Result<T, WindsolarError>`.
- Neumaier compensated summation (`KahanSum`), Welford online covariance, log-sum-exp stabilization, Horner polynomial evaluation, and exact factored Heron overlap geometry to eliminate catastrophic cancellation and overflow.
- Deterministic, thread-count-independent `Xoshiro256PlusPlus` Monte Carlo streams seeded via `SplitMix64` and Lemire's unbiased bounded integer sampler.
- 100% local CI via [`scripts/verify.sh`](scripts/verify.sh) (zero `.github/workflows/` files).

---

## 2. Live Measured Benchmarks

All figures in the primary table below come **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T05:16:55Z`, `primary_host`: `b3`).

### Benchmark Workload

- **Dataset:** `benchmarks/data/scale.csv` — **500 sites** (250 solar PV + 250 wind), **8,760 hours/site** (**4,380,000 site-hours**), **8,811.4 MW** total AC nameplate capacity, calibrated with U.S. EIA Form 860 operable generator states and solar capacities (see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)).
- **Computation:** Full Spencer/Erbs/Hay–Davies/PVWatts v5 hourly physics (250 solar sites); safeguarded log-space Newton–Raphson Weibull MLE (`max_iter = 100`, `tol = 1e-13`), natural $C^2$ cubic-spline IEC 61400-12-1 power curve, and 4-turbine Jensen/Katic wake model (250 wind sites); Hirth (2013) fleet metrics; and **30-year synchronized Circular Block Bootstrap** ($B = 500$, block length $\ell = 168\text{ h}$).
- **Timing protocol:** 1 cold run followed by 3 warm runs; reported medians are warm runs.

### Fleet Results (`benchmarks/results.json`)

| Engine Key (`Host`) | Runtime / Threads | Cold E2E (ms) | Warm Median E2E (ms) | Warm Min E2E (ms) | Warm Median Compute (ms) | Warm Min Compute (ms) | Throughput (site-hrs/s) | Peak RSS (MiB) | 8,760h Parity (ms) | Same-Host Speedup (E2E / Compute) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rust_ms5` (`ms5`) | Rust release, 18 threads | 728.52 | **689.31** | 683.54 | **63.79** | 63.50 | 68,665,850 | — | — | Baseline on `ms5` |
| `rust_m5` (`m5`) | Rust release, 10 threads | 801.22 | **835.73** | 835.50 | **148.58** | 144.25 | 29,478,936 | — | — | **2.17× / 10.51×** vs `r_m5` |
| `r_m5` (`m5`) | R 4.6.2 (2026-10-29) | — | 1,817.00 | 1,769.00 | 1,561.00 | 1,522.00 | — | — | 333.00 | — |
| `rust_m4` (`m4`) | Rust release, 10 threads | 892.84 | **901.58** | 895.74 | **167.01** | 166.94 | 26,225,314 | — | — | **3.85× / 15.76×** vs `python_m4` |
| `python_m4` (`m4`) | Python 3.12.13 / NumPy 2.6.0 | 3,651.60 | 3,473.02 | 3,462.77 | 2,632.87 | 2,629.28 | — | 3,012.28 | 32.63 | — |
| `rust_mm4` (`mm4`) | Rust release, 10 threads | 1,188.43 | **996.68** | 989.43 | **235.20** | 210.03 | 18,622,723 | — | — | **10.75× / 15.71×** vs `stata_mm4` |
| `stata_mm4` (`mm4`) | StataNow 19.5 SE | — | 10,717.00 | 10,691.00 | 3,695.00 | 3,497.00 | — | — | 847.00 | — |
| `python_b3` (`b3`) | Python 3.12.3 / NumPy 2.6.0 | 6,891.33 | 7,243.97 | 6,742.56 | 4,960.91 | 4,879.37 | — | 1,911.40 | 58.00 | — |

`—` indicates a field not recorded for that engine entry in `benchmarks/results.json`.

> **Missing Entries in `benchmarks/results.json` (Honest Accounting):** In the fleet run snapshot `benchmarks/results.json`, `engines.rust_b3` and `engines.rust_parity` are `null`, and the top-level summary objects `cross_arch`, `parity`, and `speedups` are empty (`{}`). Separately, the companion local `b3` (`agentbox3`, AMD Ryzen 7 6800H, 16 logical CPUs) verification output [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) records `windsolar` release measurements against `python_b3`: cold E2E **1,457.37 ms**, warm median E2E **1,308.02 ms**, warm median compute **286.40 ms** (**15,293,146 site-hrs/s**), peak RSS **733.89 MiB** (**5.54× E2E / 17.32× compute** and **2.60× lower peak RSS** than `python_b3`'s 1,911.40 MiB), plus **20.68 ms** on the 8,760-hour parity dataset and **25.35 ms** on real EIA Form 923 data (vs Python's **38.17 ms** on `b3` and **27.37 ms** on `m4`).

### Computed Scale & Real Empirical Outputs (`benchmarks/results.json`)

- **500-Site Fleet (`rust_m5` / identical across all 4 Rust hosts):**
  - Total annual generation: **24,918,836.96 MWh** across **8,811.4 MW** (fleet CF **0.322834**)
  - Time-weighted baseload price: **$34.6872/MWh**; generation-weighted capture price: **$28.5941/MWh**; fleet value factor: **0.824340**
  - Mean wind Weibull parameters: $k = \mathbf{2.051993}$, $c = \mathbf{8.517202\text{ m/s}}$; mean wake array efficiency: **0.976142**
  - Total PV inverter clipping loss: **24,770.31 MWh**
  - 30-year portfolio revenue NPV (`Xoshiro256PlusPlus`, $B = 500$): **P50 = $9,321.11M**, **P90 = $9,264.70M**, **P99 = $9,230.78M** (P90 spatial diversification benefit **$5.12M** over the sum of standalone site P90s)
- **Real EIA Form 923 Validation (`python_b3.eia923_real`, verified against Rust in `parity_summary.json`):**
  - **2,144** operable renewable plants (**1,423** solar, **721** wind), **362,466,134.53 MWh** total reported generation
  - Cross-plant annual-generation Weibull MLE: $k = \mathbf{0.748144 \pm 0.011870}$, $c = \mathbf{139,291.50 \pm 4,249.44\text{ MWh}}$

---

## 3. Mathematical Formulation & Implemented Estimators

Full derivations, edge-case guards, and numerical stability notes are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Astronomical Solar Position & Optical Air Mass (`solar`)

For day of year $n \in \{1,\dots,366\}$ and fractional UTC hour $h_{\text{UTC}} \in [0, 24)$, let $B = \frac{2\pi}{365}\!\left(n - 1 + \frac{h_{\text{UTC}} - 12}{24}\right)$. Using Spencer (1971) / Iqbal (1983) orbital series for eccentricity factor $E_0$, declination $\delta$, and Duffie & Beckman (2013, Eq. 1.5.3) Equation of Time $\text{EoT}$:

$$\text{TST} = 60\,h_{\text{UTC}} + 4\lambda + \text{EoT}, \qquad \omega = \operatorname{wrap}_{(-\pi,\pi]}\!\left(\frac{\pi}{180}\left[\frac{\text{TST}}{4} - 180\right]\right)$$

$$\cos\theta_z = \operatorname{clamp}\!\big(\sin\phi\sin\delta + \cos\phi\cos\delta\cos\omega,\; -1,\; 1\big), \qquad \gamma_s = \operatorname{atan2}\!\big(-\cos\delta\sin\omega,\; \cos\phi\sin\delta - \sin\phi\cos\delta\cos\omega\big) \bmod 2\pi$$

Optional Bennett (1982) atmospheric refraction yields $\theta_{z,\text{app}} \le \theta_z$. For $\theta_{z,\text{app}} < 90^\circ$, Kasten & Young (1989) relative and pressure-adjusted optical air mass are:

$$AM_r = \frac{1}{\cos\theta_{z,\text{app}} + 0.50572\,(96.07995 - \theta_{z,\text{app},\deg})^{-1.6364}}, \qquad AM_a = AM_r \frac{P}{P_0}$$

### 3.2 DNI / DHI Irradiance Decomposition (`solar`)

With clearness index $k_t = \operatorname{clamp}(\text{GHI} / (G_{\text{on}}\max(\cos\theta_z, \mu_{\min})),\, 0,\, 1)$ ($\mu_{\min} = 0.065$):

- **Erbs, Klein & Duffie (1982)** diffuse fraction $k_d = \text{DHI}/\text{GHI}$ (Horner-evaluated quartic for $0.22 < k_t \le 0.80$; $1 - 0.09\,k_t$ for $k_t \le 0.22$; $0.165$ for $k_t > 0.80$), enforcing radiative closure $\text{GHI} = \text{DNI}\cos\theta_z + \text{DHI}$.
- **Maxwell (1987) NREL DISC** beam transmittance $k_n = \max(0, k_{nc}(AM_a) - [a + b\exp(c\cdot AM_a)])$ with piecewise cubic $(a, b, c)$ split at $k_t = 0.60$ and air mass capped at $12.0$ inside the quartic $k_{nc}$.

### 3.3 Hay–Davies Plane-of-Array (POA) Irradiance (`solar`)

For fixed tilt $\beta$, surface azimuth $\gamma_p$, ground albedo $\rho_g$, angle of incidence $\theta$, anisotropy index $A_i = \operatorname{clamp}(\text{DNI}/G_{\text{on}}, 0, 1)$, and twilight-capped beam ratio $R_b = \max(0, \cos\theta)/\max(\cos\theta_z, \cos 85^\circ)$:

$$I_{\text{POA}} = \text{DNI}\max(0,\cos\theta) + \text{DHI}\!\left[A_i R_b + (1 - A_i)\frac{1 + \cos\beta}{2}\right] + \text{GHI}\,\rho_g\,\frac{1 - \cos\beta}{2}$$

### 3.4 PVWatts v5 Cell Temperature, DC Output & Inverter Clipping (`solar`)

Following King et al. (2004) and Dobos (2014, Eq. 10–13), with optional Fresnel/Snell glass-cover IAM ($n_2 = 1.526$, $KL = 0.004$) yielding $I_{\text{POA,eff}}$:

$$T_{\text{mod}} = I_{\text{POA,eff}}\exp(a + b\,v_w) + T_{\text{air}}, \qquad T_{\text{cell}} = T_{\text{mod}} + \frac{I_{\text{POA,eff}}}{1000}\,\Delta T$$

$$P_{\text{dc,net}} = (1 - L_{\text{sys}})\max\!\left(0,\; \frac{I_{\text{POA,eff}}}{1000}\,P_{\text{dc0}}\big[1 + \gamma_{\text{pdc}}(T_{\text{cell}} - 25)\big]\right)$$

With inverter loading ratio $\zeta = P_{\text{dc,net}} / (P_{\text{ac0}} / \eta_{\text{inv,nom}})$ and reference efficiency $\eta_{\text{inv,ref}} = 0.9637$:

$$\eta(\zeta) = \frac{\eta_{\text{inv,nom}}}{\eta_{\text{inv,ref}}}\!\left(-0.0162\,\zeta - \frac{0.0059}{\zeta} + 0.9858\right), \qquad P_{\text{ac}} = \begin{cases} 0, & \zeta \le 0 \text{ or } \eta(\zeta) \le 0 \\ \eta(\zeta)\,P_{\text{dc,net}}, & 0 < \zeta < 1 \text{ and } \eta(\zeta) > 0 \\ P_{\text{ac0}}, & \zeta \ge 1 \end{cases}$$

Clipping loss is $P_{\text{clip}} = \max(0,\, \eta_{\text{inv,nom}} P_{\text{dc,net}} - P_{\text{ac0}})$.

### 3.5 Two-Parameter Weibull Wind-Speed MLE (`wind`)

For positive speeds $v_1,\dots,v_n > 0$ ($x_i = \ln v_i$, $\bar{x} = n^{-1}\sum x_i$, $m = \max x_i$), substituting the exact concentrated scale $\ln\hat{c}(k) = m + k^{-1}\ln\!\left(n^{-1}\sum \exp(k(x_i - m))\right)$ yields a strictly decreasing log-space score ($\theta = \ln k$):

$$h(\theta) = e^{-\theta} + \bar{x} - \mu_w(e^\theta) = 0, \qquad h'(\theta) = -e^{-\theta} - e^\theta \sigma_w^2(e^\theta) < 0$$

Initialized at Menon's (1963) moment guess $k^{(0)} = \pi/(\sqrt{6}\,s_x)$, safeguarded bisection/Newton–Raphson converges to dual tolerance `1e-13` (score and step). Exact scale-invariant observed Fisher information standard errors use $D_0 = \hat{k}^{-2} + \sigma_w^2(\hat{k})$ and $\bar{\delta}_w = \mu_s(\hat{k}) + m - \ln\hat{c}$:

$$\operatorname{SE}(\hat{k}) = \frac{1}{\sqrt{n D_0}}, \qquad \operatorname{SE}(\hat{c}) = \frac{\hat{c}}{\hat{k}\sqrt{n}}\sqrt{1 + \frac{\bar{\delta}_w^2}{D_0}}, \qquad \widehat{\operatorname{Cov}}(\hat{k}, \hat{c}) = \frac{\hat{c}\,\bar{\delta}_w}{n\,\hat{k}\,D_0}$$

AIC, BIC ($p = 2$), Ross (1996) small-sample bias-corrected shape $\hat{k}_{\text{unbiased}} = \hat{k}(n-2)/(n-0.68)$, and Lanczos Gamma moments ($\mathbb{E}[V]$, $\operatorname{Var}(V)$, mean wind power density $\frac{1}{2}\rho c^3\Gamma(1+3/k)$) are returned alongside $(\hat{k}, \hat{c})$. Calm hours can be rejected or tracked as an empirical censored fraction $\hat{p}_0 = n_0/N$.

### 3.6 IEC 61400-12-1 Cubic-Spline Power Curve (`wind`)

Anemometer speeds extrapolate via power-law shear $v_{\text{hub}} = v_{\text{ref}}(z_{\text{hub}}/z_{\text{ref}})^\alpha$ and scale to standard air density $\rho_0 = 1.225\text{ kg m}^{-3}$ via $v_{\text{eq}} = v_{\text{hub}}(\rho/\rho_0)^{1/3}$. Certified knots fit a $C^2$ cubic spline supporting Natural (Thomas tridiagonal solver), Clamped, and Not-a-knot endpoint conditions, clamped to $[0, P_{\text{rated}}]$ inside $[v_{\text{cut-in}}, v_{\text{cut-out}}]$ and zero outside.

### 3.7 Jensen / Katic Wake-Loss Array Factor (`wind`)

Transforming turbine separations into wind-aligned coordinates $(x_{ij}, d_{ij})$ with linearly expanding wake radius $r_w(x_{ij}) = r_0 + k_w x_{ij}$ ($k_w = 0.075$ onshore, $0.040$ offshore) and exact Heron-form rotor–wake disk overlap fraction $\phi_{ij} \in [0,1]$:

$$\delta v_{ij} = \left(1 - \sqrt{1 - C_T(v_i)}\right)\!\left(\frac{r_0}{r_0 + k_w x_{ij}}\right)^2 \phi_{ij}, \qquad \delta V_j = \sqrt{\sum_{i:\, x_{ij} > 0} \delta v_{ij}^2} \quad\text{(Katic et al. 1986)}$$

Linear superposition is also supported. Effective inflow is $v_{\text{eff},j} = v_\infty\max(0, 1 - \delta V_j)$, evaluated in topological upwind-to-downwind order for speed-dependent $C_T(v)$, yielding array efficiency $\eta_{\text{array}} = P_{\text{net}} / P_{\text{gross}}$.

### 3.8 Hirth (2013) Merchant Economics & 30-Year Block Bootstrap (`economics`)

For hourly generation $G_t$ (MW), installed AC capacity $C$ (MW), duration $\Delta t$ (h), energy $E_t = G_t\Delta t$, and wholesale LMP $p_t$ (USD/MWh; negative prices supported):

$$\text{CF} = \frac{\sum_t E_t}{C\,T\,\Delta t}, \qquad p_{\text{cap}} = \frac{\sum_t E_t p_t}{\sum_t E_t}, \qquad \text{VF} = \frac{p_{\text{cap}}}{\bar{p}} = 1 + \rho(G,p)\,\frac{\sigma_G}{\bar{G}}\,\frac{\sigma_p}{\bar{p}}, \qquad c_{\text{profile}} = \bar{p} - p_{\text{cap}}$$

Economic curtailment delta during negative LMPs is $\Delta R_{\text{curt}} = \sum_{p_t < 0} E_t(-p_t)$. Multi-year risk resamples joint $(G_t, p_t)$ blocks using Circular Block (default $\ell = 168\text{ h}$), Moving Block, Stationary (geometric), or Annual Calendar-Year bootstrap kernels with **$O(1)$ circular prefix-sum lookup** ($168\times$ algorithmic speedup over naive hourly summation). Exceedance quantiles follow project-finance convention ($\text{P}\alpha = F^{-1}(1 - \alpha/100)$: $\text{P99} \le \text{P90} \le \text{P50} \le \text{P10}$) using Hyndman & Fan (1996) Type-7 interpolation, accompanied by downside CVaR and finite-sample Fisher–Pearson skewness/excess kurtosis.

### Primary References

- **Duffie, J. A., & Beckman, W. A. (2013).** *Solar Engineering of Thermal Processes* (4th ed.). Wiley.
- **Dobos, A. P. (2014).** *PVWatts Version 5 Manual*. NREL Technical Report NREL/TP-6A20-62641.
- **Jensen, N. O. (1983).** *A Note on Wind Generator Interaction*. Risø-M-2411, Risø National Laboratory.
- **Hirth, L. (2013).** The market value of variable renewables: The effect of solar wind power variability on their relative price. *Energy Economics*, 38, 218–236.
- **Additional citations implemented in `windsolar-core`:** Bennett (1982); Cohen (1965); Erbs, Klein & Duffie (1982); Hay & Davies (1980); Hyndman & Fan (1996); IEC 61400-12-1 (2017); Iqbal (1983); Kasten & Young (1989); Katic, Højstrup & Jensen (1986); King, Boyson & Kratochvil (2004); Künsch (1989); Maxwell (1987); Menon (1963); Neumaier (1974); Politis & Romano (1992, 1994); Ross (1996); Spencer (1971); Welford (1962).

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

This compiles `target/release/windsolar` with `opt-level = 3`, `lto = "fat"`, and `codegen-units = 1`, downloading zero crates from crates.io.

### CLI Commands

```bash
# Self-contained 4-site hybrid portfolio demo (human-readable or --json)
./target/release/windsolar demo
./target/release/windsolar demo --json

# Full estimator on hourly site CSV (or real EIA Form 923 CSV)
./target/release/windsolar estimate \
  --input benchmarks/data/parity.csv \
  --reps 1000 --horizon 30 --block-hours 168 --model erbs

# Exact parity suite (solar Erbs/DISC/POA/PVWatts, Weibull MLE, spline/wake, risk)
./target/release/windsolar parity \
  --input benchmarks/data/parity.csv \
  --output /tmp/rust_parity.json

# Cold + warm end-to-end and compute-only benchmark
./target/release/windsolar bench \
  --input benchmarks/data/scale.csv \
  --runs 3 --reps 500
```

Additional specialized subcommands: `solar-sim`, `weibull-mle`, `wake-eval`, `risk-bootstrap`, and `fleet-bench`. Run `./target/release/windsolar --help` for all flags.

### Rust Library API Example

```rust
use windsolar_core::{
    bootstrap_site_risk, compute_market_metrics, fit_weibull_mle, simulate_solar_hour,
    BootstrapConfig, CalmHandling, DecompositionModel, NewtonConfig, PvSystemSpec, Result,
    SiteHourlySeries, SiteLocation, SolarPositionConfig, SolarTimestamp,
};

fn main() -> Result<()> {
    // 1. Single-hour solar physics (Spencer + Erbs + Hay-Davies + PVWatts v5)
    let loc = SiteLocation {
        latitude_deg: 33.45,
        longitude_deg: -112.07,
        elevation_m: 330.0,
        pressure_pa: None,
    };
    let ts = SolarTimestamp { day_of_year: 167, hour_utc: 19.5 };
    let solar = simulate_solar_hour(
        &loc, ts, 980.0, 38.0, 3.2,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &PvSystemSpec { dc_capacity_kw: 100_000.0, ..PvSystemSpec::default() },
    )?;
    println!(
        "zenith={:.4} deg, POA={:.2} W/m2, AC={:.2} kW (clip={:.2} kW)",
        solar.position.zenith_deg, solar.poa.poa_global_w_m2,
        solar.pv.p_ac_kw, solar.pv.clipped_kw,
    );

    // 2. Two-parameter Weibull MLE with observed Fisher information SEs
    let speeds = [5.1, 6.4, 7.2, 8.8, 9.5, 10.1, 6.9, 7.7, 8.2, 6.0];
    let wfit = fit_weibull_mle(&speeds, CalmHandling::RejectNonPositive, &NewtonConfig::default())?;
    println!(
        "Weibull k={:.4} (SE {:.4}), c={:.4} (SE {:.4}), bias-corr k={:.4}",
        wfit.shape_k, wfit.std_err_k, wfit.scale_c, wfit.std_err_c, wfit.bias_corrected_k,
    );

    // 3. Hirth (2013) market metrics & 30-year Circular Block Bootstrap P50/P90/P99
    let gen_mw = vec![25.0; 8760];
    let price_usd_mwh = vec![35.0; 8760];
    let metrics = compute_market_metrics(&gen_mw, &price_usd_mwh, 100.0, 1.0)?;
    let series = SiteHourlySeries {
        site_id: "SITE-001".to_string(),
        capacity_mw: 100.0,
        generation_mw: gen_mw,
        price_usd_mwh,
        dt_hours: 1.0,
    };
    let risk = bootstrap_site_risk(&series, &BootstrapConfig::default(), 0)?;
    println!(
        "CF={:.4}, capture=${:.2}/MWh, VF={:?}, NPV P50=${:.2}M, P90=${:.2}M, P99=${:.2}M",
        metrics.capacity_factor, metrics.capture_price_usd_mwh, metrics.value_factor,
        risk.horizon_npv_risk.p50 / 1e6,
        risk.horizon_npv_risk.p90 / 1e6,
        risk.horizon_npv_risk.p99 / 1e6,
    );
    Ok(())
}
```

### Zero-Dependency Foreign Language Wrappers (Python, R & Stata)

Economics and finance researchers can invoke the compiled `windsolar` binary (`windsolar-cli`, zero additional Rust crates) directly from Python, R, or Stata. Each wrapper locates `target/release/windsolar` automatically (respecting `WINDSOLAR_BIN`, `CARGO_TARGET_DIR`, repo/CWD paths, and `PATH`), marshals tabular data through temporary CSV files, and parses the exact IEEE-754 JSON responses back into native structures.

- **Python ([`wrappers/python/windsolar_py.py`](wrappers/python/windsolar_py.py)):** Automatic CSV/JSON marshaling for CSV paths, dicts of NumPy arrays, structured arrays, or DataFrames, returning typed dataclasses with `numpy.ndarray` fields (`npv_quantiles`, `site_matrix`, `params`, `std_errors`).
  ```python
  import sys
  sys.path.insert(0, "wrappers/python")
  import windsolar_py as ws

  est = ws.estimate("benchmarks/data/parity.csv", reps=500, horizon=30, block_hours=168)
  print(est.fleet_capture_price_usd_mwh, est.npv_quantiles / 1e6)  # NumPy [P50, P90, P99] ($M)
  wb = ws.weibull_mle("benchmarks/data/parity.csv", col="wind_speed_m_s")
  print(wb.params, wb.std_errors)  # NumPy [k, c] and observed Fisher SEs
  ```
  Run the built-in example or doctests directly:
  ```bash
  python3 wrappers/python/windsolar_py.py
  python3 -m doctest -v wrappers/python/windsolar_py.py
  ```

- **R ([`wrappers/r/windsolar.R`](wrappers/r/windsolar.R)):** Marshals `data.frame`/`data.table` inputs via `data.table::fwrite()` and parses JSON with zero mandatory CRAN JSON dependencies (`jsonlite` optional), returning tidy S3 lists and `data.frame` tables (`$summary`, `$sites`, `$npv_quantiles`, `$coef`, `$se`).
  ```r
  source("wrappers/r/windsolar.R")

  est <- windsolar_estimate("benchmarks/data/parity.csv", reps = 500L, horizon = 30L)
  print(est)
  est$summary
  est$sites

  wb <- windsolar_weibull_mle(rweibull(8760L, shape = 2.15, scale = 7.8))
  wb$summary
  ```

- **Stata ([`wrappers/stata/windsolar.ado`](wrappers/stata/windsolar.ado)):** Native `eclass` `.ado` command marshaling in-memory datasets (`[if] [in]`) via temporary CSV + `shell`, parsing JSON in built-in Mata (zero SSC packages), and storing results in both `e()` and `r()` scalars (plus `e(b)`/`e(V)` for `ereturn display` in Weibull mode and `e(sites)` matrix for panels with `<= 16` sites).
  ```stata
  adopath + "wrappers/stata"

  * Full hourly panel from memory or CSV (stores e(fleet_cf), e(capture_price), e(npv_p50/p90/p99), ...)
  import delimited "benchmarks/data/parity.csv", clear
  windsolar, reps(500) horizon(30) blockhours(168)
  display e(capture_price) "  " e(npv_p90) "  " r(npv_p90)

  * 2-parameter Weibull MLE with Fisher SEs (posts e(b), e(V), e(ll), e(aic), e(bic))
  windsolar wind_speed_m_s, subcmd(weibull)

  * Single-hour solar physics, wake array factor, or built-in 4-site hybrid demo
  windsolar, subcmd(solar) lat(33.45) lon(-112.07) doy(172) hour(19.5) ghi(900)
  windsolar, subcmd(wake) turbines(16) spacing(7.0) speed(8.5) dir(270)
  windsolar, subcmd(demo)
  ```

---

## 5. Numerical Parity & Verification

Parity target across solar zenith, POA irradiance, AC kW, Weibull $k/c$ MLE, capacity factor, and capture price: **`1e-8`**.

### Cross-Engine Deterministic Parity (`benchmarks/results.json`)

| Comparison (Dataset) | Max Abs Diff | Worst Abs Field | Max Rel Diff | Worst Rel Field | Status |
|---|---:|---|---:|---|---|
| `rust_m5` vs `rust_m4`, `rust_mm4`, `rust_ms5` (scale, 4.38M rows) | `0.000e+00` | — (bitwise identical) | `0.000e+00` | — | **PASS** |
| `rust_m5` vs `python_b3` & `python_m4` (scale, 4.38M rows) | `3.638e-12` | `total_clipped_mwh` | `2.220e-16` | `fleet_value_factor` | **PASS** |
| `rust_m5` vs `r_m5` (scale, 4.38M rows) | `7.455e-05` | `total_generation_mwh` (~24.9M) | `3.024e-12` | `fleet_capture_price_usd_mwh` | **PASS** |
| `rust_m5` vs `stata_mm4` (scale, 4.38M rows) | `7.705e-05` | `total_generation_mwh` (~24.9M) | `3.139e-12` | `fleet_capture_price_usd_mwh` | **PASS** |
| `python_b3` vs `r_m5` & `stata_mm4` (parity, 8,760h) | `5.821e-11` | `solar.total_ac_mwh` | `1.647e-14` | `wind.capture_price_usd_mwh` | **PASS** |

### Full Parity Verification Suite (`benchmarks/parity_summary.json`, `tol = 1e-8`)

| Check | Fields | Max Abs Diff | Max Rel Diff | Status |
|---|---:|---:|---:|---|
| 15 headline parity targets (Rust vs Python) | 15 | `7.11e-15` | `7.11e-15` | **PASS** |
| Solar aggregates (8,760h, Rust vs Python) | 24 | `5.82e-11` (`total_dc_mwh`) | `5.22e-15` | **PASS** |
| Solar sample hours (7 × 14 fields, Rust vs Python) | 98 | `8.53e-14` | `2.87e-15` | **PASS** |
| Wind / Weibull / spline / wake (Rust vs Python) | 34 | `7.28e-12` (`weibull_ref_log_likelihood`) | `7.11e-15` | **PASS** |
| Exact-draw 30-yr CBB ($B=200$, identical `Xoshiro256++` draws) | 20 | `1.94e-07` (`solar_cvar_p90_usd` ~59M) | `1.84e-12` | **PASS** |
| Real EIA Form 923 (2,144 plants, Rust vs Python) | 10 | `8.94e-08` (`total_solar_generation_mwh` ~136M) | `6.66e-16` | **PASS** |
| Rust vs R 4.6.2 (8,760h parity / 4.38M scale) | 136 | `1.60e-10` / `7.46e-05` | `5.47e-13` / `3.02e-12` | **PASS** |
| Rust vs StataNow 19.5 SE (8,760h parity / 4.38M scale) | 136 | `1.75e-10` / `7.70e-05` | `5.54e-13` / `3.14e-12` | **PASS** |

On the 15 headline targets, solar mean zenith, sample zenith, sample POA, sample AC kW, solar capture price, and solar value factor match Python to exactly `0.0`. Full audit details, defects found and fixed prior to release, and fairness checks are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### Running Verification Locally

```bash
# Local CI: zero .github/workflows, rustfmt, clippy -D warnings, release tests (68/68)
bash scripts/verify.sh

# Cross-engine parity suite against Python/NumPy/SciPy, R, and StataNow JSON outputs
python3 benchmarks/compare_parity.py
```

---

## 6. Honest Limitations & Engineering Notes

- **CSV I/O dominates end-to-end Rust time:** On the 4.38M-row scale CSV, text parsing accounts for **625.52 ms** (`rust_ms5`), **687.14 ms** (`rust_m5`), **734.56 ms** (`rust_m4`), **761.48 ms** (`rust_mm4`), and **1,021.61 ms** (`b3`, `parity_summary.json`). Compute-only speedups reach **10.51×–17.32×**, while end-to-end speedups are **2.17×–10.75×**. Callers embedding `windsolar-core` directly on in-memory slices bypass CSV parsing completely.
- **Multi-core vs single-site scaling:** `std::thread::scope` partitions independent sites and bootstrap replications effectively on large portfolios (`235.20 ms` compute on 10-thread `mm4`, `148.58 ms` on 10-thread `m5`, `63.79 ms` on 18-thread `ms5`). For small single-site 8,760-hour runs (`20.68 ms` Rust vs `32.63–58.00 ms` Python), wall time is dominated by startup and file I/O.
- **Benchmark fairness & Monte Carlo variance:** As audited in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md), Rust's scale benchmark performs *more* work per site than the baseline scale scripts (full observed Fisher SE/covariance, AIC/BIC, per-site correlation/curtailment, and all 5 per-site bootstrap quantile distributions). Across engines, independent PRNG streams (`Xoshiro256PlusPlus` vs NumPy PCG64 vs R Mersenne Twister vs Stata MT64) produce an expected `0.0473%` (`P50`) / `0.0354%` (`P90`) Monte Carlo sampling spread on 30-year NPV at $B = 500$; exact-draw tests match to `1.84e-12` relative error.
- **Physical modeling boundaries:**
  - Solar geometry uses Spencer (1971) / Duffie & Beckman (2013) equations (~`0.01°–0.02°` accuracy) rather than the sub-arcsecond NREL SPA algorithm.
  - PV arrays model fixed-tilt planar geometry (single-axis tracking with backtracking is not yet implemented).
  - Weibull wind MLE fits a single unstratified 2-parameter distribution (no directional sector binning or 3-parameter shift).
  - Wake modeling uses the first-order Jensen (1983) / Katic et al. (1986) top-hat deficit rather than Gaussian Bastankhah–Porté-Agel or CFD wakes.
  - Block bootstrap resampling reflects the empirical joint support of the supplied historical series; capturing multi-decadal climate or regime shifts requires multi-year input data.
- **Snapshot transparency:** `benchmarks/results.json` records `rust_b3: null` and `rust_parity: null` from the fleet sweep; companion local `b3` Rust figures are explicitly sourced from `benchmarks/parity_summary.json` rather than mixed silently into the primary table.

---

## License

MIT — see [`LICENSE`](LICENSE).
