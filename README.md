# `windsolar-rs`

**Renewable Resource Physics & Merchant Economics in Pure Base Rust**

Exact astronomical solar position, Erbs/DISC DNI–DHI decomposition, Hay–Davies plane-of-array (POA) irradiance, NREL PVWatts v5 thermal and inverter clipping AC power, 2-parameter Weibull wind-speed MLE via safeguarded Newton–Raphson, IEC 61400-12-1 $C^2$ cubic-spline turbine power curves, Jensen/Katic wake-loss aerodynamics, Hirth (2013) merchant capture-price/value-factor accounting, and 30-year block-bootstrap P50/P90/P99 revenue risk across 500 sites (4.38M site-hours) — implemented in **zero-dependency IEEE-754 `f64` Rust**.

---

## 1. Overview & Why Pure Base Rust

Empirical renewable energy economics and project-finance valuation routinely split across two mismatched toolchains: engineering calculators (solar geometry, tilted irradiance, thermal derating, wind shear, wake overlap, turbine curves) and econometric/risk environments (Weibull MLE inference, generation-weighted capture prices, value factors, and multi-year correlated Monte Carlo cashflow simulation). Evaluating 500 sites across 8,760 hours (4,380,000 site-hours) with 30-year block-bootstrap P50/P90/P99 sizing in interpreted environments incurs multi-second compute overhead and multi-gigabyte memory footprints, while external package graphs expose replication archives to version drift, hidden solver tolerances, and nondeterministic thread scheduling.

`windsolar-rs` unifies the full physical-to-financial stack in two workspace crates with **zero external dependencies**:

- **`crates/windsolar-core/Cargo.toml`**: `[dependencies]` is empty. Uses only Rust `std`, including `std::thread::scope` for multi-core parallelism.
- **`crates/windsolar-cli/Cargo.toml`**: depends solely on `windsolar-core` (path dependency), with hand-written zero-dependency CLI flag parsing, RFC 4180 CSV ingestion, and full-precision IEEE-754 RFC 8259 JSON output.
- **`Cargo.lock`**: contains exactly two packages (`windsolar-core` and `windsolar-cli`).

Core numerical and engineering invariants enforced throughout:

- `#![forbid(unsafe_code)]` in both `crates/windsolar-core/src/lib.rs` and `crates/windsolar-cli/src/main.rs`.
- Zero `unwrap()`, `expect()`, or `panic!()` in non-test library and CLI code; all domain, finiteness, dimension, and convergence checks return `Result<T, WindsolarError>`.
- Neumaier compensated summation (`KahanSum`), Welford online covariance, log-sum-exp stabilization, Horner polynomial evaluation, and factored Heron rotor–wake overlap geometry to prevent catastrophic cancellation and overflow.
- Thread-count-independent, bitwise-deterministic 256-bit `Xoshiro256PlusPlus` Monte Carlo streams seeded via `SplitMix64` and Lemire's unbiased bounded integer sampler.
- 100% local CI via [`scripts/verify.sh`](scripts/verify.sh) (zero `.github/workflows/` files).

---

## 2. Live Measured Benchmarks

All numbers in the primary benchmark table and computed fleet summary below come **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:14:27Z`, `primary_host`: `b3`).

### Benchmark Workload & Protocol

- **Scale Dataset:** `benchmarks/data/scale.csv` — **500 sites** (250 solar PV + 250 wind), **8,760 hours/site** (**4,380,000 site-hours**), **8,811.4 MW** total AC nameplate capacity, calibrated with U.S. EIA Form 860 operable generator states and solar capacities (see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)).
- **Estimator Scope:** Full Spencer/Erbs/Hay–Davies/PVWatts v5 hourly physics (250 solar sites); safeguarded log-space Newton–Raphson 2-parameter Weibull MLE (`max_iter = 100`, `tol = 1e-13`), natural $C^2$ cubic-spline IEC 61400-12-1 power curve, and 4-turbine Jensen/Katic wake model (250 wind sites); Hirth (2013) fleet metrics; and **30-year synchronized Circular Block Bootstrap** ($B = 500$, block length $\ell = 168\text{ h}$).
- **Timing Protocol:** 1 cold run (where recorded) followed by 3 warm runs; medians and minimums are reported across the 3 warm runs.

### Fleet Scale & Parity Results (`benchmarks/results.json`)

| Engine Key (`Host`) | Runtime / Threads | Cold E2E (ms) | Warm Median E2E (ms) | Warm Min E2E (ms) | Warm Median Compute (ms) | Warm Min Compute (ms) | Throughput (site-hrs/s) | Peak RSS (MiB) | 8,760h Parity (ms) | Same-Host Rust Speedup (E2E / Compute) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rust_ms5` (`ms5`) | Rust release, 18 threads | 83.56 | **85.14** | 84.82 | **45.61** | 44.84 | 96,027,624 | — | — | `ms5` Rust reference |
| `rust_m5` (`m5`) | Rust release, 10 threads | 192.86 | **169.74** | 157.89 | **88.64** | 86.23 | 49,414,216 | — | — | **11.32× / 18.67×** vs `r_m5` |
| `r_m5` (`m5`) | R 4.6.2 (2026-10-29) | — | 1,922.00 | 1,880.00 | 1,655.00 | 1,618.00 | — | — | 345.00 | — |
| `rust_m4` (`m4`) | Rust release, 10 threads | 222.32 | **235.83** | 224.89 | **121.88** | 120.48 | 35,938,425 | — | — | **16.37× / 21.63×** vs `python_m4` |
| `python_m4` (`m4`) | Python 3.12.13 / NumPy 2.6.0 | 5,630.41 | 3,861.12 | 3,485.19 | 2,636.21 | 2,634.01 | — | 3,104.36 | 46.54 | — |
| `rust_mm4` (`mm4`) | Rust release, 10 threads | 396.94 | **244.93** | 226.88 | **115.21** | 110.74 | 38,018,798 | — | — | **41.93× / 30.69×** vs `stata_mm4` |
| `stata_mm4` (`mm4`) | StataNow 19.5 SE | — | 10,270.00 | 9,995.00 | 3,536.00 | 3,503.00 | — | — | 878.00 | — |
| `python_b3` (`b3`) | Python 3.12.3 / NumPy 2.6.0 | 6,723.79 | 6,928.87 | 6,745.15 | 4,914.73 | 4,877.84 | — | 1,911.04 | 59.81 | — |
| `rust_b3` (`b3`) | — | `null` | `null` | `null` | `null` | `null` | `null` | `null` | — | Missing in `results.json` |
| `rust_parity` (`b3`) | — | — | — | — | — | — | — | — | `null` | Missing in `results.json` |

`—` indicates a metric not emitted by that engine's schema in `benchmarks/results.json`; `null` indicates an unpopulated engine slot in `benchmarks/results.json`.

> **Missing / Empty Fields in `benchmarks/results.json` (Honest Accounting):**
> - In `benchmarks/results.json`, `engines.rust_b3` and `engines.rust_parity` are `null`, and the top-level summary objects `cross_arch`, `parity`, and `speedups` are empty (`{}`). No CPU hardware model strings are recorded in `benchmarks/results.json` (only host labels `ms5`, `m5`, `m4`, `mm4`, `b3`, runtime versions, and thread counts).
> - Peak RSS is recorded in `benchmarks/results.json` only for `python_m4` (`3,104.36 MiB`) and `python_b3` (`1,911.04 MiB`).
> - A separate local verification run on `b3` recorded in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) (not merged into the table above) measured Rust (`16` threads) at **416.05 ms** warm median E2E, **216.86 ms** warm median compute (**20,196,941 site-hrs/s**), **532.34 MiB** peak RSS (**16.65× E2E / 22.66× compute** and **3.59× lower peak RSS** than `python_b3`), **24.98 ms** on the 8,760-hour parity run, and **31.47 ms** on real EIA Form 923 data (vs `python_b3`'s **34.73 ms**).

### Single-Thread vs Multi-Thread Compute Scaling (`benchmarks/results.json`)

| Engine Key | 1-Thread Compute (ms) | Multi-Thread Count | Multi-Thread Compute (ms) | Scaling Speedup | CSV I/O Overhead (Median E2E − Compute, ms) |
|---|---:|---:|---:|---:|---:|
| `rust_ms5` | 392.11 | 18 | 45.61 | **8.60×** | 39.53 (46.4% of E2E) |
| `rust_m5` | 426.95 | 10 | 88.64 | **4.82×** | 81.11 (47.8% of E2E) |
| `rust_mm4` | 528.51 | 10 | 115.21 | **4.59×** | 129.73 (53.0% of E2E) |
| `rust_m4` | 526.61 | 10 | 121.88 | **4.32×** | 113.96 (48.3% of E2E) |

### Computed Portfolio & Real EIA-923 Outputs (`benchmarks/results.json`)

- **500-Site Scale Fleet (`rust_m5`, bitwise identical deterministic values across `rust_ms5`, `rust_m4`, `rust_mm4`):**
  - Total annual generation: **24,918,836.96 MWh** across **8,811.4 MW** (fleet capacity factor **0.322834**)
  - Time-weighted baseload price: **$34.6872/MWh**; generation-weighted capture price: **$28.5941/MWh**; fleet value factor: **0.824340**
  - Mean wind Weibull parameters: $k = \mathbf{2.051993}$, $c = \mathbf{8.517202\text{ m/s}}$; mean wake array efficiency: **0.976142**
  - Total PV inverter clipping loss: **24,770.31 MWh**
  - 30-year portfolio revenue NPV (`Xoshiro256PlusPlus`, $B = 500$): mean **$9,320.20M** (SD **$43.10M**), **P50 = $9,321.11M**, **P90 = $9,264.70M**, **P99 = $9,230.78M**, **CVaR(P90) = $9,246.46M**, P90 spatial diversification benefit **$5.12M** over standalone site P90s ($9,259.58M)
- **Real EIA Form 923 Empirical Check (`python_b3.eia923_real` in `benchmarks/results.json`, cross-checked vs Rust in `parity_summary.json`):**
  - **2,144** operable renewable plants (**1,423** solar, **721** wind), **362,466,134.53 MWh** total reported generation (**135,812,905.90 MWh** solar; **226,653,228.63 MWh** wind) in **34.73 ms** (`python_b3`) / **30.75 ms** (`python_m4`)
  - Cross-plant annual-generation Weibull MLE: $k = \mathbf{0.748144 \pm 0.011870}$, $c = \mathbf{139,291.50 \pm 4,249.44\text{ MWh}}$

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, domain guards, and IEEE-754 numerical stability proofs are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Astronomical Solar Position & Optical Air Mass (`solar`)

For day of year $n \in \{1,\dots,366\}$ and fractional UTC hour $h_{\text{UTC}} \in [0, 24)$, define the fractional day angle $B = \frac{2\pi}{365}\!\left(n - 1 + \frac{h_{\text{UTC}} - 12}{24}\right)$. Using Spencer (1971) / Iqbal (1983) orbital series for eccentricity factor $E_0 = (r_0 / r)^2$ ($G_{\text{on}} = G_{\text{sc}} E_0$), declination $\delta$, and Duffie & Beckman (2013, Eq. 1.5.3) Equation of Time $\text{EoT}$:

$$\text{TST} = 60\,h_{\text{UTC}} + 4\lambda + \text{EoT}, \qquad \omega = \operatorname{wrap}_{(-\pi,\pi]}\!\left(\frac{\pi}{180}\left[\frac{\text{TST}}{4} - 180\right]\right)$$

$$\cos\theta_z = \operatorname{clamp}\!\big(\sin\phi\sin\delta + \cos\phi\cos\delta\cos\omega,\; -1,\; 1\big), \qquad \gamma_s = \operatorname{atan2}\!\big(-\cos\delta\sin\omega,\; \cos\phi\sin\delta - \sin\phi\cos\delta\cos\omega\big) \bmod 2\pi$$

The polar-singularity-free $\gamma_s$ expression cancels $\cos\phi$ analytically. Optional Bennett (1982) atmospheric refraction (clamped $\ge 0$ near zenith) yields apparent zenith $\theta_{z,\text{app}} \le \theta_z$. For $\theta_{z,\text{app}} < 90^\circ$, Kasten & Young (1989) relative and pressure-adjusted optical air mass are:

$$AM_r = \frac{1}{\cos\theta_{z,\text{app}} + 0.50572\,(96.07995 - \theta_{z,\text{app},\deg})^{-1.6364}}, \qquad AM_a = AM_r \frac{P}{P_0}$$

### 3.2 DNI / DHI Irradiance Decomposition (`solar`)

With twilight horizon floor $\mu = \max(\cos\theta_z, \mu_{\min})$ ($\mu_{\min} = 0.065$) and clamped clearness index $k_t = \operatorname{clamp}(\text{GHI} / (G_{\text{on}}\mu),\, 0,\, 1)$:

- **Erbs, Klein & Duffie (1982)** diffuse fraction $k_d = \text{DHI}/\text{GHI}$ (Horner-evaluated quartic for $0.22 < k_t \le 0.80$; $1 - 0.09\,k_t$ for $k_t \le 0.22$; $0.165$ for $k_t > 0.80$), enforcing radiative closure $\text{GHI} = \text{DNI}\cos\theta_z + \text{DHI}$.
- **Maxwell (1987) NREL DISC** direct normal transmittance $k_n = \max(0,\, k_{nc}(AM_a) - [a + b\exp(c\cdot AM_a)])$ with piecewise cubic $(a, b, c)$ split at $k_t = 0.60$ and $AM_a$ capped at $12.0$ inside the clear-sky quartic $k_{nc}$.

### 3.3 Hay–Davies Plane-of-Array (POA) Irradiance (`solar`)

For fixed array tilt $\beta$, array azimuth $\gamma_p$, ground albedo $\rho_g$, angle of incidence $\theta$, anisotropy index $A_i = \operatorname{clamp}(\text{DNI}/G_{\text{on}}, 0, 1)$, and twilight-capped beam ratio $R_b = \max(0, \cos\theta)/\max(\cos\theta_z, \cos 85^\circ)$ (Hay & Davies 1980; Duffie & Beckman 2013, Eq. 2.16.1–2.16.4):

$$I_{\text{POA}} = \text{DNI}\max(0,\cos\theta) + \text{DHI}\!\left[A_i R_b + (1 - A_i)\frac{1 + \cos\beta}{2}\right] + \text{GHI}\,\rho_g\,\frac{1 - \cos\beta}{2}$$

### 3.4 PVWatts v5 Cell Temperature, DC Output & Inverter Clipping (`solar`)

Following King, Boyson & Kratochvil (2004) and Dobos (2014, NREL PVWatts v5, Eq. 10–13), with optional Fresnel/Snell glass-cover IAM ($n_2 = 1.526$, $KL = 0.004$) yielding $I_{\text{POA,eff}}$:

$$T_{\text{mod}} = I_{\text{POA,eff}}\exp(a + b\,v_w) + T_{\text{air}}, \qquad T_{\text{cell}} = T_{\text{mod}} + \frac{I_{\text{POA,eff}}}{1000}\,\Delta T$$

$$P_{\text{dc,net}} = (1 - L_{\text{sys}})\max\!\left(0,\; \frac{I_{\text{POA,eff}}}{1000}\,P_{\text{dc0}}\big[1 + \gamma_{\text{pdc}}(T_{\text{cell}} - 25)\big]\right)$$

With normalized DC input $\zeta = P_{\text{dc,net}} / (P_{\text{ac0}} / \eta_{\text{inv,nom}})$ and reference efficiency $\eta_{\text{inv,ref}} = 0.9637$:

$$\eta(\zeta) = \frac{\eta_{\text{inv,nom}}}{\eta_{\text{inv,ref}}}\!\left(-0.0162\,\zeta - \frac{0.0059}{\zeta} + 0.9858\right), \qquad P_{\text{ac}} = \begin{cases} 0, & \zeta \le 0 \text{ or } \eta(\zeta) \le 0 \\ \eta(\zeta)\,P_{\text{dc,net}}, & 0 < \zeta < 1 \text{ and } \eta(\zeta) > 0 \\ P_{\text{ac0}}, & \zeta \ge 1 \end{cases}$$

Clipping loss is $P_{\text{clip}} = \max(0,\, \eta_{\text{inv,nom}} P_{\text{dc,net}} - P_{\text{ac0}})$.

### 3.5 Two-Parameter Weibull Wind-Speed MLE (`wind`)

For positive speeds $v_1,\dots,v_n > 0$ ($x_i = \ln v_i$, $\bar{x} = n^{-1}\sum x_i$, $m = \max x_i$), substituting the concentrated scale $\ln\hat{c}(k) = m + k^{-1}\ln\!\left(n^{-1}\sum \exp(k(x_i - m))\right)$ yields a globally strictly decreasing log-space score ($\theta = \ln k$):

$$h(\theta) = e^{-\theta} + \bar{x} - \mu_w(e^\theta) = 0, \qquad h'(\theta) = -e^{-\theta} - e^\theta \sigma_w^2(e^\theta) < 0$$

Initialized at Menon's (1963) moment estimator $k^{(0)} = \pi/(\sqrt{6}\,s_x)$, safeguarded bisection/Newton–Raphson converges to dual score+step tolerance `1e-13`. Scale-invariant observed Fisher information standard errors use $D_0 = \hat{k}^{-2} + \sigma_w^2(\hat{k})$ and centered weighted log-residual $\bar{\delta}_w = \mu_s(\hat{k}) + m - \ln\hat{c}$:

$$\operatorname{SE}(\hat{k}) = \frac{1}{\sqrt{n D_0}}, \qquad \operatorname{SE}(\hat{c}) = \frac{\hat{c}}{\hat{k}\sqrt{n}}\sqrt{1 + \frac{\bar{\delta}_w^2}{D_0}}, \qquad \widehat{\operatorname{Cov}}(\hat{k}, \hat{c}) = \frac{\hat{c}\,\bar{\delta}_w}{n\,\hat{k}\,D_0}$$

AIC, BIC ($p = 2$), Ross (1996) small-sample bias correction $\hat{k}_{\text{unbiased}} = \hat{k}(n-2)/(n-0.68)$, and Lanczos Gamma moments ($\mathbb{E}[V]$, $\operatorname{Var}(V)$, theoretical mean power density $\frac{1}{2}\rho c^3\Gamma(1+3/k)$) are computed alongside $(\hat{k}, \hat{c})$. Calm hours can be rejected or censored as empirical calm probability $\hat{p}_0 = n_0 / N$.

### 3.6 IEC 61400-12-1 Cubic-Spline Power Curve (`wind`)

Reference wind speeds extrapolate via power-law shear $v_{\text{hub}} = v_{\text{ref}}(z_{\text{hub}}/z_{\text{ref}})^\alpha$ and adjust to standard air density $\rho_0 = 1.225\text{ kg m}^{-3}$ via $v_{\text{eq}} = v_{\text{hub}}(\rho/\rho_0)^{1/3}$. Certified knots construct a $C^2$ cubic spline supporting Natural (Thomas tridiagonal solver), Clamped, and Not-a-knot boundary conditions, clamped to $[0, P_{\text{rated}}]$ inside $[v_{\text{cut-in}}, v_{\text{cut-out}}]$ and zero outside.

### 3.7 Jensen / Katic Wake-Loss Array Factor (`wind`)

Transforming turbine coordinates into wind-aligned $(x_{ij}, d_{ij})$ separations with linearly expanding wake radius $r_w(x_{ij}) = r_0 + k_w x_{ij}$ ($k_w = 0.075$ onshore, $0.040$ offshore) and exact Heron-form rotor–wake disk overlap fraction $\phi_{ij} \in [0, 1]$ (Jensen 1983; Katic, Højstrup & Jensen 1986):

$$\delta v_{ij} = \left(1 - \sqrt{1 - C_T(v_i)}\right)\!\left(\frac{r_0}{r_0 + k_w x_{ij}}\right)^2 \phi_{ij}, \qquad \delta V_j = \sqrt{\sum_{i:\, x_{ij} > 0} \delta v_{ij}^2}$$

Linear deficit superposition is also supported. Effective inflow is $v_{\text{eff},j} = v_\infty\max(0, 1 - \delta V_j)$ in topological upwind-to-downwind order, yielding farm array efficiency $\eta_{\text{array}} = P_{\text{net}} / P_{\text{gross}}$.

### 3.8 Hirth (2013) Merchant Economics & 30-Year Block Bootstrap (`economics`)

For hourly generation $G_t$ (MW), installed AC capacity $C$ (MW), interval duration $\Delta t$ (h), energy $E_t = G_t\Delta t$, and wholesale LMP $p_t$ (USD/MWh; negative prices supported):

$$\text{CF} = \frac{\sum_t E_t}{C\,T\,\Delta t}, \qquad p_{\text{cap}} = \frac{\sum_t E_t p_t}{\sum_t E_t}, \qquad \text{VF} = \frac{p_{\text{cap}}}{\bar{p}} = 1 + \rho(G,p)\,\frac{\sigma_G}{\bar{G}}\,\frac{\sigma_p}{\bar{p}}, \qquad c_{\text{profile}} = \bar{p} - p_{\text{cap}}$$

Economic curtailment value during negative LMPs is $\Delta R_{\text{curt}} = \sum_{p_t < 0} E_t(-p_t)$. Multi-year risk resamples joint $(G_t, p_t)$ blocks using Circular Block (default $\ell = 168\text{ h}$), Moving Block, Stationary (geometric), or Annual Calendar-Year kernels accelerated by **$O(1)$ circular prefix-sum block lookups**. Exceedance levels follow project-finance convention ($\text{P}\alpha = F^{-1}(1 - \alpha/100)$: $\text{P99} \le \text{P90} \le \text{P50} \le \text{P10}$) via Hyndman & Fan (1996) Type-7 quantiles, paired with downside CVaR and finite-sample Fisher–Pearson skewness and excess kurtosis.

### Primary References

- **Duffie, J. A., & Beckman, W. A. (2013).** *Solar Engineering of Thermal Processes* (4th ed.). John Wiley & Sons.
- **Dobos, A. P. (2014).** *PVWatts Version 5 Manual*. NREL Technical Report NREL/TP-6A20-62641.
- **Jensen, N. O. (1983).** *A Note on Wind Generator Interaction*. Risø-M-2411, Risø National Laboratory.
- **Hirth, L. (2013).** The market value of variable renewables: The effect of solar wind power variability on their relative price. *Energy Economics*, 38, 218–236.
- **Supporting primary works implemented in `windsolar-core`:** Bennett (1982); Blackman & Vigna (2018); Burden & Faires (2011); Cohen (1965); Erbs, Klein & Duffie (1982); Hay & Davies (1980); Hyndman & Fan (1996); IEC 61400-12-1 (2017); Iqbal (1983); Kasten & Young (1989); Katic, Højstrup & Jensen (1986); King, Boyson & Kratochvil (2004); Künsch (1989); Maxwell (1987); Menon (1963); Neumaier (1974); Politis & Romano (1992, 1994); Ross (1996); Spencer (1971); Welford (1962).

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Builds `target/release/windsolar` with `opt-level = 3`, `lto = "fat"`, and `codegen-units = 1` using only the Rust standard library.

### CLI Commands

```bash
# Self-contained 4-site hybrid portfolio demo (formatted table or --json)
./target/release/windsolar demo
./target/release/windsolar demo --json

# Full physics + Weibull MLE + wake + 30-year risk estimator (hourly CSV or EIA-923 CSV)
./target/release/windsolar estimate \
  --input benchmarks/data/parity.csv \
  --reps 1000 --horizon 30 --block-hours 168 --model erbs

# Exact parity suite (solar Erbs/DISC/POA/PVWatts, Weibull MLE, spline/wake, risk)
./target/release/windsolar parity \
  --input benchmarks/data/parity.csv \
  --output /tmp/rust_parity.json

# Cold + warm end-to-end and compute-only benchmarks
./target/release/windsolar bench \
  --input benchmarks/data/scale.csv \
  --runs 3 --reps 500
```

Additional specialized subcommands: `solar-sim`, `weibull-mle`, `wake-eval`, `risk-bootstrap`, and `fleet-bench`. Run `./target/release/windsolar --help` for full option documentation.

### Rust Library API Example

```rust
use windsolar_core::economics::{bootstrap_site_risk, compute_market_metrics};
use windsolar_core::solar::simulate_solar_hour;
use windsolar_core::wind::fit_weibull_mle;
use windsolar_core::{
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
        &loc,
        ts,
        980.0,
        38.0,
        3.2,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &PvSystemSpec { dc_capacity_kw: 100_000.0, ..PvSystemSpec::default() },
    )?;
    println!(
        "zenith={:.4} deg, POA={:.2} W/m2, AC={:.2} kW (clip={:.2} kW)",
        solar.position.zenith_deg,
        solar.poa.poa_global_w_m2,
        solar.pv.p_ac_kw,
        solar.pv.clipped_kw,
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
        metrics.capacity_factor,
        metrics.capture_price_usd_mwh,
        metrics.value_factor,
        risk.horizon_npv_risk.p50 / 1e6,
        risk.horizon_npv_risk.p90 / 1e6,
        risk.horizon_npv_risk.p99 / 1e6,
    );
    Ok(())
}
```

### Foreign Language Wrappers & PhD Replication

- **Python:** [`wrappers/python/windsolar_py.py`](wrappers/python/windsolar_py.py)
- **R:** [`wrappers/r/windsolar.R`](wrappers/r/windsolar.R)
- **Stata:** [`wrappers/stata/windsolar.ado`](wrappers/stata/windsolar.ado)
- **Worked Econometric & Monte Carlo Replication:** `cargo run --release --example phd_replication` ([`examples/phd_replication.rs`](examples/phd_replication.rs), documented in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md))

---

## 5. Numerical Parity & Verification

Target numerical tolerance across solar zenith, POA irradiance, AC kW, Weibull $k/c$ MLE, capacity factor, and capture price: **`1e-8`**.

### Cross-Engine Parity Directly From `benchmarks/results.json`

Comparing the 14 deterministic 500-site scale fields (4.38M site-hours) and the 8,760-hour parity fields recorded in [`benchmarks/results.json`](benchmarks/results.json):

| Comparison (Dataset) | Max Abs Diff | Worst Abs Field | Max Rel Diff | Worst Rel Field | Status |
|---|---:|---|---:|---|---|
| `rust_m5` vs `rust_m4`, `rust_mm4`, `rust_ms5` (scale, 4.38M rows) | `0.000e+00` | — (bitwise identical) | `0.000e+00` | — | **PASS** |
| `rust_m5` vs `python_b3` & `python_m4` (scale, 4.38M rows) | `7.105e-15` | `fleet_baseload_price_usd_mwh` | `2.220e-16` | `fleet_value_factor` | **PASS** |
| `rust_m5` vs `r_m5` (scale, 4.38M rows) | `7.455e-05` | `total_generation_mwh` (~24.9M) | `3.024e-12` | `fleet_capture_price_usd_mwh` | **PASS** |
| `rust_m5` vs `stata_mm4` (scale, 4.38M rows) | `7.705e-05` | `total_generation_mwh` (~24.9M) | `3.139e-12` | `fleet_capture_price_usd_mwh` | **PASS** |
| `python_b3` vs `python_m4` (parity, 8,760h solar / wind) | `3.553e-15` / `7.105e-15` | `capture_price_usd_mwh` / `weibull_hub_variance` | `3.331e-16` / `5.343e-16` | `gen_price_correlation` / `weibull_hub_variance` | **PASS** |
| `python_b3` vs `r_m5` (parity, 8,760h solar / wind) | `1.164e-10` / `1.601e-10` | `curtailed_revenue_delta_usd` / `weibull_hub_aic` | `1.577e-14` / `5.542e-13` | `gen_price_correlation` / `profile_cost_usd_mwh` | **PASS** |
| `python_b3` vs `stata_mm4` (parity, 8,760h solar / wind) | `1.164e-10` / `1.746e-10` | `curtailed_revenue_delta_usd` / `weibull_hub_aic` | `1.621e-14` / `5.613e-13` | `gen_price_correlation` / `profile_cost_usd_mwh` | **PASS** |

Because each engine uses its own native PRNG (`Xoshiro256PlusPlus` vs NumPy PCG64 vs R Mersenne Twister vs Stata MT64) on the 500-replication 30-year block bootstrap, portfolio NPV quantiles exhibit tiny Monte Carlo sampling differences in `benchmarks/results.json`: **0.0473%** (`P50`) / **0.0354%** (`P90`) vs Python, **0.0133%** (`P50`) / **0.0090%** (`P90`) vs R, and **0.0244%** (`P50`) / **0.0208%** (`P90`) vs StataNow.

In addition, the local cross-engine parity harness (`python3 benchmarks/compare_parity.py`, saved in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)) verifies `windsolar` directly on the 8,760-hour parity dataset (`target_max_abs_diff = 7.105e-15` across all 15 headline targets), exact-draw 30-year CBB (`B=200`, `max_rel_diff = 1.840e-12`), and real EIA Form 923 (`2,144` plants, `max_rel_diff = 6.661e-16`). Full audit findings and code fixes are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### Running Verification Locally

```bash
# Local CI: zero .github/workflows, rustfmt, clippy -D warnings, release tests (69/69)
bash scripts/verify.sh

# Cross-engine parity suite against Python/NumPy/SciPy, R, and StataNow JSON outputs
python3 benchmarks/compare_parity.py
```

---

## 6. Honest Limitations & Engineering Notes

- **Where Rust wins most (and CSV I/O fraction):** On compute-only kernels over 4.38M site-hours in [`benchmarks/results.json`](benchmarks/results.json), Rust outperforms R by **18.67×** (`88.64 ms` vs `1,655.00 ms` on `m5`), Python/NumPy/SciPy by **21.63×** (`121.88 ms` vs `2,636.21 ms` on `m4`), and StataNow by **30.69×** (`115.21 ms` vs `3,536.00 ms` on `mm4`). End-to-end speedups are **11.32×** (`m5`), **16.37×** (`m4`), and **41.93×** (`mm4`), respectively, because CSV parsing accounts for **46.4%–53.0%** of Rust's end-to-end wall time (`39.53 ms` on `rust_ms5`, `81.11 ms` on `rust_m5`, `113.96 ms` on `rust_m4`, `129.73 ms` on `rust_mm4`). Callers embedding `windsolar-core` directly on in-memory slices bypass CSV parsing completely.
- **Single-core vs multi-core scaling:** On 4.38M site-hours, `std::thread::scope` achieves **8.60×** (`392.11 ms` → `45.61 ms` at 18 threads on `rust_ms5`), **4.82×** (`426.95 ms` → `88.64 ms` at 10 threads on `rust_m5`), **4.59×** (`528.51 ms` → `115.21 ms` at 10 threads on `rust_mm4`), and **4.32×** (`526.61 ms` → `121.88 ms` at 10 threads on `rust_m4`). Scaling is sub-linear due to memory-bandwidth saturation across hourly arrays and cross-site portfolio reduction. For single-site 8,760-hour runs, multi-threading adds no meaningful gain and startup/I/O dominates.
- **Benchmark scope asymmetry favors baselines:** As audited in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md), Rust's scale runner computes full observed Fisher SE/covariance, log-likelihood/AIC/BIC, per-site Welford correlations and curtailment deltas, and all 5 per-site bootstrap quantile distributions (2,500 sorted vectors), whereas the Python, R, and StataNow scale benchmarks fit only `(k, c)` in Weibull MLE and omit per-site capture-price/value-factor bootstrap distributions.
- **Physical modeling boundaries & known edge cases:**
  - *Solar geometry:* Spencer (1971) / Duffie & Beckman (2013) equations achieve ~`0.01°–0.02°` accuracy rather than sub-arcsecond NREL SPA precision.
  - *PV array geometry:* Fixed-tilt planar surfaces only (single-axis tracking with backtracking is not implemented).
  - *Wind resource:* Fits a single unstratified 2-parameter Weibull distribution per series (no directional sector binning or 3-parameter shift); degenerate constant wind series ($s_x = 0$) or $< 2$ positive observations return `WindsolarError::InvalidInput`.
  - *Wake aerodynamics:* First-order Jensen (1983) / Katic et al. (1986) top-hat wake expansion rather than Gaussian (Bastankhah–Porté-Agel) or CFD wake models.
  - *Bootstrap horizon:* Block resampling reflects the empirical joint weather–price support of the input series; multi-decadal climate drift or structural grid transitions require multi-year input panels.
  - *Snapshot completeness:* `engines.rust_b3` and `engines.rust_parity` are `null` in [`benchmarks/results.json`](benchmarks/results.json).

---

## License

MIT — see [`LICENSE`](LICENSE).
