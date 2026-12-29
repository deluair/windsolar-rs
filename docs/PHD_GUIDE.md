# PhD Econometrics & Energy-Finance Guide for `windsolar-rs`

This guide documents the econometric formulation, identification assumptions, asymptotic inference, common empirical pitfalls, diagnostic interpretation, and Stata/R/Python migration path for `windsolar-rs` (`windsolar-core` + `windsolar-cli`). All numerical results cited in Section 5 come directly from the runnable replication script [`examples/phd_replication.rs`](../examples/phd_replication.rs).

```bash
cargo run --release --example phd_replication
```

For full physical derivations of solar geometry, irradiance decomposition, PVWatts v5, spline interpolation, and wake aerodynamics, see [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. Research Pipeline Architecture

Empirical renewable-energy research couples two distinct stages:

1. **Nonlinear physical measurement map** $Y_{st} = g(W_{st}; \theta_s)$:
   - Solar PV: astronomical solar position (Spencer 1971 / Duffie & Beckman 2013) $\to$ Kasten–Young (1989) air mass $\to$ Erbs (1982) or Maxwell DISC (1987) DNI–DHI decomposition $\to$ Hay–Davies (1980) tilted POA irradiance $\to$ NREL PVWatts v5 thermal derating and inverter clipping.
   - Wind farms: power-law vertical shear $\to$ IEC 61400-12-1 air-density-scaled $C^2$ cubic-spline turbine power curve $\to$ Jensen (1983) / Katic et al. (1986) wake-loss array factor with exact Heron disk overlap.
2. **Statistical inference & merchant risk estimation**:
   - 2-parameter Weibull MLE with exact observed Fisher information covariance and Ross (1996) small-sample bias correction.
   - Hirth (2013) generation-weighted capture price, value factor, covariance decomposition, and negative-LMP economic curtailment value.
   - Multi-year spatially synchronized block-bootstrap P50/P90/P99 revenue NPV distributions (`CircularBlock`, `MovingBlock`, `StationaryBlock`, `AnnualCalendarBlock`).

Because `windsolar-core` has zero external crates and runs in pure IEEE-754 `f64` Rust with `#![forbid(unsafe_code)]`, replication packages avoid cross-language version drift, hidden solver tolerances, and nondeterministic thread scheduling.

---

## 2. Exact Equations & Implemented Estimators

### 2.1 Two-Parameter Weibull MLE (Log-Space Concentrated Newton–Raphson)

For strictly positive wind speeds $v_1, \dots, v_n > 0$ with $x_i = \ln v_i$, $\bar{x} = n^{-1}\sum x_i$, and $m = \max_i x_i$:

$$\ell(k, c) = n \ln k - n k \ln c + (k - 1)\sum_{i=1}^n x_i - \sum_{i=1}^n \left(\frac{v_i}{c}\right)^k$$

Profiling out the scale parameter yields the exact concentrated estimator:

$$\ln \hat{c}(k) = m + \frac{1}{k}\ln\!\left(\frac{1}{n}\sum_{i=1}^n \exp\!\big(k(x_i - m)\big)\right)$$

Reparameterizing $\theta = \ln k \in \mathbb{R}$ enforces $k > 0$ identically and gives a globally strictly decreasing score equation:

$$h(\theta) = e^{-\theta} + \bar{x} - \mu_w(e^\theta) = 0, \qquad h'(\theta) = -e^{-\theta} - e^\theta \sigma_w^2(e^\theta) < 0$$

where $\mu_w(k)$ and $\sigma_w^2(k)$ are normalized weighted moments under weights $w_i(k) \propto \exp(k(x_i - m))$. Initialized at Menon's (1963) moment guess $k^{(0)} = \pi / (\sqrt{6}\,s_x)$, safeguarded Newton–Raphson converges to dual tolerance `1e-13` (typical: 3–7 iterations).

**Observed Fisher information covariance:** Setting $D_0 = \hat{k}^{-2} + \sigma_w^2(\hat{k}) > 0$ and $\bar{\delta}_w = \mu_s(\hat{k}) + m - \ln\hat{c}$ yields the cancellation-free inverse of $\mathbf{I}(\hat{k}, \hat{c}) = -\nabla^2\ell(\hat{k}, \hat{c})$:

$$\operatorname{SE}(\hat{k}) = \frac{1}{\sqrt{n D_0}}, \qquad \operatorname{SE}(\hat{c}) = \frac{\hat{c}}{\hat{k}\sqrt{n}}\sqrt{1 + \frac{\bar{\delta}_w^2}{D_0}}, \qquad \widehat{\operatorname{Cov}}(\hat{k}, \hat{c}) = \frac{\hat{c}\,\bar{\delta}_w}{n\,\hat{k}\,D_0}$$

**Small-sample bias correction (Ross 1996):**

$$\hat{k}_{\mathrm{Ross}} = \hat{k}\,\frac{n - 2}{n - 0.68}$$

**Delta-method inference for Mean Wind Power Density:** For $W(k, c) = \frac{1}{2}\rho c^3 \Gamma(1 + 3/k)$ (via `weibull_mean_power_density`), the asymptotic variance **must** include the off-diagonal covariance term $\widehat{\operatorname{Cov}}(\hat{k}, \hat{c})$:

$$\widehat{\operatorname{Var}}\!\big(W(\hat{k}, \hat{c})\big) = \left(\frac{\partial W}{\partial k}\right)^2 \widehat{\operatorname{SE}}(\hat{k})^2 + \left(\frac{\partial W}{\partial c}\right)^2 \widehat{\operatorname{SE}}(\hat{c})^2 + 2\,\frac{\partial W}{\partial k}\frac{\partial W}{\partial c}\,\widehat{\operatorname{Cov}}(\hat{k}, \hat{c})$$

where $\partial W / \partial c = 3W/c$ and $\partial W / \partial k = -3 W k^{-2} \psi(1 + 3/k)$, with $\psi(\cdot)$ the digamma function.

### 2.2 Merchant Market Value Decomposition (Hirth 2013)

Given hourly generation $G_t \ge 0$ (MW), installed AC capacity $C$ (MW), interval length $\Delta t$ (h), energy $E_t = G_t\Delta t$ (MWh), and wholesale LMP $p_t \in \mathbb{R}$ (USD/MWh, negative values allowed):

$$\mathrm{CF} = \frac{\sum_t E_t}{C\,T\,\Delta t}, \qquad \bar{p} = \frac{1}{T}\sum_t p_t, \qquad p_{\mathrm{cap}} = \frac{\sum_t E_t p_t}{\sum_t E_t}, \qquad \mathrm{VF} = \frac{p_{\mathrm{cap}}}{\bar{p}}, \qquad c_{\mathrm{profile}} = \bar{p} - p_{\mathrm{cap}}$$

Using population moments ($1/T$ divisor), the **exact Hirth (2013) cannibalization identity** holds algebraically to machine precision:

$$\mathrm{VF} = 1 + \frac{\operatorname{Cov}_{\mathrm{pop}}(G, p)}{\bar{G}\,\bar{p}} = 1 + \rho(G, p)\cdot\frac{\sigma_G}{\bar{G}}\cdot\frac{\sigma_p}{\bar{p}}$$

Economic curtailment option value during negative-LMP intervals ($p_t < 0$):

$$\Delta R_{\mathrm{curt}} = \sum_{t:\,p_t < 0} E_t (-p_t) \ge 0$$

### 2.3 Dependent 30-Year Block Bootstrap & Exceedance Quantiles

For horizon $Y$ years, real discount rate $r > -1$, annual degradation $d \in [0, 1)$, and replication $b \in \{1, \dots, B\}$:

$$\mathrm{NPV}_s^{(b)} = \sum_{y=1}^Y \frac{(1 - d)^{y-1}}{(1 + r)^y} \sum_{t=1}^{T_y} G_{s, \tau(b, y, t)}\,p_{s, \tau(b, y, t)}\,\Delta t$$

Four resampling kernels are implemented via `BootstrapMethod`:

| Kernel | Block Length | Wrapping | Asymptotic Use Case |
|---|---|---|---|
| `CircularBlock { block_len_hours }` | Fixed $\ell$ (default `168`) | Modulo $T_{\mathrm{obs}}$ | Default; zero endpoint bias for hourly data |
| `MovingBlock { block_len_hours }` | Fixed $\ell$ | None | Sensitivity check against circular wrap |
| `StationaryBlock { mean_block_len_hours }` | $\mathrm{Geom}(1/\bar{\ell})$ | Modulo $T_{\mathrm{obs}}$ | Strictly stationary resampled paths (Politis & Romano 1994) |
| `AnnualCalendarBlock` | Full year $T_y$ | Whole years | Exact seasonality when $T_{\mathrm{obs}} \ge 2$ years |

**Project-finance exceedance convention:** $\mathrm{P}\alpha = F^{-1}(1 - \alpha/100)$ using Hyndman & Fan (1996) Type-7 linear interpolation, so **$\mathrm{P99} \le \mathrm{P90} \le \mathrm{P50} \le \mathrm{P10}$**.

**Spatial diversification benefit** (under `synchronize_sites = true`):

$$\mathrm{Div}_{\mathrm{P90}} = \mathrm{NPV}_{\mathrm{port,P90}} - \sum_{s=1}^S \mathrm{NPV}_{s,\mathrm{P90}}$$

---

## 3. Identification Assumptions & Asymptotic Theory

| Module / Estimand | Key Identification & Regularity Assumptions | When Violated |
|---|---|---|
| **Weibull MLE (`fit_weibull_mle`)** | Correctly specified 2-parameter Weibull density on positive speeds; non-degenerate sample ($\max v_i > \min v_i$); i.i.d. sampling for exact Fisher SEs. | Under hourly serial correlation, $(\hat{k}, \hat{c})$ remains a consistent quasi-MLE, but raw Fisher SEs **understate** true sampling variance (use block bootstrap across synoptic blocks or daily/weekly thinning). |
| **Calm-Hour Censoring (`CalmHandling`)** | Zero/near-zero speeds arise from an instrument threshold or separate calm regime: two-part hurdle model $P(V \le \tau) = p_0$, $V \mid V > \tau \sim \mathrm{Weibull}(k, c)$. | Dropping zeros silently without tracking `calm_fraction` overstates mean wind power density and capacity factor by $(1 - p_0)^{-1}$. |
| **Solar Physics (`solar`)** | Clear-sky/empirical decomposition (Erbs/DISC) and isotropic/circumsolar transposition (Hay–Davies) are unbiased on average for site latitude, UTC clock, and fixed-tilt geometry. | Single-axis tracking plants require a tracker model (not yet implemented); Spencer (1971) orbital equations have `0.01°–0.02°` accuracy vs sub-arcsecond NREL SPA. |
| **Wake Losses (`wind`)** | Steady-state top-hat Jensen (1983) deficit with linear radius growth $r_w(x) = r_0 + k_w x$ and Katic quadratic superposition; homogeneous inflow $v_\infty$ across the farm. | Complex terrain, veer, atmospheric stability changes, or deep arrays (>10 rows) induce bias relative to Gaussian wakes or CFD/LES. |
| **Hirth (2013) Valuation (`economics`)** | Observed LMPs $p_t$ reflect marginal revenue for a **price-taker** asset (first-order local valuation). | Large fleet additions shift the merit order endogenously; comparing regimes requires counterfactual LMP vectors (as in `examples/phd_replication.rs` Part 3). |
| **Block Bootstrap (`bootstrap_*`)** | Joint $(G_t, p_t)$ process is strictly stationary (modulo seasonality handled by long blocks or `AnnualCalendarBlock`) and $\alpha$-mixing with decay faster than block length $\ell$. | Single-year samples cannot identify multi-decadal climate trends, ENSO cycles, or structural policy/grid regime shifts; multi-year historical data are required to capture inter-annual variance. |

---

## 4. Common Econometric & Engineering Pitfalls

1. **Reversing P90 and $q_{0.90}$:**
   In finance and statistics software, `quantile(x, 0.90)` returns the *upside* 90th percentile. In renewable debt-sizing, **P90** means 90% *exceedance* ($q_{0.10}$, downside). `windsolar-rs` enforces `p99 <= p90 <= p50 <= p10` everywhere.
2. **Naive i.i.d. bootstrapping of hourly weather & prices ($\ell = 1$):**
   Resampling isolated hours destroys synoptic persistence (3–7 day weather fronts and scarcity streaks). As shown in Section 5 Table 3 Panel B, naive i.i.d. resampling understates 30-year NPV standard deviation by **77%** (`0.23×` oracle SD) and inflates bankable P90 NPV by **+$2.81M** on a single 100 MW asset.
3. **Omitting $\widehat{\operatorname{Cov}}(\hat{k}, \hat{c})$ in Delta-method standard errors:**
   Because Weibull $(\hat{k}, \hat{c})$ are correlated in finite and large samples, dropping the off-diagonal term `cov_kc` distorts confidence interval width for nonlinear functionals such as mean wind power density $W(k, c)$. Table 1 shows `Cov_95(W_diag)` over-covers at **0.976–0.979** (excessively conservative intervals), whereas full-covariance `Cov_95(W_full)` hits **0.949–0.953**.
4. **Substituting $\epsilon = 10^{-6}$ for calm/zero wind hours:**
   Replacing $v_i = 0$ with a tiny positive number forces $\ln v_i \to -\infty$, catastrophically dragging $\hat{k}$ downward. Always use `CalmHandling::CensoredCalmFraction { threshold }` when calm hours occur.
5. **Ignoring small-sample MLE bias in $\hat{k}$:**
   At $n = 30$, the Weibull shape MLE $\hat{k}$ carries **+0.1172** upward finite-sample bias (+5.5% of $k_0 = 2.15$). Report Ross (1996) `bias_corrected_k` (**+0.0151** bias at $n = 30$) alongside the exact MLE when fitting short mast campaigns or plant-level cross-sections.
6. **Unsynchronized portfolio bootstrapping (`synchronize_sites = false`):**
   Resampling each site with an independent clock destroys contemporaneous weather/grid correlation, spuriously inflating the reported diversification benefit $\mathrm{Div}_{\mathrm{P90}}$. Keep `synchronize_sites = true` (default) for multi-site valuation.
7. **Longitude/UTC sign errors in solar timestamps:**
   `windsolar-core` expects East-positive longitude (`-112.07` for Phoenix, AZ) and UTC hour in `[0, 24)` (`hour_utc`). Feeding local standard time without converting to UTC shifts solar noon by 60°–120° and produces zero daytime generation.

---

## 5. Diagnostic Interpretation & Verified Replication Output

### 5.1 Key Output Diagnostics

- **`WeibullFit`:** Check `score_residual < 1e-12` (Newton convergence), compare `shape_k` vs `bias_corrected_k` (diverges if $n < 100$), inspect `calm_fraction` (hurdle mass), and compare `std_err_k` / `cov_kc` in Delta-method inference.
- **`MarketMetrics`:** Inspect `value_factor` ($\mathrm{VF} < 1$ signals cannibalization), `gen_price_correlation` (sign matches $\mathrm{VF} - 1$), `profile_cost_usd_mwh` (dollar penalty relative to baseload), and `curtailed_revenue_delta_usd` (avoided negative-LMP loss).
- **`RiskQuantiles`:** Verify `p99 <= p90 <= p50 <= p10`, inspect `p90_to_p50_ratio` (revenue stability; lower values tighten debt sizing), `cvar_p90` / `cvar_p99` (Expected Shortfall beyond exceedance), and `skewness` / `excess_kurtosis` (tail asymmetry from inverter clipping or scarcity spikes).
- **`PortfolioRiskResult`:** Report `diversification_benefit_p90_usd` and verify it reflects genuine geographic/technology anti-correlation under `synchronize_sites = true`.

### 5.2 Verified Output from `examples/phd_replication.rs`

All tables below were produced by running `cargo run --release --example phd_replication` (total runtime **1,848.42 ms**, all internal checks passed).

#### Table 1 — Weibull MLE Finite-Sample Properties ($k_0 = 2.15$, $c_0 = 8.40$ m/s, $W_0 = 449.6$ W/m², $M = 1{,}000$)

| $n$ | Bias($\hat{k}$) | Bias($\hat{k}_{\mathrm{Ross}}$) | RMSE($\hat{k}$) | $\overline{\mathrm{SE}}(\hat{k})/\mathrm{SD}$ | Cov$_{95}(\hat{k})$ | Size$_{0.05}$ | Cov$_{95}(W_{\mathrm{full}})$ | Cov$_{95}(W_{\mathrm{diag}})$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | +0.1172 | +0.0151 | 0.3611 | 0.951 | 0.960 | 0.040 | 0.912 | 0.937 |
| 100 | +0.0392 | +0.0101 | 0.1804 | 0.971 | 0.934 | 0.066 | 0.933 | 0.961 |
| 500 | +0.0083 | +0.0026 | 0.0763 | 0.993 | 0.940 | 0.060 | 0.949 | 0.976 |
| 2000 | -0.0002 | -0.0016 | 0.0368 | 1.018 | 0.954 | 0.046 | 0.952 | 0.979 |
| 8760 | +0.0007 | +0.0004 | 0.0182 | 0.985 | 0.946 | 0.054 | 0.953 | 0.976 |

*Interpretation:* Ross (1996) removes 87% of the small-sample shape bias at $n = 30$. RMSE decays at the parametric $n^{-1/2}$ rate (`0.3611` $\to$ `0.0182`). Full-covariance Delta-method coverage converges tightly to nominal `0.950` (`0.949–0.953` for $n \ge 500$), whereas diagonal-only SEs over-cover (`0.976–0.979`).

#### Table 2 — Wald Test Size & Power vs. Rayleigh Benchmark ($H_0: k = 2.00$, $\alpha = 0.05$, $M = 1{,}000$)

| Alternative $\delta = k - 2.00$ | $n = 100$ | $n = 500$ | $n = 2000$ |
|---:|---:|---:|---:|
| +0.00 (size) | 0.050 | 0.044 | 0.057 |
| +0.05 | 0.062 | 0.115 | 0.285 |
| +0.10 | 0.112 | 0.294 | 0.792 |
| +0.15 | 0.130 | 0.564 | 0.990 |
| +0.25 | 0.299 | 0.931 | 1.000 |
| +0.40 | 0.643 | 1.000 | 1.000 |

*Interpretation:* Empirical size tracks `0.050` across all sample sizes (`0.044–0.057`). Detecting a modest shape departure of $\delta = 0.10$ with ~80% power requires roughly $n = 2{,}000$ independent observations.

#### Table 3 — Worked Policy Counterfactuals & Persistent AR(1) Block-Bootstrap Diagnostic

**Panel A: 4-Site Hybrid Portfolio Counterfactuals (35,040 site-hours, $B = 500$, CBB $\ell = 168$ h, $r = 6\%$)**

| Regime | CF | $p_{\mathrm{cap}}$ | VF | $\eta_{\mathrm{wake}}$ | Clip (MWh) | Curt. ($M) | P50 ($M) | P90 ($M) | Div. ($M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I. Low-VRE Baseline (7D, 1.20) | 0.278 | 39.15 | 1.055 | 0.976 | 0.0 | 0.00 | 283.04 | 282.82 | +0.26 |
| II. High-Solar Cannib. (7D, 1.20) | 0.278 | 11.15 | 0.358 | 0.976 | 0.0 | 3.12 | 80.59 | 78.42 | +0.09 |
| III. Inverter Oversize (7D, 1.45) | 0.321 | 10.20 | 0.327 | 0.976 | 47.6 | 3.70 | 85.18 | 82.63 | +0.12 |
| IV. Dense Wind Wake (5D, 1.20) | 0.277 | 11.10 | 0.356 | 0.964 | 0.0 | 3.12 | 79.97 | 77.80 | +0.09 |

*Key findings:* Under High-Solar Cannibalization (Regime II), `ERCOT-WEST-PV` exhibits $\rho(G,p) = -0.7422$, profile cost **$27.09/MWh**, and value factor **0.1272** (exact Hirth identity verified to $\le 4.39 \times 10^{-15}$ across all four regimes), with 6,823 negative-LMP site-hours and **$3.12M** economic curtailment value. Oversizing PV DC/AC from 1.20 to 1.45 (Regime III) sacrifices **47.6 MWh** to inverter clipping yet raises fleet CF from `0.278` to `0.321` and adds **+$4.21M** in 30-year P90 NPV. Tightening wind turbine spacing from 7D to 5D (Regime IV) lowers mean wake array efficiency from `0.976` to `0.964` and reduces portfolio P90 NPV by **-$0.62M**.

**Panel B: Dependent-Data Block-Bootstrap Diagnostic (AR(1) $\phi = 0.94$, $T = 8{,}760$ h, $B = 1{,}000$)**

| Resampling Kernel | Block | SD ($M) | SD/Oracle | P50 ($M) | P90 ($M) | P99 ($M) | P90/P50 |
|---|---|---:|---:|---:|---:|---:|---:|
| True Persistent DGP (Oracle) | $\phi=0.94$ exact | 1.08 | 1.00 | 235.05 | 233.86 | 232.59 | 0.9949 |
| Naive i.i.d. CBB | $\ell = 1$ h | 0.25 | 0.23 | 236.99 | 236.67 | 236.43 | 0.9986 |
| Diurnal CBB | $\ell = 24$ h | 0.93 | 0.86 | 236.99 | 235.80 | 234.77 | 0.9950 |
| Synoptic Weekly CBB | $\ell = 168$ h | 1.49 | 1.38 | 237.02 | 235.07 | 233.63 | 0.9918 |
| Stationary Block | $\bar{\ell} = 168$ h | 1.86 | 1.73 | 236.88 | 234.66 | 232.54 | 0.9907 |

*Interpretation:* Naive i.i.d. resampling ($\ell = 1$ h) severely understates risk (`SD/Oracle = 0.23`), and diurnal blocking ($\ell = 24$ h) still misses multi-day synoptic autocorrelation (`0.86`). Weekly synoptic blocking ($\ell = 168$ h) restores conservative tail sizing (`P90/P50 = 0.9918` vs oracle `0.9949`). Because all bootstrap kernels resample from a single 8,760-hour realization, the $2M difference between bootstrap P50 (~$237.0M) and the oracle P50 ($235.05M) reflects finite-year sampling error in the observed realization — reinforcing why multi-year historical inputs are critical for point-level NPV estimates.

---

## 6. Migrating Stata, R, and Python Replication Code to `windsolar-rs`

Build the CLI binary once with `cargo build --release` (all three wrappers auto-discover `target/release/windsolar` or respect `WINDSOLAR_BIN`).

### 6.1 Stata (`streg`/`ml` + `bstrap` $\to$ `wrappers/stata/windsolar.ado`)

**Before (pure Stata):**
```stata
* Slow MLE loop + manual hourly physics + non-synchronized bsample
stset wind_speed_m_s
streg, dist(weibull)
* (plus custom ado loops for Spencer/Erbs/Hay-Davies/Jensen)
```

**After (`windsolar.ado`, native `eclass`, zero SSC packages):**
```stata
adopath + "wrappers/stata"

* 1. Weibull MLE with exact Fisher covariance matrix (posts e(b), e(V), e(ll), e(aic), e(bic))
import delimited "benchmarks/data/parity.csv", clear
windsolar wind_speed_m_s, subcmd(weibull)
ereturn display
* Compatible with esttab / estout for LaTeX regression tables

* 2. Full hourly physics + Hirth (2013) metrics + 30-year Circular Block Bootstrap
windsolar, reps(500) horizon(30) blockhours(168) seed(20260101)
display "CF=" e(fleet_cf) "  P_cap=" e(capture_price) "  P90=" e(npv_p90)
```

*Measured same-host speedup (`mm4`, 4.38M site-hours, [`README.md`](../README.md)):* **10.75× E2E / 15.71× compute** vs StataNow 19.5 SE.

### 6.2 R (`fitdistrplus` + `solaR` + `boot::tsboot` $\to$ `wrappers/r/windsolar.R`)

**Before (R):**
```r
fit <- fitdistrplus::fitdist(speeds, "weibull")
# plus separate solaR / bReeze / boot::tsboot calls with inconsistent defaults
```

**After (`windsolar.R`, zero mandatory CRAN JSON dependencies):**
```r
source("wrappers/r/windsolar.R")

# 1. Weibull MLE returning tidy S3 object ($coef, $se, $summary)
wb <- windsolar_weibull_mle("benchmarks/data/parity.csv", col = "wind_speed_m_s")
wb$summary

# 2. Full portfolio estimation + 30-year synchronized block bootstrap
est <- windsolar_estimate("benchmarks/data/parity.csv", reps = 500L, horizon = 30L)
est$summary
est$sites
```

*Measured same-host speedup (`m5`, 4.38M site-hours, [`README.md`](../README.md)):* **2.17× E2E / 10.51× compute** vs R 4.6.2.

### 6.3 Python (`scipy.stats.weibull_min` + `pvlib` + NumPy $\to$ `wrappers/python/windsolar_py.py`)

**Before (Python):**
```python
from scipy.stats import weibull_min
k, loc, c = weibull_min.fit(speeds, floc=0)
# plus manual pvlib + custom NumPy block bootstrap (high peak RSS)
```

**After (`windsolar_py.py`, returns dataclasses with `numpy.ndarray` fields):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import windsolar_py as ws

wb = ws.weibull_mle("benchmarks/data/parity.csv", col="wind_speed_m_s")
print(wb.params, wb.std_errors)  # [k, c] and observed Fisher SEs

est = ws.estimate("benchmarks/data/parity.csv", reps=500, horizon=30, block_hours=168)
print(est.fleet_capture_price_usd_mwh, est.npv_quantiles / 1e6)  # [P50, P90, P99] ($M)
```

*Measured same-host speedup (`m4`, 4.38M site-hours, [`README.md`](../README.md)):* **3.85× E2E / 15.76× compute** vs Python 3.12 / NumPy 2.6. For zero-overhead in-memory Monte Carlo studies (like `examples/phd_replication.rs`), embed `windsolar-core` directly in Rust to eliminate CSV parsing entirely.

### 6.4 Journal Replication-Package Checklist

1. **Pin deterministic seeds:** Record `BootstrapConfig.seed` (and `Xoshiro256PlusPlus::from_seed_and_stream` master seeds); results are bitwise invariant to thread count (`std::thread::scope`).
2. **Verify zero-dependency lockfile:** `Cargo.lock` contains only `windsolar-core` and `windsolar-cli`.
3. **Document calm-hour & bootstrap choices:** Report `CalmHandling`, `BootstrapMethod`, block length $\ell$, horizon $Y$, discount rate $r$, degradation $d$, and `synchronize_sites`.
4. **Run local CI before archiving:**
   ```bash
   bash scripts/verify.sh
   cargo run --release --example phd_replication
   ```
5. **Cross-check parity tolerances:** Run `python3 benchmarks/compare_parity.py` if shipping multi-language replication wrappers (verified tolerance: `1e-8`).
