//! Renewable merchant economics and 30-year block-bootstrap revenue risk.
//!
//! Primary references:
//! - Hirth (2013, *Energy Economics*): Market value, capture price, and value factor
//! - Künsch (1989); Politis & Romano (1992, 1994): Circular, moving, and stationary block bootstraps
//! - Hyndman & Fan (1996): Type-7 linear sample quantile estimator
//!
//! **Exceedance probability convention:** Throughout this module, `p90` denotes the
//! project-finance 90% exceedance level $F^{-1}(0.10)$ (conservative downside case),
//! `p50` denotes the median $F^{-1}(0.50)$, and `p99` denotes the 99% exceedance
//! stress level $F^{-1}(0.01)$, satisfying `p99 <= p90 <= p50 <= p10`.

use std::thread;

use crate::error::{
    check_finite, check_positive, check_range, check_slice_finite, Result, WindsolarError,
};
use crate::linalg::{BivariateWelford, KahanSum};
use crate::rng::Xoshiro256PlusPlus;

/// Hourly merchant market valuation metrics (Hirth 2013).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketMetrics {
    /// Number of hourly intervals evaluated.
    pub n_hours: usize,
    /// Total delivered electrical energy $\sum_t G_t \Delta t$ (MWh).
    pub total_generation_mwh: f64,
    /// Total gross merchant revenue $\sum_t G_t p_t \Delta t$ (USD).
    pub total_revenue_usd: f64,
    /// Realized capacity factor $\text{CF} = E_{\text{tot}} / (C \cdot T \Delta t) \in [0, 1]$.
    pub capacity_factor: f64,
    /// Time-weighted baseload wholesale price $\bar{p}$ ($\text{USD}\,\text{MWh}^{-1}$).
    pub baseload_price_usd_mwh: f64,
    /// Generation-weighted capture price $p_{\text{cap}} = R_{\text{tot}} / E_{\text{tot}}$ ($\text{USD}\,\text{MWh}^{-1}$).
    pub capture_price_usd_mwh: f64,
    /// Hirth (2013) value factor $\text{VF} = p_{\text{cap}} / \bar{p}$ (`None` if $\bar{p} = 0$).
    pub value_factor: Option<f64>,
    /// Profile cost $\bar{p} - p_{\text{cap}}$ ($\text{USD}\,\text{MWh}^{-1}$).
    pub profile_cost_usd_mwh: f64,
    /// Pearson correlation $\rho(G, p)$ governing the covariance decomposition of VF.
    pub gen_price_correlation: f64,
    /// Count of intervals with strictly negative wholesale LMP ($p_t < 0$).
    pub negative_price_hours: usize,
    /// Incremental revenue gained by zero-marginal-cost curtailment whenever $p_t < 0$ (USD).
    pub curtailed_revenue_delta_usd: f64,
}

/// Block resampling kernel for multi-year revenue risk simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BootstrapMethod {
    /// Circular Block Bootstrap (Politis & Romano 1992) with fixed block length in hours.
    CircularBlock {
        /// Contiguous block length $\ell$ in hours (default `168` = 1 week).
        block_len_hours: usize,
    },
    /// Moving Block Bootstrap (Künsch 1989) without end-to-start wrap-around.
    MovingBlock {
        /// Contiguous block length $\ell$ in hours.
        block_len_hours: usize,
    },
    /// Stationary Block Bootstrap (Politis & Romano 1994) with geometric random block lengths.
    StationaryBlock {
        /// Expected block length $\bar{\ell} = 1 / q$ in hours.
        mean_block_len_hours: f64,
    },
    /// Calendar-year block bootstrap resampling entire 8,760-hour years (requires $\ge 2$ years).
    AnnualCalendarBlock,
}

impl Default for BootstrapMethod {
    fn default() -> Self {
        Self::CircularBlock {
            block_len_hours: 168,
        }
    }
}

/// Configuration for 30-year block-bootstrap P50/P90/P99 revenue risk estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapConfig {
    /// Economic asset lifetime $Y$ in years (default `30`).
    pub horizon_years: usize,
    /// Hours per simulated project year $T_y$ (default `8760`).
    pub hours_per_year: usize,
    /// Number of Monte Carlo block-bootstrap replications $B$ (default `1000`).
    pub n_replications: usize,
    /// Block resampling kernel.
    pub method: BootstrapMethod,
    /// Real annual discount rate $r$ (WACC) for 30-year revenue NPV (default `0.06`).
    pub discount_rate: f64,
    /// Annual geometric generation degradation rate $d \in [0, 1)$ (e.g., `0.005` for PV, `0.0` for wind).
    pub annual_degradation_rate: f64,
    /// Whether to synchronize block start indices across all sites in portfolio simulations
    /// to preserve contemporaneous spatial correlation.
    pub synchronize_sites: bool,
    /// Master 64-bit deterministic seed.
    pub seed: u64,
    /// Optional worker thread override for `std::thread::scope` (`None` = available parallelism).
    pub num_threads: Option<usize>,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            horizon_years: 30,
            hours_per_year: 8760,
            n_replications: 1000,
            method: BootstrapMethod::default(),
            discount_rate: 0.06,
            annual_degradation_rate: 0.005,
            synchronize_sites: true,
            seed: 2026_0101,
            num_threads: None,
        }
    }
}

/// Exceedance-probability distribution summary for a bootstrapped risk metric.
///
/// Follows renewable project-finance convention where `p90` = $q_{0.10}$ (downside)
/// and `p10` = $q_{0.90}$ (upside), so `p99 <= p95 <= p90 <= p50 <= p10 <= p01`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskQuantiles {
    /// Sample mean across bootstrap replications.
    pub mean: f64,
    /// Unbiased sample standard deviation ($B - 1$ denominator).
    pub std_dev: f64,
    /// 99% exceedance level ($q_{0.01}$, severe downside stress case).
    pub p99: f64,
    /// 95% exceedance level ($q_{0.05}$).
    pub p95: f64,
    /// 90% exceedance level ($q_{0.10}$, project-finance debt-sizing case).
    pub p90: f64,
    /// 75% exceedance level ($q_{0.25}$).
    pub p75: f64,
    /// 50% exceedance level ($q_{0.50}$, median base case).
    pub p50: f64,
    /// 25% exceedance level ($q_{0.75}$).
    pub p25: f64,
    /// 10% exceedance level ($q_{0.90}$, upside case).
    pub p10: f64,
    /// 5% exceedance level ($q_{0.95}$).
    pub p05: f64,
    /// 1% exceedance level ($q_{0.99}$).
    pub p01: f64,
    /// Downside Expected Shortfall (CVaR) of draws below `p90`.
    pub cvar_p90: f64,
    /// Downside Expected Shortfall (CVaR) of draws below `p99`.
    pub cvar_p99: f64,
    /// Adjusted Fisher-Pearson sample skewness ($B \ge 3$; `0.0` if degenerate).
    pub skewness: f64,
    /// Sample excess kurtosis ($B \ge 4$; `0.0` if degenerate).
    pub excess_kurtosis: f64,
}

/// Site-level input series for 30-year block-bootstrap revenue risk analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteHourlySeries {
    /// Unique site identifier.
    pub site_id: String,
    /// Installed AC nameplate capacity $C$ in MW.
    pub capacity_mw: f64,
    /// Hourly AC electrical generation $G_t$ in MW.
    pub generation_mw: Vec<f64>,
    /// Hourly wholesale LMP $p_t$ in $\text{USD}\,\text{MWh}^{-1}$.
    pub price_usd_mwh: Vec<f64>,
    /// Time step duration $\Delta t$ in hours (default `1.0`).
    pub dt_hours: f64,
}

/// Site-level 30-year block-bootstrap P50/P90/P99 revenue and capacity-factor risk result.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteRiskResult {
    /// Site identifier.
    pub site_id: String,
    /// Deterministic baseline historical market metrics.
    pub baseline_metrics: MarketMetrics,
    /// Distribution of 30-year average capacity factor across replications.
    pub capacity_factor_risk: RiskQuantiles,
    /// Distribution of average annual gross revenue (USD/yr).
    pub annual_revenue_risk: RiskQuantiles,
    /// Distribution of 30-year discounted merchant revenue NPV (USD).
    pub horizon_npv_risk: RiskQuantiles,
    /// Distribution of 30-year generation-weighted capture price ($\text{USD}\,\text{MWh}^{-1}$).
    pub capture_price_risk: RiskQuantiles,
    /// Distribution of 30-year value factor.
    pub value_factor_risk: RiskQuantiles,
    /// Project-finance downside ratio $\text{NPV}_{\text{P90}} / \text{NPV}_{\text{P50}}$.
    pub p90_to_p50_ratio: f64,
}

/// Fleet/portfolio-level 30-year block-bootstrap revenue risk across $S$ sites.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioRiskResult {
    /// Individual site-level risk distributions (length $S$).
    pub site_results: Vec<SiteRiskResult>,
    /// Aggregate portfolio 30-year revenue NPV distribution (USD).
    pub portfolio_npv_risk: RiskQuantiles,
    /// Aggregate portfolio average annual revenue distribution (USD/yr).
    pub portfolio_annual_revenue_risk: RiskQuantiles,
    /// Sum of standalone site P90 NPVs $\sum_s \text{NPV}_{s,\text{P90}}$ (USD).
    pub sum_standalone_p90_npv_usd: f64,
    /// Spatial diversification benefit $\text{NPV}_{\text{port,P90}} - \sum_s \text{NPV}_{s,\text{P90}}$ (USD).
    pub diversification_benefit_p90_usd: f64,
    /// Portfolio-level $\text{NPV}_{\text{P90}} / \text{NPV}_{\text{P50}}$ stability ratio.
    pub portfolio_p90_to_p50_ratio: f64,
}

/// Computes hourly Capacity Factor, Baseload Price, Capture Price, and Value Factor (Hirth 2013).
pub fn compute_market_metrics(
    generation_mw: &[f64],
    price_usd_mwh: &[f64],
    capacity_mw: f64,
    dt_hours: f64,
) -> Result<MarketMetrics> {
    if generation_mw.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "economics::compute_market_metrics",
        });
    }
    if generation_mw.len() != price_usd_mwh.len() {
        return Err(WindsolarError::DimensionMismatch {
            expected: generation_mw.len(),
            actual: price_usd_mwh.len(),
            context: "economics::compute_market_metrics",
        });
    }
    check_positive("capacity_mw", capacity_mw)?;
    check_positive("dt_hours", dt_hours)?;
    check_slice_finite("generation_mw", generation_mw)?;
    check_slice_finite("price_usd_mwh", price_usd_mwh)?;

    let n = generation_mw.len();
    let mut sum_energy = KahanSum::new();
    let mut sum_rev = KahanSum::new();
    let mut sum_price = KahanSum::new();
    let mut sum_curt_delta = KahanSum::new();
    let mut neg_hours = 0_usize;
    let mut bv = BivariateWelford::new();

    for (idx, (&g, &p)) in generation_mw.iter().zip(price_usd_mwh.iter()).enumerate() {
        if g < 0.0 {
            return Err(WindsolarError::InvalidInput {
                field: "generation_mw",
                reason: format!("negative generation {g} at index {idx}"),
            });
        }
        let e = g * dt_hours;
        sum_energy.add(e);
        sum_rev.add(e * p);
        sum_price.add(p);
        if p < 0.0 {
            neg_hours += 1;
            sum_curt_delta.add(e * (-p));
        }
        bv.push(g, p);
    }

    let total_generation_mwh = sum_energy.total();
    if total_generation_mwh <= 0.0 {
        return Err(WindsolarError::InvalidInput {
            field: "generation_mw",
            reason: "total generation is zero; capture price is undefined".to_string(),
        });
    }
    let total_revenue_usd = sum_rev.total();
    let capacity_factor = total_generation_mwh / (capacity_mw * (n as f64) * dt_hours);
    let baseload_price_usd_mwh = sum_price.total() / (n as f64);
    let capture_price_usd_mwh = total_revenue_usd / total_generation_mwh;
    let value_factor = if baseload_price_usd_mwh.abs() <= 1e-15 {
        None
    } else {
        Some(capture_price_usd_mwh / baseload_price_usd_mwh)
    };
    let profile_cost_usd_mwh = baseload_price_usd_mwh - capture_price_usd_mwh;
    let gen_price_correlation = bv.correlation();

    Ok(MarketMetrics {
        n_hours: n,
        total_generation_mwh,
        total_revenue_usd,
        capacity_factor,
        baseload_price_usd_mwh,
        capture_price_usd_mwh,
        value_factor,
        profile_cost_usd_mwh,
        gen_price_correlation,
        negative_price_hours: neg_hours,
        curtailed_revenue_delta_usd: sum_curt_delta.total(),
    })
}

/// Computes the Hyndman & Fan (1996) Type-7 quantile at probability `q in [0, 1]` on a sorted slice.
pub fn quantile_type7_sorted(sorted_samples: &[f64], q: f64) -> Result<f64> {
    if sorted_samples.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "economics::quantile_type7_sorted",
        });
    }
    check_range("q", q, 0.0, 1.0)?;
    let n = sorted_samples.len();
    if n == 1 {
        check_finite("sorted_samples[0]", sorted_samples[0])?;
        return Ok(sorted_samples[0]);
    }
    let h = q * ((n - 1) as f64);
    let j = (h.floor() as usize).min(n - 1);
    let j1 = (j + 1).min(n - 1);
    let gamma = h - (j as f64);
    let lo = sorted_samples[j];
    let hi = sorted_samples[j1];
    check_finite("sorted_samples", lo)?;
    check_finite("sorted_samples", hi)?;
    Ok((1.0 - gamma) * lo + gamma * hi)
}

/// Summarizes a mutable sample slice in-place (avoiding cloning) into exceedance quantiles, CVaR, and moments.
pub(crate) fn summarize_risk_quantiles_in_place(sorted: &mut [f64]) -> Result<RiskQuantiles> {
    if sorted.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "economics::summarize_risk_quantiles",
        });
    }
    check_slice_finite("samples", sorted)?;
    sorted.sort_by(f64::total_cmp);

    let b = sorted.len();
    let b_f = b as f64;

    let mut sum = KahanSum::new();
    for &x in sorted.iter() {
        sum.add(x);
    }
    let mean = sum.total() / b_f;

    let mut m2 = KahanSum::new();
    for &x in sorted.iter() {
        let d = x - mean;
        m2.add(d * d);
    }
    let sample_var = if b >= 2 {
        (m2.total() / ((b - 1) as f64)).max(0.0)
    } else {
        0.0
    };
    let std_dev = sample_var.sqrt();

    let (skewness, excess_kurtosis) = if std_dev > 0.0 && b >= 3 {
        let mut s3 = KahanSum::new();
        let mut s4 = KahanSum::new();
        for &x in sorted.iter() {
            let z = (x - mean) / std_dev;
            let z2 = z * z;
            s3.add(z2 * z);
            s4.add(z2 * z2);
        }
        let g1 = (b_f / ((b_f - 1.0) * (b_f - 2.0))) * s3.total();
        let g2 = if b >= 4 {
            let term1 =
                (b_f * (b_f + 1.0)) / ((b_f - 1.0) * (b_f - 2.0) * (b_f - 3.0)) * s4.total();
            let term2 = 3.0 * (b_f - 1.0) * (b_f - 1.0) / ((b_f - 2.0) * (b_f - 3.0));
            term1 - term2
        } else {
            0.0
        };
        (g1, g2)
    } else {
        (0.0, 0.0)
    };

    let p99 = quantile_type7_sorted(sorted, 0.01)?;
    let p95 = quantile_type7_sorted(sorted, 0.05)?;
    let p90 = quantile_type7_sorted(sorted, 0.10)?;
    let p75 = quantile_type7_sorted(sorted, 0.25)?;
    let p50 = quantile_type7_sorted(sorted, 0.50)?;
    let p25 = quantile_type7_sorted(sorted, 0.75)?;
    let p10 = quantile_type7_sorted(sorted, 0.90)?;
    let p05 = quantile_type7_sorted(sorted, 0.95)?;
    let p01 = quantile_type7_sorted(sorted, 0.99)?;

    let k90 = ((0.10 * b_f).floor() as usize).max(1);
    let mut sum_cvar90 = KahanSum::new();
    for &x in &sorted[..k90] {
        sum_cvar90.add(x);
    }
    let cvar_p90 = sum_cvar90.total() / (k90 as f64);

    let k99 = ((0.01 * b_f).floor() as usize).max(1);
    let mut sum_cvar99 = KahanSum::new();
    for &x in &sorted[..k99] {
        sum_cvar99.add(x);
    }
    let cvar_p99 = sum_cvar99.total() / (k99 as f64);

    Ok(RiskQuantiles {
        mean,
        std_dev,
        p99,
        p95,
        p90,
        p75,
        p50,
        p25,
        p10,
        p05,
        p01,
        cvar_p90,
        cvar_p99,
        skewness,
        excess_kurtosis,
    })
}

/// Summarizes an unsorted sample slice into exceedance quantiles (`p99..p01`), CVaR, and moments.
pub fn summarize_risk_quantiles(samples: &[f64]) -> Result<RiskQuantiles> {
    let mut sorted = samples.to_vec();
    summarize_risk_quantiles_in_place(&mut sorted)
}

/// Interleaved doubled circular prefix-sum table for $O(1)$ cache-friendly block accumulation.
///
/// Storing `[energy, revenue, price]` interleaved in a single contiguous `Vec<[f64; 3]>`
/// fetches all three prefix totals in one cache-line load per block endpoint (3x fewer misses).
struct SitePrefixTables {
    t_obs: usize,
    capacity_mw: f64,
    dt_hours: f64,
    total_energy: f64,
    total_revenue: f64,
    total_price: f64,
    /// Length `2 * t_obs + 1`, each entry `[energy, revenue, price]`.
    pref: Vec<[f64; 3]>,
}

impl SitePrefixTables {
    fn build_slices(
        generation_mw: &[f64],
        price_usd_mwh: &[f64],
        capacity_mw: f64,
        dt_hours: f64,
    ) -> Result<Self> {
        let t_obs = generation_mw.len();
        if t_obs == 0 {
            return Err(WindsolarError::EmptySeries {
                context: "SitePrefixTables::build",
            });
        }
        if price_usd_mwh.len() != t_obs {
            return Err(WindsolarError::DimensionMismatch {
                expected: t_obs,
                actual: price_usd_mwh.len(),
                context: "SitePrefixTables::build",
            });
        }
        check_positive("capacity_mw", capacity_mw)?;
        check_positive("dt_hours", dt_hours)?;
        check_slice_finite("generation_mw", generation_mw)?;
        check_slice_finite("price_usd_mwh", price_usd_mwh)?;

        let doubled = 2 * t_obs;
        let mut pref = Vec::with_capacity(doubled + 1);

        let mut acc_e = KahanSum::new();
        let mut acc_r = KahanSum::new();
        let mut acc_p = KahanSum::new();

        pref.push([0.0, 0.0, 0.0]);

        for k in 0..doubled {
            let idx = if k < t_obs { k } else { k - t_obs };
            let g = generation_mw[idx];
            if g < 0.0 && k < t_obs {
                return Err(WindsolarError::InvalidInput {
                    field: "generation_mw",
                    reason: format!("negative generation {g} at index {idx}"),
                });
            }
            let p = price_usd_mwh[idx];
            let e = g * dt_hours;
            acc_e.add(e);
            acc_r.add(e * p);
            acc_p.add(p);
            pref.push([acc_e.total(), acc_r.total(), acc_p.total()]);
        }

        let totals = pref[t_obs];
        Ok(Self {
            t_obs,
            capacity_mw,
            dt_hours,
            total_energy: totals[0],
            total_revenue: totals[1],
            total_price: totals[2],
            pref,
        })
    }

    /// Evaluates `(energy_mwh, revenue_usd, sum_price)` over `len` contiguous circular hours
    /// starting at `start in 0..t_obs` in $O(1)$ time.
    #[inline]
    fn block_sums(&self, start: usize, len: usize) -> (f64, f64, f64) {
        if len <= self.t_obs {
            let ps = self.pref[start];
            let pe = self.pref[start + len];
            (pe[0] - ps[0], pe[1] - ps[1], pe[2] - ps[2])
        } else {
            let wraps = (len / self.t_obs) as f64;
            let rem = len % self.t_obs;
            let ps = self.pref[start];
            let pe = self.pref[start + rem];
            (
                wraps * self.total_energy + (pe[0] - ps[0]),
                wraps * self.total_revenue + (pe[1] - ps[1]),
                wraps * self.total_price + (pe[2] - ps[2]),
            )
        }
    }
}

/// Validates `BootstrapConfig` against observed series length `t_obs`.
fn validate_bootstrap_config(config: &BootstrapConfig, t_obs: usize) -> Result<()> {
    if config.horizon_years == 0 {
        return Err(WindsolarError::InvalidInput {
            field: "horizon_years",
            reason: "horizon_years must be >= 1".to_string(),
        });
    }
    if config.hours_per_year == 0 {
        return Err(WindsolarError::InvalidInput {
            field: "hours_per_year",
            reason: "hours_per_year must be >= 1".to_string(),
        });
    }
    if config.n_replications == 0 {
        return Err(WindsolarError::InvalidInput {
            field: "n_replications",
            reason: "n_replications must be >= 1".to_string(),
        });
    }
    check_finite("discount_rate", config.discount_rate)?;
    if config.discount_rate <= -1.0 {
        return Err(WindsolarError::OutOfRange {
            field: "discount_rate",
            value: config.discount_rate,
            min: -1.0 + f64::EPSILON,
            max: f64::INFINITY,
        });
    }
    check_range(
        "annual_degradation_rate",
        config.annual_degradation_rate,
        0.0,
        1.0 - f64::EPSILON,
    )?;
    if let Some(nt) = config.num_threads {
        if nt == 0 {
            return Err(WindsolarError::InvalidInput {
                field: "num_threads",
                reason: "num_threads must be >= 1".to_string(),
            });
        }
    }
    match config.method {
        BootstrapMethod::CircularBlock { block_len_hours }
        | BootstrapMethod::MovingBlock { block_len_hours } => {
            if block_len_hours == 0 || block_len_hours > t_obs {
                return Err(WindsolarError::InvalidInput {
                    field: "block_len_hours",
                    reason: format!("block_len_hours ({block_len_hours}) must be in 1..={t_obs}"),
                });
            }
        }
        BootstrapMethod::StationaryBlock {
            mean_block_len_hours,
        } => {
            check_finite("mean_block_len_hours", mean_block_len_hours)?;
            if mean_block_len_hours < 1.0 {
                return Err(WindsolarError::OutOfRange {
                    field: "mean_block_len_hours",
                    value: mean_block_len_hours,
                    min: 1.0,
                    max: f64::INFINITY,
                });
            }
        }
        BootstrapMethod::AnnualCalendarBlock => {
            let n_years = t_obs / config.hours_per_year;
            if n_years < 2 {
                return Err(WindsolarError::InvalidInput {
                    field: "AnnualCalendarBlock",
                    reason: format!(
                        "AnnualCalendarBlock requires at least 2 full years ({} hours), got {t_obs}",
                        2 * config.hours_per_year
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Flat contiguous block schedule across an entire multi-year horizon (zero `Vec<Vec<...>>`).
struct BlockSchedule {
    starts: Vec<u32>,
    ends: Vec<u32>,
    lens: Vec<usize>,
    year_offsets: Vec<usize>,
    all_within_obs: bool,
}

impl BlockSchedule {
    fn with_capacity(horizon_years: usize, est_blocks_per_year: usize) -> Self {
        let cap = horizon_years.saturating_mul(est_blocks_per_year.max(1));
        Self {
            starts: Vec::with_capacity(cap),
            ends: Vec::with_capacity(cap),
            lens: Vec::with_capacity(cap),
            year_offsets: Vec::with_capacity(horizon_years + 1),
            all_within_obs: true,
        }
    }

    /// Draws block segments for `horizon_years` into flat reusable buffers (zero inner allocations).
    fn draw_horizon(
        &mut self,
        rng: &mut Xoshiro256PlusPlus,
        t_obs: usize,
        horizon_years: usize,
        hours_per_year: usize,
        method: BootstrapMethod,
    ) -> Result<()> {
        self.starts.clear();
        self.ends.clear();
        self.lens.clear();
        self.year_offsets.clear();
        self.year_offsets.push(0);
        self.all_within_obs = true;

        match method {
            BootstrapMethod::CircularBlock { block_len_hours } => {
                for _ in 0..horizon_years {
                    let mut rem = hours_per_year;
                    while rem > 0 {
                        let start = rng.next_usize_bounded(t_obs)?;
                        let take = block_len_hours.min(rem);
                        self.starts.push(start as u32);
                        self.ends.push((start + take) as u32);
                        self.lens.push(take);
                        rem -= take;
                    }
                    self.year_offsets.push(self.starts.len());
                }
            }
            BootstrapMethod::MovingBlock { block_len_hours } => {
                let bound = t_obs - block_len_hours + 1;
                for _ in 0..horizon_years {
                    let mut rem = hours_per_year;
                    while rem > 0 {
                        let start = rng.next_usize_bounded(bound)?;
                        let take = block_len_hours.min(rem);
                        self.starts.push(start as u32);
                        self.ends.push((start + take) as u32);
                        self.lens.push(take);
                        rem -= take;
                    }
                    self.year_offsets.push(self.starts.len());
                }
            }
            BootstrapMethod::StationaryBlock {
                mean_block_len_hours,
            } => {
                let stop_prob = (1.0 / mean_block_len_hours).clamp(f64::MIN_POSITIVE, 1.0);
                for _ in 0..horizon_years {
                    let mut rem = hours_per_year;
                    while rem > 0 {
                        let start = rng.next_usize_bounded(t_obs)?;
                        let len = rng.sample_geometric(stop_prob)?;
                        let take = len.min(rem);
                        self.starts.push(start as u32);
                        if take <= t_obs {
                            self.ends.push((start + take) as u32);
                        } else {
                            self.all_within_obs = false;
                            self.ends.push(0);
                        }
                        self.lens.push(take);
                        rem -= take;
                    }
                    self.year_offsets.push(self.starts.len());
                }
            }
            BootstrapMethod::AnnualCalendarBlock => {
                let n_years = t_obs / hours_per_year;
                for _ in 0..horizon_years {
                    let yr = rng.next_usize_bounded(n_years)?;
                    let start = yr * hours_per_year;
                    self.starts.push(start as u32);
                    self.ends.push((start + hours_per_year) as u32);
                    self.lens.push(hours_per_year);
                    self.year_offsets.push(self.starts.len());
                }
            }
        }
        Ok(())
    }
}

/// Precomputed degradation and discount multipliers for years `1..=horizon_years`.
struct YearWeights {
    degrad: Vec<f64>,
    discount: Vec<f64>,
}

impl YearWeights {
    fn new(config: &BootstrapConfig) -> Self {
        let y = config.horizon_years;
        let mut degrad = Vec::with_capacity(y);
        let mut discount = Vec::with_capacity(y);
        let one_minus_d = 1.0 - config.annual_degradation_rate;
        let inv_one_plus_r = 1.0 / (1.0 + config.discount_rate);
        let mut deg_acc = 1.0;
        let mut disc_acc = inv_one_plus_r;
        for _ in 0..y {
            degrad.push(deg_acc);
            discount.push(disc_acc);
            deg_acc *= one_minus_d;
            disc_acc *= inv_one_plus_r;
        }
        Self { degrad, discount }
    }
}

/// Evaluates one multi-year replication for one site over a flat `BlockSchedule`
/// using 4x-unrolled inner accumulators and interleaved cache-line prefix lookups.
/// Returns `(cf, annual_rev, npv, capture_price, value_factor)`.
#[inline]
fn eval_site_replication(
    prefix: &SitePrefixTables,
    schedule: &BlockSchedule,
    weights: &YearWeights,
    hours_per_year: usize,
) -> (f64, f64, f64, f64, f64) {
    let horizon = weights.degrad.len();
    let mut tot_energy = KahanSum::new();
    let mut tot_rev = KahanSum::new();
    let mut tot_npv = KahanSum::new();
    let mut tot_price = KahanSum::new();

    if schedule.all_within_obs {
        let pref = &prefix.pref;
        let starts = &schedule.starts;
        let ends = &schedule.ends;

        for y in 0..horizon {
            let b0 = schedule.year_offsets[y];
            let b1 = schedule.year_offsets[y + 1];

            let mut e0 = 0.0_f64;
            let mut e1 = 0.0_f64;
            let mut e2 = 0.0_f64;
            let mut e3 = 0.0_f64;
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            let mut r2 = 0.0_f64;
            let mut r3 = 0.0_f64;
            let mut p0 = 0.0_f64;
            let mut p1 = 0.0_f64;
            let mut p2 = 0.0_f64;
            let mut p3 = 0.0_f64;

            let mut k = b0;
            while k + 4 <= b1 {
                let ps0 = pref[starts[k] as usize];
                let pe0 = pref[ends[k] as usize];
                let ps1 = pref[starts[k + 1] as usize];
                let pe1 = pref[ends[k + 1] as usize];
                let ps2 = pref[starts[k + 2] as usize];
                let pe2 = pref[ends[k + 2] as usize];
                let ps3 = pref[starts[k + 3] as usize];
                let pe3 = pref[ends[k + 3] as usize];

                e0 += pe0[0] - ps0[0];
                e1 += pe1[0] - ps1[0];
                e2 += pe2[0] - ps2[0];
                e3 += pe3[0] - ps3[0];

                r0 += pe0[1] - ps0[1];
                r1 += pe1[1] - ps1[1];
                r2 += pe2[1] - ps2[1];
                r3 += pe3[1] - ps3[1];

                p0 += pe0[2] - ps0[2];
                p1 += pe1[2] - ps1[2];
                p2 += pe2[2] - ps2[2];
                p3 += pe3[2] - ps3[2];
                k += 4;
            }
            let mut e_tail = 0.0_f64;
            let mut r_tail = 0.0_f64;
            let mut p_tail = 0.0_f64;
            while k < b1 {
                let ps = pref[starts[k] as usize];
                let pe = pref[ends[k] as usize];
                e_tail += pe[0] - ps[0];
                r_tail += pe[1] - ps[1];
                p_tail += pe[2] - ps[2];
                k += 1;
            }

            let yr_e = ((e0 + e1) + (e2 + e3)) + e_tail;
            let yr_r = ((r0 + r1) + (r2 + r3)) + r_tail;
            let yr_p = ((p0 + p1) + (p2 + p3)) + p_tail;

            let deg = weights.degrad[y];
            let e_y = yr_e * deg;
            let r_y = yr_r * deg;
            tot_energy.add(e_y);
            tot_rev.add(r_y);
            tot_npv.add(r_y * weights.discount[y]);
            tot_price.add(yr_p);
        }
    } else {
        for y in 0..horizon {
            let b0 = schedule.year_offsets[y];
            let b1 = schedule.year_offsets[y + 1];
            let mut yr_e = 0.0;
            let mut yr_r = 0.0;
            let mut yr_p = 0.0;
            for k in b0..b1 {
                let (be, br, bp) = prefix.block_sums(schedule.starts[k] as usize, schedule.lens[k]);
                yr_e += be;
                yr_r += br;
                yr_p += bp;
            }
            let deg = weights.degrad[y];
            let e_y = yr_e * deg;
            let r_y = yr_r * deg;
            tot_energy.add(e_y);
            tot_rev.add(r_y);
            tot_npv.add(r_y * weights.discount[y]);
            tot_price.add(yr_p);
        }
    }

    let e_sum = tot_energy.total();
    let r_sum = tot_rev.total();
    let npv = tot_npv.total();
    let total_hours = (horizon * hours_per_year) as f64;
    let cf = e_sum / (prefix.capacity_mw * total_hours * prefix.dt_hours);
    let annual_rev = r_sum / (horizon as f64);
    let p_cap = if e_sum > 0.0 { r_sum / e_sum } else { 0.0 };
    let p_base = tot_price.total() / total_hours;
    let vf = if p_base.abs() > 1e-15 {
        p_cap / p_base
    } else {
        0.0
    };
    (cf, annual_rev, npv, p_cap, vf)
}

struct SiteBootstrapDraws {
    cf: Vec<f64>,
    annual_rev: Vec<f64>,
    npv: Vec<f64>,
    capture_price: Vec<f64>,
    value_factor: Vec<f64>,
}

fn finalize_site_risk_in_place(
    site_id: String,
    baseline_metrics: MarketMetrics,
    draws: &mut SiteBootstrapDraws,
) -> Result<SiteRiskResult> {
    let capacity_factor_risk = summarize_risk_quantiles_in_place(&mut draws.cf)?;
    let annual_revenue_risk = summarize_risk_quantiles_in_place(&mut draws.annual_rev)?;
    let horizon_npv_risk = summarize_risk_quantiles_in_place(&mut draws.npv)?;
    let capture_price_risk = summarize_risk_quantiles_in_place(&mut draws.capture_price)?;
    let value_factor_risk = summarize_risk_quantiles_in_place(&mut draws.value_factor)?;
    let p90_to_p50_ratio = if horizon_npv_risk.p50.abs() > 1e-15 {
        horizon_npv_risk.p90 / horizon_npv_risk.p50
    } else {
        0.0
    };
    Ok(SiteRiskResult {
        site_id,
        baseline_metrics,
        capacity_factor_risk,
        annual_revenue_risk,
        horizon_npv_risk,
        capture_price_risk,
        value_factor_risk,
        p90_to_p50_ratio,
    })
}

fn est_blocks_per_year(hours_per_year: usize, method: BootstrapMethod) -> usize {
    match method {
        BootstrapMethod::CircularBlock { block_len_hours }
        | BootstrapMethod::MovingBlock { block_len_hours } => {
            hours_per_year.div_ceil(block_len_hours.max(1))
        }
        BootstrapMethod::StationaryBlock {
            mean_block_len_hours,
        } => ((hours_per_year as f64) / mean_block_len_hours.max(1.0)).ceil() as usize + 8,
        BootstrapMethod::AnnualCalendarBlock => 1,
    }
}

fn run_single_site_draws_serial(
    prefix: &SitePrefixTables,
    config: &BootstrapConfig,
    weights: &YearWeights,
    stream_id: u64,
) -> Result<SiteBootstrapDraws> {
    let b = config.n_replications;
    let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(config.seed, stream_id);
    let mut schedule = BlockSchedule::with_capacity(
        config.horizon_years,
        est_blocks_per_year(config.hours_per_year, config.method),
    );

    let mut cf = Vec::with_capacity(b);
    let mut annual_rev = Vec::with_capacity(b);
    let mut npv = Vec::with_capacity(b);
    let mut capture_price = Vec::with_capacity(b);
    let mut value_factor = Vec::with_capacity(b);

    for _ in 0..b {
        schedule.draw_horizon(
            &mut rng,
            prefix.t_obs,
            config.horizon_years,
            config.hours_per_year,
            config.method,
        )?;
        let (c, ar, n, pc, vf) =
            eval_site_replication(prefix, &schedule, weights, config.hours_per_year);
        cf.push(c);
        annual_rev.push(ar);
        npv.push(n);
        capture_price.push(pc);
        value_factor.push(vf);
    }

    Ok(SiteBootstrapDraws {
        cf,
        annual_rev,
        npv,
        capture_price,
        value_factor,
    })
}

/// Runs the 30-year block bootstrap for a single site, parallelizing replications
/// across `std::thread::scope` when `n_replications >= 128` and multiple threads are available.
pub fn bootstrap_site_risk(
    site: &SiteHourlySeries,
    config: &BootstrapConfig,
    stream_id: u64,
) -> Result<SiteRiskResult> {
    let baseline_metrics = compute_market_metrics(
        &site.generation_mw,
        &site.price_usd_mwh,
        site.capacity_mw,
        site.dt_hours,
    )?;
    validate_bootstrap_config(config, site.generation_mw.len())?;
    let prefix = SitePrefixTables::build_slices(
        &site.generation_mw,
        &site.price_usd_mwh,
        site.capacity_mw,
        site.dt_hours,
    )?;
    let weights = YearWeights::new(config);
    let b = config.n_replications;
    let n_threads = if b >= 128 {
        resolve_num_threads(config.num_threads, b)
    } else {
        1
    };

    let mut draws = if n_threads == 1 {
        let seed_base = config.seed ^ stream_id.wrapping_mul(0x517C_C1B7_2722_0A95);
        let mut schedule = BlockSchedule::with_capacity(
            config.horizon_years,
            est_blocks_per_year(config.hours_per_year, config.method),
        );
        let mut cf = Vec::with_capacity(b);
        let mut annual_rev = Vec::with_capacity(b);
        let mut npv = Vec::with_capacity(b);
        let mut capture_price = Vec::with_capacity(b);
        let mut value_factor = Vec::with_capacity(b);
        for rep in 0..b {
            let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(seed_base, rep as u64);
            schedule.draw_horizon(
                &mut rng,
                prefix.t_obs,
                config.horizon_years,
                config.hours_per_year,
                config.method,
            )?;
            let (c, ar, n, pc, vf) =
                eval_site_replication(&prefix, &schedule, &weights, config.hours_per_year);
            cf.push(c);
            annual_rev.push(ar);
            npv.push(n);
            capture_price.push(pc);
            value_factor.push(vf);
        }
        SiteBootstrapDraws {
            cf,
            annual_rev,
            npv,
            capture_price,
            value_factor,
        }
    } else {
        let seed_base = config.seed ^ stream_id.wrapping_mul(0x517C_C1B7_2722_0A95);
        let chunk_size = b.div_ceil(n_threads);
        let chunks: Result<Vec<SiteBootstrapDraws>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            let prefix_ref = &prefix;
            let weights_ref = &weights;
            for t in 0..n_threads {
                let start_b = t * chunk_size;
                if start_b >= b {
                    break;
                }
                let end_b = (start_b + chunk_size).min(b);
                handles.push(scope.spawn(move || -> Result<SiteBootstrapDraws> {
                    let local_b = end_b - start_b;
                    let mut schedule = BlockSchedule::with_capacity(
                        config.horizon_years,
                        est_blocks_per_year(config.hours_per_year, config.method),
                    );
                    let mut cf = Vec::with_capacity(local_b);
                    let mut annual_rev = Vec::with_capacity(local_b);
                    let mut npv = Vec::with_capacity(local_b);
                    let mut capture_price = Vec::with_capacity(local_b);
                    let mut value_factor = Vec::with_capacity(local_b);
                    for rep in start_b..end_b {
                        let mut rng =
                            Xoshiro256PlusPlus::from_seed_and_stream(seed_base, rep as u64);
                        schedule.draw_horizon(
                            &mut rng,
                            prefix_ref.t_obs,
                            config.horizon_years,
                            config.hours_per_year,
                            config.method,
                        )?;
                        let (c, ar, n, pc, vf) = eval_site_replication(
                            prefix_ref,
                            &schedule,
                            weights_ref,
                            config.hours_per_year,
                        );
                        cf.push(c);
                        annual_rev.push(ar);
                        npv.push(n);
                        capture_price.push(pc);
                        value_factor.push(vf);
                    }
                    Ok(SiteBootstrapDraws {
                        cf,
                        annual_rev,
                        npv,
                        capture_price,
                        value_factor,
                    })
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                let res = h.join().map_err(|_| {
                    WindsolarError::IoError("bootstrap worker thread panicked".to_string())
                })??;
                out.push(res);
            }
            Ok(out)
        });
        let mut cf = Vec::with_capacity(b);
        let mut annual_rev = Vec::with_capacity(b);
        let mut npv = Vec::with_capacity(b);
        let mut capture_price = Vec::with_capacity(b);
        let mut value_factor = Vec::with_capacity(b);
        for chunk in chunks? {
            cf.extend_from_slice(&chunk.cf);
            annual_rev.extend_from_slice(&chunk.annual_rev);
            npv.extend_from_slice(&chunk.npv);
            capture_price.extend_from_slice(&chunk.capture_price);
            value_factor.extend_from_slice(&chunk.value_factor);
        }
        SiteBootstrapDraws {
            cf,
            annual_rev,
            npv,
            capture_price,
            value_factor,
        }
    };

    finalize_site_risk_in_place(site.site_id.clone(), baseline_metrics, &mut draws)
}

/// Resolves the number of OS worker threads to spawn via `std::thread::scope`.
pub(crate) fn resolve_num_threads(override_threads: Option<usize>, work_items: usize) -> usize {
    let hw = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    override_threads.unwrap_or(hw).max(1).min(work_items.max(1))
}

/// Zero-copy borrowed descriptor of a site's hourly generation and price arrays.
pub(crate) struct SiteSeriesRef<'a> {
    pub site_id: &'a str,
    pub capacity_mw: f64,
    pub generation_mw: &'a [f64],
    pub price_usd_mwh: &'a [f64],
    pub dt_hours: f64,
}

/// Fuses Hirth (2013) market-metric computation and minimal-wrap circular prefix-sum
/// construction into a single pass over `(generation_mw, price_usd_mwh)` using reusable `pref_out`.
fn compute_metrics_and_prefix_into(
    generation_mw: &[f64],
    price_usd_mwh: &[f64],
    capacity_mw: f64,
    dt_hours: f64,
    max_wrap: usize,
    pref_out: &mut Vec<[f64; 3]>,
) -> Result<MarketMetrics> {
    let t_obs = generation_mw.len();
    if t_obs == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "economics::compute_market_metrics",
        });
    }
    if price_usd_mwh.len() != t_obs {
        return Err(WindsolarError::DimensionMismatch {
            expected: t_obs,
            actual: price_usd_mwh.len(),
            context: "economics::compute_market_metrics",
        });
    }
    check_positive("capacity_mw", capacity_mw)?;
    check_positive("dt_hours", dt_hours)?;

    let wrap = max_wrap.min(t_obs);
    let target_len = t_obs + wrap + 1;
    pref_out.clear();
    pref_out.reserve(target_len);
    pref_out.push([0.0, 0.0, 0.0]);

    let mut sum_energy = KahanSum::new();
    let mut sum_rev = KahanSum::new();
    let mut sum_price = KahanSum::new();
    let mut sum_curt_delta = KahanSum::new();
    let mut neg_hours = 0_usize;
    let mut bv = BivariateWelford::new();

    for (idx, (&g, &p)) in generation_mw.iter().zip(price_usd_mwh.iter()).enumerate() {
        if !g.is_finite() {
            return Err(WindsolarError::NonFiniteValue {
                field: "generation_mw",
                index: Some(idx),
            });
        }
        if !p.is_finite() {
            return Err(WindsolarError::NonFiniteValue {
                field: "price_usd_mwh",
                index: Some(idx),
            });
        }
        if g < 0.0 {
            return Err(WindsolarError::InvalidInput {
                field: "generation_mw",
                reason: format!("negative generation {g} at index {idx}"),
            });
        }
        let e = g * dt_hours;
        sum_energy.add(e);
        sum_rev.add(e * p);
        sum_price.add(p);
        if p < 0.0 {
            neg_hours += 1;
            sum_curt_delta.add(e * (-p));
        }
        bv.push(g, p);
        pref_out.push([sum_energy.total(), sum_rev.total(), sum_price.total()]);
    }

    let total_generation_mwh = sum_energy.total();
    if total_generation_mwh <= 0.0 {
        return Err(WindsolarError::InvalidInput {
            field: "generation_mw",
            reason: "total generation is zero; capture price is undefined".to_string(),
        });
    }
    let total_revenue_usd = sum_rev.total();
    let total_price = sum_price.total();

    // Continue prefix sums only for the required wrap window (e.g., 168 h instead of 8,760 h).
    if wrap > 0 {
        let mut acc_e = sum_energy;
        let mut acc_r = sum_rev;
        let mut acc_p = sum_price;
        for (&g, &p) in generation_mw[..wrap]
            .iter()
            .zip(price_usd_mwh[..wrap].iter())
        {
            let e = g * dt_hours;
            acc_e.add(e);
            acc_r.add(e * p);
            acc_p.add(p);
            pref_out.push([acc_e.total(), acc_r.total(), acc_p.total()]);
        }
    }

    let capacity_factor = total_generation_mwh / (capacity_mw * (t_obs as f64) * dt_hours);
    let baseload_price_usd_mwh = total_price / (t_obs as f64);
    let capture_price_usd_mwh = total_revenue_usd / total_generation_mwh;
    let value_factor = if baseload_price_usd_mwh.abs() <= 1e-15 {
        None
    } else {
        Some(capture_price_usd_mwh / baseload_price_usd_mwh)
    };
    let profile_cost_usd_mwh = baseload_price_usd_mwh - capture_price_usd_mwh;
    let gen_price_correlation = bv.correlation();

    Ok(MarketMetrics {
        n_hours: t_obs,
        total_generation_mwh,
        total_revenue_usd,
        capacity_factor,
        baseload_price_usd_mwh,
        capture_price_usd_mwh,
        value_factor,
        profile_cost_usd_mwh,
        gen_price_correlation,
        negative_price_hours: neg_hours,
        curtailed_revenue_delta_usd: sum_curt_delta.total(),
    })
}

/// Builds a precomputed single-load block-sum delta table `delta[s] = pref[s + block_len] - pref[s]`
/// for `s in 0..count`, halving random memory loads inside the bootstrap inner loop.
#[inline]
fn build_block_delta_table(
    pref: &[[f64; 3]],
    block_len: usize,
    count: usize,
    out: &mut Vec<[f64; 3]>,
) {
    out.clear();
    out.reserve(count);
    for s in 0..count {
        let ps = pref[s];
        let pe = pref[s + block_len];
        out.push([pe[0] - ps[0], pe[1] - ps[1], pe[2] - ps[2]]);
    }
}

/// Reusable per-worker L2-resident scratch workspace for zero-allocation site-parallel bootstrapping.
struct BootstrapSiteWorkspace {
    pref: Vec<[f64; 3]>,
    block_delta: Vec<[f64; 3]>,
    draws_cf: Vec<f64>,
    draws_ar: Vec<f64>,
    draws_npv: Vec<f64>,
    draws_pc: Vec<f64>,
    draws_vf: Vec<f64>,
}

impl BootstrapSiteWorkspace {
    fn new(b: usize) -> Self {
        Self {
            pref: Vec::new(),
            block_delta: Vec::new(),
            draws_cf: Vec::with_capacity(b),
            draws_ar: Vec::with_capacity(b),
            draws_npv: Vec::with_capacity(b),
            draws_pc: Vec::with_capacity(b),
            draws_vf: Vec::with_capacity(b),
        }
    }

    fn clear_draws(&mut self) {
        self.draws_cf.clear();
        self.draws_ar.clear();
        self.draws_npv.clear();
        self.draws_pc.clear();
        self.draws_vf.clear();
    }
}

/// Evaluates all `b` replications of a fixed-block-length schedule (CircularBlock or MovingBlock)
/// for one site using a single-load L2-resident `block_delta` table and 4x-unrolled accumulators.
#[allow(clippy::too_many_arguments)]
fn eval_site_fixed_block_all_reps(
    starts: &[u32],
    n_reps: usize,
    horizon: usize,
    blocks_per_year: usize,
    full_blocks: usize,
    rem_len: usize,
    weights: &YearWeights,
    capacity_mw: f64,
    dt_hours: f64,
    hours_per_year: usize,
    ws: &mut BootstrapSiteWorkspace,
) {
    ws.clear_draws();
    let pref = &ws.pref;
    let block_delta = &ws.block_delta;
    let total_hours = (horizon * hours_per_year) as f64;
    let inv_cap_hours = 1.0 / (capacity_mw * total_hours * dt_hours);
    let inv_horizon = 1.0 / (horizon as f64);
    let inv_total_hours = 1.0 / total_hours;

    for rep in 0..n_reps {
        let rep_base = rep * horizon * blocks_per_year;
        let mut tot_energy = KahanSum::new();
        let mut tot_rev = KahanSum::new();
        let mut tot_npv = KahanSum::new();
        let mut tot_price = KahanSum::new();

        for y in 0..horizon {
            let y_base = rep_base + y * blocks_per_year;
            let mut e0 = 0.0_f64;
            let mut e1 = 0.0_f64;
            let mut e2 = 0.0_f64;
            let mut e3 = 0.0_f64;
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            let mut r2 = 0.0_f64;
            let mut r3 = 0.0_f64;
            let mut p0 = 0.0_f64;
            let mut p1 = 0.0_f64;
            let mut p2 = 0.0_f64;
            let mut p3 = 0.0_f64;

            let mut k = 0;
            while k + 4 <= full_blocks {
                let d0 = block_delta[starts[y_base + k] as usize];
                let d1 = block_delta[starts[y_base + k + 1] as usize];
                let d2 = block_delta[starts[y_base + k + 2] as usize];
                let d3 = block_delta[starts[y_base + k + 3] as usize];

                e0 += d0[0];
                e1 += d1[0];
                e2 += d2[0];
                e3 += d3[0];

                r0 += d0[1];
                r1 += d1[1];
                r2 += d2[1];
                r3 += d3[1];

                p0 += d0[2];
                p1 += d1[2];
                p2 += d2[2];
                p3 += d3[2];
                k += 4;
            }
            let mut e_tail = 0.0_f64;
            let mut r_tail = 0.0_f64;
            let mut p_tail = 0.0_f64;
            while k < full_blocks {
                let d = block_delta[starts[y_base + k] as usize];
                e_tail += d[0];
                r_tail += d[1];
                p_tail += d[2];
                k += 1;
            }
            if rem_len > 0 {
                let s_rem = starts[y_base + full_blocks] as usize;
                let ps = pref[s_rem];
                let pe = pref[s_rem + rem_len];
                e_tail += pe[0] - ps[0];
                r_tail += pe[1] - ps[1];
                p_tail += pe[2] - ps[2];
            }

            let yr_e = ((e0 + e1) + (e2 + e3)) + e_tail;
            let yr_r = ((r0 + r1) + (r2 + r3)) + r_tail;
            let yr_p = ((p0 + p1) + (p2 + p3)) + p_tail;

            let deg = weights.degrad[y];
            let e_y = yr_e * deg;
            let r_y = yr_r * deg;
            tot_energy.add(e_y);
            tot_rev.add(r_y);
            tot_npv.add(r_y * weights.discount[y]);
            tot_price.add(yr_p);
        }

        let e_sum = tot_energy.total();
        let r_sum = tot_rev.total();
        let npv = tot_npv.total();
        let cf = e_sum * inv_cap_hours;
        let annual_rev = r_sum * inv_horizon;
        let p_cap = if e_sum > 0.0 { r_sum / e_sum } else { 0.0 };
        let p_base = tot_price.total() * inv_total_hours;
        let vf = if p_base.abs() > 1e-15 {
            p_cap / p_base
        } else {
            0.0
        };
        ws.draws_cf.push(cf);
        ws.draws_ar.push(annual_rev);
        ws.draws_npv.push(npv);
        ws.draws_pc.push(p_cap);
        ws.draws_vf.push(vf);
    }
}

/// Evaluates `SiteRiskResult` from a `BootstrapSiteWorkspace`, keeping `draws_ar` and `draws_npv`
/// intact by copying them out before sorting in-place (zero allocation of extra `cf`/`pc`/`vf` vecs).
fn finalize_workspace_site_risk(
    site_id: String,
    baseline_metrics: MarketMetrics,
    ws: &mut BootstrapSiteWorkspace,
) -> Result<(SiteRiskResult, Vec<f64>, Vec<f64>)> {
    let ar_unsorted = ws.draws_ar.clone();
    let npv_unsorted = ws.draws_npv.clone();
    let capacity_factor_risk = summarize_risk_quantiles_in_place(&mut ws.draws_cf)?;
    let annual_revenue_risk = summarize_risk_quantiles_in_place(&mut ws.draws_ar)?;
    let horizon_npv_risk = summarize_risk_quantiles_in_place(&mut ws.draws_npv)?;
    let capture_price_risk = summarize_risk_quantiles_in_place(&mut ws.draws_pc)?;
    let value_factor_risk = summarize_risk_quantiles_in_place(&mut ws.draws_vf)?;
    let p90_to_p50_ratio = if horizon_npv_risk.p50.abs() > 1e-15 {
        horizon_npv_risk.p90 / horizon_npv_risk.p50
    } else {
        0.0
    };
    let sr = SiteRiskResult {
        site_id,
        baseline_metrics,
        capacity_factor_risk,
        annual_revenue_risk,
        horizon_npv_risk,
        capture_price_risk,
        value_factor_risk,
        p90_to_p50_ratio,
    };
    Ok((sr, npv_unsorted, ar_unsorted))
}

/// Runs the 30-year block bootstrap in parallel across $S$ sites via `std::thread::scope`
/// with zero-copy borrowed slices, fused single-pass metrics+prefix construction,
/// L2-resident per-worker `BlockDelta` workspaces, and bitwise determinism across thread counts.
pub(crate) fn bootstrap_portfolio_risk_borrowed(
    sites: &[SiteSeriesRef<'_>],
    config: &BootstrapConfig,
) -> Result<PortfolioRiskResult> {
    if sites.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "economics::bootstrap_portfolio_risk",
        });
    }

    let n_sites = sites.len();
    let t_obs_0 = sites[0].generation_mw.len();
    if t_obs_0 == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "economics::bootstrap_portfolio_risk",
        });
    }
    if config.synchronize_sites {
        for site in sites.iter().skip(1) {
            if site.generation_mw.len() != t_obs_0 {
                return Err(WindsolarError::DimensionMismatch {
                    expected: t_obs_0,
                    actual: site.generation_mw.len(),
                    context: "economics::bootstrap_portfolio_risk (synchronized site length)",
                });
            }
        }
        validate_bootstrap_config(config, t_obs_0)?;
    }

    let weights = YearWeights::new(config);
    let b = config.n_replications;

    // Fast cache-resident site-parallel path for synchronized fixed-block bootstraps
    // (CircularBlock, MovingBlock): shares one compact schedule table in L3 cache and keeps
    // each worker's prefix + BlockDelta table (~420 KiB) 100% L2-resident across all B reps!
    if config.synchronize_sites {
        let fixed_block_opt = match config.method {
            BootstrapMethod::CircularBlock { block_len_hours } => Some((block_len_hours, true)),
            BootstrapMethod::MovingBlock { block_len_hours } => Some((block_len_hours, false)),
            BootstrapMethod::AnnualCalendarBlock => Some((config.hours_per_year, false)),
            BootstrapMethod::StationaryBlock { .. } => None,
        };

        if let Some((block_len, is_circular)) = fixed_block_opt {
            let full_blocks = config.hours_per_year / block_len;
            let rem_len = config.hours_per_year % block_len;
            let blocks_per_year = full_blocks + usize::from(rem_len > 0);
            let total_starts = b
                .saturating_mul(config.horizon_years)
                .saturating_mul(blocks_per_year);

            // Guard against pathological huge schedule tables; otherwise precompute once in L3.
            if total_starts <= 16_000_000 {
                let bound = if is_circular {
                    t_obs_0
                } else {
                    t_obs_0 - block_len + 1
                };
                let max_wrap = if is_circular { block_len } else { 0 };
                let is_annual = matches!(config.method, BootstrapMethod::AnnualCalendarBlock);
                let n_cal_years = t_obs_0 / config.hours_per_year;

                let mut starts = Vec::with_capacity(total_starts);
                for rep in 0..b {
                    let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(config.seed, rep as u64);
                    for _ in 0..config.horizon_years {
                        for _ in 0..blocks_per_year {
                            let s = if is_annual {
                                rng.next_usize_bounded(n_cal_years)? * config.hours_per_year
                            } else {
                                rng.next_usize_bounded(bound)?
                            };
                            starts.push(s as u32);
                        }
                    }
                }
                let starts_ref = &starts;
                let weights_ref = &weights;

                struct SiteChunkEntry {
                    risk: SiteRiskResult,
                    npv: Vec<f64>,
                    ar: Vec<f64>,
                }

                let n_threads = resolve_num_threads(config.num_threads, n_sites);
                let chunk_size = n_sites.div_ceil(n_threads);
                let site_chunks: Result<Vec<Vec<SiteChunkEntry>>> = thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for t in 0..n_threads {
                        let start_s = t * chunk_size;
                        if start_s >= n_sites {
                            break;
                        }
                        let end_s = (start_s + chunk_size).min(n_sites);
                        let sites_sub = &sites[start_s..end_s];
                        handles.push(scope.spawn(move || -> Result<Vec<SiteChunkEntry>> {
                            let mut ws = BootstrapSiteWorkspace::new(b);
                            let mut out = Vec::with_capacity(end_s - start_s);
                            for site in sites_sub {
                                let bm = compute_metrics_and_prefix_into(
                                    site.generation_mw,
                                    site.price_usd_mwh,
                                    site.capacity_mw,
                                    site.dt_hours,
                                    max_wrap,
                                    &mut ws.pref,
                                )?;
                                let delta_count = if is_circular {
                                    t_obs_0
                                } else {
                                    t_obs_0 - block_len + 1
                                };
                                build_block_delta_table(
                                    &ws.pref,
                                    block_len,
                                    delta_count,
                                    &mut ws.block_delta,
                                );
                                eval_site_fixed_block_all_reps(
                                    starts_ref,
                                    b,
                                    config.horizon_years,
                                    blocks_per_year,
                                    full_blocks,
                                    rem_len,
                                    weights_ref,
                                    site.capacity_mw,
                                    site.dt_hours,
                                    config.hours_per_year,
                                    &mut ws,
                                );
                                let (sr, npv_v, ar_v) = finalize_workspace_site_risk(
                                    site.site_id.to_string(),
                                    bm,
                                    &mut ws,
                                )?;
                                out.push(SiteChunkEntry {
                                    risk: sr,
                                    npv: npv_v,
                                    ar: ar_v,
                                });
                            }
                            Ok(out)
                        }));
                    }
                    let mut collected = Vec::with_capacity(handles.len());
                    for h in handles {
                        let res = h.join().map_err(|_| {
                            WindsolarError::IoError(
                                "bootstrap site worker thread panicked".to_string(),
                            )
                        })??;
                        collected.push(res);
                    }
                    Ok(collected)
                });

                // Accumulate portfolio NPV and annual revenue in exact site order 0..n_sites
                // for bitwise determinism across any thread count.
                let mut port_npv_acc = vec![KahanSum::new(); b];
                let mut port_ar_acc = vec![KahanSum::new(); b];
                let mut site_results = Vec::with_capacity(n_sites);
                let mut sum_standalone_p90 = KahanSum::new();

                for chunk in site_chunks? {
                    for entry in chunk {
                        for rep in 0..b {
                            port_npv_acc[rep].add(entry.npv[rep]);
                            port_ar_acc[rep].add(entry.ar[rep]);
                        }
                        sum_standalone_p90.add(entry.risk.horizon_npv_risk.p90);
                        site_results.push(entry.risk);
                    }
                }

                let mut all_port_npv: Vec<f64> = port_npv_acc.iter().map(KahanSum::total).collect();
                let mut all_port_ar: Vec<f64> = port_ar_acc.iter().map(KahanSum::total).collect();
                let portfolio_npv_risk = summarize_risk_quantiles_in_place(&mut all_port_npv)?;
                let portfolio_annual_revenue_risk =
                    summarize_risk_quantiles_in_place(&mut all_port_ar)?;
                let sum_standalone_p90_npv_usd = sum_standalone_p90.total();
                let diversification_benefit_p90_usd =
                    portfolio_npv_risk.p90 - sum_standalone_p90_npv_usd;
                let portfolio_p90_to_p50_ratio = if portfolio_npv_risk.p50.abs() > 1e-15 {
                    portfolio_npv_risk.p90 / portfolio_npv_risk.p50
                } else {
                    0.0
                };

                return Ok(PortfolioRiskResult {
                    site_results,
                    portfolio_npv_risk,
                    portfolio_annual_revenue_risk,
                    sum_standalone_p90_npv_usd,
                    diversification_benefit_p90_usd,
                    portfolio_p90_to_p50_ratio,
                });
            }
        }
    }

    // General path (StationaryBlock, very large fixed-block schedule tables, or unsynchronized sites).
    let prep_threads = if n_sites >= 4 {
        resolve_num_threads(config.num_threads, n_sites)
    } else {
        1
    };
    let (baselines, prefixes): (Vec<MarketMetrics>, Vec<SitePrefixTables>) = if prep_threads == 1 {
        let mut baselines = Vec::with_capacity(n_sites);
        let mut prefixes = Vec::with_capacity(n_sites);
        for site in sites {
            let bm = compute_market_metrics(
                site.generation_mw,
                site.price_usd_mwh,
                site.capacity_mw,
                site.dt_hours,
            )?;
            validate_bootstrap_config(config, site.generation_mw.len())?;
            let pf = SitePrefixTables::build_slices(
                site.generation_mw,
                site.price_usd_mwh,
                site.capacity_mw,
                site.dt_hours,
            )?;
            baselines.push(bm);
            prefixes.push(pf);
        }
        (baselines, prefixes)
    } else {
        let chunk_size = n_sites.div_ceil(prep_threads);
        let prep_chunks: Result<Vec<Vec<(MarketMetrics, SitePrefixTables)>>> =
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(prep_threads);
                for t in 0..prep_threads {
                    let start_s = t * chunk_size;
                    if start_s >= n_sites {
                        break;
                    }
                    let end_s = (start_s + chunk_size).min(n_sites);
                    let slice = &sites[start_s..end_s];
                    handles.push(scope.spawn(
                        move || -> Result<Vec<(MarketMetrics, SitePrefixTables)>> {
                            let mut out = Vec::with_capacity(end_s - start_s);
                            for site in slice {
                                let bm = compute_market_metrics(
                                    site.generation_mw,
                                    site.price_usd_mwh,
                                    site.capacity_mw,
                                    site.dt_hours,
                                )?;
                                validate_bootstrap_config(config, site.generation_mw.len())?;
                                let pf = SitePrefixTables::build_slices(
                                    site.generation_mw,
                                    site.price_usd_mwh,
                                    site.capacity_mw,
                                    site.dt_hours,
                                )?;
                                out.push((bm, pf));
                            }
                            Ok(out)
                        },
                    ));
                }
                let mut collected = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| {
                        WindsolarError::IoError("bootstrap prep worker thread panicked".to_string())
                    })??;
                    collected.push(res);
                }
                Ok(collected)
            });
        let mut baselines = Vec::with_capacity(n_sites);
        let mut prefixes = Vec::with_capacity(n_sites);
        for chunk in prep_chunks? {
            for (bm, pf) in chunk {
                baselines.push(bm);
                prefixes.push(pf);
            }
        }
        (baselines, prefixes)
    };

    if config.synchronize_sites {
        // Partition replications across worker threads; tile each worker's replications in
        // batches of TILE_B = 32 so every site's interleaved prefix table stays hot in L2 cache!
        const TILE_B: usize = 32;
        let n_threads = resolve_num_threads(config.num_threads, b);
        let chunk_size = b.div_ceil(n_threads);
        let est_blk = est_blocks_per_year(config.hours_per_year, config.method);

        struct SyncChunkOut {
            local_b: usize,
            // Flat row-major [s * local_b + local_idx] buffers (zero Vec<Vec<f64>>)
            site_cf: Vec<f64>,
            site_ar: Vec<f64>,
            site_npv: Vec<f64>,
            site_pc: Vec<f64>,
            site_vf: Vec<f64>,
            port_npv: Vec<f64>,
            port_ar: Vec<f64>,
        }

        let chunk_results: Result<Vec<SyncChunkOut>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start_b = t * chunk_size;
                if start_b >= b {
                    break;
                }
                let end_b = (start_b + chunk_size).min(b);
                let prefixes_ref = &prefixes;
                let weights_ref = &weights;

                handles.push(scope.spawn(move || -> Result<SyncChunkOut> {
                    let local_b = end_b - start_b;
                    let total_cells = n_sites * local_b;
                    let mut site_cf = vec![0.0_f64; total_cells];
                    let mut site_ar = vec![0.0_f64; total_cells];
                    let mut site_npv = vec![0.0_f64; total_cells];
                    let mut site_pc = vec![0.0_f64; total_cells];
                    let mut site_vf = vec![0.0_f64; total_cells];
                    let mut port_npv = vec![0.0_f64; local_b];
                    let mut port_ar = vec![0.0_f64; local_b];

                    let tile_cap = TILE_B.min(local_b);
                    let mut tile_schedules: Vec<BlockSchedule> = (0..tile_cap)
                        .map(|_| BlockSchedule::with_capacity(config.horizon_years, est_blk))
                        .collect();
                    let mut tile_port_npv = vec![KahanSum::new(); tile_cap];
                    let mut tile_port_ar = vec![KahanSum::new(); tile_cap];

                    let mut tile_start = 0;
                    while tile_start < local_b {
                        let tile_len = (local_b - tile_start).min(TILE_B);
                        for r in 0..tile_len {
                            let rep_id = (start_b + tile_start + r) as u64;
                            let mut rng =
                                Xoshiro256PlusPlus::from_seed_and_stream(config.seed, rep_id);
                            tile_schedules[r].draw_horizon(
                                &mut rng,
                                t_obs_0,
                                config.horizon_years,
                                config.hours_per_year,
                                config.method,
                            )?;
                            tile_port_npv[r] = KahanSum::new();
                            tile_port_ar[r] = KahanSum::new();
                        }

                        // Site-outer, tile-inner: keeps prefixes_ref[s] resident in L2 cache across tile_len reps
                        for (s, pf) in prefixes_ref.iter().enumerate() {
                            let row_base = s * local_b + tile_start;
                            for r in 0..tile_len {
                                let (c, ar, npv, pc, vf) = eval_site_replication(
                                    pf,
                                    &tile_schedules[r],
                                    weights_ref,
                                    config.hours_per_year,
                                );
                                let dst = row_base + r;
                                site_cf[dst] = c;
                                site_ar[dst] = ar;
                                site_npv[dst] = npv;
                                site_pc[dst] = pc;
                                site_vf[dst] = vf;
                                tile_port_npv[r].add(npv);
                                tile_port_ar[r].add(ar);
                            }
                        }

                        for r in 0..tile_len {
                            port_npv[tile_start + r] = tile_port_npv[r].total();
                            port_ar[tile_start + r] = tile_port_ar[r].total();
                        }
                        tile_start += tile_len;
                    }

                    Ok(SyncChunkOut {
                        local_b,
                        site_cf,
                        site_ar,
                        site_npv,
                        site_pc,
                        site_vf,
                        port_npv,
                        port_ar,
                    })
                }));
            }

            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                let res = h.join().map_err(|_| {
                    WindsolarError::IoError("bootstrap worker thread panicked".to_string())
                })??;
                collected.push(res);
            }
            Ok(collected)
        });
        let chunks = chunk_results?;

        let mut all_port_npv = Vec::with_capacity(b);
        let mut all_port_ar = Vec::with_capacity(b);
        let mut site_draws: Vec<SiteBootstrapDraws> = (0..n_sites)
            .map(|_| SiteBootstrapDraws {
                cf: Vec::with_capacity(b),
                annual_rev: Vec::with_capacity(b),
                npv: Vec::with_capacity(b),
                capture_price: Vec::with_capacity(b),
                value_factor: Vec::with_capacity(b),
            })
            .collect();

        for chunk in chunks {
            all_port_npv.extend_from_slice(&chunk.port_npv);
            all_port_ar.extend_from_slice(&chunk.port_ar);
            let lb = chunk.local_b;
            for (s, sd) in site_draws.iter_mut().enumerate() {
                let lo = s * lb;
                let hi = lo + lb;
                sd.cf.extend_from_slice(&chunk.site_cf[lo..hi]);
                sd.annual_rev.extend_from_slice(&chunk.site_ar[lo..hi]);
                sd.npv.extend_from_slice(&chunk.site_npv[lo..hi]);
                sd.capture_price.extend_from_slice(&chunk.site_pc[lo..hi]);
                sd.value_factor.extend_from_slice(&chunk.site_vf[lo..hi]);
            }
        }

        // Parallel in-place quantile summarization across sites
        let fin_threads = if n_sites >= 4 {
            resolve_num_threads(config.num_threads, n_sites)
        } else {
            1
        };
        let site_results: Vec<SiteRiskResult> = if fin_threads == 1 {
            let mut out = Vec::with_capacity(n_sites);
            for (s, sd) in site_draws.iter_mut().enumerate() {
                out.push(finalize_site_risk_in_place(
                    sites[s].site_id.to_string(),
                    baselines[s],
                    sd,
                )?);
            }
            out
        } else {
            let fin_chunk = n_sites.div_ceil(fin_threads);
            let chunks_res: Result<Vec<Vec<SiteRiskResult>>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(fin_threads);
                let mut base_idx = 0;
                for draws_slice in site_draws.chunks_mut(fin_chunk) {
                    let start_s = base_idx;
                    let len_s = draws_slice.len();
                    base_idx += len_s;
                    let sites_sub = &sites[start_s..start_s + len_s];
                    let base_sub = &baselines[start_s..start_s + len_s];
                    handles.push(scope.spawn(move || -> Result<Vec<SiteRiskResult>> {
                        let mut out = Vec::with_capacity(len_s);
                        for i in 0..len_s {
                            out.push(finalize_site_risk_in_place(
                                sites_sub[i].site_id.to_string(),
                                base_sub[i],
                                &mut draws_slice[i],
                            )?);
                        }
                        Ok(out)
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| {
                        WindsolarError::IoError("bootstrap finalize worker panicked".to_string())
                    })??;
                    out.push(res);
                }
                Ok(out)
            });
            let mut merged = Vec::with_capacity(n_sites);
            for chunk in chunks_res? {
                merged.extend(chunk);
            }
            merged
        };

        let mut sum_standalone_p90 = KahanSum::new();
        for sr in &site_results {
            sum_standalone_p90.add(sr.horizon_npv_risk.p90);
        }

        let portfolio_npv_risk = summarize_risk_quantiles_in_place(&mut all_port_npv)?;
        let portfolio_annual_revenue_risk = summarize_risk_quantiles_in_place(&mut all_port_ar)?;
        let sum_standalone_p90_npv_usd = sum_standalone_p90.total();
        let diversification_benefit_p90_usd = portfolio_npv_risk.p90 - sum_standalone_p90_npv_usd;
        let portfolio_p90_to_p50_ratio = if portfolio_npv_risk.p50.abs() > 1e-15 {
            portfolio_npv_risk.p90 / portfolio_npv_risk.p50
        } else {
            0.0
        };

        Ok(PortfolioRiskResult {
            site_results,
            portfolio_npv_risk,
            portfolio_annual_revenue_risk,
            sum_standalone_p90_npv_usd,
            diversification_benefit_p90_usd,
            portfolio_p90_to_p50_ratio,
        })
    } else {
        // Independent site streams: parallelize directly across sites via std::thread::scope.
        let n_threads = resolve_num_threads(config.num_threads, n_sites);
        let chunk_size = n_sites.div_ceil(n_threads);

        let site_draw_chunks: Result<Vec<Vec<(usize, SiteBootstrapDraws)>>> =
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let start_s = t * chunk_size;
                    if start_s >= n_sites {
                        break;
                    }
                    let end_s = (start_s + chunk_size).min(n_sites);
                    let prefixes_ref = &prefixes;
                    let weights_ref = &weights;

                    handles.push(scope.spawn(
                        move || -> Result<Vec<(usize, SiteBootstrapDraws)>> {
                            let mut out = Vec::with_capacity(end_s - start_s);
                            for (s, pf) in prefixes_ref.iter().enumerate().take(end_s).skip(start_s)
                            {
                                let d = run_single_site_draws_serial(
                                    pf,
                                    config,
                                    weights_ref,
                                    s as u64,
                                )?;
                                out.push((s, d));
                            }
                            Ok(out)
                        },
                    ));
                }

                let mut collected = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| {
                        WindsolarError::IoError("bootstrap worker thread panicked".to_string())
                    })??;
                    collected.push(res);
                }
                Ok(collected)
            });

        let mut draws_by_site: Vec<Option<SiteBootstrapDraws>> =
            (0..n_sites).map(|_| None).collect();
        for chunk in site_draw_chunks? {
            for (s, d) in chunk {
                draws_by_site[s] = Some(d);
            }
        }

        let mut port_npv_acc = vec![KahanSum::new(); b];
        let mut port_ar_acc = vec![KahanSum::new(); b];
        let mut site_results = Vec::with_capacity(n_sites);
        let mut sum_standalone_p90 = KahanSum::new();

        for (s, slot) in draws_by_site.into_iter().enumerate() {
            let mut draws = slot.ok_or_else(|| {
                WindsolarError::IoError("missing site bootstrap draws".to_string())
            })?;
            for rep in 0..b {
                port_npv_acc[rep].add(draws.npv[rep]);
                port_ar_acc[rep].add(draws.annual_rev[rep]);
            }
            let sr = finalize_site_risk_in_place(
                sites[s].site_id.to_string(),
                baselines[s],
                &mut draws,
            )?;
            sum_standalone_p90.add(sr.horizon_npv_risk.p90);
            site_results.push(sr);
        }

        let mut all_port_npv: Vec<f64> = port_npv_acc.iter().map(KahanSum::total).collect();
        let mut all_port_ar: Vec<f64> = port_ar_acc.iter().map(KahanSum::total).collect();
        let portfolio_npv_risk = summarize_risk_quantiles_in_place(&mut all_port_npv)?;
        let portfolio_annual_revenue_risk = summarize_risk_quantiles_in_place(&mut all_port_ar)?;
        let sum_standalone_p90_npv_usd = sum_standalone_p90.total();
        let diversification_benefit_p90_usd = portfolio_npv_risk.p90 - sum_standalone_p90_npv_usd;
        let portfolio_p90_to_p50_ratio = if portfolio_npv_risk.p50.abs() > 1e-15 {
            portfolio_npv_risk.p90 / portfolio_npv_risk.p50
        } else {
            0.0
        };

        Ok(PortfolioRiskResult {
            site_results,
            portfolio_npv_risk,
            portfolio_annual_revenue_risk,
            sum_standalone_p90_npv_usd,
            diversification_benefit_p90_usd,
            portfolio_p90_to_p50_ratio,
        })
    }
}

/// Runs the 30-year block bootstrap in parallel across $S$ sites via `std::thread::scope`.
pub fn bootstrap_portfolio_risk(
    sites: &[SiteHourlySeries],
    config: &BootstrapConfig,
) -> Result<PortfolioRiskResult> {
    let borrowed: Vec<SiteSeriesRef<'_>> = sites
        .iter()
        .map(|s| SiteSeriesRef {
            site_id: &s.site_id,
            capacity_mw: s.capacity_mw,
            generation_mw: &s.generation_mw,
            price_usd_mwh: &s.price_usd_mwh,
            dt_hours: s.dt_hours,
        })
        .collect();
    bootstrap_portfolio_risk_borrowed(&borrowed, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::BivariateWelford;

    #[test]
    fn hirth_value_factor_covariance_identity_holds_to_machine_precision() {
        let n = 8760;
        let mut gen = Vec::with_capacity(n);
        let mut price = Vec::with_capacity(n);
        let mut bv = BivariateWelford::new();
        for t in 0..n {
            let hour = (t % 24) as f64;
            let g = if (6.0..=18.0).contains(&hour) {
                80.0 * ((hour - 6.0) * std::f64::consts::PI / 12.0).sin()
            } else {
                0.0
            };
            // Duck-curve pricing: depressed midday prices, evening peak
            let p = 45.0 - 0.25 * g + 15.0 * ((hour - 18.0) * std::f64::consts::PI / 12.0).cos();
            gen.push(g);
            price.push(p);
            bv.push(g, p);
        }
        let m = compute_market_metrics(&gen, &price, 100.0, 1.0)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let vf = m.value_factor.unwrap_or(0.0);
        let g_bar = bv.mean_x().unwrap_or(1.0);
        let p_bar = bv.mean_y().unwrap_or(1.0);
        let cov_pop = bv.population_covariance().unwrap_or(0.0);
        let vf_identity = 1.0 + cov_pop / (g_bar * p_bar);
        assert!((vf - vf_identity).abs() < 1e-12);
        assert!(vf < 1.0); // solar cannibalization
    }

    #[test]
    fn parallel_bootstrap_is_bitwise_deterministic_across_thread_counts() {
        let n = 720;
        let mut sites = Vec::new();
        for s in 0..4 {
            let mut gen = Vec::with_capacity(n);
            let mut price = Vec::with_capacity(n);
            for t in 0..n {
                let phase = (t as f64) * 0.1 + (s as f64);
                gen.push(20.0 + 15.0 * phase.sin().max(0.0));
                price.push(35.0 + 10.0 * (phase * 0.5).cos());
            }
            sites.push(SiteHourlySeries {
                site_id: format!("SITE-{s}"),
                capacity_mw: 50.0,
                generation_mw: gen,
                price_usd_mwh: price,
                dt_hours: 1.0,
            });
        }

        let cfg1 = BootstrapConfig {
            horizon_years: 5,
            hours_per_year: 720,
            n_replications: 120,
            method: BootstrapMethod::CircularBlock {
                block_len_hours: 24,
            },
            synchronize_sites: true,
            seed: 4242,
            num_threads: Some(1),
            ..BootstrapConfig::default()
        };
        let cfg4 = BootstrapConfig {
            num_threads: Some(4),
            ..cfg1
        };

        let r1 = bootstrap_portfolio_risk(&sites, &cfg1)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let r4 = bootstrap_portfolio_risk(&sites, &cfg4)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(r1.portfolio_npv_risk, r4.portfolio_npv_risk);
        assert!(r1.portfolio_npv_risk.p99 <= r1.portfolio_npv_risk.p90);
        assert!(r1.portfolio_npv_risk.p90 <= r1.portfolio_npv_risk.p50);
        assert!(r1.portfolio_npv_risk.p50 <= r1.portfolio_npv_risk.p10);
    }
}
