//! Wind resource physics and aerodynamics: 2-parameter Weibull MLE via
//! safeguarded log-space Newton-Raphson, IEC 61400-12-1 cubic-spline turbine
//! power curves, and Jensen/Katic wake-loss array efficiency.
//!
//! Primary references:
//! - Cohen (1965); Menon (1963); Ross (1996); Johnson, Kotz & Balakrishnan (1994)
//! - IEC 61400-12-1 (2017)
//! - Jensen (1983, Risø-M-2411); Katic, Højstrup & Jensen (1986, EWEC)

use std::f64::consts::PI;

use crate::error::{
    check_finite, check_non_negative, check_positive, check_range, check_slice_finite, Result,
    WindsolarError,
};
use crate::linalg::{
    gamma, ln_gamma, sum_raw_unrolled4, CubicSpline, KahanSum, NewtonConfig, SplineBoundary,
    WelfordAccumulator,
};

/// Standard IEC 61400-12-1 reference dry air density $\rho_0$ ($\text{kg}\,\text{m}^{-3}$).
pub const STD_AIR_DENSITY_KG_M3: f64 = 1.225;

/// Specific gas constant for dry air $R_d$ ($\text{J}\,\text{kg}^{-1}\,\text{K}^{-1}$).
pub const DRY_AIR_GAS_CONSTANT: f64 = 287.058;

/// Standard onshore Jensen wake decay constant $k_w$ (WAsP / Katic et al. 1986).
pub const JENSEN_WAKE_DECAY_ONSHORE: f64 = 0.075;

/// Standard offshore Jensen wake decay constant $k_w$.
pub const JENSEN_WAKE_DECAY_OFFSHORE: f64 = 0.040;

/// Policy for handling calm (zero or near-zero) wind observations in Weibull MLE.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CalmHandling {
    /// Strictly require every speed observation $v_i > 0$; reject any $v_i \le 0$.
    #[default]
    RejectNonPositive,
    /// Separate calm hours ($v_i \le \text{threshold}$) into empirical calm fraction
    /// $\hat{p}_0 = n_0 / N$ and fit the 2-parameter Weibull MLE on the positive tail.
    CensoredCalmFraction {
        /// Calm threshold in $\text{m}\,\text{s}^{-1}$ (must be $\ge 0$).
        threshold: f64,
    },
}

/// Fitted 2-parameter Weibull wind-speed distribution with Fisher information
/// standard errors and small-sample bias correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeibullFit {
    /// Maximum-likelihood shape parameter $\hat{k} > 0$.
    pub shape_k: f64,
    /// Maximum-likelihood scale parameter $\hat{c} > 0$ ($\text{m}\,\text{s}^{-1}$).
    pub scale_c: f64,
    /// Small-sample bias-corrected shape parameter $\hat{k}_{\text{unbiased}} = \hat{k}(n-2)/(n-0.68)$ (Ross 1996).
    pub bias_corrected_k: f64,
    /// Number of strictly positive observations included in the MLE.
    pub n_valid: usize,
    /// Number of calm observations excluded under `CalmHandling::CensoredCalmFraction`.
    pub n_censored_calm: usize,
    /// Empirical calm probability $n_0 / (n_{\text{valid}} + n_0)$.
    pub calm_fraction: f64,
    /// Maximized log-likelihood $\ell(\hat{k}, \hat{c})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\text{AIC} = 4 - 2\ell(\hat{k}, \hat{c})$.
    pub aic: f64,
    /// Bayesian Information Criterion $\text{BIC} = 2\ln n - 2\ell(\hat{k}, \hat{c})$.
    pub bic: f64,
    /// Implied Weibull mean wind speed $c\,\Gamma(1 + 1/k)$ ($\text{m}\,\text{s}^{-1}$).
    pub mean_speed: f64,
    /// Implied Weibull variance $c^2[\Gamma(1 + 2/k) - \Gamma^2(1 + 1/k)]$.
    pub variance: f64,
    /// Asymptotic standard error $\operatorname{SE}(\hat{k})$ from $I(\hat{k}, \hat{c})^{-1}$.
    pub std_err_k: f64,
    /// Asymptotic standard error $\operatorname{SE}(\hat{c})$ from $I(\hat{k}, \hat{c})^{-1}$.
    pub std_err_c: f64,
    /// Asymptotic covariance $\widehat{\operatorname{Cov}}(\hat{k}, \hat{c})$ from $I(\hat{k}, \hat{c})^{-1}$.
    pub cov_kc: f64,
    /// Number of Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Final absolute concentrated score residual $|g(\hat{k})|$.
    pub score_residual: f64,
}

/// Thrust coefficient $C_T(v)$ specification for Jensen wake calculations.
#[derive(Debug, Clone, PartialEq)]
pub enum ThrustCurve {
    /// Constant thrust coefficient $C_T \in [0, 1)$ across operating wind speeds.
    Constant(f64),
    /// Piecewise-linear tabulated curve of `(wind_speed_m_s, ct)` pairs.
    Tabulated {
        /// Strictly increasing wind speed knots ($\text{m}\,\text{s}^{-1}$).
        speeds_m_s: Vec<f64>,
        /// Thrust coefficients $C_T \in [0, 1)$ at each knot.
        ct_values: Vec<f64>,
    },
}

/// Physical and IEC 61400-12-1 power-curve specification for a wind turbine.
#[derive(Debug, Clone, PartialEq)]
pub struct TurbineSpec {
    /// Human-readable turbine identifier (e.g., `"NREL-3.4MW-130"`).
    pub name: String,
    /// Rated electrical power $P_{\text{rated}}$ in kW.
    pub rated_power_kw: f64,
    /// Rotor diameter $D$ in meters.
    pub rotor_diameter_m: f64,
    /// Hub height $z_{\text{hub}}$ in meters.
    pub hub_height_m: f64,
    /// Cut-in wind speed $v_{\text{cut-in}}$ ($\text{m}\,\text{s}^{-1}$).
    pub cut_in_m_s: f64,
    /// Rated wind speed $v_{\text{rated}}$ ($\text{m}\,\text{s}^{-1}$).
    pub rated_speed_m_s: f64,
    /// Cut-out wind speed $v_{\text{cut-out}}$ ($\text{m}\,\text{s}^{-1}$).
    pub cut_out_m_s: f64,
    /// Reference air density $\rho_0$ ($\text{kg}\,\text{m}^{-3}$, default `1.225`).
    pub ref_air_density_kg_m3: f64,
    /// Strictly increasing wind speed bin knots ($\text{m}\,\text{s}^{-1}$).
    pub knots_speed_m_s: Vec<f64>,
    /// Certified power values at each knot (kW).
    pub knots_power_kw: Vec<f64>,
    /// Spline endpoint boundary condition (default `SplineBoundary::Natural`).
    pub spline_boundary: SplineBoundary,
    /// Aerodynamic thrust coefficient curve $C_T(v)$.
    pub thrust_curve: ThrustCurve,
}

/// Compiled IEC 61400-12-1 $C^2$ cubic-spline turbine power curve ready for fast evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerCurve {
    /// Validated turbine specification.
    pub spec: TurbineSpec,
    /// Fitted $C^2$ cubic spline over `[knots_speed_m_s[0], knots_speed_m_s[last]]`.
    pub spline: CubicSpline,
}

impl PowerCurve {
    /// Validates `spec` and constructs the underlying $C^2$ cubic spline.
    pub fn from_spec(spec: TurbineSpec) -> Result<Self> {
        check_positive("rated_power_kw", spec.rated_power_kw)?;
        check_positive("rotor_diameter_m", spec.rotor_diameter_m)?;
        check_positive("hub_height_m", spec.hub_height_m)?;
        check_non_negative("cut_in_m_s", spec.cut_in_m_s)?;
        check_positive("rated_speed_m_s", spec.rated_speed_m_s)?;
        check_positive("cut_out_m_s", spec.cut_out_m_s)?;
        check_positive("ref_air_density_kg_m3", spec.ref_air_density_kg_m3)?;
        if spec.cut_in_m_s > spec.rated_speed_m_s || spec.rated_speed_m_s > spec.cut_out_m_s {
            return Err(WindsolarError::InvalidInput {
                field: "speed_envelope",
                reason: format!(
                    "expected cut_in ({}) <= rated ({}) <= cut_out ({})",
                    spec.cut_in_m_s, spec.rated_speed_m_s, spec.cut_out_m_s
                ),
            });
        }
        check_slice_finite("knots_power_kw", &spec.knots_power_kw)?;
        for &p in &spec.knots_power_kw {
            if p < 0.0 || p > spec.rated_power_kw * (1.0 + 1e-9) {
                return Err(WindsolarError::OutOfRange {
                    field: "knots_power_kw",
                    value: p,
                    min: 0.0,
                    max: spec.rated_power_kw,
                });
            }
        }
        match &spec.thrust_curve {
            ThrustCurve::Constant(ct) => {
                check_finite("ct", *ct)?;
                if !(0.0..1.0).contains(ct) {
                    return Err(WindsolarError::OutOfRange {
                        field: "ct",
                        value: *ct,
                        min: 0.0,
                        max: 1.0 - f64::EPSILON,
                    });
                }
            }
            ThrustCurve::Tabulated {
                speeds_m_s,
                ct_values,
            } => {
                if speeds_m_s.len() != ct_values.len() {
                    return Err(WindsolarError::DimensionMismatch {
                        expected: speeds_m_s.len(),
                        actual: ct_values.len(),
                        context: "ThrustCurve::Tabulated",
                    });
                }
                if speeds_m_s.len() < 2 {
                    return Err(WindsolarError::InvalidInput {
                        field: "thrust_curve",
                        reason: "tabulated thrust curve requires at least 2 knots".to_string(),
                    });
                }
                check_slice_finite("speeds_m_s", speeds_m_s)?;
                check_slice_finite("ct_values", ct_values)?;
                for i in 1..speeds_m_s.len() {
                    if speeds_m_s[i] <= speeds_m_s[i - 1] {
                        return Err(WindsolarError::NotMonotonic {
                            context: "ThrustCurve::Tabulated",
                            index: i,
                        });
                    }
                }
                for &ct in ct_values {
                    if !(0.0..1.0).contains(&ct) {
                        return Err(WindsolarError::OutOfRange {
                            field: "ct_values",
                            value: ct,
                            min: 0.0,
                            max: 1.0 - f64::EPSILON,
                        });
                    }
                }
            }
        }

        let spline = CubicSpline::fit(
            &spec.knots_speed_m_s,
            &spec.knots_power_kw,
            spec.spline_boundary,
        )?;
        Ok(Self { spec, spline })
    }

    /// Evaluates electrical power output (kW) at hub-height wind speed and air density
    /// using IEC 61400-12-1 density-equivalent wind speed $v_{\text{eq}} = v_{\text{hub}}(\rho/\rho_0)^{1/3}$.
    pub fn eval_kw(&self, hub_wind_speed_m_s: f64, air_density_kg_m3: f64) -> Result<f64> {
        check_non_negative("hub_wind_speed_m_s", hub_wind_speed_m_s)?;
        check_positive("air_density_kg_m3", air_density_kg_m3)?;
        let v_eq =
            hub_wind_speed_m_s * (air_density_kg_m3 / self.spec.ref_air_density_kg_m3).cbrt();
        if v_eq < self.spec.cut_in_m_s || v_eq > self.spec.cut_out_m_s {
            return Ok(0.0);
        }
        let raw_p = self.spline.eval(v_eq)?;
        Ok(raw_p.clamp(0.0, self.spec.rated_power_kw))
    }

    /// Fast unchecked power evaluation using a precomputed density scale $(\rho / \rho_0)^{1/3}$.
    #[inline]
    pub(crate) fn eval_kw_with_density_scale(
        &self,
        hub_wind_speed_m_s: f64,
        density_scale: f64,
    ) -> f64 {
        let v_eq = hub_wind_speed_m_s * density_scale;
        if v_eq < self.spec.cut_in_m_s || v_eq > self.spec.cut_out_m_s {
            return 0.0;
        }
        self.spline
            .eval_unchecked(v_eq)
            .clamp(0.0, self.spec.rated_power_kw)
    }

    /// Fast unchecked thrust coefficient lookup for pre-validated non-negative wind speed.
    #[inline]
    pub(crate) fn eval_ct_unchecked(&self, hub_wind_speed_m_s: f64) -> f64 {
        match &self.spec.thrust_curve {
            ThrustCurve::Constant(ct) => *ct,
            ThrustCurve::Tabulated {
                speeds_m_s,
                ct_values,
            } => {
                if hub_wind_speed_m_s <= speeds_m_s[0] {
                    return ct_values[0];
                }
                let last = speeds_m_s.len() - 1;
                if hub_wind_speed_m_s >= speeds_m_s[last] {
                    return ct_values[last];
                }
                let pos = speeds_m_s.partition_point(|&s| s <= hub_wind_speed_m_s);
                let i = pos.saturating_sub(1).min(last - 1);
                let t = (hub_wind_speed_m_s - speeds_m_s[i]) / (speeds_m_s[i + 1] - speeds_m_s[i]);
                ct_values[i] + t * (ct_values[i + 1] - ct_values[i])
            }
        }
    }

    /// Evaluates thrust coefficient $C_T(v)$ at hub-height wind speed.
    pub fn eval_ct(&self, hub_wind_speed_m_s: f64) -> Result<f64> {
        check_non_negative("hub_wind_speed_m_s", hub_wind_speed_m_s)?;
        Ok(self.eval_ct_unchecked(hub_wind_speed_m_s))
    }
}

/// Multi-wake velocity deficit superposition rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WakeSuperposition {
    /// Quadratic root-sum-of-squares energy balance (Katic, Højstrup & Jensen 1986).
    #[default]
    QuadraticSum,
    /// Linear arithmetic sum of velocity deficits.
    LinearSum,
}

/// Jensen/Katic wake aerodynamic model parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeModelSpec {
    /// Linear wake expansion decay constant $k_w > 0$ (default `0.075` onshore).
    pub wake_decay_k: f64,
    /// Multi-wake superposition rule.
    pub superposition: WakeSuperposition,
}

impl Default for WakeModelSpec {
    fn default() -> Self {
        Self {
            wake_decay_k: JENSEN_WAKE_DECAY_ONSHORE,
            superposition: WakeSuperposition::QuadraticSum,
        }
    }
}

/// Planimetric Cartesian turbine coordinate in local East-North meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurbineCoord {
    /// Easting coordinate $x$ in meters.
    pub x_m: f64,
    /// Northing coordinate $y$ in meters.
    pub y_m: f64,
}

/// Multi-turbine wind farm geometry and compiled power curve.
#[derive(Debug, Clone, PartialEq)]
pub struct WindFarmLayout {
    /// Turbine coordinates in meters (length $N_t \ge 1$).
    pub turbines: Vec<TurbineCoord>,
    /// Compiled turbine power and thrust curve shared by the array.
    pub power_curve: PowerCurve,
    /// Jensen/Katic wake aerodynamic parameters.
    pub wake_spec: WakeModelSpec,
}

/// Output of a farm-wide Jensen wake evaluation for a single wind state.
#[derive(Debug, Clone, PartialEq)]
pub struct WakeResult {
    /// Effective hub-height inflow wind speed $v_{\text{eff}, j}$ per turbine ($\text{m}\,\text{s}^{-1}$).
    pub effective_speeds_m_s: Vec<f64>,
    /// Combined fractional velocity deficit $\delta V_j$ per turbine.
    pub velocity_deficits: Vec<f64>,
    /// Realized net electrical power per turbine (kW).
    pub turbine_power_kw: Vec<f64>,
    /// Unwaked gross array power $N_t P(v_\infty, \rho)$ (kW).
    pub gross_power_kw: f64,
    /// Waked net array power $\sum_j P(v_{\text{eff}, j}, \rho)$ (kW).
    pub net_power_kw: f64,
    /// Wake-loss array efficiency factor $\eta_{\text{array}} = P_{\text{net}} / P_{\text{gross}} \in [0, 1]$.
    pub array_efficiency: f64,
    /// Fractional wake energy loss $L_{\text{wake}} = 1 - \eta_{\text{array}} \in [0, 1]$.
    pub wake_loss_frac: f64,
}

/// Evaluates stabilized concentrated score $h(\theta) = g(e^\theta)$, its exact
/// derivative $h'(\theta) = e^\theta g'(e^\theta)$, weight total $W$, shifted mean
/// $\mu_s$, and centered weighted variance $\sigma_w^2$ using a preallocated workspace
/// buffer `u_buf` (zero inner-loop allocations, single `exp` pass, 4x-unrolled
/// SIMD-friendly reductions).
///
/// `shifted_x[i] = ln(v_i) - max_x <= 0`, `mean_shifted_x = mean(shifted_x)`.
/// Returns `(h, h_prime, w_tot, mu_s, sigma_w_sq)`.
fn weibull_log_score_and_deriv(
    shifted_x: &[f64],
    u_buf: &mut [f64],
    mean_shifted_x: f64,
    theta: f64,
) -> (f64, f64, f64, f64, f64) {
    let k = theta.exp();
    let inv_k = (-theta).exp();

    let n = shifted_x.len();
    let mut u0 = 0.0_f64;
    let mut u1 = 0.0_f64;
    let mut u2 = 0.0_f64;
    let mut u3 = 0.0_f64;
    let mut us0 = 0.0_f64;
    let mut us1 = 0.0_f64;
    let mut us2 = 0.0_f64;
    let mut us3 = 0.0_f64;

    let mut idx = 0;
    while idx + 4 <= n {
        let s0 = shifted_x[idx];
        let s1 = shifted_x[idx + 1];
        let s2 = shifted_x[idx + 2];
        let s3 = shifted_x[idx + 3];
        let e0 = (k * s0).exp();
        let e1 = (k * s1).exp();
        let e2 = (k * s2).exp();
        let e3 = (k * s3).exp();
        u_buf[idx] = e0;
        u_buf[idx + 1] = e1;
        u_buf[idx + 2] = e2;
        u_buf[idx + 3] = e3;
        u0 += e0;
        u1 += e1;
        u2 += e2;
        u3 += e3;
        us0 += e0 * s0;
        us1 += e1 * s1;
        us2 += e2 * s2;
        us3 += e3 * s3;
        idx += 4;
    }
    let mut u_tail = 0.0_f64;
    let mut us_tail = 0.0_f64;
    while idx < n {
        let s = shifted_x[idx];
        let e = (k * s).exp();
        u_buf[idx] = e;
        u_tail += e;
        us_tail += e * s;
        idx += 1;
    }

    let w_tot = ((u0 + u1) + (u2 + u3)) + u_tail;
    let sum_us = ((us0 + us1) + (us2 + us3)) + us_tail;
    let mu_s = sum_us / w_tot;

    // Pass 2: exact centered weighted variance reading cached u_buf (zero exp() calls, 4x unrolled)
    let mut v0 = 0.0_f64;
    let mut v1 = 0.0_f64;
    let mut v2 = 0.0_f64;
    let mut v3 = 0.0_f64;
    idx = 0;
    while idx + 4 <= n {
        let d0 = shifted_x[idx] - mu_s;
        let d1 = shifted_x[idx + 1] - mu_s;
        let d2 = shifted_x[idx + 2] - mu_s;
        let d3 = shifted_x[idx + 3] - mu_s;
        v0 += u_buf[idx] * d0 * d0;
        v1 += u_buf[idx + 1] * d1 * d1;
        v2 += u_buf[idx + 2] * d2 * d2;
        v3 += u_buf[idx + 3] * d3 * d3;
        idx += 4;
    }
    let mut v_tail = 0.0_f64;
    while idx < n {
        let d = shifted_x[idx] - mu_s;
        v_tail += u_buf[idx] * d * d;
        idx += 1;
    }

    let sum_var = ((v0 + v1) + (v2 + v3)) + v_tail;
    let sigma_w_sq = (sum_var / w_tot).max(0.0);

    let h = inv_k + mean_shifted_x - mu_s;
    let h_prime = -inv_k - k * sigma_w_sq;
    (h, h_prime, w_tot, mu_s, sigma_w_sq)
}

/// Estimates 2-parameter Weibull $(k, c)$ via safeguarded log-space Newton-Raphson MLE.
pub fn fit_weibull_mle(
    speeds_m_s: &[f64],
    calm_handling: CalmHandling,
    config: &NewtonConfig,
) -> Result<WeibullFit> {
    if speeds_m_s.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "wind::fit_weibull_mle",
        });
    }
    check_slice_finite("speeds_m_s", speeds_m_s)?;
    if config.max_iter == 0 {
        return Err(WindsolarError::InvalidInput {
            field: "max_iter",
            reason: "max_iter must be >= 1".to_string(),
        });
    }
    check_positive("tol_step", config.tol_step)?;
    check_positive("tol_grad", config.tol_grad)?;

    let threshold = match calm_handling {
        CalmHandling::RejectNonPositive => 0.0,
        CalmHandling::CensoredCalmFraction { threshold } => {
            check_non_negative("calm_threshold", threshold)?
        }
    };

    let mut log_v = Vec::with_capacity(speeds_m_s.len());
    let mut n_censored_calm = 0_usize;

    for (idx, &v) in speeds_m_s.iter().enumerate() {
        if v < 0.0 {
            return Err(WindsolarError::OutOfRange {
                field: "speeds_m_s",
                value: v,
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        match calm_handling {
            CalmHandling::RejectNonPositive => {
                if v <= 0.0 {
                    return Err(WindsolarError::InvalidInput {
                        field: "speeds_m_s",
                        reason: format!(
                            "non-positive wind speed {v} at index {idx} under RejectNonPositive"
                        ),
                    });
                }
                log_v.push(v.ln());
            }
            CalmHandling::CensoredCalmFraction { .. } => {
                if v <= threshold {
                    n_censored_calm += 1;
                } else {
                    log_v.push(v.ln());
                }
            }
        }
    }

    let n_valid = log_v.len();
    if n_valid < 2 {
        return Err(WindsolarError::EmptySeries {
            context: "wind::fit_weibull_mle (need >= 2 positive speeds)",
        });
    }
    let n_f = n_valid as f64;
    let calm_fraction = (n_censored_calm as f64) / (speeds_m_s.len() as f64);

    let mut sum_x = KahanSum::new();
    let mut wf = WelfordAccumulator::new();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for &x in &log_v {
        sum_x.add(x);
        wf.push(x);
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
    }
    let sum_x_tot = sum_x.total();
    let mean_x = sum_x_tot / n_f;
    let mean_shifted_x = mean_x - max_x;
    let var_x = wf.sample_variance().unwrap_or(0.0);
    if var_x <= 0.0 || (max_x - min_x) <= 1e-15 {
        return Err(WindsolarError::InvalidInput {
            field: "speeds_m_s",
            reason: "degenerate constant wind-speed sample (shape k -> infinity)".to_string(),
        });
    }

    // Shift log_v in-place to shifted_x[i] = log_v[i] - max_x <= 0 and allocate workspace u_buf once.
    for x in &mut log_v {
        *x -= max_x;
    }
    let shifted_x = log_v;
    let mut u_buf = vec![0.0_f64; n_valid];

    // Menon (1963) moment initialization: k0 = pi / (sqrt(6) * s_x), clamped to overflow-safe log-space
    const THETA_MIN: f64 = -700.0;
    const THETA_MAX: f64 = 700.0;
    let k0 = PI / (6.0_f64.sqrt() * var_x.sqrt());
    let mut theta = k0.ln().clamp(THETA_MIN, THETA_MAX);

    // Evaluate once at initial point. Skip bracketing if already converged.
    let (mut h, mut h_prime, mut w_tot, mut mu_s, mut sigma_w_sq) =
        weibull_log_score_and_deriv(&shifted_x, &mut u_buf, mean_shifted_x, theta);
    let mut iterations = 0_usize;
    let mut final_res = h.abs();
    let mut converged = final_res <= config.tol_grad;

    if !converged {
        let mut theta_lo = theta;
        let mut theta_hi = theta;
        let mut bracketed = false;
        if h > 0.0 {
            for _ in 0..700 {
                let next_hi = (theta_hi + 1.0).min(THETA_MAX);
                if next_hi <= theta_hi {
                    break;
                }
                theta_hi = next_hi;
                let (hh, _, _, _, _) =
                    weibull_log_score_and_deriv(&shifted_x, &mut u_buf, mean_shifted_x, theta_hi);
                if hh < 0.0 {
                    bracketed = true;
                    break;
                }
                theta_lo = theta_hi;
            }
        } else if h < 0.0 {
            for _ in 0..700 {
                let next_lo = (theta_lo - 1.0).max(THETA_MIN);
                if next_lo >= theta_lo {
                    break;
                }
                theta_lo = next_lo;
                let (hl, _, _, _, _) =
                    weibull_log_score_and_deriv(&shifted_x, &mut u_buf, mean_shifted_x, theta_lo);
                if hl > 0.0 {
                    bracketed = true;
                    break;
                }
                theta_hi = theta_lo;
            }
        }
        if !bracketed {
            return Err(WindsolarError::ConvergenceFailed {
                algorithm: "wind::fit_weibull_mle (bracketing)",
                iterations: 0,
                residual: final_res,
            });
        }

        // If bracketing moved the closer endpoint past initial `theta`, evaluate at the tighter point
        if theta < theta_lo || theta > theta_hi {
            theta = 0.5 * (theta_lo + theta_hi);
            let (h0, hp0, w0, ms0, sw0) =
                weibull_log_score_and_deriv(&shifted_x, &mut u_buf, mean_shifted_x, theta);
            h = h0;
            h_prime = hp0;
            w_tot = w0;
            mu_s = ms0;
            sigma_w_sq = sw0;
            final_res = h.abs();
        }

        for iter in 1..=config.max_iter {
            iterations = iter;
            if h > 0.0 {
                theta_lo = theta_lo.max(theta);
            } else {
                theta_hi = theta_hi.min(theta);
            }
            let cand = if h_prime.is_finite() && h_prime < 0.0 {
                theta - h / h_prime
            } else {
                0.5 * (theta_lo + theta_hi)
            };
            let next_theta = if cand.is_finite() && cand > theta_lo && cand < theta_hi {
                cand
            } else {
                0.5 * (theta_lo + theta_hi)
            };

            let k_prev = theta.exp();
            let k_next = next_theta.exp();
            theta = next_theta;

            // Single score+derivative evaluation per Newton iteration
            let (h_new, hp_new, w_new, ms_new, sw_new) =
                weibull_log_score_and_deriv(&shifted_x, &mut u_buf, mean_shifted_x, theta);
            h = h_new;
            h_prime = hp_new;
            w_tot = w_new;
            mu_s = ms_new;
            sigma_w_sq = sw_new;
            final_res = h.abs();

            let step_ok = (k_next - k_prev).abs() <= config.tol_step * (1.0 + k_prev);
            let bracket_ok = (theta_hi - theta_lo).abs() <= config.tol_step;
            if (final_res <= config.tol_grad && step_ok)
                || final_res <= 1e-15
                || (final_res <= config.tol_grad && bracket_ok)
            {
                converged = true;
                break;
            }
        }
    }

    if !converged {
        return Err(WindsolarError::ConvergenceFailed {
            algorithm: "wind::fit_weibull_mle",
            iterations,
            residual: final_res,
        });
    }

    let shape_k = theta.exp();
    let ln_c = max_x + (w_tot / n_f).ln() / shape_k;
    let scale_c = ln_c.exp();
    if !shape_k.is_finite() || !scale_c.is_finite() || scale_c <= 0.0 {
        return Err(WindsolarError::ConvergenceFailed {
            algorithm: "wind::fit_weibull_mle",
            iterations,
            residual: final_res,
        });
    }

    let log_likelihood =
        n_f * shape_k.ln() - n_f * shape_k * ln_c + (shape_k - 1.0) * sum_x_tot - n_f;
    let aic = 4.0 - 2.0 * log_likelihood;
    let bic = 2.0 * n_f.ln() - 2.0 * log_likelihood;

    // Exact, scale-invariant, cancellation-free inverse of the 2x2 observed Fisher
    // information matrix I(k, c) = -nabla^2 ell(k, c):
    //   D_0 = 1/k^2 + sigma_w^2(k) > 0,  delta_bar_w = mu_s + max_x - ln_c
    //   SE(k) = 1 / sqrt(n * D_0)
    //   SE(c) = (c / (k * sqrt(n))) * sqrt(1 + delta_bar_w^2 / D_0)
    //   Cov(k, c) = (c * delta_bar_w) / (n * k * D_0)
    // Algebraically identical to I(k, c)^{-1}, avoiding E[X^2] - E[X]^2 cancellation
    // and eliminating c^2 overflow/underflow for extreme wind-speed scales.
    let inv_k = (-theta).exp();
    let d0 = inv_k * inv_k + sigma_w_sq;
    if d0 <= 0.0 || !d0.is_finite() {
        return Err(WindsolarError::SingularMatrix {
            context: "wind::fit_weibull_mle (observed Fisher information)",
        });
    }
    let delta_bar_w = mu_s + (max_x - ln_c);
    let std_err_k = (1.0 / (n_f * d0)).sqrt();
    let std_err_c =
        (scale_c * inv_k / n_f.sqrt()) * (1.0 + (delta_bar_w * delta_bar_w) / d0).sqrt();
    let cov_kc = (scale_c * delta_bar_w) * inv_k / (n_f * d0);
    if !std_err_k.is_finite() || !std_err_c.is_finite() || !cov_kc.is_finite() {
        return Err(WindsolarError::SingularMatrix {
            context: "wind::fit_weibull_mle (observed Fisher information)",
        });
    }

    // Ross (1996) small-sample bias correction
    let bias_corrected_k = if n_valid >= 3 {
        shape_k * (n_f - 2.0) / (n_f - 0.68)
    } else {
        shape_k
    };

    let (mean_speed, variance) = if 1.0 + 2.0 * inv_k <= 170.0 {
        let g1 = gamma(1.0 + inv_k)?;
        let g2 = gamma(1.0 + 2.0 * inv_k)?;
        let m = scale_c * g1;
        let v = (scale_c * scale_c * (g2 - g1 * g1)).max(0.0);
        (m, v)
    } else {
        let lg1 = ln_gamma(1.0 + inv_k)?;
        let lg2 = ln_gamma(1.0 + 2.0 * inv_k)?;
        let m = (ln_c + lg1).exp();
        let m2 = (2.0 * ln_c + lg2).exp();
        let v = (m2 - m * m).max(0.0);
        check_finite("mean_speed", m)?;
        check_finite("variance", v)?;
        (m, v)
    };

    Ok(WeibullFit {
        shape_k,
        scale_c,
        bias_corrected_k,
        n_valid,
        n_censored_calm,
        calm_fraction,
        log_likelihood,
        aic,
        bic,
        mean_speed,
        variance,
        std_err_k,
        std_err_c,
        cov_kc,
        iterations,
        score_residual: final_res,
    })
}

/// Evaluates the 2-parameter Weibull probability density function $f(v; k, c)$.
pub fn weibull_pdf(v: f64, shape_k: f64, scale_c: f64) -> Result<f64> {
    check_finite("v", v)?;
    check_positive("shape_k", shape_k)?;
    check_positive("scale_c", scale_c)?;
    if v < 0.0 {
        return Ok(0.0);
    }
    if v == 0.0 {
        return if (shape_k - 1.0).abs() < 1e-15 {
            Ok(1.0 / scale_c)
        } else if shape_k > 1.0 {
            Ok(0.0)
        } else {
            Ok(f64::INFINITY)
        };
    }
    let ln_ratio = v.ln() - scale_c.ln();
    let k_ln_ratio = shape_k * ln_ratio;
    if k_ln_ratio > 709.78 {
        return Ok(0.0);
    }
    let log_pdf = shape_k.ln() - scale_c.ln() + (shape_k - 1.0) * ln_ratio - k_ln_ratio.exp();
    Ok(log_pdf.exp())
}

/// Evaluates the 2-parameter Weibull cumulative distribution function $F(v; k, c)$.
pub fn weibull_cdf(v: f64, shape_k: f64, scale_c: f64) -> Result<f64> {
    check_finite("v", v)?;
    check_positive("shape_k", shape_k)?;
    check_positive("scale_c", scale_c)?;
    if v <= 0.0 {
        return Ok(0.0);
    }
    let z = (v / scale_c).powf(shape_k);
    Ok(-(-z).exp_m1())
}

/// Computes theoretical Weibull mean wind power density $\frac{1}{2}\rho c^3 \Gamma(1 + 3/k)$ ($\text{W}\,\text{m}^{-2}$).
pub fn weibull_mean_power_density(
    shape_k: f64,
    scale_c: f64,
    air_density_kg_m3: f64,
) -> Result<f64> {
    check_positive("shape_k", shape_k)?;
    check_positive("scale_c", scale_c)?;
    check_positive("air_density_kg_m3", air_density_kg_m3)?;
    let g3 = gamma(1.0 + 3.0 / shape_k)?;
    Ok(0.5 * air_density_kg_m3 * scale_c.powi(3) * g3)
}

/// Computes dry air density $\rho = P / [R_d (T + 273.15)]$ in $\text{kg}\,\text{m}^{-3}$.
pub fn air_density_from_temp_pressure(temp_air_c: f64, pressure_pa: f64) -> Result<f64> {
    check_finite("temp_air_c", temp_air_c)?;
    check_positive("pressure_pa", pressure_pa)?;
    let temp_k = temp_air_c + 273.15;
    if temp_k <= 0.0 {
        return Err(WindsolarError::OutOfRange {
            field: "temp_air_c",
            value: temp_air_c,
            min: -273.14,
            max: 100.0,
        });
    }
    Ok(pressure_pa / (DRY_AIR_GAS_CONSTANT * temp_k))
}

/// Extrapolates wind speed vertically from `z_ref_m` to `z_hub_m` using power-law shear exponent `alpha`.
pub fn shear_extrapolate(v_ref_m_s: f64, z_ref_m: f64, z_hub_m: f64, alpha: f64) -> Result<f64> {
    check_non_negative("v_ref_m_s", v_ref_m_s)?;
    check_positive("z_ref_m", z_ref_m)?;
    check_positive("z_hub_m", z_hub_m)?;
    check_range("alpha", alpha, 0.0, 0.6)?;
    Ok(v_ref_m_s * (z_hub_m / z_ref_m).powf(alpha))
}

/// Fast unchecked circular rotor-wake overlap fraction in `[0, 1]`.
#[inline]
fn circle_overlap_fraction_unchecked(r1: f64, r2: f64, d: f64, inv_rotor_area: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    if d <= (r1 - r2).abs() {
        let r_min = r1.min(r2);
        return (PI * r_min * r_min * inv_rotor_area).clamp(0.0, 1.0);
    }
    let r1_sq = r1 * r1;
    let r2_sq = r2 * r2;
    let c1 = ((r1_sq + (d - r2) * (d + r2)) / (2.0 * d * r1)).clamp(-1.0, 1.0);
    let c2 = ((r2_sq + (d - r1) * (d + r1)) / (2.0 * d * r2)).clamp(-1.0, 1.0);
    let lambda = ((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)).max(0.0);
    let overlap_area = r1_sq * c1.acos() + r2_sq * c2.acos() - 0.5 * lambda.sqrt();
    (overlap_area * inv_rotor_area).clamp(0.0, 1.0)
}

/// Computes exact fractional rotor-wake intersection area $A_{\text{overlap}} / (\pi r_{\text{rotor}}^2) \in [0, 1]$.
pub fn circle_overlap_fraction(r_rotor_m: f64, r_wake_m: f64, radial_dist_m: f64) -> Result<f64> {
    check_positive("r_rotor_m", r_rotor_m)?;
    check_positive("r_wake_m", r_wake_m)?;
    check_non_negative("radial_dist_m", radial_dist_m)?;
    let inv_rotor_area = 1.0 / (PI * r_rotor_m * r_rotor_m);
    Ok(circle_overlap_fraction_unchecked(
        r_rotor_m,
        r_wake_m,
        radial_dist_m,
        inv_rotor_area,
    ))
}

/// Reusable zero-allocation scratch workspace for multi-hour Jensen/Katic wake evaluation.
#[derive(Debug, Clone)]
pub struct WakeWorkspace {
    down_proj: Vec<f64>,
    cross_proj: Vec<f64>,
    topo_order: Vec<usize>,
    effective_speeds: Vec<f64>,
    turbine_base_deficit: Vec<f64>,
    turbine_powers: Vec<f64>,
}

impl WakeWorkspace {
    /// Allocates contiguous scratch buffers sized for `n_turbines`.
    #[must_use]
    pub fn new(n_turbines: usize) -> Self {
        Self {
            down_proj: vec![0.0; n_turbines],
            cross_proj: vec![0.0; n_turbines],
            topo_order: (0..n_turbines).collect(),
            effective_speeds: vec![0.0; n_turbines],
            turbine_base_deficit: vec![0.0; n_turbines],
            turbine_powers: vec![0.0; n_turbines],
        }
    }

    #[inline]
    fn ensure_len(&mut self, n_turbines: usize) {
        if self.down_proj.len() != n_turbines {
            self.down_proj.resize(n_turbines, 0.0);
            self.cross_proj.resize(n_turbines, 0.0);
            self.topo_order.clear();
            self.topo_order.extend(0..n_turbines);
            self.effective_speeds.resize(n_turbines, 0.0);
            self.turbine_base_deficit.resize(n_turbines, 0.0);
            self.turbine_powers.resize(n_turbines, 0.0);
        }
    }
}

/// Pre-validated wind farm geometry and power curve for zero-allocation multi-hour
/// Jensen/Katic wake simulation across 8,760+ hours.
#[derive(Debug, Clone)]
pub struct PreparedWindFarm {
    x_m: Vec<f64>,
    y_m: Vec<f64>,
    r0: f64,
    inv_rotor_area: f64,
    kw: f64,
    superposition: WakeSuperposition,
    inv_ref_rho: f64,
    constant_base_deficit: Option<f64>,
    power_curve: PowerCurve,
}

impl PreparedWindFarm {
    /// Validates `layout` once (including pairwise turbine non-coincidence) and prepares
    /// contiguous coordinate arrays and aerodynamic constants.
    pub fn new(layout: &WindFarmLayout) -> Result<Self> {
        let nt = layout.turbines.len();
        if nt == 0 {
            return Err(WindsolarError::EmptySeries {
                context: "PreparedWindFarm::new",
            });
        }
        check_positive("wake_decay_k", layout.wake_spec.wake_decay_k)?;
        let mut x_m = Vec::with_capacity(nt);
        let mut y_m = Vec::with_capacity(nt);
        for (i, t) in layout.turbines.iter().enumerate() {
            check_finite("turbine_x_m", t.x_m)?;
            check_finite("turbine_y_m", t.y_m)?;
            for (j, other) in layout.turbines.iter().enumerate().skip(i + 1) {
                let dx = other.x_m - t.x_m;
                let dy = other.y_m - t.y_m;
                if dx * dx + dy * dy <= 1e-12 {
                    return Err(WindsolarError::InvalidInput {
                        field: "turbines",
                        reason: format!("coincident turbines at indices {i} and {j}"),
                    });
                }
            }
            x_m.push(t.x_m);
            y_m.push(t.y_m);
        }

        let r0 = 0.5 * layout.power_curve.spec.rotor_diameter_m;
        let inv_rotor_area = 1.0 / (PI * r0 * r0);
        let constant_base_deficit = match layout.power_curve.spec.thrust_curve {
            ThrustCurve::Constant(ct) => Some(1.0 - (1.0 - ct).sqrt()),
            ThrustCurve::Tabulated { .. } => None,
        };

        Ok(Self {
            x_m,
            y_m,
            r0,
            inv_rotor_area,
            kw: layout.wake_spec.wake_decay_k,
            superposition: layout.wake_spec.superposition,
            inv_ref_rho: 1.0 / layout.power_curve.spec.ref_air_density_kg_m3,
            constant_base_deficit,
            power_curve: layout.power_curve.clone(),
        })
    }

    /// Number of turbines in the prepared wind farm.
    #[must_use]
    pub fn n_turbines(&self) -> usize {
        self.x_m.len()
    }

    /// Evaluates `(gross_power_kw, net_power_kw)` for one hour reusing `ws` with zero heap allocations.
    #[inline]
    pub fn eval_hour_gross_net_kw(
        &self,
        free_stream_speed_m_s: f64,
        wind_dir_deg: f64,
        air_density_kg_m3: f64,
        ws: &mut WakeWorkspace,
    ) -> Result<(f64, f64)> {
        check_non_negative("free_stream_speed_m_s", free_stream_speed_m_s)?;
        check_finite("wind_dir_deg", wind_dir_deg)?;
        check_positive("air_density_kg_m3", air_density_kg_m3)?;

        let nt = self.x_m.len();
        let density_scale = (air_density_kg_m3 * self.inv_ref_rho).cbrt();

        // Exact sub-cut-in fast exit: wakes can only reduce inflow speed further, so all turbines yield 0 kW.
        if free_stream_speed_m_s * density_scale < self.power_curve.spec.cut_in_m_s {
            return Ok((0.0, 0.0));
        }

        let single_gross_kw = self
            .power_curve
            .eval_kw_with_density_scale(free_stream_speed_m_s, density_scale);
        let gross_power_kw = (nt as f64) * single_gross_kw;
        if nt == 1 {
            return Ok((gross_power_kw, gross_power_kw));
        }

        ws.ensure_len(nt);

        let (sin_w, cos_w) = wind_dir_deg.to_radians().sin_cos();
        let u_down_x = -sin_w;
        let u_down_y = -cos_w;
        let u_cross_x = cos_w;
        let u_cross_y = -sin_w;

        for i in 0..nt {
            let xi = self.x_m[i];
            let yi = self.y_m[i];
            ws.down_proj[i] = xi * u_down_x + yi * u_down_y;
            ws.cross_proj[i] = xi * u_cross_x + yi * u_cross_y;
        }

        // Topological upwind-to-downwind sort (insertion sort fast path for typical farm sizes;
        // matches exact tie-breaking by turbine index).
        if nt <= 64 {
            for k in 1..nt {
                let key = ws.topo_order[k];
                let key_d = ws.down_proj[key];
                let mut m = k;
                while m > 0 {
                    let prev = ws.topo_order[m - 1];
                    let prev_d = ws.down_proj[prev];
                    if prev_d > key_d || (prev_d == key_d && prev > key) {
                        ws.topo_order[m] = prev;
                        m -= 1;
                    } else {
                        break;
                    }
                }
                ws.topo_order[m] = key;
            }
        } else {
            let down = &ws.down_proj;
            ws.topo_order.sort_by(|&a, &b| {
                down[a]
                    .partial_cmp(&down[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
        }

        let r0 = self.r0;
        let kw = self.kw;
        let inv_area = self.inv_rotor_area;

        for pos_j in 0..nt {
            let j = ws.topo_order[pos_j];
            let dj = ws.down_proj[j];
            let cj = ws.cross_proj[j];
            let mut acc = 0.0_f64;

            for pos_i in 0..pos_j {
                let i = ws.topo_order[pos_i];
                let x_ij = dj - ws.down_proj[i];
                if x_ij <= 0.0 {
                    continue;
                }
                let base_def = ws.turbine_base_deficit[i];
                if base_def == 0.0 {
                    continue;
                }
                let r_wake = r0 + kw * x_ij;
                let d_ij = (cj - ws.cross_proj[i]).abs();
                if d_ij >= r0 + r_wake {
                    continue;
                }
                let phi = circle_overlap_fraction_unchecked(r0, r_wake, d_ij, inv_area);
                if phi <= 0.0 {
                    continue;
                }
                let ratio = r0 / r_wake;
                let dv = base_def * ratio * ratio * phi;
                match self.superposition {
                    WakeSuperposition::QuadraticSum => acc += dv * dv,
                    WakeSuperposition::LinearSum => acc += dv,
                }
            }

            let combined_deficit = match self.superposition {
                WakeSuperposition::QuadraticSum => acc.sqrt(),
                WakeSuperposition::LinearSum => acc,
            };
            let v_eff = free_stream_speed_m_s * (1.0 - combined_deficit).max(0.0);
            ws.effective_speeds[j] = v_eff;
            ws.turbine_base_deficit[j] = match self.constant_base_deficit {
                Some(bd) => bd,
                None => {
                    let ct = self.power_curve.eval_ct_unchecked(v_eff);
                    1.0 - (1.0 - ct).sqrt()
                }
            };
            ws.turbine_powers[j] = self
                .power_curve
                .eval_kw_with_density_scale(v_eff, density_scale);
        }

        let net_power_kw = sum_raw_unrolled4(&ws.turbine_powers);
        Ok((gross_power_kw, net_power_kw))
    }
}

/// Computes the Jensen (1983) / Katic (1986) single-wake velocity deficit for an upstream-downstream pair.
pub fn jensen_single_deficit(
    x_downwind_m: f64,
    radial_dist_m: f64,
    r_rotor_m: f64,
    ct: f64,
    wake_decay_k: f64,
) -> Result<f64> {
    check_finite("x_downwind_m", x_downwind_m)?;
    check_non_negative("radial_dist_m", radial_dist_m)?;
    check_positive("r_rotor_m", r_rotor_m)?;
    check_finite("ct", ct)?;
    if !(0.0..1.0).contains(&ct) {
        return Err(WindsolarError::OutOfRange {
            field: "ct",
            value: ct,
            min: 0.0,
            max: 1.0 - f64::EPSILON,
        });
    }
    check_positive("wake_decay_k", wake_decay_k)?;

    if x_downwind_m <= 0.0 || ct == 0.0 {
        return Ok(0.0);
    }
    let r_wake = r_rotor_m + wake_decay_k * x_downwind_m;
    let phi = circle_overlap_fraction(r_rotor_m, r_wake, radial_dist_m)?;
    if phi <= 0.0 {
        return Ok(0.0);
    }
    let base_deficit = 1.0 - (1.0 - ct).sqrt();
    let ratio = r_rotor_m / r_wake;
    Ok(base_deficit * ratio * ratio * phi)
}

/// Evaluates farm-wide Jensen wake losses and net array power for a given free-stream wind state.
pub fn evaluate_farm_wake(
    layout: &WindFarmLayout,
    free_stream_speed_m_s: f64,
    wind_dir_deg: f64,
    air_density_kg_m3: f64,
) -> Result<WakeResult> {
    let nt = layout.turbines.len();
    if nt == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "wind::evaluate_farm_wake",
        });
    }
    check_non_negative("free_stream_speed_m_s", free_stream_speed_m_s)?;
    check_finite("wind_dir_deg", wind_dir_deg)?;
    check_positive("air_density_kg_m3", air_density_kg_m3)?;
    check_positive("wake_decay_k", layout.wake_spec.wake_decay_k)?;

    for (i, t) in layout.turbines.iter().enumerate() {
        check_finite("turbine_x_m", t.x_m)?;
        check_finite("turbine_y_m", t.y_m)?;
        for (j, other) in layout.turbines.iter().enumerate().skip(i + 1) {
            let dx = other.x_m - t.x_m;
            let dy = other.y_m - t.y_m;
            if dx * dx + dy * dy <= 1e-12 {
                return Err(WindsolarError::InvalidInput {
                    field: "turbines",
                    reason: format!("coincident turbines at indices {i} and {j}"),
                });
            }
        }
    }

    let r0 = 0.5 * layout.power_curve.spec.rotor_diameter_m;
    let kw = layout.wake_spec.wake_decay_k;

    // Downwind propagation and crosswind unit vectors from meteorological wind direction
    let theta_w = wind_dir_deg.to_radians();
    let (sin_w, cos_w) = theta_w.sin_cos();
    let u_down_x = -sin_w;
    let u_down_y = -cos_w;
    let u_cross_x = cos_w;
    let u_cross_y = -sin_w;

    // Project onto downwind axis and sort upwind-to-downwind
    let mut down_proj = Vec::with_capacity(nt);
    let mut cross_proj = Vec::with_capacity(nt);
    for t in &layout.turbines {
        down_proj.push(t.x_m * u_down_x + t.y_m * u_down_y);
        cross_proj.push(t.x_m * u_cross_x + t.y_m * u_cross_y);
    }
    let mut topo_order: Vec<usize> = (0..nt).collect();
    topo_order.sort_by(|&a, &b| {
        down_proj[a]
            .partial_cmp(&down_proj[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let mut effective_speeds_m_s = vec![free_stream_speed_m_s; nt];
    let mut velocity_deficits = vec![0.0; nt];
    let mut turbine_ct = vec![0.0; nt];

    for (pos_j, &j) in topo_order.iter().enumerate() {
        let mut acc = 0.0_f64;
        for &i in &topo_order[..pos_j] {
            let x_ij = down_proj[j] - down_proj[i];
            if x_ij <= 0.0 {
                continue;
            }
            let d_ij = (cross_proj[j] - cross_proj[i]).abs();
            let dv = jensen_single_deficit(x_ij, d_ij, r0, turbine_ct[i], kw)?;
            match layout.wake_spec.superposition {
                WakeSuperposition::QuadraticSum => acc += dv * dv,
                WakeSuperposition::LinearSum => acc += dv,
            }
        }
        let combined_deficit = match layout.wake_spec.superposition {
            WakeSuperposition::QuadraticSum => acc.sqrt(),
            WakeSuperposition::LinearSum => acc,
        };
        velocity_deficits[j] = combined_deficit;
        effective_speeds_m_s[j] = free_stream_speed_m_s * (1.0 - combined_deficit).max(0.0);
        turbine_ct[j] = layout.power_curve.eval_ct(effective_speeds_m_s[j])?;
    }

    let single_gross_kw = layout
        .power_curve
        .eval_kw(free_stream_speed_m_s, air_density_kg_m3)?;
    let gross_power_kw = (nt as f64) * single_gross_kw;

    let mut turbine_power_kw = Vec::with_capacity(nt);
    let mut net_sum = KahanSum::new();
    for &v_eff in &effective_speeds_m_s {
        let p_j = layout.power_curve.eval_kw(v_eff, air_density_kg_m3)?;
        turbine_power_kw.push(p_j);
        net_sum.add(p_j);
    }
    let net_power_kw = net_sum.total();

    let array_efficiency = if gross_power_kw > 0.0 {
        (net_power_kw / gross_power_kw).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let wake_loss_frac = (1.0 - array_efficiency).clamp(0.0, 1.0);

    Ok(WakeResult {
        effective_speeds_m_s,
        velocity_deficits,
        turbine_power_kw,
        gross_power_kw,
        net_power_kw,
        array_efficiency,
        wake_loss_frac,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xoshiro256PlusPlus;

    fn sample_turbine() -> PowerCurve {
        let spec = TurbineSpec {
            name: "NREL-3.4MW-130".to_string(),
            rated_power_kw: 3400.0,
            rotor_diameter_m: 130.0,
            hub_height_m: 110.0,
            cut_in_m_s: 3.0,
            rated_speed_m_s: 11.0,
            cut_out_m_s: 25.0,
            ref_air_density_kg_m3: STD_AIR_DENSITY_KG_M3,
            knots_speed_m_s: vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 15.0, 25.0],
            knots_power_kw: vec![
                0.0, 180.0, 420.0, 780.0, 1280.0, 1920.0, 2650.0, 3200.0, 3400.0, 3400.0, 3400.0,
            ],
            spline_boundary: SplineBoundary::Natural,
            thrust_curve: ThrustCurve::Constant(0.8),
        };
        PowerCurve::from_spec(spec)
            .ok()
            .unwrap_or_else(|| unreachable!())
    }

    #[test]
    fn weibull_mle_recovers_synthetic_parameters_with_machine_precision_score() {
        let mut rng = Xoshiro256PlusPlus::from_seed(987654);
        let true_k = 2.35;
        let true_c = 8.40;
        let mut speeds = Vec::with_capacity(8760);
        for _ in 0..8760 {
            speeds.push(rng.sample_weibull(true_k, true_c).ok().unwrap_or(1.0));
        }
        let fit = fit_weibull_mle(
            &speeds,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!(fit.score_residual < 1e-13);
        assert!((fit.shape_k - true_k).abs() < 3.0 * fit.std_err_k);
        assert!((fit.scale_c - true_c).abs() < 3.0 * fit.std_err_c);
        assert!(fit.iterations <= 12);
    }

    #[test]
    fn jensen_two_turbine_aligned_matches_closed_form() {
        let pc = sample_turbine();
        let d = pc.spec.rotor_diameter_m;
        let r0 = 0.5 * d;
        let spacing = 7.0 * d; // 910 m
                               // Wind from West (270 deg) blows East (+x)
        let layout = WindFarmLayout {
            turbines: vec![
                TurbineCoord { x_m: 0.0, y_m: 0.0 },
                TurbineCoord {
                    x_m: spacing,
                    y_m: 0.0,
                },
            ],
            power_curve: pc,
            wake_spec: WakeModelSpec::default(),
        };
        let res = evaluate_farm_wake(&layout, 8.0, 270.0, STD_AIR_DENSITY_KG_M3)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let expected_dv = (1.0 - (1.0 - 0.8_f64).sqrt())
            * (r0 / (r0 + JENSEN_WAKE_DECAY_ONSHORE * spacing)).powi(2);
        assert_eq!(res.velocity_deficits[0], 0.0);
        assert!((res.velocity_deficits[1] - expected_dv).abs() < 1e-14);
        assert!(res.array_efficiency < 1.0 && res.array_efficiency > 0.5);
    }

    #[test]
    fn prepared_wind_farm_matches_evaluate_farm_wake_across_directions() {
        let pc = sample_turbine();
        let d = pc.spec.rotor_diameter_m;
        let layout = WindFarmLayout {
            turbines: vec![
                TurbineCoord { x_m: 0.0, y_m: 0.0 },
                TurbineCoord {
                    x_m: 6.0 * d,
                    y_m: 0.0,
                },
                TurbineCoord {
                    x_m: 0.0,
                    y_m: 6.0 * d,
                },
                TurbineCoord {
                    x_m: 6.0 * d,
                    y_m: 6.0 * d,
                },
            ],
            power_curve: pc,
            wake_spec: WakeModelSpec::default(),
        };
        let prepared = PreparedWindFarm::new(&layout)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let mut ws = WakeWorkspace::new(prepared.n_turbines());
        for dir in [0.0, 45.0, 135.0, 225.0, 270.0, 315.0] {
            for speed in [2.0, 5.5, 8.5, 12.0, 26.0] {
                let exact = evaluate_farm_wake(&layout, speed, dir, 1.19)
                    .ok()
                    .unwrap_or_else(|| unreachable!());
                let (gross, net) = prepared
                    .eval_hour_gross_net_kw(speed, dir, 1.19, &mut ws)
                    .ok()
                    .unwrap_or_else(|| unreachable!());
                assert!((gross - exact.gross_power_kw).abs() < 1e-10);
                assert!((net - exact.net_power_kw).abs() < 1e-10);
            }
        }
    }
}
