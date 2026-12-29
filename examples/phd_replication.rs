//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Pure zero-dependency Rust (`std` + `windsolar-core` only) runnable with:
//!
//! ```text
//! cargo run --release --example phd_replication
//! ```
//!
//! Executes three self-contained econometric and energy-finance studies:
//!
//! 1. **Part 1 — Monte Carlo Finite-Sample Bias, RMSE, Coverage & Power (Weibull MLE):**
//!    Evaluates safeguarded log-space Newton–Raphson 2-parameter Weibull MLE
//!    (`fit_weibull_mle`) across $n \in \{30, 100, 500, 2000, 8760\}$ ($M = 1{,}000$
//!    replications each), compares raw vs Ross (1996) bias-corrected $\hat{k}$,
//!    validates observed Fisher SEs against Monte Carlo SDs, checks Delta-method
//!    95% CI coverage for Mean Wind Power Density (full covariance vs naive
//!    diagonal-only SE), and plots finite-sample Wald power against $H_0: k = 2.00$
//!    (Rayleigh benchmark).
//! 2. **Part 2 — Dependent-Data Block-Bootstrap Persistence Diagnostic:**
//!    Simulates a persistent hourly AR(1) synoptic wind-price DGP ($\phi = 0.94$)
//!    and compares an oracle 30-year discounted NPV distribution against
//!    `bootstrap_site_risk` using naive i.i.d. ($\ell = 1$), diurnal ($\ell = 24$),
//!    weekly synoptic Circular Block ($\ell = 168$), and Stationary Block
//!    ($\bar{\ell} = 168$) resampling kernels.
//! 3. **Part 3 — Worked Empirical-Style Policy & Energy-Finance Exercise:**
//!    Runs a calibrated 4-site U.S. hybrid portfolio (35,040 site-hours) through
//!    `simulate_fleet_parallel` across four counterfactual regimes:
//!    (I) Low-VRE Baseline, (II) High-Solar Cannibalization (verifying the exact
//!    Hirth 2013 covariance identity), (III) Inverter Oversizing (DC/AC = 1.45),
//!    and (IV) Dense Wind Siting (5D vs 7D Jensen/Katic wake spacing).
//!
//! Prints structured console diagnostics and three publication-ready LaTeX
//! `booktabs` tables (`Table 1`, `Table 2`, `Table 3`) suitable for direct
//! inclusion in a working paper or dissertation appendix.

#![forbid(unsafe_code)]

use std::f64::consts::PI;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use windsolar_core::{
    economics::{bootstrap_site_risk, summarize_risk_quantiles},
    linalg::{ln_gamma, normal_inv_cdf},
    pipeline::simulate_fleet_parallel,
    wind::{fit_weibull_mle, weibull_mean_power_density, STD_AIR_DENSITY_KG_M3},
    ArrayGeometry, BivariateWelford, BootstrapConfig, BootstrapMethod, CalmHandling,
    DecompositionModel, FleetSimulationSummary, KahanSum, NewtonConfig, PowerCurve, PvSystemSpec,
    Result, SiteHourlySeries, SiteLocation, SiteSimulationInput, SiteTechnology,
    SolarPositionConfig, SplineBoundary, ThrustCurve, TurbineCoord, TurbineSpec, WakeModelSpec,
    WakeSuperposition, WelfordAccumulator, WindFarmLayout, WindsolarError, Xoshiro256PlusPlus,
};

// ============================================================================
// Part 1: Weibull MLE Finite-Sample Monte Carlo & Power Study
// ============================================================================

struct McDraw {
    k_hat: f64,
    k_corr: f64,
    c_hat: f64,
    se_k: f64,
    se_c: f64,
    cov_kc: f64,
    resid: f64,
    iters: usize,
}

struct McSampleRow {
    n: usize,
    reps: usize,
    bias_k: f64,
    bias_k_corr: f64,
    rmse_k: f64,
    mean_se_k: f64,
    mc_sd_k: f64,
    cov_k_95: f64,
    size_k_05: f64,
    rmse_c: f64,
    cov_c_95: f64,
    cov_w_full_95: f64,
    cov_w_diag_95: f64,
    mean_iters: f64,
}

/// Evaluates the exact partial derivatives $(\partial W/\partial k, \partial W/\partial c)$
/// of Weibull Mean Wind Power Density $W(k, c) = \frac{1}{2}\rho c^3 \Gamma(1 + 3/k)$.
///
/// The derivative $\partial W/\partial k$ uses a 4th-order central difference on
/// $\ln \Gamma(1 + 3/k)$ (exact to $\sim 10^{-13}$ relative error), avoiding any
/// external digamma dependency.
fn power_density_gradient(k: f64, c: f64, rho: f64) -> Result<(f64, f64, f64)> {
    let w = weibull_mean_power_density(k, c, rho)?;
    let dw_dc = 3.0 * w / c;

    let u = 1.0 + 3.0 / k;
    let h = 1e-4;
    let f_m2 = ln_gamma(u - 2.0 * h)?;
    let f_m1 = ln_gamma(u - h)?;
    let f_p1 = ln_gamma(u + h)?;
    let f_p2 = ln_gamma(u + 2.0 * h)?;
    let digamma_u = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h);
    let dw_dk = w * (-3.0 / (k * k)) * digamma_u;

    Ok((w, dw_dk, dw_dc))
}

fn run_part1_weibull_mc(
    true_k: f64,
    true_c: f64,
    rho: f64,
    sample_sizes: &[usize],
    reps: usize,
    z_975: f64,
    master_seed: u64,
) -> Result<(f64, Vec<McSampleRow>)> {
    let true_w = weibull_mean_power_density(true_k, true_c, rho)?;
    let newton_cfg = NewtonConfig::default();
    let mut rows = Vec::with_capacity(sample_sizes.len());

    let avail_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(8);

    for (s_idx, &n) in sample_sizes.iter().enumerate() {
        let n_threads = avail_threads.min(reps.max(1));
        let chunk = reps.div_ceil(n_threads);

        let chunk_outputs: Result<Vec<Vec<McDraw>>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk;
                if start >= reps {
                    break;
                }
                let end = (start + chunk).min(reps);
                handles.push(scope.spawn(move || -> Result<Vec<McDraw>> {
                    let mut local = Vec::with_capacity(end - start);
                    let mut speeds = vec![0.0_f64; n];
                    for r in start..end {
                        let stream_id = ((s_idx as u64) << 32) | (r as u64);
                        let mut rng =
                            Xoshiro256PlusPlus::from_seed_and_stream(master_seed, stream_id);
                        for v in &mut speeds {
                            *v = rng.sample_weibull(true_k, true_c)?;
                        }
                        let fit =
                            fit_weibull_mle(&speeds, CalmHandling::RejectNonPositive, &newton_cfg)?;
                        local.push(McDraw {
                            k_hat: fit.shape_k,
                            k_corr: fit.bias_corrected_k,
                            c_hat: fit.scale_c,
                            se_k: fit.std_err_k,
                            se_c: fit.std_err_c,
                            cov_kc: fit.cov_kc,
                            resid: fit.score_residual,
                            iters: fit.iterations,
                        });
                    }
                    Ok(local)
                }));
            }

            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                let res = h.join().map_err(|_| {
                    WindsolarError::IoError("Part 1 MC worker panicked".to_string())
                })?;
                collected.push(res?);
            }
            Ok(collected)
        });

        let mut wf_k = WelfordAccumulator::new();
        let mut wf_kc = WelfordAccumulator::new();
        let mut se_k_sum = KahanSum::new();
        let mut sq_err_k = KahanSum::new();
        let mut sq_err_c = KahanSum::new();
        let mut iter_sum = KahanSum::new();
        let mut cov_k_hits = 0_usize;
        let mut rej_k_hits = 0_usize;
        let mut cov_c_hits = 0_usize;
        let mut cov_w_full_hits = 0_usize;
        let mut cov_w_diag_hits = 0_usize;
        let mut max_residual = 0.0_f64;

        for chunk_vec in chunk_outputs? {
            for d in chunk_vec {
                let McDraw {
                    k_hat,
                    k_corr,
                    c_hat,
                    se_k,
                    se_c,
                    cov_kc,
                    resid,
                    iters,
                } = d;
                wf_k.push(k_hat);
                wf_kc.push(k_corr);
                se_k_sum.add(se_k);
                sq_err_k.add((k_hat - true_k).powi(2));
                sq_err_c.add((c_hat - true_c).powi(2));
                iter_sum.add(iters as f64);
                if resid > max_residual {
                    max_residual = resid;
                }

                let half_k = z_975 * se_k;
                if (true_k - k_hat).abs() <= half_k {
                    cov_k_hits += 1;
                } else {
                    rej_k_hits += 1;
                }
                if (true_c - c_hat).abs() <= z_975 * se_c {
                    cov_c_hits += 1;
                }

                let (w_hat, dw_dk, dw_dc) = power_density_gradient(k_hat, c_hat, rho)?;
                let var_w_diag = (dw_dk * se_k).powi(2) + (dw_dc * se_c).powi(2);
                let var_w_full = (var_w_diag + 2.0 * dw_dk * dw_dc * cov_kc).max(0.0);
                if (true_w - w_hat).abs() <= z_975 * var_w_full.sqrt() {
                    cov_w_full_hits += 1;
                }
                if (true_w - w_hat).abs() <= z_975 * var_w_diag.sqrt() {
                    cov_w_diag_hits += 1;
                }
            }
        }

        if max_residual >= 1e-10 {
            return Err(WindsolarError::ConvergenceFailed {
                algorithm: "Part 1 Weibull MLE",
                iterations: newton_cfg.max_iter,
                residual: max_residual,
            });
        }

        let m = reps as f64;
        let mean_k = wf_k.mean().unwrap_or(true_k);
        let mean_kc = wf_kc.mean().unwrap_or(true_k);
        let mc_sd_k = wf_k.sample_variance().unwrap_or(0.0).sqrt();

        rows.push(McSampleRow {
            n,
            reps,
            bias_k: mean_k - true_k,
            bias_k_corr: mean_kc - true_k,
            rmse_k: (sq_err_k.total() / m).sqrt(),
            mean_se_k: se_k_sum.total() / m,
            mc_sd_k,
            cov_k_95: (cov_k_hits as f64) / m,
            size_k_05: (rej_k_hits as f64) / m,
            rmse_c: (sq_err_c.total() / m).sqrt(),
            cov_c_95: (cov_c_hits as f64) / m,
            cov_w_full_95: (cov_w_full_hits as f64) / m,
            cov_w_diag_95: (cov_w_diag_hits as f64) / m,
            mean_iters: iter_sum.total() / m,
        });
    }

    Ok((true_w, rows))
}

fn run_part1_power_curve(
    k_null: f64,
    c_true: f64,
    sample_sizes: &[usize],
    deltas: &[f64],
    reps: usize,
    z_975: f64,
    master_seed: u64,
) -> Result<Vec<Vec<f64>>> {
    let newton_cfg = NewtonConfig::default();
    let avail_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(8);

    let mut matrix = Vec::with_capacity(deltas.len());
    for (d_idx, &delta) in deltas.iter().enumerate() {
        let k_dgp = k_null + delta;
        let mut row = Vec::with_capacity(sample_sizes.len());
        for (s_idx, &n) in sample_sizes.iter().enumerate() {
            let n_threads = avail_threads.min(reps.max(1));
            let chunk = reps.div_ceil(n_threads);
            let cell_seed = master_seed
                ^ ((d_idx as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03))
                ^ ((s_idx as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB));

            let rej_chunks: Result<Vec<usize>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let start = t * chunk;
                    if start >= reps {
                        break;
                    }
                    let end = (start + chunk).min(reps);
                    handles.push(scope.spawn(move || -> Result<usize> {
                        let mut rej = 0_usize;
                        let mut speeds = vec![0.0_f64; n];
                        for r in start..end {
                            let mut rng =
                                Xoshiro256PlusPlus::from_seed_and_stream(cell_seed, r as u64);
                            for v in &mut speeds {
                                *v = rng.sample_weibull(k_dgp, c_true)?;
                            }
                            let fit = fit_weibull_mle(
                                &speeds,
                                CalmHandling::RejectNonPositive,
                                &newton_cfg,
                            )?;
                            let z_stat = (fit.shape_k - k_null) / fit.std_err_k;
                            if z_stat.abs() > z_975 {
                                rej += 1;
                            }
                        }
                        Ok(rej)
                    }));
                }

                let mut counts = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| {
                        WindsolarError::IoError("Part 1 power worker panicked".to_string())
                    })??;
                    counts.push(res);
                }
                Ok(counts)
            });

            let total_rej: usize = rej_chunks?.into_iter().sum();
            row.push((total_rej as f64) / (reps as f64));
        }
        matrix.push(row);
    }
    Ok(matrix)
}

// ============================================================================
// Part 2: Dependent-Data Block-Bootstrap Persistence Diagnostic
// ============================================================================

struct PersistentBootstrapRow {
    label: &'static str,
    block_desc: &'static str,
    std_npv_m: f64,
    p50_npv_m: f64,
    p90_npv_m: f64,
    p99_npv_m: f64,
    p90_to_p50: f64,
    sd_ratio_to_oracle: f64,
}

/// Simulates one year (8,760 h) of a persistent synoptic wind-price process
/// where a latent AR(1) weather state ($\phi = 0.94$, stationary variance = 1,
/// half-life $\approx 11.2\text{ h}$, integrated autocorrelation time $\approx 32.3\text{ h}$)
/// jointly drives wind generation and wholesale scarcity prices.
fn simulate_persistent_year(
    rng: &mut Xoshiro256PlusPlus,
    capacity_mw: f64,
    phi: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n_hours = 8760_usize;
    let innov_sd = (1.0 - phi * phi).sqrt();
    let mut z = rng.sample_standard_normal();
    let mut gen_mw = Vec::with_capacity(n_hours);
    let mut price = Vec::with_capacity(n_hours);

    for h in 0..n_hours {
        z = phi * z + innov_sd * rng.sample_standard_normal();
        let doy = (h / 24) as f64;
        let hr = (h % 24) as f64;
        let seasonal = 0.55 - 0.14 * (2.0 * PI * (doy - 15.0) / 365.0).cos();
        let diurnal = 0.06 * (2.0 * PI * (hr - 2.0) / 24.0).cos();
        let cf = (seasonal + diurnal + 0.30 * z).clamp(0.0, 1.0);
        let p = 39.0 + 11.0 * ((hr - 18.0) * PI / 12.0).cos() - 6.0 * z
            + 3.5 * rng.sample_standard_normal();
        gen_mw.push(capacity_mw * cf);
        price.push(p);
    }
    (gen_mw, price)
}

fn run_part2_block_bootstrap_diagnostic(
    horizon_years: usize,
    discount_rate: f64,
    b_boot: usize,
    m_oracle: usize,
) -> Result<(f64, Vec<PersistentBootstrapRow>)> {
    let capacity_mw = 100.0_f64;
    let phi = 0.94_f64;

    // Discount factor weights w_y = (1 + r)^(-(y + 1)) for y = 0..horizon_years
    let year_weights: Vec<f64> = (0..horizon_years)
        .map(|y| (1.0 + discount_rate).powi(-((y + 1) as i32)))
        .collect();

    // True oracle distribution: independent 30-year paths from the persistent DGP
    let avail_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(8);
    let n_threads = avail_threads.min(m_oracle.max(1));
    let chunk = m_oracle.div_ceil(n_threads);

    let weights_ref = year_weights.as_slice();
    let oracle_chunks: Result<Vec<Vec<f64>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk;
            if start >= m_oracle {
                break;
            }
            let end = (start + chunk).min(m_oracle);
            handles.push(scope.spawn(move || -> Result<Vec<f64>> {
                let mut local = Vec::with_capacity(end - start);
                for rep in start..end {
                    let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(2026_0901, rep as u64);
                    let mut npv = KahanSum::new();
                    for &wy in weights_ref {
                        let (g, p) = simulate_persistent_year(&mut rng, capacity_mw, phi);
                        let mut rev_y = KahanSum::new();
                        for (&gi, &pi) in g.iter().zip(p.iter()) {
                            rev_y.add(gi * pi);
                        }
                        npv.add(wy * rev_y.total());
                    }
                    local.push(npv.total());
                }
                Ok(local)
            }));
        }
        let mut collected = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h.join().map_err(|_| {
                WindsolarError::IoError("Part 2 oracle worker panicked".to_string())
            })?;
            collected.push(res?);
        }
        Ok(collected)
    });

    let mut oracle_npvs = Vec::with_capacity(m_oracle);
    for c in oracle_chunks? {
        oracle_npvs.extend(c);
    }
    let oracle_q = summarize_risk_quantiles(&oracle_npvs)?;
    let oracle_sd_m = oracle_q.std_dev / 1e6;

    // Single observed 8,760-hour baseline realization for bootstrapping
    let mut obs_rng = Xoshiro256PlusPlus::from_seed_and_stream(2026_0999, 77);
    let (obs_gen, obs_price) = simulate_persistent_year(&mut obs_rng, capacity_mw, phi);
    let series = SiteHourlySeries {
        site_id: "SYNOPTIC-AR1-WND".to_string(),
        capacity_mw,
        generation_mw: obs_gen,
        price_usd_mwh: obs_price,
        dt_hours: 1.0,
    };

    let mut rows = Vec::with_capacity(5);
    rows.push(PersistentBootstrapRow {
        label: "True Persistent DGP (Oracle)",
        block_desc: "$\\phi=0.94$ exact",
        std_npv_m: oracle_sd_m,
        p50_npv_m: oracle_q.p50 / 1e6,
        p90_npv_m: oracle_q.p90 / 1e6,
        p99_npv_m: oracle_q.p99 / 1e6,
        p90_to_p50: oracle_q.p90 / oracle_q.p50,
        sd_ratio_to_oracle: 1.0,
    });

    let kernels: [(&'static str, &'static str, BootstrapMethod); 4] = [
        (
            "Naive i.i.d. CBB",
            "$\\ell = 1$ h",
            BootstrapMethod::CircularBlock { block_len_hours: 1 },
        ),
        (
            "Diurnal CBB",
            "$\\ell = 24$ h",
            BootstrapMethod::CircularBlock {
                block_len_hours: 24,
            },
        ),
        (
            "Synoptic Weekly CBB",
            "$\\ell = 168$ h",
            BootstrapMethod::CircularBlock {
                block_len_hours: 168,
            },
        ),
        (
            "Stationary Block",
            "$\\bar{\\ell} = 168$ h",
            BootstrapMethod::StationaryBlock {
                mean_block_len_hours: 168.0,
            },
        ),
    ];

    for (label, block_desc, method) in kernels {
        let cfg = BootstrapConfig {
            horizon_years,
            hours_per_year: 8760,
            n_replications: b_boot,
            method,
            discount_rate,
            annual_degradation_rate: 0.0,
            synchronize_sites: true,
            seed: 2026_0555,
            num_threads: None,
        };
        let res = bootstrap_site_risk(&series, &cfg, 0)?;
        let q = res.horizon_npv_risk;
        let sd_m = q.std_dev / 1e6;
        rows.push(PersistentBootstrapRow {
            label,
            block_desc,
            std_npv_m: sd_m,
            p50_npv_m: q.p50 / 1e6,
            p90_npv_m: q.p90 / 1e6,
            p99_npv_m: q.p99 / 1e6,
            p90_to_p50: res.p90_to_p50_ratio,
            sd_ratio_to_oracle: sd_m / oracle_sd_m,
        });
    }

    Ok((phi, rows))
}

// ============================================================================
// Part 3: Worked Empirical Policy & Energy-Finance Exercise (4-Site Fleet)
// ============================================================================

struct PolicyRegimeResult {
    regime_name: &'static str,
    fleet_cf: f64,
    capture_price: f64,
    value_factor: f64,
    pv_value_factor: f64,
    pv_clipped_mwh: f64,
    wind_wake_eff: f64,
    neg_lmp_hours: usize,
    curt_value_m: f64,
    port_p50_m: f64,
    port_p90_m: f64,
    div_benefit_m: f64,
    max_hirth_identity_err: f64,
}

fn build_iec_34mw_curve() -> Result<PowerCurve> {
    let spec = TurbineSpec {
        name: "IEC-3.4MW-130".to_string(),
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
        thrust_curve: ThrustCurve::Constant(0.80),
    };
    PowerCurve::from_spec(spec)
}

fn build_four_turbine_layout(pc: PowerCurve, spacing_d: f64) -> WindFarmLayout {
    let d = pc.spec.rotor_diameter_m;
    let dx = spacing_d * d;
    let dy = 3.5 * d;
    WindFarmLayout {
        turbines: vec![
            TurbineCoord { x_m: 0.0, y_m: 0.0 },
            TurbineCoord { x_m: dx, y_m: 0.0 },
            TurbineCoord { x_m: 0.0, y_m: dy },
            TurbineCoord { x_m: dx, y_m: dy },
        ],
        power_curve: pc,
        wake_spec: WakeModelSpec {
            wake_decay_k: 0.075,
            superposition: WakeSuperposition::QuadraticSum,
        },
    }
}

fn build_policy_fleet(
    high_solar_penetration: bool,
    pv_dc_ac_ratio: f64,
    wind_spacing_d: f64,
) -> Result<Vec<SiteSimulationInput>> {
    let n_hours = 8760_usize;
    let pc = build_iec_34mw_curve()?;

    // 4-site geographically diversified U.S. hybrid portfolio
    let specs: [(&str, f64, f64, f64, bool, f64, f64); 4] = [
        ("ERCOT-WEST-PV", 31.9973, -102.0779, 850.0, false, 1.95, 5.4),
        ("ERCOT-WEST-WND", 32.4709, -100.4059, 660.0, true, 2.25, 8.6),
        (
            "CAISO-MOJAVE-PV",
            35.0110,
            -115.4734,
            840.0,
            false,
            1.85,
            5.8,
        ),
        ("MISO-IOWA-WND", 42.0308, -93.6319, 290.0, true, 2.15, 8.1),
    ];

    let mut inputs = Vec::with_capacity(4);
    for (idx, &(site_id, lat, lon, elev, is_wind, wk, wc)) in specs.iter().enumerate() {
        let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(2026_1229, idx as u64);
        // Shared synoptic regional driver preserves realistic weather persistence
        let mut syn_rng = Xoshiro256PlusPlus::from_seed_and_stream(2026_7777, (idx % 2) as u64);
        let mut syn = 0.0_f64;

        let mut day_of_year = Vec::with_capacity(n_hours);
        let mut hour_utc = Vec::with_capacity(n_hours);
        let mut ghi_w_m2 = Vec::with_capacity(n_hours);
        let mut temp_air_c = Vec::with_capacity(n_hours);
        let mut wind_speed_m_s = Vec::with_capacity(n_hours);
        let mut wind_dir_deg = Vec::with_capacity(n_hours);
        let mut lmp_usd_mwh = Vec::with_capacity(n_hours);

        for h in 0..n_hours {
            syn = 0.90 * syn + (1.0 - 0.90 * 0.90_f64).sqrt() * syn_rng.sample_standard_normal();
            let doy = ((h / 24) % 365 + 1) as u16;
            let hr = (h % 24) as f64 + 0.5;
            let local_h = (hr + lon / 15.0).rem_euclid(24.0);
            let sun = ((local_h - 6.0) * PI / 12.0).sin().max(0.0);
            let season = 0.72 + 0.28 * (2.0 * PI * (f64::from(doy) - 80.0) / 365.0).sin();

            let ghi = 1080.0 * sun * season * (0.86 + 0.14 * rng.next_f64());
            let temp = if lat > 38.0 {
                7.5 + 14.5 * season + 5.5 * sun
            } else {
                18.0 + 12.5 * season + 6.5 * sun
            };
            let diurnal_wind = 1.0 - 0.16 * sun;
            let synoptic_wind_mult = (1.0 + 0.16 * syn).clamp(0.45, 1.75);
            let ws = (rng.sample_weibull(wk, wc)? * diurnal_wind * synoptic_wind_mult).max(0.2);
            // Prevailing westerly flow aligns with the row axis (dx) to expose wake losses
            let wd = (270.0 + 28.0 * rng.sample_standard_normal()).rem_euclid(360.0);

            // Structural wholesale LMP: Low-VRE flat vs High-Solar duck curve with negative hours
            let lmp = if high_solar_penetration {
                let evening_ramp = 28.0 * ((local_h - 19.5) * PI / 12.0).cos();
                let midday_cannib = -0.056 * ghi;
                44.0 + evening_ramp + midday_cannib - 2.5 * syn + 5.0 * rng.sample_standard_normal()
            } else {
                38.0 + 11.0 * ((local_h - 16.0) * PI / 12.0).cos() - 0.004 * ghi - 1.5 * syn
                    + 4.5 * rng.sample_standard_normal()
            };

            day_of_year.push(doy);
            hour_utc.push(hr);
            ghi_w_m2.push(ghi);
            temp_air_c.push(temp);
            wind_speed_m_s.push(ws);
            wind_dir_deg.push(wd);
            lmp_usd_mwh.push(lmp);
        }

        let technology = if is_wind {
            SiteTechnology::WindFarm {
                layout: build_four_turbine_layout(pc.clone(), wind_spacing_d),
                anemometer_height_m: 10.0,
                shear_alpha: 1.0 / 7.0,
                calm_handling: CalmHandling::RejectNonPositive,
                weibull_newton: NewtonConfig::default(),
            }
        } else {
            SiteTechnology::SolarPv {
                spec: PvSystemSpec {
                    dc_capacity_kw: 100_000.0 * pv_dc_ac_ratio,
                    dc_ac_ratio: pv_dc_ac_ratio,
                    array_geometry: ArrayGeometry {
                        tilt_deg: lat.min(35.0),
                        azimuth_deg: 180.0,
                        albedo: 0.2,
                    },
                    ..PvSystemSpec::default()
                },
                pos_config: SolarPositionConfig::default(),
                decomp_model: DecompositionModel::Erbs,
            }
        };

        inputs.push(SiteSimulationInput {
            site_id: site_id.to_string(),
            location: SiteLocation {
                latitude_deg: lat,
                longitude_deg: lon,
                elevation_m: elev,
                pressure_pa: None,
            },
            technology,
            day_of_year,
            hour_utc,
            ghi_w_m2,
            temp_air_c,
            wind_speed_m_s,
            wind_dir_deg,
            lmp_usd_mwh,
        });
    }
    Ok(inputs)
}

/// Checks the exact Hirth (2013) covariance decomposition identity:
/// $\text{VF} = 1 + \rho(G, p)\,(\sigma_G/\bar{G})\,(\sigma_p/\bar{p})$
/// using population moments via `BivariateWelford`.
fn verify_hirth_identity(gen_mw: &[f64], lmp: &[f64], reported_vf: f64) -> f64 {
    let mut bv = BivariateWelford::new();
    for (&g, &p) in gen_mw.iter().zip(lmp.iter()) {
        bv.push(g, p);
    }
    let mu_g = bv.mean_x().unwrap_or(1.0);
    let mu_p = bv.mean_y().unwrap_or(1.0);
    let sd_g = bv.population_variance_x().unwrap_or(0.0).sqrt();
    let sd_p = bv.population_variance_y().unwrap_or(0.0).sqrt();
    let rho = bv.correlation();
    let rhs = 1.0 + rho * (sd_g / mu_g) * (sd_p / mu_p);
    (reported_vf - rhs).abs()
}

fn summarize_regime(
    regime_name: &'static str,
    inputs: &[SiteSimulationInput],
    summary: &FleetSimulationSummary,
) -> Result<PolicyRegimeResult> {
    let mut sum_price_mean = KahanSum::new();
    let mut pv_gen = KahanSum::new();
    let mut pv_rev = KahanSum::new();
    let mut pv_base_w = KahanSum::new();
    let mut pv_clip = KahanSum::new();
    let mut wind_eff_sum = KahanSum::new();
    let mut wind_count = 0_usize;
    let mut total_neg_hrs = 0_usize;
    let mut total_curt_usd = KahanSum::new();
    let mut max_hirth_err = 0.0_f64;

    for (idx, site) in summary.sites.iter().enumerate() {
        let m = site.market_metrics;
        sum_price_mean.add(m.baseload_price_usd_mwh);
        total_neg_hrs += m.negative_price_hours;
        total_curt_usd.add(m.curtailed_revenue_delta_usd);

        if let Some(vf) = m.value_factor {
            let err = verify_hirth_identity(&site.generation_mw, &inputs[idx].lmp_usd_mwh, vf);
            if err > max_hirth_err {
                max_hirth_err = err;
            }
        }

        if site.weibull_fit.is_some() {
            wind_eff_sum.add(site.mean_array_efficiency);
            wind_count += 1;
        } else {
            pv_gen.add(m.total_generation_mwh);
            pv_rev.add(m.total_revenue_usd);
            pv_base_w.add(m.total_generation_mwh * m.baseload_price_usd_mwh);
            pv_clip.add(site.total_clipped_mwh);
        }
    }

    let baseload = sum_price_mean.total() / (summary.sites.len() as f64);
    let vf = summary.fleet_capture_price_usd_mwh / baseload;
    let pv_vf = if pv_base_w.total() > 0.0 {
        pv_rev.total() / pv_base_w.total()
    } else {
        1.0
    };
    let pq = summary.portfolio_risk.portfolio_npv_risk;
    if !(pq.p99 <= pq.p90 && pq.p90 <= pq.p50 && pq.p50 <= pq.p10) {
        return Err(WindsolarError::InvalidInput {
            field: "portfolio_npv_risk",
            reason: "exceedance quantile ordering violated".to_string(),
        });
    }

    Ok(PolicyRegimeResult {
        regime_name,
        fleet_cf: summary.fleet_capacity_factor,
        capture_price: summary.fleet_capture_price_usd_mwh,
        value_factor: vf,
        pv_value_factor: pv_vf,
        pv_clipped_mwh: pv_clip.total(),
        wind_wake_eff: if wind_count > 0 {
            wind_eff_sum.total() / (wind_count as f64)
        } else {
            1.0
        },
        neg_lmp_hours: total_neg_hrs,
        curt_value_m: total_curt_usd.total() / 1e6,
        port_p50_m: pq.p50 / 1e6,
        port_p90_m: pq.p90 / 1e6,
        div_benefit_m: summary.portfolio_risk.diversification_benefit_p90_usd / 1e6,
        max_hirth_identity_err: max_hirth_err,
    })
}

fn run_part3_policy_exercise() -> Result<(Vec<PolicyRegimeResult>, f64, f64, f64)> {
    let boot_cfg = BootstrapConfig {
        horizon_years: 30,
        hours_per_year: 8760,
        n_replications: 500,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 168,
        },
        discount_rate: 0.06,
        annual_degradation_rate: 0.005,
        synchronize_sites: true,
        seed: 2026_1229,
        num_threads: None,
    };

    let regimes: [(&'static str, bool, f64, f64); 4] = [
        ("I. Low-VRE Baseline (7D, 1.20)", false, 1.20, 7.0),
        ("II. High-Solar Cannib. (7D, 1.20)", true, 1.20, 7.0),
        ("III. Inverter Oversize (7D, 1.45)", true, 1.45, 7.0),
        ("IV. Dense Wind Wake (5D, 1.20)", true, 1.20, 5.0),
    ];

    let mut results = Vec::with_capacity(4);
    let mut ercot_pv_metrics = (0.0_f64, 0.0_f64, 0.0_f64);

    for (r_idx, &(name, high_solar, dc_ac, spacing_d)) in regimes.iter().enumerate() {
        let inputs = build_policy_fleet(high_solar, dc_ac, spacing_d)?;
        let summary = simulate_fleet_parallel(&inputs, &boot_cfg)?;
        let row = summarize_regime(name, &inputs, &summary)?;
        if r_idx == 1 {
            // Capture ERCOT-WEST-PV decomposition details under high solar penetration
            let m = summary.sites[0].market_metrics;
            ercot_pv_metrics = (
                m.gen_price_correlation,
                m.profile_cost_usd_mwh,
                m.value_factor.unwrap_or(1.0),
            );
        }
        results.push(row);
    }

    Ok((
        results,
        ercot_pv_metrics.0,
        ercot_pv_metrics.1,
        ercot_pv_metrics.2,
    ))
}

// ============================================================================
// Publication-Ready LaTeX Table Printers (booktabs)
// ============================================================================

fn print_latex_table1(true_k: f64, true_c: f64, true_w: f64, rows: &[McSampleRow]) {
    println!("% --- LaTeX Table 1: Weibull MLE Finite-Sample Properties ---");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\small");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance of 2-Parameter Weibull MLE ($k_0 = {true_k:.2}$, $c_0 = {true_c:.2}$ m/s, $W_0 = {true_w:.1}$ W/m$^2$, $M = {}$ replications).}}",
        rows[0].reps
    );
    println!(r"\label{{tab:weibull_mc}}");
    println!(r"\begin{{tabular}}{{rrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"$n$ & Bias($\hat{{k}}$) & Bias($\hat{{k}}_{{\mathrm{{Ross}}}}$) & RMSE($\hat{{k}}$) & $\overline{{\mathrm{{SE}}}}(\hat{{k}})$ / SD & Cov$_{{95}}(\hat{{k}})$ & Size$_{{0.05}}$ & Cov$_{{95}}(W_{{\mathrm{{full}}}})$ & Cov$_{{95}}(W_{{\mathrm{{diag}}}})$ \\"
    );
    println!(r"\midrule");
    for r in rows {
        println!(
            r"{} & {:+.4} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\",
            r.n,
            r.bias_k,
            r.bias_k_corr,
            r.rmse_k,
            r.mean_se_k / r.mc_sd_k,
            r.cov_k_95,
            r.size_k_05,
            r.cov_w_full_95,
            r.cov_w_diag_95
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(
        r"\vspace{{2pt}}\par\raggedright\footnotesize Notes: $\hat{{k}}_{{\mathrm{{Ross}}}} = \hat{{k}}(n-2)/(n-0.68)$ applies the Ross (1996) small-sample bias correction. $W_{{\mathrm{{full}}}}$ propagates the full observed Fisher covariance including $\widehat{{\mathrm{{Cov}}}}(\hat{{k}},\hat{{c}})$; $W_{{\mathrm{{diag}}}}$ omits the off-diagonal term."
    );
    println!(r"\end{{table}}");
    println!();
}

fn print_latex_table2(sample_sizes: &[usize], deltas: &[f64], power: &[Vec<f64>], reps: usize) {
    println!("% --- LaTeX Table 2: Wald Test Empirical Size & Power (H0: k = 2.00) ---");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\small");
    println!(
        r"\caption{{Two-Sided Wald Test Empirical Size ($\delta = 0$) and Power against the Rayleigh Benchmark ($H_0: k = 2.00$, $\alpha = 0.05$, $M = {reps}$ replications).}}"
    );
    println!(r"\label{{tab:weibull_power}}");
    println!(r"\begin{{tabular}}{{rrrr}}");
    println!(r"\toprule");
    println!(
        r"Alternative $\delta = k - 2.00$ & $n = {}$ & $n = {}$ & $n = {}$ \\",
        sample_sizes[0], sample_sizes[1], sample_sizes[2]
    );
    println!(r"\midrule");
    for (i, &delta) in deltas.iter().enumerate() {
        println!(
            r"{:+.2} & {:.3} & {:.3} & {:.3} \\",
            delta, power[i][0], power[i][1], power[i][2]
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\end{{table}}");
    println!();
}

fn print_latex_table3(
    phi: f64,
    boot_rows: &[PersistentBootstrapRow],
    regimes: &[PolicyRegimeResult],
) {
    println!(
        "% --- LaTeX Table 3: Empirical Policy Counterfactuals & Block-Bootstrap Diagnostic ---"
    );
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\small");
    println!(
        r"\caption{{Worked Energy-Finance Exercise: Portfolio Policy Counterfactuals and Persistent AR(1) Block-Bootstrap Diagnostic (30-year NPV, $r = 6\%$).}}"
    );
    println!(r"\label{{tab:policy_and_bootstrap}}");
    println!(r"\begin{{tabular}}{{lrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel A: 4-Site Hybrid Portfolio Counterfactuals (35,040 site-hours, $B = 500$, CBB $\ell = 168$ h)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Regime & CF & $p_{{\mathrm{{cap}}}}$ & VF & $\eta_{{\mathrm{{wake}}}}$ & P50 (\$M) & P90 (\$M) & Div. (\$M) \\"
    );
    println!(r"\midrule");
    for r in regimes {
        println!(
            r"{} & {:.3} & {:.2} & {:.3} & {:.3} & {:.2} & {:.2} & {:+.2} \\",
            r.regime_name,
            r.fleet_cf,
            r.capture_price,
            r.value_factor,
            r.wind_wake_eff,
            r.port_p50_m,
            r.port_p90_m,
            r.div_benefit_m
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel B: Dependent-Data Block-Bootstrap Diagnostic (AR(1) $\phi = {phi:.2}$, $T = 8{{,}}760$ h, $B = 1{{,}}000$)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Resampling Kernel & Block & SD (\$M) & SD/Oracle & P50 (\$M) & P90 (\$M) & P99 (\$M) & P90/P50 \\"
    );
    println!(r"\midrule");
    for r in boot_rows {
        println!(
            r"{} & {} & {:.2} & {:.2} & {:.2} & {:.2} & {:.2} & {:.4} \\",
            r.label,
            r.block_desc,
            r.std_npv_m,
            r.sd_ratio_to_oracle,
            r.p50_npv_m,
            r.p90_npv_m,
            r.p99_npv_m,
            r.p90_to_p50
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(
        r"\vspace{{2pt}}\par\raggedright\footnotesize Notes: P90 denotes project-finance 90\% exceedance ($q_{{0.10}}$), so $\mathrm{{P99}} \le \mathrm{{P90}} \le \mathrm{{P50}}$. Div.\ is $\mathrm{{NPV}}_{{\mathrm{{port,P90}}}} - \sum_s \mathrm{{NPV}}_{{s,\mathrm{{P90}}}}$ under synchronized resampling."
    );
    println!(r"\end{{table}}");
}

// ============================================================================
// Main Orchestrator & Self-Checks
// ============================================================================

fn run() -> Result<()> {
    let t_start = Instant::now();
    let z_975 = normal_inv_cdf(0.975)?;

    println!("=========================================================================");
    println!("  windsolar-rs | PhD Empirical Replication & Monte Carlo Power Study");
    println!("=========================================================================\n");

    // --- PART 1 ---
    let true_k = 2.15_f64;
    let true_c = 8.40_f64;
    let rho = STD_AIR_DENSITY_KG_M3;
    let sample_sizes = [30_usize, 100, 500, 2000, 8760];
    let mc_reps = 1000_usize;

    let t1 = Instant::now();
    let (true_w, mc_rows) = run_part1_weibull_mc(
        true_k,
        true_c,
        rho,
        &sample_sizes,
        mc_reps,
        z_975,
        2026_0101,
    )?;
    println!(
        "[Part 1A] Weibull MLE Finite-Sample Study ({mc_reps} reps x {} sizes) finished in {:.2} ms",
        sample_sizes.len(),
        t1.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "  True parameters: k0={true_k:.2}, c0={true_c:.2} m/s, W0={true_w:.3} W/m^2, z_0.975={z_975:.6}"
    );
    println!(
        "  {:>6} | {:>8} | {:>8} | {:>7} | {:>7} | {:>6} | {:>6} | {:>7} | {:>7} | {:>5}",
        "n",
        "bias(k)",
        "bias(kR)",
        "RMSE(k)",
        "RMSE(c)",
        "Cov_k",
        "Cov_c",
        "Cov_Wf",
        "Cov_Wd",
        "iters"
    );
    for r in &mc_rows {
        println!(
            "  {:>6} | {:>+8.4} | {:>+8.4} | {:>7.4} | {:>7.4} | {:>6.3} | {:>6.3} | {:>7.3} | {:>7.3} | {:>5.2}",
            r.n, r.bias_k, r.bias_k_corr, r.rmse_k, r.rmse_c, r.cov_k_95, r.cov_c_95, r.cov_w_full_95, r.cov_w_diag_95, r.mean_iters
        );
    }
    println!();

    // Verify large-sample coverage sanity check (n = 8760: Monte Carlo SE ~ 0.0069)
    let large = &mc_rows[mc_rows.len() - 1];
    if (large.cov_k_95 - 0.95).abs() > 0.035 || (large.cov_w_full_95 - 0.95).abs() > 0.035 {
        return Err(WindsolarError::InvalidInput {
            field: "coverage_check",
            reason: format!(
                "large-sample 95% coverage drifted: k={:.3}, W_full={:.3}",
                large.cov_k_95, large.cov_w_full_95
            ),
        });
    }

    // Part 1B: Wald power against Rayleigh benchmark (H0: k = 2.00)
    let pow_sizes = [100_usize, 500, 2000];
    let deltas = [0.00_f64, 0.05, 0.10, 0.15, 0.25, 0.40];
    let pow_reps = 1000_usize;

    let t1b = Instant::now();
    let power_mat = run_part1_power_curve(
        2.00, true_c, &pow_sizes, &deltas, pow_reps, z_975, 2026_0202,
    )?;
    println!(
        "[Part 1B] Wald Power Study vs H0: k = 2.00 ({pow_reps} reps/cell) finished in {:.2} ms",
        t1b.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "  {:>7} | {:>8} | {:>8} | {:>8}",
        "delta", "n=100", "n=500", "n=2000"
    );
    for (i, &delta) in deltas.iter().enumerate() {
        println!(
            "  {:>+7.2} | {:>8.3} | {:>8.3} | {:>8.3}",
            delta, power_mat[i][0], power_mat[i][1], power_mat[i][2]
        );
    }
    // Check power exceeds 0.95 at largest alternative delta = 0.40, n = 2000 and size near 0.05
    if (power_mat[0][2] - 0.05).abs() > 0.03 {
        return Err(WindsolarError::InvalidInput {
            field: "size_check",
            reason: format!(
                "empirical size at delta=0, n=2000 out of bounds: {:.3}",
                power_mat[0][2]
            ),
        });
    }
    if power_mat[deltas.len() - 1][2] <= 0.95 {
        return Err(WindsolarError::InvalidInput {
            field: "power_check",
            reason: format!(
                "expected power > 0.95 at delta=0.40, n=2000, got {:.3}",
                power_mat[deltas.len() - 1][2]
            ),
        });
    }
    println!();

    // --- PART 2 ---
    let t2 = Instant::now();
    let (phi, boot_rows) = run_part2_block_bootstrap_diagnostic(30, 0.06, 1000, 400)?;
    println!(
        "[Part 2] Block-Bootstrap AR(1) Persistence Diagnostic (phi={phi:.2}) finished in {:.2} ms",
        t2.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "  {:>30} | {:>9} | {:>9} | {:>10} | {:>10} | {:>8}",
        "Kernel", "SD ($M)", "SD/Oracle", "P50 ($M)", "P90 ($M)", "P90/P50"
    );
    for r in &boot_rows {
        println!(
            "  {:>30} | {:>9.2} | {:>9.2} | {:>10.2} | {:>10.2} | {:>8.4}",
            r.label, r.std_npv_m, r.sd_ratio_to_oracle, r.p50_npv_m, r.p90_npv_m, r.p90_to_p50
        );
    }
    // Check that naive i.i.d. bootstrap substantially understates persistent NPV std dev
    if boot_rows[1].std_npv_m >= boot_rows[3].std_npv_m {
        return Err(WindsolarError::InvalidInput {
            field: "block_bootstrap_check",
            reason: "expected synoptic block bootstrap SD > naive i.i.d. SD".to_string(),
        });
    }
    println!();

    // --- PART 3 ---
    let t3 = Instant::now();
    let (regimes, ercot_rho, ercot_pc, ercot_vf) = run_part3_policy_exercise()?;
    println!(
        "[Part 3] 4-Site Hybrid Policy Exercise (4 regimes x 35,040 site-hrs) finished in {:.2} ms",
        t3.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "  ERCOT-WEST-PV (Regime II): corr(G,p)={ercot_rho:+.4}, profile_cost=${ercot_pc:.2}/MWh, VF={ercot_vf:.4}"
    );
    println!(
        "  {:>34} | {:>6} | {:>7} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>9}",
        "Regime", "CF", "P_cap", "VF", "PV_VF", "Wake", "ClipMWh", "Curt$M", "P90($M)", "HirthErr"
    );
    for r in &regimes {
        println!(
            "  {:>34} | {:>6.3} | {:>7.2} | {:>6.3} | {:>6.3} | {:>6.3} | {:>7.1} | {:>7.2} | {:>7.2} | {:>9.2e}",
            r.regime_name,
            r.fleet_cf,
            r.capture_price,
            r.value_factor,
            r.pv_value_factor,
            r.wind_wake_eff,
            r.pv_clipped_mwh,
            r.curt_value_m,
            r.port_p90_m,
            r.max_hirth_identity_err
        );
        if r.max_hirth_identity_err >= 1e-10 {
            return Err(WindsolarError::InvalidInput {
                field: "hirth_identity",
                reason: format!(
                    "Hirth (2013) identity mismatch ({:.3e}) in {}",
                    r.max_hirth_identity_err, r.regime_name
                ),
            });
        }
    }
    println!(
        "  Negative-LMP hours (fleet sum): Regime I = {}, Regime II = {}",
        regimes[0].neg_lmp_hours, regimes[1].neg_lmp_hours
    );
    println!(
        "  Total wall-clock runtime: {:.2} ms (all self-checks PASSED)\n",
        t_start.elapsed().as_secs_f64() * 1e3
    );

    // --- PUBLICATION-READY LATEX TABLES ---
    print_latex_table1(true_k, true_c, true_w, &mc_rows);
    print_latex_table2(&pow_sizes, &deltas, &power_mat, pow_reps);
    print_latex_table3(phi, &boot_rows, &regimes);

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
