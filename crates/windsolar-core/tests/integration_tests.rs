//! Comprehensive numerical, physical, statistical, invariance, edge-case,
//! and real-data integration tests for `windsolar-core`.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::path::Path;

use windsolar_core::economics::{
    bootstrap_portfolio_risk, bootstrap_site_risk, compute_market_metrics, quantile_type7_sorted,
    summarize_risk_quantiles, BootstrapConfig, BootstrapMethod, SiteHourlySeries,
};
use windsolar_core::io::{
    load_eia860_renewables, load_eia923_renewables, load_hourly_sites_columnar,
};
use windsolar_core::linalg::{
    chi2_cdf, cholesky_decompose, cholesky_solve, dot_unrolled4, erf, f_cdf, gamma,
    jacobi_eigen_symmetric, ln_gamma, log_sum_exp, lu_solve, normal_cdf, normal_inv_cdf,
    qr_least_squares, solve_tridiagonal, student_t_cdf, sum_unrolled4, CubicSpline, DenseMatrix,
    NewtonConfig, SplineBoundary, WelfordAccumulator,
};
use windsolar_core::pipeline::{simulate_fleet_parallel, SiteSimulationInput, SiteTechnology};
use windsolar_core::rng::Xoshiro256PlusPlus;
use windsolar_core::solar::{
    air_mass_kasten_young, decompose_disc, decompose_erbs, incidence_angle_modifier_physical,
    poa_hay_davies, pvwatts_dc_ac, simulate_solar_hour, solar_position, standard_pressure_pa,
    ArrayGeometry, DecompositionModel, ModuleType, PoaIrradiance, PvSystemSpec, RefractionModel,
    SiteLocation, SolarPositionConfig, SolarTimestamp, PVWATTS_INV_EFF_REF, SOLAR_CONSTANT_W_M2,
};
use windsolar_core::wind::{
    air_density_from_temp_pressure, circle_overlap_fraction, evaluate_farm_wake, fit_weibull_mle,
    jensen_single_deficit, shear_extrapolate, weibull_cdf, weibull_mean_power_density, weibull_pdf,
    CalmHandling, PowerCurve, ThrustCurve, TurbineCoord, TurbineSpec, WakeModelSpec,
    WakeSuperposition, WindFarmLayout, JENSEN_WAKE_DECAY_ONSHORE, STD_AIR_DENSITY_KG_M3,
};
use windsolar_core::WindsolarError;

fn build_turbine(boundary: SplineBoundary, thrust: ThrustCurve) -> PowerCurve {
    let spec = TurbineSpec {
        name: "IEC-3.4MW".to_string(),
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
        spline_boundary: boundary,
        thrust_curve: thrust,
    };
    PowerCurve::from_spec(spec)
        .ok()
        .unwrap_or_else(|| unreachable!())
}

fn weibull_log_likelihood_direct(speeds: &[f64], k: f64, c: f64) -> f64 {
    let n = speeds.len() as f64;
    let mut sum_ln_v = 0.0;
    let mut sum_vk = 0.0;
    for &v in speeds {
        sum_ln_v += v.ln();
        sum_vk += (v / c).powf(k);
    }
    n * (k.ln() - k * c.ln()) + (k - 1.0) * sum_ln_v - sum_vk
}

fn weibull_concentrated_ll(speeds: &[f64], k: f64) -> f64 {
    let n = speeds.len() as f64;
    let mut sum_vk = 0.0;
    for &v in speeds {
        sum_vk += v.powf(k);
    }
    let c_hat = (sum_vk / n).powf(1.0 / k);
    weibull_log_likelihood_direct(speeds, k, c_hat)
}

// ============================================================================
// 1. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (checked to <= 1e-10)
// ============================================================================

#[test]
fn closed_form_solar_equinox_and_air_mass_equations() {
    // At Prime Meridian (lon = 0), day 80 (vernal equinox ~March 21), compute exact hour_utc
    // corresponding to true solar noon (hour_angle = 0) and verify cos(zenith) = cos(lat - dec).
    let loc = SiteLocation {
        latitude_deg: 25.0,
        longitude_deg: 0.0,
        elevation_m: 0.0,
        pressure_pa: None,
    };
    let cfg = SolarPositionConfig {
        fractional_day_angle: false,
        ..SolarPositionConfig::default()
    };
    let probe = solar_position(
        &loc,
        SolarTimestamp {
            day_of_year: 80,
            hour_utc: 12.0,
        },
        &cfg,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    // True solar noon occurs when 60*hour_utc + EOT = 720 -> hour_utc = 12 - EOT/60
    let noon_utc = 12.0 - probe.equation_of_time_min / 60.0;
    let noon = solar_position(
        &loc,
        SolarTimestamp {
            day_of_year: 80,
            hour_utc: noon_utc,
        },
        &cfg,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(noon.hour_angle_rad.abs() < 1e-13);
    let expected_zenith = (25.0_f64.to_radians() - noon.declination_rad).abs();
    assert!((noon.zenith_rad - expected_zenith).abs() < 1e-12);
    assert!((noon.azimuth_deg - 180.0).abs() < 1e-10);

    // Kasten-Young (1989) closed-form check at zenith = 0 and 60 deg
    let am0 = air_mass_kasten_young(0.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let expected_am0 = 1.0 / (1.0 + 0.505_72 * 96.079_95_f64.powf(-1.6364));
    assert!((am0 - expected_am0).abs() < 1e-14);

    let am60 = air_mass_kasten_young(60.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let expected_am60 = 1.0 / (0.5 + 0.505_72 * (96.079_95_f64 - 60.0).powf(-1.6364));
    assert!((am60 - expected_am60).abs() < 1e-14);
}

#[test]
fn closed_form_hay_davies_poa_and_pvwatts_equations() {
    let loc = SiteLocation {
        latitude_deg: 33.4484,
        longitude_deg: -112.0740,
        elevation_m: 331.0,
        pressure_pa: None,
    };
    let ts = SolarTimestamp {
        day_of_year: 172,
        hour_utc: 19.5,
    };
    let pos = solar_position(&loc, ts, &SolarPositionConfig::default())
        .ok()
        .unwrap_or_else(|| unreachable!());
    let comp = decompose_erbs(920.0, pos.zenith_rad, pos.extraterrestrial_irradiance_w_m2)
        .ok()
        .unwrap_or_else(|| unreachable!());

    // Tilted pure isotropic sky (DNI = 0) + albedo closed form:
    let pure_diff = windsolar_core::solar::IrradianceComponents {
        ghi_w_m2: 300.0,
        dni_w_m2: 0.0,
        dhi_w_m2: 300.0,
        clearness_index: 0.25,
        diffuse_fraction: 1.0,
        beam_transmittance: 0.0,
    };
    let geom = ArrayGeometry {
        tilt_deg: 35.0,
        azimuth_deg: 180.0,
        albedo: 0.25,
    };
    let poa_diff = poa_hay_davies(&pure_diff, &pos, &geom)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let cos_b = 35.0_f64.to_radians().cos();
    let expected_sky = 300.0 * 0.5 * (1.0 + cos_b);
    let expected_gnd = 300.0 * 0.25 * 0.5 * (1.0 - cos_b);
    assert_eq!(poa_diff.anisotropy_index, 0.0);
    assert_eq!(poa_diff.poa_direct_w_m2, 0.0);
    assert!((poa_diff.poa_sky_diffuse_w_m2 - expected_sky).abs() < 1e-12);
    assert!((poa_diff.poa_ground_diffuse_w_m2 - expected_gnd).abs() < 1e-12);
    assert!((poa_diff.poa_global_w_m2 - (expected_sky + expected_gnd)).abs() < 1e-12);

    // PVWatts v5 exact calibration at zeta = 1.0 (inv_eff == inverter_eff_nom) and zeta < 1.0
    let poa_horiz = poa_hay_davies(
        &comp,
        &pos,
        &ArrayGeometry {
            tilt_deg: 0.0,
            azimuth_deg: 180.0,
            albedo: 0.2,
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!((poa_horiz.poa_global_w_m2 - 920.0).abs() < 1e-11);

    // At zeta = 0.5, Dobos Eq. 11 gives eta = (eff_nom / 0.9637) * (-0.0162*0.5 - 0.0059/0.5 + 0.9858)
    let spec = PvSystemSpec {
        dc_capacity_kw: 1000.0,
        dc_ac_ratio: 1.25, // p_ac0 = 800, p_dc0_inv = 800 / 0.96 = 833.333...
        inverter_eff_nom: 0.96,
        system_losses_frac: 0.0,
        temp_coeff_pdc: 0.0,
        apply_iam: false,
        ..PvSystemSpec::default()
    };
    let poa_half = PoaIrradiance {
        poa_global_w_m2: 1000.0 * (800.0 / 0.96) * 0.5 / 1000.0,
        poa_direct_w_m2: 1000.0 * (800.0 / 0.96) * 0.5 / 1000.0,
        poa_diffuse_w_m2: 0.0,
        poa_sky_diffuse_w_m2: 0.0,
        poa_ground_diffuse_w_m2: 0.0,
        angle_of_incidence_rad: 0.0,
        angle_of_incidence_deg: 0.0,
        anisotropy_index: 1.0,
        rb: 1.0,
    };
    let out_half = pvwatts_dc_ac(&poa_half, 25.0, 2.0, &spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let expected_eta = (0.96 / PVWATTS_INV_EFF_REF) * (-0.0162 * 0.5 - 0.0059 / 0.5 + 0.9858);
    assert!((out_half.inverter_efficiency - expected_eta).abs() < 1e-13);
    assert!((out_half.p_ac_kw - expected_eta * out_half.p_dc_after_losses_kw).abs() < 1e-12);
    assert_eq!(out_half.clipped_kw, 0.0);
}

#[test]
fn closed_form_weibull_exponential_and_rayleigh_identities() {
    // k = 1 (Exponential with mean c): PDF(v) = (1/c) exp(-v/c), CDF(v) = 1 - exp(-v/c)
    let c = 6.25;
    for &v in &[0.5, 2.0, 6.25, 15.0] {
        let pdf = weibull_pdf(v, 1.0, c).ok().unwrap_or(0.0);
        let cdf = weibull_cdf(v, 1.0, c).ok().unwrap_or(0.0);
        assert!((pdf - (-v / c).exp() / c).abs() < 1e-14);
        assert!((cdf - (1.0 - (-v / c).exp())).abs() < 1e-14);
    }

    // k = 2 (Rayleigh): hazard h(v) = f(v)/(1 - F(v)) = (k/c)(v/c)^(k-1)
    let k = 2.4;
    let c2 = 8.1;
    for &v in &[1.2, 4.5, 8.1, 14.0] {
        let pdf = weibull_pdf(v, k, c2).ok().unwrap_or(0.0);
        let cdf = weibull_cdf(v, k, c2).ok().unwrap_or(0.0);
        let hazard = pdf / (1.0 - cdf);
        let expected_hazard = (k / c2) * (v / c2).powf(k - 1.0);
        assert!((hazard - expected_hazard).abs() < 1e-12);
    }

    // Mean power density for k = 2 (Rayleigh): (1/2) * rho * c^3 * (3*sqrt(pi)/4)
    let mpd = weibull_mean_power_density(2.0, 8.0, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or(0.0);
    let exact_mpd = 0.5 * STD_AIR_DENSITY_KG_M3 * 512.0 * (0.75 * PI.sqrt());
    assert!((mpd - exact_mpd).abs() < 1e-11);
}

#[test]
fn closed_form_jensen_equal_circle_lens_and_three_turbine_wake() {
    // Symmetric lens of two equal circles of radius r = 65 at center separation d = 65:
    // A_overlap = 2 r^2 acos(d/(2r)) - (d/2)*sqrt(4r^2 - d^2)
    let r = 65.0;
    let d = 65.0;
    let frac = circle_overlap_fraction(r, r, d)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let expected_area =
        2.0 * r * r * (d / (2.0 * r)).acos() - 0.5 * d * (4.0 * r * r - d * d).sqrt();
    let expected_frac = expected_area / (PI * r * r);
    assert!((frac - expected_frac).abs() < 1e-13);

    // Three aligned turbines along +x (wind from West = 270 deg), constant CT = 0.8
    let pc = build_turbine(SplineBoundary::Natural, ThrustCurve::Constant(0.8));
    let r0 = 0.5 * pc.spec.rotor_diameter_m;
    let kw = JENSEN_WAKE_DECAY_ONSHORE;
    let x = 6.0 * pc.spec.rotor_diameter_m;
    let layout_quad = WindFarmLayout {
        turbines: vec![
            TurbineCoord { x_m: 0.0, y_m: 0.0 },
            TurbineCoord { x_m: x, y_m: 0.0 },
            TurbineCoord {
                x_m: 2.0 * x,
                y_m: 0.0,
            },
        ],
        power_curve: pc.clone(),
        wake_spec: WakeModelSpec {
            wake_decay_k: kw,
            superposition: WakeSuperposition::QuadraticSum,
        },
    };
    let res = evaluate_farm_wake(&layout_quad, 9.0, 270.0, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let base = 1.0 - (1.0 - 0.8_f64).sqrt();
    let dv01 = base * (r0 / (r0 + kw * x)).powi(2);
    let dv02 = base * (r0 / (r0 + kw * 2.0 * x)).powi(2);
    let dv12 = dv01;
    let expected_t2_def = (dv02 * dv02 + dv12 * dv12).sqrt();
    assert_eq!(res.velocity_deficits[0], 0.0);
    assert!((res.velocity_deficits[1] - dv01).abs() < 1e-13);
    assert!((res.velocity_deficits[2] - expected_t2_def).abs() < 1e-13);
}

#[test]
fn closed_form_hirth_constant_price_and_quantiles() {
    let gen = vec![10.0, 40.0, 80.0, 20.0, 0.0, 50.0];
    let const_price = vec![55.0; 6];
    let m = compute_market_metrics(&gen, &const_price, 100.0, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((m.total_generation_mwh - 200.0).abs() < 1e-13);
    assert!((m.capacity_factor - 200.0 / 600.0).abs() < 1e-13);
    assert!((m.baseload_price_usd_mwh - 55.0).abs() < 1e-13);
    assert!((m.capture_price_usd_mwh - 55.0).abs() < 1e-13);
    assert!((m.value_factor.unwrap_or(0.0) - 1.0).abs() < 1e-13);
    assert!(m.profile_cost_usd_mwh.abs() < 1e-13);

    // Hyndman & Fan (1996) Type-7 quantile check + exact CVaR
    let data = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0];
    // n = 10 -> h = q * 9; for q = 0.10, h = 0.9 -> 0.1*10 + 0.9*20 = 19.0
    assert!((quantile_type7_sorted(&data, 0.10).ok().unwrap_or(0.0) - 19.0).abs() < 1e-13);
    assert!((quantile_type7_sorted(&data, 0.50).ok().unwrap_or(0.0) - 55.0).abs() < 1e-13);
    let rq = summarize_risk_quantiles(&data)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((rq.p90 - 19.0).abs() < 1e-13);
    assert!((rq.p50 - 55.0).abs() < 1e-13);
    assert!((rq.cvar_p90 - 10.0).abs() < 1e-13);
}

#[test]
fn closed_form_linear_algebra_splines_and_special_functions() {
    // 1. LU, Cholesky, QR least squares, Tridiagonal, and Jacobi eigendecomposition
    let a = DenseMatrix::from_vec(3, 3, vec![4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 5.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    let x_true = [2.0, -1.0, 3.0];
    let b = a.matvec(&x_true).ok().unwrap_or_else(|| unreachable!());
    let x_lu = lu_solve(&a, &b).ok().unwrap_or_else(|| unreachable!());
    let x_chol = cholesky_solve(&a, &b)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let x_qr = qr_least_squares(&a, &b)
        .ok()
        .unwrap_or_else(|| unreachable!());
    for i in 0..3 {
        assert!((x_lu[i] - x_true[i]).abs() < 1e-13);
        assert!((x_chol[i] - x_true[i]).abs() < 1e-13);
        assert!((x_qr[i] - x_true[i]).abs() < 1e-13);
    }

    // Overdetermined QR exact orthogonal projection check: A^T (A x - b) = 0
    let a_rect =
        DenseMatrix::from_vec(5, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0])
            .ok()
            .unwrap_or_else(|| unreachable!());
    let y_rect = [2.1, 3.9, 6.2, 7.8, 10.1];
    let beta = qr_least_squares(&a_rect, &y_rect)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let fit = a_rect.matvec(&beta).ok().unwrap_or_else(|| unreachable!());
    let resid: Vec<f64> = fit.iter().zip(y_rect.iter()).map(|(f, y)| f - y).collect();
    let at_r = a_rect
        .transpose()
        .ok()
        .unwrap_or_else(|| unreachable!())
        .matvec(&resid)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(at_r[0].abs() < 1e-12 && at_r[1].abs() < 1e-12);

    // Jacobi eigendecomposition A * v_j = lambda_j * v_j and V^T * V = I
    let (evals, evecs) = jacobi_eigen_symmetric(&a)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let vt = evecs.transpose().ok().unwrap_or_else(|| unreachable!());
    let vtv = vt.matmul(&evecs).ok().unwrap_or_else(|| unreachable!());
    for (i, &eval_i) in evals.iter().enumerate().take(3) {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((vtv.get(i, j).ok().unwrap_or(9.0) - expected).abs() < 1e-12);
        }
        let col = [
            evecs.get(0, i).ok().unwrap_or(0.0),
            evecs.get(1, i).ok().unwrap_or(0.0),
            evecs.get(2, i).ok().unwrap_or(0.0),
        ];
        let av = a.matvec(&col).ok().unwrap_or_else(|| unreachable!());
        for r in 0..3 {
            assert!((av[r] - eval_i * col[r]).abs() < 1e-12);
        }
    }

    // 2. Special function closed forms: Cauchy t_1 CDF, chi2(2) exponential CDF, F-reciprocity
    for &t in &[-2.5, -1.0, 0.0, 1.0, 3.0] {
        let cdf = student_t_cdf(t, 1.0).ok().unwrap_or(0.0);
        let expected = 0.5 + t.atan() / PI;
        assert!((cdf - expected).abs() < 1e-12);
    }
    for &x in &[0.5, 2.0, 6.0] {
        let c2 = chi2_cdf(x, 2.0).ok().unwrap_or(0.0);
        assert!((c2 - (1.0 - (-0.5 * x).exp())).abs() < 1e-13);
    }
    // F reciprocity: F_{d1, d2}(x) = 1 - F_{d2, d1}(1/x)
    let f1 = f_cdf(2.35, 5.0, 12.0).ok().unwrap_or(0.0);
    let f2 = 1.0 - f_cdf(1.0 / 2.35, 12.0, 5.0).ok().unwrap_or(0.0);
    assert!((f1 - f2).abs() < 1e-12);

    // Normal CDF <-> InvCDF round-trip across interior and tails + erf relation
    for &p in &[1e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-6] {
        let z = normal_inv_cdf(p).ok().unwrap_or(0.0);
        let p_back = normal_cdf(z).ok().unwrap_or(-1.0);
        assert!((p_back - p).abs() < 1e-12, "p={p}, p_back={p_back}");
    }
    let e1 = erf(1.5).ok().unwrap_or(0.0);
    let phi = normal_cdf(1.5 * std::f64::consts::SQRT_2)
        .ok()
        .unwrap_or(0.0);
    assert!((0.5 * (1.0 + e1) - phi).abs() < 1e-13);

    // Cubic spline C^0/C^1/C^2 continuity at every interior knot + polynomial reproduction
    let xk = [0.0, 0.7, 1.9, 3.1, 5.0];
    let yk: Vec<f64> = xk
        .iter()
        .map(|&x| 2.0 * x * x * x - 3.0 * x + 1.0)
        .collect();
    let sp = CubicSpline::fit(&xk, &yk, SplineBoundary::NotAKnot)
        .ok()
        .unwrap_or_else(|| unreachable!());
    for &x in &[0.3, 1.2, 2.5, 4.4] {
        let exact = 2.0 * x * x * x - 3.0 * x + 1.0;
        let exact_d1 = 6.0 * x * x - 3.0;
        let exact_d2 = 12.0 * x;
        assert!((sp.eval(x).ok().unwrap_or(0.0) - exact).abs() < 1e-11);
        assert!((sp.eval_derivative(x).ok().unwrap_or(0.0) - exact_d1).abs() < 1e-11);
        assert!((sp.eval_second_derivative(x).ok().unwrap_or(0.0) - exact_d2).abs() < 1e-11);
    }
    for (idx, &knot) in xk.iter().enumerate().take(xk.len() - 1).skip(1) {
        let eps = 1e-11;
        let d1 = sp.eval_derivative(knot).ok().unwrap_or(0.0);
        let d2 = sp.eval_second_derivative(knot).ok().unwrap_or(0.0);
        assert!((sp.eval(knot).ok().unwrap_or(0.0) - yk[idx]).abs() < 1e-12);
        assert!(
            ((sp.eval(knot + eps).ok().unwrap_or(0.0) - sp.eval(knot - eps).ok().unwrap_or(0.0))
                - 2.0 * eps * d1)
                .abs()
                < 1e-11
        );
        assert!(
            ((sp.eval_derivative(knot + eps).ok().unwrap_or(0.0)
                - sp.eval_derivative(knot - eps).ok().unwrap_or(0.0))
                - 2.0 * eps * d2)
                .abs()
                < 1e-10
        );
        assert!(
            (sp.eval_second_derivative(knot - eps).ok().unwrap_or(0.0)
                - sp.eval_second_derivative(knot + eps).ok().unwrap_or(0.0))
            .abs()
                < 1e-9
        );
    }
}

// ============================================================================
// 2. FINITE-DIFFERENCE VERIFICATION OF ANALYTICAL GRADIENTS & HESSIANS
// ============================================================================

#[test]
fn finite_difference_weibull_mle_gradient_and_fisher_hessian() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_0909);
    let n = 1500_usize;
    let mut speeds = Vec::with_capacity(n);
    for _ in 0..n {
        speeds.push(rng.sample_weibull(2.25, 8.75).ok().unwrap_or(1.0));
    }

    let fit = fit_weibull_mle(
        &speeds,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let k = fit.shape_k;
    let c = fit.scale_c;

    // Verify analytical MLE log-likelihood value matches direct formula
    let ll_hat = weibull_log_likelihood_direct(&speeds, k, c);
    assert!((ll_hat - fit.log_likelihood).abs() < 1e-10);

    // 1) Central finite-difference verification of zero gradient at (k_hat, c_hat)
    let hk = 1e-6 * k;
    let hc = 1e-6 * c;
    let grad_k_fd = (weibull_log_likelihood_direct(&speeds, k + hk, c)
        - weibull_log_likelihood_direct(&speeds, k - hk, c))
        / (2.0 * hk);
    let grad_c_fd = (weibull_log_likelihood_direct(&speeds, k, c + hc)
        - weibull_log_likelihood_direct(&speeds, k, c - hc))
        / (2.0 * hc);
    assert!(grad_k_fd.abs() < 1e-6, "grad_k_fd = {grad_k_fd}");
    assert!(grad_c_fd.abs() < 1e-6, "grad_c_fd = {grad_c_fd}");

    // 2) Central finite-difference verification of the full 2x2 Observed Fisher Information
    //    matrix I(k, c) = -Hessian(ell(k, c)), whose inverse gives std_err_k, std_err_c, cov_kc.
    //    Use h ~ eps^(1/4) * param for 2nd-order central differences to avoid f64 cancellation.
    let hk2 = 1e-4 * k;
    let hc2 = 1e-4 * c;
    let d2_kk = (weibull_log_likelihood_direct(&speeds, k + hk2, c) - 2.0 * ll_hat
        + weibull_log_likelihood_direct(&speeds, k - hk2, c))
        / (hk2 * hk2);
    let d2_cc = (weibull_log_likelihood_direct(&speeds, k, c + hc2) - 2.0 * ll_hat
        + weibull_log_likelihood_direct(&speeds, k, c - hc2))
        / (hc2 * hc2);
    let d2_kc = (weibull_log_likelihood_direct(&speeds, k + hk2, c + hc2)
        - weibull_log_likelihood_direct(&speeds, k + hk2, c - hc2)
        - weibull_log_likelihood_direct(&speeds, k - hk2, c + hc2)
        + weibull_log_likelihood_direct(&speeds, k - hk2, c - hc2))
        / (4.0 * hk2 * hc2);

    // Invert observed Fisher matrix I = -H via closed-form 2x2 inverse
    let i_kk_fd = -d2_kk;
    let i_cc_fd = -d2_cc;
    let i_kc_fd = -d2_kc;
    let det_fd = i_kk_fd * i_cc_fd - i_kc_fd * i_kc_fd;
    assert!(det_fd > 0.0);
    let se_k_fd = (i_cc_fd / det_fd).sqrt();
    let se_c_fd = (i_kk_fd / det_fd).sqrt();
    let cov_kc_fd = -i_kc_fd / det_fd;

    assert!(
        (fit.std_err_k - se_k_fd).abs() / se_k_fd < 1e-4,
        "se_k: {} vs fd {se_k_fd}",
        fit.std_err_k
    );
    assert!(
        (fit.std_err_c - se_c_fd).abs() / se_c_fd < 1e-4,
        "se_c: {} vs fd {se_c_fd}",
        fit.std_err_c
    );
    assert!(
        (fit.cov_kc - cov_kc_fd).abs() / cov_kc_fd.abs().max(1e-12) < 1e-4,
        "cov_kc: {} vs fd {cov_kc_fd}",
        fit.cov_kc
    );

    // 3) Concentrated profile log-likelihood score away from optimum: d/dk ell_c(k) = n * g(k)
    let k_test = 1.75;
    let h_prof = 1e-6;
    let dll_dk_fd = (weibull_concentrated_ll(&speeds, k_test + h_prof)
        - weibull_concentrated_ll(&speeds, k_test - h_prof))
        / (2.0 * h_prof);
    let sum_vk: f64 = speeds.iter().map(|v| v.powf(k_test)).sum();
    let sum_vk_lnv: f64 = speeds.iter().map(|v| v.powf(k_test) * v.ln()).sum();
    let mean_lnv: f64 = speeds.iter().map(|v| v.ln()).sum::<f64>() / (n as f64);
    let g_analytical = 1.0 / k_test + mean_lnv - sum_vk_lnv / sum_vk;
    let dll_dk_exact = (n as f64) * g_analytical;
    assert!(
        (dll_dk_fd - dll_dk_exact).abs() / dll_dk_exact.abs() < 1e-7,
        "concentrated score: {dll_dk_exact} vs fd {dll_dk_fd}"
    );
}

#[test]
fn finite_difference_cubic_spline_first_and_second_derivatives() {
    let x = [0.0, 1.5, 3.0, 5.0, 7.5, 10.0];
    let y = [0.0, 12.0, 85.0, 410.0, 1650.0, 3200.0];
    for boundary in [
        SplineBoundary::Natural,
        SplineBoundary::Clamped {
            left_slope: 5.0,
            right_slope: 120.0,
        },
        SplineBoundary::NotAKnot,
    ] {
        let sp = CubicSpline::fit(&x, &y, boundary)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let h = 1e-6;
        for &xi in &[0.8, 2.2, 4.1, 6.3, 8.7] {
            let d1_fd = (sp.eval(xi + h).ok().unwrap_or(0.0) - sp.eval(xi - h).ok().unwrap_or(0.0))
                / (2.0 * h);
            let d1_exact = sp.eval_derivative(xi).ok().unwrap_or(0.0);
            assert!(
                (d1_fd - d1_exact).abs() <= 1e-7 * (1.0 + d1_exact.abs()),
                "d1 mismatch at {xi}: {d1_exact} vs {d1_fd}"
            );

            let d2_fd = (sp.eval_derivative(xi + h).ok().unwrap_or(0.0)
                - sp.eval_derivative(xi - h).ok().unwrap_or(0.0))
                / (2.0 * h);
            let d2_exact = sp.eval_second_derivative(xi).ok().unwrap_or(0.0);
            assert!(
                (d2_fd - d2_exact).abs() <= 1e-6 * (1.0 + d2_exact.abs()),
                "d2 mismatch at {xi}: {d2_exact} vs {d2_fd}"
            );
        }
    }
}

#[test]
fn finite_difference_distribution_cdfs_and_pvwatts_sensitivities() {
    // 1. d/dz Phi(z) == standard normal PDF phi(z)
    let h = 1e-6;
    for &z in &[-2.3, -0.7, 0.0, 0.9, 2.1] {
        let fd = (normal_cdf(z + h).ok().unwrap_or(0.0) - normal_cdf(z - h).ok().unwrap_or(0.0))
            / (2.0 * h);
        let pdf = (-0.5 * z * z).exp() * FRAC_1_SQRT_2 / PI.sqrt();
        assert!((fd - pdf).abs() < 1e-9, "z={z}: fd={fd}, pdf={pdf}");
    }

    // 2. d/dv F_weibull(v; k, c) == f_weibull(v; k, c)
    for &v in &[1.5, 5.2, 9.8, 16.4] {
        let fd = (weibull_cdf(v + h, 2.15, 7.9).ok().unwrap_or(0.0)
            - weibull_cdf(v - h, 2.15, 7.9).ok().unwrap_or(0.0))
            / (2.0 * h);
        let pdf = weibull_pdf(v, 2.15, 7.9).ok().unwrap_or(0.0);
        assert!((fd - pdf).abs() < 1e-9, "v={v}: fd={fd}, pdf={pdf}");
    }

    // 3. PVWatts analytical thermal/DC sensitivity & zero-gradient under inverter clipping
    let spec = PvSystemSpec {
        dc_capacity_kw: 1200.0,
        dc_ac_ratio: 1.2, // p_ac0 = 1000 kW
        inverter_eff_nom: 0.96,
        system_losses_frac: 0.14,
        temp_coeff_pdc: -0.0047,
        apply_iam: false,
        ..PvSystemSpec::default()
    };
    let mk_poa = |g: f64| PoaIrradiance {
        poa_global_w_m2: g,
        poa_direct_w_m2: 0.8 * g,
        poa_diffuse_w_m2: 0.2 * g,
        poa_sky_diffuse_w_m2: 0.18 * g,
        poa_ground_diffuse_w_m2: 0.02 * g,
        angle_of_incidence_rad: 0.2,
        angle_of_incidence_deg: 0.2_f64.to_degrees(),
        anisotropy_index: 0.6,
        rb: 1.0,
    };
    let dt = 1e-5;
    let p_plus = pvwatts_dc_ac(&mk_poa(500.0), 25.0 + dt, 2.0, &spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let p_minus = pvwatts_dc_ac(&mk_poa(500.0), 25.0 - dt, 2.0, &spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let dp_dt_fd = (p_plus.p_dc_kw - p_minus.p_dc_kw) / (2.0 * dt);
    let dp_dt_exact = (500.0 / 1000.0) * spec.dc_capacity_kw * spec.temp_coeff_pdc;
    assert!((dp_dt_fd - dp_dt_exact).abs() < 1e-7);

    // In clipping regime (POA = 1200 W/m^2), dP_ac/dPOA == 0 and dP_clip/dPOA > 0
    let clip_p = pvwatts_dc_ac(&mk_poa(1200.0 + 1e-3), 20.0, 4.0, &spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let clip_m = pvwatts_dc_ac(&mk_poa(1200.0 - 1e-3), 20.0, 4.0, &spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((clip_p.p_ac_kw - clip_m.p_ac_kw).abs() < 1e-12);
    assert!(clip_p.clipped_kw > clip_m.clipped_kw);
}

// ============================================================================
// 3. MONTE CARLO UNBIASEDNESS & CONFIDENCE INTERVAL COVERAGE ON SYNTHETIC DGP
// ============================================================================

#[test]
fn monte_carlo_weibull_mle_unbiasedness_and_95_ci_coverage() {
    let true_k = 2.20;
    let true_c = 8.50;
    let n_sample = 400_usize;
    let m_reps = 400_usize;
    let z_95 = normal_inv_cdf(0.975).ok().unwrap_or(1.96);

    let mut wf_k = WelfordAccumulator::new();
    let mut wf_c = WelfordAccumulator::new();
    let mut cov_k = 0_usize;
    let mut cov_c = 0_usize;
    let mut speeds = vec![0.0_f64; n_sample];
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_1234);

    for _ in 0..m_reps {
        for slot in &mut speeds {
            *slot = rng.sample_weibull(true_k, true_c).ok().unwrap_or(1.0);
        }
        let fit = fit_weibull_mle(
            &speeds,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        wf_k.push(fit.shape_k);
        wf_c.push(fit.scale_c);
        if (fit.shape_k - true_k).abs() <= z_95 * fit.std_err_k {
            cov_k += 1;
        }
        if (fit.scale_c - true_c).abs() <= z_95 * fit.std_err_c {
            cov_c += 1;
        }
    }

    let mean_k = wf_k.mean().unwrap_or(0.0);
    let se_mc_k = (wf_k.sample_variance().unwrap_or(1.0) / (m_reps as f64)).sqrt();
    let mean_c = wf_c.mean().unwrap_or(0.0);
    let se_mc_c = (wf_c.sample_variance().unwrap_or(1.0) / (m_reps as f64)).sqrt();

    assert!(
        (mean_k - true_k).abs() < 4.0 * se_mc_k + 0.015,
        "MC mean_k={mean_k}, true={true_k}"
    );
    assert!(
        (mean_c - true_c).abs() < 4.0 * se_mc_c + 0.03,
        "MC mean_c={mean_c}, true={true_c}"
    );

    let rate_k = (cov_k as f64) / (m_reps as f64);
    let rate_c = (cov_c as f64) / (m_reps as f64);
    assert!(
        (0.91..=0.99).contains(&rate_k),
        "95% CI coverage for k out of range: {rate_k}"
    );
    assert!(
        (0.91..=0.99).contains(&rate_c),
        "95% CI coverage for c out of range: {rate_c}"
    );
}

#[test]
fn monte_carlo_ross_small_sample_bias_correction_and_samplers() {
    // Ross (1996) bias-corrected k reduces small-sample positive MLE bias for n = 25
    let true_k = 2.5;
    let true_c = 7.0;
    let mut wf_raw = WelfordAccumulator::new();
    let mut wf_bc = WelfordAccumulator::new();
    let mut rng = Xoshiro256PlusPlus::from_seed(884422);
    let mut buf = [0.0_f64; 25];

    for _ in 0..800 {
        for slot in &mut buf {
            *slot = rng.sample_weibull(true_k, true_c).ok().unwrap_or(1.0);
        }
        let fit = fit_weibull_mle(
            &buf,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        wf_raw.push(fit.shape_k);
        wf_bc.push(fit.bias_corrected_k);
    }
    let raw_bias = (wf_raw.mean().unwrap_or(0.0) - true_k).abs();
    let bc_bias = (wf_bc.mean().unwrap_or(0.0) - true_k).abs();
    assert!(
        bc_bias < raw_bias,
        "expected bias correction to reduce bias: bc_bias={bc_bias} vs raw_bias={raw_bias}"
    );

    // Beta, Student-t, and Dirichlet Monte Carlo moment checks
    let mut wf_beta = WelfordAccumulator::new();
    let mut wf_t = WelfordAccumulator::new();
    let mut wf_dir0 = WelfordAccumulator::new();
    for _ in 0..30_000 {
        wf_beta.push(rng.sample_beta(2.0, 5.0).ok().unwrap_or(0.0));
        wf_t.push(rng.sample_student_t(8.0).ok().unwrap_or(0.0));
        let d = rng
            .sample_dirichlet(&[2.0, 3.0, 5.0])
            .ok()
            .unwrap_or_default();
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        wf_dir0.push(d[0]);
    }
    // Beta(2, 5): mean = 2/7, var = 10 / (49 * 8)
    assert!((wf_beta.mean().unwrap_or(0.0) - 2.0 / 7.0).abs() < 0.005);
    assert!((wf_beta.sample_variance().unwrap_or(0.0) - 10.0 / 392.0).abs() < 0.003);
    // Student-t(8): mean = 0, var = 8/6 = 4/3
    assert!(wf_t.mean().unwrap_or(1.0).abs() < 0.03);
    assert!((wf_t.sample_variance().unwrap_or(0.0) - 4.0 / 3.0).abs() < 0.08);
    // Dirichlet(2,3,5): E[X_0] = 0.2
    assert!((wf_dir0.mean().unwrap_or(0.0) - 0.2).abs() < 0.005);
}

#[test]
fn monte_carlo_bootstrap_recovers_iid_dgp_mean_and_variance() {
    // Under IID draws of hourly generation/price, bootstrap annual revenue mean equals
    // baseline annual revenue and P50/P90/P99 converge cleanly.
    let mut rng = Xoshiro256PlusPlus::from_seed(771199);
    let n_hours = 8760_usize;
    let mut gen = Vec::with_capacity(n_hours);
    let mut price = Vec::with_capacity(n_hours);
    for _ in 0..n_hours {
        let g = 40.0 * rng.sample_beta(2.0, 3.0).ok().unwrap_or(0.4);
        let p = 50.0 + 10.0 * rng.sample_standard_normal();
        gen.push(g);
        price.push(p);
    }
    let site = SiteHourlySeries {
        site_id: "IID-DGP".to_string(),
        capacity_mw: 40.0,
        generation_mw: gen,
        price_usd_mwh: price,
        dt_hours: 1.0,
    };
    let cfg = BootstrapConfig {
        horizon_years: 1,
        hours_per_year: n_hours,
        n_replications: 1000,
        method: BootstrapMethod::CircularBlock { block_len_hours: 1 },
        discount_rate: 0.0,
        annual_degradation_rate: 0.0,
        synchronize_sites: true,
        seed: 9001,
        num_threads: Some(2),
    };
    let res = bootstrap_site_risk(&site, &cfg, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let base_rev = res.baseline_metrics.total_revenue_usd;
    let rel_err = (res.annual_revenue_risk.mean - base_rev).abs() / base_rev;
    assert!(rel_err < 1e-3, "bootstrap mean rel_err = {rel_err}");
    assert!(res.annual_revenue_risk.p99 < res.annual_revenue_risk.p90);
    assert!(res.annual_revenue_risk.p90 < res.annual_revenue_risk.p50);
    assert!(res.annual_revenue_risk.p50 < res.annual_revenue_risk.p10);
}

// ============================================================================
// 4. NUMERICAL INVARIANCE & MULTI-THREAD DETERMINISM TESTS
// ============================================================================

#[test]
fn invariance_weibull_mle_scaling_and_permutation() {
    let mut rng = Xoshiro256PlusPlus::from_seed(112233);
    let n = 1000;
    let mut speeds = Vec::with_capacity(n);
    for _ in 0..n {
        speeds.push(rng.sample_weibull(2.05, 7.8).ok().unwrap_or(1.0));
    }

    let base = fit_weibull_mle(
        &speeds,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    // Scale speeds by alpha = 3.75: k invariant, c scales by alpha
    let alpha = 3.75;
    let scaled: Vec<f64> = speeds.iter().map(|&v| v * alpha).collect();
    let fit_scaled = fit_weibull_mle(
        &scaled,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!((fit_scaled.shape_k - base.shape_k).abs() < 1e-12);
    assert!((fit_scaled.scale_c - alpha * base.scale_c).abs() < 1e-11);
    assert!((fit_scaled.std_err_k - base.std_err_k).abs() < 1e-12);
    assert!((fit_scaled.std_err_c - alpha * base.std_err_c).abs() < 1e-11);

    // Permute speeds via deterministic Fisher-Yates shuffle: all MLE outputs invariant
    let mut permuted = speeds;
    for i in (1..permuted.len()).rev() {
        let j = rng.next_usize_bounded(i + 1).ok().unwrap_or(0);
        permuted.swap(i, j);
    }
    let fit_perm = fit_weibull_mle(
        &permuted,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!((fit_perm.shape_k - base.shape_k).abs() < 1e-12);
    assert!((fit_perm.scale_c - base.scale_c).abs() < 1e-12);
    assert!((fit_perm.log_likelihood - base.log_likelihood).abs() < 1e-10);
}

#[test]
fn invariance_wind_wake_translation_rotation_and_turbine_permutation() {
    let pc = build_turbine(
        SplineBoundary::Natural,
        ThrustCurve::Tabulated {
            speeds_m_s: vec![3.0, 7.0, 11.0, 25.0],
            ct_values: vec![0.85, 0.80, 0.65, 0.15],
        },
    );
    let d = pc.spec.rotor_diameter_m;
    let coords = vec![
        TurbineCoord { x_m: 0.0, y_m: 0.0 },
        TurbineCoord {
            x_m: 5.0 * d,
            y_m: 1.0 * d,
        },
        TurbineCoord {
            x_m: 1.5 * d,
            y_m: 6.0 * d,
        },
        TurbineCoord {
            x_m: 6.5 * d,
            y_m: 7.0 * d,
        },
    ];
    let base_layout = WindFarmLayout {
        turbines: coords.clone(),
        power_curve: pc.clone(),
        wake_spec: WakeModelSpec::default(),
    };
    let wind_dir = 235.0;
    let base = evaluate_farm_wake(&base_layout, 8.7, wind_dir, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());

    // 1. Translation invariance
    let translated = WindFarmLayout {
        turbines: coords
            .iter()
            .map(|c| TurbineCoord {
                x_m: c.x_m + 12_345.0,
                y_m: c.y_m - 6_789.0,
            })
            .collect(),
        power_curve: pc.clone(),
        wake_spec: WakeModelSpec::default(),
    };
    let res_trans = evaluate_farm_wake(&translated, 8.7, wind_dir, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((res_trans.net_power_kw - base.net_power_kw).abs() < 1e-10);
    assert!((res_trans.array_efficiency - base.array_efficiency).abs() < 1e-12);

    // 2. Simultaneous clockwise rotation of coordinates and wind direction by theta = 37 deg
    let theta_deg = 37.0_f64;
    let theta = theta_deg.to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let rotated = WindFarmLayout {
        turbines: coords
            .iter()
            .map(|c| TurbineCoord {
                // Clockwise rotation in East-North matches increasing meteorological azimuth
                x_m: c.x_m * cos_t + c.y_m * sin_t,
                y_m: -c.x_m * sin_t + c.y_m * cos_t,
            })
            .collect(),
        power_curve: pc.clone(),
        wake_spec: WakeModelSpec::default(),
    };
    let res_rot = evaluate_farm_wake(
        &rotated,
        8.7,
        (wind_dir + theta_deg).rem_euclid(360.0),
        STD_AIR_DENSITY_KG_M3,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!((res_rot.net_power_kw - base.net_power_kw).abs() < 1e-10);
    assert!((res_rot.array_efficiency - base.array_efficiency).abs() < 1e-12);

    // 3. Turbine order permutation invariance
    let permuted = WindFarmLayout {
        turbines: vec![coords[3], coords[1], coords[0], coords[2]],
        power_curve: pc,
        wake_spec: WakeModelSpec::default(),
    };
    let res_perm = evaluate_farm_wake(&permuted, 8.7, wind_dir, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((res_perm.net_power_kw - base.net_power_kw).abs() < 1e-11);
    assert!((res_perm.array_efficiency - base.array_efficiency).abs() < 1e-13);
}

#[test]
fn invariance_economics_price_gen_scaling_and_row_permutation() {
    let mut rng = Xoshiro256PlusPlus::from_seed(445566);
    let n = 480_usize;
    let mut gen = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    for t in 0..n {
        gen.push(20.0 + 15.0 * ((t as f64) * 0.13).sin().max(0.0));
        price.push(42.0 + 12.0 * ((t as f64) * 0.07).cos());
    }
    let cap = 50.0;
    let base_m = compute_market_metrics(&gen, &price, cap, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());

    // Price scaling by alpha = 2.5
    let alpha_p = 2.5;
    let price_s: Vec<f64> = price.iter().map(|&p| p * alpha_p).collect();
    let m_ps = compute_market_metrics(&gen, &price_s, cap, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((m_ps.capacity_factor - base_m.capacity_factor).abs() < 1e-14);
    assert!((m_ps.capture_price_usd_mwh - alpha_p * base_m.capture_price_usd_mwh).abs() < 1e-12);
    assert!((m_ps.value_factor.unwrap_or(0.0) - base_m.value_factor.unwrap_or(0.0)).abs() < 1e-13);

    // Bootstrap price scaling invariance
    let site_base = SiteHourlySeries {
        site_id: "SCALE".to_string(),
        capacity_mw: cap,
        generation_mw: gen.clone(),
        price_usd_mwh: price.clone(),
        dt_hours: 1.0,
    };
    let site_ps = SiteHourlySeries {
        price_usd_mwh: price_s,
        ..site_base.clone()
    };
    let cfg = BootstrapConfig {
        horizon_years: 5,
        hours_per_year: n,
        n_replications: 160,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 24,
        },
        seed: 333,
        num_threads: Some(2),
        ..BootstrapConfig::default()
    };
    let r_base = bootstrap_site_risk(&site_base, &cfg, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let r_ps = bootstrap_site_risk(&site_ps, &cfg, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((r_ps.horizon_npv_risk.p90 - alpha_p * r_base.horizon_npv_risk.p90).abs() < 1e-6);
    assert!((r_ps.p90_to_p50_ratio - r_base.p90_to_p50_ratio).abs() < 1e-12);

    // Generation + capacity scaling by alpha_g = 3.0
    let alpha_g = 3.0;
    let gen_s: Vec<f64> = gen.iter().map(|&g| g * alpha_g).collect();
    let m_gs = compute_market_metrics(&gen_s, &price, cap * alpha_g, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((m_gs.capacity_factor - base_m.capacity_factor).abs() < 1e-14);
    assert!((m_gs.capture_price_usd_mwh - base_m.capture_price_usd_mwh).abs() < 1e-12);

    // Simultaneous row permutation invariance of compute_market_metrics
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize_bounded(i + 1).ok().unwrap_or(0);
        perm.swap(i, j);
    }
    let gen_p: Vec<f64> = perm.iter().map(|&i| gen[i]).collect();
    let price_p: Vec<f64> = perm.iter().map(|&i| price[i]).collect();
    let m_perm = compute_market_metrics(&gen_p, &price_p, cap, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((m_perm.total_generation_mwh - base_m.total_generation_mwh).abs() < 1e-11);
    assert!((m_perm.capture_price_usd_mwh - base_m.capture_price_usd_mwh).abs() < 1e-11);
    assert!((m_perm.gen_price_correlation - base_m.gen_price_correlation).abs() < 1e-12);
}

#[test]
fn multithread_bitwise_determinism_async_and_sync_portfolio() {
    let n = 480_usize;
    let mut sites = Vec::new();
    for s in 0..6 {
        let gen: Vec<f64> = (0..n)
            .map(|t| 15.0 + (s as f64) + 10.0 * (((t + s * 3) as f64) * 0.1).sin().max(0.0))
            .collect();
        let price: Vec<f64> = (0..n)
            .map(|t| 40.0 + 8.0 * ((t as f64) * 0.05).cos())
            .collect();
        sites.push(SiteHourlySeries {
            site_id: format!("DET-S{s}"),
            capacity_mw: 30.0,
            generation_mw: gen,
            price_usd_mwh: price,
            dt_hours: 1.0,
        });
    }

    for sync in [true, false] {
        let cfg1 = BootstrapConfig {
            horizon_years: 5,
            hours_per_year: n,
            n_replications: 150,
            method: BootstrapMethod::StationaryBlock {
                mean_block_len_hours: 24.0,
            },
            synchronize_sites: sync,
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
        assert_eq!(r1.site_results, r4.site_results);
    }
}

// ============================================================================
// 5. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS!)
// ============================================================================

#[test]
fn edge_cases_singular_collinear_and_rank_deficient_linalg_return_err() {
    // Singular 2x2 matrix in lu_solve
    let sing = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(matches!(
        lu_solve(&sing, &[3.0, 6.0]),
        Err(WindsolarError::SingularMatrix { .. })
    ));

    // Non-SPD matrix in cholesky_decompose / cholesky_solve
    let non_spd = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(matches!(
        cholesky_decompose(&non_spd),
        Err(WindsolarError::SingularMatrix { .. })
    ));
    assert!(cholesky_solve(&non_spd, &[1.0, 1.0]).is_err());

    // Collinear / rank-deficient rectangular matrix in qr_least_squares
    let rank_def = DenseMatrix::from_vec(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(matches!(
        qr_least_squares(&rank_def, &[1.0, 2.0, 3.0]),
        Err(WindsolarError::SingularMatrix { .. })
    ));

    // Underdetermined system (nrows < ncols)
    let underdet = DenseMatrix::from_vec(2, 3, vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(qr_least_squares(&underdet, &[1.0, 2.0]).is_err());

    // Non-symmetric matrix in jacobi_eigen_symmetric
    let asym = DenseMatrix::from_vec(2, 2, vec![1.0, 5.0, 0.0, 2.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(jacobi_eigen_symmetric(&asym).is_err());

    // Zero-pivot tridiagonal system
    assert!(matches!(
        solve_tridiagonal(&[1.0], &[0.0, 1.0], &[1.0], &[1.0, 1.0]),
        Err(WindsolarError::SingularMatrix { .. })
    ));
}

#[test]
fn edge_cases_nan_and_inf_rejection_across_all_modules() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Solar
        let bad_loc = SiteLocation {
            latitude_deg: bad,
            longitude_deg: 0.0,
            elevation_m: 0.0,
            pressure_pa: None,
        };
        assert!(solar_position(
            &bad_loc,
            SolarTimestamp {
                day_of_year: 1,
                hour_utc: 12.0
            },
            &SolarPositionConfig::default()
        )
        .is_err());
        assert!(decompose_erbs(bad, 0.5, SOLAR_CONSTANT_W_M2).is_err());
        assert!(decompose_disc(500.0, bad, SOLAR_CONSTANT_W_M2, Some(1.5)).is_err());

        // Wind
        assert!(fit_weibull_mle(
            &[4.0, bad, 6.0],
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default()
        )
        .is_err());
        assert!(weibull_pdf(bad, 2.0, 8.0).is_err());
        assert!(weibull_cdf(5.0, bad, 8.0).is_err());
        assert!(air_density_from_temp_pressure(bad, 101_325.0).is_err());
        assert!(shear_extrapolate(bad, 10.0, 100.0, 0.14).is_err());
        assert!(circle_overlap_fraction(65.0, 80.0, bad).is_err());

        // Economics
        assert!(compute_market_metrics(&[10.0, bad], &[30.0, 40.0], 50.0, 1.0).is_err());
        assert!(compute_market_metrics(&[10.0, 20.0], &[30.0, bad], 50.0, 1.0).is_err());
        assert!(summarize_risk_quantiles(&[1.0, bad, 3.0]).is_err());
        assert!(quantile_type7_sorted(&[1.0, 2.0], bad).is_err());

        // Linalg & special functions
        assert!(sum_unrolled4(&[1.0, bad]).is_err());
        assert!(dot_unrolled4(&[1.0, 2.0], &[1.0, bad]).is_err());
        assert!(log_sum_exp(&[1.0, bad]).is_err());
        assert!(gamma(bad).is_err());
        assert!(normal_cdf(bad).is_err());
        assert!(normal_inv_cdf(bad).is_err());
        assert!(
            CubicSpline::fit(&[0.0, 1.0, 2.0], &[0.0, bad, 2.0], SplineBoundary::Natural).is_err()
        );
    }
}

#[test]
fn edge_cases_tiny_n_constant_samples_and_coincident_turbines() {
    // Empty inputs
    assert!(matches!(
        fit_weibull_mle(
            &[],
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default()
        ),
        Err(WindsolarError::EmptySeries { .. })
    ));
    assert!(matches!(
        compute_market_metrics(&[], &[], 10.0, 1.0),
        Err(WindsolarError::EmptySeries { .. })
    ));
    assert!(matches!(
        bootstrap_portfolio_risk(&[], &BootstrapConfig::default()),
        Err(WindsolarError::EmptySeries { .. })
    ));
    assert!(matches!(
        summarize_risk_quantiles(&[]),
        Err(WindsolarError::EmptySeries { .. })
    ));
    assert!(matches!(
        simulate_fleet_parallel(&[], &BootstrapConfig::default()),
        Err(WindsolarError::EmptySeries { .. })
    ));

    // Tiny N = 1 and N = 2 for Weibull MLE
    assert!(fit_weibull_mle(
        &[6.5],
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default()
    )
    .is_err());
    let fit2 = fit_weibull_mle(
        &[4.0, 9.0],
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(fit2.shape_k.is_finite() && fit2.shape_k > 0.0);
    assert!(fit2.score_residual < 1e-12);

    // Constant wind speeds (degenerate k -> inf) must return clean Err, never panic
    assert!(fit_weibull_mle(
        &[7.5; 50],
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default()
    )
    .is_err());

    // Coincident turbines must return Err
    let pc = build_turbine(SplineBoundary::Natural, ThrustCurve::Constant(0.8));
    let dup_layout = WindFarmLayout {
        turbines: vec![
            TurbineCoord {
                x_m: 100.0,
                y_m: 200.0,
            },
            TurbineCoord {
                x_m: 100.0,
                y_m: 200.0,
            },
        ],
        power_curve: pc,
        wake_spec: WakeModelSpec::default(),
    };
    assert!(evaluate_farm_wake(&dup_layout, 8.0, 270.0, STD_AIR_DENSITY_KG_M3).is_err());

    // Non-monotonic spline knots and insufficient knots
    assert!(matches!(
        CubicSpline::fit(&[0.0, 2.0, 1.0], &[1.0, 2.0, 3.0], SplineBoundary::Natural),
        Err(WindsolarError::NotMonotonic { .. })
    ));
    assert!(CubicSpline::fit(&[0.0, 1.0], &[1.0, 2.0], SplineBoundary::Natural).is_err());
    assert!(
        CubicSpline::fit(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], SplineBoundary::NotAKnot).is_err()
    );
}

#[test]
fn edge_cases_extreme_parameters_and_boundary_constraints() {
    // Polar latitudes (+/- 90), antimeridian (+/- 180), leap day (366), hour_utc boundary
    for &lat in &[-90.0, 0.0, 90.0] {
        for &lon in &[-180.0, 180.0] {
            let loc = SiteLocation {
                latitude_deg: lat,
                longitude_deg: lon,
                elevation_m: 0.0,
                pressure_pa: None,
            };
            let pos = solar_position(
                &loc,
                SolarTimestamp {
                    day_of_year: 366,
                    hour_utc: 0.0,
                },
                &SolarPositionConfig::default(),
            )
            .ok()
            .unwrap_or_else(|| unreachable!());
            assert!(pos.zenith_deg.is_finite() && (0.0..=180.0).contains(&pos.zenith_deg));
            assert!(pos.azimuth_deg.is_finite() && (0.0..360.0).contains(&pos.azimuth_deg));
        }
    }

    // Invalid day_of_year and hour_utc bounds
    let loc_ok = SiteLocation {
        latitude_deg: 35.0,
        longitude_deg: -100.0,
        elevation_m: 100.0,
        pressure_pa: None,
    };
    assert!(solar_position(
        &loc_ok,
        SolarTimestamp {
            day_of_year: 0,
            hour_utc: 12.0
        },
        &SolarPositionConfig::default()
    )
    .is_err());
    assert!(solar_position(
        &loc_ok,
        SolarTimestamp {
            day_of_year: 367,
            hour_utc: 12.0
        },
        &SolarPositionConfig::default()
    )
    .is_err());
    assert!(solar_position(
        &loc_ok,
        SolarTimestamp {
            day_of_year: 100,
            hour_utc: 24.0
        },
        &SolarPositionConfig::default()
    )
    .is_err());

    // Extreme Weibull shape regimes (heavy-tailed k=0.45, peaked k=7.5)
    for &(k_true, c_true) in &[(0.45, 3.0), (7.5, 22.0)] {
        let mut rng = Xoshiro256PlusPlus::from_seed(5151);
        let mut speeds = Vec::with_capacity(2000);
        for _ in 0..2000 {
            speeds.push(rng.sample_weibull(k_true, c_true).ok().unwrap_or(1.0));
        }
        let fit = fit_weibull_mle(
            &speeds,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!(fit.score_residual < 1e-11);
        assert!((fit.shape_k - k_true).abs() < 4.0 * fit.std_err_k + 0.05);
    }

    // Zero baseload price -> value_factor is None; zero total generation -> Err
    let m_zero_p = compute_market_metrics(&[10.0, 20.0], &[-10.0, 10.0], 25.0, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(m_zero_p.value_factor.is_none());
    assert!(compute_market_metrics(&[0.0, 0.0], &[30.0, 40.0], 25.0, 1.0).is_err());

    // Bootstrap boundary validations
    let tiny_site = SiteHourlySeries {
        site_id: "TINY".to_string(),
        capacity_mw: 10.0,
        generation_mw: vec![5.0, 6.0, 7.0],
        price_usd_mwh: vec![30.0, 35.0, 40.0],
        dt_hours: 1.0,
    };
    let bad_disc = BootstrapConfig {
        discount_rate: -1.0,
        hours_per_year: 3,
        method: BootstrapMethod::CircularBlock { block_len_hours: 1 },
        ..BootstrapConfig::default()
    };
    assert!(bootstrap_site_risk(&tiny_site, &bad_disc, 0).is_err());

    let bad_blk = BootstrapConfig {
        hours_per_year: 3,
        method: BootstrapMethod::CircularBlock { block_len_hours: 4 },
        ..BootstrapConfig::default()
    };
    assert!(bootstrap_site_risk(&tiny_site, &bad_blk, 0).is_err());

    let bad_annual = BootstrapConfig {
        hours_per_year: 2,
        method: BootstrapMethod::AnnualCalendarBlock,
        ..BootstrapConfig::default()
    };
    assert!(bootstrap_site_risk(&tiny_site, &bad_annual, 0).is_err());
}

// ============================================================================
// 6. PRESERVED INTEGRATED PHYSICS, PIPELINE, IO & REAL EIA TESTS
// ============================================================================

#[test]
fn solar_geometry_refraction_iam_and_disc_erbs_consistency() {
    let loc = SiteLocation {
        latitude_deg: 39.742,
        longitude_deg: -105.178,
        elevation_m: 1829.0,
        pressure_pa: None,
    };
    let p_est = standard_pressure_pa(1829.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(p_est > 80_000.0 && p_est < 83_000.0);

    let ts = SolarTimestamp {
        day_of_year: 172,
        hour_utc: 19.0,
    };
    let pos_geom = solar_position(&loc, ts, &SolarPositionConfig::default())
        .ok()
        .unwrap_or_else(|| unreachable!());
    let pos_ref = solar_position(
        &loc,
        ts,
        &SolarPositionConfig {
            refraction: RefractionModel::Bennett,
            ambient_temp_c: 25.0,
            ..SolarPositionConfig::default()
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    assert!((pos_geom.zenith_deg - 16.3).abs() < 2.0);
    assert!(pos_ref.apparent_zenith_rad <= pos_geom.zenith_rad);
    assert!(pos_ref.apparent_zenith_rad > pos_geom.zenith_rad - 0.01);

    let am0 = air_mass_kasten_young(0.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!((am0 - 1.0).abs() < 1e-3);

    let erbs = decompose_erbs(
        980.0,
        pos_geom.zenith_rad,
        pos_geom.extraterrestrial_irradiance_w_m2,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let disc = decompose_disc(
        980.0,
        pos_geom.zenith_rad,
        pos_geom.extraterrestrial_irradiance_w_m2,
        pos_geom.air_mass_absolute,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    assert!(
        (erbs.dni_w_m2 * pos_geom.zenith_rad.cos() + erbs.dhi_w_m2 - erbs.ghi_w_m2).abs() < 1e-11
    );
    assert!(
        (disc.dni_w_m2 * pos_geom.zenith_rad.cos() + disc.dhi_w_m2 - disc.ghi_w_m2).abs() < 1e-11
    );
    assert!(erbs.dni_w_m2 > 500.0 && disc.dni_w_m2 > 500.0);

    let iam0 = incidence_angle_modifier_physical(0.0).ok().unwrap_or(-1.0);
    let iam45 = incidence_angle_modifier_physical(45.0_f64.to_radians())
        .ok()
        .unwrap_or(-1.0);
    let iam75 = incidence_angle_modifier_physical(75.0_f64.to_radians())
        .ok()
        .unwrap_or(-1.0);
    let iam90 = incidence_angle_modifier_physical(90.0_f64.to_radians())
        .ok()
        .unwrap_or(-1.0);
    assert!((iam0 - 1.0).abs() < 1e-15);
    assert!(iam45 < 1.0 && iam45 > 0.95);
    assert!(iam75 < iam45 && iam75 > 0.5);
    assert_eq!(iam90, 0.0);

    let spec_iam = PvSystemSpec {
        module_type: ModuleType::Premium,
        temp_coeff_pdc: ModuleType::Premium.temp_coeff_pdc(),
        apply_iam: true,
        array_geometry: ArrayGeometry {
            tilt_deg: 30.0,
            azimuth_deg: 180.0,
            albedo: 0.2,
        },
        ..PvSystemSpec::default()
    };
    let poa = poa_hay_davies(&erbs, &pos_geom, &spec_iam.array_geometry)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let pv = pvwatts_dc_ac(&poa, 28.0, 2.5, &spec_iam)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(pv.p_ac_kw > 0.0 && pv.p_ac_kw <= spec_iam.ac_capacity_kw());
    assert!(pv.cell_temp_c > pv.module_temp_c);
}

#[test]
fn wind_weibull_calm_censoring_splines_and_tabulated_wake() {
    let mut rng = Xoshiro256PlusPlus::from_seed(314159);
    let mut speeds = vec![0.0; 250];
    for _ in 0..4750 {
        speeds.push(rng.sample_weibull(1.9, 7.5).ok().unwrap_or(1.0));
    }
    assert!(fit_weibull_mle(
        &speeds,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default()
    )
    .is_err());

    let fit = fit_weibull_mle(
        &speeds,
        CalmHandling::CensoredCalmFraction { threshold: 0.05 },
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(fit.n_censored_calm >= 250);
    assert!(fit.score_residual < 1e-13);
    assert!(
        (fit.bias_corrected_k
            - fit.shape_k * ((fit.n_valid as f64 - 2.0) / (fit.n_valid as f64 - 0.68)))
            .abs()
            < 1e-14
    );

    let c1 = weibull_cdf(6.0, fit.shape_k, fit.scale_c)
        .ok()
        .unwrap_or(0.0);
    let c2 = weibull_cdf(6.0001, fit.shape_k, fit.scale_c)
        .ok()
        .unwrap_or(0.0);
    let p_mid = weibull_pdf(6.00005, fit.shape_k, fit.scale_c)
        .ok()
        .unwrap_or(0.0);
    assert!(((c2 - c1) / 0.0001 - p_mid).abs() < 1e-7);

    let rho = air_density_from_temp_pressure(15.0, 101_325.0)
        .ok()
        .unwrap_or(0.0);
    assert!((rho - 1.225).abs() < 5e-4);
    let vh = shear_extrapolate(6.0, 10.0, 100.0, 0.143)
        .ok()
        .unwrap_or(0.0);
    assert!(vh > 8.0 && vh < 8.6);

    let thrust = ThrustCurve::Tabulated {
        speeds_m_s: vec![3.0, 6.0, 10.0, 15.0, 25.0],
        ct_values: vec![0.85, 0.82, 0.72, 0.35, 0.10],
    };
    let pc_clamped = build_turbine(
        SplineBoundary::Clamped {
            left_slope: 120.0,
            right_slope: 0.0,
        },
        thrust.clone(),
    );
    let pc_nak = build_turbine(SplineBoundary::NotAKnot, thrust);
    assert_eq!(
        pc_clamped
            .eval_kw(2.5, STD_AIR_DENSITY_KG_M3)
            .ok()
            .unwrap_or(-1.0),
        0.0
    );
    assert_eq!(
        pc_clamped
            .eval_kw(26.0, STD_AIR_DENSITY_KG_M3)
            .ok()
            .unwrap_or(-1.0),
        0.0
    );
    assert!(
        (pc_nak
            .eval_kw(11.0, STD_AIR_DENSITY_KG_M3)
            .ok()
            .unwrap_or(0.0)
            - 3400.0)
            .abs()
            < 1e-9
    );

    assert_eq!(
        circle_overlap_fraction(65.0, 100.0, 200.0)
            .ok()
            .unwrap_or(-1.0),
        0.0
    );
    assert!(
        (circle_overlap_fraction(65.0, 100.0, 10.0)
            .ok()
            .unwrap_or(0.0)
            - 1.0)
            .abs()
            < 1e-14
    );
    assert_eq!(
        jensen_single_deficit(-100.0, 0.0, 65.0, 0.8, 0.075)
            .ok()
            .unwrap_or(-1.0),
        0.0
    );

    let turbines = vec![
        TurbineCoord { x_m: 0.0, y_m: 0.0 },
        TurbineCoord {
            x_m: 780.0,
            y_m: 0.0,
        },
        TurbineCoord {
            x_m: 1560.0,
            y_m: 0.0,
        },
    ];
    let lay_quad = WindFarmLayout {
        turbines: turbines.clone(),
        power_curve: pc_nak.clone(),
        wake_spec: WakeModelSpec {
            wake_decay_k: 0.075,
            superposition: WakeSuperposition::QuadraticSum,
        },
    };
    let lay_lin = WindFarmLayout {
        turbines,
        power_curve: pc_nak,
        wake_spec: WakeModelSpec {
            wake_decay_k: 0.075,
            superposition: WakeSuperposition::LinearSum,
        },
    };
    let r_quad = evaluate_farm_wake(&lay_quad, 8.0, 270.0, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let r_lin = evaluate_farm_wake(&lay_lin, 8.0, 270.0, STD_AIR_DENSITY_KG_M3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(r_lin.velocity_deficits[2] > r_quad.velocity_deficits[2]);
    assert!(r_lin.net_power_kw < r_quad.net_power_kw);
}

#[test]
fn bootstrap_all_four_methods_and_portfolio_diversification() {
    let n_hours = 1440;
    let mut gen_a = Vec::with_capacity(n_hours);
    let mut gen_b = Vec::with_capacity(n_hours);
    let mut price = Vec::with_capacity(n_hours);

    for t in 0..n_hours {
        let phase = (t as f64) * 2.0 * PI / 168.0;
        let ga = 30.0 + 25.0 * phase.sin();
        let gb = 30.0 - 25.0 * phase.sin();
        let p = 40.0 + 10.0 * (phase * 0.5).cos() - if t % 97 == 0 { 55.0 } else { 0.0 };
        gen_a.push(ga);
        gen_b.push(gb);
        price.push(p);
    }

    let m = compute_market_metrics(&gen_a, &price, 60.0, 1.0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(m.negative_price_hours > 0);
    assert!(m.curtailed_revenue_delta_usd > 0.0);

    let site_a = SiteHourlySeries {
        site_id: "A".to_string(),
        capacity_mw: 60.0,
        generation_mw: gen_a,
        price_usd_mwh: price.clone(),
        dt_hours: 1.0,
    };
    let site_b = SiteHourlySeries {
        site_id: "B".to_string(),
        capacity_mw: 60.0,
        generation_mw: gen_b,
        price_usd_mwh: price,
        dt_hours: 1.0,
    };

    for method in [
        BootstrapMethod::CircularBlock {
            block_len_hours: 24,
        },
        BootstrapMethod::MovingBlock {
            block_len_hours: 24,
        },
        BootstrapMethod::StationaryBlock {
            mean_block_len_hours: 24.0,
        },
        BootstrapMethod::AnnualCalendarBlock,
    ] {
        let cfg = BootstrapConfig {
            horizon_years: 10,
            hours_per_year: 720,
            n_replications: 200,
            method,
            synchronize_sites: true,
            seed: 777,
            num_threads: Some(2),
            ..BootstrapConfig::default()
        };
        let single = bootstrap_site_risk(&site_a, &cfg, 0)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(single.horizon_npv_risk.p99 <= single.horizon_npv_risk.p90);
        assert!(single.horizon_npv_risk.p90 <= single.horizon_npv_risk.p50);
        assert!(single.horizon_npv_risk.p50 <= single.horizon_npv_risk.p10);

        let port = bootstrap_portfolio_risk(&[site_a.clone(), site_b.clone()], &cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(
            port.diversification_benefit_p90_usd >= -1e-6,
            "method={method:?}, div={}",
            port.diversification_benefit_p90_usd
        );
    }
}

#[test]
fn fleet_parallel_pipeline_is_deterministic_across_solar_and_wind() {
    let pc = build_turbine(SplineBoundary::Natural, ThrustCurve::Constant(0.8));
    let n_hours = 240;
    let mut inputs = Vec::new();
    for s in 0..4 {
        let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(1001, s as u64);
        let mut doy = Vec::with_capacity(n_hours);
        let mut hr = Vec::with_capacity(n_hours);
        let mut ghi = Vec::with_capacity(n_hours);
        let mut temp = Vec::with_capacity(n_hours);
        let mut ws = Vec::with_capacity(n_hours);
        let mut wd = Vec::with_capacity(n_hours);
        let mut lmp = Vec::with_capacity(n_hours);
        for h in 0..n_hours {
            let d = (h / 24 + 150) as u16;
            let u = (h % 24) as f64 + 0.5;
            let sun = ((u - 12.0) * PI / 12.0).cos().max(0.0);
            doy.push(d);
            hr.push(u);
            ghi.push(850.0 * sun);
            temp.push(20.0 + 8.0 * sun);
            ws.push(rng.sample_weibull(2.2, 8.0).ok().unwrap_or(6.0));
            wd.push(360.0 * rng.next_f64());
            lmp.push(35.0 + 12.0 * (u * 0.25).sin());
        }
        let tech = if s % 2 == 0 {
            SiteTechnology::SolarPv {
                spec: PvSystemSpec::default(),
                pos_config: SolarPositionConfig::default(),
                decomp_model: DecompositionModel::Erbs,
            }
        } else {
            SiteTechnology::WindFarm {
                layout: WindFarmLayout {
                    turbines: vec![
                        TurbineCoord { x_m: 0.0, y_m: 0.0 },
                        TurbineCoord {
                            x_m: 800.0,
                            y_m: 0.0,
                        },
                    ],
                    power_curve: pc.clone(),
                    wake_spec: WakeModelSpec::default(),
                },
                anemometer_height_m: 10.0,
                shear_alpha: 0.143,
                calm_handling: CalmHandling::RejectNonPositive,
                weibull_newton: NewtonConfig::default(),
            }
        };
        inputs.push(SiteSimulationInput {
            site_id: format!("FLEET-{s}"),
            location: SiteLocation {
                latitude_deg: 35.0 + s as f64,
                longitude_deg: -100.0,
                elevation_m: 500.0,
                pressure_pa: None,
            },
            technology: tech,
            day_of_year: doy,
            hour_utc: hr,
            ghi_w_m2: ghi,
            temp_air_c: temp,
            wind_speed_m_s: ws,
            wind_dir_deg: wd,
            lmp_usd_mwh: lmp,
        });
    }

    let cfg1 = BootstrapConfig {
        horizon_years: 5,
        hours_per_year: n_hours,
        n_replications: 80,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 24,
        },
        synchronize_sites: true,
        seed: 555,
        num_threads: Some(1),
        ..BootstrapConfig::default()
    };
    let cfg4 = BootstrapConfig {
        num_threads: Some(4),
        ..cfg1
    };

    let s1 = simulate_fleet_parallel(&inputs, &cfg1)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let s4 = simulate_fleet_parallel(&inputs, &cfg4)
        .ok()
        .unwrap_or_else(|| unreachable!());

    assert_eq!(s1.num_sites, 4);
    assert_eq!(s1.total_site_hours, 4 * n_hours);
    assert_eq!(
        s1.portfolio_risk.portfolio_npv_risk,
        s4.portfolio_risk.portfolio_npv_risk
    );
    assert!(s1.sites[0].weibull_fit.is_none());
    assert!(s1.sites[1].weibull_fit.is_some());
    assert!(s1.sites[1].mean_array_efficiency <= 1.0 && s1.sites[1].mean_array_efficiency > 0.5);
}

#[test]
fn special_functions_and_splines_precision() {
    let lse = log_sum_exp(&[1000.0, 1000.0, 1000.0]).ok().unwrap_or(0.0);
    assert!((lse - (1000.0 + 3.0_f64.ln())).abs() < 1e-12);
    assert!((ln_gamma(10.0).ok().unwrap_or(0.0) - (362_880.0_f64).ln()).abs() < 1e-13);
    assert!((gamma(6.0).ok().unwrap_or(0.0) - 120.0).abs() < 1e-12);
    assert!((normal_cdf(0.0).ok().unwrap_or(-1.0) - 0.5).abs() < 1e-15);
    assert!((normal_inv_cdf(0.5).ok().unwrap_or(1.0)).abs() < 1e-15);
    assert!((student_t_cdf(0.0, 10.0).ok().unwrap_or(-1.0) - 0.5).abs() < 1e-15);
    assert!((chi2_cdf(3.841_458_820_694_124, 1.0).ok().unwrap_or(0.0) - 0.95).abs() < 1e-10);
    assert!((f_cdf(1.0, 10.0, 10.0).ok().unwrap_or(0.0) - 0.5).abs() < 1e-12);

    let sp = CubicSpline::fit(
        &[0.0, 1.0, 2.0, 3.0],
        &[0.0, 1.0, 4.0, 9.0],
        SplineBoundary::Clamped {
            left_slope: 0.0,
            right_slope: 6.0,
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    for &x in &[0.5, 1.5, 2.5] {
        assert!((sp.eval(x).ok().unwrap_or(0.0) - x * x).abs() < 1e-13);
        assert!((sp.eval_derivative(x).ok().unwrap_or(0.0) - 2.0 * x).abs() < 1e-13);
    }
}

#[test]
fn real_eia860_and_eia923_files_parse_cleanly_when_present() {
    let dir = std::env::var("REAL_DATA_DIR")
        .unwrap_or_else(|_| "/tmp/rust-econ-fleet/real_data".to_string());
    let p860 = Path::new(&dir).join("eia_form860_generators_real.csv");
    if p860.exists() {
        let gens = load_eia860_renewables(&p860)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(
            gens.len() > 500,
            "expected >500 EIA 860 wind/solar units, got {}",
            gens.len()
        );
        assert!(gens
            .iter()
            .all(|g| g.nameplate_mw > 0.0 && g.nameplate_mw.is_finite()));
    }
    let p923 = Path::new(&dir).join("eia_form923_gen_fuel_real.csv");
    if p923.exists() {
        let plants = load_eia923_renewables(&p923)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(
            plants.len() > 1000,
            "expected >1000 EIA 923 wind/solar plants, got {}",
            plants.len()
        );
        assert!(plants.iter().all(|p| p.annual_net_gen_mwh.is_finite()));
    }

    let hr = simulate_solar_hour(
        &SiteLocation {
            latitude_deg: 32.0,
            longitude_deg: -110.0,
            elevation_m: 700.0,
            pressure_pa: None,
        },
        SolarTimestamp {
            day_of_year: 100,
            hour_utc: 19.0,
        },
        800.0,
        26.0,
        2.0,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &PvSystemSpec::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(hr.pv.p_ac_kw > 0.0);
}

#[test]
fn unrolled_reductions_columnar_io_and_single_site_thread_determinism() {
    let a = [1.5, 2.25, -3.5, 4.75, 5.0, -0.5, 1.25];
    let b = [2.0, -1.0, 4.0, 0.5, -2.0, 6.0, 3.0];
    let exact_sum: f64 = a.iter().sum();
    let exact_dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    assert!((sum_unrolled4(&a).ok().unwrap_or(0.0) - exact_sum).abs() < 1e-14);
    assert!((dot_unrolled4(&a, &b).ok().unwrap_or(0.0) - exact_dot).abs() < 1e-14);

    let n = 480;
    let gen: Vec<f64> = (0..n)
        .map(|t| 15.0 + 10.0 * ((t as f64) * 0.1).sin().max(0.0))
        .collect();
    let price: Vec<f64> = (0..n)
        .map(|t| 40.0 + 8.0 * ((t as f64) * 0.05).cos())
        .collect();
    let series = SiteHourlySeries {
        site_id: "DET-1".to_string(),
        capacity_mw: 30.0,
        generation_mw: gen,
        price_usd_mwh: price,
        dt_hours: 1.0,
    };
    let cfg1 = BootstrapConfig {
        horizon_years: 5,
        hours_per_year: n,
        n_replications: 256,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 24,
        },
        seed: 999,
        num_threads: Some(1),
        ..BootstrapConfig::default()
    };
    let cfg4 = BootstrapConfig {
        num_threads: Some(4),
        ..cfg1
    };
    let r1 = bootstrap_site_risk(&series, &cfg1, 7)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let r4 = bootstrap_site_risk(&series, &cfg4, 7)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(r1.horizon_npv_risk, r4.horizon_npv_risk);

    let tmp_path = std::env::temp_dir().join("windsolar_columnar_test.csv");
    let csv = "site_id,year,day_of_year,hour_utc,latitude_deg,longitude_deg,elevation_m,ghi_w_m2,temp_air_c,wind_speed_m_s,wind_dir_deg,lmp_usd_mwh,technology\n\
               S1,2024,172,18.5,33.4,-112.1,330,910,35,3.2,260,44.5,solar\n\
               S1,2024,172,19.5,33.4,-112.1,330,940,36,3.5,265,42.0,solar\n\
               S2,2024,172,18.5,32.5,-100.4,660,820,30,8.4,270,38.0,wind\n";
    std::fs::write(&tmp_path, csv)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let cols = load_hourly_sites_columnar(&tmp_path)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0].site_id, "S1");
    assert_eq!(cols[0].day_of_year.len(), 2);
    assert_eq!(cols[0].technology.as_deref(), Some("solar"));
    assert_eq!(cols[1].site_id, "S2");
    assert_eq!(cols[1].technology.as_deref(), Some("wind"));
}

// ============================================================================
// 7. ADDITIONAL PROPERTY, MONOTONICITY, AND MODEL CONSISTENCY TESTS (30+ TOTAL)
// ============================================================================

#[test]
fn solar_iam_physical_reduces_poa_and_ac_when_off_normal() {
    let loc = SiteLocation {
        latitude_deg: 35.0,
        longitude_deg: -106.0,
        elevation_m: 1500.0,
        pressure_pa: None,
    };
    let ts = SolarTimestamp {
        day_of_year: 172,
        hour_utc: 16.0, // morning: non-zero AOI
    };
    let base_spec = PvSystemSpec {
        apply_iam: false,
        ..PvSystemSpec::default()
    };
    let iam_spec = PvSystemSpec {
        apply_iam: true,
        ..PvSystemSpec::default()
    };
    let r_no_iam = simulate_solar_hour(
        &loc,
        ts,
        700.0,
        25.0,
        3.0,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &base_spec,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let r_iam = simulate_solar_hour(
        &loc,
        ts,
        700.0,
        25.0,
        3.0,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &iam_spec,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(r_iam.pv.poa_effective_w_m2 <= r_no_iam.pv.poa_effective_w_m2);
    assert!(r_iam.pv.p_ac_kw <= r_no_iam.pv.p_ac_kw);
}

#[test]
fn solar_tilt_zero_equals_horizontal_ghi_for_both_erbs_and_disc() {
    let loc = SiteLocation {
        latitude_deg: 34.0,
        longitude_deg: -118.0,
        elevation_m: 100.0,
        pressure_pa: None,
    };
    let ts = SolarTimestamp {
        day_of_year: 195,
        hour_utc: 20.0,
    };
    let spec = PvSystemSpec {
        array_geometry: ArrayGeometry {
            tilt_deg: 0.0,
            azimuth_deg: 180.0,
            albedo: 0.25,
        },
        ..PvSystemSpec::default()
    };
    for model in [DecompositionModel::Erbs, DecompositionModel::Disc] {
        let res = simulate_solar_hour(
            &loc,
            ts,
            850.0,
            29.0,
            2.5,
            &SolarPositionConfig::default(),
            model,
            &spec,
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!((res.poa.poa_global_w_m2 - 850.0).abs() < 1e-10);
        assert_eq!(res.poa.poa_ground_diffuse_w_m2, 0.0);
    }
}

#[test]
fn wind_power_curve_air_density_scaling_and_cutout_envelope() {
    let pc = build_turbine(SplineBoundary::Natural, ThrustCurve::Constant(0.8));
    // Sub-cut-in and super-cut-out always yield 0.0 kW
    assert_eq!(
        pc.eval_kw(0.0, STD_AIR_DENSITY_KG_M3).ok().unwrap_or(-1.0),
        0.0
    );
    assert_eq!(
        pc.eval_kw(2.9, STD_AIR_DENSITY_KG_M3).ok().unwrap_or(-1.0),
        0.0
    );
    assert_eq!(
        pc.eval_kw(25.1, STD_AIR_DENSITY_KG_M3).ok().unwrap_or(-1.0),
        0.0
    );

    // Higher air density increases equivalent wind speed and raises sub-rated power
    let p_low_rho = pc.eval_kw(7.5, 1.05).ok().unwrap_or(0.0);
    let p_std_rho = pc.eval_kw(7.5, STD_AIR_DENSITY_KG_M3).ok().unwrap_or(0.0);
    let p_high_rho = pc.eval_kw(7.5, 1.35).ok().unwrap_or(0.0);
    assert!(p_low_rho < p_std_rho && p_std_rho < p_high_rho);
    assert!(p_high_rho <= pc.spec.rated_power_kw);
}

#[test]
fn wind_wake_decay_monotonicity_higher_kw_reduces_wake_loss() {
    let pc = build_turbine(SplineBoundary::Natural, ThrustCurve::Constant(0.8));
    let turbines = vec![
        TurbineCoord { x_m: 0.0, y_m: 0.0 },
        TurbineCoord {
            x_m: 780.0,
            y_m: 0.0,
        },
    ];
    let offshore = evaluate_farm_wake(
        &WindFarmLayout {
            turbines: turbines.clone(),
            power_curve: pc.clone(),
            wake_spec: WakeModelSpec {
                wake_decay_k: 0.04,
                superposition: WakeSuperposition::QuadraticSum,
            },
        },
        8.5,
        270.0,
        STD_AIR_DENSITY_KG_M3,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let onshore = evaluate_farm_wake(
        &WindFarmLayout {
            turbines,
            power_curve: pc,
            wake_spec: WakeModelSpec {
                wake_decay_k: 0.075,
                superposition: WakeSuperposition::QuadraticSum,
            },
        },
        8.5,
        270.0,
        STD_AIR_DENSITY_KG_M3,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    // Faster wake expansion (onshore k_w = 0.075) recovers velocity faster -> higher efficiency
    assert!(onshore.array_efficiency > offshore.array_efficiency);
    assert!(onshore.velocity_deficits[1] < offshore.velocity_deficits[1]);
}

#[test]
fn economics_discount_rate_and_degradation_monotonicity() {
    let n = 480_usize;
    let gen: Vec<f64> = (0..n)
        .map(|t| 20.0 + 10.0 * ((t as f64) * 0.1).sin().max(0.0))
        .collect();
    let price: Vec<f64> = (0..n)
        .map(|t| 45.0 + 5.0 * ((t as f64) * 0.05).cos())
        .collect();
    let site = SiteHourlySeries {
        site_id: "MONO".to_string(),
        capacity_mw: 35.0,
        generation_mw: gen,
        price_usd_mwh: price,
        dt_hours: 1.0,
    };
    let base_cfg = BootstrapConfig {
        horizon_years: 20,
        hours_per_year: n,
        n_replications: 120,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 24,
        },
        discount_rate: 0.05,
        annual_degradation_rate: 0.005,
        seed: 7788,
        num_threads: Some(2),
        ..BootstrapConfig::default()
    };
    let high_disc = BootstrapConfig {
        discount_rate: 0.09,
        ..base_cfg
    };
    let high_deg = BootstrapConfig {
        annual_degradation_rate: 0.015,
        ..base_cfg
    };
    let r_base = bootstrap_site_risk(&site, &base_cfg, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let r_disc = bootstrap_site_risk(&site, &high_disc, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let r_deg = bootstrap_site_risk(&site, &high_deg, 0)
        .ok()
        .unwrap_or_else(|| unreachable!());

    assert!(r_disc.horizon_npv_risk.p50 < r_base.horizon_npv_risk.p50);
    assert!(r_deg.horizon_npv_risk.p50 < r_base.horizon_npv_risk.p50);
    assert!(r_deg.capacity_factor_risk.p50 < r_base.capacity_factor_risk.p50);
}

#[test]
fn linalg_tridiagonal_and_dense_matrix_identities() {
    // Solve 4x4 Laplacian tridiagonal system: 2x_i - x_{i-1} - x_{i+1} = b_i
    let lower = [-1.0, -1.0, -1.0];
    let diag = [2.0, 2.0, 2.0, 2.0];
    let upper = [-1.0, -1.0, -1.0];
    let x_true = [1.0, 2.0, 4.0, 3.0];
    let rhs = [
        2.0 * x_true[0] - x_true[1],
        -x_true[0] + 2.0 * x_true[1] - x_true[2],
        -x_true[1] + 2.0 * x_true[2] - x_true[3],
        -x_true[2] + 2.0 * x_true[3],
    ];
    let x_sol = solve_tridiagonal(&lower, &diag, &upper, &rhs)
        .ok()
        .unwrap_or_else(|| unreachable!());
    for i in 0..4 {
        assert!((x_sol[i] - x_true[i]).abs() < 1e-13);
    }

    // Matrix identity & transpose involution: (A^T)^T == A and A * I == A
    let m = DenseMatrix::from_vec(2, 3, vec![1.0, -2.0, 3.5, 4.0, 0.5, -1.5])
        .ok()
        .unwrap_or_else(|| unreachable!());
    let m_tt = m
        .transpose()
        .ok()
        .unwrap_or_else(|| unreachable!())
        .transpose()
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(m, m_tt);
    let eye3 = DenseMatrix::identity(3)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(m.matmul(&eye3).ok().unwrap_or_else(|| unreachable!()), m);
}

#[test]
fn spline_linear_reproduction_across_all_boundary_conditions() {
    let x = [0.0, 2.0, 5.0, 9.0, 14.0];
    let y: Vec<f64> = x.iter().map(|&v| 3.5 * v - 7.0).collect();
    for boundary in [
        SplineBoundary::Natural,
        SplineBoundary::Clamped {
            left_slope: 3.5,
            right_slope: 3.5,
        },
        SplineBoundary::NotAKnot,
    ] {
        let sp = CubicSpline::fit(&x, &y, boundary)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for &xq in &[1.0, 3.5, 7.0, 11.5] {
            assert!((sp.eval(xq).ok().unwrap_or(0.0) - (3.5 * xq - 7.0)).abs() < 1e-12);
            assert!((sp.eval_derivative(xq).ok().unwrap_or(0.0) - 3.5).abs() < 1e-12);
            assert!(sp.eval_second_derivative(xq).ok().unwrap_or(1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn weibull_log_space_newton_survives_extreme_scales_without_overflow() {
    // Wind speeds scaled to 1e-150 or 1e+150 should still solve cleanly thanks to max_x shift
    let base = [2.1, 3.4, 5.0, 6.8, 8.2, 10.5, 13.1];
    for factor in [1e-120_f64, 1e120_f64] {
        let scaled: Vec<f64> = base.iter().map(|&v| v * factor).collect();
        let fit = fit_weibull_mle(
            &scaled,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!(fit.shape_k.is_finite() && fit.shape_k > 0.0);
        assert!(fit.scale_c.is_finite() && fit.scale_c > 0.0);
        assert!(fit.score_residual < 1e-12);
    }
}

#[test]
fn xoshiro_jump_produces_independent_non_identical_streams() {
    let mut s1 = Xoshiro256PlusPlus::from_seed(123_456);
    let mut s2 = s1;
    s2.jump();
    let mut matches = 0_usize;
    for _ in 0..1000 {
        if s1.next_u64() == s2.next_u64() {
            matches += 1;
        }
    }
    assert_eq!(matches, 0);
}

#[test]
fn pipeline_rejects_mismatched_site_series_lengths() {
    let bad_input = SiteSimulationInput {
        site_id: "BAD-LEN".to_string(),
        location: SiteLocation {
            latitude_deg: 33.0,
            longitude_deg: -112.0,
            elevation_m: 300.0,
            pressure_pa: None,
        },
        technology: SiteTechnology::SolarPv {
            spec: PvSystemSpec::default(),
            pos_config: SolarPositionConfig::default(),
            decomp_model: DecompositionModel::Erbs,
        },
        day_of_year: vec![172, 172],
        hour_utc: vec![18.5], // length mismatch!
        ghi_w_m2: vec![900.0, 910.0],
        temp_air_c: vec![30.0, 31.0],
        wind_speed_m_s: vec![3.0, 3.0],
        wind_dir_deg: vec![270.0, 270.0],
        lmp_usd_mwh: vec![40.0, 42.0],
    };
    assert!(matches!(
        simulate_fleet_parallel(&[bad_input], &BootstrapConfig::default()),
        Err(WindsolarError::DimensionMismatch { .. })
    ));
}

// ============================================================================
// 8. STAGE 7 ADVERSARIAL AUDIT REGRESSION TESTS
// ============================================================================

#[test]
fn audit_regression_weibull_fisher_info_extreme_scales_and_pdf_overflow() {
    let base = [2.1, 3.4, 5.0, 6.8, 8.2, 10.5, 13.1, 16.4];
    let base_fit = fit_weibull_mle(
        &base,
        CalmHandling::RejectNonPositive,
        &NewtonConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    // Scales beyond sqrt(f64::MAX) ~ 1.34e154 previously overflowed/underflowed scale_c^2
    for factor in [1e-160_f64, 1e160_f64] {
        let scaled: Vec<f64> = base.iter().map(|&v| v * factor).collect();
        let fit = fit_weibull_mle(
            &scaled,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!((fit.shape_k - base_fit.shape_k).abs() < 1e-12);
        assert!((fit.std_err_k - base_fit.std_err_k).abs() < 1e-12);
        assert!((fit.scale_c / factor - base_fit.scale_c).abs() < 1e-11);
        assert!((fit.std_err_c / factor - base_fit.std_err_c).abs() < 1e-11);
        assert!((fit.cov_kc / factor - base_fit.cov_kc).abs() < 1e-11);
    }

    // Extreme v / c ratio overflow in weibull_pdf must cleanly return 0.0 (never NaN)
    let p_tail = weibull_pdf(1e305, 2.0, 1e-10).ok().unwrap_or(f64::NAN);
    assert_eq!(p_tail, 0.0);
}

#[test]
fn audit_regression_bennett_refraction_nonnegative_near_overhead_zenith() {
    // At tropical noon near summer solstice, elevation approaches 90 deg where raw Bennett
    // overshoots to negative refraction (~ -0.002 arcmin). Apparent zenith must stay <= geometric.
    let probe_loc = SiteLocation {
        latitude_deg: 23.44,
        longitude_deg: 0.0,
        elevation_m: 0.0,
        pressure_pa: None,
    };
    let probe = solar_position(
        &probe_loc,
        SolarTimestamp {
            day_of_year: 172,
            hour_utc: 12.0,
        },
        &SolarPositionConfig::default(),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    // Put site latitude equal to exact solar declination and UTC hour equal to exact solar noon
    let overhead_loc = SiteLocation {
        latitude_deg: probe.declination_rad.to_degrees(),
        longitude_deg: 0.0,
        elevation_m: 0.0,
        pressure_pa: None,
    };
    let noon_utc = 12.0 - probe.equation_of_time_min / 60.0;
    let cfg = SolarPositionConfig {
        refraction: RefractionModel::Bennett,
        ambient_temp_c: 25.0,
        ..SolarPositionConfig::default()
    };
    let pos = solar_position(
        &overhead_loc,
        SolarTimestamp {
            day_of_year: 172,
            hour_utc: noon_utc,
        },
        &cfg,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(pos.elevation_deg > 89.95);
    assert!(
        pos.apparent_zenith_rad <= pos.zenith_rad,
        "apparent_zenith_rad ({}) exceeded geometric zenith_rad ({})",
        pos.apparent_zenith_rad,
        pos.zenith_rad
    );
}

#[test]
fn audit_regression_pvwatts_nan_global_guard_and_eval_slice_bounds() {
    let spec = PvSystemSpec::default();
    let bad_poa = PoaIrradiance {
        poa_global_w_m2: f64::NAN,
        poa_direct_w_m2: 0.0,
        poa_diffuse_w_m2: 0.0,
        poa_sky_diffuse_w_m2: 0.0,
        poa_ground_diffuse_w_m2: 0.0,
        angle_of_incidence_rad: 0.5,
        angle_of_incidence_deg: 0.5_f64.to_degrees(),
        anisotropy_index: 0.0,
        rb: 0.0,
    };
    assert!(pvwatts_dc_ac(&bad_poa, 25.0, 2.0, &spec).is_err());

    // Zero POA with extreme thermal_a must not produce 0 * inf = NaN
    let zero_poa = PoaIrradiance {
        poa_global_w_m2: 0.0,
        ..bad_poa
    };
    let extreme_thermal_spec = PvSystemSpec {
        thermal_a: 1000.0,
        ..spec
    };
    let out = pvwatts_dc_ac(&zero_poa, 20.0, 2.0, &extreme_thermal_spec)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(out.cell_temp_c, 20.0);
    assert_eq!(out.p_ac_kw, 0.0);

    // PreparedSolarSite::eval_slice_mw_into must return DimensionMismatch instead of panicking
    let loc = SiteLocation {
        latitude_deg: 33.45,
        longitude_deg: -112.07,
        elevation_m: 331.0,
        pressure_pa: None,
    };
    let prepared = windsolar_core::solar::PreparedSolarSite::new(
        &loc,
        &SolarPositionConfig::default(),
        DecompositionModel::Erbs,
        &spec,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let mut out_ac = [0.0; 3];
    let mut out_clip = [0.0; 3];
    let err = prepared.eval_slice_mw_into(
        &[172, 172], // intentionally short!
        &[18.5, 19.5, 20.5],
        &[800.0, 900.0, 850.0],
        &[30.0, 31.0, 32.0],
        &[2.0, 2.5, 3.0],
        &mut out_ac,
        &mut out_clip,
    );
    assert!(matches!(err, Err(WindsolarError::DimensionMismatch { .. })));
}

#[test]
fn audit_regression_cholesky_symmetry_and_scale_invariant_linalg() {
    // Non-symmetric positive-diagonal matrix must be rejected by cholesky_decompose
    let asym = DenseMatrix::from_vec(2, 2, vec![4.0, 100.0, 0.0, 4.0])
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(matches!(
        cholesky_decompose(&asym),
        Err(WindsolarError::InvalidInput { .. })
    ));
    assert!(cholesky_solve(&asym, &[1.0, 1.0]).is_err());

    // Scale-invariant Jacobi eigendecomposition at 1e12 and 1e-14
    for scale in [1e-14_f64, 1e12_f64] {
        let m = DenseMatrix::from_vec(
            3,
            3,
            vec![
                3.0 * scale,
                1.0 * scale,
                0.0,
                1.0 * scale,
                3.0 * scale,
                1.0 * scale,
                0.0,
                1.0 * scale,
                3.0 * scale,
            ],
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        let (evals, _) = jacobi_eigen_symmetric(&m)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let expected = [
            (3.0 + std::f64::consts::SQRT_2) * scale,
            3.0 * scale,
            (3.0 - std::f64::consts::SQRT_2) * scale,
        ];
        for (got, exp) in evals.iter().zip(expected.iter()) {
            assert!((got - exp).abs() / exp.abs() < 1e-12);
        }
    }

    // Scale-invariant QR least squares and tridiagonal solver at tiny/huge scales
    for scale in [1e-20_f64, 1e160_f64] {
        let a = DenseMatrix::from_vec(2, 2, vec![2.0 * scale, 1.0 * scale, 0.0, 3.0 * scale])
            .ok()
            .unwrap_or_else(|| unreachable!());
        let b = [5.0 * scale, 9.0 * scale]; // x = [1.0, 3.0]
        let x_qr = qr_least_squares(&a, &b)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!((x_qr[0] - 1.0).abs() < 1e-12 && (x_qr[1] - 3.0).abs() < 1e-12);

        let x_tri = solve_tridiagonal(
            &[1.0 * scale],
            &[4.0 * scale, 4.0 * scale],
            &[1.0 * scale],
            &[5.0 * scale, 5.0 * scale],
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!((x_tri[0] - 1.0).abs() < 1e-12 && (x_tri[1] - 1.0).abs() < 1e-12);
    }

    // Malformed manually constructed CubicSpline returns Err instead of panicking
    let bad_spline = CubicSpline {
        knots_x: vec![0.0, 1.0],
        coeff_a: vec![0.0, 1.0],
        coeff_b: vec![0.0],
        coeff_c: vec![0.0],
        coeff_d: vec![0.0],
        boundary: SplineBoundary::Natural,
    };
    assert!(matches!(
        bad_spline.eval(0.5),
        Err(WindsolarError::DimensionMismatch { .. })
    ));
}

#[test]
fn audit_regression_normal_cdf_deep_left_tail_and_f_cdf_overflow() {
    // Phi(-9.0) = 1.1285884059538324e-19 (previously underflowed to 0.0 at |z| >= 8.485)
    let p_m9 = normal_cdf(-9.0).ok().unwrap_or(0.0);
    let exact_m9 = 1.128_588_405_953_832_4e-19;
    assert!(
        (p_m9 - exact_m9).abs() / exact_m9 < 1e-12,
        "normal_cdf(-9.0) = {p_m9:e} vs {exact_m9:e}"
    );

    // Extreme quantile round-trip in deep left tail
    let z = normal_inv_cdf(1e-15).ok().unwrap_or(0.0);
    let p_back = normal_cdf(z).ok().unwrap_or(0.0);
    assert!((p_back - 1e-15).abs() / 1e-15 < 1e-11);

    // Extreme x in f_cdf must return 1.0 cleanly, never inf/inf = NaN
    let f_big = f_cdf(1e305, 10.0, 10.0).ok().unwrap_or(f64::NAN);
    assert_eq!(f_big, 1.0);
}
