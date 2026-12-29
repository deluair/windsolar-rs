//! Multi-site fleet simulation orchestrator using `std::thread::scope`.
//!
//! Coordinates end-to-end solar PV, wind farm (Weibull + spline + Jensen wake),
//! merchant capture price, and 30-year block-bootstrap P50/P90/P99 revenue risk
//! across large multi-site fleets (e.g., 500 sites x 8,760 hours = 4.38M site-hours).

use std::thread;

use crate::economics::{
    bootstrap_portfolio_risk_borrowed, resolve_num_threads, BootstrapConfig, MarketMetrics,
    PortfolioRiskResult, SiteRiskResult, SiteSeriesRef,
};
use crate::error::{check_positive, check_range, Result, WindsolarError};
use crate::linalg::{KahanSum, NewtonConfig};
use crate::solar::{
    standard_pressure_pa, DecompositionModel, PreparedSolarSite, PvSystemSpec, SiteLocation,
    SolarEphemerisTable, SolarPositionConfig,
};
use crate::wind::{
    fit_weibull_mle_with_scratch, CalmHandling, PreparedWindFarm, WakeWorkspace, WeibullFit,
    WeibullScratch, WindFarmLayout,
};

/// Generating asset technology deployed at a site.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum SiteTechnology {
    /// Fixed-tilt solar photovoltaic plant modeled via Hay-Davies POA and PVWatts v5.
    SolarPv {
        /// Solar PV system physical and inverter specification.
        spec: PvSystemSpec,
        /// Astronomical solar geometry configuration.
        pos_config: SolarPositionConfig,
        /// GHI-to-(DNI, DHI) decomposition model.
        decomp_model: DecompositionModel,
    },
    /// Multi-turbine wind farm modeled via IEC cubic-spline curve and Jensen/Katic wake losses.
    WindFarm {
        /// Turbine layout, power curve, and wake parameters.
        layout: WindFarmLayout,
        /// Anemometer measurement height in meters (for vertical shear extrapolation).
        anemometer_height_m: f64,
        /// Power-law vertical wind shear exponent $\alpha$.
        shear_alpha: f64,
        /// Policy for calm hours during Weibull wind-speed MLE estimation.
        calm_handling: CalmHandling,
        /// Newton-Raphson solver configuration for Weibull MLE.
        weibull_newton: NewtonConfig,
    },
}

/// Complete weather, price, location, and asset configuration for one fleet site.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteSimulationInput {
    /// Unique site identifier.
    pub site_id: String,
    /// Site geographic coordinates and pressure baseline.
    pub location: SiteLocation,
    /// Asset technology and physical parameters.
    pub technology: SiteTechnology,
    /// Day of year for each hour (`1..=366`, length $T$).
    pub day_of_year: Vec<u16>,
    /// UTC hour for each step (`[0.0, 24.0)`, length $T$).
    pub hour_utc: Vec<f64>,
    /// Hourly GHI in $\text{W}\,\text{m}^{-2}$ (length $T$).
    pub ghi_w_m2: Vec<f64>,
    /// Hourly ambient air temperature in $^\circ\text{C}$ (length $T$).
    pub temp_air_c: Vec<f64>,
    /// Hourly wind speed at reference height in $\text{m}\,\text{s}^{-1}$ (length $T$).
    pub wind_speed_m_s: Vec<f64>,
    /// Hourly meteorological wind direction in degrees clockwise from North (length $T$).
    pub wind_dir_deg: Vec<f64>,
    /// Hourly wholesale LMP in $\text{USD}\,\text{MWh}^{-1}$ (length $T$).
    pub lmp_usd_mwh: Vec<f64>,
}

/// Complete physics and economics simulation output for a single site.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteSimulationResult {
    /// Site identifier.
    pub site_id: String,
    /// Installed AC nameplate capacity (MW).
    pub capacity_mw: f64,
    /// Simulated hourly net AC generation (MW, length $T$).
    pub generation_mw: Vec<f64>,
    /// Optional fitted 2-parameter Weibull wind distribution (populated for wind sites).
    pub weibull_fit: Option<WeibullFit>,
    /// Mean wake-loss array efficiency factor $\bar{\eta}_{\text{array}}$ (wind sites; `1.0` for PV).
    pub mean_array_efficiency: f64,
    /// Total inverter clipping loss over the simulated horizon in MWh (solar sites; `0.0` for wind).
    pub total_clipped_mwh: f64,
    /// Deterministic baseline capacity factor, capture price, and value factor.
    pub market_metrics: MarketMetrics,
    /// 30-year block-bootstrap P50/P90/P99 revenue risk summary.
    pub risk: SiteRiskResult,
}

/// Aggregate multi-site fleet output spanning all sites and site-hours.
#[derive(Debug, Clone, PartialEq)]
pub struct FleetSimulationSummary {
    /// Total number of simulated sites $S$.
    pub num_sites: usize,
    /// Total site-hours processed $\sum_s T_s$.
    pub total_site_hours: usize,
    /// Installed fleet nameplate AC capacity (MW).
    pub total_capacity_mw: f64,
    /// Fleet-wide annual generation (MWh).
    pub total_generation_mwh: f64,
    /// Capacity-weighted fleet capacity factor.
    pub fleet_capacity_factor: f64,
    /// Generation-weighted fleet capture price ($\text{USD}\,\text{MWh}^{-1}$).
    pub fleet_capture_price_usd_mwh: f64,
    /// Individual site physics and risk results.
    pub sites: Vec<SiteSimulationResult>,
    /// Portfolio-level 30-year block-bootstrap risk aggregation.
    pub portfolio_risk: PortfolioRiskResult,
}

struct SitePhysicsOutput {
    capacity_mw: f64,
    generation_mw: Vec<f64>,
    weibull_fit: Option<WeibullFit>,
    mean_array_efficiency: f64,
    total_clipped_mwh: f64,
}

fn validate_site_input(input: &SiteSimulationInput) -> Result<usize> {
    let n = input.lmp_usd_mwh.len();
    if n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "pipeline::validate_site_input",
        });
    }
    let checks: [(&'static str, usize); 6] = [
        ("day_of_year", input.day_of_year.len()),
        ("hour_utc", input.hour_utc.len()),
        ("ghi_w_m2", input.ghi_w_m2.len()),
        ("temp_air_c", input.temp_air_c.len()),
        ("wind_speed_m_s", input.wind_speed_m_s.len()),
        ("wind_dir_deg", input.wind_dir_deg.len()),
    ];
    for (ctx, len) in checks {
        if len != n {
            return Err(WindsolarError::DimensionMismatch {
                expected: n,
                actual: len,
                context: ctx,
            });
        }
    }
    Ok(n)
}

struct SitePhysicsWorkspace {
    hub_speeds: Vec<f64>,
    weibull_scratch: WeibullScratch,
    wake_ws: WakeWorkspace,
}

impl SitePhysicsWorkspace {
    fn new() -> Self {
        Self {
            hub_speeds: Vec::new(),
            weibull_scratch: WeibullScratch::new(),
            wake_ws: WakeWorkspace::new(0),
        }
    }
}

fn simulate_single_site_physics(
    input: &SiteSimulationInput,
    shared_ephem: Option<&SolarEphemerisTable>,
    ws: &mut SitePhysicsWorkspace,
) -> Result<SitePhysicsOutput> {
    let n = validate_site_input(input)?;
    match &input.technology {
        SiteTechnology::SolarPv {
            spec,
            pos_config,
            decomp_model,
        } => {
            let prepared =
                PreparedSolarSite::new(&input.location, pos_config, *decomp_model, spec)?;
            let mut generation_mw = vec![0.0_f64; n];
            let total_clipped_mwh = match shared_ephem {
                Some(ephem) if ephem.matches(&input.day_of_year, &input.hour_utc, pos_config) => {
                    prepared.eval_slice_mw_and_total_clip_with_ephemeris(
                        ephem,
                        &input.ghi_w_m2,
                        &input.temp_air_c,
                        &input.wind_speed_m_s,
                        &mut generation_mw,
                    )?
                }
                _ => prepared.eval_slice_mw_and_total_clip(
                    &input.day_of_year,
                    &input.hour_utc,
                    &input.ghi_w_m2,
                    &input.temp_air_c,
                    &input.wind_speed_m_s,
                    &mut generation_mw,
                )?,
            };
            Ok(SitePhysicsOutput {
                capacity_mw: spec.ac_capacity_kw() * 1e-3,
                generation_mw,
                weibull_fit: None,
                mean_array_efficiency: 1.0,
                total_clipped_mwh,
            })
        }
        SiteTechnology::WindFarm {
            layout,
            anemometer_height_m,
            shear_alpha,
            calm_handling,
            weibull_newton,
        } => {
            check_positive("anemometer_height_m", *anemometer_height_m)?;
            check_range("shear_alpha", *shear_alpha, 0.0, 0.6)?;

            let pressure_pa = match input.location.pressure_pa {
                Some(p) => check_positive("pressure_pa", p)?,
                None => standard_pressure_pa(input.location.elevation_m)?,
            };
            let hub_h = check_positive("hub_height_m", layout.power_curve.spec.hub_height_m)?;
            let shear_mult = (hub_h / *anemometer_height_m).powf(*shear_alpha);

            ws.hub_speeds.clear();
            ws.hub_speeds.reserve(n);
            for (t, &v_ref) in input.wind_speed_m_s.iter().enumerate() {
                if !v_ref.is_finite() {
                    return Err(WindsolarError::NonFiniteValue {
                        field: "wind_speed_m_s",
                        index: Some(t),
                    });
                }
                if v_ref < 0.0 {
                    return Err(WindsolarError::InvalidInput {
                        field: "wind_speed_m_s",
                        reason: format!("negative wind speed {v_ref} at index {t}"),
                    });
                }
                ws.hub_speeds.push(v_ref * shear_mult);
            }
            let weibull_fit = fit_weibull_mle_with_scratch(
                &ws.hub_speeds,
                *calm_handling,
                weibull_newton,
                &mut ws.weibull_scratch,
            )?;

            let prepared_farm = PreparedWindFarm::new(layout)?;
            let mut generation_mw = vec![0.0_f64; n];
            let (gross_tot, net_tot) = prepared_farm.eval_slice_gross_net_mw_into(
                &ws.hub_speeds,
                &input.wind_dir_deg,
                &input.temp_air_c,
                pressure_pa,
                &mut ws.wake_ws,
                &mut generation_mw,
            )?;

            let mean_array_efficiency = if gross_tot > 0.0 {
                (net_tot / gross_tot).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let capacity_mw =
                (layout.turbines.len() as f64) * layout.power_curve.spec.rated_power_kw * 1e-3;

            Ok(SitePhysicsOutput {
                capacity_mw,
                generation_mw,
                weibull_fit: Some(weibull_fit),
                mean_array_efficiency,
                total_clipped_mwh: 0.0,
            })
        }
    }
}

/// Executes end-to-end physics, merchant valuation, and 30-year block-bootstrap
/// risk across an arbitrary fleet of sites using `std::thread::scope`.
pub fn simulate_fleet_parallel(
    inputs: &[SiteSimulationInput],
    bootstrap_config: &BootstrapConfig,
) -> Result<FleetSimulationSummary> {
    if inputs.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "pipeline::simulate_fleet_parallel",
        });
    }

    let n_sites = inputs.len();
    let n_threads = resolve_num_threads(bootstrap_config.num_threads, n_sites);
    let chunk_size = n_sites.div_ceil(n_threads);

    // Precompute shared UTC solar ephemeris table once when 2+ solar sites are present.
    let mut solar_count = 0_usize;
    let mut first_solar_idx: Option<usize> = None;
    for (idx, site_in) in inputs.iter().enumerate() {
        if matches!(site_in.technology, SiteTechnology::SolarPv { .. }) {
            if first_solar_idx.is_none() {
                first_solar_idx = Some(idx);
            }
            solar_count += 1;
        }
    }
    let shared_ephem: Option<SolarEphemerisTable> = if solar_count >= 2 {
        if let Some(idx) = first_solar_idx {
            let site_in = &inputs[idx];
            if let SiteTechnology::SolarPv { pos_config, .. } = &site_in.technology {
                if validate_site_input(site_in).is_ok() {
                    SolarEphemerisTable::build(&site_in.day_of_year, &site_in.hour_utc, pos_config)
                        .ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let ephem_ref = shared_ephem.as_ref();

    // Stage 1: Parallel per-site physics simulation with per-thread reusable workspace
    let physics_chunks: Result<Vec<Vec<(usize, SitePhysicsOutput)>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk_size;
            if start >= n_sites {
                break;
            }
            let end = (start + chunk_size).min(n_sites);
            let slice = &inputs[start..end];
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, SitePhysicsOutput)>> {
                    let mut ws = SitePhysicsWorkspace::new();
                    let mut out = Vec::with_capacity(end - start);
                    for (offset, site_in) in slice.iter().enumerate() {
                        let phys = simulate_single_site_physics(site_in, ephem_ref, &mut ws)?;
                        out.push((start + offset, phys));
                    }
                    Ok(out)
                }),
            );
        }

        let mut collected = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h.join().map_err(|_| {
                WindsolarError::IoError("fleet physics worker thread panicked".to_string())
            })??;
            collected.push(res);
        }
        Ok(collected)
    });

    let mut physics_by_site: Vec<Option<SitePhysicsOutput>> = (0..n_sites).map(|_| None).collect();
    for chunk in physics_chunks? {
        for (idx, phys) in chunk {
            physics_by_site[idx] = Some(phys);
        }
    }

    let mut ordered_physics = Vec::with_capacity(n_sites);
    for slot in physics_by_site {
        let phys =
            slot.ok_or_else(|| WindsolarError::IoError("missing site physics output".to_string()))?;
        ordered_physics.push(phys);
    }

    // Stage 2: Zero-copy borrowed parallel 30-year block-bootstrap portfolio risk
    let borrowed_series: Vec<SiteSeriesRef<'_>> = ordered_physics
        .iter()
        .enumerate()
        .map(|(idx, phys)| SiteSeriesRef {
            site_id: &inputs[idx].site_id,
            capacity_mw: phys.capacity_mw,
            generation_mw: &phys.generation_mw,
            price_usd_mwh: &inputs[idx].lmp_usd_mwh,
            dt_hours: 1.0,
        })
        .collect();
    let portfolio_risk = bootstrap_portfolio_risk_borrowed(&borrowed_series, bootstrap_config)?;

    // Stage 3: Assemble site results and fleet-wide aggregates
    let mut total_site_hours = 0_usize;
    let mut total_cap = KahanSum::new();
    let mut total_gen = KahanSum::new();
    let mut total_rev = KahanSum::new();
    let mut total_cap_hours = KahanSum::new();
    let mut sites = Vec::with_capacity(n_sites);

    for (idx, phys) in ordered_physics.into_iter().enumerate() {
        let risk = portfolio_risk.site_results[idx].clone();
        let metrics = risk.baseline_metrics;
        let hours = phys.generation_mw.len();
        total_site_hours += hours;
        total_cap.add(phys.capacity_mw);
        total_gen.add(metrics.total_generation_mwh);
        total_rev.add(metrics.total_revenue_usd);
        total_cap_hours.add(phys.capacity_mw * (hours as f64));

        sites.push(SiteSimulationResult {
            site_id: inputs[idx].site_id.clone(),
            capacity_mw: phys.capacity_mw,
            generation_mw: phys.generation_mw,
            weibull_fit: phys.weibull_fit,
            mean_array_efficiency: phys.mean_array_efficiency,
            total_clipped_mwh: phys.total_clipped_mwh,
            market_metrics: metrics,
            risk,
        });
    }

    let total_capacity_mw = total_cap.total();
    let total_generation_mwh = total_gen.total();
    let cap_hours = total_cap_hours.total();
    let fleet_capacity_factor = if cap_hours > 0.0 {
        total_generation_mwh / cap_hours
    } else {
        0.0
    };
    let fleet_capture_price_usd_mwh = if total_generation_mwh > 0.0 {
        total_rev.total() / total_generation_mwh
    } else {
        0.0
    };

    Ok(FleetSimulationSummary {
        num_sites: n_sites,
        total_site_hours,
        total_capacity_mw,
        total_generation_mwh,
        fleet_capacity_factor,
        fleet_capture_price_usd_mwh,
        sites,
        portfolio_risk,
    })
}
