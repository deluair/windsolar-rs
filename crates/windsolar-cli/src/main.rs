//! Zero-dependency production command-line interface for `windsolar-rs`.

#![forbid(unsafe_code)]

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use windsolar_core::economics::{
    bootstrap_portfolio_risk, bootstrap_site_risk, compute_market_metrics, SiteHourlySeries,
};
use windsolar_core::io::{
    load_eia923_renewables, load_hourly_site_records, load_hourly_sites_columnar, write_json_file,
    CsvOptions, CsvTable, HourlySiteColumnar, JsonWriter,
};
use windsolar_core::linalg::{KahanSum, NewtonConfig, SplineBoundary};
use windsolar_core::pipeline::{
    simulate_fleet_parallel, FleetSimulationSummary, SiteSimulationInput, SiteTechnology,
};
use windsolar_core::rng::Xoshiro256PlusPlus;
use windsolar_core::solar::{
    simulate_solar_hour, standard_pressure_pa, ArrayGeometry, DecompositionModel,
    PreparedSolarSite, PvSystemSpec, SiteLocation, SolarPositionConfig, SolarTimestamp,
    SOLAR_CONSTANT_W_M2,
};
use windsolar_core::wind::{
    air_density_from_temp_pressure, evaluate_farm_wake, fit_weibull_mle, shear_extrapolate,
    weibull_mean_power_density, CalmHandling, PowerCurve, PreparedWindFarm, ThrustCurve,
    TurbineCoord, TurbineSpec, WakeModelSpec, WakeWorkspace, WindFarmLayout,
    JENSEN_WAKE_DECAY_ONSHORE, STD_AIR_DENSITY_KG_M3,
};
use windsolar_core::{BootstrapConfig, BootstrapMethod, Result, WindsolarError};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "windsolar {VERSION} — Renewable Resource Physics & Merchant Economics (Pure Base Rust)\n\
         \n\
         USAGE:\n\
             windsolar <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
             estimate        Run full renewable physics, Weibull MLE, wake loss & 30-yr P50/P90/P99 estimator\n\
                             --input FILE [--output FILE] [--threads N] [--reps B] [--horizon Y]\n\
                             [--block-hours L] [--seed S] [--model erbs|disc] [--tech auto|solar|wind|mixed]\n\
             parity          Run exact parity suite (solar Erbs/DISC/POA/PVWatts, Weibull MLE, spline/wake, risk)\n\
                             --input FILE [--output FILE] [--threads N] [--reps B] [--seed S]\n\
             bench           Run cold + warm end-to-end and compute-only benchmarks\n\
                             [--input FILE] [--runs 3] [--threads N] [--output FILE]\n\
                             [--sites S --hours H --reps B --seed S --tech auto|solar|wind|mixed]\n\
             demo            Run self-contained synthetic 4-site hybrid portfolio and print formatted summary\n\
                             [--threads N] [--json]\n\
         \n\
         SPECIALIZED COMMANDS:\n\
             solar-sim       Single-hour astronomical solar position, Erbs/DISC, Hay-Davies POA & PVWatts v5\n\
             weibull-mle     Fit 2-parameter Weibull wind-speed MLE via Newton-Raphson\n\
             wake-eval       Evaluate Jensen/Katic wind farm wake-loss array factor\n\
             risk-bootstrap  Single-site 30-year block-bootstrap P50/P90/P99 risk\n\
             fleet-bench     Synthetic multi-site fleet simulation via std::thread::scope\n\
             --version       Print version and physical baseline constants\n\
             --help          Show this help message"
    );
}

fn find_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_f64_flag(args: &[String], flag: &str, default: f64) -> Result<f64> {
    match find_flag(args, flag) {
        None => Ok(default),
        Some(s) => s.parse::<f64>().map_err(|e| WindsolarError::InvalidInput {
            field: "cli_arg",
            reason: format!("invalid float for {flag}={s}: {e}"),
        }),
    }
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match find_flag(args, flag) {
        None => Ok(default),
        Some(s) => s
            .parse::<usize>()
            .map_err(|e| WindsolarError::InvalidInput {
                field: "cli_arg",
                reason: format!("invalid integer for {flag}={s}: {e}"),
            }),
    }
}

fn parse_opt_threads(args: &[String]) -> Result<Option<usize>> {
    find_flag(args, "--threads")
        .map(|s| {
            let n = s
                .parse::<usize>()
                .map_err(|e| WindsolarError::InvalidInput {
                    field: "--threads",
                    reason: format!("invalid threads `{s}`: {e}"),
                })?;
            if n == 0 {
                return Err(WindsolarError::InvalidInput {
                    field: "--threads",
                    reason: "--threads must be >= 1".to_string(),
                });
            }
            Ok(n)
        })
        .transpose()
}

fn effective_thread_count(opt: Option<usize>) -> usize {
    opt.unwrap_or_else(|| {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    })
}

fn parse_decomp_model(args: &[String]) -> Result<DecompositionModel> {
    match find_flag(args, "--model").unwrap_or("erbs") {
        "erbs" => Ok(DecompositionModel::Erbs),
        "disc" => Ok(DecompositionModel::Disc),
        other => Err(WindsolarError::InvalidInput {
            field: "--model",
            reason: format!("expected `erbs` or `disc`, got `{other}`"),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TechPolicy {
    Auto,
    Solar,
    Wind,
    Mixed,
}

fn parse_tech_policy(args: &[String]) -> Result<TechPolicy> {
    match find_flag(args, "--tech").unwrap_or("auto") {
        "auto" => Ok(TechPolicy::Auto),
        "solar" | "pv" => Ok(TechPolicy::Solar),
        "wind" => Ok(TechPolicy::Wind),
        "mixed" => Ok(TechPolicy::Mixed),
        other => Err(WindsolarError::InvalidInput {
            field: "--tech",
            reason: format!("expected `auto`, `solar`, `wind`, or `mixed`, got `{other}`"),
        }),
    }
}

fn default_turbine_curve() -> Result<PowerCurve> {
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
}

fn default_four_turbine_layout(pc: PowerCurve) -> WindFarmLayout {
    let spacing = 7.0 * pc.spec.rotor_diameter_m; // 910 m
    WindFarmLayout {
        turbines: vec![
            TurbineCoord { x_m: 0.0, y_m: 0.0 },
            TurbineCoord {
                x_m: spacing,
                y_m: 0.0,
            },
            TurbineCoord {
                x_m: 0.0,
                y_m: spacing,
            },
            TurbineCoord {
                x_m: spacing,
                y_m: spacing,
            },
        ],
        power_curve: pc,
        wake_spec: WakeModelSpec::default(),
    }
}

fn is_eia923_file(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut raw = [0_u8; 4096];
    let Ok(n) = file.read(&mut raw) else {
        return false;
    };
    let header_chunk = String::from_utf8_lossy(&raw[..n]).to_ascii_lowercase();
    header_chunk.contains("plant id") && header_chunk.contains("netgen")
}

fn build_site_inputs_from_columnar(
    cols: Vec<HourlySiteColumnar>,
    decomp_model: DecompositionModel,
    tech_policy: TechPolicy,
    calm_threshold: f64,
) -> Result<Vec<SiteSimulationInput>> {
    let pc = default_turbine_curve()?;
    let n_sites = cols.len();
    let mut out = Vec::with_capacity(n_sites);

    for (idx, col) in cols.into_iter().enumerate() {
        let is_wind = match tech_policy {
            TechPolicy::Solar => false,
            TechPolicy::Wind => true,
            TechPolicy::Mixed => idx % 2 == 1,
            TechPolicy::Auto => match col.technology.as_deref() {
                Some(t) => {
                    let tl = t.to_ascii_lowercase();
                    tl.contains("wind") || tl == "wt" || tl == "ws" || tl == "wnd"
                }
                None => n_sites > 1 && idx % 2 == 1,
            },
        };

        let technology = if is_wind {
            SiteTechnology::WindFarm {
                layout: default_four_turbine_layout(pc.clone()),
                anemometer_height_m: 10.0,
                shear_alpha: 1.0 / 7.0,
                calm_handling: CalmHandling::CensoredCalmFraction {
                    threshold: calm_threshold,
                },
                weibull_newton: NewtonConfig::default(),
            }
        } else {
            let mut spec = PvSystemSpec::default();
            if let Some(cap_mw) = col.capacity_mw {
                if cap_mw > 0.0 {
                    spec.dc_capacity_kw = cap_mw * 1000.0 * spec.dc_ac_ratio;
                }
            }
            if let Some(tilt) = col.tilt_deg {
                spec.array_geometry.tilt_deg = tilt.clamp(0.0, 90.0);
            }
            if let Some(az) = col.azimuth_deg {
                spec.array_geometry.azimuth_deg = az.rem_euclid(360.0);
            }
            SiteTechnology::SolarPv {
                spec,
                pos_config: SolarPositionConfig::default(),
                decomp_model,
            }
        };

        out.push(SiteSimulationInput {
            site_id: col.site_id,
            location: SiteLocation {
                latitude_deg: col.latitude_deg,
                longitude_deg: col.longitude_deg,
                elevation_m: col.elevation_m,
                pressure_pa: col.pressure_pa,
            },
            technology,
            day_of_year: col.day_of_year,
            hour_utc: col.hour_utc,
            ghi_w_m2: col.ghi_w_m2,
            temp_air_c: col.temp_air_c,
            wind_speed_m_s: col.wind_speed_m_s,
            wind_dir_deg: col.wind_dir_deg,
            lmp_usd_mwh: col.lmp_usd_mwh,
        });
    }
    Ok(out)
}

fn build_synthetic_fleet(
    n_sites: usize,
    n_hours: usize,
    seed: u64,
    tech_policy: TechPolicy,
) -> Result<Vec<SiteSimulationInput>> {
    let pc = default_turbine_curve()?;
    let mut inputs = Vec::with_capacity(n_sites);
    for s in 0..n_sites {
        let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(seed, s as u64);
        let lat = 28.0 + ((s % 20) as f64) * 0.9;
        let lon = -120.0 + ((s / 20) as f64) * 1.5;
        let mut day_of_year = Vec::with_capacity(n_hours);
        let mut hour_utc = Vec::with_capacity(n_hours);
        let mut ghi_w_m2 = Vec::with_capacity(n_hours);
        let mut temp_air_c = Vec::with_capacity(n_hours);
        let mut wind_speed_m_s = Vec::with_capacity(n_hours);
        let mut wind_dir_deg = Vec::with_capacity(n_hours);
        let mut lmp_usd_mwh = Vec::with_capacity(n_hours);

        for h in 0..n_hours {
            let doy = ((h / 24) % 365 + 1) as u16;
            let hr = (h % 24) as f64 + 0.5;
            let local_h = (hr + lon / 15.0).rem_euclid(24.0);
            let sun_wave = ((local_h - 6.0) * std::f64::consts::PI / 12.0)
                .sin()
                .max(0.0);
            let season =
                0.75 + 0.25 * (2.0 * std::f64::consts::PI * (f64::from(doy) - 80.0) / 365.0).sin();
            let ghi = 950.0 * sun_wave * season * (0.85 + 0.15 * rng.next_f64());
            let temp = 15.0 + 10.0 * season + 5.0 * sun_wave;
            let ws = rng.sample_weibull(2.1, 7.2)?;
            let wd = 360.0 * rng.next_f64();
            let lmp = 38.0 + 18.0 * ((local_h - 19.0) * std::f64::consts::PI / 12.0).cos()
                - 0.015 * ghi
                + 4.0 * rng.sample_standard_normal();

            day_of_year.push(doy);
            hour_utc.push(hr);
            ghi_w_m2.push(ghi);
            temp_air_c.push(temp);
            wind_speed_m_s.push(ws);
            wind_dir_deg.push(wd);
            lmp_usd_mwh.push(lmp);
        }

        let is_wind = match tech_policy {
            TechPolicy::Solar => false,
            TechPolicy::Wind => true,
            TechPolicy::Auto | TechPolicy::Mixed => s % 2 == 1,
        };

        let tech = if is_wind {
            SiteTechnology::WindFarm {
                layout: default_four_turbine_layout(pc.clone()),
                anemometer_height_m: 10.0,
                shear_alpha: 1.0 / 7.0,
                calm_handling: CalmHandling::CensoredCalmFraction { threshold: 0.0 },
                weibull_newton: NewtonConfig::default(),
            }
        } else {
            SiteTechnology::SolarPv {
                spec: PvSystemSpec::default(),
                pos_config: SolarPositionConfig::default(),
                decomp_model: DecompositionModel::Erbs,
            }
        };

        inputs.push(SiteSimulationInput {
            site_id: format!("SITE-{s:03}"),
            location: SiteLocation {
                latitude_deg: lat,
                longitude_deg: lon,
                elevation_m: 300.0,
                pressure_pa: None,
            },
            technology: tech,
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

struct FleetAggregateStats {
    solar_sites: usize,
    wind_sites: usize,
    mean_weibull_k: Option<f64>,
    mean_weibull_c: Option<f64>,
    mean_wake_array_efficiency: Option<f64>,
    total_clipped_mwh: f64,
    fleet_baseload_price_usd_mwh: f64,
    fleet_value_factor: Option<f64>,
}

fn compute_fleet_aggregates(summary: &FleetSimulationSummary) -> FleetAggregateStats {
    let mut solar_sites = 0_usize;
    let mut wind_sites = 0_usize;
    let mut sum_k = KahanSum::new();
    let mut sum_c = KahanSum::new();
    let mut sum_eta = KahanSum::new();
    let mut sum_clip = KahanSum::new();
    let mut sum_base_p_hrs = KahanSum::new();

    for site in &summary.sites {
        sum_base_p_hrs
            .add(site.market_metrics.baseload_price_usd_mwh * (site.market_metrics.n_hours as f64));
        sum_clip.add(site.total_clipped_mwh);
        if let Some(wf) = site.weibull_fit {
            wind_sites += 1;
            sum_k.add(wf.shape_k);
            sum_c.add(wf.scale_c);
            sum_eta.add(site.mean_array_efficiency);
        } else {
            solar_sites += 1;
        }
    }

    let fleet_baseload = if summary.total_site_hours > 0 {
        sum_base_p_hrs.total() / (summary.total_site_hours as f64)
    } else {
        0.0
    };
    let fleet_vf = if fleet_baseload.abs() > 1e-15 {
        Some(summary.fleet_capture_price_usd_mwh / fleet_baseload)
    } else {
        None
    };

    FleetAggregateStats {
        solar_sites,
        wind_sites,
        mean_weibull_k: if wind_sites > 0 {
            Some(sum_k.total() / (wind_sites as f64))
        } else {
            None
        },
        mean_weibull_c: if wind_sites > 0 {
            Some(sum_c.total() / (wind_sites as f64))
        } else {
            None
        },
        mean_wake_array_efficiency: if wind_sites > 0 {
            Some(sum_eta.total() / (wind_sites as f64))
        } else {
            None
        },
        total_clipped_mwh: sum_clip.total(),
        fleet_baseload_price_usd_mwh: fleet_baseload,
        fleet_value_factor: fleet_vf,
    }
}

fn write_fleet_estimate_fields(
    jw: &mut JsonWriter,
    summary: &FleetSimulationSummary,
    agg: &FleetAggregateStats,
) {
    jw.field_usize("num_sites", summary.num_sites);
    jw.field_usize("total_site_hours", summary.total_site_hours);
    jw.field_usize("solar_sites", agg.solar_sites);
    jw.field_usize("wind_sites", agg.wind_sites);
    jw.field_f64("total_capacity_mw", summary.total_capacity_mw);
    jw.field_f64("total_generation_mwh", summary.total_generation_mwh);
    jw.field_f64("fleet_capacity_factor", summary.fleet_capacity_factor);
    jw.field_f64(
        "fleet_baseload_price_usd_mwh",
        agg.fleet_baseload_price_usd_mwh,
    );
    jw.field_f64(
        "fleet_capture_price_usd_mwh",
        summary.fleet_capture_price_usd_mwh,
    );
    jw.field_opt_f64("fleet_value_factor", agg.fleet_value_factor);
    jw.field_opt_f64("mean_weibull_k", agg.mean_weibull_k);
    jw.field_opt_f64("mean_weibull_c", agg.mean_weibull_c);
    jw.field_opt_f64("mean_wake_array_efficiency", agg.mean_wake_array_efficiency);
    jw.field_f64("total_clipped_mwh", agg.total_clipped_mwh);
    jw.field_f64(
        "portfolio_npv_mean_usd",
        summary.portfolio_risk.portfolio_npv_risk.mean,
    );
    jw.field_f64(
        "portfolio_npv_std_usd",
        summary.portfolio_risk.portfolio_npv_risk.std_dev,
    );
    jw.field_f64(
        "portfolio_npv_p50_usd",
        summary.portfolio_risk.portfolio_npv_risk.p50,
    );
    jw.field_f64(
        "portfolio_npv_p90_usd",
        summary.portfolio_risk.portfolio_npv_risk.p90,
    );
    jw.field_f64(
        "portfolio_npv_p99_usd",
        summary.portfolio_risk.portfolio_npv_risk.p99,
    );
    jw.field_f64(
        "portfolio_cvar_p90_usd",
        summary.portfolio_risk.portfolio_npv_risk.cvar_p90,
    );
    jw.field_f64(
        "portfolio_annual_revenue_p50_usd",
        summary.portfolio_risk.portfolio_annual_revenue_risk.p50,
    );
    jw.field_f64(
        "portfolio_annual_revenue_p90_usd",
        summary.portfolio_risk.portfolio_annual_revenue_risk.p90,
    );
    jw.field_f64(
        "sum_standalone_p90_npv_usd",
        summary.portfolio_risk.sum_standalone_p90_npv_usd,
    );
    jw.field_f64(
        "diversification_benefit_p90_usd",
        summary.portfolio_risk.diversification_benefit_p90_usd,
    );
    jw.field_f64(
        "portfolio_p90_to_p50_ratio",
        summary.portfolio_risk.portfolio_p90_to_p50_ratio,
    );
}

fn cmd_estimate_eia923(input: &str, threads: usize, t0: Instant) -> Result<String> {
    let plants = load_eia923_renewables(Path::new(input))?;
    if plants.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "cli::estimate (EIA 923 renewables)",
        });
    }
    let mut n_solar = 0_usize;
    let mut n_wind = 0_usize;
    let mut sum_solar = KahanSum::new();
    let mut sum_wind = KahanSum::new();
    let mut monthly_tot = [0.0_f64; 12];
    let mut pos_annual = Vec::with_capacity(plants.len());

    for p in &plants {
        if p.fuel_type == "SUN" || p.prime_mover == "PV" {
            n_solar += 1;
            sum_solar.add(p.annual_net_gen_mwh);
        } else {
            n_wind += 1;
            sum_wind.add(p.annual_net_gen_mwh);
        }
        for (m, &val) in p.monthly_net_gen_mwh.iter().enumerate() {
            monthly_tot[m] += val;
        }
        if p.annual_net_gen_mwh > 0.0 {
            pos_annual.push(p.annual_net_gen_mwh);
        }
    }
    let weibull = if pos_annual.len() >= 2 {
        Some(fit_weibull_mle(
            &pos_annual,
            CalmHandling::RejectNonPositive,
            &NewtonConfig::default(),
        )?)
    } else {
        None
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_str("mode", "eia923_renewables");
    jw.field_str("input", input);
    jw.field_usize("num_plants", plants.len());
    jw.field_usize("solar_plants", n_solar);
    jw.field_usize("wind_plants", n_wind);
    jw.field_f64("total_solar_generation_mwh", sum_solar.total());
    jw.field_f64("total_wind_generation_mwh", sum_wind.total());
    jw.field_f64("total_generation_mwh", sum_solar.total() + sum_wind.total());
    if let Some(wf) = weibull {
        jw.field_f64("annual_gen_weibull_k", wf.shape_k);
        jw.field_f64("annual_gen_weibull_c", wf.scale_c);
        jw.field_f64("annual_gen_weibull_se_k", wf.std_err_k);
        jw.field_f64("annual_gen_weibull_se_c", wf.std_err_c);
    }
    jw.begin_array_field("monthly_generation_mwh");
    for val in monthly_tot {
        jw.push_f64(val);
    }
    jw.end_array();
    jw.field_usize("threads", threads);
    jw.field_f64("elapsed_ms", elapsed_ms);
    jw.end_object();
    Ok(jw.finish())
}

fn cmd_estimate(args: &[String]) -> Result<String> {
    let input = find_flag(args, "--input").ok_or_else(|| WindsolarError::InvalidInput {
        field: "--input",
        reason: "missing required --input CSV path".to_string(),
    })?;
    let output_path = find_flag(args, "--output");
    let threads_opt = parse_opt_threads(args)?;
    let threads_used = effective_thread_count(threads_opt);
    let reps = parse_usize_flag(args, "--reps", 500)?;
    let horizon = parse_usize_flag(args, "--horizon", 30)?;
    let block_h = parse_usize_flag(args, "--block-hours", 168)?;
    let seed = parse_usize_flag(args, "--seed", 2026_0101)? as u64;
    let decomp_model = parse_decomp_model(args)?;
    let tech_policy = parse_tech_policy(args)?;
    let calm_threshold = parse_f64_flag(args, "--calm-threshold", 0.0)?;

    let t0 = Instant::now();
    if is_eia923_file(Path::new(input)) {
        let json = cmd_estimate_eia923(input, threads_used, t0)?;
        if let Some(out) = output_path {
            write_json_file(Path::new(out), &json)?;
        }
        return Ok(json);
    }

    let cols = load_hourly_sites_columnar(Path::new(input))?;
    let min_hours = cols.iter().map(|c| c.day_of_year.len()).min().unwrap_or(0);
    let max_hours = cols.iter().map(|c| c.day_of_year.len()).max().unwrap_or(0);
    let inputs = build_site_inputs_from_columnar(cols, decomp_model, tech_policy, calm_threshold)?;
    let sync = min_hours == max_hours;

    let bootstrap_cfg = BootstrapConfig {
        horizon_years: horizon,
        hours_per_year: min_hours.clamp(1, 8760),
        n_replications: reps,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: block_h.min(min_hours.max(1)),
        },
        synchronize_sites: sync,
        seed,
        num_threads: threads_opt,
        ..BootstrapConfig::default()
    };

    let summary = simulate_fleet_parallel(&inputs, &bootstrap_cfg)?;
    let agg = compute_fleet_aggregates(&summary);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_str("command", "estimate");
    jw.field_str("input", input);
    jw.field_usize("threads", threads_used);
    jw.field_usize("n_replications", reps);
    jw.field_usize("horizon_years", horizon);
    write_fleet_estimate_fields(&mut jw, &summary, &agg);

    if summary.num_sites <= 16 {
        jw.begin_array_field("sites");
        for site in &summary.sites {
            jw.begin_object();
            jw.field_str("site_id", &site.site_id);
            jw.field_f64("capacity_mw", site.capacity_mw);
            jw.field_f64("capacity_factor", site.market_metrics.capacity_factor);
            jw.field_f64(
                "baseload_price_usd_mwh",
                site.market_metrics.baseload_price_usd_mwh,
            );
            jw.field_f64(
                "capture_price_usd_mwh",
                site.market_metrics.capture_price_usd_mwh,
            );
            jw.field_opt_f64("value_factor", site.market_metrics.value_factor);
            jw.field_f64("mean_array_efficiency", site.mean_array_efficiency);
            jw.field_f64("total_clipped_mwh", site.total_clipped_mwh);
            if let Some(wf) = site.weibull_fit {
                jw.field_f64("weibull_k", wf.shape_k);
                jw.field_f64("weibull_c", wf.scale_c);
                jw.field_f64("weibull_se_k", wf.std_err_k);
                jw.field_f64("weibull_se_c", wf.std_err_c);
                jw.field_f64("weibull_log_likelihood", wf.log_likelihood);
            }
            jw.field_f64("npv_p50_usd", site.risk.horizon_npv_risk.p50);
            jw.field_f64("npv_p90_usd", site.risk.horizon_npv_risk.p90);
            jw.field_f64("npv_p99_usd", site.risk.horizon_npv_risk.p99);
            jw.field_f64("p90_to_p50_ratio", site.risk.p90_to_p50_ratio);
            jw.end_object();
        }
        jw.end_array();
    }

    jw.field_f64("elapsed_ms", elapsed_ms);
    jw.end_object();
    let json = jw.finish();

    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    Ok(json)
}

fn cmd_parity(args: &[String]) -> Result<String> {
    let input = find_flag(args, "--input").ok_or_else(|| WindsolarError::InvalidInput {
        field: "--input",
        reason: "missing required --input CSV path".to_string(),
    })?;
    let output_path = find_flag(args, "--output");
    let threads_opt = parse_opt_threads(args)?;
    let reps = parse_usize_flag(args, "--reps", 1000)?;
    let horizon = parse_usize_flag(args, "--horizon", 30)?;
    let block_h = parse_usize_flag(args, "--block-hours", 168)?;
    let seed = parse_usize_flag(args, "--seed", 2026_0101)? as u64;

    let t0 = Instant::now();
    let cols = load_hourly_sites_columnar(Path::new(input))?;
    let n_sites = cols.len();
    let total_rows: usize = cols.iter().map(|c| c.day_of_year.len()).sum();
    let site = &cols[0];
    let n = site.day_of_year.len();

    let loc = SiteLocation {
        latitude_deg: site.latitude_deg,
        longitude_deg: site.longitude_deg,
        elevation_m: site.elevation_m,
        pressure_pa: site.pressure_pa,
    };
    let pos_cfg = SolarPositionConfig::default();
    let mut pv_spec = PvSystemSpec::default();
    if let Some(cap_mw) = site.capacity_mw {
        if cap_mw > 0.0 {
            pv_spec.dc_capacity_kw = cap_mw * 1000.0 * pv_spec.dc_ac_ratio;
        }
    }
    if let Some(tilt) = site.tilt_deg {
        pv_spec.array_geometry.tilt_deg = tilt.clamp(0.0, 90.0);
    }
    if let Some(az) = site.azimuth_deg {
        pv_spec.array_geometry.azimuth_deg = az.rem_euclid(360.0);
    }

    // 1. Exact hourly solar physics (both Erbs and DISC) + PreparedSolarSite consistency check
    let prepared_solar =
        PreparedSolarSite::new(&loc, &pos_cfg, DecompositionModel::Erbs, &pv_spec)?;
    let mut solar_gen_mw = Vec::with_capacity(n);
    let mut sum_zenith = KahanSum::new();
    let mut sum_azimuth = KahanSum::new();
    let mut sum_am_rel = KahanSum::new();
    let mut sum_am_abs = KahanSum::new();
    let mut daylight_hours = 0_usize;
    let mut sum_ghi = KahanSum::new();
    let mut sum_erbs_dni = KahanSum::new();
    let mut sum_erbs_dhi = KahanSum::new();
    let mut sum_erbs_poa = KahanSum::new();
    let mut sum_disc_dni = KahanSum::new();
    let mut sum_disc_dhi = KahanSum::new();
    let mut sum_disc_poa = KahanSum::new();
    let mut sum_tcell = KahanSum::new();
    let mut sum_dc_kw = KahanSum::new();
    let mut sum_ac_kw = KahanSum::new();
    let mut sum_clip_kw = KahanSum::new();
    let mut max_prepared_diff_kw = 0.0_f64;
    let mut peak_ghi_idx = 0_usize;
    let mut peak_ghi_val = -1.0_f64;

    for t in 0..n {
        let ts = SolarTimestamp {
            day_of_year: site.day_of_year[t],
            hour_utc: site.hour_utc[t],
        };
        let ghi = site.ghi_w_m2[t];
        if ghi > peak_ghi_val {
            peak_ghi_val = ghi;
            peak_ghi_idx = t;
        }
        let temp = site.temp_air_c[t];
        let ws = site.wind_speed_m_s[t];

        let hr_erbs = simulate_solar_hour(
            &loc,
            ts,
            ghi,
            temp,
            ws,
            &pos_cfg,
            DecompositionModel::Erbs,
            &pv_spec,
        )?;
        let hr_disc = simulate_solar_hour(
            &loc,
            ts,
            ghi,
            temp,
            ws,
            &pos_cfg,
            DecompositionModel::Disc,
            &pv_spec,
        )?;
        let (prep_ac, _) =
            prepared_solar.eval_hour_ac_clip_kw(ts.day_of_year, ts.hour_utc, ghi, temp, ws)?;
        max_prepared_diff_kw = max_prepared_diff_kw.max((prep_ac - hr_erbs.pv.p_ac_kw).abs());

        sum_zenith.add(hr_erbs.position.zenith_deg);
        sum_azimuth.add(hr_erbs.position.azimuth_deg);
        if let (Some(amr), Some(ama)) = (
            hr_erbs.position.air_mass_relative,
            hr_erbs.position.air_mass_absolute,
        ) {
            daylight_hours += 1;
            sum_am_rel.add(amr);
            sum_am_abs.add(ama);
        }
        sum_ghi.add(ghi);
        sum_erbs_dni.add(hr_erbs.irradiance.dni_w_m2);
        sum_erbs_dhi.add(hr_erbs.irradiance.dhi_w_m2);
        sum_erbs_poa.add(hr_erbs.poa.poa_global_w_m2);
        sum_disc_dni.add(hr_disc.irradiance.dni_w_m2);
        sum_disc_dhi.add(hr_disc.irradiance.dhi_w_m2);
        sum_disc_poa.add(hr_disc.poa.poa_global_w_m2);
        sum_tcell.add(hr_erbs.pv.cell_temp_c);
        sum_dc_kw.add(hr_erbs.pv.p_dc_kw);
        sum_ac_kw.add(hr_erbs.pv.p_ac_kw);
        sum_clip_kw.add(hr_erbs.pv.clipped_kw);
        solar_gen_mw.push(hr_erbs.pv.p_ac_kw * 1e-3);
    }

    let solar_cap_mw = pv_spec.ac_capacity_kw() * 1e-3;
    let solar_metrics =
        compute_market_metrics(&solar_gen_mw, &site.lmp_usd_mwh, solar_cap_mw, 1.0)?;

    // Sample hours for point-by-point exact parity verification
    let mut sample_indices: Vec<usize> = Vec::with_capacity(8);
    let step = (n / 6).max(1);
    let mut cur = 0;
    while cur < n && sample_indices.len() < 6 {
        sample_indices.push(cur);
        cur += step;
    }
    if !sample_indices.contains(&peak_ghi_idx) {
        sample_indices.push(peak_ghi_idx);
    }
    sample_indices.sort_unstable();

    // 2. Exact wind physics: Weibull MLE + IEC cubic-spline power curve + Jensen wake array factor
    let pc = default_turbine_curve()?;
    let layout = default_four_turbine_layout(pc.clone());
    let pressure_pa = match loc.pressure_pa {
        Some(p) => p,
        None => standard_pressure_pa(loc.elevation_m)?,
    };
    let mut hub_speeds = Vec::with_capacity(n);
    let mut has_non_positive = false;
    for &v_ref in &site.wind_speed_m_s {
        if v_ref <= 0.0 {
            has_non_positive = true;
        }
        hub_speeds.push(shear_extrapolate(
            v_ref,
            10.0,
            pc.spec.hub_height_m,
            1.0 / 7.0,
        )?);
    }
    let calm_mode = if has_non_positive {
        CalmHandling::CensoredCalmFraction { threshold: 0.0 }
    } else {
        CalmHandling::RejectNonPositive
    };
    let weibull_hub = fit_weibull_mle(&hub_speeds, calm_mode, &NewtonConfig::default())?;
    let weibull_ref = fit_weibull_mle(&site.wind_speed_m_s, calm_mode, &NewtonConfig::default())?;
    let hub_mpd = weibull_mean_power_density(
        weibull_hub.shape_k,
        weibull_hub.scale_c,
        STD_AIR_DENSITY_KG_M3,
    )?;

    let prepared_farm = PreparedWindFarm::new(&layout)?;
    let mut wake_ws = WakeWorkspace::new(prepared_farm.n_turbines());
    let mut wind_gen_mw = Vec::with_capacity(n);
    let mut sum_wind_gross_kw = KahanSum::new();
    let mut sum_wind_net_kw = KahanSum::new();
    for t in 0..n {
        let rho = air_density_from_temp_pressure(site.temp_air_c[t], pressure_pa)?;
        let (gross_kw, net_kw) = prepared_farm.eval_hour_gross_net_kw(
            hub_speeds[t],
            site.wind_dir_deg[t],
            rho,
            &mut wake_ws,
        )?;
        sum_wind_gross_kw.add(gross_kw);
        sum_wind_net_kw.add(net_kw);
        wind_gen_mw.push(net_kw * 1e-3);
    }
    let wind_gross_mwh = sum_wind_gross_kw.total() * 1e-3;
    let wind_net_mwh = sum_wind_net_kw.total() * 1e-3;
    let wind_array_eff = if wind_gross_mwh > 0.0 {
        (wind_net_mwh / wind_gross_mwh).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let wind_cap_mw = (layout.turbines.len() as f64) * pc.spec.rated_power_kw * 1e-3;
    let wind_metrics = compute_market_metrics(&wind_gen_mw, &site.lmp_usd_mwh, wind_cap_mw, 1.0)?;

    // Canonical single-state turbine spline & Jensen wake parity anchors
    let spline_8ms = pc.eval_kw(8.0, STD_AIR_DENSITY_KG_M3)?;
    let spline_8_5ms = pc.eval_kw(8.5, STD_AIR_DENSITY_KG_M3)?;
    let spline_11ms = pc.eval_kw(11.0, STD_AIR_DENSITY_KG_M3)?;
    let two_turb_layout = WindFarmLayout {
        turbines: vec![
            TurbineCoord { x_m: 0.0, y_m: 0.0 },
            TurbineCoord {
                x_m: 7.0 * pc.spec.rotor_diameter_m,
                y_m: 0.0,
            },
        ],
        power_curve: pc.clone(),
        wake_spec: WakeModelSpec {
            wake_decay_k: JENSEN_WAKE_DECAY_ONSHORE,
            ..WakeModelSpec::default()
        },
    };
    let wake_2t = evaluate_farm_wake(&two_turb_layout, 8.5, 270.0, STD_AIR_DENSITY_KG_M3)?;
    let wake_4t = evaluate_farm_wake(&layout, 8.5, 270.0, STD_AIR_DENSITY_KG_M3)?;

    // 3. 30-year Circular Block Bootstrap P50/P90/P99 revenue risk (solar, wind, synchronized portfolio)
    let boot_cfg = BootstrapConfig {
        horizon_years: horizon,
        hours_per_year: n.min(8760),
        n_replications: reps,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: block_h.min(n),
        },
        synchronize_sites: true,
        seed,
        num_threads: threads_opt,
        ..BootstrapConfig::default()
    };
    let solar_series = SiteHourlySeries {
        site_id: format!("{}-SOLAR", site.site_id),
        capacity_mw: solar_cap_mw,
        generation_mw: solar_gen_mw,
        price_usd_mwh: site.lmp_usd_mwh.clone(),
        dt_hours: 1.0,
    };
    let wind_series = SiteHourlySeries {
        site_id: format!("{}-WIND", site.site_id),
        capacity_mw: wind_cap_mw,
        generation_mw: wind_gen_mw,
        price_usd_mwh: site.lmp_usd_mwh.clone(),
        dt_hours: 1.0,
    };
    let portfolio_risk = bootstrap_portfolio_risk(&[solar_series, wind_series], &boot_cfg)?;
    let solar_risk = &portfolio_risk.site_results[0];
    let wind_risk = &portfolio_risk.site_results[1];

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_str("command", "parity");
    jw.field_str("input", input);
    jw.field_str("site_id", &site.site_id);
    jw.field_usize("n_sites", n_sites);
    jw.field_usize("n_rows", total_rows);
    jw.field_usize("n_hours", n);

    jw.begin_object_field("solar");
    jw.field_usize("daylight_hours", daylight_hours);
    jw.field_f64("mean_zenith_deg", sum_zenith.total() / (n as f64));
    jw.field_f64("mean_azimuth_deg", sum_azimuth.total() / (n as f64));
    jw.field_opt_f64(
        "mean_air_mass_relative",
        if daylight_hours > 0 {
            Some(sum_am_rel.total() / (daylight_hours as f64))
        } else {
            None
        },
    );
    jw.field_opt_f64(
        "mean_air_mass_absolute",
        if daylight_hours > 0 {
            Some(sum_am_abs.total() / (daylight_hours as f64))
        } else {
            None
        },
    );
    jw.field_f64("total_ghi_kwh_m2", sum_ghi.total() * 1e-3);
    jw.field_f64("erbs_total_dni_kwh_m2", sum_erbs_dni.total() * 1e-3);
    jw.field_f64("erbs_total_dhi_kwh_m2", sum_erbs_dhi.total() * 1e-3);
    jw.field_f64("erbs_total_poa_kwh_m2", sum_erbs_poa.total() * 1e-3);
    jw.field_f64("disc_total_dni_kwh_m2", sum_disc_dni.total() * 1e-3);
    jw.field_f64("disc_total_dhi_kwh_m2", sum_disc_dhi.total() * 1e-3);
    jw.field_f64("disc_total_poa_kwh_m2", sum_disc_poa.total() * 1e-3);
    jw.field_f64("mean_cell_temp_c", sum_tcell.total() / (n as f64));
    jw.field_f64("total_dc_mwh", sum_dc_kw.total() * 1e-3);
    jw.field_f64("total_ac_mwh", sum_ac_kw.total() * 1e-3);
    jw.field_f64("total_clipped_mwh", sum_clip_kw.total() * 1e-3);
    jw.field_f64("capacity_factor", solar_metrics.capacity_factor);
    jw.field_f64(
        "baseload_price_usd_mwh",
        solar_metrics.baseload_price_usd_mwh,
    );
    jw.field_f64("capture_price_usd_mwh", solar_metrics.capture_price_usd_mwh);
    jw.field_opt_f64("value_factor", solar_metrics.value_factor);
    jw.field_f64("profile_cost_usd_mwh", solar_metrics.profile_cost_usd_mwh);
    jw.field_f64("gen_price_correlation", solar_metrics.gen_price_correlation);
    jw.field_usize("negative_price_hours", solar_metrics.negative_price_hours);
    jw.field_f64(
        "curtailed_revenue_delta_usd",
        solar_metrics.curtailed_revenue_delta_usd,
    );
    jw.field_f64_exact("prepared_max_abs_diff_kw", max_prepared_diff_kw);

    jw.begin_array_field("sample_hours");
    for idx in sample_indices {
        let ts = SolarTimestamp {
            day_of_year: site.day_of_year[idx],
            hour_utc: site.hour_utc[idx],
        };
        let erbs = simulate_solar_hour(
            &loc,
            ts,
            site.ghi_w_m2[idx],
            site.temp_air_c[idx],
            site.wind_speed_m_s[idx],
            &pos_cfg,
            DecompositionModel::Erbs,
            &pv_spec,
        )?;
        let disc = simulate_solar_hour(
            &loc,
            ts,
            site.ghi_w_m2[idx],
            site.temp_air_c[idx],
            site.wind_speed_m_s[idx],
            &pos_cfg,
            DecompositionModel::Disc,
            &pv_spec,
        )?;
        jw.begin_object();
        jw.field_usize("hour_idx", idx);
        jw.field_usize("day_of_year", usize::from(ts.day_of_year));
        jw.field_f64("hour_utc", ts.hour_utc);
        jw.field_f64("zenith_deg", erbs.position.zenith_deg);
        jw.field_f64("azimuth_deg", erbs.position.azimuth_deg);
        jw.field_opt_f64("air_mass_relative", erbs.position.air_mass_relative);
        jw.field_opt_f64("air_mass_absolute", erbs.position.air_mass_absolute);
        jw.field_f64("erbs_dni_w_m2", erbs.irradiance.dni_w_m2);
        jw.field_f64("erbs_dhi_w_m2", erbs.irradiance.dhi_w_m2);
        jw.field_f64("disc_dni_w_m2", disc.irradiance.dni_w_m2);
        jw.field_f64("disc_dhi_w_m2", disc.irradiance.dhi_w_m2);
        jw.field_f64("poa_global_w_m2", erbs.poa.poa_global_w_m2);
        jw.field_f64("aoi_deg", erbs.poa.angle_of_incidence_deg);
        jw.field_f64("cell_temp_c", erbs.pv.cell_temp_c);
        jw.field_f64("p_dc_kw", erbs.pv.p_dc_kw);
        jw.field_f64("p_ac_kw", erbs.pv.p_ac_kw);
        jw.field_f64("clipped_kw", erbs.pv.clipped_kw);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    jw.begin_object_field("wind");
    jw.field_usize("n_valid", weibull_hub.n_valid);
    jw.field_usize("n_censored_calm", weibull_hub.n_censored_calm);
    jw.field_f64("weibull_hub_k", weibull_hub.shape_k);
    jw.field_f64("weibull_hub_c", weibull_hub.scale_c);
    jw.field_f64("weibull_hub_bias_corrected_k", weibull_hub.bias_corrected_k);
    jw.field_f64("weibull_hub_se_k", weibull_hub.std_err_k);
    jw.field_f64("weibull_hub_se_c", weibull_hub.std_err_c);
    jw.field_f64("weibull_hub_cov_kc", weibull_hub.cov_kc);
    jw.field_f64("weibull_hub_log_likelihood", weibull_hub.log_likelihood);
    jw.field_f64("weibull_hub_aic", weibull_hub.aic);
    jw.field_f64("weibull_hub_bic", weibull_hub.bic);
    jw.field_f64("weibull_hub_mean_speed", weibull_hub.mean_speed);
    jw.field_f64("weibull_hub_variance", weibull_hub.variance);
    jw.field_f64("weibull_hub_mean_power_density_w_m2", hub_mpd);
    jw.field_usize("weibull_hub_iterations", weibull_hub.iterations);
    jw.field_f64_exact("weibull_hub_score_residual", weibull_hub.score_residual);
    jw.field_f64("weibull_ref_k", weibull_ref.shape_k);
    jw.field_f64("weibull_ref_c", weibull_ref.scale_c);
    jw.field_f64("weibull_ref_se_k", weibull_ref.std_err_k);
    jw.field_f64("weibull_ref_se_c", weibull_ref.std_err_c);
    jw.field_f64("weibull_ref_log_likelihood", weibull_ref.log_likelihood);
    jw.field_f64("spline_eval_8ms_kw", spline_8ms);
    jw.field_f64("spline_eval_8_5ms_kw", spline_8_5ms);
    jw.field_f64("spline_eval_11ms_kw", spline_11ms);
    jw.field_f64("canonical_2turbine_deficit", wake_2t.velocity_deficits[1]);
    jw.field_f64(
        "canonical_2turbine_array_efficiency",
        wake_2t.array_efficiency,
    );
    jw.field_f64(
        "canonical_4turbine_array_efficiency",
        wake_4t.array_efficiency,
    );
    jw.field_f64("gross_generation_mwh", wind_gross_mwh);
    jw.field_f64("net_generation_mwh", wind_net_mwh);
    jw.field_f64("mean_array_efficiency", wind_array_eff);
    jw.field_f64("mean_wake_loss_frac", 1.0 - wind_array_eff);
    jw.field_f64("capacity_factor", wind_metrics.capacity_factor);
    jw.field_f64("capture_price_usd_mwh", wind_metrics.capture_price_usd_mwh);
    jw.field_opt_f64("value_factor", wind_metrics.value_factor);
    jw.field_f64("profile_cost_usd_mwh", wind_metrics.profile_cost_usd_mwh);
    jw.field_f64("gen_price_correlation", wind_metrics.gen_price_correlation);
    jw.end_object();

    jw.begin_object_field("risk");
    jw.field_usize("horizon_years", horizon);
    jw.field_usize("n_replications", reps);
    jw.field_usize("block_len_hours", block_h.min(n));
    jw.field_f64("solar_npv_mean_usd", solar_risk.horizon_npv_risk.mean);
    jw.field_f64("solar_npv_std_usd", solar_risk.horizon_npv_risk.std_dev);
    jw.field_f64("solar_npv_p50_usd", solar_risk.horizon_npv_risk.p50);
    jw.field_f64("solar_npv_p90_usd", solar_risk.horizon_npv_risk.p90);
    jw.field_f64("solar_npv_p99_usd", solar_risk.horizon_npv_risk.p99);
    jw.field_f64("solar_cvar_p90_usd", solar_risk.horizon_npv_risk.cvar_p90);
    jw.field_f64("solar_p90_to_p50_ratio", solar_risk.p90_to_p50_ratio);
    jw.field_f64("solar_cf_p50", solar_risk.capacity_factor_risk.p50);
    jw.field_f64("solar_cf_p90", solar_risk.capacity_factor_risk.p90);
    jw.field_f64("wind_npv_mean_usd", wind_risk.horizon_npv_risk.mean);
    jw.field_f64("wind_npv_std_usd", wind_risk.horizon_npv_risk.std_dev);
    jw.field_f64("wind_npv_p50_usd", wind_risk.horizon_npv_risk.p50);
    jw.field_f64("wind_npv_p90_usd", wind_risk.horizon_npv_risk.p90);
    jw.field_f64("wind_npv_p99_usd", wind_risk.horizon_npv_risk.p99);
    jw.field_f64("wind_cvar_p90_usd", wind_risk.horizon_npv_risk.cvar_p90);
    jw.field_f64("wind_p90_to_p50_ratio", wind_risk.p90_to_p50_ratio);
    jw.field_f64("wind_cf_p50", wind_risk.capacity_factor_risk.p50);
    jw.field_f64("wind_cf_p90", wind_risk.capacity_factor_risk.p90);
    jw.field_f64(
        "portfolio_npv_p50_usd",
        portfolio_risk.portfolio_npv_risk.p50,
    );
    jw.field_f64(
        "portfolio_npv_p90_usd",
        portfolio_risk.portfolio_npv_risk.p90,
    );
    jw.field_f64(
        "portfolio_npv_p99_usd",
        portfolio_risk.portfolio_npv_risk.p99,
    );
    jw.field_f64(
        "diversification_benefit_p90_usd",
        portfolio_risk.diversification_benefit_p90_usd,
    );
    jw.end_object();

    jw.field_f64("elapsed_ms", elapsed_ms);
    jw.end_object();
    let json = jw.finish();

    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    Ok(json)
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn cmd_bench(args: &[String]) -> Result<String> {
    let input_opt = find_flag(args, "--input");
    let output_path = find_flag(args, "--output");
    let runs = parse_usize_flag(args, "--runs", 3)?;
    if runs == 0 {
        return Err(WindsolarError::InvalidInput {
            field: "--runs",
            reason: "--runs must be >= 1".to_string(),
        });
    }
    let threads_opt = parse_opt_threads(args)?;
    let threads_used = effective_thread_count(threads_opt);
    let reps = parse_usize_flag(args, "--reps", 500)?;
    let horizon = parse_usize_flag(args, "--horizon", 30)?;
    let block_h = parse_usize_flag(args, "--block-hours", 168)?;
    let seed = parse_usize_flag(args, "--seed", 2026_0101)? as u64;
    let decomp_model = parse_decomp_model(args)?;
    let tech_policy = parse_tech_policy(args)?;
    let calm_threshold = parse_f64_flag(args, "--calm-threshold", 0.0)?;

    let (cold_e2e_ms, warm_e2e_ms, warm_compute_ms, threads_1_compute_ms, summary) =
        if let Some(input_str) = input_opt {
            let input_path = Path::new(input_str);
            // Cold end-to-end run (includes first disk read + parse + physics + 30-yr bootstrap)
            let t_cold = Instant::now();
            let cols_cold = load_hourly_sites_columnar(input_path)?;
            let min_h = cols_cold
                .iter()
                .map(|c| c.day_of_year.len())
                .min()
                .unwrap_or(1);
            let max_h = cols_cold
                .iter()
                .map(|c| c.day_of_year.len())
                .max()
                .unwrap_or(1);
            let inputs_cold = build_site_inputs_from_columnar(
                cols_cold,
                decomp_model,
                tech_policy,
                calm_threshold,
            )?;
            let cfg = BootstrapConfig {
                horizon_years: horizon,
                hours_per_year: min_h.clamp(1, 8760),
                n_replications: reps,
                method: BootstrapMethod::CircularBlock {
                    block_len_hours: block_h.min(min_h.max(1)),
                },
                synchronize_sites: min_h == max_h,
                seed,
                num_threads: threads_opt,
                ..BootstrapConfig::default()
            };
            let mut last_summary = simulate_fleet_parallel(&inputs_cold, &cfg)?;
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

            // Warm end-to-end runs
            let mut e2e_times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = Instant::now();
                let cols = load_hourly_sites_columnar(input_path)?;
                let inputs = build_site_inputs_from_columnar(
                    cols,
                    decomp_model,
                    tech_policy,
                    calm_threshold,
                )?;
                last_summary = simulate_fleet_parallel(&inputs, &cfg)?;
                e2e_times.push(t.elapsed().as_secs_f64() * 1000.0);
            }

            // Warm compute-only runs (in-memory inputs already loaded)
            let mut comp_times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = Instant::now();
                last_summary = simulate_fleet_parallel(&inputs_cold, &cfg)?;
                comp_times.push(t.elapsed().as_secs_f64() * 1000.0);
            }

            let t1_ms = if threads_used == 1 {
                median_f64(&comp_times)
            } else {
                let cfg_1t = BootstrapConfig {
                    num_threads: Some(1),
                    ..cfg
                };
                let t1 = Instant::now();
                let _ = simulate_fleet_parallel(&inputs_cold, &cfg_1t)?;
                t1.elapsed().as_secs_f64() * 1000.0
            };

            (cold_ms, e2e_times, comp_times, t1_ms, last_summary)
        } else {
            let n_sites = parse_usize_flag(args, "--sites", 500)?;
            let n_hours = parse_usize_flag(args, "--hours", 8760)?;
            let inputs = build_synthetic_fleet(n_sites, n_hours, seed, tech_policy)?;
            let cfg = BootstrapConfig {
                horizon_years: horizon,
                hours_per_year: n_hours.min(8760),
                n_replications: reps,
                method: BootstrapMethod::CircularBlock {
                    block_len_hours: block_h.min(n_hours),
                },
                synchronize_sites: true,
                seed,
                num_threads: threads_opt,
                ..BootstrapConfig::default()
            };
            let t_cold = Instant::now();
            let mut last_summary = simulate_fleet_parallel(&inputs, &cfg)?;
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

            let mut comp_times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = Instant::now();
                last_summary = simulate_fleet_parallel(&inputs, &cfg)?;
                comp_times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let t1_ms = if threads_used == 1 {
                median_f64(&comp_times)
            } else {
                let cfg_1t = BootstrapConfig {
                    num_threads: Some(1),
                    ..cfg
                };
                let t1 = Instant::now();
                let _ = simulate_fleet_parallel(&inputs, &cfg_1t)?;
                t1.elapsed().as_secs_f64() * 1000.0
            };
            (cold_ms, comp_times.clone(), comp_times, t1_ms, last_summary)
        };

    let median_e2e_ms = median_f64(&warm_e2e_ms);
    let min_e2e_ms = warm_e2e_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let median_compute_ms = median_f64(&warm_compute_ms);
    let min_compute_ms = warm_compute_ms
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let throughput = if median_compute_ms > 0.0 {
        (summary.total_site_hours as f64) / (median_compute_ms * 1e-3)
    } else {
        0.0
    };
    let scaling_speedup = if median_compute_ms > 0.0 {
        threads_1_compute_ms / median_compute_ms
    } else {
        1.0
    };
    let agg = compute_fleet_aggregates(&summary);

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_str("command", "bench");
    if let Some(inp) = input_opt {
        jw.field_str("input", inp);
    } else {
        jw.field_str("input", "synthetic");
    }
    jw.field_usize("runs", runs);
    jw.field_usize("threads", threads_used);
    jw.field_usize("n_replications", reps);
    jw.field_usize("horizon_years", horizon);
    jw.field_f64("cold_e2e_ms", cold_e2e_ms);
    jw.field_f64("scale_ms_median", median_e2e_ms);
    jw.field_f64("scale_compute_ms_median", median_compute_ms);
    jw.field_f64("median_ms", median_e2e_ms);
    jw.field_f64("median_e2e_ms", median_e2e_ms);
    jw.field_f64("min_e2e_ms", min_e2e_ms);
    jw.field_f64("median_compute_ms", median_compute_ms);
    jw.field_f64("min_compute_ms", min_compute_ms);
    jw.field_f64("throughput_site_hours_per_sec", throughput);

    jw.begin_object_field("threads_scaling");
    jw.field_f64("threads_1_ms", threads_1_compute_ms);
    jw.field_usize("threads_n", threads_used);
    jw.field_f64("threads_n_ms", median_compute_ms);
    jw.field_f64("speedup", scaling_speedup);
    jw.end_object();

    jw.begin_array_field("warm_e2e_runs_ms");
    for &ms in &warm_e2e_ms {
        jw.push_f64(ms);
    }
    jw.end_array();

    jw.begin_array_field("warm_compute_runs_ms");
    for &ms in &warm_compute_ms {
        jw.push_f64(ms);
    }
    jw.end_array();

    write_fleet_estimate_fields(&mut jw, &summary, &agg);
    jw.end_object();
    let json = jw.finish();

    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    Ok(json)
}

fn cmd_demo(args: &[String]) -> Result<String> {
    let threads_opt = parse_opt_threads(args)?;
    let threads_used = effective_thread_count(threads_opt);
    let as_json = has_flag(args, "--json");

    let t0 = Instant::now();
    let n_hours = 8760_usize;
    let pc = default_turbine_curve()?;

    let site_specs: [(&str, f64, f64, f64, bool, f64, f64); 4] = [
        ("PHOENIX-PV", 33.4484, -112.0740, 331.0, false, 1.9, 5.2),
        ("SWEETWATER-WND", 32.4709, -100.4059, 660.0, true, 2.25, 8.6),
        ("MOJAVE-PV", 35.0110, -115.4734, 840.0, false, 1.85, 5.8),
        ("STORY-IA-WND", 42.0308, -93.6319, 290.0, true, 2.15, 8.1),
    ];

    let mut inputs = Vec::with_capacity(4);
    for (idx, &(name, lat, lon, elev, is_wind, wk, wc)) in site_specs.iter().enumerate() {
        let mut rng = Xoshiro256PlusPlus::from_seed_and_stream(2026_0501, idx as u64);
        let mut day_of_year = Vec::with_capacity(n_hours);
        let mut hour_utc = Vec::with_capacity(n_hours);
        let mut ghi_w_m2 = Vec::with_capacity(n_hours);
        let mut temp_air_c = Vec::with_capacity(n_hours);
        let mut wind_speed_m_s = Vec::with_capacity(n_hours);
        let mut wind_dir_deg = Vec::with_capacity(n_hours);
        let mut lmp_usd_mwh = Vec::with_capacity(n_hours);

        for h in 0..n_hours {
            let doy = ((h / 24) % 365 + 1) as u16;
            let hr = (h % 24) as f64 + 0.5;
            let local_h = (hr + lon / 15.0).rem_euclid(24.0);
            let sun = ((local_h - 6.0) * std::f64::consts::PI / 12.0)
                .sin()
                .max(0.0);
            let season =
                0.72 + 0.28 * (2.0 * std::f64::consts::PI * (f64::from(doy) - 80.0) / 365.0).sin();
            let ghi = 980.0 * sun * season * (0.86 + 0.14 * rng.next_f64());
            let temp = if lat > 38.0 {
                8.0 + 14.0 * season + 5.0 * sun
            } else {
                18.0 + 12.0 * season + 6.0 * sun
            };
            // Wind peaks modestly at night/winter, creating realistic solar-wind anti-correlation
            let diurnal_wind = 1.0 - 0.14 * sun;
            let ws = (rng.sample_weibull(wk, wc)? * diurnal_wind).max(0.2);
            let wd = (255.0 + 45.0 * rng.sample_standard_normal()).rem_euclid(360.0);
            // Duck-curve LMP: evening peak, midday solar depression
            let lmp = 42.0 + 20.0 * ((local_h - 19.0) * std::f64::consts::PI / 12.0).cos()
                - 0.018 * ghi
                + 4.5 * rng.sample_standard_normal();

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
                layout: default_four_turbine_layout(pc.clone()),
                anemometer_height_m: 10.0,
                shear_alpha: 1.0 / 7.0,
                calm_handling: CalmHandling::RejectNonPositive,
                weibull_newton: NewtonConfig::default(),
            }
        } else {
            SiteTechnology::SolarPv {
                spec: PvSystemSpec {
                    dc_capacity_kw: 120_000.0, // 100 MWac at 1.20 DC/AC
                    dc_ac_ratio: 1.20,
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
            site_id: name.to_string(),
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

    let cfg = BootstrapConfig {
        horizon_years: 30,
        hours_per_year: n_hours,
        n_replications: 1000,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 168,
        },
        synchronize_sites: true,
        seed: 2026_0501,
        num_threads: threads_opt,
        ..BootstrapConfig::default()
    };

    let summary = simulate_fleet_parallel(&inputs, &cfg)?;
    let agg = compute_fleet_aggregates(&summary);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let mut jw = JsonWriter::new();
        jw.begin_object();
        jw.field_str("command", "demo");
        jw.field_usize("threads", threads_used);
        write_fleet_estimate_fields(&mut jw, &summary, &agg);
        jw.field_f64("elapsed_ms", elapsed_ms);
        jw.end_object();
        return Ok(jw.finish());
    }

    let mut out = String::new();
    out.push_str(&format!(
        "windsolar {VERSION} — Hybrid Renewable Portfolio Demo (Pure Base Rust, {threads_used} threads)\n\
         ==========================================================================================\n\
         Fleet: {} sites | {} site-hours | {:.2} MWac | 30-yr Circular Block Bootstrap (B=1000, L=168h)\n\n\
         {:<16} {:>7} {:>7} {:>9} {:>7} {:>8} {:>11} {:>11}\n\
         ------------------------------------------------------------------------------------------\n",
        summary.num_sites,
        summary.total_site_hours,
        summary.total_capacity_mw,
        "SITE",
        "CAP MW",
        "CF %",
        "CAP $/MWh",
        "VF",
        "EFF/CLIP",
        "NPV P50 $M",
        "NPV P90 $M"
    ));

    for site in &summary.sites {
        let vf = site.market_metrics.value_factor.unwrap_or(0.0);
        let eff_str = if site.weibull_fit.is_some() {
            format!("{:>6.2}%", site.mean_array_efficiency * 100.0)
        } else {
            format!("{:>5.0}MWh", site.total_clipped_mwh)
        };
        out.push_str(&format!(
            "{:<16} {:>7.2} {:>6.2}% {:>9.2} {:>7.4} {:>8} {:>11.2} {:>11.2}\n",
            site.site_id,
            site.capacity_mw,
            site.market_metrics.capacity_factor * 100.0,
            site.market_metrics.capture_price_usd_mwh,
            vf,
            eff_str,
            site.risk.horizon_npv_risk.p50 * 1e-6,
            site.risk.horizon_npv_risk.p90 * 1e-6,
        ));
    }

    out.push_str("------------------------------------------------------------------------------------------\n");
    for site in &summary.sites {
        if let Some(wf) = site.weibull_fit {
            out.push_str(&format!(
                "Weibull MLE [{}]: k = {:.4} (SE {:.4}), c = {:.4} m/s (SE {:.4}), wake array eff = {:.2}%\n",
                site.site_id,
                wf.shape_k,
                wf.std_err_k,
                wf.scale_c,
                wf.std_err_c,
                site.mean_array_efficiency * 100.0
            ));
        }
    }

    out.push_str(&format!(
        "\nPortfolio Summary:\n\
         - Annual Generation:       {:>10.1} MWh (Fleet CF = {:.2}%)\n\
         - Capture Price / VF:      ${:>9.2}/MWh (VF = {:.4})\n\
         - 30-Yr Revenue NPV P50:   ${:>9.2}M\n\
         - 30-Yr Revenue NPV P90:   ${:>9.2}M (P90/P50 = {:.4})\n\
         - 30-Yr Revenue NPV P99:   ${:>9.2}M (CVaR P90 = ${:.2}M)\n\
         - P90 Diversification Gain:+${:>8.2}M vs sum of standalone P90s\n\
         - End-to-End Runtime:      {:>9.2} ms",
        summary.total_generation_mwh,
        summary.fleet_capacity_factor * 100.0,
        summary.fleet_capture_price_usd_mwh,
        agg.fleet_value_factor.unwrap_or(0.0),
        summary.portfolio_risk.portfolio_npv_risk.p50 * 1e-6,
        summary.portfolio_risk.portfolio_npv_risk.p90 * 1e-6,
        summary.portfolio_risk.portfolio_p90_to_p50_ratio,
        summary.portfolio_risk.portfolio_npv_risk.p99 * 1e-6,
        summary.portfolio_risk.portfolio_npv_risk.cvar_p90 * 1e-6,
        summary.portfolio_risk.diversification_benefit_p90_usd * 1e-6,
        elapsed_ms
    ));
    Ok(out)
}

fn cmd_solar_sim(args: &[String]) -> Result<String> {
    let lat = parse_f64_flag(args, "--lat", 33.4484)?;
    let lon = parse_f64_flag(args, "--lon", -112.0740)?;
    let elev = parse_f64_flag(args, "--elev", 331.0)?;
    let doy = parse_usize_flag(args, "--doy", 172)? as u16;
    let hour = parse_f64_flag(args, "--hour", 19.5)?;
    let ghi = parse_f64_flag(args, "--ghi", 920.0)?;
    let temp = parse_f64_flag(args, "--temp", 34.0)?;
    let wind = parse_f64_flag(args, "--wind", 3.5)?;
    let tilt = parse_f64_flag(args, "--tilt", 25.0)?;
    let model = parse_decomp_model(args)?;

    let loc = SiteLocation {
        latitude_deg: lat,
        longitude_deg: lon,
        elevation_m: elev,
        pressure_pa: None,
    };
    let ts = SolarTimestamp {
        day_of_year: doy,
        hour_utc: hour,
    };
    let spec = PvSystemSpec {
        array_geometry: ArrayGeometry {
            tilt_deg: tilt,
            ..ArrayGeometry::default()
        },
        ..PvSystemSpec::default()
    };
    let res = simulate_solar_hour(
        &loc,
        ts,
        ghi,
        temp,
        wind,
        &SolarPositionConfig::default(),
        model,
        &spec,
    )?;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_f64("zenith_deg", res.position.zenith_deg);
    jw.field_f64("azimuth_deg", res.position.azimuth_deg);
    jw.field_opt_f64("air_mass_absolute", res.position.air_mass_absolute);
    jw.field_f64("dni_w_m2", res.irradiance.dni_w_m2);
    jw.field_f64("dhi_w_m2", res.irradiance.dhi_w_m2);
    jw.field_f64("poa_global_w_m2", res.poa.poa_global_w_m2);
    jw.field_f64("cell_temp_c", res.pv.cell_temp_c);
    jw.field_f64("p_dc_kw", res.pv.p_dc_kw);
    jw.field_f64("p_ac_kw", res.pv.p_ac_kw);
    jw.field_f64("clipped_kw", res.pv.clipped_kw);
    jw.end_object();
    Ok(jw.finish())
}

fn cmd_weibull_mle(args: &[String]) -> Result<String> {
    let input = find_flag(args, "--input").ok_or_else(|| WindsolarError::InvalidInput {
        field: "--input",
        reason: "missing required --input CSV path".to_string(),
    })?;
    let col_name = find_flag(args, "--col").unwrap_or("wind_speed_m_s");
    let calm_handling = match find_flag(args, "--calm-threshold") {
        Some(s) => {
            let th = s.parse::<f64>().map_err(|e| WindsolarError::InvalidInput {
                field: "--calm-threshold",
                reason: format!("invalid float `{s}`: {e}"),
            })?;
            CalmHandling::CensoredCalmFraction { threshold: th }
        }
        None => CalmHandling::RejectNonPositive,
    };

    let tbl = CsvTable::from_file(Path::new(input), CsvOptions::default())?;
    let col = tbl.col_index(col_name)?;
    let mut speeds = Vec::with_capacity(tbl.rows.len());
    for r in 0..tbl.rows.len() {
        speeds.push(tbl.parse_f64(r, col)?);
    }

    let fit = fit_weibull_mle(&speeds, calm_handling, &NewtonConfig::default())?;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_usize("n_valid", fit.n_valid);
    jw.field_usize("n_censored_calm", fit.n_censored_calm);
    jw.field_f64("shape_k", fit.shape_k);
    jw.field_f64("scale_c", fit.scale_c);
    jw.field_f64("bias_corrected_k", fit.bias_corrected_k);
    jw.field_f64("std_err_k", fit.std_err_k);
    jw.field_f64("std_err_c", fit.std_err_c);
    jw.field_f64("log_likelihood", fit.log_likelihood);
    jw.field_f64("aic", fit.aic);
    jw.field_f64("bic", fit.bic);
    jw.field_usize("iterations", fit.iterations);
    jw.field_f64_exact("score_residual", fit.score_residual);
    jw.end_object();
    Ok(jw.finish())
}

fn cmd_wake_eval(args: &[String]) -> Result<String> {
    let n_turbines = parse_usize_flag(args, "--turbines", 16)?;
    let spacing_d = parse_f64_flag(args, "--spacing-d", 7.0)?;
    let speed = parse_f64_flag(args, "--speed", 8.5)?;
    let dir_deg = parse_f64_flag(args, "--dir", 270.0)?;
    let kw = parse_f64_flag(args, "--kw", 0.075)?;

    let pc = default_turbine_curve()?;
    let step = spacing_d * pc.spec.rotor_diameter_m;
    let side = ((n_turbines as f64).sqrt().ceil() as usize).max(1);
    let mut turbines = Vec::with_capacity(n_turbines);
    for i in 0..n_turbines {
        turbines.push(TurbineCoord {
            x_m: ((i % side) as f64) * step,
            y_m: ((i / side) as f64) * step,
        });
    }
    let layout = WindFarmLayout {
        turbines,
        power_curve: pc,
        wake_spec: WakeModelSpec {
            wake_decay_k: kw,
            ..WakeModelSpec::default()
        },
    };
    let res = evaluate_farm_wake(&layout, speed, dir_deg, STD_AIR_DENSITY_KG_M3)?;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_usize("n_turbines", n_turbines);
    jw.field_f64("gross_power_kw", res.gross_power_kw);
    jw.field_f64("net_power_kw", res.net_power_kw);
    jw.field_f64("array_efficiency", res.array_efficiency);
    jw.field_f64("wake_loss_frac", res.wake_loss_frac);
    jw.end_object();
    Ok(jw.finish())
}

fn cmd_risk_bootstrap(args: &[String]) -> Result<String> {
    let input = find_flag(args, "--input").ok_or_else(|| WindsolarError::InvalidInput {
        field: "--input",
        reason: "missing required --input CSV path".to_string(),
    })?;
    let cap_mw = parse_f64_flag(args, "--capacity-mw", 100.0)?;
    let reps = parse_usize_flag(args, "--reps", 1000)?;
    let horizon = parse_usize_flag(args, "--horizon", 30)?;
    let block_h = parse_usize_flag(args, "--block-hours", 168)?;
    let seed = parse_usize_flag(args, "--seed", 2026_0101)? as u64;
    let threads_opt = parse_opt_threads(args)?;

    let records = load_hourly_site_records(Path::new(input))?;
    if records.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "cli::risk_bootstrap",
        });
    }
    let spec = PvSystemSpec {
        dc_capacity_kw: cap_mw * 1000.0 * 1.20,
        dc_ac_ratio: 1.20,
        ..PvSystemSpec::default()
    };
    let pos_cfg = SolarPositionConfig::default();
    let mut gen_mw = Vec::with_capacity(records.len());
    let mut prices = Vec::with_capacity(records.len());
    for rec in &records {
        let loc = SiteLocation {
            latitude_deg: rec.latitude_deg,
            longitude_deg: rec.longitude_deg,
            elevation_m: rec.elevation_m,
            pressure_pa: rec.pressure_pa,
        };
        let ts = SolarTimestamp {
            day_of_year: rec.day_of_year,
            hour_utc: rec.hour_utc,
        };
        let hr = simulate_solar_hour(
            &loc,
            ts,
            rec.ghi_w_m2,
            rec.temp_air_c,
            rec.wind_speed_m_s,
            &pos_cfg,
            DecompositionModel::Erbs,
            &spec,
        )?;
        gen_mw.push(hr.pv.p_ac_kw * 1e-3);
        prices.push(rec.lmp_usd_mwh);
    }

    let series = SiteHourlySeries {
        site_id: records[0].site_id.clone(),
        capacity_mw: cap_mw,
        generation_mw: gen_mw,
        price_usd_mwh: prices,
        dt_hours: 1.0,
    };
    let cfg = BootstrapConfig {
        horizon_years: horizon,
        hours_per_year: records.len().min(8760),
        n_replications: reps,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: block_h.min(records.len()),
        },
        seed,
        num_threads: threads_opt,
        ..BootstrapConfig::default()
    };
    let risk = bootstrap_site_risk(&series, &cfg, 0)?;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_str("site_id", &risk.site_id);
    jw.field_f64("capacity_factor", risk.baseline_metrics.capacity_factor);
    jw.field_f64(
        "capture_price_usd_mwh",
        risk.baseline_metrics.capture_price_usd_mwh,
    );
    jw.field_opt_f64("value_factor", risk.baseline_metrics.value_factor);
    jw.field_f64("npv_p50_usd", risk.horizon_npv_risk.p50);
    jw.field_f64("npv_p90_usd", risk.horizon_npv_risk.p90);
    jw.field_f64("npv_p99_usd", risk.horizon_npv_risk.p99);
    jw.field_f64("p90_to_p50_ratio", risk.p90_to_p50_ratio);
    jw.end_object();
    Ok(jw.finish())
}

fn cmd_fleet_bench(args: &[String]) -> Result<String> {
    let n_sites = parse_usize_flag(args, "--sites", 50)?;
    let n_hours = parse_usize_flag(args, "--hours", 8760)?;
    let reps = parse_usize_flag(args, "--reps", 200)?;
    let threads = parse_opt_threads(args)?;
    let seed = parse_usize_flag(args, "--seed", 2026_0101)? as u64;

    let inputs = build_synthetic_fleet(n_sites, n_hours, seed, TechPolicy::Mixed)?;
    let cfg = BootstrapConfig {
        horizon_years: 30,
        hours_per_year: n_hours,
        n_replications: reps,
        method: BootstrapMethod::CircularBlock {
            block_len_hours: 168.min(n_hours),
        },
        seed,
        num_threads: threads,
        ..BootstrapConfig::default()
    };

    let t0 = Instant::now();
    let summary = simulate_fleet_parallel(&inputs, &cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut jw = JsonWriter::new();
    jw.begin_object();
    jw.field_usize("num_sites", summary.num_sites);
    jw.field_usize("total_site_hours", summary.total_site_hours);
    jw.field_f64("total_capacity_mw", summary.total_capacity_mw);
    jw.field_f64("total_generation_mwh", summary.total_generation_mwh);
    jw.field_f64("fleet_capacity_factor", summary.fleet_capacity_factor);
    jw.field_f64(
        "fleet_capture_price_usd_mwh",
        summary.fleet_capture_price_usd_mwh,
    );
    jw.field_f64(
        "portfolio_npv_p50_usd",
        summary.portfolio_risk.portfolio_npv_risk.p50,
    );
    jw.field_f64(
        "portfolio_npv_p90_usd",
        summary.portfolio_risk.portfolio_npv_risk.p90,
    );
    jw.field_f64(
        "portfolio_npv_p99_usd",
        summary.portfolio_risk.portfolio_npv_risk.p99,
    );
    jw.field_f64(
        "diversification_benefit_p90_usd",
        summary.portfolio_risk.diversification_benefit_p90_usd,
    );
    jw.field_f64("elapsed_ms", elapsed_ms);
    jw.end_object();
    Ok(jw.finish())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Some("-V") | Some("--version") => {
            let defaults = BootstrapConfig::default();
            println!(
                "windsolar {VERSION} (G_sc={SOLAR_CONSTANT_W_M2} W/m^2, rho_0={STD_AIR_DENSITY_KG_M3} kg/m^3, default_horizon={} yr)",
                defaults.horizon_years
            );
            return ExitCode::SUCCESS;
        }
        Some("estimate") => cmd_estimate(&args[1..]),
        Some("parity") => cmd_parity(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("demo") => cmd_demo(&args[1..]),
        Some("solar-sim") => cmd_solar_sim(&args[1..]),
        Some("weibull-mle") => cmd_weibull_mle(&args[1..]),
        Some("wake-eval") => cmd_wake_eval(&args[1..]),
        Some("risk-bootstrap") => cmd_risk_bootstrap(&args[1..]),
        Some("fleet-bench") => cmd_fleet_bench(&args[1..]),
        Some(other) => {
            eprintln!("windsolar: unknown argument `{other}`. Run `windsolar --help` for usage.");
            return ExitCode::from(2);
        }
    };

    match result {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("windsolar error: {err}");
            ExitCode::from(1)
        }
    }
}
