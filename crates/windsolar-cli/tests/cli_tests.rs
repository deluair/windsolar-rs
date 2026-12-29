//! Zero-dependency CLI integration tests for `windsolar-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn windsolar_bin() -> &'static str {
    env!("CARGO_BIN_EXE_windsolar")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(windsolar_bin())
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute windsolar binary: {e}"))
}

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("windsolar_cli_test_{prefix}_{pid}_{id}.{ext}"))
}

fn write_sample_hourly_csv(path: &Path, n_sites: usize, n_hours: usize) {
    let mut csv = String::from(
        "site_id,year,day_of_year,hour_utc,latitude_deg,longitude_deg,elevation_m,\
         ghi_w_m2,temp_air_c,wind_speed_m_s,wind_dir_deg,lmp_usd_mwh,\
         technology,capacity_mw,tilt_deg,azimuth_deg\n",
    );
    for s in 0..n_sites {
        let tech = if s % 2 == 0 { "solar" } else { "wind" };
        let lat = 33.4 + (s as f64) * 1.5;
        let lon = -112.1 + (s as f64) * 3.0;
        for h in 0..n_hours {
            let doy = (h / 24) + 170;
            let hr = (h % 24) as f64 + 0.5;
            let sun = ((hr - 19.0) * std::f64::consts::PI / 12.0).cos().max(0.0);
            let ghi = 900.0 * sun;
            let temp = 18.0 + 12.0 * sun + ((h % 7) as f64) * 0.3;
            let ws = 3.2 + 5.5 * (0.5 + 0.5 * ((h as f64) * 0.37 + (s as f64)).sin());
            let wd = ((h * 29 + s * 45) % 360) as f64;
            let lmp = 38.0 + 14.0 * ((h as f64) * 0.25).cos() - 0.01 * ghi;
            csv.push_str(&format!(
                "CLI-S{s},2025,{doy},{hr:.2},{lat:.4},{lon:.4},350.0,{ghi:.2},{temp:.2},{ws:.3},{wd:.1},{lmp:.2},{tech},50.0,25.0,180.0\n"
            ));
        }
    }
    fs::write(path, csv).unwrap_or_else(|e| panic!("failed to write temp csv: {e}"));
}

#[test]
fn cli_help_and_version_succeed() {
    for flag in ["--help", "-h"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "{flag} failed: {:?}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    for flag in ["--version", "-V"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "{flag} failed: {:?}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("windsolar "));
        assert!(stdout.contains("G_sc="));
    }
}

#[test]
fn cli_demo_formatted_and_json_modes_succeed() {
    let out = run_cli(&["demo", "--threads", "2"]);
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("PHOENIX-PV"));
    assert!(stdout.contains("SWEETWATER-WND"));
    assert!(stdout.contains("Portfolio Summary:"));
    assert!(stdout.contains("30-Yr Revenue NPV P90:"));

    let out_json = run_cli(&["demo", "--threads", "2", "--json"]);
    assert!(
        out_json.status.success(),
        "demo --json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json = String::from_utf8_lossy(&out_json.stdout);
    assert!(json.starts_with('{') && json.trim_end().ends_with('}'));
    assert!(json.contains("\"command\":\"demo\""));
    assert!(json.contains("\"num_sites\":4"));
    assert!(json.contains("\"portfolio_npv_p50_usd\":"));
    assert!(json.contains("\"portfolio_npv_p90_usd\":"));
    assert!(json.contains("\"portfolio_npv_p99_usd\":"));
}

#[test]
fn cli_estimate_hourly_csv_writes_valid_json_and_output_file() {
    let csv_path = unique_temp_path("estimate_hourly", "csv");
    let json_path = unique_temp_path("estimate_out", "json");
    write_sample_hourly_csv(&csv_path, 2, 72);

    let csv_str = csv_path.to_string_lossy().into_owned();
    let json_str = json_path.to_string_lossy().into_owned();
    let out = run_cli(&[
        "estimate",
        "--input",
        &csv_str,
        "--output",
        &json_str,
        "--reps",
        "40",
        "--horizon",
        "5",
        "--block-hours",
        "24",
        "--threads",
        "2",
        "--model",
        "disc",
        "--tech",
        "auto",
        "--seed",
        "77",
    ]);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "estimate failed: {stderr}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"command\":\"estimate\""));
    assert!(stdout.contains("\"num_sites\":2"));
    assert!(stdout.contains("\"total_site_hours\":144"));
    assert!(stdout.contains("\"solar_sites\":1"));
    assert!(stdout.contains("\"wind_sites\":1"));
    assert!(stdout.contains("\"portfolio_npv_p90_usd\":"));
    assert!(stdout.contains("\"sites\":["));

    let file_contents =
        fs::read_to_string(&json_path).unwrap_or_else(|e| panic!("expected output JSON file: {e}"));
    assert_eq!(stdout.trim(), file_contents.trim());

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&json_path);
}

#[test]
fn cli_estimate_eia923_csv_succeeds() {
    let csv_path = unique_temp_path("eia923_sample", "csv");
    let eia_csv = "\
Plant Id,Plant State,Reported Prime Mover,Reported Fuel Type Code,\
Netgen January,Netgen February,Netgen March,Netgen April,Netgen May,Netgen June,\
Netgen July,Netgen August,Netgen September,Netgen October,Netgen November,Netgen December,\
Net Generation (Megawatthours)
1001,TX,WT,WND,12000,13000,14000,13500,12800,11000,10500,10200,11500,12500,13200,13800,148000
1002,AZ,PV,SUN,6000,7200,9500,11000,12500,13200,12800,12000,10500,9000,7000,5800,116500
1003,IA,WT,WND,9000,9500,10200,9800,9100,8200,7500,7300,8400,9200,9900,10100,108200
";
    fs::write(&csv_path, eia_csv).unwrap_or_else(|e| panic!("write eia923 temp failed: {e}"));

    let csv_str = csv_path.to_string_lossy().into_owned();
    let out = run_cli(&["estimate", "--input", &csv_str, "--threads", "2"]);
    let _ = fs::remove_file(&csv_path);

    assert!(
        out.status.success(),
        "estimate eia923 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"mode\":\"eia923_renewables\""));
    assert!(stdout.contains("\"num_plants\":3"));
    assert!(stdout.contains("\"solar_plants\":1"));
    assert!(stdout.contains("\"wind_plants\":2"));
    assert!(stdout.contains("\"annual_gen_weibull_k\":"));
}

#[test]
fn cli_parity_runs_solar_wind_and_risk_suite() {
    let csv_path = unique_temp_path("parity_hourly", "csv");
    let json_path = unique_temp_path("parity_out", "json");
    write_sample_hourly_csv(&csv_path, 1, 72);

    let csv_str = csv_path.to_string_lossy().into_owned();
    let json_str = json_path.to_string_lossy().into_owned();
    let out = run_cli(&[
        "parity",
        "--input",
        &csv_str,
        "--output",
        &json_str,
        "--reps",
        "40",
        "--horizon",
        "5",
        "--block-hours",
        "24",
        "--threads",
        "2",
    ]);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "parity failed: {stderr}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"command\":\"parity\""));
    assert!(stdout.contains("\"solar\":{"));
    assert!(stdout.contains("\"wind\":{"));
    assert!(stdout.contains("\"risk\":{"));
    assert!(stdout.contains("\"sample_hours\":["));
    assert!(stdout.contains("\"weibull_hub_k\":"));
    assert!(stdout.contains("\"portfolio_npv_p90_usd\":"));
    assert!(json_path.exists());

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&json_path);
}

#[test]
fn cli_bench_synthetic_and_csv_modes_succeed() {
    let json_path = unique_temp_path("bench_syn", "json");
    let json_str = json_path.to_string_lossy().into_owned();
    let out_syn = run_cli(&[
        "bench",
        "--sites",
        "4",
        "--hours",
        "48",
        "--reps",
        "25",
        "--horizon",
        "3",
        "--block-hours",
        "12",
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &json_str,
    ]);
    assert!(
        out_syn.status.success(),
        "bench synthetic failed: {}",
        String::from_utf8_lossy(&out_syn.stderr)
    );
    let stdout_syn = String::from_utf8_lossy(&out_syn.stdout);
    assert!(stdout_syn.contains("\"command\":\"bench\""));
    assert!(stdout_syn.contains("\"input\":\"synthetic\""));
    assert!(stdout_syn.contains("\"runs\":2"));
    assert!(stdout_syn.contains("\"cold_e2e_ms\":"));
    assert!(stdout_syn.contains("\"scale_ms_median\":"));
    assert!(stdout_syn.contains("\"scale_compute_ms_median\":"));
    assert!(stdout_syn.contains("\"median_compute_ms\":"));
    assert!(stdout_syn.contains("\"threads_scaling\":{"));
    assert!(stdout_syn.contains("\"threads_1_ms\":"));
    assert!(stdout_syn.contains("\"throughput_site_hours_per_sec\":"));
    assert!(json_path.exists());
    let _ = fs::remove_file(&json_path);

    let csv_path = unique_temp_path("bench_input", "csv");
    write_sample_hourly_csv(&csv_path, 2, 48);
    let csv_str = csv_path.to_string_lossy().into_owned();
    let out_csv = run_cli(&[
        "bench",
        "--input",
        &csv_str,
        "--reps",
        "20",
        "--horizon",
        "3",
        "--block-hours",
        "12",
        "--runs",
        "2",
        "--threads",
        "2",
    ]);
    let _ = fs::remove_file(&csv_path);
    assert!(
        out_csv.status.success(),
        "bench csv failed: {}",
        String::from_utf8_lossy(&out_csv.stderr)
    );
    let stdout_csv = String::from_utf8_lossy(&out_csv.stdout);
    assert!(stdout_csv.contains("\"command\":\"bench\""));
    assert!(stdout_csv.contains("\"total_site_hours\":96"));
}

#[test]
fn cli_specialized_commands_succeed() {
    let out_solar = run_cli(&[
        "solar-sim",
        "--lat",
        "33.45",
        "--lon",
        "-112.07",
        "--doy",
        "172",
        "--hour",
        "19.5",
        "--ghi",
        "900",
        "--model",
        "erbs",
    ]);
    assert!(out_solar.status.success());
    assert!(String::from_utf8_lossy(&out_solar.stdout).contains("\"p_ac_kw\":"));

    let out_wake = run_cli(&[
        "wake-eval",
        "--turbines",
        "4",
        "--spacing-d",
        "7.0",
        "--speed",
        "8.5",
        "--dir",
        "270.0",
    ]);
    assert!(out_wake.status.success());
    assert!(String::from_utf8_lossy(&out_wake.stdout).contains("\"array_efficiency\":"));

    let csv_path = unique_temp_path("weibull_in", "csv");
    write_sample_hourly_csv(&csv_path, 1, 48);
    let csv_str = csv_path.to_string_lossy().into_owned();
    let out_weib = run_cli(&["weibull-mle", "--input", &csv_str]);
    assert!(out_weib.status.success());
    assert!(String::from_utf8_lossy(&out_weib.stdout).contains("\"shape_k\":"));

    let out_risk = run_cli(&[
        "risk-bootstrap",
        "--input",
        &csv_str,
        "--reps",
        "30",
        "--horizon",
        "5",
        "--block-hours",
        "12",
    ]);
    let _ = fs::remove_file(&csv_path);
    assert!(out_risk.status.success());
    assert!(String::from_utf8_lossy(&out_risk.stdout).contains("\"npv_p90_usd\":"));
}

#[test]
fn cli_invalid_arguments_and_missing_inputs_return_nonzero_exit_codes() {
    let cases: Vec<(&[&str], i32)> = vec![
        (&["nonexistent-cmd"], 2),
        (&["estimate"], 1),
        (
            &["estimate", "--input", "/nonexistent/windsolar/missing.csv"],
            1,
        ),
        (&["estimate", "--input", "x.csv", "--threads", "0"], 1),
        (&["estimate", "--input", "x.csv", "--model", "bogus"], 1),
        (&["estimate", "--input", "x.csv", "--tech", "nuclear"], 1),
        (
            &["estimate", "--input", "x.csv", "--reps", "not_a_number"],
            1,
        ),
        (&["parity"], 1),
        (
            &["parity", "--input", "/nonexistent/windsolar/missing.csv"],
            1,
        ),
        (&["bench", "--runs", "0"], 1),
        (&["bench", "--threads", "0"], 1),
        (&["solar-sim", "--lat", "120.0"], 1),
        (&["weibull-mle"], 1),
        (&["wake-eval", "--kw", "-0.1"], 1),
        (&["risk-bootstrap"], 1),
    ];

    for (args, expected_code) in cases {
        let out = run_cli(args);
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success"
        );
        assert_eq!(
            out.status.code(),
            Some(expected_code),
            "unexpected exit code for args {args:?}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.stderr.is_empty(),
            "expected diagnostic on stderr for args {args:?}"
        );
    }
}
