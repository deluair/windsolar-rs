//! # `windsolar-core`
//!
//! Pure-Rust (zero external dependencies) renewable resource physics and
//! merchant economics engine:
//!
//! - **Solar physics ([`solar`]):** Exact astronomical solar zenith/azimuth and
//!   Kasten–Young optical air mass, Erbs and NREL DISC DNI/DHI decomposition,
//!   Hay–Davies anisotropic plane-of-array (POA) irradiance, and NREL PVWatts v5
//!   cell temperature and inverter clipping AC power.
//! - **Wind physics ([`wind`]):** Safeguarded log-space Newton–Raphson 2-parameter
//!   Weibull MLE with Fisher information standard errors, IEC 61400-12-1
//!   $C^2$ cubic-spline turbine power curves, and Jensen/Katic wake-loss array
//!   efficiency with exact circular rotor–wake overlap.
//! - **Merchant economics & risk ([`economics`]):** Hourly capacity factor,
//!   generation-weighted capture price, Hirth (2013) value factor, and 30-year
//!   block-bootstrap P50/P90/P99 revenue risk across multi-site portfolios.
//! - **Parallel fleet orchestration ([`pipeline`]):** Multi-core execution over
//!   500+ sites via `std::thread::scope` and deterministic 256-bit PRNG streams.
//!
//! All mathematical equations, derivations, and primary academic citations are
//! documented in `docs/MATH_SPEC.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod economics;
pub mod error;
pub mod io;
pub mod linalg;
pub mod pipeline;
pub mod rng;
pub mod solar;
pub mod wind;

pub use economics::{
    BootstrapConfig, BootstrapMethod, MarketMetrics, PortfolioRiskResult, RiskQuantiles,
    SiteHourlySeries, SiteRiskResult,
};
pub use error::{Result, WindsolarError};
pub use io::{
    load_hourly_sites_columnar, write_json_file, CsvOptions, CsvReader, CsvTable,
    Eia860GeneratorRecord, Eia923PlantRecord, HourlySiteColumnar, HourlySiteRecord, JsonWriter,
};
pub use linalg::{
    dot_unrolled4, sum_unrolled4, BivariateWelford, CubicSpline, DenseMatrix, KahanSum,
    LinalgScratch, NewtonConfig, SplineBoundary, WelfordAccumulator,
};
pub use pipeline::{
    FleetSimulationSummary, SiteSimulationInput, SiteSimulationResult, SiteTechnology,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use solar::{
    ArrayGeometry, DecompositionModel, IrradianceComponents, ModuleType, PoaIrradiance,
    PreparedSolarSite, PvOutput, PvSystemSpec, RefractionModel, SiteLocation, SolarHourResult,
    SolarPosition, SolarPositionConfig, SolarTimestamp,
};
pub use wind::{
    CalmHandling, PowerCurve, PreparedWindFarm, ThrustCurve, TurbineCoord, TurbineSpec,
    WakeModelSpec, WakeResult, WakeSuperposition, WakeWorkspace, WeibullFit, WindFarmLayout,
};
