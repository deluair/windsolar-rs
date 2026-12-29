//! Solar resource physics: astronomical solar position, optical air mass,
//! Erbs/DISC DNI-DHI decomposition, Hay-Davies plane-of-array (POA) irradiance,
//! and NREL PVWatts v5 thermal, DC, and inverter AC clipping models.
//!
//! Primary references:
//! - Duffie & Beckman (2013), *Solar Engineering of Thermal Processes* (4th ed.)
//! - Dobos (2014), *PVWatts Version 5 Manual* (NREL/TP-6A20-62641)
//! - Erbs, Klein & Duffie (1982); Maxwell (1987); Hay & Davies (1980)
//! - Spencer (1971); Kasten & Young (1989); King, Boyson & Kratochvil (2004)

use std::f64::consts::{FRAC_PI_2, PI};

use crate::error::{
    check_finite, check_non_negative, check_positive, check_range, Result, WindsolarError,
};
use crate::linalg::KahanSum;

/// Standard solar constant $G_{\text{sc}}$ in $\text{W}\,\text{m}^{-2}$
/// (Duffie & Beckman 2013, Eq. 1.4.1a).
pub const SOLAR_CONSTANT_W_M2: f64 = 1367.0;

/// Standard sea-level atmospheric pressure $P_0$ in Pascals
/// (U.S. Standard Atmosphere 1976).
pub const STD_PRESSURE_PA: f64 = 101_325.0;

/// PVWatts v5 reference cell temperature $T_{\text{ref}}$ in $^\circ\text{C}$.
pub const PVWATTS_T_REF_C: f64 = 25.0;

/// PVWatts v5 reference STC irradiance $G_{\text{ref}}$ in $\text{W}\,\text{m}^{-2}$.
pub const PVWATTS_G_REF_W_M2: f64 = 1000.0;

/// PVWatts v5 reference inverter efficiency $\eta_{\text{inv,ref}}$ (Dobos 2014, Eq. 11).
pub const PVWATTS_INV_EFF_REF: f64 = 0.9637;

/// Default minimum cosine of solar zenith used to guard GHI decomposition near twilight.
pub const DEFAULT_MIN_COS_ZENITH: f64 = 0.065;

/// Default Hay-Davies $R_b$ zenith cap ($\cos 85^\circ$).
pub const DEFAULT_RB_MAX_ZENITH_DEG: f64 = 85.0;

/// Geographic coordinates and atmospheric baseline for a solar site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteLocation {
    /// Latitude in degrees (`[-90.0, 90.0]`, North positive).
    pub latitude_deg: f64,
    /// Longitude in degrees (`[-180.0, 180.0]`, East positive).
    pub longitude_deg: f64,
    /// Elevation above sea level in meters (used for barometric pressure when
    /// `pressure_pa` is `None`).
    pub elevation_m: f64,
    /// Optional site barometric pressure in Pascals.
    pub pressure_pa: Option<f64>,
}

/// UTC timestamp represented as day of year and fractional UTC hour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarTimestamp {
    /// Day of year in `1..=366`.
    pub day_of_year: u16,
    /// Fractional UTC hour in `[0.0, 24.0)`.
    pub hour_utc: f64,
}

/// Atmospheric refraction correction model for apparent solar zenith.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefractionModel {
    /// Geometric zenith angle without atmospheric refraction correction.
    #[default]
    None,
    /// Bennett (1982) atmospheric refraction formula parameterized by pressure
    /// and ambient temperature.
    Bennett,
}

/// Configuration options for astronomical solar position calculations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarPositionConfig {
    /// Solar constant $G_{\text{sc}}$ ($\text{W}\,\text{m}^{-2}$).
    pub solar_constant_w_m2: f64,
    /// Whether to include fractional hour `(hour_utc - 12)/24` in the day angle $B$.
    pub fractional_day_angle: bool,
    /// Atmospheric refraction correction model.
    pub refraction: RefractionModel,
    /// Ambient air temperature ($^\circ\text{C}$) used only when `refraction == Bennett`.
    pub ambient_temp_c: f64,
}

impl Default for SolarPositionConfig {
    fn default() -> Self {
        Self {
            solar_constant_w_m2: SOLAR_CONSTANT_W_M2,
            fractional_day_angle: true,
            refraction: RefractionModel::None,
            ambient_temp_c: 15.0,
        }
    }
}

/// Output of exact astronomical solar geometry and optical air mass calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarPosition {
    /// Solar declination $\delta$ in radians.
    pub declination_rad: f64,
    /// Equation of Time in minutes (Duffie & Beckman 2013, Eq. 1.5.3).
    pub equation_of_time_min: f64,
    /// Solar hour angle $\omega$ in radians (`(-pi, pi]`, negative before solar noon).
    pub hour_angle_rad: f64,
    /// Geometric solar zenith angle $\theta_z$ in radians (`[0, pi]`).
    pub zenith_rad: f64,
    /// Geometric solar zenith angle in degrees (`[0, 180]`).
    pub zenith_deg: f64,
    /// Refraction-adjusted apparent solar zenith angle $\theta_{z,\text{app}}$ in radians.
    pub apparent_zenith_rad: f64,
    /// Refraction-adjusted apparent solar zenith angle in degrees.
    pub apparent_zenith_deg: f64,
    /// Geometric solar elevation angle $\alpha_s = \pi/2 - \theta_z$ in radians.
    pub elevation_rad: f64,
    /// Geometric solar elevation angle in degrees.
    pub elevation_deg: f64,
    /// Solar azimuth angle $\gamma_s$ clockwise from True North in radians (`[0, 2*pi)`).
    pub azimuth_rad: f64,
    /// Solar azimuth angle clockwise from True North in degrees (`[0, 360)`).
    pub azimuth_deg: f64,
    /// Orbital eccentricity correction factor $E_0 = (r_0 / r)^2$.
    pub eccentricity_factor: f64,
    /// Extraterrestrial normal irradiance $G_{\text{on}} = G_{\text{sc}} E_0$ ($\text{W}\,\text{m}^{-2}$).
    pub extraterrestrial_irradiance_w_m2: f64,
    /// Relative optical air mass $AM_r$ (Kasten & Young 1989); `None` when sun is below horizon.
    pub air_mass_relative: Option<f64>,
    /// Pressure-adjusted absolute air mass $AM_a = AM_r (P / P_0)$; `None` at night.
    pub air_mass_absolute: Option<f64>,
}

/// GHI-to-(DNI, DHI) decomposition model selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecompositionModel {
    /// Erbs, Klein & Duffie (1982) piecewise clearness-index diffuse-fraction correlation.
    #[default]
    Erbs,
    /// Maxwell (1987) NREL DISC quasi-physical direct beam transmittance model.
    Disc,
}

/// Decomposed horizontal and direct-normal solar irradiance components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrradianceComponents {
    /// Global horizontal irradiance ($\text{W}\,\text{m}^{-2}$).
    pub ghi_w_m2: f64,
    /// Direct normal irradiance ($\text{W}\,\text{m}^{-2}$).
    pub dni_w_m2: f64,
    /// Diffuse horizontal irradiance ($\text{W}\,\text{m}^{-2}$).
    pub dhi_w_m2: f64,
    /// Clearness index $k_t = \text{GHI} / (G_{\text{on}} \cos\theta_z) \in [0, 1]$.
    pub clearness_index: f64,
    /// Diffuse fraction $k_d = \text{DHI} / \text{GHI} \in [0, 1]$.
    pub diffuse_fraction: f64,
    /// Direct normal beam transmittance $k_n = \text{DNI} / G_{\text{on}} \in [0, 1]$.
    pub beam_transmittance: f64,
}

/// Fixed-tilt planar PV array orientation and ground reflectivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrayGeometry {
    /// Surface tilt from horizontal $\beta$ in degrees (`[0.0, 90.0]`).
    pub tilt_deg: f64,
    /// Surface azimuth $\gamma_p$ clockwise from True North in degrees (`[0.0, 360.0)`,
    /// e.g., `180.0` = due South).
    pub azimuth_deg: f64,
    /// Isotropic ground reflectance albedo $\rho_g \in [0.0, 1.0]$ (default `0.2`).
    pub albedo: f64,
}

impl Default for ArrayGeometry {
    fn default() -> Self {
        Self {
            tilt_deg: 25.0,
            azimuth_deg: 180.0,
            albedo: 0.2,
        }
    }
}

/// Decomposed plane-of-array (POA) tilted irradiance output (Hay & Davies 1980).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoaIrradiance {
    /// Total plane-of-array irradiance $I_{\text{POA}}$ ($\text{W}\,\text{m}^{-2}$).
    pub poa_global_w_m2: f64,
    /// Direct beam component $I_{b,\text{POA}}$ ($\text{W}\,\text{m}^{-2}$).
    pub poa_direct_w_m2: f64,
    /// Total diffuse POA component ($I_{d,\text{sky}} + I_{d,\text{ground}}$) ($\text{W}\,\text{m}^{-2}$).
    pub poa_diffuse_w_m2: f64,
    /// Circumsolar + isotropic sky diffuse component $I_{d,\text{sky}}$ ($\text{W}\,\text{m}^{-2}$).
    pub poa_sky_diffuse_w_m2: f64,
    /// Ground-reflected diffuse component $I_{d,\text{ground}}$ ($\text{W}\,\text{m}^{-2}$).
    pub poa_ground_diffuse_w_m2: f64,
    /// Angle of incidence $\theta$ between sun beam and array normal in radians.
    pub angle_of_incidence_rad: f64,
    /// Angle of incidence in degrees.
    pub angle_of_incidence_deg: f64,
    /// Hay-Davies anisotropy index $A_i = \operatorname{clamp}(\text{DNI} / G_{\text{on}}, 0, 1)$.
    pub anisotropy_index: f64,
    /// Geometric beam factor $R_b = \max(0, \cos\theta) / \max(\cos\theta_z, \cos 85^\circ)$.
    pub rb: f64,
}

/// NREL PVWatts v5 PV module class presets (Dobos 2014, Table 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModuleType {
    /// Standard crystalline silicon ($\gamma_{\text{pdc}} = -0.0047\ ^\circ\text{C}^{-1}$).
    #[default]
    Standard,
    /// High-efficiency / anti-reflective crystalline silicon ($\gamma_{\text{pdc}} = -0.0035\ ^\circ\text{C}^{-1}$).
    Premium,
    /// Thin-film CdTe/CIGS ($\gamma_{\text{pdc}} = -0.0020\ ^\circ\text{C}^{-1}$).
    ThinFilm,
}

impl ModuleType {
    /// Returns the PVWatts v5 DC temperature coefficient $\gamma_{\text{pdc}}$ in $^\circ\text{C}^{-1}$.
    #[must_use]
    pub const fn temp_coeff_pdc(self) -> f64 {
        match self {
            Self::Standard => -0.0047,
            Self::Premium => -0.0035,
            Self::ThinFilm => -0.0020,
        }
    }
}

/// Complete physical specification of a utility-scale or distributed PV system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvSystemSpec {
    /// Nameplate DC capacity $P_{\text{dc0}}$ in $\text{kW}_{\text{dc}}$.
    pub dc_capacity_kw: f64,
    /// DC-to-AC inverter loading ratio $R_{\text{dc/ac}} = P_{\text{dc0}} / P_{\text{ac0}}$ (default `1.20`).
    pub dc_ac_ratio: f64,
    /// Nominal inverter efficiency $\eta_{\text{inv,nom}}$ (default `0.96`).
    pub inverter_eff_nom: f64,
    /// PV module technology preset.
    pub module_type: ModuleType,
    /// DC power temperature coefficient $\gamma_{\text{pdc}}$ in $^\circ\text{C}^{-1}$.
    pub temp_coeff_pdc: f64,
    /// Aggregate DC system loss fraction $L_{\text{sys}} \in [0, 1)$ (PVWatts v5 default `0.1408`).
    pub system_losses_frac: f64,
    /// SAPM thermal parameter $a$ (open-rack glass/polymer default `-3.56`).
    pub thermal_a: f64,
    /// SAPM thermal parameter $b$ in $\text{s}\,\text{m}^{-1}$ (default `-0.0750`).
    pub thermal_b: f64,
    /// SAPM cell-to-backsheet temperature differential $\Delta T$ in $^\circ\text{C}$ (default `3.0`).
    pub thermal_delta_t: f64,
    /// Whether to apply Fresnel/Snell glass-cover incidence angle modifier (IAM) to direct POA.
    pub apply_iam: bool,
    /// Fixed-tilt orientation and ground albedo of the array.
    pub array_geometry: ArrayGeometry,
}

impl Default for PvSystemSpec {
    fn default() -> Self {
        Self {
            dc_capacity_kw: 1000.0,
            dc_ac_ratio: 1.20,
            inverter_eff_nom: 0.96,
            module_type: ModuleType::Standard,
            temp_coeff_pdc: ModuleType::Standard.temp_coeff_pdc(),
            system_losses_frac: 0.1408,
            thermal_a: -3.56,
            thermal_b: -0.0750,
            thermal_delta_t: 3.0,
            apply_iam: false,
            array_geometry: ArrayGeometry::default(),
        }
    }
}

impl PvSystemSpec {
    /// Rated AC nameplate power $P_{\text{ac0}} = P_{\text{dc0}} / R_{\text{dc/ac}}$ in $\text{kW}_{\text{ac}}$.
    #[must_use]
    pub fn ac_capacity_kw(&self) -> f64 {
        self.dc_capacity_kw / self.dc_ac_ratio
    }
}

/// Hourly thermal, DC, and AC power output from the PVWatts v5 model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvOutput {
    /// Effective POA irradiance after optional IAM adjustment ($\text{W}\,\text{m}^{-2}$).
    pub poa_effective_w_m2: f64,
    /// Back-of-module temperature $T_{\text{mod}}$ in $^\circ\text{C}$.
    pub module_temp_c: f64,
    /// Cell temperature $T_{\text{cell}}$ in $^\circ\text{C}$.
    pub cell_temp_c: f64,
    /// Gross DC array output before system losses $P_{\text{dc}}$ in $\text{kW}_{\text{dc}}$.
    pub p_dc_kw: f64,
    /// Net DC output entering inverter $P_{\text{dc,net}} = P_{\text{dc}}(1 - L_{\text{sys}})$ in $\text{kW}_{\text{dc}}$.
    pub p_dc_after_losses_kw: f64,
    /// Realized AC power delivered to the grid $P_{\text{ac}}$ in $\text{kW}_{\text{ac}}$.
    pub p_ac_kw: f64,
    /// Instantaneous realized inverter efficiency ($P_{\text{ac}} / P_{\text{dc,net}}$ when active).
    pub inverter_efficiency: f64,
    /// Inverter clipping loss $P_{\text{clip}}$ in $\text{kW}_{\text{ac}}$.
    pub clipped_kw: f64,
}

/// Full per-hour solar simulation trace combining geometry, decomposition, POA, and PV output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarHourResult {
    /// Astronomical solar position and optical air mass.
    pub position: SolarPosition,
    /// Decomposed GHI, DNI, and DHI components.
    pub irradiance: IrradianceComponents,
    /// Hay-Davies plane-of-array tilted irradiance.
    pub poa: PoaIrradiance,
    /// PVWatts v5 thermal, DC, and clipped AC power output.
    pub pv: PvOutput,
}

/// Wraps an angle in radians into `(-pi, pi]`, mapping `-pi` to `+pi`.
#[inline]
fn wrap_neg_pi_to_pi(angle_rad: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut w = (angle_rad + PI).rem_euclid(two_pi) - PI;
    if w <= -PI {
        w = PI;
    }
    w
}

/// Computes U.S. Standard Atmosphere (1976) barometric pressure in Pascals from elevation (m).
pub fn standard_pressure_pa(elevation_m: f64) -> Result<f64> {
    check_range("elevation_m", elevation_m, -500.0, 44_000.0)?;
    let base = 1.0 - 2.255_77e-5 * elevation_m;
    if base <= 0.0 {
        return Err(WindsolarError::OutOfRange {
            field: "elevation_m",
            value: elevation_m,
            min: -500.0,
            max: 44_000.0,
        });
    }
    Ok(STD_PRESSURE_PA * base.powf(5.255_88))
}

/// Computes Kasten & Young (1989) relative optical air mass for apparent zenith in degrees (`[0, 90)`).
pub fn air_mass_kasten_young(apparent_zenith_deg: f64) -> Result<f64> {
    check_finite("apparent_zenith_deg", apparent_zenith_deg)?;
    if !(0.0..90.0).contains(&apparent_zenith_deg) {
        return Err(WindsolarError::OutOfRange {
            field: "apparent_zenith_deg",
            value: apparent_zenith_deg,
            min: 0.0,
            max: 90.0,
        });
    }
    let z_rad = apparent_zenith_deg.to_radians();
    let denom = z_rad.cos() + 0.505_72 * (96.079_95 - apparent_zenith_deg).powf(-1.6364);
    Ok(1.0 / denom)
}

/// Computes astronomical solar zenith, azimuth, extraterrestrial irradiance, and air mass.
pub fn solar_position(
    location: &SiteLocation,
    timestamp: SolarTimestamp,
    config: &SolarPositionConfig,
) -> Result<SolarPosition> {
    check_range("latitude_deg", location.latitude_deg, -90.0, 90.0)?;
    check_range("longitude_deg", location.longitude_deg, -180.0, 180.0)?;
    check_range("elevation_m", location.elevation_m, -500.0, 44_000.0)?;
    if timestamp.day_of_year < 1 || timestamp.day_of_year > 366 {
        return Err(WindsolarError::OutOfRange {
            field: "day_of_year",
            value: f64::from(timestamp.day_of_year),
            min: 1.0,
            max: 366.0,
        });
    }
    check_finite("hour_utc", timestamp.hour_utc)?;
    if !(0.0..24.0).contains(&timestamp.hour_utc) {
        return Err(WindsolarError::OutOfRange {
            field: "hour_utc",
            value: timestamp.hour_utc,
            min: 0.0,
            max: 24.0,
        });
    }
    check_positive("solar_constant_w_m2", config.solar_constant_w_m2)?;

    let pressure_pa = match location.pressure_pa {
        Some(p) => check_positive("pressure_pa", p)?,
        None => standard_pressure_pa(location.elevation_m)?,
    };

    let n = f64::from(timestamp.day_of_year);
    let day_angle = if config.fractional_day_angle {
        (2.0 * PI / 365.0) * (n - 1.0 + (timestamp.hour_utc - 12.0) / 24.0)
    } else {
        (2.0 * PI / 365.0) * (n - 1.0)
    };

    let (sin_b, cos_b) = day_angle.sin_cos();
    let (sin_2b, cos_2b) = (2.0 * day_angle).sin_cos();
    let (sin_3b, cos_3b) = (3.0 * day_angle).sin_cos();

    // Spencer (1971) / Iqbal (1983) eccentricity factor E_0 = (r_0 / r)^2
    let eccentricity_factor =
        1.000_110 + 0.034_221 * cos_b + 0.001_280 * sin_b + 0.000_719 * cos_2b + 0.000_077 * sin_2b;
    let extraterrestrial_irradiance_w_m2 = config.solar_constant_w_m2 * eccentricity_factor;

    // Spencer (1971) / Iqbal (1983) solar declination (radians)
    let declination_rad = 0.006_918 - 0.399_912 * cos_b + 0.070_257 * sin_b - 0.006_758 * cos_2b
        + 0.000_907 * sin_2b
        - 0.002_697 * cos_3b
        + 0.001_480 * sin_3b;

    // Duffie & Beckman (2013), Eq. 1.5.3 Equation of Time (minutes)
    let equation_of_time_min = 229.18
        * (0.000_075 + 0.001_868 * cos_b
            - 0.032_077 * sin_b
            - 0.014_615 * cos_2b
            - 0.040_89 * sin_2b);

    // True Solar Time (minutes) and Hour Angle (radians in (-pi, pi])
    let tst_min = 60.0 * timestamp.hour_utc + 4.0 * location.longitude_deg + equation_of_time_min;
    let omega_raw = (PI / 180.0) * (tst_min / 4.0 - 180.0);
    let hour_angle_rad = wrap_neg_pi_to_pi(omega_raw);

    let phi = location.latitude_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_dec, cos_dec) = declination_rad.sin_cos();
    let (sin_omega, cos_omega) = hour_angle_rad.sin_cos();

    let cos_zenith = (sin_phi * sin_dec + cos_phi * cos_dec * cos_omega).clamp(-1.0, 1.0);
    let zenith_rad = cos_zenith.acos();
    let zenith_deg = zenith_rad.to_degrees();
    let elevation_rad = FRAC_PI_2 - zenith_rad;
    let elevation_deg = elevation_rad.to_degrees();

    // Solar azimuth clockwise from True North in [0, 2*pi)
    let y_s = -cos_dec * sin_omega;
    let x_s = cos_phi * sin_dec - sin_phi * cos_dec * cos_omega;
    let azimuth_rad = if x_s.hypot(y_s) < 1e-15 {
        PI
    } else {
        y_s.atan2(x_s).rem_euclid(2.0 * PI)
    };
    let azimuth_deg = azimuth_rad.to_degrees();

    // Optional Bennett (1982) atmospheric refraction
    let apparent_zenith_rad = match config.refraction {
        RefractionModel::None => zenith_rad,
        RefractionModel::Bennett => {
            check_finite("ambient_temp_c", config.ambient_temp_c)?;
            let temp_k = 273.15 + config.ambient_temp_c;
            if temp_k <= 0.0 {
                return Err(WindsolarError::OutOfRange {
                    field: "ambient_temp_c",
                    value: config.ambient_temp_c,
                    min: -273.14,
                    max: 100.0,
                });
            }
            if elevation_deg > -0.575 {
                let arg_deg = elevation_deg + 10.3 / (elevation_deg + 5.11);
                let r_arcmin = ((1.02 / arg_deg.to_radians().tan())
                    * (pressure_pa / 101_000.0)
                    * (283.15 / temp_k))
                    .max(0.0);
                let delta_rad = (r_arcmin / 60.0).to_radians();
                (zenith_rad - delta_rad).max(0.0)
            } else {
                zenith_rad
            }
        }
    };
    let apparent_zenith_deg = apparent_zenith_rad.to_degrees();

    let (air_mass_relative, air_mass_absolute) = if apparent_zenith_deg < 90.0 {
        let am_r = air_mass_kasten_young(apparent_zenith_deg)?;
        let am_a = am_r * (pressure_pa / STD_PRESSURE_PA);
        (Some(am_r), Some(am_a))
    } else {
        (None, None)
    };

    Ok(SolarPosition {
        declination_rad,
        equation_of_time_min,
        hour_angle_rad,
        zenith_rad,
        zenith_deg,
        apparent_zenith_rad,
        apparent_zenith_deg,
        elevation_rad,
        elevation_deg,
        azimuth_rad,
        azimuth_deg,
        eccentricity_factor,
        extraterrestrial_irradiance_w_m2,
        air_mass_relative,
        air_mass_absolute,
    })
}

/// Decomposes GHI into DNI and DHI using the Erbs, Klein & Duffie (1982) correlation.
pub fn decompose_erbs(
    ghi_w_m2: f64,
    zenith_rad: f64,
    extraterrestrial_w_m2: f64,
) -> Result<IrradianceComponents> {
    check_non_negative("ghi_w_m2", ghi_w_m2)?;
    check_range("zenith_rad", zenith_rad, 0.0, PI)?;
    check_positive("extraterrestrial_w_m2", extraterrestrial_w_m2)?;

    let cos_z = zenith_rad.cos();
    if ghi_w_m2 <= 0.0 || cos_z <= 0.0 {
        return Ok(IrradianceComponents {
            ghi_w_m2,
            dni_w_m2: 0.0,
            dhi_w_m2: 0.0,
            clearness_index: 0.0,
            diffuse_fraction: 0.0,
            beam_transmittance: 0.0,
        });
    }

    let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
    let g0 = extraterrestrial_w_m2 * mu;
    let kt = (ghi_w_m2 / g0).clamp(0.0, 1.0);

    // Horner-evaluated Erbs, Klein & Duffie (1982) piecewise polynomial
    let kd_model = if kt <= 0.22 {
        1.0 - 0.09 * kt
    } else if kt <= 0.80 {
        0.9511 + kt * (-0.1604 + kt * (4.388 + kt * (-16.638 + 12.336 * kt)))
    } else {
        0.165
    };

    let dhi_init = kd_model * ghi_w_m2;
    let dni_raw = (ghi_w_m2 - dhi_init) / mu;

    let (dni_w_m2, dhi_w_m2) = if dni_raw > extraterrestrial_w_m2 {
        let dni_capped = extraterrestrial_w_m2;
        let dhi_closed = (ghi_w_m2 - dni_capped * cos_z).max(0.0);
        (dni_capped, dhi_closed)
    } else {
        (dni_raw, dhi_init)
    };

    let diffuse_fraction = (dhi_w_m2 / ghi_w_m2).clamp(0.0, 1.0);
    let beam_transmittance = (dni_w_m2 / extraterrestrial_w_m2).clamp(0.0, 1.0);

    Ok(IrradianceComponents {
        ghi_w_m2,
        dni_w_m2,
        dhi_w_m2,
        clearness_index: kt,
        diffuse_fraction,
        beam_transmittance,
    })
}

/// Decomposes GHI into DNI and DHI using Maxwell's (1987) NREL DISC model.
pub fn decompose_disc(
    ghi_w_m2: f64,
    zenith_rad: f64,
    extraterrestrial_w_m2: f64,
    air_mass_absolute: Option<f64>,
) -> Result<IrradianceComponents> {
    check_non_negative("ghi_w_m2", ghi_w_m2)?;
    check_range("zenith_rad", zenith_rad, 0.0, PI)?;
    check_positive("extraterrestrial_w_m2", extraterrestrial_w_m2)?;

    let cos_z = zenith_rad.cos();
    let Some(am_abs) = air_mass_absolute else {
        return Ok(IrradianceComponents {
            ghi_w_m2,
            dni_w_m2: 0.0,
            dhi_w_m2: 0.0,
            clearness_index: 0.0,
            diffuse_fraction: 0.0,
            beam_transmittance: 0.0,
        });
    };
    check_positive("air_mass_absolute", am_abs)?;

    if ghi_w_m2 <= 0.0 || cos_z <= 0.0 {
        return Ok(IrradianceComponents {
            ghi_w_m2,
            dni_w_m2: 0.0,
            dhi_w_m2: 0.0,
            clearness_index: 0.0,
            diffuse_fraction: 0.0,
            beam_transmittance: 0.0,
        });
    }

    let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
    let g0 = extraterrestrial_w_m2 * mu;
    let kt = (ghi_w_m2 / g0).clamp(0.0, 1.0);

    // Clear-sky direct beam transmittance k_nc (Horner quartic, AM capped at 12.0)
    let am_poly = am_abs.min(12.0);
    let k_nc = 0.866
        + am_poly * (-0.122 + am_poly * (0.0121 + am_poly * (-0.000_653 + 0.000_014_4 * am_poly)));

    let (a, b, c) = if kt <= 0.60 {
        let a = 0.512 + kt * (-1.56 + kt * (2.286 - 2.222 * kt));
        let b = 0.370 + 0.962 * kt;
        let c = -0.280 + kt * (0.932 - 2.048 * kt);
        (a, b, c)
    } else {
        let a = -5.743 + kt * (21.77 + kt * (-27.49 + 11.56 * kt));
        let b = 41.40 + kt * (-118.5 + kt * (66.05 + 31.90 * kt));
        let c = -47.01 + kt * (184.2 + kt * (-222.0 + 73.81 * kt));
        (a, b, c)
    };

    let delta_kn = a + b * (c * am_abs).exp();
    let kn = (k_nc - delta_kn).max(0.0);

    let dni_w_m2 = (extraterrestrial_w_m2 * kn).min(ghi_w_m2 / mu);
    let dhi_w_m2 = (ghi_w_m2 - dni_w_m2 * cos_z).max(0.0);
    let diffuse_fraction = (dhi_w_m2 / ghi_w_m2).clamp(0.0, 1.0);
    let beam_transmittance = (dni_w_m2 / extraterrestrial_w_m2).clamp(0.0, 1.0);

    Ok(IrradianceComponents {
        ghi_w_m2,
        dni_w_m2,
        dhi_w_m2,
        clearness_index: kt,
        diffuse_fraction,
        beam_transmittance,
    })
}

/// Dispatches GHI decomposition according to `model`.
pub fn decompose_irradiance(
    ghi_w_m2: f64,
    position: &SolarPosition,
    model: DecompositionModel,
) -> Result<IrradianceComponents> {
    match model {
        DecompositionModel::Erbs => decompose_erbs(
            ghi_w_m2,
            position.apparent_zenith_rad,
            position.extraterrestrial_irradiance_w_m2,
        ),
        DecompositionModel::Disc => decompose_disc(
            ghi_w_m2,
            position.apparent_zenith_rad,
            position.extraterrestrial_irradiance_w_m2,
            position.air_mass_absolute,
        ),
    }
}

/// Computes Hay & Davies (1980) anisotropic plane-of-array (POA) irradiance.
pub fn poa_hay_davies(
    components: &IrradianceComponents,
    position: &SolarPosition,
    geometry: &ArrayGeometry,
) -> Result<PoaIrradiance> {
    check_non_negative("ghi_w_m2", components.ghi_w_m2)?;
    check_non_negative("dni_w_m2", components.dni_w_m2)?;
    check_non_negative("dhi_w_m2", components.dhi_w_m2)?;
    check_positive(
        "extraterrestrial_irradiance_w_m2",
        position.extraterrestrial_irradiance_w_m2,
    )?;
    check_range("tilt_deg", geometry.tilt_deg, 0.0, 90.0)?;
    check_range("azimuth_deg", geometry.azimuth_deg, 0.0, 360.0)?;
    check_range("albedo", geometry.albedo, 0.0, 1.0)?;

    let theta_z = position.apparent_zenith_rad;
    let (sin_z, cos_z) = theta_z.sin_cos();
    let beta = geometry.tilt_deg.to_radians();
    let (sin_beta, cos_beta) = beta.sin_cos();
    let gamma_p = geometry.azimuth_deg.to_radians();

    let cos_aoi = (cos_z * cos_beta + sin_z * sin_beta * (position.azimuth_rad - gamma_p).cos())
        .clamp(-1.0, 1.0);
    let aoi_rad = cos_aoi.acos();
    let aoi_deg = aoi_rad.to_degrees();

    let cos_aoi_pos = cos_aoi.max(0.0);
    let poa_direct_w_m2 = if cos_z > 0.0 {
        components.dni_w_m2 * cos_aoi_pos
    } else {
        0.0
    };

    let anisotropy_index =
        (components.dni_w_m2 / position.extraterrestrial_irradiance_w_m2).clamp(0.0, 1.0);
    let cos_z_cap = DEFAULT_RB_MAX_ZENITH_DEG.to_radians().cos();
    let rb = if cos_z > 0.0 {
        cos_aoi_pos / cos_z.max(cos_z_cap)
    } else {
        0.0
    };

    let poa_sky_diffuse_w_m2 = components.dhi_w_m2
        * (anisotropy_index * rb + (1.0 - anisotropy_index) * 0.5 * (1.0 + cos_beta));
    let poa_ground_diffuse_w_m2 = components.ghi_w_m2 * geometry.albedo * 0.5 * (1.0 - cos_beta);
    let poa_diffuse_w_m2 = poa_sky_diffuse_w_m2 + poa_ground_diffuse_w_m2;
    let poa_global_w_m2 = poa_direct_w_m2 + poa_diffuse_w_m2;

    Ok(PoaIrradiance {
        poa_global_w_m2,
        poa_direct_w_m2,
        poa_diffuse_w_m2,
        poa_sky_diffuse_w_m2,
        poa_ground_diffuse_w_m2,
        angle_of_incidence_rad: aoi_rad,
        angle_of_incidence_deg: aoi_deg,
        anisotropy_index,
        rb,
    })
}

/// Evaluates physical Fresnel/Snell glass-cover incidence angle modifier $\text{IAM}(\theta)$
/// with $n_2 = 1.526$ and $KL = 0.004$ (Duffie & Beckman 2013, Section 5.1; Dobos 2014).
pub fn incidence_angle_modifier_physical(aoi_rad: f64) -> Result<f64> {
    check_range("aoi_rad", aoi_rad, 0.0, PI)?;
    if aoi_rad <= 1e-6 {
        return Ok(1.0);
    }
    if aoi_rad >= FRAC_PI_2 {
        return Ok(0.0);
    }
    const N2: f64 = 1.526;
    const KL: f64 = 0.004;

    let theta_r = (aoi_rad.sin() / N2).clamp(-1.0, 1.0).asin();
    let diff = theta_r - aoi_rad;
    let sum = theta_r + aoi_rad;
    let sin_ratio = diff.sin() / sum.sin();
    let tan_ratio = diff.tan() / sum.tan();
    let refl = 0.5 * (sin_ratio * sin_ratio + tan_ratio * tan_ratio);
    let tau = (1.0 - refl) * (-KL / theta_r.cos()).exp();

    let r0 = ((N2 - 1.0) / (N2 + 1.0)).powi(2);
    let tau0 = (1.0 - r0) * (-KL).exp();
    Ok((tau / tau0).clamp(0.0, 1.0))
}

/// Computes PVWatts v5 cell temperature, DC output, inverter efficiency, and clipped AC power.
pub fn pvwatts_dc_ac(
    poa: &PoaIrradiance,
    temp_air_c: f64,
    wind_speed_m_s: f64,
    spec: &PvSystemSpec,
) -> Result<PvOutput> {
    check_non_negative("poa_global_w_m2", poa.poa_global_w_m2)?;
    check_non_negative("poa_direct_w_m2", poa.poa_direct_w_m2)?;
    check_non_negative("poa_sky_diffuse_w_m2", poa.poa_sky_diffuse_w_m2)?;
    check_non_negative("poa_ground_diffuse_w_m2", poa.poa_ground_diffuse_w_m2)?;
    check_finite("temp_air_c", temp_air_c)?;
    check_non_negative("wind_speed_m_s", wind_speed_m_s)?;
    check_positive("dc_capacity_kw", spec.dc_capacity_kw)?;
    check_positive("dc_ac_ratio", spec.dc_ac_ratio)?;
    check_range(
        "inverter_eff_nom",
        spec.inverter_eff_nom,
        f64::MIN_POSITIVE,
        1.0,
    )?;
    check_finite("temp_coeff_pdc", spec.temp_coeff_pdc)?;
    check_range(
        "system_losses_frac",
        spec.system_losses_frac,
        0.0,
        1.0 - f64::EPSILON,
    )?;
    check_finite("thermal_a", spec.thermal_a)?;
    check_finite("thermal_b", spec.thermal_b)?;
    check_finite("thermal_delta_t", spec.thermal_delta_t)?;

    let poa_effective_w_m2 = if spec.apply_iam {
        let iam = incidence_angle_modifier_physical(poa.angle_of_incidence_rad)?;
        poa.poa_direct_w_m2 * iam + poa.poa_sky_diffuse_w_m2 + poa.poa_ground_diffuse_w_m2
    } else {
        poa.poa_global_w_m2
    };

    // SAPM / King et al. (2004) module & cell temperature.
    // Guard poa_effective == 0.0 so custom thermal parameters cannot yield 0 * inf = NaN.
    let (module_temp_c, cell_temp_c) = if poa_effective_w_m2 == 0.0 {
        (temp_air_c, temp_air_c)
    } else {
        let thermal_exp = (spec.thermal_a + spec.thermal_b * wind_speed_m_s).exp();
        let t_mod = poa_effective_w_m2 * thermal_exp + temp_air_c;
        let t_cell = t_mod + (poa_effective_w_m2 / PVWATTS_G_REF_W_M2) * spec.thermal_delta_t;
        check_finite("cell_temp_c", t_cell)?;
        (t_mod, t_cell)
    };

    // Dobos (2014), Eq. 10: DC array output and system losses
    let p_dc_kw = ((poa_effective_w_m2 / PVWATTS_G_REF_W_M2)
        * spec.dc_capacity_kw
        * (1.0 + spec.temp_coeff_pdc * (cell_temp_c - PVWATTS_T_REF_C)))
        .max(0.0);
    let p_dc_after_losses_kw = p_dc_kw * (1.0 - spec.system_losses_frac);

    // Dobos (2014), Eq. 11-13: Inverter efficiency curve and AC clipping
    let p_ac0 = spec.dc_capacity_kw / spec.dc_ac_ratio;
    let p_dc0_inv = p_ac0 / spec.inverter_eff_nom;
    check_positive("p_dc0_inv", p_dc0_inv)?;
    let zeta = p_dc_after_losses_kw / p_dc0_inv;

    let (p_ac_kw, inverter_efficiency, clipped_kw) = if zeta <= 0.0 {
        (0.0, 0.0, 0.0)
    } else if zeta < 1.0 {
        let eta = (spec.inverter_eff_nom / PVWATTS_INV_EFF_REF)
            * (-0.0162 * zeta - 0.0059 / zeta + 0.9858);
        if eta <= 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            (eta * p_dc_after_losses_kw, eta, 0.0)
        }
    } else {
        let p_clip = p_ac0 * (zeta - 1.0);
        let eff = p_ac0 / p_dc_after_losses_kw;
        (p_ac0, eff, p_clip)
    };

    Ok(PvOutput {
        poa_effective_w_m2,
        module_temp_c,
        cell_temp_c,
        p_dc_kw,
        p_dc_after_losses_kw,
        p_ac_kw,
        inverter_efficiency,
        clipped_kw,
    })
}

/// Runs the full end-to-end solar physics pipeline for a single hour.
#[allow(clippy::too_many_arguments)]
pub fn simulate_solar_hour(
    location: &SiteLocation,
    timestamp: SolarTimestamp,
    ghi_w_m2: f64,
    temp_air_c: f64,
    wind_speed_m_s: f64,
    pos_config: &SolarPositionConfig,
    decomp_model: DecompositionModel,
    spec: &PvSystemSpec,
) -> Result<SolarHourResult> {
    let mut cfg = *pos_config;
    if cfg.refraction == RefractionModel::Bennett {
        cfg.ambient_temp_c = temp_air_c;
    }
    let position = solar_position(location, timestamp, &cfg)?;
    let irradiance = decompose_irradiance(ghi_w_m2, &position, decomp_model)?;
    let poa = poa_hay_davies(&irradiance, &position, &spec.array_geometry)?;
    let pv = pvwatts_dc_ac(&poa, temp_air_c, wind_speed_m_s, spec)?;
    Ok(SolarHourResult {
        position,
        irradiance,
        poa,
        pv,
    })
}

/// Precomputed UTC solar ephemeris table shared across multiple sites with identical
/// `(day_of_year, hour_utc)` timestamps, eliminating redundant per-site `sin_cos` and
/// angle-wrapping calls across large multi-site fleets while maintaining IEEE-754 parity.
#[derive(Debug, Clone)]
pub struct SolarEphemerisTable {
    solar_constant_w_m2: f64,
    fractional_day_angle: bool,
    day_of_year: Vec<u16>,
    hour_utc: Vec<f64>,
    g_on: Vec<f64>,
    sin_dec: Vec<f64>,
    cos_dec: Vec<f64>,
    sin_omega0: Vec<f64>,
    cos_omega0: Vec<f64>,
}

impl SolarEphemerisTable {
    /// Builds a validated UTC ephemeris table for `(day_of_year, hour_utc)` under `pos_config`.
    pub fn build(
        day_of_year: &[u16],
        hour_utc: &[f64],
        pos_config: &SolarPositionConfig,
    ) -> Result<Self> {
        let n = day_of_year.len();
        if hour_utc.len() != n {
            return Err(WindsolarError::DimensionMismatch {
                expected: n,
                actual: hour_utc.len(),
                context: "SolarEphemerisTable::build",
            });
        }
        check_positive("solar_constant_w_m2", pos_config.solar_constant_w_m2)?;

        let mut g_on = Vec::with_capacity(n);
        let mut sin_dec = Vec::with_capacity(n);
        let mut cos_dec = Vec::with_capacity(n);
        let mut sin_omega0 = Vec::with_capacity(n);
        let mut cos_omega0 = Vec::with_capacity(n);

        for (&doy, &hr) in day_of_year.iter().zip(hour_utc.iter()) {
            if !(1..=366).contains(&doy) {
                return Err(WindsolarError::OutOfRange {
                    field: "day_of_year",
                    value: f64::from(doy),
                    min: 1.0,
                    max: 366.0,
                });
            }
            check_finite("hour_utc", hr)?;
            if !(0.0..24.0).contains(&hr) {
                return Err(WindsolarError::OutOfRange {
                    field: "hour_utc",
                    value: hr,
                    min: 0.0,
                    max: 24.0,
                });
            }

            let d_f = f64::from(doy);
            let day_angle = if pos_config.fractional_day_angle {
                (2.0 * PI / 365.0) * (d_f - 1.0 + (hr - 12.0) / 24.0)
            } else {
                (2.0 * PI / 365.0) * (d_f - 1.0)
            };
            let (sin_b, cos_b) = day_angle.sin_cos();
            let sin_2b = 2.0 * sin_b * cos_b;
            let cos_2b = cos_b * cos_b - sin_b * sin_b;
            let sin_3b = sin_2b * cos_b + cos_2b * sin_b;
            let cos_3b = cos_2b * cos_b - sin_2b * sin_b;

            let e0 = 1.000_110
                + 0.034_221 * cos_b
                + 0.001_280 * sin_b
                + 0.000_719 * cos_2b
                + 0.000_077 * sin_2b;
            let dec = 0.006_918 - 0.399_912 * cos_b + 0.070_257 * sin_b - 0.006_758 * cos_2b
                + 0.000_907 * sin_2b
                - 0.002_697 * cos_3b
                + 0.001_480 * sin_3b;
            let eot = 229.18
                * (0.000_075 + 0.001_868 * cos_b
                    - 0.032_077 * sin_b
                    - 0.014_615 * cos_2b
                    - 0.040_89 * sin_2b);

            let (sd, cd) = dec.sin_cos();
            // Prime-meridian (lon = 0) hour angle; site longitude rotates via exact angle addition.
            let omega0 = (PI / 180.0) * ((60.0 * hr + eot) / 4.0 - 180.0);
            let (so, co) = omega0.sin_cos();

            g_on.push(pos_config.solar_constant_w_m2 * e0);
            sin_dec.push(sd);
            cos_dec.push(cd);
            sin_omega0.push(so);
            cos_omega0.push(co);
        }

        Ok(Self {
            solar_constant_w_m2: pos_config.solar_constant_w_m2,
            fractional_day_angle: pos_config.fractional_day_angle,
            day_of_year: day_of_year.to_vec(),
            hour_utc: hour_utc.to_vec(),
            g_on,
            sin_dec,
            cos_dec,
            sin_omega0,
            cos_omega0,
        })
    }

    /// Returns `true` if `day_of_year`, `hour_utc`, and ephemeris settings match this table.
    #[must_use]
    pub fn matches(
        &self,
        day_of_year: &[u16],
        hour_utc: &[f64],
        pos_config: &SolarPositionConfig,
    ) -> bool {
        self.fractional_day_angle == pos_config.fractional_day_angle
            && self.solar_constant_w_m2.to_bits() == pos_config.solar_constant_w_m2.to_bits()
            && self.day_of_year.as_slice() == day_of_year
            && self.hour_utc.len() == hour_utc.len()
            && self
                .hour_utc
                .iter()
                .zip(hour_utc.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Pre-validated and precomputed site-invariant solar constants for high-throughput
/// multi-hour batch simulation across 8,760+ hours with zero inner-loop allocations
/// or redundant transcendental calls.
#[derive(Debug, Clone, Copy)]
pub struct PreparedSolarSite {
    pressure_pa: f64,
    pressure_over_std: f64,
    bennett_press_factor: f64,
    sin_phi: f64,
    cos_phi: f64,
    sin_lon: f64,
    cos_lon: f64,
    lon_4min: f64,
    solar_constant_w_m2: f64,
    fractional_day_angle: bool,
    refraction: RefractionModel,
    decomp_model: DecompositionModel,
    sin_beta: f64,
    cos_beta: f64,
    sin_gamma_p: f64,
    cos_gamma_p: f64,
    half_one_plus_cos_beta: f64,
    ground_albedo_factor: f64,
    cos_z_cap: f64,
    dc_capacity_kw: f64,
    temp_coeff_pdc: f64,
    loss_mult: f64,
    thermal_a: f64,
    thermal_b: f64,
    thermal_delta_t: f64,
    apply_iam: bool,
    p_ac0: f64,
    p_dc0_inv: f64,
    inv_eff_scale: f64,
}

impl PreparedSolarSite {
    /// Validates site location, position config, and PV system spec once and precomputes
    /// all geometric, atmospheric, and inverter constants.
    pub fn new(
        location: &SiteLocation,
        pos_config: &SolarPositionConfig,
        decomp_model: DecompositionModel,
        spec: &PvSystemSpec,
    ) -> Result<Self> {
        check_range("latitude_deg", location.latitude_deg, -90.0, 90.0)?;
        check_range("longitude_deg", location.longitude_deg, -180.0, 180.0)?;
        check_range("elevation_m", location.elevation_m, -500.0, 44_000.0)?;
        check_positive("solar_constant_w_m2", pos_config.solar_constant_w_m2)?;

        let pressure_pa = match location.pressure_pa {
            Some(p) => check_positive("pressure_pa", p)?,
            None => standard_pressure_pa(location.elevation_m)?,
        };

        check_range("tilt_deg", spec.array_geometry.tilt_deg, 0.0, 90.0)?;
        check_range("azimuth_deg", spec.array_geometry.azimuth_deg, 0.0, 360.0)?;
        check_range("albedo", spec.array_geometry.albedo, 0.0, 1.0)?;

        check_positive("dc_capacity_kw", spec.dc_capacity_kw)?;
        check_positive("dc_ac_ratio", spec.dc_ac_ratio)?;
        check_range(
            "inverter_eff_nom",
            spec.inverter_eff_nom,
            f64::MIN_POSITIVE,
            1.0,
        )?;
        check_finite("temp_coeff_pdc", spec.temp_coeff_pdc)?;
        check_range(
            "system_losses_frac",
            spec.system_losses_frac,
            0.0,
            1.0 - f64::EPSILON,
        )?;
        check_finite("thermal_a", spec.thermal_a)?;
        check_finite("thermal_b", spec.thermal_b)?;
        check_finite("thermal_delta_t", spec.thermal_delta_t)?;

        let phi = location.latitude_deg.to_radians();
        let (sin_phi, cos_phi) = phi.sin_cos();
        let (sin_lon, cos_lon) = location.longitude_deg.to_radians().sin_cos();
        let beta = spec.array_geometry.tilt_deg.to_radians();
        let (sin_beta, cos_beta) = beta.sin_cos();
        let (sin_gamma_p, cos_gamma_p) = spec.array_geometry.azimuth_deg.to_radians().sin_cos();
        let p_ac0 = spec.dc_capacity_kw / spec.dc_ac_ratio;
        let p_dc0_inv = p_ac0 / spec.inverter_eff_nom;
        check_positive("p_dc0_inv", p_dc0_inv)?;

        Ok(Self {
            pressure_pa,
            pressure_over_std: pressure_pa / STD_PRESSURE_PA,
            bennett_press_factor: (pressure_pa / 101_000.0) * 283.15,
            sin_phi,
            cos_phi,
            sin_lon,
            cos_lon,
            lon_4min: 4.0 * location.longitude_deg,
            solar_constant_w_m2: pos_config.solar_constant_w_m2,
            fractional_day_angle: pos_config.fractional_day_angle,
            refraction: pos_config.refraction,
            decomp_model,
            sin_beta,
            cos_beta,
            sin_gamma_p,
            cos_gamma_p,
            half_one_plus_cos_beta: 0.5 * (1.0 + cos_beta),
            ground_albedo_factor: spec.array_geometry.albedo * 0.5 * (1.0 - cos_beta),
            cos_z_cap: DEFAULT_RB_MAX_ZENITH_DEG.to_radians().cos(),
            dc_capacity_kw: spec.dc_capacity_kw,
            temp_coeff_pdc: spec.temp_coeff_pdc,
            loss_mult: 1.0 - spec.system_losses_frac,
            thermal_a: spec.thermal_a,
            thermal_b: spec.thermal_b,
            thermal_delta_t: spec.thermal_delta_t,
            apply_iam: spec.apply_iam,
            p_ac0,
            p_dc0_inv,
            inv_eff_scale: spec.inverter_eff_nom / PVWATTS_INV_EFF_REF,
        })
    }

    /// Evaluates `(p_ac_kw, clipped_kw)` for a single hour using precomputed site invariants,
    /// preserving strict IEEE-754 parity with [`simulate_solar_hour`].
    #[inline]
    pub fn eval_hour_ac_clip_kw(
        &self,
        day_of_year: u16,
        hour_utc: f64,
        ghi_w_m2: f64,
        temp_air_c: f64,
        wind_speed_m_s: f64,
    ) -> Result<(f64, f64)> {
        if !(1..=366).contains(&day_of_year) {
            return Err(WindsolarError::OutOfRange {
                field: "day_of_year",
                value: f64::from(day_of_year),
                min: 1.0,
                max: 366.0,
            });
        }
        check_finite("hour_utc", hour_utc)?;
        if !(0.0..24.0).contains(&hour_utc) {
            return Err(WindsolarError::OutOfRange {
                field: "hour_utc",
                value: hour_utc,
                min: 0.0,
                max: 24.0,
            });
        }
        check_non_negative("ghi_w_m2", ghi_w_m2)?;
        check_finite("temp_air_c", temp_air_c)?;
        check_non_negative("wind_speed_m_s", wind_speed_m_s)?;
        if self.refraction == RefractionModel::Bennett && (273.15 + temp_air_c) <= 0.0 {
            return Err(WindsolarError::OutOfRange {
                field: "ambient_temp_c",
                value: temp_air_c,
                min: -273.14,
                max: 100.0,
            });
        }

        // Exact nighttime / zero-irradiance fast path (~50% of annual hours):
        // when GHI == 0, DNI = DHI = POA = P_dc = P_ac = P_clip = 0.0 identically.
        if ghi_w_m2 == 0.0 {
            return Ok((0.0, 0.0));
        }

        let n = f64::from(day_of_year);
        let day_angle = if self.fractional_day_angle {
            (2.0 * PI / 365.0) * (n - 1.0 + (hour_utc - 12.0) / 24.0)
        } else {
            (2.0 * PI / 365.0) * (n - 1.0)
        };

        let (sin_b, cos_b) = day_angle.sin_cos();
        // Exact double- and triple-angle identities avoid 4 transcendental calls per hour.
        let sin_2b = 2.0 * sin_b * cos_b;
        let cos_2b = cos_b * cos_b - sin_b * sin_b;
        let sin_3b = sin_2b * cos_b + cos_2b * sin_b;
        let cos_3b = cos_2b * cos_b - sin_2b * sin_b;

        let eccentricity_factor = 1.000_110
            + 0.034_221 * cos_b
            + 0.001_280 * sin_b
            + 0.000_719 * cos_2b
            + 0.000_077 * sin_2b;
        let g_on = self.solar_constant_w_m2 * eccentricity_factor;

        let declination_rad = 0.006_918 - 0.399_912 * cos_b + 0.070_257 * sin_b
            - 0.006_758 * cos_2b
            + 0.000_907 * sin_2b
            - 0.002_697 * cos_3b
            + 0.001_480 * sin_3b;

        let eot_min = 229.18
            * (0.000_075 + 0.001_868 * cos_b
                - 0.032_077 * sin_b
                - 0.014_615 * cos_2b
                - 0.040_89 * sin_2b);

        let tst_min = 60.0 * hour_utc + self.lon_4min + eot_min;
        let omega_raw = (PI / 180.0) * (tst_min / 4.0 - 180.0);
        let hour_angle_rad = wrap_neg_pi_to_pi(omega_raw);

        let (sin_dec, cos_dec) = declination_rad.sin_cos();
        let (sin_omega, cos_omega) = hour_angle_rad.sin_cos();

        let cos_zenith =
            (self.sin_phi * sin_dec + self.cos_phi * cos_dec * cos_omega).clamp(-1.0, 1.0);

        let (sin_z, cos_z, apparent_zenith_rad_opt) = match self.refraction {
            RefractionModel::None => (
                (1.0 - cos_zenith * cos_zenith).max(0.0).sqrt(),
                cos_zenith,
                None,
            ),
            RefractionModel::Bennett => {
                let zenith_rad = cos_zenith.acos();
                let elevation_deg = (FRAC_PI_2 - zenith_rad).to_degrees();
                let app_z = if elevation_deg > -0.575 {
                    let arg_deg = elevation_deg + 10.3 / (elevation_deg + 5.11);
                    let r_arcmin = ((1.02 / arg_deg.to_radians().tan())
                        * (self.bennett_press_factor / (273.15 + temp_air_c)))
                        .max(0.0);
                    let delta_rad = (r_arcmin / 60.0).to_radians();
                    (zenith_rad - delta_rad).max(0.0)
                } else {
                    zenith_rad
                };
                let (sz, cz) = app_z.sin_cos();
                (sz, cz, Some(app_z))
            }
        };

        // When sun is below or at the horizon, beam and sky diffuse vanish identically;
        // only ground-reflected diffuse remains (zero sqrt/azimuth math needed).
        let poa_ground = ghi_w_m2 * self.ground_albedo_factor;
        let poa_eff = if cos_z <= 0.0 {
            poa_ground
        } else {
            // Decompose GHI -> (DNI, DHI)
            let (dni_w_m2, dhi_w_m2) = match self.decomp_model {
                DecompositionModel::Erbs => {
                    let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
                    let kt = (ghi_w_m2 / (g_on * mu)).clamp(0.0, 1.0);
                    let kd_model = if kt <= 0.22 {
                        1.0 - 0.09 * kt
                    } else if kt <= 0.80 {
                        0.9511 + kt * (-0.1604 + kt * (4.388 + kt * (-16.638 + 12.336 * kt)))
                    } else {
                        0.165
                    };
                    let dhi_init = kd_model * ghi_w_m2;
                    let dni_raw = (ghi_w_m2 - dhi_init) / mu;
                    if dni_raw > g_on {
                        (g_on, (ghi_w_m2 - g_on * cos_z).max(0.0))
                    } else {
                        (dni_raw, dhi_init)
                    }
                }
                DecompositionModel::Disc => {
                    let app_z = apparent_zenith_rad_opt.unwrap_or_else(|| cos_z.acos());
                    let apparent_zenith_deg = app_z.to_degrees();
                    if apparent_zenith_deg >= 90.0 {
                        (0.0, 0.0)
                    } else {
                        let am_r = air_mass_kasten_young(apparent_zenith_deg)?;
                        let am_abs = am_r * self.pressure_over_std;
                        let _ = self.pressure_pa;
                        let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
                        let kt = (ghi_w_m2 / (g_on * mu)).clamp(0.0, 1.0);
                        let am_poly = am_abs.min(12.0);
                        let k_nc = 0.866
                            + am_poly
                                * (-0.122
                                    + am_poly
                                        * (0.0121
                                            + am_poly * (-0.000_653 + 0.000_014_4 * am_poly)));
                        let (a, b, c) = if kt <= 0.60 {
                            (
                                0.512 + kt * (-1.56 + kt * (2.286 - 2.222 * kt)),
                                0.370 + 0.962 * kt,
                                -0.280 + kt * (0.932 - 2.048 * kt),
                            )
                        } else {
                            (
                                -5.743 + kt * (21.77 + kt * (-27.49 + 11.56 * kt)),
                                41.40 + kt * (-118.5 + kt * (66.05 + 31.90 * kt)),
                                -47.01 + kt * (184.2 + kt * (-222.0 + 73.81 * kt)),
                            )
                        };
                        let kn = (k_nc - (a + b * (c * am_abs).exp())).max(0.0);
                        let dni = (g_on * kn).min(ghi_w_m2 / mu);
                        let dhi = (ghi_w_m2 - dni * cos_z).max(0.0);
                        (dni, dhi)
                    }
                }
            };

            // Direct algebraic evaluation of cos(azimuth_rad - gamma_p_rad) avoids atan2 + cos.
            let y_s = -cos_dec * sin_omega;
            let x_s = self.cos_phi * sin_dec - self.sin_phi * cos_dec * cos_omega;
            let r2 = x_s * x_s + y_s * y_s;
            let cos_az_diff = if r2 < 1e-30 {
                -self.cos_gamma_p
            } else {
                (x_s * self.cos_gamma_p + y_s * self.sin_gamma_p) / r2.sqrt()
            };

            let cos_aoi =
                (cos_z * self.cos_beta + sin_z * self.sin_beta * cos_az_diff).clamp(-1.0, 1.0);
            let cos_aoi_pos = cos_aoi.max(0.0);
            let poa_direct = dni_w_m2 * cos_aoi_pos;
            let ai = (dni_w_m2 / g_on).clamp(0.0, 1.0);
            let rb = cos_aoi_pos / cos_z.max(self.cos_z_cap);
            let poa_sky = dhi_w_m2 * (ai * rb + (1.0 - ai) * self.half_one_plus_cos_beta);

            if self.apply_iam {
                let iam = incidence_angle_modifier_physical(cos_aoi.acos())?;
                poa_direct * iam + poa_sky + poa_ground
            } else {
                poa_direct + (poa_sky + poa_ground)
            }
        };

        if poa_eff <= 0.0 {
            return Ok((0.0, 0.0));
        }

        let module_temp_c =
            poa_eff * (self.thermal_a + self.thermal_b * wind_speed_m_s).exp() + temp_air_c;
        let cell_temp_c = module_temp_c + (poa_eff / PVWATTS_G_REF_W_M2) * self.thermal_delta_t;
        check_finite("cell_temp_c", cell_temp_c)?;

        let p_dc_kw = ((poa_eff / PVWATTS_G_REF_W_M2)
            * self.dc_capacity_kw
            * (1.0 + self.temp_coeff_pdc * (cell_temp_c - PVWATTS_T_REF_C)))
            .max(0.0);
        let p_dc_net = p_dc_kw * self.loss_mult;
        let zeta = p_dc_net / self.p_dc0_inv;

        if zeta <= 0.0 {
            Ok((0.0, 0.0))
        } else if zeta < 1.0 {
            let eta = self.inv_eff_scale * (-0.0162 * zeta - 0.0059 / zeta + 0.9858);
            if eta <= 0.0 {
                Ok((0.0, 0.0))
            } else {
                Ok((eta * p_dc_net, 0.0))
            }
        } else {
            Ok((self.p_ac0, self.p_ac0 * (zeta - 1.0)))
        }
    }

    /// Evaluates a contiguous slice of hourly inputs into preallocated `out_ac_mw` and
    /// `out_clip_mw` buffers (in MW).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_slice_mw_into(
        &self,
        day_of_year: &[u16],
        hour_utc: &[f64],
        ghi_w_m2: &[f64],
        temp_air_c: &[f64],
        wind_speed_m_s: &[f64],
        out_ac_mw: &mut [f64],
        out_clip_mw: &mut [f64],
    ) -> Result<()> {
        let n = out_ac_mw.len();
        let checks: [(&'static str, usize); 6] = [
            ("day_of_year", day_of_year.len()),
            ("hour_utc", hour_utc.len()),
            ("ghi_w_m2", ghi_w_m2.len()),
            ("temp_air_c", temp_air_c.len()),
            ("wind_speed_m_s", wind_speed_m_s.len()),
            ("out_clip_mw", out_clip_mw.len()),
        ];
        for (context, actual) in checks {
            if actual != n {
                return Err(WindsolarError::DimensionMismatch {
                    expected: n,
                    actual,
                    context,
                });
            }
        }
        for t in 0..n {
            let (ac_kw, clip_kw) = self.eval_hour_ac_clip_kw(
                day_of_year[t],
                hour_utc[t],
                ghi_w_m2[t],
                temp_air_c[t],
                wind_speed_m_s[t],
            )?;
            out_ac_mw[t] = ac_kw * 1e-3;
            out_clip_mw[t] = clip_kw * 1e-3;
        }
        Ok(())
    }

    /// Evaluates a contiguous hourly slice into `out_ac_mw` and returns total inverter
    /// clipping loss in MWh without allocating an intermediate per-hour clipping buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_slice_mw_and_total_clip(
        &self,
        day_of_year: &[u16],
        hour_utc: &[f64],
        ghi_w_m2: &[f64],
        temp_air_c: &[f64],
        wind_speed_m_s: &[f64],
        out_ac_mw: &mut [f64],
    ) -> Result<f64> {
        let n = out_ac_mw.len();
        let checks: [(&'static str, usize); 5] = [
            ("day_of_year", day_of_year.len()),
            ("hour_utc", hour_utc.len()),
            ("ghi_w_m2", ghi_w_m2.len()),
            ("temp_air_c", temp_air_c.len()),
            ("wind_speed_m_s", wind_speed_m_s.len()),
        ];
        for (context, actual) in checks {
            if actual != n {
                return Err(WindsolarError::DimensionMismatch {
                    expected: n,
                    actual,
                    context,
                });
            }
        }
        let mut clip_sum = KahanSum::new();
        for t in 0..n {
            let (ac_kw, clip_kw) = self.eval_hour_ac_clip_kw(
                day_of_year[t],
                hour_utc[t],
                ghi_w_m2[t],
                temp_air_c[t],
                wind_speed_m_s[t],
            )?;
            out_ac_mw[t] = ac_kw * 1e-3;
            if clip_kw > 0.0 {
                clip_sum.add(clip_kw * 1e-3);
            }
        }
        Ok(clip_sum.total())
    }

    /// Evaluates a contiguous hourly slice into `out_ac_mw` using a precomputed
    /// [`SolarEphemerisTable`], avoiding all per-hour astronomical `sin_cos` and angle-wrap
    /// calls while preserving strict IEEE-754 parity. Returns total clipping loss in MWh.
    pub fn eval_slice_mw_and_total_clip_with_ephemeris(
        &self,
        ephem: &SolarEphemerisTable,
        ghi_w_m2: &[f64],
        temp_air_c: &[f64],
        wind_speed_m_s: &[f64],
        out_ac_mw: &mut [f64],
    ) -> Result<f64> {
        let n = out_ac_mw.len();
        let checks: [(&'static str, usize); 4] = [
            ("ephemeris", ephem.g_on.len()),
            ("ghi_w_m2", ghi_w_m2.len()),
            ("temp_air_c", temp_air_c.len()),
            ("wind_speed_m_s", wind_speed_m_s.len()),
        ];
        for (context, actual) in checks {
            if actual != n {
                return Err(WindsolarError::DimensionMismatch {
                    expected: n,
                    actual,
                    context,
                });
            }
        }
        let mut clip_sum = KahanSum::new();
        for t in 0..n {
            let ghi = ghi_w_m2[t];
            let temp = temp_air_c[t];
            let ws = wind_speed_m_s[t];
            if !ghi.is_finite() {
                return Err(WindsolarError::NonFiniteValue {
                    field: "ghi_w_m2",
                    index: Some(t),
                });
            }
            if !temp.is_finite() {
                return Err(WindsolarError::NonFiniteValue {
                    field: "temp_air_c",
                    index: Some(t),
                });
            }
            if !ws.is_finite() {
                return Err(WindsolarError::NonFiniteValue {
                    field: "wind_speed_m_s",
                    index: Some(t),
                });
            }
            if ghi < 0.0 {
                return Err(WindsolarError::InvalidInput {
                    field: "ghi_w_m2",
                    reason: format!("expected non-negative value, got {ghi}"),
                });
            }
            if ws < 0.0 {
                return Err(WindsolarError::InvalidInput {
                    field: "wind_speed_m_s",
                    reason: format!("expected non-negative value, got {ws}"),
                });
            }
            if self.refraction == RefractionModel::Bennett && (273.15 + temp) <= 0.0 {
                return Err(WindsolarError::OutOfRange {
                    field: "ambient_temp_c",
                    value: temp,
                    min: -273.14,
                    max: 100.0,
                });
            }

            if ghi == 0.0 {
                out_ac_mw[t] = 0.0;
                continue;
            }

            let g_on = ephem.g_on[t];
            let sin_dec = ephem.sin_dec[t];
            let cos_dec = ephem.cos_dec[t];
            let so0 = ephem.sin_omega0[t];
            let co0 = ephem.cos_omega0[t];
            // Exact angle-addition rotation from prime meridian to site longitude.
            let sin_omega = so0 * self.cos_lon + co0 * self.sin_lon;
            let cos_omega = co0 * self.cos_lon - so0 * self.sin_lon;

            let cos_zenith =
                (self.sin_phi * sin_dec + self.cos_phi * cos_dec * cos_omega).clamp(-1.0, 1.0);

            let (sin_z, cos_z, apparent_zenith_rad_opt) = match self.refraction {
                RefractionModel::None => {
                    if cos_zenith <= 0.0 {
                        (0.0, cos_zenith, None)
                    } else {
                        (
                            (1.0 - cos_zenith * cos_zenith).max(0.0).sqrt(),
                            cos_zenith,
                            None,
                        )
                    }
                }
                RefractionModel::Bennett => {
                    let zenith_rad = cos_zenith.acos();
                    let elevation_deg = (FRAC_PI_2 - zenith_rad).to_degrees();
                    let app_z = if elevation_deg > -0.575 {
                        let arg_deg = elevation_deg + 10.3 / (elevation_deg + 5.11);
                        let r_arcmin = ((1.02 / arg_deg.to_radians().tan())
                            * (self.bennett_press_factor / (273.15 + temp)))
                            .max(0.0);
                        let delta_rad = (r_arcmin / 60.0).to_radians();
                        (zenith_rad - delta_rad).max(0.0)
                    } else {
                        zenith_rad
                    };
                    let (sz, cz) = app_z.sin_cos();
                    (sz, cz, Some(app_z))
                }
            };

            let poa_ground = ghi * self.ground_albedo_factor;
            let poa_eff = if cos_z <= 0.0 {
                poa_ground
            } else {
                let (dni_w_m2, dhi_w_m2) = match self.decomp_model {
                    DecompositionModel::Erbs => {
                        let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
                        let kt = (ghi / (g_on * mu)).clamp(0.0, 1.0);
                        let kd_model = if kt <= 0.22 {
                            1.0 - 0.09 * kt
                        } else if kt <= 0.80 {
                            0.9511 + kt * (-0.1604 + kt * (4.388 + kt * (-16.638 + 12.336 * kt)))
                        } else {
                            0.165
                        };
                        let dhi_init = kd_model * ghi;
                        let dni_raw = (ghi - dhi_init) / mu;
                        if dni_raw > g_on {
                            (g_on, (ghi - g_on * cos_z).max(0.0))
                        } else {
                            (dni_raw, dhi_init)
                        }
                    }
                    DecompositionModel::Disc => {
                        let app_z = apparent_zenith_rad_opt.unwrap_or_else(|| cos_z.acos());
                        let apparent_zenith_deg = app_z.to_degrees();
                        if apparent_zenith_deg >= 90.0 {
                            (0.0, 0.0)
                        } else {
                            let am_r = air_mass_kasten_young(apparent_zenith_deg)?;
                            let am_abs = am_r * self.pressure_over_std;
                            let mu = cos_z.max(DEFAULT_MIN_COS_ZENITH);
                            let kt = (ghi / (g_on * mu)).clamp(0.0, 1.0);
                            let am_poly = am_abs.min(12.0);
                            let k_nc = 0.866
                                + am_poly
                                    * (-0.122
                                        + am_poly
                                            * (0.0121
                                                + am_poly * (-0.000_653 + 0.000_014_4 * am_poly)));
                            let (a, b, c) = if kt <= 0.60 {
                                (
                                    0.512 + kt * (-1.56 + kt * (2.286 - 2.222 * kt)),
                                    0.370 + 0.962 * kt,
                                    -0.280 + kt * (0.932 - 2.048 * kt),
                                )
                            } else {
                                (
                                    -5.743 + kt * (21.77 + kt * (-27.49 + 11.56 * kt)),
                                    41.40 + kt * (-118.5 + kt * (66.05 + 31.90 * kt)),
                                    -47.01 + kt * (184.2 + kt * (-222.0 + 73.81 * kt)),
                                )
                            };
                            let kn = (k_nc - (a + b * (c * am_abs).exp())).max(0.0);
                            let dni = (g_on * kn).min(ghi / mu);
                            let dhi = (ghi - dni * cos_z).max(0.0);
                            (dni, dhi)
                        }
                    }
                };

                let y_s = -cos_dec * sin_omega;
                let x_s = self.cos_phi * sin_dec - self.sin_phi * cos_dec * cos_omega;
                let r2 = x_s * x_s + y_s * y_s;
                let cos_az_diff = if r2 < 1e-30 {
                    -self.cos_gamma_p
                } else {
                    (x_s * self.cos_gamma_p + y_s * self.sin_gamma_p) / r2.sqrt()
                };

                let cos_aoi =
                    (cos_z * self.cos_beta + sin_z * self.sin_beta * cos_az_diff).clamp(-1.0, 1.0);
                let cos_aoi_pos = cos_aoi.max(0.0);
                let poa_direct = dni_w_m2 * cos_aoi_pos;
                let ai = (dni_w_m2 / g_on).clamp(0.0, 1.0);
                let rb = cos_aoi_pos / cos_z.max(self.cos_z_cap);
                let poa_sky = dhi_w_m2 * (ai * rb + (1.0 - ai) * self.half_one_plus_cos_beta);

                if self.apply_iam {
                    let iam = incidence_angle_modifier_physical(cos_aoi.acos())?;
                    poa_direct * iam + poa_sky + poa_ground
                } else {
                    poa_direct + (poa_sky + poa_ground)
                }
            };

            if poa_eff <= 0.0 {
                out_ac_mw[t] = 0.0;
                continue;
            }

            let module_temp_c = poa_eff * (self.thermal_a + self.thermal_b * ws).exp() + temp;
            let cell_temp_c = module_temp_c + (poa_eff / PVWATTS_G_REF_W_M2) * self.thermal_delta_t;
            check_finite("cell_temp_c", cell_temp_c)?;

            let p_dc_kw = ((poa_eff / PVWATTS_G_REF_W_M2)
                * self.dc_capacity_kw
                * (1.0 + self.temp_coeff_pdc * (cell_temp_c - PVWATTS_T_REF_C)))
                .max(0.0);
            let p_dc_net = p_dc_kw * self.loss_mult;
            let zeta = p_dc_net / self.p_dc0_inv;

            if zeta <= 0.0 {
                out_ac_mw[t] = 0.0;
            } else if zeta < 1.0 {
                let eta = self.inv_eff_scale * (-0.0162 * zeta - 0.0059 / zeta + 0.9858);
                out_ac_mw[t] = if eta <= 0.0 {
                    0.0
                } else {
                    eta * p_dc_net * 1e-3
                };
            } else {
                out_ac_mw[t] = self.p_ac0 * 1e-3;
                clip_sum.add(self.p_ac0 * (zeta - 1.0) * 1e-3);
            }
        }
        Ok(clip_sum.total())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizontal_hay_davies_equals_ghi_identically() {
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
        let comp = decompose_irradiance(920.0, &pos, DecompositionModel::Erbs)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let geom = ArrayGeometry {
            tilt_deg: 0.0,
            azimuth_deg: 180.0,
            albedo: 0.2,
        };
        let poa = poa_hay_davies(&comp, &pos, &geom)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!((poa.poa_global_w_m2 - comp.ghi_w_m2).abs() < 1e-11);
        assert!(
            (comp.dni_w_m2 * pos.zenith_rad.cos() + comp.dhi_w_m2 - comp.ghi_w_m2).abs() < 1e-11
        );
    }

    #[test]
    fn inverter_calibration_and_clipping_exact() {
        let spec = PvSystemSpec {
            dc_capacity_kw: 1200.0,
            dc_ac_ratio: 1.2,
            inverter_eff_nom: 0.96,
            system_losses_frac: 0.0,
            temp_coeff_pdc: 0.0,
            apply_iam: false,
            ..PvSystemSpec::default()
        };
        // p_ac0 = 1000 kW, p_dc0_inv = 1000 / 0.96 = 1041.6666... kW.
        // At POA = 1000 W/m^2, p_dc = 1200 kW > p_dc0_inv -> clipped!
        let poa = PoaIrradiance {
            poa_global_w_m2: 1000.0,
            poa_direct_w_m2: 800.0,
            poa_diffuse_w_m2: 200.0,
            poa_sky_diffuse_w_m2: 180.0,
            poa_ground_diffuse_w_m2: 20.0,
            angle_of_incidence_rad: 0.2,
            angle_of_incidence_deg: 0.2_f64.to_degrees(),
            anisotropy_index: 0.6,
            rb: 1.0,
        };
        let out = pvwatts_dc_ac(&poa, 25.0, 2.0, &spec)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!((out.p_ac_kw - 1000.0).abs() < 1e-12);
        let expected_clip = 0.96 * 1200.0 - 1000.0;
        assert!((out.clipped_kw - expected_clip).abs() < 1e-12);
    }

    #[test]
    fn night_hours_produce_zero_output_and_none_air_mass() {
        let loc = SiteLocation {
            latitude_deg: 40.0,
            longitude_deg: -105.0,
            elevation_m: 1600.0,
            pressure_pa: None,
        };
        let ts = SolarTimestamp {
            day_of_year: 15,
            hour_utc: 6.0, // local ~11 PM
        };
        let res = simulate_solar_hour(
            &loc,
            ts,
            0.0,
            -2.0,
            3.0,
            &SolarPositionConfig::default(),
            DecompositionModel::Disc,
            &PvSystemSpec::default(),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        assert!(res.position.air_mass_relative.is_none());
        assert_eq!(res.irradiance.dni_w_m2, 0.0);
        assert_eq!(res.poa.poa_global_w_m2, 0.0);
        assert_eq!(res.pv.p_ac_kw, 0.0);
    }

    #[test]
    fn prepared_solar_site_matches_exact_simulate_solar_hour() {
        let loc = SiteLocation {
            latitude_deg: 33.4484,
            longitude_deg: -112.0740,
            elevation_m: 331.0,
            pressure_pa: None,
        };
        for decomp in [DecompositionModel::Erbs, DecompositionModel::Disc] {
            for refraction in [RefractionModel::None, RefractionModel::Bennett] {
                for apply_iam in [false, true] {
                    let pos_cfg = SolarPositionConfig {
                        refraction,
                        ..SolarPositionConfig::default()
                    };
                    let spec = PvSystemSpec {
                        apply_iam,
                        ..PvSystemSpec::default()
                    };
                    let prepared = PreparedSolarSite::new(&loc, &pos_cfg, decomp, &spec)
                        .ok()
                        .unwrap_or_else(|| unreachable!());
                    for doy in [15_u16, 172, 265, 355] {
                        for h in 0..24 {
                            let hr = h as f64 + 0.5;
                            let ghi = if (13..=23).contains(&h) {
                                900.0 * (((h as f64) - 12.0) * PI / 12.0).sin().max(0.0)
                            } else {
                                0.0
                            };
                            let exact = simulate_solar_hour(
                                &loc,
                                SolarTimestamp {
                                    day_of_year: doy,
                                    hour_utc: hr,
                                },
                                ghi,
                                28.0,
                                3.0,
                                &pos_cfg,
                                decomp,
                                &spec,
                            )
                            .ok()
                            .unwrap_or_else(|| unreachable!());
                            let (ac, clip) = prepared
                                .eval_hour_ac_clip_kw(doy, hr, ghi, 28.0, 3.0)
                                .ok()
                                .unwrap_or_else(|| unreachable!());
                            assert!(
                                (ac - exact.pv.p_ac_kw).abs() < 1e-10,
                                "ac mismatch: {ac} vs {} (doy={doy}, h={h}, {decomp:?}, {refraction:?}, iam={apply_iam})",
                                exact.pv.p_ac_kw
                            );
                            assert!(
                                (clip - exact.pv.clipped_kw).abs() < 1e-10,
                                "clip mismatch: {clip} vs {}",
                                exact.pv.clipped_kw
                            );
                        }
                    }
                }
            }
        }
    }
}
